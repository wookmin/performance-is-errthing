"""Ultralytics scaling runs for the data saturation estimate (PRD §8.4): reads each run's results.csv and
args.yaml, counts its training images, and checks that the runs are comparable before fitting."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from analyze_dataset import UNREADABLE, DatasetRefused, train_split
from analyze_training import (
    ACCURACY_COLUMNS,
    CONVERGENCE_DEFAULTS,
    accuracy_range_error,
    is_converged,
    read_results_csv,
)
from common import (
    ConfigError,
    configuration_file,
    contained_file,
    exceeds,
    load_yaml,
    schema_errors,
    sha256_lines,
    unknown,
)
from run_conditions import RunConditions, run_conditions
from scaling_fit import (
    ScalingAnalysis,
    ScalingRun,
    ScalingUnavailable,
    _base_details,
    _estimate,
    canonical,
    peaked_early,
)
from scan_project import (
    starts_from_weights,
    task_of_args,
    task_refusal,
)

SCALING_FILE = "scaling_runs.yaml"
DEFAULTS = {"epsilon": 0.01, "min_sizes": 4, "max_extrapolation": 4, "decline_tolerance": 0.005}
SAFE_FIELD_NAME = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
REQUIRED_FIELDS = ("task", "model", "epochs", "batch", "imgsz", "pretrained", "optimizer", "lr0", "seed")
IDENTITY_FIELDS = frozenset({"seed", "data", "fraction", "name", "project", "save_dir", "exist_ok", "resume", "device"})
OUTPUT_FIELDS = frozenset({
    "save", "save_period", "workers", "cache", "verbose", "plots", "profile", "save_json", "save_frames", "save_txt",
    "save_conf", "save_crop", "show", "show_labels", "show_conf", "show_boxes", "line_width", "visualize", "source",
    "vid_stride", "stream_buffer", "embed", "format", "optimize", "dynamic", "simplify", "opset", "workspace",
    "quantize", "keras", "tracker", "cfg",
})
COMPARED_FIELDS = frozenset({
    "task", "mode", "model", "epochs", "time", "patience", "batch", "imgsz", "pretrained", "cls_remap", "optimizer",
    "deterministic", "single_cls", "rect", "cos_lr", "close_mosaic", "amp", "freeze", "multi_scale", "compile",
    "channels_last", "overlap_mask", "mask_ratio", "dropout", "val", "split", "conf", "iou", "max_det", "half", "int8",
    "dnn", "nms", "tile", "tile_overlap", "augment", "agnostic_nms", "classes", "retina_masks", "save_hybrid",
    "lr0", "lrf", "momentum", "weight_decay", "warmup_epochs", "warmup_momentum", "warmup_bias_lr", "distill_model",
    "dis", "box", "cls", "cls_pw", "dfl", "pose", "kobj", "rle", "angle", "dlog", "dgrad", "dlam", "nbs",
    "label_smoothing", "hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear", "perspective", "flipud",
    "fliplr", "bgr", "mosaic", "mixup", "cutmix", "copy_paste", "copy_paste_mode", "auto_augment", "erasing",
    "crop_fraction",
})


def _load_config(root: Path, relative: str) -> dict[str, Any] | None:
    path = configuration_file(root, relative)
    if path is None:
        return None
    try:
        content = load_yaml(path)
    except ValueError as error:
        raise ConfigError(str(error)) from error
    errors = schema_errors("scaling-runs.schema.json", content)
    if errors:
        raise ConfigError(f"{relative} is invalid:\n  " + "\n  ".join(errors))
    return {**DEFAULTS, **content, "source": relative}


def _run_file(root: Path, relative: str, name: str, results: str) -> Path:
    path = root / relative
    if not contained_file(path, root):
        raise ScalingUnavailable("unreadable_run", f"{name} for {results} is missing or not readable inside the project")
    return path


def read_scaling_run(root: Path, entry: dict[str, Any], metric_id: str,
                     convergence: dict[str, Any] = CONVERGENCE_DEFAULTS) -> ScalingRun:
    results = entry["results"]
    csv_path = _run_file(root, results, "results.csv", results)
    args_path = _run_file(root, str(Path(results).parent / "args.yaml"), "args.yaml", results)
    column = ACCURACY_COLUMNS[metric_id]
    try:
        rows = read_results_csv(csv_path)
        args = load_yaml(args_path)
    except (ValueError, OSError) as error:
        raise ScalingUnavailable("unreadable_run", f"{results}: {error}") from error
    if range_error := accuracy_range_error(rows):
        raise ScalingUnavailable("unreadable_run", f"{results}: {range_error}")
    if not isinstance(args, dict) or not args.get("data"):
        raise ScalingUnavailable("unreadable_run", f"args.yaml for {results} has no data entry")
    if refusal := task_refusal(task_of_args(args)):
        raise ScalingUnavailable("unreadable_run", f"{results}: {refusal}, so it has no box metrics for a saturation curve")
    evaluator = entry.get("evaluator")
    version = evaluator["version"] if evaluator and evaluator["package"] == "ultralytics" else None
    found = run_conditions(args, task_of_args(args), rows, version)
    if issue := _evaluation_issue(found, args):
        raise ScalingUnavailable("incomparable_runs", f"{results}: {issue}")
    scored = [(value, index) for index, row in enumerate(rows) if (value := row.get(column)) is not None]
    if not scored:
        raise ScalingUnavailable("unreadable_run", f"{results} has no {column} values")
    value, best = max(scored, key=lambda item: (item[0], -item[1]))
    seed = args.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, (int, str))):
        raise ScalingUnavailable("unreadable_run", f"the seed in args.yaml for {results} is not an integer or string")
    images, subset = count_train_images(root, args, results)
    conditions = {k: v for k, v in args.items() if k not in IDENTITY_FIELDS | OUTPUT_FIELDS}
    return ScalingRun(results=results, images=images, subset=subset, seed=seed, value=value,
                      best_epoch=_epoch(rows, best), last_epoch=_epoch(rows, scored[-1][1]),
                      split_hash=entry["split_hash"],
                      evaluator=(evaluator["package"], evaluator["version"]) if evaluator else None,
                      missing=tuple(k for k in REQUIRED_FIELDS if args.get(k) is None),
                      conditions=conditions, converged=is_converged(rows[:scored[-1][1] + 1], metric_id, convergence),
                      early_peak=peaked_early(_epoch(rows, _last_near_best(scored, value, convergence["delta"])),
                                              _epoch(rows, scored[-1][1]), convergence["window"]),
                      from_scratch=starts_from_weights(args) is False, logged_epoch=_epoch(rows, len(rows) - 1),
                      box_type=found.box_type, digest=_rows_digest(rows), input_sizes=found.input_sizes,
                      evaluated_labels=found.evaluated_labels)


def _evaluation_issue(found: RunConditions, args: dict[str, Any]) -> str | None:
    """Why it is not known what the run's accuracy was computed on. A run without a task is refused with the other
    required arguments (_check_comparable)."""
    if found.split_issue:
        return f"{found.split_issue}, so its split_hash does not say which images were evaluated"
    return found.classes_issue or (found.box_type_issue if args.get("task") is not None else None)


def _rows_digest(rows: list[dict[str, float | None]]) -> str:
    """What results.csv records, without the wall-clock time, which a copy or a re-run can change."""
    return sha256_lines(json.dumps(sorted((k, v) for k, v in row.items() if k != "time")) for row in rows)


def _last_near_best(scored: list[tuple[float, int]], best: float, delta: float) -> int:
    """The last row index whose value is within delta of the best."""
    return max(index for v, index in scored if not exceeds(best, v, delta))


def _epoch(rows: list[dict[str, float | None]], index: int) -> int:
    value = rows[index].get("epoch")
    return int(value) if value is not None else index + 1


def count_train_images(root: Path, args: dict[str, Any], results: str) -> tuple[int, str]:
    data_yaml = Path(str(args["data"]))
    data_yaml = data_yaml if data_yaml.is_absolute() else root / data_yaml
    if not contained_file(data_yaml, root):
        raise ScalingUnavailable("unreadable_run", f"the data YAML of {results} is not a readable file inside the project")
    try:
        split = train_split(root, data_yaml)
    except DatasetRefused as refusal:
        raise ScalingUnavailable("unreadable_run", f"{results}: {refusal}") from refusal
    if split.unreadable:
        raise ScalingUnavailable("unreadable_run", f"{split.unreadable} train image(s) of {results} cannot be read "
                                 f"({UNREADABLE}), so its data scale is unknown")
    if not split.images:
        raise ScalingUnavailable("unreadable_run", f"the train split of {results} has no images")
    used = split.listings[:_images_used(args.get("fraction"), len(split.listings), results)]
    files = sorted(p.resolve().relative_to(root.resolve()).as_posix() for p in used)
    return len(set(files)), sha256_lines(files)


def _images_used(fraction: Any, available: int, results: str) -> int:
    """How many of the sorted listings of the train split Ultralytics trains on: fraction is a ratio, a count above 1, or a
    [train, val, test] list of these, and 1 means all."""
    train = fraction[0] if isinstance(fraction, list) and fraction else fraction
    if train is None:
        return available
    if isinstance(train, int) and not isinstance(train, bool) and train > 1:
        return min(train, available)
    if isinstance(train, bool) or not isinstance(train, (int, float)) or not 0 < train <= 1:
        raise ScalingUnavailable("unreadable_run", f"the fraction in args.yaml for {results} is not a ratio above 0 and "
                                 "up to 1, a count above 1, or a list that starts with one")
    return max(1, round(available * train))


def _unrecognized(fields: set[Any]) -> str:
    """Name unrecognized fields only when they look like argument names, so arbitrary input is never echoed."""
    safe = sorted(f for f in fields if isinstance(f, str) and SAFE_FIELD_NAME.match(f))
    unnamed = len(fields) - len(safe)
    parts = [", ".join(safe)] if safe else []
    if unnamed:
        parts.append(f"{unnamed} unrecognized field(s) with unusual names")
    return f"{len(fields)} unrecognized training argument(s): " + "; ".join(parts)


def _check_comparable(runs: list[ScalingRun]) -> None:
    missing = sorted({k for r in runs for k in r.missing}, key=REQUIRED_FIELDS.index)
    if missing:
        raise ScalingUnavailable(
            "incomparable_runs", f"required training argument(s) missing from args.yaml: {', '.join(missing)}")
    unversioned = sum(r.evaluator is None for r in runs)
    if unversioned:
        raise ScalingUnavailable(
            "incomparable_runs", f"the evaluator version is not recorded for {unversioned} run(s) in {SCALING_FILE}")
    if len({r.evaluator for r in runs}) > 1:
        raise ScalingUnavailable("incomparable_runs", "the runs were evaluated with different evaluator versions")
    if len({r.split_hash for r in runs}) > 1:
        raise ScalingUnavailable("incomparable_runs", "the runs were evaluated on different evaluation splits")
    unknown_fields = {k for r in runs for k in r.conditions} - COMPARED_FIELDS
    if unknown_fields:
        raise ScalingUnavailable("incomparable_runs", _unrecognized(unknown_fields))
    fields = sorted({k for r in runs for k in r.conditions})
    differing = [k for k in fields if len({canonical(r.conditions.get(k)) for r in runs}) > 1]
    if differing:
        raise ScalingUnavailable("incomparable_runs", f"training conditions differ: {', '.join(differing)}")
    seen: dict[tuple[str, str], str] = {}
    copies: dict[tuple[int, str], str] = {}
    for run in runs:
        key, copy = (run.subset, str(run.seed)), (run.images, run.digest or run.results)
        if key in seen:
            raise ScalingUnavailable(
                "incomparable_runs", f"{seen[key]} and {run.results} use the same training subset and seed")
        if copy in copies:
            raise ScalingUnavailable(
                "incomparable_runs", f"{copies[copy]} and {run.results} have identical results.csv values (time aside) "
                "at one data scale, so they are one run, not two repeats")
        seen[key], copies[copy] = run.results, run.results


def analyze_scaling(root: Path, relative: str = SCALING_FILE,
                    convergence: dict[str, Any] = CONVERGENCE_DEFAULTS) -> ScalingAnalysis:
    """The saturation estimate from a scaling_runs.yaml-format file; run paths in it are relative to the project."""
    root = Path(root).resolve()
    config = _load_config(root, relative)
    if config is None:
        return ScalingAnalysis(
            metric=unknown("data_sufficiency", "images", f"no {SCALING_FILE} with runs at several data scales"),
            details=None)
    runs: list[ScalingRun] = []
    try:
        if config["metric_id"] not in ACCURACY_COLUMNS:
            raise ScalingUnavailable(
                "unsupported_metric", f"{config['metric_id']} is not a validated ratio accuracy metric; the saturation "
                f"estimate applies only to {', '.join(ACCURACY_COLUMNS)}")
        for entry in config["runs"]:
            runs.append(read_scaling_run(root, entry, config["metric_id"], convergence))
        _check_comparable(runs)
        return _estimate(config, runs)
    except ScalingUnavailable as unavailable:
        details = {**_base_details(config, runs), **unavailable.details, "reason_code": unavailable.code}
        return ScalingAnalysis(metric=unknown("data_sufficiency", "images", str(unavailable)), details=details)
