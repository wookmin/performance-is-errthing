"""Ultralytics scaling runs for the data saturation estimate (PRD §8.4): reads each run's results.csv and
args.yaml, counts its training images, and checks that the runs are comparable before fitting."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from analyze_dataset import Split, current_split, unnamed_val_splits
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
from comparison import Context, Purpose, check_group
from evaluation_conditions import LabelIds, all_labels
from evaluation_splits import UNNAMED_DIFFER, CurrentSplit, evaluation_split, left_out_hashes, scored_labels
from run_conditions import RunConditions, run_conditions
from run_records import (
    RunRecords,
    Standing,
    args_file,
    evaluator_of,
    results_file,
    run_key,
    standing,
    ultralytics_version,
)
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
from training_images import (
    LabelCache,
    TrainingImages,
    class_check,
    count_train_images,
    may_read_keypoints,
    named_data_yaml,
)

SCALING_FILE = "scaling_runs.yaml"
DEFAULTS = {"epsilon": 0.01, "min_sizes": 4, "max_extrapolation": 4, "decline_tolerance": 0.005}
SCOPE_UNKNOWN = ("whether the runs kept the same classes is not known: some have a classes filter, and neither their label files "
                 "nor their split_hash show that it kept every label")
LEFT_OUT_UNKNOWN = ("whether the runs left the same images out of their evaluation is not known: their split_hash covers label files "
                    "with class ids that a dataset YAML does not name, and training_runs in inspector.yaml records no "
                    "unnamed_classes for {} run(s)")
UNNAMED_DIFFER_INPUTS = (
    ("scaling runs that left the same images out of their evaluation: those with another unnamed_classes trained again on "
     "dataset YAMLs that name the same classes"),
)
LEFT_OUT_INPUTS = (
    (f"for every run of {SCALING_FILE} without it: unnamed_classes, beside its split_hash under training_runs in inspector.yaml, "
     "from the report made right after its training (data_profile.val_unnamed_classes); or else the run trained again"),
)
SAFE_FIELD_NAME = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
REQUIRED_FIELDS = ("task", "model", "epochs", "batch", "imgsz", "pretrained", "optimizer", "lr0", "seed")
IDENTITY_FIELDS = frozenset({"seed", "data", "fraction", "name", "project", "save_dir", "exist_ok", "resume", "device"})
OUTPUT_FIELDS = frozenset({
    "save", "save_period", "workers", "cache", "verbose", "plots", "profile", "save_json", "save_frames", "save_txt",
    "save_conf", "save_crop", "show", "show_labels", "show_conf", "show_boxes", "line_width", "visualize", "source",
    "vid_stride", "stream_buffer", "embed", "format", "optimize", "dynamic", "simplify", "opset", "workspace",
    "quantize", "keras", "tracker", "cfg",
})
LABEL_FIELDS = frozenset({"classes", "single_cls"})  # compared as the labels they select, not as they are written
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


@dataclass(frozen=True)
class RecordedSplits:
    """What the project's records say of evaluation sets: those of training_runs in inspector.yaml, and the split hashes that
    anything shows to cover label files with unnamed classes."""
    records: RunRecords = field(default_factory=RunRecords)
    left_out: frozenset[str] = frozenset()


NO_RECORDS = RecordedSplits()


@dataclass(frozen=True)
class FilesRead:
    """What has been read for runs that share images: the check of each label file, and each val split with the digests of its
    images."""
    root: Path
    labels: LabelCache = field(default_factory=dict)
    val_splits: dict[tuple[Split | None, int], CurrentSplit | None] = field(default_factory=dict)
    digests: dict[Path, str] = field(default_factory=dict)

    def val_split(self, trained: TrainingImages) -> CurrentSplit | None:
        """The val split of a run's dataset as it is now."""
        key = (trained.val, trained.class_count)
        if key not in self.val_splits:
            self.val_splits[key] = current_split(trained.val, self.root, trained.class_count, self.digests)
        return self.val_splits[key]

    def evaluated_split(self, trained: TrainingImages, split_hash: str | None) -> CurrentSplit | None:
        """The same, if it is still the one that the run was evaluated on."""
        found = self.val_split(trained)
        return found if found is not None and found.split_hash == split_hash else None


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


def _read_run_files(root: Path, results: str) -> tuple[list[dict[str, float | None]], dict[str, Any]]:
    """The rows and arguments of a run that can be a point of the curve. Raises ScalingUnavailable."""
    csv_path = results_file(root, results)
    args_path = args_file(csv_path) if csv_path else None
    if csv_path is None or args_path is None or not contained_file(args_path, root):
        raise ScalingUnavailable("unreadable_run", f"{'args.yaml' if csv_path else 'results.csv'} for {results} is missing or not "
                                 "readable inside the project")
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
    return rows, args


def read_scaling_run(root: Path, entry: dict[str, Any], metric_id: str,
                     convergence: dict[str, Any] = CONVERGENCE_DEFAULTS, files: FilesRead | None = None,
                     read_classes: bool = False) -> ScalingRun:
    """One run as a point of the curve. files keeps what was read, for runs that share images. The class ids of the labels
    are read for a run with a class filter, or for any run with read_classes."""
    results = entry["results"]
    rows, args = _read_run_files(root, results)
    column = ACCURACY_COLUMNS[metric_id]
    evaluator = entry.get("evaluator")
    version = ultralytics_version(evaluator)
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
    files = files or FilesRead(root)
    trained = count_train_images(root, args, results, task_of_args(args), version, files.labels)
    labels = LabelIds()
    if read_classes or found.classes is not None:
        labels = _labels(entry, found.single_cls, trained, version, files)
    conditions = {k: v for k, v in args.items() if k not in IDENTITY_FIELDS | OUTPUT_FIELDS | LABEL_FIELDS}
    split_hash = entry.get("split_hash")
    return ScalingRun(results=results, images=trained.images, subset=trained.subset, left_out=trained.left_out,
                      seed=seed, value=value,
                      best_epoch=_epoch(rows, best), last_epoch=_epoch(rows, scored[-1][1]),
                      split_hash=split_hash, unnamed_classes=entry.get("unnamed_classes"),
                      evaluator=(evaluator["package"], evaluator["version"]) if evaluator else None,
                      missing=tuple(k for k in REQUIRED_FIELDS if args.get(k) is None),
                      conditions=conditions, converged=is_converged(rows[:scored[-1][1] + 1], metric_id, convergence),
                      early_peak=peaked_early(_epoch(rows, _last_near_best(scored, value, convergence["delta"])),
                                              _epoch(rows, scored[-1][1]), convergence["window"]),
                      from_scratch=starts_from_weights(args) is False, logged_epoch=_epoch(rows, len(rows) - 1),
                      box_type=found.box_type, digest=_rows_digest(rows), input_sizes=found.input_sizes,
                      classes=found.classes, single_cls=found.single_cls, class_count=trained.class_count, labels=labels,
                      keypoints=trained.keypoints,
                      keypoints_read=_keypoints_read(trained, split_hash, task_of_args(args) == "pose", version, files))


def _labels(entry: dict[str, Any], merged: bool, trained: TrainingImages, version: str | None, files: FilesRead) -> LabelIds:
    """The class ids of the labels a run trained and was validated on: its class filter applied to both."""
    scored = scored_labels(evaluation_split(entry, merged), files.val_split(trained), class_check(version))
    return all_labels([scored, LabelIds(trained.class_ids, trained.class_ids)])


def _keypoints_read(trained: TrainingImages, split_hash: str | None, pose: bool, version: str | None, files: FilesRead) -> bool:
    """Whether kpt_shape decides, or may, how a label of the run is read. The val labels as they are now show that it does not
    only while they are those the run was evaluated on."""
    if trained.keypoints is None or trained.keypoints_read or not may_read_keypoints(pose, version):
        return trained.keypoints_read
    return files.evaluated_split(trained, split_hash) is None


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


def _unrecognized(fields: set[Any]) -> str:
    """Name unrecognized fields only when they look like argument names, so arbitrary input is never echoed."""
    safe = sorted(f for f in fields if isinstance(f, str) and SAFE_FIELD_NAME.match(f))
    unnamed = len(fields) - len(safe)
    parts = [", ".join(safe)] if safe else []
    if unnamed:
        parts.append(f"{unnamed} unrecognized field(s) with unusual names")
    return f"{len(fields)} unrecognized training argument(s): " + "; ".join(parts)


def _check_comparable(runs: list[ScalingRun], left_out: frozenset[str]) -> None:
    missing = sorted({k for r in runs for k in r.missing}, key=REQUIRED_FIELDS.index)
    if missing:
        raise ScalingUnavailable(
            "incomparable_runs", f"required training argument(s) missing from args.yaml: {', '.join(missing)}")
    unversioned = sum(r.evaluator is None for r in runs)
    if unversioned:
        raise ScalingUnavailable(
            "incomparable_runs", f"the evaluator version is not recorded for {unversioned} run(s) in {SCALING_FILE}",
            inputs=("for every run in the scaling runs file: evaluator, the package and exact version that produced its metrics",))
    _check_evaluations(runs, left_out)
    _check_repeats(runs)


def _check_evaluations(runs: list[ScalingRun], left_out: frozenset[str]) -> None:
    decision = check_group([run.evaluation for run in runs], Purpose.SCALING_RUNS, Context(left_out=left_out))
    codes = {issue.code for issue in decision.issues}
    if codes & {"package_differs", "version_differs"}:
        raise ScalingUnavailable("incomparable_runs", "the runs were evaluated with different evaluator versions", inputs=(
            "scaling runs whose metrics come from one evaluator version: train those of another version again with it",))
    if "split_hash_differs" in codes:
        raise ScalingUnavailable("incomparable_runs", "the runs were evaluated on different evaluation splits")
    if "unnamed_differs" in codes:
        raise ScalingUnavailable("incomparable_runs", f"the runs' {UNNAMED_DIFFER} of their evaluation (recorded under "
                                 "training_runs in inspector.yaml)", inputs=UNNAMED_DIFFER_INPUTS)
    if "unnamed_unrecorded" in codes:
        raise ScalingUnavailable("incomparable_runs", LEFT_OUT_UNKNOWN.format(
            sum(r.unnamed_classes is None for r in runs)), inputs=LEFT_OUT_INPUTS)
    if "class_count_differs" in codes:
        counts = sorted({r.scored_classes for r in runs if r.scored_classes is not None})
        raise ScalingUnavailable("incomparable_runs", "the dataset YAMLs of the runs name different numbers of classes "
                                 f"({', '.join(map(str, counts))})")
    if "keypoints_differ" in codes:
        raise ScalingUnavailable("incomparable_runs", "the dataset YAMLs of the runs declare different kpt_shape, which "
                                 "can change the boxes read from their label files")
    unknown_fields = {k for r in runs for k in r.conditions} - COMPARED_FIELDS
    if unknown_fields:
        raise ScalingUnavailable("incomparable_runs", _unrecognized(unknown_fields))
    fields = {k for r in runs for k in r.conditions}
    differing = sorted({*decision.fields("condition_differs"),
                        *(k for k in fields if len({canonical(r.conditions.get(k)) for r in runs}) > 1)})
    if differing:
        raise ScalingUnavailable("incomparable_runs", f"training conditions differ: {', '.join(differing)}")
    if not decision.agrees:
        raise ScalingUnavailable("incomparable_runs", SCOPE_UNKNOWN)


def _check_repeats(runs: list[ScalingRun]) -> None:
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


def _check_run_of(root: Path, entry: dict[str, Any], records: RunRecords, source: str) -> None:
    """Refuse an entry that may have been recorded for another run than the one at its path now, or for other files."""
    results, found = entry["results"], standing(root, entry, records.shown)
    if found is Standing.LINKED:
        raise ScalingUnavailable(
            "incomparable_runs", f"{results} in {source} goes through a link, which may lead to another run by now than the one that "
            "its split_hash and evaluator were recorded for",
            inputs=(f"in {source}, the path of each run's own folder, or the results_hash recorded right after its training",))
    if found is Standing.COCO_SPLIT:
        raise ScalingUnavailable(
            "incomparable_runs", f"{source} records for {results} the split hash of the COCO files that coco names in inspector.yaml, "
            "on which the run was not validated",
            inputs=((f"in {source}, the split_hash of each run's own validation split (framework.val_split_hash), recorded right "
                     "after its training"),))
    if found is Standing.CONTRADICTED:
        raise ScalingUnavailable(
            "incomparable_runs", f"more than one split_hash or evaluator is recorded for {results}, in {source}, other scaling runs "
            "files or under training_runs in inspector.yaml, so what it was evaluated on is not known",
            inputs=("the split_hash and evaluator recorded right after the training of that run, the same in every file that lists it",))
    if found is Standing.REPLACED:
        beside = "results_hash" not in entry
        _check_earlier_entry(entry, records.runs.get(run_key(root, results)) if beside else None, source)


def _check_earlier_entry(entry: dict[str, Any], record: dict[str, Any] | None, source: str) -> None:
    """Refuse an entry of a folder that held another run than the one there now, unless it says the same as the record of that one,
    which is given for an entry without a results_hash."""
    results = entry["results"]
    if record is None:
        by = source if "results_hash" in entry else "training_runs in inspector.yaml, or another entry of a scaling runs file,"
        why = f"{by} records another results_hash for {results} than the file has, so the run that is there now is not the one recorded"
    elif "evaluator" not in record:
        why = (f"training_runs in inspector.yaml records no evaluator for the run that is at {results} now, and {source} may give that of "
               "an earlier run in the folder")
    elif record["split_hash"] != entry["split_hash"] or evaluator_of(entry) not in (None, evaluator_of(record)):
        why = (f"training_runs in inspector.yaml records another split_hash or evaluator for the run that is at {results} now than "
               f"{source}")
    else:
        return
    raise ScalingUnavailable("incomparable_runs", why, inputs=(
        (f"in {source}, the split_hash, evaluator and results_hash recorded right after the training of the run that is there now, or the "
         "path of the run that was recorded"),))


def _with_record(root: Path, entry: dict[str, Any], recorded: RecordedSplits, source: str) -> dict[str, Any]:
    """The entry with the unnamed_classes recorded for its run under training_runs."""
    _check_run_of(root, entry, recorded.records, source)
    record = recorded.records.runs.get(run_key(root, entry["results"]), {})
    return {**entry, "unnamed_classes": record.get("unnamed_classes")}


def listed_runs(root: Path, relatives: Iterable[str]) -> list[dict[str, Any]]:
    """The entries of these scaling runs files. A file that cannot be read is passed over: its analysis says why."""
    root = Path(root).resolve()
    entries: list[dict[str, Any]] = []
    for relative in relatives:
        try:
            config = _load_config(root, relative)
        except ConfigError:
            continue
        entries += config["runs"] if config else []
    return entries


def _run_args(root: Path, results: str) -> dict[str, Any]:
    """The arguments of a run, as far as its args.yaml can be read."""
    csv_path = results_file(root, results)
    if csv_path is None or not contained_file(args_file(csv_path), root):
        return {}
    try:
        args = load_yaml(args_file(csv_path))
    except ValueError:
        return {}
    return args if isinstance(args, dict) else {}


def merged_its_classes(root: Path, results: str) -> bool:
    """Whether a run was validated with its classes merged into one. It then left no image out for its class."""
    return _run_args(Path(root).resolve(), results).get("single_cls") is True


def _data_yaml(root: Path, results: str) -> Path | None:
    """The dataset YAML that a run was validated with, unless it merged its classes."""
    args = _run_args(root, results)
    return named_data_yaml(root, args) if args.get("data") and args.get("single_cls") is not True else None


def label_evidence(root: Path, entries: Iterable[Mapping[str, Any]]) -> frozenset[str]:
    """The split hashes that the files of scaling runs, as they are now, show to cover label files with unnamed classes."""
    root = Path(root).resolve()
    data_yamls = dict.fromkeys(_data_yaml(root, entry["results"]) for entry in entries)
    return left_out_hashes(unnamed_val_splits(root, [path for path in data_yamls if path is not None]))


def _read_runs(root: Path, config: dict[str, Any], convergence: dict[str, Any], read_classes: bool,
               recorded: RecordedSplits) -> tuple[list[ScalingRun], ScalingUnavailable | None]:
    """The runs that can be read, and why the first of the others cannot. All are read, so that what the report says of a
    run does not depend on where the list names one that cannot be read."""
    runs, unread, files = [], None, FilesRead(root)
    for entry in config["runs"]:
        try:
            runs.append(read_scaling_run(root, _with_record(root, entry, recorded, config["source"]), config["metric_id"],
                                         convergence, files, read_classes))
        except ScalingUnavailable as unavailable:
            unread = unread or unavailable
    return runs, unread


def analyze_scaling(root: Path, relative: str = SCALING_FILE,
                    convergence: dict[str, Any] = CONVERGENCE_DEFAULTS, read_classes: bool = False,
                    recorded: RecordedSplits = NO_RECORDS) -> ScalingAnalysis:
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
        runs, unread = _read_runs(root, config, convergence, read_classes, recorded)
        if unread is not None:
            raise unread
        _check_comparable(runs, recorded.left_out)
        return _estimate(config, runs)
    except ScalingUnavailable as unavailable:
        details = {**_base_details(config, runs), **unavailable.details, "reason_code": unavailable.code}
        return ScalingAnalysis(metric=unknown("data_sufficiency", "images", str(unavailable)), details=details, inputs=unavailable.inputs)
