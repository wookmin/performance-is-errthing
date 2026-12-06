"""Data saturation estimate (PRD §8): fit A(D) = A_inf - a * D^-b to runs at several data scales."""

from __future__ import annotations

import math
import random
import re
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from analyze_dataset import DatasetRefused, train_split
from analyze_training import ACCURACY_COLUMNS, accuracy_range_error, read_results_csv
from common import ConfigError, contained_file, load_yaml, metric, schema_errors, sha256_lines, unknown

SCALING_FILE = "scaling_runs.yaml"
DEFAULTS = {"epsilon": 0.01, "min_sizes": 4, "max_extrapolation": 4, "decline_tolerance": 0.005}
B_BOUNDS = (0.01, 5.0)
GRID_POINTS = 60
REFINE_STEPS = 60
BOOTSTRAP_SAMPLES = 400
BOOTSTRAP_SEED = 0
INTERVAL_LEVEL = 0.9
MAX_BOOTSTRAP_FAILURES = 0.2
SAFE_FIELD_NAME = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
MAX_ACCURACY = 1.0
ACCURACY_TOLERANCE = 1e-9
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


class ScalingUnavailable(Exception):
    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.details = details or {}


@dataclass(frozen=True)
class PowerLaw:
    a_inf: float
    a: float
    b: float
    sse: float

    def predict(self, images: float) -> float:
        return self.a_inf - self.a * images ** -self.b

    def d_star(self, epsilon: float) -> float:
        try:
            return (self.a * (1 - 2 ** -self.b) / epsilon) ** (1 / self.b)
        except OverflowError:
            return math.inf


@dataclass(frozen=True)
class ScalingRun:
    results: str
    images: int
    subset: str
    seed: Any
    value: float
    best_epoch: int
    last_epoch: int
    split_hash: str
    evaluator: tuple[str, str] | None
    missing: tuple[str, ...]
    conditions: dict[str, Any]


@dataclass(frozen=True)
class ScalingFit:
    """The fitted curve with its bootstrap refits and resampled residuals, for values derived from the curve."""
    fit: PowerLaw
    fits: list[PowerLaw]
    noise: list[float]
    runs: list[ScalingRun]
    config: dict[str, Any]


@dataclass(frozen=True)
class ScalingAnalysis:
    metric: dict[str, Any]
    details: dict[str, Any] | None
    curve: ScalingFit | None = None


def _fit_fixed_b(points: Sequence[tuple[float, float]], b: float) -> PowerLaw | None:
    xs = [d ** -b for d, _ in points]
    ys = [a for _, a in points]
    mean_x, mean_y = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mean_x) ** 2 for x in xs)
    if sxx <= 0:
        return None
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / sxx
    if slope >= 0:
        return None
    intercept = mean_y - slope * mean_x
    sse = sum((intercept + slope * x - y) ** 2 for x, y in zip(xs, ys))
    return PowerLaw(a_inf=intercept, a=-slope, b=b, sse=sse)


def _sse(points: Sequence[tuple[float, float]], b: float) -> float:
    fit = _fit_fixed_b(points, b)
    return math.inf if fit is None else fit.sse


def fit_power_law(points: Sequence[tuple[float, float]]) -> PowerLaw | None:
    """Least-squares fit with a > 0, b inside B_BOUNDS and A_inf <= 1. None if no such interior minimum exists."""
    if len({d for d, _ in points}) < 2:
        return None
    low, high = math.log(B_BOUNDS[0]), math.log(B_BOUNDS[1])
    grid = [math.exp(low + (high - low) * i / (GRID_POINTS - 1)) for i in range(GRID_POINTS)]
    errors = [_sse(points, b) for b in grid]
    best = min(range(GRID_POINTS), key=lambda i: errors[i])
    if not math.isfinite(errors[best]) or best in (0, GRID_POINTS - 1):
        return None
    left, right = grid[best - 1], grid[best + 1]
    ratio = (math.sqrt(5) - 1) / 2
    for _ in range(REFINE_STEPS):
        c, d = right - ratio * (right - left), left + ratio * (right - left)
        if _sse(points, c) <= _sse(points, d):
            right = d
        else:
            left = c
    fit = _fit_fixed_b(points, (left + right) / 2)
    if fit is None or fit.a_inf > MAX_ACCURACY + ACCURACY_TOLERANCE:
        return None
    return replace(fit, a_inf=min(fit.a_inf, MAX_ACCURACY))


def _load_config(root: Path, relative: str) -> dict[str, Any] | None:
    path = root / relative
    if not path.exists() and not path.is_symlink():
        return None
    if not contained_file(path, root):
        raise ConfigError(f"{relative} resolves outside the project or to a protected file; it was not read")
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


def read_scaling_run(root: Path, entry: dict[str, Any], metric_id: str) -> ScalingRun:
    results = entry["results"]
    csv_path = _run_file(root, results, "results.csv", results)
    args_path = _run_file(root, str(Path(results).parent / "args.yaml"), "args.yaml", results)
    column = ACCURACY_COLUMNS[metric_id]
    try:
        rows = read_results_csv(csv_path)
        args = load_yaml(args_path)
    except ValueError as error:
        raise ScalingUnavailable("unreadable_run", f"{results}: {error}") from error
    if range_error := accuracy_range_error(rows):
        raise ScalingUnavailable("unreadable_run", f"{results}: {range_error}")
    if not isinstance(args, dict) or not args.get("data"):
        raise ScalingUnavailable("unreadable_run", f"args.yaml for {results} has no data entry")
    scored = [(value, index) for index, row in enumerate(rows) if (value := row.get(column)) is not None]
    if not scored:
        raise ScalingUnavailable("unreadable_run", f"{results} has no {column} values")
    value, best = max(scored, key=lambda item: (item[0], -item[1]))
    seed = args.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, (int, str))):
        raise ScalingUnavailable("unreadable_run", f"the seed in args.yaml for {results} is not an integer or string")
    images, subset = count_train_images(root, args, results)
    conditions = {k: v for k, v in args.items() if k not in IDENTITY_FIELDS | OUTPUT_FIELDS}
    evaluator = entry.get("evaluator")
    return ScalingRun(results=results, images=images, subset=subset, seed=seed, value=value,
                      best_epoch=_epoch(rows, best), last_epoch=_epoch(rows, len(rows) - 1),
                      split_hash=entry["split_hash"],
                      evaluator=(evaluator["package"], evaluator["version"]) if evaluator else None,
                      missing=tuple(k for k in REQUIRED_FIELDS if args.get(k) is None),
                      conditions=conditions)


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
    fraction = args.get("fraction", 1.0)
    fraction = float(fraction) if isinstance(fraction, (int, float)) and 0 < fraction <= 1 else 1.0
    images = round(len(split.images) * fraction)
    if images < 1:
        raise ScalingUnavailable("unreadable_run", f"the train split of {results} has no images")
    listed = sorted(p.relative_to(root.resolve()).as_posix() for p in split.images)
    return images, sha256_lines([*listed, f"fraction={fraction}"])


def canonical(value: Any) -> Any:
    """Order-independent, type-preserving representation for comparing YAML values."""
    if isinstance(value, dict):
        return tuple(sorted((repr(k), canonical(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(canonical(v) for v in value)
    return repr(value)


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
    for run in runs:
        key = (run.subset, repr(run.seed))
        if key in seen:
            raise ScalingUnavailable(
                "incomparable_runs", f"{seen[key]} and {run.results} use the same training subset and seed")
        seen[key] = run.results


def _decline(runs: list[ScalingRun], configured: float) -> dict[str, Any] | None:
    """The first data scale whose mean accuracy falls below the best mean of the smaller scales by more than the
    tolerance: the configured value, or twice the pooled spread of repeats when every scale has repeats."""
    by_scale: dict[int, list[float]] = {}
    for run in runs:
        by_scale.setdefault(run.images, []).append(run.value)
    tolerance = configured
    if all(len(values) >= 2 for values in by_scale.values()):
        variances = [statistics.variance(values) for values in by_scale.values()]
        tolerance = max(configured, 2 * math.sqrt(sum(variances) / len(variances)))
    best: tuple[float, int] | None = None
    for images in sorted(by_scale):
        mean = statistics.fmean(by_scale[images])
        if best is not None and mean < best[0] - tolerance:
            return {"images": images, "reference_images": best[1], "drop_pp": round(100 * (best[0] - mean), 4),
                    "tolerance_pp": round(100 * tolerance, 4)}
        if best is None or mean > best[0]:
            best = (mean, images)
    return None


def _residual_scale(points: Sequence[tuple[float, float]], fit: PowerLaw) -> list[float]:
    n = len(points)
    inflation = math.sqrt(n / (n - 3)) if n > 3 else 1.0
    return [(a - fit.predict(d)) * inflation for d, a in points]


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def percentile_interval(values: list[float]) -> dict[str, float]:
    tail = (1 - INTERVAL_LEVEL) / 2
    return {"level": INTERVAL_LEVEL, "lower": _percentile(values, tail), "upper": _percentile(values, 1 - tail)}


def _bootstrap(points: Sequence[tuple[float, float]], fit: PowerLaw) -> tuple[list[PowerLaw], list[float]]:
    """Residual bootstrap. Returns the successful refits and the resampled residuals for prediction noise."""
    rng = random.Random(BOOTSTRAP_SEED)
    residuals = _residual_scale(points, fit)
    fits, noise = [], []
    for _ in range(BOOTSTRAP_SAMPLES):
        resampled = [(d, fit.predict(d) + rng.choice(residuals)) for d, _ in points]
        refit = fit_power_law(resampled)
        if refit is not None:
            fits.append(refit)
            noise.append(rng.choice(residuals))
    return fits, noise


def _holdout(runs: list[ScalingRun], min_sizes: int) -> tuple[dict[str, Any] | None, str | None]:
    scales = sorted({r.images for r in runs})
    if len(scales) < min_sizes + 1:
        return None, f"holdout validation needs {min_sizes + 1} distinct data scales, found {len(scales)}"
    largest = scales[-1]
    kept = [(float(r.images), r.value) for r in runs if r.images != largest]
    actual = [r.value for r in runs if r.images == largest]
    fit = fit_power_law(kept)
    if fit is None:
        return None, "the fit without the largest data scale failed"
    fits, noise = _bootstrap(kept, fit)
    if not _enough(fits):
        return None, f"{BOOTSTRAP_SAMPLES - len(fits)} of {BOOTSTRAP_SAMPLES} bootstrap refits without the largest data scale failed"
    interval = percentile_interval([f.predict(largest) + e for f, e in zip(fits, noise)])
    predicted = fit.predict(largest)
    mean_actual = sum(actual) / len(actual)
    covered = sum(interval["lower"] <= a <= interval["upper"] for a in actual)
    return {
        "held_out_images": largest,
        "predicted": round(predicted, 6),
        "actual": round(mean_actual, 6),
        "error_pp": round(100 * (predicted - mean_actual), 4),
        "interval": rounded(interval),
        "coverage": round(covered / len(actual), 4),
    }, None


def _enough(fits: list[PowerLaw]) -> bool:
    return len(fits) >= BOOTSTRAP_SAMPLES * (1 - MAX_BOOTSTRAP_FAILURES)


def rounded(interval: dict[str, float], digits: int = 6) -> dict[str, float]:
    return {k: round(v, digits) for k, v in interval.items()}


def _target(config: dict[str, Any], runs: list[ScalingRun], fit: PowerLaw) -> dict[str, Any] | None:
    target = config.get("target_value")
    if target is None:
        return None
    return {"value": target, "observed_met": max(r.value for r in runs) >= target, "asymptote_met": fit.a_inf >= target}


def _base_details(config: dict[str, Any], runs: list[ScalingRun]) -> dict[str, Any]:
    return {
        "metric_id": config["metric_id"],
        "epsilon": config["epsilon"],
        "decline_tolerance": config["decline_tolerance"],
        "min_sizes": config["min_sizes"],
        "max_extrapolation": config["max_extrapolation"],
        "points": [
            {"results": r.results, "images": r.images, "seed": r.seed, "value": r.value,
             "best_epoch": r.best_epoch, "last_epoch": r.last_epoch}
            for r in sorted(runs, key=lambda r: (r.images, r.results))
        ],
        "distinct_scales": len({r.images for r in runs}),
        "max_observed_images": max((r.images for r in runs), default=None),
        "unconverged_runs": [r.results for r in runs if r.best_epoch == r.last_epoch],
        "decline": None,
        "fit": None,
        "d_star_out_of_range": None,
        "target": None,
        "holdout": None,
        "holdout_unavailable": None,
        "reason_code": None,
    }


def _estimate(config: dict[str, Any], runs: list[ScalingRun]) -> ScalingAnalysis:
    details = _base_details(config, runs)
    distinct = details["distinct_scales"]
    if distinct < config["min_sizes"]:
        raise ScalingUnavailable(
            "insufficient_scales", f"{distinct} distinct data scales, at least {config['min_sizes']} required")
    decline = _decline(runs, config["decline_tolerance"])
    if decline is not None:
        raise ScalingUnavailable(
            "non_monotonic_scaling",
            f"mean accuracy at {decline['images']} images is {decline['drop_pp']}pp below the {decline['reference_images']}-image "
            f"scale (tolerance {decline['tolerance_pp']}pp); a curve that never decreases cannot be fitted",
            details={"decline": decline})
    points = [(float(r.images), r.value) for r in runs]
    fit = fit_power_law(points)
    if fit is None:
        raise ScalingUnavailable(
            "unstable_fit", "accuracy does not follow a saturating power law with a ceiling at or below 100% "
            "over the data scales")
    fits, noise = _bootstrap(points, fit)
    if not _enough(fits):
        raise ScalingUnavailable("unstable_fit", f"{BOOTSTRAP_SAMPLES - len(fits)} of {BOOTSTRAP_SAMPLES} bootstrap refits failed")

    epsilon = config["epsilon"]
    d_star = fit.d_star(epsilon)
    samples = [f.d_star(epsilon) for f in fits]
    interval = percentile_interval(samples) if all(math.isfinite(v) for v in samples) else None
    value, reason = d_star_value(
        d_star, min(r.images for r in runs), details["max_observed_images"], config["max_extrapolation"])
    holdout, holdout_reason = _holdout(runs, config["min_sizes"])
    details.update({
        "fit": {
            "a_inf": round(fit.a_inf, 6), "a": round(fit.a, 6), "b": round(fit.b, 6),
            "residual_rmse": round(math.sqrt(fit.sse / len(points)), 6),
            "a_inf_interval": rounded(percentile_interval([f.a_inf for f in fits])),
        },
        "d_star_out_of_range": reason is not None,
        "target": _target(config, runs, fit),
        "holdout": holdout,
        "holdout_unavailable": holdout_reason,
    })
    package, version = runs[0].evaluator or ("", "")
    result = metric(
        "data_sufficiency", "images", value, status="ESTIMATED", reason=reason,
        provenance={
            "source": config["source"],
            "method": "power_law_fit",
            "evaluator": {"package": package, "version": version, "version_source": "USER_SPECIFIED"},
            "conditions": {"metric_id": config["metric_id"], "epsilon": epsilon, "runs": len(runs)},
        },
    )
    if interval is not None:
        result["uncertainty"] = {"kind": "bootstrap_interval", "level": INTERVAL_LEVEL,
                                 "lower": round(interval["lower"]), "upper": round(interval["upper"])}
    return ScalingAnalysis(metric=result, details=details,
                           curve=ScalingFit(fit=fit, fits=fits, noise=noise, runs=runs, config=config))


def d_star_value(d_star: float, smallest: int, largest: int, max_extrapolation: float) -> tuple[Any, str | None]:
    """D* as a number inside the supported range, or as a bound with the reason when it falls outside."""
    if d_star > max_extrapolation * largest:
        return {"greater_than": round(max_extrapolation * largest)}, (
            f"D* exceeds {max_extrapolation} x the largest observed scale ({largest} images); "
            "the estimate is outside the observed range")
    if d_star < smallest:
        return {"less_than": smallest}, (
            f"D* is below the smallest observed scale ({smallest} images); doubling the data gains less than "
            "epsilon already at the smallest observed scale")
    return round(d_star), None


def analyze_scaling(root: Path, relative: str = SCALING_FILE) -> ScalingAnalysis:
    """The saturation estimate from a scaling_runs.yaml-format file; run paths in it are relative to the project."""
    root = Path(root).resolve()
    config = _load_config(root, relative)
    if config is None:
        return ScalingAnalysis(
            metric=unknown("data_sufficiency", "images", f"no {SCALING_FILE} with runs at several data scales"),
            details=None)
    runs: list[ScalingRun] = []
    try:
        for entry in config["runs"]:
            runs.append(read_scaling_run(root, entry, config["metric_id"]))
        _check_comparable(runs)
        return _estimate(config, runs)
    except ScalingUnavailable as unavailable:
        details = {**_base_details(config, runs), **unavailable.details, "reason_code": unavailable.code}
        return ScalingAnalysis(metric=unknown("data_sufficiency", "images", str(unavailable)), details=details)
