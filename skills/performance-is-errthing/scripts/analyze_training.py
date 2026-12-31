"""Accuracy, convergence, runtime-compatibility, and throughput metrics from existing evidence."""

from __future__ import annotations

import csv
import math
import statistics
from fractions import Fraction
from pathlib import Path
from typing import Any

from analyze_dataset import class_count
from common import exact_decimal, exact_difference, exceeds, metric, relpath, settled, unknown, version_key
from evaluation_conditions import class_ids, keeps_every_class
from evaluation_splits import UNNAMED_DIFFER, UNRECORDED, EvaluationSplit, evaluation_split, leaves_open, unnamed_differ
from run_conditions import TASK_COLUMNS, run_conditions, trained_input_sizes
from scan_project import ProjectScan, TrainingRun, run_task
from seed_noise import SeedSd, seed_spread, stated_runs

ACCURACY_COLUMNS = {
    "box_map50_95": "metrics/mAP50-95(B)",
    "box_map50": "metrics/mAP50(B)",
}
THROUGHPUT_CONDITIONS = ("device", "imgsz", "precision", "batch", "includes_pre_post")
SUPPORTED_ULTRALYTICS_MAJOR = 8
TORCH_MINIMUM = (1, 8)
TRAINING_PROGRESS_INPUTS = ("an Ultralytics results.csv for the analyzed run with the primary metric column filled",)

RESULTS_CSV_SCALE = "fraction"  # Ultralytics writes mAP to results.csv in [0, 1]
Row = dict[str, float | None]


def read_results_csv(path: Path) -> list[Row]:
    """Parse an Ultralytics results.csv. Raises ValueError if the file cannot be read, is not CSV, or is empty or
    non-numeric."""
    try:
        return _read_rows(path)
    except OSError as error:
        raise ValueError(f"{path.name} could not be read") from error
    except csv.Error as error:
        raise ValueError(f"{path.name} is not a readable CSV file") from error


def _read_rows(path: Path) -> list[Row]:
    with path.open(newline="", encoding="utf-8-sig", errors="replace") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if not header:
            raise ValueError(f"{path.name} is empty")
        columns = [h.strip() for h in header]
        rows: list[Row] = []
        for line_number, values in enumerate(reader, start=2):
            if not any(v.strip() for v in values):
                continue
            if len(values) != len(columns):
                raise ValueError(f"{path.name} line {line_number} has {len(values)} fields, expected {len(columns)}")
            rows.append({c: _to_float(v, path, line_number) for c, v in zip(columns, values)})
    if not rows:
        raise ValueError(f"{path.name} has no epochs")
    return rows


def accuracy_range_error(rows: list[Row]) -> str | None:
    """Reason to refuse a results.csv whose accuracy columns hold values outside [0, 1]; None if all are in range."""
    for column in ACCURACY_COLUMNS.values():
        for index, row in enumerate(rows):
            value = row.get(column)
            if value is not None and not 0 <= value <= 1:
                return f"column '{column}' has a value outside [0, 1] at epoch {_epoch(row, index)}"
    return None


def _to_float(value: str, path: Path, line_number: int) -> float | None:
    text = value.strip()
    if text == "":
        return None
    try:
        number = float(text)
    except ValueError as error:
        raise ValueError(f"{path.name} line {line_number} has a non-numeric value") from error
    return number if math.isfinite(number) else None


def _epoch(row: Row, index: int) -> int:
    value = row.get("epoch")
    return int(value) if value is not None else index + 1


def _best_index(rows: list[Row], column: str) -> int | None:
    values = [(r.get(column), i) for i, r in enumerate(rows)]
    present = [(v, i) for v, i in values if v is not None]
    if not present:
        return None
    best = max(v for v, _ in present)
    return min(i for v, i in present if v == best)


def resolved_task(run: TrainingRun | None, rows: list[Row]) -> tuple[str | None, str | None]:
    """The run's task and where it was read: args.yaml, else the one results.csv column only that task logs."""
    task = run_task(run)
    if task is not None:
        return task, "args.yaml"
    found = [name for name, column in TASK_COLUMNS.items() if rows and column in rows[0]]
    return (found[0], "results.csv") if len(found) == 1 else (None, None)


def _dataset_classes(scan: ProjectScan) -> int | None:
    """The number of classes of the dataset the analyzed run names, when its YAML was read."""
    return class_count(scan.data_yaml) if scan.data_linked and scan.data_yaml is not None else None


def _accuracy_provenance(scan: ProjectScan, run: TrainingRun, rows: list[Row], epoch: int, record: dict[str, Any],
                         classes: int | None) -> dict[str, Any]:
    args = run.args
    found = run_conditions(args, run_task(run), rows, scan.evaluator["version"]).among(classes)
    target: dict[str, Any] = {"split": found.split} if found.split else {}
    if "model" in args:
        target["model"] = str(args["model"])
    if scan.data_linked and scan.data_yaml is not None:
        target["dataset"] = relpath(scan.data_yaml, scan.root)
    if record:
        target |= {name: record[name] for name in ("split_hash", "unnamed_classes") if name in record}
        target["split_hash_source"] = "USER_SPECIFIED"
    conditions: dict[str, Any] = {"epoch": epoch}
    if found.input_sizes:
        conditions["imgsz"] = min(found.input_sizes)
    stated = {"box_type": found.box_type, "classes": None if found.classes is None else list(found.classes),
              "single_cls": found.single_cls or None, "evaluation_split_issue": found.split_issue,
              "evaluated_classes_issue": found.classes_issue}
    conditions |= {name: value for name, value in stated.items() if value is not None}
    return {
        "source": relpath(run.results_csv, scan.root),
        "evaluator": scan.evaluator,
        "target": target,
        "conditions": conditions,
        "method": "best_epoch",
    }


def _class_issues(conditions: dict[str, Any], evaluation: dict[str, Any],
                  count: int | None) -> tuple[list[str], list[str]]:
    """Which of the labels each side scored: the mismatches, and what is not known. A baseline that states nothing is
    taken as scored on every class as it is. count is the number of classes of the run's dataset, if known."""
    if issue := conditions.get("evaluated_classes_issue"):
        return [], [issue]

    def named(classes: list[int] | None) -> str:
        ids = None if classes is None else class_ids(classes) or ()
        return "all" if ids is None or keeps_every_class(ids, count) else ", ".join(map(str, ids))

    def unstated(name: str) -> str:
        return "" if name in evaluation else f", as a baseline without {name} is taken"

    mismatched, unsettled = [], []
    ours, theirs = named(conditions.get("classes")), named(evaluation.get("classes"))
    if ours != theirs and count is None and "all" in (ours, theirs):
        unsettled.append(f"whether the evaluated classes differ is not known ({ours} vs {theirs}): the number of classes "
                        "of the run's dataset could not be read")
    elif ours != theirs:
        mismatched.append(f"evaluated classes differ ({ours} vs {theirs}{unstated('classes') if theirs == 'all' else ''})")
    merged, baseline_merged = conditions.get("single_cls", False), evaluation.get("single_cls", False)
    if merged != baseline_merged:
        mismatched.append(f"single_cls differs ({str(merged).lower()} vs {str(baseline_merged).lower()}"
                          f"{unstated('single_cls')})")
    return mismatched, unsettled


def _compare(provenance: dict[str, Any], baseline: dict[str, Any], version_conflict: str | None,
             classes: int | None, val_split: EvaluationSplit | None) -> tuple[str, list[str]]:
    evaluation = baseline["evaluation"]
    evaluator = provenance["evaluator"]
    partial, mismatched = [], []

    if evaluator["version_source"] == "UNKNOWN":
        partial.append("project evaluator version is unknown" + (f": {version_conflict}" if version_conflict else ""))
    elif evaluation["evaluator"]["package"] != evaluator["package"]:
        mismatched.append("evaluator package differs")
    elif version_key(evaluation["evaluator"]["version"]) != version_key(evaluator["version"]):
        partial.append(
            f"evaluator version differs ({evaluator['version']} vs {evaluation['evaluator']['version']})"
        )

    imgsz = provenance["conditions"].get("imgsz")
    if imgsz is None:
        partial.append("project imgsz is unknown")
    elif trained_input_sizes(imgsz).isdisjoint(trained_input_sizes(evaluation["imgsz"])):
        mismatched.append(f"imgsz differs ({imgsz} vs {evaluation['imgsz']})")

    box_type, baseline_box = provenance["conditions"].get("box_type"), evaluation.get("box_type", "axis_aligned")
    if box_type is None:
        partial.append("the run's box type is unknown: args.yaml names no task or could not be read, or results.csv logs "
                       "a column of a task with the other box type")
    elif box_type != baseline_box:
        unstated = "" if "box_type" in evaluation else ", as a baseline without box_type is taken"
        mismatched.append(f"box type differs ({box_type} vs {baseline_box}{unstated})")

    differing, unknown_classes = _class_issues(provenance["conditions"], evaluation, classes)
    mismatched += differing
    partial += unknown_classes

    ours = evaluation_split(provenance["target"], provenance["conditions"].get("single_cls", False))
    theirs = evaluation_split(evaluation, evaluation.get("single_cls", False))
    if not ours.split_hash:
        partial.append("the evaluation split used by the training run is not recorded; the current dataset files "
                       "may differ from those at training time (record it under training_runs in inspector.yaml)")
    elif not theirs.split_hash:
        partial.append("the baseline has no evaluation split hash")
    elif ours.split_hash != theirs.split_hash:
        mismatched.append("evaluation split differs")
    elif unnamed_differ(ours, theirs):
        mismatched.append(UNNAMED_DIFFER)
    partial += [f"the {side}'s {UNRECORDED}" for side, split, other in (("run", ours, theirs), ("baseline", theirs, ours))
                if split.split_hash and (leaves_open(split, other) or leaves_open(split, val_split))]

    if issue := provenance["conditions"].get("evaluation_split_issue"):
        partial.append(f"{issue}, so its split hash does not say which images were evaluated")

    if mismatched:
        return "NOT_COMPARABLE", mismatched + partial
    if partial:
        return "PARTIAL", partial
    return "SAME_CONDITIONS", []


def _baseline_record(baseline: dict[str, Any]) -> dict[str, Any]:
    record: dict[str, Any] = {"value": baseline["value"], "source": baseline["source"]}
    if "seed_sd" in baseline:
        record["seed_sd"] = baseline["seed_sd"]
    if "seed_sd_runs" in baseline:
        record["seed_sd_runs"] = stated_runs(baseline)
    evaluation = baseline["evaluation"]
    if evaluation.get("split_hash"):
        record["evaluation"] = {
            "evaluator": {**evaluation["evaluator"], "version_source": "USER_SPECIFIED"},
            "split_hash": evaluation["split_hash"],
            "imgsz": evaluation["imgsz"],
            **{name: evaluation[name] for name in ("unnamed_classes", "box_type", "classes", "single_cls")
               if name in evaluation},
        }
    return record


def training_record(scan: ProjectScan) -> dict[str, Any] | None:
    """What the user recorded for the selected run under training_runs when it was trained, with its split hash."""
    if scan.run is None:
        return None
    selected = relpath(scan.run.results_csv, scan.root)
    return next((r for r in scan.config.get("training_runs", []) if r["results"] == selected), None)


COMPARABILITY_ORDER = ("SAME_CONDITIONS", "PARTIAL", "NOT_COMPARABLE")


def _with_baseline(result: dict[str, Any], baselines: list[dict[str, Any]], version_conflict: str | None,
                   classes: int | None, val_split: EvaluationSplit | None) -> dict[str, Any]:
    """The comparison with the baseline whose conditions come closest, so the order of the baselines does not change
    it. When more than one matches every condition, none is chosen: the gap would depend on which."""
    compared = [(b, *_compare(result["provenance"], b, version_conflict, classes, val_split)) for b in baselines
                if b["metric_id"] == result["metric_id"]]
    if not compared:
        return result
    compared.sort(key=lambda item: COMPARABILITY_ORDER.index(item[1]))
    baseline, comparability, issues = compared[0]
    matching = sum(item[1] == "SAME_CONDITIONS" for item in compared)
    if matching > 1:
        comparability = "PARTIAL"
        issues = [f"{matching} baselines match every condition; keep one per metric and conditions"]
    same = comparability == "SAME_CONDITIONS"
    compared_result = {**result, "comparability": comparability, "baseline": _baseline_record(baseline), "gap_pp": None,
                       "reason": "; ".join(issues) or None}
    if not same:
        return compared_result
    difference = 100 * exact_difference(result["value"], baseline["value"])
    if "seed_sd" not in baseline:
        return {**compared_result, "gap_pp": settled(difference, 0.0)[0]}
    seed = SeedSd(baseline["seed_sd"], stated_runs(baseline))
    limit, within = seed_spread(result["value"], baseline["value"], seed)
    gap, limit_pp = settled(difference, 100 * limit)
    return {**compared_result, "gap_pp": gap,
            "seed_spread": {"sd_pp": settled(100 * seed.sd, 0.0)[0], "sd_runs": seed.runs, "limit_pp": limit_pp,
                            "within": within}}


def accuracy_metrics(
    scan: ProjectScan,
    rows: list[Row],
    primary: str,
    record: dict[str, Any] | None,
    baselines: list[dict[str, Any]],
    val_split: EvaluationSplit | None = None,
) -> list[dict[str, Any]]:
    """The accuracy at the best epoch. record is the run's entry under training_runs; val_split is the current val split of
    its dataset, if that is known."""
    run = scan.run
    if run is None:
        return [unknown(metric_id, "ratio", "no training run found") for metric_id in ACCURACY_COLUMNS]
    primary_column = ACCURACY_COLUMNS[primary]
    best = _best_index(rows, primary_column)
    if best is None:
        reason = f"primary metric column '{primary_column}' is missing or empty in results.csv"
        return [unknown(metric_id, "ratio", reason) for metric_id in ACCURACY_COLUMNS]

    epoch, classes = _epoch(rows[best], best), _dataset_classes(scan)
    results = []
    for metric_id, column in ACCURACY_COLUMNS.items():
        value = rows[best].get(column)
        if value is None:
            results.append(unknown(metric_id, "ratio", f"column '{column}' is missing or empty at epoch {epoch}"))
            continue
        provenance = _accuracy_provenance(scan, run, rows, epoch, record or {}, classes)
        measured = metric(metric_id, "ratio", value, provenance=provenance, raw_scale=RESULTS_CSV_SCALE)
        results.append(_with_baseline(measured, baselines, scan.evaluator_conflict, classes, val_split))
    return results


def _slope(values: list[float]) -> float:
    count = len(values)
    if count < 2:
        return 0.0
    mean_x, mean_y = (count - 1) / 2, sum(values) / count
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in enumerate(values))
    denominator = sum((x - mean_x) ** 2 for x in range(count))
    return numerator / denominator


def _window_rise(tail: list[Fraction]) -> Fraction:
    """Mean of the window's later half minus the mean of its earlier half (middle value skipped if odd)."""
    half = len(tail) // 2
    return (sum(tail[-half:], Fraction(0)) - sum(tail[:half], Fraction(0))) / half


def _losses(rows: list[Row], split: str) -> list[float] | None:
    """Per-epoch sum of every loss column the run logged for the split (box, cls and dfl for detection; segment, pose
    and obb runs log more), or None when there is none or any epoch lacks one of them."""
    columns = sorted({c for row in rows for c in row if c.startswith(f"{split}/") and c.endswith("_loss")})
    if not columns:
        return None
    losses = []
    for row in rows:
        parts = [row.get(c) for c in columns]
        if any(p is None for p in parts):
            return None
        losses.append(sum(p for p in parts if p is not None))
    return losses


def _val_loss_min_epoch(rows: list[Row]) -> int | None:
    losses = _losses(rows, "val")
    if not losses:
        return None
    minimum = min(range(len(losses)), key=lambda i: (losses[i], i))
    return _epoch(rows[minimum], minimum)


# The window and delta the overfitting rule was validated with (docs/validation/real-cases.md, section 7). They do not
# follow the convergence settings.
OVERFIT_WINDOW, OVERFIT_DELTA = 10, 0.002


def _overfitting(rows: list[Row], values: list[float], best: int) -> tuple[bool, dict[str, Any] | None]:
    """Compare the last OVERFIT_WINDOW epochs with the OVERFIT_WINDOW epochs centred on the best one (PRD §6.6)."""
    window, delta = OVERFIT_WINDOW, OVERFIT_DELTA
    if best + 1 <= window or len(values) - 1 - best < window:
        return False, None
    peak = slice(max(0, best - window // 2), best + window // 2)
    recent = slice(len(values) - window, len(values))

    def medians(peak_series: list[float] | None, recent_series: list[float] | None) -> dict[str, float] | None:
        if peak_series is None or recent_series is None:
            return None
        return {"peak": round(statistics.median(peak_series), 6), "recent": round(statistics.median(recent_series), 6)}

    val = medians(_losses(rows[peak], "val"), _losses(rows[recent], "val"))
    train = medians(_losses(rows[peak], "train"), _losses(rows[recent], "train"))
    accuracy = medians(values[peak], values[recent])
    if val is None or train is None or accuracy is None:
        return False, None
    evidence = {
        "window": window,
        "delta": delta,
        "best_epoch": _epoch(rows[best], best),
        "peak_epochs": [_epoch(rows[peak.start], peak.start), _epoch(rows[peak.stop - 1], peak.stop - 1)],
        "recent_epochs": [_epoch(rows[recent.start], recent.start), _epoch(rows[-1], len(rows) - 1)],
        "accuracy": accuracy,
        "val_loss": val,
        "train_loss": train,
    }
    suspected = (round(accuracy["peak"] - accuracy["recent"], 6) > delta
                 and val["recent"] > val["peak"]
                 and train["recent"] < train["peak"])
    return suspected, evidence


CONVERGENCE_DEFAULTS = {"min_epochs": 10, "window": 10, "delta": 0.002}


def is_converged(rows: list[Row], primary: str, params: dict[str, Any] = CONVERGENCE_DEFAULTS) -> bool | None:
    """The §6.6 verdict for one run's results, or None when it cannot be judged (too few epochs)."""
    result = convergence_metric(rows, primary, params, "")
    return None if result["status"] != "MEASURED" else result["value"] == "MET"


def _shown(value: Fraction) -> float:
    """A nonnegative change to 6 significant digits, 0 for a fall."""
    return float(f"{float(max(value, Fraction(0))):.6g}")


def _last_near_best(values: list[float], best: int, delta: float) -> int:
    """The last index whose value is within delta of the best: later epochs that reach the best again count."""
    return max(i for i, v in enumerate(values) if not exceeds(values[best], v, delta))


def convergence_metric(rows: list[Row], primary: str, params: dict[str, Any], source: str) -> dict[str, Any]:
    window, delta, min_epochs = params["window"], params["delta"], params["min_epochs"]
    column = ACCURACY_COLUMNS[primary]
    raw = [r.get(column) for r in rows]
    values = [v for v in raw if v is not None]
    if len(values) != len(raw):
        return unknown("training_convergence", "state", f"primary metric column '{column}' is missing or incomplete")
    best = max(range(len(values)), key=lambda i: (values[i], -i)) if values else 0
    required = max(min_epochs, window + 1)
    if len(values) < required:
        result = unknown("training_convergence", "state", f"only {len(values)} epochs logged; {required} required")
        overfitting, evidence = _overfitting(rows, values, best) if values else (False, None)
        if overfitting:
            result["provenance"] = {"source": source, "method": "overfitting_only", "conditions": {
                "metric_id": primary, "overfitting_suspected": True, "overfitting_evidence": evidence}}
        return result

    tail = values[-window:]
    exact_tail = [exact_decimal(v) for v in tail]
    improvement = max(exact_tail) - exact_decimal(max(values[:-window]))
    rise = _window_rise(exact_tail)
    overfitting, overfitting_evidence = _overfitting(rows, values, best)
    near = _last_near_best(values, best, delta)
    conditions = {
        "metric_id": primary,
        "window": window,
        "delta": delta,
        "max_improvement": _shown(improvement),
        "window_rise": _shown(rise),
        "slope_per_epoch": round(_slope(tail), 6),
        "overfitting_suspected": overfitting,
        "overfitting_evidence": overfitting_evidence,
        "val_loss_min_epoch": _val_loss_min_epoch(rows),
        "best_epoch": _epoch(rows[best], best),
        "last_near_best_epoch": _epoch(rows[near], near),
        "best_value": values[best],
        "last_epoch": _epoch(rows[-1], len(rows) - 1),
        "last_value": values[-1],
    }
    state = "MET" if max(improvement, rise) <= exact_decimal(delta) else "NOT_MET"
    return metric(
        "training_convergence",
        "state",
        state,
        provenance={"source": source, "method": "window_max_improvement_and_rise", "conditions": conditions},
    )


def training_progress(rows: list[Row], primary: str, source: str, convergence: str) -> dict[str, Any] | None:
    """First logged and best values of the primary metric for the training bar (PRD §9.2); None without values."""
    column = ACCURACY_COLUMNS[primary]
    logged = [(index, row[column]) for index, row in enumerate(rows) if row.get(column) is not None]
    best = _best_index(rows, column)
    if not logged or best is None:
        return None
    first_index, first_value = logged[0]
    last_index, last_value = logged[-1]
    best_value = rows[best][column]
    assert first_value is not None and best_value is not None and last_value is not None
    return {
        "metric_id": primary,
        "source": source,
        "start": {"epoch": _epoch(rows[first_index], first_index), "value": first_value},
        "best": {"epoch": _epoch(rows[best], best), "value": best_value},
        "last": {"epoch": _epoch(rows[last_index], last_index), "value": last_value},
        "gain_pp": round(100 * (best_value - first_value), 4),
        "epochs_logged": len(rows),
        "convergence": convergence,
        "best_is_last_epoch": best == len(rows) - 1,
    }


def _version_tuple(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("+")[0].split(".")[:3] if part.isdigit())


def runtime_compatibility_metric(scan: ProjectScan) -> dict[str, Any]:
    ultralytics, torch = scan.evaluator.get("version"), scan.torch_version.get("version")
    if not ultralytics and not torch:
        conflicts = [conflict for conflict in (scan.evaluator_conflict, scan.torch_conflict) if conflict]
        return unknown(
            "runtime_compatibility",
            "state_by_check",
            "; ".join(conflicts) or
            "no exact ultralytics or torch version declared in a lockfile, pinned requirements, or project virtualenv",
        )
    checks = {
        "ultralytics_supported_range": "UNVERIFIED",
        "torch_meets_ultralytics_minimum": "UNVERIFIED",
        "operators": "UNVERIFIED",
    }
    if ultralytics:
        major = _version_tuple(ultralytics)[0]
        checks["ultralytics_supported_range"] = "SUPPORTED" if major == SUPPORTED_ULTRALYTICS_MAJOR else "UNSUPPORTED"
    if torch:
        checks["torch_meets_ultralytics_minimum"] = (
            "SUPPORTED" if _version_tuple(torch)[:2] >= TORCH_MINIMUM else "UNSUPPORTED"
        )
    sources = ", ".join(relpath(p, scan.root) for p in scan.version_files)
    return metric(
        "runtime_compatibility",
        "state_by_check",
        checks,
        provenance={
            "source": sources,
            "method": "declared_version_check",
            "conditions": {"ultralytics": ultralytics, "torch": torch},
        },
    )


def _pick_baseline(measurement: dict[str, Any], baselines: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not baselines:
        return None
    exact = [b for b in baselines if all(b[k] == measurement[k] for k in THROUGHPUT_CONDITIONS)]
    same_device = [b for b in baselines if b["device"] == measurement["device"]]
    return (exact or same_device or baselines)[0]


def throughput_metric(config: dict[str, Any]) -> dict[str, Any]:
    measurements = config.get("throughput_measurements") or []
    if not measurements:
        return unknown("throughput", "fps", "no throughput_measurements in inspector.yaml")
    measurement = measurements[0]
    conditions = {k: measurement[k] for k in THROUGHPUT_CONDITIONS}
    result = metric(
        "throughput",
        "fps",
        measurement["fps"],
        provenance={"source": measurement["source"], "method": "user_reported", "conditions": conditions},
    )
    baseline = _pick_baseline(measurement, config.get("throughput_baselines") or [])
    if baseline is None:
        return result

    differing = [k for k in THROUGHPUT_CONDITIONS if baseline[k] != measurement[k]]
    record = {
        "value": baseline["fps"],
        "source": baseline["source"],
        "conditions": {k: baseline[k] for k in THROUGHPUT_CONDITIONS},
    }
    if differing:
        return {
            **result,
            "comparability": "NOT_COMPARABLE",
            "baseline": record,
            "reason": "conditions differ: " + ", ".join(differing),
        }
    gap = round(measurement["fps"] - baseline["fps"], 4)
    return {**result, "comparability": "SAME_CONDITIONS", "baseline": record, "gap_fps": gap}
