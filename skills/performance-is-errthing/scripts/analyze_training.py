"""Accuracy, convergence, runtime-compatibility, and throughput metrics from existing evidence."""

from __future__ import annotations

import csv
import math
import statistics
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any

from common import exact_decimal, exact_difference, exceeds, metric, relpath, settled, unknown
from comparison import DEFAULT_BOX_TYPE, Context, Evaluation, Issue, Kind, Purpose, Side, compare_conditions
from evaluation_conditions import class_ids
from evaluation_splits import UNNAMED_DIFFER, UNRECORDED, CurrentSplit, evaluation_split, scored_labels
from run_conditions import TASK_COLUMNS, RunConditions, run_conditions, trained_input_sizes
from run_records import UNRECORDED_EVALUATOR, recorded_evaluator, ultralytics_version
from scan_project import ProjectScan, TrainingRun, run_task
from seed_noise import SeedSd, seed_spread, stated_runs
from training_images import class_check

ACCURACY_COLUMNS = {
    "box_map50_95": "metrics/mAP50-95(B)",
    "box_map50": "metrics/mAP50(B)",
}
THROUGHPUT_CONDITIONS = ("device", "imgsz", "precision", "batch", "includes_pre_post")
SUPPORTED_ULTRALYTICS_MAJOR = 8
TORCH_MINIMUM = (1, 8)
TRAINING_PROGRESS_INPUTS = ("an Ultralytics results.csv for the analyzed run with the primary metric column filled",)

RESULTS_CSV_SCALE = "fraction"  # Ultralytics writes mAP to results.csv in [0, 1]
LOGGED_EPOCH = "epoch as logged"  # beside "epoch" in the rows of a file that counts from 0
YOLOV5_COLUMN = "metrics/mAP_0.5"
YOLOV5_REASON = ("results.csv has the columns of YOLOv5 or of code derived from it (such as YOLOv9), which is not "
                 "supported; its accuracy can be given in evaluations.json")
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
            epoch = rows[-1].get("epoch")
            if epoch is not None and (epoch < 0 or epoch % 1):
                raise ValueError(f"{path.name} line {line_number} has an epoch that is not a whole number from 0")
    if not rows:
        raise ValueError(f"{path.name} has no epochs")
    return _counted_from_one(rows)


def _counted_from_one(rows: list[Row]) -> list[Row]:
    """Number the epochs from 1, as the rules and the report do. Early ultralytics 8.0 releases count from 0."""
    if all(row.get("epoch") != 0 for row in rows):
        return rows
    return [row if (epoch := row["epoch"]) is None else {**row, "epoch": epoch + 1, LOGGED_EPOCH: epoch} for row in rows]


def yolov5_reason(rows: list[Row]) -> str | None:
    """Why a results.csv that YOLOv5 or code derived from it wrote is refused; None for any other."""
    return YOLOV5_REASON if any(column.startswith(YOLOV5_COLUMN) for column in rows[0]) else None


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


def best_accuracy(results_csv: Path, metric_id: str) -> float | None:
    """A metric at its best epoch, or None when it cannot be read."""
    column = ACCURACY_COLUMNS[metric_id]
    try:
        rows = read_results_csv(results_csv)
    except ValueError:
        return None
    best = None if accuracy_range_error(rows) else _best_index(rows, column)
    return None if best is None else rows[best][column]


def resolved_task(run: TrainingRun | None, rows: list[Row]) -> tuple[str | None, str | None]:
    """The run's task and where it was read: args.yaml, else the one results.csv column only that task logs."""
    task = run_task(run)
    if task is not None:
        return task, "args.yaml"
    found = [name for name, column in TASK_COLUMNS.items() if rows and column in rows[0]]
    return (found[0], "results.csv") if len(found) == 1 else (None, None)


def _accuracy_provenance(scan: ProjectScan, run: TrainingRun, found: RunConditions, epoch: int,
                         record: dict[str, Any]) -> dict[str, Any]:
    target: dict[str, Any] = {"split": found.split} if found.split else {}
    if "model" in run.args:
        target["model"] = str(run.args["model"])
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
        "evaluator": recorded_evaluator(record),
        "target": target,
        "conditions": conditions,
        "method": "best_epoch",
    }


def _run_evaluation(found: RunConditions, record: dict[str, Any], val_split: CurrentSplit | None) -> Evaluation:
    """The evaluation behind the run's results.csv. Its class filter is kept as args.yaml states it."""
    evaluator = recorded_evaluator(record)
    split = evaluation_split(record, found.single_cls)
    known = {"input_size": found.input_sizes or None, "box_type": found.box_type}
    unsettled = [*(["dataset.split_hash"] if found.split_issue else []),
                 *(["conditions.classes", "conditions.single_cls"] if found.classes_issue else [])]
    return Evaluation(
        evaluator=(evaluator["package"], evaluator["version"]), split=split,
        labels=scored_labels(split, val_split, class_check(ultralytics_version(evaluator))),
        conditions={"classes": found.classes, "single_cls": found.single_cls,
                    **{name: value for name, value in known.items() if value is not None}},
        unsettled=frozenset(unsettled))


def _baseline_evaluation(declared: dict[str, Any], val_split: CurrentSplit | None) -> Evaluation:
    """An inspector.yaml baseline. Without box_type, classes, or single_cls it is taken as evaluated on axis-aligned boxes and
    on every class as it is."""
    evaluator = declared["evaluator"]
    merged, classes = declared.get("single_cls", False), declared.get("classes")
    split = evaluation_split(declared, merged)
    release = class_check(ultralytics_version(evaluator))
    return Evaluation(
        evaluator=(evaluator["package"], evaluator["version"]), split=split, labels=scored_labels(split, val_split, release),
        conditions={"input_size": frozenset(trained_input_sizes(declared["imgsz"])),
                    "box_type": declared.get("box_type", DEFAULT_BOX_TYPE),
                    "classes": None if classes is None else class_ids(classes) or (), "single_cls": merged})


EVALUATION_REASONS = {
    ("package_differs", Side.BOTH): "evaluator package differs",
    ("version_unknown", Side.LEFT): UNRECORDED_EVALUATOR,
    ("split_hash_unknown", Side.LEFT): (
        "the evaluation split used by the training run is not recorded; the current dataset files may differ from those at "
        "training time (record it under training_runs in inspector.yaml)"),
    ("split_hash_unknown", Side.RIGHT): "the baseline has no evaluation split hash",
    ("split_hash_differs", Side.BOTH): "evaluation split differs",
    ("unnamed_differs", Side.BOTH): UNNAMED_DIFFER,
    ("unnamed_unrecorded", Side.LEFT): f"the run's {UNRECORDED}",
    ("unnamed_unrecorded", Side.RIGHT): f"the baseline's {UNRECORDED}",
}


def _reason(issue: Issue, run: Evaluation, baseline: Evaluation, declared: dict[str, Any], found: RunConditions) -> str:
    """One reason for the report, where a baseline that states nothing of a condition says what it is taken to be."""
    if fixed_words := EVALUATION_REASONS.get((issue.code, issue.side)):
        return fixed_words
    if issue.code == "version_differs":
        return f"evaluator version differs ({run.evaluator[1]} vs {baseline.evaluator[1]})"
    if issue.field == "dataset.split_hash":
        return f"{found.split_issue}, so its split hash does not say which images were evaluated"
    if issue.code == "unsettled":
        return str(found.classes_issue)
    name = issue.field.removeprefix("conditions.")
    if name == "input_size":
        return ("project imgsz is unknown" if issue.kind is Kind.MISSING else
                f"imgsz differs ({min(found.input_sizes)} vs {declared['imgsz']})")
    if name == "box_type" and issue.kind is Kind.MISSING:
        return ("the run's box type is unknown: args.yaml names no task or could not be read, or results.csv logs a column of "
                "a task with the other box type")
    unstated = "" if name in declared else f", as a baseline without {name} is taken"
    ours, theirs = (_condition_words(name, evaluation.conditions[name]) for evaluation in (run, baseline))
    if issue.code == "filter_scope_unknown":
        return (f"whether the evaluated classes differ is not known ({ours} vs {theirs}): the recorded split is not the current "
                "one, cannot be read, or has no matching unnamed_classes, so which classes its labels hold is not known")
    subject = {"box_type": "box type differs", "classes": "evaluated classes differ"}.get(name, f"{name} differs")
    return f"{subject} ({ours} vs {theirs}{unstated})"


def _condition_words(name: str, value: Any) -> str:
    if name == "classes":
        return "all" if value is None else ", ".join(map(str, value))
    return str(value).lower()


def _compare(run: Evaluation, found: RunConditions, declared: dict[str, Any], val_split: CurrentSplit | None,
             left_out: frozenset[str]) -> tuple[str, list[str]]:
    baseline = _baseline_evaluation(declared, val_split)
    decision = compare_conditions(run, baseline, purpose=Purpose.BASELINE, context=Context(left_out=left_out))
    reasons = [_reason(issue, run, baseline, declared, found) for issue in decision.issues]
    return decision.status.value, list(dict.fromkeys(reasons))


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


COMPARABILITY_ORDER = ("SAME_CONDITIONS", "PARTIAL", "NOT_COMPARABLE")
KEEP_ONE = "keep one per metric and conditions"
SEVERAL_MATCH = "{} baselines match every condition; " + KEEP_ONE


def _with_baseline(result: dict[str, Any], baselines: list[dict[str, Any]],
                   compare: Callable[[dict[str, Any]], tuple[str, list[str]]]) -> dict[str, Any]:
    """The comparison with the baseline whose conditions come closest, so the order of the baselines does not change
    it. When more than one matches every condition, none is chosen: the gap would depend on which."""
    compared = [(b, *compare(b["evaluation"])) for b in baselines if b["metric_id"] == result["metric_id"]]
    if not compared:
        return result
    compared.sort(key=lambda item: COMPARABILITY_ORDER.index(item[1]))
    baseline, comparability, issues = compared[0]
    matching = sum(item[1] == "SAME_CONDITIONS" for item in compared)
    if matching > 1:
        comparability = "PARTIAL"
        issues = [SEVERAL_MATCH.format(matching)]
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
    val_split: CurrentSplit | None = None,
    left_out: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """The accuracy at the best epoch. record is the run's entry under training_runs; val_split is the current val split of
    its dataset, if that is known; left_out holds the split hashes known to cover label files with unnamed classes."""
    run = scan.run
    if run is None:
        return [unknown(metric_id, "ratio", "no training run found") for metric_id in ACCURACY_COLUMNS]
    primary_column = ACCURACY_COLUMNS[primary]
    best = _best_index(rows, primary_column)
    if best is None:
        reason = f"primary metric column '{primary_column}' is missing or empty in results.csv"
        return [unknown(metric_id, "ratio", reason) for metric_id in ACCURACY_COLUMNS]

    epoch = _epoch(rows[best], best)
    found = run_conditions(run.args, run_task(run), rows, ultralytics_version(recorded_evaluator(record)))
    evaluation = _run_evaluation(found, record or {}, val_split)
    provenance = _accuracy_provenance(scan, run, found, epoch, record or {})
    results = []
    for metric_id, column in ACCURACY_COLUMNS.items():
        value = rows[best].get(column)
        if value is None:
            results.append(unknown(metric_id, "ratio", f"column '{column}' is missing or empty at epoch {epoch}"))
            continue
        measured = metric(metric_id, "ratio", value, provenance=provenance, raw_scale=RESULTS_CSV_SCALE)
        results.append(_with_baseline(measured, baselines, lambda declared: _compare(
            evaluation, found, declared, val_split, left_out)))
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
        **_epoch_note(rows, best),
    }


def _epoch_note(rows: list[Row], index: int) -> dict[str, str]:
    if LOGGED_EPOCH not in rows[index]:
        return {}
    epoch = _epoch(rows[index], index)
    return {"epoch_note": f"results.csv counts epochs from 0 and this report from 1: its epoch {epoch} is epoch {epoch - 1} "
                          "in the file."}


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


def _differing_throughput(measurement: dict[str, Any], baseline: dict[str, Any]) -> list[str]:
    ours, theirs = (Evaluation(evaluator=("inspector.yaml", None), split=evaluation_split({}),
                               conditions={k: entry[k] for k in THROUGHPUT_CONDITIONS}) for entry in (measurement, baseline))
    differing = compare_conditions(ours, theirs, purpose=Purpose.THROUGHPUT_BASELINE,
                                   context=Context(required=THROUGHPUT_CONDITIONS)).fields("condition_differs")
    return [k for k in THROUGHPUT_CONDITIONS if k in differing]


def _pick_baseline(measurement: dict[str, Any], baselines: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, int]:
    """The closest baseline, and how many match every condition."""
    exact = [b for b in baselines if not _differing_throughput(measurement, b)]
    same_device = [b for b in baselines if b["device"] == measurement["device"]]
    return next(iter(exact or same_device or baselines), None), len(exact)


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
    baseline, matching = _pick_baseline(measurement, config.get("throughput_baselines") or [])
    if baseline is None:
        return result

    differing = _differing_throughput(measurement, baseline)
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
    if matching > 1:
        return {**result, "comparability": "PARTIAL", "baseline": record, "reason": SEVERAL_MATCH.format(matching)}
    gap = round(measurement["fps"] - baseline["fps"], 4)
    return {**result, "comparability": "SAME_CONDITIONS", "baseline": record, "gap_fps": gap}
