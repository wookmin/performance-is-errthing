"""Ultralytics input adapter: reads YOLO training runs and turns them into the values the common engine uses."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from analyze_dataset import DatasetAnalysis, analyze_dataset, current_val_split
from analyze_scaling import NO_RECORDS, SAFE_FIELD_NAME, SCALING_FILE, RecordedSplits, analyze_scaling, read_scaling_run
from analyze_training import (
    ACCURACY_COLUMNS,
    CONVERGENCE_DEFAULTS,
    TRAINING_PROGRESS_INPUTS,
    Row,
    accuracy_metrics,
    accuracy_range_error,
    convergence_metric,
    read_results_csv,
    resolved_task,
    runtime_compatibility_metric,
    throughput_metric,
    training_progress,
    yolov5_reason,
)
from common import relpath, unknown
from comparison import Context, Evaluation, Issue, Purpose, Side, compare_conditions, decide
from evaluation_splits import UNRECORDED, CurrentSplit, EvaluationSplit, evaluation_split, left_out_hashes
from metric_definitions import metric_config
from profile_hardware import deployment_device, training_device
from run_conditions import validated_split
from run_records import UNRECORDED_EVALUATOR, recorded_evaluator, run_key, ultralytics_version
from scaling_fit import ScalingAnalysis, ScalingFit, ScalingRun, ScalingUnavailable, canonical
from scan_project import (
    BOX_TASK_RUN,
    CLASSIFY_REASON,
    OTHER_TASK,
    ProjectScan,
    TrainingRun,
    run_task,
    scan_project,
    schedule_end_effects,
    starts_from_weights,
    task_inputs,
    task_refusal,
)

SATURATION_INPUTS = [
    f"a {SCALING_FILE} listing training runs at 4 or more distinct data scales (one more for holdout validation)",
    "three or more repeats per scale with a different seed or data subset (recommended; D* needs at least two)",
    ("for every run: its results.csv and args.yaml, the validation split hash recorded right after training, "
     "and the exact evaluator version"),
]


def _is_merged(scan: ProjectScan) -> bool:
    """Whether the analyzed run merged its classes into one. It then left no image out for its class."""
    return scan.run is not None and scan.run.args.get("single_cls") is True


def _differing_fields(conditions: dict[str, Any], reference: dict[str, Any], scored: Iterable[str]) -> str | None:
    """The training conditions that differ, with those of the scored labels that were found to."""
    differing = {*scored, *(k for k in set(conditions) | set(reference)
                            if canonical(conditions.get(k)) != canonical(reference.get(k)))}
    if not differing:
        return None
    named = sorted(k for k in differing if isinstance(k, str) and SAFE_FIELD_NAME.match(k))
    unnamed = len(differing) - len(named)
    return ", ".join(named + ([f"{unnamed} field(s) with unusual names"] if unnamed else []))


CURVE_REASONS = {
    "version_unknown": UNRECORDED_EVALUATOR,
    "split_hash_unknown": "no split hash is recorded for the analyzed run under training_runs in inspector.yaml",
    "split_hash_differs": "the analyzed run's recorded split hash differs from the scaling runs'",
    "unnamed_differs": ("the label files with unnamed classes (unnamed_classes) recorded for the analyzed run are not those of "
                        "the scaling runs (recorded for them, or else shown by their files now), so they may have left out "
                        "other images"),
    "filter_scope_unknown": ("whether the analyzed run kept the same classes as the scaling runs is not known: one side has a "
                             "classes filter that is not known to keep every label"),
    "keypoints_differ": ("its dataset YAML declares another kpt_shape than the scaling runs', which can change the boxes read "
                         "from the label files"),
}


def _curve_reason(issue: Issue, scan: ProjectScan, run: ScalingRun | None, reference: ScalingRun) -> str:
    """Why the analyzed run is not placed on the curve."""
    if words := CURVE_REASONS.get(issue.code):
        return words
    if issue.field.startswith("evaluator."):
        evaluator = recorded_evaluator(scan.record)
        return f"the evaluator differs ({evaluator['package']} {evaluator['version']} vs {' '.join(reference.evaluator or ())})"
    if issue.code == "unnamed_unrecorded":
        return f"the analyzed run's {UNRECORDED}" if issue.side is Side.LEFT else (
            "images may have been left out of evaluations on the analyzed run's split (unnamed_classes), and training_runs does not "
            "say whether they were left out for the scaling runs")
    if issue.code == "class_count_differs":
        return ("the number of classes in its dataset YAML differs from the scaling runs' "
                f"({run and run.scored_classes} vs {reference.scored_classes})")
    return "the analyzed run's box type is unknown"


def _analyzed(scan: ProjectScan, source: str, metric_id: str) -> tuple[ScalingRun | None, str | None, Evaluation]:
    """The analyzed run read as a scaling run, or why it cannot be, and its evaluation as recorded for it: nothing is taken
    from the scaling runs."""
    record = scan.record or {}
    evaluator = recorded_evaluator(record)
    entry = {**record, "results": source}
    own = Evaluation(evaluator=(evaluator["package"], evaluator["version"]), split=evaluation_split(record, _is_merged(scan)),
                     conditions={})
    try:
        run = read_scaling_run(scan.root, entry, metric_id)
    except ScalingUnavailable as unavailable:
        return None, str(unavailable), own
    return run, None, replace(run.evaluation, evaluator=own.evaluator, split=own.split)


def _observed(scan: ProjectScan, curve: ScalingFit,
              left_out: frozenset[str]) -> tuple[dict[str, Any] | None, str | None]:
    """The analyzed run's training-set size and best value, only when it matches the scaling runs. The run is read
    the same way as a scaling run, so its size and training conditions are directly comparable."""
    if scan.run is None:
        return None, "no training run was analyzed"
    refusal = task_refusal(run_task(scan.run))
    if refusal:
        return None, f"{refusal}: it is not placed on a detection saturation curve"
    reference = curve.runs[0]
    source = relpath(scan.run.results_csv, scan.root)
    run, unreadable, own = _analyzed(scan, source, curve.config["metric_id"])
    beside = [other.evaluation if run else replace(other.evaluation, conditions={}, class_count=None, keypoints_read=False)
              for other in curve.runs]
    context = Context(left_out=left_out)
    decision = decide(issue for other in beside for issue in compare_conditions(
        own, other, purpose=Purpose.OBSERVED_ON_CURVE, context=context).issues)
    reasons = [_curve_reason(issue, scan, run, reference) for issue in decision.issues if issue.code != "condition_differs"]
    if run is None:
        return None, "; ".join([*dict.fromkeys(reasons), str(unreadable)])
    differing = _differing_fields(run.conditions, reference.conditions, decision.fields("condition_differs"))
    if differing:
        reasons.append(f"training conditions differ from the scaling runs: {differing}")
    if reasons:
        return None, "; ".join(dict.fromkeys(reasons))
    return {"source": source, "images": run.images, "value": run.value,
            **({"left_out_images": run.left_out} if run.left_out else {})}, None


def observed_run(scan: ProjectScan, scaling: ScalingAnalysis,
                 left_out: frozenset[str]) -> tuple[dict[str, Any] | None, str | None]:
    """The analyzed run as a point on the saturation curve, or why it cannot be placed there. left_out holds the split hashes
    known to cover label files with unnamed classes."""
    if scaling.curve is None:
        return None, None
    return _observed(scan, scaling.curve, left_out)


def _recorded_val_split(scan: ProjectScan) -> EvaluationSplit | None:
    """The split recorded for the analyzed run, when the run is known to have been validated on val."""
    if scan.run is None or validated_split(scan.run.args, ultralytics_version(recorded_evaluator(scan.record))) != "val":
        return None
    return evaluation_split(scan.record, _is_merged(scan)) if scan.record else None


def _dataset(scan: ProjectScan) -> DatasetAnalysis:
    if scan.data_yaml is None:
        return DatasetAnalysis(profile=None, reason=scan.data_yaml_reason)
    pattern = scan.config.get("leakage", {}).get("session_pattern")
    dataset = analyze_dataset(scan.root, scan.data_yaml, session_pattern=pattern)
    if dataset.profile is not None or not scan.data_alike:
        return dataset
    return replace(dataset, reason=(f"{dataset.reason}; {relpath(scan.data_yaml, scan.root)} was read as the only one of the dataset "
                                    "YAML files found with the folder and file name that the run's args.yaml gives"))


def _with_record(scan: ProjectScan, recorded: RecordedSplits) -> ProjectScan:
    """The scan with what training_runs records for the selected run."""
    if scan.run is None:
        return scan
    return replace(scan, record=recorded.records.runs.get(run_key(scan.root, relpath(scan.run.results_csv, scan.root))))


def _current_evaluator(scan: ProjectScan) -> dict[str, Any]:
    """The evaluator that the project's files name now, to be recorded for a run right after its training."""
    if scan.run is None or not scan.evaluator["version"]:
        return {}
    return {"evaluator": {name: scan.evaluator[name] for name in ("package", "version")}}


def _own_val_split(scan: ProjectScan) -> CurrentSplit | None:
    """The val split of the dataset YAML that the run names, as it is now."""
    if scan.run is None or scan.run.data_path is None or task_refusal(run_task(scan.run)):
        return None
    return current_val_split(scan.root, scan.run.data_path)


TASK_NOTES = {
    "segment": ("The run's task is segment ({source}): box_map50_95 and box_map50 are its box metrics; its mask "
                "metrics (metrics/mAP50-95(M), Ultralytics' metric for this task) are not read, and best.pt is chosen "
                "on its box and mask metrics together."),
    "pose": ("The run's task is pose ({source}): box_map50_95 and box_map50 are its box metrics; its keypoint "
             "metrics (metrics/mAP50-95(P), Ultralytics' metric for this task) are not read, and best.pt is chosen on "
             "its box and keypoint metrics together."),
    "obb": ("The run's task is obb ({source}): box_map50_95 and box_map50 are its oriented-box metrics "
            "(metrics/mAP50-95(B), Ultralytics' metric for this task), compared only with baselines whose box_type is "
            "oriented."),
}
NO_TASK_NOTE = ("{cause}, and results.csv has no column that only a segment, pose, or obb run logs: "
                "box_map50_95 and box_map50 are read from metrics/mAP50-95(B), and whether its boxes are oriented is "
                "unknown.")


def _rows_or_none(run: TrainingRun) -> list[Row]:
    try:
        return read_results_csv(run.results_csv)
    except (OSError, ValueError):
        return []


def _no_task_cause(run: TrainingRun, names_none: str) -> str:
    return run.args_problem or (names_none if run.args_yaml else "the project holds no args.yaml of the run")


def _older_log(results_txt: Path, root: Path) -> str:
    return f"{relpath(results_txt, root)} is the log of an older YOLOv5 or of YOLOv7, which is not supported"


def framework_task(scan: ProjectScan) -> dict[str, str]:
    """The run's task for the report's framework section, where it was read, and what its box metrics are when the
    task is not detect or is not known."""
    if scan.run is None:
        return {"label": f"none that is supported ({_older_log(scan.results_txt, scan.root)})"} if scan.results_txt else {}
    rows = _rows_or_none(scan.run)
    if rows and (reason := yolov5_reason(rows)):
        return {"task_note": f"The run's {reason}."}
    task, source = resolved_task(scan.run, rows)
    if task is None:
        return {"task_note": NO_TASK_NOTE.format(cause=_no_task_cause(scan.run, "args.yaml names no task"))}
    if task == OTHER_TASK or source is None:
        return {}
    note = TASK_NOTES.get(task)
    read_from = source if source == "args.yaml" else f"its results.csv columns; {_no_task_cause(scan.run, 'args.yaml names none')}"
    return {"task": task, "task_source": source,
            **({"task_note": note.format(source=read_from)} if note else {})}


def _training_unavailable(reason: str, task: str | None = None) -> dict[str, Any]:
    inputs = task_inputs(task)
    return {"reason": reason, "required_inputs": [inputs[0]] if inputs else list(TRAINING_PROGRESS_INPUTS)}


def _with_schedule(convergence: dict[str, Any], args: dict[str, Any], epochs_logged: int,
                   window: int) -> dict[str, Any]:
    """Record whether training started from loaded weights and what could change as its schedule ended, which decide
    how an early best epoch and a late rise are explained."""
    provenance = convergence.get("provenance")
    if not provenance or "conditions" not in provenance:
        return convergence
    last_epoch = max(provenance["conditions"].get("last_epoch", 0), epochs_logged)
    conditions = {**provenance["conditions"], "starts_from_weights": starts_from_weights(args),
                  "schedule_end_effects": schedule_end_effects(args, last_epoch, window)}
    return {**convergence, "provenance": {**provenance, "conditions": conditions}}


def _training(scan: ProjectScan, primary: str,
              val_split: CurrentSplit | None, left_out: frozenset[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Accuracy and convergence metrics, and the training bar, from the selected run's results.csv."""
    task = run_task(scan.run)
    refusal = task_refusal(task)
    if scan.run is None:
        reason = "no results.csv from a training run found in the project"
        if scan.results_txt:
            reason += f"; {_older_log(scan.results_txt, scan.root)}"
    elif refusal:
        reason = f"{refusal}: box mAP, convergence on it, and the training bar need {BOX_TASK_RUN}"
        if refusal == CLASSIFY_REASON:
            reason += "; classification accuracy can be given in evaluations.json"
    else:
        try:
            rows = read_results_csv(scan.run.results_csv)
            reason = yolov5_reason(rows) or accuracy_range_error(rows) or ""
        except ValueError as error:
            reason = str(error)
    if scan.run is None or reason:
        metrics = [unknown("box_map50_95", "ratio", reason), unknown("box_map50", "ratio", reason),
                   unknown("training_convergence", "state", reason)]
        return metrics, _training_unavailable(reason, task)

    params = {**CONVERGENCE_DEFAULTS, **scan.config.get("convergence", {})}
    source = relpath(scan.run.results_csv, scan.root)
    convergence = _with_schedule(convergence_metric(rows, primary, params, source), scan.run.args, len(rows),
                                 params["window"])
    metrics = [
        *accuracy_metrics(scan, rows, primary, scan.record, scan.config.get("baselines", []), val_split, left_out),
        convergence,
    ]
    state = convergence["value"] if convergence["status"] == "MEASURED" else "UNKNOWN"
    progress = training_progress(rows, primary, source, state)
    if progress is None:
        column = ACCURACY_COLUMNS[primary]
        return metrics, _training_unavailable(f"primary metric column '{column}' is missing or empty in results.csv")
    return metrics, progress


def _training_device(scan: ProjectScan) -> dict[str, Any]:
    if scan.run is None:
        return training_device({}, scan.config)
    return training_device(scan.run.args, scan.config, scan.run.args_problem)


@dataclass(frozen=True)
class UltralyticsResult:
    """What the Ultralytics adapter read from the project, in the shapes the common engine consumes."""
    root: Path
    config: dict[str, Any]
    dataset: DatasetAnalysis
    scaling: ScalingAnalysis
    training_metrics: list[dict[str, Any]]
    training_bar: dict[str, Any]
    project_metrics: list[dict[str, Any]]
    devices: list[dict[str, Any]]
    runs: dict[str, Any]
    observed: tuple[dict[str, Any] | None, str | None]
    saturation_inputs: list[str]
    task: str | None = None
    framework: dict[str, Any] = field(default_factory=dict)
    data_linked: bool = False
    data_alike: bool = False
    data_named: str | None = None  # the file name of the dataset YAML in the run's args.yaml
    current_split: CurrentSplit | None = None
    recorded_split: EvaluationSplit | None = None
    left_out: frozenset[str] = frozenset()


def inspect_ultralytics(root: Path, results_csv: Path | None = None, dataset: DatasetAnalysis | None = None,
                        recorded: RecordedSplits = NO_RECORDS) -> UltralyticsResult:
    """The project read as an Ultralytics project. A dataset given here is profiled in place of the YOLO dataset, of which then
    only the run's val split is read, for its hash. recorded holds what the project's records say of evaluation sets; the
    dataset as it is now can add to the splits known to cover label files with unnamed classes."""
    scan = _with_record(scan_project(root, results_csv, read_data_yaml=dataset is None), recorded)
    config = metric_config(scan.config, scan.config_path, scan.root)
    own = _own_val_split(scan) if dataset else None
    dataset = dataset or _dataset(scan)
    val_split = dataset.val_split if scan.data_linked else own
    left_out = recorded.left_out | left_out_hashes([None if _is_merged(scan) else val_split,
                                                    None if scan.data_linked else dataset.val_split])
    scaling = analyze_scaling(scan.root, convergence={**CONVERGENCE_DEFAULTS, **scan.config.get("convergence", {})},
                              recorded=replace(recorded, left_out=left_out))
    training_metrics, training_bar = _training(scan, config["primary_metric"], val_split, left_out)
    return UltralyticsResult(
        root=scan.root,
        config=config,
        dataset=dataset,
        scaling=scaling,
        training_metrics=training_metrics,
        training_bar=training_bar,
        project_metrics=[throughput_metric(scan.config), runtime_compatibility_metric(scan)],
        devices=[_training_device(scan), deployment_device(scan.config)],
        runs={"count": scan.run_count, "selected": relpath(scan.run.results_csv, scan.root) if scan.run else None},
        observed=observed_run(scan, scaling, left_out),
        saturation_inputs=list(SATURATION_INPUTS),
        task=run_task(scan.run),
        framework={**framework_task(scan), **_current_evaluator(scan),
                   **({"val_split_hash": own.split_hash, "val_unnamed_classes": own.unnamed_classes} if own else {})},
        data_linked=scan.data_linked,
        data_alike=scan.data_alike,
        data_named=scan.run.args.get("data") if scan.run else None,
        current_split=val_split,
        recorded_split=_recorded_val_split(scan),
        left_out=left_out,
    )


def read_scaling_runs(root: Path, relative: str, read_classes: bool, recorded: RecordedSplits = NO_RECORDS) -> ScalingAnalysis:
    """Reader for a setup's scaling_runs file, handed to the environment-best engine."""
    return analyze_scaling(root, relative, read_classes=read_classes, recorded=recorded)
