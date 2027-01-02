"""Detectron2 and MMDetection input adapters: read the COCO evaluations in their JSON-lines training logs.

Supported formats (PRD §10.9, stage 5), checked against published model-zoo logs and read by hand:
- Detectron2 `metrics.json`, written by JSONWriter. COCO box AP is reported on 0-100, and each line carries its
  `iteration`.
- MMDetection 3.x `vis_data/scalars.json`, written by MMEngine's LocalVisBackend. COCO box mAP is reported on 0-1.
  The logged `step` is an epoch or an iteration depending on a runner setting the log does not record, so
  evaluations are counted instead.

Only these log files are read. Python config files (Detectron2 LazyConfig, MMEngine configs) are never read,
imported, or executed.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from common import (
    ConfigError,
    contained_file,
    first_json_line,
    is_readable,
    is_within,
    listed,
    metric,
    observation,
    relpath,
    status_denied,
    unknown,
)
from cross_validation import folds_of
from run_choice import choose_run, is_ultralytics_log, without_copies
from scan_project import find_package_version, walk_project

ULTRALYTICS, DETECTRON2, MMDETECTION = "ultralytics", "detectron2", "mmdetection"
FRAMEWORK_LABELS = {ULTRALYTICS: "Ultralytics YOLO", DETECTRON2: "Detectron2", MMDETECTION: "MMDetection"}
MAX_LOG_BYTES = 256 * 1024 * 1024
MAX_LOG_RECORDS = 500
UNRECORDED = "unrecorded"
RUN_FILES = ("results.csv", "metrics.json", "vis_data/scalars.json")
COMMAND_LINE, INSPECTOR_YAML = "command_line", "inspector_yaml"


@dataclass(frozen=True)
class LogFormat:
    framework: str
    package: str
    file_name: str
    parent: str | None
    marker: str
    keys: dict[str, str]
    raw_scale: str
    step_key: str | None
    step_unit: str
    convergence_reason: str


FORMATS = {
    DETECTRON2: LogFormat(
        DETECTRON2, "detectron2", "metrics.json", None, "iteration",
        {"box_map50_95": "bbox/AP", "box_map50": "bbox/AP50"}, "percent", "iteration", "iteration",
        "training convergence is judged over epochs; Detectron2's metrics.json records evaluations by iteration"),
    MMDETECTION: LogFormat(
        MMDETECTION, "mmdet", "scalars.json", "vis_data", "step",
        {"box_map50_95": "coco/bbox_mAP", "box_map50": "coco/bbox_mAP_50"}, "fraction", None, "evaluation_index",
        ("training convergence is judged over epochs; MMDetection's scalars.json does not record whether an "
         "evaluation's step is an epoch or an iteration")),
}


@dataclass(frozen=True)
class Selection:
    name: str
    path: Path | None
    detected: dict[str, int]
    selected_by: str
    unreadable: tuple[Path, ...] = ()
    undated: tuple[Path, ...] = ()
    folds: tuple[Path, ...] = ()  # the run and those that are other folds of its cross-validation


def _is_named_as_log(path: Path, log: LogFormat) -> bool:
    return path.name == log.file_name and (log.parent is None or path.parent.name == log.parent)


def _is_named_as_any_log(path: Path) -> bool:
    return any(_is_named_as_log(path, log) for log in FORMATS.values())


def _is_log(path: Path, log: LogFormat) -> bool:
    if not _is_named_as_log(path, log):
        return False
    entry = first_json_line(path)
    return isinstance(entry, dict) and log.marker in entry


def _framework_of(path: Path) -> str | None:
    if path.name == "results.csv":
        return ULTRALYTICS if is_ultralytics_log(path) else None
    return next((name for name, log in FORMATS.items() if _is_log(path, log)), None)


def _chosen_file(root: Path, run: str, label: str) -> Path:
    """The run file the user named, or its single run file if a directory was named. Raises ConfigError."""
    path = Path(run) if Path(run).is_absolute() else root / run
    if status_denied(path):
        raise ConfigError(f"{label} could not be read")
    if path.is_dir():
        if not is_within(path, root):
            raise ConfigError(f"{label} is not inside the project")
        if any(status_denied(path / name) for name in RUN_FILES):
            raise ConfigError(f"{label} is a directory whose files could not be read")
        present = [path / name for name in RUN_FILES if (path / name).is_file()]
        if any(not contained_file(f, root) for f in present):
            raise ConfigError(f"{label} holds a run file that is not inside the project, or is a protected file")
        files = [f for f in present if _framework_of(f)]
        if not files:
            raise ConfigError(f"{label} is a directory with no run file (results.csv, a Detectron2 metrics.json, or "
                              "an MMDetection vis_data/scalars.json)")
        if len(files) > 1:
            raise ConfigError(f"{label} is a directory with more than one run file; name the file instead")
        path = files[0]
    elif not path.is_file():
        raise ConfigError(f"{label} is not a file or directory")
    if not contained_file(path, root):
        raise ConfigError(f"{label} is not inside the project, or is a protected file")
    if path.name == "results.csv" and not is_ultralytics_log(path):
        raise ConfigError(f"{label} is not a run file: its columns are not those of a training log")
    if _framework_of(path) is None:
        raise ConfigError(f"{label} is not a run file: name a results.csv, a Detectron2 metrics.json, or an "
                          "MMDetection vis_data/scalars.json")
    return path


def detect_framework(root: Path, run: str | None = None, selected_by: str = INSPECTOR_YAML) -> Selection:
    """The run named by the user, else the one choose_run takes of all frameworks' run files. Ultralytics when
    no run file is found. A named run that cannot be used raises ConfigError; the newest run never replaces it.
    Without a named run, unreadable lists the directories and run files that could not be read, as the newest run may be
    there."""
    root = Path(root).resolve()
    candidates: dict[str, list[Path]] = {ULTRALYTICS: [], DETECTRON2: [], MMDETECTION: []}
    unreadable: list[Path] = []
    for directory, files, denied in walk_project(root, unreadable.append):
        unreadable += [path for path in (directory / name for name in denied)
                       if path.name == "results.csv" or _is_named_as_any_log(path)]
        for name in files:
            path = directory / name
            if name == "results.csv" and is_ultralytics_log(path):
                candidates[ULTRALYTICS].append(path)
            elif _is_named_as_any_log(path) and not is_readable(path):
                unreadable.append(path)
            for name_, log in FORMATS.items():
                if _is_log(path, log):
                    candidates[name_].append(path)
    candidates[ULTRALYTICS] = without_copies(candidates[ULTRALYTICS])
    detected = {name: len(paths) for name, paths in candidates.items()}
    if run is not None:
        label = "--run" if selected_by == COMMAND_LINE else "inspector.yaml: run"
        path = _chosen_file(root, run, label)
        name = _framework_of(path) or ULTRALYTICS
        return Selection(name, path, detected, selected_by, folds=folds_of(path.resolve(), candidates[name]))
    frameworks = {path: name for name, paths in candidates.items() for path in paths}
    choice = choose_run(frameworks)
    closed = tuple(sorted(unreadable))
    if choice is None:
        return Selection(ULTRALYTICS, None, detected, "none", closed)
    name = frameworks[choice.path]
    return Selection(name, choice.path, detected, choice.selected_by, closed, choice.undated,
                     folds_of(choice.path, candidates[name]))


@dataclass(frozen=True)
class Evaluation:
    line: int
    step: int
    values: dict[str, Any]


class _CutOff(Exception):
    """The log ends inside a line, as when training was killed while it was written."""


def _entry(text: str, number: int, log: LogFormat) -> dict[str, Any]:
    try:
        entry = json.loads(text)
    except (ValueError, RecursionError) as error:
        if not text.endswith("\n"):
            raise _CutOff from error
        raise ValueError(f"line {number} of {log.file_name} is not valid JSON") from error
    if isinstance(entry, dict):
        return entry
    raise ValueError(f"line {number} of {log.file_name} is not a JSON object")


def read_evaluations(path: Path, log: LogFormat) -> tuple[list[Evaluation], int | None]:
    """Every evaluation line of the log, in order, and the number of its last line if that is cut off, which is not
    read. Raises ValueError with a reason that never echoes content."""
    if path.stat().st_size > MAX_LOG_BYTES:
        raise ValueError(f"{log.file_name} is larger than {MAX_LOG_BYTES} bytes")
    evaluations: list[Evaluation] = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for number, text in enumerate(handle, start=1):
            if not text.strip():
                continue
            try:
                entry = _entry(text, number, log)
            except _CutOff:
                return evaluations, number
            if not any(key in entry for key in log.keys.values()):
                continue
            step = entry.get(log.step_key) if log.step_key else len(evaluations) + 1
            if isinstance(step, bool) or not isinstance(step, int) or step < 0:
                raise ValueError(f"line {number} of {log.file_name} has no valid {log.step_key}")
            evaluations.append(Evaluation(number, step, {m: entry.get(k) for m, k in log.keys.items()}))
    return evaluations, None


def _number(raw: Any) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    try:
        return float(raw) if math.isfinite(raw) else None
    except OverflowError:
        return None


def _ratio(raw: Any, log: LogFormat) -> tuple[float | None, str | None]:
    if raw is None:
        return None, "the evaluation line has no value"
    number = _number(raw)
    if number is None:
        return None, "the evaluator recorded a value that is not a finite number"
    value = number / 100 if log.raw_scale == "percent" else number
    if not 0 <= value <= 1:
        return None, f"the value is outside [0, 1] on the evaluator's documented {log.raw_scale} scale"
    return value, None


@dataclass(frozen=True)
class LogInspection:
    framework: dict[str, Any]
    metrics: list[dict[str, Any]]
    records: list[dict[str, Any]]
    reason: str | None
    step_unit: str
    required_inputs: dict[str, list[str]]
    observations: list[dict[str, Any]]


def _required_inputs(log: LogFormat) -> dict[str, list[str]]:
    label = FRAMEWORK_LABELS[log.framework]
    inputs = {metric_id: [f"{log.file_name} from a {label} training run with a COCO evaluation ({key})"]
              for metric_id, key in log.keys.items()}
    return {**inputs, "training_convergence": ["an evaluation series whose steps are known to be epochs"]}


def _accuracy(metric_id: str, evaluation: Evaluation, log: LogFormat, source: str,
              evaluator: dict[str, Any]) -> dict[str, Any]:
    value, problem = _ratio(evaluation.values[metric_id], log)
    if problem:
        return unknown(metric_id, "ratio", f"{log.keys[metric_id]} at line {evaluation.line} of {source}: {problem}")
    provenance = {"source": source, "evaluator": evaluator, "method": "final_evaluation",
                  "conditions": {"line": evaluation.line, "step": evaluation.step, "step_unit": log.step_unit}}
    return metric(metric_id, "ratio", value, provenance=provenance, raw_value=evaluation.values[metric_id],
                  raw_scale=log.raw_scale)


def final_accuracy(path: Path, framework: str, metric_id: str) -> float | None:
    """A metric at the last evaluation of a log, as inspect_log reports it, or None when it cannot be read."""
    log = FORMATS[framework]
    try:
        evaluations, _ = read_evaluations(path, log)
    except (OSError, ValueError):
        return None
    return _ratio(evaluations[-1].values[metric_id], log)[0] if evaluations else None


def _run_name(path: Path, log: LogFormat) -> str:
    """The run's directory name: the output directory, or the MMDetection work_dir named after the config."""
    directory = path.parents[2] if log.parent is not None and len(path.parents) > 2 else path.parent
    return directory.name or UNRECORDED


def _record(evaluation: Evaluation, log: LogFormat, path: Path, source: str, evaluator: dict[str, Any],
            evaluation_id: str, method: str) -> dict[str, Any] | None:
    metrics = [{"metric_id": m, "raw_value": raw, "raw_scale": log.raw_scale}
               for m, raw in evaluation.values.items() if _number(raw) is not None]
    if not metrics:
        return None
    return {
        "evaluation_id": evaluation_id,
        "model": {"id": _run_name(path, log)},
        "task": "detection",
        "evaluated_at": None,
        "split": "val",
        "dataset": {"id": UNRECORDED, "split_hash": None},
        "training_run": source,
        "step": {"value": evaluation.step, "unit": log.step_unit},
        "evaluator": {"package": evaluator["package"], "version": evaluator["version"]},
        "metrics": metrics,
        "source": {"kind": "FILE", "path": source, "row": evaluation.line, "method": method},
    }


def _records(evaluations: list[Evaluation], log: LogFormat, path: Path, source: str,
             evaluator: dict[str, Any]) -> list[dict[str, Any]]:
    """One record per evaluation line, so the diagnostic rules can read the series. The last line is
    `{framework}-final`; a log longer than MAX_LOG_RECORDS keeps its last evaluations."""
    kept = evaluations[-MAX_LOG_RECORDS:]
    scope = f" (last {len(kept)} of {len(evaluations)} kept)" if len(kept) < len(evaluations) else ""
    records = []
    for evaluation in kept:
        final = evaluation is evaluations[-1]
        evaluation_id = f"{log.framework}-final" if final else f"{log.framework}-line-{evaluation.line}"
        method = f"{'last ' if final else ''}evaluation line of {log.file_name}{scope}"
        record = _record(evaluation, log, path, source, evaluator, evaluation_id, method)
        if record:
            records.append(record)
    return records


def _cut_off_observation(line: int, source: str) -> dict[str, Any]:
    return observation(
        "log_cut_off", "WARNING",
        f"line {line} of {source}, its last, is cut off and was not read; accuracy comes from the evaluations before it.",
        ["training was stopped while the log was written", "training is still running"],
        "check whether training finished; if it did, evaluate the final checkpoint again", [source])


def _test_log_observations(root: Path, path: Path, log: LogFormat) -> list[dict[str, Any]]:
    """The results of MMDetection's tests in the run's work directory. MMEngine writes each to <timestamp>/<timestamp>.json."""
    work_dir = path.parents[2]
    if log.framework != MMDETECTION or not is_within(work_dir, root):
        return []
    found = []
    for file in sorted(work_dir.glob("*/*.json")):
        entry = first_json_line(file) if file.stem == file.parent.name and contained_file(file, root) else None
        values = {m: _ratio(entry.get(key), log)[0] for m, key in log.keys.items()} if isinstance(entry, dict) else {}
        if shown := ", ".join(f"{m} {100 * value:.1f}%" for m, value in values.items() if value is not None):
            found.append(f"{relpath(file, root)} ({shown})")
    if not found:
        return []
    return [observation(
        "test_log_found", "INFO",
        f"{len(found)} test log(s) lie beside the analyzed run, and the metrics above are not from them: {listed(found)}.",
        ["a model of this work directory was tested after its training"],
        ("find out which checkpoint was tested and on which images (test_dataloader in the config), which the log does not say, "
         "before giving its values as those of this run"),
        ["box_map50_95"],
    )]


def inspect_log(root: Path, selection: Selection) -> LogInspection:
    """Accuracy metrics from the last evaluation in the selected log, and a record for each evaluation."""
    root = Path(root).resolve()
    log = FORMATS[selection.name]
    path = selection.path
    if path is None or not contained_file(path, root):
        raise ValueError("the selected log is not a file inside the project")
    source = relpath(path, root)
    framework = {"name": log.framework, "label": FRAMEWORK_LABELS[log.framework], "source": source,
                 "detected": selection.detected, "selected_by": selection.selected_by}
    evaluator = find_package_version(root, log.package)[0]
    cut_off = None
    try:
        evaluations, cut_off = read_evaluations(path, log)
        reason = None if evaluations else f"no evaluation line with {log.keys['box_map50_95']} in {source}"
    except ValueError as error:
        evaluations, reason = [], f"{source}: {error}"
    convergence = unknown("training_convergence", "state", log.convergence_reason)
    observations = [*([] if cut_off is None else [_cut_off_observation(cut_off, source)]),
                    *_test_log_observations(root, path, log)]
    if reason:
        metrics = [*(unknown(m, "ratio", reason) for m in log.keys), convergence]
        return LogInspection(framework, metrics, [], reason, log.step_unit, _required_inputs(log), observations)
    final = evaluations[-1]
    metrics = [*(_accuracy(m, final, log, source, evaluator) for m in log.keys), convergence]
    return LogInspection(framework, metrics, _records(evaluations, log, path, source, evaluator), None,
                         log.step_unit, _required_inputs(log), observations)
