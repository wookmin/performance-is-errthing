#!/usr/bin/env python3
"""Entry point: inspect a project and print a Markdown or JSON report.

Usage:
    python3 run_inspection.py [--project DIR] [--run PATH] [--json] [--output FILE] [--gpu-samples N] [--gpu-interval S]

The project is never modified. --output writes the JSON report to the given path.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import secrets
import shutil
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any

from analyze_dataset import DatasetAnalysis
from analyze_scaling import SCALING_FILE, RecordedSplits, label_evidence, listed_runs, merged_its_classes
from analyze_training import best_accuracy
from coco_dataset import COCO_INPUT, analyze_coco
from common import ConfigError, is_within, relpath, schema_errors, status_denied
from cross_validation import fold_observations
from detection_rules import (
    DATA_PROFILE_INPUTS,
    REQUIRED_INPUTS,
    dataset_link_observations,
    detection_observations,
    recorded_run_observations,
    run_observations,
)
from environment_best import analyze_environment
from evaluation_rules import apply_rules
from evaluation_splits import CurrentSplit, EvaluationSplit, evaluation_split, left_out_hashes
from evaluations import EVALUATIONS_FILE, add_records, evaluations_section, load_evaluations, recorded_splits
from framework_logs import (
    COMMAND_LINE,
    FRAMEWORK_LABELS,
    ULTRALYTICS,
    Selection,
    detect_framework,
    final_accuracy,
    inspect_log,
)
from generate_report import build_report, render_markdown
from metric_definitions import REPORT_DEFINITIONS, metric_config
from profile_hardware import analysis_host, deployment_device, gpu_metrics, make_runner, read_allowed, training_device
from run_records import Standing, read_records, results_hash, standing
from saturation import data_sufficiency_inputs, saturation_progress
from scaling_rules import left_out_observations, saturation_observations, scaling_observations
from scan_project import load_config, task_inputs
from ultralytics_adapter import SATURATION_INPUTS, inspect_ultralytics, read_scaling_runs

LOG_DATA_PROFILE_INPUTS = [COCO_INPUT]
BOX_METRICS = ("box_map50_95", "box_map50", "training_convergence")


@dataclass(frozen=True)
class AdapterOutput:
    """What one input adapter contributes to the report, before the common engine adds the rest."""
    root: Path
    framework: dict[str, Any]
    config: dict[str, Any]
    leading_metrics: list[dict[str, Any]]
    trailing_metrics: list[dict[str, Any]]
    devices: list[dict[str, Any]]
    progress: dict[str, Any]
    data_profile: dict[str, Any] | None
    data_profile_reason: str | None
    data_profile_inputs: list[str]
    findings: list[dict[str, Any]]
    data_scaling: dict[str, Any] | None
    records: list[dict[str, Any]]
    required_inputs: dict[str, list[str]]
    run_observations: list[dict[str, Any]]
    current_split: CurrentSplit | None = None  # of the analyzed run's dataset
    recorded_split: EvaluationSplit | None = None
    beside_coco: bool = False
    left_out: frozenset[str] = frozenset()


def _unreadable_paths(root: Path, selection: Selection) -> dict[str, list[str]]:
    paths = [relpath(path, root) for path in selection.unreadable]
    return {"unreadable_paths": paths} if paths else {}


def _framework(selection: Selection, source: str | None) -> dict[str, Any]:
    """The analyzed run's framework; none when no run file was found, as in a project with only evaluations.json."""
    found = selection.selected_by != "none"
    return {"name": ULTRALYTICS if found else None,
            "label": FRAMEWORK_LABELS[ULTRALYTICS] if found else "none detected (no training run file found)",
            "source": source, "detected": selection.detected, "selected_by": selection.selected_by,
            **_results_hash(selection.path)}


def _results_hash(path: Path | None) -> dict[str, str]:
    try:
        return {"results_hash": results_hash(path)} if path else {}
    except OSError:
        return {}


def _declared_coco(root: Path, config: dict[str, Any]) -> DatasetAnalysis | None:
    """The COCO dataset named in inspector.yaml. Naming it chooses the dataset, so a YOLO dataset or run file elsewhere
    in the project is not read in its place."""
    if "coco" not in config:
        return None
    return analyze_coco(root, config["coco"], config.get("leakage", {}).get("session_pattern"))


def _with_run_link(findings: list[dict[str, Any]], linked: bool) -> list[dict[str, Any]]:
    """Leakage findings marked with whether the analyzed run is known to have trained on the dataset: only a YOLO
    dataset that the run's args.yaml names."""
    return [{**f, "run_dataset": linked} if "splits" in f else f for f in findings]


def _recorded(root: Path, config: dict[str, Any], content: dict[str, Any] | None, coco: DatasetAnalysis | None) -> RecordedSplits:
    """What the project's files record of evaluation sets, and which split hashes an entry of inspector.yaml or evaluations.json,
    or the files of a scaling run as they are now, show to cover label files with unnamed classes. Collected once, so that every
    comparison of the report takes the same into account."""
    settings = (content or {}).get("deployment", {}).get("settings", [])
    scaling = listed_runs(root, [SCALING_FILE, *(s["scaling_runs"] for s in settings if "scaling_runs" in s)])
    runs = config.get("training_runs", [])
    records = read_records(root, runs, scaling, coco.val_split_hash if coco else None)
    of_runs = (evaluation_split(entry, standing(root, entry, records.shown) is Standing.RUN and merged_its_classes(root, entry["results"]))
               for entry in runs)
    of_baselines = (evaluation_split(b["evaluation"], b["evaluation"].get("single_cls", False)) for b in config.get("baselines", []))
    shown = left_out_hashes([*of_runs, *of_baselines, *(recorded_splits(content) if content else [])])
    return RecordedSplits(records, shown | label_evidence(root, scaling))


def _folds(root: Path, selection: Selection, metric_id: str) -> list[dict[str, Any]]:
    """Every fold read as the analyzed run is: an Ultralytics run at its best epoch, another log at its last evaluation."""
    if selection.name == ULTRALYTICS:
        return fold_observations(root, selection.folds, metric_id, "at its best epoch",
                                 lambda path: best_accuracy(path, metric_id))
    return fold_observations(root, selection.folds, metric_id, "at its last evaluation",
                             lambda path: final_accuracy(path, selection.name, metric_id))


def _ultralytics(root: Path, selection: Selection, coco: DatasetAnalysis | None, recorded: RecordedSplits) -> AdapterOutput:
    yolo = inspect_ultralytics(root, selection.path, coco, recorded)
    dataset = yolo.dataset
    inputs = task_inputs(yolo.task)
    task_needs = {key: [inputs[0]] for key in BOX_METRICS} if inputs else {}
    data_needs = data_sufficiency_inputs(yolo.scaling)
    return AdapterOutput(
        root=yolo.root,
        framework={**_framework(selection, yolo.runs["selected"]), **yolo.framework},
        config=yolo.config,
        leading_metrics=[*yolo.training_metrics, yolo.scaling.metric],
        trailing_metrics=yolo.project_metrics,
        devices=yolo.devices,
        progress={"training": yolo.training_bar,
                  "saturation": saturation_progress(yolo.scaling, *yolo.observed, yolo.saturation_inputs)},
        data_profile=dataset.profile,
        data_profile_reason=dataset.reason,
        data_profile_inputs=(LOG_DATA_PROFILE_INPUTS if coco else
                             [inputs[1]] if inputs else DATA_PROFILE_INPUTS),
        findings=_with_run_link(dataset.findings, coco is None and yolo.data_linked),
        data_scaling=yolo.scaling.details,
        records=[],
        required_inputs={**REQUIRED_INPUTS, **task_needs, **({"data_sufficiency": data_needs} if data_needs else {})},
        run_observations=[*_folds(yolo.root, selection, yolo.config["primary_metric"]),
                          *scaling_observations(yolo.scaling.details),
                          *dataset_link_observations(None if coco else dataset.profile, yolo.data_linked, yolo.data_named,
                                                     yolo.data_alike)],
        current_split=yolo.current_split,
        recorded_split=yolo.recorded_split,
        beside_coco=coco is not None,
        left_out=yolo.left_out,
    )


def _framework_log(root: Path, selection: Selection, dataset: DatasetAnalysis | None, recorded: RecordedSplits) -> AdapterOutput:
    config, config_path = load_config(root)
    metrics = metric_config(config, config_path, root)
    log = inspect_log(root, selection)
    label = log.framework["label"]
    training_reason = (f"the training bar is drawn per epoch; {label} records evaluations by {log.step_unit}"
                       if log.reason is None else log.reason)
    dataset_reason = (dataset.reason if dataset else
                      f"{label} datasets are registered in Python code, which is never read; name the COCO files "
                      "under coco in inspector.yaml")
    return AdapterOutput(
        root=root,
        framework=log.framework,
        config=metrics,
        leading_metrics=log.metrics,
        trailing_metrics=[],
        devices=[training_device({}, config), deployment_device(config)],
        progress={
            "training": {"reason": training_reason, "required_inputs": log.required_inputs["training_convergence"]},
            "saturation": {"reason": f"saturation estimates read Ultralytics runs; this is a {label} project",
                           "required_inputs": list(SATURATION_INPUTS)},
        },
        data_profile=dataset.profile if dataset else None,
        data_profile_reason=dataset_reason,
        data_profile_inputs=LOG_DATA_PROFILE_INPUTS,
        findings=_with_run_link(dataset.findings, False) if dataset else [],
        data_scaling=None,
        records=log.records,
        required_inputs={**REQUIRED_INPUTS, **log.required_inputs},
        run_observations=[*_folds(root, selection, metrics["primary_metric"]), *log.observations],
        left_out=recorded.left_out,
    )


def inspect_project(
    root: Path,
    *,
    runner: Callable[[tuple[str, ...]], str | None] | None = None,
    reader: Callable[[str], str | None] = read_allowed,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    sleep: Callable[[float], None] = time.sleep,
    system: str | None = None,
    gpu_samples: int = 3,
    gpu_interval: float = 1.0,
    run: str | None = None,
) -> dict[str, Any]:
    """The report for a project. `run` (from --run) names the analyzed run and takes precedence over `run` in
    inspector.yaml; without either, choose_run takes one."""
    root = Path(root).resolve()
    runner = runner or make_runner(root)
    config, _ = load_config(root)
    if run is not None:
        selection = detect_framework(root, run, COMMAND_LINE)
    else:
        selection = detect_framework(root, config.get("run"))
    loaded = load_evaluations(root)
    coco = _declared_coco(root, config)
    recorded = _recorded(root, config, loaded[0] if loaded else None, coco)
    adapter = (_ultralytics if selection.name == ULTRALYTICS else _framework_log)(root, selection, coco, recorded)
    merged = add_records(loaded, adapter.records)
    source = EVALUATIONS_FILE if loaded or not adapter.records else adapter.records[0]["source"]["path"]
    content, definitions = merged or (None, None)
    evaluations, rule_observations = apply_rules(evaluations_section(merged, source, adapter.left_out), content, definitions,
                                                 adapter.left_out)
    read_scaling = partial(read_scaling_runs, recorded=replace(recorded, left_out=adapter.left_out))
    environment = analyze_environment(adapter.root, merged, evaluations, read_scaling, adapter.left_out)
    memory, activity = gpu_metrics(runner, samples=gpu_samples, interval=gpu_interval, now=now, sleep=sleep)

    metrics = [{**m, "definition": REPORT_DEFINITIONS[m["metric_id"]]}
               for m in (*adapter.leading_metrics, memory, activity, *adapter.trailing_metrics)]
    devices = [analysis_host(runner, reader, system=system), *adapter.devices]
    framework = {**adapter.framework, **_unreadable_paths(adapter.root, selection)}
    runs = {"count": sum(selection.detected.values()), "selected": framework["source"],
            "selected_by": selection.selected_by, "unreadable": framework.get("unreadable_paths", []),
            "undated": sorted(relpath(path, adapter.root) for path in selection.undated)}
    observations = (
        run_observations(runs)
        + left_out_observations(adapter.data_scaling, adapter.progress, environment)
        + recorded_run_observations(recorded.records.unattached,
                                    ["box_map50_95"] * (selection.name == ULTRALYTICS) + ["data_sufficiency"])
        + adapter.run_observations
        + saturation_observations(adapter.progress)
        + detection_observations(metrics, adapter.data_profile, adapter.findings, adapter.current_split,
                                 adapter.recorded_split, adapter.beside_coco)
        + rule_observations
    )
    return build_report(
        config=adapter.config,
        framework=framework,
        devices=devices,
        metrics=metrics,
        data_profile=adapter.data_profile,
        data_profile_reason=adapter.data_profile_reason,
        findings=adapter.findings,
        data_scaling=adapter.data_scaling,
        progress=adapter.progress,
        evaluations=evaluations,
        environment_best=environment,
        observations=observations,
        required_inputs=adapter.required_inputs,
        data_profile_inputs=adapter.data_profile_inputs,
        generated_at=now(),
    )


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Read-only, evidence-based performance diagnostics.")
    parser.add_argument("--project", type=Path, default=Path.cwd(), help="project root (default: current directory)")
    parser.add_argument("--run", help=("the run to analyze: a project-relative results.csv, Detectron2 metrics.json, "
                                       "MMDetection vis_data/scalars.json, or the directory holding one; "
                                       "overrides run in inspector.yaml"))
    parser.add_argument("--json", action="store_true", help="print the JSON report instead of Markdown")
    parser.add_argument("--output", type=Path, help="also write the JSON report to this file (outside the project)")
    parser.add_argument("--gpu-samples", type=int, default=3, help="number of nvidia-smi samples (default: 3)")
    parser.add_argument("--gpu-interval", type=float, default=1.0, help="seconds between samples (default: 1.0)")
    return parser.parse_args(argv)


def _is_same_directory(first: Path, second: Path) -> bool:
    try:
        return os.path.samefile(first, second)
    except (OSError, ValueError):
        return False


def _writes_into(output: Path, project: Path) -> bool:
    """True if the output would be written inside the project. Directories are compared as the file system knows them,
    since macOS and Windows open one directory under names that differ in case."""
    if is_within(output, project):
        return True
    try:
        parents = output.resolve().parents
    except (OSError, ValueError, RuntimeError):
        return False
    return any(_is_same_directory(parent, project) for parent in parents)


# Writes half of a surrogate pair, which has no UTF-8 form, as \ud83d: JSON reads that back as the same text.
UNENCODABLE = "backslashreplace"


def _replace_file(target: Path, text: str) -> None:
    """Write the text beside the target and move it there, so that a failure leaves an earlier file whole. The draft is
    always a new file: a link that another user of a shared directory put there is refused, not followed."""
    draft = target.with_name(f".report-{secrets.token_hex(8)}.tmp")
    handle = draft.open("x", encoding="utf-8", errors=UNENCODABLE)
    try:
        with handle:
            handle.write(text)
        if target.exists():
            target.open("ab").close()  # refuses a read-only file, which a move would replace
            shutil.copymode(target, draft)
        draft.replace(target)
    finally:
        draft.unlink(missing_ok=True)


def _write_report(output: Path, serialized: str) -> str | None:
    """Write the JSON report. Returns the reason when it cannot be written."""
    text = f"{serialized}\n"
    try:
        target = Path(os.path.realpath(output))
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and not target.is_file():
            target.write_text(text, encoding="utf-8", errors=UNENCODABLE)
        else:
            _replace_file(target, text)
    except OSError as error:
        return error.strerror or type(error).__name__
    return None


def _use_utf8_stdout() -> None:
    """Print the report as UTF-8 even when the console uses a legacy encoding, such as cp1252 on Windows."""
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8", errors=UNENCODABLE)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if status_denied(args.project):
        print(f"error: {args.project} could not be read", file=sys.stderr)
        return 2
    if not args.project.is_dir():
        print(f"error: {args.project} is not a directory", file=sys.stderr)
        return 2
    if args.output and _writes_into(args.output, args.project):
        print("error: --output must not point inside the project; this tool never writes into it", file=sys.stderr)
        return 2
    if args.gpu_samples < 1 or args.gpu_interval < 0:
        print("error: --gpu-samples must be >= 1 and --gpu-interval >= 0", file=sys.stderr)
        return 2
    try:
        report = inspect_project(args.project, gpu_samples=args.gpu_samples, gpu_interval=args.gpu_interval,
                                 run=args.run)
    except ConfigError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    errors = schema_errors("report.schema.json", report)
    if errors:
        print("internal error: report failed schema validation:\n  " + "\n  ".join(errors), file=sys.stderr)
        return 3

    serialized = json.dumps(report, indent=2, ensure_ascii=False)
    problem = _write_report(args.output, serialized) if args.output else None
    _use_utf8_stdout()
    print(serialized if args.json else render_markdown(report))
    if problem:
        print(f"error: --output {args.output} could not be written: {problem}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
