#!/usr/bin/env python3
"""Entry point: inspect a project and print a Markdown or JSON report.

Usage:
    python3 run_inspection.py [--project DIR] [--json] [--output FILE] [--gpu-samples N] [--gpu-interval S]

The project is never modified. --output writes the JSON report to the given path.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from analyze_dataset import DatasetAnalysis, analyze_dataset
from analyze_scaling import analyze_scaling
from analyze_training import (
    ACCURACY_COLUMNS,
    TRAINING_PROGRESS_INPUTS,
    accuracy_metrics,
    accuracy_range_error,
    convergence_metric,
    read_results_csv,
    recorded_split_hash,
    runtime_compatibility_metric,
    throughput_metric,
    training_progress,
)
from common import (
    PRIMARY_METRIC_DEFAULT,
    SECONDARY_METRIC_DEFAULT,
    ConfigError,
    is_within,
    relpath,
    schema_errors,
    unknown,
)
from environment_best import analyze_environment
from evaluations import build_section, load_evaluations, unavailable_section
from generate_report import build_report, render_markdown
from profile_hardware import analysis_host, deployment_device, gpu_metrics, make_runner, read_allowed, training_device
from saturation import saturation_progress
from scan_project import ProjectScan, scan_project

CONVERGENCE_DEFAULTS = {"min_epochs": 10, "window": 10, "delta": 0.002}


def _metric_config(scan: ProjectScan) -> dict[str, Any]:
    primary = scan.config.get("primary_metric", PRIMARY_METRIC_DEFAULT)
    secondary = SECONDARY_METRIC_DEFAULT if primary == PRIMARY_METRIC_DEFAULT else PRIMARY_METRIC_DEFAULT
    return {
        "primary_metric": primary,
        "secondary_metric": secondary,
        "primary_metric_overridden": "primary_metric" in scan.config,
        "config_file": relpath(scan.config_path, scan.root) if scan.config_path else None,
    }


def _dataset(scan: ProjectScan) -> DatasetAnalysis:
    if scan.data_yaml is None:
        return DatasetAnalysis(profile=None, reason=scan.data_yaml_reason)
    pattern = scan.config.get("leakage", {}).get("session_pattern")
    return analyze_dataset(scan.root, scan.data_yaml, session_pattern=pattern)


def _training_unavailable(reason: str) -> dict[str, Any]:
    return {"reason": reason, "required_inputs": list(TRAINING_PROGRESS_INPUTS)}


def _training(scan: ProjectScan, primary: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Accuracy and convergence metrics, and the training bar, from the selected run's results.csv."""
    if scan.run is None:
        reason = "no results.csv from a training run found in the project"
    else:
        try:
            rows = read_results_csv(scan.run.results_csv)
            reason = accuracy_range_error(rows) or ""
        except ValueError as error:
            reason = str(error)
    if scan.run is None or reason:
        metrics = [unknown("box_map50_95", "ratio", reason), unknown("box_map50", "ratio", reason),
                   unknown("training_convergence", "state", reason)]
        return metrics, _training_unavailable(reason)

    params = {**CONVERGENCE_DEFAULTS, **scan.config.get("convergence", {})}
    source = relpath(scan.run.results_csv, scan.root)
    convergence = convergence_metric(rows, primary, params, source)
    metrics = [
        *accuracy_metrics(scan, rows, primary, recorded_split_hash(scan), scan.config.get("baselines", [])),
        convergence,
    ]
    state = convergence["value"] if convergence["status"] == "MEASURED" else "UNKNOWN"
    progress = training_progress(rows, primary, source, state)
    if progress is None:
        column = ACCURACY_COLUMNS[primary]
        return metrics, _training_unavailable(f"primary metric column '{column}' is missing or empty in results.csv")
    return metrics, progress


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
) -> dict[str, Any]:
    runner = runner or make_runner(Path(root).resolve())
    scan = scan_project(root)
    config = _metric_config(scan)
    dataset = _dataset(scan)
    scaling = analyze_scaling(scan.root)
    loaded = load_evaluations(scan.root)
    evaluations = unavailable_section() if loaded is None else build_section(*loaded)
    environment = analyze_environment(scan.root, loaded, evaluations)
    memory, activity = gpu_metrics(runner, samples=gpu_samples, interval=gpu_interval, now=now, sleep=sleep)

    training_metrics, training_bar = _training(scan, config["primary_metric"])
    metrics = [
        *training_metrics,
        scaling.metric,
        memory,
        activity,
        throughput_metric(scan.config),
        runtime_compatibility_metric(scan),
    ]
    devices = [
        analysis_host(runner, reader, system=system),
        training_device(scan.run.args if scan.run else {}, scan.config),
        deployment_device(scan.config),
    ]
    return build_report(
        config=config,
        devices=devices,
        metrics=metrics,
        data_profile=dataset.profile,
        data_profile_reason=dataset.reason,
        findings=dataset.findings,
        data_scaling=scaling.details,
        progress={"training": training_bar, "saturation": saturation_progress(scan, scaling)},
        evaluations=evaluations,
        environment_best=environment,
        runs={"count": scan.run_count, "selected": relpath(scan.run.results_csv, scan.root) if scan.run else None},
        generated_at=now(),
    )


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Read-only, evidence-based performance diagnostics.")
    parser.add_argument("--project", type=Path, default=Path.cwd(), help="project root (default: current directory)")
    parser.add_argument("--json", action="store_true", help="print the JSON report instead of Markdown")
    parser.add_argument("--output", type=Path, help="also write the JSON report to this file (outside the project)")
    parser.add_argument("--gpu-samples", type=int, default=3, help="number of nvidia-smi samples (default: 3)")
    parser.add_argument("--gpu-interval", type=float, default=1.0, help="seconds between samples (default: 1.0)")
    return parser.parse_args(argv)


def _use_utf8_stdout() -> None:
    """Print the report as UTF-8 even when the console uses a legacy encoding, such as cp1252 on Windows."""
    encoding = (getattr(sys.stdout, "encoding", None) or "").lower().replace("-", "")
    if encoding != "utf8" and isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if not args.project.is_dir():
        print(f"error: {args.project} is not a directory", file=sys.stderr)
        return 2
    if args.output and is_within(args.output, args.project):
        print("error: --output must not point inside the project; this tool never writes into it", file=sys.stderr)
        return 2
    if args.gpu_samples < 1 or args.gpu_interval < 0:
        print("error: --gpu-samples must be >= 1 and --gpu-interval >= 0", file=sys.stderr)
        return 2
    try:
        report = inspect_project(args.project, gpu_samples=args.gpu_samples, gpu_interval=args.gpu_interval)
    except ConfigError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    errors = schema_errors("report.schema.json", report)
    if errors:
        print("internal error: report failed schema validation:\n  " + "\n  ".join(errors), file=sys.stderr)
        return 3

    serialized = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    _use_utf8_stdout()
    print(serialized if args.json else render_markdown(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
