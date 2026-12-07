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

from common import ConfigError, is_within, schema_errors
from detection_rules import DATA_PROFILE_INPUTS, REQUIRED_INPUTS, detection_observations, run_observations
from environment_best import analyze_environment
from evaluations import build_section, load_evaluations, unavailable_section
from generate_report import build_report, render_markdown, saturation_observations, scaling_observations
from metric_definitions import REPORT_DEFINITIONS
from profile_hardware import analysis_host, gpu_metrics, make_runner, read_allowed
from saturation import saturation_progress
from ultralytics_adapter import inspect_ultralytics, read_scaling_runs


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
    yolo = inspect_ultralytics(root)
    loaded = load_evaluations(yolo.root)
    evaluations = unavailable_section() if loaded is None else build_section(*loaded)
    environment = analyze_environment(yolo.root, loaded, evaluations, read_scaling_runs)
    memory, activity = gpu_metrics(runner, samples=gpu_samples, interval=gpu_interval, now=now, sleep=sleep)

    metrics = [{**m, "definition": REPORT_DEFINITIONS[m["metric_id"]]}
               for m in (*yolo.training_metrics, yolo.scaling.metric, memory, activity, *yolo.project_metrics)]
    devices = [analysis_host(runner, reader, system=system), *yolo.devices]
    progress = {"training": yolo.training_bar,
                "saturation": saturation_progress(yolo.scaling, *yolo.observed, yolo.saturation_inputs)}
    observations = (
        run_observations(yolo.runs)
        + scaling_observations(yolo.scaling.details)
        + saturation_observations(progress)
        + detection_observations(metrics, yolo.dataset.profile, yolo.dataset.findings)
    )
    return build_report(
        config=yolo.config,
        devices=devices,
        metrics=metrics,
        data_profile=yolo.dataset.profile,
        data_profile_reason=yolo.dataset.reason,
        findings=yolo.dataset.findings,
        data_scaling=yolo.scaling.details,
        progress=progress,
        evaluations=evaluations,
        environment_best=environment,
        observations=observations,
        required_inputs=REQUIRED_INPUTS,
        data_profile_inputs=DATA_PROFILE_INPUTS,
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
