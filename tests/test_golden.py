"""Golden reports that lock current report behavior across changes (PRD §10.9 stage 1, §9.7).

Regenerate with UPDATE_GOLDEN=1 only when a behavior change is intended, and review the diff.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml
from common import schema_errors
from conftest import FakeRunner, ProjectSpec, build_project, rising_curve
from generate_report import render_markdown
from profile_hardware import (
    GPU_SPEC_COMMAND,
    GPU_USAGE_COMMAND,
    LSCPU_COMMAND,
    MACOS_VERSION,
    PLATFORM_CPU_COUNT,
    SYSCTL_CORES_COMMAND,
    SYSCTL_CPU_COMMAND,
    SYSCTL_MEMORY_COMMAND,
    SYSCTL_THREADS_COMMAND,
    WINDOWS_CPU_NAME,
    WINDOWS_MEMORY_BYTES,
    WINDOWS_RELEASE,
)
from run_inspection import inspect_project
from test_analyze_scaling import ScalingProject, _full, _repeated

GOLDEN_DIR = Path(__file__).parent / "golden"
UPDATE = os.environ.get("UPDATE_GOLDEN") == "1"
NOW = datetime(2026, 12, 1, 7, 0, tzinfo=timezone.utc)
TOOL_VERSION_PLACEHOLDER = "<tool-version>"
NO_GPU: dict[tuple[str, ...], str] = {}
GPU = {
    GPU_SPEC_COMMAND: "0, NVIDIA GeForce RTX 4090, 24564, 550.54.14\n",
    GPU_USAGE_COMMAND: "78, 10342\n",
}
Host = tuple[str, dict[tuple[str, ...], str], dict[str, str]]
LINUX: Host = (
    "Linux",
    {LSCPU_COMMAND: "CPU(s): 16\nModel name: AMD Ryzen 7 7700X\nCore(s) per socket: 8\nSocket(s): 1\n"},
    {"/etc/os-release": 'NAME="Ubuntu"\nVERSION_ID="24.04"\n', "/proc/meminfo": "MemTotal:       65536000 kB\n"},
)
MACOS: Host = (
    "Darwin",
    {SYSCTL_CPU_COMMAND: "Apple M3 Pro\n", SYSCTL_MEMORY_COMMAND: "38654705664\n",
     SYSCTL_THREADS_COMMAND: "12\n", SYSCTL_CORES_COMMAND: "12\n"},
    {MACOS_VERSION: "15.1"},
)
WINDOWS: Host = (
    "Windows",
    {},
    {WINDOWS_RELEASE: "11", WINDOWS_CPU_NAME: "13th Gen Intel(R) Core(TM) i7-13700K",
     WINDOWS_MEMORY_BYTES: "34359738368", PLATFORM_CPU_COUNT: "24"},
)


def _val_split_hash(root: Path) -> str:
    report = _inspect(root)
    return report["data_profile"]["val_split_hash"]


def _write_config(root: Path, config: dict) -> None:
    (root / "inspector.yaml").write_text(yaml.safe_dump(config, sort_keys=False))


def _same_conditions_baseline(root: Path) -> None:
    split_hash = _val_split_hash(root)
    _write_config(root, {
        "version": 1,
        "baselines": [{
            "metric_id": "box_map50_95", "value": 0.852, "source": "paper",
            "evaluation": {
                "evaluator": {"package": "ultralytics", "version": "8.3.40"}, "imgsz": 640, "split_hash": split_hash,
            },
        }],
        "training_runs": [{"results": "runs/detect/train/results.csv", "split_hash": split_hash,
                           "evaluator": {"package": "ultralytics", "version": "8.3.40"}}],
    })


def _changed_split(root: Path) -> None:
    _write_config(root, {
        "version": 1,
        "training_runs": [{"results": "runs/detect/train/results.csv", "split_hash": "sha256:" + "0" * 64}],
    })


def _mismatched_baseline(root: Path) -> None:
    _write_config(root, {
        "version": 1,
        "baselines": [{
            "metric_id": "box_map50_95", "value": 0.85, "source": "paper",
            "evaluation": {"evaluator": {"package": "ultralytics", "version": "8.3.40"}, "imgsz": 320},
        }],
    })


def _duplicate_across_splits(root: Path) -> None:
    source = root / "datasets/robot/images/train/s1_0001.jpg"
    (root / "datasets/robot/images/val/copy.jpg").write_bytes(source.read_bytes())


def _corrupted_results(root: Path) -> None:
    (root / "runs/detect/train/results.csv").write_text("epoch,metrics/mAP50-95(B)\n1,not-a-number\n")


YOLO_SCENARIOS: dict[str, tuple[dict, Callable[[Path], None] | None, dict[tuple[str, ...], str]]] = {
    "yolo_baseline": ({}, None, NO_GPU),
    "yolo_with_gpu": ({}, None, GPU),
    "yolo_same_conditions_baseline": ({}, _same_conditions_baseline, NO_GPU),
    "yolo_mismatched_baseline": ({}, _mismatched_baseline, NO_GPU),
    "yolo_changed_validation_split": ({}, _changed_split, NO_GPU),
    "yolo_primary_override": ({"inspector_config": {"version": 1, "primary_metric": "box_map50"}}, None, NO_GPU),
    "yolo_not_converged": ({"map50_95": rising_curve()}, None, NO_GPU),
    "yolo_duplicate_leakage": ({}, _duplicate_across_splits, NO_GPU),
    "refusal_missing_results": ({"include_results": False}, None, NO_GPU),
    "refusal_missing_primary_column": ({"include_map50_95_column": False}, None, NO_GPU),
    "refusal_corrupted_results": ({}, _corrupted_results, NO_GPU),
    "refusal_corrupted_data_yaml": ({"data_yaml_text": "names: [unclosed"}, None, NO_GPU),
    "refusal_dataset_outside_root": ({"data_yaml_text": yaml.safe_dump({
        "path": "/outside", "train": "images/train", "val": "images/val", "names": {0: "a"},
    })}, None, NO_GPU),
    "refusal_unpinned_versions": ({"lockfile": "requirements-range"}, None, NO_GPU),
}


def _inspect(root: Path, gpu: dict[tuple[str, ...], str] = NO_GPU, host: Host = LINUX) -> dict:
    """Run with a fixed host, so no value depends on the machine running the tests."""
    system, commands, sources = host
    return inspect_project(root, runner=FakeRunner({**commands, **gpu}), reader=sources.get,
                           now=lambda: NOW, sleep=lambda _: None, system=system)


def _normalize(report: dict) -> dict:
    tool = report["tool"]
    assert tool["version"], "tool version must be present"
    return {**report, "tool": {**tool, "version": TOOL_VERSION_PLACEHOLDER}}


def _check(name: str, report: dict) -> None:
    assert schema_errors("report.schema.json", report) == []
    normalized = _normalize(report)
    actual_json = json.dumps(normalized, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    actual_md = render_markdown(normalized)
    json_path, md_path = GOLDEN_DIR / f"{name}.json", GOLDEN_DIR / f"{name}.md"
    if UPDATE:
        GOLDEN_DIR.mkdir(exist_ok=True)
        json_path.write_text(actual_json, encoding="utf-8", newline="\n")
        md_path.write_text(actual_md, encoding="utf-8", newline="\n")
        return
    assert json_path.exists(), f"missing golden file {json_path.name}; run with UPDATE_GOLDEN=1"
    assert actual_json == json_path.read_text(encoding="utf-8"), f"{name}.json differs from the golden report"
    assert actual_md == md_path.read_text(encoding="utf-8"), f"{name}.md differs from the golden report"


@pytest.mark.parametrize("name", sorted(YOLO_SCENARIOS))
def test_yolo_report_matches_golden(name: str, tmp_path: Path) -> None:
    overrides, mutate, gpu = YOLO_SCENARIOS[name]
    root = build_project(tmp_path / "project", ProjectSpec(**overrides))
    if mutate is not None:
        mutate(root)
    _check(name, _inspect(root, gpu))


HOST_SCENARIOS: dict[str, tuple[Host, dict[tuple[str, ...], str]]] = {
    "host_macos": (MACOS, NO_GPU),
    "host_windows_gpu": (WINDOWS, GPU),
}


@pytest.mark.parametrize("name", sorted(HOST_SCENARIOS))
def test_host_report_matches_golden(name: str, tmp_path: Path) -> None:
    host, gpu = HOST_SCENARIOS[name]
    _check(name, _inspect(build_project(tmp_path / "project", ProjectSpec()), gpu, host))


def _host_independent(report: dict) -> dict:
    gpu_metrics = {"gpu_memory_used", "gpu_compute_activity"}
    metrics = [m for m in report["metrics"] if m["metric_id"] not in gpu_metrics]
    uncomputed = [u for u in report["uncomputed"] if u["metric_id"] not in gpu_metrics]
    return {**report, "devices": report["devices"][1:], "metrics": metrics, "uncomputed": uncomputed}


def test_analysis_host_does_not_change_project_results(tmp_path: Path) -> None:
    project = ScalingProject(tmp_path / "project")
    _scaling_estimate(project)
    reports = [_host_independent(_inspect(project.root, gpu, host))
               for host, gpu in [(LINUX, NO_GPU), (MACOS, NO_GPU), (WINDOWS, GPU)]]
    assert reports[0] == reports[1] == reports[2]


def _scaling_estimate(project: ScalingProject) -> None:
    _repeated(project).write_config(target_value=0.55, epsilon=0.05, max_extrapolation=10)


def _scaling_too_few_scales(project: ScalingProject) -> None:
    _full(project, (40, 80, 120)).write_config()


def _scaling_mixed_evaluators(project: ScalingProject) -> None:
    _full(project, (40, 80, 120, 160))
    project.add_run(200, evaluator={"package": "ultralytics", "version": "8.3.0"})
    project.write_config()


SCALING_SCENARIOS: dict[str, Callable[[ScalingProject], None]] = {
    "scaling_estimate": _scaling_estimate,
    "scaling_refusal_insufficient_scales": _scaling_too_few_scales,
    "scaling_refusal_mixed_evaluators": _scaling_mixed_evaluators,
}


@pytest.mark.parametrize("name", sorted(SCALING_SCENARIOS))
def test_scaling_report_matches_golden(name: str, tmp_path: Path) -> None:
    project = ScalingProject(tmp_path / "project")
    SCALING_SCENARIOS[name](project)
    _check(name, _inspect(project.root))


EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "skills" / "performance-is-errthing" / "examples"
EVALUATION_SCENARIOS = {"evaluations_classification": "classification", "evaluations_regression": "regression",
                        "environment_best_deployment": "deployment"}


@pytest.mark.parametrize("name", sorted(EVALUATION_SCENARIOS))
def test_evaluations_only_report_matches_golden(name: str) -> None:
    _check(name, _inspect(EXAMPLES_DIR / EVALUATION_SCENARIOS[name]))


def test_every_golden_file_belongs_to_a_scenario() -> None:
    names = [*YOLO_SCENARIOS, *HOST_SCENARIOS, *SCALING_SCENARIOS, *EVALUATION_SCENARIOS]
    expected = {f"{name}.{ext}" for name in names for ext in ("json", "md")}
    assert {p.name for p in GOLDEN_DIR.iterdir()} == expected
