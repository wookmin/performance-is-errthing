"""PRD §10.10: the common engine has no framework knowledge, and the unified metrics keep v0.2 behavior."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml
from common import SCHEMA_DIR, SCHEMA_VERSION, schema_errors
from conftest import FakeRunner
from generate_report import render_markdown
from metric_definitions import REPORT_DEFINITIONS
from profile_hardware import GPU_USAGE_COMMAND
from run_inspection import inspect_project
from test_analyze_scaling import SIZES, ScalingProject

SCRIPTS = Path(__file__).resolve().parent.parent / "skills" / "performance-is-errthing" / "scripts"
GOLDEN = Path(__file__).parent / "golden"
FIXTURES = Path(__file__).parent / "fixtures" / "reports"
NOW = datetime(2026, 12, 1, 7, 0, tzinfo=timezone.utc)
ENGINE_MODULES = ["common.py", "evaluations.py", "environment_best.py", "saturation.py", "scaling_fit.py",
                  "seed_noise.py", "scaling_rules.py", "evaluation_conditions.py", "evaluation_splits.py",
                  "generate_report.py", *sorted(p.relative_to(SCRIPTS).as_posix() for p in (SCRIPTS / "comparison").rglob("*.py"))]
FRAMEWORK_NAMES = ["ultralytics", "results.csv", "box_map"]


def _report(root: Path, gpu: dict | None = None) -> dict:
    report = inspect_project(root, runner=FakeRunner(gpu or {}), reader=lambda _: None, now=lambda: NOW,
                             sleep=lambda _: None, system="Linux")
    assert schema_errors("report.schema.json", report) == []
    return report


@pytest.mark.parametrize("module", ENGINE_MODULES)
def test_engine_module_has_no_framework_names(module: str) -> None:
    source = (SCRIPTS / module).read_text(encoding="utf-8").lower()
    for name in FRAMEWORK_NAMES:
        assert name not in source, f"{module} mentions {name}"


@pytest.mark.parametrize("module", ENGINE_MODULES)
def test_engine_module_imports_no_adapter(module: str) -> None:
    source = (SCRIPTS / module).read_text(encoding="utf-8")
    for adapter in ("scan_project", "run_conditions", "analyze_training", "analyze_scaling", "training_images",
                    "ultralytics_adapter", "run_records",
                    "detection_rules", "framework_logs", "evaluation_rules"):
        assert f"import {adapter}" not in source and f"from {adapter} " not in source, f"{module} imports {adapter}"


@pytest.mark.parametrize("golden", sorted(p.name for p in GOLDEN.glob("*.json")))
def test_every_metric_carries_its_definition_with_the_same_unit(golden: str) -> None:
    report = json.loads((GOLDEN / golden).read_text(encoding="utf-8"))
    assert report["schema_version"] == "0.14.0"
    for entry in report["metrics"]:
        assert entry["definition"] == REPORT_DEFINITIONS[entry["metric_id"]]
        assert entry["definition"]["unit"] == entry["unit"], entry["metric_id"]
        if entry["status"] == "UNKNOWN":
            assert entry["raw_value"] is None and entry["raw_scale"] is None


def test_accuracy_keeps_the_raw_value_and_the_documented_scale(make_project) -> None:
    metrics = {m["metric_id"]: m for m in _report(make_project())["metrics"]}
    for metric_id in ("box_map50_95", "box_map50"):
        assert metrics[metric_id]["raw_scale"] == "fraction"
        assert metrics[metric_id]["raw_value"] == metrics[metric_id]["value"]
    assert metrics["training_convergence"]["raw_scale"] is None


def test_gpu_activity_keeps_the_percent_reading(make_project) -> None:
    gpu = {GPU_USAGE_COMMAND: "37, 2048\n"}
    activity = next(m for m in _report(make_project(), gpu)["metrics"] if m["metric_id"] == "gpu_compute_activity")
    assert activity["raw_scale"] == "percent"
    assert activity["raw_value"] == pytest.approx(activity["value"] * 100)


def test_new_reports_require_the_definition_fields(make_project) -> None:
    report = _report(make_project())
    del report["metrics"][0]["definition"]
    assert schema_errors("report.schema.json", report)


@pytest.mark.parametrize("metric_id", ["rmse", "top1_accuracy", "custom.ndcg"])
def test_saturation_for_an_unvalidated_metric_is_unknown(tmp_path: Path, metric_id: str) -> None:
    project = ScalingProject(tmp_path / "project")
    for size in SIZES:
        project.add_run(size)
    (project.root / "scaling_runs.yaml").write_text(yaml.safe_dump(
        {"version": 1, "metric_id": metric_id, "runs": project.entries}))
    report = _report(project.root)
    sufficiency = next(m for m in report["metrics"] if m["metric_id"] == "data_sufficiency")
    assert sufficiency["status"] == "UNKNOWN"
    assert sufficiency["reason"].startswith("unsupported_metric")
    assert report["data_scaling"]["reason_code"] == "unsupported_metric"
    assert "reason" in report["progress"]["saturation"]


def test_previous_reports_still_validate() -> None:
    paths = sorted(FIXTURES.glob("report-0.5.0-*.json"))
    assert paths
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        assert "definition" not in report["metrics"][0]
        assert schema_errors("report.schema.json", report) == [], path.name


def test_0_6_0_reports_without_a_framework_still_validate() -> None:
    paths = sorted(FIXTURES.glob("report-0.6.0-*.json"))
    assert paths
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        assert "framework" not in report
        assert schema_errors("report.schema.json", report) == [], path.name


def test_0_7_0_reports_without_diagnostics_still_validate() -> None:
    paths = sorted(FIXTURES.glob("report-0.7.0-*.json"))
    assert paths
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        assert "diagnostics" not in report.get("evaluations", {})
        assert schema_errors("report.schema.json", report) == [], path.name


def test_0_8_0_reports_without_a_selection_still_validate() -> None:
    paths = sorted(FIXTURES.glob("report-0.8.0-*.json"))
    assert paths
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        assert "selected_by" not in report["framework"]
        assert schema_errors("report.schema.json", report) == [], path.name


def test_0_9_0_reports_without_a_data_format_still_validate() -> None:
    paths = sorted(FIXTURES.glob("report-0.9.0-*.json"))
    assert paths
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        assert "format" not in (report.get("data_profile") or {})
        assert schema_errors("report.schema.json", report) == [], path.name


def test_0_12_0_reports_still_validate() -> None:
    paths = sorted(FIXTURES.glob("report-0.12.0-*.json"))
    assert paths
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        assert report["schema_version"] == "0.12.0"
        assert schema_errors("report.schema.json", report) == [], path.name


def test_every_rule_for_newer_reports_covers_the_current_version() -> None:
    schema = json.loads((SCHEMA_DIR / "report.schema.json").read_text(encoding="utf-8"))
    conditions = [rule["if"].get("properties", {}) for rule in schema["allOf"]]
    newest = [c["schema_version"]["enum"][-1] for c in conditions if "schema_version" in c]
    assert newest and set(newest) == {SCHEMA_VERSION}


def test_new_reports_require_the_data_format(make_project) -> None:
    report = _report(make_project())
    del report["data_profile"]["format"]
    assert any("format" in e for e in schema_errors("report.schema.json", report))


def test_new_reports_require_the_selection(make_project) -> None:
    report = _report(make_project())
    del report["framework"]["selected_by"]
    assert any("selected_by" in e for e in schema_errors("report.schema.json", report))


def test_new_reports_require_the_framework(make_project) -> None:
    report = _report(make_project())
    del report["framework"]
    assert schema_errors("report.schema.json", report)


@pytest.mark.parametrize("samples", [1, 3])
def test_a_zero_gpu_interval_gives_a_valid_report_when_nvidia_smi_answers(tmp_path: Path, samples: int) -> None:
    """--gpu-interval 0 is accepted, so a host whose nvidia-smi answers must still get a schema-valid report."""
    root = tmp_path / "project"
    shutil.copytree(SCRIPTS.parent / "examples" / "classification", root)
    report = inspect_project(root, runner=FakeRunner({GPU_USAGE_COMMAND: "100, 2694\n"}), reader=lambda _: None,
                             now=lambda: NOW, sleep=lambda _: None, system="Linux", gpu_samples=samples,
                             gpu_interval=0)
    activity = next(m for m in report["metrics"] if m["metric_id"] == "gpu_compute_activity")
    assert activity["status"] == "MEASURED"
    assert activity["provenance"]["conditions"]["sample_interval_s"] == 0
    assert schema_errors("report.schema.json", report) == []


def test_a_project_without_run_files_names_no_framework(tmp_path: Path) -> None:
    root = tmp_path / "project"
    shutil.copytree(SCRIPTS.parent / "examples" / "classification", root)
    report = _report(root)
    assert report["framework"]["name"] is None and report["framework"]["selected_by"] == "none"
    assert "Ultralytics" not in report["framework"]["label"]
    assert "Framework: none detected" in render_markdown(report)


@pytest.mark.parametrize("path", sorted(FIXTURES.glob("report-*.json")), ids=lambda p: p.stem)
def test_previous_reports_still_render(path: Path) -> None:
    markdown = render_markdown(json.loads(path.read_text(encoding="utf-8")))
    assert markdown.startswith("# performance-is-errthing ")
