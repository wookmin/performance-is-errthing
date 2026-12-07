"""PRD §10.9 stage 5: Detectron2 and MMDetection logs, checked against values read by hand from real model-zoo logs."""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pytest
from common import ConfigError, schema_errors
from conftest import SECRET_VALUE, FakeRunner
from evaluations import EVALUATIONS_FILE
from generate_report import render_markdown
from run_inspection import inspect_project

NOW = datetime(2026, 12, 1, 7, 0, tzinfo=timezone.utc)
FIXTURES = Path(__file__).parent / "fixtures" / "frameworks"
D2_LOG = "output/metrics.json"
MM_LOG = "work_dirs/rtmdet_tiny_8xb32-300e_coco/20220902_112414/vis_data/scalars.json"
YOLO_ONLY = {"data_sufficiency", "runtime_compatibility", "throughput"}


def _project(tmp_path: Path, framework: str) -> Path:
    root = tmp_path / "project"
    shutil.copytree(FIXTURES / framework, root)
    return root


def _report(root: Path) -> dict:
    report = inspect_project(root, runner=FakeRunner({}), reader=lambda _: None, now=lambda: NOW,
                             sleep=lambda _: None, system="Linux")
    assert schema_errors("report.schema.json", report) == []
    return report


def _metrics(report: dict) -> dict[str, dict]:
    return {m["metric_id"]: m for m in report["metrics"]}


def _rewrite_last_line(path: Path, line: str) -> None:
    lines = path.read_text().splitlines()
    path.write_text("\n".join([*lines[:-1], line]) + "\n")


class TestDetectron2:
    def test_final_evaluation_matches_the_hand_checked_values(self, tmp_path: Path) -> None:
        metrics = _metrics(_report(_project(tmp_path, "detectron2")))
        ap, ap50 = metrics["box_map50_95"], metrics["box_map50"]
        assert ap["status"] == "MEASURED"
        assert ap["raw_value"] == 37.931116259843556 and ap["raw_scale"] == "percent"
        assert ap["value"] == pytest.approx(0.37931116259843556)
        assert ap50["raw_value"] == 58.83956400223075 and ap50["value"] == pytest.approx(0.5883956400223075)
        assert ap["provenance"]["source"] == D2_LOG
        assert ap["provenance"]["conditions"] == {"line": 21, "step": 89999, "step_unit": "iteration"}
        assert ap["provenance"]["evaluator"]["package"] == "detectron2"

    def test_report_names_the_framework_and_shows_only_its_metrics(self, tmp_path: Path) -> None:
        report = _report(_project(tmp_path, "detectron2"))
        assert report["framework"] == {"name": "detectron2", "label": "Detectron2", "source": D2_LOG,
                                       "detected": {"ultralytics": 0, "detectron2": 1, "mmdetection": 0}}
        assert set(_metrics(report)) == {"box_map50_95", "box_map50", "training_convergence", "gpu_memory_used",
                                         "gpu_compute_activity"}
        assert not YOLO_ONLY & set(_metrics(report))

    def test_convergence_is_not_judged_in_iterations(self, tmp_path: Path) -> None:
        convergence = _metrics(_report(_project(tmp_path, "detectron2")))["training_convergence"]
        assert convergence["status"] == "UNKNOWN" and "iteration" in convergence["reason"]

    def test_final_evaluation_becomes_an_evaluation_record(self, tmp_path: Path) -> None:
        section = _report(_project(tmp_path, "detectron2"))["evaluations"]
        record = section["records"][0]
        assert section["source"] == D2_LOG
        assert record["evaluation_id"] == "detectron2-final"
        assert record["step"] == {"value": 89999, "unit": "iteration"}
        assert record["source"] == {"kind": "FILE", "path": D2_LOG, "row": 21,
                                    "method": "last evaluation line of metrics.json"}
        values = {m["metric_id"]: m for m in record["metrics"]}
        assert values["box_map50_95"]["value"] == pytest.approx(0.37931116259843556)
        assert values["box_map50_95"]["raw_scale"] == "percent"

    def test_dataset_and_training_bar_explain_what_is_missing(self, tmp_path: Path) -> None:
        report = _report(_project(tmp_path, "detectron2"))
        assert report["data_profile"] is None
        assert "YOLO" in report["data_profile_unavailable"]["reason"]
        assert "iteration" in report["progress"]["training"]["reason"]
        assert report["data_scaling"] is None

    def test_markdown_names_the_framework(self, tmp_path: Path) -> None:
        markdown = render_markdown(_report(_project(tmp_path, "detectron2")))
        assert "Detectron2" in markdown and D2_LOG in markdown


class TestMMDetection:
    def test_final_evaluation_matches_the_hand_checked_values(self, tmp_path: Path) -> None:
        root = _project(tmp_path, "mmdetection")
        (root / "requirements.txt").write_text("mmdet==3.3.0\n")
        metrics = _metrics(_report(root))
        ap = metrics["box_map50_95"]
        assert ap["raw_value"] == 0.409 and ap["raw_scale"] == "fraction" and ap["value"] == 0.409
        assert metrics["box_map50"]["value"] == 0.579
        assert ap["provenance"]["source"] == MM_LOG
        assert ap["provenance"]["conditions"] == {"line": 52, "step": 49, "step_unit": "evaluation_index"}
        assert ap["provenance"]["evaluator"] == {"package": "mmdet", "version": "3.3.0", "version_source": "lockfile"}

    def test_logged_step_is_not_taken_as_an_epoch(self, tmp_path: Path) -> None:
        report = _report(_project(tmp_path, "mmdetection"))
        assert report["evaluations"]["records"][0]["step"] == {"value": 49, "unit": "evaluation_index"}
        assert report["framework"]["name"] == "mmdetection"
        assert "epoch" in _metrics(report)["training_convergence"]["reason"]

    def test_unavailable_sentinel_is_unknown(self, tmp_path: Path) -> None:
        root = _project(tmp_path, "mmdetection")
        _rewrite_last_line(root / MM_LOG, '{"coco/bbox_mAP": -1.0, "coco/bbox_mAP_50": 0.5, "step": 300}')
        metrics = _metrics(_report(root))
        assert metrics["box_map50_95"]["status"] == "UNKNOWN"
        assert metrics["box_map50"]["status"] == "MEASURED"


class TestLogRobustness:
    def test_nan_from_the_evaluator_is_unknown(self, tmp_path: Path) -> None:
        root = _project(tmp_path, "detectron2")
        _rewrite_last_line(root / D2_LOG, '{"bbox/AP": NaN, "bbox/AP50": 50.0, "iteration": 89999}')
        metrics = _metrics(_report(root))
        assert metrics["box_map50_95"]["status"] == "UNKNOWN" and "not a finite" in metrics["box_map50_95"]["reason"]
        assert metrics["box_map50"]["value"] == pytest.approx(0.5)

    def test_malformed_line_is_reported_without_its_content(self, tmp_path: Path) -> None:
        root = _project(tmp_path, "detectron2")
        _rewrite_last_line(root / D2_LOG, '{"bbox/AP": ' + SECRET_VALUE)
        report = _report(root)
        ap = _metrics(report)["box_map50_95"]
        assert ap["status"] == "UNKNOWN" and "line 21" in ap["reason"]
        assert SECRET_VALUE not in json.dumps(report)

    @pytest.mark.parametrize("line, fragment", [
        ('["bbox/AP", 37.9]', "line 21 of metrics.json is not a JSON object"),
        ('{"bbox/AP": 37.9, "iteration": -1}', "line 21 of metrics.json has no valid iteration"),
        ('{"bbox/AP": 37.9, "iteration": true}', "line 21 of metrics.json has no valid iteration"),
    ])
    def test_invalid_evaluation_line_is_unknown(self, tmp_path: Path, line: str, fragment: str) -> None:
        root = _project(tmp_path, "detectron2")
        _rewrite_last_line(root / D2_LOG, line)
        assert fragment in _metrics(_report(root))["box_map50_95"]["reason"]

    def test_blank_lines_are_skipped_and_a_missing_key_is_unknown(self, tmp_path: Path) -> None:
        root = _project(tmp_path, "detectron2")
        _rewrite_last_line(root / D2_LOG, '\n{"bbox/AP": 40.0, "iteration": 90000}\n')
        metrics = _metrics(_report(root))
        assert metrics["box_map50_95"]["value"] == pytest.approx(0.4)
        assert metrics["box_map50_95"]["provenance"]["conditions"]["line"] == 22
        assert "no value" in metrics["box_map50"]["reason"]

    def test_integer_too_large_for_a_float_is_unknown(self, tmp_path: Path) -> None:
        root = _project(tmp_path, "detectron2")
        _rewrite_last_line(root / D2_LOG, '{"bbox/AP": 1' + "0" * 400 + ', "bbox/AP50": 50.0, "iteration": 89999}')
        report = _report(root)
        assert _metrics(report)["box_map50_95"]["status"] == "UNKNOWN"
        json.dumps(report, allow_nan=False)

    def test_oversize_log_is_unknown(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        import framework_logs
        monkeypatch.setattr(framework_logs, "MAX_LOG_BYTES", 100)
        reason = _metrics(_report(_project(tmp_path, "detectron2")))["box_map50_95"]["reason"]
        assert "larger than 100 bytes" in reason

    def test_log_without_an_evaluation_is_unknown(self, tmp_path: Path) -> None:
        root = _project(tmp_path, "detectron2")
        path = root / D2_LOG
        path.write_text("\n".join(path.read_text().splitlines()[:3]) + "\n")
        report = _report(root)
        assert "no evaluation" in _metrics(report)["box_map50_95"]["reason"]
        assert report["evaluations"]["reason"]

    def test_value_outside_the_declared_scale_is_unknown(self, tmp_path: Path) -> None:
        root = _project(tmp_path, "detectron2")
        _rewrite_last_line(root / D2_LOG, '{"bbox/AP": 137.0, "bbox/AP50": 50.0, "iteration": 89999}')
        assert _metrics(_report(root))["box_map50_95"]["status"] == "UNKNOWN"

    def test_metrics_json_from_another_tool_is_not_detectron2(self, tmp_path: Path) -> None:
        root = tmp_path / "project"
        (root / "output").mkdir(parents=True)
        (root / "output" / "metrics.json").write_text('{"accuracy": 0.9}\n')
        report = _report(root)
        assert report["framework"]["name"] == "ultralytics"
        assert report["framework"]["detected"]["detectron2"] == 0

    def test_log_resolving_outside_the_project_is_not_read(self, tmp_path: Path) -> None:
        outside = _project(tmp_path / "outside", "detectron2")
        root = tmp_path / "project"
        root.mkdir()
        os.symlink(outside / "output", root / "output")
        assert _report(root)["framework"]["name"] == "ultralytics"


class TestSelection:
    def test_newest_run_decides_the_framework(self, tmp_path: Path, make_project) -> None:
        root = make_project()
        shutil.copytree(FIXTURES / "detectron2" / "output", root / "output")
        newest = max(p.stat().st_mtime for p in root.rglob("results.csv")) + 60
        os.utime(root / D2_LOG, (newest, newest))
        framework = _report(root)["framework"]
        assert framework["name"] == "detectron2"
        assert framework["detected"]["ultralytics"] >= 1

    def test_ultralytics_project_is_unchanged_apart_from_the_framework(self, make_project) -> None:
        report = _report(make_project())
        assert report["framework"]["name"] == "ultralytics"
        assert {"data_sufficiency", "runtime_compatibility"} <= set(_metrics(report))


class TestEvaluationsMerge:
    def test_adapter_record_is_compared_with_a_declared_baseline(self, tmp_path: Path) -> None:
        root = _project(tmp_path, "detectron2")
        baseline = {"baseline_id": "zoo", "metric_id": "box_map50_95", "raw_value": 37.9, "raw_scale": "percent",
                    "evaluator": {"package": "detectron2", "version": None},
                    "dataset": {"id": "coco_2017_val", "split_hash": None},
                    "source": {"kind": "USER_DECLARED", "reference": "model zoo table"}}
        user_record = {"evaluation_id": "manual", "model": {"id": "m"}, "task": "detection", "split": "val",
                       "dataset": {"id": "coco_2017_val", "split_hash": None},
                       "evaluator": {"package": "detectron2", "version": None},
                       "metrics": [{"metric_id": "box_map50", "raw_value": 0.58}], "source": {"kind": "USER_DECLARED"}}
        (root / EVALUATIONS_FILE).write_text(json.dumps({"version": 1, "evaluations": [user_record],
                                                         "baselines": [baseline]}))
        section = _report(root)["evaluations"]
        assert section["source"] == EVALUATIONS_FILE
        final = next(r for r in section["records"] if r["evaluation_id"] == "detectron2-final")
        comparison = next(m for m in final["metrics"] if m["metric_id"] == "box_map50_95")["comparisons"][0]
        assert comparison["comparability"] == "PARTIAL"

    def test_baselines_alone_are_compared_with_the_log(self, tmp_path: Path) -> None:
        root = _project(tmp_path, "detectron2")
        baseline = {"baseline_id": "zoo", "metric_id": "box_map50_95", "raw_value": 37.9, "raw_scale": "percent",
                    "evaluator": {"package": "detectron2", "version": None},
                    "dataset": {"id": "coco_2017_val", "split_hash": None},
                    "source": {"kind": "USER_DECLARED", "reference": "model zoo table"}}
        (root / EVALUATIONS_FILE).write_text(json.dumps({"version": 1, "evaluations": [], "baselines": [baseline]}))
        record = _report(root)["evaluations"]["records"][0]
        assert record["evaluation_id"] == "detectron2-final"
        assert record["metrics"][0]["comparisons"][0]["baseline_id"] == "zoo"

    def test_user_record_may_not_take_the_adapter_id(self, tmp_path: Path) -> None:
        root = _project(tmp_path, "detectron2")
        record = {"evaluation_id": "detectron2-final", "model": {"id": "m"}, "task": "detection", "split": "val",
                  "dataset": {"id": "d", "split_hash": None}, "evaluator": {"package": "x", "version": None},
                  "metrics": [{"metric_id": "box_map50", "raw_value": 0.5}], "source": {"kind": "USER_DECLARED"}}
        (root / EVALUATIONS_FILE).write_text(json.dumps({"version": 1, "evaluations": [record]}))
        with pytest.raises(ConfigError, match="detectron2-final"):
            _report(root)
