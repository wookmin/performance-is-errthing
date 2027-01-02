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


def _final(report: dict) -> dict:
    return report["evaluations"]["records"][-1]


def _rewrite_last_line(path: Path, line: str) -> None:
    lines = path.read_text().splitlines()
    path.write_text("\n".join([*lines[:-1], line]) + "\n")


class TestLogCutOffInItsLastLine:
    """Training that is killed while it writes leaves a last line that is not complete."""

    @pytest.mark.parametrize(("framework", "log"), [("detectron2", D2_LOG), ("mmdetection", MM_LOG)])
    def test_the_evaluations_before_it_are_read(self, tmp_path: Path, framework: str, log: str) -> None:
        root = _project(tmp_path, framework)
        whole = _metrics(_report(root))["box_map50_95"]
        text = (root / log).read_text().rstrip("\n")
        (root / log).write_text(f"{text}\n{text.splitlines()[-1][:-20]}")
        report = _report(root)
        cut = _metrics(report)["box_map50_95"]
        assert (cut["value"], cut["provenance"]) == (whole["value"], whole["provenance"])
        noted = next(o for o in report["observations"] if o["id"] == "log_cut_off")
        assert f"line {len(text.splitlines()) + 1} of {log}" in noted["fact"]

    def test_a_whole_log_has_no_such_note(self, tmp_path: Path) -> None:
        assert "log_cut_off" not in {o["id"] for o in _report(_project(tmp_path, "detectron2"))["observations"]}

    def test_a_broken_line_that_was_ended_is_still_refused(self, tmp_path: Path) -> None:
        root = _project(tmp_path, "detectron2")
        with (root / D2_LOG).open("a") as handle:
            handle.write('{"iteration": 9, "bbox/AP": 3\n')
        assert "is not valid JSON" in _metrics(_report(root))["box_map50_95"]["reason"]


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

    def test_its_two_number_release_is_an_exact_version(self, tmp_path: Path) -> None:
        root = _project(tmp_path, "detectron2")
        (root / "requirements.txt").write_text("detectron2==0.6\n")
        baseline = {"baseline_id": "zoo", "metric_id": "box_map50_95", "raw_value": 37.9, "raw_scale": "percent",
                    "evaluator": {"package": "detectron2", "version": "0.6.0"},
                    "dataset": {"id": "coco_2017_val", "split_hash": None},
                    "source": {"kind": "USER_DECLARED", "reference": "model zoo table"}}
        (root / EVALUATIONS_FILE).write_text(json.dumps({"version": 1, "evaluations": [], "baselines": [baseline]}))
        report = _report(root)
        assert _metrics(report)["box_map50_95"]["provenance"]["evaluator"] == {
            "package": "detectron2", "version": "0.6.0", "version_source": "lockfile"}
        [comparison] = next(m for m in _final(report)["metrics"] if m["metric_id"] == "box_map50_95")["comparisons"]
        assert not any("version" in reason for reason in comparison["reasons"])

    def test_report_names_the_framework_and_shows_only_its_metrics(self, tmp_path: Path) -> None:
        report = _report(_project(tmp_path, "detectron2"))
        assert report["framework"] == {"name": "detectron2", "label": "Detectron2", "source": D2_LOG,
                                       "detected": {"ultralytics": 0, "detectron2": 1, "mmdetection": 0},
                                       "selected_by": "newest_modified"}
        assert set(_metrics(report)) == {"box_map50_95", "box_map50", "training_convergence", "gpu_memory_used",
                                         "gpu_compute_activity"}
        assert not YOLO_ONLY & set(_metrics(report))

    def test_convergence_is_not_judged_in_iterations(self, tmp_path: Path) -> None:
        convergence = _metrics(_report(_project(tmp_path, "detectron2")))["training_convergence"]
        assert convergence["status"] == "UNKNOWN" and "iteration" in convergence["reason"]

    def test_final_evaluation_becomes_an_evaluation_record(self, tmp_path: Path) -> None:
        report = _report(_project(tmp_path, "detectron2"))
        section, record = report["evaluations"], _final(report)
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
        assert "coco in inspector.yaml" in report["data_profile_unavailable"]["reason"]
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
        assert _final(report)["step"] == {"value": 49, "unit": "evaluation_index"}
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
        assert report["framework"]["name"] is None
        assert report["framework"]["detected"]["detectron2"] == 0

    def test_log_resolving_outside_the_project_is_not_read(self, tmp_path: Path) -> None:
        outside = _project(tmp_path / "outside", "detectron2")
        root = tmp_path / "project"
        root.mkdir()
        os.symlink(outside / "output", root / "output")
        assert _report(root)["framework"]["name"] is None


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
        record = _final(_report(root))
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


D2_STEPS = [4999, 9999, 14999, 19999, 24999, 29999, 34999, 39999, 44999, 49999, 54999, 59999, 64999, 69999, 74999,
            79999, 84999, 89999]


def _declare(root: Path, diagnostics: list[dict]) -> None:
    (root / EVALUATIONS_FILE).write_text(json.dumps({"version": 1, "evaluations": [], "diagnostics": diagnostics}))


class TestEvaluationHistory:
    def test_every_evaluation_line_becomes_a_record(self, tmp_path: Path) -> None:
        records = _report(_project(tmp_path, "detectron2"))["evaluations"]["records"]
        assert [r["step"]["value"] for r in records] == D2_STEPS
        assert records[0]["evaluation_id"] == "detectron2-line-4"
        assert records[0]["source"]["method"] == "evaluation line of metrics.json"
        assert [r["evaluation_id"] for r in records].count("detectron2-final") == 1
        assert {r["training_run"] for r in records} == {D2_LOG}

    def test_mmdetection_history_is_counted_by_evaluation(self, tmp_path: Path) -> None:
        records = _report(_project(tmp_path, "mmdetection"))["evaluations"]["records"]
        assert [r["step"]["value"] for r in records] == list(range(1, 50))

    def test_detectron2_series_is_diagnosed_in_iterations(self, tmp_path: Path) -> None:
        root = _project(tmp_path, "detectron2")
        _declare(root, [{"metric_id": "box_map50_95", "degradation_tolerance": 0.005,
                         "convergence": {"window": 20000, "unit": "iteration", "delta": 0.002}}])
        report = _report(root)
        results = {d["rule"]: d for d in report["evaluations"]["diagnostics"] if d["metric_id"] == "box_map50_95"}
        assert results["performance_degradation"]["status"] == "not_observed"
        assert "is 37.9%, the best of the series" in results["performance_degradation"]["fact"]
        assert results["still_improving"]["status"] == "observed"
        assert "iteration 70000–89999 (4 evaluations)" in results["still_improving"]["fact"]
        assert any(o["id"] == "still_improving" for o in report["observations"])
        final_metric = next(m for m in _final(report)["metrics"] if m["metric_id"] == "box_map50_95")
        assert final_metric["support_level"] == "diagnose"

    def test_epoch_window_is_refused_for_an_iteration_log(self, tmp_path: Path) -> None:
        root = _project(tmp_path, "detectron2")
        _declare(root, [{"metric_id": "box_map50_95", "convergence": {"window": 5, "unit": "epoch", "delta": 0.002}}])
        result = next(d for d in _report(root)["evaluations"]["diagnostics"]
                      if d["rule"] == "still_improving" and d["metric_id"] == "box_map50_95")
        assert result["status"] == "not_applied" and "iteration" in result["reason"]

    def test_relation_is_checked_on_the_final_evaluation_only(self, tmp_path: Path) -> None:
        root = _project(tmp_path, "mmdetection")
        _declare(root, [{"metric_id": "box_map50_95", "relation_gap": 0.1}])
        results = [d for d in _report(root)["evaluations"]["diagnostics"] if d["rule"] == "metric_relation"]
        assert [r["evaluation_ids"] for r in results] == [["mmdetection-final"]]

    def test_markdown_lists_earlier_evaluations_in_one_table(self, tmp_path: Path) -> None:
        markdown = render_markdown(_report(_project(tmp_path, "detectron2")))
        assert markdown.count("### `") == 1
        assert "Earlier evaluations" in markdown and "| `detectron2-line-4` | iteration 4999 |" in markdown
        assert markdown.count("next level needs") == 2
        assert "next level needs: \n" not in markdown

    def test_long_log_keeps_the_last_evaluations(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        import framework_logs
        monkeypatch.setattr(framework_logs, "MAX_LOG_RECORDS", 5)
        records = _report(_project(tmp_path, "detectron2"))["evaluations"]["records"]
        assert [r["step"]["value"] for r in records] == D2_STEPS[-5:]
        assert "last 5 of 18" in records[0]["source"]["method"]

    def test_log_records_over_the_record_limit_are_refused(self, tmp_path: Path,
                                                           monkeypatch: pytest.MonkeyPatch) -> None:
        import evaluations
        monkeypatch.setattr(evaluations, "MAX_RECORDS", 10)
        with pytest.raises(ConfigError, match="more than 10"):
            _report(_project(tmp_path, "detectron2"))


class TestTestLogOfMmdetection:
    """MMEngine writes the result of a test into a folder of its own, <timestamp>/<timestamp>.json, beside those of the trainings."""

    WORK_DIR = "work_dirs/rtmdet_tiny_8xb32-300e_coco"

    def _tested(self, tmp_path: Path, content: str, folder: str = "20220903_080000", name: str | None = None) -> dict:
        root = _project(tmp_path, "mmdetection")
        log = root / self.WORK_DIR / folder / f"{name or folder}.json"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(content, encoding="utf-8")
        return _report(root)

    @staticmethod
    def _note(report: dict) -> dict | None:
        return next((o for o in report["observations"] if o["id"] == "test_log_found"), None)

    def test_it_is_named_with_its_values(self, tmp_path: Path) -> None:
        report = self._tested(tmp_path, json.dumps({"coco/bbox_mAP": 0.632, "coco/bbox_mAP_50": 0.998, "time": 0.1}))
        note = self._note(report)
        assert note is not None and note["severity"] == "INFO"
        assert f"{self.WORK_DIR}/20220903_080000/20220903_080000.json (box_map50_95 63.2%, box_map50 99.8%)" in note["fact"]
        assert "checkpoint" in note["verification"]
        assert _metrics(report)["box_map50_95"]["value"] == pytest.approx(0.409)

    def test_several_are_listed_up_to_three(self, tmp_path: Path) -> None:
        root = _project(tmp_path, "mmdetection")
        for day in range(1, 6):
            log = root / self.WORK_DIR / f"2022100{day}_000000" / f"2022100{day}_000000.json"
            log.parent.mkdir()
            log.write_text(json.dumps({"coco/bbox_mAP": day / 10}), encoding="utf-8")
        fact = self._note(_report(root))["fact"]
        assert "5 test log(s)" in fact and "20221003_000000.json (box_map50_95 30.0%)" in fact and "and 2 more" in fact
        assert "20221004" not in fact

    @pytest.mark.parametrize("content", ["", "{", "[1]", '{"time": 0.1}', '{"coco/bbox_mAP": "high"}', '{"coco/bbox_mAP": 63.2}'])
    def test_a_file_without_a_box_map_is_passed_over(self, tmp_path: Path, content: str) -> None:
        assert self._note(self._tested(tmp_path, content)) is None

    def test_a_file_of_another_name_is_passed_over(self, tmp_path: Path) -> None:
        assert self._note(self._tested(tmp_path, '{"coco/bbox_mAP": 0.5}', name="notes")) is None

    def test_one_outside_the_project_is_not_read(self, tmp_path: Path) -> None:
        root = _project(tmp_path, "mmdetection")
        outside = tmp_path / "20220903_080000.json"
        outside.write_text('{"coco/bbox_mAP": 0.5}', encoding="utf-8")
        (root / self.WORK_DIR / "20220903_080000").mkdir()
        os.symlink(outside, root / self.WORK_DIR / "20220903_080000/20220903_080000.json")
        assert self._note(_report(root)) is None
        run = root / self.WORK_DIR / "20220902_112414"
        assert self._note(_report(run)) is None
