from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from analyze_training import training_progress
from common import SCHEMA_VERSION, schema_errors
from conftest import FakeRunner, rising_curve
from generate_report import BAR_WIDTH, progress_bar, render_markdown
from run_inspection import inspect_project

NOW = datetime(2026, 12, 1, 7, 0, tzinfo=timezone.utc)
REPORT_FIXTURES = Path(__file__).parent / "fixtures" / "reports"


def _inspect(root: Path, run: str | None = None) -> dict:
    return inspect_project(root, runner=FakeRunner({}), reader=lambda _: None, now=lambda: NOW,
                           sleep=lambda _: None, system="Linux", run=run)


def _training(report: dict) -> dict:
    return report["progress"]["training"]


class TestTrainingProgress:
    def test_first_and_best_epoch_from_results(self, make_project) -> None:
        training = _training(_inspect(make_project()))
        assert training["metric_id"] == "box_map50_95"
        assert training["source"] == "runs/detect/train/results.csv"
        assert training["start"] == {"epoch": 1, "value": pytest.approx(0.30)}
        assert training["best"] == {"epoch": 14, "value": pytest.approx(0.82)}
        assert training["gain_pp"] == pytest.approx(52.0)
        assert training["epochs_logged"] == 30
        assert training["convergence"] == "MET"
        assert training["best_is_last_epoch"] is False

    def test_rising_curve_marks_best_as_last_epoch(self, make_project) -> None:
        training = _training(_inspect(make_project(map50_95=rising_curve())))
        assert training["best"]["epoch"] == 30
        assert training["best_is_last_epoch"] is True
        assert training["convergence"] == "NOT_MET"

    def test_follows_primary_metric_override(self, make_project) -> None:
        report = _inspect(make_project(inspector_config={"version": 1, "primary_metric": "box_map50"}))
        training = _training(report)
        assert training["metric_id"] == "box_map50"
        assert training["start"]["value"] == pytest.approx(0.43)
        assert training["best"]["value"] == pytest.approx(0.95)

    def test_too_few_epochs_leaves_convergence_unknown(self, make_project) -> None:
        training = _training(_inspect(make_project(map50_95=[0.1, 0.2, 0.3])))
        assert training["convergence"] == "UNKNOWN"
        assert training["gain_pp"] == pytest.approx(20.0)

    def test_single_epoch_has_zero_gain(self, make_project) -> None:
        training = _training(_inspect(make_project(map50_95=[0.4])))
        assert training["start"] == training["best"]
        assert training["gain_pp"] == 0.0
        assert training["best_is_last_epoch"] is True

    def test_first_epoch_without_a_value_starts_at_the_first_logged_value(self) -> None:
        rows = [{"epoch": 1.0, "metrics/mAP50-95(B)": None}, {"epoch": 2.0, "metrics/mAP50-95(B)": 0.2},
                {"epoch": 3.0, "metrics/mAP50-95(B)": 0.5}]
        progress = training_progress(rows, "box_map50_95", "runs/x/results.csv", "UNKNOWN")
        assert progress["start"] == {"epoch": 2, "value": 0.2}
        assert progress["best"] == {"epoch": 3, "value": 0.5}

    @pytest.mark.parametrize("overrides, reason", [
        ({"include_results": False}, "no results.csv"),
        ({"include_map50_95_column": False}, "metrics/mAP50-95(B)"),
    ])
    def test_unavailable_with_reason_and_required_inputs(self, make_project, overrides, reason) -> None:
        report = _inspect(make_project(**overrides))
        training = _training(report)
        assert reason in training["reason"]
        assert training["required_inputs"]
        assert schema_errors("report.schema.json", report) == []

    def test_corrupted_results_is_unavailable(self, make_project) -> None:
        root = make_project()
        (root / "runs/detect/train/results.csv").write_text("epoch,metrics/mAP50-95(B)\n1,oops\n")
        assert "non-numeric" in _training(_inspect(root))["reason"]


class TestOutOfRangeValues:
    @pytest.mark.parametrize("curve", [[-0.1] + [0.82] * 29, [0.3] + [1.7] * 29])
    def test_out_of_range_accuracy_is_refused_not_crashed(self, make_project, curve) -> None:
        report = _inspect(make_project(map50_95=curve))
        assert schema_errors("report.schema.json", report) == []
        metrics = {m["metric_id"]: m for m in report["metrics"]}
        for metric_id in ("box_map50_95", "box_map50", "training_convergence"):
            assert metrics[metric_id]["status"] == "UNKNOWN"
            assert "outside [0, 1]" in metrics[metric_id]["reason"]
        assert "outside [0, 1]" in report["progress"]["training"]["reason"]

    def test_out_of_range_secondary_column_refuses_the_run(self, make_project) -> None:
        root = make_project()
        path = root / "runs/detect/train/results.csv"
        lines = path.read_text().splitlines()
        header = [h.strip() for h in lines[0].split(",")]
        column = header.index("metrics/mAP50(B)")
        fields = lines[1].split(",")
        fields[column] = "1.5"
        lines[1] = ",".join(fields)
        path.write_text("\n".join(lines) + "\n")
        report = _inspect(root)
        assert schema_errors("report.schema.json", report) == []
        assert "outside [0, 1]" in report["progress"]["training"]["reason"]


class TestSchema:
    def test_report_uses_new_schema_version(self, make_project) -> None:
        report = _inspect(make_project())
        assert report["schema_version"] == SCHEMA_VERSION == "0.14.0"
        assert schema_errors("report.schema.json", report) == []

    @pytest.mark.parametrize("fixture", sorted(p.name for p in REPORT_FIXTURES.glob("report-0.2.0-*.json")))
    def test_previous_reports_still_validate(self, fixture: str) -> None:
        report = json.loads((REPORT_FIXTURES / fixture).read_text(encoding="utf-8"))
        assert report["schema_version"] == "0.2.0"
        assert "progress" not in report
        assert schema_errors("report.schema.json", report) == []

    def test_new_reports_require_progress(self, make_project) -> None:
        report = _inspect(make_project())
        del report["progress"]
        assert schema_errors("report.schema.json", report)

    def test_epochs_start_at_one(self, make_project) -> None:
        report = _inspect(make_project())
        report["progress"]["training"]["best"]["epoch"] = 0
        assert schema_errors("report.schema.json", report)


class TestBar:
    def test_bar_has_fixed_width_and_segments(self) -> None:
        bar = progress_bar(0.30, 0.82)
        assert len(bar) == BAR_WIDTH
        assert bar.count("▓") == round(0.30 * BAR_WIDTH)
        assert bar.count("▓") + bar.count("█") == round(0.82 * BAR_WIDTH)

    @pytest.mark.parametrize("start, best", [(0.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.004, 0.006)])
    def test_bar_extremes(self, start: float, best: float) -> None:
        bar = progress_bar(start, best)
        assert len(bar) == BAR_WIDTH
        assert set(bar) <= {"▓", "█", "░"}

    def test_markdown_shows_first_and_best_epoch(self, make_project) -> None:
        markdown = render_markdown(_inspect(make_project()))
        assert "## Training Progress" in markdown
        assert "first epoch 30.0% → best 82.0% (epoch 14 of 30, +52.0pp)" in markdown
        assert progress_bar(0.30, 0.82) in markdown
        assert "before training" not in markdown

    def test_markdown_notes_best_at_last_epoch(self, make_project) -> None:
        markdown = render_markdown(_inspect(make_project(map50_95=rising_curve())))
        assert "best epoch is the last logged epoch; this alone does not say that more epochs would help" in markdown

    def test_markdown_explains_missing_bar(self, make_project) -> None:
        markdown = render_markdown(_inspect(make_project(include_results=False)))
        assert "Training bar not drawn" in markdown
        assert "Needs:" in markdown
