from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml
from common import schema_errors
from conftest import FakeRunner
from generate_report import BAR_WIDTH, render_markdown, saturation_bar
from run_inspection import inspect_project
from saturation import _data_status, saturation_point
from scaling_fit import PowerLaw, ScalingFit
from test_analyze_scaling import A_COEF, A_INF, B_EXP, EVALUATOR, SIZES, SPLIT_HASH, ScalingProject, power_law

NOW = datetime(2026, 12, 1, 7, 0, tzinfo=timezone.utc)
EPSILON = 0.05
D_STAR = (A_COEF * (1 - 2 ** -B_EXP) / EPSILON) ** (1 / B_EXP)
A_AT_D_STAR = A_INF - EPSILON / (1 - 2 ** -B_EXP)


def _project(tmp_path: Path, *, analyzed_size: int = 120, analyzed_value: float = 0.30, args: dict | None = None,
             record_split: bool = True, evaluator_version: str = EVALUATOR["version"], **options) -> ScalingProject:
    project = ScalingProject(tmp_path / "project")
    for size in SIZES:
        project.add_run(size)
    analyzed = project.add_run(analyzed_size, seed=7, value=analyzed_value, tag="_analyzed", args=args)
    project.entries.pop()
    newest = (project.root / analyzed).stat().st_mtime + 60
    os.utime(project.root / analyzed, (newest, newest))
    project.write_config(epsilon=EPSILON, **options)
    (project.root / "requirements.txt").write_text(f"ultralytics=={evaluator_version}\n")
    config = {"version": 1}
    if record_split:
        config["training_runs"] = [{"results": analyzed, "split_hash": SPLIT_HASH}]
    (project.root / "inspector.yaml").write_text(yaml.safe_dump(config))
    return project


def _report(project: ScalingProject) -> dict:
    report = inspect_project(project.root, runner=FakeRunner({}), reader=lambda _: None, now=lambda: NOW,
                             sleep=lambda _: None, system="Linux")
    assert schema_errors("report.schema.json", report) == []
    return report


def _saturation(project: ScalingProject) -> dict:
    return _report(project)["progress"]["saturation"]


class TestSaturationBar:
    def test_values_match_the_closed_form(self, tmp_path: Path) -> None:
        saturation = _saturation(_project(tmp_path))
        assert saturation["metric_id"] == "box_map50_95"
        assert saturation["epsilon"] == EPSILON
        assert saturation["model"] == "yolo11n.pt" and saturation["imgsz"] == 320
        assert saturation["observed"] == {"source": "runs/n120_o0_s7_analyzed/results.csv", "images": 120,
                                          "value": pytest.approx(0.30)}
        assert saturation["curve_at_observed"]["value"] == pytest.approx(power_law(120), abs=1e-4)
        assert saturation["saturation"]["images"] == round(D_STAR)
        assert saturation["saturation"]["value"] == pytest.approx(A_AT_D_STAR, abs=1e-4)
        assert saturation["asymptote"]["value"] == pytest.approx(A_INF, abs=1e-4)
        assert saturation["accuracy_gap_pp"] == pytest.approx(100 * (A_AT_D_STAR - 0.30), abs=1e-2)
        assert saturation["data_status"] == "below_saturation"

    def test_saturation_point_is_below_the_asymptote_by_the_closed_form(self, tmp_path: Path) -> None:
        saturation = _saturation(_project(tmp_path))
        difference = saturation["asymptote"]["value"] - saturation["saturation"]["value"]
        assert difference == pytest.approx(EPSILON / (1 - 2 ** -B_EXP), abs=1e-4)
        assert difference > 0

    def test_gap_keeps_its_sign_beyond_the_saturation_size(self, tmp_path: Path) -> None:
        saturation = _saturation(_project(tmp_path, analyzed_size=200))
        assert saturation["observed"]["images"] > saturation["saturation"]["images"]
        assert saturation["data_status"] == "at_or_above_saturation"
        assert saturation["accuracy_gap_pp"] == pytest.approx(100 * (A_AT_D_STAR - 0.30), abs=1e-2)
        assert saturation["accuracy_gap_pp"] > 0

    def test_gap_can_be_negative(self, tmp_path: Path) -> None:
        saturation = _saturation(_project(tmp_path, analyzed_size=200, analyzed_value=0.50))
        assert saturation["accuracy_gap_pp"] == pytest.approx(100 * (A_AT_D_STAR - 0.50), abs=1e-2)
        assert saturation["accuracy_gap_pp"] < 0

    def test_observed_below_the_curve_is_recorded(self, tmp_path: Path) -> None:
        report = _report(_project(tmp_path))
        assert report["progress"]["saturation"]["below_scaling_curve"] is True
        observation = next(o for o in report["observations"] if o["id"] == "below_scaling_curve")
        assert observation["severity"] == "WARNING"
        assert not any("more data" in cause or "add data" in cause for cause in observation["possible_causes"])

    def test_observed_on_the_curve_is_not_flagged(self, tmp_path: Path) -> None:
        report = _report(_project(tmp_path, analyzed_value=power_law(120)))
        assert report["progress"]["saturation"]["below_scaling_curve"] is False
        assert not any(o["id"] == "below_scaling_curve" for o in report["observations"])


class TestObservedConditions:
    @pytest.mark.parametrize("overrides, fragment", [
        ({"record_split": False}, "split hash"),
        ({"evaluator_version": "8.3.0"}, "evaluator"),
        ({"args": {"imgsz": 640}}, "imgsz"),
    ])
    def test_mismatched_run_shows_no_observed_value(self, tmp_path: Path, overrides: dict, fragment: str) -> None:
        saturation = _saturation(_project(tmp_path, **overrides))
        assert saturation["observed"] is None
        assert fragment in saturation["observed_unavailable"]
        for field in ("curve_at_observed", "accuracy_gap_pp", "data_status", "doubling_gain_pp", "additional_images"):
            assert saturation[field] is None, field
        assert saturation["below_scaling_curve"] is False
        assert saturation["saturation"]["value"] == pytest.approx(A_AT_D_STAR, abs=1e-4)

    def test_markdown_explains_why_the_observed_value_is_missing(self, tmp_path: Path) -> None:
        markdown = render_markdown(_report(_project(tmp_path, record_split=False)))
        assert "current measurement not shown" in markdown


class TestDataEffects:
    def test_doubling_gain_matches_the_closed_form(self, tmp_path: Path) -> None:
        gain = _saturation(_project(tmp_path))["doubling_gain_pp"]
        assert gain["value"] == pytest.approx(100 * (power_law(240) - power_law(120)), abs=1e-2)

    def test_additional_images_to_the_saturation_point(self, tmp_path: Path) -> None:
        assert _saturation(_project(tmp_path))["additional_images"]["value"] == round(D_STAR - 120)

    def test_no_additional_images_beyond_the_saturation_point(self, tmp_path: Path) -> None:
        assert _saturation(_project(tmp_path, analyzed_size=200))["additional_images"]["value"] == 0

    def test_saturation_point_outside_the_observed_range_is_a_bound(self, tmp_path: Path) -> None:
        project = _project(tmp_path)
        project.write_config(epsilon=0.01)
        saturation = _saturation(project)
        assert saturation["saturation"]["images"] == {"greater_than": 800}
        assert saturation["saturation"]["images_interval"]["upper"] == {"greater_than": 800}
        assert saturation["additional_images"]["value"] == {"greater_than": 800 - 120}
        assert saturation["additional_images"]["interval"]["upper"] == {"greater_than": 800 - 120}

    def test_target_below_the_asymptote_interval_gives_the_data_needed(self, tmp_path: Path) -> None:
        target = _saturation(_project(tmp_path, target_value=0.45))["target"]
        assert target["relation"] == "below_asymptote_interval"
        assert target["images_needed"]["value"] == round((A_COEF / (A_INF - 0.45)) ** (1 / B_EXP))

    def test_data_needed_beyond_the_observed_range_is_a_bound(self, tmp_path: Path) -> None:
        target = _saturation(_project(tmp_path, target_value=0.55))["target"]
        assert target["relation"] == "below_asymptote_interval"
        assert target["images_needed"]["value"] == {"greater_than": 800}

    def test_target_inside_the_asymptote_interval_is_undetermined(self, tmp_path: Path) -> None:
        saturation = _saturation(_project(tmp_path, target_value=0.6))
        target = saturation["target"]
        assert target["relation"] == "within_asymptote_interval"
        assert (target["images_needed"] is not None) is (saturation["asymptote"]["value"] > 0.6)
        if target["images_needed"]:
            assert target["images_needed"]["interval"] is None

    def test_target_above_the_asymptote_interval(self, tmp_path: Path) -> None:
        target = _saturation(_project(tmp_path, target_value=0.65))["target"]
        assert target["relation"] == "above_asymptote_interval"
        assert target["images_needed"] is None
        assert target["asymptote_interval"]["upper"] == pytest.approx(A_INF, abs=1e-4)


class TestUnavailable:
    def test_unknown_estimate_lists_the_experiments_needed(self, tmp_path: Path) -> None:
        project = ScalingProject(tmp_path / "project")
        for size in SIZES[:3]:
            project.add_run(size)
        project.write_config()
        saturation = _saturation(project)
        assert "insufficient_scales" in saturation["reason"]
        assert any("data scales" in item for item in saturation["required_inputs"])
        assert any("repeat" in item for item in saturation["required_inputs"])

    def test_project_without_scaling_runs(self, make_project) -> None:
        report = inspect_project(make_project(), runner=FakeRunner({}), reader=lambda _: None, now=lambda: NOW,
                                 sleep=lambda _: None, system="Linux")
        assert "scaling_runs.yaml" in report["progress"]["saturation"]["reason"]
        assert "Saturation bar not drawn" in render_markdown(report)


class TestRendering:
    def test_bar_marks_saturation_point_and_asymptote_without_filling_to_the_end(self) -> None:
        bar = saturation_bar(0.30, 0.43, 0.60)
        assert len(bar) == BAR_WIDTH
        assert bar.count("█") == round(0.30 * BAR_WIDTH)
        assert bar.index("│") == round(0.43 * BAR_WIDTH)
        assert bar.index("┊") == round(0.60 * BAR_WIDTH)
        assert bar.endswith("░")

    def test_bar_without_observed_value_has_no_fill(self) -> None:
        bar = saturation_bar(None, 0.43, 0.60)
        assert "█" not in bar and "│" in bar and "┊" in bar

    def test_markers_stay_distinct_when_values_round_to_one_cell(self) -> None:
        bar = saturation_bar(None, 0.600, 0.601)
        assert bar.count("│") == 1 and bar.count("┊") == 1

    @pytest.mark.parametrize("observed, saturation, asymptote", [(1.0, 0.99, 1.0), (0.0, 0.0, 0.0)])
    def test_bar_extremes(self, observed: float, saturation: float, asymptote: float) -> None:
        bar = saturation_bar(observed, saturation, asymptote)
        assert len(bar) == BAR_WIDTH and bar.count("│") == 1 and bar.count("┊") == 1

    def test_markdown_states_epsilon_model_and_both_judgments_separately(self, tmp_path: Path) -> None:
        markdown = render_markdown(_report(_project(tmp_path, target_value=0.45)))
        section = markdown.split("## Saturation Bar", 1)[1].split("\n## ", 1)[0]
        assert "box_map50_95" in section and "yolo11n.pt" in section and "320" in section
        assert "+12.9pp" in section and "+5.3pp" in section
        assert "Accuracy:" in section and "Data:" in section
        assert "below the saturation size" in section
        assert "A∞ (reference)" in section

    @pytest.mark.parametrize("target", [0.45, 0.6, 0.65])
    def test_markdown_never_asserts_a_target_is_unreachable(self, tmp_path: Path, target: float) -> None:
        markdown = render_markdown(_report(_project(tmp_path, target_value=target))).lower()
        for phrase in ("unreachable", "cannot reach", "does not reach it", "impossible", "maximum performance",
                       "max performance", "% of the saturation"):
            assert phrase not in markdown, phrase

    def test_target_above_the_interval_mentions_that_settings_change_the_curve(self, tmp_path: Path) -> None:
        markdown = render_markdown(_report(_project(tmp_path, target_value=0.65)))
        assert "not predicted by adding data alone" in markdown
        assert "model or input size" in markdown


def test_previous_report_versions_still_validate() -> None:
    fixtures = Path(__file__).parent / "fixtures" / "reports"
    for path in sorted(fixtures.glob("report-0.3.0-*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        assert report["schema_version"] == "0.3.0"
        assert "saturation" not in report["progress"]
        assert schema_errors("report.schema.json", report) == [], path.name


def _image_numbers(value: object) -> list[int]:
    if isinstance(value, dict):
        return [n for k, v in value.items() if k not in ("greater_than", "less_than", "level") for n in _image_numbers(v)]
    return [value] if isinstance(value, int) and not isinstance(value, bool) else []


class TestSupportedRange:
    @staticmethod
    def _curve(fit: PowerLaw) -> ScalingFit:
        runs = [type("Run", (), {"images": size})() for size in SIZES]
        return ScalingFit(fit=fit, fits=[fit] * 10, noise=[0.0] * 10, runs=runs, config={"epsilon": 0.005})

    @pytest.mark.parametrize("fit", [
        PowerLaw(a_inf=0.3, a=0.05, b=0.02, sse=0.0),
        PowerLaw(a_inf=0.5, a=1e-9, b=0.02, sse=0.0),
    ], ids=["negative_extrapolation", "d_star_underflows_to_zero"])
    def test_saturation_point_below_the_smallest_scale_is_read_at_that_scale(self, fit: PowerLaw) -> None:
        value, interval = saturation_point(self._curve(fit))
        assert value == pytest.approx(fit.predict(SIZES[0]))
        assert 0 <= interval["lower"] <= interval["upper"] <= 1

    @pytest.mark.parametrize("epsilon", [0.001, 0.01, 0.05, 0.3])
    def test_image_counts_never_leave_the_supported_range(self, tmp_path: Path, epsilon: float) -> None:
        project = _project(tmp_path)
        project.write_config(epsilon=epsilon)
        report = _report(project)
        saturation = report["progress"]["saturation"]
        sufficiency = next(m for m in report["metrics"] if m["metric_id"] == "data_sufficiency")
        for side in ("lower", "upper"):
            if sufficiency.get("uncertainty"):
                assert SIZES[0] <= sufficiency["uncertainty"][side] <= 800
        point = saturation["saturation"]
        for count in _image_numbers(point["images"]) + _image_numbers(point["images_interval"]):
            assert SIZES[0] <= count <= 800
        for count in _image_numbers(saturation["additional_images"]):
            assert 0 <= count <= 800 - 120

    def test_observed_at_or_beyond_a_lower_bound_is_at_or_above_saturation(self, tmp_path: Path) -> None:
        project = _project(tmp_path)
        project.write_config(epsilon=0.3)
        saturation = _saturation(project)
        assert saturation["saturation"]["images"] == {"less_than": SIZES[0]}
        assert saturation["data_status"] == "at_or_above_saturation"
        assert saturation["additional_images"]["value"] == 0


class TestObservedRange:
    def test_curve_is_not_read_below_the_smallest_scale(self, tmp_path: Path) -> None:
        saturation = _saturation(_project(tmp_path, analyzed_size=20))
        assert saturation["observed"]["images"] == 20
        assert saturation["curve_at_observed"] is None and saturation["doubling_gain_pp"] is None
        assert saturation["below_scaling_curve"] is False
        assert saturation["accuracy_gap_pp"] is not None

    def test_doubling_beyond_the_supported_range_is_not_estimated(self, tmp_path: Path) -> None:
        saturation = _saturation(_project(tmp_path, max_extrapolation=1))
        assert saturation["observed"]["images"] == 120
        assert saturation["curve_at_observed"] is not None
        assert saturation["doubling_gain_pp"] is None

    def test_markdown_says_why_the_curve_values_are_missing(self, tmp_path: Path) -> None:
        markdown = render_markdown(_report(_project(tmp_path, analyzed_size=20)))
        assert "outside the curve's supported range" in markdown


class TestRemainingBounds:
    @pytest.mark.parametrize("bound, images, expected", [
        ({"greater_than": 800}, 120, {"greater_than": 680}),
        ({"greater_than": 800}, 800, {"greater_than": 0}),
        ({"greater_than": 800}, 900, {"at_least": 0}),
        ({"less_than": 50}, 120, 0),
        ({"less_than": 500}, 120, {"less_than": 380}),
        (500, 120, 380),
        (100, 120, 0),
    ])
    def test_remaining_images_keep_a_true_bound(self, bound: object, images: int, expected: object) -> None:
        from saturation import _remaining
        assert _remaining(bound, images) == expected


@pytest.mark.parametrize("images, lower, upper, status", [
    (500, 100, 1000, "within_interval"),
    (50, 100, 1000, "below_saturation"),
    (2000, 100, 1000, "at_or_above_saturation"),
    (500, {"less_than": 200}, 1000, "within_interval"),
    (150, {"less_than": 200}, 1000, "unknown"),
    (500, 100, {"greater_than": 400}, "unknown"),
    (300, 100, {"greater_than": 400}, "within_interval"),
    (5000, {"greater_than": 4000}, {"greater_than": 4000}, "unknown"),
    (3000, {"greater_than": 4000}, {"greater_than": 4000}, "below_saturation"),
    (50, {"less_than": 100}, {"less_than": 100}, "unknown"),
    (150, {"less_than": 100}, {"less_than": 100}, "at_or_above_saturation"),
])
def test_data_status_is_unknown_when_a_bound_does_not_place_the_data(images: int, lower, upper, status: str) -> None:
    assert _data_status(images, {"level": 0.9, "lower": lower, "upper": upper}) == status
