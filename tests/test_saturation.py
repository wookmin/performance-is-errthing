from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from common import schema_errors
from conftest import FakeRunner
from generate_report import BAR_WIDTH, render_markdown, saturation_bar
from run_inspection import inspect_project
from saturation import _data_status, refits_beyond_range, saturation_point, saturation_progress
from scaling_fit import PowerLaw, ScalingFit
from test_analyze_scaling import A_INF, B_EXP, EVALUATOR, SIZES, SPLIT_HASH, ScalingProject, power_law

NOW = datetime(2026, 12, 1, 7, 0, tzinfo=timezone.utc)
EPSILON = 0.05
A_AT_D_STAR = A_INF - EPSILON / (1 - 2 ** -B_EXP)


def _project(tmp_path: Path, *, analyzed_size: int = 120, analyzed_value: float = 0.30, args: dict | None = None,
             record_split: bool = True, evaluator_version: str = EVALUATOR["version"], repeats: bool = False,
             **options) -> ScalingProject:
    project = ScalingProject(tmp_path / "project")
    for size in SIZES:
        if repeats:
            project.add_run(size, seed=0, value=power_law(size) - 0.001)
            project.add_run(size, seed=1, value=power_law(size) + 0.001)
        else:
            project.add_run(size)
    analyzed = project.add_run(analyzed_size, seed=7, value=analyzed_value, tag="_analyzed", args=args)
    project.entries.pop()
    newest = (project.root / analyzed).stat().st_mtime + 60
    os.utime(project.root / analyzed, (newest, newest))
    project.write_config(epsilon=EPSILON, **options)
    (project.root / "requirements.txt").write_text(f"ultralytics=={evaluator_version}\n")
    config = {"version": 1}
    if record_split:
        config["training_runs"] = [{"results": analyzed, "split_hash": SPLIT_HASH,
                                    "evaluator": {**EVALUATOR, "version": evaluator_version}}]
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
    def test_a_run_on_a_dataset_with_another_number_of_classes_is_not_placed(self, tmp_path: Path) -> None:
        project = _project(tmp_path, analyzed_size=60)
        data = project.root / "scaling" / "data_60_0.yaml"
        data.write_text(yaml.safe_dump({**yaml.safe_load(data.read_text()), "names": ["obj", "part"]}))
        saturation = _saturation(project)
        assert saturation["observed"] is None
        assert "number of classes in its dataset YAML differs from the scaling runs' (2 vs 1)" in \
            saturation["observed_unavailable"]

    def test_the_evaluator_version_of_the_analyzed_run_may_be_written_another_way(self, tmp_path: Path) -> None:
        assert _saturation(_project(tmp_path, evaluator_version=EVALUATOR["version"] + ".0"))["observed"] is not None

    def test_values_match_the_closed_form(self, tmp_path: Path) -> None:
        saturation = _saturation(_project(tmp_path))
        assert saturation["metric_id"] == "box_map50_95"
        assert saturation["epsilon"] == EPSILON
        assert saturation["model"] == "yolo11n.pt" and saturation["imgsz"] == 320
        assert saturation["observed"] == {"source": "runs/n120_o0_s7_analyzed/results.csv", "images": 120,
                                          "value": pytest.approx(0.30)}
        assert saturation["curve_at_observed"]["value"] == pytest.approx(power_law(120), abs=1e-4)
        assert saturation["saturation"]["images"] is None
        assert saturation["saturation"]["value"] == pytest.approx(A_AT_D_STAR, abs=1e-4)
        assert saturation["asymptote"]["value"] == pytest.approx(A_INF, abs=1e-4)
        assert saturation["accuracy_gap_pp"] == pytest.approx(100 * (A_AT_D_STAR - 0.30), abs=1e-2)
        assert saturation["data_status"] == "unknown"

    def test_saturation_point_is_below_the_asymptote_by_the_closed_form(self, tmp_path: Path) -> None:
        saturation = _saturation(_project(tmp_path))
        difference = saturation["asymptote"]["value"] - saturation["saturation"]["value"]
        assert difference == pytest.approx(EPSILON / (1 - 2 ** -B_EXP), abs=1e-4)
        assert difference > 0

    def test_gap_keeps_its_sign_at_the_largest_scale(self, tmp_path: Path) -> None:
        saturation = _saturation(_project(tmp_path, analyzed_size=200))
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
        ({"args": {"fraction": [1.0, 0.1]}}, "part of its evaluation split"),
    ])
    def test_mismatched_run_shows_no_observed_value(self, tmp_path: Path, overrides: dict, fragment: str) -> None:
        saturation = _saturation(_project(tmp_path, **overrides))
        assert saturation["observed"] is None
        assert fragment in saturation["observed_unavailable"]
        for field in ("curve_at_observed", "accuracy_gap_pp", "data_status"):
            assert saturation[field] is None, field
        assert saturation["below_scaling_curve"] is False
        assert saturation["saturation"]["value"] == pytest.approx(A_AT_D_STAR, abs=1e-4)

    def test_markdown_explains_why_the_observed_value_is_missing(self, tmp_path: Path) -> None:
        markdown = render_markdown(_report(_project(tmp_path, record_split=False)))
        assert "current measurement not shown" in markdown


class TestDataEffects:
    def test_the_gain_from_doubling_is_the_measured_one_not_the_curves(self, tmp_path: Path) -> None:
        """Every curve shown for the VOC runs predicted too little (real-cases.md, section 25)."""
        report = _report(_project(tmp_path, repeats=True))
        assert report["data_scaling"]["doubling_gain"]["to_images"] == 200
        assert "doubling_gain_pp" not in report["progress"]["saturation"]
        section = render_markdown(report).split("## Saturation Bar", 1)[1].split("\n## ", 1)[0]
        data = next(line for line in section.splitlines() if line.startswith("- Data: current 120 images"))
        assert "doubling the data on the curve" not in data

    @pytest.mark.parametrize("value, relation, text", [
        (0.5, "below_asymptote_interval", "the curve predicts reaching it by adding data. How many images that takes is not known."),
        (0.6, "within_asymptote_interval", "the current experiments cannot tell whether adding data reaches it"),
        (0.65, "above_asymptote_interval", "Changing the model or input size changes the curve itself."),
    ])
    def test_a_target_is_placed_against_the_asymptote_without_an_image_count(
        self, tmp_path: Path, value: float, relation: str, text: str
    ) -> None:
        """One of the 52 image ranges the curve gave for the VOC runs held the images it took (real-cases.md, section 25)."""
        report = _report(_project(tmp_path, target_value=value))
        saturation = report["progress"]["saturation"]
        assert saturation["target"] == {"value": value, "relation": relation, "reached": None,
                                        "asymptote_interval": saturation["asymptote"]["interval"]}
        assert saturation["asymptote"]["interval"]["upper"] == pytest.approx(A_INF, abs=1e-4)
        row = next(line for line in render_markdown(report).splitlines() if line.startswith("- Target "))
        assert row.endswith(text) and "training images" not in row

    @pytest.mark.parametrize("target", [0.2, 0.45])
    def test_a_target_a_scaling_run_reached_is_not_said_to_need_more_data(self, tmp_path: Path, target: float) -> None:
        report = _report(_project(tmp_path, target_value=target))
        best = max(report["data_scaling"]["points"], key=lambda point: point["value"])
        reached = report["progress"]["saturation"]["target"]["reached"]
        assert reached == {"source": best["results"], "images": 200, "value": best["value"]} and best["value"] >= target
        row = next(line for line in render_markdown(report).splitlines() if line.startswith("- Target "))
        assert row == (f"- Target {target * 100:.1f}%: already reached, {best['value'] * 100:.1f}% at 200 images "
                       f"(`{best['results']}`). It lies below the A∞ interval (60.0–60.0%).")

    @pytest.mark.parametrize("target, value, place", [
        (0.5, 0.52, "below"), (0.6, 0.62, "inside"), (0.65, 0.66, "above")])
    def test_a_target_only_the_analyzed_run_reached_is_reached(self, tmp_path: Path, target: float, value: float,
                                                               place: str) -> None:
        report = _report(_project(tmp_path, analyzed_value=value, target_value=target))
        saturation = report["progress"]["saturation"]
        assert saturation["target"]["reached"] == {"source": saturation["observed"]["source"], "images": 120, "value": value}
        markdown = render_markdown(report)
        row = next(line for line in markdown.splitlines() if line.startswith("- Target "))
        assert f"already reached, {value * 100:.1f}% at 120 images" in row and f"It lies {place} the A∞ interval" in row
        assert "adding data" not in row
        assert f"- target {target * 100:.1f}%: the best scaling run is below it" in markdown

    @pytest.mark.parametrize("bound", ["lower", "upper"])
    def test_a_target_on_a_bound_of_the_interval_is_inside_it(self, tmp_path: Path, bound: str) -> None:
        interval = _saturation(_project(tmp_path / "first", repeats=True))["asymptote"]["interval"]
        assert interval["lower"] < interval["upper"]
        target = _saturation(_project(tmp_path / "second", repeats=True, target_value=interval[bound]))["target"]
        assert target["asymptote_interval"] == interval
        assert target["relation"] == "within_asymptote_interval"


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

    def test_gains_that_do_not_shrink_leave_the_bar_undrawn(self, tmp_path: Path) -> None:
        project = ScalingProject(tmp_path / "project")
        for size, mean in {40: 0.2909, 80: 0.3833, 120: 0.4092, 160: 0.4451, 200: 0.448}.items():
            for seed, step in enumerate((-0.0003, 0.0003)):
                project.add_run(size, seed, value=mean + step)
        project.write_config(epsilon=EPSILON, target_value=0.6)
        report = _report(project)
        saturation = report["progress"]["saturation"]
        assert set(saturation) == {"reason", "required_inputs"} and "do not shrink" in saturation["reason"]
        assert report["data_scaling"]["fit"] is not None
        markdown = render_markdown(report)
        assert "Saturation bar not drawn" in markdown
        assert "- target 60.0%: the best scaling run is below it\n" in markdown

    def test_contradicting_gains_ask_for_repeats_with_new_images_not_for_what_is_there(self, tmp_path: Path) -> None:
        project = ScalingProject(tmp_path / "project")
        for size, mean in {40: 0.2909, 80: 0.3833, 120: 0.4092, 160: 0.4451, 200: 0.448}.items():
            for seed, step in enumerate((-0.0003, 0.0003)):
                project.add_run(size, seed, value=mean + step)
        project.write_config(epsilon=EPSILON)
        report = _report(project)
        uncomputed = next(u for u in report["uncomputed"] if u["metric_id"] == "data_sufficiency")
        for needs in (report["progress"]["saturation"]["required_inputs"], uncomputed["required_inputs"]):
            assert len(needs) == 1 and "its own draw of the images" in needs[0]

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
        assert "+12.9pp" in section
        assert "Accuracy:" in section and "Data:" in section
        assert "D* undetermined by the runs (see Data Saturation)" in section and "\n## Data Saturation\n" in markdown
        assert "not placed against D*" in section
        assert "images to the saturation point" not in section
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

    @pytest.mark.parametrize("epsilon, d_star", [(0.001, {"greater_than": 80}), (0.05, {"greater_than": 80}),
                                                 (0.062, None), (0.3, {"less_than": 200})])
    def test_d_star_in_the_bar_is_the_measured_statement(self, tmp_path: Path, epsilon: float, d_star: object) -> None:
        project = _project(tmp_path, repeats=True, analyzed_size=200)
        project.write_config(epsilon=epsilon)
        saturation = _saturation(project)
        assert saturation["saturation"]["images"] == d_star
        assert "images_interval" not in saturation["saturation"] and "additional_images" not in saturation
        assert saturation["data_status"] == ("at_or_above_saturation" if d_star == {"less_than": 200} else "unknown")

    def test_data_at_most_the_start_of_a_gaining_doubling_is_below_saturation(self, tmp_path: Path) -> None:
        report = _report(_project(tmp_path, repeats=True, analyzed_size=60))
        assert report["progress"]["saturation"]["data_status"] == "below_saturation"
        section = render_markdown(report).split("## Saturation Bar", 1)[1].split("\n## ", 1)[0]
        assert "D* > 80 images, below D*" in section


class TestBeyondTheSupportedRange:
    """The runs span 40-200 images and the curve is read up to 4 times that: at epsilon 1pp its D* is near 3,400."""

    def test_accuracy_at_a_d_star_out_of_range_is_not_read(self, tmp_path: Path) -> None:
        project = _project(tmp_path, repeats=True)
        project.write_config(epsilon=0.01)
        report = _report(project)
        found = report["progress"]["saturation"]
        assert found["saturation"]["images"] == {"greater_than": 80}
        assert (found["saturation"]["value"], found["saturation"]["interval"], found["accuracy_gap_pp"]) == (None, None, None)
        assert "outside the observed range" in found["saturation"]["unavailable"]
        assert found["asymptote"]["value"] and found["curve_at_observed"]["value"]
        section = render_markdown(report).split("## Saturation Bar", 1)[1].split("\n## ", 1)[0]
        assert "saturation point not read" in section and "outside the observed range" in section
        assert "gap" not in section and "saturation point 5" not in section
        assert "┊" in section and "│" not in section

    def test_accuracy_at_a_d_star_in_range_is_read(self, tmp_path: Path) -> None:
        found = _saturation(_project(tmp_path, repeats=True))
        assert found["saturation"]["value"] == pytest.approx(A_AT_D_STAR, abs=5e-3)
        assert found["accuracy_gap_pp"] is not None and "unavailable" not in found["saturation"]


class TestRefitsBeyondTheSupportedRange:
    """The interval keeps the refits whose D* is beyond the range, and the report says how many there are."""
    LAW = PowerLaw(a_inf=0.6, a=2.0, b=0.5, sse=0.0)
    FAR = PowerLaw(a_inf=0.7, a=2.0, b=0.3, sse=0.0)

    def _curve(self, far: int) -> ScalingFit:
        runs = [SimpleNamespace(images=n) for n in SIZES]
        return ScalingFit(self.LAW, [self.LAW] * (400 - far) + [self.FAR] * far, [], runs,  # type: ignore[arg-type]
                          {"epsilon": EPSILON, "max_extrapolation": 4})

    @pytest.mark.parametrize("far", [0, 1, 204])
    def test_they_are_counted(self, far: int) -> None:
        assert self.LAW.d_star(EPSILON) < 800 < self.FAR.d_star(EPSILON)
        assert refits_beyond_range(self._curve(far)) == ({"count": far, "refits": 400} if far else None)

    def test_the_report_says_so(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        project = _project(tmp_path, repeats=True)
        section = render_markdown(_report(project))
        assert "refits" not in section
        monkeypatch.setattr("saturation.refits_beyond_range", lambda _: {"count": 204, "refits": 400})
        report = _report(project)
        assert report["progress"]["saturation"]["saturation"]["refits_beyond_range"] == {"count": 204, "refits": 400}
        assert "204 of 400 refits of the curve put D* beyond the range" in render_markdown(report)


class TestObservedRange:
    def test_curve_is_not_read_below_the_smallest_scale(self, tmp_path: Path) -> None:
        saturation = _saturation(_project(tmp_path, analyzed_size=20))
        assert saturation["observed"]["images"] == 20
        assert saturation["curve_at_observed"] is None and saturation["below_scaling_curve"] is False
        assert saturation["accuracy_gap_pp"] is not None

    @pytest.mark.parametrize("size, read", [(200, True), (240, False)])
    def test_curve_is_not_read_beyond_the_supported_range(self, tmp_path: Path, size: int, read: bool) -> None:
        analysis = _project(tmp_path).analyze(epsilon=EPSILON, max_extrapolation=1)
        observed = {"source": "results.csv", "images": size, "value": 0.30}
        saturation = saturation_progress(analysis, observed, None, [])
        assert (saturation["curve_at_observed"] is not None) is read
        assert saturation["accuracy_gap_pp"] is not None

    def test_markdown_says_why_the_curve_values_are_missing(self, tmp_path: Path) -> None:
        markdown = render_markdown(_report(_project(tmp_path, analyzed_size=20)))
        assert "outside the curve's supported range" in markdown


@pytest.mark.parametrize("images, d_star, status", [
    (60, {"greater_than": 80}, "below_saturation"),
    (80, {"greater_than": 80}, "below_saturation"),
    (120, {"greater_than": 80}, "unknown"),
    (200, {"less_than": 200}, "at_or_above_saturation"),
    (120, {"less_than": 200}, "unknown"),
    (120, None, "unknown"),
])
def test_data_status_is_placed_only_where_the_measured_d_star_reaches_the_data(images: int, d_star: object,
                                                                               status: str) -> None:
    assert _data_status(images, d_star) == status
