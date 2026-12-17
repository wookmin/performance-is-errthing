from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
import yaml
from common import ConfigError, schema_errors
from conftest import SECRET_VALUE, FakeRunner
from environment_best import rank_saturation
from evaluations import EVALUATIONS_FILE
from generate_report import render_markdown
from run_inspection import inspect_project
from test_analyze_scaling import SIZES, ScalingProject, power_law

NOW = datetime(2026, 12, 1, 7, 0, tzinfo=timezone.utc)
DEVICE = "RPi 5 + Hailo-8L"
HASH = "sha256:" + "a" * 64
OTHER_HASH = "sha256:" + "b" * 64
ACCURACY_EVALUATOR = {"package": "ultralytics", "version": "8.4.226"}
BENCH_EVALUATOR = {"package": "hailo-bench", "version": "4.20.0"}


def _accuracy(evaluation_id: str, value: float, *, metric_id: str = "box_map50_95", split_hash: str = HASH,
              evaluator: dict | None = None, input_size: int = 320, precision: str | None = "int8") -> dict[str, Any]:
    conditions = {"input_size": input_size} | ({"precision": precision} if precision else {})
    return {
        "evaluation_id": evaluation_id, "model": {"id": evaluation_id}, "task": "detection", "split": "val",
        "dataset": {"id": "parts", "split_hash": split_hash}, "evaluator": evaluator or dict(ACCURACY_EVALUATOR),
        "conditions": conditions, "metrics": [{"metric_id": metric_id, "raw_value": value}],
        "source": {"kind": "USER_DECLARED"},
    }


def _bench(evaluation_id: str, *, device: str | None = DEVICE, model: str | None = None, input_size: int = 320,
           extra: dict | None = None, **metrics: float) -> dict[str, Any]:
    conditions = ({"input_size": input_size, "batch_size": 1, "precision": "int8", "includes_pre_post": True}
                  | ({"device": device} if device else {}) | (extra or {}))
    return {
        "evaluation_id": evaluation_id, "model": {"id": model or evaluation_id.removesuffix("-hw")},
        "task": "detection", "split": "val",
        "dataset": {"id": "parts", "split_hash": HASH}, "evaluator": dict(BENCH_EVALUATOR), "conditions": conditions,
        "metrics": [{"metric_id": k, "raw_value": v} for k, v in metrics.items()], "source": {"kind": "USER_DECLARED"},
    }


def _setting(setting_id: str, accuracy: str, *measurements: str, scaling_runs: str | None = None) -> dict[str, Any]:
    entry: dict[str, Any] = {"setting_id": setting_id, "accuracy": accuracy, "measurements": list(measurements)}
    return entry | ({"scaling_runs": scaling_runs} if scaling_runs else {})


CONSTRAINTS = [{"metric_id": "latency_p95", "limit": 50}, {"metric_id": "peak_memory", "limit": 2.0}]


def _standard_records() -> tuple[list[dict], list[dict]]:
    records = [
        _accuracy("n320", 0.40), _bench("n320-hw", latency_p95=20, peak_memory=0.8),
        _accuracy("s320", 0.46, input_size=320), _bench("s320-hw", latency_p95=45, peak_memory=1.5),
        _accuracy("s640", 0.52, input_size=640), _bench("s640-hw", input_size=640, latency_p95=140, peak_memory=1.9),
    ]
    settings = [_setting("yolo11n-320", "n320", "n320-hw"), _setting("yolo11s-320", "s320", "s320-hw"),
                _setting("yolo11s-640", "s640", "s640-hw")]
    return records, settings


def _write(root: Path, records: list[dict], settings: list[dict], *, accuracy_metric: str = "box_map50_95",
           constraints: list[dict] | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    content = {"version": 1, "evaluations": records, "deployment": {
        "device": DEVICE, "accuracy_metric": accuracy_metric,
        "constraints": CONSTRAINTS if constraints is None else constraints, "settings": settings,
    }}
    (root / EVALUATIONS_FILE).write_text(json.dumps(content), encoding="utf-8")
    return root


def _report(root: Path) -> dict:
    report = inspect_project(root, runner=FakeRunner({}), reader=lambda _: None, now=lambda: NOW,
                             sleep=lambda _: None, system="Linux")
    assert schema_errors("report.schema.json", report) == []
    return report


def _environment(root: Path) -> dict:
    return _report(root)["environment_best"]


def _setting_out(environment: dict, setting_id: str) -> dict:
    return next(s for s in environment["settings"] if s["setting_id"] == setting_id)


class TestConstraints:
    def test_setting_over_a_limit_fails_and_is_not_ranked(self, tmp_path: Path) -> None:
        environment = _environment(_write(tmp_path, *_standard_records()))
        s640 = _setting_out(environment, "yolo11s-640")
        assert [c["status"] for c in s640["constraints"]] == ["fail", "pass"]
        assert s640["eligible"] is False
        ranked = [r["setting_id"] for r in environment["rankings"]["measured_accuracy"]["ranked"]]
        assert "yolo11s-640" not in ranked

    def test_value_equal_to_the_limit_passes(self, tmp_path: Path) -> None:
        records = [_accuracy("a", 0.4), _bench("a-hw", latency_p95=50, peak_memory=2.0)]
        environment = _environment(_write(tmp_path, records, [_setting("a", "a", "a-hw")]))
        assert [c["status"] for c in _setting_out(environment, "a")["constraints"]] == ["pass", "pass"]

    def test_higher_is_better_limit_is_a_minimum(self, tmp_path: Path) -> None:
        records = [_accuracy("a", 0.4), _bench("a-hw", throughput=20.0), _accuracy("b", 0.5),
                   _bench("b-hw", throughput=35.0)]
        settings = [_setting("a", "a", "a-hw"), _setting("b", "b", "b-hw")]
        environment = _environment(_write(tmp_path, records, settings,
                                          constraints=[{"metric_id": "throughput", "limit": 30}]))
        assert _setting_out(environment, "a")["constraints"][0]["status"] == "fail"
        assert _setting_out(environment, "b")["constraints"][0]["status"] == "pass"

    @pytest.mark.parametrize("bench, fragment", [
        (_bench("a-hw", device="Jetson Orin", latency_p95=10, peak_memory=1.0), "another device"),
        (_bench("a-hw", device=None, latency_p95=10, peak_memory=1.0), "another device"),
        (_bench("a-hw", latency_p95=10), "no measurement"),
    ])
    def test_missing_or_foreign_measurement_is_unmeasured(self, tmp_path: Path, bench: dict, fragment: str) -> None:
        environment = _environment(_write(tmp_path, [_accuracy("a", 0.4), bench], [_setting("a", "a", "a-hw")]))
        setting = _setting_out(environment, "a")
        unmeasured = [c for c in setting["constraints"] if c["status"] == "unmeasured"]
        assert unmeasured and any(fragment in c["reason"] for c in unmeasured)
        assert setting["eligible"] is False

    def test_metric_measured_twice_is_unmeasured(self, tmp_path: Path) -> None:
        records = [_accuracy("a", 0.4), _bench("a-hw1", model="a", latency_p95=10, peak_memory=1.0),
                   _bench("a-hw2", model="a", latency_p95=12)]
        environment = _environment(_write(tmp_path, records, [_setting("a", "a", "a-hw1", "a-hw2")]))
        latency = _setting_out(environment, "a")["constraints"][0]
        assert latency["status"] == "unmeasured" and "more than once" in latency["reason"]

    def test_refused_accuracy_is_not_ranked(self, tmp_path: Path) -> None:
        records = [_accuracy("a", 45.0), _bench("a-hw", latency_p95=10, peak_memory=1.0)]
        environment = _environment(_write(tmp_path, records, [_setting("a", "a", "a-hw")]))
        setting = _setting_out(environment, "a")
        assert setting["accuracy"]["status"] == "UNKNOWN" and setting["eligible"] is False


class TestMeasuredRanking:
    def test_eligible_settings_are_ranked_by_accuracy_with_difference_to_best(self, tmp_path: Path) -> None:
        ranking = _environment(_write(tmp_path, *_standard_records()))["rankings"]["measured_accuracy"]
        assert [r["setting_id"] for r in ranking["ranked"]] == ["yolo11s-320", "yolo11n-320"]
        assert ranking["best"] == ["yolo11s-320"]
        assert [r["difference"] for r in ranking["ranked"]] == [0.0, pytest.approx(-6.0)]
        assert ranking["ranked"][0]["difference_unit"] == "pp"

    def test_lower_is_better_metric_ranks_the_lowest_first(self, tmp_path: Path) -> None:
        records = [_accuracy("a", 3.5, metric_id="rmse"), _bench("a-hw", latency_p95=10, peak_memory=1.0),
                   _accuracy("b", 3.1, metric_id="rmse"), _bench("b-hw", latency_p95=10, peak_memory=1.0)]
        settings = [_setting("a", "a", "a-hw"), _setting("b", "b", "b-hw")]
        ranking = _environment(_write(tmp_path, records, settings, accuracy_metric="rmse"))["rankings"]["measured_accuracy"]
        assert [r["setting_id"] for r in ranking["ranked"]] == ["b", "a"]
        assert ranking["ranked"][1]["difference"] == pytest.approx(0.4)

    def test_equal_best_values_are_all_best(self, tmp_path: Path) -> None:
        records = [_accuracy("a", 0.4), _bench("a-hw", latency_p95=10, peak_memory=1.0),
                   _accuracy("b", 0.4), _bench("b-hw", latency_p95=10, peak_memory=1.0)]
        settings = [_setting("a", "a", "a-hw"), _setting("b", "b", "b-hw")]
        assert _environment(_write(tmp_path, records, settings))["rankings"]["measured_accuracy"]["best"] == ["a", "b"]

    @pytest.mark.parametrize("override, fragment", [
        ({"split_hash": OTHER_HASH}, "split_hash"),
        ({"evaluator": {"package": "ultralytics", "version": "8.3.0"}}, "evaluator"),
    ])
    def test_incomparable_accuracy_records_leave_the_ranking_unknown(self, tmp_path: Path, override: dict,
                                                                     fragment: str) -> None:
        records, settings = _standard_records()
        records[2] = _accuracy("s320", 0.46, **override)
        ranking = _environment(_write(tmp_path, records, settings))["rankings"]["measured_accuracy"]
        assert "ranked" not in ranking and fragment in ranking["reason"]

    @pytest.mark.parametrize("box_types", [("axis_aligned", "oriented"), ("axis_aligned", None)])
    def test_accuracy_records_of_different_box_types_are_not_ranked(self, tmp_path: Path,
                                                                    box_types: tuple[str | None, ...]) -> None:
        records = [_accuracy("a", 0.40), _bench("a-hw", latency_p95=10, peak_memory=1.0),
                   _accuracy("b", 0.38), _bench("b-hw", latency_p95=10, peak_memory=1.0)]
        for record, box_type in zip((records[0], records[2]), box_types):
            if box_type:
                record.setdefault("conditions", {})["box_type"] = box_type
        settings = [_setting("a", "a", "a-hw"), _setting("b", "b", "b-hw")]
        ranking = _environment(_write(tmp_path, records, settings))["rankings"]["measured_accuracy"]
        assert "ranked" not in ranking and "box_type" in ranking["reason"]

    def test_no_eligible_setting(self, tmp_path: Path) -> None:
        records = [_accuracy("a", 0.4), _bench("a-hw", latency_p95=99, peak_memory=1.0)]
        ranking = _environment(_write(tmp_path, records, [_setting("a", "a", "a-hw")]))["rankings"]["measured_accuracy"]
        assert "no setting" in ranking["reason"]

    def test_saturation_ranking_needs_estimates_for_every_candidate(self, tmp_path: Path) -> None:
        ranking = _environment(_write(tmp_path, *_standard_records()))["rankings"]["saturation_point"]
        assert "scaling_runs" in ranking["reason"]


class TestLinkedSetup:
    @pytest.mark.parametrize("bench, fragment", [
        (_bench("a-hw", model="yolo11s", latency_p95=10, peak_memory=1.0), "different model"),
        (_bench("a-hw", input_size=640, latency_p95=10, peak_memory=1.0), "input_size"),
        (_bench("a-hw", extra={"threshold": 0.5}, latency_p95=10, peak_memory=1.0), "threshold"),
        (_bench("a-hw", extra={"includes_pre_post": False}, latency_p95=10, peak_memory=1.0), None),
    ])
    def test_measurement_must_describe_the_accuracy_setup(self, tmp_path: Path, bench: dict,
                                                           fragment: str | None) -> None:
        environment = _environment(_write(tmp_path, [_accuracy("a", 0.4), bench], [_setting("a", "a", "a-hw")]))
        setting = _setting_out(environment, "a")
        if fragment is None:
            assert setting["eligible"] is True
            return
        assert [c["status"] for c in setting["constraints"]] == ["unmeasured", "unmeasured"]
        assert fragment in setting["constraints"][0]["reason"]
        assert setting["eligible"] is False

    def test_accuracy_without_the_measured_precision_is_a_different_setup(self, tmp_path: Path) -> None:
        records = [_accuracy("a", 0.4, precision=None), _bench("a-hw", latency_p95=10, peak_memory=1.0)]
        setting = _setting_out(_environment(_write(tmp_path, records, [_setting("a", "a", "a-hw")])), "a")
        assert "precision" in setting["constraints"][0]["reason"]
        assert setting["eligible"] is False

    def test_shared_condition_that_differs_is_a_different_setup(self, tmp_path: Path) -> None:
        accuracy = _accuracy("a", 0.4)
        accuracy["conditions"]["precision"] = "fp32"
        records = [accuracy, _bench("a-hw", latency_p95=10, peak_memory=1.0)]
        setting = _setting_out(_environment(_write(tmp_path, records, [_setting("a", "a", "a-hw")])), "a")
        assert "precision" in setting["constraints"][0]["reason"]
        assert setting["eligible"] is False

    def test_accuracy_measured_on_another_device_is_still_the_same_setup(self, tmp_path: Path) -> None:
        accuracy = _accuracy("a", 0.4)
        accuracy["conditions"] |= {"device": "A100", "batch_size": 32}
        records = [accuracy, _bench("a-hw", latency_p95=10, peak_memory=1.0)]
        setting = _setting_out(_environment(_write(tmp_path, records, [_setting("a", "a", "a-hw")])), "a")
        assert setting["eligible"] is True

    def test_timing_without_pre_post_scope_is_unmeasured(self, tmp_path: Path) -> None:
        bench = _bench("a-hw", latency_p95=10, peak_memory=1.0)
        del bench["conditions"]["includes_pre_post"]
        setting = _setting_out(_environment(_write(tmp_path, [_accuracy("a", 0.4), bench],
                                                   [_setting("a", "a", "a-hw")])), "a")
        latency, memory = setting["constraints"]
        assert latency["status"] == "unmeasured" and "includes_pre_post" in latency["reason"]
        assert memory["status"] == "pass"


class TestSaturationRanking:
    def _project(self, tmp_path: Path, shift: float = 0.1) -> Path:
        project = ScalingProject(tmp_path / "project")
        files = {}
        for name, offset, delta in (("a", 0, 0.0), ("b", 1, -shift)):
            project.entries = []
            for size in SIZES:
                project.add_run(size, offset=offset, value=power_law(size) + delta, tag=f"_{name}")
            files[name] = f"experiments/{name}.yaml"
            (project.root / "experiments").mkdir(exist_ok=True)
            (project.root / files[name]).write_text(yaml.safe_dump({
                "version": 1, "metric_id": "box_map50_95", "epsilon": 0.05, "runs": project.entries}))
        records = [_accuracy("a", 0.40), _bench("a-hw", latency_p95=10, peak_memory=1.0),
                   _accuracy("b", 0.38), _bench("b-hw", latency_p95=10, peak_memory=1.0)]
        settings = [_setting("a", "a", "a-hw", scaling_runs=files["a"]),
                    _setting("b", "b", "b-hw", scaling_runs=files["b"])]
        return _write(project.root, records, settings)

    def test_settings_with_estimates_are_ranked_by_the_saturation_point(self, tmp_path: Path) -> None:
        environment = _environment(self._project(tmp_path))
        ranking = environment["rankings"]["saturation_point"]
        assert [r["setting_id"] for r in ranking["ranked"]] == ["a", "b"]
        assert ranking["ranked"][1]["difference_pp"] == pytest.approx(-10.0, abs=0.01)
        assert ranking["order_established"] is True
        assert _setting_out(environment, "a")["saturation"]["status"] == "ESTIMATED"

    def test_estimates_of_different_box_types_are_not_ranked(self, tmp_path: Path) -> None:
        root = self._project(tmp_path)
        for args in root.glob("runs/*_b/args.yaml"):
            args.write_text(yaml.safe_dump({**yaml.safe_load(args.read_text()), "task": "obb"}))
        ranking = _environment(root)["rankings"]["saturation_point"]
        assert "ranked" not in ranking and "box type" in ranking["reason"]

    def test_estimate_outside_the_supported_range_is_not_ranked(self, tmp_path: Path) -> None:
        root = self._project(tmp_path)
        path = root / "experiments" / "b.yaml"
        path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), "epsilon": 0.001}))
        environment = _environment(root)
        saturation = _setting_out(environment, "b")["saturation"]
        assert saturation["status"] == "UNKNOWN" and saturation["value"] is None
        assert "D*" in saturation["reason"]
        assert "UNKNOWN" in environment["rankings"]["saturation_point"]["reason"]

    def test_rankings_stay_separate(self, tmp_path: Path) -> None:
        rankings = _environment(self._project(tmp_path))["rankings"]
        assert set(rankings) == {"measured_accuracy", "saturation_point"}
        assert "score" not in json.dumps(rankings)

    def test_markdown_shows_both_rankings_and_the_wording(self, tmp_path: Path) -> None:
        markdown = render_markdown(_report(self._project(tmp_path)))
        section = markdown.split("## Environment Best", 1)[1].split("\n## ", 1)[0]
        assert "best among measured setups" in section
        assert "Measured accuracy ranking" in section and "Saturation-point ranking" in section
        lowered = markdown.lower()
        for phrase in ("optimal", "maximum performance", "best possible"):
            assert phrase not in lowered, phrase


class TestRankSaturation:
    def _entry(self, setting_id: str, value: float, lower: float, upper: float) -> dict:
        return {"setting_id": setting_id, "value": value, "interval": {"level": 0.9, "lower": lower, "upper": upper}}

    def test_overlapping_interval_leaves_the_order_unestablished(self) -> None:
        ranking = rank_saturation([self._entry("a", 0.50, 0.48, 0.52), self._entry("b", 0.49, 0.47, 0.485)])
        assert ranking["best"] == ["a"]
        assert ranking["ranked"][1]["overlaps_best"] is True
        assert ranking["order_established"] is False

    def test_separate_intervals_establish_the_order(self) -> None:
        ranking = rank_saturation([self._entry("b", 0.40, 0.39, 0.41), self._entry("a", 0.50, 0.48, 0.52)])
        assert [r["setting_id"] for r in ranking["ranked"]] == ["a", "b"]
        assert ranking["order_established"] is True


class TestRejectedInput:
    @pytest.mark.parametrize("mutate, fragment", [
        (lambda d: d["settings"].append(dict(d["settings"][0])), "duplicate setting_id"),
        (lambda d: d["settings"][0].update(accuracy="missing"), "unknown evaluation_id"),
        (lambda d: d["settings"][0].update(measurements=["missing"]), "unknown evaluation_id"),
        (lambda d: d["settings"][0].update(accuracy="n320-hw"), "accuracy_metric"),
        (lambda d: d.update(accuracy_metric="bleu"), "no definition"),
        (lambda d: d["constraints"].append({"metric_id": "custom.x", "limit": 1}), "no definition"),
        (lambda d: d["settings"][0].update(scaling_runs="experiments/none.yaml"), "scaling_runs"),
    ])
    def test_inconsistent_deployment_is_refused(self, tmp_path: Path, mutate, fragment: str) -> None:
        records, settings = _standard_records()
        root = _write(tmp_path, records, settings)
        content = json.loads((root / EVALUATIONS_FILE).read_text())
        mutate(content["deployment"])
        (root / EVALUATIONS_FILE).write_text(json.dumps(content))
        with pytest.raises(ConfigError, match=fragment):
            _report(root)

    @pytest.mark.parametrize("path", ["../outside.yaml", "/etc/scaling.yaml"])
    def test_scaling_runs_outside_the_project_is_refused_without_echo(self, tmp_path: Path, path: str) -> None:
        records, settings = _standard_records()
        settings[0]["scaling_runs"] = path
        with pytest.raises(ConfigError) as caught:
            _report(_write(tmp_path, records, settings))
        assert path not in str(caught.value)

    def test_errors_never_echo_input_values(self, tmp_path: Path) -> None:
        records, settings = _standard_records()
        settings[0]["setting_id"] = f"{SECRET_VALUE} with spaces"
        with pytest.raises(ConfigError) as caught:
            _report(_write(tmp_path, records, settings))
        assert SECRET_VALUE not in str(caught.value)


class TestCompatibility:
    def test_without_deployment_the_section_is_unavailable(self, make_project) -> None:
        report = _report(make_project())
        assert "deployment" in report["environment_best"]["reason"]
        assert "Environment best not evaluated" in render_markdown(report)

    def test_report_requires_the_section(self, make_project) -> None:
        report = _report(make_project())
        del report["environment_best"]
        assert schema_errors("report.schema.json", report)

    def test_previous_reports_still_validate(self) -> None:
        fixtures = Path(__file__).parent / "fixtures" / "reports"
        paths = sorted(fixtures.glob("report-0.4.0-*.json"))
        assert paths
        for path in paths:
            report = json.loads(path.read_text(encoding="utf-8"))
            assert "environment_best" not in report
            assert schema_errors("report.schema.json", report) == [], path.name
