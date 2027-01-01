from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, ClassVar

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

    BOTH: ClassVar[list[dict]] = [{"metric_id": "throughput", "limit": 100}, {"metric_id": "peak_memory", "limit": 2}]

    @pytest.mark.parametrize(("fast", "small", "words"), [
        ({"batch_size": 8}, {}, "batch_size (8 vs 1)"),
        ({"includes_pre_post": False}, {}, "includes_pre_post (False vs True)"), ({}, {}, None)])
    def test_constraints_are_met_together_only_by_measurements_of_one_configuration(
            self, tmp_path: Path, fast: dict, small: dict, words: str | None) -> None:
        records = [_accuracy("a", 0.6), _bench("fast", model="a", throughput=130, extra=fast),
                   _bench("small", model="a", peak_memory=1, extra=small)]
        found = _setting_out(_environment(_write(tmp_path, records, [_setting("a", "a", "fast", "small")],
                                                 constraints=self.BOTH)), "a")
        assert found["eligible"] is (words is None)
        assert [c["status"] for c in found["constraints"]] == ["pass" if words is None else "unmeasured"] * 2
        assert words is None or all(words in c["reason"] and c["value"] is None for c in found["constraints"])

    def test_a_failed_constraint_stays_failed_beside_another_configuration(self, tmp_path: Path) -> None:
        records = [_accuracy("a", 0.6), _bench("fast", model="a", throughput=40, extra={"batch_size": 8}),
                   _bench("small", model="a", peak_memory=1)]
        found = _setting_out(_environment(_write(tmp_path, records, [_setting("a", "a", "fast", "small")],
                                                 constraints=self.BOTH)), "a")
        assert [c["status"] for c in found["constraints"]] == ["fail", "unmeasured"]

    def test_a_quality_value_may_be_measured_at_another_batch_size(self, tmp_path: Path) -> None:
        quality = {**_accuracy("q", 0.7, metric_id="box_map50"), "model": {"id": "a"}}
        quality["conditions"] |= {"device": DEVICE, "batch_size": 32}
        records = [_accuracy("a", 0.6), quality, _bench("a-hw", throughput=130, peak_memory=1)]
        constraints = [*self.BOTH, {"metric_id": "box_map50", "limit": 0.6}]
        found = _setting_out(_environment(_write(tmp_path, records, [_setting("a", "a", "a-hw", "q")],
                                                 constraints=constraints)), "a")
        assert found["eligible"], found

    @pytest.mark.parametrize(("accuracy", "quality", "words"), [
        ({"step": 100}, {"step": 5}, "epoch 5, not epoch 100"), ({"step": 100}, {"step": 100}, None),
        ({"step": 100}, {}, None), ({"training_run": "r1"}, {"training_run": "r2"}, "another training run"),
        ({"training_run": "r1"}, {"training_run": "r1"}, None), ({"training_run": "r1"}, {}, None)])
    def test_a_quality_value_of_other_weights_does_not_count(self, tmp_path: Path, accuracy: dict, quality: dict,
                                                             words: str | None) -> None:
        def of(record: dict, given: dict) -> dict:
            step = {"step": {"value": given["step"], "unit": "epoch"}} if "step" in given else {}
            return {**record, **given, **step}
        map50 = {**_accuracy("q", 0.72, metric_id="box_map50"), "model": {"id": "a"}}
        map50["conditions"]["device"] = DEVICE
        environment = _environment(_write(
            tmp_path, [of(_accuracy("a", 0.6), accuracy), of(map50, quality)], [_setting("a", "a", "q")],
            constraints=[{"metric_id": "box_map50", "limit": 0.6}]))
        [constraint] = _setting_out(environment, "a")["constraints"]
        assert constraint["status"] == ("pass" if words is None else "unmeasured")
        assert words is None or words in constraint["reason"]

    @pytest.mark.parametrize(("own", "linked", "status"), [
        (0.54, 0.72, "unmeasured"), (0.72, 0.54, "unmeasured"), (0.61, 0.62, "pass"), (0.54, 0.55, "fail")])
    def test_a_quality_value_the_accuracy_record_contradicts_does_not_count(self, tmp_path: Path, own: float, linked: float,
                                                                            status: str) -> None:
        accuracy = _accuracy("a", 0.4)
        accuracy["metrics"].append({"metric_id": "box_map50", "raw_value": own})
        map50 = {**_accuracy("q", linked, metric_id="box_map50"), "model": {"id": "a"}}
        map50["conditions"]["device"] = DEVICE
        environment = _environment(_write(tmp_path, [accuracy, map50], [_setting("a", "a", "q")],
                                          constraints=[{"metric_id": "box_map50", "limit": 0.6}]))
        [constraint] = _setting_out(environment, "a")["constraints"]
        assert constraint["status"] == status
        assert status != "unmeasured" or "the accuracy record itself gives" in constraint["reason"]

    def test_the_speed_of_the_accuracy_record_on_another_machine_is_no_contradiction(self, tmp_path: Path) -> None:
        accuracy = _accuracy("a", 0.4)
        accuracy["metrics"].append({"metric_id": "throughput", "raw_value": 900})
        environment = _environment(_write(tmp_path, [accuracy, _bench("a-hw", throughput=40)], [_setting("a", "a", "a-hw")],
                                          constraints=[{"metric_id": "throughput", "limit": 100}]))
        assert _setting_out(environment, "a")["constraints"][0]["status"] == "fail"

    def test_higher_is_better_limit_is_a_minimum(self, tmp_path: Path) -> None:
        records = [_accuracy("a", 0.4), _bench("a-hw", throughput=20.0), _accuracy("b", 0.5),
                   _bench("b-hw", throughput=35.0)]
        settings = [_setting("a", "a", "a-hw"), _setting("b", "b", "b-hw")]
        environment = _environment(_write(tmp_path, records, settings,
                                          constraints=[{"metric_id": "throughput", "limit": 30}]))
        assert _setting_out(environment, "a")["constraints"][0]["status"] == "fail"
        assert _setting_out(environment, "b")["constraints"][0]["status"] == "pass"

    @pytest.mark.parametrize(("raw", "scale", "limit"), [
        (0.403, "fraction", 0.403), (40.3, "percent", 0.403), (57.1, "percent", 0.571), (0.1 + 0.2, "fraction", 0.3)])
    def test_the_unit_of_a_value_equal_to_the_limit_does_not_change_the_verdict(self, tmp_path: Path, raw: float,
                                                                                scale: str, limit: float) -> None:
        record = _accuracy("a", raw)
        record["metrics"][0]["raw_scale"] = scale
        record["conditions"]["device"] = DEVICE
        environment = _environment(_write(tmp_path, [record], [_setting("a", "a", "a")],
                                          constraints=[{"metric_id": "box_map50_95", "limit": limit}]))
        assert _setting_out(environment, "a")["constraints"][0]["status"] == "pass"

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

    @staticmethod
    def _ranking_of(tmp_path: Path, declared: tuple[dict, dict]) -> dict:
        records = [_accuracy("a", 0.40), _bench("a-hw", latency_p95=10, peak_memory=1.0),
                   _accuracy("b", 0.38), _bench("b-hw", latency_p95=10, peak_memory=1.0)]
        for record, conditions in zip((records[0], records[2]), declared):
            record.setdefault("conditions", {}).update(conditions)
        settings = [_setting("a", "a", "a-hw"), _setting("b", "b", "b-hw")]
        return _environment(_write(tmp_path, records, settings))["rankings"]["measured_accuracy"]

    def _box_ranking(self, tmp_path: Path, box_types: tuple[str | None, ...]) -> dict:
        first, second = ({"box_type": box_type} if box_type else {} for box_type in box_types)
        return self._ranking_of(tmp_path, (first, second))

    @pytest.mark.parametrize("box_types", [("axis_aligned", "oriented"), ("oriented", None)])
    def test_accuracy_records_of_different_box_types_are_not_ranked(self, tmp_path: Path,
                                                                    box_types: tuple[str | None, ...]) -> None:
        ranking = self._box_ranking(tmp_path, box_types)
        assert "ranked" not in ranking and "box_type" in ranking["reason"]

    @pytest.mark.parametrize("box_types", [("axis_aligned", None), (None, None)])
    def test_a_record_without_box_type_is_axis_aligned(self, tmp_path: Path, box_types: tuple[str | None, ...]) -> None:
        # as for an inspector.yaml baseline: no box_type means axis_aligned, so it ranks with a declared axis_aligned
        assert [r["setting_id"] for r in self._box_ranking(tmp_path, box_types)["ranked"]] == ["a", "b"]

    @pytest.mark.parametrize("declared", [({"classes": 0}, {}), ({"classes": "0,1"}, {"classes": "0,2"}),
                                          ({}, {"single_cls": True})])
    def test_accuracy_records_of_different_classes_are_not_ranked(self, tmp_path: Path,
                                                                  declared: tuple[dict, dict]) -> None:
        ranking = self._ranking_of(tmp_path, declared)
        assert "ranked" not in ranking and "classes" in ranking["reason"]

    @pytest.mark.parametrize("declared", [({"classes": "2, 0"}, {"classes": "0,2"}), ({"single_cls": False}, {})])
    def test_the_same_classes_written_differently_are_ranked(self, tmp_path: Path,
                                                             declared: tuple[dict, dict]) -> None:
        assert [r["setting_id"] for r in self._ranking_of(tmp_path, declared)["ranked"]] == ["a", "b"]

    def test_no_eligible_setting(self, tmp_path: Path) -> None:
        records = [_accuracy("a", 0.4), _bench("a-hw", latency_p95=99, peak_memory=1.0)]
        ranking = _environment(_write(tmp_path, records, [_setting("a", "a", "a-hw")]))["rankings"]["measured_accuracy"]
        assert "no setting" in ranking["reason"]

    def test_saturation_ranking_needs_estimates_for_every_candidate(self, tmp_path: Path) -> None:
        ranking = _environment(_write(tmp_path, *_standard_records()))["rankings"]["saturation_point"]
        assert "scaling_runs" in ranking["reason"]


class TestSeedSpreadInRanking:
    """A setting may state seed_sd, how much one run of its setup varies between seeds, in its accuracy record's
    raw_value scale. A difference from the best within 2·√(sd² + sd_best²), the spread of two single runs' difference
    (2√2·sd when both are equal), may come from the seed alone, so the order is not established."""

    def _ranking(self, tmp_path: Path, values: dict[str, float], seed_sd: dict[str, float],
                 metric_id: str = "box_map50_95", raw_scale: str | None = None,
                 runs: dict[str, int] | None = None) -> dict:
        records, settings = [], []
        for setting_id, value in values.items():
            record = _accuracy(setting_id, value, metric_id=metric_id)
            if raw_scale:
                record["metrics"][0]["raw_scale"] = raw_scale
            records += [record, _bench(f"{setting_id}-hw", latency_p95=10, peak_memory=1.0)]
            setting = _setting(setting_id, setting_id, f"{setting_id}-hw")
            settings.append(setting | ({"seed_sd": seed_sd[setting_id]} if setting_id in seed_sd else {})
                            | ({"seed_sd_runs": runs[setting_id]} if setting_id in (runs or {}) else {}))
        root = _write(tmp_path, records, settings, accuracy_metric=metric_id)
        return _environment(root)["rankings"]["measured_accuracy"]

    def test_a_difference_within_the_seed_spread_leaves_the_order_open(self, tmp_path: Path) -> None:
        ranking = self._ranking(tmp_path, {"a": 0.461, "b": 0.460}, {"a": 0.0073, "b": 0.0073})
        assert ranking["best"] == ["a"] and ranking["order_established"] is False
        second = ranking["ranked"][1]
        assert second["within_seed_spread"] is True
        assert second["seed_limit"] == pytest.approx(2 * (2 * 0.73 ** 2) ** 0.5, abs=1e-6)

    @pytest.mark.parametrize("values", [{"a": 0.46, "b": 0.45}, {"a": 0.41, "b": 0.40}])
    def test_a_difference_equal_to_the_limit_is_within_it_at_any_level(self, tmp_path: Path,
                                                                       values: dict[str, float]) -> None:
        ranking = self._ranking(tmp_path, values, {"a": 0.003, "b": 0.004})
        assert ranking["ranked"][1]["within_seed_spread"] is True and ranking["order_established"] is False

    @pytest.mark.parametrize("percent", ["a", "b"])
    def test_one_value_in_two_scales_is_a_tie(self, tmp_path: Path, percent: str) -> None:
        records, settings = [], []
        for label in ("a", "b"):
            record = _accuracy(label, 40.3 if label == percent else 0.403)
            record["metrics"][0]["raw_scale"] = "percent" if label == percent else "fraction"
            records += [record, _bench(f"{label}-hw", latency_p95=10, peak_memory=1.0)]
            settings.append(_setting(label, label, f"{label}-hw") | {"seed_sd": 0})
        ranking = _environment(_write(tmp_path, records, settings))["rankings"]["measured_accuracy"]
        assert ranking["best"] == ["a", "b"]

    @pytest.mark.parametrize("factor", [1, 1e3, 1e12])
    def test_the_unit_does_not_change_the_order(self, tmp_path: Path, factor: float) -> None:
        ranking = self._ranking(tmp_path, {"a": 1e-11 * factor, "b": 4e-11 * factor}, {"a": 0, "b": 0}, "rmse")
        assert ranking["best"] == ["a"] and ranking["order_established"] is True
        second = ranking["ranked"][1]
        assert second["difference"] == pytest.approx(3e-11 * factor, rel=1e-9) and second["within_seed_spread"] is False
        assert "`b` " in (text := render_markdown(_report(tmp_path))) and "(+0.0000)" not in text

    def test_a_difference_beyond_the_seed_spread_establishes_the_order(self, tmp_path: Path) -> None:
        ranking = self._ranking(tmp_path, {"a": 0.46, "b": 0.40}, {"a": 0.0073, "b": 0.0073})
        assert ranking["order_established"] is True and ranking["ranked"][1]["within_seed_spread"] is False

    @pytest.mark.parametrize(("second", "within"), [(0.451, True), (0.449, False)])
    def test_unequal_spreads_add_in_quadrature(self, tmp_path: Path, second: float, within: bool) -> None:
        # 2·√(0.3² + 0.4²) = 1.0pp: 0.9pp is within it and 1.1pp is not
        ranking = self._ranking(tmp_path, {"a": 0.46, "b": second}, {"a": 0.003, "b": 0.004})
        assert ranking["ranked"][1]["seed_limit"] == pytest.approx(1.0)
        assert ranking["ranked"][1]["within_seed_spread"] is within
        assert ranking["order_established"] is not within

    @pytest.mark.parametrize(("runs", "limit", "unstated"), [
        ({}, 2.0648, 2), ({"a": 3}, 4.4419, 1), ({"b": 3}, 4.4419, 1), ({"a": 10, "b": 3}, 4.4419, 0),
        ({"a": 10, "b": 10}, 2.3354, 0)])
    def test_the_smaller_number_of_runs_sets_the_limit(self, tmp_path: Path, runs: dict[str, int], limit: float,
                                                       unstated: int) -> None:
        ranking = self._ranking(tmp_path, {"a": 0.46, "b": 0.43}, {"a": 0.0073, "b": 0.0073}, runs=runs)
        assert ranking["ranked"][1]["seed_limit"] == pytest.approx(limit, abs=1e-4)
        assert ranking["order_established"] is (limit < 3)
        assert ranking["unstated_seed_sd_runs"] == unstated

    def test_seed_sd_runs_without_seed_sd_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="seed_sd_runs requires seed_sd"):
            self._ranking(tmp_path, {"a": 0.46}, {}, runs={"a": 3})

    def test_without_every_seed_sd_the_order_is_not_checked(self, tmp_path: Path) -> None:
        ranking = self._ranking(tmp_path, {"a": 0.46, "b": 0.40}, {"a": 0.0073})
        assert ranking["order_established"] is None
        assert ranking["ranked"][1]["within_seed_spread"] is None and ranking["ranked"][1]["seed_limit"] is None

    def test_one_known_tie_settles_the_order_even_when_another_seed_sd_is_missing(self, tmp_path: Path) -> None:
        ranking = self._ranking(tmp_path, {"a": 0.461, "b": 0.460, "c": 0.30}, {"a": 0.0073, "b": 0.0073})
        assert ranking["order_established"] is False

    def test_a_single_setting_has_an_established_order(self, tmp_path: Path) -> None:
        assert self._ranking(tmp_path, {"a": 0.46}, {})["order_established"] is True

    def test_seed_sd_takes_the_accuracy_records_scale(self, tmp_path: Path) -> None:
        ranking = self._ranking(tmp_path, {"a": 46.1, "b": 46.0}, {"a": 0.73, "b": 0.73}, raw_scale="percent")
        assert ranking["ranked"][1]["seed_limit"] == pytest.approx(2.0648, abs=1e-4)

    def test_a_lower_is_better_metric_uses_its_own_unit(self, tmp_path: Path) -> None:
        ranking = self._ranking(tmp_path, {"a": 3.5, "b": 3.1}, {"a": 0.2, "b": 0.2}, metric_id="rmse")
        assert [r["setting_id"] for r in ranking["ranked"]] == ["b", "a"]
        assert ranking["ranked"][1]["seed_limit"] == pytest.approx(0.565685, abs=1e-6)
        assert ranking["order_established"] is False

    @pytest.mark.parametrize("seed_sd", [0.75, 1e307])
    def test_a_seed_sd_no_metric_can_have_is_refused(self, tmp_path: Path, seed_sd: float) -> None:
        with pytest.raises(ConfigError, match="settings/0/seed_sd") as error:
            self._ranking(tmp_path, {"a": 0.46}, {"a": seed_sd})
        assert str(seed_sd) not in str(error.value)

    def test_the_report_says_when_the_order_is_open_or_unchecked(self, tmp_path: Path) -> None:
        def section(root: Path) -> str:
            return render_markdown(_report(root)).split("Measured accuracy ranking", 1)[1].split("Saturation", 1)[0]

        self._ranking(tmp_path / "open", {"a": 0.461, "b": 0.460}, {"a": 0.0073, "b": 0.0073})
        opened = section(tmp_path / "open")
        assert "(−0.1pp, within the seed spread of the best (±2.06pp))" in opened
        assert "The order is not established" in opened
        self._ranking(tmp_path / "unchecked", {"a": 0.46, "b": 0.40}, {"a": 0.0073})
        assert "1 setting(s) state no seed_sd" in section(tmp_path / "unchecked")
        self._ranking(tmp_path / "settled", {"a": 0.46, "b": 0.40}, {"a": 0.0073, "b": 0.0073}, runs={"a": 5, "b": 5})
        settled = section(tmp_path / "settled")
        assert "seed" not in settled and "not established" not in settled
        self._ranking(tmp_path / "assumed", {"a": 0.46, "b": 0.40}, {"a": 0.0073, "b": 0.0073}, runs={"a": 5})
        assumed = section(tmp_path / "assumed")
        assert "The seed spread takes seed_sd as exact for 1 setting(s) that state no seed_sd_runs" in assumed
        self._ranking(tmp_path / "alone", {"a": 0.46}, {"a": 0.0073})
        assert "seed" not in section(tmp_path / "alone")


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
    GROWING_GAINS: ClassVar[dict[int, float]] = {40: 0.2909, 80: 0.3833, 120: 0.4092, 160: 0.4451, 200: 0.448}

    def _project(self, tmp_path: Path, shift: float = 0.1, means: dict[int, float] | None = None,
                 classes: int = 1, label: str | None = None) -> Path:
        project = ScalingProject(tmp_path / "project")
        project.names = {i: f"class {i}" for i in range(classes)}
        split_hash = project.label(label) if label else HASH
        files = {}
        for name, offset, delta in (("a", 0, 0.0), ("b", 1, -shift)):
            project.entries = []
            for size in SIZES:
                if means is None:
                    project.add_run(size, offset=offset, value=power_law(size) + delta, tag=f"_{name}",
                                    split_hash=split_hash)
                    continue
                for seed, step in enumerate((-0.0003, 0.0003)):
                    project.add_run(size, seed, offset=offset, value=means[size] + delta + step, tag=f"_{name}")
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

    def test_a_log_of_another_box_type_than_args_yaml_names_is_not_ranked(self, tmp_path: Path) -> None:
        root = self._project(tmp_path)
        for path in root.glob("runs/*_b/results.csv"):
            rows = path.read_text().splitlines()
            path.write_text("\n".join(row + (",val/angle_loss" if i == 0 else ",0.2") for i, row in enumerate(rows)) + "\n")
        ranking = _environment(root)["rankings"]["saturation_point"]
        assert "ranked" not in ranking and "box type" in ranking["reason"]

    @pytest.mark.parametrize("conflicting_first", [False, True])
    def test_one_run_of_unknown_box_type_stops_the_ranking_in_any_order(self, tmp_path: Path,
                                                                         conflicting_first: bool) -> None:
        root = self._project(tmp_path)
        path = root / "experiments" / "b.yaml"
        config = yaml.safe_load(path.read_text())
        log = root / config["runs"][-1]["results"]
        rows = log.read_text().splitlines()
        log.write_text("\n".join(row + (",val/angle_loss" if i == 0 else ",0.2") for i, row in enumerate(rows)) + "\n")
        if conflicting_first:
            path.write_text(yaml.safe_dump({**config, "runs": config["runs"][::-1]}))
        ranking = _environment(root)["rankings"]["saturation_point"]
        assert "ranked" not in ranking and "box type" in ranking["reason"]

    def test_estimates_whose_runs_all_have_an_unknown_box_type_are_not_ranked(self, tmp_path: Path) -> None:
        root = self._project(tmp_path)
        for log in root.glob("runs/*/results.csv"):
            rows = log.read_text().splitlines()
            log.write_text("\n".join(row + (",val/angle_loss" if i == 0 else ",0.2") for i, row in enumerate(rows)) + "\n")
        ranking = _environment(root)["rankings"]["saturation_point"]
        assert "ranked" not in ranking and "box type" in ranking["reason"]

    def test_runs_of_another_box_type_than_the_accuracy_record_are_not_ranked(self, tmp_path: Path) -> None:
        root = self._project(tmp_path)
        path = root / "evaluations.json"
        content = json.loads(path.read_text())
        for record in content["evaluations"]:
            if record["evaluation_id"] in ("a", "b"):
                record.setdefault("conditions", {})["box_type"] = "oriented"
        path.write_text(json.dumps(content))
        rankings = _environment(root)["rankings"]
        assert "ranked" in rankings["measured_accuracy"]
        assert "ranked" not in rankings["saturation_point"] and "box type" in rankings["saturation_point"]["reason"]

    def test_estimate_outside_the_supported_range_is_not_ranked(self, tmp_path: Path) -> None:
        root = self._project(tmp_path)
        path = root / "experiments" / "b.yaml"
        path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), "epsilon": 0.001}))
        environment = _environment(root)
        saturation = _setting_out(environment, "b")["saturation"]
        assert saturation["status"] == "UNKNOWN" and saturation["value"] is None
        assert "D*" in saturation["reason"]
        assert "UNKNOWN" in environment["rankings"]["saturation_point"]["reason"]

    def test_runs_at_another_input_size_than_the_accuracy_record_are_not_ranked(self, tmp_path: Path) -> None:
        root = self._project(tmp_path)
        for args in root.glob("runs/*_b/args.yaml"):
            args.write_text(yaml.safe_dump({**yaml.safe_load(args.read_text()), "imgsz": 1280}))
        rankings = _environment(root)["rankings"]
        assert "ranked" in rankings["measured_accuracy"]
        assert "ranked" not in rankings["saturation_point"] and "input size" in rankings["saturation_point"]["reason"]

    @pytest.mark.parametrize("imgsz", [[320, 320], [256, 320], 310])
    def test_an_input_size_that_training_turned_into_the_records_is_ranked(self, tmp_path: Path, imgsz: object) -> None:
        """args.yaml keeps the size as it was asked for: training takes the largest of a list and raises it to a
        multiple of 32."""
        root = self._project(tmp_path)
        for args in root.glob("runs/*_b/args.yaml"):
            args.write_text(yaml.safe_dump({**yaml.safe_load(args.read_text()), "imgsz": imgsz}))
        assert _environment(root)["rankings"]["saturation_point"]["best"] == ["a"]

    def test_accuracy_records_on_another_split_do_not_stop_the_ranking(self, tmp_path: Path) -> None:
        """The estimates share one split with each other, which is what their ranking compares."""
        root = self._project(tmp_path)
        path = root / EVALUATIONS_FILE
        content = json.loads(path.read_text())
        for record in content["evaluations"]:
            record["dataset"]["split_hash"] = OTHER_HASH
        path.write_text(json.dumps(content))
        assert _environment(root)["rankings"]["saturation_point"]["best"] == ["a"]

    def test_a_setup_whose_gains_do_not_shrink_is_not_ranked(self, tmp_path: Path) -> None:
        """The curve gives A(D*) only if the gain per doubling shrinks, which these repeated scales contradict."""
        environment = _environment(self._project(tmp_path, means=self.GROWING_GAINS))
        saturation = _setting_out(environment, "a")["saturation"]
        assert saturation["status"] == "UNKNOWN" and saturation["value"] is None
        assert "do not shrink" in saturation["reason"]
        assert "UNKNOWN" in environment["rankings"]["saturation_point"]["reason"]

    def test_estimates_on_another_metric_than_the_deployment_metric_are_not_ranked(self, tmp_path: Path) -> None:
        root = self._project(tmp_path)
        path = root / EVALUATIONS_FILE
        content = json.loads(path.read_text())
        content["deployment"]["accuracy_metric"] = "box_map50"
        for record in content["evaluations"]:
            if record["evaluation_id"] in ("a", "b"):
                record["metrics"][0]["metric_id"] = "box_map50"
        path.write_text(json.dumps(content))
        rankings = _environment(root)["rankings"]
        assert "ranked" in rankings["measured_accuracy"]
        reason = rankings["saturation_point"]["reason"]
        assert "box_map50_95" in reason and "accuracy_metric box_map50" in reason

    def test_the_ranking_names_its_metric(self, tmp_path: Path) -> None:
        report = _report(self._project(tmp_path))
        assert report["environment_best"]["rankings"]["saturation_point"]["metric_id"] == "box_map50_95"
        assert "Saturation-point ranking (`box_map50_95`, A(D*)" in render_markdown(report)

    @pytest.mark.parametrize("settings", ["b", "ab"])
    @pytest.mark.parametrize(("args", "conditions"), [({"classes": [0]}, {"classes": 0}),
                                                      ({"classes": [2, 0]}, {"classes": "0, 2"}),
                                                      ({"single_cls": True}, {"single_cls": True})])
    def test_runs_evaluated_on_other_classes_than_the_accuracy_record_are_not_ranked(
            self, tmp_path: Path, settings: str, args: dict, conditions: dict) -> None:
        root = self._project(tmp_path, classes=3)
        for name in settings:
            for path in root.glob(f"runs/*_{name}/args.yaml"):
                path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), **args}))
        ranking = _environment(root)["rankings"]["saturation_point"]
        assert "ranked" not in ranking and "classes" in ranking["reason"]
        path = root / EVALUATIONS_FILE
        content = json.loads(path.read_text())
        for record in content["evaluations"]:
            if record["evaluation_id"] in settings:
                record["conditions"].update(conditions)
        path.write_text(json.dumps(content))
        ranking = _environment(root)["rankings"]["saturation_point"]
        assert ("ranked" in ranking) == (settings == "ab"), ranking

    def test_runs_on_datasets_with_other_numbers_of_classes_are_not_ranked(self, tmp_path: Path) -> None:
        root = self._project(tmp_path)
        for path in root.glob("scaling/data_*_1.yaml"):
            path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), "names": ["obj", "part"]}))
        ranking = _environment(root)["rankings"]["saturation_point"]
        assert "ranked" not in ranking and "classes" in ranking["reason"]

    def test_one_evaluator_version_written_in_two_ways_is_ranked(self, tmp_path: Path) -> None:
        root = self._project(tmp_path)
        path = root / "experiments" / "b.yaml"
        content = yaml.safe_load(path.read_text())
        for run in content["runs"]:
            run["evaluator"] = {**run["evaluator"], "version": run["evaluator"]["version"] + ".0"}
        path.write_text(yaml.safe_dump(content))
        records = json.loads((root / EVALUATIONS_FILE).read_text())
        for record in records["evaluations"]:
            if record["evaluation_id"] == "b":
                record["evaluator"]["version"] += ".0"
        (root / EVALUATIONS_FILE).write_text(json.dumps(records))
        rankings = _environment(root)["rankings"]
        assert "ranked" in rankings["saturation_point"] and "ranked" in rankings["measured_accuracy"], rankings

    @pytest.mark.parametrize(("args", "conditions"), [({"classes": [0, 1]}, {}), ({}, {"classes": "0, 1"}),
                                                      ({"classes": [1, 0]}, {"classes": "0,1"})])
    def test_a_filter_that_keeps_every_class_is_none(self, tmp_path: Path, args: dict, conditions: dict) -> None:
        root = self._project(tmp_path, classes=2, label="0 .5 .5 .2 .2\n1 .3 .3 .2 .2\n")
        for path in root.glob("runs/*_b/args.yaml"):
            path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), **args}))
        path = root / EVALUATIONS_FILE
        content = json.loads(path.read_text())
        for record in content["evaluations"]:
            if record["evaluation_id"] in "ab":
                record["conditions"].update(conditions)
        path.write_text(json.dumps(content))
        ranking = _environment(root)["rankings"]["saturation_point"]
        assert "ranked" in ranking, ranking

    @pytest.mark.parametrize(("classes", "ranked"), [("0", False), ("0,1", True)])
    def test_a_filter_on_merged_classes_is_read_by_their_own_ids(self, tmp_path: Path, classes: str, ranked: bool) -> None:
        root = self._project(tmp_path, label="0 .5 .5 .2 .2\n1 .3 .3 .2 .2\n")
        for path in root.glob("runs/*/args.yaml"):
            path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), "single_cls": True}))
        path = root / EVALUATIONS_FILE
        content = json.loads(path.read_text())
        for record in content["evaluations"]:
            if record["evaluation_id"] in "ab":
                record["conditions"].update({"single_cls": True, "classes": classes})
        path.write_text(json.dumps(content))
        ranking = _environment(root)["rankings"]["saturation_point"]
        assert ("ranked" in ranking) is ranked, ranking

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

    @pytest.mark.parametrize("names", [("a", "b"), ("b", "a")])
    def test_the_names_of_tied_settings_do_not_change_whether_the_order_is_established(self, names: tuple[str, str]) -> None:
        wide, narrow = names
        ranking = rank_saturation([
            {"setting_id": wide, "value": 0.6, "interval": {"level": 0.9, "lower": 0.55, "upper": 0.65}},
            {"setting_id": narrow, "value": 0.6, "interval": {"level": 0.9, "lower": 0.59, "upper": 0.61}},
            {"setting_id": "c", "value": 0.5, "interval": {"level": 0.9, "lower": 0.45, "upper": 0.57}}])
        assert ranking["best"] == ["a", "b"]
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
        (lambda d: d.update(accuracy_metric="throughput"), "accuracy_metric is not a quality metric"),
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


def _latency_verdict(root: Path, accuracy: dict, measured: dict) -> dict:
    records = [_accuracy("a", 0.47), _bench("a-hw", latency_p95=20, extra=measured)]
    records[0]["conditions"].update(accuracy)
    environment = _environment(_write(root, records, [_setting("a", "a", "a-hw")],
                                      constraints=[{"metric_id": "latency_p95", "limit": 50}]))
    return _setting_out(environment, "a")["constraints"][0]


class TestOneReadingOfConditions:
    @pytest.mark.parametrize(("accuracy", "measured"), [
        ({"classes": "0,2"}, {"classes": "2, 0"}), ({"classes": 0}, {"classes": "0"}), ({"classes": 0}, {"classes": 0.0}),
        ({"classes": "0,2"}, {"classes": "[0, 2, 2]"}), ({}, {"single_cls": False}), ({"single_cls": "false"}, {}),
        ({"single_cls": True}, {"single_cls": "True"}), ({}, {"box_type": "axis_aligned"})])
    def test_a_measurement_of_the_same_setup_counts_however_it_is_written(self, tmp_path: Path, accuracy: dict,
                                                                          measured: dict) -> None:
        assert _latency_verdict(tmp_path, accuracy, measured)["status"] == "pass"

    @pytest.mark.parametrize(("accuracy", "measured"), [
        ({"classes": "0,2"}, {"classes": "0,1"}), ({"classes": "1 2"}, {"classes": "12"}), ({}, {"single_cls": True}),
        ({}, {"classes": "0"}), ({"classes": "car"}, {"classes": "Car"}), ({}, {"box_type": "oriented"})])
    def test_another_or_unclear_condition_does_not(self, tmp_path: Path, accuracy: dict, measured: dict) -> None:
        verdict = _latency_verdict(tmp_path, accuracy, measured)
        assert verdict["status"] == "unmeasured" and verdict["reason"]

    @pytest.mark.parametrize(("first", "second", "ranked"), [
        ({"classes": 0}, {"classes": 0.0}, True), ({"classes": "1 2"}, {"classes": "12"}, False),
        ({"single_cls": "false"}, {}, True), ({"classes": "car,person"}, {"classes": "Car,Person"}, False)])
    def test_the_accuracy_ranking_reads_them_the_same_way(self, tmp_path: Path, first: dict, second: dict,
                                                          ranked: bool) -> None:
        records = [_accuracy("a", 0.56), _accuracy("b", 0.52)]
        for record, conditions in zip(records, (first, second)):
            record["conditions"].update(conditions)
        environment = _environment(_write(tmp_path, records, [_setting("a", "a"), _setting("b", "b")], constraints=[]))
        assert ("ranked" in environment["rankings"]["measured_accuracy"]) is ranked


class TestQualityConstraints:
    """A quality value vouches for the setup only when it comes from the evaluation the accuracy record describes."""

    @staticmethod
    def _verdict(root: Path, change: dict, conditions: dict | None = None) -> dict:
        accuracy, measured = _accuracy("a", 0.47), _bench("a-hw", box_map50=0.61, extra=conditions)
        measured |= {"evaluator": dict(ACCURACY_EVALUATOR), **change}
        environment = _environment(_write(root, [accuracy, measured], [_setting("a", "a", "a-hw")],
                                          constraints=[{"metric_id": "box_map50", "limit": 0.6}]))
        return _setting_out(environment, "a")["constraints"][0]

    def test_the_same_evaluation_passes(self, tmp_path: Path) -> None:
        assert self._verdict(tmp_path, {})["status"] == "pass"
        evaluator = {**ACCURACY_EVALUATOR, "version": ACCURACY_EVALUATOR["version"] + ".0"}
        assert self._verdict(tmp_path, {"evaluator": evaluator})["status"] == "pass"

    @pytest.mark.parametrize(("change", "conditions", "fragment"), [
        ({"dataset": {"id": "parts", "split_hash": OTHER_HASH}}, None, "split"),
        ({"dataset": {"id": "parts", "split_hash": None}}, None, "split"),
        ({"split": "train"}, None, "split"),
        ({"dataset": {"id": "parts", "split_hash": HASH, "subset": "night"}}, None, "subset"),
        ({"evaluator": BENCH_EVALUATOR}, None, "evaluator"),
        ({"evaluator": {"package": "ultralytics", "version": "8.4.225"}}, None, "evaluator"),
        ({"evaluator": {"package": "ultralytics", "version": None}}, None, "evaluator"),
        ({}, {"classes": "0"}, "classes"), ({}, {"box_type": "oriented"}, "box_type")])
    def test_another_evaluation_is_unmeasured(self, tmp_path: Path, change: dict, conditions: dict | None,
                                              fragment: str) -> None:
        verdict = self._verdict(tmp_path, change, conditions)
        assert verdict["status"] == "unmeasured" and fragment in verdict["reason"]

    @pytest.mark.parametrize(("conditions", "words"), [
        ({"classes": "0"}, ("does not have the same classes as the accuracy record (a record without classes is taken "
                            "as every class)")),
        ({"single_cls": True}, "(a record without single_cls is taken as classes not merged)"),
        ({"box_type": "oriented"}, "(a record without box_type is taken as axis_aligned)")])
    def test_what_a_missing_condition_is_taken_as_is_said(self, tmp_path: Path, conditions: dict, words: str) -> None:
        assert words in self._verdict(tmp_path, {}, conditions)["reason"]

    def test_a_difference_both_records_state_is_only_named(self, tmp_path: Path) -> None:
        verdict = self._verdict(tmp_path, {}, {"input_size": 416})
        assert verdict["reason"].endswith("does not have the same input_size as the accuracy record")

    def test_the_accuracy_record_itself_vouches_for_its_other_metrics(self, tmp_path: Path) -> None:
        record = _accuracy("a", 0.47, split_hash=None, evaluator={"package": "own", "version": None})
        record["conditions"]["device"] = DEVICE
        record["metrics"].append({"metric_id": "box_map50", "raw_value": 0.61})
        environment = _environment(_write(tmp_path, [record], [_setting("a", "a", "a")],
                                          constraints=[{"metric_id": "box_map50", "limit": 0.6}]))
        assert _setting_out(environment, "a")["constraints"][0]["status"] == "pass"

    def test_a_class_filter_only_the_accuracy_record_states_is_another_evaluation(self, tmp_path: Path) -> None:
        accuracy, measured = _accuracy("a", 0.47), _bench("a-hw", box_map50=0.61)
        accuracy["conditions"]["classes"] = "0,2"
        measured["evaluator"] = dict(ACCURACY_EVALUATOR)
        environment = _environment(_write(tmp_path, [accuracy, measured], [_setting("a", "a", "a-hw")],
                                          constraints=[{"metric_id": "box_map50", "limit": 0.6}]))
        assert _setting_out(environment, "a")["constraints"][0]["status"] == "unmeasured"

    def test_speed_may_come_from_another_benchmark(self, tmp_path: Path) -> None:
        accuracy, measured = _accuracy("a", 0.47), _bench("a-hw", latency_p95=20)
        measured["dataset"] = {"id": "other", "split_hash": OTHER_HASH}
        environment = _environment(_write(tmp_path, [accuracy, measured], [_setting("a", "a", "a-hw")],
                                          constraints=[{"metric_id": "latency_p95", "limit": 50}]))
        assert _setting_out(environment, "a")["constraints"][0]["status"] == "pass"


class TestConstraintLimits:
    @pytest.mark.parametrize("limit", [1e308, 60, 1.0001, -0.1])
    def test_a_ratio_limit_outside_0_to_1_is_refused(self, tmp_path: Path, limit: float) -> None:
        root = _write(tmp_path, [_accuracy("a", 0.55)], [_setting("a", "a")],
                      constraints=[{"metric_id": "box_map50_95", "limit": limit}])
        with pytest.raises(ConfigError, match="constraints/0/limit"):
            _report(root)

    @pytest.mark.parametrize("limits", [(40, 50), (50, 40)])
    def test_two_limits_on_one_metric_get_a_column_each(self, tmp_path: Path, limits: tuple[int, int]) -> None:
        records = [_accuracy("a", 0.6), _bench("a-hw", latency_p95=45)]
        text = render_markdown(_report(_write(tmp_path, records, [_setting("a", "a", "a-hw")], constraints=[
            {"metric_id": "latency_p95", "limit": limit} for limit in limits])))
        header, rule, row = [line for line in text.split("## Environment Best")[-1].splitlines() if line.startswith("|")][:3]
        assert header.count("|") == rule.count("|") == row.count("|") == 6
        for limit in limits:
            column = header.split("|").index(f" latency_p95 ≤ {limit} ms ")
            assert row.split("|")[column].strip() == f"45 ms {'pass' if limit == 50 else 'fail'}"
