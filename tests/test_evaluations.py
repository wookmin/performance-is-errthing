from __future__ import annotations

import copy
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from common import MAX_YAML_BYTES, MAX_YAML_DEPTH, ConfigError, schema_errors
from conftest import SECRET_VALUE, FakeRunner
from evaluations import EVALUATIONS_FILE, analyze_evaluations
from generate_report import render_markdown
from run_inspection import inspect_project

NOW = datetime(2026, 12, 1, 7, 0, tzinfo=timezone.utc)
EXAMPLES = Path(__file__).resolve().parent.parent / "skills" / "performance-is-errthing" / "examples"
HASH_A = "sha256:" + "a" * 64
HASH_B = "sha256:" + "b" * 64
EVALUATOR = {"package": "torchmetrics", "version": "1.4.2"}


def _record(**overrides: Any) -> dict[str, Any]:
    record = {
        "evaluation_id": "eval-1",
        "model": {"id": "resnet50", "version": "v3", "checkpoint": None},
        "task": "classification",
        "evaluated_at": "2026-11-30T10:00:00Z",
        "split": "val",
        "dataset": {"id": "flowers", "split_hash": HASH_A, "subset": None},
        "training_run": None,
        "step": None,
        "evaluator": dict(EVALUATOR),
        "conditions": {"input_size": 224},
        "metrics": [{"metric_id": "top1_accuracy", "raw_value": 0.913}],
        "source": {"kind": "USER_DECLARED"},
    }
    return {**record, **overrides}


def _baseline(**overrides: Any) -> dict[str, Any]:
    baseline = {
        "baseline_id": "paper",
        "metric_id": "top1_accuracy",
        "raw_value": 0.897,
        "evaluator": dict(EVALUATOR),
        "dataset": {"id": "flowers", "split_hash": HASH_A},
        "conditions": {"input_size": 224},
        "source": {"kind": "USER_DECLARED", "reference": "reference run"},
    }
    return {**baseline, **overrides}


def _write(root: Path, evaluations: list[dict], baselines: list[dict] | None = None, **extra: Any) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    content = {"version": 1, "evaluations": evaluations, **({"baselines": baselines} if baselines else {}), **extra}
    (root / EVALUATIONS_FILE).write_text(json.dumps(content), encoding="utf-8")
    return root


def _metric(section: dict, record: int = 0, index: int = 0) -> dict:
    return section["records"][record]["metrics"][index]


def _inspect(root: Path) -> dict:
    return inspect_project(root, runner=FakeRunner({}), reader=lambda _: None, now=lambda: NOW,
                           sleep=lambda _: None, system="Linux")


@pytest.mark.parametrize("version", ["0.6", 0.6])
def test_a_version_of_two_numbers_is_refused_with_the_way_to_write_it(tmp_path: Path, version: Any) -> None:
    baseline = _baseline(evaluator={"package": "detectron2", "version": version})
    with pytest.raises(ConfigError, match="baselines/0/evaluator/version: .*0.6 as 0.6.0"):
        analyze_evaluations(_write(tmp_path, [_record()], [baseline]))


class TestReading:
    def test_missing_file_is_unavailable_with_required_inputs(self, tmp_path: Path) -> None:
        section = analyze_evaluations(tmp_path)
        assert EVALUATIONS_FILE in section["reason"]
        assert section["required_inputs"]

    def test_record_is_read_with_value_and_source(self, tmp_path: Path) -> None:
        section = analyze_evaluations(_write(tmp_path, [_record()]))
        record = section["records"][0]
        assert section["source"] == EVALUATIONS_FILE
        assert record["evaluation_id"] == "eval-1"
        assert record["source"] == {"kind": "USER_DECLARED"}
        metric = _metric(section)
        assert metric["value"] == pytest.approx(0.913)
        assert metric["status"] == "MEASURED"
        assert metric["support_level"] == "read"
        assert metric["definition"]["direction"] == "higher_is_better"
        assert metric["definition"]["origin"] == "standard"

    def test_optional_fields_default_to_empty(self, tmp_path: Path) -> None:
        record = _record()
        for name in ("evaluated_at", "training_run", "step", "conditions"):
            del record[name]
        out = analyze_evaluations(_write(tmp_path, [record]))["records"][0]
        assert out["evaluated_at"] is None and out["training_run"] is None and out["step"] is None
        assert out["conditions"] == {}

    def test_file_source_inside_the_project_is_accepted(self, tmp_path: Path) -> None:
        (tmp_path / "outputs").mkdir()
        (tmp_path / "outputs" / "metrics.json").write_text("{}")
        source = {"kind": "FILE", "path": "outputs/metrics.json", "row": 1, "method": "top1 from summary"}
        section = analyze_evaluations(_write(tmp_path, [_record(source=source)]))
        assert section["records"][0]["source"] == source

    def test_custom_metric_needs_and_uses_a_full_definition(self, tmp_path: Path) -> None:
        definition = {"metric_id": "custom.ndcg10", "kind": "quality", "unit": "ratio",
                      "direction": "higher_is_better", "aggregation": "mean", "required_conditions": ["k"]}
        record = _record(metrics=[{"metric_id": "custom.ndcg10", "raw_value": 0.5}], conditions={"k": 10})
        section = analyze_evaluations(_write(tmp_path, [record], metric_definitions=[definition]))
        assert _metric(section)["definition"]["origin"] == "custom"
        assert _metric(section)["definition"]["required_conditions"] == ["k"]


class TestUnits:
    def test_percent_scale_is_converted_and_raw_value_kept(self, tmp_path: Path) -> None:
        record = _record(metrics=[{"metric_id": "top1_accuracy", "raw_value": 91.3, "raw_scale": "percent"}])
        metric = _metric(analyze_evaluations(_write(tmp_path, [record])))
        assert metric["value"] == pytest.approx(0.913)
        assert metric["raw_value"] == 91.3
        assert metric["raw_scale"] == "percent"

    def test_ratio_outside_unit_range_without_scale_is_refused(self, tmp_path: Path) -> None:
        record = _record(metrics=[{"metric_id": "top1_accuracy", "raw_value": 91.3}])
        metric = _metric(analyze_evaluations(_write(tmp_path, [record])))
        assert metric["status"] == "UNKNOWN"
        assert metric["value"] is None
        assert metric["raw_value"] == 91.3
        assert "raw_scale" in metric["reason"]
        assert metric["support_level"] == "none"

    def test_percent_value_above_one_hundred_is_refused(self, tmp_path: Path) -> None:
        record = _record(metrics=[{"metric_id": "top1_accuracy", "raw_value": 130, "raw_scale": "percent"}])
        assert _metric(analyze_evaluations(_write(tmp_path, [record])))["status"] == "UNKNOWN"

    def test_scale_on_a_non_ratio_metric_is_refused(self, tmp_path: Path) -> None:
        record = _record(task="regression", metrics=[{"metric_id": "rmse", "raw_value": 3.0, "raw_scale": "percent"}])
        metric = _metric(analyze_evaluations(_write(tmp_path, [record])))
        assert metric["status"] == "UNKNOWN"
        assert "ratio" in metric["reason"]

    def test_negative_error_metric_is_refused(self, tmp_path: Path) -> None:
        record = _record(task="regression", metrics=[{"metric_id": "rmse", "raw_value": -1.0}])
        assert _metric(analyze_evaluations(_write(tmp_path, [record])))["status"] == "UNKNOWN"


class TestComparison:
    def test_same_conditions_give_gap_in_percentage_points(self, tmp_path: Path) -> None:
        metric = _metric(analyze_evaluations(_write(tmp_path, [_record()], [_baseline()])))
        comparison = metric["comparisons"][0]
        assert comparison["comparability"] == "SAME_CONDITIONS"
        assert comparison["gap"] == pytest.approx(1.6)
        assert comparison["gap_unit"] == "pp"
        assert comparison["change"] == "improved"
        assert metric["support_level"] == "compare"

    def test_lower_is_better_gap_keeps_sign_and_marks_improvement(self, tmp_path: Path) -> None:
        record = _record(task="regression", conditions={}, metrics=[{"metric_id": "rmse", "raw_value": 3.2}])
        baseline = _baseline(metric_id="rmse", raw_value=3.5, conditions={})
        comparison = _metric(analyze_evaluations(_write(tmp_path, [record], [baseline])))["comparisons"][0]
        assert comparison["gap"] == pytest.approx(-0.3)
        assert comparison["gap_unit"] == "unitless"
        assert comparison["change"] == "improved"

    def test_higher_error_is_worse(self, tmp_path: Path) -> None:
        record = _record(task="regression", conditions={}, metrics=[{"metric_id": "rmse", "raw_value": 4.0}])
        baseline = _baseline(metric_id="rmse", raw_value=3.5, conditions={})
        comparison = _metric(analyze_evaluations(_write(tmp_path, [record], [baseline])))["comparisons"][0]
        assert comparison["gap"] == pytest.approx(0.5)
        assert comparison["change"] == "worsened"

    def test_equal_values_are_unchanged(self, tmp_path: Path) -> None:
        baseline = _baseline(raw_value=0.913)
        comparison = _metric(analyze_evaluations(_write(tmp_path, [_record()], [baseline])))["comparisons"][0]
        assert comparison["change"] == "unchanged"

    def test_one_evaluator_version_written_in_two_ways_is_compared(self, tmp_path: Path) -> None:
        baseline = _baseline(evaluator={"package": "torchmetrics", "version": "1.4.2.0"})
        comparison = _metric(analyze_evaluations(_write(tmp_path, [_record()], [baseline])))["comparisons"][0]
        assert comparison["comparability"] == "SAME_CONDITIONS"

    @pytest.mark.parametrize("baseline_overrides, expected, fragment", [
        ({"evaluator": {"package": "sklearn", "version": "1.4.2"}}, "NOT_COMPARABLE", "evaluator package"),
        ({"evaluator": {"package": "torchmetrics", "version": "1.5.0"}}, "PARTIAL", "evaluator version"),
        ({"evaluator": {"package": "torchmetrics", "version": None}}, "PARTIAL", "evaluator version"),
        ({"dataset": {"id": "flowers", "split_hash": HASH_B}}, "NOT_COMPARABLE", "split_hash"),
        ({"dataset": {"id": "flowers", "split_hash": None}}, "PARTIAL", "split_hash"),
        ({"conditions": {"input_size": 384}}, "NOT_COMPARABLE", "input_size"),
        ({"conditions": {}}, "PARTIAL", "input_size"),
    ])
    def test_condition_mismatch_or_unknown_withholds_the_gap(
        self, tmp_path: Path, baseline_overrides: dict, expected: str, fragment: str
    ) -> None:
        metric = _metric(analyze_evaluations(_write(tmp_path, [_record()], [_baseline(**baseline_overrides)])))
        comparison = metric["comparisons"][0]
        assert comparison["comparability"] == expected
        assert comparison["gap"] is None and comparison["change"] is None
        assert any(fragment in reason for reason in comparison["reasons"])
        assert metric["support_level"] == "read"

    def test_required_condition_missing_on_both_sides_is_partial(self, tmp_path: Path) -> None:
        record = _record(task="detection", conditions={}, metrics=[{"metric_id": "box_map50_95", "raw_value": 0.5}])
        baseline = _baseline(metric_id="box_map50_95", raw_value=0.4, conditions={})
        comparison = _metric(analyze_evaluations(_write(tmp_path, [record], [baseline])))["comparisons"][0]
        assert comparison["comparability"] == "PARTIAL"
        assert any("input_size" in reason for reason in comparison["reasons"])

    def test_refused_baseline_value_is_not_comparable(self, tmp_path: Path) -> None:
        section = analyze_evaluations(_write(tmp_path, [_record()], [_baseline(raw_value=89.7)]))
        comparison = _metric(section)["comparisons"][0]
        assert comparison["comparability"] == "NOT_COMPARABLE"
        assert section["baselines"][0]["value"] is None
        assert section["baselines"][0]["reason"]

    def test_baselines_for_other_metrics_are_not_compared(self, tmp_path: Path) -> None:
        baseline = _baseline(metric_id="macro_f1")
        assert _metric(analyze_evaluations(_write(tmp_path, [_record()], [baseline])))["comparisons"] == []

    def test_every_matching_baseline_is_compared(self, tmp_path: Path) -> None:
        baselines = [_baseline(), _baseline(baseline_id="other", evaluator={"package": "sklearn", "version": "1.4.2"})]
        comparisons = _metric(analyze_evaluations(_write(tmp_path, [_record()], baselines)))["comparisons"]
        assert [c["comparability"] for c in comparisons] == ["SAME_CONDITIONS", "NOT_COMPARABLE"]

    def test_unknown_metric_is_not_compared(self, tmp_path: Path) -> None:
        record = _record(metrics=[{"metric_id": "top1_accuracy", "raw_value": 91.3}])
        metric = _metric(analyze_evaluations(_write(tmp_path, [record], [_baseline()])))
        assert metric["comparisons"] == []


class TestSeedSpread:
    """A baseline may state how much one run of its setup varies between seeds (seed_sd, in raw_value's scale). Two
    single runs then differ with a standard deviation of √2·seed_sd, so a gap within 2√2·seed_sd may be the seed."""

    def _comparison(self, tmp_path: Path, record: dict | None = None, **baseline: Any) -> dict:
        section = analyze_evaluations(_write(tmp_path, [record or _record()], [_baseline(**baseline)]))
        return _metric(section)["comparisons"][0]

    def test_a_gap_within_the_seed_spread_says_so(self, tmp_path: Path) -> None:
        comparison = self._comparison(tmp_path, seed_sd=0.007)
        assert comparison["gap"] == pytest.approx(1.6)
        assert comparison["seed_spread"] == {"sd": 0.7, "sd_runs": None, "limit": 1.9799, "within": True}

    @pytest.mark.parametrize("ones", [(1, 1), (1, 2), (5, 5), (50, 51)])
    def test_the_largest_seed_sd_of_so_many_runs_is_accepted(self, tmp_path: Path, ones: tuple[int, int]) -> None:
        values = [1.0] * ones[0] + [0.0] * ones[1]
        spread = self._comparison(tmp_path, seed_sd=statistics.stdev(values), seed_sd_runs=len(values))["seed_spread"]
        assert spread["within"] is True

    def test_the_runs_behind_seed_sd_widen_the_limit(self, tmp_path: Path) -> None:
        # √2 · t(0.975, 2) · 0.2pp = 1.2170pp
        root = _write(tmp_path, [_record()], [_baseline(seed_sd=0.002, seed_sd_runs=3)])
        section = analyze_evaluations(root)
        assert _metric(section)["comparisons"][0]["seed_spread"] == {"sd": 0.2, "sd_runs": 3, "limit": 1.217, "within": False}
        assert section["baselines"][0]["seed_sd_runs"] == 3
        assert schema_errors("report.schema.json", _inspect(root)) == []

    def test_a_few_runs_can_put_a_gap_within_the_limit(self, tmp_path: Path) -> None:
        assert self._comparison(tmp_path / "a", seed_sd=0.002)["seed_spread"]["within"] is False
        assert self._comparison(tmp_path / "b", seed_sd=0.002, seed_sd_runs=2)["seed_spread"]["within"] is True

    @pytest.mark.parametrize("baseline", [{"seed_sd": 0.002, "seed_sd_runs": 1}, {"seed_sd": 0.002, "seed_sd_runs": 2.5},
                                          {"seed_sd": 0.002, "seed_sd_runs": 1001}])
    def test_a_number_of_runs_that_gives_no_standard_deviation_is_refused(self, tmp_path: Path, baseline: dict) -> None:
        with pytest.raises(ConfigError, match="seed_sd_runs"):
            analyze_evaluations(_write(tmp_path, [_record()], [_baseline(**baseline)]))

    def test_seed_sd_runs_without_seed_sd_is_refused_by_name(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="seed_sd_runs requires seed_sd"):
            analyze_evaluations(_write(tmp_path, [_record()], [_baseline(seed_sd_runs=3)]))

    def test_a_whole_number_written_as_a_float_is_read_as_one(self, tmp_path: Path) -> None:
        assert repr(self._comparison(tmp_path, seed_sd=0.002, seed_sd_runs=3.0)["seed_spread"]["sd_runs"]) == "3"

    def test_a_gap_beyond_the_seed_spread_says_so(self, tmp_path: Path) -> None:
        assert self._comparison(tmp_path, seed_sd=0.002)["seed_spread"] == {
            "sd": 0.2, "sd_runs": None, "limit": 0.5657, "within": False}

    def test_seed_sd_takes_the_baselines_scale(self, tmp_path: Path) -> None:
        comparison = self._comparison(tmp_path, raw_value=89.7, raw_scale="percent", seed_sd=0.7)
        assert comparison["seed_spread"] == {"sd": 0.7, "sd_runs": None, "limit": 1.9799, "within": True}

    @pytest.mark.parametrize("factor", [1, 1e-6, 1e-11])
    def test_the_unit_of_a_regression_metric_does_not_change_the_comparison(self, tmp_path: Path, factor: float) -> None:
        record = _record(task="regression", conditions={}, metrics=[{"metric_id": "rmse", "raw_value": 4 * factor}])
        comparison = self._comparison(tmp_path, record, metric_id="rmse", raw_value=1 * factor, conditions={}, seed_sd=factor)
        assert comparison["gap"] == pytest.approx(3 * factor, rel=1e-9) and comparison["change"] == "worsened"
        assert comparison["seed_spread"]["within"] is False
        assert comparison["seed_spread"]["limit"] == pytest.approx(2 * 2 ** 0.5 * factor, rel=1e-9)

    def test_without_seed_sd_or_a_gap_there_is_no_seed_spread(self, tmp_path: Path) -> None:
        assert "seed_spread" not in self._comparison(tmp_path / "a")
        partial = self._comparison(tmp_path / "b", seed_sd=0.007, conditions={})
        assert partial["comparability"] == "PARTIAL" and "seed_spread" not in partial

    def test_a_negative_seed_sd_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError):
            analyze_evaluations(_write(tmp_path, [_record()], [_baseline(seed_sd=-0.01)]))

    @pytest.mark.parametrize("baseline", [
        {"seed_sd": 0.75},
        {"raw_value": 89.7, "raw_scale": "percent", "seed_sd": 75},
        {"seed_sd": 1e307},
        {"seed_sd": 0.6, "seed_sd_runs": 10},
        {"seed_sd": 0.58, "seed_sd_runs": 3},
        {"raw_value": 89.7, "raw_scale": "percent", "seed_sd": 53, "seed_sd_runs": 10},
    ], ids=["ratio_above_root_half", "percent_above_70", "too_large", "above_what_10_runs_reach",
            "above_what_3_runs_reach", "percent_above_what_10_runs_reach"])
    def test_a_seed_sd_no_metric_can_have_is_refused(self, tmp_path: Path, baseline: dict) -> None:
        # 1e307 used to reach the report as an infinite limit, which JSON cannot hold
        with pytest.raises(ConfigError, match="seed_sd") as error:
            analyze_evaluations(_write(tmp_path, [_record()], [_baseline(**baseline)]))
        assert str(baseline["seed_sd"]) not in str(error.value)

    def test_a_sample_sd_of_two_runs_or_of_an_unbounded_unit_is_accepted(self, tmp_path: Path) -> None:
        # the sample standard deviation of runs at 0 and 0.8 is 0.5657, above the 0.5 a population of [0, 1] can have
        assert self._comparison(tmp_path / "a", seed_sd=0.5657)["seed_spread"]["within"] is True
        rmse = {"metrics": [{"metric_id": "rmse", "raw_value": 3.1}], "task": "regression"}
        comparison = self._comparison(tmp_path / "b", record=_record(**rmse), metric_id="rmse", raw_value=3.5,
                                      seed_sd=1000.0)
        assert comparison["seed_spread"]["within"] is True

    def test_the_report_shows_the_seed_spread(self, tmp_path: Path) -> None:
        report = _inspect(_write(tmp_path, [_record()], [_baseline(seed_sd=0.007)]))
        assert schema_errors("report.schema.json", report) == []
        assert "within the seed spread (±1.98pp; seed_sd taken as exact" in render_markdown(report)

    @pytest.mark.parametrize(("stated", "shown"), [
        ({"seed_sd": 0.007}, "gap +1.6pp, within the seed spread (±1.98pp; seed_sd taken as exact, seed_sd_runs not stated)"),
        ({"seed_sd": 0.007, "seed_sd_runs": 3}, "gap +1.6pp, within the seed spread (±4.26pp; seed_sd from 3 runs)"),
        ({"seed_sd": 0.002}, ("gap +1.6pp (improved), beyond the seed spread (±0.57pp; seed_sd taken as exact, "
                              "seed_sd_runs not stated)")),
        ({"seed_sd": 0.002, "seed_sd_runs": 3}, ("gap +1.6pp (improved), beyond the seed spread (±1.22pp; seed_sd from "
                                                 "3 runs)")),
    ])
    def test_the_report_names_the_limit_and_what_it_rests_on(self, tmp_path: Path, stated: dict, shown: str) -> None:
        markdown = render_markdown(_inspect(_write(tmp_path, [_record()], [_baseline(**stated)])))
        assert shown in markdown
        assert ("(improved)" in markdown) is (stated["seed_sd"] == 0.002)


class TestSteps:
    def test_iteration_step_is_kept_and_not_read_as_epoch(self, tmp_path: Path) -> None:
        record = _record(step={"value": 5000, "unit": "iteration"})
        out = analyze_evaluations(_write(tmp_path, [record]))["records"][0]
        assert out["step"] == {"value": 5000, "unit": "iteration"}
        assert "epoch" not in json.dumps(out)

    def test_a_step_stated_by_the_metrics_is_shown_for_the_record(self, tmp_path: Path) -> None:
        step = {"value": 5, "unit": "epoch"}
        root = _write(tmp_path, [_record(metrics=[{"metric_id": "top1_accuracy", "raw_value": 0.9, "step": step}])])
        report = _inspect(root)
        assert report["evaluations"]["records"][0]["step"] == step
        assert "· val split · epoch 5" in render_markdown(report)

    def test_metric_from_another_step_is_refused(self, tmp_path: Path) -> None:
        record = _record(step={"value": 10, "unit": "epoch"}, metrics=[
            {"metric_id": "top1_accuracy", "raw_value": 0.9, "step": {"value": 12, "unit": "epoch"}},
        ])
        with pytest.raises(ConfigError, match="different evaluation point"):
            analyze_evaluations(_write(tmp_path, [record]))

    def test_metrics_from_different_steps_in_one_record_are_refused(self, tmp_path: Path) -> None:
        record = _record(metrics=[
            {"metric_id": "top1_accuracy", "raw_value": 0.9, "step": {"value": 10, "unit": "epoch"}},
            {"metric_id": "macro_f1", "raw_value": 0.8, "step": {"value": 1000, "unit": "iteration"}},
        ])
        with pytest.raises(ConfigError, match="different evaluation point"):
            analyze_evaluations(_write(tmp_path, [record]))

    def test_metric_step_matching_its_record_is_accepted(self, tmp_path: Path) -> None:
        step = {"value": 10, "unit": "epoch"}
        record = _record(step=step, metrics=[{"metric_id": "top1_accuracy", "raw_value": 0.9, "step": step}])
        assert _metric(analyze_evaluations(_write(tmp_path, [record])))["status"] == "MEASURED"


class TestRevalidation:
    def test_revalidation_record_leaves_the_original_split_hash(self, tmp_path: Path) -> None:
        original = _record(evaluation_id="run7-val", training_run="runs/7")
        revalidated = _record(evaluation_id="run7-reval", training_run="runs/7",
                              dataset={"id": "flowers", "split_hash": HASH_B, "subset": None})
        records = analyze_evaluations(_write(tmp_path, [original, revalidated]))["records"]
        assert [r["dataset"]["split_hash"] for r in records] == [HASH_A, HASH_B]

    def test_evaluations_do_not_change_the_training_run_metrics(self, make_project) -> None:
        root = make_project()
        before = _inspect(root)
        _write(root, [_record(training_run="runs/detect/train",
                              dataset={"id": "x", "split_hash": HASH_B, "subset": None})])
        after = _inspect(root)
        assert after["metrics"] == before["metrics"]
        assert after["progress"] == before["progress"]


class TestRejectedInput:
    @pytest.mark.parametrize("mutate, fragment", [
        (lambda c: c["evaluations"].append(copy.deepcopy(c["evaluations"][0])), "duplicate evaluation_id"),
        (lambda c: c["evaluations"][0]["metrics"].append({"metric_id": "top1_accuracy", "raw_value": 0.5}),
         "duplicate metric_id"),
        (lambda c: c["evaluations"][0]["metrics"].append({"metric_id": "bleu", "raw_value": 0.5}),
         "no definition"),
        (lambda c: c["evaluations"][0]["metrics"].append({"metric_id": "custom.x", "raw_value": 0.5}),
         "no definition"),
        (lambda c: c.update(baselines=[_baseline(), _baseline()]), "duplicate baseline_id"),
        (lambda c: c.update(baselines=[_baseline(metric_id="bleu")]), "no definition"),
        (lambda c: c.update(metric_definitions=[
            {"metric_id": "custom.x", "kind": "quality", "unit": "ratio", "direction": "higher_is_better",
             "aggregation": "mean", "required_conditions": []}] * 2), "defined more than once"),
    ])
    def test_inconsistent_input_is_refused(self, tmp_path: Path, mutate, fragment: str) -> None:
        content = {"version": 1, "evaluations": [_record()]}
        mutate(content)
        tmp_path.joinpath(EVALUATIONS_FILE).write_text(json.dumps(content))
        with pytest.raises(ConfigError, match=fragment):
            analyze_evaluations(tmp_path)

    def test_standard_metric_cannot_be_redefined(self, tmp_path: Path) -> None:
        definition = {"metric_id": "top1_accuracy", "kind": "quality", "unit": "unitless",
                      "direction": "lower_is_better", "aggregation": "mean", "required_conditions": []}
        _write(tmp_path, [_record()], metric_definitions=[definition])
        with pytest.raises(ConfigError, match="invalid"):
            analyze_evaluations(tmp_path)

    @pytest.mark.parametrize("path", ["../outside.json", "/etc/passwd", "a/../../outside.json", "C:/x.json"])
    def test_paths_outside_the_project_are_refused(self, tmp_path: Path, path: str) -> None:
        _write(tmp_path, [_record(source={"kind": "FILE", "path": path})])
        with pytest.raises(ConfigError) as caught:
            analyze_evaluations(tmp_path)
        assert path not in str(caught.value)

    def test_missing_source_file_is_refused(self, tmp_path: Path) -> None:
        _write(tmp_path, [_record(source={"kind": "FILE", "path": "outputs/none.json"})])
        with pytest.raises(ConfigError, match="source.path"):
            analyze_evaluations(tmp_path)

    def test_source_symlink_out_of_the_project_is_refused(self, tmp_path: Path) -> None:
        outside = tmp_path / "outside.json"
        outside.write_text("{}")
        project = tmp_path / "project"
        project.mkdir()
        try:
            (project / "link.json").symlink_to(outside)
        except OSError:
            pytest.skip("symbolic links are not available")
        _write(project, [_record(source={"kind": "FILE", "path": "link.json"})])
        with pytest.raises(ConfigError, match="source.path"):
            analyze_evaluations(project)

    def test_hidden_source_file_is_refused(self, tmp_path: Path) -> None:
        (tmp_path / ".env").write_text("TOKEN=x")
        _write(tmp_path, [_record(source={"kind": "FILE", "path": ".env"})])
        with pytest.raises(ConfigError, match="source.path"):
            analyze_evaluations(tmp_path)

    def test_evaluations_file_symlinked_outside_is_refused(self, tmp_path: Path) -> None:
        outside = _write(tmp_path / "elsewhere", [_record()]) / EVALUATIONS_FILE
        project = tmp_path / "project"
        project.mkdir()
        try:
            (project / EVALUATIONS_FILE).symlink_to(outside)
        except OSError:
            pytest.skip("symbolic links are not available")
        with pytest.raises(ConfigError, match="outside the project"):
            analyze_evaluations(project)

    def test_oversize_file_is_refused(self, tmp_path: Path) -> None:
        tmp_path.joinpath(EVALUATIONS_FILE).write_text(" " * (MAX_YAML_BYTES + 1))
        with pytest.raises(ConfigError, match="larger than"):
            analyze_evaluations(tmp_path)

    def test_deep_nesting_is_refused(self, tmp_path: Path) -> None:
        depth = MAX_YAML_DEPTH + 5
        tmp_path.joinpath(EVALUATIONS_FILE).write_text("[" * depth + "]" * depth)
        with pytest.raises(ConfigError, match="nested"):
            analyze_evaluations(tmp_path)

    @pytest.mark.parametrize("text", ['{"version": 1, "evaluations": NaN}', "{not json", '{"a": Infinity}',
                                      '{"a": 1e999}', '{"a": -1e999}', '{"a": 1' + "0" * 400 + "}"])
    def test_malformed_json_is_refused(self, tmp_path: Path, text: str) -> None:
        tmp_path.joinpath(EVALUATIONS_FILE).write_text(text)
        with pytest.raises(ConfigError, match="not valid JSON|non-finite number"):
            analyze_evaluations(tmp_path)

    def test_errors_never_echo_input_values(self, tmp_path: Path) -> None:
        record = _record(task=SECRET_VALUE, model={"id": "m", "extra": SECRET_VALUE})
        _write(tmp_path, [record], baselines=[_baseline(baseline_id=SECRET_VALUE)])
        with pytest.raises(ConfigError) as caught:
            analyze_evaluations(tmp_path)
        assert SECRET_VALUE not in str(caught.value)


class TestMeasurementScope:
    def test_timing_comparison_without_pre_post_scope_is_partial(self, tmp_path: Path) -> None:
        conditions = {"batch_size": 1, "precision": "fp16", "device": "A100"}
        record = _record(conditions=conditions, metrics=[{"metric_id": "throughput", "raw_value": 900.0}])
        baseline = _baseline(metric_id="throughput", raw_value=850.0, conditions=dict(conditions))
        comparison = _metric(analyze_evaluations(_write(tmp_path, [record], [baseline])))["comparisons"][0]
        assert comparison["comparability"] == "PARTIAL"
        assert any("includes_pre_post" in reason for reason in comparison["reasons"])

    @pytest.mark.parametrize("metric_id", ["latency_p50", "latency_p95", "throughput"])
    def test_timing_metrics_require_the_pre_post_scope_and_input_size(self, metric_id: str) -> None:
        from metric_definitions import STANDARD_DEFINITIONS
        required = STANDARD_DEFINITIONS[metric_id]["required_conditions"]
        assert "includes_pre_post" in required and "input_size" in required

    def test_timing_comparison_without_an_input_size_is_partial(self, tmp_path: Path) -> None:
        conditions = {"batch_size": 1, "precision": "fp16", "device": "A100", "includes_pre_post": False}
        record = _record(conditions=conditions, metrics=[{"metric_id": "throughput", "raw_value": 900.0}])
        baseline = _baseline(metric_id="throughput", raw_value=850.0, conditions=dict(conditions))
        comparison = _metric(analyze_evaluations(_write(tmp_path, [record], [baseline])))["comparisons"][0]
        assert comparison["comparability"] == "PARTIAL"
        assert any("input_size" in reason for reason in comparison["reasons"])


class TestMagnitude:
    def test_values_too_large_to_subtract_are_refused(self, tmp_path: Path) -> None:
        record = _record(task="regression", conditions={},
                         metrics=[{"metric_id": "rmse", "raw_value": 1e308}])
        baseline = _baseline(metric_id="rmse", raw_value=-1e308, conditions={})
        report = _inspect(_write(tmp_path, [record], [baseline]))
        rmse = report["evaluations"]["records"][0]["metrics"][0]
        assert rmse["status"] == "UNKNOWN" and "too large" in rmse["reason"]
        json.dumps(report, allow_nan=False)

    def test_baselines_without_records_are_not_an_error(self, tmp_path: Path) -> None:
        tmp_path.joinpath(EVALUATIONS_FILE).write_text(json.dumps({"version": 1, "evaluations": [],
                                                                   "baselines": [_baseline()]}))
        section = _inspect(tmp_path)["evaluations"]
        assert "no evaluation records" in section["reason"]


class TestSupportLevels:
    def test_read_level_names_what_a_comparison_needs(self, tmp_path: Path) -> None:
        metric = _metric(analyze_evaluations(_write(tmp_path, [_record()])))
        assert metric["support_level"] == "read"
        assert any("baseline" in item and "split_hash" in item for item in metric["next_level_inputs"])

    def test_read_level_lists_the_required_conditions(self, tmp_path: Path) -> None:
        record = _record(task="detection", metrics=[{"metric_id": "box_map50", "raw_value": 0.5}])
        metric = _metric(analyze_evaluations(_write(tmp_path, [record])))
        assert any("input_size" in item for item in metric["next_level_inputs"])

    def test_compare_level_points_to_diagnostics(self, tmp_path: Path) -> None:
        metric = _metric(analyze_evaluations(_write(tmp_path, [_record()], [_baseline()])))
        assert any("diagnostic" in item for item in metric["next_level_inputs"])

    def test_refused_value_names_the_fix(self, tmp_path: Path) -> None:
        record = _record(metrics=[{"metric_id": "top1_accuracy", "raw_value": 91.3}])
        metric = _metric(analyze_evaluations(_write(tmp_path, [record])))
        assert any("raw_scale" in item for item in metric["next_level_inputs"])


class TestReport:
    def test_project_with_only_evaluations_gives_a_valid_report(self, tmp_path: Path) -> None:
        report = _inspect(_write(tmp_path / "project", [_record()], [_baseline()]))
        assert schema_errors("report.schema.json", report) == []
        assert report["evaluations"]["records"][0]["evaluation_id"] == "eval-1"

    def test_yolo_project_without_evaluations_reports_the_section_unavailable(self, make_project) -> None:
        report = _inspect(make_project())
        assert "reason" in report["evaluations"]
        assert schema_errors("report.schema.json", report) == []

    def test_report_requires_the_evaluations_section(self, make_project) -> None:
        report = _inspect(make_project())
        del report["evaluations"]
        assert schema_errors("report.schema.json", report)

    def test_gap_without_same_conditions_fails_the_schema(self, tmp_path: Path) -> None:
        baseline = _baseline(conditions={})
        report = _inspect(_write(tmp_path / "project", [_record()], [baseline]))
        report["evaluations"]["records"][0]["metrics"][0]["comparisons"][0]["gap"] = 1.0
        assert schema_errors("report.schema.json", report)

    def test_markdown_lists_records_values_and_comparisons(self, tmp_path: Path) -> None:
        baselines = [_baseline(), _baseline(baseline_id="other", conditions={"input_size": 384})]
        markdown = render_markdown(_inspect(_write(tmp_path / "project", [_record()], baselines)))
        assert "## Evaluations" in markdown
        assert "`eval-1`" in markdown and "classification" in markdown and "resnet50" in markdown
        assert "current 91.3%, baseline 89.7%, gap +1.6pp (improved)" in markdown
        assert "NOT_COMPARABLE" in markdown and "input_size differs" in markdown

    def test_markdown_shows_raw_value_when_refused(self, tmp_path: Path) -> None:
        record = _record(metrics=[{"metric_id": "top1_accuracy", "raw_value": 91.3}])
        markdown = render_markdown(_inspect(_write(tmp_path / "project", [record])))
        assert "raw 91.3" in markdown
        assert "UNKNOWN" in markdown

    def test_markdown_explains_missing_evaluations(self, make_project) -> None:
        markdown = render_markdown(_inspect(make_project()))
        assert f"Evaluation records not read: no {EVALUATIONS_FILE} in the project" in markdown


class TestExamples:
    @pytest.mark.parametrize("example, metric_id", [("classification", "top1_accuracy"), ("regression", "rmse")])
    def test_example_gives_a_valid_report_with_a_same_conditions_comparison(self, example: str, metric_id: str) -> None:
        root = EXAMPLES / example
        assert not any(root.rglob("results.csv")) and not any(root.rglob("data.yaml"))
        report = _inspect(root)
        assert schema_errors("report.schema.json", report) == []
        metrics = [m for r in report["evaluations"]["records"] for m in r["metrics"] if m["metric_id"] == metric_id]
        assert metrics and all(m["status"] == "MEASURED" for m in metrics)
        assert any(c["comparability"] == "SAME_CONDITIONS" for m in metrics for c in m["comparisons"])

    def test_regression_example_marks_lower_rmse_as_improved(self) -> None:
        report = _inspect(EXAMPLES / "regression")
        comparisons = [c for r in report["evaluations"]["records"] for m in r["metrics"]
                       if m["metric_id"] == "rmse" for c in m["comparisons"] if c["gap"] is not None]
        assert any(c["gap"] < 0 and c["change"] == "improved" for c in comparisons)

    def test_classification_example_keeps_the_declared_percent_scale(self) -> None:
        report = _inspect(EXAMPLES / "classification")
        metrics = [m for r in report["evaluations"]["records"] for m in r["metrics"] if m["raw_scale"] == "percent"]
        assert metrics and all(0 <= m["value"] <= 1 < m["raw_value"] for m in metrics)


def test_input_schema_accepts_the_examples() -> None:
    for example in ("classification", "regression"):
        content = json.loads((EXAMPLES / example / EVALUATIONS_FILE).read_text(encoding="utf-8"))
        assert schema_errors("evaluations.schema.json", content) == []


def test_engine_has_no_framework_specific_names() -> None:
    source = (Path(__file__).resolve().parent.parent / "skills" / "performance-is-errthing" / "scripts"
              / "evaluations.py").read_text(encoding="utf-8").lower()
    for name in ("ultralytics", "results.csv", "yolo"):
        assert name not in source, name


def test_missing_properties_are_reported_once(tmp_path: Path) -> None:
    _write(tmp_path, [{"evaluation_id": "x", "task": "classification"}])
    with pytest.raises(ConfigError) as caught:
        analyze_evaluations(tmp_path)
    assert str(caught.value).count("missing required properties") == 1


class TestSameConditionsHoweverWritten:
    @staticmethod
    def _comparison(root: Path, ours: dict[str, Any], theirs: dict[str, Any]) -> dict[str, Any]:
        base = {"input_size": 224}
        _write(root, [_record(conditions=base | ours)], [_baseline(conditions=base | theirs)])
        return _metric(analyze_evaluations(root))["comparisons"][0]

    @pytest.mark.parametrize(("ours", "theirs"), [
        ({"classes": 0}, {"classes": "0"}), ({"classes": "0,2"}, {"classes": "[2, 0]"}), ({"single_cls": False}, {}),
        ({"single_cls": "true"}, {"single_cls": True}), ({}, {"single_cls": "False"}),
        ({"classes": "car, person"}, {"classes": "person,car"})])
    def test_equal_conditions_are_compared(self, tmp_path: Path, ours: dict, theirs: dict) -> None:
        found = self._comparison(tmp_path, ours, theirs)
        assert (found["comparability"], found["reasons"]) == ("SAME_CONDITIONS", [])

    @pytest.mark.parametrize(("ours", "theirs", "level", "said"), [
        ({"classes": "1 2"}, {"classes": "12"}, "NOT_COMPARABLE", "classes differs (1 2 vs 12)"),
        ({"classes": "car"}, {"classes": "Car"}, "NOT_COMPARABLE", "classes differs (car vs Car)"),
        ({"single_cls": True}, {"single_cls": False}, "NOT_COMPARABLE", "single_cls differs (True vs False)"),
        ({"single_cls": True}, {}, "PARTIAL", "single_cls is not declared for the baseline"),
        ({"classes": 0}, {}, "PARTIAL", "classes is not declared for the baseline")])
    def test_other_conditions_are_not(self, tmp_path: Path, ours: dict, theirs: dict, level: str, said: str) -> None:
        found = self._comparison(tmp_path, ours, theirs)
        assert (found["comparability"], found["reasons"]) == (level, [said])

    def test_train_and_val_records_and_series_read_conditions_the_same_way(self, tmp_path: Path) -> None:
        def record(evaluation_id: str, split: str, epoch: int, value: float, classes: Any) -> dict[str, Any]:
            return _record(evaluation_id=evaluation_id, split=split, training_run="run",
                           model={"id": "m", "version": "v", "checkpoint": {
                               "name": f"e{epoch}.pt", "sha256": f"sha256:{epoch:064d}"}},
                           step={"value": epoch, "unit": "epoch"}, conditions={"input_size": 224, "classes": classes},
                           metrics=[{"metric_id": "top1_accuracy", "raw_value": value}])

        _write(tmp_path, [record("a", "val", 1, 0.9, "0,1"), record("b", "val", 2, 0.8, "1, 0"),
                          record("t", "train", 2, 0.95, "[0,1]")],
               diagnostics=[{"metric_id": "top1_accuracy", "degradation_tolerance": 0.01, "train_val_gap": 0.05}])
        observed = {d["rule"] for d in _inspect(tmp_path)["evaluations"]["diagnostics"] if d["status"] == "observed"}
        assert {"performance_degradation", "train_val_gap"} <= observed
