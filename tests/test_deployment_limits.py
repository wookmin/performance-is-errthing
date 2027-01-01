"""One limit judges the setups of a deployment only when their values were measured in one way (PRD 9.9.2), and a ranking names
the conditions it was not held to (PRD 9.9.3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import test_environment_best as env
import test_evaluations as evals
from comparison import evaluation_of, unheld_conditions
from generate_report import render_markdown

LATENCY, MEMORY = {"metric_id": "latency_p95", "limit": 50}, {"metric_id": "peak_memory", "limit": 2.0}
RECALL = {"metric_id": "custom.recall", "limit": 0.6}
DEFINITION = {"metric_id": "custom.recall", "kind": "quality", "unit": "ratio", "direction": "higher_is_better",
              "aggregation": "mean", "required_conditions": ["iou_threshold"]}


def _setup(name: str, accuracy: float, extra: dict | None = None, **values: float) -> list[dict[str, Any]]:
    return [env._accuracy(name, accuracy), env._bench(f"{name}-hw", extra=extra, **values)]


def _ranked(root: Path, setups: list[list[dict[str, Any]]], constraints: list[dict], turned: bool = False) -> dict[str, Any]:
    settings = [env._setting(own["evaluation_id"], own["evaluation_id"], *(r["evaluation_id"] for r in linked))
                for own, *linked in setups]
    root = evals._write(root, [record for setup in setups for record in setup], metric_definitions=[DEFINITION], deployment={
        "device": env.DEVICE, "accuracy_metric": "box_map50_95", "constraints": constraints,
        "settings": settings[::-1] if turned else settings})
    return env._report(root)


def _rankings(report: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    rankings = report["environment_best"]["rankings"]
    return rankings["measured_accuracy"], rankings["saturation_point"]


@pytest.mark.parametrize("turned", [False, True])
class TestOneLimit:
    def _check(self, report: dict[str, Any], best: str | None, *words: str) -> None:
        measured, saturation = _rankings(report)
        assert measured.get("best") == (None if best is None else [best])
        if best is None:
            assert all(word in measured["reason"] for word in words) and measured["reason"] == saturation["reason"]
            assert measured["reason"] in render_markdown(report)

    @pytest.mark.parametrize(("ours", "theirs", "slower", "best"), [
        (True, True, 55, "a"), (False, False, 55, "a"), (True, True, 40, "b"),
        (False, True, 55, None), (True, False, 55, None), (False, True, 40, None)])
    def test_a_latency_of_another_scope(self, tmp_path: Path, turned: bool, ours: bool, theirs: bool, slower: float,
                                        best: str | None) -> None:
        """A setup timed without pre- and post-processing had passed where one timed with them failed."""
        setups = [_setup("a", 0.4, {"includes_pre_post": ours}, latency_p95=45),
                  _setup("b", 0.5, {"includes_pre_post": theirs}, latency_p95=slower)]
        self._check(_ranked(tmp_path, setups, [LATENCY], turned), best, "latency_p95", "includes_pre_post")

    @pytest.mark.parametrize("extra", [{"batch_size": 8}, {"runtime": "other"}])
    def test_what_a_setup_is_configured_with_is_not_held_against_it(self, tmp_path: Path, turned: bool, extra: dict) -> None:
        setups = [_setup("a", 0.4, latency_p95=45), _setup("b", 0.5, extra, latency_p95=40)]
        for name, value in extra.items():
            setups[1][0]["conditions"] |= {} if name == "batch_size" else {name: value}
        self._check(_ranked(tmp_path, setups, [LATENCY], turned), "b")

    @pytest.mark.parametrize(("theirs", "best"), [(False, None), (True, "a"), (None, "a")])
    def test_a_scope_that_the_metric_does_not_require_counts_where_both_state_it(self, tmp_path: Path, turned: bool,
                                                                                theirs: bool | None, best: str | None) -> None:
        setups = [_setup("a", 0.4, peak_memory=1), _setup("b", 0.5, peak_memory=3)]
        conditions = setups[1][1]["conditions"]
        setups[1][1]["conditions"] = {k: v for k, v in conditions.items() if k != "includes_pre_post"} | (
            {} if theirs is None else {"includes_pre_post": theirs})
        self._check(_ranked(tmp_path, setups, [MEMORY], turned), best, "peak_memory", "includes_pre_post")

    @pytest.mark.parametrize(("change", "best", "word"), [
        ({}, "a", ""), ({"conditions": {"iou_threshold": 0.75}}, None, "iou_threshold"),
        ({"dataset": {"split_hash": env.OTHER_HASH}}, None, "split_hash"),
        ({"evaluator": {"version": "8.4.200"}}, None, "evaluator"), ({"conditions": {"classes": "0"}}, None, "classes")])
    def test_a_quality_value_scored_in_another_way(self, tmp_path: Path, turned: bool, change: dict, best: str | None,
                                                   word: str) -> None:
        setups = []
        for name, accuracy, recall in (("a", 0.4, 0.65), ("b", 0.5, 0.58)):
            record = env._accuracy(name, accuracy)
            record["conditions"] |= {"iou_threshold": 0.5, "device": env.DEVICE}
            record["metrics"].append({"metric_id": "custom.recall", "raw_value": recall})
            setups.append([record, record])
        for field, values in change.items():
            setups[1][0][field] |= values
        report = self._quality(tmp_path, [own for own, _ in setups], turned)
        self._check(report, best, "custom.recall", word)

    def _quality(self, root: Path, records: list[dict[str, Any]], turned: bool) -> dict[str, Any]:
        settings = [env._setting(r["evaluation_id"], r["evaluation_id"], r["evaluation_id"]) for r in records]
        return env._report(evals._write(root, records, metric_definitions=[DEFINITION], deployment={
            "device": env.DEVICE, "accuracy_metric": "box_map50_95", "constraints": [RECALL],
            "settings": settings[::-1] if turned else settings}))

    @pytest.mark.parametrize(("extra", "values", "best"), [
        ({"includes_pre_post": False}, {"latency_p95": 30, "peak_memory": 3}, None),
        ({"includes_pre_post": False, "device": "server"}, {"latency_p95": 30, "peak_memory": 3}, "b")])
    def test_a_setup_that_is_out_whatever_the_scope_holds_nothing_back(self, tmp_path: Path, turned: bool, extra: dict,
                                                                       values: dict, best: str | None) -> None:
        """Unmeasured is never met. A failure of another scope may not be one."""
        setups = [_setup("a", 0.4, latency_p95=45, peak_memory=1), _setup("b", 0.5, latency_p95=40, peak_memory=1),
                  _setup("c", 0.6, extra, **values)]
        self._check(_ranked(tmp_path, setups, [LATENCY, MEMORY], turned), best, "latency_p95", "peak_memory")

    def test_a_limit_failed_in_the_same_way_settles_it(self, tmp_path: Path, turned: bool) -> None:
        third = [*_setup("c", 0.6, peak_memory=3), env._bench("c-fast", model="c", latency_p95=30)]
        for record in third[1:]:
            record["conditions"].pop("includes_pre_post")
        third[2]["conditions"]["includes_pre_post"] = False
        setups = [_setup("a", 0.4, latency_p95=45, peak_memory=1), _setup("b", 0.5, latency_p95=40, peak_memory=1), third]
        self._check(_ranked(tmp_path, setups, [LATENCY, MEMORY], turned), "b")

    def test_settings_that_share_a_record_were_measured_in_one_way(self, tmp_path: Path, turned: bool) -> None:
        """Even when the record leaves open which images were left out."""
        record = env._accuracy("a", 0.4)
        record["conditions"] |= {"iou_threshold": 0.5, "device": env.DEVICE}
        record["metrics"].append({"metric_id": "custom.recall", "raw_value": 0.7})
        other = env._accuracy("z", 0.1) | {"evaluation_id": "z"}
        other["dataset"]["unnamed_classes"] = env.OTHER_HASH
        settings = [env._setting(name, "a", "a") for name in ("one", "two")]
        report = env._report(evals._write(tmp_path, [record, other], metric_definitions=[DEFINITION], deployment={
            "device": env.DEVICE, "accuracy_metric": "box_map50_95", "constraints": [RECALL],
            "settings": settings[::-1] if turned else settings}))
        assert _rankings(report)[0]["best"] == ["one", "two"]

    def test_a_single_setting_is_held_against_no_other(self, tmp_path: Path, turned: bool) -> None:
        record = env._accuracy("a", 0.4, evaluator={"package": "ultralytics", "version": None})
        record["conditions"] |= {"iou_threshold": 0.5, "device": env.DEVICE}
        record["metrics"].append({"metric_id": "custom.recall", "raw_value": 0.7})
        measured, _ = _rankings(self._quality(tmp_path, [record], turned))
        assert measured["reason"] == "the accuracy records do not share one evaluator package and exact version"

    def test_without_a_candidate_there_is_nothing_to_hold(self, tmp_path: Path, turned: bool) -> None:
        setups = [_setup(name, 0.4, {"includes_pre_post": scope}, latency_p95=70) for name, scope in (("a", True), ("b", False))]
        measured, _ = _rankings(_ranked(tmp_path, setups, [LATENCY], turned))
        assert measured["reason"] == "no setting meets every constraint with a measured accuracy"


class TestConditionsARankingIsNotHeldTo:
    """A standard metric cannot be told to require a condition, so the ranking says which ones differ."""

    def _measured(self, root: Path, ours: dict, theirs: dict) -> tuple[dict[str, Any], str]:
        records = [env._accuracy("a", 0.5), env._accuracy("b", 0.47)]
        for record, conditions in zip(records, (ours, theirs)):
            record["conditions"] |= conditions
        report = env._report(env._write(root, records, [env._setting(name, name) for name in "ab"], constraints=[]))
        return _rankings(report)[0], render_markdown(report)

    @pytest.mark.parametrize(("ours", "theirs", "named"), [
        ({"confidence_threshold": 0.001}, {"confidence_threshold": 0.25}, ["confidence_threshold"]),
        ({"confidence_threshold": 0.001}, {}, ["confidence_threshold"]),
        ({"runtime": "x", "nms": 0.7}, {"runtime": "y", "nms": 0.6}, ["nms", "runtime"]),
        ({"confidence_threshold": 0.25}, {"confidence_threshold": 0.25}, None), ({}, {}, None),
        ({"input_size": 640, "precision": "fp32", "batch_size": 8}, {}, None), ({"single_cls": False}, {}, None)])
    def test_they_are_named(self, tmp_path: Path, ours: dict, theirs: dict, named: list[str] | None) -> None:
        ranking, text = self._measured(tmp_path, ours, theirs)
        assert ranking["best"] == ["a"] and ranking.get("differing_conditions") == named
        assert ("does not require" in text) is bool(named) and all(f"`{name}`" in text for name in named or ())

    def test_a_setup_put_out_by_a_quality_limit_counts(self, tmp_path: Path) -> None:
        records = []
        for name, accuracy, map50, confidence in (("a", 0.4, 0.7, 0.001), ("b", 0.5, 0.5, 0.25)):
            record = env._accuracy(name, accuracy)
            record["conditions"] |= {"confidence_threshold": confidence, "device": env.DEVICE}
            record["metrics"].append({"metric_id": "box_map50", "raw_value": map50})
            records.append(record)
        report = env._report(env._write(tmp_path, records, [env._setting(name, name, name) for name in "ab"],
                                        constraints=[{"metric_id": "box_map50", "limit": 0.6}]))
        ranking, _ = _rankings(report)
        assert ranking["best"] == ["a"] and ranking["differing_conditions"] == ["confidence_threshold"]

    def test_one_evaluation_differs_from_nothing(self) -> None:
        record = evaluation_of(env._accuracy("a", 0.4) | {"conditions": {"nms": 0.7}})
        assert unheld_conditions([record], ()) == unheld_conditions([], ()) == []
