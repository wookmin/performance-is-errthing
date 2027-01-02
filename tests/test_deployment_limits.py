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
THROUGHPUT = {"metric_id": "throughput", "limit": 25}
RECALL, STEADY = {"metric_id": "custom.recall", "limit": 0.6}, {"metric_id": "custom.steady", "limit": 50}
DEFINITIONS = [
    {"metric_id": "custom.recall", "kind": "quality", "unit": "ratio", "direction": "higher_is_better", "aggregation": "mean",
     "required_conditions": ["iou_threshold"]},
    {"metric_id": "custom.steady", "kind": "latency", "unit": "ms", "direction": "lower_is_better", "aggregation": "p95",
     "required_conditions": ["includes_pre_post"]}]
SCOPE = "includes_pre_post"


def _setup(name: str, accuracy: float, extra: dict | None = None, **values: float) -> list[dict[str, Any]]:
    return [env._accuracy(name, accuracy), env._bench(f"{name}-hw", extra=extra, **values)]


def _ranked(root: Path, setups: list[list[dict[str, Any]]], constraints: list[dict], turned: bool = False) -> dict[str, Any]:
    settings = [env._setting(own["evaluation_id"], own["evaluation_id"], *(r["evaluation_id"] for r in linked))
                for own, *linked in setups]
    root = evals._write(root, [record for setup in setups for record in setup], metric_definitions=DEFINITIONS, deployment={
        "device": env.DEVICE, "accuracy_metric": "box_map50_95", "constraints": constraints,
        "settings": settings[::-1] if turned else settings})
    return env._report(root)


def _scoped(setup: list[dict[str, Any]], scope: bool | None) -> list[dict[str, Any]]:
    """The setup, its measurement stating this scope, or none."""
    own, measured = setup
    conditions = {name: value for name, value in measured["conditions"].items() if name != SCOPE}
    return [own, {**measured, "conditions": conditions | ({} if scope is None else {SCOPE: scope})}]


def _rankings(report: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    rankings = report["environment_best"]["rankings"]
    return rankings["measured_accuracy"], rankings["saturation_point"]


def _apart(ranking: dict[str, Any]) -> list[tuple[str, list[str], bool | None]]:
    return [(limit["metric_id"], limit["differs_in"], limit.get("verdicts_hold")) for limit in ranking.get("measured_apart", [])]


@pytest.mark.parametrize("turned", [False, True])
class TestOneLimit:
    def _check(self, report: dict[str, Any], best: str | None, *words: str) -> None:
        measured, saturation = _rankings(report)
        assert measured.get("best") == (None if best is None else [best])
        if best is None:
            assert all(word in measured["reason"] for word in words) and measured["reason"] == saturation["reason"]
            assert measured["reason"] in render_markdown(report)

    @pytest.mark.parametrize(("ours", "theirs", "slower", "best"), [
        (True, True, 55, "a"), (False, False, 55, "a"), (True, True, 40, "b"), (False, True, 55, None),
        (True, False, 55, "a"), (False, True, 40, "b"), (True, False, 40, "b")])
    def test_a_latency_of_another_scope(self, tmp_path: Path, turned: bool, ours: bool, theirs: bool, slower: float,
                                        best: str | None) -> None:
        """A setup timed without pre- and post-processing had passed where one timed with them failed. They only add time, so a
        limit met with them is met without them, and one missed without them is missed with them."""
        setups = [_setup("a", 0.4, {SCOPE: ours}, latency_p95=45), _setup("b", 0.5, {SCOPE: theirs}, latency_p95=slower)]
        self._check(_ranked(tmp_path, setups, [LATENCY], turned), best, "latency_p95", SCOPE)

    @pytest.mark.parametrize(("ours", "theirs", "slower", "best"), [
        (False, True, 20, None), (True, False, 20, "a"), (False, True, 28, "b")])
    def test_a_throughput_of_another_scope(self, tmp_path: Path, turned: bool, ours: bool, theirs: bool, slower: float,
                                           best: str | None) -> None:
        setups = [_setup("a", 0.4, {SCOPE: ours}, throughput=30), _setup("b", 0.5, {SCOPE: theirs}, throughput=slower)]
        self._check(_ranked(tmp_path, setups, [THROUGHPUT], turned), best, "throughput", SCOPE)

    @pytest.mark.parametrize(("ours", "theirs", "best"), [(True, True, "a"), (True, False, None), (False, True, None)])
    def test_what_the_scope_does_to_a_metric_of_the_project_is_not_known(self, tmp_path: Path, turned: bool, ours: bool,
                                                                        theirs: bool, best: str | None) -> None:
        setups = [_setup("a", 0.4, {SCOPE: ours}, **{"custom.steady": 45}), _setup("b", 0.5, {SCOPE: theirs}, **{"custom.steady": 55})]
        self._check(_ranked(tmp_path, setups, [STEADY], turned), best, "custom.steady", SCOPE)

    @pytest.mark.parametrize("extra", [{"batch_size": 8}, {"runtime": "other"}])
    def test_what_a_setup_is_configured_with_is_not_held_against_it(self, tmp_path: Path, turned: bool, extra: dict) -> None:
        setups = [_setup("a", 0.4, latency_p95=45), _setup("b", 0.5, extra, latency_p95=40)]
        for name, value in extra.items():
            setups[1][0]["conditions"] |= {} if name == "batch_size" else {name: value}
        self._check(_ranked(tmp_path, setups, [LATENCY], turned), "b")

    @pytest.mark.parametrize(("ours", "theirs", "larger", "best"), [
        (True, True, 3, "a"), (None, None, 3, "a"), (True, None, 3, "a"), (True, False, 3, "a"), (None, False, 3, "a"),
        (False, True, 3, None), (False, None, 3, None), (None, True, 3, None), (False, None, 1.5, "b"), (False, True, 1.5, "b")])
    def test_a_scope_that_the_metric_does_not_require_counts_once_one_states_it(
            self, tmp_path: Path, turned: bool, ours: bool | None, theirs: bool | None, larger: float, best: str | None) -> None:
        setups = [_scoped(_setup("a", 0.4, peak_memory=1), ours), _scoped(_setup("b", 0.5, peak_memory=larger), theirs)]
        self._check(_ranked(tmp_path, setups, [MEMORY], turned), best, "peak_memory", SCOPE)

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
        return env._report(evals._write(root, records, metric_definitions=DEFINITIONS, deployment={
            "device": env.DEVICE, "accuracy_metric": "box_map50_95", "constraints": [RECALL],
            "settings": settings[::-1] if turned else settings}))

    @pytest.mark.parametrize(("others", "extra", "values", "best"), [
        (False, {SCOPE: True}, {"latency_p95": 60, "peak_memory": 1}, None),
        (False, {SCOPE: True}, {"latency_p95": 30, "peak_memory": 3}, None),
        (True, {SCOPE: False}, {"latency_p95": 30, "peak_memory": 3}, "b"),
        (False, {SCOPE: True, "device": "server"}, {"latency_p95": 60, "peak_memory": 3}, "b")])
    def test_a_setup_that_is_out_whatever_the_scope_holds_nothing_back(
            self, tmp_path: Path, turned: bool, others: bool, extra: dict, values: dict, best: str | None) -> None:
        """Unmeasured is never met. A failure of another scope may not be one."""
        setups = [_setup("a", 0.4, {SCOPE: others}, latency_p95=45, peak_memory=1),
                  _setup("b", 0.5, {SCOPE: others}, latency_p95=40, peak_memory=1), _setup("c", 0.6, extra, **values)]
        failed = "latency_p95" if values["latency_p95"] > 50 else "peak_memory"
        self._check(_ranked(tmp_path, setups, [LATENCY, MEMORY], turned), best, failed, SCOPE)

    def test_a_limit_failed_in_the_same_way_settles_it(self, tmp_path: Path, turned: bool) -> None:
        third = [*_setup("c", 0.6, {SCOPE: False}, peak_memory=3), env._bench("c-slow", model="c", latency_p95=60)]
        setups = [_setup("a", 0.4, {SCOPE: False}, latency_p95=45, peak_memory=1),
                  _setup("b", 0.5, {SCOPE: False}, latency_p95=40, peak_memory=1), third]
        self._check(_ranked(tmp_path / "both", setups, [LATENCY, MEMORY], turned), "b")
        self._check(_ranked(tmp_path / "latency", setups, [LATENCY], turned), None, "latency_p95", SCOPE)

    def test_settings_that_share_a_record_were_measured_in_one_way(self, tmp_path: Path, turned: bool) -> None:
        """Even when the record leaves open which images were left out."""
        record = env._accuracy("a", 0.4)
        record["conditions"] |= {"iou_threshold": 0.5, "device": env.DEVICE}
        record["metrics"].append({"metric_id": "custom.recall", "raw_value": 0.7})
        other = env._accuracy("z", 0.1) | {"evaluation_id": "z"}
        other["dataset"]["unnamed_classes"] = env.OTHER_HASH
        settings = [env._setting(name, "a", "a") for name in ("one", "two")]
        report = env._report(evals._write(tmp_path, [record, other], metric_definitions=DEFINITIONS, deployment={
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
        setups = [_setup(name, 0.4, {SCOPE: scope}, latency_p95=70) for name, scope in (("a", True), ("b", False))]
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
        assert ("do not require" in text) is bool(named) and all(f"`{name}`" in text for name in named or ())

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

    def test_the_scope_of_a_quality_metric_is_not(self, tmp_path: Path) -> None:
        """It changes no accuracy."""
        records = []
        for name, accuracy, scope in (("a", 0.5, True), ("b", 0.4, False)):
            record = env._accuracy(name, accuracy)
            record["conditions"] |= {SCOPE: scope, "device": env.DEVICE}
            record["metrics"].append({"metric_id": "box_map50", "raw_value": 0.7})
            records.append(record)
        ranking, _ = _rankings(env._report(env._write(tmp_path, records, [env._setting(name, name, name) for name in "ab"],
                                                      constraints=[{"metric_id": "box_map50", "limit": 0.6}])))
        assert ranking["best"] == ["a"] and "differing_conditions" not in ranking

    def _throttled(self, name: str, accuracy: float, throttled: bool | None, **values: float) -> list[dict[str, Any]]:
        """A setup whose records both state it, as a measurement may not state what the accuracy record leaves out."""
        setup = _setup(name, accuracy, {} if throttled is None else {"throttled": throttled}, **values)
        setup[0]["conditions"] |= {"throttled": bool(throttled)}
        return setup

    @pytest.mark.parametrize("turned", [False, True])
    @pytest.mark.parametrize(("ours", "theirs", "slower", "best", "named"), [
        (False, True, 55, "a", ["throttled"]), (False, True, 40, "b", ["throttled"]), (False, None, 55, "a", ["throttled"]),
        (False, False, 55, "a", None)])
    def test_those_of_the_values_held_against_a_limit_count(self, tmp_path: Path, turned: bool, ours: bool, theirs: bool | None,
                                                            slower: float, best: str, named: list[str] | None) -> None:
        setups = [self._throttled("a", 0.4, ours, latency_p95=45), self._throttled("b", 0.5, theirs, latency_p95=slower)]
        report = _ranked(tmp_path, setups, [LATENCY], turned)
        ranking, text = _rankings(report)[0], render_markdown(report)
        assert ranking["best"] == [best] and ranking.get("differing_conditions") == named
        assert ("do not require" in text) is bool(named) and ("`throttled`" in text) is bool(named)

    def test_nothing_else_of_a_setup_that_a_limit_put_out_does(self, tmp_path: Path) -> None:
        """Neither its accuracy nor what it was held to beside that limit decides anything."""
        setups = []
        for name, accuracy, throttled, memory in (("a", 0.4, False, 1), ("b", 0.5, True, 3)):
            setups.append([*self._throttled(name, accuracy, throttled, latency_p95=40),
                           env._bench(f"{name}-memory", model=name, peak_memory=memory)])
        for constraints, best, named in (([LATENCY, MEMORY], "a", None), ([LATENCY], "b", ["throttled"])):
            ranking, _ = _rankings(_ranked(tmp_path / best, setups, constraints))
            assert ranking["best"] == [best] and ranking.get("differing_conditions") == named

    @pytest.mark.parametrize("turned", [False, True])
    @pytest.mark.parametrize(("name", "limit", "values"), [("latency_p95", LATENCY, (45, 55)), ("peak_memory", MEMORY, (1, 3))])
    @pytest.mark.parametrize(("ours", "theirs", "named"), [(True, False, [SCOPE]), (True, True, None), (False, False, None)])
    def test_another_scope_is_named_where_it_does_not_matter(self, tmp_path: Path, turned: bool, name: str, limit: dict, values: tuple,
                                                             ours: bool, theirs: bool, named: list[str] | None) -> None:
        """The values beside each other are still of two kinds."""
        setups = [_scoped(_setup("a", 0.4, **{name: values[0]}), ours), _scoped(_setup("b", 0.5, **{name: values[1]}), theirs)]
        report = _ranked(tmp_path, setups, [limit], turned)
        ranking, text = _rankings(report)[0], render_markdown(report)
        assert ranking["best"] == ["a"] and _apart(ranking) == ([(name, named, True)] if named else [])
        assert ("with and without pre- and post-processing" in text) is bool(named) and "do not require" not in text
        assert ("Every setup meets or misses the limit as it would" in text) is bool(named)

    def test_an_unstated_scope_is_named_too(self, tmp_path: Path) -> None:
        setups = [_scoped(_setup("a", 0.4, peak_memory=1), True), _scoped(_setup("b", 0.5, peak_memory=3), None)]
        assert _apart(_rankings(_ranked(tmp_path, setups, [MEMORY]))[0]) == [("peak_memory", [SCOPE], True)]

    @pytest.mark.parametrize("turned", [False, True])
    @pytest.mark.parametrize(("changed", "named"), [
        ({}, None), ({"package": "other-bench"}, ["evaluator"]), ({"version": "3.0.0"}, ["evaluator"]),
        ({"version": None}, ["evaluator"]), ({"version": "4.20.0.0"}, None)])
    def test_another_benchmark_tool_is_named(self, tmp_path: Path, turned: bool, changed: dict, named: list[str] | None) -> None:
        """Setups of two runtimes may have no tool in common, so it does not hold the ranking back."""
        setups = [_setup("a", 0.4, latency_p95=45), _setup("b", 0.5, latency_p95=55)]
        setups[1][1]["evaluator"] |= changed
        report = _ranked(tmp_path, setups, [LATENCY], turned)
        ranking, text = _rankings(report)[0], render_markdown(report)
        assert ranking["best"] == ["a"] and _apart(ranking) == ([("latency_p95", named, None)] if named else [])
        assert ("benchmark tool" in text) is bool(named) and "do not require" not in text

    def test_settings_that_share_a_measurement_differ_in_nothing(self, tmp_path: Path) -> None:
        own, measured = _scoped(_setup("a", 0.4, peak_memory=1), None)
        measured["evaluator"] = {"package": "bench", "version": None}
        settings = [env._setting(name, "a", measured["evaluation_id"]) for name in ("one", "two")]
        ranking, _ = _rankings(env._report(env._write(tmp_path, [own, measured], settings, constraints=[MEMORY])))
        assert ranking["best"] == ["one", "two"] and "differing_conditions" not in ranking and not _apart(ranking)

    def test_one_evaluation_differs_from_nothing(self) -> None:
        record = evaluation_of(env._accuracy("a", 0.4) | {"conditions": {"nms": 0.7}})
        assert unheld_conditions([record], ()) == unheld_conditions([], ()) == []

    @pytest.mark.parametrize("turned", [False, True])
    @pytest.mark.parametrize(("limit", "fast", "slow", "holds"), [
        (LATENCY, {"latency_p95": 45}, {"latency_p95": 55}, False), (LATENCY, {"latency_p95": 45}, {"latency_p95": 40}, None),
        (STEADY, {"custom.steady": 45}, {"custom.steady": 55}, False)])
    def test_a_verdict_that_the_scope_may_have_decided_is_not_said_to_hold(
            self, tmp_path: Path, turned: bool, limit: dict, fast: dict, slow: dict, holds: bool | None) -> None:
        """The other setup is out by its memory, so the ranking is given without knowing it."""
        setups = []
        for name, accuracy, scope, values, memory in (("a", 0.4, False, fast, 1), ("b", 0.5, True, slow, 3)):
            setups.append([*_setup(name, accuracy, {SCOPE: scope}, **values), _scoped(_setup(name, 0, peak_memory=memory), None)[1] | {
                "evaluation_id": f"{name}-memory"}])
        report = _ranked(tmp_path, setups, [limit, MEMORY], turned)
        ranking, text = _rankings(report)[0], render_markdown(report)
        assert ranking["best"] == ["a"] and _apart(ranking) == ([] if holds is None else [(limit["metric_id"], [SCOPE], holds)])
        assert "Every setup meets or misses" not in text and ("misses another limit" in text) is (holds is not None)

    @pytest.mark.parametrize("turned", [False, True])
    def test_each_limit_is_judged_by_itself(self, tmp_path: Path, turned: bool) -> None:
        """Two limits on one metric: only the setup that is out by its memory leaves the first of them open."""
        setups = []
        for name, accuracy, scope, latency, memory in (("a", 0.4, False, 45, 1), ("b", 0.5, True, 55, 3), ("c", 0.3, True, 40, 1)):
            setups.append([*_setup(name, accuracy, {SCOPE: scope}, latency_p95=latency), _scoped(_setup(name, 0, peak_memory=memory), None)[1] | {
                "evaluation_id": f"{name}-memory"}])
        report = _ranked(tmp_path, setups, [LATENCY, MEMORY, {**LATENCY, "limit": 60}], turned)
        ranking, text = _rankings(report)[0], render_markdown(report)
        assert ranking["best"] == ["a"] and [entry["setting_id"] for entry in ranking["ranked"]] == ["a", "c"]
        assert ranking["measured_apart"] == [
            {"metric_id": "latency_p95", "limit": limit, "differs_in": [SCOPE], "verdicts_hold": holds} for limit, holds in ((50, False), (60, True))]
        rows = [row for row in text.splitlines() if "pre- and post-processing" in row]
        assert ["latency_p95 ≤ 50 ms" in rows[0], "latency_p95 ≤ 60 ms" in rows[1]] == [True, True]
        assert "misses another limit" in rows[0] and "Every setup" in rows[1] and len(rows) == 2

    @pytest.mark.parametrize("name", ["evaluator", "differs_in", "scope"])
    def test_a_condition_may_have_any_name(self, tmp_path: Path, name: str) -> None:
        """One named evaluator had been reported as another benchmark tool."""
        ranking, text = self._measured(tmp_path, {name: "one"}, {name: "other"})
        assert ranking["differing_conditions"] == [name] and "measured_apart" not in ranking
        assert "do not require" in text and f"`{name}`" in text and "benchmark tool" not in text

    def test_a_condition_named_evaluator_beside_another_tool(self, tmp_path: Path) -> None:
        setups = [_setup("a", 0.5, latency_p95=45), _setup("b", 0.4, latency_p95=45)]
        setups[0][0]["conditions"]["evaluator"] = "panel one"
        setups[1][1]["evaluator"] = {"package": "other-bench", "version": "1.0.0"}
        report = _ranked(tmp_path, setups, [LATENCY])
        ranking, text = _rankings(report)[0], render_markdown(report)
        assert ranking["differing_conditions"] == ["evaluator"] and _apart(ranking) == [("latency_p95", ["evaluator"], None)]
        assert "do not require" in text and "benchmark tools" in text

    def test_the_evaluator_of_a_quality_value_is_no_benchmark_tool(self, tmp_path: Path) -> None:
        """Setups scored by two evaluators are not judged by one quality limit, unless one of them is out by its memory."""
        setups = []
        for name, accuracy, recall, version, memory in (("a", 0.4, 0.65, "8.3.40", 1), ("b", 0.5, 0.55, "8.4.200", 3)):
            own = env._accuracy(name, accuracy, evaluator={"package": "ultralytics", "version": version})
            own["conditions"] |= {"iou_threshold": 0.5, "device": env.DEVICE}
            own["metrics"].append({"metric_id": "custom.recall", "raw_value": recall})
            setups.append((own, env._bench(f"{name}-hw", model=name, peak_memory=memory)))
        for constraints, best in (([RECALL, MEMORY], ["a"]), ([RECALL], None)):
            settings = [env._setting(name, name, name, f"{name}-hw") for name in "ab"]
            ranking, _ = _rankings(env._report(evals._write(tmp_path, [*setups[0], *setups[1]], metric_definitions=DEFINITIONS, deployment={
                "device": env.DEVICE, "accuracy_metric": "box_map50_95", "constraints": constraints, "settings": settings})))
            assert ranking.get("best") == best and not _apart(ranking)
