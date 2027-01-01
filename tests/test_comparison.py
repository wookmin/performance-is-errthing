"""The comparison package: which conditions of two evaluations agree, differ, or are not known, for the purpose that asks."""

from __future__ import annotations

import copy
import itertools
from dataclasses import replace
from typing import Any

import pytest
from comparison import (
    Context,
    Decision,
    Evaluation,
    Issue,
    Kind,
    Purpose,
    Side,
    Status,
    check_group,
    check_series,
    check_together,
    compare_conditions,
    decide,
    evaluation_of,
    series_key,
    setup_key,
)
from evaluation_conditions import LabelIds
from evaluation_splits import CurrentSplit, EvaluationSplit, LabelFile, left_out_hashes, scored_labels

HASH, OTHER = "sha256:" + "a" * 64, "sha256:" + "b" * 64
SYMMETRIC = [Purpose.BASELINE, Purpose.THROUGHPUT_BASELINE, Purpose.TRAIN_VAL, Purpose.SCALING_RUNS, Purpose.QUALITY_LINK,
             Purpose.QUALITY_GROUP, Purpose.RUNTIME_GROUP, Purpose.MEASURED_RANK, Purpose.SATURATION_RANK]


def _record(**changes: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "evaluation_id": "e", "model": {"id": "m", "version": "v1", "checkpoint": {"name": "best.pt", "sha256": HASH}},
        "task": "detection", "split": "val", "dataset": {"id": "d", "split_hash": HASH}, "training_run": "r",
        "step": {"value": 5, "unit": "epoch"}, "evaluator": {"package": "p", "version": "1.4.2"},
        "conditions": {"input_size": 320, "device": "board", "batch_size": 1, "precision": "int8", "includes_pre_post": True},
        "metrics": [{"metric_id": "box_map50_95", "raw_value": 0.5}], "source": {"kind": "USER_DECLARED"}}
    for name, value in changes.items():
        record[name] = {**record[name], **value} if isinstance(record.get(name), dict) and isinstance(value, dict) else value
    return record


def _without(record: dict[str, Any], group: str, name: str) -> dict[str, Any]:
    return {**record, group: {k: v for k, v in record[group].items() if k != name}}


def _compared(left: dict, right: dict, purpose: Purpose, **context: Any) -> Decision:
    return compare_conditions(evaluation_of(left), evaluation_of(right), purpose=purpose, context=Context(**context))


def _codes(decision: Decision) -> list[tuple[str, str]]:
    return [(issue.code, issue.field) for issue in decision.issues]


class TestDecision:
    MISSING = Issue("split_hash_unknown", "dataset.split_hash", Kind.MISSING, Side.LEFT)
    DIFFERS = Issue("condition_differs", "conditions.z", Kind.MISMATCH, Side.BOTH)
    PACKAGE = Issue("package_differs", "evaluator.package", Kind.MISMATCH, Side.BOTH)

    def test_no_reason_is_the_same(self) -> None:
        assert decide([]) == Decision(Status.SAME_CONDITIONS, ())

    def test_what_is_missing_alone_is_partial(self) -> None:
        assert decide([self.MISSING]).status is Status.PARTIAL
        assert decide([replace(self.MISSING, kind=Kind.UNCERTAIN)]).status is Status.PARTIAL

    def test_a_mismatch_decides_and_keeps_the_rest(self) -> None:
        for given in itertools.permutations((self.MISSING, self.DIFFERS, self.PACKAGE, self.DIFFERS)):
            assert decide(given) == Decision(Status.NOT_COMPARABLE, (self.PACKAGE, self.DIFFERS, self.MISSING))


class TestReading:
    def test_the_record_is_not_changed(self) -> None:
        record = _record(conditions={"classes": "2, 0", "single_cls": "false"})
        before = copy.deepcopy(record)
        found = evaluation_of(record)
        assert found.conditions["classes"] == (0, 2) and found.conditions["single_cls"] is False
        for purpose in Purpose:
            _compared(record, record, purpose, required=("input_size",))
        assert record == before

    def test_the_step_is_read_from_the_record_or_its_metrics(self) -> None:
        step = {"value": 5, "unit": "iteration"}
        by_metric = _record(step=None, metrics=[{"metric_id": "x", "raw_value": 1, "step": step}])
        assert evaluation_of(by_metric).model.step == evaluation_of(_record(step=step)).model.step == ("iteration", 5)
        assert evaluation_of(_record(step=None)).model.step is None

    def test_a_baseline_has_no_model_or_split_name(self) -> None:
        baseline = {k: v for k, v in _record().items() if k in ("evaluator", "dataset", "conditions", "source")}
        found = evaluation_of(baseline)
        assert (found.model.id, found.split_name) == (None, None)


# A train and a val record are of other images by design, and the speed of a setup does not depend on them.
SAME_IMAGES = {Purpose.BASELINE, Purpose.SCALING_RUNS, Purpose.OBSERVED_ON_CURVE, Purpose.QUALITY_LINK, Purpose.MEASURED_RANK,
               Purpose.SATURATION_RANK}
READS_REQUIRED = {Purpose.BASELINE, Purpose.THROUGHPUT_BASELINE, Purpose.TRAIN_VAL, Purpose.QUALITY_LINK, Purpose.RUNTIME_LINK,
                  Purpose.MEASURED_RANK}


class TestEveryPurpose:
    @pytest.mark.parametrize("purpose", list(Purpose))
    def test_one_record_agrees_with_itself(self, purpose: Purpose) -> None:
        context = {"required": ("input_size",), "device": "board"}
        assert _compared(_record(), _record(), purpose, **context).status is Status.SAME_CONDITIONS

    @pytest.mark.parametrize("purpose", SYMMETRIC)
    @pytest.mark.parametrize("change", [
        {"conditions": {"input_size": 640}}, {"evaluator": {"version": None}}, {"evaluator": {"package": "q"}},
        {"dataset": {"split_hash": None}}, {"dataset": {"split_hash": OTHER}}, {"dataset": {"subset": "day"}},
        {"conditions": {"classes": 0}}, {"step": {"value": 6}}, {"conditions": {"batch_size": 8}}])
    def test_the_sides_may_be_exchanged(self, purpose: Purpose, change: dict) -> None:
        turned = {Side.LEFT: Side.RIGHT, Side.RIGHT: Side.LEFT}
        one = _compared(_record(), _record(**change), purpose, required=("input_size",), device="board")
        two = _compared(_record(**change), _record(), purpose, required=("input_size",), device="board")
        assert one.status is two.status
        assert {replace(i, side=turned.get(i.side, i.side)) for i in one.issues} == set(two.issues)

    @pytest.mark.parametrize("purpose", list(Purpose))
    def test_images_left_out(self, purpose: Purpose) -> None:
        def codes(first: str | None, second: str | None, **context: Any) -> set[str]:
            left, right = (replace(evaluation_of(_record()), split=EvaluationSplit(HASH, unnamed, False))
                           for unnamed in (first, second))
            return {issue.code for issue in compare_conditions(left, right, purpose=purpose, context=Context(**context)).issues}

        counts = purpose in SAME_IMAGES
        assert ("unnamed_differs" in codes("none", OTHER)) is counts
        assert ("unnamed_unrecorded" in codes(None, OTHER)) is counts
        assert ("unnamed_unrecorded" in codes(None, None, left_out=frozenset({HASH}))) is counts
        assert not {"unnamed_differs", "unnamed_unrecorded"} & codes(OTHER, OTHER)

    @pytest.mark.parametrize("purpose", list(Purpose))
    def test_what_the_metric_requires(self, purpose: Purpose) -> None:
        def found(first: dict, second: dict) -> set[str]:
            left, right = (evaluation_of(_record(conditions=conditions)) for conditions in (first, second))
            context = Context(required=("single_cls", "iou_threshold"))
            return {i.field for i in compare_conditions(left, right, purpose=purpose, context=context).issues}

        stated = {"single_cls": False, "iou_threshold": 0.5}
        names = {"conditions.single_cls", "conditions.iou_threshold"} if purpose in READS_REQUIRED else set()
        assert names <= found({}, stated) and names <= found({}, {})
        assert ("conditions.iou_threshold" in found(stated, {**stated, "iou_threshold": 0.75})) is bool(names)
        assert not {"conditions.single_cls", "conditions.iou_threshold"} & found(stated, stated)


class TestBaseline:
    @pytest.mark.parametrize(("change", "status", "code"), [
        ({"evaluator": {"package": "q"}}, Status.NOT_COMPARABLE, "package_differs"),
        ({"evaluator": {"version": "1.4.3"}}, Status.PARTIAL, "version_differs"),
        ({"evaluator": {"version": None}}, Status.PARTIAL, "version_unknown"),
        ({"dataset": {"split_hash": OTHER}}, Status.NOT_COMPARABLE, "split_hash_differs"),
        ({"dataset": {"split_hash": None}}, Status.PARTIAL, "split_hash_unknown"),
        ({"dataset": {"subset": "day"}}, Status.NOT_COMPARABLE, "subset_differs"),
        ({"conditions": {"input_size": 640}}, Status.NOT_COMPARABLE, "condition_differs"),
        ({"conditions": {"threshold": 0.5}}, Status.PARTIAL, "condition_undeclared"),
        ({"evaluator": {"version": "1.4.2.0"}}, Status.SAME_CONDITIONS, None),
        ({"conditions": {"single_cls": False}}, Status.SAME_CONDITIONS, None),
        ({"model": {"id": "other"}, "training_run": "other", "step": {"value": 9}}, Status.SAME_CONDITIONS, None)])
    def test_what_must_agree(self, change: dict, status: Status, code: str | None) -> None:
        found = _compared(_record(), _record(**change), Purpose.BASELINE, required=("input_size",))
        assert found.status is status
        assert [issue.code for issue in found.issues] == ([code] if code else [])

    def test_a_required_condition_that_neither_side_declares_is_missing(self) -> None:
        bare = _without(_record(), "conditions", "input_size")
        [issue] = _compared(bare, bare, Purpose.BASELINE, required=("input_size",)).issues
        assert (issue.code, issue.field, issue.side) == ("condition_undeclared", "conditions.input_size", Side.BOTH)

    def test_the_side_that_lacks_a_value_is_named(self) -> None:
        for bare, full, side in ((0, 1, Side.LEFT), (1, 0, Side.RIGHT)):
            pair = [_record(), _record(conditions={"threshold": 0.5})]
            [issue] = _compared(pair[bare], pair[full], Purpose.BASELINE).issues
            assert issue.side is side

    def test_sizes_that_may_be_several_need_one_in_common(self) -> None:
        sizes = [replace(evaluation_of(_record()), conditions={"input_size": frozenset(s)}) for s in ((620, 640), (640,), (320,))]
        assert compare_conditions(sizes[0], sizes[1], purpose=Purpose.BASELINE).status is Status.SAME_CONDITIONS
        assert compare_conditions(sizes[0], sizes[2], purpose=Purpose.BASELINE).status is Status.NOT_COMPARABLE

    def test_what_an_adapter_could_not_settle_is_not_compared(self) -> None:
        left, right = evaluation_of(_record(conditions={"classes": 0})), evaluation_of(_record(conditions={"classes": 1}))
        open_ended = replace(left, unsettled=frozenset({"conditions.classes", "dataset.split_hash"}))
        found = compare_conditions(open_ended, right, purpose=Purpose.BASELINE)
        assert found.status is Status.PARTIAL
        assert _codes(found) == [("unsettled", "dataset.split_hash"), ("unsettled", "conditions.classes")]


class TestFilters:
    """A filter against every class, by what is known of the labels."""

    EXACT = LabelIds(frozenset({0, 1}), frozenset({0, 1}))

    @staticmethod
    def _filtered(classes: tuple[int, ...] | None, labels: LabelIds) -> Evaluation:
        return replace(evaluation_of(_record(conditions={"single_cls": False})), labels=labels).with_conditions(classes=classes)

    @pytest.mark.parametrize(("classes", "labels", "status"), [
        ((0, 1), EXACT, Status.SAME_CONDITIONS), ((0, 1, 2), EXACT, Status.SAME_CONDITIONS), ((0,), EXACT, Status.NOT_COMPARABLE),
        ((0, 1), LabelIds(), Status.PARTIAL), ((0, 1), LabelIds(frozenset(), frozenset({0, 1})), Status.SAME_CONDITIONS),
        ((0,), LabelIds(frozenset(), frozenset({0, 1})), Status.PARTIAL),
        ((0,), LabelIds(frozenset({1}), None), Status.NOT_COMPARABLE), ((0,), LabelIds(frozenset(), frozenset()), Status.PARTIAL)])
    def test_it_is_every_class_only_when_it_is_known_to_keep_every_label(self, classes: tuple, labels: LabelIds,
                                                                         status: Status) -> None:
        every, some = self._filtered(None, LabelIds()), self._filtered(classes, labels)
        for left, right in ((every, some), (some, every)):
            found = compare_conditions(left, right, purpose=Purpose.BASELINE)
            assert found.status is status
            assert status is not Status.PARTIAL or _codes(found) == [("filter_scope_unknown", "conditions.classes")]

    def test_equal_filters_need_no_labels_and_other_ones_differ_without_them(self) -> None:
        zero, one = self._filtered((0,), LabelIds()), self._filtered((1,), LabelIds())
        assert compare_conditions(zero, zero, purpose=Purpose.BASELINE).status is Status.SAME_CONDITIONS
        assert compare_conditions(zero, one, purpose=Purpose.BASELINE).status is Status.NOT_COMPARABLE

    def test_filters_that_both_keep_every_label_agree(self) -> None:
        first, second = self._filtered((0, 1), self.EXACT), self._filtered((0, 1, 2), self.EXACT)
        assert compare_conditions(first, second, purpose=Purpose.BASELINE).status is Status.SAME_CONDITIONS


class TestScoredLabels:
    """Which labels an evaluation used, from its record and the files as they are now."""

    FILES = frozenset(map(LabelFile, map(frozenset, ({0.0}, {1.0}, {0.0, 3.0}))))
    NOW = CurrentSplit(HASH, OTHER, FILES, 1)
    ALL = frozenset({0.0, 1.0, 3.0})

    @staticmethod
    def _accepts(limit: float | None, otherwise: bool | None = False) -> Any:
        return lambda file, count, merged: limit is None or count is None or max(file.class_ids) <= limit or otherwise

    @pytest.mark.parametrize(("split", "accepts", "at_least", "at_most"), [
        (EvaluationSplit(OTHER, "none", False), (None,), set(), None),
        (EvaluationSplit(None, None, False), (None,), set(), None),
        (EvaluationSplit(HASH, "none", False), (0,), ALL, ALL),
        (EvaluationSplit(HASH, None, False), (None,), set(), ALL),
        (EvaluationSplit(HASH, "sha256:" + "c" * 64, False), (None,), set(), ALL),
        (EvaluationSplit(HASH, OTHER, False), (0,), {0.0}, {0.0}),
        (EvaluationSplit(HASH, OTHER, False), (1,), {0.0, 1.0}, {0.0, 1.0}),
        (EvaluationSplit(HASH, OTHER, False), (0, None), {0.0}, ALL),
        (EvaluationSplit(HASH, None, True), (None,), ALL, ALL),
        (EvaluationSplit(HASH, None, True), (0,), {0.0}, {0.0})])
    def test_they_are_bounded_by_what_was_recorded(self, split: EvaluationSplit, accepts: tuple, at_least: set,
                                                   at_most: set | None) -> None:
        found = scored_labels(split, self.NOW, self._accepts(*accepts))
        assert found == LabelIds(frozenset(at_least), None if at_most is None else frozenset(at_most))

    def test_without_the_files_nothing_is_known(self) -> None:
        assert scored_labels(EvaluationSplit(HASH, "none", False), None, self._accepts(None)) == LabelIds()


class TestTrainVal:
    @pytest.mark.parametrize(("change", "code"), [
        ({"model": {"checkpoint": None}}, "checkpoint_unknown"), ({"model": {"checkpoint": {"name": "last.pt"}}}, "checkpoint_differs"),
        ({"model": {"checkpoint": {"name": "best.pt"}}}, "checkpoint_hash_unknown"),
        ({"model": {"checkpoint": {"name": "best.pt", "sha256": OTHER}}}, "checkpoint_hash_differs"),
        ({"model": {"version": "v2"}}, "model_version_differs"), ({"step": {"value": 6}}, "step_differs"),
        ({"step": {"unit": "iteration"}}, "step_differs"), ({"evaluator": {"version": "1.5.0"}}, "version_differs"),
        ({"dataset": {"id": "other"}}, "dataset_differs"), ({"conditions": {"input_size": 640}}, "condition_differs")])
    def test_both_evaluate_one_checkpoint_in_one_way(self, change: dict, code: str) -> None:
        found = _compared(_record(split="train"), _record(**change), Purpose.TRAIN_VAL, required=("input_size",))
        assert found.status is not Status.SAME_CONDITIONS and found.issues[0].code == code

    def test_their_splits_are_not_compared(self) -> None:
        train = _record(split="train", dataset={"split_hash": OTHER, "subset": "first 1000"})
        assert _compared(train, _record(), Purpose.TRAIN_VAL).status is Status.SAME_CONDITIONS
        two_subsets = _compared(train, _record(dataset={"subset": "day"}), Purpose.TRAIN_VAL)
        assert _codes(two_subsets) == [("subset_differs", "dataset.subset")]

    def test_a_name_needs_its_run_and_step(self) -> None:
        named = _record(model={"checkpoint": {"name": "best.pt"}})
        named["model"]["checkpoint"] = {"name": "best.pt"}
        assert _compared(named, named, Purpose.TRAIN_VAL).status is Status.SAME_CONDITIONS
        for change, code in (({"training_run": None}, "training_run_unknown"), ({"step": None}, "step_unknown")):
            bare = {**named, **change}
            assert _compared(bare, bare, Purpose.TRAIN_VAL).issues[0].code == code
        assert _compared(named, {**named, "training_run": "s"}, Purpose.TRAIN_VAL).issues[0].code == "training_run_differs"


class TestSeries:
    @pytest.mark.parametrize("change", [
        {"model": {"id": "n"}}, {"model": {"version": "v2"}}, {"task": "other"}, {"split": "test"}, {"training_run": "s"},
        {"dataset": {"id": "e"}}, {"dataset": {"split_hash": OTHER}}, {"dataset": {"subset": "day"}},
        {"dataset": {"unnamed_classes": OTHER}}, {"evaluator": {"package": "q"}}, {"evaluator": {"version": "1.5.0"}},
        {"conditions": {"input_size": 640}}, {"step": {"unit": "iteration"}}])
    def test_another_setup_is_another_series(self, change: dict) -> None:
        assert series_key(evaluation_of(_record()), "x") != series_key(evaluation_of(_record(**change)), "x")

    @pytest.mark.parametrize("change", [
        {"step": {"value": 9}}, {"model": {"checkpoint": None}}, {"dataset": {"subset": None}}, {"dataset": {"unnamed_classes": "none"}},
        {"evaluator": {"version": "1.4.2.0"}}, {"conditions": {"single_cls": False}}])
    def test_another_point_or_another_form_is_the_same_series(self, change: dict) -> None:
        first, second = evaluation_of(_record()), evaluation_of(_record(**change))
        assert series_key(first, "x") == series_key(second, "x") and setup_key(first) == setup_key(second)

    def test_the_metric_belongs_to_the_series_and_not_to_the_setup(self) -> None:
        found = evaluation_of(_record())
        assert series_key(found, "x") != series_key(found, "y")

    @pytest.mark.parametrize(("change", "code"), [
        ({"training_run": None}, "training_run_unknown"), ({"evaluator": {"version": None}}, "version_unknown"),
        ({"dataset": {"split_hash": None}}, "split_hash_unknown")])
    def test_equal_gaps_in_the_records_are_no_evidence(self, change: dict, code: str) -> None:
        member = evaluation_of(_record(**change))
        assert _codes(check_series([member, member], required=("input_size",)))[0][0] == code

    def test_one_log_file_stands_for_all_but_the_run(self) -> None:
        log = {"kind": "FILE", "path": "log.json"}
        bare = _without(_record(source=log, evaluator={"version": None}, dataset={"split_hash": None}), "conditions", "input_size")
        member = evaluation_of(bare)
        assert check_series([member, member], required=("input_size",)).status is Status.SAME_CONDITIONS
        other = evaluation_of({**bare, "source": {**log, "path": "other.json"}})
        assert len(check_series([member, other], required=("input_size",)).issues) == 3
        runless = evaluation_of({**bare, "training_run": None})
        assert _codes(check_series([runless], required=())) == [("training_run_unknown", "model.training_run")]

    def test_a_member_that_does_not_say_what_was_left_out_holds_the_series(self) -> None:
        member, telling = evaluation_of(_record()), evaluation_of(_record(dataset={"unnamed_classes": OTHER}))
        left_out = left_out_hashes([member.split, telling.split])
        assert check_series([member], required=()).status is Status.SAME_CONDITIONS
        assert _codes(check_series([member], required=(), left_out=left_out)) == [
            ("unnamed_unrecorded", "dataset.unnamed_classes")]
        assert check_series([telling], required=(), left_out=left_out).status is Status.SAME_CONDITIONS


class TestRuntimeLink:
    def _linked(self, measured: dict, accuracy: dict, purpose: Purpose = Purpose.RUNTIME_LINK) -> list[str]:
        found = _compared(measured, accuracy, purpose, required=("input_size",), device="board",
                          measured_required=("batch_size", "precision"))
        return [issue.code for issue in found.issues]

    def test_a_benchmark_may_state_less_and_use_another_evaluator_and_split(self) -> None:
        accuracy = _record(conditions={"threshold": 0.5, "device": "server", "batch_size": 32})
        bench = _record(evaluator={"package": "q", "version": None}, split="test", dataset={"split_hash": None}, step=None)
        assert self._linked(bench, accuracy) == []
        assert set(self._linked(bench, accuracy, Purpose.QUALITY_LINK)) == {
            "package_differs", "split_differs", "condition_undeclared", "version_unknown", "split_hash_unknown"}

    def test_it_may_not_state_what_the_accuracy_record_does_not(self) -> None:
        bare = _without(_record(), "conditions", "precision")
        assert self._linked(_record(), bare) == ["condition_undeclared"]
        assert self._linked(bare, _record()) == ["required_undeclared"]

    @pytest.mark.parametrize(("change", "code"), [
        ({"conditions": {"device": "server"}}, "device_differs"), ({"model": {"id": "n"}}, "model_differs"),
        ({"model": {"version": "v2"}}, "model_version_differs"), ({"conditions": {"precision": "fp32"}}, "condition_differs"),
        ({"conditions": {"classes": 0}}, "filter_scope_unknown")])
    def test_it_describes_the_same_setup_on_the_deployment_device(self, change: dict, code: str) -> None:
        assert self._linked(_record(**change), _record()) == [code]

    @pytest.mark.parametrize(("change", "codes"), [
        ({"step": {"value": 6}}, ["step_differs"]), ({"training_run": "s"}, ["training_run_differs"]),
        ({"step": None, "training_run": None}, []), ({"model": {"checkpoint": {"name": "best.hef", "sha256": OTHER}}}, [])])
    def test_a_quality_value_is_of_the_same_weights_however_they_were_exported(self, change: dict, codes: list[str]) -> None:
        assert self._linked(_record(**change), _record(), Purpose.QUALITY_LINK) == codes


class TestRuntimeGroup:
    @staticmethod
    def _group(*conditions: dict) -> dict[int, int]:
        members = [evaluation_of({**_record(), "conditions": c}) for c in conditions]
        return {index: other for index, (other, _) in check_together(members, Purpose.RUNTIME_GROUP).items()}

    @pytest.mark.parametrize(("first", "second", "differ"), [
        ({"batch_size": 8}, {"batch_size": 1}, True), ({"precision": "fp32"}, {"precision": "int8"}, True),
        ({"includes_pre_post": False}, {"includes_pre_post": True}, True), ({"input_size": 320}, {"input_size": 640}, True),
        ({"batch_size": 1}, {"batch_size": 1.0}, False), ({"batch_size": 1}, {}, False), ({"note": 1}, {"note": 2}, False)])
    def test_measurements_of_one_configuration(self, first: dict, second: dict, differ: bool) -> None:
        assert self._group(first, second) == ({0: 1, 1: 0} if differ else {})

    @pytest.mark.parametrize("order", list(itertools.permutations(({"batch_size": 8}, {}, {"batch_size": 1}))))
    def test_one_that_says_nothing_does_not_join_two_that_differ(self, order: tuple[dict, ...]) -> None:
        found = self._group(*order)
        assert {bool(order[i]) for i in found} == {True} and len(found) == 2


class TestGroups:
    def test_candidates_need_one_known_evaluation(self) -> None:
        def status(*changes: dict, **context: Any) -> Status:
            return check_group([evaluation_of(_record(**c)) for c in changes], Purpose.MEASURED_RANK, Context(**context)).status

        assert status({}, {"model": {"id": "n"}, "conditions": {"input_size": 640, "precision": "fp32"}}) is Status.SAME_CONDITIONS
        assert status({"evaluator": {"version": None}}) is status({"dataset": {"split_hash": None}}) is Status.PARTIAL
        assert status({}, {}, {"dataset": {"subset": "day"}}) is Status.NOT_COMPARABLE
        assert status({}, {"conditions": {"box_type": "oriented"}}) is Status.NOT_COMPARABLE
        assert status({}, {"conditions": {"box_type": "axis_aligned"}}) is Status.SAME_CONDITIONS
        shown = {"left_out": frozenset({HASH})}
        assert status({}, **shown) is Status.SAME_CONDITIONS and status({}, {}, **shown) is Status.PARTIAL

    def test_runs_are_compared_with_each_other_and_not_only_with_the_first(self) -> None:
        """Equal filters agree, and one that keeps every label agrees with none, so both can agree with the first alone."""
        def run(classes: tuple[int, ...] | None, ids: set[float]) -> Evaluation:
            return replace(evaluation_of(_record()), labels=LabelIds(frozenset(ids), frozenset(ids))).with_conditions(classes=classes)

        small, large, every = run((0,), {0.0}), run((0,), {0.0, 1.0}), run(None, {0.0, 1.0})
        for pair in ((small, large), (small, every)):
            assert check_group(pair, Purpose.SCALING_RUNS).status is Status.SAME_CONDITIONS
        for order in itertools.permutations((small, large, every)):
            assert check_group(order, Purpose.SCALING_RUNS).status is Status.NOT_COMPARABLE

    def test_a_number_of_classes_is_compared_when_both_are_known(self) -> None:
        one, two, unknown = (replace(evaluation_of(_record()), class_count=count) for count in (1, 2, None))
        assert _codes(check_group([one, two], Purpose.SCALING_RUNS)) == [("class_count_differs", "dataset.class_count")]
        assert check_group([one, unknown], Purpose.SCALING_RUNS).status is Status.SAME_CONDITIONS


    @pytest.mark.parametrize(("first", "second", "codes"), [
        ((None, False), ((2, 2), True), ["keypoints_differ"]), (((2, 2), True), ((4, 2), True), ["keypoints_differ"]),
        ((None, False), ((2, 2), False), []), (((2, 2), True), ((2, 2), False), [])])
    def test_declared_keypoints_count_where_a_label_is_read_by_them(self, first: tuple, second: tuple, codes: list) -> None:
        runs = [replace(evaluation_of(_record()), keypoints=shape, keypoints_read=read) for shape, read in (first, second)]
        for purpose in (Purpose.SCALING_RUNS, Purpose.SATURATION_RANK):
            assert [code for code, _ in _codes(check_group(runs, purpose))] == codes


class TestOnACurve:
    def _issues(self, unnamed: str | None, merged: bool, recorded: str | None, now: str | None) -> list[tuple[str, Kind]]:
        left = replace(evaluation_of(_record()), split=EvaluationSplit(HASH, unnamed, merged))
        right = replace(evaluation_of(_record()), split=EvaluationSplit(HASH, recorded, merged), unnamed_now=now)
        found = compare_conditions(left, right, purpose=Purpose.OBSERVED_ON_CURVE)
        return [(issue.code, issue.kind) for issue in found.issues]

    DIFFERS, OPEN = ("unnamed_differs", Kind.UNCERTAIN), ("unnamed_unrecorded", Kind.MISSING)

    @pytest.mark.parametrize(("unnamed", "merged", "now", "issues"), [
        ("none", False, "none", []), (None, False, "none", []), (None, False, None, []), ("none", False, None, []),
        (OTHER, False, OTHER, []), (OTHER, False, "none", [DIFFERS]), (OTHER, False, None, [OPEN]),
        ("none", False, OTHER, [DIFFERS]), (None, False, OTHER, [OPEN]), (OTHER, True, "none", [])])
    def test_the_images_left_out_are_those_the_runs_files_show(self, unnamed: str | None, merged: bool, now: str | None,
                                                               issues: list[tuple[str, Kind]]) -> None:
        assert self._issues(unnamed, merged, None, now) == issues

    @pytest.mark.parametrize("now", [None, "none", OTHER])
    def test_a_record_of_the_run_comes_before_its_files(self, now: str | None) -> None:
        assert self._issues(OTHER, False, OTHER, now) == []
        assert self._issues("none", False, OTHER, now) == [("unnamed_differs", Kind.MISMATCH)]

    def test_a_record_of_the_split_can_show_it_too(self) -> None:
        run = evaluation_of(_record())
        found = compare_conditions(run, run, purpose=Purpose.OBSERVED_ON_CURVE, context=Context(left_out=frozenset({HASH})))
        assert [(i.code, i.side) for i in found.issues] == [("unnamed_unrecorded", Side.LEFT), ("unnamed_unrecorded", Side.RIGHT)]

    def test_its_own_split_and_evaluator_are_needed(self) -> None:
        bare = replace(evaluation_of(_record(evaluator={"version": None})), split=EvaluationSplit(None, None, False))
        found = compare_conditions(bare, evaluation_of(_record()), purpose=Purpose.OBSERVED_ON_CURVE)
        assert [(i.code, i.side) for i in found.issues] == [("version_unknown", Side.LEFT), ("split_hash_unknown", Side.LEFT)]

    @pytest.mark.parametrize(("conditions", "code"), [
        ({}, None), ({"input_size": 640}, "condition_differs"), ({"box_type": "oriented"}, "condition_differs"),
        ({"classes": 0}, "filter_scope_unknown"), ({"single_cls": True}, "condition_differs")])
    def test_a_curve_belongs_to_the_setup_of_its_accuracy_record(self, conditions: dict, code: str | None) -> None:
        curve = replace(evaluation_of(_record(dataset={"split_hash": OTHER}, evaluator={"package": "q"})),
                        conditions={"input_size": frozenset({310, 320}), "box_type": "axis_aligned", "classes": None,
                                    "single_cls": False})
        found = compare_conditions(evaluation_of(_record(conditions=conditions)), curve, purpose=Purpose.CURVE_LINK)
        assert [issue.code for issue in found.issues] == ([code] if code else [])
