"""Whether two evaluations used the same evaluator, images, classes, and conditions."""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping
from dataclasses import replace
from typing import Any

from common import evaluator_key
from evaluation_conditions import read_condition, says_nothing
from evaluation_splits import EvaluationSplit, evaluation_split, leaves_open, left_out_hashes, unnamed_differ

from .model import record_step, unknown_sides
from .types import Evaluation, Issue, Kind, Model, Side

DEFAULT_BOX_TYPE = "axis_aligned"
# What a record without one of these conditions says: axis-aligned boxes, and every class as it is.
UNSTATED = {"box_type": DEFAULT_BOX_TYPE, "classes": None, "single_cls": False}


def split_of(record: Mapping[str, Any]) -> EvaluationSplit:
    """The split of an evaluation record or baseline."""
    merged = read_condition("single_cls", record.get("conditions", {}).get("single_cls", False)) is True
    return evaluation_split(record["dataset"], merged)


def evaluation_of(record: dict[str, Any]) -> Evaluation:
    """An evaluation record or baseline of evaluations.json."""
    model, step, source = record.get("model") or {}, record_step(record), record.get("source")
    return Evaluation(
        evaluator=(record["evaluator"]["package"], record["evaluator"]["version"]),
        split=split_of(record),
        conditions={name: read_condition(name, value) for name, value in record.get("conditions", {}).items()},
        model=Model(model.get("id"), model.get("version"), record.get("training_run"), model.get("checkpoint"),
                    (step["unit"], step["value"]) if step else None),
        task=record.get("task"), split_name=record.get("split"), dataset_id=record["dataset"].get("id"),
        source=(source["kind"], source.get("path")) if source else None)


def stated(evaluation: Evaluation) -> Evaluation:
    """The evaluation with the conditions that leaving them out states."""
    return replace(evaluation, conditions={**UNSTATED, **evaluation.conditions})


def evaluator_issues(left: Evaluation, right: Evaluation, other_version: Kind = Kind.MISMATCH) -> Iterator[Issue]:
    (package, version), (other_package, others) = left.evaluator, right.evaluator
    if package != other_package:
        yield Issue("package_differs", "evaluator.package", Kind.MISMATCH)
    yield from (Issue("version_unknown", "evaluator.version", Kind.MISSING, side) for side in unknown_sides(version, others))
    if package == other_package and None not in (version, others) and (
            evaluator_key(package, version) != evaluator_key(other_package, others)):
        yield Issue("version_differs", "evaluator.version", other_version)


def hash_issues(left: Evaluation, right: Evaluation) -> Iterator[Issue]:
    mine, theirs = left.split.split_hash, right.split.split_hash
    if None not in (mine, theirs) and mine != theirs:
        yield Issue("split_hash_differs", "dataset.split_hash", Kind.MISMATCH)
    yield from (Issue("split_hash_unknown", "dataset.split_hash", Kind.MISSING, side) for side in unknown_sides(mine, theirs))
    yield from (Issue("unsettled", "dataset.split_hash", Kind.UNCERTAIN, side)
                for side, evaluation in ((Side.LEFT, left), (Side.RIGHT, right)) if "dataset.split_hash" in evaluation.unsettled)


def image_issues(left: Evaluation, right: Evaluation, left_out: frozenset[str]) -> Iterator[Issue]:
    """Whether two evaluations covered the same images: one split, one subset of it, and the same images left out. left_out
    holds the split hashes that anything else shows to have such images, which can show that a record leaves something open
    but never fills it in."""
    yield from hash_issues(left, right)
    if None not in (left.split_name, right.split_name) and left.split_name != right.split_name:
        yield Issue("split_differs", "dataset.split", Kind.MISMATCH)
    mine, theirs = left.split, right.split
    if None not in (mine.split_hash, theirs.split_hash) and mine.split_hash != theirs.split_hash:
        return
    if mine.subset != theirs.subset:
        yield Issue("subset_differs", "dataset.subset", Kind.MISMATCH)
    if unnamed_differ(mine, theirs):
        yield Issue("unnamed_differs", "dataset.unnamed_classes", Kind.MISMATCH)
    yield from open_sides(mine, theirs, left_out)


def left_out_issues(left: Evaluation, right: Evaluation, left_out: frozenset[str]) -> Iterator[Issue]:
    """Whether two runs of a curve left the same images out. What the files show now stands in for a record that a run does
    not have, and never settles a difference."""
    mine, theirs = (evaluation.split._replace(unnamed_classes=evaluation.split.unnamed_classes or evaluation.unnamed_now)
                    for evaluation in (left, right))
    if unnamed_differ(mine, theirs):
        recorded = None not in (left.split.unnamed_classes, right.split.unnamed_classes)
        yield Issue("unnamed_differs", "dataset.unnamed_classes", Kind.MISMATCH if recorded else Kind.UNCERTAIN)
    yield from open_sides(mine, theirs, left_out)


def open_sides(mine: EvaluationSplit, theirs: EvaluationSplit, left_out: frozenset[str]) -> Iterator[Issue]:
    shown = left_out | left_out_hashes((mine, theirs))
    yield from (Issue("unnamed_unrecorded", "dataset.unnamed_classes", Kind.MISSING, side)
                for side, split in ((Side.LEFT, mine), (Side.RIGHT, theirs)) if leaves_open(split, shown))


def condition_issues(left: Evaluation, right: Evaluation, names: Collection[str],
                     required: Collection[str] = ()) -> Iterator[Issue]:
    """Whether the named conditions agree. One that a side does not state is not known, unless it is not required and the other
    side states only what leaving it out says."""
    for name in names:
        field = f"conditions.{name}"
        unsettled = [side for side, evaluation in ((Side.LEFT, left), (Side.RIGHT, right)) if field in evaluation.unsettled]
        if unsettled:
            yield from (Issue("unsettled", field, Kind.UNCERTAIN, side) for side in unsettled)
        elif name in left.conditions and name in right.conditions:
            yield from _value_issues(name, left, right)
        elif name not in left.conditions and name not in right.conditions:
            yield Issue("condition_undeclared", field, Kind.MISSING)
        else:
            side, other = (Side.RIGHT, left) if name in left.conditions else (Side.LEFT, right)
            if name in required or not says_nothing(name, other.conditions[name]):
                yield Issue("condition_undeclared", field, Kind.MISSING, side)


def _value_issues(name: str, left: Evaluation, right: Evaluation) -> Iterator[Issue]:
    mine, theirs = left.conditions[name], right.conditions[name]
    if name == "classes" and mine != theirs:
        kept = [evaluation.conditions[name] is None or evaluation.labels.kept_by(evaluation.conditions[name])
                for evaluation in (left, right)]
        if kept == [True, True]:
            return
        if None in (mine, theirs) and None in kept:
            yield Issue("filter_scope_unknown", "conditions.classes", Kind.UNCERTAIN)
            return
    elif isinstance(mine, frozenset) or isinstance(theirs, frozenset):
        first, second = (value if isinstance(value, frozenset) else {value} for value in (mine, theirs))
        if not first.isdisjoint(second):
            return
    if mine != theirs:
        yield Issue("condition_differs", f"conditions.{name}", Kind.MISMATCH)
