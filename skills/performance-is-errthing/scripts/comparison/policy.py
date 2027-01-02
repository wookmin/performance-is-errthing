"""Which conditions must agree for each purpose, and the keys by which evaluations are grouped (PRD §6.3, §9.9, §10.12)."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Collection, Hashable, Iterable, Iterator, Sequence
from dataclasses import replace

from common import evaluator_key
from evaluation_conditions import comparable
from evaluation_splits import NO_UNNAMED_CLASSES, leaves_open

from .evaluation import (
    condition_issues,
    evaluator_issues,
    hash_issues,
    image_issues,
    left_out_issues,
    stated,
    task_issues,
)
from .model import checkpoint_issues, model_issues, weights_issues
from .runtime import CONFIGURATION, configuration_issues, limit_issues, link_issues
from .types import Context, Decision, Evaluation, Issue, Kind, Purpose, Side, decide

Check = Callable[[Evaluation, Evaluation, Context], Iterator[Issue]]
SCORED_LABELS = ("box_type", "classes", "single_cls")
NO_CONTEXT = Context()


def _baseline(left: Evaluation, right: Evaluation, context: Context) -> Iterator[Issue]:
    yield from evaluator_issues(left, right, other_version=Kind.UNCERTAIN)
    yield from image_issues(left, right, context.left_out)
    yield from condition_issues(left, right, {*left.conditions, *right.conditions, *context.required}, context.required)


def _throughput_baseline(left: Evaluation, right: Evaluation, context: Context) -> Iterator[Issue]:
    yield from condition_issues(left, right, context.required, context.required)


def _train_val(left: Evaluation, right: Evaluation, context: Context) -> Iterator[Issue]:
    yield from checkpoint_issues(left, right)
    yield from model_issues(left, right)
    yield from task_issues(left, right)
    yield from evaluator_issues(left, right)
    if left.dataset_id != right.dataset_id:
        yield Issue("dataset_differs", "dataset.id", Kind.MISMATCH)
    if None not in (left.split.subset, right.split.subset) and left.split.subset != right.split.subset:
        yield Issue("subset_differs", "dataset.subset", Kind.MISMATCH)
    yield from condition_issues(left, right, {*left.conditions, *right.conditions, *context.required}, context.required)


def _one_curve(left: Evaluation, right: Evaluation, context: Context) -> Iterator[Issue]:
    yield from evaluator_issues(left, right)
    yield from hash_issues(left, right)
    yield from left_out_issues(left, right, context.left_out)
    if None not in (left.class_count, right.class_count) and left.class_count != right.class_count:
        yield Issue("class_count_differs", "dataset.class_count", Kind.MISMATCH)
    if left.keypoints != right.keypoints and (left.keypoints_read or right.keypoints_read):
        yield Issue("keypoints_differ", "dataset.keypoints", Kind.MISMATCH)
    yield from condition_issues(stated(left), stated(right), SCORED_LABELS)


def _quality_link(left: Evaluation, right: Evaluation, context: Context) -> Iterator[Issue]:
    yield from link_issues(left, right, context, both_ways=True)
    yield from weights_issues(left, right)
    yield from task_issues(left, right)
    yield from evaluator_issues(left, right)
    yield from image_issues(left, right, context.left_out)


def _runtime_link(left: Evaluation, right: Evaluation, context: Context) -> Iterator[Issue]:
    yield from link_issues(left, right, context, both_ways=False)


def _quality_group(left: Evaluation, right: Evaluation, context: Context) -> Iterator[Issue]:
    """Each of them was held against the accuracy record, which leaves open what it does not state."""
    yield from weights_issues(left, right)


def _runtime_group(left: Evaluation, right: Evaluation, context: Context) -> Iterator[Issue]:
    yield from configuration_issues(left, right)


def _runtime_limit(left: Evaluation, right: Evaluation, context: Context) -> Iterator[Issue]:
    yield from limit_issues(left, right, context)


def _measured_rank(left: Evaluation, right: Evaluation, context: Context) -> Iterator[Issue]:
    """What the metric requires decides how the setups were scored, except what a setup can be configured with, which is what
    is being ranked."""
    scoring = [name for name in context.required if name not in CONFIGURATION]
    yield from task_issues(left, right)
    yield from evaluator_issues(left, right)
    yield from image_issues(left, right, context.left_out)
    yield from condition_issues(left, right, scoring, scoring)
    yield from condition_issues(stated(left), stated(right), SCORED_LABELS)


def _curve_link(left: Evaluation, right: Evaluation, context: Context) -> Iterator[Issue]:
    yield from condition_issues(stated(left), stated(right), ("input_size", *SCORED_LABELS))


def _saturation_rank(left: Evaluation, right: Evaluation, context: Context) -> Iterator[Issue]:
    yield from _one_curve(left, right, context)
    yield from condition_issues(left, right, [name for name in ("epsilon",) if name in left.conditions])


CHECKS: dict[Purpose, Check] = {
    Purpose.BASELINE: _baseline, Purpose.THROUGHPUT_BASELINE: _throughput_baseline, Purpose.TRAIN_VAL: _train_val,
    Purpose.SCALING_RUNS: _one_curve, Purpose.OBSERVED_ON_CURVE: _one_curve, Purpose.QUALITY_LINK: _quality_link,
    Purpose.RUNTIME_LINK: _runtime_link, Purpose.QUALITY_GROUP: _quality_group, Purpose.RUNTIME_GROUP: _runtime_group,
    Purpose.RUNTIME_LIMIT: _runtime_limit, Purpose.MEASURED_RANK: _measured_rank, Purpose.CURVE_LINK: _curve_link,
    Purpose.SATURATION_RANK: _saturation_rank,
}


def compare_conditions(left: Evaluation, right: Evaluation, *, purpose: Purpose, context: Context = NO_CONTEXT) -> Decision:
    return decide(CHECKS[purpose](left, right, context))


def check_group(evaluations: Iterable[Evaluation], purpose: Purpose, context: Context = NO_CONTEXT) -> Decision:
    """Whether evaluations agree with each other: every pair is compared, since two that agree with a third need not agree
    with each other. A single one is held against itself, for what it must state."""
    distinct: list[Evaluation] = []
    repeated: list[Evaluation] = []
    for evaluation in evaluations:
        if evaluation not in distinct:
            distinct.append(evaluation)
        elif evaluation not in repeated:
            repeated.append(evaluation)
    pairs = [*itertools.combinations(distinct, 2), *((evaluation, evaluation) for evaluation in repeated)]
    if not pairs:
        pairs, context = [(evaluation, evaluation) for evaluation in distinct], replace(context, left_out=frozenset())
    return decide(issue for pair in pairs for issue in CHECKS[purpose](*pair, context))


def unheld_conditions(evaluations: Sequence[Evaluation], required: Collection[str]) -> list[str]:
    """The conditions that differ between setups, or that only some state, and that a ranking is not held to: the metric does
    not require them, and they are not what a setup is known to be configured with."""
    stated_by = [comparable(dict(evaluation.conditions)) for evaluation in evaluations]
    names = {name for conditions in stated_by for name in conditions} - {*CONFIGURATION, *SCORED_LABELS, *required}
    return sorted(name for name in names if len({(name in conditions, conditions.get(name)) for conditions in stated_by}) > 1)


def check_together(measurements: Sequence[Evaluation], purpose: Purpose) -> dict[int, tuple[int, Decision]]:
    """The measurements that do not belong together with all the others, as one model or one configuration: by index, the
    first one each differs from and how."""
    found: dict[int, tuple[int, Decision]] = {}
    for first, second in itertools.combinations(range(len(measurements)), 2):
        decision = compare_conditions(measurements[first], measurements[second], purpose=purpose)
        if not decision.agrees:
            found.setdefault(first, (second, decision))
            found.setdefault(second, (first, decision))
    return found


def setup_key(evaluation: Evaluation) -> tuple[Hashable, ...]:
    """What the evaluations of one setup share over its training, whatever the metric. A record that does not say which
    images were left out is grouped with those that left out none; check_series then asks whether it may have."""
    model, split = evaluation.model, evaluation.split
    left_out = None if split.merged or split.unnamed_classes == NO_UNNAMED_CLASSES else split.unnamed_classes
    return (model.id, model.version, evaluation.task, evaluation.split_name, model.training_run, evaluation.dataset_id,
            split.split_hash, split.subset, left_out, evaluator_key(*evaluation.evaluator),
            tuple(sorted(comparable(dict(evaluation.conditions)).items())), model.step and model.step[0])


def pair_key(evaluation: Evaluation) -> tuple[Hashable, ...]:
    """What a train and a val record share when they agree, so that only records with one key need be compared."""
    model, checkpoint = evaluation.model, evaluation.model.checkpoint or {}
    digest = checkpoint.get("sha256")
    return (model.id, model.version, checkpoint.get("name"), digest, None if digest else model.training_run, model.step,
            evaluation.task, evaluation.dataset_id, evaluator_key(*evaluation.evaluator),
            tuple(sorted(comparable(dict(evaluation.conditions)).items())))


def series_key(evaluation: Evaluation, metric_id: str) -> tuple[Hashable, ...]:
    return metric_id, *setup_key(evaluation)


def check_series(members: Sequence[Evaluation], *, required: Sequence[str],
                 left_out: frozenset[str] = frozenset()) -> Decision:
    """Whether evaluations with one series key are known to be one series: nothing they all lack counts as equal. Only
    records read from one log file, which one run wrote with one evaluator, need state no more than that run. left_out holds
    the split hashes that any record, or the files as they are now, show to cover label files with unnamed classes."""
    sources = {member.source for member in members}
    one_log = len(sources) == 1 and (source := next(iter(sources))) is not None and source[0] == "FILE"
    lacking = {"model.training_run": ("training_run_unknown", any(m.model.training_run is None for m in members))}
    if not one_log:
        lacking |= {
            "evaluator.version": ("version_unknown", any(m.evaluator[1] is None for m in members)),
            "dataset.split_hash": ("split_hash_unknown", any(m.split.split_hash is None for m in members)),
            **{f"conditions.{name}": ("condition_undeclared", any(name not in m.conditions for m in members))
               for name in required}}
    lacking["dataset.unnamed_classes"] = ("unnamed_unrecorded", any(leaves_open(m.split, left_out) for m in members))
    return decide(Issue(code, field, Kind.MISSING, Side.GROUP) for field, (code, missing) in lacking.items() if missing)
