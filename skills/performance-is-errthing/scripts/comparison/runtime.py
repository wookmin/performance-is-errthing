"""Whether a measurement on the deployment device describes the setup of an accuracy record, and whether several of them
describe one configuration (PRD §9.9.2)."""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Iterator, Sequence

from .evaluation import condition_issues, evaluator_issues, stated
from .model import model_issues
from .types import Context, Evaluation, Issue, Kind, Side

SCOPE = "includes_pre_post"
# What a setup may be measured at beside the conditions of its accuracy record: they do not change accuracy, which may be
# measured on another machine.
SETUP_INDEPENDENT = frozenset({"device", "batch_size", SCOPE})
# What a setup is configured with, which is what sets the setups apart.
CONFIGURED = ("device", "input_size", "batch_size", "precision")
# What the measurements of one configuration share, where they state it.
CONFIGURATION = (*CONFIGURED, SCOPE)


def link_issues(measured: Evaluation, accuracy: Evaluation, context: Context, both_ways: bool) -> Iterator[Issue]:
    """What the accuracy metric requires and the measurement states must hold for both, so an INT8 measurement is never
    paired with an accuracy of unknown precision. A benchmark may state less than the accuracy record unless both_ways."""
    yield from model_issues(measured, accuracy)
    if measured.conditions.get("device") != context.device:
        yield Issue("device_differs", "conditions.device", Kind.MISMATCH, Side.LEFT)
    names = set(measured.conditions) | (set(accuracy.conditions) if both_ways else set())
    yield from condition_issues(measured, accuracy, context.required, context.required)
    yield from condition_issues(stated(measured), stated(accuracy), names - SETUP_INDEPENDENT - set(context.required))
    yield from (Issue("required_undeclared", f"conditions.{name}", Kind.MISSING, Side.LEFT)
                for name in context.measured_required if name not in measured.conditions)


def limit_issues(left: Evaluation, right: Evaluation, context: Context) -> Iterator[Issue]:
    """Whether one limit can judge the speed or memory of two setups: what the metric requires beside their configuration says
    what was measured, and so does includes_pre_post once one of them states it."""
    names = {name for name in context.required if name not in CONFIGURED}
    if SCOPE in left.conditions or SCOPE in right.conditions:
        names.add(SCOPE)
    yield from condition_issues(left, right, names, names)


def one_scope_settles(outcomes: Iterable[tuple[Evaluation, bool]]) -> bool:
    """Whether the setups would meet and miss a limit as they do, had each been measured with pre- and post-processing, or each
    without. They only add time and memory, so a limit met with them is met without them, and one missed without them is missed
    with them. Which of the two was measured is not known where it is not stated."""
    found = [(evaluation.conditions.get(SCOPE), met) for evaluation, met in outcomes]
    return all(scope is True or not met for scope, met in found) or all(scope is False or met for scope, met in found)


def measured_apart(evaluations: Sequence[Evaluation]) -> list[str]:
    """What tells speed or memory values held against one limit apart although it does not hold them back: their scope, and the
    benchmark tool, as setups of two runtimes may have none in common."""
    scopes = {evaluation.conditions.get(SCOPE) for evaluation in evaluations}
    tools = any(any(evaluator_issues(*pair)) for pair in itertools.combinations(evaluations, 2))
    return [*([SCOPE] if len(scopes) > 1 else []), *(["evaluator"] if tools else [])]


def configuration_issues(first: Evaluation, second: Evaluation) -> Iterator[Issue]:
    shared = [name for name in CONFIGURATION if name in first.conditions and name in second.conditions]
    yield from condition_issues(first, second, shared)
