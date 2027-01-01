"""Whether a measurement on the deployment device describes the setup of an accuracy record, and whether several of them
describe one configuration (PRD §9.9.2)."""

from __future__ import annotations

from collections.abc import Iterator

from .evaluation import condition_issues, stated
from .model import model_issues
from .types import Context, Evaluation, Issue, Kind, Side

# What a setup may be measured at beside the conditions of its accuracy record: they do not change accuracy, which may be
# measured on another machine.
SETUP_INDEPENDENT = frozenset({"device", "batch_size", "includes_pre_post"})
# What the measurements of one configuration share, where they state it.
CONFIGURATION = ("device", "input_size", "batch_size", "precision", "includes_pre_post")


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


def configuration_issues(first: Evaluation, second: Evaluation) -> Iterator[Issue]:
    shared = [name for name in CONFIGURATION if name in first.conditions and name in second.conditions]
    yield from condition_issues(first, second, shared)
