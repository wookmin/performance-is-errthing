"""Whether two records are of the same model, training run, point of training, and weights."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from .types import Evaluation, Issue, Kind, Side


def record_step(record: dict[str, Any]) -> dict[str, Any] | None:
    """The record's evaluation point: its own step, or the step its metrics share (one per record, PRD §10.5)."""
    return record.get("step") or next((m["step"] for m in record.get("metrics", []) if "step" in m), None)


def unknown_sides(left: Any, right: Any) -> Iterator[Side]:
    """The sides whose value is not known."""
    for side, value in ((Side.LEFT, left), (Side.RIGHT, right)):
        if value is None:
            yield side


def model_issues(left: Evaluation, right: Evaluation) -> Iterator[Issue]:
    if left.model.id != right.model.id:
        yield Issue("model_differs", "model.id", Kind.MISMATCH)
    if left.model.version != right.model.version:
        yield Issue("model_version_differs", "model.version", Kind.MISMATCH)


def weights_issues(left: Evaluation, right: Evaluation) -> Iterator[Issue]:
    """What two records of one model show to be of other weights. The checkpoint is not compared, since converting it for a
    device makes another file, and a run or step that only one side states shows nothing."""
    mine, theirs = left.model, right.model
    if None not in (mine.training_run, theirs.training_run) and mine.training_run != theirs.training_run:
        yield Issue("training_run_differs", "model.training_run", Kind.MISMATCH)
    if None not in (mine.step, theirs.step) and mine.step != theirs.step:
        yield Issue("step_differs", "model.step", Kind.MISMATCH)


def checkpoint_issues(left: Evaluation, right: Evaluation) -> Iterator[Issue]:
    """Whether two records evaluate one checkpoint: by its hash, or by its name with the run and step it was saved at, since
    a file such as best.pt changes during training."""
    mine, theirs = left.model, right.model
    missing = list(unknown_sides(mine.checkpoint or None, theirs.checkpoint or None))
    yield from (Issue("checkpoint_unknown", "model.checkpoint", Kind.MISSING, side) for side in missing)
    if mine.checkpoint and theirs.checkpoint:
        yield from _same_file(mine.checkpoint, theirs.checkpoint)
        if "sha256" not in mine.checkpoint and "sha256" not in theirs.checkpoint:
            yield from _same_moment(left, right)
    if None not in (mine.step, theirs.step) and mine.step != theirs.step:
        yield Issue("step_differs", "model.step", Kind.MISMATCH)
    elif mine.step != theirs.step:
        yield from (Issue("step_differs", "model.step", Kind.MISSING, side) for side in unknown_sides(mine.step, theirs.step))


def _same_file(mine: Any, theirs: Any) -> Iterator[Issue]:
    if mine["name"] != theirs["name"]:
        yield Issue("checkpoint_differs", "model.checkpoint", Kind.MISMATCH)
    hashes = mine.get("sha256"), theirs.get("sha256")
    if None not in hashes and hashes[0] != hashes[1]:
        yield Issue("checkpoint_hash_differs", "model.checkpoint", Kind.MISMATCH)
    elif hashes[0] != hashes[1]:
        yield from (Issue("checkpoint_hash_unknown", "model.checkpoint", Kind.MISSING, side) for side in unknown_sides(*hashes))


def _same_moment(left: Evaluation, right: Evaluation) -> Iterator[Issue]:
    runs = left.model.training_run, right.model.training_run
    if None not in runs and runs[0] != runs[1]:
        yield Issue("training_run_differs", "model.training_run", Kind.MISMATCH)
    yield from (Issue("training_run_unknown", "model.training_run", Kind.MISSING, side) for side in unknown_sides(*runs))
    if left.model.step is None and right.model.step is None:
        yield Issue("step_unknown", "model.step", Kind.MISSING)
