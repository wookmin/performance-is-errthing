"""Runs that are the folds of one cross-validation, known by their names: each was validated on other images, so the accuracy of
the analyzed one is not that of the model (PRD §10.9)."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from common import listed, observation, relpath

FOLD = re.compile(r"(?:(?<![a-z])|(?<![a-z])k)fold[-_ ]?([0-9]+)", re.IGNORECASE)


def _fold(path: Path) -> tuple[tuple[str, str], int] | None:
    """The path around the last fold number in it, and that number."""
    text = path.as_posix()
    found = list(FOLD.finditer(text))
    return ((text[:found[-1].start(1)], text[found[-1].end(1):]), int(found[-1].group(1))) if found else None


def folds_of(run: Path, runs: Iterable[Path]) -> tuple[Path, ...]:
    """The runs, this one included, whose paths differ from it only in the number of a fold, in the order of that number. None
    when it is no fold or the only one."""
    own = _fold(run)
    if own is None:
        return ()
    alike = {path: fold[1] for path in {run, *runs} if (fold := _fold(path)) and fold[0] == own[0]}
    return tuple(sorted(alike, key=lambda path: alike[path])) if len(alike) > 1 else ()


def _values(metric_id: str, values: Sequence[float | None], read_at: str) -> str:
    known = [value for value in values if value is not None]
    if missing := len(values) - len(known):
        return f"{missing} of them {'has' if missing == 1 else 'have'} no {metric_id} that can be read, so no mean is given."
    mean, low, high = (f"{100 * value:.1f}%" for value in (sum(known) / len(known), min(known), max(known)))
    return f"Their {metric_id}, each {read_at}, is {mean} on average, from {low} to {high}."


def fold_observations(root: Path, folds: Sequence[Path], metric_id: str, read_at: str,
                      value_of: Callable[[Path], float | None]) -> list[dict[str, Any]]:
    """Says that the analyzed run is one of several folds, with the mean and the range of their accuracies."""
    if not folds:
        return []
    return [observation(
        "cross_validation_fold", "INFO",
        (f"The analyzed run is one of {len(folds)} runs whose paths differ only in the number of a fold: "
         f"{listed([relpath(path, root) for path in folds])}. {_values(metric_id, [value_of(path) for path in folds], read_at)}"),
        ["the runs are the folds of one cross-validation, each validated on other images"],
        ("if they are, give the mean and the range as the result and not the value of one fold, and do not rank the folds: they "
         "were validated on different images"),
        [metric_id],
    )]
