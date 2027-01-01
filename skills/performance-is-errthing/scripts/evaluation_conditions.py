"""One reading of the conditions an evaluation record declares (PRD §10.4), used wherever two records are compared, so
that 0, "0" and "[0]" name the same classes to each of them.

Only forms with one meaning are read alike. Any other value is compared as it was written: "1 2" is not "12".
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any, NamedTuple

CLASS_IDS = re.compile(r"\s*(\[)?\s*[0-9]{1,9}(\s*,\s*[0-9]{1,9})*\s*(?(1)\])\s*")
TRUTH_WORDS = {"true": True, "false": False}


class LabelIds(NamedTuple):
    """The class ids in the labels of the images an evaluation used, before single_cls merges them, as far as its record
    settles them: these at least, and these at most (None when nothing bounds them)."""
    at_least: frozenset[float] = frozenset()
    at_most: frozenset[float] | None = None

    def kept_by(self, ids: Any) -> bool | None:
        """Whether a class filter keeps every label, which is what an evaluation without one does; None when that is not
        known, as when there are no labels."""
        kept = frozenset(ids if isinstance(ids, tuple) else ())
        if self.at_most and self.at_most <= kept:
            return True
        return None if self.at_least <= kept else False


def all_labels(parts: Iterable[LabelIds]) -> LabelIds:
    """The class ids of several sets of images together."""
    found = list(parts)
    bounds = [part.at_most for part in found if part.at_most is not None]
    return LabelIds(frozenset().union(*(part.at_least for part in found)),
                    frozenset().union(*bounds) if len(bounds) == len(found) else None)


def class_ids(values: list[Any]) -> tuple[int, ...] | None:
    """The class ids in a list as a sorted set, or None when one of the values is not an id. 1.0 is the id 1."""
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0 or v != int(v) for v in values):
        return None
    return tuple(sorted({int(v) for v in values}))


def _classes(value: Any) -> Any:
    if not isinstance(value, str):
        return class_ids([value]) or value
    if CLASS_IDS.fullmatch(value):
        return class_ids([int(i) for i in re.findall(r"[0-9]+", value)])
    names = [name.strip() for name in value.split(",")]
    return tuple(sorted(set(names))) if all(names) else value


def _single_cls(value: Any) -> Any:
    if isinstance(value, str):
        return TRUTH_WORDS.get(value.strip().lower(), value)
    return bool(value) if value in (0, 1) else value


READERS = {"classes": _classes, "single_cls": _single_cls}


def read_condition(name: str, value: Any) -> Any:
    """A declared condition as a value that equals another one exactly when both say the same."""
    return READERS[name](value) if name in READERS else value


def says_nothing(name: str, value: Any) -> bool:
    """Whether a declared condition says only what a record without it says: single_cls: false."""
    return name == "single_cls" and read_condition(name, value) is False


def comparable(conditions: dict[str, Any]) -> dict[str, Any]:
    """The conditions to compare as a whole, without those that say nothing."""
    return {name: read_condition(name, value) for name, value in conditions.items() if not says_nothing(name, value)}
