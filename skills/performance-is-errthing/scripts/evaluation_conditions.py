"""One reading of the conditions an evaluation record declares (PRD §10.4), used wherever two records are compared, so
that 0, "0" and "[0]" name the same classes to each of them.

Only forms with one meaning are read alike. Any other value is compared as it was written: "1 2" is not "12".
"""

from __future__ import annotations

import re
from typing import Any

CLASS_IDS = re.compile(r"\s*(\[)?\s*[0-9]{1,9}(\s*,\s*[0-9]{1,9})*\s*(?(1)\])\s*")
TRUTH_WORDS = {"true": True, "false": False}


def class_ids(values: list[Any]) -> tuple[int, ...] | None:
    """The class ids in a list as a sorted set, or None when one of the values is not an id. 1.0 is the id 1."""
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0 or v != int(v) for v in values):
        return None
    return tuple(sorted({int(v) for v in values}))


def keeps_every_label(ids: tuple[Any, ...], labelled: frozenset[float] | None) -> bool:
    """Whether a class filter keeps every label of the evaluated images, which is what a record without one says. labelled
    holds the class ids of those labels, before single_cls merges them; False when there are none or they are not known."""
    return labelled is not None and 0 < len(labelled) == len(labelled & set(ids))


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


def comparable(conditions: dict[str, Any], labelled: frozenset[float] | None = None) -> dict[str, Any]:
    """The conditions to compare as a whole, without those that say nothing, as a filter that keeps every label of the
    labelled class ids does."""
    read = {name: read_condition(name, value) for name, value in conditions.items() if not says_nothing(name, value)}
    classes = read.get("classes")
    if isinstance(classes, tuple) and keeps_every_label(classes, labelled):
        del read["classes"]
    return read
