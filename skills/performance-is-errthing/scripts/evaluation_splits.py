"""Whether two evaluations were computed on the same images, as far as their records tell (PRD §6.3).

A split hash covers the files of a split. Training also leaves an image out when its label file holds a class id that the
dataset YAML does not name, which the files alone do not show. Since version 0.14.0 unnamed_classes, recorded beside the
hash, tells which label files these were.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NamedTuple

NO_UNNAMED_CLASSES = "none"
UNRECORDED = ("record has no unnamed_classes, so it does not show whether the images of label files with class ids that its "
              "dataset YAML does not name were left out")
UNNAMED_DIFFER = "unnamed_classes differs, so other images may have been left out"


class EvaluationSplit(NamedTuple):
    """What is recorded of the split of an evaluation: its hash, which of its label files held unnamed classes (None when
    not recorded), and whether the evaluation merged all classes into one."""
    split_hash: str | None
    unnamed_classes: str | None
    merged: bool


def evaluation_split(record: Mapping[str, Any], merged: bool = False) -> EvaluationSplit:
    return EvaluationSplit(record.get("split_hash"), record.get("unnamed_classes"), merged)


def leaves_open(split: EvaluationSplit, other: EvaluationSplit | None) -> bool:
    """Whether images may have been left out of an evaluation without its record saying so: another record of the same files
    shows that some label files hold unnamed classes. Merged classes are not checked against the names."""
    return (other is not None and not split.merged and split.unnamed_classes is None
            and split.split_hash == other.split_hash and other.unnamed_classes not in (None, NO_UNNAMED_CLASSES))


def unnamed_differ(first: EvaluationSplit, second: EvaluationSplit) -> bool:
    """Whether two records of the same files show other label files with unnamed classes."""
    if None in (first.unnamed_classes, second.unnamed_classes) or (first.merged and second.merged):
        return False
    return first.split_hash == second.split_hash and first.unnamed_classes != second.unnamed_classes
