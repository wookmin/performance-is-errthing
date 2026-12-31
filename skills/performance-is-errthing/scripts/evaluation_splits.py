"""Whether two evaluations were computed on the same images and labels, as far as their records tell (PRD §6.3).

A split hash covers the files of a split. Training also leaves an image out when its label file holds a class id that the
dataset YAML does not name, which the files alone do not show. Since version 0.14.0 unnamed_classes, recorded beside the
hash, tells which label files these were. An evaluation may also have covered only a named subset of the split.

Baseline comparisons, series, scaling runs and deployment setups all ask here, so that a difference known to one of them
is known to each.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NamedTuple

NO_UNNAMED_CLASSES = "none"
UNRECORDED = ("record has no unnamed_classes, so it does not show whether the images of label files with class ids that its "
              "dataset YAML does not name were left out")
UNNAMED_DIFFER = "unnamed_classes differs, so other images may have been left out"
WHOLE_SPLIT = "the whole split"


class EvaluationSplit(NamedTuple):
    """What is recorded of the split of an evaluation: its hash, which of its label files held unnamed classes (None when
    not recorded), whether the evaluation merged all classes into one, and the subset it covered (None for all)."""
    split_hash: str | None
    unnamed_classes: str | None
    merged: bool
    subset: str | None = None


class CurrentSplit(NamedTuple):
    """The files of a split as they are now: what an evaluation on them would record, and the class ids in its label files,
    in all of them and in those without unnamed classes."""
    split_hash: str
    unnamed_classes: str
    class_ids: frozenset[float]
    named_class_ids: frozenset[float]


def evaluation_split(record: Mapping[str, Any], merged: bool = False) -> EvaluationSplit:
    return EvaluationSplit(record.get("split_hash"), record.get("unnamed_classes"), merged, record.get("subset"))


def leaves_open(split: EvaluationSplit, other: EvaluationSplit | CurrentSplit | None) -> bool:
    """Whether images may have been left out of an evaluation without its record saying so: another record of the same files
    shows that some label files hold unnamed classes. Merged classes are not checked against the names."""
    return (other is not None and not split.merged and split.split_hash is not None and split.unnamed_classes is None
            and split.split_hash == other.split_hash and other.unnamed_classes not in (None, NO_UNNAMED_CLASSES))


def unnamed_differ(first: EvaluationSplit, second: EvaluationSplit) -> bool:
    """Whether two records of the same files show other label files with unnamed classes."""
    if None in (first.unnamed_classes, second.unnamed_classes) or (first.merged and second.merged):
        return False
    return first.split_hash == second.split_hash is not None and first.unnamed_classes != second.unnamed_classes


def image_issues(first: EvaluationSplit, second: EvaluationSplit, current: CurrentSplit | None,
                 names: tuple[str, str]) -> tuple[list[str], list[str]]:
    """What the records show of two evaluations beside their split hashes: that they covered other images of the split, and
    what is not known. names says whose record each is."""
    differing = []
    if first.subset != second.subset:
        differing.append(f"subset differs ({first.subset or WHOLE_SPLIT} vs {second.subset or WHOLE_SPLIT})")
    if unnamed_differ(first, second):
        differing.append(UNNAMED_DIFFER)
    return differing, [f"the {name}'s {UNRECORDED}"
                       for name, split, other in ((names[0], first, second), (names[1], second, first))
                       if leaves_open(split, other) or leaves_open(split, current)]


def scored_class_ids(split: EvaluationSplit, current: CurrentSplit | None) -> frozenset[float] | None:
    """The class ids among the labels of the images an evaluation used, or None when they are not known: the files are no
    longer those it was recorded on, or which images were left out is not known. The names in the dataset YAML do not
    tell them, since they can change after the evaluation."""
    if current is None or split.split_hash != current.split_hash:
        return None
    left_out = split.unnamed_classes
    if split.merged or left_out == NO_UNNAMED_CLASSES or (left_out is None
                                                          and current.unnamed_classes == NO_UNNAMED_CLASSES):
        return current.class_ids
    return current.named_class_ids if left_out == current.unnamed_classes else None
