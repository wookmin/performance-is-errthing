"""What an evaluation record and the files of its split tell of the images and labels it was computed on (PRD §6.3).

A split hash covers the files of a split. Training also leaves an image out when its label file holds a class id that the
dataset YAML does not name, which the files alone do not show. Since version 0.14.0 unnamed_classes, recorded beside the
hash, tells which label files these were. An evaluation may also have covered only a named subset of the split.

The comparison package decides from this whether two evaluations covered the same images.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any, NamedTuple

from evaluation_conditions import LabelIds

NO_UNNAMED_CLASSES = "none"
UNRECORDED = ("record has no unnamed_classes, so it does not show whether the images of label files with class ids that its "
              "dataset YAML does not name were left out")
UNNAMED_DIFFER = "unnamed_classes differs, so other images may have been left out"
WHOLE_SPLIT = "the whole split"
# Whether an evaluation keeps an image whose largest class id is the first argument when the dataset names so many classes, and
# whether it merges them; None when that is not known.
ClassCheck = Callable[[float, int, bool], "bool | None"]


class EvaluationSplit(NamedTuple):
    """What is recorded of the split of an evaluation: its hash, which of its label files held unnamed classes (None when
    not recorded), whether the evaluation merged all classes into one, and the subset it covered (None for all)."""
    split_hash: str | None
    unnamed_classes: str | None
    merged: bool
    subset: str | None = None


class CurrentSplit(NamedTuple):
    """The files of a split as they are now: what an evaluation on them would record, the class ids that occur together in
    its label files, and how many classes the dataset YAML names."""
    split_hash: str
    unnamed_classes: str
    label_ids: frozenset[frozenset[float]]
    class_count: int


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


def _together(label_ids: Iterable[frozenset[float]]) -> frozenset[float]:
    return frozenset().union(*label_ids)


def scored_labels(split: EvaluationSplit, current: CurrentSplit | None, keeps: ClassCheck) -> LabelIds:
    """The class ids among the labels of the images an evaluation used, as far as its own record settles them. The files show
    them only while they are those of the recorded hash, and the names in the dataset YAML not at all, since they can change
    after the evaluation: when the record does not say which images were left out, any may have been. keeps is the class
    check of the evaluator's release."""
    if current is None or split.split_hash is None or split.split_hash != current.split_hash:
        return LabelIds()
    every = _together(current.label_ids)
    if not split.merged and split.unnamed_classes == NO_UNNAMED_CLASSES:
        return LabelIds(every, every)
    if not split.merged and split.unnamed_classes != current.unnamed_classes:
        return LabelIds(frozenset(), every)
    kept = {ids: keeps(max(ids, default=0), current.class_count, split.merged) for ids in current.label_ids}
    return LabelIds(_together(ids for ids, found in kept.items() if found),
                    _together(ids for ids, found in kept.items() if found is not False))
