"""What an evaluation record and the files of its split tell of the images and labels it was computed on (PRD §6.3).

A split hash covers the files of a split. Training also leaves an image out when its label file holds a class id that the
dataset YAML does not name, which the files alone do not show. Since version 0.14.0 unnamed_classes, recorded beside the
hash, tells which label files these were. An evaluation may also have covered only a named subset of the split.

The comparison package decides from this whether two evaluations covered the same images.
"""

from __future__ import annotations

from collections.abc import Callable, Container, Iterable, Mapping
from typing import Any, NamedTuple

from evaluation_conditions import LabelIds

NO_UNNAMED_CLASSES = "none"
UNRECORDED = ("record has no unnamed_classes, so it does not show whether the images of label files with class ids that its "
              "dataset YAML does not name were left out")
UNNAMED_DIFFER = "unnamed_classes differs, so other images may have been left out"
WHOLE_SPLIT = "the whole split"


class LabelFile(NamedTuple):
    """What a label file shows of its image: the class ids in it, and whether it starts with a byte order mark."""
    class_ids: frozenset[float]
    marked: bool = False


# Whether an evaluation keeps the image of a label file when the dataset names so many classes (None for all those in the file),
# and whether it merges them; None when that is not known.
ClassCheck = Callable[[LabelFile, "int | None", bool], "bool | None"]


class EvaluationSplit(NamedTuple):
    """What is recorded of the split of an evaluation: its hash, which of its label files held unnamed classes (None when
    not recorded), whether the evaluation merged all classes into one, and the subset it covered (None for all)."""
    split_hash: str | None
    unnamed_classes: str | None
    merged: bool
    subset: str | None = None


class CurrentSplit(NamedTuple):
    """The files of a split as they are now: what an evaluation on them would record, what its label files hold, and how many
    classes the dataset YAML names."""
    split_hash: str
    unnamed_classes: str
    label_files: frozenset[LabelFile]
    class_count: int


def evaluation_split(record: Mapping[str, Any], merged: bool = False) -> EvaluationSplit:
    return EvaluationSplit(record.get("split_hash"), record.get("unnamed_classes"), merged, record.get("subset"))


def left_out_hashes(splits: Iterable[EvaluationSplit | CurrentSplit | None]) -> frozenset[str]:
    """The split hashes that one of these shows to cover label files with unnamed classes. An evaluation that merged its classes
    shows nothing: it left no image out, and its dataset YAML may have been written with one name for the merging."""
    return frozenset(split.split_hash for split in splits if split is not None and split.split_hash is not None
                     and split.unnamed_classes not in (None, NO_UNNAMED_CLASSES)
                     and not (isinstance(split, EvaluationSplit) and split.merged))


def leaves_open(split: EvaluationSplit, left_out: Container[str]) -> bool:
    """Whether images may have been left out of an evaluation without its record saying so: its split hash is among those
    that something else shows to cover label files with unnamed classes. Merged classes are not checked against the names."""
    return (not split.merged and split.unnamed_classes is None and split.split_hash is not None
            and split.split_hash in left_out)


def unnamed_differ(first: EvaluationSplit, second: EvaluationSplit) -> bool:
    """Whether two records of the same files show other label files with unnamed classes."""
    if None in (first.unnamed_classes, second.unnamed_classes) or (first.merged and second.merged):
        return False
    return first.split_hash == second.split_hash is not None and first.unnamed_classes != second.unnamed_classes


def _together(files: Iterable[LabelFile]) -> frozenset[float]:
    return frozenset().union(*(file.class_ids for file in files))


def scored_labels(split: EvaluationSplit, current: CurrentSplit | None, keeps: ClassCheck) -> LabelIds:
    """The class ids among the labels of the images an evaluation used, as far as its own record settles them. The files show
    them only while they are those of the recorded hash, and the names in the dataset YAML not at all, since they can change
    after the evaluation: when the record does not say which images were left out, any may have been. keeps is the check of
    the evaluator's release. An image that it leaves out whatever the names are adds no class ids."""
    if current is None or split.split_hash is None or split.split_hash != current.split_hash:
        return LabelIds()
    all_named = not split.merged and split.unnamed_classes == NO_UNNAMED_CLASSES
    if not split.merged and not all_named and split.unnamed_classes != current.unnamed_classes:
        return LabelIds(frozenset(), _together(f for f in current.label_files if keeps(f, None, False) is not False))
    kept = {file: keeps(file, None if all_named else current.class_count, split.merged) for file in current.label_files}
    return LabelIds(_together(file for file, found in kept.items() if found),
                    _together(file for file, found in kept.items() if found is not False))
