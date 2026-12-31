"""How an Ultralytics run was evaluated: the split, classes, box type and input size its accuracy rests on (PRD §6.3).

Baseline comparisons, scaling runs and the analyzed run's place on a saturation curve all read them here, so that a
condition known to one of them is checked by each.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from common import is_exact_version
from evaluation_conditions import class_ids, keeps_every_class

SPLIT_USED_IN_TRAINING_SINCE = (8, 4, 159)
MAX_STRIDE = 32
# A column only one task logs, read for the task when args.yaml names none (Ultralytics 8.4 logs angle_loss for obb).
TASK_COLUMNS = {"segment": "metrics/mAP50-95(M)", "pose": "metrics/mAP50-95(P)", "obb": "val/angle_loss"}
# Oriented boxes are matched differently from axis-aligned ones, so their mAP is not compared with each other.
BOX_TYPES = {"detect": "axis_aligned", "segment": "axis_aligned", "pose": "axis_aligned", "obb": "oriented"}


@dataclass(frozen=True)
class RunConditions:
    """The conditions of one run's evaluation. An issue says why a condition is not known."""
    split: str | None
    split_issue: str | None
    classes: tuple[int, ...] | None  # None for every class
    classes_issue: str | None
    single_cls: bool
    box_type: str | None
    box_type_issue: str | None
    input_sizes: frozenset[int]

    @property
    def evaluated_labels(self) -> dict[str, str]:
        """Which of the split's labels were scored, when not all of them as they are: a class filter, or every class
        merged into one."""
        return {**({} if self.classes is None else {"classes": ",".join(map(str, self.classes))}),
                **({"single_cls": "true"} if self.single_cls else {})}

    def among(self, class_count: int | None) -> RunConditions:
        """The conditions on a dataset with this many classes, where a filter that keeps all of them is none."""
        every = self.classes is not None and keeps_every_class(self.classes, class_count)
        return replace(self, classes=None) if every else self


def run_conditions(args: dict[str, Any], task: str | None, rows: Sequence[Mapping[str, float | None]],
                   version: str | None) -> RunConditions:
    """The conditions of a run from its args.yaml, the task it names, its results.csv rows and its Ultralytics
    version."""
    classes, classes_issue = _evaluated_classes(args.get("classes"))
    box_type, box_type_issue = _box_type(task, rows)
    return RunConditions(
        split=validated_split(args, version),
        split_issue=evaluation_split_issue(args, version),
        classes=classes,
        classes_issue=classes_issue or _merged_classes_issue(args.get("single_cls")),
        single_cls=args.get("single_cls") is True,
        box_type=box_type,
        box_type_issue=box_type_issue,
        input_sizes=frozenset(trained_input_sizes(args.get("imgsz"))),
    )


def _evaluated_classes(value: Any) -> tuple[tuple[int, ...] | None, str | None]:
    """The class ids that training and validation keep, None for all of them, and why they are not known."""
    if value is None:
        return None, None
    ids = class_ids(value if isinstance(value, list) else [value])
    if not ids:
        return None, "classes in args.yaml does not hold class ids, so which labels were evaluated is not known"
    return ids, None


def _merged_classes_issue(value: Any) -> str | None:
    """Ultralytics refuses a single_cls that is not a boolean, so another value was not written by a run."""
    if value is None or isinstance(value, bool):
        return None
    return "single_cls in args.yaml is not true or false, so which labels were evaluated is not known"


def _box_type(task: str | None, rows: Sequence[Mapping[str, float | None]]) -> tuple[str | None, str | None]:
    """The box type of a run whose args.yaml names task (or none), or why it is unknown: nothing names the task, or
    results.csv logs a column of a task with the other box type."""
    logged = [name for name, column in TASK_COLUMNS.items() if rows and column in rows[0]]
    if task is None and len(logged) == 1:
        task = logged[0]
    found = {BOX_TYPES.get(name) for name in [task, *logged] if name}
    if len(found) == 1:
        return found.pop(), None
    return None, ("the run's box type is unknown: args.yaml names no task or could not be read" if not found else
                  "the run's box type is unknown: results.csv logs a column of a task with the other box type")


def _trains_with_split(version: str | None) -> bool | None:
    """Whether training in this Ultralytics version validates on the split args.yaml names (since 8.4.159) rather than
    always on val; None when the version does not tell."""
    numbers = re.match(r"(\d+)\.(\d+)\.(\d+)", version or "") if is_exact_version(version) else None
    return tuple(int(n) for n in numbers.groups()) >= SPLIT_USED_IN_TRAINING_SINCE if numbers else None


def validated_split(args: dict[str, Any], version: str | None) -> str | None:
    """The split a run of this Ultralytics version was validated on; None when it is not known or has another name."""
    split = args.get("split") or "val"
    used = _trains_with_split(version)
    if split == "val" or used is False:
        return "val"
    return split if used and split in ("train", "test") else None


UNMARKED_HASH_ISSUE = (
    "the run may have been validated without the images of validation label files that hold class ids that its dataset "
    "YAML does not name, which a split hash recorded with a version before 0.14.0 does not show")


def evaluation_split_issue(args: dict[str, Any], version: str | None) -> str | None:
    """Why the split hash recorded for an Ultralytics run, that of its whole val split, may not describe the images it
    was validated on: it used another split, or its val entry of a [train, val, test] fraction is not 1. A single
    fraction applies to train only, and a missing entry means all. A count is taken as part of the split, whatever the
    split's size."""
    if validated_split(args, version) != "val":
        if _trains_with_split(version):
            return "the run was validated on a split other than val (split in args.yaml)"
        return ("the run may have been validated on a split other than val (split in args.yaml, which training uses since "
                "Ultralytics 8.4.159; the run's version is unknown)")
    fraction = args.get("fraction")
    entry = fraction[1] if isinstance(fraction, list) and len(fraction) > 1 else None
    if entry is not None and entry != 1:
        return "the run may have been validated on part of its evaluation split (fraction in args.yaml)"
    return None


def trained_input_sizes(imgsz: Any) -> set[int]:
    """The input sizes an Ultralytics imgsz stands for: the value itself, the largest of a list, and the multiple of 32
    that training and validation raise it to. args.yaml is written before that, so it keeps the value asked for."""
    sizes = imgsz if isinstance(imgsz, list) else [imgsz]
    if not sizes or not all(isinstance(s, (int, float)) and not isinstance(s, bool) and s > 0 for s in sizes):
        return set()
    size = int(max(sizes))
    return {size, math.ceil(size / MAX_STRIDE) * MAX_STRIDE}
