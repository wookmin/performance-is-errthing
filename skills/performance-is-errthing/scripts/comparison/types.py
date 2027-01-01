"""What a comparison is asked, what it is given, and how it answers (PRD §6.3).

An answer is a status and the reasons for it, without any text: whoever asks words the reasons for its own report.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, NamedTuple

from evaluation_conditions import LabelIds
from evaluation_splits import EvaluationSplit


class Purpose(Enum):
    """What the answer is used for, which decides the conditions that must agree."""
    BASELINE = "a gap to a baseline"
    THROUGHPUT_BASELINE = "a gap to a throughput baseline"
    TRAIN_VAL = "a train record against the val record of its checkpoint"
    SCALING_RUNS = "two runs as points of one saturation curve"
    OBSERVED_ON_CURVE = "the analyzed run beside a run of the curve"
    QUALITY_LINK = "a quality constraint's measurement against the accuracy record"
    RUNTIME_LINK = "a speed or memory constraint's measurement against the accuracy record"
    QUALITY_GROUP = "two quality constraints' measurements as one model"
    RUNTIME_GROUP = "two speed or memory constraints' measurements as one configuration"
    MEASURED_RANK = "the accuracy of two setups"
    CURVE_LINK = "a setup's accuracy record against its own saturation curve"
    SATURATION_RANK = "the saturation points of two setups"


class Status(Enum):
    SAME_CONDITIONS = "SAME_CONDITIONS"
    PARTIAL = "PARTIAL"
    NOT_COMPARABLE = "NOT_COMPARABLE"


class Kind(Enum):
    MISMATCH = "mismatch"  # both sides are known and differ
    MISSING = "missing"  # a side does not state what is needed
    UNCERTAIN = "uncertain"  # what is stated does not settle it


class Side(Enum):
    LEFT = "left"
    RIGHT = "right"
    BOTH = "both"
    GROUP = "group"


@dataclass(frozen=True)
class Issue:
    """One reason why two evaluations do not agree, or are not known to."""
    code: str
    field: str
    kind: Kind
    side: Side = Side.BOTH


# The order in which reasons are given. Any other condition follows by name.
FIELD_ORDER = {name: index for index, name in enumerate((
    "model.checkpoint", "model.id", "model.version", "model.training_run", "model.step", "evaluator.package",
    "evaluator.version", "dataset.id", "dataset.split_hash", "dataset.split", "dataset.subset", "dataset.unnamed_classes",
    "dataset.class_count", "dataset.keypoints"))}
SIDE_ORDER = list(Side)


@dataclass(frozen=True)
class Decision:
    status: Status
    issues: tuple[Issue, ...]

    @property
    def agrees(self) -> bool:
        return self.status is Status.SAME_CONDITIONS

    def fields(self, code: str) -> list[str]:
        """The names, without their group, of the fields with this reason."""
        return [issue.field.partition(".")[2] for issue in self.issues if issue.code == code]


def _position(issue: Issue) -> tuple[bool, int, str, int]:
    return (issue.kind is not Kind.MISMATCH, FIELD_ORDER.get(issue.field, len(FIELD_ORDER)), issue.field,
            SIDE_ORDER.index(issue.side))


def decide(issues: Iterable[Issue]) -> Decision:
    """A known mismatch decides over what is missing, whose reasons stay. The order the issues were found in does not
    matter."""
    found = tuple(sorted(set(issues), key=lambda issue: (_position(issue), issue.code)))
    if any(issue.kind is Kind.MISMATCH for issue in found):
        return Decision(Status.NOT_COMPARABLE, found)
    return Decision(Status.PARTIAL if found else Status.SAME_CONDITIONS, found)


class Model(NamedTuple):
    """The model and weights of an evaluation. A step is its unit and value."""
    id: str | None = None
    version: str | None = None
    training_run: str | None = None
    checkpoint: Mapping[str, Any] | None = None
    step: tuple[str, int] | None = None


@dataclass(frozen=True)
class Evaluation:
    """One evaluation as its own record states it: nothing is filled in from another record or from the project as it is
    now. What a source cannot state is None, or absent from the conditions.

    A condition may be a frozenset of the values it can stand for. labels are the class ids its images are known to hold.
    keypoints are those its dataset declares for a label, and keypoints_read is whether that decides, or may, how a label is read.
    unnamed_now is given for a run of a curve whose unnamed_classes is not recorded: what its files, still those of its split
    hash, show now.
    unsettled names the fields whose stated value the adapter found not to hold for certain."""
    evaluator: tuple[str, str | None]
    split: EvaluationSplit
    conditions: Mapping[str, Any]
    model: Model = field(default_factory=Model)
    task: str | None = None
    split_name: str | None = None
    dataset_id: str | None = None
    source: tuple[str, str | None] | None = None
    labels: LabelIds = field(default_factory=LabelIds)
    class_count: int | None = None
    keypoints: tuple[int, int] | None = None
    keypoints_read: bool = False
    unnamed_now: str | None = None
    unsettled: frozenset[str] = field(default_factory=frozenset)

    def with_conditions(self, **conditions: Any) -> Evaluation:
        return replace(self, conditions={**self.conditions, **conditions})


@dataclass(frozen=True)
class Context:
    """What a purpose needs beside the two evaluations: the split hashes that any record or the files as they are now show to
    cover label files with unnamed classes (left_out), the conditions its metrics require (measured_required are those of a
    constraint's own metric), and the deployment device."""
    left_out: frozenset[str] = frozenset()
    required: tuple[str, ...] = ()
    measured_required: tuple[str, ...] = ()
    device: str | None = None
