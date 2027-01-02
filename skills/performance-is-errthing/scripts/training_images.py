"""The images an Ultralytics run trained on (PRD §8.4): those its fraction selects from the train split, less those that
Ultralytics leaves out because their label file fails its check. The check changed between releases, so the run's version
decides; the image files themselves are not opened."""

from __future__ import annotations

import math
import re
from array import array
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

from analyze_dataset import (
    BOX_FIELDS,
    BYTE_ORDER_MARK,
    POLYGON_MIN_FIELDS,
    UNREADABLE,
    DatasetRefused,
    Split,
    UnreadableLabel,
    class_values,
    label_file,
    training_splits,
)
from common import contained_file, is_exact_version, sha256_lines
from evaluation_splits import ClassCheck, LabelFile
from scaling_fit import ScalingUnavailable

Release = tuple[int, int, int]

# The first release with each change to Ultralytics' verify_image_label, read from its published sources.
CLASS_BELOW_COUNT = (8, 3, 66)  # before, a class id equal to the number of classes passed
TOLERANCE = (8, 3, 163)  # coordinates may be 1% outside [0, 1]
MERGED_CLASS_IGNORED = (8, 3, 181)  # before, single_cls checked the ids against its one class
MIXED_ROWS_REFUSED = (8, 4, 117)  # before, a box row beside a polygon was read as a polygon
KEYPOINTS_TRIMMED = (8, 4, 164)  # a box task reads the box of a pose row
INTEGER_CLASS = (8, 4, 164)
BLANK_ROWS_SKIPPED = (8, 4, 165)  # before, a line of spaces between two rows failed
NEGATIVE_SIZE_REFUSED = (8, 4, 182)
BYTE_ORDER_MARK_READ = (8, 4, 183)
BYTE_ORDER_MARK_REFUSED = (8, 4, 198)
RELEASES: tuple[Release, ...] = (
    (8, 0, 0), CLASS_BELOW_COUNT, TOLERANCE, MERGED_CLASS_IGNORED, MIXED_ROWS_REFUSED, KEYPOINTS_TRIMMED,
    BLANK_ROWS_SKIPPED, NEGATIVE_SIZE_REFUSED, BYTE_ORDER_MARK_READ, BYTE_ORDER_MARK_REFUSED)


@dataclass(frozen=True)
class LabelContext:
    """What the check of a label file depends on besides its text."""
    class_count: int
    keypoints: tuple[int, int] | None  # the dataset's kpt_shape
    pose: bool
    single_cls: bool
    version: str | None


class LabelCheck(NamedTuple):
    left_out: bool | None  # None when that depends on the release and the run's is not known
    class_ids: frozenset[float]
    keypoints_read: bool = False  # whether the dataset's kpt_shape decides, or may decide, how it is read


LabelCache = dict[tuple[Path, LabelContext], LabelCheck]


class TrainingImages(NamedTuple):
    images: int
    subset: str
    left_out: int
    class_count: int  # of the dataset
    class_ids: frozenset[float]  # in the labels of the images it trained on
    val: Split | None
    keypoints: tuple[int, int] | None  # the dataset's kpt_shape
    keypoints_read: bool  # whether that decides how a label it trained on, or one of the val split as it is now, is read


def leaves_out(text: str, context: LabelContext) -> bool | None:
    """Whether Ultralytics leaves the image with this label text out of training; None when that depends on the release
    and the run's is not known."""
    verdicts = {_fails(text, context, release) for release in _releases(context.version)}
    return verdicts.pop() if len(verdicts) == 1 else None


def class_check(version: str | None) -> ClassCheck:
    """Whether the release keeps an image by the largest class id of its label file and a byte order mark before it."""
    def keeps(file: LabelFile, class_count: int | None, merged: bool) -> bool | None:
        largest = max(file.class_ids, default=0)
        verdicts = {(_reads_mark(release) or not file.marked)
                    and (class_count is None or _knows_class(largest, class_count, merged, release))
                    for release in _releases(version)}
        return verdicts.pop() if len(verdicts) == 1 else None
    return keeps


def _reads_mark(release: Release) -> bool:
    return BYTE_ORDER_MARK_READ <= release < BYTE_ORDER_MARK_REFUSED


def _reads_keypoints(text: str, context: LabelContext) -> bool:
    """Whether kpt_shape decides how the label text is read: a pose task reads its keypoints, and since 8.4.164 a box task
    reads the box of a row with that many fields, which is a polygon otherwise."""
    if context.keypoints is None or not may_read_keypoints(context.pose, context.version):
        return False
    fields = BOX_FIELDS + context.keypoints[0] * context.keypoints[1]
    return context.pose or any(len(line.split()) == fields for line in text.splitlines())


def may_read_keypoints(pose: bool, version: str | None) -> bool:
    """Whether there are labels that the release reads by kpt_shape."""
    return pose or any(release >= KEYPOINTS_TRIMMED for release in _releases(version))


def _releases(version: str | None) -> Sequence[Release]:
    """The release of a version, or one for each way the check has worked when the version is not known."""
    numbers = re.match(r"(\d+)\.(\d+)\.(\d+)", version or "") if is_exact_version(version) else None
    return [(int(numbers[1]), int(numbers[2]), int(numbers[3]))] if numbers else RELEASES


def _fails(text: str, context: LabelContext, release: Release) -> bool:
    if _reads_mark(release):
        text = text.removeprefix(BYTE_ORDER_MARK)
    rows = [line.split() for line in text.strip().splitlines() if line]
    if release >= BLANK_ROWS_SKIPPED:
        rows = [row for row in rows if row]
    points, dimensions = context.keypoints or (0, 0)
    pose_fields = BOX_FIELDS + points * dimensions
    if not context.pose and release >= KEYPOINTS_TRIMMED:
        rows = [row[:BOX_FIELDS] if len(row) == pose_fields else row for row in rows]
    try:
        values: list[Sequence[float]] = [array("f", map(float, row)) for row in rows]
    except ValueError:
        return True
    if any(math.isnan(value) for row in values for value in row):
        return True
    if not context.pose and any(len(row) > POLYGON_MIN_FIELDS for row in rows):
        if release >= MIXED_ROWS_REFUSED and any(len(row) == BOX_FIELDS for row in rows):
            return True
        if any(len(row) < 3 or len(row) % 2 == 0 for row in rows):
            return True
        values = [_polygon_row(row) for row in values]
    if any(len(row) != (pose_fields if context.pose else BOX_FIELDS) for row in values):
        return True
    return any(_out_of_range(row, context, release) for row in values)


def _polygon_row(row: Sequence[float]) -> Sequence[float]:
    """The class and the box around a polygon's points, in 32-bit numbers as Ultralytics computes it."""
    xs, ys = row[1::2], row[2::2]
    sums = array("f", (min(xs) + max(xs), min(ys) + max(ys), max(xs) - min(xs), max(ys) - min(ys)))
    return array("f", (row[0], sums[0] / 2, sums[1] / 2, sums[2], sums[3]))


def _out_of_range(row: Sequence[float], context: LabelContext, release: Release) -> bool:
    low, high = (-0.01, 1.01) if release >= TOLERANCE else (0.0, 1.0)
    if context.pose:
        dimensions = (context.keypoints or (0, 2))[1]
        coordinates = [value for i, value in enumerate(row[BOX_FIELDS:]) if i % dimensions < 2]
    else:
        coordinates = list(row[1:])
    if not all(value <= high for value in coordinates) or not all(value >= low for value in row):
        return True
    if release >= NEGATIVE_SIZE_REFUSED and min(row[3:BOX_FIELDS]) < 0:
        return True
    if release >= INTEGER_CLASS and row[0] % 1 != 0:
        return True
    return not _knows_class(row[0], context.class_count, context.single_cls, release)


def _knows_class(class_id: float, class_count: int, merged: bool, release: Release) -> bool:
    if merged and release >= MERGED_CLASS_IGNORED:
        return True
    count = 1 if merged else class_count
    return class_id < count or (release < CLASS_BELOW_COUNT and class_id == count)


def _checked_label(image: Path, root: Path, context: LabelContext) -> LabelCheck:
    """What the image's label file, if it has one, says of its use. Raises UnreadableLabel."""
    label = label_file(image, root)
    if label is None:
        return LabelCheck(False, frozenset())
    try:
        text = label.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        return LabelCheck(True, frozenset())
    except OSError as error:
        raise UnreadableLabel from error
    return LabelCheck(leaves_out(text, context), class_values(text), _reads_keypoints(text, context))


def _images_used(fraction: Any, available: int, results: str) -> int:
    """How many of the sorted listings of the train split Ultralytics trains on: fraction is a ratio, a count above 1, or a
    [train, val, test] list of these, and 1 means all."""
    train = fraction[0] if isinstance(fraction, list) and fraction else fraction
    if train is None:
        return available
    if isinstance(train, int) and not isinstance(train, bool) and train > 1:
        return min(train, available)
    if isinstance(train, bool) or not isinstance(train, (int, float)) or not 0 < train <= 1:
        raise ScalingUnavailable("unreadable_run", f"the fraction in args.yaml for {results} is not a ratio above 0 and "
                                 "up to 1, a count above 1, or a list that starts with one")
    return max(1, round(available * train))


def _checked_labels(images: Sequence[Path], root: Path, context: LabelContext, results: str,
                    cache: LabelCache) -> dict[Path, LabelCheck]:
    """What the label file of each image says. The cache holds what runs that share images have already read."""
    unreadable, undecided, checks = 0, 0, {}
    for image in dict.fromkeys(images):
        if (image, context) not in cache:
            try:
                cache[image, context] = _checked_label(image, root, context)
            except UnreadableLabel:
                unreadable += 1
                continue
        checks[image] = cache[image, context]
        undecided += checks[image].left_out is None
    if unreadable:
        raise ScalingUnavailable("unreadable_run", f"{unreadable} label file(s) of the train images of {results} cannot be "
                                 f"read ({UNREADABLE}), so its data scale is unknown")
    if undecided:
        raise ScalingUnavailable("unreadable_run", f"whether {results} trained on the images of {undecided} label file(s) "
                                 "depends on the Ultralytics release, and its exact version is not recorded, so its data "
                                 "scale is unknown; record its evaluator, or correct those label files, train again and "
                                 "list the new run in place of this one")
    return checks


def _val_reads_keypoints(val: Split | None, root: Path, context: LabelContext, cache: LabelCache) -> bool:
    """Whether kpt_shape decides how a label of the val split is read, or may: one of them cannot be read."""
    if val is None or context.keypoints is None:
        return False
    for image in val.images:
        if (image, context) not in cache:
            try:
                cache[image, context] = _checked_label(image, root, context)
            except UnreadableLabel:
                return True
        if cache[image, context].keypoints_read:
            return True
    return False


def named_data_yaml(root: Path, args: dict[str, Any]) -> Path | None:
    """The dataset YAML that an args.yaml names, if it is a readable file inside the project."""
    path = root / str(args["data"])
    return path if contained_file(path, root) else None


def count_train_images(root: Path, args: dict[str, Any], results: str, task: str | None, version: str | None,
                       cache: LabelCache) -> TrainingImages:
    """The distinct images a run trained on, the hash of its subset, and how many images its label check left out."""
    data_yaml = named_data_yaml(root, args)
    if data_yaml is None:
        raise ScalingUnavailable("unreadable_run", f"the data YAML of {results} is not a readable file inside the project")
    try:
        split, val, class_count, keypoints = training_splits(root, data_yaml)
    except DatasetRefused as refusal:
        raise ScalingUnavailable("unreadable_run", f"{results}: {refusal}") from refusal
    if split.unreadable:
        raise ScalingUnavailable("unreadable_run", f"{split.unreadable} train image(s) of {results} cannot be read "
                                 f"({UNREADABLE}), so its data scale is unknown")
    if not split.images:
        raise ScalingUnavailable("unreadable_run", f"the train split of {results} has no images")
    listed = split.listings[:_images_used(args.get("fraction"), len(split.listings), results)]
    context = LabelContext(class_count, keypoints, task == "pose", args.get("single_cls") is True, version)
    checks = _checked_labels(listed, root, context, results, cache)
    base = root.resolve()
    files = {image: image.resolve().relative_to(base).as_posix() for image in checks}
    trained = sorted(files[image] for image in listed if not checks[image].left_out)
    if not trained:
        raise ScalingUnavailable("unreadable_run", f"the label file of every train image of {results} fails Ultralytics' "
                                 "check, so there is no image it can have trained on")
    distinct = set(trained)
    class_ids = {value for check in checks.values() if not check.left_out for value in check.class_ids}
    keypoints_read = any(check.keypoints_read for check in checks.values()) or _val_reads_keypoints(val, root, context, cache)
    return TrainingImages(len(distinct), sha256_lines(trained), len(set(files.values()) - distinct), class_count,
                          frozenset(class_ids), val, keypoints, keypoints_read)
