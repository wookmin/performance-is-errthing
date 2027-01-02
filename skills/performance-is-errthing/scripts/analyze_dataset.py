"""Profile a YOLO-format dataset and check for leakage between splits.

Every path is resolved and must stay inside the project root; anything outside is refused or skipped.
"""

from __future__ import annotations

import math
import os
import posixpath
import re
from array import array
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from common import (
    contained_file,
    is_readable,
    is_sensitive,
    is_within,
    load_yaml,
    read_text,
    relpath,
    sha256_file,
    sha256_lines,
    status_denied,
)
from evaluation_splits import NO_UNNAMED_CLASSES, CurrentSplit, LabelFile

# Every format an Ultralytics release from 8.2 on reads; some releases skip avif, heic, heif, jp2 or pfm.
IMAGE_SUFFIXES = {".avif", ".bmp", ".dng", ".heic", ".heif", ".jp2", ".jpeg", ".jpg", ".mpo", ".pfm", ".png", ".tif",
                  ".tiff", ".webp"}
SPLITS = ("train", "val", "test")
SPLIT_FOLDERS = {*SPLITS, "valid", "validation", "training", "testing", "images", "labels"}
OVERLAPS = (("val", "train"), ("test", "train"), ("test", "val"))
ROBOFLOW_VERSION = re.compile(r"(.+)\.rf\.[0-9A-Za-z]{16,}")
DEFAULT_SESSION_PATTERN = r"^(.+?)[_-]\d+$"
MAX_EXAMPLES = 10
MAX_IMAGES = 1_000_000
MAX_DIRECTORIES = 100_000
MAX_CLASSES = 100_000
BOX_FIELDS = 5
POLYGON_MIN_FIELDS = 6  # Ultralytics reads a label line with more fields than this as a polygon (segment, obb)

UNREADABLE = "missing, outside the project, protected, or without read permission"


class DatasetRefused(Exception):
    """The dataset definition cannot be analyzed; the message is the reason."""


@dataclass(frozen=True)
class DatasetAnalysis:
    profile: dict[str, Any] | None
    findings: list[dict[str, Any]] = field(default_factory=list)
    val_split_hash: str | None = None
    val_split: CurrentSplit | None = None  # of a YOLO dataset
    reason: str | None = None


@dataclass(frozen=True)
class Split:
    """A split's images by the path they are reached at, since a linked image has its label beside the link.
    listings holds an image once for each time the split lists it, as training and validation use it. unreadable counts
    the images and directories that are missing, outside the project, protected, or without read permission."""

    name: str
    base: Path
    images: tuple[Path, ...]
    listings: tuple[Path, ...] = ()
    unreadable: int = 0


def distinct_class_names(splits: list[dict[int, str]]) -> list[dict[int, str]]:
    """Each split's category ids with their class names. A name that several ids share within one split is told apart
    by id in every split, so their instances are neither counted nor hashed as one class; the id is added again while
    a name so made matches another category's name. One name under different ids in different splits is one class."""
    shared = {name for names in splits for name, n in Counter(names.values()).items() if n > 1}
    single = {name for names in splits for name in names.values()} - shared

    def class_name(identifier: int, name: str) -> str:
        if name not in shared:
            return name
        label = f"{name} (id {identifier})"
        while label in single:
            label += f" (id {identifier})"
        return label
    return [{identifier: class_name(identifier, name) for identifier, name in names.items()} for names in splits]


def _numbered_classes(count: Any) -> list[str] | None:
    """The names Ultralytics gives the classes of a dataset that declares only their number (nc)."""
    try:
        number = float(count) if isinstance(count, (int, float, str)) and not isinstance(count, bool) else 0.0
    except (ValueError, OverflowError):
        return None
    return [f"class_{i}" for i in range(int(number))] if number.is_integer() and 0 < number <= MAX_CLASSES else None


def _class_names(content: dict[str, Any]) -> list[str] | None:
    names = content.get("names")
    if names is None:
        return _numbered_classes(content.get("nc"))
    if isinstance(names, list) and names:
        return [str(n) for n in names]
    if isinstance(names, dict) and names:
        try:
            return [str(names[k]) for k in sorted(names, key=int)]
        except (TypeError, ValueError):
            return None
    return None


def _dataset_base(root: Path, data_yaml: Path, content: dict[str, Any]) -> Path:
    """The dataset's folder. Ultralytics takes a relative path from the directory training was started in, which is not
    recorded: every folder from the project's to the file's own is tried, and the one that has the splits is taken."""
    path = Path(str(content.get("path") or "."))
    folders = [folder for folder in reversed(data_yaml.parents) if is_within(folder, root)] if content.get("path") else []
    bases = {base.resolve(): None for base in (folder / path for folder in folders or [data_yaml.parent])
             if is_within(base, root)}
    if not bases:
        raise DatasetRefused(f"dataset path in {data_yaml.name} is outside the project root")
    held = {base: _splits_there(base, content) for base in bases}
    found = [base for base in bases if held[base] and all(held[base])]
    if len(found) > 1:
        raise DatasetRefused(f"dataset path in {data_yaml.name} leads to {len(found)} folders with its splits, counted from "
                             "different folders of the project, and which of them a run reads is not known")
    partly = [base for base in bases if any(held[base])]
    return found[0] if found else partly[0] if len(partly) == 1 else list(bases)[-1]


def _splits_there(base: Path, content: dict[str, Any]) -> list[bool]:
    """Whether each path of the train and val splits leads to something, or to what may not be seen, from base."""
    return [os.path.exists(path) or status_denied(path) for name in ("train", "val") if content.get(name)
            for path in _split_paths(base, content[name])]


def _is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_SUFFIXES


def _is_directory(entry: os.DirEntry[str]) -> bool | None:
    """Whether an entry is a directory or leads to one, or None when there is no permission to tell. The listing itself
    gives the type of an entry that is not a link, also when its status is denied."""
    try:
        return entry.is_dir()
    except PermissionError:
        return None
    except OSError:
        return False


def _visible_entries(directory: Path) -> dict[Path, bool | None] | None:
    """The entries of a directory without a hidden name, and whether each is a directory. None if it cannot be listed."""
    try:
        with os.scandir(directory) as entries:
            return {directory / e.name: _is_directory(e) for e in entries if not e.name.startswith(".")}
    except OSError:
        return None


def _images_in(directory: Path, root: Path) -> tuple[list[Path], int]:
    """The image paths below directory, as Ultralytics finds them: hidden names are skipped and linked directories are
    followed, except one that leads back to a directory it is in. Also counts the directories that cannot be listed or
    whose entries cannot be told apart; one outside the project or protected is never listed."""
    images: list[Path] = []
    unlisted = walked = 0
    stack: list[tuple[Path, frozenset[Path]]] = [(directory, frozenset())]
    while stack:
        current, above = stack.pop()
        real = current.resolve()
        if real in above:
            continue
        walked += 1
        if walked > MAX_DIRECTORIES or len(images) > MAX_IMAGES:
            raise DatasetRefused(f"{directory.name} holds more than {MAX_DIRECTORIES} directories or {MAX_IMAGES} images")
        entries = _visible_entries(current) if real == root or not is_sensitive(real, root) else None
        if entries is None:
            unlisted += 1
            continue
        unlisted += any(kind is None and not _is_image(path) for path, kind in entries.items())
        stack.extend((path, above | {real}) for path, kind in entries.items() if kind)
        images += [path for path, kind in entries.items() if not kind and _is_image(path)]
    return images, unlisted


def _images_from_list(list_file: Path, base: Path) -> list[Path]:
    """The images a list names, as Ultralytics reads it: only the ends of the whole text are trimmed, so a line with a space
    after its suffix names no image, and one with a space or a byte order mark before its path names another file."""
    images = []
    for entry in read_text(list_file, keep_mark=True).strip().splitlines():
        if "\0" in entry or f".{entry.rpartition('.')[2].lower()}" not in IMAGE_SUFFIXES:
            continue
        path = Path(entry)
        if entry.startswith("./"):
            path = list_file.parent / entry[2:]
        elif not path.is_absolute():
            path = base / path
        images.append(path)
    return images


def _split_path(base: Path, entry: Any) -> Path:
    """The path of a split. Ultralytics drops a leading ../ when nothing exists there, as in Roboflow's exports."""
    path = base / str(entry)
    if isinstance(entry, str) and entry.startswith("../") and not (os.path.exists(path) or status_denied(path)):
        return base / entry[3:]
    return path


def _split_paths(base: Path, entry: Any) -> list[Path]:
    return [base / str(item) for item in entry] if isinstance(entry, list) else [_split_path(base, entry)]


def _unique_images(images: list[Path]) -> tuple[Path, ...]:
    """The paths in order, one for each image and label file: a file listed twice is one image, while two links to
    one file with a label each are two."""
    unique = {(os.path.realpath(path), os.path.realpath(label_path(path))): path
              for path in sorted(images, key=str, reverse=True)}
    return tuple(sorted(unique.values(), key=str))


def _resolve_split(root: Path, base: Path, name: str, entry: Any, source: str) -> Split:
    images: list[Path] = []
    unreadable = 0
    for path in _split_paths(base, entry):
        if not is_within(path, root):
            raise DatasetRefused(f"{name} split path in {source} is outside the project root")
        path = path.resolve()
        if status_denied(path):
            raise DatasetRefused(f"{name} split path in {source} could not be read")
        if path.is_dir():
            found, unlisted = _images_in(path, root)
            images += found
            unreadable += unlisted
        elif path.suffix == ".txt" and contained_file(path, root):
            if not is_readable(path):
                raise DatasetRefused(f"{name} split path in {source} could not be read")
            images += _images_from_list(path, base)
        elif _is_image(path) and contained_file(path, root):
            images.append(path)
        elif path.is_file():
            raise DatasetRefused(f"{name} split path in {source} is not a readable image or image list inside the project")
        else:
            raise DatasetRefused(f"{name} split path in {source} does not exist")
        if len(images) > MAX_IMAGES:
            raise DatasetRefused(f"{name} split has more than {MAX_IMAGES} images")
    readable = [path for path in images if contained_file(path, root) and is_readable(path)]
    unreadable += len(set(images) - set(readable))
    return Split(name=name, base=base, images=_unique_images(readable), listings=tuple(sorted(readable, key=str)),
                 unreadable=unreadable)


def label_path(image: Path) -> Path:
    parts = list(image.parts)
    for index in range(len(parts) - 1, -1, -1):
        if parts[index] == "images":
            parts[index] = "labels"
            break
    return Path(*parts).with_suffix(".txt")


def _polygon_box(values: list[float]) -> list[float] | None:
    """Center and size of the bounding box of a polygon's points, as Ultralytics reads segment and obb labels."""
    if len(values) % 2:
        return None
    xs, ys = values[0::2], values[1::2]
    return [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys)]


def _checked_values(values: list[float], field_count: int, keypoints: tuple[int, int] | None) -> list[float] | None:
    """The values of a label line that must lie within [0, 1], as Ultralytics checks them, or None when the line has
    the wrong number of values. A pose line (the dataset declares kpt_shape) is a box and keypoints: its keypoint
    coordinates are checked and no value may be negative. A line of more than 6 fields is a polygon (segment) or four
    corners (obb), checked by the center and size of its bounding box, so corners just outside the image are valid.
    Any other line is a box (x, y, w, h)."""
    if keypoints:
        count, dims = keypoints
        if len(values) != 4 + count * dims or min(values) < 0:
            return None
        return [v for i, v in enumerate(values[4:]) if i % dims < 2]
    if field_count > POLYGON_MIN_FIELDS:
        return _polygon_box(values)
    return values if len(values) == 4 else None


def _parse_label_line(line: str, class_count: int, keypoints: tuple[int, int] | None) -> tuple[int, bytes] | None:
    """The class of a valid label line and its values as the float32 numbers Ultralytics compares lines by, or None."""
    fields = line.split()
    if len(fields) < 5:
        return None
    try:
        class_value = float(fields[0])
        values = [float(v) for v in fields[1:]]
    except ValueError:
        return None
    if not all(map(math.isfinite, values)) or not class_value.is_integer() or not 0 <= class_value < class_count:
        return None
    checked = _checked_values(values, len(fields), keypoints)
    if checked is None or any(not 0.0 <= c <= 1.0 for c in checked):
        return None
    return int(class_value), array("f", values).tobytes()


def _mixes_boxes_and_polygons(lines: list[str]) -> bool:
    """Whether a label file holds both box and polygon lines, for which Ultralytics leaves the image out."""
    fields = {len(line.split()) for line in lines}
    return BOX_FIELDS in fields and max(fields) > POLYGON_MIN_FIELDS


class UnreadableLabel(Exception):
    """An image's label file exists but is outside the project, protected, or cannot be read."""


def label_file(image: Path, root: Path) -> Path | None:
    """An image's label file, or None if it has none. Raises UnreadableLabel."""
    label = label_path(image)
    if status_denied(label):
        raise UnreadableLabel
    if not os.path.isfile(label):
        return None
    if not contained_file(label, root):
        raise UnreadableLabel
    return label


def _read_label(image: Path, root: Path) -> str | None:
    """The text of an image's label file, or None if it has none. A byte order mark stays in it, since most Ultralytics
    releases leave the image out for it. Raises UnreadableLabel."""
    label = label_file(image, root)
    try:
        return None if label is None else read_text(label, keep_mark=True)
    except ValueError as error:
        raise UnreadableLabel from error


BYTE_ORDER_MARK = "\ufeff"


def class_values(label: str) -> frozenset[float]:
    """The finite numbers that the lines of a label file start with, after a byte order mark if it has one."""
    found = set()
    for line in label.removeprefix(BYTE_ORDER_MARK).splitlines():
        try:
            found.add(float(line.split()[0]))
        except (IndexError, ValueError):
            continue
    return frozenset(filter(math.isfinite, found))


def _unnamed_class_mark(ids: frozenset[float], class_count: int) -> str:
    """The mark of a label file with a class id that the dataset YAML does not name, or "". Ultralytics before 8.3.66
    accepts the id equal to the number of classes, so that one has a mark of its own."""
    largest = max((value for value in ids if value >= class_count), default=None)
    if largest is None:
        return ""
    return "\tunnamed class" if largest > class_count else "\tunnamed class equal to the number of classes"


def _profile_split(
    split: Split, root: Path, names: list[str], counts: Counter, keypoints: tuple[int, int] | None
) -> dict[str, int]:
    labels = empty = malformed = unnamed = unreadable = 0
    for image in split.images:
        try:
            text = _read_label(image, root)
        except UnreadableLabel:
            unreadable += 1
            continue
        if text is None:
            continue
        labels += 1
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if not lines:
            empty += 1
            continue
        parsed = [_parse_label_line(ln, len(names), keypoints) for ln in lines]
        valid = [label for label in parsed if label is not None]
        if len(valid) != len(parsed) or (keypoints is None and _mixes_boxes_and_polygons(lines)):
            malformed += 1
            unnamed += bool(_unnamed_class_mark(class_values(text), len(names)))
            continue
        counts.update(names[cls] for cls, _ in set(valid))
    left_out = {"unreadable_images": split.unreadable, "unreadable_labels": unreadable,
                "repeated_listings": len(split.listings) - len(split.images), "unnamed_class_labels": unnamed}
    return {"images": len(split.images), "labels": labels, "empty_labels": empty, "malformed_labels": malformed,
            **{name: count for name, count in left_out.items() if count}}


def _display(split: Split, image: Path) -> str:
    images_dir = (split.base / "images" / split.name).resolve()
    rel = image.relative_to(images_dir) if image.is_relative_to(images_dir) else Path(image.name)
    return f"{split.name}/{rel.as_posix()}"


def _hash(path: Path, cache: dict[Path, str]) -> str:
    if path not in cache:
        cache[path] = sha256_file(path)
    return cache[path]


def _split_sets(groups: Iterable[set[str]]) -> list[list[str]]:
    """The distinct sets of splits that share an image or a session, so a leak is tied only to the splits it joins."""
    return [list(names) for names in sorted({tuple(sorted(group)) for group in groups})]


def _overlaps(splits: list[Split], shared: Counter[tuple[str, str]]) -> list[dict[str, Any]]:
    """How many images of a split are also in another, from the counts by both names."""
    sizes = {split.name: len(split.images) for split in splits}
    return [{"split": name, "other": other, "images": shared[name, other], "of": sizes[name]}
            for name, other in OVERLAPS if shared[name, other]]


def duplicate_finding(splits: list[Split], cache: dict[Path, str]) -> dict[str, Any] | None:
    by_size: dict[int, list[tuple[Split, Path]]] = defaultdict(list)
    for split in splits:
        for image in split.images:
            by_size[image.stat().st_size].append((split, image))
    by_hash: dict[str, list[tuple[Split, Path]]] = defaultdict(list)
    for group in by_size.values():
        if len({s.name for s, _ in group}) > 1:
            for split, image in group:
                by_hash[_hash(image, cache)].append((split, image))
    groups = [g for g in by_hash.values() if len({s.name for s, _ in g}) > 1]
    if not groups:
        return None
    shared = Counter((split.name, other) for group in groups for split, _ in group
                     for other in {s.name for s, _ in group} - {split.name})
    examples = sorted(" = ".join(sorted(_display(s, image) for s, image in group)) for group in groups)
    return {"check": "exact_duplicate", "severity": "ERROR", "count": len(groups), "examples": examples[:MAX_EXAMPLES],
            "splits": sorted({s.name for group in groups for s, _ in group}),
            "split_sets": _split_sets({s.name for s, _ in group} for group in groups),
            "overlaps": _overlaps(splits, shared)}


def source_finding(splits: list[Split]) -> dict[str, Any] | None:
    """Pictures of which Roboflow's export put different versions into more than one split. It names a version after the picture:
    street_jpg.rf.<hash>.jpg. Files of one name are left to duplicate_finding."""
    versions: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for split in splits:
        for image in split.images:
            if version := ROBOFLOW_VERSION.fullmatch(image.stem):
                versions[version.group(1)][split.name].append(image.name)
    shared: Counter[tuple[str, str]] = Counter()
    joined: dict[str, set[str]] = defaultdict(set)
    for picture, found_in in versions.items():
        for name, other in ((a, b) for a in found_in for b in found_in if a != b):
            if count := sum(any(file != another for another in found_in[other]) for file in found_in[name]):
                shared[name, other] += count
                joined[picture] |= {name, other}
    if not joined:
        return None
    return {"check": "shared_source_image", "severity": "WARNING", "count": len(joined), "examples": sorted(joined)[:MAX_EXAMPLES],
            "splits": sorted(set().union(*joined.values())), "split_sets": _split_sets(joined.values()),
            "overlaps": _overlaps(splits, shared)}


def session_finding(splits: list[Split], pattern: str, explicit: bool) -> dict[str, Any] | None:
    """Sessions found in more than one split. The default pattern needs 2+ sessions to avoid matching a shared prefix."""
    regex = re.compile(pattern)
    sessions: dict[str, set[str]] = defaultdict(set)
    for split in splits:
        for image in split.images:
            match = regex.match(image.stem)
            if match and match.group(1):
                sessions[match.group(1)].add(split.name)
    if not explicit and len(sessions) < 2:
        return None
    overlapping = sorted(s for s, found_in in sessions.items() if len(found_in) > 1)
    if not overlapping:
        return None
    return {"check": "session_overlap", "severity": "WARNING", "count": len(overlapping),
            "examples": overlapping[:MAX_EXAMPLES], "splits": sorted({n for s in overlapping for n in sessions[s]}),
            "split_sets": _split_sets(sessions[s] for s in overlapping)}


def _read_split(split: Split, root: Path, class_count: int, cache: dict[Path, str]) -> CurrentSplit:
    """Digest of the evaluation set: relative path, image bytes, and label text of every listing, since an image listed
    twice is evaluated twice. The label files with a class id that the dataset YAML does not name have a digest of their
    own, since training leaves their images out and the files do not show that. Raises DatasetRefused when a file cannot be
    read, since the hash would not say which images and labels were evaluated."""
    entries, unnamed = [], []
    label_files: set[LabelFile] = set()
    unreadable = split.unreadable
    for image in split.listings:
        try:
            label = _read_label(image, root)
        except UnreadableLabel:
            unreadable += 1
            continue
        path = image.resolve()
        rel = path.relative_to(split.base).as_posix() if path.is_relative_to(split.base) else path.name
        label_digest = sha256_lines([label]) if label is not None else "-"
        entries.append(f"{rel}\t{_hash(image, cache)}\t{label_digest}")
        file = LabelFile(class_values(label or ""), (label or "").startswith(BYTE_ORDER_MARK))
        label_files.add(file)
        if mark := _unnamed_class_mark(file.class_ids, class_count):
            unnamed.append(rel + mark)
    if unreadable:
        raise DatasetRefused(f"{unreadable} file(s) of the {split.name} split cannot be read ({UNREADABLE}), so it has no "
                             "split hash")
    return CurrentSplit(sha256_lines(sorted(entries)), sha256_lines(sorted(unnamed)) if unnamed else NO_UNNAMED_CLASSES,
                        frozenset(label_files), class_count)


def current_split(split: Split | None, root: Path, class_count: int, cache: dict[Path, str]) -> CurrentSplit | None:
    """A split as it is now, or None when it is not given or one of its files cannot be read. cache holds the digests of
    the images already read."""
    try:
        return _read_split(split, root, class_count, cache) if split else None
    except DatasetRefused:
        return None


def holds_unnamed_classes(split: Split | None, root: Path, class_count: int) -> bool:
    """Whether a label file of a split holds a class id that the dataset YAML does not name. No image is read, and a label file
    that cannot be read shows nothing."""
    for image in split.images if split else ():
        try:
            text = _read_label(image, root)
        except UnreadableLabel:
            continue
        if _unnamed_class_mark(class_values(text or ""), class_count):
            return True
    return False


def unnamed_val_splits(root: Path, data_yamls: Iterable[Path]) -> list[CurrentSplit]:
    """The val splits of these dataset YAMLs, as they are now, whose label files hold class ids that their YAML does not name.
    No other split has to be readable, and the images are read only of such a split."""
    root = Path(root).resolve()
    named: dict[tuple[Split | None, int], None] = {}
    for data_yaml in data_yamls:
        try:
            names, splits, _ = _load_splits(root, data_yaml, ("val",))
        except DatasetRefused:
            continue
        named[_named(splits, "val"), len(names)] = None
    digests: dict[Path, str] = {}
    found = (current_split(val, root, count, digests) for val, count in named if holds_unnamed_classes(val, root, count))
    return [split for split in found if split is not None]


def _named(splits: Sequence[Split], name: str) -> Split | None:
    return next((split for split in splits if split.name == name), None)


def _keypoint_shape(content: dict[str, Any], source: str) -> tuple[int, int] | None:
    """The dataset's kpt_shape (keypoints per label, 2 or 3 values each), or None if it declares none."""
    if "kpt_shape" not in content:
        return None
    shape = content["kpt_shape"]
    if (not isinstance(shape, list) or len(shape) != 2 or any(type(v) is not int for v in shape)
            or shape[0] < 1 or shape[1] not in (2, 3)):
        raise DatasetRefused(f"{source} has a kpt_shape that is not [keypoints, 2 or 3]")
    return shape[0], shape[1]


def _load_splits(root: Path, data_yaml: Path,
                 wanted: Sequence[str] = SPLITS) -> tuple[list[str], list[Split], tuple[int, int] | None]:
    """Class names, the wanted splits, and the labels' keypoint shape (kpt_shape) if they carry keypoints."""
    try:
        content = load_yaml(data_yaml)
    except ValueError as error:
        raise DatasetRefused(str(error)) from error
    if not isinstance(content, dict):
        raise DatasetRefused(f"{data_yaml.name} is not a mapping")
    if "val" not in content and "validation" in content:
        content = {**content, "val": content["validation"]}
    names = _class_names(content)
    if names is None:
        raise DatasetRefused(f"{data_yaml.name} has no usable class names ('names', or their number 'nc')")
    names = list(distinct_class_names([dict(enumerate(names))])[0].values())
    base = _dataset_base(root, data_yaml, content)
    splits = [
        _resolve_split(root, base, name, content[name], data_yaml.name)
        for name in wanted if content.get(name)
    ]
    return names, splits, _keypoint_shape(content, data_yaml.name)


def class_count(data_yaml: Path) -> int | None:
    """The number of classes a dataset YAML declares, or None when it cannot be read or declares none."""
    try:
        content = load_yaml(data_yaml)
    except ValueError:
        return None
    names = _class_names(content) if isinstance(content, dict) else None
    return len(names) if names else None


def training_splits(root: Path, data_yaml: Path) -> tuple[Split, Split | None, int, tuple[int, int] | None]:
    """The resolved train and val splits of a dataset YAML, its number of classes and its kpt_shape. Raises DatasetRefused
    if it cannot be read or has no train split."""
    names, splits, keypoints = _load_splits(Path(root).resolve(), data_yaml)
    train = _named(splits, "train")
    if train is None:
        raise DatasetRefused(f"{data_yaml.name} has no train split")
    return train, _named(splits, "val"), len(names), keypoints


def split_hash(root: Path, data_yaml: Path, name: str) -> CurrentSplit:
    """One split of a dataset YAML with its hash, as the report computes that of val. Raises DatasetRefused."""
    root = Path(root).resolve()
    names, splits, _ = _load_splits(root, data_yaml)
    split = _named(splits, name)
    if split is None:
        raise DatasetRefused(f"{data_yaml.name} has no {name} split")
    return _read_split(split, root, len(names), {})


def current_val_split(root: Path, data_yaml: Path) -> CurrentSplit | None:
    """The val split of a dataset YAML as it is now, whether or not another split can be read, or None when it cannot be."""
    try:
        names, splits, _ = _load_splits(root, data_yaml, ("val",))
    except DatasetRefused:
        return None
    return current_split(_named(splits, "val"), root, len(names), {})


def _named_paths(entry: Any) -> set[str]:
    """The paths a split names, as written but for separators, a leading ./ and a trailing /."""
    entries = entry if isinstance(entry, list) else [entry]
    return {posixpath.normpath(item.replace("\\", "/")) for item in entries if isinstance(item, str) and item}


def _shown_path(path: str) -> str:
    """A path as the report may show it: one of another computer, which can hold a user's name, by its last name and the folders
    just above it that are named after a split or its content."""
    if not path.startswith("/") and not re.match(r"[A-Za-z]:", path):
        return path
    *folders, shown = path.split("/")
    while folders and folders[-1].lower() in SPLIT_FOLDERS:
        shown = f"{folders.pop()}/{shown}"
    return shown


def same_path_finding(data_yaml: Path) -> dict[str, Any] | None:
    """The train paths that a dataset YAML also names for another split: a leak that shows without the images."""
    try:
        content = load_yaml(data_yaml)
    except ValueError:
        return None
    if not isinstance(content, dict):
        return None
    named = {"train": content.get("train"), "val": content.get("val", content.get("validation")), "test": content.get("test")}
    train = _named_paths(named.pop("train"))
    shared = {name: paths for name, entry in named.items() if (paths := train & _named_paths(entry))}
    if not shared:
        return None
    both = sorted(set().union(*shared.values()))
    return {"check": "same_split_path", "severity": "ERROR", "count": len(both),
            "examples": [_shown_path(path) for path in both[:MAX_EXAMPLES]], "splits": sorted({"train", *shared}),
            "split_sets": [sorted({"train", name}) for name in shared]}


def _refused(root: Path, data_yaml: Path, refusal: DatasetRefused) -> DatasetAnalysis:
    """No profile, but the val split's hash if it can be read, since the refusal may be of another split, and what the file
    alone shows of a leak."""
    val = current_val_split(root, data_yaml)
    same = same_path_finding(data_yaml)
    return DatasetAnalysis(profile=None, findings=[same] if same else [], reason=str(refusal),
                           val_split_hash=val and val.split_hash, val_split=val)


def analyze_dataset(root: Path, data_yaml: Path, session_pattern: str | None = None) -> DatasetAnalysis:
    root = Path(root).resolve()
    try:
        names, splits, keypoints = _load_splits(root, data_yaml)
    except DatasetRefused as refusal:
        return _refused(root, data_yaml, refusal)

    counts: Counter = Counter({name: 0 for name in names})
    profile = {
        "format": "yolo",
        "source": relpath(data_yaml, root),
        "splits": {split.name: _profile_split(split, root, names, counts, keypoints) for split in splits},
        "class_counts": dict(counts),
    }
    cache: dict[Path, str] = {}
    findings = [
        f for f in (
            duplicate_finding(splits, cache),
            source_finding(splits),
            session_finding(splits, session_pattern or DEFAULT_SESSION_PATTERN, explicit=session_pattern is not None),
        ) if f
    ]
    val = current_split(_named(splits, "val"), root, len(names), cache)
    hashes = {"val_split_hash": val and val.split_hash, **({"val_unnamed_classes": val.unnamed_classes} if val else {})}
    return DatasetAnalysis(profile={**profile, **hashes}, findings=findings, val_split_hash=val and val.split_hash,
                           val_split=val)
