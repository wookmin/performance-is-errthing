"""Profile a YOLO-format dataset and check for leakage between splits.

Every path is resolved and must stay inside the project root; anything outside is refused or skipped.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from common import contained_file, is_within, load_yaml, read_text, relpath, sha256_file, sha256_lines

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".dng", ".mpo"}
SPLITS = ("train", "val", "test")
DEFAULT_SESSION_PATTERN = r"^(.+?)[_-]\d+$"
MAX_EXAMPLES = 10
MAX_IMAGES = 1_000_000
POLYGON_MIN_FIELDS = 6  # Ultralytics reads a label line with more fields than this as a polygon (segment, obb)


class DatasetRefused(Exception):
    """The dataset definition cannot be analyzed; the message is the reason."""


@dataclass(frozen=True)
class DatasetAnalysis:
    profile: dict[str, Any] | None
    findings: list[dict[str, Any]] = field(default_factory=list)
    val_split_hash: str | None = None
    reason: str | None = None


@dataclass(frozen=True)
class Split:
    name: str
    base: Path
    images: tuple[Path, ...]


def _class_names(names: Any) -> list[str] | None:
    if isinstance(names, list) and names:
        return [str(n) for n in names]
    if isinstance(names, dict) and names:
        try:
            return [str(names[k]) for k in sorted(names, key=int)]
        except (TypeError, ValueError):
            return None
    return None


def _dataset_base(root: Path, data_yaml: Path, content: dict[str, Any]) -> Path:
    path = content.get("path")
    base = data_yaml.parent if not path else Path(str(path))
    base = base if base.is_absolute() else data_yaml.parent / base
    if not is_within(base, root):
        raise DatasetRefused(f"dataset path in {data_yaml.name} is outside the project root")
    return base.resolve()


def _is_image(path: Path, root: Path) -> bool:
    return path.suffix.lower() in IMAGE_SUFFIXES and contained_file(path, root)


def _images_in(directory: Path, root: Path) -> list[Path]:
    return [p for p in directory.rglob("*") if _is_image(p, root)]


def _images_from_list(list_file: Path, base: Path, root: Path) -> list[Path]:
    images = []
    for line in read_text(list_file).splitlines():
        entry = line.strip()
        if not entry or "\0" in entry:
            continue
        path = Path(entry)
        if entry.startswith("./"):
            path = list_file.parent / entry[2:]
        elif not path.is_absolute():
            path = base / path
        if _is_image(path, root):
            images.append(path)
    return images


def _resolve_split(root: Path, base: Path, name: str, entry: Any, source: str) -> Split:
    images: list[Path] = []
    for item in entry if isinstance(entry, list) else [entry]:
        path = Path(str(item))
        path = path if path.is_absolute() else base / path
        if not is_within(path, root):
            raise DatasetRefused(f"{name} split path in {source} is outside the project root")
        if path.is_dir():
            images += _images_in(path, root)
        elif path.suffix == ".txt" and contained_file(path, root):
            images += _images_from_list(path, base, root)
        elif path.is_file():
            raise DatasetRefused(f"{name} split path in {source} is not a readable image list inside the project")
        else:
            raise DatasetRefused(f"{name} split path in {source} does not exist")
        if len(images) > MAX_IMAGES:
            raise DatasetRefused(f"{name} split has more than {MAX_IMAGES} images")
    unique = sorted({p.resolve() for p in images})
    return Split(name=name, base=base, images=tuple(unique))


def _label_path(image: Path) -> Path:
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


def _parse_label_line(line: str, class_count: int, keypoints: tuple[int, int] | None) -> int | None:
    """The class of a valid label line, or None."""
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
    return int(class_value)


def _read_label(image: Path, root: Path) -> str | None:
    label = _label_path(image)
    if not contained_file(label, root):
        return None
    try:
        return read_text(label)
    except ValueError:
        return None


def _profile_split(
    split: Split, root: Path, names: list[str], counts: Counter, keypoints: tuple[int, int] | None
) -> dict[str, int]:
    labels = empty = malformed = 0
    for image in split.images:
        text = _read_label(image, root)
        if text is None:
            continue
        labels += 1
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if not lines:
            empty += 1
            continue
        parsed = [_parse_label_line(ln, len(names), keypoints) for ln in lines]
        valid = [cls for cls in parsed if cls is not None]
        if len(valid) != len(parsed):
            malformed += 1
            continue
        counts.update(names[cls] for cls in valid)
    return {"images": len(split.images), "labels": labels, "empty_labels": empty, "malformed_labels": malformed}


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
    examples = sorted(" = ".join(sorted(_display(s, image) for s, image in group)) for group in groups)
    return {"check": "exact_duplicate", "severity": "ERROR", "count": len(groups), "examples": examples[:MAX_EXAMPLES],
            "splits": sorted({s.name for group in groups for s, _ in group}),
            "split_sets": _split_sets({s.name for s, _ in group} for group in groups)}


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


def _split_hash(split: Split, root: Path, cache: dict[Path, str]) -> str:
    """Digest of the evaluation set: relative path, image bytes, and label text of every image."""
    entries = []
    for image in split.images:
        rel = image.relative_to(split.base).as_posix() if image.is_relative_to(split.base) else image.name
        label = _read_label(image, root)
        label_digest = sha256_lines([label]) if label is not None else "-"
        entries.append(f"{rel}\t{_hash(image, cache)}\t{label_digest}")
    return sha256_lines(sorted(entries))


def _keypoint_shape(content: dict[str, Any], source: str) -> tuple[int, int] | None:
    """The dataset's kpt_shape (keypoints per label, 2 or 3 values each), or None if it declares none."""
    if "kpt_shape" not in content:
        return None
    shape = content["kpt_shape"]
    if (not isinstance(shape, list) or len(shape) != 2 or any(type(v) is not int for v in shape)
            or shape[0] < 1 or shape[1] not in (2, 3)):
        raise DatasetRefused(f"{source} has a kpt_shape that is not [keypoints, 2 or 3]")
    return shape[0], shape[1]


def _load_splits(root: Path, data_yaml: Path) -> tuple[list[str], list[Split], tuple[int, int] | None]:
    """Class names, splits, and the labels' keypoint shape (kpt_shape) if they carry keypoints."""
    try:
        content = load_yaml(data_yaml)
    except ValueError as error:
        raise DatasetRefused(str(error)) from error
    if not isinstance(content, dict):
        raise DatasetRefused(f"{data_yaml.name} is not a mapping")
    names = _class_names(content.get("names"))
    if names is None:
        raise DatasetRefused(f"{data_yaml.name} has no usable class names ('names')")
    base = _dataset_base(root, data_yaml, content)
    splits = [
        _resolve_split(root, base, name, content[name], data_yaml.name)
        for name in SPLITS if content.get(name)
    ]
    return names, splits, _keypoint_shape(content, data_yaml.name)


def train_split(root: Path, data_yaml: Path) -> Split:
    """The resolved train split of a dataset YAML. Raises DatasetRefused if it cannot be read or has none."""
    _, splits, _ = _load_splits(Path(root).resolve(), data_yaml)
    train = next((s for s in splits if s.name == "train"), None)
    if train is None:
        raise DatasetRefused(f"{data_yaml.name} has no train split")
    return train


def split_hash(root: Path, data_yaml: Path, name: str) -> str:
    """The hash of one split of a dataset YAML, as the report's val_split_hash computes it. Raises DatasetRefused."""
    root = Path(root).resolve()
    _, splits, _ = _load_splits(root, data_yaml)
    split = next((s for s in splits if s.name == name), None)
    if split is None:
        raise DatasetRefused(f"{data_yaml.name} has no {name} split")
    return _split_hash(split, root, {})


def analyze_dataset(root: Path, data_yaml: Path, session_pattern: str | None = None) -> DatasetAnalysis:
    root = Path(root).resolve()
    try:
        names, splits, keypoints = _load_splits(root, data_yaml)
    except DatasetRefused as refusal:
        return DatasetAnalysis(profile=None, reason=str(refusal))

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
            session_finding(splits, session_pattern or DEFAULT_SESSION_PATTERN, explicit=session_pattern is not None),
        ) if f
    ]
    val = next((s for s in splits if s.name == "val"), None)
    val_hash = _split_hash(val, root, cache) if val else None
    return DatasetAnalysis(profile={**profile, "val_split_hash": val_hash}, findings=findings, val_split_hash=val_hash)
