"""Data format parser: profile a COCO-format detection dataset and check its annotations (PRD §10.13).

Each split's annotation JSON and image directory come from `coco` in inspector.yaml. Detectron2 and MMDetection
register datasets in Python code, which is never read, so no path is guessed. Every path must stay inside the project.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import Any

from analyze_dataset import (
    DEFAULT_SESSION_PATTERN,
    MAX_EXAMPLES,
    MAX_IMAGES,
    SPLITS,
    DatasetAnalysis,
    DatasetRefused,
    Split,
    duplicate_finding,
    session_finding,
)
from common import contained_file, is_within, sha256_file, sha256_lines

MAX_ANNOTATION_BYTES = 512 * 1024 * 1024
BOUNDS_TOLERANCE = 1.0
SOURCE = "inspector.yaml: coco"
COCO_INPUT = "coco in inspector.yaml: each split's COCO annotation JSON and image directory, inside the project"
SEVERITY = {
    "missing_image_file": "ERROR",
    "orphan_annotation": "ERROR",
    "unknown_category": "ERROR",
    "duplicate_id": "ERROR",
    "invalid_box": "ERROR",
    "category_mismatch": "ERROR",
    "box_out_of_bounds": "WARNING",
    "class_absent": "WARNING",
}
IMAGE_KEYS = {"id": int, "file_name": str}
CATEGORY_KEYS = {"id": int, "name": str}


@dataclass
class _Issues:
    """Counts and examples per check, collected while the splits are read."""
    counts: Counter = field(default_factory=Counter)
    examples: dict[str, list[str]] = field(default_factory=dict)

    def add(self, check: str, example: str) -> None:
        self.counts[check] += 1
        items = self.examples.setdefault(check, [])
        if len(items) < MAX_EXAMPLES:
            items.append(example)

    def findings(self) -> list[dict[str, Any]]:
        return [{"check": check, "severity": severity, "count": self.counts[check], "examples": self.examples[check]}
                for check, severity in SEVERITY.items() if self.counts[check]]


@dataclass(frozen=True)
class _SplitData:
    name: str
    images_dir: Path
    files: dict[int, Path]
    profile: dict[str, Any]
    annotated: bool
    instances: Counter
    categories: frozenset[tuple[int, str]]
    names: dict[int, str]
    hash_entries: tuple[tuple[str, int, str], ...]

    @cached_property
    def class_counts(self) -> Counter:
        counts: Counter = Counter(dict.fromkeys(self.names.values(), 0))
        for identifier, count in self.instances.items():
            counts[self.names[identifier]] += count
        return counts


def _is(value: Any, kind: type | tuple[type, ...]) -> bool:
    return isinstance(value, kind) and not isinstance(value, bool)


def _load(root: Path, split: str, entry: dict[str, str]) -> tuple[dict[str, Any], Path]:
    annotations, images = root / entry["annotations"], root / entry["images"]
    if not contained_file(annotations, root):
        raise DatasetRefused(f"the {split} annotation file is missing, outside the project, or a protected file")
    if not is_within(images, root):
        raise DatasetRefused(f"the {split} image directory is not inside the project")
    if not images.is_dir():
        raise DatasetRefused(f"the {split} image directory does not exist")
    try:
        if annotations.stat().st_size > MAX_ANNOTATION_BYTES:
            raise DatasetRefused(f"the {split} annotation file is larger than {MAX_ANNOTATION_BYTES} bytes")
        content = json.loads(annotations.read_bytes())
    except OSError as error:
        raise DatasetRefused(f"the {split} annotation file could not be read") from error
    except (ValueError, RecursionError) as error:
        raise DatasetRefused(f"the {split} annotation file is not valid JSON") from error
    if not isinstance(content, dict):
        raise DatasetRefused(f"the {split} annotation file is not a JSON object")
    return content, images.resolve()


def _records(content: dict[str, Any], split: str, key: str, required: dict[str, type]) -> list[dict[str, Any]]:
    items = content.get(key, [] if key == "annotations" else None)
    if not isinstance(items, list):
        raise DatasetRefused(f"the {split} annotation file has no {key} list")
    for index, item in enumerate(items):
        if not isinstance(item, dict) or not all(_is(item.get(k), kind) for k, kind in required.items()):
            fields = " and ".join(f"{'an integer' if kind is int else 'a text'} {k}" for k, kind in required.items())
            raise DatasetRefused(f"the {split} annotation file: {key}/{index} needs {fields or 'to be an object'}")
    return items


def _duplicates(split: str, lists: dict[str, list[dict[str, Any]]], issues: _Issues) -> None:
    for key, items in lists.items():
        counts = Counter(item["id"] for item in items if _is(item.get("id"), int))
        for identifier, count in counts.items():
            for _ in range(count - 1):
                issues.add("duplicate_id", f"{split} {key} id {identifier}")


def _box(raw: Any) -> tuple[float, ...] | None:
    if not isinstance(raw, list) or len(raw) != 4 or not all(_is(v, (int, float)) for v in raw):
        return None
    try:
        box = tuple(float(v) for v in raw)
    except OverflowError:
        return None
    return box if all(math.isfinite(v) for v in box) and box[2] > 0 and box[3] > 0 else None


def _outside(box: tuple[float, ...], image: dict[str, Any]) -> bool:
    width, height = image.get("width"), image.get("height")
    if not (isinstance(width, (int, float)) and isinstance(height, (int, float))) or bool in (type(width), type(height)):
        return False
    try:
        width, height = float(width), float(height)
    except OverflowError:
        return False
    x, y, w, h = box
    return (x < -BOUNDS_TOLERANCE or y < -BOUNDS_TOLERANCE or x + w > width + BOUNDS_TOLERANCE
            or y + h > height + BOUNDS_TOLERANCE)


def _files(root: Path, split: str, images_dir: Path, images: list[dict[str, Any]], issues: _Issues) -> dict[int, Path]:
    files = {}
    for image in images:
        path = images_dir / image["file_name"]
        if is_within(path, images_dir) and contained_file(path, root):
            files[image["id"]] = path.resolve()
        else:
            issues.add("missing_image_file", f"{split}/{image['file_name']}")
    return files


def _annotation_label(split: str, index: int, annotation: dict[str, Any]) -> str:
    identifier = annotation.get("id")
    return f"{split} annotation {identifier}" if _is(identifier, int) else f"{split} annotations/{index}"


def _class_names(splits: list[dict[int, str]]) -> list[dict[int, str]]:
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


def _read_split(root: Path, split: str, entry: dict[str, str], issues: _Issues) -> _SplitData:
    content, images_dir = _load(root, split, entry)
    images = _records(content, split, "images", IMAGE_KEYS)
    categories = _records(content, split, "categories", CATEGORY_KEYS)
    annotated = "annotations" in content
    annotations = _records(content, split, "annotations", {})
    if len(images) > MAX_IMAGES:
        raise DatasetRefused(f"the {split} split has more than {MAX_IMAGES} images")
    _duplicates(split, {"images": images, "categories": categories, "annotations": annotations}, issues)
    by_id = {image["id"]: image for image in images}
    names = {c["id"]: c["name"] for c in categories}
    hashed_names = _class_names([names])[0]
    instances: Counter = Counter()
    boxes: dict[int, list[str]] = {}
    crowd = 0
    for index, annotation in enumerate(annotations):
        label = _annotation_label(split, index, annotation)
        image_id, category_id = annotation.get("image_id"), annotation.get("category_id")
        image = by_id.get(image_id) if _is(image_id, int) else None
        if image is None:
            issues.add("orphan_annotation", label)
            continue
        hashed_name = hashed_names.get(category_id) if isinstance(category_id, int) and not isinstance(category_id, bool) else None
        if hashed_name is None:
            issues.add("unknown_category", label)
            continue
        box = _box(annotation.get("bbox"))
        if box is None:
            issues.add("invalid_box", label)
            continue
        if _outside(box, image):
            issues.add("box_out_of_bounds", label)
        is_crowd = annotation.get("iscrowd") == 1
        crowd += is_crowd
        instances[category_id] += 1
        boxes.setdefault(image["id"], []).append(json.dumps([hashed_name, box, is_crowd]))
    profile: dict[str, Any] = {"images": len(images), "annotations_provided": annotated, "annotated_images": len(boxes),
                               "background_images": len(images) - len(boxes),
                               "instances": sum(len(b) for b in boxes.values()), "crowd_instances": crowd}
    if not annotated:
        profile |= dict.fromkeys(("annotated_images", "background_images", "instances", "crowd_instances"))
    entries = tuple((image["file_name"], image["id"], sha256_lines(sorted(boxes.get(image["id"], []))))
                    for image in images)
    return _SplitData(split, images_dir, _files(root, split, images_dir, images, issues), profile, annotated, instances,
                      frozenset((c["id"], c["name"]) for c in categories), names, entries)


def _absent_classes(train: _SplitData, split: _SplitData) -> set[int]:
    """The train category ids with instances whose class has none in split. Ids that share a name are told apart only
    by what these two splits repeat: a name repeated in a third split says nothing about them."""
    own, names = _class_names([train.names, split.names])
    counts = replace(split, names=names).class_counts
    return {identifier for identifier, count in train.instances.items() if count and not counts.get(own[identifier])}


def _split_checks(splits: list[_SplitData], labels: list[dict[int, str]], issues: _Issues) -> None:
    """splits carry their own category names; labels are the names the report shows for them."""
    reference = splits[0].categories
    for split in splits[1:]:
        if split.categories != reference:
            issues.add("category_mismatch", split.name)
    train, shown = next(((s, names) for s, names in zip(splits, labels) if s.name == "train"), (None, {}))
    if train is None:
        return
    absent = {split.name: _absent_classes(train, split) for split in splits if split is not train and split.annotated}
    for identifier, name in shown.items():
        missing = [split for split, identifiers in absent.items() if identifier in identifiers]
        if missing:
            issues.add("class_absent", f"{name}: {', '.join(missing)}")


def _val_hash(split: _SplitData, cache: dict[Path, str]) -> str | None:
    """The evaluation-set digest, or None when an image id repeats or an image file is missing: then the files the
    entries point to, and so the set's content, are not known."""
    ids = [image_id for _, image_id, _ in split.hash_entries]
    if len(set(ids)) != len(ids) or any(image_id not in split.files for image_id in ids):
        return None

    def digest(path: Path) -> str:
        if path not in cache:
            cache[path] = sha256_file(path)
        return cache[path]
    return sha256_lines(sorted(f"{name}\t{digest(split.files[image_id])}\t{boxes}"
                               for name, image_id, boxes in split.hash_entries))


def _profile(splits: list[_SplitData], checks: list[dict[str, Any]], val_hash: str | None) -> dict[str, Any]:
    names = list(dict.fromkeys(name for split in splits for name in split.names.values()))
    totals: Counter = sum((split.class_counts for split in splits), Counter())
    return {"format": "coco", "source": SOURCE, "val_split_hash": val_hash,
            "splits": {split.name: split.profile for split in splits},
            "class_counts": {name: totals[name] for name in names}, "checks": checks}


def analyze_coco(root: Path, config: dict[str, dict[str, str]], session_pattern: str | None = None) -> DatasetAnalysis:
    """The profile, annotation checks, and cross-split leakage of the COCO splits named in inspector.yaml."""
    root = Path(root).resolve()
    issues = _Issues()
    try:
        splits = [_read_split(root, name, config[name], issues) for name in SPLITS if name in config]
    except DatasetRefused as refusal:
        return DatasetAnalysis(profile=None, reason=str(refusal))
    labels = _class_names([s.names for s in splits])
    _split_checks(splits, labels, issues)
    splits = [replace(s, names=names) for s, names in zip(splits, labels)]
    cache: dict[Path, str] = {}
    images = [Split(s.name, s.images_dir, tuple(sorted(set(s.files.values())))) for s in splits]
    val = next((s for s in splits if s.name == "val"), None)
    try:
        leakage = [f for f in (
            duplicate_finding(images, cache),
            session_finding(images, session_pattern or DEFAULT_SESSION_PATTERN, explicit=session_pattern is not None),
        ) if f]
        val_hash = _val_hash(val, cache) if val else None
    except OSError:
        return DatasetAnalysis(profile=None, reason="an image file named by the COCO annotations could not be read")
    return DatasetAnalysis(profile=_profile(splits, issues.findings(), val_hash), findings=leakage,
                           val_split_hash=val_hash)
