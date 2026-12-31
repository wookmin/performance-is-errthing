"""YOLO datasets as other tools write them. The expected counts are what Ultralytics 8.4.226 itself read from the same
layouts (docs/validation/real-cases.md, section 24)."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import ClassVar

import pytest
import yaml
from analyze_dataset import DatasetRefused, analyze_dataset, split_hash
from analyze_scaling import ScalingUnavailable
from detection_rules import _data_observations
from training_images import TrainingImages, count_train_images

STANDARD = "train: images/train\nval: images/val\nnames: [person, cup]\n"


def _trained_images(root: Path, args: dict) -> TrainingImages:
    return count_train_images(root, args, "results.csv", "detect", "8.4.226", {})



def _fill(images: Path, labels: Path, numbers: range, suffix: str = ".jpg") -> None:
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    for number in numbers:
        (images / f"im{number}{suffix}").write_bytes(f"image {number}".encode())
        (labels / f"im{number}.txt").write_text(f"{number % 2} 0.5 0.5 0.2 0.2\n")


def _standard(root: Path) -> Path:
    _fill(root / "images/train", root / "labels/train", range(6))
    _fill(root / "images/val", root / "labels/val", range(50, 54))
    return root


def _link_images(root: Path, split: str) -> None:
    pool = root / "pool"
    pool.mkdir(exist_ok=True)
    for image in sorted((root / "images" / split).iterdir()):
        image.rename(pool / image.name)
        image.symlink_to(Path("../../pool") / image.name)


def _write(root: Path, text: str = STANDARD) -> Path:
    data_yaml = root / "data.yaml"
    data_yaml.write_text(text)
    return data_yaml


def _linked_images(root: Path) -> Path:
    _standard(root)
    _link_images(root, "train")
    _link_images(root, "val")
    return _write(root)


def _linked_directory(root: Path) -> Path:
    _fill(root / "raw/a", root / "labels/train/a", range(6))
    _fill(root / "images/val", root / "labels/val", range(50, 54))
    (root / "images/train").mkdir()
    (root / "images/train/a").symlink_to(Path("../../raw/a"))
    return _write(root)


def _validation_key(root: Path) -> Path:
    return _write(_standard(root), STANDARD.replace("val:", "validation:"))


def _roboflow(root: Path) -> Path:
    _fill(root / "train/images", root / "train/labels", range(6))
    _fill(root / "valid/images", root / "valid/labels", range(50, 54))
    return _write(root, "train: ../train/images\nval: ../valid/images\nnc: 2\nnames: ['person', 'cup']\n")


def _roboflow_in_a_directory(root: Path) -> Path:
    (root / "export").mkdir()
    return _roboflow(root / "export")


def _hidden_files(root: Path) -> Path:
    _standard(root)
    (root / "images/train/._im0.jpg").write_bytes(b"resource fork")
    (root / "images/train/.trash").mkdir()
    (root / "images/train/.trash/old.jpg").write_bytes(b"old")
    return _write(root)


def _repeated_label_lines(root: Path) -> Path:
    _standard(root)
    for label in (root / "labels/train").iterdir():
        label.write_text(label.read_text() * 2 + label.read_text().replace("0.5 0.5", "0.50 0.5"))
    return _write(root)


@pytest.mark.parametrize("build", [_linked_images, _linked_directory, _validation_key, _roboflow,
                                   _roboflow_in_a_directory, _hidden_files, _repeated_label_lines])
def test_a_layout_is_read_as_ultralytics_reads_it(tmp_path: Path, build: Callable[[Path], Path]) -> None:
    result = analyze_dataset(tmp_path, build(tmp_path))
    assert result.profile is not None, result.reason
    clean = {"empty_labels": 0, "malformed_labels": 0}
    assert result.profile["splits"] == {"train": {"images": 6, "labels": 6, **clean}, "val": {"images": 4, "labels": 4, **clean}}
    assert result.profile["class_counts"] == {"person": 5, "cup": 5}
    assert result.val_split_hash is not None
    assert _data_observations(result.profile) == []


@pytest.mark.parametrize("suffix", [".avif", ".heic", ".heif", ".jp2", ".pfm", ".JPG"])
def test_every_format_an_ultralytics_release_reads_is_an_image(tmp_path: Path, suffix: str) -> None:
    _standard(tmp_path)
    _fill(tmp_path / "images/train", tmp_path / "labels/train", range(6, 9), suffix)
    profile = analyze_dataset(tmp_path, _write(tmp_path)).profile
    assert profile is not None and (profile["splits"]["train"]["images"], profile["splits"]["train"]["labels"]) == (9, 9)


def test_the_project_directory_can_be_a_split(tmp_path: Path) -> None:
    _standard(tmp_path)
    profile = analyze_dataset(tmp_path, _write(tmp_path, "train: .\nval: images/val\nnames: [person, cup]\n")).profile
    assert profile is not None and profile["splits"]["train"]["images"] == 10


def test_one_image_file_is_a_split(tmp_path: Path) -> None:
    data_yaml = _write(_standard(tmp_path), STANDARD.replace("images/val", "images/val/im50.jpg"))
    profile = analyze_dataset(tmp_path, data_yaml).profile
    assert profile is not None and profile["splits"]["val"]["images"] == 1


class TestClassNames:
    @pytest.mark.parametrize("count", ["2", "2.0", "'2'"])
    def test_a_class_count_without_names_numbers_the_classes(self, tmp_path: Path, count: str) -> None:
        data_yaml = _write(_standard(tmp_path), f"train: images/train\nval: images/val\nnc: {count}\n")
        profile = analyze_dataset(tmp_path, data_yaml).profile
        assert profile is not None and profile["class_counts"] == {"class_0": 5, "class_1": 5}

    @pytest.mark.parametrize("count", ["0", "-1", "1.5", "true", "x", "1000000000", "[2]"])
    def test_a_class_count_that_is_none_is_refused(self, tmp_path: Path, count: str) -> None:
        data_yaml = _write(_standard(tmp_path), f"train: images/train\nval: images/val\nnc: {count}\n")
        assert "no usable class names" in (analyze_dataset(tmp_path, data_yaml).reason or "")

    def test_two_classes_that_share_a_name_are_counted_apart(self, tmp_path: Path) -> None:
        profile = analyze_dataset(tmp_path, _write(_standard(tmp_path), STANDARD.replace("cup", "person"))).profile
        assert profile is not None and profile["class_counts"] == {"person (id 0)": 5, "person (id 1)": 5}


class TestSplitHash:
    def test_it_covers_the_labels_of_linked_images(self, tmp_path: Path) -> None:
        data_yaml = _linked_images(tmp_path)
        before = split_hash(tmp_path, data_yaml, "val")
        (tmp_path / "labels/val/im50.txt").write_text("1 0.1 0.1 0.05 0.05\n")
        assert split_hash(tmp_path, data_yaml, "val") != before

    def test_the_validation_key_names_the_val_split(self, tmp_path: Path) -> None:
        expected = split_hash(tmp_path, _write(_standard(tmp_path)), "val")
        assert split_hash(tmp_path, _write(tmp_path, STANDARD.replace("val:", "validation:")), "val") == expected


class TestWhatTheLoaderLeavesOut:
    """Ultralytics 8.4.226 kept 4 images of the plain list and 3 of each other one (real-cases.md, section 35)."""
    LINES = tuple(f"./images/val/im{i}.jpg" for i in range(50, 54))

    def _listed(self, root: Path, text: bytes) -> Path:
        _standard(root)
        (root / "val.txt").write_bytes(text)
        return _write(root, STANDARD.replace("images/val", "val.txt"))

    def test_a_line_with_a_space_after_its_suffix_names_no_image(self, tmp_path: Path) -> None:
        plain = split_hash(tmp_path, self._listed(tmp_path, "\n".join(self.LINES).encode()), "val")
        ends = split_hash(tmp_path, self._listed(tmp_path, ("  " + "\n".join(self.LINES) + " \n").encode()), "val")
        assert ends == plain
        spaced = self._listed(tmp_path, "\n".join([self.LINES[0], self.LINES[1] + " ", *self.LINES[2:]]).encode())
        assert analyze_dataset(tmp_path, spaced).profile["splits"]["val"]["images"] == 3
        assert split_hash(tmp_path, spaced, "val") != plain

    @pytest.mark.parametrize("text", ["\n".join([LINES[0], " " + LINES[1], *LINES[2:]]).encode(),
                                      b"\xef\xbb\xbf" + "\n".join(LINES).encode()])
    def test_a_line_that_names_a_missing_file_leaves_the_split_without_a_hash(self, tmp_path: Path, text: bytes) -> None:
        result = analyze_dataset(tmp_path, self._listed(tmp_path, text))
        assert result.val_split_hash is None and result.profile["splits"]["val"]["unreadable_images"] == 1

    def test_a_label_with_a_byte_order_mark_is_malformed_and_another_file(self, tmp_path: Path) -> None:
        data_yaml = _write(_standard(tmp_path))
        plain = split_hash(tmp_path, data_yaml, "val")
        label = tmp_path / "labels/val/im50.txt"
        label.write_bytes(b"\xef\xbb\xbf" + label.read_bytes())
        result = analyze_dataset(tmp_path, data_yaml)
        assert result.profile["splits"]["val"]["malformed_labels"] == 1
        assert result.val_split_hash != plain.split_hash


def test_a_leak_into_a_split_under_the_validation_key_is_found(tmp_path: Path) -> None:
    data_yaml = _validation_key(tmp_path)
    (tmp_path / "images/val/copy.jpg").write_bytes((tmp_path / "images/train/im0.jpg").read_bytes())
    assert [f["check"] for f in analyze_dataset(tmp_path, data_yaml).findings] == ["exact_duplicate"]


class TestPathsAboveTheDataset:
    def test_a_directory_that_exists_there_is_not_replaced(self, tmp_path: Path) -> None:
        """Ultralytics drops the leading ../ only when the path does not exist, so this run trained outside the project."""
        project = tmp_path / "project"
        project.mkdir()
        data_yaml = _roboflow(project)
        (tmp_path / "train/images").mkdir(parents=True)
        assert "outside the project" in (analyze_dataset(project, data_yaml).reason or "")


class TestFilesThatCannotBeRead:
    @staticmethod
    def _outside(tmp_path: Path) -> tuple[Path, Path]:
        project, outside = tmp_path / "project", tmp_path / "outside"
        project.mkdir()
        outside.mkdir()
        _standard(project)
        return project, outside

    @staticmethod
    def _linked_out(path: Path, outside: Path) -> None:
        path.rename(outside / path.name)
        path.symlink_to(outside / path.name)

    def test_images_linked_from_outside_are_counted_apart(self, tmp_path: Path) -> None:
        project, outside = self._outside(tmp_path)
        self._linked_out(project / "images/val/im50.jpg", outside)
        result = analyze_dataset(project, _write(project))
        assert result.profile is not None
        assert result.profile["splits"]["val"] == {"images": 3, "labels": 3, "empty_labels": 0, "malformed_labels": 0,
                                                   "unreadable_images": 1}
        assert result.val_split_hash is None
        assert [o["id"] for o in _data_observations(result.profile)] == ["unreadable_files"]
        with pytest.raises(DatasetRefused, match="1 file"):
            split_hash(project, project / "data.yaml", "val")

    def test_a_label_linked_from_outside_is_not_a_missing_label(self, tmp_path: Path) -> None:
        project, outside = self._outside(tmp_path)
        self._linked_out(project / "labels/val/im50.txt", outside)
        result = analyze_dataset(project, _write(project))
        assert result.profile is not None
        assert result.profile["splits"]["val"] == {"images": 4, "labels": 3, "empty_labels": 0, "malformed_labels": 0,
                                                   "unreadable_labels": 1}
        assert result.val_split_hash is None
        assert [o["id"] for o in _data_observations(result.profile)] == ["unreadable_files"]

    def test_a_label_that_links_to_itself_is_a_missing_label(self, tmp_path: Path) -> None:
        """Path.resolve raises for such a link before Python 3.13."""
        label = _standard(tmp_path) / "labels/val/im50.txt"
        label.unlink()
        label.symlink_to(label.name)
        profile = analyze_dataset(tmp_path, _write(tmp_path)).profile
        assert profile is not None and (profile["splits"]["val"]["images"], profile["splits"]["val"]["labels"]) == (4, 3)

    def test_listed_images_that_are_gone_are_counted(self, tmp_path: Path) -> None:
        _standard(tmp_path)
        (tmp_path / "train.txt").write_text("./images/train/im0.jpg\n./images/train/gone.jpg\n./notes.md\n/other/im9.jpg\n")
        profile = analyze_dataset(tmp_path, _write(tmp_path, STANDARD.replace("images/train", "train.txt"))).profile
        assert profile is not None
        assert (profile["splits"]["train"]["images"], profile["splits"]["train"]["unreadable_images"]) == (1, 2)

    def test_a_directory_linked_from_outside_is_not_listed(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        project, outside = self._outside(tmp_path)
        (outside / "secret.jpg").write_bytes(b"secret")
        (project / "images/train/more").symlink_to(outside)
        listed: list[Path] = []
        for name in ("listdir", "scandir"):
            original = getattr(os, name)
            monkeypatch.setattr(os, name, lambda path, original=original: (
                listed.append(Path(path).resolve()), original(path))[1])
        profile = analyze_dataset(project, _write(project)).profile
        assert profile is not None and profile["splits"]["train"]["unreadable_images"] == 1
        assert listed and outside.resolve() not in listed

    def test_directories_that_link_to_each_other_end(self, tmp_path: Path) -> None:
        _standard(tmp_path)
        for name, other in (("a", "b"), ("b", "a")):
            (tmp_path / "images/train" / name).mkdir()
            (tmp_path / "images/train" / name / "next").symlink_to(Path("..") / other, target_is_directory=True)
        (tmp_path / "images/train/up").symlink_to(Path(".."))
        profile = analyze_dataset(tmp_path, _write(tmp_path)).profile
        assert profile is not None and "unreadable_images" not in profile["splits"]["train"]


class TestFilesWithoutPermission:
    """A file that may not be read is counted as unreadable, never as missing, and does not stop the report."""

    def _val(self, root: Path) -> tuple[dict, str | None]:
        result = analyze_dataset(root, root / "data.yaml")
        assert result.profile is not None
        return result.profile["splits"]["val"], result.val_split_hash

    def test_an_image_is_counted_apart(self, tmp_path: Path, deny) -> None:
        _write(_standard(tmp_path))
        deny(tmp_path / "images/val/im50.jpg")
        assert self._val(tmp_path) == ({"images": 3, "labels": 3, "empty_labels": 0, "malformed_labels": 0,
                                        "unreadable_images": 1}, None)
        with pytest.raises(DatasetRefused, match="1 file"):
            split_hash(tmp_path, tmp_path / "data.yaml", "val")

    def test_a_train_image_makes_the_data_scale_unknown(self, tmp_path: Path, deny) -> None:
        _write(_standard(tmp_path))
        deny(tmp_path / "images/train/im0.jpg")
        with pytest.raises(ScalingUnavailable, match="1 train image"):
            _trained_images(tmp_path, {"data": "data.yaml"})

    @pytest.mark.parametrize("mode", [0, 0o600])
    def test_labels_in_a_closed_directory_are_not_missing_labels(self, tmp_path: Path, deny, mode: int) -> None:
        _write(_standard(tmp_path))
        deny(tmp_path / "labels/val", mode)
        assert self._val(tmp_path) == ({"images": 4, "labels": 0, "empty_labels": 0, "malformed_labels": 0,
                                        "unreadable_labels": 4}, None)

    def test_directories_in_a_closed_directory_are_counted(self, tmp_path: Path, deny) -> None:
        _fill(tmp_path / "images/train", tmp_path / "labels/train", range(6))
        _fill(tmp_path / "images/val/a", tmp_path / "labels/val/a", range(50, 54))
        _write(tmp_path)
        deny(tmp_path / "images/val", 0o600)
        profile, digest = self._val(tmp_path)
        assert profile["unreadable_images"] == 1 and digest is None

    def test_a_denied_file_that_is_not_an_image_changes_nothing(self, tmp_path: Path, deny_status) -> None:
        _write(_standard(tmp_path))
        (tmp_path / "images/val/readme.md").write_text("notes")
        expected = self._val(tmp_path)
        deny_status(tmp_path / "images/val/readme.md")
        assert expected[1] is not None and self._val(tmp_path) == expected

    def test_a_link_to_what_may_not_be_seen_is_counted(self, tmp_path: Path, deny) -> None:
        _write(_standard(tmp_path))
        _fill(tmp_path / "closed/more", tmp_path / "labels/val/more", range(60, 62))
        (tmp_path / "images/val/more").symlink_to(tmp_path / "closed/more", target_is_directory=True)
        deny(tmp_path / "closed")
        profile, digest = self._val(tmp_path)
        assert (profile["images"], profile["unreadable_images"], digest) == (4, 1, None)

    @pytest.mark.parametrize("train", ["images/train", "../images/train"])
    def test_a_split_that_cannot_be_reached_is_the_reason(self, tmp_path: Path, deny, train: str) -> None:
        _standard(tmp_path)
        (tmp_path / "config").mkdir()
        data_yaml = tmp_path / ("config/data.yaml" if train.startswith("..") else "data.yaml")
        data_yaml.write_text(STANDARD.replace("images/train", train))
        deny(tmp_path / "images", 0o600)
        assert analyze_dataset(tmp_path, data_yaml).reason == "train split path in data.yaml could not be read"

    def test_an_image_list_is_the_reason(self, tmp_path: Path, deny) -> None:
        _standard(tmp_path)
        (tmp_path / "train.txt").write_text("./images/train/im0.jpg\n")
        _write(tmp_path, STANDARD.replace("images/train", "train.txt"))
        deny(tmp_path / "train.txt")
        assert analyze_dataset(tmp_path, tmp_path / "data.yaml").reason == "train split path in data.yaml could not be read"


class TestDataScale:
    ARGS: ClassVar[dict[str, object]] = {"data": "data.yaml"}

    def test_images_are_counted_through_links(self, tmp_path: Path) -> None:
        _linked_images(tmp_path)
        assert _trained_images(tmp_path, self.ARGS)[0] == 6

    @pytest.mark.parametrize("change", ["deleted", "outside"])
    def test_a_run_whose_images_cannot_all_be_read_is_refused(self, tmp_path: Path, change: str) -> None:
        project = tmp_path / "project"
        project.mkdir()
        _standard(project)
        (project / "train.txt").write_text("".join(f"./images/train/im{n}.jpg\n" for n in range(6)))
        _write(project, STANDARD.replace("images/train", "train.txt"))
        image = project / "images/train/im0.jpg"
        image.rename(tmp_path / "im0.jpg")
        if change == "outside":
            image.symlink_to(tmp_path / "im0.jpg")
        with pytest.raises(ScalingUnavailable, match="1 train image") as refusal:
            _trained_images(project, self.ARGS)
        assert refusal.value.code == "unreadable_run"

    def test_two_directories_of_links_to_the_same_images_are_one_subset(self, tmp_path: Path) -> None:
        _fill(tmp_path / "pool", tmp_path / "labels/x", range(4))
        subsets = []
        for name in ("a", "b"):
            (tmp_path / "images" / name).mkdir(parents=True)
            for number in range(4):
                (tmp_path / "images" / name / f"{name}{number}.jpg").symlink_to(Path(f"../../pool/im{number}.jpg"))
            _write(tmp_path, yaml.safe_dump({"train": f"images/{name}", "val": "pool", "names": ["x"]}))
            subsets.append(_trained_images(tmp_path, self.ARGS))
        assert subsets[0] == subsets[1] and subsets[0][0] == 4

    def test_a_fraction_takes_the_first_images_by_their_link_names(self, tmp_path: Path) -> None:
        _fill(tmp_path / "pool", tmp_path / "labels/x", range(4))
        (tmp_path / "images/train").mkdir(parents=True)
        for number in range(4):
            (tmp_path / "images/train" / f"{9 - number}.jpg").symlink_to(Path(f"../../pool/im{number}.jpg"))
        (tmp_path / "last.txt").write_text("./pool/im2.jpg\n./pool/im3.jpg\n")
        _write(tmp_path, "train: images/train\nval: pool\nnames: [x]\n")
        half = _trained_images(tmp_path, {**self.ARGS, "fraction": 0.5})
        _write(tmp_path, "train: last.txt\nval: pool\nnames: [x]\n")
        assert half == _trained_images(tmp_path, self.ARGS)


class TestRepeatedListings:
    """Ultralytics 8.4.226 trains on and evaluates an image once per listing: [0, 1, 0] is three samples."""

    def _project(self, root: Path, val: tuple[int, ...] = (50, 51), train: tuple[int, ...] = (0, 1, 2, 3)) -> Path:
        _standard(root)
        for name, numbers in (("val", val), ("train", train)):
            (root / f"{name}.txt").write_text("".join(f"./images/{name}/im{n}.jpg\n" for n in numbers))
        return _write(root, "train: train.txt\nval: val.txt\nnames: [person, cup]\n")

    def test_the_hash_tells_how_often_an_image_is_listed(self, tmp_path: Path) -> None:
        listings = [(50, 51), (51, 50), (50, 51, 50), (50, 51, 51), (50, 51, 50, 51)]
        hashes = [split_hash(tmp_path / str(i), self._project(tmp_path / str(i), val), "val")
                  for i, val in enumerate(listings)]
        assert hashes[0] == hashes[1]
        assert len(set(hashes)) == len(listings) - 1

    def test_a_list_and_a_directory_of_the_same_images_share_a_hash(self, tmp_path: Path) -> None:
        listed = split_hash(tmp_path / "a", self._project(tmp_path / "a", (50, 51, 52, 53)), "val")
        assert listed == split_hash(tmp_path / "b", _write(_standard(tmp_path / "b")), "val")

    def test_the_profile_counts_images_once_and_says_how_many_listings_repeat(self, tmp_path: Path) -> None:
        data_yaml = self._project(tmp_path, (50, 51, 50, 50))
        splits = analyze_dataset(tmp_path, data_yaml).profile["splits"]
        assert (splits["val"]["images"], splits["val"]["labels"], splits["val"]["repeated_listings"]) == (2, 2, 2)
        assert "repeated_listings" not in splits["train"]
        [found] = [o for o in _data_observations(analyze_dataset(tmp_path, data_yaml).profile) if o["id"] == "repeated_listings"]
        assert "2 more time(s)" in found["fact"] and "val" in found["fact"]

    def test_a_fraction_is_taken_of_the_listings_and_the_scale_counts_images(self, tmp_path: Path) -> None:
        """Half of the sorted listings 0, 0, 0, 1, 2, 3 are three listings of one image."""
        self._project(tmp_path, train=(0, 1, 2, 3, 0, 0))
        trained = _trained_images(tmp_path, {"data": "data.yaml", "fraction": 0.5})
        assert trained.images == 1
        self._project(tmp_path / "once", train=(0,))
        assert trained.subset != _trained_images(tmp_path / "once", {"data": "data.yaml"}).subset


class TestMixedLabelFiles:
    """Ultralytics 8.4.226 leaves out an image whose label file holds a polygon line and a box line."""

    BOX, POLYGON = "0 0.5 0.5 0.2 0.2", "1 0.1 0.1 0.4 0.1 0.4 0.4"

    @pytest.mark.parametrize(("lines", "malformed"), [
        ((BOX, POLYGON), 1), ((POLYGON, BOX), 1), ((BOX, BOX), 0), ((POLYGON, POLYGON), 0)])
    def test_a_file_that_mixes_boxes_and_polygons_is_malformed(self, tmp_path: Path, lines: tuple[str, ...],
                                                               malformed: int) -> None:
        _standard(tmp_path)
        (tmp_path / "labels/val/im50.txt").write_text("\n".join(lines) + "\n")
        analysis = analyze_dataset(tmp_path, _write(tmp_path))
        assert analysis.profile["splits"]["val"]["malformed_labels"] == malformed
