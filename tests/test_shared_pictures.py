"""What the report says of pictures that several splits share: how many of a split they are, and the versions of one picture that
Roboflow writes under names of their own (docs/validation/external-projects.md)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from analyze_dataset import analyze_dataset
from common import schema_errors
from generate_report import render_markdown
from test_progress import _inspect

BOX = "0 0.5 0.5 0.2 0.2"
IMAGES = "datasets/robot/images"


def _observation(report: dict, name: str) -> dict | None:
    return next((o for o in report["observations"] if o["id"] == name), None)


def _finding(root: Path, check: str) -> dict | None:
    return next((f for f in analyze_dataset(root, root / "data.yaml").findings if f["check"] == check), None)


def _with_test_split(root: Path, *names: str) -> Path:
    for name in names:
        for kind, text in (("images", f"test:{name}"), ("labels", BOX)):
            file = (root / "datasets/robot" / kind / "test" / name).with_suffix(".jpg" if kind == "images" else ".txt")
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(text, encoding="utf-8")
    data = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    (root / "data.yaml").write_text(yaml.safe_dump({**data, "test": "images/test"}), encoding="utf-8")
    return root


def _copy(root: Path, source: str, target: str) -> None:
    (root / IMAGES / target).write_bytes((root / IMAGES / source).read_bytes())


class TestHowManyImagesOfASplitAreShared:
    def test_each_split_is_counted_against_train(self, make_project) -> None:
        root = _with_test_split(make_project(), "t1.jpg", "t2.jpg")
        _copy(root, "train/s1_0001.jpg", "val/copy_a.jpg")
        _copy(root, "train/s1_0001.jpg", "val/copy_b.jpg")
        _copy(root, "train/s2_0001.jpg", "val/copy_c.jpg")
        _copy(root, "train/s2_0001.jpg", "test/copy_d.jpg")
        report = _inspect(root)
        assert schema_errors("report.schema.json", report) == []
        finding = _finding(root, "exact_duplicate")
        assert finding["count"] == 2
        assert finding["overlaps"] == [{"split": "val", "other": "train", "images": 3, "of": 5},
                                       {"split": "test", "other": "train", "images": 1, "of": 3},
                                       {"split": "test", "other": "val", "images": 1, "of": 3}]
        fact = _observation(report, "exact_duplicate")["fact"]
        assert "3 of the 5 val images are also in train" in fact
        assert "1 of the 3 test images is also in train" in fact
        assert "1 of the 3 test images is also in val" in fact

    def test_splits_that_share_nothing_are_not_named(self, make_project) -> None:
        root = _with_test_split(make_project(), "t1.jpg")
        _copy(root, "val/s3_0001.jpg", "test/copy.jpg")
        fact = _observation(_inspect(root), "exact_duplicate")["fact"]
        assert "1 of the 2 test images is also in val" in fact and "train" not in fact


def _version(source: str, letter: str, suffix: str = ".jpg") -> str:
    return f"{source}_jpg.rf.{letter * 32}{suffix}"


class TestVersionsOfOnePicture:
    def _project(self, make_project, val: list[str]) -> Path:
        train = [_version("street", "a"), _version("street", "b"), _version("yard", "c")]
        return make_project(train_images=dict.fromkeys(train, BOX), val_images=dict.fromkeys(val, BOX))

    def test_versions_in_train_and_val_are_reported(self, make_project) -> None:
        root = self._project(make_project, [_version("street", "d"), _version("yard", "e"), _version("hall", "f")])
        report = _inspect(root)
        assert schema_errors("report.schema.json", report) == []
        finding = _finding(root, "shared_source_image")
        assert (finding["severity"], finding["count"], finding["examples"]) == ("WARNING", 2, ["street_jpg", "yard_jpg"])
        assert finding["overlaps"] == [{"split": "val", "other": "train", "images": 2, "of": 3}]
        warning = _observation(report, "shared_source_image")
        assert warning["severity"] == "WARNING"
        assert "2 of the 3 val images are also in train as another version" in warning["fact"]
        assert any("same file name" in cause for cause in warning["possible_causes"])
        assert "shared_source_image" in render_markdown(report)

    @pytest.mark.parametrize("val", [
        [_version("hall", "d")],
        ["street_jpg.jpg", "street.jpg"],
        ["street_jpg.rf.short.jpg"],
    ])
    def test_other_names_are_not(self, make_project, val: list[str]) -> None:
        assert _finding(self._project(make_project, val), "shared_source_image") is None

    def test_an_identical_file_is_only_a_duplicate(self, make_project) -> None:
        root = self._project(make_project, [_version("hall", "d")])
        _copy(root, f"train/{_version('street', 'a')}", f"val/{_version('street', 'a')}")
        (root / IMAGES / "train" / _version("street", "b")).unlink()
        assert _finding(root, "exact_duplicate")["count"] == 1
        assert _finding(root, "shared_source_image") is None
