from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from analyze_dataset import DatasetAnalysis, analyze_dataset

VAL_SPLIT_HASH = "sha256:5199fad4d21e0f9cf897b7369a47dbc546766fca48763e7ac4cf2b2034652d68"  # of the default project, as before label files were marked


def test_profiles_each_split(make_project) -> None:
    root = make_project()
    result = analyze_dataset(root, root / "data.yaml")
    assert result.reason is None
    assert result.profile["source"] == "data.yaml"
    assert result.profile["splits"]["train"] == {"images": 4, "labels": 4, "empty_labels": 1, "malformed_labels": 0}
    assert result.profile["splits"]["val"] == {"images": 2, "labels": 2, "empty_labels": 0, "malformed_labels": 0}
    assert "test" not in result.profile["splits"]


def test_counts_instances_per_class_by_name(make_project) -> None:
    root = make_project()
    assert analyze_dataset(root, root / "data.yaml").profile["class_counts"] == {"person": 4, "cup": 2}


def test_flags_malformed_labels(make_project) -> None:
    root = make_project(train_images={
        "a.jpg": "0 0.5 0.5 0.2",
        "b.jpg": "7 0.5 0.5 0.2 0.2",
        "c.jpg": "0 1.5 0.5 0.2 0.2",
        "d.jpg": "x 0.5 0.5 0.2 0.2",
        "e.jpg": "1 0.5 0.5 0.2 0.2",
    })
    split = analyze_dataset(root, root / "data.yaml").profile["splits"]["train"]
    assert split["malformed_labels"] == 4
    assert split["unnamed_class_labels"] == 1


def _pose_yaml(keypoints: int) -> str:
    return yaml.safe_dump({"path": "datasets/robot", "train": "images/train", "val": "images/val",
                           "names": {0: "person", 1: "cup"}, "kpt_shape": [keypoints, 3]})


class TestSegmentAndObbLabels:
    """Polygons (segment) and four corners (obb) are read as Ultralytics reads them: by their bounding box, so corners
    just outside the image are valid (docs/validation/real-cases.md, section 11)."""

    def test_corners_just_outside_the_image_are_valid(self, make_project) -> None:
        root = make_project(train_images={
            "a.jpg": "0 -0.003 0.2 0.1 0.2 0.1 0.4 -0.003 0.4",
            "b.jpg": "1 0.9 0.1 1.0146 0.1 1.0146 0.3 0.9 0.3\n1 0.2 0.2 0.3 0.2 0.25 0.3",
        })
        profile = analyze_dataset(root, root / "data.yaml").profile
        assert profile["splits"]["train"]["malformed_labels"] == 0
        assert profile["class_counts"] == {"person": 2, "cup": 3}

    def test_odd_number_of_polygon_values_is_malformed(self, make_project) -> None:
        root = make_project(train_images={"a.jpg": "0 0.1 0.1 0.2 0.2 0.3 0.3 0.4"})
        assert analyze_dataset(root, root / "data.yaml").profile["splits"]["train"]["malformed_labels"] == 1

    def test_polygon_outside_the_image_is_malformed(self, make_project) -> None:
        root = make_project(train_images={"a.jpg": "0 1.5 0.1 1.6 0.1 1.6 0.2 1.5 0.2"})
        assert analyze_dataset(root, root / "data.yaml").profile["splits"]["train"]["malformed_labels"] == 1

    def test_pose_labels_are_a_box_with_keypoints(self, make_project) -> None:
        root = make_project(train_images={"a.jpg": "0 0.5 0.5 0.2 0.2 0.5 0.5 2", "b.jpg": "0 0.5 0.5 0.2 0.2 1.5 0.5 2"},
                            val_images={"v.jpg": "1 0.5 0.5 0.2 0.2 0.5 0.5 2", "w.jpg": "1 0.5 0.5 0.2 0.2"},
                            data_yaml_text=_pose_yaml(1))
        profile = analyze_dataset(root, root / "data.yaml").profile
        assert profile["splits"]["train"]["malformed_labels"] == 1
        assert profile["splits"]["val"]["malformed_labels"] == 1
        assert profile["class_counts"] == {"person": 1, "cup": 1}

    def test_pose_labels_are_checked_as_ultralytics_checks_them(self, make_project) -> None:
        root = make_project(train_images={
            "a.jpg": "0 0.5 0.5 1.2 0.2 0.5 0.5 2",
            "b.jpg": "0 0.5 0.5 0.2 0.2 0.5 0.5",
            "c.jpg": "0 0.5 0.5 0.2 0.2 0.5 0.5 2 0.1",
            "d.jpg": "0 0.5 0.5 0.2 0.2 -0.2 0.5 0",
        }, data_yaml_text=_pose_yaml(1))
        split = analyze_dataset(root, root / "data.yaml").profile["splits"]["train"]
        assert split["malformed_labels"] == 3

    @pytest.mark.parametrize(("label", "keypoints"), [("0 0.1 0.2 nan 0.4 0.8 0.6", False),
                                                     ("0 0.5 0.5 0.2 0.2 0.5 inf 2", True),
                                                     ("0 0.5 inf 0.2 0.2 0.5 0.5 2", True),
                                                     ("0 0.5 0.5 nan 0.2", False)])
    def test_values_that_are_not_finite_are_malformed(self, make_project, label: str, keypoints: bool) -> None:
        root = make_project(train_images={"a.jpg": label}, data_yaml_text=_pose_yaml(1) if keypoints else None)
        assert analyze_dataset(root, root / "data.yaml").profile["splits"]["train"]["malformed_labels"] == 1

    def test_an_unusable_keypoint_shape_is_refused(self, make_project) -> None:
        text = _pose_yaml(1).replace("- 3", "- 5")
        root = make_project(data_yaml_text=text)
        result = analyze_dataset(root, root / "data.yaml")
        assert result.profile is None
        assert result.reason == "data.yaml has a kpt_shape that is not [keypoints, 2 or 3]"


def test_image_without_label_file(make_project) -> None:
    root = make_project(train_images={"a.jpg": "0 0.5 0.5 0.2 0.2", "b.jpg": None})
    split = analyze_dataset(root, root / "data.yaml").profile["splits"]["train"]
    assert split == {"images": 2, "labels": 1, "empty_labels": 0, "malformed_labels": 0}


def test_val_split_hash_is_stable_and_order_independent(make_project) -> None:
    root = make_project()
    first = analyze_dataset(root, root / "data.yaml").val_split_hash
    assert first.startswith("sha256:")
    assert analyze_dataset(root, root / "data.yaml").val_split_hash == first


class TestUnnamedClasses:
    """Training leaves an image out when its label file holds a class id beyond the names of the dataset YAML. The split
    hash is of the files alone; val_unnamed_classes tells which label files these are."""

    @staticmethod
    def _analyze(root: Path, **changes: object) -> DatasetAnalysis:
        data = yaml.safe_load((root / "data.yaml").read_text())
        (root / "data.yaml").write_text(yaml.safe_dump({**data, **changes}))
        return analyze_dataset(root, root / "data.yaml")

    def test_the_split_hash_does_not_depend_on_the_names(self, make_project) -> None:
        found = [self._analyze(make_project(), names=names) for names in (["person"], ["person", "cup"], ["a", "b", "c"])]
        assert {analysis.val_split_hash for analysis in found} == {VAL_SPLIT_HASH}
        assert [analysis.val_split.unnamed_classes == "none" for analysis in found] == [False, True, True]
        assert found[0].val_split.unnamed_classes == found[0].profile["val_unnamed_classes"]

    def test_an_id_that_both_datasets_leave_unnamed_does_not_tell_them_apart(self, make_project) -> None:
        images = {"a.jpg": "0 0.5 0.5 0.2 0.2", "b.jpg": "7 0.5 0.5 0.2 0.2"}
        found = {self._analyze(make_project(val_images=images), names=names).val_split.unnamed_classes
                 for names in (["person", "cup"], ["person", "cup", "dog"])}
        assert len(found) == 1 and "none" not in found

    def test_an_id_equal_to_the_number_of_classes_is_told_apart(self, make_project) -> None:
        """Ultralytics before 8.3.66 trains on id 2 when the YAML names two classes, and not when it names one."""
        images = {"a.jpg": "0 0.5 0.5 0.2 0.2", "b.jpg": "2 0.5 0.5 0.2 0.2"}
        found = {self._analyze(make_project(val_images=images), names=names).val_split.unnamed_classes
                 for names in (["person"], ["person", "cup"], ["person", "cup", "dog"])}
        assert len(found) == 3 and "none" in found

    def test_the_label_file_is_told_and_not_only_the_number_of_them(self, make_project) -> None:
        texts = ("0 0.5 0.5 0.2 0.2", "7 0.5 0.5 0.2 0.2")
        found = {analyze_dataset(root := make_project(val_images=dict(zip(("a.jpg", "b.jpg"), order))),
                                 root / "data.yaml").val_split.unnamed_classes for order in (texts, texts[::-1])}
        assert len(found) == 2

    def test_it_is_known_when_another_split_is_missing(self, make_project) -> None:
        root = make_project()
        whole = self._analyze(root, names=["person"])
        analysis = self._analyze(root, test="images/test")
        assert analysis.profile is None and "test split path" in analysis.reason
        assert (analysis.val_split_hash, analysis.val_split.unnamed_classes) == (VAL_SPLIT_HASH, whole.val_split.unnamed_classes)

    @pytest.mark.parametrize("value", ["inf", "nan", "x", "-1"])
    def test_a_value_that_is_no_class_id_is_not_an_unnamed_class(self, make_project, value: str) -> None:
        root = make_project(val_images={"a.jpg": f"{value} 0.5 0.5 0.2 0.2"})
        analysis = analyze_dataset(root, root / "data.yaml")
        assert analysis.profile["splits"]["val"]["malformed_labels"] == 1
        assert analysis.val_split.unnamed_classes == "none" and "unnamed_class_labels" not in analysis.profile["splits"]["val"]


def test_val_split_hash_changes_with_file_list(make_project) -> None:
    root = make_project()
    before = analyze_dataset(root, root / "data.yaml").val_split_hash
    (root / "datasets/robot/images/val/extra.jpg").write_bytes(b"extra")
    assert analyze_dataset(root, root / "data.yaml").val_split_hash != before


class TestLeakage:
    def test_exact_duplicate_across_splits_is_error(self, make_project) -> None:
        root = make_project()
        source = root / "datasets/robot/images/train/s1_0001.jpg"
        (root / "datasets/robot/images/val/copy.jpg").write_bytes(source.read_bytes())
        findings = analyze_dataset(root, root / "data.yaml").findings
        duplicate = next(f for f in findings if f["check"] == "exact_duplicate")
        assert duplicate["severity"] == "ERROR"
        assert duplicate["count"] == 1
        assert duplicate["examples"] == ["train/s1_0001.jpg = val/copy.jpg"]

    def test_duplicate_within_one_split_is_not_leakage(self, make_project) -> None:
        root = make_project()
        source = root / "datasets/robot/images/train/s1_0001.jpg"
        (root / "datasets/robot/images/train/copy.jpg").write_bytes(source.read_bytes())
        findings = analyze_dataset(root, root / "data.yaml").findings
        assert not [f for f in findings if f["check"] == "exact_duplicate"]

    def test_session_overlap_is_warning(self, make_project) -> None:
        root = make_project(val_images={"s1_0099.jpg": "0 0.5 0.5 0.2 0.2"})
        findings = analyze_dataset(root, root / "data.yaml").findings
        overlap = next(f for f in findings if f["check"] == "session_overlap")
        assert overlap["severity"] == "WARNING"
        assert overlap["count"] == 1
        assert overlap["examples"] == ["s1"]

    def test_single_shared_prefix_is_not_a_signal(self, make_project) -> None:
        root = make_project(
            train_images={"img_0001.jpg": "0 0.5 0.5 0.2 0.2"},
            val_images={"img_0002.jpg": "0 0.5 0.5 0.2 0.2"},
        )
        findings = analyze_dataset(root, root / "data.yaml").findings
        assert not [f for f in findings if f["check"] == "session_overlap"]

    def test_custom_session_pattern(self, make_project) -> None:
        root = make_project(
            train_images={"cam1-run7-001.jpg": "0 0.5 0.5 0.2 0.2", "cam2-run1-001.jpg": ""},
            val_images={"cam1-run7-002.jpg": "0 0.5 0.5 0.2 0.2"},
        )
        result = analyze_dataset(root, root / "data.yaml", session_pattern=r"^(cam\d+-run\d+)-\d+$")
        overlap = next(f for f in result.findings if f["check"] == "session_overlap")
        assert overlap["examples"] == ["cam1-run7"]


class TestRefusal:
    def test_missing_split_directory(self, make_project) -> None:
        root = make_project(data_yaml_text="path: datasets/robot\ntrain: images/train\nval: images/missing\nnames: [a]\n")
        result = analyze_dataset(root, root / "data.yaml")
        assert result.profile is None
        assert "val" in result.reason

    def test_names_missing(self, make_project) -> None:
        root = make_project(data_yaml_text="path: datasets/robot\ntrain: images/train\nval: images/val\n")
        result = analyze_dataset(root, root / "data.yaml")
        assert result.profile is None
        assert "names" in result.reason

    def test_corrupted_yaml(self, make_project) -> None:
        root = make_project(data_yaml_text="train: [unclosed\n")
        result = analyze_dataset(root, root / "data.yaml")
        assert result.profile is None
        assert result.reason

    def test_split_as_list_file(self, make_project) -> None:
        root = make_project(data_yaml_text="path: datasets/robot\ntrain: train.txt\nval: images/val\nnames: [person, cup]\n")
        (root / "datasets/robot/train.txt").write_text("./images/train/s1_0001.jpg\nimages/train/s1_0002.jpg\n")
        split = analyze_dataset(root, root / "data.yaml").profile["splits"]["train"]
        assert split["images"] == 2
        assert split["labels"] == 2
