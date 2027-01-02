"""COCO-format datasets for Detectron2 and MMDetection projects: image-annotation links, class distribution, invalid
boxes, and duplicates across splits. Paths come from `coco` in inspector.yaml; Python configs are never read."""

from __future__ import annotations

import json
import shutil
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
import yaml
from common import schema_errors
from conftest import SECRET_VALUE, FakeRunner, ProjectSpec, build_project
from generate_report import render_markdown
from run_inspection import inspect_project

NOW = datetime(2026, 12, 1, 7, 0, tzinfo=timezone.utc)
FIXTURES = Path(__file__).parent / "fixtures" / "frameworks"
CATEGORIES = [{"id": 1, "name": "person"}, {"id": 2, "name": "cup"}]


def _image(image_id: int, name: str) -> dict[str, Any]:
    return {"id": image_id, "file_name": name, "width": 100, "height": 100}


def _ann(ann_id: int, image_id: int, category_id: int, bbox: list[Any], crowd: int = 0) -> dict[str, Any]:
    return {"id": ann_id, "image_id": image_id, "category_id": category_id, "bbox": bbox, "iscrowd": crowd,
            "area": 1.0}


def _default() -> dict[str, dict[str, Any]]:
    return {
        "train": {"images": [_image(1, "a.jpg"), _image(2, "b.jpg"), _image(3, "c.jpg")],
                  "annotations": [_ann(1, 1, 1, [10, 10, 20, 20]), _ann(2, 1, 2, [0, 0, 50, 50]),
                                  _ann(3, 2, 1, [5, 5, 10, 10]), _ann(4, 2, 1, [0, 0, 30, 30], crowd=1)],
                  "categories": CATEGORIES},
        "val": {"images": [_image(1, "d.jpg"), _image(2, "e.jpg")],
                "annotations": [_ann(1, 1, 1, [1, 1, 10, 10]), _ann(2, 2, 2, [1, 1, 10, 10])],
                "categories": CATEGORIES},
    }


def _project(tmp_path: Path, splits: dict[str, dict[str, Any]] | None = None, *, skip_files: tuple[str, ...] = (),
             config: dict[str, Any] | None = None) -> Path:
    root = tmp_path / "project"
    shutil.copytree(FIXTURES / "detectron2", root)
    splits = _default() if splits is None else splits
    coco: dict[str, Any] = {}
    for split, content in splits.items():
        images = root / "data" / split
        images.mkdir(parents=True)
        for entry in content.get("images", []):
            name = entry.get("file_name", "")
            if name not in skip_files and "/" not in name:
                (images / name).write_bytes(f"{split}:{name}".encode())
        annotations = root / "annotations" / f"instances_{split}.json"
        annotations.parent.mkdir(exist_ok=True)
        annotations.write_text(json.dumps(content))
        coco[split] = {"annotations": f"annotations/instances_{split}.json", "images": f"data/{split}"}
    (root / "inspector.yaml").write_text(yaml.safe_dump({"version": 1, "coco": coco} | (config or {})))
    return root


def _report(root: Path) -> dict:
    report = inspect_project(root, runner=FakeRunner({}), reader=lambda _: None, now=lambda: NOW,
                             sleep=lambda _: None, system="Linux")
    assert schema_errors("report.schema.json", report) == []
    return report


def _checks(report: dict) -> dict[str, dict]:
    return {c["check"]: c for c in report["data_profile"]["checks"]}


def _observation(report: dict, check: str) -> dict:
    return next(o for o in report["observations"] if o["id"] == check)


class TestProfile:
    def test_clean_dataset_is_profiled(self, tmp_path: Path) -> None:
        report = _report(_project(tmp_path))
        profile = report["data_profile"]
        assert profile["format"] == "coco" and profile["source"] == "inspector.yaml: coco"
        assert profile["splits"]["train"] == {"images": 3, "annotations_provided": True, "annotated_images": 2, "background_images": 1,
                                              "instances": 4, "crowd_instances": 1}
        assert profile["splits"]["val"] == {"images": 2, "annotations_provided": True, "annotated_images": 2, "background_images": 0,
                                            "instances": 2, "crowd_instances": 0}
        assert profile["class_counts"] == {"person": 4, "cup": 2}
        assert profile["val_split_hash"].startswith("sha256:")
        assert profile["checks"] == [] and report["leakage_findings"] == []
        assert "data_profile_unavailable" not in report

    def test_markdown_shows_the_coco_profile(self, tmp_path: Path) -> None:
        markdown = render_markdown(_report(_project(tmp_path)))
        assert "| Split | Images | Annotated | Background | Instances | Crowd |" in markdown
        assert "| train | 3 | 2 | 1 | 4 | 1 |" in markdown and "person: 4" in markdown

    def test_val_split_hash_follows_annotations_and_bytes(self, tmp_path: Path) -> None:
        root = _project(tmp_path)
        original = _report(root)["data_profile"]["val_split_hash"]
        assert _report(root)["data_profile"]["val_split_hash"] == original
        (root / "data" / "val" / "d.jpg").write_bytes(b"changed")
        changed_bytes = _report(root)["data_profile"]["val_split_hash"]
        (root / "data" / "val" / "d.jpg").write_bytes(b"val:d.jpg")
        content = _default()["val"]
        content["annotations"][0]["bbox"] = [2, 2, 10, 10]
        (root / "annotations" / "instances_val.json").write_text(json.dumps(content))
        changed_box = _report(root)["data_profile"]["val_split_hash"]
        assert len({original, changed_bytes, changed_box}) == 3

    @pytest.mark.parametrize("skip", [("d.jpg", "e.jpg"), ("d.jpg",)])
    def test_no_val_split_hash_when_val_images_are_missing(self, tmp_path: Path, skip: tuple[str, ...]) -> None:
        report = _report(_project(tmp_path, skip_files=skip))
        assert report["data_profile"]["val_split_hash"] is None
        assert "missing_image_file" in _checks(report)

    @pytest.mark.parametrize("skip", [("e.jpg",), ()])
    def test_no_val_split_hash_when_val_image_ids_repeat(self, tmp_path: Path, skip: tuple[str, ...]) -> None:
        splits = _default()
        splits["val"]["images"][1]["id"] = 1
        report = _report(_project(tmp_path, splits, skip_files=skip))
        assert report["data_profile"]["val_split_hash"] is None
        assert "duplicate_id" in _checks(report)

    def test_test_split_without_annotations_is_accepted(self, tmp_path: Path) -> None:
        splits = _default() | {"test": {"images": [_image(1, "t.jpg")], "categories": CATEGORIES}}
        profile = _report(_project(tmp_path, splits))["data_profile"]
        test = profile["splits"]["test"]
        assert test["images"] == 1 and test["annotations_provided"] is False
        assert test["annotated_images"] is None and test["background_images"] is None and test["instances"] is None

    def test_split_without_annotations_is_not_checked_for_absent_classes(self, tmp_path: Path) -> None:
        splits = _default() | {"test": {"images": [_image(1, "t.jpg")], "categories": CATEGORIES}}
        report = _report(_project(tmp_path, splits))
        assert "class_absent" not in _checks(report)
        assert "not provided" in render_markdown(report)

    def test_empty_annotation_list_counts_background_images(self, tmp_path: Path) -> None:
        splits = _default() | {"test": {"images": [_image(1, "t.jpg")], "categories": CATEGORIES, "annotations": []}}
        test = _report(_project(tmp_path, splits))["data_profile"]["splits"]["test"]
        assert test["annotations_provided"] is True and test["background_images"] == 1


class TestChecks:
    def test_missing_image_file(self, tmp_path: Path) -> None:
        report = _report(_project(tmp_path, skip_files=("e.jpg",)))
        check = _checks(report)["missing_image_file"]
        assert check["severity"] == "ERROR" and check["count"] == 1 and check["examples"] == ["val/e.jpg"]
        assert _observation(report, "missing_image_file")["severity"] == "ERROR"

    def test_file_name_outside_the_image_directory_is_not_read(self, tmp_path: Path) -> None:
        splits = _default()
        splits["val"]["images"][1]["file_name"] = "../../.env"
        check = _checks(_report(_project(tmp_path, splits)))["missing_image_file"]
        assert check["count"] == 1

    def test_annotation_for_an_unknown_image_or_category(self, tmp_path: Path) -> None:
        splits = _default()
        splits["val"]["annotations"] += [_ann(3, 99, 1, [1, 1, 5, 5]), _ann(4, 1, 7, [1, 1, 5, 5])]
        checks = _checks(_report(_project(tmp_path, splits)))
        assert checks["orphan_annotation"]["count"] == 1 and checks["orphan_annotation"]["severity"] == "ERROR"
        assert checks["unknown_category"]["count"] == 1
        assert checks["orphan_annotation"]["examples"] == ["val annotation 3"]

    def test_duplicate_ids(self, tmp_path: Path) -> None:
        splits = _default()
        splits["train"]["images"][2]["id"] = 2
        splits["train"]["annotations"][3]["id"] = 1
        check = _checks(_report(_project(tmp_path, splits)))["duplicate_id"]
        assert check["severity"] == "ERROR" and check["count"] == 2

    @pytest.mark.parametrize("bbox", [[1, 1, 0, 5], [1, 1, 5, -2], [1, 1, 5], ["1", 1, 5, 5], [1, 1, float("nan"), 5]])
    def test_invalid_box(self, tmp_path: Path, bbox: list[Any]) -> None:
        splits = _default()
        splits["val"]["annotations"][0]["bbox"] = bbox
        report = _report(_project(tmp_path, splits))
        check = _checks(report)["invalid_box"]
        assert check["severity"] == "ERROR" and check["count"] == 1
        assert report["data_profile"]["class_counts"]["person"] == 3

    def test_huge_coordinates_do_not_stop_the_analysis(self, tmp_path: Path) -> None:
        splits = _default()
        splits["train"]["annotations"].append(_ann(9, 3, 1, [10 ** 400, 0, 1, 1]))
        splits["train"]["images"][2]["width"] = 10 ** 400
        splits["train"]["annotations"].append(_ann(10, 3, 1, [1, 1, 5, 5]))
        report = _report(_project(tmp_path, splits))
        assert _checks(report)["invalid_box"]["count"] == 1

    def test_box_outside_the_image(self, tmp_path: Path) -> None:
        splits = _default()
        splits["val"]["annotations"][0]["bbox"] = [90, 90, 20, 20]
        splits["val"]["annotations"][1]["bbox"] = [99.5, 0, 1, 1]
        check = _checks(_report(_project(tmp_path, splits)))["box_out_of_bounds"]
        assert check["severity"] == "WARNING" and check["count"] == 1

    def test_categories_differ_between_splits(self, tmp_path: Path) -> None:
        splits = _default()
        splits["val"]["categories"] = [{"id": 1, "name": "person"}, {"id": 3, "name": "cup"}]
        splits["val"]["annotations"][1]["category_id"] = 3
        check = _checks(_report(_project(tmp_path, splits)))["category_mismatch"]
        assert check["severity"] == "ERROR" and check["examples"] == ["val"]

    def test_class_absent_from_val(self, tmp_path: Path) -> None:
        splits = _default()
        splits["val"]["annotations"] = splits["val"]["annotations"][:1]
        report = _report(_project(tmp_path, splits))
        check = _checks(report)["class_absent"]
        assert check["severity"] == "WARNING" and check["examples"] == ["cup: val"]
        assert _observation(report, "class_absent")["severity"] == "WARNING"

    def test_a_class_absent_from_two_splits_is_one_class(self, tmp_path: Path) -> None:
        splits = _default()
        splits["val"]["annotations"] = [a for a in splits["val"]["annotations"] if a["category_id"] != 2]
        splits["test"] = deepcopy(splits["val"])
        report = _report(_project(tmp_path, splits))
        check = _checks(report)["class_absent"]
        assert (check["count"], check["examples"]) == (1, ["cup: val, test"])
        assert _observation(report, "class_absent")["fact"].startswith("1 class(es)")

    def test_ids_that_share_a_name_are_different_classes(self, tmp_path: Path) -> None:
        hashes = []
        for category in (1, 2):
            splits = _default()
            for split in splits.values():
                split["categories"] = [{"id": 1, "name": "dog"}, {"id": 2, "name": "dog"}]
            splits["val"]["annotations"] = splits["val"]["annotations"][:1]
            splits["val"]["annotations"][0]["category_id"] = category
            (tmp_path / str(category)).mkdir()
            profile = _report(_project(tmp_path / str(category), splits))["data_profile"]
            assert set(profile["class_counts"]) == {"dog (id 1)", "dog (id 2)"}
            assert _checks({"data_profile": profile})["class_absent"]["examples"] == [f"dog (id {3 - category}): val"]
            hashes.append(profile["val_split_hash"])
        assert hashes[0] != hashes[1]

    def test_a_shared_name_is_told_apart_in_a_split_that_has_only_one_of_its_ids(self, tmp_path: Path) -> None:
        splits = _default()
        splits["train"]["categories"] = [{"id": 1, "name": "dog"}, {"id": 2, "name": "dog"}]
        splits["val"]["categories"] = [{"id": 1, "name": "dog"}]
        splits["val"]["annotations"] = splits["val"]["annotations"][:1]
        profile = _report(_project(tmp_path, splits))["data_profile"]
        checks = _checks({"data_profile": profile})
        assert set(profile["class_counts"]) == {"dog (id 1)", "dog (id 2)"}
        assert (checks["class_absent"]["count"], checks["class_absent"]["examples"]) == (1, ["dog (id 2): val"])
        assert checks["category_mismatch"]["examples"] == ["val"]

    def test_a_name_repeated_only_in_test_does_not_change_what_val_holds(self, tmp_path: Path) -> None:
        splits = _default()
        train = [{"id": 1, "name": "person"}, {"id": 2, "name": "cup"}]
        splits["train"]["categories"] = train
        splits["val"]["categories"] = [{"id": 7, "name": "person"}, train[1]]
        splits["val"]["annotations"][0]["category_id"] = 7
        splits["test"] = {"images": [_image(1, "t.jpg")], "categories": [*train, {"id": 3, "name": "person"}]}
        assert "class_absent" not in _checks(_report(_project(tmp_path, splits)))

    def test_one_name_under_two_ids_in_different_splits_is_one_class(self, tmp_path: Path) -> None:
        splits = deepcopy(_default())
        splits["val"] = deepcopy(splits["val"])
        for item in (*splits["val"]["categories"], *splits["val"]["annotations"]):
            key = "id" if "name" in item else "category_id"
            item[key] += 10
        checks = _checks(_report(_project(tmp_path, splits)))
        assert "category_mismatch" in checks and "class_absent" not in checks

    def test_a_name_that_looks_like_a_told_apart_name_stays_its_own_class(self, tmp_path: Path) -> None:
        profiles = []
        for category in (1, 3):
            splits = _default()
            for split in splits.values():
                split["categories"] = [{"id": 1, "name": "dog"}, {"id": 2, "name": "dog"},
                                       {"id": 3, "name": "dog (id 1)"}]
            splits["val"]["annotations"][0]["category_id"] = category
            (tmp_path / str(category)).mkdir()
            profiles.append(_report(_project(tmp_path / str(category), splits))["data_profile"])
        assert len(profiles[0]["class_counts"]) == 3
        assert profiles[0]["class_counts"] != profiles[1]["class_counts"]
        assert profiles[0]["val_split_hash"] != profiles[1]["val_split_hash"]

    def test_identical_images_across_splits(self, tmp_path: Path) -> None:
        root = _project(tmp_path)
        shutil.copy(root / "data" / "train" / "a.jpg", root / "data" / "val" / "d.jpg")
        report = _report(root)
        assert report["leakage_findings"][0]["check"] == "exact_duplicate"
        assert _observation(report, "exact_duplicate")["severity"] == "ERROR"

    def test_a_copy_with_one_extra_byte_is_not_a_duplicate(self, tmp_path: Path) -> None:
        root = _project(tmp_path)
        copy = root / "data" / "val" / "d.jpg"
        copy.write_bytes((root / "data" / "train" / "a.jpg").read_bytes() + b"\0")
        report = _report(root)
        assert all(f["check"] != "exact_duplicate" for f in report["leakage_findings"])


class TestRefusals:
    @pytest.mark.parametrize("mutate, fragment", [
        (lambda root: (root / "annotations" / "instances_val.json").write_text(f"{{{SECRET_VALUE}"), "not valid JSON"),
        (lambda root: (root / "annotations" / "instances_val.json").write_text("[]"), "not a JSON object"),
        (lambda root: (root / "annotations" / "instances_val.json").write_text('{"images": [{"id": 1}]}'),
         "images/0"),
        (lambda root: (root / "annotations" / "instances_val.json").unlink(), "annotation file"),
        (lambda root: shutil.rmtree(root / "data" / "val"), "image directory"),
    ])
    def test_unreadable_split_is_unavailable_with_a_reason(self, tmp_path: Path, mutate, fragment: str) -> None:
        root = _project(tmp_path)
        mutate(root)
        report = _report(root)
        assert report["data_profile"] is None
        reason = report["data_profile_unavailable"]["reason"]
        assert fragment in reason and SECRET_VALUE not in reason

    def test_unreadable_annotation_file_leaves_the_report(self, tmp_path: Path,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
        root = _project(tmp_path)
        original = Path.read_bytes

        def read_bytes(path: Path) -> bytes:
            if path.name.startswith("instances_"):
                raise PermissionError("denied")
            return original(path)
        monkeypatch.setattr(Path, "read_bytes", read_bytes)
        report = _report(root)
        assert report["data_profile"] is None and "could not be read" in report["data_profile_unavailable"]["reason"]

    def test_unreadable_image_leaves_the_report(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        import coco_dataset

        def denied(_: Path) -> str:
            raise PermissionError("denied")
        monkeypatch.setattr(coco_dataset, "sha256_file", denied)
        report = _report(_project(tmp_path))
        assert report["data_profile"] is None and "could not be read" in report["data_profile_unavailable"]["reason"]

    def test_image_directory_that_cannot_be_reached_leaves_the_report(self, tmp_path: Path, deny) -> None:
        root = _project(tmp_path)
        deny(root / "data", 0o600)
        assert _report(root)["data_profile_unavailable"]["reason"] == "the train image directory could not be read"

    def test_oversize_annotation_file(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        import coco_dataset
        monkeypatch.setattr(coco_dataset, "MAX_ANNOTATION_BYTES", 10)
        report = _report(_project(tmp_path))
        assert report["data_profile"] is None and "larger than" in report["data_profile_unavailable"]["reason"]

    def test_paths_outside_the_project_fail_the_schema(self, tmp_path: Path) -> None:
        from common import ConfigError
        root = _project(tmp_path)
        config = yaml.safe_load((root / "inspector.yaml").read_text())
        config["coco"]["val"]["annotations"] = "../outside.json"
        (root / "inspector.yaml").write_text(yaml.safe_dump(config))
        with pytest.raises(ConfigError):
            _report(root)

    def test_symlinked_image_directory_outside_the_project(self, tmp_path: Path) -> None:
        root = _project(tmp_path)
        outside = tmp_path / "outside"
        shutil.move(root / "data" / "val", outside)
        (root / "data" / "val").symlink_to(outside)
        report = _report(root)
        assert report["data_profile"] is None and "inside the project" in report["data_profile_unavailable"]["reason"]


class TestWithoutConfiguration:
    def test_log_project_without_coco_names_the_input(self, tmp_path: Path) -> None:
        root = tmp_path / "project"
        shutil.copytree(FIXTURES / "detectron2", root)
        report = _report(root)
        assert report["data_profile"] is None
        assert any("coco" in item for item in report["data_profile_unavailable"]["required_inputs"])

    def test_yolo_profile_names_its_format(self, make_project) -> None:
        assert _report(make_project())["data_profile"]["format"] == "yolo"

    def test_schema_version_is_0_10_0(self, tmp_path: Path) -> None:
        assert _report(_project(tmp_path))["schema_version"] == "0.14.0"


class TestWithoutRunFile:
    """A COCO dataset named in inspector.yaml is profiled even when the project has no training run file yet."""

    def _without_runs(self, tmp_path: Path) -> Path:
        root = _project(tmp_path)
        shutil.rmtree(root / "output")
        return root

    def test_coco_dataset_is_profiled_without_a_run(self, tmp_path: Path) -> None:
        report = _report(self._without_runs(tmp_path))
        assert report["framework"]["name"] is None
        profile = report["data_profile"]
        assert profile["format"] == "coco" and profile["splits"]["train"]["images"] == 3
        assert "data_profile_unavailable" not in report

    def test_duplicates_across_splits_are_found_without_a_run(self, tmp_path: Path) -> None:
        root = self._without_runs(tmp_path)
        shutil.copy(root / "data" / "train" / "a.jpg", root / "data" / "val" / "d.jpg")
        report = _report(root)
        assert report["leakage_findings"][0]["check"] == "exact_duplicate"

    def test_an_unreadable_yolo_dataset_elsewhere_is_not_read(self, tmp_path: Path) -> None:
        root = self._without_runs(tmp_path)
        build_project(root / "other", ProjectSpec(include_results=False, include_args=False))
        unreadable = root / "other" / "datasets" / "robot" / "images" / "train" / "s1_0001.jpg"
        unreadable.chmod(0)
        try:
            report = _report(root)
        finally:
            unreadable.chmod(0o644)
        assert report["data_profile"]["format"] == "coco"

    def test_a_yolo_run_elsewhere_does_not_replace_the_named_dataset(self, tmp_path: Path) -> None:
        root = self._without_runs(tmp_path)
        build_project(root / "other", ProjectSpec())
        shutil.copy(root / "data" / "train" / "a.jpg", root / "data" / "val" / "d.jpg")
        report = _report(root)
        assert report["framework"]["name"] == "ultralytics"
        assert report["data_profile"]["format"] == "coco"
        finding = report["leakage_findings"][0]
        assert finding["check"] == "exact_duplicate" and finding["run_dataset"] is False
        cause = _observation(report, "exact_duplicate")["possible_causes"][0]
        assert "not known to have trained on this dataset" in cause

    def test_a_yolo_run_recorded_hash_is_not_compared_with_the_coco_val_split(self, tmp_path: Path) -> None:
        root = _project(tmp_path)
        shutil.rmtree(root / "output")
        build_project(root / "other", ProjectSpec())
        own = _report(root)["framework"]["val_split_hash"]
        config = yaml.safe_load((root / "inspector.yaml").read_text())
        recorded = {"training_runs": [{"results": "other/runs/detect/train/results.csv", "split_hash": own}]}
        (root / "inspector.yaml").write_text(yaml.safe_dump({**config, **recorded}))
        report = _report(root)
        assert report["data_profile"]["val_split_hash"] not in (None, own)
        assert not any(o["id"] == "validation_split_changed" for o in report["observations"])

    def test_duplicates_between_val_and_test_do_not_blame_training(self, tmp_path: Path) -> None:
        splits = {**_default(), "test": {"images": [_image(1, "f.jpg")], "annotations": [],
                                         "categories": CATEGORIES}}
        root = _project(tmp_path, splits)
        shutil.rmtree(root / "output")
        build_project(root / "other", ProjectSpec())
        shutil.copy(root / "data" / "val" / "d.jpg", root / "data" / "test" / "f.jpg")
        report = _report(root)
        assert report["leakage_findings"][0]["splits"] == ["test", "val"]
        cause = _observation(report, "exact_duplicate")["possible_causes"][0]
        assert "no train split is involved" in cause and "trained" not in cause

    def test_named_coco_means_no_dataset_yaml_is_opened(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        import scan_project

        def refuse(*_: Any) -> None:
            raise AssertionError("a dataset YAML was read")
        monkeypatch.setattr(scan_project, "_choose_data_yaml", refuse)
        root = self._without_runs(tmp_path)
        build_project(root / "other", ProjectSpec())
        assert _report(root)["data_profile"]["format"] == "coco"
