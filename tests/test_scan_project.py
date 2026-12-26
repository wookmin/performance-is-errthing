from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from common import ConfigError, relpath
from scan_project import (
    evaluation_split_issue,
    resolve_package_version,
    scan_project,
    schedule_end_effects,
    trained_input_sizes,
    validated_split,
)


def test_finds_data_yaml_and_latest_run(make_project) -> None:
    root = make_project()
    scan = scan_project(root)
    assert scan.data_yaml == root / "data.yaml"
    assert scan.run is not None
    assert scan.run.results_csv == root / "runs/detect/train/results.csv"


def test_extracts_only_allowlisted_args_and_strips_paths(make_project) -> None:
    root = make_project()
    args = scan_project(root).run.args
    assert args["model"] == "yolov8s.pt"
    assert args["imgsz"] == 640
    assert "save_dir" not in args
    assert "/home/someone" not in repr(args)


def test_run_without_args_yaml_is_still_found(make_project) -> None:
    root = make_project(include_args=False)
    scan = scan_project(root)
    assert scan.run is not None
    assert scan.run.args == {}


def test_no_results_csv_means_no_run(make_project) -> None:
    root = make_project(include_results=False)
    assert scan_project(root).run is None


def test_ambiguous_data_yaml_is_not_guessed(make_project) -> None:
    root = make_project(include_args=False)
    (root / "other.yaml").write_text((root / "data.yaml").read_text())
    scan = scan_project(root)
    assert scan.data_yaml is None
    assert "2 candidate" in scan.data_yaml_reason


def test_corrupted_data_yaml_is_not_selected(make_project) -> None:
    root = make_project(include_args=False, data_yaml_text="train: [unclosed\n")
    scan = scan_project(root)
    assert scan.data_yaml is None
    assert scan.data_yaml_reason


def test_never_reads_hidden_directories(make_project) -> None:
    root = make_project(include_args=False)
    hidden = root / ".cache" / "data.yaml"
    hidden.parent.mkdir()
    hidden.write_text((root / "data.yaml").read_text())
    assert scan_project(root).data_yaml == root / "data.yaml"


class TestInspectorConfig:
    def test_defaults_when_absent(self, make_project) -> None:
        scan = scan_project(make_project())
        assert scan.config == {"version": 1}
        assert scan.config_path is None

    def test_loads_valid_config(self, make_project) -> None:
        root = make_project(inspector_config={"version": 1, "primary_metric": "box_map50"})
        scan = scan_project(root)
        assert scan.config["primary_metric"] == "box_map50"
        assert scan.config_path == root / "inspector.yaml"

    def test_invalid_config_raises(self, make_project) -> None:
        root = make_project(inspector_config={"version": 1, "api_key": "x"})
        with pytest.raises(ConfigError, match="inspector.yaml"):
            scan_project(root)


class TestPackageVersion:
    def test_reads_exact_version_from_uv_lock(self, make_project) -> None:
        root = make_project()
        assert resolve_package_version(root, "ultralytics") == {
            "package": "ultralytics",
            "version": "8.3.40",
            "version_source": "lockfile",
        }

    def test_range_in_requirements_is_unknown(self, make_project) -> None:
        root = make_project(lockfile="requirements-range")
        assert resolve_package_version(root, "ultralytics")["version_source"] == "UNKNOWN"
        assert resolve_package_version(root, "ultralytics")["version"] is None

    def test_pinned_requirements_is_lockfile(self, make_project) -> None:
        root = make_project(lockfile=None)
        (root / "requirements.txt").write_text("ultralytics==8.3.12  # pinned\n")
        assert resolve_package_version(root, "ultralytics")["version"] == "8.3.12"

    def test_poetry_lock(self, make_project) -> None:
        root = make_project(lockfile=None)
        (root / "poetry.lock").write_text('[[package]]\nname = "ultralytics"\nversion = "8.2.0"\n')
        assert resolve_package_version(root, "ultralytics")["version"] == "8.2.0"

    def test_project_venv_metadata(self, make_project) -> None:
        root = make_project(lockfile=None)
        meta = root / ".venv/lib/python3.11/site-packages/ultralytics-8.3.1.dist-info/METADATA"
        meta.parent.mkdir(parents=True)
        meta.write_text("Metadata-Version: 2.1\nName: ultralytics\nVersion: 8.3.1\n")
        assert resolve_package_version(root, "ultralytics") == {
            "package": "ultralytics",
            "version": "8.3.1",
            "version_source": "package_metadata",
        }

    @pytest.mark.parametrize("venv", [".venv", "venv", "env"])
    def test_windows_venv_metadata(self, make_project, venv: str) -> None:
        root = make_project(lockfile=None)
        meta = root / venv / "Lib/site-packages/ultralytics-8.3.1.dist-info/METADATA"
        meta.parent.mkdir(parents=True)
        meta.write_text("Metadata-Version: 2.1\nName: ultralytics\nVersion: 8.3.1\n")
        found = resolve_package_version(root, "ultralytics")
        assert (found["version"], found["version_source"]) == ("8.3.1", "package_metadata")

    def test_missing_everywhere_is_unknown(self, make_project) -> None:
        root = make_project(lockfile=None)
        assert resolve_package_version(root, "ultralytics")["version_source"] == "UNKNOWN"


class TestScheduleEndEffects:
    @pytest.mark.parametrize(("args", "expected"), [
        ({}, ["learning_rate", "mosaic"]),
        ({"epochs": 100}, ["learning_rate", "mosaic"]),
        ({"epochs": 101}, []),
        ({"epochs": 300, "time": 1.5}, ["learning_rate", "mosaic"]),
        ({"epochs": 300, "time": 0}, []),
        ({"epochs": 100, "close_mosaic": 100}, ["learning_rate"]),
        ({"epochs": 100, "close_mosaic": 60}, ["learning_rate"]),
        ({"epochs": 100, "close_mosaic": 20}, ["learning_rate", "mosaic"]),
        ({"epochs": 100, "close_mosaic": 29}, ["learning_rate", "mosaic"]),
        ({"epochs": 100, "close_mosaic": 30}, ["learning_rate"]),
        ({"epochs": 100, "mosaic": 0.0}, ["learning_rate"]),
        ({"epochs": 100, "lrf": 1.0}, ["mosaic"]),
        ({"epochs": "many", "lrf": True}, ["learning_rate", "mosaic"]),
    ])
    def test_only_what_args_allow_after_100_epochs(self, args: dict, expected: list[str]) -> None:
        assert schedule_end_effects(args, 100, 20) == expected

    def test_a_window_shorter_than_close_mosaic_can_still_hold_the_recovery(self) -> None:
        """Accuracy drops when mosaic stops and recovers over at least the 10 epochs that follow (real-cases.md, 20)."""
        assert schedule_end_effects({"epochs": 100}, 100, 5) == ["learning_rate", "mosaic"]


class TestValidatedSplit:
    @pytest.mark.parametrize(("version", "split", "expected"), [
        ("8.4.158", "test", "val"), ("8.3.40", "train", "val"), ("8.3.40", "minival", "val"),
        ("8.4.159", "test", "test"), ("8.5.0", "train", "train"), ("8.4.226", "minival", None),
        ("8.4.226", None, "val"), (None, "val", "val"), (None, "test", None), ("main", "test", None),
        ("8.4." + "9" * 5000, "test", None)])
    def test_training_reads_split_since_8_4_159(self, version: str | None, split: str | None,
                                                expected: str | None) -> None:
        assert validated_split({"split": split}, version) == expected

    @pytest.mark.parametrize(("version", "words"), [
        ("8.4.158", None), ("8.4.159", "was validated on a split other than val"),
        (None, "may have been validated on a split other than val")])
    def test_the_issue_is_stated_only_as_far_as_the_version_settles_it(self, version: str | None,
                                                                      words: str | None) -> None:
        issue = evaluation_split_issue({"split": "test"}, version)
        assert issue is None if words is None else words in (issue or "")


class TestTrainedInputSizes:
    @pytest.mark.parametrize(("imgsz", "expected"), [
        (320, {320}), (500, {500, 512}), ([320, 320], {320}), ([256, 500], {500, 512}), (320.0, {320}),
        (None, set()), (True, set()), ("large", set()), ([], set()), ([320, "a"], set())])
    def test_the_declared_size_and_the_multiple_of_32_it_is_raised_to(self, imgsz: object, expected: set[int]) -> None:
        assert trained_input_sizes(imgsz) == expected


class TestRelpath:
    def test_inside_root(self, tmp_path: Path) -> None:
        assert relpath(tmp_path / "a" / "b.csv", tmp_path) == "a/b.csv"

    def test_outside_root_is_redacted(self, tmp_path: Path) -> None:
        outside = Path("/home/someone/datasets/robot/data.yaml")
        assert relpath(outside, tmp_path) == "<outside-project>/data.yaml"


def test_config_schema_accepts_throughput_measurements(make_project) -> None:
    config = {
        "version": 1,
        "throughput_measurements": [{
            "device": "RPi 5 + Hailo-8L", "fps": 25.5, "imgsz": 640, "precision": "INT8",
            "batch": 1, "includes_pre_post": True, "source": "benchmarks/hailo.csv",
        }],
    }
    root = make_project(inspector_config=config)
    assert scan_project(root).config["throughput_measurements"][0]["fps"] == 25.5
    assert yaml.safe_load((root / "inspector.yaml").read_text()) == config
