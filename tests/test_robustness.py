"""Regression tests for containment and malformed-input handling."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml
from analyze_dataset import analyze_dataset
from analyze_training import convergence_metric, read_results_csv
from common import ConfigError, schema_errors
from conftest import FakeRunner
from profile_hardware import training_device
from run_inspection import inspect_project, main
from scan_project import resolve_package_version, scan_project

NOW = datetime(2026, 12, 1, 7, 0, tzinfo=timezone.utc)


def _inspect(root: Path) -> dict:
    return inspect_project(root, runner=FakeRunner({}), reader=lambda _: None, now=lambda: NOW,
                           sleep=lambda _: None, system="Linux")


def _outside(tmp_path: Path) -> Path:
    outside = tmp_path / "outside"
    (outside / "images" / "train").mkdir(parents=True)
    (outside / "images" / "val").mkdir(parents=True)
    (outside / "images" / "train" / "secret_1.jpg").write_bytes(b"same")
    (outside / "images" / "val" / "secret_2.jpg").write_bytes(b"same")
    (outside / "secret.env").write_text("TOKEN=leak\n")
    return outside


class TestContainment:
    def test_dataset_path_outside_project_is_refused(self, make_project, tmp_path: Path) -> None:
        outside = _outside(tmp_path)
        root = make_project(data_yaml_text=f"path: {outside}\ntrain: images/train\nval: images/val\nnames: [a]\n")
        result = analyze_dataset(root, root / "data.yaml")
        assert result.profile is None
        assert "outside the project" in result.reason
        assert "secret" not in json.dumps(_inspect(root))

    def test_relative_escape_is_refused(self, make_project, tmp_path: Path) -> None:
        _outside(tmp_path)
        root = make_project(data_yaml_text="path: ../outside\ntrain: images/train\nval: images/val\nnames: [a]\n")
        assert "outside the project" in analyze_dataset(root, root / "data.yaml").reason

    def test_list_file_entries_outside_project_and_non_images_are_ignored(self, make_project, tmp_path: Path) -> None:
        outside = _outside(tmp_path)
        root = make_project(data_yaml_text="path: datasets/robot\ntrain: t.txt\nval: images/val\nnames: [person, cup]\n")
        (root / "datasets/robot/t.txt").write_text(
            f"{outside}/secret.env\n{outside}/images/train/secret_1.jpg\n../../.env\nimages/train/s1_0001.jpg\n"
        )
        result = analyze_dataset(root, root / "data.yaml")
        assert result.profile["splits"]["train"]["images"] == 1
        assert "secret" not in json.dumps(result.findings)

    def test_symlinked_results_outside_project_is_ignored(self, make_project, tmp_path: Path) -> None:
        root = make_project(include_results=False)
        foreign = tmp_path / "foreign.csv"
        foreign.write_text("epoch,metrics/mAP50-95(B)\n1,0.9\n")
        os.symlink(foreign, root / "runs/detect/train/results.csv")
        assert scan_project(root).run is None

    def test_symlinked_lockfile_outside_project_is_ignored(self, make_project, tmp_path: Path) -> None:
        root = make_project(lockfile=None)
        foreign = tmp_path / "uv.lock"
        foreign.write_text('[[package]]\nname = "ultralytics"\nversion = "8.3.40"\n')
        os.symlink(foreign, root / "uv.lock")
        assert resolve_package_version(root, "ultralytics")["version_source"] == "UNKNOWN"

    def test_output_inside_project_is_rejected(self, make_project, capsys) -> None:
        root = make_project()
        assert main(["--project", str(root), "--output", str(root / "report.json"), "--gpu-samples", "1"]) == 2
        assert not (root / "report.json").exists()
        assert "inside the project" in capsys.readouterr().err

    def test_unrecognized_device_string_is_not_echoed(self) -> None:
        device = training_device({"device": "/home/someone/secret"}, {"version": 1})
        assert "secret" not in json.dumps(device)
        assert device["source"] == "DECLARED"


class TestMalformedConfig:
    def test_window_of_one_is_rejected(self, make_project) -> None:
        root = make_project(inspector_config={"version": 1, "convergence": {"window": 1}})
        with pytest.raises(ConfigError):
            scan_project(root)

    @pytest.mark.parametrize("pattern", ["(", r"^a_\d+$"])
    def test_invalid_session_pattern_is_config_error(self, make_project, pattern: str) -> None:
        root = make_project(inspector_config={"version": 1, "leakage": {"session_pattern": pattern}})
        with pytest.raises(ConfigError, match="session_pattern"):
            scan_project(root)


class TestMalformedProjectFiles:
    def test_non_integer_name_keys(self, make_project) -> None:
        root = make_project(data_yaml_text="path: datasets/robot\ntrain: images/train\nval: images/val\nnames: {a: x}\n")
        result = analyze_dataset(root, root / "data.yaml")
        assert result.profile is None
        assert "names" in result.reason

    @pytest.mark.parametrize("token", ["inf", "-inf", "-nan", "NaN"])
    def test_non_finite_values_become_none(self, tmp_path: Path, token: str) -> None:
        path = tmp_path / "results.csv"
        path.write_text(f"epoch,metrics/mAP50-95(B)\n{token},{token}\n2,0.5\n")
        rows = read_results_csv(path)
        assert rows[0]["epoch"] is None
        assert rows[0]["metrics/mAP50-95(B)"] is None

    def test_non_finite_report_is_valid_json(self, make_project) -> None:
        root = make_project()
        csv_path = root / "runs/detect/train/results.csv"
        lines = csv_path.read_text().splitlines()
        lines[3] = ",".join(["inf"] * len(lines[3].split(",")))
        csv_path.write_text("\n".join(lines) + "\n")
        report = _inspect(root)
        json.loads(json.dumps(report, allow_nan=False))
        assert schema_errors("report.schema.json", report) == []

    def test_slope_with_two_values(self) -> None:
        rows = [{"metrics/mAP50-95(B)": 0.1 * i} for i in range(12)]
        metric = convergence_metric(rows, "box_map50_95", {"min_epochs": 3, "window": 2, "delta": 0.002}, "r.csv")
        assert metric["provenance"]["conditions"]["slope_per_epoch"] == pytest.approx(0.1)

    def test_bom_in_results_header(self, tmp_path: Path) -> None:
        path = tmp_path / "results.csv"
        path.write_bytes("﻿epoch,metrics/mAP50-95(B)\n7,0.5\n".encode())
        assert read_results_csv(path)[0]["epoch"] == 7

    def test_dangling_symlinks_do_not_crash(self, make_project) -> None:
        root = make_project(include_results=False)
        os.symlink(root / "missing.csv", root / "runs/detect/train/results.csv")
        os.symlink(root / "missing.yaml", root / "dangling.yaml")
        scan = scan_project(root)
        assert scan.run is None
        assert scan.data_yaml is not None

    def test_deeply_nested_yaml_does_not_crash(self, make_project) -> None:
        root = make_project()
        (root / "deep.yaml").write_text("[" * 20000 + "]" * 20000)
        assert scan_project(root).data_yaml == root / "data.yaml"

    def test_nul_byte_in_args_data(self, make_project) -> None:
        root = make_project()
        args = root / "runs/detect/train/args.yaml"
        content = yaml.safe_load(args.read_text())
        args.write_text(yaml.safe_dump({**content, "data": "a\0b"}))
        assert scan_project(root).run is not None

    @pytest.mark.parametrize("content", ["[]", '{"default": {"ultralytics": "8.3.0"}}', '{"default": []}'])
    def test_malformed_pipfile_lock(self, make_project, content: str) -> None:
        root = make_project(lockfile=None)
        (root / "Pipfile.lock").write_text(content)
        assert resolve_package_version(root, "ultralytics")["version_source"] == "UNKNOWN"


class TestSplitHash:
    def test_changes_when_image_content_changes(self, make_project) -> None:
        root = make_project()
        before = analyze_dataset(root, root / "data.yaml").val_split_hash
        (root / "datasets/robot/images/val/s3_0001.jpg").write_bytes(b"different")
        assert analyze_dataset(root, root / "data.yaml").val_split_hash != before

    def test_changes_when_label_changes(self, make_project) -> None:
        root = make_project()
        before = analyze_dataset(root, root / "data.yaml").val_split_hash
        (root / "datasets/robot/labels/val/s3_0001.txt").write_text("1 0.5 0.5 0.2 0.2")
        assert analyze_dataset(root, root / "data.yaml").val_split_hash != before


def test_multiple_runs_are_reported(make_project) -> None:
    root = make_project()
    second = root / "runs/detect/train2"
    second.mkdir(parents=True)
    (second / "results.csv").write_text((root / "runs/detect/train/results.csv").read_text())
    report = _inspect(root)
    observation = next(o for o in report["observations"] if o["id"] == "multiple_runs")
    assert "2 training runs" in observation["fact"]
