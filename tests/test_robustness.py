"""Regression tests for containment and malformed-input handling."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import ClassVar

import pytest
import yaml
from analyze_dataset import analyze_dataset
from analyze_scaling import analyze_scaling
from analyze_training import convergence_metric, read_results_csv
from common import ConfigError, contained_file, load_yaml, schema_errors, sha256_lines
from conftest import SECRET_VALUE, FakeRunner
from evaluations import load_evaluations
from generate_report import render_markdown
from profile_hardware import training_device
from run_inspection import inspect_project, main
from scan_project import load_config, resolve_package_version, scan_project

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

    @pytest.mark.parametrize("inside", ["report.json", "new/folder/report.json"])
    def test_output_inside_project_in_another_case_is_rejected(self, make_project, capsys, inside: str) -> None:
        root = make_project()
        other_case = root.with_name(root.name.upper())
        if not other_case.exists():
            pytest.skip("the file system tells names apart by case")
        assert main(["--project", str(root), "--output", str(other_case / inside), "--gpu-samples", "1"]) == 2
        assert not (root / inside).exists() and not (root / "new").exists()
        assert "inside the project" in capsys.readouterr().err

    def test_output_next_to_the_project_is_written(self, make_project, capsys) -> None:
        root = make_project()
        output = root.with_name(f"{root.name}-reports") / "report.json"
        assert main(["--project", str(root), "--output", str(output), "--gpu-samples", "1"]) == 0
        assert output.is_file()

    def test_unrecognized_device_string_is_not_echoed(self) -> None:
        device = training_device({"device": "/home/someone/secret"}, {"version": 1})
        assert "secret" not in json.dumps(device)
        assert device["source"] == "DECLARED"


class TestNamesThatAreNotUtf8:
    """Linux keeps a file name as bytes, so an archive packed under CP949 can leave names that are not UTF-8."""

    def test_such_an_image_is_counted_and_hashed(self, make_project, capsys) -> None:
        root = make_project()
        before = analyze_dataset(root, root / "data.yaml").profile
        images = os.fsencode(root / "datasets/robot/images/val")
        try:
            with open(os.path.join(images, b"\xc7\xd1.jpg"), "wb") as handle:
                handle.write(b"x")
        except (OSError, UnicodeDecodeError):
            pytest.skip("the file system takes only UTF-8 names")
        after = analyze_dataset(root, root / "data.yaml").profile
        assert after["splits"]["val"]["images"] == before["splits"]["val"]["images"] + 1
        assert main(["--project", str(root), "--gpu-samples", "1", "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["data_profile"] is not None

    def test_the_hash_of_other_names_is_unchanged(self) -> None:
        assert sha256_lines(["\udcc7\udcd1.jpg"]) != sha256_lines(["\udcc7\udcd2.jpg"])
        digest = hashlib.sha256("사람.jpg\na\n".encode()).hexdigest()
        assert sha256_lines(["사람.jpg", "a"]) == f"sha256:{digest}"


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


class TestConfigurationWithoutPermission:
    """A configuration file the user wrote is never taken for a missing one because it cannot be read."""

    FILES = pytest.mark.parametrize(("name", "load"), [
        ("inspector.yaml", load_config), ("evaluations.json", load_evaluations), ("scaling_runs.yaml", analyze_scaling),
    ])

    @FILES
    def test_a_file_whose_status_is_denied_is_refused(self, tmp_path: Path, deny, name: str, load) -> None:
        (tmp_path / name).write_text("{}")
        deny(tmp_path, 0o600)
        with pytest.raises(ConfigError, match=f"{name} could not be read"):
            load(tmp_path)

    @FILES
    def test_a_file_whose_content_is_denied_is_refused(self, tmp_path: Path, deny, name: str, load) -> None:
        (tmp_path / name).write_text("{}")
        deny(tmp_path / name)
        with pytest.raises(ConfigError, match=f"{name} could not be read"):
            load(tmp_path)

    def test_the_command_prints_the_reason_instead_of_a_traceback(self, make_project, deny, capsys) -> None:
        root = make_project(inspector_config={"version": 1})
        deny(root, 0o600)
        assert main(["--project", str(root), "--gpu-samples", "1"]) == 2
        captured = capsys.readouterr()
        assert captured.err.startswith("error: inspector.yaml") and captured.out == ""

    def test_a_project_that_cannot_be_reached_is_named(self, make_project, deny, capsys) -> None:
        root = make_project()
        deny(root.parent, 0o600)
        assert main(["--project", str(root), "--gpu-samples", "1"]) == 2
        assert capsys.readouterr().err == f"error: {root} could not be read\n"


class TestMalformedProjectFiles:
    def test_non_integer_name_keys(self, make_project) -> None:
        root = make_project(data_yaml_text="path: datasets/robot\ntrain: images/train\nval: images/val\nnames: {a: x}\n")
        result = analyze_dataset(root, root / "data.yaml")
        assert result.profile is None
        assert "names" in result.reason

    def test_recursive_alias_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "loop.yaml"
        path.write_text("a: &loop [*loop]\n")
        with pytest.raises(ValueError, match="recursive"):
            load_yaml(path)

    def test_alias_expansion_bomb_is_rejected(self, tmp_path: Path) -> None:
        lines = ["l0: &l0 [x, x, x, x, x, x, x, x, x, x]"]
        lines += [f"l{i}: &l{i} [{', '.join([f'*l{i - 1}'] * 10)}]" for i in range(1, 9)]
        path = tmp_path / "bomb.yaml"
        path.write_text("\n".join(lines) + "\n")
        with pytest.raises(ValueError, match="expands"):
            load_yaml(path)

    def test_deeply_chained_aliases_are_rejected(self, tmp_path: Path) -> None:
        lines = ["l0: &l0 [x]"] + [f"l{i}: &l{i} [*l{i - 1}]" for i in range(1, 600)]
        path = tmp_path / "deep.yaml"
        path.write_text("\n".join(lines) + "\n")
        with pytest.raises(ValueError, match="nested"):
            load_yaml(path)

    def test_shared_alias_without_cycle_is_accepted(self, tmp_path: Path) -> None:
        path = tmp_path / "shared.yaml"
        path.write_text("a: &shared [1, 2]\nb: *shared\n")
        assert load_yaml(path) == {"a": [1, 2], "b": [1, 2]}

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
    os.utime(second / "results.csv", (1, 1))
    report = _inspect(root)
    observation = next(o for o in report["observations"] if o["id"] == "multiple_runs")
    assert "2 training runs" in observation["fact"]


class TestSensitiveFiles:
    def test_inspector_yaml_symlinked_to_env_is_refused_without_echo(self, make_project) -> None:
        root = make_project()
        os.symlink(root / ".env", root / "inspector.yaml")
        with pytest.raises(ConfigError) as error:
            scan_project(root)
        assert SECRET_VALUE not in str(error.value)

    def test_yaml_style_env_symlink_does_not_echo_values(self, make_project) -> None:
        root = make_project()
        (root / "secrets.txt").write_text(f"version: 1\napi_key: {SECRET_VALUE}\n")
        os.symlink(root / "secrets.txt", root / "inspector.yaml")
        with pytest.raises(ConfigError) as error:
            scan_project(root)
        assert SECRET_VALUE not in str(error.value)

    def test_schema_errors_do_not_echo_instance_values(self) -> None:
        errors = schema_errors("inspector-config.schema.json", {"version": 1, "primary_metric": SECRET_VALUE})
        assert errors
        assert SECRET_VALUE not in "\n".join(errors)
        assert schema_errors("inspector-config.schema.json", SECRET_VALUE)
        assert SECRET_VALUE not in "\n".join(schema_errors("inspector-config.schema.json", SECRET_VALUE))

    @pytest.mark.parametrize("name", [".env", ".env.local", "id_rsa", "server.pem", "credentials.json"])
    def test_sensitive_targets_are_not_contained_files(self, tmp_path: Path, name: str) -> None:
        target = tmp_path / name
        target.write_text("x")
        link = tmp_path / "data.yaml"
        os.symlink(target, link)
        assert not contained_file(target, tmp_path)
        assert not contained_file(link, tmp_path)


class TestRunDatasetLink:
    def _baseline_config(self, root: Path, record_run: bool = True) -> dict:
        split_hash = analyze_dataset(root, root / "data.yaml").val_split_hash
        config: dict = {"version": 1, "baselines": [{
            "metric_id": "box_map50_95", "value": 0.9, "source": "paper",
            "evaluation": {"evaluator": {"package": "ultralytics", "version": "8.3.40"},
                           "imgsz": 640, "split_hash": split_hash},
        }]}
        if record_run:
            config["training_runs"] = [{"results": "runs/detect/train/results.csv", "split_hash": split_hash,
                                        "evaluator": {"package": "ultralytics", "version": "8.3.40"}}]
        return config

    def _write_config(self, root: Path, config: dict) -> None:
        (root / "inspector.yaml").write_text(yaml.safe_dump(config))

    def _accuracy(self, root: Path) -> dict:
        return next(m for m in _inspect(root)["metrics"] if m["metric_id"] == "box_map50_95")

    def test_recorded_training_split_allows_same_conditions(self, make_project) -> None:
        root = make_project()
        self._write_config(root, self._baseline_config(root))
        metric = self._accuracy(root)
        assert metric["comparability"] == "SAME_CONDITIONS"
        assert metric["provenance"]["target"]["split_hash_source"] == "USER_SPECIFIED"

    def test_current_hash_alone_is_not_evidence_for_past_run(self, make_project) -> None:
        root = make_project()
        (root / "datasets/robot/labels/val/s3_0001.txt").write_text("1 0.5 0.5 0.2 0.2")
        self._write_config(root, self._baseline_config(root, record_run=False))
        metric = self._accuracy(root)
        assert metric["comparability"] == "PARTIAL"
        assert metric["gap_pp"] is None
        assert "training_runs" in metric["reason"]
        assert "split_hash" not in metric["provenance"]["target"]

    def test_record_for_another_run_is_ignored(self, make_project) -> None:
        root = make_project()
        config = self._baseline_config(root)
        config["training_runs"][0]["results"] = "runs/detect/other/results.csv"
        self._write_config(root, config)
        assert self._accuracy(root)["comparability"] == "PARTIAL"

    def test_unresolvable_run_data_path_omits_dataset(self, make_project) -> None:
        root = make_project()
        config = self._baseline_config(root, record_run=False)
        args = root / "runs/detect/train/args.yaml"
        content = yaml.safe_load(args.read_text())
        args.write_text(yaml.safe_dump({**content, "data": "/elsewhere/other.yaml"}))
        self._write_config(root, config)
        report = _inspect(root)
        metric = next(m for m in report["metrics"] if m["metric_id"] == "box_map50_95")
        assert metric["comparability"] == "PARTIAL"
        assert "dataset" not in metric["provenance"]["target"]
        assert report["data_profile"] is not None


class TestConvergenceWindow:
    PARAMS: ClassVar[dict] = {"min_epochs": 10, "window": 10, "delta": 0.002}

    def test_rising_window_below_old_peak_is_not_met(self) -> None:
        values = [0.5, 0.95, 0.3, 0.3, 0.3] + [0.30 + 0.06 * i for i in range(10)]
        rows = [{"metrics/mAP50-95(B)": v} for v in values]
        metric = convergence_metric(rows, "box_map50_95", self.PARAMS, "r.csv")
        assert metric["value"] == "NOT_MET"
        assert metric["provenance"]["conditions"]["window_rise"] > 0.2

    def test_flat_window_is_met(self) -> None:
        values = [0.1 * i for i in range(5)] + [0.5] * 12
        rows = [{"metrics/mAP50-95(B)": v} for v in values]
        assert convergence_metric(rows, "box_map50_95", self.PARAMS, "r.csv")["value"] == "MET"


class TestListFilePaths:
    def test_dot_slash_entries_resolve_against_list_file(self, make_project) -> None:
        root = make_project(data_yaml_text="path: datasets/robot\ntrain: lists/train.txt\nval: images/val\nnames: [person, cup]\n")
        lists = root / "datasets/robot/lists"
        lists.mkdir()
        (lists / "train.txt").write_text("./../images/train/s1_0001.jpg\n./../images/train/s1_0002.jpg\n")
        result = analyze_dataset(root, root / "data.yaml")
        assert result.profile["splits"]["train"]["images"] == 2

    def test_dot_slash_escape_is_still_refused(self, make_project, tmp_path: Path) -> None:
        _outside(tmp_path)
        root = make_project(data_yaml_text="path: datasets/robot\ntrain: t.txt\nval: images/val\nnames: [a]\n")
        (root / "datasets/robot/t.txt").write_text("./../../../outside/images/train/secret_1.jpg\n")
        assert analyze_dataset(root, root / "data.yaml").profile["splits"]["train"]["images"] == 0


class TestDataProfileReason:
    def test_refusal_reason_reaches_report(self, make_project, tmp_path: Path) -> None:
        outside = _outside(tmp_path)
        root = make_project(data_yaml_text=f"path: {outside}\ntrain: images/train\nval: images/val\nnames: [a]\n")
        report = _inspect(root)
        assert report["data_profile"] is None
        assert "outside the project" in report["data_profile_unavailable"]["reason"]
        assert report["data_profile_unavailable"]["required_inputs"]
        assert "outside the project" in render_markdown(report)
        assert schema_errors("report.schema.json", report) == []

    def test_null_profile_requires_reason_in_schema(self, make_project) -> None:
        report = _inspect(make_project())
        broken = {**report, "data_profile": None}
        broken.pop("data_profile_unavailable", None)
        assert schema_errors("report.schema.json", broken)


class TestExplicitSessionPattern:
    def test_single_session_overlap_is_reported_for_user_pattern(self, make_project) -> None:
        root = make_project(
            train_images={"cam1-run7_0001.jpg": "0 0.5 0.5 0.2 0.2"},
            val_images={"cam1-run7_0002.jpg": "0 0.5 0.5 0.2 0.2"},
        )
        finding = analyze_dataset(root, root / "data.yaml", session_pattern=r"^(cam\d+-run\d+)_\d+$").findings
        assert [f["examples"] for f in finding if f["check"] == "session_overlap"] == [["cam1-run7"]]

    def test_single_session_is_ignored_for_default_pattern(self, make_project) -> None:
        root = make_project(
            train_images={"cam1-run7_0001.jpg": "0 0.5 0.5 0.2 0.2"},
            val_images={"cam1-run7_0002.jpg": "0 0.5 0.5 0.2 0.2"},
        )
        findings = analyze_dataset(root, root / "data.yaml").findings
        assert not [f for f in findings if f["check"] == "session_overlap"]


class TestHiddenAndListContainment:
    def test_list_file_symlinked_to_env_is_not_read(self, make_project, monkeypatch) -> None:
        root = make_project(data_yaml_text="path: datasets/robot\ntrain: train.txt\nval: images/val\nnames: [a]\n")
        os.symlink(root / ".env", root / "datasets/robot/train.txt")
        import analyze_dataset as module
        read: list[Path] = []
        original = module.read_text
        monkeypatch.setattr(module, "read_text", lambda path, **options: (read.append(Path(path).resolve()), original(path, **options))[1])
        result = analyze_dataset(root, root / "data.yaml")
        assert (root / ".env").resolve() not in read
        assert result.profile is None
        assert "train" in result.reason

    @pytest.mark.parametrize("target", [".aws/config", ".kube/config", ".ssh/known_hosts", "sub/.secret/data.yaml"])
    def test_files_in_hidden_directories_are_not_contained(self, tmp_path: Path, target: str) -> None:
        path = tmp_path / target
        path.parent.mkdir(parents=True)
        path.write_text("version: 1\n")
        link = tmp_path / "inspector.yaml"
        os.symlink(path, link)
        assert not contained_file(path, tmp_path)
        assert not contained_file(link, tmp_path)

    def test_inspector_yaml_symlinked_to_aws_config_is_refused(self, make_project) -> None:
        root = make_project()
        (root / ".aws").mkdir()
        (root / ".aws/config").write_text(f"version: 1\nkey: {SECRET_VALUE}\n")
        os.symlink(root / ".aws/config", root / "inspector.yaml")
        with pytest.raises(ConfigError, match="protected"):
            scan_project(root)

    def test_project_under_hidden_parent_still_works(self, tmp_path: Path) -> None:
        from conftest import ProjectSpec, build_project
        root = build_project(tmp_path / ".cache" / "project", ProjectSpec())
        assert scan_project(root).run is not None

    def test_venv_metadata_is_still_read(self, make_project) -> None:
        root = make_project(lockfile=None)
        meta = root / ".venv/lib/python3.11/site-packages/ultralytics-8.3.40.dist-info/METADATA"
        meta.parent.mkdir(parents=True)
        meta.write_text("Name: ultralytics\nVersion: 8.3.40\n")
        assert resolve_package_version(root, "ultralytics")["version_source"] == "package_metadata"


class TestTrendDetection:
    PARAMS: ClassVar[dict] = {"min_epochs": 10, "window": 10, "delta": 0.002}

    def test_peak_right_before_window_then_rising_is_not_met(self) -> None:
        values = [0.5, 0.6, 0.95] + [0.30 + 0.06 * i for i in range(10)]
        rows = [{"metrics/mAP50-95(B)": v} for v in values]
        metric = convergence_metric(rows, "box_map50_95", self.PARAMS, "r.csv")
        assert metric["value"] == "NOT_MET"
        assert metric["provenance"]["conditions"]["window_rise"] > 0.2

    def test_noisy_plateau_is_met(self) -> None:
        values = [0.1 * i for i in range(5)] + [0.5 + (0.001 if i % 2 else -0.001) for i in range(12)]
        rows = [{"metrics/mAP50-95(B)": v} for v in values]
        assert convergence_metric(rows, "box_map50_95", self.PARAMS, "r.csv")["value"] == "MET"

    def test_flat_validation_loss_is_not_overfitting(self) -> None:
        losses = [0.1] + [1.0] * 29
        rows = [{"metrics/mAP50-95(B)": 0.5, "val/box_loss": v, "val/cls_loss": 0.0, "val/dfl_loss": 0.0} for v in losses]
        metric = convergence_metric(rows, "box_map50_95", self.PARAMS, "r.csv")
        assert metric["provenance"]["conditions"]["overfitting_suspected"] is False

    def test_rising_validation_loss_without_accuracy_drop_is_not_overfitting(self) -> None:
        losses = [0.5, 0.1] + [0.1 + 0.01 * i for i in range(1, 29)]
        rows = [{"metrics/mAP50-95(B)": 0.5, "val/box_loss": v, "val/cls_loss": 0.0, "val/dfl_loss": 0.0} for v in losses]
        metric = convergence_metric(rows, "box_map50_95", self.PARAMS, "r.csv")
        assert metric["provenance"]["conditions"]["overfitting_suspected"] is False


def test_jsonschema_without_referencing_exits_with_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from common import schema_errors, schema_registry

    schema_registry.cache_clear()
    monkeypatch.setitem(sys.modules, "referencing", None)
    with pytest.raises(SystemExit, match=r"jsonschema>=4\.18"):
        schema_errors("inspector-config.schema.json", {})
    schema_registry.cache_clear()


def test_jsonschema_without_registry_support_exits_with_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    class LegacyValidator:
        def __init__(self, schema, resolver=None, format_checker=None) -> None: ...

    legacy = types.ModuleType("jsonschema")
    legacy.Draft202012Validator = LegacyValidator
    legacy.FormatChecker = object
    monkeypatch.setitem(sys.modules, "referencing", types.ModuleType("referencing"))
    monkeypatch.setitem(sys.modules, "jsonschema", legacy)
    with pytest.raises(SystemExit, match=r"jsonschema>=4\.18"):
        schema_errors("inspector-config.schema.json", {})


UNCONSTRUCTIBLE = {
    "bool": "!!bool secret-value", "empty int": '!!int ""', "int": "!!int secret-value", "empty float": '!!float ""',
    "timestamp": "!!timestamp secret-value", "date": "2026-13-45", "sexagesimal": "1" + ":00" * 200 + ".0",
}


class TestYamlValuesThatCannotBeBuilt:
    """YAML whose syntax is valid and whose tagged value is not: PyYAML raises whatever its constructor hits."""

    @pytest.mark.parametrize("value", UNCONSTRUCTIBLE.values(), ids=UNCONSTRUCTIBLE.keys())
    def test_the_file_is_refused_without_repeating_the_value(self, tmp_path: Path, value: str) -> None:
        path = tmp_path / "inspector.yaml"
        path.write_text(f"version: {value}\n")
        with pytest.raises(ValueError) as error:
            load_yaml(path)
        assert str(error.value) == "inspector.yaml is not valid YAML"

    def test_the_command_names_inspector_yaml(self, make_project, capsys) -> None:
        root = make_project()
        (root / "inspector.yaml").write_text("version: !!bool foo\n")
        assert main(["--project", str(root), "--gpu-samples", "1"]) == 2
        assert capsys.readouterr().err == "error: inspector.yaml: inspector.yaml is not valid YAML\n"

    def test_a_dataset_yaml_makes_the_profile_unavailable(self, make_project) -> None:
        root = make_project(data_yaml_text='train: images/train\nval: images/val\nnames: !!int ""\n')
        assert _inspect(root)["data_profile_unavailable"]["reason"] == "data.yaml is not valid YAML"


@pytest.mark.parametrize("text", ["epsilon: .inf\n", "limits: [-.inf]\n", "value: .nan\n"])
def test_yaml_with_a_non_finite_number_is_refused(tmp_path: Path, text: str) -> None:
    path = tmp_path / "inspector.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match="non-finite"):
        load_yaml(path)
