from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from common import ConfigError, relpath
from run_conditions import evaluation_split_issue, trained_input_sizes, validated_split
from scan_project import (
    resolve_package_version,
    scan_project,
    schedule_end_effects,
    version_conflict,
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

    @pytest.mark.parametrize("version", ["8.4", 8.4, 8])
    def test_a_version_of_two_numbers_is_refused_with_the_way_to_write_it(self, make_project, version: Any) -> None:
        """8.4 may be meant as any 8.4 release, so a version a person writes needs three numbers. YAML reads it as a
        number unless it is quoted."""
        root = make_project()
        evaluation = {"evaluator": {"package": "ultralytics", "version": version}, "imgsz": 640}
        (root / "inspector.yaml").write_text(yaml.safe_dump({"version": 1, "baselines": [
            {"metric_id": "box_map50_95", "value": 0.8, "source": "paper", "evaluation": evaluation}]}))
        with pytest.raises(ConfigError, match="evaluator/version: .*0.6 as 0.6.0"):
            scan_project(root)

    def test_invalid_config_raises(self, make_project) -> None:
        root = make_project(inspector_config={"version": 1, "api_key": "x"})
        with pytest.raises(ConfigError, match="inspector.yaml"):
            scan_project(root)


def test_a_baseline_seed_sd_that_so_many_runs_cannot_have_is_refused(make_project) -> None:
    baseline = {"metric_id": "box_map50_95", "value": 0.8, "source": "x", "seed_sd": 0.6,
                "evaluation": {"evaluator": {"package": "ultralytics", "version": "8.3.40"}, "imgsz": 640}}
    root = make_project(inspector_config={"version": 1, "baselines": [baseline]})
    assert scan_project(root).config["baselines"][0]["seed_sd"] == 0.6
    (root / "inspector.yaml").write_text(yaml.safe_dump({"version": 1, "baselines": [{**baseline, "seed_sd_runs": 10}]}))
    with pytest.raises(ConfigError, match=r"baselines/0/seed_sd is above 0.5270.*10 runs"):
        scan_project(root)


class TestDatasetDiscovery:
    """A YAML that names its val split or classes the other way Ultralytics reads is found without args.yaml too."""

    @pytest.mark.parametrize("content", [
        {"train": "images/train", "validation": "images/val", "names": ["person", "cup"]},
        {"train": "images/train", "val": "images/val", "nc": 2},
        {"train": "images/train", "validation": "images/val", "nc": 2}])
    def test_the_only_dataset_yaml_is_found(self, make_project, content: dict) -> None:
        root = make_project(include_args=False, data_yaml_text=yaml.safe_dump({"path": "datasets/robot", **content}))
        assert scan_project(root).data_yaml == root / "data.yaml"

    @pytest.mark.parametrize("content", [{"nc": 2, "backbone": []}, {"train": "a", "names": ["x"]}, {"train": "a", "val": "b"}])
    def test_another_yaml_is_not_a_dataset(self, make_project, content: dict) -> None:
        root = make_project(include_args=False, data_yaml_text=yaml.safe_dump(content))
        assert scan_project(root).data_yaml is None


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

    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize("lines", [
        ('ultralytics==8.3.40; python_version < "3.10"', 'ultralytics==8.4.226; python_version >= "3.10"'),
        ('ultralytics==8.3.40; python_version < "3.10"', "ultralytics>=8.4"),
        ("ultralytics==8.3.40", "ultralytics[export]==8.4.226")])
    def test_requirements_that_name_several_versions_settle_none(self, make_project, lines: tuple[str, str],
                                                                 reverse: bool) -> None:
        root = make_project(lockfile=None)
        (root / "requirements.txt").write_text("\n".join(lines[::-1] if reverse else lines) + "\n")
        assert resolve_package_version(root, "ultralytics")["version"] is None

    def test_requirement_files_that_disagree_settle_none(self, make_project) -> None:
        root = make_project(lockfile=None)
        (root / "requirements.txt").write_text("ultralytics==8.4.226\n")
        (root / "requirements-old.txt").write_text("ultralytics==8.3.40\n")
        assert resolve_package_version(root, "ultralytics")["version"] is None

    @pytest.mark.parametrize("text", [
        "ultralytics==8.4.226\nultralytics-thop==0.2.1\nultralytics == 8.4.226 # again\n",
        "ultralytics>=8.0\nultralytics==8.4.226\n", 'ultralytics==8.4.226; sys_platform != "win32"\n',
        'ultralytics==8.4.226 ; python_version >= "3.9" \\\n    --hash=sha256:00\n', "ultralytics==8.4.226 \\\n    --hash=sha256:00\n"])
    def test_one_pinned_version_is_read(self, make_project, text: str) -> None:
        root = make_project(lockfile=None)
        (root / "requirements.txt").write_text(text)
        assert resolve_package_version(root, "ultralytics")["version"] == "8.4.226"

    @pytest.mark.parametrize(("name", "entry"), [
        ("uv.lock", '[[package]]\nname = "ultralytics"\nversion = "{}"\n'),
        ("poetry.lock", '[[package]]\nname = "ultralytics"\nversion = "{}"\n')])
    def test_a_lockfile_with_one_version_per_environment_settles_none(self, make_project, name: str, entry: str) -> None:
        root = make_project(lockfile=None)
        (root / name).write_text(entry.format("8.3.40") + entry.format("8.4.226"))
        (root / "requirements.txt").write_text("ultralytics==8.3.40\n")
        assert resolve_package_version(root, "ultralytics")["version"] is None

    LOCK = '[[package]]\nname = "ultralytics"\nversion = "{}"\n'
    PIPFILE = '{{"default": {{"ultralytics": {{"version": "=={}"}}}}}}'
    PINNED = "ultralytics=={}\n"

    @pytest.mark.parametrize(("first", "second"), [
        (("uv.lock", LOCK), ("poetry.lock", LOCK)), (("uv.lock", LOCK), ("requirements-prod.txt", PINNED)),
        (("poetry.lock", LOCK), ("Pipfile.lock", PIPFILE)), (("Pipfile.lock", PIPFILE), ("requirements.txt", PINNED))])
    def test_files_of_different_kinds_that_disagree_settle_none(self, make_project, first: tuple[str, str],
                                                                second: tuple[str, str]) -> None:
        root = make_project(lockfile=None)
        for (name, text), version in ((first, "8.3.40"), (second, "8.4.226")):
            (root / name).write_text(text.format(version))
        found = resolve_package_version(root, "ultralytics")
        assert (found["version"], found["version_source"]) == (None, "UNKNOWN")
        (root / second[0]).write_text(second[1].format("8.3.40"))
        assert resolve_package_version(root, "ultralytics")["version"] == "8.3.40"

    @pytest.mark.parametrize("table", [
        '[[package]]\nname = "ultralytics" # pinned\nversion = "8.3.40"  # by hand\n',
        '[[package]]\n# a comment\nname = "ultralytics"\n\n# another\nversion = "8.3.40"\n',
        '[[package]]\nversion = "8.3.40"\ndescription = "x"\nname = "ultralytics"\n',
        '[[package]]\ndescription = "x"\nfiles = [\n    {file = "a.whl", hash = "sha256:00"},\n]\nname = "ultralytics"\nversion = "8.3.40"\n',
        "[[package]]\nname = 'Ultralytics'\nversion = '8.3.40'\n", '[[ package ]]\n  name="ultralytics"\n  version="8.3.40"\n'])
    def test_a_lock_file_is_read_however_it_is_laid_out(self, make_project, table: str) -> None:
        root = make_project(lockfile=None)
        other = '\n[package.dependencies]\nversion = "1"\n\n[[package]]\nname = "torch"\nversion = "2.1.0"\n'
        (root / "poetry.lock").write_text(table + other)
        assert resolve_package_version(root, "ultralytics")["version"] == "8.3.40"
        assert resolve_package_version(root, "torch")["version"] == "2.1.0"
        (root / "requirements.txt").write_text("ultralytics==8.4.226\n")
        assert resolve_package_version(root, "ultralytics")["version"] is None

    @pytest.mark.parametrize("line", ["ultralytics (==8.4.226)", "ultralytics[export] ( ==8.4.226 ) ; python_version > '3.8'"])
    def test_a_pin_in_parentheses_is_a_pin(self, make_project, line: str) -> None:
        root = make_project(lockfile=None)
        (root / "requirements.txt").write_text(line + "\n")
        assert resolve_package_version(root, "ultralytics")["version"] == "8.4.226"
        (root / "uv.lock").write_text(self.LOCK.format("8.3.40"))
        assert resolve_package_version(root, "ultralytics")["version"] is None

    def test_a_locked_package_without_a_version_settles_none(self, make_project) -> None:
        root = make_project(lockfile=None)
        (root / "uv.lock").write_text('[[package]]\nname = "ultralytics"\nsource = { editable = "." }\n')
        (root / "requirements.txt").write_text("ultralytics==8.4.226\n")
        assert resolve_package_version(root, "ultralytics")["version"] is None

    def test_files_that_disagree_leave_the_installed_version(self, make_project) -> None:
        root = make_project(lockfile=None)
        (root / "uv.lock").write_text(self.LOCK.format("8.3.40"))
        (root / "requirements.txt").write_text("ultralytics==8.4.226\n")
        meta = root / ".venv/lib/python3.11/site-packages/ultralytics-8.4.226.dist-info/METADATA"
        meta.parent.mkdir(parents=True)
        meta.write_text("Metadata-Version: 2.1\nName: ultralytics\nVersion: 8.4.226\n")
        found = resolve_package_version(root, "ultralytics")
        assert (found["version"], found["version_source"]) == ("8.4.226", "package_metadata")

    @pytest.mark.parametrize("line", ["ultralytics>=8.0", 'ultralytics>=8.0; python_version >= "3.9"', "ultralytics"])
    def test_a_requirement_without_a_version_does_not_contradict_the_lockfile(self, make_project, line: str) -> None:
        root = make_project(lockfile=None)
        (root / "uv.lock").write_text(self.LOCK.format("8.3.40"))
        (root / "requirements.txt").write_text(line + "\n")
        assert resolve_package_version(root, "ultralytics")["version"] == "8.3.40"

    @pytest.mark.parametrize(("locked", "installed", "expected"), [
        (("8.3.40",), ("8.4.226",), (None, "UNKNOWN")), (("8.3.40", "8.4.0"), ("8.4.226",), (None, "UNKNOWN")),
        (("8.3.40",), ("8.3.40",), ("8.3.40", "lockfile")), (("8.3.40",), ("8.3.40.0",), ("8.3.40", "lockfile")),
        (("8.3.40",), ("8.3.40", "8.4.226"), (None, "UNKNOWN")), (("8.3.40", "8.4.0"), ("8.4.0", "8.4.226"), (None, "UNKNOWN")),
        (("8.3.40",), ("8.3.40+fork",), ("8.3.40+fork", "package_metadata")),
        (("8.3.40+fork",), ("8.3.40",), (None, "UNKNOWN")),
        (("8.3.40",), ("8.3.40+fork", "8.3.40"), (None, "UNKNOWN")),
        (("8.3.40", "8.4.226"), ("8.4.226",), ("8.4.226", "package_metadata")),
        (("8.3.40", "8.4.226"), ("8.3.40", "8.4.226"), (None, "UNKNOWN")),
        ((), ("8.4.226",), ("8.4.226", "package_metadata"))])
    def test_lock_files_and_the_installed_package_must_agree(self, make_project, locked: tuple, installed: tuple,
                                                             expected: tuple) -> None:
        root = make_project(lockfile=None)
        for name, version in zip(("uv.lock", "poetry.lock"), locked):
            (root / name).write_text(self.LOCK.format(version))
        for venv, version in zip((".venv", "venv"), installed):
            self._install(root, "ultralytics", version, venv)
        found = resolve_package_version(root, "ultralytics")
        assert (found["version"], found["version_source"]) == expected

    @pytest.mark.parametrize(("pinned", "installed", "expected"), [
        ("0.6", None, "0.6.0"), (None, "0.6", "0.6.0"), ("0.6", "0.6", "0.6.0"), ("0.6.0", "0.6", "0.6.0"),
        ("0.6", "0.6+cu113", "0.6.0+cu113"), (None, "0.6+cu113", "0.6.0+cu113"), ("0.6rc1", None, "0.6.0rc1"),
        ("0.6", "0.5", None), ("0.*", None, None), ("0.6.*", None, None),
        (None, "0.6.dev240101", "0.6.0.dev240101"), (None, "0.6.post1", "0.6.0.post1"), ("0.6", "0.6.dev240101", None),
        ("0.6.post1", None, "0.6.0.post1"), ("0.6", "1!0.6", None)])
    def test_a_release_of_two_numbers_is_read_as_one_of_three(self, make_project, pinned: str | None,
                                                              installed: str | None, expected: str | None) -> None:
        """Detectron2 releases are written 0.5 and 0.6, which PEP 440 takes as 0.5.0 and 0.6.0."""
        root = make_project(lockfile=None)
        if pinned:
            (root / "requirements.txt").write_text(f"detectron2=={pinned}\n")
        if installed:
            self._install(root, "detectron2", installed)
        assert resolve_package_version(root, "detectron2")["version"] == expected

    def test_a_lock_file_may_name_a_release_of_two_numbers(self, make_project) -> None:
        root = make_project(lockfile=None)
        (root / "uv.lock").write_text(self.LOCK.format("8.4"))
        assert resolve_package_version(root, "ultralytics")["version"] == "8.4.0"

    def test_an_installed_version_that_no_lock_file_names_is_listed(self, make_project) -> None:
        root = make_project(lockfile=None)
        (root / "uv.lock").write_text(self.LOCK.format("8.3.40"))
        self._install(root, "ultralytics", "8.4.226")
        conflict = version_conflict(root, "ultralytics")
        assert conflict is not None and "uv.lock: 8.3.40; .venv/" in conflict and "METADATA: 8.4.226" in conflict

    def test_a_locked_torch_and_its_installed_build_are_one_version(self, make_project) -> None:
        root = make_project(lockfile=None)
        (root / "uv.lock").write_text(self.LOCK.replace("ultralytics", "torch").format("2.1.0"))
        self._install(root, "torch", "2.1.0+cu118")
        assert scan_project(root).torch_version["version"] == "2.1.0"

    @staticmethod
    def _install(root: Path, package: str, version: str, venv: str = ".venv") -> None:
        meta = root / venv / f"lib/python3.11/site-packages/{package}-{version}.dist-info/METADATA"
        meta.parent.mkdir(parents=True)
        meta.write_text(f"Metadata-Version: 2.1\nName: {package}\nVersion: {version}\n")

    def test_a_conditional_requirement_without_a_version_does_not_contradict_the_lockfile(self, make_project) -> None:
        root = make_project(lockfile=None)
        (root / "requirements.txt").write_text(
            'ultralytics==8.3.40; python_version >= "3.9"\nultralytics>=8.0; python_version < "3.9"\n')
        assert resolve_package_version(root, "ultralytics")["version"] is None
        (root / "uv.lock").write_text(self.LOCK.format("8.3.40"))
        assert resolve_package_version(root, "ultralytics")["version"] == "8.3.40"
        (root / "uv.lock").write_text(self.LOCK.format("8.4.226"))
        assert resolve_package_version(root, "ultralytics")["version"] is None

    @pytest.mark.parametrize(("locked", "pinned", "expected"), [
        ("8.4.0", "8.4.0.0", "8.4.0"), ("8.4.0.0", "8.4.0", "8.4.0.0"), ("8.4.0rc1", "8.4.0.0rc1", "8.4.0rc1"),
        ("8.4.0+Fork", "8.4.0+fork", "8.4.0+Fork"), ("8.4.0", "8.4.0+fork", None), ("8.4.0", "8.4.0rc1", None),
        ("8.4.0", "8.4.0.1", None), ("8.4.1", "8.4.10", None)])
    def test_one_version_written_in_two_ways_is_one(self, make_project, locked: str, pinned: str,
                                                    expected: str | None) -> None:
        root = make_project(lockfile=None)
        (root / "uv.lock").write_text(self.LOCK.format(locked))
        (root / "requirements.txt").write_text(self.PINNED.format(pinned))
        assert resolve_package_version(root, "ultralytics")["version"] == expected

    @pytest.mark.parametrize(("locked", "pinned", "expected"), [
        ("2.1.0", "2.1.0+cu118", "2.1.0"), ("2.1.0+cpu", "2.1.0+cu118", "2.1.0"),
        ("2.1.0+cu118", "2.1.0+cu118", "2.1.0+cu118"), ("2.1.0+cu118", "2.2.0+cu118", None)])
    def test_builds_of_one_torch_version_are_that_version(self, make_project, locked: str, pinned: str,
                                                          expected: str | None) -> None:
        root = make_project(lockfile=None)
        (root / "uv.lock").write_text(self.LOCK.replace("ultralytics", "torch").format(locked))
        (root / "requirements.txt").write_text(f"torch=={pinned}\n")
        assert scan_project(root).torch_version["version"] == expected

    def test_the_files_that_name_several_versions_are_listed(self, make_project) -> None:
        root = make_project(lockfile=None)
        assert version_conflict(root, "ultralytics") is None
        (root / "requirements.txt").write_text("ultralytics>=8.0\n")
        assert version_conflict(root, "ultralytics") is None
        (root / "uv.lock").write_text(self.LOCK.format("8.3.40"))
        assert version_conflict(root, "ultralytics") is None
        (root / "poetry.lock").write_text(self.LOCK.format("8.4.226") + self.LOCK.format("8.4.0"))
        conflict = version_conflict(root, "ultralytics")
        assert conflict is not None
        assert "uv.lock: 8.3.40; poetry.lock: 8.4.0, 8.4.226" in conflict and "requirements.txt" not in conflict

    def test_a_version_that_is_not_one_is_not_repeated(self, make_project) -> None:
        root = make_project(lockfile=None)
        (root / "uv.lock").write_text(self.LOCK.format("SECRET value"))
        (root / "requirements.txt").write_text("ultralytics==8.3.40\n")
        conflict = version_conflict(root, "ultralytics")
        assert conflict is not None and "SECRET" not in conflict and "uv.lock: no exact version" in conflict

    def test_the_installed_version_is_read_when_the_requirements_name_several(self, make_project) -> None:
        root = make_project(lockfile=None)
        (root / "requirements.txt").write_text('ultralytics==8.3.40; python_version < "3.10"\nultralytics==8.4.226\n')
        meta = root / ".venv/lib/python3.11/site-packages/ultralytics-8.4.226.dist-info/METADATA"
        meta.parent.mkdir(parents=True)
        meta.write_text("Metadata-Version: 2.1\nName: ultralytics\nVersion: 8.4.226\n")
        found = resolve_package_version(root, "ultralytics")
        assert (found["version"], found["version_source"]) == ("8.4.226", "package_metadata")

    def test_environments_with_different_versions_settle_none(self, make_project) -> None:
        root = make_project(lockfile=None)
        for venv, version in ((".venv", "8.3.40"), ("venv", "8.4.226")):
            meta = root / venv / f"lib/python3.11/site-packages/ultralytics-{version}.dist-info/METADATA"
            meta.parent.mkdir(parents=True)
            meta.write_text(f"Metadata-Version: 2.1\nName: ultralytics\nVersion: {version}\n")
        assert resolve_package_version(root, "ultralytics")["version"] is None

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
