"""Choosing the analyzed run explicitly, with `run` in inspector.yaml or `--run`, instead of by modification time.
Nothing is moved or deleted, and an invalid choice is refused rather than replaced by the newest run."""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml
from common import ConfigError, schema_errors
from conftest import FakeRunner
from generate_report import render_markdown
from run_inspection import inspect_project, main

NOW = datetime(2026, 12, 1, 7, 0, tzinfo=timezone.utc)
FIXTURES = Path(__file__).parent / "fixtures" / "frameworks"
D2_LOG = "output/metrics.json"
MM_RUN = "work_dirs/rtmdet_tiny_8xb32-300e_coco/20220902_112414"
OLDER = "runs/detect/older/results.csv"


def _report(root: Path, run: str | None = None) -> dict:
    report = inspect_project(root, runner=FakeRunner({}), reader=lambda _: None, now=lambda: NOW,
                             sleep=lambda _: None, system="Linux", run=run)
    assert schema_errors("report.schema.json", report) == []
    return report


def _with_older_run(root: Path) -> Path:
    """A second YOLO run whose results.csv is older than the default run's."""
    older = root / OLDER
    older.parent.mkdir(parents=True)
    shutil.copy(root / "runs/detect/train/args.yaml", older.parent / "args.yaml")
    rows = (root / "runs/detect/train/results.csv").read_text().splitlines()
    older.write_text("\n".join(rows[:11]) + "\n")
    past = (root / "runs/detect/train/results.csv").stat().st_mtime - 3600
    os.utime(older, (past, past))
    return root


def _config(root: Path, run: str) -> None:
    (root / "inspector.yaml").write_text(yaml.safe_dump({"version": 1, "run": run}))


def _listing(root: Path) -> list[tuple[str, int]]:
    return sorted((str(p.relative_to(root)), p.stat().st_mtime_ns) for p in root.rglob("*"))


class TestDefault:
    def test_newest_run_is_analyzed_and_the_choice_is_named(self, make_project) -> None:
        report = _report(_with_older_run(make_project()))
        assert report["framework"]["source"] == "runs/detect/train/results.csv"
        assert report["framework"]["selected_by"] == "newest_modified"
        observation = next(o for o in report["observations"] if o["id"] == "multiple_runs")
        assert "2 training runs" in observation["fact"]
        assert "--run" in observation["verification"] and "inspector.yaml" in observation["verification"]
        assert "remove" not in observation["verification"]

    def test_project_without_runs_names_no_choice(self, tmp_path: Path) -> None:
        assert _report(tmp_path)["framework"]["selected_by"] == "none"

    def test_selection_is_recorded_from_schema_0_9_0(self, make_project) -> None:
        report = _report(make_project())
        assert report["schema_version"] == "0.14.0" and "selected_by" in report["framework"]


class TestUnreadablePaths:
    """A run that may not be read can be the newest, so the run analyzed in its place is not called the newest."""

    @staticmethod
    def _incomplete(report: dict) -> dict | None:
        return next((o for o in report["observations"] if o["id"] == "run_search_incomplete"), None)

    @pytest.mark.parametrize("mode", [0, 0o600])
    def test_a_closed_run_directory_is_named(self, make_project, deny, mode: int) -> None:
        root = _with_older_run(make_project())
        deny(root / "runs/detect/train", mode)
        report = _report(root)
        assert report["framework"]["source"] == OLDER
        assert report["framework"]["unreadable_paths"] == ["runs/detect/train"]
        observation = self._incomplete(report)
        assert observation is not None and observation["severity"] == "WARNING"
        assert "runs/detect/train" in observation["fact"] and "--run" in observation["verification"]
        markdown = render_markdown(report)
        assert f"`{OLDER}`, the most recently modified of the run files that could be read" in markdown

    def test_a_closed_log_file_is_named(self, make_project, deny) -> None:
        root = make_project()
        shutil.copytree(FIXTURES / "detectron2" / "output", root / "output")
        deny(root / D2_LOG)
        report = _report(root)
        assert report["framework"]["name"] == "ultralytics"
        assert report["framework"]["unreadable_paths"] == [D2_LOG]
        assert self._incomplete(report) is not None

    @pytest.mark.parametrize("name", [".env", "notes.txt", "deploy.yaml", "scalars.json"])
    @pytest.mark.parametrize("directory", [".", "runs/detect", "runs/detect/train"])
    def test_a_denied_file_that_holds_no_run_changes_nothing(self, make_project, deny_status, directory: str,
                                                             name: str) -> None:
        root = make_project(lockfile=None)
        dataset = yaml.safe_load((root / "data.yaml").read_text())
        (root / "data.yaml").unlink()
        (root / "datasets/data.yaml").write_text(yaml.safe_dump({**dataset, "path": "robot"}))
        (root / directory / name).write_text("not for the report")
        expected = _report(root)
        deny_status(root / directory / name)
        assert expected["framework"]["source"] == "runs/detect/train/results.csv"
        assert expected["data_profile"] is not None
        assert _report(root) == expected

    def test_a_denied_run_file_is_named_and_the_search_goes_on(self, make_project, deny_status) -> None:
        root = _with_older_run(make_project())
        deny_status(root / "runs/detect/train/results.csv")
        shutil.copytree(root / "runs/detect/older", root / "runs/detect/train/nested")
        report = _report(root)
        assert report["framework"]["source"] in (OLDER, "runs/detect/train/nested/results.csv")
        assert report["framework"]["detected"]["ultralytics"] == 2
        assert report["framework"]["unreadable_paths"] == ["runs/detect/train/results.csv"]
        assert self._incomplete(report) is not None

    @pytest.mark.parametrize("log", [D2_LOG, f"{MM_RUN}/vis_data/scalars.json"])
    def test_a_denied_log_is_named(self, make_project, deny_status, log: str) -> None:
        root = make_project()
        (root / log).parent.mkdir(parents=True)
        (root / log).write_text("{}")
        deny_status(root / log)
        assert _report(root)["framework"]["unreadable_paths"] == [log]

    @pytest.mark.parametrize("name", ["data.yaml", "robot.yaml"])
    def test_a_denied_dataset_yaml_is_the_reason_the_profile_is_missing(self, make_project, deny_status,
                                                                       name: str) -> None:
        root = make_project()
        (root / "data.yaml").rename(root / name)
        args = root / "runs/detect/train/args.yaml"
        args.write_text(yaml.safe_dump({**yaml.safe_load(args.read_text()), "data": name}))
        deny_status(root / name)
        report = _report(root)
        assert report["framework"]["source"] == "runs/detect/train/results.csv"
        assert report["data_profile_unavailable"]["reason"] == f"{name} could not be read"

    @staticmethod
    def _with_another_dataset(root: Path, own: str, data: str) -> Path:
        """The run's dataset YAML moved to own and named by data in its args.yaml, next to another readable dataset."""
        (root / own).parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(root / "datasets", root / "other/datasets")
        shutil.copy(root / "data.yaml", root / "other/data.yaml")
        (root / "data.yaml").rename(root / own)
        args = root / "runs/detect/train/args.yaml"
        args.write_text(yaml.safe_dump({**yaml.safe_load(args.read_text()), "data": data}))
        return root / own

    def _assert_no_other_dataset(self, root: Path, name: str) -> None:
        report = _report(root)
        assert report["framework"]["source"] == "runs/detect/train/results.csv"
        assert report["data_profile"] is None
        assert report["data_profile_unavailable"]["reason"] == f"{name} could not be read"

    def test_another_dataset_does_not_replace_the_denied_one_of_the_run(self, make_project, deny_status) -> None:
        root = make_project()
        deny_status(self._with_another_dataset(root, "mine.yaml", "mine.yaml"))
        self._assert_no_other_dataset(root, "mine.yaml")

    @pytest.mark.parametrize("mode", [0, 0o600])
    def test_another_dataset_does_not_replace_one_in_a_closed_directory(self, make_project, deny, mode: int) -> None:
        root = make_project()
        deny(self._with_another_dataset(root, "configs/mine.yaml", "configs/mine.yaml").parent, mode)
        self._assert_no_other_dataset(root, "mine.yaml")

    @pytest.mark.parametrize("name", ["data.yaml", "mine.yaml"])
    def test_a_dataset_is_not_the_only_one_when_another_may_not_be_read(self, make_project, deny, name: str) -> None:
        """With both readable, the profile is refused as ambiguous, since the run was trained on another machine."""
        root = make_project()
        own = self._with_another_dataset(root, name, f"/elsewhere/{name}")
        assert "2 candidate dataset YAML files" in _report(root)["data_profile_unavailable"]["reason"]
        deny(own)
        self._assert_no_other_dataset(root, name)

    def test_a_denied_dataset_the_run_does_not_use_changes_nothing(self, make_project, deny_status) -> None:
        root = make_project()
        own = self._with_another_dataset(root, "mine.yaml", "mine.yaml")
        expected = _report(root)
        deny_status(root / "other/data.yaml")
        assert _report(root) == expected and expected["data_profile"]["source"] == own.name

    @pytest.mark.parametrize("task", ["detect", "segment"])
    @pytest.mark.parametrize("closed", ["status", "content", "syntax"])
    def test_an_args_yaml_that_cannot_be_read_is_not_said_to_be_silent(self, make_project, deny, deny_status, task: str,
                                                                       closed: str) -> None:
        root = make_project()
        args = root / "runs/detect/train/args.yaml"
        args.write_text(yaml.safe_dump({**yaml.safe_load(args.read_text()), "task": task}))
        problem = "args.yaml could not be read"
        if closed == "status":
            deny_status(args)
        elif closed == "content":
            deny(args)
        else:
            args.write_text("task: [detect")
            problem = "args.yaml is not valid YAML"
        report = _report(root)
        assert report["framework"]["task_note"].startswith(f"{problem}, and results.csv has no column")
        device = next(d for d in report["devices"] if d["role"] == "training_device")
        assert device["reason"] == f"{problem}, and inspector.yaml names no training device"
        assert "names no task" not in render_markdown(report)

    def test_the_task_of_a_run_with_a_closed_args_yaml_is_read_from_its_columns(self, make_project, deny) -> None:
        root = make_project()
        results = root / "runs/detect/train/results.csv"
        lines = results.read_text().splitlines()
        results.write_text("\n".join([f"{lines[0]},metrics/mAP50-95(M)", *(f"{line},0.1" for line in lines[1:])]) + "\n")
        deny(root / "runs/detect/train/args.yaml")
        assert "The run's task is segment (its results.csv columns; args.yaml could not be read)" in render_markdown(_report(root))

    def test_an_empty_closed_directory_hides_no_run(self, make_project, deny) -> None:
        root = make_project()
        (root / "spare").mkdir()
        deny(root / "spare", 0o600)
        report = _report(root)
        assert "unreadable_paths" not in report["framework"] and self._incomplete(report) is None

    def test_a_project_whose_only_run_is_closed_says_so(self, make_project, deny) -> None:
        root = make_project()
        deny(root / "runs")
        report = _report(root)
        assert report["framework"]["selected_by"] == "none"
        observation = self._incomplete(report)
        assert observation is not None and "runs" in observation["fact"]

    def test_only_the_first_paths_are_listed_with_the_total(self, make_project, deny) -> None:
        root = make_project()
        for index in range(5):
            (root / f"closed{index}").mkdir()
            deny(root / f"closed{index}")
        report = _report(root)
        assert len(report["framework"]["unreadable_paths"]) == 5
        observation = self._incomplete(report)
        assert observation is not None and observation["fact"].startswith("5 ")
        assert "closed2" in observation["fact"] and "closed3" not in observation["fact"]

    def test_a_named_run_does_not_depend_on_the_search(self, make_project, deny) -> None:
        root = _with_older_run(make_project())
        deny(root / "runs/detect/train")
        report = _report(root, OLDER)
        assert "unreadable_paths" not in report["framework"] and self._incomplete(report) is None

    def test_directories_that_are_never_searched_are_not_named(self, make_project, deny) -> None:
        root = make_project()
        (root / ".cache").mkdir()
        deny(root / ".cache")
        deny(root / "runs/detect/train/weights")
        report = _report(root)
        assert "unreadable_paths" not in report["framework"] and self._incomplete(report) is None


class TestInspectorYaml:
    def test_older_results_csv_is_analyzed(self, make_project) -> None:
        root = _with_older_run(make_project())
        _config(root, OLDER)
        before = _listing(root)
        report = _report(root)
        assert report["framework"]["source"] == OLDER and report["framework"]["selected_by"] == "inspector_yaml"
        primary = next(m for m in report["metrics"] if m["metric_id"] == "box_map50_95")
        assert primary["provenance"]["source"].startswith("runs/detect/older/")
        assert not any(o["id"] == "multiple_runs" for o in report["observations"])
        assert _listing(root) == before

    def test_run_directory_is_accepted(self, make_project) -> None:
        root = _with_older_run(make_project())
        _config(root, "runs/detect/older")
        assert _report(root)["framework"]["source"] == OLDER

    def test_explicit_log_overrides_a_newer_yolo_run(self, make_project) -> None:
        root = make_project()
        shutil.copytree(FIXTURES / "detectron2" / "output", root / "output")
        past = (root / "runs/detect/train/results.csv").stat().st_mtime - 3600
        os.utime(root / D2_LOG, (past, past))
        _config(root, D2_LOG)
        framework = _report(root)["framework"]
        assert framework["name"] == "detectron2" and framework["source"] == D2_LOG

    def test_mmdetection_run_directory_finds_its_scalars(self, tmp_path: Path) -> None:
        root = tmp_path / "project"
        shutil.copytree(FIXTURES / "mmdetection", root)
        _config(root, MM_RUN)
        framework = _report(root)["framework"]
        assert framework["name"] == "mmdetection" and framework["source"] == f"{MM_RUN}/vis_data/scalars.json"

    def test_markdown_says_how_the_run_was_chosen(self, make_project) -> None:
        root = _with_older_run(make_project())
        _config(root, OLDER)
        assert "selected by `run` in inspector.yaml" in render_markdown(_report(root))


class TestCommandLine:
    def test_run_argument_overrides_inspector_yaml(self, make_project) -> None:
        root = _with_older_run(make_project())
        _config(root, "runs/detect/train/results.csv")
        framework = _report(root, run=OLDER)["framework"]
        assert framework["source"] == OLDER and framework["selected_by"] == "command_line"

    def test_main_accepts_run(self, make_project, capsys: pytest.CaptureFixture, monkeypatch) -> None:
        import run_inspection
        root = _with_older_run(make_project())
        monkeypatch.setattr(run_inspection, "make_runner", lambda _: FakeRunner({}))
        assert main(["--project", str(root), "--run", OLDER, "--json", "--gpu-samples", "1",
                     "--gpu-interval", "0"]) == 0
        assert json.loads(capsys.readouterr().out)["framework"]["source"] == OLDER

    def test_invalid_run_argument_exits_2(self, make_project, capsys: pytest.CaptureFixture) -> None:
        root = make_project()
        assert main(["--project", str(root), "--run", "missing/results.csv"]) == 2
        assert "--run" in capsys.readouterr().err


class TestRefusals:
    @pytest.mark.parametrize("run, fragment", [
        ("missing/results.csv", "not a file or directory"),
        ("data.yaml", "not a run file"),
        ("datasets", "no run file"),
    ])
    def test_invalid_choice_is_refused_not_replaced(self, make_project, run: str, fragment: str) -> None:
        root = make_project()
        _config(root, run)
        with pytest.raises(ConfigError, match=fragment):
            _report(root)

    @pytest.mark.parametrize("run", ["runs/detect/train", "runs/detect/train/results.csv"])
    @pytest.mark.parametrize("closed", ["runs/detect", "runs/detect/train"])
    def test_a_choice_that_cannot_be_reached_is_refused(self, make_project, deny, run: str, closed: str) -> None:
        root = make_project()
        _config(root, run)
        deny(root / closed, 0o600)
        with pytest.raises(ConfigError, match="could not be read"):
            _report(root)

    def test_directory_with_two_run_files_is_ambiguous(self, make_project) -> None:
        root = make_project()
        shutil.copy(FIXTURES / "detectron2" / D2_LOG, root / "runs/detect/train/metrics.json")
        _config(root, "runs/detect/train")
        with pytest.raises(ConfigError, match="more than one run file"):
            _report(root)

    def test_parent_segments_fail_the_schema(self, make_project) -> None:
        root = make_project()
        _config(root, "../elsewhere/results.csv")
        with pytest.raises(ConfigError):
            _report(root)

    def test_symlink_outside_the_project_is_refused(self, tmp_path: Path, make_project) -> None:
        root = make_project()
        outside = tmp_path / "outside"
        shutil.copytree(FIXTURES / "detectron2" / "output", outside)
        os.symlink(outside, root / "linked")
        _config(root, "linked/metrics.json")
        with pytest.raises(ConfigError, match="inside the project"):
            _report(root)

    def test_metrics_json_from_another_tool_is_not_a_run_file(self, make_project) -> None:
        root = make_project()
        (root / "other").mkdir()
        (root / "other" / "metrics.json").write_text('{"accuracy": 0.9}\n')
        _config(root, "other/metrics.json")
        with pytest.raises(ConfigError, match="not a run file"):
            _report(root)

    def test_run_directory_reads_no_file_outside_the_project(self, tmp_path: Path, make_project,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
        import framework_logs
        root = make_project()
        outside = tmp_path / "outside"
        shutil.copytree(FIXTURES / "detectron2" / "output", outside)
        (root / "chosen").mkdir()
        os.symlink(outside / "metrics.json", root / "chosen" / "metrics.json")
        _config(root, "chosen")
        read: list[Path] = []
        original = framework_logs.first_json_line
        monkeypatch.setattr(framework_logs, "first_json_line", lambda p: read.append(Path(p).resolve()) or original(p))
        with pytest.raises(ConfigError, match="inside the project"):
            _report(root)
        assert (outside / "metrics.json").resolve() not in read
