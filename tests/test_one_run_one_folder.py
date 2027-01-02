"""A run is the one whose results.csv is read, whatever name leads to it: its settings, its records, and what its files show come
from the folder where that file is (PRD 6.3, 8.4.3)."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import pytest
import test_environment_best as env
import yaml
from analyze_dataset import split_hash
from analyze_scaling import label_evidence, merged_its_classes
from common import schema_errors
from conftest import ProjectSpec, build_project
from generate_report import render_markdown
from run_records import results_hash
from test_analyze_scaling import EVALUATOR
from test_comparison_paths import BOX, _Pool, _sufficiency
from test_recorded_runs import FIXTURES, RUN, _accuracy, _baseline, _coco, _entry, _notices, _record
from test_saturation import _report

MIRROR = "mirror/results.csv"
WAYS = ["its own", "a folder link", "a file link", "two file links"]


def _set(results: Path, **args: Any) -> None:
    path = results.with_name("args.yaml")
    path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), **args}))


def _leading_to(root: Path, results: str, way: str, **leftover: Any) -> str:
    """A path of this kind to the run. Beside a link to the file is an args.yaml that differs from the run's in this."""
    run, mirror = root / results, root / MIRROR
    if way == "its own":
        return results
    if way == "a folder link":
        mirror.parent.symlink_to(run.parent, target_is_directory=True)
        return MIRROR
    for folder in (root / "between", mirror.parent) if way == "two file links" else (mirror.parent,):
        folder.mkdir()
        shutil.copy(run.with_name("args.yaml"), folder)
        (folder / "results.csv").symlink_to(run)
        run = folder / "results.csv"
        _set(run, **leftover)
    return MIRROR


@pytest.mark.parametrize("way", WAYS)
class TestTheSettingsOfARun:
    @pytest.mark.parametrize(("own", "leftover", "expected"), [
        (640, 640, "SAME_CONDITIONS"), (640, 320, "SAME_CONDITIONS"), (320, 640, "NOT_COMPARABLE")])
    def test_a_comparison_takes_them_from_where_its_results_are(
            self, tmp_path: Path, way: str, own: int, leftover: int, expected: str) -> None:
        """An args.yaml beside a link had said at which size the run that the link leads to was evaluated."""
        root = build_project(tmp_path, ProjectSpec())
        _set(root / RUN, imgsz=own)
        named = _leading_to(root, RUN, way, imgsz=leftover)
        _record(root, [_entry(RUN, results_hash=results_hash(root / RUN))], run=named, baselines=[_baseline(env.HASH)])
        metric = _accuracy(root)
        assert metric["comparability"] == expected and metric["provenance"]["conditions"]["imgsz"] == own
        assert metric["gap_pp"] == (52.0 if expected == "SAME_CONDITIONS" else None)

    def test_they_are_not_known_when_its_folder_has_none(self, tmp_path: Path, way: str) -> None:
        root = build_project(tmp_path, ProjectSpec())
        named = _leading_to(root, RUN, way)
        (root / RUN).with_name("args.yaml").unlink()
        _record(root, [_entry(RUN, results_hash=results_hash(root / RUN))], run=named, baselines=[_baseline(env.HASH)])
        assert _accuracy(root)["comparability"] == "PARTIAL"

    @pytest.mark.parametrize(("own", "leftover", "status"), [(320, 640, "ESTIMATED"), (640, 320, "UNKNOWN"), (320, 320, "ESTIMATED")])
    def test_a_curve_takes_them_from_there(self, tmp_path: Path, way: str, own: int, leftover: int, status: str) -> None:
        project = _Pool(tmp_path, BOX)
        project.add_repeats(env.HASH, args={"imgsz": 320})
        last = project.entries[-1]
        _set(tmp_path / last["results"], imgsz=own)
        last["results_hash"] = results_hash(tmp_path / last["results"])
        last["results"] = _leading_to(tmp_path, last["results"], way, imgsz=leftover)
        project.write_config(epsilon=0.01)
        assert _sufficiency(_report(project))["status"] == status

    @pytest.mark.parametrize("merged", [False, True])
    def test_what_its_files_show_follows_them(self, tmp_path: Path, way: str, merged: bool) -> None:
        """Whether it merged its classes, and which validation labels it was evaluated on."""
        root = build_project(tmp_path, ProjectSpec(names=("object",)))
        _set(root / RUN, single_cls=merged)
        named = _leading_to(root, RUN, way, single_cls=not merged, data="elsewhere.yaml")
        assert merged_its_classes(root, named) is merged
        own = split_hash(root, root / "data.yaml", "val").split_hash
        assert label_evidence(root, [{"results": named}]) == (frozenset() if merged else {own})


class TestTheHashOfTheCocoFilesRecordedForARun:
    def _project(self, root: Path) -> tuple[Path, str, dict[str, Any]]:
        root = build_project(root, ProjectSpec())
        coco = _coco(root)
        _record(root, [], **coco)
        return root, env._report(root)["data_profile"]["val_split_hash"], coco

    def _named(self, root: Path, style: str) -> str:
        """Another name of the run's results.csv."""
        run = root / RUN
        if style == "capitals":
            if not (root / RUN.upper()).is_file():
                pytest.skip("the file system tells letter cases apart")
            return RUN.upper()
        other = run.with_name("current.csv") if style != "a link elsewhere" else root / "latest.csv"
        os.link(run, other) if style == "a hard link" else other.symlink_to(run)
        return other.relative_to(root).as_posix()

    @pytest.mark.parametrize("style", ["capitals", "a link", "a link elsewhere", "a hard link"])
    def test_it_is_refused_under_every_name_of_the_file(self, tmp_path: Path, style: str) -> None:
        root, profiled, coco = self._project(tmp_path)
        name, hashed = self._named(root, style), {"results_hash": results_hash(root / RUN)}
        _record(root, [_entry(name, profiled, **hashed)], run=RUN, baselines=[_baseline(profiled)], **coco)
        metric = _accuracy(root)
        assert (metric["comparability"], metric["gap_pp"]) == ("PARTIAL", None) and len(_notices(root, "recorded_split_is_coco")) == 1

    @pytest.mark.parametrize("style", ["capitals", "a link", "a hard link"])
    def test_a_curve_refuses_it_too(self, tmp_path: Path, style: str) -> None:
        project = _Pool(tmp_path, BOX)
        project.add_repeats(env.HASH)
        coco = _coco(tmp_path)
        _record(tmp_path, [], **coco)
        project.write_config(epsilon=0.01)
        profiled = _report(project)["data_profile"]["val_split_hash"]
        for entry in project.entries:
            run = tmp_path / entry["results"]
            entry |= {"split_hash": profiled, "results_hash": results_hash(run)}
            if style == "capitals":
                if not run.with_name("RESULTS.CSV").is_file():
                    pytest.skip("the file system tells letter cases apart")
                entry["results"] = entry["results"].replace("results.csv", "RESULTS.CSV")
            else:
                other = run.with_name("current.csv")
                os.link(run, other) if style == "a hard link" else other.symlink_to(run)
                entry["results"] = other.relative_to(tmp_path).as_posix()
        project.write_config(epsilon=0.01)
        found = _sufficiency(_report(project))
        assert found["status"] == "UNKNOWN" and "COCO" in found["reason"]

    @pytest.mark.parametrize("name", ["output/metrics.json", "latest.json"])
    def test_the_log_of_another_framework_may_have_it(self, tmp_path: Path, name: str) -> None:
        root = tmp_path / "project"
        shutil.copytree(FIXTURES / "detectron2", root)
        if name == "latest.json":
            (root / name).symlink_to(root / "output/metrics.json")
        coco = _coco(root)
        _record(root, [], **coco)
        profiled = env._report(root)["data_profile"]["val_split_hash"]
        _record(root, [_entry(name, profiled, results_hash=results_hash(root / name))], **coco)
        assert not _notices(root, "recorded_split_is_coco")


NO_FILE = ["/", "//", ".", "..", "runs", "runs/", "~", "\x00", "a\x00b", "x" * 5000, "missing/results.csv", "/results.csv", RUN + "/x"]


class TestAPathThatNamesNoFile:
    @pytest.mark.parametrize("name", NO_FILE, ids=lambda name: repr(name)[:24])
    def test_it_costs_a_report_only_the_curve(self, tmp_path: Path, name: str) -> None:
        root = build_project(tmp_path, ProjectSpec())
        run = {"results": name, "split_hash": env.HASH, "evaluator": EVALUATOR}
        (root / "scaling_runs.yaml").write_text(yaml.safe_dump({"version": 1, "metric_id": "box_map50_95", "runs": [run]}))
        report = env._report(root)
        assert _sufficiency(report)["status"] == "UNKNOWN" and _sufficiency(report)["reason"].startswith("unreadable_run")
        assert _accuracy(root)["status"] == "MEASURED" and not schema_errors("report.schema.json", report) and render_markdown(report)

    @pytest.mark.parametrize("name", NO_FILE, ids=lambda name: repr(name)[:24])
    def test_an_entry_of_training_runs_is_pointed_out(self, tmp_path: Path, name: str) -> None:
        root = build_project(tmp_path, ProjectSpec())
        _record(root, [_entry(name)])
        assert len(_notices(root, "recorded_run_not_found")) == 1


@pytest.mark.parametrize("spelled", ["{}", "./{}", "runs/../{}", "gone/../{}", "{}/"])
def test_a_curve_reads_a_run_however_its_path_is_written(tmp_path: Path, spelled: str) -> None:
    """As training_runs does."""
    project = _Pool(tmp_path, BOX)
    project.add_repeats(env.HASH)
    project.entries[-1]["results"] = spelled.format(project.entries[-1]["results"])
    project.write_config(epsilon=0.01)
    assert _sufficiency(_report(project))["status"] == "ESTIMATED"
