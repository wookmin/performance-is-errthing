"""Which run an entry of training_runs is the record of, and what the project shows beside it (PRD 6.3, 8.4.2)."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest
import test_environment_best as env
import test_evaluations as evals
import yaml
from analyze_dataset import split_hash
from common import ConfigError
from conftest import ProjectSpec, build_project
from scan_project import load_config
from test_comparison_paths import _Pool, _sufficiency
from test_run_selection import FIXTURES
from test_saturation import _project, _report

RUN = "runs/detect/train/results.csv"
OTHER = "runs/detect/train2/results.csv"
LINK = "runs/detect/latest/results.csv"
NAMED = {"evaluator": {"package": "ultralytics", "version": "8.3.40"}, "imgsz": 640}


def _record(root: Path, entries: list[dict[str, Any]], **config: Any) -> None:
    (root / "inspector.yaml").write_text(json.dumps({"version": 1, "training_runs": entries, **config}))


def _entry(results: str, recorded: str = env.HASH, **fields: str) -> dict[str, str]:
    return {"results": results, "split_hash": recorded, **fields}


def _accuracy(root: Path) -> dict[str, Any]:
    return next(m for m in env._report(root)["metrics"] if m["metric_id"] == "box_map50_95")


def _given(root: Path) -> str | None:
    """The split hash that the analyzed run is given."""
    return _accuracy(root)["provenance"]["target"].get("split_hash")


def _notices(root: Path, name: str) -> list[dict[str, Any]]:
    return [o for o in env._report(root)["observations"] if o["id"] == name]


def test_a_run_recorded_twice_must_be_recorded_alike(tmp_path: Path) -> None:
    first, second = (_entry(name) for name in ("runs/a/results.csv", "./runs/a/results.csv"))
    _record(tmp_path, [first, second])
    assert len(load_config(tmp_path)[0]["training_runs"]) == 2
    for changed in ({"split_hash": env.OTHER_HASH}, {"unnamed_classes": "none"}):
        _record(tmp_path, [first, {**second, **changed}])
        with pytest.raises(ConfigError, match="training_runs/1"):
            load_config(tmp_path)


@pytest.mark.parametrize("spelled", ["{}", "./{}", "runs/../{}", "gone/../{}"])
def test_the_analyzed_run_is_found_however_its_path_is_written(tmp_path: Path, spelled: str) -> None:
    root = build_project(tmp_path, ProjectSpec())
    _record(root, [_entry(spelled.format(RUN))])
    assert _given(root) == env.HASH


class TestOtherLetterCases:
    """Some file systems take them for the same name."""

    def _capitals(self, root: Path, results: str) -> str:
        if not (root / results.upper()).is_file():
            pytest.skip("the file system tells letter cases apart")
        return results.upper()

    def test_the_analyzed_run_keeps_its_record(self, tmp_path: Path) -> None:
        root = build_project(tmp_path, ProjectSpec())
        _record(root, [_entry(self._capitals(root, RUN))])
        assert _given(root) == env.HASH and not _notices(root, "recorded_run_is_linked")

    def test_a_scaling_run_keeps_its_record(self, tmp_path: Path) -> None:
        project = _Pool(tmp_path, "1 .4 .4 .2 .2\n")
        whole, part = project.split("part", "cup"), project.split("part")
        project.add_repeats(whole["split_hash"])
        *first, last = project.entries
        project.record([*({"results": e["results"], **part} for e in first),
                        {"results": self._capitals(tmp_path, last["results"]), **part}])
        assert project.statuses() == {"ESTIMATED"}

    def test_it_must_be_recorded_alike(self, tmp_path: Path) -> None:
        root = build_project(tmp_path, ProjectSpec())
        _record(root, [_entry(RUN), _entry(self._capitals(root, RUN), env.OTHER_HASH)])
        with pytest.raises(ConfigError, match="training_runs/1"):
            load_config(root)


class TestARecordThroughALink:
    """A link such as latest is moved to each new run, which then never was the one that the entry was recorded for."""

    def _runs(self, root: Path, linked: str = "train2") -> Path:
        """Two runs, the second of them the newest, and a link to one."""
        root = build_project(root, ProjectSpec())
        runs = root / "runs/detect"
        shutil.copytree(runs / "train", runs / "train2")
        os.utime(runs / "train/results.csv", (1, 1))
        (runs / "latest").symlink_to(runs / linked, target_is_directory=True)
        return root

    def test_a_run_that_the_link_was_moved_to_is_not_given_it(self, tmp_path: Path) -> None:
        root = self._runs(tmp_path)
        _record(root, [_entry(LINK)], run=OTHER)
        assert _given(root) is None
        [notice] = _notices(root, "recorded_run_is_linked")
        assert notice["severity"] == "INFO" and "training_runs/0" in notice["fact"] and "latest/" not in json.dumps(notice)
        assert not _notices(root, "recorded_run_not_found")

    def test_it_contradicts_no_record(self, tmp_path: Path) -> None:
        root = self._runs(tmp_path)
        _record(root, [_entry(LINK), _entry(OTHER, env.OTHER_HASH), _entry(LINK, env.OTHER_HASH)])
        assert _given(root) == env.OTHER_HASH
        [notice] = _notices(root, "recorded_run_is_linked")
        assert "training_runs/0, training_runs/2" in notice["fact"]

    @pytest.mark.parametrize("linked", ["results.csv", "runs"])
    def test_the_file_or_a_folder_above_can_be_the_link(self, tmp_path: Path, linked: str) -> None:
        root = self._runs(tmp_path)
        if linked == "runs":
            (root / "all").symlink_to(root / "runs", target_is_directory=True)
            name = OTHER.replace("runs/", "all/", 1)
        else:
            name = "runs/detect/newest/results.csv"
            (root / name).parent.mkdir()
            (root / name).symlink_to(root / OTHER)
        _record(root, [_entry(name)], run=OTHER)
        assert _given(root) is None and len(_notices(root, "recorded_run_is_linked")) == 1

    @pytest.mark.parametrize("linked", ["train", "train2"])
    def test_a_run_reached_through_the_link_is_given_its_own(self, tmp_path: Path, linked: str) -> None:
        root = self._runs(tmp_path, linked)
        own = {"train": env.HASH, "train2": env.OTHER_HASH}
        _record(root, [_entry(RUN, own["train"]), _entry(OTHER, own["train2"])], run=LINK)
        assert _given(root) == own[linked] and not _notices(root, "recorded_run_is_linked")

    @pytest.mark.parametrize("linked", ["folder", "file"])
    def test_a_scaling_run_is_held_to_it_alike(self, tmp_path: Path, linked: str) -> None:
        project = _Pool(tmp_path, "1 .4 .4 .2 .2\n")
        whole, part = project.split("part", "cup"), project.split("part")
        project.add_repeats(whole["split_hash"])
        *first, last = project.entries
        run, link = (tmp_path / last["results"]).parent, tmp_path / "latest"
        if linked == "folder":
            link.symlink_to(run, target_is_directory=True)
        else:
            link.mkdir()
            shutil.copy(run / "args.yaml", link)
            (link / "results.csv").symlink_to(run / "results.csv")
        entries = [{"results": e["results"], **part} for e in first]
        project.record([*entries, {"results": "latest/results.csv", **part}])
        assert project.statuses() == {"UNKNOWN"}
        project.record([*entries, {"results": last["results"], **part}])
        last["results"] = "latest/results.csv"
        assert project.statuses() == {"ESTIMATED"}

    def test_what_it_tells_of_its_split_still_counts(self, tmp_path: Path) -> None:
        root = self._runs(tmp_path)
        found = split_hash(root, root / "data.yaml", "val").split_hash
        baseline = {"metric_id": "box_map50_95", "value": 0.3, "source": "paper",
                    "evaluation": {**NAMED, "split_hash": found, "unnamed_classes": "none"}}
        for unnamed, expected in (("none", "SAME_CONDITIONS"), (env.HASH, "PARTIAL")):
            _record(root, [_entry(OTHER, found), _entry(LINK, found, unnamed_classes=unnamed)], run=OTHER, baselines=[baseline])
            assert _accuracy(root)["comparability"] == expected

    def test_a_link_to_nothing_names_no_file(self, tmp_path: Path) -> None:
        root = self._runs(tmp_path)
        shutil.rmtree(root / "runs/detect/train2")
        _record(root, [_entry(LINK)])
        assert _notices(root, "recorded_run_not_found") and not _notices(root, "recorded_run_is_linked")


@pytest.mark.parametrize("analyzed", ["train", "copy"])
def test_runs_that_share_a_file_keep_their_own_records(tmp_path: Path, analyzed: str) -> None:
    """A backup made of hard links is another run folder."""
    root = build_project(tmp_path, ProjectSpec())
    copy = root / "runs/detect/copy"
    copy.mkdir()
    for name in ("results.csv", "args.yaml"):
        os.link(root / "runs/detect/train" / name, copy / name)
    own = {"train": env.HASH, "copy": env.OTHER_HASH}
    _record(root, [_entry(f"runs/detect/{name}/results.csv", recorded) for name, recorded in own.items()],
            run=f"runs/detect/{analyzed}/results.csv")
    assert _given(root) == own[analyzed] and not _notices(root, "recorded_run_is_linked")


@pytest.mark.parametrize("framework", ["ultralytics", "detectron2"])
def test_an_entry_that_names_no_file_is_pointed_out(tmp_path: Path, framework: str) -> None:
    """A mistyped path had left the run without its record, and nothing said so."""
    root = tmp_path / "project"
    if framework == "ultralytics":
        build_project(root, ProjectSpec())
    else:
        shutil.copytree(FIXTURES / framework, root)
        (root / RUN).parent.mkdir(parents=True)
        (root / RUN).write_text("epoch\n")
    (tmp_path / "results.csv").write_text("epoch\n")
    for names in ([], ["runs/detect/trian/results.csv", "../results.csv"]):
        _record(root, [_entry(name) for name in (RUN, *names)],
                **({"run": "output/metrics.json"} if framework == "detectron2" else {}))
        found = _notices(root, "recorded_run_not_found")
        assert len(found) == bool(names)
    assert env._report(root)["framework"]["name"] == framework
    [notice] = found
    assert "training_runs/1, training_runs/2" in notice["fact"] and notice["severity"] == "INFO"
    assert "trian" not in json.dumps(notice) and "../" not in json.dumps(notice)
    assert "remove the entry of a deleted run" in notice["verification"] and "can stay" not in notice["verification"]


class TestTheRunsOwnFilesBesideACocoDataset:
    """A COCO dataset in inspector.yaml is profiled in place of the one that the run was validated on, whose label files can show
    that images were left out."""

    def _coco(self, root: Path) -> dict[str, Any]:
        (root / "coco").mkdir()
        (root / "coco/x.jpg").write_bytes(b"x")
        (root / "coco/val.json").write_text(json.dumps({
            "images": [{"id": 1, "file_name": "x.jpg", "width": 9, "height": 9}], "annotations": [],
            "categories": [{"id": 1, "name": "a"}]}))
        return {"coco": {"val": {"annotations": "coco/val.json", "images": "coco"}}}

    @pytest.mark.parametrize("coco", [False, True])
    @pytest.mark.parametrize(("names", "own", "changed", "expected"), [
        (("person",), {}, False, "PARTIAL"), (("person", "cup"), {}, False, "SAME_CONDITIONS"),
        (("person",), {"unnamed_classes": "none"}, False, "SAME_CONDITIONS"), (("person",), {}, True, "SAME_CONDITIONS")])
    def test_a_baseline_and_the_evaluations_take_them_into_account(
            self, tmp_path: Path, coco: bool, names: tuple, own: dict, changed: bool, expected: str) -> None:
        """Files that changed since say nothing of it. What is recorded for the run says nothing of another evaluation."""
        root = build_project(tmp_path, ProjectSpec(names=names))
        found = split_hash(root, root / "data.yaml", "val").split_hash
        if changed:
            next(iter(sorted(root.rglob("labels/val/*.txt")))).write_text("0 .1 .1 .1 .1\n")
        _record(root, [_entry(RUN, found, **own)], **(self._coco(root) if coco else {}), baselines=[{
            "metric_id": "box_map50_95", "value": 0.3, "source": "paper",
            "evaluation": {**NAMED, "split_hash": found, "unnamed_classes": "none"}}])
        theirs = evals._baseline(dataset={"id": "parts", "split_hash": found, "unnamed_classes": "none"})
        evals._write(root, [evals._record(dataset={"id": "parts", "split_hash": found})], [theirs])
        report = env._report(root)
        accuracy = next(m for m in report["metrics"] if m["metric_id"] == "box_map50_95")
        [compared] = report["evaluations"]["records"][0]["metrics"][0]["comparisons"]
        assert accuracy["comparability"] == expected
        assert compared["comparability"] == ("PARTIAL" if names == ("person",) and not changed else "SAME_CONDITIONS")

    @pytest.mark.parametrize("coco", [False, True])
    @pytest.mark.parametrize(("own", "placed"), [({}, False), ({"unnamed_classes": "none"}, True)])
    def test_so_does_the_saturation_bar(self, tmp_path: Path, coco: bool, own: dict, placed: bool) -> None:
        project = _project(tmp_path)
        root, pool = project.root, project.root / "datasets/pool"
        project.label("0 .5 .5 .2 .2\n", "0 .5 .5 .2 .2\n1 .4 .4 .2 .2\n")
        recorded = split_hash(root, pool / "data.yaml", "val").split_hash
        for entry in project.entries:
            entry["split_hash"] = recorded
        project.write_config(epsilon=0.05)
        config = yaml.safe_load((root / "inspector.yaml").read_text())
        analyzed = config["training_runs"][0]["results"]
        entries = [_entry(analyzed, recorded, **own),
                   *(_entry(e["results"], recorded, unnamed_classes="none") for e in project.entries)]
        (root / "inspector.yaml").write_text(yaml.safe_dump({**config, "training_runs": entries, **(self._coco(root) if coco else {})}))
        bar = _report(project)["progress"]["saturation"]
        assert (bar["observed"] is not None) is placed
        assert placed or "record has no unnamed_classes" in bar["observed_unavailable"]


def test_what_is_needed_names_the_missing_records(tmp_path: Path) -> None:
    """More data scales do not show which images the runs left out."""
    project = _Pool(tmp_path, "1 .4 .4 .2 .2\n", ("part",))
    project.add_repeats(project.split("part")["split_hash"])
    project.write_config(epsilon=0.01)
    report = _report(project)
    assert "no unnamed_classes for 8 run(s)" in _sufficiency(report)["reason"]
    uncomputed = next(u for u in report["uncomputed"] if u["metric_id"] == "data_sufficiency")
    for needs in (report["progress"]["saturation"]["required_inputs"], uncomputed["required_inputs"]):
        assert len(needs) == 1 and "unnamed_classes" in needs[0] and "training_runs" in needs[0]
