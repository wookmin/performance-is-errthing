"""Which run an entry of training_runs is the record of, and what the project shows beside it (PRD 6.3, 8.4.3)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

import analyze_dataset
import pytest
import run_records
import test_environment_best as env
import test_evaluations as evals
import yaml
from analyze_dataset import split_hash
from analyze_scaling import label_evidence, listed_runs
from common import ConfigError
from conftest import ProjectSpec, build_project
from generate_report import render_markdown
from run_records import RunRecords, Standing, read_records, results_hash
from scan_project import load_config
from test_analyze_scaling import EVALUATOR
from test_comparison_paths import BOX, _Pool, _sufficiency
from test_run_selection import FIXTURES
from test_saturation import _project, _report

RUN = "runs/detect/train/results.csv"
OTHER = "runs/detect/train2/results.csv"
LINK = "runs/detect/latest/results.csv"
LINKED_FILE = "runs/detect/file/results.csv"
NAMED = {"evaluator": {"package": "ultralytics", "version": "8.3.40"}, "imgsz": 640}


def _record(root: Path, entries: list[dict[str, Any]], **config: Any) -> None:
    (root / "inspector.yaml").write_text(json.dumps({"version": 1, "training_runs": entries, **config}))


def _entry(results: str | None, recorded: str = env.HASH, **fields: Any) -> dict[str, Any]:
    return {"results": results, "split_hash": recorded, "evaluator": NAMED["evaluator"], **fields}


def _baseline(recorded: str, **fields: str) -> dict[str, Any]:
    return {"metric_id": "box_map50_95", "value": 0.3, "source": "paper", "evaluation": {**NAMED, "split_hash": recorded, **fields}}


def _records(root: Path) -> RunRecords:
    return read_records(root, load_config(root)[0]["training_runs"])


def _trained_again(run: Path) -> None:
    """Another run's results in the folder."""
    rows = (run / "results.csv").read_text().splitlines()
    (run / "results.csv").write_text("\n".join(rows[:-1]) + "\n")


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
    assert _records(tmp_path).unattached == {Standing.UNFOUND: [0, 1]}
    for changed in ({"split_hash": env.OTHER_HASH}, {"unnamed_classes": "none"}):
        _record(tmp_path, [first, {**second, **changed}])
        with pytest.raises(ConfigError, match="training_runs/1"):
            _records(tmp_path)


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
            _records(root)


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

    def test_what_it_tells_of_its_split_still_counts(self, tmp_path: Path) -> None:
        root = self._runs(tmp_path)
        found = split_hash(root, root / "data.yaml", "val").split_hash
        baseline = _baseline(found, unnamed_classes="none")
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
    assert "set its results to null" in notice["verification"] and "remove" not in notice["verification"]
    assert notice["evidence"] == (["box_map50_95"] if framework == "ultralytics" else []) + ["data_sufficiency"]


def _coco(root: Path) -> dict[str, Any]:
    """A COCO dataset in the project, as inspector.yaml names it."""
    (root / "coco").mkdir()
    (root / "coco/x.jpg").write_bytes(b"x")
    (root / "coco/val.json").write_text(json.dumps({
        "images": [{"id": 1, "file_name": "x.jpg", "width": 9, "height": 9}], "annotations": [],
        "categories": [{"id": 1, "name": "a"}]}))
    return {"coco": {"val": {"annotations": "coco/val.json", "images": "coco"}}}


class TestTheRunsOwnFilesBesideACocoDataset:
    """A COCO dataset in inspector.yaml is profiled in place of the one that the run was validated on, whose label files can show
    that images were left out."""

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
        _record(root, [_entry(RUN, found, **own)], **(_coco(root) if coco else {}),
                baselines=[_baseline(found, unnamed_classes="none")])
        theirs = evals._baseline(dataset={"id": "parts", "split_hash": found, "unnamed_classes": "none"})
        evals._write(root, [evals._record(dataset={"id": "parts", "split_hash": found})], [theirs])
        report = env._report(root)
        accuracy = next(m for m in report["metrics"] if m["metric_id"] == "box_map50_95")
        [compared] = report["evaluations"]["records"][0]["metrics"][0]["comparisons"]
        assert accuracy["comparability"] == expected
        assert compared["comparability"] == ("PARTIAL" if names == ("person",) and not changed else "SAME_CONDITIONS")

    @pytest.mark.parametrize("coco", [False, True])
    @pytest.mark.parametrize(("names", "expected"), [(("person",), "PARTIAL"), (("person", "cup"), "SAME_CONDITIONS")])
    def test_they_do_when_the_train_split_cannot_be_read(self, tmp_path: Path, coco: bool, names: tuple, expected: str) -> None:
        root = build_project(tmp_path, ProjectSpec(names=names))
        found = split_hash(root, root / "data.yaml", "val").split_hash
        for images in root.rglob("images/train"):
            shutil.rmtree(images)
        _record(root, [_entry(RUN, found)], **(_coco(root) if coco else {}), baselines=[_baseline(found, unnamed_classes="none")])
        assert _accuracy(root)["comparability"] == expected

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
        entries = [_entry(analyzed, recorded, evaluator=EVALUATOR, **own),
                   *(_entry(e["results"], recorded, unnamed_classes="none", evaluator=EVALUATOR) for e in project.entries)]
        (root / "inspector.yaml").write_text(yaml.safe_dump({**config, "training_runs": entries, **(_coco(root) if coco else {})}))
        bar = _report(project)["progress"]["saturation"]
        assert (bar["observed"] is not None) is placed
        assert placed or "record has no unnamed_classes" in bar["observed_unavailable"]

    @pytest.mark.parametrize(("names", "status"), [(("part",), "UNKNOWN"), (("part", "cup"), "ESTIMATED")])
    def test_so_does_the_curve(self, tmp_path: Path, names: tuple[str, ...], status: str) -> None:
        """The dataset YAMLs of the scaling runs name every class."""
        project = _Pool(tmp_path, "1 .4 .4 .2 .2\n")
        project.add_repeats(project.split(*names)["split_hash"])
        project.write_config(epsilon=0.01)
        own = tmp_path / "runs/own"
        shutil.copytree((tmp_path / project.entries[0]["results"]).parent, own)
        args = yaml.safe_load((own / "args.yaml").read_text())
        (own / "args.yaml").write_text(yaml.safe_dump({**args, "data": "datasets/pool/data.yaml"}))
        _record(tmp_path, [], run="runs/own/results.csv")
        assert _sufficiency(_report(project))["status"] == status


class TestWhatIsNeededWhenRecordsAreTheReason:
    """More data scales settle none of it."""

    def _needs(self, project: _Pool) -> tuple[str, str]:
        project.write_config(epsilon=0.01)
        report = _report(project)
        uncomputed = next(u for u in report["uncomputed"] if u["metric_id"] == "data_sufficiency")
        needs = uncomputed["required_inputs"]
        assert report["progress"]["saturation"]["required_inputs"] == needs and len(needs) == 1
        return _sufficiency(report)["reason"], needs[0]

    def test_none_is_given(self, tmp_path: Path) -> None:
        project = _Pool(tmp_path, "1 .4 .4 .2 .2\n", ("part",))
        project.add_repeats(project.split("part")["split_hash"])
        reason, needed = self._needs(project)
        assert "no unnamed_classes for 8 run(s)" in reason and "unnamed_classes" in needed and "training_runs" in needed

    def test_they_differ(self, tmp_path: Path) -> None:
        project = _Pool(tmp_path, "1 .4 .4 .2 .2\n")
        whole, part = project.split("part", "cup"), project.split("part")
        project.add_repeats(whole["split_hash"])
        project.record([{"results": e["results"], **(part if i else whole)} for i, e in enumerate(project.entries)])
        reason, needed = self._needs(project)
        assert "unnamed_classes differs" in reason and "trained again" in needed

    def test_two_split_hashes_are_given_for_one_run(self, tmp_path: Path) -> None:
        project = _Pool(tmp_path, BOX)
        project.add_repeats(project.split("part", "cup")["split_hash"])
        project.record([_entry(project.entries[3]["results"], env.OTHER_HASH, evaluator=EVALUATOR)])
        reason, needed = self._needs(project)
        assert "more than one split_hash" in reason and "split_hash" in needed

    @pytest.mark.parametrize("version", [None, "8.3.1"])
    def test_an_evaluator_version_is_missing_or_differs(self, tmp_path: Path, version: str | None) -> None:
        project = _Pool(tmp_path, BOX)
        project.add_repeats(project.split("part", "cup")["split_hash"])
        last = project.entries[-1]
        last["evaluator"] = {**last["evaluator"], "version": version}
        if version is None:
            del last["evaluator"]
        project.record([])
        reason, needed = self._needs(project)
        assert "evaluator version" in reason and "evaluator" in needed


class TestTheHashOfTheResults:
    """results_hash ties an entry to the run, and not only to its folder."""

    def _runs(self, root: Path, linked: str = "train2") -> tuple[Path, dict[str, str]]:
        """Two runs with results of their own, the second the newest, a link to one, and their hashes."""
        root = build_project(root, ProjectSpec())
        runs = root / "runs/detect"
        shutil.copytree(runs / "train", runs / "train2")
        _trained_again(runs / "train2")
        os.utime(runs / "train/results.csv", (1, 1))
        (runs / "latest").symlink_to(runs / linked, target_is_directory=True)
        (runs / "file").mkdir()
        (runs / "file/results.csv").symlink_to(runs / linked / "results.csv")
        return root, {name: results_hash(runs / name / "results.csv") for name in ("train", "train2")}

    def test_the_report_gives_it(self, tmp_path: Path) -> None:
        root = build_project(tmp_path, ProjectSpec())
        found = env._report(root)["framework"]["results_hash"]
        rows = (root / RUN).read_bytes().splitlines()
        assert found == "sha256:" + hashlib.sha256(b"".join(row + b"\n" for row in rows)).hexdigest()
        assert found in render_markdown(env._report(root))
        (root / RUN).write_bytes(b"\r\n".join(rows) + b"\r\n")
        assert env._report(root)["framework"]["results_hash"] == found

    @pytest.mark.parametrize(("path", "recorded", "given"), [
        (LINK, "train2", True), (LINK, "train", False), (LINKED_FILE, "train2", True), (LINKED_FILE, "train", False),
        (OTHER, "train2", True), (OTHER, "train", False)])
    def test_an_entry_is_given_to_the_run_that_it_names(self, tmp_path: Path, path: str, recorded: str, given: bool) -> None:
        root, hashes = self._runs(tmp_path)
        _record(root, [_entry(path, results_hash=hashes[recorded])], run=OTHER)
        assert _given(root) == (env.HASH if given else None)
        notices = _notices(root, "recorded_run_replaced")
        assert len(notices) == (not given) and not _notices(root, "recorded_run_is_linked")
        assert given or ("training_runs/0" in notices[0]["fact"] and notices[0]["severity"] == "INFO")
        assert given or "the path of the recorded run's own folder" in notices[0]["verification"]

    def test_a_folder_that_was_trained_in_again_holds_another_run(self, tmp_path: Path) -> None:
        root = build_project(tmp_path, ProjectSpec())
        run = (root / RUN).parent
        first = _entry(RUN, results_hash=results_hash(root / RUN))
        _trained_again(run)
        second = _entry(RUN, env.OTHER_HASH, results_hash=results_hash(root / RUN))
        _record(root, [first])
        assert _given(root) is None
        _record(root, [first, second])
        assert _given(root) == env.OTHER_HASH

    @pytest.mark.parametrize("other", [{}, {"hashed": True}])
    def test_two_entries_of_one_run_must_agree(self, tmp_path: Path, other: dict) -> None:
        """Neither shows which split hash was the one recorded right after the run."""
        root = build_project(tmp_path, ProjectSpec())
        ours = {"results_hash": results_hash(root / RUN)}
        theirs = ours if other else {}
        _record(root, [_entry(RUN, **ours), _entry(RUN, **theirs)])
        assert _given(root) == env.HASH
        _record(root, [_entry(RUN, **ours), _entry(RUN, env.OTHER_HASH, **theirs)])
        with pytest.raises(ConfigError, match="training_runs/1"):
            _records(root)

    def test_runs_that_are_gone_from_one_folder_do_not_contradict_each_other(self, tmp_path: Path) -> None:
        root = build_project(tmp_path, ProjectSpec())
        _record(root, [_entry("runs/gone/results.csv", recorded, results_hash=recorded) for recorded in (env.HASH, env.OTHER_HASH)])
        assert len(_notices(root, "recorded_run_not_found")) == 1

    def test_results_that_cannot_be_read_name_no_run(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        root = build_project(tmp_path, ProjectSpec())
        _record(root, [_entry(RUN, results_hash=env.HASH)])

        def denied(path: Path) -> str:
            raise PermissionError(path)
        monkeypatch.setattr(run_records, "results_hash", denied)
        assert _records(root).unattached == {Standing.UNFOUND: [0]}


class TestAnEntryWithoutAHash:
    """It says nothing of the run that is there now once the hash in another entry shows that the folder held another."""

    def _project(self, root: Path, where: str, *others: dict[str, Any]) -> Path:
        """The entry without a hash, and one of the same run with its hash in some file."""
        root = build_project(root, ProjectSpec())
        hashed = _entry(RUN, results_hash=results_hash(root / RUN))
        listed = {"version": 1, "metric_id": "box_map50_95", "runs": [{**hashed, "evaluator": NAMED["evaluator"]}]}
        _record(root, [_entry(RUN), *([hashed] if where == "training_runs" else []), *others])
        if where == "scaling_runs.yaml":
            (root / where).write_text(yaml.safe_dump(listed))
        if where == "a setting":
            (root / "a.yaml").write_text(yaml.safe_dump(listed))
            env._write(root, [env._accuracy("a", 0.5)], [env._setting("a", "a", scaling_runs="a.yaml")], constraints=[])
        return root

    @pytest.mark.parametrize("where", ["training_runs", "scaling_runs.yaml", "a setting"])
    def test_is_not_given_to_another_run_in_the_folder(self, tmp_path: Path, where: str) -> None:
        root = self._project(tmp_path, where)
        assert _given(root) == env.HASH and not _notices(root, "recorded_run_replaced")
        _trained_again((root / RUN).parent)
        assert _given(root) is None
        [notice] = _notices(root, "recorded_run_replaced")
        assert "training_runs/0" in notice["fact"] and "results_hash" in notice["verification"]

    def test_does_not_contradict_the_record_of_the_run_that_is_there_now(self, tmp_path: Path) -> None:
        root = self._project(tmp_path, "training_runs")
        entries = json.loads((root / "inspector.yaml").read_text())["training_runs"]
        _trained_again((root / RUN).parent)
        _record(root, [*entries, _entry(RUN, env.OTHER_HASH, results_hash=results_hash(root / RUN))])
        assert _given(root) == env.OTHER_HASH

    def test_is_kept_when_the_hash_was_recorded_through_a_link_that_moved(self, tmp_path: Path) -> None:
        root = build_project(tmp_path, ProjectSpec())
        (root / LINK).parent.symlink_to((root / RUN).parent, target_is_directory=True)
        _record(root, [_entry(RUN), _entry(LINK, results_hash=env.OTHER_HASH)], run=RUN)
        assert _given(root) == env.HASH

    def test_is_not_given_to_a_scaling_run(self, tmp_path: Path) -> None:
        project = _Pool(tmp_path, BOX)
        project.add_repeats(project.split("part", "cup")["split_hash"])
        last = project.entries[-1]
        recorded = {"results": last["results"], "split_hash": last["split_hash"]}
        hashed = {**recorded, "results_hash": results_hash(tmp_path / last["results"])}
        project.record([recorded, hashed])
        assert project.statuses() == {"ESTIMATED"}
        _trained_again((tmp_path / last["results"]).parent)
        assert project.statuses() == {"UNKNOWN"}


class TestTheSplitHashBesideACocoDataset:
    """The data profile gives the hash of the COCO files, on which no run with a results.csv was validated."""

    def _project(self, root: Path) -> tuple[Path, dict[str, Any], Any]:
        root = build_project(root, ProjectSpec())
        return root, _coco(root), split_hash(root, root / "data.yaml", "val")

    def test_the_report_gives_that_of_the_run(self, tmp_path: Path) -> None:
        root, coco, own = self._project(tmp_path)
        assert "val_split_hash" not in env._report(root)["framework"]
        _record(root, [], **coco)
        report = env._report(root)
        found = report["framework"]
        assert (found["val_split_hash"], found["val_unnamed_classes"]) == (own.split_hash, own.unnamed_classes)
        assert report["data_profile"]["val_split_hash"] not in (None, own.split_hash)
        [line] = [line for line in render_markdown(report).splitlines() if line.startswith("Framework:")]
        assert own.split_hash in line and "not those of the Data Profile" in line

    def test_it_gives_none_when_the_split_cannot_be_read(self, tmp_path: Path) -> None:
        root, coco, _ = self._project(tmp_path)
        (root / "data.yaml").unlink()
        _record(root, [], **coco)
        assert "val_split_hash" not in env._report(root)["framework"]

    def test_that_of_the_coco_files_is_the_record_of_no_run(self, tmp_path: Path) -> None:
        root, coco, own = self._project(tmp_path)
        _record(root, [], **coco)
        profiled = env._report(root)["data_profile"]["val_split_hash"]
        for recorded, comparability in ((profiled, "PARTIAL"), (own.split_hash, "SAME_CONDITIONS")):
            _record(root, [_entry(RUN, recorded)], **coco, baselines=[_baseline(recorded)])
            notices = _notices(root, "recorded_split_is_coco")
            assert _accuracy(root)["comparability"] == comparability and len(notices) == (recorded == profiled)
        _record(root, [_entry(RUN, profiled)], **coco)
        [notice] = _notices(root, "recorded_split_is_coco")
        assert "training_runs/0" in notice["fact"] and "framework.val_split_hash" in notice["verification"]

    def test_it_can_be_that_of_a_run_of_another_framework(self, tmp_path: Path) -> None:
        """Such a run may have been evaluated on the COCO files."""
        root = tmp_path / "project"
        shutil.copytree(FIXTURES / "detectron2", root)
        coco = _coco(root)
        _record(root, [], **coco)
        profiled = env._report(root)["data_profile"]["val_split_hash"]
        _record(root, [_entry("output/metrics.json", profiled)], **coco)
        assert not _notices(root, "recorded_split_is_coco")

    def test_it_says_nothing_of_a_scaling_run(self, tmp_path: Path) -> None:
        project = _Pool(tmp_path, BOX)
        project.add_repeats(env.HASH)
        coco = _coco(tmp_path)
        project.write_config(epsilon=0.01)
        _record(tmp_path, [], **coco)
        report = _report(project)
        assert _sufficiency(report)["status"] == "ESTIMATED"
        for entry in project.entries:
            entry["split_hash"] = report["data_profile"]["val_split_hash"]
        project.write_config(epsilon=0.01)
        found = _report(project)
        [needed] = next(u for u in found["uncomputed"] if u["metric_id"] == "data_sufficiency")["required_inputs"]
        assert _sufficiency(found)["reason"].startswith("incomparable_runs") and "COCO" in _sufficiency(found)["reason"]
        assert "split_hash" in needed


class TestAnEntryThatNamesNoRun:
    """results: null keeps what the entry of a deleted run tells of its split, without giving it to a later run."""

    def test_it_is_evidence_only(self, tmp_path: Path) -> None:
        root = build_project(tmp_path, ProjectSpec())
        found = split_hash(root, root / "data.yaml", "val").split_hash
        baselines = [_baseline(found, unnamed_classes="none")]
        for entries, expected in (([], "SAME_CONDITIONS"), ([_entry(None, found, unnamed_classes=env.HASH)], "PARTIAL"),
                                  ([_entry(None, env.OTHER_HASH, unnamed_classes=env.HASH)], "SAME_CONDITIONS")):
            _record(root, [_entry(RUN, found), *entries], baselines=baselines)
            assert _accuracy(root)["comparability"] == expected
            assert not [o for o in env._report(root)["observations"] if o["id"].startswith("recorded_run")]

    def test_results_must_still_be_written(self, tmp_path: Path) -> None:
        _record(tmp_path, [{"split_hash": env.HASH}])
        with pytest.raises(ConfigError, match="results"):
            load_config(tmp_path)


class TestTheRunOfAScalingEntry:
    """scaling_runs.yaml gives a split hash and an evaluator beside a path too."""

    def _project(self, root: Path) -> tuple[_Pool, dict[str, Any], Path]:
        project = _Pool(root, BOX)
        project.add_repeats(project.split("part", "cup")["split_hash"])
        last = project.entries[-1]
        return project, last, (root / last["results"]).parent

    def _outcome(self, project: _Pool, *records: dict[str, Any]) -> tuple[str, str, list[str]]:
        project.record(list(records))
        project.write_config(epsilon=0.01)
        report = _report(project)
        found = _sufficiency(report)
        needs = next((u["required_inputs"] for u in report["uncomputed"] if u["metric_id"] == "data_sufficiency"), [])
        return found["status"], found["reason"], needs

    @pytest.mark.parametrize("linked", ["folder", "file"])
    def test_a_link_needs_the_hash_of_the_results(self, tmp_path: Path, linked: str) -> None:
        project, last, run = self._project(tmp_path)
        link, later = tmp_path / "latest", tmp_path / "runs/later"
        shutil.copytree(run, later)
        _trained_again(later)

        def lead_to(folder: Path) -> None:
            if link.is_symlink() or link.exists():
                link.unlink() if link.is_symlink() else shutil.rmtree(link)
            if linked == "folder":
                link.symlink_to(folder, target_is_directory=True)
                return
            link.mkdir()
            shutil.copy(folder / "args.yaml", link)
            (link / "results.csv").symlink_to(folder / "results.csv")
        recorded = {"results": last["results"], "split_hash": last["split_hash"]}
        last["results"] = "latest/results.csv"
        lead_to(run)
        status, reason, [needed] = self._outcome(project, recorded)
        assert status == "UNKNOWN" and "through a link" in reason and "results_hash" in needed
        last["results_hash"] = results_hash(run / "results.csv")
        assert self._outcome(project, recorded)[0] == "ESTIMATED"
        lead_to(later)
        status, reason, [needed] = self._outcome(project)
        assert status == "UNKNOWN" and "another results_hash" in reason and "results_hash" in needed

    @pytest.mark.parametrize("where", ["scaling_runs.yaml", "training_runs"])
    def test_a_folder_that_was_trained_in_again_is_found_out(self, tmp_path: Path, where: str) -> None:
        """Through the hash that either file records."""
        project, last, run = self._project(tmp_path)
        recorded = {"results": last["results"], "split_hash": last["split_hash"], "results_hash": results_hash(run / "results.csv")}
        if where == "scaling_runs.yaml":
            last["results_hash"] = recorded["results_hash"]
        records = [] if where == "scaling_runs.yaml" else [recorded]
        assert self._outcome(project, *records)[0] == "ESTIMATED"
        _trained_again(run)
        status, reason, _ = self._outcome(project, *records)
        assert status == "UNKNOWN" and f"{where}" in reason and "another results_hash" in reason
        last["results_hash"] = results_hash(run / "results.csv")
        assert self._outcome(project, *records)[0] == "ESTIMATED"

    def test_it_is_in_the_scaling_runs_of_a_setting(self, tmp_path: Path) -> None:
        project, last, run = self._project(tmp_path)
        project.record([{"results": last["results"], "split_hash": last["split_hash"], "results_hash": results_hash(run / "results.csv")}])
        project.write_config(epsilon=0.01)
        (tmp_path / "scaling_runs.yaml").rename(tmp_path / "a.yaml")
        env._write(tmp_path, [env._accuracy("a", 0.5)], [env._setting("a", "a", scaling_runs="a.yaml")], constraints=[])
        before = env._report(tmp_path)["environment_best"]["settings"][0]["saturation"]
        _trained_again(run)
        after = env._report(tmp_path)["environment_best"]["settings"][0]["saturation"]
        assert (before["status"], after["status"]) == ("ESTIMATED", "UNKNOWN") and "another results_hash" in after["reason"]

    def test_a_record_of_the_run_that_is_there_now_settles_it(self, tmp_path: Path) -> None:
        project, last, run = self._project(tmp_path)
        recorded = {"results": last["results"], "split_hash": last["split_hash"], "evaluator": last["evaluator"]}
        earlier = {**recorded, "results_hash": results_hash(run / "results.csv")}
        _trained_again(run)
        assert self._outcome(project, earlier)[0] == "UNKNOWN"
        assert self._outcome(project, earlier, {**recorded, "results_hash": results_hash(run / "results.csv")})[0] == "ESTIMATED"

    def test_a_link_that_was_moved_tells_nothing_of_the_run_it_leads_to_now(self, tmp_path: Path) -> None:
        project, last, run = self._project(tmp_path)
        (tmp_path / "latest").symlink_to(run, target_is_directory=True)
        earlier = results_hash(tmp_path / project.entries[0]["results"])
        recorded = {"results": "latest/results.csv", "split_hash": last["split_hash"], "results_hash": earlier}
        assert earlier != results_hash(run / "results.csv")
        assert self._outcome(project, recorded)[0] == "ESTIMATED"


class TestWhatTheFilesOfScalingRunsShow:
    """The same hash means the same files, so that images may have been left out counts for every comparison on them."""

    @pytest.mark.parametrize("where", ["scaling_runs.yaml", "a setting"])
    @pytest.mark.parametrize(("names", "changed", "expected"), [
        (["a"], False, "PARTIAL"), (["a", "b"], False, "SAME_CONDITIONS"), (["a"], True, "SAME_CONDITIONS")])
    @pytest.mark.parametrize("earlier", [False, True])
    def test_it_counts_for_baselines_and_evaluations(self, tmp_path: Path, where: str, names: list[str], changed: bool,
                                                     expected: str, earlier: bool) -> None:
        """Also when the scaling runs were evaluated on earlier files, of which a record tells the same."""
        project = _project(tmp_path)
        root, pool = project.root, project.root / "datasets/pool"
        project.label("0 .5 .5 .2 .2\n", "0 .5 .5 .2 .2\n1 .4 .4 .2 .2\n")
        recorded = split_hash(root, pool / "data.yaml", "val").split_hash
        (pool / "data.yaml").unlink()
        for entry in project.entries:
            entry["split_hash"] = env.OTHER_HASH if earlier else recorded
        config = yaml.safe_load((root / "inspector.yaml").read_text())
        analyzed = config["training_runs"][0]["results"]
        args = yaml.safe_load((root / analyzed).with_name("args.yaml").read_text())
        data = yaml.safe_load((root / args["data"]).read_text())
        (root / "scaling/own.yaml").write_text(yaml.safe_dump({**data, "names": ["a", "b"]}))
        (root / analyzed).with_name("args.yaml").write_text(yaml.safe_dump({**args, "data": "scaling/own.yaml"}))
        for path in (root / "scaling").glob("data_*.yaml"):
            path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), "names": names}))
        if changed:
            (pool / "labels/val/v_0001.txt").write_text(BOX)
        project.write_config(epsilon=0.05)
        setting = {}
        if where == "a setting":
            (root / "scaling_runs.yaml").rename(root / "a.yaml")
            setting = {"deployment": {"device": env.DEVICE, "accuracy_metric": "box_map50_95", "constraints": [],
                                      "settings": [env._setting("a", "a", scaling_runs="a.yaml")]}}
        named = {"evaluator": project.entries[0]["evaluator"], "imgsz": args["imgsz"], "split_hash": recorded, "unnamed_classes": "none"}
        gone = {"results": None, "split_hash": env.OTHER_HASH, "unnamed_classes": "sha256:" + "c" * 64}
        _record(root, [_entry(analyzed, recorded, evaluator=EVALUATOR), gone], baselines=[{**_baseline(recorded), "evaluation": named}])
        theirs = evals._baseline(dataset={"id": "parts", "split_hash": recorded, "unnamed_classes": "none"})
        ours = evals._record(dataset={"id": "parts", "split_hash": recorded})
        evals._write(root, [ours, env._accuracy("a", 0.4)], [theirs], **setting)
        report = _report(project)
        [compared] = report["evaluations"]["records"][0]["metrics"][0]["comparisons"]
        assert _accuracy(root)["comparability"] == compared["comparability"] == expected

    @pytest.mark.parametrize(("merged", "expected"), [(True, "SAME_CONDITIONS"), (False, "PARTIAL")])
    def test_runs_that_merged_their_classes_left_no_image_out(self, tmp_path: Path, merged: bool, expected: str) -> None:
        project = _Pool(tmp_path, "1 .4 .4 .2 .2\n", ("object",))
        recorded = project.split("part", "cup")["split_hash"]
        project.add_repeats(recorded, args={"single_cls": merged})
        project.write_config(epsilon=0.01)
        build_project(tmp_path, ProjectSpec())
        _record(tmp_path, [_entry(RUN, recorded)], run=RUN, baselines=[_baseline(recorded, unnamed_classes="none")])
        assert _accuracy(tmp_path)["comparability"] == expected

    def test_each_dataset_yaml_is_read_once(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        project = _Pool(tmp_path, BOX)
        project.add_repeats(env.HASH)
        project.write_config(epsilon=0.01)
        read = []
        original = analyze_dataset._load_splits
        monkeypatch.setattr(analyze_dataset, "_load_splits", lambda *args: read.append(args[1]) or original(*args))
        label_evidence(tmp_path, listed_runs(tmp_path, ["scaling_runs.yaml"]))
        assert len(read) == len(set(read)) == len({entry["results"].split("_")[0] for entry in project.entries})
