"""What the files of the analyzed run's own validation split, as they are now, tell of it: in a project that names a COCO dataset as
in any other, and of a run that merged its classes only what holds for it (PRD 6.3, 8.4.3, 10.13)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import test_environment_best as env
import test_evaluations as evals
import yaml
from analyze_dataset import split_hash
from conftest import ProjectSpec, build_project
from run_records import results_hash
from test_recorded_runs import RUN, _accuracy, _baseline, _coco, _entry, _notices, _record


def _own(root: Path) -> dict[str, str]:
    found = split_hash(root, root / "data.yaml", "val")
    return {"split_hash": found.split_hash, "unnamed_classes": found.unnamed_classes}


def _named(own: dict[str, str]) -> dict[str, str]:
    return {"recorded": own["split_hash"], "unnamed_classes": own["unnamed_classes"]}


def _with_args(root: Path, **args: Any) -> None:
    path = (root / RUN).with_name("args.yaml")
    path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), **args}))


def _edit_label(root: Path) -> None:
    min(root.rglob("labels/val/*.txt")).write_text("0 .1 .1 .1 .1\n")


def _edit_annotations(root: Path) -> None:
    path = root / "coco/val.json"
    content = json.loads(path.read_text())
    path.write_text(json.dumps({**content, "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 1, 2, 2]}]}))


def _break_annotations(root: Path) -> None:
    (root / "coco/val.json").write_text("{")


def _remove_image(root: Path) -> None:
    (root / "coco/x.jpg").unlink()


class TestASplitThatChangedSinceTheRun:
    @pytest.mark.parametrize("coco", [False, True])
    def test_is_pointed_out(self, tmp_path: Path, coco: bool) -> None:
        root = build_project(tmp_path, ProjectSpec())
        _record(root, [_entry(RUN, _own(root)["split_hash"])], **(_coco(root) if coco else {}))
        assert not _notices(root, "validation_split_changed")
        _edit_label(root)
        [notice] = _notices(root, "validation_split_changed")
        assert notice["evidence"] == ["box_map50_95", "box_map50"]
        assert "edited after training" in notice["possible_causes"][0] and ("COCO files" in str(notice)) is coco

    @pytest.mark.parametrize("coco", [False, True])
    def test_is_pointed_out_when_only_the_named_classes_changed(self, tmp_path: Path, coco: bool) -> None:
        root = build_project(tmp_path, ProjectSpec())
        own = _own(root)
        _record(root, [_entry(RUN, own["split_hash"], unnamed_classes=own["unnamed_classes"])], **(_coco(root) if coco else {}))
        data = yaml.safe_load((root / "data.yaml").read_text())
        (root / "data.yaml").write_text(yaml.safe_dump({**data, "names": ["person"]}))
        assert "leaves other images out" in _notices(root, "validation_split_changed")[0]["fact"]

    @pytest.mark.parametrize("change", [_edit_annotations, _break_annotations, _remove_image])
    def test_a_hash_of_coco_files_that_changed_since_does_not_pass_unnoticed(
            self, tmp_path: Path, change: Callable[[Path], None]) -> None:
        """It is no longer that of the files there now, and it never was that of the run's own split."""
        root = build_project(tmp_path, ProjectSpec())
        coco = _coco(root)
        _record(root, [], **coco)
        profiled = env._report(root)["data_profile"]["val_split_hash"]
        _record(root, [_entry(RUN, profiled)], **coco, baselines=[_baseline(profiled)])
        assert _notices(root, "recorded_split_is_coco") and not _notices(root, "validation_split_changed")
        change(root)
        [notice] = _notices(root, "validation_split_changed")
        assert any("COCO files" in cause for cause in notice["possible_causes"])


class TestAClassFilter:
    @pytest.mark.parametrize("coco", [False, True])
    @pytest.mark.parametrize(("changed", "expected"), [(False, "SAME_CONDITIONS"), (True, "PARTIAL")])
    def test_that_keeps_every_label_is_none(self, tmp_path: Path, coco: bool, changed: bool, expected: str) -> None:
        """While the files are those recorded, they show which classes were evaluated."""
        root = build_project(tmp_path, ProjectSpec())
        own = _own(root)
        _with_args(root, classes=[0, 1])
        _record(root, [_entry(RUN, own["split_hash"], unnamed_classes="none")], **(_coco(root) if coco else {}),
                baselines=[_baseline(own["split_hash"], unnamed_classes="none")])
        if changed:
            _edit_label(root)
        assert _accuracy(root)["comparability"] == expected


class TestAnAnalyzedRunThatMergedItsClasses:
    """It left no image out for its class, and a YAML with one name was written for the merging."""

    @pytest.mark.parametrize("coco", [False, True])
    @pytest.mark.parametrize("recorded", [False, True])
    @pytest.mark.parametrize(("merged", "expected"), [(True, "SAME_CONDITIONS"), (False, "PARTIAL")])
    def test_shows_nothing_of_another_evaluation(
            self, tmp_path: Path, coco: bool, recorded: bool, merged: bool, expected: str) -> None:
        root = build_project(tmp_path, ProjectSpec(names=("object",)))
        own = _own(root)
        assert own["unnamed_classes"] != "none"
        _with_args(root, single_cls=merged)
        entry = _entry(RUN, own["split_hash"], unnamed_classes=own["unnamed_classes"])
        _record(root, [entry] if recorded else [], **(_coco(root) if coco else {}))
        dataset = {"id": "parts", "split_hash": own["split_hash"]}
        evals._write(root, [evals._record(dataset=dataset)], [evals._baseline(dataset={**dataset, "unnamed_classes": "none"})])
        [compared] = env._report(root)["evaluations"]["records"][0]["metrics"][0]["comparisons"]
        assert compared["comparability"] == expected

    @pytest.mark.parametrize("kind", ["another run in the folder", "a dataset that the run does not name"])
    def test_what_is_not_known_to_be_of_the_run_still_counts(self, tmp_path: Path, kind: str) -> None:
        root = build_project(tmp_path, ProjectSpec(names=("object",)))
        own = _own(root)
        _with_args(root, single_cls=True, **({"data": "elsewhere/gone.yaml"} if kind.startswith("a dataset") else {}))
        fields = {"results_hash": env.HASH} if kind.startswith("another") else {}
        entry = _entry(RUN, own["split_hash"], unnamed_classes=own["unnamed_classes"], **fields)
        _record(root, [entry] if fields else [])
        dataset = {"id": "parts", "split_hash": own["split_hash"]}
        evals._write(root, [evals._record(dataset=dataset)], [evals._baseline(dataset={**dataset, "unnamed_classes": "none"})])
        [compared] = env._report(root)["evaluations"]["records"][0]["metrics"][0]["comparisons"]
        assert compared["comparability"] == "PARTIAL"


class TestAnEvaluationThatMergedItsClasses:
    """Whatever file records it, and however often, it shows nothing of another evaluation on its split."""

    def _compared(self, root: Path, where: str, merged: Any) -> str:
        """A record compared with a baseline on the split, beside what this place holds of it."""
        build_project(root, ProjectSpec(names=("object",)))
        own = _own(root)
        _with_args(root, single_cls=merged if where.startswith("a run") else True)
        stated, dataset = {"single_cls": merged}, {"id": "parts", "split_hash": own["split_hash"]}
        entries = [_entry(RUN, **_named(own))]
        if where == "a run recorded twice":
            entries += [_entry(name, **_named(own)) for name in (RUN, f"./{RUN}", f"gone/../{RUN}", f"runs/../{RUN}")]
        declared = [_baseline(own["split_hash"], unnamed_classes=own["unnamed_classes"], **stated)]
        _record(root, entries, **({"baselines": declared} if where == "a baseline of the run" else {}))
        other = env._accuracy("other", 0.6)
        other["dataset"], other["conditions"] = {**dataset, "unnamed_classes": own["unnamed_classes"]}, {**other["conditions"], **stated}
        reference = {**{k: other[k] for k in ("dataset", "conditions", "evaluator")}, "baseline_id": "other",
                     "metric_id": "box_map50_95", "raw_value": 0.6, "source": evals._baseline()["source"]}
        evals._write(root, [evals._record(dataset=dataset), *([other] if where == "another evaluation" else [])], [
            evals._baseline(dataset={**dataset, "unnamed_classes": "none"}), *([reference] if where == "another baseline" else [])])
        [compared] = env._report(root)["evaluations"]["records"][0]["metrics"][0]["comparisons"]
        return compared["comparability"]

    @pytest.mark.parametrize("where", ["a run", "a run recorded twice", "a baseline of the run", "another evaluation",
                                       "another baseline"])
    @pytest.mark.parametrize(("merged", "expected"), [(True, "SAME_CONDITIONS"), (False, "PARTIAL")])
    def test_it_shows_nothing(self, tmp_path: Path, where: str, merged: bool, expected: str) -> None:
        assert self._compared(tmp_path, where, merged) == expected

    @pytest.mark.parametrize(("stated", "expected"), [("true", "SAME_CONDITIONS"), (1, "SAME_CONDITIONS"), ("false", "PARTIAL")])
    def test_it_may_be_written_as_in_any_condition(self, tmp_path: Path, stated: Any, expected: str) -> None:
        assert self._compared(tmp_path, "another evaluation", stated) == expected

    def test_an_earlier_run_of_its_folder_still_counts(self, tmp_path: Path) -> None:
        """An entry that is not the record of the merged run there now."""
        root = build_project(tmp_path, ProjectSpec(names=("object",)))
        own = _own(root)
        _with_args(root, single_cls=True)
        earlier = _entry(RUN, **_named(own), results_hash=env.HASH)
        now = _entry(RUN, **_named(own), results_hash=results_hash(root / RUN))
        dataset = {"id": "parts", "split_hash": own["split_hash"]}
        evals._write(root, [evals._record(dataset=dataset)], [evals._baseline(dataset={**dataset, "unnamed_classes": "none"})])
        unhashed, another = _entry(RUN, **_named(own)), _entry(RUN, env.OTHER_HASH, results_hash=env.HASH)
        for entries, expected in (([now, now], "SAME_CONDITIONS"), ([now, earlier], "PARTIAL"), ([earlier, now], "PARTIAL"),
                                  ([unhashed], "SAME_CONDITIONS"), ([unhashed, another], "PARTIAL"), ([now, another], "SAME_CONDITIONS")):
            _record(root, entries)
            [compared] = env._report(root)["evaluations"]["records"][0]["metrics"][0]["comparisons"]
            assert compared["comparability"] == expected
