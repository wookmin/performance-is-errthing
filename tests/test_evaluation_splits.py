"""Which images an evaluation left out, as recorded beside its split hash (PRD 6.3).

Training leaves an image out of validation when its label file holds a class id that the dataset YAML does not name. The
split hash covers the files and not the class names, so unnamed_classes is recorded with it."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
import yaml
from analyze_dataset import split_hash
from common import schema_errors
from conftest import FakeRunner
from evaluations import EVALUATIONS_FILE
from generate_report import render_markdown
from run_inspection import inspect_project

NOW = datetime(2026, 12, 1, 7, 0, tzinfo=timezone.utc)
RESULTS = "runs/detect/train/results.csv"
EVALUATOR = {"package": "ultralytics", "version": "8.3.40"}
ALL, ONE = ["person", "cup"], ["person"]  # the validation labels hold both classes
STRAY = "0 0.5 0.5 0.2 0.2\n7 0.5 0.5 0.2 0.2\n"


def _name(root: Path, names: list[str], **changes: object) -> dict[str, str]:
    """Name these classes in the dataset YAML and return what is then recorded for its val split."""
    data = yaml.safe_load((root / "data.yaml").read_text())
    (root / "data.yaml").write_text(yaml.safe_dump({**data, "names": names}))
    found = split_hash(root, root / "data.yaml", "val")
    (root / "data.yaml").write_text(yaml.safe_dump({**data, "names": names, **changes}))
    return {"split_hash": found.split_hash, "unnamed_classes": found.unnamed_classes}


def _earlier(record: dict[str, str]) -> dict[str, str]:
    """The same record from before 0.14.0."""
    return {"split_hash": record["split_hash"]}


def _with_args(root: Path, **args: object) -> None:
    path = root / "runs/detect/train/args.yaml"
    path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), **args}))


def _label(root: Path) -> Path:
    return next(path for path in sorted(root.rglob("labels/val/*.txt")) if "1 " in path.read_text())


def _inspect(root: Path) -> dict:
    report = inspect_project(root, runner=FakeRunner({}), reader=lambda _: None, now=lambda: NOW,
                             sleep=lambda _: None, system="Linux")
    assert schema_errors("report.schema.json", report) == []
    return report


def _compared(root: Path, run: dict, baseline: dict, **evaluation: object) -> tuple[dict, dict[str, dict]]:
    """The run's accuracy against a baseline, each with its recorded split, and the report's observations."""
    (root / "inspector.yaml").write_text(yaml.safe_dump({
        "version": 1, "training_runs": [{"results": RESULTS, **run}],
        "baselines": [{"metric_id": "box_map50_95", "value": 0.852, "source": "paper",
                       "evaluation": {"evaluator": EVALUATOR, "imgsz": 640, **baseline, **evaluation}}]}))
    report = _inspect(root)
    metric = next(m for m in report["metrics"] if m["metric_id"] == "box_map50_95")
    return metric, {o["id"]: o for o in report["observations"]}


class TestRunAgainstABaseline:
    def test_a_side_that_left_images_out_is_not_compared_with_one_that_did_not(self, make_project) -> None:
        root = make_project()
        whole, part = _name(root, ALL), _name(root, ONE)
        for run, baseline in ((part, whole), (whole, part)):
            metric, _ = _compared(root, run, baseline)
            assert (metric["comparability"], metric["gap_pp"]) == ("NOT_COMPARABLE", None)
            assert metric["reason"] == "unnamed_classes differs, so other images may have been left out"

    def test_sides_that_left_the_same_images_out_are_compared(self, make_project) -> None:
        root = make_project()
        _label(root).write_text(STRAY)
        recorded = _name(root, ALL)
        assert recorded["unnamed_classes"] != "none"
        assert _compared(root, recorded, recorded)[0]["gap_pp"] == -3.2

    def test_what_was_recorded_holds_when_the_labels_change_later(self, make_project) -> None:
        root = make_project()
        whole, part = _name(root, ALL), _name(root, ONE)
        label = _label(root)
        label.write_text("0 0.5 0.5 0.2 0.2\n")
        assert _compared(root, part, whole)[0]["comparability"] == "NOT_COMPARABLE"
        label.write_text(STRAY)
        metric, observations = _compared(root, whole, whole)
        assert metric["gap_pp"] == -3.2
        assert "added, removed, or edited" in observations["validation_split_changed"]["possible_causes"][0]

    @pytest.mark.parametrize("then, now", [(ALL, ONE), (ONE, ALL)])
    def test_what_was_recorded_holds_when_the_class_names_change_later(self, make_project, then: list[str],
                                                                       now: list[str]) -> None:
        root = make_project()
        recorded = _name(root, then)
        _name(root, now)
        metric, observations = _compared(root, recorded, recorded)
        assert (metric["comparability"], metric["gap_pp"]) == ("SAME_CONDITIONS", -3.2)
        [cause] = observations["validation_split_changed"]["possible_causes"]
        assert "class names in the dataset YAML" in cause and "edited" not in cause
        assert "split_hash, unnamed_classes and results_hash" in observations["validation_split_changed"]["verification"]

    def test_merged_classes_leave_the_same_images_out_whatever_is_named(self, make_project) -> None:
        root = make_project()
        _with_args(root, single_cls=True)
        whole, part = _name(root, ALL), _name(root, ONE)
        for run, baseline in ((part, whole), (whole, part), (_earlier(part), _earlier(whole))):
            metric, observations = _compared(root, run, baseline, single_cls=True)
            assert (metric["comparability"], metric["gap_pp"]) == ("SAME_CONDITIONS", -3.2)
            assert "validation_split_changed" not in observations


class TestClassFilters:
    """Whether a filter keeps every label is read from the files that were evaluated, not from the names in the YAML now."""

    @pytest.mark.parametrize("now", [ALL, ONE, [*ALL, "box"]])
    def test_a_filter_is_not_dropped_when_the_yaml_names_other_classes_later(self, make_project, now: list[str]) -> None:
        root = make_project()
        _with_args(root, classes=[0])
        recorded = _name(root, ALL)
        _name(root, now)
        metric, _ = _compared(root, recorded, recorded)
        assert (metric["comparability"], metric["gap_pp"]) == ("NOT_COMPARABLE", None)
        assert "evaluated classes differ (0 vs all" in metric["reason"]

    def test_a_filter_that_keeps_every_label_is_none_whatever_is_named_later(self, make_project) -> None:
        root = make_project()
        _with_args(root, classes=[0, 1])
        recorded = _name(root, ALL)
        for now in (ALL, ONE, [*ALL, "box"]):
            _name(root, now)
            assert _compared(root, recorded, recorded)[0]["comparability"] == "SAME_CONDITIONS"

    @pytest.mark.parametrize(("version", "level"), [("8.3.66", "SAME_CONDITIONS"), ("8.3.65", "NOT_COMPARABLE")])
    def test_labels_that_were_left_out_do_not_count(self, make_project, version: str, level: str) -> None:
        """One class is named, and before 8.3.66 the images with class 1 were kept beside it."""
        root = make_project()
        (root / "uv.lock").write_text((root / "uv.lock").read_text().replace("8.3.40", version))
        _with_args(root, classes=[0])
        recorded = _name(root, ONE)
        evaluator = {"package": "ultralytics", "version": version}
        assert _compared(root, recorded, recorded, evaluator=evaluator)[0]["comparability"] == level

    @pytest.mark.parametrize("recorded_with", [ALL, ONE])
    def test_it_is_open_when_the_evaluated_labels_are_not_known(self, make_project, recorded_with: list[str]) -> None:
        root = make_project()
        _with_args(root, classes=[0])
        recorded = _name(root, recorded_with)
        _name(root, ALL)
        if recorded_with == ALL:
            _label(root).write_text("0 0.5 0.5 0.2 0.2\n")
        metric, _ = _compared(root, recorded, recorded)
        assert (metric["comparability"], metric["gap_pp"]) == ("PARTIAL", None)
        assert "whether the evaluated classes differ is not known (0 vs all)" in metric["reason"]

    def test_a_split_without_labels_does_not_make_every_filter_none(self, make_project) -> None:
        root = make_project()
        for label in root.rglob("labels/val/*.txt"):
            label.write_text("")
        _with_args(root, classes=[0])
        recorded = _name(root, ALL)
        assert _compared(root, recorded, recorded)[0]["comparability"] != "SAME_CONDITIONS"

    def test_merged_classes_are_filtered_by_their_own_ids(self, make_project) -> None:
        root = make_project()
        recorded = _name(root, ONE)
        for classes, level in (([0], "NOT_COMPARABLE"), ([0, 1], "SAME_CONDITIONS")):
            _with_args(root, classes=classes, single_cls=True)
            assert _compared(root, recorded, recorded, single_cls=True)[0]["comparability"] == level


class TestRecordsFromBeforeUnnamedClasses:
    @pytest.mark.parametrize("changes", [{}, {"test": "images/test"}, {"train": "images/moved"}])
    def test_they_are_partial_when_label_files_hold_unnamed_classes(self, make_project, changes: dict) -> None:
        root = make_project()
        earlier = _earlier(_name(root, ONE, **changes))
        metric, observations = _compared(root, earlier, earlier)
        assert (metric["comparability"], metric["gap_pp"]) == ("PARTIAL", None)
        assert "the run's record has no unnamed_classes" in metric["reason"]
        assert "the baseline's record has no unnamed_classes" in metric["reason"]
        advice = observations["baseline_partial_box_map50_95"]
        assert advice["possible_causes"] == ["the records of the run and the baseline are from before 0.14.0"]
        assert "data_profile.val_unnamed_classes" in advice["verification"]
        assert ("first correct the paths" in advice["verification"]) is bool(changes)

    def test_the_advice_names_the_side_whose_record_is_short(self, make_project) -> None:
        root = make_project()
        whole, part = _name(root, ALL), _name(root, ONE)
        _, observations = _compared(root, part, _earlier(whole))
        baseline = observations["baseline_partial_box_map50_95"]["verification"]
        assert "measure the baseline again" in baseline and "train again" not in baseline
        _, observations = _compared(root, _earlier(part), whole)
        run = observations["baseline_partial_box_map50_95"]["verification"]
        assert "train again" in run and "measure the baseline" not in run

    def test_the_other_side_can_show_that_label_files_hold_unnamed_classes(self, make_project) -> None:
        root = make_project()
        part, whole = _name(root, ONE), _name(root, ALL)
        assert _compared(root, _earlier(whole), part)[0]["comparability"] == "PARTIAL"
        assert _compared(root, part, _earlier(whole))[0]["comparability"] == "PARTIAL"

    def test_they_are_compared_when_every_class_is_named(self, make_project) -> None:
        root = make_project()
        whole = _name(root, ALL)
        for run, baseline in ((_earlier(whole), _earlier(whole)), (whole, _earlier(whole)), (_earlier(whole), whole)):
            assert _compared(root, run, baseline)[0]["comparability"] == "SAME_CONDITIONS"

    def test_a_dataset_that_the_run_does_not_name_tells_it_of_the_same_files_only(self, make_project) -> None:
        root = make_project()
        _with_args(root, data="/elsewhere/data.yaml")
        earlier = _earlier(_name(root, ONE))
        assert _compared(root, earlier, earlier)[0]["comparability"] == "PARTIAL"
        other = {"split_hash": "sha256:" + "d" * 64}
        assert _compared(root, other, other)[0]["comparability"] == "SAME_CONDITIONS"

    def test_label_files_edited_since_say_nothing_about_them(self, make_project) -> None:
        root = make_project()
        earlier = _earlier(_name(root, ALL))
        _label(root).write_text(STRAY)
        metric, observations = _compared(root, earlier, earlier)
        assert metric["comparability"] == "SAME_CONDITIONS" and "validation_split_changed" in observations

    def test_other_differences_are_advised_on_too(self, make_project) -> None:
        root = make_project()
        earlier = _earlier(_name(root, ONE))
        _, observations = _compared(root, earlier, earlier, imgsz=320)
        advice = observations["baseline_not_comparable_box_map50_95"]
        assert len(advice["possible_causes"]) == 2
        assert "measure the baseline with the same" in advice["verification"]


class TestEvaluationRecords:
    @staticmethod
    def _record(evaluation_id: str, value: float, split: dict, **conditions: object) -> dict[str, Any]:
        return {"evaluation_id": evaluation_id, "model": {"id": evaluation_id}, "task": "detection", "split": "val",
                "dataset": {"id": "robot", **split}, "evaluator": EVALUATOR,
                "conditions": {"input_size": 640, "device": "board", **conditions},
                "metrics": [{"metric_id": "box_map50_95", "raw_value": value}], "source": {"kind": "USER_DECLARED"}}

    def _comparison(self, root: Path, ours: dict, theirs: dict, **conditions: object) -> dict:
        record = self._record("mine", 0.55, ours, **conditions)
        baseline = {"baseline_id": "b", "metric_id": "box_map50_95", "raw_value": 0.6, "source": {
            "kind": "USER_DECLARED", "reference": "r"}, "dataset": {"id": "robot", **theirs},
            **{k: record[k] for k in ("evaluator", "conditions")}}
        (root / EVALUATIONS_FILE).write_text(json.dumps({"version": 1, "evaluations": [record], "baselines": [baseline]}))
        return _inspect(root)["evaluations"]["records"][0]["metrics"][0]["comparisons"][0]

    def test_records_from_before_are_partial_when_label_files_hold_unnamed_classes(self, make_project) -> None:
        root = make_project()
        earlier = _earlier(_name(root, ONE))
        found = self._comparison(root, earlier, earlier)
        assert (found["comparability"], found["gap"]) == ("PARTIAL", None)
        assert [reason.split("'s record")[0] for reason in found["reasons"]] == ["the current evaluation", "the baseline"]

    def test_the_other_record_can_show_that_label_files_hold_unnamed_classes(self, make_project) -> None:
        root = make_project()
        part, earlier = _name(root, ONE), _earlier(_name(root, ALL))
        for ours, theirs, short in ((earlier, part, "the current evaluation"), (part, earlier, "the baseline")):
            found = self._comparison(root, ours, theirs)
            assert found["comparability"] == "PARTIAL"
            assert [reason.split("'s record")[0] for reason in found["reasons"]] == [short]

    def test_recorded_classes_decide(self, make_project) -> None:
        root = make_project()
        whole, part = _name(root, ALL), _name(root, ONE)
        same = self._comparison(root, whole, whole)
        assert (same["comparability"], same["gap"]) == ("SAME_CONDITIONS", -5.0)
        other = self._comparison(root, part, whole)
        assert other["comparability"] == "NOT_COMPARABLE" and other["reasons"][0].startswith("unnamed_classes differs")
        assert self._comparison(root, part, whole, single_cls=True)["comparability"] == "SAME_CONDITIONS"

    @pytest.mark.parametrize(("ours", "theirs", "level"), [
        ("night", "day", "NOT_COMPARABLE"), ("night", None, "NOT_COMPARABLE"), (None, "day", "NOT_COMPARABLE"),
        ("night", "night", "SAME_CONDITIONS"), (None, None, "SAME_CONDITIONS")])
    def test_other_subsets_of_one_split_are_not_compared(self, make_project, ours: str | None, theirs: str | None,
                                                         level: str) -> None:
        root = make_project()
        whole = _name(root, ALL)
        found = self._comparison(root, {**whole, "subset": ours}, {**whole, **({"subset": theirs} if theirs else {})})
        assert found["comparability"] == level
        assert level == "SAME_CONDITIONS" or found["reasons"][0].startswith("subset differs (")

    @pytest.mark.parametrize(("splits", "conditions", "ranked"), [
        (("whole", "whole"), {}, True), (("part", "part"), {}, True), (("part", "whole"), {}, False),
        (("earlier", "earlier"), {}, False), (("part", "earlier"), {}, False), (("earlier",), {}, True),
        (("part", "earlier"), {"single_cls": True}, True), (("day", "night"), {}, False), (("day", "whole"), {}, False),
        (("day", "day"), {}, True)])
    def test_setups_are_ranked_only_when_they_left_the_same_images_out(self, make_project, splits: tuple,
                                                                       conditions: dict, ranked: bool) -> None:
        root = make_project()
        recorded = {"whole": _name(root, ALL), "part": _name(root, ONE)}
        recorded["earlier"] = _earlier(recorded["whole"])
        recorded |= {name: {**recorded["whole"], "subset": name} for name in ("day", "night")}
        records = [self._record(f"s{i}", 0.5 + i / 10, recorded[kind], **conditions) for i, kind in enumerate(splits)]
        settings = [{"setting_id": r["evaluation_id"], "accuracy": r["evaluation_id"],
                     "measurements": [r["evaluation_id"]]} for r in records]
        deployment = {"device": "board", "accuracy_metric": "box_map50_95", "settings": settings,
                      "constraints": [{"metric_id": "box_map50_95", "limit": 0.1}]}
        (root / EVALUATIONS_FILE).write_text(json.dumps({"version": 1, "evaluations": records, "deployment": deployment}))
        ranking = _inspect(root)["environment_best"]["rankings"]["measured_accuracy"]
        assert ("ranked" in ranking) is ranked
        assert ranked or ("subset" if "day" in splits else "unnamed_classes") in ranking["reason"]

    def test_setups_that_share_one_accuracy_record_are_ranked(self, make_project) -> None:
        root = make_project()
        record = self._record("shared", 0.5, _earlier(_name(root, ONE)))
        deployment = {"device": "board", "accuracy_metric": "box_map50_95", "settings": [
            {"setting_id": name, "accuracy": "shared", "measurements": ["shared"]} for name in ("a", "b")],
            "constraints": [{"metric_id": "box_map50_95", "limit": 0.1}]}
        (root / EVALUATIONS_FILE).write_text(json.dumps({"version": 1, "evaluations": [record], "deployment": deployment}))
        assert _inspect(root)["environment_best"]["rankings"]["measured_accuracy"]["best"] == ["a", "b"]

    @pytest.mark.parametrize(("accuracy", "quality", "status"), [
        ("whole", "whole", "pass"), ("whole", "part", "unmeasured"), ("part", "earlier", "unmeasured"),
        ("earlier", "earlier", "unmeasured")])
    def test_a_constraint_is_held_against_a_value_on_the_same_images(self, make_project, accuracy: str, quality: str,
                                                                     status: str) -> None:
        root = make_project()
        recorded = {"whole": _name(root, ALL), "part": _name(root, ONE)}
        recorded["earlier"] = _earlier(recorded["whole"])
        map50 = {**self._record("q", 0.7, recorded[quality]), "model": {"id": "m"}}
        map50["metrics"] = [{"metric_id": "box_map50", "raw_value": 0.7}]
        deployment = {"device": "board", "accuracy_metric": "box_map50_95", "settings": [
            {"setting_id": "m", "accuracy": "m", "measurements": ["q"]}],
            "constraints": [{"metric_id": "box_map50", "limit": 0.6}]}
        (root / EVALUATIONS_FILE).write_text(json.dumps({
            "version": 1, "evaluations": [self._record("m", 0.5, recorded[accuracy]), map50], "deployment": deployment}))
        [constraint] = _inspect(root)["environment_best"]["settings"][0]["constraints"]
        assert constraint["status"] == status
        assert status == "pass" or "unnamed_classes" in constraint["reason"]


class TestEvidenceOfOtherRecords:
    """Whatever record of a split hash shows that images were left out, every comparison on that hash takes it into account."""

    def _report(self, root: Path, shown_by: str, split_hash: str | None = None) -> dict:
        whole = _name(root, ALL)
        left_out = {"split_hash": split_hash or whole["split_hash"], "unnamed_classes": "sha256:" + "c" * 64}
        record = TestEvaluationRecords._record
        records = [record("mine", 0.47, _earlier(whole)), record("other", 0.37, whole)]
        baselines = [{"baseline_id": "b", "metric_id": "box_map50_95", "raw_value": 0.44, "source": {
            "kind": "USER_DECLARED", "reference": "r"}, **{k: records[1][k] for k in ("evaluator", "dataset", "conditions")}}]
        config: dict[str, Any] = {"version": 1, "training_runs": [{"results": RESULTS, **_earlier(whole)}], "baselines": [{
            "metric_id": "box_map50_95", "value": 0.852, "source": "paper",
            "evaluation": {"evaluator": EVALUATOR, "imgsz": 640, **whole}}]}
        if shown_by == "record":
            records.append(record("third", 0.2, left_out))
        if shown_by == "baseline":
            baselines.append({**baselines[0], "baseline_id": "c", "metric_id": "box_map50", "dataset": {"id": "robot", **left_out}})
        if shown_by == "training_runs":
            config["training_runs"].append({"results": "runs/detect/old/results.csv", **left_out})
        if shown_by == "inspector baseline":
            config["baselines"].append({**config["baselines"][0], "metric_id": "box_map50", "evaluation": {
                **config["baselines"][0]["evaluation"], **left_out}})
        deployment = {"device": "board", "accuracy_metric": "box_map50_95", "constraints": [], "settings": [
            {"setting_id": r["evaluation_id"], "accuracy": r["evaluation_id"], "measurements": []} for r in records[:2]]}
        (root / "inspector.yaml").write_text(yaml.safe_dump(config))
        (root / EVALUATIONS_FILE).write_text(json.dumps({
            "version": 1, "evaluations": records, "baselines": baselines, "deployment": deployment}))
        return _inspect(root)

    def _verdicts(self, report: dict) -> tuple[str, str, bool]:
        metric = next(m for m in report["metrics"] if m["metric_id"] == "box_map50_95")
        compared = report["evaluations"]["records"][0]["metrics"][0]["comparisons"][0]
        ranking = report["environment_best"]["rankings"]["measured_accuracy"]
        return metric["comparability"], compared["comparability"], "ranked" in ranking

    @pytest.mark.parametrize("shown_by", ["record", "baseline", "training_runs", "inspector baseline"])
    def test_it_holds_every_comparison_of_a_record_that_does_not_say(self, make_project, shown_by: str) -> None:
        report = self._report(make_project(), shown_by)
        assert self._verdicts(report) == ("PARTIAL", "PARTIAL", False)
        assert "unnamed_classes" in report["environment_best"]["rankings"]["measured_accuracy"]["reason"]

    @pytest.mark.parametrize(("shown_by", "split_hash"), [("nothing", None), ("record", "sha256:" + "d" * 64)])
    def test_without_it_or_on_another_split_they_are_made(self, make_project, shown_by: str, split_hash: str | None) -> None:
        assert self._verdicts(self._report(make_project(), shown_by, split_hash)) == ("SAME_CONDITIONS", "SAME_CONDITIONS", True)


class TestByteOrderMark:
    """Releases 8.4.183 to 8.4.197 read a label file that starts with a byte order mark. All others leave its image out."""

    @pytest.mark.parametrize("marked", [False, True])
    @pytest.mark.parametrize(("version", "level", "marked_level"), [
        ("8.4.197", "NOT_COMPARABLE", "NOT_COMPARABLE"), ("8.4.226", "NOT_COMPARABLE", "SAME_CONDITIONS")])
    def test_its_first_class_counts_where_the_file_is_read(self, make_project, version: str, level: str, marked_level: str,
                                                          marked: bool) -> None:
        text = ("\ufeff" if marked else "") + "1 .5 .5 .2 .2\n0 .3 .3 .2 .2\n"
        root = make_project(val_images={"a.jpg": text, "b.jpg": "0 .5 .5 .2 .2\n"})
        lock = root / "uv.lock"
        lock.write_text(lock.read_text().replace("8.3.40", version))
        recorded = _name(root, ALL)
        _with_args(root, classes=[0])
        metric, _ = _compared(root, recorded, recorded, evaluator={"package": "ultralytics", "version": version})
        assert metric["comparability"] == (marked_level if marked else level)

    def test_an_unnamed_first_class_is_recorded(self, make_project) -> None:
        root = make_project(val_images={"a.jpg": "\ufeff1 .5 .5 .2 .2\n0 .3 .3 .2 .2\n"})
        assert _name(root, ALL)["unnamed_classes"] == "none" != _name(root, ONE)["unnamed_classes"]


class TestReport:
    def test_it_gives_what_to_record(self, make_project) -> None:
        root = make_project()
        report = _inspect(root)
        assert report["data_profile"]["val_unnamed_classes"] == "none"
        assert "Validation label files with unnamed classes (unnamed_classes): `none`" in render_markdown(report)
        part = _name(root, ONE)
        profile = _inspect(root)["data_profile"]
        assert {"split_hash": profile["val_split_hash"], "unnamed_classes": profile["val_unnamed_classes"]} == part

    def test_a_split_without_a_hash_has_none_to_record(self, make_project) -> None:
        root = make_project()
        data = yaml.safe_load((root / "data.yaml").read_text())
        (root / "data.yaml").write_text(yaml.safe_dump({k: v for k, v in data.items() if k != "val"}))
        report = _inspect(root)
        assert report["data_profile"]["val_split_hash"] is None and "val_unnamed_classes" not in report["data_profile"]
        assert "unnamed_classes" not in render_markdown(report)

    def test_unnamed_classes_are_counted_and_need_a_new_run(self, make_project) -> None:
        root = make_project()
        _name(root, ONE)
        observation = next(o for o in _inspect(root)["observations"] if o["id"] == "malformed_labels")
        assert "2 of them with class ids that the dataset YAML does not name" in observation["fact"]
        assert "name the missing classes" in observation["verification"] and "train again" in observation["verification"]
