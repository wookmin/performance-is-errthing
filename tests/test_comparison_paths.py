"""One condition is judged alike wherever two evaluations are compared (PRD 6.3, 8.5, 9.9.3, 10.5): what holds a gap to a
baseline back holds a saturation curve and a recommendation back too, each beside a valid comparison that must still be made."""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import analyze_scaling
import comparison
import evaluation_rules
import pytest
import test_environment_best as env
import test_evaluations as evals
import yaml
from analyze_dataset import split_hash
from common import ConfigError
from comparison import Purpose, compare_conditions, evaluation_of
from conftest import ProjectSpec, build_project
from generate_report import render_markdown
from scan_project import load_config
from test_analyze_scaling import SIZES, ScalingProject, power_law
from test_saturation import _report

BOX = "0 .5 .5 .2 .2\n"
KEYPOINT_ROW = "0 .5 .5 .2 .2 .4 .4 .6 .6\n"
MEANS = {2: 0.35, 4: 0.45, 8: 0.50, 16: 0.53}


def _sufficiency(report: dict[str, Any]) -> dict[str, Any]:
    return next(m for m in report["metrics"] if m["metric_id"] == "data_sufficiency")


class _Pool(ScalingProject):
    """Scaling runs validated on two images, the second with a label text of its own."""

    def __init__(self, root: Path, second: str, names: tuple[str, ...] = ("part", "cup")) -> None:
        super().__init__(root)
        self.pool = root / "datasets/pool"
        self.names = dict(enumerate(names))
        self.image = self.pool / "images/val/v_0002.jpg"
        self.image.write_bytes(b"second")
        self.label(BOX)
        self.second = self.pool / "labels/val/v_0002.txt"
        self.second.write_text(second, encoding="utf-8")

    def split(self, *names: str) -> dict[str, str]:
        """What a report would give to record of the val split when its YAML names these classes."""
        data = self.pool / "data.yaml"
        data.write_text(yaml.safe_dump({"val": "images/val", "names": list(names)}))
        found = split_hash(self.root, data, "val")
        return {"split_hash": found.split_hash, "unnamed_classes": found.unnamed_classes}

    def add_repeats(self, recorded: str, filtered: int | None = None, args: dict | None = None, **run: Any) -> None:
        for size, value in MEANS.items():
            for seed in (0, 1):
                self.add_run(size, seed, value=value + 0.001 * seed, split_hash=recorded,
                             args={**(args or {}), **({"classes": [0]} if size == filtered else {})}, **run)

    def record(self, records: list[dict[str, str]]) -> None:
        (self.root / "inspector.yaml").write_text(yaml.safe_dump({"version": 1, "training_runs": records}))

    def statuses(self) -> set[str]:
        """The verdict with the runs listed in both orders."""
        found = set()
        for _ in range(2):
            self.write_config(epsilon=0.01)
            found.add(_sufficiency(_report(self))["status"])
            self.entries.reverse()
        return found


class TestImagesLeftOutOfAScalingRun:
    """What training_runs in inspector.yaml records for a scaling run counts for its curve."""

    def _project(self, root: Path) -> tuple[_Pool, dict[str, str], dict[str, str]]:
        project = _Pool(root, "1 .4 .4 .2 .2\n")
        part, whole = project.split("part"), project.split("part", "cup")
        assert part["split_hash"] == whole["split_hash"] and part["unnamed_classes"] != whole["unnamed_classes"]
        project.add_repeats(whole["split_hash"])
        return project, whole, part

    @pytest.mark.parametrize("spelled", ["{}", "./{}", "runs/../{}"])
    @pytest.mark.parametrize(("others", "last", "status"), [
        ("whole", "whole", "ESTIMATED"), ("part", "part", "ESTIMATED"), ("whole", "part", "UNKNOWN"),
        (None, "whole", "ESTIMATED"), (None, "part", "UNKNOWN")])
    def test_runs_that_left_out_other_images_give_no_estimate(self, tmp_path: Path, others: str | None, last: str, status: str,
                                                              spelled: str) -> None:
        """A run without a record says nothing of what it left out, which counts once a record shows that there are such images."""
        project, whole, part = self._project(tmp_path)
        kinds = {"whole": whole, "part": part}
        *first, final = project.entries
        project.record([*({"results": entry["results"], **kinds[others]} for entry in first if others),
                        {"results": spelled.format(final["results"]), **kinds[last]}])
        assert project.statuses() == {status}

    @pytest.mark.parametrize(("changed", "last", "status"), [
        (False, "whole", "ESTIMATED"), (True, "whole", "ESTIMATED"), (True, "part", "UNKNOWN")])
    def test_files_that_changed_since_say_nothing_of_a_run_without_a_record(self, tmp_path: Path, changed: bool, last: str,
                                                                            status: str) -> None:
        project, whole, part = self._project(tmp_path)
        if changed:
            project.second.write_text(BOX)
        project.record([{"results": project.entries[-1]["results"], **{"whole": whole, "part": part}[last]}])
        assert project.statuses() == {status}

    @pytest.mark.parametrize("changed", [False, True])
    def test_a_record_of_another_run_counts_too(self, tmp_path: Path, changed: bool) -> None:
        """That the YAML names every class now does not show that it did when the runs without a record were evaluated."""
        project, _, part = self._project(tmp_path)
        if changed:
            project.second.write_text(BOX)
        project.record([{"results": "runs/another/results.csv", **part}])
        assert project.statuses() == {"UNKNOWN"}
        assert f"no unnamed_classes for {len(project.entries)} run(s)" in _sufficiency(_report(project))["reason"]

    @pytest.mark.parametrize("unnamed", [True, False])
    def test_an_evaluation_record_counts_too(self, tmp_path: Path, unnamed: bool) -> None:
        """For the project's own curve and for that of a deployment setting."""
        project, whole, part = self._project(tmp_path)
        project.write_config(epsilon=0.01)
        (tmp_path / "a.yaml").write_text((tmp_path / "scaling_runs.yaml").read_text())
        record = env._accuracy("a", 0.5)
        record["dataset"] |= part if unnamed else whole
        report = env._report(env._write(tmp_path, [record], [env._setting("a", "a", scaling_runs="a.yaml")], constraints=[]))
        found = [_sufficiency(report), report["environment_best"]["settings"][0]["saturation"]]
        assert [one["status"] for one in found] == ["UNKNOWN" if unnamed else "ESTIMATED"] * 2
        assert not unnamed or all("no unnamed_classes for 8 run(s)" in one["reason"] for one in found)

    @pytest.mark.parametrize(("recorded", "state", "status"), [
        (False, "same", "UNKNOWN"), (True, "same", "ESTIMATED"), (False, "changed", "ESTIMATED"), (False, "merged", "ESTIMATED")])
    def test_the_files_of_a_run_can_show_it_but_not_what_was_left_out(self, tmp_path: Path, recorded: bool, state: str,
                                                                     status: str) -> None:
        """The YAML may have named every class for some of the runs. Nothing else is recorded, and the analyzed dataset is
        another one."""
        project = _Pool(tmp_path, "1 .4 .4 .2 .2\n", ("part",))
        part = project.split("part")
        project.add_repeats(part["split_hash"], args={"single_cls": True} if state == "merged" else {})
        (project.pool / "data.yaml").unlink()
        if state == "changed":
            project.second.write_text(BOX)
        project.record([{"results": entry["results"], **part} for entry in project.entries] if recorded else [])
        assert project.statuses() == {status}

    def test_images_are_read_only_where_their_labels_raise_the_question(self, tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
        read = []
        original = analyze_scaling.current_split
        monkeypatch.setattr(analyze_scaling, "current_split", lambda *args: read.append(args) or original(*args))
        for names, expected in ((("part", "cup"), 0), (("part",), 1)):
            project = _Pool(tmp_path / str(expected), "1 .4 .4 .2 .2\n", names)
            project.add_repeats(project.split(*names)["split_hash"])
            project.write_config(epsilon=0.01)
            analyze_scaling.analyze_scaling(project.root)
            assert len(read) == expected

    def test_two_records_of_one_run_must_name_one_split(self, tmp_path: Path) -> None:
        project, whole, _ = self._project(tmp_path)
        project.record([{"results": project.entries[3]["results"], **whole, "split_hash": env.OTHER_HASH}])
        assert project.statuses() == {"UNKNOWN"}
        reason = _sufficiency(_report(project))["reason"]
        assert reason.startswith("incomparable_runs") and "training_runs" in reason and project.entries[3]["results"] in reason

    def test_merged_classes_leave_no_image_out(self, tmp_path: Path) -> None:
        project, whole, part = self._project(tmp_path)
        for args in project.root.glob("runs/*/args.yaml"):
            args.write_text(yaml.safe_dump({**yaml.safe_load(args.read_text()), "single_cls": True}))
        project.record([{"results": e["results"], **(part if i else whole)} for i, e in enumerate(project.entries)])
        assert project.statuses() == {"ESTIMATED"}

    @pytest.mark.parametrize("turned", [False, True])
    @pytest.mark.parametrize(("second", "ranked"), [("whole", True), ("part", False), (None, True)])
    def test_curves_on_other_images_are_not_ranked(self, tmp_path: Path, second: str | None, ranked: bool, turned: bool) -> None:
        """Each curve stands on its own, and so does the ranking by measured accuracy."""
        project, whole, part = self._project(tmp_path)
        records, settings, recorded = [], [], []
        for name, offset, kind in (("a", 0, whole), ("b", 1, {"whole": whole, "part": part, None: None}[second])):
            project.entries = []
            for size, seed in itertools.product(SIZES, (0, 1)):
                project.add_run(size, seed, offset=offset, value=power_law(size) - 0.1 * offset + 0.001 * seed, tag=f"_{name}",
                                split_hash=whole["split_hash"])
            recorded += [{"results": e["results"], **kind} for e in project.entries if kind]
            (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump({
                "version": 1, "metric_id": "box_map50_95", "epsilon": 0.05, "runs": project.entries}))
            records.append(env._accuracy(name, 0.4 - 0.1 * offset))
            settings.append(env._setting(name, name, scaling_runs=f"{name}.yaml"))
        project.record(recorded)
        environment = env._environment(env._write(tmp_path, records, settings[::-1] if turned else settings, constraints=[]))
        assert {s["saturation"]["status"] for s in environment["settings"]} == {"ESTIMATED"}
        assert environment["rankings"]["measured_accuracy"]["best"] == ["a"]
        ranking = environment["rankings"]["saturation_point"]
        assert ranking.get("best") == (["a"] if ranked else None)
        assert ranked or "unnamed_classes" in ranking["reason"]


class TestRequiredConditionsOfTheRankedMetric:
    """A condition that the accuracy metric requires decides a ranking as it decides a gap to a baseline."""

    def _rank(self, root: Path, name: str, ours: Any, theirs: Any, required: list[str]) -> tuple[dict, dict]:
        metric = {"metric_id": "custom.quality", "kind": "quality", "unit": "ratio", "direction": "higher_is_better",
                  "aggregation": "mean", "required_conditions": required}
        records = [env._accuracy(model, value, metric_id="custom.quality") for model, value in (("a", 0.95), ("b", 0.45))]
        for record, value in zip(records, (ours, theirs)):
            record["conditions"] |= {} if value is None else {name: value}
        baseline = evals._baseline(metric_id="custom.quality", raw_value=0.45, **{
            key: records[1][key] for key in ("conditions", "dataset", "evaluator")})
        deployment = {"device": env.DEVICE, "accuracy_metric": "custom.quality", "constraints": [],
                      "settings": [env._setting(model, model) for model in ("a", "b")]}
        report = env._report(evals._write(root, records, [baseline], metric_definitions=[metric], deployment=deployment))
        [compared] = report["evaluations"]["records"][0]["metrics"][0]["comparisons"]
        return report["environment_best"]["rankings"]["measured_accuracy"], compared

    @pytest.mark.parametrize("turned", [False, True])
    @pytest.mark.parametrize(("name", "ours", "theirs", "ranked"), [
        ("iou_threshold", 0.5, 0.5, True), ("iou_threshold", 0.75, 0.5, False), ("iou_threshold", None, 0.5, False),
        ("iou_threshold", None, None, False), ("single_cls", False, False, True), ("single_cls", None, False, False),
        ("classes", "0", "[0]", True), ("box_type", None, "axis_aligned", False)])
    def test_it_must_be_stated_and_equal(self, tmp_path: Path, name: str, ours: Any, theirs: Any, ranked: bool,
                                         turned: bool) -> None:
        ours, theirs = (theirs, ours) if turned else (ours, theirs)
        ranking, compared = self._rank(tmp_path, name, ours, theirs, [name])
        assert (compared["gap"] is not None) is ranked
        assert ranking.get("best") == (["a"] if ranked else None)
        assert ranked or name in ranking["reason"]

    @pytest.mark.parametrize(("name", "ours", "theirs"), [
        ("input_size", 640, 320), ("precision", "fp32", "int8"), ("batch_size", 8, 1)])
    def test_what_sets_the_setups_apart_is_not_held_against_them(self, tmp_path: Path, name: str, ours: Any,
                                                                 theirs: Any) -> None:
        ranking, compared = self._rank(tmp_path, name, ours, theirs, [name])
        assert compared["comparability"] == "NOT_COMPARABLE" and ranking["best"] == ["a"]

    def test_one_the_metric_does_not_require_may_be_part_of_the_setup(self, tmp_path: Path) -> None:
        ranking, _ = self._rank(tmp_path, "runtime", "hailort", "onnxruntime", [])
        assert ranking["best"] == ["a"]


class TestKeypointsOfPastLabels:
    """The labels as they are now show that kpt_shape changed no box only while they are those of the recorded hash."""

    def _project(self, root: Path, second: str, version: str = "8.4.226") -> _Pool:
        project = _Pool(root, second)
        (project.pool / "val.txt").write_text("./images/val/v_0001.jpg\n./images/val/v_0002.jpg\n")
        project.add_repeats(env.HASH, evaluator={"package": "ultralytics", "version": version})
        for entry in project.entries:
            path = root / yaml.safe_load((root / entry["results"]).with_name("args.yaml").read_text())["data"]
            shaped = {"kpt_shape": [2, 2]} if path.stem == "data_16_0" else {}
            path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), "val": "val.txt", **shaped}))
            entry["split_hash"] = split_hash(root, path, "val").split_hash
        return project

    @pytest.mark.parametrize(("second", "version", "status"), [
        (BOX, "8.4.226", "ESTIMATED"), (KEYPOINT_ROW, "8.4.226", "UNKNOWN"), (KEYPOINT_ROW, "8.4.163", "ESTIMATED")])
    def test_they_do_while_they_are(self, tmp_path: Path, second: str, version: str, status: str) -> None:
        assert self._project(tmp_path, second, version).statuses() == {status}

    @pytest.mark.parametrize("change", ["edited", "image missing", "label added"])
    @pytest.mark.parametrize(("version", "status"), [("8.4.226", "UNKNOWN"), ("8.4.163", "ESTIMATED")])
    def test_changed_files_do_not(self, tmp_path: Path, change: str, version: str, status: str) -> None:
        """A release that never reads a box task's labels by kpt_shape needs no proof."""
        project = self._project(tmp_path, KEYPOINT_ROW, version)
        if change == "edited":
            project.second.write_text(BOX)
        if change == "image missing":
            project.image.rename(project.image.with_suffix(".other"))
        if change == "label added":
            project.second.write_text(BOX + BOX)
        assert project.statuses() == {status}

    def test_one_shape_for_every_run_needs_no_proof(self, tmp_path: Path) -> None:
        project = self._project(tmp_path, KEYPOINT_ROW)
        for path in tmp_path.glob("scaling/*.yaml"):
            path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), "kpt_shape": [2, 2]}))
        project.second.write_text(BOX)
        assert project.statuses() == {"ESTIMATED"}


class TestClassesOfAnImageThatIsNeverRead:
    """Releases 8.4.183 to 8.4.197 read a label file that starts with a byte order mark, and the others leave its image out,
    so its classes are not among those that a filter could have dropped."""

    @pytest.mark.parametrize("recorded", [False, True])
    @pytest.mark.parametrize(("version", "status"), [
        ("8.4.182", "ESTIMATED"), ("8.4.183", "UNKNOWN"), ("8.4.197", "UNKNOWN"), ("8.4.198", "ESTIMATED"),
        ("8.4.226", "ESTIMATED")])
    def test_the_release_decides(self, tmp_path: Path, version: str, status: str, recorded: bool) -> None:
        project = _Pool(tmp_path, "\ufeff1 .4 .4 .2 .2\n" + BOX)
        split = project.split("part", "cup")
        project.add_repeats(split["split_hash"], filtered=16, evaluator={"package": "ultralytics", "version": version})
        project.record([{"results": e["results"], **split} for e in project.entries] if recorded else [])
        assert project.statuses() == {status}


class TestLatestEvaluationOfAFile:
    """The Markdown report shows each setup's last evaluation in full, whatever the order of the records."""

    def _shown(self, root: Path, records: list[dict[str, Any]]) -> tuple[list[str], str]:
        root.mkdir(exist_ok=True)
        for path in {r["source"]["path"] for r in records}:
            (root / path).write_text("epoch,value\n")
        text = render_markdown(env._report(evals._write(root, records, [evals._baseline()])))
        return [line.split("`")[1] for line in text.splitlines() if line.startswith("### `")], text

    def _record(self, name: str, epoch: int, value: float, *, run: str | None = "run1", metric_id: str = "top1_accuracy",
                path: str = "eval.log", on_metric: bool = True, **fields: Any) -> dict[str, Any]:
        step = {"step": {"unit": "epoch", "value": epoch}}
        metric = {"metric_id": metric_id, "raw_value": value, **(step if on_metric else {})}
        return evals._record(evaluation_id=name, metrics=[metric], source={"kind": "FILE", "path": path},
                             **({"training_run": run} if run else {}), **({} if on_metric else step), **fields)

    @pytest.mark.parametrize("on_metric", [False, True])
    @pytest.mark.parametrize("run", ["run1", None])
    @pytest.mark.parametrize("order", list(itertools.permutations((0, 5, 10))))
    def test_the_largest_step_is_the_last(self, tmp_path: Path, order: tuple, run: str | None, on_metric: bool) -> None:
        values = {0: 0.6, 5: 0.7, 10: 0.97}
        full, text = self._shown(tmp_path, [
            self._record(f"at{epoch}", epoch, values[epoch], run=run, on_metric=on_metric) for epoch in order])
        assert full == ["at10"] and "+7.3pp" in text and "-29.7pp" not in text
        assert text.index("| `at0`") < text.index("| `at5`") and "(2); the last one follows" in text

    @pytest.mark.parametrize("turned", [False, True])
    @pytest.mark.parametrize("other", [
        {"run": "run2", "epoch": 9}, {"run": "run1", "epoch": 5}, {"metric_id": "macro_f1", "epoch": 9},
        {"conditions": {"input_size": 320}, "epoch": 9}, {"path": "other.log", "epoch": 9}])
    def test_what_is_not_an_earlier_evaluation_of_it_stays_in_full(self, tmp_path: Path, other: dict, turned: bool) -> None:
        """Another run, setup, metric or file, or the same step."""
        records = [self._record("mine", 5, 0.97), self._record("other", value=0.8, **other)]
        full, text = self._shown(tmp_path, records[::-1] if turned else records)
        assert sorted(full) == ["mine", "other"] and "Earlier evaluations" not in text and "+7.3pp" in text

    @pytest.mark.parametrize("turned", [False, True])
    def test_the_last_value_is_shown_in_full_beside_a_later_one_that_was_refused(self, tmp_path: Path, turned: bool) -> None:
        records = [self._record("first", 5, 0.8), self._record("valued", 10, 0.97), self._record("refused", 15, 97.0)]
        full, text = self._shown(tmp_path, records[::-1] if turned else records)
        assert full == ["valued", "refused"] and "+7.3pp" in text
        assert "| `first`" in text and "(1); the last 2 follow in full" in text

    def test_files_named_by_turns_keep_their_own_last(self, tmp_path: Path) -> None:
        full, _ = self._shown(tmp_path, [self._record(f"{path[0]}{epoch}", epoch, 0.9, path=path)
                                         for epoch in (5, 0) for path in ("a.log", "b.log")])
        assert full == ["a5", "b5"]


class TestTrainAndValCandidates:
    """A train record is held only against val records that can be of its checkpoint."""

    def _records(self, count: int, **differing: Any) -> list[dict[str, Any]]:
        same = {"model": {"id": "net", "checkpoint": {"name": "best.pt"}}, "training_run": "run", "step": {"unit": "epoch", "value": 100}}
        return [evals._record(**{**same, **{name: value(index) for name, value in differing.items()}},
                              evaluation_id=f"{split}-{index}", split=split,
                              dataset={"id": "flowers", "split_hash": evals.HASH_A if split == "train" else evals.HASH_B})
                for index, split in itertools.product(range(count), ("train", "val"))]

    @pytest.mark.parametrize("differing", [
        {"training_run": lambda i: f"fit-{i}"}, {"step": lambda i: {"unit": "epoch", "value": i}},
        {"model": lambda i: {"id": "net", "checkpoint": {"name": "best.pt", "sha256": "sha256:" + format(i, "064x")}}},
        {"conditions": lambda i: {"input_size": 224, "threshold": i}}])
    def test_their_number_follows_that_of_the_pairs(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                    differing: dict) -> None:
        calls = []
        compare = evaluation_rules._pair_issue
        monkeypatch.setattr(evaluation_rules, "_pair_issue", lambda *args: calls.append(args) or compare(*args))
        report = env._report(evals._write(tmp_path, self._records(40, **differing), diagnostics=[
            {"metric_id": "top1_accuracy", "train_val_gap": 0.05}]))
        found = [d["evaluation_ids"] for d in report["evaluations"]["diagnostics"] if d["status"] == "not_observed"]
        assert sorted(found) == sorted([f"train-{i}", f"val-{i}"] for i in range(40))
        assert len(calls) <= 2 * 40

    @pytest.mark.parametrize("turned", [False, True])
    @pytest.mark.parametrize(("train", "val", "closest", "words"), [
        ({}, {"conditions": {"input_size": 320}}, "val-1", "evaluation conditions differ"),
        ({}, {"step": {"unit": "epoch", "value": 50}}, "val-1", "at different steps"),
        ({"training_run": "fit-9"}, {}, "val-0", "training_run of the records differs"),
        ({"training_run": None}, {}, "val-0", "do not both record the training_run")])
    def test_the_reason_is_that_of_the_closest_record(self, tmp_path: Path, turned: bool, train: dict, val: dict,
                                                      closest: str, words: str) -> None:
        """Every run has a best.pt, and that of another run says nothing of why this one's did not match."""
        records = self._records(3, training_run=lambda i: f"fit-{i}", conditions=lambda i: {"input_size": 224})
        for record in records:
            for changed in ({"train-1": train, "val-1": val}.get(record["evaluation_id"], {}),):
                record |= changed
        records = [{k: v for k, v in record.items() if v is not None} for record in records]
        report = env._report(evals._write(tmp_path, records[::-1] if turned else records, diagnostics=[
            {"metric_id": "top1_accuracy", "train_val_gap": 0.05}]))
        [found] = [d for d in report["evaluations"]["diagnostics"]
                   if d["rule"] == "train_val_gap" and d["status"] == "not_applied"]
        assert found["evaluation_ids"] == ["train-1", closest] and words in found["reason"]

    def test_a_record_of_the_same_step_is_closer(self, tmp_path: Path) -> None:
        records = self._records(1, training_run=lambda i: "fit", conditions=lambda i: {"input_size": 224})
        early = {**records[1], "evaluation_id": "val-early", "step": {"unit": "epoch", "value": 50}}
        late = {**records[1], "evaluation_id": "val-late", "conditions": {"input_size": 320}}
        report = env._report(evals._write(tmp_path, [records[0], early, late], diagnostics=[
            {"metric_id": "top1_accuracy", "train_val_gap": 0.05}]))
        [found] = [d for d in report["evaluations"]["diagnostics"] if d["rule"] == "train_val_gap"]
        assert found["evaluation_ids"] == ["train-0", "val-late"] and "evaluation conditions differ" in found["reason"]

    def test_no_pair_is_lost(self) -> None:
        """Every two records that agree are candidates of each other."""
        named = [{"name": "best.pt"}, {"name": "last.pt"}, {"name": "best.pt", "sha256": env.HASH}]
        choices: dict[str, list[Any]] = {
            "model": [*({"id": "net", "checkpoint": file} for file in named), {"id": "net", "version": "2", "checkpoint": named[0]}],
            "training_run": [None, "a", "b"], "step": [None, {"unit": "epoch", "value": 1}],
            "conditions": [{}, {"single_cls": False}, {"classes": "0"}, {"classes": "[0]"}],
            "evaluator": [{"package": "p", "version": version} for version in ("1.0.0", "1.0.0+cpu", None)]}
        records = [evaluation_of(evals._record(**{name: value for name, value in zip(choices, values) if value is not None}))
                   for values in itertools.product(*choices.values())]
        agreeing = [(left, right) for left, right in itertools.combinations(records, 2)
                    if compare_conditions(left, right, purpose=Purpose.TRAIN_VAL).agrees]
        assert len(agreeing) > 20
        assert all(comparison.pair_key(left) == comparison.pair_key(right) for left, right in agreeing)


def test_a_run_recorded_twice_must_be_recorded_alike(tmp_path: Path) -> None:
    first, second = ({"results": name, "split_hash": env.HASH} for name in ("runs/a/results.csv", "./runs/a/results.csv"))
    for changed in ({}, {"split_hash": env.OTHER_HASH}, {"unnamed_classes": "none"}):
        (tmp_path / "inspector.yaml").write_text(json.dumps({"version": 1, "training_runs": [first, {**second, **changed}]}))
        if not changed:
            assert len(load_config(tmp_path)[0]["training_runs"]) == 2
            continue
        with pytest.raises(ConfigError, match="training_runs/1"):
            load_config(tmp_path)


@pytest.mark.parametrize("spelled", ["{}", "./{}", "runs/../{}", "gone/../{}"])
def test_the_analyzed_run_is_found_however_its_path_is_written(tmp_path: Path, spelled: str) -> None:
    root = build_project(tmp_path, ProjectSpec())
    (root / "inspector.yaml").write_text(json.dumps({"version": 1, "training_runs": [
        {"results": spelled.format("runs/detect/train/results.csv"), "split_hash": env.HASH}]}))
    metric = next(m for m in env._report(root)["metrics"] if m["metric_id"] == "box_map50_95")
    assert metric["provenance"]["target"]["split_hash"] == env.HASH


def _linked(root: Path, results: str) -> str:
    (root / "latest").symlink_to(root / "runs", target_is_directory=True)
    return results.replace("runs/", "latest/", 1)


def _in_capitals(root: Path, results: str) -> str:
    if not (root / results.upper()).is_file():
        pytest.skip("the file system tells letter cases apart")
    return results.upper()


@pytest.mark.parametrize("spelled", [_linked, _in_capitals])
class TestOneFileUnderAnotherName:
    def test_the_analyzed_run_keeps_its_record(self, tmp_path: Path, spelled: Callable[[Path, str], str]) -> None:
        root = build_project(tmp_path, ProjectSpec())
        (root / "inspector.yaml").write_text(json.dumps({"version": 1, "training_runs": [
            {"results": spelled(root, "runs/detect/train/results.csv"), "split_hash": env.HASH}]}))
        metric = next(m for m in env._report(root)["metrics"] if m["metric_id"] == "box_map50_95")
        assert metric["provenance"]["target"]["split_hash"] == env.HASH

    def test_a_scaling_run_keeps_its_record(self, tmp_path: Path, spelled: Callable[[Path, str], str]) -> None:
        project = _Pool(tmp_path, "1 .4 .4 .2 .2\n")
        whole, part = project.split("part", "cup"), project.split("part")
        project.add_repeats(whole["split_hash"])
        *first, last = project.entries
        project.record([*({"results": e["results"], **part} for e in first), {"results": spelled(tmp_path, last["results"]), **part}])
        assert project.statuses() == {"ESTIMATED"}

    def test_it_must_be_recorded_alike(self, tmp_path: Path, spelled: Callable[[Path, str], str]) -> None:
        root = build_project(tmp_path, ProjectSpec())
        results = "runs/detect/train/results.csv"
        (root / "inspector.yaml").write_text(json.dumps({"version": 1, "training_runs": [
            {"results": results, "split_hash": env.HASH}, {"results": spelled(root, results), "split_hash": env.OTHER_HASH}]}))
        with pytest.raises(ConfigError, match="training_runs/1"):
            load_config(root)


def test_an_entry_of_training_runs_that_names_no_file_is_pointed_out(tmp_path: Path) -> None:
    """A mistyped path had left the run without its record, and nothing said so."""
    root = build_project(tmp_path / "project", ProjectSpec())
    (tmp_path / "results.csv").write_text("epoch\n")
    for names in ([], ["runs/detect/trian/results.csv", "../results.csv"]):
        (root / "inspector.yaml").write_text(json.dumps({"version": 1, "training_runs": [
            {"results": name, "split_hash": env.HASH} for name in ("runs/detect/train/results.csv", *names)]}))
        found = [o for o in env._report(root)["observations"] if o["id"] == "recorded_run_not_found"]
        assert len(found) == bool(names)
    [notice] = found
    assert "training_runs/1, training_runs/2" in notice["fact"] and notice["severity"] == "INFO"
    assert "trian" not in json.dumps(notice) and "../" not in json.dumps(notice)
