"""Comparisons that once gave a gap, a warning or a recommendation their records do not support (PRD 6.3, 9.9, 10.12), each
beside a valid comparison that must still be made. C01 to C11 are the cases of docs/comparison-refactor.md, section 5."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import evaluation_rules
import pytest
import test_environment_best as env
import test_evaluation_rules as rules
import test_evaluation_splits as splits
import test_evaluations as evals
import yaml
from comparison import compare_conditions
from conftest import ProjectSpec, build_project
from evaluations import EVALUATIONS_FILE, analyze_evaluations
from test_analyze_scaling import EVALUATOR, SIZES, ScalingProject, power_law
from test_saturation import _project as analyzed_beside_scaling_runs
from test_saturation import _saturation

BOTH_CLASSES = "0 .5 .5 .2 .2\n1 .3 .3 .2 .2\n"
HELD = {"PARTIAL", "NOT_COMPARABLE"}


class TestPastFilters:
    """C01. The dataset YAML as it is now does not say what a class filter kept then."""

    def test_current_yaml_cannot_expand_a_past_filter(self, tmp_path: Path) -> None:
        root = build_project(tmp_path, ProjectSpec())
        then = splits._name(root, splits.ALL)
        splits._with_args(root, classes=[0])
        for names in (splits.ALL, splits.ONE, splits.ALL):
            splits._name(root, names)
            metric, _ = splits._compared(root, then, then)
            assert metric["comparability"] in HELD
            assert metric["gap_pp"] is None
            assert metric["provenance"]["conditions"]["classes"] == [0]

    def test_nor_expand_the_filter_of_a_baseline(self, tmp_path: Path) -> None:
        root = build_project(tmp_path, ProjectSpec())
        then = splits._name(root, splits.ALL)
        for names in (splits.ALL, splits.ONE):
            splits._name(root, names)
            metric, _ = splits._compared(root, then, then, classes=[0])
            assert metric["comparability"] in HELD and metric["gap_pp"] is None
            assert "classes" not in metric["provenance"]["conditions"]

    def test_equal_filters_are_compared_whatever_the_yaml_names(self, tmp_path: Path) -> None:
        root = build_project(tmp_path, ProjectSpec())
        then = splits._name(root, splits.ALL)
        splits._with_args(root, classes=[0])
        for names in (splits.ALL, splits.ONE):
            splits._name(root, names)
            metric, _ = splits._compared(root, then, then, classes=[0])
            assert (metric["comparability"], metric["gap_pp"]) == ("SAME_CONDITIONS", -3.2)

    def test_a_filter_that_keeps_every_label_stays_in_the_report(self, tmp_path: Path) -> None:
        root = build_project(tmp_path, ProjectSpec())
        then = splits._name(root, splits.ALL)
        splits._with_args(root, classes=[1, 0, 1])
        metric, _ = splits._compared(root, then, then)
        assert (metric["comparability"], metric["gap_pp"]) == ("SAME_CONDITIONS", -3.2)
        assert metric["provenance"]["conditions"]["classes"] == [0, 1]

    @pytest.mark.parametrize(("classes", "level"), [([0], "PARTIAL"), ([0, 1], "SAME_CONDITIONS")])
    def test_a_record_that_does_not_say_what_was_left_out_settles_only_a_filter_of_every_label(
            self, tmp_path: Path, classes: list[int], level: str) -> None:
        root = build_project(tmp_path, ProjectSpec())
        earlier = splits._earlier(splits._name(root, splits.ALL))
        splits._with_args(root, classes=classes)
        assert splits._compared(root, earlier, earlier)[0]["comparability"] == level


class TestMergedFilters:
    """C02. single_cls merges the classes after the filter has dropped some of them."""

    @pytest.mark.parametrize("filtered", [True, False])
    def test_a_filter_on_merged_classes_changes_the_evaluation(self, tmp_path: Path, filtered: bool) -> None:
        project = ScalingProject(tmp_path / "project")
        split_hash = project.label(BOTH_CLASSES)
        for size, value in ((2, 0.35), (4, 0.45), (8, 0.50), (16, 0.53)):
            args = {"single_cls": True, **({"classes": [0]} if filtered and size == 16 else {})}
            for seed in range(2):
                project.add_run(size, seed, value=value + seed * 0.001, split_hash=split_hash, args=args)
        found = project.analyze()
        if filtered:
            assert (found.metric["status"], found.details["reason_code"]) == ("UNKNOWN", "incomparable_runs")
            assert found.metric["value"] is None and found.curve is None
        else:
            assert found.metric["value"] == {"greater_than": 8}
            assert found.details["doubling_gain"]["value_pp"] == pytest.approx(3.0)


class TestSubsetsOfASplit:
    """C03. One hash, two subsets."""

    @pytest.mark.parametrize(("ours", "theirs", "level"), [
        ({"subset": "night"}, {"subset": "day"}, "NOT_COMPARABLE"), ({"subset": "night"}, {}, "NOT_COMPARABLE"),
        ({}, {"subset": "day"}, "NOT_COMPARABLE"), ({"subset": "day"}, {"subset": "day"}, "SAME_CONDITIONS"),
        ({"subset": None}, {}, "SAME_CONDITIONS")])
    def test_a_gap_needs_one_subset(self, tmp_path: Path, ours: dict, theirs: dict, level: str) -> None:
        record = evals._record(dataset={"id": "flowers", "split_hash": evals.HASH_A, **ours})
        baseline = evals._baseline(dataset={"id": "flowers", "split_hash": evals.HASH_A, **theirs})
        [found] = evals._metric(analyze_evaluations(evals._write(tmp_path, [record], [baseline])))["comparisons"]
        assert found["comparability"] == level
        assert (found["gap"] is None, found["change"] is None) == (level != "SAME_CONDITIONS",) * 2


class TestSeriesOnOtherImages:
    """C04. Evaluations on other images do not continue a series, even when one log file holds them all."""

    DIAGNOSTICS = ({"metric_id": "top1_accuracy", "degradation_tolerance": 0.02},)

    def _last(self, tmp_path: Path, earlier: dict, last: dict, one_log: bool) -> dict:
        records = rules._series([0.80, 0.86, 0.70])
        for record, split in zip(records, (earlier, earlier, last)):
            record["dataset"] |= split
            if one_log:
                record["source"] = {"kind": "FILE", "path": "log.json"}
        (tmp_path / "log.json").write_text("{}")
        return rules._report(tmp_path, records, list(self.DIAGNOSTICS))

    @pytest.mark.parametrize("one_log", [False, True])
    @pytest.mark.parametrize("last", [{"subset": "night"}, {"unnamed_classes": "sha256:" + "c" * 64}])
    def test_a_drop_onto_other_images_is_no_degradation(self, tmp_path: Path, last: dict, one_log: bool) -> None:
        report = self._last(tmp_path, {"unnamed_classes": "none"}, last, one_log)
        assert {r["status"] for r in rules._results(report, "performance_degradation")} == {"not_observed", "not_applied"}
        assert not [o for o in report["observations"] if o["id"] == "performance_degradation"]

    @pytest.mark.parametrize("one_log", [False, True])
    def test_a_drop_on_the_same_images_is(self, tmp_path: Path, one_log: bool) -> None:
        found = rules._one(self._last(tmp_path, {}, {}, one_log), "performance_degradation")
        assert found["status"] == "observed" and "16.0pp" in found["fact"]

    @pytest.mark.parametrize("first", ["day", "night"])
    def test_the_last_evaluation_of_each_subset_is_read(self, tmp_path: Path, first: str) -> None:
        second = {"day": "night", "night": "day"}[first]
        records = [rules._rec(f"{subset}{step}", {"top1_accuracy": 0.91, "macro_f1": 0.80}, step)
                   for subset, step in ((first, 5), (first, 10), (second, 15))]
        for record in records:
            record["dataset"]["subset"] = record["evaluation_id"].rstrip("015")
        report = rules._report(tmp_path, records, [{"metric_id": "macro_f1", "relation_gap": 0.05}])
        assert [r["evaluation_ids"] for r in rules._results(report, "metric_relation")] == [[f"{first}10"], [f"{second}15"]]


def _ranked(environment: dict) -> list[str]:
    ranking = environment["rankings"]["measured_accuracy"]
    return [entry["setting_id"] for entry in ranking.get("ranked", [])]


class TestOneConfiguration:
    """C05. Limits are met together only at one batch size."""

    LIMITS = ({"metric_id": "throughput", "limit": 100}, {"metric_id": "peak_memory", "limit": 2})

    def _found(self, root: Path, speed: int, memory: int, memory_at_8: float = 3) -> tuple[dict, dict]:
        records = [env._accuracy("a", 0.47), env._accuracy("b", 0.37), env._bench("b-hw", throughput=110, peak_memory=1.4)]
        for batch, fps, gib in ((1, 40, 1), (8, 130, memory_at_8)):
            records += [env._bench(f"speed{batch}", model="a", throughput=fps, extra={"batch_size": batch}),
                        env._bench(f"memory{batch}", model="a", peak_memory=gib, extra={"batch_size": batch})]
        settings = [env._setting("a", "a", f"speed{speed}", f"memory{memory}"), env._setting("b", "b", "b-hw")]
        environment = env._environment(env._write(root, records, settings, constraints=list(self.LIMITS)))
        return env._setting_out(environment, "a"), environment

    def test_both_limits_must_hold_for_one_batch(self, tmp_path: Path) -> None:
        found, environment = self._found(tmp_path, speed=8, memory=1)
        assert found["eligible"] is False and [c["status"] for c in found["constraints"]] == ["unmeasured"] * 2
        assert all("batch_size (" in c["reason"] and c["evaluation_id"] is None for c in found["constraints"])
        assert environment["rankings"]["measured_accuracy"]["best"] == ["b"]

    @pytest.mark.parametrize(("batch", "statuses"), [(1, ["fail", "pass"]), (8, ["pass", "fail"])])
    def test_a_batch_that_misses_a_limit_fails(self, tmp_path: Path, batch: int, statuses: list[str]) -> None:
        found, environment = self._found(tmp_path, speed=batch, memory=batch)
        assert [c["status"] for c in found["constraints"]] == statuses
        assert environment["rankings"]["measured_accuracy"]["best"] == ["b"]

    def test_a_batch_that_meets_both_is_recommended(self, tmp_path: Path) -> None:
        found, environment = self._found(tmp_path, speed=8, memory=8, memory_at_8=1)
        assert found["eligible"] is True and environment["rankings"]["measured_accuracy"]["best"] == ["a"]


def _map50(evaluation_id: str, model: str, value: float) -> dict[str, Any]:
    """An mAP50 measured on the deployment device by the evaluator of the accuracy records."""
    record = {**env._accuracy(evaluation_id, value, metric_id="box_map50"), "model": {"id": model}}
    record["conditions"]["device"] = env.DEVICE
    return record


def _at(record: dict[str, Any], epoch: int, checkpoint: str | None = None) -> dict[str, Any]:
    model = {**record["model"], **({"checkpoint": {"name": checkpoint}} if checkpoint else {})}
    return {**record, "model": model, "training_run": "run-a", "step": {"value": epoch, "unit": "epoch"}}


class TestQualityOfTheSameWeights:
    """C06. A quality limit is met by the weights that are deployed, not by those of another epoch."""

    def _found(self, root: Path, linked: str, *extra: dict[str, Any]) -> tuple[dict, dict]:
        accuracy = _at(env._accuracy("a", 0.47), 100, "best.pt")
        accuracy["conditions"]["device"] = env.DEVICE
        accuracy["metrics"].append({"metric_id": "box_map50", "raw_value": 0.54})
        other = env._accuracy("b", 0.37)
        other["conditions"]["device"] = env.DEVICE
        other["metrics"].append({"metric_id": "box_map50", "raw_value": 0.62})
        records = [accuracy, other, _at(_map50("a5", "a", 0.72), 5, "epoch5.pt"), *extra]
        environment = env._environment(env._write(
            root, records, [env._setting("a", "a", linked), env._setting("b", "b", "b")],
            constraints=[{"metric_id": "box_map50", "limit": 0.6}]))
        return env._setting_out(environment, "a")["constraints"][0], environment

    def test_an_earlier_epoch_does_not_pass_for_the_deployed_one(self, tmp_path: Path) -> None:
        constraint, environment = self._found(tmp_path, "a5")
        assert constraint["status"] == "unmeasured" and "epoch 5, not epoch 100" in constraint["reason"]
        assert environment["rankings"]["measured_accuracy"]["best"] == ["b"]

    def test_the_deployed_epoch_fails_by_its_own_value(self, tmp_path: Path) -> None:
        constraint, environment = self._found(tmp_path, "a")
        assert (constraint["status"], constraint["value"]) == ("fail", 0.54)
        assert environment["rankings"]["measured_accuracy"]["best"] == ["b"]

    @pytest.mark.parametrize(("value", "status"), [(0.55, "fail"), (0.72, "unmeasured")])
    def test_an_export_of_that_epoch_is_the_same_model(self, tmp_path: Path, value: float, status: str) -> None:
        constraint, _ = self._found(tmp_path, "export", _at(_map50("export", "a", value), 100, "best.hef"))
        assert constraint["status"] == status
        assert status == "fail" or "the accuracy record itself gives" in constraint["reason"]


class TestQualityOfOneMoment:
    """C06. An accuracy record without a step does not join values of two epochs or runs into one model."""

    def _environment(self, root: Path, first: dict, second: dict, values: tuple[float, float] = (0.72, 0.76)) -> dict:
        recall = {"metric_id": "custom.recall", "kind": "quality", "unit": "ratio", "direction": "higher_is_better",
                  "aggregation": "mean", "required_conditions": ["input_size"]}
        records, settings = [env._accuracy("a", 0.47), env._accuracy("b", 0.37)], []
        for name, stated in (("a", (first, second)), ("b", ({}, {}))):
            for metric, value, own in zip(("box_map50", "custom.recall"), values if name == "a" else (0.62, 0.76), stated):
                linked = _map50(f"{name}-{metric}", name, value)
                records.append({**linked, **own, "metrics": [{"metric_id": metric, "raw_value": value}]})
            settings.append(env._setting(name, name, f"{name}-box_map50", f"{name}-custom.recall"))
        env._write(root, records, settings, constraints=[
            {"metric_id": "box_map50", "limit": 0.6}, {"metric_id": "custom.recall", "limit": 0.7}])
        content = json.loads((root / EVALUATIONS_FILE).read_text())
        (root / EVALUATIONS_FILE).write_text(json.dumps({**content, "metric_definitions": [recall]}))
        return env._environment(root)

    @pytest.mark.parametrize(("first", "second", "named"), [
        ({"step": {"unit": "epoch", "value": 5}}, {"step": {"unit": "epoch", "value": 100}}, "epoch 5 and epoch 100"),
        ({"training_run": "r1"}, {"training_run": "r2"}, "training run")])
    def test_values_of_two_moments_do_not_pass_together(self, tmp_path: Path, first: dict, second: dict, named: str) -> None:
        environment = self._environment(tmp_path, first, second)
        constraints = env._setting_out(environment, "a")["constraints"]
        assert [(c["status"], c["value"], c["evaluation_id"]) for c in constraints] == [("unmeasured", None, None)] * 2
        assert all(named in c["reason"] and "box_map50 and custom.recall" in c["reason"] for c in constraints)
        assert _ranked(environment) == ["b"]

    def test_a_value_that_misses_its_limit_still_fails(self, tmp_path: Path) -> None:
        environment = self._environment(tmp_path, {"step": {"unit": "epoch", "value": 5}}, {
            "step": {"unit": "epoch", "value": 100}}, (0.55, 0.76))
        assert [c["status"] for c in env._setting_out(environment, "a")["constraints"]] == ["fail", "unmeasured"]

    @pytest.mark.parametrize("second", [{"step": {"unit": "epoch", "value": 100}, "training_run": "r1"}, {}])
    def test_values_of_one_moment_or_of_an_unstated_one_do(self, tmp_path: Path, second: dict) -> None:
        first = {"step": {"unit": "epoch", "value": 100}, "training_run": "r1"}
        assert _ranked(self._environment(tmp_path, first, second)) == ["a", "b"]


class TestCandidatesOnOtherImages:
    """C07. One setup whose link is open leaves only itself out; setups evaluated on other images are not ranked."""

    def _environment(self, root: Path, accuracy: tuple[dict, dict], quality: tuple[dict, dict]) -> dict:
        records, settings = [], []
        for name, value, mine, linked in zip("ab", (0.47, 0.37), accuracy, quality):
            measured, limited = env._accuracy(name, value), _map50(f"{name}-map50", name, 0.7)
            measured["dataset"] |= mine
            limited["dataset"] |= linked
            records += [measured, limited]
            settings.append(env._setting(name, name, f"{name}-map50"))
        return env._environment(env._write(root, records, settings,
                                           constraints=[{"metric_id": "box_map50", "limit": 0.6}]))

    NAMED = ({"unnamed_classes": "none"}, {"unnamed_classes": "none"})

    def test_a_quality_value_on_other_images_leaves_out_its_setup(self, tmp_path: Path) -> None:
        environment = self._environment(tmp_path, self.NAMED, ({"unnamed_classes": env.OTHER_HASH}, self.NAMED[1]))
        constraint = env._setting_out(environment, "a")["constraints"][0]
        assert constraint["status"] == "unmeasured" and "unnamed_classes differs" in constraint["reason"]
        assert _ranked(environment) == ["b"]

    def test_setups_evaluated_on_other_subsets_are_not_ranked(self, tmp_path: Path) -> None:
        subsets = ({"subset": "day"}, {"subset": "night"})
        environment = self._environment(tmp_path, subsets, subsets)
        assert [s["eligible"] for s in environment["settings"]] == [True, True]
        assert _ranked(environment) == [] and "subset" in environment["rankings"]["measured_accuracy"]["reason"]

    def test_setups_evaluated_on_splits_of_other_names_are_not_ranked(self, tmp_path: Path) -> None:
        records, settings = env._standard_records()
        for record in records[2:4]:
            record["split"] = "test"
        ranking = env._environment(env._write(tmp_path, records, settings))["rankings"]["measured_accuracy"]
        assert "ranked" not in ranking and "split" in ranking["reason"]

    def test_setups_evaluated_on_the_same_images_are(self, tmp_path: Path) -> None:
        assert _ranked(self._environment(tmp_path, self.NAMED, self.NAMED)) == ["a", "b"]


class TestTrainAndVal:
    """C08. Train and val are two splits of one checkpoint."""

    HASHES = (rules.HASH, "sha256:" + "d" * 64)

    def _pair(self, tmp_path: Path, train: dict | None, val: dict | None, **both: Any) -> dict:
        records = [rules._rec(split, {"top1_accuracy": value}, 30, split=split, split_hash=split_hash, checkpoint=found, **both)
                   for split, value, split_hash, found in zip(("train", "val"), (0.97, 0.86), self.HASHES, (train, val))]
        return rules._one(rules._report(tmp_path, records, rules.GAP), "train_val_gap")

    def test_the_two_splits_may_have_other_hashes(self, tmp_path: Path) -> None:
        assert self._pair(tmp_path, rules.CHECKPOINT, rules.CHECKPOINT)["status"] == "observed"

    @pytest.mark.parametrize("val", [{**rules.CHECKPOINT, "sha256": "sha256:" + "e" * 64},
                                     {"name": rules.CHECKPOINT["name"]}])
    def test_another_or_an_unknown_checkpoint_hash_is_not_one_checkpoint(self, tmp_path: Path, val: dict) -> None:
        found = self._pair(tmp_path, rules.CHECKPOINT, val)
        assert found["status"] == "not_applied" and "checkpoint hashes differ or one is missing" in found["reason"]

    def test_a_name_without_its_training_run_is_not_one_checkpoint(self, tmp_path: Path) -> None:
        found = self._pair(tmp_path, {"name": "best.pt"}, {"name": "best.pt"}, training_run=None)
        assert found["status"] == "not_applied" and "training_run" in found["reason"]


class TestManyCheckpoints:
    """Pairs are looked up, not tried out: 500 checkpoints had taken 250,000 comparisons."""

    @pytest.mark.parametrize("name", ["epoch-{}.pt", "best.pt"])
    def test_each_train_record_is_compared_with_the_records_of_its_checkpoint(self, tmp_path: Path, name: str,
                                                                              monkeypatch: pytest.MonkeyPatch) -> None:
        records = [rules._rec(f"{split}-{step}", {"top1_accuracy": value}, step, split=split,
                              checkpoint={"name": name.format(step)})
                   for step in range(1, 41) for split, value in (("train", 0.9), ("val", 0.8))]
        compared = []
        monkeypatch.setattr(evaluation_rules, "compare_conditions",
                            lambda *pair, **asked: compared.append(pair) or compare_conditions(*pair, **asked))
        report = rules._report(tmp_path, records, [{"metric_id": "top1_accuracy", "train_val_gap": 0.05}])
        pairs = [r["evaluation_ids"] for r in rules._results(report, "train_val_gap") if r["status"] == "observed"]
        assert sorted(pairs) == sorted([f"train-{step}", f"val-{step}"] for step in range(1, 41))
        assert len(compared) == 40


class TestPointsOnACurve:
    """C09. The analyzed run is placed on the curve by what is recorded for it, and the curves are compared with each other."""

    def test_curves_on_one_split_are_ranked_beside_accuracy_on_another(self, tmp_path: Path) -> None:
        root = env.TestSaturationRanking()._project(tmp_path)
        path = root / EVALUATIONS_FILE
        content = json.loads(path.read_text())
        for record in content["evaluations"]:
            if record["evaluation_id"] in "ab":
                record["dataset"]["split_hash"] = env.OTHER_HASH
        path.write_text(json.dumps(content))
        rankings = env._environment(root)["rankings"]
        assert rankings["saturation_point"]["best"] == rankings["measured_accuracy"]["best"] == ["a"]

    def test_a_run_without_a_recorded_split_is_not_given_the_curves(self, tmp_path: Path) -> None:
        held = _saturation(analyzed_beside_scaling_runs(tmp_path / "held", record_split=False))
        assert held["observed"] is None and "no split hash is recorded" in held["observed_unavailable"]
        assert held["saturation"]["value"] is not None
        assert _saturation(analyzed_beside_scaling_runs(tmp_path / "placed"))["observed"]["images"] == 120

    def test_what_it_trained_on_is_read_by_its_own_release(self, tmp_path: Path) -> None:
        """Before 8.3.66 a class id equal to the number of classes was kept. The release of the scaling runs leaves it out."""
        project = analyzed_beside_scaling_runs(tmp_path, evaluator_version="8.3.40", args={"data": "scaling/own.yaml"})
        pool = project.root / "datasets" / "pool"
        (pool / "labels" / "train").mkdir(parents=True)
        (pool / "labels" / "train" / "img_0199.txt").write_text("1 .5 .5 .2 .2\n")
        (pool / "own.txt").write_text("./images/train/img_0199.jpg\n")
        (project.root / "scaling" / "own.yaml").write_text(yaml.safe_dump({
            "path": "../datasets/pool", "train": "own.txt", "val": "images/val", "names": project.names}))
        reason = _saturation(project)["observed_unavailable"]
        assert reason.startswith("the evaluator differs") and "every train image" not in reason

    @pytest.mark.parametrize(("recorded", "placed"), [("none", True), (None, True), (splits.ALL, False)])
    def test_a_run_recorded_to_have_left_images_out_is_not_placed(self, tmp_path: Path, recorded: Any, placed: bool) -> None:
        project = analyzed_beside_scaling_runs(tmp_path)
        config = yaml.safe_load((project.root / "inspector.yaml").read_text())
        split_hash = project.label("0 .5 .5 .2 .2\n")
        unnamed = {} if recorded is None else {"unnamed_classes": "none" if recorded == "none" else env.OTHER_HASH}
        config["training_runs"][0] |= {"split_hash": split_hash, **unnamed}
        config["training_runs"] += [{"results": entry["results"], "split_hash": split_hash, "unnamed_classes": "none"}
                                    for entry in project.entries]
        (project.root / "inspector.yaml").write_text(yaml.safe_dump(config))
        for entry in project.entries:
            entry["split_hash"] = split_hash
        project.write_config(epsilon=0.05)
        saturation = _saturation(project)
        assert (saturation["observed"] is not None) is placed
        assert placed or "unnamed_classes" in saturation["observed_unavailable"]


class TestScalingRunsReadAlike:
    """Runs are points of one curve only when their validation labels were read alike, whatever the order of the list."""

    KEYPOINT_ROW = "0 .5 .5 .2 .2 .4 .4 .6 .6\n"

    def _project(self, root: Path, labels: str, val: str | None = None) -> tuple[ScalingProject, str]:
        project = ScalingProject(root)
        project.names = {0: "a", 1: "b"}
        return project, project.label(labels, val)

    def _add(self, project: ScalingProject, split_hash: str, filtered: tuple[int, ...] = ()) -> None:
        for size, value in zip((2, 4, 8, 16), (0.35, 0.45, 0.50, 0.53)):
            for seed in range(2):
                project.add_run(size, seed, value=value + seed * 0.001, split_hash=split_hash,
                                args={"classes": [0]} if size in filtered else {})

    def _change(self, project: ScalingProject, size: int, **changes: Any) -> None:
        path = project.root / f"scaling/data_{size}_0.yaml"
        path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), **changes}))

    def _statuses(self, project: ScalingProject) -> set[tuple[str, str]]:
        found = []
        for _ in range(2):
            metric = project.analyze(epsilon=0.01).metric
            found.append((metric["status"], str(metric["reason"])[:60]))
            project.entries.reverse()
        return set(found)

    @pytest.mark.parametrize(("changed", "status"), [(None, "ESTIMATED"), ("unreadable", "UNKNOWN"), ("base", "UNKNOWN")])
    def test_a_split_is_not_taken_for_another_that_lists_the_same_files(self, tmp_path: Path, changed: str | None,
                                                                        status: str) -> None:
        project, split_hash = self._project(tmp_path / "project", "0 .5 .5 .2 .2\n")
        self._add(project, split_hash, filtered=(2, 16))
        pool = project.root / "datasets/pool"
        if changed == "unreadable":
            (pool / "val.txt").write_text("./images/val/v_0001.jpg\n./images/val/missing.jpg\n")
            self._change(project, 16, val="val.txt")
        if changed == "base":
            self._change(project, 16, path="../datasets", train="pool/train_16_0.txt", val="pool/images/val")
        [(found, reason)] = self._statuses(project)
        assert found == status and (status == "ESTIMATED" or reason.startswith("incomparable_runs"))

    @pytest.mark.parametrize(("train", "val", "status"), [
        (KEYPOINT_ROW, KEYPOINT_ROW, "UNKNOWN"), ("0 .5 .5 .2 .2\n", KEYPOINT_ROW, "UNKNOWN"),
        ("0 .5 .5 .2 .2\n", "0 .5 .5 .2 .2\n", "ESTIMATED")])
    def test_kpt_shape_counts_where_it_changes_a_box(self, tmp_path: Path, train: str, val: str, status: str) -> None:
        """Ultralytics 8.4.226 reads the row as a polygon without kpt_shape, and as its first box with [2, 2]."""
        project, split_hash = self._project(tmp_path / "project", train, val)
        self._add(project, split_hash)
        self._change(project, 16, kpt_shape=[2, 2])
        [(found, _)] = self._statuses(project)
        assert found == status
        for size in (2, 4, 8):
            self._change(project, size, kpt_shape=[2, 2])
        [(found, _)] = self._statuses(project)
        assert found == "ESTIMATED"


class TestOneMeaningInTwoForms:
    """C10. How a value is written changes no verdict."""

    @pytest.mark.parametrize("swap", [False, True])
    @pytest.mark.parametrize(("first", "second", "level"), [
        ({"classes": "0,2"}, {"classes": "2, 0"}, "SAME_CONDITIONS"), ({"classes": "[0]"}, {"classes": 0.0}, "SAME_CONDITIONS"),
        ({"single_cls": False}, {}, "SAME_CONDITIONS"), ({"classes": "1 2"}, {"classes": "12"}, "NOT_COMPARABLE"),
        ({"classes": "Cat"}, {"classes": "cat"}, "NOT_COMPARABLE"), ({"classes": "0"}, {}, "PARTIAL")])
    def test_conditions(self, tmp_path: Path, first: dict, second: dict, level: str, swap: bool) -> None:
        ours, theirs = (second, first) if swap else (first, second)
        evaluator = {"package": "torchmetrics", "version": "1.4.2.0"}
        record = evals._record(conditions={"input_size": 224, **ours}, metrics=[
            {"metric_id": "top1_accuracy", "raw_value": 40.3, "raw_scale": "percent"}])
        baseline = evals._baseline(conditions={"input_size": 224, **theirs}, raw_value=0.403, evaluator=evaluator)
        [found] = evals._metric(analyze_evaluations(evals._write(tmp_path, [record], [baseline])))["comparisons"]
        assert found["comparability"] == level
        assert level != "SAME_CONDITIONS" or (found["gap"], found["change"]) == (0.0, "unchanged")

    @pytest.mark.parametrize("name", ["single_cls", "box_type"])
    @pytest.mark.parametrize(("train", "val", "applied"), [(True, True, True), (True, False, False), (False, True, False),
                                                           (False, False, False)])
    def test_a_required_condition_is_stated_on_both_sides(self, tmp_path: Path, name: str, train: bool, val: bool,
                                                         applied: bool) -> None:
        """Leaving single_cls out says false only where a metric does not require it."""
        stated = {name: {"single_cls": False, "box_type": "axis_aligned"}[name]}
        metric = {"metric_id": "custom.quality", "kind": "quality", "unit": "ratio", "direction": "higher_is_better",
                  "aggregation": "mean", "required_conditions": [name]}
        records = [rules._rec(split, {"custom.quality": value}, 1, split=split, checkpoint={"name": "best.pt"},
                              conditions=stated if declared else {})
                   for split, value, declared in (("train", 0.95, train), ("val", 0.45, val))]
        baseline = evals._baseline(metric_id="custom.quality", raw_value=0.4, conditions=stated if train else {},
                                   dataset=records[1]["dataset"], evaluator=records[1]["evaluator"])
        env._write(tmp_path, records, [], constraints=[])
        content = {"version": 1, "evaluations": records, "baselines": [baseline], "metric_definitions": [metric],
                   "diagnostics": [{"metric_id": "custom.quality", "train_val_gap": 0.05}]}
        (tmp_path / EVALUATIONS_FILE).write_text(json.dumps(content))
        report = env._report(tmp_path)
        [gap] = rules._results(report, "train_val_gap")
        assert gap["status"] == ("observed" if applied else "not_applied")
        assert applied or f"required conditions ({name})" in gap["reason"]
        [found] = report["evaluations"]["records"][1]["metrics"][0]["comparisons"]
        assert found["comparability"] == ("SAME_CONDITIONS" if applied else "PARTIAL")

    def test_a_lower_is_better_metric_of_the_user_keeps_its_direction(self, tmp_path: Path) -> None:
        definition = {"metric_id": "custom.loss", "kind": "quality", "unit": "unitless", "direction": "lower_is_better",
                      "aggregation": "mean", "required_conditions": []}
        record = evals._record(metrics=[{"metric_id": "custom.loss", "raw_value": 3.1}])
        baseline = evals._baseline(metric_id="custom.loss", raw_value=3.5)
        root = evals._write(tmp_path, [record], [baseline], metric_definitions=[definition])
        [found] = evals._metric(analyze_evaluations(root))["comparisons"]
        assert (found["gap"], found["change"]) == (pytest.approx(-0.4), "improved")


class TestOrderOfTheInput:
    """C11. What is known to differ comes first, and the order of the input changes nothing."""

    def test_a_mismatch_is_named_before_what_is_missing(self, tmp_path: Path) -> None:
        record = evals._record(dataset={"id": "flowers", "split_hash": None}, conditions={})
        baseline = evals._baseline(evaluator={"package": "timm", "version": "1.4.2"})
        [found] = evals._metric(analyze_evaluations(evals._write(tmp_path, [record], [baseline])))["comparisons"]
        assert (found["comparability"], found["gap"]) == ("NOT_COMPARABLE", None)
        package, split_hash, size = found["reasons"]
        assert "evaluator package differs" in package and "split_hash is unknown" in split_hash and "input_size" in size

    def test_a_run_against_another_package_is_not_comparable_whatever_else_is_missing(self, tmp_path: Path) -> None:
        root = build_project(tmp_path, ProjectSpec())
        then = splits._name(root, splits.ALL)
        metric, _ = splits._compared(root, {"split_hash": env.HASH, "evaluator": None}, then, evaluator={
            "package": "pycocotools", "version": "2.0.8"})
        assert (metric["comparability"], metric["gap_pp"]) == ("NOT_COMPARABLE", None)
        assert metric["reason"].startswith("evaluator package differs") and "version of the run is not recorded" in metric["reason"]

    @pytest.mark.parametrize("order", list(itertools.permutations(("day", None, "night"))))
    def test_subsets_are_never_joined_through_a_record_without_one(self, tmp_path: Path, order: tuple) -> None:
        records = rules._series([0.80, 0.86, 0.70])
        for record, subset in zip(records, order):
            record["dataset"] |= {} if subset is None else {"subset": subset}
        for listed in (records, records[::-1]):
            report = rules._report(tmp_path, listed, [{"metric_id": "top1_accuracy", "degradation_tolerance": 0.02}])
            found = rules._results(report, "performance_degradation")
            assert sorted(r["evaluation_ids"] for r in found) == [["e10"], ["e15"], ["e5"]]
            assert {r["status"] for r in found} == {"not_applied"}

    def test_the_order_of_records_does_not_change_which_train_and_val_pair_is_named(self, tmp_path: Path) -> None:
        named = {"checkpoint": {"name": "best.pt"}}
        records = [rules._rec("t", {"top1_accuracy": 0.9, "macro_f1": 0.9}, 5, split="train", **named),
                   rules._rec("u", {"top1_accuracy": 0.9, "macro_f1": 0.9}, 5, split="train", **named),
                   rules._rec("v", {"top1_accuracy": 0.8, "macro_f1": 0.8}, 6, **named),
                   rules._rec("w", {"top1_accuracy": 0.8, "macro_f1": 0.8}, 5, **named, conditions={"input_size": 320})]
        found = [[(r["metric_id"], r["evaluation_ids"], r["reason"]) for r in rules._results(rules._report(
            tmp_path, listed, [{"metric_id": "top1_accuracy", "train_val_gap": 0.05}]), "train_val_gap")]
            for listed in (records, records[::-1])]
        assert sorted(found[0]) == sorted(found[1]) and len(found[0]) == 3

    def test_the_order_of_records_settings_and_links_changes_no_recommendation(self, tmp_path: Path) -> None:
        records, settings = env._standard_records()
        records += [env._accuracy("x", 0.60), env._bench("x-fast", model="x", latency_p95=10, extra={"batch_size": 8}),
                    env._bench("x-small", model="x", peak_memory=1)]
        settings.append(env._setting("x", "x", "x-fast", "x-small"))
        first = env._environment(env._write(tmp_path, records, settings))
        turned = [{**s, "measurements": s["measurements"][::-1]} for s in settings[::-1]]
        second = env._environment(env._write(tmp_path, records[::-1], turned))
        assert first["rankings"] == second["rankings"] and _ranked(first) == ["yolo11s-320", "yolo11n-320"]
        for setting in first["settings"]:
            other = env._setting_out(second, setting["setting_id"])
            assert [(c["metric_id"], c["status"]) for c in setting["constraints"]] == \
                [(c["metric_id"], c["status"]) for c in other["constraints"]]

    @pytest.mark.parametrize("turned", [False, True])
    def test_the_order_of_scaling_runs_does_not_change_which_labels_a_filter_keeps(self, tmp_path: Path, turned: bool) -> None:
        """Only the images past the first 40 hold class 1, so the smallest run alone would take a filter on 0 for none."""
        project = ScalingProject(tmp_path / "project")
        project.names = {0: "obj", 1: "part"}
        split_hash = project.label("0 .5 .5 .2 .2\n")
        for index in range(40, 200):
            (project.root / f"datasets/pool/labels/train/img_{index:04d}.txt").write_text(BOTH_CLASSES)
        for size in SIZES:
            project.add_run(size, split_hash=split_hash, value=power_law(size), evaluator=EVALUATOR)
        entries = project.entries[::-1] if turned else project.entries
        (project.root / "runs.yaml").write_text(yaml.safe_dump({
            "version": 1, "metric_id": "box_map50_95", "epsilon": 0.05, "runs": entries}))
        accuracy = env._accuracy("a", 0.40)
        accuracy["conditions"]["classes"] = "0"
        env._write(project.root, [accuracy, env._bench("a-hw", latency_p95=10, peak_memory=1.0)],
                   [env._setting("a", "a", "a-hw", scaling_runs="runs.yaml")])
        bench = json.loads((project.root / EVALUATIONS_FILE).read_text())
        bench["evaluations"][1]["conditions"]["classes"] = "0"
        (project.root / EVALUATIONS_FILE).write_text(json.dumps(bench))
        ranking = env._environment(project.root)["rankings"]["saturation_point"]
        assert "ranked" not in ranking and "classes" in ranking["reason"]
