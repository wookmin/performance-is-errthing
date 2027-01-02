"""Values of two tasks are never held against each other: an F1 over the images of a classifier and one over the boxes of a detector
count other things, also for one model (PRD 6.3, 9.9.2, 9.9.3, 10.12)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import test_environment_best as env
import test_evaluations as evals
from comparison import Purpose, Status, check_group, compare_conditions, evaluation_of, pair_key
from generate_report import render_markdown

F1 = {"metric_id": "macro_f1", "limit": 0.8}
TASKS = ("detection", "classification", "regression")


def _ranking(root: Path, records: list[dict[str, Any]], settings: list[dict[str, Any]], turned: bool, **deployment: Any) -> dict:
    return env._report(env._write(root, records, settings[::-1] if turned else settings, **deployment))


@pytest.mark.parametrize("turned", [False, True])
class TestADeployment:
    def _setups(self, tasks: dict[str, str]) -> tuple[list[dict], list[dict]]:
        """A more accurate setup a and a setup b, each with an F1 of this task that meets the limit."""
        records, settings = [], []
        for name, accuracy, f1 in (("a", 0.75, 0.9), ("b", 0.6, 0.85)):
            linked = env._accuracy(name, f1, metric_id="macro_f1")
            linked["conditions"]["device"] = env.DEVICE
            records += [env._accuracy(name, accuracy), {**linked, "evaluation_id": f"{name}-f1", "task": tasks.get(name, "detection")}]
            settings.append(env._setting(name, name, f"{name}-f1"))
        return records, settings

    @pytest.mark.parametrize(("tasks", "best"), [
        ({}, ["a"]), ({"a": "classification"}, ["b"]), ({"b": "classification"}, ["a"]),
        ({"a": "classification", "b": "classification"}, None)])
    def test_a_quality_limit_is_not_met_by_a_value_of_another_task(
            self, tmp_path: Path, turned: bool, tasks: dict[str, str], best: list[str] | None) -> None:
        records, settings = self._setups(tasks)
        report = _ranking(tmp_path, records, settings, turned, constraints=[F1])
        environment = report["environment_best"]
        assert environment["rankings"]["measured_accuracy"].get("best") == best
        for setting in environment["settings"]:
            [limit] = setting["constraints"]
            other = setting["setting_id"] in tasks
            assert limit["status"] == ("unmeasured" if other else "pass")
            assert not other or "another task" in limit["reason"] and limit["reason"] in render_markdown(report)

    @pytest.mark.parametrize(("tasks", "best"), [
        (("detection", "detection"), ["b"]), (("classification", "classification"), ["b"]), (("classification", "detection"), None)])
    def test_setups_of_two_tasks_are_not_ranked(
            self, tmp_path: Path, turned: bool, tasks: tuple[str, str], best: list[str] | None) -> None:
        records = [{**env._accuracy(name, value, metric_id="macro_f1"), "task": task}
                   for name, value, task in zip("ab", (0.4, 0.6), tasks)]
        report = _ranking(tmp_path, records, [env._setting(n, n) for n in "ab"], turned, accuracy_metric="macro_f1", constraints=[])
        ranking = report["environment_best"]["rankings"]["measured_accuracy"]
        assert ranking.get("best") == best and (best or "different tasks" in ranking["reason"])

    def test_a_limit_on_speed_does_not_ask_for_the_task(self, tmp_path: Path, turned: bool) -> None:
        """A task says what is scored, and not how long the model takes."""
        records = [env._accuracy("a", 0.4), {**env._bench("a-hw", model="a", latency_p95=45), "task": "classification"}]
        report = _ranking(tmp_path, records, [env._setting("a", "a", "a-hw")], turned,
                          constraints=[{"metric_id": "latency_p95", "limit": 50}])
        assert report["environment_best"]["rankings"]["measured_accuracy"]["best"] == ["a"]


class TestTrainAgainstVal:
    def _records(self, *rows: tuple[str, str, float, str]) -> list[dict[str, Any]]:
        return [evals._record(
            evaluation_id=name, split=split, task=task, training_run="one", step={"unit": "epoch", "value": 5},
            model={"id": "multi", "checkpoint": {"name": "best.pt"}}, metrics=[{"metric_id": "macro_f1", "raw_value": value}],
            dataset={"id": "parts", "split_hash": env.HASH if split == "train" else env.OTHER_HASH})
            for name, split, value, task in rows]

    def _gaps(self, root: Path, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        report = env._report(evals._write(root, records, diagnostics=[{"metric_id": "macro_f1", "train_val_gap": 0.05}]))
        return [d for d in report["evaluations"]["diagnostics"] if d["rule"] == "train_val_gap"]

    @pytest.mark.parametrize(("task", "status"), [("classification", "observed"), ("detection", "not_applied")])
    def test_one_task_is_compared(self, tmp_path: Path, task: str, status: str) -> None:
        [found] = self._gaps(tmp_path, self._records(("t", "train", 0.95, "classification"), ("v", "val", 0.55, task)))
        assert found["status"] == status and (status == "observed" or "different tasks" in found["reason"])

    @pytest.mark.parametrize("turned", [False, True])
    def test_each_train_record_meets_the_val_record_of_its_task(self, tmp_path: Path, turned: bool) -> None:
        records = self._records(("t1", "train", 0.95, "classification"), ("t2", "train", 0.56, "detection"),
                                ("v2", "val", 0.55, "detection"), ("v1", "val", 0.9, "classification"))
        found = self._gaps(tmp_path, records[::-1] if turned else records)
        assert sorted((*d["evaluation_ids"], d["status"]) for d in found) == [("t1", "v1", "not_observed"), ("t2", "v2", "not_observed")]

    @pytest.mark.parametrize("turned", [False, True])
    def test_the_closest_record_is_one_of_its_task(self, tmp_path: Path, turned: bool) -> None:
        train, other, same = self._records(
            ("t", "train", 0.95, "classification"), ("other", "val", 0.55, "detection"), ("same", "val", 0.55, "classification"))
        same["conditions"] = {**same.get("conditions", {}), "input_size": 99}
        [found] = self._gaps(tmp_path, [train, same, other] if turned else [train, other, same])
        assert found["status"] == "not_applied" and found["evaluation_ids"] == ["t", "same"]


class TestThePolicy:
    @pytest.mark.parametrize("purpose", [Purpose.QUALITY_LINK, Purpose.MEASURED_RANK, Purpose.TRAIN_VAL])
    def test_only_one_task_agrees(self, purpose: Purpose) -> None:
        records = {task: evaluation_of({**env._accuracy("a", 0.5), "task": task, "training_run": "one",
                                        "step": {"unit": "epoch", "value": 1},
                                        "model": {"id": "a", "checkpoint": {"name": "best.pt"}}}) for task in TASKS}
        for ours, left in records.items():
            for theirs, right in records.items():
                found = compare_conditions(left, right, purpose=purpose)
                codes = [issue.code for issue in found.issues if issue.field == "task"]
                assert codes == ([] if ours == theirs else ["task_differs"])
                assert (found.status is Status.NOT_COMPARABLE) is (ours != theirs)
                assert (pair_key(left) == pair_key(right)) is (ours == theirs)

    def test_a_group_holds_one(self) -> None:
        ours, theirs = (evaluation_of({**env._accuracy("a", 0.5), "task": task}) for task in TASKS[:2])
        assert check_group([ours, ours, theirs], Purpose.MEASURED_RANK).status is Status.NOT_COMPARABLE
