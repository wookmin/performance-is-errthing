"""Records of one run that do not agree, wherever in the project they stand (PRD 8.4.3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import test_environment_best as env
import yaml
from common import ConfigError
from conftest import ProjectSpec, build_project
from run_records import results_hash
from test_analyze_scaling import EVALUATOR
from test_comparison_paths import BOX, _Pool, _sufficiency
from test_recorded_runs import (
    LINK,
    NAMED,
    RUN,
    _accuracy,
    _baseline,
    _coco,
    _entry,
    _given,
    _notices,
    _record,
    _trained_again,
)
from test_saturation import _report

LATER = {"evaluator": {"package": "ultralytics", "version": "8.4.0"}}


def _list(root: Path, where: str, *entries: dict[str, Any]) -> None:
    """These entries as a scaling runs file: that of the project, or of a deployment setting."""
    runs = [{"evaluator": NAMED["evaluator"], **entry} for entry in entries]
    listed = yaml.safe_dump({"version": 1, "metric_id": "box_map50_95", "epsilon": 0.01, "runs": runs})
    if where == "a setting":
        (root / "a.yaml").write_text(listed)
        env._write(root, [env._accuracy("a", 0.5)], [env._setting("a", "a", scaling_runs="a.yaml")], constraints=[])
    else:
        (root / "scaling_runs.yaml").write_text(listed)


def _curve_reason(report: dict[str, Any], where: str) -> str:
    if where == "a setting":
        return report["environment_best"]["settings"][0]["saturation"]["reason"]
    return _sufficiency(report)["reason"]


class TestTrainingRunsAndAScalingRunsFile:
    @pytest.mark.parametrize("where", ["scaling_runs.yaml", "a setting"])
    @pytest.mark.parametrize("ours", [False, True])
    @pytest.mark.parametrize("theirs", [False, True])
    @pytest.mark.parametrize("changed", [{"split_hash": env.OTHER_HASH}, LATER])
    def test_no_comparison_takes_either_side(self, tmp_path: Path, where: str, ours: bool, theirs: bool, changed: dict) -> None:
        """Whether or not an entry has the hash of the run's results: a run has one split and one evaluator."""
        root = build_project(tmp_path, ProjectSpec())
        hashed = {"results_hash": results_hash(root / RUN)}
        entry = _entry(RUN, **(hashed if ours else {}))
        _record(root, [_entry(None), entry], baselines=[_baseline(env.HASH)])
        _list(root, where, {**entry, **(hashed if theirs else {})})
        assert _accuracy(root)["comparability"] == "SAME_CONDITIONS" and not _notices(root, "recorded_run_contradicted")
        _list(root, where, {"results": RUN, "split_hash": env.HASH, **(hashed if theirs else {}), **changed})
        metric = _accuracy(root)
        assert (metric["comparability"], metric["gap_pp"]) == ("PARTIAL", None) and _given(root) is None
        [notice] = _notices(root, "recorded_run_contradicted")
        assert "training_runs/1." in notice["fact"] and RUN not in str(notice)
        reason = _curve_reason(env._report(root), where)
        assert reason.startswith("incomparable_runs") and "more than one split_hash or evaluator" in reason and RUN in reason

    def test_a_version_may_be_written_in_two_ways_or_left_out(self, tmp_path: Path) -> None:
        root = build_project(tmp_path, ProjectSpec())
        _list(root, "scaling_runs.yaml", {"results": RUN, "split_hash": env.HASH,
                                          "evaluator": {"package": "ultralytics", "version": "8.3.40.0"}})
        _record(root, [_entry(RUN)])
        assert _given(root) == env.HASH
        _record(root, [{"results": RUN, "split_hash": env.HASH}])
        assert _given(root) == env.HASH and not _notices(root, "recorded_run_contradicted")

    def test_an_entry_of_another_run_contradicts_nothing(self, tmp_path: Path) -> None:
        """One with the hash of other results, or through a link that may have been moved."""
        root = build_project(tmp_path, ProjectSpec())
        (root / LINK).parent.symlink_to((root / RUN).parent, target_is_directory=True)
        _record(root, [_entry(RUN, results_hash=results_hash(root / RUN))], run=RUN)
        for other in ({"results": RUN, "results_hash": env.HASH}, {"results": LINK}, {"results": "runs/gone/results.csv"}):
            _list(root, "scaling_runs.yaml", {"split_hash": env.OTHER_HASH, **other})
            assert _given(root) == env.HASH and not _notices(root, "recorded_run_contradicted")


class TestTwoScalingRunsFiles:
    def _statuses(self, project: _Pool, **changed: Any) -> tuple[set[str], str]:
        """The verdicts on a curve of the project and on that of a setting, which lists one of its runs otherwise."""
        project.write_config(epsilon=0.01)
        others = [*project.entries[:3], {**project.entries[3], **changed}, *project.entries[4:]]
        _list(project.root, "a setting", *others)
        report = _report(project)
        main, other = _sufficiency(report), report["environment_best"]["settings"][0]["saturation"]
        return {main["status"], other["status"]}, main["reason"] or ""

    @pytest.mark.parametrize("hashed", [False, True])
    @pytest.mark.parametrize("changed", [{"split_hash": env.OTHER_HASH}, LATER])
    def test_neither_curve_takes_a_run_they_disagree_on(self, tmp_path: Path, changed: dict, hashed: bool) -> None:
        project = _Pool(tmp_path, BOX)
        project.add_repeats(project.split("part", "cup")["split_hash"])
        run = project.entries[3]["results"]
        assert self._statuses(project)[0] == {"ESTIMATED"}
        statuses, reason = self._statuses(project, **changed, **({"results_hash": results_hash(tmp_path / run)} if hashed else {}))
        assert statuses == {"UNKNOWN"} and run in reason and "more than one split_hash or evaluator" in reason


class TestAnEntryOfAnEarlierRunInACurve:
    """Without a hash, it may say with which release the earlier run was evaluated."""

    @pytest.mark.parametrize(("now", "status", "said"), [
        ({"evaluator": EVALUATOR}, "ESTIMATED", ""), ({}, "UNKNOWN", "records no evaluator"),
        (LATER, "UNKNOWN", "another split_hash or evaluator"),
        ({"evaluator": EVALUATOR, "split_hash": env.OTHER_HASH}, "UNKNOWN", "another split_hash or evaluator")])
    def test_it_counts_as_far_as_the_record_of_the_run_there_now_agrees(
            self, tmp_path: Path, now: dict[str, Any], status: str, said: str) -> None:
        project = _Pool(tmp_path, BOX)
        project.add_repeats(project.split("part", "cup")["split_hash"])
        last = project.entries[-1]
        recorded = {"results": last["results"], "split_hash": last["split_hash"]}
        earlier = {**recorded, "results_hash": results_hash(tmp_path / last["results"])}
        _trained_again((tmp_path / last["results"]).parent)
        project.record([earlier, {**recorded, "results_hash": results_hash(tmp_path / last["results"]), **now}])
        project.write_config(epsilon=0.01)
        report = _report(project)
        found = _sufficiency(report)
        assert found["status"] == status and said in (found["reason"] or "")
        if status == "UNKNOWN":
            [needed] = next(u["required_inputs"] for u in report["uncomputed"] if u["metric_id"] == "data_sufficiency")
            assert "evaluator" in needed and "split_hash" in needed


    def test_one_with_the_hash_of_the_earlier_run_never_counts(self, tmp_path: Path) -> None:
        """However much it agrees with the record of the run there now."""
        project = _Pool(tmp_path, BOX)
        project.add_repeats(project.split("part", "cup")["split_hash"])
        last = project.entries[-1]
        last["results_hash"] = results_hash(tmp_path / last["results"])
        _trained_again((tmp_path / last["results"]).parent)
        project.record([{**last, "results_hash": results_hash(tmp_path / last["results"])}])
        project.write_config(epsilon=0.01)
        found = _sufficiency(_report(project))
        assert found["status"] == "UNKNOWN" and "scaling_runs.yaml records another results_hash" in found["reason"]


class TestTwoEntriesOfTrainingRuns:
    """They must agree only when both are, or may be, the record of one run."""

    @pytest.mark.parametrize("hashed", [False, True])
    def test_one_with_the_hash_of_the_coco_files_is_the_record_of_none(self, tmp_path: Path, hashed: bool) -> None:
        root = build_project(tmp_path, ProjectSpec())
        coco, fields = _coco(root), {"results_hash": results_hash(root / RUN)} if hashed else {}
        _record(root, [], **coco)
        profiled = env._report(root)["data_profile"]["val_split_hash"]
        _record(root, [_entry(RUN, profiled, **fields), _entry(RUN, **fields)], **coco)
        assert _given(root) == env.HASH
        assert "training_runs/0." in _notices(root, "recorded_split_is_coco")[0]["fact"]

    @pytest.mark.parametrize("where", ["scaling_runs.yaml", "a setting"])
    def test_those_of_a_folder_that_held_another_run_are_the_record_of_none(self, tmp_path: Path, where: str) -> None:
        root = build_project(tmp_path, ProjectSpec())
        _list(root, where, _entry(RUN, results_hash=results_hash(root / RUN)))
        _trained_again((root / RUN).parent)
        _record(root, [_entry(RUN), _entry(RUN, env.OTHER_HASH)])
        assert _given(root) is None
        assert "training_runs/0, training_runs/1" in _notices(root, "recorded_run_replaced")[0]["fact"]

    @pytest.mark.parametrize("changed", [{"split_hash": env.OTHER_HASH}, {"unnamed_classes": "none"}, LATER])
    def test_two_records_of_the_run_must(self, tmp_path: Path, changed: dict[str, Any]) -> None:
        root = build_project(tmp_path, ProjectSpec())
        _record(root, [_entry(RUN), {**_entry(RUN), **changed}])
        with pytest.raises(ConfigError, match="training_runs/1"):
            env._report(root)
        same = {"evaluator": {"package": "ultralytics", "version": "8.3.40.0"}}
        _record(root, [_entry(RUN), {**_entry(RUN), **same}])
        assert _given(root) == env.HASH
