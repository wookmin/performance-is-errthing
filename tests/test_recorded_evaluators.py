"""The evaluator of a training run is the one recorded for it: the version that the project's files name now may be a later one
(PRD 6.4, 8.4.3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import test_environment_best as env
import yaml
from common import ConfigError, schema_errors
from conftest import ProjectSpec, build_project
from generate_report import render_markdown
from test_saturation import _project, _report

RUN = "runs/detect/train/results.csv"


def _evaluator(version: str, package: str = "ultralytics") -> dict[str, str]:
    return {"package": package, "version": version}


def _write(root: Path, baseline: str = "8.3.40", args: dict[str, Any] | None = None, **record: Any) -> None:
    """The run with this record, and a baseline of that release."""
    evaluation = {"evaluator": _evaluator(baseline), "imgsz": 640, "split_hash": env.HASH}
    (root / "inspector.yaml").write_text(json.dumps({
        "version": 1, "training_runs": [{"results": RUN, "split_hash": env.HASH, **record}],
        "baselines": [{"metric_id": "box_map50_95", "value": 0.3, "source": "paper", "evaluation": evaluation}]}))
    if args:
        path = (root / RUN).with_name("args.yaml")
        path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), **args}))


def _pin(root: Path, version: str | None) -> None:
    (root / "uv.lock").unlink(missing_ok=True)
    if version:
        (root / "requirements.txt").write_text(f"ultralytics=={version}\n")


def _accuracy(root: Path) -> dict[str, Any]:
    return next(m for m in env._report(root)["metrics"] if m["metric_id"] == "box_map50_95")


class TestTheVersionARunWasEvaluatedWith:
    @pytest.mark.parametrize("pinned", ["8.3.40", "8.4.0", None])
    def test_it_is_the_recorded_one_whatever_the_project_pins_now(self, tmp_path: Path, pinned: str | None) -> None:
        root = build_project(tmp_path, ProjectSpec())
        _pin(root, pinned)
        _write(root, evaluator=_evaluator("8.3.40"))
        metric = _accuracy(root)
        assert (metric["comparability"], metric["gap_pp"]) == ("SAME_CONDITIONS", 52.0)
        assert metric["provenance"]["evaluator"] == {**_evaluator("8.3.40"), "version_source": "USER_SPECIFIED"}

    @pytest.mark.parametrize("pinned", ["8.3.40", "8.4.0", None])
    def test_it_is_not_known_without_a_record(self, tmp_path: Path, pinned: str | None) -> None:
        root = build_project(tmp_path, ProjectSpec())
        _pin(root, pinned)
        _write(root, baseline=pinned or "8.3.40")
        metric = _accuracy(root)
        assert (metric["comparability"], metric["gap_pp"]) == ("PARTIAL", None)
        assert "evaluator" in metric["reason"] and "training_runs" in metric["reason"]
        assert metric["provenance"]["evaluator"] == {"package": "ultralytics", "version": None, "version_source": "UNKNOWN"}

    def test_the_advice_is_about_the_record_and_not_the_baseline(self, tmp_path: Path) -> None:
        root = build_project(tmp_path, ProjectSpec())
        _write(root)
        [notice] = [o for o in env._report(root)["observations"] if o["id"] == "baseline_partial_box_map50_95"]
        assert "evaluator" in notice["verification"] and "training_runs" in notice["verification"]
        assert "measure the baseline" not in notice["verification"] and len(notice["possible_causes"]) == 1

    def test_another_recorded_version_differs(self, tmp_path: Path) -> None:
        root = build_project(tmp_path, ProjectSpec())
        _write(root, evaluator=_evaluator("8.4.0"))
        metric = _accuracy(root)
        assert metric["comparability"] == "PARTIAL" and "8.4.0 vs 8.3.40" in metric["reason"]

    @pytest.mark.parametrize(("recorded", "split"), [
        (_evaluator("8.3.40"), "val"), (_evaluator("8.4.200"), "test"), (_evaluator("8.4.200", "fork"), None), (None, None)])
    def test_it_decides_which_split_the_run_was_validated_on(
            self, tmp_path: Path, recorded: dict[str, str] | None, split: str | None) -> None:
        """Training uses split only since 8.4.159 of Ultralytics. The versions of another package say nothing of it."""
        root = build_project(tmp_path, ProjectSpec())
        _pin(root, "8.4.226")
        _write(root, args={"split": "test"}, **({"evaluator": recorded} if recorded else {}))
        assert _accuracy(root)["provenance"]["target"].get("split") == split

    @pytest.mark.parametrize("version", ["8.4", ">=8.3.0", ""])
    def test_only_an_exact_version_can_be_recorded(self, tmp_path: Path, version: str) -> None:
        root = build_project(tmp_path, ProjectSpec())
        _write(root, evaluator=_evaluator(version))
        with pytest.raises(ConfigError, match="training_runs"):
            env._report(root)


class TestWhatToRecord:
    """The report names the version of the project's files now, which is the run's only right after its training."""

    def test_the_framework_section_gives_it(self, tmp_path: Path) -> None:
        root = build_project(tmp_path, ProjectSpec())
        report = env._report(root)
        assert report["framework"]["evaluator"] == _evaluator("8.3.40")
        line = next(row for row in render_markdown(report).splitlines() if row.startswith("Framework:"))
        assert "ultralytics 8.3.40" in line and "after its training" in line

    def test_it_gives_none_when_the_files_name_none(self, tmp_path: Path) -> None:
        root = build_project(tmp_path, ProjectSpec())
        _pin(root, None)
        report = env._report(root)
        assert "evaluator" not in report["framework"] and schema_errors("report.schema.json", report) == []
        assert "evaluator" not in next(row for row in render_markdown(report).splitlines() if row.startswith("Framework:"))


    def test_what_the_guide_says_to_copy_can_be_copied_as_it_is(self, tmp_path: Path) -> None:
        """Into inspector.yaml and scaling_runs.yaml."""
        root = build_project(tmp_path, ProjectSpec())
        args = (root / RUN).with_name("args.yaml")
        args.write_text(yaml.safe_dump({**yaml.safe_load(args.read_text()), "pretrained": False, "lr0": 0.01}))
        report = env._report(root)
        framework, data = report["framework"], report["data_profile"]
        entry = {"results": framework["source"], "evaluator": framework["evaluator"], "results_hash": framework["results_hash"],
                 "split_hash": data["val_split_hash"]}
        evaluation = {"evaluator": framework["evaluator"], "imgsz": 640, "split_hash": data["val_split_hash"]}
        (root / "inspector.yaml").write_text(json.dumps({
            "version": 1, "training_runs": [{**entry, "unnamed_classes": data["val_unnamed_classes"]}],
            "baselines": [{"metric_id": "box_map50_95", "value": 0.3, "source": "paper", "evaluation": evaluation}]}))
        (root / "scaling_runs.yaml").write_text(json.dumps({"version": 1, "metric_id": "box_map50_95", "runs": [entry]}))
        metric = _accuracy(root)
        assert (metric["comparability"], metric["gap_pp"]) == ("SAME_CONDITIONS", 52.0)
        [curve] = [m for m in env._report(root)["metrics"] if m["metric_id"] == "data_sufficiency"]
        assert curve["reason"].startswith("insufficient_scales")


class TestTheSaturationBar:
    @pytest.mark.parametrize(("recorded", "placed"), [(True, True), (False, False)])
    def test_the_run_is_placed_only_by_its_own_record(self, tmp_path: Path, recorded: bool, placed: bool) -> None:
        project = _project(tmp_path)
        config = yaml.safe_load((project.root / "inspector.yaml").read_text())
        entry = {name: value for name, value in config["training_runs"][0].items() if name != "evaluator"}
        config["training_runs"] = [{**entry, **({"evaluator": project.entries[0]["evaluator"]} if recorded else {})}]
        (project.root / "inspector.yaml").write_text(yaml.safe_dump(config))
        bar = _report(project)["progress"]["saturation"]
        assert (bar["observed"] is not None) is placed
        assert placed or "evaluator" in bar["observed_unavailable"] and "training_runs" in bar["observed_unavailable"]
