from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import ClassVar

import pytest
import yaml
from analyze_dataset import analyze_dataset
from analyze_training import (
    accuracy_metrics,
    convergence_metric,
    read_results_csv,
    runtime_compatibility_metric,
    throughput_metric,
)
from conftest import FakeRunner, rising_curve
from detection_rules import detection_observations
from run_inspection import inspect_project
from scan_project import scan_project

SPLIT_HASH = "sha256:" + "a" * 64
EVALUATOR = {"package": "ultralytics", "version": "8.3.40", "version_source": "USER_SPECIFIED"}


def _accuracy(root: Path, primary: str = "box_map50_95", baselines: list | None = None, split_hash: str | None = SPLIT_HASH,
              **record: object):
    """The accuracy of a run recorded right after its training, when the project's files name the version it was trained with."""
    scan = scan_project(root)
    rows = read_results_csv(scan.run.results_csv)
    version = scan.evaluator["version"]
    evaluator = {"evaluator": {"package": "ultralytics", "version": version}} if version else {}
    recorded = {"split_hash": split_hash, **evaluator, **record} if split_hash else None
    val_split = analyze_dataset(root, root / "data.yaml").val_split
    val_split = val_split and val_split._replace(split_hash=SPLIT_HASH)
    return {m["metric_id"]: m for m in accuracy_metrics(scan, rows, primary, recorded, baselines or [], val_split)}


def _baseline(**evaluation: object) -> dict:
    base = {"evaluator": {"package": "ultralytics", "version": "8.3.40"}, "imgsz": 640, "split_hash": SPLIT_HASH}
    return {"metric_id": "box_map50_95", "value": 0.852, "source": "paper", "evaluation": {**base, **evaluation}}


class TestResultsCsv:
    def test_strips_padded_headers(self, make_project) -> None:
        rows = read_results_csv(scan_project(make_project()).run.results_csv)
        assert len(rows) == 30
        assert rows[0]["metrics/mAP50-95(B)"] == pytest.approx(0.30)

    def test_corrupted_csv_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "results.csv"
        path.write_text("epoch,metrics/mAP50-95(B)\n1,abc\n")
        with pytest.raises(ValueError):
            read_results_csv(path)

    def test_a_field_over_the_csv_limit_raises_value_error(self, tmp_path: Path) -> None:
        path = tmp_path / "results.csv"
        path.write_text("epoch,log\n1," + "x" * (csv.field_size_limit() + 1) + "\n")
        with pytest.raises(ValueError, match="not a readable CSV"):
            read_results_csv(path)

    @pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                        reason="permissions are not enforced")
    def test_an_unreadable_file_raises_value_error(self, tmp_path: Path) -> None:
        path = tmp_path / "results.csv"
        path.write_text("epoch,metrics/mAP50-95(B)\n1,0.5\n")
        path.chmod(0)
        try:
            with pytest.raises(ValueError, match="could not be read"):
                read_results_csv(path)
        finally:
            path.chmod(0o600)

    def test_empty_csv_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "results.csv"
        path.write_text("")
        with pytest.raises(ValueError):
            read_results_csv(path)


class TestAccuracy:
    def test_reports_best_epoch_of_primary_metric(self, make_project) -> None:
        metric = _accuracy(make_project())["box_map50_95"]
        assert metric["status"] == "MEASURED"
        assert metric["value"] == pytest.approx(0.82)
        assert metric["provenance"]["method"] == "best_epoch"
        assert metric["provenance"]["conditions"]["epoch"] == 14
        assert metric["provenance"]["conditions"]["imgsz"] == 640
        assert metric["provenance"]["target"] == {
            "model": "yolov8s.pt", "dataset": "data.yaml", "split": "val", "split_hash": SPLIT_HASH,
            "split_hash_source": "USER_SPECIFIED",
        }
        assert metric["provenance"]["evaluator"] == EVALUATOR

    def test_secondary_metric_taken_at_primary_best_epoch(self, make_project) -> None:
        metric = _accuracy(make_project())["box_map50"]
        assert metric["provenance"]["conditions"]["epoch"] == 14
        assert metric["value"] == pytest.approx(0.95)

    def test_missing_primary_column_is_unknown_without_substitution(self, make_project) -> None:
        metrics = _accuracy(make_project(include_map50_95_column=False))
        assert metrics["box_map50_95"]["status"] == "UNKNOWN"
        assert "metrics/mAP50-95(B)" in metrics["box_map50_95"]["reason"]
        assert metrics["box_map50"]["status"] == "UNKNOWN"

    def test_primary_override(self, make_project) -> None:
        metrics = _accuracy(make_project(include_map50_95_column=False), primary="box_map50")
        assert metrics["box_map50"]["status"] == "MEASURED"
        assert metrics["box_map50_95"]["status"] == "UNKNOWN"

    def test_no_baseline_means_no_comparison(self, make_project) -> None:
        metric = _accuracy(make_project())["box_map50_95"]
        assert (metric["comparability"], metric["baseline"], metric["gap_pp"]) == ("N/A", None, None)


class TestBaselineComparison:
    def test_same_conditions_produce_gap(self, make_project) -> None:
        metric = _accuracy(make_project(), baselines=[_baseline()])["box_map50_95"]
        assert metric["comparability"] == "SAME_CONDITIONS"
        assert metric["gap_pp"] == pytest.approx(-3.2)
        assert metric["baseline"]["evaluation"]["evaluator"]["version_source"] == "USER_SPECIFIED"

    def test_different_evaluator_version_is_partial(self, make_project) -> None:
        baseline = _baseline(evaluator={"package": "ultralytics", "version": "8.0.0"})
        metric = _accuracy(make_project(), baselines=[baseline])["box_map50_95"]
        assert metric["comparability"] == "PARTIAL"
        assert metric["gap_pp"] is None
        assert "evaluator" in metric["reason"]

    @pytest.mark.parametrize(("imgsz", "baseline", "recorded"), [
        (620, 640, 620), (640, 620, 640), (620, 610, 620), ([640, 640], 640, 640), ([480, 620], 640, 620)])
    def test_sizes_that_training_turns_into_the_same_one_are_compared(self, make_project, imgsz: object, baseline: int,
                                                                      recorded: int) -> None:
        """Ultralytics takes the largest of a list and raises it to a multiple of 32; args.yaml keeps what was asked."""
        metric = _accuracy(_with_args(make_project(), imgsz=imgsz), baselines=[_baseline(imgsz=baseline)])["box_map50_95"]
        assert (metric["comparability"], metric["gap_pp"]) == ("SAME_CONDITIONS", pytest.approx(-3.2))
        assert metric["provenance"]["conditions"]["imgsz"] == recorded

    @pytest.mark.parametrize(("imgsz", "comparability"), [(608, "NOT_COMPARABLE"), (641, "NOT_COMPARABLE"),
                                                          ("large", "PARTIAL"), (True, "PARTIAL")])
    def test_a_size_trained_as_another_or_unreadable_is_not_compared(self, make_project, imgsz: object,
                                                                     comparability: str) -> None:
        metric = _accuracy(_with_args(make_project(), imgsz=imgsz), baselines=[_baseline()])["box_map50_95"]
        assert (metric["comparability"], metric["gap_pp"]) == (comparability, None)
        assert "imgsz" in metric["reason"]

    def test_different_imgsz_is_not_comparable(self, make_project) -> None:
        metric = _accuracy(make_project(), baselines=[_baseline(imgsz=320)])["box_map50_95"]
        assert metric["comparability"] == "NOT_COMPARABLE"
        assert metric["gap_pp"] is None

    def test_different_split_is_not_comparable(self, make_project) -> None:
        metric = _accuracy(make_project(), baselines=[_baseline(split_hash="sha256:" + "b" * 64)])["box_map50_95"]
        assert metric["comparability"] == "NOT_COMPARABLE"

    def test_missing_split_hash_is_partial(self, make_project) -> None:
        baseline = _baseline()
        del baseline["evaluation"]["split_hash"]
        metric = _accuracy(make_project(), baselines=[baseline])["box_map50_95"]
        assert metric["comparability"] == "PARTIAL"

    @pytest.mark.parametrize("fraction", [[1.0, 0.1], [0.5, 50], [1.0, 0.1, 1.0]])
    def test_a_run_validated_on_part_of_its_split_is_partial(self, make_project, fraction: list) -> None:
        metric = _accuracy(_with_args(make_project(), fraction=fraction), baselines=[_baseline()])["box_map50_95"]
        assert (metric["comparability"], metric["gap_pp"]) == ("PARTIAL", None)
        assert "part of its evaluation split" in metric["reason"]

    @pytest.mark.parametrize("args", [
        {"fraction": 0.5}, {"fraction": 50}, {"fraction": [0.5]}, {"fraction": [0.5, 1.0]}, {"fraction": [0.5, 1, 0.0]},
        {"split": "val"}])
    def test_a_fraction_that_keeps_every_validation_image_is_compared(self, make_project, args: dict) -> None:
        metric = _accuracy(_with_args(make_project(), **args), baselines=[_baseline()])["box_map50_95"]
        assert metric["comparability"] == "SAME_CONDITIONS"

    @pytest.mark.parametrize(("split", "shown"), [("test", "test"), ("train", "train"), ("minival", None)])
    def test_a_run_validated_on_another_split_is_labelled_and_partial(self, make_project, split: str,
                                                                      shown: str | None) -> None:
        root = _with_version(_with_args(make_project(), split=split), "8.4.226")
        baseline = _baseline(evaluator={"package": "ultralytics", "version": "8.4.226"})
        metric = _accuracy(root, baselines=[baseline])["box_map50_95"]
        assert metric["provenance"]["target"].get("split") == shown
        assert (metric["comparability"], metric["gap_pp"]) == ("PARTIAL", None)
        assert "the run was validated on a split other than val" in metric["reason"]

    @pytest.mark.parametrize(("args", "evaluation", "words"), [
        ({"classes": [0]}, {}, "evaluated classes differ (0 vs all, as a baseline without classes is taken)"),
        ({"classes": 0}, {"classes": [1]}, "evaluated classes differ (0 vs 1)"),
        ({}, {"classes": [0]}, "evaluated classes differ (all vs 0)"),
        ({"single_cls": True}, {}, "single_cls differs (true vs false, as a baseline without single_cls is taken)"),
        ({}, {"single_cls": True}, "single_cls differs (false vs true)")])
    def test_a_run_evaluated_on_other_classes_is_not_comparable(self, make_project, args: dict, evaluation: dict,
                                                                words: str) -> None:
        root = make_project()
        _with_args(root, **args)
        baseline = _baseline(unnamed_classes="none", **evaluation)
        metric = _accuracy(root, baselines=[baseline], unnamed_classes="none")["box_map50_95"]
        assert (metric["comparability"], metric["gap_pp"]) == ("NOT_COMPARABLE", None)
        assert words in metric["reason"]

    @pytest.mark.parametrize(("args", "evaluation", "words"), [
        ({"classes": [0]}, {}, "0 vs all"), ({}, {"classes": [0]}, "all vs 0")])
    def test_a_filter_is_open_when_only_the_files_as_they_are_now_tell_the_labels(self, make_project, args: dict,
                                                                                  evaluation: dict, words: str) -> None:
        """Without unnamed_classes the images with class 1 may have been left out, and then 0 was every class."""
        metric = _accuracy(_with_args(make_project(), **args), baselines=[_baseline(**evaluation)])["box_map50_95"]
        assert (metric["comparability"], metric["gap_pp"]) == ("PARTIAL", None)
        assert f"whether the evaluated classes differ is not known ({words})" in metric["reason"]

    @pytest.mark.parametrize(("args", "evaluation"), [
        ({"classes": [1, 0, 1]}, {"classes": [0, 1]}), ({"classes": None, "single_cls": False}, {}),
        ({"single_cls": True}, {"single_cls": True}), ({"classes": [1]}, {"classes": [1.0]}),
        ({"classes": 1.0}, {"classes": [1]}), ({"single_cls": None}, {})])
    def test_the_same_classes_are_comparable(self, make_project, args: dict, evaluation: dict) -> None:
        root = make_project()
        _with_args(root, **args)
        assert _accuracy(root, baselines=[_baseline(**evaluation)])["box_map50_95"]["comparability"] == "SAME_CONDITIONS"

    @pytest.mark.parametrize(("args", "evaluation"), [
        ({"classes": [0, 1]}, {}), ({}, {"classes": [0, 1]}), ({"classes": [1, 0]}, {"classes": [0, 1, 2]})])
    @pytest.mark.parametrize("recorded", [{"unnamed_classes": "none"}, {}])
    def test_a_filter_that_keeps_every_class_is_none(self, make_project, args: dict, evaluation: dict,
                                                     recorded: dict) -> None:
        """Whichever images were left out, no label of the rest was filtered. The report still gives the filter as it was set."""
        baseline = _baseline(**recorded, **evaluation)
        metric = _accuracy(_with_args(make_project(), **args), baselines=[baseline], **recorded)["box_map50_95"]
        assert metric["comparability"] == "SAME_CONDITIONS", metric["reason"]
        assert metric["provenance"]["conditions"].get("classes") == (sorted(args["classes"]) if args else None)

    @pytest.mark.parametrize(("args", "evaluation"), [({"classes": [0, 1]}, {}), ({}, {"classes": [0]})])
    def test_a_filter_on_a_dataset_that_is_not_read_leaves_the_comparison_open(self, make_project, args: dict,
                                                                               evaluation: dict) -> None:
        root = _with_args(make_project(), **args)
        (root / "data.yaml").write_text("[")
        metric = _accuracy(root, baselines=[_baseline(**evaluation)])["box_map50_95"]
        assert (metric["comparability"], metric["gap_pp"]) == ("PARTIAL", None)
        assert "which classes its labels hold is not known" in metric["reason"]

    def test_filters_that_name_other_classes_differ_without_the_dataset(self, make_project) -> None:
        root = _with_args(make_project(), classes=[0])
        (root / "data.yaml").write_text("[")
        assert _accuracy(root, baselines=[_baseline(classes=[1])])["box_map50_95"]["comparability"] == "NOT_COMPARABLE"

    @pytest.mark.parametrize("version", ["8.3.40.0", "8.3.040"])
    def test_one_evaluator_version_written_in_two_ways_is_compared(self, make_project, version: str) -> None:
        baseline = _baseline(evaluator={"package": "ultralytics", "version": version})
        assert _accuracy(make_project(), baselines=[baseline])["box_map50_95"]["comparability"] == "SAME_CONDITIONS"

    def test_files_that_name_several_versions_now_do_not_matter_to_a_recorded_run(self, make_project) -> None:
        root = make_project()
        (root / "requirements.txt").write_text("ultralytics==8.4.226\n")
        recorded = {"evaluator": {"package": "ultralytics", "version": "8.3.40"}}
        assert _accuracy(root, baselines=[_baseline()], **recorded)["box_map50_95"]["comparability"] == "SAME_CONDITIONS"
        metric = _accuracy(root, baselines=[_baseline()])["box_map50_95"]
        assert metric["comparability"] == "PARTIAL" and "evaluator version of the run is not recorded" in metric["reason"]

    @pytest.mark.parametrize("classes", [["person"], [], [-1], [0, -1], [0.5], [True], "0,1", {"0": 1}])
    def test_classes_that_are_not_ids_leave_the_comparison_open(self, make_project, classes: object) -> None:
        root = make_project()
        _with_args(root, classes=classes)
        metric = _accuracy(root, baselines=[_baseline()])["box_map50_95"]
        assert metric["comparability"] == "PARTIAL" and "class ids" in metric["reason"]
        assert "person" not in metric["reason"]

    @pytest.mark.parametrize("value", [1, 0, "true", "false", [True]])
    def test_a_single_cls_that_is_not_true_or_false_leaves_the_comparison_open(self, make_project, value: object) -> None:
        metric = _accuracy(_with_args(make_project(), single_cls=value), baselines=[_baseline()])["box_map50_95"]
        assert (metric["comparability"], metric["gap_pp"]) == ("PARTIAL", None)
        assert "single_cls in args.yaml is not true or false" in metric["reason"]

    def test_a_version_that_trained_without_split_was_validated_on_val(self, make_project) -> None:
        metric = _accuracy(_with_args(make_project(), split="test"), baselines=[_baseline()])["box_map50_95"]
        assert metric["provenance"]["target"]["split"] == "val"
        assert (metric["comparability"], metric["gap_pp"]) == ("SAME_CONDITIONS", pytest.approx(-3.2))

    def test_split_is_not_settled_for_an_unknown_version(self, make_project) -> None:
        root = _with_args(make_project(lockfile=None), split="test")
        metric = _accuracy(root, baselines=[_baseline()])["box_map50_95"]
        assert "split" not in metric["provenance"]["target"]
        assert "may have been validated on a split other than val" in metric["reason"]

    def test_an_unrecorded_evaluator_is_partial(self, make_project) -> None:
        metric = _accuracy(make_project(lockfile=None), baselines=[_baseline()])["box_map50_95"]
        assert metric["comparability"] == "PARTIAL"
        assert metric["gap_pp"] is None

    def test_baseline_for_other_metric_is_ignored(self, make_project) -> None:
        baseline = {**_baseline(), "metric_id": "box_map50"}
        metric = _accuracy(make_project(), baselines=[baseline])["box_map50_95"]
        assert metric["comparability"] == "N/A"


def _with_task(root: Path, task: str | None) -> Path:
    args_yaml = root / "runs" / "detect" / "train" / "args.yaml"
    args = {k: v for k, v in yaml.safe_load(args_yaml.read_text()).items() if k != "task"}
    args_yaml.write_text(yaml.safe_dump({**args, "task": task} if task else args))
    return root


def _with_args(root: Path, **values: object) -> Path:
    args_yaml = root / "runs" / "detect" / "train" / "args.yaml"
    args_yaml.write_text(yaml.safe_dump({**yaml.safe_load(args_yaml.read_text()), **values}))
    return root


def _with_version(root: Path, version: str) -> Path:
    lock = root / "uv.lock"
    lock.write_text(lock.read_text().replace("8.3.40", version))
    return root


def _with_column(root: Path, column: str) -> Path:
    results = root / "runs" / "detect" / "train" / "results.csv"
    lines = results.read_text().splitlines()
    results.write_text("\n".join([lines[0] + f",{column}", *(line + ",0.1" for line in lines[1:])]) + "\n")
    return root


class TestBoxType:
    """Oriented boxes (obb) and axis-aligned boxes (detect, segment, pose) are scored differently, so a gap needs the
    same kind."""

    def test_an_obb_run_is_not_compared_with_an_axis_aligned_baseline(self, make_project) -> None:
        metric = _accuracy(_with_task(make_project(), "obb"), baselines=[_baseline()])["box_map50_95"]
        assert metric["provenance"]["conditions"]["box_type"] == "oriented"
        assert (metric["comparability"], metric["gap_pp"]) == ("NOT_COMPARABLE", None)
        assert "box type differs (oriented vs axis_aligned" in metric["reason"]

    def test_an_obb_run_is_compared_with_an_oriented_baseline(self, make_project) -> None:
        baselines = [_baseline(box_type="oriented")]
        metric = _accuracy(_with_task(make_project(), "obb"), baselines=baselines)["box_map50_95"]
        assert metric["comparability"] == "SAME_CONDITIONS"
        assert metric["baseline"]["evaluation"]["box_type"] == "oriented"

    def test_a_detect_run_is_not_compared_with_an_oriented_baseline(self, make_project) -> None:
        metric = _accuracy(make_project(), baselines=[_baseline(box_type="oriented")])["box_map50_95"]
        assert metric["provenance"]["conditions"]["box_type"] == "axis_aligned"
        assert metric["comparability"] == "NOT_COMPARABLE"

    def test_a_run_whose_task_is_unknown_is_partial(self, make_project) -> None:
        metric = _accuracy(_with_task(make_project(), None), baselines=[_baseline()])["box_map50_95"]
        assert "box_type" not in metric["provenance"]["conditions"]
        assert metric["comparability"] == "PARTIAL"
        assert "box type is unknown" in metric["reason"]

    @pytest.mark.parametrize(("column", "box_type"), [("val/angle_loss", "oriented"),
                                                     ("metrics/mAP50-95(M)", "axis_aligned")])
    def test_without_a_task_the_box_type_comes_from_a_column_only_one_task_logs(self, make_project, column,
                                                                               box_type) -> None:
        root = _with_column(_with_task(make_project(), None), column)
        assert _accuracy(root)["box_map50_95"]["provenance"]["conditions"]["box_type"] == box_type

    @pytest.mark.parametrize(("task", "column"), [("detect", "val/angle_loss"), ("obb", "metrics/mAP50-95(M)")])
    def test_a_task_its_columns_contradict_leaves_the_box_type_unknown(self, make_project, task, column) -> None:
        root = _with_column(_with_task(make_project(), task), column)
        metric = _accuracy(root, baselines=[_baseline()])["box_map50_95"]
        assert "box_type" not in metric["provenance"]["conditions"]
        assert (metric["comparability"], metric["gap_pp"]) == ("PARTIAL", None)

    def test_a_column_of_the_same_box_type_does_not_conflict(self, make_project) -> None:
        root = _with_column(_with_task(make_project(), "detect"), "metrics/mAP50-95(M)")
        assert _accuracy(root)["box_map50_95"]["provenance"]["conditions"]["box_type"] == "axis_aligned"

    @pytest.mark.parametrize("order", [1, -1])
    def test_the_order_of_the_baselines_does_not_change_the_comparison(self, make_project, order: int) -> None:
        baselines = [_baseline(), _baseline(box_type="oriented")][::order]
        metric = _accuracy(_with_task(make_project(), "obb"), baselines=baselines)["box_map50_95"]
        assert metric["comparability"] == "SAME_CONDITIONS"
        assert metric["baseline"]["evaluation"]["box_type"] == "oriented"

    def test_two_baselines_that_both_match_give_no_gap(self, make_project) -> None:
        metric = _accuracy(make_project(), baselines=[_baseline(), _baseline()])["box_map50_95"]
        assert (metric["comparability"], metric["gap_pp"]) == ("PARTIAL", None)
        assert "2 baselines match every condition" in metric["reason"]


class TestSeedSpread:
    """seed_sd on an accuracy baseline: a gap within 2√2·seed_sd may come from the seed alone."""

    def _metric(self, make_project, below: float, seed_sd: float | None, runs: int | None = None) -> dict:
        root = make_project()
        value = _accuracy(root)["box_map50_95"]["value"]
        baseline = _baseline()
        baseline["value"] = round(value - below, 6)
        if seed_sd is not None:
            baseline["seed_sd"] = seed_sd
        if runs is not None:
            baseline["seed_sd_runs"] = runs
        return _accuracy(root, baselines=[baseline])["box_map50_95"]

    def test_a_gap_within_the_seed_spread_says_so(self, make_project) -> None:
        metric = self._metric(make_project, 0.01, 0.0073)
        assert metric["comparability"] == "SAME_CONDITIONS"
        assert metric["seed_spread"] == {"sd_pp": 0.73, "sd_runs": None, "limit_pp": 2.0648, "within": True}
        assert metric["baseline"]["seed_sd"] == 0.0073 and "seed_sd_runs" not in metric["baseline"]

    def test_the_runs_behind_seed_sd_widen_the_limit(self, make_project) -> None:
        metric = self._metric(make_project, 0.03, 0.0073, runs=3)
        assert metric["seed_spread"] == {"sd_pp": 0.73, "sd_runs": 3, "limit_pp": 4.442, "within": True}
        assert metric["baseline"]["seed_sd_runs"] == 3

    def test_a_gap_beyond_the_seed_spread_says_so(self, make_project) -> None:
        assert self._metric(make_project, 0.03, 0.0073)["seed_spread"]["within"] is False

    def test_without_seed_sd_there_is_no_seed_spread(self, make_project) -> None:
        assert "seed_spread" not in self._metric(make_project, 0.01, None)


class TestConvergence:
    PARAMS: ClassVar[dict] = {"min_epochs": 10, "window": 10, "delta": 0.002}

    def _rows(self, values: list[float], val_loss: list[float] | None = None) -> list[dict]:
        losses = val_loss or [1.0] * len(values)
        return [
            {"metrics/mAP50-95(B)": v, "val/box_loss": loss, "val/cls_loss": 0.0, "val/dfl_loss": 0.0}
            for v, loss in zip(values, losses)
        ]

    def test_plateau_is_met(self) -> None:
        values = [min(0.82, 0.3 + 0.04 * e) for e in range(30)]
        metric = convergence_metric(self._rows(values), "box_map50_95", self.PARAMS, "runs/results.csv")
        assert metric["value"] == "MET"
        assert metric["provenance"]["conditions"]["max_improvement"] == pytest.approx(0.0)

    def test_a_rise_just_above_delta_is_above_it(self) -> None:
        """0.20004pp over a window of 50, which 6 decimal places would round to delta."""
        values = [0.5] * 20 + [0.49] * 25 + [0.492] * 24 + [0.49201]
        metric = convergence_metric(self._rows(values), "box_map50_95", {**self.PARAMS, "window": 50}, "r.csv")
        assert metric["value"] == "NOT_MET"
        assert metric["provenance"]["conditions"]["window_rise"] == 0.0020004

    @pytest.mark.parametrize(("low", "high"), [(0.500, 0.502), (0.448, 0.450), (0.1, 0.102)])
    def test_a_change_of_exactly_delta_is_not_above_it(self, low: float, high: float) -> None:
        metric = convergence_metric(self._rows([low] * 15 + [high] * 5), "box_map50_95", self.PARAMS, "r.csv")
        assert metric["value"] == "MET"

    def test_a_later_value_just_outside_delta_is_not_near_the_best(self) -> None:
        values = [0.1] * 10 + [0.5] + [0.4] * 9 + [0.4979996] + [0.4] * 5
        metric = convergence_metric(self._rows(values), "box_map50_95", self.PARAMS, "r.csv")
        assert metric["provenance"]["conditions"]["last_near_best_epoch"] == 11

    def test_rising_curve_is_not_met(self) -> None:
        metric = convergence_metric(self._rows(rising_curve()), "box_map50_95", self.PARAMS, "runs/results.csv")
        assert metric["value"] == "NOT_MET"
        assert metric["provenance"]["conditions"]["slope_per_epoch"] == pytest.approx(0.02)

    def test_too_few_epochs_is_unknown(self) -> None:
        metric = convergence_metric(self._rows([0.1] * 5), "box_map50_95", self.PARAMS, "runs/results.csv")
        assert metric["status"] == "UNKNOWN"
        assert "5 epochs" in metric["reason"]

    def test_missing_primary_column_is_unknown(self) -> None:
        rows = [{"metrics/mAP50(B)": 0.5}] * 30
        assert convergence_metric(rows, "box_map50_95", self.PARAMS, "r.csv")["status"] == "UNKNOWN"

    @staticmethod
    def _overfit_rows(peak: int = 20, epochs: int = 40, recover: bool = False) -> list[dict]:
        """Accuracy peaks at `peak` (1-based) and falls 5pp, val loss rises and train loss falls after it."""
        rows = []
        for e in range(1, epochs + 1):
            after = max(0, e - peak)
            value = 0.5 + 0.001 * min(e, peak) - 0.05 * min(after, 5) / 5
            if recover and e > epochs - 6:
                value = 0.5 + 0.001 * peak
            rows.append({"metrics/mAP50-95(B)": value,
                         "val/box_loss": 1.0 + 0.02 * after, "val/cls_loss": 0.0, "val/dfl_loss": 0.0,
                         "train/box_loss": 1.0 - 0.01 * e, "train/cls_loss": 0.0, "train/dfl_loss": 0.0})
        return rows

    def _conditions(self, rows: list[dict]) -> dict:
        return convergence_metric(rows, "box_map50_95", self.PARAMS, "r.csv")["provenance"]["conditions"]

    def test_overfitting_after_a_mid_training_peak(self) -> None:
        conditions = self._conditions(self._overfit_rows())
        assert conditions["overfitting_suspected"] is True
        evidence = conditions["overfitting_evidence"]
        assert evidence["peak_epochs"] == [15, 24]
        assert evidence["recent_epochs"] == [31, 40]
        assert evidence["best_epoch"] == 20
        assert evidence["accuracy"] == {"peak": pytest.approx(0.5155), "recent": pytest.approx(0.47)}
        assert evidence["val_loss"]["recent"] > evidence["val_loss"]["peak"]
        assert evidence["train_loss"]["recent"] < evidence["train_loss"]["peak"]

    def _verification(self, rows: list[dict]) -> str:
        metric = convergence_metric(rows, "box_map50_95", self.PARAMS, "r.csv")
        assert metric["value"] == "NOT_MET"
        found = {o["id"]: o for o in detection_observations([metric], None, [])}
        assert ("overfitting_suspected" in found) is metric["provenance"]["conditions"]["overfitting_suspected"]
        return found["not_converged"]["verification"]

    def test_with_a_late_rise_the_reader_is_told_what_to_settle_first(self) -> None:
        rising = [{**r, "metrics/mAP50-95(B)": r["metrics/mAP50-95(B)"] + 0.002 * max(0, i - 33)}
                  for i, r in enumerate(self._overfit_rows())]
        verification = self._verification(rising)
        assert verification.index("settle overfitting_suspected first") < verification.index("longer schedule")
        assert "below" in verification

    def test_a_late_rise_alone_keeps_its_advice(self) -> None:
        assert self._verification(self._rows(rising_curve())) == (
            "NOT_MET does not say that more epochs help: train the same setup with a longer schedule and compare the best values")

    def test_peak_within_the_first_window_is_not_flagged(self) -> None:
        conditions = self._conditions(self._overfit_rows(peak=10))
        assert conditions["overfitting_suspected"] is False
        assert conditions["overfitting_evidence"] is None

    def test_peak_inside_the_last_window_is_not_flagged(self) -> None:
        assert self._conditions(self._overfit_rows(peak=32))["overfitting_suspected"] is False

    def test_recovered_recent_epochs_are_not_flagged(self) -> None:
        assert self._conditions(self._overfit_rows(recover=True))["overfitting_suspected"] is False

    def test_accuracy_drop_within_delta_is_not_flagged(self) -> None:
        rows = [{**r, "metrics/mAP50-95(B)": 0.5 + (0.0001 if i == 19 else 0.0)}
                for i, r in enumerate(self._overfit_rows())]
        assert self._conditions(rows)["overfitting_suspected"] is False

    def test_falling_validation_loss_is_not_flagged(self) -> None:
        rows = [{**r, "val/box_loss": 2.0 - 0.01 * i} for i, r in enumerate(self._overfit_rows())]
        assert self._conditions(rows)["overfitting_suspected"] is False

    def test_rising_training_loss_is_not_flagged(self) -> None:
        rows = [{**r, "train/box_loss": 0.5 + 0.01 * i} for i, r in enumerate(self._overfit_rows())]
        assert self._conditions(rows)["overfitting_suspected"] is False

    def test_validation_loss_sums_every_logged_term(self) -> None:
        rows = [{**r, "val/seg_loss": abs(e - 5) * 0.5, "val/sem_loss": 0.0}
                for e, r in enumerate(self._rows([0.5] * 30), start=1)]
        assert self._conditions(rows)["val_loss_min_epoch"] == 5

    def test_losses_without_dfl_are_read(self) -> None:
        rows = [{(k.replace("dfl_loss", "l1_loss")): v for k, v in r.items()} for r in self._overfit_rows()]
        assert self._conditions(rows)["overfitting_suspected"] is True

    def test_missing_training_loss_is_not_flagged(self) -> None:
        rows = [{k: v for k, v in r.items() if not k.startswith("train/")} for r in self._overfit_rows()]
        conditions = self._conditions(rows)
        assert conditions["overfitting_suspected"] is False
        assert conditions["overfitting_evidence"] is None

    def test_convergence_settings_do_not_change_the_overfitting_rule(self) -> None:
        rows = self._overfit_rows()
        loose = convergence_metric(rows, "box_map50_95", {"min_epochs": 5, "window": 3, "delta": 0.1}, "r.csv")
        conditions = loose["provenance"]["conditions"]
        assert conditions["overfitting_suspected"] is True
        assert conditions["overfitting_evidence"] == self._conditions(rows)["overfitting_evidence"]
        assert conditions["overfitting_evidence"]["window"] == 10
        assert conditions["overfitting_evidence"]["delta"] == 0.002

    def test_a_drop_of_exactly_delta_is_not_flagged(self) -> None:
        def value(e: int) -> float:
            return 0.58 if e < 15 else 0.593 if e == 20 else 0.592 if e < 25 else 0.590
        rows = [{**r, "metrics/mAP50-95(B)": value(e)} for e, r in enumerate(self._overfit_rows(), start=1)]
        conditions = self._conditions(rows)
        assert conditions["overfitting_evidence"]["accuracy"] == {"peak": 0.592, "recent": 0.59}
        assert conditions["overfitting_suspected"] is False

    def test_missing_losses_outside_the_compared_spans_are_ignored(self) -> None:
        drop = {"train/box_loss", "val/box_loss"}
        rows = [{k: v for k, v in r.items() if not (e in (1, 2, 27) and k in drop)}
                for e, r in enumerate(self._overfit_rows(), start=1)]
        assert self._conditions(rows)["overfitting_suspected"] is True

    def test_missing_losses_inside_a_compared_span_are_not_flagged(self) -> None:
        for epoch in (15, 40):
            rows = [{k: v for k, v in r.items() if not (e == epoch and k == "val/box_loss")}
                    for e, r in enumerate(self._overfit_rows(), start=1)]
            conditions = self._conditions(rows)
            assert conditions["overfitting_suspected"] is False and conditions["overfitting_evidence"] is None

    def test_rising_validation_loss_alone_is_not_flagged(self) -> None:
        values = [0.5] * 30
        losses = [1.0 - 0.05 * e for e in range(15)] + [0.3 + 0.02 * e for e in range(15)]
        conditions = self._conditions(self._rows(values, losses))
        assert conditions["overfitting_suspected"] is False
        assert conditions["val_loss_min_epoch"] == 15


class TestRuntimeCompatibility:
    def test_supported_versions(self, make_project) -> None:
        metric = runtime_compatibility_metric(scan_project(make_project()))
        assert metric["value"] == {
            "ultralytics_supported_range": "SUPPORTED",
            "torch_meets_ultralytics_minimum": "SUPPORTED",
            "operators": "UNVERIFIED",
        }
        assert metric["provenance"]["source"] == "uv.lock"

    def test_no_declared_versions_is_unknown(self, make_project) -> None:
        metric = runtime_compatibility_metric(scan_project(make_project(lockfile=None)))
        assert metric["status"] == "UNKNOWN"

    def test_versions_that_disagree_are_not_called_undeclared(self, make_project) -> None:
        root = make_project(lockfile=None)
        (root / "requirements.txt").write_text("ultralytics==8.3.40\n")
        (root / "requirements-dev.txt").write_text("ultralytics==8.4.226\n")
        metric = runtime_compatibility_metric(scan_project(root))
        assert metric["status"] == "UNKNOWN" and "requirements-dev.txt: 8.4.226" in metric["reason"]

    def test_unsupported_major(self, make_project) -> None:
        root = make_project(lockfile=None)
        (root / "requirements.txt").write_text("ultralytics==9.0.0\n")
        metric = runtime_compatibility_metric(scan_project(root))
        assert metric["value"]["ultralytics_supported_range"] == "UNSUPPORTED"
        assert metric["value"]["torch_meets_ultralytics_minimum"] == "UNVERIFIED"

    def test_a_version_too_long_to_be_one_is_unknown(self, make_project) -> None:
        root = make_project(lockfile=None)
        (root / "requirements.txt").write_text(f"ultralytics==8.4.{'9' * 5000}\n")
        assert runtime_compatibility_metric(scan_project(root))["status"] == "UNKNOWN"


class TestThroughput:
    MEASUREMENT: ClassVar[dict] = {
        "device": "RPi 5 + Hailo-8L", "fps": 25.5, "imgsz": 640, "precision": "INT8",
        "batch": 1, "includes_pre_post": True, "source": "benchmarks/run.csv",
    }

    def test_no_measurement_is_unknown(self) -> None:
        assert throughput_metric({"version": 1})["status"] == "UNKNOWN"

    def test_measurement_without_baseline(self) -> None:
        metric = throughput_metric({"version": 1, "throughput_measurements": [self.MEASUREMENT]})
        assert metric["status"] == "MEASURED"
        assert metric["value"] == 25.5
        assert metric["comparability"] == "N/A"

    def test_matching_baseline_gives_gap_fps(self) -> None:
        baseline = {**self.MEASUREMENT, "fps": 30.0, "source": "vendor"}
        config = {"version": 1, "throughput_measurements": [self.MEASUREMENT], "throughput_baselines": [baseline]}
        metric = throughput_metric(config)
        assert metric["comparability"] == "SAME_CONDITIONS"
        assert metric["gap_fps"] == pytest.approx(-4.5)
        assert metric["gap_pp"] is None

    def test_mismatched_precision_is_not_comparable(self) -> None:
        baseline = {**self.MEASUREMENT, "fps": 60.0, "precision": "FP16"}
        config = {"version": 1, "throughput_measurements": [self.MEASUREMENT], "throughput_baselines": [baseline]}
        metric = throughput_metric(config)
        assert metric["comparability"] == "NOT_COMPARABLE"
        assert metric["gap_fps"] is None
        assert "precision" in metric["reason"]

    @pytest.mark.parametrize("turned", [False, True])
    def test_two_matching_baselines_give_no_gap(self, turned: bool) -> None:
        baselines = [{**self.MEASUREMENT, "fps": fps, "source": source} for fps, source in ((20, "a"), (30, "b"))]
        config = {"version": 1, "throughput_measurements": [self.MEASUREMENT],
                  "throughput_baselines": baselines[::-1] if turned else baselines}
        metric = throughput_metric(config)
        assert (metric["comparability"], metric["gap_fps"]) == ("PARTIAL", None)
        assert metric["reason"] == "2 baselines match every condition; keep one per metric and conditions"

    def test_the_one_matching_baseline_is_used_wherever_it_is_listed(self) -> None:
        baselines = [{**self.MEASUREMENT, "fps": 60, "precision": "FP16"}, {**self.MEASUREMENT, "fps": 20}]
        for listed in (baselines, baselines[::-1]):
            metric = throughput_metric({"version": 1, "throughput_measurements": [self.MEASUREMENT],
                                        "throughput_baselines": listed})
            assert (metric["comparability"], metric["gap_fps"]) == ("SAME_CONDITIONS", 5.5)

    def test_the_advice_on_two_matching_baselines_is_to_keep_one(self, make_project) -> None:
        root = make_project()
        baselines = [{**self.MEASUREMENT, "fps": fps} for fps in (20, 30)]
        (root / "inspector.yaml").write_text(yaml.safe_dump({
            "version": 1, "throughput_measurements": [self.MEASUREMENT], "throughput_baselines": baselines}))
        report = inspect_project(root, runner=FakeRunner({}), sleep=lambda _: None, system="Linux")
        [found] = [o for o in report["observations"] if o["id"] == "baseline_partial_throughput"]
        assert (found["possible_causes"], found["verification"]) == ([], "keep one baseline per metric and conditions")
