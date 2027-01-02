from __future__ import annotations

import csv
import math
import shutil
import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from analyze_dataset import split_hash
from analyze_scaling import RecordedSplits, analyze_scaling, label_evidence, listed_runs
from common import ConfigError, schema_errors
from conftest import FakeRunner
from generate_report import render_markdown
from run_inspection import inspect_project
from run_records import read_records
from scaling_fit import fit_power_law
from scaling_rules import scaling_observations
from student_t import t_quantile

SPLIT_HASH = "sha256:" + "a" * 64
OTHER_HASH = "sha256:" + "b" * 64
EVALUATOR = {"package": "ultralytics", "version": "8.4.226"}
A_INF, A_COEF, B_EXP = 0.60, 2.0, 0.5
SIZES = (40, 80, 120, 160, 200)
POOL = 200
BASE_ARGS = {
    "task": "detect", "mode": "train", "model": "yolo11n.pt", "epochs": 30, "batch": 16, "imgsz": 320,
    "optimizer": "auto", "lr0": 0.01, "pretrained": True, "amp": True, "fraction": 1.0,
    "workers": 2, "plots": False, "device": "mps", "exist_ok": False,
}


def power_law(images: float) -> float:
    return A_INF - A_COEF * images ** -B_EXP


def _write_results(path: Path, curve: list[float | None], include_metric: bool = True) -> None:
    header = ["epoch", "metrics/mAP50(B)"] + (["metrics/mAP50-95(B)"] if include_metric else [])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([f"{h:>20}" for h in header])
        for epoch, value in enumerate(curve, start=1):
            if value is None:
                writer.writerow([epoch, ""] + ([""] if include_metric else []))
                continue
            writer.writerow([epoch, round(value + 0.2, 6)] + ([round(value, 6)] if include_metric else []))


class ScalingProject:
    def __init__(self, root: Path) -> None:
        self.root = root
        images = root / "datasets" / "pool" / "images" / "train"
        images.mkdir(parents=True)
        for index in range(POOL):
            (images / f"img_{index:04d}.jpg").write_bytes(f"img-{index}".encode())
        val = root / "datasets" / "pool" / "images" / "val"
        val.mkdir(parents=True)
        (val / "v_0001.jpg").write_bytes(b"val")
        self.entries: list[dict] = []
        self.options: dict = {}
        self.names = {0: "obj"}

    def add_run(
        self,
        size: int,
        seed: int = 0,
        *,
        value: float | None = None,
        offset: int = 0,
        args: dict | None = None,
        split_hash: str = SPLIT_HASH,
        curve: list[float] | None = None,
        include_metric: bool = True,
        tag: str = "",
        evaluator: dict | None = EVALUATOR,
    ) -> str:
        list_name = f"train_{size}_{offset}.txt"
        lines = [f"./images/train/img_{(offset + i) % POOL:04d}.jpg" for i in range(size)]
        (self.root / "datasets" / "pool" / list_name).write_text("\n".join(lines) + "\n")
        data_yaml = self.root / "scaling" / f"data_{size}_{offset}.yaml"
        data_yaml.parent.mkdir(exist_ok=True)
        data_yaml.write_text(yaml.safe_dump({
            "path": "../datasets/pool", "train": list_name, "val": "images/val", "names": self.names,
        }))
        run = self.root / "runs" / f"n{size}_o{offset}_s{seed}{tag}"
        target = power_law(size) if value is None else value
        _write_results(run / "results.csv", curve or [target * 0.8, target, target - 0.001], include_metric)
        run_args = {**BASE_ARGS, "data": f"scaling/data_{size}_{offset}.yaml", "seed": seed,
                    "name": run.name, "project": str(self.root / "runs"), "save_dir": str(run), **(args or {})}
        (run / "args.yaml").write_text(yaml.safe_dump(run_args))
        results = f"runs/{run.name}/results.csv"
        entry = {"results": results, "split_hash": split_hash}
        self.entries.append(entry if evaluator is None else {**entry, "evaluator": evaluator})
        return results

    def label(self, train: str, val: str | None = None) -> str:
        """Give every image a label file with this text and return the hash of the val split."""
        pool = self.root / "datasets" / "pool"
        for image in (pool / "images").rglob("*.jpg"):
            path = pool / "labels" / image.parent.name / f"{image.stem}.txt"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(train if image.parent.name == "train" or val is None else val)
        (pool / "data.yaml").write_text(yaml.safe_dump({"val": "images/val", "names": self.names}))
        return split_hash(self.root, pool / "data.yaml", "val").split_hash

    def write_config(self, **options) -> None:
        config = {"version": 1, "metric_id": "box_map50_95", **self.options, **options, "runs": self.entries}
        (self.root / "scaling_runs.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

    def analyze(self, **options):
        self.write_config(**options)
        return analyze_scaling(self.root)


@pytest.fixture
def scaling_project(tmp_path: Path) -> Callable[[], ScalingProject]:
    return lambda: ScalingProject(tmp_path / "project")


def _full(project: ScalingProject, sizes: tuple[int, ...] = SIZES) -> ScalingProject:
    for size in sizes:
        project.add_run(size)
    return project


def _repeated(project: ScalingProject, curve: Callable[[float], float] = power_law, spread: float = 0.002,
              sizes: tuple[int, ...] = SIZES) -> ScalingProject:
    for size in sizes:
        project.add_run(size, seed=0, value=curve(size) - spread / 2)
        project.add_run(size, seed=1, value=curve(size) + spread / 2)
    return project


def _nearly_flat(images: float) -> float:
    return 0.6 - 0.02 * images ** -0.5


def _expected_d_star(epsilon: float) -> float:
    return (A_COEF * (1 - 2 ** -B_EXP) / epsilon) ** (1 / B_EXP)


class TestFitPowerLaw:
    def test_recovers_known_parameters(self) -> None:
        fit = fit_power_law([(d, power_law(d)) for d in (100, 200, 400, 800, 1600)])
        assert fit is not None
        assert fit.a_inf == pytest.approx(A_INF, abs=1e-4)
        assert fit.a == pytest.approx(A_COEF, rel=1e-2)
        assert fit.b == pytest.approx(B_EXP, rel=1e-2)

    def test_d_star_matches_closed_form(self) -> None:
        fit = fit_power_law([(d, power_law(d)) for d in (100, 200, 400, 800, 1600)])
        assert fit is not None
        assert fit.d_star(0.01) == pytest.approx(_expected_d_star(0.01), rel=1e-2)

    def test_decreasing_accuracy_is_not_a_saturation_curve(self) -> None:
        assert fit_power_law([(d, 0.9 - d / 10_000) for d in (100, 200, 400, 800)]) is None

    def test_flat_accuracy_cannot_be_fitted(self) -> None:
        assert fit_power_law([(d, 0.5) for d in (100, 200, 400, 800)]) is None

    def test_asymptote_of_exactly_one_is_accepted(self) -> None:
        fit = fit_power_law([(d, 1 - 0.8 / d) for d in (40, 80, 120, 160, 200)])
        assert fit is not None
        assert fit.a_inf == 1.0

    def test_needs_two_distinct_sizes(self) -> None:
        assert fit_power_law([(100, 0.4), (100, 0.41), (100, 0.42)]) is None


class TestMissingInput:
    def test_without_scaling_runs_file_is_unknown(self, scaling_project) -> None:
        result = analyze_scaling(scaling_project().root)
        assert result.metric["status"] == "UNKNOWN"
        assert "scaling_runs.yaml" in result.metric["reason"]
        assert result.details is None

    def test_schema_invalid_file_raises_config_error(self, scaling_project) -> None:
        project = scaling_project()
        (project.root / "scaling_runs.yaml").write_text("version: 2\nmetric_id: box_map50_95\nruns: []\n")
        with pytest.raises(ConfigError, match="scaling_runs.yaml"):
            analyze_scaling(project.root)

    def test_symlink_outside_project_is_refused(self, scaling_project, tmp_path: Path) -> None:
        project = scaling_project()
        outside = tmp_path / "outside.yaml"
        outside.write_text("version: 1\nmetric_id: box_map50_95\nruns: []\n")
        (project.root / "scaling_runs.yaml").symlink_to(outside)
        with pytest.raises(ConfigError, match="outside the project"):
            analyze_scaling(project.root)


class TestEstimate:
    def test_d_star_is_read_from_the_largest_doubling(self, scaling_project) -> None:
        result = _repeated(scaling_project()).analyze(epsilon=0.05, max_extrapolation=10)
        metric = result.metric
        assert metric["status"] == "ESTIMATED"
        assert metric["unit"] == "images"
        assert metric["value"] == {"greater_than": 80}
        assert metric["uncertainty"] is None
        gain = result.details["doubling_gain"]
        assert (gain["from_images"], gain["to_images"], gain["runs"]) == (80, 200, {"from": 2, "to": 2})
        assert gain["value_pp"] == pytest.approx(100 * (power_law(200) - power_law(80)) / math.log2(2.5), abs=1e-3)
        assert "above 80 images" in metric["reason"]
        assert metric["provenance"]["method"] == "measured_doubling_gain"
        assert metric["provenance"]["source"] == "scaling_runs.yaml"
        assert metric["provenance"]["conditions"]["metric_id"] == "box_map50_95"
        assert metric["provenance"]["evaluator"] == {**EVALUATOR, "version_source": "USER_SPECIFIED"}

    def test_details_report_fit_and_observed_range(self, scaling_project) -> None:
        details = _full(scaling_project()).analyze().details
        assert details["metric_id"] == "box_map50_95"
        assert details["epsilon"] == 0.01
        assert details["max_observed_images"] == 200
        assert details["distinct_scales"] == 5
        assert details["fit"]["a_inf"] == pytest.approx(A_INF, abs=0.01)
        assert details["fit"]["residual_rmse"] < 0.001
        assert [p["images"] for p in details["points"]] == list(SIZES)
        assert details["points"][0]["value"] == pytest.approx(power_law(40), abs=1e-5)

    def test_one_run_per_scale_leaves_d_star_undetermined_but_fits_the_curve(self, scaling_project) -> None:
        result = _full(scaling_project()).analyze(epsilon=0.001)
        assert (result.metric["status"], result.metric["value"]) == ("UNKNOWN", None)
        assert result.metric["reason"].startswith("undetermined_d_star: ")
        assert "at least 2 runs at 80 and at 200 images" in result.metric["reason"]
        assert result.details["reason_code"] == "undetermined_d_star"
        assert result.details["doubling_gain"] is None
        assert result.details["fit"]["a_inf"] == pytest.approx(A_INF, abs=0.01)
        assert result.curve is not None

    def test_repeated_seeds_at_one_scale_are_accepted(self, scaling_project) -> None:
        project = _full(scaling_project())
        project.add_run(200, seed=1, value=power_law(200) + 0.002)
        result = project.analyze()
        assert result.details["fit"] is not None
        assert result.details["distinct_scales"] == 5
        assert len(result.details["points"]) == 6

    def test_different_subsets_of_the_same_size_are_repeats(self, scaling_project) -> None:
        project = _full(scaling_project())
        project.add_run(160, offset=7, value=power_law(160) - 0.002)
        assert project.analyze().details["fit"] is not None

    def test_fraction_scales_the_counted_images(self, scaling_project) -> None:
        project = scaling_project()
        for fraction in (0.2, 0.4, 0.6, 0.8, 1.0):
            project.add_run(200, offset=0, value=power_law(200 * fraction), args={"fraction": fraction},
                            seed=int(fraction * 10))
        details = project.analyze().details
        assert [p["images"] for p in details["points"]] == [40, 80, 120, 160, 200]

    def test_a_doubling_below_epsilon_puts_d_star_below_the_largest_scale(self, scaling_project) -> None:
        result = _repeated(scaling_project(), _nearly_flat).analyze()
        assert result.metric["status"] == "ESTIMATED"
        assert result.metric["value"] == {"less_than": 200}
        assert "below 200 images" in result.metric["reason"]

    def test_a_flat_doubling_whose_runs_peak_early_gives_no_upper_bound(self, scaling_project) -> None:
        project = scaling_project()
        for scale in SIZES:
            for seed, shift in ((0, 0.0), (1, 0.001)):
                high = _nearly_flat(scale) + shift
                project.add_run(scale, seed=seed, curve=[high] + [high - 0.05] * 29 if scale == 200 else [high - 0.05] * 29 + [high])
        project.write_config()
        report = _inspect(project.root)
        assert schema_errors("report.schema.json", report) == []
        sufficiency = next(m for m in report["metrics"] if m["metric_id"] == "data_sufficiency")
        assert (sufficiency["value"], sufficiency["status"]) == (None, "UNKNOWN")
        assert report["data_scaling"]["reason_code"] == "undetermined_d_star"
        assert report["data_scaling"]["doubling_gain"]["interval"]["upper"] < 1
        assert "more than half of the runs at 200 images peaked" in render_markdown(report)
        needs = next(u["required_inputs"] for u in report["uncomputed"] if u["metric_id"] == "data_sufficiency")
        assert len(needs) == 1 and needs[0].startswith("a data scale at least twice the largest one")

    def test_is_deterministic(self, scaling_project) -> None:
        project = _full(scaling_project())
        assert project.analyze() == project.analyze()

    def test_unconverged_runs_are_listed(self, scaling_project) -> None:
        project = _full(scaling_project(), SIZES[:-1])
        rising = project.add_run(200, curve=[0.3, 0.35, power_law(200)])
        assert project.analyze().details["unconverged_runs"] == [rising]

    def test_run_still_rising_in_its_last_window_is_unconverged(self, scaling_project) -> None:
        project = _full(scaling_project(), SIZES[:-1])
        top = power_law(200)
        curve = [top - 0.05 + 0.004 * i for i in range(12)] + [top, top - 0.001]
        rising = project.add_run(200, curve=curve)
        assert project.analyze().details["unconverged_runs"] == [rising]

    def test_flat_last_window_is_converged_even_with_few_epochs_before(self, scaling_project) -> None:
        project = _full(scaling_project(), SIZES[:-1])
        top = power_law(200)
        project.add_run(200, curve=[top - 0.1] + [top] + [top - 0.001] * 10)
        assert project.analyze().details["unconverged_runs"] == []


class TestHoldout:
    def test_largest_scale_is_predicted_from_the_rest(self, scaling_project) -> None:
        holdout = _full(scaling_project()).analyze().details["holdout"]
        assert holdout["held_out_images"] == 200
        assert holdout["actual"] == pytest.approx(power_law(200), abs=1e-5)
        assert abs(holdout["error_pp"]) < 0.1
        assert holdout["interval"]["lower"] <= holdout["predicted"] <= holdout["interval"]["upper"]
        assert holdout["coverage"] == 1.0

    def test_needs_one_more_scale_than_min_sizes(self, scaling_project) -> None:
        details = _full(scaling_project(), SIZES[:4]).analyze().details
        assert details["holdout"] is None
        assert "5" in details["holdout_unavailable"]


class TestTarget:
    def test_target_compared_with_observed_and_asymptote(self, scaling_project) -> None:
        target = _full(scaling_project()).analyze(target_value=0.55).details["target"]
        assert target == {"value": 0.55, "observed_met": False, "asymptote_met": True}

    def test_no_target_configured(self, scaling_project) -> None:
        assert _full(scaling_project()).analyze().details["target"] is None


class TestRefusals:
    def _assert_unknown(self, result, code: str, *fragments: str) -> None:
        assert result.metric["status"] == "UNKNOWN"
        assert result.metric["reason"].startswith(code)
        for fragment in fragments:
            assert fragment in result.metric["reason"]
        assert result.details["reason_code"] == code

    def test_too_few_scales(self, scaling_project) -> None:
        result = _full(scaling_project(), SIZES[:3]).analyze()
        self._assert_unknown(result, "insufficient_scales", "3", "4")

    def test_min_sizes_is_configurable(self, scaling_project) -> None:
        result = _full(scaling_project(), SIZES[:4]).analyze(min_sizes=5)
        self._assert_unknown(result, "insufficient_scales")

    def test_different_split_hash(self, scaling_project) -> None:
        project = _full(scaling_project(), SIZES[:4])
        project.add_run(200, split_hash=OTHER_HASH)
        self._assert_unknown(project.analyze(), "incomparable_runs", "evaluation split")

    def test_different_training_condition(self, scaling_project) -> None:
        project = _full(scaling_project(), SIZES[:4])
        project.add_run(200, args={"imgsz": 640})
        self._assert_unknown(project.analyze(), "incomparable_runs", "imgsz")

    def test_unrecognized_argument(self, scaling_project) -> None:
        project = _full(scaling_project(), SIZES[:4])
        project.add_run(200, args={"mystery_knob": 3})
        self._assert_unknown(project.analyze(), "incomparable_runs", "mystery_knob")

    def test_duplicate_run(self, scaling_project) -> None:
        project = _full(scaling_project())
        project.add_run(200, seed=0, value=power_law(200) + 0.001, tag="_again")
        self._assert_unknown(project.analyze(), "incomparable_runs", "same training subset and seed")

    def test_a_seed_written_as_a_string_is_the_same_seed(self, scaling_project) -> None:
        project = _full(scaling_project())
        project.add_run(200, seed=0, value=power_law(200) + 0.001, args={"seed": "0"}, tag="_again")
        self._assert_unknown(project.analyze(), "incomparable_runs", "same training subset and seed")

    def test_a_copied_results_file_is_not_a_repeat(self, scaling_project) -> None:
        project = _full(scaling_project())
        path = project.add_run(200, seed=1, tag="_copy")
        assert (project.root / path).read_bytes() == (project.root / "runs/n200_o0_s0/results.csv").read_bytes()
        self._assert_unknown(project.analyze(), "incomparable_runs", "identical results.csv")

    def test_a_copy_that_differs_only_in_time_and_line_endings_is_not_a_repeat(self, scaling_project) -> None:
        project = _full(scaling_project())
        for path, second in ((project.root / "runs/n200_o0_s0/results.csv", 1),
                             (project.root / project.add_run(200, seed=1, tag="_copy"), 2)):
            lines = path.read_text().splitlines()
            path.write_bytes(("\r\n" if second == 2 else "\n").join(
                line + (",time" if i == 0 else f",{i * second}") for i, line in enumerate(lines)).encode() + b"\n")
        self._assert_unknown(project.analyze(), "incomparable_runs", "identical results.csv")

    @pytest.mark.parametrize("fraction", [0.999, 1, 200, 5000, [1.0, 1.0]])
    def test_fractions_that_use_every_image_are_one_subset(self, scaling_project, fraction: Any) -> None:
        project = _full(scaling_project())
        project.add_run(200, seed=0, value=power_law(200) + 0.001, args={"fraction": fraction}, tag="_again")
        self._assert_unknown(project.analyze(), "incomparable_runs", "same training subset and seed")

    def test_a_fraction_of_a_list_is_the_list_of_its_first_images(self, scaling_project) -> None:
        project = _full(scaling_project())
        first = sorted(f"./images/train/img_{i:04d}.jpg" for i in range(SIZES[0]))
        assert len(first) == SIZES[0]
        project.add_run(200, seed=0, value=power_law(SIZES[0]) + 0.001, args={"fraction": SIZES[0] / 200}, tag="_part")
        self._assert_unknown(project.analyze(), "incomparable_runs", "same training subset and seed")

    @pytest.mark.parametrize(("fraction", "images"), [(80, 80), ([0.4, 1.0], 80), ([80], 80), (0.4, 80)])
    def test_a_fraction_may_be_a_count_or_a_list_per_split(self, scaling_project, fraction: Any, images: int) -> None:
        project = scaling_project()
        project.add_run(200, args={"fraction": fraction})
        assert project.analyze().details["points"][0]["images"] == images

    def test_a_run_validated_on_part_of_val_is_refused(self, scaling_project) -> None:
        project = _full(scaling_project(), SIZES[:-1])
        project.add_run(SIZES[-1], args={"fraction": [1.0, 0.1]})
        self._assert_unknown(project.analyze(), "incomparable_runs", "part of its evaluation split")

    def test_a_run_validated_on_another_split_is_refused(self, scaling_project) -> None:
        project = _full(scaling_project(), SIZES[:-1])
        project.add_run(SIZES[-1], args={"split": "test"})
        self._assert_unknown(project.analyze(), "incomparable_runs", "a split other than val")

    def test_split_is_ignored_for_a_version_that_trained_without_it(self, scaling_project) -> None:
        project = scaling_project()
        for size in SIZES:
            for seed in (0, 1):
                project.add_run(size, seed, value=power_law(size) + 0.001 * seed, args={"split": "test"},
                                evaluator={"package": "ultralytics", "version": "8.3.40"})
        assert project.analyze().metric["status"] == "ESTIMATED"

    @pytest.mark.parametrize("fraction", [True, 0, -0.5, 1.5, "half", []])
    def test_a_fraction_that_cannot_be_read_is_refused(self, scaling_project, fraction: Any) -> None:
        project = _full(scaling_project())
        project.add_run(200, seed=1, args={"fraction": fraction})
        self._assert_unknown(project.analyze(), "unreadable_run", "fraction")

    def test_missing_results(self, scaling_project) -> None:
        project = _full(scaling_project())
        project.entries.append({"results": "runs/ghost/results.csv", "split_hash": SPLIT_HASH})
        self._assert_unknown(project.analyze(), "unreadable_run", "runs/ghost/results.csv")

    def test_hidden_results_path_is_refused(self, scaling_project) -> None:
        project = _full(scaling_project())
        hidden = project.root / ".secret" / "results.csv"
        _write_results(hidden, [0.5])
        project.entries.append({"results": ".secret/results.csv", "split_hash": SPLIT_HASH})
        self._assert_unknown(project.analyze(), "unreadable_run")

    def test_missing_args_yaml(self, scaling_project) -> None:
        project = _full(scaling_project())
        (project.root / "runs" / "n200_o0_s0" / "args.yaml").unlink()
        self._assert_unknown(project.analyze(), "unreadable_run", "args.yaml")

    def test_metric_column_missing(self, scaling_project) -> None:
        project = _full(scaling_project(), SIZES[:4])
        project.add_run(200, include_metric=False)
        self._assert_unknown(project.analyze(), "unreadable_run", "mAP50-95")

    @pytest.mark.parametrize("task", ["depth", "classify", "<b>other</b>"])
    def test_runs_of_a_task_without_box_metrics_are_refused(self, scaling_project, task: str) -> None:
        project = scaling_project()
        for size in SIZES:
            project.add_run(size, args={"task": task})
        result = project.analyze()
        self._assert_unknown(result, "unreadable_run", "no box metrics")
        assert "other" not in result.metric["reason"]

    def test_data_yaml_outside_project(self, scaling_project) -> None:
        project = _full(scaling_project(), SIZES[:4])
        project.add_run(200, args={"data": "/etc/data.yaml"})
        self._assert_unknown(project.analyze(), "unreadable_run", "data")

    def test_args_without_training_conditions_are_refused(self, scaling_project) -> None:
        project = _full(scaling_project())
        for entry in project.entries:
            args_file = project.root / Path(entry["results"]).parent / "args.yaml"
            args = yaml.safe_load(args_file.read_text())
            args_file.write_text(yaml.safe_dump({"data": args["data"], "seed": args["seed"]}))
        self._assert_unknown(project.analyze(), "incomparable_runs", "missing", "epochs", "imgsz")

    def test_required_condition_missing_in_one_run(self, scaling_project) -> None:
        project = _full(scaling_project(), SIZES[:4])
        project.add_run(200, args={"lr0": None})
        self._assert_unknown(project.analyze(), "incomparable_runs", "lr0")

    def test_missing_evaluator_version(self, scaling_project) -> None:
        project = _full(scaling_project(), SIZES[:4])
        project.add_run(200, evaluator=None)
        self._assert_unknown(project.analyze(), "incomparable_runs", "evaluator", "1 run")

    def test_different_evaluator_versions(self, scaling_project) -> None:
        project = _full(scaling_project(), SIZES[:4])
        project.add_run(200, evaluator={"package": "ultralytics", "version": "8.3.40"})
        self._assert_unknown(project.analyze(), "incomparable_runs", "evaluator")

    def test_a_version_too_long_to_be_one_does_not_tell_the_split(self, scaling_project) -> None:
        project = _full(scaling_project(), SIZES[:4])
        project.add_run(200, args={"split": "test"}, evaluator={"package": "ultralytics", "version": "8.4." + "9" * 5000})
        self._assert_unknown(project.analyze(), "incomparable_runs", "the run's version is unknown")

    def test_evaluator_version_range_is_rejected_by_schema(self, scaling_project) -> None:
        project = _full(scaling_project(), SIZES[:4])
        project.add_run(200, evaluator={"package": "ultralytics", "version": ">=8.3"})
        with pytest.raises(ConfigError):
            project.analyze()

    def test_asymptote_above_one_gives_no_curve(self, scaling_project) -> None:
        result = _repeated(scaling_project(), lambda size: 1.3 - 8 * size ** -0.5).analyze()
        assert result.metric["value"] == {"greater_than": 80}
        assert result.details["fit"] is None and result.curve is None
        assert result.details["fit_unavailable"].startswith("unstable_fit: ")
        assert "100%" in result.details["fit_unavailable"]

    def test_accuracy_falling_with_more_data_is_a_decline_not_a_fit(self, scaling_project) -> None:
        project = _repeated(scaling_project(), lambda size: 0.7 - size / 1000)
        self._assert_unknown(project.analyze(), "non_monotonic_scaling")

    def test_flat_accuracy_gives_d_star_without_a_curve(self, scaling_project) -> None:
        result = _repeated(scaling_project(), lambda size: 0.5).analyze()
        assert result.metric["value"] == {"less_than": 200}
        assert result.details["fit_unavailable"].startswith("unstable_fit")
        assert result.details["holdout"] is None


def _inspect(root: Path) -> dict:
    from datetime import datetime, timezone

    now = datetime(2026, 12, 5, tzinfo=timezone.utc)
    return inspect_project(root, runner=FakeRunner({}), reader=lambda _: None, now=lambda: now,
                           sleep=lambda _: None, system="Linux")


def _sufficiency(report: dict) -> dict:
    return next(m for m in report["metrics"] if m["metric_id"] == "data_sufficiency")


def _log_angle_loss(root: Path, pattern: str) -> None:
    for path in root.glob(pattern):
        rows = path.read_text().splitlines()
        path.write_text("\n".join(row + (",val/angle_loss" if i == 0 else ",0.2") for i, row in enumerate(rows)) + "\n")


class TestConflictingBoxType:
    """args.yaml says detect and results.csv logs a column only an obb run logs, so what was scored is unknown."""

    @pytest.mark.parametrize("pattern", ["runs/*/results.csv", "runs/n200_o0_s1/results.csv"])
    def test_such_runs_give_no_d_star(self, scaling_project, pattern: str) -> None:
        project = _repeated(scaling_project())
        project.write_config()
        assert analyze_scaling(project.root).metric["status"] == "ESTIMATED"
        _log_angle_loss(project.root, pattern)
        result = analyze_scaling(project.root)
        assert (result.metric["value"], result.details["reason_code"]) == (None, "incomparable_runs")
        assert "box type" in result.metric["reason"]

    def test_such_an_analyzed_run_is_not_placed_and_reaches_no_target(self, scaling_project) -> None:
        project = _repeated(scaling_project())
        project.write_config(target_value=0.6)
        run = project.root / "runs" / "analyzed"
        shutil.copytree(project.root / "runs" / "n200_o0_s0", run)
        _write_results(run / "results.csv", [0.5, 0.63, 0.62])
        (project.root / "requirements.txt").write_text("ultralytics==8.4.226\n")
        results = "runs/analyzed/results.csv"
        (project.root / "inspector.yaml").write_text(yaml.safe_dump({
            "version": 1, "run": results,
            "training_runs": [{"results": results, "split_hash": SPLIT_HASH, "evaluator": EVALUATOR}]}))

        def bar() -> dict:
            return inspect_project(project.root, runner=FakeRunner({}), reader=lambda _: None,
                                   sleep=lambda _: None, system="Linux")["progress"]["saturation"]

        assert bar()["target"]["reached"]["source"] == results
        _log_angle_loss(project.root, results)
        placed = bar()
        assert placed["observed"] is None and "box type" in placed["observed_unavailable"]
        assert placed["target"]["reached"] is None


class TestOutOfRange:
    def test_accuracy_outside_unit_interval_is_unreadable(self, scaling_project) -> None:
        project = _full(scaling_project(), (40, 80, 120, 160))
        project.add_run(200, curve=[0.3, 1.2, 0.4])
        result = project.analyze()
        assert result.metric["status"] == "UNKNOWN"
        assert result.metric["reason"].startswith("unreadable_run")
        assert "outside [0, 1]" in result.metric["reason"]


class TestReportIntegration:
    def test_estimate_is_schema_valid_and_rendered(self, scaling_project) -> None:
        project = _repeated(scaling_project())
        project.write_config(target_value=0.55, epsilon=0.05, max_extrapolation=10)
        report = _inspect(project.root)
        assert schema_errors("report.schema.json", report) == []
        assert _sufficiency(report)["status"] == "ESTIMATED"
        assert report["data_scaling"]["holdout"]["held_out_images"] == 200
        markdown = render_markdown(report)
        assert "## Data Saturation" in markdown
        assert "**> 80 images** — doubling from 80 to 200 images gained" in markdown
        assert "holdout" in markdown.lower()
        assert "target 55.0%" in markdown

    def test_undetermined_d_star_is_schema_valid_and_rendered_with_the_fit(self, scaling_project) -> None:
        project = _full(scaling_project())
        project.write_config(epsilon=0.001)
        report = _inspect(project.root)
        assert schema_errors("report.schema.json", report) == []
        markdown = render_markdown(report)
        assert "per doubling): UNKNOWN (undetermined_d_star: " in markdown
        assert "- Fit: A(D) = " in markdown

    def test_d_star_below_the_largest_scale_is_schema_valid_and_rendered(self, scaling_project) -> None:
        project = _repeated(scaling_project(), _nearly_flat)
        project.write_config()
        report = _inspect(project.root)
        assert schema_errors("report.schema.json", report) == []
        assert "**< 200 images**" in render_markdown(report)

    def test_d_star_without_a_curve_is_schema_valid_and_rendered(self, scaling_project) -> None:
        project = _repeated(scaling_project(), lambda size: 0.5)
        project.write_config()
        report = _inspect(project.root)
        assert schema_errors("report.schema.json", report) == []
        markdown = render_markdown(report)
        assert "**< 200 images**" in markdown and "- Fit: not available (unstable_fit" in markdown
        assert report["progress"]["saturation"]["reason"].startswith("unstable_fit")

    def test_holdout_not_run_is_rendered_with_the_fit(self, scaling_project) -> None:
        project = _repeated(scaling_project(), sizes=SIZES[:4])
        project.write_config()
        markdown = render_markdown(_inspect(project.root))
        assert "- Fit: A(D) = " in markdown
        assert "- Holdout: not run (holdout validation needs 5 distinct data scales, found 4)" in markdown

    def test_the_accuracy_at_each_data_size_is_shown(self, scaling_project) -> None:
        """The Metrics table holds one analyzed run, whose value readers had taken for the largest size's."""
        project = _full(scaling_project(), SIZES[:-1])
        project.add_run(200, seed=0, value=0.4645)
        project.add_run(200, seed=1, value=0.4591)
        project.write_config()
        markdown = render_markdown(_inspect(project.root))
        assert "| Images | Runs | `box_map50_95`, mean of each run's best | Lowest–highest run |" in markdown
        assert "| 40 | 1 | 28.38% | — |" in markdown
        assert "| 200 | 2 | 46.18% | 45.91–46.45% |" in markdown

    def test_unconverged_warning_does_not_claim_a_direction(self, scaling_project) -> None:
        project = _full(scaling_project(), SIZES[:-1])
        project.add_run(200, curve=[0.3, 0.35, power_law(200)])
        project.write_config()
        markdown = render_markdown(_inspect(project.root))
        assert "may distort D*" in markdown
        assert "biases D* low" not in markdown

    def test_asymptote_above_one_is_rejected_by_schema(self, scaling_project) -> None:
        project = _full(scaling_project())
        project.write_config()
        report = _inspect(project.root)
        report["data_scaling"]["fit"]["a_inf"] = 1.4
        assert schema_errors("report.schema.json", report)

    def test_refusal_is_schema_valid_and_listed_as_uncomputed(self, scaling_project) -> None:
        project = _full(scaling_project(), SIZES[:3])
        project.write_config()
        report = _inspect(project.root)
        assert schema_errors("report.schema.json", report) == []
        assert report["data_scaling"]["reason_code"] == "insufficient_scales"
        uncomputed = {u["metric_id"]: u for u in report["uncomputed"]}
        assert "insufficient_scales" in uncomputed["data_sufficiency"]["reason"]
        assert "| Images | Runs |" not in render_markdown(report)

    def test_without_scaling_file_the_section_is_null(self, scaling_project) -> None:
        report = _inspect(scaling_project().root)
        assert schema_errors("report.schema.json", report) == []
        assert report["data_scaling"] is None
        uncomputed = {u["metric_id"]: u for u in report["uncomputed"]}
        assert "scaling_runs.yaml" in " ".join(uncomputed["data_sufficiency"]["required_inputs"])
        assert "## Data Saturation" not in render_markdown(report)

    def test_ratio_valued_sufficiency_is_rejected_by_schema(self, scaling_project) -> None:
        project = _full(scaling_project())
        project.write_config()
        report = _inspect(project.root)
        _sufficiency(report)["unit"] = "ratio"
        assert schema_errors("report.schema.json", report)



class TestHostileInput:
    def test_date_seed_is_refused_not_crashed(self, scaling_project) -> None:
        project = _full(scaling_project(), SIZES[:4])
        path = project.add_run(200)
        args_file = project.root / Path(path).parent / "args.yaml"
        args_file.write_text(args_file.read_text().replace("seed: 0", "seed: 2024-01-01"))
        result = project.analyze()
        assert result.details["reason_code"] == "unreadable_run"
        assert "seed" in result.metric["reason"]

    def test_nan_seed_is_refused(self, scaling_project) -> None:
        project = _full(scaling_project(), SIZES[:4])
        path = project.add_run(200)
        args_file = project.root / Path(path).parent / "args.yaml"
        args_file.write_text(args_file.read_text().replace("seed: 0", "seed: .nan"))
        assert project.analyze().details["reason_code"] == "unreadable_run"

    def test_mixed_key_condition_values_are_compared_without_crash(self, scaling_project) -> None:
        project = scaling_project()
        for size in SIZES:
            project.add_run(size, args={"freeze": {1: "a", "b": 2}})
        assert project.analyze().details["fit"] is not None

    def test_recursive_yaml_alias_is_refused_not_crashed(self, scaling_project) -> None:
        project = _full(scaling_project(), SIZES[:4])
        path = project.add_run(200)
        args_file = project.root / Path(path).parent / "args.yaml"
        args_file.write_text(args_file.read_text() + "freeze: &loop [*loop]\n")
        result = project.analyze()
        assert result.details["reason_code"] == "unreadable_run"
        assert "recursive" in result.metric["reason"]

    def test_deeply_nested_argument_is_refused_not_crashed(self, scaling_project) -> None:
        project = _full(scaling_project(), SIZES[:4])
        path = project.add_run(200)
        args_file = project.root / Path(path).parent / "args.yaml"
        chain = ["a0: &a0 [x]"] + [f"a{i}: &a{i} [*a{i - 1}]" for i in range(1, 600)]
        text = args_file.read_text() + "\n".join(f"_{line}" for line in chain[:-1]) + "\n"
        args_file.write_text(text + "freeze: [*a598]\n")
        result = project.analyze()
        assert result.details["reason_code"] == "unreadable_run"
        assert "nested" in result.metric["reason"]

    def test_tiny_epsilon_does_not_overflow(self, scaling_project) -> None:
        result = _repeated(scaling_project()).analyze(epsilon=1e-9)
        assert result.metric["value"] == {"greater_than": 80}
        assert result.curve is not None

    def test_runs_read_before_a_refusal_are_kept(self, scaling_project) -> None:
        project = _full(scaling_project())
        project.entries.append({"results": "runs/ghost/results.csv", "split_hash": SPLIT_HASH})
        details = project.analyze().details
        assert details["distinct_scales"] == 5
        assert len(details["points"]) == 5

    def test_unsafe_argument_names_are_not_echoed(self, scaling_project) -> None:
        project = _full(scaling_project(), SIZES[:4])
        project.add_run(200, args={"sk-live-SECRET value": 1})
        result = project.analyze()
        assert result.details["reason_code"] == "incomparable_runs"
        assert "SECRET" not in result.metric["reason"]
        assert "1 unrecognized" in result.metric["reason"]

    def test_holdout_requires_enough_bootstrap_refits(self, scaling_project, monkeypatch) -> None:
        import scaling_fit

        project = _full(scaling_project())
        original = scaling_fit._bootstrap
        calls = {"n": 0}

        def flaky(points, fit):
            calls["n"] += 1
            fits, noise = original(points, fit)
            return (fits, noise) if calls["n"] == 1 else (fits[:5], noise[:5])

        monkeypatch.setattr(scaling_fit, "_bootstrap", flaky)
        details = project.analyze().details
        assert details["holdout"] is None
        assert "bootstrap" in details["holdout_unavailable"]

    def test_estimate_without_interval_renders(self, scaling_project) -> None:
        project = _full(scaling_project())
        project.write_config(epsilon=0.05, max_extrapolation=10)
        report = _inspect(project.root)
        _sufficiency(report)["uncertainty"] = None
        assert schema_errors("report.schema.json", report) == []
        assert "bootstrap interval" not in render_markdown(report)


SCRATCH_ARGS = {"model": "yolo11n.yaml", "pretrained": False}


class TestDecline:
    def _with_value_at(self, project: ScalingProject, size: int, value: float) -> ScalingProject:
        for scale in SIZES:
            project.add_run(scale, value=value if scale == size else None)
        return project

    def _repeated_with_drop(self, project: ScalingProject, drop: float, spread: float = 0.002,
                            single: tuple[int, ...] = ()) -> ScalingProject:
        """Two runs at every scale but those in single; the 120-image mean is `drop` below the 80-image one."""
        for scale in SIZES:
            base = power_law(80) - drop if scale == 120 else power_law(scale)
            for seed, offset in ((0, 0.0),) if scale in single else ((0, -spread / 2), (1, spread / 2)):
                project.add_run(scale, seed=seed, value=base + offset)
        return project

    def test_a_drop_beyond_the_limit_is_a_decline(self, scaling_project) -> None:
        analysis = self._repeated_with_drop(scaling_project(), 0.02).analyze()
        assert analysis.metric["status"] == "UNKNOWN"
        assert analysis.details["reason_code"] == "non_monotonic_scaling"
        assert analysis.details["decline"] == {"images": 120, "reference_images": 80, "drop_pp": pytest.approx(2.0, abs=1e-3),
                                               "tolerance_pp": pytest.approx(100 * self._limit(0.002), abs=1e-3),
                                               "verdict": "decline"}
        assert analysis.details["fit"] is None and analysis.details["doubling_gain"] is None

    @staticmethod
    def _limit(spread: float) -> float:
        """Two runs at each of five scales: ten pairs, five degrees of freedom, and every scale with the same spread."""
        return max(0.005, t_quantile(1 - 0.05 / 10, 5) * spread / 2 ** 0.5)

    @pytest.mark.parametrize("drop, verdict", [(0.004, None), (0.04, "within_spread"), (0.07, "decline")])
    def test_the_spread_of_the_repeats_widens_the_limit(self, scaling_project, drop: float, verdict: str | None) -> None:
        details = self._repeated_with_drop(scaling_project(), drop, spread=0.02).analyze().details
        assert (details["decline"] or {}).get("verdict") == verdict
        assert (details["reason_code"] == "non_monotonic_scaling") is (verdict == "decline")
        if verdict:
            assert details["decline"]["tolerance_pp"] == pytest.approx(100 * self._limit(0.02), abs=1e-3)

    @pytest.mark.parametrize("wide", [80, 120, 200])
    def test_a_scale_that_varies_more_than_the_others_gets_a_wider_limit(self, scaling_project, wide: int) -> None:
        project = scaling_project()
        for scale in SIZES:
            base, half = power_law(80) - 0.1 if scale == 120 else power_law(scale), 0.02 if scale == wide else 0.002
            project.add_run(scale, seed=0, value=base - half)
            project.add_run(scale, seed=1, value=base + half)
        own, others = 2 * 0.02 ** 2, 2 * 0.002 ** 2
        pooled = (own + 4 * others) / 5
        error = (pooled if wide == 200 else (own + pooled) / 2) ** 0.5
        assert project.analyze().details["decline"]["tolerance_pp"] == pytest.approx(
            100 * t_quantile(1 - 0.05 / 10, 5) * error, abs=1e-3)

    def test_a_drop_within_the_spread_leaves_d_star_and_the_curve_alone(self, scaling_project) -> None:
        project = self._repeated_with_drop(scaling_project(), 0.007, spread=0.004)
        project.write_config()
        report = _inspect(project.root)
        assert schema_errors("report.schema.json", report) == []
        scaling = report["data_scaling"]
        assert scaling["decline"]["verdict"] == "within_spread" and scaling["doubling_gain"] is not None
        assert "unjudged_drop" not in (scaling["fit_unavailable"] or "")
        observation = next(o for o in report["observations"] if o["id"] == "data_scale_drop_within_spread")
        assert observation["severity"] == "INFO" and "the seed" in observation["possible_causes"][0]
        assert "0.70pp" in observation["fact"] and "1.14pp" in observation["fact"]
        assert all(o["id"] not in ("data_scale_decline", "data_scale_drop_unjudged") for o in report["observations"])

    def test_a_drop_within_the_spread_changes_no_result(self, scaling_project) -> None:
        project = _repeated(scaling_project(), lambda size: power_law(160) - 0.008 if size == 200 else power_law(size), 0.008)
        shown, ignored = project.analyze(epsilon=0.02), project.analyze(epsilon=0.02, decline_tolerance=0.5)
        assert shown.details["decline"]["verdict"] == "within_spread" and ignored.details["decline"] is None
        assert shown.metric["status"] == "ESTIMATED" and shown.details["fit"] is not None and shown.curve is not None
        assert shown.metric == ignored.metric
        setting = {"decline": None, "decline_tolerance": None}
        assert {**shown.details, **setting} == {**ignored.details, **setting}

    def test_a_drop_that_is_not_judged_outranks_one_within_the_spread(self, scaling_project) -> None:
        project = scaling_project()
        for scale, value in zip(SIZES, (0.5, 0.6, 0.593, 0.55, 0.62)):
            project.add_run(scale, seed=0, value=value - 0.002)
            if scale != 160:
                project.add_run(scale, seed=1, value=value + 0.002)
        details = project.analyze().details
        assert (details["decline"]["verdict"], details["decline"]["images"]) == ("not_judged", 160)
        assert details["fit"] is None and details["fit_unavailable"].startswith("unjudged_drop: ")

    def test_scales_with_more_runs_weigh_more_in_the_pooled_spread(self, scaling_project) -> None:
        offsets = {40: (-0.01, 0, 0.01, 0.02, -0.02), 80: (-0.001, 0.001), 120: (-0.002, 0, 0.002), 160: (-0.003, 0.003),
                   200: (-0.001, 0, 0.001)}
        project = scaling_project()
        for scale, moved in offsets.items():
            for seed, offset in enumerate(moved):
                project.add_run(scale, seed=seed, value=(power_law(80) - 0.1 if scale == 120 else power_law(scale)) + offset)
        dof = sum(len(moved) - 1 for moved in offsets.values())
        pooled = sum((len(moved) - 1) * statistics.variance(moved) for moved in offsets.values()) / dof
        assert project.analyze().details["decline"]["tolerance_pp"] == pytest.approx(
            100 * t_quantile(1 - 0.05 / 10, dof) * (pooled * (1 / 2 + 1 / 3)) ** 0.5, abs=1e-3)

    @pytest.mark.parametrize("counts", [(5, 5, 5, 5, 2), (5, 2, 2, 5, 5)])
    def test_unequal_run_counts_do_not_assume_an_equal_spread(self, scaling_project, counts: tuple[int, ...]) -> None:
        """Two runs far apart at one scale: the pooled degrees of freedom would trust their spread too much."""
        project = scaling_project()
        for scale, count in zip(SIZES, counts):
            wide = count == 2
            lowered = scale == max(size for size, runs in zip(SIZES, counts) if runs == 2)
            for seed in range(count):
                base = power_law(80) - 0.03 if lowered else power_law(scale)
                project.add_run(scale, seed=seed, value=base + (0.012 if wide else 0.001) * (seed - (count - 1) / 2))
        decline = project.analyze().details["decline"]
        assert decline["verdict"] == "within_spread" and decline["tolerance_pp"] > 5

    def test_equal_means_are_not_a_drop_with_a_tolerance_of_zero(self, scaling_project) -> None:
        project = scaling_project()
        for scale, value, seeds in ((40, 0.1, 3), (80, 0.1, 2), (120, 0.2, 2), (160, 0.3, 2)):
            for seed in range(seeds):
                project.add_run(scale, seed=seed, curve=[value - seed / 100, value])
        assert project.analyze(decline_tolerance=0).details["decline"] is None

    def test_a_drop_at_a_scale_run_once_is_not_judged_but_d_star_is_read(self, scaling_project) -> None:
        project = self._repeated_with_drop(scaling_project(), 0.02, single=(120,))
        project.write_config()
        report = _inspect(project.root)
        assert schema_errors("report.schema.json", report) == []
        scaling = report["data_scaling"]
        assert scaling["decline"]["verdict"] == "not_judged" and scaling["decline"]["tolerance_pp"] == pytest.approx(0.5)
        assert scaling["doubling_gain"]["from_images"] == 80 and scaling["doubling_gain"]["to_images"] == 200
        assert scaling["fit"] is None and scaling["fit_unavailable"].startswith("unjudged_drop: ")
        ids = {o["id"] for o in report["observations"]}
        assert "data_scale_drop_unjudged" in ids and "data_scale_decline" not in ids

    def test_a_decline_between_repeated_scales_outranks_a_drop_that_is_not_judged(self, scaling_project) -> None:
        project = scaling_project()
        for scale, value in zip(SIZES, (0.5, 0.45, 0.6, 0.55, 0.62)):
            project.add_run(scale, seed=0, value=value)
            if scale != 80:
                project.add_run(scale, seed=1, value=value + 0.001)
        decline = project.analyze().details["decline"]
        assert (decline["verdict"], decline["images"], decline["reference_images"]) == ("decline", 160, 120)

    def test_wobble_within_tolerance_is_not_a_decline(self, scaling_project) -> None:
        project = self._with_value_at(scaling_project(), 120, power_law(80) - 0.003)
        analysis = project.analyze()
        assert analysis.details["reason_code"] != "non_monotonic_scaling"
        assert analysis.details["decline"] is None

    def test_tolerance_is_configurable(self, scaling_project) -> None:
        project = self._with_value_at(scaling_project(), 120, power_law(80) - 0.02)
        assert project.analyze(decline_tolerance=0.03).details["decline"] is None

    def _early_peak_at_40(self, project: ScalingProject, args: dict | None = None) -> str:
        """The smallest scale scores highest at epoch 1 of 30, above the next scale, then falls."""
        early = project.add_run(40, curve=[power_law(80) + 0.02] + [power_law(80) - 0.03] * 29, args=args)
        for scale in SIZES[1:]:
            project.add_run(scale, args=args)
        return early

    def test_a_run_that_peaks_in_the_first_window_is_named(self, scaling_project) -> None:
        project = scaling_project()
        early = self._early_peak_at_40(project)
        analysis = project.analyze()
        assert analysis.details["decline"]["verdict"] == "not_judged"
        assert analysis.details["early_peak_runs"] == [early]

    def test_runs_that_peak_later_or_stop_within_the_window_are_not_named(self, scaling_project) -> None:
        project = scaling_project()
        project.add_run(SIZES[0], curve=[power_law(SIZES[0]) * (0.7 + 0.01 * e) for e in range(30)])
        for scale in SIZES[1:]:
            project.add_run(scale)
        assert project.analyze().details["early_peak_runs"] == []

    @pytest.mark.parametrize("later", [0.0, -0.002], ids=["reached_again", "within_delta"])
    def test_a_run_that_reaches_its_early_best_again_is_not_named(self, scaling_project, later: float) -> None:
        project = scaling_project()
        high = power_law(80) + 0.02
        project.add_run(40, curve=[high] + [power_law(80) - 0.03] * 19 + [high + later] * 10)
        for scale in SIZES[1:]:
            project.add_run(scale)
        assert project.analyze().details["early_peak_runs"] == []

    def test_a_run_without_values_after_its_peak_is_not_named(self, scaling_project) -> None:
        project = scaling_project()
        project.add_run(40, curve=[power_law(80) + 0.02] * 10 + [None] * 20)
        for scale in SIZES[1:]:
            project.add_run(scale)
        assert project.analyze().details["early_peak_runs"] == []

    @pytest.mark.parametrize("blank", [0, 20])
    def test_trailing_blank_rows_do_not_hide_an_unconverged_run(self, scaling_project, blank: int) -> None:
        project = scaling_project()
        early = project.add_run(40, curve=[power_law(40) * (0.7 + 0.01 * e) for e in range(30)] + [None] * blank)
        for scale in SIZES[1:]:
            project.add_run(scale)
        details = project.analyze().details
        assert early in details["unconverged_runs"]
        blank_tail = [{"results": early, "last_epoch": 30, "logged_epoch": 50}] if blank else []
        assert details["blank_tail_runs"] == blank_tail

    def test_the_report_says_where_a_run_with_blank_values_is_judged(self, scaling_project) -> None:
        project = scaling_project()
        early = project.add_run(40, curve=[power_law(40) * (0.7 + 0.01 * e) for e in range(30)] + [None] * 20)
        for scale in SIZES[1:]:
            project.add_run(scale)
        project.write_config()
        report = _inspect(project.root)
        assert schema_errors("report.schema.json", report) == []
        assert f"{early} (epoch 30 of 50)" in render_markdown(report)

    def test_an_unknown_estimate_still_says_where_a_blank_run_is_judged(self, scaling_project) -> None:
        project = scaling_project()
        early = project.add_run(40, curve=[power_law(40) * (0.7 + 0.01 * e) for e in range(30)] + [None] * 20)
        project.write_config()
        report = _inspect(project.root)
        markdown = render_markdown(report)
        assert "D*: UNKNOWN" in markdown and f"{early} (epoch 30 of 50)" in markdown

    def test_an_early_peak_without_loaded_weights_is_not_called_a_starting_point(self, scaling_project) -> None:
        project = scaling_project()
        early = self._early_peak_at_40(project, SCRATCH_ARGS)
        project.write_config()
        report = _inspect(project.root)
        assert schema_errors("report.schema.json", report) == []
        assert early in report["data_scaling"]["from_scratch_runs"]
        observation = next(o for o in report["observations"] if o["id"] == "data_scale_drop_unjudged")
        assert "an early high that training lowered" in observation["possible_causes"][0]
        markdown = render_markdown(report)
        assert f"{early} started without loaded weights" in markdown
        assert "weights" not in observation["possible_causes"][0] and "evaluate the starting weights" not in markdown

    def test_the_decline_names_an_early_peak_at_the_smaller_scale_first(self, scaling_project) -> None:
        project = scaling_project()
        early = self._early_peak_at_40(project)
        project.write_config()
        report = _inspect(project.root)
        assert schema_errors("report.schema.json", report) == []
        observation = next(o for o in report["observations"] if o["id"] == "data_scale_drop_unjudged")
        assert observation["possible_causes"][0].startswith(
            "at 40 images, the best epoch is within the first convergence window")
        assert observation["possible_causes"][0].endswith("may come from the starting weights rather than what its data "
                                                          "teaches")
        markdown = render_markdown(report)
        assert (f"1 run(s) scored highest within the first convergence window and never came within delta of it "
                f"again: {early}.") in markdown
        assert "evaluate the starting weights on the same split before training (epoch 0)" in markdown

    def test_a_drop_without_repeats_is_reported_as_not_judged(self, scaling_project) -> None:
        project = self._with_value_at(scaling_project(), 120, power_law(80) - 0.02)
        project.write_config()
        report = inspect_project(project.root, runner=FakeRunner({}), reader=lambda _: None, sleep=lambda _: None,
                                 system="Linux")
        assert schema_errors("report.schema.json", report) == []
        observation = next(o for o in report["observations"] if o["id"] == "data_scale_drop_unjudged")
        assert observation["severity"] == "INFO"
        assert "120" in observation["fact"] and "80" in observation["fact"]
        assert "not judged" in observation["fact"] and "seed" in observation["possible_causes"][0]
        assert observation["verification"].startswith("run every data scale at least 3 times")
        assert all(o["id"] != "data_scale_decline" for o in report["observations"])
        assert any("double descent" in cause for cause in observation["possible_causes"])
        assert "first convergence window" not in " ".join(observation["possible_causes"])
        markdown = render_markdown(report)
        assert "undetermined_d_star" in markdown and "- Fit: not available (unjudged_drop: " in markdown

    def test_a_decline_is_a_warning(self, scaling_project) -> None:
        project = self._repeated_with_drop(scaling_project(), 0.02)
        project.write_config()
        report = _inspect(project.root)
        observation = next(o for o in report["observations"] if o["id"] == "data_scale_decline")
        assert observation["severity"] == "WARNING" and "label errors" in observation["possible_causes"][0]
        assert "non_monotonic_scaling" in render_markdown(report)

    def test_a_decline_of_an_older_report_still_validates(self, scaling_project) -> None:
        project = self._with_value_at(scaling_project(), 120, power_law(80) - 0.02)
        project.write_config()
        report = _inspect(project.root)
        del report["data_scaling"]["decline"]["verdict"]
        assert schema_errors("report.schema.json", report) == []
        assert [o["id"] for o in scaling_observations(report["data_scaling"])] == ["data_scale_decline"]


def test_the_order_of_the_runs_does_not_hide_what_a_run_left_out(scaling_project) -> None:
    project = scaling_project()
    project.label("7 .5 .5 .2 .2\n")
    for path in list((project.root / "datasets/pool/labels/train").glob("*.txt"))[1:]:
        path.unlink()
    for size in SIZES:
        project.add_run(size)
    project.add_run(200, seed=1)
    ghost = {**project.entries[0], "results": "runs/ghost/results.csv"}
    readable, found = project.entries, []
    for entries in ([ghost, *readable], [*readable, ghost]):
        project.entries = entries
        result = project.analyze()
        assert result.details["reason_code"] == "unreadable_run" and "runs/ghost" in result.metric["reason"]
        found.append(result.details)
    assert found[0] == found[1] and found[0]["left_out_images"]


class TestSameClassesHoweverWritten:
    @pytest.mark.parametrize("args", [{"classes": 0}, {"classes": [0, 0]}, {"classes": [0.0]},
                                      {"classes": [0], "single_cls": False}, {"classes": [0], "single_cls": None}])
    def test_runs_that_scored_the_same_classes_are_comparable(self, scaling_project, args: dict) -> None:
        project = scaling_project()
        for size in SIZES:
            for seed in range(2):
                project.add_run(size, seed, value=power_law(size) + seed * 0.001,
                                args=args if (size, seed) == (SIZES[0], 0) else {"classes": [0]})
        result = project.analyze()
        assert result.details["reason_code"] is None, result.metric["reason"]

    @pytest.mark.parametrize(("args", "code"), [({"classes": [1]}, "training conditions differ: classes"), ({}, "classes"),
                                                ({"classes": []}, "class ids"), ({"single_cls": 1}, "single_cls"),
                                                ({"classes": [0], "single_cls": True}, "single_cls")])
    def test_other_or_unclear_classes_are_not(self, scaling_project, args: dict, code: str) -> None:
        project = scaling_project()
        project.names = {0: "obj", 1: "part"}
        for size in SIZES:
            project.add_run(size, args=args if size == SIZES[0] else {"classes": [0]})
        result = project.analyze()
        assert result.details["reason_code"] == "incomparable_runs" and code in result.metric["reason"]

    @pytest.mark.parametrize(("args", "code"), [({}, "incomparable_runs"), ({"classes": [0]}, "incomparable_runs"),
                                                ({"single_cls": True}, None)])
    def test_runs_on_datasets_with_other_numbers_of_classes_are_not_comparable(self, scaling_project, args: dict,
                                                                              code: str | None) -> None:
        project = scaling_project()
        for size in SIZES:
            project.names = {0: "obj"} if size == SIZES[0] else {0: "obj", 1: "part"}
            for seed in range(2):
                project.add_run(size, seed, value=power_law(size) + seed * 0.001, args=args)
        result = project.analyze()
        assert result.details["reason_code"] == code, result.metric["reason"]
        assert code is None or "different numbers of classes (1, 2)" in result.metric["reason"]

    @pytest.mark.parametrize(("classes", "code"), [([0], "incomparable_runs"), ([0, 1], None)])
    def test_merged_classes_are_filtered_by_their_own_ids(self, scaling_project, classes: list[int],
                                                          code: str | None) -> None:
        project = scaling_project()
        split_hash = project.label("0 .5 .5 .2 .2\n1 .3 .3 .2 .2\n")
        for size in SIZES:
            for seed in range(2):
                filtered = {"classes": classes} if size == SIZES[-1] else {}
                project.add_run(size, seed, value=power_law(size) + seed * 0.001, split_hash=split_hash,
                                args={"single_cls": True, **filtered})
        result = project.analyze()
        assert result.details["reason_code"] == code, result.metric["reason"]
        assert code is None or "training conditions differ: classes" in result.metric["reason"]

    @pytest.mark.parametrize("recorded", [True, False])
    def test_a_filter_when_the_yaml_names_fewer_classes_than_the_labels_hold(self, scaling_project, recorded: bool) -> None:
        """The validation label holds only class 1. With one named class its image is left out, so the filter drops nothing, but
        only a record shows that the runs had one named class."""
        project = scaling_project()
        project.label("0 .5 .5 .2 .2\n", val="1 .3 .3 .2 .2\n")
        found = split_hash(project.root, project.root / "datasets/pool/data.yaml", "val")
        for size in SIZES:
            project.add_run(size, split_hash=found.split_hash, args={"classes": [0]} if size == SIZES[-1] else {})
        records = [{"results": entry["results"], "split_hash": found.split_hash, "unnamed_classes": found.unnamed_classes}
                   for entry in project.entries]
        project.write_config()
        result = analyze_scaling(project.root, recorded=RecordedSplits(
            read_records(project.root, records if recorded else []),
            label_evidence(project.root, listed_runs(project.root, ["scaling_runs.yaml"]))))
        assert found.unnamed_classes != "none"
        assert (result.details["reason_code"] == "incomparable_runs") is not recorded
        assert recorded or "records no unnamed_classes for 5 run(s)" in result.metric["reason"]

    def test_a_filter_is_kept_when_the_labels_are_no_longer_those_evaluated(self, scaling_project) -> None:
        project = scaling_project()
        recorded = project.label("0 .5 .5 .2 .2\n")
        for size in SIZES:
            project.add_run(size, split_hash=recorded, args={"classes": [0]} if size == SIZES[-1] else {})
        assert project.analyze().details["reason_code"] != "incomparable_runs"
        project.label("0 .5 .5 .2 .2\n", val="0 .3 .3 .2 .2\n")
        assert "whether the runs kept the same classes is not known" in project.analyze().metric["reason"]

    def test_a_filter_that_drops_a_class_of_the_training_images_is_not_every_class(self, scaling_project) -> None:
        """The evaluated labels hold class 0 alone, but the run trained without the class 1 labels that the others saw."""
        project = scaling_project()
        project.names = {0: "obj", 1: "part"}
        split_hash = project.label("0 .5 .5 .2 .2\n1 .3 .3 .2 .2\n", val="0 .3 .3 .2 .2\n")
        for size in SIZES:
            project.add_run(size, split_hash=split_hash, args={"classes": [0]} if size == SIZES[-1] else {})
        assert "training conditions differ: classes" in project.analyze().metric["reason"]

    def test_one_filter_on_every_run_is_the_same_whatever_their_images_hold(self, scaling_project) -> None:
        """The images of the smallest scale hold no label that the filter drops; those of the larger ones do."""
        project = scaling_project()
        project.names = {0: "obj", 1: "part"}
        split_hash = project.label("0 .5 .5 .2 .2\n")
        for index in range(SIZES[0], POOL):
            (project.root / f"datasets/pool/labels/train/img_{index:04d}.txt").write_text("0 .5 .5 .2 .2\n1 .3 .3 .2 .2\n")
        for size in SIZES:
            for seed in range(2):
                project.add_run(size, seed, value=power_law(size) + seed * 0.001, split_hash=split_hash, args={"classes": [0]})
        result = project.analyze()
        assert result.details["reason_code"] is None, result.metric["reason"]

    def test_one_evaluator_version_written_in_two_ways_is_one(self, scaling_project) -> None:
        project = scaling_project()
        for size in SIZES:
            for seed, version in enumerate(("8.4.226", "8.4.226.0")):
                project.add_run(size, seed, value=power_law(size) + seed * 0.001,
                                evaluator={"package": "ultralytics", "version": version})
        result = project.analyze()
        assert result.details["reason_code"] is None, result.metric["reason"]

    @pytest.mark.parametrize("classes", [[0, 1], [1, 0, 1], [0, 1, 2]])
    def test_a_filter_that_keeps_every_class_is_none(self, scaling_project, classes: list[int]) -> None:
        project = scaling_project()
        project.names = {0: "obj", 1: "part"}
        split_hash = project.label("0 .5 .5 .2 .2\n1 .3 .3 .2 .2\n")
        for size in SIZES:
            for seed in range(2):
                project.add_run(size, seed, value=power_law(size) + seed * 0.001, split_hash=split_hash,
                                args={"classes": classes} if (size, seed) == (SIZES[0], 0) else {})
        result = project.analyze()
        assert result.details["reason_code"] is None, result.metric["reason"]
