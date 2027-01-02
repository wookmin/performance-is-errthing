"""Which files are training runs, and which of several is analyzed when none is named. Found on public projects
(docs/validation/external-projects.md): a clone gives every file the same time, and results.csv is also the name of other tables."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest
from common import ConfigError, schema_errors
from generate_report import render_markdown
from run_choice import choose_run, is_ultralytics_log
from test_progress import _inspect
from test_report import _metric

RUNS = "runs/detect"
TABLE = "chip,tension,bubbles\nT87,50,3.8\n"
CLONED = 1_790_000_000
FIXTURES = Path(__file__).parent / "fixtures" / "frameworks"


def _add_runs(root: Path, *names: str, epochs: int | None = None) -> None:
    for name in names:
        shutil.copytree(root / RUNS / "train", root / RUNS / name)
        if epochs is not None:
            log = root / RUNS / name / "results.csv"
            log.write_text("\n".join(log.read_text(encoding="utf-8").splitlines()[:epochs + 1]) + "\n", encoding="utf-8")


def _set_times(root: Path, trained_for: float = 600, **seconds: float) -> None:
    """Give runs the time at which they ended; training writes args.yaml as it starts."""
    for name, second in seconds.items():
        run = root / RUNS / name
        os.utime(run / "results.csv", (CLONED + second, CLONED + second))
        os.utime(run / "args.yaml", (CLONED + second - trained_for, CLONED + second - trained_for))


def _clone(root: Path) -> None:
    for file in root.rglob("*"):
        if file.is_file():
            os.utime(file, (CLONED, CLONED))


def _observation(report: dict, name: str) -> dict | None:
    return next((o for o in report["observations"] if o["id"] == name), None)


class TestTimesThatDoNotTell:
    def test_the_highest_number_is_taken_and_not_called_the_newest(self, make_project) -> None:
        root = make_project()
        _add_runs(root, "train2", "train9", "train10")
        _clone(root)
        report = _inspect(root)
        assert schema_errors("report.schema.json", report) == []
        assert report["framework"]["source"] == f"{RUNS}/train10/results.csv"
        assert report["framework"]["selected_by"] == "highest_number"
        markdown = render_markdown(report)
        assert "the most recently modified" not in markdown
        assert f"`{RUNS}/train10/results.csv`, the highest-numbered run, since the file times do not tell which is the newest" in markdown

    def test_the_reader_is_warned_and_given_the_runs_to_choose_from(self, make_project) -> None:
        root = make_project()
        _add_runs(root, *(f"train{n}" for n in range(2, 9)))
        _clone(root)
        report = _inspect(root)
        warning = _observation(report, "newest_run_unknown")
        assert warning is not None and warning["severity"] == "WARNING"
        assert "8 training runs were found" in warning["fact"]
        assert f"{RUNS}/train/results.csv" in warning["fact"] and "5 more" in warning["fact"]
        assert "--run" in warning["verification"] and "inspector.yaml" in warning["verification"]
        assert _observation(report, "multiple_runs") is None

    def test_a_trial_run_is_not_taken_for_the_result(self, make_project) -> None:
        root = make_project()
        _add_runs(root, "zz_smoke", epochs=1)
        _clone(root)
        report = _inspect(root)
        assert report["framework"]["source"] == f"{RUNS}/train/results.csv"
        assert report["framework"]["selected_by"] == "largest_log"
        markdown = render_markdown(report)
        assert "the longest log among the runs that no name shows to be older, since the file times do not tell which is the newest" in markdown
        assert "highest-numbered" not in markdown
        assert _observation(report, "newest_run_unknown") is not None

    def test_a_run_trained_after_the_copy_is_the_newest(self, make_project) -> None:
        root = make_project()
        _add_runs(root, "train3", "train10")
        _clone(root)
        _set_times(root, train3=3600)
        framework = _inspect(root)["framework"]
        assert (framework["source"], framework["selected_by"]) == (f"{RUNS}/train3/results.csv", "newest_modified")

    def test_runs_copied_one_after_another_are_all_undated(self, make_project) -> None:
        root = make_project()
        _add_runs(root, "train2", "train3", "train4", "train5")
        _set_times(root, train5=-60, train4=0, train3=6, train2=12, train=18)
        report = _inspect(root)
        assert report["framework"]["source"] == f"{RUNS}/train4/results.csv"
        assert "5 training runs were found" in _observation(report, "newest_run_unknown")["fact"]
        assert "which of these 4" in _observation(report, "newest_run_unknown")["fact"]

    @pytest.mark.parametrize("seconds", [0, 2, -2, 9.5])
    def test_a_slow_copy_is_known_by_the_times_within_a_run(self, make_project, seconds: float) -> None:
        root = make_project()
        _add_runs(root, "train2", "train10")
        _set_times(root, seconds, train=40, train2=60, train10=20)
        report = _inspect(root)
        assert (report["framework"]["source"], report["framework"]["selected_by"]) == (
            f"{RUNS}/train10/results.csv", "highest_number")
        assert "which of these 3" in _observation(report, "newest_run_unknown")["fact"]

    def test_a_copied_run_without_others_needs_no_warning(self, make_project) -> None:
        root = make_project()
        _clone(root)
        report = _inspect(root)
        assert report["framework"]["selected_by"] == "newest_modified"
        assert _observation(report, "newest_run_unknown") is None

    def test_times_apart_tell_the_newest(self, make_project) -> None:
        root = make_project()
        _add_runs(root, "train2")
        _set_times(root, train2=0, train=10)
        report = _inspect(root)
        assert (report["framework"]["source"], report["framework"]["selected_by"]) == (
            f"{RUNS}/train/results.csv", "newest_modified")
        assert _observation(report, "multiple_runs") is not None and _observation(report, "newest_run_unknown") is None

    def test_a_named_run_gets_no_warning(self, make_project) -> None:
        root = make_project(inspector_config={"version": 1, "run": f"{RUNS}/train"})
        _add_runs(root, "train2")
        _clone(root)
        report = _inspect(root)
        assert report["framework"]["selected_by"] == "inspector_yaml"
        assert _observation(report, "newest_run_unknown") is None

    def test_an_unreadable_folder_is_still_named(self, make_project, deny) -> None:
        root = make_project()
        _add_runs(root, "train2", "train3", "train4")
        _clone(root)
        deny(root / RUNS / "train4", 0)
        report = _inspect(root)
        assert report["framework"]["source"] == f"{RUNS}/train3/results.csv"
        assert report["framework"]["unreadable_paths"] == [f"{RUNS}/train4"]
        assert _observation(report, "run_search_incomplete") and _observation(report, "newest_run_unknown")

    @pytest.mark.parametrize("names, chosen, how", [
        (("train", "train2", "train26", "train5"), "train26", "highest_number"),
        (("run1/train", "run3/train", "run2/train"), "run3/train", "highest_number"),
        (("20241206_224725", "20241207_004725"), "20241207_004725", "highest_number"),
        (("yolov8n", "yolov8n2"), "yolov8n2", "highest_number"),
        (("fold_9", "fold_10"), "fold_10", "highest_number"),
        (("detect/train11", "obb/train3"), "detect/train11", "largest_log"),
        (("a/train2", "b/train1"), "a/train2", "largest_log"),
        (("train2", "nested/train3"), "train2", "largest_log"),
        (("train", "train-2", "train-10"), "train-10", "highest_number"),
        (("my_model", "my_model3"), "my_model3", "highest_number"),
        (("results_v2", "results_v10"), "results_v10", "highest_number"),
        (("2026-01-02/10-30-15", "2026-01-02/09-59-59"), "2026-01-02/10-30-15", "highest_number"),
        (("1", "2", "10"), "10", "highest_number"),
        (("seg_320", "seg_640", "seg_960"), "seg_640", "largest_log"),
        (("320", "640", "960"), "640", "largest_log"),
        (("maskrcnn-r50-dc5", "maskrcnn-r101-dc5"), "maskrcnn-r50-dc5", "largest_log"),
        (("yolov8n", "yolov8s", "yolo11n"), "yolov8n", "largest_log"),
        (("batch16", "batch32"), "batch16", "largest_log"),
        (("n200_s0", "n200_s1"), "n200_s0", "largest_log"),
    ])
    def test_only_runs_named_alike_are_ordered_by_number(self, tmp_path: Path, names, chosen: str, how: str) -> None:
        for name in names:
            log = tmp_path / name / "results.csv"
            log.parent.mkdir(parents=True)
            log.write_text("epoch,train/box_loss\n" + "1,1\n" * (9 if name == chosen and how == "largest_log" else 1), encoding="utf-8")
        _clone(tmp_path)
        choice = choose_run([tmp_path / name / "results.csv" for name in names])
        assert choice is not None and (choice.path, choice.selected_by) == (tmp_path / chosen / "results.csv", how)
        assert len(choice.undated) == len(names)

    @pytest.mark.parametrize("names, longest, chosen", [
        (("detect/train", "detect/train5", "folds/fold_1", "folds/fold_3"), "detect/train", {"detect/train5", "folds/fold_3"}),
        (("seed_1/round_1", "seed_1/round_2", "seed_2/round_1", "seed_2/round_2", "trial"), "seed_1/round_1", {"seed_2/round_2"}),
    ])
    def test_an_earlier_run_of_a_series_is_never_taken(self, tmp_path: Path, names, longest: str, chosen: set[str]) -> None:
        for name in names:
            log = tmp_path / name / "results.csv"
            log.parent.mkdir(parents=True)
            log.write_text("epoch,train/box_loss\n" + "1,1\n" * {longest: 90, "trial": 1}.get(name, 9), encoding="utf-8")
        _clone(tmp_path)
        choice = choose_run([tmp_path / name / "results.csv" for name in names])
        assert choice is not None and choice.selected_by == "largest_log"
        assert choice.path.parent.relative_to(tmp_path).as_posix() in chosen
        assert len(choice.undated) == len(names)

    def test_logs_of_one_length_are_taken_by_their_names_read_as_numbers(self, tmp_path: Path) -> None:
        for name in ("n80_s0", "n200_s0", "n9_s1"):
            (tmp_path / name).mkdir()
            (tmp_path / name / "results.csv").write_text("epoch,train/box_loss\n1,1\n", encoding="utf-8")
        _clone(tmp_path)
        choice = choose_run(tmp_path.glob("*/results.csv"))
        assert choice is not None and (choice.path.parent.name, choice.selected_by) == ("n200_s0", "largest_log")

    def test_no_run_is_no_choice(self) -> None:
        assert choose_run([]) is None


class TestOtherTablesNamedResultsCsv:
    def test_a_newer_table_does_not_hide_the_run(self, make_project) -> None:
        root = make_project()
        (root / "results").mkdir()
        (root / "results/results.csv").write_text(TABLE, encoding="utf-8")
        _set_times(root, train=0)
        report = _inspect(root)
        assert report["framework"]["source"] == f"{RUNS}/train/results.csv"
        assert report["framework"]["detected"]["ultralytics"] == 1
        assert _metric(report, "box_map50_95")["status"] == "MEASURED"
        assert not {"multiple_runs", "newest_run_unknown"} & {o["id"] for o in report["observations"]}

    def test_a_project_with_only_a_table_has_no_run(self, tmp_path: Path) -> None:
        (tmp_path / "results.csv").write_text(TABLE, encoding="utf-8")
        report = _inspect(tmp_path)
        assert report["framework"]["selected_by"] == "none" and report["framework"]["detected"]["ultralytics"] == 0
        assert _metric(report, "box_map50_95")["reason"] == "no results.csv from a training run found in the project"

    def test_a_table_named_as_the_run_is_refused(self, make_project) -> None:
        root = make_project(inspector_config={"version": 1, "run": "results"})
        (root / "results").mkdir()
        (root / "results/results.csv").write_text(TABLE, encoding="utf-8")
        with pytest.raises(ConfigError, match="no run file"):
            _inspect(root)
        (root / "inspector.yaml").write_text("version: 1\nrun: results/results.csv\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="is not a run file: its columns are not those of a training log"):
            _inspect(root)

    def test_a_table_beside_a_log_of_another_framework_is_passed_over(self, tmp_path: Path) -> None:
        shutil.copytree(FIXTURES / "detectron2" / "output", tmp_path / "output")
        (tmp_path / "output/results.csv").write_text(TABLE, encoding="utf-8")
        (tmp_path / "inspector.yaml").write_text("version: 1\nrun: output\n", encoding="utf-8")
        assert _inspect(tmp_path)["framework"]["name"] == "detectron2"

    @pytest.mark.parametrize("header, is_log", [
        ("epoch,time,train/box_loss,metrics/mAP50-95(B)", True),
        ("               epoch,      train/box_loss,   metrics/mAP_0.5", True),
        ("\ufeffepoch;metrics/mAP50(B)", True),
        ('"epoch","metrics/recall(B)"', True),
        ("epoch,train/box_loss,x/lr0", True),
        ("epoch,train/box_loss,lr/pg0", True),
        ("epoch,train/loss,test/loss,lr/0", True),
        ("epoch,minutes,lr,train/loss_classifier,val/box_mAP50_95", False),
        ("step,train/loss,val/loss", False),
        ("", True),
        ("\n", True),
        ("epoch,lr,loss,map50,map50_95", False),
        ("image,data/train/count", False),
        ("exp_id,weights,map50_95", False),
    ])
    def test_a_log_is_known_by_the_columns_it_logs(self, tmp_path: Path, header: str, is_log: bool) -> None:
        file = tmp_path / "results.csv"
        file.write_text(header + "\n1,2,3\n" if header.strip() else header, encoding="utf-8")
        assert is_ultralytics_log(file) is is_log

    def test_a_damaged_log_beside_its_args_yaml_keeps_its_reason(self, make_project) -> None:
        root = make_project()
        (root / RUNS / "train/results.csv").write_text("damaged\n1\n", encoding="utf-8")
        report = _inspect(root)
        assert report["framework"]["source"] == f"{RUNS}/train/results.csv"
        assert _metric(report, "box_map50_95")["status"] == "UNKNOWN"

    def test_a_file_that_may_not_be_read_can_be_a_run(self, make_project, deny) -> None:
        root = make_project(include_args=False)
        deny(root / RUNS / "train/results.csv")
        assert is_ultralytics_log(root / RUNS / "train/results.csv")


class TestCopiesOfALog:
    """A results.csv that was copied on its own, for example into a folder for deployment, is no run of its own."""

    @staticmethod
    def _copy(root: Path, to: str, args: bool = False) -> None:
        (root / to).mkdir(parents=True)
        for name in ("results.csv", *(["args.yaml"] if args else [])):
            shutil.copy2(root / RUNS / "train" / name, root / to / name)

    def test_a_copy_without_settings_is_not_counted(self, make_project) -> None:
        root = make_project()
        self._copy(root, f"{RUNS}/train/deploy")
        os.utime(root / RUNS / "train/deploy/results.csv", (CLONED + 9 ** 9, CLONED + 9 ** 9))
        report = _inspect(root)
        assert report["framework"]["source"] == f"{RUNS}/train/results.csv"
        assert report["framework"]["detected"]["ultralytics"] == 1
        assert not {"multiple_runs", "newest_run_unknown"} & {o["id"] for o in report["observations"]}

    def test_a_run_with_the_same_values_and_its_settings_is_one(self, make_project) -> None:
        root = make_project()
        self._copy(root, f"{RUNS}/train2", args=True)
        assert _inspect(root)["framework"]["detected"]["ultralytics"] == 2

    def test_another_log_without_settings_is_one(self, make_project) -> None:
        root = make_project()
        self._copy(root, f"{RUNS}/train2")
        log = root / RUNS / "train2/results.csv"
        log.write_text("\n".join(log.read_text(encoding="utf-8").splitlines()[:-1]) + "\n", encoding="utf-8")
        assert _inspect(root)["framework"]["detected"]["ultralytics"] == 2

    def test_a_copy_whose_run_is_gone_is_read(self, make_project) -> None:
        root = make_project(include_args=False)
        self._copy(root, "deploy")
        shutil.rmtree(root / RUNS / "train")
        assert _inspect(root)["framework"]["source"] == "deploy/results.csv"

    def test_it_can_still_be_named(self, make_project) -> None:
        root = make_project()
        self._copy(root, "deploy")
        assert _inspect(root, run="deploy")["framework"]["source"] == "deploy/results.csv"
