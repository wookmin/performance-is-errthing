"""Faults found on public projects that were not made for the tool (docs/validation/external-projects.md), rebuilt here
without any of their files."""

from __future__ import annotations

import codecs
import inspect
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from analyze_dataset import analyze_dataset
from common import schema_errors
from conftest import rising_curve
from generate_report import render_markdown
from profile_hardware import training_device
from scan_project import walk_project
from test_progress import _inspect
from test_report import _metric

RUN = "runs/detect/train"
SCRIPT = Path(__file__).parents[1] / "skills" / "performance-is-errthing" / "scripts" / "run_inspection.py"
YOLOV5_COLUMNS = ("epoch", "train/box_loss", "train/obj_loss", "train/cls_loss", "metrics/precision", "metrics/recall",
                  "metrics/mAP_0.5", "metrics/mAP_0.5:0.95", "val/box_loss", "val/obj_loss", "val/cls_loss", "x/lr0")


def _count_from_zero(root: Path) -> None:
    path = root / RUN / "results.csv"
    header, *lines = path.read_text(encoding="utf-8").splitlines()
    assert header.split(",")[0].strip() == "epoch"
    shifted = [",".join([str(int(float(first)) - 1), rest]) for first, rest in (line.split(",", 1) for line in lines)]
    path.write_text("\n".join([header, *shifted]) + "\n", encoding="utf-8")


class TestEpochsCountedFromZero:
    """Early ultralytics 8.0 releases number the first epoch 0."""

    def test_the_inspection_ends_with_a_valid_report(self, make_project) -> None:
        root = make_project()
        _count_from_zero(root)
        done = subprocess.run([sys.executable, str(SCRIPT), "--project", str(root), "--json", "--gpu-samples", "1"],
                              check=False, capture_output=True, text=True, encoding="utf-8")
        assert done.returncode == 0, done.stderr
        assert schema_errors("report.schema.json", json.loads(done.stdout)) == []

    @pytest.mark.parametrize("curve", [None, rising_curve()], ids=["plateau", "rising"])
    def test_the_report_is_that_of_the_same_run_counted_from_one(self, make_project, curve) -> None:
        root = make_project(**({} if curve is None else {"map50_95": curve}))
        expected = _inspect(root)
        _count_from_zero(root)
        report = _inspect(root)
        assert "from 0" in report["progress"]["training"].pop("epoch_note")
        for part in ("metrics", "progress", "observations"):
            assert report[part] == expected[part]

    def test_the_reader_is_told_that_the_numbers_differ_from_the_file(self, make_project) -> None:
        root = make_project(map50_95=rising_curve())
        note = "results.csv counts epochs from 0 and this report from 1: its epoch 30 is epoch 29 in the file"
        assert note not in render_markdown(_inspect(root))
        _count_from_zero(root)
        markdown = render_markdown(_inspect(root))
        assert "(epoch 30 of 30," in markdown
        assert note in markdown

    def test_a_zero_further_down_is_also_a_count_from_zero(self, make_project) -> None:
        root = make_project()
        _count_from_zero(root)
        path = root / RUN / "results.csv"
        header, first, second, *rest = path.read_text(encoding="utf-8").splitlines()
        path.write_text("\n".join([header, second, first, *rest]) + "\n", encoding="utf-8")
        report = _inspect(root)
        assert schema_errors("report.schema.json", report) == []
        assert report["progress"]["training"]["start"]["epoch"] == 2

    @pytest.mark.parametrize("epoch", ["-1", "0.5"])
    def test_an_epoch_that_counts_nothing_is_refused_with_its_line(self, make_project, epoch: str) -> None:
        root = make_project()
        path = root / RUN / "results.csv"
        header, first, *rest = path.read_text(encoding="utf-8").splitlines()
        path.write_text("\n".join([header, f"{epoch}," + first.split(",", 1)[1], *rest]) + "\n", encoding="utf-8")
        report = _inspect(root)
        assert schema_errors("report.schema.json", report) == []
        assert _metric(report, "box_map50_95")["reason"] == "results.csv line 2 has an epoch that is not a whole number from 0"


class TestUtf16Requirements:
    """pip freeze > requirements.txt in Windows PowerShell 5 writes UTF-16 with a byte order mark, which pip reads."""

    @pytest.mark.parametrize("encoding, mark", [("utf-16-le", codecs.BOM_UTF16_LE), ("utf-16-be", codecs.BOM_UTF16_BE)])
    def test_pinned_versions_are_read(self, make_project, encoding: str, mark: bytes) -> None:
        root = make_project(lockfile=None)
        pins = "PyYAML==6.0.2\r\ntorch==2.5.1\r\nultralytics==8.3.141\r\n"
        (root / "requirements.txt").write_bytes(pins.encode("utf-8"))
        expected = _inspect(root)
        assert _metric(expected, "runtime_compatibility")["status"] != "UNKNOWN"
        assert expected["framework"]["evaluator"] == {"package": "ultralytics", "version": "8.3.141"}
        (root / "requirements.txt").write_bytes(mark + pins.encode(encoding))
        report = _inspect(root)
        assert report["framework"] == expected["framework"]
        assert _metric(report, "runtime_compatibility") == _metric(expected, "runtime_compatibility")

    def test_a_file_cut_in_the_middle_of_a_character_names_no_version(self, make_project) -> None:
        root = make_project(lockfile=None)
        (root / "requirements.txt").write_bytes(codecs.BOM_UTF16_LE + "ultralytics>=8".encode("utf-16-le") + b"\x2e")
        assert _metric(_inspect(root), "runtime_compatibility")["status"] == "UNKNOWN"


@pytest.mark.parametrize("device, label", [
    ("cuda", "cuda:0"), ("0", "cuda:0"), (0, "cuda:0"), ("cuda:1", "cuda:1"), ("0,1", "cuda:0,cuda:1"),
    ([0, 1], "cuda:0,cuda:1"), (["0", "1"], "cuda:0,cuda:1"), ([3], "cuda:3"), ("[0, 1]", "cuda:0,cuda:1"),
    ("cuda:0,cuda:1", "cuda:0,cuda:1"), ("CPU", "cpu"), ("mps", "mps"),
    ("npu:0", "unrecognized device setting"), ("-1", "unrecognized device setting"),
    ([], "unrecognized device setting"), ("/home/someone", "unrecognized device setting"),
])
def test_the_training_device_is_named_as_ultralytics_reads_it(device, label: str) -> None:
    assert training_device({"device": device}, {})["label"] == label


def _yolov5(root: Path, args: bool = False) -> Path:
    run = root / RUN
    rows = [[epoch, .05, .02, .01, .6, .5, .5 + epoch / 100, .3 + epoch / 100, .04, .02, .01, .01] for epoch in range(20)]
    lines = [",".join(f"{name:>20}" for name in YOLOV5_COLUMNS), *(",".join(f"{v:>20}" for v in row) for row in rows)]
    (run / "results.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (run / "opt.yaml").write_text(yaml.safe_dump({"weights": "yolov5s.pt", "data": "data.yaml", "epochs": 20}), encoding="utf-8")
    if not args:
        (run / "args.yaml").unlink()
    return root


class TestYolov5Results:
    """YOLOv5, and the YOLOv7 and YOLOv9 code derived from it, also write a results.csv, with other columns."""

    def test_the_report_says_what_wrote_the_file(self, make_project) -> None:
        report = _inspect(_yolov5(make_project()))
        for metric_id in ("box_map50_95", "box_map50", "training_convergence"):
            metric = _metric(report, metric_id)
            assert metric["status"] == "UNKNOWN"
            assert "YOLOv5" in metric["reason"] and "not supported" in metric["reason"]
            assert "missing" not in metric["reason"]
        assert "YOLOv5" in report["progress"]["training"]["reason"]
        assert schema_errors("report.schema.json", report) == []

    def test_nothing_is_said_of_columns_and_settings_that_are_not_there(self, make_project) -> None:
        markdown = render_markdown(_inspect(_yolov5(make_project())))
        assert "names no task" not in markdown
        assert "The run's results.csv has the columns of YOLOv5" in markdown
        assert "are read from metrics/mAP50-95(B)" not in markdown

    def test_an_ultralytics_file_without_the_column_keeps_its_reason(self, make_project) -> None:
        report = _inspect(make_project(include_map50_95_column=False))
        assert _metric(report, "box_map50_95")["reason"] == (
            "primary metric column 'metrics/mAP50-95(B)' is missing or empty in results.csv")


def test_a_run_without_args_yaml_is_not_said_to_have_one(make_project) -> None:
    note = _inspect(make_project(include_args=False))["framework"]["task_note"]
    assert note.startswith("the project holds no args.yaml of the run, and results.csv has no column")


class TestDatasetPathFromTheWorkingDirectory:
    """Ultralytics looks for a relative path of the dataset YAML from where training was started, usually the project."""

    FOLD = "folds/fold1"

    def _fold(self, root: Path, base: str, same: bool = True) -> None:
        for split, pictures in (("train", ("a", "b")), ("val", ("a" if same else "c",))):
            for name in pictures:
                image = root / base / split / "images" / f"{split}_{name}.jpg"
                image.parent.mkdir(parents=True, exist_ok=True)
                image.write_bytes(name.encode())
                label = root / base / split / "labels" / f"{split}_{name}.txt"
                label.parent.mkdir(parents=True, exist_ok=True)
                label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    def _yaml(self, root: Path, path: str | None, where: str = FOLD) -> Path:
        content = {"train": "train/images", "val": "val/images", "names": ["piece"]} | ({"path": path} if path else {})
        file = root / where / "data.yaml"
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(yaml.safe_dump(content), encoding="utf-8")
        return file

    def test_a_path_from_the_project_is_found_and_its_leak_reported(self, make_project) -> None:
        root = make_project()
        self._fold(root, self.FOLD)
        self._yaml(root, self.FOLD)
        args = root / RUN / "args.yaml"
        args.write_text(yaml.safe_dump(yaml.safe_load(args.read_text(encoding="utf-8")) | {"data": f"{self.FOLD}/data.yaml"}), encoding="utf-8")
        report = _inspect(root)
        assert report["data_profile"]["splits"]["train"]["images"] == 2
        assert [(f["check"], f["count"]) for f in report["leakage_findings"]] == [("exact_duplicate", 1)]

    def test_it_has_the_hash_of_the_same_dataset_without_a_path(self, tmp_path: Path) -> None:
        self._fold(tmp_path, self.FOLD)
        expected = analyze_dataset(tmp_path, self._yaml(tmp_path, None)).val_split_hash
        assert expected and analyze_dataset(tmp_path, self._yaml(tmp_path, self.FOLD)).val_split_hash == expected

    def test_a_path_from_the_file_is_still_found(self, tmp_path: Path) -> None:
        self._fold(tmp_path, self.FOLD)
        assert analyze_dataset(tmp_path, self._yaml(tmp_path, "../folds/fold1", where="configs")).profile

    def test_two_datasets_that_fit_are_not_chosen_between(self, tmp_path: Path) -> None:
        self._fold(tmp_path, "data")
        self._fold(tmp_path, "configs/data", same=False)
        found = analyze_dataset(tmp_path, self._yaml(tmp_path, "data", where="configs"))
        assert found.profile is None and found.val_split_hash is None
        assert found.reason == ("dataset path in data.yaml leads to 2 folders with its splits, counted from different folders "
                                "of the project, and which of them a run reads is not known")

    def test_a_split_that_is_gone_is_named_from_the_folder_that_has_the_other(self, tmp_path: Path) -> None:
        self._fold(tmp_path, self.FOLD)
        file = self._yaml(tmp_path, self.FOLD)
        shutil.rmtree(tmp_path / self.FOLD / "val")
        found = analyze_dataset(tmp_path, file)
        assert found.reason == "val split path in data.yaml does not exist"

    def test_two_spellings_of_one_folder_are_one(self, tmp_path: Path) -> None:
        self._fold(tmp_path, self.FOLD)
        assert analyze_dataset(tmp_path, self._yaml(tmp_path, ".", where=".")).reason.endswith("does not exist")
        assert analyze_dataset(tmp_path, self._yaml(tmp_path, self.FOLD, where=".")).profile

    def test_a_path_that_leads_nowhere_keeps_its_reason(self, tmp_path: Path) -> None:
        assert analyze_dataset(tmp_path, self._yaml(tmp_path, "gone")).reason == "train split path in data.yaml does not exist"
        outside = analyze_dataset(tmp_path, self._yaml(tmp_path, "../../../elsewhere"))
        assert outside.reason == "dataset path in data.yaml is outside the project root"


class TestProjectInASubfolder:
    """Training was started in a folder of the repository, so its relative paths count from there."""

    HOME = "app/detector"

    def _project(self, make_project, data: str = "train_data/dataset.yaml", same: bool = True) -> Path:
        root = make_project()
        home = root / self.HOME
        home.mkdir(parents=True)
        shutil.move(root / "runs", home / "runs")
        shutil.rmtree(root / "datasets")
        (root / "data.yaml").unlink()
        TestDatasetPathFromTheWorkingDirectory()._fold(home, "train_data", same)
        TestDatasetPathFromTheWorkingDirectory()._yaml(home, "train_data", where="train_data").rename(home / "train_data/dataset.yaml")
        args = home / RUN / "args.yaml"
        args.write_text(yaml.safe_dump(yaml.safe_load(args.read_text(encoding="utf-8")) | {"data": data}), encoding="utf-8")
        return root

    def test_the_dataset_is_found_and_known_to_be_the_runs(self, make_project) -> None:
        report = _inspect(self._project(make_project))
        assert report["data_profile"]["source"] == f"{self.HOME}/train_data/dataset.yaml"
        assert report["data_profile"]["splits"]["train"]["images"] == 2
        [finding] = report["leakage_findings"]
        assert (finding["check"], finding["run_dataset"]) == ("exact_duplicate", True)
        assert "dataset_not_named_by_run" not in {o["id"] for o in report["observations"]}

    def test_it_reads_as_the_subfolder_does_on_its_own(self, make_project) -> None:
        root = self._project(make_project)
        whole, alone = _inspect(root), _inspect(root / self.HOME)
        for part in ("splits", "class_counts", "val_split_hash"):
            assert whole["data_profile"][part] == alone["data_profile"][part]

    def test_a_dataset_the_run_does_not_name_is_not_passed_off_as_its_own(self, make_project) -> None:
        report = _inspect(self._project(make_project, data="train_data_new/dataset.yaml"))
        assert report["data_profile"] is not None
        note = next(o for o in report["observations"] if o["id"] == "dataset_not_named_by_run")
        assert note["severity"] == "INFO" and "train_data/dataset.yaml" in note["fact"]
        assert schema_errors("report.schema.json", report) == []

    @pytest.mark.parametrize("folder", ["C:\\Users\\someone\\", "C: someone\\data/", "\\\\host\\someone\\", "/home/someone/"])
    def test_a_path_of_another_computer_is_named_without_its_folders(self, make_project, folder: str) -> None:
        root = make_project()
        args = root / RUN / "args.yaml"
        settings = yaml.safe_load(args.read_text(encoding="utf-8"))
        args.write_text(yaml.safe_dump({**settings, "data": f"{folder}data.yaml", "model": f"{folder}best.pt"}), encoding="utf-8")
        report = _inspect(root)
        note = next(o for o in report["observations"] if o["id"] == "dataset_not_named_by_run")
        assert "args.yaml names data.yaml by a path" in note["fact"]
        assert "someone" not in json.dumps(report) + render_markdown(report)

    def test_two_files_of_the_name_are_not_chosen_between(self, make_project) -> None:
        root = self._project(make_project)
        shutil.copytree(root / self.HOME / "train_data", root / "app/train_data")
        report = _inspect(root)
        assert report["data_profile"] is None
        assert "2 candidate dataset YAML files" in render_markdown(report)


class TestDatasetNamedByItsPlaceOnAnotherComputer:
    """Several datasets are in the project, and args.yaml names one of them by a path that exists only where it was trained."""

    def _project(self, make_project, data: str, *folders: str) -> Path:
        root = make_project()
        (root / "data.yaml").unlink()
        for folder in folders:
            TestDatasetPathFromTheWorkingDirectory()._fold(root, folder)
            TestDatasetPathFromTheWorkingDirectory()._yaml(root, folder, where=folder)
        self._name(root, data)
        return root

    @staticmethod
    def _name(root: Path, data: str) -> None:
        args = root / RUN / "args.yaml"
        args.write_text(yaml.safe_dump(yaml.safe_load(args.read_text(encoding="utf-8")) | {"data": data}), encoding="utf-8")

    @pytest.mark.parametrize("data", ["/home/someone/work/balls/data.yaml", "C:\\Users\\someone\\balls\\data.yaml",
                                      "C:\\Users\\someone\\balls/data.yaml", "old/balls/data.yaml"])
    def test_the_one_with_its_folder_and_name_is_profiled(self, make_project, data: str) -> None:
        report = _inspect(self._project(make_project, data, "sets/balls", "sets/cups"))
        assert schema_errors("report.schema.json", report) == []
        assert report["data_profile"]["source"] == "sets/balls/data.yaml"
        assert [(f["check"], f["run_dataset"]) for f in report["leakage_findings"]] == [("exact_duplicate", False)]
        note = next(o for o in report["observations"] if o["id"] == "dataset_not_named_by_run")
        assert "the only one of the dataset YAML files found with the folder and file name" in note["fact"]
        assert "the only dataset YAML found" not in note["fact"] and "is not known" in note["fact"]
        assert "someone" not in json.dumps(report) + render_markdown(report)

    @pytest.mark.parametrize(("data", "folders"), [
        ("/home/someone/balls/data.yaml", ("a/balls", "b/balls")),
        ("/home/someone/boxes/data.yaml", ("sets/balls", "sets/cups")),
        ("/data.yaml", ("sets/balls", "sets/cups")),
        ("data.yaml", ("sets/balls", "sets/cups")),
    ])
    def test_otherwise_they_are_listed_with_what_can_be_done(self, make_project, data: str, folders: tuple[str, ...]) -> None:
        root = self._project(make_project, data, *folders)
        report = _inspect(root)
        assert report["data_profile"] is None
        reason = report["data_profile_unavailable"]["reason"]
        assert "2 candidate dataset YAML files" in reason and all(f"{folder}/data.yaml" in reason for folder in folders)
        assert "set data in that args.yaml to its path from the project" in reason
        self._name(root, f"{folders[1]}/data.yaml")
        report = _inspect(root)
        assert report["data_profile"]["source"] == f"{folders[1]}/data.yaml"
        assert [f["run_dataset"] for f in report["leakage_findings"]] == [True]

    def test_a_matching_one_that_cannot_be_profiled_is_named(self, make_project) -> None:
        root = self._project(make_project, "/home/someone/balls/data.yaml", "sets/balls", "sets/cups")
        shutil.rmtree(root / "sets/balls/train")
        assert _inspect(root)["data_profile_unavailable"]["reason"] == (
            "train split path in data.yaml does not exist; sets/balls/data.yaml was read as the only one of the dataset YAML files "
            "found with the folder and file name that the run's args.yaml gives")

    def test_without_settings_of_a_run_the_folder_can_be_inspected(self, make_project) -> None:
        root = self._project(make_project, "data.yaml", "sets/balls", "sets/cups")
        (root / RUN / "args.yaml").unlink()
        reason = _inspect(root)["data_profile_unavailable"]["reason"]
        assert "give the folder that its paths count from as --project" in reason and "args.yaml" not in reason
        TestDatasetPathFromTheWorkingDirectory()._yaml(root, None, where="sets/balls")
        assert _inspect(root / "sets/balls")["data_profile"]["source"] == "data.yaml"

    def test_only_some_of_many_are_listed(self, make_project) -> None:
        report = _inspect(self._project(make_project, "data.yaml", *(f"sets/{name}" for name in "abcde")))
        assert "5 candidate dataset YAML files found (sets/a/data.yaml, sets/b/data.yaml, sets/c/data.yaml and 2 more)" in (
            report["data_profile_unavailable"]["reason"])


class TestLogsOfOlderYolov5AndOfYolov7:
    """They write results.txt, a table without a header, and no results.csv."""

    LOG = ("      0/99     1.09G    0.1392    0.0546   0.08755    0.2813        34       640         0         0         0         0\n"
           "      1/99     1.09G    0.1387   0.05365   0.08672     0.279        28       640         0         0         0         0\n")

    def _project(self, tmp_path: Path, text: str) -> Path:
        (tmp_path / "runs/train/exp22").mkdir(parents=True)
        (tmp_path / "runs/train/exp22/results.txt").write_text(text, encoding="utf-8")
        return tmp_path

    def test_the_report_says_that_they_are_not_read(self, tmp_path: Path) -> None:
        report = _inspect(self._project(tmp_path, self.LOG))
        assert schema_errors("report.schema.json", report) == []
        for metric in ("box_map50_95", "training_convergence"):
            reason = _metric(report, metric)["reason"]
            assert "runs/train/exp22/results.txt" in reason and "YOLOv7" in reason and "not supported" in reason
        markdown = render_markdown(report)
        assert "no training run file found" not in markdown and "Framework: none that is supported" in markdown

    @pytest.mark.parametrize("text", ["", "accuracy 0.93\n", "1/2 cup of milk\n"])
    def test_another_text_file_is_not_named(self, tmp_path: Path, text: str) -> None:
        report = _inspect(self._project(tmp_path, text))
        assert "results.txt" not in json.dumps(report)
        assert "no training run file found" in render_markdown(report)

    def test_nothing_is_said_beside_a_run_that_is_read(self, make_project) -> None:
        assert "results.txt" not in json.dumps(_inspect(self._project(make_project(), self.LOG)))


class TestOneFolderForTrainAndVal:
    """A dataset YAML can show that validation ran on the training images even when its folders are elsewhere."""

    def _report(self, make_project, **content) -> dict:
        return _inspect(make_project(data_yaml_text=yaml.safe_dump({"path": "C:/Users/x/fruit", "names": ["apple"], **content})))

    @pytest.mark.parametrize("train, val", [
        ("images/train1", "images/train1"), ("images/train1", "./images/train1/"), (r"images\train1", "images/train1"),
        (["images/a", "images/b"], "images/b"), ("images/a", ["images/a", "images/c"]),
    ])
    def test_it_is_reported_although_the_folder_is_not_found(self, make_project, train, val) -> None:
        report = self._report(make_project, train=train, val=val)
        assert report["data_profile"] is None
        [finding] = report["leakage_findings"]
        assert (finding["check"], finding["severity"], finding["count"]) == ("same_split_path", "ERROR", 1)
        error = next(o for o in report["observations"] if o["id"] == "same_split_path")
        named = Path((val if isinstance(val, str) else val[0]).replace("\\", "/")).as_posix()
        assert error["severity"] == "ERROR"
        assert error["fact"] == f"The dataset YAML names the same path for train and val: {named}."
        assert schema_errors("report.schema.json", report) == []

    @pytest.mark.parametrize("content", [
        {"train": "images/train", "val": "images/val"}, {"train": "images/train", "val": "images/val", "test": "images/val"},
        {"train": "images/Train", "val": "images/train"}, {"train": "images/train", "val": None},
        {"train": {"a": 1}, "val": {"a": 1}},
    ])
    def test_folders_that_differ_are_not(self, make_project, content) -> None:
        assert self._report(make_project, **content)["leakage_findings"] == []

    @pytest.mark.parametrize("path, shown", [
        ("/home/someone/data/images/train", "images/train"), ("C:\\Users\\someone\\data\\images\\train", "images/train"),
        ("D:/someone/fruit/test/images", "test/images"), ("/home/someone/images", "images"), ("/home/someone/all", "all"),
        ("/home/someone/valid/someone/images", "images"),
    ])
    def test_a_path_of_another_computer_is_shown_without_other_folders(self, make_project, path: str, shown: str) -> None:
        report = self._report(make_project, train=path, val=path)
        assert [f["examples"] for f in report["leakage_findings"]] == [[shown]]
        assert "someone" not in json.dumps(report["leakage_findings"]) + json.dumps(report["observations"])

    def test_every_split_that_trains_too_is_named(self, make_project) -> None:
        report = self._report(make_project, train="images/all", val="images/all", test="images/all")
        fact = next(o["fact"] for o in report["observations"] if o["id"] == "same_split_path")
        assert "for train and test and val: images/all" in fact

    def test_a_folder_that_is_found_is_reported_once(self, make_project) -> None:
        report = _inspect(make_project(data_yaml_text=yaml.safe_dump(
            {"path": "datasets/robot", "train": "images/train", "val": "images/train", "names": ["a", "b"]})))
        assert {f["check"] for f in report["leakage_findings"]} == {"exact_duplicate", "session_overlap"}


class TestRunsInDeepFolders:
    """A project that holds other projects can have its runs at any depth."""

    @staticmethod
    def _folder(root: Path, depth: int) -> Path:
        return root.joinpath(*["d"] * depth)

    @pytest.mark.parametrize("above", [4, 5, 20])
    def test_a_run_is_read_as_it_is_further_up(self, make_project, above: int) -> None:
        root = make_project()
        expected = _inspect(root)
        folder = self._folder(root, above)
        folder.mkdir(parents=True)
        shutil.move(root / "runs", folder / "runs")
        report = _inspect(root)
        assert report["framework"]["source"] == f"{'d/' * above}{RUN}/results.csv"
        for metric in ("box_map50_95", "training_convergence"):
            assert _metric(report, metric)["value"] == _metric(expected, metric)["value"]
            assert _metric(report, metric)["status"] == _metric(expected, metric)["status"] != "UNKNOWN"

    @pytest.mark.parametrize(("framework", "log"), [("mmdetection", "vis_data/scalars.json"), ("detectron2", "metrics.json")])
    def test_so_is_the_log_of_another_framework(self, tmp_path: Path, framework: str, log: str) -> None:
        folder = self._folder(tmp_path / "project", 8)
        shutil.copytree(Path(__file__).parent / "fixtures" / "frameworks" / framework, folder)
        report = _inspect(tmp_path / "project")
        assert report["framework"]["name"] == framework
        assert report["framework"]["source"].endswith(log)
        assert _metric(report, "box_map50_95")["status"] == "MEASURED"

    def test_a_newer_run_further_down_is_the_newest(self, make_project) -> None:
        root = make_project()
        newer = self._folder(root, 9) / "train"
        shutil.copytree(root / RUN, newer)
        for name, later in (("args.yaml", 7200), ("results.csv", 10800)):
            past = (root / RUN / name).stat().st_mtime
            os.utime(newer / name, (past + later, past + later))
        framework = _inspect(root)["framework"]
        assert framework["source"] == f"{'d/' * 9}train/results.csv"
        assert framework["selected_by"] == "newest_modified" and framework["detected"]["ultralytics"] == 2

    def test_the_depth_is_not_bound_by_the_recursion_limit(self, tmp_path: Path) -> None:
        root = tmp_path.resolve()
        self._folder(root, 60).mkdir(parents=True)
        limit = sys.getrecursionlimit()
        sys.setrecursionlimit(len(inspect.stack()) + 50)
        try:
            found = [folder for folder, _, _ in walk_project(root)]
        finally:
            sys.setrecursionlimit(limit)
        assert found == [self._folder(root, depth) for depth in range(61)]

    def test_folders_come_in_the_order_of_their_names(self, tmp_path: Path) -> None:
        root = tmp_path.resolve()
        for name in ("b/a", "a/b", "a/a", "c"):
            (root / name).mkdir(parents=True)
        assert [folder.relative_to(root).as_posix() for folder, _, _ in walk_project(root)] == [
            ".", "a", "a/a", "a/b", "b", "b/a", "c"]


class TestLinkedFoldersAreNotSearched:
    """Without a limit on the depth, a link to a folder above it would be searched without end."""

    @staticmethod
    def _searched_once(root: Path) -> None:
        folders = [folder for folder, _, _ in walk_project(root.resolve())]
        assert len(folders) == len(set(folders)) < 50
        assert _inspect(root)["framework"]["detected"]["ultralytics"] == 1

    @pytest.mark.parametrize("target", [".", "runs", "runs/detect/train"])
    def test_a_symlink(self, make_project, target: str) -> None:
        root = make_project()
        for name in ("one", "two"):
            os.symlink(root / target, root / "runs" / name, target_is_directory=True)
        self._searched_once(root)

    @pytest.mark.skipif(sys.platform != "win32", reason="only Windows has junctions")
    def test_a_junction(self, make_project) -> None:
        import _winapi

        root = make_project()
        for name in ("one", "two"):
            _winapi.CreateJunction(str(root), str(root / "runs" / name))
        self._searched_once(root)
