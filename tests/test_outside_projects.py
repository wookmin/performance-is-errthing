"""Faults found on public projects that were not made for the tool (docs/validation/external-projects.md), rebuilt here
without any of their files."""

from __future__ import annotations

import codecs
import json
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
        assert found.reason == ("dataset path in data.yaml leads to two folders with its splits, one from the project "
                                "directory and one from the file's own, and which of them a run reads is not known")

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
