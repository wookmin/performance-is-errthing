"""Runs that are the folds of one cross-validation (docs/validation/external-projects.md): each was validated on other images, so
the value of the one analyzed is not that of the model."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest
from common import schema_errors
from cross_validation import folds_of
from test_progress import _inspect
from test_report import _metric

ID = "cross_validation_fold"


def _observation(report: dict, name: str = ID) -> dict | None:
    return next((o for o in report["observations"] if o["id"] == name), None)


def _detectron2(root: Path, **values: float | None) -> Path:
    """One log for each fold, with the box AP of its only evaluation."""
    for number, (name, value) in enumerate(values.items()):
        log = root / "kfold" / name / "model" / "metrics.json"
        log.parent.mkdir(parents=True)
        lines = [{"iteration": 9, "total_loss": 1.0}, *([] if value is None else [{"iteration": 19, "bbox/AP": value, "bbox/AP50": 60.0}])]
        log.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
        os.utime(log, (1_790_000_000 + 3600 * number,) * 2)
    return root


def _ultralytics(root: Path, *names: str) -> Path:
    """Copies of the run, each with an accuracy 1pp below that of the one before."""
    source = root / "runs/detect/train"
    for number, name in enumerate(names):
        shutil.copytree(source, root / "runs/kfold" / name)
        log = root / "runs/kfold" / name / "results.csv"
        header, *rows = log.read_text(encoding="utf-8").splitlines()
        place = [column.strip() for column in header.split(",")].index("metrics/mAP50-95(B)")
        cells = [row.split(",") for row in rows]
        lower = [[*c[:place], str(float(c[place]) - 0.01 * number), *c[place + 1:]] for c in cells]
        log.write_text("\n".join([header, *map(",".join, lower)]) + "\n", encoding="utf-8")
    shutil.rmtree(source)
    return root


class TestFoldsOfOneCrossValidation:
    def test_the_mean_and_range_of_detectron2_folds_are_given(self, tmp_path: Path) -> None:
        report = _inspect(_detectron2(tmp_path, fold_0=35.0, fold_1=33.0, fold_2=37.0, fold_3=39.0, fold_4=41.0))
        assert schema_errors("report.schema.json", report) == []
        assert _metric(report, "box_map50_95")["value"] == pytest.approx(0.41)
        note = _observation(report)
        assert note is not None and note["severity"] == "INFO"
        assert "one of 5 runs" in note["fact"] and "kfold/fold_0/model/metrics.json" in note["fact"] and "2 more" in note["fact"]
        assert "37.0% on average, from 33.0% to 41.0%" in note["fact"] and "last evaluation" in note["fact"]
        assert "mean" in note["verification"] and "rank" in note["verification"]

    def test_so_are_those_of_ultralytics_folds_at_their_best_epochs(self, make_project) -> None:
        root = _ultralytics(make_project(), "fold0_0", "fold1_0", "fold2_0")
        report = _inspect(root)
        values = [_metric(_inspect(root, run=f"runs/kfold/fold{n}_0"), "box_map50_95")["value"] for n in range(3)]
        mean = sum(values) / 3
        fact = _observation(report)["fact"]
        assert f"{100 * mean:.1f}% on average, from {100 * min(values):.1f}% to {100 * max(values):.1f}%" in fact
        assert "best epoch" in fact

    def test_a_named_fold_is_still_one_of_several(self, tmp_path: Path) -> None:
        report = _inspect(_detectron2(tmp_path, fold_1=35.0, fold_2=37.0), run="kfold/fold_1/model")
        assert "one of 2 runs" in _observation(report)["fact"]

    def test_no_mean_is_given_when_a_fold_has_no_value(self, tmp_path: Path) -> None:
        fact = _observation(_inspect(_detectron2(tmp_path, fold_1=None, fold_2=37.0, fold_3=41.0)))["fact"]
        assert "on average" not in fact and "1 of them has no box_map50_95 that can be read" in fact

    def test_runs_that_are_no_folds_are_not_called_folds(self, make_project) -> None:
        root = make_project()
        shutil.copytree(root / "runs/detect/train", root / "runs/detect/train2")
        assert _observation(_inspect(root)) is None

    def test_a_single_fold_has_no_others(self, tmp_path: Path) -> None:
        assert _observation(_inspect(_detectron2(tmp_path, fold_1=35.0))) is None


@pytest.mark.parametrize(("run", "others", "folds"), [
    ("kfold/fold_1/m.json", ["kfold/fold_2/m.json", "kfold/fold_10/m.json", "other/fold_3/m.json"], [1, 2, 10]),
    ("runs/fold0_0/r.csv", ["runs/fold1_0/r.csv", "runs/fold1_1/r.csv", "runs/train/r.csv"], [0, 1]),
    ("5fold/Fold-1/r.csv", ["5fold/Fold-2/r.csv"], [1, 2]),
    ("kfold5/fold_1/r.csv", ["kfold5/fold_2/r.csv", "kfold10/fold_1/r.csv"], [1, 2]),
    ("yolo_fold1/r.csv", ["yolo_fold2/r.csv", "rtdetr_fold2/r.csv"], [1, 2]),
    ("unfold1/r.csv", ["unfold2/r.csv"], []),
    ("train1/r.csv", ["train2/r.csv"], []),
])
def test_folds_are_known_by_the_number_after_the_word(run: str, others: list[str], folds: list[int]) -> None:
    found = folds_of(Path(run), [Path(run), *map(Path, others)])
    assert len(found) == len(folds)
    assert list(found) == sorted(found, key=lambda path: folds[found.index(path)])
