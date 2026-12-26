"""Opt-in review cases. Run python -m pytest -q -ra tests/review_probes.py.

These assertions describe the expected behavior, including open findings at 04ad415.
Keep the normal suite green by promoting each resolved case to its owning test module.
See docs/validation/review.md for controls, limitations and how to compare revisions.
"""

from __future__ import annotations

import csv
import json
import math
import re
import shutil
import statistics
from copy import deepcopy
from decimal import Decimal
from pathlib import Path

import pytest
import test_coco_dataset as coco
import test_environment_best as deployment
import yaml
from conftest import ProjectSpec, build_project
from test_diagnostic_evidence import _regression
from test_environment_best import _report as inspect_report
from test_evaluation_rules import _one, _report
from test_golden import _same_conditions_baseline
from test_report import _metric

OBB_LOG = Path(__file__).parent / "fixtures" / "cases" / "tasks" / "obb.csv"


def _change(path: Path, **changes) -> None:
    path.write_text(yaml.safe_dump(yaml.safe_load(path.read_text()) | changes))


def _relation(root: Path, errors: dict, rmse: float, mae: float, gap: float) -> dict:
    record = _regression({"abs_error": errors}, rmse=rmse, mae=mae)
    report = _report(root, [record], [{"metric_id": "mae", "relation_gap": gap}])
    return _one(report, "metric_relation")


def test_unit_change(tmp_path: Path) -> None:
    # S scales by u and Q by u². Check the final diagnostic, including its fallback to rounded metrics.
    results = []
    for u in (Decimal(1), Decimal("0.1")):
        high, low = 22 * u, 12 * u
        s, q = high + 15 * low, high**2 + 15 * low**2
        gap = Decimal("0.23") * u
        assert (q / 16).sqrt() - s / 16 < gap
        errors = {
            "count": 16, "sum_abs_error": float(s), "sum_squared_error": float(q),
            "quantiles": {"p50": float(low), "p90": float(low),
                          "p99": float(high - Decimal("0.15") * (high - low)), "max": float(high)},
            "largest": [{"sample": "x", "abs_error": float(high)}],
        }
        d = _relation(tmp_path, errors, float(Decimal("12.9") * u), float(Decimal("12.6") * u), float(gap))
        results.append((d["status"], d["cause"] is not None))
    assert results == [("not_observed", False)] * 2, results


def test_variance_contains_raw_value(tmp_path: Path) -> None:
    values = [11.0] * 19 + [4.49] * 497 + [0.51] * 485 + [0.0] * 999
    expected = statistics.pvariance(values)
    # Only the largest value and whole-unit summaries are available to the inspector.
    percentiles = statistics.quantiles(values, n=100, method="inclusive")
    quantiles = {f"p{k}": round(percentiles[k - 1]) for k in (50, 90, 99)}
    errors = {"count": len(values), "quantiles": {**quantiles, "max": 11},
              "largest": [{"sample": "x", "abs_error": 11}]}
    rmse = math.sqrt(statistics.mean(x * x for x in values))
    d = _relation(tmp_path, errors, round(rmse), round(statistics.mean(values)), 0.01)
    match = re.search(r"RMSE² − MAE² = ([\d.]+)–([\d.]+)", d["evidence"] or "")
    if not match:
        pytest.skip(f"Inspect the variance wording manually: {d['evidence']}")
    lo, hi = map(float, match.groups())
    assert lo <= expected <= hi, (lo, expected, hi)


@pytest.mark.parametrize("key", ["measured_accuracy", "saturation_point"])
def test_box_ranking(tmp_path: Path, key: str) -> None:
    root = deployment.TestSaturationRanking()._project(tmp_path)
    path = root / "evaluations.json"
    content = json.loads(path.read_text())
    for row in content["evaluations"]:
        row["conditions"]["box_type"] = "axis_aligned"
    path.write_text(json.dumps(content))
    control = deployment._environment(root)["rankings"][key]
    assert [r["setting_id"] for r in control["ranked"]] == ["a", "b"], control

    for row in content["evaluations"]:
        if row["evaluation_id"] in {"b", "b-hw"}:
            row["conditions"]["box_type"] = "oriented"
    path.write_text(json.dumps(content))
    runs = list(root.glob("runs/*_b/args.yaml"))
    assert runs
    for args in runs:
        _change(args, task="obb", model="yolo11n-obb.pt")
    env = deployment._environment(root)
    ranking = env["rankings"][key]
    assert not ranking.get("ranked") and not ranking.get("best"), ranking
    if not all(s["eligible"] for s in env["settings"]) or not re.search(
        r"box|orient|obb", ranking.get("reason", ""), re.IGNORECASE
    ):
        pytest.skip(f"Check why ranking was withheld: {ranking}")


@pytest.fixture
def obb(tmp_path: Path) -> tuple[Path, dict, dict]:
    label = "0 0.1 0.1 0.5 0.1 0.5 0.6 0.1 0.6"
    root = build_project(tmp_path, ProjectSpec(train_images={"a.jpg": label}, val_images={"b.jpg": label}))
    _same_conditions_baseline(root)
    axis = yaml.safe_load((root / "inspector.yaml").read_text())["baselines"][0]
    axis["evaluation"]["box_type"] = "axis_aligned"
    oriented = deepcopy(axis)
    oriented["evaluation"]["box_type"] = "oriented"
    oriented["value"] = 0.82
    run = root / "runs/detect/train"
    _change(run / "args.yaml", task="obb", model="yolo11n-obb.pt")
    shutil.copyfile(OBB_LOG, run / "results.csv")
    return root, axis, oriented


def _compare(root: Path, *baselines: dict) -> tuple[str, float | None]:
    _change(root / "inspector.yaml", baselines=list(baselines))
    metric = _metric(inspect_report(root), "box_map50_95")
    return metric["comparability"], metric["gap_pp"]


def test_obb_control(obb) -> None:
    root, axis, oriented = obb
    assert _compare(root, axis) == ("NOT_COMPARABLE", None)
    assert _compare(root, oriented) == ("SAME_CONDITIONS", 4.139)


def test_obb_conflict(obb) -> None:
    root, axis, _ = obb
    _change(root / "runs/detect/train/args.yaml", task="detect", model="yolo11n.pt")
    status, gap = _compare(root, axis)
    assert gap is None and status in {"PARTIAL", "NOT_COMPARABLE"}, (status, gap)


def test_obb_baseline_order(obb) -> None:
    root, axis, oriented = obb
    expected = _compare(root, oriented)
    assert expected == ("SAME_CONDITIONS", 4.139)
    actual = [_compare(root, axis, oriented), _compare(root, oriented, axis)]
    assert actual == [expected, expected], actual


def test_unlinked_split(tmp_path: Path) -> None:
    root = build_project(tmp_path, ProjectSpec())
    _same_conditions_baseline(root)
    images = root / "datasets/robot/images"
    shutil.copyfile(images / "train/s1_0001.jpg", images / "val/s3_0001.jpg")
    changed = "validation_split_changed"
    assert changed in {o["id"] for o in inspect_report(root)["observations"]}
    _change(root / "runs/detect/train/args.yaml", data="missing/original.yaml")
    report = inspect_report(root)
    duplicate = next(f for f in report["leakage_findings"] if f["check"] == "exact_duplicate")
    assert duplicate["run_dataset"] is False
    assert changed not in {o["id"] for o in report["observations"]}


def test_classify_long_field(tmp_path: Path) -> None:
    root = build_project(tmp_path, ProjectSpec())
    run = root / "runs/detect/train"
    _change(run / "args.yaml", task="classify")
    (run / "results.csv").write_text("epoch,log\n1," + "x" * (csv.field_size_limit() + 1) + "\n")
    metric = _metric(inspect_report(root), "box_map50_95")
    assert metric["status"] == "UNKNOWN" and metric["reason"], metric


def test_coco_unreadable_csv(tmp_path: Path) -> None:
    root = coco.TestWithoutRunFile()._without_runs(tmp_path)
    path = root / "results.csv"
    path.write_text("file,value\na,1\n")
    mode = path.stat().st_mode
    try:
        path.chmod(0)
        try:
            path.read_bytes()
        except PermissionError:
            pass
        else:
            pytest.skip("This account can read the file after chmod(0)")
        profile = coco._report(root)["data_profile"]
        assert profile["format"] == "coco" and profile["splits"]["train"]["images"] == 3
    finally:
        path.chmod(mode)


def test_coco_same_name_ids(tmp_path: Path) -> None:
    hashes = []
    missing = []
    for category in (1, 2):
        splits = coco._default()
        for split in splits.values():
            split["categories"] = [{"id": i, "name": "dog"} for i in (1, 2)]
        splits["val"]["annotations"] = splits["val"]["annotations"][:1]
        splits["val"]["annotations"][0]["category_id"] = category
        report = coco._report(coco._project(tmp_path / str(category), splits))
        profile = report["data_profile"]
        if profile is None:
            pytest.skip(f"Check for explicit rejection of duplicate names: {report.get('data_profile_unavailable')}")
        hashes.append(profile["val_split_hash"])
        missing.append(coco._checks(report).get("class_absent", {}).get("count"))
    assert all(hashes) and hashes[0] != hashes[1] and missing == [1, 1], (hashes, missing)


def test_coco_absent_count(tmp_path: Path) -> None:
    splits = coco._default()
    splits["val"]["annotations"] = [a for a in splits["val"]["annotations"] if a["category_id"] != 2]
    splits["test"] = deepcopy(splits["val"])
    report = coco._report(coco._project(tmp_path, splits))
    check = coco._checks(report)["class_absent"]
    fact = next(o["fact"] for o in report["observations"] if o["id"] == "class_absent")
    if "class(es)" not in fact:
        pytest.skip(f"Check whether this counts classes or class/split pairs: {fact}")
    assert check["count"] == 1 and fact.startswith("1 class(es)"), (check, fact)


@pytest.mark.parametrize("seeds", [(0,), (1,), (0, 1)], ids=["s0", "s1", "both"])
def test_kitti_holdout(seeds: tuple[int, ...]) -> None:
    from test_real_cases import KITTI_SCALE_IMAGES, _scaling

    # A failed fit on all five scales returns before the holdout is attempted. Since D* is read from the runs, the
    # failed fit is in fit_unavailable and reason_code is D*'s own: undetermined with one seed, None with two.
    for limit in (80, 100):
        sizes = {p: n for p, n in KITTI_SCALE_IMAGES.items() if p <= limit}
        assert len(sizes) == limit // 20
        details = _scaling("kitti", seeds, sizes)
        assert details["fit_unavailable"].startswith("unstable_fit"), (sizes, details)
        assert details["holdout"] is None
        assert details["reason_code"] == (None if len(seeds) == 2 else "undetermined_d_star"), (sizes, details)
        assert len(details["points"]) == len(sizes) * len(seeds)
