"""The images a scaling run trained on: those its fraction selects, less those the trainer leaves out for their label."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from scaling_fit import ScalingUnavailable
from test_analyze_scaling import ScalingProject, power_law
from test_environment_best import _accuracy, _setting, _write
from test_saturation import _project as _analyzed_project
from test_saturation import _report
from training_images import LabelContext, count_train_images, leaves_out

BOX, POLYGON = "0 0.5 0.5 0.2 0.2", "0 0.1 0.1 0.5 0.9 0.9 0.2"
MIXED = f"{BOX}\n{POLYGON}\n"
SIZES = (2, 4, 8, 16)


def _context(version: str | None = "8.4.226", **changes: Any) -> LabelContext:
    return LabelContext(**{"class_count": 2, "keypoints": None, "pose": False, "single_cls": False,
                           "version": version, **changes})


class TestLeavesOut:
    """Each boundary is the release whose verify_image_label changed, read from the published sources."""

    @pytest.mark.parametrize("text", ["", "\n", BOX, f"{BOX}\n{BOX}", POLYGON, "1 0 0 1 1"])
    @pytest.mark.parametrize("version", ["8.2.0", "8.4.226", None])
    def test_valid_and_empty_labels_are_trained_on(self, text: str, version: str | None) -> None:
        assert leaves_out(text, _context(version)) is False

    @pytest.mark.parametrize("text", ["0 0.5 0.5 0.2", "0 0.5 0.5 0.2 0.2 0.9", "x 0.5 0.5 0.2 0.2", "0 1.2 0.5 0.2 0.2",
                                      "0 -0.2 0.5 0.2 0.2", "7 0.5 0.5 0.2 0.2", "0 nan 0.5 0.2 0.2", "0 inf 0.5 0.2 0.2",
                                      "0 0.1 0.1 0.5 0.9 0.9 0.2 0.3", "0 1e60 0.5 0.2 0.2"])
    @pytest.mark.parametrize("version", ["8.2.0", "8.4.226", None])
    def test_labels_no_release_accepts_leave_the_image_out(self, text: str, version: str | None) -> None:
        assert leaves_out(f"{BOX}\n{text}" if len(text.split()) < 7 else text, _context(version)) is True

    @pytest.mark.parametrize(("text", "before", "since", "changes"), [
        (MIXED, ("8.4.116", False), ("8.4.117", True), {}),
        ("0 1.005 0.5 0.2 0.2", ("8.3.162", True), ("8.3.163", False), {}),
        ("0 -0.005 0.5 0.2 0.2", ("8.3.162", True), ("8.3.163", False), {}),
        ("0 0.5 0.5 -0.005 0.2", ("8.4.181", False), ("8.4.182", True), {}),
        ("2 0.5 0.5 0.2 0.2", ("8.3.65", False), ("8.3.66", True), {}),
        ("1.5 0.5 0.5 0.2 0.2", ("8.4.163", False), ("8.4.164", True), {}),
        ("3 0.5 0.5 0.2 0.2", ("8.3.180", True), ("8.3.181", False), {"single_cls": True}),
        (BOX + " 0.5 0.5 2", ("8.4.163", True), ("8.4.164", False), {"keypoints": (1, 3)}),
        ("\ufeff" + BOX, ("8.4.182", True), ("8.4.183", False), {}),
        ("\ufeff" + BOX, ("8.4.198", True), ("8.4.197", False), {}),
        (f"{BOX}\n  \n{BOX}", ("8.4.164", True), ("8.4.165", False), {}),
    ])
    def test_a_check_that_changed_is_read_by_release(self, text: str, before: tuple[str, bool],
                                                     since: tuple[str, bool], changes: dict[str, Any]) -> None:
        for version, expected in (before, since):
            assert leaves_out(text, _context(version, **changes)) is expected, version
        assert leaves_out(text, _context(None, **changes)) is None

    def test_a_value_just_above_one_is_read_as_a_32_bit_number(self) -> None:
        assert leaves_out("0 1.00000001 0.5 0.2 0.2", _context("8.2.0")) is False

    @pytest.mark.parametrize(("line", "expected"), [
        (BOX + " 0.5 0.5 2", False), (BOX, True), (BOX + " 1.5 0.5 2", True), (BOX + " 0.5 0.5 -1", True)])
    def test_pose_labels(self, line: str, expected: bool) -> None:
        assert leaves_out(line, _context(keypoints=(1, 3), pose=True)) is expected


def _project(root: Path, label: str, values: tuple[float, ...] = (0.35, 0.45, 0.50, 0.53),
             args: dict[str, Any] | None = None) -> ScalingProject:
    """Two runs on each of the first 2, 4, 8 and 16 images; the last 8 of them carry the given label."""
    project = ScalingProject(root)
    labels = root / "datasets" / "pool" / "labels" / "train"
    labels.mkdir(parents=True)
    for index in range(16):
        (labels / f"img_{index:04d}.txt").write_text(label if index >= 8 else BOX, encoding="utf-8")
    for size, value in zip(SIZES, values):
        for seed in range(2):
            project.add_run(size, seed, value=value + seed * 0.001, args=args)
    project.write_config()
    return project


def _left_out(report: dict[str, Any]) -> list[dict[str, Any]]:
    return [o for o in report["observations"] if o["id"] == "training_images_left_out"]


def _d_star(report: dict[str, Any]) -> dict[str, Any]:
    return next(m for m in report["metrics"] if m["metric_id"] == "data_sufficiency")


class TestDataScale:
    def test_images_left_out_for_their_labels_do_not_make_a_larger_scale(self, tmp_path: Path) -> None:
        report = _report(_project(tmp_path, MIXED))
        assert [p["images"] for p in report["data_scaling"]["points"]] == [2, 2, 4, 4, 8, 8, 8, 8]
        assert _d_star(report)["status"] == "UNKNOWN"
        [found] = [o for o in report["observations"] if o["id"] == "training_images_left_out"]
        assert found["severity"] == "WARNING" and "runs/n16_o0_s0/results.csv: 8" in found["fact"]

    def test_the_advice_keeps_old_runs_out_of_a_corrected_dataset(self, tmp_path: Path) -> None:
        """The count reads the label files as they are now, so a run listed after its labels were corrected would count
        images it never saw."""
        report = _report(_project(tmp_path, MIXED))
        [found] = _left_out(report)
        assert "as they are now" in found["fact"] and "in place of these" in found["verification"]

    def test_a_deployment_setting_s_own_runs_are_named(self, tmp_path: Path) -> None:
        project = _project(tmp_path, MIXED)
        (tmp_path / "scaling_runs.yaml").rename(tmp_path / "a.yaml")
        _write(tmp_path, [_accuracy("a", 0.5)], [_setting("a", "a", scaling_runs="a.yaml")], constraints=[])
        report = _report(project)
        [found] = _left_out(report)
        assert "runs/n16_o0_s0/results.csv: 8" in found["fact"]
        saturation = report["environment_best"]["settings"][0]["saturation"]
        assert saturation["left_out_images"] == [{"results": f"runs/n16_o0_s{s}/results.csv", "images": 8} for s in (0, 1)]

    def test_runs_listed_twice_are_named_once(self, tmp_path: Path) -> None:
        project = _project(tmp_path, MIXED)
        _write(tmp_path, [_accuracy("a", 0.5)], [_setting("a", "a", scaling_runs="scaling_runs.yaml")], constraints=[])
        [found] = _left_out(_report(project))
        assert found["fact"].startswith("2 training run(s)")

    def test_the_analyzed_run_is_named_before_the_list_is_cut(self, tmp_path: Path) -> None:
        project = _analyzed_project(tmp_path, analyzed_size=120, repeats=True)
        labels = project.root / "datasets" / "pool" / "labels" / "train"
        labels.mkdir(parents=True)
        (labels / "img_0000.txt").write_text(MIXED)
        [found] = _left_out(_report(project))
        assert found["fact"].startswith("11 training run(s)") and "and 6 more run(s)" in found["fact"]
        assert "(runs/n120_o0_s7_analyzed/results.csv: 1, " in found["fact"]

    def test_the_analyzed_run_on_the_bar_is_named(self, tmp_path: Path) -> None:
        project = _analyzed_project(tmp_path, analyzed_size=120)
        labels = project.root / "datasets" / "pool" / "labels" / "train"
        labels.mkdir(parents=True)
        (labels / "img_0119.txt").write_text(MIXED)
        report = _report(project)
        assert report["progress"]["saturation"]["observed"]["images"] == 119
        assert report["progress"]["saturation"]["observed"]["left_out_images"] == 1
        [found] = _left_out(report)
        assert "runs/n120_o0_s7_analyzed/results.csv: 1" in found["fact"]

    @pytest.mark.parametrize("label", [BOX, POLYGON, ""])
    def test_labels_that_are_trained_on_keep_the_scale(self, tmp_path: Path, label: str) -> None:
        report = _report(_project(tmp_path, label))
        assert _d_star(report)["value"] == {"greater_than": 8}
        assert "training_images_left_out" not in [o["id"] for o in report["observations"]]

    def test_the_fraction_selects_before_labels_are_checked(self, tmp_path: Path) -> None:
        project = ScalingProject(tmp_path)
        labels = tmp_path / "datasets" / "pool" / "labels" / "train"
        labels.mkdir(parents=True)
        for index in range(0, 16, 2):
            (labels / f"img_{index:04d}.txt").write_text(MIXED)
        project.add_run(16, args={"fraction": 0.5})
        assert project.analyze().details["points"][0]["images"] == 4

    def test_a_label_whose_effect_depends_on_an_unknown_release_leaves_the_scale_unknown(self, tmp_path: Path) -> None:
        project = _project(tmp_path, MIXED)
        for entry in project.entries:
            entry.pop("evaluator")
        result = project.analyze()
        assert result.details["reason_code"] == "unreadable_run"
        assert "8 label file(s)" in result.metric["reason"] and "release" in result.metric["reason"]

    def test_no_image_left_to_train_on_is_refused(self, tmp_path: Path) -> None:
        project = ScalingProject(tmp_path)
        labels = tmp_path / "datasets" / "pool" / "labels" / "train"
        labels.mkdir(parents=True)
        for index in range(4):
            (labels / f"img_{index:04d}.txt").write_text("broken")
        project.add_run(4, value=power_law(4))
        assert project.analyze().details["reason_code"] == "unreadable_run"

    @pytest.mark.parametrize("version", ["8.4.226", None])
    def test_a_label_that_is_not_utf_8_leaves_its_image_out(self, tmp_path: Path, version: str | None) -> None:
        images = _pool(tmp_path, {1: b"0 0.5 0.5 0.2 0.2 \xff\n"})
        found = count_train_images(tmp_path, {"data": images}, "r", "detect", version, {})
        assert (found.images, found.left_out) == (2, 1)

    def test_a_label_outside_the_project_makes_the_scale_unknown(self, tmp_path: Path) -> None:
        (tmp_path / "far.txt").write_text(BOX)
        images = _pool(tmp_path / "project", {})
        (tmp_path / "project/labels/im1.txt").symlink_to(tmp_path / "far.txt")
        with pytest.raises(ScalingUnavailable, match=r"1 label file\(s\) of the train images of r cannot be read"):
            count_train_images(tmp_path / "project", {"data": images}, "r", "detect", "8.4.226", {})

    def test_runs_that_share_images_read_each_label_once(self, tmp_path: Path) -> None:
        images, seen = _pool(tmp_path, {0: BOX.encode(), 1: b"broken"}), {}
        first = count_train_images(tmp_path, {"data": images}, "r", "detect", "8.4.226", seen)
        (tmp_path / "labels/im1.txt").write_text(BOX)
        assert count_train_images(tmp_path, {"data": images}, "r", "detect", "8.4.226", seen) == first
        assert count_train_images(tmp_path, {"data": images}, "r", "detect", "8.4.225", seen).left_out == 0


def _pool(root: Path, labels: dict[int, bytes]) -> str:
    """A dataset of 3 images with these label files; the name of its YAML."""
    for name in ("images", "labels"):
        (root / name).mkdir(parents=True)
    for index in range(3):
        (root / f"images/im{index}.jpg").write_bytes(str(index).encode())
    for index, content in labels.items():
        (root / f"labels/im{index}.txt").write_bytes(content)
    (root / "data.yaml").write_text("train: images\nval: images\nnames: [x]\n")
    return "data.yaml"
