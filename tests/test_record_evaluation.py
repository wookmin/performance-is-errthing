"""record_evaluation.py: write one evaluations.json record with its evidence (split hash, checkpoint hash, evaluator
version, conditions) right after an evaluation, without reading or running any Python config."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pytest
from conftest import SECRET_VALUE, FakeRunner
from evaluations import EVALUATIONS_FILE
from record_evaluation import directory_split_hash, main
from run_inspection import inspect_project

NOW = datetime(2026, 12, 1, 7, 0, tzinfo=timezone.utc)
BASE = ["--evaluation-id", "flowers-val-30", "--model-id", "resnet50", "--task", "classification", "--split", "val",
        "--dataset-id", "flowers102", "--evaluator", "torchmetrics==1.4.2", "--metric", "top1_accuracy=91.3:percent"]


def _split(root: Path) -> Path:
    split = root / "data" / "val"
    for name, content in {"a/1.jpg": b"one", "a/2.jpg": b"two", "b/3.jpg": b"three"}.items():
        (split / name).parent.mkdir(parents=True, exist_ok=True)
        (split / name).write_bytes(content)
    return split


def _run(capsys: pytest.CaptureFixture, root: Path, *args: str) -> tuple[int, dict | None, str]:
    code = main(["--project", str(root), *args])
    captured = capsys.readouterr()
    return code, json.loads(captured.out) if code == 0 else None, captured.err


def _listing(root: Path) -> list[tuple[str, int]]:
    return sorted((str(p.relative_to(root)), p.stat().st_mtime_ns) for p in root.rglob("*"))


class TestRecord:
    def test_record_is_read_by_the_skill(self, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
        split = _split(tmp_path)
        code, record, _ = _run(capsys, tmp_path, *BASE, "--split-path", str(split), "--training-run", "runs/v3",
                               "--step", "30", "--step-unit", "epoch", "--condition", "input_size=224")
        assert code == 0 and record is not None
        assert record["dataset"] == {"id": "flowers102", "split_hash": directory_split_hash([split]), "subset": None}
        assert record["evaluator"] == {"package": "torchmetrics", "version": "1.4.2"}
        assert record["step"] == {"value": 30, "unit": "epoch"} and record["training_run"] == "runs/v3"
        assert record["metrics"] == [{"metric_id": "top1_accuracy", "raw_value": 91.3, "raw_scale": "percent"}]
        assert record["source"] == {"kind": "USER_DECLARED", "reference": "recorded by record_evaluation.py"}
        tmp_path.joinpath(EVALUATIONS_FILE).write_text(json.dumps({"version": 1, "evaluations": [record]}))
        report = inspect_project(tmp_path, runner=FakeRunner({}), reader=lambda _: None, now=lambda: NOW,
                                 sleep=lambda _: None, system="Linux")
        metric = report["evaluations"]["records"][0]["metrics"][0]
        assert metric["status"] == "MEASURED" and metric["value"] == pytest.approx(0.913)

    def test_conditions_keep_their_types(self, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
        _, record, _ = _run(capsys, tmp_path, *BASE, "--condition", "input_size=224", "--condition", "threshold=0.5",
                            "--condition", "tta=false", "--condition", "precision=fp16")
        assert record is not None
        assert record["conditions"] == {"input_size": 224, "threshold": 0.5, "tta": False, "precision": "fp16"}

    def test_checkpoint_is_named_and_hashed(self, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
        checkpoint = tmp_path / "runs" / "best.pt"
        checkpoint.parent.mkdir()
        checkpoint.write_bytes(b"weights")
        _, record, _ = _run(capsys, tmp_path, *BASE, "--checkpoint", str(checkpoint), "--model-version", "v3")
        assert record is not None
        assert record["model"] == {"id": "resnet50", "version": "v3",
                                   "checkpoint": {"name": "best.pt",
                                                  "sha256": "sha256:" + hashlib.sha256(b"weights").hexdigest()}}

    def test_source_file_inside_the_project(self, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
        summary = tmp_path / "outputs" / "eval_summary.json"
        summary.parent.mkdir()
        summary.write_text("{}")
        _, record, _ = _run(capsys, tmp_path, *BASE, "--source", str(summary), "--method", "top-1 from the summary")
        assert record is not None
        assert record["source"] == {"kind": "FILE", "path": "outputs/eval_summary.json",
                                    "method": "top-1 from the summary"}

    def test_evaluated_at_is_now(self, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
        _, record, _ = _run(capsys, tmp_path, *BASE)
        assert record is not None
        recorded = datetime.fromisoformat(record["evaluated_at"])
        assert recorded.tzinfo is not None and abs((datetime.now(timezone.utc) - recorded).total_seconds()) < 60

    def test_nothing_is_written_into_the_project(self, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
        split = _split(tmp_path)
        before = _listing(tmp_path)
        assert _run(capsys, tmp_path, *BASE, "--split-path", str(split))[0] == 0
        assert _listing(tmp_path) == before


class TestEvaluatorVersion:
    def test_version_is_read_from_the_lockfile(self, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
        tmp_path.joinpath("requirements.txt").write_text("pinned-only-evaluator==1.5.0\n")
        args = [a if a != "torchmetrics==1.4.2" else "pinned-only-evaluator" for a in BASE]
        _, record, err = _run(capsys, tmp_path, *args)
        assert record is not None and record["evaluator"]["version"] == "1.5.0"
        assert "lockfile" in err

    def test_installed_version_comes_first(self, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
        from importlib.metadata import version
        tmp_path.joinpath("requirements.txt").write_text("pytest==0.0.1\n")
        args = [a if a != "torchmetrics==1.4.2" else "pytest" for a in BASE]
        _, record, err = _run(capsys, tmp_path, *args)
        assert record is not None and record["evaluator"]["version"] == version("pytest")
        assert "running Python" in err

    def test_unknown_version_is_null_with_a_warning(self, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
        args = [a if a != "torchmetrics==1.4.2" else "not-installed-evaluator" for a in BASE]
        _, record, err = _run(capsys, tmp_path, *args)
        assert record is not None and record["evaluator"]["version"] is None
        assert "version" in err

    def test_files_that_name_several_versions_are_listed(self, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
        tmp_path.joinpath("requirements.txt").write_text("not-installed-evaluator==1.5.0\n")
        tmp_path.joinpath("requirements-dev.txt").write_text("not-installed-evaluator==1.6.0\n")
        args = [a if a != "torchmetrics==1.4.2" else "not-installed-evaluator" for a in BASE]
        _, record, err = _run(capsys, tmp_path, *args)
        assert record is not None and record["evaluator"]["version"] is None
        assert "requirements-dev.txt: 1.6.0; requirements.txt: 1.5.0" in err

    def test_inexact_version_is_refused(self, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
        args = [a if a != "torchmetrics==1.4.2" else "torchmetrics==1.4" for a in BASE]
        code, _, err = _run(capsys, tmp_path, *args)
        assert code == 2 and "evaluator" in err and "0.6 as 0.6.0" in err

    def test_an_installed_release_of_two_numbers_is_exact(self, tmp_path: Path, capsys: pytest.CaptureFixture,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("record_evaluation.metadata.version", lambda _: "0.6")
        args = [a if a != "torchmetrics==1.4.2" else "detectron2" for a in BASE]
        _, record, _ = _run(capsys, tmp_path, *args)
        assert record is not None and record["evaluator"] == {"package": "detectron2", "version": "0.6.0"}


class TestSplitHash:
    def test_hash_covers_paths_and_bytes(self, tmp_path: Path) -> None:
        split = _split(tmp_path)
        original = directory_split_hash([split])
        (split / "a" / "1.jpg").write_bytes(b"changed")
        changed = directory_split_hash([split])
        (split / "a" / "1.jpg").write_bytes(b"one")
        assert directory_split_hash([split]) == original != changed
        (split / "a" / "1.jpg").rename(split / "a" / "renamed.jpg")
        assert directory_split_hash([split]) != original

    def test_hash_does_not_depend_on_where_the_split_lives(self, tmp_path: Path) -> None:
        split = _split(tmp_path / "one")
        moved = tmp_path / "two" / "elsewhere" / "val"
        shutil.copytree(split, moved)
        assert directory_split_hash([split]) == directory_split_hash([moved])

    def test_files_and_directories_combine(self, tmp_path: Path) -> None:
        split = _split(tmp_path)
        annotations = tmp_path / "instances_val.json"
        annotations.write_text("{}")
        combined = directory_split_hash([split, annotations])
        assert combined != directory_split_hash([split])
        assert combined == directory_split_hash([annotations, split])

    def test_split_paths_with_the_same_name_are_told_apart(self, tmp_path: Path) -> None:
        def batches(root: Path, first: dict[str, bytes], second: dict[str, bytes]) -> list[Path]:
            paths = [root / "batch_01" / "images", root / "batch_02" / "images"]
            for path, files in zip(paths, (first, second)):
                path.mkdir(parents=True)
                for name, content in files.items():
                    (path / name).write_bytes(content)
            return paths
        one = batches(tmp_path / "one", {"1.jpg": b"x"}, {"2.jpg": b"y"})
        two = batches(tmp_path / "two", {"2.jpg": b"y"}, {"1.jpg": b"x"})
        assert directory_split_hash(one) != directory_split_hash(two)
        moved = tmp_path / "three"
        shutil.copytree(tmp_path / "one", moved)
        assert directory_split_hash(one) == directory_split_hash([moved / "batch_01" / "images",
                                                                  moved / "batch_02" / "images"])

    def test_moving_a_linked_image_to_another_class_changes_the_hash(self, tmp_path: Path) -> None:
        pool = tmp_path / "pool"
        pool.mkdir()
        (pool / "1.jpg").write_bytes(b"x")
        split = tmp_path / "val"
        for name in ("cat", "dog"):
            (split / name).mkdir(parents=True)
        (split / "cat" / "1.jpg").symlink_to(pool / "1.jpg")
        before = directory_split_hash([split])
        (split / "cat" / "1.jpg").unlink()
        (split / "dog" / "1.jpg").symlink_to(pool / "1.jpg")
        assert directory_split_hash([split]) != before

    def test_images_in_a_linked_class_directory_are_hashed(self, tmp_path: Path) -> None:
        elsewhere = tmp_path / "storage" / "dog"
        elsewhere.mkdir(parents=True)
        (elsewhere / "1.jpg").write_bytes(b"x")
        split = tmp_path / "val"
        (split / "cat").mkdir(parents=True)
        (split / "cat" / "2.jpg").write_bytes(b"y")
        (split / "dog").symlink_to(elsewhere, target_is_directory=True)
        before = directory_split_hash([split])
        (elsewhere / "1.jpg").write_bytes(b"changed")
        assert directory_split_hash([split]) != before
        (elsewhere / "1.jpg").unlink()
        assert directory_split_hash([split]) != before

    def test_a_link_back_to_a_parent_directory_is_followed_once(self, tmp_path: Path) -> None:
        split = _split(tmp_path)
        expected = directory_split_hash([split])
        (split / "a" / "loop").symlink_to(split, target_is_directory=True)
        assert directory_split_hash([split]) == expected

    @pytest.mark.parametrize("name", [".DS_Store", "Thumbs.db", "desktop.ini"])
    def test_opening_the_folder_in_a_file_manager_keeps_the_hash(self, tmp_path: Path, name: str) -> None:
        split = _split(tmp_path)
        expected = directory_split_hash([split])
        (split / name).write_bytes(b"view settings")
        (split / "a" / name).write_bytes(b"other view settings")
        assert directory_split_hash([split]) == expected

    def test_other_hidden_files_still_count(self, tmp_path: Path) -> None:
        split = _split(tmp_path)
        before = directory_split_hash([split])
        (split / ".labels.json").write_text("{}")
        assert directory_split_hash([split]) != before

    def test_a_folder_with_only_a_file_managers_file_holds_no_files(self, tmp_path: Path,
                                                                    capsys: pytest.CaptureFixture) -> None:
        empty = tmp_path / "val"
        empty.mkdir()
        (empty / ".DS_Store").write_bytes(b"view settings")
        code, _, err = _run(capsys, tmp_path, *BASE, "--split-path", str(empty))
        assert code == 2 and "holds no files" in err

    def test_overlapping_split_paths_count_each_file_once(self, tmp_path: Path) -> None:
        split = _split(tmp_path)
        assert directory_split_hash([split, split / "a"]) == directory_split_hash([split])
        assert directory_split_hash([split, split]) == directory_split_hash([split])

    def test_yolo_split_matches_the_report(self, make_project, capsys: pytest.CaptureFixture) -> None:
        root = make_project()
        args = [*BASE[:5], "detection", *BASE[6:11], "ultralytics==8.3.40", "--metric", "box_map50_95=0.5",
                "--condition", "input_size=640", "--data-yaml", str(root / "data.yaml")]
        _, record, _ = _run(capsys, root, *args)
        report = inspect_project(root, runner=FakeRunner({}), reader=lambda _: None, now=lambda: NOW,
                                 sleep=lambda _: None, system="Linux")
        assert record is not None
        assert record["dataset"]["split_hash"] == report["data_profile"]["val_split_hash"]
        assert record["dataset"]["unnamed_classes"] == report["data_profile"]["val_unnamed_classes"] == "none"

    def test_without_a_split_the_hash_is_null_with_a_warning(self, tmp_path: Path,
                                                            capsys: pytest.CaptureFixture) -> None:
        _, record, err = _run(capsys, tmp_path, *BASE)
        assert record is not None and record["dataset"]["split_hash"] is None
        assert "split_hash" in err


class TestRefusals:
    @pytest.mark.parametrize("args, fragment", [
        (["--metric", "top1_accuracy"], "--metric"),
        (["--metric", "top1_accuracy=high"], "--metric"),
        (["--metric", "top1_accuracy=nan"], "--metric"),
        (["--metric", "top1_accuracy=0.9:permille"], "scale"),
        (["--metric", "top1_accuracy=91.3"], "raw_scale"),
        (["--metric", "unknown_metric=0.5"], "definition"),
        (["--condition", "input_size"], "--condition"),
        (["--condition", "Bad-Name=1"], "condition name"),
        (["--step", "30"], "--step-unit"),
        (["--split-path", "does/not/exist"], "--split-path"),
        (["--checkpoint", "missing.pt"], "--checkpoint"),
        (["--source", "/etc/hosts"], "--source"),
    ])
    def test_invalid_input_exits_2(self, tmp_path: Path, capsys: pytest.CaptureFixture, args: list[str],
                                   fragment: str) -> None:
        base = BASE[:-2] if args[0] == "--metric" else BASE
        code, _, err = _run(capsys, tmp_path, *base, *args)
        assert code == 2 and fragment in err

    @pytest.mark.parametrize("closed, mode, flag", [
        *[("files", 0o600, flag) for flag in ("--checkpoint", "--evidence", "--source", "--split-path")],
        *[("files/a.json", 0, flag) for flag in ("--checkpoint", "--evidence", "--split-path")],
    ])
    def test_a_file_without_permission_exits_2(self, tmp_path: Path, capsys: pytest.CaptureFixture, deny,
                                               closed: str, mode: int, flag: str) -> None:
        path = tmp_path / "files" / "a.json"
        path.parent.mkdir()
        path.write_text("{}")
        deny(tmp_path / closed, mode)
        code, _, err = _run(capsys, tmp_path, *BASE, flag, str(path))
        assert code == 2 and err.startswith(f"error: {flag}") and "could not be read" in err

    @pytest.mark.parametrize("closed, mode", [("a", 0), ("a", 0o600), ("a/1.jpg", 0)])
    def test_a_split_with_an_unreadable_part_has_no_hash(self, tmp_path: Path, capsys: pytest.CaptureFixture, deny,
                                                         closed: str, mode: int) -> None:
        split = _split(tmp_path)
        deny(split / closed, mode)
        code, _, err = _run(capsys, tmp_path, *BASE, "--split-path", str(split))
        assert code == 2 and err.startswith("error: --split-path") and "could not be read" in err

    def test_a_project_that_cannot_be_reached_exits_2(self, tmp_path: Path, capsys: pytest.CaptureFixture, deny) -> None:
        (tmp_path / "closed" / "project").mkdir(parents=True)
        deny(tmp_path / "closed", 0o600)
        code, _, err = _run(capsys, tmp_path / "closed" / "project", *BASE)
        assert (code, err) == (2, "error: --project could not be read\n")

    def test_errors_never_echo_values(self, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
        code, _, err = _run(capsys, tmp_path, *BASE, "--condition", f"input_size{SECRET_VALUE}")
        assert code == 2 and SECRET_VALUE not in err

    def test_custom_metric_is_allowed_with_a_reminder(self, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
        _, record, err = _run(capsys, tmp_path, *BASE, "--metric", "custom.recall_at_5=0.8")
        assert record is not None and record["metrics"][-1] == {"metric_id": "custom.recall_at_5", "raw_value": 0.8}
        assert "metric_definitions" in err


EVIDENCE = {"per_class": {"classes": [{"name": "rose", "support": 500, "f1": 0.95},
                                      {"name": "orchid", "support": 20, "f1": 0.52}]}}


class TestEvidence:

    def _file(self, root: Path, content: object) -> Path:
        path = root / "out" / "evidence.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(content))
        return path

    def test_evidence_file_is_attached(self, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
        path = self._file(tmp_path, EVIDENCE)
        code, record, _ = _run(capsys, tmp_path, *BASE, "--evidence", str(path))
        assert code == 0 and record is not None and record["evidence"] == EVIDENCE

    def test_without_evidence_a_note_names_it(self, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
        _, record, err = _run(capsys, tmp_path, *BASE)
        assert record is not None and "evidence" not in record and "--evidence" in err

    @pytest.mark.parametrize("content, fragment", [
        ({"ap_by_iou": {"values": [{"iou": 0.5, "ap": 0.7}, {"iou": 0.75, "ap": 0.5}]}}, "detection"),
        ({"per_class": {"classes": []}}, "invalid"),
        ([1, 2], "--evidence"),
    ])
    def test_invalid_evidence_exits_2(self, tmp_path: Path, capsys: pytest.CaptureFixture, content: object,
                                      fragment: str) -> None:
        code, _, err = _run(capsys, tmp_path, *BASE, "--evidence", str(self._file(tmp_path, content)))
        assert code == 2 and fragment in err

    def test_missing_evidence_file_exits_2(self, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
        code, _, err = _run(capsys, tmp_path, *BASE, "--evidence", "missing.json")
        assert code == 2 and "--evidence" in err
