from __future__ import annotations

import csv
import errno
import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import yaml

SECRET_VALUE = "sk-test-DO-NOT-LEAK-0123456789"

RESULTS_HEADER = [
    "epoch",
    "train/box_loss",
    "train/cls_loss",
    "train/dfl_loss",
    "metrics/precision(B)",
    "metrics/recall(B)",
    "metrics/mAP50(B)",
    "metrics/mAP50-95(B)",
    "val/box_loss",
    "val/cls_loss",
    "val/dfl_loss",
]


def plateau_curve(epochs: int = 30) -> list[float]:
    return [min(0.82, 0.30 + 0.04 * epoch) for epoch in range(epochs)]


def rising_curve(epochs: int = 30) -> list[float]:
    return [0.20 + 0.02 * epoch for epoch in range(epochs)]


@dataclass(frozen=True)
class ProjectSpec:
    train_images: dict[str, str] = field(default_factory=lambda: {
        "s1_0001.jpg": "0 0.5 0.5 0.2 0.2",
        "s1_0002.jpg": "1 0.4 0.4 0.1 0.1\n0 0.3 0.3 0.1 0.1",
        "s2_0001.jpg": "0 0.5 0.5 0.3 0.3",
        "s2_0002.jpg": "",
    })
    val_images: dict[str, str] = field(default_factory=lambda: {
        "s3_0001.jpg": "0 0.5 0.5 0.2 0.2",
        "s3_0002.jpg": "1 0.6 0.6 0.2 0.2",
    })
    names: tuple[str, ...] = ("person", "cup")
    map50_95: list[float] | None = field(default_factory=plateau_curve)
    include_map50_95_column: bool = True
    include_results: bool = True
    include_args: bool = True
    lockfile: str | None = "uv"
    inspector_config: dict | None = None
    data_yaml_text: str | None = None


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_images(base: Path, split: str, images: dict[str, str]) -> None:
    for name, label in images.items():
        image = base / "images" / split / name
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(f"image-bytes:{name}".encode())
        if label is not None:
            _write(base / "labels" / split / (Path(name).stem + ".txt"), label)


def _write_results(path: Path, spec: ProjectSpec) -> None:
    header = [h for h in RESULTS_HEADER if spec.include_map50_95_column or h != "metrics/mAP50-95(B)"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([f"{h:>20}" for h in header])
        for epoch, value in enumerate(spec.map50_95 or []):
            row = {
                "epoch": epoch + 1,
                "train/box_loss": 1.5 - 0.01 * epoch,
                "train/cls_loss": 1.0 - 0.01 * epoch,
                "train/dfl_loss": 1.1 - 0.01 * epoch,
                "metrics/precision(B)": 0.8,
                "metrics/recall(B)": 0.7,
                "metrics/mAP50(B)": min(1.0, value + 0.13),
                "metrics/mAP50-95(B)": value,
                "val/box_loss": 1.4 - 0.01 * epoch,
                "val/cls_loss": 0.9 - 0.01 * epoch,
                "val/dfl_loss": 1.0 - 0.01 * epoch,
            }
            writer.writerow([row[h] for h in header])


def build_project(root: Path, spec: ProjectSpec) -> Path:
    dataset = root / "datasets" / "robot"
    _write_images(dataset, "train", spec.train_images)
    _write_images(dataset, "val", spec.val_images)

    data_yaml = spec.data_yaml_text
    if data_yaml is None:
        data_yaml = yaml.safe_dump({
            "path": "datasets/robot",
            "train": "images/train",
            "val": "images/val",
            "names": dict(enumerate(spec.names)),
        })
    _write(root / "data.yaml", data_yaml)

    run = root / "runs" / "detect" / "train"
    if spec.include_args:
        _write(run / "args.yaml", yaml.safe_dump({
            "task": "detect",
            "mode": "train",
            "model": "/home/someone/weights/yolov8s.pt",
            "data": str(root / "data.yaml"),
            "epochs": 30,
            "batch": 16,
            "imgsz": 640,
            "device": "0",
            "seed": 0,
            "optimizer": "auto",
            "save_dir": "/home/someone/private/runs/detect/train",
        }))
        started = (run / "args.yaml").stat().st_mtime - 3600
        os.utime(run / "args.yaml", (started, started))
    if spec.include_results:
        _write_results(run / "results.csv", spec)
    (run / "weights").mkdir(parents=True, exist_ok=True)
    (run / "weights" / "best.pt").write_bytes(b"not-a-real-checkpoint")

    if spec.lockfile == "uv":
        _write(root / "uv.lock", (
            'version = 1\n\n[[package]]\nname = "torch"\nversion = "2.3.1"\n\n'
            '[[package]]\nname = "ultralytics"\nversion = "8.3.40"\n'
        ))
    elif spec.lockfile == "requirements-range":
        _write(root / "requirements.txt", "ultralytics>=8.0\ntorch\n")

    if spec.inspector_config is not None:
        _write(root / "inspector.yaml", yaml.safe_dump(spec.inspector_config))

    _write(root / ".env", f"OPENAI_API_KEY={SECRET_VALUE}\n")
    return root


@pytest.fixture
def make_project(tmp_path: Path) -> Callable[..., Path]:
    def factory(**overrides: object) -> Path:
        return build_project(tmp_path / "project", ProjectSpec(**overrides))

    return factory


@pytest.fixture
def deny() -> Iterator[Callable[..., None]]:
    """Take permissions away from a path until the test ends: 0 denies its content, and 0o600 on a directory denies the
    status of everything in it."""
    if os.name == "nt" or os.geteuid() == 0:
        pytest.skip("permissions are not enforced")
    changed: list[tuple[Path, int]] = []

    def apply(path: Path, mode: int = 0) -> None:
        changed.append((path, path.stat().st_mode))
        path.chmod(mode)
    yield apply
    for path, mode in reversed(changed):
        path.chmod(mode)


@pytest.fixture
def deny_status(monkeypatch: pytest.MonkeyPatch) -> Callable[[Path], None]:
    """Deny the status of single files until the test ends, as a sandbox can: their directory still lists them."""
    denied: set[str] = set()

    def is_denied(path: object) -> bool:
        return isinstance(path, (str, os.PathLike)) and os.fspath(path) in denied

    def refusing(original: Callable) -> Callable:
        def call(path: object, *args: object, **kwargs: object) -> object:
            if is_denied(path):
                raise PermissionError(errno.EPERM, "Operation not permitted", str(path))
            return original(path, *args, **kwargs)
        return call

    def failing(original: Callable) -> Callable:
        return lambda path: not is_denied(path) and original(path)

    for owner in (Path, os):
        for name in ("stat", "lstat"):
            monkeypatch.setattr(owner, name, refusing(getattr(owner, name)))
    for name in ("exists", "isdir", "isfile"):
        monkeypatch.setattr(os.path, name, failing(getattr(os.path, name)))
    return lambda path: denied.add(str(path))


class FakeRunner:
    def __init__(self, outputs: dict[tuple[str, ...], str | None]) -> None:
        self.outputs = outputs
        self.calls: list[tuple[str, ...]] = []

    def __call__(self, command: tuple[str, ...]) -> str | None:
        self.calls.append(command)
        return self.outputs.get(command)
