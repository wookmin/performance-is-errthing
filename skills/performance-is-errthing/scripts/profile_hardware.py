"""Device profiles for the analysis host and the declared training and deployment devices.

Only the exact commands in ALLOWED_COMMANDS may run. They run without a shell and with a timeout.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from common import metric, unknown

GPU_SPEC_COMMAND = (
    "nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader,nounits",
)
GPU_USAGE_COMMAND = ("nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits")
LSCPU_COMMAND = ("lscpu",)
NVCC_COMMAND = ("nvcc", "--version")
ALLOWED_COMMANDS = frozenset({GPU_SPEC_COMMAND, GPU_USAGE_COMMAND, LSCPU_COMMAND, NVCC_COMMAND})
ALLOWED_FILES = frozenset({"/proc/meminfo", "/etc/os-release"})
COMMAND_TIMEOUT_S = 10
MIB_PER_GIB = 1024

Runner = Callable[[tuple[str, ...]], "str | None"]
Reader = Callable[[str], "str | None"]


def run_allowed(command: tuple[str, ...]) -> str | None:
    """Run an allowlisted command and return stdout, or None if it is unavailable or fails."""
    if command not in ALLOWED_COMMANDS:
        raise PermissionError(f"command not in allowlist: {command[0]}")
    if shutil.which(command[0]) is None:
        return None
    try:
        completed = subprocess.run(
            list(command), capture_output=True, encoding="utf-8", errors="replace",
            timeout=COMMAND_TIMEOUT_S, check=False,
        )
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
    return completed.stdout if completed.returncode == 0 else None


def read_allowed(path: str) -> str | None:
    if path not in ALLOWED_FILES:
        raise PermissionError(f"file not in allowlist: {path}")
    file = Path(path)
    return file.read_text(errors="replace") if file.is_file() else None


def _os_info(reader: Reader, system: str) -> dict[str, str]:
    text = reader("/etc/os-release") if system == "Linux" else None
    if text:
        fields = dict(re.findall(r'^(\w+)="?([^"\n]*)"?$', text, flags=re.MULTILINE))
        if "NAME" in fields:
            return {"name": fields["NAME"], "version": fields.get("VERSION_ID", "")}
    return {"name": system or platform.system(), "version": platform.release()}


def _cpu_info(runner: Runner) -> dict[str, Any] | None:
    text = runner(LSCPU_COMMAND)
    if text:
        fields = dict(re.findall(r"^([^:\n]+):\s*(.+)$", text, flags=re.MULTILINE))
        try:
            cores = int(fields["Core(s) per socket"]) * int(fields.get("Socket(s)", "1"))
            return {"model": fields["Model name"].strip(), "cores": cores, "threads": int(fields["CPU(s)"])}
        except (KeyError, ValueError):
            pass
    threads = os.cpu_count()
    cpu: dict[str, Any] = {"model": platform.processor() or platform.machine()}
    if threads:
        cpu["threads"] = threads
    return cpu


def _ram_gib(reader: Reader) -> float | None:
    text = reader("/proc/meminfo")
    match = re.search(r"^MemTotal:\s+(\d+)\s+kB", text or "", flags=re.MULTILINE)
    return round(int(match.group(1)) / 1024 / 1024, 2) if match else None


def _gpus(runner: Runner) -> list[dict[str, Any]]:
    gpus = []
    for line in (runner(GPU_SPEC_COMMAND) or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 4:
            continue
        index, name, memory, driver = parts
        try:
            gpus.append({
                "index": int(index),
                "name": name,
                "memory_total_gib": round(float(memory) / MIB_PER_GIB, 2),
                "driver_version": driver,
            })
        except ValueError:
            continue
    return gpus


def _cuda_toolkit(runner: Runner) -> str | None:
    match = re.search(r"release (\d+\.\d+)", runner(NVCC_COMMAND) or "")
    return match.group(1) if match else None


def analysis_host(runner: Runner = run_allowed, reader: Reader = read_allowed, system: str | None = None) -> dict[str, Any]:
    system = system or platform.system()
    return {
        "role": "analysis_host",
        "source": "DETECTED",
        "accessible": True,
        "os": _os_info(reader, system),
        "cpu": _cpu_info(runner),
        "ram_gib": _ram_gib(reader) if system == "Linux" else None,
        "gpus": _gpus(runner),
        "cuda_toolkit_version": _cuda_toolkit(runner),
    }


def _parse_usage(text: str) -> list[tuple[float, float]] | None:
    rows = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        try:
            rows.append((float(parts[0]), float(parts[1])))
        except (IndexError, ValueError):
            return None
    return rows or None


def gpu_metrics(
    runner: Runner = run_allowed,
    samples: int = 3,
    interval: float = 1.0,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[dict[str, Any], dict[str, Any]]:
    measured_at = now().astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    readings: list[list[tuple[float, float]]] = []
    for index in range(samples):
        if index:
            sleep(interval)
        text = runner(GPU_USAGE_COMMAND)
        parsed = _parse_usage(text) if text else None
        if parsed is None:
            reason = "nvidia-smi is unavailable or returned no readable GPU usage on the analysis host"
            return unknown("gpu_memory_used", "GiB", reason), unknown("gpu_compute_activity", "ratio", reason)
        readings.append(parsed)

    gpu_count = len(readings[0])
    utilization = sum(u for sample in readings for u, _ in sample) / (len(readings) * gpu_count) / 100
    memory_mib = sum(memory for _, memory in readings[-1])
    base = {"source": "nvidia-smi", "method": "nvidia-smi", "measured_at": measured_at}
    memory = metric(
        "gpu_memory_used", "GiB", round(memory_mib / MIB_PER_GIB, 2),
        provenance={**base, "conditions": {"gpu_count": gpu_count, "aggregation": "sum"}},
    )
    activity = metric(
        "gpu_compute_activity", "ratio", round(utilization, 4),
        provenance={**base, "conditions": {
            "sample_count": samples, "sample_interval_s": interval, "gpu_count": gpu_count, "aggregation": "mean",
        }},
    )
    return memory, activity


def _device_label(device: Any) -> str | None:
    if device is None or device == "":
        return None
    text = str(device).strip().lower().replace(" ", "")
    if text in {"cpu", "mps"}:
        return text
    if re.fullmatch(r"(cuda:)?\d+(,\d+)*", text):
        return ",".join(f"cuda:{i}" for i in text.removeprefix("cuda:").split(","))
    return "unrecognized device setting"


def _spec_label(spec: dict[str, Any]) -> str:
    extras = [spec[k] for k in ("accelerator", "runtime") if spec.get(k)]
    return f"{spec['label']} ({', '.join(extras)})" if extras else spec["label"]


def training_device(args: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    spec = config.get("devices", {}).get("training_device")
    if spec:
        return {"role": "training_device", "source": "USER_SPECIFIED", "accessible": False,
                "label": _spec_label(spec), "reason": "specified in inspector.yaml; not queried"}
    label = _device_label(args.get("device"))
    if label:
        return {"role": "training_device", "source": "DECLARED", "accessible": False,
                "label": label, "reason": "declared in args.yaml; not queried"}
    return {"role": "training_device", "source": "UNKNOWN", "accessible": False,
            "reason": "no device in args.yaml or inspector.yaml"}


def deployment_device(config: dict[str, Any]) -> dict[str, Any]:
    spec = config.get("devices", {}).get("deployment_device")
    if spec:
        return {"role": "deployment_device", "source": "USER_SPECIFIED", "accessible": False,
                "label": _spec_label(spec), "reason": "specified in inspector.yaml; not queried"}
    return {"role": "deployment_device", "source": "UNKNOWN", "accessible": False,
            "reason": "not specified in inspector.yaml"}
