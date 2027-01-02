"""Device profiles for the analysis host and the declared training and deployment devices.

Only the exact commands in ALLOWED_COMMANDS may run, without a shell and with a timeout. Each runs by the absolute
path found on PATH, skipping relative PATH entries and anything inside the project or the current directory. Other
host facts come only from the files and operating system queries in ALLOWED_SOURCES.
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from common import is_within, metric, unknown

GPU_SPEC_COMMAND = (
    "nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader,nounits",
)
GPU_USAGE_COMMAND = ("nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits")
LSCPU_COMMAND = ("lscpu",)
NVCC_COMMAND = ("nvcc", "--version")
SYSCTL_CPU_COMMAND = ("sysctl", "-n", "machdep.cpu.brand_string")
SYSCTL_MEMORY_COMMAND = ("sysctl", "-n", "hw.memsize")
SYSCTL_THREADS_COMMAND = ("sysctl", "-n", "hw.ncpu")
SYSCTL_CORES_COMMAND = ("sysctl", "-n", "hw.physicalcpu")
ALLOWED_COMMANDS = frozenset({
    GPU_SPEC_COMMAND, GPU_USAGE_COMMAND, LSCPU_COMMAND, NVCC_COMMAND,
    SYSCTL_CPU_COMMAND, SYSCTL_MEMORY_COMMAND, SYSCTL_THREADS_COMMAND, SYSCTL_CORES_COMMAND,
})

OS_RELEASE_FILE = "/etc/os-release"
MEMINFO_FILE = "/proc/meminfo"
MACOS_VERSION = "macos:product_version"
WINDOWS_RELEASE = "windows:release"
WINDOWS_CPU_NAME = "windows:cpu_name"
WINDOWS_MEMORY_BYTES = "windows:memory_bytes"
PLATFORM_RELEASE = "platform:release"
PLATFORM_PROCESSOR = "platform:processor"
PLATFORM_CPU_COUNT = "platform:cpu_count"
ALLOWED_FILES = frozenset({MEMINFO_FILE, OS_RELEASE_FILE})
COMMAND_TIMEOUT_S = 10
MIB_PER_GIB = 1024

Runner = Callable[[tuple[str, ...]], "str | None"]
Reader = Callable[[str], "str | None"]


def _candidates(directory: Path, name: str) -> list[Path]:
    if sys.platform != "win32":
        return [directory / name]
    extensions = [e for e in os.environ.get("PATHEXT", ".COM;.EXE;.BAT;.CMD").split(os.pathsep) if e]
    return [directory / (name + extension.lower()) for extension in extensions]


def _inside(path: Path, root: Path) -> bool:
    """True if the path, before resolving symbolic links, lies under the root."""
    return Path(os.path.abspath(path)).is_relative_to(Path(os.path.abspath(root)))


def find_executable(name: str, forbidden_roots: tuple[Path, ...]) -> Path | None:
    """Absolute path of an executable on PATH, ignoring relative entries and anything that resolves inside a
    forbidden root or the current directory, so a project cannot substitute its own binary for a system tool."""
    forbidden = (*forbidden_roots, Path.cwd())
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        if not entry or not os.path.isabs(entry):
            continue
        for candidate in _candidates(Path(entry), name):
            resolved = _usable(candidate)
            if resolved and not any(_inside(candidate, root) or is_within(resolved, root) for root in forbidden):
                return resolved
    return None


def _usable(candidate: Path) -> Path | None:
    """Resolved path of an executable candidate, or None if it is missing, not executable, or cannot be inspected."""
    try:
        if not (candidate.is_file() and os.access(candidate, os.X_OK)):
            return None
        return candidate.resolve()
    except (OSError, RuntimeError):
        return None


def run_allowed(command: tuple[str, ...], forbidden_roots: tuple[Path, ...] = ()) -> str | None:
    """Run an allowlisted command and return stdout, or None if it is unavailable or fails."""
    if command not in ALLOWED_COMMANDS:
        raise PermissionError(f"command not in allowlist: {command[0]}")
    executable = find_executable(command[0], forbidden_roots)
    if executable is None:
        return None
    try:
        completed = subprocess.run(
            [str(executable), *command[1:]], capture_output=True, encoding="utf-8", errors="replace",
            timeout=COMMAND_TIMEOUT_S, check=False,
        )
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
    return completed.stdout if completed.returncode == 0 else None


def make_runner(project_root: Path) -> Runner:
    """A runner that also refuses executables inside the analyzed project."""
    root = Path(project_root)
    return lambda command: run_allowed(command, (root,))


def _windows_cpu_name() -> str | None:
    if sys.platform != "win32":
        return None
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
    except OSError:
        return None
    return str(value).strip() or None


def _windows_memory_bytes() -> str | None:
    if sys.platform != "win32":
        return None
    import ctypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in (
                "ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual",
            )
        ]

    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return str(status.ullTotalPhys)


def _cpu_count() -> str | None:
    count = os.cpu_count()
    return str(count) if count else None


API_SOURCES: dict[str, Callable[[], str | None]] = {
    MACOS_VERSION: lambda: platform.mac_ver()[0] or None,
    WINDOWS_RELEASE: lambda: platform.release() or None,
    WINDOWS_CPU_NAME: _windows_cpu_name,
    WINDOWS_MEMORY_BYTES: _windows_memory_bytes,
    PLATFORM_RELEASE: lambda: platform.release() or None,
    PLATFORM_PROCESSOR: lambda: platform.processor() or platform.machine() or None,
    PLATFORM_CPU_COUNT: _cpu_count,
}
ALLOWED_SOURCES = ALLOWED_FILES | frozenset(API_SOURCES)


def read_allowed(source: str) -> str | None:
    """Read an allowlisted file or operating system query; None if it is unavailable on this host."""
    if source not in ALLOWED_SOURCES:
        raise PermissionError(f"source not in allowlist: {source}")
    if source in API_SOURCES:
        try:
            return API_SOURCES[source]()
        except (OSError, ValueError, AttributeError):
            return None
    file = Path(source)
    return file.read_text(encoding="utf-8", errors="replace") if file.is_file() else None


def _positive_int(text: str | None) -> int | None:
    try:
        value = int((text or "").strip())
    except ValueError:
        return None
    return value if value > 0 else None


def _text(value: str | None) -> str | None:
    return (value or "").strip() or None


def _os_info(reader: Reader, system: str) -> dict[str, str]:
    if system == "Linux":
        fields = dict(re.findall(r'^(\w+)="?([^"\n]*)"?$', reader(OS_RELEASE_FILE) or "", flags=re.MULTILINE))
        if "NAME" in fields:
            return {"name": fields["NAME"], "version": fields.get("VERSION_ID", "")}
    if system == "Darwin":
        return {"name": "macOS", "version": _text(reader(MACOS_VERSION)) or ""}
    if system == "Windows":
        return {"name": "Windows", "version": _text(reader(WINDOWS_RELEASE)) or ""}
    return {"name": system, "version": _text(reader(PLATFORM_RELEASE)) or ""}


def _lscpu(runner: Runner) -> dict[str, Any] | None:
    fields = dict(re.findall(r"^([^:\n]+):\s*(.+)$", runner(LSCPU_COMMAND) or "", flags=re.MULTILINE))
    try:
        cores = int(fields["Core(s) per socket"]) * int(fields.get("Socket(s)", "1"))
        return {"model": fields["Model name"].strip(), "cores": cores, "threads": int(fields["CPU(s)"])}
    except (KeyError, ValueError):
        return None


def _cpu_info(runner: Runner, reader: Reader, system: str) -> dict[str, Any] | None:
    if system == "Linux" and (cpu := _lscpu(runner)):
        return cpu
    model = threads = cores = None
    if system == "Darwin":
        model = _text(runner(SYSCTL_CPU_COMMAND))
        threads = _positive_int(runner(SYSCTL_THREADS_COMMAND))
        cores = _positive_int(runner(SYSCTL_CORES_COMMAND))
    elif system == "Windows":
        model = _text(reader(WINDOWS_CPU_NAME))
    model = model or _text(reader(PLATFORM_PROCESSOR))
    threads = threads or _positive_int(reader(PLATFORM_CPU_COUNT))
    fields = {"model": model, "cores": cores, "threads": threads}
    cpu = {key: value for key, value in fields.items() if value is not None}
    return cpu or None


def _gib(byte_count: int | None) -> float | None:
    return round(byte_count / 1024**3, 2) if byte_count else None


def _ram_gib(runner: Runner, reader: Reader, system: str) -> float | None:
    if system == "Linux":
        match = re.search(r"^MemTotal:\s+(\d+)\s+kB", reader(MEMINFO_FILE) or "", flags=re.MULTILINE)
        return _gib(int(match.group(1)) * 1024) if match else None
    if system == "Darwin":
        return _gib(_positive_int(runner(SYSCTL_MEMORY_COMMAND)))
    if system == "Windows":
        return _gib(_positive_int(reader(WINDOWS_MEMORY_BYTES)))
    return None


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
        "cpu": _cpu_info(runner, reader, system),
        "ram_gib": _ram_gib(runner, reader, system),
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
        "gpu_compute_activity", "ratio", round(utilization, 4), raw_value=round(utilization * 100, 2),
        raw_scale="percent",
        provenance={**base, "conditions": {
            "sample_count": samples, "sample_interval_s": interval, "gpu_count": gpu_count, "aggregation": "mean",
        }},
    )
    return memory, activity


def _device_label(device: Any) -> str | None:
    """The devices of args.yaml, which Ultralytics takes as 0, "0,1", [0, 1], "cuda" (the first) or "cuda:0,cuda:1"."""
    if device is None or device == "":
        return None
    text = re.sub(r"cuda:|[\s()\[\]'\"]", "", str(device).lower())
    if text in {"cpu", "mps"}:
        return text
    if text == "cuda":
        return "cuda:0"
    if re.fullmatch(r"\d+(,\d+)*", text):
        return ",".join(f"cuda:{i}" for i in text.split(","))
    return "unrecognized device setting"


def _spec_label(spec: dict[str, Any]) -> str:
    extras = [spec[k] for k in ("accelerator", "runtime") if spec.get(k)]
    return f"{spec['label']} ({', '.join(extras)})" if extras else spec["label"]


def training_device(args: dict[str, Any], config: dict[str, Any], args_problem: str | None = None) -> dict[str, Any]:
    spec = config.get("devices", {}).get("training_device")
    if spec:
        return {"role": "training_device", "source": "USER_SPECIFIED", "accessible": False,
                "label": _spec_label(spec), "reason": "specified in inspector.yaml; not queried"}
    label = _device_label(args.get("device"))
    if label:
        return {"role": "training_device", "source": "DECLARED", "accessible": False,
                "label": label, "reason": "declared in args.yaml; not queried"}
    return {"role": "training_device", "source": "UNKNOWN", "accessible": False,
            "reason": (f"{args_problem}, and inspector.yaml names no training device" if args_problem
                       else "no device in args.yaml or inspector.yaml")}


def deployment_device(config: dict[str, Any]) -> dict[str, Any]:
    spec = config.get("devices", {}).get("deployment_device")
    if spec:
        return {"role": "deployment_device", "source": "USER_SPECIFIED", "accessible": False,
                "label": _spec_label(spec), "reason": "specified in inspector.yaml; not queried"}
    return {"role": "deployment_device", "source": "UNKNOWN", "accessible": False,
            "reason": "not specified in inspector.yaml"}
