from __future__ import annotations

from datetime import datetime, timezone

import pytest
from conftest import FakeRunner
from profile_hardware import (
    ALLOWED_COMMANDS,
    GPU_SPEC_COMMAND,
    GPU_USAGE_COMMAND,
    LSCPU_COMMAND,
    NVCC_COMMAND,
    analysis_host,
    deployment_device,
    gpu_metrics,
    run_allowed,
    training_device,
)

NOW = datetime(2026, 12, 1, 7, 0, tzinfo=timezone.utc)
LSCPU = "Model name:          AMD Ryzen 9 7950X\nCPU(s):              32\nCore(s) per socket:  16\nSocket(s):           1\n"
MEMINFO = "MemTotal:       65536000 kB\nMemFree:        1000 kB\n"
OS_RELEASE = 'NAME="Ubuntu"\nVERSION_ID="22.04"\nPRETTY_NAME="Ubuntu 22.04.4 LTS"\n'


def _reader(files: dict[str, str]):
    return lambda path: files.get(path)


def _linux_runner(**overrides: str | None) -> FakeRunner:
    outputs = {
        GPU_SPEC_COMMAND: "0, NVIDIA GeForce RTX 4090, 24564, 550.54.14\n",
        GPU_USAGE_COMMAND: "78, 10342\n",
        LSCPU_COMMAND: LSCPU,
        NVCC_COMMAND: "Cuda compilation tools, release 12.4, V12.4.131\n",
    }
    outputs.update(overrides)
    return FakeRunner(outputs)


LINUX_FILES = {"/proc/meminfo": MEMINFO, "/etc/os-release": OS_RELEASE}


class TestAllowlist:
    def test_rejects_commands_outside_allowlist(self) -> None:
        with pytest.raises(PermissionError):
            run_allowed(("cat", "/etc/passwd"))

    def test_rejects_modified_allowed_command(self) -> None:
        with pytest.raises(PermissionError):
            run_allowed(("nvidia-smi", "--query-gpu=name", "--format=csv"))

    def test_missing_binary_returns_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("profile_hardware.shutil.which", lambda _: None)
        assert run_allowed(NVCC_COMMAND) is None

    def test_profiler_only_issues_allowed_commands(self) -> None:
        runner = _linux_runner()
        analysis_host(runner, _reader(LINUX_FILES), system="Linux")
        gpu_metrics(runner, samples=2, interval=0, now=lambda: NOW, sleep=lambda _: None)
        assert runner.calls and all(call in ALLOWED_COMMANDS for call in runner.calls)


class TestAnalysisHost:
    def test_linux_with_gpu(self) -> None:
        host = analysis_host(_linux_runner(), _reader(LINUX_FILES), system="Linux")
        assert host["role"] == "analysis_host"
        assert host["source"] == "DETECTED"
        assert host["os"] == {"name": "Ubuntu", "version": "22.04"}
        assert host["cpu"] == {"model": "AMD Ryzen 9 7950X", "cores": 16, "threads": 32}
        assert host["ram_gib"] == 62.5
        assert host["gpus"] == [{
            "index": 0, "name": "NVIDIA GeForce RTX 4090", "memory_total_gib": 23.99, "driver_version": "550.54.14",
        }]
        assert host["cuda_toolkit_version"] == "12.4"

    def test_no_gpu(self) -> None:
        runner = _linux_runner()
        runner.outputs[GPU_SPEC_COMMAND] = None
        runner.outputs[NVCC_COMMAND] = None
        host = analysis_host(runner, _reader(LINUX_FILES), system="Linux")
        assert host["gpus"] == []
        assert host["cuda_toolkit_version"] is None
        assert host["accessible"] is True


class TestGpuMetrics:
    def test_averages_utilization_and_reports_memory(self) -> None:
        runner = _linux_runner()
        runner.outputs[GPU_USAGE_COMMAND] = "70, 10000\n"
        memory, activity = gpu_metrics(runner, samples=3, interval=1.0, now=lambda: NOW, sleep=lambda _: None)
        assert activity["value"] == pytest.approx(0.70)
        assert activity["provenance"]["conditions"] == {
            "sample_count": 3, "sample_interval_s": 1.0, "gpu_count": 1, "aggregation": "mean",
        }
        assert activity["provenance"]["measured_at"] == "2026-12-01T07:00:00Z"
        assert memory["value"] == pytest.approx(9.77, abs=0.01)
        assert memory["unit"] == "GiB"

    def test_multi_gpu_sums_memory(self) -> None:
        runner = _linux_runner()
        runner.outputs[GPU_USAGE_COMMAND] = "50, 1024\n100, 2048\n"
        memory, activity = gpu_metrics(runner, samples=1, interval=0, now=lambda: NOW, sleep=lambda _: None)
        assert memory["value"] == pytest.approx(3.0)
        assert activity["value"] == pytest.approx(0.75)

    def test_nvidia_smi_unavailable_is_unknown(self) -> None:
        runner = _linux_runner()
        runner.outputs[GPU_USAGE_COMMAND] = None
        memory, activity = gpu_metrics(runner, samples=3, interval=1.0, now=lambda: NOW, sleep=lambda _: None)
        assert memory["status"] == activity["status"] == "UNKNOWN"
        assert "nvidia-smi" in memory["reason"]

    def test_unparseable_output_is_unknown(self) -> None:
        runner = _linux_runner()
        runner.outputs[GPU_USAGE_COMMAND] = "[N/A], [N/A]\n"
        memory, _ = gpu_metrics(runner, samples=1, interval=0, now=lambda: NOW, sleep=lambda _: None)
        assert memory["status"] == "UNKNOWN"


class TestDeclaredDevices:
    def test_training_device_from_args(self) -> None:
        device = training_device({"device": "0"}, {"version": 1})
        assert device == {"role": "training_device", "source": "DECLARED", "accessible": False,
                          "label": "cuda:0", "reason": "declared in args.yaml; not queried"}

    def test_training_device_cpu(self) -> None:
        assert training_device({"device": "cpu"}, {"version": 1})["label"] == "cpu"

    def test_user_specified_overrides_args(self) -> None:
        config = {"version": 1, "devices": {"training_device": {"label": "RTX 4090 workstation"}}}
        device = training_device({"device": "0"}, config)
        assert device["source"] == "USER_SPECIFIED"
        assert device["label"] == "RTX 4090 workstation"

    def test_training_device_unknown(self) -> None:
        device = training_device({}, {"version": 1})
        assert device["source"] == "UNKNOWN"
        assert device["reason"]

    def test_deployment_device_unknown_by_default(self) -> None:
        device = deployment_device({"version": 1})
        assert device["source"] == "UNKNOWN"

    def test_deployment_device_user_specified(self) -> None:
        config = {"version": 1, "devices": {"deployment_device": {"label": "RPi 5 + Hailo-8L", "runtime": "HailoRT"}}}
        device = deployment_device(config)
        assert device["source"] == "USER_SPECIFIED"
        assert device["label"] == "RPi 5 + Hailo-8L (HailoRT)"
