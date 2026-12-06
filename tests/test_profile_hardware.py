from __future__ import annotations

import os
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
from conftest import FakeRunner
from profile_hardware import (
    ALLOWED_COMMANDS,
    ALLOWED_SOURCES,
    GPU_SPEC_COMMAND,
    GPU_USAGE_COMMAND,
    LSCPU_COMMAND,
    MACOS_VERSION,
    NVCC_COMMAND,
    PLATFORM_CPU_COUNT,
    PLATFORM_PROCESSOR,
    PLATFORM_RELEASE,
    SYSCTL_CORES_COMMAND,
    SYSCTL_CPU_COMMAND,
    SYSCTL_MEMORY_COMMAND,
    SYSCTL_THREADS_COMMAND,
    WINDOWS_CPU_NAME,
    WINDOWS_MEMORY_BYTES,
    WINDOWS_RELEASE,
    analysis_host,
    deployment_device,
    find_executable,
    gpu_metrics,
    make_runner,
    read_allowed,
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
MACOS_OUTPUTS = {
    SYSCTL_CPU_COMMAND: "Apple M3 Pro\n",
    SYSCTL_MEMORY_COMMAND: "38654705664\n",
    SYSCTL_THREADS_COMMAND: "12\n",
    SYSCTL_CORES_COMMAND: "12\n",
}
MACOS_SOURCES = {MACOS_VERSION: "15.1"}
WINDOWS_SOURCES = {
    WINDOWS_RELEASE: "11",
    WINDOWS_CPU_NAME: "13th Gen Intel(R) Core(TM) i7-13700K",
    WINDOWS_MEMORY_BYTES: "34359738368",
    PLATFORM_CPU_COUNT: "24",
}


class TestAllowlist:
    def test_rejects_commands_outside_allowlist(self) -> None:
        with pytest.raises(PermissionError):
            run_allowed(("cat", "/etc/passwd"))

    def test_rejects_modified_allowed_command(self) -> None:
        with pytest.raises(PermissionError):
            run_allowed(("nvidia-smi", "--query-gpu=name", "--format=csv"))

    def test_missing_binary_returns_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("PATH", "")
        assert run_allowed(NVCC_COMMAND) is None

    def test_rejects_sources_outside_allowlist(self) -> None:
        with pytest.raises(PermissionError):
            read_allowed("/etc/shadow")

    @pytest.mark.parametrize("source", sorted(ALLOWED_SOURCES))
    def test_every_allowed_source_reads_without_error_on_this_host(self, source: str) -> None:
        value = read_allowed(source)
        assert value is None or isinstance(value, str)

    @pytest.mark.parametrize("system, outputs, sources", [
        ("Darwin", MACOS_OUTPUTS, MACOS_SOURCES),
        ("Windows", {}, WINDOWS_SOURCES),
    ])
    def test_profiler_uses_only_allowlisted_commands_and_sources(self, system, outputs, sources) -> None:
        runner = FakeRunner(outputs)
        requested: list[str] = []
        analysis_host(runner, lambda key: requested.append(key) or sources.get(key), system=system)
        assert all(call in ALLOWED_COMMANDS for call in runner.calls)
        assert requested and all(key in ALLOWED_SOURCES for key in requested)

    def test_profiler_only_issues_allowed_commands(self) -> None:
        runner = _linux_runner()
        analysis_host(runner, _reader(LINUX_FILES), system="Linux")
        gpu_metrics(runner, samples=2, interval=0, now=lambda: NOW, sleep=lambda _: None)
        assert runner.calls and all(call in ALLOWED_COMMANDS for call in runner.calls)


def _fake_executable(directory: Path, name: str = "nvidia-smi") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (name + (".exe" if sys.platform == "win32" else ""))
    marker = directory / "EXECUTED"
    path.write_text(f"#!/bin/sh\ntouch '{marker}'\necho '0, FAKE, 1, 1'\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


class TestExecutableResolution:
    def test_relative_path_entries_are_ignored(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        _fake_executable(tmp_path)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("PATH", os.pathsep.join([".", "", "bin"]))
        assert find_executable("nvidia-smi", ()) is None

    def test_executable_inside_a_forbidden_root_is_skipped(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        project, system = tmp_path / "project", tmp_path / "system"
        _fake_executable(project / "bin")
        real = _fake_executable(system)
        monkeypatch.setenv("PATH", os.pathsep.join([str(project / "bin"), str(system)]))
        assert find_executable("nvidia-smi", (project,)) == real.resolve()

    def test_current_directory_is_always_forbidden(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        _fake_executable(tmp_path)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("PATH", str(tmp_path))
        assert find_executable("nvidia-smi", ()) is None

    def test_symlink_into_a_forbidden_root_is_skipped(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        project, system = tmp_path / "project", tmp_path / "system"
        target = _fake_executable(project / "tools")
        system.mkdir()
        link = system / target.name
        try:
            link.symlink_to(target)
        except OSError:
            pytest.skip("symbolic links are not available")
        monkeypatch.setenv("PATH", str(system))
        assert find_executable("nvidia-smi", (project,)) is None

    @pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="needs POSIX permissions as a non-root user")
    def test_unreadable_path_entry_is_skipped(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        locked, system = tmp_path / "locked", tmp_path / "system"
        locked.mkdir()
        real = _fake_executable(system)
        locked.chmod(0)
        try:
            monkeypatch.setenv("PATH", os.pathsep.join([str(locked), str(system)]))
            assert find_executable("nvidia-smi", ()) == real.resolve()
        finally:
            locked.chmod(0o700)

    def test_lookup_error_on_one_candidate_moves_to_the_next(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        locked, system = tmp_path / "locked", tmp_path / "system"
        real = _fake_executable(system)
        original = Path.is_file

        def is_file(path: Path) -> bool:
            if path.parent == locked:
                raise PermissionError(13, "Permission denied", str(path))
            return original(path)

        monkeypatch.setattr(Path, "is_file", is_file)
        monkeypatch.setenv("PATH", os.pathsep.join([str(locked), str(system)]))
        assert find_executable("nvidia-smi", ()) == real.resolve()

    def test_unreachable_executable_leaves_hardware_unknown(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def is_file(path: Path) -> bool:
            raise PermissionError(13, "Permission denied", str(path))

        monkeypatch.setattr(Path, "is_file", is_file)
        monkeypatch.setenv("PATH", os.path.abspath(os.sep))
        assert run_allowed(GPU_SPEC_COMMAND) is None

    @pytest.mark.skipif(sys.platform == "win32", reason="uses a POSIX shell script as the stand-in executable")
    def test_project_runner_never_executes_a_project_binary(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        project = tmp_path / "project"
        fake = _fake_executable(project / ".venv" / "bin")
        monkeypatch.setenv("PATH", str(fake.parent))
        assert make_runner(project)(GPU_SPEC_COMMAND) is None
        assert not (fake.parent / "EXECUTED").exists()

    @pytest.mark.skipif(sys.platform == "win32", reason="uses a POSIX shell script as the stand-in executable")
    def test_runner_executes_the_resolved_absolute_path(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = _fake_executable(tmp_path / "system")
        monkeypatch.setenv("PATH", str(fake.parent))
        assert make_runner(tmp_path / "project")(GPU_SPEC_COMMAND) == "0, FAKE, 1, 1\n"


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


    def test_macos(self) -> None:
        runner = FakeRunner(MACOS_OUTPUTS)
        host = analysis_host(runner, _reader(MACOS_SOURCES), system="Darwin")
        assert host["os"] == {"name": "macOS", "version": "15.1"}
        assert host["cpu"] == {"model": "Apple M3 Pro", "cores": 12, "threads": 12}
        assert host["ram_gib"] == 36.0
        assert host["gpus"] == []
        assert LSCPU_COMMAND not in runner.calls

    def test_windows_with_nvidia_gpu(self) -> None:
        runner = FakeRunner({GPU_SPEC_COMMAND: "0, NVIDIA GeForce RTX 4070, 12282, 560.94\n"})
        host = analysis_host(runner, _reader(WINDOWS_SOURCES), system="Windows")
        assert host["os"] == {"name": "Windows", "version": "11"}
        assert host["cpu"] == {"model": "13th Gen Intel(R) Core(TM) i7-13700K", "threads": 24}
        assert host["ram_gib"] == 32.0
        assert host["gpus"][0]["name"] == "NVIDIA GeForce RTX 4070"
        assert LSCPU_COMMAND not in runner.calls

    def test_linux_without_lscpu_falls_back_to_platform_sources(self) -> None:
        sources = {**LINUX_FILES, PLATFORM_PROCESSOR: "x86_64", PLATFORM_CPU_COUNT: "4"}
        host = analysis_host(FakeRunner({}), _reader(sources), system="Linux")
        assert host["cpu"] == {"model": "x86_64", "threads": 4}

    def test_unknown_system_uses_platform_sources(self) -> None:
        sources = {PLATFORM_RELEASE: "14.1", PLATFORM_PROCESSOR: "amd64", PLATFORM_CPU_COUNT: "8"}
        host = analysis_host(FakeRunner({}), _reader(sources), system="FreeBSD")
        assert host["os"] == {"name": "FreeBSD", "version": "14.1"}
        assert host["cpu"] == {"model": "amd64", "threads": 8}
        assert host["ram_gib"] is None

    def test_no_host_information_yields_null_cpu(self) -> None:
        host = analysis_host(FakeRunner({}), _reader({}), system="Darwin")
        assert host["cpu"] is None
        assert host["ram_gib"] is None
        assert host["os"] == {"name": "macOS", "version": ""}

    @pytest.mark.parametrize("bad", ["", "not-a-number", "0", "-4"])
    def test_unparseable_counts_are_ignored(self, bad: str) -> None:
        outputs = {**MACOS_OUTPUTS, SYSCTL_THREADS_COMMAND: bad, SYSCTL_CORES_COMMAND: bad, SYSCTL_MEMORY_COMMAND: bad}
        host = analysis_host(FakeRunner(outputs), _reader(MACOS_SOURCES), system="Darwin")
        assert host["cpu"] == {"model": "Apple M3 Pro"}
        assert host["ram_gib"] is None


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
