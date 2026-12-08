# From installation to report

Checks that what users install runs on its bundled examples and produces valid reports, with no project of their own (PRD §12.7).

## The examples

`skills/performance-is-errthing/examples/` ships with the plugin. Each directory is a project the skill can inspect as it is.

| Example | Input | What the report shows |
|---|---|---|
| `ultralytics` | A real Ultralytics `results.csv` and `args.yaml` (yolo11n, 30 epochs on VOC, from the PRD §12.2 scaling runs), no images | Measured `box_map50_95` and `box_map50`, `training_convergence` (not converged: still rising at epoch 30), the training bar, and the declared training device |
| `detectron2` | A Detectron2 `metrics.json` | Measured `box_map50_95` and `box_map50` from the log. With the tolerances in `evaluations.json`, the diagnostics `still_improving` (observed) and `performance_degradation` (not observed). `training_convergence` is `UNKNOWN` for this framework in this version |
| `mmdetection` | An MMDetection `vis_data/scalars.json` | The same, from an MMDetection log |
| `classification`, `regression` | `evaluations.json` only | Recorded metrics, baselines, and diagnostic evidence |
| `deployment` | `evaluations.json` only | The best setup under a deployment device's limits |

## The check

```bash
python3 scripts/check_install.py [SKILL_DIR]
```

`SKILL_DIR` defaults to this repository's skill. For an installed copy it is `<config dir>/plugins/cache/performance-is-errthing/performance-is-errthing/<version>/skills/performance-is-errthing`. For each example the script:

1. copies it to a temporary directory;
2. runs `scripts/run_inspection.py --project <copy>` as SKILL.md runs it, once with `--json` and once without;
3. requires exit 0, a JSON report that validates against `report.schema.json`, the expected framework, a measured `box_map50_95` for the three log examples, evaluation records for the `evaluations.json` examples, and a Markdown report heading;
4. requires every file of the copy to be unchanged.

It exits 1 if any check fails or an example is missing. `tests/test_examples.py` runs it on a copy laid out as the plugin cache holds it. The `install` CI job runs it on Linux, macOS, and Windows, with Python 3.10 and 3.13, after installing only `scripts/requirements.txt`.

## Recorded runs

### v0.10.0 from the marketplace, macOS (2026-12-08)

| Item | Value |
|---|---|
| Host | macOS 27.0.1, Apple M3, no NVIDIA GPU |
| Claude Code | 2.1.337 |
| Python | 3.13.9 in a new virtual environment |
| Config | An empty `CLAUDE_CONFIG_DIR`, so no earlier plugin state was used |

1. `claude plugin marketplace add wookmin/performance-is-errthing` and `claude plugin install performance-is-errthing@performance-is-errthing` installed 0.10.0 into the plugin cache.
2. With no packages installed, `run_inspection.py` exits 1 and names the missing requirement.
3. After `pip install -r scripts/requirements.txt` only, the `classification`, `regression`, and `deployment` examples exit 0 with schema-valid reports, and leave their files unchanged.
4. `check_install.py` on the installed copy reports only `examples missing: detectron2, mmdetection, ultralytics`. Those examples were added after 0.10.0.

The analysis host has no `nvidia-smi`, so `gpu_memory_used` and `gpu_compute_activity` are `UNKNOWN` with the reason "nvidia-smi is unavailable or returned no readable GPU usage on the analysis host", and `devices[0].gpus` is empty. This is the expected result on a host without an NVIDIA GPU.

### NVIDIA GPU, Ubuntu (2026-12-08)

| Item | Value |
|---|---|
| Host | Ubuntu 22.04.5 LTS, kernel 6.8, NVIDIA GeForce RTX 5060 Ti ×1 (8151 MiB), driver 595.112.07, no CUDA toolkit (`nvcc` absent) |
| Python | 3.10.12 in a new virtual environment with only `scripts/requirements.txt` |
| Plugin | Installed from the marketplace into an empty `CLAUDE_CONFIG_DIR`, labeled 0.10.0. The installed files were those of commit `fc3877e` on `main`, identical to the repository, so the marketplace installs the latest commit of the default branch under the version in `plugin.json` |

| Check | Idle | Training load (one small CNN, 2.4 GiB) |
|---|---|---|
| `devices[0].gpus` vs `nvidia-smi` | Same name, 7.96 GiB (8151 MiB), driver | Same |
| `gpu_memory_used` vs `nvidia-smi` | 0.26 GiB vs 270 MiB, `MEASURED` | 2.63 GiB vs 2694 MiB, `MEASURED` |
| `gpu_compute_activity` (5 samples, 1 s apart) vs `nvidia-smi` | 0.026 vs 2%, `MEASURED` | 1.0 vs 100%, `MEASURED` |
| `cuda_toolkit_version` | `null`, as expected without `nvcc` | `null` |

`nvidia-smi` was read about 5 seconds after the report's `measured_at`, which is when sampling starts.

`check_install.py` failed on all six examples, on the installed copy and on `main`, with exit 3: the report failed schema validation at `provenance/conditions/sample_interval_s`. The script passes `--gpu-interval 0`, which `run_inspection.py` accepts, but the schema required an interval greater than 0. Only a host where `nvidia-smi` answers records that interval, so the macOS run and CI never reached it. Before a reboot, the same host's `nvidia-smi` failed with an NVML error; the GPU metrics were then `UNKNOWN` with the reason, and all six examples passed. The schema now allows an interval of 0, and `tests/test_adapter_separation.py` checks a report with a zero interval and a GPU that answers. After this fix (commit `9884b39`), `check_install.py` on the same host passed on all six examples.

## Recording an NVIDIA run

On a Linux or Windows host with an NVIDIA GPU and driver. `check_install.py` is not part of the plugin, so clone the repository for it:

```bash
git clone https://github.com/wookmin/performance-is-errthing.git && cd performance-is-errthing
```

1. Install the plugin into an empty config directory and the runtime requirements into a new environment.
2. Run `check_install.py` on the installed copy, then on the repository's skill.
3. Keep a GPU busy (any training or inference job), then inspect an example with more samples and print what the report says about the GPU.

On Linux, in bash:

```bash
export CLAUDE_CONFIG_DIR="$(mktemp -d)"
claude plugin marketplace add wookmin/performance-is-errthing
claude plugin install performance-is-errthing@performance-is-errthing
skill=$(ls -d "$CLAUDE_CONFIG_DIR"/plugins/cache/performance-is-errthing/performance-is-errthing/*/skills/performance-is-errthing)
python3 -m venv .venv
.venv/bin/python -m pip install -r "$skill/scripts/requirements.txt"
.venv/bin/python scripts/check_install.py "$skill"
.venv/bin/python scripts/check_install.py
example="$(mktemp -d)/ultralytics" && cp -R "$skill/examples/ultralytics" "$example"
.venv/bin/python "$skill/scripts/run_inspection.py" --project "$example" --json --gpu-samples 5 --output report.json > /dev/null
.venv/bin/python -c "import json; r = json.load(open('report.json', encoding='utf-8')); print(json.dumps(r['devices'][0], indent=1)); [print(m['metric_id'], m['value'], m['unit'], m['status'], m['reason']) for m in r['metrics'] if m['metric_id'].startswith('gpu_')]"
```

On Windows, in PowerShell (no virtual environment activation is needed, so the execution policy stays as it is):

```powershell
$env:CLAUDE_CONFIG_DIR = Join-Path $env:TEMP ("pie-config-" + [guid]::NewGuid())
claude plugin marketplace add wookmin/performance-is-errthing
claude plugin install performance-is-errthing@performance-is-errthing
$skill = (Get-ChildItem "$env:CLAUDE_CONFIG_DIR\plugins\cache\performance-is-errthing\performance-is-errthing\*\skills\performance-is-errthing").FullName
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r "$skill\scripts\requirements.txt"
.\.venv\Scripts\python.exe scripts\check_install.py $skill
.\.venv\Scripts\python.exe scripts\check_install.py
$example = Join-Path $env:TEMP ("pie-example-" + [guid]::NewGuid())
Copy-Item -Recurse "$skill\examples\ultralytics" $example
.\.venv\Scripts\python.exe "$skill\scripts\run_inspection.py" --project $example --json --gpu-samples 5 --output report.json | Out-Null
.\.venv\Scripts\python.exe -c "import json; r = json.load(open('report.json', encoding='utf-8')); print(json.dumps(r['devices'][0], indent=1)); [print(m['metric_id'], m['value'], m['unit'], m['status'], m['reason']) for m in r['metrics'] if m['metric_id'].startswith('gpu_')]"
```

`--output` writes the report as UTF-8 on both systems; redirecting standard output in Windows PowerShell 5 would write UTF-16 instead.

4. In the same minute, run `nvidia-smi --query-gpu=index,name,memory.total,driver_version,utilization.gpu,memory.used --format=csv` and compare.

Expected: `check_install.py` passes; `devices[0].gpus` lists every GPU with the name, memory, and driver version `nvidia-smi` shows; `gpu_memory_used` and `gpu_compute_activity` are `MEASURED` and close to the `nvidia-smi` values taken at the same time; `cuda_toolkit_version` matches `nvcc --version` when `nvcc` is on `PATH`, and is `null` otherwise.

Record the result here, without host names, user names, or paths:

| Item | Value |
|---|---|
| Date | |
| Plugin version | |
| OS | |
| GPU(s), driver, CUDA toolkit | |
| Python | |
| `check_install.py`, installed copy and repository | pass / fail (with the failure lines) |
| `devices[0].gpus` matches `nvidia-smi` | yes / no |
| `gpu_memory_used` (report vs `nvidia-smi`) | |
| `gpu_compute_activity` (report vs `nvidia-smi`) | |
| GPU load during measurement | idle, or the job that ran |
| Notes | |
