# performance-is-errthing <tool-version> report

Primary metric: `box_map50_95`; secondary: `box_map50`.

Framework: none detected (no training run file found).

## System Profile

| Role | Source | Details |
|---|---|---|
| analysis_host | DETECTED | Ubuntu 24.04; AMD Ryzen 7 7700X; no NVIDIA GPU detected; 62.5 GiB RAM |
| training_device | UNKNOWN | no device in args.yaml or inspector.yaml |
| deployment_device | UNKNOWN | not specified in inspector.yaml |

## Metrics

| Metric | Value | Status | Comparability | Source |
|---|---|---|---|---|
| box_map50_95 | — | UNKNOWN | N/A | no results.csv from a training run found in the project |
| box_map50 | — | UNKNOWN | N/A | no results.csv from a training run found in the project |
| training_convergence | — | UNKNOWN | N/A | no results.csv from a training run found in the project |
| data_sufficiency | — | UNKNOWN | N/A | no scaling_runs.yaml with runs at several data scales |
| gpu_memory_used | — | UNKNOWN | N/A | nvidia-smi is unavailable or returned no readable GPU usage on the analysis host |
| gpu_compute_activity | — | UNKNOWN | N/A | nvidia-smi is unavailable or returned no readable GPU usage on the analysis host |
| throughput | — | UNKNOWN | N/A | no throughput_measurements in inspector.yaml |
| runtime_compatibility | — | UNKNOWN | N/A | no exact ultralytics or torch version declared in a lockfile, pinned requirements, or project virtualenv |

## Evaluations

### `n320-val` · detection · yolo11n · val split

Evaluator: ultralytics 8.4.226 · Source: declared in evaluations.json

| Metric | Value | Status | Level | Baseline | Comparability |
|---|---|---|---|---|---|
| box_map50_95 | 41.2% | MEASURED | read | — | N/A |

- `box_map50_95` next level needs: a baseline in evaluations.json for box_map50_95 with the same evaluator package and exact version, split_hash, and conditions (input_size)

### `n320-hailo` · detection · yolo11n · val split

Evaluator: hailortcli 4.20.0 · Source: declared in evaluations.json

| Metric | Value | Status | Level | Baseline | Comparability |
|---|---|---|---|---|---|
| latency_p95 | 18.4 ms | MEASURED | read | — | N/A |
| peak_memory | 0.62 GiB | MEASURED | read | — | N/A |

- `latency_p95` next level needs: a baseline in evaluations.json for latency_p95 with the same evaluator package and exact version, split_hash, and conditions (input_size, batch_size, precision, device, includes_pre_post)
- `peak_memory` next level needs: a baseline in evaluations.json for peak_memory with the same evaluator package and exact version, split_hash, and conditions (batch_size, precision, device)

### `s320-val` · detection · yolo11s · val split

Evaluator: ultralytics 8.4.226 · Source: declared in evaluations.json

| Metric | Value | Status | Level | Baseline | Comparability |
|---|---|---|---|---|---|
| box_map50_95 | 46.8% | MEASURED | read | — | N/A |

- `box_map50_95` next level needs: a baseline in evaluations.json for box_map50_95 with the same evaluator package and exact version, split_hash, and conditions (input_size)

### `s320-hailo` · detection · yolo11s · val split

Evaluator: hailortcli 4.20.0 · Source: declared in evaluations.json

| Metric | Value | Status | Level | Baseline | Comparability |
|---|---|---|---|---|---|
| latency_p95 | 41.7 ms | MEASURED | read | — | N/A |
| peak_memory | 1.18 GiB | MEASURED | read | — | N/A |

- `latency_p95` next level needs: a baseline in evaluations.json for latency_p95 with the same evaluator package and exact version, split_hash, and conditions (input_size, batch_size, precision, device, includes_pre_post)
- `peak_memory` next level needs: a baseline in evaluations.json for peak_memory with the same evaluator package and exact version, split_hash, and conditions (batch_size, precision, device)

### `s640-val` · detection · yolo11s · val split

Evaluator: ultralytics 8.4.226 · Source: declared in evaluations.json

| Metric | Value | Status | Level | Baseline | Comparability |
|---|---|---|---|---|---|
| box_map50_95 | 53.1% | MEASURED | read | — | N/A |

- `box_map50_95` next level needs: a baseline in evaluations.json for box_map50_95 with the same evaluator package and exact version, split_hash, and conditions (input_size)

### `s640-hailo` · detection · yolo11s · val split

Evaluator: hailortcli 4.20.0 · Source: declared in evaluations.json

| Metric | Value | Status | Level | Baseline | Comparability |
|---|---|---|---|---|---|
| latency_p95 | 137.2 ms | MEASURED | read | — | N/A |
| peak_memory | 1.94 GiB | MEASURED | read | — | N/A |

- `latency_p95` next level needs: a baseline in evaluations.json for latency_p95 with the same evaluator package and exact version, split_hash, and conditions (input_size, batch_size, precision, device, includes_pre_post)
- `peak_memory` next level needs: a baseline in evaluations.json for peak_memory with the same evaluator package and exact version, split_hash, and conditions (batch_size, precision, device)

### `m320-val` · detection · yolo11m · val split

Evaluator: ultralytics 8.4.226 · Source: declared in evaluations.json

| Metric | Value | Status | Level | Baseline | Comparability |
|---|---|---|---|---|---|
| box_map50_95 | 49.7% | MEASURED | read | — | N/A |

- `box_map50_95` next level needs: a baseline in evaluations.json for box_map50_95 with the same evaluator package and exact version, split_hash, and conditions (input_size)

## Training Progress

Training bar not drawn: no results.csv from a training run found in the project. Needs: an Ultralytics results.csv for the analyzed run with the primary metric column filled

## Saturation Bar

Saturation bar not drawn: no scaling_runs.yaml with runs at several data scales. Needs: a scaling_runs.yaml listing training runs at 4 or more distinct data scales (one more for holdout validation); three or more repeats per scale with a different seed or data subset (recommended; D* needs at least two); for every run: its results.csv and args.yaml, the validation split hash recorded right after training, and the exact evaluator version

## Environment Best

Deployment device: RPi 5 + Hailo-8L · constraints: latency_p95 ≤ 50 ms, peak_memory ≤ 2 GiB

| Setting | box_map50_95 | latency_p95 | peak_memory | Status |
|---|---|---|---|---|
| `yolo11n-320` | 41.2% | 18.4 ms pass | 0.62 GiB pass | eligible |
| `yolo11s-320` | 46.8% | 41.7 ms pass | 1.18 GiB pass | eligible |
| `yolo11s-640` | 53.1% | 137.2 ms fail | 1.94 GiB pass | not ranked: latency_p95 fail |
| `yolo11m-320` | 49.7% | — unmeasured | — unmeasured | not ranked: latency_p95 unmeasured (no measurement of latency_p95 on the deployment device); peak_memory unmeasured (no measurement of peak_memory on the deployment device) |

Measured accuracy ranking (best among measured setups that meet the constraints):
1. `yolo11s-320` 46.8% (best)
2. `yolo11n-320` 41.2% (−5.6pp)
- The order is not checked against seed noise: 2 setting(s) state no seed_sd, and a small difference may come from the seed alone.

Saturation-point ranking: UNKNOWN (2 eligible setting(s) have no scaling_runs)

## Data Profile

Dataset could not be profiled: no dataset YAML with train, val and names (or nc) keys found. Needs: a dataset YAML with train, val and names (or nc) inside the project directory, referenced by the run's args.yaml data path or the only such YAML in the project

## Training

Convergence: UNKNOWN (no results.csv from a training run found in the project)

## Observations

No rule-based observations.
## Not Computed

- `box_map50_95`: no results.csv from a training run found in the project. Needs: results.csv from an Ultralytics detection training run containing this metric
- `box_map50`: no results.csv from a training run found in the project. Needs: results.csv from an Ultralytics detection training run containing this metric
- `training_convergence`: no results.csv from a training run found in the project. Needs: results.csv with at least max(min_epochs, window + 1) epochs of the primary metric
- `data_sufficiency`: no scaling_runs.yaml with runs at several data scales. Needs: scaling_runs.yaml listing training runs at min_sizes (default 4) or more data scales, trained under identical conditions and evaluated on one fixed evaluation split; for D*: at least 2 runs (seeds) at the largest data scale and at a scale at most half of it
- `gpu_memory_used`: nvidia-smi is unavailable or returned no readable GPU usage on the analysis host. Needs: an NVIDIA GPU on the analysis host with nvidia-smi available
- `gpu_compute_activity`: nvidia-smi is unavailable or returned no readable GPU usage on the analysis host. Needs: an NVIDIA GPU on the analysis host with nvidia-smi available
- `throughput`: no throughput_measurements in inspector.yaml. Needs: throughput_measurements in inspector.yaml (and throughput_baselines for a comparison)
- `runtime_compatibility`: no exact ultralytics or torch version declared in a lockfile, pinned requirements, or project virtualenv. Needs: exact ultralytics or torch versions in uv.lock, poetry.lock, Pipfile.lock, or pinned requirements

## Notes

- utilization.gpu is the fraction of the sampling period during which one or more GPU kernels were executing. It does not represent efficiency relative to peak compute.
- High memory utilization does not by itself indicate good performance.
- Gaps are reported in percentage points (accuracy) or fps (throughput) and only when evaluation conditions match. They are never expressed as a ratio of the baseline.
