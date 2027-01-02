# performance-is-errthing <tool-version> report

Primary metric: `box_map50_95`; secondary: `box_map50`.

Framework: Ultralytics YOLO (`runs/n200_o0_s0/results.csv`, the most recently modified run file). Its results_hash is `sha256:7f89e5ed1fb21a402bafcfb3d84708c3354c7bf739444f7d231f00a293c9deb9`.

## System Profile

| Role | Source | Details |
|---|---|---|
| analysis_host | DETECTED | Ubuntu 24.04; AMD Ryzen 7 7700X; no NVIDIA GPU detected; 62.5 GiB RAM |
| training_device | DECLARED | mps |
| deployment_device | UNKNOWN | not specified in inspector.yaml |

## Metrics

| Metric | Value | Status | Comparability | Source |
|---|---|---|---|---|
| box_map50_95 | 45.9% | MEASURED | N/A | runs/n200_o0_s0/results.csv |
| box_map50 | 65.9% | MEASURED | N/A | runs/n200_o0_s0/results.csv |
| training_convergence | — | UNKNOWN | N/A | only 3 epochs logged; 11 required |
| data_sufficiency | — | UNKNOWN | N/A | incomparable_runs: the runs were evaluated with different evaluator versions |
| gpu_memory_used | — | UNKNOWN | N/A | nvidia-smi is unavailable or returned no readable GPU usage on the analysis host |
| gpu_compute_activity | — | UNKNOWN | N/A | nvidia-smi is unavailable or returned no readable GPU usage on the analysis host |
| throughput | — | UNKNOWN | N/A | no throughput_measurements in inspector.yaml |
| runtime_compatibility | — | UNKNOWN | N/A | no exact ultralytics or torch version declared in a lockfile, pinned requirements, or project virtualenv |

## Evaluations

Evaluation records not read: no evaluations.json in the project. Needs: an evaluations.json in the project root with evaluation records (see references/configuration.md and the examples folder)

## Training Progress

`box_map50_95` · `runs/n200_o0_s0/results.csv`

```text
first epoch 36.7% → best 45.9% (epoch 2 of 3, +9.2pp) → last 45.8% (epoch 3, −0.1pp from best)
0% ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓███░░░░░░░░░░░░░░░░░░░░░░ 100%
```

▓ value after the first logged epoch (epoch 1) · █ gain from further training · convergence: UNKNOWN

## Saturation Bar

Saturation bar not drawn: incomparable_runs: the runs were evaluated with different evaluator versions. Needs: a scaling_runs.yaml listing training runs at 4 or more distinct data scales (one more for holdout validation); three or more repeats per scale with a different seed or data subset (recommended; D* needs at least two); for every run: its results.csv and args.yaml, the validation split hash recorded right after training, and the exact evaluator version

## Environment Best

Environment best not evaluated: no deployment section in evaluations.json. Needs: a deployment section in evaluations.json naming the device, the accuracy metric, the constraints, and the setups to compare (see references/configuration.md); for each setup: an evaluation record with its accuracy, and evaluation records measured on the deployment device with conditions.device set to that device

## Data Profile

Source: `scaling/data_200_0.yaml`
Validation split hash: `sha256:5c44097c6e2969307a9bb627698f797d0a6d51eec43427068806880aec1f6a3c`
Validation label files with unnamed classes (unnamed_classes): `none`

| Split | Images | Labels | Empty | Malformed |
|---|---|---|---|---|
| train | 200 | 0 | 0 | 0 |
| val | 1 | 0 | 0 | 0 |

Instances per class: obj: 0

## Training

Convergence: UNKNOWN (only 3 epochs logged; 11 required)

## Data Saturation

D*: UNKNOWN (incomparable_runs: the runs were evaluated with different evaluator versions). Input: 5 runs at 5 data scales.

## Observations

### [INFO] multiple_runs
- Observed: 5 training runs were found; the most recently modified one was analyzed: runs/n200_o0_s0/results.csv.
- Possible causes: several experiments in the project; file modification times can change when the project is copied
- Verify by: confirm the analyzed run is the one you meant; to analyze another without moving or deleting files, set run in inspector.yaml or pass --run

### [INFO] missing_labels
- Observed: 201 image(s) have no label file.
- Possible causes: intentional background images; annotations missing for these images
- Verify by: confirm that unlabeled images are intended as background

### [WARNING] empty_class
- Observed: 1 class(es) have no instances: obj.
- Possible causes: unused classes in data.yaml; annotations missing for these classes
- Verify by: remove unused classes or collect examples for them

## Not Computed

- `training_convergence`: only 3 epochs logged; 11 required. Needs: results.csv with at least max(min_epochs, window + 1) epochs of the primary metric
- `data_sufficiency`: incomparable_runs: the runs were evaluated with different evaluator versions. Needs: scaling_runs.yaml listing training runs at min_sizes (default 4) or more data scales, trained under identical conditions and evaluated on one fixed evaluation split; for D*: at least 2 runs (seeds) at the largest data scale and at a scale at most half of it
- `gpu_memory_used`: nvidia-smi is unavailable or returned no readable GPU usage on the analysis host. Needs: an NVIDIA GPU on the analysis host with nvidia-smi available
- `gpu_compute_activity`: nvidia-smi is unavailable or returned no readable GPU usage on the analysis host. Needs: an NVIDIA GPU on the analysis host with nvidia-smi available
- `throughput`: no throughput_measurements in inspector.yaml. Needs: throughput_measurements in inspector.yaml (and throughput_baselines for a comparison)
- `runtime_compatibility`: no exact ultralytics or torch version declared in a lockfile, pinned requirements, or project virtualenv. Needs: exact ultralytics or torch versions in uv.lock, poetry.lock, Pipfile.lock, or pinned requirements

## Notes

- utilization.gpu is the fraction of the sampling period during which one or more GPU kernels were executing. It does not represent efficiency relative to peak compute.
- High memory utilization does not by itself indicate good performance.
- Gaps are reported in percentage points (accuracy) or fps (throughput) and only when evaluation conditions match. They are never expressed as a ratio of the baseline.
