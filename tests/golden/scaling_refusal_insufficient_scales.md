# performance-is-errthing <tool-version> report

Primary metric: `box_map50_95`; secondary: `box_map50`.

Framework: Ultralytics YOLO (`runs/n120_o0_s0/results.csv`, the longest log among the runs that no name shows to be older, since the file times do not tell which is the newest). Its results_hash is `sha256:047ea40dd4171a2dfff39f35c3e7cae1c7fac4a0032b09ea536adf747452a8a0`.

## System Profile

| Role | Source | Details |
|---|---|---|
| analysis_host | DETECTED | Ubuntu 24.04; AMD Ryzen 7 7700X; no NVIDIA GPU detected; 62.5 GiB RAM |
| training_device | DECLARED | mps |
| deployment_device | UNKNOWN | not specified in inspector.yaml |

## Metrics

| Metric | Value | Status | Comparability | Source |
|---|---|---|---|---|
| box_map50_95 | 41.7% | MEASURED | N/A | runs/n120_o0_s0/results.csv |
| box_map50 | 61.7% | MEASURED | N/A | runs/n120_o0_s0/results.csv |
| training_convergence | — | UNKNOWN | N/A | only 3 epochs logged; 11 required |
| data_sufficiency | — | UNKNOWN | N/A | insufficient_scales: 3 distinct data scales, at least 4 required |
| gpu_memory_used | — | UNKNOWN | N/A | nvidia-smi is unavailable or returned no readable GPU usage on the analysis host |
| gpu_compute_activity | — | UNKNOWN | N/A | nvidia-smi is unavailable or returned no readable GPU usage on the analysis host |
| throughput | — | UNKNOWN | N/A | no throughput_measurements in inspector.yaml |
| runtime_compatibility | — | UNKNOWN | N/A | no exact ultralytics or torch version declared in a lockfile, pinned requirements, or project virtualenv |

## Evaluations

Evaluation records not read: no evaluations.json in the project. Needs: an evaluations.json in the project root with evaluation records (see references/configuration.md and the examples folder)

## Training Progress

`box_map50_95` · `runs/n120_o0_s0/results.csv`

```text
first epoch 33.4% → best 41.7% (epoch 2 of 3, +8.3pp) → last 41.6% (epoch 3, −0.1pp from best)
0% ▓▓▓▓▓▓▓▓▓▓▓▓▓████░░░░░░░░░░░░░░░░░░░░░░░ 100%
```

▓ value after the first logged epoch (epoch 1) · █ gain from further training · convergence: UNKNOWN

## Saturation Bar

Saturation bar not drawn: insufficient_scales: 3 distinct data scales, at least 4 required. Needs: a scaling_runs.yaml listing training runs at 4 or more distinct data scales (one more for holdout validation); three or more repeats per scale with a different seed or data subset (recommended; D* needs at least two); for every run: its results.csv and args.yaml, the validation split hash recorded right after training, and the exact evaluator version

## Environment Best

Environment best not evaluated: no deployment section in evaluations.json. Needs: a deployment section in evaluations.json naming the device, the accuracy metric, the constraints, and the setups to compare (see references/configuration.md); for each setup: an evaluation record with its accuracy, and evaluation records measured on the deployment device with conditions.device set to that device

## Data Profile

Source: `scaling/data_120_0.yaml`
Validation split hash: `sha256:5c44097c6e2969307a9bb627698f797d0a6d51eec43427068806880aec1f6a3c`
Validation label files with unnamed classes (unnamed_classes): `none`

| Split | Images | Labels | Empty | Malformed |
|---|---|---|---|---|
| train | 120 | 0 | 0 | 0 |
| val | 1 | 0 | 0 | 0 |

Instances per class: obj: 0

## Training

Convergence: UNKNOWN (only 3 epochs logged; 11 required)

## Data Saturation

D*: UNKNOWN (insufficient_scales: 3 distinct data scales, at least 4 required). Input: 3 runs at 3 data scales.

## Observations

### [WARNING] newest_run_unknown
- Observed: 3 training runs were found, and the file times do not tell which of these 3 was trained last: runs/n120_o0_s0/results.csv, runs/n40_o0_s0/results.csv, runs/n80_o0_s0/results.csv. Analyzed: runs/n120_o0_s0/results.csv.
- Possible causes: the project was cloned, copied or unpacked, which gives every file a new time; runs that ended at the same time
- Verify by: before using these values, name the run you mean with --run or run in inspector.yaml

### [INFO] missing_labels
- Observed: 121 image(s) have no label file.
- Possible causes: intentional background images; annotations missing for these images
- Verify by: confirm that unlabeled images are intended as background

### [WARNING] empty_class
- Observed: 1 class(es) have no instances: obj.
- Possible causes: unused classes in data.yaml; annotations missing for these classes
- Verify by: remove unused classes or collect examples for them

## Not Computed

- `training_convergence`: only 3 epochs logged; 11 required. Needs: results.csv with at least max(min_epochs, window + 1) epochs of the primary metric
- `data_sufficiency`: insufficient_scales: 3 distinct data scales, at least 4 required. Needs: scaling_runs.yaml listing training runs at min_sizes (default 4) or more data scales, trained under identical conditions and evaluated on one fixed evaluation split; for D*: at least 2 runs (seeds) at the largest data scale and at a scale at most half of it
- `gpu_memory_used`: nvidia-smi is unavailable or returned no readable GPU usage on the analysis host. Needs: an NVIDIA GPU on the analysis host with nvidia-smi available
- `gpu_compute_activity`: nvidia-smi is unavailable or returned no readable GPU usage on the analysis host. Needs: an NVIDIA GPU on the analysis host with nvidia-smi available
- `throughput`: no throughput_measurements in inspector.yaml. Needs: throughput_measurements in inspector.yaml (and throughput_baselines for a comparison)
- `runtime_compatibility`: no exact ultralytics or torch version declared in a lockfile, pinned requirements, or project virtualenv. Needs: exact ultralytics or torch versions in uv.lock, poetry.lock, Pipfile.lock, or pinned requirements

## Notes

- utilization.gpu is the fraction of the sampling period during which one or more GPU kernels were executing. It does not represent efficiency relative to peak compute.
- High memory utilization does not by itself indicate good performance.
- Gaps are reported in percentage points (accuracy) or fps (throughput) and only when evaluation conditions match. They are never expressed as a ratio of the baseline.
