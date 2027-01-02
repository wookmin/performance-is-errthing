# performance-is-errthing <tool-version> report

Primary metric: `box_map50_95`; secondary: `box_map50`.

Framework: Ultralytics YOLO (`runs/detect/train/results.csv`, the most recently modified run file). Its results_hash is `sha256:903074f1930cc1fe6900f09c506cc6a487ad7c89e78551cc17fb8050df9c122c`. The project now names `ultralytics 8.3.40`: record it only right after its training.

## System Profile

| Role | Source | Details |
|---|---|---|
| analysis_host | DETECTED | Ubuntu 24.04; AMD Ryzen 7 7700X; no NVIDIA GPU detected; 62.5 GiB RAM |
| training_device | DECLARED | cuda:0 |
| deployment_device | UNKNOWN | not specified in inspector.yaml |

## Metrics

| Metric | Value | Status | Comparability | Source |
|---|---|---|---|---|
| box_map50_95 | 82.0% | MEASURED | NOT_COMPARABLE | runs/detect/train/results.csv |
| box_map50 | 95.0% | MEASURED | N/A | runs/detect/train/results.csv |
| training_convergence | MET | MEASURED | N/A | runs/detect/train/results.csv |
| data_sufficiency | — | UNKNOWN | N/A | no scaling_runs.yaml with runs at several data scales |
| gpu_memory_used | — | UNKNOWN | N/A | nvidia-smi is unavailable or returned no readable GPU usage on the analysis host |
| gpu_compute_activity | — | UNKNOWN | N/A | nvidia-smi is unavailable or returned no readable GPU usage on the analysis host |
| throughput | — | UNKNOWN | N/A | no throughput_measurements in inspector.yaml |
| runtime_compatibility | ultralytics_supported_range: SUPPORTED, torch_meets_ultralytics_minimum: SUPPORTED, operators: UNVERIFIED | MEASURED | N/A | uv.lock |

## Evaluations

Evaluation records not read: no evaluations.json in the project. Needs: an evaluations.json in the project root with evaluation records (see references/configuration.md and the examples folder)

## Training Progress

`box_map50_95` · `runs/detect/train/results.csv`

```text
first epoch 30.0% → best 82.0% (epoch 14 of 30, +52.0pp)
0% ▓▓▓▓▓▓▓▓▓▓▓▓█████████████████████░░░░░░░ 100%
```

▓ value after the first logged epoch (epoch 1) · █ gain from further training · convergence: MET

## Saturation Bar

Saturation bar not drawn: no scaling_runs.yaml with runs at several data scales. Needs: a scaling_runs.yaml listing training runs at 4 or more distinct data scales (one more for holdout validation); three or more repeats per scale with a different seed or data subset (recommended; D* needs at least two); for every run: its results.csv and args.yaml, the validation split hash recorded right after training, and the exact evaluator version

## Environment Best

Environment best not evaluated: no deployment section in evaluations.json. Needs: a deployment section in evaluations.json naming the device, the accuracy metric, the constraints, and the setups to compare (see references/configuration.md); for each setup: an evaluation record with its accuracy, and evaluation records measured on the deployment device with conditions.device set to that device

## Data Profile

Source: `data.yaml`
Validation split hash: `sha256:5199fad4d21e0f9cf897b7369a47dbc546766fca48763e7ac4cf2b2034652d68`
Validation label files with unnamed classes (unnamed_classes): `none`

| Split | Images | Labels | Empty | Malformed |
|---|---|---|---|---|
| train | 4 | 4 | 1 | 0 |
| val | 2 | 2 | 0 | 0 |

Instances per class: person: 4, cup: 2

## Training

Convergence: **MET** — over the last 10 epochs: improvement on previous best 0.0pp, rise within window 0.0pp (threshold 0.2pp for both), slope +0.00pp/epoch.

## Observations

### [INFO] empty_labels
- Observed: 1 label file(s) are empty.
- Possible causes: intentional background images; annotations missing for these images
- Verify by: confirm that empty label files are intended as background

### [INFO] baseline_not_comparable_box_map50_95
- Observed: The box_map50_95 baseline was not compared: imgsz differs (640 vs 320); the evaluator version of the run is not recorded, and the one that the project's files name now may be a later one (record it under training_runs in inspector.yaml); the evaluation split used by the training run is not recorded; the current dataset files may differ from those at training time (record it under training_runs in inspector.yaml); the baseline has no evaluation split hash.
- Possible causes: the evaluator of the run was not recorded right after its training; the baseline was measured under different or unverified conditions
- Verify by: record the version that the run was trained with as evaluator beside its split_hash under training_runs; if it is not known, train again and record the new run; measure the baseline with the same evaluator version, evaluation split, and conditions

## Not Computed

- `data_sufficiency`: no scaling_runs.yaml with runs at several data scales. Needs: scaling_runs.yaml listing training runs at min_sizes (default 4) or more data scales, trained under identical conditions and evaluated on one fixed evaluation split; for D*: at least 2 runs (seeds) at the largest data scale and at a scale at most half of it
- `gpu_memory_used`: nvidia-smi is unavailable or returned no readable GPU usage on the analysis host. Needs: an NVIDIA GPU on the analysis host with nvidia-smi available
- `gpu_compute_activity`: nvidia-smi is unavailable or returned no readable GPU usage on the analysis host. Needs: an NVIDIA GPU on the analysis host with nvidia-smi available
- `throughput`: no throughput_measurements in inspector.yaml. Needs: throughput_measurements in inspector.yaml (and throughput_baselines for a comparison)

## Notes

- utilization.gpu is the fraction of the sampling period during which one or more GPU kernels were executing. It does not represent efficiency relative to peak compute.
- High memory utilization does not by itself indicate good performance.
- Gaps are reported in percentage points (accuracy) or fps (throughput) and only when evaluation conditions match. They are never expressed as a ratio of the baseline.
