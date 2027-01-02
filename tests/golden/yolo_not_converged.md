# performance-is-errthing <tool-version> report

Primary metric: `box_map50_95`; secondary: `box_map50`.

Framework: Ultralytics YOLO (`runs/detect/train/results.csv`, the most recently modified run file). Its results_hash is `sha256:61e9e4c88511c281cecc4229485a25cc042963081ba0cce6fcdcfb2cfb319e8a`. The project now names `ultralytics 8.3.40`: record it only right after its training.

## System Profile

| Role | Source | Details |
|---|---|---|
| analysis_host | DETECTED | Ubuntu 24.04; AMD Ryzen 7 7700X; no NVIDIA GPU detected; 62.5 GiB RAM |
| training_device | DECLARED | cuda:0 |
| deployment_device | UNKNOWN | not specified in inspector.yaml |

## Metrics

| Metric | Value | Status | Comparability | Source |
|---|---|---|---|---|
| box_map50_95 | 78.0% | MEASURED | N/A | runs/detect/train/results.csv |
| box_map50 | 91.0% | MEASURED | N/A | runs/detect/train/results.csv |
| training_convergence | NOT_MET | MEASURED | N/A | runs/detect/train/results.csv |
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
first epoch 20.0% → best 78.0% (epoch 30 of 30, +58.0pp)
0% ▓▓▓▓▓▓▓▓███████████████████████░░░░░░░░░ 100%
```

▓ value after the first logged epoch (epoch 1) · █ gain from further training · convergence: NOT_MET
- The best epoch is the last logged epoch; this alone does not say that more epochs would help.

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

Convergence: **NOT_MET** — over the last 10 epochs: improvement on previous best 20.0pp, rise within window 10.0pp (threshold 0.2pp for both), slope +2.00pp/epoch.

## Observations

### [WARNING] not_converged
- Observed: box_map50_95 improved on its previous best by 20.0pp and rose by 10.0pp within the last 10 epochs (threshold 0.2pp).
- Possible causes: accuracy often rises as a schedule ends, whatever its length, possibly because the learning rate falls and Ultralytics stops mosaic augmentation (close_mosaic); training stopped before the metric plateaued (too few epochs or early stopping)
- Verify by: NOT_MET does not say that more epochs help: train the same setup with a longer schedule and compare the best values

### [INFO] empty_labels
- Observed: 1 label file(s) are empty.
- Possible causes: intentional background images; annotations missing for these images
- Verify by: confirm that empty label files are intended as background

## Not Computed

- `data_sufficiency`: no scaling_runs.yaml with runs at several data scales. Needs: scaling_runs.yaml listing training runs at min_sizes (default 4) or more data scales, trained under identical conditions and evaluated on one fixed evaluation split; for D*: at least 2 runs (seeds) at the largest data scale and at a scale at most half of it
- `gpu_memory_used`: nvidia-smi is unavailable or returned no readable GPU usage on the analysis host. Needs: an NVIDIA GPU on the analysis host with nvidia-smi available
- `gpu_compute_activity`: nvidia-smi is unavailable or returned no readable GPU usage on the analysis host. Needs: an NVIDIA GPU on the analysis host with nvidia-smi available
- `throughput`: no throughput_measurements in inspector.yaml. Needs: throughput_measurements in inspector.yaml (and throughput_baselines for a comparison)

## Notes

- utilization.gpu is the fraction of the sampling period during which one or more GPU kernels were executing. It does not represent efficiency relative to peak compute.
- High memory utilization does not by itself indicate good performance.
- Gaps are reported in percentage points (accuracy) or fps (throughput) and only when evaluation conditions match. They are never expressed as a ratio of the baseline.
