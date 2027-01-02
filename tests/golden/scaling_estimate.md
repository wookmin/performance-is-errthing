# performance-is-errthing <tool-version> report

Primary metric: `box_map50_95`; secondary: `box_map50`.

Framework: Ultralytics YOLO (`runs/n200_o0_s1/results.csv`, the longest log among the runs that no name shows to be older, since the file times do not tell which is the newest). Its results_hash is `sha256:6716cb79d7687eac75d61ec08879eb12b03d5268dc3a21373009489f983a7cbb`.

## System Profile

| Role | Source | Details |
|---|---|---|
| analysis_host | DETECTED | Ubuntu 24.04; AMD Ryzen 7 7700X; no NVIDIA GPU detected; 62.5 GiB RAM |
| training_device | DECLARED | mps |
| deployment_device | UNKNOWN | not specified in inspector.yaml |

## Metrics

| Metric | Value | Status | Comparability | Source |
|---|---|---|---|---|
| box_map50_95 | 46.0% | MEASURED | N/A | runs/n200_o0_s1/results.csv |
| box_map50 | 66.0% | MEASURED | N/A | runs/n200_o0_s1/results.csv |
| training_convergence | — | UNKNOWN | N/A | only 3 epochs logged; 11 required |
| data_sufficiency | > 80 images | ESTIMATED | N/A | scaling_runs.yaml |
| gpu_memory_used | — | UNKNOWN | N/A | nvidia-smi is unavailable or returned no readable GPU usage on the analysis host |
| gpu_compute_activity | — | UNKNOWN | N/A | nvidia-smi is unavailable or returned no readable GPU usage on the analysis host |
| throughput | — | UNKNOWN | N/A | no throughput_measurements in inspector.yaml |
| runtime_compatibility | — | UNKNOWN | N/A | no exact ultralytics or torch version declared in a lockfile, pinned requirements, or project virtualenv |

## Evaluations

Evaluation records not read: no evaluations.json in the project. Needs: an evaluations.json in the project root with evaluation records (see references/configuration.md and the examples folder)

## Training Progress

`box_map50_95` · `runs/n200_o0_s1/results.csv`

```text
first epoch 36.8% → best 46.0% (epoch 2 of 3, +9.2pp) → last 45.9% (epoch 3, −0.1pp from best)
0% ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓███░░░░░░░░░░░░░░░░░░░░░░ 100%
```

▓ value after the first logged epoch (epoch 1) · █ gain from further training · convergence: UNKNOWN

## Saturation Bar

`box_map50_95` · yolo11n.pt · imgsz 320 · saturation point: where doubling the data gains less than +5.0pp

```text
0% ░░░░░░░░░░░░░░░░░│░░░░░░┊░░░░░░░░░░░░░░░ 100%
```

█ current measurement · │ saturation point · ┊ A∞ (reference)
- current measurement not shown: the evaluator version of the run is not recorded, and the one that the project's files name now may be a later one (record it under training_runs in inspector.yaml); no split hash is recorded for the analyzed run under training_runs in inspector.yaml
- Accuracy: saturation point 42.9% (42.3–43.8%)
- Data: D* > 80 images
- A∞ 60.0% (58.3–62.3%) is approached only with unlimited data; the saturation point lies below it and is not a maximum.
- Target 55.0%: below the A∞ interval (58.3–62.3%); the curve predicts reaching it by adding data. How many images that takes is not known.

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

D* (`box_map50_95`, epsilon 5.0pp per doubling): **> 80 images** — doubling from 80 to 200 images gained 6.22pp per doubling (90% interval 5.90–6.53pp), more than epsilon 5.00pp: D* is above 80 images; the runs do not say how far

| Images | Runs | `box_map50_95`, mean of each run's best | Lowest–highest run |
|---|---|---|---|
| 40 | 2 | 28.38% | 28.28–28.48% |
| 80 | 2 | 37.64% | 37.54–37.74% |
| 120 | 2 | 41.74% | 41.64–41.84% |
| 160 | 2 | 44.19% | 44.09–44.29% |
| 200 | 2 | 45.86% | 45.76–45.96% |

- Fit: A(D) = 0.6000 − 2·D^−0.500, residual RMSE 0.1pp, 10 runs at 5 data scales, largest 200 images
- Asymptote A∞ 60.0% (58.3–62.3%). D* is where doubling the data stops paying off, not where a target accuracy is reached; it is read from the runs, not from this curve.
- target 55.0%: the best scaling run is below it; the Saturation Bar section shows how it relates to the A∞ interval
- Holdout: fitted without 200 images, predicted 45.86% vs actual 45.86% (+0.00pp); coverage of the 90% prediction interval 100%

## Observations

### [WARNING] newest_run_unknown
- Observed: 10 training runs were found, and the file times do not tell which of these 10 was trained last: runs/n120_o0_s0/results.csv, runs/n120_o0_s1/results.csv, runs/n160_o0_s0/results.csv and 7 more. Analyzed: runs/n200_o0_s1/results.csv.
- Possible causes: the project was cloned, copied or unpacked, which gives every file a new time; runs that ended at the same time
- Verify by: before using these values, name the run you mean with --run or run in inspector.yaml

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
- `gpu_memory_used`: nvidia-smi is unavailable or returned no readable GPU usage on the analysis host. Needs: an NVIDIA GPU on the analysis host with nvidia-smi available
- `gpu_compute_activity`: nvidia-smi is unavailable or returned no readable GPU usage on the analysis host. Needs: an NVIDIA GPU on the analysis host with nvidia-smi available
- `throughput`: no throughput_measurements in inspector.yaml. Needs: throughput_measurements in inspector.yaml (and throughput_baselines for a comparison)
- `runtime_compatibility`: no exact ultralytics or torch version declared in a lockfile, pinned requirements, or project virtualenv. Needs: exact ultralytics or torch versions in uv.lock, poetry.lock, Pipfile.lock, or pinned requirements

## Notes

- utilization.gpu is the fraction of the sampling period during which one or more GPU kernels were executing. It does not represent efficiency relative to peak compute.
- High memory utilization does not by itself indicate good performance.
- Gaps are reported in percentage points (accuracy) or fps (throughput) and only when evaluation conditions match. They are never expressed as a ratio of the baseline.
