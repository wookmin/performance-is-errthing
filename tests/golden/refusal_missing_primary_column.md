# performance-is-errthing <tool-version> report

Primary metric: `box_map50_95`; secondary: `box_map50`.

Framework: Ultralytics YOLO (`runs/detect/train/results.csv`, the most recently modified run file). Its results_hash is `sha256:ffd6e23e6d59415eadcc0d99a5889e6308deb4d302e329957bc66f7bc226b6f8`. The project now names `ultralytics 8.3.40`: record it only right after its training.

## System Profile

| Role | Source | Details |
|---|---|---|
| analysis_host | DETECTED | Ubuntu 24.04; AMD Ryzen 7 7700X; no NVIDIA GPU detected; 62.5 GiB RAM |
| training_device | DECLARED | cuda:0 |
| deployment_device | UNKNOWN | not specified in inspector.yaml |

## Metrics

| Metric | Value | Status | Comparability | Source |
|---|---|---|---|---|
| box_map50_95 | — | UNKNOWN | N/A | primary metric column 'metrics/mAP50-95(B)' is missing or empty in results.csv |
| box_map50 | — | UNKNOWN | N/A | primary metric column 'metrics/mAP50-95(B)' is missing or empty in results.csv |
| training_convergence | — | UNKNOWN | N/A | primary metric column 'metrics/mAP50-95(B)' is missing or incomplete |
| data_sufficiency | — | UNKNOWN | N/A | no scaling_runs.yaml with runs at several data scales |
| gpu_memory_used | — | UNKNOWN | N/A | nvidia-smi is unavailable or returned no readable GPU usage on the analysis host |
| gpu_compute_activity | — | UNKNOWN | N/A | nvidia-smi is unavailable or returned no readable GPU usage on the analysis host |
| throughput | — | UNKNOWN | N/A | no throughput_measurements in inspector.yaml |
| runtime_compatibility | ultralytics_supported_range: SUPPORTED, torch_meets_ultralytics_minimum: SUPPORTED, operators: UNVERIFIED | MEASURED | N/A | uv.lock |

## Evaluations

Evaluation records not read: no evaluations.json in the project. Needs: an evaluations.json in the project root with evaluation records (see references/configuration.md and the examples folder)

## Training Progress

Training bar not drawn: primary metric column 'metrics/mAP50-95(B)' is missing or empty in results.csv. Needs: an Ultralytics results.csv for the analyzed run with the primary metric column filled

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

Convergence: UNKNOWN (primary metric column 'metrics/mAP50-95(B)' is missing or incomplete)

## Observations

### [INFO] empty_labels
- Observed: 1 label file(s) are empty.
- Possible causes: intentional background images; annotations missing for these images
- Verify by: confirm that empty label files are intended as background

## Not Computed

- `box_map50_95`: primary metric column 'metrics/mAP50-95(B)' is missing or empty in results.csv. Needs: results.csv from an Ultralytics detection training run containing this metric
- `box_map50`: primary metric column 'metrics/mAP50-95(B)' is missing or empty in results.csv. Needs: results.csv from an Ultralytics detection training run containing this metric
- `training_convergence`: primary metric column 'metrics/mAP50-95(B)' is missing or incomplete. Needs: results.csv with at least max(min_epochs, window + 1) epochs of the primary metric
- `data_sufficiency`: no scaling_runs.yaml with runs at several data scales. Needs: scaling_runs.yaml listing training runs at min_sizes (default 4) or more data scales, trained under identical conditions and evaluated on one fixed evaluation split; for D*: at least 2 runs (seeds) at the largest data scale and at a scale at most half of it
- `gpu_memory_used`: nvidia-smi is unavailable or returned no readable GPU usage on the analysis host. Needs: an NVIDIA GPU on the analysis host with nvidia-smi available
- `gpu_compute_activity`: nvidia-smi is unavailable or returned no readable GPU usage on the analysis host. Needs: an NVIDIA GPU on the analysis host with nvidia-smi available
- `throughput`: no throughput_measurements in inspector.yaml. Needs: throughput_measurements in inspector.yaml (and throughput_baselines for a comparison)

## Notes

- utilization.gpu is the fraction of the sampling period during which one or more GPU kernels were executing. It does not represent efficiency relative to peak compute.
- High memory utilization does not by itself indicate good performance.
- Gaps are reported in percentage points (accuracy) or fps (throughput) and only when evaluation conditions match. They are never expressed as a ratio of the baseline.
