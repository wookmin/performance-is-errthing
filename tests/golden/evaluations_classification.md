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

### `flowers-resnet50-test` · classification · resnet50-flowers · test split

Evaluator: torchmetrics 1.4.2 · Source: `outputs/eval_summary.json` · Evidence: per_class

| Metric | Value | Status | Level | Baseline | Comparability |
|---|---|---|---|---|---|
| top1_accuracy | current 91.3%, baseline 89.7%, gap +1.6pp (improved) | MEASURED | compare | resnet50-flowers-v2 | SAME_CONDITIONS |
| top1_accuracy | 91.3% | MEASURED | compare | published-resnet50 | NOT_COMPARABLE |
| macro_f1 | 88.4% | MEASURED | diagnose | — | N/A |

- `top1_accuracy` vs `published-resnet50`: evaluator package differs (torchmetrics vs timm); split_hash is unknown for one side
- `top1_accuracy` next level needs: the inputs a diagnostic rule needs (see diagnostics in evaluations.json and its results)

Diagnostics:
- `metric_relation` · `macro_f1` · observed: top1_accuracy 91.3% and macro_f1 88.4% in flowers-resnet50-test: top-1 − macro-F1 = 2.9pp (relation_gap 2.0pp)
  - Evidence: per-class F1 from the per-class list averages to 88.4% (recorded macro_f1 88.4%); support-weighted F1 is 94.0%. Lowest F1: moon orchid 78.6% (40 samples), bird of paradise 86.0% (60 samples), rose 94.0% (900 samples)
  - Possible cause: classes with low F1 have few samples: macro-F1 counts every class equally while top-1 counts every sample; weighted by class size, F1 is 94.0% instead of 88.4%

## Training Progress

Training bar not drawn: no results.csv from a training run found in the project. Needs: an Ultralytics results.csv for the analyzed run with the primary metric column filled

## Saturation Bar

Saturation bar not drawn: no scaling_runs.yaml with runs at several data scales. Needs: a scaling_runs.yaml listing training runs at 4 or more distinct data scales (one more for holdout validation); three or more repeats per scale with a different seed or data subset (recommended; D* needs at least two); for every run: its results.csv and args.yaml, the validation split hash recorded right after training, and the exact evaluator version

## Environment Best

Environment best not evaluated: no deployment section in evaluations.json. Needs: a deployment section in evaluations.json naming the device, the accuracy metric, the constraints, and the setups to compare (see references/configuration.md); for each setup: an evaluation record with its accuracy, and evaluation records measured on the deployment device with conditions.device set to that device

## Data Profile

Dataset could not be profiled: no dataset YAML with train, val and names (or nc) keys found. Needs: a dataset YAML with train, val and names (or nc) inside the project directory, referenced by the run's args.yaml data path or the only such YAML in the project

## Training

Convergence: UNKNOWN (no results.csv from a training run found in the project)

## Observations

### [INFO] metric_relation
- Observed: top1_accuracy 91.3% and macro_f1 88.4% in flowers-resnet50-test: top-1 − macro-F1 = 2.9pp (relation_gap 2.0pp). Evidence: per-class F1 from the per-class list averages to 88.4% (recorded macro_f1 88.4%); support-weighted F1 is 94.0%. Lowest F1: moon orchid 78.6% (40 samples), bird of paradise 86.0% (60 samples), rose 94.0% (900 samples)
- Possible causes: classes with low F1 have few samples: macro-F1 counts every class equally while top-1 counts every sample; weighted by class size, F1 is 94.0% instead of 88.4%
- Verify by: check per-class F1 and per-class sample counts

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
