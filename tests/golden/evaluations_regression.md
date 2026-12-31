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

### `housing-gbm-val` · regression · housing-gbm · val split · iteration 1200

Evaluator: scikit-learn 1.5.2 · Source: declared in evaluations.json · Evidence: abs_error

| Metric | Value | Status | Level | Baseline | Comparability |
|---|---|---|---|---|---|
| rmse | current 31.8, baseline 35.2, gap −3.4 (improved) | MEASURED | compare | linear-baseline | SAME_CONDITIONS |
| mae | 21.4 | MEASURED | diagnose | — | N/A |

- `rmse` next level needs: the inputs a diagnostic rule needs (see diagnostics in evaluations.json and its results); degradation_tolerance for rmse under diagnostics in evaluations.json; convergence for rmse under diagnostics in evaluations.json

Diagnostics:
- `performance_degradation` · `mae` · not_applied: no degradation_tolerance is declared; needs degradation_tolerance for mae under diagnostics in evaluations.json
- `still_improving` · `mae` · not_applied: no convergence is declared; needs convergence for mae under diagnostics in evaluations.json
- `performance_degradation` · `rmse` · not_applied: no degradation_tolerance is declared; needs degradation_tolerance for rmse under diagnostics in evaluations.json
- `still_improving` · `rmse` · not_applied: no convergence is declared; needs convergence for rmse under diagnostics in evaluations.json
- `metric_relation` · `mae` · observed: rmse 31.8 unitless and mae 21.4 unitless in housing-gbm-val: RMSE − MAE = 10.4 unitless (relation_gap 5 unitless)
  - Evidence: absolute errors over 2000 samples: p50 15.2, p90 44, p99 120.5, max 320; RMSE² − MAE² = 548–559 is their variance; largest: listing-4471 320, listing-0932 315, listing-1785 310, listing-3310 305, listing-0057 300; RMSE − MAE 10.3–10.5, without the k largest: 1: 9.64–9.84, 2: 8.98–9.19, 3: 8.33–8.53, 4: 7.67–7.88, 5: 7.02–7.23, 6: 6.34–6.56, 7: 5.66–5.88, 8: 4.98–5.2, 9: 4.3–4.53, 10: 3.62–3.85; removing the 8 largest first halves the gap; samples of 2000 independent zero-mean normal errors with equal variance (drawn at 500 and compared as a share of the sample) needed 8 or fewer in 0 of 1,000 draws (p = 0.001, ties included)
  - Possible cause: the error is concentrated in a few samples: the 8 largest errors (0.4% of samples) make up 36.6%–36.8% of the squared error, and without them RMSE − MAE is 4.98–5.2 instead of 10.3–10.5; check those samples' inputs and labels (this shows concentration, not what causes it)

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
- Observed: rmse 31.8 unitless and mae 21.4 unitless in housing-gbm-val: RMSE − MAE = 10.4 unitless (relation_gap 5 unitless). Evidence: absolute errors over 2000 samples: p50 15.2, p90 44, p99 120.5, max 320; RMSE² − MAE² = 548–559 is their variance; largest: listing-4471 320, listing-0932 315, listing-1785 310, listing-3310 305, listing-0057 300; RMSE − MAE 10.3–10.5, without the k largest: 1: 9.64–9.84, 2: 8.98–9.19, 3: 8.33–8.53, 4: 7.67–7.88, 5: 7.02–7.23, 6: 6.34–6.56, 7: 5.66–5.88, 8: 4.98–5.2, 9: 4.3–4.53, 10: 3.62–3.85; removing the 8 largest first halves the gap; samples of 2000 independent zero-mean normal errors with equal variance (drawn at 500 and compared as a share of the sample) needed 8 or fewer in 0 of 1,000 draws (p = 0.001, ties included)
- Possible causes: the error is concentrated in a few samples: the 8 largest errors (0.4% of samples) make up 36.6%–36.8% of the squared error, and without them RMSE − MAE is 4.98–5.2 instead of 10.3–10.5; check those samples' inputs and labels (this shows concentration, not what causes it)
- Verify by: check the error distribution and the samples with the largest errors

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
