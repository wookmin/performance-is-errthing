# Interpreting results

## Statuses

| Status | Meaning | How to say it |
|---|---|---|
| `MEASURED` | Read or measured directly from this project | "Your training log shows…" |
| `BENCHMARK` | A public measurement under matching conditions | "A published benchmark under the same conditions reports…" |
| `ESTIMATED` | A statistical estimate (not produced in v0.1) | "Estimated, with the stated interval…" |
| `UNKNOWN` | Not enough evidence to compute | "This could not be computed because… It needs…" |

## Comparability

| Value | Meaning |
|---|---|
| `SAME_CONDITIONS` | Same metric, evaluator version, evaluation split, and conditions. A gap is shown. |
| `PARTIAL` | Something could not be verified (e.g. different evaluator version, no split hash recorded for the training run under `training_runs`). No gap. |
| `NOT_COMPARABLE` | A known condition differs (e.g. imgsz, evaluation split, precision). No gap. |
| `N/A` | No baseline, or the metric is not comparable by nature. |

When comparability is `PARTIAL` or `NOT_COMPARABLE`, the metric's `reason` field lists what differed. Relay it; do not estimate what the gap "would be".

## Metrics

| `metric_id` | What it is | Caution |
|---|---|---|
| `box_map50_95` | Primary accuracy: mAP averaged over IoU 0.50–0.95, at the epoch where it peaked | Reflects both detection and box placement |
| `box_map50` | Secondary accuracy: mAP at IoU 0.50, at the same epoch | Still requires the right class and IoU ≥ 0.50; it is not a "was it detected" metric |
| `training_convergence` | `MET` if, over the last `window` epochs, the primary metric neither beat its earlier best nor rose within the window (later-half mean minus earlier-half mean) by more than `delta` | `NOT_MET` means it was still improving, not that the model is bad |
| `data_sufficiency` | Data saturation estimate | Always `UNKNOWN` in v0.1 |
| `gpu_memory_used` | GPU memory in use on the analysis host now | The analysis host may not be the training or deployment device |
| `gpu_compute_activity` | Mean `utilization.gpu` over the samples | Time with a kernel running, **not** efficiency vs peak compute |
| `throughput` | User-reported fps from `inspector.yaml` | Compared only when device, imgsz, precision, batch, and pre/post-processing all match |
| `runtime_compatibility` | Checks on declared package versions | `operators` is always `UNVERIFIED` in v0.1 |

If the primary metric was overridden in `inspector.yaml`, the report says so; mention it.

## Devices

The report separates three roles. Never assume one is another.

- `analysis_host` — the machine running this skill (`DETECTED`)
- `training_device` — from `args.yaml` (`DECLARED`) or `inspector.yaml` (`USER_SPECIFIED`); not queried
- `deployment_device` — only from `inspector.yaml`; otherwise `UNKNOWN`

## Phrasing

| Don't | Do |
|---|---|
| "Your model reaches 96.2% of its potential." | "box_map50_95 is 82.0%; the baseline is 85.2%; the gap is −3.2pp." |
| "GPU utilization is 78%, so the GPU is 78% efficient." | "A kernel was running 78% of the sampled time. That does not measure efficiency." |
| "Data sufficiency is low." | "Data sufficiency could not be computed; it needs results at several data scales." |
| "Fixing the leakage will improve accuracy." | "Duplicates across splits can inflate validation scores. Remove them and re-run validation to check." |
