# Interpreting results

## Statuses

| Status | Meaning | How to say it |
|---|---|---|
| `MEASURED` | Read or measured directly from this project | "Your training log shows…" |
| `BENCHMARK` | A public measurement under matching conditions | "A published benchmark under the same conditions reports…" |
| `ESTIMATED` | A statistical estimate (only `data_sufficiency`) | "Estimated, with the stated interval…" |
| `UNKNOWN` | Not enough evidence to compute | "This could not be computed because… It needs…" |

## Comparability

| Value | Meaning |
|---|---|
| `SAME_CONDITIONS` | Same metric, evaluator version, evaluation split, and conditions. A gap is shown. |
| `PARTIAL` | Something could not be verified (e.g. different evaluator version, no split hash recorded for the training run under `training_runs`, or no `unnamed_classes` beside it for a split whose labels hold class ids that a dataset YAML does not name). No gap. |
| `NOT_COMPARABLE` | A known condition differs (e.g. imgsz, evaluation split, evaluated classes, precision). No gap. |
| `N/A` | No baseline, or the metric is not comparable by nature. |

When comparability is `PARTIAL` or `NOT_COMPARABLE`, the metric's `reason` field lists what differed. Relay it; do not estimate what the gap "would be".

A `SAME_CONDITIONS` gap can still come from the seed. When the baseline states `seed_sd`, `seed_spread` gives the limit (2√2 × `seed_sd`, wider when `seed_sd_runs` says it comes from a few runs) and whether the gap is within it; a gap within it is "within the seed spread" in the table, and for an accuracy metric of the training run also in a `gap_within_seed_spread_*` observation. An `evaluations` comparison keeps `change` in JSON, but the table then drops improved or worsened. Say the gap may come from the seed alone and suggest comparing means over several seeds; do not call it an improvement or a regression. The table says what the limit rests on. If it says that `seed_sd` was taken as exact, ask how many runs it comes from before calling a gap beyond the limit an improvement or a regression: with 2 runs the seed alone exceeded that limit in 30% of recorded cases, with 3 in 19%, with 5 in 12% (section 26). With the number stated it was 5%, but a limit from 2 or 3 runs also hides most real changes below about 5 × `seed_sd`, so a gap within it does not show that nothing changed. The limit assumes the baseline value is one run; if the user says it is a mean over several seeds, the limit is wider than needed. `seed_sd` covers the seed alone; on one VOC setup moving from MPS to CUDA added nothing beyond it, and the same seed on both gave alike runs, so for one seed on two devices the limit is wider than needed. Other device and version changes were not measured. Without `seed_sd` the report says nothing about seeds, so do not infer either way; on one VOC setup ten seeds varied by 0.73pp (docs/validation/real-cases.md, section 13).

Accuracy comes from the run's `results.csv`, so it was computed on the split recorded under `training_runs`. If the run trained on the profiled dataset (its args.yaml names the dataset YAML the report read) and that recorded split hash differs from the current validation split (for example after removing duplicates), or the class names in the YAML changed so that validation now leaves other images out, the `validation_split_changed` warning says so: the reported accuracy and any gap describe the recorded split, not the current one. Fixing the dataset does not change these numbers: they come from the training run's `results.csv`, which a standalone validation does not update. Train a new run on the current split and record its `split_hash` and `unnamed_classes` as a new `training_runs` entry. Never replace the hash recorded for the old run, or its old accuracy would be compared against baselines for the new split. When the reason is that a record has no `unnamed_classes`, ask which classes the dataset YAML of that run or baseline named before suggesting to train again: the value can then be added beside the recorded hash. When the warning adds that the run may have been validated on part of its split, do not say which images its accuracy describes: tell the user to check which ones were evaluated first.

`run_search_incomplete` means that directories or run files could not be read while looking for the newest run. The analyzed run is the newest of those that could be read, so do not call it the latest run; name the paths and offer `--run`.

`unreadable_files` means that the dataset points to images or labels the skill cannot read: missing, outside the project, protected, or without read permission. The counts, class distribution and leakage checks leave them out, so do not call the profile complete or the dataset free of leaks, and do not read the difference as missing labels. That split has no hash (`—`), so nothing can be compared by it until the files can be read inside the project.

`repeated_listings` means that a split's list file names some images more than once. Training and validation use such an image that many times, so the split's scores weigh it more; the counts in the profile are of distinct images. It is not a leak and need not be a mistake: ask whether the repeats are meant.

`unnamed_class_labels` counts the label files with a class id that the dataset YAML does not name; they are part of `malformed_labels`. A run trained on these labels with these class names leaves their images out of training and validation, except with `single_cls` since Ultralytics 8.3.181. The count describes the files as they are now, so do not say that an earlier run never saw these images: its labels or class names may have been others. Correcting the labels or the YAML helps the next run, not the scores of an earlier one.

A leak's possible causes follow each set of splits it joins (`split_sets`): only splits that share an image or session with train are named as possibly inflated, and splits that share one without train are named as not independent of each other. When `validation_split_changed` is also raised, the duplicates may not have been there when the run's scores were computed, so the cause says that is unknown; do not say they inflated those scores.

## Metrics

| `metric_id` | What it is | Caution |
|---|---|---|
| `box_map50_95` | Primary accuracy: mAP averaged over IoU 0.50–0.95, at the epoch where it peaked | Reflects both detection and box placement |
| `box_map50` | Secondary accuracy: mAP at IoU 0.50, at the same epoch | Still requires the right class and IoU ≥ 0.50; it is not a "was it detected" metric |
| `training_convergence` | `MET` if, over the last `window` epochs, the primary metric neither beat its earlier best nor rose within the window (later-half mean minus earlier-half mean) by more than `delta` | `NOT_MET` means it was still rising over that window, not that the model is bad or that more epochs would help: in 48 validation runs where a schedule twice as long gained little or lost accuracy, 44 were `NOT_MET`. Most runs rise as their schedule ends, whatever its length. Never recommend more epochs from it alone; to find out, train the same setup with a longer schedule and compare the best values. A `MET` with the note that the best value was not reached again after the first window only says that: the metric can still be rising below an early peak. No `MET` rules out a gain from a longer schedule: in two validation setups, picked for their gain and trained at a low learning rate, runs judged `MET` gained 0.73pp and 1.14pp on average from twice the epochs. How often that happens is not known, so do not present `MET` as proof that training is finished |
| `data_sufficiency` | A bound (`> N` or `< N` images) on $D^*$, the training images at which doubling the data adds at most `epsilon` to the metric, read from the measured gain over the largest doubling in `scaling_runs.yaml` (`ESTIMATED`), not from the fitted curve | Not a target-accuracy point, and never a number of images to collect; read it with the measured gain and its interval (see Data saturation) |
| `gpu_memory_used` | GPU memory in use on the analysis host now | The analysis host may not be the training or deployment device |
| `gpu_compute_activity` | Mean `utilization.gpu` over the samples | Time with a kernel running, **not** efficiency vs peak compute |
| `throughput` | User-reported fps from `inspector.yaml` | Compared only when device, imgsz, precision, batch, and pre/post-processing all match |
| `runtime_compatibility` | Checks on declared package versions | `operators` is always `UNVERIFIED` |

If the primary metric was overridden in `inspector.yaml`, the report says so; mention it.

For an Ultralytics segment or pose run, `box_map50_95` and `box_map50` are the run's box metrics, not its mask or keypoint mAP, which the report does not read; best.pt is chosen on both together. For an obb run they are its oriented-box metrics. The framework line says which applies (`framework.task`, `framework.task_note`), and whether the task came from args.yaml or, when it names none, from a results.csv column only that task logs (`framework.task_source`); relay it with the value. When neither shows the task, the note says the box metrics were read without it. An obb run is compared only with baselines whose `box_type` is `oriented`. A run of another task without box metrics (classify, semantic, depth) gets no box metrics, with its task as the reason.

For a Detectron2 or MMDetection project, `box_map50_95` and `box_map50` come from the **last** evaluation in the training log, not the best one. The provenance gives the log line and its step. Detectron2 steps are iterations. MMDetection steps are evaluation positions (`evaluation_index`): the 49th evaluation is `49`, whatever epoch or iteration it ran at. `raw_value` is what the log recorded (0–100 for Detectron2) and `value` is the ratio. A published model-zoo number can differ from the run's own log; quote the report's value.

## Evaluations

Records from `evaluations.json`, one table per evaluation. Each metric shows its value, status, and support level:

| Level | Meaning |
|---|---|
| `read` | The value and its source are shown. No baseline matched every condition, so there is no gap. |
| `compare` | At least one baseline matched every condition, and the gap is shown. |
| `none` | The value was refused (for example a ratio outside [0, 1] without a declared scale). The raw value is shown with the reason. |
| `diagnose` | A diagnostic rule read this value: a series over steps, a train and val pair, or a metric relation explained by diagnostic evidence. Its result is under "Diagnostics". |

"Next level needs" lists the input that would raise the level.

The "Diagnostics" list shows each rule's status. `observed` rules also appear under Observations. `not_observed` means the rule ran and its threshold was not crossed. `not_applied` gives the reason and the input it needs. The thresholds are the user's own declarations, so quote them with the result ("worse than the best by 3.0pp, tolerance 2.0pp"). `still_improving` not observed means the metric converged by the declared `delta`, not that training should stop: on real logs, a later learning-rate step still raised metrics that had flattened. When it is observed, continue the run only if it stopped before its schedule ended; after a finished schedule, compare with a longer one. Neither `still_improving` nor `training_convergence` has been shown to tell a stalled run from an improving one (docs/validation/real-cases.md), so never recommend stopping or continuing training on that verdict alone. For `performance_degradation`, ask whether training had finished before suggesting overfitting; on real logs, drops before the end of training almost always recovered. `metric_relation` gives a possible cause only when the record carries diagnostic evidence that agrees with its metrics; relay the cause with the evidence line that supports it. Without a cause, give only the fact and the suggested check, and point to "Diagnostic evidence" in `references/configuration.md` for the input. When the evidence line says it does not match the recorded metrics, say that the breakdown and the metrics may come from different evaluations; do not guess a cause. A gap is in the metric's unit: percentage points for ratios, and the target's own unit for `rmse` and `mae`. "(improved)" for `rmse` means the error went down; the gap itself stays negative. Relay the reasons listed under the table for `PARTIAL` and `NOT_COMPARABLE` rows.

## Environment best

The setups in `evaluations.json`'s `deployment` section, checked against the deployment device's constraints:

- Say "the best among the measured setups that meet the constraints". Never "the optimal setup" or "the maximum for this device": setups that were not measured are not covered.
- `unmeasured` means there is no usable measurement on the deployment device. It does not mean the setup passes or fails; say what to measure.
- Relay the two rankings separately. The measured-accuracy ranking reflects today's trained models. The saturation-point ranking reflects each setup's own data scaling curve; its values may come from another split or evaluator than the accuracy records, so do not subtract one from the other. Do not combine them, and do not pick a winner across them.
- The saturation ranking is given only on the deployment's `accuracy_metric`, which its heading names. If its reason says that the scaling runs were read on another metric, do not rank the setups by those estimates yourself.
- If the saturation ranking says the order is not established, the intervals overlap, so do not state which setup saturates higher.
- If the measured ranking's `order_established` is `false`, a setup marked `within_seed_spread` may differ from the best by the seed alone: do not say which of them is better, and suggest several seeds per setup. If it is `null`, some setups state no `seed_sd`, so the ranking does not account for seed noise: say so with the ranking, and suggest stating `seed_sd` and `seed_sd_runs` for each setup. If the report says that `seed_sd` was taken as exact for some setups, treat an established order as provisional and ask how many runs it comes from.

## Training progress

`log_cut_off` means that a Detectron2 or MMDetection log ends inside a line, as when training was killed. The accuracy is that of the last evaluation written in full, which may not be the final checkpoint's: say so.

The Training Progress bar (JSON `progress.training`) shows the primary metric on its 0–100% axis for the analyzed run. `▓` reaches the value after the first logged epoch, and `█` adds the gain up to the best epoch.

- Call the start "the value after the first epoch", never "performance before training". Ultralytics logs begin after epoch 1, so most of the early learning is already inside `▓`.
- The gain is `best − first epoch` in pp. Quote it as given; it says how much later epochs added, not how good the model is.
- The empty part of the bar runs to 100% of the metric's scale. It is not a target and not a gap to anything reachable; never describe it as "remaining potential".
- `convergence` repeats the training convergence result. When the best epoch is the last logged epoch, do not take it as a sign that more epochs would help: runs whose schedule ends at its best are common, also where a longer one scores lower.
- `last` is the last logged epoch. The line shows it only when it is below the best. The metrics table reports the metric's best epoch, so when the run ended lower, say both values. `last.pt` holds the last epoch; `best.pt` holds the epoch with Ultralytics' best fitness, which can be another epoch than the metric's best (for segment and pose runs it also weighs the mask or keypoint metrics), so do not say the best value is in `best.pt`.
- `overfitting_suspected` warns when the last 10 epochs score lower than the 10 epochs around the best one (fixed at the validated values, whatever the convergence settings) while validation loss is higher and training loss lower. It reads losses only: on real runs it also fired on late declines where training accuracy had stopped rising, so relay overfitting as the possible cause and its check (training and validation accuracy of best.pt and last.pt), not as a finding. It does not fire when the best epoch is within the first 10 epochs; `below_best_epoch` covers those runs. best.pt is saved at Ultralytics' best fitness, which can be another epoch than the metric's best, so name the epoch from the fact line, not best.pt's.
- `below_best_epoch` warns when the last epoch is below the best by more than the convergence `delta`. When the best epoch is within the first convergence window, as in fine-tuning runs whose first epochs score highest, relay the schedule cause first. Do not call it overfitting unless the fact line places the validation-loss minimum before the last epoch, and even then say it is one possible cause. When `not_converged` names a rise below an earlier best as its first cause, the run is recovering from a drop, not short of epochs: do not recommend more epochs as the fix.
- If the bar is not drawn, relay the reason and the required input.

## Data saturation

The `data_scaling` section (Markdown: Data Saturation) explains `data_sufficiency`. Relay, in this order:

1. $D^*$ and the measured gain behind it (`doubling_gain`): the gain per doubling from the largest scale at most half the largest to the largest, with its 90% interval, the wider of two: with the spread of the runs pooled over every scale with at least 2 runs, and with that of the two scales alone. When the two have different numbers of runs it is also no narrower than Welch's interval, so the scale with fewer runs decides. $D^*$ is a bound read from the runs, not from the curve, because the curve's $D^*$ was not stable across seeds. Take the accuracy at a data size from the table under it: the mean of the runs at that size, with their range. `box_map50_95` in the Metrics table is one analyzed run, usually the most recently modified.
2. A∞, the fitted asymptote. A model can saturate at low accuracy; $D^*$ never means "the target will be reached".
3. The holdout error: the largest scale predicted from the smaller ones. A small error supports extrapolating a little; it does not validate far extrapolation.
4. `unconverged_runs`. Runs still improving at their last epoch understate accuracy at that scale, which can distort $D^*$ in either direction. Whether a longer schedule would raise them is not known from this: on 1,002 VOC images 60 epochs scored 2.2pp below 30. Suggest repeating the two scales $D^*$ is read from (`doubling_gain`'s `from_images` and `to_images`) with a longer schedule before trusting it, and comparing the gain between them: a change of the same size at both leaves $D^*$ as it is. Retrain the other scales, which the curve also uses, only if the gain or the best values change.
   `early_peak_runs` are the opposite case: the run scored highest in its first convergence window and never again, so its value may come from the starting weights, not what that data size teaches. Runs in `from_scratch_runs` loaded no weights; for them the early high is a schedule effect, not a starting point. With a strong pretrained model this happens at the smallest scales and can make accuracy fall, look flat or stop following the curve. It does not mean the value says nothing about the data: yolo11s on VOC was best at epoch 1 or 2 up to 1,002 images and still rose from 47.6% to 53.2%, so do not drop such scales. Suggest evaluating the starting weights on the same split before training (epoch 0), and do not read a decline from such a scale as a data problem first.
5. With one run per scale, run-to-run noise is not separated from the trend. Suggest at least a second run per scale, with another seed and, below the full dataset, other images (`references/configuration.md`, scaling_runs.yaml).

A value `{"greater_than": N}` (Markdown `> N images`) means doubling the data from N images still gained more than `epsilon` over the whole interval; it says nothing about how far above N $D^*$ lies, so never estimate a number from it. State it as "above N images" with the report's N, however large the last gain was: no run has twice the images of the largest scale, so the runs do not show whether $D^*$ is above that scale too. A value `{"less_than": N}` (Markdown `< N images`), N the largest scale, means the last doubling gained less than `epsilon`. Both assume the gain per doubling shrinks as data grows, and `< N` depends on it most: on real runs whose seeds all shared one set of images per scale, the gain grew again over the next doubling (1.17pp, then 1.66pp, over sixty seeds); with new images for each seed it did not (1.95pp, then 1.69pp), because the shared 256 images happened to score 0.8pp above other draws. New images do not rule it out: on another dataset, trained without frozen layers and with new images for each of 48 seeds, the gain grew too (2.57pp, 2.91pp, then 2.98pp). When all repeats at a scale use the same images, the interval covers the seed only, not the choice of images, and more seeds do not reveal a lucky or unlucky set: say so with $D^*$ (compare the runs' `data` lists; with `fraction` the images are always the same). So never present `< N` as proof that more data will not help; before the user stops collecting data on it, suggest one larger scale if they have the images. A noisy small scale widens the interval, and steady small scales do not narrow it below what the top two scales give, so with 2 runs each it is often too wide for a statement: suggest more repeats at the top two. `< N` at the default `epsilon` was checked in one setup only, with every layer but the Detect head frozen, where the next doubling agreed. With all layers trained no right `< N` is recorded: in all nine sets of runs that could check it on a larger scale, accuracy later gained more than `epsilon` per doubling, even in a setup picked for its small gain. The report rarely says it there (1 of 4,802 readings on two seeds), so treat it as unvalidated and tell the user so. `undetermined_d_star` means the interval contains `epsilon` (or ends exactly at it), the two scales have fewer than 2 runs each, more than half of the runs at a compared scale peaked early while the gain was below `epsilon`, or two pairs of repeated scales, each read with its own spread and with the pooled one, contradict each other because the gains do not shrink as data grows (the reason names both): suggest more repeats at those scales, changing the images as well as the seed, or a larger scale, and do not pick one of the contradicting pairs. For early peaks more repeats at the same scales rarely settle it: suggest a larger scale, where the runs improve after the first window, and do not say that the data are enough, since on VOC such flat stretches were followed by gains of 2.4 to 2.8pp per doubling. For contradicting pairs the saturation bar and the saturation-point ranking are withheld too, because the saturation point means nothing when the gains do not shrink. The curve is fitted separately; when it is `unstable_fit`, or `unjudged_drop` because accuracy fell at or after a scale run once, `fit_unavailable` says so and $D^*$ is still given. When the curve's own $D^*$ is below the smallest observed scale, the saturation-point value is the curve at that scale; a setup whose curve $D^*$ is outside the supported range is left out of the saturation-point ranking. `UNKNOWN` reasons start with a code: `insufficient_scales`, `incomparable_runs` (required training conditions or a run's evaluator version missing, evaluation split, evaluator version or training conditions differ, unrecognized `args.yaml` fields, duplicate runs), `non_monotonic_scaling` (mean accuracy fell at a larger scale by more than the spread of the repeats allows; see the `data_scale_decline` observation), `undetermined_d_star` (above), `unreadable_run`; older reports also have `unstable_fit` (no saturating curve with A∞ ≤ 100%).

Only `data_scale_decline` is a decline. For `data_scale_drop_within_spread` and `data_scale_drop_unjudged`, say that accuracy was lower at the larger scale, that the seed or the choice of images alone may explain it, and that at least 3 runs at every scale would tell more. Do not call either a decline, and do not say that there is none: with 2 runs per scale more than half of real-size drops (3pp) stayed within the limit on recorded runs.

## Saturation bar

Drawn only when the curve is fitted and the gains of repeated scales do not contradict each other. It shows two separate judgments. Never merge them into one statement such as "you are at 95% of saturation":

- **Accuracy:** the current measurement (█), the curve's prediction at the same data size, and the saturation point (│), with the gap `saturation point − current` in pp. The gap keeps its sign. A negative gap means the run is above the curve's saturation-point value. When the line says "saturation point not read", the curve's $D^*$ is too far beyond the data: give no accuracy or gap for it, and do not read one off A∞.
- **Data:** the current training-set size against the measured $D^*$ statement. It is "below" only when $D^*$ is `> N` and the run has at most N images, "at or above" only when $D^*$ is `< N` and the run has at least N; otherwise it is not placed. "At or above" means doubling the data is expected to gain less than `epsilon`. It does not mean accuracy has reached the saturation point; a run can be past $D^*$ in data and still 12pp below it in accuracy.

Rules when explaining it:

- The saturation point is where doubling the data stops paying off by `epsilon`, not a maximum. A∞ (┊) lies above it and is approached only with unlimited data. Always mention `epsilon`, because the saturation point moves with it.
- The current measurement is shown only if the analyzed run has the same training conditions, recorded split hash, and evaluator version as the scaling runs. Otherwise, relay the stated reason.
- The bar does not say what doubling the data would add. For that, quote the measured `doubling_gain` with its interval; it holds for the scales that were run, so never as a promise for a larger one.
- If the row for a target says "already reached", say that first, with the run's accuracy and data size, and do not suggest more data for it. It is one run: give the mean at that size from the Data Saturation table as well, and if the mean is below the target, say that another seed may miss it.
- For a target not reached yet, relay the relation to the A∞ interval as printed: below it (the curve predicts that adding data reaches it), inside it (the experiments cannot tell), or above it (not predicted by adding data alone; a different model or input size gives a different curve). Never say the target is unreachable, and never work out from the fit how many images it needs: of 52 such ranges checked on VOC, one held the actual number.
- `below_scaling_curve` means the analyzed run scored below what the scaling runs predict for its data size. Do not suggest more data as the fix; follow the observation's possible causes.

## Devices

The report separates three roles. Never assume one is another.

- `analysis_host` — the machine running this skill (`DETECTED`)
- `training_device` — from `args.yaml` (`DECLARED`) or `inspector.yaml` (`USER_SPECIFIED`); not queried
- `deployment_device` — only from `inspector.yaml`; otherwise `UNKNOWN`

## Phrasing

| Don't | Do |
|---|---|
| "Training took the model 82% of the way." | "box_map50_95 went from 30.0% after the first epoch to 82.0% at epoch 14, a gain of 52.0pp." |
| "Your model reaches 96.2% of its potential." | "box_map50_95 is 82.0%; the baseline is 85.2%; the gap is −3.2pp." |
| "GPU utilization is 78%, so the GPU is 78% efficient." | "A kernel was running 78% of the sampled time. That does not measure efficiency." |
| "Data sufficiency is low." | "Data sufficiency could not be computed; it needs results at several data scales." |
| "You need 6,507 images to reach the best accuracy." | "Doubling from 2,004 to 5,011 images still added 2.4pp per doubling of box_map50_95 (90% interval 2.1–2.7pp), more than the 1pp epsilon, so the data has not saturated yet; the runs do not say how much more is needed." |
| "Fixing the leakage will improve accuracy." | "Duplicates across splits can inflate validation scores. Remove them and re-run validation to check." |
