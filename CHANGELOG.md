# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Removed

- The saturation bar no longer shows the gain of doubling the data as the fitted curve predicts it (`progress.saturation.doubling_gain_pp`). On VOC the intervals of all 106 groups of runs that got a curve lay below the gain then measured (real cases, section 25). The measured gain per doubling stays in the Data Saturation section and in `data_scaling.doubling_gain`. Earlier reports that hold the field still validate.
- For a `target_value`, the saturation bar no longer shows how many images the fitted curve says it needs (`progress.saturation.target.images_needed`). Of 52 such ranges checked against the same VOC runs one held the actual number (real cases, section 25). The bar says when the best scaling run or the analyzed run has already reached the target (`target.reached`), and otherwise whether it lies below, inside or above the A∞ interval. Earlier reports that hold the field still validate.

### Changed

- The data scale of a scaling run counts only the images it trained on. Ultralytics leaves out an image whose label file fails its check, and these had been counted: runs that all trained on the same 8 images were read as 8 and 16, and D* as "> 8". The check is applied as the run's Ultralytics version had it. `data_scaling.left_out_images` and a `training_images_left_out` warning give the number, also for a deployment setting's own scaling runs and for the analyzed run on the saturation bar; when the version is not recorded and would decide, or a label file cannot be read, the run is `unreadable_run`. The label files are read as they are now, so the warning and the guide say to replace a listed run by a new one once its labels are corrected.
- A deployment constraint on a quality metric such as `box_map50` is `unmeasured` unless its value comes from the same evaluation as the accuracy record: the same evaluator, exact version, `split`, `split_hash`, subset and conditions. An mAP50 measured on the train split had passed a constraint and changed the recommended setup. Speed and memory may still come from another benchmark.
- The limit of a deployment constraint on a ratio metric must lie in [0, 1]; write 60% as `0.6`. Any other value is now a configuration error. It had been accepted, and one of 1e308 ended the report in a Python traceback.
- The saturation bar gives no accuracy at the saturation point, and no gap to it, when the curve's D* is more than `max_extrapolation` times the largest scale. It had shown an accuracy at 3,432 images from runs of at most 200, which the saturation-point ranking already refused. `saturation.value`, `saturation.interval` and `accuracy_gap_pp` are then `null`, and `saturation.unavailable` says why.
- The 90% interval behind D* is never narrower than Welch's when the two compared scales have different numbers of runs, and the limit for a decline likewise when any repeated scales do. With 10 runs at one scale and 2 at the other whose spreads differ fivefold, the interval held the true gain in 47% of simulated draws; now it is 90%. Scales with the same number of runs give the same results as before (real cases, section 32).
- A run is compared with a baseline only when both were evaluated on the same classes. `classes` and `single_cls` in args.yaml also apply to validation, so a run of one class had been `SAME_CONDITIONS` with a baseline of all of them. A baseline states them as `classes` and `single_cls`, and without them is taken as evaluated on every class. The measured-accuracy and the saturation-point rankings check the same.
- An image that a dataset's list file names more than once enters the split hash that often, since it is evaluated that often. Only the hashes of such splits change. The image counts, and the data size of scaling runs, still hold each image once, and a `repeated_listings` observation gives the number of repeats.
- `unnamed_classes` is recorded beside the split hash in `inspector.yaml` and `evaluations.json`: which validation label files hold class ids that the dataset YAML does not name. Training leaves their images out of validation, which the hash does not show, so a run that had not seen those images was `SAME_CONDITIONS` with a baseline that had. `data_profile.val_unnamed_classes` gives the value, and `scripts/record_evaluation.py` writes it. Split hashes do not change. A comparison or a ranking with a record that lacks it is held only when such label files are known for the split. With `single_cls` on both sides it does not count.
- The saturation-point ranking is `UNKNOWN` when the scaling runs were read on another metric than the deployment's `accuracy_metric`, and otherwise names the metric. A ranking by `box_map50` had been shown under a deployment that compares setups by `box_map50_95`. When it is `UNKNOWN` because one setup's estimate is, the reason names that setup and its reason.
- `seed_sd` with `seed_sd_runs` is refused when so many values in [0, 1] cannot vary that much: at most 0.5270 for 10 runs, where 0.7071 had been accepted for any number.
- A drop between data scales is a decline only when it exceeds what the seed alone would cause. The limit follows from the spread and number of the repeats and the number of scales compared, and is never below `decline_tolerance`; it was the larger of that and twice the spread. Drops get one of three observations, and `data_scaling.decline` a new field `verdict`: `data_scale_decline` (`WARNING`, as before, without D* and the curve), `data_scale_drop_within_spread` (`INFO`, both given as usual), and `data_scale_drop_unjudged` (`INFO`, one of the two scales has a single run: no curve, but D* is still read from the repeated scales). On 1,436 recorded runs the old rule called a decline from the seed alone in 73 to 84% of groups with one run per scale and 18 to 28% with two (real cases, section 27). On 550 new runs, with criteria fixed before training, the new one does so in about 3%, and finds a 3pp drop in 76 to 88% of groups with 3 runs per scale but only 43 to 47% with 2 (section 28).
- D* no longer says "< N images" when more than half of the runs at a data scale it compares scored highest in the first convergence window and never came back to it; it is `undetermined_d_star` and the reason names those scales. Pretrained models look flat there and gain again with more data: on 288 new VOC runs up to 49% of groups said a wrong "< N". "> N" is unchanged. The rule tested first, leaving such scales out of D*, failed criteria fixed before training, so this narrower one was chosen after seeing the runs (real cases, section 29).
- The guide says that a `MET` convergence verdict does not rule out a gain from a longer schedule; it had said only that `NOT_MET` does not call for one. In two setups trained at a low learning rate, runs judged `MET` gained 0.73pp and 1.14pp on average from twice the epochs (96 new runs, criteria fixed in advance; real cases, section 33). How the verdict is computed is unchanged.
- The guide says that no right D* of `< N` is recorded with all layers trained; it had said that the statement never occurred there. A validation with a setup picked for its small gain (162 new VOC runs, pilot included) could not test the statement, because the gain grew again with more data, and the report rightly gave no D* (real cases, section 30). How D* is computed is unchanged.
- The inputs asked for a saturation estimate recommend three or more runs per data scale, as the decline observations and the configuration guide do; they had said two. With two runs per scale, more than half of the 3pp drops stay within the limit (real cases, section 28).
- The Data Saturation section of the Markdown report lists the mean and the range of the runs at each data size. Without them, replies had given the most recent run's accuracy as the result of the largest size (75.9% where the two runs average 76.18% and the best is 76.45%).
- `SKILL.md` has Claude paste the whole report for a general diagnosis, and for a specific question answer first and paste only the parts the answer rests on. It had asked for the whole report every time, which none of the seven recorded eval replies did.
- The interpretation guide says to state a D* of `> N` with the report's N: two of three replies had put it above the largest size, 1,027 images, where the report says above 513.
- The report `schema_version` is now `0.14.0`. Fields and values added since 0.13.0, such as `framework.task`, `seed_spread`, `data_scaling.doubling_gain` and `framework.unreadable_paths`, are rejected by a validator pinned to the 0.12.0 schema. 0.12.0 and earlier reports still validate.
- `not_converged` no longer tells the reader to continue training or increase epochs, and a best at the last epoch no longer reads as "accuracy may still rise with more epochs". The report names the end of the schedule as a possible cause and says to compare the best values with a longer schedule; `below_best_epoch` no longer says that more training may recover a late dip. On validation runs where twice the epochs gained little or lost accuracy, 44 of 48 were `NOT_MET` (real cases, section 20). The falling learning rate and the end of mosaic augmentation are named only when args.yaml allows them and the run reached its last epoch, and mosaic only when it stops within the window or less than 10 epochs before it (`close_mosaic` below `window` + 10), since accuracy was still recovering from that stop 10 epochs later; `time: 0` counts as off. `still_improving` advises continuing a run only if it stopped before its schedule ended, and comparing with a longer schedule otherwise; it had advised continuing in both cases.
- For unconverged scaling runs the interpretation guide suggests a longer schedule at the two scales D* is read from. It had named the smallest and the largest scale.
- The interval behind D* is the wider of two: with the spread of every scale with at least 2 runs, with the degrees of freedom of all of them, and with that of the two scales of the largest doubling, the only one used before. At the default `epsilon` one seed pair of 45 whose runs agreed by chance had said `< 513` and then gained 1.96pp over the next doubling (real cases, section 17). On 100 new runs, with expectations fixed before training, the pooled spread alone made 6 wrong statements instead of 9 and 85.8% as many statements (section 18). It is too narrow when the small scales vary less than the top two (a simulated 90% interval held the true gain 44% of the time), so the wider interval is used: on the same runs 3 wrong statements and 82.5% as many statements, a comparison not fixed in advance. Intervals only widen, so statements disappear and none is added or reversed; at the default `epsilon`, 322 instead of 404 of the 748 readings on two seeds get one.
- A D* of `< N` says in its reason that it holds if the gain per doubling does not grow again with more data, and the interpretation guide says not to present it as proof that more data will not help: over twenty seeds of one setup the gain grew from 1.26 to 1.75pp per doubling (section 18).
- The guide and the PRD recommend that repeats at one data scale change the images as well as the seed, and tell the reader that an interval from repeats on the same images covers the seed only. That growth came from all seeds sharing one draw of images: over 60 new seeds it is +0.48pp on that draw and −0.26pp with new images for each seed (real cases, section 19). How D* is computed is unchanged.
- The guide says that `< N` at the default `epsilon` was checked in one setup with only the Detect head training and is unvalidated in ordinary training; it had said that it never occurred. It also says that new images for each repeat do not guarantee a shrinking gain: with them the gain per doubling still grew by 0.35pp over 48 seeds of ordinary training (real cases, section 23).
- D* is also `undetermined_d_star` when two pairs of repeated scales contradict each other under the assumption that the gain per doubling shrinks (a pair (a, b) above `epsilon` puts D* above min(a, b/2), below it puts D* below max(a, b/2)); before, the largest doubling could state "> 80" although 80 to 160 images had gained less than `epsilon`. An interval end equal to `epsilon`, compared in pp rounded to four decimals, gives no statement; in floats 0.9pp against `epsilon` 0.009 counted as above. Each pair is read with the spread of its own two scales and with the pooled spread; without the second, `> N` could be stated against a pair of scales that contradicts it. On the validation runs this withholds 52 of 48,738 statements, none at the default `epsilon` (real cases, section 18). The saturation bar and the saturation-point ranking are withheld for the same reason, since both read the curve under that assumption; a setup with such runs was still ranked. The report then asks for more repeats with new seeds and images instead of the inputs already given, and the target line no longer points to a bar that is not drawn.
- The saturation-point ranking refuses a setup whose scaling runs were trained at another `imgsz` than its accuracy record's `conditions.input_size`; another setup's runs could be ranked under its name. An `imgsz` that training turns into that size (the largest of a list, raised to a multiple of 32) counts as the same.
- A run is compared with a baseline by the input size training used: `imgsz: 620`, which Ultralytics raises to 640, was `NOT_COMPARABLE` with a baseline at 640, and a list such as `[640, 640]` was an unknown size.
- The saturation bootstrap draws in order of scale and value, so the order runs are listed in no longer changes intervals or whether the holdout runs (listing the ten VOC seeds by scale had turned a holdout refusal into 90% coverage). Point estimates are unchanged; the recorded intervals of real cases sections 14–16 and PRD §12.2 are kept, with the fixed-order values listed beside them, and no outcome changes.
- Scaling runs are duplicates when their seeds are equal however written (`0` and `"0"`), and two runs at one scale whose `results.csv` files hold the same values, elapsed time aside, are refused as one run copied, whatever their `seed` or `fraction`. A subset is identified by the images used, so `fraction` 1 and 0.999 are one subset when both keep every image.
- `fraction` is read as Ultralytics 8.4 reads it: a ratio, a count above 1, or a `[train, val, test]` list. A count or a list had been taken as all images, which put the run at the wrong data scale; a value that is none of these is now `unreadable_run`. A run whose list may leave out images of the split it was validated on (`[1.0, 0.1]` validates on a tenth of val) is no longer compared as if it had seen the whole split: its comparison with an `inspector.yaml` baseline is `PARTIAL` without a gap, with `evaluation_split_issue` in its conditions, and as a scaling run it is `incomparable_runs`. The same holds for a run validated on a split other than val (`split` in args.yaml, which training uses since Ultralytics 8.4.159), which was reported and compared as val; a run of an earlier version is still read as validated on val, and when the version is unknown the report says it may have been another split.
- The scaling runs' box type is read as the training analysis reads it, from args.yaml and the task-only columns of results.csv, and is unknown when they disagree, so a run logging `val/angle_loss` under `task: detect` is no longer ranked against axis-aligned setups.
- A regression gap verdict from sums is held when reading the sums as float32 sums (an error of up to count × 2⁻²⁴ / (1 − count × 2⁻²⁴) of the sum; a cap of 10⁻⁵ gave 5,000 equal errors a gap) could change it, unless the evidence declares the new `sum_precision` as `float64`: 20 errors of 1,010,000 whose squared sum was added in float32 no longer give an observed gap with no errors listed and none with all listed. A variance range no longer goes below 0.
- `training_convergence`, `below_best_epoch`, and the early-peak check compare changes with `delta` as the decimals they were written as, as `still_improving` does. They rounded to 6 decimals first, so with a window of 50 a rise of 0.20004pp was `MET` in one rule and still improving in the other.
- When the error sums, or every listed error, do not agree with the recorded RMSE and MAE and put the gap on another side of `relation_gap`, `metric_relation` is `not_applied` and asks for values from one evaluation computed in float64. The recorded values had decided alone: 5,000 equal errors of 10,000 whose RMSE was accumulated in float32 gave an observed gap although float64 sums showed none.
- Diagnostic facts show values of any size: a `delta` of 1e-07 or 0.02pp was printed as 0.
- The measured-accuracy ranking compares values and differences as the decimals they were written as (12 significant digits), as the baseline and `still_improving` checks now do, so a change of unit does not change the order (RMSE 1e-11 and 4e-11 had tied), a difference equal to the seed limit is within it at 46%/45% as at 41%/40%, and one value given as 0.403 and as 40.3% is a tie.
- The report shows the seed limit for every gap whose baseline states `seed_sd`, beyond it as well as within it, and what the limit rests on: the number of runs, or that `seed_sd` was taken as exact.
- `seed_sd` may be up to √½ (0.7071, or 70.71 with `raw_scale` `percent`), the largest sample standard deviation of values in [0, 1]; 0.5657, from runs at 0 and 0.8, was refused.
- COCO categories that share a name keep distinct class names even when a category is itself named like a told-apart one (`dog (id 1)`), so their counts and the split hash no longer merge. A name shared within one split is told apart in every split, so `class_absent` no longer counts it twice when another split has only one of its ids. `class_absent` compares train with each split by the names of those two alone: a name repeated only in test had made a class of val count as absent from val.
- A duplicate image's cause says whether it was there when the analyzed run's val scores were computed is unknown whenever the run's recorded split hash differs from the current one, also when the run has no accuracy column.
- D* (`data_sufficiency`) is read from the runs, not from the fitted curve: the gain per doubling from Dh, the largest scale at most half the largest scale Dmax, to Dmax, with a 90% t interval; both scales need at least 2 runs. The value is `{"greater_than": Dh}` when the whole interval exceeds `epsilon`, `{"less_than": Dmax}` when it lies below, and otherwise `UNKNOWN` with `undetermined_d_star` and the measured gain in the reason; `data_scaling.doubling_gain` records it, and `provenance.method` is `measured_doubling_gain`. It does not depend on the fit, so a curve that is `unstable_fit` no longer makes D* `UNKNOWN`: `data_scaling.fit_unavailable` gives that reason and the curve's values are left out. The fitted D*, its bootstrap interval, `d_star_out_of_range`, the saturation bar's `images_interval` and `additional_images` (images to the saturation point) are no longer reported, and the bar's data status is placed only where the measured statement reaches the run's data size. One run per scale gives no D*. The curve still gives A∞, the holdout, the saturation bar's accuracy values, and the saturation-point ranking, which still leaves out a setup whose curve D* is outside the supported range. Older reports still validate (real cases, section 16).
- The measured-accuracy ranking takes an accuracy record without `conditions.box_type` as `axis_aligned`, as for a baseline, so a record declaring `axis_aligned` ranks with one that declares nothing; an obb model's record must state `oriented`.
- An Ultralytics segment, pose, or obb run is read by its box metrics, and the report says so: the framework line names the task and, for segment and pose, that the mask or keypoint metrics are not read and best.pt is chosen on both together; for obb, that the box metrics are its oriented-box metrics. `framework.task` and `framework.task_note` record this (real cases, section 11).
- Runs whose task has no box metrics (`semantic`, `depth`, or one Ultralytics does not define) are refused like classification runs, instead of reporting a missing `metrics/mAP50-95(B)` column or profiling their dataset as boxes. A task Ultralytics does not define is not repeated in the report.
- The regression cause for `metric_relation` is judged by the halving count: the listed largest errors are sorted, and k* is the fewest whose removal first leaves at most half of RMSE − MAE, checking every k in order. The cause, that the error is concentrated in a few samples, needs an observed gap and p ≤ 0.05, where p = (1 + #{K_b ≤ k*}) / 1,001 over 1,000 samples of the same size of independent zero-mean normal errors with equal variance (above 500 samples, drawn at 500 and compared as a share). A new `cause_status` field records `supported`, `not_supported`, `insufficient_evidence` (the listed errors never halve the gap), or `inconsistent_evidence`, and the evidence lists the gap left for every k. `abs_error` takes optional exact `sum_abs_error` and `sum_squared_error`; without them RMSE and MAE are each taken as rounded in their own last significant digit (float noise and trailing zeros ignored), and every consistency check uses that rounding. Only totals that fit the listed errors are used (the samples left are no larger than the smallest listed error, with squared sum at most ⌊s/e⌋e² + (s mod e)²), the largest listed error must be `max`, and the halving count is checked at the two corners of the totals that fit, which settles it for all of them or holds it as `insufficient_evidence`. A p-value within the simulation's error of 0.05 is marked as such. Listing more errors from the same totals no longer changes a k* already found. Before, the verdict judged the gap left after however many errors were listed (and in the order given), so one far error among 20 gave the cause with 1 listed and none with 10, and errors 3, 1×7, 0, 0 the reverse with 1 and 5.
- The saturation estimate lists runs that score highest within the first convergence window and never again as `early_peak_runs`, with a warning that their value may come from the starting weights (runs that loaded no weights, listed in `from_scratch_runs`, get a schedule warning instead). A `data_scale_decline` from such a scale gives this as its first possible cause. On the yolo11s VOC scaling runs, both 1,002-image runs peak at epoch 1.

### Added

- Real cases (section 32): simulated runs with different numbers per data scale. The 90% interval behind D* held the true gain in as few as 39.4% of draws and the seed alone gave a decline in up to 20.6%; with Welch's as the lower limit it is at least 89.2% and at most 5.4%.
- Behavior evals in `evals/` for `claude plugin eval`: nine cases that check whether Claude uses the skill when it should, shows the report's results for a general diagnosis, and relays `UNKNOWN`, `NOT_COMPARABLE`, `NOT_MET`, D* bounds, `unreadable_files`, and `log_cut_off` without the mistakes the interpretation guide warns about. They call a model, so they are run by hand (CONTRIBUTING.md, Behavior evals); `tests/test_evals.py` checks the cases themselves without one.
- CI validates the plugin and marketplace manifests and SKILL.md's frontmatter with `claude plugin validate . --strict` and a pinned Claude Code version.
- Real cases (section 22): 96 yolo11n runs with `freeze=23` on VOC2007 and VOC2012, criteria fixed before training, to test the `< Dmax` statement at the default `epsilon`. It holds in this setup: 24 seeds up to 5,011 images say `< 5,011`, and the held-out doubling to 10,022 gains 0.53pp (0.46 to 0.60). Most groups of two to four seeds say nothing. The rule was read on three scales, one fewer than the report needs by default. How D* is computed is unchanged.
- `seed_sd_runs` beside `seed_sd`, for baselines and deployment settings: how many runs it was estimated from (2 to 1000). The seed limit then takes the t quantile for that number in place of 2, never less than 2; of two ranked setups the smaller number counts. Without it the limit is unchanged. `seed_spread` gains `sd_runs`, and the measured ranking `unstated_seed_sd_runs`.
- Real cases (section 26): the seed limit against 692 recorded runs in 30 setups that differ only in seed, criteria fixed before counting. With `seed_sd` from 2, 3 or 5 runs the seed alone exceeds 2√2 × `seed_sd` in 29.6, 18.8 and 12.2% of cases, not the 5% it was meant for; with the t quantile it is 5.1 to 5.2%.
- Real cases (section 23): 240 yolo11n runs of ordinary training on VOC2007 and VOC2012, criteria fixed before training, to validate the wider interval behind D*. It misses the gain of all 48 seeds in 2.5% of groups of two seeds and 2.4% of groups of three, below the 10% allowed. It makes 84.6% and 91.4% as many statements as the two-scale interval; against the limit of 85% the cost is undetermined for two seeds and acceptable for three. How D* is computed is unchanged.
- Real cases (section 25): what the saturation curve predicts, checked on the runs of section 23 with the criteria fixed before any curve was read. Not checkable: only 61 of 1,128 pairs and 45 of 1,128 triples get a curve, and the criteria needed 100 of each. All 106 predict too small a gain from 5,011 to 10,022 images (median error −1.22 and −1.08pp), and no A∞ interval is refuted. The report is unchanged.
- Real cases (section 20): 96 yolo11n runs of 30, 60, 120 and 240 epochs on african-wildlife and VOC, criteria fixed before training, to test whether the convergence verdict says that a longer schedule helps. It does not; on VOC all 12 runs of 30 epochs are `NOT_MET` and 60 epochs score 2.24pp lower. Whether `MET` rules out a gain could not be tested.
- Real cases (section 21): 384 yolo11n runs of 30 and 60 epochs at several data scales of african-wildlife and VOC, criteria fixed before training, to test whether a longer schedule changes the gain behind D*. Undetermined: the change is within ±0.5pp on african-wildlife and just outside it on VOC (−0.17 to 0.52pp). Nothing changes because of these runs.
- Real cases (section 19): 300 yolo11n runs on african-wildlife with `freeze=23` (seeds 100–159, CUDA), criteria fixed before training, to test whether the shared image draw makes the gain per doubling grow. It does: the difference in growth between the shared draw and new ones is 0.74pp (0.43 to 1.05). The shared 256 images score 0.81pp above other draws. The section also corrects how the files of sections 16 to 18 were checked: by name, not by content.
- Real cases (section 16): D* from the measured gain over the largest doubling, chosen on the VOC seeds 0–19 (every rule that trusted the fitted D* interval was contradicted by the twenty-seed fit) and validated, with expectations fixed before training, on 50 yolo11n runs on Ultralytics african-wildlife (64 to 1,027 images, seeds 0–9, CUDA). By the rule validated there, with the spread of the two scales alone, ten seeds gain 4.30pp per doubling (3.85–4.76), so D* > 513, and all 45 seed pairs say the same; with the wider interval used now it is 3.26–5.34 and 36 of 45. The fitted D* gave no estimate for 22 pairs and, for 3, a point below the ten-seed fit's interval. Only the "beyond" direction was observed, with a gain four times `epsilon`.
- Real cases (section 15): yolo11n on the five VOC scales with seeds 10–19 on CUDA, to validate showing D* only where its 90% bootstrap interval lies inside the supported range, fixed before training. It was not adopted: 19 of 29 new pair intervals (66%, needed 80%) contain the first ten seeds' D* of 65,713, and the 7 pairs it would still show as a point all exclude it. Seeds 10–19 give D* 11,751; two-seed D* runs from 2,416 to 43,247. The PRD now says D* is not determined on these scales.
- Real cases (section 14): yolo11n on the five VOC scales with ten seeds on CUDA, to validate a corrected saturation prediction interval fixed before training (no interval with one run per scale; otherwise widened by t(0.95, n − 3)/z(0.95)). It was not adopted: only 1 of 5 disjoint seed pairs could be held out. The estimate is given for 3 of 10 single seeds and 19 of 45 pairs (A∞ 54.2–66.2%), and with all ten seeds A∞ is 64.6%, above the interval of the PRD §12.2 pair, which PRD and real-cases now say.
- Real cases (section 8): the saturation holdout with yolov8n on the VOC scaling files, expectations fixed before training. It gives no estimate (`unstable_fit`) with both seeds and with either alone: the gain per doubling does not shrink (2.20 then 2.55pp). The seed-0 fit without the largest scale, which the report does not show, misses it by 0.44pp with a 0.25pp-wide interval.
- Real cases (section 13): the VOC run-to-run noise setup again on CUDA with seeds 0–9, only the device changed, expectations fixed before training. The spread is the same as on MPS (0.67pp against 0.73pp), the means differ by 0.28pp, within the seed noise (±0.63pp), and 4 of 100 cross-device pairs fall outside the seed limit; the same seed gives alike but not identical runs (correlation 0.76, expected below 0.5). The `seed_sd` docs now state this instead of leaving devices unmeasured.
- `seed_sd` docs state what it assumes: the baseline value is one run (a mean over n seeds needs only 2·`seed_sd`·√(1 + 1/n)), and it covers the seed, not a change of device or software version.
- Deployment settings can state `seed_sd`, in the scale of their accuracy record's `raw_value`. The measured-accuracy ranking marks a setup whose difference from the best is within 2·√(its `seed_sd`² + the best's `seed_sd`²) as `within_seed_spread` and reports `order_established` as `false`, or as `null` when a `seed_sd` the check needs is not stated; before, a difference of 0.1pp named a single best setup.
- Baselines can state `seed_sd`, how much one run of their setup varies between seeds (in `inspector.yaml` in [0, 0.7071]; in `evaluations.json` in the scale of `raw_value`, at most 0.7071 for a ratio metric and at most 10¹², so no limit can overflow the report). A `SAME_CONDITIONS` gap within 2√2 × `seed_sd` is recorded in `seed_spread` and shown as within the seed spread without calling it improved or worsened, and for an accuracy metric of the training run a `gap_within_seed_spread_*` observation says it may come from the seed alone. The gap itself is unchanged.
- Real cases (section 13): run-to-run noise over ten seeds of one VOC and one KITTI setup, with expectations fixed before training. The best mAP50-95 varies with a standard deviation of 0.73pp (VOC, 1,002 images) and 0.36pp (KITTI), 28 of 45 VOC seed pairs differ by more than the default 0.5pp tolerance, and three runs of one seed were identical on MPS and on CUDA. The report compares two seeds as `SAME_CONDITIONS` without noting the seed.
- Real cases (section 6): the COCO category checks on LVIS, whose val leaves out categories that train has (168 of 1,203 in v1, 400 of 1,230 in v0.5), with expectations fixed before download. The report refuses both pairs because the train files exceed 512 MiB, and LVIS v1 val because its images have no `file_name`; the v0.5 val profile equals an independent count. The limit was not changed.
- Real cases (section 12): the saturation holdout on a second dataset, yolo11n on nested KITTI subsets (1,197 to 5,985 images, 2 seeds), with expectations fixed before training. The estimate gives none (`unstable_fit`) with both seeds or either alone: each doubling of the data added as much as the one before (6.74pp, then 7.77pp), so the holdout could not be checked. No rule was changed.
- Accuracy baselines can state `box_type` (`axis_aligned` or `oriented`). An obb run's box mAP is compared only with an oriented baseline, and a detect, segment, or pose run only with an axis-aligned one (a baseline without `box_type` counts as axis-aligned); otherwise the comparison is `NOT_COMPARABLE`, and `PARTIAL` when the run's task is unknown. Runs record `box_type` in their accuracy provenance.
- When args.yaml names no task, the task is read from a results.csv column only that task logs (`metrics/mAP50-95(M)` for segment, `metrics/mAP50-95(P)` for pose, `val/angle_loss` for obb) and recorded in `framework.task_source`; with neither, the framework line says the box metrics were read without knowing the task.
- Leakage findings list each set of splits that share an image or session (`split_sets`).
- Real cases (section 7): a search for yolo11s recovery episodes, with expectations fixed before training: the 10 VOC scaling runs with yolo11s and four new 100-epoch runs (200 and 1,002 images, augmented). No run gave an episode, so false alarms on yolo11s still rest on one; `overfitting_suspected` raised none and fired at the end of all four new lasting declines.
- Real cases (section 11): yolo11n segment, pose, and obb runs on coco8-seg, coco8-pose, and dota8, with expectations and the changes to make fixed before training. The task was not stated in any of the three, and the obb data profile counted 3 of 8 label files as malformed. After the change, held-out yolo11s runs on crack-seg, tiger-pose, and dota128 met the same expectations; no dota128 label file is malformed although 158 corner values lie outside [0, 1], as Ultralytics found, and the pose run's best box epoch (98) is not best.pt's (93).
- A `MET` convergence verdict whose best value was not reached again (within `delta`) after the first window now says that it only means that value was not reached again and that the metric can still be rising below it, in the convergence line and among the `below_best_epoch` causes. `last_near_best_epoch` is recorded with the convergence conditions.
- Real cases (section 9): convergence verdicts cut after every epoch of 18 VOC runs and compared with the next 20 epochs, expectations fixed before. 12% of `MET` cuts still rose and 48% of `NOT_MET` cuts did not; three early-peak runs rose 1.5–2.2pp after a `MET`. The early-best note was then checked on 6 new runs (32.5% against 0%); a proposed single-high note had too few cuts to judge and was dropped.
- Real cases (section 5): a linear regression on the Engel food expenditure data (47 held-out rows), with expectations fixed before fitting. The report gives the "a few samples" cause although the residuals do not reject normality, on a margin of 0.1% below the normal benchmark; on simulated normal errors with 10 of 47 listed, 43% of draws get the cause. The rule was then changed (see Changed).
- Real cases (section 5): the halving-count rule checked before it was run, on simulated normal errors (at most 3.9% `supported` with exact RMSE and MAE, 6.5% with RMSE and MAE rounded to 2 decimals) and on six statsmodels datasets not used before (4 agree with a heavy-tail reference, anes96 is held as `insufficient_evidence`, and ccard, one large error among 14, gets p 0.057 against 0.049 in larger simulations).
- Real cases (section 5): the changed regression cause on four statsmodels datasets (grunfeld, statecrime, macrodata, randhie) with expectations fixed before fitting: 3 of 4 agree, and the two whose residuals are not heavy-tailed no longer get the cause. randhie, heavy-tailed but spread over 4,038 samples, gets none under either rule.
- Real cases (section 8): the saturation estimate on the VOC scaling runs with yolo11s, expectations fixed before training. It gives no estimate (`unstable_fit`; seed 0 alone `non_monotonic_scaling`): at 1,002 images both seeds score highest at epoch 1, likely near the COCO-pretrained start (no epoch-0 evaluation was recorded), so the holdout could not be checked. A test now also keeps the yolo11n holdout of PRD §12.2 (predicted 52.71%, measured 52.36%).
- Real cases (section 7): the overfitting rules on yolo11s, two seeds with expectations fixed before training. `overfitting_suspected` fires from epochs 34 and 30 to the end and `below_best_epoch` is raised in both; one seed meets all three positive-case criteria, the other misses criterion 3 by one checkpoint dip. Two more yolo11s seeds with default augmentation: both are lasting declines flagged at the end (first at epochs 51 and 62), and the one recovery episode (best at epoch 30, regained at 43) raised no false alarm.
- Real cases (section 5): a linear regression on scikit-learn's diabetes data, whose errors are spread no wider than normal. With its 10 largest errors the report gives no cause, as before; with 19 or 20 it gave one, and now gives none. The Auto MPG cause is unchanged.

- Real cases (`docs/validation/real-cases.md`, section 6): the official COCO 2017 train annotations with the val annotations. The report finds the two zero-height train boxes as `invalid_box`, its other counts equal an independent count, and `category_mismatch` and `class_absent` appear when a val category is renamed or a class's val annotations are removed. 14.6 s and 2.8 GB on an Apple M3 without image files.
- Real cases (section 6): the 5,000 COCO val2017 images. The whole report took 1.6–1.9 s and 200 MB from the file cache, and 20 val images copied into a train split are reported as `exact_duplicate` 20, matching an independent sha256 of every file. A test shows a copy differing by one byte is not a duplicate.

### Fixed

- `classes` and `single_cls` are read by one rule in baseline comparisons, diagnostics, scaling runs and deployment settings. Conditions such as `0`, `"0"` and `"[0]"`, or `single_cls: false` and none, had counted as different in some of them, while `"1 2"` and `"12"` had counted as equal in one. A `single_cls` in args.yaml that is not true or false, and a `classes` that is empty or holds negative numbers, leave a comparison `PARTIAL`; the first had been taken as false. A `classes` that keeps every class of the dataset is the same as none; such a run had been `NOT_COMPARABLE` with a baseline of every class. Scaling runs whose dataset YAMLs name different numbers of classes are `incomparable_runs`. `data_profile` gives the number of label files with a class id that the dataset YAML does not name as `unnamed_class_labels`.
- When lock files or requirement files of different kinds name different versions of the evaluator, none is taken from them. The first kind of file had decided, so a stale `uv.lock` beside a newer `poetry.lock` set the version, and with it the split a run was taken as validated on. The reason for the unknown version names the files and their versions. The version installed in a project virtualenv must agree with the lock files too: a `uv.lock` at 8.3.40 had been believed beside an installed 8.4.226. With several virtualenvs, each of them must. One version written in two ways (`8.4.0`, `8.4.0.0`) is one in every comparison.
- Detectron2 `0.6` is read from a pinned requirement, a lock file or installed metadata as `0.6.0`, and a nightly `0.6.dev240101` as `0.6.0.dev240101`. An installed version that cannot be read as an exact one leaves the version unknown; it had been passed over. A version needed three numbers, so the version of that release was always unknown and its comparisons `PARTIAL`. A version of two numbers in `inspector.yaml` or `evaluations.json` is still refused, since `8.4` may be short for 8.4.226, and the error now says how to write it.
- When the record of the analyzed run or of the baseline does not say which images it was evaluated on, the advice on a comparison that was not made is about that record. It had said to measure the baseline again, which would not have helped. For label files with class ids that the dataset YAML does not name, `malformed_labels` gives their number and says to train again after correcting them.
- The limit for a decline between data scales is no longer cut off when many scales are compared at one degree of freedom. With 190 pairs it was 10.05pp instead of 12.16pp.
- A gap, a drop between scales and the limits beside them are recorded in the JSON with enough decimals for their verdict. A decline had been recorded as a drop of 0.5607pp against a limit of 0.5607pp, and a small gap shown as "+0.0pp (improved)".
- `validation_split_changed` no longer says that a run's accuracy was computed on the recorded split, or to train again, when the run may have been validated on part of that split (`fraction` in args.yaml). It says to check which images were evaluated.
- RMSE − MAE without the largest errors is shown however small it is, unless it may have closed. A remaining gap of 5e-07 had been shown as 0.
- Two limits on one metric each get a column in the deployment table. The rows had one cell more than the header.
- A deployment constraint compares the value and the limit as the decimals they were written as. An accuracy of 40.3 with `raw_scale` `percent` had failed a minimum of 0.403.
- When `requirements*.txt` or a lock file names several versions of the evaluator, as conditional pins do, none is taken from it. The first line had been used, so the order of the lines decided the evaluator version, and with it the split a run was taken as validated on.
- Scaling runs whose args.yaml and results.csv disagree on the box type (`val/angle_loss` under `task: detect`) are `incomparable_runs` in every saturation estimate, and such an analyzed run is neither placed on the saturation bar nor said to have reached a target. Only the saturation-point ranking had checked it.
- Which of two setups tied for the best saturation-point value comes first in the file or the alphabet no longer decides whether the order is established.
- The split-change warning no longer tells the reader to train again on the current val split when the run was validated on another split.
- A dataset YAML that names its validation split `validation`, or gives `nc` without `names`, is found without being named by the run, as it already was read when named.
- A label file that mixes box and polygon lines counts as malformed. Ultralytics drops its image, and the profile had counted it as valid.
- Numbers shown beside the limit they were compared with carry enough digits to lead to the same verdict. A gap of 0.640pp beyond a seed spread of 0.639pp had been printed as "+0.6pp, beyond ±0.64pp", and an RMSE − MAE above `relation_gap` as 0.
- The descriptions in `scaling-runs.schema.json` matched features and a decline rule that no longer exist.
- A run directory or run file that may not be read is no longer skipped without notice while an older run is called the most recently modified one. `framework.unreadable_paths` and a `run_search_incomplete` warning name it, unless the run was chosen with `--run` or `run`. A dataset YAML that may not be read is named as the reason the data profile is missing, and another dataset in the project is not profiled in its place.
- An `args.yaml` that cannot be read is named as the reason the run's task and training device are unknown. The report had said that it names none.
- `--output` refuses a path into the project that is spelled in another case. On macOS, `casedir/report.json` was written into the project `CaseDir`.
- An `--output` that cannot be written no longer ends in a Python traceback that loses the finished report. The report is printed, then the reason, with exit code 2. A write that fails halfway, as on a full disk, leaves an earlier report as it was.
- A name holding half of a character pair, as a text cut inside an emoji leaves it, or a file name that is not UTF-8 no longer ends the report in a Python traceback.
- A `|` in a file name or device label no longer splits a cell of the Markdown tables, which had put values under the wrong headings.
- The saturation bar refers to the Data Saturation section by its name; it had said "Data Scaling".
- Line breaks and other control characters in class, file and other names are written out (`\n`) in the Markdown report. A class name with line breaks could add its own headings and text to the report.
- `record_evaluation.py --split-path` leaves out `.DS_Store`, `Thumbs.db` and `desktop.ini`. Opening the folder in Finder changed `split_hash` and could make a comparison `NOT_COMPARABLE`. A hash recorded with such a file in the folder no longer matches; record the evaluation again.
- A YAML file with a tagged or date value that cannot be built, such as `!!int ""` or `2026-13-45`, is reported as not valid YAML. It had ended in a Python traceback or repeated the value.
- Package versions are also read from a Windows virtual environment (`.venv/Lib/site-packages`). Without a lockfile the evaluator version was unknown there, so baseline comparisons stayed `PARTIAL`.
- An `inspector.yaml`, `evaluations.json` or `scaling_runs.yaml` whose status cannot be read, as without permission on the project directory or in a sandbox, stops the report with the reason (exit code 2). It had ended in a Python traceback. An `evaluations.json` whose content cannot be read is no longer called invalid JSON.
- Files and directories without read permission no longer end the report in a Python traceback. An image of a YOLO dataset counts as `unreadable_images`; a split's image directory or list, the COCO image directory, `--run`, `--project` and the files given to `record_evaluation.py` are named as what could not be read. Labels in a directory that may not be read are `unreadable_labels`: they had been reported as missing labels, with a split hash computed as if there were none.
- `record_evaluation.py --split-path` refuses a directory with a part that cannot be read. A subdirectory that could not be listed had been left out of `split_hash` without notice.
- Documentation matches the current behavior: `SECURITY.md` names 0.13.x as the supported version (it had said 0.2.x), the README shows `data_sufficiency` as a bound, the troubleshooting guide covers unreadable files and D* bounds, and the PRD no longer lists per-class recall, near-duplicate checks, or an expected effect as reported.
- The label of an image that is a symlink inside the project is found beside the link, as Ultralytics finds it. The report had counted no labels for such datasets, and their split hash left the labels out, so a baseline was compared as `SAME_CONDITIONS` after every val label had changed. The split hash of a dataset with linked images therefore changes: record it again under `training_runs` and in baselines. Other datasets keep theirs.
- Images and labels that a YOLO dataset points to and that cannot be read (missing, outside the project, or protected) are no longer left out silently. `data_profile` counts them as `unreadable_images` and `unreadable_labels` with an `unreadable_files` warning, their split has no hash, and a scaling run with such train images is `unreadable_run`; runs on up to 200 images had been read as up to 100.
- YOLO datasets are read as Ultralytics reads them: avif, heic, heif, jp2 and pfm images and linked directories count, `validation` is read as `val` (a leak into it went unreported), a leading `../` is dropped from a path that does not exist (Roboflow exports), one image file can be a split, `nc` without `names` numbers the classes, and a repeated label line counts once. Two YOLO classes that share a name are told apart as `name (id N)`. On 300 random datasets every count equals Ultralytics 8.4.226's (real cases, section 24).
- A Detectron2 or MMDetection log that ends inside a line keeps the evaluations before it, with a `log_cut_off` warning. The cut-off line had made every metric `UNKNOWN`.
- A version whose major, minor or patch number has more than 18 digits is not read as an exact version. One of over 4,300 digits stopped the report.
- A regression record's floating-point error no longer depends on whether one number fits a float32: the evidence is read at 10⁻⁹ and only when it cannot all hold there at 10⁻⁵, so changing units by a power of ten no longer changes `metric_relation` (16 errors of 22 and 12 gave a cause in one unit and none in another). When the error sums leave RMSE − MAE on both sides of `relation_gap`, the rule is `not_applied` instead of falling back to the coarser recorded values.
- The deployment rankings compare only setups of one box type: the measured ranking needs every accuracy record to declare the same `box_type` or none to, and the saturation-point ranking needs one known box type over all of a setup's scaling runs, the same as its accuracy record's and in every setup; it had been read from the first run listed.
- A run whose args.yaml task and results.csv columns point to different box types (detect with `val/angle_loss`) has an unknown box type, so its accuracy comparison is `PARTIAL`. With several baselines for a metric, the closest one is used whatever their order, and two that both match every condition give `PARTIAL`.
- Regression ranges (the variance, RMSE − MAE with and without the largest errors, the share of the squared error) hold every value the evidence allows: with 2,000 samples the variance range had left out the true value.
- `validation_split_changed` is raised only when the run trained on the profiled dataset.
- A results.csv that cannot be read, or holds a field over Python's CSV limit, gives `UNKNOWN` with that reason instead of stopping the report.
- COCO category ids that share a name are counted and hashed as separate classes (`name (id N)`), and `class_absent` counts each class once with the splits that lack it.
- A record with a whole number written as a JSON integer (such as `"max": 12`) stopped the regression evidence on Python 3.10 and 3.11, which have no `int.is_integer`.
- Sums computed in float32 that end in a whole number (25,000,016 for 25,000,019) were read with float64 precision and called `inconsistent_evidence`; any value that survives narrowing to float32 now carries float32 error. The property tests now accumulate the sums in float32.
- The gaps shown after removing the largest errors were computed in floats after the sums, so [10⁸, 1×19] showed 0.0256 where the gap left is 0 and [10⁸, 1, 0×18] showed 0 where it is 0.177. They are now taken from exact totals.
- A regression record whose RMSE, MAE, and quantiles are all 0, with no sums or listed errors, was `inconsistent_evidence`; it is `insufficient_evidence`, since nothing bounds the errors.
- A scaling run whose args.yaml names a task without box metrics (classify, semantic, depth, or one Ultralytics does not define) was placed on the saturation curve; it is now `unreadable_run`.
- Label values that are not finite (`nan`, `inf`) were counted as valid; such a line is now malformed.
- A duplicate between val and test alongside one between train and val was described as possibly inflating test scores through training. Each set of splits is now judged on its own, and when the run's recorded validation split differs from the current one, the cause says whether the duplicates affected its scores is unknown.
- The guide no longer says the metrics table's best epoch is the one in best.pt.
- Segment and obb labels are read by the bounding box of their points, as Ultralytics reads them. A dota8 label file with a corner just outside the image was counted as malformed, and its instances were dropped from the class counts: 18 of 133 counted, and `empty_class` named ship with 105 instances. Box lines need exactly 4 values (a line with a fifth was valid), and the lines of a dataset that declares `kpt_shape` need its keypoint values, none negative, with keypoint coordinates within [0, 1], as Ultralytics checks them; a `kpt_shape` that is not [keypoints, 2 or 3] is refused.
- The overfitting rule and the lowest validation loss sum every `val/*_loss` and `train/*_loss` column the run logged. They read only box, cls, and dfl, which left out the segment, pose, and obb terms, and found no loss at all in a run that logs `l1_loss` in place of `dfl_loss`.
- Regression evidence: with exact sums, or every error listed, that agree with the recorded RMSE and MAE, `relation_gap` is judged on the RMSE and MAE they give, and the variance comes from them; recorded RMSE 2.7 against an exact 2.683 had turned a gap of 2.08 into an observed one, and RMSE 1 with MAE 1.05 gave a negative variance.
- Regression evidence reads each recorded value as accurate to half a unit in its last digit or to its floating-point error (10⁻⁹ of it, 10⁻⁵ for a float32), whichever is larger, and the sums as accurate to their floating-point error; a zero is read as rounded like the coarsest nonzero value beside it. Sums added up in floats had made every record that listed all its errors `inconsistent_evidence`, and RMSE and MAE computed in float32, or rounded to 0, could do the same. Only listing every error makes the totals a single point, so a count at exactly half the gap given only by the sums is now held. `relation_gap` is judged over every total the sums or listed errors allow, and by the recorded values when they fall on both sides. Values are shifted by a power of ten, so errors near 10³⁰⁰ no longer stop the report.
- A largest listed error within the rounding of a recorded `max` (3.2345 against 3.23) is no longer refused as above it, which stopped the report.
- An Ultralytics project that names `coco` no longer compares its YOLO run's recorded split hash with the COCO val split, which raised `validation_split_changed` saying the val images had been edited.
- Regression evidence is computed exactly on the decimals as written (12 significant digits): a gap left at exactly half is halved in any unit, and a gap that barely shrinks is not; a tolerance of 10⁻⁹ × RMSE, briefly used, had turned [10001×10, 10000×10] from k* 9 into k* 1. `relation_gap`, `train_val_gap` and `degradation_tolerance` are compared as decimals, so a difference equal to the threshold is not above it in any unit (0.1 − 0.01 > 0.09 in floats).
- Regression evidence: the errors not listed are bounded rank by rank by the quantiles and the smallest listed error, and the totals must fit them and each other, with or without a top list. The halving count is decided over every total that fits by an exact search of the edges of that region, and what the region does not fix (the gap left for each k, the variance, the share of the squared error) is shown as a range. So sums with Q > S² are `inconsistent_evidence` without a top list too, a p50 the errors left cannot have is caught, [4, 3] with its top error listed settles k* 1, and [47, 1.5×6, 0×13] no longer shows a gap of 0 left; an `abs_error` `count` written as 20.0 no longer stops the report. Tests check these properties on random errors against an independent Decimal computation.
- A COCO dataset named in inspector.yaml is profiled in an Ultralytics project too, and a YOLO dataset elsewhere in the project is not read: an unreadable YOLO image stopped the report, and an unrelated `results.csv` replaced the COCO profile and its duplicate check. Such a project reads no YOLO dataset YAML. A duplicate or shared session found in a dataset the analyzed run is not known to have trained on no longer says the model has seen those images: leakage findings name their `splits` and `run_dataset`, and a leak between val and test says the two are not independent instead of blaming training.
- A project with `coco` in inspector.yaml but no training run file yet now profiles that COCO dataset. It took the Ultralytics path, which ignored `coco`, and reported no data profile and no cross-split duplicates (found on the full COCO 2017 train and val images).
- The next steps for a regression `metric_relation` follow `cause_status`: a `not_supported` verdict asks for nothing more and counts as diagnosed like `supported`, also when the gap is not observed; `insufficient_evidence` asks for the exact sums or more errors (never more than the 20 a record can list); and `inconsistent_evidence` asks to check where the metrics came from. Before, any result without a cause asked for `abs_error` evidence, even with every error listed.
- The saturation section lists runs whose metric is blank after some epoch (`blank_tail_runs`) and says it judges them up to their last value, while the Training section calls them incomplete; this is shown also when D* is UNKNOWN.
- `not_converged` no longer says the best was not regained, and `below_best_epoch` no longer blames an early schedule, when a later epoch came back within `delta` of the best; the fact names that epoch. Early peaks in the saturation estimate need values after the first window: a run whose later epochs are blank is not listed.
- A classification run is not read as a point on a detection saturation curve, and its unavailable sections no longer ask for a detection dataset YAML or an mAP column.
- An Ultralytics run with `task: classify` is reported as a classification run: box mAP, convergence, the training bar, and the data profile give that as their reason instead of a missing `metrics/mAP50-95(B)` column or a missing dataset YAML (real cases, section 10).
- `overfitting_suspected` no longer follows the convergence `window` and `delta`: it always uses the 10 epochs and 0.002 it was validated with, and records both in `overfitting_evidence`. A drop of exactly `delta` no longer counts through floating-point error, and a missing loss value only blocks the flag when it falls inside one of the two compared spans.
- The `overfitting_suspected` and `below_best_epoch` checks no longer call best.pt the metric's best epoch: best.pt follows Ultralytics' fitness, which can peak at another epoch.
- COCO `val_split_hash` is also empty when a val image id repeats: one file stood in for both entries.
- Regression evidence no longer stops the report with rounded RMSE and MAE, no longer reports a share of the squared error above 100% or a gap for a rest that cannot exist (S²/m ≤ Q ≤ S² is checked), and treats floating-point error as zero rather than as coarse input.
- Convergence: `max_improvement`, `window_rise`, and the drop checked by `below_best_epoch` are rounded to 6 decimals before they are compared with `delta`, so a change of exactly `delta` no longer counts.
- `overfitting_suspected` is evaluated even when there are too few epochs for the convergence `window` (convergence `UNKNOWN`); a `window` of 100 on a 100-epoch run had hidden it.
- Early peaks in the saturation estimate count an epoch within `delta` of the best after the first window as reaching it again; a flat curve, or one that returns to its best, was listed before. Runs whose args.yaml shows no loaded weights (`model` a .yaml without a weights path) are listed in `from_scratch_runs`, and their early peak is explained by the schedule, not by starting weights. `below_best_epoch` names loaded starting weights only when the run loaded some.
- Markdown from older reports renders again: reports from 0.2.0 lacked the evaluations and progress sections.
- `docs/validation/real-cases.md`: the yolo11s decline is within the 0.5pp default tolerance (0.39pp), not passed by the seed spread; the earlier `overfitting_suspected` also fired once after the peak (epoch 74, seed 1); the diabetes count of 16 is above the current normal benchmark (5.23 against 4.20); epoch 1 is no longer called the pretrained start, since no epoch-0 evaluation was recorded.
- COCO `val_split_hash` is empty when a val image file is missing, instead of a hash that would not identify the images; a missing file could otherwise raise `validation_split_changed` against a hash recorded with the images present.
- `docs/validation/real-cases.md`, section 7: the train-split falls after mosaic closes now match the records (3.15, 3.09, and 2.95pp; the 200-image run fell at the last checkpoint, not at the one after epoch 91).

## [0.13.0] - 2026-12-09

### Changed

- `overfitting_suspected` now compares the last convergence `window` with the `window` epochs centred on the best epoch: it fires when the median primary metric is lower by more than `delta`, the median validation loss is higher, and the median training loss is lower, once the best epoch is past the first window and at least a window before the last. The previous rule, validation loss rising for 10 epochs in a row, never fired at the end of a real run. The medians are reported as `overfitting_evidence` in the convergence conditions, and the warning states them.

### Added

- Real cases (`docs/validation/real-cases.md`): a regression on UCI Auto MPG whose RMSE − MAE gap the largest errors explain (section 5), the COCO checks on official val2017 annotations (section 6), and runs that overfit after a mid-training peak, with the new `overfitting_suspected` rule chosen on 18 runs and validated on 6 more under a decision rule written before training (section 7).

## [0.12.0] - 2026-12-08

### Added

- Ultralytics report: a `below_best_epoch` warning when the last epoch ends more than the convergence `delta` below the best. It gives both values and the epoch of the lowest validation loss, and says that the metrics table reports the best epoch. The training bar also shows the last epoch when it is below the best (`progress.training.last`).
- Real cases (`docs/validation/real-cases.md`, section 4): four 200-image VOC runs that end below their best, 102 train and val evaluation records, and a VOC crop classifier with confusion matrices.

### Changed

- The report `schema_version` is now `0.12.0` for `progress.training.last`. 0.11.0 and earlier reports still validate.
- `not_converged`: when the window only rose again below an earlier best, the first possible cause says so instead of "too few epochs".
- The marketplace entry installs the plugin from its release tag (`source.ref: vX.Y.Z`) instead of the latest commit on `main`. A new install used to get unreleased changes under the previous version number.

### Fixed

- `train_val_gap` pairs each train record only with val records of the same model version and checkpoint. It used to pair every train record with every val record of the model, so a run evaluated at several checkpoints got a `not_applied` result for every other checkpoint and seed. A metric without a declared threshold is now reported once.
- README: Detectron2 and MMDetection datasets are profiled when `coco` in `inspector.yaml` names them; the data profile is not always `UNKNOWN`.

## [0.11.0] - 2026-12-08

### Changed

- The report `schema_version` is now `0.11.0`. 0.10.0 and earlier reports still validate.
- A project with no training run file, such as one with only `evaluations.json`, has `framework.name: null` and the Framework line "none detected", instead of Ultralytics YOLO.
- The data saturation section's `data_status` is `unknown` when a bound of the saturation size interval lies outside the supported range on the data's side, instead of `within_interval`.
- `metric_relation` on mAP50 vs mAP50-95 says that most of the AP fall lies between two thresholds only when more than half of it does. Otherwise it names the largest fall between adjacent thresholds.

### Fixed

- `record_evaluation.py --split-path`: images in a linked class directory are included in the split hash. A link back to a parent directory is entered once.
- Classification evidence: a `macro_f1` that counts classes without samples as an evaluator does (a never-seen confusion-matrix label as F1 0, or a listed class without samples left out) agrees with the evidence instead of being reported as a mismatch.
- Regression evidence: when the largest errors list every sample, an RMSE or MAE they do not give is a mismatch, and no cause is given.
- `scripts/check_install.py` expects no framework for the `evaluations.json` examples.

## [0.10.1] - 2026-12-08

### Added

- Runnable examples made from real logs: `examples/ultralytics` (a VOC `results.csv` and `args.yaml`), `examples/detectron2`, and `examples/mmdetection`, each giving a measured `box_map50_95`.
- `scripts/check_install.py` runs a skill, such as an installed copy, on every bundled example as SKILL.md runs it, and checks each report against the schema, the expected framework and metrics, and that no example file changed.
- A CI `install` job runs that check on Linux, macOS, and Windows with only the runtime requirements installed, on a copy laid out as the plugin cache holds it.
- [docs/validation/install.md](docs/validation/install.md) records the install check on macOS and on an NVIDIA host (Ubuntu, RTX 5060 Ti), where the GPU metrics matched `nvidia-smi` idle and under load, and gives the procedure for recording another host.

### Fixed

- On a host where `nvidia-smi` answers, `--gpu-interval 0` gave a report that failed schema validation (exit 3). The report schema now accepts a sample interval of 0.

## [0.10.0] - 2026-12-08

### Added

- COCO dataset checks for Detectron2 and MMDetection projects. Name each split's annotation JSON and image directory under `coco` in `inspector.yaml`; Python dataset registrations are never read.
  - The Data Profile shows, per split, images, annotated and background images, instances, crowd instances, and instances per class, with a `val_split_hash` over each val image's file name, bytes, and annotations.
  - Checks: `missing_image_file`, `orphan_annotation`, `unknown_category`, `duplicate_id`, `invalid_box`, `category_mismatch` (ERROR), and `box_out_of_bounds`, `class_absent` (WARNING). They go to `data_profile.checks` and are reported as observations.
  - Identical images and session overlap across splits are checked as for YOLO datasets.
  - A box coordinate or image size too large to convert to a number is an invalid box or skips the bounds check, instead of stopping the analysis.
  - A split whose annotation file has no `annotations` list, such as an unlabeled test split, has `annotations_provided: false` and unknown (`null`) annotation counts, and is not checked for absent classes. An unreadable annotation or image file gives a `null` data profile with a reason instead of stopping the report.
- Diagnostic evidence on evaluation records. Add `evidence` to a record in `evaluations.json` with breakdowns from the same evaluation, and `metric_relation` gives the cause of an observed gap:
  - `per_class` (F1 and sample count per class) or `confusion_matrix` for top-1 vs macro-F1: whether low-F1 classes are small, or some classes absorb predictions for others, with the lowest-F1 classes and the most confused pairs.
  - `ap_by_iou` for mAP50 vs mAP50-95: the largest fall in AP between IoU thresholds.
  - `abs_error` (count, quantiles, largest errors) for RMSE vs MAE: whether the largest errors explain the gap, from RMSE − MAE recomputed without them. Quantiles alone give no cause. RMSE and MAE must agree with the quantiles, and zero error gives no cause instead of stopping the report.
  - AP that does not fall gives no cause, and a fall between two thresholds with no AP given between them is not placed.

  Evidence that does not agree with the recorded metrics gives no cause. A cause raises the metric's support level to `diagnose`. `record_evaluation.py --evidence FILE` attaches evidence. See "Diagnostic evidence" in `references/configuration.md`.
- Report evaluation records list their `evidence`, and diagnostic results carry `evidence` and `cause`.
- `data_profile.format` is `yolo` or `coco`. The report `schema_version` is now `0.10.0`; 0.9.0 and earlier reports still validate.

### Changed

- The data saturation warning lists a run as possibly unconverged when its best epoch is its last, or when the training convergence verdict (window and delta, PRD §6.6) is not met. On the real VOC scaling runs, the first test alone missed 4 of the 10 runs that were still rising.
- `performance_degradation` names a temporary dip that later evaluations may recover from as its first possible cause, and its check asks first whether training had finished.

### Validation

- The diagnostic rules were checked on real cases: 9 published Detectron2 and MMDetection logs and the 10 VOC scaling runs, with every verdict compared with an independent implementation of the rules and with the evaluations that came after it in the real log. See `docs/validation/real-cases.md`.

### Fixed

- `--run` or `run` naming a directory: a run file in it that resolves outside the project or to a protected file is refused before it is read. Before, its first line was read to detect the framework.
- `record_evaluation.py`: `--split-path` directories with the same name, such as `batch_01/images` and `batch_02/images`, no longer give the same split hash when their files are swapped. Paths are now relative to the deepest directory holding every given path, and a file reached through two given paths counts once. The hash of a single path is unchanged.
- `train_val_gap`: a checkpoint known only by name now also needs a step on both records. Before, two evaluations of `best.pt` without a step were taken as the same checkpoint.
- Data saturation: when the analyzed run is beyond a lower bound on the saturation point, the images still needed are reported as unknown (`{"at_least": 0}`, shown as "≥ 0 (unknown)") instead of "more than 0".
- `record_evaluation.py`: split-path files are named as reached, without resolving symbolic links, so moving a linked image to another class directory changes the split hash.

## [0.9.0] - 2026-12-07

### Added

- Detectron2 and MMDetection logs now give every evaluation line as a record, not only the last, so the diagnostic rules can read a log as a series. Earlier evaluations are `{framework}-line-<n>`; the last is still `{framework}-final`. A log with more than 500 evaluations keeps its last 500. The Markdown shows earlier evaluations in one table.
- `scripts/record_evaluation.py` prints one `evaluations.json` record with its evidence, to run right after an evaluation:
  - the evaluation set's hash, from files and directories or from a YOLO dataset YAML (the same hash as the report's `val_split_hash`)
  - the checkpoint's sha256
  - the exact evaluator version, from the command line, the running Python's installed packages, or a lockfile
  - the conditions and metric values, checked as `evaluations.json` checks them

  It writes nothing into the project and never reads or runs a Python config. See "Recording an evaluation" in `references/configuration.md`.
- Choose the analyzed run with `run` in `inspector.yaml` or `--run`, instead of moving or deleting newer run files. Either one accepts a `results.csv`, a Detectron2 `metrics.json`, an MMDetection `vis_data/scalars.json`, or the directory holding one, relative to the project root; `--run` takes precedence. An unusable choice is refused (exit code 2), never replaced by the newest run.
- The report's `framework.selected_by` says how the run was chosen: `command_line`, `inspector_yaml`, `newest_modified`, or `none`. The Markdown Framework line says it too. The report `schema_version` is now `0.9.0`; 0.8.0 and earlier reports still validate.

### Changed

- The "multiple runs" observation appears only when the newest of several runs was chosen for you, and suggests `run` or `--run` instead of moving or removing older runs.

### Fixed

- Diagnostic rules no longer take missing values as equal. A series needs a `training_run`, and records not read from one log file also need the exact evaluator version, the `split_hash`, and the metric's required conditions. Before, records without these were grouped into one series.
- `train_val_gap`: a checkpoint known only by name now needs the same `training_run` on both records, and the metric's required conditions must be recorded.
- `metric_relation` reads only the last step of a series, so a log's earlier evaluations do not each produce a result.
- A metric with a declared threshold whose records have no step now says so, instead of giving no result.
- `performance_degradation` says the last value is the best of the series instead of "0.0pp worse". The Markdown no longer prints an empty "next level needs" line.

## [0.8.0] - 2026-12-07

### Added

- Diagnostic rules for evaluation records (PRD §10.12). Declare thresholds per metric under `diagnostics` in `evaluations.json`, in the metric's own unit; there are no defaults, and the YOLO convergence defaults are not reused. Every rule follows the metric's direction.
  - `performance_degradation`: the last value of a series is worse than its best by more than `degradation_tolerance`.
  - `still_improving`: the metric still improved by more than `delta` in the last `window` of steps, in the declared step unit.
  - `train_val_gap`: train beats val by more than `train_val_gap`. It applies only to records of the same checkpoint, step, evaluator version, dataset, and conditions.
  - `metric_relation`: top-1 vs macro-F1, mAP50 vs mAP50-95, and RMSE vs MAE. These give the fact and a way to check it, with no cause.

  Results are in the evaluations section's new `diagnostics` list, with a reason and the needed input when a rule is not applied. Observed rules are also reported as observations. Metrics that a rule read reach the new support level `diagnose`. The report `schema_version` is now `0.8.0`; 0.7.0 and earlier reports still validate.

## [0.7.1] - 2026-12-07

### Fixed

- Environment best: every condition a measurement declares, other than `device`, `batch_size`, and `includes_pre_post`, must now be declared with the same value by the accuracy record. Before, an INT8 latency could be paired with an accuracy whose precision was not stated. The deployment example's accuracy records now declare `precision: "int8"`.
- Latency and throughput now also require `input_size`, as PRD §6.3 does for throughput. A comparison without it is `PARTIAL`.
- Saturation bar: when the current run's data size is outside the curve's supported range, the curve value, the below-the-curve check, and the doubling gain are no longer read from the curve there. The Markdown says so, and the report schema now allows `curve_at_observed` to be null while the current run is shown.
- `evaluations.json` may now hold only baselines, so they can be compared with the record read from a Detectron2 or MMDetection log. Before, the file was rejected.
- The Detectron2 and MMDetection adapter no longer stops the report on an integer too large for a float; the value is `UNKNOWN`.
- `evaluations.json` values whose magnitude is above 1e12 are refused, so a gap between two finite values can no longer come out as infinity.

## [0.7.0] - 2026-12-07

### Added

- Detectron2 and MMDetection 3.x training logs. The skill reads `bbox/AP` and `bbox/AP50` from Detectron2's `metrics.json` (0–100 scale) and `coco/bbox_mAP` and `coco/bbox_mAP_50` from MMDetection's `vis_data/scalars.json` (0–1 scale). It uses the last evaluation and keeps the raw value and scale. The adapter was checked against values read by hand from published model-zoo logs; trimmed copies with their source and sha256 are in `tests/fixtures/frameworks/`. The last evaluation is also added to the Evaluations section as `detectron2-final` or `mmdetection-final`, so it can be compared with a baseline in `evaluations.json`. Python config files are never read.
- Framework detection. The framework of the most recently modified run file (`results.csv`, `metrics.json`, or `vis_data/scalars.json`) is analyzed, and only its metrics and the GPU metrics are listed. The report's new `framework` section and a "Framework" line in Markdown name it, its log, and how many run files of each framework were found. The report `schema_version` is now `0.7.0`; 0.6.0 and earlier reports still validate.

## [0.6.0] - 2026-12-07

### Fixed

- Environment best: a measurement now counts for a setup only if its record describes the same setup as the accuracy record (model id and version, the accuracy metric's required conditions, and any other condition both records declare, except `device` and `batch_size`), and declares the constraint metric's required conditions. Before, a setup could combine one model's accuracy with another model's latency.
- Latency and throughput now require `includes_pre_post`, as PRD §6.3 already did for throughput baselines. A comparison without it is `PARTIAL`, not same-condition.
- Saturation: the curve is no longer read below the smallest observed scale. A small `D*` could give a negative saturation-point accuracy, or stop the report with a division by zero. The `D*` interval, "images to the saturation point", and the data status now treat values outside the supported range as bounds (`> N`, `< N`) instead of counts. A setup whose `D*` is outside that range is left out of the saturation-point ranking.
- `evaluations.json` and YAML inputs refuse numbers that overflow to infinity, such as `1e999`, which used to pass as measured values.

### Changed

- **Breaking (report schema 0.6.0):** every entry in `metrics` now carries `definition` (kind, unit, direction, aggregation, required conditions), `raw_value`, and `raw_scale`. Values, statuses, comparability, and reasons are unchanged; every golden report was checked field by field. The accuracy metrics declare `raw_scale: "fraction"`, and GPU activity keeps the `nvidia-smi` percent reading. Reports at 0.5.0 and earlier still validate.
- The YOLO analysis now sits behind an Ultralytics adapter. The common engine (evaluations, comparisons, saturation fit and bar, environment best, report assembly) has no framework names and imports no adapter, which a test enforces. Metric definitions and task default metrics moved to a task-rules module, and detection observations to a detection-rules module. The repository layout is in `CONTRIBUTING.md`.
- A saturation estimate requested for a metric that is not a validated ratio accuracy metric, such as `rmse`, is now `UNKNOWN` (`unsupported_metric`) with the reason, instead of an invalid `scaling_runs.yaml`.

## [0.5.0] - 2026-12-06

### Added

- Environment best: an optional `deployment` section in `evaluations.json` lists setups (model, input size, precision and so on), a deployment device, and constraints such as `latency_p95` and `peak_memory`. Each constraint passes, fails, or is `unmeasured`. Only values measured on that device count, and `unmeasured` is never a pass. Setups that meet every constraint are ranked by measured accuracy, with the difference from the best in the metric's unit. A separate saturation-point ranking, with intervals and an "order not established" flag when they overlap, appears only when every eligible setup has its own `scaling_runs` estimate. The two rankings are never merged, and the report says "best among measured setups". Results are in the report's new `environment_best` section and a Markdown Environment Best section. An example is in `examples/deployment/`. The report `schema_version` is now `0.5.0`; earlier reports still validate.
- Standard metric `peak_memory` (GiB, lower is better).

## [0.4.0] - 2026-12-06

### Added

- Saturation bar: the report's new `progress.saturation` section and a Saturation Bar section in Markdown show the current measurement (█), the saturation point (│), and the asymptote A∞ (┊) on one axis. Accuracy and data size are shown as separate judgments. The accuracy gap (`saturation point − current`, in pp) keeps its sign even past the saturation size. The data line compares the current training-set size with D* and its interval. The current run is shown only when its training conditions, recorded split hash, and evaluator version match the scaling runs. The title names the metric, model, input size, and epsilon. The report `schema_version` is now `0.4.0`; 0.3.0 and 0.2.0 reports still validate.
- Effect of more data: the gain from doubling the current data, the images needed to reach the saturation point, and the images needed to reach `target_value`, each with a bootstrap interval. Values beyond `max_extrapolation` are shown as `> N`. A target is classified against the A∞ interval as below it, inside it, or above it, and is never called unreachable.
- `below_scaling_curve` observation when the current run scores below the curve's prediction interval at its data size.
- Decline detection: when a larger data scale's mean accuracy drops below a smaller scale's best mean by more than `decline_tolerance` (default 0.005), or by more than twice the spread between repeats when every scale has repeats, the curve is not fitted. The result is `UNKNOWN` (`non_monotonic_scaling`) with a `data_scale_decline` observation.

### Changed

- The Data Saturation section no longer says whether the fitted asymptote reaches the target from the point estimate alone; the Saturation Bar shows the target against the A∞ interval instead. Steadily falling accuracy across scales, which used to be `unstable_fit`, is now `non_monotonic_scaling`.

## [0.3.0] - 2026-12-06

### Added

- `TROUBLESHOOTING.md` for installation problems, error messages, and common report questions, and `SECURITY.md` with private vulnerability reporting.
- Release tooling: `VERSION`, `scripts/release.sh`, reviewed release notes under `docs/releases/`, and a tag-triggered workflow that verifies the tag and publishes the GitHub Release from those notes.
- Training progress bar: the report's new `progress.training` section and a Training Progress section in Markdown show the primary metric from the first logged epoch to the best epoch, with the gain in pp, the convergence result, and whether the best epoch is the last. The report `schema_version` is now `0.3.0`; the section is an addition, so 0.2.0 reports still validate.
- `evaluations.json`: evaluation records for any detection, classification, or regression model, with no YOLO files needed. Each record holds one evaluation at one point in time, with its model, split, split hash, evaluator, conditions, metrics, and source. Standard metrics (`top1_accuracy`, `macro_f1`, `rmse`, `mae`, latency, throughput, and the box mAPs) have fixed definitions, and `custom.` metrics need a full definition. Values declared on a 0–100 scale are converted to [0, 1] and the raw value is kept. A gap to a baseline (`current − baseline` in the metric's unit) is shown only when the evaluator package and exact version, split hash, and conditions match; `direction` marks the change as improved or worsened without flipping the sign. Results are in the report's new `evaluations` section and a Markdown Evaluations section, with each metric's support level and the input that would raise it. Classification and regression examples are in `examples/`. The section is an addition, so 0.2.0 reports still validate.
- Analysis host details on macOS (CPU or Apple chip name, RAM, thread and core counts via `sysctl`) and Windows (processor name and RAM from the registry and an operating system API). CI now also runs on macOS and Windows.

### Fixed

- Allowlisted commands such as `nvidia-smi` were run by name, so a binary inside the analyzed project (for example in an activated project virtualenv), in the current directory, or on a relative `PATH` entry could be executed in place of the system tool. Commands now run by an absolute path found on `PATH`, and executables that resolve inside the project or the current directory, or that are reached through such a `PATH` entry, are skipped.
- A `PATH` directory the user could not read, listed before the real tool, raised `PermissionError` while looking for the executable and stopped the whole inspection. Entries that cannot be inspected are now skipped; if no usable executable is found, only the affected hardware details are `UNKNOWN`.
- An accuracy value outside [0, 1] in `results.csv`, such as a negative first-epoch mAP, made the report fail schema validation and exit with code 3. Such a run is now refused: its accuracy, convergence, and training bar are `UNKNOWN` with the column and epoch, and a scaling run with such values is `unreadable_run`.
- On consoles with a legacy encoding, such as cp1252 on Windows, printing a report with non-ASCII class names crashed. Reports are now printed and written as UTF-8.
- A schema error for an object missing several required properties was printed once per missing property. It is now printed once.
- The analysis host's CPU and OS version no longer fall back to values read outside the allowlisted sources.

## [0.2.4] - 2026-12-06

### Fixed

- The `validation_split_changed` guidance suggested re-running validation and updating the run's split hash. A standalone validation does not update the run's `results.csv`, so that would attach the old accuracy to the new split and compare it with the new split's baselines. It now says to train a new run and record its hash, and to keep the old run's hash.
- The personal-skill instructions now create `~/.claude/skills` before copying. Without it, `cp -R` copied the skill's files directly into `~/.claude/skills`, with no `performance-is-errthing` folder.
- jsonschema older than 4.18 installed alongside a separate `referencing` package passed the dependency check and then crashed. The check now tests the validator's `registry` support directly.

## [0.2.3] - 2026-12-06

### Added

- `validation_split_changed` warning: the validation split hash recorded for the analyzed run under `training_runs` differs from the current validation split, so the reported accuracy and gaps describe the recorded split, not the current one.

## [0.2.2] - 2026-12-06

### Fixed

- With jsonschema older than 4.18 (for example Ubuntu 24.04's `python3-jsonschema`), the analysis crashed with a traceback. It now exits with a one-line message asking for `jsonschema>=4.18`, and the installation instructions state that minimum.

## [0.2.1] - 2026-12-05

### Fixed

- The plugin failed to load after `/plugin install` because both `plugin.json` and the marketplace entry declared its components. The marketplace entry no longer lists `skills` or sets `strict: false`; the skill is found in the default `skills/` directory. The report `schema_version` stays `0.2.0`.

## [0.2.0] - 2026-12-05

### Added

- Data saturation estimate (`data_sufficiency`, PRD §8): a power-law fit $A(D) = A_\infty - aD^{-b}$ over runs listed in `scaling_runs.yaml`, reporting $D^*$ in training images with a 90% residual-bootstrap interval, `> N` beyond `max_extrapolation` × the largest observed scale, or `< N` below the smallest observed scale.
- `data_scaling` report section: fitted points, parameters, A∞ interval, residual RMSE, holdout prediction of the largest scale (error in pp and interval coverage), optional `target_value` check, and runs whose best epoch is their last.
- Refusals with reason codes: `insufficient_scales`, `incomparable_runs` (missing required training conditions or per-run evaluator version, different evaluator versions, evaluation split hashes, or training conditions, unrecognized `args.yaml` fields, duplicate subset and seed), `unstable_fit` (including a fitted A∞ above 100%, beyond a 1e-9 rounding tolerance), `unreadable_run`.
- Empirical validation on PASCAL VOC2007 (5 data scales × 2 seeds, PRD §10.2): holdout error +0.35pp, 90% interval coverage 2/2.
- `scaling-runs.schema.json`: input format of `scaling_runs.yaml`, including a per-run `evaluator` and optional `target_value`.

### Changed

- **Breaking:** `data_sufficiency` now uses the unit `images` and status `ESTIMATED`; reports written by 0.1.0 do not validate against the new schema. `schema_version` and the tool version are now `0.2.0`.
- YAML files with a self-referencing alias, or content that expands to more than 1,000,000 values or 100 nesting levels, are refused as unreadable instead of crashing the analysis.

## [0.1.0] - Unreleased

### Added

- `performance-is-errthing` skill for Ultralytics YOLO detection projects, installable as a Claude Code plugin or a personal skill.
- Project scanner: dataset YAML, latest training run (`results.csv`, `args.yaml`), `inspector.yaml`, and exact `ultralytics`/`torch` versions from lockfiles, pinned requirements, or a project virtualenv.
- Dataset profile: images, labels, empty and malformed labels per split, instances per class; split hash over validation image paths, bytes, and labels.
- Leakage checks: identical images across splits (`ERROR`) and capture-session overlap by filename pattern (`WARNING`).
- Metrics: `box_map50_95` (primary), `box_map50`, `training_convergence` with an overfitting flag, `gpu_memory_used`, `gpu_compute_activity`, `throughput`, `runtime_compatibility`; `data_sufficiency` is always `UNKNOWN` in 0.1.0.
- Baseline comparison with `SAME_CONDITIONS` / `PARTIAL` / `NOT_COMPARABLE` and gaps in pp (`gap_pp`) or fps (`gap_fps`).
- Device profiles for the analysis host, training device, and deployment device, with an enforced command allowlist.
- Rule-based observations written as fact, possible causes, and verification step.
- JSON report validated against `report.schema.json`, and a Markdown rendering.
- Containment: paths resolving outside the project root (absolute, `..`, symlinks) are never read, and `--output` cannot point inside the project. Hidden files, files under hidden directories (e.g. `.env`, `.aws/config`), and credential files are never read, including as image list files, even through an in-project symlink, and validation errors never echo input values.
- Accuracy gaps require the validation split hash recorded for the run under `training_runs` in `inspector.yaml`; a hash computed later is not treated as evidence, and the comparison stays `PARTIAL`. The current hash is reported as `data_profile.val_split_hash`.
- `data_profile_unavailable` in the report records why the dataset could not be profiled.

### Not yet implemented

- Image resolution and box-size distributions.
- Reading the evaluator version from training artifacts (checkpoints are never loaded).
- Per-class recall import, near-duplicate detection.
