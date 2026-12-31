# Diagnostic rules on real cases

Validation of the diagnostic rules, the leakage and comparison checks, and the saturation estimate on real training runs (PRD §12.6). Run from 2026-12-08 to 2026-12-31; the [fixtures README](../../tests/fixtures/cases/README.md) dates most groups of runs. `tests/test_real_cases.py` keeps the results below from changing unnoticed, and `python3 tests/real_cases.py` prints the two tables in "Checked against later evaluations".

## Cases

| Group | Runs | Evaluations | Source |
|---|---|---|---|
| Detectron2 model zoo | Faster R-CNN R50 1x, R50 3x, R101 3x; RetinaNet R50 1x, R50 3x | 18–54 per run, every 5,000 iterations | Published `metrics.json` ([fixtures](../../tests/fixtures/cases/README.md)) |
| MMDetection 3.x model zoo | RTMDet-tiny, -s, -m, -l (300 epochs); DINO 12 epochs; Conditional DETR 50 epochs | 12–50 per run | Published logs |
| VOC scaling | yolo11n, 5 data scales × 2 seeds | 30 epochs each | The PRD §12.2 runs |
| VOC end-to-end | yolo11n on a 555-image VOC subset with 5 val images copied from train | 5 epochs | A local project; its images are not redistributed |
| VOC 200 images | yolo11n pretrained, 200 VOC images, augmentation off, 100 epochs: constant learning rate 0.01 without warmup (`noaug`) or Ultralytics' default schedule (`default`), seeds 0 and 1 | 100 each; every 10th checkpoint and the last also evaluated on train | Local runs; logs and evaluation records in [fixtures](../../tests/fixtures/cases/README.md) |
| COCO 2017 annotations | 40 images drawn with seed 0 from the official `instances_val2017.json`, with their 256 annotations unchanged; the full val file (5,000 images); the full train file (118,287 images) with the val file; the 5,000 val images | — | [COCO](https://cocodataset.org) (annotations CC BY 4.0); the 40-image val sample and the 2 train images with zero-height boxes in fixtures, no images (the images carry their own Flickr licenses and are not in the repository) |
| UCI Auto MPG regression | Linear regression of `mpg` on vehicle weight, 80 held-out rows | 1 | [UCI Auto MPG](https://archive.ics.uci.edu/dataset/9/auto%2Bmpg) (CC BY 4.0); held-out rows and predictions in fixtures |
| scikit-learn diabetes regression | Linear regression of disease progression on all 10 features, 88 held-out rows | 1 | The diabetes data bundled with scikit-learn 1.7.2 (Efron et al. 2004); held-out rows and predictions in fixtures |
| statsmodels regressions | Linear regressions on grunfeld, statecrime, macrodata, and randhie, 10 to 4,038 held-out rows | 4 | Datasets bundled with statsmodels 0.14.5 (public domain); held-out rows and predictions in fixtures |
| Engel food expenditure regression | Linear regression of household food expenditure on income, 47 held-out rows | 1 | The Engel data bundled with statsmodels 0.14.5 (Koenker and Bassett 1982; public domain); held-out rows and predictions in fixtures |
| VOC 200 images, second subset | yolo11n pretrained on 200 other images of the scaling pool, as `default`, `noaug`, and SGD `lr0=0.0003`, seeds 0 and 1 | 100 each | Local runs; logs in fixtures |
| VOC 200 images, overfitting attempts | yolo11n on the same 200 images, otherwise as `default`: from scratch (`yolo11n.yaml`, seed 0); pretrained with SGD `lr0=0.001` (seed 0) and `lr0=0.0003` (seeds 0 and 1) | 100 each; every 10th checkpoint of the `lr0=0.0003` runs also evaluated on train | Local runs; logs in fixtures |
| VOC 200 and 1,002 images, overfitting validation | yolo11n pretrained, SGD `lr0=0.0003`: 200 images with Ultralytics' default augmentation; 1,002 images (the 20% scaling split) with augmentation off or default; seeds 0 and 1 | 100 each; every 10th checkpoint after a lasting decline also evaluated on train | Local runs; logs in fixtures |
| VOC 200 images, larger model | yolo11s pretrained, otherwise as the `lr0=0.0003` overfitting attempt (augmentation off) or the 200-image validation run (default augmentation), seeds 0 and 1 each | 100 each; every 10th checkpoint after the best also evaluated on train | Local runs; logs in fixtures |
| VOC 200 and 1,002 images, larger model, recovery search | yolo11s pretrained, SGD `lr0=0.0003`, default augmentation: 200 images (seeds 2 and 3) and 1,002 images (seeds 0 and 1) | 100 each | Local runs; logs in fixtures |
| VOC scaling, larger model | yolo11s pretrained, otherwise as the VOC scaling runs: 5 data scales × 2 seeds | 30 epochs each | Local runs; logs in fixtures |
| VOC scaling, yolov8n | yolov8n pretrained, otherwise as the VOC scaling runs: 5 data scales × 2 seeds | 30 epochs each | Trained on another machine; logs in fixtures |
| VOC scaling, ten seeds on CUDA | yolo11n pretrained, as the VOC scaling runs: 5 data scales × seeds 0–9 (the 1,002-image runs are those of the run-to-run noise check) | 30 epochs each | Trained on another machine; logs in fixtures |
| VOC scaling, ten more seeds on CUDA | yolo11n pretrained, as the VOC scaling runs: 5 data scales × seeds 10–19 | 30 epochs each | Trained on another machine; logs in fixtures |
| KITTI scaling | yolo11n pretrained, 5 nested subsets of the Ultralytics KITTI train split (1,197 to 5,985 images) × 2 seeds, imgsz 640 | 30 epochs each | Trained on another machine; logs in fixtures |
| African wildlife scaling | yolo11n pretrained, 5 nested subsets of the Ultralytics african-wildlife train split (64 to 1,027 images) × seeds 0–9, imgsz 320, on CUDA | 30 epochs each | Trained on another machine; logs in fixtures |
| African wildlife, frozen layers | yolo11n pretrained, the african-wildlife subsets above with `freeze` 10, 22 or 23 × seeds 0 and 1 (pilot), and `freeze=23` (only the Detect head trains) × seeds 10–19 | 30 epochs each | Trained on another machine; logs in fixtures |
| African wildlife, frozen layers, pooled spread | As above: `freeze=22` × seeds 10–19 and `freeze=23` × seeds 20–29 | 30 epochs each | Trained on another machine; logs in fixtures |
| African wildlife, frozen layers, image draws | As above, `freeze=23` × seeds 100–159: 256 and 513 images of the subsets above, 256 and 513 images drawn anew for each seed, and all 1,027 | 30 epochs each | Trained on another machine; logs in fixtures |
| Schedule length | yolo11n pretrained on all 1,027 african-wildlife train images and on the VOC 1,002-image split × 30, 60, 120 and 240 epochs × seeds 200–211, imgsz 320, no early stopping, on CUDA | 30 to 240 each | Trained on another machine; logs in fixtures |
| VOC2007 and VOC2012, frozen layers | yolo11n pretrained, a new image draw per seed: `freeze` 10, 22 or 23 on 1,252 to 5,011 VOC2007 images × seeds 400–402 (pilot), and `freeze=23` on 2,505 and 5,011 images × seeds 500–502 (gate) and 1,252 to 10,022 images × seeds 510–533, both from VOC2007 and VOC2012, imgsz 320, on CUDA | 30 epochs each | Trained on another machine; logs in fixtures |
| VOC2007 and VOC2012, no frozen layers | yolo11n pretrained, a new image draw per seed: 626 to 10,022 images from both × seeds 600–647, imgsz 320, on CUDA | 30 epochs each | Trained on another machine; logs in fixtures |
| Small data scales | yolo11n pretrained, a new image draw per seed: 64 to 1,027 images of african-wildlife × seeds 700–747, VOC2007 × seeds 700–731 and KITTI × seeds 700–729, imgsz 320, on CUDA | 30 epochs each | Trained on another machine; logs in fixtures |
| Scales whose runs peak early | yolo11n on 32 to 1,027 images of VOC2007 and yolo11s on 125 to 4,008 images of VOC2007 and VOC2012, pretrained, a new image draw per seed, seeds 800–823, imgsz 320, on CUDA | 30 epochs each | Trained on another machine; logs in fixtures |
| VOC2007 and VOC2012, low learning rate | yolo11n and yolo11s pretrained, SGD `lr0` 0.0003 or 0.001, a new image draw per seed: 1,252 to 5,011 images × seeds 900–902 (pilot); yolo11s with 0.001 on 2,505 and 5,011 images × seeds 910–912 (gate) and 626 to 10,022 images × seeds 920–943, imgsz 320, on CUDA | 30 epochs each | Trained on another machine; logs in fixtures |
| Convergence at low learning rates | yolo11n pretrained, SGD `lr0` 0.0001, 0.0003 or 0.001, `close_mosaic=0`, on all 1,027 african-wildlife train images and the 1,002-image VOC split × seeds 1000–1002; again with 0.0001 × seeds 1010–1033, imgsz 320, on CUDA | 50, 100 and 200 epochs each; for the second seeds 100 and 200 on african-wildlife, 50 and 100 on VOC | Trained on another machine; logs in fixtures |
| Run-to-run noise | The VOC 1,002-image and KITTI 1,197-image setups with seeds 2–9 and seed 0 twice more, joining seeds 0 and 1; the VOC setup again on CUDA with seeds 0–9 | 30 epochs each | VOC local and on another machine, KITTI on another machine; logs in fixtures |
| VOC crop classifier | yolo11n-cls from scratch on 13,358 VOC box crops in 20 classes (person 36% of train), 60 epochs | 7 checkpoints on train and val, with confusion matrices | Local run; evaluation records in fixtures |
| Ultralytics segment, pose, and OBB | yolo11n-seg, -pose, and -obb pretrained, on coco8-seg, coco8-pose, and dota8 (4 train and 4 val images each), 40 epochs; held out: yolo11s-seg, -pose, and -obb on crack-seg, tiger-pose, and dota128, 100 epochs | 40 or 100 each | Ultralytics sample datasets, not redistributed; the coco8 and dota8 `results.csv` in fixtures |

No case was built to pass or fail a rule. The VOC 200-image runs and the crop classifier were set up for this validation, because no public log trains far past its best or evaluates on the train split: few images, no augmentation, and many epochs, with outcomes not known in advance and nothing tuned to the rules' thresholds. Expected results come from an independent implementation of each rule's definition (in `tests/real_cases.py`, with no code shared with the tool) or from what is known about the case, such as the 5 injected duplicates.

## 1. The tool computes what the rules define

| Check | Cases | Agreement |
|---|---|---|
| Final `box_map50_95` from the log, with its scale (Detectron2 percent, MMDetection fraction) | 9 zoo logs | 9 of 9 equal the last evaluation line |
| `performance_degradation` (tolerance 0.5pp) and `still_improving` (window 10 evaluations, delta 0.2pp) on the full log | 9 zoo logs | 18 of 18 verdicts |
| `training_convergence` (PRD §6.6 defaults) | 10 VOC runs | 10 of 10 verdicts, all `NOT_MET` |
| Saturation holdout (largest scale held out) | VOC, 10 runs | Predicted 52.71%, measured 52.36% (+0.35pp), inside the 90% interval; A∞ 54.8% (52.8–59.9%). Same as PRD §12.2 |
| Saturation holdout, yolo11s | VOC, 10 runs | No estimate: `unstable_fit` (seed 0 alone: no curve, a drop that is not judged); the smallest scale peaks at epoch 1 (section 8) |
| Saturation holdout, yolov8n | VOC, 10 runs | No estimate: `unstable_fit`, with both seeds and with either alone; the gain per doubling does not shrink (section 8) |
| Saturation holdout, second dataset | KITTI, 10 runs | No estimate: `unstable_fit`, with both seeds and with either alone; no early peaks (section 12) |
| Prediction interval, ten seeds | VOC, 50 runs on CUDA | A corrected interval fixed in advance was not adopted: only 1 of 5 disjoint seed pairs could be held out. An estimate for 3 of 10 single seeds and 19 of 45 pairs; A∞ 64.6% with ten seeds (section 14) |
| D* across seeds | VOC, 50 more runs on CUDA (seeds 10–19) | Showing D* only where its interval lies in the supported range was not adopted: 7 of 29 pairs would still show a point whose interval excludes the other ten seeds' D*. Point D* 2,416–43,247 images across pairs; 65,713 and 11,751 for the two sets of ten seeds (section 15) |
| D* from the measured doubling gain | African wildlife, 50 runs on CUDA (64–1,027 images, seeds 0–9) | Adopted: all 45 seed pairs give the ten seeds' statement, D* > 513 (4.30pp per doubling, 3.85–4.76). The report as it was gave no estimate for 22 pairs and, for 3, a point below the ten-seed fit's interval (section 16) |

## 2. Checked against later evaluations

A verdict made in the middle of a run can be checked against the rest of the real log. Each run was cut after every evaluation, and the product's own functions judged what came before the cut: `still_improving` (PRD §10.12) for the logs, and `training_convergence` (PRD §6.6, not met = still improving) for the VOC runs. At every cut the independent implementation gave the same verdict.

**`still_improving`** says the metric is still improving when, in the last window, it improved on the earlier best or its later half improved on its earlier half by more than delta. It counts as right when the next window of the real log improved on the best so far by more than delta. Only cuts with a full window after them are counted.

| Series | Evaluations | Best | Last | TP | FP | FN | TN | Missed at |
|---|---|---|---|---|---|---|---|---|
| d2_frcnn_r101_3x | 54 | 42.15% | 42.04% | 34 | 0 | 0 | 0 | — |
| d2_frcnn_r50_3x | 54 | 40.22% | 40.22% | 31 | 3 | 0 | 0 | — |
| d2_retina_r50_1x | 18 | 37.42% | 37.42% | 0 | 0 | 0 | 0 | — |
| d2_retina_r50_3x | 54 | 38.73% | 38.68% | 29 | 3 | 2 | 0 | 204999, 209999 |
| mm_cdetr_50e | 50 | 41.10% | 41.10% | 30 | 0 | 0 | 0 | — |
| mm_dino_12e | 12 | 49.00% | 49.00% | 0 | 0 | 0 | 0 | — |
| mm_rtmdet_l | 49 | 51.30% | 51.20% | 29 | 0 | 0 | 0 | — |
| mm_rtmdet_m | 49 | 49.10% | 49.10% | 29 | 0 | 0 | 0 | — |
| mm_rtmdet_s | 49 | 44.50% | 44.50% | 29 | 0 | 0 | 0 | — |
| voc_p100_s0 | 30 | 52.33% | 52.33% | 10 | 0 | 0 | 0 | — |
| voc_p100_s1 | 30 | 52.39% | 52.39% | 10 | 0 | 0 | 0 | — |
| voc_p20_s0 | 30 | 44.74% | 44.73% | 10 | 0 | 0 | 0 | — |
| voc_p20_s1 | 30 | 46.16% | 45.89% | 9 | 1 | 0 | 0 | — |
| voc_p40_s0 | 30 | 49.41% | 49.31% | 10 | 0 | 0 | 0 | — |
| voc_p40_s1 | 30 | 50.03% | 50.03% | 10 | 0 | 0 | 0 | — |
| voc_p60_s0 | 30 | 50.68% | 50.68% | 9 | 1 | 0 | 0 | — |
| voc_p60_s1 | 30 | 51.36% | 51.36% | 10 | 0 | 0 | 0 | — |
| voc_p80_s0 | 30 | 52.26% | 52.26% | 10 | 0 | 0 | 0 | — |
| voc_p80_s1 | 30 | 52.23% | 52.12% | 10 | 0 | 0 | 0 | — |
| diag_n200_default_s0 | 100 | 41.10% | 33.23% | 0 | 28 | 0 | 52 | — |
| diag_n200_default_s1 | 100 | 43.82% | 33.20% | 0 | 28 | 0 | 52 | — |
| diag_n200_noaug_s0 | 100 | 32.40% | 11.71% | 0 | 32 | 0 | 48 | — |
| diag_n200_noaug_s1 | 100 | 39.64% | 10.69% | 0 | 32 | 0 | 48 | — |

On the model zoo and VOC scaling runs: 309 true positives, 8 false positives, 2 misses, and no true negatives. On those runs alone, always answering "still improving" would be right at 311 of the 319 cuts, two more than the rule. The rule caught none of the 8 cuts whose next window did not improve, and its only 2 "not improving" verdicts were wrong. Six false positives are Detectron2 cuts whose window held an earlier jump (1.2–3.7pp, one of them the learning-rate step at 210,000) followed by a plateau, so the window improved on the earlier best but the next window did not. The other two are VOC cuts at epoch 11, where the window's later half had recovered from the dip after the first epoch (+2.0 and +2.2pp) without reaching a new best. Both misses are in RetinaNet R50 3x at iterations 204,999 and 209,999. The metric had flattened, and the learning-rate step at 210,000 then raised it.

The four 200-image runs supply the stalled windows those runs lack. Their best epoch is among the first three, so no later window improves on it: 200 of their 320 cuts are correctly called converged, and 120 are called still improving. The false positives are spread over the whole plateau. On these runs the metric moves between epochs by a median 0.1–0.25pp, close to the 0.2pp delta, so a window's later half often beats its earlier half by more than delta while the metric goes nowhere. In all, the rule is right at 509 of 639 cuts. That shows it can call a long stall converged, but not that it can tell a stall from slow improvement: with the default delta it calls about one in three stalled windows still improving. Do not use either verdict on its own to decide whether to stop or continue training.

A larger delta trades one error for the other. Judged against the next window with the same delta:

| Delta | Zoo (TP / FP / FN / TN) | VOC scaling | VOC 200 images |
|---|---|---|---|
| 0.2pp (default) | 211 / 6 / 2 / 0 | 98 / 2 / 0 / 0 | 0 / 120 / 0 / 200 |
| 0.5pp | 174 / 27 / 18 / 0 | 90 / 10 / 0 / 0 | 0 / 78 / 0 / 242 |
| 1.0pp | 122 / 53 / 29 / 15 | 75 / 25 / 0 / 0 | 0 / 31 / 0 / 289 |

The defaults are unchanged.

**`performance_degradation`** flags a cut whose last value is worse than the best so far by more than the tolerance. It counts as recovered when a later evaluation of the real log reached that best again.

| Tolerance | Cuts flagged | Later recovered | Runs whose last value is flagged |
|---|---|---|---|
| 0.2pp | 670 | 268 | 5 |
| 0.5pp | 619 | 224 | 4 |
| 1.0pp | 574 | 181 | 4 |

Most flags in the VOC scaling runs come from fine-tuning a pretrained model: the first epoch scores highest, the next epochs score lower, and the metric passes the first epoch only between epochs 17 and 22. At the end of training, none of the zoo or VOC scaling runs is worse than its best by more than 0.27pp. The four 200-image runs never regain their early best, so none of their flags recovers, and all four end 6.4–29.0pp below it (section 4).

## 3. Leakage and comparisons

| Case | Expected | Report |
|---|---|---|
| VOC end-to-end with the 5 injected duplicates | `exact_duplicate` ERROR, 5 groups | ERROR, 5 groups |
| The same project after removing them | No leakage finding | None |
| The same project after removing them, run evaluated before | The run's recorded split differs from the current one | `validation_split_changed` observation |
| Baseline from another Ultralytics version (8.3.40 vs 8.4.226) | Not compared | `PARTIAL`, "evaluator version differs" |
| Baseline with the same evaluator, split, and imgsz | Compared | `SAME_CONDITIONS`, +34.3pp |

## 4. Runs that end below their best, train-split evaluations, and class breakdowns

**End of training.** The 200-image runs end far below their best epoch: `default` at 33.2% after a best of 41.1% and 43.8% at epoch 2–3, `noaug` at 11.7% and 10.7% after 32.4% and 39.6% at epoch 1. Validation loss is lowest at epoch 1 in all four and ends 27–100% higher. Before the change below, the Ultralytics report for these runs showed only the best epoch's value in the metrics table and on the training bar, with no sign that the run ended lower. For the `noaug` runs it reported `not_converged` with "training stopped before the metric plateaued" as the only cause. The metric was rising again, 20pp below an earlier best. `overfitting_suspected` did not fire on any of them, because validation loss never rose for 10 epochs in a row. On real logs it has not fired at all.

**`performance_degradation` and `train_val_gap` from evaluation records.** Each run's checkpoints at epochs 1, 11, …, 91 and the last were evaluated on the val split and on the train split. Each became a record built with `record_evaluation.py`. The tool read the 102 records with `degradation_tolerance` 0.5pp and `train_val_gap` 5pp declared:

| Series | Report | Agrees with the runs |
|---|---|---|
| val, all four detection runs | `performance_degradation`: 6.4–29.0pp worse than the best at epoch 1 | Yes |
| train, detection | Not degraded in three runs. One `noaug` run is flagged 0.7pp below its train best at epoch 91 | Yes |
| train vs val, 44 detection checkpoints | All observed. The gap widens from 8.1–12.9pp at epoch 1 to 64.2–83.2pp at the last epoch, with train mAP50-95 at 93.6–97.5% | Yes |
| train vs val, classifier | Not observed at epoch 1 (train 2.1pp below val). Observed at the last epoch: train 94.0%, val 74.6% | Yes |

**`metric_relation` with class and IoU breakdowns.** The classifier's val split is imbalanced as its train split is (person 38% of samples). At the last epoch, top-1 accuracy is 74.6% and macro-F1 65.4%, a 9.2pp gap. The confusion-matrix evidence agrees with both recorded metrics. The cause given is that classes with low F1 have few samples: support-weighted F1 is 74.1%. On the train split the gap is 0.8pp, below the declared 5pp, so no cause is given. For detection, the ten-threshold AP evidence agrees with the recorded mAP in all 8 last-epoch records. Only the two `default` val records exceed the 10pp relation gap, and both name the fall from IoU 0.50 to 0.95.

## 5. Regression evidence

**Current rule: the halving count.** Earlier rules judged the gap left after removing however many errors the record listed, so listing more errors could change the verdict, and the order of the list mattered. The report now sorts the listed errors and, for k = 1, 2, … in order (removing more does not always leave less), computes RMSE − MAE without the k largest. Every recorded number is read as the decimal it was written as, to 12 significant digits (digits past them are float noise: 9.38 × 0.1 = 0.9380000000000002), and the rest is computed exactly with fractions. The totals of all errors, the absolute sum S and the squared sum Q, are what every source allows together: the recorded RMSE and MAE, the optional `sum_abs_error` and `sum_squared_error`, and the errors themselves when every sample is listed, which makes the totals a single point. RMSE, MAE and the quantiles are taken as accurate to half a unit in their last significant digit (trailing zeros are not significant, so 1.0 or 3.0 is read as rounded to the unit) or to their floating-point error, 10⁻⁹ of the value, or 10⁻⁵ when the record cannot all hold at 10⁻⁹, whichever is larger; the sums carry only that floating-point error, and a recorded zero is read as rounded like the coarsest nonzero value beside it. The errors not listed are bounded rank by rank by the quantiles and by the smallest listed error, and each listed error must fit its rank. Together with the totals these bounds allow a region of (S, Q), found exactly from the least and most squared sum the errors not listed can have for each sum; with none, the status is `inconsistent_evidence`. Whether removing the k largest halves the gap is decided at every total of the region by searching its edges, where the extremes lie: points are computed in fractions and stretches ruled out with rational bounds on square roots. The halving count k* is settled only when every total gives the same one; otherwise, or when the search cannot tell, the status is `insufficient_evidence` and the report asks for the sums (or every error, for 20 samples or fewer). What the region does not fix, such as the gap left for each k, is shown as a range. The halving count k* is the first k that leaves at most half the gap. Its p-value is (1 + the number of draws whose count is k* or fewer) / 1,001 over 1,000 samples of the same size of independent zero-mean normal errors with equal variance (fixed seed; above 500 samples, drawn at 500 and compared as a share). `cause_status` is `supported` when p ≤ 0.05, `not_supported` above it, `insufficient_evidence` when no listed count halves the gap or rounding leaves the count open, and `inconsistent_evidence` when no totals fit. When 0.05 lies within 2.576 standard errors of the 1,000-draw p-value, the evidence says that more draws could change the verdict; the verdict itself is kept, so a larger simulation is not used to pick one. The report's next steps follow the status: nothing more for `not_supported` (which, like `supported`, counts as diagnosed whether or not the gap is observed), the sums or more listed errors (up to 20, and nothing more once 20 are listed) for `insufficient_evidence`, and the metrics' source for `inconsistent_evidence`. The cause, that the error is concentrated in a few samples, is given only for an observed gap that is `supported`, and the evidence lists the gap left for every k. Listing more errors only narrows the totals that fit, so it no longer changes a k* already found; it can only turn `insufficient_evidence` into a verdict.

The seven regressions below shaped this rule and are recorded, not evidence:

| Record | Listed | k* | Status |
|---|---|---|---|
| Auto MPG (80) | 10 or 20 | 9 | `supported` (p 0.027) |
| diabetes (88) | 10 / 19–20 | 19 | `insufficient_evidence` / `not_supported` |
| Engel (47) | 10 | 10 | `not_supported` |
| grunfeld (44) | 10 | 2 | `supported` |
| statecrime (10) | 2 | 1 | `not_supported` (p 0.102) |
| macrodata (41) | 10 | 7 | `not_supported` |
| randhie (4,038) | 20 | 28 | `insufficient_evidence`: a record lists at most 20 errors |

It was judged with checks written before they ran. **Simulation**: errors drawn from |N(0, 1)| with another generator, 1,000 samples at each of 7 sizes from 10 to 4,000, the 20 largest listed. With exact RMSE and MAE, `supported` came out in at most 3.9% of samples (n 47 and 88; 0% at n 10 and from n 200 on, where 20 errors never halve the gap). With RMSE and MAE rounded to 2 decimals on errors of scale ~0.8, the report never stopped and `supported` reached 6.5% at n 88, the bound set in advance; rounding also gave `inconsistent_evidence` in 11% of samples of 10. One error of 10 among 47 gave `supported` in every sample. After the rounding rule changed to the one above, the simulation was run again with a new seed: with exact RMSE and MAE `supported` came out in at most 4.7% of samples (n 88), and with RMSE and MAE rounded to 2 decimals in at most 0.1%, nearly every record of 47 or 88 samples being held as `insufficient_evidence`; one error of 10 among 47 still gave `supported` in every sample, with RMSE and MAE exact or rounded to 3 or 2 decimals. **New data**: six statsmodels datasets not used before, fitted and held out as below, the 20 largest errors listed (all when the holdout has 20 or fewer):

| Dataset (target ~ features) | Held out | k* | p | Status | Shapiro p / excess kurtosis | Heavy-tailed | Agrees |
|---|---|---|---|---|---|---|---|
| anes96 (TVnews ~ age + educ + income) | 189 | 73 | — | `insufficient_evidence` | 0.054 / −0.62 | No | Held |
| star98 (AVSALK ~ 4 school rates) | 61 | 15 | 0.631 | `not_supported` | 0.12 / 0.14 | No | Yes |
| cancer (cancer ~ population) | 60 | 4 | 0.003 | `supported` | 7.8e-07 / 4.55 | Yes | Yes |
| ccard (AVGEXP ~ 4 features) | 14 | 1 | 0.057 | `not_supported` | 0.00057 / 3.66 | Yes | No |
| heart (survival ~ age) | 14 | 13 | 1.0 | `not_supported` | 0.0032 / −0.85 | No | Yes |
| fair (affairs ~ 6 features) | 1,273 | 9 | 0.001 | `supported` | 3.6e-50 / 51.4 | Yes | Yes |

The p column is the report's own output (1,000 draws). An independent computation (100,000 draws, another seed) gave the same k* on all six and p 0.049 for ccard, within the 0.01 of the level allowed in advance; a later review's 2,000,000 draws gave 0.04898. Of the six, four agree with the heavy-tail reference, one disagrees, and one is held: anes96 is `insufficient_evidence`, which the reference cannot confirm or contradict. ccard disagrees: one large error among 14 halves the gap, which the report's normal samples of 14 do 5.7% of the time and larger simulations just under 5%. It is a boundary case, and the report now says its p-value is within the simulation's error of the level; the verdict was not changed to match the larger simulation. The comparison assumes independent zero-mean normal errors with equal variance, and the report says so; heteroscedastic errors, such as counts that grow with the predictor (cancer), can concentrate without any faulty samples. The concentration is a fact about the errors, not a diagnosis of label or data errors.

The rest of this section records the earlier rules and why they changed.

A linear regression of fuel economy on vehicle weight, fitted on UCI Auto MPG and evaluated on 80 held-out rows: RMSE 3.507 mpg, MAE 2.578 mpg, a gap of 0.929 mpg. The record carries `abs_error` evidence with the quantiles and the 10 largest errors, and declares a `relation_gap` of 0.5 on `mae`.

| Evidence | Report | Agrees with the rows |
|---|---|---|
| Quantiles and the 10 largest errors | Observed, with a cause: the 10 largest errors (12.5% of samples) make up 63.1% of the squared error, and without them RMSE − MAE would be 0.418 instead of 0.929 | Yes: the same 0.418 is computed from `holdout.csv` independently |
| Quantiles only | Observed, no cause | As documented: quantiles alone give no cause |
| Quantiles and the single largest error | Observed, no cause: removing it closes less of the gap than remains | Yes |
| `relation_gap` 1.0 | Not observed | Yes |
| The 20 largest errors (the most allowed) | Observed, with the same cause: without them RMSE − MAE would be 0.291 of the gap, below 0.326, what 95% of samples of 80 normally distributed errors leave (0.456 for the population before the sampling change) | Yes |

A linear regression of disease progression on all 10 features of scikit-learn's diabetes data, evaluated on 88 rows held out by a seed-0 shuffle: RMSE 53.26, MAE 43.38, a gap of 9.88. RMSE/MAE is 1.228, below the 1.253 of normally distributed errors, so no few samples cause the gap. The record was made with `record_evaluation.py` and declares a `relation_gap` of 5.

| Evidence | Report before the change | Report now | Independent computation from `holdout.csv` |
|---|---|---|---|
| The 10 largest errors | Observed, no cause: RMSE − MAE would still be 6.41 of 9.88 | Same | 6.41 |
| The 19 or 20 largest errors | Observed, with the cause that a few samples (21.6% or 22.7%) have large errors | Observed, no cause: without the 20, RMSE − MAE would be 4.82 (first condition met, so the normal benchmark decides: 4.73 for the population before the sampling change, 3.70 now) | Without 20: 4.82 |
| `relation_gap` 10 | Not observed | Same | 9.88 < 10 |

For every count of largest errors from 1 to 24, computed from `holdout.csv` (a record lists at most 20), the diabetes record would get no cause: the gap left is at or above what normal errors of the same sample size leave (at 16, 5.23 against 4.20). Under the population benchmark used before the sampling change, 16 was the one count just below it, with more than half the gap left. In the Auto MPG record the gap left is below the normal one for every count, and the cause is given from 9 errors on.

A linear regression of yearly household food expenditure on income, on the Engel data of 235 Belgian households (Koenker and Bassett 1982), evaluated on 47 rows held out by a seed-0 shuffle: RMSE 87.10, MAE 63.90, a gap of 23.20 francs (the record names the target `food_expenditure_bef`; there is no field for a unit). Before fitting, the expectation was fixed against an independent reference on the holdout residuals: the cause if Shapiro–Wilk rejects normality at 0.01 with heavier tails than normal, and no cause if it does not.

| Evidence | Report | Independent computation |
|---|---|---|
| The 10 largest errors | Observed, with the cause: the 10 largest errors (21.3% of samples) make up 73.1% of the squared error, and without them RMSE − MAE would be 11.5 instead of 23.2 | 11.475; normal errors would leave 11.488, so the cause rests on a margin of 0.013 |
| Shapiro–Wilk on the 47 residuals | — | p 0.017, normality not rejected at 0.01; excess kurtosis 0.61 |

This is a miss: the report gives the cause for errors whose heavy tail is not shown. With 20,000 draws of normally distributed errors and 10 errors listed, the rule gives the cause in 42.6% of draws for 47 samples, 4.7% for 80, 2.6% for 88, and none for 200. The Engel ratio of the gap left (0.495) is near the normal median (0.516), far from its 5% quantile (0.355). Once about a fifth of the samples are listed, normal errors already close half the gap, and the benchmark, a population value, sits in the middle of the sampling spread, so on small samples it decides by chance. The rule was then changed: the benchmark is now the 5% quantile over samples of the same size and number listed of normally distributed errors (1,000 draws with a fixed seed; above 500 samples, drawn at 500 with the same share, which spreads wider and gives the cause less often). Engel gets no cause (its 0.495 is above the 0.355 quantile), Auto MPG keeps it for 9 to 20 listed errors, and diabetes still gets none.

Because the change was chosen on Engel, it was judged on four datasets bundled with statsmodels that had not been looked at, with expectations fixed before fitting: the cause when Shapiro–Wilk on the holdout residuals rejects normality at 0.01 with excess kurtosis above 0, and none otherwise.

| Dataset (target ~ features) | Held out | Listed | Gap left | Shapiro p / excess kurtosis | Expected | Report now | Old rule |
|---|---|---|---|---|---|---|---|
| grunfeld (invest ~ value + capital) | 44 | 10 | 0.079 | 1.3e-05 / 5.99 | Cause | Cause | Cause |
| statecrime (violent ~ 5 state rates) | 10 | 2 | 0.369 | 0.012 / 1.73 | None | None | Cause |
| macrodata (realcons ~ realgdp) | 41 | 10 | 0.452 | 0.36 / −0.33 | None | None | Cause |
| randhie (doctor visits ~ 9 features) | 4,038 | 10 | 0.678 | 5.8e-68 / 49.1 | Cause | None | None |

Three agree. The old rule gave the cause on the two whose residuals are not heavy-tailed; the new one does not. randhie disagrees under both: its tail is heavy but spread over many samples, so 10 of 4,038 errors leave 68% of the gap and fail the first condition. The reference measures tail weight, not whether a few listed samples explain the gap, so this disagreement is about the reference as much as the rule. Nothing was adjusted.

## 6. COCO annotation checks

The Detectron2 example with `coco.val` naming the official annotations and the matching images:

| Case | Expected (independent count) | Report |
|---|---|---|
| 40-image sample with its 40 images | 40 images, 39 annotated, 1 background, 256 instances, 2 crowd, per-class counts for all 80 categories; no check | Equal, no check |
| One image file removed | `missing_image_file` 1 | `missing_image_file` ERROR, 1 |
| One annotation's `image_id` changed to an id not in the file | `orphan_annotation` 1, 255 instances | `orphan_annotation` ERROR, 1; 255 instances |
| Full `instances_val2017.json` (20 MB, 5,000 images), no image files | 5,000 images, 4,952 annotated, 36,781 instances, 446 crowd; every image missing | Equal; `missing_image_file` 5,000. 1.0 s and 193 MiB peak memory for the whole report on an Apple M3 |

The official val annotations raised no `box_out_of_bounds`, `invalid_box`, or `duplicate_id`. The full-file run has no image bytes to hash, so its time does not include hashing 5,000 images.

With `coco.train` naming the official `instances_train2017.json` (470 MB) and `coco.val` the val file, again without image files:

| Case | Expected (independent count) | Report |
|---|---|---|
| Official train and val | Train: 118,287 images, 117,266 annotated, 860,001 annotations, 10,052 crowd. Val as above. Same 80 categories; every class with train instances has val instances. Two train boxes have zero height: annotation 918 (`hot dog`, image 200365) and 2206849 (`person`, image 550395) | `invalid_box` ERROR, 2, naming both annotations; train 859,999 instances, the per-class counts equal the independent ones less those two; no `category_mismatch` or `class_absent`. 14.6 s and 2.8 GB peak resident memory on an Apple M3 |
| Val category `toaster` renamed | `category_mismatch` on val; `toaster` has train instances and none in val | `category_mismatch` ERROR, 1 (val); `class_absent` WARNING, 1 (`toaster: val`); 81 classes listed |
| Val annotations of `toaster` removed (9) | `class_absent` 1; val 4,951 annotated, 36,772 instances | `class_absent` WARNING, 1 (`toaster: val`); counts equal |

Loading the train file alone with Python's `json` module took 2.7 GB, so most of the report's memory is the parsed file. A file near the 512 MiB limit needs about 3 GB of memory. The tests keep the two train images with zero-height boxes and all 24 of their annotations.

With the 5,000 val2017 images (787 MB) next to the official val annotations, and in a project built from them that puts alternate images in train and val (2,500 each) and copies 20 val images into train under new names, plus one more with a single byte appended:

| Case | Expected (independent sha256 of every file) | Report |
|---|---|---|
| Official val with all 5,000 images | Counts as above; no two files are identical | No check; `val_split_hash` computed over every image. 1.6–1.9 s and 200 MB peak memory for the whole report on an Apple M3 |
| Halves with 20 copied images and one copy with an extra byte | 20 groups of identical files across splits, all of them the copies; the extra-byte copy matches nothing | `exact_duplicate` ERROR, 20, its 10 examples the first 10 copies in order; the extra-byte copy not reported. 1.3 s and 150 MB |

The duplicate check hashes only images whose file size also occurs in another split: 82 of the 5,021 here. The images had just been extracted, so they were in the file cache; the times do not include reading from a cold disk. An image re-encoded or changed by even one byte is not a duplicate to this check. The images are not in the repository; a synthetic test keeps the extra-byte case.

With all 118,287 train2017 images and the 5,000 val2017 images next to the official annotations, in a project with `coco` in inspector.yaml and no run file. The expectations were written down before the run, and the report was checked against an independent sha256 of every image and a count from the annotation files:

| Case | Expected | Report |
|---|---|---|
| Official train and val with every image | COCO profile, no framework; split counts equal the independent count; `invalid_box` naming annotations 918 and 2206849; no `exact_duplicate` (the independent sha256 found no identical pair across splits) | COCO profile, `framework.name` null. Val counts, train images and train crowd equal. Train instances 859,999 against 860,001 in the annotation file; the two are the `invalid_box` annotations, which are not counted as instances (as in the annotation-only run above). The expectation had missed this; it was left as written and counted as not met. `invalid_box` names both. No `exact_duplicate` |
| Bytes of 20 val images written over 20 train images | `exact_duplicate` 20 | `exact_duplicate` ERROR, 20; the independent sha256 finds the same 20 pairs |

The 12 groups of identical files (26 files) within train are not reported: the check looks only across splits. `val_split_hash` was the same before and after the 20 copies, which changed only train. The report took about 73 s and 3.6 GB peak memory on a Linux machine; the independent sha256 took about 50 s and 81 MB. The file cache could not be cleared, so neither time is from a cold disk.

**A natural class mismatch (LVIS).** The category checks above were shown on official files edited by hand. LVIS is long-tailed, and its published totals put fewer categories in val than in train, with no one editing the files. Before any LVIS file was downloaded, the expectations were fixed: an annotation file over 512 MiB is refused for its size; LVIS v1 val is refused because its images name their file by `coco_url`, not `file_name`; and where the report reads a train and val pair, `class_absent` equals an independent count and `category_mismatch` appears only if the two files define different {id: name}. The four official annotation files were used without images, each project with empty image directories.

| Case | Expected | Report |
|---|---|---|
| LVIS v0.5 train (608,712,118 bytes) and val | Refused: train over 512 MiB | Data profile unavailable: the train annotation file is larger than 536,870,912 bytes. 0.1 s |
| LVIS v1 train (1,097,154,875 bytes) and val | Refused: train over 512 MiB | The same |
| LVIS v1 val alone (201,235,232 bytes) | Refused: images have no `file_name` | Data profile unavailable: `images/0` needs an integer id and a text `file_name`. 1.75 s and 1.33 GB peak |
| LVIS v0.5 val alone (not planned in advance) | Counts equal to an independent count | 5,000 images, 4,752 annotated, 248 background, 50,763 instances, all 1,230 per-class counts, and `box_out_of_bounds` 3: equal |

The natural mismatch is there, but the report could not read it. By an independent count, train and val define the same {id: name} in both versions, so no `category_mismatch` is due, and the categories with train instances and none in val number 400 of 1,230 in v0.5 and 168 of 1,203 in v1, as the published totals give. The train files are over the size limit, and v1 also lacks `file_name`, so neither pair reaches `class_absent`. Parsing a pair with Python's `json` module took 3.2 GB (v0.5) and 4.6 GB (v1) of memory, and the report on the 470 MB COCO train file already took 2.8 GB, so the limit was left as it is. LVIS leaves categories out of its evaluation images by design (federated annotation), so the absences would be warnings about the evaluation set, not errors in the data. No natural `category_mismatch` was found: the public datasets looked at define the same categories in every split.

## 7. Overfitting after a mid-training peak

The criteria for a positive case were written before each run was trained:

1. The best val mAP50-95 is after epoch 10.
2. After it, val mAP50-95 stays below the best for at least 10 epochs, and the last epoch is below it by more than 0.2pp.
3. At the saved checkpoints after the best, train-split mAP50-95 keeps improving.

| Run | Best val mAP50-95 | Last | Train mAP50-95 after the best | Positive |
|---|---|---|---|---|
| From scratch, seed 0 | 0.095% at epoch 33 | 0.031% | — | No: the fall is under 0.2pp; the model barely learned |
| Pretrained, `lr0=0.001`, seed 0 | 48.09% at epoch 8 | 45.06% | — | No: the best is before epoch 11 |
| Pretrained, `lr0=0.0003`, seed 0 | 48.90% at epoch 36 | 47.90% | 88.8% → 93.0%, rising at every checkpoint | Yes |
| Pretrained, `lr0=0.0003`, seed 1 | 48.17% at epoch 33 | 47.22% | 87.9% → 92.9%, rising at every checkpoint | Yes |

In both positive runs, validation loss is lowest well before the best epoch (epoch 18 and 11) and train loss keeps falling. `below_best_epoch` flags both, 1.0pp and 0.95pp below the best, with overfitting as its first possible cause. The report's `overfitting_suspected` (the rule before this change) fires before the peak, at epochs 28–29 in seed 0 and 27–29 in seed 1 while val mAP50-95 was still rising toward its best, and once after it, at epoch 74 in seed 1. At the end of training, after 64 and 67 epochs below the best, it does not fire.

A candidate rule compares the last 10 epochs with the 10 epochs centred on the best epoch. It fires when the median val mAP50-95 is lower by more than 0.2pp, the median val loss is higher, and the median train loss is lower. It was compared with the current rule on 18 runs, each cut after every epoch past the first 10, for 920 cuts in all. A firing counts as a false alarm when a later epoch regains the best val mAP50-95 seen up to the cut.

| Group | Runs | Cuts | Current: fires (at the end) | Candidate: fires / false alarms (at the end) | Candidate, best epoch after epoch 10 only |
|---|---|---|---|---|---|
| Mid-training peak (positive) | 2 | 180 | 6 (0) | 105 / 0 (2), first at epochs 46 and 44 | 105 / 0 (2) |
| Early peak (`default`, `noaug`, `lr0=0.001`) | 5 | 450 | 0 (0) | 439 / 0 (5) | 0 / 0 (0) |
| Dip and recovery (VOC scaling) | 10 | 200 | 0 (0) | 3 / 3 (0), at epochs 11–13 of `p40_s1`, which regained its best at epoch 19 | 0 / 0 (0) |
| Did not learn (from scratch) | 1 | 90 | 0 (0) | 0 / 0 (0) | 0 / 0 (0) |

The candidate with the condition that the best epoch is after epoch 10 was chosen for further validation. Both the epoch-10 condition and the choice of candidate were made after seeing these runs, and the same condition picked the positive cases. So the zero false alarms above are the reason for choosing it, not evidence that it works. Its definition and tolerances were then fixed and judged on new logs.

**Validation on new logs.** Before training, the design fixed three configurations (200 images with default augmentation; 1,002 images with augmentation off; 1,002 images with default augmentation, all pretrained with SGD `lr0=0.0003`), what is counted, and the decision rule. A recovery episode is an epoch after epoch 10 that is the best so far, followed by at least 10 epochs below it and then an epoch that reaches it again. A lasting decline meets criteria 1 and 2. The candidate would replace the report's rule only with at least 3 recovery episodes from at least 2 configurations, no false alarm in any of them, and a firing at the end of every lasting decline. Seed 1 was run because each configuration's seed 0 had an episode or a lasting decline.

| Run | Best val mAP50-95 | Last | Recovery episodes (best → regained) | Lasting decline | Candidate: false alarms / first firing / at the end | Previous rule |
|---|---|---|---|---|---|---|
| 200 images, augmented, seed 0 | 50.23% at epoch 91 | 47.80% | 33 → 45, 73 → 91 | No | 0 / never / no | Never fires |
| 200 images, augmented, seed 1 | 49.80% at epoch 47 | 46.76% | — | Yes | — / 57 / yes | Never fires |
| 1,002 images, no augmentation, seed 0 | 54.34% at epoch 12 | 50.30% | — | Yes | — / 22 / yes | Never fires |
| 1,002 images, no augmentation, seed 1 | 54.17% at epoch 10 | 51.19% | — | No: the best is before epoch 11 | — / never / no | Never fires |
| 1,002 images, augmented, seed 0 | 56.38% at epoch 51 | 53.89% | 37 → 51 | Yes | 0 / 83 / yes | Never fires |
| 1,002 images, augmented, seed 1 | 55.91% at epoch 38 | 53.64% | 20 → 38 | Yes | 0 / 50 / yes | Never fires |

Four recovery episodes from two configurations raised no false alarm, and the candidate fired at the end of all four lasting declines, so the decision rule was met and the candidate became the report's `overfitting_suspected`. Criterion 3 was checked on the saved checkpoints of the lasting declines. Only the 1,002-image run without augmentation (seed 0) meets it: train-split mAP50-95 rose from 81.4% to 89.6%. In the three augmented runs, train-split mAP50-95 rose until mosaic was turned off for the last 10 epochs (from epoch 91) and then fell: in the two 1,002-image runs by 3.15pp and 3.09pp at the checkpoint after epoch 91, and in the 200-image run (seed 1) by 2.95pp at the last checkpoint, after holding at the checkpoint after epoch 91 (76.70%, from 76.76%). So they do not meet criterion 3 as written. The candidate first fired in each of them (epochs 50–83) while train-split mAP was still rising. The 1,002-image run without augmentation, seed 1, peaked at epoch 10 and declined; the epoch-10 condition keeps the rule silent there.

**A larger model.** The rule was chosen and validated on yolo11n only. Before training, a design fixed one more configuration: the `lr0=0.0003` attempt above with yolo11s in place of yolo11n, both seeds run whatever seed 0 showed. It also fixed the expectations: a positive run gets `overfitting_suspected` at the end and `below_best_epoch`; a firing inside a recovery episode is a false alarm; and a best epoch within the first 10 is outside what the rule covers. Neither rule was adjusted on these runs.

| Run | Best val mAP50-95 | Last | Train mAP50-95 after the best | Positive | `overfitting_suspected`: first firing / at the end | `below_best_epoch` |
|---|---|---|---|---|---|---|
| yolo11s, seed 0 | 59.45% at epoch 16 | 58.46% | 89.1% → 97.4%, never more than 0.1pp below an earlier checkpoint | Yes | 34 / yes | Yes, overfitting first |
| yolo11s, seed 1 | 60.18% at epoch 20 | 58.36% | 89.5% → 97.3%, but 97.50% after epoch 81 and 97.02% after epoch 91 | No: criterion 3 fails by 0.48pp | 30 / yes | Yes, overfitting first |

Both runs behave as expected. The rule fires at every cut from its first firing to the end, 18 and 10 epochs after the best. Seed 1 is a lasting decline that misses criterion 3 because of one checkpoint dip, while train-split mAP50-95 still rose 7.9pp after the best. Neither run has a recovery episode, so this round tests firing on a larger model, not false alarms.

A second design, also fixed before training, ran the 200-image validation configuration (default augmentation) with yolo11s, because on yolo11n it gave recovery episodes. A firing inside an episode is a false alarm; if neither seed gave an episode, false alarms would be reported as still untested and no other configuration tried.

| Run | Best val mAP50-95 | Last | Recovery episodes (best → regained) | Lasting decline | `overfitting_suspected`: false alarms / first firing / at the end | `below_best_epoch` |
|---|---|---|---|---|---|---|
| yolo11s, augmented, seed 0 | 59.02% at epoch 32 | 56.45% | — | Yes | — / 51 / yes | Yes |
| yolo11s, augmented, seed 1 | 59.97% at epoch 52 | 57.24% | 30 → 43 | Yes | 0 / 62 / yes | Yes |

The one recovery episode raised no false alarm, and both lasting declines are flagged at the end. One episode is thin evidence. As with yolo11n, train-split mAP50-95 rose after the best (81.3% → 85.3% and 84.2% → 86.0%) until mosaic closed for the last 10 epochs, then fell about 2pp, so neither decline meets criterion 3, yet the rule fires on both.

A third design, fixed before training and before the existing yolo11s logs were checked, looked for more recovery episodes: the 10 VOC scaling runs with yolo11s (30 epochs, not used for the rule), and four new 100-epoch runs, the 200-image configuration above with seeds 2 and 3 and the 1,002-image augmented configuration that gave yolo11n two episodes, with seeds 0 and 1. Evidence on false alarms would count as sufficient with at least 3 new episodes from at least 2 configurations and none raising a false alarm; fewer would be reported as such, with no other configuration tried. The prediction was at least 2 episodes from the new runs.

| Run | Best val mAP50-95 | Last | Recovery episodes | Lasting decline | `overfitting_suspected`: false alarms / first firing / at the end | `below_best_epoch`, first cause |
|---|---|---|---|---|---|---|
| VOC scaling, 10 runs, 30 epochs | Epoch 1 (20% runs) or 28–30 | — | — | No | 0 / never / no (200 cuts) | — |
| yolo11s, 200 images, augmented, seed 2 | 59.55% at epoch 31 | 56.35% | — | Yes | 0 / 55 / yes | Overfitting |
| yolo11s, 200 images, augmented, seed 3 | 58.96% at epoch 34 | 56.57% | — | Yes | 0 / 50 / yes | Overfitting |
| yolo11s, 1,002 images, augmented, seed 0 | 63.98% at epoch 17 | 60.81% | — | Yes | 0 / 34 / yes | A temporary dip, then overfitting |
| yolo11s, 1,002 images, augmented, seed 1 | 63.94% at epoch 18 | 60.63% | — | Yes | 0 / 46 / yes | A temporary dip, then overfitting |

The rule fired at the end of all four lasting declines and raised no false alarm, but no run gave a recovery episode, so the prediction failed and false alarms on yolo11s still rest on the one episode above. Where yolo11n dipped and recovered in the 1,002-image configuration, yolo11s peaked by epoch 18 and declined. In seed 3 the rule fell silent at cuts 52–62, while epoch 55 came within 0.2pp of the best, and fired again from 63. In the 1,002-image runs the last 10 epochs rose (0.83pp and 0.40pp after mosaic closed), so convergence is `NOT_MET` and `below_best_epoch` names a temporary dip before overfitting. Train-split checkpoints were not part of this round.

## 8. Saturation on a second model

The saturation estimate was checked on yolo11n only. Before training, a design fixed one more set of runs: the VOC scaling runs with yolo11s in place of yolo11n (5 scales × 2 seeds, 30 epochs, the same val split), and the expectation that the measured mean at 5,011 images lies inside the 90% prediction interval of the fit without that scale. An `UNKNOWN` result was to be reported as the outcome, with no run retrained or dropped and the estimate unchanged.

| Images | yolo11s, best val mAP50-95 (epoch), seed 0 / seed 1 | yolo11n, seed 0 / seed 1 |
|---|---|---|
| 1,002 | 54.12% (1) / 51.89% (1) | 44.74% (26) / 46.16% (28) |
| 2,004 | 52.42% (28) / 52.80% (30) | 49.41% (29) / 50.03% (30) |
| 3,007 | 54.39% (30) / 55.89% (30) | 50.68% (30) / 51.36% (30) |
| 4,009 | 55.82% (30) / 56.16% (30) | 52.26% (30) / 52.23% (28) |
| 5,011 | 56.69% (30) / 57.18% (29) | 52.33% (30) / 52.39% (30) |

The estimate gives none. With both seeds it is `UNKNOWN` (`unstable_fit`): accuracy does not follow a saturating power law. The decline check does not stop it: the 2,004-image mean is 0.39pp below the 1,002-image mean, within even the 0.5pp default tolerance. With seed 0 alone no curve is given either: the 2,004-image value is 1.7pp below the 1,002-image one, a decline (`non_monotonic_scaling`) by the rule of that time and not judged since section 27. At 1,002 images both yolo11s runs score highest at epoch 1 and then fall to 49.34% and 47.78%. The likely reason is that COCO-pretrained yolo11s already detects the VOC classes and 30 epochs on 1,002 images move it away from that start, so the smallest scale's value may reflect the starting weights rather than what those images teach. This is not confirmed: epoch 1 is evaluated after one epoch of training, and no epoch-0 evaluation of the starting weights was recorded. The holdout could not be checked on yolo11s. The estimate declined instead of giving a curve, but its reason did not name the epoch-1 peaks; the report now lists such runs as `early_peak_runs` with a warning, and for seed 0 the observation on the drop (`data_scale_drop_unjudged` since section 27) gives the 1,002-image peak as its first possible cause.

**yolov8n.** yolo11s and KITTI gave no estimate, so the prediction itself was still checked only once. A third design, fixed before training, used yolov8n, a model of yolo11n's size from another generation where an estimate was plausible, on the same files (a sha256 over the 5,011 train and 1,000 val images and labels matched) with the same arguments, trained on CUDA (RTX 5060 Ti; section 13 found no device effect beyond the seed on this setup). The expectations were those of yolo11s: the measured mean at 5,011 images inside the 90% interval of the fit without it, with both seeds and with seed 0 alone, and an `UNKNOWN` reported as the outcome.

| Images | yolov8n, best val mAP50-95 (epoch), seed 0 / seed 1 | Mean | yolo11n mean |
|---|---|---|---|
| 1,002 | 46.95% (30) / 47.28% (1) | 47.11% | 45.45% |
| 2,004 | 49.90% (30) / 48.73% (28) | 49.31% | 49.72% |
| 3,007 | 51.22% (30) / 51.65% (30) | 51.44% | 51.02% |
| 4,009 | 52.12% (30) / 51.60% (30) | 51.86% | 52.24% |
| 5,011 | 53.14% (30) / 53.10% (30) | 53.12% | 52.36% |

The estimate gives none: `unstable_fit` with both seeds, with seed 0 alone and with seed 1 alone, so neither expectation could be checked. The gain per doubling does not shrink (2.20pp from 1,002 to 2,004 images, 2.55pp from 2,004 to 4,009), where yolo11n's fell from 4.27 to 2.53pp. `early_peak_runs` lists the seed-1 1,002-image run, best at epoch 1 and ending at 45.75%; all ten runs are unconverged. The fit without the largest scale fails with both seeds and with seed 1. With seed 0 alone it succeeds, predicting 52.70% with a 90% interval of 52.57–52.83% against 53.14% measured: an error of −0.44pp, outside an interval 0.25pp wide, where yolo11n's seed-0 interval is 2.3pp wide and holds its value. The report never shows that fit, because it refuses the full one, but four nearly collinear points from one seed give an interval too narrow to trust. No run was retrained, dropped or added, and no rule or policy value was changed on these runs.

## 9. Stall or slow improvement

Does a convergence verdict say what the next epochs will do? Each VOC run of 100 epochs was cut after every epoch from 20 on, and `training_convergence` (PRD §6.6 defaults) judged the epochs before the cut. The truth is the median mAP50-95 of epochs t+11 to t+20 minus that of the last 10 epochs before the cut: above 0.2pp is still improving, otherwise stalled. Runs with mosaic augmentation stop 10 epochs earlier so the later span never includes `close_mosaic`. Expectations were written before any cut was judged.

**First runs.** The 18 detection runs of sections 4 and 7, 1,038 cuts.

| Expectation | Result |
|---|---|
| At most 20% of `MET` cuts still improving | 90 of 723 (12.4%) |
| At most 50% of `NOT_MET` cuts stalled | 152 of 315 (48.3%) |
| No run with a `MET` cut followed by a rise above 1pp | Missed: `n200_default_s1`, `n200_noaug_s0`, `n200_noaug_s1` (1.55, 2.22, 1.82pp) |
| At least half of slowly improving cuts (0.2–0.6pp later) `NOT_MET` | 66 of 107 |

These counts are from the current rule; the first run of this check, before differences were rounded to 6 decimals, had one `MET` fewer (`n200_lowlr3e4_aug_s0` at epoch 51, whose improvement was 0.0020000000000000018).

The three misses peak at epoch 1–3, fall far, and climb back slowly while staying well below the early peak. There the condition on the window's best against the earlier best always holds, and the verdict rests on the rise within the window alone. Of the `MET` cuts whose value within 0.2pp of the best occurs only in the first 10 epochs, 69 of 195 (35.4%) were still improving, including all 30 that rose more than 1pp; of the other `MET` cuts, 21 of 528 (4.0%). In these runs `MET` says the early best is not reached again, which held at every cut, not that the curve stopped. A second note proposed from the same runs, that a `NOT_MET` from one new high without a rise across the window may be a single high value, was dropped (below).

**New runs.** Two notes were fixed and judged on 6 new runs with criteria written before training: yolo11n on another 200 images of the scaling pool, sharing none with the first, as `default`, `noaug`, and `lr0=0.0003`, seeds 0 and 1. A review then found counterexamples to both notes as first written (a flat curve, or one that returns to its best, was told it had not regained it; ten consecutive new highs that rose by less than delta in total were called a single high), so both definitions were changed before any new run's result was opened. The changes are recorded in the criteria file.

| Note | Expectation | Result |
|---|---|---|
| `MET` with no epoch after the first 10 within 0.2pp of the best | Still improving in at least 10% of such cuts and at least twice the share of other `MET` cuts | 49 of 151 (32.5%) against 0 of 72: kept |
| `NOT_MET` with exactly one epoch of the window more than 0.2pp above the earlier best and no rise across it | Stalled in at least half of such cuts, and more often than `NOT_MET` with both conditions | 2 cuts, fewer than the 20 needed: not judged, dropped |

The kept note is shown in the convergence line and among the possible causes of `below_best_epoch`. `default` and `noaug` peak at epoch 1 in both seeds, and `lr0=0.0003` at epochs 48 and 33. The two groups split entirely by setting: all 151 noted cuts are from `default` (90, 15 still improving) and `noaug` (61, 34), and all 72 others from `lr0=0.0003` (0). So the table does not show a difference within one setting, and the cuts of one run overlap, so they are not independent trials. The note is a caution about what `MET` means, not a rule for whether to keep training.

## 10. An Ultralytics classification project

The crop classifier of section 4 was laid out as Ultralytics writes a classification project, `datasets/voc_cls/{train,val}/<class>/` with 13,358 crops and `runs/classify/train/` with its `results.csv` and `args.yaml` (`task: classify`), and inspected as a project. Expectations were written before the tool ran on it.

| Expectation | Before the change | Now |
|---|---|---|
| The report completes and validates | Yes | Same |
| Box mAP, convergence, and the training bar are `UNKNOWN`, naming the classification task | `UNKNOWN`, but the reason was that the column `metrics/mAP50-95(B)` is missing or empty, which reads as a broken file | The reason says the run's task is classify (args.yaml), that these need a detection run, and that classification accuracy can be given in `evaluations.json` |
| No detection finding or cause for this run | None | Same |
| The class folders are not profiled as a detection dataset | Not profiled; the reason was that no dataset YAML was found | Not profiled; the reason says the data is a folder of class directories and the profile reads only detection datasets |
| System profile and runtime as for a detection project | `mps` from args.yaml; runtime `UNKNOWN` without pinned versions | Same |

## 11. Ultralytics segmentation, pose, and OBB runs

Three Ultralytics 8.4.226 sample datasets were each laid out as a project (`data.yaml`, `datasets/`, `runs/<task>/train/`) and trained from pretrained weights: yolo11n-seg on coco8-seg, yolo11n-pose on coco8-pose, and yolo11n-obb on dota8, with 4 train and 4 val images each, 40 epochs, imgsz 640, batch 4, seed 0, on MPS. Ultralytics' source gives each task's own metric (`metrics/mAP50-95(M)` for segment, `(P)` for pose, `(B)` for obb), chooses best.pt on the box and mask (or keypoint) metrics together, and logs other loss terms: box, seg, cls, dfl, and sem for segment; box, pose, kobj, cls, and dfl for pose; box, cls, dfl, and angle for obb. Expectations were written before training, with the changes to make if they failed: state the task or refuse it, and sum every loss term. Counts were compared with an independent count of the label files and `results.csv`.

| Expectation | Before the change | Now |
|---|---|---|
| The report states the run's task or refuses it | Not stated for any of the three; the task showed only in the run's path | The framework line names the task. For segment and pose it says `box_map50_95` and `box_map50` are the run's box metrics, its mask or keypoint metrics are not read, and best.pt is chosen on both together; for obb, that they are its oriented-box metrics, Ultralytics' metric for the task |
| Box mAP equals `results.csv` at the epoch reported | Yes: 67.2%, 72.0%, and 86.1%, each at epoch 1 | Same |
| Where a best epoch meets best.pt, the report says best.pt's epoch can differ | Yes | Same |
| Loss evidence sums every loss term the run logged | Box, cls, and dfl only, leaving out seg and sem, pose and kobj, and angle; the lowest validation loss fell at epoch 1 either way | Every `val/*_loss` and `train/*_loss` column |
| Images, labels, and instances per class equal the independent count; no malformed label where Ultralytics found no corrupt one | Segment and pose: yes. Obb: 3 of 8 label files malformed, 18 of 133 instances counted, and `empty_class` named 10 classes, ship (105 instances) among them | Obb: no malformed file, all 133 instances, and `empty_class` names the 6 classes without any |
| The report completes and validates | Yes | Same |

The obb failure was not predicted. DOTA's four corners can lie just outside the image (−0.008 to 1.057 here), and the profile checked the first four values of every line as a box within [0, 1]. Ultralytics reads a line of more than 6 fields as a polygon and checks the center and size of its bounding box. The profile now does the same for segment and obb labels. It also checks the other kinds of line as Ultralytics does: a box line has exactly 4 values, and a line of a dataset that declares `kpt_shape` has the declared number of keypoint values, no negative value, and keypoint coordinates within [0, 1]. These changes were not among those written before training. On 3,000 random label files of each kind (detect, segment, obb, pose), checked also with Ultralytics 8.4.226's own `verify_image_label`, every disagreement was a value, or a bounding box's center or size, within 1% outside [0, 1], which Ultralytics 8.4 accepts and the profile does not: 32, 29, 7, and 58 files when 30% of the values could lie up to 5% outside, and 0, 9, 20, and 0 when they lay 2–30% outside. Runs of tasks without box metrics (`semantic`, `depth`, or a task Ultralytics does not define) are now refused like classification runs, shown only by tests.

All three runs scored best at epoch 1: the weights were pretrained on the full datasets these images come from, and 4 training images pulled them away. Box and task metrics, and the partial and summed losses, peaked at the same epoch, so these runs cannot show a case where they differ.

**Held-out runs.** After the change, three runs trained on another machine were judged by the same expectations, with an independent check written there; they were not used to design the change. yolo11s-seg on crack-seg (3,717 train, 200 val, and 112 test images), yolo11s-pose on tiger-pose (210 and 53), and yolo11s-obb on dota128 (128 images, its val split the train folder), each from pretrained weights for 100 epochs with seed 0 and Ultralytics' defaults (obb at batch 8 after running out of memory at 16, which args.yaml does not record).

- The framework line, box mAP (63.2%, 97.2%, and 80.8%, at epochs 70, 98, and 91), the lowest validation loss, and the schema were as expected for all three. The best.pt note was in the `below_best_epoch` warnings of segment and obb; pose had no warning that names an epoch.
- Images, label files, empty labels, and instances per class equaled the independent count, and no label file was malformed, as Ultralytics found no corrupt one. The independent check had first required every obb corner within [0, 1] and counted 56 files malformed, with 158 values from −0.161 to 1.128; read by their bounding box, as Ultralytics reads them, none is.
- Box and task metrics peaked at different epochs: segment box 70, mask 49, best.pt 70; pose box 98, keypoint 93, best.pt 93. The pose report's best epoch is therefore not best.pt's, which its framework line and the best.pt note state.
- The summed and the box, cls, and dfl validation losses were lowest at the same epoch in each run (92, 4, and 100). In segment's overfitting comparison the summed medians were 4.058 and 3.982, against 2.806 and 2.694 for box, cls, and dfl, both falling, so no verdict changed. Pose logged validation losses of 0 at epoch 4 except cls (0.007), so its lowest validation loss is there; its kobj loss was 0 in every epoch.
- dota128's val split is its train folder, and the report gave `exact_duplicate` for all 128 images, with `session_overlap` 126.

## 12. Saturation on a second dataset

The holdout had been checked on VOC2007 only. Before the dataset was downloaded, a design fixed ten more runs and what they should show. The data was Ultralytics' KITTI (5,985 train and 1,496 val images, 8 classes): the train images were shuffled with seed 0 and cut into nested 20 / 40 / 60 / 80 / 100% subsets (1,197 to 5,985 images), and all val images were kept for every run. Each subset was trained with yolo11n pretrained, Ultralytics 8.4.226, imgsz 640, 30 epochs, batch 16, and seeds 0 and 1. The imgsz was 640, not VOC's 320, because KITTI images are 1242×375 and at 320 most pedestrians and cyclists would be a few pixels tall. The expectation was that the measured mean at 5,985 images lies inside the 90% prediction interval of the fit without that scale, with both seeds and with seed 0 alone. An `UNKNOWN` was to be reported as the outcome, with no run retrained or dropped and no rule or default changed.

The runs were trained on another machine (Linux, an RTX 5060 Ti). Their `results.csv`, image lists, and arguments were checked here: the subsets are nested, no file is in both train and val, and the arguments are as fixed. Ultralytics' split may still put frames of one drive in both, which can raise the absolute values but does not decide the holdout.

| Images | 1,197 | 2,394 | 3,591 | 4,788 | 5,985 |
|---|---|---|---|---|---|
| Best val mAP50-95, seed 0 / seed 1 | 40.34% / 40.86% | 47.23% / 47.46% | 51.04% / 52.15% | 54.95% / 55.29% | 57.18% / 58.09% |
| Mean | 40.60% | 47.34% | 51.59% | 55.12% | 57.63% |

The estimate gives none: `UNKNOWN` (`unstable_fit`) with both seeds, with seed 0 alone, and with seed 1 alone, so the holdout could not be checked. Each doubling of the data added 6.74pp (1,197 to 2,394 images) and then 7.77pp (2,394 to 4,788), so the gain does not shrink as a saturating power law requires. An independent least-squares fit over a grid of exponents found its best at the smallest exponent, with an asymptote far above 100%, on the five scales and on the four the holdout uses alike. No run peaked early (every best epoch is 29 or 30) and all ten were still improving over their last 10 epochs, so the report lists them as possibly unconverged. Whether more epochs or more data would bend the curve was not tested: with a fixed number of epochs a larger subset also gets more optimizer steps. The fit without the largest scale, which the holdout uses, fails the same way; the report stops at the full fit, so this was checked on the holdout fit directly. The expectation was judged on the mean of the held-out runs; the report's holdout `coverage` is a different statistic, the share of the individual held-out runs inside the interval.

## 13. Run-to-run noise

The two VOC seeds differed by 1.4pp at 1,002 images, and a baseline gap or degradation tolerance smaller than that might come from the seed alone. Before training, a design fixed more runs of one setup and what they should show: the VOC 1,002-image setup (yolo11n, imgsz 320, 30 epochs, MPS on an Apple M3) with seeds 2–9 and seed 0 twice more, and the KITTI 1,197-image setup of section 12 (imgsz 640, CUDA on an RTX 5060 Ti) likewise, each joining the two seeds already trained. Only the seed and the run name changed; Ultralytics' `deterministic` was left at its default, true. The expectations were a standard deviation of the ten best mAP50-95 values between 0.4 and 1.5pp on VOC and 0.3 and 1.5pp on KITTI, more than half of the 45 VOC seed pairs differing by over 0.5pp (the default degradation tolerance), repeats of one seed that differ on MPS but by less than the seeds, and a report that compares one seed with another as `SAME_CONDITIONS` without saying the gap may come from the seed.

| | VOC, 1,002 images (MPS) | KITTI, 1,197 images (CUDA) |
|---|---|---|
| Best val mAP50-95, seeds 0–9 | 44.74, 46.16, 46.66, 47.00, 45.79, 45.95, 47.34, 45.68, 46.22, 46.35% | 40.34, 40.86, 40.30, 40.40, 40.83, 40.26, 40.99, 40.90, 40.52, 39.89% |
| Mean, standard deviation, range | 46.19%, 0.732pp, 2.61pp | 40.53%, 0.356pp, 1.10pp |
| Seed pairs differing by over 0.5pp / 1.0pp | 28 / 16 of 45 | 19 / 2 of 45 |
| Seed 0 three times | `results.csv` identical apart from the time column | The same, with two runs sharing the GPU |

Three expectations were met. The standard deviations fall inside their ranges, 28 of 45 VOC pairs differ by more than 0.5pp, and the report gives the seed-1 run against a seed-0 baseline `SAME_CONDITIONS` and a gap of +1.4pp with nothing about seeds. The repeats were not: on MPS as on CUDA, one seed gave the same run every time, so with `deterministic` on, the spread here comes from the seed, not from the hardware. Seed 0 is the lowest of the ten VOC runs, 1.45pp below their mean, so the first pair's 1.4pp was larger than a typical pair (median 0.70pp). The spread is larger on the smaller, lower-resolution VOC setup; at the larger VOC scales the two seeds differed by 0.03–0.68pp, so it also depends on the data size. These are one setup per dataset, and the runs differ only by seed: a change of data order, augmentation draw, or library version adds its own spread. No run was retrained or dropped. After the outcome was recorded, baselines gained an optional `seed_sd`: a gap within 2√2 × `seed_sd` is now marked as within the seed spread. With the VOC value, the seed-1 run against the seed-0 baseline (+1.4pp, limit 2.07pp) is within it.

**Another device.** The `seed_sd` docs then said it covers the seed, not a change of device, with no run behind that. A second design, fixed before training, ran the VOC setup again on CUDA (RTX 5060 Ti; Python 3.10, torch 2.14.1 against 2.15.0 on the Mac) with seeds 0–9, only the device changed. A sha256 over the 2,002 images and labels, the two list files and the weights matched the Mac's before training. The expectations: a CUDA standard deviation between 0.4 and 1.5pp; a difference of the two means within 2·√(SD²/10 + SD²/10), the spread of a difference of two ten-run means; same-seed runs that are not identical and correlate below 0.5; at most 10 of the 100 cross-device pairs beyond 2·√(SD_MPS² + SD_CUDA²); and a report that compares the CUDA seed-0 run with the MPS seed-0 baseline as `SAME_CONDITIONS`.

| | VOC, 1,002 images (CUDA) |
|---|---|
| Best val mAP50-95, seeds 0–9 | 45.42, 46.67, 46.86, 47.27, 46.30, 46.01, 47.44, 46.77, 46.33, 45.60% |
| Mean, standard deviation | 46.47%, 0.665pp (MPS 46.19%, 0.732pp) |
| Difference of the means | +0.28pp, within ±0.63pp |
| Cross-device pairs beyond 1.98pp | 4 of 100 |
| Seed-matched correlation | 0.76; no pair identical |

Four of the five expectations were met. The two devices give the same spread, their means differ by less than the seeds explain, and 4 of 100 cross-device pairs fall outside the limit, about what seed noise alone gives. With `seed_sd` 0.00732 the report gives the CUDA seed-0 run against the MPS seed-0 baseline `SAME_CONDITIONS`, a gap of +0.7pp within the seed spread (±2.07pp), and shows the training device without making it a condition. The correlation was not met: the same seed on the two devices gives different runs that are still alike (0.76; seed 0 is the lowest on both), so the seed carries partly across devices, and for two runs of one seed on different devices the 2√2 limit is wider than needed. Seeds 6 and 8 had their best at epoch 1 on CUDA (47.44% and 46.33%, ending at 46.57% and 46.27%); the last-epoch values give the same verdicts (+0.20pp shift, 5 of 100 pairs, correlation 0.72). This is one setup on two devices that also differ in torch version, and ten seeds give the correlation a wide range. No run was retrained or dropped.

## 14. Calibration of the saturation prediction interval

The holdout interval of yolov8n seed 0 (section 8) was 0.25pp wide and missed by 0.44pp, and yolo11n seed 1 alone gave one 0.42pp wide that missed by 0.29pp. A design fixed a corrected rule and its test before training. On simulation only (the yolo11n VOC curve with normal noise of 0.35 or 0.73pp at each scale, 200 draws each), the current 90% interval held 51–61% of held-out runs with one run per scale and 82–84% with two. Widening it about the prediction by t(0.95, n − 3)/z(0.95), n being the runs fitted, gave 89–90% with two runs per scale, but with one it still held only 83–87% at about 5pp wide. The rule fixed was: no prediction interval unless every fitted scale has at least two runs, and otherwise the widened interval. It was to be adopted only if, on new runs, at least 8 of the 10 held-out runs of the five disjoint seed pairs fell inside it, with at least three pairs fitting.

The new runs are yolo11n on the four larger VOC scales with seeds 0–9 on CUDA (RTX 5060 Ti), with the same files (hash matched) and arguments as the scaling runs; the 1,002-image scale uses the ten CUDA runs of section 13.

| | 1,002 | 2,004 | 3,007 | 4,009 | 5,011 images |
|---|---|---|---|---|---|
| Mean best val mAP50-95, ten seeds | 46.47% | 49.63% | 50.99% | 52.18% | 52.84% |
| Standard deviation over seeds | 0.67pp | 0.61pp | 0.44pp | 0.34pp | 0.48pp |

| Expectation | Outcome |
|---|---|
| Current interval, one seed: under 80% of held-out runs inside | Met on one case: the fit without the largest scale succeeds for seed 0 only, which misses by −1.31pp with a 1.54pp interval |
| Primary: corrected interval, five disjoint pairs, at least 8 of 10 inside | Not checkable: the fit succeeds for 1 pair ((0, 1), 1 of 2 inside). The rule was not adopted |
| Corrected interval, all 45 pairs: 80–97% inside | Met: 21 of 24 held-out runs (87.5%) over the 12 pairs that fit |
| Corrected interval, ten seeds: at least 8 of 10 inside | Not checkable: 82 of 400 bootstrap refits fail, above the limit of 80 |

The rule is not adopted, and nothing was retrained, dropped or changed. After the outcome was recorded, the current interval was found to hold 19 of the same 24 runs (79%); the 45 pairs share seeds and only fits that succeed are counted, so this does not show the corrected rule is calibrated. Across all four sets of real runs, three of the four one-seed holdouts that fitted missed (yolo11n seed 1, yolov8n seed 0, and seed 0 here).

The larger finding is how much the estimate depends on which seeds are trained. It is given for 3 of the 10 single seeds and 19 of the 45 pairs, every refusal `unstable_fit`; the pairs that get one put A∞ between 54.2% and 66.2% (median 57.6%). With all ten seeds it is given: A∞ 64.6% (57.6–84.5%), D* outside the supported range. That A∞ is above the interval of the two MPS seeds in PRD §12.2 (54.8%, 52.8–59.9%), which by this evidence was a favourable pair: its holdout prediction (+0.35pp) is one draw, not a measured accuracy. Of the 19 pairs with an estimate, 18 have an A∞ interval holding the ten-seed value, so the parameter intervals were not shown to be too narrow; they are wide. The spread across seeds falls from 0.67pp at 1,002 images to 0.34pp at 4,009. These runs are on CUDA and the PRD pair on MPS; section 13 found no device effect beyond the seed at 1,002 images, but the larger scales were not compared across devices.

## 15. D* across seeds

Section 14 left open why the estimate depends so much on the seeds. On its runs (seeds 0–9, used here for development only) every one of the 19 seed pairs with an estimate has a 90% bootstrap interval of D* that leaves the supported range, 1,002 to 20,044 images (4 × the largest scale): from 2,330–9,192 images to 21,284 or far beyond. The report drops an interval that leaves the range and shows the point alone, so 14 pairs get a bold D* of 3,970–17,717 images with no interval and 5 get "> 20,044 images", while the ten seeds together give a fitted D* of 65,713. The intervals looked reliable: 18 of the 19 contain 65,713. A rule was fixed before training: show D* as now only when its interval lies inside the supported range, as "> 20,044" or "< 1,002" when the whole interval lies beyond one end, and otherwise as `UNKNOWN` with the clipped interval as the reason. It was to be adopted only if, on new seeds, more than half the pairs with an estimate have an interval leaving the range and at least 80% of the intervals contain 65,713.

The new runs are yolo11n on the five VOC scales with seeds 10–19 on CUDA, with the same files (hash matched) and arguments.

| Expectation, on the 29 of 45 new pairs with an estimate | Outcome |
|---|---|
| More than half have an interval leaving the range | Met: 22 of 29 |
| The point D* shown spans more than a factor of 4 | Met: 2,416 to 43,247 images, a factor of 17.9 |
| Primary: at least 80% of the intervals contain 65,713 | Not met: 19 of 29 (66%) |

The rule was not adopted. Its gap is the intervals that stay inside the range: the 7 pairs it would still show as a point all exclude 65,713, with intervals such as 1,930–3,486 images for seeds 17 and 18 and 2,301–6,069 for 18 and 19, and 6 of the 7 include seed 18. Two seeds that both bend early give a narrow interval that is wrong. Seeds 10–19 together give D* 11,751 (5,588–124,618) and A∞ 57.9% (55.2–67.1%), which the report then showed as 11,751 without its interval (section 16 replaced the fitted D*); 25 of the 29 pair intervals contain it. The two sets of ten seeds differ by a factor of 5.6 in D* (65,713 and 11,751), each inside the other's interval. On this setup, five scales from 1,002 to 5,011 images do not determine D* even with ten seeds, and a two-seed D* or its interval is not a number to act on. Nothing was retrained, dropped or changed.

## 16. D* from the measured doubling gain

Sections 14 and 15 show that the fitted D* is not determined on five VOC scales even with ten seeds, while the report showed a bold point. Development used the VOC seeds 0–19 of those sections. The fit on all twenty gives D* 22,533 images (9,393–304,483). Every rule that trusts the D* interval failed against it: on the 190 seed pairs and 120 random seed triples, every claim whose 90% interval lies inside the supported range [1,002, 20,044] excludes 22,533 (pairs 14 of 14, triples 8 of 8), also with a leave-one-seed-out check (6 of 6, 6 of 6) or a width limit, upper/lower ≤ 3 (5 of 5, 2 of 2). Intervals land in range only when the seeds bend early (seeds 18, 17 and 7). A rule that reads only the runs made no contradicted claim:

- Rule M: let Dmax be the largest scale and Dh the largest scale at most Dmax/2, with at least 2 runs at each. The gain per doubling is g = (mean A(Dmax) − mean A(Dh)) / log2(Dmax/Dh), with a 90% t interval (pooled two-sample standard error, n_h + n_m − 2 degrees of freedom). If its lower end exceeds epsilon, D* is beyond the data; if its upper end is below epsilon, D* is below Dmax; otherwise D* is `UNKNOWN` (`undetermined_d_star`). The fitted D* is not shown.

On the twenty seeds it gave the "beyond" statement for 118 of 190 pairs, 111 of 120 triples, both sets of ten and all twenty, never the other, and left the rest undetermined; the twenty seeds gain 2.09–2.50pp per doubling. Only one direction could be seen.

Expectations, fixed before the new runs were trained:

| Expectation | Outcome |
|---|---|
| 1. With all ten seeds, M gives a determinate statement | Met: 4.30pp per doubling (90% 3.85–4.76), beyond the data |
| 2. Primary: at most 3 of the 45 seed pairs say the opposite of the ten seeds | Met: none; all 45 say the same, lowest lower end 1.10pp |
| 3. Secondary: the report as it was shows, for at least one pair, a point D* on the wrong side of 1,027 | Not met: no point at or below 1,027 |
| 4. Record how many pairs M leaves undetermined, the ten-seed g, and what the report as it was shows with ten seeds | 0 pairs; g as in 1; "> 4,108" (fitted D* 23,003, 90% 8,451–100,653, A∞ 89.2%) |
| 5. Adopt M only if 1 and 2 are met | Adopted |

The new runs are yolo11n on the Ultralytics african-wildlife dataset: the 1,027 train images sorted and shuffled with seed 0, nested subsets of 64, 128, 256, 513 and 1,027 images, validated on all 220 val images, imgsz 320, 30 epochs, seeds 0–9 on CUDA, 50 runs. The counts first written in the plan, 1,052 and 225, came from the dataset's documentation; the desktop stopped before training when the zip held 1,027 and 220, and only the counts and scales were changed. The best mAP50-95 means are 51.04, 59.70, 66.16, 71.08 and 75.39% (seed SD 2.70, 0.98, 0.81, 0.57 and 0.60pp); seed 0 at 64 images peaks at epoch 1.

The report as it was gives no estimate for 22 of the 45 pairs (`unstable_fit`), "> 4,108" for 20, and a point for 3: 2,943, 3,810 and 4,059 images (seeds 6 and 7, 6 and 9, 2 and 6). Those three lie below the ten-seed fit's interval, 8,451–100,653, as in section 15, but above 1,027, so expectation 3 was not met.

One wording was changed after validation, from the definition and not from the runs. The frozen rule said "D* > Dmax" when the doubling still gains more than epsilon, but the doubling measured starts at Dh: a gain above epsilon from Dh shows D* > Dh, not beyond Dmax. The report says "> Dh" (here > 513, on the VOC scales > 2,004). A gain below epsilon is stated as "< Dmax", which the frozen "<= Dmax" covers. Which sets get a statement is unchanged, so every count above stands. Both statements assume that the gain per doubling shrinks as data grows, the shape the curve itself assumes.

After review, two things were added that do not change any count above. Every pair of repeated scales is now read with the same assumption: a pair (a, b) whose interval lies above epsilon puts D* above min(a, b/2), below it puts D* below max(a, b/2), and when those bounds cross, the gains do not shrink and D* is `UNKNOWN`. A synthetic case made that necessary: means of 48.50, 49.75, 50.00, 50.85, 50.90 and 51.40% at 40 to 200 images gave "> 80" from 80 to 200 images although 80 to 160 had gained 0.90pp, below epsilon. On the real runs here the check withholds none of the 168 statements (45 wildlife pairs and the ten seeds, 118 VOC pairs and the twenty seeds, the KITTI, yolo11s and yolov8n pairs). And an interval end equal to epsilon now gives no statement; in floats, 0.9pp against epsilon 0.009 had counted as above.

M treats the runs at the two scales as independent samples. These runs share seeds across scales, and pairing them by seed gives fewer statements, mostly from the lost degrees of freedom: 29 of 45 wildlife pairs and 69 of 190 VOC pairs instead of 45 and 118, still with none contradicted. The input does not say whether seeds correspond across scales, so the rule stays as fixed. The 45 pairs reuse ten seeds and are not 45 independent checks.

M does not need the curve. On the earlier cases it gives D* > 2,004 for the PRD §12.2 VOC pair and for the yolo11s and yolov8n pairs, whose curves are `unstable_fit` (section 8), and D* > 2,394 for the KITTI pair (section 12); a single seed gives no statement, since one run per scale has no spread. Nothing was retrained, dropped or changed.

## 17. D* below the data, and gains near epsilon

Section 16 saw only the "> Dh" statement, with a gain four times epsilon. To see the other side, layers of yolo11n were frozen so that more data gains less. The subsets, val images and arguments are those of section 16. Both registrations were fixed before their runs.

A pilot (`freeze` 10, 22 and 23, seeds 0 and 1) was to pick a setting whose gain from 256 to 513 images was at most 0.5pp per doubling, and one near 1pp. It gained 4.18, 2.06 and 1.79pp; even with only the Detect head training (`freeze=23`), 513 to 1,027 images gained 1.59pp. No setting qualified, so on this dataset the default epsilon of 1pp cannot be tested on this side, and that test stopped there.

epsilon is a user setting. A second registration kept `freeze=23` and set epsilon from the pilot: 3pp, about 1.2pp above the pilot's gain, and 2pp, about 0.2pp above it. It tests whether M reads the "< Dmax" side correctly when epsilon is above the gain, not M at the default. Seeds 10–19 were trained, 50 runs. Statements use only 64–513 images (Dmax 513, Dh 256); the 1,027-image runs are held out. The ten-seed means are 66.53, 69.26, 71.53, 72.91 and 74.51% (seed SD 1.13, 0.78, 0.52, 0.47 and 0.53pp). The ten seeds gain 1.37pp per doubling from 256 to 513 images (90% 0.99–1.75) and 1.60pp from 513 to 1,027 (1.22–1.99): the gain did not shrink on average, within overlapping intervals.

| Expectation | Outcome |
|---|---|
| 1. epsilon 3pp: the ten seeds say "< 513" | Met |
| 2. epsilon 3pp: at most 3 of the 45 seed pairs say the opposite | Met: 30 say "< 513", 15 nothing, none "> 256" |
| 3. epsilon 3pp: the held-out doubling, 513 to 1,027, does not lie above epsilon | Met: lower end 1.22pp |
| 4. epsilon 2pp: at most 3 of the 45 pairs say the opposite of the ten seeds ("< 513") | Met: 14 say "< 513", 31 nothing, none "> 256" |
| 5. epsilon 2pp: the held-out doubling does not lie above epsilon | Met: lower end 1.22pp |
| 6. "< Dmax" counts as validated, for epsilon above the gain, only if 1–3 are met | Validated |

With all five scales, the ten seeds say "< 1,027" at both values. The consistency check withheld nothing.

Outside the expectations, at the default epsilon of 1pp: the ten seeds over 64–513 images say nothing (0.99–1.75 contains 1pp), 4 pairs say "> 256", and 1 pair says "< 513". That pair, seeds 11 and 12, gained 0.43pp (90% 0.30–0.55): both seeds reached 72.0% at 256 images and 72.4–72.5% at 513, so their spread (SD 0.04pp) is far below the ten-seed SD at those scales (0.52 and 0.47pp), and the interval is narrow by chance. The same pair then gained 1.96pp (1.42–2.50) from 513 to 1,027 images, and the ten seeds 1.60pp (1.22–1.99). Under M's own assumption that gains shrink, the next doubling should have gained less than epsilon: the statement is wrong. One pair of 45, and the pairs share seeds. Two runs per scale estimate the spread poorly, and M has no guard against a spread that is small by chance. M was not changed on these runs; section 18 tests a change on new ones.

## 18. A spread pooled over every repeated scale

Section 17's wrong statement came from two runs that agreed by chance at both scales. Candidates were compared on runs already seen (VOC seeds 0–19, wildlife seeds 0–9, `freeze=23` seeds 10–19): statements from every scale but the largest, on every subset of 2, 3 and 4 seeds, at epsilon 0.25 to 5pp in steps of 0.25. A statement counts as wrong when all seeds of the dataset, at the same epsilon, contradict it: "< Dmax" when the gain over the same doubling or the held-out one lies above epsilon, "> Dh" when the gain over the same doubling lies below it.

| Candidate | Statements | Wrong "<" | Wrong ">" |
|---|---|---|---|
| M, spread from the two scales of the doubling | 99,684 | 21 | 10 |
| MP, spread pooled over every repeated scale | 96,929 | 11 | 0 |
| Pooled over the three largest repeated scales | 100,235 | 18 | 6 |

Requiring 3 runs at both scales leaves the errors of VOC triples and quadruples as they are and takes every statement from pairs. MP was fixed as the candidate: s² = Σ(nᵢ − 1)sᵢ² / Σ(nᵢ − 1) over every scale with at least 2 runs, with Σ(nᵢ − 1) degrees of freedom; everything else as M. Then 100 new runs were trained on the subsets of section 16: `freeze=22` with seeds 10–19 (A) and `freeze=23` with seeds 20–29 (B), analysed the same way on pairs and triples.

| Expectation, fixed before training | Outcome |
|---|---|
| 1. MP makes fewer wrong statements than M | Met: 6 against 9 |
| 2. MP makes at least 85% as many statements as M | Met, narrowly: 3,739 of 4,360 (85.8%) |
| 3. MP replaces M only if 1 and 2 are met; on a tie M stays | Adopted |

The margin is small. Every wrong statement is "< 513" in B at epsilon 1.5pp. On seed pairs, the case this was meant to fix, both rules make 3, on different pairs; on triples M makes 6 and MP 3. A check made afterwards, not registered, shows that M with a wider interval (one-sided level 0.975 instead of 0.95) makes 3,724 statements with 5 wrong: on these runs MP is better by being more cautious, not by estimating the spread better.

What fails in B is the assumption that gains shrink, not the interval. The ten seeds gain 1.15pp per doubling from 256 to 513 images (90% 0.78–1.52) and 1.91pp from 513 to 1,027 (1.59–2.22), and all twenty `freeze=23` seeds 1.26pp (1.01–1.51) and then 1.75pp (1.51–2.00). A gains 1.75pp (1.40–2.11) and then 1.53pp (1.13–1.92). All seeds train on the same nested subsets, so which images a size adds is a possible cause, not tested here (section 19 tests it); if it is, more seeds do not help. The report now says that "< Dmax" holds if the gain per doubling does not grow again with more data.

With MP the earlier figures become, by the same runs: section 16, the ten wildlife seeds 4.30pp (3.26–5.34), 36 of 45 pairs "> 513" and 9 nothing, 166 of 190 VOC pairs "> 2,004" and 24 nothing, still none opposite; the noisy 64-image runs widen the wildlife interval, and more degrees of freedom narrow the VOC one. The KITTI, VOC, yolo11s and yolov8n pairs keep their statements. Section 17, the ten seeds 1.37pp (0.79–1.95) with "< 513" at 2 and 3pp, 25 pairs at 3pp and 4 at 2pp instead of 30 and 14, over all five scales "< 1,027" at 3pp and nothing at 2pp, and at 1pp no pair says "< 513" (1 says "> 256"). The consistency check, which reads each pair with the spread of its own two scales as before, withholds none of the 207 statements at the default epsilon.

A later review showed that the check left out the stated gain itself, whose spread is pooled, so a statement could contradict a pair it was checked against. The stated gain now takes part. On every subset of 2 and 3 seeds of the runs of sections 15 to 18, and on the KITTI, VOC, yolo11s and yolov8n pairs, with and without the largest scale, at epsilon 0.25 to 5pp, no statement changes, so the figures above stand.

A second review showed the other half of the same gap: the earlier pairs were still read only with the spread of their own two scales, so a pair that the pooled spread puts below epsilon could pass unnoticed while the statement used that spread. With means of 50.0, 50.5 and 52.3% at 50, 100 and 200 images, two runs each and a standard deviation of 0.2pp, the report said "> 100" although 50 to 100 images had gained 0.03 to 0.97pp by the pooled spread. Each pair is now read with both spreads. On the same subsets this withholds 42 of 52,137 statements and none at the default epsilon. Of the 3,739 statements compared above it withholds 2, and the 6 wrong ones remain. In a simulation of normal runs (1,500 draws each, not registered) with gains of 0.5, 0.5 and 1.8pp, two runs at each of four scales and a standard deviation of 0.4pp, wrong statements fall from 10.5% to 4.6% of draws; with shrinking gains no statement was lost.

The same review pointed out that pooling assumes an equal spread at every scale. A simulation of normal runs (40,000 draws each, not registered) gives how often the pooled 90% interval of the top gain holds the true gain:

| Standard deviation at the four scales | 10 runs each | 10, 10, 2, 2 runs | 3 runs each | 2 runs each |
|---|---|---|---|---|
| 0.5, 0.5, 0.5, 0.5pp | 90% | 90% | 90% | 90% |
| 0.25, 0.25, 0.5, 0.5pp | 81% | 66% | 81% | 82% |
| 0.1, 0.1, 0.5, 0.5pp | 76% | 44% | 75% | 75% |
| 1.0, 1.0, 0.5, 0.5pp | 99% | 100% | 98% | 97% |

The spread of the top two scales alone holds it in about 90% everywhere. In the recorded runs the small scales vary more, not less: from 0.63pp at 1,002 VOC images to 0.42pp at 5,011, and 1.1 to 2.7pp at 64 wildlife images against 0.3 to 0.6pp at 1,027. With those spreads the pooled interval holds the true gain in 90 to 99.9% of draws, so here it withholds statements rather than making wrong ones. A project whose small scales vary less would get intervals that are too narrow.

The interval is therefore now the wider of the pooled one and that of the two scales alone. Both have the same centre, so a statement needs both to exclude epsilon: statements can only be withheld, never added or reversed. This was chosen on runs already seen; section 23 validates it on new ones with criteria fixed in advance. On the subsets above:

| | Pooled spread | Wider of the two |
|---|---|---|
| Statements, epsilon 0.25 to 5pp | 52,095 | 48,686 |
| Wrong statements | 32 | 25 |
| Of these, in arms A and B without the largest scale | 6 of 3,737 | 3 of 3,598 |
| Statements at the default epsilon, two seeds (748 readings) | 404 | 322 |
| Statements at the default epsilon, two or three seeds (3,988 readings) | 2,934 | 2,680 |

In arms A and B it makes 82.5% as many statements as M (3,598 of 4,360), below the 85% that expectation 2 required of MP, so it would not have been adopted under that criterion. It is used because of the failure it removes. In a simulation of normal runs (3,000 draws each, not registered) with a top gain of 0.9pp, epsilon 1pp and standard deviations of 0.1, 0.1, 0.5 and 0.5pp, wrong "> Dh" statements fall from 21.8% to 3.8% of draws with 10, 10, 2 and 2 runs, and from 8.9% to 3.8% with 2 runs each; over all nine settings tried with that gain they are at most 3.8%. The cost is largest where the pooled spread helped most: with a top gain of 2.2pp and an equal standard deviation of 0.5pp, correct statements fall from 63.6% to 43.5% with 2 runs each and from 85.2% to 75.9% with 3.

With the wider interval the figures above become: the ten wildlife seeds, 36 of 45 pairs and the KITTI, VOC, yolo11s and yolov8n pairs as before; 115 of 190 VOC pairs "> 2,004" and 75 nothing; section 17, the ten seeds as before, 20 pairs "< 513" at 3pp and 4 at 2pp, and at 1pp no pair says anything. "< Dmax" never occurs at the default epsilon in the 3,988 readings, so that side was not validated there by these runs; section 22 tests it. The consistency check withholds 52 of the 48,738 statements the wider interval would make, none at the default epsilon. The saturation bar and the saturation-point ranking are now withheld when the check finds a contradiction, which at the default epsilon happens in 1 of the 3,988 readings.

## 19. Whether the image draw makes the gain grow

In section 18 the gain per doubling grew with more data, which "< Dmax" assumes it does not, and every seed had trained on the same nested subsets (one shuffle, called the shared draw here). To test whether that draw is the cause, 300 new runs with `freeze=23` and seeds 100–159 were trained: for each seed, the 256 and 513 images of the shared draw, the first 256 and 513 of the 1,027 train images shuffled with that seed, and all 1,027 images, which both share. Growth is the gain per doubling from 513 to 1,027 images less the gain from 256 to 513, per seed. The criteria and the analysis were fixed before training: gains grow over new draws too if the 90% interval of the mean growth with new draws lies above 0; otherwise the draw is a cause if both the growth on the shared draw and its difference from the growth with new draws lie above 0.

| Mean over 60 seeds, 90% interval | Shared draw | New draw per seed |
|---|---|---|
| Gain per doubling, 256 to 513 images | 1.17pp (1.04 to 1.31) | 1.95pp (1.78 to 2.12) |
| Gain per doubling, 513 to 1,027 images | 1.66pp (1.54 to 1.78) | 1.69pp (1.56 to 1.83) |
| Growth | +0.48pp (0.27 to 0.70) | −0.26pp (−0.50 to −0.01) |

The difference in growth is 0.74pp (0.43 to 1.05), so the draw is a cause: the growth replicates on the shared draw and is absent with new ones.

This paragraph and the next were not registered, except the variance ratios, which were recorded without an expectation. The suspicion was that the shared 513 images teach less than others. They do not (+0.04pp against new draws, −0.11 to 0.18). The shared 256 images score 0.81pp higher than new draws (0.64 to 0.99), so the first doubling looks small. That is not an unusual draw: over seeds, new draws have 2.38 times the variance of the shared one at 256 images, a spread of about 0.59pp from the images alone, and the shared draw lies 1.4 times that above the mean. At 513 images the ratio is 1.16.

More seeds do not reveal this. At epsilon 1.5pp, the value of section 18's wrong statements, the tool's rule on all 60 seeds of the shared draw says "< 513" from the 256- and 513-image runs, and the next doubling then gains more than 1.5pp (1.52 to 1.79). With new draws the same rule says "> 256". The interval of repeats that share their images is about those images only.

The guide and the PRD now recommend repeats that change the images as well as the seed. How D* is computed is unchanged. The registered count of statements on seed pairs and triples, at epsilon 0.25 to 5pp, has 6 wrong of 633 on the shared draw and 1 wrong of 480 with new ones; no expectation was set for it, and new draws also give fewer statements, so it does not show that new draws make "< Dmax" more reliable.

This is one dataset, one model and one `freeze` setting, and the interval with new draws ends just below 0, so it does not show that gains never grow again. The draws come from one pool of 1,027 images: two draws of 513 share about half their images, and the 1,027 images are one draw that these runs cannot vary.

The image names of this dataset contain spaces, and the check that the runs of sections 16 to 18 used the same files split each list at spaces, so it compared names and not image contents. Before these runs every listed image and label (1,247 each) was compared with the bytes of the dataset zip, in the same folder, and all matched.

## 20. Whether the convergence verdict calls for more epochs

`NOT_MET` at the end of a finished run reads as "train longer", and the report said so. All 130 recorded 30-epoch runs checked beforehand (african-wildlife, KITTI and VOC) are `NOT_MET`, so the verdict had not yet told two setups apart. To test it, yolo11n was trained for 30, 60, 120 and 240 epochs on all 1,027 african-wildlife train images and on the 1,002-image VOC scaling split, seeds 200–211, with early stopping off and everything else as in sections 13 and 16: 96 runs. Up to three ran at once on the GPU, after three known runs trained that way came out identical to the same runs trained alone. The gain of a step is the best mAP50-95 at twice the epochs less the best at the shorter length, per seed. The criteria were fixed before training: a step helps if the 90% interval of its mean gain lies above 1pp and gives little if it lies below; if at least half of the runs are `NOT_MET` where doubling gives little, the verdict does not say that a longer schedule helps.

| Step | Gain, 90% interval | Kind | `NOT_MET` |
|---|---|---|---|
| african-wildlife, 30 to 60 epochs | +1.11pp (0.71 to 1.50) | unclear | 12 of 12 |
| african-wildlife, 60 to 120 | +0.73pp (0.42 to 1.03) | unclear | 12 of 12 |
| african-wildlife, 120 to 240 | −0.02pp (−0.39 to 0.35) | little | 8 of 12 |
| VOC, 30 to 60 | −2.24pp (−2.70 to −1.77) | little | 12 of 12 |
| VOC, 60 to 120 | −0.65pp (−1.06 to −0.25) | little | 12 of 12 |
| VOC, 120 to 240 | −0.10pp (−0.35 to 0.16) | little | 12 of 12 |

Where doubling gives little, 44 of 48 runs (92%) are `NOT_MET`, so the verdict does not say that a longer schedule helps. The second registered question, whether `MET` rules out a gain, could not be tested: no step lies above 1pp. Recorded without an expectation: judged without their last 10 epochs, 12, 12, 11, 12, 9 and 9 of the 12 runs of each step (in the order of the table) are `NOT_MET`, so leaving those epochs out does not repair the verdict; at 240 epochs 10 of 12 and 12 of 12 are `NOT_MET`.

What triggers it was looked at afterwards and was not registered. Ultralytics stops mosaic augmentation 10 epochs before the end, which is also where the rule's window starts. In the longer schedules accuracy drops there and recovers inside the window, and this rise alone gives `NOT_MET`, without beating the earlier best by more than the rule's 0.2pp: 3 of the 12 such verdicts on african-wildlife at 60 epochs and all of them at 120 and 240; on VOC 10 of 12 at 60 epochs and all at 120 and 240. At 30 epochs all 24 runs set a new best in the window as the schedule ends, 23 of them by more than 0.2pp, on VOC too, where 60 epochs score lower. So removing the mosaic effect alone would not turn the verdict into advice. Which part of the end of a schedule lifts accuracy, the falling learning rate or the images without mosaic, was not separated.

A shorter window does not leave the recovery out. With `window` 5, 40 of the 72 runs of 60, 120 and 240 epochs are `NOT_MET`, 30 of them without beating the earlier best by more than 0.2pp, although mosaic had stopped 5 epochs before the window. The report therefore names the end of mosaic as a possible cause when the window starts less than 10 epochs after it. The runs end 10 epochs after mosaic stops, so how long the recovery lasts beyond that is not known.

The report no longer advises more epochs on `NOT_MET` or on a best at the last epoch. It names the end of the schedule as a possible cause and says to compare with a longer schedule. How the verdict is computed is unchanged; a better rule was not looked for on these runs and would need its own.

This does not show that longer schedules do not help: on african-wildlife they gain up to 120 epochs, by about 1pp or less a step. It covers one model, one image size and two datasets of about 1,000 images, and new runs from the start, not a run continued from its last checkpoint. The 12 runs of a step share a setup, so the shares describe six setups, not 72 independent trials.

## 21. Whether a longer schedule changes the gain behind D*

Every check of D* above used 30-epoch runs, while a user may train the final model longer. D* is read from the gain per doubling between two data scales, so it changes only if a longer schedule moves the two by different amounts. To test it, yolo11n was trained for 30 and 60 epochs on 256, 513 and 1,027 african-wildlife images (48 seeds, 300–347) and on 1,002 and 2,004 VOC images (24 seeds, 300–323), early stopping off and everything else as in section 20: 384 runs. Each seed has its own nested image draw, the same at both lengths. The criteria and the analysis were fixed before training: on each dataset, the change of the gain between the top two scales is small if its 90% interval lies within ±0.5pp, half the default epsilon, and otherwise depends on the schedule if its 95% interval excludes 0. A first draft with 12 seeds was dropped because a true change of 0 would have stayed undetermined in about 91% of simulated cases.

| Gain per doubling | 30 epochs | 60 epochs | Change, 90% interval | Verdict |
|---|---|---|---|---|
| african-wildlife, 513 to 1,027 images | 3.64pp | 3.50pp | −0.14pp (−0.44 to 0.16) | small |
| VOC, 1,002 to 2,004 images | 2.55pp | 2.72pp | +0.18pp (−0.17 to 0.52) | undetermined |

Together this is undetermined: VOC misses the limit by 0.02pp, and the limit was not moved. As registered, nothing in the report or the guide changes because of these runs. The expectation for VOC, that the smaller set loses more from the longer schedule and the gain rises, is not confirmed.

Recorded without an expectation: 60 epochs moved the best value by about the same at every scale, up on african-wildlife (+1.02, +0.99 and +0.85pp from the smallest scale to the largest) and down on VOC (−1.77 and −1.60pp). The gain from 256 to 513 images changed by −0.04pp (−0.47 to 0.39). At the default epsilon all seeds together say "> 513" and "> 1,002" at both lengths. At epsilon 0.25 to 5pp, separate seed pairs and triples of the 30-epoch runs make 560 statements with the pooled interval used when this was registered; the gain of all seeds contradicts 10 of them at 30 epochs and 9 at 60. With the wider interval of section 18 they make 490, contradicted 8 and 7 times. On african-wildlife the smaller scales again vary more: 1.04, 1.14 and 0.59pp at 30 epochs, 1.03, 0.92 and 0.58pp at 60.

This does not show that the schedule never matters: on VOC a change of about 0.5pp stays open. The gains are 2.5 to 3.6pp, so a change of that size could not have turned a statement at the default epsilon, and no setup near epsilon was tested. It covers one model, one image size and twice the epochs, not four times. The 1,027 african-wildlife images are the same for every seed.

Designing this showed a mistake in the guide, which is corrected whatever the verdict: for unconverged runs it suggested repeating the smallest and the largest scale with a longer schedule, but D* is read from the largest scale and the largest one at most half of it.

## 22. "< Dmax" at the default epsilon

At the default epsilon of 1pp the "< Dmax" statement had never occurred in the recorded runs (section 18), so it had not been checked there. This tests it on a doubling that the statement does not see: when the runs up to 5,011 images say "< 5,011", does going to 10,022 gain less than 1pp?

A pilot looked for a setting with a small enough gain: `freeze` 10, 22 and 23 on 1,252, 2,505 and 5,011 VOC2007 images, seeds 400–402, 27 runs. The rule fixed before it took a setting whose larger gain was at most 0.7pp per doubling, or else the smallest one below 1pp. None qualified.

| Pilot, gain per doubling | 1,252 to 2,505 images | 2,505 to 5,011 images |
|---|---|---|
| `freeze=10` | 2.27pp | 1.51pp |
| `freeze=22` | 1.30pp | 1.22pp |
| `freeze=23` | 1.11pp | 0.54pp |

The last gain of `freeze=23` was the first below 1pp, but VOC2007 has no larger scale to hold out. A second design therefore added VOC2012 (16,551 images in all) and held out 10,022 images, with `freeze=23` because of that result. Its criteria and scripts were fixed before training. Because the setting was picked after seeing its gain, a gate came first: three seeds (500–502, not used again) had to gain at most 0.8pp from 2,505 to 5,011 images. They gained 0.785pp, a narrow pass. The validation is 24 new seeds (510–533) at four scales, 96 runs, each seed with its own nested draw.

| Images | Mean mAP50-95 (seed SD) | Gain per doubling from the row above, 90% interval |
|---|---|---|
| 1,252 | 57.50% (0.20pp) | |
| 2,505 | 58.41% (0.26pp) | 0.91pp (0.81 to 1.01) |
| 5,011 | 59.13% (0.26pp) | 0.72pp (0.60 to 0.84) |
| 10,022, held out | 59.66% (0.18pp) | 0.53pp (0.46 to 0.60) |

The 24 seeds at the first three scales say "< 5,011", and the held-out interval lies below 1pp: the statement holds. The rule was not changed.

Few repeats rarely say anything at this gain. Of 26 separate groups of two, three and four seeds, 4 say "< 5,011" at 1pp and 22 say nothing. At epsilon 0.25 to 3pp the same groups make 192 "<" statements, none contradicted by the held-out gain, and 18 ">" statements, none contradicted by the gain of all seeds from 2,505 to 5,011 images. The groups share one setup, so these counts are not independent evidence.

The design has a gap that was found after the runs: it read the rule directly, while the report asks for at least four data scales by default (`min_sizes`) and answers `insufficient_scales` on these three. So the rule was checked, not a report on these runs. With a made-up fourth scale of 626 images, 1.2 or 2pp below the 1,252-image mean, the 24 seeds still say "< 5,011" while its SD is at most 1.0pp, and nothing at 1.3pp; this was not fixed in advance.

This is one model, one dataset and a setup where only the Detect head trains, which is not how most models are trained. It shows one case in which the gain kept shrinking, not that it always does (section 19 has one where it grew on a shared draw).

## 23. The wider interval on new runs

The wider of the two intervals behind D* (section 18) was chosen on runs already seen. This asks, on new runs of ordinary training, whether it misses the true gain in at most the 10% of cases its level allows, and what it costs. That it does better than the two-scale interval is not a finding: it has the same centre and contains it, so it can never miss more.

The runs are yolo11n without frozen layers on VOC2007 and VOC2012 (16,551 images), 48 new seeds (600–647) at five scales, 240 runs, each seed with its own nested draw. The criteria, the scripts and the rule's file were fixed before training. The rule reads the first four scales, as many as the report needs; 10,022 images are held out.

| Images | Mean mAP50-95 (seed SD) | Gain per doubling from the row above, 90% interval |
|---|---|---|
| 626 | 44.57% (0.83pp) | |
| 1,252 | 47.20% (0.68pp) | 2.63pp (2.40 to 2.86) |
| 2,505 | 49.77% (0.59pp) | 2.57pp (2.37 to 2.78) |
| 5,011 | 52.68% (0.53pp) | 2.91pp (2.76 to 3.06) |
| 10,022, held out | 55.67% (0.47pp) | 2.98pp (2.80 to 3.16) |

Every pair and every triple of the seeds was read. The true gain is taken as the mean gain of all 48 seeds from 2,505 to 5,011 images. Groups share seeds, so the 90% intervals below come from the 48 seeds, not from the number of groups.

| | 2 seeds, 1,128 groups | 3 seeds, 17,296 groups |
|---|---|---|
| Wider interval misses the true gain | 2.5% (0.6 to 4.4) | 2.4% (0.5 to 4.3) |
| Two-scale interval misses it | 8.5% (4.9 to 12.1) | 6.1% (3.2 to 9.0) |
| Statements at epsilon 0.25 to 5pp, as a share of those with the two-scale interval | 84.6% (79.0 to 90.1) | 91.4% (87.5 to 95.3) |
| Wrong statements among them, wider and two-scale (counted as in section 18) | 18 and 59 | 136 and 468 |
| Groups with a statement at 1pp, wider and two-scale | 66% and 73% | 98.8% and 99.4% |

| Criterion, fixed before training | Outcome |
|---|---|
| Validity: the upper bound of the misses is at most 10% for pairs and triples | Holds |
| Cost: the lower bound of the share of statements is at least 85% | Undetermined for pairs, acceptable for triples |

The rule stays as it is. At 1pp every statement is "> 2,505", as all 48 seeds say, and the held-out doubling agrees. The full report says the same for 13 of 24 separate pairs, with nothing for the other 11, and for all 16 separate triples.

The interval misses far less than 10%, so here it is wider than it needs to be. The two-scale interval was not shown to miss too often either, so these runs show that the wider one is safe, not that it was needed. The spread fell with more data, as in the earlier runs; the case the wider interval was made for, small scales that vary less than the top two, did not occur. In the simulations made before training such a case was the hardest to settle.

Six runs of five seeds score highest in their first epoch, probably from the COCO starting weights. The report flags all six and keeps them. Without those seeds the wider interval misses 2.9% of pairs and 2.5% of triples, a check not fixed in advance.

The gain grew although every seed had its own images. Per seed, the gain per doubling from 2,505 to 10,022 images is 0.35pp above that from 626 to 2,505 (90% 0.18 to 0.51; 33 of 48 seeds), a comparison not fixed in advance. So a shared draw, the cause found in section 19, is not the only possible one; what caused it here was not tested. It contradicts no statement at 1pp, all of which are "> 2,505", but "< Dmax" assumes that the gain shrinks, and new images for each seed do not guarantee that.

The report draws no saturation curve on separate groups of these runs (section 25 reads every pair). The fit is `unstable_fit` for all 24 separate pairs, all 16 separate triples and all 48 seeds, and for all 48 seeds also with the 10,022-image runs, so the saturation bar, A∞ and the held-out prediction are missing. With all seeds of each, 4 of the 7 recorded sets of ordinary training on at least 4 scales have no curve: yolo11s and yolov8n on VOC2007, KITTI, and this one.

A first version of the table counted 67, 145 and 515 wrong statements, against the mean gain of all seeds instead of its 90% interval.

This is one model, one dataset, one image size and 30 epochs. The gain did not come near 1pp by 10,022 images, so it says nothing about "< Dmax" in ordinary training.

## 24. YOLO datasets read as Ultralytics reads them

A review compared the data profile with what Ultralytics 8.4.226 itself reads, by running its own path, file and label functions on the same directories. Sixteen layouts that differ only in how the dataset is written showed these errors, none of which the tests or the earlier sections had caught:

| Layout | What the report did |
|---|---|
| Images that are symlinks inside the project, with their labels beside the links | Counted no labels and warned that they were missing. The split hash left the labels out, so after every val label was replaced a baseline was still compared as `SAME_CONDITIONS` |
| Train images in HEIC, AVIF or JP2, deleted since, or linked from outside the project | Left them out without a word: runs on up to 200 images were read as up to 100, and D* as "< 100" for "< 200" |
| A directory linked below a split | Counted none of its images |
| The `validation` key instead of `val` | Reported no val split, and no leak when train and val shared an image |
| `train: ../train/images`, as Roboflow exports it | Refused the dataset |
| `nc` without `names`; one image file as a split | Refused the dataset |
| A label line written more than once; two classes with one name | Counted every line; counted both classes as one |

After the change the layouts give Ultralytics' counts, except a label value within 1% outside [0, 1], which stays a format error. On 300 random datasets that mix these layouts with plain ones, the images, labels, empty and invalid label files of train and val and the instances per class equal Ultralytics' in all 300. The split hash is unchanged on the 36 of them that have no links and had one before. A file that cannot be read is now counted as unreadable, leaves the split without a hash, and makes a scaling run `unreadable_run`.

The layouts are in `tests/test_dataset_layouts.py` with the counts Ultralytics gave; the random datasets and the script that compared them are not kept. The comparison used one release on macOS and box and polygon labels, not pose labels. The image formats differ between releases: 8.2.0 to 8.4.0 read pfm and 8.4.226 does not, avif, heif and jp2 are read by 8.4.226 and not by 8.4.0, and heic by 8.3.40 and not by 8.3.0. The profile counts all of them, so a run whose release skipped such images is read at a larger scale than it was trained on.

## 25. What the saturation curve predicts, against runs it did not see

D* is no longer read from the fitted curve, but the report still took three things from it when this was tested: the gain from doubling the data, the ceiling A∞, and the images a target needs. The runs of section 23 test them without new training. A curve fitted on 626 to 5,011 images predicts the gain up to 10,022, and 48 runs were trained there.

The criteria and the script were fixed before any curve was read, but the runs were known: the gain did not shrink, which the curve assumes, so it was expected to predict too little. The groups are all 1,128 pairs and 1,128 triples drawn at random. Only groups for which the report draws the bar count, since a user sees no others.

| | 2 seeds | 3 seeds |
|---|---|---|
| Groups with a curve | 61 of 1,128 (5.4%) | 45 of 1,128 (4.0%) |
| Doubling interval (90%) misses the measured 2.98pp | 61 of 61 | 45 of 45 |
| Error of the doubling gain, median | −1.22pp | −1.08pp |
| A∞, median, and the median width of its interval | 61.6%, 27.5pp | 64.4%, 29.1pp |
| A∞ interval below the accuracy measured at 10,022 images | 0 | 0 |
| Range of images needed for that accuracy: given, and holding 10,022 | 25, 1 | 27, 0 |

| Criterion, fixed before the curves were read | Outcome |
|---|---|
| Doubling: at most 10% of the intervals miss the measured gain | Not checkable |
| Ceiling: at most 5% of the A∞ intervals lie below the accuracy measured at 10,022 images | Not checkable |

Both needed at least 100 groups with a curve for pairs and for triples, and neither has them. That limit was not moved, and this test did not change the report. On 2026-12-28 the curve's doubling gain and the images a target needs were taken out of it as product decisions: every doubling interval had missed, and one of 52 ranges of images held the actual number. The measured gain stays.

- **The refusal works here.** The report gives no curve for about 95% of the groups, nor for all 48 seeds together, and on these runs no curve is the right answer.
- **The curves that pass it are wrong about doubling.** Every interval lies wholly below the 90% interval of the measured gain. In simulations with a constant gain the few curves shown failed in the same way: only groups that look bent by chance get one.
- **A∞ is neither refuted nor supported.** Its intervals are too wide to say much.

Checks made afterwards, deciding nothing: separate code shows a curve for 633 of all 17,296 triples, and all 633 intervals lie below the measured gain, so triples missed the limit because only 1,128 were drawn. The groups are far from independent: a simple search finds only 7 pairs and 5 triples with a curve that share no seed.

Even a pass would have said little. In simulations the doubling interval missed 10 to 18% of the time where the curve was exactly right and bent enough to be shown for most groups, and the ceiling criterion held in every case, also where the curve was wrong. This is one model, one dataset and one doubling.

## 26. The seed limit when `seed_sd` comes from a few runs

A gap beyond 2√2 × `seed_sd` was shown as improved or worsened. That limit holds about 95% of normal noise only if `seed_sd` is the true standard deviation, and users estimate it from a few runs; the guide did not say how many. How often do two runs of one setup that differ only in the seed lie further apart than the limit, when `seed_sd` comes from k other runs of that setup?

The data are 692 recorded runs in the 30 setups above whose runs differ only in the seed (10 to 80 each; VOC, KITTI and african-wildlife, all yolo11n). For each setup and k, 20,000 random draws take k runs for `seed_sd` and two others as baseline and current run. Setups count equally, and the intervals resample the setups. Criteria and script were fixed before any rate was counted. For normal noise the rates follow from the t distribution, so the failure with 2 and 3 runs was expected; whether recorded runs follow it, from how many runs the limit is usable, and whether a t limit repairs it were open.

| Runs behind `seed_sd` | Normal noise | Beyond 2√2 × `seed_sd` | Verdict | Beyond √2·t(0.975, k − 1) × `seed_sd` |
|---|---|---|---|---|
| 2 | 29.5% | 29.6% (28.8–30.4) | Not usable | 5.2% (4.3–6.3) |
| 3 | 18.4% | 18.8% (17.8–19.9) | Not usable | 5.1% (4.4–5.9) |
| 4 | 13.9% | 14.4% (13.4–15.6) | Not usable | 5.0% (4.4–5.7) |
| 5 | 11.6% | 12.2% (11.2–13.3) | Not usable | 5.2% (4.5–6.0) |
| 6 | 10.2% | 10.6% (9.7–11.6) | Undetermined | 5.3% (4.5–6.1) |
| 8 | 8.6% | 8.9% (8.0–10.0) | Usable | 5.5% (4.6–6.6) |
| 10 (18 setups) | 7.7% | 8.7% (7.5–10.2) | Undetermined | 6.0% (5.0–7.2) |

| Criterion, fixed before the rates were counted | Outcome |
|---|---|
| Limit usable with k runs: the upper bound is at most 10%; not usable: the lower bound is above it | As in the table. No smallest number of runs was shown, since 10 is undetermined |
| Normal noise, k = 2, 3 and 5: the interval lies within 25% of the computed rate | Agrees |
| t limit, k = 2, 3 and 5: the upper bound is at most 8% | Holds |

The t limit costs sensitivity. How often a true gain, in multiples of the setup's standard deviation, lies beyond the limit (2√2 × `seed_sd` / t limit):

| True gain | 2 runs | 3 runs | 5 runs | 8 runs |
|---|---|---|---|---|
| 2 SD | 47 / 9% | 39 / 13% | 32 / 17% | 29 / 20% |
| 3 SD | 64 / 13% | 58 / 22% | 55 / 33% | 53 / 40% |
| 4 SD | 78 / 17% | 77 / 33% | 77 / 52% | 77 / 65% |
| 6 SD | 95 / 25% | 97 / 58% | 99 / 89% | 99 / 98% |

**Two setups.** The ranking compares setups that may state different numbers of runs, which the count above does not cover. Two rules were compared, with the choice fixed beforehand: pooled degrees of freedom (Welch–Satterthwaite) unless normal noise exceeds that limit in more than 8% of cases for some combination of 2, 3, 5 and 10 runs and standard deviations 1 to 10 times apart, otherwise the smaller number of runs. Pooling reached 11.8% (10 and 2 runs), so the smaller number is used: at most 4.9% on normal noise and 3.1% on pairs of different recorded setups with their means removed. It is wider than needed when both numbers are small, 0.7% with 2 runs each.

Reports now use the t limit when `seed_sd_runs` states the number, and otherwise say that `seed_sd` was taken as exact. Checks made afterwards, deciding nothing: a separate count through the tool's own function gives 29.6, 18.6, 12.3 and 8.9% for 2, 3, 5 and 8 runs, and resampling 8 families of setups in place of 30 setups keeps the picture. If the baseline is itself one of the k runs, 2√2 × `seed_sd` is exceeded a little less often: 27.2, 15.7 and 9.4% for 2, 3 and 5.

## 27. A drop between data scales that is only the seed

`data_scale_decline` fires when the mean accuracy at a larger scale is below the best mean of the smaller scales by more than 0.5pp, or by more than twice the spread of the repeats when every scale has repeats and that is larger. The report then gives neither the curve nor D*, and the causes it named did not include the seed. How often does that happen when only the seed, or the seed and the image draw, differs?

The data are 1,436 recorded runs in 49 setups of 10 to 80 runs each, all yolo11n: the 30 of section 26 and 19 whose repeats also draw their own images. Two counts of 20,000 draws each use them. In the first, runs of one setup are dealt to four or five made-up scales, so that nothing declines. In the second, six families of four or five real scales are moved to one mean, so that each scale keeps its own spread; lowering the last scale shows what is seen. A candidate rule was chosen on simulated noise only: the spread pooled over every repeated scale, with a one-sided 5% t limit divided over all pairs of scales, never below 0.5pp. Criteria and script were fixed before any rate was counted. For normal noise the failure with one and two runs per scale was expected.

| Scales × runs per scale | Current rule, one setup | Verdict | Current rule, real scales at one mean | Candidate, one setup | Candidate, real scales at one mean (highest family) |
|---|---|---|---|---|---|
| 4 × 1 | 73.0% (68.0–77.4) | Too often | 62.8% | calls nothing | calls nothing |
| 5 × 1 | 83.9% (78.9–88.0) | Too often | 86.0% | calls nothing | calls nothing |
| 4 × 2 | 19.4% (18.1–20.5) | Too often | 18.0% | 3.2% | 4.1% (5.3%) |
| 5 × 2 | 24.3% (22.7–25.6) | Too often | 27.8% | 3.0% | 6.2% (10.7%) |
| 4 × 3 | 7.7% (7.0–8.4) | Acceptable | 7.9% | 3.4% | 4.0% (5.4%) |
| 5 × 3 | 10.0% (8.8–10.9) | Undetermined | 14.4% | 3.3% | 7.4% (12.8%) |
| 4 × 5 | 1.3% (1.1–1.5) | Acceptable | 1.7% | 3.5% | 3.8% (5.5%) |
| Two scales run once, two run three times | 64.5% (58.8–69.8) | Too often | 52.6% | 3.1% | 5.7% (8.6%) |

| Criterion, fixed before the rates were counted | Outcome |
|---|---|
| Current rule, one setup: too often if the lower bound is above 10%, acceptable if the upper bound is at most 10% | As in the table |
| Candidate, two and three runs per scale: one setup (upper bound) and real scales (mean) at most 8%, and no family above 12% | Undetermined: one family is at 12.8% with 5 × 3 |
| Cost: with three runs per scale the candidate sees a 3pp drop in at least 80% of draws in ordinary training | Acceptable: 100% with four scales, 89% with five |

The limit of 12% was not moved, so the candidate was not adopted; section 28 tests a revised one. The family over it is african-wildlife, whose 64-image scale has a standard deviation of 2.70pp against 0.57 to 0.98pp at the others; the pooled spread is too narrow for that scale. A rule that handles this had to be judged on other runs, since these showed the problem.

As the criteria said beforehand, one part was changed at once. When no data scale has repeated runs, a drop is no longer called a decline: the report shows it as `data_scale_drop_unjudged`, names the seed as a possible cause and asks for at least 3 runs at every scale. The curve is still not fitted, and D* needs repeats anyway. The price is that a large drop between single runs is not called a decline either. Section 8 has an example: yolo11s seed 0 alone drops by 1.70pp from 1,002 to 2,004 images, and both seeds together by 0.39pp, within the tolerance.

The flat case is the hardest one. On the scales as recorded, where accuracy rises, the current rule fires in at most 0.9% of groups, except on VOC: 4.8% with one run per scale and 1.7% with two scales run once and two run three times. The false calls matter where accuracy levels off, which is where the question whether more data helps is decided. Checked afterwards, deciding nothing: a separate count through the tool's own function agrees, and in flat groups with a false decline D* would otherwise have been given in 45 to 81% (4 × 2), 63 to 100% (4 × 3) and 40 to 90% (5 × 3) of cases, depending on the family.

This is one model size, three datasets and one metric. The setups share seeds and images, so the intervals can be too narrow, and the drops were made by subtracting a constant.

## 28. A decline limit from the spread of the repeats

Section 27 left the rule for repeated runs open, because its candidate was too narrow for a scale that varies far more than the others. This tests a revised limit on new runs that include such scales.

The rule compares every pair of data scales that both have at least 2 runs. A drop is a decline when it exceeds both 0.5pp and t(1 − 0.05/c, f) × √(max(s², sᵢ²)/nᵢ + max(s², sⱼ²)/nⱼ), where s² is the variance pooled over the repeated scales, sᵢ² a scale's own, f the pooled degrees of freedom and c the number of pairs. A drop to or from a scale with one run is not judged. It was chosen on the runs of section 27 and on simulated noise.

The runs are yolo11n for 30 epochs on 64, 128, 256, 513 and 1,027 images, a new nested draw per seed: african-wildlife (seeds 700–747), VOC2007 (700–731) and KITTI (700–729, at imgsz 320, not 640 as in section 12), 550 runs. The criteria, the script and the limits of 8 and 12%, taken over from section 27, were fixed before training. Two known runs trained again came out identical. The counts are those of section 27: scales moved to one mean, and runs of one setup dealt to made-up scales, 20,000 draws each.

| Scales × runs per scale | Old rule, scales at one mean | New limit, scales at one mean (highest dataset) | New limit, one setup | A 3pp drop is seen, old / new |
|---|---|---|---|---|
| 4 × 2 | 23.1% | 2.9% (3.5%) | 2.2% (1.9–2.5) | 96 / 47% |
| 5 × 2 | 27.0% | 3.1% (3.6%) | 2.0% (1.7–2.2) | 92 / 43% |
| 4 × 3 | 9.9% | 3.1% (3.7%) | 2.4% (1.9–2.7) | 98 / 88% |
| 5 × 3 | 12.7% | 3.1% (3.5%) | 2.2% (1.8–2.5) | 91 / 76% |
| 5 × 5 | 3.3% | 2.6% (2.9%) | 2.2% (1.8–2.6) | 89 / 91% |
| Runs per scale 1, 1, 3, 3 | 80.6% | 3.4% (3.8%) | 3.5% (2.9–3.9) | 100 / 96% |
| 1, 1, 1, 3, 3 | 89.7% | 3.3% (3.6%) | 3.5% (2.9–3.9) | 100 / 96% |
| 3, 1, 1, 3, 3 | 90.4% | 3.0% (3.6%) | 2.7% (2.3–3.1) | 100 / 77% |
| 3, 3, 3, 3, 1 | 82.2% | 3.1% (3.7%) | 2.4% (1.9–2.7) | 100 / 3%: the lowered scale has one run and is not judged |

| Criterion, fixed before training | Outcome |
|---|---|
| Repeated designs: one setup (upper bound) and the mean of the datasets at most 8%, no dataset above 12% | Holds in all five |
| Designs with some scales run once: the same | Holds in all four |
| Cost: a 3pp drop is seen in at least 80% of draws with 4 × 3 and 50% with 5 × 3 | Acceptable: 88% and 76% |

The rule is therefore replaced. What it costs, and what these runs do not show:

- **Two runs per scale miss more than half of the 3pp drops.** This was not a criterion. So that such a drop is not passed over in silence, the report shows one within the limit as `data_scale_drop_within_spread`, with the limit, and asks for at least 3 runs at every scale. D* and the curve are then given as usual.
- **A scale with a wide spread hides drops.** With 5 × 3 a 3pp drop is seen in 39% of draws on african-wildlife, whose 64-image scale has a standard deviation of 3.07pp, against 97% on VOC and 92% on KITTI. The old rule saw 73%.
- **That the wider spread of a single scale has to be used was not shown here.** The pooled limit alone also stays below 8% in the five repeated designs, and only exceeds 12% on one dataset in one of the others. It failed on the runs of section 27.
- **A real plateau.** VOC levels off from 64 to 256 images (42.14, 41.75, 41.94%). On the VOC scales as recorded the old rule calls a decline in 1.6 to 14.4% of groups with repeats at every scale and in 31 to 64% with some scales run once, the new one in 0.5 to 1.5% and 0 to 2.5%.

Checked afterwards, deciding nothing: a separate count with the same seeds at every scale of a group gives 0.9 to 3.5% false declines, and at most 3.7% on either half of the seeds; the report's own function agrees with the script on 5,959 random groups.

This is one model size, and the drops were made by subtracting a constant.

## 29. D* from scales whose runs peak early

On the VOC runs of section 28 accuracy is flat from 64 to 256 images and then rises by about 2.4pp per doubling. Read on the scales up to 256, D* said "< 256" in 20 to 32% of groups, which is wrong. At 64 and 128 images every run was best at about its first epoch. The first idea was that such scales show the starting weights and not the data, so D* should be read without them.

That was tested on 288 new runs, 24 seeds with a new nested draw each, for 30 epochs: yolo11n on 32 to 1,027 images of VOC2007, and yolo11s on 125 to 4,008 images of VOC2007 and VOC2012. The rule, the criteria and the script were fixed before training. D* was read on the first 4, the first 5 and all 6 scales for 2,000 groups of 2, 3 and 5 seeds; the larger scales say whether a statement is true. A scale peaks early here when more than half of the runs in the group do.

| Images, yolo11n | 32 | 64 | 128 | 256 | 513 | 1,027 |
|---|---|---|---|---|---|---|
| Mean best mAP50-95 | 42.20% | 42.08% | 41.63% | 41.81% | 44.65% | 47.05% |
| Runs that peak early | 24 of 24 | 24 | 24 | 1 | 0 | 0 |

| Images, yolo11s | 125 | 251 | 501 | 1,002 | 2,004 | 4,008 |
|---|---|---|---|---|---|---|
| Mean best mAP50-95 | 47.64% | 47.57% | 50.51% | 53.18% | 52.95% | 55.65% |
| Runs that peak early | 24 of 24 | 24 | 23 | 24 | 15 | 0 |

Share of groups with 2 / 3 / 5 seeds. Every "< N" was wrong and every "> N" right:

| Model, scales read | Now: "< N" | Now: "> N" | Early scales left out: "> N" | Only "< N" withheld: "> N" |
|---|---|---|---|---|
| yolo11n, 4 | 16 / 31 / 49% | 0 | 0 | 0 |
| yolo11n, 5 | 0 | 0 | 49 / 75 / 96% | 0 |
| yolo11n, 6 | 0 | 0 | 29 / 54 / 76% | 0 |
| yolo11s, 4 | 0 | 7 / 11 / 19% | 0 | 7 / 11 / 19% |
| yolo11s, 5 | 9 / 12 / 19% | 0 | 1 / 0 / 0% | 0 |
| yolo11s, 6 | 0 | 5 / 14 / 18% | 28 / 28 / 24% | 5 / 14 / 18% |

Neither changed rule said "< N" in any group.

| Criterion, fixed before training | Outcome for leaving the scales out |
|---|---|
| The current rule says a wrong "< N" in at least 10% of groups somewhere | Yes, with both models |
| At most 5% wrong statements everywhere | Holds: none |
| Right statements nowhere more than 5 points rarer | **Fails**: 7 / 11 / 19 points on the first four yolo11s scales |

Leaving the scales out is therefore not adopted. Its premise is wrong for yolo11s: up to 1,002 images its runs are best at epoch 1 or 2, yet their mean rises by 5.5pp from 125 to 1,002 images. One epoch on more images already scores higher, so an early peak is not the value of the starting weights alone, and leaving the scale out discards a measured gain.

**What was adopted instead** is narrower: "< Dmax" is not said when more than half of the runs at a scale from Dh to Dmax peak early, and D* is then undetermined. "> Dh" stays as it was. This variant was in the registered script, where it looked at the two largest scales, which are Dh and Dmax in these runs; it was to be reported without deciding anything. It lost no right statement here, but **choosing it is a choice made after seeing these runs**. It can only withhold "< Dmax", never add or change a statement. Its possible cost is a right "< Dmax" where the runs peak early and more data really does not help. No such runs were trained; in a simulation of that case all of them were lost (43 and 26% of groups of 3 with 4 and 5 scales).

Checked afterwards: a recount with separate code over all groups gives the same verdict (at most 2.1 points away, from drawing 2,000 groups), and the report's own function says the same as the registered variant on 36,000 groups. All of this is one dataset, whose classes are all in COCO. A flat stretch without early peaks can still give a wrong "< Dmax".

## 30. "< Dmax" with every layer trained

"< Dmax" had been seen to be right only with the Detect head training (section 22), and the rule of section 29, which withholds it when most runs peak early, may also withhold right statements. Both need a setting that is nearly flat with all layers trained. The criteria and scripts were fixed before each step.

A pilot looked for one on VOC2007 and VOC2012: yolo11n and yolo11s with SGD at `lr0` 0.0003 or 0.001, seeds 900–902, 36 runs. A low rate keeps more of the pretrained weights, which should leave less to learn from more images. A setting went on if it gained at most 0.7pp from 2,505 to 5,011 images.

| Pilot, gain per doubling | 1,252 to 2,505 images | 2,505 to 5,011 images |
|---|---|---|
| yolo11n, 0.0003 | 0.95pp | 1.75pp |
| yolo11n, 0.001 | 1.18pp | 1.50pp |
| yolo11s, 0.0003 | 1.39pp | 0.86pp |
| **yolo11s, 0.001** | 0.97pp | **0.39pp** |

Because the smallest of four gains looks smaller than it is, a gate followed: three new seeds had to gain at most 0.8pp, and gained 0.715pp. The validation is 24 new seeds (920–943) at five scales, 120 runs, each seed with its own nested draw.

| Images | Mean mAP50-95 (seed SD) | Gain per doubling from the row above, 90% interval | Runs that peak early |
|---|---|---|---|
| 626 | 61.54% (0.66pp) | | 7 of 24 |
| 1,252 | 62.44% (0.46pp) | 0.91pp (0.68 to 1.13) | 10 |
| 2,505 | 63.27% (0.55pp) | 0.82pp (0.68 to 0.96) | 10 |
| 5,011 | 64.52% (0.29pp) | 1.26pp (1.07 to 1.44) | 3 |
| 10,022, held out | 65.86% (0.35pp) | 1.34pp (1.19 to 1.50) | 1 |

| Question, fixed before training | Outcome |
|---|---|
| Is "< 5,011" right when the report says it? | **Cannot be tested**: on all 24 seeds the report does not say it |
| How many right "< 5,011" does the rule on early peaks withhold? | **Cannot be judged**: "< 5,011" would be wrong here |

The setting was not flat: the pilot and the gate, three seeds each, had both measured too small a gain. The report's silence was right. On all seeds it gives no D* because "the gains do not shrink as data grows", and the held-out doubling gained more than 1pp. Of all 276 pairs none says "< 5,011" and 5 say "> 2,505"; of all 2,024 groups of three, one says "< 5,011".

As in section 23, the gain grew although every seed had its own images: the upper two doublings gained 0.43pp more per doubling than the lower two (90% 0.25 to 0.62; 19 of 24 seeds), a comparison not fixed in advance.

Also not fixed in advance: in every recorded family with all layers trained, at least ten seeds and a scale beyond the four a report needs (nine families on VOC, KITTI and african-wildlife), a later step gains more than 1pp per doubling, so **"< N" would be wrong wherever it could be said**. Of 4,802 readings on two seeds 1 says it, against 74 without the rule on early peaks. So no right "< N" is recorded with all layers trained, and what that rule costs is still unknown. Trying more VOC settings until one passes would not answer this; it needs data known to be saturated.

The rules are unchanged. This is one model, dataset, image size and learning rate, and 30 epochs.

## 31. Whether `MET` rules out a gain from a longer schedule

Section 20 could not test this, because no step there clearly gained more than 1pp. The learning rate falls to 1% at the end of every schedule, whatever its length, so a curve may be flat because the last steps are small, not because nothing is left to learn. A pilot looked for a counterexample: a setup judged `MET` where twice the epochs gain clearly more. The criteria and scripts were fixed before training.

yolo11n was trained with SGD at `lr0` 0.0001, 0.0003 and 0.001 for 50, 100 and 200 epochs on 1,027 african-wildlife and 1,002 VOC images, seeds 1000–1002: 54 runs, each length a new run from the start. Mosaic was kept to the end (`close_mosaic=0`), which is not the default. With the default, the four earlier 100-epoch runs on 1,002 VOC images with augmentation fall by 2 to 3pp where mosaic stops and climb back inside the window, so all four are `NOT_MET`.

A step was to go on to a validation on new seeds if its mean gain was at least 1.5pp and at least 2 of its 3 shorter runs were `MET` without the note on an early best (section 9), since with the note the report already says that the metric can still be rising.

| `lr0`, step | african-wildlife: gain | `MET` | VOC: gain | `MET` |
|---|---|---|---|---|
| 0.0001, 50 to 100 epochs | +1.22pp | 0 of 3 | +1.05pp | 3 of 3 |
| 0.0001, 100 to 200 | +1.08pp | 3 | −0.17pp | 3 |
| 0.0003, 50 to 100 | +0.45pp | 2 | −0.30pp | 3 |
| 0.0003, 100 to 200 | +0.28pp | 2 | −0.14pp | 3 |
| 0.001, 50 to 100 | +0.32pp | 0 | −0.93pp | 1 |
| 0.001, 100 to 200 | −0.14pp | 2 | −0.68pp | 3, 2 with the note |

**No step qualifies**, so there was no validation, and the limit was not moved. No counterexample was found in this range. That is not evidence that `MET` rules out a gain: with three seeds a true gain between 1 and 1.5pp is usually missed.

Not fixed in advance, and from the runs that suggested it:

- Two steps gain about 1pp, five times the rule's 0.2pp, although all three shorter runs are `MET`: african-wildlife from 100 to 200 epochs (90% interval 0.95 to 1.21pp) and VOC from 50 to 100 (0.47 to 1.64pp), both at `lr0` 0.0001. They are the largest gains among the steps with `MET`, so the true ones are probably smaller.
- Of the 23 shorter runs that are `MET` without the note, 13 gained nothing or lost with twice the epochs. 10 gained more than 0.2pp, 5 of them more than 1pp, all 5 at 0.0001.
- `MET` is given to 9 of 18 runs at 50 epochs, 16 at 100 and 17 at 200. The last 10 epochs hold 4.8%, 1.3% and 0.4% of the summed learning rate, but accuracy also saturates with length, so this does not separate the two causes.

Whether `MET` runs gain more than the rule's own 0.2pp with a longer schedule is another question, tested with its own criteria and new seeds in section 33. The rules, the report and the guide are unchanged. This is one model, one image size and about 1,000 images, picked to find a counterexample, so it does not say how often one occurs. The best of twice the epochs is the largest of twice as many values, which favours the longer run a little.

## 32. Scales run a different number of times

A review found that the 90% interval behind D* can be far too narrow when the two compared scales have different numbers of runs and different spreads. Both estimates of the spread, over every repeated scale and over the two alone, weigh a scale by its runs, so 10 runs that agree closely stand in for 2 that do not. The same holds for the limit of a decline (section 28), whose degrees of freedom are pooled.

This is a simulation: runs drawn from normal distributions with known means and spreads. The recorded runs of sections 17, 18, 23 and 28 only measure what a wider interval costs. The criteria were fixed after a first simulation, which gave the next table and had already shown that Welch's interval repairs these designs, and before the grid and the recorded runs were counted: with different numbers of runs the interval holds the true gain in at least 88% of draws in every design, and on recorded groups with equal numbers a rule keeps at least 85% of the statements. For the decline limit they are those of section 28: at most 8% false declines, no design above 12%.

The candidate is Welch's interval, which gives each scale its own spread, used only where it is wider than the present one. The gain is the one between the last two of four scales; 100,000 draws each:

| Runs per scale | Standard deviations | Present rule holds the true gain | With Welch's |
|---|---|---|---|
| 10, 10, 2, 10 | 0.1, 0.1, 0.5, 0.1pp | 47.4% | 90.4% |
| 10, 10, 10, 2 | 0.1, 0.1, 0.1, 0.5pp | 47.5% | 90.4% |
| 10, 10, 10, 3 | 0.1, 0.1, 0.1, 0.5pp | 59.0% | 90.5% |
| 5, 5, 5, 2 | 0.1, 0.1, 0.1, 0.5pp | 61.5% | 90.0% |
| 3, 3, 3, 2 | 0.1, 0.1, 0.1, 0.5pp | 74.3% | 90.4% |
| 10, 10, 10, 2 | 0.3pp at all | 92.3% | 96.4% |

On a grid of 1,008 designs (2, 3, 5 or 10 runs at each of the two scales, spreads from ten times smaller to ten times larger, 20,000 draws each):

| Rule | Different numbers of runs (756 designs): worst, below 88% | Equal numbers (252): worst, below 88% |
|---|---|---|
| Present | 39.4%, 324 | 80.4%, 112 |
| Welch's with fractional degrees of freedom | 86.3%, 83 | 88.5%, 0 |
| Welch's with degrees of freedom rounded down | 89.2%, 0 | not counted |

| Statements kept on recorded runs, Welch's with fractional degrees of freedom | 2 runs per scale | 3 | 5 |
|---|---|---|---|
| VOC, 48 seeds (section 23) | 67% | 96% | 100% |
| The other four sets | 66 to 88% | 93 to 100% | 99 to 100% |

| Criterion | Outcome |
|---|---|
| Different numbers of runs: at least 88% in every design | Fails for the present rule and for fractional degrees of freedom; holds with them rounded down |
| Equal numbers: at least 85% of statements kept | Fails with 2 runs per scale, so Welch's is not used there |

So the interval is never narrower than Welch's, with the degrees of freedom rounded down, when the two scales have different numbers of runs, and is unchanged when they have the same number. With a true gain of 0.95pp and epsilon at 1pp, a wrong "> Dh" falls from 22.0 to 4.0% of draws with 10, 10, 2 and 10 runs, and from 10.4 to 4.1% with 3, 3, 3 and 2.

For the decline limit, 468 designs of four scales with 2, 3 or 10 runs, not all the same number, and no drop between them, 20,000 draws each:

| Limit | False declines, mean | Worst | Designs above 8%, above 12% |
|---|---|---|---|
| Present | 5.2% | 20.6% | 118, 30 |
| At least Welch's for pairs with different numbers of runs | 3.0% | 14.5% | 34, 4 |
| At least Welch's for every pair when any number differs | 1.5% | 5.4% | 0, 0 |

The last one is used. Designs with the same number of runs at every scale keep the limit of section 28.

What it costs, and what this does not show:

- **Fewer statements from uneven runs.** On the recorded sets, 5, 5, 5 and 2 runs keep 67 to 76% of the statements of the present rule, 5, 5, 5 and 3 keep 94 to 100%, and 2 runs at the smaller of the two scales with 5 at the others 49 to 77%.
- **Fewer declines found.** With a standard deviation of 0.5pp at every scale, a 3pp drop at the last one is seen in 54% of draws with 3, 3, 3 and 2 runs (99% before), 94% with 5, 5, 5 and 3 (100%), and 54% with 10, 10, 2 and 2 (100%). A drop within the limit is still shown as `data_scale_drop_within_spread`.
- **Equal numbers with very different spreads stay below 90%.** With spreads 5 and 10 times apart the interval holds the true gain in 82.9 and 80.4% of draws with 2 runs per scale, 84.9 and 83.3% with 3, and 86.9 and 86.2% with 5; with spreads at most twice apart in at least 87.9%. Of the recorded sets none has its two largest scales more than 1.5 times apart.
- **Normal noise.** The counts rest on it. On the recorded sets, with 2 to 10 runs per scale, both rules miss the mean of all seeds in at most 4.9% of groups, but those spreads are similar, so the recorded runs neither show the error nor test the repair.

## 33. `MET` runs that gain from twice the epochs

Section 31 left two setups that gained about 1pp from twice the epochs although all three shorter runs were `MET`. That was seen, not predicted, and they were the largest gains among the steps with `MET`. They were trained again on 24 new seeds (1010–1033), 96 runs, with everything else as in section 31: yolo11n, SGD at `lr0` 0.0001, `close_mosaic=0`, the same images for every seed.

The criteria and scripts were fixed before training. Only seeds whose shorter run is `MET` without the note on an early best count, and at least 12 are needed. A setup is confirmed if the 95% interval of their mean gain lies above 0.5pp, more than twice the rule's 0.2pp. It is 95% rather than 90% because there are two setups.

| Setup | `MET` at the shorter length | Mean gain of those runs, 95% interval | Outcome |
|---|---|---|---|
| african-wildlife, 1,027 images, 100 to 200 epochs | 24 of 24 | +0.73pp (0.62 to 0.84) | **Confirmed** |
| VOC, 1,002 images, 50 to 100 epochs | 13 of 24 | +1.14pp (0.85 to 1.43) | **Confirmed** |

So `MET` does not rule out a gain from a longer schedule, and the guide now says so. All 37 `MET` runs gain more than 0.2pp, 32 of them more than 0.5pp and 9 more than 1pp. How the verdict is computed is unchanged.

Recorded without an expectation: the best of twice the epochs is the largest of twice as many values, but that does not explain the gain. By the best mean of 9 consecutive epochs it is 0.71pp (0.59 to 0.82) and 1.13pp (0.85 to 1.41). By the last 10 epochs it is 0.59pp (0.47 to 0.72) and 1.12pp (0.85 to 1.38), so on african-wildlife that interval reaches just below 0.5pp. As expected of a setup picked for its gain, african-wildlife gains less than in section 31 (1.08pp); VOC does not (1.05pp).

Not fixed in advance: the 11 VOC runs that are `NOT_MET` gain 1.42pp on average. Runs with either verdict gain, and with spreads of about 0.5pp the difference does not show that the verdict tells them apart.

This shows that it can happen, not how often: the two setups were picked for their gain among the 12 steps of section 31, where 13 of 23 such `MET` runs gained nothing. It is one model, one image size and about 1,000 images, at a learning rate lower than most people choose and with mosaic kept to the end, which is not the default. Only 13 VOC runs were `MET`, one more than needed.

## 34. Which images a scaling run leaves out

The data scale of a scaling run no longer counts images that Ultralytics leaves out for their label file. The rule that decides this was compared with `verify_image_label` of the installed Ultralytics 8.4.226 on 72,000 random label files of boxes, polygons and keypoints: wrong numbers of values, values at the edges of the range, `nan`, `inf`, class ids out of range, blank lines, byte order marks, with and without `single_cls`. Both leave out the same 41,067 images. The comparison was made once, after the rule was written; no criterion was fixed before.

The check changed in nine releases from 8.3.66 to 8.4.198. Those releases were not run: the first release with each change was found by reading `verify_image_label` in the published sources, and a test holds each boundary. Images that Ultralytics leaves out because the image file itself is corrupt are still counted.

## 35. List files, byte order marks, and refits beyond the range

A review found two inputs that the report read differently from training while the split hash stayed the same. Six variants of one val split of 3 images were given to `YOLODataset` of the installed Ultralytics 8.4.226 and to the report:

| Variant | Images Ultralytics keeps | The report before | The report now |
|---|---|---|---|
| As it is | 3 | 3 | 3 |
| A space after the suffix in a middle line of the list | 2 | 3 | 2 |
| A space after the suffix in the last line | 3 | 3 | 3 |
| A space before the path in a middle line | 2 | 3 | 2, 1 unreadable, no split hash |
| A byte order mark at the start of a label file | 2 | 3 | 3, 1 malformed label |
| A byte order mark at the start of the list | 2 | 3 | 2, 1 unreadable, no split hash |

The review reported the second and the fifth; the fourth and the sixth were found while fixing them. Each variant that loses an image now has another hash than the split as it is, or none.

The same review found 204 of 400 bootstrap refits with a $D^*$ beyond the range the curve is read in, inside the interval of $A(D^*)$ without notice. Whether the interval should be withheld, or those refits dropped, was checked on simulated curves with a known truth: four scales (125 to 1,000 images), three runs each, normal noise with a standard deviation of 0.2–1pp, and `epsilon` 1pp. Of 900 curves, 650 were fitted with a $D^*$ within the range:

| Refits beyond the range | Curves | 90% interval holds the true $A(D^*)$ | Mean width |
|---|---|---|---|
| None | 315 | 82% | 1.9pp |
| Up to 5% | 134 | 88% | 3.5pp |
| 5–20% | 100 | 86% | 5.3pp |
| 20–50% | 100 | 90% | 7.2pp |
| Over 50% | 1 | 1 of 1 | 9.7pp |

The intervals with such refits are wider and hold the true value no less often than those without, so dropping the refits would take away width that belongs there. They stay, and the report gives their number. The simulation was run once, with no criterion fixed before, on curves that follow the fitted form; real curves need not.

## Partial IoU evidence from real logs

Every log records AP50 and AP75 at each evaluation. For each of the 9 logs, a record with the last evaluation's `box_map50` and `box_map50_95` and `ap_by_iou` of AP50 and AP75 gives an observed `metric_relation` (relation gap 10pp) with a cause. The evidence agrees with the recorded metrics, and the fall is reported as lying between IoU 0.50 and 0.75 with no AP given in between, without claiming where. With AP50 taken from another run (RTMDet-l for RTMDet-s), the evidence does not match and no cause is given.

## Changes made from these results

- **Ultralytics runs that end below their best epoch** (section 4). The training bar now also shows the last epoch when it is below the best. A `below_best_epoch` warning states both values, says that the metrics table reports the best epoch, and gives the epoch with the lowest validation loss. Its causes depend on the run: the schedule when the best epoch is within the first convergence window, overfitting only when validation loss was lowest before the last epoch, and a temporary dip only when training had not converged. When `not_converged` comes only from a rise below an earlier best, its first cause now says so instead of "too few epochs".
- **`train_val_gap` pairing.** Each train record was paired with every val record of the same model id. On the first 74 records built, this gave 1,381 `not_applied` results, from other checkpoints, other seeds, and metrics without a threshold, alongside the 37 real ones. A train record is now judged only against the val records of the same model version and checkpoint. A train record without one, or a metric without a threshold, is reported once.

- **Saturation, unconverged runs.** The saturation section listed a run as possibly unconverged only when its best epoch was its last epoch. That listed 6 of the 10 VOC runs, while the convergence window (PRD §6.6) finds all 10 still improving. For example, `p20_s1` peaked at epoch 28 and still rose 2.2pp over its last 10 epochs. A run is now listed when either is true, so the two parts of the report agree.
- **`overfitting_suspected`** (section 7). The previous rule, validation loss rising for 10 epochs in a row after its minimum, never fired at the end of a real run, including four whose validation loss rose 27–100%, and in the two positive runs it fired before the peak and once after it (epoch 74 of seed 1), never at the end. It now compares the last `window` epochs with the `window` epochs centred on the best epoch, once that epoch is past the first window and at least a window before the last: median accuracy lower by more than `delta`, median validation loss higher, and median training loss lower. The report's rule gives the same result as the frozen candidate at every cut of the 24 runs in this section and the comparison groups.
- **Saturation, early peaks** (section 8). A run whose best epoch is within the first convergence window, although training went past it without reaching it again, is now listed as `early_peak_runs` with a warning that its value may come from the starting weights; a run whose args.yaml shows it loaded no weights is listed in `from_scratch_runs` and gets no such warning. An epoch within delta of the best after the first window counts as reaching it again. When the reference scale of a `data_scale_decline` has one, that is the first possible cause. On the yolo11s runs this names both 1,002-image runs; on the yolo11n runs it names none.
- **Regression cause, halving count** (section 5). The verdict judged the gap left after however many errors were listed, and in the order given, so listing more could reverse it. It now finds the fewest largest errors that halve the gap and compares that count with normal errors, ties included, and records the outcome in `cause_status`. A review then found three inputs that still misled it: RMSE and MAE rounded to 2 decimals gave k* 1 with 1 or 2 of [37, 14, 14, 0×17] listed and 2 with all 20; the same data in units a million times smaller got a cause with a 100.1% share where the original units got `inconsistent_evidence`; and a top list [40, 1] for errors [40, 12, 1×38] was accepted although the 38 left could not reach the MAE. The totals now span the rounding of the recorded digits, a count the rounding leaves open is held, tolerances are relative, and the samples left may be no larger than the smallest listed error. The report's next steps now follow `cause_status`. A second review found that taking the finer of RMSE's and MAE's digits for both let RMSE 2.06 with MAE 0.684 flip [8, 4, 1, 0×16] from `supported` (2 listed) to `not_supported` (all listed); that float noise from multiplying by 0.1 or 1,000 read as precision changed the verdict; that RMSE 0.22 with every error of [1, 0×19] listed was called inconsistent by a fixed 1% tolerance; that a top list [40, 8] for [40, 9, 8, 3, 0×16] passed because only q ≤ e·s was checked; and that a 20-point search over the totals gave no guarantee. Each value is now rounded in its own digit with float noise and trailing zeros ignored, every consistency check uses that rounding, the squared sum of the rest is bounded by ⌊s/e⌋e² + (s mod e)², the largest listed error must be `max`, two corners replace the search, and a record may give exact sums. A third review found that exact sums still left the gap's observation and the variance to the rounded RMSE and MAE (RMSE 2.7 for an exact 2.683 crossed a `relation_gap` of 2.09; RMSE 1 with MAE 1.05 gave a variance of −0.1025 for 0.0475); that [1309, 1005×5, 789×10] got k* 1 (p 0.040) but k* 2 (p 0.155) divided by 10, because float error put the gap after one removal just above half; that a box of totals whose sum and squared sum could not hold together showed a gap 0.0174 for the one sample left of [3, 1]; and that a top error of 40 equal to the whole sum of 40 errors passed with p50 and p90 of 0.1. The gap and variance now come from one pair of totals that fit together, exact sums decide `relation_gap`, a gap within 10⁻⁹ × RMSE of half counts as half, a sum is kept only when a squared sum fits with it, and the listed errors are checked against the quantiles at their ranks. On 20,000 random inputs with RMSE and MAE rounded to 2 decimals, all 12,270 settled counts equalled the count from the true errors; on 3,000 of them, 27 of the 1,120 verdicts the previous version held became settled, and none was reversed. A fourth review found that this tolerance turned [10001×10, 10000×10], whose gap barely shrinks, from k* 9 (p 0.850) to k* 1 (p 0.016); that sums with Q > S², which no nonnegative errors have, were used without a top list (13 and 182 for 20 samples) and crossed a `relation_gap`; that 0.1 − 0.01 > 0.09 but 1.0 − 0.1 ≤ 0.9 in floats made the same gap observed in one unit and not the other; that corners and separate ranges still held [4, 3] with its top error listed, passed [12, 1×19] with p50 0 although the 19 left must all be 1, and showed a gap of 0 left for [47, 1.5×6, 0×13] where it is 0.369; and that a COCO duplicate between val and test was blamed on training by an unrelated YOLO run. The rule now computes in fractions on the decimals as written, bounds the errors not listed rank by rank, decides each count over the whole region of totals by an exact search of its edges, shows unfixed numbers as ranges, and compares thresholds as decimals; a duplicate's cause names its splits and says whether the analyzed run is known to have trained on the dataset, and a project that names `coco` reads no YOLO dataset YAML. Tests now check, on random decimal errors against an independent 60-digit Decimal computation, that the count from every error is the Decimal count, that six units and exact sums give the same verdict as every error, that a count settled from rounded metrics (1 to 3 decimals) or a cut-short search is the count of the errors, and that impossible sums give `inconsistent_evidence`; on 1,000 random cases outside the tests, every settled count matched. A fifth round, run on the report itself, compared it with every vector of 2 to 6 errors on a grid of halves, grouped by the evidence each gives (RMSE and MAE rounded to 0, 1 or 2 decimals, quantiles exact or rounded), and with numpy-made records: no settled count disagreed with a vector of its group, but sums added up in floats made every record that listed all its errors `inconsistent_evidence` (and half of those listing some), RMSE and MAE computed in float32 or rounded to 0 were called inconsistent, a `max` rounded below the largest listed error stopped the report, errors near 10³⁰⁰ overflowed, and an Ultralytics project naming `coco` raised `validation_split_changed` against its YOLO run. Values are now read with their rounding or floating-point error, zeros as rounded, sums as accurate to floating-point error, and shifted by a power of ten; the COCO profile is not compared with the YOLO run. After the change, the same grids, 400 numpy records of each kind (nine quantile methods, float sums, float32 metrics, rounding to 0–2 decimals), 3,000 `relation_gap` decisions and 20,000 random schema-valid records gave no wrong count, no wrong decision, no false inconsistency and no crash; the slowest record took 0.24 s.
- **Regression cause, sampling spread** (section 5). The normal benchmark was a population value, so with 10 of 47 errors listed, 43% of samples of normal errors got the cause, Engel among them. It is now the 5% quantile over samples of the same size; Engel loses the cause, Auto MPG keeps it, and on four new datasets the two non-heavy-tailed ones lose the cause the old rule gave.
- **Regression cause** (section 5). The cause was given when removing the listed largest errors closed at least half of RMSE − MAE. Removing the largest fifth of normally distributed errors already does that, so on the diabetes record listing 19 or 20 errors gave the cause for errors no heavier-tailed than normal. The cause now also needs the gap left to be below what removing the same share from normal errors leaves. The Auto MPG cause is unchanged.
- **Convergence, early best** (section 9). A `MET` verdict whose best value was not reached again (within delta) after the first window now says that it only means that value was not reached again, and that the metric can still be rising below it.
- **Ultralytics classification runs** (section 10). The detection metrics, convergence, training bar, and data profile of a run with `task: classify` now give that as their reason instead of a missing column or a missing dataset YAML.
- **Ultralytics segment, pose, and OBB runs** (section 11). The report names the run's task and what its box metrics are. The overfitting rule and the lowest validation loss sum every loss term the run logged. Polygon and corner labels are read by their bounding box, as Ultralytics reads them, so dota8 corners just outside the image no longer make a label file malformed; box lines need exactly 4 values, and pose lines the declared keypoints. Runs of tasks without box metrics are refused like classification runs.
- **Saturation, D*** (sections 15 and 16). The report showed the fitted D* as a number, or as a bound outside the supported range, with a bootstrap interval that more seeds contradicted. D* is now read from the measured gain over the largest doubling: "> Dh" when its 90% interval lies above epsilon, "< Dmax" when below, `UNKNOWN` (`undetermined_d_star`) otherwise. It is given when the curve is `unstable_fit`, and the fitted D*, its interval, and the images to reach it are no longer shown. The curve still gives A∞, the holdout, and the saturation bar's accuracy values.
- **Saturation, review of the D* change** (sections 14 to 16). The bootstrap drew in the order the runs were listed, so listing the ten VOC seeds by scale instead of by seed turned the ten-seed holdout from "not run" into a 90% coverage. It now draws in order of scale and value. Point estimates are unchanged; the intervals recorded in these sections were drawn in file order. In the fixed order: the PRD §12.2 pair gives D* 3,120–25,302 and A∞ 53.0–60.8%; the ten seeds of section 14 give A∞ 57.5–84.2% and a holdout (error +0.01pp, coverage 90%); in section 15, 18 of the 19 development pairs leave the range, and of the new pairs 28 of 45 have an estimate, 22 leave the range, 17 of 28 (61%) contain 65,713, the 6 inside the range all exclude it, 24 contain 11,751, and seeds 10–19 give D* 4,946–110,790 and A∞ 54.8–66.6%; in section 16 the twenty-seed reference is 10,028–330,440, and the wildlife report as it was would give no estimate for 21 pairs, "> 4,108" for 21 and the same 3 points, below the ten-seed interval of 7,230–84,338. No expectation's outcome changes. The same review led to: refusing two runs at one scale with byte-identical `results.csv` files and treating seeds `0` and `"0"` as one; reading the scaling runs' box type as the training analysis does, so an obb log under `task: detect` is not ranked as axis-aligned; holding a regression gap verdict that float32 sums could change; comparing ranking differences rounded past float noise; allowing `seed_sd` up to √½, the largest sample standard deviation of values in [0, 1]; and the D* consistency check and epsilon boundary of section 16.
- **Saturation, spread of the measured gain** (sections 17 and 18). The interval behind D* took its spread from the two scales of the largest doubling, and one seed pair whose runs agreed by chance said "< 513" before gaining 1.96pp over the next doubling. The spread was then pooled over every scale with at least 2 runs, and the "< Dmax" statement says that it holds if the gain per doubling does not grow again. A review showed that the pooled interval is too narrow when the small scales vary less than the top two, so the wider of the pooled and the two-scale interval is now used.
- **Saturation, repeats** (section 19). The guide and the PRD asked for repeats that differ in seed or subset. They now recommend changing both below the full dataset, because an interval from repeats on the same images does not cover the choice of images.
- **Convergence, more epochs** (section 20). `not_converged` told the reader to continue training or increase epochs, and the training bar that accuracy may still rise. Of 48 runs where twice the epochs gained little or lost accuracy, 44 got that advice. Both now say that the verdict, or a best at the last epoch, does not mean more epochs help, and the check is a longer schedule compared by its best value.
- **Saturation, which scales to train longer** (section 21). For unconverged runs the guide suggested repeating the smallest and the largest scale with a longer schedule. It now names the two scales D* is read from. This follows from how D* is computed, not from the runs of section 21.
- **YOLO datasets** (section 24). The profile, the split hash and the data scale of scaling runs read a dataset as Ultralytics does, and files that cannot be read are reported instead of left out.
- **Seed limit** (section 26). Baselines and deployment settings can state `seed_sd_runs`, and the limit then widens with the t quantile for that number. The report shows the limit for every gap with a `seed_sd` and says when `seed_sd` was taken as exact.
- **A drop between data scales without repeats** (section 27). With one run per scale the seed alone gave a `data_scale_decline` in 73 to 84% of flat groups. Such a drop is now `data_scale_drop_unjudged`, with the seed among its causes.
- **The limit for a decline** (section 28). With 2 runs per scale the seed alone gave a decline in 18 to 28% of flat groups, and in most when only some scales were repeated. The limit now follows from the spread and number of the repeats and the number of comparisons. A drop within it is shown as `data_scale_drop_within_spread`, a drop at a scale with one run is not judged, and D* is given in both cases if the runs allow it.
- **"< Dmax" from runs that peak early** (section 29). On scales whose runs mostly peak within the first convergence window, D* said "< N" in up to 49% of groups while larger scales still gained 2.4 to 2.8pp per doubling. It is now undetermined there. Leaving such scales out of D*, the rule tested first, failed its criteria and was not adopted.
- **Convergence, what `MET` means** (section 33). The guide said for `NOT_MET` only that it does not answer whether more epochs help. It now says the same for `MET`: in two setups runs judged `MET` gained 0.73 and 1.14pp from twice the epochs.
- **Images left out of training** (section 34). An image whose label file fails Ultralytics' check no longer counts in a scaling run's data scale. Runs whose added images were all left out had looked like runs at a larger scale.
- **Scales run a different number of times** (section 32). With 10 runs at one scale and 2 at the other, the 90% interval behind D* held the true gain in 47% of simulated draws. The interval and the limit for a decline are now never narrower than Welch's when the numbers of runs differ.
- **`performance_degradation`, possible causes.** The causes named only overfitting and a late schedule change. On real logs, almost every drop before the end of training recovered. The first cause is now a temporary dip that later evaluations may recover from, which is likely if training had not finished. The check starts by asking whether training had finished.

## What this does not show

- **Overfitting after a mid-training peak, beyond VOC and yolo11n.** Section 7 has 15 runs whose best epoch is after epoch 10, 5 recovery episodes, and 14 lasting declines, all on VOC with one learning rate; 7 use yolo11n and 8 yolo11s, and only 1 recovery episode is from yolo11s: four runs set up to find more gave none. Of the 10 lasting declines checked on the train split, only 4 also meet criterion 3 (train accuracy still rising). The rule reads losses, not train-split accuracy, so it cannot tell overfitting from other late declines, and it does not fire when the best epoch is within the first 10.
- **That the convergence rules can tell a stall from slow improvement.** See sections 2 and 9. On VOC, 12% of `MET` cuts still rose more than 0.2pp over the next 20 epochs and 48% of `NOT_MET` cuts did not, near the bound set in advance. A converged verdict says only that the metric did not improve by delta in the window under the schedule so far. Section 9 used one dataset, yolo11n and yolo11s (4 of the first 18 runs), and runs without a step in the learning rate. In the new runs the note and its absence split by setting (`default` and `noaug` against `lr0=0.0003`), so no difference within one setting was seen, and the cuts of one run overlap: 223 cuts from 6 runs are not 223 independent trials. The note is a caution, not a rule for whether to keep training. For whether to train again with a longer schedule, section 20 finds that `NOT_MET` is no guide. Nor does `MET` rule out a gain: in two setups picked for theirs, `MET` runs gained 0.73 and 1.14pp from twice the epochs (section 33). How often that happens is not known.
- **The regression cause.** The halving-count rule was checked on simulated normal errors and six new linear regressions (section 5); one of the six (ccard) disagrees with a heavy-tail reference, near the level, and the report says so. A recorded RMSE, MAE or quantile is assumed to be within half a unit of its last significant digit or 10⁻⁹ of its value (10⁻⁵ when the record cannot all hold at 10⁻⁹), and the sums within that floating-point error: a value computed in float32 over very many samples, or truncated instead of rounded, can be further off. A value whose trailing zeros were dropped (1.0 for 1.000) is read as coarser than it is and can hold a verdict, and RMSE and MAE rounded to 2 decimals on errors near 1 hold almost every partial list, which the sums avoid. A recorded zero is assumed to be rounded like the coarsest nonzero value of its group; a record whose values are all 0, with no sums or listed errors, gets no cause. Sums that fit a float64 reading are also read as float32 sums (up to count × 2⁻²⁴ of each value, at most 10⁻⁵), and a gap verdict that reading could change is held. Listed errors are taken as exact, and digits past the 12th significant one are not read, so a `relation_gap` equal to RMSE − MAE to 12 digits is judged on those 12. Subnormal values (below about 2 × 10⁻³⁰⁸) are not handled. A conversion of units by a factor other than a power of ten adds digits the value never had. Its benchmark assumes independent zero-mean normal errors with equal variance: heteroscedastic or skewed errors can concentrate without faulty samples, and a heavy tail spread over many samples needs more than the 20 errors a record can list (`insufficient_evidence`). The 5% level, 1,000 draws, and the 500-sample cap were set without a test of their own. The records have no unit for the target.
- **Classification with Ultralytics.** A classification project is recognised from `task: classify` and refused with that reason (section 10), but its accuracy is read only through `evaluations.json`: the report's convergence check and training bar support box metrics only. Segment, pose, and OBB runs (section 11) are read by their box metrics, shown on a 4-image run and a held-out run of each. In those runs summing every loss term never moved the lowest validation loss or an overfitting verdict, so its effect on a verdict is not shown, and a pose run that logs zero validation losses at an epoch gets its lowest validation loss there. Semantic and depth runs are shown only in tests. Label values within 1% outside [0, 1] make a label file malformed in the profile, while Ultralytics 8.4 trains on it; a file mixing box and polygon lines is malformed in the profile whatever the run's version, while Ultralytics trained on its image before 8.4.117.
- **COCO with all its images.** Section 6 hashes the 5,000 val images, from the file cache, and finds duplicates copied between splits of val images. An independent sha256 of all 118,287 train and 5,000 val images found no byte-identical pair between the official splits, and 12 groups of identical files (26 files) within train. The report could not be compared with it: a project with `coco` in inspector.yaml but no training run file went down the Ultralytics path, which ignored `coco`, so the report had no data profile. That is fixed (`coco` is now profiled when no run file is found), and section 6 shows the report on all of those images agreeing with the independent hash. Time from a cold disk was not measured. Only byte-identical files count as duplicates. `category_mismatch` and `class_absent` were shown on the official files with one category renamed or removed. LVIS has a natural mismatch (168 of 1,203 v1 categories, 400 of 1,230 in v0.5, have train instances and none in val), but its train files exceed the 512 MiB limit and its v1 images have no `file_name`, so the report refuses them (section 6). No natural `category_mismatch` was found.
- **Saturation.** The holdout is checked on one dataset and one model: VOC2007 with yolo11n, holding out one scale. The same runs with yolo11s and yolov8n (section 8) and yolo11n on KITTI (section 12) and on VOC2007 with VOC2012 (section 23) gave no curve (`unstable_fit`), so its accuracy on other models and data is unknown. A four-scale fit of one seed can give an interval far narrower than its error: three of the four one-seed holdouts that fitted missed (sections 8 and 14). On ten seeds of the yolo11n setup the estimate is given for 19 of 45 seed pairs, with A∞ from 54.2% to 66.2%, and the ten seeds together put A∞ at 64.6%, above the PRD pair's interval (section 14); a corrected interval fixed in advance could not be checked and was not adopted. Ten more seeds (section 15) give a D* of 11,751 against 65,713, two-seed D* from 2,416 to 43,247 images, and two-seed intervals inside the supported range that exclude both; on these five scales the fitted D* is not determined. In both it declined rather than give a curve; it was not seen to give a wrong one. D* is now read from the measured doubling gain (section 16): validated on one more dataset, where every seed pair agreed with ten seeds in the "beyond the data" direction, with a gain four times epsilon. The "below the data" direction was checked only with layers frozen and an epsilon of 2 or 3pp against a measured gain of 1.37pp (section 17), and at the default epsilon one of 45 seed pairs said D* is below the data when the next doubling gained more than epsilon: with two runs per scale, a spread that is small by chance made the interval too narrow. The spread was then pooled over every repeated scale (section 18), which made 6 wrong statements instead of 9 on 100 new runs, by a small margin and mostly by being more cautious. The wider of the two intervals is now used, which makes 3; that choice was made on runs already seen, and on 240 new runs of one setup the interval missed the gain of all seeds in about 2.5% of pairs and triples (section 23). It was not tested on real runs whose small scales vary less than the top two. It does not address the assumption that gains shrink. When every seed shares one nested sequence of subsets, the gain can appear to grow with more data: with only the Detect head training it went from 1.17 to 1.66pp per doubling over sixty seeds, and with new images for each seed it shrank (section 19), though in ordinary training it grew with new images too (section 23), so "< Dmax" from repeats on one draw can be wrong however many seeds agree. Changing the images removes that cause in one setup; whether gains grow for other reasons elsewhere was not tested. At the default epsilon the "< Dmax" statement was checked in one setup, yolo11n on VOC with only the Detect head training, where 24 seeds said it and the held-out doubling gained less than epsilon (section 22); that check read the rule on three scales, fewer than the report accepts, and most groups of two to four seeds said nothing. No right "< Dmax" was seen with all layers trained: a setting picked for its small gain turned out to gain more with more data, and in every recorded family that can check it a later step gained more than epsilon per doubling (section 30). These are evidence that it declines a fit that does not hold, not that its predictions are accurate on other data. On the 240 runs of section 23 it declined about 95% of pairs and triples, and every curve it did give predicted too small a gain from the next doubling (section 25). All of this used 30-epoch runs, except section 21, where 60 epochs changed the gain by less than 0.5pp on one dataset and the other stayed undetermined; both gains were well above epsilon.
- **An upper bound for D* from pretrained models on little data.** The rule that withholds "< Dmax" when the runs peak early was chosen after seeing the runs of section 29, on one dataset with yolo11n and yolo11s. Whether it withholds right statements where more data really does not help is unknown: the runs made to test it kept gaining (section 30).
- **The interval behind D* with equal numbers of runs and very different spreads.** It holds the true gain in 80 to 88% of simulated draws when the spreads of the two scales are 5 to 10 times apart (section 32). Repairing that would have withheld a third of the statements from two runs per scale.
- **A decline between data scales.** The limit was checked with yolo11n on three datasets of 64 to 1,027 images, and finding a decline only with drops made by subtracting a constant (section 28). No real decline with many repeats is recorded. With 2 runs per scale more than half of the 3pp drops stay within the limit, and a scale with a wide spread hides drops elsewhere too.
- **Comparison across frameworks.** Detectron2 and MMDetection both compute box AP with pycocotools, but their logs name different evaluator packages, so their values are `NOT_COMPARABLE`. This refuses a comparison that may be valid; it never shows a gap that is not.
- **Run-to-run noise.** Over ten seeds of one setup the best mAP50-95 varied with a standard deviation of 0.73pp on VOC (1,002 images) and 0.36pp on KITTI (1,197 images), and 28 of 45 VOC seed pairs differ by more than the default 0.5pp tolerance (section 13). A baseline gap or degradation of that size can come from the seed alone; the report says so only when the baseline states `seed_sd`, which it cannot measure itself. Repeats of one seed were identical on MPS and CUDA. The VOC setup on CUDA (another device and torch version) gave the same spread as on MPS and a mean within the seed noise, and the same seed gave alike but not identical runs on the two devices (section 13). Section 26 covers 30 setups, all yolo11n on three datasets, with gains simulated by adding a constant. Its setups share seeds and images, so its intervals can be too narrow, and it names no smallest number of runs for `seed_sd`. Other models and sources of variation were not measured.
