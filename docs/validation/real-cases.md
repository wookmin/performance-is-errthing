# Diagnostic rules on real cases

Validation of the diagnostic rules, the leakage and comparison checks, and the saturation estimate on real training runs (PRD §12.6). Run on 2026-12-08, with section 4 and the runs it adds on 2026-12-09, against the code at this commit. `tests/test_real_cases.py` keeps the results below from changing unnoticed, and `python3 tests/real_cases.py` prints the two tables in "Checked against later evaluations".

## Cases

| Group | Runs | Evaluations | Source |
|---|---|---|---|
| Detectron2 model zoo | Faster R-CNN R50 1x, R50 3x, R101 3x; RetinaNet R50 1x, R50 3x | 18–54 per run, every 5,000 iterations | Published `metrics.json` ([fixtures](../../tests/fixtures/cases/README.md)) |
| MMDetection 3.x model zoo | RTMDet-tiny, -s, -m, -l (300 epochs); DINO 12 epochs; Conditional DETR 50 epochs | 12–50 per run | Published logs |
| VOC scaling | yolo11n, 5 data scales × 2 seeds | 30 epochs each | The PRD §12.2 runs |
| VOC end-to-end | yolo11n on a 555-image VOC subset with 5 val images copied from train | 5 epochs | A local project; its images are not redistributed |
| VOC 200 images | yolo11n pretrained, 200 VOC images, augmentation off, 100 epochs: constant learning rate 0.01 without warmup (`noaug`) or Ultralytics' default schedule (`default`), seeds 0 and 1 | 100 each; every 10th checkpoint and the last also evaluated on train | Local runs; logs and evaluation records in [fixtures](../../tests/fixtures/cases/README.md) |
| VOC crop classifier | yolo11n-cls from scratch on 13,358 VOC box crops in 20 classes (person 36% of train), 60 epochs | 7 checkpoints on train and val, with confusion matrices | Local run; evaluation records in fixtures |

No case was built to pass or fail a rule. The VOC 200-image runs and the crop classifier were set up for this validation, because no public log trains far past its best or evaluates on the train split: few images, no augmentation, and many epochs, with outcomes not known in advance and nothing tuned to the rules' thresholds. Expected results come from an independent implementation of each rule's definition (in `tests/real_cases.py`, with no code shared with the tool) or from what is known about the case, such as the 5 injected duplicates.

## 1. The tool computes what the rules define

| Check | Cases | Agreement |
|---|---|---|
| Final `box_map50_95` from the log, with its scale (Detectron2 percent, MMDetection fraction) | 9 zoo logs | 9 of 9 equal the last evaluation line |
| `performance_degradation` (tolerance 0.5pp) and `still_improving` (window 10 evaluations, delta 0.2pp) on the full log | 9 zoo logs | 18 of 18 verdicts |
| `training_convergence` (PRD §6.6 defaults) | 10 VOC runs | 10 of 10 verdicts, all `NOT_MET` |
| Saturation holdout (largest scale held out) | VOC, 10 runs | Predicted 52.71%, measured 52.36% (+0.35pp), inside the 90% interval; A∞ 54.8% (52.8–59.9%). Same as PRD §12.2 |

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

## Partial IoU evidence from real logs

Every log records AP50 and AP75 at each evaluation. For each of the 9 logs, a record with the last evaluation's `box_map50` and `box_map50_95` and `ap_by_iou` of AP50 and AP75 gives an observed `metric_relation` (relation gap 10pp) with a cause. The evidence agrees with the recorded metrics, and the fall is reported as lying between IoU 0.50 and 0.75 with no AP given in between, without claiming where. With AP50 taken from another run (RTMDet-l for RTMDet-s), the evidence does not match and no cause is given.

## Changes made from these results

- **Ultralytics runs that end below their best epoch** (section 4). The training bar now also shows the last epoch when it is below the best. A `below_best_epoch` warning states both values, says that the metrics table reports the best epoch, and gives the epoch with the lowest validation loss. Its causes depend on the run: the schedule when the best epoch is within the first convergence window, overfitting only when validation loss was lowest before the last epoch, and a temporary dip only when training had not converged. When `not_converged` comes only from a rise below an earlier best, its first cause now says so instead of "too few epochs".
- **`train_val_gap` pairing.** Each train record was paired with every val record of the same model id. On the first 74 records built, this gave 1,381 `not_applied` results, from other checkpoints, other seeds, and metrics without a threshold, alongside the 37 real ones. A train record is now judged only against the val records of the same model version and checkpoint. A train record without one, or a metric without a threshold, is reported once.

- **Saturation, unconverged runs.** The saturation section listed a run as possibly unconverged only when its best epoch was its last epoch. That listed 6 of the 10 VOC runs, while the convergence window (PRD §6.6) finds all 10 still improving. For example, `p20_s1` peaked at epoch 28 and still rose 2.2pp over its last 10 epochs. A run is now listed when either is true, so the two parts of the report agree.
- **`performance_degradation`, possible causes.** The causes named only overfitting and a late schedule change. On real logs, almost every drop before the end of training recovered. The first cause is now a temporary dip that later evaluations may recover from, which is likely if training had not finished. The check starts by asking whether training had finished.

## What this does not show

- **Degradation after a peak in the middle of training.** Every run that ends degraded has its best epoch among the first three, where fine-tuning moved pretrained weights away from a better start. No real run here rises to a peak well into training and then falls, which is the usual picture of overfitting. The `below_best_epoch` causes for that case have only been checked on built curves.
- **That the convergence rules can tell a stall from slow improvement.** See section 2. On stalled runs, the default delta calls about one in three windows still improving. A converged verdict says only that the metric did not improve by delta in the window under the schedule so far.
- **`overfitting_suspected`.** It never fired on a real run, including the four whose validation loss rose 27–100%. Its condition, validation loss rising for 10 epochs in a row, is too strict for noisy losses. It is left unchanged; treat its absence as no evidence either way.
- **`metric_relation` for regression.** No real regression run was used. Classification and detection are covered by section 4.
- **Classification with Ultralytics.** The crop classifier was read only through `evaluations.json`. The report's convergence check and training bar support detection results only.
- **COCO annotation checks.** No real COCO annotation file was used. The checks are tested on built files only.
- **Saturation.** Checked on one dataset and one model: VOC2007 with yolo11n, holding out one scale. Its accuracy on other data is unknown.
- **Comparison across frameworks.** Detectron2 and MMDetection both compute box AP with pycocotools, but their logs name different evaluator packages, so their values are `NOT_COMPARABLE`. This refuses a comparison that may be valid; it never shows a gap that is not.
- **Run-to-run noise.** The two VOC seeds differ by up to 1.4pp at the same data scale (20%: 44.7% vs 46.2%). A degradation tolerance or a baseline gap smaller than that can come from the seed alone.
