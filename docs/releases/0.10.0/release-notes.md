A minor release that checks COCO datasets in Detectron2 and MMDetection projects, lets breakdowns of an evaluation explain gaps between related metrics, and validates the diagnostic rules on real training runs. The report `schema_version` is now `0.10.0`. The new fields are additions, so 0.9.0 and earlier reports still validate.

## Added

- **COCO dataset checks.** Name each split's annotation JSON and image directory under `coco` in `inspector.yaml`. Python dataset registrations are never read, and every path must stay inside the project.

  ```yaml
  coco:
    train: {annotations: annotations/instances_train2017.json, images: data/coco/train2017}
    val:   {annotations: annotations/instances_val2017.json,   images: data/coco/val2017}
  ```

  - The Data Profile shows, per split, images, annotated and background images, instances, crowd instances, and instances per class. `val_split_hash` covers each val image's file name, bytes, and annotations.
  - ERROR checks: `missing_image_file`, `orphan_annotation`, `unknown_category`, `duplicate_id`, `invalid_box`, `category_mismatch`. WARNING checks: `box_out_of_bounds`, `class_absent`. Identical images and session overlap across splits are checked as for YOLO datasets.
  - A split whose file has no `annotations` list, such as an unlabeled test split, has unknown (`null`) annotation counts instead of counting every image as background.
  - An unreadable annotation or image file gives a `null` data profile with a reason. It does not stop the report.
- **Diagnostic evidence.** Add `evidence` to a record in `evaluations.json` with breakdowns from the same evaluation. When the evidence agrees with the recorded metrics, an observed `metric_relation` gives a cause.

  | Evidence | Explains | Cause |
  |---|---|---|
  | `per_class` (F1 and sample count per class) or `confusion_matrix` | top-1 − macro-F1 | Low-F1 classes are small, or some classes absorb predictions for others |
  | `ap_by_iou` (AP at IoU thresholds, 0.50 required) | mAP50 − mAP50-95 | Boxes are found at IoU 0.50 but not tightly placed |
  | `abs_error` (count, quantiles, largest errors) | RMSE − MAE | The largest errors explain the gap, from RMSE − MAE recomputed without them |

  - Evidence that does not agree with the recorded metrics is reported as such, with no cause. For example, the mean per-class F1 must equal `macro_f1`, and RMSE and MAE must fit the quantiles.
  - No cause is given from quantiles alone, from AP that does not fall, or for a gap that was not observed. A fall between two thresholds with no AP between them is not placed.
  - A cause raises the metric's support level to `diagnose`. `record_evaluation.py --evidence FILE` attaches evidence and checks it.
  - Report records list their `evidence`, and diagnostic results carry `evidence` and `cause`.
- `data_profile.format` is `yolo` or `coco`.

## Changed

- The data saturation warning lists a run as possibly unconverged when its best epoch is its last, or when the training convergence verdict (PRD §6.6) is not met. On the real VOC scaling runs, the first test alone missed 4 of the 10 runs that were still rising.
- `performance_degradation` names a temporary dip that later evaluations may recover from as its first possible cause, and its check asks first whether training had finished.

## Validation

The diagnostic rules were checked on 9 published Detectron2 and MMDetection training logs and the 10 VOC scaling runs. Details are in [docs/validation/real-cases.md](https://github.com/wookmin/performance-is-errthing/blob/main/docs/validation/real-cases.md).

- The tool's verdicts equal an independent implementation of the rules, on every full log and at every cut of every log.
- Each verdict was compared with what the rest of the real log showed. `still_improving` was right at 309 of 319 cuts, but always answering "still improving" would be right at 311. It caught none of the 8 cuts whose next window did not improve. Its verdict alone should not decide whether to stop or continue training.
- Every drop of more than 1pp before the end of training later recovered.
- The saturation holdout on VOC is unchanged: +0.35pp, inside the 90% interval. It is still checked on one dataset only.

## Fixed

- `--run` naming a directory: a run file in it that resolves outside the project is refused before it is read.
- `record_evaluation.py --split-path`:
  - Same-named directories, such as `batch_01/images` and `batch_02/images`, no longer give the same split hash.
  - Symbolic links are not resolved, so moving a linked image to another class changes the hash.
  - The hash of a single directory without links is unchanged.
- `train_val_gap`: a checkpoint known only by name also needs a step on both records.
- Data saturation: when the analyzed run is past a lower bound on the saturation point, the images still needed are shown as unknown ("≥ 0"), not as "more than 0".

## Upgrade

```bash
claude plugin marketplace update performance-is-errthing
```

```bash
claude plugin update performance-is-errthing@performance-is-errthing
```

Then restart Claude Code. Full history is in the [changelog](https://github.com/wookmin/performance-is-errthing/blob/main/CHANGELOG.md).
