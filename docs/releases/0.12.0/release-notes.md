A minor release from validating the diagnostic rules on real runs that train past their best, evaluate on the train split, and record class breakdowns. The report `schema_version` is now `0.12.0`. It adds one field, so 0.11.0 and earlier reports still validate, but a validator pinned to the 0.11.0 schema rejects reports that include it.

## Added

- **Runs that end below their best epoch.** The Ultralytics report showed only the best epoch's value, in the metrics table and on the training bar. A run that ended 20pp lower looked healthy, and the only advice was to train longer. A `below_best_epoch` warning now appears when the last epoch is below the best by more than the convergence `delta`. It gives both values and the epoch with the lowest validation loss, and says that the metrics table reports the best epoch. Its possible causes depend on the run:
  - Best epoch early: the learning-rate or warmup schedule.
  - Validation loss lowest before the last epoch: overfitting.
  - Training not converged: a temporary dip.
- **The last epoch on the training bar.** When the last epoch is below the best, the bar line adds `→ last X% (epoch N, −Ypp from best)` (`progress.training.last`).

## Changed

- **Recovering below an earlier best.** When `not_converged` comes only from a rise that has not regained an earlier best, its first possible cause says so instead of "too few epochs".
- **Installs follow release tags.** The marketplace entry installs the plugin from its release tag instead of the latest commit on `main`. A new install used to get unreleased changes under the previous version number.

## Fixed

- **`train_val_gap` pairing.** Each train record was paired with every val record of the same model. A run evaluated at several checkpoints therefore got a `not_applied` result for every other checkpoint and seed: 1,381 of them on 74 real records. A train record is now judged only against val records of the same model version and checkpoint. A train record without one, or a metric without a declared threshold, is reported once.

## Documentation

- [Real-case validation](https://github.com/wookmin/performance-is-errthing/blob/main/docs/validation/real-cases.md), new section 4, covers:
  - Four 200-image VOC runs that end 6.4–29.0pp below their best.
  - 102 train and val evaluation records.
  - A VOC crop classifier whose top-1 vs macro-F1 gap is explained by class imbalance.

  On stalled runs, the convergence rules called 200 of 320 cuts converged. With the default `delta`, about one in three stalled windows is still called improving. Section 4 also lists what is still not shown: overfitting after a mid-training peak, `overfitting_suspected` on real data, and regression evidence.
- README: Detectron2 and MMDetection datasets are profiled when `coco` in `inspector.yaml` names them.

## Upgrade

```bash
claude plugin marketplace update performance-is-errthing
```

```bash
claude plugin update performance-is-errthing@performance-is-errthing
```

Then restart Claude Code. Full history is in the [changelog](https://github.com/wookmin/performance-is-errthing/blob/main/CHANGELOG.md).
