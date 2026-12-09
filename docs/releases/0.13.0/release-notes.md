A minor release that replaces the `overfitting_suspected` rule with one validated on real runs. The report `schema_version` stays `0.12.0`: the new `overfitting_evidence` field sits in the convergence conditions, which the schema leaves open, so reports validate against the 0.12.0 schema.

## Changed

- **`overfitting_suspected` compares the epochs around the best with the last epochs.** The previous rule, validation loss rising for 10 epochs in a row after its minimum, never fired at the end of a real run. That included four runs whose validation loss rose 27–100%, and two runs that overfit after a mid-training peak, where it fired only before the peak. The warning now appears when the best epoch is past the first convergence `window` and at least a `window` before the last, and, comparing the last `window` epochs with the `window` epochs centred on the best, all three hold:
  - The median primary metric is lower by more than `delta`.
  - The median validation loss is higher.
  - The median training loss is lower.

  The medians and both spans are recorded as `overfitting_evidence` in the convergence conditions, and the warning states them. Its suggested check is to evaluate best.pt and last.pt on both the training and validation splits. Runs without training or validation loss columns get no warning.

## How it was validated

The rule was chosen on 18 runs and its definition fixed. It was then judged on 6 new VOC runs (yolo11n, 200 or 1,002 images, augmentation on or off, two seeds) under a decision rule written before training:

- No false alarm in 4 recovery episodes (a best after epoch 10, at least 10 epochs below it, then regained) from 2 configurations.
- A firing at the end of all 4 runs that ended in a lasting decline.

Limits:

- The rule reads losses, not training accuracy. In 3 of the lasting declines it flagged, all with augmentation, training-split accuracy had stopped rising, so they were not overfitting by the criterion written beforehand.
- It does not fire when the best epoch is within the first `window`; `below_best_epoch` covers those runs.
- It is shown on VOC with yolo11n only.

## Documentation

- [Real-case validation](https://github.com/wookmin/performance-is-errthing/blob/main/docs/validation/real-cases.md) adds:
  - Section 5: a regression on UCI Auto MPG, whose RMSE − MAE gap is explained by the largest errors.
  - Section 6: the COCO checks on the official val2017 annotations.
  - Section 7: overfitting after a mid-training peak, the rule comparison, and the validation runs.

## Upgrade

```bash
claude plugin marketplace update performance-is-errthing
```

```bash
claude plugin update performance-is-errthing@performance-is-errthing
```

Then restart Claude Code. Full history is in the [changelog](https://github.com/wookmin/performance-is-errthing/blob/main/CHANGELOG.md).
