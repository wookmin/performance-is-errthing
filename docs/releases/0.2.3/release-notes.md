The first public release of **performance-is-errthing**: read-only, evidence-based performance diagnostics for Ultralytics YOLO object detection projects, packaged as a Claude Code skill.

## Highlights

- **Data saturation estimate.** Fits $A(D) = A_\infty - aD^{-b}$ over runs at several data scales and reports $D^*$, the training-set size past which doubling the data adds less than a set gain, with a 90% bootstrap interval and a holdout check. Validated on PASCAL VOC2007 (5 scales × 2 seeds, YOLO11n): the holdout prediction was within 0.35pp of the measured accuracy, and both measurements fell inside the 90% interval.
- **Comparable-or-nothing baselines.** Gaps are reported only when the metric, evaluator version, evaluation split hash, and conditions match. Otherwise the comparison is `PARTIAL` or `NOT_COMPARABLE`, with the reason.
- **Leakage and dataset checks.** Identical images across splits, capture-session overlap, label problems, and class imbalance.
- **Stale-split warning.** `validation_split_changed` warns when the validation split was edited after training, so a cleaned dataset is not mistaken for re-evaluated numbers.
- **Hardware profile.** CPU, RAM, and NVIDIA GPU memory and activity, collected through an allowlist of exact commands.

## Installation

```bash
pip install PyYAML "jsonschema>=4.18"
```

```
/plugin marketplace add wookmin/performance-is-errthing
/plugin install performance-is-errthing@performance-is-errthing
```

Already installed? Run `claude plugin marketplace update performance-is-errthing`, then `claude plugin update performance-is-errthing@performance-is-errthing`, and restart Claude Code.

## Changes in the 0.2 series

- **0.2.3**: Added the `validation_split_changed` warning.
- **0.2.2**: jsonschema older than 4.18 now produces a one-line install hint instead of a traceback.
- **0.2.1**: Fixed the plugin failing to load after `/plugin install` (conflicting manifests).
- **0.2.0**: Data saturation estimate, `data_scaling` report section, and stricter comparability checks. **Breaking:** `data_sufficiency` now uses the unit `images` and status `ESTIMATED`; reports from 0.1.0 do not validate against the new schema.

The report `schema_version` is `0.2.0` for all 0.2.x releases. Full details are in the [changelog](https://github.com/wookmin/performance-is-errthing/blob/main/CHANGELOG.md).

## Known limitations

- GPU usage collection on a real NVIDIA host has not yet been verified outside tests.
- The saturation estimate was validated on one dataset and one held-out scale; in 6 of the 10 validation runs the best epoch was the last.
- Object detection with Ultralytics YOLO 8.x only.

