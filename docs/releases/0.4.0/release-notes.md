A minor release that places your current run on the data saturation curve, estimates what more data would do, and stops the fit when accuracy falls at a larger data scale. The report `schema_version` is now `0.4.0`; 0.3.0 and 0.2.0 reports still validate.

## Added

- **Saturation bar.** A new Saturation Bar section draws the current measurement (█), the saturation point (│), and the asymptote A∞ (┊) on one 0–100% axis. The title names the metric, model, input size, and `epsilon`, because the saturation point moves with `epsilon`.
  - Accuracy and data size are separate lines, never one number. The accuracy gap (`saturation point − current`, in pp) keeps its sign, even when the training set is already past the saturation size.
  - The data line compares the current training-set size with the saturation size and its interval. "At or above the saturation size" means doubling the data is expected to gain less than `epsilon`, not that accuracy has reached the saturation point.
  - The current run is shown only when its training conditions, recorded split hash, and evaluator version match the scaling runs. Otherwise the report says why it is not shown.
  - The saturation point is not a maximum. A∞ lies above it and is approached only with unlimited data.
- **Effect of more data.** With bootstrap intervals: the gain from doubling the current data, the images needed to reach the saturation point, and the images needed to reach `target_value`. Values beyond `max_extrapolation` are shown as `> N`.
- **Targets against the A∞ interval.** A target below the interval shows the data needed. A target inside the interval cannot be decided by the current experiments; if the point estimate is above it, the data needed on that estimate is shown. A target above the interval is not predicted by adding data alone, and a different model or input size gives a different curve. The report never calls a target unreachable.
- **`below_scaling_curve` observation** when the current run scores below the curve's prediction interval at its own data size. Its possible causes are seed or subset variation, shorter training, or different data. More data is not suggested as the fix.
- **Decline detection.** If a larger data scale's mean accuracy drops below a smaller scale's best mean by more than `decline_tolerance` (default 0.005), the curve is not fitted. When every scale has repeats, the tolerance widens to twice their spread if that is larger. The result is `UNKNOWN` (`non_monotonic_scaling`) with a `data_scale_decline` observation listing the scales, the drop, and possible causes, including sample-wise double descent.

## Changed

- The Data Saturation section no longer says from the point estimate alone whether the fitted asymptote reaches the target. The Saturation Bar shows the target against the A∞ interval instead.
- Accuracy that falls steadily across data scales used to be reported as `unstable_fit`. It is now `non_monotonic_scaling`. Inputs without a decline give the same saturation estimate as before.

## Using it

To see the current run on the saturation bar:

1. Record its split hash under `training_runs` in `inspector.yaml`.
2. Pin the same evaluator version as the scaling runs.
3. Train it with the same conditions as the scaling runs.

See `references/configuration.md`.

## Upgrade

```bash
claude plugin marketplace update performance-is-errthing
```

```bash
claude plugin update performance-is-errthing@performance-is-errthing
```

Then restart Claude Code. Full history is in the [changelog](https://github.com/wookmin/performance-is-errthing/blob/main/CHANGELOG.md).
