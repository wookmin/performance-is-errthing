A minor release that picks the best among the setups you measured that fit your deployment device. Hardware does not change a setup's accuracy; it changes which setups you can run. The report `schema_version` is now `0.5.0`, and earlier reports still validate.

## Added

- **Environment best.** Add an optional `deployment` section to `evaluations.json`. It names the deployment device, the accuracy metric to compare, constraints such as `latency_p95 ≤ 50 ms` or `peak_memory ≤ 2 GiB`, and the setups (model, input size, precision and so on). Each setup points to an evaluation record with its accuracy and to records measured on the device.
  - **Constraint checks.** Each constraint is `pass`, `fail`, or `unmeasured`. A measurement counts only if its record's `conditions.device` is the deployment device. Measurements from another device, missing measurements, and metrics measured twice are `unmeasured`, and `unmeasured` never counts as a pass. A value equal to the limit passes.
  - **Measured-accuracy ranking.** Setups that pass every constraint are ranked by accuracy, with the difference from the best in the metric's unit. For lower-is-better metrics such as `rmse`, the lowest is best. The ranking is `UNKNOWN` with a reason if the setups' accuracy records do not share one evaluator version and split hash.
  - **Saturation-point ranking.** If every eligible setup has its own `scaling_runs` estimate, a separate ranking by saturation-point performance is shown with intervals. When an interval overlaps the best one's, the order is reported as not established.
  - The two rankings are never merged into one ranking or score. The report says "best among measured setups" and never estimates setups that were not measured.
- **`peak_memory`** standard metric (GiB, lower is better) for memory constraints.
- **Example** in `skills/performance-is-errthing/examples/deployment/`. It has four setups: two pass, one exceeds the latency limit, and one is unmeasured.

## Upgrade

```bash
claude plugin marketplace update performance-is-errthing
```

```bash
claude plugin update performance-is-errthing@performance-is-errthing
```

Then restart Claude Code. Full history is in the [changelog](https://github.com/wookmin/performance-is-errthing/blob/main/CHANGELOG.md).
