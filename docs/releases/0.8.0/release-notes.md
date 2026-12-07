A minor release that diagnoses evaluation records over time and across train and val, using thresholds you declare per metric. The report `schema_version` is now `0.8.0`. The new fields are additions, so 0.7.0 and earlier reports still validate.

## Added

- **Diagnostic rules for evaluation records.** Add a `diagnostics` list to `evaluations.json`. Give each metric's thresholds in that metric's own unit: [0, 1] for ratios, ms for latency, the target's unit for `rmse`. A rule without its threshold is not applied. There are no default thresholds, and the YOLO convergence defaults are never reused for other metrics. Every rule follows the metric's direction, so for `rmse` a decrease is an improvement.

  ```json
  "diagnostics": [
    {"metric_id": "top1_accuracy", "degradation_tolerance": 0.005, "train_val_gap": 0.05,
     "convergence": {"window": 10, "unit": "epoch", "delta": 0.002}},
    {"metric_id": "macro_f1", "relation_gap": 0.05}
  ]
  ```

  | Rule | What it flags | When it applies |
  |---|---|---|
  | `performance_degradation` (WARNING) | The series ended worse than its best by more than `degradation_tolerance` | Records of one setup at 2 or more steps |
  | `still_improving` (INFO) | The metric still improved by more than `delta` in the last `window` of steps | The step unit matches the declared `unit`. The window holds 2 or more evaluations and at least one evaluation comes before it, so sparse evaluations are refused rather than guessed |
  | `train_val_gap` (WARNING) | Train beats val by more than `train_val_gap` | A train and a val record with the same checkpoint (name, and hash if recorded), step, exact evaluator version, dataset, and conditions |
  | `metric_relation` (INFO) | A gap between related metrics: top-1 vs macro-F1, mAP50 vs mAP50-95, or RMSE vs MAE | Both metrics in one record |

  - `metric_relation` gives the fact and what to check, such as per-class F1 or the error distribution, with no cause. Causes need per-class metrics or error distributions, which this release does not take as input.
  - A series is the records of one metric that share the model, split, dataset and split hash, evaluator version, conditions, training run, and step unit. If two records share a step, the series is refused.
- **Diagnostics in the report.** The Evaluations section lists each rule's result: `observed`, `not_observed`, or `not_applied`. A rule that is not applied comes with its reason and the input it needs. Observed rules also appear under Observations in the fact → possible causes → how to verify form. A metric that a rule read reaches the new support level `diagnose`.

## Changed

- An evaluation metric's "next level" hint now points to the diagnostics input a rule needs. Before, it said this version had no diagnoses.

## Not yet supported

Task-specific data checks, such as a classification dataset parser, are planned for a later release.

## Upgrade

```bash
claude plugin marketplace update performance-is-errthing
```

```bash
claude plugin update performance-is-errthing@performance-is-errthing
```

Then restart Claude Code. Full history is in the [changelog](https://github.com/wookmin/performance-is-errthing/blob/main/CHANGELOG.md).
