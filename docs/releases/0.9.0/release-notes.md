A minor release that lets you choose which run is analyzed, diagnoses Detectron2 and MMDetection logs as series, adds a tool for recording evaluations with their evidence, and stops the diagnostic rules from grouping records whose setup is unknown. The report `schema_version` is now `0.9.0`. The new field is an addition, so 0.8.0 and earlier reports still validate.

## Added

- **Choose the analyzed run.** Name the run in `inspector.yaml` or on the command line, instead of moving or deleting newer run files. `--run` takes precedence.

  ```yaml
  run: runs/detect/train3          # or output/metrics.json, or an MMDetection run directory
  ```

  - The path is relative to the project root. It may name a `results.csv`, a Detectron2 `metrics.json`, an MMDetection `vis_data/scalars.json`, or the directory holding one.
  - A choice that is missing, outside the project, a protected file, not a run file, or a directory with more than one run file is refused with exit code 2. The newest run is never used in its place.
  - The report says how the run was chosen, in `framework.selected_by` and on the Markdown Framework line: `command_line`, `inspector_yaml`, `newest_modified`, or `none`.
- **Detectron2 and MMDetection logs as series.** Every evaluation line of the log is now a record, not only the last, so the diagnostic rules can read the log over time. An `evaluations.json` holding only `diagnostics` is enough. Declare `convergence` in `iteration` for Detectron2 and in `evaluation_index` for MMDetection.
  - Earlier evaluations are `{framework}-line-<n>`, where `<n>` is the line number. The last is still `{framework}-final`.
  - A log with more than 500 evaluations keeps its last 500. The Markdown shows earlier evaluations in one table.
- **`scripts/record_evaluation.py`.** Run it right after an evaluation to print one `evaluations.json` record with its evidence. It writes nothing into the project and never reads or runs a Python config.

  ```bash
  python3 scripts/record_evaluation.py --project . \
    --evaluation-id v3-val-e30 --model-id resnet50 --checkpoint runs/v3/epoch_30.pt \
    --task classification --split val --dataset-id flowers102 --split-path data/val \
    --training-run runs/v3 --step 30 --step-unit epoch --evaluator torchmetrics \
    --condition input_size=224 --metric top1_accuracy=91.3:percent
  ```

  | Evidence | Recorded as |
  |---|---|
  | Evaluation set | `split_hash` from the files' relative paths and bytes, so moving the set does not change it. `--data-yaml` gives the same hash as the report's `val_split_hash`. |
  | Evaluator | The exact version given, else the version installed in the running Python, else a pinned version in a lockfile |
  | Checkpoint | Its name and sha256 |
  | Conditions | Typed values, such as `input_size: 224` |

  Missing evidence is left `null`, and a note says which comparisons and diagnostics will not apply.

## Changed

- The "multiple runs" observation appears only when the newest of several runs was chosen for you. It now suggests `run` or `--run` instead of moving or removing older runs.

## Fixed

- **Missing setup values are no longer taken as equal.** Before, records without a `training_run`, an evaluator version, or a `split_hash` could be grouped into one series.
  - A series now needs a `training_run`.
  - Records not read from one log file also need the exact evaluator version, the `split_hash`, and the metric's required conditions.
  - The reason and the needed input are shown when a series is refused.
- `train_val_gap`: a checkpoint known only by name, with no sha256, now needs the same `training_run` on both records. The metric's required conditions must be recorded.
- `metric_relation` reads only the last step of a series, so the earlier evaluations of a log do not each produce a result.
- A metric with a declared threshold whose records have no step now says so, instead of giving no result.
- `performance_degradation` says the last value is the best of the series instead of "0.0pp worse". The Markdown no longer prints an empty "next level needs" line.

## Upgrade

```bash
claude plugin marketplace update performance-is-errthing
```

```bash
claude plugin update performance-is-errthing@performance-is-errthing
```

Then restart Claude Code. Full history is in the [changelog](https://github.com/wookmin/performance-is-errthing/blob/main/CHANGELOG.md).
