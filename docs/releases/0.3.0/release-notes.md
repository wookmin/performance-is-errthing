A minor release that reads evaluation results for models other than YOLO, adds a training progress bar, and runs on macOS and Windows. The report `schema_version` is now `0.3.0`. Its new `progress` and `evaluations` sections are additions, so 0.2.0 reports still validate.

## Added

- **`evaluations.json` for any model.** Record evaluation results for detection, classification, or regression models in an optional `evaluations.json` at the project root. No YOLO files are needed. Each record is one evaluation at one point in time: model, split, split hash, evaluator, conditions, metrics, and source.
  - Standard metrics have fixed definitions: `top1_accuracy`, `macro_f1`, `rmse`, `mae`, `latency_p50`, `latency_p95`, `throughput`, `box_map50_95`, and `box_map50`. Other metrics are defined as `custom.` metrics.
  - Values your evaluator reports on a 0–100 scale are converted to [0, 1] when you declare `"raw_scale": "percent"`. The raw value is kept. A ratio outside [0, 1] with no declared scale is refused, not guessed.
  - A gap to a baseline (`current − baseline`, in percentage points for ratios) is shown only when the evaluator package and exact version, the split hash, and the conditions match. Otherwise the comparison is `PARTIAL` or `NOT_COMPARABLE`, with the reasons and no gap. For `rmse`, a lower value is marked as improved; the gap keeps its sign.
  - The report shows each metric's support level (`read`, `compare`) and the input needed for the next level. Complete classification and regression examples are in `skills/performance-is-errthing/examples/`.
- **Training progress bar.** A new Training Progress section shows the primary metric from the first logged epoch to the best epoch, with the gain in percentage points, the convergence result, and whether the best epoch is the last one. The first epoch is not presented as performance before training.
- **macOS and Windows.** The analysis host's CPU or Apple chip, RAM, and core and thread counts are now detected on macOS and Windows as well as Linux, with or without a GPU. CI runs on all three.

## Fixed

- **Executables from the project.** Allowlisted commands such as `nvidia-smi` were run by name. A binary in the analyzed project (for example an activated project virtualenv), in the current directory, or on a relative `PATH` entry could run in place of the system tool. Commands now run by an absolute path, and such executables are skipped.
- **Unreadable `PATH` entries.** A `PATH` directory the user could not read stopped the whole inspection. It is now skipped; if no usable executable is found, only the affected hardware details are `UNKNOWN`.
- **Out-of-range accuracy.** An accuracy value outside [0, 1] in `results.csv` made the report fail validation with exit code 3. The run is now refused with the column and epoch.
- **Legacy console encodings.** Printing a report with non-ASCII class names crashed on consoles such as cp1252 on Windows. Reports are now printed and written as UTF-8.
- Schema errors for an object missing several required properties are printed once, and the analysis host's details no longer fall back to sources outside the allowlist.

## Not yet

Diagnoses for `evaluations.json` records, moving the YOLO analysis into an adapter, and Detectron2 and MMDetection support are planned for later releases. In a project with only `evaluations.json`, the YOLO metrics are listed as `UNKNOWN` because there is no YOLO run.

## Upgrade

```bash
claude plugin marketplace update performance-is-errthing
```

```bash
claude plugin update performance-is-errthing@performance-is-errthing
```

Then restart Claude Code. Full history is in the [changelog](https://github.com/wookmin/performance-is-errthing/blob/main/CHANGELOG.md).
