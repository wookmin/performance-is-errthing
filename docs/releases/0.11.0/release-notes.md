A minor release that stops the report from claiming more than its inputs show. The report `schema_version` is now `0.11.0`. It adds two values, so 0.10.0 and earlier reports still validate, but a validator pinned to the 0.10.0 schema rejects reports that use them.

## Changed

- **No framework without a run file.** A project with no training run file, such as one with only `evaluations.json`, has `framework.name: null` and the Framework line "none detected (no training run file found)". It used to say Ultralytics YOLO.
- **Unknown position against the saturation interval.** The data saturation section's `data_status` is `unknown` when a bound of the saturation size interval lies outside the supported range on the data's side. It used to say `within_interval`, which the interval did not show.
- **Where the AP falls.** For mAP50 vs mAP50-95, the cause says most of the AP fall lies between two thresholds only when more than half of it does. Otherwise it names the largest fall between adjacent thresholds.

## Fixed

- **Linked class directories in the split hash.** `record_evaluation.py --split-path` did not enter linked directories, so images in a class folder that is a symbolic link were left out of the hash and could change without changing it. Linked directories are now followed, and a link back to a parent is entered once. The hash of a directory without links is unchanged.
- **macro-F1 and classes without samples.** Evaluators differ on classes without samples. A recorded `macro_f1` now agrees with the evidence if it counts a never-seen confusion-matrix label as F1 0 or leaves it out, or keeps or leaves out a listed class with no samples. Such records used to be reported as a mismatch.
- **RMSE against a full error list.** When the largest errors list every sample, an RMSE or MAE they do not give is a mismatch, and no cause is given. It used to give a cause.

## Documentation

- The real-case validation states its tolerance: no run ends more than 0.5pp below its best. At 0.2pp, one VOC run is flagged 0.27pp below its best, within the seed-to-seed spread.
- [docs/validation/install.md](https://github.com/wookmin/performance-is-errthing/blob/main/docs/validation/install.md) names the diagnostics the Detectron2 and MMDetection examples give, and adds PowerShell commands for checking an NVIDIA host on Windows.

## Upgrade

```bash
claude plugin marketplace update performance-is-errthing
```

```bash
claude plugin update performance-is-errthing@performance-is-errthing
```

Then restart Claude Code. Full history is in the [changelog](https://github.com/wookmin/performance-is-errthing/blob/main/CHANGELOG.md).
