A minor release that reads Detectron2 and MMDetection 3.x training logs, and picks the framework to analyze from the project's newest run file. The report `schema_version` is now `0.7.0`. The new `framework` section is an addition, so 0.6.0 and earlier reports still validate.

## Added

- **Detectron2 and MMDetection 3.x logs.** In a project that trains with either framework, the report shows COCO box AP from the last evaluation in the training log:

  | Framework | File | Keys | Scale in the log |
  |---|---|---|---|
  | Detectron2 | `metrics.json` | `bbox/AP`, `bbox/AP50` | 0–100 |
  | MMDetection 3.x | `vis_data/scalars.json` | `coco/bbox_mAP`, `coco/bbox_mAP_50` | 0–1 |

  - The value as the log recorded it and its scale are kept next to the converted ratio. A value that is not finite, or that falls outside the documented scale (such as MMDetection's −1 for "not computable"), is `UNKNOWN` with the reason.
  - Each value points to its log line and step. Detectron2 steps are iterations. MMDetection steps are counted as evaluations (1st, 2nd, …), because the log does not record whether its `step` is an epoch or an iteration.
  - The last evaluation is also added to the Evaluations section as `detectron2-final` or `mmdetection-final`. To compare it with a baseline, add the baseline to `evaluations.json`.
  - Python config files (Detectron2 LazyConfig, MMEngine `.py` configs) are never read or executed.
- **Checked against real logs.** The adapter was checked against values read by hand from two published model-zoo logs. Trimmed copies, with their source URLs and sha256, are in `tests/fixtures/frameworks/`.

  | Log | Report | Model zoo table |
  |---|---|---|
  | Detectron2 `faster_rcnn_R_50_FPN_1x` | 37.9% | 37.9 |
  | MMDetection RTMDet-tiny | 40.9% | 41.1 |

  The RTMDet-tiny table value differs from the last evaluation in its own training log. The report gives what the log records.
- **Framework detection.** The skill looks for `results.csv`, `metrics.json`, and `vis_data/scalars.json`, and analyzes the framework of the most recently modified one.
  - Only that framework's metrics and the GPU metrics are listed. A Detectron2 or MMDetection project no longer lists YOLO-only metrics as `UNKNOWN`.
  - The report's new `framework` section, and a "Framework" line in Markdown, name the framework and the log it read. They also count any run files of other frameworks, which were not analyzed.

## Not yet supported

For Detectron2 and MMDetection projects, the following are `UNKNOWN` with a reason:

- The data profile and leakage checks: there is no COCO annotation parser yet.
- The convergence check and training bar: these work in epochs.

MMDetection 2.x `.log.json` files are not read.

## Upgrade

```bash
claude plugin marketplace update performance-is-errthing
```

```bash
claude plugin update performance-is-errthing@performance-is-errthing
```

Then restart Claude Code. Full history is in the [changelog](https://github.com/wookmin/performance-is-errthing/blob/main/CHANGELOG.md).
