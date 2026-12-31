# Troubleshooting

## Installation

### `/plugin install` succeeds but the skill does not load

Plugin versions before 0.2.1 failed to load with a conflicting-manifests error. Update the marketplace and the plugin, then restart Claude Code:

```bash
claude plugin marketplace update performance-is-errthing
```

```bash
claude plugin update performance-is-errthing@performance-is-errthing
```

### `performance-is-errthing requires jsonschema>=4.18`

The installed jsonschema predates 4.18, which is common with distribution packages such as Ubuntu 24.04's `python3-jsonschema`. Install from PyPI:

```bash
pip install PyYAML "jsonschema>=4.18"
```

### The skill appears twice

It is installed both as a plugin and as a personal skill. Keep one: remove `~/.claude/skills/performance-is-errthing`, or uninstall the plugin with `claude plugin uninstall performance-is-errthing@performance-is-errthing`.

### The personal skill is not found after copying

`~/.claude/skills/performance-is-errthing/SKILL.md` must exist. If `~/.claude/skills` did not exist when you ran `cp -R`, the files landed directly in `~/.claude/skills`. Remove them, run `mkdir -p ~/.claude/skills`, and copy again.

## Running the analysis

| Message or exit code | Cause and fix |
|---|---|
| `error: PATH is not a directory` (exit 2) | `--project` does not point to a directory. |
| `error: --output must not point inside the project` (exit 2) | The tool never writes into the project. Write the JSON report elsewhere. |
| `error: --output ... could not be written` (exit 2) | The path is a directory, lies below a file, or this account may not write to it or to its directory. The report was still printed, and a file that was there is unchanged; name another file to save it. |
| `error: inspector.yaml ...`, `evaluations.json ...` or `scaling_runs.yaml ...` (exit 2) | The file is not valid, does not match its schema, or points outside the project. The message names the file or the place in it, never the value. See [configuration](skills/performance-is-errthing/references/configuration.md). |
| `error: ... could not be read` (exit 2) | The account running the script may not read that file or directory. Allow reading it, or run the script outside a sandbox that blocks it. |
| `error: --run ...` or `error: inspector.yaml: run ...` (exit 2) | The named run is missing, outside the project, or not a run file. Name a `results.csv`, a Detectron2 `metrics.json`, an MMDetection `vis_data/scalars.json`, or the directory holding one, relative to the project. |
| `internal error: report failed schema validation` (exit 3) | A bug. Please [open an issue](https://github.com/wookmin/performance-is-errthing/issues/new/choose) with the redacted output. |

## Reading the report

### Accuracy is `UNKNOWN`

The reason is in the Source column. For an Ultralytics run, its `results.csv` is missing, empty, or lacks the `metrics/mAP50-95(B)` column, or its task has no box metrics, such as `classify`. For Detectron2 and MMDetection, the log has no COCO box evaluation. The tool never substitutes another metric.

### GPU metrics are `UNKNOWN`

`nvidia-smi` is unavailable or returned no readable usage on the analysis host, as on macOS or a machine without an NVIDIA driver. GPU metrics describe the analysis host, not the training device.

### A baseline comparison is `PARTIAL`

Something could not be verified, and the observation lists what. Most often no validation split hash is recorded for the run under `training_runs`, or the evaluator version is unknown or differs. If the reason names a split hash recorded before 0.14.0, record it again as [Getting the split hash](skills/performance-is-errthing/references/configuration.md#getting-the-split-hash) says. See [interpreting results](skills/performance-is-errthing/references/interpreting-results.md).

### `run_search_incomplete` appears

A directory or run file in the project may not be read by this account, so the newest run may be there and the report may describe an older one. Allow reading the paths it names and run the skill again, or name the run with `--run` or `run` in `inspector.yaml`.

### `unreadable_files` appears, or the split hash is `—`

Some images or labels the dataset points to are missing, outside the project, protected, or not readable by this account. They are left out of the counts and leakage checks, and their split gets no hash. Copy them into the project or allow reading them, then run the skill again.

### Data sufficiency is `> N`, `< N`, or `UNKNOWN`

It is a bound, not an exact number of images: doubling the data from `N` images still gained more than `epsilon` (`> N`), or the last doubling gained less (`< N`). It needs a `scaling_runs.yaml` with runs at 4 or more data scales, and at least 2 runs at the largest scale and at the largest scale at most half of it. See [data saturation](skills/performance-is-errthing/references/interpreting-results.md#data-saturation).

### `validation_split_changed` remains after cleaning the dataset

The warning is correct: accuracy comes from the training run's `results.csv`, computed on the old split. A standalone validation does not update that file. Train a new run on the current split and record its hash as a new `training_runs` entry. Do not replace the hash recorded for the old run.
