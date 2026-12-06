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
| `error: inspector.yaml ...` (exit 2) | The configuration does not match its schema. See [configuration](skills/performance-is-errthing/references/configuration.md). |
| `internal error: report failed schema validation` (exit 3) | A bug. Please [open an issue](https://github.com/wookmin/performance-is-errthing/issues/new/choose) with the redacted output. |

## Reading the report

### Accuracy is `UNKNOWN`

The run's `results.csv` is missing, empty, or lacks the `metrics/mAP50-95(B)` column. The reason column names which one. The tool never substitutes another metric.

### GPU metrics are `UNKNOWN`

`nvidia-smi` is unavailable or returned no readable usage on the analysis host, as on macOS or a machine without an NVIDIA driver. GPU metrics describe the analysis host, not the training device.

### A baseline comparison is `PARTIAL`

No validation split hash is recorded for the run under `training_runs`, or the evaluator version differs. See [interpreting results](skills/performance-is-errthing/references/interpreting-results.md).

### `validation_split_changed` remains after cleaning the dataset

The warning is correct: accuracy comes from the training run's `results.csv`, computed on the old split. A standalone validation does not update that file. Train a new run on the current split and record its hash as a new `training_runs` entry. Do not replace the hash recorded for the old run.
