<h1 align="center">performance-is-errthing</h1>

<p align="center">
  Read-only, evidence-based performance diagnostics for Ultralytics YOLO projects, packaged as a <a href="https://code.claude.com/docs/en/skills">Claude Code skill</a>.
</p>

<p align="center">
  <a href="https://github.com/wookmin/performance-is-errthing/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/wookmin/performance-is-errthing/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://github.com/wookmin/performance-is-errthing/releases/latest"><img alt="Release" src="https://img.shields.io/github/v/release/wookmin/performance-is-errthing"></a>
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green"></a>
</p>

---

**performance-is-errthing** answers *"how well is my model doing, and what is holding it back?"* with numbers you can trace. It inspects a YOLO project's dataset, training logs, and hardware. For any other model, such as a classifier or a regressor, it reads the evaluation results you record in `evaluations.json`. In both cases it compares against a baseline only when the evaluation conditions provably match. When the evidence is missing or incomparable, it says so instead of guessing.

> **Current release:** 0.6.0 (2026-12-07). See the [changelog](CHANGELOG.md).

## Contents

- [Principles](#principles)
- [Quick start](#quick-start)
- [Installation](#installation)
- [Usage](#usage)
- [What it reports](#what-it-reports)
- [Configuration](#configuration)
- [Supported environments](#supported-environments)
- [Security model](#security-model)
- [Documentation](#documentation)
- [Contributing](#contributing)
- [License](#license)

## Principles

| Principle | What it means in practice |
|---|---|
| **Deterministic** | Python scripts collect and compute every value. Claude only explains the finished report. |
| **Evidence attached** | Every value records its source file, measurement conditions, evaluator version, and method. |
| **Comparable or nothing** | A gap to a baseline is reported only when the metric, evaluator version, evaluation split, and conditions match. Otherwise the comparison is `PARTIAL` or `NOT_COMPARABLE`, with the reason. |
| **No composite score** | Metrics with different units are reported separately and never blended into a single grade. |
| **Refuses when unsure** | Missing or unusable evidence yields `UNKNOWN`, the reason, and the input needed to compute it. |
| **Read-only** | It never imports project code, loads checkpoints, installs packages, runs training or inference, or writes into the project. |

## Quick start

```bash
pip install PyYAML "jsonschema>=4.18"
```

Then, in Claude Code:

```
/plugin marketplace add wookmin/performance-is-errthing
/plugin install performance-is-errthing@performance-is-errthing
```

Restart Claude Code, open your YOLO project, and ask *"How is my model performing?"*, or run:

```
/performance-is-errthing:performance-is-errthing
```

## Installation

### Requirements

- Python 3.10 or later
- [`PyYAML`](https://pypi.org/project/PyYAML/) 6.0+ and [`jsonschema`](https://pypi.org/project/jsonschema/) 4.18+

> [!NOTE]
> Some distribution packages are too old. Ubuntu 24.04's `python3-jsonschema`, for example, predates 4.18. Install from PyPI with the command above, or with `pip install -r skills/performance-is-errthing/scripts/requirements.txt`.

### Option 1: Claude Code plugin (recommended)

```
/plugin marketplace add wookmin/performance-is-errthing
/plugin install performance-is-errthing@performance-is-errthing
```

Plugin skills are namespaced, so the command is `/performance-is-errthing:performance-is-errthing`. To upgrade later:

```bash
claude plugin marketplace update performance-is-errthing
```

```bash
claude plugin update performance-is-errthing@performance-is-errthing
```

### Option 2: Personal skill

```bash
git clone https://github.com/wookmin/performance-is-errthing.git
```

```bash
mkdir -p ~/.claude/skills
```

```bash
cp -R performance-is-errthing/skills/performance-is-errthing ~/.claude/skills/
```

The command is then `/performance-is-errthing`. Install either the plugin or the personal skill, not both, or the skill appears twice.

### Option 3: Command line, without Claude Code

```bash
python3 skills/performance-is-errthing/scripts/run_inspection.py --project path/to/yolo-project
```

## Usage

The skill runs when you ask Claude about model accuracy, training convergence, dataset problems or leakage, or hardware use, or when you invoke the command directly. It passes an optional project directory to the analysis script, which prints a Markdown report; Claude then walks you through it.

Command-line options:

| Option | Default | Description |
|---|---|---|
| `--project PATH` | current directory | Root of the YOLO project to analyze |
| `--json` | off | Print the JSON report instead of Markdown |
| `--output FILE` | none | Also write the JSON report to `FILE`. Must be outside the project. |
| `--gpu-samples N` | `3` | Number of `nvidia-smi` samples |
| `--gpu-interval SECONDS` | `1.0` | Seconds between GPU samples |

Exit codes: `0` success, `2` invalid arguments or configuration, `3` internal schema validation failure.

## What it reports

### Example

```
| Metric               | Value                                     | Status    | Comparability   |
|----------------------|-------------------------------------------|-----------|-----------------|
| box_map50_95         | current 82.0%, baseline 85.2%, gap −3.2pp | MEASURED  | SAME_CONDITIONS |
| training_convergence | NOT_MET                                   | MEASURED  | N/A             |
| data_sufficiency     | 5228 images                               | ESTIMATED | N/A             |
| gpu_compute_activity | 78.0%                                     | MEASURED  | N/A             |
```

A training bar shows how far training moved the primary metric, from the value after the first epoch (`▓`) to the best epoch (`█`), on the metric's 0–100% axis:

```
first epoch 30.0% → best 82.0% (epoch 14 of 30, +52.0pp)
0% ▓▓▓▓▓▓▓▓▓▓▓▓█████████████████████░░░░░░░ 100%
```

Each report also contains a dataset profile, train/val leakage findings, device profiles, and observations written as **fact → possible causes → how to verify**:

```
### [WARNING] validation_split_changed
- Observed: The validation split recorded for the analyzed run differs from the current one; ...
- Possible causes: validation images or labels were added, removed, or edited after training
- Verify by: train a new run on the current split and record that run's split hash under training_runs; ...
```

### Metrics

| Metric | Description |
|---|---|
| `box_map50_95` | Primary accuracy: mAP over IoU 0.50–0.95 at the best epoch |
| `box_map50` | Secondary accuracy: mAP at IoU 0.50 at the same epoch |
| `training_convergence` | Whether the primary metric has plateaued, with an overfitting flag |
| `data_sufficiency` | Estimated training-set size $D^*$ past which doubling the data adds less than a set gain |
| `gpu_memory_used`, `gpu_compute_activity` | GPU memory and kernel activity sampled with `nvidia-smi` |
| `throughput` | Throughput you measured and recorded, with optional baselines |
| `runtime_compatibility` | Whether installed `ultralytics` and `torch` versions are supported |

### Checks and observations

- **Leakage:** identical images across splits (`ERROR`) and capture-session overlap by filename pattern (`WARNING`).
- **Dataset profile:** images, labels, empty and malformed labels per split, and instances per class.
- **Training:** non-convergence, overfitting, and runs whose best epoch is the last.
- **Comparability:** baselines measured under different conditions, and validation splits that changed after training.

### Data saturation

Given training runs at several data scales, the skill fits $A(D) = A_\infty - aD^{-b}$ and reports $D^*$ with a 90% bootstrap interval, the asymptote $A_\infty$, and a holdout prediction of the largest scale. On PASCAL VOC2007 (5 scales × 2 seeds, YOLO11n), the holdout prediction was within **0.35pp** of the measured accuracy. See the [requirements document](docs/PRD.en.md#122-v02) for the full validation.

The Saturation Bar places the current run on the same curve. It shows accuracy and data size as separate lines, never as one percentage:

```text
0% ████████████░░░░░│░░░░░░┊░░░░░░░░░░░░░░░ 100%
█ current measurement · │ saturation point · ┊ A∞ (reference)
- Accuracy: current 30.0% · curve at the same data size 41.7% · saturation point 42.9%, gap +12.9pp
- Data: current 120 images · saturation point about 137 images, below the saturation size · doubling the data: +5.3pp
```

The saturation point is where doubling the data gains less than `epsilon`. It is not a maximum. If accuracy falls at a larger scale, the curve is not fitted and the decline is reported instead.

## Configuration

All files are optional and live in the project root.

| File | Purpose |
|---|---|
| [`evaluations.json`](skills/performance-is-errthing/references/configuration.md#evaluationsjson) | Evaluation results and baselines for any model, including classification and regression, with no YOLO files needed, and setups to compare under a deployment device's latency and memory limits ([examples](skills/performance-is-errthing/examples)) |
| [`inspector.yaml`](skills/performance-is-errthing/references/configuration.md) | Baselines, the validation split hash recorded for each training run, throughput measurements, and device details |
| [`scaling_runs.yaml`](skills/performance-is-errthing/references/configuration.md#scaling_runsyaml) | Training runs at several data scales for the saturation estimate |

## Supported environments

| Item | Support |
|---|---|
| Task | Object detection |
| Framework | Ultralytics YOLO (`ultralytics` 8.x): full analysis. Detectron2 (`metrics.json`) and MMDetection 3.x (`vis_data/scalars.json`): COCO box AP from the last evaluation in the training log |
| Data format | YOLO (`data.yaml` + `labels/*.txt`) |
| Analysis host | Linux, macOS, and Windows, with or without a GPU; CPU and RAM details on all three (tested in CI) |
| GPU metrics | NVIDIA GPUs via `nvidia-smi` on Linux and Windows |
| Python | 3.10, 3.11, 3.12, 3.13 (tested in CI) |

Pose estimation, segmentation, other accelerators, MMDetection 2.x logs, and COCO-format datasets are not supported yet.

## Security model

- Paths that resolve outside the project root, through absolute paths, `..`, or symbolic links, are never read.
- Hidden files and directories (such as `.env` or `.aws/`) and credential files are never read.
- Only an allowlist of exact commands (`nvidia-smi` queries, `lscpu`, `sysctl` queries on macOS, `nvcc --version`) may run, without a shell and with a timeout. Each runs by an absolute path from `PATH`; executables inside the project or the current directory, and relative `PATH` entries, are never used. On Windows, CPU and memory details come from the registry and an operating system API, without running any command.
- Validation errors never echo input values, and the report never contains absolute paths.

## Documentation

| Document | Contents |
|---|---|
| [Interpreting results](skills/performance-is-errthing/references/interpreting-results.md) | Status and comparability values, metric caveats, how to read the saturation estimate |
| [Configuration](skills/performance-is-errthing/references/configuration.md) | `inspector.yaml` and `scaling_runs.yaml` reference |
| [Product requirements](docs/PRD.en.md) ([한국어](docs/PRD.md)) | Design, policies, and acceptance criteria |
| Schemas | [Report](skills/performance-is-errthing/assets/schemas/report.schema.json) · [Device](skills/performance-is-errthing/assets/schemas/hardware.schema.json) · [Configuration](skills/performance-is-errthing/assets/schemas/inspector-config.schema.json) · [Scaling runs](skills/performance-is-errthing/assets/schemas/scaling-runs.schema.json) |
| [Troubleshooting](TROUBLESHOOTING.md) | Installation problems, error messages, and common report questions |
| [Changelog](CHANGELOG.md) · [Release notes](docs/releases) | Release history |
| [Security policy](SECURITY.md) | Supported versions and private vulnerability reporting |

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for the development setup, test requirements, documentation rules, and release process. Report security issues privately as described in [SECURITY.md](SECURITY.md).

## License

Released under the [MIT License](LICENSE).
