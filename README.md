<h1 align="center">performance-is-errthing</h1>

<p align="center">
  Read-only, evidence-based performance diagnostics for machine learning models, packaged as a <a href="https://code.claude.com/docs/en/skills">Claude Code skill</a>.
</p>

<p align="center">
  <a href="https://github.com/wookmin/performance-is-errthing/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/wookmin/performance-is-errthing/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://github.com/wookmin/performance-is-errthing/releases/latest"><img alt="Release" src="https://img.shields.io/github/v/release/wookmin/performance-is-errthing"></a>
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green"></a>
</p>

---

**performance-is-errthing** answers *"how well is my model doing, and what is holding it back?"* with numbers you can trace:

- **Ultralytics YOLO:** full analysis of the dataset, training logs, data saturation, and hardware.
- **Detectron2 and MMDetection 3.x:** COCO box AP from the training log, and COCO dataset checks when you name the annotation files.
- **Any other model,** such as a classifier or a regressor: the evaluation results you record in `evaluations.json`.

In every case it compares against a baseline only when the evaluation conditions provably match. When the evidence is missing or incomparable, it says so instead of guessing.

> **Current release:** 0.13.0 (2026-12-09). See the [changelog](CHANGELOG.md).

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

Restart Claude Code, open your project, and ask *"How is my model performing?"*, or run:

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
python3 skills/performance-is-errthing/scripts/run_inspection.py --project path/to/project
```

### Trying it without a project

The skill ships runnable examples in [`examples/`](skills/performance-is-errthing/examples): Ultralytics, Detectron2, and MMDetection logs from real training runs, and `evaluations.json` files for classification, regression, and a deployment device. Copy one and inspect it, for example:

```bash
cp -R skills/performance-is-errthing/examples/ultralytics /tmp/pie-example && python3 skills/performance-is-errthing/scripts/run_inspection.py --project /tmp/pie-example
```

`python3 scripts/check_install.py [SKILL_DIR]` runs every example on a skill, such as an installed copy, and checks each report ([details](docs/validation/install.md)).

## Usage

The skill runs when you ask Claude about model accuracy, comparisons with a baseline, training convergence, dataset problems or leakage, or hardware use, or when you invoke the command directly. It passes an optional project directory to the analysis script, which prints a Markdown report; Claude then walks you through it.

The script looks for run files and analyzes the framework of the most recently modified one, unless you name the run with `--run` or `run` in `inspector.yaml`. In a cloned or copied project the file times do not tell which run is the newest; the report then says so and how it chose. Nothing needs to be moved or deleted. The report's "Framework" line names the framework, the file read, and how it was chosen. Run files of other frameworks are counted there but not analyzed.

| Framework | Run file |
|---|---|
| Ultralytics YOLO | `results.csv` |
| Detectron2 | `metrics.json` |
| MMDetection 3.x | `vis_data/scalars.json` |

Command-line options:

| Option | Default | Description |
|---|---|---|
| `--project PATH` | current directory | Root of the project to analyze |
| `--run PATH` | `run` in `inspector.yaml`, else the newest run file | Run to analyze: a project-relative `results.csv`, `metrics.json`, `vis_data/scalars.json`, or the directory holding one |
| `--json` | off | Print the JSON report instead of Markdown |
| `--output FILE` | none | Also write the JSON report to `FILE`. Must be outside the project. |
| `--gpu-samples N` | `3` | Number of `nvidia-smi` samples |
| `--gpu-interval SECONDS` | `1.0` | Seconds between GPU samples |

Exit codes: `0` success, `2` arguments or configuration that are invalid or cannot be read, or an `--output` that cannot be written (the report is still printed), `3` internal schema validation failure.

## What it reports

### Example

```
| Metric               | Value                                     | Status    | Comparability   |
|----------------------|-------------------------------------------|-----------|-----------------|
| box_map50_95         | current 82.0%, baseline 85.2%, gap −3.2pp | MEASURED  | SAME_CONDITIONS |
| training_convergence | NOT_MET                                   | MEASURED  | N/A             |
| data_sufficiency     | > 2004 images                             | ESTIMATED | N/A             |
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
- Verify by: train a new run on the current split and record that run's split_hash, unnamed_classes, evaluator and results_hash under training_runs; ...
```

### Metrics

| Metric | Description |
|---|---|
| `box_map50_95` | Primary accuracy: mAP over IoU 0.50–0.95. YOLO: at the best epoch. Detectron2 and MMDetection: at the last evaluation in the log |
| `box_map50` | Secondary accuracy: mAP at IoU 0.50, from the same epoch or evaluation |
| `training_convergence` | Whether the primary metric has plateaued, with an overfitting flag |
| `data_sufficiency` | Bound (`> N` or `< N` images) on the training-set size $D^*$ past which doubling the data adds less than a set gain |
| `gpu_memory_used`, `gpu_compute_activity` | GPU memory and kernel activity sampled with `nvidia-smi` |
| `throughput` | Throughput you measured and recorded, with optional baselines (YOLO projects) |
| `runtime_compatibility` | Whether installed `ultralytics` and `torch` versions are supported (YOLO projects) |

A Detectron2 or MMDetection project lists only the accuracy, convergence, and GPU metrics. The convergence check and training bar are `UNKNOWN` there in this version, with the reason. The dataset is profiled when `coco` in `inspector.yaml` names each split's annotation file and image directory ([COCO datasets](skills/performance-is-errthing/references/configuration.md#coco-datasets)); otherwise the data profile is `UNKNOWN`.

### Checks and observations

- **Leakage:** identical images across splits (`ERROR`), and Roboflow versions of one picture and capture-session overlap by filename (`WARNING`).
- **Dataset profile:** images, labels, empty and malformed labels per split, instances per class, and files that cannot be read. COCO annotations are also checked for broken links, invalid boxes, and mismatched categories.
- **Training:** non-convergence, suspected overfitting, and runs that end below their best epoch.
- **Comparability:** baselines measured under different conditions, and validation splits that changed after training.

### Data saturation

Given training runs at several data scales, the skill reads $D^*$, the scale above which doubling the data gains less than `epsilon`, as a bound (`> N` or `< N` images) from the measured gain per doubling and its 90% interval. It also fits $A(D) = A_\infty - aD^{-b}$ for the asymptote $A_\infty$ and a holdout prediction of the largest scale. On PASCAL VOC2007 (5 scales × 2 seeds, YOLO11n), the holdout prediction was within **0.35pp** of the measured accuracy. See the [requirements document](docs/PRD.en.md#122-v02) for the full validation.

The Saturation Bar places the current run on the same curve. It shows accuracy and data size as separate lines, never as one percentage:

```text
0% ████████████░░░░░│░░░░░░┊░░░░░░░░░░░░░░░ 100%
█ current measurement · │ saturation point · ┊ A∞ (reference)
- Accuracy: current 30.0% · curve at the same data size 37.6% (37.4–37.9%) · saturation point 42.9% (42.3–43.8%), gap +12.9pp
- Data: current 80 images · D* > 80 images, below D*
```

The saturation point is where doubling the data gains less than `epsilon`. It is not a maximum. If accuracy falls at a larger scale by more than the spread of repeated runs allows, the decline is reported and no curve is fitted. A smaller drop is shown as possibly the seed alone. So is any drop to or from a scale with a single run; no curve is fitted then, but D* is still read from the repeated scales. If the gains of repeated scales contradict each other, the bar is not drawn.

### Evaluation records

Records in `evaluations.json` describe one evaluation each: the model, split, split hash, evaluator and exact version, conditions, and metrics. Standard metrics have fixed definitions:

- accuracy: `top1_accuracy`, `macro_f1`, and the box mAPs
- error: `rmse` and `mae`
- speed: latency and throughput
- memory: `peak_memory`

Anything else needs a `custom.` definition. To write a record with its evidence, run `scripts/record_evaluation.py` right after the evaluation. It prints a record with the evaluation set's hash, the checkpoint's sha256, the exact evaluator version, and the conditions, and it writes nothing into your project. Every evaluation in a Detectron2 or MMDetection log is added as a record too, so the diagnostic rules can read the log as a series and the last evaluation can be compared with your baselines.

With thresholds you declare per metric under `diagnostics`, the report also diagnoses the records. It flags a series that ended worse than its best, a metric still improving in the last window of steps, and a train/val gap for one checkpoint. It also notes gaps between related metrics, such as top-1 vs macro-F1. Add per-class F1, a confusion matrix, AP by IoU threshold, or the absolute-error distribution to a record as `evidence`, and the report gives the gap's cause, after checking that the evidence agrees with the recorded metrics. Rules without a declared threshold are not applied; there are no default thresholds.

```
| Metric        | Value                                                 | Level   | Baseline            | Comparability   |
|---------------|-------------------------------------------------------|---------|---------------------|-----------------|
| top1_accuracy | current 91.3%, baseline 89.7%, gap +1.6pp (improved)  | compare | resnet50-flowers-v2 | SAME_CONDITIONS |
| top1_accuracy | 91.3%                                                 | compare | published-resnet50  | NOT_COMPARABLE  |
- top1_accuracy vs published-resnet50: evaluator package differs (torchmetrics vs timm); split_hash is unknown for one side
```

### Environment best

An optional `deployment` section lists setups, a deployment device, and constraints such as `latency_p95 ≤ 50 ms`.

- **Constraints.** Each constraint passes, fails, or is `unmeasured`. Only measurements taken on that device count. Each measurement must describe the same setup as the accuracy record: the same model, input size, precision, and so on. Speed and memory have to be met in one configuration, not one at batch 8 and the other at batch 1.
- **Rankings.** Setups that meet every constraint are ranked by measured accuracy. A separate saturation-point ranking appears when every setup has its own scaling runs. The two rankings are never merged.

```
| Setting       | box_map50_95 | latency_p95    | peak_memory    | Status                       |
|---------------|--------------|----------------|----------------|------------------------------|
| `yolo11n-320` | 41.2%        | 18.4 ms pass   | 0.62 GiB pass  | eligible                     |
| `yolo11s-320` | 46.8%        | 41.7 ms pass   | 1.18 GiB pass  | eligible                     |
| `yolo11s-640` | 53.1%        | 137.2 ms fail  | 1.94 GiB pass  | not ranked: latency_p95 fail |

Measured accuracy ranking (best among measured setups that meet the constraints):
1. `yolo11s-320` 46.8% (best)
2. `yolo11n-320` 41.2% (−5.6pp)
```

## Configuration

All files are optional and live in the project root. Detectron2 and MMDetection projects need no configuration; see [how their logs are read](skills/performance-is-errthing/references/configuration.md#detectron2-and-mmdetection-projects).

| File | Purpose |
|---|---|
| [`evaluations.json`](skills/performance-is-errthing/references/configuration.md#evaluationsjson) | Evaluation results and baselines for any model, including classification and regression, with no YOLO files needed, and setups to compare under a deployment device's latency and memory limits ([examples](skills/performance-is-errthing/examples)) |
| [`inspector.yaml`](skills/performance-is-errthing/references/configuration.md) | Baselines, the validation split recorded for each training run, throughput measurements, and device details |
| [`scaling_runs.yaml`](skills/performance-is-errthing/references/configuration.md#scaling_runsyaml) | Training runs at several data scales for the saturation estimate |

## Supported environments

| Item | Support |
|---|---|
| Task | Object detection (YOLO, Detectron2, MMDetection), and the box metrics of Ultralytics segment, pose, and OBB runs; any detection, classification, or regression model through `evaluations.json` |
| Framework | Ultralytics YOLO (`ultralytics` 8.x): full analysis. Detectron2 (`metrics.json`) and MMDetection 3.x (`vis_data/scalars.json`): COCO box AP from the last evaluation in the training log, and every evaluation as a series for the diagnostic rules |
| Data format | YOLO (`data.yaml` + `labels/*.txt`); COCO annotation JSON named under `coco` in `inspector.yaml` (Detectron2 and MMDetection projects) |
| Analysis host | Linux, macOS, and Windows, with or without a GPU; CPU and RAM details on all three (tested in CI) |
| GPU metrics | NVIDIA GPUs via `nvidia-smi` on Linux and Windows |
| Python | 3.10, 3.11, 3.12, 3.13 (tested in CI) |

Mask and keypoint metrics of segmentation and pose runs, other accelerators, MMDetection 2.x logs, and classification dataset checks are not supported yet.

## Security model

- Paths that resolve outside the project root, through absolute paths, `..`, or symbolic links, are never read.
- Line breaks in class, file and other names are written out in the Markdown report, so a name cannot add lines to it.
- Hidden files and directories (such as `.env` or `.aws/`) and credential files are never read. The one exception is package `METADATA` in the project's `.venv/`, read for version numbers.
- Only an allowlist of exact commands (`nvidia-smi` queries, `lscpu`, `sysctl` queries on macOS, `nvcc --version`) may run, without a shell and with a timeout. Each runs by an absolute path from `PATH`; executables inside the project or the current directory, and relative `PATH` entries, are never used. On Windows, CPU and memory details come from the registry and an operating system API, without running any command.
- Validation errors never echo input values, and the report never contains absolute paths.

## Documentation

| Document | Contents |
|---|---|
| [Interpreting results](skills/performance-is-errthing/references/interpreting-results.md) | Status and comparability values, metric caveats, evaluation records, environment best, and how to read the saturation estimate |
| [Configuration](skills/performance-is-errthing/references/configuration.md) | `inspector.yaml`, `scaling_runs.yaml`, and `evaluations.json` reference, and how Detectron2 and MMDetection logs are read |
| [Product requirements](docs/PRD.en.md) ([한국어](docs/PRD.md)) | Design, policies, and acceptance criteria |
| Validation | [Diagnostic rules on real cases](docs/validation/real-cases.md) · [From installation to report](docs/validation/install.md) · [Projects we did not make](docs/validation/external-projects.md) |
| Code review | [Review checklist and reproducible cases (한국어)](docs/validation/review.md) |
| Schemas | [Report](skills/performance-is-errthing/assets/schemas/report.schema.json) · [Evaluations](skills/performance-is-errthing/assets/schemas/evaluations.schema.json) · [Device](skills/performance-is-errthing/assets/schemas/hardware.schema.json) · [Configuration](skills/performance-is-errthing/assets/schemas/inspector-config.schema.json) · [Scaling runs](skills/performance-is-errthing/assets/schemas/scaling-runs.schema.json) |
| [Troubleshooting](TROUBLESHOOTING.md) | Installation problems, error messages, and common report questions |
| [Changelog](CHANGELOG.md) · [Release notes](docs/releases) | Release history |
| [Security policy](SECURITY.md) | Supported versions and private vulnerability reporting |

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for the development setup, test requirements, documentation rules, and release process. Report security issues privately as described in [SECURITY.md](SECURITY.md).

## License

Released under the [MIT License](LICENSE).
