# performance-is-errthing — Product Requirements Document (PRD)

**English** | [한국어](PRD.md)

| Field | Value |
|---|---|
| Document version | 0.3.0 |
| Target release | v0.3 |
| Last updated | 2026-12-06 |
| Status | Draft |

## Contents

1. [Overview](#1-overview)
2. [Terminology and Conventions](#2-terminology-and-conventions)
3. [Scope](#3-scope)
4. [Inputs](#4-inputs)
5. [Execution Boundary](#5-execution-boundary)
6. [Metrics](#6-metrics)
7. [Evidence Model](#7-evidence-model)
8. [Data Saturation Estimation (v0.2)](#8-data-saturation-estimation-v02)
9. [General Evaluation Contract (v0.3)](#9-general-evaluation-contract-v03)
10. [Report](#10-report)
11. [Acceptance Criteria](#11-acceptance-criteria)
12. [Open Questions](#12-open-questions)
13. [References](#13-references)

---

## 1. Overview

### 1.1 Purpose

performance-is-errthing is a read-only diagnostic tool packaged as a Claude Code Skill. When the user runs `/performance-is-errthing`, it analyzes the current project's data, model, training results, and execution environment. **Only for items backed by comparable evidence**, it reports the gap to a baseline and describes how an improvement could be verified.

### 1.2 Design Principles

| Principle | Description |
|---|---|
| Deterministic computation | Python scripts perform all collection and computation. Claude interprets the resulting JSON and never produces numbers itself. Identical inputs yield identical outputs. |
| Separate metrics | Metrics with different units and meanings are never combined into a single composite score. |
| Explicit evidence | Every value records its source, measurement conditions, and computation method. |
| Refusal to compute | When evidence is insufficient, the tool outputs `UNKNOWN` with a reason. A refusal is a valid result, not an error. |

### 1.3 Non-goals

- Defining a system's theoretical maximum performance or computing "attainment of potential performance".
- Modifying code, replacing models, or running training or inference.
- Using external values whose evaluation conditions do not match as baselines for the current project.

---

## 2. Terminology and Conventions

### 2.1 Requirement Levels

The key words **MUST**, **MUST NOT**, **SHOULD**, and **MAY** in this document are to be interpreted as described in [RFC 2119](https://www.rfc-editor.org/rfc/rfc2119).

### 2.2 Terms

| Term | Definition |
|---|---|
| Metric ID (`metric_id`) | A fixed string identifying a metric, e.g. `box_map50_95` |
| Baseline | The value compared against the current value: either user-specified, or a benchmark whose evaluation conditions match |
| Evaluator | The package that computed a metric, with its exact version, e.g. `ultralytics==8.3.40` |
| Comparability | A judgment of whether two values were measured with the same metric under equivalent evaluation conditions |
| Analysis host | The machine on which the Skill runs |
| Training device / Deployment device | The device the model was trained on / the device the model will run on in production |

### 2.3 Values and Units

- Ratio metrics (mAP, precision, recall) **MUST be stored in the range [0, 1].**
- Gaps are expressed in percentage points (pp):

  $$\text{gap\_pp} = 100 \times (\text{current} - \text{baseline})$$

- Throughput gaps are computed in fps and recorded in `gap_fps`. `gap_pp` and `gap_fps` are not interchangeable.

  $$\text{gap\_fps} = \text{current\_fps} - \text{baseline\_fps}$$

- Reports MUST NOT express a gap as a ratio (e.g. "96.2% of baseline", "85% of baseline throughput"). Use these forms:
  - Accuracy: `current 82.0%, baseline 85.2%, gap −3.2pp`
  - Throughput: `current 25.5 fps, baseline 30.0 fps, gap −4.5 fps`

---

## 3. Scope

### 3.1 Scope by Release

| Release | Scope |
|---|---|
| **v0.1** | Static analysis of configuration, data, and training logs for Ultralytics YOLO object detection projects; collection of CPU and NVIDIA GPU information on Linux; JSON and Markdown reports with evidence attached |
| v0.2 | Conditional estimation of data saturation size from user-provided experiments at multiple data scales, with prediction validation |
| v0.3 | General evaluation contract: evaluation record schema, `evaluations.json` input, unit, direction, and comparison engine, Ultralytics adapter extraction, detection, classification, and regression ([9](#9-general-evaluation-contract-v03)) |
| v0.4 | Detectron2 and MMDetection adapters and a COCO format parser |
| Future | Pose estimation, validation on edge devices such as Raspberry Pi and Hailo, expansion of the research evidence database |

The v0.1 report MUST be complete without the research database or saturation estimation.

### 3.2 Supported Environment

| Item | v0.2 support (same as v0.1) |
|---|---|
| Task | Object Detection |
| Framework | `ultralytics` 8.x (YOLOv8, YOLO11) |
| Data format | YOLO format (`data.yaml` + `labels/*.txt`) |
| Operating system | Linux |
| Hardware queries | CPU, NVIDIA GPU |

`ultralytics` 8.x defines the supported range only. Metric comparisons use the exact evaluator version (see [6.4](#64-evaluator-version)).

---

## 4. Inputs

### 4.1 Project Files

| Input | Extracted information |
|---|---|
| `data.yaml` | train / val / test paths, number of classes and class names |
| `labels/**/*.txt` | Image and label counts per split, class distribution, empty labels, format errors (box size distribution in a later release) |
| `images/**` | File count, byte hashes (resolution distribution in a later release) |
| `runs/**/args.yaml` | Training settings: model, epochs, batch, imgsz, optimizer, lr0, device, seed, etc. |
| `runs/**/results.csv` | Per-epoch loss, precision, recall, mAP50, mAP50-95 |
| Lock files and package metadata | Evaluator version (see [6.4](#64-evaluator-version)) |
| `inspector.yaml` (optional) | User configuration: primary metric, device assignments, accuracy baselines, throughput measurements and baselines, convergence and leakage-check parameters ([schema](../skills/performance-is-errthing/assets/schemas/inspector-config.schema.json)) |

For model weight files (`.pt`, `.onnx`, etc.), only existence and size are recorded. They MUST NOT be loaded.

### 4.2 System Queries

The Skill MUST use only the commands and paths in the following allowlist.

| Command / path | Purpose |
|---|---|
| `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv` | GPU specifications |
| `nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv` | GPU activity and memory usage |
| `lscpu`, `/proc/cpuinfo`, `/proc/meminfo`, `/etc/os-release` | CPU, RAM, OS |
| `nvcc --version` | CUDA toolkit version |

### 4.3 Device Roles and Sources

All device information MUST be recorded with its role and source.

| Role | Source |
|---|---|
| `analysis_host` | `DETECTED` |
| `training_device` | `DECLARED` (from `args.yaml`) or `USER_SPECIFIED` |
| `deployment_device` | `USER_SPECIFIED`; `UNKNOWN` if not specified |

Information detected on the analysis host MUST NOT be treated as information about the training or deployment device.

---

## 5. Execution Boundary

The Skill MUST NOT:

- Import project modules or execute project scripts
- Load model checkpoints
- Install packages
- Run training or inference
- Read `.env` files, credential files, or configuration files in the user's home directory

The Skill MUST:

- Extract only the required fields from configuration files and discard the rest.
- Record paths in reports relative to the project root.
- Never read paths that resolve outside the project root (absolute paths, `..`, and symlinks included). If the dataset path is outside the root, the data profile is `UNKNOWN`, and the reason and required input are recorded in `data_profile_unavailable`.
- Never read a file that resolves to a hidden file (e.g. `.env`), a file under a hidden directory of the project (e.g. `.aws/`, `.kube/`, `.ssh/`), or a common credential file (private keys, `credentials.json`, etc.), even through a symlink inside the project; this includes image list files. The only exception is package `METADATA` under the project's `.venv/`. Validation errors describe the violated rule and never echo input values.
- In image list files, entries starting with `./` are resolved against the list file's directory; other relative entries against the dataset root.
- Save the JSON report only to a path outside the project.
- Enforce the execution boundary with allowlists inside the scripts. `allowed-tools` in `SKILL.md` grants pre-approval; it does not restrict tool use.

---

## 6. Metrics

### 6.1 Accuracy Metrics

| `metric_id` | Definition | Role |
|---|---|---|
| `box_map50_95` | mAP averaged over IoU thresholds 0.50–0.95 (step 0.05) | **Primary** |
| `box_map50` | mAP at IoU threshold 0.50 | Secondary |
| `box_recall_per_class` | Per-class recall at the deployed confidence threshold | Shown only when evidence exists |

`box_map50_95` reflects both detection and box localization, which makes it a suitable general-purpose default. `box_map50` offers a view under a more lenient localization requirement. It is not simply a "was the object detected" metric: it still requires a matching class and IoU ≥ 0.50, and it summarizes precision–recall performance.

When missed objects are the main concern, per-class recall at the deployed confidence threshold is the appropriate measure. Through v0.2, the tool reports this value only when existing evaluation results include it, and does not compute it.

### 6.2 Accuracy Metric Rules

| Rule | Requirement |
|---|---|
| Default | The primary metric is `box_map50_95`; the secondary metric is `box_map50`. |
| Override | The primary metric MAY be changed only when set explicitly through `primary_metric` in `inspector.yaml`. The report MUST indicate that an override is in effect. |
| Missing | If the designated metric is absent, the tool MUST return `UNKNOWN`. It MUST NOT substitute another metric. |
| Comparison | Gaps MUST be computed only between values with the same `metric_id` under comparable evaluation conditions. |
| Units | As specified in [2.3](#23-values-and-units). |

### 6.3 Comparability Conditions

Comparison against an accuracy baseline requires all of the following to match. If any item does not match or cannot be verified, `comparability` is recorded as `NOT_COMPARABLE` or `PARTIAL`, and no gap is computed.

| Item | Example |
|---|---|
| `metric_id` | `box_map50_95` |
| Evaluation dataset and split | Identical evaluation set (`split_hash`: hash of each val image's relative path, bytes, and label content). A hash computed now does not prove which files a past run was evaluated on, so a training run's metrics carry a split hash only when one was recorded for that run under `training_runs` in `inspector.yaml` (`split_hash_source: USER_SPECIFIED`); otherwise the comparison is `PARTIAL`. The current hash is reported as `data_profile.val_split_hash` |
| Input size | `imgsz=640` |
| Evaluator and version | `ultralytics==8.3.40` |

Throughput baselines require matching device, input size, precision (FP32/FP16/INT8), batch size, and inclusion or exclusion of pre- and post-processing.

### 6.4 Evaluator Version

The evaluator MUST be recorded as a package name and an **exact version**, because the AP computation can change even within the same major version ([Ultralytics documentation](https://docs.ultralytics.com/guides/yolo-performance-metrics/#object-detection-metrics)).

The version is resolved in the following order of precedence, and the source used is recorded:

1. The version recorded in the training artifacts, only when it can be read without loading a checkpoint. Ultralytics artifacts do not record it, so this source is not used.
2. Lock files (`uv.lock`, `poetry.lock`, pinned `requirements.txt`, etc.)
3. Installed package metadata (`*.dist-info/METADATA`), read as a file only and never imported
4. `UNKNOWN` if none of the above is available

Comparisons between values with different evaluator versions, or where either version is `UNKNOWN`, are recorded as `comparability: PARTIAL`.

### 6.5 Metric Summary

A report may contain only the `metric_id`s below. The allowed unit, values, and statuses for each metric are fixed in the schema.

| Metric | `metric_id` | Unit | Allowed statuses | Presentation | Computed when | `UNKNOWN` when |
|---|---|---|---|---|---|---|
| Model Performance | `box_map50_95`, `box_map50` | ratio | MEASURED, BENCHMARK, UNKNOWN | Value, baseline, `gap_pp` | The column exists in `results.csv` | Log or column missing, file corrupted |
| Per-class Recall | `box_recall_per_class` | ratio_by_class | MEASURED, UNKNOWN | Recall per class with the confidence threshold | Included in existing evaluation results | No evidence |
| Training Convergence | `training_convergence` | state (`MET` / `NOT_MET`) | MEASURED, UNKNOWN | Met / Not met / Undetermined (`UNKNOWN`) | Epoch count ≥ `min_epochs` | Too few epochs, corrupted log |
| Data Sufficiency | `data_sufficiency` | images | ESTIMATED, UNKNOWN | $D^*$ in training images with a bootstrap interval; `> N` / `< N` outside the observed range | Comparable multi-scale runs in `scaling_runs.yaml` ([8](#8-data-saturation-estimation-v02)) | Refusal conditions in [8.5](#85-refusal-conditions) (always `UNKNOWN` in v0.1) |
| Memory Utilization | `gpu_memory_used` | GiB | MEASURED, UNKNOWN | Used memory and timestamp; capacity is recorded in the device profile | GPU query available | Device inaccessible |
| Compute Activity | `gpu_compute_activity` | ratio | MEASURED, UNKNOWN | `utilization.gpu`, sample count and interval | GPU query available | Device inaccessible |
| Throughput | `throughput` | fps | MEASURED, BENCHMARK, UNKNOWN | Current fps, baseline fps, `gap_fps` | Throughput conditions in [6.3](#63-comparability-conditions) are met | Conditions mismatched or not stated |
| Runtime Compatibility | `runtime_compatibility` | state_by_check | MEASURED, UNKNOWN | `SUPPORTED` / `UNSUPPORTED` / `UNVERIFIED` per check | Declared versions cross-checked | Operator-level compatibility is always `UNVERIFIED` through v0.2 |

The data profile (counts per split, class distribution, label errors) is not a metric; it is recorded in the report's `data_profile` section. Cross-split duplicates are recorded in `leakage_findings` ([6.7](#67-data-leakage-checks)).

Comparison against a baseline (`SAME_CONDITIONS`) is allowed only for accuracy and throughput metrics. For all other metrics, `comparability` is `N/A`.

The report MUST include the following notes:

> - `utilization.gpu` is the fraction of the sampling period during which one or more GPU kernels were executing. It does not represent efficiency relative to peak compute ([NVIDIA documentation](https://docs.nvidia.com/deploy/nvidia-smi/index.html)).
> - High memory utilization does not by itself indicate good performance.

### 6.6 Training Convergence

Convergence is evaluated on the primary metric. Parameters can be changed in `inspector.yaml`.

| Parameter | Default | Description |
|---|---|---|
| `min_epochs` | 10 | Minimum number of epochs required for a judgment |
| `window` | 10 | Number of most recent epochs considered |
| `delta` | 0.002 | Threshold for both improvement measures below (in [0, 1] units) |

- Convergence is **met** only if both hold for the last `window` epochs: the best value in the window exceeds the best value before it by at most `delta` (`max_improvement`), and the mean of the window's later half exceeds the mean of its earlier half by at most `delta` (`window_rise`; the middle value is skipped when `window` is odd). The second condition prevents a curve that is still rising inside the window, but below an earlier peak, from counting as converged.
- Otherwise it is **not met**, and the slope over the last window is shown.
- A possible-overfitting flag is shown if, after its minimum, val loss never decreases over the last `window` epochs and ends higher than it started. Staying flat above the minimum does not count as rising.

### 6.7 Data Leakage Checks

| Check | Method | Severity |
|---|---|---|
| Exact duplicates | Compare image byte hashes across splits | `ERROR` |
| Suspected session overlap | Filename-pattern heuristic (e.g. the same capture-session prefix appears in both train and val). With the default pattern, at least two distinct sessions are required to avoid matching a shared prefix; a user-specified `session_pattern` reports any overlap | `WARNING` |
| Near duplicates | Perceptual hashing | v0.2 |

---

## 7. Evidence Model

Every metric result MUST follow this structure. The normative definition is [`schemas/report.schema.json`](../skills/performance-is-errthing/assets/schemas/report.schema.json); device information follows [`schemas/hardware.schema.json`](../skills/performance-is-errthing/assets/schemas/hardware.schema.json).

```json
{
  "metric_id": "box_map50_95",
  "value": 0.820,
  "unit": "ratio",
  "status": "MEASURED",
  "comparability": "SAME_CONDITIONS",
  "provenance": {
    "source": "runs/detect/train3/results.csv",
    "measured_at": "2026-11-28T10:12:00Z",
    "evaluator": { "package": "ultralytics", "version": "8.3.40", "version_source": "lockfile" },
    "target": { "model": "yolov8s", "dataset": "data.yaml", "split": "val", "split_hash": "sha256:…" },
    "conditions": { "imgsz": 640 },
    "method": "best_epoch"
  },
  "baseline": null,
  "gap_pp": null,
  "gap_fps": null,
  "uncertainty": null,
  "reason": null
}
```

### 7.1 Field Values

| Field | Allowed values |
|---|---|
| `status` | `MEASURED` (measured directly in the current project), `BENCHMARK` (public measurement under matching conditions), `ESTIMATED` (statistical model estimate), `UNKNOWN` (insufficient evidence) |
| `comparability` | `SAME_CONDITIONS`, `PARTIAL`, `NOT_COMPARABLE`, `N/A` |
| `method` | `last_epoch`, `best_epoch`, `fit:power_law`, etc. |

### 7.2 Constraints

- If `status` is `UNKNOWN`, `value` is `null` and `reason` is required.
- `gap_pp` and `gap_fps` have values only when `comparability` is `SAME_CONDITIONS` and a `baseline` is present. `gap_pp` is used only for accuracy metrics; `gap_fps` only for `throughput`.
- An accuracy metric claiming `SAME_CONDITIONS` MUST include in `provenance` the exact evaluator version, the evaluation-set hash (`split_hash`), and the input size (`imgsz`), and `baseline.evaluation` MUST include the same items.
- `throughput` claiming `SAME_CONDITIONS` MUST include all five throughput conditions from [6.3](#63-comparability-conditions) in both `provenance.conditions` and `baseline.conditions`.
- JSON Schema cannot express that two sets of conditions are equal, so the scripts check equality. The schema enforces that the evidence for the comparison is present.

---

## 8. Data Saturation Estimation (v0.2)

### 8.1 Model

Performance $A(D)$ as a function of training data size $D$ is approximated by a power law:

$$A(D) = A_\infty - aD^{-b}, \quad a > 0,\ b > 0$$

The saturation size $D^*$ is the smallest size at which doubling the data yields an expected improvement of at most the policy value $\epsilon$:

$$A(2D) - A(D) \le \epsilon \quad\Longrightarrow\quad D^* = \left(\frac{a\,(1 - 2^{-b})}{\epsilon}\right)^{1/b}$$

### 8.2 Metric Binding

- Every saturation curve, $\epsilon$, and $D^*$ MUST be bound to a single explicit `metric_id`.
- $\epsilon$ uses the same [0, 1] units as that metric. The default is `0.01`.
- Experiment results measured with different `metric_id`s MUST NOT be fitted to the same curve.

### 8.3 Interpretation Constraints

- $D^*$ is the size at which **the marginal benefit of additional data falls to $\epsilon$ or below**. It does not indicate that a target accuracy has been reached or that performance is close to the asymptote $A_\infty$. A model that plateaus at low accuracy can also satisfy this condition.
- The report MUST therefore show the estimate of $A_\infty$ and whether the target accuracy is met, separately from $D^*$.
- $\epsilon$ is a configurable policy value, not an experimentally validated universal threshold.

### 8.4 Required Inputs

Estimation requires a set of experiments recorded in `scaling_runs.yaml` that satisfy the following.

| Condition | Requirement |
|---|---|
| Number of data scales | Distinct scales ≥ `min_sizes` (default 4); ≥ `min_sizes` + 1 for prediction validation ([11.2](#112-v02)) |
| Training conditions | Identical across all runs (see [8.4.1](#841-training-conditions-and-run-identity)) |
| Evaluation set | The same fixed evaluation set across all runs (verified by `split_hash`) |
| Metric | Same `metric_id` and evaluator version (recorded per run as `evaluator`, required) |
| Repetition | ≥ 2 seeds or subset draws per scale (SHOULD) |

A per-epoch performance curve from a single training run cannot substitute for a performance curve across data scales.

#### 8.4.1 Training Conditions and Run Identity

Fields in `args.yaml` are split into two groups. Comparing a hash of the whole file would reject legitimate repeated runs that differ only in seed.

| Group | Example fields | Handling |
|---|---|---|
| Training conditions | `model`, `epochs`, `imgsz`, `batch`, `optimizer`, `lr0`, `lrf`, `momentum`, `weight_decay`, `warmup_epochs`, augmentation parameters, `pretrained`, `amp` | The hash of the normalized values MUST match across all runs. |
| Run identity | `seed`, `data`, `fraction`, `name`, `project`, `save_dir`, `exist_ok`, `resume`, `device` | Excluded from comparison and recorded per run. `data` and `fraction` determine the run's $D$. |
| Output only | `workers`, `cache`, `plots`, `verbose`, `save*`, `show*`, and export or prediction settings | Excluded from comparison; they do not change training results. |

- If any run lacks one of the required training conditions `task`, `model`, `epochs`, `batch`, `imgsz`, `pretrained`, `optimizer`, `lr0`, `seed`, or has it as null, the run set is refused as `incomparable_runs`. Comparing only the fields that remain would produce an estimate whose conditions were never checked.
- Compared fields are managed as an allowlist. If a field not on the list appears, the run set is refused as `incomparable_runs`, and the field name is included in the reason.
- Repeated runs at the same data scale MUST differ in `seed` or in data subset. If both are identical, the runs are treated as duplicates.

#### 8.4.2 `scaling_runs.yaml`

Placed at the project root. The normative definition is [`schemas/scaling-runs.schema.json`](../skills/performance-is-errthing/assets/schemas/scaling-runs.schema.json).

```yaml
version: 1
metric_id: box_map50_95      # every run is fitted on this one metric
epsilon: 0.01                # optional, default 0.01
min_sizes: 4                 # optional, default 4 (at least 4)
max_extrapolation: 4         # optional, default 4
target_value: 0.6            # optional target accuracy (§8.3)
runs:
  - results: runs/scale/p20_s0/results.csv
    split_hash: "sha256:…"   # data_profile.val_split_hash from a report generated right after training
    evaluator: { package: ultralytics, version: 8.4.226 }   # exact version; ranges are rejected
  - results: runs/scale/p20_s1/results.csv
    split_hash: "sha256:…"
    evaluator: { package: ultralytics, version: 8.4.226 }
  # … repeat for each scale
```

- The training-set size $D$ of each run is not declared. The tool counts train images in the dataset YAML referenced by the run's `args.yaml` `data` and multiplies by `fraction`, so per-scale data YAMLs and subset list files must be inside the project.
- Each run's performance is the best-epoch value of `metric_id` in its `results.csv`.
- `split_hash` is the training-time evidence for the evaluation set and must be identical across runs.
- `evaluator` is the package and exact version that produced the run's validation metrics. `args.yaml` does not record it, so it is written here. If any run lacks it, or the versions differ, the result is `incomparable_runs`.
- Run counts, scale counts, and training-condition equality are checked by the scripts. When they fail, the file is not rejected; the result is `UNKNOWN` with a reason from [8.5](#85-refusal-conditions).

### 8.5 Refusal Conditions

| Condition | Result |
|---|---|
| Number of data scales < `min_sizes` | `UNKNOWN` (`insufficient_scales`) |
| A required training condition or a run's evaluator version is missing, or the evaluation set, protocol, metric, or evaluator version differs | `UNKNOWN` (`incomparable_runs`) |
| No least-squares minimum with $a > 0$, $A_\infty \le 1$ (floating-point tolerance $10^{-9}$; accepted values are clamped to 1), and $b$ strictly inside $[0.01, 5]$, or more than 20% of bootstrap refits fail | `UNKNOWN` (`unstable_fit`) |
| A listed `results.csv`, its `args.yaml`, or the dataset YAML is missing, outside the project, or lacks the metric | `UNKNOWN` (`unreadable_run`) |
| $D^* >$ `max_extrapolation` × largest observed size (default 4) | Show `> N (beyond observed range)` instead of a value |
| $D^* <$ smallest observed size | Show `< N` instead of a value (doubling the data already gains less than $\epsilon$ at the smallest observed size) |

### 8.6 Output

`metric_id`, $\epsilon$, point estimate of $D^*$ with a bootstrap interval, largest observed data size, estimate of $A_\infty$ with an interval, and fit residuals. The report's `data_scaling` section holds these together with every fitted point.

- Intervals come from a residual bootstrap (400 resamples, fixed seed, residuals inflated by $\sqrt{n/(n-3)}$), reported as 90% percentile intervals. The output is deterministic.
- With `min_sizes` + 1 or more scales, the largest scale is held out, predicted from the rest, and the error (pp) and the coverage of the 90% prediction interval are reported ([11.2](#112-v02)).
- Runs whose best epoch is their last epoch are listed as possibly unconverged. Their accuracy may be underestimated, which can distort $D^*$ in either direction depending on which scales are unconverged.
- When `target_value` is set, the report says whether the best observed run and $A_\infty$ reach it.

---

## 9. General Evaluation Contract (v0.3)

### 9.1 Goal

Build a structure in which supporting a new framework or task does not require changes to the shared analysis engine. That condition, not the length of the support list, defines generality. The Detectron2 and MMDetection integrations in v0.4 are the first additions that test it.

| | v0.3 scope |
|---|---|
| Included | Evaluation record schema, the shared evaluation input `evaluations.json`, the unit, direction, and comparison engine, extraction of an Ultralytics adapter, validation with detection, classification, and regression examples |
| Excluded | Text generation, external API models, cost metrics, new framework adapters (v0.4), new task-specific diagnostic rules |

### 9.2 Components

```mermaid
flowchart LR
    A["Framework logs and evaluation results"] --> B["Input adapter"]
    C["evaluations.json"] --> D["Evaluation records"]
    B --> D
    D --> E["Unit, evidence, and comparison checks"]
    F["Task-specific diagnostic rules"] --> E
    E --> G["JSON and Markdown report"]
```

| Component | Responsibility |
|---|---|
| Shared engine | Metric normalization, evidence handling, baseline comparison, report generation |
| Input adapter | Converts framework outputs (such as Ultralytics `results.csv`) into evaluation records |
| Data format parser | Per-format dataset profile and leakage checks (YOLO format in v0.3) |
| Task-specific rules | A task's default metrics and the diagnostics that apply to it |
| Hardware collection | System information by device role as in [4.3](#43-device-roles-and-sources) (unchanged) |

- The shared engine MUST NOT contain framework names, log column names, or task-specific default metrics. Default metrics come from the task-specific rules.
- Adapters only read files and build evaluation records; the execution boundary in [5](#5-execution-boundary) applies unchanged.

### 9.3 Evaluation Record

The basic unit is **one evaluation**, not a training run. A model that was trained elsewhere, or that has no training log, MUST still be representable as an evaluation record.

| Field | Contents |
|---|---|
| `evaluation_id` | Identifier unique within the records |
| `model` | Model ID and version or checkpoint identifier. Checkpoints are recorded by name and hash only and are never loaded |
| `task` | `detection`, `classification`, `regression` |
| `evaluated_at` | When the evaluation ran (`null` if unknown) |
| `split` | The role of the evaluated data: `train`, `val`, or `test` |
| `dataset` | Dataset identifier, the `split_hash` at evaluation time with its source, and any subset used |
| `training_run` | Linked training run (`null` if none) |
| `step` | For evaluations during training, the point and its unit ([9.5](#95-evaluation-points)) |
| `evaluator` | The package that computed the metrics, its exact version, and the version source ([6.4](#64-evaluator-version)) |
| `conditions` | Evaluation conditions the metric definitions require (input size, thresholds, preprocessing, and so on) |
| `metrics` | Metric values ([9.4](#94-metric-definitions-and-units)) |
| `source` | Relative path, row, and hash of the original file, the conversion method, and the source kind (`FILE`: read directly from a file, `USER_DECLARED`: entered by the user) |

- Evaluation records are append-only. A re-validation is added as a new record; it MUST NOT overwrite a past training run's record or its `split_hash`.
- The source rules for `split_hash` in [6.3](#63-comparability-conditions) apply. A hash computed now is never attached as evidence for a past evaluation.

### 9.4 Metric Definitions and Units

Every metric value is recorded with its definition.

| Definition field | Contents |
|---|---|
| `metric_id` | A standard metric ID, or a user-defined ID with the `custom.` prefix |
| `kind` | `quality`, `latency`, `throughput`, `resource` |
| `unit` | A fixed list: `ratio`, `ms`, `fps`, `GiB`, `unitless`, and so on |
| `direction` | `higher_is_better` or `lower_is_better` |
| `aggregation` | `mean`, `macro`, `micro`, `p50`, `p95`, and so on |
| `required_conditions` | Names of the conditions that must match for a comparison |

- Definitions of standard metrics (`box_map50_95`, `box_map50`, `top1_accuracy`, `macro_f1`, `rmse`, `mae`, `latency_p50`, `latency_p95`, `throughput`, and others) are fixed in the tool; input cannot change them.
- A user-defined metric MUST declare every definition field and is schema-validated. Loose definitions are never accepted and filled in by guesswork.
- The original value and scale (`raw_value`, `raw_scale`) MUST be preserved. The adapter declares the scale based on the evaluator's documentation or source, and MUST NOT infer it from the size of the value. For example, Detectron2 reports COCO AP on a 0–100 scale and MMDetection reports COCO metrics on a 0–1 scale.
- A gap is `current − baseline` in the metric's unit: percentage points for ratios ([2.3](#23-values-and-units)), ms for latency, fps for throughput. `direction` only decides whether a change is labeled an improvement or a regression; it never flips the sign.
- No composite score is produced ([1.2](#12-design-principles)).

**Comparability.** A comparison with a baseline requires the same `metric_id` and definition, the same evaluator package and exact version, the same `split_hash`, and matching `required_conditions`. Different models or training frameworks can be compared when these match; different evaluators cannot. For example, Ultralytics mAP and pycocotools COCO AP differ for the same model, so they are `NOT_COMPARABLE`.

### 9.5 Evaluation Points

- An evaluation during training records its point and unit in `step` (`epoch`, `iteration`, or `evaluation_index`). A log line MUST NOT be assumed to be one epoch.
- Metrics from different points MUST NOT be merged into one evaluation record.
- Training convergence ([6.6](#66-training-convergence)) applies only to a series of points with a known unit, and `window` and `min_epochs` are read in that unit.

### 9.6 Support Levels

| Level | What it provides | Requires |
|---|---|---|
| Read | The measured value and its source | A valid evaluation record |
| Compare | The gap to a baseline | The comparability conditions in [9.4](#94-metric-definitions-and-units) |
| Diagnose | Observed fact → possible causes → how to verify | The applicability conditions of a task-specific rule |

- The report shows the support level reached by each metric and the input needed for the next level.
- Each diagnostic rule MUST have applicability conditions, refusal conditions, and a reproduction test.
- Data saturation estimation ([8](#8-data-saturation-estimation-v02)) applies only to validated ratio accuracy metrics. For RMSE, perplexity, latency, and other metrics it returns `UNKNOWN` with a reason.

### 9.7 `evaluations.json` Input and the Execution Boundary

- Evaluation records can be written directly in an optional `evaluations.json` at the project root. A model with no adapter MUST get a report at the read and compare levels from this file alone.
- The file gets the same boundary as the YAML inputs: size and depth limits, schema validation, error messages that never echo input values, and only relative paths inside the project root.
- Framework configuration files that can contain Python code (Detectron2 LazyConfig, MMEngine configs, and similar) MUST NOT be executed or imported. Only stored plain JSON and safe YAML are read; missing conditions are supplied through `evaluations.json`.

### 9.8 Compatibility

- The report `schema_version` becomes 0.3.0. The metric result structure changes, so 0.2.0 reports do not validate against the new schema (breaking).
- `inspector.yaml` and `scaling_runs.yaml` with `version: 1` MUST be accepted unchanged and converted internally into evaluation records.
- An Ultralytics project without `evaluations.json` MUST produce the same metric values, statuses, comparability, and reasons as v0.2.
- The `SKILL.md` description is updated to the supported tasks and inputs. This changes when the skill is invoked, so it is validated as well.

### 9.9 Implementation Stages

| Stage | Work | Done when | Release |
|---|---|---|---|
| 1. Lock current behavior | Save reports and refusal cases for representative YOLO fixtures as golden files | Reports still match the golden files after restructuring | v0.3 |
| 2. Shared contract | Evaluation record and metric definition schemas, `evaluations.json` input, unit, direction, and comparison engine | A valid report is produced from `evaluations.json` alone, with no adapter | v0.3 |
| 3. Separate existing code | Move project discovery and `results.csv` parsing into an Ultralytics adapter | The shared engine contains no YOLO column names or AP defaults | v0.3 |
| 4. Validate generality | Process detection, classification, and regression examples through the shared input | The criteria in [11.3](#113-v03) are met | v0.3 |
| 5. Framework integrations | Detectron2 and MMDetection adapters, COCO format parser | Real logs are checked against hand-verified values and supported versions are stated | v0.4 |
| 6. More diagnostics | Task-specific data checks, convergence, and regression rules | Each rule has applicability conditions, refusal conditions, and a reproduction test | Later |

---

## 10. Report

### 10.1 Formats

| Output | Description |
|---|---|
| JSON report | Structured results validated against a JSON Schema. Printed with `--json` or saved with `--output`; never written into the project automatically. |
| Markdown | Summary report displayed in the Claude Code chat |

### 10.2 Structure

1. **System Profile** — specifications and sources for each device role
2. **Metrics Table** — value, status, comparability, source
3. **Data Profile** — split composition, class distribution, leakage check results
4. **Training Summary** — training curves and convergence judgment
5. **Bottleneck Analysis** — written in the order: observed facts → possible causes → verification experiments → expected effect (only when evidence exists)
6. **Uncomputed Items** — `UNKNOWN` items and the inputs required to compute them

---

## 11. Acceptance Criteria

### 11.1 v0.1

| Category | Criterion |
|---|---|
| Normal operation | For a valid YOLO project fixture, output passes schema validation and every value has `provenance`. |
| Refusal | Returns the correct `UNKNOWN` and reason for each of the following fixtures: missing, column-deficient, or corrupted `results.csv`; corrupted `data.yaml`; nonexistent data paths; no GPU or GPU query unavailable; benchmark with mismatched conditions; log lacking the primary metric column (verifying that the secondary metric is not substituted) |
| Leakage checks | Reports `ERROR` for a fixture containing duplicate images across splits. |
| Determinism | Two runs on the same input produce identical output, excluding timestamps. |
| Security | For a fixture containing `.env`, its values do not appear in output or logs, and no subprocess outside the allowlist is invoked. |
| Coverage | Test coverage of at least 80% |

### 11.2 v0.2

| Category | Criterion |
|---|---|
| Prediction accuracy | Exclude the largest data scale from the fit and report the error between predicted and measured values. At least `min_sizes` scales must remain after exclusion, so the default policy requires at least `min_sizes` + 1 (= 5) scales. |
| Interval reliability | Report the fraction of measured values that fall within the prediction interval (coverage). |
| Empirical validation | Validate on a reference project with at least 5 data scales (e.g. 20 / 40 / 60 / 80 / 100%) × at least 2 seeds. |

**Empirical result (2026-12-05).** The 5,011 training images of PASCAL VOC2007 trainval were subset to 20 / 40 / 60 / 80 / 100% and trained with seeds 0 and 1 against a fixed 1,000-image validation set (10 runs; pretrained yolo11n, 30 epochs, imgsz 320, batch 16, Ultralytics 8.4.226, MPS).

| Item | Seed 0 (5 runs) | Seeds 0 and 1 (10 runs) |
|---|---|---|
| D* (90% interval) | 6,507 images (3,501–49,653) | 5,228 images (3,036–20,002) |
| A∞ (`box_map50_95`) | 55.3% | 54.8% (52.8–59.9%) |
| Error predicting 5,011 images with it held out | +0.42pp | +0.35pp (predicted 52.71%, measured mean 52.36%) |
| 90% prediction interval coverage | 1/1 | 2/2 |

Limits: in 6 of the 10 runs the best epoch was the last, so longer training could raise their accuracy (the report flags this). This is one dataset and one held-out scale; it does not establish accuracy in general.

### 11.3 v0.3

| Category | Criterion |
|---|---|
| Regression | For the v0.2 golden fixtures, metric values, statuses, comparability, and reasons match v0.2. Only the schema version and the fields added in [9.4](#94-metric-definitions-and-units) differ. |
| Input without an adapter | A fixture with only `evaluations.json` and no YOLO files produces a report that passes schema validation. |
| Direction | In an `rmse` baseline comparison the gap is `current − baseline`, and a lower value is labeled an improvement. |
| Units | AP declared on a 0–100 scale is converted to [0, 1] with the original value and scale preserved. Without a declared scale the value is refused, not converted, whatever its size. |
| Evaluators | Values with the same `metric_id` but different evaluator packages are `NOT_COMPARABLE`. |
| Evaluation points | Records in `iteration` units are not read as epochs, and input that merges metrics from different points into one record is refused. |
| Re-validation | Adding a re-validation record leaves the existing training run record and its `split_hash` unchanged. |
| Separation | A test confirms that shared engine modules contain no `ultralytics`, `results.csv`, or `box_map` strings. |
| Saturation scope | A `scaling_runs.yaml` built on an unvalidated metric such as `rmse` returns `UNKNOWN` with a reason. |
| Security | In addition to the v0.1 criteria, an `evaluations.json` that exceeds the size or depth limits or points outside the project is refused without exposing input values. |
| Coverage | Test coverage of 80% or more |

---

## 12. Open Questions

| Item | Status |
|---|---|
| Primary accuracy metric | **Decided**: `box_map50_95` (secondary `box_map50`) |
| Empirical tuning of convergence defaults (`window`, `delta`) | Open |
| Detailed `inspector.yaml` schema | **Decided**: [`schemas/inspector-config.schema.json`](../skills/performance-is-errthing/assets/schemas/inspector-config.schema.json) |
| Minimum Python version and dependencies | **Decided**: Python ≥ 3.10. Required: PyYAML, jsonschema ≥ 4.18. The v0.2 saturation fit uses only the standard library (no NumPy or SciPy) |
| License | **Decided**: MIT |
| Cost metrics (cost per request or sample, and how it is computed) | Open. Outside v0.3 scope |
| Text generation and external API models | Open. Outside v0.3 scope |
| Shared evaluation input format | **Decided**: JSON (`evaluations.json`), to match what frameworks export and avoid YAML alias handling |
| User-defined metric IDs | **Decided**: `custom.` prefix, all definition fields required ([9.4](#94-metric-definitions-and-units)) |

---

## 13. References

- Ultralytics. *YOLO Performance Metrics*. https://docs.ultralytics.com/guides/yolo-performance-metrics/
- NVIDIA. *nvidia-smi Documentation*. https://docs.nvidia.com/deploy/nvidia-smi/index.html
- Mahmood, R. et al. *How Much More Data Do I Need? Estimating Requirements for Downstream Tasks*. CVPR 2022.
- Anthropic. *Claude Code — Agent Skills*. https://code.claude.com/docs/en/skills
- Bradner, S. *RFC 2119: Key words for use in RFCs to Indicate Requirement Levels*. https://www.rfc-editor.org/rfc/rfc2119
- Detectron2. *COCOEvaluator* (reports AP on a 0–100 scale). https://github.com/facebookresearch/detectron2/blob/main/detectron2/evaluation/coco_evaluation.py
- MMDetection. *CocoMetric* (reports metrics on a 0–1 scale). https://github.com/open-mmlab/mmdetection/blob/main/mmdet/evaluation/metrics/coco_metric.py
- Detectron2. *Lazy Configs*. https://detectron2.readthedocs.io/en/latest/tutorials/lazyconfigs.html
- MMEngine. *Config*. https://mmengine.readthedocs.io/en/latest/advanced_tutorials/config.html
