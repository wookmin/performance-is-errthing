# performance-is-errthing — Product Requirements Document (PRD)

**English** | [한국어](PRD.md)

| Field | Value |
|---|---|
| Document version | 0.4.0 |
| Target release | v0.13 and the unreleased changes after it |
| Last updated | 2027-01-02 |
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
9. [Training Progress Bars and Execution Environments (v0.3–v0.5)](#9-training-progress-bars-and-execution-environments-v03v05)
10. [General Evaluation Contract (from v0.3)](#10-general-evaluation-contract-from-v03)
11. [Report](#11-report)
12. [Acceptance Criteria](#12-acceptance-criteria)
13. [Open Questions](#13-open-questions)
14. [References](#14-references)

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

- Defining a system's theoretical maximum performance or computing "attainment of potential performance". Saturation performance, shown as a mark on the saturation bar ([9.3](#93-saturation-bar-v04)), comes from the user's measured runs and a stated $\epsilon$ criterion and is not a maximum. Bars are labeled with metric values and pp, never ratios.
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
| v0.3 | Reading classification, regression, and other evaluation results from `evaluations.json` without YOLO files, and comparing them with baselines ([10](#10-general-evaluation-contract-from-v03)); the training bar; Linux, macOS, Windows, and devices without a GPU ([9](#9-training-progress-bars-and-execution-environments-v03v05)) |
| v0.4 | Saturation bar, effect of more data, decline detection ([9.3](#93-saturation-bar-v04)–[9.5](#95-decline-detection-v04)) |
| v0.5 | The best result within deployment device constraints ([9.9](#99-best-result-for-this-environment-v05)) |
| v0.6 | Separate the YOLO analysis into an Ultralytics adapter and unify metric definitions into `metrics` (stage 3 in [10.9](#109-implementation-stages), breaking) |
| v0.7 | Detectron2 and MMDetection 3.x training-log adapters and framework detection ([10.11](#1011-supported-frameworks-v07), the first stage-5 integration) |
| v0.8 | Diagnostic rules for evaluation records: degradation, convergence, train/val gap, and metric-relation observations ([10.12](#1012-diagnostic-rules-for-evaluation-records-v08), the first stage-6 scope) |
| v0.9 | Every evaluation of a Detectron2 or MMDetection log as a record, `record_evaluation.py`, and naming the run to analyze with `run` in `inspector.yaml` or `--run` ([10.11](#1011-supported-frameworks-v07)) |
| v0.10 | COCO data checks: image-annotation links, class distribution, invalid boxes, and duplicates across splits ([10.13](#1013-coco-data-checks-v010)). Per-class F1, confusion matrices, AP by IoU, and error distributions as diagnostic evidence for the causes of metric relations ([10.14](#1014-diagnostic-evidence-v010)) |
| v0.12 | The `below_best_epoch` warning for runs that end below their best, and the last epoch on the training bar ([9.2](#92-training-bar)) |
| v0.13 | The `overfitting_suspected` rule that compares the epochs around the best with the last ones ([6.6](#66-training-convergence)) |
| Unreleased | $D^*$ as a bound read from the measured doubling gain ([8.7](#87-d-from-the-measured-doubling-gain)), a comparison by evaluated classes ([6.3](#63-comparability-conditions)), the doubling effect and the images a target needs, as the curve predicted them, removed ([9.4](#94-effect-of-more-data-v04)), box metrics of Ultralytics segment, pose, and OBB runs, and `seed_sd` with `seed_sd_runs` for baselines and deployment settings |
| Future | MMDetection 2.x logs, classification data checks ([10.9](#109-implementation-stages)), mask and keypoint metrics, validation on edge devices such as Raspberry Pi and Hailo, expansion of the research evidence database |

The v0.1 report MUST be complete without the research database or saturation estimation.

### 3.2 Supported Environment

| Item | Support |
|---|---|
| Task | Object detection, and the box metrics of Ultralytics segment, pose, and OBB runs. Any detection, classification, or regression model through `evaluations.json` ([10](#10-general-evaluation-contract-from-v03)) |
| Framework | `ultralytics` 8.x (YOLOv8, YOLO11): full analysis. Detectron2 and MMDetection 3.x: training logs ([10.11](#1011-supported-frameworks-v07)) |
| Data format | YOLO format (`data.yaml` + `labels/*.txt`). COCO annotation JSON named in `inspector.yaml` ([10.13](#1013-coco-data-checks-v010)) |
| Operating system | Linux, macOS, Windows ([9.7](#97-execution-environments)) |
| Hardware queries | CPU and RAM; NVIDIA GPU on Linux and Windows |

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
| Lock files and package metadata | The project's evaluator version now (see [6.4](#64-evaluator-version)) |
| `inspector.yaml` (optional) | User configuration: primary metric, device assignments, accuracy baselines, throughput measurements and baselines, convergence and leakage-check parameters ([schema](../skills/performance-is-errthing/assets/schemas/inspector-config.schema.json)) |

Model weight files (`.pt`, `.onnx`, etc.) MUST NOT be loaded. The report does not read them; `record_evaluation.py` records the name and sha256 of the checkpoint it is given.

### 4.2 System Queries

The Skill MUST use only the commands and paths in the following allowlist.

| Command / path | Purpose |
|---|---|
| `nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader,nounits` | GPU specifications |
| `nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits` | GPU activity and memory usage |
| `lscpu`, `/proc/meminfo`, `/etc/os-release` | CPU, RAM, OS |
| `nvcc --version` | CUDA toolkit version |
| `sysctl -n machdep.cpu.brand_string`, `sysctl -n hw.memsize`, `sysctl -n hw.ncpu`, `sysctl -n hw.physicalcpu` | CPU (including the Apple chip name), RAM, and thread and core counts on macOS (v0.3) |
| Operating system queries: macOS version, Windows version, Windows processor name (`ProcessorNameString` under the registry key `HARDWARE\DESCRIPTION\System\CentralProcessor\0`), Windows total memory (`GlobalMemoryStatusEx`), CPU thread count | Read with the Python standard library, without a shell or external command (v0.3) |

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
- Read a YOLO dataset as Ultralytics reads it for training (MUST): the label of an image that is a symlink is found from the link's path, linked directories below a split are followed, and hidden names are skipped. Without `val`, the `validation` key is the val split; a leading `../` is dropped from a path that does not exist (Roboflow exports); `nc` without `names` names the classes from `class_0`; and a repeated label line counts once. An image that a list names more than once is evaluated that often, so the split hash holds every listing while the image counts once, and a `repeated_listings` observation (`INFO`) gives the number. Only the ends of a list's whole text are trimmed, so a line in the middle with a space after its suffix is not counted as an image, as in training, and one with a space or a UTF-8 byte order mark before its path is read as naming another file. A label file that starts with a UTF-8 byte order mark is malformed, since most Ultralytics releases drop its image. A label file with both box and polygon lines is malformed whatever the run's version, since training drops its image from Ultralytics 8.4.117 on. Classes that share a name are told apart as `name (id N)`. A relative `path` is meant from the directory training was started in, which is not recorded, so of the folders from the project's down to the YAML's own the one that has the splits is used; when several have them, none is chosen and the profile is refused with that reason (MUST). A relative `data` in args.yaml that is not found from the project is looked for from the folders above the run in the same way. When the profiled dataset is the only one found and not the one args.yaml leads to, a `dataset_not_named_by_run` observation says so (MUST). It differs in three ways: a list entry without `./` is resolved from the dataset root, not from the working directory; a label value up to 1% outside [0, 1] is a format error; and avif, heic, heif, jp2 and pfm images are counted also for runs of Ultralytics releases that skip them.
- Never leave out silently a file that the dataset points to and that cannot be read: missing, outside the project, protected, or without read permission (MUST). The counts per split are recorded in `unreadable_images` and `unreadable_labels` with an `unreadable_files` warning, and the split's hash is `null`, because it would not say which images and labels were evaluated. A file in an image directory that is not an image is not counted, even when it cannot be read.
- Save the JSON report only to a path outside the project. The same directory spelled differently, such as in another case, is inside it. When the path cannot be written, still print the report, then give the reason as an error with exit code 2 (MUST). A failed write leaves a file that was there as it was (MUST).
- Write out line breaks and control characters in strings from the project, such as class and file names, so that each stays on one line of the Markdown report (MUST). A model could read a line added by a name as part of the report. Escape `|` inside tables too, since it would move values into another column.
- Run allowlisted commands by the absolute path found on `PATH`. Never use relative `PATH` entries, or executables inside the analyzed project or the current directory or reached through them.
- Enforce the execution boundary with allowlists inside the scripts. `allowed-tools` in `SKILL.md` grants pre-approval; it does not restrict tool use.

---

## 6. Metrics

### 6.1 Accuracy Metrics

| `metric_id` | Definition | Role |
|---|---|---|
| `box_map50_95` | mAP averaged over IoU thresholds 0.50–0.95 (step 0.05) | **Primary** |
| `box_map50` | mAP at IoU threshold 0.50 | Secondary |
| `box_recall_per_class` | Per-class recall at the deployed confidence threshold | Reserved in the schema; not reported yet |

`box_map50_95` reflects both detection and box localization, which makes it a suitable general-purpose default. `box_map50` offers a view under a more lenient localization requirement. It is not simply a "was the object detected" metric: it still requires a matching class and IoU ≥ 0.50, and it summarizes precision–recall performance.

When missed objects are the main concern, per-class recall at the deployed confidence threshold is the appropriate measure. The tool does not report this value yet; `box_recall_per_class` is reserved for it in the schema.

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
| Evaluation dataset and split | Identical evaluation set (`split_hash`: hash of each val image's relative path, bytes, and label content, once per listing). The hash covers the files alone, so it is the same whatever the class names. When a label file holds a class id that the dataset YAML does not name, however, training leaves its image out of validation too, so which label files these are is recorded beside the hash as `unnamed_classes` (MUST): `none`, or a hash of them. Ultralytics before 8.3.66 accepts the id equal to the number of classes, so that id is told apart in it. A hash computed now does not prove which files a past run was evaluated on, so a training run's metrics carry a split hash only when one was recorded for that run under `training_runs` in `inspector.yaml` (`split_hash_source: USER_SPECIFIED`); otherwise the comparison is `PARTIAL`. When the run was, or may have been, validated on a split other than val, or its `fraction` may have left out part of the evaluation set ([8.4.2](#842-scaling_runsyaml)), the hash does not say which images were evaluated, so the comparison is also `PARTIAL` and `provenance.conditions.evaluation_split_issue` records why. `provenance.target.split` is the split the run was validated on: args.yaml's `split` (`val` when absent) since Ultralytics 8.4.159, and always `val` in earlier versions, whose training does not use `split`. It is left out when the version is unknown and `split` is not val. The current values are reported as `data_profile.val_split_hash` and `data_profile.val_unnamed_classes` |
| Input size | `imgsz=640`. Ultralytics raises `imgsz` (the largest of a list) to a multiple of 32 but leaves the value from before that in args.yaml, so the run and the baseline are compared by the size after it: 620 and 640 are the same size |
| Evaluator and version | `ultralytics==8.3.40`. That of a training run comes only from what is recorded for the run, like its split hash ([6.4](#64-evaluator-version)) |
| Task | The `task` of evaluation records must be the same. The F1 of an image classifier and that of detected boxes share only their name and count other things, also when one model learned both. It is checked for quality constraints, the measured-accuracy ranking, train against val, and series, and records of different tasks are not compared (MUST) |
| Evaluated classes | Every class as it is, or only those args.yaml's `classes` keeps, or all merged into one by `single_cls`. Ultralytics applies both to validation, so the same images give another mAP. A baseline states them as `classes` and `single_cls`; one without them is taken as every class, not merged. Different classes are `NOT_COMPARABLE`; a `classes` that is not a list of class ids (an empty list and negative numbers included) or a `single_cls` that is not true or false is `PARTIAL`. `1` and `1.0` are the same id. A `classes` that keeps every label of the evaluated images is the same as none. The class ids in those label files decide that (MUST), not the number of classes the dataset YAML names: the YAML can change after the evaluation, and `single_cls` merges the labels whatever that number is. A run that merged its classes is filtered by the ids before merging. When only one side names classes and the hash recorded for that run is not that of the current validation split, or the split cannot be read, which classes the evaluated labels held is not known and the comparison is `PARTIAL`. Even with the same hash, when the run's record does not say which images were left out (no `unnamed_classes`), only a `classes` that keeps every id in the label files is the same as none, and any other is `PARTIAL`. The record MUST NOT be filled in from the current YAML: if a run is evaluated with `classes: [0, 1]` on three classes and the YAML is then cut to two, the labels of class 2 that the filter dropped look as if they had never been evaluated. Which images were left out follows the check of the run's Ultralytics version. The classes of an image that the version leaves out whatever the class names are (a label file that starts with a byte order mark, except in 8.4.183 to 8.4.197) do not count as evaluated labels. A `classes` found to keep every label still stays in `provenance.conditions` as it was written (MUST). Images that training left out for class ids that the dataset YAML does not name are compared by `unnamed_classes`. When both sides recorded it, it alone decides, and labels or a YAML that changed after training are not taken as evidence of a past evaluation (MUST). Different values are `NOT_COMPARABLE`. When both sides merged their classes with `single_cls`, the classes a YAML names do not change which images are left out, so the values are not compared. Records from before 0.14.0 lack it. When another record of the same split hash, or the current validation split, shows such label files, a side without the value makes the comparison `PARTIAL` unless it merged its classes, even when another split cannot be read (MUST). Another record is any under `training_runs` or the baselines of `inspector.yaml`, or among the evaluations and baselines of `evaluations.json`. The current validation split is not only that of the profiled dataset. It is also the one that the analyzed run's own dataset YAML names, and those that the dataset YAMLs of the runs in `scaling_runs.yaml` or in a deployment setting's `scaling_runs` name (MUST), also when `coco` in `inspector.yaml` has another dataset profiled. An evaluation that merged its classes with `single_cls` does not count (MUST). Of a run that did, whether it is the analyzed run or a scaling run and however often and by whatever path it is listed, neither its YAML nor the `unnamed_classes` recorded for it under `training_runs` is such evidence, and the same holds for a baseline or an evaluation record that states `single_cls: true`. Such an evaluation left no image out for a class without a name, and a YAML with one name is there for the merging. An entry that is not known to be the record of the merged run still counts. The same hash means the same files, so what one record shows counts alike for baselines, diagnostics, series, deployment, and saturation. When nothing shows them, whether a record without the value left images out cannot be found out: a run whose YAML was given the missing classes after it was recorded, or a baseline measured with another YAML that names fewer classes |
| Box type | Axis-aligned boxes (detect, segment, pose) or oriented boxes (obb), which are matched differently. The run's type comes from its task (args.yaml, or a results.csv column only that task logs); a baseline states it as `box_type`, and one without it is taken as axis-aligned. Different types are `NOT_COMPARABLE`; a run whose task is unknown, or whose results.csv logs a column of a task with the other box type, is `PARTIAL`. With several baselines for a metric, the one whose conditions come closest is used, whatever their order; when more than one matches every condition, the comparison is `PARTIAL` |

Throughput baselines require matching device, input size, precision (FP32/FP16/INT8), batch size, and inclusion or exclusion of pre- and post-processing. As for accuracy, when more than one baseline matches every condition, none is chosen and the comparison is `PARTIAL` (MUST).

A gap under the same conditions can still come from the seed: on one VOC setup ten seeds varied with a standard deviation of 0.73pp (real-cases.md section 13). An accuracy baseline in `inspector.yaml` or a baseline in `evaluations.json` MAY state `seed_sd`, the standard deviation of the metric over runs of its setup that differ only in seed (in `inspector.yaml` in [0, 0.7071], since the sample standard deviation of values in [0, 1] cannot exceed √½, reached by two runs at 0 and 1; in `evaluations.json` in the scale of `raw_value`, at most 0.7071 for a ratio metric (70.71 with `raw_scale` `percent`) and at most 10¹²). Two single runs then differ with a standard deviation of √2·`seed_sd`, so a `SAME_CONDITIONS` gap within 2√2·`seed_sd` (about 95% of normal noise) is recorded as `seed_spread` with `within: true`, for an accuracy metric of the training run an INFO observation says the gap may come from the seed alone, and the evaluations table does not call the gap improved or worsened. The gap, `change` and comparability are unchanged. Without `seed_sd`, nothing is said about seeds. `seed_sd_runs` (an integer from 2 to 1000) MAY state how many runs `seed_sd` was estimated from; without `seed_sd` it is refused. With it, `seed_sd` may be at most what that many values in [0, 1] can reach (0.5774 for 3 runs, 0.5270 for 10). The multiplier 2 then becomes max(2, t(0.975, `seed_sd_runs` − 1)), which widens the limit (18.0·`seed_sd` for 2 runs, 6.1 for 3, 3.9 for 5). When it is absent, `seed_sd` is taken as exact and the multiplier stays 2. The report MUST show the limit and what it rests on (the number of runs, or that `seed_sd` was taken as exact), whether the gap is within it or beyond it. On recorded runs the seed alone exceeded the limit with multiplier 2 in 30, 19 and 12% of cases with `seed_sd` from 2, 3 and 5 runs, and in 5% for all three with the number stated (real-cases.md section 26). The limit assumes the baseline and the current value are each one run: for a baseline that is a mean over n seeds it is wider than needed (the multiplier times `seed_sd`·√(1 + 1/n) would do). `seed_sd` covers the seed alone. On one VOC setup a change of device and torch version (MPS to CUDA) gave the same spread and a mean within the seed noise, and the same seed gave alike but not identical runs (correlation 0.76), so for two runs of one seed on different devices the limit is wider than needed; other setups and versions were not measured (real-cases.md section 13).

In `evaluations.json`, the standard latency and throughput metrics (`latency_p50`, `latency_p95`, `throughput`) require `input_size`, `batch_size`, `precision`, `device`, and `includes_pre_post`. A value whose input specification or measurement scope (pre- and post-processing included or not) is unknown is never compared as same-condition. For a model that does not take images, `input_size` holds its input specification, such as a sequence length or feature count.

### 6.4 Evaluator Version

The evaluator MUST be recorded as a package name and an **exact version**, because the AP computation can change even within the same major version ([Ultralytics documentation](https://docs.ultralytics.com/guides/yolo-performance-metrics/#object-detection-metrics)). An exact version is a PEP 440 release written with at least three numbers. `8.4` written by a person may be short for 8.4.226, so it is refused with the way to write three numbers. A version in a lock file, a pinned requirement, or installed metadata is exact however short, so it is read filled up to three numbers (MUST): Detectron2 `0.6` is `0.6.0`, and `0.6.dev240101` of a nightly build is `0.6.0.dev240101`.

The version is read from the following sources, and the source used is recorded. Sources 2 and 3 are not an order of precedence: they have to agree.

1. The version recorded in the training artifacts, only when it can be read without loading a checkpoint. Ultralytics artifacts do not record it, so this source is not used.
2. Lock files (`uv.lock`, `poetry.lock`, `Pipfile.lock`) and `requirements*.txt` files that pin a version. All of them are read, and the version is used only when they name one. When they name several, as conditional pins or files that disagree do, or a lock file's entry has no version, what was installed is not known, so neither the kind of file nor the order of the lines chooses (MUST). A requirements line without a pinned version does not contradict a lock file, also when it is conditional. One version written in two ways (`8.4.0` and `8.4.0.0`) is one, and versions that differ only in a build label such as `+cu118` are one for torch only. When files disagree and the version is unknown, the reason says which file names which version. Requirements files are also read in the UTF-16 that Windows PowerShell writes, as pip does
3. Installed package metadata (`*.dist-info/METADATA`), read as a file only and never imported. It is used when there is no lock file, or when one of several versions that lock files name is installed. Every project virtualenv is read, and when any of them holds a version that no lock file names, or one that cannot be read as an exact version, which one trained the run is not known, so the version is `UNKNOWN` (MUST). A version pinned without a build label allows every build, as pip does, and the installed build is then the version (`0.6` pinned and `0.6+cu113` installed give `0.6.0+cu113`)
4. `UNKNOWN` if none of the above is available

Sources 2 and 3 only tell the project's version now. It may have been raised after the training, so it is no evidence that a past run was evaluated with it. The metrics of an Ultralytics training run therefore carry a version only when `evaluator` is recorded for that run under `training_runs` in `inspector.yaml` (`version_source: USER_SPECIFIED`), and otherwise `UNKNOWN` (MUST). The version now is reported as `framework.evaluator`, which is the value to record right after training. It holds `package` and `version` only, so that it can be copied as it is (MUST). A version that `scaling_runs.yaml` gives for the same run is not taken over. Logs of Detectron2 and MMDetection carry the version now, but they hold no evaluation-set hash, so they never reach `SAME_CONDITIONS`.

Comparisons between values with different evaluator versions, or where either version is `UNKNOWN`, are recorded as `comparability: PARTIAL`. One version written in two ways is one in every comparison of baselines, evaluation records, scaling runs and deployment settings (MUST).

### 6.5 Metric Summary

A report may contain only the `metric_id`s below. The allowed unit, values, and statuses for each metric are fixed in the schema.

| Metric | `metric_id` | Unit | Allowed statuses | Presentation | Computed when | `UNKNOWN` when |
|---|---|---|---|---|---|---|
| Model Performance | `box_map50_95`, `box_map50` | ratio | MEASURED, BENCHMARK, UNKNOWN | Value, baseline, `gap_pp` | The column exists in `results.csv` | Log or column missing, file corrupted |
| Per-class Recall | `box_recall_per_class` | ratio_by_class | MEASURED, UNKNOWN | Recall per class with the confidence threshold | Not implemented yet | — |
| Training Convergence | `training_convergence` | state (`MET` / `NOT_MET`) | MEASURED, UNKNOWN | Met / Not met / Undetermined (`UNKNOWN`) | Epoch count ≥ `min_epochs` | Too few epochs, corrupted log |
| Data Sufficiency | `data_sufficiency` | images | ESTIMATED, UNKNOWN | $D^*$ as a bound `> N` / `< N` read from the measured doubling gain, `UNKNOWN` when undetermined ([8.7](#87-d-from-the-measured-doubling-gain)) | Comparable multi-scale runs in `scaling_runs.yaml` ([8](#8-data-saturation-estimation-v02)) | Refusal conditions in [8.5](#85-refusal-conditions) (always `UNKNOWN` in v0.1) |
| Memory Utilization | `gpu_memory_used` | GiB | MEASURED, UNKNOWN | Used memory and timestamp; capacity is recorded in the device profile | GPU query available | Device inaccessible |
| Compute Activity | `gpu_compute_activity` | ratio | MEASURED, UNKNOWN | `utilization.gpu`, sample count and interval | GPU query available | Device inaccessible |
| Throughput | `throughput` | fps | MEASURED, BENCHMARK, UNKNOWN | Current fps, baseline fps, `gap_fps` | Throughput conditions in [6.3](#63-comparability-conditions) are met | Conditions mismatched or not stated |
| Runtime Compatibility | `runtime_compatibility` | state_by_check | MEASURED, UNKNOWN | `SUPPORTED` / `UNSUPPORTED` / `UNVERIFIED` per check | Declared versions cross-checked | Operator-level compatibility is always `UNVERIFIED` |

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

- Convergence is **met** only if both hold for the last `window` epochs: the best value in the window exceeds the best value before it by at most `delta` (`max_improvement`), and the mean of the window's later half exceeds the mean of its earlier half by at most `delta` (`window_rise`; the middle value is skipped when `window` is odd). The second condition prevents a curve that is still rising inside the window, but below an earlier peak, from counting as converged. Both differences, and the drop below the best epoch that `below_best_epoch` checks, are computed on the decimals as written, as in `still_improving` ([10.12](#1012-diagnostic-rules-for-evaluation-records-v08)), before they are compared with `delta`, so a change of exactly `delta` is not above it, and the two rules agree on the same values, window and `delta`.
- When it is met but no epoch after the first `window` comes within `delta` of the best value (`last_near_best_epoch` records the last epoch that does), the report adds that the verdict only says that value was not reached again and that the metric can still be rising below it. The evidence is in real-cases.md section 9.
- Otherwise it is **not met**, and the slope over the last window is shown.
- Not met says only that the metric was rising over the last window, not that more epochs would raise it. The report MUST NOT recommend more epochs because of this verdict; it says to compare the best values with those of a longer schedule. The falling learning rate and the end of mosaic augmentation are named as possible causes only when args.yaml allows them and the run reached its last epoch: the learning rate when `lrf` is below 1; mosaic when `mosaic` is above 0 and `close_mosaic` is above 0, below `epochs`, and below `window` + 10. In the recorded runs accuracy dropped when mosaic stopped and was still recovering 10 epochs later, so that recovery can be what is not met when the window starts within those 10 epochs. A `time` of 0 is off. The evidence is in real-cases.md section 20.
- The possible-overfitting flag uses the span of 10 epochs and `delta` of 0.002 it was validated with, not the convergence `window` and `delta`. It is shown when the best epoch of the primary metric (the earliest if tied) is after the first 10 epochs and at least 10 epochs before the last, and, comparing the last 10 epochs with the 10 epochs centred on the best, all three hold: the median primary metric is lower by more than 0.002 (the difference rounded to 6 decimals), the median val loss is higher, and the median train loss is lower. Each loss is the sum of every `val/*_loss` or `train/*_loss` column the run logged (box + cls + dfl for detect; segment, pose, and obb runs add their task's terms). The medians, the span, and `delta` are recorded as `overfitting_evidence`. When an epoch of either compared span lacks a train or val loss value, the flag is not shown; missing values in other epochs do not matter. The flag does not depend on the convergence verdict: when there are too few epochs for the convergence `window`, convergence is `UNKNOWN` but the flag is still evaluated.

### 6.7 Data Leakage Checks

| Check | Method | Severity |
|---|---|---|
| Exact duplicates | Compare image byte hashes across splits | `ERROR` |
| One path for two splits | When the dataset cannot be profiled, compare the paths that its YAML names for train with those for val and test (`same_split_path`). A path of another computer is shown by its last name only, with the folders just above it that are named after a split | `ERROR` |
| Versions of one picture | File names that Roboflow gives to what it makes of one picture, `<name>.rf.<hash>` (`shared_source_image`). Different pictures of one name are given as another possible cause | `WARNING` |
| Suspected session overlap | Filename-pattern heuristic (e.g. the same capture-session prefix appears in both train and val). With the default pattern, at least two distinct sessions are required to avoid matching a shared prefix; a user-specified `session_pattern` reports any overlap | `WARNING` |
| Near duplicates | Perceptual hashing | Not implemented yet |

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
- An accuracy metric claiming `SAME_CONDITIONS` MUST include in `provenance` the exact evaluator version, the evaluation-set hash (`split_hash`), and the input size (`imgsz`), and `baseline.evaluation` MUST include the same items. An Ultralytics run's `provenance.conditions.box_type` MUST equal the baseline's `box_type` (`axis_aligned` when the baseline gives none). Its evaluated classes (`classes`, `single_cls`) MUST equal the baseline's too.
- `throughput` claiming `SAME_CONDITIONS` MUST include all five throughput conditions from [6.3](#63-comparability-conditions) in both `provenance.conditions` and `baseline.conditions`.
- JSON Schema cannot express that two sets of conditions are equal, so the scripts check equality. The schema enforces that the evidence for the comparison is present.

---

## 8. Data Saturation Estimation (v0.2)

### 8.1 Model

Performance $A(D)$ as a function of training data size $D$ is approximated by a power law:

$$A(D) = A_\infty - aD^{-b}, \quad a > 0,\ b > 0$$

The saturation size $D^*$ is the smallest size at which doubling the data yields an expected improvement of at most the policy value $\epsilon$:

$$A(2D) - A(D) \le \epsilon \quad\Longrightarrow\quad D^* = \left(\frac{a\,(1 - 2^{-b})}{\epsilon}\right)^{1/b}$$

The $D^*$ the report shows is not this point estimate but is read from the measured doubling gain of [8.7](#87-d-from-the-measured-doubling-gain). The fitted $D^*$ and its interval vary widely with the seed, and intervals inside the range excluded what more seeds give (real-cases.md sections 15 and 16). The curve is used for $A_\infty$, the holdout, and the saturation bar's accuracy values.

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
| Number of data scales | Distinct scales ≥ `min_sizes` (default 4); ≥ `min_sizes` + 1 for prediction validation ([12.2](#122-v02)) |
| Training conditions | Identical across all runs (see [8.4.1](#841-training-conditions-and-run-identity)) |
| Evaluation set | The same fixed evaluation set across all runs (verified by `split_hash`) |
| Metric | Same `metric_id` and evaluator version (recorded per run as `evaluator`, required) |
| Repetition | ≥ 2 runs per scale (SHOULD). Judging $D^*$ needs ≥ 2 at the largest scale $D_{max}$ and at $D_h$ of [8.7](#87-d-from-the-measured-doubling-gain) (MUST); with fewer, only the curve is given. Below the full dataset, each repeat changes the images as well as the seed (SHOULD) |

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
- Repeated runs at the same data scale MUST differ in `seed` or in data subset. If both are identical, the runs are treated as duplicates. Seeds are compared regardless of how they are written (`0` and `"0"` are one seed), and two runs at one scale whose `results.csv` files hold the same values, the wall-clock `time` column aside, are refused as copies of one run, whatever their `seed` or `fraction`. A subset is the list of images trained on, so `fraction` 1 and 0.999 are one subset when both keep every image.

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
    results_hash: "sha256:…" # optional, framework.results_hash from the same report (§8.4.3)
    evaluator: { package: ultralytics, version: 8.4.226 }   # exact version; ranges are rejected
  - results: runs/scale/p20_s1/results.csv
    split_hash: "sha256:…"
    evaluator: { package: ultralytics, version: 8.4.226 }
  # … repeat for each scale
```

- The training-set size $D$ of each run is not declared. The tool counts train images in the dataset YAML referenced by the run's `args.yaml` `data` and applies `fraction` as Ultralytics does: a ratio in (0, 1] (1 means all), a count above 1, or a `[train, val, test]` list of these, taking the first images of the sorted list, where an image listed twice takes two places but counts once in $D$. Any other value makes the run `unreadable_run`. Of the images so selected, those that training left out because their label file fails Ultralytics' check are not counted in $D$ or the subset (MUST). The check differs between releases (a file with both boxes and polygons is left out since 8.4.117), so the version in `evaluator` decides, and `left_out_images` and a `training_images_left_out` observation (`WARNING`) give the number. When a run that cannot be read refuses the estimate, the other runs are still all read and reported, so the order in which runs are listed does not change this (MUST). Images left out in a deployment setting's `scaling_runs`, and by the analyzed run on the saturation bar, are reported too. The label files are judged as they are now, so once they are corrected after training, the earlier runs are counted with images they never used, and the tool cannot detect this. The observation therefore says to list the runs trained after the correction in place of the old ones (MUST). When the version is unknown and would decide, or a label file cannot be read, the run is `unreadable_run`. Image files are not opened, so an image left out because it is corrupt is not noticed. When the list's val entry is not 1, the run may have been validated on part of its evaluation set, so `split_hash` does not say which images were evaluated and the run is `incomparable_runs`. A count is taken as part of the split without comparing it with the split's size. A run validated on a split other than val is `incomparable_runs` for the same reason. Training uses args.yaml's `split` only since Ultralytics 8.4.159, so this is judged by the version in `evaluator`, and a run of an earlier version counts as validated on val whatever its `split`. Per-scale data YAMLs and subset list files must be inside the project and, like the label files, unchanged after training. When any train image cannot be read, $D$ is unknown and the run is `unreadable_run`.
- Each run's performance is the best-epoch value of `metric_id` in its `results.csv`.
- `split_hash` is the training-time evidence for the evaluation set and must be identical across runs.
- The images each run left out are compared by the `unnamed_classes` recorded for it under `training_runs` in `inspector.yaml` (MUST). The value of a run without one MUST NOT be filled in from the current files. When another record of the same hash, or a current validation split that has it, holds class ids that the dataset YAML does not name ([6.3](#63-comparability-conditions)), a run without the value is `incomparable_runs` unless it merged its classes with `single_cls` (MUST).
- When the two files record different split hashes for one run, the result is `incomparable_runs`.
- When the values for the images left out are missing or differ, when the two files give different split hashes, when an evaluator version is missing or differs, or when an entry may not have been recorded for the run at its path ([8.4.3](#843-the-run-that-a-record-belongs-to)), the inputs needed are the records to correct or the runs to train again, not more data scales (MUST).
- `evaluator` is the package and exact version that produced the run's validation metrics. `args.yaml` does not record it, so it is written here. If any run lacks it, or the versions differ, the result is `incomparable_runs`.
- Run counts, scale counts, and training-condition equality are checked by the scripts. When they fail, the file is not rejected; the result is `UNKNOWN` with a reason from [8.5](#85-refusal-conditions).

#### 8.4.3 The Run That a Record Belongs To

An entry of `training_runs` in `inspector.yaml` or of `scaling_runs.yaml` belongs to a run by the path in `results`. The path alone does not tell that run from one trained into the same folder later, or from the run that a link leads to once it was moved. `framework.results_hash` from the report made right after training is therefore recorded with it as `results_hash` (SHOULD). It is the SHA-256 of the contents of `results.csv` with every line ending as LF, so other line endings give the same value.

| Entry | Verdict (MUST) | Observation for `training_runs` (`INFO`) |
|---|---|---|
| `results_hash` is that of the file at the path | It is the record of that run, also when the path goes through a symlink | None |
| `results_hash` is another | It is the record of no run | `recorded_run_replaced` |
| No `results_hash`, and the path goes through a symlink | It is the record of no run: a link such as `latest` is moved to each new run, so it may lead to another run than the one recorded | `recorded_run_is_linked` |
| No `results_hash` and no link, and the `results_hash` of another entry shows that another run was recorded at that path | It is the record of no run | `recorded_run_replaced` |
| No `results_hash` and no link, and no such entry | It is the record of the run at the path | None |
| The entry names an Ultralytics run, and its `split_hash` is that of the COCO files that `coco` in `inspector.yaml` names | Whatever the rows above say, it is the record of no run: no Ultralytics run was validated on those files ([10.13](#1013-coco-data-checks-v010)). The name of the file does not decide this. Other letter cases or a link that gives it another name change nothing, and only the JSON log of another framework is left out | `recorded_split_is_coco` |
| The path names no readable file of the project | It is the record of no run | `recorded_run_not_found` |
| By the rows above it is the record of the run at the path, but another file records another `split_hash` or `evaluator` for that run | It is the record of no run. A run has one split and one evaluator, so one of the two is of another run or was copied wrongly, and nothing says which | `recorded_run_contradicted` |
| `results` under `training_runs` is `null` | It is the record of a deleted run and belongs to no run | None |

- The training settings of a run are read from the `args.yaml` in the folder where its `results.csv` really is (MUST), for the measured accuracy, the saturation curve, and the evidence of images left out alike. One beside a link to the file may be of another run: 640 taken from there for results evaluated at 320 would be `SAME_CONDITIONS` with a baseline at 640. When that folder has no `args.yaml`, the one beside the link MUST NOT stand in for it.
- In every case the `split_hash` and `unnamed_classes` under `training_runs` still tell about that split (MUST, [6.3](#63-comparability-conditions)). The advice for a deleted run is therefore to set `results` to `null` and not to remove the entry (MUST). Removing it removes the evidence too, and a comparison that was `PARTIAL` because other images may have been left out becomes `SAME_CONDITIONS`.
- The entry that shows another run may stand under `training_runs`, in `scaling_runs.yaml`, or in a deployment setting's `scaling_runs` (MUST). Otherwise one report would refuse the run in a folder for the curve as another one and still compare it with a baseline by the old record. An entry through a link shows nothing, since the link may have been moved.
- When an entry is `recorded_run_replaced` because a link was moved, the recorded run may still be there. The advice therefore also says to write the path of that run's own folder in `results` (MUST).
- Runs are told apart by the file and folder at the path, not by how it is written. Another spelling on a file system that ignores letter case names the same run, and two run folders that share a file through hard links are different runs. When the run that is analyzed or put on a curve is named through a symlink, the record of the run that the link leads to is used (MUST).
- When `training_runs`, `scaling_runs.yaml` and the `scaling_runs` of a deployment setting record one run differently, neither the comparison with a baseline nor any curve uses those records (MUST), whether or not they have a `results_hash`. One version written in two ways is no difference, and an entry without `evaluator` is compared by its `split_hash` alone.
- Two entries of `training_runs` that are the record of one run but differ in `split_hash`, `unnamed_classes` or `evaluator` are a configuration error. Where there is no file, entries without a `results_hash` are compared by their paths. Any other entry that is the record of no run is left out of this check. Which run an entry is the record of is decided with the `results_hash` in other files and the hash of the COCO files too (MUST).
- When an entry of `scaling_runs.yaml` is not the record of the run at its path, because of a link, another `results_hash`, the `split_hash` of the COCO files, or another file that contradicts it, the result is `incomparable_runs` (MUST). Where another entry shows that another run was at that path, an entry without a `results_hash` is used only when `training_runs` has the record of the run there now and both its `split_hash` and its `evaluator` are the same (MUST). It is refused when that record has no `evaluator`. Without this refusal another run would be put on the curve with the `split_hash` or the evaluator version of the old one.
- The observations are given whatever the framework (MUST). They give only the number of the entry, since the path may lie outside the project. Their evidence lists only metrics that use these records, so accuracy is listed for Ultralytics projects alone.
- When a run is trained again into a folder for which no entry has a `results_hash` (`exist_ok`), or into a new folder of the same name after that one was deleted, the new run is given the old record, and the tool cannot find that out. Training resumed after an entry was recorded (`resume`) changes `results.csv`, so the run is recorded again.

### 8.5 Refusal Conditions

| Condition | Result |
|---|---|
| Number of data scales < `min_sizes` | `UNKNOWN` (`insufficient_scales`) |
| A required training condition or a run's evaluator version is missing, or the evaluation set, protocol, metric, or evaluator version differs, or a run's `classes` or `single_cls` cannot be read, or the dataset YAMLs name different numbers of classes (except between runs that merged them with `single_cls`), or they declare different `kpt_shape` and for either run that may change the boxes read from its label files (a pose task or, since 8.4.164, a row with as many values as `kpt_shape` gives; the current val labels are evidence that there is no such row only while their hash is the recorded one (MUST)), or the runs left out other images or may have ([8.4.2](#842-scaling_runsyaml)), or the run at a path may not be the one recorded ([8.4.3](#843-the-run-that-a-record-belongs-to)), or its task in args.yaml and its results.csv columns name different box types (such as `val/angle_loss` under `task: detect`). Different `classes` are the same only when both are known to keep every evaluated label. Every pair of runs is compared, so the order they are listed in does not change the result (MUST). The analyzed run is checked the same way before the saturation bar shows it or says a target is reached; its `split_hash`, `unnamed_classes`, and evaluator are read from its own record and MUST NOT be filled in from the scaling runs | `UNKNOWN` (`incomparable_runs`) |
| No least-squares minimum with $a > 0$, $A_\infty \le 1$ (floating-point tolerance $10^{-9}$; accepted values are clamped to 1), and $b$ strictly inside $[0.01, 5]$, or more than 20% of bootstrap refits fail | No curve (`fit_unavailable` starts with `unstable_fit`); $D^*$ is still judged by [8.7](#87-d-from-the-measured-doubling-gain) |
| A drop at which either scale has a single run (`not_judged`, [9.5](#95-decline-detection-v04)) | No curve (`fit_unavailable` starts with `unjudged_drop`); $D^*$ is still judged by [8.7](#87-d-from-the-measured-doubling-gain) |
| A listed `results.csv`, its `args.yaml`, or the dataset YAML is missing, outside the project, or lacks the metric, or some train images cannot be read | `UNKNOWN` (`unreadable_run`) |
| The doubling-gain interval of [8.7](#87-d-from-the-measured-doubling-gain) contains $\epsilon$, either scale has fewer than 2 runs, or no scale is at most half the largest | Only $D^*$ is `UNKNOWN` (`undetermined_d_star`), with the measured gain and interval in the reason; this alone does not withhold the curve |
| The gains of pairs of repeated scales contradict each other, against the assumption that gains shrink ([8.7](#87-d-from-the-measured-doubling-gain)) | $D^*$ is `UNKNOWN` (`undetermined_d_star`). The saturation bar ([9.3](#93-saturation-bar-v04)) and the saturation-point ranking ([9.9.3](#993-ranking)), which rest on the same assumption, are withheld too, with the two pairs as the reason. The fitted curve's values stay in `data_scaling` |
| The doubling gain is below $\epsilon$, but at a scale from $D_h$ to $D_{max}$ more than half of the runs peak early (`early_peak_runs`) ([8.7](#87-d-from-the-measured-doubling-gain)) | Only $D^*$ is `UNKNOWN` (`undetermined_d_star`), with those scales in the reason. This alone does not refuse the curve |

### 8.6 Output

`metric_id`, $\epsilon$, the $D^*$ statement with the doubling gain behind it (`doubling_gain`), largest observed data size, estimate of $A_\infty$ with an interval, and fit residuals. The report's `data_scaling` section holds these together with every fitted point; the Markdown report prints the mean and the range of the runs at each data size.

- The curve's intervals come from a residual bootstrap (400 resamples, fixed seed, residuals inflated by $\sqrt{n/(n-3)}$), reported as 90% percentile intervals. The output is deterministic and does not depend on the order the runs are listed in (the bootstrap draws in order of scale and value).
- With `min_sizes` + 1 or more scales, the largest scale is held out, predicted from the rest, and the error (pp) and the coverage of the 90% prediction interval are reported ([12.2](#122-v02)).
- Runs whose best epoch is their last epoch, or whose [6.6](#66-training-convergence) convergence verdict (with the `convergence` parameters in `inspector.yaml`) is not met, are listed as possibly unconverged: a run can peak before its last epoch and still be rising over its last window ([12.6](#126-real-cases)). With too few epochs for the verdict, only the best-epoch test applies. Their accuracy may be underestimated, which can distort $D^*$ in either direction depending on which scales are unconverged.
- Runs whose best epoch is within the first convergence `window`, although training went past it without reaching it again, are listed as `early_peak_runs`: their value may come from the starting weights rather than what their data teaches. An epoch within delta of the best after that window counts as reaching it again. Runs whose args.yaml shows no loaded weights are listed as `from_scratch_runs`, and their early high is explained by the schedule instead. When the reference scale of a drop (any of the three verdicts of [9.5](#95-decline-detection-v04)) has such a run, that is its first possible cause (real-cases.md section 8).
- When `target_value` is set, the report says whether the best scaling run and $A_\infty$ reach it.

### 8.7 D* from the Measured Doubling Gain

Let $D_{max}$ be the largest observed scale and $D_h$ the largest observed scale at most $D_{max}/2$. With at least 2 runs at each ($n_h$, $n_m$), the gain per doubling is measured:

$$g = \frac{\bar A(D_{max}) - \bar A(D_h)}{\log_2(D_{max}/D_h)}$$

The spread is estimated in two ways, each gives a 90% interval, and the wider one is used (MUST): pooled over every scale $i$ with at least 2 runs ($n_i$ runs, sample variance $s_i^2$), and by the same formula over $D_h$ and $D_{max}$ alone.

$$s_p^2 = \frac{\sum_i (n_i - 1)\, s_i^2}{\sum_i (n_i - 1)}$$

An interval multiplies the standard error $s_p\sqrt{1/n_h + 1/n_m}$ by $t_{0.95}$ with $\sum_i (n_i - 1)$ degrees of freedom and divides by the same $\log_2$. With the two scales alone it is too narrow when their runs agree by chance; with the pooled spread alone, when the smaller scales vary less than the top two. The wider one can only withhold statements that either would make, never add or reverse one. When $n_h \ne n_m$, the interval is also never narrower than Welch's (MUST): $t_{0.95}$ at Welch's degrees of freedom rounded down, times $\sqrt{s_h^2/n_h + s_m^2/n_m}$. Pooling lets the scale with more runs stand in for the spread of the other: with 10 and 2 runs whose spreads differ fivefold, the 90% interval held the true gain in 47% of simulated draws, and in 90% with this rule. With equal numbers nothing changes, and there the interval holds it in 80 to 88% when the spreads differ five- to tenfold (real-cases.md section 32).

| Measured | $D^*$ |
|---|---|
| lower bound > $\epsilon$ | `> D_h` (`{"greater_than": D_h}`): doubling from $D_h$ still gains more than $\epsilon$; how far above is not said |
| upper bound < $\epsilon$ | `< D_max` (`{"less_than": D_max}`), stated as holding only if the gain per doubling does not grow again with more data; not said when most runs at the compared scales peak early (below) |
| otherwise | `UNKNOWN` (`undetermined_d_star`) |

- This holds only if the gain per doubling shrinks as data grows (the shape the curve assumes). A gain from $D_h$ above $\epsilon$ gives $D^* > D_h$; a mean gain below $\epsilon$ means the last doubling gained less too, so $D^* < D_{max}$. Nothing is said beyond $D_{max}$.
- Every pair of repeated scales is read with the same assumption: a pair $(a, b)$ whose doubling-gain interval lies above $\epsilon$ puts $D^* > \min(a, b/2)$, below it $D^* < \max(a, b/2)$. Each pair is read twice, with the spread of its own two scales and with the pooled spread, and both intervals take part. When such a lower bound reaches an upper bound, the gains do not shrink, so $D^*$ is `UNKNOWN` (`undetermined_d_star`) with the two pairs in the reason. The check only withholds statements.
- When at any scale from $D_h$ to $D_{max}$ more than half of the runs are `early_peak_runs` ([8.6](#86-output)), `< D_max` is not said and $D^*$ is `UNKNOWN` (`undetermined_d_star`) (MUST). `> D_h` is still said. On small VOC scales such runs looked flat and then gained 2.4 to 2.8pp per doubling at larger ones, and up to 49% of groups wrongly said `< N`. This only withholds statements. The rule tested first, leaving such scales out of $D^*$, failed its criteria fixed in advance; this one was chosen after seeing that result (real-cases.md section 29).
- The comparison with $\epsilon$ is made in pp rounded to four decimals; an interval end equal to $\epsilon$ gives no statement.
- It does not depend on the fit, so it is given when the curve is `unstable_fit`. The refusals for comparability, `min_sizes`, and declines ([9.5](#95-decline-detection-v04)) still apply.
- The interval of repeats that share their images covers the seed only. Repeats should therefore change the images too ([8.4](#84-required-inputs)), and `< D_max` is always stated as holding only if the gain does not grow again (MUST): when every run shares one draw of images, `< D_max` can be wrong however many seeds agree (real-cases.md sections 18 and 19). Changing the images does not guarantee that the gain shrinks: it also grew in ordinary training with a new draw per seed (section 23).
- What was validated: `> D_h` at the default $\epsilon$, with the rule chosen on VOC runs and checked on 50 african-wildlife runs; `< D_max` only on runs with layers frozen to make the gain small, at $\epsilon$ of 2pp and 3pp. Of 3,988 readings on two or three seeds of the recorded runs, none gave `< D_max` at the default $\epsilon$ of 1pp. That direction was later checked at the default on new runs in one setup only (yolo11n on VOC with only the Detect head training, 24 seeds, real-cases.md section 22). With all layers trained no right `< D_max` is recorded: in all nine sets of runs that could check it on a larger scale, accuracy later gained more than $\epsilon$ per doubling, and a setup picked for its small gain gained more again with more data (section 30). One of 4,802 readings on two seeds said it there. The use of the wider interval was chosen on runs already seen and then validated in one setup on new runs with the criteria fixed in advance (ordinary training of yolo11n on VOC, 48 seeds, real-cases.md section 23): the interval missed the gain of all seeds in 2.5% of groups of two seeds and 2.4% of groups of three, below the 10% allowed, and made 84.6% and 91.4% as many statements as with the spread of the two scales only. The experiments, figures, and history of changes are in real-cases.md sections 16–19, 22–23 and 30.

---

## 9. Training Progress Bars and Execution Environments (v0.3–v0.5)

### 9.1 Goal and Scope

Show as bars how far training has moved performance, and how much room is left to gain from more data under the current setup. Bars are drawn only as far as the evidence goes; where evidence is missing, the report says what to measure to draw them. The analysis also runs on Linux, macOS, and Windows, and on devices without a GPU.

| | Contents |
|---|---|
| v0.3 | Training bar ([9.2](#92-training-bar)), multiple operating systems and CPU-only devices ([9.7](#97-execution-environments)). The same release also delivers the general evaluation input ([10](#10-general-evaluation-contract-from-v03)) |
| v0.4 | Saturation bar ([9.3](#93-saturation-bar-v04)), effect of more data ([9.4](#94-effect-of-more-data-v04)), decline detection ([9.5](#95-decline-detection-v04)) |
| v0.5 | The best result within deployment device constraints ([9.9](#99-best-result-for-this-environment-v05)) |

### 9.2 Training Bar

Drawn from the `results.csv` of the analyzed training run alone.

| Item | Definition |
|---|---|
| Axis | The primary metric's range [0, 1] (displayed as 0–100%) |
| Start | The value after the first epoch. Ultralytics logs begin after the first epoch, so the label is "first epoch"; it MUST NOT be labeled as performance before training. Epochs are numbered from 1. In a file that counts from 0 (early `ultralytics` 8.0 releases) 1 is added, and the report says that its numbers differ from the file's (MUST) |
| Current | The best-epoch value (`best_epoch` in [6.1](#61-accuracy-metrics)) |
| Gain | `current − start` (pp) |
| Shown with | The training convergence result ([6.6](#66-training-convergence)), and the fact that the best epoch is the last when it is. The report MUST also say that this alone does not mean more epochs would help |

If the primary metric is `UNKNOWN`, the training bar is not drawn and the reason is shown.

### 9.3 Saturation Bar (v0.4)

Drawn only when the curve of [8](#8-data-saturation-estimation-v02) is fitted. When $D^*$ is `undetermined_d_star` but there is a curve, the bar is drawn and says that $D^*$ is undetermined. When the gains of repeated scales contradict each other it is not drawn (MUST, [8.5](#85-refusal-conditions)), because $A(D^*)$ means something only if gains shrink. It shows **the data-size criterion and accuracy separately**.

| Item | Definition |
|---|---|
| Axis | The primary metric's 0–100% axis, as in the training bar |
| Observed | The analyzed run's measured value and its training set size $D_{now}$. The bar is filled up to this value |
| Curve prediction | The value the curve predicts at the same data size, $A(D_{now})$, with its interval |
| Saturation performance | $A(D^*)$ with its interval: the expected performance where doubling the data adds no more than $\epsilon$, shown as a mark (`│`) on the bar. It is not the end of the bar |
| Reference mark | The asymptote $A_\infty$ with its interval: the value reached only with unlimited data, shown as a mark (`┊`) |
| Accuracy gap | $A(D^*) - \text{observed}$ (pp), shown with its sign; it MUST NOT be replaced by 0 or clipped |
| Data-size status | $D_{now}$ compared in images with the $D^*$ statement of [8.7](#87-d-from-the-measured-doubling-gain): below the saturation size when it is `> D_h` and $D_{now} \le D_h$, at or above when it is `< D_max` and $D_{now} \ge D_{max}$, otherwise not placed. Shown separately from the accuracy gap |
| Title | MUST include the primary metric, the model and input size, and the $\epsilon$ criterion, because the saturation point depends on $\epsilon$ |
| Intervals | All intervals come from the bootstrap resamples in [8.6](#86-output) |

- $D_{now} \ge D^*$ only means that adding data gains no more than $\epsilon$; it does not mean accuracy has reached $A(D^*)$. For example, with $D^*$ = 5,000 images, $D_{now}$ = 6,000 images, $A(D^*)$ = 52%, and an observed 40%, the data size is past the saturation point but the accuracy gap is +12.0pp. The two judgments MUST NOT be merged into one value or a full bar.
- If the observed value falls below the interval of the curve prediction $A(D_{now})$, a `below_scaling_curve` observation (`WARNING`) is recorded: the fact that the run is below the saturation runs at the same data size, possible causes (variation across seeds or data subsets, shorter training, data that differs from the saturation runs), and how to verify. It never says more data will fix it.
- The observed value and curve prediction use the analyzed run, whose training-condition hash ([8.4.1](#841-training-conditions-and-run-identity)), `split_hash`, and evaluator version MUST all match the saturation runs. Otherwise the observed value is not shown, the reason is recorded, and only the curve and saturation point are shown.
- The gap between $A(D^*)$ and $A_\infty$ is $\epsilon / (1 - 2^{-b})$, always above zero. The report MUST NOT call saturation performance "maximum performance".
- When the bar cannot be drawn, the report shows the reason and the experiments needed (number of data scales, repeats, fields to record) in its place. When the reason is that the gains of the scales contradict each other, it asks not for inputs already given but for more repeats at the compared scales, each with a new seed and new images. Without a bar, no other section points to it.

### 9.4 Effect of More Data (v0.4)

When the curve is fitted and `target_value` is set, the report first checks whether it is already reached. If the best scaling run or the analyzed run scored the target or more, it gives that value, the number of images and the run file (`target.reached`) and MUST NOT say whether adding data reaches it. Otherwise it classifies the target against the interval of $A_\infty$. Reachability MUST NOT be asserted from the point estimate alone.

| Relation | Shown as |
|---|---|
| already reached | The value that reached it, the number of images and the run file, and whether the target lies below, inside or above the interval |
| target < interval lower bound | The curve predicts reaching it by adding data, noting that how many images that takes is not known |
| lower bound ≤ target ≤ upper bound | The current runs cannot decide |
| target > interval upper bound | The current fit does not predict reaching it by adding data (shown with the upper bound), noting that changing the setup, such as model or input size, changes the curve itself |

- The number of images a target needs MUST NOT be predicted from the curve. On VOC, of the 52 groups that got a range one held the actual number, 10,022 (real-cases.md section 25).
- $D^*$ is shown only as the statement of [8.7](#87-d-from-the-measured-doubling-gain). The fitted $D^*$, its interval, and the additional data to reach it are not shown (real-cases.md sections 15 and 16).
- The gain of doubling the data MUST NOT be predicted from the curve. It is shown only as the measured `doubling_gain` ([8.7](#87-d-from-the-measured-doubling-gain)). On VOC the intervals of all 106 groups that got a curve lay below the measured gain (real-cases.md section 25).
- When the current run's data size is outside the curve's supported range, from the smallest observed scale to `max_extrapolation` times the largest, the curve value, its prediction interval, and the below-the-curve check are not given at that size. The accuracy gap and the data status do not read the curve at that size and are still given.
- When $D^*$ is below the smallest observed scale, the curve is not extrapolated below the data: the saturation-point value is the curve at the smallest observed scale. The bootstrap refits follow the same rule.
- When the curve's $D^*$ is more than `max_extrapolation` times the largest scale, $A(D^*)$ and the accuracy gap are not given and the reason is (`saturation.unavailable`, MUST), and the bar has no mark for the saturation point. The saturation-point ranking ([9.9.3](#993-ranking)) uses the same limit. The statement on $D^*$ read from the runs and $A_\infty$ stay. When the curve's $D^*$ is within the limit but that of some bootstrap refits is beyond it, $A(D^*)$ is given and those refits stay in its interval: without them it would be narrower, not more certain. Their number and that of all refits are recorded as `refits_beyond_range` instead, and the bar and the saturation-point ranking say that the interval holds extrapolated accuracies (MUST). On 650 curves with a known truth, the 90% interval with such refits held the true value in 86–90% of cases (real-cases.md, section 35).

### 9.5 Decline Detection (v0.4)

If performance falls as data grows, the runs MUST NOT be fitted with a non-decreasing curve $A(D)$. Before fitting:

- The mean performance of every pair of scales is compared. Where the larger scale is lower by more than `decline_tolerance` (default 0.005, in [0, 1] units), the drop gets one of three verdicts, recorded in `decline.verdict`. Of several pairs one is taken, in this order.
- `decline`: both scales have at least 2 runs and the drop exceeds the limit, the larger of `decline_tolerance` and $t_{1-0.05/c,\,f}\sqrt{\max(s^2, s_i^2)/n_i + \max(s^2, s_j^2)/n_j}$. $s^2$ is the variance pooled over every repeated scale, $s_i^2$ the scale's own, $f$ the pooled degrees of freedom, and $c$ the number of pairs of repeated scales. When the repeated scales have different numbers of runs, the limit is also at least Welch's for the pair, $t_{1-0.05/c,\,f_w}\sqrt{s_i^2/n_i + s_j^2/n_j}$ with Welch's degrees of freedom $f_w$ rounded down (real-cases.md section 32). The saturation estimate is `UNKNOWN (non_monotonic_scaling)` and a `data_scale_decline` observation (`WARNING`) is recorded with the scale and size of the drop, possible causes (label errors in the added data, distribution shift from the validation set, too little training for the amount of data, sample-wise double descent where model capacity and data size interact), and how to verify.
- `not_judged`: either scale has a single run. It MUST NOT be called a decline, since the seed alone can cause a drop of this size. The curve is not fitted (`fit_unavailable` starts with `unjudged_drop`), $D^*$ is still judged by [8.7](#87-d-from-the-measured-doubling-gain), and a `data_scale_drop_unjudged` observation (`INFO`) is recorded.
- `within_spread`: both scales have repeats and the drop is within the limit. The curve and $D^*$ are computed as usual, and a `data_scale_drop_within_spread` observation (`INFO`) gives the drop and the limit. The report MUST NOT say that there is no decline.
- The last two observations name the seed or the choice of images as a possible cause and ask for at least 3 runs at every scale.
- Declines are detected only in measured runs; a decline at an unmeasured scale is never predicted.

### 9.6 Presentation

- Bars appear as text bars in the Markdown report, and the same values and sources are recorded in the JSON report's `progress` section.
- Only bars with evidence are drawn. Where a bar is missing, the required inputs are shown.
- Numbers are metric values and pp differences only; ratios such as "96% of saturation" MUST NOT be used ([2.3](#23-values-and-units)).
- Bars are never combined into a single score or grade ([1.2](#12-design-principles)).

```
box_map50_95 training bar (runs/detect/train)
first epoch 30.0% → best 82.0%  (+52.0pp)  ████████████████████████████████░░░░░░░░  convergence: met

box_map50_95 saturation bar · yolo11n 320 · point where doubling the data adds less than +1pp
0% ████████████████████░│┊░░░░░░░░░░░░░░░░░ 100%   █ observed · │ saturation point · ┊ A∞ (reference)
accuracy: observed 50.9% · curve at this data size 51.2% (50.4–52.0%) · saturation point 52.3% (51.5–53.4%), gap +1.4pp
data size: now 4,000 images · D* > 4,000 images, below D*
```

### 9.7 Execution Environments

| Item | v0.3 support |
|---|---|
| Analysis host OS | Linux, macOS, Windows |
| Devices without a GPU | Supported. GPU metrics return `UNKNOWN` with a reason and the rest of the analysis runs as usual |
| CPU and RAM | Linux: `lscpu`, `/proc/meminfo`. macOS: CPU name, memory, and thread and core counts from `sysctl`. Windows: the registry and operating system APIs, without a shell ([4.2](#42-system-queries)) |
| GPU | NVIDIA (`nvidia-smi`, Linux and Windows). Apple chips are recorded by chip name in the CPU entry; GPU utilization needs administrator rights and is `UNKNOWN` |

- New commands MUST be added to the allowlist in [4.2](#42-system-queries) in their exact form and run without a shell and with a timeout.
- Report paths are relative and use `/` separators on every OS.
- CI runs the tests on Linux, macOS, and Windows. The golden reports ([12.3](#123-v03)) include a device fixture for each OS and one for a device without a GPU.
- The analysis host and the training device may differ. Analyzing logs from a GPU server on a laptop without a GPU MUST give the same training and saturation bars.

### 9.8 Compatibility

- The report `schema_version` becomes 0.3.0. The `progress` section and new reason codes are additions only, so 0.2.0 reports MUST still validate against the new schema.
- `scaling_runs.yaml` with `version: 1` is accepted unchanged; v0.4 adds `decline_tolerance` as an optional field.
- In v0.4, the saturation estimate for existing inputs without a `decline` or `not_judged` drop ([9.5](#95-decline-detection-v04)) MUST still match v0.2, as checked by the golden reports.

### 9.9 Best Result for This Environment (v0.5)

Among the setups (model, input size, precision and so on) that run within the deployment device's constraints (latency, memory and so on), the best one is shown as the **best among measured setups**. Hardware does not change a setup's accuracy; it changes which setups are usable. The performance of setups that were not measured, and speed from specification sheets, MUST NOT be estimated.

#### 9.9.1 Input

Setups are declared in an optional `deployment` section of `evaluations.json` ([10.7](#107-evaluationsjson-input-and-the-execution-boundary)). A setup's accuracy and its deployment-device measurements are both evaluation records.

```json
"deployment": {
  "device": "RPi 5 + Hailo-8L",
  "accuracy_metric": "box_map50_95",
  "constraints": [
    {"metric_id": "latency_p95", "limit": 50},
    {"metric_id": "peak_memory", "limit": 2.0}
  ],
  "settings": [
    {"setting_id": "yolo11n-320", "accuracy": "n320-val", "measurements": ["n320-hailo"],
     "scaling_runs": "experiments/n320/scaling_runs.yaml"}
  ]
}
```

| Field | Meaning |
|---|---|
| `device` | The deployment device. A measurement counts only if its record's `conditions.device` equals this value |
| `accuracy_metric` | The accuracy metric setups are compared on. It must be a defined metric whose `kind` is `quality` |
| `constraints` | Constraint metrics and limits. The metric's `direction` sets the meaning: `lower_is_better` must be at or below the limit, `higher_is_better` at or above it. The limit of a ratio metric is written in [0, 1] (60% is 0.6); any other value is a configuration error. A metric with more than one limit gets a table column for each |
| `settings[].accuracy` | The `evaluation_id` of the record holding the `accuracy_metric` value |
| `settings[].measurements` | The `evaluation_id`s of records measuring constraint metrics on the deployment device |
| `settings[].scaling_runs` | Optional. A project-relative path to a `scaling_runs.yaml`-format file with this setup's saturation runs |

- A standard metric `peak_memory` (resource, GiB, `lower_is_better`, aggregation `max`) is added for memory constraints.
- Unknown `evaluation_id`s, duplicate `setting_id`s, an accuracy record without the `accuracy_metric`, undefined metrics, and an `accuracy_metric` that is not a quality metric are rejected as input errors. Ranked by throughput, a value measured on a server could decide what is recommended for the deployment device.

#### 9.9.2 Constraint Checks

| Status | Condition |
|---|---|
| `pass` | The value measured on the deployment device meets the limit |
| `fail` | The value measured on the deployment device does not meet the limit |
| `unmeasured` | No value was measured on the deployment device (including measurements on another device or without `conditions.device`), the measurement record cannot be confirmed to describe the same setup as the accuracy record, a quality metric was not measured in the same evaluation as the accuracy record, it lacks a condition the constraint metric requires, the metric was measured more than once and cannot be resolved to one value, or it passed at another batch size or timing scope than another constraint was measured at |

- Only setups whose constraints are all `pass` and whose accuracy is `MEASURED` are ranked. `unmeasured` MUST NOT be treated as passing. The value and the limit are compared as the decimals they were written as (12 significant digits), so 40.3 percent meets a limit of 0.403.
- A measurement record MUST describe the same setup as the accuracy record: the same model id and version, and the accuracy metric's required conditions (such as `input_size`) declared on both with the same value. Any other condition the measurement record declares (such as `precision`) must be declared by the accuracy record with the same value, so an accuracy of unknown precision is never paired with an INT8 measurement. `device`, `batch_size`, and `includes_pre_post` do not change accuracy and are left out of this check. Checkpoints are not compared, because export for deployment changes them. Nor is the `task` of a speed or memory record, which only says what was scored.
- A measurement record must declare every condition the constraint metric requires. For example, `latency_p95` without `includes_pre_post` is `unmeasured`.
- Speed and memory may come from another benchmark's record, but one configuration MUST meet every constraint. When two records used for constraints both state `batch_size` or `includes_pre_post` and the values differ, no configuration is known to meet both, so the one that passed becomes `unmeasured` and the reason says to list each configuration as its own setting. A `fail` in any configuration stays. A value that one of them leaves out is not compared. The throughput of batch 8 combined with the memory of batch 1 would recommend a setup that meets the limits at neither. A quality metric does not depend on the batch size, so it is left out of this comparison.
- The values held against one limit must have been measured in one way for every setup (MUST). The conditions that the constraint metric requires must agree, except `device`, `input_size`, `batch_size` and `precision`, which may differ between setups, and once one side states `includes_pre_post`, both must state it with one value, even when the metric does not require it. A quality metric must also meet the conditions of the measured-accuracy ranking ([9.9.3](#993-ranking)). When they differ or cannot be confirmed, both rankings are `UNKNOWN` with the reason. Otherwise a setup that takes 45 ms without pre- and post-processing passes, a more accurate one that takes 55 ms with them fails, and how they were timed decides the recommendation. There is one exception. For a standard speed or memory metric where only `includes_pre_post` does not agree, the values count as measured in one way when it is known that every setup would pass or fail as it does had all been measured with pre- and post-processing, or had all been measured without (MUST). They only add time and memory, so a setup that passes with them passes without them, and one that fails without them fails with them. How they change a metric that the project defines is not known, so it has no exception. Nor is there one when only a less accurate setup was measured the other way, since nothing states which of the two the limit means: with the most accurate setup at 45 ms without them and another at 55 ms with them, it is not known whether the most accurate one meets a limit of 50 ms that is meant with them. A setup whose accuracy or a constraint is `unmeasured`, and one that already fails another constraint measured in one way, is left out of this check: it is no candidate however it is measured. The benchmark tool and its version may differ between setups, since setups of different runtimes may have no tool in common. A difference in pre- and post-processing that does not hold the rankings back, and one in the tool, are named beside the ranking ([9.9.3](#993-ranking)).
- A record with a quality metric (`kind` `quality`, such as `box_map50`) MUST be of the same evaluation as the accuracy record: the same `task`, the same known evaluator package and exact version, `split`, `split_hash`, and subset, no sign that training left or may have left other images out (`unnamed_classes`), and every condition that either one states the same, other than the device, batch size, and timing scope. A `training_run` and a step that both state must be the same too: the checkpoint is not compared, so nothing else keeps the mAP50 of epoch 5 from passing the model of epoch 100. When the accuracy record states neither, the records used for quality constraints are compared with each other, and when they differ the one that passed becomes `unmeasured` (MUST): no model is known to meet both a constraint met at epoch 5 and one met at epoch 100. The accuracy record's own metrics are used as they are, and when a linked record's value lies on the other side of the limit than the accuracy record's own, the constraint is `unmeasured`. Otherwise an mAP50 measured on the train split would pass the constraint and change the recommendation.

#### 9.9.3 Ranking

The two bases are ranked separately and MUST NOT be merged into one ranking.

| Basis | Condition | Shown |
|---|---|---|
| Measured accuracy (default) | Every candidate's accuracy record has the same `task`, evaluator package, exact version, `split`, and `split_hash`, covers the same subset (`dataset.subset`) with no sign that training left or may have left other images out (`unnamed_classes`), and has the same `conditions.box_type` (absent means `axis_aligned`, as for a baseline, so an obb record must state `oriented`) and evaluated classes (`conditions.classes` and `conditions.single_cls`; absent means every class, not merged). Those of the metric definition's `required_conditions` that say how the metric is scored must all be stated and equal (MUST). `input_size`, `precision`, `batch_size`, `device`, and `includes_pre_post`, which may differ between setups, are not compared here even when the metric requires them | The accuracy ranking, the difference from the best in the metric's unit, and "best among measured setups". A setup within the seed spread of the best leaves the order not established; without the `seed_sd` that check needs, the order is reported as not checked against seed noise. Values are compared as the decimals they were written as (12 significant digits), so the unit does not change the order |
| Saturation-point performance | Every candidate has `scaling_runs`, every estimate is `ESTIMATED`, and all are read on the deployment's `accuracy_metric` (MUST) and share $\epsilon$, evaluator version, `split_hash`, evaluated classes, and box type (from args.yaml's task and the task-only columns of results.csv; unknown when they disagree), with no sign that the curves left or may have left different images out ([8.4.2](#842-scaling_runsyaml)). Every run behind an estimate must have that one known box type, and it and the evaluated classes must match the setup's accuracy record. The input size the runs were trained at must also equal the accuracy record's `conditions.input_size` (MUST). args.yaml's `imgsz` is the value before training adjusts it, so the largest of a list is taken, and both that value and the multiple of 32 it is raised to count as the size | The metric and the $A(D^*)$ ranking with intervals. If a candidate's interval overlaps the best one's, the order is reported as not established |

- A setting MAY state `seed_sd`, the standard deviation of its accuracy over runs that differ only in seed, in the scale of its accuracy record's `raw_value`, bounded like a baseline's ([6.3](#63-comparability-conditions)). Two single runs with standard deviations $s_a$ and $s_b$ differ with standard deviation $\sqrt{s_a^2 + s_b^2}$, so a setting whose difference from the best is within $2\sqrt{s_a^2 + s_b^2}$ (2√2·`seed_sd` when both are equal, about 95% of normal noise) is marked `within_seed_spread`, and `order_established` is `false`. When no setting is within it but one needed for the check states no `seed_sd`, `order_established` is `null`; otherwise `true`. A setting MAY state `seed_sd_runs` too; the multiplier is a baseline's, with the smaller number of the two settings. Pooling the degrees of freedom (Welch–Satterthwaite) lets up to 11.8% of normal noise beyond the limit when the numbers differ (real-cases.md section 26). `unstated_seed_sd_runs` counts the settings that state `seed_sd` alone, and the report says so. The ranking and `best` are unchanged; on one VOC setup ten seeds varied by 0.73pp (real-cases.md section 13), so a measured difference of a few tenths of a point does not by itself pick a setup.
- An estimate whose fitted $D^*$ lies outside the supported range is `UNKNOWN` for the saturation-point ranking, because $A(D^*)$ there is an extrapolation. The same holds for an estimate whose repeated scales contradict each other ([8.5](#85-refusal-conditions)). Other estimates without a determined $D^*$ are ranked by their curve.
- A condition the metric does not require does not hold the ranking back when its values differ, since it may be part of the setup, such as `runtime`. The names of such conditions that differ between the records behind the ranking, or that only some of them state, are given beside it instead (MUST, `differing_conditions`). The accuracy records of the ranked setups and of those that a quality constraint put out are compared with each other, and so are, for each constraint, the measurements of the ranked setups and of those that it put out. A setup put out by a latency that was measured while the device was `throttled` is one example. For each constraint on speed or memory, `measured_apart` names a difference in `includes_pre_post` that does not hold the ranking back, and benchmark tools or versions that differ or are not known (`evaluator`), and the report says for that constraint why the values are not comparable with each other (MUST). They MUST NOT be mixed with `differing_conditions`, since a record may state a condition called `evaluator`. Where `includes_pre_post` differs, `verdicts_hold` records whether the values under that constraint are known to pass and fail as they do had all been measured in one way (MUST). That it is not known leaves the ranking standing only because each setup that leaves it open fails another constraint, such as a latency of a setup that is out by its memory, and the report says so. One that says how the metric is scored, such as an IoU threshold, belongs in the metric definition's `required_conditions`. The definition of a standard metric cannot be changed, so when its scoring may differ between setups, define a `custom.` metric that requires the condition and use it as `accuracy_metric`.
- The input size is used to tell whether `scaling_runs` belong to another setup. A setup whose accuracy was measured at another size than it was trained at, such as one trained at 640 and deployed at 320, is also left out of the saturation-point ranking, because the $A(D^*)$ of a curve measured at 640 is not the accuracy at 320; it stays in the measured-accuracy ranking. The model is not checked: an evaluation record's `model.id` is free text, so whether it is the `model` of args.yaml cannot be told, and the user must give matching runs. The saturation estimates must share a `split_hash` and evaluator with each other but not with the accuracy records, since accuracy may be measured on the device with another evaluator; the values of the two rankings are therefore not compared with each other.
- If a basis's condition is not met, its ranking is `UNKNOWN` with the reason. Differences in the setup itself, such as input size, are what is being compared and are not part of the condition.
- If several setups share the best value, all are shown as best. In the saturation-point ranking a candidate overlaps the best when its interval reaches the lowest lower bound among them, so the names of the setups do not change whether the order is established.
- The report MUST NOT use wording that covers setups that were not measured, such as "maximum performance for this environment" or "optimal setup".
- Setups that fail a constraint or are unmeasured are listed outside the ranking with their reasons.

---

## 10. General Evaluation Contract (from v0.3)

> v0.3 implements the part of this contract that reads evaluation records from `evaluations.json` and compares them with baselines (stages 2 and 4 in [10.9](#109-implementation-stages)). Its completion criterion is **reading classification and regression evaluation results without YOLO files and comparing them with baselines**. Stage 3, which moves the existing YOLO analysis into an adapter and unifies the metric structure, and other framework integrations follow in later releases. Until then, the shared-engine constraint in [10.2](#102-components) applies to the evaluation record modules built in v0.3. Stage 1 (locking current behavior) is complete.

### 10.1 Goal

Build a structure in which supporting a new framework or task does not require changes to the shared analysis engine. That condition, not the length of the support list, defines generality. The Detectron2 and MMDetection integrations are the first additions that test it.

| | Scope |
|---|---|
| Included | Evaluation record schema, the shared evaluation input `evaluations.json`, the unit, direction, and comparison engine, extraction of an Ultralytics adapter, validation with detection, classification, and regression examples |
| Excluded | Text generation, external API models, cost metrics, new framework adapters, new task-specific diagnostic rules |

### 10.2 Components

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
| Data format parser | Per-format dataset profile and leakage checks (YOLO and COCO formats) |
| Task-specific rules | A task's default metrics and the diagnostics that apply to it |
| Hardware collection | System information by device role as in [4.3](#43-device-roles-and-sources) (unchanged) |

- The shared engine MUST NOT contain framework names, log column names, or task-specific default metrics. Default metrics come from the task-specific rules.
- Adapters only read files and build evaluation records; the execution boundary in [5](#5-execution-boundary) applies unchanged.

### 10.3 Evaluation Record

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
| `step` | For evaluations during training, the point and its unit ([10.5](#105-evaluation-points)) |
| `evaluator` | The package that computed the metrics, its exact version, and the version source ([6.4](#64-evaluator-version)) |
| `conditions` | Evaluation conditions the metric definitions require (input size, thresholds, preprocessing, and so on) |
| `metrics` | Metric values ([10.4](#104-metric-definitions-and-units)) |
| `source` | Relative path, row, and hash of the original file, the conversion method, and the source kind (`FILE`: read directly from a file, `USER_DECLARED`: entered by the user) |

- Evaluation records are append-only. A re-validation is added as a new record; it MUST NOT overwrite a past training run's record or its `split_hash`. Adding the `unnamed_classes` that a record from before 0.14.0 lacks overwrites nothing; it is added only when the user knows which classes the dataset YAML of that evaluation named.
- The source rules for `split_hash` in [6.3](#63-comparability-conditions) apply. A hash computed now is never attached as evidence for a past evaluation.
- **Recording tool.** `scripts/record_evaluation.py` runs right after an evaluation, in the same environment, and prints one record with its evidence. It writes nothing into the project and MUST NOT read or run a Python config.
  - Evaluation set hash: each file's bytes and its path as reached, without resolving symbolic links, relative to the deepest directory holding every given path, so moving an image between class directories changes the hash even when they hold links to shared images, same-named directories (`batch_01/images`, `batch_02/images`) stay apart and moving the whole set does not change it. A file reached through more than one given path counts once. Given a YOLO dataset YAML, it is computed as the report's `val_split_hash` is, and `unnamed_classes` is recorded with it.
  - Checkpoint: its name and sha256.
  - Evaluator version: the command line, then the package metadata installed in the running Python, then a lockfile. The source is reported.
  - Conditions and metric values are checked by the same rules as `evaluations.json`. Missing evidence is not an error: it is `null`, and the tool says which comparisons and diagnostics will not apply.

### 10.4 Metric Definitions and Units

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

- Every condition either side declares must have the same value on both. A different value gives `NOT_COMPARABLE`; a condition declared on only one side, or a `required_conditions` entry declared on neither, gives `PARTIAL`. Both sides must declare `required_conditions`, also when the value means the same as leaving it out, such as `single_cls: false` (MUST).
- `classes` and `single_cls` are read by one rule wherever records are compared (MUST). `0`, `0.0`, `"0"`, and `"[0]"` are the same, as are `"0,2"` and `"2, 0"`. `true`, `"true"`, and `1` are the same, and `single_cls: false` is the same as leaving it out. A form without one clear meaning is not merged with another: `"1 2"` is not `"12"`, and class names keep their case. Scaling runs too are compared by the labels they were evaluated on, not by how args.yaml writes them. Where the labels of the evaluated images are known (baseline comparisons, scaling runs, the saturation-point ranking), a `classes` that keeps all of them is read as none. Evaluation records are compared with each other as written, since no labels are read there. Whether two evaluations covered the same images (`split_hash`, subset, `unnamed_classes`) is also judged by one rule wherever records are compared (MUST). A record without a subset is read as covering the whole split.
- An unknown evaluator version or `split_hash` gives `PARTIAL`; a different evaluator package or `split_hash` gives `NOT_COMPARABLE`. Records whose `unnamed_classes` differs or is missing are judged by the rule for training runs ([6.3](#63-comparability-conditions)) (MUST). A different evaluator version alone gives `PARTIAL`, as in the v0.2 accuracy comparison.
- `PARTIAL` and `NOT_COMPARABLE` carry no gap, and the report schema enforces this.

### 10.5 Evaluation Points

- An evaluation during training records its point and unit in `step` (`epoch`, `iteration`, or `evaluation_index`). A log line MUST NOT be assumed to be one epoch. A point that only a metric states is read as its record's and shown in the report (MUST).
- Metrics from different points MUST NOT be merged into one evaluation record.
- Of one setup's evaluations read from one file, the Markdown report shows in full, for each metric, the record with the largest `step` and, when its value was refused, the last record with a value, and the earlier ones in a table. The order of the array does not change this (MUST). Records of another run, setup or unit, or with the same `step`, are not put together.
- Training convergence ([6.6](#66-training-convergence)) applies only to a series of points with a known unit, and `window` and `min_epochs` are read in that unit.

### 10.6 Support Levels

| Level | What it provides | Requires |
|---|---|---|
| Read | The measured value and its source | A valid evaluation record |
| Compare | The gap to a baseline | The comparability conditions in [10.4](#104-metric-definitions-and-units) |
| Diagnose | Observed fact → possible causes → how to verify | The applicability conditions of a task-specific rule |

- The report shows the support level reached by each metric and the input needed for the next level.
- Each diagnostic rule MUST have applicability conditions, refusal conditions, and a reproduction test.
- Data saturation estimation ([8](#8-data-saturation-estimation-v02)) applies only to validated ratio accuracy metrics. For RMSE, perplexity, latency, and other metrics it returns `UNKNOWN` with a reason.

### 10.7 `evaluations.json` Input and the Execution Boundary

- Evaluation records can be written directly in an optional `evaluations.json` at the project root. A model with no adapter MUST get a report at the read and compare levels from this file alone.
- The file gets the same boundary as the YAML inputs: size and depth limits, schema validation, error messages that never echo input values, and only relative paths inside the project root.
- Framework configuration files that can contain Python code (Detectron2 LazyConfig, MMEngine configs, and similar) MUST NOT be executed or imported. Only stored plain JSON and safe YAML are read; missing conditions are supplied through `evaluations.json`.

### 10.8 Compatibility

- v0.3 only adds evaluation records and comparison results in a new `evaluations` report section. `schema_version` therefore stays 0.3.0, and 0.2.0 reports MUST still validate.
- Unifying the existing `metrics` into the evaluation record structure is breaking and shipped in v0.6 (stage 3) with `schema_version` 0.6.0. Each `metrics` entry gains its metric definition (`definition`), raw value (`raw_value`), and raw scale (`raw_scale`); values, statuses, comparability, and reasons are unchanged. Definitions come from the same table as evaluation records.
- `inspector.yaml` and `scaling_runs.yaml` with `version: 1` MUST be accepted unchanged. Exposing their contents as evaluation records in the `evaluations` section was left out of stage 3 and is deferred.
- An Ultralytics project without `evaluations.json` MUST produce the same metric values, statuses, comparability, and reasons as v0.2.
- The `SKILL.md` description is updated to the supported tasks and inputs. This changes when the skill is invoked, so it is validated as well.

### 10.9 Implementation Stages

| Stage | Work | Done when | Release |
|---|---|---|---|
| 1. Lock current behavior | Save reports and refusal cases for representative YOLO fixtures as golden files | Reports still match the golden files after restructuring | Done |
| 2. Shared contract | Evaluation record and metric definition schemas, `evaluations.json` input, unit, direction, and comparison engine | A valid report is produced from `evaluations.json` alone, with no adapter | v0.3 |
| 3. Separate existing code | Move project discovery and `results.csv` parsing into an Ultralytics adapter | The shared engine contains no YOLO column names or AP defaults | v0.6 |
| 4. Validate generality | Process detection, classification, and regression examples through the shared input | The general input criteria in [12.3](#123-v03) are met | v0.3 |
| 5. Framework integrations | Detectron2 and MMDetection adapters, COCO format parser | Real logs are checked against hand-verified values and supported versions are stated | v0.7 (Detectron2 and MMDetection 3.x logs, [10.11](#1011-supported-frameworks-v07)); COCO parser in v0.10 ([10.13](#1013-coco-data-checks-v010)) |
| 6. More diagnostics | Task-specific data checks, convergence, and regression rules | Each rule has applicability conditions, refusal conditions, and a reproduction test | v0.8 (series, train/val, and metric-relation rules for evaluation records, [10.12](#1012-diagnostic-rules-for-evaluation-records-v08)); v0.10 (diagnostic evidence for the causes of metric relations, [10.14](#1014-diagnostic-evidence-v010)); classification data checks later |

### 10.10 Acceptance Criteria

The criteria for stages 2 and 4, delivered in v0.3, are in [12.3](#123-v03). The later stages must meet the following.

| Category | Criterion |
|---|---|
| Regression | After stage 3, metric values, statuses, comparability, and reasons for the v0.2 golden fixtures still match v0.2. Only the schema version and the fields added in [10.4](#104-metric-definitions-and-units) differ. |
| Separation | A test confirms that the shared engine modules (`common`, `evaluations`, `environment_best`, `saturation`, `scaling_fit`, `scaling_rules`, `seed_noise`, `evaluation_conditions`, `evaluation_splits`, the `comparison` package, `generate_report`) contain no `ultralytics`, `results.csv`, or `box_map` strings and import no adapter or task-rule module other than `metric_definitions`. Whether two evaluations share their conditions is decided in `comparison`, by purpose, and the module that asks words the reasons. Metric definitions and task defaults live in `metric_definitions`, detection observations in `detection_rules`, YOLO run and dataset interpretation in `ultralytics_adapter`, `scan_project`, `run_conditions`, `analyze_training`, `analyze_scaling`, `training_images`, and `analyze_dataset`, COCO dataset checks in `coco_dataset`, Detectron2 and MMDetection log reading and framework detection in `framework_logs`, diagnostic rules for evaluation records in `evaluation_rules`, and diagnostic evidence in `diagnostic_evidence` and `regression_evidence`. |
| Saturation scope | A saturation estimate requested for an unvalidated metric such as `rmse` returns `UNKNOWN` with a reason. |
| Coverage | Test coverage of 80% or more |

### 10.11 Supported Frameworks (v0.7)

The first stage-5 integration reads Detectron2 and MMDetection 3.x training logs. The adapter (`framework_logs`) reads log files only. It never reads or executes config files that can hold Python code (LazyConfig, MMEngine `.py` configs).

| Framework | File read | Metric keys | Raw scale | Evaluation point |
|---|---|---|---|---|
| Detectron2 | `metrics.json` (JSONWriter, one JSON object per line, `iteration` on the first line) | `bbox/AP` → `box_map50_95`, `bbox/AP50` → `box_map50` | `percent` (COCOEvaluator reports 0–100) | Each line's `iteration` (unit `iteration`) |
| MMDetection 3.x | `vis_data/scalars.json` (MMEngine LocalVisBackend, one JSON object per line) | `coco/bbox_mAP` → `box_map50_95`, `coco/bbox_mAP_50` → `box_map50` | `fraction` (CocoMetric reports 0–1) | The evaluation's position (unit `evaluation_index`) |

- **Framework choice.** `--run` or `run` in `inspector.yaml` (a project-relative run file, or the directory holding one) names the run to analyze; the command line takes precedence. Nothing is moved or deleted. A choice that is missing, outside the project, a protected file, not a run file, a directory with more than one run file, or a directory whose run file name points outside the project or to a protected file (checked before it is read) is refused (exit code 2) and MUST NOT be replaced by the newest run. Without a choice, of the run files found in the project (`results.csv`, `metrics.json`, `vis_data/scalars.json`), the most recently modified one decides the framework. They are looked for at any depth (MUST), except in links to directories, hidden directories, and directories of images, labels, weights or installed packages. A `results.csv` without an `args.yaml` beside it whose header has neither a `metrics/` nor a learning-rate column is another table, and is neither counted nor analyzed (MUST); nor is one that is the same file as another run's. The report records how the run was chosen in `framework.selected_by` (from 0.9.0), and an observation notes it only when the newest of several runs was chosen. When the times are those of a copy, a run MUST NOT be called the newest. They are when another run file lies less than 10 seconds before the last one, or the last run's `args.yaml` less than 10 seconds from its `results.csv`. Of runs whose paths differ only in a count or a date the last is then taken (`highest_number`), and when several series are left the longest log among their last runs (`largest_log`), with a `newest_run_unknown` warning (from 0.14.0). A number that can be a setting, such as an image size, MUST NOT be read as an order. When the run is one of several that differ only in the number of a fold, a `cross_validation_fold` note gives the mean and the range of their accuracies. Directories and run files that cannot be read during the search are recorded in `framework.unreadable_paths` (from 0.14.0) with a `run_search_incomplete` warning, and the chosen run MUST NOT be called the newest. A directory cannot be read when it cannot be listed or there is no permission to reach the files in it. When a single file is blocked, as when a sandbox blocks `.env`, the search goes on with the rest of its directory (MUST). A blocked dataset YAML is given as the reason the data profile is missing, and another dataset of the project MUST NOT be profiled in its place. When the run's `args.yaml` cannot be read, the report says so (MUST), not that it names no task or device. Counts of the other frameworks' files are kept in the report's `framework.detected` and not analyzed. With none found, `framework.name` is `null` (from 0.11.0; earlier reports showed Ultralytics) and the report lists the Ultralytics inputs it needs. An Ultralytics run's task from `args.yaml` is recorded in `framework.task`. Box metrics are read for detect, segment, pose, and obb runs; for segment, pose, and obb, `framework.task_note` says which of the run's metrics they are, and mask and keypoint metrics are not read. A run of another task (classify, semantic, depth, or one Ultralytics does not define) gets no box metrics, convergence, training bar, or data profile, with its task as the reason; a task Ultralytics does not define is not repeated in the report. A `results.csv` written by YOLOv5 or code derived from it (such as YOLOv9) is recognized by its columns, and the report says that the format is not supported, not that a column is missing (MUST). So it does of the `results.txt` of an older YOLOv5 or of YOLOv7 when no run is found.
- **Metrics shown.** Only the chosen framework's metrics and the GPU metrics. Detectron2 and MMDetection projects do not list `data_sufficiency`, `throughput`, or `runtime_compatibility`.
- **Values.** The last evaluation line is used, and the raw value and scale are kept ([10.4](#104-metric-definitions-and-units)). When the log ends inside a line, only that line is skipped, with a `log_cut_off` warning; any other line that is not JSON refuses the whole log. A value outside [0, 1] on the raw scale (including MMDetection's −1) or a non-finite value is `UNKNOWN` with a reason. Every evaluation line of the log is also added to the `evaluations` section as a record, so the diagnostic rules ([10.12](#1012-diagnostic-rules-for-evaluation-records-v08)) read it as a series and baselines in `evaluations.json` can be compared with it. The last evaluation is `{framework}-final` and earlier ones are `{framework}-line-<line number>`; these `evaluation_id`s are reserved. A log with more than 500 evaluation lines keeps its last 500, and the records' `source.method` says so. The Markdown shows earlier evaluations in one table.
- **Evaluation point.** MMEngine logs a validation result's `step` as an epoch or an iteration depending on a runner setting that the log does not record. The step is therefore not taken as an epoch; the evaluation's position is recorded instead ([10.5](#105-evaluation-points)). For the same reason, the epoch-based convergence check and training bar are `UNKNOWN` with a reason for both frameworks.
- **Data.** The data profile and leakage checks are produced only when `coco` in `inspector.yaml` names the COCO files ([10.13](#1013-coco-data-checks-v010)); otherwise they are `UNKNOWN` with a reason. The evaluation record's `dataset.id` is `unrecorded` because the log does not name it, and its `split_hash` is `null`.
- **Not supported.** MMDetection 2.x `<timestamp>.log.json`, Detectron2 TensorBoard event files, and COCO result JSON are not read.

**Checked against real logs.** Two published model-zoo logs were downloaded, trimmed to keep their evaluation lines unchanged, and stored as fixtures (`tests/fixtures/frameworks/`, with source URLs and sha256). The adapter output is checked against values read by hand.

| Log | Last evaluation, read by hand | Adapter output | Model zoo table |
|---|---|---|---|
| Detectron2 `faster_rcnn_R_50_FPN_1x` (run 137257794) | line 21, iteration 89999, `bbox/AP` 37.931116259843556 | `box_map50_95` 0.37931116259843556 (`percent`) | 37.9 |
| MMDetection v3.0 RTMDet-tiny | line 52, evaluation 49, `coco/bbox_mAP` 0.409 | `box_map50_95` 0.409 (`fraction`) | 41.1 |

The RTMDet-tiny table value (41.1) differs from the last evaluation in its own training log (40.9). The report gives the value the log records. The log formats were checked against the `main`-branch sources as of 2026-12-07: JSONWriter and COCOEvaluator (Detectron2), and LocalVisBackend, LoggerHook, and CocoMetric (MMEngine, MMDetection).

### 10.12 Diagnostic Rules for Evaluation Records (v0.8)

The first stage-6 scope adds rules that read series of evaluation records over time, and train and val pairs. The rules live in a task-rules module (`evaluation_rules`); the common engine does not know them. Each rule has application conditions, refusal conditions, and a reproduction test ([10.6](#106-support-levels)).

**Thresholds.** Rule thresholds have no defaults. Units and scales differ by metric, so the YOLO convergence defaults ([6.6](#66-training-convergence)) MUST NOT be applied to other metrics. The user declares thresholds per metric under `diagnostics` in `evaluations.json`, in the metric's unit ([0, 1] for ratios, ms for latency, and so on). A rule without its threshold is not applied, and the report gives the reason and the input it needs.

```json
"diagnostics": [
  {"metric_id": "top1_accuracy", "degradation_tolerance": 0.005, "train_val_gap": 0.05,
   "convergence": {"window": 10, "unit": "epoch", "delta": 0.002}},
  {"metric_id": "macro_f1", "relation_gap": 0.05}
]
```

**Series.** Records of one metric are grouped when they share the model id and version, task, split, dataset id, `split_hash`, subset and `unnamed_classes`, evaluator package and version, conditions, `training_run`, and step unit, and are ordered by step value. Records without a step, or whose value is `UNKNOWN`, are left out; if no record of a metric with a declared threshold has a step, the report says so. Missing values are not taken as equal. A series without a `training_run` is not diagnosed, because evaluations of different runs could be mixed. Nor is a series missing the exact evaluator version, the `split_hash`, or a condition the metric definition requires, unless every record was read from the same log file (`source.kind` `FILE`, same path): one log is written by one run with one evaluator, so those three may then be missing. Nor is a series with a record that lacks `unnamed_classes` when another record of the same hash, or the current validation split, shows such label files, since its points may cover different images. Evaluations need not be evenly spaced; windows are counted in steps, not evaluations. If two records share a step, the value at that step is ambiguous and the series' rules are not applied. Every difference is in the metric's unit, and "better" follows the metric's `direction` (for `lower_is_better`, a decrease is better).

| Rule | Applies when | Observed when | Not applied when |
|---|---|---|---|
| `performance_degradation` (WARNING) | A series of 2 or more points, and `degradation_tolerance` is declared | The last value is worse than the series' best by more than the tolerance | No tolerance, fewer than 2 points, a repeated step, or an unrecorded setup |
| `still_improving` (INFO) | `convergence` is declared, the series' step unit equals its `unit`, the last window (steps above last step − `window`, up to the last step) holds 2 or more points, and 1 or more point precedes it | The best value in the window beats the best before it by more than `delta`, or the window's later-half mean beats its earlier-half mean by more than `delta` (the two conditions of [6.6](#66-training-convergence), applied in the metric's direction and compared as the decimals written, so exactly `delta` does not count) | No declaration, a unit mismatch, too few points inside or before the window, a repeated step, or an unrecorded setup |
| `train_val_gap` (WARNING) | `train_val_gap` is declared, and a train record and a val record share the model id, version, and checkpoint name (and hash, if either has one; otherwise the same `training_run` and a step), the step, the evaluator package and exact version, the dataset id, the `task`, and the conditions, including those the metric definition requires. A subset that both state must be the same | The train value is better than the val value by more than `train_val_gap` | No declaration, a missing or different checkpoint, a checkpoint without a hash whose `training_run` or step is missing, or whose `training_run` differs, an unknown or different evaluator version, a different step, task, conditions, dataset, or subset, or a missing required condition |
| `metric_relation` (INFO) | One record holds both metrics of a pair, both measured, and `relation_gap` is declared for the pair's second metric. Of a series, only the record at the setup's last step is read | The difference exceeds `relation_gap` | No declaration, or one metric of the pair is missing or `UNKNOWN` |

| Pair | Difference | How to verify |
|---|---|---|
| `top1_accuracy`, `macro_f1` | top-1 − macro-F1 | Per-class F1 and per-class sample counts |
| `box_map50`, `box_map50_95` | mAP50 − mAP50-95 | AP at each IoU threshold |
| `rmse`, `mae` | RMSE − MAE | The error distribution and the samples with the largest errors |

- `metric_relation` gives a possible cause only when the record carries evidence for the pair that agrees with the recorded metrics ([10.14](#1014-diagnostic-evidence-v010)). Without it, it gives the observation and a way to verify it.
- When `still_improving` is not observed, the series converged in its last window by the declared `delta`. This is a verdict against the declared threshold, not a statement that training should stop.
- An observed rule is also reported as an observation in the fact → possible causes → how to verify form.

**Results.** For each rule, the `evaluations` section's `diagnostics` records the `rule`, `metric_id`, the `evaluation_ids` it read, its `status` (`observed`, `not_observed`, or `not_applied`), the fact, and the reason it was not applied. A metric of a record that an applied rule (`observed` or `not_observed`) read reaches support level `diagnose`. Reports with these results use `schema_version` 0.8.0, and 0.7.0 and earlier reports still validate.

### 10.13 COCO Data Checks (v0.10)

A Detectron2 or MMDetection project registers its datasets in Python code, which is never read. Instead, `coco` in `inspector.yaml` names each split's COCO annotation JSON and image directory as project-relative paths, and a data-format parser (`coco_dataset`) profiles and checks them. No path is guessed, and every path MUST be inside the project.

```yaml
coco:
  train: {annotations: annotations/instances_train2017.json, images: data/coco/train2017}
  val:   {annotations: annotations/instances_val2017.json,   images: data/coco/val2017}
```

**Profile.** For each split: the number of images, of images with and without (background) annotations, of instances and of crowd instances, and instances per class. Only annotations that point to a known image and category and have a valid box are counted as instances. `val_split_hash` covers each image's `file_name`, its bytes, and its annotations (category name, box, crowd flag). Category ids that share a name in one file are told apart as `name (id N)`, in the counts of every split and in the hash. One name under different ids in different splits stays one class (`category_mismatch` reports it). It is empty when a val image file is missing or a val image id repeats, since the entries then do not identify the files. The report's `data_profile.format` is `coco` (from 0.10.0, YOLO profiles carry `yolo`).

| Check | Severity | Flags |
|---|---|---|
| `missing_image_file` | ERROR | The `file_name` has no file inside the image directory (one pointing outside it is not read and counts as missing) |
| `orphan_annotation` | ERROR | An annotation's `image_id` is not in the file |
| `unknown_category` | ERROR | An annotation's `category_id` is not defined |
| `duplicate_id` | ERROR | An image, category, or annotation id repeats within one file |
| `invalid_box` | ERROR | A `bbox` that is not four finite numbers, or has a width or height of 0 or less |
| `category_mismatch` | ERROR | A split's category list (ids and names) differs from the first split's |
| `box_out_of_bounds` | WARNING | A box extends more than one pixel outside its image (not checked without the image size) |
| `class_absent` | WARNING | A class with training instances has none in val or test; counted once per class, with the splits that lack it |

- Identical images across splits (`exact_duplicate`), versions of one picture (`shared_source_image`) and session overlap (`session_overlap`) are reported in `leakage_findings`, as for YOLO.
- Check results go to `data_profile.checks` with a count and up to 10 examples, and are also reported as observations in the fact → possible causes → how to verify form.
- An annotation file that is missing, outside the project, over 512 MiB, not JSON, or whose `images` or `categories` entries lack the required fields makes the data profile `null` with a reason. The reason never quotes the file. A file without `annotations`, such as a test split, has `annotations_provided` `false`: its annotated and background image and instance counts are `null` (unknown), not zero, and it is left out of `class_absent`. An empty `annotations` list is read as having none. An annotation or image file that cannot be read leaves the report running, with a `null` data profile and a reason.
- An Ultralytics project that names `coco` has that dataset profiled in place of its YOLO dataset. Its YOLO run did not train on those files, so the hash recorded for the run is not compared with their val split. Of the run's dataset YAML, only the validation split is read, and its hash and whether its label files hold class ids that the YAML does not name are given as `framework.val_split_hash` and `framework.val_unnamed_classes` (MUST, [6.3](#63-comparability-conditions)). The run is recorded with these values. `data_profile.val_split_hash` is the hash of the COCO files, so a record with it is not used, and the report says so ([8.4.3](#843-the-run-that-a-record-belongs-to)). The hash recorded for the run is compared with its own validation split as it is now, and another one raises `validation_split_changed` as in any project (MUST). Once the COCO files change or cannot be read, a hash of theirs recorded earlier is no longer recognized and the record is used. The possible causes of that warning therefore also say that the hash may have been copied from the COCO files (MUST).

### 10.14 Diagnostic Evidence (v0.10)

To support a cause for `metric_relation`, an evaluation record may carry breakdowns from the same evaluation under `evidence` (optional). A task-rules module (`diagnostic_evidence`) reads them; the common engine only copies the kinds of evidence into the report.

| Evidence | Task | Content | Pair |
|---|---|---|---|
| `per_class` | Classification | Each class's name, sample count (`support`), and F1 (optional `raw_scale`) | `top1_accuracy`, `macro_f1` |
| `confusion_matrix` | Classification | `labels` and a square `counts` (rows: true, columns: predicted) | `top1_accuracy`, `macro_f1` |
| `ap_by_iou` | Detection | AP at IoU thresholds from 0.50 to 0.95, 0.50 required (optional `raw_scale`) | `box_map50`, `box_map50_95` |
| `abs_error` | Regression | Sample count, absolute-error p50, p90, p99, and max, and up to 20 samples with the largest errors | `rmse`, `mae` |

```json
"evidence": {
  "per_class": {"classes": [{"name": "rose", "support": 900, "f1": 0.94}, {"name": "moon orchid", "support": 40, "f1": 0.786}]}
}
```

**Validation.** Evidence is refused (exit code 2) when its kind does not fit the record's task, a class name, label, or IoU threshold repeats, a confusion matrix is not square with one row and column per label, there are no samples, an F1 or AP is outside [0, 1] after its scale, the quantiles decrease from p50 to max, or a largest error is above max. Errors give the location, never the value.

**Agreement with the recorded metrics.** Nothing proves the evidence comes from the same evaluation, so it is checked against the recorded metrics. When it does not agree, the evidence summary says so and no cause is given.

| Pair | Check (tolerance) |
|---|---|
| Classification | The mean per-class F1 equals `macro_f1`; with a confusion matrix, its accuracy equals `top1_accuracy` (0.5pp) |
| Detection | The AP at IoU 0.50 equals `box_map50`; with all 10 thresholds, their mean equals `box_map50_95` (0.5pp) |
| Regression | `rmse` is at least `mae`; count × MAE and count × RMSE² lie within the bounds the quantiles allow (from how many samples must lie at or above and at or below each quantile); the squared largest errors sum to at most count × RMSE², the largest errors sum to at most count × MAE, and the remaining samples' MAE is at most their RMSE (each value's rounding and floating-point error; see the regression item under Causes) |

**Causes.** Only an observed `metric_relation` gets a cause. Causes are stated from values computed from the evidence, with no new thresholds.

- Classification: the support-weighted F1 splits the gap in two. When weighted F1 − macro-F1 (the effect of class sizes) is at least top-1 − weighted F1, the cause is that classes with low F1 have few samples. Otherwise, some classes are predicted for samples of other classes, which lowers their F1. The three classes with the lowest F1 and their sample counts are listed, and with a confusion matrix, the most confused pairs and the classes predicted more often than they occur.
- Detection: the AP at each IoU and the largest fall are listed, and the cause is that objects are found at IoU 0.50 but boxes are not tightly placed. When AP does not fall, no cause is given. When no AP is given between the two thresholds of the largest fall (for example only 0.50 and 0.75), the summary says so and the fall is not placed.
- Regression: RMSE² − MAE² is stated as the variance of the absolute errors. Every recorded number is read as the decimal it was written as, to 12 significant digits (digits past them are float noise), shifted by a power of ten so that none overflows, and everything below is computed exactly with fractions. The listed largest errors are sorted, and for k = 1, 2, … in order (removing more does not always leave less) RMSE − MAE is computed without the k largest. The totals of all errors, S (absolute) and Q (squared), are what every source allows together: the recorded RMSE and MAE, the optional sums `sum_abs_error` and `sum_squared_error`, and the errors themselves when every sample is listed, which makes them a single point. A recorded RMSE, MAE or quantile is taken as accurate to half a unit in its own last significant digit (trailing zeros are not significant) or to the floating-point error of the arithmetic that produced it, whichever is larger: 10⁻⁹ of the value, or 10⁻⁵ when the evidence as a whole cannot hold at 10⁻⁹ (as when it was computed in float32). Which applies follows from the whole record, never from whether one number happens to fit a float32, so a change of units by a power of ten does not change a verdict. The sums are sums by definition and carry only floating-point error: that of the record, or, unless `sum_precision` is `float64`, what adding `count` values one by one in float32 can lose, count × 2⁻²⁴ / (1 − count × 2⁻²⁴) of the sum, if that is larger. A recorded zero has no digits, so it is taken as rounded like the coarsest nonzero value of its group (RMSE and MAE, or the quantiles), and with none it is bounded only by the other values; when every recorded value is 0 and no sum or listed error bounds the errors, no cause is given (`insufficient_evidence`). Listed errors are exact. The errors not listed are bounded rank by rank: the quantiles (each rounded in its own last digit) give how many lie at or above and at or below each, none is above the smallest listed error, and each listed error must fit its own rank; the largest listed error must be `max`. For a sum s of those errors, their squared sum lies between what spreading s as evenly as the bounds allow gives and what filling the largest ranks first gives. The totals that meet all of this form a region; with none, the status is `inconsistent_evidence`. Whether removing the k largest leaves at most half the gap (the halving count k* is the first k that does) falls as S rises and rises as Q rises, so its extremes over the region lie on the region's lower and upper edges, made of curves along which a few errors vary together. Each is searched exactly: a point that decides is computed in fractions, and a stretch is ruled out with rational bounds on its square roots. k* is settled when every total in the region gives the same count; when the region allows several, or the search (400 steps a stretch) ends before it can tell, the status is `insufficient_evidence` and the report asks for the sums (or every error, for 20 samples or fewer). What the region does not fix, such as the gap left for each k, the variance and the share of the squared error, is shown as a range that holds every value the region allows: where an edge is sampled, the bound between two samples is taken at the corner of their box. Its p-value is (1 + #{K_b ≤ k*}) / (B + 1) over B = 1,000 samples of the same size of independent zero-mean normal errors with equal variance (fixed seed; above 500 samples, drawn at 500 and compared as a share of the sample), ties included. `cause_status` is `supported` when p ≤ 0.05, `not_supported` above it, `insufficient_evidence` when no listed count halves the gap or the count is not settled, and `inconsistent_evidence` when no totals fit. When 0.05 lies within 2.576 simulation standard errors of p, the evidence says so and the verdict is kept. The next steps follow the status: nothing more for `not_supported`, which like `supported` counts as diagnosed whether or not the gap is observed; the sums or more listed errors (up to 20, nothing once 20 are listed) for `insufficient_evidence`; and the metrics' source for `inconsistent_evidence`. The cause, that the error is concentrated in a few samples, is given only for an observed gap that is `supported`; it states the concentration, not what causes it, and the evidence names the normal assumption. Listing more errors only narrows the totals that fit, so it does not change a k* already found. Quantiles alone give no cause. When the sums or every error are given and agree with the record, `relation_gap` is judged on the RMSE − MAE they allow, searched like the halving count: above it or not at every total that fits; when the totals fall on both sides, the rule is `not_applied` with that reason, since the recorded values are coarser, and asks for `sum_precision: float64` (when the sums were accumulated in float64) or every error. When the sums or every error do not agree with the recorded RMSE and MAE (for example when only the RMSE was accumulated in float32), they are judged alone: if the answer differs from the recorded values', neither is chosen, the rule is `not_applied`, and it asks for RMSE, MAE and evidence from the same evaluation computed in float64 (MUST); if it is the same, the verdict is given with `inconsistent_evidence` as its cause status. Sums that no errors can have are not used. The fact states both; recorded values are compared with `relation_gap`, `train_val_gap` and `degradation_tolerance` as the decimals they were written as, so 0.1 − 0.01 equals 0.09.

**Report.** An evaluation record lists its kinds of evidence under `evidence`, and a diagnostic result carries `evidence` (the summary) and `cause` (from 0.10.0; `null` for the other rules and without evidence). A `metric_relation` with a cause raises its metric's support level to `diagnose`, and the observation carries the cause. An observed gap without a cause names the evidence as the input for the next level. `record_evaluation.py --evidence FILE` checks an evidence JSON by the same rules and attaches it to the record.

---

## 11. Report

### 11.1 Formats

| Output | Description |
|---|---|
| JSON report | Structured results validated against a JSON Schema. Printed with `--json` or saved with `--output`; never written into the project automatically. |
| Markdown | Summary report for the Claude Code chat: a general diagnosis shows it as printed (sections without results may be left out), and a specific question shows the parts the answer rests on |

Where a number is shown beside the limit it was compared with, the shown digits MUST lead to the same verdict: digits are added until they do, so a gap called beyond its limit is never printed as smaller than it, nor a gap above `relation_gap` as 0. The gap and limit in the JSON follow the same rule: 4 decimals of a percentage point, and more when rounding would change the verdict or make a nonzero gap 0.

### 11.2 Structure

1. **System Profile** — specifications and sources for each device role
2. **Metrics** — value, status, comparability, source
3. **Evaluations** — each `evaluations.json` record's values, sources, support levels, and baseline comparisons (v0.3, [10.7](#107-evaluationsjson-input-and-the-execution-boundary))
4. **Training Progress** — the first-epoch-to-best-epoch bar, or the inputs needed to draw it (v0.3, [9.2](#92-training-bar))
5. **Saturation Bar** — the saturation bar and the effect of more data, or the inputs needed to draw it (v0.4, [9.3](#93-saturation-bar-v04), [9.4](#94-effect-of-more-data-v04))
6. **Environment Best** — the setups checked against the deployment device's constraints, and the rankings (v0.5, [9.9](#99-best-result-for-this-environment-v05))
7. **Data Profile** — split composition, class distribution, leakage check results
8. **Training** — convergence judgment
9. **Data Saturation** — $D^*$, the fitted curve, and the holdout, only with `scaling_runs.yaml` ([8.6](#86-output))
10. **Observations** — written in the order: observed facts → possible causes → how to verify. No expected effect is given
11. **Not Computed** — `UNKNOWN` items and the inputs required to compute them
12. **Notes** — the notes required by [6.5](#65-metric-summary)

---

## 12. Acceptance Criteria

### 12.1 v0.1

| Category | Criterion |
|---|---|
| Normal operation | For a valid YOLO project fixture, output passes schema validation and every value has `provenance`. |
| Refusal | Returns the correct `UNKNOWN` and reason for each of the following fixtures: missing, column-deficient, or corrupted `results.csv`; corrupted `data.yaml`; nonexistent data paths; no GPU or GPU query unavailable; benchmark with mismatched conditions; log lacking the primary metric column (verifying that the secondary metric is not substituted) |
| Leakage checks | Reports `ERROR` for a fixture containing duplicate images across splits. |
| Determinism | Two runs on the same input produce identical output, excluding timestamps. |
| Security | For a fixture containing `.env`, its values do not appear in output or logs, and no subprocess outside the allowlist is invoked. |
| Coverage | Test coverage of at least 80% |

### 12.2 v0.2

| Category | Criterion |
|---|---|
| Prediction accuracy | Exclude the largest data scale from the fit and report the error between predicted and measured values. At least `min_sizes` scales must remain after exclusion, so the default policy requires at least `min_sizes` + 1 (= 5) scales. |
| Interval reliability | Report the fraction of measured values that fall within the prediction interval (coverage). |
| Empirical validation | Validate on a reference project with at least 5 data scales (e.g. 20 / 40 / 60 / 80 / 100%) × at least 2 seeds. |

**Empirical result (2026-12-05).** The 5,011 training images of PASCAL VOC2007 trainval were subset to 20 / 40 / 60 / 80 / 100% and trained with seeds 0 and 1 against a fixed 1,000-image validation set (10 runs; pretrained yolo11n, 30 epochs, imgsz 320, batch 16, Ultralytics 8.4.226, MPS).

| Item | Seed 0 (5 runs) | Seeds 0 and 1 (10 runs) |
|---|---|---|
| D* of the curve (90% interval) | 6,507 images (3,501–49,653) | 5,228 images (3,120–25,302) |
| A∞ (`box_map50_95`) | 55.3% (53.2–63.1%) | 54.8% (53.0–60.8%) |
| Error predicting 5,011 images with it held out | +0.42pp | +0.35pp (predicted 52.71%, measured mean 52.36%) |
| 90% prediction interval coverage | 1/1 | 2/2 |

The table gives the values by the current method. Those that changed with the method after the first measurement are listed in real-cases.md, "Changes made from these results".

Limits: in 6 of the 10 runs the best epoch was the last, and by the convergence verdict ([6.6](#66-training-convergence)) none of the 10 had converged (the report flags this). Whether longer training raises their accuracy can differ by scale: on the 1,002 images the best of 60 epochs is 2.2pp below that of 30 (real-cases.md section 20). This is one dataset and one held-out scale; it does not establish accuracy in general. It is also one pair of seeds: the same setup with ten seeds on CUDA gives an estimate for 19 of 45 seed pairs, A∞ from 54.2% to 66.2% among them, and 64.6% (57.5–84.2%) with all ten, above this pair's interval; of the four one-seed holdouts that fitted on real runs, three missed. A corrected prediction interval, fixed before those runs, could not be checked on them and was not adopted (real-cases.md section 14). Ten more seeds put D* at 11,751 images against 65,713 for the first ten, and two-seed D* ranges from 2,416 to 43,247; showing D* only where its interval lies in the supported range was not adopted, because two-seed intervals inside the range exclude both values. On these five scales the fitted D* is not determined (real-cases.md section 15), so D* is read from the measured doubling gain instead ([8.7](#87-d-from-the-measured-doubling-gain)); this seed pair and the ten seeds all give D* > 2,004 (real-cases.md section 16).

### 12.3 v0.3

**Completion criterion: classification and regression evaluation results can be read without YOLO files and compared with baselines.**

| Category | Criterion |
|---|---|
| Input without an adapter | A classification example (`top1_accuracy`) and a regression example (`rmse`) with only `evaluations.json` and no YOLO files each produce a report that passes schema validation and shows each record's values and sources. |
| Baseline comparison | A baseline matching every comparability condition ([10.4](#104-metric-definitions-and-units)) gives `SAME_CONDITIONS` and a gap in the metric's unit; if any condition differs or cannot be checked, the result is `PARTIAL` or `NOT_COMPARABLE` with a reason and no gap. |
| Direction | In an `rmse` baseline comparison the gap is `current − baseline`, and a lower value is labeled an improvement. |
| Units | A value declared on a 0–100 scale is converted to [0, 1] with the original value and scale preserved. A ratio metric outside [0, 1] without a declared scale is refused, not converted. |
| Evaluators | Values with the same `metric_id` but different evaluator packages are `NOT_COMPARABLE`. |
| Evaluation points | Records in `iteration` units are not read as epochs, and input that merges metrics from different points into one record is refused. |
| Re-validation | Adding a re-validation record leaves the existing training run record and its `split_hash` unchanged. |
| Existing behavior | For a YOLO project without `evaluations.json`, the report matches the golden reports except for the added `evaluations` section. |
| Training bar | For a valid fixture, the first-epoch value, best-epoch value, and gain match `results.csv`. If the primary metric is `UNKNOWN` or an accuracy value is outside [0, 1], no bar is drawn and the reason is shown. |
| Start label | The report never labels the first-epoch value as performance before training. |
| Multiple OSes | CI passes on Linux, macOS, and Windows, and golden reports exist for each OS and for a device without a GPU. |
| Device independence | Analyzing the same project with different analysis host fixtures gives the same results apart from device details. |
| Security | In addition to the v0.1 criteria, an `evaluations.json` that exceeds the size or depth limits or points outside the project is refused without exposing input values, and no executable inside the project or the current directory runs as an allowlisted command. |
| Compatibility | 0.2.0 reports validate against the 0.3.0 schema. |
| Coverage | Test coverage of 80% or more |

### 12.4 v0.4

| Category | Criterion |
|---|---|
| Saturation bar | For runs generated from known $a$, $b$, and $A_\infty$, $A(D_{now})$, $A(D^*)$, and the accuracy gap match the analytic values within tolerance. The accuracy gap keeps its sign even when $D_{now} \ge D^*$ (for example $D^*$ = 5,000 images, $D_{now}$ = 6,000 images, $A(D^*)$ = 52%, observed 40% → +12.0pp). An observed value below the curve prediction's interval records `below_scaling_curve`. |
| Current position | A run whose training-condition hash, `split_hash`, or evaluator version differs from the saturation runs gets no observed value, and the reason is recorded. |
| Effect of more data | The report holds neither a doubling gain nor a number of images for the target predicted from the curve. |
| Measured D* | With at least 2 runs at both scales, a doubling-gain interval above $\epsilon$ gives `> D_h`, below it `< D_max`; an interval containing $\epsilon$, or one run at a scale, gives `UNKNOWN` (`undetermined_d_star`); D* is judged when the curve is `unstable_fit`. The interval is the wider of those from the pooled spread and from the two scales' own, with different numbers of runs never narrower than Welch's, and when pairs of scales contradict each other neither $D^*$ nor the saturation bar is given. When more than half of the runs at a compared scale peak early, `< D_max` becomes `UNKNOWN`; `> D_h`, and exactly half of the runs, change nothing. |
| Target wording | Targets below the lower bound, inside, and above the upper bound of the $A_\infty$ interval are each shown distinctly, and no wording asserts that a target cannot be reached. A target a run has already reached is said to be reached, without mention of adding data. |
| Decline detection | A fixture whose performance drops by more than the limit at a repeated middle scale returns `UNKNOWN (non_monotonic_scaling)` and `data_scale_decline`. Within the limit it returns `data_scale_drop_within_spread`, and at a scale with a single run `data_scale_drop_unjudged`; neither withholds $D^*$. Variation within `decline_tolerance` is not shown. |
| Labels | The report contains no ratios, never calls saturation performance maximum performance, and never merges the data-size status and the accuracy gap into one value or a full bar. |
| Device independence | Analyzing the same runs with different analysis host fixtures gives the same saturation bar. |
| Compatibility | Saturation estimates for existing inputs without a `decline` or `not_judged` drop match v0.2. |
| Coverage | Test coverage of 80% or more |

### 12.5 v0.5

| Category | Criterion |
|---|---|
| Constraint checks | Only values measured on the deployment device are used. Measurements on another device, or none, are `unmeasured` and are left out of the ranking. So is a quality metric measured on another split, `split_hash`, evaluator, or classes. A value equal to the limit passes, whichever of fraction or percent each is written in. When the values held against one limit were measured in different ways between setups (with or without pre- and post-processing, or a scoring condition the metric requires), both rankings are `UNKNOWN` with the reason. They are given, and the difference is named, when only the former differs and every setup is known to pass or fail as it does had all been measured in one way. They are also given, and it is named, when the benchmark tools differ. |
| Measured accuracy ranking | Only setups that pass every constraint are listed by accuracy, with the difference from the best in the metric's unit. For lower-is-better metrics such as `rmse`, the lowest value is best. A setup within the seed spread of the best makes the order reported as not established, and a missing `seed_sd` makes it reported as not checked against seed noise, and a missing `seed_sd_runs` as taking `seed_sd` as exact. |
| Comparability | If any candidate's evaluator version, `split_hash`, box type, evaluated classes or a scoring condition the metric requires differ, or `unnamed_classes` shows that they left or may have left other images out ([6.3](#63-comparability-conditions)), the measured accuracy ranking is `UNKNOWN` with the reason. When a condition the metric does not require differs, the ranking is given and names it. |
| Saturation ranking | The $A(D^*)$ ranking appears only when every candidate has a saturation estimate. A candidate whose interval overlaps the best one's makes the order reported as not established. If any estimate is missing or was read on another metric than `accuracy_metric`, its runs have another input size or other evaluated classes than the accuracy record, or its pairs of scales contradict each other, the ranking is `UNKNOWN` with the reason. |
| Separation | The measured accuracy ranking and the saturation ranking are never merged into one ranking or score. |
| Wording | The report uses no wording that covers unmeasured setups, other than "best among measured setups". |
| Compatibility | Without `deployment`, the report equals v0.4 apart from the new section, and reports at 0.4.0 or earlier validate against the new schema. |
| Security | A `scaling_runs` path outside the project is rejected without echoing the input. |
| Coverage | Test coverage of at least 80% |

### 12.6 Real Cases

The diagnostic rules, the leakage and comparison checks, and the saturation estimate were checked on real training runs (2026-12-08; degradation at the end of training, train-split evaluations, and class breakdowns on 2026-12-09). Details are in [docs/validation/real-cases.md](validation/real-cases.md), and `tests/test_real_cases.py` keeps the results from changing unnoticed.

| Category | Cases | Result |
|---|---|---|
| Implementation | 9 published model zoo logs (4 Detectron2, 5 MMDetection), 10 VOC runs | The final value (9/9), `performance_degradation` and `still_improving` (18/18), and `training_convergence` (10/10) equal an independent implementation of the rules |
| Against later evaluations | The 19 series above, cut after every evaluation and judged by the product's functions (the independent implementation agreed at every cut), with each verdict compared with the rest of the real log | 309 true positives, 8 false positives, 2 misses (before a learning-rate step). Always answering "still improving" would be right at 311 of 319, and the rule caught none of the 8 cuts whose next window did not improve, so its verdict alone does not decide whether to stop or continue training. All 181 drops of more than 1pp before the end of training later recovered |
| Partial IoU evidence | The last AP50 and AP75 of the 9 logs as `ap_by_iou` | All 9 agree with the recorded metrics and give a cause, without placing the fall, since no AP lies between the two thresholds. AP50 from another run gives no cause |
| Stalls and degradation at the end of training | 4 runs of 100 epochs on 200 VOC images (best epoch 1–3) | 200 of the 320 cuts on the plateau are called converged, and 120 still improving because of epoch-to-epoch noise (509 of all 639 cuts right). All 4 end 6.4–29.0pp below their best |
| Train-split evaluations and class breakdowns | 102 records: 44 checkpoints of those runs and 7 of a VOC crop classifier (from scratch, 60 epochs), each on train and val | `train_val_gap` gives one result per checkpoint; the gap widens from 8–13pp at epoch 1 to 64–83pp at the last, and 19.4pp for the classifier. Confusion-matrix evidence explains the 74.6% top-1 vs 65.4% macro-F1 gap by class imbalance (support-weighted F1 74.1%) |
| Leakage and comparison | A VOC subset with 5 val duplicates injected | `exact_duplicate` with 5 groups; after removal none, with `validation_split_changed`; a baseline from another evaluator version is `PARTIAL` |
| Reading YOLO datasets | 300 random datasets (links, lists, `validation`, `nc`, `../` paths, repeated and invalid labels) | Images, labels, empty labels, invalid labels and instances per class equal what Ultralytics 8.4.226 read in all 300 (real-cases.md section 24) |
| Images left out of training | 72,000 random label files (boxes, polygons, keypoints, edge and invalid values) | The images left out equal those of Ultralytics 8.4.226's label check in all 72,000. For other releases only the boundaries were read from the published sources (real-cases.md section 34) |
| Saturation | 10 VOC runs | Holdout error +0.35pp, inside the 90% interval (as in [12.2](#122-v02)) |
| Saturation, yolo11s | 10 VOC runs | No curve (`unstable_fit`): the smallest scale peaks at epoch 1, likely near the pretrained start. The measured D* is > 2,004 (real-cases.md sections 8 and 16) |
| Saturation, yolov8n | 10 VOC runs | No curve (`unstable_fit`): the gain per doubling does not shrink. The measured D* is > 2,004 (real-cases.md sections 8 and 16) |
| Saturation, ten seeds | 50 VOC runs on CUDA | An estimate for 3 of 10 single seeds and 19 of 45 pairs (A∞ 54.2–66.2%); 64.6% with all ten; a corrected interval was not adopted (real-cases.md section 14) |
| D* across seeds | 50 more VOC runs on CUDA | D* 11,751 for seeds 10–19 against 65,713 for 0–9; two-seed D* 2,416–43,247; showing D* only inside the supported range was not adopted (real-cases.md section 15) |
| D* from the measured doubling gain | 50 african-wildlife yolo11n runs (64–1,027 images, ten seeds, CUDA) | Ten seeds: 4.30pp per doubling (3.26–5.34), D* > 513; 36 of 45 seed pairs say the same, 9 say nothing, none the opposite. The expectations fixed before training were for the rule with the spread of the two scales only, which gave 3.85–4.76pp and all 45. The report that showed the fitted D* gave none for 22 pairs and, for 3, points below the ten-seed interval (2,943–4,059) (real-cases.md sections 16 and 18) |
| D* < D_max | 50 african-wildlife yolo11n runs with only the Detect head training (`freeze=23`, seeds 10–19) | At $\epsilon$ 3pp and 2pp the ten seeds say `< 513`, 30 and 14 seed pairs say the same, none the opposite; the held-out 513→1,027 gain is 1.60pp (1.22–1.99). At the default 1pp one seed pair wrongly says `< 513`. These are the figures of the rule with the spread of the two scales only; by the current rule 20 and 4 seed pairs say it, and none says anything at 1pp. Expectations fixed before training (real-cases.md sections 17 and 18) |
| Spread over every repeated scale | 100 african-wildlife yolo11n runs (`freeze=22` seeds 10–19, `freeze=23` seeds 20–29) | 6 wrong statements (9 before) and 3,739 statements (85.8% of before). Every wrong one is `< 513` at $\epsilon$ 1.5pp, where the gain grew over the next doubling. Expectations fixed before training. The wider interval now used makes 3 wrong statements and 3,598 statements (82.5%); that comparison was not fixed in advance (real-cases.md section 18) |
| Image draw and the growing gain | 300 african-wildlife yolo11n runs (`freeze=23`, seeds 100–159) | The gain per doubling grows by 0.48pp (0.27 to 0.70) on the shared draw and by −0.26pp (−0.50 to −0.01) with a new draw per seed; difference 0.74pp (0.43 to 1.05). The draw is a cause, so repeats should change the images too. Criteria fixed before training (real-cases.md section 19) |
| Run-to-run noise | 10 seeds each of a VOC and a KITTI setup | Best mAP50-95 standard deviation 0.73pp (VOC, 1,002 images) and 0.36pp (KITTI); one seed repeated on the same device gives the same run; the VOC setup on CUDA gives 0.67pp and a mean 0.28pp higher, within the seed noise, and the same seed alike runs (correlation 0.76); a seed-to-seed gap is reported as `SAME_CONDITIONS`, so a baseline can state `seed_sd` (real-cases.md section 13) |
| `seed_sd` from a few runs | 30 setups whose runs differ only in seed, 692 recorded runs (yolo11n, three datasets) | The seed alone exceeds the limit with multiplier 2 in 29.6, 18.8 and 12.2% of cases with 2, 3 and 5 runs, as computed for normal noise: not usable. 8 runs give 8.9%, usable; 6 and 10 are undetermined, so no smallest number was shown. With the t multiplier it is 5.0 to 6.0%. `seed_sd_runs` was added for this (real-cases.md section 26) |
| A decline from the seed alone | 49 setups, 1,436 recorded runs (yolo11n, three datasets); runs of one setup dealt to made-up scales | A decline is called where there is none in 73.0% (four scales) and 83.9% (five) of groups with one run per scale, and in 19.4 and 24.3% with two: too often. With three it is 7.7% with four scales, acceptable, and 10.0% with five, undetermined. These are values of the earlier rule (the larger of 0.5pp and twice the standard deviation). A drop at a scale with a single run is therefore not judged. Criteria fixed before counting (real-cases.md section 27) |
| The decline limit for repeated scales | 550 yolo11n runs (64 to 1,027 images of african-wildlife, VOC2007 and KITTI, 30 to 48 seeds, a new draw per seed) | Holds. A decline is called where there is none in 2.6 to 3.1% of groups with 2, 3 or 5 runs per scale (earlier rule: 3.3 to 27.0%), and in 3.0 to 3.4% when some scales are run once (80.6 to 90.4%). A 3pp drop is found in 88% (four scales) and 76% (five) of groups with 3 runs per scale, but only in 47 and 43% with 2. Criteria fixed before training (real-cases.md section 28) |
| Different numbers of runs per scale | Simulated normal runs (20,000 draws per design; 2 to 10 runs per scale, spreads up to tenfold apart) and the recorded VOC runs | Fails for the earlier rules. The 90% interval of the gain held the true gain in as few as 39.4% of draws when the two scales had different numbers of runs, and a decline was called where there is none in up to 20.6%. With Welch's interval as the lower limit it is at least 89.2%, and at most 5.4%. With equal numbers the earlier rule is kept: there Welch's would withhold a third of the statements from two runs per scale. Criteria fixed after a first simulation, before these counts (real-cases.md section 32) |
| Scales whose runs peak early, and D* | 288 runs (yolo11n on 32 to 1,027 images, yolo11s on 125 to 4,008, VOC2007 and 2012, 24 seeds, a new draw per seed) | Fails. Leaving such scales out of $D^*$ removes every wrong `< N` (up to 49% of groups with yolo11n, 19% with yolo11s) but loses up to 19 points of right `> N` with yolo11s, over the 5 allowed. Criteria fixed before training. Withholding only `< N` was adopted instead: no wrong statement and no right one lost, but chosen after seeing the result (real-cases.md section 29) |
| `< D_max` with every layer trained | 162 runs, 36 of them a pilot (VOC2007 and 2012, SGD at a low learning rate; the main runs are yolo11s on 626 to 10,022 images, 24 seeds, a new draw per seed) | Cannot be tested. The setup picked for its small gain (0.39pp in the pilot) went from 0.82pp per doubling back up to 1.26 and 1.34pp, so `< 5,011` was not said, and would have been wrong. How many right `< D_max` the early-peak rule withholds could not be judged either. Criteria fixed before training (real-cases.md section 30) |
| The convergence verdict and longer schedules | 96 yolo11n runs (1,027 african-wildlife and 1,002 VOC images; 30, 60, 120 and 240 epochs; 12 seeds) | On the four steps where twice the epochs did not gain more than 1pp, 44 of 48 runs are not met. On VOC from 30 to 60 epochs all 12 are, and accuracy falls by 2.24pp (1.77 to 2.70). No step clearly gained more than 1pp, so a met verdict was not tested. Criteria fixed before training (real-cases.md section 20) |
| A met verdict and longer schedules | 54 yolo11n runs (1,027 african-wildlife and 1,002 VOC images; SGD at `lr0` 0.0001, 0.0003 and 0.001; `close_mosaic=0`; 50, 100 and 200 epochs; 3 seeds) | A pilot looking for a counterexample. None of the 12 steps was met and gained at least 1.5pp from twice the epochs, so no validation followed. This is not evidence that a met verdict rules out a gain: two steps at `lr0` 0.0001 gained about 1pp although all three shorter runs were met (not fixed in advance). Criteria fixed before training (real-cases.md section 31) |
| Gains after a met verdict | 96 yolo11n runs (the two setups that gained about 1pp in that pilot, `lr0` 0.0001, 24 new seeds) | Confirmed. With twice the epochs, met runs gained 0.73pp on average on african-wildlife from 100 to 200 epochs (95% interval 0.62 to 0.84, 24 runs) and 1.14pp on VOC from 50 to 100 (0.85 to 1.43, 13 runs), above the 0.5pp fixed in advance. The setups were picked for their gain, so how often this happens is not known. Criteria fixed before training (real-cases.md section 33) |
| Schedule length and D* | 384 yolo11n runs (african-wildlife 256–1,027 images, 48 seeds; VOC 1,002 and 2,004, 24 seeds; 30 and 60 epochs, a new draw per seed) | Undetermined. The gain per doubling changes by −0.14pp (−0.44 to 0.16) on african-wildlife, within the ±0.5pp fixed in advance, and by +0.18pp (−0.17 to 0.52) on VOC, just outside it. At the default $\epsilon$ the statement is the same at both lengths. Criteria fixed before training (real-cases.md section 21) |
| D* < D_max at the default $\epsilon$ | 96 VOC2007+2012 yolo11n runs with only the Detect head training (`freeze=23`; 1,252 to 10,022 images, seeds 510–533, a new draw per seed) | Up to 5,011 images the 24 seeds say `< 5,011` at 1pp, and the held-out 5,011→10,022 gain is 0.53pp (0.46 to 0.60), so the statement holds. Of 26 groups of two to four seeds, 22 say nothing. The rule was applied directly to three scales; the report needs four by default. Criteria fixed before training (real-cases.md section 22) |
| Wider interval | 240 VOC2007+2012 yolo11n runs of ordinary training (626 to 10,022 images, seeds 600–647, a new draw per seed) | Validity holds: the interval misses the gain of all seeds in 2.5% (0.6 to 4.4) of groups of two seeds and 2.4% (0.5 to 4.3) of groups of three. Cost: 84.6% (79.0 to 90.1) as many statements as with the spread of the two scales only for two seeds, undetermined, and 91.4% (87.5 to 95.3) for three, acceptable (limit 85%). The two-scale interval was not shown to miss more than 10% either, so this is no evidence that the wider one was needed. Criteria fixed before training (real-cases.md section 23). Not among the criteria: the gain per doubling grew by 0.35pp (0.18 to 0.51) even with a new draw per seed, and the saturation curve is `unstable_fit` for every separate group and for all seeds |
| Saturation, KITTI | 10 yolo11n runs (1,197–5,985 images) | No curve (`unstable_fit`): each doubling of the data adds as much as the last, so no ceiling fits; expectations fixed before training. The measured D* is > 2,394 (real-cases.md sections 12 and 16) |

The rules changed because of these results, and why, are recorded under "Changes made from these results" in [real-cases.md](validation/real-cases.md), and what was not shown under "What this does not show". This document holds only the current requirements and, in section 12, a summary of their validation. The summary gives values by the current rules, and a value kept from an earlier rule MUST be marked as such. When a new experiment changes a rule, the requirement, this summary, and the case record MUST be updated together.

The limits that matter when reading a report:

- The convergence verdict does not tell a stall from slow improvement (real-cases.md sections 2 and 9), nor whether a longer schedule is better: a not-met verdict does not say that it is (section 20), and a met one does not say that it is not (section 33).
- `overfitting_suspected` reads losses, not train-split accuracy, and is shown on VOC only. For yolo11s the evidence on false alarms is one recovery episode (section 7).
- The regression cause is judged against independent zero-mean normal errors with equal variance, and is shown only on simulations and linear-regression records (section 5).
- The COCO checks find byte-identical duplicates only. Annotations over 512 MiB or without `file_name`, such as LVIS, are refused (section 6).
- The holdout of the saturation curve is checked on one dataset and one model (VOC, yolo11n). On yolo11s, yolov8n, and KITTI no curve is fitted (sections 8 and 12). In ordinary training on VOC2007 and VOC2012 about 5% of groups of two or three seeds get a curve, and every one of those predicted a smaller gain from the next doubling than was measured (section 25). What was validated for $D^*$ is in [8.7](#87-d-from-the-measured-doubling-gain).
- The comparison with a baseline does not check the other validation settings of args.yaml: `conf`, `iou`, `max_det` and `agnostic_nms`, which Ultralytics also uses when it validates during training. A run that changed them can be `SAME_CONDITIONS` with a baseline that did not.

### 12.7 From Installation to Report

What users install must run on its bundled examples, with no project of their own. The procedure and records are in [docs/validation/install.md](validation/install.md).

- The plugin ships six runnable examples: `ultralytics`, `detectron2`, and `mmdetection`, made from real logs, and `classification`, `regression`, and `deployment`, with `evaluations.json` only.
- `scripts/check_install.py` runs an installed skill (or the repository's) on a copy of each example with the command SKILL.md uses. It requires exit 0, a schema-valid report, the expected framework, a measured `box_map50_95` for the log examples, evaluation records, and unchanged files.
- The CI `install` job runs this check on Linux, macOS, and Windows with Python 3.10 and 3.13, after installing only `scripts/requirements.txt`, on a copy laid out as the plugin cache holds it.
- v0.10.0 installed from the marketplace was checked on macOS (Apple M3) with an empty config directory and a new virtual environment (2026-12-08). With no NVIDIA GPU, the GPU metrics are `UNKNOWN` with the reason.

- On a real NVIDIA device (Ubuntu 22.04, RTX 5060 Ti, 2026-12-08), idle and under training load, the device details, `gpu_memory_used`, and `gpu_compute_activity` matched `nvidia-smi` read at the same time.

That check found a defect that appears only where `nvidia-smi` answers. `--gpu-interval 0` is accepted, but the schema took only intervals greater than 0, so the report failed schema validation (exit 3). The schema now accepts an interval of 0. After the fix, `check_install.py` passed on all six examples on the same host. Limit: no NVIDIA device on Windows has been checked.

### 12.8 Projects We Did Not Make

On public projects made without the tool in mind, answers found first from their files are compared with the report. How projects are chosen, what counts as a fault, and when the check passes were fixed before any project was searched for, in [docs/validation/external-projects.md](validation/external-projects.md). A pilot of 10 (2027-01-02) found one P1 and four P2 faults, which are fixed. The 20 held-out projects that decide the result did not pass (2027-01-02): all 550 accuracies read were right, but two P1 faults were found in which run is shown. They and two P2 faults are fixed, and 12 new projects with several runs each then passed without a P1 (2027-01-02).

---

## 13. Open Questions

| Item | Status |
|---|---|
| Primary accuracy metric | **Decided**: `box_map50_95` (secondary `box_map50`) |
| Empirical tuning of convergence defaults (`window`, `delta`) | Open. A not-met verdict does not say whether a longer schedule is better (real-cases.md section 20), and a met one does not rule out a gain (section 33); a new rule would need its own validation runs |
| Detailed `inspector.yaml` schema | **Decided**: [`schemas/inspector-config.schema.json`](../skills/performance-is-errthing/assets/schemas/inspector-config.schema.json) |
| Minimum Python version and dependencies | **Decided**: Python ≥ 3.10. Required: PyYAML, jsonschema ≥ 4.18. The v0.2 saturation fit uses only the standard library (no NumPy or SciPy) |
| License | **Decided**: MIT |
| Cost metrics (cost per request or sample, and how it is computed) | Open. Outside v0.3 scope |
| Text generation and external API models | Open. Outside v0.3 scope |
| Input format for the general evaluation input | **Decided**: JSON (`evaluations.json`), to match what frameworks export and avoid YAML alias handling |
| User-defined metric IDs for the general evaluation input | **Decided**: `custom.` prefix, all definition fields required ([10.4](#104-metric-definitions-and-units)) |
| Bar labels | **Decided**: the saturation bar fills the 0–100% axis up to the observed value, with $A(D^*)$ and $A_\infty$ as marks; the data-size status and the accuracy gap are shown separately ([9.3](#93-saturation-bar-v04)) |
| Validation of the `< D_max` statement at the default $\epsilon$ | Partly checked. It held in one setup with only the Detect head training (real-cases.md section 22). Ordinary training needs data whose gain per doubling is below 1pp; on VOC it was still 2.98pp by 10,022 images (section 23), and a setup picked for its small gain grew back to 1.34pp, so it could not test the statement (section 30). Data known to be saturated are needed ([8.7](#87-d-from-the-measured-doubling-gain)) |
| Validation of the wider-interval rule | Partly checked. It passed on validity on new runs with the criteria fixed in advance (real-cases.md section 23). Its cost with two seeds is undetermined, and it was not checked on real runs whose small scales vary less than the top two ([8.7](#87-d-from-the-measured-doubling-gain)) |
| Showing the curve's doubling effect | **Decided**: not shown (2026-12-28). Fitted up to 5,011 images and compared with 10,022, the intervals of all 61 groups of two seeds and 45 of three that got a curve missed the measured 2.98pp, but the criteria needed 100 groups of each size, so the outcome is not checkable (real-cases.md section 25). So this is a product decision, not an outcome of the criteria. The measured gain (`doubling_gain`) stays in the report ([9.4](#94-effect-of-more-data-v04)) |
| Showing the images a target needs | **Decided**: not shown (2026-12-28). On the same runs one of the 52 groups that got a range of images held the actual number (real-cases.md section 25). This is one dataset and one model, and no criterion was fixed for it, so it is a product decision. The target's relation to the interval of $A_\infty$ stays ([9.4](#94-effect-of-more-data-v04)) |
| How often a saturation curve can be given | Open. Of 7 recorded sets of ordinary training on at least 4 scales, 4 have no curve even with all seeds (`unstable_fit`), so the saturation bar, $A_\infty$ and the holdout prediction are missing (real-cases.md section 23). No target share is set ([8.5](#85-refusal-conditions)) |
| Empirical tuning of the `decline_tolerance` default | Open. 0.005 in v0.4. For repeated scales the limit from the spread is usually larger, so this value rarely decides (real-cases.md section 28) ([9.5](#95-decline-detection-v04)) |
| Ranking basis for the environment best | **Decided**: rank by measured accuracy by default, and show a separate saturation-point ranking only when every candidate has a saturation estimate. The two are never merged ([9.9.3](#993-ranking)) |
| Input location for the environment best | **Decided**: the `deployment` section of `evaluations.json`. Setup accuracy and deployment-device measurements are evaluation records ([9.9.1](#991-input)) |
| HTML report | Open. It can be added later on top of the JSON report's `progress` section |

---

## 14. References

- Ultralytics. *YOLO Performance Metrics*. https://docs.ultralytics.com/guides/yolo-performance-metrics/
- NVIDIA. *nvidia-smi Documentation*. https://docs.nvidia.com/deploy/nvidia-smi/index.html
- Mahmood, R. et al. *How Much More Data Do I Need? Estimating Requirements for Downstream Tasks*. CVPR 2022.
- Anthropic. *Claude Code — Agent Skills*. https://code.claude.com/docs/en/skills
- Bradner, S. *RFC 2119: Key words for use in RFCs to Indicate Requirement Levels*. https://www.rfc-editor.org/rfc/rfc2119
- Detectron2. *COCOEvaluator* (reports AP on a 0–100 scale). https://github.com/facebookresearch/detectron2/blob/main/detectron2/evaluation/coco_evaluation.py
- MMDetection. *CocoMetric* (reports metrics on a 0–1 scale). https://github.com/open-mmlab/mmdetection/blob/main/mmdet/evaluation/metrics/coco_metric.py
- Detectron2. *Lazy Configs*. https://detectron2.readthedocs.io/en/latest/tutorials/lazyconfigs.html
- MMEngine. *Config*. https://mmengine.readthedocs.io/en/latest/advanced_tutorials/config.html
- Nakkiran, P. et al. *Deep Double Descent: Where Bigger Models and More Data Hurt*. ICLR 2020. https://arxiv.org/abs/1912.02292
