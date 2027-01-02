# Configuration: `inspector.yaml`

Optional. Place it at the project root. Every field except `version` is optional. The full definition is [`assets/schemas/inspector-config.schema.json`](../assets/schemas/inspector-config.schema.json); unknown fields are rejected.

```yaml
version: 1

# The run to analyze. Default: the most recently modified run file in the project, unless its time is that of a copy.
# A results.csv, a Detectron2 metrics.json, an MMDetection vis_data/scalars.json,
# or the directory holding one. --run on the command line overrides it.
run: runs/detect/train3

# Default is box_map50_95. Changing it is shown in the report.
primary_metric: box_map50_95

devices:
  training_device:
    label: RTX 4090 workstation
  deployment_device:
    label: Raspberry Pi 5
    accelerator: Hailo-8L
    runtime: HailoRT

# Accuracy baselines. A gap is computed only if the evaluator version, imgsz,
# evaluation split hash, evaluated classes, and box type all match the project's.
baselines:
  - metric_id: box_map50_95
    value: 0.852            # [0, 1], not percent
    source: runs/detect/baseline/results.csv
    evaluation:
      evaluator: { package: ultralytics, version: 8.3.40 }   # exact version of three numbers (0.6 is 0.6.0); ranges are rejected
      imgsz: 640           # compared after raising both sizes to a multiple of 32, as Ultralytics does
      split_hash: "sha256:…" # data_profile.val_split_hash from the report of the baseline's evaluation set
      unnamed_classes: none  # data_profile.val_unnamed_classes from the same report
      box_type: axis_aligned # or oriented for an obb baseline; absent means axis_aligned
      # classes: [0, 2]      # only if the baseline was run with Ultralytics' classes filter; absent means every class
      # single_cls: true     # only if it was run with single_cls, which merges every class into one
    seed_sd: 0.0073          # optional: standard deviation of this metric over runs of the baseline's setup that
                             # differ only in seed, in [0, 0.7071] (less with seed_sd_runs); a gap within 2√2 × seed_sd is noted as possibly the seed
                             # (value: one run, not a mean over seeds; seed_sd: from one setup's runs on one device)
    seed_sd_runs: 5          # optional: how many runs seed_sd was estimated from, 2 to 1000; few runs widen the limit

# Validation split hash and evaluator recorded right after each training run. A hash computed later cannot prove
# which files the run was evaluated on, nor the version installed later which one it was evaluated with, so without
# this record accuracy comparisons stay PARTIAL.
training_runs:
  - results: runs/detect/train/results.csv
    split_hash: "sha256:…"   # data_profile.val_split_hash from a report generated right after training
    unnamed_classes: none    # data_profile.val_unnamed_classes from the same report
    evaluator: { package: ultralytics, version: 8.3.40 }   # framework.evaluator from the same report
    results_hash: "sha256:…" # framework.results_hash from the same report: ties the entry to this run, not only to its folder

# Current throughput measured outside this tool, and the baseline to compare with. Only the first measurement is reported.
# Keep one baseline per set of conditions: when several match, the comparison stays PARTIAL.
throughput_measurements:
  - { device: RPi 5 + Hailo-8L, fps: 25.5, imgsz: 640, precision: INT8, batch: 1, includes_pre_post: true, source: benchmarks/hailo.csv }
throughput_baselines:
  - { device: RPi 5 + Hailo-8L, fps: 30.0, imgsz: 640, precision: INT8, batch: 1, includes_pre_post: true, source: vendor datasheet }

convergence:
  min_epochs: 10
  window: 10
  delta: 0.002              # [0, 1] units

leakage:
  # First capture group = capture-session ID taken from the image filename stem.
  # A pattern set here reports overlap even when only one session is found.
  session_pattern: '^(.+?)[_-]\d+$'
```

## Getting the split hash

Run the skill with `--json` and copy `data_profile.val_split_hash` and `data_profile.val_unnamed_classes` (also shown in the Markdown Data Profile), and `framework.evaluator` and `framework.results_hash` (also in its Framework line). Record them as `split_hash`, `unnamed_classes`, `evaluator` and `results_hash` under `training_runs` right after each training run, before the dataset or the installed Ultralytics version changes. The split hash covers every validation image's path relative to the dataset root, its bytes, and its label content, so it changes whenever an image or label is added, removed, renamed, or edited. An image that a list file names more than once enters the hash that often, because it is evaluated that often. A hash recorded by 0.13.0 or earlier for such a split no longer matches; record it again only if the list has not changed since the run. The same holds for a split with spaces or byte order marks in its list or labels that make Ultralytics leave an image out.

In a project that names `coco`, the Data Profile is of those COCO files, on which no YOLO run was validated. Copy `framework.val_split_hash` and `framework.val_unnamed_classes` for the run instead (also in the Framework line). An entry with the hash of the COCO files is the record of no run, whatever its `results.csv` is called and also through a link, and the report raises `recorded_split_is_coco`. When the Framework line gives no split hash, the run's own validation split cannot be read. Once the COCO files change, a hash of theirs recorded earlier is no longer recognized: the report then raises `validation_split_changed`, since it is not that of the run's own split either.

`framework.evaluator` is the version that the project's lock files, pinned requirements, or virtual environments name now. Ultralytics writes no version into a run, so the report cannot tell which one an earlier run was trained with. Without `evaluator` under `training_runs` the version is unknown and comparisons with a baseline are `PARTIAL`, and the run is not placed on the saturation bar, also when `scaling_runs.yaml` names a version for it. For a run recorded without it, add the version only if you know it, from the history of the lock file for example; otherwise train again. Do not copy the version that is installed now.

When a validation label file holds a class id that the dataset YAML does not name, training leaves its image out of validation. The split hash is of the files alone, so `unnamed_classes` tells which label files these are: `none`, or a hash of them. A run and a baseline with different values are not compared, except with `single_cls` on both sides, since the classes a YAML names then change nothing. For the same reason an evaluation that merged its classes tells nothing of whether another one on its split left images out. Correcting the labels or naming the missing classes later does not change what a trained run was evaluated on, so keep what is recorded for it, then train again and record the new run.

Records from 0.13.0 or earlier have no `unnamed_classes`. Their split hash is still right. If the current validation labels of the analyzed run or of a scaling run hold unnamed classes, or any record of the same `split_hash` in either file recorded some, the comparison is `PARTIAL`, in `inspector.yaml` and in `evaluations.json`, until the value is added:

- The dataset YAML of that run or baseline had the class names of the current one: add `data_profile.val_unnamed_classes`. For a baseline measured with another dataset YAML, take it from a report on that YAML.
- It named every class in the validation labels: add `none`.
- Neither is known: train again, or measure the baseline again.

When the report has no `data_profile`, correct the dataset YAML path it names first. `scaling_runs.yaml` has no `unnamed_classes`: what `training_runs` records for a scaling run is used. A run without a record is refused only when its images may have been left out ([scaling_runs.yaml](#scaling_runsyaml)).

A `classes` filter counts as none when it keeps every class id in the label files of the evaluated images, whatever number of classes the dataset YAML names. That is known only while the recorded `split_hash` is that of the current validation split; otherwise a filter on one side alone leaves the comparison `PARTIAL`. Without a recorded `unnamed_classes`, which images were left out is not known either, and only a filter of every class id in the label files counts as none. The current dataset YAML cannot stand in for what the record lacks: after a run with `classes: [0, 1]` on three classes, a YAML cut to two would make the filter look like none. State the same `classes` on both sides, or none on both, to avoid it. The report keeps the filter as written under `provenance.conditions`.

### Which run an entry belongs to

An entry of `training_runs`, and one of `scaling_runs.yaml`, belongs to the run at its path. `results_hash` ties it to that run and not only to the folder: it is the hash of the run's `results.csv`, whatever its line endings are. Without it, a run trained into the folder later (`exist_ok`, or a folder of the same name after the first was deleted) is given the old record, and the report cannot tell.

- **A link such as `latest`** is moved to each new run. An entry whose path goes through one is the record of a run only when `results_hash` says that it is the same run. Once the link is moved the entry is the record of no run, so write the path of the run's own folder where you can. Without `results_hash` the report raises `recorded_run_is_linked`, and after a move with one `recorded_run_replaced`.
- **The settings of the run** are read from the `args.yaml` in the folder where its `results.csv` really is, also when the path goes through a link to the file. An `args.yaml` beside such a link may be of another run and is not read, also when the run's own folder has none.
- **Another run in the folder, or training resumed after the entry was recorded**: the hash no longer matches, and the report raises `recorded_run_replaced`. Any other entry for that path without a `results_hash` is then the record of no run either, whichever file shows it. Record the run that is there now, with its `results_hash`, from a report made right after its training. Set `results` to `null` in the entry of a run that is gone.
- **A deleted run**: set `results` to `null` in its entry, and keep the entry. It still tells whether images were left out of that split, which decides comparisons with other records of the same `split_hash`.
- **A path that names no file** raises `recorded_run_not_found`. Correct it, or set it to `null` if the run was deleted.
- **Files that disagree**: when `scaling_runs.yaml` or the `scaling_runs` of a deployment setting names another `split_hash` or `evaluator` for a run than another file does, no comparison and no curve uses its records, with or without a `results_hash`. An entry of `training_runs` then raises `recorded_run_contradicted`. Write what was recorded right after the run's training in every file. Two entries of `training_runs` that disagree on one run are a configuration error.

A scaling run whose entry is not the record of the run at its path makes the result `UNKNOWN` (`incomparable_runs`), because that run may have been evaluated on other files. So does a path at which another entry with a `results_hash` recorded another run, unless `training_runs` has the record of the one there now with the same `split_hash` and `evaluator`.

## scaling_runs.yaml

A separate file at the project root lists training runs at several data scales for the data saturation estimate (`data_sufficiency`). The normative definition is `assets/schemas/scaling-runs.schema.json`.

```yaml
version: 1
metric_id: box_map50_95      # every run is fitted on this one metric
epsilon: 0.01                # optional: gain per doubling of the data, in [0, 1] units
min_sizes: 4                 # optional: distinct data scales required (holdout needs one more)
max_extrapolation: 4         # optional: the curve is not read beyond this multiple of the largest scale
decline_tolerance: 0.005     # optional: a drop in mean accuracy at a larger scale up to this size is ignored
target_value: 0.6            # optional: report whether the best run and the asymptote reach it
runs:
  - results: runs/scale/p20_s0/results.csv
    split_hash: "sha256:…"   # val_split_hash recorded right after this run was trained
    results_hash: "sha256:…" # optional: framework.results_hash from the same report; needed where the path goes through a link
    evaluator: { package: ultralytics, version: 8.4.226 }   # exact version that produced the metrics
  - results: runs/scale/p40_s0/results.csv
    split_hash: "sha256:…"
    evaluator: { package: ultralytics, version: 8.4.226 }
```

- Do not declare the data size. The tool counts train images in the dataset YAML named by each run's `args.yaml` `data` (relative paths resolve from the project root; an absolute path from another machine or outside the project is not read, so train with a relative `data=` path or run the skill where the paths match) and applies `fraction` as Ultralytics does: a ratio (1 means all images), a count above 1, or a `[train, val, test]` list. Validate on val (`split: val`, the default) and keep its entry at 1: a run validated on another split or on part of val is refused as `incomparable_runs`, since `split_hash` covers the whole val split, and in the training analysis its comparison with a baseline is `PARTIAL`. Training uses `split` only since Ultralytics 8.4.159; a run of an earlier version was validated on val whatever its args.yaml says, and with an unknown version a `split` other than val leaves it open. Keep per-scale data YAMLs, subset list files, the images and their label files inside the project and unchanged after training: a run whose train images cannot all be read is refused as `unreadable_run`, since its data size is unknown. An image whose label file fails Ultralytics' check (malformed lines, coordinates or class ids out of range, boxes and polygons in one file) was not trained on, so it is not counted; a `training_images_left_out` warning gives the number. After correcting such a label file, train again and list the new runs in place of the ones the warning names: the label files are read as they are now, so the old runs would be counted with images they never trained on, without a warning. The check depends on the Ultralytics version in `evaluator`. Corrupt image files are not noticed. avif, heic, heif, jp2 and pfm images count as trained on, although some Ultralytics releases skip them.
- Train every run with identical arguments except `seed`, `data`, `fraction`, run naming, `device`, and output-only settings. Any other difference, or an `args.yaml` field the tool does not recognize, makes the result `UNKNOWN` (`incomparable_runs`) with the field names. The per-scale data YAMLs must name the same number of classes and, where `kpt_shape` decides, or may decide, which boxes are read from the labels, the same `kpt_shape`. That no validation label is read by it is known only while the validation files still have the recorded `split_hash`.
- Each run's `args.yaml` must contain `task`, `model`, `epochs`, `batch`, `imgsz`, `pretrained`, `optimizer`, `lr0`, and `seed`. Record every run's `evaluator` here; `args.yaml` does not contain it. A missing value or a different evaluator version makes the result `UNKNOWN` (`incomparable_runs`).
- Repeats at one scale must differ in seed or subset. Change both where you can: shuffle the train list once per repeat, train that repeat on its first N images at every scale, and give each list its own data YAML. Repeats that share their images measure the seed only, and a set of images that happens to score high or low then shifts every one of them. `fraction` always takes the same images, and at the full dataset only the seed can change. $D^*$ needs at least 2 runs at the largest scale and at the largest scale at most half of it; a third run at those two narrows its interval most. Give both the same number of runs: with 10 at one and 2 at the other, the 2 runs decide how wide the interval is.
- Run every scale the same number of times, at least 3. A larger scale whose mean accuracy is below a smaller scale's by more than `decline_tolerance` is reported as one of three observations. `data_scale_decline`: the drop exceeds the limit that the spread and number of the repeats set, and the result is `UNKNOWN` (`non_monotonic_scaling`). `data_scale_drop_within_spread`: it is within that limit, so the seed alone may explain it; $D^*$ and the curve are given as usual. `data_scale_drop_unjudged`: one of the two scales has a single run; the curve is not fitted, but $D^*$ is still read from the repeated scales. On recorded runs with 2 runs per scale, more than half of the 3pp drops stayed within the limit; with 3 it was 12 to 24%.
- Record each scaling run under `training_runs` in `inspector.yaml` too, with the same `split_hash` and its `unnamed_classes`. Runs that left out other images are `incomparable_runs`, and so is a run without `unnamed_classes` when another record of that split hash, or its label files as they are now, hold class ids that the dataset YAML does not name. The current YAML does not show what it named when the run was evaluated, so record each run's value right after training; for earlier runs, add it only if you know that the YAML has not changed since. When `scaling_runs.yaml` and `training_runs` give different split hashes for one run, the runs are `incomparable_runs` too. Two setups whose curves were evaluated on different images are not ranked by saturation.
- To show the current run on the saturation bar, record the analyzed run's split hash under `training_runs` in `inspector.yaml`, pin the same evaluator version, and train it with the same conditions as the scaling runs.
- Choose the number of epochs by comparing the best values of two schedule lengths, not by the convergence verdict, which rarely reads as met at the end of a schedule; runs whose best epoch is their last, or that still rose in the last convergence window, are flagged, and so are runs that peak within the first convergence window and never reach it again (`early_peak_runs`), whose value may come from the starting weights. When more than half of the runs at a scale $D^*$ compares do so, $D^*$ is not said to be below the largest scale: add a larger scale.

## Choosing the run

Without a choice, the most recently modified run file in the project is analyzed, and its framework decides which adapter reads it. A clone, a copy or an unpacked archive gives every file a new time, so name the run when several exist:

```yaml
run: runs/detect/train3                       # YOLO run directory (its results.csv)
# run: output/metrics.json                    # Detectron2
# run: work_dirs/rtmdet_tiny/20220902_112414   # MMDetection run (its vis_data/scalars.json)
```

- The path is relative to the project root. It may name the run file or the directory holding one. A run file in the named directory that resolves outside the project or to a protected file is refused before it is read. A directory holding more than one run file, such as a `results.csv` next to a Detectron2 `metrics.json`, must be named by file.
- `--run PATH` on the command line takes precedence over `run` in `inspector.yaml`. A relative `--run` path is also read from the project root.
- Nothing is moved or deleted. A choice that is missing, outside the project, a protected file, or not a run file is refused (exit code 2). The newest run is never used in its place.
- The report's Framework line says how the run was chosen; the JSON has it in `framework.selected_by`. The "multiple runs" observation appears only when the newest run was chosen for you.
- File times do not tell which run is the newest when another run file was modified less than 10 seconds before the last one, or when the last run's `args.yaml`, which training writes first, is less than 10 seconds from its `results.csv`. Of runs named alike, such as `train`, `train2` and `train10`, the highest-numbered is then analyzed (`highest_number`); when several series are left, the longest log among their last runs (`largest_log`). A `newest_run_unknown` warning says so. A number tells the order when it counts runs: after a word such as `train`, `exp`, `run` or `v`, after the name of a run beside it (`model` and `model2`), after `fold`, as a date, or as the whole name. Another number can be a setting, such as the image size in `seg_640`, and orders nothing.
- Run files and dataset YAML files are looked for at any depth, but not in hidden directories, links to directories, or directories named `images`, `labels`, `weights`, `env`, `venv`, `site-packages`, `node_modules` or `__pycache__`. Name a run that is in one of the latter, such as `weights/exp1`.
- A `results.csv` whose header has neither a `metrics/` nor a learning-rate column (`lr/pg0`, `x/lr0`), and with no `args.yaml` beside it, is another table. It is neither counted nor analyzed, and naming it as the run is refused.
- A `results.csv` with no `args.yaml` beside it that is the same file as another run's is a copy of that run and not counted. It can still be named.
- Runs whose paths differ only in the number after `fold` are taken as the folds of one cross-validation. A `cross_validation_fold` note gives the mean and the range of their accuracies.
- A directory or run file that may not be read is listed in `framework.unreadable_paths` with a `run_search_incomplete` warning, since the newest run may be there. Another blocked file, such as `.env`, does not affect the search. Naming the run makes the search, and the warning, unnecessary.

## Detectron2 and MMDetection projects

No configuration is needed. The skill looks for these run files and analyzes the framework of the one it takes as the newest ([Choosing the run](#choosing-the-run)), unless `run` in `inspector.yaml` or `--run` names another:

| Framework | File | What is read |
|---|---|---|
| Ultralytics YOLO | `results.csv` | The full analysis described above |
| Detectron2 | `metrics.json` (written to `OUTPUT_DIR`) | `bbox/AP` and `bbox/AP50` from every evaluation line (the report's metrics use the last), on Detectron2's 0–100 scale |
| MMDetection 3.x | `vis_data/scalars.json` (under the run's `work_dir`) | `coco/bbox_mAP` and `coco/bbox_mAP_50` from every evaluation line (the report's metrics use the last), on MMDetection's 0–1 scale |

- The evaluator version comes from pinned `detectron2==` or `mmdet==` versions in `requirements*.txt` or a lockfile, or from a project-local virtualenv. When these files name different versions, none is taken from them, except the one of several locked versions that is installed in the virtualenv; when any virtualenv of the project holds a version that no lockfile names, the version is unknown. A requirements line without a pinned version does not disagree with a lockfile, and `8.4.0` and `8.4.0.0` are one version. Detectron2's `0.6` is read as `0.6.0`, and a nightly `0.6.dev240101` as `0.6.0.dev240101`; write them so in `evaluations.json` too. With `0.6+cu113` installed the version is `0.6.0+cu113`, build included, so a baseline needs the same.
- Every evaluation line is added to the Evaluations section as a record: the last as `detectron2-final` or `mmdetection-final`, earlier ones as `detectron2-line-<n>` or `mmdetection-line-<n>`, where `<n>` is the line number. The diagnostic rules read them as a series, so an `evaluations.json` holding only `diagnostics` is enough to diagnose a log; declare `convergence` in `iteration` for Detectron2 and in `evaluation_index` for MMDetection. To compare with a baseline, add it with the same evaluator package. Do not use these IDs for your own records. A log with more than 500 evaluations keeps its last 500.
- MMDetection writes the result of a test to `<timestamp>/<timestamp>.json` in the run's `work_dir`. A `test_log_found` note names such files with their box mAP; they are not added to the metrics, since they do not say which checkpoint was tested.
- Python config files are never read, so the input size is not known, and the dataset is read only when `coco` names it (below). The convergence check and training bar are `UNKNOWN` for these frameworks in this version.

### COCO datasets

Name each split's COCO annotation JSON and the image directory its `file_name` entries are relative to. Both paths are relative to the project root and must stay inside it.

```yaml
coco:
  train: {annotations: annotations/instances_train2017.json, images: data/coco/train2017}
  val:   {annotations: annotations/instances_val2017.json,   images: data/coco/val2017}
  # test: a file without "annotations" gives unknown (null) annotation counts, not zero
```

The Data Profile then shows, per split, images, annotated and background images, instances, and crowd instances, with instances per class, and these checks:

| Check | Severity | Flags |
|---|---|---|
| `missing_image_file` | ERROR | A `file_name` with no file inside the image directory |
| `orphan_annotation` | ERROR | An annotation whose `image_id` is not in the file |
| `unknown_category` | ERROR | An annotation whose `category_id` is not defined |
| `duplicate_id` | ERROR | An image, category, or annotation id repeated within one file |
| `invalid_box` | ERROR | A `bbox` that is not four finite numbers with a positive width and height |
| `category_mismatch` | ERROR | A split whose categories (ids and names) differ from the first split's |
| `box_out_of_bounds` | WARNING | A box more than one pixel outside its image |
| `class_absent` | WARNING | A class with training instances but none in val or test; counted once per class, with the splits that lack it. Category ids that share a name are counted as `name (id N)` |

- Identical images, versions of one picture, and session overlap across splits are checked as for YOLO datasets; `leakage.session_pattern` applies.
- Only annotations with a known image, a known category, and a valid box are counted as instances.
- `data_profile.val_split_hash` covers each val image's `file_name`, bytes, and annotations. Record it in `evaluations.json` right after an evaluation on those files, not for a YOLO run ([Getting the split hash](#getting-the-split-hash)). It is empty when any val image file is missing, since the set's content is then unknown.
- An annotation file larger than 512 MiB, not valid JSON, or whose `images` or `categories` entries lack `id` and `file_name` or `name` leaves the data profile `UNKNOWN` with a reason.
- `coco` chooses the dataset in any project: an Ultralytics project that names it is profiled from those files, and its YOLO dataset is not. Of the run's dataset YAML, only the validation split is read: its hash and whether its labels hold class ids that the YAML does not name. Its YOLO run did not train on those COCO files, so the run's recorded split hash is not compared with the COCO val split, and leakage found in them is not said to have reached the run. A project with no training run file yet profiles the dataset `coco` names.

## evaluations.json

An optional JSON file at the project root that records evaluation results directly, for any detection, classification, or regression model. No YOLO files are needed. The normative definition is `assets/schemas/evaluations.schema.json`; complete files are in `examples/classification/` and `examples/regression/`. `examples/detectron2/` and `examples/mmdetection/` pair a framework log with the tolerances its rules need.

```json
{
  "version": 1,
  "evaluations": [
    {
      "evaluation_id": "flowers-resnet50-test",
      "model": {"id": "resnet50-flowers", "version": "v3", "checkpoint": {"name": "best.pt"}},
      "task": "classification",
      "evaluated_at": "2026-11-30T10:00:00Z",
      "split": "test",
      "dataset": {"id": "flowers102", "split_hash": "sha256:…", "subset": null},
      "training_run": "runs/flowers-v3",
      "step": null,
      "evaluator": {"package": "torchmetrics", "version": "1.4.2"},
      "conditions": {"input_size": 224},
      "metrics": [{"metric_id": "top1_accuracy", "raw_value": 91.3, "raw_scale": "percent"}],
      "source": {"kind": "FILE", "path": "outputs/eval_summary.json"}
    }
  ],
  "baselines": [
    {
      "baseline_id": "resnet50-flowers-v2",
      "metric_id": "top1_accuracy",
      "raw_value": 0.897,
      "evaluator": {"package": "torchmetrics", "version": "1.4.2"},
      "dataset": {"id": "flowers102", "split_hash": "sha256:…"},
      "conditions": {"input_size": 224},
      "source": {"kind": "USER_DECLARED", "reference": "previous model v2 on the same test split"}
    }
  ]
}
```

- **One record is one evaluation at one point in time.** If you evaluated during training, set `step` with its unit (`epoch`, `iteration`, or `evaluation_index`). A metric whose own `step` differs from its record's is refused; put each evaluation point in its own record. To re-validate an old model, add a new record. Do not edit the old record or its `split_hash`.
- **Standard metrics** have fixed definitions: `top1_accuracy`, `macro_f1`, `box_map50_95`, `box_map50` (ratios, higher is better), `rmse`, `mae` (lower is better), `latency_p50`, `latency_p95` (ms, lower is better), and `throughput` (fps, higher is better). Latency and throughput require the conditions `input_size`, `batch_size`, `precision`, `device`, and `includes_pre_post` (whether pre- and post-processing were timed); without them a comparison is `PARTIAL`. For a model that does not take images, put its input specification, such as a sequence length, in `input_size`. For anything else, define a `custom.` metric under `metric_definitions` with `kind`, `unit`, `direction`, `aggregation`, and `required_conditions`. A standard definition cannot be overridden.
- **Scale.** Ratio metrics are stored in [0, 1]. If your evaluator reports 0–100, set `"raw_scale": "percent"`, based on the evaluator's documentation. The report keeps `raw_value` and `raw_scale`. A ratio outside [0, 1] without a declared scale is refused, not converted.
- **Comparison.** A baseline is compared with every record metric that has the same `metric_id`. A gap (`current − baseline`, in percentage points for ratios) is shown only when the evaluator package and exact version, `split_hash`, and every condition either side declares are the same, both cover the same `dataset.subset` (none means the whole split), and `unnamed_classes` does not show that they left or may have left other images out ([Getting the split hash](#getting-the-split-hash)). Both sides must also declare the metric's `required_conditions`, even where the value says the same as leaving it out (`single_cls: false`). `classes` may be written as `0`, `"0"` or `"[0, 2]"`, in any order, and `single_cls: false` says the same as leaving it out. Leave `classes` out when every class was evaluated: a record does not say how many classes its dataset has, so `"0, 1"` is not known to be all of them. A different evaluator package, split, or condition value gives `NOT_COMPARABLE`. An unknown version, split hash, or condition gives `PARTIAL`. `direction` decides only whether the change is shown as improved or worsened; it never flips the sign. A baseline may state `seed_sd`, the standard deviation of the metric over runs of its setup that differ only in seed, in the scale of `raw_value` (for a ratio metric at most 0.7071, √½, or 70.71 with `raw_scale` `percent`; for any metric at most 10¹²): a gap within 2√2 × `seed_sd` is then marked as within the seed spread (`seed_spread`), and the table does not call it improved or worsened, since two single runs that differ only in seed can differ that much. State `seed_sd_runs`, how many runs `seed_sd` was estimated from, with it. The limit then takes the t quantile for that number in place of 2: 18.0 × `seed_sd` for 2 runs, 6.1 for 3, 3.9 for 5, 3.3 for 8. Without it `seed_sd` is taken as exact, and the report says so. On recorded runs that limit was then exceeded by the seed alone in 30% of cases with `seed_sd` from 2 runs, 19% from 3, 12% from 5 and 9% from 8, against 5% with the number stated (docs/validation/real-cases.md, section 26). The wider limit hides real changes: with 3 runs a gain of 3 × `seed_sd` shows in 22% of cases, with 8 runs in 40%. More runs help; leaving the number out does not.
- **Sources.** `"kind": "FILE"` needs `path`, which must be relative and inside the project; hidden or credential files are refused. The file is checked for existence but not parsed. `"kind": "USER_DECLARED"` can carry a free-text `reference`. Nothing is fetched or executed.
- `evaluations` may be empty when you only declare baselines, for example to compare a baseline with the record read from a Detectron2 or MMDetection log. A value whose magnitude is above 1e12 is refused, because gaps between such values cannot be computed reliably.
- The file has the same limits as the YAML inputs: at most 1 MB, at most 100 levels deep, and `NaN`, `Infinity`, and numbers too large to represent, such as `1e999`, are refused. Errors name the location in the file, never the value.

### Recording an evaluation

`scripts/record_evaluation.py` prints one record with the evidence that comparisons and diagnostic rules need. Run it right after the evaluation, in the same environment, before the evaluation set or checkpoint changes: the hashes describe the files as they are at that moment. It writes nothing into the project and never reads or runs a Python config. Add the printed record to `evaluations` in `evaluations.json`.

```bash
python3 scripts/record_evaluation.py --project . \
  --evaluation-id flowers-v3-val-e30 --model-id resnet50-flowers --model-version v3 \
  --checkpoint runs/flowers-v3/epoch_30.pt --task classification --split val --dataset-id flowers102 \
  --split-path data/flowers102/val --training-run runs/flowers-v3 --step 30 --step-unit epoch \
  --evaluator torchmetrics --condition input_size=224 \
  --metric top1_accuracy=91.3:percent --metric macro_f1=88.4:percent \
  --source outputs/eval_summary.json --method "top1 and macro_f1 from the evaluation summary"
```

| Evidence | Option | What is recorded |
|---|---|---|
| Evaluation set | `--split-path` (repeat for images, annotations, and so on) | `split_hash`: every file's bytes and its path as reached (symbolic links are not resolved, so a linked image keeps its class directory), relative to the deepest directory holding every given path, so `batch_01/images` and `batch_02/images` stay apart. Moving the whole set does not change it, and a file reached through two given paths counts once; renaming, adding, removing, or editing a file does. `.DS_Store`, `Thumbs.db` and `desktop.ini`, which file managers write, are left out. A set with a part that cannot be read is refused. The set may be outside the project. |
| | `--data-yaml` (YOLO) | `split_hash` of `--split`, computed exactly as the report's `data_profile.val_split_hash`, and `unnamed_classes`. |
| Evaluator version | `--evaluator PACKAGE==VERSION`, or `--evaluator PACKAGE` | The exact version given, else the version installed in the Python running the script, else a pinned version in the project's lockfile. The source is printed as a note. |
| Checkpoint | `--checkpoint` | Its file name and `sha256`. |
| Input specification and other conditions | `--condition NAME=VALUE` | `true`/`false` become booleans, numbers become numbers, anything else stays text. |
| Evaluation point | `--step` with `--step-unit` | One record per point, so the diagnostic rules can read the series. |
| Diagnostic evidence | `--evidence FILE` | A JSON object with `per_class`, `confusion_matrix`, `ap_by_iou`, or `abs_error` (see "Diagnostic evidence"). |

- Metric values are checked as `evaluations.json` checks them: a ratio outside [0, 1] needs `:percent`, and an unknown metric must be a `custom.` metric defined in `evaluations.json`.
- Missing evidence is not an error. The record then has `null` there, and a note says which comparisons and diagnostics will not apply.
- Errors name the option and its position, never the value.

### Diagnostic rules

Declare thresholds under `diagnostics` to let the report diagnose your records. Each threshold is in the metric's own unit: [0, 1] for ratios, ms for latency, the target's unit for `rmse` and `mae`. A rule without its threshold is not applied, and there are no defaults.

```json
"diagnostics": [
  {"metric_id": "top1_accuracy", "degradation_tolerance": 0.005, "train_val_gap": 0.05,
   "convergence": {"window": 10, "unit": "epoch", "delta": 0.002}},
  {"metric_id": "macro_f1", "relation_gap": 0.05}
]
```

| Field | Rule | Needs |
|---|---|---|
| `degradation_tolerance` | `performance_degradation`: the last value is worse than the series' best by more than this | Records of one setup at 2 or more steps |
| `convergence` | `still_improving`: in the last `window` (in `unit` steps), the metric still improved by more than `delta` | Records whose step unit is `unit`, 2 or more inside the window and 1 or more before it |
| `train_val_gap` | `train_val_gap`: train is better than val by more than this | A train and a val record with the same task, checkpoint name (and hash), step, evaluator version, dataset, and conditions |
| `relation_gap` | `metric_relation`: the gap to the pair's first metric exceeds this. Declare it on `macro_f1` (vs `top1_accuracy`), `box_map50_95` (vs `box_map50`), or `mae` (vs `rmse`) | Both metrics in one record |

- A series is the records of one metric that share the model id and version, task, split, dataset, `split_hash`, `subset` and `unnamed_classes`, evaluator version, conditions, `training_run`, and step unit. Put each evaluation point in its own record with a `step`.
- A series is diagnosed only when its records give a `training_run`, the exact evaluator version, the `split_hash`, and the metric's required conditions. Missing values never count as equal. Records read from one log file need only the `training_run`. When another record of the same `split_hash`, or the current validation split, shows label files with unnamed classes, every record of the series needs `unnamed_classes`.
- Evaluations may be unevenly spaced: the convergence window is counted in steps.
- For `train_val_gap`, each train record is judged against the val records of the same model version and checkpoint, so a run evaluated at several checkpoints gives one result per checkpoint. A train record with no such val record is reported once as not applied, and a metric without a declared `train_val_gap` once in all.
- For `train_val_gap`, a checkpoint without `sha256` must come with the same `training_run` and a step on both records: a file such as `best.pt` can change between two evaluations without one.
- `metric_relation` reads only the last step of a series.
- "Better" follows the metric's direction, so for `rmse` a decrease is better.
- `metric_relation` reports the fact and how to check it. It gives a cause only with diagnostic evidence on the record.

### Diagnostic evidence

To let `metric_relation` say why a gap appears, add an optional `evidence` object to the record, with breakdowns from the same evaluation. `examples/classification/` and `examples/regression/` show it.

| Evidence | Task | Fields | Explains |
|---|---|---|---|
| `per_class` | classification | `classes`: `name`, `support` (sample count), `f1`; optional `raw_scale` | top-1 − macro-F1 |
| `confusion_matrix` | classification | `labels`, and `counts` with one row per true class and one column per predicted class | top-1 − macro-F1 |
| `ap_by_iou` | detection | `values`: `iou` (0.50–0.95, 0.50 required), `ap`; optional `raw_scale` | mAP50 − mAP50-95 |
| `abs_error` | regression | `count`, `quantiles` (`p50`, `p90`, `p99`, `max`, in the target's unit), optional `largest` (up to 20 `sample`, `abs_error`, the first being `max`), optional `sum_abs_error` with `sum_squared_error` (the sums of the absolute and squared errors, accurate to floating-point error), optional `sum_precision` with them (`float64` or `float32`: the type they were added up in; absent is read as possibly float32) | RMSE − MAE |

```json
"evidence": {
  "abs_error": {
    "count": 2000,
    "quantiles": {"p50": 15.2, "p90": 44.0, "p99": 120.5, "max": 310.0},
    "largest": [{"sample": "listing-4471", "abs_error": 310.0}, {"sample": "listing-0932", "abs_error": 280.0}],
    "sum_abs_error": 41218.7,
    "sum_squared_error": 2380522.4,
    "sum_precision": "float64"
  }
}
```

- Evidence is checked against the record's metrics: the mean per-class F1 against `macro_f1` (classes without samples counted either way, since evaluators differ: as listed or left out for `per_class`, and as F1 0 or left out for a confusion-matrix label never seen), a confusion matrix's accuracy against `top1_accuracy`, the AP at IoU 0.50 against `box_map50`, and with all ten thresholds their mean against `box_map50_95` (each within 0.5pp). For regression, RMSE, MAE and the quantiles are each taken as accurate to half a unit in their last significant digit or to their floating-point error (10⁻⁹ of the value, or 10⁻⁵ when the record cannot all hold at 10⁻⁹), whichever is larger (float noise past the 12th significant digit and trailing zeros are not counted, so 3.0 may be 2.5–3.5); a zero is taken as rounded like the coarsest nonzero value beside it; the sums carry only floating-point error, and listed errors are exact. Sums not declared `"sum_precision": "float64"` may have been added up in float32, which loses more the more samples there are (up to 0.03% at 5,000, 0.6% at 100,000), so a gap they leave open is held; declare `float64` only when they were accumulated in float64. The totals `count` × MAE and `count` × RMSE² must allow RMSE ≥ MAE and lie within what the quantiles allow (at least half of the samples at or above `p50`, a tenth at or above `p90`, and so on, and the matching shares at or below). The sums, and the errors when they list every sample, must agree with RMSE and MAE within those ranges. The samples not listed, none above the smallest listed error, must be able to make up the rest. Evidence that does not agree is reported as such, and no cause is given.
- A cause is given only when the gap is observed, that is above the declared `relation_gap`. It is computed from the evidence, with no other thresholds: the support-weighted F1, the largest fall in AP between IoU thresholds (no cause when AP does not fall, and the fall is not placed when no AP is given between its two thresholds), and RMSE − MAE recomputed without the largest errors. A regression cause needs `largest`: the report finds the fewest largest errors whose removal first halves RMSE − MAE (k*) and gives the cause only when samples of the same size of independent zero-mean normal errors need that many or fewer in at most 5% of draws (ties included); `cause_status` records `supported`, `not_supported`, `insufficient_evidence` (the listed errors never halve the gap, so list more, up to 20; or the rounding of RMSE and MAE leaves the count open, so give `sum_abs_error` and `sum_squared_error`) or `inconsistent_evidence` (the evidence and the recorded RMSE and MAE cannot all hold even allowing for that rounding; check they come from the same evaluation), and the result's `needs` names the input that would settle a held verdict; quantiles alone give no cause. Giving the sums makes the verdict independent of how RMSE and MAE were rounded; only listing every error settles a count at exactly half the gap.
- A confusion matrix is used instead of `per_class` when both are given. Classes with neither samples nor predictions are left out.
- Evidence of another task's kind, repeated class names, labels, or IoU thresholds, a matrix that is not square, no samples, an F1 or AP above 1 after its scale, decreasing quantiles, a largest error above `max`, a largest listed error other than `max`, or one of `sum_abs_error` and `sum_squared_error` without the other is refused.
- `record_evaluation.py --evidence FILE` attaches an evidence JSON object and checks it by the same rules.

### Comparing setups on a deployment device

An optional `deployment` section in `evaluations.json` picks the best among measured setups that meet the deployment device's constraints. A complete file is in `examples/deployment/`.

```json
"deployment": {
  "device": "RPi 5 + Hailo-8L",
  "accuracy_metric": "box_map50_95",
  "constraints": [
    {"metric_id": "latency_p95", "limit": 50},
    {"metric_id": "peak_memory", "limit": 2.0}
  ],
  "settings": [
    {"setting_id": "yolo11s-320", "accuracy": "s320-val", "measurements": ["s320-hailo"],
     "scaling_runs": "experiments/s320/scaling_runs.yaml", "seed_sd": 0.0073, "seed_sd_runs": 10}
  ]
}
```

- `accuracy_metric` must be a metric of kind `quality`, such as `box_map50_95`; `throughput` or a latency is refused.
- `accuracy` and `measurements` are `evaluation_id`s of records in the same file. A measurement counts only if its record's `conditions.device` equals `device`. A missing measurement, one taken on another device, or a metric measured twice is `unmeasured`, never a pass.
- A measurement must describe the same setup as the accuracy record: the same `model.id` and `model.version`, and the accuracy metric's required conditions (such as `input_size`) on both with the same value. Every other condition the measurement declares, such as `precision`, must also be on the accuracy record with the same value: an INT8 latency needs the INT8 model's accuracy. `device`, `batch_size`, and `includes_pre_post` are not compared, because they do not change accuracy, and neither is the checkpoint, because export changes it. A measurement must also declare the constraint metric's required conditions, so a latency without `includes_pre_post` is `unmeasured`.
- A limit is a maximum for lower-is-better metrics (`latency_p95`, `peak_memory`) and a minimum for higher-is-better ones (`throughput`). A value equal to the limit passes, also when one is written as a fraction and the other in percent: 40.3 percent meets a minimum of 0.403. The limit of a ratio metric is itself a ratio: write 60% as `0.6`; a value outside 0 to 1 is refused.
- Speed and memory may come from any benchmark record of the setup, but one configuration has to meet every constraint. When two of the records state another `batch_size` or `includes_pre_post`, a constraint met in one of them is `unmeasured`: the batch size that is fast enough may not be the one that fits in memory. With limits of 100 fps and 2 GiB, 130 fps at batch 8 (3 GiB) and 1 GiB at batch 1 (40 fps) each meet one limit, and no batch size meets both. Measure both at one batch size, or list each batch size as its own setting.
- The values held against one limit must have been measured in one way for every setup: with or without pre- and post-processing, and at one value of each scoring condition the metric requires, such as `iou_threshold`. Once one setup states `includes_pre_post`, every setup must, also for `peak_memory`, which does not require it. Otherwise neither ranking is given, because a setup timed without pre-processing could pass where a more accurate one timed with it fails. For `latency_p95`, `throughput` and `peak_memory` the rankings are still given when the difference cannot matter: a limit met with pre- and post-processing is met without them, and one missed without them is missed with them. `input_size`, `precision`, `batch_size` and `device` may differ. So may the benchmark tool, since setups of different runtimes may have none in common. The report names a difference in the tool or its version, and one in `includes_pre_post` that does not hold the ranking back, beside the ranking for each limit.
- A quality metric such as `box_map50` must come from the same evaluation as the accuracy record: `task`, evaluator package and exact version, `split`, `split_hash`, `subset`, `unnamed_classes`, conditions such as `classes`, and, where both state them, `training_run` and `step`. Or it is one of the accuracy record's own metrics. Otherwise the constraint is `unmeasured`, as it is when the linked record and the accuracy record itself give values on the two sides of the limit. Several quality constraints must also agree with each other on `training_run` and `step`, even when the accuracy record states neither: one met at epoch 5 and one at epoch 100 do not describe one model. State both on the accuracy record.
- The measured-accuracy ranking needs every eligible setup's accuracy record to share one `task`, one evaluator package and exact version, one `split`, `split_hash` and `subset`, one `conditions.box_type`, and the same evaluated classes, with `unnamed_classes` judged as in a comparison. A record without `box_type` is taken as `axis_aligned`, so the accuracy record of an obb model must state `"box_type": "oriented"`. If a class filter or `single_cls` was used, state it as `"classes": "0,2"` or `"single_cls": true`; a record without them is taken as evaluated on every class. A condition in the metric's `required_conditions` that says how it is scored, such as `iou_threshold`, must be stated by every accuracy record with one value. `input_size`, `precision`, `batch_size`, `device` and `includes_pre_post` may differ, since setups are what is being compared, and so may a condition that the metric does not require; the ranking then names it, also when it differs between the values held against one limit, such as `throttled`. A standard metric such as `box_map50_95` cannot be redefined to require a condition. If its scoring may differ between setups, for example in the confidence threshold, define a metric such as `custom.map50_95` with that condition in `required_conditions` and use it as `accuracy_metric`.
- `seed_sd` is optional: how much one run of the setup's accuracy varies between seeds, the standard deviation of the accuracy metric over runs that differ only in seed, in the scale of the accuracy record's `raw_value` (for a ratio metric at most 0.7071, or 70.71 with `raw_scale` `percent`; with `seed_sd_runs`, at most what so many runs can reach, such as 0.5270 for 10). A setup whose difference from the best is within 2·√(its `seed_sd`² + the best's `seed_sd`²) may differ from it by the seed alone, so the order is reported as not established. When a setup needed for that check states no `seed_sd`, the order is reported as not checked against seed noise. `seed_sd_runs`, how many runs it was estimated from, widens the limit as for a baseline; of two setups, the smaller number counts. A setup that states none is taken as exact, and the report says how many do.
- `scaling_runs` is optional: a project-relative `scaling_runs.yaml`-format file with that setup's saturation runs. Run paths inside it are relative to the project root. A separate saturation-point ranking appears only when every eligible setup has an `ESTIMATED` estimate read on the deployment's `accuracy_metric` (the file's `metric_id`), with the same `epsilon`, evaluator version, `split_hash`, evaluated classes, and box type, those classes and that box type are the accuracy record's, the runs were trained at the accuracy record's `conditions.input_size` (their `imgsz`, the largest of a list, or that raised to a multiple of 32), and the gains of repeated scales do not contradict each other. A setup trained at one size and measured at another, such as 640 and 320, is therefore not in this ranking. The model is not checked, since `model.id` is free text: point `scaling_runs` at runs of the same model.
- The two rankings are shown separately and never merged. Setups that were not measured are never estimated.
