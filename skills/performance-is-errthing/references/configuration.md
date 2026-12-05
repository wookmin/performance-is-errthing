# Configuration: `inspector.yaml`

Optional. Place it at the project root. Every field except `version` is optional. The full definition is [`assets/schemas/inspector-config.schema.json`](../assets/schemas/inspector-config.schema.json); unknown fields are rejected.

```yaml
version: 1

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
# and evaluation split hash all match the project's.
baselines:
  - metric_id: box_map50_95
    value: 0.852            # [0, 1], not percent
    source: runs/detect/baseline/results.csv
    evaluation:
      evaluator: { package: ultralytics, version: 8.3.40 }   # exact version; ranges are rejected
      imgsz: 640
      split_hash: "sha256:…" # data_profile.val_split_hash from the report of the baseline's evaluation set

# Validation split hash recorded right after each training run. A hash computed later cannot prove
# which files the run was evaluated on, so without this record accuracy comparisons stay PARTIAL.
training_runs:
  - results: runs/detect/train/results.csv
    split_hash: "sha256:…"   # data_profile.val_split_hash from a report generated right after training

# Current throughput measured outside this tool, and the baseline to compare with.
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

Run the skill with `--json` and copy `data_profile.val_split_hash` (also shown in the Markdown Data Profile). Record it under `training_runs` right after each training run, before the dataset changes. The hash covers every validation image's path relative to the dataset root, its bytes, and its label content, so it changes whenever an image or label is added, removed, renamed, or edited.

## scaling_runs.yaml

A separate file at the project root lists training runs at several data scales for the data saturation estimate (`data_sufficiency`). The normative definition is `assets/schemas/scaling-runs.schema.json`.

```yaml
version: 1
metric_id: box_map50_95      # every run is fitted on this one metric
epsilon: 0.01                # optional: gain per doubling of the data, in [0, 1] units
min_sizes: 4                 # optional: distinct data scales required (holdout needs one more)
max_extrapolation: 4         # optional: D* beyond this multiple of the largest scale is shown as "> N"
target_value: 0.6            # optional: report whether the best run and the asymptote reach it
runs:
  - results: runs/scale/p20_s0/results.csv
    split_hash: "sha256:…"   # val_split_hash recorded right after this run was trained
    evaluator: { package: ultralytics, version: 8.4.226 }   # exact version that produced the metrics
  - results: runs/scale/p40_s0/results.csv
    split_hash: "sha256:…"
    evaluator: { package: ultralytics, version: 8.4.226 }
```

- Do not declare the data size. The tool counts train images in the dataset YAML named by each run's `args.yaml` `data` (relative paths resolve from the project root; an absolute path from another machine or outside the project is not read, so train with a relative `data=` path or run the skill where the paths match), multiplied by `fraction`. Keep per-scale data YAMLs and subset list files inside the project and unchanged after training.
- Train every run with identical arguments except `seed`, `data`, `fraction`, run naming, `device`, and output-only settings. Any other difference, or an `args.yaml` field the tool does not recognize, makes the result `UNKNOWN` (`incomparable_runs`) with the field names.
- Each run's `args.yaml` must contain `task`, `model`, `epochs`, `batch`, `imgsz`, `pretrained`, `optimizer`, `lr0`, and `seed`. Record every run's `evaluator` here; `args.yaml` does not contain it. A missing value or a different evaluator version makes the result `UNKNOWN` (`incomparable_runs`).
- Repeats at one scale must differ in seed or subset.
- Give each run the best-epoch value enough epochs to plateau; runs whose best epoch is their last are flagged.
