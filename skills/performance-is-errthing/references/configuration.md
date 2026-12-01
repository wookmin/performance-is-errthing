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
      split_hash: "sha256:…" # copy from a previous report's provenance.target.split_hash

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

Run the skill once with `--json` and copy `metrics[].provenance.target.split_hash` from `box_map50_95`. The hash covers every validation image's path relative to the dataset root, its bytes, and its label content, so it changes whenever an image or label is added, removed, renamed, or edited.
