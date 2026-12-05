# performance-is-errthing

Read-only, evidence-based performance diagnostics for AI projects, packaged as a [Claude Code skill](https://code.claude.com/docs/en/skills).

> **Status: 0.2.3 (released 2026-12-06).** Supports Ultralytics YOLO object detection projects.

## What it does

Ask Claude about your model's performance, or run the slash command (`/performance-is-errthing:performance-is-errthing` when installed as a plugin, `/performance-is-errthing` when installed as a personal skill). The skill analyzes the project's data, training results, and execution environment, and reports the gap to a baseline **only for items backed by comparable evidence**.

- **Deterministic.** Python scripts collect and compute every value; Claude only explains the resulting report.
- **Evidence attached.** Every value carries its source, measurement conditions, evaluator version, and method.
- **No composite score.** Metrics with different units are reported separately.
- **Refuses when unsure.** Missing or incomparable evidence yields `UNKNOWN` with a reason and the input it needs.
- **Read-only.** It never imports project code, loads checkpoints, installs packages, runs training or inference, or writes into the project.

### Example output

```
| Metric               | Value                                         | Status   | Comparability   |
|----------------------|-----------------------------------------------|----------|-----------------|
| box_map50_95         | current 82.0%, baseline 85.2%, gap −3.2pp     | MEASURED | SAME_CONDITIONS |
| training_convergence | NOT_MET                                       | MEASURED | N/A             |
| data_sufficiency     | —                                             | UNKNOWN  | N/A             |
| gpu_compute_activity | 78.0%                                         | MEASURED | N/A             |
```

Plus a dataset profile, train/val leakage checks, device profiles for the analysis host, training device, and deployment device, and observations written as *fact → possible causes → how to verify*.

## Installation

Requires Python 3.10+ with `PyYAML` and `jsonschema` 4.18 or later (older distribution packages such as Ubuntu 24.04's `python3-jsonschema` are too old):

```bash
pip install PyYAML "jsonschema>=4.18"
```

**As a plugin:**

```
/plugin marketplace add wookmin/performance-is-errthing
/plugin install performance-is-errthing@performance-is-errthing
```

Plugin skills are namespaced, so invoke it as `/performance-is-errthing:performance-is-errthing`.

**As a personal skill:** copy `skills/performance-is-errthing/` into `~/.claude/skills/`, then invoke it as `/performance-is-errthing`.

**Without Claude Code:**

```bash
python3 skills/performance-is-errthing/scripts/run_inspection.py --project path/to/yolo-project
```

## Scope (v0.2)

| Item | Support |
|---|---|
| Task | Object detection |
| Framework | Ultralytics YOLO (`ultralytics` 8.x) |
| Data format | YOLO (`data.yaml` + `labels/*.txt`) |
| Hardware queries | Linux CPU, NVIDIA GPU via `nvidia-smi` |

Primary accuracy metric: `box_map50_95` (secondary: `box_map50`). Data saturation ($D^*$, the training-set size past which doubling the data adds less than a set gain) is estimated from runs at several data scales listed in [`scaling_runs.yaml`](skills/performance-is-errthing/references/configuration.md#scaling_runsyaml). Baselines, throughput, and device details can be supplied in an optional [`inspector.yaml`](skills/performance-is-errthing/references/configuration.md).

## Documentation

- [Product requirements](docs/PRD.en.md) ([한국어](docs/PRD.md))
- [Interpreting results](skills/performance-is-errthing/references/interpreting-results.md)
- [Configuration](skills/performance-is-errthing/references/configuration.md)
- Schemas: [report](skills/performance-is-errthing/assets/schemas/report.schema.json), [device](skills/performance-is-errthing/assets/schemas/hardware.schema.json), [config](skills/performance-is-errthing/assets/schemas/inspector-config.schema.json)
- [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)

## License

[MIT](LICENSE)
