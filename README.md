# performance-is-errthing

Read-only, evidence-based performance diagnostics for AI projects, packaged as a [Claude Code Skill](https://code.claude.com/docs/en/skills).

> **Status: pre-alpha.** The specification and schemas are in place; the analysis scripts are not yet implemented.

## What it does

Running `/performance-is-errthing` in Claude Code analyzes the current project's data, model, training results, and execution environment. **Only for items backed by comparable evidence**, it reports the gap to a baseline and describes how an improvement could be verified.

- **Deterministic.** Python scripts collect and compute every value; Claude only explains the resulting JSON.
- **Evidence attached.** Every value carries its source, measurement conditions, evaluator version, and method.
- **No composite score.** Metrics with different units are reported separately.
- **Refuses when unsure.** Missing or incomparable evidence yields `UNKNOWN` with a reason, never a guess.
- **Read-only.** It never imports project code, loads checkpoints, installs packages, or runs training or inference.

## Scope (v0.1)

| Item | Support |
|---|---|
| Task | Object detection |
| Framework | Ultralytics YOLO (`ultralytics` 8.x) |
| Data format | YOLO (`data.yaml` + `labels/*.txt`) |
| OS | Linux |
| Hardware queries | CPU, NVIDIA GPU |

Primary accuracy metric: `box_map50_95` (secondary: `box_map50`). Data saturation estimation is planned for v0.2.

## Documentation

- [Product Requirements Document](docs/PRD.en.md) ([한국어](docs/PRD.md))
- Schemas
  - [`report.schema.json`](schemas/report.schema.json) — `inspector_report.json` output
  - [`hardware.schema.json`](schemas/hardware.schema.json) — device profiles
  - [`inspector-config.schema.json`](schemas/inspector-config.schema.json) — optional `inspector.yaml`

## Development

Requires Python 3.10 or later.

```bash
python -m venv .venv && source .venv/bin/activate
```

```bash
pip install -e ".[dev]"
```

```bash
pytest
```

## License

[MIT](LICENSE)
