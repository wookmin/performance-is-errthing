# Contributing

## Repository layout

```
.claude-plugin/                 Plugin and marketplace manifests
skills/performance-is-errthing/ The skill (Agent Skills format)
├── SKILL.md                    Entry point and instructions for Claude
├── scripts/                    Python collection and computation (run_inspection.py is the entry point)
├── references/                 Documentation Claude loads on demand
└── assets/schemas/             JSON Schemas for the report, devices, and inspector.yaml
tests/                          pytest suite; fixtures are generated per test in conftest.py
docs/                           Product requirements (EN/KO)
```

The skill directory must stay self-contained: it is copied as-is when installed as a personal skill.

## Development

Requires Python 3.10 or later.

```bash
python -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirements-dev.txt
```

```bash
pytest --cov
```

```bash
ruff check skills tests
```

```bash
mypy skills/performance-is-errthing/scripts --ignore-missing-imports
```

Coverage must stay at or above 80%. New behavior starts with a failing test.

## Principles

Changes must keep the rules in [docs/PRD.en.md](docs/PRD.en.md): read-only execution, no composite score, `UNKNOWN` with a reason instead of a guess, and gaps only under matching conditions. If a change needs a new report field, update `report.schema.json` and its tests first.

## Versioning and releases

The project follows [Semantic Versioning](https://semver.org/). The version appears in five places, and `tests/test_packaging.py` fails if they disagree:

- `.claude-plugin/plugin.json` → `version`
- `.claude-plugin/marketplace.json` → `metadata.version` and `plugins[0].version`
- `skills/performance-is-errthing/SKILL.md` → `metadata.version`
- `skills/performance-is-errthing/scripts/common.py` → `TOOL_VERSION`

To release:

1. Update all five version fields.
2. Move the `Unreleased` changes in `CHANGELOG.md` under the new version with today's date.
3. Commit as `chore: release vX.Y.Z`, then tag `vX.Y.Z`.

A change to `report.schema.json` that rejects previously valid reports is a breaking change; bump `SCHEMA_VERSION` along with the major version (or the minor version while below 1.0).
