# Contributing

## Repository layout

```
.claude-plugin/                 Plugin and marketplace manifests
.github/                        CI and release workflows, issue and PR templates, Dependabot
skills/performance-is-errthing/ The skill (Agent Skills format)
├── SKILL.md                    Entry point and instructions for Claude
├── scripts/                    Python collection and computation (run_inspection.py is the entry point)
├── references/                 Documentation Claude loads on demand
├── examples/                   Sample projects the skill can inspect as they are
└── assets/schemas/             JSON Schemas for the report, devices, inspector.yaml, evaluations.json, and scaling_runs.yaml
tests/                          pytest suite; fixtures are generated per test in conftest.py
tests/golden/                   Golden JSON and Markdown reports that lock current behavior
docs/                           Product requirements (EN/KO)
docs/releases/<version>/        Reviewed release notes, published as the GitHub Release body
docs/validation/                Validation records on real runs and installs, and the review guide
scripts/release.sh              Version bump, changelog dating, release commit and tag
scripts/check_install.py        Runs a skill on its bundled examples and checks each report
VERSION                         The current version
```

The skill directory must stay self-contained: it is copied as-is when installed as a personal skill.

### Script modules

| Layer | Modules | Rule |
|---|---|---|
| Common engine | `common`, `evaluations`, `environment_best`, `saturation`, `scaling_fit`, `seed_noise`, `generate_report` | No framework names (`ultralytics`, `results.csv`, `box_map`) and no imports of adapter or rule modules, other than the definitions in `metric_definitions`. `tests/test_adapter_separation.py` enforces this. |
| Statistics | `student_t` | Student t quantiles for `scaling_fit` and `seed_noise`, with the standard library only |
| Task rules | `metric_definitions`, `detection_rules`, `evaluation_rules`, `diagnostic_evidence`, `regression_evidence` | Fixed metric definitions, each task's default metrics, detection observations, diagnostic rules for evaluation records, and the causes their evidence supports |
| Ultralytics adapter | `ultralytics_adapter`, `scan_project`, `analyze_training`, `analyze_scaling`, `analyze_dataset` | Reads YOLO runs, datasets, and scaling runs, and hands the engine plain values |
| Detectron2 and MMDetection adapter | `framework_logs` | Detects the framework from the newest run file and reads the last COCO evaluation from `metrics.json` or `vis_data/scalars.json` |
| COCO datasets | `coco_dataset` | Profiles and checks the COCO annotation files named under `coco` in `inspector.yaml`, for any framework |
| Hardware | `profile_hardware` | Allowlisted system queries |
| Entry points | `run_inspection`, `record_evaluation` | `run_inspection` picks the adapter for the detected framework and wires it, the rules, and the engine together. `record_evaluation` prints one `evaluations.json` record with its hashes |

A new framework gets its own adapter module; the engine should not need changes.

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
ruff check skills tests scripts
```

```bash
mypy skills/performance-is-errthing/scripts --ignore-missing-imports
```

Coverage must stay at or above 80%. New behavior starts with a failing test.

For a read-only review, follow the [review guide (한국어)](docs/validation/review.md). It covers the commit range, CI checks, and how to replay open findings with `python -m pytest -q -ra tests/review_probes.py`. These probes run separately from the default suite. Once a fix lands, move its case into the relevant `test_*.py` module.

`tests/test_golden.py` compares full reports for representative projects and refusal cases with the files in `tests/golden/`. If a change alters a report on purpose, regenerate them with `UPDATE_GOLDEN=1 pytest tests/test_golden.py` and review the diff in the same pull request; an unexplained golden change is a regression.

## Principles

Changes must keep the rules in [docs/PRD.en.md](docs/PRD.en.md): read-only execution, no composite score, `UNKNOWN` with a reason instead of a guess, and gaps only under matching conditions. If a change needs a new report field, update `report.schema.json` and its tests first.

## Documentation

| Document | Update when |
|---|---|
| `CHANGELOG.md` | Every user-visible change, under `## [Unreleased]`, in the same pull request |
| `README.md` | Installation, options, metrics, or supported environments change |
| `skills/performance-is-errthing/references/` | Report fields, statuses, or configuration change (Claude reads these) |
| `TROUBLESHOOTING.md` | A user-facing error message or a common question appears |
| `docs/PRD.en.md`, `docs/PRD.md` | Policies or acceptance criteria change; keep both languages in step |
| `docs/releases/<version>/release-notes.md` | Before each release |
| `SECURITY.md` | The supported version line changes |

## Versioning and releases

The project follows [Semantic Versioning](https://semver.org/). `VERSION` holds the current version, and `scripts/release.sh` keeps these fields in step with it; `tests/test_packaging.py` fails if any disagree:

- `VERSION`
- `.claude-plugin/plugin.json` → `version`
- `.claude-plugin/marketplace.json` → `metadata.version`, `plugins[0].version`, and `plugins[0].source.ref` (the release tag `vX.Y.Z`)
- `skills/performance-is-errthing/SKILL.md` → `metadata.version`
- `skills/performance-is-errthing/scripts/common.py` → `TOOL_VERSION`
- `README.md` → the "Current release" line

To release:

1. On `main`, make sure `CHANGELOG.md` lists the changes under `## [Unreleased]`, and write reviewed release notes at `docs/releases/X.Y.Z/release-notes.md`. Commit both.
2. Run `scripts/release.sh X.Y.Z`. It checks for a clean `main`, the notes, and unreleased changes; bumps every version field; dates the changelog entry; runs ruff, mypy, and pytest; makes the `chore: release vX.Y.Z` commit; and creates an annotated tag.
3. Push with `git push origin main vX.Y.Z`. The [release workflow](.github/workflows/release.yml) verifies the tag format, that the tagged commit equals `origin/main`, that `VERSION` matches the tag, and that the notes exist, runs the checks again, and creates the GitHub Release from the reviewed notes. Tags with a pre-release suffix (`-rc.1`) become pre-releases.

The marketplace entry installs the plugin from the release tag, so a new install gets the released files, not later commits on `main`. Until the tag is pushed, a new install of the release commit fails, so push `main` and the tag together.

Published tags and GitHub Releases are immutable. Never move or re-tag a published version; ship a new patch version instead.

A change to `report.schema.json` that rejects previously valid reports is a breaking change; bump `SCHEMA_VERSION` along with the major version (or the minor version while below 1.0).
