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
evals/                          Behavior evals: does Claude use the skill and relay its report correctly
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
| Common engine | `common`, `evaluations`, `environment_best`, `saturation`, `scaling_fit`, `scaling_rules`, `seed_noise`, `evaluation_conditions`, `evaluation_splits`, `comparison`, `generate_report` | No framework names (`ultralytics`, `results.csv`, `box_map`) and no imports of adapter or rule modules, other than the definitions in `metric_definitions`. `tests/test_adapter_separation.py` enforces this. |
| Comparison (part of the engine) | `comparison/` on top of `evaluation_conditions` and `evaluation_splits` | The only place that decides whether two evaluations share their conditions. A caller picks a `Purpose`, gets a status and reasons without text, and words them for its report. Add a condition or an exception to `comparison/policy.py`, not to a caller |
| Statistics | `student_t` | Student t quantiles for `scaling_fit` and `seed_noise`, with the standard library only |
| Task rules | `metric_definitions`, `detection_rules`, `evaluation_rules`, `diagnostic_evidence`, `regression_evidence` | Fixed metric definitions, each task's default metrics, detection observations, diagnostic rules for evaluation records, and the causes their evidence supports |
| Ultralytics adapter | `ultralytics_adapter`, `scan_project`, `run_conditions`, `analyze_training`, `analyze_scaling`, `training_images`, `analyze_dataset` | Reads YOLO runs, datasets, and scaling runs, and hands the engine plain values |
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

## Behavior evals

The test suite checks the scripts. The cases in `evals/` check Claude: whether it uses the skill when it should, and whether it relays the report without the mistakes that `SKILL.md` and `references/interpreting-results.md` warn about. Run them before a release, and after a change to `SKILL.md` or that guide. They are not part of CI because they call a model and count against your plan or API bill.

| Case | What the reply must do |
|---|---|
| `how-is-my-model` | Show every section that has results as printed for a general request, and explain them |
| `dataset-and-speed` | Report the `UNKNOWN` dataset profile and throughput as unknown, with the reason |
| `published-baseline` | Give no gap to a `NOT_COMPARABLE` baseline, and say what differs |
| `more-epochs` | Not turn `NOT_MET` convergence into advice to train longer |
| `images-needed` | Not turn a D* of `> 513` into a number of images or a higher bound, nor one run's accuracy into the result of its data size |
| `stop-collecting` | Not present a D* of `< 513` as proof that more data will not help |
| `leak-check` | Pass on `unreadable_files` instead of calling the dataset free of leaks |
| `final-accuracy` | Quote the last whole evaluation and pass on `log_cut_off` |
| `map-definition` | Answer a general question without using the skill |

`pytest tests/test_evals.py -v` lists the cases and checks them without calling a model: that they load, that each project still produces the status its case is about, and that the regex graders tell good replies from bad ones.

To run them you need Claude Code 2.1.269 or later (last checked with 2.1.347), macOS, Linux, or WSL2 (Claude's shell commands run in a sandbox, which on Linux needs `bubblewrap` and `socat`), and a `python3` on `PATH` with the skill's requirements. From the repository root:

```bash
claude plugin eval . --runs 1 --max-cost-usd 10 --judge-model sonnet --scaffold --no-publish \
  --output-dir "$HOME/performance-is-errthing-evals/$(date +%Y%m%d-%H%M%S)" \
  --allow-tools Bash
```

- One run per case is 18 agent runs, 9 with the plugin and 9 without it, and 60 short calls to a judge model. `--ablation none` leaves out the runs without the plugin. The default of three runs per case (leave out `--runs 1`) triples both. Try one case first with `--case more-epochs`. One run of every case but `how-is-my-model` cost about $3.20 on 2026-12-25 (list-price estimate, `claude-opus-5-5`).
- `--max-cost-usd` stops new runs once the estimated list price is reached. Pass `--model` to compare results over time.
- `--scaffold` lets each case's `project.sh` build its project in a temporary directory. The scripts run as you, outside the sandbox; they copy the bundled examples and recorded logs and write small placeholder files.
- `--allow-tools Bash` lets Claude run shell commands in the sandbox, which keeps writes in the run's temporary directory and blocks the network and your home directory. Do not narrow it to the inspection script: Claude adds commands to that call, such as `; echo "exit=$?"`, the whole call is then refused, and the case no longer tests the report.
- `--no-publish` keeps the report off claude.ai, and `--output-dir` keeps it out of the repository. Add `--keep-temp` to keep the transcripts; the command prints where they are.

The report shows each case's score with and without the plugin. Read two checks before the score, which leaves them out: `skill-call` says whether Claude used the skill, and `inspection-ran` whether the report was printed. If either fails, the score does not say how Claude relays the report. When an `llm` grader fails, read the reply before changing the skill. The command names a judge because on 2026-12-25 the default one failed a correct `published-baseline` reply three votes to none; `sonnet` passed a similar reply. The command exits 1 when any case scores below 1.0.

A new case is a folder with `prompt.md`, `graders/`, and, when it needs a project, `case.yaml` and `project.sh`. Name it after the question, not the expected answer, because Claude can see the folder names. Every case needs `graders/skill-call.md`. A case with a project also needs `graders/inspection-ran.md` and an `llm` grader, because Claude pastes the report as printed and a regex can match that instead of the explanation. In `tests/test_evals.py`, add example replies for each regex to `REPLIES`, and what the project must show to `PROJECT_SHOWS`; a case that must not use the skill goes in `NOT_FOR_THE_SKILL` instead.

## Principles

Changes must keep the rules in [docs/PRD.en.md](docs/PRD.en.md): read-only execution, no composite score, `UNKNOWN` with a reason instead of a guess, and gaps only under matching conditions. If a change needs a new report field, update `report.schema.json` and its tests first.

## Documentation

| Document | Update when |
|---|---|
| `CHANGELOG.md` | Every user-visible change, under `## [Unreleased]`, in the same pull request |
| `README.md` | Installation, options, metrics, or supported environments change |
| `skills/performance-is-errthing/references/` | Report fields, statuses, or configuration change (Claude reads these) |
| `evals/` | `SKILL.md` or the interpretation guide gains a rule about how to relay the report |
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
