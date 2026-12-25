## What changed

## Why

## Testing

- [ ] `pytest --cov` passes with coverage at or above 80%
- [ ] `ruff check skills tests scripts` and `mypy skills/performance-is-errthing/scripts --ignore-missing-imports` pass
- [ ] New behavior started with a failing test

## Type of change

- [ ] `fix:` bug fix
- [ ] `feat:` new feature
- [ ] `refactor:` / `perf:` / `test:` / `docs:` / `chore:` / `ci:`

## Checklist

- [ ] Keeps the rules in [docs/PRD.en.md](../docs/PRD.en.md): read-only, no composite score, `UNKNOWN` with a reason, gaps only under matching conditions
- [ ] Report fields changed? `report.schema.json` and its tests updated first; a breaking change bumps `SCHEMA_VERSION`
- [ ] User-visible change listed under `## [Unreleased]` in `CHANGELOG.md`
- [ ] Docs updated where behavior changed (README, references, TROUBLESHOOTING)
- [ ] No secrets, absolute paths, or private data in code, fixtures, or output
