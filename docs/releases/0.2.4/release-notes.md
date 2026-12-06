A patch release with three fixes. The report `schema_version` stays `0.2.0`.

## Fixed

- **Stale-split guidance.** `validation_split_changed` used to suggest re-running validation and updating the run's split hash. A standalone validation does not update the run's `results.csv`, so following that advice attached the old accuracy to the new split and compared it with the new split's baselines. The warning now says to train a new run on the current split, record that run's hash as a new `training_runs` entry, and keep the old run's hash.
- **Personal-skill install.** The README now runs `mkdir -p ~/.claude/skills` before copying. Without that folder, `cp -R` put the skill's files directly into `~/.claude/skills`, with no `performance-is-errthing` folder.
- **jsonschema check.** jsonschema older than 4.18, installed alongside a separate `referencing` package, passed the dependency check and then crashed. The check now tests whether the validator accepts `registry`, and prints the one-line install hint if it does not.

## Upgrade

```bash
claude plugin marketplace update performance-is-errthing
```

```bash
claude plugin update performance-is-errthing@performance-is-errthing
```

Then restart Claude Code. Full history is in the [changelog](https://github.com/wookmin/performance-is-errthing/blob/main/CHANGELOG.md).

