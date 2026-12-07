A minor release that separates the YOLO analysis from the common engine, adds a definition to every metric, and makes the deployment comparison stricter about what counts as one setup. The report `schema_version` is now `0.6.0`. It is a breaking change for tools that read the JSON report: every metric entry now has three required fields. Reports at 0.5.0 and earlier still validate.

## Changed

- **Breaking (report schema 0.6.0).** Every entry in `metrics` now carries:
  - `definition`: kind, unit, direction, aggregation, and required conditions
  - `raw_value` and `raw_scale`: the value as the source reported it

  Values, statuses, comparability, and reasons are unchanged; every golden report was checked field by field. The accuracy metrics declare `raw_scale: "fraction"`, and GPU activity keeps the `nvidia-smi` percent reading.
- **Ultralytics adapter.** The YOLO analysis now sits behind an adapter. The common engine has no framework names and imports no adapter, and a test enforces this. The engine covers evaluations, comparisons, the saturation fit and bar, environment best, and report assembly. Metric definitions and detection rules each have their own module. `CONTRIBUTING.md` lists the modules.
- **Saturation for other metrics.** Asking for a saturation estimate on a metric that is not a validated accuracy ratio, such as `rmse`, now gives `UNKNOWN` (`unsupported_metric`) with the reason. Before, it rejected `scaling_runs.yaml` as invalid.

## Fixed

- **One setup, one model.** In `deployment`, a measurement now counts for a setup only if it describes the same setup as the accuracy record. That means:
  - the same `model.id` and `model.version`
  - the same values for the accuracy metric's required conditions, such as `input_size`
  - equal values for any other condition both records declare, such as `precision`; `device` and `batch_size` are exempt

  Before, a setup could combine one model's accuracy with another model's latency.
- **Latency and throughput need their scope.** These metrics now require `includes_pre_post` (whether pre- and post-processing were timed). Without it, a comparison is `PARTIAL` and a deployment constraint is `unmeasured`.
- **Saturation stays inside the supported range.**
  - The curve is no longer read below the smallest observed data scale. A small `D*` could give a negative saturation-point accuracy or stop the report with a division by zero.
  - Interval bounds and "images to the saturation point" outside the supported range are now shown as `> N` or `< N`, not as counts.
  - A setup whose `D*` is outside that range is left out of the saturation-point ranking.
- **Overflowing numbers.** `evaluations.json` and YAML inputs now refuse numbers that overflow to infinity, such as `1e999`. These used to pass as measured values.

## Upgrading your inputs

If `evaluations.json` has latency or throughput records, add `includes_pre_post` (true or false) to their `conditions`. If it has a `deployment` section, each setup's accuracy record and measurement records must use the same `model.id` and `model.version`. See `references/configuration.md`.

## Upgrade

```bash
claude plugin marketplace update performance-is-errthing
```

```bash
claude plugin update performance-is-errthing@performance-is-errthing
```

Then restart Claude Code. Full history is in the [changelog](https://github.com/wookmin/performance-is-errthing/blob/main/CHANGELOG.md).
