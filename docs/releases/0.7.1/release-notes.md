A patch release with six fixes. Two of them make comparisons stricter, so check your `evaluations.json` after upgrading (see "Check your inputs" below). The report `schema_version` stays `0.7.0`.

## Fixed

- **Precision in deployment comparisons.** In `deployment`, a device measurement could be paired with an accuracy record that did not state its precision. An INT8 latency could then sit next to an FP32 accuracy. Now every condition a measurement record declares must also be on the accuracy record, with the same value. Three conditions are exempt because they do not change accuracy: `device`, `batch_size`, and `includes_pre_post`. A setup that breaks this rule is `unmeasured`, with the reason.
- **Input size for latency and throughput.** `latency_p50`, `latency_p95`, and `throughput` now require `input_size`, as the requirements already did for throughput baselines. A comparison without it is `PARTIAL`, not same-condition. For a model that does not take images, put its input specification, such as a sequence length, in `input_size`.
- **Saturation bar at sizes outside the curve's range.** When the current run's data size lay outside the curve's supported range, the curve was still read there. The size is outside that range when it is below the smallest scale, or when doubling it goes past `max_extrapolation`. The affected values are the curve value, the below-the-curve warning, and the doubling gain. They are now not given, and the Markdown says the size is outside the supported range. The accuracy gap and data status are still shown.
- **Baselines for a training log.** An `evaluations.json` with baselines but no records was rejected. You can now declare only baselines and compare them with the record read from a Detectron2 or MMDetection log.
- **Very large numbers.** An integer too large for a float in a Detectron2 or MMDetection log stopped the whole report. That value is now `UNKNOWN`. In `evaluations.json`, a value whose magnitude is above 1e12 is refused, so a gap can no longer come out as infinity.

## Check your inputs

- Add `input_size` to the `conditions` of latency and throughput records and their baselines.
- In a `deployment` section, make each setup's accuracy record carry the same `precision`, and any other condition its device measurements declare. The example in `examples/deployment/` now declares `precision: "int8"` on its accuracy records.

## Upgrade

```bash
claude plugin marketplace update performance-is-errthing
```

```bash
claude plugin update performance-is-errthing@performance-is-errthing
```

Then restart Claude Code. Full history is in the [changelog](https://github.com/wookmin/performance-is-errthing/blob/main/CHANGELOG.md).
