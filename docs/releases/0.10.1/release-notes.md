A patch release with one fix and runnable examples you can try without a project of your own. The report `schema_version` stays `0.10.0`.

## Fixed

- **Zero GPU sample interval.** `--gpu-interval 0` is accepted, but on a host where `nvidia-smi` answers, the report failed schema validation and the run stopped with exit code 3. The report schema now accepts a sample interval of 0. Reports that were valid before are still valid. Found while checking the plugin on an NVIDIA GPU.

## Added

- **Examples from real logs.** `examples/ultralytics`, `examples/detectron2`, and `examples/mmdetection` join the `evaluations.json` examples. Copy one and inspect it:

  ```bash
  cp -R skills/performance-is-errthing/examples/ultralytics /tmp/pie-example && python3 skills/performance-is-errthing/scripts/run_inspection.py --project /tmp/pie-example
  ```

- **Install check.** In a clone of the repository, `python3 scripts/check_install.py [SKILL_DIR]` runs a skill, such as your installed copy, on every bundled example. It checks each report against the schema, the expected framework and metrics, and that no example file changed. CI runs it on Linux, macOS, and Windows with only the runtime requirements installed.

## Validation

The plugin was checked from installation to report on macOS (Apple M3, no NVIDIA GPU) and on Ubuntu with an NVIDIA GeForce RTX 5060 Ti. On the NVIDIA host, the GPU details, `gpu_memory_used`, and `gpu_compute_activity` matched `nvidia-smi` both idle and under training load. NVIDIA GPUs on Windows have not been checked. Details are in [docs/validation/install.md](https://github.com/wookmin/performance-is-errthing/blob/main/docs/validation/install.md).

## Upgrade

```bash
claude plugin marketplace update performance-is-errthing
```

```bash
claude plugin update performance-is-errthing@performance-is-errthing
```

Then restart Claude Code. Full history is in the [changelog](https://github.com/wookmin/performance-is-errthing/blob/main/CHANGELOG.md).
