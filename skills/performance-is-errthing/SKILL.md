---
name: performance-is-errthing
description: Read-only, evidence-based performance diagnostics for machine learning models. For Ultralytics YOLO object detection projects (and the box metrics of segment, pose, and OBB runs) it reports accuracy (mAP50-95, mAP50), training convergence, dataset profile and train/val leakage, GPU memory and activity, throughput, and runtime compatibility. For Detectron2 and MMDetection 3.x projects it reads COCO box AP from their training logs. For any model, including classification and regression, it reads evaluation results declared in evaluations.json (such as top-1 accuracy or RMSE). It compares against a baseline only when evaluation conditions match. Use when the user asks how well their model is performing, how it compares with a baseline or previous model, whether training converged, whether their dataset has problems or leakage, how their hardware is being used, or what limits their model's performance.
license: MIT
compatibility: Requires Python 3.10+ with PyYAML and jsonschema 4.18+. Runs on Linux, macOS, and Windows, with or without a GPU; GPU metrics require nvidia-smi.
argument-hint: "[project-dir]"
metadata:
  version: "0.13.0"
---

# performance-is-errthing

Diagnose an AI project's performance from the evidence it already contains. A Python script collects and computes every value. Your job is to run it and explain its output faithfully.

## Rules

- **Never change, recompute, round differently, or invent a number.** Quote values exactly as the report gives them.
- **Never express a gap as a ratio of the baseline** ("96% of the baseline", "85% of target speed"). Use the report's form: `current 82.0%, baseline 85.2%, gap −3.2pp`.
- **Never present `UNKNOWN` as zero, bad, or good.** Say it could not be computed, why, and what input would allow it.
- **Never claim an expected improvement** ("adding data will gain 3pp"). Observations give facts, possible causes, and a way to verify; stop there.
- **Never combine metrics into an overall score.**
- **Stay read-only.** Do not train, run inference, load checkpoints, install packages, or edit project files as part of this skill.

## Steps

1. **Pick the project directory.** Use `$ARGUMENTS` if the user gave a path; otherwise use the current working directory.

2. **Run the inspection.**

   ```bash
   python3 "${CLAUDE_SKILL_DIR}/scripts/run_inspection.py" --project <project-dir>
   ```

   - Add `--json` when you need the structured report (field definitions: `assets/schemas/report.schema.json`).
   - GPU sampling takes about 3 seconds. `--gpu-samples 1` makes it faster.
   - If the user names a run (a directory or a run file), add `--run <path relative to the project>`. Never move, rename, or delete run files to change which run is analyzed.
   - If it exits with `ModuleNotFoundError` or a "requires PyYAML/jsonschema" message, tell the user to run `pip install -r "${CLAUDE_SKILL_DIR}/scripts/requirements.txt"`. Do not install it yourself unless they ask.
   - Exit code 2 means invalid input (for example an invalid `inspector.yaml` or `evaluations.json`); show the error to the user. Exit code 3 is a bug in this skill; report it as one.

3. **Present the report** in the user's language. Read [references/interpreting-results.md](references/interpreting-results.md) before explaining metrics, statuses, or comparability for the first time.

   - **If the user asked for a diagnosis or gave no question:** paste the whole Markdown output as printed, then explain it.
   - **If the user asked a specific question:** answer it first, then paste the table rows, bars, and lines the answer rests on, as printed. End by offering the full report.

4. **Say which framework was analyzed.** The report's "Framework" line names it, the log it read, and how that run was chosen. If it was the most recently modified of several, say so and offer `--run` or `run` in `inspector.yaml`. If `newest_run_unknown` is raised, do not call the analyzed run the latest: say that the file times are those of a copy, and ask which run is meant before drawing conclusions from its values. If `cross_validation_fold` is raised, give the mean and the range of the folds as the result, not the value of the one analyzed. If `run_search_incomplete` is raised, say which paths could not be read and that the analyzed run may not be the newest. If it also lists run files of another framework, say those were not analyzed. If it says none detected, no training run file was found and only `evaluations.json` and the project files were read; if it says none that is supported, name the log and say that its format is not read. For Detectron2 and MMDetection, convergence and the training bar are `UNKNOWN` by design in this version; say they are not supported yet rather than listing them as problems. Their dataset is profiled only when `coco` in `inspector.yaml` names the COCO annotation files; if the data profile is `UNKNOWN` for that reason, point to "COCO datasets" in `references/configuration.md`. Never guess dataset paths from Python configs.

5. **Explain what was not computed.** For each item under "Not Computed", say what input would make it computable. If the user wants baselines, throughput comparison, or device information, point them to [references/configuration.md](references/configuration.md) for `inspector.yaml`. For a model without YOLO training files (for example classification or regression), or to compare setups on a deployment device, point them to the `evaluations.json` section there and the files in `examples/`. When a comparison or diagnostic is not applied because a split hash, evaluator version, checkpoint hash, or condition is missing, point them to "Recording an evaluation" there: `scripts/record_evaluation.py`, run right after their next evaluation. Never compute a hash now for a past evaluation.

6. **Walk through observations in order:** observed fact → possible causes → how to verify. Do not add effects or priorities the report does not state.

## Scope

Supported: Ultralytics YOLO detection (`ultralytics` 8.x) and the box metrics of segment, pose, and OBB runs, Detectron2 `metrics.json` and MMDetection 3.x `vis_data/scalars.json` training logs (COCO box evaluations; the metrics use the last, and every evaluation is a record the diagnostic rules can read as a series), YOLO-format datasets and COCO-format datasets named under `coco` in `inspector.yaml`, inside the project directory, CPU and NVIDIA GPU queries. Any detection, classification, or regression model can be read and compared through `evaluations.json`; for those records the report shows values, sources, and baseline comparisons, and diagnostic rules (degradation, convergence, train/val gap, metric relations) only where the user declared thresholds under `diagnostics`. A metric relation has a cause only when the record carries diagnostic evidence (per-class F1, a confusion matrix, AP by IoU, or the error distribution) that agrees with its metrics. Never suggest threshold values yourself; point to `references/configuration.md` (Diagnostic rules). In a project with only `evaluations.json`, the YOLO metrics are `UNKNOWN` because there is no YOLO run; say that they do not apply rather than listing them as problems. A dataset outside the project directory is not read; the data profile is then `UNKNOWN`. Data saturation (`data_sufficiency`) is estimated only from a `scaling_runs.yaml` listing runs at several data scales; otherwise it is `UNKNOWN`. Interpret it and the Saturation Bar with `references/interpreting-results.md` (Data saturation, Saturation bar). Never call the saturation point a maximum, and never say a target is unreachable. If the project is outside this scope, say so plainly instead of interpreting partial results as a diagnosis.
