---
name: performance-is-errthing
description: Read-only, evidence-based performance diagnostics for Ultralytics YOLO object detection projects. Reports accuracy (mAP50-95, mAP50), training convergence, dataset profile and train/val leakage, GPU memory and activity, throughput, and runtime compatibility, and compares against a baseline only when evaluation conditions match. Use when the user asks how well their YOLO or computer vision model is performing, whether training converged, whether their dataset has problems or leakage, how their hardware is being used, or what limits their model's performance.
license: MIT
compatibility: Requires Python 3.10+ with PyYAML and jsonschema 4.18+. Runs on Linux, macOS, and Windows, with or without a GPU; GPU metrics require nvidia-smi.
argument-hint: "[project-dir]"
metadata:
  version: "0.2.4"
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
   - If it exits with `ModuleNotFoundError` or a "requires PyYAML/jsonschema" message, tell the user to run `pip install -r "${CLAUDE_SKILL_DIR}/scripts/requirements.txt"`. Do not install it yourself unless they ask.
   - Exit code 2 means invalid input (for example an invalid `inspector.yaml`); show the error to the user. Exit code 3 is a bug in this skill; report it as one.

3. **Present the report.** Show the Markdown output, including the Training Progress bar exactly as printed, then explain it in the user's language. Read [references/interpreting-results.md](references/interpreting-results.md) before explaining metrics, statuses, or comparability for the first time.

4. **Explain what was not computed.** For each item under "Not Computed", say what input would make it computable. If the user wants baselines, throughput comparison, or device information, point them to [references/configuration.md](references/configuration.md) for `inspector.yaml`.

5. **Walk through observations in order:** observed fact → possible causes → how to verify. Do not add effects or priorities the report does not state.

## Scope (v0.2)

Supported: Ultralytics YOLO detection (`ultralytics` 8.x), YOLO-format datasets inside the project directory, Linux CPU and NVIDIA GPU queries. A dataset outside the project directory is not read; the data profile is then `UNKNOWN`. Data saturation (`data_sufficiency`) is estimated only from a `scaling_runs.yaml` listing runs at several data scales; otherwise it is `UNKNOWN`. Interpret it with `references/interpreting-results.md` (Data saturation). If the project is outside this scope, say so plainly instead of interpreting partial results as a diagnosis.
