"""Assemble the report, derive rule-based observations, and render Markdown."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from common import SCHEMA_VERSION, TOOL_NAME, TOOL_VERSION

IMBALANCE_RATIO = 10

NOTES = (
    (
        "utilization.gpu is the fraction of the sampling period during which one or more GPU kernels were "
        "executing. It does not represent efficiency relative to peak compute."
    ),
    "High memory utilization does not by itself indicate good performance.",
    (
        "Gaps are reported in percentage points (accuracy) or fps (throughput) and only when evaluation "
        "conditions match. They are never expressed as a ratio of the baseline."
    ),
)

REQUIRED_INPUTS = {
    "box_map50_95": ["results.csv from an Ultralytics detection training run containing this metric"],
    "box_map50": ["results.csv from an Ultralytics detection training run containing this metric"],
    "training_convergence": ["results.csv with at least max(min_epochs, window + 1) epochs of the primary metric"],
    "data_sufficiency": [
        ("scaling_runs.yaml listing training runs at min_sizes (default 4) or more data scales, trained under "
        "identical conditions and evaluated on one fixed evaluation split")
    ],
    "gpu_memory_used": ["an NVIDIA GPU on the analysis host with nvidia-smi available"],
    "gpu_compute_activity": ["an NVIDIA GPU on the analysis host with nvidia-smi available"],
    "throughput": ["throughput_measurements in inspector.yaml (and throughput_baselines for a comparison)"],
    "runtime_compatibility": ["exact ultralytics or torch versions in uv.lock, poetry.lock, Pipfile.lock, or pinned requirements"],
}
DATA_PROFILE_INPUTS = [
    ("a dataset YAML with train, val and names inside the project directory, referenced by the run's "
    "args.yaml data path or the only such YAML in the project"),
]


def _pp(value: float) -> str:
    return f"{value * 100:.1f}pp"


def _observation(id_: str, severity: str, fact: str, causes: list[str], verification: str, evidence: list[str]) -> dict:
    return {
        "id": id_, "severity": severity, "fact": fact,
        "possible_causes": causes, "verification": verification, "evidence": evidence,
    }


def _leakage_observations(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    observations = []
    for finding in findings:
        if finding["check"] == "exact_duplicate":
            observations.append(_observation(
                "exact_duplicate", "ERROR",
                f"{finding['count']} identical image(s) appear in more than one split.",
                ["validation or test scores may be inflated because the model has seen these images during training"],
                "remove the duplicates from val/test, re-run validation, and compare the primary metric",
                ["leakage_findings"],
            ))
        elif finding["check"] == "session_overlap":
            observations.append(_observation(
                "session_overlap", "WARNING",
                f"{finding['count']} capture session(s) have images in more than one split.",
                ["adjacent frames from the same session are near-duplicates, which can inflate validation scores"],
                "split by session instead of by frame, re-train, and compare the primary metric",
                ["leakage_findings"],
            ))
    return observations


def _training_observations(metrics: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    convergence = metrics.get("training_convergence")
    if not convergence or convergence["status"] == "UNKNOWN":
        return []
    conditions = convergence["provenance"]["conditions"]
    observations = []
    if convergence["value"] == "NOT_MET":
        observations.append(_observation(
            "not_converged", "WARNING",
            f"{conditions['metric_id']} improved on its previous best by {_pp(conditions['max_improvement'])} and "
            f"rose by {_pp(conditions.get('window_rise', 0.0))} within the last {conditions['window']} epochs "
            f"(threshold {_pp(conditions['delta'])}).",
            ["training stopped before the metric plateaued (too few epochs or early stopping)"],
            "continue training or increase epochs, then check whether the primary metric plateaus",
            ["training_convergence"],
        ))
    if conditions.get("overfitting_suspected"):
        observations.append(_observation(
            "overfitting_suspected", "WARNING",
            f"After its minimum at epoch {conditions['val_loss_min_epoch']}, validation loss did not decrease over "
            f"the last {conditions['window']} epochs and ended higher than it started.",
            ["overfitting to the training set"],
            "compare validation results of best.pt and last.pt; try stronger augmentation or earlier stopping",
            ["training_convergence"],
        ))
    return observations


def _data_observations(profile: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not profile:
        return []
    observations = []
    splits = profile["splits"]
    malformed = sum(s["malformed_labels"] for s in splits.values())
    missing = sum(s["images"] - s["labels"] for s in splits.values())
    empty = sum(s["empty_labels"] for s in splits.values())
    if malformed:
        observations.append(_observation(
            "malformed_labels", "WARNING", f"{malformed} label file(s) contain invalid lines.",
            ["annotation export errors", "class indices outside the names list", "coordinates outside [0, 1]"],
            "inspect the label files and fix or remove invalid lines", ["data_profile"],
        ))
    if missing:
        observations.append(_observation(
            "missing_labels", "INFO", f"{missing} image(s) have no label file.",
            ["intentional background images", "annotations missing for these images"],
            "confirm that unlabeled images are intended as background", ["data_profile"],
        ))
    if empty:
        observations.append(_observation(
            "empty_labels", "INFO", f"{empty} label file(s) are empty.",
            ["intentional background images", "annotations missing for these images"],
            "confirm that empty label files are intended as background", ["data_profile"],
        ))
    counts = profile["class_counts"]
    zero = sorted(name for name, count in counts.items() if count == 0)
    if zero:
        observations.append(_observation(
            "empty_class", "WARNING", f"{len(zero)} class(es) have no instances: {', '.join(zero[:10])}.",
            ["unused classes in data.yaml", "annotations missing for these classes"],
            "remove unused classes or collect examples for them", ["data_profile"],
        ))
    present = {name: count for name, count in counts.items() if count > 0}
    if len(present) >= 2:
        most, least = max(present, key=lambda n: present[n]), min(present, key=lambda n: present[n])
        ratio = present[most] / present[least]
        if ratio >= IMBALANCE_RATIO:
            observations.append(_observation(
                "class_imbalance", "WARNING",
                f"'{most}' has {present[most]} instances and '{least}' has {present[least]} ({ratio:.1f}x).",
                ["minority classes may be under-learned"],
                "check per-class AP in Ultralytics validation output for the minority classes",
                ["data_profile"],
            ))
    return observations


def _comparison_observations(metrics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    observations = []
    for item in metrics:
        if item["comparability"] in {"PARTIAL", "NOT_COMPARABLE"}:
            observations.append(_observation(
                f"baseline_{item['comparability'].lower()}_{item['metric_id']}", "INFO",
                f"The {item['metric_id']} baseline was not compared: {item['reason']}.",
                ["the baseline was measured under different or unverified conditions"],
                "measure the baseline with the same evaluator version, evaluation split, and conditions",
                [item["metric_id"]],
            ))
    return observations


def _split_observations(metrics: list[dict[str, Any]], profile: dict[str, Any] | None) -> list[dict[str, Any]]:
    current = (profile or {}).get("val_split_hash")
    if not current:
        return []
    stale = [
        m["metric_id"] for m in metrics
        if m["status"] == "MEASURED"
        and m["provenance"].get("target", {}).get("split_hash") not in {None, current}
    ]
    if not stale:
        return []
    return [_observation(
        "validation_split_changed", "WARNING",
        f"The validation split recorded for the analyzed run differs from the current one; "
        f"{', '.join(stale)} were computed on the recorded split, not the current split.",
        ["validation images or labels were added, removed, or edited after training"],
        ("train a new run on the current split and record that run's split hash under training_runs; "
         "keep the hash recorded for this run, since a standalone validation does not update its results.csv"),
        stale,
    )]


def _run_observations(runs: dict[str, Any]) -> list[dict[str, Any]]:
    if runs["count"] < 2:
        return []
    return [_observation(
        "multiple_runs", "INFO",
        f"{runs['count']} training runs were found; the most recently modified one was analyzed: {runs['selected']}.",
        ["several experiments in the project; file modification times can change when the project is copied"],
        "confirm the analyzed run is the one you meant, or remove or move older runs",
        ["box_map50_95", "training_convergence"],
    )]


def _scaling_observations(scaling: dict[str, Any] | None) -> list[dict[str, Any]]:
    decline = (scaling or {}).get("decline")
    if not scaling or not decline:
        return []
    return [_observation(
        "data_scale_decline", "WARNING",
        (f"Mean {scaling['metric_id']} at {decline['images']} training images is {decline['drop_pp']:.2f}pp below the "
         f"{decline['reference_images']}-image scale, more than the {decline['tolerance_pp']:.2f}pp tolerance. "
         "The saturation curve was not fitted. This is measured only at the listed scales and says nothing about "
         "scales that were not run."),
        [
            "label errors in the added images",
            "the added images differ in distribution from the validation set",
            "too little training for the larger data size (same epochs, more images per epoch)",
            "sample-wise double descent near the scale where model capacity and data size meet",
        ],
        (f"inspect the labels of images added between {decline['reference_images']} and {decline['images']}, "
         "repeat that scale with another seed or subset, and check whether its best epoch is the last epoch"),
        ["data_sufficiency"],
    )]


def _saturation_observations(progress: dict[str, Any] | None) -> list[dict[str, Any]]:
    saturation = (progress or {}).get("saturation") or {}
    if not saturation.get("below_scaling_curve"):
        return []
    observed, curve = saturation["observed"], saturation["curve_at_observed"]
    interval = curve["interval"]
    return [_observation(
        "below_scaling_curve", "WARNING",
        (f"The analyzed run's {saturation['metric_id']} ({observed['value'] * 100:.1f}%) is below the scaling curve's "
         f"{interval['level']:.0%} prediction interval at the same data size ({observed['images']} images: "
         f"{interval['lower'] * 100:.1f}–{interval['upper'] * 100:.1f}%)."),
        [
            "variation across seeds or data subsets",
            "shorter or interrupted training compared with the scaling runs",
            "training images that differ from the scaling runs' data at the same size",
        ],
        ("repeat the analyzed run with another seed, compare its epochs and best epoch with the scaling runs, and "
         "check that its training images come from the same pool"),
        ["data_sufficiency", saturation["metric_id"]],
    )]


def build_observations(
    metrics: list[dict[str, Any]],
    profile: dict[str, Any] | None,
    findings: list[dict[str, Any]],
    runs: dict[str, Any],
    data_scaling: dict[str, Any] | None = None,
    progress: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    by_id = {m["metric_id"]: m for m in metrics}
    return (
        _run_observations(runs)
        + _scaling_observations(data_scaling)
        + _saturation_observations(progress)
        + _leakage_observations(findings)
        + _split_observations(metrics, profile)
        + _training_observations(by_id)
        + _data_observations(profile)
        + _comparison_observations(metrics)
    )


def build_report(
    *,
    config: dict[str, Any],
    devices: list[dict[str, Any]],
    metrics: list[dict[str, Any]],
    data_profile: dict[str, Any] | None,
    findings: list[dict[str, Any]],
    runs: dict[str, Any],
    generated_at: datetime,
    data_profile_reason: str | None = None,
    data_scaling: dict[str, Any] | None = None,
    progress: dict[str, Any] | None = None,
    evaluations: dict[str, Any] | None = None,
    environment_best: dict[str, Any] | None = None,
) -> dict[str, Any]:
    unavailable = (
        {"data_profile_unavailable": {
            "reason": data_profile_reason or "the dataset could not be profiled",
            "required_inputs": list(DATA_PROFILE_INPUTS),
        }}
        if data_profile is None else {}
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "tool": {"name": TOOL_NAME, "version": TOOL_VERSION},
        "generated_at": generated_at.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": config,
        "devices": devices,
        "metrics": metrics,
        "data_profile": data_profile,
        **unavailable,
        "data_scaling": data_scaling,
        "progress": progress or {"training": {"reason": "not evaluated", "required_inputs": ["a training run"]}},
        "evaluations": evaluations or {"reason": "not evaluated", "required_inputs": ["evaluation records"]},
        "environment_best": environment_best or {"reason": "not evaluated", "required_inputs": ["a deployment section"]},
        "leakage_findings": findings,
        "observations": build_observations(metrics, data_profile, findings, runs, data_scaling, progress),
        "notes": list(NOTES),
        "uncomputed": [
            {"metric_id": m["metric_id"], "reason": m["reason"], "required_inputs": REQUIRED_INPUTS[m["metric_id"]]}
            for m in metrics if m["status"] == "UNKNOWN"
        ],
    }


def _signed(value: float, digits: int = 1) -> str:
    sign = "−" if value < 0 else "+"
    return f"{sign}{abs(value):.{digits}f}"


def _format_value(value: Any, unit: str) -> str:
    if value is None:
        return "—"
    if unit == "ratio":
        return f"{value * 100:.1f}%"
    if unit == "GiB":
        return f"{value:.2f} GiB"
    if unit == "fps":
        return f"{value:.1f} fps"
    if unit == "images":
        if isinstance(value, dict):
            return f"> {value['greater_than']} images" if "greater_than" in value else f"< {value['less_than']} images"
        return f"{value} images"
    if unit == "state_by_check":
        return ", ".join(f"{k}: {v}" for k, v in value.items())
    return str(value)


def _comparison(item: dict[str, Any]) -> str:
    current = _format_value(item["value"], item["unit"])
    if item["gap_pp"] is not None:
        baseline = _format_value(item["baseline"]["value"], "ratio")
        return f"current {current}, baseline {baseline}, gap {_signed(item['gap_pp'])}pp"
    if item["gap_fps"] is not None:
        baseline = _format_value(item["baseline"]["value"], "fps")
        return f"current {current}, baseline {baseline}, gap {_signed(item['gap_fps'])} fps"
    return current


def _device_rows(devices: list[dict[str, Any]]) -> list[str]:
    rows = ["| Role | Source | Details |", "|---|---|---|"]
    for device in devices:
        if device["role"] == "analysis_host":
            cpu = device.get("cpu") or {}
            gpus = ", ".join(g["name"] for g in device.get("gpus", [])) or "no NVIDIA GPU detected"
            parts = [f"{device['os']['name']} {device['os']['version']}".strip(), cpu.get("model", ""), gpus]
            if device.get("ram_gib"):
                parts.append(f"{device['ram_gib']} GiB RAM")
            details = "; ".join(p for p in parts if p)
        else:
            details = device.get("label") or device.get("reason", "")
        rows.append(f"| {device['role']} | {device['source']} | {details} |")
    return rows


def _metric_rows(metrics: list[dict[str, Any]]) -> list[str]:
    rows = ["| Metric | Value | Status | Comparability | Source |", "|---|---|---|---|---|"]
    for item in metrics:
        source = item["provenance"]["source"] if item["provenance"] else (item["reason"] or "")
        rows.append(
            f"| {item['metric_id']} | {_comparison(item)} | {item['status']} | {item['comparability']} | {source} |"
        )
    return rows


def _data_rows(
    profile: dict[str, Any] | None, findings: list[dict[str, Any]], unavailable: dict[str, Any] | None
) -> list[str]:
    if not profile:
        if not unavailable:
            return ["Dataset could not be profiled."]
        return [f"Dataset could not be profiled: {unavailable['reason']}. Needs: {'; '.join(unavailable['required_inputs'])}"]
    rows = [f"Source: `{profile['source']}`", f"Validation split hash: `{profile.get('val_split_hash') or '—'}`", "", "| Split | Images | Labels | Empty | Malformed |", "|---|---|---|---|---|"]
    for split, data in profile["splits"].items():
        rows.append(f"| {split} | {data['images']} | {data['labels']} | {data['empty_labels']} | {data['malformed_labels']} |")
    counts = ", ".join(f"{name}: {count}" for name, count in profile["class_counts"].items())
    rows += ["", f"Instances per class: {counts}"]
    for finding in findings:
        rows.append(f"- **{finding['severity']}** {finding['check']}: {finding['count']} ({', '.join(finding['examples'][:3])})")
    return rows


def _training_rows(metrics: list[dict[str, Any]]) -> list[str]:
    convergence = next((m for m in metrics if m["metric_id"] == "training_convergence"), None)
    if not convergence or convergence["status"] == "UNKNOWN":
        return [f"Convergence: UNKNOWN ({convergence['reason'] if convergence else 'not evaluated'})"]
    c = convergence["provenance"]["conditions"]
    summary = (
        f"Convergence: **{convergence['value']}** — over the last {c['window']} epochs: improvement on previous best "
        f"{_pp(c['max_improvement'])}, rise within window {_pp(c.get('window_rise', 0.0))} (threshold "
        f"{_pp(c['delta'])} for both), slope {_signed(c['slope_per_epoch'] * 100, 2)}pp/epoch."
    )
    return [summary]


def _scaling_rows(metrics: list[dict[str, Any]], scaling: dict[str, Any]) -> list[str]:
    sufficiency = next(m for m in metrics if m["metric_id"] == "data_sufficiency")
    scales = f"{len(scaling['points'])} runs at {scaling['distinct_scales']} data scales"
    if sufficiency["status"] == "UNKNOWN":
        return [f"D*: UNKNOWN ({sufficiency['reason']}). Input: {scales}."]
    fit, interval = scaling["fit"], sufficiency["uncertainty"]
    rows = [
        f"D* (`{scaling['metric_id']}`, epsilon {_pp(scaling['epsilon'])} per doubling): "
        f"**{_format_value(sufficiency['value'], 'images')}**"
        + ("" if scaling["d_star_out_of_range"] or interval is None else
           f", {interval['level']:.0%} bootstrap interval {interval['lower']}–{interval['upper']} images"),
        (f"- Fit: A(D) = {fit['a_inf']:.4f} − {fit['a']:.4g}·D^−{fit['b']:.3f}, residual RMSE {_pp(fit['residual_rmse'])}, "
        f"{scales}, largest {scaling['max_observed_images']} images"),
        (f"- Asymptote A∞ {fit['a_inf'] * 100:.1f}% ({fit['a_inf_interval']['lower'] * 100:.1f}–"
        f"{fit['a_inf_interval']['upper'] * 100:.1f}%). D* is where doubling the data stops paying off, "
        "not where a target accuracy is reached."),
    ]
    target = scaling["target"]
    if target:
        rows.append(f"- target {target['value'] * 100:.1f}%: the best observed run is "
                    f"{'at or above' if target['observed_met'] else 'below'} it; the Saturation Bar section shows how it "
                    "relates to the A∞ interval")
    holdout = scaling["holdout"]
    if holdout:
        rows.append(f"- Holdout: fitted without {holdout['held_out_images']} images, predicted "
                    f"{holdout['predicted'] * 100:.2f}% vs actual {holdout['actual'] * 100:.2f}% "
                    f"({_signed(holdout['error_pp'], 2)}pp); coverage of the "
                    f"{holdout['interval']['level']:.0%} prediction interval {holdout['coverage']:.0%}")
    else:
        rows.append(f"- Holdout: not run ({scaling['holdout_unavailable']})")
    if scaling["unconverged_runs"]:
        rows.append(f"- **WARNING** best epoch is the last epoch in {len(scaling['unconverged_runs'])} run(s); their "
                    f"accuracy may still have been rising, which may distort D*: {', '.join(scaling['unconverged_runs'])}")
    return rows


BAR_WIDTH = 40


def progress_bar(start: float, best: float) -> str:
    """A fixed-width bar on the metric's 0–100% axis: ▓ up to the first epoch, █ for the gain, ░ for the rest."""
    start_cells = min(BAR_WIDTH, max(0, round(start * BAR_WIDTH)))
    best_cells = min(BAR_WIDTH, max(start_cells, round(best * BAR_WIDTH)))
    return "▓" * start_cells + "█" * (best_cells - start_cells) + "░" * (BAR_WIDTH - best_cells)


def _progress_rows(progress: dict[str, Any]) -> list[str]:
    training = progress["training"]
    if "reason" in training:
        return [f"Training bar not drawn: {training['reason']}. Needs: {'; '.join(training['required_inputs'])}"]
    start, best = training["start"], training["best"]
    rows = [
        f"`{training['metric_id']}` · `{training['source']}`",
        "",
        "```text",
        (f"first epoch {start['value'] * 100:.1f}% → best {best['value'] * 100:.1f}% "
        f"(epoch {best['epoch']} of {training['epochs_logged']}, {_signed(training['gain_pp'])}pp)"),
        f"0% {progress_bar(start['value'], best['value'])} 100%",
        "```",
        "",
        (f"▓ value after the first logged epoch (epoch {start['epoch']}) · █ gain from further training · "
        f"convergence: {training['convergence']}"),
    ]
    if training["best_is_last_epoch"]:
        rows.append("- The best epoch is the last logged epoch; accuracy may still rise with more epochs.")
    return rows


def _measured(value: float | None, unit: str) -> str:
    if value is None:
        return "—"
    if unit == "ratio":
        return f"{value * 100:.1f}%"
    suffix = "" if unit == "unitless" else f" {unit}"
    return f"{value:g}{suffix}"


def _gap(comparison: dict[str, Any]) -> str:
    unit, gap = comparison["gap_unit"], comparison["gap"]
    if unit == "pp":
        text = f"{_signed(gap)}pp"
    else:
        suffix = "" if unit == "unitless" else f" {unit}"
        text = f"{'−' if gap < 0 else '+'}{abs(gap):g}{suffix}"
    return f"{text} ({comparison['change']})"


def _evaluation_value(metric: dict[str, Any], comparison: dict[str, Any] | None) -> str:
    unit = metric["definition"]["unit"]
    if metric["value"] is None:
        scale = f", {metric['raw_scale']} scale" if metric["raw_scale"] else ""
        return f"— (raw {metric['raw_value']:g}{scale})"
    current = _measured(metric["value"], unit)
    if comparison is None or comparison["gap"] is None:
        return current
    baseline = _measured(comparison["baseline_value"], unit)
    return f"current {current}, baseline {baseline}, gap {_gap(comparison)}"


def _evaluation_source(source: dict[str, Any]) -> str:
    if source["kind"] == "FILE":
        row = f" row {source['row']}" if "row" in source else ""
        return f"`{source['path']}`{row}"
    return "declared in evaluations.json" + (f" ({source['reference']})" if "reference" in source else "")


def _evaluation_record_rows(record: dict[str, Any]) -> list[str]:
    step = f" · {record['step']['unit']} {record['step']['value']}" if record["step"] else ""
    rows = [
        f"### `{record['evaluation_id']}` · {record['task']} · {record['model']['id']} · {record['split']} split{step}",
        "",
        (f"Evaluator: {record['evaluator']['package']} {record['evaluator']['version'] or '(version unknown)'} · "
        f"Source: {_evaluation_source(record['source'])}"),
        "",
        "| Metric | Value | Status | Level | Baseline | Comparability |",
        "|---|---|---|---|---|---|",
    ]
    notes = []
    for metric in record["metrics"]:
        for comparison in metric["comparisons"] or [None]:
            baseline = comparison["baseline_id"] if comparison else "—"
            comparability = comparison["comparability"] if comparison else "N/A"
            rows.append(f"| {metric['metric_id']} | {_evaluation_value(metric, comparison)} | {metric['status']} | "
                        f"{metric['support_level']} | {baseline} | {comparability} |")
            if comparison and comparison["reasons"]:
                notes.append(f"- `{metric['metric_id']}` vs `{baseline}`: {'; '.join(comparison['reasons'])}")
        if metric["reason"]:
            notes.append(f"- `{metric['metric_id']}`: {metric['reason']}")
        notes.append(f"- `{metric['metric_id']}` next level needs: {'; '.join(metric['next_level_inputs'])}")
    return [*rows, "", *notes, ""]


def _evaluation_rows(evaluations: dict[str, Any]) -> list[str]:
    if "reason" in evaluations:
        return [(f"Evaluation records not read: {evaluations['reason']}. "
                f"Needs: {'; '.join(evaluations['required_inputs'])}")]
    rows = []
    for record in evaluations["records"]:
        rows += _evaluation_record_rows(record)
    return rows[:-1]


def saturation_bar(observed: float | None, saturation: float, asymptote: float) -> str:
    """█ up to the current measurement, │ at the saturation point, ┊ at the asymptote, ░ elsewhere."""
    cells = ["░"] * BAR_WIDTH
    filled = 0 if observed is None else min(BAR_WIDTH, round(observed * BAR_WIDTH))
    cells[:filled] = ["█"] * filled
    marker = min(round(saturation * BAR_WIDTH), BAR_WIDTH - 1)
    reference = min(round(asymptote * BAR_WIDTH), BAR_WIDTH - 1)
    if reference <= marker:
        marker, reference = (marker, marker + 1) if marker < BAR_WIDTH - 1 else (BAR_WIDTH - 2, BAR_WIDTH - 1)
    cells[marker], cells[reference] = "│", "┊"
    return "".join(cells)


def _percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def _percent_range(interval: dict[str, Any]) -> str:
    return f"{interval['lower'] * 100:.1f}–{interval['upper'] * 100:.1f}%"


def _image_count(value: Any) -> str:
    if isinstance(value, dict):
        if "greater_than" in value:
            return f"> {value['greater_than']:,} (beyond the observed range)"
        return f"< {value['less_than']:,}"
    return f"{value:,}"


def _image_range(interval: dict[str, Any] | None) -> str:
    if interval is None:
        return ""
    return f" ({_image_count(interval['lower'])}–{_image_count(interval['upper'])})"


DATA_STATUS = {
    "below_saturation": "below the saturation size",
    "within_interval": "inside the saturation size interval",
    "at_or_above_saturation": ("at or above the saturation size: doubling the data is expected to gain less than "
                               "epsilon, which does not mean accuracy has reached the saturation point"),
}


def _target_row(target: dict[str, Any]) -> str:
    value, bounds, needed = _percent(target["value"]), target["asymptote_interval"], target["images_needed"]
    if target["relation"] == "below_asymptote_interval":
        return (f"- Target {value}: below the A∞ interval ({_percent_range(bounds)}); the curve predicts reaching it with "
                f"about {_image_count(needed['value'])} training images{_image_range(needed['interval'])}")
    if target["relation"] == "within_asymptote_interval":
        row = (f"- Target {value}: inside the A∞ interval ({_percent_range(bounds)}); the current experiments cannot "
               "tell whether adding data reaches it")
        return row + (f"; on the point estimate it needs about {_image_count(needed['value'])} training images"
                      if needed else "")
    return (f"- Target {value}: above the A∞ interval (upper {_percent(bounds['upper'])}); reaching it is not predicted "
            "by adding data alone with the current fit. Changing the model or input size changes the curve itself.")


def _saturation_rows(progress: dict[str, Any]) -> list[str]:
    bar = progress.get("saturation")
    if bar is None:
        return []
    if "reason" in bar:
        return [f"Saturation bar not drawn: {bar['reason']}. Needs: {'; '.join(bar['required_inputs'])}"]
    observed, point, asymptote = bar["observed"], bar["saturation"], bar["asymptote"]
    setting = " · ".join(str(part) for part in (bar["model"], bar["imgsz"] and f"imgsz {bar['imgsz']}") if part)
    rows = [
        (f"`{bar['metric_id']}`" + (f" · {setting}" if setting else "")
         + f" · saturation point: where doubling the data gains less than {_signed(bar['epsilon'] * 100)}pp"),
        "",
        "```text",
        f"0% {saturation_bar(observed and observed['value'], point['value'], asymptote['value'])} 100%",
        "```",
        "",
        "█ current measurement · │ saturation point · ┊ A∞ (reference)",
    ]
    saturation_text = f"saturation point {_percent(point['value'])} ({_percent_range(point['interval'])})"
    if observed is None:
        rows += [f"- current measurement not shown: {bar['observed_unavailable']}",
                 f"- Accuracy: {saturation_text}",
                 f"- Data: saturation point about {_image_count(point['images'])} images{_image_range(point['images_interval'])}"]
    else:
        curve, gain, extra = bar["curve_at_observed"], bar["doubling_gain_pp"], bar["additional_images"]
        rows += [
            (f"- Accuracy: current {_percent(observed['value'])} (`{observed['source']}`) · curve at the same data size "
             f"{_percent(curve['value'])} ({_percent_range(curve['interval'])}) · {saturation_text}, "
             f"gap {_signed(bar['accuracy_gap_pp'])}pp"),
            (f"- Data: current {observed['images']:,} images · saturation point about {_image_count(point['images'])} "
             f"images{_image_range(point['images_interval'])}, {DATA_STATUS[bar['data_status']]} · doubling the data: "
             f"{_signed(gain['value'])}pp ({gain['interval']['lower']:.1f}–{gain['interval']['upper']:.1f}pp) · "
             f"images to the saturation point: {_image_count(extra['value'])}{_image_range(extra['interval'])}"),
        ]
        if bar["below_scaling_curve"]:
            rows.append("- **WARNING** the current measurement is below the curve's prediction interval at the same "
                        "data size (see Observations)")
    rows.append(f"- A∞ {_percent(asymptote['value'])} ({_percent_range(asymptote['interval'])}) is approached only with "
                "unlimited data; the saturation point lies below it and is not a maximum.")
    if bar["target"]:
        rows.append(_target_row(bar["target"]))
    return rows


def _environment_value(value: float | None, unit: str) -> str:
    return _measured(value, unit) if value is not None else "—"


def _constraint_text(constraint: dict[str, Any], unit: str) -> str:
    sign = "≥" if constraint["direction"] == "higher_is_better" else "≤"
    return f"{constraint['metric_id']} {sign} {_measured(constraint['limit'], unit)}"


def _measured_ranking_rows(ranking: dict[str, Any], unit: str) -> list[str]:
    if "reason" in ranking:
        return [f"Measured accuracy ranking: UNKNOWN ({ranking['reason']})"]
    rows = ["Measured accuracy ranking (best among measured setups that meet the constraints):"]
    for position, entry in enumerate(ranking["ranked"], start=1):
        note = "best" if entry["setting_id"] in ranking["best"] else (
            f"{_signed(entry['difference'], 1 if entry['difference_unit'] == 'pp' else 4)}"
            + ("pp" if entry["difference_unit"] == "pp" else "" if entry["difference_unit"] == "unitless"
               else f" {entry['difference_unit']}"))
        rows.append(f"{position}. `{entry['setting_id']}` {_measured(entry['value'], unit)} ({note})")
    return rows


def _saturation_ranking_rows(ranking: dict[str, Any]) -> list[str]:
    if "reason" in ranking:
        return [f"Saturation-point ranking: UNKNOWN ({ranking['reason']})"]
    rows = ["Saturation-point ranking (A(D*) on each setup's own scaling curve, best among measured setups):"]
    for position, entry in enumerate(ranking["ranked"], start=1):
        note = "best" if entry["setting_id"] in ranking["best"] else f"{_signed(entry['difference_pp'])}pp"
        overlap = ", interval overlaps the best" if entry["overlaps_best"] else ""
        rows.append(f"{position}. `{entry['setting_id']}` {_percent(entry['value'])} "
                    f"({_percent_range(entry['interval'])}; {note}{overlap})")
    if not ranking["order_established"]:
        rows.append("- The order is not established: an interval overlaps the best setup's interval.")
    return rows


def _environment_rows(environment: dict[str, Any]) -> list[str]:
    if "reason" in environment:
        return [(f"Environment best not evaluated: {environment['reason']}. "
                f"Needs: {'; '.join(environment['required_inputs'])}")]
    units = {c["metric_id"]: c["unit"] for c in environment["constraints"]}
    accuracy_unit = environment["accuracy_unit"]
    constraints = ", ".join(_constraint_text(c, c["unit"]) for c in environment["constraints"]) or "none"
    header = " | ".join(["Setting", environment["accuracy_metric"], *units, "Status"])
    rows = [
        f"Deployment device: {environment['device']} · constraints: {constraints}",
        "",
        f"| {header} |",
        "|" + "---|" * (3 + len(units)),
    ]
    for setting in environment["settings"]:
        cells = [f"`{setting['setting_id']}`", _environment_value(setting["accuracy"]["value"], accuracy_unit)]
        cells += [f"{_environment_value(c['value'], units[c['metric_id']])} {c['status']}" for c in setting["constraints"]]
        cells.append("eligible" if setting["eligible"] else f"not ranked: {setting['reason']}")
        rows.append("| " + " | ".join(cells) + " |")
    rankings = environment["rankings"]
    return [*rows, "", *_measured_ranking_rows(rankings["measured_accuracy"], accuracy_unit), "",
            *_saturation_ranking_rows(rankings["saturation_point"])]


def _observation_rows(observations: list[dict[str, Any]]) -> list[str]:
    if not observations:
        return ["No rule-based observations."]
    rows = []
    for o in observations:
        rows += [
            f"### [{o['severity']}] {o['id']}",
            f"- Observed: {o['fact']}",
            f"- Possible causes: {'; '.join(o['possible_causes'])}",
            f"- Verify by: {o['verification']}",
            "",
        ]
    return rows


def render_markdown(report: dict[str, Any]) -> str:
    config = report["config"]
    override = " (overridden in inspector.yaml)" if config["primary_metric_overridden"] else ""
    lines = [
        f"# {report['tool']['name']} {report['tool']['version']} report",
        "",
        f"Primary metric: `{config['primary_metric']}`{override}; secondary: `{config['secondary_metric']}`.",
        "",
        "## System Profile", "", *_device_rows(report["devices"]), "",
        "## Metrics", "", *_metric_rows(report["metrics"]), "",
        "## Evaluations", "", *_evaluation_rows(report["evaluations"]), "",
        "## Training Progress", "", *_progress_rows(report["progress"]), "",
        *(["## Saturation Bar", "", *_saturation_rows(report["progress"]), ""]
          if "saturation" in report["progress"] else []),
        *(["## Environment Best", "", *_environment_rows(report["environment_best"]), ""]
          if "environment_best" in report else []),
        "## Data Profile", "", *_data_rows(report.get("data_profile"), report.get("leakage_findings", []), report.get("data_profile_unavailable")), "",
        "## Training", "", *_training_rows(report["metrics"]), "",
        *(["## Data Saturation", "", *_scaling_rows(report["metrics"], report["data_scaling"]), ""]
          if report.get("data_scaling") else []),
        "## Observations", "", *_observation_rows(report["observations"]),
        "## Not Computed", "",
    ]
    lines += [f"- `{u['metric_id']}`: {u['reason']}. Needs: {'; '.join(u['required_inputs'])}" for u in report["uncomputed"]]
    lines += ["", "## Notes", ""] + [f"- {note}" for note in report["notes"]]
    return "\n".join(lines) + "\n"
