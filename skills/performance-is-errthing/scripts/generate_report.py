"""Assemble the report, derive rule-based observations, and render Markdown."""

from __future__ import annotations

import itertools
import re
from datetime import datetime, timezone
from statistics import fmean
from typing import Any

from common import (
    SCHEMA_VERSION,
    TOOL_NAME,
    TOOL_VERSION,
    decimals,
    early_best_note,
    observation,
    pp,
)
from seed_noise import seed_basis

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


def scaling_observations(scaling: dict[str, Any] | None) -> list[dict[str, Any]]:
    decline = (scaling or {}).get("decline")
    if not scaling or not decline:
        return []
    early = set(scaling.get("early_peak_runs") or [])
    scratch = set(scaling.get("from_scratch_runs") or [])
    reference = decline["reference_images"]
    at_reference = [p["results"] for p in scaling["points"] if p["results"] in early and p["images"] == reference]
    early_cause = []
    if at_reference:
        prefix = (f"at {reference} images, the best epoch is within the first convergence window and later epochs never "
                  "came within delta of it, so that scale's value ")
        early_cause = [prefix + ("is an early high that training lowered, not what its data teaches at the end"
                                 if all(r in scratch for r in at_reference) else
                                 "may come from the starting weights rather than what its data teaches")]
    verdict = decline.get("verdict", "decline")
    drop = (f"Mean {scaling['metric_id']} at {decline['images']} training images is {decline['drop_pp']:.2f}pp below the "
            f"{decline['reference_images']}-image scale")
    measured = "This is measured only at the listed scales and says nothing about scales that were not run."
    causes = [
        "label errors in the added images",
        "the added images differ in distribution from the validation set",
        "too little training for the larger data size (same epochs, more images per epoch)",
        "sample-wise double descent near the scale where model capacity and data size meet",
    ]
    labels = f"inspect the labels of images added between {reference} and {decline['images']}"
    if verdict == "decline":
        return [observation(
            "data_scale_decline", "WARNING",
            f"{drop}, more than the {decline['tolerance_pp']:.2f}pp limit. The saturation curve was not fitted. {measured}",
            [*early_cause, *causes],
            f"{labels}, repeat that scale with another seed or subset, and check whether its best epoch is the last epoch",
            ["data_sufficiency"],
        )]
    noise = "the seed or the choice of images alone"
    repeat = f"run every data scale at least 3 times with other seeds and subsets; if the drop stays, {labels}"
    if verdict == "within_spread":
        return [observation(
            "data_scale_drop_within_spread", "INFO",
            (f"{drop}, within the {decline['tolerance_pp']:.2f}pp limit that the spread of the repeats sets. It is not "
             f"counted as a decline, and a decline of this size is not ruled out. {measured}"),
            [*early_cause, noise, *causes], repeat, ["data_sufficiency"],
        )]
    return [observation(
        "data_scale_drop_unjudged", "INFO",
        (f"{drop}, more than {decline['tolerance_pp']:.2f}pp. Whether accuracy really declines is not judged: at least one of "
         f"the two scales has a single run. The saturation curve was not fitted. {measured}"),
        [*early_cause, f"{noise}, which can move one run by more than that", *causes],
        f"{repeat} and check whether the best epoch is the last epoch", ["data_sufficiency"],
    )]


def saturation_observations(progress: dict[str, Any] | None) -> list[dict[str, Any]]:
    saturation = (progress or {}).get("saturation") or {}
    if not saturation.get("below_scaling_curve"):
        return []
    observed, curve = saturation["observed"], saturation["curve_at_observed"]
    interval = curve["interval"]
    return [observation(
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


def build_report(
    *,
    config: dict[str, Any],
    devices: list[dict[str, Any]],
    metrics: list[dict[str, Any]],
    data_profile: dict[str, Any] | None,
    findings: list[dict[str, Any]],
    generated_at: datetime,
    data_profile_reason: str | None = None,
    data_scaling: dict[str, Any] | None = None,
    observations: list[dict[str, Any]],
    required_inputs: dict[str, list[str]],
    data_profile_inputs: list[str],
    progress: dict[str, Any] | None = None,
    evaluations: dict[str, Any] | None = None,
    environment_best: dict[str, Any] | None = None,
    framework: dict[str, Any] | None = None,
) -> dict[str, Any]:
    unavailable = (
        {"data_profile_unavailable": {
            "reason": data_profile_reason or "the dataset could not be profiled",
            "required_inputs": list(data_profile_inputs),
        }}
        if data_profile is None else {}
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "tool": {"name": TOOL_NAME, "version": TOOL_VERSION},
        "generated_at": generated_at.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": config,
        **({"framework": framework} if framework else {}),
        "devices": devices,
        "metrics": metrics,
        "data_profile": data_profile,
        **unavailable,
        "data_scaling": data_scaling,
        "progress": progress or {"training": {"reason": "not evaluated", "required_inputs": ["a training run"]}},
        "evaluations": evaluations or {"reason": "not evaluated", "required_inputs": ["evaluation records"]},
        "environment_best": environment_best or {"reason": "not evaluated", "required_inputs": ["a deployment section"]},
        "leakage_findings": findings,
        "observations": observations,
        "notes": list(NOTES),
        "uncomputed": [
            {"metric_id": m["metric_id"], "reason": m["reason"], "required_inputs": required_inputs[m["metric_id"]]}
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


def _seed_note(spread: dict[str, Any], limit: str) -> str:
    return (f", {'within' if spread['within'] else 'beyond'} the seed spread "
            f"(±{limit}; {seed_basis(spread.get('sd_runs'))})")


def _comparison(item: dict[str, Any]) -> str:
    current = _format_value(item["value"], item["unit"])
    if item["gap_pp"] is not None:
        baseline = _format_value(item["baseline"]["value"], "ratio")
        spread = item.get("seed_spread")
        noise = _seed_note(spread, f"{spread['limit_pp']:.2f}pp") if spread else ""
        return f"current {current}, baseline {baseline}, gap {_signed(item['gap_pp'])}pp{noise}"
    if item["gap_fps"] is not None:
        baseline = _format_value(item["baseline"]["value"], "fps")
        return f"current {current}, baseline {baseline}, gap {_signed(item['gap_fps'])} fps"
    return current


ESCAPED_PIPE = "\\|"


def _table_row(*cells: Any) -> str:
    """A Markdown table row. A | in a cell, as in a file name or a device label, is escaped: it would start another cell."""
    return f"| {' | '.join(str(cell).replace('|', ESCAPED_PIPE) for cell in cells)} |"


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
        rows.append(_table_row(device["role"], device["source"], details))
    return rows


def _metric_rows(metrics: list[dict[str, Any]]) -> list[str]:
    rows = ["| Metric | Value | Status | Comparability | Source |", "|---|---|---|---|---|"]
    for item in metrics:
        source = item["provenance"]["source"] if item["provenance"] else (item["reason"] or "")
        rows.append(_table_row(item["metric_id"], _comparison(item), item["status"], item["comparability"], source))
    return rows


def _yolo_split_rows(profile: dict[str, Any]) -> list[str]:
    rows = ["| Split | Images | Labels | Empty | Malformed |", "|---|---|---|---|---|"]
    for split, d in profile["splits"].items():
        rows.append(f"| {split} | {d['images']} | {d['labels']} | {d['empty_labels']} | {d['malformed_labels']} |")
    return rows


def _coco_split_rows(profile: dict[str, Any]) -> list[str]:
    rows = ["| Split | Images | Annotated | Background | Instances | Crowd |", "|---|---|---|---|---|---|"]
    for split, d in profile["splits"].items():
        if not d["annotations_provided"]:
            rows.append(f"| {split} | {d['images']} | — | — | — | — |")
            continue
        rows.append(f"| {split} | {d['images']} | {d['annotated_images']} | {d['background_images']} | "
                    f"{d['instances']} | {d['crowd_instances']} |")
    missing = [split for split, d in profile["splits"].items() if not d["annotations_provided"]]
    if missing:
        rows += ["", (f"Annotations not provided for {', '.join(missing)}: the annotation file has no annotations "
                      "list, so annotated and background images are unknown.")]
    return rows


def _data_rows(
    profile: dict[str, Any] | None, findings: list[dict[str, Any]], unavailable: dict[str, Any] | None
) -> list[str]:
    if not profile:
        if not unavailable:
            return ["Dataset could not be profiled."]
        return [f"Dataset could not be profiled: {unavailable['reason']}. Needs: {'; '.join(unavailable['required_inputs'])}"]
    rows = [f"Source: `{profile['source']}`", f"Validation split hash: `{profile.get('val_split_hash') or '—'}`", "",
            *(_coco_split_rows(profile) if profile.get("format") == "coco" else _yolo_split_rows(profile))]
    counts = ", ".join(f"{name}: {count}" for name, count in profile["class_counts"].items())
    rows += ["", f"Instances per class: {counts}"]
    for finding in [*profile.get("checks", []), *findings]:
        rows.append(f"- **{finding['severity']}** {finding['check']}: {finding['count']} ({', '.join(finding['examples'][:3])})")
    return rows


def _training_rows(metrics: list[dict[str, Any]]) -> list[str]:
    convergence = next((m for m in metrics if m["metric_id"] == "training_convergence"), None)
    if not convergence or convergence["status"] == "UNKNOWN":
        return [f"Convergence: UNKNOWN ({convergence['reason'] if convergence else 'not evaluated'})"]
    c = convergence["provenance"]["conditions"]
    summary = (
        f"Convergence: **{convergence['value']}** — over the last {c['window']} epochs: improvement on previous best "
        f"{pp(c['max_improvement'])}, rise within window {pp(c.get('window_rise', 0.0))} (threshold "
        f"{pp(c['delta'])} for both), slope {_signed(c['slope_per_epoch'] * 100, 2)}pp/epoch."
    )
    note = early_best_note(c) if convergence["value"] == "MET" else None
    return [summary + (f" Note: {note}." if note else "")]


def _d_star_row(scaling: dict[str, Any], sufficiency: dict[str, Any]) -> str:
    head = f"D* (`{scaling['metric_id']}`, epsilon {pp(scaling['epsilon'])} per doubling): "
    if sufficiency["status"] == "UNKNOWN":
        return head + f"UNKNOWN ({sufficiency['reason']})"
    return head + f"**{_format_value(sufficiency['value'], 'images')}**" + (
        f" — {sufficiency['reason']}" if sufficiency.get("reason") else "")


def _scaling_rows(metrics: list[dict[str, Any]], scaling: dict[str, Any], bar_drawn: bool) -> list[str]:
    sufficiency = next(m for m in metrics if m["metric_id"] == "data_sufficiency")
    scales = f"{len(scaling['points'])} runs at {scaling['distinct_scales']} data scales"
    if scaling["reason_code"] not in (None, "undetermined_d_star"):
        return [f"D*: UNKNOWN ({sufficiency['reason']}). Input: {scales}.", *_blank_tail_rows(scaling),
                *_early_peak_rows(scaling)]
    rows = [_d_star_row(scaling, sufficiency), "", *_scale_accuracy_table(scaling), ""]
    fit = scaling["fit"]
    if fit is None:
        rows.append(f"- Fit: not available ({scaling.get('fit_unavailable')}); {scales}, largest "
                    f"{scaling['max_observed_images']} images")
    else:
        rows += [
            (f"- Fit: A(D) = {fit['a_inf']:.4f} − {fit['a']:.4g}·D^−{fit['b']:.3f}, residual RMSE "
             f"{pp(fit['residual_rmse'])}, {scales}, largest {scaling['max_observed_images']} images"),
            (f"- Asymptote A∞ {fit['a_inf'] * 100:.1f}% ({fit['a_inf_interval']['lower'] * 100:.1f}–"
             f"{fit['a_inf_interval']['upper'] * 100:.1f}%). D* is where doubling the data stops paying off, "
             "not where a target accuracy is reached; it is read from the runs, not from this curve."),
        ]
        target = scaling["target"]
        if target:
            rows.append(f"- target {target['value'] * 100:.1f}%: the best observed run is "
                        f"{'at or above' if target['observed_met'] else 'below'} it"
                        + ("; the Saturation Bar section shows how it relates to the A∞ interval" if bar_drawn else ""))
        holdout = scaling["holdout"]
        if holdout:
            rows.append(f"- Holdout: fitted without {holdout['held_out_images']} images, predicted "
                        f"{holdout['predicted'] * 100:.2f}% vs actual {holdout['actual'] * 100:.2f}% "
                        f"({_signed(holdout['error_pp'], 2)}pp); coverage of the "
                        f"{holdout['interval']['level']:.0%} prediction interval {holdout['coverage']:.0%}")
        else:
            rows.append(f"- Holdout: not run ({scaling['holdout_unavailable']})")
    if scaling["unconverged_runs"]:
        rows.append(f"- **WARNING** {len(scaling['unconverged_runs'])} run(s) had not converged (best epoch is the last "
                    "epoch, or the metric still improved in the last convergence window); their "
                    f"accuracy may still have been rising, which may distort D*: {', '.join(scaling['unconverged_runs'])}")
    return rows + _blank_tail_rows(scaling) + _early_peak_rows(scaling)


def _scale_accuracy_table(scaling: dict[str, Any]) -> list[str]:
    rows = [f"| Images | Runs | `{scaling['metric_id']}`, mean of each run's best | Lowest–highest run |", "|---|---|---|---|"]
    for images in sorted({point["images"] for point in scaling["points"]}):
        values = [point["value"] for point in scaling["points"] if point["images"] == images]
        spread = f"{min(values) * 100:.2f}–{max(values) * 100:.2f}%" if len(values) > 1 else "—"
        rows.append(f"| {images} | {len(values)} | {fmean(values) * 100:.2f}% | {spread} |")
    return rows


def _blank_tail_rows(scaling: dict[str, Any]) -> list[str]:
    blank = scaling.get("blank_tail_runs") or []
    if not blank:
        return []
    runs = ", ".join(f"{b['results']} (epoch {b['last_epoch']} of {b['logged_epoch']})" for b in blank)
    return [(f"- {len(blank)} run(s) have no {scaling['metric_id']} after the epoch shown; their value and "
             "convergence here are judged up to that epoch, while the Training section counts a run with blank "
             f"values as incomplete: {runs}")]


def _early_peak_rows(scaling: dict[str, Any]) -> list[str]:
    early = scaling.get("early_peak_runs") or []
    if not early:
        return []
    scratch = set(scaling.get("from_scratch_runs") or [])
    loaded = [r for r in early if r not in scratch]
    rows = [(f"- **WARNING** {len(early)} run(s) scored highest within the first convergence window and never came "
             f"within delta of it again: {', '.join(early)}.")]
    if loaded:
        rows.append(f"  {', '.join(loaded)} may have started from weights, so their value may come from those weights "
                    "rather than what their data teaches; evaluate the starting weights on the same split before "
                    "training (epoch 0) to check")
    if len(loaded) < len(early):
        rows.append(f"  {', '.join(r for r in early if r in scratch)} started without loaded weights, so their early "
                    "high is not a starting point; check the learning-rate schedule and warmup")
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
    start, best, last = training["start"], training["best"], training.get("last")
    line = (f"first epoch {start['value'] * 100:.1f}% → best {best['value'] * 100:.1f}% "
            f"(epoch {best['epoch']} of {training['epochs_logged']}, {_signed(training['gain_pp'])}pp)")
    if last and last["value"] < best["value"]:
        line += (f" → last {last['value'] * 100:.1f}% "
                 f"(epoch {last['epoch']}, {_signed(round(100 * (last['value'] - best['value']), 4))}pp from best)")
    rows = [
        f"`{training['metric_id']}` · `{training['source']}`",
        "",
        "```text",
        line,
        f"0% {progress_bar(start['value'], best['value'])} 100%",
        "```",
        "",
        (f"▓ value after the first logged epoch (epoch {start['epoch']}) · █ gain from further training · "
        f"convergence: {training['convergence']}"),
    ]
    if training["best_is_last_epoch"]:
        rows.append("- The best epoch is the last logged epoch; this alone does not say that more epochs would help.")
    return rows


def _measured(value: float | None, unit: str) -> str:
    if value is None:
        return "—"
    if unit == "ratio":
        return f"{value * 100:.1f}%"
    suffix = "" if unit == "unitless" else f" {unit}"
    return f"{value:g}{suffix}"


def _gap(comparison: dict[str, Any], within_seed_spread: bool) -> str:
    """The gap, and whether it is an improvement unless the seed alone could explain it."""
    unit, gap = comparison["gap_unit"], comparison["gap"]
    if unit == "pp":
        text = f"{_signed(gap)}pp"
    else:
        suffix = "" if unit == "unitless" else f" {unit}"
        text = f"{'−' if gap < 0 else '+'}{abs(gap):g}{suffix}"
    return text if within_seed_spread else f"{text} ({comparison['change']})"


def _evaluation_value(metric: dict[str, Any], comparison: dict[str, Any] | None) -> str:
    unit = metric["definition"]["unit"]
    if metric["value"] is None:
        scale = f", {metric['raw_scale']} scale" if metric["raw_scale"] else ""
        return f"— (raw {metric['raw_value']:g}{scale})"
    current = _measured(metric["value"], unit)
    if comparison is None or comparison["gap"] is None:
        return current
    baseline = _measured(comparison["baseline_value"], unit)
    spread = comparison.get("seed_spread")
    noise = ""
    if spread:
        unit_text = {"pp": "pp", "unitless": ""}.get(comparison["gap_unit"], f" {comparison['gap_unit']}")
        limit = f"{spread['limit']:.2f}pp" if unit_text == "pp" else f"{spread['limit']:g}{unit_text}"
        noise = _seed_note(spread, limit)
    return f"current {current}, baseline {baseline}, gap {_gap(comparison, bool(spread and spread['within']))}{noise}"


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
        f"Source: {_evaluation_source(record['source'])}"
        + (f" · Evidence: {', '.join(record['evidence'])}" if record.get("evidence") else "")),
        "",
        "| Metric | Value | Status | Level | Baseline | Comparability |",
        "|---|---|---|---|---|---|",
    ]
    notes = []
    for metric in record["metrics"]:
        for comparison in metric["comparisons"] or [None]:
            baseline = comparison["baseline_id"] if comparison else "—"
            comparability = comparison["comparability"] if comparison else "N/A"
            rows.append(_table_row(metric["metric_id"], _evaluation_value(metric, comparison), metric["status"],
                                   metric["support_level"], baseline, comparability))
            if comparison and comparison["reasons"]:
                notes.append(f"- `{metric['metric_id']}` vs `{baseline}`: {'; '.join(comparison['reasons'])}")
        if metric["reason"]:
            notes.append(f"- `{metric['metric_id']}`: {metric['reason']}")
        if metric["next_level_inputs"]:
            notes.append(f"- `{metric['metric_id']}` next level needs: {'; '.join(metric['next_level_inputs'])}")
    return [*rows, "", *notes, ""]


def _earlier_rows(records: list[dict[str, Any]]) -> list[str]:
    rows = [f"Earlier evaluations in `{records[0]['source']['path']}` ({len(records)}); the last one follows in full.",
            "", "| Evaluation | Step | Values | Level |", "|---|---|---|---|"]
    for record in records:
        values = " · ".join(f"{m['metric_id']} {_evaluation_value(m, None)}" for m in record["metrics"])
        levels = ", ".join(dict.fromkeys(m["support_level"] for m in record["metrics"]))
        rows.append(_table_row(f"`{record['evaluation_id']}`", f"{record['step']['unit']} {record['step']['value']}",
                               values, levels))
    return [*rows, ""]


def _series_file(record: dict[str, Any]) -> str | None:
    source = record["source"]
    return source["path"] if source["kind"] == "FILE" and record["step"] else None


def _evaluation_rows(evaluations: dict[str, Any]) -> list[str]:
    if "reason" in evaluations:
        return [(f"Evaluation records not read: {evaluations['reason']}. "
                f"Needs: {'; '.join(evaluations['required_inputs'])}")]
    rows = []
    for path, group in itertools.groupby(evaluations["records"], key=_series_file):
        records = list(group)
        if path is not None and len(records) > 1:
            rows += _earlier_rows(records[:-1])
            records = records[-1:]
        for record in records:
            rows += _evaluation_record_rows(record)
    return rows[:-1] + _diagnostic_rows(evaluations.get("diagnostics", []))


def _diagnostic_rows(diagnostics: list[dict[str, Any]]) -> list[str]:
    if not diagnostics:
        return []
    rows = ["", "Diagnostics:"]
    for d in diagnostics:
        detail = d["fact"] if d["status"] != "not_applied" else f"{d['reason']}; needs {d['needs']}"
        rows.append(f"- `{d['rule']}` · `{d['metric_id']}` · {d['status']}: {detail}")
        if d.get("evidence"):
            rows.append(f"  - Evidence: {d['evidence']}")
        if d.get("cause"):
            rows.append(f"  - Possible cause: {d['cause']}")
    return rows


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
        return f"> {value['greater_than']:,} (beyond the observed range)"
    return f"{value:,}"


def _d_star_text(value: Any) -> str:
    if value is None:
        return "undetermined by the runs (see Data Saturation)"
    if isinstance(value, dict):
        return f"> {value['greater_than']:,} images" if "greater_than" in value else f"< {value['less_than']:,} images"
    return f"about {value:,} images"


def _image_range(interval: dict[str, Any] | None) -> str:
    if interval is None:
        return ""
    return f" ({_image_count(interval['lower'])}–{_image_count(interval['upper'])})"


DATA_STATUS = {
    "below_saturation": "below D*",
    "unknown": "not placed against D*, which the runs do not bound on the data's side",
    "at_or_above_saturation": ("at or above D*: doubling the data is expected to gain less than epsilon, which does "
                               "not mean accuracy has reached the saturation point"),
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


def _bar_drawn(report: dict[str, Any]) -> bool:
    bar = report.get("progress", {}).get("saturation")
    return bar is not None and "reason" not in bar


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
                 f"- Data: D* {_d_star_text(point['images'])}"]
    else:
        curve, gain = bar["curve_at_observed"], bar["doubling_gain_pp"]
        curve_text = (f"curve at the same data size {_percent(curve['value'])} ({_percent_range(curve['interval'])})"
                      if curve else f"{OUT_OF_RANGE} at this data size")
        gain_text = (f"{_signed(gain['value'])}pp ({gain['interval']['lower']:.1f}–{gain['interval']['upper']:.1f}pp)"
                     if gain else OUT_OF_RANGE)
        rows += [
            (f"- Accuracy: current {_percent(observed['value'])} (`{observed['source']}`) · {curve_text} · "
             f"{saturation_text}, gap {_signed(bar['accuracy_gap_pp'])}pp"),
            (f"- Data: current {observed['images']:,} images · D* {_d_star_text(point['images'])}, "
             f"{DATA_STATUS[bar['data_status']]} · doubling the data on the curve: {gain_text}"),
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
        suffix = ("pp" if entry["difference_unit"] == "pp" else "" if entry["difference_unit"] == "unitless"
                  else f" {entry['difference_unit']}")
        digits = 1 if entry["difference_unit"] == "pp" else 4
        difference = entry["difference"]
        note = ("best" if entry["setting_id"] in ranking["best"]
                else f"{'−' if difference < 0 else '+'}{decimals(abs(difference), digits)}{suffix}")
        if entry.get("within_seed_spread"):
            note += f", within the seed spread of the best (±{decimals(entry['seed_limit'], max(digits, 2))}{suffix})"
        rows.append(f"{position}. `{entry['setting_id']}` {_measured(entry['value'], unit)} ({note})")
    if "order_established" not in ranking:
        return rows
    if ranking["order_established"] is False:
        rows.append("- The order is not established: a setup is within the seed spread of the best, so the "
                    "difference may come from the seed alone.")
    elif ranking["order_established"] is None:
        rows.append(f"- The order is not checked against seed noise: {ranking['unstated_seed_sd']} setting(s) state "
                    "no seed_sd, and a small difference may come from the seed alone.")
    assumed = ranking.get("unstated_seed_sd_runs", 0)
    if assumed and any(entry.get("seed_limit") is not None for entry in ranking["ranked"]):
        rows.append(f"- The seed spread takes seed_sd as exact for {assumed} setting(s) that state no seed_sd_runs; "
                    "when it comes from a few runs, the seed alone can explain a larger difference.")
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
    rows = [
        f"Deployment device: {environment['device']} · constraints: {constraints}",
        "",
        _table_row("Setting", environment["accuracy_metric"], *units, "Status"),
        "|" + "---|" * (3 + len(units)),
    ]
    for setting in environment["settings"]:
        cells = [f"`{setting['setting_id']}`", _environment_value(setting["accuracy"]["value"], accuracy_unit)]
        cells += [f"{_environment_value(c['value'], units[c['metric_id']])} {c['status']}" for c in setting["constraints"]]
        cells.append("eligible" if setting["eligible"] else f"not ranked: {setting['reason']}")
        rows.append(_table_row(*cells))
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
            *([f"- Possible causes: {'; '.join(o['possible_causes'])}"] if o["possible_causes"] else []),
            f"- Verify by: {o['verification']}",
            "",
        ]
    return rows


OUT_OF_RANGE = "not read: outside the curve's supported range"


SELECTED_BY = {"command_line": "selected by --run", "inspector_yaml": "selected by `run` in inspector.yaml",
               "newest_modified": "the most recently modified run file"}


def _framework_rows(framework: dict[str, Any] | None) -> list[str]:
    if not framework:
        return []
    how = SELECTED_BY.get(framework.get("selected_by", ""))
    if framework.get("unreadable_paths") and framework.get("selected_by") == "newest_modified":
        how = "the most recently modified of the run files that could be read"
    source = f" (`{framework['source']}`{', ' + how if how else ''})" if framework["source"] else ""
    others = [f"{count} {name}" for name, count in framework["detected"].items()
              if name != framework["name"] and count]
    also = f"; also found: {', '.join(others)} run file(s), not analyzed" if others else ""
    note = f" {framework['task_note']}" if framework.get("task_note") else ""
    return [f"Framework: {framework['label']}{source}{also}.{note}", ""]


CONTROL_CHARACTERS = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")


def _on_one_line(line: str) -> str:
    """The line with line breaks and other control characters written out, so that a name from the project, such as a
    class or file name, cannot start a line of its own and read as part of the report."""
    return CONTROL_CHARACTERS.sub(lambda match: match.group().encode("unicode_escape").decode("ascii"), line)


def render_markdown(report: dict[str, Any]) -> str:
    config = report["config"]
    override = " (overridden in inspector.yaml)" if config["primary_metric_overridden"] else ""
    lines = [
        f"# {report['tool']['name']} {report['tool']['version']} report",
        "",
        f"Primary metric: `{config['primary_metric']}`{override}; secondary: `{config['secondary_metric']}`.",
        "",
        *_framework_rows(report.get("framework")),
        "## System Profile", "", *_device_rows(report["devices"]), "",
        "## Metrics", "", *_metric_rows(report["metrics"]), "",
        *(["## Evaluations", "", *_evaluation_rows(report["evaluations"]), ""] if "evaluations" in report else []),
        *(["## Training Progress", "", *_progress_rows(report["progress"]), ""] if "progress" in report else []),
        *(["## Saturation Bar", "", *_saturation_rows(report["progress"]), ""]
          if "saturation" in report.get("progress", {}) else []),
        *(["## Environment Best", "", *_environment_rows(report["environment_best"]), ""]
          if "environment_best" in report else []),
        "## Data Profile", "", *_data_rows(report.get("data_profile"), report.get("leakage_findings", []), report.get("data_profile_unavailable")), "",
        "## Training", "", *_training_rows(report["metrics"]), "",
        *(["## Data Saturation", "", *_scaling_rows(report["metrics"], report["data_scaling"], _bar_drawn(report)), ""]
          if report.get("data_scaling") else []),
        "## Observations", "", *_observation_rows(report["observations"]),
        "## Not Computed", "",
    ]
    lines += [f"- `{u['metric_id']}`: {u['reason']}. Needs: {'; '.join(u['required_inputs'])}" for u in report["uncomputed"]]
    lines += ["", "## Notes", ""] + [f"- {note}" for note in report["notes"]]
    return "\n".join(_on_one_line(line) for line in lines) + "\n"
