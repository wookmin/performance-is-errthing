"""Assemble the report, derive rule-based observations, and render Markdown."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from statistics import fmean
from typing import Any

from common import (
    SCHEMA_VERSION,
    SIGNIFICANT_DIGITS,
    TOOL_NAME,
    TOOL_VERSION,
    agreeing,
    beyond,
    decimals,
    early_best_note,
    fixed,
    percents,
    pp,
    pp_against,
    significant,
)
from comparison import SCOPE, evaluation_of, setup_key
from seed_noise import seed_basis

NOTES = (
    ("utilization.gpu is the fraction of the sampling period during which one or more GPU kernels were "
     "executing. It does not represent efficiency relative to peak compute."),
    "High memory utilization does not by itself indicate good performance.",
    ("Gaps are reported in percentage points (accuracy) or fps (throughput) and only when evaluation "
     "conditions match. They are never expressed as a ratio of the baseline."),
)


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


def _sign(value: float) -> str:
    return "−" if value < 0 else "+"


def _signed(value: float, digits: int = 1) -> str:
    return f"{_sign(value)}{decimals(abs(value), digits)}"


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
        if not spread:
            return f"current {current}, baseline {baseline}, gap {_signed(item['gap_pp'])}pp"
        gap, limit = agreeing(beyond, (abs(item["gap_pp"]), spread["limit_pp"]), (1, 2), fixed)
        return (f"current {current}, baseline {baseline}, gap {_sign(item['gap_pp'])}{gap}pp"
                + _seed_note(spread, f"{limit}pp"))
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
    unnamed = profile.get("val_unnamed_classes")
    rows = [f"Source: `{profile['source']}`", f"Validation split hash: `{profile.get('val_split_hash') or '—'}`",
            *([f"Validation label files with unnamed classes (unnamed_classes): `{unnamed}`"] if unnamed else []), "",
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
    improved, rose, threshold = pp_against(c["delta"], c["max_improvement"], c.get("window_rise", 0.0))
    summary = (
        f"Convergence: **{convergence['value']}** — over the last {c['window']} epochs: improvement on previous best "
        f"{improved}, rise within window {rose} (threshold "
        f"{threshold} for both), slope {_signed(c['slope_per_epoch'] * 100, 2)}pp/epoch."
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
            rows.append(f"- target {target['value'] * 100:.1f}%: the best scaling run is "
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
    return rows + ([f"- {training['epoch_note']}"] if "epoch_note" in training else [])


def _measured(value: float | None, unit: str) -> str:
    if value is None:
        return "—"
    if unit == "ratio":
        return f"{value * 100:.1f}%"
    suffix = "" if unit == "unitless" else f" {unit}"
    return f"{value:g}{suffix}"


def _gap(comparison: dict[str, Any]) -> str:
    """The gap, whether it is an improvement unless the seed alone could explain it, and the seed spread when one is
    stated."""
    unit, gap, spread = comparison["gap_unit"], comparison["gap"], comparison.get("seed_spread")
    suffix = {"pp": "pp", "unitless": ""}.get(unit, f" {unit}")
    limit = spread["limit"] if spread else 0.0
    digits, show = ((1, 2), fixed) if unit == "pp" else ((6, 6), significant)
    shown, shown_limit = agreeing(beyond, (abs(gap), limit), digits, show)
    text = f"{_sign(gap)}{shown}{suffix}"
    if not spread:
        return f"{text} ({comparison['change']})"
    return ((text if spread["within"] else f"{text} ({comparison['change']})")
            + _seed_note(spread, f"{shown_limit}{suffix}"))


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


def _earlier_rows(records: list[dict[str, Any]], last: int) -> list[str]:
    follows = "the last one follows" if last == 1 else f"the last {last} follow"
    rows = [f"Earlier evaluations in `{records[0]['source']['path']}` ({len(records)}); {follows} in full.",
            "", "| Evaluation | Step | Values | Level |", "|---|---|---|---|"]
    for record in records:
        values = " · ".join(f"{m['metric_id']} {_evaluation_value(m, None)}" for m in record["metrics"])
        levels = ", ".join(dict.fromkeys(m["support_level"] for m in record["metrics"]))
        rows.append(_table_row(f"`{record['evaluation_id']}`", f"{record['step']['unit']} {record['step']['value']}",
                               values, levels))
    return [*rows, ""]


def _by_last_evaluation(records: list[dict[str, Any]]) -> list[tuple[list[dict[str, Any]], list[dict[str, Any]]]]:
    """The records that a file gives for one setup over its training, whatever their order: the earlier evaluations by step,
    and those that are the last of one of their metrics, or the last with a value of it. Any other record stands alone."""
    groups: dict[Any, list[dict[str, Any]]] = {}
    for index, record in enumerate(records):
        over_training = record["source"]["kind"] == "FILE" and record["step"]
        key = (record["source"]["path"], setup_key(evaluation_of(record))) if over_training else index
        groups.setdefault(key, []).append(record)
    return [_split_at_last(group) for group in groups.values()]


def _last_steps(records: list[dict[str, Any]]) -> set[tuple[str, int]]:
    """Each metric with the step of its last record, and with that of its last record with a value. The records are in order."""
    steps = [(m["metric_id"], record["step"]["value"], m["status"] == "MEASURED") for record in records for m in record["metrics"]]
    return {*{metric_id: step for metric_id, step, _ in steps}.items(),
            *{metric_id: step for metric_id, step, valued in steps if valued}.items()}


def _split_at_last(group: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if len(group) == 1:
        return [], group
    ordered = sorted(group, key=lambda record: record["step"]["value"])
    last = _last_steps(ordered)
    earlier: list[dict[str, Any]] = []
    latest: list[dict[str, Any]] = []
    for record in ordered:
        is_last = any((m["metric_id"], record["step"]["value"]) in last for m in record["metrics"])
        (latest if is_last else earlier).append(record)
    return earlier, latest


def _evaluation_rows(evaluations: dict[str, Any]) -> list[str]:
    if "reason" in evaluations:
        return [(f"Evaluation records not read: {evaluations['reason']}. "
                f"Needs: {'; '.join(evaluations['required_inputs'])}")]
    rows = []
    for earlier, latest in _by_last_evaluation(evaluations["records"]):
        if earlier:
            rows += _earlier_rows(earlier, len(latest))
        for record in latest:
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


def saturation_bar(observed: float | None, saturation: float | None, asymptote: float) -> str:
    """█ up to the current measurement, │ at the saturation point when it is read, ┊ at the asymptote, ░ elsewhere."""
    cells = ["░"] * BAR_WIDTH
    filled = 0 if observed is None else min(BAR_WIDTH, round(observed * BAR_WIDTH))
    cells[:filled] = ["█"] * filled
    reference = min(round(asymptote * BAR_WIDTH), BAR_WIDTH - 1)
    if saturation is None:
        cells[reference] = "┊"
        return "".join(cells)
    marker = min(round(saturation * BAR_WIDTH), BAR_WIDTH - 1)
    if reference <= marker:
        marker, reference = (marker, marker + 1) if marker < BAR_WIDTH - 1 else (BAR_WIDTH - 2, BAR_WIDTH - 1)
    cells[marker], cells[reference] = "│", "┊"
    return "".join(cells)


def _percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def _percent_range(interval: dict[str, Any]) -> str:
    return f"{interval['lower'] * 100:.1f}–{interval['upper'] * 100:.1f}%"


def _d_star_text(value: Any) -> str:
    if value is None:
        return "undetermined by the runs (see Data Saturation)"
    if isinstance(value, dict):
        return f"> {value['greater_than']:,} images" if "greater_than" in value else f"< {value['less_than']:,} images"
    return f"about {value:,} images"


DATA_STATUS = {
    "below_saturation": "below D*",
    "unknown": "not placed against D*, which the runs do not bound on the data's side",
    "at_or_above_saturation": ("at or above D*: doubling the data is expected to gain less than epsilon, which does "
                               "not mean accuracy has reached the saturation point"),
}


PLACES = {"below_asymptote_interval": "below", "within_asymptote_interval": "inside", "above_asymptote_interval": "above"}


def _target_row(target: dict[str, Any]) -> str:
    bounds, reached = target["asymptote_interval"], target.get("reached")
    scored = reached["value"] if reached else target["value"]
    value, lower, upper, best = percents(lambda t, low, high, run: (t < low, t > high, run >= t),
                                          target["value"], bounds["lower"], bounds["upper"], scored)
    interval = f"{lower}–{upper}%"
    if reached:
        return (f"- Target {value}%: already reached, {best}% at {reached['images']:,} images "
                f"(`{reached['source']}`). It lies {PLACES[target['relation']]} the A∞ interval ({interval}).")
    if target["relation"] == "below_asymptote_interval":
        return (f"- Target {value}%: below the A∞ interval ({interval}); the curve predicts reaching it by "
                "adding data. How many images that takes is not known.")
    if target["relation"] == "within_asymptote_interval":
        return (f"- Target {value}%: inside the A∞ interval ({interval}); the current experiments cannot "
                "tell whether adding data reaches it")
    return (f"- Target {value}%: above the A∞ interval (upper {upper}%); reaching it is not predicted "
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
        f"█ current measurement · {'│ saturation point · ' if point['value'] is not None else ''}┊ A∞ (reference)",
    ]
    saturation_text = (f"saturation point not read: on the curve, {point['unavailable']}" if point["value"] is None else
                       f"saturation point {_percent(point['value'])} ({_percent_range(point['interval'])})")
    beyond = point.get("refits_beyond_range")
    if bar["accuracy_gap_pp"] is not None:
        saturation_text += f", gap {_signed(bar['accuracy_gap_pp'])}pp"
    if observed is None:
        rows += [f"- current measurement not shown: {bar['observed_unavailable']}",
                 f"- Accuracy: {saturation_text}",
                 f"- Data: D* {_d_star_text(point['images'])}"]
    else:
        curve = bar["curve_at_observed"]
        curve_text = (f"curve at the same data size {_percent(curve['value'])} ({_percent_range(curve['interval'])})"
                      if curve else f"{OUT_OF_RANGE} at this data size")
        rows += [
            (f"- Accuracy: current {_percent(observed['value'])} (`{observed['source']}`) · {curve_text} · "
             f"{saturation_text}"),
            (f"- Data: current {observed['images']:,} images · D* {_d_star_text(point['images'])}, "
             f"{DATA_STATUS[bar['data_status']]}"),
        ]
        if bar["below_scaling_curve"]:
            rows.append("- **WARNING** the current measurement is below the curve's prediction interval at the same "
                        "data size (see Observations)")
    if beyond:
        rows.append(f"- {_refits_beyond_text(beyond)}")
    rows.append(f"- A∞ {_percent(asymptote['value'])} ({_percent_range(asymptote['interval'])}) is approached only with "
                "unlimited data; the saturation point lies below it and is not a maximum.")
    if bar["target"]:
        rows.append(_target_row(bar["target"]))
    return rows


def _environment_value(value: float | None, unit: str) -> str:
    return _measured(value, unit) if value is not None else "—"


def _constraint_text(constraint: dict[str, Any]) -> str:
    """A constraint with its limit as it was declared, however many digits that takes."""
    sign = "≥" if constraint["direction"] == "higher_is_better" else "≤"
    return f"{constraint['metric_id']} {sign} {_constraint_numbers(constraint, constraint['limit'])[1]}"


def _constraint_numbers(constraint: dict[str, Any], value: float) -> list[str]:
    """A value and the declared limit in their unit. The value has the digits it takes to lie on its side of the
    limit."""
    unit, higher = constraint["unit"], constraint["direction"] == "higher_is_better"
    factor, digits, show = (100, 1, fixed) if unit == "ratio" else (1, 6, significant)
    numbers = factor * value, factor * constraint["limit"]
    declared = agreeing(lambda limit: limit, numbers[1:], (digits,), show)[0]
    exact = len(declared.partition(".")[2]) if unit == "ratio" else SIGNIFICANT_DIGITS
    texts = agreeing(lambda v, limit: v >= limit if higher else v <= limit, numbers, (digits, exact), show)
    suffix = {"ratio": "%", "unitless": ""}.get(unit, f" {unit}")
    return [f"{text}{suffix}" for text in texts]


def _constraint_cell(measured: dict[str, Any], constraint: dict[str, Any]) -> str:
    value = "—" if measured["value"] is None else _constraint_numbers(constraint, measured["value"])[0]
    return f"{value} {measured['status']}"


VERDICTS_HOLD = {
    True: "Every setup meets or misses the limit as it would had all been measured in one way.",
    False: "Measured in one way, some setups might meet or miss it differently, but each that leaves this open misses another limit."}


def _differing_rows(ranking: dict[str, Any], constraints: list[dict[str, Any]]) -> list[str]:
    names = ", ".join(f"`{name}`" for name in ranking.get("differing_conditions", []))
    limits = {(c["metric_id"], c["limit"]): _constraint_text(c) for c in constraints}
    conditions = (f"- The accuracy records, or the values held against one limit, differ in, or do not all state, {names}, which their metrics "
                  "do not require. Where it says how a value was measured, and not what a setup is, the values are not comparable.")
    rows = [conditions] if names else []
    for apart in ranking.get("measured_apart", []):
        values = f"- The values held against {limits[apart['metric_id'], apart['limit']]}"
        if "verdicts_hold" in apart:
            rows.append(f"{values} were measured with and without pre- and post-processing, or do not all state which (`{SCOPE}`). "
                        f"They are not comparable with each other. {VERDICTS_HOLD[apart['verdicts_hold']]}")
        if "evaluator" in apart["differs_in"]:
            rows.append(f"{values} come from different benchmark tools or versions, or from versions that are not known. They may not measure "
                        "the same thing, so a value near the limit may pass with one and fail with another.")
    return rows


def _measured_ranking_rows(ranking: dict[str, Any], unit: str, constraints: list[dict[str, Any]]) -> list[str]:
    if "reason" in ranking:
        return [f"Measured accuracy ranking: UNKNOWN ({ranking['reason']})"]
    rows = ["Measured accuracy ranking (best among measured setups that meet the constraints):"]
    for position, entry in enumerate(ranking["ranked"], start=1):
        suffix = ("pp" if entry["difference_unit"] == "pp" else "" if entry["difference_unit"] == "unitless"
                  else f" {entry['difference_unit']}")
        digits = 1 if entry["difference_unit"] == "pp" else 4
        difference, limit = entry["difference"], entry.get("seed_limit") or 0.0
        shown, shown_limit = agreeing(beyond, (abs(difference), limit), (digits, max(digits, 2)))
        note = "best" if entry["setting_id"] in ranking["best"] else f"{_sign(difference)}{shown}{suffix}"
        if entry.get("within_seed_spread"):
            note += f", within the seed spread of the best (±{shown_limit}{suffix})"
        rows.append(f"{position}. `{entry['setting_id']}` {_measured(entry['value'], unit)} ({note})")
    rows += _differing_rows(ranking, constraints)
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


def _refits_beyond_text(beyond: dict[str, int]) -> str:
    return (f"{beyond['count']} of {beyond['refits']} refits of the curve put D* beyond the range it is read in, so the "
            "interval of the saturation point holds extrapolated accuracies.")


def _saturation_ranking_rows(ranking: dict[str, Any], settings: list[dict[str, Any]]) -> list[str]:
    if "reason" in ranking:
        return [f"Saturation-point ranking: UNKNOWN ({ranking['reason']})"]
    metric = f"`{ranking['metric_id']}`, " if "metric_id" in ranking else ""
    rows = [f"Saturation-point ranking ({metric}A(D*) on each setup's own scaling curve, best among measured setups):"]
    for position, entry in enumerate(ranking["ranked"], start=1):
        note = "best" if entry["setting_id"] in ranking["best"] else f"{_signed(entry['difference_pp'])}pp"
        overlap = ", interval overlaps the best" if entry["overlaps_best"] else ""
        rows.append(f"{position}. `{entry['setting_id']}` {_percent(entry['value'])} "
                    f"({_percent_range(entry['interval'])}; {note}{overlap})")
    if not ranking["order_established"]:
        rows.append("- The order is not established: an interval overlaps the best setup's interval.")
    ranked = {entry["setting_id"] for entry in ranking["ranked"]}
    rows += [f"- `{s['setting_id']}`: {_refits_beyond_text(beyond)}" for s in settings
             if s["setting_id"] in ranked and (beyond := s["saturation"].get("refits_beyond_range"))]
    return rows


def _environment_rows(environment: dict[str, Any]) -> list[str]:
    if "reason" in environment:
        return [(f"Environment best not evaluated: {environment['reason']}. "
                f"Needs: {'; '.join(environment['required_inputs'])}")]
    declared, accuracy_unit = environment["constraints"], environment["accuracy_unit"]
    named = [c["metric_id"] for c in declared]
    headers = [_constraint_text(c) if named.count(c["metric_id"]) > 1 else c["metric_id"] for c in declared]
    constraints = ", ".join(map(_constraint_text, declared)) or "none"
    rows = [
        f"Deployment device: {environment['device']} · constraints: {constraints}",
        "",
        _table_row("Setting", environment["accuracy_metric"], *headers, "Status"),
        "|" + "---|" * (3 + len(declared)),
    ]
    for setting in environment["settings"]:
        cells = [f"`{setting['setting_id']}`", _environment_value(setting["accuracy"]["value"], accuracy_unit)]
        cells += [_constraint_cell(measured, c) for measured, c in zip(setting["constraints"], declared)]
        cells.append("eligible" if setting["eligible"] else f"not ranked: {setting['reason']}")
        rows.append(_table_row(*cells))
    rankings = environment["rankings"]
    return [*rows, "", *_measured_ranking_rows(rankings["measured_accuracy"], accuracy_unit, declared), "",
            *_saturation_ranking_rows(rankings["saturation_point"], environment["settings"])]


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
    recorded = f" Its results_hash is `{framework['results_hash']}`." if framework.get("results_hash") else ""
    if evaluator := framework.get("evaluator"):
        recorded += f" The project now names `{evaluator['package']} {evaluator['version']}`: record it only right after its training."
    if framework.get("val_split_hash"):
        recorded += (f" The split_hash of its own validation split is `{framework['val_split_hash']}` and the unnamed_classes "
                     f"`{framework['val_unnamed_classes']}`: record these for it, not those of the Data Profile.")
    return [f"Framework: {framework['label']}{source}{also}.{recorded} {framework.get('task_note', '')}".rstrip(), ""]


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
