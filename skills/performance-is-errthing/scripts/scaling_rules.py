"""Observations on the scaling runs and on where the analyzed run lies on their curve."""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import Any

from common import agreeing, beyond, fixed, observation, percents

LISTED_RUNS = 5


def _early_cause(scaling: dict[str, Any], reference: int) -> list[str]:
    """What a run at the reference scale that peaked early means for the drop, if there is one."""
    early = set(scaling.get("early_peak_runs") or [])
    scratch = set(scaling.get("from_scratch_runs") or [])
    at_reference = [p["results"] for p in scaling["points"] if p["results"] in early and p["images"] == reference]
    if not at_reference:
        return []
    prefix = (f"at {reference} images, the best epoch is within the first convergence window and later epochs never "
              "came within delta of it, so that scale's value ")
    return [prefix + ("is an early high that training lowered, not what its data teaches at the end"
                      if all(r in scratch for r in at_reference) else
                      "may come from the starting weights rather than what its data teaches")]


def _left_out_runs(scaling: dict[str, Any] | None, progress: dict[str, Any],
                   environment: dict[str, Any]) -> dict[str, int]:
    """The images left out by each run whose data scale the report shows: the scaling runs, those of a deployment
    setting, and the analyzed run on the saturation bar. That one comes first, so that a list cut short still names it."""
    settings = [s["saturation"] for s in environment.get("settings", []) if s["saturation"]]
    observed = progress["saturation"].get("observed") or {}
    analyzed = [{"results": observed["source"], "images": observed["left_out_images"]}] if observed.get(
        "left_out_images") else []
    listed = analyzed + [run for source in (scaling or {}, *settings) for run in source.get("left_out_images") or []]
    return {PurePosixPath(run["results"]).as_posix(): run["images"] for run in listed}


def left_out_observations(scaling: dict[str, Any] | None, progress: dict[str, Any],
                          environment: dict[str, Any]) -> list[dict[str, Any]]:
    runs = _left_out_runs(scaling, progress, environment)
    if not runs:
        return []
    listed = ", ".join(f"{results}: {images}" for results, images in list(runs.items())[:LISTED_RUNS])
    more = f", and {len(runs) - LISTED_RUNS} more run(s)" if len(runs) > LISTED_RUNS else ""
    return [observation(
        "training_images_left_out", "WARNING",
        (f"{len(runs)} training run(s) did not train on every image selected for them: the training code leaves out an "
         f"image whose label file fails its check ({listed}{more}). Their data scales count the images trained on, "
         "judged from the label files as they are now."),
        ["malformed label lines, coordinates or class ids out of range, or box and polygon lines in one file"],
        ("to reach the scales they were meant for, correct those label files, train again, and list the new runs in "
         "place of these: once the files are corrected, these runs would be counted with images they never trained on"),
        ["data_sufficiency"],
    )]


def scaling_observations(scaling: dict[str, Any] | None) -> list[dict[str, Any]]:
    decline = scaling.get("decline") if scaling else None
    if scaling is None or not decline:
        return []
    early_cause = _early_cause(scaling, decline["reference_images"])
    verdict = decline.get("verdict", "decline")
    fall, limit = agreeing(beyond, (decline["drop_pp"], decline["tolerance_pp"]), (2, 2), fixed)
    drop = (f"Mean {scaling['metric_id']} at {decline['images']} training images is {fall}pp below the "
            f"{decline['reference_images']}-image scale")
    measured = "This is measured only at the listed scales and says nothing about scales that were not run."
    causes = [
        "label errors in the added images",
        "the added images differ in distribution from the validation set",
        "too little training for the larger data size (same epochs, more images per epoch)",
        "sample-wise double descent near the scale where model capacity and data size meet",
    ]
    labels = f"inspect the labels of images added between {decline['reference_images']} and {decline['images']}"
    if verdict == "decline":
        return [observation(
            "data_scale_decline", "WARNING",
            f"{drop}, more than the {limit}pp limit. The saturation curve was not fitted. {measured}",
            [*early_cause, *causes],
            f"{labels}, repeat that scale with another seed or subset, and check whether its best epoch is the last epoch",
            ["data_sufficiency"],
        )]
    noise = "the seed or the choice of images alone"
    repeat = f"run every data scale at least 3 times with other seeds and subsets; if the drop stays, {labels}"
    if verdict == "within_spread":
        return [observation(
            "data_scale_drop_within_spread", "INFO",
            (f"{drop}, within the {limit}pp limit that the spread of the repeats sets. It is not "
             f"counted as a decline, and a decline of this size is not ruled out. {measured}"),
            [*early_cause, noise, *causes], repeat, ["data_sufficiency"],
        )]
    return [observation(
        "data_scale_drop_unjudged", "INFO",
        (f"{drop}, more than {limit}pp. Whether accuracy really declines is not judged: at least one of "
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
    value, lower, upper = percents(lambda run, low, _: run < low, observed["value"], interval["lower"],
                                    interval["upper"])
    return [observation(
        "below_scaling_curve", "WARNING",
        (f"The analyzed run's {saturation['metric_id']} ({value}%) is below the scaling curve's "
         f"{interval['level']:.0%} prediction interval at the same data size ({observed['images']} images: "
         f"{lower}–{upper}%)."),
        [
            "variation across seeds or data subsets",
            "shorter or interrupted training compared with the scaling runs",
            "training images that differ from the scaling runs' data at the same size",
        ],
        ("repeat the analyzed run with another seed, compare its epochs and best epoch with the scaling runs, and "
         "check that its training images come from the same pool"),
        ["data_sufficiency", saturation["metric_id"]],
    )]
