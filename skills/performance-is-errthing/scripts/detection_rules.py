"""Detection task rules: observations about YOLO runs and datasets, and the inputs each metric needs (PRD §10.2)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from analyze_training import KEEP_ONE
from common import agreeing, beyond, early_best_note, exceeds, fixed, observation, pp, pp_against
from evaluation_splits import UNRECORDED, CurrentSplit, EvaluationSplit, evaluation_split, unnamed_differ
from run_records import UNRECORDED_EVALUATOR, Standing
from seed_noise import seed_basis, seed_multiplier

IMBALANCE_RATIO = 10
LISTED_PATHS = 3

REQUIRED_INPUTS = {
    "box_map50_95": ["results.csv from an Ultralytics detection training run containing this metric"],
    "box_map50": ["results.csv from an Ultralytics detection training run containing this metric"],
    "training_convergence": ["results.csv with at least max(min_epochs, window + 1) epochs of the primary metric"],
    "data_sufficiency": [
        ("scaling_runs.yaml listing training runs at min_sizes (default 4) or more data scales, trained under "
        "identical conditions and evaluated on one fixed evaluation split"),
        "for D*: at least 2 runs (seeds) at the largest data scale and at a scale at most half of it",
    ],
    "gpu_memory_used": ["an NVIDIA GPU on the analysis host with nvidia-smi available"],
    "gpu_compute_activity": ["an NVIDIA GPU on the analysis host with nvidia-smi available"],
    "throughput": ["throughput_measurements in inspector.yaml (and throughput_baselines for a comparison)"],
    "runtime_compatibility": ["exact ultralytics or torch versions in uv.lock, poetry.lock, Pipfile.lock, or pinned requirements"],
}

DATA_PROFILE_INPUTS = [
    ("a dataset YAML with train, val and names (or nc) inside the project directory, referenced by the run's "
    "args.yaml data path or the only such YAML in the project"),
]


def _leakage_causes(finding: dict[str, Any], what: str, split_changed: bool) -> list[str]:
    """Why a leak matters, as far as the report knows: for each set of splits it joins, whether a train split is among
    them, and whether the analyzed run is known to have trained on this dataset. When the run's recorded validation
    split differs from the current one, nothing is said about its scores. A finding that names no splits keeps the
    earlier cause."""
    sets = finding.get("split_sets") or ([finding["splits"]] if finding.get("splits") is not None else None)
    if sets is None:
        return [f"validation or test scores may be inflated because the model has seen {what} during training"]
    scored = " and ".join(sorted({name for group in sets if "train" in group for name in group if name != "train"}))
    apart = [" and ".join(group) for group in sets if "train" not in group]
    if not scored:
        return [f"{what} are in {joined}, so scores on those splits are not independent of each other; no train split "
                "is involved" for joined in apart]
    if finding.get("run_dataset") and split_changed:
        first = (f"the analyzed run trained on this dataset's train split, but the validation split recorded for it "
                 f"differs from the current one, so whether {what} were there when its {scored} scores were computed "
                 "is unknown")
    elif finding.get("run_dataset"):
        first = f"the analyzed run trained on this dataset's train split, so its {scored} scores may be inflated by {what}"
    else:
        first = (f"a model trained on this train split has seen {what}, so its {scored} scores may be inflated; the "
                 "analyzed run is not known to have trained on this dataset")
    return [first, *(f"{joined} also share {what}, so scores on those splits are not independent" for joined in apart)]


def dataset_link_observations(profile: dict[str, Any] | None, linked: bool, named: str | None,
                              alike: bool = False) -> list[dict[str, Any]]:
    """Says so when the profiled dataset is not the one that the run's args.yaml leads to, but the only one found, or the only one
    with the folder and file name given there (alike)."""
    if profile is None or linked or named is None:
        return []
    found = ("the only one of the dataset YAML files found with the folder and file name that the analyzed run's args.yaml gives"
             if alike else "the only dataset YAML found")
    return [observation(
        "dataset_not_named_by_run", "INFO",
        (f"The Data Profile is of {profile['source']}, {found}. The analyzed run's args.yaml names {named} "
         "by a path that does not lead there, so whether the run used this dataset is not known."),
        ["the run was trained on another computer or in another folder", "the run used another dataset, which is not in the project"],
        "compare data in the run's args.yaml with the profiled file",
        ["data_profile"],
    )]


def _shared_images(finding: dict[str, Any], how: str = "") -> str:
    """How many images of each split are also in another."""
    return "; ".join(f"{o['images']} of the {o['of']} {o['split']} images {'is' if o['images'] == 1 else 'are'} also in {o['other']}{how}"
                     for o in finding["overlaps"])


def _leakage_observations(findings: list[dict[str, Any]], split_changed: bool) -> list[dict[str, Any]]:
    observations = []
    for finding in findings:
        if finding["check"] == "exact_duplicate":
            observations.append(observation(
                "exact_duplicate", "ERROR",
                f"{finding['count']} identical image(s) appear in more than one split: {_shared_images(finding)}.",
                _leakage_causes(finding, "these images", split_changed),
                "remove the duplicates from val/test, re-run validation, and compare the primary metric",
                ["leakage_findings"],
            ))
        elif finding["check"] == "same_split_path":
            others = " and ".join(name for name in finding["splits"] if name != "train")
            observations.append(observation(
                "same_split_path", "ERROR",
                f"The dataset YAML names the same path for train and {others}: {', '.join(finding['examples'])}.",
                _leakage_causes(finding, "the same images", split_changed),
                "set images aside that are not trained on, name their folder in the dataset YAML, and validate on them",
                ["leakage_findings"],
            ))
        elif finding["check"] == "shared_source_image":
            observations.append(observation(
                "shared_source_image", "WARNING",
                (f"{finding['count']} picture(s) have versions in more than one split, by the file names that Roboflow gives to what "
                 f"it makes of one picture: {_shared_images(finding, ' as another version')}."),
                [*_leakage_causes(finding, "other versions of the same pictures", split_changed),
                 "different pictures had the same file name when they were uploaded"],
                ("compare the versions of the listed pictures; if they show the same picture, split the pictures before augmenting "
                 "them, re-train, and compare the primary metric"),
                ["leakage_findings"],
            ))
        elif finding["check"] == "session_overlap":
            observations.append(observation(
                "session_overlap", "WARNING",
                f"{finding['count']} capture session(s) have images in more than one split.",
                _leakage_causes(finding, "near-duplicate frames from the same sessions", split_changed),
                "split by session instead of by frame, re-train, and compare the primary metric",
                ["leakage_findings"],
            ))
    return observations


SCHEDULE_EFFECTS = {
    "learning_rate": "the learning rate falls",
    "mosaic": "Ultralytics stops mosaic augmentation (close_mosaic)",
}


def _training_observations(metrics: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    convergence = metrics.get("training_convergence")
    if not convergence:
        return []
    if convergence["status"] == "UNKNOWN":
        conditions = (convergence.get("provenance") or {}).get("conditions") or {}
        return [_overfitting_observation(conditions)] if conditions.get("overfitting_suspected") else []
    conditions = convergence["provenance"]["conditions"]
    observations = []
    below_best = ("last_value" in conditions
                  and exceeds(conditions["best_value"], conditions["last_value"], conditions["delta"]))
    if convergence["value"] == "NOT_MET":
        causes = ["training stopped before the metric plateaued (too few epochs or early stopping)"]
        effects = [SCHEDULE_EFFECTS[name] for name in conditions.get("schedule_end_effects", SCHEDULE_EFFECTS)]
        if effects:
            causes.insert(0, "accuracy often rises as a schedule ends, whatever its length, possibly because "
                          + " and ".join(effects))
        near = conditions.get("last_near_best_epoch", conditions["best_epoch"])
        if (below_best and conditions["max_improvement"] <= conditions["delta"]
                and near <= conditions["last_epoch"] - conditions["window"]):
            causes.insert(0, f"the metric is rising again after falling below its best of "
                             f"{conditions['best_value'] * 100:.1f}% at epoch {conditions['best_epoch']}, "
                             f"which it has not come within {pp(conditions['delta'])} of since epoch {near}")
        longer = "train the same setup with a longer schedule and compare the best values"
        verification = f"NOT_MET does not say that more epochs help: {longer}"
        if conditions.get("overfitting_suspected"):
            verification = ("NOT_MET does not say that more epochs help, and the accuracy of the last epochs is still below that "
                            f"around the best one: settle overfitting_suspected first, and only if the model does not overfit {longer}")
        improved, rose, threshold = pp_against(conditions["delta"], conditions["max_improvement"],
                                               conditions.get("window_rise", 0.0))
        observations.append(observation(
            "not_converged", "WARNING",
            f"{conditions['metric_id']} improved on its previous best by {improved} and rose by {rose} within the last "
            f"{conditions['window']} epochs (threshold {threshold}).",
            causes,
            verification,
            ["training_convergence"],
        ))
    if below_best:
        observations.append(_below_best_epoch(conditions, convergence["value"]))
    if conditions.get("overfitting_suspected"):
        observations.append(_overfitting_observation(conditions))
    return observations


START_EXAMPLE = {
    True: ", for example by moving the loaded starting weights away from a better point",
    None: ", for example by moving starting weights, if the run loaded any, away from a better point",
}
BEST_PT_NOTE = ("best.pt holds the epoch with the best Ultralytics fitness, which can differ from epoch {} of this "
                "metric")


def _overfitting_observation(conditions: dict[str, Any]) -> dict[str, Any]:
    evidence = conditions["overfitting_evidence"]
    peak, recent = evidence["peak_epochs"], evidence["recent_epochs"]
    accuracy, val, train = evidence["accuracy"], evidence["val_loss"], evidence["train_loss"]
    fall, threshold = pp_against(evidence["delta"], accuracy["peak"] - accuracy["recent"])
    fact = (f"Over epochs {recent[0]}–{recent[1]}, the median {conditions['metric_id']} was "
            f"{accuracy['recent'] * 100:.1f}%, {fall} below its median of "
            f"{accuracy['peak'] * 100:.1f}% over epochs {peak[0]}–{peak[1]} around the best epoch "
            f"{evidence['best_epoch']} (threshold {threshold}); between the two spans the median "
            f"validation loss rose from {val['peak']:.3f} to {val['recent']:.3f} and the median training loss fell "
            f"from {train['peak']:.3f} to {train['recent']:.3f}.")
    return observation(
        "overfitting_suspected", "WARNING", fact,
        ["overfitting to the training set"],
        f"evaluate best.pt and last.pt on the training and validation splits ({BEST_PT_NOTE.format(evidence['best_epoch'])}): "
        "overfitting shows as training accuracy still rising while validation accuracy falls; then try stronger "
        "augmentation, more data, or keeping best.pt",
        ["training_convergence"],
    )


def _below_best_epoch(conditions: dict[str, Any], state: str) -> dict[str, Any]:
    best_epoch, last_epoch = conditions["best_epoch"], conditions["last_epoch"]
    near = conditions.get("last_near_best_epoch", best_epoch)
    fall, threshold = pp_against(conditions["delta"], conditions["best_value"] - conditions["last_value"])
    fact = (f"{conditions['metric_id']} ended at {conditions['last_value'] * 100:.1f}% at epoch {last_epoch}, "
            f"{fall} below its best of "
            f"{conditions['best_value'] * 100:.1f}% at epoch {best_epoch} (threshold {threshold}); "
            f"the metrics table reports the best epoch.")
    if near != best_epoch:
        fact += f" It was last within {pp(conditions['delta'])} of the best at epoch {near}."
    loss_min = conditions.get("val_loss_min_epoch")
    if loss_min is not None:
        fact += f" Validation loss was lowest at epoch {loss_min}."
    causes = []
    if near <= conditions["window"]:
        causes.append(f"the training schedule (learning rate, warmup) lowered accuracy after epoch {near}"
                      + START_EXAMPLE.get(conditions.get("starts_from_weights"), ""))
    if state == "NOT_MET":
        causes.append("the last epochs are a temporary dip or the recovery from one")
    if loss_min is not None and loss_min < last_epoch:
        causes.append("the model kept training past its best point and started to overfit")
    if near > conditions["window"]:
        causes.append("the learning-rate schedule or another training setting changed late in training")
    early_best = early_best_note(conditions)
    if state == "MET" and early_best:
        causes.append(early_best)
    return observation(
        "below_best_epoch", "WARNING", fact, causes,
        f"evaluate best.pt and last.pt on the same validation split and keep the better one "
        f"({BEST_PT_NOTE.format(best_epoch)}); "
        "compare the training and validation losses over the epochs",
        ["training_convergence"],
    )


COCO_OBSERVATIONS = {
    "missing_image_file": ("{count} image(s) listed in the annotations have no file in the image directory.",
                           ["images were moved, renamed, or not downloaded", "file_name points outside the image directory"],
                           "compare the annotation file_name entries with the image directory"),
    "orphan_annotation": ("{count} annotation(s) refer to an image id that the file does not list.",
                          ["images were removed from the annotation file without their annotations"],
                          "remove the annotations or restore their images, then re-run the evaluation"),
    "unknown_category": ("{count} annotation(s) use a category id that the file does not define.",
                         ["categories were renumbered or removed after annotation"],
                         "check the categories list against the category ids used by annotations"),
    "duplicate_id": ("{count} id(s) are repeated within one annotation file.",
                     ["annotation files were merged without renumbering"],
                     "renumber images, categories, and annotations so each id is unique in its file"),
    "invalid_box": ("{count} annotation(s) have a box that is not four finite numbers with positive width and height.",
                    ["annotation export errors", "boxes stored as corners instead of [x, y, width, height]"],
                    "inspect the listed annotations and fix or remove their boxes"),
    "category_mismatch": ("{count} split(s) define categories that differ from the first split's.",
                          ["the splits were exported with different category lists"],
                          "use one category list, with the same ids and names, for every split"),
    "box_out_of_bounds": ("{count} annotation(s) have a box that extends more than one pixel outside its image.",
                          ["the image width or height in the file is wrong", "boxes were not clipped to the image"],
                          "check the listed images' sizes and clip or fix the boxes"),
    "class_absent": ("{count} class(es) have training instances but none in one or more evaluation splits.",
                     ["the split was not stratified by class", "rare classes fell entirely into train"],
                     "add evaluation instances of these classes, or report their accuracy as not evaluated"),
}


def _coco_observations(checks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    observations = []
    for check in checks:
        fact, causes, verify = COCO_OBSERVATIONS[check["check"]]
        observations.append(observation(check["check"], check["severity"], fact.format(count=check["count"]),
                                        causes, verify, ["data_profile"]))
    return observations


def _repeated_listings(splits: dict[str, Any]) -> list[dict[str, Any]]:
    repeated = {name: s["repeated_listings"] for name, s in splits.items() if s.get("repeated_listings")}
    if not repeated:
        return []
    listed = ", ".join(f"{name}: {count}" for name, count in repeated.items())
    return [observation(
        "repeated_listings", "INFO",
        (f"Images are listed {sum(repeated.values())} more time(s) after their first ({listed}). The counts here hold "
         "each image once; training uses it, and validation scores it, once per listing."),
        ["images repeated on purpose, to weigh them more in training", "overlapping directories or lists in one split"],
        "confirm that the repeats are intended, above all in a validation or test split", ["data_profile"],
    )]


def _data_observations(profile: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not profile:
        return []
    if profile.get("format") == "coco":
        return _coco_observations(profile["checks"])
    observations = []
    splits = profile["splits"]
    malformed = sum(s["malformed_labels"] for s in splits.values())
    unnamed = sum(s.get("unnamed_class_labels", 0) for s in splits.values())
    unread = {kind: sum(s.get(f"unreadable_{kind}", 0) for s in splits.values()) for kind in ("images", "labels")}
    missing = sum(s["images"] - s["labels"] for s in splits.values()) - unread["labels"]
    empty = sum(s["empty_labels"] for s in splits.values())
    if any(unread.values()):
        observations.append(observation(
            "unreadable_files", "WARNING",
            (f"{unread['images']} image(s) and {unread['labels']} label file(s) of the dataset cannot be read here, so "
             "the counts, class distribution and leakage checks leave them out, and their split has no hash."),
            ["files moved or deleted after training", "links or list entries that point outside the project",
             "a space or a byte order mark before a path in a list file", "files or directories this account may not read"],
            "restore the files, copy them into the project or allow reading them, then re-run", ["data_profile"],
        ))
    observations += _repeated_listings(splits)
    if malformed:
        observations.append(observation(
            "malformed_labels", "WARNING",
            f"{malformed} label file(s) contain invalid lines"
            + (f", {unnamed} of them with class ids that the dataset YAML does not name." if unnamed else "."),
            ["annotation export errors", "class indices outside the names list", "coordinates outside [0, 1]",
             "box and polygon lines in one file", "a byte order mark at the start of a file"],
            ("name the missing classes in the dataset YAML, or fix or remove the invalid lines, then train again: a run "
             "trained before may have left these images out of training and validation") if unnamed else
            "inspect the label files and fix or remove invalid lines", ["data_profile"],
        ))
    if missing:
        observations.append(observation(
            "missing_labels", "INFO", f"{missing} image(s) have no label file.",
            ["intentional background images", "annotations missing for these images"],
            "confirm that unlabeled images are intended as background", ["data_profile"],
        ))
    if empty:
        observations.append(observation(
            "empty_labels", "INFO", f"{empty} label file(s) are empty.",
            ["intentional background images", "annotations missing for these images"],
            "confirm that empty label files are intended as background", ["data_profile"],
        ))
    counts = profile["class_counts"]
    zero = sorted(name for name, count in counts.items() if count == 0)
    if zero:
        observations.append(observation(
            "empty_class", "WARNING", f"{len(zero)} class(es) have no instances: {', '.join(zero[:10])}.",
            ["unused classes in data.yaml", "annotations missing for these classes"],
            "remove unused classes or collect examples for them", ["data_profile"],
        ))
    present = {name: count for name, count in counts.items() if count > 0}
    if len(present) >= 2:
        most, least = max(present, key=lambda n: present[n]), min(present, key=lambda n: present[n])
        ratio = present[most] / present[least]
        if ratio >= IMBALANCE_RATIO:
            observations.append(observation(
                "class_imbalance", "WARNING",
                f"'{most}' has {present[most]} instances and '{least}' has {present[least]} ({ratio:.1f}x).",
                ["minority classes may be under-learned"],
                "check per-class AP in Ultralytics validation output for the minority classes",
                ["data_profile"],
            ))
    return observations


def _unrecorded_advice(run: bool, baseline: bool, profiled: bool) -> tuple[str, str]:
    """The cause and the remedy when a record does not say which label files held unnamed classes."""
    sides = [name for name, short in (("the run", run), ("the baseline", baseline)) if short]
    again = [step for step, short in (("train again", run), ("measure the baseline again", baseline)) if short]
    first = "" if profiled else "first correct the paths of the dataset YAML, as the report has no data_profile now; "
    records = "the records of the run and the baseline are" if len(sides) > 1 else f"the record of {sides[0]} is"
    remedy = (f"{first}add unnamed_classes beside the split_hash of {' and '.join(sides)}: data_profile.val_unnamed_classes "
              "if its dataset YAML had the class names of the current one, or none if it named every class in the labels; if "
              f"neither is known, {' and '.join(again)}")
    return f"{records} from before 0.14.0", remedy


def _comparison_advice(item: dict[str, Any], profiled: bool) -> tuple[list[str], str]:
    """The possible causes of a comparison that was not made, and what to do: about what the records lack when they do not
    say what was evaluated, since measuring the baseline again would not change that of the run. When several baselines match,
    nothing is wrong with how they were measured."""
    if item["reason"].endswith(KEEP_ONE):
        return [], KEEP_ONE.replace("one", "one baseline")
    issue = item["provenance"]["conditions"].get("evaluation_split_issue")
    unrecorded = {side: f"the {side}'s {UNRECORDED}" for side in ("run", "baseline")}
    short = {side: reason in item["reason"] for side, reason in unrecorded.items()}
    advice = [_unrecorded_advice(**short, profiled=profiled)] if any(short.values()) else []
    if issue:
        advice.append(("the analyzed run was not, or may not have been, validated on the whole val split",
                       "compare a run validated on the whole val split, with its split_hash and unnamed_classes recorded under training_runs"))
    if UNRECORDED_EVALUATOR in item["reason"]:
        advice.append(("the evaluator of the run was not recorded right after its training",
                       ("record the version that the run was trained with as evaluator beside its split_hash under training_runs; if it "
                        "is not known, train again and record the new run")))
    known = (*unrecorded.values(), UNRECORDED_EVALUATOR, *([issue] if issue else []))
    if not all(reason.startswith(known) for reason in item["reason"].split("; ")):
        advice.append(("the baseline was measured under different or unverified conditions",
                       "measure the baseline with the same evaluator version, evaluation split, and conditions"))
    return [cause for cause, _ in advice], "; ".join(remedy for _, remedy in advice)


def _comparison_observations(metrics: list[dict[str, Any]], profiled: bool) -> list[dict[str, Any]]:
    observations = []
    for item in metrics:
        spread = item.get("seed_spread")
        if spread and spread["within"]:
            gap, limit = agreeing(beyond, (abs(item["gap_pp"]), spread["limit_pp"]), (2, 2), fixed)
            observations.append(observation(
                f"gap_within_seed_spread_{item['metric_id']}", "INFO",
                (f"The {item['metric_id']} gap ({'-' if item['gap_pp'] < 0 else '+'}{gap}pp) is within the seed spread the "
                 "baseline states: "
                 f"one run varies by {spread['sd_pp']:.2f}pp between seeds, so two single runs of the same setup "
                 f"can differ by up to about {limit}pp "
                 f"({2 ** 0.5 * seed_multiplier(spread['sd_runs']):.1f} × that, with {seed_basis(spread['sd_runs'])}) "
                 "from the seed alone."),
                ["the two runs differ only in seed, or in a change too small to show above that spread"],
                "train both setups with several seeds and compare their means",
                [item["metric_id"]],
            ))
        if item["comparability"] in {"PARTIAL", "NOT_COMPARABLE"}:
            causes, advice = _comparison_advice(item, profiled)
            observations.append(observation(
                f"baseline_{item['comparability'].lower()}_{item['metric_id']}", "INFO",
                f"The {item['metric_id']} baseline was not compared: {item['reason']}.",
                causes, advice, [item["metric_id"]],
            ))
    return observations


FILES_CHANGED = "validation images or labels were added, removed, or edited after training"
COPIED_FROM_COCO = ("the recorded split hash was copied from the Data Profile, which is of the COCO files that coco names in inspector.yaml, "
                    "and they changed since")
NAMES_CHANGED = "the class names in the dataset YAML were changed after training, so validation now leaves other images out"


def _split_change(split: EvaluationSplit, current: CurrentSplit | None) -> str | None:
    """How the current val split is known to differ from the recorded one, if it does."""
    if current is None or split.split_hash is None:
        return None
    if split.split_hash != current.split_hash:
        return FILES_CHANGED
    now = EvaluationSplit(current.split_hash, current.unnamed_classes, False)
    return NAMES_CHANGED if not split.merged and unnamed_differ(split, now) else None


def _split_observations(metrics: list[dict[str, Any]], current: CurrentSplit | None, beside_coco: bool) -> list[dict[str, Any]]:
    """The val split changed since training. Nothing is said of a run validated on another split, or perhaps on one; of
    a run that may have been validated on part of its split, not which images it was scored on. In a project that names COCO
    files, the recorded hash may be one of theirs from before they changed."""
    changes = {
        m["metric_id"]: change for m in metrics
        if m["status"] == "MEASURED"
        and m["provenance"].get("target", {}).get("split") == "val"
        and (change := _split_change(evaluation_split(
            m["provenance"]["target"], m["provenance"].get("conditions", {}).get("single_cls", False)), current))
    }
    if not changes:
        return []
    stale, causes = list(changes), sorted(set(changes.values()))
    copied = [COPIED_FROM_COCO] if beside_coco and FILES_CHANGED in causes else []
    issue = next((found for m in metrics if m["metric_id"] in stale
                  and (found := m["provenance"].get("conditions", {}).get("evaluation_split_issue"))), None)
    if issue:
        return [observation(
            "validation_split_changed", "WARNING",
            (f"The validation split recorded for the analyzed run differs from the current one. Besides, {issue}, so "
             f"neither is known to hold just the images that {', '.join(stale)} were computed on."), [*causes, *copied],
            ("check which images the run was validated on before using either split; a run validated on the whole current "
             "split, with its own split_hash and unnamed_classes recorded under training_runs, can be compared on it"),
            stale,
        )]
    return [observation(
        "validation_split_changed", "WARNING",
        (f"The validation split recorded for the analyzed run differs from the current one; "
         f"{', '.join(stale)} were computed on the recorded split, not the current split.") if causes != [NAMES_CHANGED] else
        (f"The validation files are those recorded for the analyzed run, but validation now leaves other images out; "
         f"{', '.join(stale)} were computed on the images left then."),
        [*causes, *copied],
        ("train a new run on the current split and record that run's split_hash, unnamed_classes, evaluator and results_hash under "
         "training_runs; keep what is recorded for this run, since a standalone validation does not update its results.csv"
         + ("; if its split_hash was copied from the Data Profile, set results to null in the entry" if copied else "")),
        stale,
    )]


def _incomplete_search(unreadable: list[str], selected: str | None) -> list[dict[str, Any]]:
    if not unreadable:
        return []
    effect = "the analyzed run may not be the newest" if selected else "there may be a training run although none was found"
    more = f" and {len(unreadable) - LISTED_PATHS} more" if len(unreadable) > LISTED_PATHS else ""
    return [observation(
        "run_search_incomplete", "WARNING",
        (f"{len(unreadable)} path(s) searched for training runs could not be read: "
         f"{', '.join(unreadable[:LISTED_PATHS])}{more}. A run or dataset YAML there is not seen, so {effect}."),
        ["files or directories this account may not read"],
        "allow reading them and re-run, or name the run with --run or run in inspector.yaml",
        ["box_map50_95", "training_convergence"],
    )]


def _entries(indexes: list[int]) -> str:
    listed = ", ".join(f"training_runs/{index}" for index in indexes[:LISTED_PATHS])
    return listed + (f" and {len(indexes) - LISTED_PATHS} more" if len(indexes) > LISTED_PATHS else "")


# For each way in which an entry is the record of no run: the observation, what the entries do, its causes, and what to do.
UNATTACHED_RECORDS = {
    Standing.UNFOUND: (
        "recorded_run_not_found", "name no results.csv that can be read in the project",
        "a mistyped path, or a run that was moved or deleted",
        ("correct the path of a run that is still there; in the entry of a deleted run, set its results to null, which keeps what it "
         "tells of its split and gives it to no run trained later into a folder of that name")),
    Standing.LINKED: (
        "recorded_run_is_linked", "name a results.csv through a link and have no results_hash",
        "a link such as latest, which is moved to each new run",
        ("write the path of the run that the entry was recorded for, without the link, which may lead to another run by now; an "
         "entry recorded with the results_hash of its run can keep the link")),
    Standing.REPLACED: (
        "recorded_run_replaced", "name a results.csv that no longer has the results_hash recorded for it, by them or by another entry",
        "another run trained into the folder, a link moved to another run, or training resumed after the entry was recorded",
        ("record the run that is there now, with its results_hash, from the report made right after its training, beside the entry; "
         "where a link was moved, write the path of the recorded run's own folder in the entry; set results to null in the entry of "
         "a run that is gone, which keeps what it tells of its split")),
    Standing.COCO_SPLIT: (
        "recorded_split_is_coco", "record the split hash of the COCO files that coco names in inspector.yaml",
        "the split hash was copied from the Data Profile, which is of those files and not of the split that the run was validated on",
        ("record framework.val_split_hash and framework.val_unnamed_classes instead, for a run trained earlier only if the files of "
         "its validation split have not changed since; otherwise train again and record the new run")),
    Standing.CONTRADICTED: (
        "recorded_run_contradicted", "name a run for which a scaling runs file records another split_hash or evaluator",
        "one of them was recorded for an earlier run in the folder, or copied from another report",
        ("give the run the split_hash and evaluator recorded right after its training in both; if they are not known, train again. In the "
         "entry of an earlier run under training_runs, set results to null")),
}


def recorded_run_observations(unattached: Mapping[Standing, list[int]], affected: list[str]) -> list[dict[str, Any]]:
    """The entries of training_runs, by index, that are the record of no run although they name one. Their paths are not shown, as
    they may lie outside the project."""
    return [observation(
        name, "INFO",
        (f"{len(indexes)} item(s) listed under training_runs in inspector.yaml {does}: {_entries(indexes)}. What they record is "
         "taken as the record of no run in this report."),
        [cause], verification, affected,
    ) for kind, indexes in unattached.items() for name, does, cause, verification in [UNATTACHED_RECORDS[kind]]]


def _undated_runs(runs: dict[str, Any]) -> list[dict[str, Any]]:
    """Several runs whose file times do not tell which was trained last."""
    undated = runs["undated"]
    if not undated:
        return []
    more = f" and {len(undated) - LISTED_PATHS} more" if len(undated) > LISTED_PATHS else ""
    return [observation(
        "newest_run_unknown", "WARNING",
        (f"{runs['count']} training runs were found, and the file times do not tell which of these {len(undated)} was trained "
         f"last: {', '.join(undated[:LISTED_PATHS])}{more}. Analyzed: {runs['selected']}."),
        ["the project was cloned, copied or unpacked, which gives every file a new time", "runs that ended at the same time"],
        "before using these values, name the run you mean with --run or run in inspector.yaml",
        ["box_map50_95", "training_convergence"],
    )]


def _run_observations(runs: dict[str, Any]) -> list[dict[str, Any]]:
    if runs["count"] < 2 or runs["selected_by"] != "newest_modified":
        return []
    return [observation(
        "multiple_runs", "INFO",
        f"{runs['count']} training runs were found; the most recently modified one was analyzed: {runs['selected']}.",
        ["several experiments in the project; file modification times can change when the project is copied"],
        ("confirm the analyzed run is the one you meant; to analyze another without moving or deleting files, set "
         "run in inspector.yaml or pass --run"),
        ["box_map50_95", "training_convergence"],
    )]


def detection_observations(
    metrics: list[dict[str, Any]],
    profile: dict[str, Any] | None,
    findings: list[dict[str, Any]],
    current: CurrentSplit | None = None,
    recorded: EvaluationSplit | None = None,
    beside_coco: bool = False,
) -> list[dict[str, Any]]:
    """Observations from the metrics and the data profile. The val split recorded for the run (recorded, from inspector.yaml) is
    compared with that of its own dataset as it is now (current): a COCO dataset profiled in an Ultralytics project is not what its
    YOLO run was validated on. A leak's cause uses the recorded hash even when the run has no accuracy to be stale."""
    by_id = {m["metric_id"]: m for m in metrics}
    split_changed = _split_observations(metrics, current, beside_coco)
    recorded_differs = recorded is not None and _split_change(recorded, current) is not None
    return (
        _leakage_observations(findings, bool(split_changed) or recorded_differs)
        + split_changed
        + _training_observations(by_id)
        + _data_observations(profile)
        + _comparison_observations(metrics, profile is not None)
    )


def run_observations(runs: dict[str, Any]) -> list[dict[str, Any]]:
    return _incomplete_search(runs["unreadable"], runs["selected"]) + _undated_runs(runs) + _run_observations(runs)
