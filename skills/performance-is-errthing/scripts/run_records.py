"""Which run of the project an entry of training_runs, or of a scaling runs file, was recorded for (PRD §8.4.3).

An entry belongs to the run at its path. The path alone does not tell a run from one trained into its folder later, or from
the one that a link leads to now; the hash of its results.csv, recorded with the entry, does.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any

from common import ConfigError, contained_file, evaluator_key, first_json_line

ARGS_FILE = "args.yaml"
UNRECORDED_EVALUATOR = ("the evaluator version of the run is not recorded, and the one that the project's files name now may be a later "
                        "one (record it under training_runs in inspector.yaml)")


class Standing(Enum):
    """Whether an entry is the record of a run of the project."""
    RUN = "it is the record of the run at its path"
    SPLIT_ONLY = "it names no run on purpose"
    UNFOUND = "it names no file of the project"
    LINKED = "its path goes through a link, which may lead to another run than it did"
    REPLACED = "the file at its path is not the one recorded, by it or by another entry"
    COCO_SPLIT = "its split_hash is that of the COCO files, on which no Ultralytics run was validated"
    CONTRADICTED = "another file records another split_hash or evaluator for the run at its path"


UNATTACHED = (Standing.UNFOUND, Standing.LINKED, Standing.REPLACED, Standing.COCO_SPLIT, Standing.CONTRADICTED)


@dataclass(frozen=True)
class Shown:
    """What the rest of the project shows of an entry: the run_keys at which a results_hash was recorded that is not that of the
    run there now, the val split hash of the COCO files that inspector.yaml names, and the run_keys of the runs whose records do not
    agree."""
    replaced: frozenset[Hashable] = frozenset()
    coco_split: str | None = None
    contradicted: frozenset[Hashable] = frozenset()


@dataclass(frozen=True)
class RunRecords:
    """The entries of training_runs that are the record of a run, by the run_key of that run, the others that name one, by index,
    and what else the project shows of any entry."""
    runs: Mapping[Hashable, dict[str, Any]] = field(default_factory=dict)
    unattached: Mapping[Standing, list[int]] = field(default_factory=dict)
    shown: Shown = Shown()


def recorded_evaluator(record: Mapping[str, Any] | None) -> dict[str, Any]:
    """The evaluator of an Ultralytics run, as its record gives it. The version that the project's files name now is no evidence of
    the one that a past run was evaluated with."""
    if record and "evaluator" in record:
        return {**record["evaluator"], "version_source": "USER_SPECIFIED"}
    return {"package": "ultralytics", "version": None, "version_source": "UNKNOWN"}


def ultralytics_version(evaluator: Mapping[str, Any] | None) -> str | None:
    """The Ultralytics release of an evaluator, which decides how a run was validated, or None when it is not known."""
    return evaluator["version"] if evaluator and evaluator["package"] == "ultralytics" else None


def results_hash(path: Path) -> str:
    """The hash of a results.csv, whatever its line ends are. Raises OSError."""
    digest = hashlib.sha256()
    for line in path.read_bytes().splitlines():
        digest.update(line + b"\n")
    return f"sha256:{digest.hexdigest()}"


def args_file(results_csv: Path) -> Path:
    """The args.yaml of the run that wrote a results.csv. One beside a link to that file may be of another run."""
    return Path(os.path.realpath(results_csv)).with_name(ARGS_FILE)


def _is_json_log(path: Path) -> bool:
    """Whether a file is a log of JSON lines, as other frameworks write, whatever its name is."""
    return isinstance(first_json_line(path), dict)


def results_file(root: Path, results: str) -> Path | None:
    """The file of the project that a recorded path names, as written or, where it goes up from a folder that is not there, once
    that is left out."""
    written = Path(root) / results
    return next((path for path in (written, Path(os.path.normpath(written))) if contained_file(path, root)), None)


def _written_path(root: Path, results: str) -> str:
    return os.path.normpath(Path(root).resolve() / results)


def run_key(root: Path, results: str) -> Hashable:
    """What tells the results.csv of a run from another, however its path is written: the file with its folder where there is one
    in the project, which a symlink, or other letter cases on some systems, also name. Else the path. The folder counts because
    runs can share a file through hard links."""
    path = results_file(root, results)
    if path is None:
        return os.path.normcase(_written_path(root, results))
    real = Path(os.path.realpath(path))
    found, folder = real.stat(), real.parent.stat()
    return (found.st_dev, folder.st_ino, found.st_ino) if found.st_ino else os.path.normcase(real)


def _is_linked(root: Path, results: str, path: Path) -> bool:
    return os.path.normcase(os.path.realpath(path)) != os.path.normcase(_written_path(root, results))


def standing(root: Path, entry: Mapping[str, Any], shown: Shown = Shown()) -> Standing:
    results = entry["results"]
    if results is None:
        return Standing.SPLIT_ONLY
    path = results_file(root, results)
    if path is None:
        return Standing.UNFOUND
    if shown.coco_split is not None and entry["split_hash"] == shown.coco_split and not _is_json_log(path):
        return Standing.COCO_SPLIT
    if "results_hash" in entry:
        try:
            if results_hash(path) != entry["results_hash"]:
                return Standing.REPLACED
        except OSError:
            return Standing.UNFOUND
    elif _is_linked(root, results, path):
        return Standing.LINKED
    elif run_key(root, results) in shown.replaced:
        return Standing.REPLACED
    return Standing.CONTRADICTED if run_key(root, results) in shown.contradicted else Standing.RUN


def _replaced(root: Path, entries: Iterable[Mapping[str, Any]]) -> frozenset[Hashable]:
    """The run_keys at which an entry with a results_hash shows that another run was recorded than the one there now. An entry
    through a link does not: the link may have been moved."""
    found = set()
    for entry in entries:
        path = results_file(root, entry["results"]) if standing(root, entry) is Standing.REPLACED else None
        if path is not None and not _is_linked(root, entry["results"], path):
            found.add(run_key(root, entry["results"]))
    return frozenset(found)


def evaluator_of(entry: Mapping[str, Any]) -> Hashable:
    """The evaluator that an entry names, however its version is written, or None."""
    return evaluator_key(entry["evaluator"]["package"], entry["evaluator"]["version"]) if "evaluator" in entry else None


def _contradicted(root: Path, entries: Iterable[Mapping[str, Any]], standings: Iterable[Standing]) -> frozenset[Hashable]:
    """The run_keys of the runs of which two records name another split_hash or evaluator. A run has one of each, so one record is
    of another run or was copied wrongly, and nothing says which."""
    records: dict[Hashable, list[Mapping[str, Any]]] = {}
    for entry, found in zip(entries, standings):
        if found is Standing.RUN:
            records.setdefault(run_key(root, entry["results"]), []).append(entry)
    return frozenset(key for key, of_run in records.items() if len({entry["split_hash"] for entry in of_run}) > 1
                     or len({evaluator_of(entry) for entry in of_run} - {None}) > 1)


def _check_alike(root: Path, entries: Iterable[Mapping[str, Any]], standings: Iterable[Standing]) -> None:
    """Raises ConfigError when two entries of training_runs that are, or without a file to tell would be, the record of one run
    differ."""
    seen: dict[Hashable, tuple[int, dict[str, Any]]] = {}
    for index, (entry, found) in enumerate(zip(entries, standings)):
        if found is not Standing.RUN and (found is not Standing.UNFOUND or "results_hash" in entry):
            continue
        recorded = {"split_hash": entry["split_hash"], "unnamed_classes": entry.get("unnamed_classes"), "evaluator": evaluator_of(entry)}
        first, other = seen.setdefault(run_key(root, entry["results"]), (index, recorded))
        if other != recorded:
            raise ConfigError(f"inspector.yaml: training_runs/{index} names the run of training_runs/{first} with another "
                              "split_hash, unnamed_classes or evaluator; keep the entry recorded right after that run, and set "
                              "results to null in one of an earlier run in that folder")


def read_records(root: Path, entries: Sequence[dict[str, Any]], elsewhere: Iterable[Mapping[str, Any]] = (),
                 coco_split: str | None = None) -> RunRecords:
    """What the entries of training_runs record. elsewhere holds the entries of scaling runs files, which can show that an entry is
    of another run, or contradict it. Raises ConfigError when two entries of training_runs contradict each other."""
    listed = [*entries, *elsewhere]
    shown = Shown(_replaced(root, listed), coco_split)
    standings = [standing(root, entry, shown) for entry in listed]
    _check_alike(root, entries, standings)
    shown = replace(shown, contradicted=_contradicted(root, listed, standings))
    standings = [standing(root, entry, shown) for entry in entries]
    return RunRecords(
        runs={run_key(root, entry["results"]): entry for entry, found in zip(entries, standings) if found is Standing.RUN},
        unattached={kind: [index for index, found in enumerate(standings) if found is kind]
                    for kind in UNATTACHED if kind in standings},
        shown=shown)
