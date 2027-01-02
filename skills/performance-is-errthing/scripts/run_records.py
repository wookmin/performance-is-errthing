"""Which run of the project an entry of training_runs, or of a scaling runs file, was recorded for (PRD §8.4.3).

An entry belongs to the run at its path. The path alone does not tell a run from one trained into its folder later, or from
the one that a link leads to now; the hash of its results.csv, recorded with the entry, does.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Hashable, Mapping
from enum import Enum
from pathlib import Path
from typing import Any

from common import ConfigError, contained_file


class Standing(Enum):
    """Whether an entry is the record of a run of the project."""
    RUN = "it is the record of the run at its path"
    SPLIT_ONLY = "it names no run on purpose"
    UNFOUND = "it names no file of the project"
    LINKED = "its path goes through a link, which may lead to another run than it did"
    REPLACED = "the file at its path is not the one recorded"


UNATTACHED = (Standing.UNFOUND, Standing.LINKED, Standing.REPLACED)


def results_hash(path: Path) -> str:
    """The hash of a results.csv, whatever its line ends are. Raises OSError."""
    digest = hashlib.sha256()
    for line in path.read_bytes().splitlines():
        digest.update(line + b"\n")
    return f"sha256:{digest.hexdigest()}"


def _results_file(root: Path, results: str) -> Path | None:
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
    path = _results_file(root, results)
    if path is None:
        return os.path.normcase(_written_path(root, results))
    real = Path(os.path.realpath(path))
    found, folder = real.stat(), real.parent.stat()
    return (found.st_dev, folder.st_ino, found.st_ino) if found.st_ino else os.path.normcase(real)


def _is_linked(root: Path, results: str, path: Path) -> bool:
    return os.path.normcase(os.path.realpath(path)) != os.path.normcase(_written_path(root, results))


def standing(root: Path, entry: Mapping[str, Any]) -> Standing:
    results = entry["results"]
    if results is None:
        return Standing.SPLIT_ONLY
    path = _results_file(root, results)
    if path is None:
        return Standing.UNFOUND
    if "results_hash" not in entry:
        return Standing.LINKED if _is_linked(root, results, path) else Standing.RUN
    try:
        return Standing.RUN if results_hash(path) == entry["results_hash"] else Standing.REPLACED
    except OSError:
        return Standing.UNFOUND


def recorded_runs(root: Path, config: Mapping[str, Any]) -> dict[Hashable, dict[str, Any]]:
    """The entries of training_runs that are the record of a run, by the run_key of that run."""
    return {run_key(root, entry["results"]): entry for entry in config.get("training_runs", [])
            if standing(root, entry) is Standing.RUN}


def replaced_runs(root: Path, config: Mapping[str, Any]) -> frozenset[Hashable]:
    """The run_keys at which an entry of training_runs shows that another run was recorded, and none records the one there now.
    An entry through a link does not: the link may have been moved."""
    replaced = set()
    for entry in config.get("training_runs", []):
        path = _results_file(root, entry["results"]) if standing(root, entry) is Standing.REPLACED else None
        if path is not None and not _is_linked(root, entry["results"], path):
            replaced.add(run_key(root, entry["results"]))
    return frozenset(replaced - recorded_runs(root, config).keys())


def unattached_records(root: Path, config: Mapping[str, Any]) -> dict[Standing, list[int]]:
    """The entries of training_runs, by index, that are the record of no run although they name one."""
    standings = [standing(root, entry) for entry in config.get("training_runs", [])]
    return {kind: [index for index, found in enumerate(standings) if found is kind] for kind in UNATTACHED if kind in standings}


def check_recorded_runs(root: Path, entries: list[dict[str, Any]]) -> None:
    """Raises ConfigError when two entries that are, or without a file to tell would be, the record of one run differ."""
    seen: dict[Hashable, tuple[int, dict[str, Any]]] = {}
    for index, entry in enumerate(entries):
        found = standing(root, entry)
        if found is not Standing.RUN and (found is not Standing.UNFOUND or "results_hash" in entry):
            continue
        recorded = {name: value for name, value in entry.items() if name not in ("results", "results_hash")}
        first, other = seen.setdefault(run_key(root, entry["results"]), (index, recorded))
        if other != recorded:
            raise ConfigError(f"inspector.yaml: training_runs/{index} names the run of training_runs/{first} with another "
                              "split_hash or unnamed_classes; keep the entry recorded right after that run, and set results to "
                              "null in one of an earlier run in that folder")
