"""Which files named results.csv are training logs, and which of several runs is analyzed when the user names none.

The newest run is known by its file's time. A clone, a copy or an unpacked archive gives every file a new time, which shows in
runs, or in the first and last file of one run, that lie only moments apart; such times do not order the runs (PRD §10.9).
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

from run_records import args_file

NEWEST_MODIFIED, HIGHEST_NUMBER, LARGEST_LOG = "newest_modified", "highest_number", "largest_log"
TOLD_APART_SECONDS = 10  # starting a training and logging its first epoch takes longer
MAX_HEADER_BYTES = 65_536
LOGGED_COLUMN = re.compile(r"""(?:^|[\s,;"'])(?:train|val|metrics)/""")
UNDATED = "since the file times do not tell which is the newest"
SELECTED_BY = {"command_line": "selected by --run", "inspector_yaml": "selected by `run` in inspector.yaml",
               NEWEST_MODIFIED: "the most recently modified run file", HIGHEST_NUMBER: f"the highest-numbered run, {UNDATED}",
               LARGEST_LOG: f"the longest log among the highest-numbered runs, {UNDATED}"}


@dataclass(frozen=True)
class RunChoice:
    path: Path
    selected_by: str
    undated: tuple[Path, ...] = ()  # the chosen run and those that may have been trained after it


def is_ultralytics_log(results_csv: Path) -> bool:
    """False for another table of that name: no args.yaml lies beside it, and its header has none of the columns that
    Ultralytics and YOLOv5 log. A file that is still empty or may not be read can be a run."""
    if os.path.lexists(args_file(results_csv)):
        return True
    try:
        with results_csv.open("rb") as handle:
            header = handle.readline(MAX_HEADER_BYTES).decode("utf-8-sig", errors="replace").strip()
    except OSError:
        return True
    return not header or LOGGED_COLUMN.search(header) is not None


def _numbers(name: str) -> tuple[str, tuple[int, ...]]:
    """A name without its numbers, and the numbers. Ultralytics writes train, train2, train3: no number is the first."""
    counted = name if re.search(r"[0-9]$", name) else f"{name}1"
    return re.sub(r"[0-9]+", "#", counted), tuple(int(n) for n in re.findall(r"[0-9]+", counted))


def _last_of_each_series(paths: Sequence[Path]) -> list[Path]:
    """The runs left once each run that differs from a higher-numbered one only in the numbers of one folder is left out."""
    for place in range(max(len(path.parts) for path in paths)):
        last: dict[tuple, tuple[tuple[int, ...], Path]] = {}
        for path in paths:
            folders = path.parts
            name, numbers = _numbers(folders[place]) if place < len(folders) else ("", ())
            series = (folders[:place], name, folders[place + 1:])
            last[series] = max(last.get(series, ((), path)), (numbers, path), key=lambda run: run[0])
        paths = [path for _, path in last.values()]
    return list(paths)


def _is_copy(results_csv: Path) -> bool:
    """Whether a run's files have the times of a copy. Training writes args.yaml as it starts and results.csv as it ends."""
    try:
        apart = results_csv.stat().st_mtime - args_file(results_csv).stat().st_mtime
    except OSError:
        return False
    return abs(apart) < TOLD_APART_SECONDS


def choose_run(paths: Iterable[Path]) -> RunChoice | None:
    """The run file modified last. When others were modified moments before it, or its time is that of a copy, which was trained
    last is not known: the highest-numbered is taken or, when several series are left, the longest log, which a trial run
    does not have."""
    timed = sorted(((path.stat().st_mtime, str(path), path) for path in paths), reverse=True)
    if not timed:
        return None
    gaps = (later[0] - earlier[0] for later, earlier in pairwise(timed))
    together = next((index for index, gap in enumerate(gaps, start=1) if gap >= TOLD_APART_SECONDS), len(timed))
    undated = tuple(path for _, _, path in (timed if _is_copy(timed[0][2]) else timed[:together]))
    if len(undated) == 1:
        return RunChoice(undated[0], NEWEST_MODIFIED)
    left = _last_of_each_series(undated)
    longest = max(left, key=lambda path: (path.stat().st_size, str(path)))
    return RunChoice(longest, HIGHEST_NUMBER if len(left) == 1 else LARGEST_LOG, undated)
