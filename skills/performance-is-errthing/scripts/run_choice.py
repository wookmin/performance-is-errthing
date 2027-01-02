"""Which files are training logs, and which of several runs is analyzed when the user names none.

The newest run is known by its file's time. A clone, a copy or an unpacked archive gives every file a new time, which shows in
runs, or in the first and last file of one run, that lie only moments apart; such times do not order the runs (PRD §10.9).
"""

from __future__ import annotations

import filecmp
import os
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

from cross_validation import FOLD
from run_records import args_file

NEWEST_MODIFIED, HIGHEST_NUMBER, LARGEST_LOG = "newest_modified", "highest_number", "largest_log"
TOLD_APART_SECONDS = 10  # starting a training and logging its first epoch takes longer
MAX_HEADER_BYTES = 65_536
LOGGED_COLUMN = re.compile(r"""(?:^|[\s,;"'])(?:metrics/|lr/(?:pg)?[0-9]|x/lr[0-9])""")
RESULTS_TXT = re.compile(r"\s*[0-9]+/[0-9]+\s+[0-9.]+G(?:\s+[0-9.]+){4}")  # epoch/epochs, GPU memory, and losses
DATE = re.compile(r"(?<![0-9])(?:19|20)[0-9]{2}([-_.]?)[01][0-9]\1[0-3][0-9]"
                  r"(?:[-_T .]?[0-2][0-9]([-_.:]?)[0-5][0-9](?:\2[0-5][0-9])?)?(?![0-9])")
NUMBERS_ONLY = re.compile(r"[0-9]+(?:[-_.:][0-9]+)*")
LAST_NUMBER = re.compile(r"(.*?)[-_ .]?([0-9]+(?:\.[0-9]+)*)")
COUNTED = {"train", "training", "val", "test", "predict", "tune", "exp", "experiment", "run", "round", "trial", "attempt", "try",
           "version", "ver", "v"}
UNDATED = "since the file times do not tell which is the newest"
SELECTED_BY = {"command_line": "selected by --run", "inspector_yaml": "selected by `run` in inspector.yaml",
               NEWEST_MODIFIED: "the most recently modified run file", HIGHEST_NUMBER: f"the highest-numbered run, {UNDATED}",
               LARGEST_LOG: f"the longest log among the runs that no name shows to be older, {UNDATED}"}


@dataclass(frozen=True)
class RunChoice:
    path: Path
    selected_by: str
    undated: tuple[Path, ...] = ()  # the chosen run and those that may have been trained after it


def is_ultralytics_log(results_csv: Path) -> bool:
    """False for another table of that name: no args.yaml lies beside it, and its header has neither a metric nor a learning rate
    under the names that Ultralytics and YOLOv5 log. A file that is still empty or may not be read can be a run."""
    if os.path.lexists(args_file(results_csv)):
        return True
    try:
        with results_csv.open("rb") as handle:
            header = handle.readline(MAX_HEADER_BYTES).decode("utf-8-sig", errors="replace").strip()
    except OSError:
        return True
    return not header or LOGGED_COLUMN.search(header) is not None


def without_copies(logs: Sequence[Path]) -> list[Path]:
    """The results.csv files but those copied on their own: no args.yaml lies beside them, and another run has the same file."""
    recorded = [log for log in logs if os.path.lexists(args_file(log))]

    def is_copy(log: Path) -> bool:
        try:
            return any(filecmp.cmp(log, other, shallow=False) for other in recorded)
        except OSError:
            return False

    return [log for log in logs if log in recorded or not is_copy(log)]


def is_results_txt(path: Path) -> bool:
    """Whether a file is the log that YOLOv5 wrote before it had a results.csv, and that YOLOv7 writes."""
    try:
        with path.open("rb") as handle:
            return RESULTS_TXT.match(handle.readline(MAX_HEADER_BYTES).decode("utf-8", errors="replace")) is not None
    except OSError:
        return False


def _numbers(text: str) -> tuple[int, ...]:
    return tuple(int(number) for number in re.findall(r"[0-9]+", text))


def _is_counter(base: str, beside: set[str]) -> bool:
    """Whether the number after this name counts runs: the name is one that is counted, or that of a run beside it, as of model
    and model2. Another number can be a setting, as in seg_640."""
    return re.split(r"[-_ .0-9]", base)[-1].lower() in COUNTED or base in beside


def _place_in_series(name: str, beside: set[str]) -> tuple[str, tuple[int, ...]]:
    """The name of the series that a folder's name belongs to, and its place there by a date, a fold, or a count. Ultralytics
    writes train, train2 (or train-2), train3: no number is the first. A name without an order is a series of its own."""
    if date := DATE.search(name):
        return f"{name[:date.start()]}<date>{name[date.end():]}", tuple(map(int, re.findall(r"[0-9]", date.group())))
    if fold := next(FOLD.finditer(name), None):
        return f"{name[:fold.start(1)]}<fold>{name[fold.end(1):]}", (int(fold.group(1)),)
    if NUMBERS_ONLY.fullmatch(name):
        numbers = _numbers(name)
        is_image_size = len(numbers) == 1 and numbers[0] >= 160 and numbers[0] % 32 == 0
        return (name, (1,)) if is_image_size else ("<number>", numbers)
    counted = LAST_NUMBER.fullmatch(name)
    if counted and _is_counter(counted.group(1), beside):
        return counted.group(1), _numbers(counted.group(2))
    return name, (1,)


def _last_of_each_series(paths: Sequence[Path]) -> list[Path]:
    """The runs left once each run that differs from a later one only in the number or date of one folder is left out."""
    for place in range(max(len(path.parts) for path in paths)):
        names: dict[tuple[str, ...], set[str]] = defaultdict(set)
        for path in paths:
            names[path.parts[:place]].update(path.parts[place:place + 1])
        last: dict[tuple, tuple[tuple[int, ...], Path]] = {}
        for path in paths:
            folders = path.parts
            name, numbers = _place_in_series(folders[place], names[folders[:place]]) if place < len(folders) else ("", ())
            series = (folders[:place], name, folders[place + 1:])
            last[series] = max(last.get(series, ((), path)), (numbers, path), key=lambda run: run[0])
        paths = [path for _, path in last.values()]
    return list(paths)


def _by_number(path: Path) -> list[str | int]:
    """A path to be sorted with the numbers in it as numbers, so that n200 comes after n80."""
    return [int(part) if part.isdigit() else part for part in re.split(r"([0-9]+)", str(path))]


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
    longest = max(left, key=lambda path: (path.stat().st_size, _by_number(path)))
    return RunChoice(longest, HIGHEST_NUMBER if len(left) == 1 else LARGEST_LOG, undated)
