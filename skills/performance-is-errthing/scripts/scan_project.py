"""Locate the dataset definition, the training run, the user config, and declared package versions.

Reads files only. Never imports project code, loads checkpoints, follows paths that resolve outside the
project root, or enters hidden directories (except a project-local virtualenv's package METADATA).
"""

from __future__ import annotations

import codecs
import json
import math
import os
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any

from common import (
    ConfigError,
    configuration_file,
    contained_file,
    is_exact_version,
    is_readable,
    is_sensitive,
    is_within,
    listed,
    load_yaml,
    read_text,
    release_version,
    relpath,
    schema_errors,
    status_denied,
    version_key,
)
from run_choice import choose_run, is_results_txt, is_ultralytics_log, without_copies
from run_records import args_file
from seed_noise import ratio_sd_problem, stated_runs

PRUNED_DIRS = {"node_modules", "__pycache__", "venv", "env", "site-packages", "images", "labels", "weights"}
MAX_CANDIDATE_YAML_BYTES = 64_000
DATASET_YAML_NAMES = {"data.yaml", "dataset.yaml"}

ARGS_ALLOWLIST = (
    "task", "mode", "model", "data", "epochs", "batch", "imgsz", "device", "seed", "optimizer",
    "lr0", "lrf", "momentum", "weight_decay", "warmup_epochs", "patience", "pretrained", "amp",
    "time", "mosaic", "close_mosaic", "fraction", "split", "classes", "single_cls",
)
PATH_ARGS = {"model", "data"}
LOCKFILES = ("uv.lock", "poetry.lock")
MOSAIC_RECOVERY_EPOCHS = 10
VENV_DIRS = (".venv", "venv", "env")
SITE_PACKAGES = ("lib/python*/site-packages", "Lib/site-packages")


@dataclass(frozen=True)
class TrainingRun:
    results_csv: Path
    args_yaml: Path | None
    args: dict[str, Any]
    data_path: Path | None
    data_denied: bool = False
    args_problem: str | None = None
    data_place: tuple[str, ...] = ()  # the folder and the file name of the dataset YAML that args.yaml names


@dataclass(frozen=True)
class ProjectScan:
    root: Path
    data_yaml: Path | None
    data_yaml_reason: str | None
    run: TrainingRun | None
    config: dict[str, Any]
    config_path: Path | None
    evaluator: dict[str, Any]
    torch_version: dict[str, Any]
    data_linked: bool = False
    data_alike: bool = False  # the dataset YAML is not where args.yaml says, but has the folder and the file name given there
    version_files: tuple[Path, ...] = ()
    evaluator_conflict: str | None = None  # why the evaluator's version is unknown although files name some
    torch_conflict: str | None = None
    run_count: int = 0
    results_txt: Path | None = None  # a log of an older YOLOv5 or of YOLOv7, which is not read
    record: dict[str, Any] | None = None  # what training_runs records for the run


def _is_link(directory: Path) -> bool:
    """True for a symlink and for a Windows junction, which Path.is_symlink does not tell. The parent is a resolved path."""
    return directory.resolve() != directory


def walk_project(
    root: Path, on_unreadable: Callable[[Path], None] = lambda _: None
) -> Iterator[tuple[Path, list[str], list[str]]]:
    """Directories under root at any depth, skipping links and hidden and pruned ones, each with its contained files and with
    the files whose status is denied, so that one file a sandbox blocks does not hide the others. on_unreadable is given
    each directory that would be searched and cannot be read."""
    pending = [root.resolve()]
    while pending:
        current = pending.pop()
        listing = next(os.walk(current, onerror=lambda error: on_unreadable(Path(error.filename))), None)
        if listing is None:
            continue
        _, dirs, files = listing
        if (dirs or files) and not os.access(current, os.X_OK):
            on_unreadable(current)
            continue
        pending += [current / d for d in sorted(dirs, reverse=True)
                    if not d.startswith(".") and d not in PRUNED_DIRS and not _is_link(current / d)]
        contained = {f for f in files if contained_file(current / f, root)}
        denied = [f for f in files if f not in contained and status_denied(current / f)]
        yield current, sorted(contained), sorted(denied)


def _sanitize_args(raw: dict[str, Any]) -> dict[str, Any]:
    """The settings a report may show. Of a path only the last name is kept, read as Windows does, which knows both separators,
    since its folders can hold a user's name."""
    args = {}
    for key in ARGS_ALLOWLIST:
        if key not in raw or raw[key] is None:
            continue
        value = raw[key]
        args[key] = PureWindowsPath(str(value)).name if key in PATH_ARGS else value
    return args


def _path_inside(root: Path, value: Any) -> Path | None:
    """The path a project file names, relative to root, or None if it leads out of the project or to a sensitive file."""
    if not isinstance(value, str) or not value:
        return None
    try:
        path = (root / value).resolve()
    except (OSError, ValueError, RuntimeError):
        return None
    return path if is_within(path, root) and not is_sensitive(path, root) else None


def _read_args(args_yaml: Path, root: Path) -> tuple[dict[str, Any], str | None]:
    """The content of an args.yaml, and the reason when there is one that could not be read."""
    if not contained_file(args_yaml, root):
        return {}, f"{args_yaml.name} could not be read" if status_denied(args_yaml) else None
    try:
        loaded = load_yaml(args_yaml)
    except ValueError as error:
        return {}, str(error)
    return (loaded if isinstance(loaded, dict) else {}), None


def _named_data(root: Path, results_csv: Path, value: Any) -> Path | None:
    """The dataset YAML an args.yaml names. A relative path counts from where training was started: the project, or else the
    one folder above the run that holds such a file."""
    named = _path_inside(root, value)
    if named is None or os.path.lexists(named) or status_denied(named) or os.path.isabs(value):
        return named
    above = (folder for folder in results_csv.parents if folder != root and is_within(folder, root))
    held = {path for folder in above if (path := _path_inside(root, str(folder / value))) and contained_file(path, root)}
    return held.pop() if len(held) == 1 else named


def _load_run(root: Path, results_csv: Path) -> TrainingRun:
    args_yaml = args_file(results_csv)
    raw, problem = _read_args(args_yaml, root)
    data = _named_data(root, results_csv, raw.get("data"))
    return TrainingRun(
        results_csv=results_csv,
        args_yaml=args_yaml if contained_file(args_yaml, root) else None,
        args=_sanitize_args(raw),
        data_path=data if data and contained_file(data, root) else None,
        data_denied=data is not None and status_denied(data),
        args_problem=problem,
        data_place=PureWindowsPath(str(raw.get("data") or "")).parts[-2:],
    )


def _is_dataset_yaml(path: Path) -> bool | None:
    """True if the file looks like an Ultralytics dataset definition, None if it cannot be parsed."""
    try:
        if path.stat().st_size > MAX_CANDIDATE_YAML_BYTES:
            return False
        content = load_yaml(path)
    except (OSError, ValueError):
        return None
    return (isinstance(content, dict) and "train" in content and not content.keys().isdisjoint({"val", "validation"})
            and not content.keys().isdisjoint({"names", "nc"}))


ULTRALYTICS_TASKS = ("detect", "segment", "pose", "obb", "classify", "semantic", "depth")
BOX_TASKS = ("detect", "segment", "pose", "obb")
OTHER_TASK = "other"
BOX_TASK_RUN = "a run with box metrics (task detect, segment, pose or obb)"
CLASSIFY_REASON = "the run's task is classify (args.yaml)"
CLASSIFY_INPUT = f"{BOX_TASK_RUN}; a classification run's accuracy is read from evaluations.json records"
CLASSIFY_DATA_INPUT = (f"{BOX_TASK_RUN} selected for analysis, with its dataset YAML; datasets of class directories "
                       "are not profiled")
BOX_TASK_DATA_INPUT = f"{BOX_TASK_RUN} selected for analysis, with its dataset YAML"


def task_of_args(args: dict[str, Any]) -> str | None:
    """The task an args.yaml names, OTHER_TASK for one Ultralytics does not define (never repeated, as args.yaml is not
    trusted), or None for none."""
    task = args.get("task")
    if task is None:
        return None
    return task if task in ULTRALYTICS_TASKS else OTHER_TASK


def run_task(run: TrainingRun | None) -> str | None:
    """The task the run's args.yaml names (task_of_args), or None without a run."""
    return task_of_args(run.args) if run is not None else None


def task_refusal(task: str | None) -> str | None:
    """Why a run of this task has no box metrics to read, or None for a box task or a run that names none."""
    if task is None or task in BOX_TASKS:
        return None
    if task == OTHER_TASK:
        return "the run's task in args.yaml is not one Ultralytics defines"
    return f"the run's task is {task} (args.yaml)"


def task_inputs(task: str | None) -> tuple[str, str] | None:
    """What the box metrics and the data profile need instead, for a run whose task has no box metrics."""
    if task_refusal(task) is None:
        return None
    return (CLASSIFY_INPUT, CLASSIFY_DATA_INPUT) if task == "classify" else (BOX_TASK_RUN, BOX_TASK_DATA_INPUT)


def _unread_data_yaml(run: TrainingRun | None, yaml_files: list[Path], denied: list[str]) -> str | None:
    """The name of a file that may not be read and has the name of the run's dataset YAML or a usual one, so that a
    dataset found elsewhere is not the only one."""
    names = {*DATASET_YAML_NAMES, run.args.get("data") if run else None}
    closed = [*denied, *(path.name for path in yaml_files if path.name in names and not is_readable(path))]
    return next((name for name in closed if name in names), None)


def _is_alike(run: TrainingRun | None, data_yaml: Path) -> bool:
    """Whether a dataset YAML has the folder and the file name of the one that the run's args.yaml names."""
    return run is not None and data_yaml.parts[-2:] == run.data_place


def _choose_data_yaml(
    root: Path, run: TrainingRun | None, yaml_files: list[Path], denied: list[str]
) -> tuple[Path | None, str | None]:
    task = run_task(run)
    if task == "classify":
        return None, (f"{CLASSIFY_REASON}: its data is a folder of class directories, and the profile reads only "
                      "datasets of runs with box labels")
    refusal = task_refusal(task)
    if refusal:
        return None, f"{refusal}: the profile reads only datasets of runs with box labels (task detect, segment, pose or obb)"
    if run is not None and run.data_path is not None:
        return run.data_path, None
    unread = run.args["data"] if run is not None and run.data_denied else _unread_data_yaml(run, yaml_files, denied)
    if unread:
        return None, f"{unread} could not be read"
    candidates, corrupted = [], []
    for path in yaml_files:
        verdict = _is_dataset_yaml(path)
        if verdict:
            candidates.append(path)
        elif verdict is None and path.name in DATASET_YAML_NAMES:
            corrupted.append(path)
    alike = [path for path in candidates if _is_alike(run, path)]
    for found in (candidates, alike):
        if len(found) == 1:
            return found[0], None
    if candidates:
        what_to_do = ("the run's args.yaml leads to none of them; to profile the one that the run used, set data in that args.yaml to "
                      "its path from the project" if run is not None and run.args_yaml else
                      "which to profile is not known; to profile one, give the folder that its paths count from as --project")
        return None, (f"{len(candidates)} candidate dataset YAML files found "
                      f"({listed([relpath(path, root) for path in candidates])}), and {what_to_do}")
    if corrupted:
        return None, f"{corrupted[0].name} could not be parsed"
    return None, "no dataset YAML with train, val and names (or nc) keys found"


def load_config(root: Path) -> tuple[dict[str, Any], Path | None]:
    path = configuration_file(root, "inspector.yaml")
    if path is None:
        return {"version": 1}, None
    try:
        config = load_yaml(path)
    except ValueError as error:
        raise ConfigError(f"inspector.yaml: {error}") from error
    errors = schema_errors("inspector-config.schema.json", config)
    if errors:
        raise ConfigError("inspector.yaml is invalid:\n  " + "\n  ".join(errors))
    _check_session_pattern(config.get("leakage", {}).get("session_pattern"))
    _check_seed_sds(config.get("baselines", []))
    return config, path


def _check_seed_sds(baselines: list[dict[str, Any]]) -> None:
    for index, baseline in enumerate(baselines):
        if "seed_sd" in baseline and (problem := ratio_sd_problem(baseline["seed_sd"], stated_runs(baseline))):
            raise ConfigError(f"inspector.yaml: baselines/{index}/seed_sd is {problem}")


def _check_session_pattern(pattern: str | None) -> None:
    if pattern is None:
        return
    try:
        compiled = re.compile(pattern)
    except re.error as error:
        raise ConfigError(f"inspector.yaml: leakage.session_pattern is not a valid regular expression ({error})") from error
    if compiled.groups < 1:
        raise ConfigError("inspector.yaml: leakage.session_pattern needs a capture group for the session ID")


LOCK_TABLE = re.compile(r"^[ \t]*\[\[[ \t]*package[ \t]*\]\]", re.MULTILINE)
NEXT_TABLE = re.compile(r"^[ \t]*\[", re.MULTILINE)
LOCK_KEY = re.compile(r"""^[ \t]*(name|version)[ \t]*=[ \t]*(?:"([^"\n]*)"|'([^'\n]*)')""", re.MULTILINE)


def _versions_in_lockfile(text: str, package: str) -> set[str]:
    """The versions that the [[package]] tables of a TOML lock file give a package, whatever the order of their keys and the
    comments between them. "" stands for a table without one. Python 3.10 has no TOML reader."""
    found = set()
    for table in LOCK_TABLE.split(text)[1:]:
        keys = {key: double or single for key, double, single in LOCK_KEY.findall(NEXT_TABLE.split(table, maxsplit=1)[0])}
        if _normalized(keys.get("name", "")) == _normalized(package):
            found.add(keys.get("version", ""))
    return found


def _normalized(package: str) -> str:
    return re.sub(r"[-_.]+", "-", package).lower()


def _versions_in_pipfile_lock(text: str, package: str) -> set[str]:
    try:
        lock = json.loads(text)
    except json.JSONDecodeError:
        return set()
    sections = [lock.get(name) for name in ("default", "develop")] if isinstance(lock, dict) else []
    entries = [section.get(package) for section in sections if isinstance(section, dict)]
    specs = [entry.get("version") for entry in entries if isinstance(entry, dict)]
    return {spec[2:] for spec in specs if isinstance(spec, str) and spec.startswith("==")}


def _requirement_lines(text: str, package: str) -> list[tuple[str, bool]]:
    """For each requirement line for a package, the exact version it pins ("" for none) and whether it has an environment
    marker."""
    pattern = rf"^\s*{re.escape(package)}(?![\w.-])\s*(?:\[[^\]]*\])?\s*\(?\s*(?:==\s*([^\s;#)]+))?[^;#]*(;)?"
    lines = [match.groups() for line in text.splitlines() if (match := re.match(pattern, line, flags=re.IGNORECASE))]
    return [(release_version(pin) or "", bool(marker)) for pin, marker in lines]


def _read_or_empty(path: Path) -> str:
    try:
        return read_text(path)
    except ValueError:
        return ""


def _requirements_text(path: Path) -> str:
    """A requirements file as pip reads it: pip freeze > requirements.txt in Windows PowerShell 5 writes UTF-16."""
    try:
        content = path.read_bytes()
    except OSError:
        return ""
    if content.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return content.decode("utf-16", errors="replace")
    return _read_or_empty(path)


def _build_key(version: str, any_build: bool) -> tuple[Any, ...]:
    """A version to compare with others; any_build takes the builds of one version (+cu118, +cpu) as that version."""
    return version_key(version)[:2] if any_build else version_key(version)


def _one_version(found: list[tuple[str, Path]], any_build: bool) -> tuple[str, Path] | None:
    """The version when every place found names the same one: with several, which was installed is not known."""
    if not found or not all(is_exact_version(version) for version, _ in found):
        return None
    if len({_build_key(version, any_build) for version, _ in found}) > 1:
        return None
    version, path = found[0]
    return (version if len({version_key(v) for v, _ in found}) == 1 else version.partition("+")[0]), path


def _locked_versions(root: Path, package: str) -> list[tuple[str, Path]]:
    """What the lock files and the pinning requirement files name. Which of them the environment was installed from is
    not known, so neither the kind of file, its name, nor the order of its lines chooses between versions."""
    readers = (*((name, _versions_in_lockfile) for name in LOCKFILES), ("Pipfile.lock", _versions_in_pipfile_lock))
    paths = [(root / name, reader) for name, reader in readers if contained_file(root / name, root)]
    locked = [(release_version(version) or version, path) for path, reader in paths
              for version in sorted(reader(_read_or_empty(path), package))]
    return [*locked, *_pinned_in_requirements(root, package, bool(locked))]


def _pinned_in_requirements(root: Path, package: str, locked: bool) -> list[tuple[str, Path]]:
    """The versions the requirement files pin, read as one file; none when no line pins one. Beside conditional lines, a
    line without a version may be the one that applied where the run was trained: it is "" unless a lock file names the
    version it was resolved to."""
    lines = [(pin, marker, path) for path in sorted(root.glob("requirements*.txt")) if contained_file(path, root)
             for pin, marker in _requirement_lines(_requirements_text(path), package)]
    if not any(pin for pin, _, _ in lines):
        return []
    open_lines = not locked and any(marker for _, marker, _ in lines)
    return [(pin, path) for pin, _, path in lines if pin or open_lines]


def _installed_versions(root: Path, package: str) -> list[tuple[str, Path]]:
    found = []
    for directory in (f"{venv}/{packages}" for venv in VENV_DIRS for packages in SITE_PACKAGES):
        for meta in sorted(root.glob(f"{directory}/{package}-*.dist-info/METADATA")):
            text = _read_or_empty(meta) if contained_file(meta, root) else ""
            match = re.search(r"^Version:\s*(\S+)", text, flags=re.MULTILINE)
            if match:
                found.append((release_version(match.group(1)) or match.group(1), meta))
    return found


def _allowed_by(locked: list[tuple[str, Path]], version: str, any_build: bool) -> bool:
    """Whether a lock file names an installed version. One without a build label allows every build, as pip does."""
    named = {_build_key(entry, any_build) for entry, _ in locked}
    return _build_key(version, any_build) in named or _build_key(version.partition("+")[0], any_build) in named


def find_package_version(root: Path, package: str, any_build: bool = False) -> tuple[dict[str, Any], Path | None]:
    """Return the evaluator record for a package and the file the version was read from. Lock files say what was to be
    installed and a virtualenv what is, so a virtualenv settles which of several locked versions, or which build of one, it
    was. When any virtualenv holds a version that no lock file names, which of them was used is unknown."""
    unknown_version = {"package": package, "version": None, "version_source": "UNKNOWN"}
    locked, installed = _locked_versions(root, package), _installed_versions(root, package)
    if locked and installed and all(is_exact_version(version) for version, _ in locked):
        if not all(_allowed_by(locked, version, any_build) for version, _ in installed):
            return unknown_version, None
        locked = [*locked, *installed]
    for source, found in (("lockfile", locked), ("package_metadata", installed)):
        if one := _one_version(found, any_build):
            version, path = one
            return {"package": package, "version": version, "version_source": source}, path
    return unknown_version, None


def version_conflict(root: Path, package: str) -> str | None:
    """Which files name which versions, when files name some and the package's version is still unknown."""
    if find_package_version(root, package)[1] is not None:
        return None
    named: dict[Path, set[str]] = {}
    for version, path in (*_locked_versions(root, package), *_installed_versions(root, package)):
        named.setdefault(path, set()).add(version if is_exact_version(version) else "no exact version")
    listed = "; ".join(f"{relpath(path, root)}: {', '.join(sorted(versions))}" for path, versions in named.items())
    return f"the project's files do not name one {package} version ({listed})" if named else None


def resolve_package_version(root: Path, package: str) -> dict[str, Any]:
    return find_package_version(root, package)[0]


COCO_CHOSEN = "the COCO dataset named under coco in inspector.yaml is profiled instead of a YOLO dataset YAML"


def scan_project(root: Path, results_csv: Path | None = None, read_data_yaml: bool = True) -> ProjectScan:
    """The project's YOLO run: the given results.csv, or else the one choose_run takes. Without
    read_data_yaml no dataset YAML is opened."""
    root = Path(root).resolve()
    config, config_path = load_config(root)

    results, yaml_files, all_denied, older_logs = [], [], [], []
    for directory, files, denied in walk_project(root):
        all_denied += denied
        if "results.csv" in files and is_ultralytics_log(directory / "results.csv"):
            results.append(directory / "results.csv")
        if "results.txt" in files and is_results_txt(directory / "results.txt"):
            older_logs.append(directory / "results.txt")
        yaml_files += [directory / f for f in files if f.endswith((".yaml", ".yml")) and f != "args.yaml"]
    yaml_files = [p for p in yaml_files if p.name != "inspector.yaml"]
    results = without_copies(results)

    choice = None if results_csv else choose_run(results)
    chosen = choice.path if choice else results_csv
    run = _load_run(root, chosen) if chosen else None
    data_yaml, reason = _choose_data_yaml(root, run, yaml_files, all_denied) if read_data_yaml else (None, COCO_CHOSEN)

    evaluator, evaluator_file = find_package_version(root, "ultralytics")
    torch_version, torch_file = find_package_version(root, "torch", any_build=True)
    linked = run is not None and run.data_path is not None and data_yaml == run.data_path
    return ProjectScan(
        root=root,
        data_yaml=data_yaml,
        data_yaml_reason=reason,
        run=run,
        config=config,
        config_path=config_path,
        evaluator=evaluator,
        torch_version=torch_version,
        data_linked=linked,
        data_alike=data_yaml is not None and not linked and _is_alike(run, data_yaml),
        evaluator_conflict=version_conflict(root, "ultralytics") if evaluator_file is None else None,
        torch_conflict=version_conflict(root, "torch") if torch_file is None else None,
        version_files=tuple(dict.fromkeys(p for p in (evaluator_file, torch_file) if p)),
        run_count=len(results),
        results_txt=next(iter(older_logs), None),
    )


def schedule_end_effects(args: dict[str, Any], last_epoch: int, window: int) -> list[str]:
    """What can change in the last window epochs of an Ultralytics schedule that ran to last_epoch, by args.yaml: the
    learning rate falls (lrf below 1) and mosaic augmentation stops (for the last close_mosaic epochs). Accuracy drops
    when mosaic stops and was still recovering 10 epochs later in recorded runs, so a window that starts within those
    epochs can hold the recovery. A setting args.yaml does not give leaves its effect possible; a run that stopped
    before its last epoch has none, unless time (0 is off) sets its length."""
    def number(name: str, default: float) -> float:
        value = args.get(name)
        return value if isinstance(value, (int, float)) and not isinstance(value, bool) else default

    epochs = number("epochs", math.inf)
    if not args.get("time") and last_epoch < epochs < math.inf:
        return []
    close_mosaic = number("close_mosaic", 10)
    closes = 0 < close_mosaic < epochs and close_mosaic - window < MOSAIC_RECOVERY_EPOCHS
    return [name for name, possible in (("learning_rate", number("lrf", 0.01) < 1),
                                        ("mosaic", number("mosaic", 1.0) > 0 and closes)) if possible]


def starts_from_weights(args: dict[str, Any]) -> bool | None:
    """Whether an Ultralytics run loaded weights before training, or None when args.yaml does not settle it."""
    model, pretrained = str(args.get("model") or "").lower(), args.get("pretrained")
    if isinstance(pretrained, str) and pretrained.lower() not in {"true", "false"}:
        return True
    if model.endswith(".pt"):
        return None if pretrained is False else True
    if model.endswith((".yaml", ".yml")):
        return False
    return None
