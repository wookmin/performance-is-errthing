"""Print one evaluations.json record with the evidence that comparisons and diagnostic rules need (PRD §10.3).

Run it right after an evaluation, before the evaluation set or checkpoint changes: the hashes describe the files as
they are now. The record is printed to standard output and nothing is written into the project. No Python config is
read, imported, or executed; the evaluator version comes from the command line, the running Python's installed
package metadata, or a lockfile.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

from analyze_dataset import DatasetRefused, split_hash
from common import (
    ConfigError,
    contained_file,
    is_exact_version,
    load_json,
    release_version,
    relpath,
    schema_errors,
    sha256_file,
    sha256_lines,
    status_denied,
)
from diagnostic_evidence import check_evidence
from evaluations import EVALUATIONS_FILE, normalize
from metric_definitions import STANDARD_DEFINITIONS
from scan_project import find_package_version, version_conflict

CONDITION_NAME = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
SCALES = ("fraction", "percent")
FILE_MANAGER_FILES = {".DS_Store", "Thumbs.db", "desktop.ini"}
REFERENCE = "recorded by record_evaluation.py"


def _require_access(path: Path, flag: str) -> None:
    if status_denied(path):
        raise ConfigError(f"{flag} could not be read")


def _sha256(path: Path, flag: str) -> str:
    try:
        return sha256_file(path)
    except OSError as error:
        raise ConfigError(f"{flag} could not be read") from error


def _unlisted(error: OSError) -> None:
    raise ConfigError(f"--split-path: {Path(error.filename).name} could not be read") from error


def _is_file(path: Path) -> bool:
    _require_access(path, f"--split-path: {path.name}")
    return path.is_file()


def _files(path: Path) -> list[Path]:
    """Files under path, following linked directories; a directory already visited, such as a link back to a
    parent, is not entered again. Files that Finder and Explorer write when a folder is opened are not part of the set.
    Raises ConfigError when a part of it cannot be read, since a hash without it would describe another set."""
    if _is_file(path):
        return [path]
    files, visited = [], set()
    for directory, subdirectories, names in os.walk(path, onerror=_unlisted, followlinks=True):
        real = os.path.realpath(directory)
        if real in visited:
            subdirectories.clear()
            continue
        visited.add(real)
        files += [Path(directory) / name for name in names
                  if name not in FILE_MANAGER_FILES and _is_file(Path(directory) / name)]
    return sorted(files)


def directory_split_hash(paths: list[Path]) -> str:
    """Digest of an evaluation set given as files and directories: each file's bytes and its path as reached, relative
    to the deepest directory holding every given path. Linked directories are followed, but links are not resolved, so a
    file's class directory stays in its path; same-named directories stay apart, and moving the whole set does not change it. A file
    reached through more than one given path counts once."""
    given = [Path(os.path.abspath(p)) for p in paths]
    base = Path(os.path.commonpath([p.parent for p in given]))
    files = {f.relative_to(base).as_posix(): f for p in given for f in _files(p)}
    return sha256_lines(sorted(f"{name}\t{_sha256(f, f'--split-path: {f.name}')}" for name, f in files.items()))


def _metric(text: str, index: int, notes: list[str]) -> dict[str, Any]:
    where = f"--metric #{index}"
    metric_id, separator, rest = text.partition("=")
    if not separator:
        raise ConfigError(f"{where} is not METRIC_ID=VALUE[:SCALE]")
    raw_text, _, scale = rest.partition(":")
    try:
        raw = float(raw_text)
    except ValueError as error:
        raise ConfigError(f"{where} has a value that is not a number") from error
    if not math.isfinite(raw):
        raise ConfigError(f"{where} has a value that is not a finite number")
    if scale and scale not in SCALES:
        raise ConfigError(f"{where} has a scale other than fraction or percent")
    if metric_id.startswith("custom."):
        notes.append(f"{metric_id} needs a definition under metric_definitions in {EVALUATIONS_FILE}")
    elif metric_id in STANDARD_DEFINITIONS:
        _, problem = normalize(metric_id, raw, scale or None, STANDARD_DEFINITIONS[metric_id]["unit"])
        if problem:
            raise ConfigError(f"{where}: {problem}")
    else:
        raise ConfigError(f"{where} names a metric with no standard definition; use a custom. metric and define it "
                          f"in {EVALUATIONS_FILE}")
    entry: dict[str, Any] = {"metric_id": metric_id, "raw_value": raw}
    if scale:
        entry["raw_scale"] = scale
    return entry


def _condition_value(text: str) -> Any:
    if text in ("true", "false"):
        return text == "true"
    for cast in (int, float):
        try:
            value = cast(text)
        except ValueError:
            continue
        return value if math.isfinite(value) else text
    return text


def _conditions(items: list[str]) -> dict[str, Any]:
    conditions: dict[str, Any] = {}
    for index, text in enumerate(items, start=1):
        name, separator, value = text.partition("=")
        if not separator:
            raise ConfigError(f"--condition #{index} is not NAME=VALUE")
        if not CONDITION_NAME.match(name):
            raise ConfigError(f"--condition #{index} has a name that is not a valid condition name (a lowercase "
                              "letter, then lowercase letters, digits, or underscores)")
        if name in conditions:
            raise ConfigError(f"--condition #{index} repeats a condition name")
        conditions[name] = _condition_value(value)
    return conditions


def _evaluator(spec: str, root: Path, notes: list[str]) -> dict[str, Any]:
    package, separator, version = spec.partition("==")
    if separator:
        if not is_exact_version(version):
            raise ConfigError("--evaluator gives a version that is not an exact release (major.minor.patch; write 0.6 as "
                              "0.6.0)")
        return {"package": package, "version": version}
    try:
        installed = release_version(metadata.version(package))
    except (metadata.PackageNotFoundError, ValueError):
        installed = None
    if installed is not None:
        notes.append(f"evaluator version {installed} read from the package installed in the running Python")
        return {"package": package, "version": installed}
    found, path = find_package_version(root, package)
    if found["version"] and path is not None:
        notes.append(f"evaluator version {found['version']} read from the {found['version_source']} "
                     f"{relpath(path, root)}; give --evaluator PACKAGE==VERSION if the evaluation ran another version")
        return {"package": package, "version": found["version"]}
    conflict = version_conflict(root, package)
    notes.append("the evaluator version is unknown" + (f": {conflict}" if conflict else "") +
                 "; give --evaluator PACKAGE==VERSION. Comparisons and diagnostics that need the exact version will not "
                 "apply")
    return {"package": package, "version": None}


def _split(args: argparse.Namespace, root: Path, notes: list[str]) -> dict[str, str | None]:
    """The split hash and, for a YOLO dataset, which label files hold classes that its YAML does not name."""
    if args.data_yaml:
        try:
            found = split_hash(root, args.data_yaml, args.split)
            return {"split_hash": found.split_hash, "unnamed_classes": found.unnamed_classes}
        except DatasetRefused as error:
            raise ConfigError(f"--data-yaml: {error}") from error
    if not args.split_path:
        notes.append("no --split-path or --data-yaml was given, so split_hash is null; comparisons and diagnostics "
                     "that need it will not apply")
        return {"split_hash": None}
    for index, path in enumerate(args.split_path, start=1):
        _require_access(path, f"--split-path #{index}")
        if not path.exists():
            raise ConfigError(f"--split-path #{index} is not a file or directory")
        if not _files(path):
            raise ConfigError(f"--split-path #{index} holds no files")
    return {"split_hash": directory_split_hash(args.split_path)}


def _checkpoint(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    _require_access(path, "--checkpoint")
    if not path.is_file():
        raise ConfigError("--checkpoint is not a file")
    return {"name": path.name, "sha256": f"sha256:{_sha256(path, '--checkpoint')}"}


def _source(args: argparse.Namespace, root: Path) -> dict[str, Any]:
    if args.source is None:
        return {"kind": "USER_DECLARED", "reference": args.method or REFERENCE}
    _require_access(args.source, "--source")
    if not contained_file(args.source, root):
        raise ConfigError("--source must be a file inside the project")
    return {"kind": "FILE", "path": relpath(args.source, root)} | ({"method": args.method} if args.method else {})


def _evidence(path: Path | None, notes: list[str]) -> dict[str, Any]:
    if path is None:
        notes.append("no --evidence was given, so metric_relation can report a gap but not its cause")
        return {}
    _require_access(path, "--evidence")
    if not path.is_file():
        raise ConfigError("--evidence is not a file")
    try:
        content = load_json(path)
    except ValueError as error:
        raise ConfigError(f"--evidence: {error}") from error
    if not isinstance(content, dict):
        raise ConfigError("--evidence must hold a JSON object")
    return {"evidence": content}


def _step(args: argparse.Namespace) -> dict[str, Any] | None:
    if (args.step is None) != (args.step_unit is None):
        raise ConfigError("--step and --step-unit must be given together")
    return {"value": args.step, "unit": args.step_unit} if args.step is not None else None


def build_record(args: argparse.Namespace, notes: list[str]) -> dict[str, Any]:
    """The evaluation record for the parsed arguments. Raises ConfigError on invalid input."""
    root = args.project.resolve()
    metrics = [_metric(text, index, notes) for index, text in enumerate(args.metric, start=1)]
    record = {
        "evaluation_id": args.evaluation_id,
        "model": {"id": args.model_id, "version": args.model_version, "checkpoint": _checkpoint(args.checkpoint)},
        "task": args.task,
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": args.split,
        "dataset": {"id": args.dataset_id, **_split(args, root, notes), "subset": args.subset},
        "training_run": args.training_run,
        "step": _step(args),
        "evaluator": _evaluator(args.evaluator, root, notes),
        "conditions": _conditions(args.condition),
        "metrics": metrics,
        "source": _source(args, root),
        **_evidence(args.evidence, notes),
    }
    errors = schema_errors("evaluations.schema.json", {"version": 1, "evaluations": [record]})
    if errors:
        raise ConfigError("the record is invalid:\n  " + "\n  ".join(errors))
    check_evidence([record], "the record")
    return record


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=("Print one evaluations.json record, with its split hash, checkpoint hash, evaluator version, "
                     "and conditions. Run it right after the evaluation; nothing is written into the project."))
    parser.add_argument("--project", type=Path, default=Path.cwd(), help="project root (default: current directory)")
    parser.add_argument("--evaluation-id", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-version")
    parser.add_argument("--checkpoint", type=Path, help="checkpoint file; its name and sha256 are recorded")
    parser.add_argument("--task", required=True, help="detection, classification, or regression")
    parser.add_argument("--split", required=True, help="train, val, or test")
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--subset")
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--split-path", type=Path, action="append",
                       help="file or directory of the evaluation set; repeat for several (hashes paths and bytes)")
    split.add_argument("--data-yaml", type=Path,
                       help="YOLO dataset YAML inside the project; hashes --split as the report's val_split_hash does")
    parser.add_argument("--training-run")
    parser.add_argument("--step", type=int)
    parser.add_argument("--step-unit", help="epoch, iteration, or evaluation_index")
    parser.add_argument("--evaluator", required=True, help="PACKAGE or PACKAGE==EXACT_VERSION")
    parser.add_argument("--condition", action="append", default=[], help="NAME=VALUE; repeat for several")
    parser.add_argument("--metric", action="append", required=True, help="METRIC_ID=VALUE[:fraction|percent]")
    parser.add_argument("--source", type=Path, help="the evaluation output file inside the project")
    parser.add_argument("--method", help="how the values were taken from the source")
    parser.add_argument("--evidence", type=Path,
                        help="JSON file with per_class, confusion_matrix, ap_by_iou, or abs_error from this evaluation")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if status_denied(args.project):
        print("error: --project could not be read", file=sys.stderr)
        return 2
    if not args.project.is_dir():
        print("error: --project is not a directory", file=sys.stderr)
        return 2
    notes: list[str] = []
    try:
        record = build_record(args, notes)
    except ConfigError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    for note in [*notes, "the hashes describe the files as they are now; record them right after the evaluation"]:
        print(f"note: {note}", file=sys.stderr)
    print(json.dumps(record, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
