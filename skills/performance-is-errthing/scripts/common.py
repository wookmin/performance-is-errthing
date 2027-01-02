"""Shared constants, evidence constructors, and safe file helpers."""

from __future__ import annotations

import decimal
import hashlib
import inspect
import json
import math
import re
from collections.abc import Callable, Iterable, Sequence
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError as error:  # pragma: no cover - exercised only without dependencies
    raise SystemExit("performance-is-errthing requires PyYAML: pip install -r scripts/requirements.txt") from error

TOOL_NAME = "performance-is-errthing"
TOOL_VERSION = "0.13.0"
SCHEMA_VERSION = "0.14.0"
SIGNIFICANT_DIGITS = 12


def exact_decimal(value: float) -> Fraction:
    """A recorded number as the decimal it was written as: digits past the 12th significant one are float noise from
    arithmetic such as a change of units (100.5 × 0.1 gives 10.050000000000001)."""
    return Fraction(decimal.Decimal(f"{value:.{SIGNIFICANT_DIGITS}g}"))


def exceeds(first: float, second: float, threshold: float) -> bool:
    """Whether first − second is above threshold, computed on the decimals as written, so 0.1 − 0.01 equals 0.09."""
    return exact_decimal(first) - exact_decimal(second) > exact_decimal(threshold)


def exact_difference(first: float, second: float) -> float:
    """first − second computed on the decimals as written, so 0.46 − 0.45 is 0.01 in any unit."""
    return float(exact_decimal(first) - exact_decimal(second))


JSONSCHEMA_HINT = "performance-is-errthing requires jsonschema>=4.18: pip install -r scripts/requirements.txt"

SKILL_DIR = Path(__file__).resolve().parent.parent
SCHEMA_DIR = SKILL_DIR / "assets" / "schemas"

EXACT_VERSION_RE = re.compile(
    r"^[0-9]{1,18}\.[0-9]{1,18}\.[0-9]{1,18}(\.[0-9]+)*((a|b|rc)[0-9]+)?(\.post[0-9]+)?(\.dev[0-9]+)?"
    r"(\+[A-Za-z0-9]+(\.[A-Za-z0-9]+)*)?$"
)
MAX_YAML_NODES = 1_000_000
MAX_YAML_DEPTH = 100
MAX_YAML_BYTES = 1_000_000
MAX_LOG_LINE = 1_000_000
# PyYAML lets the errors of its value constructors through: `!!bool x` is a KeyError, `!!timestamp x` an AttributeError.
YAML_ERRORS = (yaml.YAMLError, ValueError, LookupError, AttributeError, TypeError, OverflowError, RecursionError)

SENSITIVE_NAMES = {
    "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519", "credentials", "credentials.json",
    "secrets.json", "secrets.yaml", "secrets.yml", "service-account.json",
}
SENSITIVE_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".keystore", ".jks"}


class ConfigError(Exception):
    """Raised when the user's inspector.yaml is invalid."""


def metric(
    metric_id: str,
    unit: str,
    value: Any,
    *,
    provenance: dict[str, Any],
    status: str = "MEASURED",
    comparability: str = "N/A",
    baseline: dict[str, Any] | None = None,
    gap_pp: float | None = None,
    gap_fps: float | None = None,
    reason: str | None = None,
    raw_value: Any = None,
    raw_scale: str | None = None,
) -> dict[str, Any]:
    """A metric entry. raw_value defaults to value; raw_scale is set only when the source's scale is documented."""
    return {
        "metric_id": metric_id,
        "value": value,
        "unit": unit,
        "status": status,
        "comparability": comparability,
        "provenance": provenance,
        "baseline": baseline,
        "gap_pp": gap_pp,
        "gap_fps": gap_fps,
        "uncertainty": None,
        "reason": reason,
        "raw_value": value if raw_value is None else raw_value,
        "raw_scale": raw_scale,
    }


def unknown(metric_id: str, unit: str, reason: str) -> dict[str, Any]:
    return {
        "metric_id": metric_id,
        "value": None,
        "unit": unit,
        "status": "UNKNOWN",
        "comparability": "N/A",
        "provenance": None,
        "baseline": None,
        "gap_pp": None,
        "gap_fps": None,
        "uncertainty": None,
        "reason": reason,
        "raw_value": None,
        "raw_scale": None,
    }


def relpath(path: Path, root: Path) -> str:
    """Return a project-relative POSIX path; paths outside the project are redacted to their name."""
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return f"<outside-project>/{Path(path).name}"


def sha256_lines(lines: Iterable[str]) -> str:
    """Digest of the lines. A file name that is not UTF-8, as Linux allows, is hashed like any other."""
    digest = hashlib.sha256()
    for line in lines:
        digest.update(line.encode("utf-8", "surrogatepass"))
        digest.update(b"\n")
    return f"sha256:{digest.hexdigest()}"


def sha256_file(path: Path) -> str:
    """Hex digest of a file's bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_within(path: Path, root: Path) -> bool:
    """True if the path resolves to a location inside root (symlinks are followed before checking)."""
    try:
        return Path(path).resolve().is_relative_to(Path(root).resolve())
    except (OSError, ValueError, RuntimeError):
        return False


VENV_METADATA_DIRS = {".venv"}


def _is_venv_metadata(parts: tuple[str, ...]) -> bool:
    return (
        len(parts) >= 3 and parts[0] in VENV_METADATA_DIRS
        and parts[-1] == "METADATA" and parts[-2].endswith(".dist-info") and "site-packages" in parts
    )


def is_sensitive(path: Path, root: Path) -> bool:
    """True if the path resolves to a hidden file, a file under a hidden directory of the project, or a file
    that commonly holds credentials. A project virtualenv's package METADATA is the only hidden-path exception."""
    try:
        parts = Path(path).resolve().relative_to(Path(root).resolve()).parts
    except (OSError, ValueError, RuntimeError):
        return True
    if not parts:
        return True
    name = parts[-1].lower()
    if name in SENSITIVE_NAMES or Path(name).suffix in SENSITIVE_SUFFIXES:
        return True
    return any(part.startswith(".") for part in parts) and not _is_venv_metadata(parts)


def contained_file(path: Path, root: Path) -> bool:
    """True if the path is an existing regular file that resolves inside root and is not a sensitive file."""
    try:
        return Path(path).is_file() and is_within(path, root) and not is_sensitive(path, root)
    except (OSError, ValueError):
        return False


def first_json_line(path: Path) -> Any:
    """What the first line of a log of JSON lines holds, or None when it is no JSON or cannot be read."""
    try:
        with path.open(encoding="utf-8", errors="replace") as handle:
            return json.loads(handle.readline(MAX_LOG_LINE))
    except (OSError, ValueError, RecursionError):
        return None


def listed(names: Sequence[str], most: int = 3) -> str:
    """The first names, and how many more there are."""
    return ", ".join(names[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")


def status_denied(path: Path) -> bool:
    """True if there is no permission to see what is at the path, which must not be taken for nothing being there."""
    try:
        path.stat()
    except PermissionError:
        return True
    except (OSError, ValueError):
        return False
    return False


def is_readable(path: Path) -> bool:
    """True if the file can be opened."""
    try:
        with path.open("rb"):
            return True
    except OSError:
        return False


def configuration_file(root: Path, relative: str) -> Path | None:
    """The path of a configuration file of the project, or None if there is none. Raises ConfigError when it cannot be
    read, so that a file the user wrote is never taken for a missing one."""
    path = root / relative
    try:
        path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    except OSError as error:
        raise ConfigError(f"{relative} could not be read") from error
    if not contained_file(path, root):
        raise ConfigError(f"{relative} resolves outside the project or to a protected file; it was not read")
    return path


def read_text(path: Path, keep_mark: bool = False) -> str:
    """Read UTF-8 text (undecodable bytes replaced, a byte order mark stripped unless kept). Raises ValueError on I/O
    errors."""
    try:
        return Path(path).read_text(encoding="utf-8" if keep_mark else "utf-8-sig", errors="replace")
    except OSError as error:
        raise ValueError(f"{Path(path).name} could not be read") from error


def load_yaml(path: Path) -> Any:
    """Parse a YAML file safely. Raises ValueError on unreadable, oversize, or malformed content."""
    try:
        size = path.stat().st_size
    except OSError as error:
        raise ValueError(f"{path.name} could not be read") from error
    if size > MAX_YAML_BYTES:
        raise ValueError(f"{path.name} is larger than {MAX_YAML_BYTES} bytes")
    text = read_text(path)
    try:
        content = yaml.safe_load(text)
    except YAML_ERRORS as error:
        raise ValueError(f"{path.name} is not valid YAML") from error
    _check_structure(path.name, content)
    return content


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-finite number {name}")


def load_json(path: Path) -> Any:
    """Parse a JSON file under the same size and nesting limits as YAML input. NaN, Infinity, and numbers that
    overflow to them, such as 1e999, are refused.
    Raises ValueError on unreadable, oversize, or malformed content without echoing the content."""
    try:
        size = path.stat().st_size
    except OSError as error:
        raise ValueError(f"{path.name} could not be read") from error
    if size > MAX_YAML_BYTES:
        raise ValueError(f"{path.name} is larger than {MAX_YAML_BYTES} bytes")
    text = read_text(path)
    try:
        content = json.loads(text, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as error:
        raise ValueError(f"{path.name} is not valid JSON") from error
    _check_structure(path.name, content)
    return content


def _is_finite(number: float) -> bool:
    try:
        return math.isfinite(number)
    except OverflowError:
        return False


def _children(node: Any) -> list[Any]:
    return list(node.values()) if isinstance(node, dict) else node


def _check_structure(name: str, content: Any) -> None:
    """Reject self-referencing aliases, and content that expands beyond MAX_YAML_NODES values or MAX_YAML_DEPTH levels."""
    sizes: dict[int, int] = {}
    depths: dict[int, int] = {}
    active: set[int] = set()
    stack: list[tuple[Any, bool]] = [(content, False)]
    while stack:
        node, leaving = stack.pop()
        if isinstance(node, (int, float)) and not _is_finite(node):
            raise ValueError(f"{name} contains a non-finite number")
        if not isinstance(node, (dict, list)) or id(node) in sizes:
            continue
        if leaving:
            active.discard(id(node))
            children = _children(node)
            sizes[id(node)] = 1 + sum(sizes.get(id(c), 1) for c in children)
            depths[id(node)] = 1 + max((depths.get(id(c), 0) for c in children), default=0)
            if sizes[id(node)] > MAX_YAML_NODES:
                raise ValueError(f"{name} expands to more than {MAX_YAML_NODES} values")
            if depths[id(node)] > MAX_YAML_DEPTH:
                raise ValueError(f"{name} is nested more than {MAX_YAML_DEPTH} levels deep")
            continue
        if id(node) in active:
            raise ValueError(f"{name} contains a recursive YAML alias")
        active.add(id(node))
        stack.append((node, True))
        stack.extend((child, False) for child in _children(node))


def is_exact_version(version: str | None) -> bool:
    return version is not None and EXACT_VERSION_RE.match(version) is not None


def release_version(version: str | None) -> str | None:
    """A version from a package's own files, which is exact however few numbers it has, written with the three that every
    recorded version has (0.6.dev1 as 0.6.0.dev1, the same to PEP 440), or None when it is a range or no version."""
    text = version or ""
    if short := re.match(r"\d+(\.\d+)?(?!\.?\d)", text):
        text = short[0] + ".0" * (2 - short[0].count(".")) + text[short.end():]
    return text if is_exact_version(text) else None


def version_key(version: str) -> tuple[tuple[str, ...], str, str]:
    """A version as PEP 440 compares it, where 8.4.0 and 8.4.0.0 are one: release, suffix, and build (+cu118)."""
    public, _, build = version.partition("+")
    release = public[:len(public) - len(public.lstrip("0123456789."))].rstrip(".")
    numbers = re.sub(r"(\.0+)+$", "", release).split(".")
    return tuple(number.lstrip("0") for number in numbers), public[len(release):], build.lower()


def evaluator_key(package: str, version: str | None) -> tuple[str, tuple[Any, ...] | None]:
    """An evaluator to compare with others, however its version is written; the version is None when it is unknown."""
    return package, None if version is None else version_key(version)


@lru_cache(maxsize=1)
def schema_registry() -> Any:
    from referencing import Registry, Resource

    schemas = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(SCHEMA_DIR.glob("*.schema.json"))]
    return Registry().with_resources((s["$id"], Resource.from_contents(s)) for s in schemas)


def schema_errors(schema_file: str, instance: Any) -> list[str]:
    try:
        import referencing  # noqa: F401  # shipped with jsonschema 4.18+
        from jsonschema import Draft202012Validator, FormatChecker
    except ImportError as error:
        raise SystemExit(JSONSCHEMA_HINT) from error
    if "registry" not in inspect.signature(Draft202012Validator).parameters:
        raise SystemExit(JSONSCHEMA_HINT)

    schema = json.loads((SCHEMA_DIR / schema_file).read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema, registry=schema_registry(), format_checker=FormatChecker())
    messages = (
        f"{'/'.join(str(p) for p in error.absolute_path) or '<root>'}: {_describe_error(error)}"
        for error in sorted(validator.iter_errors(instance), key=lambda e: list(map(str, e.absolute_path)))
    )
    return list(dict.fromkeys(messages))


def _describe_error(error: Any) -> str:
    """Describe a validation error from the schema side only, so input values are never echoed."""
    keyword, expected = error.validator, error.validator_value
    described = next((cause.schema["description"] for cause in (error, *error.context)
                      if {"pattern", "description"} <= cause.schema.keys()), None)
    hint = f": {described}" if described else ""
    if keyword == "required":
        missing = [name for name in expected if isinstance(error.instance, dict) and name not in error.instance]
        return f"missing required properties: {', '.join(missing)}"
    if keyword in {"type", "enum", "const", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
                   "minLength", "maxLength", "minItems", "maxItems", "format"}:
        return f"must satisfy {keyword} {json.dumps(expected)}{hint}"
    if keyword == "additionalProperties":
        return "contains properties that are not allowed here"
    if keyword == "dependentRequired":
        return "; ".join(f"{name} requires {', '.join(needed)}" for name, needed in expected.items()
                         if name in error.instance and any(n not in error.instance for n in needed))
    return f"fails the '{keyword}' constraint{hint}"


def within(first: float, second: float, limit: float) -> bool:
    """Whether two values differ by at most limit, computed on the decimals as written, so a change of unit does not
    change the answer."""
    return abs(exact_decimal(first) - exact_decimal(second)) <= exact_decimal(limit)


def decimals(value: float, digits: int) -> str:
    """A value with this many decimals, or 2 significant digits when those would show it as zero."""
    text = f"{value:.{digits}f}"
    return f"{value:.2g}" if value and not float(text) else text


def fixed(value: float, digits: int) -> str:
    """A value with this many decimals."""
    return f"{value:.{digits}f}"


def significant(value: float, digits: int) -> str:
    """A value with this many significant digits, and never fewer than 6."""
    return f"{value:.{max(digits, 6)}g}"


def agreeing(verdict: Callable[..., Any], numbers: Sequence[float], digits: Sequence[int],
             show: Callable[[float, int], str] = decimals) -> list[str]:
    """The numbers as text, each with at least its digits, and with more of them while the numbers as shown would give
    another verdict than the numbers themselves: +0.642 is not shown as 0.6 beyond a limit of 0.64."""
    actual = verdict(*map(exact_decimal, numbers))
    texts: list[str] = []
    for least in range(min(digits), 2 * SIGNIFICANT_DIGITS):
        texts = [show(number, max(least, own)) for number, own in zip(numbers, digits)]
        if verdict(*map(Fraction, texts)) == actual:
            break
    return texts


def beyond(value: Any, limit: Any) -> tuple[bool, bool]:
    """Whether a size is above the limit, and above 0, as a verdict for agreeing."""
    return bool(value > limit), bool(value > 0)


def settled(value: float, limit: float) -> tuple[float, float]:
    """A signed difference and the limit it was judged by, as the report records them: 4 decimals, and more while the
    recorded ones would put the difference on the other side of the limit or at 0."""
    size, bound = agreeing(beyond, (abs(value), limit), (4, 4), fixed)
    return math.copysign(float(size), value) if float(size) else 0.0, float(bound)


def pp(value: float) -> str:
    """A [0, 1] difference in percentage points."""
    return f"{decimals(100 * value, 1)}pp"


def percents(verdict: Callable[..., Any], *values: float) -> list[str]:
    """Values in [0, 1] as percentages, without the sign, whose text gives the verdict that the values give."""
    return agreeing(verdict, [100 * value for value in values], [1] * len(values), fixed)


def pp_against(limit: float, *values: float) -> list[str]:
    """[0, 1] differences and then the limit they are judged by, in percentage points that tell them apart."""
    numbers = [100 * number for number in (limit, *values)]
    shown, *others = agreeing(lambda bound, *rest: [value > bound for value in rest], numbers, [1] * len(numbers))
    return [f"{text}pp" for text in (*others, shown)]


def observation(id_: str, severity: str, fact: str, causes: list[str], verification: str,
                evidence: list[str]) -> dict[str, Any]:
    return {
        "id": id_, "severity": severity, "fact": fact,
        "possible_causes": causes, "verification": verification, "evidence": evidence,
    }


def early_best_note(conditions: dict[str, Any]) -> str | None:
    """MET whose best value was not reached again after the first window (real-cases.md, section 9)."""
    near, window = conditions.get("last_near_best_epoch"), conditions.get("window")
    if near is None or window is None or near > window:
        return None
    return (f"no epoch after epoch {near} came within {pp(conditions['delta'])} of the best value, and epoch {near} is "
            f"within the first {window} epochs, so MET only says that value was not reached again; the metric can "
            f"still be rising below it")

