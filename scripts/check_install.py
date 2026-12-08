"""Run an installed skill on its bundled examples, as SKILL.md runs it, and check every report.

Usage: python3 scripts/check_install.py [SKILL_DIR]

SKILL_DIR defaults to this repository's skill. Point it at an installed copy, such as
~/.claude/plugins/cache/performance-is-errthing/performance-is-errthing/<version>/skills/performance-is-errthing,
to check what users receive. The examples are copied to a temporary directory first; the check fails if a run
changes any file of the copy. Exits 1 if any check fails.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT_SKILL = Path(__file__).resolve().parents[1] / "skills" / "performance-is-errthing"
EXPECTED_FRAMEWORK = {
    "classification": "ultralytics",
    "regression": "ultralytics",
    "deployment": "ultralytics",
    "ultralytics": "ultralytics",
    "detectron2": "detectron2",
    "mmdetection": "mmdetection",
}
LOG_FRAMEWORKS = {"detectron2", "mmdetection"}


def _snapshot(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def _run(skill: Path, project: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, str(skill / "scripts" / "run_inspection.py"), "--project", str(project),
               "--gpu-samples", "1", "--gpu-interval", "0", *extra]
    environment = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    return subprocess.run(command, check=False, capture_output=True, text=True, encoding="utf-8", env=environment,
                          timeout=300, cwd=project.parent)


def _problems(name: str, report: dict, skill: Path) -> list[str]:
    sys.path.insert(0, str(skill / "scripts"))
    from common import schema_errors

    problems = [f"schema: {e}" for e in schema_errors("report.schema.json", report)]
    framework = report["framework"]["name"]
    if framework != EXPECTED_FRAMEWORK[name]:
        problems.append(f"framework is {framework}, expected {EXPECTED_FRAMEWORK[name]}")
    primary = next((m for m in report["metrics"] if m["metric_id"] == "box_map50_95"), None)
    if name in LOG_FRAMEWORKS | {"ultralytics"} and (primary is None or primary["status"] != "MEASURED"):
        problems.append("box_map50_95 is not measured")
    if name in LOG_FRAMEWORKS | {"classification", "regression", "deployment"} and "records" not in report["evaluations"]:
        problems.append("the evaluations section has no records")
    return problems


def check(skill: Path) -> list[str]:
    """Problems found running the skill at skill on each of its examples; empty when every check passes."""
    examples = skill / "examples"
    names = sorted(p.name for p in examples.iterdir() if p.is_dir())
    missing = sorted(set(EXPECTED_FRAMEWORK) - set(names))
    failures = [f"examples missing: {', '.join(missing)}"] if missing else []
    with tempfile.TemporaryDirectory() as temporary:
        for name in names:
            project = Path(temporary) / name
            shutil.copytree(examples / name, project)
            before = _snapshot(project)
            json_run, markdown_run = _run(skill, project, "--json"), _run(skill, project)
            for label, run in (("--json", json_run), ("markdown", markdown_run)):
                if run.returncode != 0:
                    failures.append(f"{name} {label}: exit {run.returncode}: {run.stderr.strip()[-300:]}")
            if json_run.returncode == 0:
                failures += [f"{name}: {p}" for p in _problems(name, json.loads(json_run.stdout), skill)]
            if markdown_run.returncode == 0 and not markdown_run.stdout.startswith("# performance-is-errthing "):
                failures.append(f"{name} markdown: no report heading")
            if _snapshot(project) != before:
                failures.append(f"{name}: the run changed files in the project")
            print(f"{'FAIL' if any(f.startswith(name) for f in failures) else 'ok  '} {name}")
    return failures


def main(argv: list[str]) -> int:
    skill = Path(argv[0]).resolve() if argv else DEFAULT_SKILL
    version = json.loads((skill.parents[1] / ".claude-plugin" / "plugin.json").read_text())["version"] \
        if (skill.parents[1] / ".claude-plugin" / "plugin.json").exists() else "unknown"
    print(f"skill: {skill} (version {version}), python {sys.version.split()[0]}")
    failures = check(skill)
    for failure in failures:
        print(f"  {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
