"""PRD §12.7: the bundled examples run end to end without a user project, from a copy of the skill laid out as a
plugin install puts it, through scripts/check_install.py."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("check_install", ROOT / "scripts" / "check_install.py")
assert SPEC and SPEC.loader
check_install = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check_install)


def _installed(tmp_path: Path) -> Path:
    """The skill as the plugin cache holds it: the plugin manifest and the skill directory, nothing else."""
    plugin = tmp_path / "cache" / "performance-is-errthing" / "0.0.0"
    shutil.copytree(ROOT / ".claude-plugin", plugin / ".claude-plugin")
    shutil.copytree(ROOT / "skills" / "performance-is-errthing", plugin / "skills" / "performance-is-errthing",
                    ignore=shutil.ignore_patterns("__pycache__"))
    return plugin / "skills" / "performance-is-errthing"


def test_every_example_runs_from_an_installed_copy(tmp_path: Path) -> None:
    assert check_install.check(_installed(tmp_path)) == []


def test_a_failing_example_is_reported(tmp_path: Path) -> None:
    skill = _installed(tmp_path)
    (skill / "examples" / "regression" / "evaluations.json").write_text("{not json")
    failures = check_install.check(skill)
    assert any(f.startswith("regression --json: exit 2") for f in failures)


def test_a_missing_example_is_reported(tmp_path: Path) -> None:
    skill = _installed(tmp_path)
    shutil.rmtree(skill / "examples" / "mmdetection")
    assert "examples missing: mmdetection" in check_install.check(skill)
