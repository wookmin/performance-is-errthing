from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the release script runs with bash on Linux or macOS")

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "release.sh"
GIT_ENV = {
    "GIT_AUTHOR_NAME": "test", "GIT_AUTHOR_EMAIL": "test@example.invalid",
    "GIT_COMMITTER_NAME": "test", "GIT_COMMITTER_EMAIL": "test@example.invalid",
    "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
}


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True,
                          env={**os.environ, **GIT_ENV}).stdout.strip()


def _release(cwd: Path, version: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, **GIT_ENV, "RELEASE_SKIP_CHECKS": "1"}
    return subprocess.run(["bash", "scripts/release.sh", version], check=False, cwd=cwd, capture_output=True, text=True, env=env)


@pytest.fixture
def clone(tmp_path: Path) -> Path:
    target = tmp_path / "repo"
    subprocess.run(["git", "clone", "-q", str(REPO), str(target)], check=True)
    for path in ["scripts/release.sh", "VERSION", "CHANGELOG.md", "README.md", ".claude-plugin/marketplace.json"]:
        source = REPO / path
        if source.exists():
            (target / path).parent.mkdir(parents=True, exist_ok=True)
            (target / path).write_bytes(source.read_bytes())
    changelog = target / "CHANGELOG.md"
    changelog.write_text(re.sub(r"(?ms)^## \[Unreleased\]\n.*?(?=^## \[)", "## [Unreleased]\n\n", changelog.read_text(), count=1))
    _git(target, "checkout", "-q", "-B", "main")
    _git(target, "add", "-A")
    _git(target, "commit", "-q", "--allow-empty", "-m", "test: sync working tree")
    return target


def _prepare(clone: Path, version: str) -> None:
    notes = clone / "docs" / "releases" / version / "release-notes.md"
    notes.parent.mkdir(parents=True)
    notes.write_text(f"Release {version}.\n")
    changelog = clone / "CHANGELOG.md"
    changelog.write_text(changelog.read_text().replace("## [Unreleased]\n", "## [Unreleased]\n\n### Fixed\n\n- A fix.\n", 1))
    _git(clone, "add", "-A")
    _git(clone, "commit", "-q", "-m", "docs: notes")


def test_release_bumps_every_version_field_and_tags(clone: Path) -> None:
    _prepare(clone, "9.9.9")
    result = _release(clone, "9.9.9")
    assert result.returncode == 0, result.stderr
    assert (clone / "VERSION").read_text().strip() == "9.9.9"
    plugin = json.loads((clone / ".claude-plugin/plugin.json").read_text())
    marketplace = json.loads((clone / ".claude-plugin/marketplace.json").read_text())
    assert plugin["version"] == marketplace["metadata"]["version"] == marketplace["plugins"][0]["version"] == "9.9.9"
    assert marketplace["plugins"][0]["source"]["ref"] == "v9.9.9"
    assert 'version: "9.9.9"' in (clone / "skills/performance-is-errthing/SKILL.md").read_text()
    assert 'TOOL_VERSION = "9.9.9"' in (clone / "skills/performance-is-errthing/scripts/common.py").read_text()
    assert "**Current release:** 9.9.9 (" in (clone / "README.md").read_text()
    changelog = (clone / "CHANGELOG.md").read_text()
    assert changelog.index("## [Unreleased]") < changelog.index("## [9.9.9] - ")
    assert _git(clone, "log", "-1", "--format=%s") == "chore: release v9.9.9"
    assert _git(clone, "cat-file", "-t", "v9.9.9") == "tag"
    assert _git(clone, "status", "--porcelain") == ""
    numstat = _git(clone, "diff", "--numstat", "HEAD~1", "--", ".claude-plugin")
    assert sorted(numstat.splitlines()) == ["1\t1\t.claude-plugin/plugin.json", "3\t3\t.claude-plugin/marketplace.json"]


@pytest.mark.parametrize("version", ["9.9", "v9.9.9", "9.9.9.9", ""])
def test_release_rejects_invalid_version(clone: Path, version: str) -> None:
    assert _release(clone, version).returncode != 0


def test_release_requires_reviewed_notes(clone: Path) -> None:
    result = _release(clone, "9.9.9")
    assert result.returncode != 0
    assert "docs/releases/9.9.9/release-notes.md" in result.stderr


def test_release_requires_unreleased_changes(clone: Path) -> None:
    notes = clone / "docs/releases/9.9.9/release-notes.md"
    notes.parent.mkdir(parents=True)
    notes.write_text("x\n")
    _git(clone, "add", "-A")
    _git(clone, "commit", "-q", "-m", "docs: notes")
    result = _release(clone, "9.9.9")
    assert result.returncode != 0
    assert "Unreleased" in result.stderr


def test_release_requires_clean_tree(clone: Path) -> None:
    _prepare(clone, "9.9.9")
    (clone / "stray.txt").write_text("x")
    result = _release(clone, "9.9.9")
    assert result.returncode != 0
    assert "not clean" in result.stderr


def test_release_rejects_current_version(clone: Path) -> None:
    current = (REPO / "VERSION").read_text().strip() if (REPO / "VERSION").exists() else "0.2.4"
    result = _release(clone, current)
    assert result.returncode != 0
