from __future__ import annotations

import json
import re
from pathlib import Path

import yaml
from common import TOOL_VERSION

REPO = Path(__file__).resolve().parent.parent
SKILL_DIR = REPO / "skills" / "performance-is-errthing"


def _frontmatter() -> dict:
    text = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
    match = re.match(r"^---\n(.*?)\n---\n", text, flags=re.DOTALL)
    assert match, "SKILL.md must start with YAML frontmatter"
    return yaml.safe_load(match.group(1))


def test_skill_name_follows_agent_skills_spec() -> None:
    name = _frontmatter()["name"]
    assert name == SKILL_DIR.name
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name)
    assert len(name) <= 64


def test_skill_description_within_limits() -> None:
    frontmatter = _frontmatter()
    assert 0 < len(frontmatter["description"]) <= 1024
    assert len(frontmatter["compatibility"]) <= 500


def test_versions_are_consistent() -> None:
    plugin = json.loads((REPO / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    marketplace = json.loads((REPO / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8"))
    versions = {
        "plugin.json": plugin["version"],
        "marketplace.json metadata": marketplace["metadata"]["version"],
        "marketplace.json plugin": marketplace["plugins"][0]["version"],
        "SKILL.md metadata": _frontmatter()["metadata"]["version"],
        "common.TOOL_VERSION": TOOL_VERSION,
        "VERSION": (REPO / "VERSION").read_text(encoding="utf-8").strip(),
    }
    assert len(set(versions.values())) == 1, versions


def test_changelog_has_entry_for_current_version() -> None:
    assert f"## [{TOOL_VERSION}]" in (REPO / "CHANGELOG.md").read_text(encoding="utf-8")


def test_changelog_keeps_an_unreleased_section() -> None:
    assert "## [Unreleased]" in (REPO / "CHANGELOG.md").read_text(encoding="utf-8")


def test_readme_names_current_release() -> None:
    assert f"**Current release:** {TOOL_VERSION} " in (REPO / "README.md").read_text(encoding="utf-8")


def test_reviewed_release_notes_exist_for_current_version() -> None:
    notes = REPO / "docs" / "releases" / TOOL_VERSION / "release-notes.md"
    assert notes.is_file(), notes
    assert notes.read_text(encoding="utf-8").strip()


def test_skill_is_in_default_plugin_skills_directory() -> None:
    assert (SKILL_DIR / "SKILL.md").is_file()


def test_marketplace_entry_does_not_conflict_with_plugin_manifest() -> None:
    entry = json.loads((REPO / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8"))["plugins"][0]
    assert (REPO / ".claude-plugin" / "plugin.json").is_file()
    assert entry.get("strict", True) is True
    component_keys = {"skills", "commands", "agents", "hooks", "mcpServers"}
    assert not component_keys & entry.keys(), component_keys & entry.keys()


def test_skill_references_exist() -> None:
    text = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
    for link in re.findall(r"\]\(((?:references|assets)/[^)]+)\)", text):
        assert (SKILL_DIR / link).is_file(), link


def test_marketplace_entry_installs_the_tagged_release() -> None:
    """A new install gets the release named by the version, not whatever main holds after it."""
    entry = json.loads((REPO / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8"))["plugins"][0]
    assert entry["source"] == {"source": "github", "repo": "wookmin/performance-is-errthing",
                               "ref": f"v{TOOL_VERSION}"}
