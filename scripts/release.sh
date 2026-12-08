#!/usr/bin/env bash
# Bump every version field, date the changelog, commit, and tag a release.
# Usage: scripts/release.sh X.Y.Z
# Prerequisites, committed on main: CHANGELOG.md [Unreleased] entries and
# docs/releases/X.Y.Z/release-notes.md. Pushing the tag runs .github/workflows/release.yml.
set -euo pipefail

VERSION="${1:-}"

fail() {
  echo "Error: $*" >&2
  exit 1
}

[[ "$VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$ ]] || fail "usage: $0 X.Y.Z (semver, e.g. 0.3.0 or 1.0.0-rc.1)"

cd "$(git rev-parse --show-toplevel)"

[[ "$(git branch --show-current)" == "main" ]] || fail "releases are cut from main"
[[ -z "$(git status --porcelain --untracked-files=all)" ]] || fail "working tree is not clean; commit or stash changes first"

OLD_VERSION="$(tr -d '[:space:]' < VERSION)"
[[ "$OLD_VERSION" != "$VERSION" ]] || fail "$VERSION is already the current version"
! git rev-parse -q --verify "refs/tags/v$VERSION" >/dev/null || fail "tag v$VERSION already exists; published tags are never moved"

NOTES="docs/releases/$VERSION/release-notes.md"
[[ -s "$NOTES" ]] || fail "missing reviewed release notes: $NOTES"

DATE="$(date -u +%Y-%m-%d)"

python3 - "$VERSION" "$DATE" <<'PY'
import re
import sys
from pathlib import Path

version, date = sys.argv[1], sys.argv[2]


def substitute(path: str, pattern: str, replacement: str, expected: int = 1) -> None:
    file = Path(path)
    updated, count = re.subn(pattern, replacement, file.read_text(), flags=re.MULTILINE)
    if count != expected:
        sys.exit(f"Error: expected {expected} version field(s) in {path}, found {count}")
    file.write_text(updated)


changelog = Path("CHANGELOG.md").read_text()
match = re.search(r"^## \[Unreleased\]\n(.*?)(?=^## \[|\Z)", changelog, flags=re.MULTILINE | re.DOTALL)
if not match or not match.group(1).strip():
    sys.exit("Error: CHANGELOG.md has no entries under ## [Unreleased]")
substitute("CHANGELOG.md", r"^## \[Unreleased\]$", f"## [Unreleased]\n\n## [{version}] - {date}")

Path("VERSION").write_text(f"{version}\n")
json_version = r'("version": *)"[^"]*"'
substitute(".claude-plugin/plugin.json", json_version, rf'\g<1>"{version}"')
substitute(".claude-plugin/marketplace.json", json_version, rf'\g<1>"{version}"', expected=2)
substitute(".claude-plugin/marketplace.json", r'("ref": *)"v[^"]*"', rf'\g<1>"v{version}"')
substitute("skills/performance-is-errthing/SKILL.md", r'^(  version: )"[^"]*"$', rf'\g<1>"{version}"')
substitute("skills/performance-is-errthing/scripts/common.py", r'^TOOL_VERSION = "[^"]*"$', f'TOOL_VERSION = "{version}"')
substitute("README.md", r"^> \*\*Current release:\*\* \S+ \(\d{4}-\d{2}-\d{2}\)", f"> **Current release:** {version} ({date})")
PY

if [[ "${RELEASE_SKIP_CHECKS:-}" != "1" ]]; then
  ruff check skills tests
  mypy skills/performance-is-errthing/scripts --ignore-missing-imports
  pytest -q
fi

git add VERSION CHANGELOG.md README.md .claude-plugin skills/performance-is-errthing/SKILL.md \
  skills/performance-is-errthing/scripts/common.py
git commit -q -m "chore: release v$VERSION"
git tag -a "v$VERSION" -m "Release v$VERSION"

echo "Released v$OLD_VERSION -> v$VERSION locally. Publish with:"
echo "  git push origin main v$VERSION"
