"""`release-docs-check` requires a `shipped` roadmap row in `docs/concepts/ROADMAP.md` (#1786).

Also pins that `post-release-docs-issue.yml` points its roadmap items at
`docs/concepts/ROADMAP.md` (not `README.md`) and that every doc path it names
exists in the repository.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.timeout(30)

_REPO = Path(__file__).resolve().parents[1]
_STAGING_GATE = _REPO / ".github" / "workflows" / "staging-gate.yml"
_POST_RELEASE = _REPO / ".github" / "workflows" / "post-release-docs-issue.yml"


def _roadmap_block() -> str:
    """Extract the `release-docs-check` roadmap block from `staging-gate.yml`."""
    lines = _STAGING_GATE.read_text(encoding="utf-8").split("\n")
    start = end = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if start is None and stripped.startswith('escaped_ver="${head_ver//./\\\\.}"'):
            start = i
        if start is not None and stripped == 'exit "$fail"':
            end = i + 1
            break
    assert start is not None and end is not None, (
        "release-docs-check no longer has the ROADMAP check block"
    )
    body = lines[start:end]
    indent = len(body[0]) - len(body[0].lstrip())
    return "\n".join(ln[indent:] for ln in body)


def _run_roadmap_check(root: Path, version: str) -> subprocess.CompletedProcess[str]:
    script = (
        "set -euo pipefail\n"
        'head_ver="$HEAD_VER_1786"\n'
        "fail=0\n"
        + _roadmap_block()
        + "\n"
    )
    return subprocess.run(
        ["bash", "-c", script],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
        env={**os.environ, "HEAD_VER_1786": version},
    )


def _write_roadmap(root: Path, content: str) -> Path:
    roadmap = root / "docs" / "concepts" / "ROADMAP.md"
    roadmap.parent.mkdir(parents=True, exist_ok=True)
    roadmap.write_text(content, encoding="utf-8")
    return roadmap


def test_release_docs_check_fails_when_roadmap_file_is_missing(tmp_path: Path) -> None:
    proc = _run_roadmap_check(tmp_path, "6.2.0")
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "::error file=docs/concepts/ROADMAP.md::" in proc.stdout


@pytest.mark.parametrize(
    "content",
    [
        pytest.param("# Roadmap\n\nNo table yet.\n", id="no-row"),
        pytest.param(
            "The current line is **v6.2.0**.\n\n| **v6.1.0** | shipped 2026-12-13 | prior |\n",
            id="prose-mention-only",
        ),
        pytest.param("| **v6.2.0** | planned | upcoming |\n", id="planned"),
        pytest.param("| **v6.2.0** | next | upcoming |\n", id="next"),
        pytest.param("| **v6.2.00** | shipped | wrong-suffix |\n", id="longer-patch"),
        pytest.param("| **v6x2x0** | shipped | literal-dot-check |\n", id="regex-dot"),
    ],
)
def test_release_docs_check_fails_without_matching_shipped_row(
    tmp_path: Path, content: str
) -> None:
    _write_roadmap(tmp_path, content)
    proc = _run_roadmap_check(tmp_path, "6.2.0")
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "::error file=docs/concepts/ROADMAP.md::" in proc.stdout
    assert "shipped" in proc.stdout


@pytest.mark.parametrize(
    "row",
    [
        "| **v6.2.0** | shipped 2026-12-20 | summary |\n",
        "| v6.2.0 | shipped | summary |\n",
        "| **6.2.0** | shipped (notes) | summary |\n",
    ],
)
def test_release_docs_check_passes_with_shipped_row(tmp_path: Path, row: str) -> None:
    _write_roadmap(tmp_path, "| Version | Status | Theme |\n|---|---|---|\n" + row)
    proc = _run_roadmap_check(tmp_path, "6.2.0")
    assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.mark.parametrize("version", ["6.1.0", "6.0.0", "5.4.1", "5.4.0", "5.3.0", "5.2.0"])
def test_committed_roadmap_passes_check_for_recent_releases(version: str) -> None:
    proc = _run_roadmap_check(_REPO, version)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_post_release_docs_issue_points_at_concepts_roadmap_and_existing_docs() -> None:
    text = _POST_RELEASE.read_text(encoding="utf-8")
    assert "README.md\\` roadmap" not in text
    assert "`README.md` roadmap" not in text
    assert "docs/concepts/ROADMAP.md" in text
    assert "docs/user/" in text
    assert "docs/concepts/" in text

    for match in re.finditer(r"`((?:README\.md|docs/(?:user|concepts)/[A-Z_]+\.md))`", text):
        rel_path = match.group(1)
        assert (_REPO / rel_path).is_file(), f"missing doc referenced in {_POST_RELEASE.name}: {rel_path}"  # path-filter: **/*.md
