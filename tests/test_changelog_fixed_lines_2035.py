"""Tests for the PR template and changelog fixed-lines checker (#2035)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from scripts import check_changelog_fixed_lines as cfl

pytestmark = pytest.mark.timeout(30)

_REPO = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO / "scripts" / "check_changelog_fixed_lines.py"
_TEMPLATE = _REPO / ".github" / "pull_request_template.md"


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(_SCRIPT), *args],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )


def test_pr_template_carries_all_four_fixed_lines() -> None:
    text = _TEMPLATE.read_text(encoding="utf-8")
    assert cfl.missing_fixed_line_labels(text) == []
    assert len(cfl.missing_fixed_lines(text)) == 4


def test_staging_gate_runs_fixed_lines_checker() -> None:
    workflow = (_REPO / ".github" / "workflows" / "staging-gate.yml").read_text(encoding="utf-8")
    assert "scripts/check_changelog_fixed_lines.py" in workflow


def test_fragment_checker_accepts_inline_and_bullet_fixed_lines(tmp_path: Path) -> None:
    inline = tmp_path / "inline.md"
    inline.write_text(
        "- Feature summary.\n"
        "  On by default: yes. Hook path: UserPromptSubmit. "
        "Measured on: two stores. Precision: not a labeling feature.\n",
        encoding="utf-8",
    )
    bullets = tmp_path / "bullets.md"
    bullets.write_text(
        "### Added\n\n"
        "- **Feature summary ([#2035](https://github.com/robotrocketscience/aelfrice/issues/2035)).** Details.\n"
        "  - On by default: yes.\n"
        "  - Reached from the hook path: no.\n"
        "  - Measured on: fixture checks.\n"
        "  - Precision: not a labeling feature.\n",
        encoding="utf-8",
    )
    assert _run(str(inline), str(bullets)).returncode == 0


def test_fragment_checker_rejects_each_missing_or_empty_field(tmp_path: Path) -> None:
    fields = [
        ("On by default", "On by default: yes."),
        ("Hook path", "Reached from the hook path: no."),
        ("Measured on", "Measured on: synthetic stores."),
        ("Precision", "Precision: not a labeling feature."),
    ]
    for i, (label, _) in enumerate(fields):
        body = "\n".join(line for j, (_, line) in enumerate(fields) if j != i)
        p = tmp_path / f"missing_{i}.md"
        p.write_text(f"- Entry.\n  {body}\n", encoding="utf-8")
        proc = _run(str(p))
        assert proc.returncode == 1
        assert label in proc.stderr

    empty = tmp_path / "empty_val.md"
    empty.write_text(
        "- Entry.\n"
        "  On by default:\n"
        "  Hook path: UserPromptSubmit.\n"
        "  Measured on: nothing measured.\n"
        "  Precision: not a labeling feature.\n",
        encoding="utf-8",
    )
    proc = _run(str(empty))
    assert proc.returncode == 1
    assert "On by default" in proc.stderr

    inline_blank = tmp_path / "inline_blank.md"
    inline_blank.write_text(
        "- Entry.\n"
        "  On by default: Hook path: no. Measured on: x. Precision: y.\n",
        encoding="utf-8",
    )
    proc = _run(str(inline_blank))
    assert proc.returncode == 1
    assert "On by default" in proc.stderr


def test_fragment_checker_exits_2_on_missing_path(tmp_path: Path) -> None:
    proc = _run(str(tmp_path / "nope.md"))
    assert proc.returncode == 2


def test_fragment_checker_ignores_fenced_code_examples(tmp_path: Path) -> None:
    fenced = tmp_path / "fenced.md"
    fenced.write_text(
        "- Entry with example block only.\n\n"
        "```markdown\n"
        "On by default: yes\n"
        "Hook path: UserPromptSubmit\n"
        "Measured on: fixture\n"
        "Precision: not a labeling feature\n"
        "```\n",
        encoding="utf-8",
    )
    assert cfl.missing_fixed_lines(fenced.read_text(encoding="utf-8")) == [
        "On by default",
        "Hook path",
        "Measured on",
        "Precision",
    ]
