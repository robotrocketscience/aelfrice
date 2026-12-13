"""Tests for `scripts/check_adr_links.py` (#2049).

Loads the script in-process via `importlib` so `tests/test_ci_path_filter.py`
sees each repo path read, and verifies every required check plus each of the
nine single-break falsifiability cases.
"""
from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO_ROOT / "scripts" / "check_adr_links.py"

_spec = importlib.util.spec_from_file_location("check_adr_links", _SCRIPT)
assert _spec is not None and _spec.loader is not None
cal: Any = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = cal
_spec.loader.exec_module(cal)

_EXPECTED_SKIP_FILES = frozenset({
    "0001-record-architecture-decisions.md",
    "0002-two-repo-physical-separation.md",
    "0003-project-context-repo-identity-convention.md",
})

# Split literals so neither check_no_personal_paths.py nor the pre-push
# discretion hook flags this test file itself.
_FAKE_HOME_PATH = "/home/" + "jdoe" + "/projects/aelfrice/.venv/bin/aelf"
_FAKE_BANNED_VOCAB = "Son" + "net"
_FAKE_BANNED_PHRASE = "aelfrice" + "-lab"


def _make_clean_copy(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Copy the spec page, ADR tree, and discretion hook into `tmp_path`."""
    spec_page = tmp_path / "docs" / "design" / "intended_behavior.md"
    spec_page.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cal.SPEC_PAGE, spec_page)

    adr_dir = tmp_path / "docs" / "adr"
    shutil.copytree(cal.default_adr_dir(), adr_dir)  # path-filter: **/*.md

    hook_path = tmp_path / "scripts" / "install-discretion-hook.sh"
    hook_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cal.DISCRETION_HOOK, hook_path)
    return spec_page, adr_dir, hook_path


def test_live_repo_adr_links_pass() -> None:
    errors = cal.check_adr_links(
        spec_page=cal.SPEC_PAGE,
        adr_dir=cal.default_adr_dir(),  # path-filter: **/*.md
        discretion_hook=cal.DISCRETION_HOOK,
    )
    assert errors == [], errors


def test_dry_run_exits_zero_and_lists_targets(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cal.main(["--dry-run"])  # path-filter: **/*.md
    out = capsys.readouterr().out
    assert rc == 0
    assert "intended_behavior.md" in out
    assert "README.md" in out
    assert "install-discretion-hook.sh" in out


def test_discretion_skip_list_is_pinned_to_adrs_0001_to_0003() -> None:
    assert cal.DISCRETION_SKIP_FILES == _EXPECTED_SKIP_FILES, (
        "DISCRETION_SKIP_FILES must contain only ADRs 0001-0003; "
        f"got {sorted(cal.DISCRETION_SKIP_FILES)}"
    )


def test_break_blank_adr_cell(tmp_path: Path) -> None:
    spec_page, adr_dir, hook_path = _make_clean_copy(tmp_path)
    original = spec_page.read_text(encoding="utf-8")
    broken = original.replace(
        "| [0008](../adr/0008-model-labeling-runs-through-the-host-never-an-api-key.md) |",
        "|  |",
        1,
    )
    assert broken != original
    spec_page.write_text(broken, encoding="utf-8")

    errors = cal.check_adr_links(spec_page, adr_dir, hook_path)
    assert any("IB-01" in e and "empty ADR cell" in e for e in errors), errors

    spec_page.write_text(original, encoding="utf-8")
    assert cal.check_adr_links(spec_page, adr_dir, hook_path) == []


def test_break_superseded_adr_in_index_fails_naming_replacement(tmp_path: Path) -> None:
    spec_page, adr_dir, hook_path = _make_clean_copy(tmp_path)
    readme = adr_dir / "README.md"
    original = readme.read_text(encoding="utf-8")
    target = "- [0008 — Model labeling runs through the host, never an API key](0008-model-labeling-runs-through-the-host-never-an-api-key.md)"
    replacement = "[0099](0099-host-replacement.md)"
    broken = original.replace(target, f"{target} (superseded by {replacement})", 1)
    assert broken != original
    readme.write_text(broken, encoding="utf-8")

    errors = cal.check_adr_links(spec_page, adr_dir, hook_path)
    assert any("superseded" in e and "0099-host-replacement.md" in e for e in errors), errors

    readme.write_text(original, encoding="utf-8")
    assert cal.check_adr_links(spec_page, adr_dir, hook_path) == []


def test_break_unlinked_adr_broken_supersession_target(tmp_path: Path) -> None:
    spec_page, adr_dir, hook_path = _make_clean_copy(tmp_path)
    readme = adr_dir / "README.md"
    original = readme.read_text(encoding="utf-8")
    target = "- [0004 — Record standing product rulings as ADRs](0004-record-standing-product-rulings-as-adrs.md)"
    broken = original.replace(target, f"{target} (superseded by [0099](0099-missing.md))", 1)
    assert broken != original
    readme.write_text(broken, encoding="utf-8")

    errors = cal.check_adr_links(spec_page, adr_dir, hook_path)
    assert any("0099-missing.md" in e and "does not exist" in e for e in errors), errors

    readme.write_text(original, encoding="utf-8")
    assert cal.check_adr_links(spec_page, adr_dir, hook_path) == []


def test_break_unlinked_adr_missing_or_invalid_status(tmp_path: Path) -> None:
    spec_page, adr_dir, hook_path = _make_clean_copy(tmp_path)
    adr_04 = adr_dir / "0004-record-standing-product-rulings-as-adrs.md"
    original = adr_04.read_text(encoding="utf-8")
    adr_04.write_text(original.replace("- **Status:** Accepted\n", "", 1), encoding="utf-8")

    errors = cal.check_adr_links(spec_page, adr_dir, hook_path)
    assert any("0004-record-standing-product-rulings-as-adrs.md" in e and "missing" in e for e in errors), errors

    adr_04.write_text(original, encoding="utf-8")
    assert cal.check_adr_links(spec_page, adr_dir, hook_path) == []


def test_break_body_status_does_not_override_metadata(tmp_path: Path) -> None:
    spec_page, adr_dir, hook_path = _make_clean_copy(tmp_path)
    adr_08 = adr_dir / "0008-model-labeling-runs-through-the-host-never-an-api-key.md"
    original = adr_08.read_text(encoding="utf-8")
    broken = original.replace("- **Status:** Accepted", "- **Status:** Proposed", 1)
    broken += "\n- **Status:** Accepted\n"
    adr_08.write_text(broken, encoding="utf-8")

    errors = cal.check_adr_links(spec_page, adr_dir, hook_path)
    assert any("0008-model-labeling-runs-through-the-host-never-an-api-key.md" in e and "Proposed" in e for e in errors), errors

    adr_08.write_text(original, encoding="utf-8")
    assert cal.check_adr_links(spec_page, adr_dir, hook_path) == []


def test_break_non_exact_accepted_status(tmp_path: Path) -> None:
    spec_page, adr_dir, hook_path = _make_clean_copy(tmp_path)
    adr_08 = adr_dir / "0008-model-labeling-runs-through-the-host-never-an-api-key.md"
    original = adr_08.read_text(encoding="utf-8")
    adr_08.write_text(
        original.replace("- **Status:** Accepted", "- **Status:** Accepted — superseded", 1),
        encoding="utf-8",
    )

    errors = cal.check_adr_links(spec_page, adr_dir, hook_path)
    assert any("0008-model-labeling-runs-through-the-host-never-an-api-key.md" in e and "invalid Status" in e for e in errors), errors

    adr_08.write_text(original, encoding="utf-8")
    assert cal.check_adr_links(spec_page, adr_dir, hook_path) == []


def test_break_spec_label_number_mismatch(tmp_path: Path) -> None:
    spec_page, adr_dir, hook_path = _make_clean_copy(tmp_path)
    original = spec_page.read_text(encoding="utf-8")
    broken = original.replace(
        "[0008](../adr/0008-model-labeling-runs-through-the-host-never-an-api-key.md)",
        "[0007](../adr/0008-model-labeling-runs-through-the-host-never-an-api-key.md)",
        1,
    )
    assert broken != original
    spec_page.write_text(broken, encoding="utf-8")

    errors = cal.check_adr_links(spec_page, adr_dir, hook_path)
    assert any("IB-01" in e and "does not match target filename" in e for e in errors), errors

    spec_page.write_text(original, encoding="utf-8")
    assert cal.check_adr_links(spec_page, adr_dir, hook_path) == []


def test_break_missing_adr_file_in_spec_row(tmp_path: Path) -> None:
    spec_page, adr_dir, hook_path = _make_clean_copy(tmp_path)
    original = spec_page.read_text(encoding="utf-8")
    broken = original.replace(
        "0008-model-labeling-runs-through-the-host-never-an-api-key.md",
        "0099-does-not-exist.md",
        1,
    )
    assert broken != original
    spec_page.write_text(broken, encoding="utf-8")

    errors = cal.check_adr_links(spec_page, adr_dir, hook_path)
    assert any("0099-does-not-exist.md" in e for e in errors), errors

    spec_page.write_text(original, encoding="utf-8")
    assert cal.check_adr_links(spec_page, adr_dir, hook_path) == []


def test_break_delete_one_index_line(tmp_path: Path) -> None:
    spec_page, adr_dir, hook_path = _make_clean_copy(tmp_path)
    readme = adr_dir / "README.md"
    original = readme.read_text(encoding="utf-8")
    lines = original.splitlines(keepends=True)
    removed = [ln for ln in lines if "0015-trust-lives-in-origin.md" not in ln]
    assert len(removed) == len(lines) - 1
    readme.write_text("".join(removed), encoding="utf-8")

    errors = cal.check_adr_links(spec_page, adr_dir, hook_path)
    assert any("0015-trust-lives-in-origin.md" in e and "missing from" in e for e in errors), errors

    readme.write_text(original, encoding="utf-8")
    assert cal.check_adr_links(spec_page, adr_dir, hook_path) == []


def test_break_gap_in_adr_numbers(tmp_path: Path) -> None:
    spec_page, adr_dir, hook_path = _make_clean_copy(tmp_path)
    adr_15 = adr_dir / "0015-trust-lives-in-origin.md"
    saved_text = adr_15.read_text(encoding="utf-8")
    readme = adr_dir / "README.md"
    saved_readme = readme.read_text(encoding="utf-8")

    adr_15.unlink()
    readme.write_text(
        "".join(ln for ln in saved_readme.splitlines(keepends=True) if "0015-trust-lives-in-origin.md" not in ln),
        encoding="utf-8",
    )

    errors = cal.check_adr_links(spec_page, adr_dir, hook_path)
    assert any("gap in ADR numbering" in e and "0015" in e for e in errors), errors

    adr_15.write_text(saved_text, encoding="utf-8")
    readme.write_text(saved_readme, encoding="utf-8")
    assert cal.check_adr_links(spec_page, adr_dir, hook_path) == []


def test_break_rename_adr_file_heading_mismatch(tmp_path: Path) -> None:
    spec_page, adr_dir, hook_path = _make_clean_copy(tmp_path)
    adr_15 = adr_dir / "0015-trust-lives-in-origin.md"
    renamed = adr_dir / "0099-trust-lives-in-origin.md"
    adr_15.rename(renamed)

    errors = cal.check_adr_links(spec_page, adr_dir, hook_path)
    assert any("heading number 0015 does not match filename number 0099" in e for e in errors), errors

    renamed.rename(adr_15)
    assert cal.check_adr_links(spec_page, adr_dir, hook_path) == []


@pytest.mark.parametrize("token", [_FAKE_BANNED_VOCAB, _FAKE_BANNED_PHRASE], ids=["vocab", "phrase"])
def test_break_banned_token_in_adr_0004_or_higher(tmp_path: Path, token: str) -> None:
    spec_page, adr_dir, hook_path = _make_clean_copy(tmp_path)
    adr_04 = adr_dir / "0004-record-standing-product-rulings-as-adrs.md"
    original = adr_04.read_text(encoding="utf-8")
    adr_04.write_text(original + f"\nTesting {token} leak.\n", encoding="utf-8")

    errors = cal.check_adr_links(spec_page, adr_dir, hook_path)
    assert any("0004-record-standing-product-rulings-as-adrs.md" in e and "banned" in e for e in errors), errors

    adr_04.write_text(original, encoding="utf-8")
    assert cal.check_adr_links(spec_page, adr_dir, hook_path) == []


def test_break_personal_home_path_in_adr_0004_or_higher(tmp_path: Path) -> None:
    spec_page, adr_dir, hook_path = _make_clean_copy(tmp_path)
    adr_04 = adr_dir / "0004-record-standing-product-rulings-as-adrs.md"
    original = adr_04.read_text(encoding="utf-8")
    adr_04.write_text(original + f"\nPath: {_FAKE_HOME_PATH}\n", encoding="utf-8")

    errors = cal.check_adr_links(spec_page, adr_dir, hook_path)
    assert any("0004-record-standing-product-rulings-as-adrs.md" in e and "personal home path" in e for e in errors), errors

    adr_04.write_text(original, encoding="utf-8")
    assert cal.check_adr_links(spec_page, adr_dir, hook_path) == []


def test_break_fourth_file_in_skip_list_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec_page, adr_dir, hook_path = _make_clean_copy(tmp_path)
    adr_04 = adr_dir / "0004-record-standing-product-rulings-as-adrs.md"
    adr_04.write_text(
        adr_04.read_text(encoding="utf-8") + f"\n{_FAKE_BANNED_VOCAB}\n",
        encoding="utf-8",
    )

    # First confirm the leak fails under the pinned 3-file skip list.
    assert cal.check_adr_links(spec_page, adr_dir, hook_path)

    # Adding a 4th file to DISCRETION_SKIP_FILES hides the leak from the checker,
    # and the pin check immediately fails.
    monkeypatch.setattr(
        cal,
        "DISCRETION_SKIP_FILES",
        cal.DISCRETION_SKIP_FILES | {"0004-record-standing-product-rulings-as-adrs.md"},
    )
    assert cal.check_adr_links(spec_page, adr_dir, hook_path) == []
    with pytest.raises(AssertionError, match="ADRs 0001-0003"):
        test_discretion_skip_list_is_pinned_to_adrs_0001_to_0003()


def test_cli_exits_one_on_failure(tmp_path: Path) -> None:
    spec_page, _adr_dir, _hook_path = _make_clean_copy(tmp_path)
    spec_page.write_text(
        spec_page.read_text(encoding="utf-8").replace(
            "| [0008](../adr/0008-model-labeling-runs-through-the-host-never-an-api-key.md) |",
            "|  |",
            1,
        ),
        encoding="utf-8",
    )
    assert cal.main(["--root", str(tmp_path)]) == 1  # path-filter: none
