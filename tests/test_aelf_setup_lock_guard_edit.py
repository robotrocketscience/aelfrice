"""Tests for PreToolUse Write|Edit|MultiEdit|NotebookEdit lock guard wiring (#2041)."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from aelfrice import hook_search_tool as hk
from aelfrice.cli import main
from aelfrice.doctor import diagnose, find_duplicate_hook_entries, prune_broken_aelf_hooks
from aelfrice.models import BELIEF_REQUIREMENT, LOCK_USER, Belief
from aelfrice.setup import (
    LOCK_GUARD_EDIT_MATCHER,
    LOCK_GUARD_EDIT_SCRIPT_NAME,
    SEARCH_TOOL_BASH_MATCHER,
    SEARCH_TOOL_MATCHER,
    install_lock_guard_edit_hook,
    install_search_tool_bash_hook,
    install_search_tool_hook,
    uninstall_lock_guard_edit_hook,
    uninstall_search_tool_hook,
)
from aelfrice.store import MemoryStore


def _settings(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _pre_tool_use_entries(data: dict[str, object]) -> list[dict[str, object]]:
    hooks = data.get("hooks", {})
    assert isinstance(hooks, dict)
    entries = hooks.get("PreToolUse", [])
    assert isinstance(entries, list)
    return entries  # type: ignore[return-value]


def _edit_guard_entries(data: dict[str, object]) -> list[dict[str, object]]:
    return [
        e for e in _pre_tool_use_entries(data)
        if e.get("matcher") == "Write|Edit|MultiEdit|NotebookEdit"
    ]


def _run_setup(settings_path: Path, *extra_args: str) -> tuple[int, str]:
    out = io.StringIO()
    rc = main(
        argv=[
            "setup",
            "--settings-path", str(settings_path),
            "--no-statusline",
            *extra_args,
        ],
        out=out,
    )
    return rc, out.getvalue()


def _run_unsetup(settings_path: Path, *extra_args: str) -> tuple[int, str]:
    out = io.StringIO()
    rc = main(
        argv=[
            "unsetup",
            "--settings-path", str(settings_path),
            "--command", "aelf-hook-stub",
            *extra_args,
        ],
        out=out,
    )
    return rc, out.getvalue()


def test_lock_guard_edit_matcher_constant() -> None:
    assert LOCK_GUARD_EDIT_MATCHER == "Write|Edit|MultiEdit|NotebookEdit"
    assert LOCK_GUARD_EDIT_SCRIPT_NAME == "aelf-search-tool-hook"


def test_install_lock_guard_edit_hook_writes_and_coexists(tmp_path: Path) -> None:
    p = tmp_path / "settings.json"
    install_search_tool_hook(p, command="aelf-search-tool-hook", timeout=15)
    install_search_tool_bash_hook(p, command="aelf-search-tool-hook", timeout=15)
    r1 = install_lock_guard_edit_hook(p, command="aelf-search-tool-hook", timeout=15)
    assert r1.installed is True
    assert r1.already_present is False

    r2 = install_lock_guard_edit_hook(p, command="aelf-search-tool-hook", timeout=15)
    assert r2.installed is False
    assert r2.already_present is True

    data = _settings(p)
    matchers = sorted(str(e.get("matcher")) for e in _pre_tool_use_entries(data))
    assert matchers == sorted([
        SEARCH_TOOL_MATCHER,
        SEARCH_TOOL_BASH_MATCHER,
        LOCK_GUARD_EDIT_MATCHER,
    ])


def test_uninstall_lock_guard_edit_hook_preserves_siblings(tmp_path: Path) -> None:
    p = tmp_path / "settings.json"
    install_search_tool_hook(p, command="/venv/bin/aelf-search-tool-hook")
    install_search_tool_bash_hook(p, command="/venv/bin/aelf-search-tool-hook")
    install_lock_guard_edit_hook(p, command="/venv/bin/aelf-search-tool-hook")

    removed = uninstall_lock_guard_edit_hook(
        p, command_basename=LOCK_GUARD_EDIT_SCRIPT_NAME,
    )
    assert removed.removed == 1
    matchers = sorted(str(e.get("matcher")) for e in _pre_tool_use_entries(_settings(p)))
    assert matchers == sorted([SEARCH_TOOL_MATCHER, SEARCH_TOOL_BASH_MATCHER])


def test_uninstall_search_tool_hook_preserves_lock_guard_edit(tmp_path: Path) -> None:
    p = tmp_path / "settings.json"
    install_search_tool_hook(p, command="/venv/bin/aelf-search-tool-hook")
    install_search_tool_bash_hook(p, command="/venv/bin/aelf-search-tool-hook")
    install_lock_guard_edit_hook(p, command="/venv/bin/aelf-search-tool-hook")

    removed = uninstall_search_tool_hook(
        p, command_basename=LOCK_GUARD_EDIT_SCRIPT_NAME,
    )
    assert removed.removed == 1
    matchers = sorted(str(e.get("matcher")) for e in _pre_tool_use_entries(_settings(p)))
    assert matchers == sorted([SEARCH_TOOL_BASH_MATCHER, LOCK_GUARD_EDIT_MATCHER])


def test_cli_setup_and_unsetup_lock_guard_edit(tmp_path: Path) -> None:
    p = tmp_path / "settings.json"
    rc, out = _run_setup(p)
    assert rc == 0
    assert "lock-guard-edit" in out
    assert len(_edit_guard_entries(_settings(p))) == 1

    # Opting out of search_tool still installs the edit lock guard.
    p_no_search = tmp_path / "settings_no_search.json"
    rc2, _ = _run_setup(p_no_search, "--no-search-tool")
    assert rc2 == 0
    assert len(_edit_guard_entries(_settings(p_no_search))) == 1

    # Explicit --no-lock-guard-edit skips install.
    p_skip = tmp_path / "settings_skip.json"
    rc3, _ = _run_setup(p_skip, "--no-lock-guard-edit")
    assert rc3 == 0
    assert _edit_guard_entries(_settings(p_skip)) == []

    # --no-lock-guard-edit on unsetup preserves it; bare unsetup removes it.
    rc4, _ = _run_unsetup(p, "--no-lock-guard-edit")
    assert rc4 == 0
    assert len(_edit_guard_entries(_settings(p))) == 1

    rc5, out5 = _run_unsetup(p)
    assert rc5 == 0
    assert "removed 1 lock-guard-edit entry" in out5
    assert _edit_guard_entries(_settings(p)) == []


def test_doctor_recognizes_all_three_search_tool_hook_matchers_without_duplicates(
    tmp_path: Path,
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True)
    exe = bin_dir / "aelf-search-tool-hook"
    exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    exe.chmod(0o755)

    p = tmp_path / "settings.json"
    install_search_tool_hook(p, command=str(exe), timeout=15)
    install_search_tool_bash_hook(p, command=str(exe), timeout=15)
    install_lock_guard_edit_hook(p, command=str(exe), timeout=15)

    assert find_duplicate_hook_entries(p) == []
    prune = prune_broken_aelf_hooks(p)
    assert prune.total_removed == 0
    assert prune.total_duplicates_removed == 0

    report = diagnose(user_settings=p, project_root=tmp_path / "noproj")
    assert report.broken == []
    assert report.duplicate_hook_entries == []
    assert report.ok_count == 3


@pytest.mark.parametrize(
    ("tool_name", "key"),
    [
        ("Edit", "file_path"),
        ("Write", "path"),
        ("MultiEdit", "target_file"),
        ("NotebookEdit", "notebook_path"),
    ],
)
def test_hook_search_tool_main_blocks_edit_write_tools_and_skips_search_injection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tool_name: str,
    key: str,
) -> None:
    db = tmp_path / "memory.db"
    monkeypatch.setenv("AELFRICE_DB", str(db))
    store = MemoryStore(str(db))
    try:
        store.insert_belief(Belief(
            id="LGUARD0000000001",
            content="Never edit the billing ledger schema without a migration file.",
            content_hash="h_lguard",
            alpha=9.0,
            beta=0.5,
            type=BELIEF_REQUIREMENT,
            lock_level=LOCK_USER,
            locked_at="2026-04-26T00:00:00Z",
            created_at="2026-04-26T00:00:00Z",
            last_retrieved_at=None,
        ))
    finally:
        store.close()

    violating = {
        "hook_event_name": "PreToolUse",
        "session_id": "s-edit-guard",
        "cwd": str(tmp_path),
        "tool_name": tool_name,
        "tool_input": {key: "db/billing_ledger_schema.sql"},
    }
    sout, serr = io.StringIO(), io.StringIO()
    rc = hk.main(stdin=io.StringIO(json.dumps(violating)), stdout=sout, stderr=serr)
    assert rc == 2
    assert sout.getvalue() == ""
    assert "LGUARD0000000001" in serr.getvalue()

    allowed = {
        "hook_event_name": "PreToolUse",
        "session_id": "s-edit-guard",
        "cwd": str(tmp_path),
        "tool_name": tool_name,
        "tool_input": {key: "src/unrelated.py"},
    }
    sout_ok, serr_ok = io.StringIO(), io.StringIO()
    rc_ok = hk.main(stdin=io.StringIO(json.dumps(allowed)), stdout=sout_ok, stderr=serr_ok)
    assert rc_ok == 0
    assert sout_ok.getvalue() == ""
    assert serr_ok.getvalue() == ""
