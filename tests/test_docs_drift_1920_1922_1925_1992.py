"""Regression tests for docs and docstring drift (#1920, #1922, #1925, #1992)."""
from __future__ import annotations

import argparse
import io
from pathlib import Path
from typing import cast

import pytest

from aelfrice import cli, expansion_gate
from aelfrice.models import BELIEF_FACTUAL, EDGE_SUPPORTS, LOCK_NONE, Belief, Edge
from aelfrice.retrieval import retrieve_v2
from aelfrice.store import MemoryStore

_REPO = Path(__file__).resolve().parents[1]
_COMMANDS_MD = _REPO / "docs" / "user" / "COMMANDS.md"
_SLASH_COMMANDS_MD = _REPO / "docs" / "user" / "SLASH_COMMANDS.md"
_QUICKSTART_MD = _REPO / "docs" / "user" / "QUICKSTART.md"
_REBUILD_SLASH_MD = _REPO / "src" / "aelfrice" / "slash_commands" / "rebuild.md"
_SLASH_DIR = _REPO / "src" / "aelfrice" / "slash_commands"

pytestmark = pytest.mark.timeout(30)


def _subparser_names(*, include_hidden: bool) -> set[str]:
    parser = cli.build_parser(show_advanced=include_hidden)
    sub_actions = [
        a
        for a in parser._subparsers._actions  # type: ignore[union-attr]
        if a.__class__.__name__ == "_SubParsersAction"
    ]
    assert sub_actions, "cli has no subparsers"
    sub_action = cast(
        "argparse._SubParsersAction[argparse.ArgumentParser]",  # pyright: ignore[reportPrivateUsage]
        sub_actions[0],
    )
    if include_hidden:
        return set(sub_action.choices.keys())
    return {
        ca.dest
        for ca in sub_action._choices_actions  # pyright: ignore[reportPrivateUsage]
        if ca.help is not argparse.SUPPRESS
    }


def test_commands_and_slash_docs_match_cli_only_subcommands_1922() -> None:
    """#1922: COMMANDS.md and SLASH_COMMANDS.md list every CLI-only subcommand."""
    all_cmds = _subparser_names(include_hidden=True)
    visible_cmds = _subparser_names(include_hidden=False)
    hidden_cmds = all_cmds - visible_cmds
    slash_cmds = {p.stem for p in _SLASH_DIR.glob("*.md")}

    expected_visible_cli_only = sorted(visible_cmds - slash_cmds)
    expected_hidden_cli_only = sorted(hidden_cmds - slash_cmds)

    commands_text = _COMMANDS_MD.read_text(encoding="utf-8")
    intro = commands_text.splitlines()[2]
    assert "Only `migrate`, `store split`, and `unsetup` are CLI-only" not in intro
    for name in expected_visible_cli_only:
        assert f"`{name}`" in intro, f"COMMANDS.md intro missing visible CLI-only {name!r}"
    for name in expected_hidden_cli_only:
        assert f"`{name}`" in intro, f"COMMANDS.md intro missing hidden CLI-only {name!r}"

    help_section = commands_text.split("## Help flags", 1)[1].split("## ", 1)[0]
    for name in sorted(hidden_cmds):
        assert f"`{name}`" in help_section, f"COMMANDS.md Help flags missing hidden {name!r}"

    slash_text = _SLASH_COMMANDS_MD.read_text(encoding="utf-8")
    for name in expected_visible_cli_only:
        assert f"`{name}`" in slash_text, f"SLASH_COMMANDS.md missing visible CLI-only {name!r}"
    for name in expected_hidden_cli_only:
        assert f"`{name}`" in slash_text, f"SLASH_COMMANDS.md missing hidden CLI-only {name!r}"


def test_commands_md_exit_codes_match_cli_behavior_1922(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1922: argparse errors exit 2, and COMMANDS.md documents 0, 1, and 2."""
    monkeypatch.setenv("AELFRICE_DB", str(tmp_path / "memory.db"))
    monkeypatch.setenv("AELFRICE_USER_DB", str(tmp_path / "user" / "memory.db"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AELFRICE_NO_AUTO_INSTALL", "1")
    monkeypatch.setenv("AELF_NO_UPDATE_CHECK", "1")
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["search"])
    assert exc_info.value.code == 2

    with pytest.raises(SystemExit) as exc_info_bad:
        cli.main(["nosuchverb"])
    assert exc_info_bad.value.code == 2

    commands_text = _COMMANDS_MD.read_text(encoding="utf-8")
    exit_line = next(
        line for line in commands_text.splitlines() if line.startswith("- Exit codes:")
    )
    assert "`>1`" not in exit_line
    assert "`0`" in exit_line
    assert "`1`" in exit_line
    assert "`2`" in exit_line
    assert "uncaught exception" in exit_line
    assert "argparse" in exit_line


def test_rebuild_slash_command_names_session_start_compact_path_1925() -> None:
    """#1925: rebuild.md names SessionStart(source == 'compact'), not PreCompact."""
    text = _REBUILD_SLASH_MD.read_text(encoding="utf-8")
    objective = text.split("<objective>", 1)[1].split("</objective>", 1)[0]
    assert "PreCompact" not in objective
    assert "SessionStart" in objective
    assert 'source == "compact"' in objective


def test_quickstart_feedback_example_matches_lock_floor_1920(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1920: QUICKSTART.md feedback sample matches real locked/unlocked CLI output."""
    db = tmp_path / "memory.db"
    monkeypatch.setenv("AELFRICE_DB", str(db))
    monkeypatch.setenv("AELFRICE_USER_DB", str(tmp_path / "user" / "memory.db"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AELFRICE_NO_AUTO_INSTALL", "1")
    monkeypatch.setenv("AELF_NO_UPDATE_CHECK", "1")

    buf = io.StringIO()
    assert cli.main(["lock", "never push to main; use scripts/publish.sh"], out=buf) == 0
    locked_id = buf.getvalue().strip().split("locked: ", 1)[1]

    fb_buf = io.StringIO()
    assert cli.main(["feedback", locked_id, "used"], out=fb_buf) == 0
    assert (
        f"recorded used for {locked_id} but did not move it: the belief carries a user lock"
        in fb_buf.getvalue()
    )

    qs_text = _QUICKSTART_MD.read_text(encoding="utf-8")
    assert "applied used to a1f3c2d09e1b4f7a" not in qs_text
    assert (
        "recorded used for a1f3c2d09e1b4f7a but did not move it: the belief carries a user lock"
        in qs_text
    )


def test_expansion_gate_and_retrieve_v2_docstrings_and_precedence_1992(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1992: docstrings match actual BFS/gate precedence."""
    eg_doc = expansion_gate.__doc__ or ""
    assert "always run expansion" not in eg_doc
    assert "opt back into the full stack" not in eg_doc
    assert "bypass the gate" in eg_doc

    rv2_doc = retrieve_v2.__doc__ or ""
    assert "regardless of process-wide config" not in rv2_doc
    assert "AELFRICE_BFS" in rv2_doc

    monkeypatch.chdir(tmp_path)
    store = MemoryStore(str(tmp_path / "memory.db"))
    try:
        b1 = Belief(
            id="b1",
            content="alpha_widget seed belief for gate probe",
            content_hash="h1",
            alpha=1.0,
            beta=1.0,
            type=BELIEF_FACTUAL,
            lock_level=LOCK_NONE,
            locked_at=None,
            created_at="2026-04-26T00:00:00Z",
            last_retrieved_at=None,
        )
        b2 = Belief(
            id="b2",
            content="connected downstream neighbor without keyword match",
            content_hash="h2",
            alpha=1.0,
            beta=1.0,
            type=BELIEF_FACTUAL,
            lock_level=LOCK_NONE,
            locked_at=None,
            created_at="2026-04-26T00:00:00Z",
            last_retrieved_at=None,
        )
        store.insert_belief(b1)
        store.insert_belief(b2)
        store.insert_edge(Edge(src="b1", dst="b2", type=EDGE_SUPPORTS, weight=1.0))

        # 1) AELFRICE_FORCE_EXPANSION=1 alone bypasses the gate, does NOT turn BFS on.
        monkeypatch.setenv("AELFRICE_FORCE_EXPANSION", "1")
        monkeypatch.delenv("AELFRICE_BFS", raising=False)
        res_force_only = retrieve_v2(store, "alpha_widget seed")
        assert res_force_only.bfs_chains == []

        # 2) AELFRICE_FORCE_EXPANSION=1 + use_bfs=True runs BFS.
        res_force_and_arg = retrieve_v2(store, "alpha_widget seed", use_bfs=True)
        assert len(res_force_and_arg.bfs_chains) >= 1

        # 3) AELFRICE_BFS=0 overrides use_bfs=True.
        monkeypatch.setenv("AELFRICE_BFS", "0")
        res_bfs_off = retrieve_v2(store, "alpha_widget seed", use_bfs=True)
        assert res_bfs_off.bfs_chains == []
    finally:
        store.close()
