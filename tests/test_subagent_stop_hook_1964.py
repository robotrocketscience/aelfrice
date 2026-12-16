"""Tests for #1964: SubagentStop / Antigravity subagent-report capture."""
from __future__ import annotations

import io
import json
import sqlite3
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from aelfrice import cli as cli_mod
from aelfrice import feed_log, hook_subagent_stop
from aelfrice.auto_install import read_opt_outs
from aelfrice.introspect import GROUP_BY_AGENT, build_report
from aelfrice.migrate import migrate
from aelfrice.models import (
    BELIEF_FACTUAL,
    LOCK_NONE,
    LOCK_USER,
    ORIGIN_AGENT_INFERRED,
    ORIGIN_USER_STATED,
    Belief,
)
from aelfrice.replay import replay_full_equality
from aelfrice.setup import install_subagent_stop_hook, uninstall_subagent_stop_hook
from aelfrice.store import MemoryStore
from aelfrice.store_split import split_store


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("AELFRICE_DB", str(tmp_path / "memory.db"))
    monkeypatch.setenv("AELFRICE_USER_DB", str(tmp_path / "user" / "memory.db"))
    monkeypatch.setenv("AELFRICE_DOTDIR", str(tmp_path / "dotdir"))
    monkeypatch.setenv("AELFRICE_CORE_GATE_BACKGROUND", "0")
    monkeypatch.setenv("AELF_NO_UPDATE_CHECK", "1")
    monkeypatch.delenv("AELFRICE_CAPTURE_SUBAGENT_REPORTS", raising=False)
    work = tmp_path / "work"
    work.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(work)


def _init_db(db_file: Path) -> None:
    s = MemoryStore(str(db_file))
    s.close()


def _fake_slash(*_a: object, **_k: object) -> SimpleNamespace:
    return SimpleNamespace(written=(), pruned=(), dest_dir=Path("/tmp"))


def _noop() -> None:
    return None


def test_capture_subagent_reports_default_on_and_overrides(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "proj"
    cfg_dir.mkdir()
    assert hook_subagent_stop.is_capture_subagent_reports_enabled(start=cfg_dir, env={}) is True

    (cfg_dir / ".aelfrice.toml").write_text(
        "[hooks]\ncapture_subagent_reports = false\n",
        encoding="utf-8",
    )
    assert hook_subagent_stop.is_capture_subagent_reports_enabled(start=cfg_dir, env={}) is False
    assert (
        hook_subagent_stop.is_capture_subagent_reports_enabled(
            start=cfg_dir,
            env={"AELFRICE_CAPTURE_SUBAGENT_REPORTS": "1"},
        )
        is True
    )
    assert (
        hook_subagent_stop.is_capture_subagent_reports_enabled(
            start=tmp_path / "other",
            env={"AELFRICE_CAPTURE_SUBAGENT_REPORTS": "0"},
        )
        is False
    )


def test_claude_subagent_stop_captures_last_assistant_message_and_feed_log(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "memory.db"
    _init_db(db_file)

    stdout = io.StringIO()
    stderr = io.StringIO()
    payload: dict[str, object] = {
        "session_id": "sess-parent-1",
        "agent_id": "agent-42",
        "agent_type": "Explore",
        "stop_hook_active": False,
        "last_assistant_message": (
            "The authentication router normalizes tenant headers before verifying signatures. "
            "Token refresh endpoints require idempotency keys."
        ),
        "cwd": str(tmp_path / "work"),
    }
    rc = hook_subagent_stop.main(
        argv=["--host", "claude"],
        stdin=io.StringIO(json.dumps(payload)),
        stdout=stdout,
        stderr=stderr,
    )
    assert rc == 0
    assert stdout.getvalue() == ""

    s = MemoryStore(str(db_file))
    try:
        ids = s.list_belief_ids()
        assert len(ids) >= 2
        beliefs = [b for bid in ids if (b := s.get_belief(bid)) is not None]
        contents = [b.content for b in beliefs]
        assert any("normalizes tenant headers" in c for c in contents)
        for b in beliefs:
            assert b.origin == ORIGIN_AGENT_INFERRED
            assert b.lock_level == LOCK_NONE
            assert b.agent_type == "Explore"
            assert b.session_id == "sess-parent-1"

        # Verify ingest_log records assistant role and metadata, never user role.
        log_entries = [entry for bid in ids for entry in s.iter_ingest_log_for_belief(bid)]
        assert log_entries
        for entry in log_entries:
            meta = entry.get("raw_meta")
            assert isinstance(meta, dict)
            meta_dict = cast("dict[str, object]", meta)
            assert meta_dict.get("role") == "assistant"
            assert meta_dict.get("agent_type") == "Explore"

        # Full-equality replay reproduces agent_type cleanly with zero drift.
        eq = replay_full_equality(s)
        assert eq.matched >= 2
        assert eq.mismatched == 0
        assert "agent_type" not in eq.mutable_field_counts
    finally:
        s.close()

    events: list[dict[str, object]] = cast(
        "list[dict[str, object]]",
        feed_log.read_rows(feed_log.feed_path(db_file.parent)),
    )
    assert len(events) >= 2
    assert all(ev.get("source") == "subagent_stop" for ev in events)
    assert all(ev.get("agent_type") == "Explore" for ev in events)
    assert all(ev.get("session_id") == "sess-parent-1" for ev in events)


def test_claude_subagent_stop_transcript_fallback(tmp_path: Path) -> None:
    db_file = tmp_path / "memory.db"
    _init_db(db_file)
    transcript = tmp_path / "agent.jsonl"
    transcript.write_text(
        json.dumps({"type": "user", "message": {"role": "user", "content": "Inspect build"}})
        + "\n"
        + json.dumps(
            {
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": "The CMake preset sets Ninja as the default generator.",
                        }
                    ],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    payload = {
        "session_id": "sess-fallback",
        "agent_type": "code-reviewer",
        "agent_transcript_path": str(transcript),
        "cwd": str(tmp_path / "work"),
    }
    rc = hook_subagent_stop.main(
        argv=["--host", "claude"],
        stdin=io.StringIO(json.dumps(payload)),
        stdout=io.StringIO(),
        stderr=io.StringIO(),
    )
    assert rc == 0

    s = MemoryStore(str(db_file))
    try:
        beliefs = [b for bid in s.list_belief_ids() if (b := s.get_belief(bid)) is not None]
        assert any(
            "Ninja as the default generator" in b.content
            and b.agent_type == "code-reviewer"
            for b in beliefs
        )
    finally:
        s.close()


def test_antigravity_post_tool_use_invoke_subagent_and_non_matching_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file = tmp_path / "memory.db"
    _init_db(db_file)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / ".aelfrice.toml").write_text(
        '[store]\npath = ".."\n', encoding="utf-8",
    )
    monkeypatch.delenv("AELFRICE_DB")

    stdout = io.StringIO()
    ag_payload = {
        "conversationId": "conv-ag-9",
        "hookEventName": "PostToolUse",
        "toolCall": {
            "id": "tc-1",
            "name": "invoke_subagent",
            "args": {"TypeName": "research", "Prompt": "Check DB pool"},
        },
        "toolResponse": {
            "report": "Connection pools must set statement timeouts under five seconds.",
        },
        "workspacePaths": [str(workspace)],
    }
    rc = hook_subagent_stop.main(
        argv=["--host", "antigravity"],
        stdin=io.StringIO(json.dumps(ag_payload)),
        stdout=stdout,
        stderr=io.StringIO(),
    )
    assert rc == 0
    assert json.loads(stdout.getvalue()) == {}

    s = MemoryStore(str(db_file))
    try:
        beliefs = [b for bid in s.list_belief_ids() if (b := s.get_belief(bid)) is not None]
        assert len(beliefs) == 1
        assert beliefs[0].agent_type == "research"
        assert beliefs[0].session_id == "conv-ag-9"
        assert beliefs[0].origin == ORIGIN_AGENT_INFERRED
    finally:
        s.close()

    # Non-invoke_subagent PostToolUse exits 0 with {} and captures nothing new.
    stdout_other = io.StringIO()
    other_payload = {
        "conversationId": "conv-ag-9",
        "hookEventName": "PostToolUse",
        "toolCall": {"name": "search_web", "args": {"Query": "ignored"}},
        "toolResponse": {"report": "This search result should not be captured here."},
    }
    rc_other = hook_subagent_stop.main(
        argv=["--host", "antigravity"],
        stdin=io.StringIO(json.dumps(other_payload)),
        stdout=stdout_other,
        stderr=io.StringIO(),
    )
    assert rc_other == 0
    assert json.loads(stdout_other.getvalue()) == {}
    s2 = MemoryStore(str(db_file))
    try:
        assert len(s2.list_belief_ids()) == 1
    finally:
        s2.close()


def test_filter_worker_context_strips_injected_markup_and_active_locks(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "memory.db"
    user_db_file = tmp_path / "user" / "memory.db"
    user_db_file.parent.mkdir(parents=True, exist_ok=True)

    repo_lock = Belief(
        id="lockrepo01",
        content="Never run pytest locally on macOS.",
        content_hash="h_lockrepo01",
        alpha=2.0,
        beta=1.0,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_USER,
        locked_at="2026-10-01T00:00:00Z",
        created_at="2026-10-01T00:00:00Z",
        last_retrieved_at=None,
        origin=ORIGIN_USER_STATED,
    )
    user_lock = Belief(
        id="lockuser01",
        content="Always run heavy verification remotely on archon-ts.",
        content_hash="h_lockuser01",
        alpha=2.0,
        beta=1.0,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_USER,
        locked_at="2026-10-01T00:00:00Z",
        created_at="2026-10-01T00:00:00Z",
        last_retrieved_at=None,
        origin=ORIGIN_USER_STATED,
    )
    rs = MemoryStore(str(db_file))
    rs.insert_belief(repo_lock)
    rs.close()
    us = MemoryStore(str(user_db_file))
    us.insert_belief(user_lock)
    us.close()

    report = (
        "<aelfrice-worker-context>\n"
        '<belief id="lockrepo01" lock="user">Never run pytest locally on macOS.</belief>\n'
        "</aelfrice-worker-context>\n"
        "<aelfrice-locks-manifest>\n"
        "ref lockuser01: Always run heavy verification remotely on archon-ts.\n"
        "</aelfrice-locks-manifest>\n"
        "Never run pytest locally on macOS. "
        "Always run heavy verification remotely on archon-ts. "
        "The migration helper populates missing columns lazily on demand."
    )
    payload = {
        "session_id": "sess-filter",
        "agent_type": "general-purpose",
        "last_assistant_message": report,
        "cwd": str(tmp_path / "work"),
    }
    rc = hook_subagent_stop.main(
        argv=["--host", "claude"],
        stdin=io.StringIO(json.dumps(payload)),
        stdout=io.StringIO(),
        stderr=io.StringIO(),
    )
    assert rc == 0

    rs2 = MemoryStore(str(db_file))
    try:
        # Locked beliefs stay untouched (no agent corroboration accrued).
        refetched_lock = rs2.get_belief("lockrepo01")
        assert refetched_lock is not None
        assert refetched_lock.alpha == pytest.approx(2.0)

        non_locked = [
            b
            for bid in rs2.list_belief_ids()
            if (b := rs2.get_belief(bid)) is not None and b.lock_level != LOCK_USER
        ]
        assert len(non_locked) == 1
        assert "migration helper populates missing columns lazily" in non_locked[0].content
        assert "pytest locally" not in non_locked[0].content
        assert "archon-ts" not in non_locked[0].content
    finally:
        rs2.close()


def test_disabled_or_bad_payload_writes_nothing(tmp_path: Path) -> None:
    db_file = tmp_path / "memory.db"
    _init_db(db_file)

    for bad_in in ("", "{not json", "x" * 2_000_005):
        assert (
            hook_subagent_stop.main(
                argv=["--host", "claude"],
                stdin=io.StringIO(bad_in),
                stdout=io.StringIO(),
                stderr=io.StringIO(),
            )
            == 0
        )

    valid_payload = json.dumps({
        "session_id": "sess-off",
        "agent_type": "Explore",
        "last_assistant_message": "Disabled capture must not write this sentence.",
    })
    assert (
        hook_subagent_stop.main(
            argv=["--host", "claude"],
            stdin=io.StringIO(valid_payload),
            stdout=io.StringIO(),
            stderr=io.StringIO(),
            env={"AELFRICE_CAPTURE_SUBAGENT_REPORTS": "0"},
        )
        == 0
    )

    s = MemoryStore(str(db_file))
    try:
        assert s.list_belief_ids() == []
    finally:
        s.close()


@pytest.mark.timeout(30)
def test_legacy_db_agent_type_migration_store_split_and_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    legacy_db = tmp_path / "legacy.db"
    store_tmp = MemoryStore(str(legacy_db))
    store_tmp.close()

    # Simulate an older store missing `beliefs.agent_type`.
    conn = sqlite3.connect(str(legacy_db))
    try:
        conn.execute("ALTER TABLE beliefs DROP COLUMN agent_type")
        conn.commit()
    finally:
        conn.close()

    # Lazy upgrade adds agent_type without error and round-trips cleanly.
    reopened = MemoryStore(str(legacy_db))
    try:
        assert reopened.list_belief_ids() == []
        reopened.insert_belief(
            Belief(
                id="b_agent_1",
                content="Workers emit concise summaries.",
                content_hash="h_b_agent_1",
                alpha=1.0,
                beta=1.0,
                type=BELIEF_FACTUAL,
                lock_level=LOCK_NONE,
                locked_at=None,
                created_at="2026-10-01T00:00:00Z",
                last_retrieved_at=None,
                origin=ORIGIN_AGENT_INFERRED,
                agent_type="Explore",
            )
        )
        fetched = reopened.get_belief("b_agent_1")
        assert fetched is not None
        assert fetched.agent_type == "Explore"
    finally:
        reopened.close()

    # migrate() copies agent_type cleanly from source DB to fresh target DB.
    target_db = tmp_path / "migrated.db"
    mig_rep = migrate(
        legacy_path=legacy_db,
        target_path=target_db,
        project_root=tmp_path / "work",
        apply=True,
        copy_all=True,
    )
    assert mig_rep.counts.inserted_beliefs >= 1
    ms = MemoryStore(str(target_db))
    try:
        migrated_b = ms.get_belief("b_agent_1")
        assert migrated_b is not None
        assert migrated_b.agent_type == "Explore"
    finally:
        ms.close()

    # store_split preserves agent_type across marker split stores.
    monkeypatch.delenv("AELFRICE_DB", raising=False)
    repo_dir = tmp_path / "split_repo"
    sub_dir = repo_dir / "pkg"
    sub_dir.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(repo_dir)], check=True, timeout=20)
    subprocess.run(
        ["git", "-C", str(repo_dir), "config", "user.email", "test@example.com"],
        check=True,
        timeout=20,
    )
    subprocess.run(
        ["git", "-C", str(repo_dir), "config", "user.name", "Test"],
        check=True,
        timeout=20,
    )
    doc_file = sub_dir / "notes.md"
    doc_file.write_text("Note.\n", encoding="utf-8")
    (sub_dir / ".aelfrice.toml").write_text('[store]\npath = ".aelfrice"\n', encoding="utf-8")
    subprocess.run(["git", "-C", str(repo_dir), "add", "."], check=True, timeout=20)
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-q", "-m", "init"], check=True, timeout=20)

    root_store_path = repo_dir / ".git" / "aelfrice" / "memory.db"
    root_store_path.parent.mkdir(parents=True, exist_ok=True)
    srs = MemoryStore(str(root_store_path))
    try:
        srs.insert_belief(
            Belief(
                id="b_split_1",
                content="Split preserves agent_type.",
                content_hash="h_b_split_1",
                alpha=1.0,
                beta=1.0,
                type=BELIEF_FACTUAL,
                lock_level=LOCK_NONE,
                locked_at=None,
                created_at="2026-10-01T00:00:00Z",
                last_retrieved_at=None,
                session_id="sess-split",
                origin=ORIGIN_AGENT_INFERRED,
                agent_type="research",
            )
        )
        # Attach doc source metadata via onboard_sessions + ingest_log so split copies b_split_1.
        srs._conn.execute(  # type: ignore[attr-defined]
            "INSERT INTO onboard_sessions "
            "(session_id, repo_path, state, candidates_json, created_at) "
            "VALUES (?, ?, 'completed', '[]', ?)",
            ("sess-split", str(repo_dir), "2026-10-01T00:00:00Z"),
        )
        srs._conn.execute(  # type: ignore[attr-defined]
            "INSERT INTO ingest_log (id, ts, source_kind, source_path, raw_text, raw_meta, session_id, derived_belief_ids) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "il-split-1",
                "2026-10-01T00:00:00Z",
                "file",
                "doc:pkg/notes.md:p0",
                "Split preserves agent_type.",
                json.dumps({"role": "assistant", "agent_type": "research"}),
                "sess-split",
                json.dumps(["b_split_1"]),
            ),
        )
        srs._conn.commit()  # type: ignore[attr-defined]
    finally:
        srs.close()

    split_rep = split_store(repo_dir, apply=True)
    assert len(split_rep.targets) == 1
    assert split_rep.targets[0].copied.get("beliefs", 0) == 1
    folder_store_path = sub_dir / ".aelfrice" / "memory.db"
    fs = MemoryStore(str(folder_store_path))
    try:
        split_b = fs.get_belief("b_split_1")
        assert split_b is not None
        assert split_b.agent_type == "research"
    finally:
        fs.close()


def test_introspect_and_feed_cli_by_agent_and_agent_type_filter(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "memory.db"
    s = MemoryStore(str(db_file))
    try:
        for bid, text, agent, sess in (
            ("b_exp", "Explore found a retry race.", "Explore", "s1"),
            ("b_rev", "Reviewer spotted an unchecked cast.", "code-reviewer", "s1"),
            ("b_hum", "Human stated rule.", None, "s1"),
        ):
            s.insert_belief(
                Belief(
                    id=bid,
                    content=text,
                    content_hash=f"h_{bid}",
                    alpha=1.0,
                    beta=1.0,
                    type=BELIEF_FACTUAL,
                    lock_level=LOCK_NONE,
                    locked_at=None,
                    created_at="2026-10-01T00:00:00Z",
                    last_retrieved_at=None,
                    session_id=sess,
                    origin=ORIGIN_AGENT_INFERRED if agent else ORIGIN_USER_STATED,
                    agent_type=agent,
                )
            )
        report = build_report(s, group_by=GROUP_BY_AGENT)
        assert {g.label for g in report.groups} == {"Explore", "code-reviewer", "(no agent)"}
    finally:
        s.close()

    out_intro = io.StringIO()
    assert (
        cli_mod.main(
            argv=["introspect", "--by", "agent", "--agent-type", "Explore", "--json"],
            out=out_intro,
        )
        == 0
    )
    parsed_intro = json.loads(out_intro.getvalue())
    assert [g["key"] for g in parsed_intro["groups"]] == ["Explore"]
    assert parsed_intro["groups"][0]["beliefs"][0]["agent_type"] == "Explore"

    feed_log.append(
        "belief.ingested",
        db_dir=db_file.parent,
        id="b_exp",
        source="subagent_stop",
        agent_type="Explore",
        session_id="s1",
        snippet="Explore found a retry race.",
    )
    feed_log.append(
        "belief.ingested",
        db_dir=db_file.parent,
        id="b_rev",
        source="subagent_stop",
        agent_type="code-reviewer",
        session_id="s1",
        snippet="Reviewer spotted an unchecked cast.",
    )
    out_feed = io.StringIO()
    assert (
        cli_mod.main(
            argv=["feed", "--by", "agent", "--agent-type", "Explore"],
            out=out_feed,
        )
        == 0
    )
    feed_text = out_feed.getvalue()
    assert "Explore found a retry race." in feed_text
    assert "Reviewer spotted" not in feed_text


def test_setup_and_unsetup_subagent_stop_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    exe = bin_dir / "aelf-subagent-stop-hook"
    exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    exe.chmod(0o755)

    settings_path = tmp_path / "settings.json"
    res_add = install_subagent_stop_hook(settings_path, command=str(exe))
    assert res_add.installed is True
    doc = json.loads(settings_path.read_text(encoding="utf-8"))
    assert "SubagentStop" in doc["hooks"]
    assert res_add.already_present is False

    res_again = install_subagent_stop_hook(settings_path, command=str(exe))
    assert res_again.already_present is True

    res_rem = uninstall_subagent_stop_hook(
        settings_path, command_basename="aelf-subagent-stop-hook",
    )
    assert res_rem.removed == 1
    doc_after = json.loads(settings_path.read_text(encoding="utf-8"))
    assert "SubagentStop" not in doc_after.get("hooks", {})

    # Opt-out via setup --no-subagent-stop records opt-out cleanly.
    import os

    from aelfrice.setup import PACKAGE_PROGRAM_NAMES

    for prog in PACKAGE_PROGRAM_NAMES:
        p = bin_dir / prog
        p.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        p.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("AELFRICE_DOTDIR", str(tmp_path / "dotdir2"))
    monkeypatch.setenv("AELFRICE_NO_AUTO_INSTALL", "1")
    out = io.StringIO()
    monkeypatch.setattr(cli_mod, "install_slash_commands", _fake_slash)
    monkeypatch.setattr(cli_mod, "_maybe_reconcile_claude_memory_at_setup", _noop)
    rc = cli_mod.main(
        argv=[
            "setup",
            "--settings",
            str(settings_path),
            "--no-subagent-stop",
            "--no-session-start",
            "--no-stop-hook",
            "--no-transcript-ingest",
            "--no-commit-ingest",
            "--no-statusline",
        ],
        out=out,
    )
    assert rc == 0
    assert "subagent_stop" in read_opt_outs()
