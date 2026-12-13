"""Tests for #1966: elevate repeated user-origin rules across Changes A, B, and C."""
from __future__ import annotations

import io
import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import cast

import pytest

from aelfrice import hook as hook_mod
from aelfrice import hook_search_tool, reworded_restatement, supports_log
from aelfrice.ingest import ingest_jsonl_with_counts, ingest_turn_result
from aelfrice.lock_triggers import LockTrigger
from aelfrice.models import (
    BELIEF_FACTUAL,
    BELIEF_REQUIREMENT,
    CORROBORATION_SPEAKER_USER,
    LOCK_NONE,
    LOCK_USER,
    ORIGIN_AGENT_INFERRED,
    ORIGIN_USER_STATED,
    ORIGIN_USER_TRANSCRIPT,
    SUPPORT_EVIDENCE_KIND_USER_RULE_PARAPHRASE,
    Belief,
)
from aelfrice.store import MemoryStore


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
    for var in (
        "AELFRICE_REPEAT_LOCK_PROPOSAL",
        "AELFRICE_LOG_USER_REWORDED_SUPPORT",
        "AELFRICE_REINJECT_LOCKS",
        "AELFRICE_REINJECT_LOCK_TOKEN_CAP",
    ):
        monkeypatch.delenv(var, raising=False)
    work = tmp_path / "work"
    work.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(work)


# ---------------------------------------------------------------------------
# Change A: repeat-aware lock proposals in Stop hook
# ---------------------------------------------------------------------------


def test_repeat_lock_proposal_flag_defaults_and_overrides(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "proj"
    cfg_dir.mkdir()
    assert hook_mod.is_repeat_lock_proposal_enabled(start=cfg_dir, env={}) is True

    (cfg_dir / ".aelfrice.toml").write_text(
        "[stop_hook]\nrepeat_lock_proposal = false\n",
        encoding="utf-8",
    )
    assert hook_mod.is_repeat_lock_proposal_enabled(start=cfg_dir, env={}) is False
    assert (
        hook_mod.is_repeat_lock_proposal_enabled(
            start=cfg_dir, env={"AELFRICE_REPEAT_LOCK_PROPOSAL": "1"},
        )
        is True
    )
    assert (
        hook_mod.is_repeat_lock_proposal_enabled(
            start=tmp_path / "other", env={"AELFRICE_REPEAT_LOCK_PROPOSAL": "0"},
        )
        is False
    )


def test_stop_hook_proposes_repeated_earlier_session_user_rule(tmp_path: Path) -> None:
    db_file = tmp_path / "memory.db"
    rule_text = "Never run database migrations automatically in production."
    s = MemoryStore(str(db_file))
    try:
        s.insert_belief(
            Belief(
                id="b_rule_old",
                content=rule_text,
                content_hash="h_b_rule_old",
                alpha=2.0,
                beta=1.0,
                type=BELIEF_REQUIREMENT,
                lock_level=LOCK_NONE,
                locked_at=None,
                created_at="2026-10-01T00:00:00Z",
                last_retrieved_at=None,
                session_id="sess-1",
                origin=ORIGIN_USER_STATED,
            )
        )
        # Non-directive earlier fact corroborated in sess-2 must NOT be proposed.
        s.insert_belief(
            Belief(
                id="b_fact_old",
                content="The server listens on port 5432 in staging.",
                content_hash="h_b_fact_old",
                alpha=2.0,
                beta=1.0,
                type=BELIEF_FACTUAL,
                lock_level=LOCK_NONE,
                locked_at=None,
                created_at="2026-10-01T00:00:00Z",
                last_retrieved_at=None,
                session_id="sess-1",
                origin=ORIGIN_USER_STATED,
            )
        )
        s.record_corroboration(
            "b_rule_old",
            source_type="transcript_ingest",
            session_id="sess-2",
            speaker=CORROBORATION_SPEAKER_USER,
        )
        s.record_corroboration(
            "b_fact_old",
            source_type="transcript_ingest",
            session_id="sess-2",
            speaker=CORROBORATION_SPEAKER_USER,
        )

        candidates, counts = hook_mod.collect_lock_candidates_with_counts(
            s, "sess-2", env={},
        )
        cand_ids = [b.id for b in candidates]
        assert "b_rule_old" in cand_ids
        assert "b_fact_old" not in cand_ids
        assert counts["b_rule_old"] >= 2

        prompt_text = hook_mod.format_stop_prompt(candidates, session_counts=counts)
        assert "stated in 2 sessions" in prompt_text
        assert f"aelf lock '{rule_text}'" in prompt_text

        # Off-switch disables earlier-session repeat promotion.
        cands_off, _ = hook_mod.collect_lock_candidates_with_counts(
            s, "sess-2", env={"AELFRICE_REPEAT_LOCK_PROPOSAL": "0"},
        )
        assert "b_rule_old" not in [b.id for b in cands_off]
    finally:
        s.close()

    # Full Stop hook path emits the repeated-session proposal to stderr.
    stderr = io.StringIO()
    rc = hook_mod.stop(
        stdin=io.StringIO(json.dumps({"session_id": "sess-2", "cwd": str(tmp_path / "work")})),
        stdout=io.StringIO(),
        stderr=stderr,
    )
    assert rc == 0
    assert "stated in 2 sessions" in stderr.getvalue()
    assert rule_text in stderr.getvalue()


def test_stop_hook_includes_paraphrase_supported_earlier_user_rule(tmp_path: Path) -> None:
    db_file = tmp_path / "memory.db"
    s = MemoryStore(str(db_file))
    try:
        s.insert_belief(
            Belief(
                id="b_orig_rule",
                content="Always benchmark sqlite queries against production snapshots.",
                content_hash="h_b_orig_rule",
                alpha=1.0,
                beta=1.0,
                type=BELIEF_REQUIREMENT,
                lock_level=LOCK_NONE,
                locked_at=None,
                created_at="2026-10-01T00:00:00Z",
                last_retrieved_at=None,
                session_id="sess-1",
                origin=ORIGIN_USER_STATED,
            )
        )
        s.insert_belief(
            Belief(
                id="b_para_s2",
                content="Never benchmark sqlite queries without production snapshots.",
                content_hash="h_b_para_s2",
                alpha=1.0,
                beta=1.0,
                type=BELIEF_REQUIREMENT,
                lock_level=LOCK_NONE,
                locked_at=None,
                created_at="2026-10-02T00:00:00Z",
                last_retrieved_at=None,
                session_id="sess-2",
                origin=ORIGIN_USER_TRANSCRIPT,
            )
        )
        s.record_support_evidence(
            "b_para_s2",
            "b_orig_rule",
            kind=SUPPORT_EVIDENCE_KIND_USER_RULE_PARAPHRASE,
            target_sentence_index=0,
            supporter_session_id="sess-2",
            supporter_ingest_log_id=None,
            matched_span="Always benchmark sqlite queries against production snapshots.",
            applied=False,
        )
        cands, counts = hook_mod.collect_lock_candidates_with_counts(s, "sess-2", env={})
        assert "b_orig_rule" in [b.id for b in cands]
        assert counts["b_orig_rule"] == 2
    finally:
        s.close()


# ---------------------------------------------------------------------------
# Change B: log-only user-origin paraphrase matching (OFF by default)
# ---------------------------------------------------------------------------


def test_user_rule_paraphrase_flag_default_off_and_overrides(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "proj"
    cfg_dir.mkdir()
    assert supports_log.is_user_reworded_support_log_enabled(start=cfg_dir, env={}) is False

    (cfg_dir / ".aelfrice.toml").write_text(
        "[ingest]\nlog_user_reworded_support = true\n",
        encoding="utf-8",
    )
    assert supports_log.is_user_reworded_support_log_enabled(start=cfg_dir, env={}) is True
    assert (
        supports_log.is_user_reworded_support_log_enabled(
            start=cfg_dir, env={"AELFRICE_LOG_USER_REWORDED_SUPPORT": "0"},
        )
        is False
    )


def test_match_user_rule_paraphrase_and_safety_guards() -> None:
    hit = reworded_restatement.match_user_rule_paraphrase(
        "Always run database migrations locally in a transaction.",
        "Ensure database migrations always run locally in one transaction.",
    )
    assert hit is not None
    assert hit.rule == reworded_restatement.RULE_USER_PARAPHRASE

    # Polarity reversal must never match.
    assert (
        reworded_restatement.match_user_rule_paraphrase(
            "Never run database migrations without backups.",
            "Always run database migrations automatically.",
        )
        is None
    )
    # Direction reversal ("before" vs "after") must never match.
    assert (
        reworded_restatement.match_user_rule_paraphrase(
            "Always run linter checks before committing changes.",
            "Always run linter checks after committing changes.",
        )
        is None
    )
    # Numeric/value mismatch ("8080" vs "9090") must never match.
    assert (
        reworded_restatement.match_user_rule_paraphrase(
            "Always bind dev metrics server on port 8080.",
            "Always bind dev metrics server on port 9090.",
        )
        is None
    )


def test_log_user_reworded_support_logs_applied_zero_during_ingest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file = tmp_path / "memory.db"
    s = MemoryStore(str(db_file))
    try:
        s.insert_belief(
            Belief(
                id="b_user_target",
                content="Never deploy untested schema migrations directly into production clusters.",
                content_hash="h_b_user_target",
                alpha=1.0,
                beta=1.0,
                type=BELIEF_REQUIREMENT,
                lock_level=LOCK_NONE,
                locked_at=None,
                created_at="2026-10-01T00:00:00Z",
                last_retrieved_at=None,
                session_id="sess-earlier",
                origin=ORIGIN_USER_STATED,
            )
        )
        # Non-user target must be ignored by user-rule paraphrase matcher.
        s.insert_belief(
            Belief(
                id="b_agent_ignored",
                content="Never deploy untested schema migrations without backups.",
                content_hash="h_b_agent_ignored",
                alpha=1.0,
                beta=1.0,
                type=BELIEF_REQUIREMENT,
                lock_level=LOCK_NONE,
                locked_at=None,
                created_at="2026-10-01T00:00:00Z",
                last_retrieved_at=None,
                session_id="sess-earlier",
                origin=ORIGIN_AGENT_INFERRED,
            )
        )
        # With default OFF, ingest_jsonl writes zero user_rule_paraphrase rows.
        jsonl_off = tmp_path / "turns_off.jsonl"
        jsonl_off.write_text(
            json.dumps(
                {
                    "role": "user",
                    "session_id": "sess-off",
                    "text": "Do not deploy untested schema migrations directly into production clusters.",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        ingest_jsonl_with_counts(s, jsonl_off)
        before_target = s.get_belief("b_user_target")
        assert before_target is not None
        alpha_before = before_target.alpha
    finally:
        s.close()

    conn0 = sqlite3.connect(str(db_file))
    try:
        rows0 = conn0.execute(
            "SELECT kind, applied FROM belief_support_evidence WHERE kind = ?",
            (SUPPORT_EVIDENCE_KIND_USER_RULE_PARAPHRASE,),
        ).fetchall()
        assert rows0 == []
    finally:
        conn0.close()

    # Enable Change B via env override and ingest a paraphrased user rule in a new session.
    monkeypatch.setenv("AELFRICE_LOG_USER_REWORDED_SUPPORT", "1")
    jsonl_on = tmp_path / "turns_on.jsonl"
    jsonl_on.write_text(
        json.dumps(
            {
                "role": "user",
                "session_id": "sess-later",
                "text": "Never deploy or push untested schema migrations directly into production clusters.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    s2 = MemoryStore(str(db_file))
    try:
        ingest_jsonl_with_counts(s2, jsonl_on)
        after_target = s2.get_belief("b_user_target")
        assert after_target is not None
        assert after_target.alpha == pytest.approx(alpha_before)
        assert after_target.lock_level == LOCK_NONE

        # Same-session user rule repeat is skipped by Change B (needs an earlier session).
        same_db = tmp_path / "same_sess.db"
        same_s = MemoryStore(str(same_db))
        try:
            same_s.insert_belief(
                Belief(
                    id="b_same_s1",
                    content="Never deploy untested schema migrations into production clusters.",
                    content_hash="h_b_same_s1",
                    alpha=1.0,
                    beta=1.0,
                    type=BELIEF_REQUIREMENT,
                    lock_level=LOCK_NONE,
                    locked_at=None,
                    created_at="2026-10-01T00:00:00Z",
                    last_retrieved_at=None,
                    session_id="sess-same",
                    origin=ORIGIN_USER_STATED,
                )
            )
            turn_same = ingest_turn_result(
                same_s,
                "Never deploy untested schema migrations directly into production clusters.",
                source="transcript",
                session_id="sess-same",
                role="user",
            )
            sup_pairs: list[tuple[str, str]] = list(turn_same.sources)
            assert supports_log.log_user_reworded_support(same_s, sup_pairs) == 0
        finally:
            same_s.close()
    finally:
        s2.close()

    conn1 = sqlite3.connect(str(db_file))
    try:
        rows1 = conn1.execute(
            "SELECT target_id, supporter_session_id, kind, applied "
            "FROM belief_support_evidence WHERE kind = ?",
            (SUPPORT_EVIDENCE_KIND_USER_RULE_PARAPHRASE,),
        ).fetchall()
        assert (
            "b_user_target",
            "sess-later",
            SUPPORT_EVIDENCE_KIND_USER_RULE_PARAPHRASE,
            0,
        ) in rows1
        assert "b_agent_ignored" not in {row[0] for row in rows1}
        assert all(row[3] == 0 for row in rows1)
    finally:
        conn1.close()


# ---------------------------------------------------------------------------
# Change C: pre-edit / non-search Bash unconditional lock reinjection
# ---------------------------------------------------------------------------


def test_reinject_locks_config_and_token_cap(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "proj"
    cfg_dir.mkdir()
    assert hook_search_tool.is_reinject_locks_enabled(start=cfg_dir, env={}) is True
    assert hook_search_tool.reinject_lock_token_cap(start=cfg_dir, env={}) == 300

    (cfg_dir / ".aelfrice.toml").write_text(
        "[search_tool_hook]\nreinject_locks = false\nreinject_lock_token_cap = 120\n",
        encoding="utf-8",
    )
    assert hook_search_tool.is_reinject_locks_enabled(start=cfg_dir, env={}) is False
    assert hook_search_tool.reinject_lock_token_cap(start=cfg_dir, env={}) == 120
    assert (
        hook_search_tool.is_reinject_locks_enabled(
            start=cfg_dir, env={"AELFRICE_REINJECT_LOCKS": "1"},
        )
        is True
    )
    assert (
        hook_search_tool.reinject_lock_token_cap(
            start=cfg_dir, env={"AELFRICE_REINJECT_LOCK_TOKEN_CAP": "75"},
        )
        == 75
    )


def _seed_locks(db_file: Path) -> None:
    trig = LockTrigger(actions=("*.py",)).to_json()
    s = MemoryStore(str(db_file))
    try:
        for bid, text, trig_json in (
            (
                "lock_trig_py",
                "Action lock: run ruff before saving Python files.",
                trig,
            ),
            (
                "lock_archon_pytest",
                "Never run pytest locally on macOS; run remote verification on archon-ts.",
                None,
            ),
            (
                "lock_basilisk_units",
                "Every Basilisk numeric assignment needs a trailing bracketed unit comment.",
                None,
            ),
            (
                "lock_unrelated_docker",
                "Always pin Ubuntu base image digests in production Dockerfiles.",
                None,
            ),
        ):
            s.insert_belief(
                Belief(
                    id=bid,
                    content=text,
                    content_hash=f"h_{bid}",
                    alpha=2.0,
                    beta=1.0,
                    type=BELIEF_REQUIREMENT,
                    lock_level=LOCK_USER,
                    locked_at="2026-10-01T00:00:00Z",
                    created_at="2026-10-01T00:00:00Z",
                    last_retrieved_at=None,
                    origin=ORIGIN_USER_STATED,
                    lock_trigger=trig_json,
                )
            )
    finally:
        s.close()


def _extract_context(raw_stdout: str, *, host: str = "claude") -> str:
    parsed = cast("dict[str, object]", json.loads(raw_stdout))
    if host == "antigravity":
        return str(parsed["reason"])
    hs = cast("dict[str, object]", parsed["hookSpecificOutput"])
    return str(hs["additionalContext"])


def test_edit_and_non_search_bash_reinject_relevant_unconditional_locks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file = tmp_path / "memory.db"
    _seed_locks(db_file)

    # 1. Claude Edit tool: matches action-triggered lock + relevant Basilisk unconditional lock.
    out_edit = io.StringIO()
    edit_payload = {
        "session_id": "s-edit",
        "cwd": str(tmp_path / "work"),
        "tool_name": "Edit",
        "tool_input": {
            "file_path": "src/basilisk_sim.py",
            "old_string": "mass = 10.0",
            "new_string": "mass = 12.0  # Basilisk numeric assignment",
        },
    }
    rc = hook_search_tool.main(
        argv=["--host", "claude"],
        stdin=io.StringIO(json.dumps(edit_payload)),
        stdout=out_edit,
        stderr=io.StringIO(),
    )
    assert rc == 0
    ctx_edit = _extract_context(out_edit.getvalue())
    assert "lock_trig_py" in ctx_edit
    assert "lock_basilisk_units" in ctx_edit
    assert "lock_unrelated_docker" not in ctx_edit

    # 2. Non-search Bash tool: matches pytest/archon-ts unconditional lock.
    out_bash = io.StringIO()
    bash_payload = {
        "session_id": "s-bash",
        "cwd": str(tmp_path / "work"),
        "tool_name": "Bash",
        "tool_input": {"command": "uv run pytest tests/test_smoke.py"},
    }
    rc_b = hook_search_tool.main(
        argv=["--host", "claude"],
        stdin=io.StringIO(json.dumps(bash_payload)),
        stdout=out_bash,
        stderr=io.StringIO(),
    )
    assert rc_b == 0
    ctx_bash = _extract_context(out_bash.getvalue())
    assert "lock_archon_pytest" in ctx_bash
    assert "lock_unrelated_docker" not in ctx_bash

    # 3. Antigravity edit_file tool also reinjects relevant unconditional locks.
    out_ag = io.StringIO()
    ag_edit_payload = {
        "conversationId": "conv-ag-edit",
        "hookEventName": "PreToolUse",
        "cwd": str(tmp_path / "work"),
        "toolCall": {
            "name": "edit_file",
            "args": {
                "TargetFile": "src/basilisk_sim.py",
                "ReplacementContent": "Basilisk numeric assignment",
            },
        },
    }
    rc_ag = hook_search_tool.main(
        argv=["--host", "antigravity"],
        stdin=io.StringIO(json.dumps(ag_edit_payload)),
        stdout=out_ag,
        stderr=io.StringIO(),
    )
    assert rc_ag == 0
    ctx_ag = _extract_context(out_ag.getvalue(), host="antigravity")
    assert "lock_basilisk_units" in ctx_ag

    # 4. Token cap suppresses unconditional locks when budget is tight (e.g., 10 tokens).
    # Action-triggered locks still fire while unconditional locks exceeding the cap are omitted.
    monkeypatch.setenv("AELFRICE_REINJECT_LOCK_TOKEN_CAP", "10")
    out_cap = io.StringIO()
    rc_cap = hook_search_tool.main(
        argv=["--host", "claude"],
        stdin=io.StringIO(json.dumps(bash_payload)),
        stdout=out_cap,
        stderr=io.StringIO(),
    )
    assert rc_cap == 0
    ctx_cap = _extract_context(out_cap.getvalue())
    assert "lock_trig_py" in ctx_cap
    assert "lock_archon_pytest" not in ctx_cap

    # 5. Off-switch suppresses unconditional locks while preserving action-triggered locks.
    monkeypatch.delenv("AELFRICE_REINJECT_LOCK_TOKEN_CAP", raising=False)
    monkeypatch.setenv("AELFRICE_REINJECT_LOCKS", "0")
    out_off = io.StringIO()
    rc_off = hook_search_tool.main(
        argv=["--host", "claude"],
        stdin=io.StringIO(json.dumps(edit_payload)),
        stdout=out_off,
        stderr=io.StringIO(),
    )
    assert rc_off == 0
    ctx_off = _extract_context(out_off.getvalue())
    assert "lock_trig_py" in ctx_off
    assert "lock_basilisk_units" not in ctx_off


@pytest.mark.timeout(45)
def test_non_search_bash_reinject_keeps_light_import_graph(tmp_path: Path) -> None:
    db_file = tmp_path / "memory.db"
    _seed_locks(db_file)
    probe = (
        "import io, json, sys\n"
        "from aelfrice import hook_search_tool\n"
        "hook_search_tool.main("
        "argv=['--host', 'claude'], "
        f"stdin=io.StringIO(json.dumps({{'tool_name': 'Bash', 'cwd': {str(tmp_path)!r}, "
        "'tool_input': {'command': 'pytest tests/'}})), "
        "stdout=io.StringIO(), stderr=io.StringIO())\n"
        "assert 'aelfrice.session_ring' not in sys.modules\n"
        "assert 'aelfrice.retrieval' not in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
