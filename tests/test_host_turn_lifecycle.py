"""Multi-step cross-host turn-lifecycle contract tests (regression audit #2189).

Exercises SessionStart -> Prompt 1 (hook + transcript-logger) -> tool loop
(search-first block -> Antigravity continuation PreInvocation beyond
DUP_WINDOW_SECONDS -> search-first retry allow -> prohibitive lock guard ->
subagent spawn & capture on Claude/Antigravity) -> Stop -> compaction restore
-> Prompt 2 across all three supported hosts (`claude`, `codex`, `antigravity`).

Asserts stdout schema, empty stderr, exit codes, `turns.jsonl` user row count,
`hook_audit.jsonl` row count, and `injection_events` DB row count on every step
so continuation re-injection or turn-duplication bugs cannot hide behind discarded
return values.
"""
from __future__ import annotations

import io
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import aelfrice.auto_install as auto_install
import aelfrice.hook as hook
import aelfrice.hook_agent_context as agent_context_hook
import aelfrice.hook_search_tool as search_hook
import aelfrice.hook_subagent_stop as subagent_stop_hook
import aelfrice.setup as setup_mod
import aelfrice.transcript_logger as transcript_logger
from aelfrice.models import (
    BELIEF_FACTUAL,
    LOCK_NONE,
    LOCK_USER,
    ORIGIN_AGENT_INFERRED,
    ORIGIN_USER_STATED,
    Belief,
)
from aelfrice.store import MemoryStore


def _seed(db: Path) -> None:
    st = MemoryStore(str(db))
    try:
        st.insert_belief(
            Belief(
                id="LIFE_L1_001",
                content="alpha_gateway uses token bucket rate limiting in proxy.",
                content_hash="h_life_l1_001",
                alpha=1.0,
                beta=1.0,
                type=BELIEF_FACTUAL,
                lock_level=LOCK_NONE,
                locked_at=None,
                created_at="2026-04-27T00:00:00Z",
                last_retrieved_at=None,
                origin=ORIGIN_AGENT_INFERRED,
            )
        )
        st.insert_belief(
            Belief(
                id="LIFE_L0_002",
                content="Never edit billing_ledger_schema without a migration.",
                content_hash="h_life_l0_002",
                alpha=9.0,
                beta=0.5,
                type=BELIEF_FACTUAL,
                lock_level=LOCK_USER,
                locked_at="2026-04-27T00:00:00Z",
                created_at="2026-04-27T00:00:00Z",
                last_retrieved_at=None,
                origin=ORIGIN_USER_STATED,
            )
        )
    finally:
        st.close()


def _setup_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, Path, Path, Path]:
    home = tmp_path / "home"
    (home / ".claude").mkdir(parents=True)
    (home / ".codex").mkdir(parents=True)
    (home / ".gemini" / "config").mkdir(parents=True)
    work = tmp_path / "work"
    work.mkdir()
    db = tmp_path / "memory.db"
    tdir = tmp_path / "transcripts"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home / ".claude"))
    monkeypatch.setenv("CODEX_HOME", str(home / ".codex"))
    monkeypatch.setenv("ANTIGRAVITY_HOME", str(home / ".gemini" / "config"))
    monkeypatch.setenv("AELFRICE_DB", str(db))
    monkeypatch.setenv("AELFRICE_TRANSCRIPTS_DIR", str(tdir))
    monkeypatch.setenv("AELF_NO_UPDATE_CHECK", "1")
    monkeypatch.setenv("AELF_NO_GIT_HOOK_INSTALL", "1")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    dotdir = home / ".aelfrice"
    monkeypatch.setattr(auto_install, "AELFRICE_DOTDIR", dotdir)
    monkeypatch.setattr(auto_install, "OPT_OUT_PATH", dotdir / "opt-out-hooks.json")
    monkeypatch.setattr(auto_install, "STAMP_PATH", dotdir / "installed-manifest-version")
    monkeypatch.setattr(setup_mod, "USER_SETTINGS_PATH", home / ".claude" / "settings.json")
    monkeypatch.setattr(
        setup_mod, "SLASH_COMMANDS_DIR_DEFAULT", home / ".claude" / "commands" / "aelf",
    )
    _seed(db)
    return home, work, db, tdir


def _audit_ups_count(db: Path) -> int:
    audit_path = hook._audit_path_for_db(db)
    if not audit_path.exists():
        return 0
    return sum(
        1 for row in hook.read_hook_audit(audit_path)
        if row.get("hook") == hook.AUDIT_HOOK_USER_PROMPT_SUBMIT
    )


def _audit_total_count(db: Path) -> int:
    audit_path = hook._audit_path_for_db(db)
    return len(hook.read_hook_audit(audit_path)) if audit_path.exists() else 0


def _inj_count(db: Path) -> int:
    with sqlite3.connect(str(db)) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM injection_events").fetchone()[0])


def _turns_rows(tdir: Path) -> list[dict[str, object]]:
    tf = tdir / transcript_logger.TURNS_FILENAME
    if not tf.exists():
        return []
    return [
        json.loads(line)
        for line in tf.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _prompt_payload(
    host: str, sid: str, work: Path, prompt: str, *, inv: int | None = None,
) -> dict[str, object]:
    if host == "antigravity":
        payload: dict[str, object] = {
            "conversationId": sid,
            "hookEventName": "PreInvocation",
            "lastUserInput": prompt,
            "workspacePaths": [str(work)],
        }
        if inv is not None:
            payload["invocationNum"] = inv
        return payload
    return {
        "session_id": sid,
        "hook_event_name": "UserPromptSubmit",
        "prompt": prompt,
        "cwd": str(work),
        "prompt_id": f"{sid}-{abs(hash((prompt, inv)))}",
    }


def _session_start_payload(
    host: str, sid: str, work: Path, *, source: str = "startup",
) -> dict[str, object]:
    if host == "antigravity":
        return {
            "conversationId": sid,
            "hookEventName": "SessionStart",
            "workspacePaths": [str(work)],
            "source": source,
        }
    return {
        "session_id": sid,
        "hook_event_name": "SessionStart",
        "cwd": str(work),
        "source": source,
    }


def _stop_payload(host: str, sid: str, work: Path) -> dict[str, object]:
    if host == "antigravity":
        return {
            "conversationId": sid,
            "hookEventName": "Stop",
            "workspacePaths": [str(work)],
        }
    return {
        "session_id": sid,
        "hook_event_name": "Stop",
        "cwd": str(work),
        "stop_hook_active": False,
        "last_assistant_message": "Checked proxy rate limiter and avoided schema edits.",
    }


def _extract_injected_text(host: str, raw_stdout: str) -> str:
    if host == "antigravity":
        doc = json.loads(raw_stdout)
        assert isinstance(doc, dict)
        steps = doc.get("injectSteps", [])
        if not steps:
            return ""
        return str(steps[0]["systemMessage"]["systemMessage"])
    return raw_stdout


@pytest.mark.parametrize("host", ("claude", "codex", "antigravity"))
def test_multi_step_turn_lifecycle_across_all_hosts(
    host: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end turn lifecycle contract across claude, codex, and antigravity."""
    _home, work, db, tdir = _setup_sandbox(tmp_path, monkeypatch)
    sid = f"life-{host}"

    # 1. SessionStart
    ss_out, ss_err = io.StringIO(), io.StringIO()
    assert hook.main_session_start(
        argv=["--host", host],
        stdin=io.StringIO(json.dumps(_session_start_payload(host, sid, work))),
        stdout=ss_out,
        stderr=ss_err,
    ) == 0
    assert ss_err.getvalue() == ""
    assert "<aelfrice-baseline>" in _extract_injected_text(host, ss_out.getvalue())

    # 2. Prompt 1: hook + transcript_logger
    p1 = "Inspect repository layout overview"
    p1_out, p1_err = io.StringIO(), io.StringIO()
    assert hook.main(
        argv=["--host", host],
        stdin=io.StringIO(json.dumps(_prompt_payload(host, sid, work, p1, inv=0))),
        stdout=p1_out,
        stderr=p1_err,
    ) == 0
    assert p1_err.getvalue() == ""
    assert "<aelfrice-memory>" in _extract_injected_text(host, p1_out.getvalue())
    audit_after_p1 = _audit_ups_count(db)
    audit_total_p1 = _audit_total_count(db)
    inj_after_p1 = _inj_count(db)
    assert audit_after_p1 == 1
    assert inj_after_p1 >= 1

    tl1_out, tl1_err = io.StringIO(), io.StringIO()
    assert transcript_logger.main(
        argv=["--host", host],
        stdin=io.StringIO(json.dumps(_prompt_payload(host, sid, work, p1, inv=0))),
        stdout=tl1_out,
        stderr=tl1_err,
    ) == 0
    assert tl1_err.getvalue() == ""
    if host == "antigravity":
        assert json.loads(tl1_out.getvalue()) == {}
    rows = _turns_rows(tdir)
    user_rows = [r for r in rows if r.get("role") == "user"]
    assert len(user_rows) == 1
    assert user_rows[0]["text"] == p1

    # 3. Search-first deny on first search call
    if host == "claude":
        search_payload: dict[str, object] = {
            "session_id": sid,
            "hook_event_name": "PreToolUse",
            "tool_name": "Grep",
            "tool_input": {"pattern": "alpha_gateway", "path": str(work)},
            "cwd": str(work),
        }
    elif host == "codex":
        search_payload = {
            "session_id": sid,
            "hook_event_name": "PreToolUse",
            "tool_name": "Bash",
            "tool_input": {"command": f"rg -n alpha_gateway {work}"},
            "cwd": str(work),
        }
    else:
        search_payload = {
            "conversationId": sid,
            "hookEventName": "PreToolUse",
            "toolCall": {"id": "tc-s1", "name": "grep_search", "args": {"Query": "alpha_gateway"}},
        }

    s1_out, s1_err = io.StringIO(), io.StringIO()
    assert search_hook.main(
        argv=["--host", host],
        stdin=io.StringIO(json.dumps(search_payload)),
        stdout=s1_out,
        stderr=s1_err,
    ) == 0
    assert s1_err.getvalue() == ""
    s1_doc = json.loads(s1_out.getvalue())
    if host == "antigravity":
        assert s1_doc["decision"] == "deny"
        assert "alpha_gateway uses token bucket" in str(s1_doc["reason"])
    else:
        assert s1_doc["hookSpecificOutput"]["permissionDecision"] == "deny"
        assert "alpha_gateway uses token bucket" in s1_doc["hookSpecificOutput"]["additionalContext"]

    # 4. Antigravity continuation PreInvocation beyond DUP_WINDOW_SECONDS must no-op cleanly
    if host == "antigravity":
        old_ts = (datetime.now(timezone.utc) - timedelta(seconds=60)).strftime("%Y-%m-%dT%H:%M:%SZ")
        rows[0]["ts"] = old_ts
        (tdir / transcript_logger.TURNS_FILENAME).write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8",
        )

        cont_h_out, cont_h_err = io.StringIO(), io.StringIO()
        assert hook.main(
            argv=["--host", "antigravity"],
            stdin=io.StringIO(json.dumps(_prompt_payload(host, sid, work, p1, inv=1))),
            stdout=cont_h_out,
            stderr=cont_h_err,
        ) == 0
        assert cont_h_err.getvalue() == ""
        assert json.loads(cont_h_out.getvalue()) == {}
        assert _audit_ups_count(db) == audit_after_p1
        assert _audit_total_count(db) == audit_total_p1
        assert _inj_count(db) == inj_after_p1

        cont_tl_out, cont_tl_err = io.StringIO(), io.StringIO()
        assert transcript_logger.main(
            argv=["--host", "antigravity"],
            stdin=io.StringIO(json.dumps(_prompt_payload(host, sid, work, p1, inv=1))),
            stdout=cont_tl_out,
            stderr=cont_tl_err,
        ) == 0
        assert cont_tl_err.getvalue() == ""
        assert json.loads(cont_tl_out.getvalue()) == {}
        assert len([r for r in _turns_rows(tdir) if r.get("role") == "user"]) == 1

    # 5. Search-first retry is allowed on all 3 hosts
    s2_out, s2_err = io.StringIO(), io.StringIO()
    assert search_hook.main(
        argv=["--host", host],
        stdin=io.StringIO(json.dumps(search_payload)),
        stdout=s2_out,
        stderr=s2_err,
    ) == 0
    assert s2_err.getvalue() == ""
    s2_doc = json.loads(s2_out.getvalue())
    if host == "antigravity":
        assert s2_doc["decision"] == "allow"
    else:
        assert "permissionDecision" not in s2_doc["hookSpecificOutput"]

    # 6. Subagent spawn & final report capture on Claude & Antigravity
    if host in ("claude", "antigravity"):
        if host == "claude":
            spawn_payload: dict[str, object] = {
                "session_id": sid,
                "hook_event_name": "PreToolUse",
                "tool_name": "Agent",
                "tool_input": {"prompt": "Verify proxy limits"},
                "cwd": str(work),
            }
            stop_sub_payload: dict[str, object] = {
                "session_id": sid,
                "hook_event_name": "SubagentStop",
                "agent_type": "research",
                "last_assistant_message": "Subagent confirmed proxy burst limit equals 64 tokens.",
                "cwd": str(work),
            }
        else:
            spawn_payload = {
                "conversationId": sid,
                "hookEventName": "PreToolUse",
                "toolCall": {
                    "id": "tc-agent",
                    "name": "invoke_subagent",
                    "args": {"TypeName": "research", "Prompt": "Verify proxy limits"},
                },
            }
            stop_sub_payload = {
                "conversationId": sid,
                "hookEventName": "PostToolUse",
                "toolCall": {
                    "id": "tc-agent",
                    "name": "invoke_subagent",
                    "args": {"TypeName": "research", "Prompt": "Verify proxy limits"},
                },
                "toolResponse": {
                    "report": "Subagent confirmed proxy burst limit equals 64 tokens.",
                },
                "cwd": str(work),
            }

        ac_out, ac_err = io.StringIO(), io.StringIO()
        assert agent_context_hook.main(
            argv=["--host", host],
            stdin=io.StringIO(json.dumps(spawn_payload)),
            stdout=ac_out,
            stderr=ac_err,
        ) == 0
        assert ac_err.getvalue() == ""
        ac_doc = json.loads(ac_out.getvalue())
        if host == "antigravity":
            assert ac_doc["decision"] == "allow"
            rewritten = str(ac_doc["overwrite"]["Prompt"])
        else:
            rewritten = str(ac_doc["hookSpecificOutput"]["updatedInput"]["prompt"])
        assert "Never edit billing_ledger_schema" in rewritten
        assert "token bucket rate limiting" not in rewritten

        ssub_out, ssub_err = io.StringIO(), io.StringIO()
        assert subagent_stop_hook.main(
            argv=["--host", host],
            stdin=io.StringIO(json.dumps(stop_sub_payload)),
            stdout=ssub_out,
            stderr=ssub_err,
        ) == 0
        assert ssub_err.getvalue() == ""
        if host == "antigravity":
            assert json.loads(ssub_out.getvalue()) == {}

    # 7. Stop hook & transcript_logger Stop
    st_h_out, st_h_err = io.StringIO(), io.StringIO()
    assert hook.main_stop(
        argv=["--host", host],
        stdin=io.StringIO(json.dumps(_stop_payload(host, sid, work))),
        stdout=st_h_out,
        stderr=st_h_err,
    ) == 0
    if host in ("claude", "antigravity"):
        assert "Traceback" not in st_h_err.getvalue()
        assert "<aelfrice-session-end>" in st_h_err.getvalue()
        assert "proxy burst limit" in st_h_err.getvalue()
    else:
        assert st_h_err.getvalue() == ""
    if host == "antigravity":
        assert json.loads(st_h_out.getvalue()) == {}

    st_tl_out, st_tl_err = io.StringIO(), io.StringIO()
    assert transcript_logger.main(
        argv=["--host", host],
        stdin=io.StringIO(json.dumps(_stop_payload(host, sid, work))),
        stdout=st_tl_out,
        stderr=st_tl_err,
    ) == 0
    assert st_tl_err.getvalue() == ""
    if host == "antigravity":
        assert json.loads(st_tl_out.getvalue()) == {}

    # 8. Compaction one-shot restore + mid-turn continuation on Antigravity
    pc_err = io.StringIO()
    assert hook.pre_compact(
        stdin=io.StringIO(json.dumps(
            {"conversationId": sid} if host == "antigravity" else {"session_id": sid, "trigger": "auto"},
        )),
        stdout=io.StringIO(),
        stderr=pc_err,
    ) == 0
    assert pc_err.getvalue() == ""

    comp_out, comp_err = io.StringIO(), io.StringIO()
    assert hook.main_session_start(
        argv=["--host", host],
        stdin=io.StringIO(json.dumps(_session_start_payload(host, sid, work, source="compact"))),
        stdout=comp_out,
        stderr=comp_err,
    ) == 0
    assert comp_err.getvalue() == ""
    assert "<aelfrice-baseline>" in _extract_injected_text(host, comp_out.getvalue())

    if host == "antigravity":
        reinj_out, reinj_err = io.StringIO(), io.StringIO()
        assert hook.main(
            argv=["--host", "antigravity"],
            stdin=io.StringIO(json.dumps(_prompt_payload(host, sid, work, p1, inv=2))),
            stdout=reinj_out,
            stderr=reinj_err,
        ) == 0
        assert reinj_err.getvalue() == ""
        assert "<aelfrice-memory>" in _extract_injected_text(host, reinj_out.getvalue())

        post_reinj_out = io.StringIO()
        assert hook.main(
            argv=["--host", "antigravity"],
            stdin=io.StringIO(json.dumps(_prompt_payload(host, sid, work, p1, inv=3))),
            stdout=post_reinj_out,
            stderr=io.StringIO(),
        ) == 0
        assert json.loads(post_reinj_out.getvalue()) == {}

    # 9. Prompt 2 injects cleanly and appends exactly one more user turn
    p2 = "Review second gateway timeout policy"
    p2_out, p2_err = io.StringIO(), io.StringIO()
    assert hook.main(
        argv=["--host", host],
        stdin=io.StringIO(json.dumps(_prompt_payload(host, sid, work, p2, inv=0))),
        stdout=p2_out,
        stderr=p2_err,
    ) == 0
    assert p2_err.getvalue() == ""
    assert "<aelfrice-memory>" in _extract_injected_text(host, p2_out.getvalue())

    tl2_out, tl2_err = io.StringIO(), io.StringIO()
    assert transcript_logger.main(
        argv=["--host", host],
        stdin=io.StringIO(json.dumps(_prompt_payload(host, sid, work, p2, inv=0))),
        stdout=tl2_out,
        stderr=tl2_err,
    ) == 0
    assert tl2_err.getvalue() == ""
    final_user_rows = [r for r in _turns_rows(tdir) if r.get("role") == "user"]
    assert [r["text"] for r in final_user_rows] == [p1, p2]

    expected_audit = 3 if host == "antigravity" else 2
    assert _audit_ups_count(db) == expected_audit
