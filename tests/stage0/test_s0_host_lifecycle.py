"""Stage 0 host-adapter lifecycle smoke tests for Codex & Antigravity (#2189).

Verifies the sealed console binaries with native Codex and Antigravity hook
payloads so continuation bugs (redundant PreInvocation injection or duplicate
turns.jsonl rows) fail directly in Stage 0 / nightly-canary.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
from pathlib import Path

import _s0 as s  # pyright: ignore[reportMissingImports]
import pytest

pytestmark = pytest.mark.timeout(600)


def _fire_bin(
    c: s.Case, binary: str, host: str, payload: dict[str, object],
) -> subprocess.CompletedProcess[str]:
    return c.run_cmd(
        [str(s.BIN / binary), "--host", host],
        stdin=json.dumps(payload),
    )


def _inj_count(db: Path) -> int:
    with sqlite3.connect(str(db)) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM injection_events").fetchone()[0])


def _turns_user_rows(c: s.Case) -> list[dict[str, object]]:
    return [r for r in s.jsonl(c.tx / "turns.jsonl") if r.get("role") == "user"]


@pytest.mark.stage0_case("S0-04")
def test_s0_antigravity_continuation_does_not_reinject_or_duplicate_turns(
    run: s.RunFolder,
) -> None:
    c = run.case("s0_ag_life").seeded()
    sid = "s0-ag-1"

    ss = _fire_bin(
        c,
        "aelf-session-start-hook",
        "antigravity",
        {
            "conversationId": sid,
            "hookEventName": "SessionStart",
            "workspacePaths": [str(c.work)],
            "source": "startup",
        },
    )
    assert ss.returncode == 0, ss.stderr
    assert ss.stderr == ""
    assert "<aelfrice-baseline>" in ss.stdout

    # Prompt 1 (invocationNum=0) injects once and logs one user turn.
    p1 = s.QUERY
    p1_payload: dict[str, object] = {
        "conversationId": sid,
        "hookEventName": "PreInvocation",
        "lastUserInput": p1,
        "workspacePaths": [str(c.work)],
        "invocationNum": 0,
    }
    h1 = _fire_bin(c, "aelf-hook", "antigravity", p1_payload)
    assert h1.returncode == 0, h1.stderr
    assert h1.stderr == ""
    assert "<aelfrice-memory>" in h1.stdout
    assert len(s.audit_rows(c.store_dir, "user_prompt_submit")) == 1
    inj_after_p1 = _inj_count(c.db)
    assert inj_after_p1 >= 1

    t1 = _fire_bin(c, "aelf-transcript-logger", "antigravity", p1_payload)
    assert t1.returncode == 0, t1.stderr
    assert t1.stderr == ""
    assert json.loads(t1.stdout) == {}
    assert len(_turns_user_rows(c)) == 1

    # Continuation PreInvocation (invocationNum=1) returns {} with zero inflation.
    cont_payload = dict(p1_payload, invocationNum=1)
    hc = _fire_bin(c, "aelf-hook", "antigravity", cont_payload)
    assert hc.returncode == 0, hc.stderr
    assert hc.stderr == ""
    assert json.loads(hc.stdout) == {}
    assert len(s.audit_rows(c.store_dir, "user_prompt_submit")) == 1
    assert _inj_count(c.db) == inj_after_p1

    tc = _fire_bin(c, "aelf-transcript-logger", "antigravity", cont_payload)
    assert tc.returncode == 0, tc.stderr
    assert tc.stderr == ""
    assert json.loads(tc.stdout) == {}
    assert len(_turns_user_rows(c)) == 1

    # Prompt 2 (invocationNum=0) injects and appends second user row.
    p2 = "Inspect migration follow-up check"
    p2_payload: dict[str, object] = {
        "conversationId": sid,
        "hookEventName": "PreInvocation",
        "lastUserInput": p2,
        "workspacePaths": [str(c.work)],
        "invocationNum": 0,
    }
    h2 = _fire_bin(c, "aelf-hook", "antigravity", p2_payload)
    assert h2.returncode == 0, h2.stderr
    assert "<aelfrice-memory>" in h2.stdout
    t2 = _fire_bin(c, "aelf-transcript-logger", "antigravity", p2_payload)
    assert t2.returncode == 0, t2.stderr
    assert len(s.audit_rows(c.store_dir, "user_prompt_submit")) == 2
    assert [r["text"] for r in _turns_user_rows(c)] == [p1, p2]


@pytest.mark.stage0_case("S0-04")
def test_s0_codex_host_lifecycle_smoke(run: s.RunFolder) -> None:
    c = run.case("s0_codex_life").seeded()
    sid = "s0-codex-1"

    ss = _fire_bin(
        c,
        "aelf-session-start-hook",
        "codex",
        {
            "session_id": sid,
            "hook_event_name": "SessionStart",
            "cwd": str(c.work),
            "source": "startup",
        },
    )
    assert ss.returncode == 0, ss.stderr
    assert ss.stderr == ""
    assert "<aelfrice-baseline>" in ss.stdout

    p1 = s.QUERY
    ups_payload: dict[str, object] = {
        "session_id": sid,
        "hook_event_name": "UserPromptSubmit",
        "prompt": p1,
        "cwd": str(c.work),
        "prompt_id": f"{sid}-p1",
    }
    h1 = _fire_bin(c, "aelf-hook", "codex", ups_payload)
    assert h1.returncode == 0, h1.stderr
    assert h1.stderr == ""
    assert "<aelfrice-memory>" in h1.stdout

    t1 = _fire_bin(c, "aelf-transcript-logger", "codex", ups_payload)
    assert t1.returncode == 0, t1.stderr
    assert t1.stderr == ""

    st = _fire_bin(
        c,
        "aelf-stop-hook",
        "codex",
        {
            "session_id": sid,
            "hook_event_name": "Stop",
            "cwd": str(c.work),
            "stop_hook_active": False,
            "last_assistant_message": "Migration check verified.",
        },
    )
    assert st.returncode == 0, st.stderr
    assert st.stderr == ""
    assert len(s.audit_rows(c.store_dir, "user_prompt_submit")) == 1
    assert [r["text"] for r in _turns_user_rows(c)] == [p1]
