"""Installed-wheel E2E tests for all 3 host adapters (`claude`, `codex`, `antigravity`).

Exercises real installed console scripts (`aelf`, `aelf-session-start-hook`,
`aelf-hook`, `aelf-transcript-logger`, `aelf-search-tool-hook`,
`aelf-stop-hook`, `aelf-subagent-stop-hook`) via subprocesses across every
`e2e.yml` installation leg (`uv-tool`, `pipx`, `venv-pip`). No package imports.
"""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest


pytestmark = pytest.mark.timeout(120)


def _isolated_env(home: Path, db: Path, tdir: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.update({
        "HOME": str(home),
        "USERPROFILE": str(home),
        "CLAUDE_CONFIG_DIR": str(home / ".claude"),
        "CODEX_HOME": str(home / ".codex"),
        "ANTIGRAVITY_HOME": str(home / ".gemini" / "config"),
        "AELFRICE_DB": str(db),
        "AELFRICE_TRANSCRIPTS_DIR": str(tdir),
        "AELF_NO_UPDATE_CHECK": "1",
        "AELF_NO_GIT_HOOK_INSTALL": "1",
    })
    return env


def _run_hook(
    cmd: Sequence[str],
    payload: dict[str, object],
    *,
    cwd: Path,
    env: dict[str, str],
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        list(cmd),
        input=json.dumps(payload),
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def _audit_ups_count(db: Path) -> int:
    audit_path = db.parent / "hook_audit.jsonl"
    if not audit_path.exists():
        return 0
    return sum(
        1
        for ln in audit_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and json.loads(ln).get("hook") == "user_prompt_submit"
    )


def _audit_total_count(db: Path) -> int:
    audit_path = db.parent / "hook_audit.jsonl"
    if not audit_path.exists():
        return 0
    return sum(1 for ln in audit_path.read_text(encoding="utf-8").splitlines() if ln.strip())


def _inj_count(db: Path) -> int:
    with sqlite3.connect(str(db)) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM injection_events").fetchone()[0])


def _turns_user_rows(tdir: Path) -> list[dict[str, object]]:
    tf = tdir / "turns.jsonl"
    if not tf.exists():
        return []
    return [
        r
        for ln in tf.read_text(encoding="utf-8").splitlines()
        if ln.strip() and (r := json.loads(ln)).get("role") == "user"
    ]


@pytest.mark.parametrize("host", ("claude", "codex", "antigravity"))
def test_installed_host_hooks_roundtrip_and_no_continuation_duplication(
    host: str,
    installed_aelf: Sequence[str],
    installed_console_script: Callable[[str], Sequence[str]],
    ephemeral_db: Path,
    tiny_project: Path,
    tmp_path: Path,
) -> None:
    """Installed console scripts pass setup, doctor, and 2-turn lifecycle per host."""
    home = tmp_path / f"home-{host}"
    (home / ".claude").mkdir(parents=True)
    (home / ".codex").mkdir(parents=True)
    (home / ".gemini" / "config").mkdir(parents=True)
    tdir = tmp_path / f"transcripts-{host}"
    env = _isolated_env(home, ephemeral_db, tdir)

    # 1. Setup + lock + doctor
    setup_res = subprocess.run(  # noqa: S603
        [*installed_aelf, "setup", "--host", host],
        cwd=str(tiny_project),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert setup_res.returncode == 0, setup_res.stderr

    lock_res = subprocess.run(  # noqa: S603
        [*installed_aelf, "lock", "Never edit billing_ledger_schema without a migration."],
        cwd=str(tiny_project),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert lock_res.returncode == 0, lock_res.stderr

    doctor_res = subprocess.run(  # noqa: S603
        [*installed_aelf, "doctor", "--host", host],
        cwd=str(tiny_project),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert doctor_res.returncode == 0, doctor_res.stderr

    # Seed one L1 belief for search-first / retrieval verification.
    with sqlite3.connect(str(ephemeral_db)) as conn:
        conn.execute(
            """
            INSERT INTO beliefs (
                id, content, content_hash, alpha, beta, type, lock_level,
                locked_at, created_at, origin
            ) VALUES (?, ?, ?, 2.0, 1.0, 'factual', 'none', NULL, '2026-04-27T00:00:00Z', 'agent_inferred')
            """,
            ("E2E_L1_001", "quokka_valve uses dual redundant pressure seals.", "h_e2e_l1_001"),
        )
        conn.commit()

    sid = f"e2e-{host}"
    hook_cmd = [*installed_console_script("aelf-hook"), "--host", host]
    ss_cmd = [*installed_console_script("aelf-session-start-hook"), "--host", host]
    tl_cmd = [*installed_console_script("aelf-transcript-logger"), "--host", host]
    st_cmd = [*installed_console_script("aelf-search-tool-hook"), "--host", host]
    stop_cmd = [*installed_console_script("aelf-stop-hook"), "--host", host]

    # 2. SessionStart
    ss_payload = (
        {
            "conversationId": sid,
            "hookEventName": "SessionStart",
            "workspacePaths": [str(tiny_project)],
            "source": "startup",
        }
        if host == "antigravity"
        else {
            "session_id": sid,
            "hook_event_name": "SessionStart",
            "cwd": str(tiny_project),
            "source": "startup",
        }
    )
    ss_res = _run_hook(ss_cmd, ss_payload, cwd=tiny_project, env=env)
    assert ss_res.returncode == 0, ss_res.stderr
    assert ss_res.stderr == ""
    assert "<aelfrice-baseline>" in ss_res.stdout

    # 3. Prompt 1 + transcript logger
    p1 = "Inspect repository layout overview"
    p1_payload = (
        {
            "conversationId": sid,
            "hookEventName": "PreInvocation",
            "lastUserInput": p1,
            "workspacePaths": [str(tiny_project)],
            "invocationNum": 0,
        }
        if host == "antigravity"
        else {
            "session_id": sid,
            "hook_event_name": "UserPromptSubmit",
            "prompt": p1,
            "cwd": str(tiny_project),
            "prompt_id": f"{sid}-p1",
        }
    )
    h1_res = _run_hook(hook_cmd, p1_payload, cwd=tiny_project, env=env)
    assert h1_res.returncode == 0, h1_res.stderr
    assert h1_res.stderr == ""
    assert "<aelfrice-memory>" in h1_res.stdout
    audit_after_p1 = _audit_ups_count(ephemeral_db)
    audit_total_p1 = _audit_total_count(ephemeral_db)
    inj_after_p1 = _inj_count(ephemeral_db)
    assert audit_after_p1 == 1
    assert inj_after_p1 >= 1

    tl1_res = _run_hook(tl_cmd, p1_payload, cwd=tiny_project, env=env)
    assert tl1_res.returncode == 0, tl1_res.stderr
    assert tl1_res.stderr == ""
    assert len(_turns_user_rows(tdir)) == 1

    # 4. Antigravity continuation step (invocationNum=1): {} and zero inflation
    if host == "antigravity":
        cont_payload = {
            "conversationId": sid,
            "hookEventName": "PreInvocation",
            "lastUserInput": p1,
            "workspacePaths": [str(tiny_project)],
            "invocationNum": 1,
        }
        hc_res = _run_hook(hook_cmd, cont_payload, cwd=tiny_project, env=env)
        assert hc_res.returncode == 0, hc_res.stderr
        assert hc_res.stderr == ""
        assert json.loads(hc_res.stdout) == {}
        assert _audit_ups_count(ephemeral_db) == audit_after_p1
        assert _audit_total_count(ephemeral_db) == audit_total_p1
        assert _inj_count(ephemeral_db) == inj_after_p1

        tlc_res = _run_hook(tl_cmd, cont_payload, cwd=tiny_project, env=env)
        assert tlc_res.returncode == 0, tlc_res.stderr
        assert tlc_res.stderr == ""
        assert json.loads(tlc_res.stdout) == {}
        assert len(_turns_user_rows(tdir)) == 1

    # 5. PreToolUse search-first deny -> retry allow
    search_payload: dict[str, object] = (
        {
            "conversationId": sid,
            "hookEventName": "PreToolUse",
            "toolCall": {"id": "tc-1", "name": "grep_search", "args": {"Query": "quokka_valve"}},
        }
        if host == "antigravity"
        else {
            "session_id": sid,
            "hook_event_name": "PreToolUse",
            "tool_name": "Grep" if host == "claude" else "Bash",
            "tool_input": (
                {"pattern": "quokka_valve", "path": str(tiny_project)}
                if host == "claude"
                else {"command": f"rg -n quokka_valve {tiny_project}"}
            ),
            "cwd": str(tiny_project),
        }
    )
    st1 = _run_hook(st_cmd, search_payload, cwd=tiny_project, env=env)
    assert st1.returncode == 0, st1.stderr
    assert st1.stderr == ""
    st1_doc = json.loads(st1.stdout)
    if host == "antigravity":
        assert st1_doc["decision"] == "deny"
    else:
        assert st1_doc["hookSpecificOutput"]["permissionDecision"] == "deny"

    st2 = _run_hook(st_cmd, search_payload, cwd=tiny_project, env=env)
    assert st2.returncode == 0, st2.stderr
    assert st2.stderr == ""
    st2_doc = json.loads(st2.stdout)
    if host == "antigravity":
        assert st2_doc["decision"] == "allow"
    else:
        assert "permissionDecision" not in st2_doc["hookSpecificOutput"]

    # 6. Subagent stop capture (Claude & Antigravity)
    if host in ("claude", "antigravity"):
        sub_cmd = [*installed_console_script("aelf-subagent-stop-hook"), "--host", host]
        sub_payload: dict[str, object] = (
            {
                "conversationId": sid,
                "hookEventName": "PostToolUse",
                "toolCall": {
                    "id": "tc-sub",
                    "name": "invoke_subagent",
                    "args": {"TypeName": "research", "Prompt": "Check quokka seal pressure"},
                },
                "toolResponse": {"report": "Quokka valve requires 45 PSI bench proof."},
                "cwd": str(tiny_project),
            }
            if host == "antigravity"
            else {
                "session_id": sid,
                "hook_event_name": "SubagentStop",
                "agent_type": "research",
                "last_assistant_message": "Quokka valve requires 45 PSI bench proof.",
                "cwd": str(tiny_project),
            }
        )
        sub_res = _run_hook(sub_cmd, sub_payload, cwd=tiny_project, env=env)
        assert sub_res.returncode == 0, sub_res.stderr
        assert sub_res.stderr == ""

    # 7. Stop + Prompt 2
    stop_payload: dict[str, object] = (
        {"conversationId": sid, "hookEventName": "Stop", "workspacePaths": [str(tiny_project)]}
        if host == "antigravity"
        else {
            "session_id": sid,
            "hook_event_name": "Stop",
            "cwd": str(tiny_project),
            "stop_hook_active": False,
            "last_assistant_message": "Verified seal specs.",
        }
    )
    stop_res = _run_hook(stop_cmd, stop_payload, cwd=tiny_project, env=env)
    assert stop_res.returncode == 0, stop_res.stderr
    if host in ("claude", "antigravity"):
        assert "Traceback" not in stop_res.stderr
        assert "<aelfrice-session-end>" in stop_res.stderr
        assert "45 PSI bench proof" in stop_res.stderr
    else:
        assert stop_res.stderr == ""

    p2 = "Check quokka_valve second maintenance interval"
    p2_payload = (
        {
            "conversationId": sid,
            "hookEventName": "PreInvocation",
            "lastUserInput": p2,
            "workspacePaths": [str(tiny_project)],
            "invocationNum": 0,
        }
        if host == "antigravity"
        else {
            "session_id": sid,
            "hook_event_name": "UserPromptSubmit",
            "prompt": p2,
            "cwd": str(tiny_project),
            "prompt_id": f"{sid}-p2",
        }
    )
    h2_res = _run_hook(hook_cmd, p2_payload, cwd=tiny_project, env=env)
    assert h2_res.returncode == 0, h2_res.stderr
    assert "<aelfrice-memory>" in h2_res.stdout
    tl2_res = _run_hook(tl_cmd, p2_payload, cwd=tiny_project, env=env)
    assert tl2_res.returncode == 0, tl2_res.stderr

    assert _audit_ups_count(ephemeral_db) == 2
    assert [r["text"] for r in _turns_user_rows(tdir)] == [p1, p2]
