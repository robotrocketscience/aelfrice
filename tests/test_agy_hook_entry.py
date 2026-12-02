"""`aelf-agy-hook` run as a process, the way agy runs it.

Each test starts the shipped entry point (`python -m aelfrice.agy_hook`,
which runs `console_main`) on a temporary HOME, store, transcript dir and
agy state dir, writes the payload bytes to its stdin, and reads what agy
would read from its stdout.
"""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.timeout(180)

_TIMEOUT_S = 150


@pytest.fixture
def env(tmp_path: Path) -> dict[str, str]:
    home = tmp_path / "home"
    (home / ".aelfrice").mkdir(parents=True)
    out = {k: v for k, v in os.environ.items() if not k.startswith("ANTIGRAVITY_")}
    out.update(
        HOME=str(home),
        AELFRICE_DB=str(home / ".aelfrice" / "memory.db"),
        AELFRICE_USER_DB=str(home / ".aelfrice" / "user.db"),
        AELFRICE_TRANSCRIPTS_DIR=str(home / "transcripts"),
        AELFRICE_AGY_STATE_DIR=str(home / "agystate"),
        AELF_NO_UPDATE_CHECK="1",
        AELFRICE_NO_AUTO_INSTALL="1",
    )
    (tmp_path / "proj").mkdir()
    return out


def _fire(env: dict[str, str], cwd: Path, data: bytes) -> subprocess.CompletedProcess[bytes]:
    done = subprocess.run(
        [sys.executable, "-m", "aelfrice.agy_hook"],
        input=data, capture_output=True, env=env, cwd=str(cwd),
        timeout=_TIMEOUT_S, check=False,
    )
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    return done


def _shell_pre_tool(cwd: Path, command: str) -> dict[str, object]:
    return {
        "hookEventName": "PreToolUse", "conversationId": "conv-entry",
        "cwd": str(cwd), "lastUserInput": "x", "stepIdx": 1,
        "toolCall": {"id": "t1", "name": "run_command", "args": {"CommandLine": command}},
    }


def test_oversized_pre_tool_payload_prints_nothing(env: dict[str, str], tmp_path: Path) -> None:
    """A payload past the read cap can't be parsed; `{}` would deny the tool."""
    proj = tmp_path / "proj"
    payload = _shell_pre_tool(proj, "echo " + "a" * (5 * 1024 * 1024))
    done = _fire(env, proj, json.dumps(payload).encode("utf-8"))
    assert done.stdout == b""


@pytest.mark.parametrize("event", ["PreToolUse", "Stop"])
def test_deeply_nested_payload_exits_zero_and_prints_nothing(
    env: dict[str, str], tmp_path: Path, event: str,
) -> None:
    """The parse raises RecursionError; the error path must not parse again.

    A nonzero PreToolUse exit blocks the tool on agy, and with the event
    unknown the hook prints nothing.
    """
    proj = tmp_path / "proj"
    depth = 200_000
    data = (
        '{"hookEventName": "' + event + '", "toolCall": {"name": "run_command", "args": '
        + "[" * depth + "]" * depth + "}}"
    ).encode("utf-8")
    done = _fire(env, proj, data)
    assert done.stdout == b""


def test_undecodable_pre_tool_payload_prints_nothing(env: dict[str, str], tmp_path: Path) -> None:
    """One invalid UTF-8 byte inside the command; `{}` would deny the tool."""
    proj = tmp_path / "proj"
    data = json.dumps(_shell_pre_tool(proj, "grep zz .")).encode("utf-8")
    done = _fire(env, proj, data.replace(b"zz", b"z\xffz"))
    assert done.stdout == b""


def test_unparseable_payload_prints_nothing(env: dict[str, str], tmp_path: Path) -> None:
    """Truncated JSON names no event the hook can trust, so it allows."""
    proj = tmp_path / "proj"
    data = json.dumps(_shell_pre_tool(proj, "ls")).encode("utf-8")
    done = _fire(env, proj, data[: len(data) // 2])
    assert done.stdout == b""


def _aelf(env: dict[str, str], cwd: Path, *args: str) -> str:
    """Run the installed `aelf` console script; return its stdout."""
    done = subprocess.run(
        [str(Path(sys.executable).parent / "aelf"), *args],
        capture_output=True, env=env, cwd=str(cwd), timeout=_TIMEOUT_S, check=False,
    )
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    return done.stdout.decode("utf-8", "replace")


def test_a_subagent_call_prints_nothing_so_agy_permission_rules_decide(
    env: dict[str, str], tmp_path: Path,
) -> None:
    """An `invoke_subagent` PreToolUse prints nothing, even with a lock to inject.

    An agy rewrite must answer `"decision": "allow"`, which approves the
    call past the user's permission rules, so the hook leaves the
    call alone and agy's own rules decide.
    """
    proj = tmp_path / "proj"
    _aelf(env, proj, "lock", "the deploy target for zebrafish service is port 7311")
    specs = [{"Prompt": "find the zebrafish deploy port", "Role": "r1", "TypeName": "general"}]
    payload = {
        "hookEventName": "PreToolUse", "conversationId": "conv-sub", "cwd": str(proj),
        "lastUserInput": "x", "stepIdx": 2,
        "toolCall": {"id": "t2", "name": "invoke_subagent", "args": {"Subagents": specs}},
    }
    done = _fire(env, proj, json.dumps(payload).encode("utf-8"))
    assert done.stdout == b""


def test_baseline_goes_only_to_a_conversation_without_one(
    env: dict[str, str], tmp_path: Path,
) -> None:
    """What the docs say about `agy -c`: no second baseline for a conversation
    that had one (agy keeps injected system messages in its history), and the
    baseline for one with no marker, such as one begun before setup."""
    proj = tmp_path / "proj"
    _aelf(env, proj, "lock", "the deploy target for zebrafish service is port 7311")

    def fire(event: str, cid: str, **extra: object) -> str:
        payload = {"hookEventName": event, "conversationId": cid, "cwd": str(proj),
                   "lastUserInput": "hello there", **extra}
        return _fire(env, proj, json.dumps(payload).encode()).stdout.decode()

    assert "aelfrice-baseline" in fire("SessionStart", "conv-a")
    assert "aelfrice-baseline" not in fire("PreInvocation", "conv-a", invocationNum=0)
    assert "aelfrice-baseline" in fire("PreInvocation", "conv-b", invocationNum=0)
    assert "aelfrice-baseline" not in fire("PreInvocation", "conv-b", invocationNum=0)


def _turn_rows(env: dict[str, str]) -> list[dict[str, object]]:
    path = Path(env["AELFRICE_TRANSCRIPTS_DIR"]) / "turns.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_stop_without_a_model_reply_writes_no_turn_row(env: dict[str, str], tmp_path: Path) -> None:
    """No `PLANNER_RESPONSE` text in reach means no assistant row, not an empty one."""
    proj = tmp_path / "proj"
    base = {"hookEventName": "Stop", "conversationId": "conv-stop", "cwd": str(proj),
            "executionNum": 0, "terminationReason": "NO_TOOL_CALL"}
    _fire(env, proj, json.dumps({**base, "transcriptPath": str(tmp_path / "missing.jsonl")}).encode())
    _fire(env, proj, json.dumps({"hookEventName": "Stop", "executionNum": 0}).encode())
    assert _turn_rows(env) == []
    transcript = tmp_path / "t.jsonl"
    transcript.write_text(json.dumps(
        {"type": "PLANNER_RESPONSE", "source": "MODEL", "content": "the port is 7311"}) + "\n")
    _fire(env, proj, json.dumps({**base, "transcriptPath": str(transcript)}).encode())
    rows = _turn_rows(env)
    assert [(r.get("role"), r.get("text"), r.get("session_id")) for r in rows] == [
        ("assistant", "the port is 7311", "conv-stop"),
    ]


def test_stop_after_a_canceled_turn_logs_no_earlier_reply(
    env: dict[str, str], tmp_path: Path,
) -> None:
    """A turn canceled before the model replied logs nothing at its Stop.

    The transcript holds a finished turn and then a new `USER_INPUT` with
    no reply; the previous turn's reply must not be logged again. Each
    turn's PreInvocation logs its user row first, as agy fires it, so a
    repeated reply would not be a consecutive duplicate the logger drops.
    """
    proj = tmp_path / "proj"
    transcript = tmp_path / "t.jsonl"
    cid = "conv-cancel"

    def step(kind: str, source: str, content: str) -> str:
        return json.dumps({"type": kind, "source": source, "content": content}) + "\n"

    def prompt(text: str) -> None:
        _fire(env, proj, json.dumps({
            "hookEventName": "PreInvocation", "conversationId": cid, "cwd": str(proj),
            "invocationNum": 0, "lastUserInput": text,
        }).encode())

    base = {"hookEventName": "Stop", "conversationId": cid, "cwd": str(proj),
            "executionNum": 0, "transcriptPath": str(transcript)}
    prompt("which port")
    transcript.write_text(
        step("USER_INPUT", "USER_EXPLICIT", "<USER_REQUEST>which port</USER_REQUEST>")
        + step("PLANNER_RESPONSE", "MODEL", "the port is 7311")
    )
    _fire(env, proj, json.dumps({**base, "terminationReason": "NO_TOOL_CALL"}).encode())
    prompt("and the host")
    with transcript.open("a", encoding="utf-8") as fh:
        fh.write(step("USER_INPUT", "USER_EXPLICIT", "<USER_REQUEST>and the host</USER_REQUEST>"))
        fh.write(step("PLANNER_RESPONSE", "MODEL", ""))
    _fire(env, proj, json.dumps({**base, "terminationReason": "USER_CANCELED"}).encode())
    rows = _turn_rows(env)
    assert [(r.get("role"), r.get("text")) for r in rows] == [
        ("user", "which port"),
        ("assistant", "the port is 7311"),
        ("user", "and the host"),
    ]


def _session_end_batches(db: str, session: str) -> int:
    conn = sqlite3.connect(db)
    try:
        row = conn.execute(
            "SELECT count(*) FROM core_gate_batches WHERE origin = 'session_end' AND session_id = ?",
            (session,),
        ).fetchone()
    finally:
        conn.close()
    return int(row[0])


def test_agy_stop_never_starts_the_claude_labeler(env: dict[str, str], tmp_path: Path) -> None:
    """Under agy, Stop doesn't batch candidates for a background `claude` run.

    A fake `claude` is first on PATH and background labeling is on. The
    same fire without agy's `ANTIGRAVITY_CONVERSATION_ID` does batch, which
    shows the candidate and the fake CLI are in place.
    """
    from aelfrice.models import BELIEF_FACTUAL, LOCK_NONE, ORIGIN_USER_TRANSCRIPT, Belief
    from aelfrice.store import MemoryStore

    proj = tmp_path / "proj"
    bindir = tmp_path / "bin"
    bindir.mkdir()
    fake = bindir / "claude"
    fake.write_text("#!/bin/sh\nexit 1\n")
    fake.chmod(0o755)
    env = {k: v for k, v in env.items() if k != "AELFRICE_CORE_GATE_BACKGROUND"}
    env["PATH"] = f"{bindir}{os.pathsep}{env['PATH']}"
    store = MemoryStore(env["AELFRICE_DB"])
    try:
        for sid in ("conv-agy", "conv-plain"):
            store.insert_belief(Belief(
                id=f"b-{sid}", content=f"The widget {sid} setting is stable.",
                content_hash=f"hash-{sid}", alpha=3.0, beta=1.0, type=BELIEF_FACTUAL,
                lock_level=LOCK_NONE, locked_at=None, created_at="2026-10-01T00:00:00Z",
                last_retrieved_at=None, session_id=sid, origin=ORIGIN_USER_TRANSCRIPT,
            ))
    finally:
        store.close()
    for sid, agy in (("conv-agy", True), ("conv-plain", False)):
        fire_env = {**env, "ANTIGRAVITY_CONVERSATION_ID": sid} if agy else env
        payload = {"hookEventName": "Stop", "conversationId": sid, "cwd": str(proj),
                   "executionNum": 0}
        _fire(fire_env, proj, json.dumps(payload).encode())
    assert _session_end_batches(env["AELFRICE_DB"], "conv-plain") == 1
    assert _session_end_batches(env["AELFRICE_DB"], "conv-agy") == 0
