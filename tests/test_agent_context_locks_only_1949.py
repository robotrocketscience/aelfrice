"""#1949: the agent-context hook sends locks only, and stays out of auto mode
and out of Agent calls a subagent makes.

Every test drives the shipped `aelf-agent-context-hook` console script in a
child process, with a temp repository store and a temp user store. The
stores hold locks and non-lock beliefs whose words match the dispatch
prompt, so a block that still ran keyword retrieval would carry them.

Payload fields come from the host's hooks reference
(https://code.claude.com/docs/en/hooks): `permission_mode` is a common
input field whose values include `"auto"`, and a tool event fired inside a
subagent carries `agent_id` and `agent_type`. A top-level session started
with `--agent` carries `agent_type` with no `agent_id`.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from aelfrice.models import (
    BELIEF_FACTUAL,
    LOCK_NONE,
    LOCK_USER,
    ORIGIN_AGENT_INFERRED,
    ORIGIN_USER_STATED,
    ORIGIN_USER_TRANSCRIPT,
    Belief,
)
from aelfrice.store import MemoryStore

# A child process pays interpreter start-up and the store open (#1307).
pytestmark = pytest.mark.timeout(120)

SCRIPT = "aelf-agent-context-hook"
OPEN_TAG = "<aelfrice-worker-context>"

PROMPT = "Investigate how the kumquat parser flushes batches to disk"

REPO_LOCK = "Never push the kumquat branch to the public remote."
USER_LOCK = "Route every operator question through the question tool."
# Each shares several words with PROMPT, so keyword retrieval finds them.
AGENT_FRAGMENT = "The kumquat parser flushes batches to disk every 50 ms."
USER_FRAGMENT = "why does the kumquat parser flush batches so slowly"
NON_LOCK_TEXTS = (AGENT_FRAGMENT, USER_FRAGMENT)


def _script() -> Path:
    """The console script installed next to the test interpreter.

    Fails rather than skips when it is missing, so a broken install can't
    turn every test here into a green skip.
    """
    scripts_dir = Path(sys.executable).parent
    candidates = (scripts_dir / f"{SCRIPT}{suffix}" for suffix in ("", ".exe", ".cmd", ".bat"))
    found = next((c for c in candidates if c.exists()), None)
    if found is None:
        pytest.fail(f"console script {SCRIPT} is not installed in {scripts_dir}")
    return found


def _belief(bid: str, content: str, *, locked: bool, origin: str) -> Belief:
    return Belief(
        id=bid,
        content=content,
        content_hash=f"h_{bid}",
        alpha=4.0 if locked else 1.0,
        beta=1.0,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_USER if locked else LOCK_NONE,
        locked_at="2026-12-01T00:00:00Z" if locked else None,
        created_at="2026-12-01T00:00:00Z",
        last_retrieved_at=None,
        origin=origin,
    )


def _seed(db: Path, beliefs: list[Belief]) -> None:
    db.parent.mkdir(parents=True, exist_ok=True)
    store = MemoryStore(str(db))
    try:
        for b in beliefs:
            store.insert_belief(b)
    finally:
        store.close()


def _non_lock_beliefs() -> list[Belief]:
    return [
        _belief("N0000001", AGENT_FRAGMENT, locked=False,
                origin=ORIGIN_AGENT_INFERRED),
        _belief("N0000002", USER_FRAGMENT, locked=False,
                origin=ORIGIN_USER_TRANSCRIPT),
    ]


@pytest.fixture
def env(tmp_path: Path) -> dict[str, str]:
    """Child environment with every store path pinned under `tmp_path`."""
    child = dict(os.environ)
    child.pop("AELFRICE_AGENT_CONTEXT", None)
    child.update({
        "HOME": str(tmp_path / "home"),
        "AELFRICE_DB": str(tmp_path / "repo" / "memory.db"),
        "AELFRICE_USER_DB": str(tmp_path / "user" / "memory.db"),
        "AELFRICE_TRANSCRIPTS_DIR": str(tmp_path / "transcripts"),
    })
    (tmp_path / "home").mkdir()
    return child


@pytest.fixture
def locked_env(env: dict[str, str]) -> dict[str, str]:
    """A repository lock, a user lock, and two matching non-lock beliefs."""
    _seed(Path(env["AELFRICE_DB"]), [
        _belief("L0000001", REPO_LOCK, locked=True, origin=ORIGIN_USER_STATED),
        *_non_lock_beliefs(),
    ])
    _seed(Path(env["AELFRICE_USER_DB"]), [
        _belief("U0000001", USER_LOCK, locked=True, origin=ORIGIN_USER_STATED),
    ])
    return env


def _payload(**extra: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "session_id": "s1949",
        "cwd": "/tmp",
        "hook_event_name": "PreToolUse",
        "tool_name": "Agent",
        "tool_input": {
            "description": "kumquat flush",
            "prompt": PROMPT,
            "subagent_type": "general-purpose",
        },
        "tool_use_id": "toolu_1949",
    }
    payload.update(extra)
    return payload


def _run(payload: dict[str, object], env: dict[str, str]) -> str:
    result = subprocess.run(
        [str(_script())],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=env["HOME"],
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "Traceback" not in result.stderr, result.stderr
    return result.stdout


def _rewritten_prompt(out: str) -> str:
    hso = json.loads(out)["hookSpecificOutput"]
    assert hso["hookEventName"] == "PreToolUse"
    assert "permissionDecision" not in hso
    prompt = hso["updatedInput"]["prompt"]
    assert isinstance(prompt, str)
    return prompt


# --- (a) locks only --------------------------------------------------------


def test_block_holds_the_locks_and_no_non_lock_belief(
    locked_env: dict[str, str],
) -> None:
    prompt = _rewritten_prompt(_run(_payload(permission_mode="default"), locked_env))
    assert prompt.startswith(OPEN_TAG)
    assert prompt.endswith(PROMPT)
    assert REPO_LOCK in prompt
    assert USER_LOCK in prompt
    for text in NON_LOCK_TEXTS:
        assert text not in prompt, text


def test_a_store_with_no_lock_gets_no_rewrite(env: dict[str, str]) -> None:
    """Matching non-lock beliefs alone build no block, so no rewrite."""
    _seed(Path(env["AELFRICE_DB"]), _non_lock_beliefs())
    assert _run(_payload(permission_mode="default"), env) == ""


# --- (b) auto mode -----------------------------------------------------------


def test_auto_mode_gets_no_rewrite(locked_env: dict[str, str]) -> None:
    assert _run(_payload(permission_mode="auto"), locked_env) == ""


# --- (c) an Agent call made by a subagent ----------------------------------


def test_a_subagent_dispatch_gets_no_rewrite(locked_env: dict[str, str]) -> None:
    payload = _payload(
        permission_mode="default", agent_id="agent-abc123",
        agent_type="general-purpose",
    )
    assert _run(payload, locked_env) == ""


# --- (d) a plain top-level call still gets the locks block -----------------


@pytest.mark.parametrize(
    "mode", ["default", "acceptEdits", "plan", "dontAsk", "bypassPermissions", None],
)
def test_a_top_level_call_outside_auto_mode_gets_the_locks(
    locked_env: dict[str, str], mode: str | None,
) -> None:
    payload = _payload() if mode is None else _payload(permission_mode=mode)
    prompt = _rewritten_prompt(_run(payload, locked_env))
    assert REPO_LOCK in prompt
    assert USER_LOCK in prompt


def test_a_top_level_agent_session_still_gets_the_locks(
    locked_env: dict[str, str],
) -> None:
    """`--agent` sets `agent_type` with no `agent_id`; that is top level."""
    payload = _payload(permission_mode="default", agent_type="security-reviewer")
    prompt = _rewritten_prompt(_run(payload, locked_env))
    assert REPO_LOCK in prompt


# --- (e) the off switch ------------------------------------------------------


def test_the_off_switch_still_turns_it_off(locked_env: dict[str, str]) -> None:
    locked_env["AELFRICE_AGENT_CONTEXT"] = "0"
    assert _run(_payload(permission_mode="default"), locked_env) == ""
