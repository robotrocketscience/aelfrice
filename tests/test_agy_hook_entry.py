"""`aelf-agy-hook` run as a process, the way agy runs it.

Each test starts the shipped entry point (`python -m aelfrice.agy_hook`,
which runs `console_main`) on a temporary HOME, store, transcript dir and
agy state dir, writes the payload bytes to its stdin, and reads what agy
would read from its stdout.
"""
from __future__ import annotations

import json
import os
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

