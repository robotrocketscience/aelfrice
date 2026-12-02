"""The Bash search hook's chain lexer, through the shipped hook binary.

Each case runs `aelf-search-tool-hook` as a subprocess on a temp store.
The rules are in `docs/design/search_tool_hook.md` (Bash extension).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from aelfrice.store import MemoryStore

_BIN = Path(sys.executable).parent
_HOOK = _BIN / ("aelf-search-tool-hook.exe" if os.name == "nt" else "aelf-search-tool-hook")


def _run(root: Path, command: str, session_id: str) -> str:
    env = {
        "HOME": str(root / "home"),
        "AELFRICE_DB": str(root / "db" / "memory.db"),
        "AELFRICE_USER_DB": str(root / "db" / "user.db"),
        "AELFRICE_TRANSCRIPTS_DIR": str(root / "transcripts"),
        "PATH": os.pathsep.join([str(_BIN), "/usr/bin", "/bin"]),
    }
    for name in ("SYSTEMROOT", "TMPDIR", "TEMP", "TMP"):
        if name in os.environ:
            env[name] = os.environ[name]
    payload = json.dumps({
        "hook_event_name": "PreToolUse",
        "tool_name": "Bash",
        "tool_input": {"command": command},
        "cwd": str(root),
        "session_id": session_id,
    })
    r = subprocess.run(
        [str(_HOOK)], input=payload, env=env, cwd=str(root),
        capture_output=True, text=True, encoding="utf-8", timeout=60,
        check=False,
    )
    assert r.returncode == 0, r.stderr
    return r.stdout


@pytest.fixture
def root(tmp_path: Path) -> Path:
    for sub in ("home", "db", "transcripts"):
        (tmp_path / sub).mkdir()
    MemoryStore(str(tmp_path / "db" / "memory.db")).close()
    return tmp_path


@pytest.mark.timeout(120)
@pytest.mark.parametrize(
    "command",
    [
        "(cd widget && grep -n searchterm f)",
        "grep -rn searchterm src 2>/dev/null | head",
        "echo a;; grep searchterm f",
        "echo a; ; grep searchterm f",
        'grep "searchterm | head f" widget',
        'grep "searchterm && widget" f',
        'grep "searchterm f',
        "echo a\\; grep searchterm f",
        "grep searchterm f |& head",
        "grep searchterm widget&",
        "git grep -f widget searchterm",
        "echo ready # ; grep searchterm file",
        "grep searchterm file # a note",
        "git grep -e searchterm -f patterns",
        "git grep -e searchterm --file=patterns",
        "git grep -- searchterm",
        "git grep --file patterns src",
        "git grep --file=patterns src",
        "git grep -fpatterns src",
        "git grep -nf patterns src",
        "git grep --fil patterns src",
        "git grep --rege searchterm src",
        "git grep --regexp= src",
        "grep searchterm f | sort -o out",
        "grep searchterm f | sort --output=out",
        "grep searchterm f | tail -f",
        "grep searchterm f | tail --follow",
    ],
)
def test_command_is_skipped(root: Path, command: str) -> None:
    assert _run(root, command, "lexer-skip") == ""


@pytest.mark.timeout(120)
def test_a_command_over_the_length_cap_is_skipped(root: Path) -> None:
    from aelfrice.hook_search_tool import BASH_COMMAND_LENGTH_CAP

    head = "grep searchterm "
    fits = head + "w" * (BASH_COMMAND_LENGTH_CAP - len(head))
    assert len(fits) == BASH_COMMAND_LENGTH_CAP
    assert _run(root, fits, "lexer-cap-fits")
    assert _run(root, fits + "w", "lexer-cap-over") == ""


@pytest.mark.timeout(120)
@pytest.mark.parametrize(
    ("command", "source"),
    [
        ("git grep -e searchterm -- widget", "bash:git-grep"),
        ("git grep -n -e searchterm HEAD", "bash:git-grep"),
        ("echo 'a\\' ; grep searchterm f", "bash:grep"),
        ("git grep searchterm -- -e widget", "bash:git-grep"),
        ("git grep --regexp searchterm -- src", "bash:git-grep"),
        ("git grep --regexp=searchterm HEAD", "bash:git-grep"),
        ("git grep -esearchterm HEAD", "bash:git-grep"),
        ("git grep -ie searchterm HEAD", "bash:git-grep"),
        ("git grep -iesearchterm HEAD", "bash:git-grep"),
        ("git grep -iA 3 searchterm src", "bash:git-grep"),
        ("git grep -A3 searchterm src", "bash:git-grep"),
        ("git grep --max-depth 2 searchterm src", "bash:git-grep"),
        ("git grep --fixed-strings searchterm src", "bash:git-grep"),
        ("grep searchterm f#x", "bash:grep"),
        ("grep searchterm '#' f", "bash:grep"),
        ("grep searchterm f | sort -n | tail -3", "bash:grep"),
    ],
)
def test_command_lifts_searchterm(root: Path, command: str, source: str) -> None:
    out = _run(root, command, "lexer-lift")
    assert out, f"no injection for {command!r}"
    ctx = json.loads(out)["hookSpecificOutput"]["additionalContext"]
    assert 'query="searchterm"' in ctx
    assert f'source="{source}"' in ctx
