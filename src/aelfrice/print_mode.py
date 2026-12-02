"""Recognize a headless host session, and whether to capture it (#1634).

An evaluation harness drives the host headlessly (`claude -p`, or an
Agent SDK app), one scripted prompt per session. Captured, each run's
prompt is stored as if a user had typed it, and one scripted run becomes N
"independent" sessions of corroboration -- which is how a single afternoon
of evaluation runs put 67 beliefs into `aelf core` on one store (#1635).

The host names how a session was started, as its *entrypoint*:

* in the session log, the `entrypoint` field of its user, assistant,
  attachment, and system records;
* in a hook's environment, `CLAUDE_CODE_ENTRYPOINT`.

The headless entrypoints are `sdk-cli` (`claude -p`), `sdk-ts`, and
`sdk-py` (the Agent SDKs). Interactive sessions carry others -- `cli`,
`claude-vscode`, `remote`, `claude-desktop`.

The entrypoint is the one signal, on both paths. The host's
`CLAUDE_CODE_SESSION_ATTENDED=0` is not used: it is also set for
background, daemon, and teammate-agent sessions, which are a user's own
work.

**It is the host's label, and not a guarantee.** A process started
inside a host session can inherit that session's label. On a
non-interactive start (`-p`, or output that is not a terminal), the host
turns an inherited `cli` into `sdk-cli`, but keeps an IDE, desktop, or
`sdk-*` label. So `claude -p` run from a terminal session is skipped, but
`claude -p` run inside an IDE or desktop session can keep that session's
label and be captured, and an interactive session started from an SDK
process can keep `sdk-*` and be skipped. The skip is right for the common
cases -- a harness running `claude -p`, an SDK app -- and a user whose
setup differs sets the override.

Codex runs hooks with its own environment, so a `codex exec` started from
an interactive Claude Code session carries that session's `cli` label.
Its hook payload has no field that marks `codex exec`. The primary signal
for a dispatched worker on any host is the label: whoever starts it sets
`CLAUDE_CODE_ENTRYPOINT=sdk-cli` in its environment. Without the label,
the transcript logger falls back on Codex's rollout, at the payload's
`transcript_path`: the start record of the current turn says whether
`codex exec` submitted it (`is_codex_exec_turn`). The fallback judges the
turn, not the thread, so resuming an exec thread in the terminal is still
captured. It finds nothing on Codex before 0.173.0, for a run with no
rollout (`codex exec --ephemeral`), or before Codex has written the
turn's start, and then the turn is captured.

Both capture paths skip a headless session by default: `ingest_jsonl`
drops a session-log record with a headless entrypoint, and the transcript
logger records neither the prompt nor the reply when its hook runs under
one. Capture is restorable
for anyone who drives aelfrice through the SDK on purpose:

  1. `AELFRICE_CAPTURE_PRINT_MODE` env var (truthy / falsy);
  2. `[ingest] capture_print_mode` in `.aelfrice.toml`;
  3. default: False (skip).
"""
from __future__ import annotations

import json
import os
import stat
import sys
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import IO, Any, BinaryIO, Final, cast

from aelfrice.config_discovery import discover_config

ENV_CAPTURE_PRINT_MODE: Final[str] = "AELFRICE_CAPTURE_PRINT_MODE"
SECTION: Final[str] = "ingest"
CAPTURE_KEY: Final[str] = "capture_print_mode"

HEADLESS_ENTRYPOINTS: Final[frozenset[str]] = frozenset(
    {"sdk-cli", "sdk-ts", "sdk-py"}
)
"""Entrypoints the host assigns to a headless start (`-p`, the SDKs)."""

ENV_HOST_ENTRYPOINT: Final[str] = "CLAUDE_CODE_ENTRYPOINT"
"""The entrypoint, as the host sets it in a hook's environment."""

CODEX_TURN_ID_KEY: Final[str] = "turn_id"
"""A hook input field that only the Codex host sends.

Codex documents `turn_id` on UserPromptSubmit and Stop as "Codex-specific
extension. Active Codex turn id" (https://learn.chatgpt.com/docs/hooks).
The other host's Stop input has no such field
(https://code.claude.com/docs/en/hooks.md lists `turn_id` only for
MessageDisplay)."""

CODEX_EXEC_TRIGGER: Final[str] = "exec"
"""`turn_attribution.turn_trigger` of a turn `codex exec` submits."""

CODEX_TURN_START_TYPES: Final[frozenset[str]] = frozenset(
    {"task_started", "turn_started"}
)
"""Rollout event types of a turn start (Codex accepts both spellings)."""

CODEX_HEADER_MAX_BYTES: Final[int] = 1 << 20
"""Most bytes read for a rollout's first line. Observed: 13 to 29 KB."""

CODEX_TAIL_MAX_BYTES: Final[int] = 1 << 20
"""Most bytes read from a rollout's end when looking for the current turn."""

_O_NONBLOCK: Final[int] = getattr(os, "O_NONBLOCK", 0)
_O_NOFOLLOW: Final[int] = getattr(os, "O_NOFOLLOW", 0)
_O_BINARY: Final[int] = getattr(os, "O_BINARY", 0)

_ENV_TRUTHY: Final[frozenset[str]] = frozenset({"1", "true", "yes", "on"})
_ENV_FALSY: Final[frozenset[str]] = frozenset({"0", "false", "no", "off"})


def _env_override(env: Mapping[str, str]) -> bool | None:
    raw = env.get(ENV_CAPTURE_PRINT_MODE)
    if raw is None:
        return None
    norm = raw.strip().lower()
    if norm in _ENV_TRUTHY:
        return True
    if norm in _ENV_FALSY:
        return False
    return None


def _read_toml(start: Path | None, *, quiet: bool = False) -> bool | None:
    """`[ingest] capture_print_mode` from the nearest `.aelfrice.toml`.

    None on a missing file, section, or key, on an unreadable directory
    or file, on TOML that does not parse (nesting too deep to parse
    included), and on a non-bool value. Bytes that are not UTF-8 are
    replaced before parsing, so a stray byte in a comment does not hide
    the key. Never raises:
    both callers run inside hooks. `quiet` drops the stderr warnings.
    """
    serr: IO[str] = sys.stderr
    try:
        candidate = discover_config(start)
    except (OSError, ValueError) as exc:  # ValueError: a NUL in the path
        if not quiet:
            print(f"aelfrice print_mode: cannot look for .aelfrice.toml: {exc}",
                  file=serr)
        return None
    if candidate is None:
        return None
    try:
        parsed: dict[str, Any] = tomllib.loads(
            candidate.read_bytes().decode("utf-8", errors="replace"),
        )
    except (OSError, tomllib.TOMLDecodeError, RecursionError) as exc:
        if not quiet:
            print(
                f"aelfrice print_mode: cannot read {CAPTURE_KEY} in "
                f"{candidate}: {exc}",
                file=serr,
            )
        return None
    section: Any = parsed.get(SECTION, {})
    if not isinstance(section, dict):
        return None
    val: Any = cast("dict[str, Any]", section).get(CAPTURE_KEY)
    return val if isinstance(val, bool) else None


def is_print_mode_capture_enabled(
    *,
    start: Path | None = None,
    env: Mapping[str, str] | None = None,
    quiet: bool = False,
) -> bool:
    """Whether headless sessions are captured. Default False.

    The environment variable wins over the TOML key. `env` defaults to
    `os.environ`; pass a mapping to keep a caller off the ambient
    environment. `quiet` reads without printing a warning for a TOML
    file that can't be found or read; that case still counts as off.
    """
    env_map = env if env is not None else os.environ
    override = _env_override(env_map)
    if override is not None:
        return override
    toml_value = _read_toml(start, quiet=quiet)
    if toml_value is not None:
        return toml_value
    return False


def is_print_mode_record(obj: Mapping[str, object]) -> bool:
    """True for a host session-log record from a headless session.

    A non-string `entrypoint` -- a list, say -- is not headless, and never
    raises: `ingest_jsonl` calls this on every record it reads.
    """
    entrypoint = obj.get("entrypoint")
    return isinstance(entrypoint, str) and entrypoint in HEADLESS_ENTRYPOINTS


def is_headless_hook_env(env: Mapping[str, str] | None = None) -> bool:
    """True when the current hook runs in a headless host session."""
    env_map = env if env is not None else os.environ
    return env_map.get(ENV_HOST_ENTRYPOINT) in HEADLESS_ENTRYPOINTS


def _open_regular_file(path: str) -> tuple[BinaryIO, int] | None:
    """Open `path` for reading if it is a regular file; return it and its size.

    Refuses a relative path, a `..` component, a symlink, and anything
    that is not a regular file (a FIFO, a directory, a device). The type is
    checked before `open`, and `open` neither follows a symlink nor waits
    on a FIFO swapped in after the check; the opened file is checked again.
    """
    if not os.path.isabs(path) or ".." in Path(path).parts:
        return None
    try:
        if not stat.S_ISREG(os.lstat(path).st_mode):
            return None
        fd = os.open(path, os.O_RDONLY | _O_NONBLOCK | _O_NOFOLLOW | _O_BINARY)
    except (OSError, ValueError):
        return None
    f = os.fdopen(fd, "rb")
    try:
        after = os.fstat(fd)
    except OSError:
        f.close()
        return None
    if not stat.S_ISREG(after.st_mode):
        f.close()
        return None
    return f, after.st_size


def _json_object(line: bytes) -> dict[str, Any] | None:
    """`line` parsed as a JSON object, or None. Never raises."""
    try:
        value: Any = json.loads(line)
    except (ValueError, RecursionError):
        return None
    return cast("dict[str, Any]", value) if isinstance(value, dict) else None


def _header_session(header: dict[str, Any]) -> object:
    """The root session id a rollout's `session_meta` header names."""
    if header.get("type") != "session_meta":
        return None
    meta: Any = header.get("payload")
    if not isinstance(meta, dict):
        return None
    m = cast("dict[str, Any]", meta)
    return m.get("session_id", m.get("id"))


def _turn_start(record: dict[str, Any], turn_id: str) -> dict[str, Any] | None:
    """The record's event when it is the start of turn `turn_id`, else None."""
    if record.get("type") != "event_msg":
        return None
    event: Any = record.get("payload")
    if not isinstance(event, dict):
        return None
    ev = cast("dict[str, Any]", event)
    if ev.get("type") not in CODEX_TURN_START_TYPES or ev.get("turn_id") != turn_id:
        return None
    return ev


def _is_exec_trigger(event: dict[str, Any]) -> bool:
    attribution: Any = event.get("turn_attribution")
    if not isinstance(attribution, dict):
        return False
    trigger: Any = cast("dict[str, Any]", attribution).get("turn_trigger")
    return trigger == CODEX_EXEC_TRIGGER


def is_codex_exec_turn(
    transcript_path: object, session_id: object, turn_id: object,
) -> bool:
    """True when Codex's rollout says `codex exec` started this turn.

    Codex records each turn's start as an `event_msg` whose payload is a
    `task_started` (or `turn_started`) event carrying the turn's id and,
    since 0.173.0, `turn_attribution.turn_trigger`: `exec` for a turn
    `codex exec` or `codex exec resume` submits, `user` for one typed in
    the terminal UI. The trigger belongs to the turn, so a resumed thread
    is judged by how this turn was started, not how the thread was.

    The rollout must be an absolute path to a regular file (see
    `_open_regular_file`) whose first line, complete within
    `CODEX_HEADER_MAX_BYTES`, is a `session_meta` header naming
    `session_id`. Only the last `CODEX_TAIL_MAX_BYTES` are searched for the
    turn, and only complete lines count. Any other case, including a turn
    not found, is False, so the turn is captured. Never raises.
    """
    if not (isinstance(transcript_path, str) and isinstance(session_id, str)
            and isinstance(turn_id, str) and session_id and turn_id):
        return False
    opened = _open_regular_file(transcript_path)
    if opened is None:
        return False
    f, size = opened
    try:
        with f:
            head = f.readline(CODEX_HEADER_MAX_BYTES)
            start = max(len(head), size - CODEX_TAIL_MAX_BYTES)
            f.seek(start)
            tail = f.read(max(0, size - start))  # line 1 can outgrow `size`
    except OSError:
        return False
    header = _json_object(head) if head.endswith(b"\n") else None
    if header is None or _header_session(header) != session_id:
        return False
    lines = tail.split(b"\n")[:-1]  # the last piece has no newline
    if start > len(head) and lines:
        lines = lines[1:]  # the window may open mid-line
    for line in reversed(lines):
        if b"_started" not in line:
            continue
        record = _json_object(line)
        event = _turn_start(record, turn_id) if record is not None else None
        if event is not None:
            return _is_exec_trigger(event)
    return False
