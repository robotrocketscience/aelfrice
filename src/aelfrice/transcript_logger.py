"""Per-turn transcript logger for Claude Code hook integration.

Wires four hook events into a project-scoped append-only JSONL log
under `<git-common-dir>/aelfrice/transcripts/turns.jsonl`:

- `UserPromptSubmit` -> append `{"role": "user", "text": <prompt>, ...}`.
  The line also carries `paste_blocks` and `paste_bytes`, the count of
  `<pasted_content>` pastes and their UTF-8 bytes, by ingest's rule (#1955).
  Harness-wrapper prompts (rejected by `noise_filter.is_transcript_noise`)
  are dropped before append per #747. A prompt the host transcript marks
  as scheduled or meta is dropped per #1780.
- `Stop` -> append `{"role": "assistant", "text": <last assistant turn>, ...}`.
- `PreCompact` -> write a `compaction_start` marker, rotate
  `turns.jsonl` to `archive/turns-<ts>.jsonl`, spawn
  `aelf ingest-transcript` detached.
- `PostCompact` -> write a `compaction_complete` marker.

All four events share one entry point (`main`). Dispatch is by the
`hook_event_name` field Claude Code includes in every hook JSON
payload.

Non-blocking contract: every failure mode (empty stdin, malformed
JSON, missing fields, filesystem error) writes a stack trace to
stderr and returns exit 0. The conversation must never stall on
logger failure.

Latency budget:
- Per-turn append (user/assistant): sub-10ms p99.
- PreCompact: sub-50ms (rotation + detached spawn; the actual
  ingest runs in the background).

The log lives under `.git/`, which git does not track; transcripts
never cross the git boundary.
"""
from __future__ import annotations

import contextlib
import hashlib
import itertools
import json
import os
import re
import secrets
import subprocess  # noqa: F401 — used by _spawn_background_ingest
import sys
import time
import traceback
from collections.abc import Generator, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, Any, Callable, Final, cast

from aelfrice import feature_sites
from aelfrice.config_discovery import safe_home
from aelfrice.hosts import ANTIGRAVITY_HOST, DEFAULT_HOST, resolve_hook_host
from aelfrice.stream_encoding import ensure_utf8_streams, read_payload_text
from aelfrice.config_discovery import hook_workspace
from aelfrice.hook_payload import normalize_hook_payload, payload_prompt_id

# Imported lazily to keep module import fast for the hook hot path.
# `_git_common_dir` is reused from cli.py; if that import is ever
# heavy at import time the hook caller still pays it once per event.

SCHEMA_VERSION: Final[int] = 1
TURNS_FILENAME: Final[str] = "turns.jsonl"
ARCHIVE_DIRNAME: Final[str] = "archive"
TRANSCRIPTS_SUBDIR: Final[str] = "transcripts"
# Declaration only: resolved lazily via `__getattr__` / `_legacy_transcripts_dir()`
# so importing `transcript_logger` never calls `Path.home()` (#1930).
LEGACY_TRANSCRIPTS_DIR: Path


def _legacy_transcripts_dir() -> Path:
    override = globals().get("LEGACY_TRANSCRIPTS_DIR")
    if isinstance(override, Path):
        return override
    return safe_home() / ".aelfrice" / "transcripts"


def __getattr__(name: str) -> Any:
    if name == "LEGACY_TRANSCRIPTS_DIR":
        return _legacy_transcripts_dir()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

EVENT_USER_PROMPT_SUBMIT: Final[str] = "UserPromptSubmit"
EVENT_STOP: Final[str] = "Stop"
EVENT_PRE_COMPACT: Final[str] = "PreCompact"
EVENT_POST_COMPACT: Final[str] = "PostCompact"

# #1439: both hosts write an interrupt as a *user*-role record whose only
# content is a harness-generated marker. The Claude-host harness writes
# "[Request interrupted by user]" or "[Request interrupted by user for tool
# use]" (every local occurrence shares the first prefix); the Codex CLI
# writes a `<turn_aborted>` block ("The user interrupted the previous turn
# on purpose...", every local occurrence the record's only segment).
# Neither is a new prompt, so neither may end the tail scan -- the partial
# text the interrupted turn produced is the right answer.
_INTERRUPT_MARKER_PREFIXES: Final[tuple[str, ...]] = (
    "[Request interrupted by user",
    "<turn_aborted>",
)

# #1439: Codex writes three more user-role records that nobody typed. The
# environment block (and the plugin list that rides with it) is re-injected
# after a compaction or a resume, immediately before the real prompt; a
# `<user_shell_command>` record is the transcript of a command the user ran
# in the TUI, written between `exec_command_end` and `task_complete` with no
# model call in between. Same class as the abort marker -- harness-generated
# records, not turn starts -- so the same rule applies to them.
_SYNTHETIC_RECORD_PREFIXES: Final[tuple[str, ...]] = (
    "<environment_context>",
    "<recommended_plugins>",
    "<user_shell_command>",
)

# Matched on either host shape: the tags are Codex's, but the predicate is
# shared, so a Claude-host prompt that opened with one of them would be read
# as harness text too. That is the same trade already taken for
# `<turn_aborted>`, and no local Claude-host user record matches any of them.
_HARNESS_RECORD_PREFIXES: Final[tuple[str, ...]] = (
    _INTERRUPT_MARKER_PREFIXES + _SYNTHETIC_RECORD_PREFIXES
)

# #968: consecutive-duplicate guard. A turn whose (session_id, role, text)
# matches the file's previous turn line within this window is treated as a
# re-fire of one event (duplicated hook registration produces N identical
# lines ~20ms apart) and dropped. Wide enough to absorb a burst, narrow
# enough that a deliberate resend of the same prompt seconds later still logs.
# A resend inside the window still logs when the two lines carry different
# host prompt ids (#1954).
DUP_WINDOW_SECONDS: Final[float] = 2.0
# Bytes scanned from the tail of turns.jsonl to find the previous line.
# Bounds the dedup read at O(1) in file size, holding the per-append cost
# inside the sub-10ms budget even when rotation has not run recently.
_TAIL_READ_BYTES: Final[int] = 65536
# #1956: longest wait, in seconds, for the lock that makes the duplicate
# guard's read and append one step. The host runs a duplicated registration
# in parallel, so the guard needs the lock to see the other copy's line. A
# holder keeps the lock for one tail read and one append, well under this.
# Past it, the turn is appended through the unlocked guard, so the hook
# never stalls.
_TURN_LOCK_TIMEOUT_SECONDS: float = 0.25
_TURN_LOCK_POLL_SECONDS: Final[float] = 0.005

PASTE_COUNT_MAX_CHARS: Final[int] = 2_000_000
"""Longest prompt the logger counts pastes in (#1955).

The count is linear in the prompt's length and runs before the line is
appended, on a hook with no timeout. At this bound it measured 0.07 s on
plain text and 0.15 to 0.28 s on floods of unclosed openers, on laptops.
The bound caps that work whatever the prompt holds; a longer prompt's
line goes out without the paste fields.
"""

# #1780: bytes read from the tail of the host transcript to find the record
# for the prompt being submitted. The host writes that record before it
# fires `UserPromptSubmit`, so it sits near the end of the file. The window
# grows by `_HOST_TAIL_PROMPT_FACTOR` bytes per prompt byte, because JSON
# escaping can widen each byte of the prompt up to six bytes (`\uXXXX`).
_HOST_TAIL_READ_BYTES: Final[int] = 262144
_HOST_TAIL_PROMPT_FACTOR: Final[int] = 6

# #1011: Stop-cadence ingestion flush. Belief ingestion historically fired
# ONLY on the PreCompact rotation (`_handle_pre_compact`). A session that
# ends without compacting logged its turns to turns.jsonl but never folded
# them into beliefs, so a fresh session could not recall what the user
# stated — the core-capture failure. On Stop, once >= STOP_FLUSH_TURNS new
# turns have accumulated since the last flush, spawn `aelf ingest-transcript`
# over the LIVE turns.jsonl. Ingestion is idempotent per (source_label,
# sentence), so re-ingesting the live file captures only new statements and
# never inflates the store; the file is NOT rotated, so the rebuilder / UPS
# recent-turns window (which reads the live turns.jsonl) is left intact.
DEFAULT_STOP_FLUSH_TURNS: Final[int] = 12
STOP_FLUSH_TURNS_ENV: Final[str] = "AELFRICE_INGEST_STOP_FLUSH_TURNS"
STOP_FLUSH_CURSOR_FILENAME: Final[str] = ".stop_flush_cursor"


def transcripts_dir() -> Path:
    """Resolve the transcripts directory path.

    Resolution order mirrors `cli.db_path()`:
    1. `$AELFRICE_TRANSCRIPTS_DIR` (explicit override).
    2. `transcripts/` beside the store a `[store]` marker selects
       (#1796). Turns written in one marker folder are ingested into
       that folder's store, so they can't share a log with the
       repository's other folders.
    3. `<git-common-dir>/aelfrice/transcripts/` when in a git work-tree.
    4. `~/.aelfrice/transcripts/` (non-git fallback).

    `$AELFRICE_DB` does not move the log, as before markers existed. A
    marker that names no usable store raises `StoreMarkerError` rather
    than logging the turn to the shared directory.

    The git-tree path lives under `.git/`, which git does not track,
    so transcripts never cross the git boundary.
    """
    override = os.environ.get("AELFRICE_TRANSCRIPTS_DIR")
    if override:
        return Path(override)
    from aelfrice.db_paths import (  # noqa: PLC0415
        STORE_RULE_MARKER,
        _git_common_dir,
        resolve_store,
    )

    selection = resolve_store()
    if selection.rule == STORE_RULE_MARKER:
        return selection.path.parent / TRANSCRIPTS_SUBDIR
    git_dir = _git_common_dir()
    if git_dir is not None:
        return git_dir / "aelfrice" / TRANSCRIPTS_SUBDIR
    return _legacy_transcripts_dir()


def turns_path() -> Path:
    return transcripts_dir() / TURNS_FILENAME


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _utc_compact_ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _new_turn_id() -> str:
    return f"{_utc_compact_ts()}-{secrets.token_hex(4)}"


_MINTED_TURN_ID_RE: Final[re.Pattern[str]] = re.compile(
    r"\d{8}T\d{12}Z-[0-9a-f]{8}",
)
"""The shape of an id `_new_turn_id` mints, which no host UUID has."""


def _read_payload(
    stdin: IO[str],
    stderr: IO[str] | None = None,
    *,
    host: str = DEFAULT_HOST,
) -> dict[str, object] | None:
    raw = read_payload_text(stdin, stderr)
    if raw is None or not raw.strip():
        return None
    try:
        payload = json.loads(raw)  # pyright: ignore[reportAny]
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    return normalize_hook_payload(cast(dict[str, object], payload), host=host)


def _turn_context() -> dict[str, str | None]:
    """Per-turn context written into every JSONL line.

    Limited to fields cheap enough to collect within the sub-10ms
    per-turn budget. `git rev-parse` / `git symbolic-ref` would each
    fork a subprocess (~5-15ms on macOS), so branch/HEAD are
    deliberately omitted from the hot path. They can be enriched
    later by `ingest_jsonl` when it consumes the archive (which has
    a more generous budget than the live hook).
    """
    return {"cwd": os.getcwd()}


def _append_jsonl(path: Path, line: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(line, ensure_ascii=False, separators=(",", ":"))
    with path.open("a", encoding="utf-8") as f:
        f.write(serialized)
        f.write("\n")


def _parse_iso(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _read_tail_records(
    path: Path, *, extra_bytes: int = 0,
) -> list[dict[str, object]]:
    """Return parsed JSON object records in the bounded tail of `path`.

    Reads `_TAIL_READ_BYTES + max(0, extra_bytes)` bytes so records larger
    than `_TAIL_READ_BYTES` remain visible to the duplicate guard while
    small records stay near the 64 KB window (#1999). Drops a partial
    first segment when reading from mid-file and skips non-dict lines.
    """
    window = _TAIL_READ_BYTES + max(0, extra_bytes)
    try:
        with path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            start = max(0, size - window)
            _ = f.seek(start)
            chunk = f.read()
    except OSError:
        return []
    if not chunk:
        return []
    segments = chunk.split(b"\n")
    # When the window starts mid-file the first segment is a partial line;
    # drop it so a truncated record is never mistaken for a complete one.
    if start > 0 and len(segments) > 1:
        segments = segments[1:]
    records: list[dict[str, object]] = []
    for raw in segments:
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw.decode("utf-8"))  # pyright: ignore[reportAny]
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if isinstance(obj, dict):
            records.append(cast(dict[str, object], obj))
    return records


def _read_last_turn_line(
    path: Path, *, extra_bytes: int = 0,
) -> dict[str, object] | None:
    """Return the last turn record in `path`, or None.

    Records without a `role`, such as compaction markers, are skipped, so
    a marker that lands between two copies of one turn doesn't hide the
    first copy from the guard (#1967 review).
    """
    records = _read_tail_records(path, extra_bytes=extra_bytes)
    for record in reversed(records):
        if "role" in record:
            return record
    return None


def _newest_archive_path(live_path: Path) -> Path | None:
    """Return the newest rotated `turns-*.jsonl` beside `live_path`, if any."""
    archive_dir = live_path.parent / ARCHIVE_DIRNAME
    try:
        candidates = sorted(
            p for p in archive_dir.iterdir()
            if p.is_file() and p.name.startswith("turns-") and p.suffix == ".jsonl"
        )
    except OSError:
        return None
    return candidates[-1] if candidates else None


def _has_matching_prompt_id_turn(
    records: list[dict[str, object]], *, turn_id: str, role: str,
) -> bool:
    """True when `records` already hold a turn line with `(turn_id, role)` (#2000)."""
    return any(
        rec.get("turn_id") == turn_id and rec.get("role") == role
        for rec in records
    )


def _is_host_prompt_id(value: object) -> bool:
    """True when a line's `turn_id` is the host's prompt id (#1954).

    A line carries either the validated prompt id or an id `_new_turn_id`
    minted, so any string that doesn't have the minted shape is a prompt id.
    """
    if not isinstance(value, str):
        return False
    return _MINTED_TURN_ID_RE.fullmatch(value) is None


def _distinct_prompt_ids(
    last: dict[str, object], candidate: dict[str, object],
) -> bool:
    """True when both lines carry a host prompt id and the ids differ (#1954).

    A duplicated registration re-fires one payload, so its copies share a
    prompt id. Two different prompt ids are two prompts, even with one text.
    """
    last_id = last.get("turn_id")
    cand_id = candidate.get("turn_id")
    return (
        last_id != cand_id
        and _is_host_prompt_id(last_id)
        and _is_host_prompt_id(cand_id)
    )


def _is_consecutive_duplicate(
    last: dict[str, object] | None,
    candidate: dict[str, object],
    *,
    ignore_window: bool = False,
) -> bool:
    """True when `candidate` repeats `last` within DUP_WINDOW_SECONDS (or always when ``ignore_window`` is set).

    Match key is (session_id, role, text). A minted turn_id is not in the
    key, because the burst that motivates this guard carries distinct
    minted turn_ids (#968). When both lines carry the host's prompt id and
    the ids differ, they are two prompts and never match (#1954).
    A record missing a parseable `ts` compares unequal unless ``ignore_window``
    is True (#2189 Antigravity PreInvocation omitted invocationNum fallback).
    `_read_last_turn_line` passes over compaction markers.
    """
    if last is None:
        return False
    for field in ("role", "text", "session_id"):
        if last.get(field) != candidate.get(field):
            return False
    if _distinct_prompt_ids(last, candidate):
        return False
    if ignore_window:
        return True
    last_ts = _parse_iso(last.get("ts"))
    cand_ts = _parse_iso(candidate.get("ts"))
    if last_ts is None or cand_ts is None:
        return False
    return abs((cand_ts - last_ts).total_seconds()) <= DUP_WINDOW_SECONDS


def _debug_log(message: str, *args: object) -> None:
    """Emit a debug diagnostic without importing `logging` on the hot path."""
    import logging  # noqa: PLC0415

    with contextlib.suppress(OSError, ValueError):
        logging.getLogger(__name__).debug(message, *args)


def _record_skipped_duplicate(*, role: str, session_id: str | None) -> None:
    """Note a dropped consecutive-duplicate turn in hook_audit.jsonl.

    Observability only (#968 acceptance): reuses the hook-audit sink so
    `aelf tail` and other readers see the skip alongside belief-injection
    rows, and inherits its rotation. Lazy import keeps this off the normal
    append path — it runs only when a duplicate is actually detected, which
    is rare. Fully fail-soft: audit-disabled, an in-memory DB, or any
    import / I/O error is swallowed per the non-blocking contract.
    """
    try:
        from aelfrice.db_paths import db_path  # noqa: PLC0415
        from aelfrice.hook_audit import (  # noqa: PLC0415
            _append_audit,
            _audit_path_for_db,
            load_hook_audit_config,
        )

        cfg = load_hook_audit_config()
        if not cfg.enabled:
            return
        p = db_path()
        if str(p) == ":memory:":
            return
        record: dict[str, object] = {
            "ts": _now_iso(),
            "hook": "transcript_logger",
            "event": "skipped_duplicate",
            "role": role,
            "session_id": session_id,
        }
        _append_audit(_audit_path_for_db(p), record, cfg.max_bytes)
    except Exception as exc:
        # Fail-soft by design: this audit write is observability-only, so
        # any import or I/O error must not propagate and break the
        # non-blocking transcript-logger hook path (#968).
        _debug_log("skipped_duplicate audit write failed: %s", exc)


def _append_turn(
    line: dict[str, object], *, ignore_dup_window: bool = False,
) -> None:
    """Append a turn line, dropping a consecutive duplicate (#968, #2189).

    Guards only turn lines (user/assistant); compaction markers append via
    `_append_jsonl` directly and are never deduped. When the previous
    record in turns.jsonl matches on (session_id, role, text) within
    DUP_WINDOW_SECONDS (or regardless of window when ``ignore_dup_window``
    is set), the write is skipped and the drop is noted in hook_audit.jsonl.

    #1956: the host starts a duplicated registration's copies in parallel,
    so the read and the append run under an advisory lock on a sibling
    `turns.jsonl.lock`. A lock still held after `_TURN_LOCK_TIMEOUT_SECONDS`
    falls back to the unlocked guard, and a host or filesystem that can't
    lock runs it unlocked too, so the hook never blocks or drops a turn.
    """
    path = turns_path()
    with _turn_lock(path):
        _append_unless_duplicate(path, line, ignore_dup_window=ignore_dup_window)


@contextlib.contextmanager
def _turn_lock(path: Path) -> Generator[None, None, None]:
    """Hold `<path>.lock` for the block, or run it unlocked.

    #1956. Waits up to `_TURN_LOCK_TIMEOUT_SECONDS`; when the lock is held
    elsewhere past that, or can't be taken here, the block runs unlocked.
    Uses `file_lock` directly rather than `session_ring`, whose
    module-level `db_paths` import added about 9 ms to a run with
    `$AELFRICE_TRANSCRIPTS_DIR` set. One `finally` closes the descriptor
    whatever the wait or the block raises (#1967).
    """
    from aelfrice.file_lock import try_lock_exclusive, unlock  # noqa: PLC0415

    lock_path = path.with_name(path.name + ".lock")
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    except OSError:
        yield
        return
    locked = False
    try:
        deadline = time.monotonic() + _TURN_LOCK_TIMEOUT_SECONDS
        while True:
            try:
                try_lock_exclusive(fd)
                locked = True
                break
            except BlockingIOError:
                # Contention, normalised to BlockingIOError on every backend.
                if time.monotonic() >= deadline:
                    break
                time.sleep(_TURN_LOCK_POLL_SECONDS)
            except OSError:
                # The file system can't lock: nothing to wait for.
                break
        yield
    finally:
        if locked:
            try:
                unlock(fd)
            except OSError:
                # Closing the descriptor below releases the lock anyway.
                pass
        try:
            os.close(fd)
        except OSError:
            # Best-effort: the descriptor is unusable either way.
            pass


def _append_unless_duplicate(
    path: Path, line: dict[str, object], *, ignore_dup_window: bool = False,
) -> None:
    try:
        serialized_len = len((json.dumps(line) + "\n").encode("utf-8"))
    except (TypeError, ValueError):
        serialized_len = 0
    live_records = _read_tail_records(path, extra_bytes=serialized_len)
    cand_id = line.get("turn_id")
    cand_role = line.get("role")
    is_dup = False
    if (
        _is_host_prompt_id(cand_id)
        and isinstance(cand_id, str)
        and isinstance(cand_role, str)
    ):
        is_dup = _has_matching_prompt_id_turn(
            live_records, turn_id=cand_id, role=cand_role,
        )
        if not is_dup and not any("role" in rec for rec in live_records):
            archive = _newest_archive_path(path)
            if archive is not None:
                arch_records = _read_tail_records(
                    archive, extra_bytes=serialized_len,
                )
                is_dup = _has_matching_prompt_id_turn(
                    arch_records, turn_id=cand_id, role=cand_role,
                )
        if not is_dup:
            last = next(
                (rec for rec in reversed(live_records) if "role" in rec), None,
            )
            is_dup = _is_consecutive_duplicate(
                last, line, ignore_window=ignore_dup_window,
            )
    else:
        if serialized_len <= _TAIL_READ_BYTES // 2:
            last = _read_last_turn_line(path)
        else:
            tail = _read_tail_records(path, extra_bytes=serialized_len)
            last = next((rec for rec in reversed(tail) if "role" in rec), None)
        is_dup = _is_consecutive_duplicate(
            last, line, ignore_window=ignore_dup_window,
        )
    if is_dup:
        role = cand_role
        sid = line.get("session_id")
        _record_skipped_duplicate(
            role=role if isinstance(role, str) else "",
            session_id=sid if isinstance(sid, str) else None,
        )
        return
    _append_jsonl(path, line)
    if _headless_captured:
        # Stage 0, W04 delivered: this run recorded a headless turn.
        feature_sites.delivered("W04", once=True)


def _append_skipped_prompt_marker(
    payload: dict[str, object], *, reason: str,
) -> None:
    """Record a text-free `prompt_skipped` marker when a valid host `prompt_id`
    is dropped so `injection_events.turn_id` remains joinable without putting
    dropped prompt text into `turns.jsonl` (#1998)."""
    prompt_id = payload_prompt_id(payload)
    if prompt_id is None:
        return
    session_id = payload.get("session_id")
    sid = session_id if isinstance(session_id, str) else None
    path = turns_path()
    marker: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "ts": _now_iso(),
        "event": "prompt_skipped",
        "turn_id": prompt_id,
        "reason": reason,
        "session_id": sid,
    }
    with _turn_lock(path):
        live_records = _read_tail_records(path)
        already = any(
            rec.get("event") == "prompt_skipped" and rec.get("turn_id") == prompt_id
            for rec in live_records
        )
        if not already and not any("role" in rec for rec in live_records):
            archive = _newest_archive_path(path)
            if archive is not None:
                arch_records = _read_tail_records(archive)
                already = any(
                    rec.get("event") == "prompt_skipped"
                    and rec.get("turn_id") == prompt_id
                    for rec in arch_records
                )
        if not already:
            _append_jsonl(path, marker)


_headless_captured: bool = False
"""Stage 0: True once this run's headless check let a headless turn through."""


def _build_turn_line(
    *,
    role: str,
    text: str,
    session_id: str | None,
    ctx: dict[str, str | None],
    prompt_id: str | None = None,
) -> dict[str, object]:
    """One turn line. `turn_id` is `prompt_id` when given, else a fresh id.

    #1954: the caller passes the payload's validated `prompt_id`
    (`aelfrice.hook_payload.payload_prompt_id`), which the retrieval hook also
    writes as `injection_events.turn_id`, so the two join exactly. Without
    one the line gets its own random id, as it did before.
    """
    return {
        "schema_version": SCHEMA_VERSION,
        "ts": _now_iso(),
        "role": role,
        "text": text,
        "session_id": session_id,
        "turn_id": prompt_id or _new_turn_id(),
        "context": ctx,
    }


def last_assistant_text(transcript_path: str | None) -> str | None:
    """Public wrapper around `_last_assistant_text` for subagent capture."""
    return _last_assistant_text(transcript_path)


def _last_assistant_text(transcript_path: str | None) -> str | None:
    """Best-effort scan of the host transcript for the final
    assistant message text. Tolerant of format drift: returns None
    if anything goes wrong rather than raising.

    The transcript is a JSONL file whose per-line shape depends on
    the host (session transcript, Codex CLI rollout log, or
    Antigravity transcript) and varies across host versions. We scan
    from the tail and try each known shape per line, so schema
    selection is per-record rather than per-file.

    The scan stops at the user prompt that opened the current turn
    (#1439). Without that bound a turn ending in a tool call or an
    interrupt walked past the boundary and returned the *previous*
    turn's answer, which the Stop hook then wrote as the answer to
    this turn. None is the correct result for a turn that produced
    no assistant text; the one caller (`_handle_stop`) already
    degrades it to an empty stub row.
    """
    if not transcript_path:
        return None
    p = Path(transcript_path)
    if not p.is_file():
        return None
    try:
        with p.open("r", encoding="utf-8") as f:
            lines = f.readlines()
    except (OSError, UnicodeDecodeError):
        return None
    for raw_line in reversed(lines):
        if not raw_line.strip():
            continue
        try:
            obj = json.loads(raw_line)  # pyright: ignore[reportAny]
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        obj_typed = cast(dict[str, object], obj)
        # Try each known shape; degrade silently on miss.
        text = _assistant_text_claude(obj_typed)
        if text is None:
            text = _assistant_text_codex(obj_typed)
        if text is None:
            text = _assistant_text_antigravity(obj_typed)
            if text is not None:
                truncated = obj_typed.get("truncated_fields")
                if (
                    isinstance(truncated, list)
                    and "content" in cast(list[object], truncated)
                ):
                    full_text = _resolve_antigravity_full_content(
                        p, obj_typed.get("step_index"),
                    )
                    if full_text is not None:
                        text = full_text
        if text is not None:
            return text
        if _is_turn_start_user_record(obj_typed):
            # Turn boundary reached with no assistant text behind it.
            return None
    return None


def _is_turn_start_user_record(obj: dict[str, object]) -> bool:
    """True when this record is the user prompt that opens a turn.

    Host-agnostic (#1439): it recognises the Claude-host shape
    (top-level `role`/`type` == "user"), the Codex rollout shape
    (`payload.role` == "user" on a `message` item), and the
    Antigravity shape (`type` == "USER_INPUT" and `source` ==
    "USER_EXPLICIT"), mirroring the three assistant extractors. On
    Antigravity, `SYSTEM_MESSAGE`, `GENERIC` (tool results),
    `CHECKPOINT`, and `ERROR_MESSAGE` records are not turn starts.
    Both Claude-host and Codex content flow through the same
    exclusions below.

    Four kinds of user-role record are *not* turn starts, because
    stopping the scan at one discards assistant text the current turn
    really produced:

    * anything carrying a tool_result segment. The Claude-host shape puts
      mid-turn tool results in user records, and other segments (a
      <system-reminder> as a sibling text segment) can ride along, so
      the test is "carries a tool_result", not "carries only tool
      results". Codex keeps these in `function_call_output` items,
      which are not messages, so this arm can only fire on the
      Claude-host shape.
    * the interrupt marker either harness writes as a plain user record
      — `[Request interrupted by user...]` on the Claude-host shape,
      `<turn_aborted>` on Codex. Both are matched by prefix through
      `_is_harness_record_text`, under both content encodings.
    * the other synthetic records Codex writes —
      `<environment_context>`, `<recommended_plugins>`,
      `<user_shell_command>` — matched by the same prefix rule. A shell
      command run in the TUI is recorded as a user message but calls no
      model, and the environment block is re-injected on resume just
      ahead of the real prompt, which still bounds the scan.
    * anything the host flags `isMeta` — caveat banners, skill
      preambles, Stop-hook feedback: harness text, not a prompt. Codex
      rollout records carry no such flag, so this arm too can only fire
      on the Claude-host shape.

    What is *not* excluded, deliberately: the Claude-host records that
    are harness-shaped but do open a turn the model answers — slash
    commands (`<command-name>`), `<task-notification>` records and
    local command output. Excluding those would suppress real answers.
    """
    if obj.get("type") == "USER_INPUT" and obj.get("source") == "USER_EXPLICIT":
        return True
    if obj.get("type") == "response_item":
        payload = obj.get("payload")
        if not isinstance(payload, dict):
            return False
        payload_typed = cast(dict[str, object], payload)
        if payload_typed.get("type") != "message":
            return False
        if payload_typed.get("role") != "user":
            return False
        return _user_content_opens_a_turn(payload_typed.get("content"))
    if (obj.get("role") or obj.get("type")) != "user":
        return False
    if obj.get("isMeta"):
        return False
    msg = obj.get("message")
    if not isinstance(msg, dict):
        return True
    msg_typed = cast(dict[str, object], msg)
    return _user_content_opens_a_turn(msg_typed.get("content"))


def _user_content_opens_a_turn(content: object) -> bool:
    """True unless this user-record content is tool plumbing or a marker.

    Shared by both host shapes (#1439), so the tool_result and
    harness-record exclusions apply wherever the content can carry
    them rather than only on the Claude-host arm.
    """
    if isinstance(content, str):
        return not _is_harness_record_text(content)
    if not isinstance(content, list) or not content:
        return True
    texts: list[str] = []
    for seg in cast(list[object], content):
        if not isinstance(seg, dict):
            continue
        seg_typed = cast(dict[str, object], seg)
        if seg_typed.get("type") == "tool_result":
            return False
        t = seg_typed.get("text")
        if isinstance(t, str):
            texts.append(t)
    # Text-only content that says nothing but harness boilerplate is the
    # marker record; anything else with text in it is a real prompt, so a
    # record carrying a marker *and* a typed segment still opens a turn.
    return not (texts and all(_is_harness_record_text(t) for t in texts))


def _is_harness_record_text(text: str) -> bool:
    """True for either host's harness-written record text (#1439).

    Covers both interrupt markers and Codex's other synthetic records;
    see `_INTERRUPT_MARKER_PREFIXES` / `_SYNTHETIC_RECORD_PREFIXES`.
    """
    stripped = text.strip()
    return any(stripped.startswith(p) for p in _HARNESS_RECORD_PREFIXES)


def _assistant_text_claude(obj: dict[str, object]) -> str | None:
    """Extract assistant text from one Claude-host transcript record.

    Shape: top-level `role` (or `type`) == "assistant"; text under
    `message.content` as a string or a list of `{"text": ...}`
    segments, with a top-level `text` field as fallback.
    """
    role = obj.get("role") or obj.get("type")
    if role != "assistant":
        return None
    msg = obj.get("message")
    if isinstance(msg, dict):
        msg_typed = cast(dict[str, object], msg)
        content = msg_typed.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            # collected text segments
            parts: list[str] = []
            for seg in cast(list[object], content):
                if isinstance(seg, dict):
                    seg_typed = cast(dict[str, object], seg)
                    t = seg_typed.get("text")
                    if isinstance(t, str):
                        parts.append(t)
            if parts:
                return "".join(parts)
    text = obj.get("text")
    if isinstance(text, str):
        return text
    return None


def _assistant_text_codex(obj: dict[str, object]) -> str | None:
    """Extract assistant text from one Codex CLI rollout record (#1051).

    Shape: {"type": "response_item", "payload": {"type": "message",
    "role": "assistant", "content": [{"type": "output_text",
    "text": "..."}]}}. Role and text are nested under `payload`, so
    the Claude parser never matches these records and Stop events
    used to fall through to an empty stub.
    """
    if obj.get("type") != "response_item":
        return None
    payload = obj.get("payload")
    if not isinstance(payload, dict):
        return None
    payload_typed = cast(dict[str, object], payload)
    if payload_typed.get("type") != "message":
        return None
    if payload_typed.get("role") != "assistant":
        return None
    content = payload_typed.get("content")
    if not isinstance(content, list):
        return None
    parts: list[str] = []
    for seg in cast(list[object], content):
        if not isinstance(seg, dict):
            continue
        seg_typed = cast(dict[str, object], seg)
        if seg_typed.get("type") not in ("output_text", "text"):
            continue
        t = seg_typed.get("text")
        if isinstance(t, str):
            parts.append(t)
    if parts:
        return "".join(parts)
    return None


def _assistant_text_antigravity(obj: dict[str, object]) -> str | None:
    """Extract assistant text from one Antigravity transcript record.

    Shape: ``{"type": "PLANNER_RESPONSE", "source": "MODEL", "content": "..."}``.
    Tool-only planner steps omit ``content`` (carrying only ``tool_calls`` or
    ``thinking``) and return ``None`` so the backward scan skips them.
    """
    if obj.get("type") != "PLANNER_RESPONSE":
        return None
    if obj.get("source") != "MODEL":
        return None
    content = obj.get("content")
    if not isinstance(content, str) or not content.strip():
        return None
    return content


def _resolve_antigravity_full_content(
    transcript_path: Path, step_index: object,
) -> str | None:
    """Resolve untruncated ``content`` from sibling ``transcript_full.jsonl``.

    When compact ``transcript.jsonl`` lists ``"content"`` in ``truncated_fields``,
    scan sibling ``transcript_full.jsonl`` from the tail for the matching
    ``step_index`` and return its full model ``PLANNER_RESPONSE`` text. Fail-soft:
    returns ``None`` on missing file, I/O or JSON error, or missing entry so the
    caller keeps the compact ``content``.
    """
    if not isinstance(step_index, int) or isinstance(step_index, bool):
        return None
    if transcript_path.name == "transcript_full.jsonl":
        return None
    full_path = transcript_path.parent / "transcript_full.jsonl"
    if not full_path.is_file():
        return None
    try:
        with full_path.open("r", encoding="utf-8") as f:
            lines = f.readlines()
    except (OSError, UnicodeDecodeError):
        return None
    for raw_line in reversed(lines):
        if not raw_line.strip():
            continue
        try:
            obj = json.loads(raw_line)  # pyright: ignore[reportAny]
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        obj_typed = cast(dict[str, object], obj)
        rec_step = obj_typed.get("step_index")
        if isinstance(rec_step, bool) or rec_step != step_index:
            continue
        full_text = _assistant_text_antigravity(obj_typed)
        if full_text is not None:
            return full_text
    return None


CODEX_EXEC_MARKER_DIRNAME: Final[str] = "codex_exec_turns"
"""Per-session markers of a Codex turn `codex exec` started, beside the log."""

CODEX_EXEC_MARKER_MAX_AGE_S: Final[int] = 7 * 24 * 3600
"""A marker older than this is swept when another one is written."""

_CODEX_EXEC_MARKER_SWEEP_MAX: Final[int] = 1024
"""Most directory entries one sweep looks at."""


def _codex_exec_marker(session_id: object) -> Path | None:
    if not isinstance(session_id, str) or not session_id:
        return None
    name = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:32]
    return transcripts_dir() / CODEX_EXEC_MARKER_DIRNAME / name


def _mark_codex_exec_turn(payload: dict[str, object]) -> None:
    """Record that this session's current turn was started by `codex exec`.

    One small file per session holds the turn id, replaced atomically on
    each marked prompt, so the Stop for the same turn reads the prompt's
    decision instead of the rollout. A failed write raises, and the caller
    then captures the prompt; a failed sweep of markers older than
    `CODEX_EXEC_MARKER_MAX_AGE_S` does not.
    """
    path = _codex_exec_marker(payload.get("session_id"))
    turn_id = payload.get("turn_id")
    if path is None or not isinstance(turn_id, str):
        return
    from aelfrice.session_ring import _atomic_write  # noqa: PLC0415  # pyright: ignore[reportPrivateUsage]

    _atomic_write(path, turn_id)
    cutoff = datetime.now(timezone.utc).timestamp() - CODEX_EXEC_MARKER_MAX_AGE_S
    try:
        with os.scandir(path.parent) as entries:
            for entry in itertools.islice(entries, _CODEX_EXEC_MARKER_SWEEP_MAX):
                try:
                    if (entry.is_file(follow_symlinks=False)
                            and entry.stat(follow_symlinks=False).st_mtime < cutoff):
                        os.unlink(entry.path)
                except OSError:
                    continue  # gone or renamed under another session's sweep
    except OSError:
        pass  # the mark is written; a failed sweep must not undo the skip


def _codex_exec_turn_marked(payload: dict[str, object]) -> bool:
    """True when the prompt of this Codex turn was marked as `codex exec`."""
    path = _codex_exec_marker(payload.get("session_id"))
    turn_id = payload.get("turn_id")
    if path is None or not isinstance(turn_id, str):
        return False
    try:
        with path.open("rb") as f:
            marked = f.read(256)
    except OSError:
        return False
    return marked == turn_id.encode("utf-8")


def _skip_headless(payload: dict[str, object], *, at_stop: bool = False) -> bool:
    """True when this hook runs in a headless host session that is not captured.

    #1634: a headless session (`claude -p`, an Agent SDK app) is scripted,
    not a user's, so neither handler records it unless capture is
    configured. The host's entrypoint is the primary signal, for every
    host; the SESSION_ATTENDED flag is not, because background, daemon,
    and teammate sessions also set it to 0. Without a headless entrypoint,
    a Codex prompt is headless when the rollout says `codex exec` started
    its turn (`print_mode.is_codex_exec_turn`); the prompt marks the turn,
    and its Stop (`at_stop`) reads the mark and never the rollout, so a
    reply is skipped only when its prompt was. The override is read from
    the payload's `cwd`, the session's project. A malformed or non-bool
    setting reads as the default, so the turn is skipped; only an
    exception -- an import error, say -- records it, so a broken install
    never costs the logger a turn.
    """
    global _headless_captured
    try:
        from aelfrice.print_mode import (  # noqa: PLC0415
            CODEX_TURN_ID_KEY,
            is_codex_exec_turn,
            is_headless_hook_env,
            is_print_mode_capture_enabled,
        )

        headless = is_headless_hook_env()
        if not headless and CODEX_TURN_ID_KEY in payload:
            if at_stop:
                headless = _codex_exec_turn_marked(payload)
            else:
                headless = is_codex_exec_turn(
                    payload.get("transcript_path"),
                    payload.get("session_id"),
                    payload.get(CODEX_TURN_ID_KEY),
                )
                if headless:
                    _mark_codex_exec_turn(payload)
        cwd = payload.get("cwd")
        start = Path(cwd) if isinstance(cwd, str) and cwd else None
        if not headless:
            # Stage 0, W04 ran: every run that reaches this check counts
            # while the switch is on. An attended run reads the switch
            # only for the counter, quietly, so its stderr is unchanged.
            if feature_sites.record_check("W04"):
                with feature_sites.counting():
                    capture = is_print_mode_capture_enabled(start=start, quiet=True)
                if capture:
                    feature_sites.step_ran("W04")
            return False
        if not is_print_mode_capture_enabled(start=start):
            return True
        feature_sites.step_ran("W04")
        _headless_captured = True
        return False
    except Exception:
        return False


def is_scheduled_host_record(obj: dict[str, object]) -> bool:
    """True when the host flags this transcript record as not typed (#1780).

    The host writes a scheduled continuation prompt as a user record with
    `isMeta: true` and `turnOrigin: "scheduled"`. Either flag is enough.
    """
    return bool(obj.get("isMeta")) or obj.get("turnOrigin") == "scheduled"


def _prompt_is_scheduled(transcript_path: object, prompt: str) -> bool:
    """True when the host recorded `prompt` as a scheduled or meta turn (#1780).

    The `UserPromptSubmit` payload carries no such marker; only the host
    transcript record does. The scan reads a bounded window from the tail
    of `transcript_path`, so its cost does not depend on the file's size.
    It walks the window newest first and decides on the first `user`
    record whose string content equals `prompt`. It stops at the first
    `assistant` record, because the prompt being submitted has no answer
    yet: a match behind one is an earlier turn with the same text.

    Every failure reads as False, so the prompt is appended as it was
    before #1780: a missing or unreadable file, no matching record, a
    record the host has not written yet, or any exception the scan raises.
    """
    try:
        return _scan_host_tail(transcript_path, prompt)
    except Exception:
        return False


def _scan_host_tail(transcript_path: object, prompt: str) -> bool:
    """The scan behind `_prompt_is_scheduled`, which absorbs its exceptions.

    A line that does not parse is skipped, including one nested deeper
    than the decoder's recursion limit.
    """
    if not isinstance(transcript_path, str) or not transcript_path:
        return False
    window = _HOST_TAIL_READ_BYTES + _HOST_TAIL_PROMPT_FACTOR * len(
        prompt.encode("utf-8")
    )
    try:
        with open(transcript_path, "rb") as f:
            _ = f.seek(0, os.SEEK_END)
            size = f.tell()
            start = max(0, size - window)
            _ = f.seek(start)
            chunk = f.read(window)
    except OSError:
        return False
    segments = chunk.split(b"\n")
    # A window that starts mid-file opens on a partial line.
    if start > 0:
        segments = segments[1:]
    for raw in reversed(segments):
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw.decode("utf-8"))  # pyright: ignore[reportAny]
        except (ValueError, RecursionError):
            continue
        if not isinstance(obj, dict):
            continue
        rec = cast(dict[str, object], obj)
        kind = rec.get("type")
        if kind == "assistant":
            return False
        if kind != "user":
            continue
        msg = rec.get("message")
        if not isinstance(msg, dict):
            continue
        if cast(dict[str, object], msg).get("content") != prompt:
            continue
        return is_scheduled_host_record(rec)
    return False


def _note(stderr: IO[str] | None, message: str) -> None:
    """One `aelf-logger:` line on `stderr`; a failing write is dropped.

    The note must never cost the line it is about, so any error from the
    stream, such as a closed pipe, is swallowed.
    """
    try:
        print(f"aelf-logger: {message}", file=sys.stderr if stderr is None else stderr)
    except Exception as exc:  # noqa: BLE001 - a note never stops the append
        _debug_log("stderr note write failed: %s", exc)


def _handle_user_prompt_submit(
    payload: dict[str, object], stderr: IO[str] | None = None,
) -> None:
    prompt = payload.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return
    if _skip_headless(payload):
        return
    # #1780: a scheduled continuation prompt is the model's own text, replayed
    # as a user turn. The host marks it only in its transcript.
    if _prompt_is_scheduled(payload.get("transcript_path"), prompt):
        _append_skipped_prompt_marker(payload, reason="scheduled")
        return
    # #747: harness-wrapper prompts (<task-notification>, <summary>Monitor,
    # <tool-result>, etc.) carry no user intent and crowd real turns out of
    # the rebuilder's recent-turns window. Gate the append on the same
    # noise predicate ingest.py uses; fail-soft so a noise_filter import
    # error never breaks the logger.
    try:
        from aelfrice.noise_filter import (  # noqa: PLC0415
            cut_relay,
            is_transcript_noise,
            is_transcript_scaffolding,
        )

        # The rebuilder reads this log, so the row leaves out relay text that
        # opens the prompt. See `cut_relay` for what counts as relay. The
        # gates below read what the cut leaves first. When they would drop
        # it, such as a task notification or a bare "Yes." after the relay,
        # the row is the whole prompt, gated as main gates it, so a cut never
        # costs the row a typed word. A relay with nothing after it writes no
        # row.
        cut = cut_relay(prompt)
        if not cut.strip():
            _append_skipped_prompt_marker(payload, reason="relay_only")
            return
        # #1371 §1. Two different questions, and conflating them dropped
        # real turns. A *structural* marker — a harness tag, a glyph, a
        # pasted command — describes the whole payload, so the prompt goes
        # as a unit. An ack or a progress emit describes only the sentence
        # it is in, so a prompt is dropped for those reasons only when
        # every sentence in it is noise.
        #
        # Not sentence-granularity across the board, which is what #1371's
        # acceptance text asks for: measured on this repo's 6,274 archived
        # user prompts, that reading would have *kept* 751 multi-sentence
        # `<task-notification>` blocks, because their prose lines are not
        # individually noise. That is precisely the flooding #747 added
        # this gate to stop.
        drop_reason = "noise"
        for prompt in dict.fromkeys((cut, prompt)):
            if is_transcript_scaffolding(prompt):
                drop_reason = "scaffolding"
                continue
            if is_transcript_noise(prompt):
                from aelfrice.extraction import extract_sentences  # noqa: PLC0415

                # `all([])` is True, so a prompt whose sentences all fall below
                # `extraction._MIN_LEN`, such as a bare "Yes.", is still dropped.
                # An explicit `not parts or` would be dead, and worse: it would
                # short-circuit the quantifier on exactly the prompts a bare-ack
                # test drives, so no test could tell `all` from `any`.
                parts = [s for s in extract_sentences(prompt) if s.strip()]
                if all(is_transcript_noise(s) for s in parts):
                    drop_reason = "noise"
                    continue
            break
        else:
            _append_skipped_prompt_marker(payload, reason=drop_reason)
            return
    except Exception as exc:
        # Fail-soft: any noise_filter regression falls through to the
        # plain-append path. Do not write to stderr here — this hook runs on
        # every user prompt and its stderr leaks into the harness output, so
        # debug logging avoids UX regression while preserving diagnostics.
        _debug_log("noise_filter gate failed; falling through to plain append: %s", exc)
    session_id = payload.get("session_id")
    sid = session_id if isinstance(session_id, str) else None
    line = _build_turn_line(
        role="user", text=prompt, session_id=sid, ctx=_turn_context(),
        prompt_id=payload_prompt_id(payload),
    )
    # #1955: integer counts only, so the line says how much of its text
    # was pasted without keeping anything new, by ingest's own reading of
    # the text. Losing the counts is better than losing the line: a prompt
    # over the size bound, or any error from the import or the count, sends
    # the line out without the two fields, which readers treat as unknown,
    # never with false zeros. Unlike the noise gate above, which would write
    # to stderr on ordinary prompts, this writes one stderr note, and only
    # on those rare paths, so a lost count is never silent; the note goes
    # through `_note`, which can't raise.
    if len(prompt) > PASTE_COUNT_MAX_CHARS:
        _note(
            stderr,
            f"paste counts skipped (prompt over {PASTE_COUNT_MAX_CHARS} characters)",
        )
    else:
        try:
            from aelfrice.noise_filter import paste_fields  # noqa: PLC0415

            counts = paste_fields(prompt)
        except Exception as exc:  # noqa: BLE001 - the line must be written
            _note(stderr, f"paste counts skipped ({type(exc).__name__})")
        else:
            line["paste_blocks"], line["paste_bytes"] = counts
    raw_inv = payload.get("invocationNum")
    has_valid_inv = (
        isinstance(raw_inv, int)
        and not isinstance(raw_inv, bool)
        and raw_inv >= 0
    )
    ignore_dup_window = (
        payload.get("hook_event_name") == "PreInvocation" and not has_valid_inv
    )
    _append_turn(line, ignore_dup_window=ignore_dup_window)


def _stop_payload_assistant_text(payload: dict[str, object]) -> str | None:
    """Assistant text carried directly on the Stop payload (#1051).

    Codex CLI 0.146.1 sends `transcript_path: null` and puts the
    answer in `last_assistant_message`, so the rollout parser has
    no file to read and every turn used to degrade to a stub.
    Whitespace-only values count as absent — they carry no answer
    content and must fall through to the transcript instead of
    suppressing it.
    """
    raw = payload.get("last_assistant_message")
    if not isinstance(raw, str) or not raw.strip():
        return None
    return raw


def _handle_stop(payload: dict[str, object]) -> None:
    # #1634: a headless session's reply is not recorded, and its transcript
    # is not read for one. The flush below still runs: it folds turns other
    # sessions already logged.
    if not _skip_headless(payload, at_stop=True):
        _append_stop_reply(payload)
    # #1011: fold accumulated turns into beliefs without waiting for a
    # compaction. Fail-soft: a flush error must never break turn logging.
    _maybe_stop_flush(transcripts_dir())


def extract_stop_assistant_text(payload: Mapping[str, object]) -> str | None:
    """Return the assistant's reply text from a Stop hook payload, or None.

    Checks ``last_assistant_message`` first (e.g., Codex CLI), then falls back
    to scanning ``transcript_path`` for the latest assistant message in the
    current turn.
    """
    text = _stop_payload_assistant_text(cast(dict[str, object], payload))
    if text is None:
        transcript_path = payload.get("transcript_path")
        text_path = (
            transcript_path if isinstance(transcript_path, str) else None
        )
        text = _last_assistant_text(text_path)
    return text


def _append_stop_reply(payload: dict[str, object]) -> None:
    # Ordered adapter (#1051): the payload field wins when present,
    # then the host transcript. Exactly one assistant row is written
    # either way, so a payload field plus a readable rollout cannot
    # duplicate the turn.
    text = extract_stop_assistant_text(payload)
    if not text:
        # No accessible assistant text — write a stub line so the
        # rebuilder can still see a turn boundary. role='assistant'
        # with empty text degrades gracefully in ingest_jsonl
        # (extract_sentences returns []).
        text = ""
    session_id = payload.get("session_id")
    sid = session_id if isinstance(session_id, str) else None
    # #1954: in a live probe the host sent each turn's Stop the same
    # `prompt_id` as its UserPromptSubmit (7 of 7), so the answer's line
    # carries its prompt's id.
    line = _build_turn_line(
        role="assistant", text=text, session_id=sid, ctx=_turn_context(),
        prompt_id=payload_prompt_id(payload),
    )
    _append_turn(line)


def _reset_seen_beliefs_on_compaction(session_id: object = None) -> None:
    """Clear #1960's per-session seen-beliefs record at a compaction boundary.

    Passing a missing or blank `session_id` delegates to `reset_seen_beliefs(None)`,
    which is a safe no-op (#2214) so concurrent sessions stay intact.
    """
    try:
        from aelfrice.injection_ledger import reset_seen_beliefs  # noqa: PLC0415

        sid = session_id if isinstance(session_id, str) and session_id.strip() else None
        reset_seen_beliefs(sid)
    except Exception as exc:
        # Best-effort compaction reset; never fail the PreCompact hook.
        _debug_log("reset_seen_beliefs failed during compaction: %s", exc)


def _handle_pre_compact(payload: dict[str, object]) -> None:
    """Rotate turns.jsonl into archive/, spawn ingest detached.

    Sub-50ms budget: the rename is O(1); the ingest runs as a
    detached subprocess that does not block this hook's return. A turn
    lock held elsewhere adds at most `_TURN_LOCK_TIMEOUT_SECONDS`.
    """
    _reset_seen_beliefs_on_compaction(payload.get("session_id"))
    tdir = transcripts_dir()
    src = tdir / TURNS_FILENAME
    archive_dir = tdir / ARCHIVE_DIRNAME
    archive_dir.mkdir(parents=True, exist_ok=True)
    # The turn lock keeps a turn append from landing between the guard's
    # tail read and the rotation, where two copies of one turn would split
    # across the archive and the new file (#1967 review).
    with _turn_lock(src):
        if not src.exists():
            return
        # Append the marker BEFORE rotation so the archived file
        # carries it (the rebuilder needs the boundary inside the
        # rotated segment, not after).
        _append_jsonl(src, {
            "schema_version": SCHEMA_VERSION,
            "ts": _now_iso(),
            "event": "compaction_start",
        })
        archived = archive_dir / f"turns-{_utc_compact_ts()}.jsonl"
        # The Stop flush cursor needs no reset here: it names the file it
        # counted, and the next turns.jsonl is a different file (#1726).
        os.rename(src, archived)
    _spawn_background_ingest(archived)


def _handle_post_compact(payload: dict[str, object]) -> None:
    _reset_seen_beliefs_on_compaction(payload.get("session_id"))
    tdir = transcripts_dir()
    tdir.mkdir(parents=True, exist_ok=True)
    target = tdir / TURNS_FILENAME
    _append_jsonl(target, {
        "schema_version": SCHEMA_VERSION,
        "ts": _now_iso(),
        "event": "compaction_complete",
    })


def _spawn_background_ingest(archive_file: Path) -> bool:
    """Spawn `aelf ingest-transcript <archive>` detached. Best-effort.

    Detached so the PreCompact hook returns within budget regardless
    of ingest progress. Stdin/out/err -> /dev/null; the ingest
    process owns its own logging via the store's normal pathways.

    Returns True iff the subprocess was launched. The Stop-cadence
    caller (`_maybe_stop_flush`) uses this to advance its cursor only
    on a successful spawn, so a failed launch is retried at the next
    Stop rather than being silently marked flushed (#1012 review).
    """
    argv = ["aelf", "ingest-transcript", str(archive_file)]
    if feature_sites.record_check("B01"):
        # Stage 0: B01's ran line goes to disk before the helper starts,
        # and the helper flag marks the run as a K11 helper run. The
        # starting hook's setting governs the row, so the flag goes only
        # to a helper this run may count.
        feature_sites.ran("B01")
        feature_sites.flush()
        argv.append(feature_sites.HELPER_FLAG)
    try:
        with open(os.devnull, "w") as devnull:
            subprocess.Popen(  # noqa: S603 - args are package-internal
                argv,
                stdin=devnull, stdout=devnull, stderr=devnull,
                start_new_session=True, close_fds=True,
                cwd=hook_workspace.get(),
            )
    except (FileNotFoundError, OSError):
        # `aelf` not on PATH (highly unusual) or fork failure.
        # Non-blocking: leave the archive in place; a later
        # `aelf ingest-transcript` run picks it up.
        return False
    return True


def _stop_flush_threshold() -> int:
    """New turns required since the last flush before a Stop triggers an
    ingest. `AELFRICE_INGEST_STOP_FLUSH_TURNS` overrides the default; a
    value <= 0 disables Stop-cadence flushing (PreCompact-only, the
    pre-#1011 behaviour)."""
    raw = os.environ.get(STOP_FLUSH_TURNS_ENV)
    if raw is None:
        return DEFAULT_STOP_FLUSH_TURNS
    try:
        return int(raw)
    except ValueError:
        return DEFAULT_STOP_FLUSH_TURNS


def _count_turn_lines_and_identity(path: Path) -> tuple[int, str | None] | None:
    """(turn-line count, identity) of `path`, from one pass over the file.

    Counts role-bearing turn lines. The cheap `'"role"'` substring test
    avoids JSON-parsing every line on the hook hot path — event markers
    (compaction_start, etc.) carry no `role` key, so they are excluded.

    The identity is a digest of the file's first line (#1749). Every line
    this logger writes carries a microsecond timestamp, so a new
    turns.jsonl starts with a line no earlier file had. (A turn line's
    `turn_id` can repeat across files since #1954, when it is the host's
    prompt id; the timestamp alone keeps the first line unique.) Unlike an
    inode, the first line reads the same from a host and a container that
    share the file, and a recreated file doesn't inherit
    it. The identity is None for an empty file; the whole result is None
    when the file can't be opened.

    Undecodable bytes are replaced rather than raised (#1749): a
    UnicodeDecodeError is not an OSError, and before this it escaped on
    every Stop, so one bad byte in turns.jsonl stopped Stop flushing for
    as long as the byte stayed in the file."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            first = f.readline()
            count = ('"role"' in first) + sum(1 for line in f if '"role"' in line)
    except OSError:
        return None
    if not first:
        return 0, None
    digest = hashlib.blake2b(first.encode("utf-8"), digest_size=8).hexdigest()
    return count, digest


def _read_flush_cursor(tdir: Path) -> tuple[str | None, int]:
    """(identity of the file counted, turn count at the last flush).

    The cursor file holds `<identity> <count>`. A bare `<count>`, written
    before #1726, reads as (None, count). An `<inode> <count>` cursor from
    #1726 reads as an identity no first-line digest equals. Either way the
    next Stop counts from 0, which costs at most one extra ingest."""
    try:
        parts = (
            (tdir / STOP_FLUSH_CURSOR_FILENAME)
            .read_text(encoding="utf-8")
            .split()
        )
        if len(parts) == 2:
            return parts[0], int(parts[1])
        if len(parts) == 1:
            return None, int(parts[0])
    except (OSError, ValueError):
        pass
    return None, 0


def _write_flush_cursor(tdir: Path, identity: str | None, count: int) -> None:
    text = str(count) if identity is None else f"{identity} {count}"
    try:
        (tdir / STOP_FLUSH_CURSOR_FILENAME).write_text(text, encoding="utf-8")
    except OSError:
        # Fail-soft: a non-writable transcripts dir must never break the
        # Stop hook. The cursor simply isn't advanced, so the next Stop
        # re-evaluates and re-flushes (ingestion is idempotent).
        pass


def _maybe_stop_flush(tdir: Path) -> bool:
    """#1011: on Stop, ingest the live turns.jsonl once >= threshold new
    turns have accumulated since the last flush. Returns True iff a flush
    fired.

    No rotation: `ingest_jsonl` reads the whole file and dedupes per
    (source_label, sentence), so re-ingesting the live file captures only
    statements not yet in the store — never inflating it — while leaving
    the rebuilder / UPS recent-turns window (which reads the live
    turns.jsonl) intact. The cursor records the turn count at the last
    flush and the identity of the file it counted (#1726, #1749): a digest
    of its first line. A cursor for any other file counts as 0:
    PreCompact's rotation, a deleted and recreated file, and an older
    cursor all start the count over, with nothing to reset. Before the
    identity was stored, a reset was inferred from a count below the
    cursor and never saved, so the next flush after a rotation could wait
    for twice the threshold. #1726 used the inode, which a container
    sees differently from its host and which ext4 reuses for a recreated
    file (#1749).

    The count and the identity come from one pass over one open file, so
    a Stop that races a rotation records the file it actually counted. A count
    below the cursor on the same file also counts as 0. On a shared
    turns.jsonl it usually means another session flushed after this Stop
    counted. Like any flush, it's saved only when it fires, and then it
    overwrites the other session's higher cursor at the cost of one extra,
    idempotent ingest.
    """
    threshold = _stop_flush_threshold()
    if threshold <= 0:
        return False
    feature_sites.step_ran("W05")
    src = tdir / TURNS_FILENAME
    counted = _count_turn_lines_and_identity(src)
    if counted is None:
        return False
    now, identity = counted
    cursor_identity, last = _read_flush_cursor(tdir)
    if cursor_identity != identity or now < last:
        last = 0
    if now - last < threshold:
        return False
    # Advance the cursor only on a successful spawn (#1012 review): if the
    # ingest can't launch, leave the cursor so the next Stop retries rather
    # than silently marking these turns flushed and reopening the recall gap.
    if not _spawn_background_ingest(src):
        return False
    feature_sites.delivered("W05")
    _write_flush_cursor(tdir, identity, now)
    return True


_Handler = Callable[[dict[str, object]], None]
_DISPATCH: Final[dict[str, _Handler]] = {
    EVENT_USER_PROMPT_SUBMIT: _handle_user_prompt_submit,
    EVENT_STOP: _handle_stop,
    EVENT_PRE_COMPACT: _handle_pre_compact,
    EVENT_POST_COMPACT: _handle_post_compact,
}


def main(
    argv: Sequence[str] | None = None,
    *,
    stdin: IO[str] | None = None,
    stdout: IO[str] | None = None,
    stderr: IO[str] | None = None,
    host: str | None = None,
) -> int:
    """Hook entry point. Always returns 0 (non-blocking contract)."""
    resolved_host = resolve_hook_host(argv, stdin=stdin, host=host)
    sin = stdin if stdin is not None else sys.stdin
    sout = stdout if stdout is not None else sys.stdout
    serr = stderr if stderr is not None else sys.stderr
    ensure_utf8_streams((serr,))
    workspace_token = None
    try:
        payload = _read_payload(sin, serr, host=resolved_host)
        if payload is None:
            return 0
        cwd = payload.get("cwd")
        if resolved_host == ANTIGRAVITY_HOST and isinstance(cwd, str) and cwd:
            workspace_token = hook_workspace.set(Path(cwd))
        if stdin is None:
            # Stage 0: the console script's run, not an in-process call.
            _counters_begin(payload)
        event = payload.get("hook_event_name")
        if not isinstance(event, str):
            return 0
        if event == "PreInvocation":
            raw_inv = payload.get("invocationNum")
            if (
                isinstance(raw_inv, int)
                and not isinstance(raw_inv, bool)
                and raw_inv > 0
            ):
                return 0
            _handle_user_prompt_submit(payload, serr)
            return 0
        if event == EVENT_USER_PROMPT_SUBMIT:
            # The one handler that writes notes; it gets main's stream.
            _handle_user_prompt_submit(payload, serr)
            return 0
        handler = _DISPATCH.get(event)
        if handler is None:
            return 0
        handler(payload)
    except Exception:  # non-blocking: surface but never raise
        traceback.print_exc(file=serr)
    finally:
        if resolved_host == ANTIGRAVITY_HOST:
            sout.write("{}\n")
        feature_sites.finish()
        if workspace_token is not None:
            hook_workspace.reset(workspace_token)
    return 0


def _counters_begin(payload: dict[str, object]) -> None:
    """Begin K02's counter run and write H04's ran line. Fail-soft."""
    if not feature_sites.begin_payload_hook("K02", payload):
        return
    if not feature_sites.record_check("H04"):
        return
    session_id = payload.get("session_id")
    try:
        with feature_sites.counting():
            turn_log_dir = str(transcripts_dir().resolve())
    except Exception:
        return
    feature_sites.ran(
        "H04",
        turn_log_dir=turn_log_dir,
        session=session_id if isinstance(session_id, str) else None,
    )


if __name__ == "__main__":
    sys.exit(main())
