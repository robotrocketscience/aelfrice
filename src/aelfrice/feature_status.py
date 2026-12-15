"""The feature table `aelf status` prints after its head lines.

`render_features` reads, never writes: the counters log beside each store,
the logs and store tables that hold delivered counts, the store list, the
host settings files, and the switches each row's own code reads. It opens
a store only read-only, creates no file or folder, and runs no `git`.

One table per store. Each row has an ID, a printed name, a state, and the
ran, delivered, finished, and matched-while-off cells, then a mark:

    == <absolute store path> ==
    id  | name | state | ran | delivered | finished | matched while off | mark

A cell is a count over the last 7 days, dated when it starts later. It
starts at whichever is latest: the window's start, the row's first ran
record (for F02 and F03, the counters log's oldest line instead), and the
source's oldest record. Otherwise a cell is
`0`, `never fired`, `log missing: <path>`, `log off`, `no counter`,
`out of reach: <reason>`, `blocked by B02`, or `-` where the column does
not apply to the row.

Rules, in the order they are tried for a row:

* Rows that can never record a run (B08, G01 to G03, C01 to C12) show
  `out of reach: <reason>` in the ran and delivered cells.
* A row whose counter stage the build leaves out (`feature_counters.LEFT_OUT_STAGES`) shows
  `no counter`.
* A row whose governing counter setting is off shows `never fired`.
* B03 shows `blocked by B02` while B02 is on, `claude` is on this
  process's `PATH`, and the store is a file.
* A row with no ran record shows `never fired`. Otherwise each cell counts
  the records its source holds that are inside the window and dated at or
  after the row's first ran record; F02 and F03 count from the counters
  log's oldest line instead.

The mark is `suspect` when the row's state is on and its ran cell is
`never fired` or zero, unless the row's counter setting is off. A row whose
delivered cell alone is out of reach can still get the mark.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
import sqlite3
import tomllib
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import cache, cached_property
from pathlib import Path
from typing import Any, Final, cast

from aelfrice.config_discovery import safe_home
from aelfrice.feature_sites import BELIEF_STEPS_KEY as STEP_TAGS_KEY
from aelfrice.feature_sites import BLOCK_STEPS_KEY as BLOCK_STEPS_KEY

# ---------------------------------------------------------------------------
# Rows, in table order, with their printed names
# ---------------------------------------------------------------------------

ROWS: Final[tuple[tuple[str, str], ...]] = (
    ("H01", "UserPromptSubmit retrieval hook"),
    ("H02", "SessionStart hook"),
    ("H03", "Stop hook"),
    ("H04", "transcript logger"),
    ("H05", "PreCompact rebuilder entry"),
    ("H06", "search tool hook, Grep, Glob, WebSearch, WebFetch"),
    ("H07", "Bash search hook"),
    ("H08", "duplicate-issue guard"),
    ("H09", "claude-memory mirror"),
    ("H10", "subagent context hook"),
    ("H11", "commit ingest"),
    ("L01", "entity index, prompt hook only"),
    ("L02", "BM25F anchor text, prompt hook only"),
    ("L03", "BM25F per-field scoring, prompt hook only"),
    ("L04", "BFS multi-hop, prompt hook only"),
    ("L05", "HRR structural lane, prompt hook only"),
    ("L06", "HRR expand, prompt hook only"),
    ("L07", "heat kernel, prompt hook only"),
    ("L08", "temporal spine lane, prompt hook only"),
    ("L09", "exploration slots, prompt hook only"),
    ("L10", "fan effect, prompt hook only"),
    ("L11", "expansion gate, prompt hook only"),
    ("L12", "prompt-shape gate, prompt hook only"),
    ("L13", "conversation-aware query, prompt hook only"),
    ("L14", "project-context filter, prompt hook only"),
    ("L15", "federation peers, search, reason, graph, and export-canvas only"),
    ("L16", "meta-belief half-life, prompt hook only"),
    ("L17", "meta-belief anchor weight, prompt hook only"),
    ("L18", "meta-belief BFS depth budget, prompt hook only"),
    ("P01", "type-aware compression, prompt hook only"),
    ("P02", "intentional clustering, prompt hook only"),
    ("P03", "max-coverage pack, prompt hook only"),
    ("P04", "entity-persist demote, prompt hook only"),
    ("P05", "supersession demote, prompt hook only"),
    ("P06", "origin tiebreak, prompt hook only"),
    ("P07", "gamma posterior temperature, prompt hook only"),
    ("P08", "zeta posterior rerank, prompt hook only"),
    ("P09", "order policy, prompt hook only"),
    ("P10", "provenance render, prompt hook only"),
    ("P11", "belief categories boost, prompt hook only"),
    ("P12", "turn differential, prompt hook only"),
    ("P13", "collapse duplicate hashes, prompt hook only"),
    ("P14", "cadence checkpoint and resume blocks, prompt hook only"),
    ("P15", "cadence shadow mode, Stop hook only"),
    ("P16", "phantom opportunity note, prompt hook only"),
    ("P17", "phantom promotion note, prompt hook only"),
    ("P18", "phantom auto-promote, prompt hook only"),
    ("F01", "sentiment feedback, positive, prompt hook only"),
    ("F02", "sentiment feedback, negative, prompt hook only"),
    ("F03", "implicit feedback enqueue, every retrieval call"),
    ("F04", "exposure moves the posterior, prompt hook only"),
    ("F05", "valence propagation, prompt hook and aelf confirm only"),
    ("W01", "temporal spine writer, ingest helper only"),
    ("W02", "contradiction detector at ingest, ingest helper only"),
    ("W03", "reworded-support log, ingest helper and store split"),
    ("W04", "headless-session capture, transcript logger only"),
    ("W05", "stop-cadence ingest flush, transcript logger only"),
    ("B01", "background transcript ingest"),
    ("B02", "core-candidate labeling, detached"),
    ("B03", "core-candidate ask at session end"),
    ("B04", "auto-lock corrections"),
    ("B05", "sidecar warm"),
    ("B06", "wonder auto-GC at SessionStart"),
    ("B07", "session-start recap line"),
    ("B08", "update check"),
    ("G01", "hook audit log"),
    ("G02", "rebuild log"),
    ("G03", "feed log"),
    ("A01", "locked-belief injection, prompt hook only"),
    ("A02", "typed aelf command, prompt hook only"),
    ("A03", "session exclusions, prompt hook only"),
    ("A04", "first-prompt session-start sub-block, prompt hook only"),
    ("C01", "counters for the prompt hook"),
    ("C02", "counters for the transcript logger"),
    ("C03", "counters for the SessionStart hook"),
    ("C04", "counters for the Stop hook"),
    ("C05", "counters for the search tool hooks"),
    ("C06", "counters for the subagent context hook"),
    ("C07", "counters for the duplicate-issue guard"),
    ("C08", "counters for the claude-memory mirror"),
    ("C09", "counters for the PreCompact hook"),
    ("C10", "counters for the commit ingest"),
    ("C11", "counters for the helpers"),
    ("C12", "counters for peer reads by commands"),
)

HEADER: Final[tuple[str, ...]] = (
    "id", "name", "state", "ran", "delivered", "finished", "matched while off", "mark",
)


# `STEP_TAGS_KEY` (`steps`, on each `beliefs` record of a `user_prompt_submit`
# audit row: the steps that added or moved that belief) and `BLOCK_STEPS_KEY`
# (`block_steps`, on the row: the steps that changed the block without leaving
# a belief record to tag) are imported above from `feature_sites`, the one
# definition the prompt hook writes them with.

WINDOW_DAYS: Final[int] = 7
_DAY_S: Final[int] = 86_400

NOT_THIS_ROW: Final[str] = "-"
NEVER_FIRED: Final[str] = "never fired"
LOG_OFF: Final[str] = "log off"
NO_COUNTER: Final[str] = "no counter"
BLOCKED: Final[str] = "blocked by B02"
SUSPECT: Final[str] = "suspect"
STORE_MISSING: Final[str] = "store missing"

OUT_OF_REACH_BOTH: Final[Mapping[str, str]] = {
    "B08": "network call",
    **{f"G{n:02d}": "a log" for n in range(1, 4)},
    **{f"C{n:02d}": "a setting" for n in range(1, 13)},
}
"""Rows whose ran and delivered cells are both out of reach, with the reason."""

OUT_OF_REACH_DELIVERED: Final[Mapping[str, str]] = {
    "H05": "no PreCompact record",
    "H11": "stores nothing",
    "L07": "no eigenbasis",
    "P09": "a mode",
}
"""Rows whose delivered cell alone is out of reach once the row has run."""

FINISHED_ROWS: Final[frozenset[str]] = frozenset({"B01", "B02", "B05"})
FIRST_DELIVERY_ROWS: Final[frozenset[str]] = frozenset({"H02", "H07", "B06"})

# Delivered sources by kind. Rows not named here count the counters log's
# `delivered` lines.
_TAG_ROWS: Final[frozenset[str]] = frozenset(
    {"L01", "L02", "L03", "L04", "L05", "L06", "L08", "L10", "L13", "L16", "L17", "L18"}
    | {"P02", "P03", "P04", "P05", "P06", "P07", "P08"}
)
_BLOCK_ROWS: Final[frozenset[str]] = frozenset({"L14", "P01", "P12", "P14", "P16", "P17", "A03"})

_EVENT_RAN: Final[str] = "ran"
_EVENT_DELIVERED: Final[str] = "delivered"
_EVENT_FINISHED: Final[str] = "finished"
_EVENT_FIRST_DELIVERY: Final[str] = "first_delivery"

_TRUTHY: Final[frozenset[str]] = frozenset({"1", "true", "yes", "on"})
_FALSY: Final[frozenset[str]] = frozenset({"0", "false", "no", "off"})

# ---------------------------------------------------------------------------
# Host registration (State column of H01 to H11)
# ---------------------------------------------------------------------------

_HOST_CLAUDE: Final[str] = "claude"
_HOST_CODEX: Final[str] = "codex"
_HOST_ANTIGRAVITY: Final[str] = "antigravity"

OPT_OUT_NAMES: Final[Mapping[str, str]] = {
    "H01": "user_prompt_submit_retrieval",
    "H02": "session_start",
    "H03": "stop_lock_prompt",
    "H04": "transcript_ingest",
    "H06": "search_tool",
    "H07": "search_tool_bash",
    "H08": "pre_issue_guard",
    "H09": "claude_memory_mirror",
    "H10": "agent_context",
    "H11": "commit_ingest",
}
"""Row to its manifest name in the opt-out file's `opt_out` list. H05 has none."""


@dataclass(frozen=True)
class HookEntry:
    """One settings entry a host's installer writes for a row.

    `matcher` None means the installer writes no matcher, and a group
    counts only when it has none (or an empty one).
    """

    event: str
    matcher: str | None
    script: str


_CODEX_SESSION_MATCHER: Final[str] = "startup|resume|clear|compact|fork"
"""Codex's SessionStart matcher; `host_codex` keeps its copy private."""

HOOK_ROWS: Final[tuple[str, ...]] = tuple(row for row, _ in ROWS if row.startswith("H"))

EntryTable = Mapping[str, tuple[HookEntry, ...]]


@cache
def host_entries() -> tuple[EntryTable, EntryTable]:
    """(Claude, Codex) settings entries per row, built from the installer's
    own names. H11 under Claude is the git post-commit block, so it has no
    entry; Codex installs no H05, H06, H09, or H10."""
    from aelfrice import setup as s
    from aelfrice.search_tool_names import SEARCH_TOOL_MATCHER

    def one(event: str, matcher: str | None, script: str) -> tuple[HookEntry, ...]:
        return (HookEntry(event, matcher, script),)

    logger = tuple(
        HookEntry(ev, None, s.TRANSCRIPT_LOGGER_SCRIPT_NAME) for ev in s.TRANSCRIPT_INGEST_EVENTS
    )
    shared: dict[str, tuple[HookEntry, ...]] = {
        # setup keeps the prompt hook's event and script names private.
        "H01": one("UserPromptSubmit", None, "aelf-hook"),
        "H03": one(s.STOP_EVENT_KEY, None, s.STOP_HOOK_SCRIPT_NAME),
        "H04": logger,
        "H07": one(s.SEARCH_TOOL_EVENT, s.SEARCH_TOOL_BASH_MATCHER, s.SEARCH_TOOL_BASH_SCRIPT_NAME),
        "H08": one(s.PRE_ISSUE_GUARD_EVENT, s.PRE_ISSUE_GUARD_MATCHER,
                   s.PRE_ISSUE_GUARD_SCRIPT_NAME),
    }
    claude = {
        **shared,
        "H02": one(s.SESSION_START_EVENT_KEY, None, s.SESSION_START_HOOK_SCRIPT_NAME),
        "H05": one("PreCompact", None, "aelf-pre-compact-hook"),
        "H06": one(s.SEARCH_TOOL_EVENT, SEARCH_TOOL_MATCHER, s.SEARCH_TOOL_SCRIPT_NAME),
        "H09": one(s.CLAUDE_MEMORY_MIRROR_EVENT, s.CLAUDE_MEMORY_MIRROR_MATCHER,
                   s.CLAUDE_MEMORY_MIRROR_SCRIPT_NAME),
        "H10": one(s.AGENT_CONTEXT_EVENT, s.AGENT_CONTEXT_MATCHER, s.AGENT_CONTEXT_SCRIPT_NAME),
    }
    codex = {
        **shared,
        "H02": one(s.SESSION_START_EVENT_KEY, _CODEX_SESSION_MATCHER,
                   s.SESSION_START_HOOK_SCRIPT_NAME),
        "H11": one(s.COMMIT_INGEST_EVENT, s.COMMIT_INGEST_MATCHER, s.COMMIT_INGEST_SCRIPT_NAME),
    }
    return claude, codex


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------


def escape_cell(text: str) -> str:
    """Escape a cell: backslash, bar, tab, newline, carriage return, and a
    space at either end, so every cell stays on one line and one column.
    A character UTF-8 can't encode, such as a lone surrogate from a path's
    undecodable byte, is written as its `\\uXXXX` escape, so the cell
    always prints."""
    out = (
        text.replace("\\", "\\\\")
        .replace("|", "\\|")
        .replace("\t", "\\t")
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .encode("utf-8", "backslashreplace")
        .decode("utf-8")
    )
    if out.startswith(" "):
        out = "\\x20" + out[1:]
    if out.endswith(" "):
        out = out[:-1] + "\\x20"
    return out


def printable_path(text: str) -> str:
    """`text` as the `store:` and `store rule:` head lines print it: as
    main does, except a character UTF-8 can't encode, such as a lone
    surrogate from a path's undecodable byte, which is written as its
    `\\uXXXX` escape, so the line always prints. Lines stage 0 adds use
    `escape_cell`."""
    return text.encode("utf-8", "backslashreplace").decode("utf-8")


def format_table(rows: Sequence[Sequence[str]]) -> list[str]:
    """Join escaped cells with ` | `, padding every column but the last to
    its widest cell. `rows[0]` is the column header."""
    escaped = [[escape_cell(c) for c in r] for r in rows]
    ncol = len(HEADER)
    widths = [max(len(r[i]) for r in escaped) for i in range(ncol - 1)]
    lines: list[str] = []
    for r in escaped:
        cells = [r[i].ljust(widths[i]) for i in range(ncol - 1)] + [r[ncol - 1]]
        lines.append(" | ".join(cells))
    return lines


def _byte_key(text: str) -> bytes:
    """`text` as the bytes it was decoded from, for sorting names and paths
    in byte order. A lone surrogate that surrogateescape can't map back to a
    byte sorts by its UTF-8 form instead, so any string gets a key."""
    try:
        return text.encode("utf-8", "surrogateescape")
    except UnicodeEncodeError:
        return text.encode("utf-8", "surrogatepass")


def _utc_date(seconds: int) -> str:
    return datetime.fromtimestamp(seconds, tz=UTC).strftime("%Y-%m-%d")


def _env_bool(env: Mapping[str, str], name: str) -> bool | None:
    raw = env.get(name)
    if raw is None:
        return None
    norm = raw.strip().lower()
    if norm in _TRUTHY:
        return True
    if norm in _FALSY:
        return False
    return None


# ---------------------------------------------------------------------------
# Reading sources
# ---------------------------------------------------------------------------
#
# Every file system check here uses `os.path.exists`, `isdir`, or `isfile`,
# which return False on any OSError. On Python 3.12 and 3.13, `Path.exists`,
# `is_dir`, and `is_file` raise for a name that is too long or a folder that
# can't be searched, which would stop the table.


def _counters():
    """The counters module, imported on first use (its import rule)."""
    import aelfrice.feature_counters as fc

    return fc


def _seconds(value: object) -> int | None:
    """A record's time as whole epoch seconds, or None when unreadable.

    The counters module's parser first; then an ISO time, treated as UTC
    when it carries no offset, for store columns and logs it doesn't read.
    A time whose UTC date falls outside years 1 to 9999 is unreadable.
    """
    epoch = _counters().parse_ts(value)
    if epoch is None and isinstance(value, str) and value:
        try:
            dt = datetime.fromisoformat(value)
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        epoch = dt.timestamp()
    if epoch is None or not math.isfinite(epoch):
        return None
    seconds = math.floor(epoch)
    try:
        _utc_date(seconds)
    except (OverflowError, ValueError, OSError):
        return None
    return seconds


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Every JSON object line of `path`; [] when it can't be read."""
    try:
        raw = path.read_bytes()
    except OSError:
        return []
    out: list[dict[str, Any]] = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        try:
            obj: object = json.loads(line)
        except (ValueError, UnicodeDecodeError, RecursionError):
            continue
        if isinstance(obj, dict):
            out.append(cast(dict[str, Any], obj))
    return out


def _well_typed(r: Mapping[str, Any], fields: Mapping[str, type]) -> bool:
    """False when a field status reads holds a value of the wrong type.

    A field that is absent or null is fine; `int` excludes `bool`. A line
    that fails is a bad line, skipped like one status can't parse.
    """
    for key, want in fields.items():
        value: object = r.get(key)
        if value is None:
            continue
        if not isinstance(value, want) or (want is int and isinstance(value, bool)):
            return False
    return True


def _jsonl_files(folder: Path) -> list[Path]:
    """The `.jsonl` files in `folder`, in byte order of name; [] when unreadable."""
    try:
        return sorted((p for p in folder.iterdir() if p.suffix == ".jsonl"),
                      key=lambda p: _byte_key(p.name))
    except OSError:
        return []


def _times(records: Iterable[Mapping[str, Any]], key: str = "ts",
           latest: int | None = None) -> list[int]:
    """The readable `key` times of `records`, leaving out any after `latest`."""
    out: list[int] = []
    for r in records:
        t = _seconds(r.get(key))
        if t is not None and (latest is None or t <= latest):
            out.append(t)
    return out


@dataclass(frozen=True)
class Source:
    """What one cell reads.

    Attributes:
        path: Where status looked, for `log missing`.
        exists: Whether the source exists.
        events: Whole-second times of the records that count for the cell.
        oldest: The oldest record of any kind the source holds, or None.
        off: The source's own switch is off.
    """

    path: str
    exists: bool
    events: tuple[int, ...] = ()
    oldest: int | None = None
    off: bool = False


def _source(path: Path | str, exists: bool, events: Iterable[int], oldest: Iterable[int],
            *, off: bool = False) -> Source:
    old = list(oldest)
    return Source(
        path=str(path),
        exists=exists,
        events=tuple(events),
        oldest=min(old) if old else None,
        off=off,
    )


_TABLE_SOURCE_SQL: Final[Mapping[tuple[str, str, str], tuple[str, str | None]]] = {
    ("deferred_feedback_queue", "enqueued_at", ""): (
        "SELECT enqueued_at FROM deferred_feedback_queue",
        None,
    ),
    ("exploration_events", "created_at", ""): (
        "SELECT created_at FROM exploration_events",
        None,
    ),
    ("feedback_history", "created_at", "source = ?"): (
        "SELECT created_at FROM feedback_history",
        "SELECT created_at FROM feedback_history WHERE source = ?",
    ),
    ("deferred_feedback_queue", "applied_at", "applied_at IS NOT NULL"): (
        "SELECT applied_at FROM deferred_feedback_queue",
        "SELECT applied_at FROM deferred_feedback_queue WHERE applied_at IS NOT NULL",
    ),
    ("belief_support_evidence", "created_at", ""): (
        "SELECT created_at FROM belief_support_evidence",
        None,
    ),
}


class StoreData:
    """The sources beside one store, each read once and only when needed."""

    def __init__(self, store_path: Path, latest: int | None = None) -> None:
        """`latest`: the last second a counted record may carry; records
        dated after it are left out, as status counts nothing from the
        future. None counts every readable time."""
        self.store_path = store_path
        self.folder = store_path.parent
        self.latest = latest
        self._conn: sqlite3.Connection | None = None

    def _time(self, value: object) -> int | None:
        """`value` as whole epoch seconds, or None when unreadable or after
        `latest`."""
        t = _seconds(value)
        if t is None or (self.latest is not None and t > self.latest):
            return None
        return t

    # -- the counters log ---------------------------------------------------

    @cached_property
    def counter_lines(self) -> list[dict[str, Any]] | None:
        """The counters log's lines that status reads, for any purpose:
        those whose fields have the right types and that are dated no
        later than `latest`. None when the log is missing or unreadable."""
        lines = _counters().read_counter_lines(self.store_path)
        if lines is None:
            return None
        return [ln for ln in lines
                if _well_typed(ln, _COUNTER_FIELDS) and self._time(ln.get("ts")) is not None]

    @cached_property
    def _counter_index(self) -> tuple[dict[tuple[str, str], list[int]], int | None]:
        """Line times by (row, event), and the oldest line's time."""
        index: dict[tuple[str, str], list[int]] = {}
        oldest: int | None = None
        for ln in self.counter_lines or []:
            t = _seconds(ln.get("ts"))
            if t is None:
                continue
            index.setdefault((str(ln.get("feature")), str(ln.get("event"))), []).append(t)
            oldest = t if oldest is None else min(oldest, t)
        return index, oldest

    @property
    def counters_oldest(self) -> int | None:
        return self._counter_index[1]

    def counter_times(self, row: str, event: str) -> list[int]:
        """Times of the counters log's `event` lines for `row`."""
        return self._counter_index[0].get((row, event), [])

    def has_counter_line(self, row: str, event: str) -> bool:
        return (row, event) in self._counter_index[0]

    def counter_source(self, row: str, event: str) -> Source:
        return Source(
            path=str(self.folder / _counters().COUNTERS_LOG_NAME),
            exists=self.counter_lines is not None,
            events=tuple(self.counter_times(row, event)),
            oldest=self.counters_oldest,
        )

    # -- hook_audit.jsonl ---------------------------------------------------

    @cached_property
    def _audit(self) -> tuple[Path, bool, list[tuple[int, dict[str, Any]]], int | None]:
        """(path, exists, timed rows, oldest time) of the audit log and its
        rotated file. Rows and dates read both files; `exists` is the live
        file alone, so a surviving `.1` does not hide a moved live log."""
        from aelfrice.hook_audit import AUDIT_FILENAME, AUDIT_ROTATED_SUFFIX

        path = self.folder / AUDIT_FILENAME
        rotated = path.with_name(path.name + AUDIT_ROTATED_SUFFIX)
        timed: list[tuple[int, dict[str, Any]]] = []
        for r in _read_jsonl(rotated) + _read_jsonl(path):
            if not _well_typed(r, _AUDIT_FIELDS):
                continue
            t = self._time(r.get("ts"))
            if t is not None:
                timed.append((t, r))
        oldest = min((t for t, _ in timed), default=None)
        return path, os.path.exists(path), timed, oldest

    def audit_source(self, keep: Callable[[Mapping[str, Any]], bool], *, off: bool) -> Source:
        path, exists, timed, oldest = self._audit
        return Source(path=str(path), exists=exists, oldest=oldest, off=off,
                      events=tuple(t for t, r in timed if keep(r)))

    # -- other logs beside the store ----------------------------------------

    def jsonl_source(self, path: Path, keep: Callable[[Mapping[str, Any]], bool],
                     *, key: str = "ts", off: bool = False,
                     fields: Mapping[str, type] | None = None) -> Source:
        """The log's `key` times: the lines `keep` takes, and every line.
        A line whose `fields` hold the wrong type is skipped."""
        rows = [r for r in _read_jsonl(path) if _well_typed(r, fields or {})]
        return _source(path, os.path.exists(path),
                       _times((r for r in rows if keep(r)), key, self.latest),
                       _times(rows, key, self.latest), off=off)

    def folder_source(self, folder: Path) -> Source:
        rows: list[dict[str, Any]] = []
        exists = os.path.isdir(folder)
        if exists:
            for p in _jsonl_files(folder):
                rows.extend(_read_jsonl(p))
        times = _times(rows, latest=self.latest)
        return _source(folder, exists, times, times)

    # -- store tables -------------------------------------------------------

    def _connection(self) -> sqlite3.Connection | None:
        """One read-only connection for the store, opened on first use.

        `mode=ro`, never `immutable=1`: a hook may write the store while
        status reads it (`store.ReadOnlyStoreUnavailable`).
        """
        if self._conn is None:
            from aelfrice.store import read_only_uri

            try:
                self._conn = sqlite3.connect(read_only_uri(str(self.store_path)), uri=True)
            except sqlite3.Error:
                return None
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def query(self, sql: str, params: Sequence[object] = ()) -> list[tuple[object, ...]]:
        """Rows of a read-only query; [] when the store or table can't be read."""
        conn = self._connection()
        if conn is None:
            return []
        try:
            return [tuple(cast(Sequence[object], r)) for r in conn.execute(sql, params)]
        except sqlite3.Error:
            return []

    def _column_times(self, sql: str, params: Sequence[object] = ()) -> list[int]:
        return [t for (v, *_) in self.query(sql, params) if (t := self._time(v)) is not None]

    def table_source(self, table: str, column: str, where: str = "",
                     params: Sequence[object] = ()) -> Source:
        """The times in `table.column`: the oldest over every row, and the
        events over the rows `where` keeps."""
        spec = _TABLE_SOURCE_SQL.get((table, column, where))
        if spec is None:
            raise ValueError(
                f"unsupported table_source query: {table}.{column} WHERE {where!r}"
            )
        all_sql, filtered_sql = spec
        every = self._column_times(all_sql)
        kept = self._column_times(filtered_sql, params) if filtered_sql is not None else every
        return _source(self.store_path, os.path.exists(self.store_path), kept, every)


# ---------------------------------------------------------------------------
# States
# ---------------------------------------------------------------------------


def _toml_document(start: Path) -> dict[str, Any]:
    """The nearest `.aelfrice.toml`, parsed, or {} (the hooks' own reading).

    A file that can't be found, read, or parsed, or is nested too deeply
    to parse, reads as {}, the same as a malformed one.
    """
    from aelfrice.config_discovery import discover_config

    try:
        candidate = discover_config(start)
        if candidate is None:
            return {}
        return tomllib.loads(candidate.read_bytes().decode("utf-8", errors="replace"))
    except (OSError, ValueError, RecursionError):
        return {}


def _toml_bool(doc: Mapping[str, Any], section: str, key: str) -> bool | None:
    table: object = doc.get(section)
    if not isinstance(table, dict):
        return None
    value: object = cast(dict[str, Any], table).get(key)
    return value if isinstance(value, bool) else None


def _expand_user(text: str) -> Path | None:
    """`text` with a leading `~` or `~user` expanded, or None when the home
    folder it names can't be found, so the lookup reads as not there."""
    try:
        return Path(text).expanduser()
    except RuntimeError:
        return None


def _git_folder(start: Path) -> Path | None:
    """The nearest folder at or above `start` holding a `.git` entry."""
    here = start
    while True:
        if os.path.exists(here / ".git"):
            return here
        if here.parent == here:
            return None
        here = here.parent


def _knowledge_deps_present(start: Path | None, env: Mapping[str, str]) -> bool:
    """Whether a peer config file exists, found as the federation code finds
    it, with the repository top found by walking up instead of running git."""
    from aelfrice.federation import ENV_KNOWLEDGE_DEPS, KNOWLEDGE_DEPS_FILENAME

    override = env.get(ENV_KNOWLEDGE_DEPS)
    if override:
        path = _expand_user(override)
        return path is not None and os.path.isfile(path)
    top = None if start is None else _git_folder(start)
    return top is not None and os.path.isfile(top / KNOWLEDGE_DEPS_FILENAME)


def _on(value: bool) -> str:
    return "on" if value else "off"


def feature_states(start: Path, env: Mapping[str, str],
                   settings: Mapping[str, bool], *, project: Path | None,
                   home: Path | None = None) -> dict[str, str]:
    """The State text of every row but H01 to H11, read through each row's
    own resolver, in the precedence its code gives env, TOML, and default.
    `start` is where TOML discovery starts; `project` is the working folder
    for the peer config lookup, None when it can't be read."""
    from aelfrice import (
        cadence,
        category,
        core_gate_background,
        deferred_feedback,
        expansion_gate,
        feed_log,
        hook_audit,
        hook_search,
        injection_ledger,
        lifecycle,
        phantom_promotion_opportunity,
        phantom_trigger,
        print_mode,
        provenance_render,
        rebuild_log,
        relationship_detector,
        retrieval,
        sentiment_feedback,
        sidecar_warm,
        supports_log,
        temporal_spine,
        transcript_logger,
    )
    from aelfrice.db_paths import active_project_context
    from aelfrice.env_names import (
        AUTOLOCK_ENV_VAR,
        CORE_GATE_SESSION_END_ENV,
        ENV_SESSIONSTART_RECAP,
        ENV_WONDER_AUTOGC,
    )
    from aelfrice.feedback import ENV_VALENCE_PROPAGATION

    doc = _toml_document(start)
    sink = io.StringIO()
    ups = hook_audit.load_user_prompt_submit_config(start, stderr=sink)
    r = retrieval
    gate_forced = _env_bool(env, expansion_gate.ENV_FORCE_EXPANSION) is True
    gate_unset = _env_bool(env, expansion_gate.ENV_NO_EXPANSION_GATE) is True
    gate_toml = _toml_bool(doc, expansion_gate.RETRIEVAL_SECTION, expansion_gate.EXPANSION_GATE_FLAG)
    auto_promote = _env_bool(env, phantom_promotion_opportunity.ENV_PHANTOM_AUTO_PROMOTE)
    if auto_promote is None:
        auto_promote = _toml_bool(doc, "phantom_promotion", "auto_promote") is True
    session_end = _env_bool(env, CORE_GATE_SESSION_END_ENV)
    if session_end is None:
        session_end = _toml_bool(
            doc, hook_audit.CORE_GATE_CONFIG_SECTION, hook_audit.CORE_GATE_SESSION_END_KEY
        ) is True
    try:
        flush_turns = int(env.get(transcript_logger.STOP_FLUSH_TURNS_ENV, ""))
    except ValueError:
        flush_turns = transcript_logger.DEFAULT_STOP_FLUSH_TURNS
    raw_recap = env.get(ENV_SESSIONSTART_RECAP)
    if raw_recap is not None and raw_recap.strip():
        recap_on = raw_recap.strip() != "0"
    elif home is not None:
        names, _ = _opt_outs(home)
        recap_on = "sessionstart_recap" not in names
    else:
        recap_on = True
    states: dict[str, bool | str] = {
        "L01": r.is_entity_index_enabled(start=start),
        "L02": r.resolve_use_bm25f_anchors(start=start),
        "L03": r.resolve_bm25f_per_field(start=start),
        "L04": r.is_bfs_enabled(start=start),
        "L05": r.is_hrr_structural_enabled(start=start),
        # The hook path passes an explicit False, so the TOML key never decides.
        "L06": r.is_hrr_expand_enabled(False, start=start),
        "L07": r.is_heat_kernel_enabled(start=start),
        "L08": r.is_temporal_spine_enabled(start=start),
        "L09": r.is_exploration_enabled(start=start),
        "L10": r.is_fan_effect_enabled(),
        "L11": not gate_forced and not gate_unset and gate_toml is not False,
        "L12": ups.prompt_shape_gate_enabled,
        "L13": ups.conversation_aware_query_enabled,
        "L14": active_project_context() != "",
        "L15": _knowledge_deps_present(project, env),
        "L16": r.is_meta_belief_half_life_enabled(),
        "L17": r.is_meta_belief_bm25f_anchor_weight_enabled(),
        "L18": r.is_meta_belief_bfs_depth_budget_enabled(),
        "P01": r.resolve_use_type_aware_compression(start=start),
        "P02": r.resolve_use_intentional_clustering(start=start),
        "P03": r.is_max_coverage_pack_enabled(start=start),
        "P04": r.is_entity_persist_demote_enabled(start=start),
        "P05": r.is_supersession_demote_enabled(start=start),
        "P06": r.is_origin_tiebreak_enabled(),
        "P07": r.resolve_use_gamma_posterior_temperature(start=start),
        "P08": r.resolve_use_zeta_posterior_rerank(start=start),
        "P09": "mode " + r.resolve_order_policy(start=start),
        "P10": provenance_render.is_provenance_render_enabled(start=start),
        "P11": category.is_enabled(doc),
        "P12": injection_ledger.is_turn_differential_enabled(),
        "P13": ups.collapse_duplicate_hashes,
        "P14": cadence.resolve_cadence_enabled(start=start),
        "P15": cadence.resolve_cadence_shadow_mode_enabled(start=start),
        "P16": phantom_trigger.should_trigger_phantom_generation(start=start),
        "P17": phantom_promotion_opportunity.should_trigger_phantom_promotion(start=start),
        "P18": auto_promote,
        "F01": sentiment_feedback.is_enabled(doc),
        # Its own switch only (env, then TOML, then default): the hook returns
        # on F01's switch before it reads this one, so with F01 off an on F02
        # can't run, and the mark shows that.
        "F02": sentiment_feedback.is_negative_enabled(doc),
        "F03": deferred_feedback.is_enqueue_on_retrieve_enabled(start=start),
        "F04": env.get(hook_search.ENV_EXPOSURE_UPDATES_POSTERIOR, "0") == "1",
        "F05": env.get(ENV_VALENCE_PROPAGATION, "1") != "0",
        "W01": temporal_spine.is_temporal_spine_write_enabled(start=start),
        "W02": relationship_detector.is_auto_relationship_detection_enabled(start=start),
        "W03": supports_log.is_reworded_support_log_enabled(start=start, env=env),
        "W04": print_mode.is_print_mode_capture_enabled(start=start, env=env),
        "W05": flush_turns > 0,
        # Spawned by the logger; no switch of its own.
        "B01": True,
        "B02": core_gate_background.background_enabled(dict(env), start, sink),
        "B03": session_end,
        "B04": env.get(AUTOLOCK_ENV_VAR, "").strip().lower() in _TRUTHY,
        "B05": not sidecar_warm.warm_disabled(dict(env)),
        "B06": env.get(ENV_WONDER_AUTOGC, "").strip().lower() not in _FALSY,
        "B07": recap_on,
        "B08": not lifecycle.is_disabled(dict(env)),
        "G01": hook_audit.load_hook_audit_config(start, env=dict(env), stderr=sink).enabled,
        "G02": (env.get(rebuild_log.REBUILD_LOG_ENV, "").strip() != "0"
                and rebuild_log.load_rebuilder_config(start).rebuild_log_enabled),
        "G03": feed_log.is_enabled(dict(env)),
        "A01": True,
        "A02": True,
        "A03": True,
        "A04": True,
    }
    states.update(settings)
    return {k: v if isinstance(v, str) else _on(v) for k, v in states.items()}


def _mirror_setting(start: Path, env: Mapping[str, str]) -> bool | None:
    """H09's env, then TOML, answer (`claude_memory.is_mirror_enabled`);
    None when neither decides and the consent sentinel beside each store
    does."""
    from aelfrice.claude_memory import ENV_MIRROR_CLAUDE_MEMORY

    from_env = _env_bool(env, ENV_MIRROR_CLAUDE_MEMORY)
    if from_env is not None:
        return from_env
    return _toml_bool(_toml_document(start), "memory", "mirror_claude_memory")


def _hook_set_on(row: str, start: Path, env: Mapping[str, str]) -> bool:
    """A hook row's own switch, before the opt-out file. H09 is per store."""
    from aelfrice.env_names import ENV_AGENT_CONTEXT

    if row == "H01":
        from aelfrice.hook_audit import memory_block_enabled

        return memory_block_enabled(start, env=dict(env), stderr=io.StringIO())
    if row == "H05":
        return False
    if row == "H08":
        return env.get("AELFRICE_NO_PRE_ISSUE_GUARD") != "1"
    if row == "H10":
        return env.get(ENV_AGENT_CONTEXT, "").strip().lower() not in _FALSY
    return True


def _read_json_file(path: Path) -> dict[str, Any]:
    try:
        obj: object = json.loads(path.read_bytes())
    except (OSError, ValueError, UnicodeDecodeError, RecursionError):
        return {}
    return cast(dict[str, Any], obj) if isinstance(obj, dict) else {}


def _opt_outs(home: Path) -> tuple[frozenset[str], frozenset[str]]:
    """(hook names, host names) the opt-out file lists; both empty when the
    file is missing, unreadable, or malformed, or when checking for it
    raises OSError, as `Path.exists` does on Python 3.12 and 3.13 under a
    folder that can't be searched."""
    from aelfrice.auto_install import read_host_opt_outs, read_opt_outs

    path = home / ".aelfrice" / "opt-out-hooks.json"
    try:
        return read_opt_outs(path), read_host_opt_outs(path)
    except OSError:
        return frozenset(), frozenset()


def _entry_present(settings: Sequence[Mapping[str, Any]], want: HookEntry) -> bool:
    from aelfrice.launcher import command_program_keys, owned_keys

    keys = owned_keys((want.script,))
    for doc in settings:
        hooks: object = doc.get("hooks")
        if not isinstance(hooks, dict):
            continue
        groups: object = cast(dict[str, Any], hooks).get(want.event)
        if not isinstance(groups, list):
            continue
        for group in cast(list[object], groups):
            if not isinstance(group, dict):
                continue
            gd = cast(dict[str, Any], group)
            matcher: object = gd.get("matcher")
            if want.matcher is None:
                if matcher not in (None, ""):
                    continue
            elif matcher != want.matcher:
                continue
            handlers: object = gd.get("hooks")
            if not isinstance(handlers, list):
                continue
            for h in cast(list[object], handlers):
                if not isinstance(h, dict):
                    continue
                cmd: object = cast(dict[str, Any], h).get("command")
                if isinstance(cmd, str) and any(k in keys for k in command_program_keys(cmd)):
                    return True
    return False


def _post_commit_hook(start: Path) -> Path | None:
    """The repository's `post-commit` hook path, found from the `.git`
    entry without running git: a folder, or a file naming the git folder."""
    top = _git_folder(start)
    if top is None:
        return None
    dot = top / ".git"
    git_dir = dot
    if os.path.isfile(dot):
        try:
            text = dot.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return None
        if not text.startswith("gitdir:"):
            return None
        target = Path(text[len("gitdir:"):].strip())
        git_dir = target if target.is_absolute() else top / target
    common = git_dir
    commondir = git_dir / "commondir"
    if os.path.isfile(commondir):
        try:
            raw = commondir.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError):
            raw = ""
        if raw:
            common = Path(raw) if Path(raw).is_absolute() else git_dir / raw
    from aelfrice.setup import GIT_HOOK_NAME

    hooks = _local_hooks_path(common / "config")
    if hooks is None:
        folder = common / "hooks"
    else:
        folder = hooks if hooks.is_absolute() else top / hooks
    return Path(os.path.normpath(folder / GIT_HOOK_NAME))


def _local_hooks_path(config: Path) -> Path | None:
    """`core.hooksPath` from a repository's own `config` file, read as text;
    None when the file or the key is absent. The last setting wins, as in
    git. Includes, worktree config, and global settings are not read; setup
    installs only into a hooks folder this repository's own config names."""
    try:
        text = config.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    section = ""
    found: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", ";")):
            continue
        if line.startswith("["):
            section = line.strip("[]").strip().lower()
            continue
        key, sep, value = line.partition("=")
        if sep and section == "core" and key.strip().lower() == "hookspath":
            found = value.strip().strip('"')
    return _expand_user(found) if found else None


def _git_block_present(start: Path) -> bool:
    path = _post_commit_hook(start)
    if path is None:
        return False
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return False
    from aelfrice.setup import GIT_HOOK_BEGIN, GIT_HOOK_END

    return GIT_HOOK_BEGIN in lines and GIT_HOOK_END in lines


_ANTIGRAVITY_ROW_SPEC: Final[Mapping[str, tuple[str, str]]] = {
    "H01": ("PreInvocation", "aelf-hook"),
    "H02": ("SessionStart", "aelf-session-start-hook"),
    "H03": ("Stop", "aelf-stop-hook"),
    "H04": ("PreInvocation", "aelf-transcript-logger"),
    "H06": ("PreToolUse", "aelf-search-tool-hook"),
    "H07": ("PreToolUse", "aelf-search-tool-hook"),
    "H10": ("PreToolUse", "aelf-agent-context-hook"),
}


def _antigravity_enabled(ag_doc: Mapping[str, Any]) -> bool:
    entry = ag_doc.get("aelfrice")
    return isinstance(entry, dict) and cast(dict[str, Any], entry).get("enabled") is not False


def _antigravity_hooks_doc() -> dict[str, Any]:
    from aelfrice.host_antigravity import AntigravityHomeError, antigravity_hooks_path

    try:
        return _read_json_file(antigravity_hooks_path())
    except (AntigravityHomeError, OSError):
        return {}


def _antigravity_row_present(ag_doc: Mapping[str, Any], row: str) -> bool:
    spec = _ANTIGRAVITY_ROW_SPEC.get(row)
    if spec is None or not ag_doc:
        return False
    if not _antigravity_enabled(ag_doc):
        return False
    entry = ag_doc.get("aelfrice")
    ed = cast(dict[str, Any], entry)
    event, script = spec
    raw_items = ed.get(event)
    if not isinstance(raw_items, list):
        return False
    from aelfrice.launcher import command_program_keys, owned_keys

    keys = owned_keys((script,))
    handlers: list[object] = []
    if event == "PreToolUse":
        for group in cast(list[object], raw_items):
            if isinstance(group, dict):
                grp_hooks = cast(dict[str, Any], group).get("hooks")
                if isinstance(grp_hooks, list):
                    handlers.extend(cast(list[object], grp_hooks))
    else:
        handlers.extend(cast(list[object], raw_items))
    for h in handlers:
        if not isinstance(h, dict):
            continue
        cmd = cast(dict[str, Any], h).get("command")
        if isinstance(cmd, str) and any(k in keys for k in command_program_keys(cmd)):
            return True
    return False


def registration(start: Path | None, home: Path) -> dict[str, bool]:
    """Whether each hook row is registered: for at least one host, every
    entry that host's installer writes for the row is present. With no
    working folder (`start` None), the project settings file and the git
    hook read as not there."""
    from aelfrice.host_codex import CodexHomeError, codex_hooks_path

    claude = [_read_json_file(home / ".claude" / "settings.json")]
    if start is not None:
        claude.append(_read_json_file(start / ".claude" / "settings.json"))
    try:
        codex = [_read_json_file(codex_hooks_path())]
    except (CodexHomeError, OSError):
        codex = []
    antigravity = _antigravity_hooks_doc()
    claude_entries, codex_entries = host_entries()
    out: dict[str, bool] = {}
    for row in HOOK_ROWS:
        if row == "H11":
            on_claude = start is not None and _git_block_present(start)
        else:
            on_claude = all(_entry_present(claude, e) for e in claude_entries[row])
        codex_want = codex_entries.get(row, ())
        on_codex = bool(codex_want) and all(_entry_present(codex, e) for e in codex_want)
        on_ag = _antigravity_row_present(antigravity, row)
        out[row] = on_claude or on_codex or on_ag
    return out


def _hosts_installing(row: str, *, antigravity_active: bool = False) -> frozenset[str]:
    hosts = {_HOST_CLAUDE}
    if row in host_entries()[1]:
        hosts.add(_HOST_CODEX)
    if antigravity_active and row in _ANTIGRAVITY_ROW_SPEC:
        hosts.add(_HOST_ANTIGRAVITY)
    return frozenset(hosts)


def hook_states(start: Path, home: Path, env: Mapping[str, str], *,
                project: Path | None) -> dict[str, tuple[bool, bool]]:
    """H01 to H11 as (set on, registered), with H09's set-on left for the
    store and taken as on here. A row the opt-out file lists, or that only
    opted-out hosts install, is set off. `start` is where TOML discovery
    starts; `project` is the working folder for registration, None when it
    can't be read."""
    names, hosts = _opt_outs(home)
    reg = registration(project, home)
    ag_active = _antigravity_enabled(_antigravity_hooks_doc())
    out: dict[str, tuple[bool, bool]] = {}
    for row in HOOK_ROWS:
        listed = (
            OPT_OUT_NAMES.get(row) in names
            or _hosts_installing(row, antigravity_active=ag_active) <= hosts
        )
        out[row] = (_hook_set_on(row, start, env) and not listed, reg[row])
    return out


def _hook_state_text(set_on: bool, registered: bool) -> str:
    return f"set {_on(set_on)}, {'registered' if registered else 'not registered'}"


def _state_is_on(state: str) -> bool:
    return state.startswith(("set on", "mode ")) or state == "on"


# ---------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Clock:
    """Status's own time: the window start and the end date."""

    now_s: int

    @property
    def window_start(self) -> int:
        return self.now_s - WINDOW_DAYS * _DAY_S

    @property
    def to_date(self) -> str:
        return _utc_date(self.now_s)

    @property
    def day_end(self) -> int:
        """The last second of the current UTC day; later records don't count."""
        return self.now_s - self.now_s % _DAY_S + _DAY_S - 1


def _count_token(n: int, frm: int, clock: Clock) -> str:
    if frm == clock.window_start:
        return str(n)
    return f"{n} ({_utc_date(frm)}..{clock.to_date})"


def count_cell(src: Source, first_ran: int | None, clock: Clock) -> str:
    """The count of `src`'s events inside the window, at or after the first
    ran record, dated when the cell's `<from>` is later than the window start."""
    floor = clock.window_start if first_ran is None else max(clock.window_start, first_ran)
    n = sum(1 for t in src.events if t >= floor)
    frm = floor if src.oldest is None else max(floor, src.oldest)
    return _count_token(n, frm, clock)


def _zero_cell(first_ran: int | None, clock: Clock) -> str:
    return count_cell(Source(path="", exists=True), first_ran, clock)


def source_cell(src: Source, first_ran: int | None, clock: Clock, *,
                zero_when_missing: bool = False) -> str:
    if src.off:
        return LOG_OFF
    if not src.exists:
        return _zero_cell(first_ran, clock) if zero_when_missing else f"log missing: {src.path}"
    return count_cell(src, first_ran, clock)


def _is_zero_or_never(cell: str) -> bool:
    return cell in (NEVER_FIRED, "0") or cell.startswith("0 (")


@dataclass(frozen=True)
class RowCells:
    ran: str
    delivered: str
    finished: str
    matched: str
    mark: str


def _ups_delivering(r: Mapping[str, Any]) -> bool:
    block: object = r.get("rendered_block")
    return r.get("hook") == "user_prompt_submit" and isinstance(block, str) and bool(block)


def _beliefs_tagged(r: Mapping[str, Any], row: str) -> bool:
    beliefs: object = r.get("beliefs")
    if not isinstance(beliefs, list):
        return False
    for b in cast(list[object], beliefs):
        if isinstance(b, dict):
            tags: object = cast(dict[str, Any], b).get(STEP_TAGS_KEY)
            if isinstance(tags, list) and row in cast(list[object], tags):
                return True
    return False


def _block_lists(r: Mapping[str, Any], row: str) -> bool:
    steps: object = r.get(BLOCK_STEPS_KEY)
    return isinstance(steps, list) and row in cast(list[object], steps)


_AUDIT_FIELDS: Final[Mapping[str, type]] = {
    "hook": str,
    "rendered_block": str,
    "beliefs": list,
    BLOCK_STEPS_KEY: list,
    "n_beliefs": int,
    "n_locked": int,
    "sentiment": str,
    "abstained": str,
    "expansion_gate_skipped_bfs": bool,
    "prompt_shape_gate_skip": str,
}
"""The `hook_audit.jsonl` fields status reads, with the type each must hold."""

_TURN_FIELDS: Final[Mapping[str, type]] = {"role": str, "session_id": str}
"""The turn-log fields status reads, with the type each must hold."""

_COUNTER_FIELDS: Final[Mapping[str, type]] = {"session": str, "turn_log_dir": str}
"""The counters-log fields status reads beyond `feature`, `event`, and `ts`,
which the counters module's reader checks, with the type each must hold."""


def _int(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _sentiment(r: Mapping[str, Any], sentiment: str) -> bool:
    return r.get("hook") == "sentiment_feedback" and r.get("sentiment") == sentiment


_PROVENANCE_OPENERS: Final[tuple[str, ...]] = tuple(
    f"<{name}><!-- " for name in ("user-locked", "observed", "inferred")
)


def _f02_ran(r: Mapping[str, Any]) -> bool:
    return _sentiment(r, "negative") and r.get("abstained") != "negative_disabled"


def _f02_matched(r: Mapping[str, Any]) -> bool:
    return _sentiment(r, "negative") and r.get("abstained") == "negative_disabled"


def _block_text(r: Mapping[str, Any]) -> str:
    """The rendered block of a delivering prompt-hook row, else ""."""
    return str(r.get("rendered_block")) if _ups_delivering(r) else ""


_AUDIT_RULES: Final[Mapping[str, Callable[[Mapping[str, Any]], bool]]] = {
    "H01": _ups_delivering,
    "H02": lambda r: r.get("hook") == "session_start",
    "L11": lambda r: r.get("hook") == "user_prompt_submit"
    and r.get("expansion_gate_skipped_bfs") is True,
    "L12": lambda r: r.get("hook") == "user_prompt_submit"
    and bool(r.get("prompt_shape_gate_skip")),
    "P10": lambda r: any(o in _block_text(r) for o in _PROVENANCE_OPENERS),
    "P11": lambda r: "<category-focus>" in _block_text(r),
    "F01": lambda r: _sentiment(r, "positive") and "abstained" not in r
    and _int(r.get("n_beliefs")) > 0,
    "F02": lambda r: _sentiment(r, "negative") and "abstained" not in r,
    "B05": lambda r: r.get("hook") == "sidecar_warm",
    "A01": lambda r: _ups_delivering(r) and _int(r.get("n_locked")) > 0,
    "A04": lambda r: "<session-start>" in _block_text(r),
}
"""Rows whose delivered count is the `hook_audit.jsonl` rows a rule keeps,
besides the step-tag and block-level rows."""


def _audit_delivery_rule(row: str) -> Callable[[Mapping[str, Any]], bool] | None:
    """The `hook_audit.jsonl` rows that count as `row` delivering, or None
    when the row's delivered source is elsewhere."""
    if row in _TAG_ROWS:
        return lambda r: _ups_delivering(r) and _beliefs_tagged(r, row)
    if row in _BLOCK_ROWS:
        return lambda r: _ups_delivering(r) and _block_lists(r, row)
    return _AUDIT_RULES.get(row)


def _left_out_stages() -> frozenset[str]:
    """The counter stages the build leaves out, whose rows show
    `no counter`; empty while the interface predates the constant."""
    none: frozenset[str] = frozenset()
    stages: object = getattr(_counters(), "LEFT_OUT_STAGES", none)
    return cast(frozenset[str], stages)


_CUTOFF_ROWS: Final[frozenset[str]] = frozenset({"F02", "F03"})
"""Rows whose ran records start at the counters log's first line instead of
the row's own first ran record."""


def _turn_rows(folder: Path) -> list[dict[str, Any]]:
    """The turn log's lines in `folder` and its archive, in byte order."""
    from aelfrice.transcript_logger import ARCHIVE_DIRNAME, TURNS_FILENAME

    rows = _read_jsonl(folder / TURNS_FILENAME)
    archive = folder / ARCHIVE_DIRNAME
    if os.path.isdir(archive):
        for p in _jsonl_files(archive):
            rows.extend(_read_jsonl(p))
    return rows


class GroupRenderer:
    """The cells of one store's group."""

    def __init__(self, store_path: Path, states: Mapping[str, str], ctx: Context) -> None:
        self.data = StoreData(store_path, latest=ctx.clock.day_end)
        self.states = states
        self.ctx = ctx
        self.clock = ctx.clock
        self.audit_off = states["G01"] == "off"

    # -- ran records --------------------------------------------------------

    @cached_property
    def f02_ran(self) -> Source:
        return self._after_cutoff(self.data.audit_source(_f02_ran, off=self.audit_off))

    def ran_source(self, row: str) -> Source:
        if row == "F02":
            return self.f02_ran
        if row == "F03":
            return self._after_cutoff(
                self.data.table_source("deferred_feedback_queue", "enqueued_at"))
        return self.data.counter_source(row, _EVENT_RAN)

    def _after_cutoff(self, src: Source) -> Source:
        cut = self.data.counters_oldest
        if self.data.counter_lines is None or cut is None:
            return replace(src, events=())
        return replace(src, events=tuple(t for t in src.events if t >= cut))

    def run_state(self, row: str, src: Source) -> tuple[bool, int | None]:
        """(has run, first ran record or cutoff) for `row`."""
        if row in _CUTOFF_ROWS:
            return bool(src.events), self.data.counters_oldest
        return (self.data.has_counter_line(row, _EVENT_RAN),
                min(src.events) if src.events else None)

    # -- delivered sources --------------------------------------------------

    _DELIVERED_TABLE_SPECS: Final[dict[str, tuple[str, str, str]]] = {
        "L09": ("exploration_events", "created_at", ""),
        "F03": ("deferred_feedback_queue", "applied_at", "applied_at IS NOT NULL"),
        "W03": ("belief_support_evidence", "created_at", ""),
    }

    def _delivered_jsonl_source(self, row: str) -> Source | None:
        d = self.data
        if row == "H07":
            # hook_search_tool's writer: beside the store, in `telemetry/`.
            return d.jsonl_source(
                d.folder / "telemetry" / "search_tool_hook.jsonl",
                lambda r: _int(r.get("injected_l0")) + _int(r.get("injected_l1")) > 0,
                key="timestamp",
                fields={"injected_l0": int, "injected_l1": int},
            )
        if row == "B02":
            from aelfrice.core_gate_background import LOG_FILENAME

            return d.jsonl_source(d.folder / LOG_FILENAME, lambda _r: True)
        if row == "B06":
            from aelfrice.feed_log import FEED_FILENAME

            return d.jsonl_source(
                d.folder / FEED_FILENAME,
                lambda r: r.get("event") == "wonder.gc",
                off=self.states["G03"] == "off",
                fields={"event": str},
            )
        return None

    def delivered_source(self, row: str) -> Source:
        d = self.data
        rule = _audit_delivery_rule(row)
        if rule is not None:
            return d.audit_source(rule, off=self.audit_off)
        table_spec = self._DELIVERED_TABLE_SPECS.get(row)
        if table_spec is not None:
            return d.table_source(*table_spec)
        jsonl_src = self._delivered_jsonl_source(row)
        if jsonl_src is not None:
            return jsonl_src
        if row == "H04":
            return self.turn_log_source()
        if row == "P15":
            from aelfrice.cadence import CADENCE_SHADOW_DIRNAME

            return d.folder_source(d.folder / CADENCE_SHADOW_DIRNAME)
        if row == "P18":
            from aelfrice.promotion import SOURCE_PROMOTE_EVIDENCE

            return d.table_source(
                "feedback_history", "created_at", "source = ?", (SOURCE_PROMOTE_EVIDENCE,),
            )
        if row == "B01":
            return d.counter_source(row, _EVENT_FINISHED)
        return d.counter_source(row, _EVENT_DELIVERED)

    def turn_log_source(self) -> Source:
        """User turn lines in the folders the logger recorded, and their
        archives, whose session the store's H04 lines recorded."""
        folders: set[str] = set()
        sessions: set[str] = set()
        for ln in self.data.counter_lines or []:
            if ln.get("feature") != "H04" or ln.get("event") != _EVENT_RAN:
                continue
            folder: object = ln.get("turn_log_dir")
            session: object = ln.get("session")
            if isinstance(folder, str) and folder:
                folders.add(folder)
            if isinstance(session, str) and session:
                sessions.add(session)
        ordered = sorted(folders, key=_byte_key)
        for f in ordered:
            if not os.path.isdir(f):
                return Source(path=f, exists=False)
        rows: list[dict[str, Any]] = []
        for f in ordered:
            if f not in self.ctx.turn_rows:
                self.ctx.turn_rows[f] = _turn_rows(Path(f))
            rows.extend(r for r in self.ctx.turn_rows[f] if _well_typed(r, _TURN_FIELDS))
        kept = (r for r in rows if r.get("role") == "user" and r.get("session_id") in sessions)
        latest = self.clock.day_end
        return _source(ordered[0] if ordered else "", True,
                       _times(kept, latest=latest), _times(rows, latest=latest))

    # -- the row ------------------------------------------------------------

    def missing_reads_zero(self, row: str) -> bool:
        d = self.data
        if row in FINISHED_ROWS:
            return not d.has_counter_line(row, _EVENT_FINISHED)
        if row in FIRST_DELIVERY_ROWS:
            return not any(t >= self.clock.window_start
                           for t in d.counter_times(row, _EVENT_FIRST_DELIVERY))
        return False

    def matched_cell(self) -> str:
        """F02's matched-while-off cell, with its own run state."""
        if self.audit_off or self.data.counter_lines is None:
            return NEVER_FIRED
        matched = self._after_cutoff(self.data.audit_source(_f02_matched, off=False))
        if not matched.events and not self.f02_ran.events:
            return NEVER_FIRED
        return source_cell(matched, self.data.counters_oldest, self.clock)

    def b03_blocked(self) -> bool:
        # render_group reaches here only for a store that is a file.
        return self.states["B02"] == "on" and self.ctx.claude_found

    def cells(self, row: str) -> RowCells:
        fc = _counters()
        finished_na = NOT_THIS_ROW if row not in FINISHED_ROWS else None
        matched = self.matched_cell() if row == "F02" else NOT_THIS_ROW

        def uniform(value: str, mark: str = NOT_THIS_ROW) -> RowCells:
            return RowCells(value, value, finished_na or value, matched, mark)

        if row in OUT_OF_REACH_BOTH:
            return uniform(f"out of reach: {OUT_OF_REACH_BOTH[row]}")
        if any(row in fc.STAGE_ROWS.get(s, frozenset()) for s in _left_out_stages()):
            return uniform(NO_COUNTER)
        setting = fc.ROW_SETTING.get(row)
        if setting is not None and not self.ctx.settings.get(setting, True):
            return uniform(NEVER_FIRED)
        if row == "B03" and self.b03_blocked():
            return uniform(BLOCKED)
        ran_src = self.ran_source(row)
        state_on = _state_is_on(self.states[row])
        has_run, first = self.run_state(row, ran_src)
        if not has_run:
            return uniform(NEVER_FIRED, SUSPECT if state_on else NOT_THIS_ROW)
        ran = source_cell(ran_src, first, self.clock)
        if row in OUT_OF_REACH_DELIVERED:
            delivered = f"out of reach: {OUT_OF_REACH_DELIVERED[row]}"
        else:
            delivered = source_cell(self.delivered_source(row), first, self.clock,
                                    zero_when_missing=self.missing_reads_zero(row))
        finished = finished_na or source_cell(
            self.data.counter_source(row, _EVENT_FINISHED), first, self.clock)
        mark = SUSPECT if state_on and _is_zero_or_never(ran) else NOT_THIS_ROW
        return RowCells(ran, delivered, finished, matched, mark)


# ---------------------------------------------------------------------------
# Groups and views
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Context:
    """Everything the groups share, read once per render."""

    clock: Clock
    states: Mapping[str, str]
    hooks: Mapping[str, tuple[bool, bool]]
    settings: Mapping[str, bool]
    mirror_setting: bool | None
    """H09's env or TOML answer; None leaves it to each store's sentinel."""
    claude_found: bool
    turn_rows: dict[str, list[dict[str, Any]]]
    """Turn log lines by folder, for stores that share a folder."""


def build_context(start: Path | None, env: Mapping[str, str], now: float,
                  home: Path) -> Context:
    """`start` is the working folder, or None when it can't be read. Then
    TOML discovery starts at `home`, where it stops before reading a file,
    and the git and project settings lookups read as not there."""
    from aelfrice.core_gate_background import find_claude

    toml_start = home if start is None else start
    settings = _counters().settings_state(toml_start, env=env)
    return Context(
        clock=Clock(now_s=math.floor(now)),
        states=feature_states(toml_start, env, settings, project=start, home=home),
        hooks=hook_states(toml_start, home, env, project=start),
        settings=settings,
        mirror_setting=_mirror_setting(toml_start, env),
        claude_found=find_claude() is not None,
        turn_rows={},
    )


def render_group(store_path: Path, ctx: Context) -> list[str]:
    """One store's group: header, column header, and a line per row; or the
    header and `store missing` when no file is at the path."""
    from aelfrice.claude_memory import reconcile_sentinel_path

    head = f"== {escape_cell(str(store_path))} =="
    if not os.path.isfile(store_path):
        return [head, STORE_MISSING]
    states = dict(ctx.states)
    for row, (set_on, registered) in ctx.hooks.items():
        if row == "H09":
            mirror = ctx.mirror_setting
            if mirror is None:
                mirror = os.path.exists(reconcile_sentinel_path(store_path))
            set_on = set_on and mirror
        states[row] = _hook_state_text(set_on, registered)
    group = GroupRenderer(store_path, states, ctx)
    try:
        table: list[list[str]] = [list(HEADER)]
        for row, name in ROWS:
            c = group.cells(row)
            table.append([row, name, states[row], c.ran, c.delivered, c.finished, c.matched,
                          c.mark])
    finally:
        group.data.close()
    return [head, *format_table(table)]


def user_store_line() -> str:
    """`user store: <path> | locks: <n>`, counted read-only; 0 with no file."""
    from aelfrice.db_paths import user_db_path

    path = user_db_path()
    n = 0
    if os.path.isfile(path):
        data = StoreData(path)
        rows = data.query("SELECT COUNT(*) FROM beliefs WHERE lock_level != 'none'")
        data.close()
        if rows:
            n = _int(rows[0][0])
    return f"user store: {escape_cell(str(Path(os.path.abspath(path))))} | locks: {n}"


def _all_store_groups(ctx: Context) -> list[str]:
    fc = _counters()
    listing = fc.read_store_list()
    list_path = escape_cell(str(fc.store_list_path()))
    if listing.state == "missing":
        return [f"store list missing: {list_path}"]
    if listing.state != "ok":
        return [f"store list unreadable: {list_path}"]
    lines: list[str] = []
    # The list reader gives distinct paths in byte order.
    for i, p in enumerate(listing.paths):
        if i:
            lines.append("")
        lines.extend(render_group(Path(p), ctx))
    if listing.skipped:
        lines.append(f"store list lines skipped: {listing.skipped}")
    return lines


@contextlib.contextmanager
def _deep_toml_reads_as_malformed() -> Generator[None]:
    """While status reads settings, a TOML file nested too deeply to parse
    raises `TOMLDecodeError`, so every resolver treats it as malformed.

    The resolvers status calls parse with `tomllib.loads` and catch
    `TOMLDecodeError`; most don't catch `RecursionError`. Status runs in
    one thread, and the original function is restored on exit.
    """
    original = tomllib.loads

    def loads(s: str, /, **kwargs: Any) -> dict[str, Any]:
        try:
            return original(s, **kwargs)
        except RecursionError:
            raise tomllib.TOMLDecodeError("nested too deeply to parse", s, 0) from None

    tomllib.loads = loads
    try:
        yield
    finally:
        tomllib.loads = original


def render_features(
    store_path: Path,
    *,
    all_stores: bool,
    start: Path | None = None,
) -> str:
    """The text `aelf status` prints after its head lines.

    Starts with the empty line before `features: ...`, and in the
    all-stores view ends with the `user store: ...` line, every line
    ending in a newline. Opens no store for
    writing and creates no file.

    Args:
        store_path: The store `aelf status` reports on; the default view's
            only group.
        all_stores: Render the all-stores view: a group per listed store,
            then the user store line.
        start: The working folder for TOML discovery, the project settings
            file, and the git hook; None for the cwd. When the cwd can't
            be read, because it was deleted or sits under a folder that
            can't be searched, those lookups read as not there.
    """
    import time

    from aelfrice.config_discovery import config_discovery_scope

    folder = start
    if folder is None:
        try:
            folder = Path.cwd()
        except OSError:
            folder = None  # deleted, or under a folder that can't be searched
    env: Mapping[str, str] = dict(os.environ)
    # Each row's own resolver may warn on stderr about a config file it
    # can't read; status reads every setting quietly, so its stderr
    # stays what it was before the table.
    with (
        config_discovery_scope(),
        contextlib.redirect_stderr(io.StringIO()),
        _deep_toml_reads_as_malformed(),
    ):
        ctx = build_context(folder, env, time.time(), safe_home())
        lines = ["", f"features: last {WINDOW_DAYS} days to {ctx.clock.to_date} UTC"]
        if all_stores:
            lines.extend(_all_store_groups(ctx))
            lines.extend(["", user_store_line()])
        else:
            lines.extend(render_group(Path(os.path.abspath(store_path)), ctx))
    return "".join(line + "\n" for line in lines)

