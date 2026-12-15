"""Typed lock requests that did not take effect and are still unapplied (#1622).

The UserPromptSubmit hook runs a typed `/aelf:lock` itself (#1626) and
reports a failure in that turn. Nothing reported it afterwards, so a
lock the user believed was applied could stay missing with no further
sign. The hook now records each lock's outcome in
`command_outcomes.jsonl`; this module reads those rows back against the
store and returns the requests that are still unapplied. `aelf doctor`
lists them, and SessionStart prints one line while any remains.

What counts as a gap
--------------------
Only the outcomes `exception` and `nonzero_exit`. The input errors
(empty argument, over the length cap, leading `-`) are refused before
anything runs and are reported in the turn; counting them would make
`/aelf:lock --help` nag at every session start.

A gap is resolved from the STORE, not only from a later request:

* a belief with `content_hash == arg_sha256`, `lock_level = 'user'` and
  `valid_to IS NULL` exists, which covers a lock applied later from the
  CLI (which writes no outcome row), or
* a belief carrying the statement has a `feedback_history` row strictly
  after the failed attempt that ends it on purpose. `lock:unlock` always
  counts. `lock:expire` counts only when the belief's `lock_expires_at`
  is also strictly after the failure: the sweep stamps its row when it
  runs, so a lock that lapsed before the failure and was swept after it
  closes nothing, and an expiry with no recorded instant closes nothing.
  `aelf retire`, `aelf delete` and the `/aelf:review` remove verdict
  count only while the belief is still retired or gone: after
  `aelf restore` the statement is back and unlocked, so the gap is open
  again, or
* `ingest_log` maps the statement to a belief that no longer exists, and
  that `ingest_log` row is strictly later than the failed attempt. This
  is a lock applied later from the CLI and then deleted. It survives
  `aelf doctor --gc-orphan-feedback --apply`, which removes the delete's
  own `feedback_history` row. A row at or before the failure may be the
  failed attempt's own ingest, written before the belief was, so it
  closes nothing.

"Strictly after" compares parsed instants at whole-second resolution,
because the outcome row's `ts` is truncated to the second: a removal in
the same second as the failure may have preceded it, and a tie leaves
the gap open. Parsing also makes the formats comparable, since
`lock:expire` and `lock_expires_at` hold an `isoformat()` instant with
microseconds and `+00:00` where every other writer stamps
`%Y-%m-%dT%H:%M:%SZ`.

`aelf delete` removes the `beliefs` row, so `content_hash` alone cannot
find a deleted belief. The detector also reads the `cli_remember` rows
of `ingest_log`, which holds a row for every `aelf lock` with the
statement and the belief id it resolved to, and hashes their text. A
hard delete clears the text of a row once no belief it derived exists
(#1946) and keeps the text's sha256 in `raw_meta`, which the detector
reads in place of the text.

Removals are judged per belief id. Retiring or deleting any one belief
that carries the statement closes the gap, even while another belief
with the same text stays active and unlocked.

Limits
------
The first two limits below can report a gap the user already dealt
with. The third, and the per-belief rule above, can hide one.

* A deleted belief is found only if an `aelf lock` created it. Ids are
  not derivable from the statement alone: `derivation._belief_id` keys
  a transcript, onboard or other classifier-path belief on its source
  path as well as its text. So `aelf delete` of a belief with the same
  `content_hash` that came from any other ingest path leaves the gap
  open. Retiring that belief does close it, because a retired row keeps
  its `content_hash`.
* After `aelf doctor --gc-orphan-feedback --apply` removes a delete's
  `feedback_history` row, the delete is visible only through a
  `cli_remember` `ingest_log` row strictly later than the failure. If
  the only such row is at or before the failure, for example the failed
  attempt's own ingest, the gap opens again.
* A hook killed while the lock command runs (a timeout, `SIGKILL`)
  never reaches the point where it records the outcome, so that attempt
  writes no row and is not reported. The outcome is recorded as soon as
  the command returns, so only a kill inside the command loses it.

`arg_sha256` matches `content_hash` because `aelf lock` derives the
belief through `derivation._content_hash`, a plain sha256 of the
statement text; `tests/test_lock_gaps_1622.py` pins that.

Forward-only: rows exist only for requests typed after this shipped.
Earlier failures carry no outcome and are not reported.

User scope (#1681)
------------------
A failed `/aelf:lock --user` row carries `"scope": "user"`. It is judged
against the user lock store (`db_paths.user_db_path()`, or the
`user_store_path` a caller passes) by the same rules, and its fix
command is `aelf lock --user ...`. The same statement failing in both
scopes is two gaps, one per store. A user store that does not exist
resolves nothing, as for the repository store, and is never created.

Read-only throughout. The store is opened with a `mode=ro` URI, never
through `MemoryStore`, whose constructor writes (DDL, migrations).
Imports only the standard library and `hook_audit`, so the SessionStart
hook pays nothing for it beyond the file read. Two imports are deferred
to the calls that need them: `db_paths.store_file_present`, only when
a failed request is on record, and `db_paths`, only to resolve the user
store's path when a failed user-scope request is on record and no path
was passed.
"""
from __future__ import annotations

import hashlib
import json
import os
import shlex
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Final, cast

from aelfrice.hook_audit import (
    AUDIT_FILENAME,
    AUDIT_ROTATED_SUFFIX,
    COMMAND_OUTCOME_HOOK,
    command_outcomes_path_for_db,
)

GAP_REASONS: Final[frozenset[str]] = frozenset({"exception", "nonzero_exit"})
"""Outcome reasons that leave an unapplied request.

Spelled as strings, not imported from `aelfrice.hook.CommandReason`,
because importing the hook here would put the retrieval stack on the
doctor and SessionStart path. A test pins the two together.
"""

# `feedback_history.source` values that end a lock on purpose. Literal for
# the same import-cost reason; pinned to `promotion.SOURCE_LOCK_UNLOCK`,
# `models.FEEDBACK_SOURCE_LOCK_EXPIRE`, the literals `aelf retire` and
# `aelf delete` write in `cli.py`, and the one the `/aelf:review` remove
# verdict writes in `review.py`, by tests.
_SOURCE_LOCK_UNLOCK: Final[str] = "lock:unlock"
_SOURCE_LOCK_EXPIRE: Final[str] = "lock:expire"
_LOCK_DROPPED_SOURCES: Final[tuple[str, ...]] = (
    _SOURCE_LOCK_UNLOCK, _SOURCE_LOCK_EXPIRE,
)
"""End the lock and leave the statement in place.

An unlock closes a gap when its row is later than the failure. An expiry
closes one only when the belief's `lock_expires_at` is: the sweep stamps
its row when it runs, which can be long after the lock lapsed.
"""

_BELIEF_REMOVED_SOURCES: Final[tuple[str, ...]] = (
    "user_retired",
    "user_retired_force",
    "user_deleted",
    "user_deleted_force",
    "review:remove",
)
"""Remove the statement. Close a gap only while it stays removed."""

_LOCK_ENDED_SOURCES: Final[tuple[str, ...]] = (
    _LOCK_DROPPED_SOURCES + _BELIEF_REMOVED_SOURCES
)
# `ingest_log.source_kind` of an `aelf lock`; pinned to
# `models.INGEST_SOURCE_CLI_REMEMBER` by a test.
_INGEST_SOURCE_LOCK: Final[str] = "cli_remember"
_LOCK_LEVEL_USER: Final[str] = "user"
# The outcome row's `scope` for a `/aelf:lock --user` request (#1681).
SCOPE_USER: Final[str] = "user"
SCOPE_REPO: Final[str] = "repo"


def _on_windows() -> bool:
    """Whether the user's shell is a Windows one.

    A function, so a test can choose the branch without patching
    `os.name`, which `pathlib` reads to pick its path class.
    """
    return os.name == "nt"


@dataclass(frozen=True)
class LockGap:
    """One statement whose typed lock failed and that is still not locked."""

    arg_sha256: str
    statement: str
    arg_len: int
    reason: str
    ts: str
    session_id: str | None
    attempts: int
    # #1681: `user` for a failed `/aelf:lock --user`, judged against the
    # user lock store; `repo` otherwise.
    scope: str = SCOPE_REPO

    @property
    def user_scope(self) -> bool:
        """Whether the request was for the user lock store."""
        return self.scope == SCOPE_USER

    @property
    def truncated(self) -> bool:
        """Whether the row holds only a prefix of the statement."""
        return self.arg_len > len(self.statement)

    @property
    def valid_text(self) -> bool:
        """Whether the statement is text a lock could store."""
        try:
            self.statement.encode("utf-8")
        except UnicodeEncodeError:
            return False
        return True

    @property
    def display_statement(self) -> str:
        """The statement, printable on a strict UTF-8 stream.

        A lone surrogate is shown as its `\\udXXX` escape. Printed raw,
        it raises from `print` and takes the whole doctor run with it.
        """
        return self.statement.encode(
            "utf-8", errors="backslashreplace"
        ).decode("utf-8")

    @property
    def fix_command(self) -> str | None:
        """The CLI command that applies the lock, or None.

        None when the row holds only a prefix of the statement. Running
        a command built from the prefix would lock text the user never
        typed, at user tier, and the gap would stay open because the
        hash differs. None also when the statement is not valid text,
        because no command can store it.

        None on Windows too. No single quoting is safe in both `cmd.exe`
        and PowerShell: `cmd.exe` expands `%VAR%` inside double quotes
        and does not treat single quotes as quoting, and PowerShell
        expands `$VAR` and `$(...)` inside double quotes. A pasted
        command could lock different text, or redirect to a file on
        `a>b`. POSIX `shlex.quote` has no such hole.
        """
        if self.truncated or not self.valid_text or _on_windows():
            return None
        flag = "--user " if self.user_scope else ""
        return f"aelf lock {flag}{shlex.quote(self.statement)}"


@dataclass(frozen=True)
class LockGapReport:
    """The detector's answer. `known` False means it could not tell.

    "Unknown" is reported, never folded into zero: a disabled audit or
    an unreadable store would otherwise read as "nothing failed".
    """

    known: bool
    gaps: tuple[LockGap, ...] = ()
    unknown_reason: str | None = None
    records_seen: int = 0
    first_ts: str | None = None


def read_command_outcomes(path: Path) -> list[dict[str, object]]:
    """Return the command-outcome rows from `path` and its rotated slot.

    Oldest first: the `.1` slot, then the live file. A line that is not
    a JSON object is skipped rather than raised on, because a torn final
    line from a killed hook must not hide every other row. The same holds
    for a line that is not valid UTF-8 and for one nested too deeply to
    parse (`RecursionError`): each line is decoded and parsed on its own,
    so one bad line costs only itself.

    A file that is absent is skipped. Any other failure to read a file
    (a directory at the path, no read permission) raises `OSError`;
    `detect_lock_gaps` reports that as unknown rather than as zero.
    """
    rows: list[dict[str, object]] = []
    rotated = path.with_name(path.name + AUDIT_ROTATED_SUFFIX)
    for p in (rotated, path):
        try:
            data = p.read_bytes()
        except (FileNotFoundError, NotADirectoryError):
            continue
        for raw in data.splitlines():
            try:
                line = raw.decode("utf-8").strip()
            except UnicodeDecodeError:
                continue
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except (ValueError, RecursionError):
                continue
            if not isinstance(parsed, dict):
                continue
            row = cast(dict[str, object], parsed)
            if row.get("hook") == COMMAND_OUTCOME_HOOK:
                rows.append(row)
    return rows


def _failed_lock_candidates(
    rows: list[dict[str, object]],
) -> dict[tuple[str, str], LockGap]:
    """Collapse failed lock rows to one candidate per scope and statement hash.

    Keeps the latest attempt's timestamp: an unlock is "later" only if it
    follows the most recent failure, not merely the first. Keyed by
    `(scope, arg_sha256)` (#1681): a statement that failed in both scopes
    is judged once against each store.
    """
    out: dict[tuple[str, str], LockGap] = {}
    for r in rows:
        if r.get("command") != "lock" or r.get("reason") not in GAP_REASONS:
            continue
        scope = SCOPE_USER if r.get("scope") == SCOPE_USER else SCOPE_REPO
        digest = r.get("arg_sha256")
        ts = r.get("ts")
        if not isinstance(digest, str) or not isinstance(ts, str):
            continue
        statement = r.get("statement")
        arg_len = r.get("arg_len")
        sid = r.get("session_id")
        prev = out.get((scope, digest))
        out[(scope, digest)] = LockGap(
            arg_sha256=digest,
            statement=statement if isinstance(statement, str) else "",
            arg_len=arg_len if isinstance(arg_len, int) else 0,
            reason=str(r.get("reason")),
            ts=ts if prev is None or ts >= prev.ts else prev.ts,
            session_id=sid if isinstance(sid, str) else None,
            attempts=1 if prev is None else prev.attempts + 1,
            scope=scope,
        )
    return out


def _parse_ts(value: object) -> datetime | None:
    """Parse a stored timestamp to a UTC instant truncated to the second.

    Accepts both stored forms: `%Y-%m-%dT%H:%M:%SZ` and `isoformat()`
    with microseconds and `+00:00`. Truncated because the outcome row's
    `ts` is, so an instant inside the failure's second is not "after" it.
    None for anything unparseable, which then closes nothing.
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).replace(microsecond=0)


def _strictly_after(value: object, failed_at: datetime) -> bool:
    """Whether `value` is a stored instant in a later second than the failure."""
    parsed = _parse_ts(value)
    return parsed is not None and parsed > failed_at


# `store.INGEST_META_PURGED_SHA256`, spelled here for the import-cost
# reason above and pinned to it by a test (#1946).
_INGEST_META_PURGED_SHA256: Final[str] = "raw_text_sha256"


def _logged_statement_digest(raw_text: str, raw_meta: object) -> str | None:
    """The sha256 of the statement an `ingest_log` row recorded.

    A row whose text `aelf delete` cleared (#1946) has `''` in
    `raw_text` and the statement's hash in `raw_meta`. Hashing `''`
    would match nothing, so the hash in the meta is read instead. None
    when a cleared row's meta carries no usable hash.
    """
    if raw_text:
        return hashlib.sha256(
            raw_text.encode("utf-8", errors="surrogatepass")
        ).hexdigest()
    if not isinstance(raw_meta, str):
        return None
    try:
        meta = json.loads(raw_meta)
    except json.JSONDecodeError:
        return None
    if not isinstance(meta, dict):
        return None
    digest = cast(dict[str, object], meta).get(_INGEST_META_PURGED_SHA256)
    return digest if isinstance(digest, str) else None


def _statement_belief_ids(
    conn: sqlite3.Connection, digests: set[str],
) -> dict[str, dict[str, list[str]]]:
    """Map each statement hash to every belief id that has carried it.

    The inner value lists the `ingest_log.ts` of each `aelf lock` that
    resolved to that id; it is empty for an id found only in `beliefs`.

    Two sources. `beliefs.content_hash` covers a belief that still exists,
    including a retired one. `ingest_log` covers one `aelf delete`
    removed: it keeps a row for every `aelf lock`, with the statement
    and the belief id the lock resolved to. The text is hashed here
    because a live row stores no hash; a row a hard delete cleared keeps
    only the hash (#1946), which is read as is. The `source_kind` filter uses
    the log's index and keeps the scan to `aelf lock` and `aelf remember`
    rows.
    """
    out: dict[str, dict[str, list[str]]] = {d: {} for d in digests}
    for digest in digests:
        for (bid,) in conn.execute(
            "SELECT id FROM beliefs WHERE content_hash = ?", (digest,),
        ):
            out[digest].setdefault(str(bid), [])
    for raw_text, raw_meta, derived, ts in conn.execute(
        "SELECT raw_text, raw_meta, derived_belief_ids, ts FROM ingest_log "
        "WHERE source_kind = ?",
        (_INGEST_SOURCE_LOCK,),
    ):
        if not isinstance(raw_text, str) or not isinstance(derived, str):
            continue
        digest = _logged_statement_digest(raw_text, raw_meta)
        if digest is None or digest not in out:
            continue
        try:
            ids = json.loads(derived)
        except json.JSONDecodeError:
            continue
        if isinstance(ids, list):
            for i in cast(list[object], ids):
                stamps = out[digest].setdefault(str(i), [])
                if isinstance(ts, str):
                    stamps.append(ts)
    return out


def _is_resolved(
    conn: sqlite3.Connection, gap: LockGap, belief_ids: dict[str, list[str]],
) -> bool:
    """Whether the store shows the request applied or deliberately ended."""
    locked = conn.execute(
        "SELECT 1 FROM beliefs WHERE content_hash = ? AND lock_level = ? "
        "AND valid_to IS NULL LIMIT 1",
        (gap.arg_sha256, _LOCK_LEVEL_USER),
    ).fetchone()
    if locked is not None:
        return True
    failed_at = _parse_ts(gap.ts)
    if failed_at is None:
        return False
    ended_sources_json = json.dumps(_LOCK_ENDED_SOURCES)
    for bid in sorted(belief_ids):
        row = conn.execute(
            "SELECT valid_to, lock_expires_at FROM beliefs WHERE id = ?",
            (bid,),
        ).fetchone()
        exists = row is not None
        removed = not exists or row[0] is not None
        # The sweep keeps `lock_expires_at` as its audit trace. Unknown
        # for a deleted belief, and then an expiry closes nothing.
        lapsed_after = exists and _strictly_after(row[1], failed_at)
        if not exists and any(
            _strictly_after(t, failed_at) for t in belief_ids[bid]
        ):
            # Locked from the CLI after the failure, then deleted. The
            # delete's feedback row may have been orphan-GC'd since.
            return True
        for source, created_at in conn.execute(
            "SELECT source, created_at FROM feedback_history "
            "WHERE belief_id = ? AND source IN (SELECT value FROM json_each(?))",
            (bid, ended_sources_json),
        ):
            if not _strictly_after(created_at, failed_at):
                continue
            if source == _SOURCE_LOCK_EXPIRE:
                if lapsed_after:
                    return True
                continue
            if source == _SOURCE_LOCK_UNLOCK or removed:
                return True
    return False


def _open_gaps(
    path: Path, candidates: list[LockGap],
) -> list[LockGap]:
    """The candidates the store at `path` does not resolve.

    A store that does not exist resolves nothing. Raises `sqlite3.Error`
    when it exists and can't be read, and `OSError` when it can't be
    checked (`db_paths.store_file_present`).
    """
    if not candidates:
        return []
    # Imported here, not at module scope: db_paths loads the store. The
    # SessionStart notice has it loaded already; other callers pay for it
    # only when a failed request is on record.
    from aelfrice.db_paths import store_file_present  # noqa: PLC0415
    from aelfrice.store import read_only_uri  # noqa: PLC0415

    if not store_file_present(path):
        return list(candidates)
    conn = sqlite3.connect(read_only_uri(str(path)), uri=True)
    try:
        ids = _statement_belief_ids(conn, {g.arg_sha256 for g in candidates})
        return [
            g for g in candidates
            if not _is_resolved(conn, g, ids[g.arg_sha256])
        ]
    finally:
        conn.close()


def _default_user_store_path() -> str:
    from aelfrice.db_paths import user_db_path  # noqa: PLC0415

    return str(user_db_path())


def detect_lock_gaps(
    store_path: str,
    *,
    audit_enabled: bool,
    user_store_path: str | None = None,
) -> LockGapReport:
    """Return the unapplied lock requests for the store at `store_path`.

    A failed `/aelf:lock --user` request is judged against the user lock
    store at `user_store_path`, which defaults to `db_paths.user_db_path()`
    and is resolved only when such a request is on record (#1681).

    `audit_enabled` is the resolved `[hook_audit]` switch. When it is off
    the hook writes no outcome rows, so the answer is unknown. It is also
    unknown when the hook has left no audit trail at all beside the store
    (neither the outcome log nor `hook_audit.jsonl`), and when the store
    exists but cannot be read.

    A store file that does not exist resolves nothing: every failed
    request is a gap, because nothing can have been locked. That holds
    for the user store too, which is never created here. A user store
    that exists but can't be read makes the answer unknown, as an
    unreadable repository store does.
    """
    if not audit_enabled:
        return LockGapReport(
            known=False,
            unknown_reason=(
                "the hook audit is disabled (AELFRICE_HOOK_AUDIT=0 or "
                "[hook_audit] enabled = false), so lock outcomes are not "
                "recorded"
            ),
        )
    if store_path == ":memory:":
        return LockGapReport(known=False, unknown_reason="in-memory store")
    db = Path(store_path)
    outcomes = command_outcomes_path_for_db(db)
    main_audit = db.parent / AUDIT_FILENAME
    if not outcomes.exists() and not main_audit.exists():
        return LockGapReport(
            known=False,
            unknown_reason=(
                f"no hook audit found in {db.parent}; the hook has not "
                f"recorded anything for this store"
            ),
        )
    try:
        rows = read_command_outcomes(outcomes)
    except (OSError, UnicodeError, ValueError, RecursionError) as exc:
        # Reported, not raised: an unreadable log must not take the
        # doctor run or the SessionStart notice down with it.
        return LockGapReport(
            known=False,
            unknown_reason=(
                f"the outcome log could not be read: {type(exc).__name__}"
            ),
        )
    first_ts = next(
        (r["ts"] for r in rows if isinstance(r.get("ts"), str)), None,
    )
    candidates = _failed_lock_candidates(rows)
    repo_candidates = [g for g in candidates.values() if not g.user_scope]
    user_candidates = [g for g in candidates.values() if g.user_scope]
    try:
        open_gaps = _open_gaps(db, repo_candidates)
    except (sqlite3.Error, OSError) as exc:
        return LockGapReport(
            known=False,
            unknown_reason=f"the store could not be read: {exc}",
            records_seen=len(rows),
        )
    if user_candidates:
        user_path = (
            user_store_path if user_store_path is not None
            else _default_user_store_path()
        )
        try:
            open_gaps += (
                list(user_candidates) if user_path == ":memory:"
                else _open_gaps(Path(user_path), user_candidates)
            )
        except (sqlite3.Error, OSError) as exc:
            return LockGapReport(
                known=False,
                unknown_reason=(
                    f"the user lock store could not be read: {exc}"
                ),
                records_seen=len(rows),
            )
    return LockGapReport(
        known=True,
        gaps=tuple(sorted(open_gaps, key=lambda g: g.ts)),
        records_seen=len(rows),
        first_ts=first_ts if isinstance(first_ts, str) else None,
    )


def session_start_notice(report: LockGapReport) -> str | None:
    """The one SessionStart line while any gap remains, else None."""
    if not report.known or not report.gaps:
        return None
    n = len(report.gaps)
    noun = "request" if n == 1 else "requests"
    return (
        f"aelfrice: {n} /aelf:lock {noun} failed and "
        f"{'is' if n == 1 else 'are'} still not locked"
        f" — `/aelf:doctor` lists the statements and the fix."
    )
