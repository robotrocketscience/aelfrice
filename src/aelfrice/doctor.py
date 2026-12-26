"""Diagnose Claude Code settings.json hook & statusline commands.

`aelf doctor` runs this module against the user-scope settings.json and
(when present) the project-scope settings.json under cwd. It walks
every command field that Claude Code is going to spawn -- across all
hook events plus the top-level statusLine -- and asks one question per
command: when Claude Code spawns this, will the OS find an executable?

The check is deliberately lossy: we extract the first whitespace token,
treat it as a program path or name, and verify either that the
absolute path exists and is executable OR that the bare name resolves
via $PATH. Shell-pipe constructs are skipped only when we cannot
identify a script path -- a `bash /abs/path.sh ...` wrapper is
inspected by extracting the script path even if `||`, `;`, etc.
appear later (issue #113: a stale `bash <missing>.sh 2>/dev/null
|| true` hook was silently skipped instead of flagged broken).

In addition to existence checks the report surfaces two soft
warnings:

* commands that wrap a script in the silent-failure pattern
  (`2>/dev/null || true`), which hides infrastructure failures from
  the user (issue #114);
* recent entries in `~/.aelfrice/logs/hook-failures.log`, the file
  hook bash wrappers should redirect stderr into instead of dropping
  it on the floor.

"""
from __future__ import annotations

import importlib
import importlib.metadata
import json
import os
import re
import shutil
import sqlite3
import time
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Callable, Final, Literal, TypeVar, cast

from aelfrice import launcher
from aelfrice import setup as _setup
from aelfrice.config_discovery import safe_home
from aelfrice.setup import (
    PROJECT_SETTINGS_RELPATH,
    read_settings,
    write_settings,
)

if TYPE_CHECKING:
    from aelfrice.core_gate_background import CoreGateSpendDecision
    from aelfrice.lock_gaps import LockGapReport
    from aelfrice.models import Belief, EdgeTypeDeclaration
    from aelfrice.store import MemoryStore


# ---------------------------------------------------------------------------
# Search-tool telemetry section (v1.5.0 #155 AC8)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SearchToolTelemetryStats:
    """Rolling statistics derived from the Bash matcher telemetry file.

    `fire_count` is the total number of records in the ring buffer.
    `p50_ms` and `p95_ms` are the 50th- and 95th-percentile latency
    in milliseconds over the buffer. `noise_rate` is the fraction of
    fires that returned zero L0 + L1 results (0.0 – 1.0).
    """
    fire_count: int
    p50_ms: float
    p95_ms: float
    noise_rate: float


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Nearest-rank percentile on a sorted list. Returns 0.0 for empty."""
    if not sorted_values:
        return 0.0
    idx = max(0, int(len(sorted_values) * pct / 100.0) - 1)
    return sorted_values[idx]


def diagnose_search_tool_telemetry(
    telemetry_path: Path,
) -> SearchToolTelemetryStats | None:
    """Read the Bash matcher telemetry ring buffer and return rolling stats.

    Returns `None` when the file does not exist or is empty (caller
    prints the "no fires recorded" sentinel). Raises `ValueError` when
    the file exists but contains malformed JSON (real corruption).
    """
    from aelfrice.hook_search_tool import read_telemetry  # noqa: PLC0415

    records = read_telemetry(telemetry_path)  # propagates ValueError on corruption
    if not records:
        return None

    latencies: list[float] = sorted(
        float(r.get("latency_ms", 0.0)) for r in records
    )
    noise_count = sum(
        1 for r in records
        if int(r.get("injected_l0", 0)) == 0 and int(r.get("injected_l1", 0)) == 0
    )
    return SearchToolTelemetryStats(
        fire_count=len(records),
        p50_ms=_percentile(latencies, 50),
        p95_ms=_percentile(latencies, 95),
        noise_rate=noise_count / len(records),
    )


# ---------------------------------------------------------------------------
# Unapplied typed locks (#1622)
# ---------------------------------------------------------------------------


def _lock_gaps_on_windows() -> bool:
    """`lock_gaps._on_windows`, looked up at call time so a test can patch it."""
    from aelfrice import lock_gaps  # noqa: PLC0415

    return lock_gaps._on_windows()  # pyright: ignore[reportPrivateUsage]


def diagnose_lock_gaps(
    store_path: str,
    project_root: Path | None = None,
    user_store_path: str | None = None,
) -> "LockGapReport":
    """Return the typed `/aelf:lock` requests still unapplied (#1622).

    The `[hook_audit]` switch is resolved from `project_root` so a
    project-local `.aelfrice.toml` that disables the audit makes the
    answer unknown rather than zero. Read-only and fail-soft: see
    `aelfrice.lock_gaps.detect_lock_gaps`. A failed `/aelf:lock --user`
    is judged against `user_store_path` (#1681), by default
    `db_paths.user_db_path()`.
    """
    import io  # noqa: PLC0415

    from aelfrice.hook_audit import load_hook_audit_config  # noqa: PLC0415
    from aelfrice.lock_gaps import detect_lock_gaps  # noqa: PLC0415

    # Config warnings belong to the hook's stderr, not to doctor's report.
    cfg = load_hook_audit_config(project_root, stderr=io.StringIO())
    return detect_lock_gaps(
        store_path, audit_enabled=cfg.enabled, user_store_path=user_store_path,
    )


# ---------------------------------------------------------------------------
# Repository locks that near-duplicate a user lock (#1681)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UserLockDuplicateReport:
    """Repository locks injected in place of a user lock (#1681).

    `known` False means the check couldn't tell (`unknown_reason`).
    `user_store_present` False means there is no user store, so nothing
    can be listed. `pairs` holds `(repo_id, repo_content, user_ids)` in
    the repository store's lock order.
    """

    known: bool
    user_store: str = ""
    user_store_present: bool = False
    pairs: tuple[tuple[str, str, tuple[str, ...]], ...] = ()
    unknown_reason: str | None = None


_ACTIVE_LOCKS_SQL: Final[str] = (
    "SELECT id, content, lock_expires_at, lock_project FROM beliefs "
    "WHERE lock_level = 'user' AND valid_to IS NULL "
    "ORDER BY locked_at DESC, id ASC"
)

_ACTIVE_LOCKS_SQL_LEGACY: Final[str] = (
    "SELECT id, content, lock_expires_at FROM beliefs "
    "WHERE lock_level = 'user' AND valid_to IS NULL "
    "ORDER BY locked_at DESC, id ASC"
)


def _read_active_lock_pairs(
    path: str,
    now: str,
    *,
    match_repo_db_path: str | None = None,
) -> list[tuple[str, str]]:
    """`(id, content)` of the unexpired locks in the store at `path`.

    A `mode=ro` connection, not a `MemoryStore`: opening a store runs its
    DDL, migrations, and expiry sweep, and a diagnostic must not write.
    Without the sweep, a lock past its window is still `lock_level =
    'user'` on disk, so it is filtered here with the comparison the
    sweep makes, as `user_locks.read_user_locks` does.

    When `match_repo_db_path` is given, user locks with a `lock_project`
    filter that doesn't match that repository are excluded (#1959).

    This reader's URI comes from `store.read_only_uri`, which
    percent-encodes the path: pasted in raw, a `#` or `?` in it would cut
    the path short and drop `mode=ro`, creating an empty file at the
    prefix (#1416, #1947).
    """
    from aelfrice.lock_project import project_matches
    from aelfrice.store import read_only_uri

    conn = sqlite3.connect(read_only_uri(path), uri=True)
    try:
        try:
            rows = conn.execute(_ACTIVE_LOCKS_SQL).fetchall()
        except sqlite3.OperationalError as exc:
            if "lock_project" not in str(exc).lower():
                raise
            rows = [
                (r[0], r[1], r[2], None)
                for r in conn.execute(_ACTIVE_LOCKS_SQL_LEGACY).fetchall()
            ]
    finally:
        conn.close()
    return [
        (str(i), str(c)) for i, c, exp, proj in rows
        if (exp is None or str(exp) > now)
        and (
            match_repo_db_path is None
            or project_matches(
                None if proj is None else str(proj),
                repo_db_path=match_repo_db_path,
            )
        )
    ]


# ---------------------------------------------------------------------------
# Opt-in AELF-USED memory capture telemetry (#1236)
# ---------------------------------------------------------------------------


def _parse_utc_iso(value: object) -> datetime | None:
    """Parse an ISO-8601 timestamp into an aware UTC ``datetime``, or ``None``."""
    if not isinstance(value, str) or not value.strip():
        return None
    raw = value.strip()
    if raw.endswith(("Z", "z")):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
        return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    except (ValueError, OverflowError, OSError):
        return None


@dataclass(frozen=True)
class UsedMemoryCaptureStats:
    """Capture-only compliance metrics from ``used_memory_reports`` (#1236)."""

    captured_turns: int
    reported_turns: int
    total_reported_ids: int
    fabricated_ids: int
    all_injected_turns: int
    distinct_reported_beliefs: int
    first_captured_at: str | None = None
    last_captured_at: str | None = None

    @property
    def capture_days(self) -> float:
        """Elapsed days between first and last captured reports (0.0 if unavailable)."""
        start = _parse_utc_iso(self.first_captured_at)
        end = _parse_utc_iso(self.last_captured_at)
        if start is None or end is None:
            return 0.0
        elapsed = (end - start).total_seconds() / 86400.0
        return max(0.0, elapsed)

    @property
    def report_rate(self) -> float:
        """Fraction of captured turns that included an ``AELF-USED:`` line."""
        return self.reported_turns / self.captured_turns if self.captured_turns else 0.0

    @property
    def fabricated_rate(self) -> float:
        """Fraction of reported IDs that were not shown in turn or baseline."""
        return (
            self.fabricated_ids / self.total_reported_ids
            if self.total_reported_ids
            else 0.0
        )

    @property
    def all_ids_rate(self) -> float:
        """Fraction of captured turns that reported every injected ID."""
        return (
            self.all_injected_turns / self.captured_turns
            if self.captured_turns
            else 0.0
        )


def _decode_id_list(raw: object) -> list[str]:
    if not isinstance(raw, str) or not raw:
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    return [str(item) for item in cast(list[object], parsed) if item]


def diagnose_used_memory_capture(
    store_path: str, project_root: Path | None = None,
) -> UsedMemoryCaptureStats | None:
    """Read ``used_memory_reports`` metrics for ``store_path`` read-only (#1236).

    Returns ``None`` when the store is absent/in-memory, on SQLite error, or
    when ``used_memory_reports`` does not exist yet and capture is off.
    """
    if store_path == ":memory:" or not Path(store_path).exists():
        return None
    from aelfrice.store import read_only_uri  # noqa: PLC0415

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(read_only_uri(store_path), uri=True)
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' "
            "AND name = 'used_memory_reports' LIMIT 1"
        ).fetchone()
        if has_table is None:
            from aelfrice.used_memory_capture import (  # noqa: PLC0415
                is_used_memory_capture_enabled,
            )

            if not is_used_memory_capture_enabled(start=project_root):
                return None
            return UsedMemoryCaptureStats(
                captured_turns=0,
                reported_turns=0,
                total_reported_ids=0,
                fabricated_ids=0,
                all_injected_turns=0,
                distinct_reported_beliefs=0,
            )
        rows = conn.execute(
            "SELECT marker_present, reported_ids_json, fabricated_ids_json, "
            "all_injected_reported, created_at FROM used_memory_reports"
        ).fetchall()
    except sqlite3.Error:
        return None
    finally:
        if conn is not None:
            conn.close()

    captured_turns = len(rows)
    reported_turns = 0
    total_reported_ids = 0
    fabricated_ids = 0
    all_injected_turns = 0
    distinct_valid: set[str] = set()
    first_dt: datetime | None = None
    last_dt: datetime | None = None
    for marker_present, rep_raw, fab_raw, all_rep, created_at in rows:
        if marker_present:
            reported_turns += 1
        if all_rep:
            all_injected_turns += 1
        rep = _decode_id_list(rep_raw)
        fab = _decode_id_list(fab_raw)
        total_reported_ids += len(rep)
        fabricated_ids += len(fab)
        fab_set = set(fab)
        for bid in rep:
            if bid not in fab_set:
                distinct_valid.add(bid)
        parsed_dt = _parse_utc_iso(created_at)
        if parsed_dt is not None:
            if first_dt is None or parsed_dt < first_dt:
                first_dt = parsed_dt
            if last_dt is None or parsed_dt > last_dt:
                last_dt = parsed_dt

    first_captured_at = first_dt.isoformat() if first_dt is not None else None
    last_captured_at = last_dt.isoformat() if last_dt is not None else None

    return UsedMemoryCaptureStats(
        captured_turns=captured_turns,
        reported_turns=reported_turns,
        total_reported_ids=total_reported_ids,
        fabricated_ids=fabricated_ids,
        all_injected_turns=all_injected_turns,
        distinct_reported_beliefs=len(distinct_valid),
        first_captured_at=first_captured_at,
        last_captured_at=last_captured_at,
    )


def diagnose_user_lock_duplicates(
    store_path: str,
    user_store_path: str | None = None,
    *,
    now: str | None = None,
) -> UserLockDuplicateReport:
    """List repository locks that a user lock near-duplicates (#1681).

    Operator ruling Q4: `aelf doctor` lists them, so the user can unlock
    them by hand; nothing is merged. They are the pairs the L0 merge
    resolves in the repository copy's favor
    (`user_locks.repo_locks_duplicating_user_locks`).

    Both stores are read with `mode=ro` connections. The user store is
    never created: a missing one lists nothing. `user_store_path`
    defaults to `db_paths.user_db_path()`. When it is the repository
    store, there is one set of locks and nothing to list.
    """
    from aelfrice.db_paths import (  # noqa: PLC0415
        store_file_size,
        user_db_path,
    )
    from aelfrice.user_locks import (  # noqa: PLC0415
        repo_locks_duplicating_user_locks,
    )

    user_path = (
        user_store_path if user_store_path is not None
        else str(user_db_path())
    )
    # A path that can't be checked (a parent without search permission)
    # is unknown, never missing: the store may be there.
    try:
        user_present = user_path != ":memory:" and bool(store_file_size(user_path))
    except OSError as exc:
        return UserLockDuplicateReport(
            known=False, user_store=user_path,
            unknown_reason=f"the user lock store could not be read: {exc}",
        )
    if not user_present:
        return UserLockDuplicateReport(known=True, user_store=user_path)
    try:
        repo_present = store_path != ":memory:" and bool(store_file_size(store_path))
    except OSError as exc:
        return UserLockDuplicateReport(
            known=False, user_store=user_path, user_store_present=True,
            unknown_reason=f"the repository store could not be read: {exc}",
        )
    if not repo_present:
        return UserLockDuplicateReport(
            known=True, user_store=user_path, user_store_present=True,
        )
    try:
        if os.path.samefile(user_path, store_path):
            return UserLockDuplicateReport(
                known=True, user_store=user_path, user_store_present=True,
            )
    except OSError:
        # The paths can't be compared, so treat them as two stores; the
        # reads below report the store as unreadable if the error is real.
        pass
    ts = now if now is not None else datetime.now(timezone.utc).isoformat()
    try:
        repo_locks = _read_active_lock_pairs(store_path, ts)
    except (sqlite3.Error, OSError) as exc:
        return UserLockDuplicateReport(
            known=False, user_store=user_path, user_store_present=True,
            unknown_reason=f"the repository store could not be read: {exc}",
        )
    try:
        user_locks = _read_active_lock_pairs(
            user_path, ts, match_repo_db_path=store_path,
        )
    except (sqlite3.Error, OSError) as exc:
        return UserLockDuplicateReport(
            known=False, user_store=user_path, user_store_present=True,
            unknown_reason=f"the user lock store could not be read: {exc}",
        )
    pairs = repo_locks_duplicating_user_locks(repo_locks, user_locks)
    return UserLockDuplicateReport(
        known=True,
        user_store=user_path,
        user_store_present=True,
        pairs=tuple((rid, rc, tuple(uids)) for rid, rc, uids in pairs),
    )


# ---------------------------------------------------------------------------
# User locks past their share of a hook fire (#1944)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UserLockShareReport:
    """How many user locks the user-lock share can show (#1944).

    `known` False means the check couldn't tell (`unknown_reason`).
    `total` leaves out a user lock the hooks drop because it shares an id
    with, or near-duplicates, a repository lock. `fit` is how many of the
    `total` active user locks fit the share,
    first fit in the store's lock order, by `user_locks.
    user_lock_render_chars`. `share_chars` is the share of the full
    `HOOK_PAYLOAD_CHAR_LIMIT`; a fire whose other blocks take room holds
    fewer.
    """

    known: bool
    user_store: str = ""
    user_store_present: bool = False
    total: int = 0
    fit: int = 0
    share: float = 0.0
    share_chars: int = 0
    unknown_reason: str | None = None


def diagnose_user_lock_share(
    store_path: str | None,
    user_store_path: str | None = None,
    *,
    project_root: Path | None = None,
    now: str | None = None,
) -> UserLockShareReport:
    """Count the user locks past their share of a hook fire (#1944).

    The user store is opened read-only and never created, as the hooks
    open it. A missing store, or one that is the repository store, has
    no user locks to count. The share is resolved from `project_root`'s
    `.aelfrice.toml`, as a hook fired there resolves it.
    """
    import io  # noqa: PLC0415

    from aelfrice.db_paths import (  # noqa: PLC0415
        store_file_present,
        user_db_path,
    )
    from aelfrice.hook_payload import HOOK_PAYLOAD_CHAR_LIMIT  # noqa: PLC0415
    from aelfrice.models import LOCK_USER  # noqa: PLC0415
    from aelfrice.store import MemoryStore  # noqa: PLC0415
    from aelfrice.user_locks import (  # noqa: PLC0415
        USER_STORE_BUSY_TIMEOUT_MS,
        fit_user_lock_share,
        repo_locks_duplicating_user_locks,
        resolve_user_lock_share,
        user_lock_render_chars,
    )

    user_path = (
        user_store_path if user_store_path is not None
        else str(user_db_path())
    )
    try:
        present = user_path != ":memory:" and store_file_present(user_path)
    except OSError as exc:
        return UserLockShareReport(
            known=False, user_store=user_path,
            unknown_reason=f"the user lock store could not be read: {exc}",
        )
    if not present:
        return UserLockShareReport(known=True, user_store=user_path)
    if store_path is not None and store_path != ":memory:":
        try:
            if os.path.samefile(user_path, store_path):
                return UserLockShareReport(known=True, user_store=user_path)
        except OSError:
            # The paths can't be compared, so read the user store as a
            # separate store; the open below reports it if it's unreadable.
            pass
    ts = now if now is not None else datetime.now(timezone.utc).isoformat()
    try:
        from aelfrice.lock_project import project_matches  # noqa: PLC0415

        store = MemoryStore(
            user_path, project_context_default="", read_only=True,
            busy_timeout_ms=USER_STORE_BUSY_TIMEOUT_MS,
        )
        try:
            locks = [
                b for b in store.list_locked_beliefs()
                if b.lock_level == LOCK_USER
                and (b.lock_expires_at is None or b.lock_expires_at > ts)
                and project_matches(
                    getattr(b, "lock_project", None),
                    cwd=project_root,
                    repo_db_path=store_path,
                )
            ]
        finally:
            store.close()
    except Exception as exc:  # noqa: BLE001 - any open failure is unknown
        return UserLockShareReport(
            known=False, user_store=user_path, user_store_present=True,
            unknown_reason=f"the user lock store could not be read: {exc}",
        )
    # The hooks inject the repository copy of a user lock that one
    # near-duplicates, so that user lock costs the share nothing. An
    # unreadable repository store leaves every user lock counted.
    repo_present = False
    try:
        repo_present = (store_path is not None and store_path != ":memory:"
                        and store_file_present(store_path))
    except OSError:
        # An unreadable repository store leaves every user lock counted.
        pass
    if repo_present and locks and store_path is not None:
        try:
            repo_pairs = _read_active_lock_pairs(store_path, ts)
        except (sqlite3.Error, OSError):
            repo_pairs = []
        dropped = {
            uid for _rid, _rc, uids in repo_locks_duplicating_user_locks(
                repo_pairs, [(b.id, b.content) for b in locks])
            for uid in uids
        }
        locks = [b for b in locks if b.id not in dropped]
    share = resolve_user_lock_share(start=project_root, stderr=io.StringIO())
    share_chars = int(HOOK_PAYLOAD_CHAR_LIMIT * share)
    kept, _past = fit_user_lock_share(
        [(b.id, user_lock_render_chars(b)) for b in locks], share_chars,
    )
    return UserLockShareReport(
        known=True, user_store=user_path, user_store_present=True,
        total=len(locks), fit=len(kept), share=share, share_chars=share_chars,
    )


# ---------------------------------------------------------------------------
# Dangling-edge check (#1375)
# ---------------------------------------------------------------------------

# How many per-type rows the dangling-edge section prints before it
# stops. The count is the finding; the type breakdown is only there to
# point at which producer to look at, and a long tail of one-row types
# would bury the total.
DANGLING_EDGE_TYPES_SHOWN: Final[int] = 5


@dataclass(frozen=True)
class DanglingEdgeStats:
    """Counts of `edges` rows whose endpoints are absent from `beliefs` (#1375).

    The `edges` table has `PRIMARY KEY (src, dst, type)` and no foreign
    key, and `insert_edge` gates only on federation ownership —
    `assert_local_ownership` is a documented no-op for an id the store
    has never seen. So an edge naming a belief that does not exist is
    accepted silently and nothing has ever reported it.

    `total` counts *edges*: an edge missing both endpoints is one row,
    counted once. `missing_src` and `missing_dst` count endpoints, so
    they can sum to more than `total`.

    `total_edges` is the whole table, for scale — "12 dangling" reads
    very differently against 40 edges than against 40,000.

    `by_type` is the dangling count per edge type, largest first.
    """

    total: int
    total_edges: int
    missing_src: int
    missing_dst: int
    by_type: tuple[tuple[str, int], ...] = ()


def diagnose_dangling_edges(store_path: str) -> DanglingEdgeStats | None:
    """Return dangling-edge counts for `store_path`, or None (#1375).

    Read-only, via a plain sqlite connection rather than a `MemoryStore`
    — opening a store *runs* its pending one-shot migrations, which a
    diagnostic must not do.

    Report-only by design. The structural fix is a foreign key on
    `edges`, which needs a table rebuild; an `edges` migration is what
    bricked stores in #1161, so this leaf counts and does not repair.

    Fail-soft: a missing file, a store with no `edges` table, or any
    sqlite error yields None and the section is not rendered.
    """
    if store_path == ":memory:" or not Path(store_path).exists():
        return None
    from aelfrice.store import read_only_uri  # noqa: PLC0415

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(read_only_uri(store_path), uri=True)
        # One LEFT JOIN pair drives both queries: `beliefs.id` is the
        # primary key, so each probe is an index lookup rather than a
        # scan of the belief table.
        dangling_from = (
            "FROM edges e "
            "LEFT JOIN beliefs bs ON bs.id = e.src "
            "LEFT JOIN beliefs bd ON bd.id = e.dst "
            "WHERE bs.id IS NULL OR bd.id IS NULL"
        )
        row = conn.execute(
            "SELECT COUNT(*), SUM(bs.id IS NULL), SUM(bd.id IS NULL) "
            + dangling_from
        ).fetchone()
        total_row = conn.execute("SELECT COUNT(*) FROM edges").fetchone()
        by_type = conn.execute(
            "SELECT e.type, COUNT(*) AS n "
            + dangling_from
            + " GROUP BY e.type ORDER BY n DESC, e.type ASC"
        ).fetchall()
    except sqlite3.Error:
        return None
    finally:
        if conn is not None:
            conn.close()
    if row is None or total_row is None:
        return None
    return DanglingEdgeStats(
        total=int(row[0] or 0),
        total_edges=int(total_row[0] or 0),
        missing_src=int(row[1] or 0),
        missing_dst=int(row[2] or 0),
        by_type=tuple((str(t), int(n)) for t, n in by_type),
    )


@dataclass(frozen=True)
class SupersessionStats:
    """Supersession graph diagnostics (#2050).

    `cycle_beliefs`: beliefs on a stored `SUPERSEDES` cycle.
    `multi_superseded_beliefs`: beliefs that two or more current beliefs
    supersede directly.
    `locked_reached_by_unlocked`: locked beliefs that a live unlocked
    belief reaches by a `SUPERSEDES` path.
    """

    cycle_beliefs: int
    multi_superseded_beliefs: int
    locked_reached_by_unlocked: int


def diagnose_supersession(store_path: str) -> SupersessionStats | None:
    """Return supersession graph counts for `store_path`, or None (#2050).

    Read-only, via a plain sqlite connection so opening a store never
    runs migrations. Fail-soft on missing files, `:memory:`, or sqlite
    errors.
    """
    if store_path == ":memory:" or not Path(store_path).exists():
        return None
    from aelfrice.models import (  # noqa: PLC0415
        EDGE_SUPERSEDES,
        EDGE_WRITER_ONBOARD,
        LOCK_USER,
    )
    from aelfrice.store import (  # noqa: PLC0415
        analyze_supersession_graph,
        read_only_uri,
    )

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(read_only_uri(store_path), uri=True)
        belief_rows = conn.execute(
            "SELECT id, lock_level, valid_to FROM beliefs"
        ).fetchall()
        edge_rows = conn.execute(
            "SELECT src, dst FROM edges WHERE type = ? AND writer IS NOT ?",
            (EDGE_SUPERSEDES, EDGE_WRITER_ONBOARD),
        ).fetchall()
    except sqlite3.Error:
        return None
    finally:
        if conn is not None:
            conn.close()

    belief_states = {
        str(bid): (valid_to is None, str(lock_level) == LOCK_USER)
        for bid, lock_level, valid_to in belief_rows
    }
    supersedes_edges = [(str(src), str(dst)) for src, dst in edge_rows]
    cycles, multi, locked_unlocked = analyze_supersession_graph(
        belief_states, supersedes_edges,
    )
    return SupersessionStats(
        cycle_beliefs=cycles,
        multi_superseded_beliefs=multi,
        locked_reached_by_unlocked=locked_unlocked,
    )


EDGE_DECLARATION_VIOLATIONS_SHOWN: Final[int] = 20


@dataclass(frozen=True)
class EdgeDeclarationViolation:
    """One stored edge breaking its type's declaration (#2026)."""

    src: str
    dst: str
    edge_type: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class EdgeDeclarationStats:
    """Counts of stored edges breaking their type's declaration (#2026)."""

    total: int
    total_edges: int
    by_type: tuple[tuple[str, int], ...] = ()
    violations: tuple[EdgeDeclarationViolation, ...] = ()


def _cycle_edges(pairs: Sequence[tuple[str, str]]) -> set[tuple[str, str]]:
    """Return edges (src, dst) with src != dst that lie on a directed cycle."""
    adj: dict[str, list[str]] = {}
    rev: dict[str, list[str]] = {}
    vertices: set[str] = set()
    for src, dst in pairs:
        vertices.add(src)
        vertices.add(dst)
        adj.setdefault(src, []).append(dst)
        rev.setdefault(dst, []).append(src)

    white, gray, black = 0, 1, 2
    color: dict[str, int] = {}
    order: list[str] = []
    for start in sorted(vertices):
        if color.get(start, white) != white:
            continue
        color[start] = gray
        dfs_stack: list[tuple[str, Iterator[str]]] = [(start, iter(adj.get(start, ())))]
        while dfs_stack:
            node, children = dfs_stack[-1]
            try:
                nxt = next(children)
            except StopIteration:
                dfs_stack.pop()
                color[node] = black
                order.append(node)
            else:
                if color.get(nxt, white) == white:
                    color[nxt] = gray
                    dfs_stack.append((nxt, iter(adj.get(nxt, ()))))

    visited_rev: set[str] = set()
    scc_id: dict[str, int] = {}
    comp = 0
    for start in reversed(order):
        if start in visited_rev:
            continue
        stack2 = [start]
        visited_rev.add(start)
        while stack2:
            node = stack2.pop()
            scc_id[node] = comp
            for prev in rev.get(node, ()):
                if prev not in visited_rev:
                    visited_rev.add(prev)
                    stack2.append(prev)
        comp += 1

    return {
        (src, dst)
        for src, dst in pairs
        if src != dst and scc_id.get(src) == scc_id.get(dst)
    }


def find_edge_declaration_violations(
    belief_types: Mapping[str, str],
    edges: Sequence[tuple[str, str, str]],
    declarations: Mapping[str, EdgeTypeDeclaration] | None = None,
) -> EdgeDeclarationStats:
    """Check each edge against its type's endpoint and graph declarations (#2026)."""
    if declarations is None:
        from aelfrice.models import EDGE_TYPE_DECLARATIONS  # noqa: PLC0415

        decls: Mapping[str, EdgeTypeDeclaration] = EDGE_TYPE_DECLARATIONS
    else:
        decls = declarations

    by_kind: dict[str, list[tuple[str, str]]] = {}
    for src, dst, etype in edges:
        by_kind.setdefault(etype, []).append((src, dst))

    violations: list[EdgeDeclarationViolation] = []
    counts: dict[str, int] = {}
    for etype in sorted(by_kind):
        pairs = sorted(by_kind[etype])
        decl = decls.get(etype)
        if decl is None:
            for src, dst in pairs:
                counts[etype] = counts.get(etype, 0) + 1
                violations.append(
                    EdgeDeclarationViolation(
                        src=src,
                        dst=dst,
                        edge_type=etype,
                        reasons=(f"undeclared edge type {etype!r}",),
                    )
                )
            continue
        pair_set = set(pairs)
        out_degree: Counter[str] = (
            Counter(src for src, _ in pairs) if decl.functional else Counter()
        )
        cycle_edge_set: set[tuple[str, str]] = (
            _cycle_edges(pairs) if decl.acyclic else set()
        )

        for src, dst in pairs:
            reasons: list[str] = []
            if src in belief_types and belief_types[src] not in decl.src_types:
                reasons.append(f"disallowed src type {belief_types[src]!r}")
            if dst in belief_types and belief_types[dst] not in decl.dst_types:
                reasons.append(f"disallowed dst type {belief_types[dst]!r}")
            if decl.irreflexive and src == dst:
                reasons.append("self-loop (violates irreflexive)")
            if decl.symmetric and src > dst:
                reasons.append("higher id first (violates symmetric canonical order)")
            if decl.asymmetric and src != dst and (dst, src) in pair_set:
                reasons.append("reverse edge exists (violates asymmetric)")
            if decl.functional and out_degree.get(src, 0) > 1:
                reasons.append(
                    f"multiple outgoing edges from {src} (violates functional)"
                )
            if decl.acyclic and (src, dst) in cycle_edge_set:
                reasons.append("part of directed cycle (violates acyclic)")
            if reasons:
                counts[etype] = counts.get(etype, 0) + 1
                violations.append(
                    EdgeDeclarationViolation(
                        src=src,
                        dst=dst,
                        edge_type=etype,
                        reasons=tuple(reasons),
                    )
                )

    by_type = tuple(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
    return EdgeDeclarationStats(
        total=len(violations),
        total_edges=len(edges),
        by_type=by_type,
        violations=tuple(violations),
    )


def diagnose_edge_declarations(store_path: str) -> EdgeDeclarationStats | None:
    """Return edge-declaration check counts for `store_path`, or None (#2026).

    Read-only, via a plain sqlite connection so opening a store never
    runs migrations. Fail-soft on missing files, `:memory:`, or sqlite
    errors.
    """
    if store_path == ":memory:" or not Path(store_path).exists():
        return None
    from aelfrice.store import read_only_uri  # noqa: PLC0415

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(read_only_uri(store_path), uri=True)
        belief_rows = conn.execute("SELECT id, type FROM beliefs").fetchall()
        edge_rows = conn.execute("SELECT src, dst, type FROM edges").fetchall()
    except sqlite3.Error:
        return None
    finally:
        if conn is not None:
            conn.close()

    belief_types = {str(bid): str(btype) for bid, btype in belief_rows}
    edges = [(str(src), str(dst), str(etype)) for src, dst, etype in edge_rows]
    return find_edge_declaration_violations(belief_types, edges)


# Chronological direction used when breaking cycles and trimming functional
# fanout:
#   - TEMPORAL_NEXT: verified natural direction is newer -> older
#     (src = successor, dst = predecessor; temporal_spine.py).
#   - DERIVED_FROM: verified natural direction is newer -> older
#     (src = later/derived belief, dst = earlier/prior belief;
#      derivation.py, ingest.py).
#   - SUPERSEDES, RESOLVES, SUPPORTS: newer -> older is used as a
#     deterministic chronological tie-break heuristic when breaking cycles
#     (not a universal semantic invariant for all valid edges of those types).
_EdgeDirection = Literal["newer_to_older", "older_to_newer"]

_ACYCLIC_EDGE_DIRECTION: Final[dict[str, _EdgeDirection]] = {
    "TEMPORAL_NEXT": "newer_to_older",
    "DERIVED_FROM": "newer_to_older",
    "SUPERSEDES": "newer_to_older",
    "RESOLVES": "newer_to_older",
    "SUPPORTS": "newer_to_older",
}


@dataclass(frozen=True)
class EdgeRepairReport:
    """Summary of an `aelf doctor --repair-edges` run (#2026).

    `legacy_types_deleted` counts every edge whose `type` is outside
    `EDGE_TYPE_DECLARATIONS` (including legacy `IMPLEMENTS`, `TESTS`,
    pre-migration `POTENTIALLY_STALE`, and any unknown undeclared type).
    `unrepaired_endpoint_type_violations` counts edges remaining after
    repair only because an endpoint belief carries a `beliefs.type`
    outside `BELIEF_TYPES`; `--repair-edges` never deletes beliefs.
    """

    applied: bool
    total_edges_before: int
    total_edges_after: int
    violations_before: int
    violations_after: int
    self_loops_deleted: int
    legacy_types_deleted: int
    contradicts_canonicalized: int
    contradicts_duplicates_deleted: int
    cycle_edges_deleted: int
    by_type_deleted: dict[str, int]
    functional_edges_deleted: int = 0
    unrepaired_endpoint_type_violations: int = 0


@dataclass
class _StoredEdge:
    src: str
    dst: str
    edge_type: str
    weight: float
    anchor_text: str | None
    writer: str | None


@dataclass
class _RepairState:
    working: dict[tuple[str, str, str], _StoredEdge]
    deletes: list[tuple[str, str, str]] = field(
        default_factory=list[tuple[str, str, str]]
    )
    updates_by_key: dict[tuple[str, str, str], _StoredEdge] = field(
        default_factory=dict[tuple[str, str, str], _StoredEdge]
    )
    inserts_by_key: dict[tuple[str, str, str], _StoredEdge] = field(
        default_factory=dict[tuple[str, str, str], _StoredEdge]
    )
    by_type_deleted: dict[str, int] = field(default_factory=dict[str, int])

    def delete_key(self, key: tuple[str, str, str]) -> None:
        self.working.pop(key)
        self.deletes.append(key)
        etype = key[2]
        self.by_type_deleted[etype] = self.by_type_deleted.get(etype, 0) + 1


@dataclass
class _EdgeRepairPlan:
    deletes: list[tuple[str, str, str]]
    updates: list[_StoredEdge]
    inserts: list[_StoredEdge]
    report: EdgeRepairReport


def _parse_created_at_epoch(raw: str | None) -> float | None:
    """Parse an ISO-8601 `created_at` string to UTC POSIX seconds, or None."""
    if not raw:
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.timestamp()


def _pop_scc_component(
    tarjan_stack: list[str],
    on_stack: set[str],
    root: str,
) -> set[str]:
    """Pop one strongly connected component rooted at `root` from Tarjan stack."""
    comp: set[str] = set()
    for _ in range(len(tarjan_stack)):
        member = tarjan_stack.pop()
        on_stack.remove(member)
        comp.add(member)
        if member == root:
            break
    return comp


def _tarjan_nontrivial_sccs(
    pairs: Sequence[tuple[str, str]],
) -> list[set[str]]:
    """Return strongly connected components of size >= 2 in O(V + E) via iterative Tarjan."""
    adj: dict[str, list[str]] = {}
    vertices: dict[str, None] = {}
    edge_count = 0
    for src, dst in pairs:
        if src == dst:
            continue
        vertices[src] = None
        vertices[dst] = None
        adj.setdefault(src, []).append(dst)
        edge_count += 1

    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    tarjan_stack: list[str] = []
    sccs: list[set[str]] = []
    max_dfs_steps = 2 * (len(vertices) + edge_count) + 1

    for root in vertices:
        if root in indices:
            continue
        indices[root] = index_counter
        lowlink[root] = index_counter
        index_counter += 1
        tarjan_stack.append(root)
        on_stack.add(root)
        call_stack: list[tuple[str, int]] = [(root, 0)]

        for _ in range(max_dfs_steps):
            if not call_stack:
                break
            node, next_idx = call_stack[-1]
            neighbors = adj.get(node, ())
            if next_idx < len(neighbors):
                call_stack[-1] = (node, next_idx + 1)
                nxt = neighbors[next_idx]
                if nxt not in indices:
                    indices[nxt] = index_counter
                    lowlink[nxt] = index_counter
                    index_counter += 1
                    tarjan_stack.append(nxt)
                    on_stack.add(nxt)
                    call_stack.append((nxt, 0))
                elif nxt in on_stack:
                    lowlink[node] = min(lowlink[node], indices[nxt])
                continue

            call_stack.pop()
            if call_stack:
                parent = call_stack[-1][0]
                lowlink[parent] = min(lowlink[parent], lowlink[node])
            if lowlink[node] == indices[node]:
                comp = _pop_scc_component(tarjan_stack, on_stack, node)
                if len(comp) >= 2:
                    sccs.append(comp)

    return sccs


def _cycle_deletion_key(
    src: str,
    dst: str,
    direction: _EdgeDirection,
    created_epochs: Mapping[str, float | None],
) -> tuple[int, float, str, str]:
    """Return a deterministic priority key where larger means delete first.

    Bucket 2: chronologically inverted edge (sorted by inversion magnitude).
    Bucket 1: one or both endpoints missing a parseable `created_at`.
    Bucket 0: identical timestamps.
    Bucket -1: chronologically valid edge.
    Ties break deterministically on `(src, dst)`.
    """
    src_ts = created_epochs.get(src)
    dst_ts = created_epochs.get(dst)
    if src_ts is None or dst_ts is None:
        return (1, 0.0, src, dst)
    delta = (
        (dst_ts - src_ts) if direction == "newer_to_older" else (src_ts - dst_ts)
    )
    if delta > 0.0:
        return (2, delta, src, dst)
    if delta == 0.0:
        return (0, 0.0, src, dst)
    return (-1, delta, src, dst)


def _functional_keep_key(
    edge: _StoredEdge,
    direction: _EdgeDirection,
    created_epochs: Mapping[str, float | None],
) -> tuple[int, float, float, int, str]:
    """Return a deterministic sort key where smaller means keep this edge."""
    src_ts = created_epochs.get(edge.src)
    dst_ts = created_epochs.get(edge.dst)
    if src_ts is not None and dst_ts is not None:
        forward_gap = (
            (src_ts - dst_ts)
            if direction == "newer_to_older"
            else (dst_ts - src_ts)
        )
        if forward_gap >= 0.0:
            tier = 0
            gap_score = forward_gap
        else:
            tier = 2
            gap_score = -forward_gap
    else:
        tier = 1
        gap_score = 0.0
    writer_rank = 0 if edge.writer is None else 1
    return (tier, gap_score, -edge.weight, writer_rank, edge.dst)


def _count_endpoint_type_violations(stats: EdgeDeclarationStats) -> int:
    """Count violations caused by an endpoint's disallowed `beliefs.type`."""
    return sum(
        1
        for v in stats.violations
        if any(
            r.startswith(("disallowed src type", "disallowed dst type"))
            for r in v.reasons
        )
    )


def _plan_undeclared_and_self_loops(
    state: _RepairState,
    decls: Mapping[str, EdgeTypeDeclaration],
) -> tuple[int, int]:
    """Delete undeclared edge types and self-loops on irreflexive edge types."""
    undeclared_deleted = 0
    self_loops_deleted = 0
    for key in sorted(state.working):
        src, dst, etype = key
        decl = decls.get(etype)
        if decl is None:
            state.delete_key(key)
            undeclared_deleted += 1
        elif decl.irreflexive and src == dst:
            state.delete_key(key)
            self_loops_deleted += 1
    return undeclared_deleted, self_loops_deleted


def _plan_contradicts_repairs(
    state: _RepairState,
    decls: Mapping[str, EdgeTypeDeclaration],
) -> tuple[int, int]:
    """Flip or merge non-canonical symmetric edges (`src > dst`)."""
    canonicalized = 0
    duplicates_deleted = 0
    for key in sorted(state.working):
        src, dst, etype = key
        decl = decls.get(etype)
        if decl is None or not decl.symmetric or src <= dst:
            continue
        dup = state.working.pop(key)
        state.deletes.append(key)
        canon_key = (dst, src, etype)
        existing = state.working.get(canon_key)
        if existing is None:
            flipped = _StoredEdge(
                src=dst,
                dst=src,
                edge_type=etype,
                weight=dup.weight,
                anchor_text=dup.anchor_text,
                writer=dup.writer,
            )
            state.working[canon_key] = flipped
            state.inserts_by_key[canon_key] = flipped
            canonicalized += 1
            continue
        new_weight = max(existing.weight, dup.weight)
        new_anchor = (
            existing.anchor_text if existing.anchor_text else dup.anchor_text
        )
        new_writer = (
            None
            if (existing.writer is None or dup.writer is None)
            else existing.writer
        )
        if (
            new_weight != existing.weight
            or new_anchor != existing.anchor_text
            or new_writer != existing.writer
        ):
            existing.weight = new_weight
            existing.anchor_text = new_anchor
            existing.writer = new_writer
            state.updates_by_key[canon_key] = existing
        duplicates_deleted += 1
        state.by_type_deleted[etype] = state.by_type_deleted.get(etype, 0) + 1
    return canonicalized, duplicates_deleted


def _break_cycles_for_type(
    state: _RepairState,
    etype: str,
    direction: _EdgeDirection,
    created_epochs: Mapping[str, float | None],
) -> int:
    """Iteratively remove the worst edge per non-trivial SCC in O(V + E) per pass."""
    deleted = 0
    pairs = sorted(
        (src, dst) for src, dst, t in state.working if t == etype
    )
    for _ in range(len(pairs) + 1):
        if not pairs:
            break
        sccs = _tarjan_nontrivial_sccs(pairs)
        if not sccs:
            break
        node_to_comp: dict[str, int] = {}
        for comp_idx, scc in enumerate(sccs):
            for node in scc:
                node_to_comp[node] = comp_idx
        best_victim: dict[
            int, tuple[tuple[int, float, str, str], tuple[str, str]]
        ] = {}
        for src, dst in pairs:
            comp_idx = node_to_comp.get(src)
            if comp_idx is None or node_to_comp.get(dst) != comp_idx:
                continue
            score = _cycle_deletion_key(src, dst, direction, created_epochs)
            prev = best_victim.get(comp_idx)
            if prev is None or score > prev[0]:
                best_victim[comp_idx] = (score, (src, dst))
        victims: set[tuple[str, str]] = set()
        for victim in sorted(entry[1] for entry in best_victim.values()):
            victims.add(victim)
            state.delete_key((victim[0], victim[1], etype))
            deleted += 1
        pairs = [pair for pair in pairs if pair not in victims]
    return deleted


def _plan_cycle_repairs(
    state: _RepairState,
    decls: Mapping[str, EdgeTypeDeclaration],
    created_epochs: Mapping[str, float | None],
) -> int:
    """Break directed cycles and reverse pairs on acyclic edge types."""
    deleted = 0
    for etype in sorted({t for _, _, t in state.working}):
        decl = decls.get(etype)
        if decl is None or not decl.acyclic:
            continue
        direction: _EdgeDirection = (
            _ACYCLIC_EDGE_DIRECTION.get(etype) or "newer_to_older"
        )
        deleted += _break_cycles_for_type(
            state, etype, direction, created_epochs,
        )
    return deleted


def _plan_functional_repairs(
    state: _RepairState,
    decls: Mapping[str, EdgeTypeDeclaration],
    created_epochs: Mapping[str, float | None],
) -> int:
    """Trim extra outgoing edges on functional edge types (e.g. TEMPORAL_NEXT)."""
    deleted = 0
    for etype in sorted({t for _, _, t in state.working}):
        decl = decls.get(etype)
        if decl is None or not decl.functional:
            continue
        direction: _EdgeDirection = (
            _ACYCLIC_EDGE_DIRECTION.get(etype) or "newer_to_older"
        )
        outgoing: dict[str, list[_StoredEdge]] = {}
        for (src, _, t), edge in state.working.items():
            if t == etype:
                outgoing.setdefault(src, []).append(edge)
        for src in sorted(outgoing):
            edges_for_src = outgoing[src]
            if len(edges_for_src) <= 1:
                continue
            keeper = min(
                edges_for_src,
                key=lambda e: _functional_keep_key(e, direction, created_epochs),
            )
            for edge in sorted(edges_for_src, key=lambda e: e.dst):
                if edge.dst != keeper.dst:
                    state.delete_key((edge.src, edge.dst, etype))
                    deleted += 1
    return deleted


def _plan_edge_repairs(
    belief_types: Mapping[str, str],
    created_epochs: Mapping[str, float | None],
    stored_edges: Sequence[_StoredEdge],
    declarations: Mapping[str, EdgeTypeDeclaration] | None = None,
) -> _EdgeRepairPlan:
    """Compute a deterministic edge repair plan without touching SQLite."""
    if declarations is None:
        from aelfrice.models import EDGE_TYPE_DECLARATIONS

        decls: Mapping[str, EdgeTypeDeclaration] = EDGE_TYPE_DECLARATIONS
    else:
        decls = declarations

    edges_before = [(e.src, e.dst, e.edge_type) for e in stored_edges]
    violations_before = find_edge_declaration_violations(
        belief_types, edges_before, declarations=decls,
    ).total

    state = _RepairState(
        working={
            (e.src, e.dst, e.edge_type): _StoredEdge(
                src=e.src,
                dst=e.dst,
                edge_type=e.edge_type,
                weight=e.weight,
                anchor_text=e.anchor_text,
                writer=e.writer,
            )
            for e in stored_edges
        }
    )

    legacy_types_deleted, self_loops_deleted = _plan_undeclared_and_self_loops(
        state, decls,
    )
    contradicts_canonicalized, contradicts_duplicates_deleted = (
        _plan_contradicts_repairs(state, decls)
    )
    cycle_edges_deleted = _plan_cycle_repairs(state, decls, created_epochs)
    functional_edges_deleted = _plan_functional_repairs(
        state, decls, created_epochs,
    )

    post_stats = find_edge_declaration_violations(
        belief_types, sorted(state.working.keys()), declarations=decls,
    )
    report = EdgeRepairReport(
        applied=False,
        total_edges_before=len(stored_edges),
        total_edges_after=len(state.working),
        violations_before=violations_before,
        violations_after=post_stats.total,
        self_loops_deleted=self_loops_deleted,
        legacy_types_deleted=legacy_types_deleted,
        contradicts_canonicalized=contradicts_canonicalized,
        contradicts_duplicates_deleted=contradicts_duplicates_deleted,
        cycle_edges_deleted=cycle_edges_deleted,
        by_type_deleted=dict(sorted(state.by_type_deleted.items())),
        functional_edges_deleted=functional_edges_deleted,
        unrepaired_endpoint_type_violations=_count_endpoint_type_violations(
            post_stats,
        ),
    )
    return _EdgeRepairPlan(
        deletes=state.deletes,
        updates=[state.updates_by_key[k] for k in sorted(state.updates_by_key)],
        inserts=[state.inserts_by_key[k] for k in sorted(state.inserts_by_key)],
        report=report,
    )


def _load_edges_and_beliefs(
    conn: sqlite3.Connection,
) -> tuple[
    dict[str, str],
    dict[str, float | None],
    list[_StoredEdge],
]:
    """Read beliefs, created_at timestamps, and edges from an open connection."""
    belief_cols = {
        str(row[1])
        for row in conn.execute("PRAGMA table_info(beliefs)").fetchall()
    }
    if "created_at" in belief_cols:
        belief_rows = conn.execute(
            "SELECT id, type, created_at FROM beliefs"
        ).fetchall()
        belief_types = {str(bid): str(btype) for bid, btype, _ in belief_rows}
        created_epochs = {
            str(bid): _parse_created_at_epoch(
                str(ts) if ts is not None else None
            )
            for bid, _, ts in belief_rows
        }
    else:
        belief_rows = conn.execute("SELECT id, type FROM beliefs").fetchall()
        belief_types = {str(bid): str(btype) for bid, btype in belief_rows}
        created_epochs = {}

    edge_cols = {
        str(row[1])
        for row in conn.execute("PRAGMA table_info(edges)").fetchall()
    }
    has_anchor = "anchor_text" in edge_cols
    has_writer = "writer" in edge_cols
    select_cols = ["src", "dst", "type", "weight"]
    if has_anchor:
        select_cols.append("anchor_text")
    if has_writer:
        select_cols.append("writer")
    col_sql = ", ".join(select_cols)
    edge_rows = conn.execute(
        f"SELECT {col_sql} FROM edges"  # noqa: S608 fixed column names from schema
    ).fetchall()
    stored_edges: list[_StoredEdge] = []
    for row in edge_rows:
        idx = 4
        anchor: str | None = None
        if has_anchor:
            raw_anchor = row[idx]
            anchor = str(raw_anchor) if raw_anchor is not None else None
            idx += 1
        writer: str | None = None
        if has_writer:
            raw_writer = row[idx]
            writer = str(raw_writer) if raw_writer is not None else None
        stored_edges.append(
            _StoredEdge(
                src=str(row[0]),
                dst=str(row[1]),
                edge_type=str(row[2]),
                weight=float(row[3]),
                anchor_text=anchor,
                writer=writer,
            )
        )
    return belief_types, created_epochs, stored_edges


def repair_edge_declarations(
    store_path: str,
    *,
    apply: bool = False,
) -> EdgeRepairReport:
    """Repair edge-level declaration violations and delete undeclared edge types (#2026).

    When ``apply=False`` (default), opens the store read-only via
    ``read_only_uri``, never mutates the database, and returns the exact
    deterministic repair plan and counts.

    When ``apply=True``, reads and applies all deletes, updates, and
    canonicalizing inserts atomically inside a single ``BEGIN IMMEDIATE``
    transaction and bumps store/struct generations in ``schema_meta`` if
    present. Beliefs with unrecognized ``beliefs.type`` values are left
    untouched and their endpoint-type violations remain reported in
    ``unrepaired_endpoint_type_violations``, while independent edge-level
    violations (such as self-loops or non-canonical ``CONTRADICTS`` order)
    on edges touching those beliefs are still repaired.
    """
    if store_path == ":memory:" or not Path(store_path).exists():
        raise FileNotFoundError(f"store not found: {store_path}")

    if not apply:
        from aelfrice.store import read_only_uri

        conn = sqlite3.connect(read_only_uri(store_path), uri=True)
        try:
            belief_types, created_epochs, stored_edges = (
                _load_edges_and_beliefs(conn)
            )
        finally:
            conn.close()
        return _plan_edge_repairs(
            belief_types, created_epochs, stored_edges,
        ).report

    from aelfrice.store import apply_edge_repair_mutations

    conn = sqlite3.connect(store_path, isolation_level=None, timeout=30.0)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("BEGIN IMMEDIATE")
        try:
            belief_types, created_epochs, stored_edges = (
                _load_edges_and_beliefs(conn)
            )
            plan = _plan_edge_repairs(
                belief_types, created_epochs, stored_edges,
            )
            if plan.deletes or plan.updates or plan.inserts:
                apply_edge_repair_mutations(
                    conn,
                    deletes=plan.deletes,
                    updates=[
                        (
                            e.src,
                            e.dst,
                            e.edge_type,
                            e.weight,
                            e.anchor_text,
                            e.writer,
                        )
                        for e in plan.updates
                    ],
                    inserts=[
                        (
                            e.src,
                            e.dst,
                            e.edge_type,
                            e.weight,
                            e.anchor_text,
                            e.writer,
                        )
                        for e in plan.inserts
                    ],
                )
                conn.execute("COMMIT")
            else:
                conn.execute("ROLLBACK")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
    finally:
        conn.close()

    post_stats = diagnose_edge_declarations(store_path)
    violations_after = (
        post_stats.total if post_stats is not None else plan.report.violations_after
    )
    total_edges_after = (
        post_stats.total_edges
        if post_stats is not None
        else plan.report.total_edges_after
    )
    endpoint_violations = (
        _count_endpoint_type_violations(post_stats)
        if post_stats is not None
        else plan.report.unrepaired_endpoint_type_violations
    )
    return EdgeRepairReport(
        applied=True,
        total_edges_before=plan.report.total_edges_before,
        total_edges_after=total_edges_after,
        violations_before=plan.report.violations_before,
        violations_after=violations_after,
        self_loops_deleted=plan.report.self_loops_deleted,
        legacy_types_deleted=plan.report.legacy_types_deleted,
        contradicts_canonicalized=plan.report.contradicts_canonicalized,
        contradicts_duplicates_deleted=plan.report.contradicts_duplicates_deleted,
        cycle_edges_deleted=plan.report.cycle_edges_deleted,
        by_type_deleted=plan.report.by_type_deleted,
        functional_edges_deleted=plan.report.functional_edges_deleted,
        unrepaired_endpoint_type_violations=endpoint_violations,
    )


def format_edge_repair_report(report: EdgeRepairReport) -> str:
    """Human-readable rendering of `repair_edge_declarations` output."""
    mode = "applied" if report.applied else "dry-run"
    lines: list[str] = [
        f"edge declaration repair ({mode}):",
        f"  edges: {report.total_edges_before} -> {report.total_edges_after}",
        f"  violations: {report.violations_before} -> {report.violations_after}",
        f"  self-loops deleted: {report.self_loops_deleted}",
        f"  undeclared / legacy types deleted: {report.legacy_types_deleted}",
        f"  CONTRADICTS canonicalized: {report.contradicts_canonicalized}",
        f"  CONTRADICTS duplicates deleted: {report.contradicts_duplicates_deleted}",
        f"  cycle / reverse-pair edges deleted: {report.cycle_edges_deleted}",
    ]
    if report.functional_edges_deleted:
        lines.append(
            f"  functional excess edges deleted: {report.functional_edges_deleted}"
        )
    if report.unrepaired_endpoint_type_violations:
        lines.append(
            "  unrepaired endpoint belief-type violations: "
            f"{report.unrepaired_endpoint_type_violations}"
        )
    if report.by_type_deleted:
        lines.append("  deleted by type:")
        for etype, count in sorted(report.by_type_deleted.items()):
            lines.append(f"    {etype}: {count}")
    total_changes = (
        report.self_loops_deleted
        + report.legacy_types_deleted
        + report.contradicts_canonicalized
        + report.contradicts_duplicates_deleted
        + report.cycle_edges_deleted
        + report.functional_edges_deleted
    )
    if not report.applied:
        if total_changes > 0:
            lines.append("dry-run; re-run with --apply to repair these edges.")
        elif report.violations_after == 0:
            lines.append("nothing to do.")
        else:
            lines.append("no repairable edge-level violations found.")
    elif total_changes == 0 and report.violations_after == 0:
        lines.append("nothing to do.")
    if report.violations_after > 0:
        lines.append(
            "note: remaining violation(s) involve disallowed endpoint "
            "beliefs.type values and require retyping those beliefs directly."
        )
    return "\n".join(lines)


@dataclass(frozen=True)
class IngestRuleSetStats:
    """How many `ingest_log` rows carry the current rule-set digest (#1658).

    `total` is every row in `ingest_log`. `missing` counts rows with no
    `rule_set_hash`: rows written before ingest stamped one, the
    `legacy_unknown` rows the store synthesizes for beliefs that had no
    log row, and rows written when the digest could not be computed.
    `mismatched`
    counts rows whose digest differs from `current_hash`, meaning the
    classifier rules changed after they were written. When this process
    could not compute a digest, `current_hash` and `mismatched` are None.
    """

    total: int
    missing: int
    mismatched: int | None
    current_hash: str | None


def diagnose_ingest_rule_set(
    store_path: str, current_hash: str | None = None,
) -> IngestRuleSetStats | None:
    """Count `ingest_log` rows by rule-set digest for `store_path` (#1658).

    It runs one aggregate query over a read-only plain sqlite connection,
    for the same reason `diagnose_dangling_edges` does: opening a
    `MemoryStore` runs pending migrations. `current_hash` defaults to this
    process's `rule_set_hash()`.

    Fail-soft: a missing file, a store with no `ingest_log` table, or any
    sqlite error yields None and the section is not rendered.
    """
    if store_path == ":memory:" or not Path(store_path).exists():
        return None
    if current_hash is None:
        from aelfrice.classification_core import (  # noqa: PLC0415
            rule_set_hash,
        )

        current_hash = rule_set_hash()
    from aelfrice.store import read_only_uri  # noqa: PLC0415

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(read_only_uri(store_path), uri=True)
        row = conn.execute(
            "SELECT COUNT(*), "
            "SUM(rule_set_hash IS NULL OR rule_set_hash = ''), "
            "SUM(rule_set_hash IS NOT NULL AND rule_set_hash <> '' "
            "AND rule_set_hash IS NOT ?) "
            "FROM ingest_log",
            (current_hash,),
        ).fetchone()
    except sqlite3.Error:
        return None
    finally:
        if conn is not None:
            conn.close()
    if row is None:
        return None
    return IngestRuleSetStats(
        total=int(row[0] or 0),
        missing=int(row[1] or 0),
        mismatched=int(row[2] or 0) if current_hash is not None else None,
        current_hash=current_hash,
    )


def diagnose_reworded_support_log(
    store_path: str, project_root: Path | None = None,
) -> int | None:
    """Count the logged reworded-support rows when the log is on (#1650).

    Returns the number of `belief_support_evidence` rows with applied=0,
    or None when `[ingest] log_reworded_support` (or its env var) is off
    for `project_root`, so the section is shown only to someone who
    turned the log on. Opens the store `read_only=True`, which runs no
    migration; a store without the table counts 0.

    Fail-soft: a missing file, an unreadable store, or any error yields
    None and the section is not rendered.
    """
    from aelfrice.store import MemoryStore as _Store  # noqa: PLC0415
    from aelfrice.supports_log import (  # noqa: PLC0415
        is_reworded_support_log_enabled,
    )

    if store_path == ":memory:" or not Path(store_path).exists():
        return None
    try:
        if not is_reworded_support_log_enabled(start=project_root):
            return None
        store = _Store(store_path, read_only=True)
    except Exception:  # noqa: BLE001 - fail-soft section
        return None
    try:
        return store.count_support_evidence(applied=False)
    except Exception:  # noqa: BLE001 - fail-soft section
        return None
    finally:
        store.close()


# ---------------------------------------------------------------------------
# UserPromptSubmit telemetry section (#218 AC4)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UserPromptSubmitTelemetryStats:
    """Rolling statistics derived from the UserPromptSubmit telemetry file.

    `fire_count` is the total number of records in the ring buffer.
    `p50_chars` and `p95_chars` are the 50th- and 95th-percentile
    injection size in characters. `median_collapse_rate` is the median
    ratio of n_returned / n_unique_content_hashes across all records
    (1.0 means no duplicates seen).
    """

    fire_count: int
    p50_chars: float
    p95_chars: float
    median_collapse_rate: float


def diagnose_user_prompt_submit_telemetry(
    telemetry_path: Path,
) -> UserPromptSubmitTelemetryStats | None:
    """Read the UserPromptSubmit telemetry ring buffer and return rolling stats.

    Returns `None` when the file does not exist or is empty. Raises
    `ValueError` when the file exists but contains malformed JSON.
    """
    from aelfrice.hook_audit import (  # noqa: PLC0415
        read_user_prompt_submit_telemetry,
    )

    records = read_user_prompt_submit_telemetry(telemetry_path)
    if not records:
        return None

    chars: list[float] = sorted(
        float(r.get("total_chars", 0)) for r in records
    )
    collapse_rates: list[float] = []
    for r in records:
        n_ret = int(r.get("n_returned", 0))
        n_uniq = int(r.get("n_unique_content_hashes", 0))
        if n_uniq > 0:
            collapse_rates.append(n_ret / n_uniq)
        else:
            collapse_rates.append(1.0)
    collapse_rates.sort()

    return UserPromptSubmitTelemetryStats(
        fire_count=len(records),
        p50_chars=_percentile(chars, 50),
        p95_chars=_percentile(chars, 95),
        median_collapse_rate=_percentile(collapse_rates, 50),
    )


def _load_settings_json(path: Path) -> dict[str, object]:
    """Read settings.json. Empty / nonexistent files are treated as {}."""
    if not path.exists():
        return {}
    raw = path.read_text(encoding="utf-8")
    if not raw.strip():
        return {}
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError(
            f"settings file must contain a JSON object at top level: {path}"
        )
    return cast(dict[str, object], parsed)

Scope = Literal["user", "project"]

_HOOKS_KEY: Final[str] = "hooks"
_STATUSLINE_KEY: Final[str] = "statusLine"
_INNER_HOOKS_KEY: Final[str] = "hooks"
_TYPE_KEY: Final[str] = "type"
_COMMAND_KEY: Final[str] = "command"
_HOOK_TYPE_COMMAND: Final[str] = "command"

# Tokens that signal "this is a shell expression, do not try to verify
# the first program statically." We record these as 'skipped' UNLESS
# the command starts with a known interpreter and a script path can be
# extracted (handled separately).
_SHELL_INDICATORS: Final[tuple[str, ...]] = ("|", "&&", "||", "`", "$(", ";")

# Interpreters whose first non-flag argument is the script we should
# verify -- catches `bash /path/to/script.sh`, `sh ./tool.sh`, etc.
_SCRIPT_INTERPRETERS: Final[frozenset[str]] = frozenset(
    {"bash", "sh", "zsh", "python", "python3"}
)

# Substring marker for the silent-failure pattern: `bash foo
# 2>/dev/null || true` swallows every category of script breakage.
# We surface a soft warning when a hook command contains this, even
# if the underlying script resolves -- the pattern itself is the
# anti-feature (issue #114).
_SILENT_FAILURE_MARKER: Final[str] = "2>/dev/null || true"

# Where setup-installed bash hook wrappers should append stderr.
# `aelf doctor` reads (but does not create) this path.
# Declarations only: resolved lazily via `__getattr__` (#1930).
HOOK_FAILURES_LOG: Path
# How many trailing lines of the hook-failures log to surface.
_HOOK_FAILURES_TAIL: Final[int] = 10

# Root directory under which per-project aelfrice state lives.
# Each sub-directory is a project-id slug; memory.db sits directly inside.
# Override via `aelfrice_projects_dir` kwarg on `diagnose()` (tests use this).
_AELFRICE_PROJECTS_DIR: Path


def _hook_failures_log() -> Path:
    override = globals().get("HOOK_FAILURES_LOG")
    if isinstance(override, Path):
        return override
    return safe_home() / ".aelfrice" / "logs" / "hook-failures.log"


def _aelfrice_projects_dir() -> Path:
    override = globals().get("_AELFRICE_PROJECTS_DIR")
    if isinstance(override, Path):
        return override
    return safe_home() / ".aelfrice" / "projects"


def __getattr__(name: str) -> Any:
    if name == "HOOK_FAILURES_LOG":
        return _hook_failures_log()
    if name == "_AELFRICE_PROJECTS_DIR":
        return _aelfrice_projects_dir()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@dataclass(frozen=True)
class LegacySchemaDB:
    """One per-project DB detected as pre-v1.x (no `origin` column).

    `path`      — absolute path to the memory.db file.
    `row_count` — number of rows in the `beliefs` table.
    `idle_days` — whole days since the file was last modified (mtime).
    """
    path: Path
    row_count: int
    idle_days: int


@dataclass(frozen=True)
class DormantDB:
    """One per-project DB detected as idle for >= the dormancy threshold (#594).

    `path`        — absolute path to the memory.db file.
    `row_count`   — number of rows in the `beliefs` table (0 when the
                    table is missing or empty; both still count as
                    pruneable when the file itself is dormant).
    `idle_days`   — whole days since the file was last modified (mtime).
    `size_bytes`  — file size of the memory.db, surfaced so the user
                    knows what storage they reclaim by pruning.
    """
    path: Path
    row_count: int
    idle_days: int
    size_bytes: int


@dataclass(frozen=True)
class MigratedDB:
    """One per-project DB auto-migrated in place to the modern schema (#593).

    `path`        — final path of the now-modern-schema DB.
    `backup_path` — sibling preserving the original pre-v1.x file.
    `row_count`   — beliefs inserted into the modern-schema DB.
    `duration_ms` — wall-clock time for the migration.
    """
    path: Path
    backup_path: Path
    row_count: int
    duration_ms: int


@dataclass(frozen=True)
class FailedMigrateDB:
    """One per-project DB that auto-migrate could not action (#593).

    `path`   — the legacy DB path; the file is untouched after failure.
    `reason` — short label (exception class name) for the failure mode.
    """
    path: Path
    reason: str


@dataclass(frozen=True)
class CommandFinding:
    """One hook/statusline command we inspected.

    `location` is a human-readable JSON path like "hooks.PreToolUse[0].hooks[0]"
    or "statusLine". `command` is the raw command string. `program` is the
    first whitespace token (the executable). `status` is one of:
      * 'ok'      - program resolves to an existing executable.
      * 'broken'  - program does not resolve.
      * 'skipped' - command contains shell metacharacters; cannot statically verify.

    `silent_failure` is True when the command contains the
    `2>/dev/null || true` wrapper that hides script breakage from the
    user. Reported even when status is 'ok' (the wrapper itself is the
    anti-feature; issue #114).
    """
    settings_path: Path
    location: str
    command: str
    program: str
    status: Literal["ok", "broken", "skipped"]
    detail: str = ""
    silent_failure: bool = False


@dataclass
class DoctorReport:
    """Aggregate result of scanning one or more settings.json files."""
    scopes_scanned: list[tuple[Scope, Path]] = field(
        default_factory=lambda: cast(list[tuple[Scope, Path]], [])
    )
    findings: list[CommandFinding] = field(
        default_factory=lambda: cast(list[CommandFinding], [])
    )
    hook_failures_log: Path | None = None
    hook_failures_tail: tuple[str, ...] = ()
    # Slash commands installed under ~/.claude/commands/aelf/ that
    # name a subcommand the running `aelf` CLI does not implement
    # (issue #115 acceptance: surface the gap so a user on a branch
    # without a feature still sees the slash file but knows it'll
    # error out).
    orphan_slash_commands: list[str] = field(
        default_factory=lambda: cast(list[str], [])
    )
    stale_slash_commands: list[str] = field(
        default_factory=lambda: cast(list[str], [])
    )
    # v1.5.0 #155 AC8: search_tool_hook telemetry stats.
    # None  → telemetry section not requested or telemetry file absent.
    # SearchToolTelemetryStats → computed stats from the ring buffer.
    search_tool_telemetry: SearchToolTelemetryStats | None = None
    # Path to the telemetry file that was (or would be) read.
    search_tool_telemetry_path: Path | None = None
    # True when the file existed but was malformed (ValueError from read).
    search_tool_telemetry_corrupt: bool = False
    # #218 AC4: user_prompt_submit_hook telemetry stats.
    user_prompt_submit_telemetry: UserPromptSubmitTelemetryStats | None = None
    user_prompt_submit_telemetry_path: Path | None = None
    user_prompt_submit_telemetry_corrupt: bool = False
    # #1375: edges whose src or dst names a belief that does not exist.
    # The `edges` table carries no foreign key and `insert_edge` does not
    # check endpoint existence, so nothing else reports these. None when
    # no store path was supplied or the store could not be read.
    dangling_edges: DanglingEdgeStats | None = None
    # #2050: supersession graph anomalies (cycles, direct multi-supersession,
    # locked beliefs reached by live unlocked beliefs). Informational: never
    # changes exit code.
    supersession: SupersessionStats | None = None
    # #2026: stored edges breaking their type's endpoint or graph-characteristic
    # declaration. Informational: never changes exit code.
    edge_declarations: EdgeDeclarationStats | None = None
    # #1658: ingest_log rows by rule-set digest. None when no store path
    # was supplied or the store could not be read.
    ingest_rule_set: IngestRuleSetStats | None = None
    # #1650: reworded restatements logged with applied=0. None when no
    # store path was supplied, the store could not be read, or the log
    # is off.
    reworded_support_logged: int | None = None
    # #1236: opt-in AELF-USED capture compliance stats. None when no store
    # path was supplied, the store could not be read, or capture is off and
    # no used_memory_reports table exists yet.
    used_memory_capture: UsedMemoryCaptureStats | None = None
    # Runtime deps declared in pyproject.toml that are not importable
    # in the current environment (issue #236: stale uv tool env).
    missing_runtime_deps: list[str] = field(
        default_factory=lambda: cast(list[str], [])
    )
    # Basenames of default-on manifest hooks absent from every scanned
    # settings.json. Installs that predate a default flip end up here
    # (#557): they have partial wiring and need a re-run. Since #1161 the
    # covered set is read from the bundled manifest rather than a
    # hand-maintained tuple, so it tracks the installer automatically.
    missing_auto_capture_hooks: list[str] = field(
        default_factory=lambda: cast(list[str], [])
    )
    # `aelf-*` hook entries installed more than once for the same
    # (event, matcher, basenames) — every one of them fires per event,
    # so a duplicate is pure doubled latency (#1161). Repaired by
    # `aelf doctor hooks --fix`.
    duplicate_hook_entries: list[DuplicateHookEntry] = field(
        default_factory=lambda: cast(list["DuplicateHookEntry"], [])
    )
    # #1956: transcript-logger events wired in both the user and the
    # project settings file. The per-file check above sees one entry in
    # each, so it reports nothing, but both copies fire on every event.
    cross_scope_logger_entries: list[CrossScopeLoggerEntry] = field(
        default_factory=lambda: cast(list["CrossScopeLoggerEntry"], [])
    )
    # Per-project DBs under ~/.aelfrice/projects/*/memory.db that use
    # the pre-v1.x schema (no `origin` column on the `beliefs` table)
    # and have at least one row. These DBs cannot participate in the
    # v2.x lifecycle (agent_remembered, user_validated, calibrated
    # weights, aelf:promote) without `aelf migrate` (#589). The field
    # holds the pre-migration detection set; after `diagnose()` runs
    # the auto-migrate pass (#593), check `migrated_dbs` for success
    # outcomes and `failed_migrate_dbs` for the residual nag.
    legacy_schema_dbs: list[LegacySchemaDB] = field(
        default_factory=lambda: cast(list[LegacySchemaDB], [])
    )
    # #1161: one-shot store migrations that raised on a recent open,
    # mapping method name -> exception repr. Since #1161 such a failure
    # no longer prevents the store from opening — the pass is recorded
    # and skipped — so this report is the operator's only signal that
    # the store is running with an incomplete migration. Empty on a
    # healthy store. Populated only when `diagnose` is given a
    # `store_path` it can open.
    failed_store_migrations: dict[str, str] = field(
        default_factory=lambda: cast(dict[str, str], {})
    )
    # Per-project DBs that the auto-migrate pass brought forward to
    # the modern schema this run (#593). Each entry preserves the
    # backup path so the operator can recover the pre-migration file
    # if anything looks off after the fact.
    migrated_dbs: list[MigratedDB] = field(
        default_factory=lambda: cast(list[MigratedDB], [])
    )
    # Per-project DBs detected as legacy but where the auto-migrate
    # pass raised (e.g. backup target already exists; sqlite read
    # errors). The legacy file is untouched on failure; the operator
    # can investigate manually and re-run.
    failed_migrate_dbs: list[FailedMigrateDB] = field(
        default_factory=lambda: cast(list[FailedMigrateDB], [])
    )
    # HRR persistence state (#696). Keys: enabled (bool), dir (Path|None),
    # on_disk_bytes (int), reason (str|None), last_build_seconds (float|None).
    # None when the HRR persist probe was not requested (no store_path).
    hrr_persist_state: dict[str, object] | None = None
    # #1359: whether the UserPromptSubmit hook will write the
    # <aelfrice-memory> block, resolved from AELFRICE_MEMORY_BLOCK and
    # `[memory_block] enabled`. "Is this thing on?" is the question the
    # block's own hint line points here to answer, so the row is
    # unconditional on both `format_report` paths rather than rendered
    # only when the state is interesting. None is the one silent case
    # and means the probe itself failed — `aelfrice.hook` would not
    # import — which is a broken install doctor reports elsewhere.
    memory_block_enabled: bool | None = None
    # #1622: typed `/aelf:lock` requests that failed and are still not
    # locked. Rendered on both `format_report` paths whatever its value.
    # None means no store path was supplied, which renders as unknown;
    # the report's own `known` flag covers a disabled audit and an
    # unreadable store. Informational: it never changes the exit code.
    lock_gaps: "LockGapReport | None" = None
    # #1681: repository locks that near-duplicate a user lock, so the
    # user can unlock them by hand. Rendered on both `format_report`
    # paths; None means no store path was supplied. Informational: it
    # never changes the exit code.
    user_lock_duplicates: UserLockDuplicateReport | None = None
    # #1944: user locks past their share of a hook fire. Rendered on both
    # `format_report` paths only when some are; None means the check did
    # not run. A warning only: it never changes the exit code.
    user_lock_share: UserLockShareReport | None = None
    # #1652: `$HOME/.aelfrice.toml` when it exists and the project has no
    # config of its own, so its settings silently do not apply (#1582).
    # A warning only: it never changes the exit code.
    ignored_home_config: Path | None = None
    # #1657: the claude-memory mirror hook is installed and the project has
    # memory to mirror, but nothing has turned the mirror on (no env, no
    # TOML, no consent sentinel), so it never writes. A warning only.
    mirror_consent_missing: bool = False
    # #1989: manifest / opt-outs load state so fallback usage and unreadable
    # config files are surfaced honestly in `format_report()`.
    manifest_error: str | None = None
    opt_outs_error: str | None = None
    used_manifest_fallback: bool = False
    superseded_auto_capture_hooks: list[str] = field(
        default_factory=lambda: cast(list[str], [])
    )

    @property
    def broken(self) -> list[CommandFinding]:
        return [f for f in self.findings if f.status == "broken"]

    @property
    def aelf_broken(self) -> list[CommandFinding]:
        return [f for f in self.broken if _is_aelf_finding(f)]

    @property
    def third_party_broken(self) -> list[CommandFinding]:
        return [f for f in self.broken if not _is_aelf_finding(f)]

    @property
    def ok_count(self) -> int:
        return sum(1 for f in self.findings if f.status == "ok")

    @property
    def skipped_count(self) -> int:
        return sum(1 for f in self.findings if f.status == "skipped")

    @property
    def silent_failure(self) -> list[CommandFinding]:
        return [f for f in self.findings if f.silent_failure]


def _scan_settings_scopes(
    report: DoctorReport,
    user_path: Path,
    project_path: Path,
) -> list[tuple[str, str | None, str]]:
    user_hooks: list[tuple[str, str | None, str]] = []
    for scope, path in (("user", user_path), ("project", project_path)):
        if not path.exists():
            continue
        report.scopes_scanned.append((scope, path))
        report.findings.extend(_scan_settings(path))
        user_hooks.extend(_scan_hook_entries(path))
        report.duplicate_hook_entries.extend(find_duplicate_hook_entries(path))
    return user_hooks


def _populate_store_diagnostics(
    report: DoctorReport,
    store_path: str,
    project_root: Path | None,
    user_store_path: str | None,
) -> None:
    report.failed_store_migrations = _read_failed_store_migrations(store_path)
    # #1375: dangling-edge count, same read-only handle policy.
    report.dangling_edges = diagnose_dangling_edges(store_path)
    # #2050: supersession graph counts, same read-only handle policy.
    report.supersession = diagnose_supersession(store_path)
    # #2026: edge declaration checks, same read-only handle policy.
    report.edge_declarations = diagnose_edge_declarations(store_path)
    # #1658: rule-set digest coverage, same read-only handle policy.
    report.ingest_rule_set = diagnose_ingest_rule_set(store_path)
    # #1650: logged reworded support, read-only, shown when the log is on.
    report.reworded_support_logged = diagnose_reworded_support_log(
        store_path, project_root,
    )
    # #1236: AELF-USED capture compliance stats, read-only.
    report.used_memory_capture = diagnose_used_memory_capture(
        store_path, project_root,
    )
    # #1622: unapplied typed locks, read-only, same policy. Guarded
    # here as well: the detector reports its known failures as
    # unknown, and anything it did not anticipate must not end the
    # doctor run either.
    try:
        report.lock_gaps = diagnose_lock_gaps(
            store_path, project_root, user_store_path,
        )
    except Exception as exc:  # noqa: BLE001 - fail-soft section
        from aelfrice.lock_gaps import (  # noqa: PLC0415
            LockGapReport as _LockGapReport,
        )

        report.lock_gaps = _LockGapReport(
            known=False,
            unknown_reason=f"the check failed: {type(exc).__name__}",
        )
    # #1681: read-only, and never creates the user store. Guarded
    # like the lock-gap check: an unanticipated failure must not end
    # the doctor run.
    try:
        report.user_lock_duplicates = diagnose_user_lock_duplicates(
            store_path, user_store_path,
        )
    except Exception as exc:  # noqa: BLE001 - fail-soft section
        report.user_lock_duplicates = UserLockDuplicateReport(
            known=False,
            unknown_reason=f"the check failed: {type(exc).__name__}",
        )
    # #1944: read-only like the check above, and fail-soft.
    try:
        report.user_lock_share = diagnose_user_lock_share(
            store_path, user_store_path, project_root=project_root,
        )
    except Exception as exc:  # noqa: BLE001 - fail-soft section
        report.user_lock_share = UserLockShareReport(
            known=False,
            unknown_reason=f"the check failed: {type(exc).__name__}",
        )


def _populate_telemetry_diagnostics(
    report: DoctorReport,
    store_path: str | None,
    project_root: Path | None,
    tel_path: Path | None,
    ups_tel_path: Path | None,
) -> None:
    telemetry_store = (
        _telemetry_store(store_path, project_root)
        if tel_path is None or ups_tel_path is None
        else None
    )
    if tel_path is None and telemetry_store is not None:
        from aelfrice.hook_search_tool import telemetry_path_for_db  # noqa: PLC0415

        tel_path = telemetry_path_for_db(telemetry_store)
    if tel_path is not None:
        report.search_tool_telemetry_path = tel_path
        try:
            report.search_tool_telemetry = diagnose_search_tool_telemetry(tel_path)
        except (ValueError, TypeError, OSError):
            report.search_tool_telemetry_corrupt = True
    if ups_tel_path is None and telemetry_store is not None:
        from aelfrice import hook_audit  # noqa: PLC0415

        ups_tel_path = hook_audit.user_prompt_submit_telemetry_path(
            telemetry_store,
        )
    if ups_tel_path is not None:
        report.user_prompt_submit_telemetry_path = ups_tel_path
        try:
            report.user_prompt_submit_telemetry = (
                diagnose_user_prompt_submit_telemetry(ups_tel_path)
            )
        except (ValueError, TypeError, OSError):
            report.user_prompt_submit_telemetry_corrupt = True


def _populate_config_and_mirror(
    report: DoctorReport,
    project_root: Path | None,
) -> None:
    # #1652: a per-user config the bounded walk no longer reads.
    try:
        from aelfrice.config_discovery import ignored_home_config  # noqa: PLC0415

        report.ignored_home_config = ignored_home_config(
            project_root if project_root is not None else Path.cwd(),
        )
    except Exception:  # noqa: BLE001 - fail-soft section
        report.ignored_home_config = None
    # #1657: an installed mirror hook that consent never switched on. The
    # sentinel sits beside the store doctor opens (`db_path()`, from the cwd),
    # like every other store check here; `project_root` picks the memory
    # directory and the TOML.
    try:
        from aelfrice.claude_memory import (  # noqa: PLC0415
            derive_memory_dir,
            mirror_consent_missing,
        )
        from aelfrice.setup import CLAUDE_MEMORY_MIRROR_SCRIPT_NAME  # noqa: PLC0415

        root = project_root if project_root is not None else Path.cwd()
        hook_installed = any(
            CLAUDE_MEMORY_MIRROR_SCRIPT_NAME in f.command for f in report.findings
        )
        report.mirror_consent_missing = (
            hook_installed
            and derive_memory_dir(root).is_dir()
            and mirror_consent_missing(start=root)
        )
    except Exception:  # noqa: BLE001 - fail-soft section
        report.mirror_consent_missing = False


def diagnose(  # noqa: PLR0913 -- public diagnostic API with optional path overrides
    *,
    user_settings: Path | None = None,
    project_root: Path | None = None,
    hook_failures_log: Path | None = None,
    slash_commands_dir: Path | None = None,
    known_cli_subcommands: frozenset[str] | None = None,
    search_tool_telemetry_path: Path | None = None,
    user_prompt_submit_telemetry_path: Path | None = None,
    aelfrice_projects_dir: Path | None = None,
    hrr_store_path: str | None = None,
    hrr_dim: int = 512,
    store_path: str | None = None,
    user_store_path: str | None = None,
) -> DoctorReport:
    """Walk user and project settings.json, return a DoctorReport.

    Defaults: user_settings -> ~/.claude/settings.json,
    project_root -> Path.cwd() (only scanned if .claude/settings.json
    exists there). When the file at `hook_failures_log` (default
    `~/.aelfrice/logs/hook-failures.log`) exists and is non-empty,
    the last few lines are surfaced in the report. When
    `known_cli_subcommands` is provided, doctor additionally checks
    the slash-commands directory (default `~/.claude/commands/aelf/`)
    for files naming subcommands the running CLI does not implement
    (issue #115). The search_tool_hook telemetry section reads
    `search_tool_telemetry_path`, which defaults to the file beside the
    store the hooks write to (`_telemetry_store`, #2055). Similarly for
    `user_prompt_submit_telemetry_path` (#218 AC4).
    `aelfrice_projects_dir` overrides the default scan root for
    per-project DBs (`~/.aelfrice/projects`); useful in tests (#589).
    `hrr_store_path` enables the HRR persist-state block (#696) — pass
    the resolved DB path so doctor can probe `_resolve_persist_dir`.
    `hrr_dim` is the HRR dimension (default 512, matches DEFAULT_DIM).
    `store_path` enables the incomplete-migration block (#1161) — pass
    the resolved DB path so doctor can read the store's failed one-shot
    migrations. Omitted (or unopenable) leaves that block quiet.
    `user_store_path` is the user lock store (#1681) the lock-gap and
    duplicate-lock checks read; it defaults to `db_paths.user_db_path()`.
    """
    # Both home-derived paths are read through `_setup` rather than
    # copied in at import: doctor used to hold a by-value alias of
    # USER_SETTINGS_PATH and its OWN second constant named
    # SLASH_COMMANDS_DIR_DEFAULT, so a test patching setup's globals
    # reached neither (#1320).
    user_path = (
        user_settings if user_settings is not None
        else _setup.USER_SETTINGS_PATH
    )
    project_path = (
        project_root if project_root is not None else Path.cwd()
    ) / PROJECT_SETTINGS_RELPATH
    report = DoctorReport()
    user_hooks = _scan_settings_scopes(report, user_path, project_path)
    report.cross_scope_logger_entries = find_cross_scope_logger_entries(
        user_path, project_path,
    )
    log_path = (
        hook_failures_log if hook_failures_log is not None else _hook_failures_log()
    )
    report.hook_failures_log = log_path
    report.hook_failures_tail = _tail_log(log_path, _HOOK_FAILURES_TAIL)
    report.missing_runtime_deps = _check_runtime_deps()
    (
        report.missing_auto_capture_hooks,
        report.superseded_auto_capture_hooks,
        report.manifest_error,
        report.opt_outs_error,
        report.used_manifest_fallback,
    ) = _check_auto_capture_hooks_detailed(report.findings, user_hooks)
    # #589: scan per-project DBs for pre-v1.x schema (no `origin` column).
    _proj_dir = (
        aelfrice_projects_dir
        if aelfrice_projects_dir is not None
        else _aelfrice_projects_dir()
    )
    report.legacy_schema_dbs = _check_legacy_schema_dbs(projects_dir=_proj_dir)
    # #1161: read incomplete one-shot migrations off the active store.
    # Fail-soft on every error: doctor's job here is to report, and a
    # store that cannot be opened at all is already covered by the
    # legacy-schema and graph-health blocks.
    if store_path is not None:
        _populate_store_diagnostics(
            report, store_path, project_root, user_store_path,
        )
    # #593: auto-migrate any detected legacy DBs in place. Operator
    # decision was "no prompt, no banner" — silent migration with a
    # `.pre-v1x.bak` backup hop. Failures degrade to the residual
    # `failed_migrate_dbs` nag.
    (
        report.migrated_dbs,
        report.failed_migrate_dbs,
    ) = _auto_migrate_legacy_dbs(report.legacy_schema_dbs)
    if known_cli_subcommands is not None:
        slash_dir = (
            slash_commands_dir if slash_commands_dir is not None
            else _setup.SLASH_COMMANDS_DIR_DEFAULT
        )
        report.orphan_slash_commands = _scan_orphan_slash_commands(
            slash_dir, known_cli_subcommands,
        )
        report.stale_slash_commands = _setup.scan_stale_slash_commands(slash_dir)
    # v1.5.0 #155 AC8 / #218 AC4 / #2055: telemetry sections.
    _populate_telemetry_diagnostics(
        report, store_path, project_root,
        search_tool_telemetry_path, user_prompt_submit_telemetry_path,
    )
    _populate_config_and_mirror(report, project_root)
    # #696: HRR persist-state block — populate when hrr_store_path is
    # provided. Uses a transient HRRStructIndexCache instance (read-only,
    # does not trigger any build or WARNING log).
    if hrr_store_path is not None:
        report.hrr_persist_state = _diagnose_hrr_persist(
            hrr_store_path, hrr_dim, project_root=project_root,
        )
    # #1359: memory-block injection state. Resolved from `project_root`
    # so a project-local `.aelfrice.toml` is honoured, and unconditional
    # (unlike the HRR block) because there is no probe to gate on and the
    # off state is exactly what needs reporting.
    report.memory_block_enabled = _diagnose_memory_block(project_root)
    return report


def _diagnose_memory_block(project_root: Path | None) -> bool | None:
    """Resolve the #1359 memory-block switch, or None if unresolvable.

    Read from `aelfrice.hook_audit`, not `aelfrice.hook`, which defines
    nothing of its own here. Importing `aelfrice.hook` from doctor closed
    an import cycle, `hook -> cli -> doctor -> hook` (#1631); check with
    `scripts/import_cycles.py --assert-acyclic aelfrice.hook`.

    Scope caveat: the env half resolves from *doctor's* process. A user
    who sets `AELFRICE_MEMORY_BLOCK` only in settings.json's `env` block
    gives the hook a value this shell never sees, so doctor reports the
    TOML answer. The TOML half is exact — it is read from
    `project_root`, the same way the hook reads it.
    """
    try:
        from aelfrice.hook_audit import memory_block_enabled  # noqa: PLC0415

        return memory_block_enabled(start=project_root)
    except Exception:
        return None


def _diagnose_hrr_persist(
    store_path: str,
    dim: int,
    *,
    project_root: Path | None = None,
) -> dict[str, object]:
    """Return the HRR persist-state dict for the given store path (#696).

    Constructs a transient ``HRRStructIndexCache`` against an in-memory
    store (no build, no I/O except the persist-dir size check) and calls
    ``resolve_persist_state()``. Merges ``last_build_seconds`` from the
    module-level slot.

    Imported lazily to avoid importing numpy at doctor import time.
    """
    try:
        from aelfrice.hrr_index import (  # noqa: PLC0415
            HRRStructIndexCache,
            last_build_seconds as _last_build_seconds,
        )
        from aelfrice.retrieval import is_hrr_persist_enabled  # noqa: PLC0415
        from aelfrice.store import MemoryStore as _MemoryStore  # noqa: PLC0415
        _store = _MemoryStore(":memory:")
        try:
            cache = HRRStructIndexCache(
                store=_store,
                dim=dim,
                store_path=store_path,
                persist_enabled=is_hrr_persist_enabled(start=project_root),
            )
            state: dict[str, object] = dict(cache.resolve_persist_state())
            state["last_build_seconds"] = _last_build_seconds()
        finally:
            _store.close()
    except Exception:  # noqa: BLE001 — doctor never crashes on this
        state = {
            "enabled": False,
            "dir": None,
            "on_disk_bytes": 0,
            "reason": "error",
            "last_build_seconds": None,
        }
    return state


def _telemetry_store(
    store_path: str | None, project_root: Path | None,
) -> Path | None:
    """Return the store whose folder holds the hooks' telemetry (#2055).

    With `project_root`, that is the store `db_path()` resolves from there,
    where a hook fired in that project writes; a relative `AELFRICE_DB`
    is taken from `project_root`, the folder that hook runs in. Without
    it, `store_path`, else the store resolved from the cwd. None for an
    in-memory store, which has no folder, and when the store cannot be
    resolved.
    """
    if project_root is None and store_path is not None:
        store = Path(store_path)
    else:
        try:
            from aelfrice.db_paths import db_path  # noqa: PLC0415

            store = db_path(project_root)
        except Exception:  # noqa: BLE001 - fail-soft section
            return None
    if str(store) == ":memory:":
        return None
    if project_root is not None and not store.is_absolute():
        store = project_root / store
    return store


def _tail_log(path: Path, n: int) -> tuple[str, ...]:
    """Return the trailing `n` non-empty lines of `path` (empty if missing).

    Read errors swallow to empty -- doctor is diagnostic, not authoritative.
    """
    try:
        if not path.exists():
            return ()
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ()
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    return tuple(lines[-n:])


def _scan_orphan_slash_commands(
    slash_dir: Path, known: frozenset[str],
) -> list[str]:
    """Return slash-command basenames whose CLI subcommand is missing.

    Checks every `.md` file directly under `slash_dir` against `known`;
    there is no special-casing for any filename prefix (no bundled
    slash-command file uses an `aelf-*` naming pattern today). Returns
    sorted basenames so the CLI report is stable.
    """
    if not slash_dir.is_dir():
        return []
    orphans: list[str] = []
    for md in sorted(slash_dir.glob("*.md")):
        sub = md.stem  # `ingest-transcript.md` -> `ingest-transcript`
        if sub in known:
            continue
        orphans.append(sub)
    return orphans


def _check_runtime_deps() -> list[str]:
    """Return the names of declared runtime deps that are not importable.

    Reads the installed package metadata for 'aelfrice' via
    importlib.metadata, parses each PEP 508 requirement to extract the
    top-level distribution name, converts it to an import name (hyphens
    to underscores), and tries importing it. Returns sorted list of
    missing import names.

    Swallows all errors so doctor never crashes on unusual envs.
    """
    try:
        reqs = importlib.metadata.requires("aelfrice") or []
    except importlib.metadata.PackageNotFoundError:
        return []
    missing: list[str] = []
    # Only check unconditional (non-extra) deps.
    _extra_re = re.compile(r'extra\s*==', re.IGNORECASE)
    for req_str in reqs:
        # Skip extras / optional deps (lines with '; extra ==' marker).
        if _extra_re.search(req_str):
            continue
        # Extract the distribution name: first token before any version
        # specifier or environment marker.
        dist_name = re.split(r'[\s;>=<!(\[]', req_str)[0].strip()
        if not dist_name:
            continue
        # Normalise dist name to import name: hyphens -> underscores.
        import_name = dist_name.replace("-", "_")
        try:
            importlib.import_module(import_name)
        except ImportError:
            missing.append(dist_name)
    return sorted(missing)


def _scan_settings(path: Path) -> list[CommandFinding]:
    """Yield findings for every hook command + the statusline in `path`."""
    try:
        data = _load_settings_json(path)
    except (ValueError, OSError):
        return [CommandFinding(
            settings_path=path, location="<root>", command="",
            program="", status="broken",
            detail="settings.json could not be parsed",
        )]
    findings: list[CommandFinding] = []
    findings.extend(_scan_hooks(path, data))
    findings.extend(_scan_statusline(path, data))
    return findings


def _scan_hooks(
    path: Path, data: dict[str, object]
) -> list[CommandFinding]:
    out: list[CommandFinding] = []
    hooks_obj = data.get(_HOOKS_KEY)
    if not isinstance(hooks_obj, dict):
        return out
    hooks_dict = cast(dict[str, object], hooks_obj)
    for event_name, event_list in hooks_dict.items():
        if not isinstance(event_list, list):
            continue
        for i, entry in enumerate(cast(list[object], event_list)):
            if not isinstance(entry, dict):
                continue
            entry_dict = cast(dict[str, object], entry)
            inner = entry_dict.get(_INNER_HOOKS_KEY)
            if not isinstance(inner, list):
                continue
            for j, hook in enumerate(cast(list[object], inner)):
                if not isinstance(hook, dict):
                    continue
                hook_dict = cast(dict[str, object], hook)
                if hook_dict.get(_TYPE_KEY) != _HOOK_TYPE_COMMAND:
                    continue
                cmd = hook_dict.get(_COMMAND_KEY)
                if not isinstance(cmd, str):
                    continue
                location = (
                    f"hooks.{event_name}[{i}].hooks[{j}]"
                )
                out.append(_inspect_command(path, location, cmd))
    return out


def _scan_statusline(
    path: Path, data: dict[str, object]
) -> list[CommandFinding]:
    sl = data.get(_STATUSLINE_KEY)
    if not isinstance(sl, dict):
        return []
    sl_dict = cast(dict[str, object], sl)
    cmd = sl_dict.get(_COMMAND_KEY)
    if not isinstance(cmd, str):
        return []
    return [_inspect_command(path, _STATUSLINE_KEY, cmd)]


_ENV_ASSIGN_RE: Final[re.Pattern[str]] = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*="
)


def _expand_shell_token(token: str) -> str:
    """Expand leading ``~`` and ``$VAR`` / ``${VAR}`` in a command token."""
    return os.path.expandvars(os.path.expanduser(token))


def _scan_hook_entries(path: Path) -> list[tuple[str, str | None, str]]:
    """Return ``(event, matcher, command)`` tuples from ``hooks`` in `path`."""
    try:
        data = _load_settings_json(path)
    except (ValueError, OSError):
        return []
    hooks_obj = data.get(_HOOKS_KEY)
    if not isinstance(hooks_obj, dict):
        return []
    out: list[tuple[str, str | None, str]] = []
    for event_name, event_list in cast(dict[str, object], hooks_obj).items():
        if not isinstance(event_list, list):
            continue
        for entry in cast(list[object], event_list):
            if not isinstance(entry, dict):
                continue
            entry_dict = cast(dict[str, object], entry)
            raw_matcher = entry_dict.get("matcher")
            matcher = raw_matcher if isinstance(raw_matcher, str) else None
            inner = entry_dict.get(_INNER_HOOKS_KEY)
            if not isinstance(inner, list):
                continue
            for hook in cast(list[object], inner):
                if not isinstance(hook, dict):
                    continue
                hook_dict = cast(dict[str, object], hook)
                if hook_dict.get(_TYPE_KEY) != _HOOK_TYPE_COMMAND:
                    continue
                cmd = hook_dict.get(_COMMAND_KEY)
                if isinstance(cmd, str):
                    out.append((str(event_name), matcher, cmd))
    return out


def _is_aelf_finding(finding: CommandFinding) -> bool:
    """True iff `finding` is an aelfrice hook/settings defect (#1914)."""
    if finding.location == "<root>":
        return True
    keys = launcher.command_program_keys(finding.command)
    if any(k == "aelf" or k.startswith(_AELF_HOOK_BASENAME_PREFIX) for k in keys):
        return True
    if finding.program:
        prog_keys = launcher.command_program_keys(finding.program)
        if any(
            k == "aelf" or k.startswith(_AELF_HOOK_BASENAME_PREFIX)
            for k in prog_keys
        ):
            return True
    return False


@dataclass(frozen=True)
class _CommandRef:
    settings_path: Path
    location: str
    command: str
    silent: bool

    def finding(
        self, program: str, status: Literal["ok", "broken", "skipped"], detail: str = "",
    ) -> CommandFinding:
        return CommandFinding(
            settings_path=self.settings_path,
            location=self.location,
            command=self.command,
            program=program,
            status=status,
            detail=detail,
            silent_failure=self.silent,
        )


def _extract_interpreter_script_target(tokens: list[str]) -> str | None:
    """Return the first script path argument after a script interpreter, if any."""
    for tok in tokens:
        if tok.startswith("-"):
            continue
        expanded_tok = _expand_shell_token(tok)
        if ("/" in expanded_tok or "\\" in expanded_tok) and not _is_shell_meta_token(expanded_tok):
            return expanded_tok
        if _is_shell_meta_token(tok):
            return None
        return None
    return None


def _inspect_program_target(
    ref: _CommandRef,
    raw_program: str,
    stripped: str,
    is_first_token: bool,
) -> CommandFinding:
    program = _expand_shell_token(raw_program)
    # #1412: a Windows absolute path contains no forward slash, so it fell
    # through to the bare-name branch below and was reported as "not on
    # $PATH" however correctly it was installed.
    if "/" in program or "\\" in program:
        # #1482: `_resolve_script` writes the resolved path unquoted, so a
        # space anywhere in it splits the command and `program` is a
        # fragment — `/home/first last/.venv/bin/aelf-hook` checks as
        # `/home/first`, which does not exist.
        if is_first_token and program == raw_program and launcher.is_unquoted_spaced_command(stripped):
            return ref.finding(
                program,
                "broken",
                "unquoted path contains spaces (shell will split it); re-run `aelf setup` to quote it",
            )
        if is_first_token and program == raw_program:
            # #1812: inside `aelf setup`'s uv migration prediction, a program
            # the install would write counts as present (`_setup.
            # predicted_program_at`), so the prune keeps what the install keeps.
            resolved = launcher.existing_program_path(
                stripped, present=_setup.predicted_program_at,
            )
            target = program if resolved is None else str(resolved)
        else:
            target = program
        finding = _check_path(ref.settings_path, ref.location, ref.command, target)
        return _with_silent_failure(finding) if ref.silent else finding
    # Bare name -- $PATH lookup. Explicit `path=` (see launcher) keeps the
    # win32 current-directory search out of a diagnostic.
    resolved = launcher.which_on_path(
        program, installed_in=_setup.predicted_install_folder(program),
    )
    if resolved is None:
        return ref.finding(program, "broken", f"{program!r} not on $PATH")
    return ref.finding(program, "ok")


def _inspect_command(
    settings_path: Path, location: str, command: str
) -> CommandFinding:
    """Categorise a single command string."""
    stripped = command.strip()
    ref = _CommandRef(
        settings_path=settings_path,
        location=location,
        command=command,
        silent=_SILENT_FAILURE_MARKER in stripped,
    )
    if not stripped:
        return ref.finding("", "broken", "empty command string")
    # #1412: NOT `shlex.split`. Its POSIX mode treats a backslash as an
    # escape, so `C:\Scripts\aelf-hook.exe` tokenises to
    # `C:Scriptsaelf-hook.exe` -- a path that does not exist.
    try:
        tokens = launcher.command_tokens(stripped)
    except ValueError:
        return ref.finding("", "broken", "command is not parseable as shell tokens")
    idx = 0
    while idx < len(tokens) and _ENV_ASSIGN_RE.match(tokens[idx]):
        idx += 1
    if idx >= len(tokens):
        return ref.finding("", "broken", "no program token")
    raw_program = tokens[idx]
    interpreter_basename = Path(_expand_shell_token(raw_program)).name
    if interpreter_basename in _SCRIPT_INTERPRETERS:
        # `bash /abs/path.sh 2>/dev/null || true` -- check the script
        # path even when shell metas appear later (issue #113).
        script_target = _extract_interpreter_script_target(tokens[idx + 1:])
        if script_target is not None:
            finding = _check_path(settings_path, location, command, script_target)
            return _with_silent_failure(finding) if ref.silent else finding
    if any(tok in stripped for tok in _SHELL_INDICATORS):
        return ref.finding(
            "", "skipped", "contains shell metacharacters; not statically checked",
        )
    return _inspect_program_target(ref, raw_program, stripped, idx == 0)


def _is_shell_meta_token(tok: str) -> bool:
    return tok in {"|", "||", "&&", ";", "&", "`"}


def _with_silent_failure(f: CommandFinding) -> CommandFinding:
    """Return a copy of `f` with silent_failure=True (frozen dataclass)."""
    return CommandFinding(
        settings_path=f.settings_path, location=f.location,
        command=f.command, program=f.program, status=f.status,
        detail=f.detail, silent_failure=True,
    )


def _check_path(
    settings_path: Path, location: str, command: str, program: str
) -> CommandFinding:
    """Existence + executable-bit check for a path-shaped program token.

    A program `aelf setup` predicts a pending uv migration installs counts
    as an executable file (`_setup.predicted_program_at`, #1812).
    """
    prog_path = Path(program)
    if _setup.predicted_program_at(prog_path):
        return CommandFinding(
            settings_path=settings_path, location=location,
            command=command, program=program, status="ok",
        )
    try:
        is_file = prog_path.is_file()
        executable = is_file and os.access(prog_path, os.X_OK)
        exists = is_file or prog_path.exists()
    except OSError:
        # e.g. ENAMETOOLONG for a >255-byte path component (#1957).
        executable = False
        exists = False
    if executable:
        return CommandFinding(
            settings_path=settings_path, location=location,
            command=command, program=program, status="ok",
        )
    return CommandFinding(
        settings_path=settings_path, location=location,
        command=command, program=program, status="broken",
        detail=(
            "path does not exist"
            if not exists
            else "exists but is not executable"
        ),
    )


# ---------------------------------------------------------------------------
# Prune dead `aelf-*` hook entries from settings.json (#781).
# ---------------------------------------------------------------------------

# Basename prefix that marks an entry as one this package installed.
# Custom hooks (user-installed shell scripts, third-party integrations)
# are left strictly alone.
_AELF_HOOK_BASENAME_PREFIX: Final[str] = "aelf-"


@dataclass(frozen=True)
class HookPruneResult:
    """Outcome of `prune_broken_aelf_hooks`.

    `removed_per_event` maps each hook event name (e.g. `"PreToolUse"`)
    to the number of parent entries removed from it. Events with no
    removals are absent.

    `total_removed` is the sum across events — zero when the file is
    already clean.

    `duplicates_per_event` / `total_duplicates_removed` count entries
    dropped by the #1161 duplicate collapse rather than the broken-path
    pass. They are reported separately because the two repairs answer
    different questions: a pruned entry pointed at a vanished venv, a
    collapsed one was a redundant copy that resolved perfectly well and
    was silently doubling the hook's per-event cost.
    """

    settings_path: Path
    removed_per_event: dict[str, int]
    total_removed: int
    duplicates_per_event: dict[str, int] = field(
        default_factory=lambda: cast(dict[str, int], {})
    )
    total_duplicates_removed: int = 0


def _entry_duplicate_key(entry: object) -> tuple[str | None, str] | None:
    """Dedupe key for an `aelf-*` hook entry, or None if not ours.

    The key is `(matcher, "\\x00"-joined sorted aelf-* basenames)`. Two
    entries under the same event with the same key are the same logical
    hook installed twice, even if their absolute paths differ (a venv
    move changes the path, not the basename).

    Returns None when the entry contains no `aelf-*` inner command, which
    is what keeps this from ever touching a user's own hooks — the
    duplicate collapse must be blind to `conversation-logger.sh` and
    friends even if the user has genuinely listed one twice. Non-aelf
    inner commands are excluded from the key rather than making the whole
    entry ineligible, so a combined entry is keyed on its aelf content
    alone but still cannot collide with a differently-composed one.
    """
    if not isinstance(entry, dict):
        return None
    entry_dict = cast(dict[str, object], entry)
    inner = entry_dict.get(_INNER_HOOKS_KEY)
    if not isinstance(inner, list):
        return None
    basenames: list[str] = []
    for hook in cast(list[object], inner):
        if not isinstance(hook, dict):
            continue
        hook_dict = cast(dict[str, object], hook)
        if hook_dict.get(_TYPE_KEY) != _HOOK_TYPE_COMMAND:
            continue
        cmd = hook_dict.get(_COMMAND_KEY)
        if not isinstance(cmd, str):
            continue
        stripped = cmd.strip()
        if not stripped:
            continue
        # #1412: same key derivation as setup/host_codex ownership. A
        # Windows launcher used to key on the entire command string, so two
        # installs of the same hook never collided and the duplicate
        # collapse silently did nothing. #1482: a POSIX install path
        # containing a space keyed on the fragment before the space, which
        # is not `aelf-*`, so the same collapse did nothing there either —
        # and worse, two *different* hooks in one event shared that
        # fragment. The candidate that carries our prefix is the key; a
        # command with none is still excluded, so a foreign entry cannot
        # be grouped with ours.
        base = next(
            (
                key
                for key in launcher.command_program_keys(stripped)
                if key.startswith(_AELF_HOOK_BASENAME_PREFIX)
            ),
            None,
        )
        if base is not None:
            basenames.append(base)
    if not basenames:
        return None
    matcher = entry_dict.get("matcher")
    matcher_key = matcher if isinstance(matcher, str) else None
    return (matcher_key, "\x00".join(sorted(basenames)))


@dataclass(frozen=True)
class DuplicateHookEntry:
    """One `(event, matcher, basename)` installed more than once."""

    settings_path: Path
    event: str
    matcher: str | None
    basenames: str
    count: int

    def describe(self) -> str:
        shown = self.basenames.replace("\x00", "+")
        where = f"{self.event}" if self.matcher is None else (
            f"{self.event}[matcher={self.matcher}]"
        )
        return f"{where} {shown} ×{self.count}"


def find_duplicate_hook_entries(
    settings_path: Path,
) -> list[DuplicateHookEntry]:
    """Report `aelf-*` hook entries installed more than once per event.

    #1161: nothing detected this. `_install_or_replace_entry` returned on
    the first `(matcher, basename)` match — so once a settings.json held
    two entries for one logical hook, `aelf setup` reported "already
    installed" forever and `--prune` (which only removes entries whose
    program path is *broken*) had no reason to look. The duplicated
    entries were byte-identical and resolved fine, so every check passed
    while every aelfrice hook ran twice per event. Confirmed in the field
    on the maintainer's machine across all ten default-on hooks.

    Read-only. `prune_broken_aelf_hooks` performs the repair.
    """
    if not settings_path.exists():
        return []
    try:
        data = _load_settings_json(settings_path)
    except (ValueError, OSError):
        return []
    hooks_obj = data.get(_HOOKS_KEY)
    if not isinstance(hooks_obj, dict):
        return []
    hooks_dict = cast(dict[str, object], hooks_obj)
    dupes: list[DuplicateHookEntry] = []
    for event_name, event_list in hooks_dict.items():
        if not isinstance(event_list, list):
            continue
        counts: dict[tuple[str | None, str], int] = {}
        for entry in cast(list[object], event_list):
            key = _entry_duplicate_key(entry)
            if key is None:
                continue
            counts[key] = counts.get(key, 0) + 1
        for (matcher, basenames), count in counts.items():
            if count > 1:
                dupes.append(DuplicateHookEntry(
                    settings_path=settings_path,
                    event=event_name,
                    matcher=matcher,
                    basenames=basenames,
                    count=count,
                ))
    return dupes


@dataclass(frozen=True)
class CrossScopeLoggerEntry:
    """One transcript-logger event wired in both settings files (#1956)."""

    event: str
    user_path: Path
    project_path: Path


def _commands_by_event(settings_path: Path, basename: str) -> dict[str, set[str]]:
    """Map each hook event in `settings_path` to its `basename` commands.

    Commands are kept as written, so two spellings of one path count as
    two handlers, as they would to the host.
    """
    try:
        data = _load_settings_json(settings_path)
    except (ValueError, OSError):
        return {}
    hooks_obj = data.get(_HOOKS_KEY)
    if not isinstance(hooks_obj, dict):
        return {}
    found: dict[str, set[str]] = {}
    for event_name, event_list in cast(dict[str, object], hooks_obj).items():
        if not isinstance(event_list, list):
            continue
        for entry in cast(list[object], event_list):
            if not isinstance(entry, dict):
                continue
            inner = cast(dict[str, object], entry).get(_INNER_HOOKS_KEY)
            if not isinstance(inner, list):
                continue
            for hook in cast(list[object], inner):
                if not isinstance(hook, dict):
                    continue
                hook_dict = cast(dict[str, object], hook)
                cmd = hook_dict.get(_COMMAND_KEY)
                if hook_dict.get(_TYPE_KEY) != _HOOK_TYPE_COMMAND:
                    continue
                if not isinstance(cmd, str) or not cmd.strip():
                    continue
                if _command_runs(cmd.strip(), basename):
                    found.setdefault(event_name, set()).add(cmd)
    return found


def _command_runs(command: str, basename: str) -> bool:
    """True when `command` runs `basename`, directly or through a wrapper.

    `command_program_keys` reads only the program, so it misses a logger
    path passed to `python3` or `bash` (#1967 review); any token whose
    basename matches counts too.
    """
    if basename in launcher.command_program_keys(command):
        return True
    return any(
        launcher.launcher_key(tok) == basename
        for tok in launcher.command_tokens(command)
    )


def find_cross_scope_logger_entries(
    user_path: Path, project_path: Path,
) -> list[CrossScopeLoggerEntry]:
    """Report transcript-logger events wired in both settings files.

    #1956: the host runs matching hooks in parallel, and runs a handler
    once only when the same handler appears in several settings files.
    Setup writes an absolute logger path per scope, so a user-scope and a
    project-scope install are two handlers, and each turn is logged by
    both. `find_duplicate_hook_entries` counts per file and misses this.

    An event is reported when both files wire the logger on it and the two
    files hold more than one distinct logger command between them. Both
    files holding the same command is one handler, so it is not reported.

    Read-only. Quiet when either file is missing, or when both names
    resolve to one file, as they do for a doctor run from the home folder.
    """
    if not user_path.exists() or not project_path.exists():
        return []
    try:
        if os.path.samefile(user_path, project_path):
            return []
    except OSError:
        return []
    name = _setup.TRANSCRIPT_LOGGER_SCRIPT_NAME
    user_cmds = _commands_by_event(user_path, name)
    project_cmds = _commands_by_event(project_path, name)
    return [
        CrossScopeLoggerEntry(
            event=event, user_path=user_path, project_path=project_path,
        )
        for event in sorted(user_cmds.keys() & project_cmds.keys())
        if len(user_cmds[event] | project_cmds[event]) > 1
    ]


def prune_broken_aelf_hooks(
    settings_path: Path, *, dry_run: bool = False,
) -> HookPruneResult:
    """Drop hook entries whose `aelf-*` program no longer resolves.

    Walks every `hooks.<event>[i].hooks[j]` command in `settings_path`.
    An entry is removed when ALL of:

    * its inner command's program has a basename starting with `aelf-`
      (so `aelf-hook`, `aelf-stop-hook`, etc. are in scope; bare shell
      scripts, `bash`, custom integrations are not) — under any reading
      of a path an unquoted space split, since #1482;
    * `_inspect_command` classifies it `status="broken"` (the program
      path / `$PATH` lookup fails).

    Custom shell hooks (`gh-pii-guard.sh`, `conversation-logger.sh`,
    etc.) and statuslines are never touched. Skipped (shell-meta)
    commands are not pruned — the predicate is conservative.

    When `dry_run=True`, the file is not rewritten; the result still
    reports what *would* have been removed. Missing files return a
    zero-removal result.
    """
    if not settings_path.exists():
        return HookPruneResult(
            settings_path=settings_path, removed_per_event={}, total_removed=0,
        )
    try:
        # #1161: transaction-aware, so a prune running inside
        # `aelf setup`'s settings transaction mutates the same buffered
        # document instead of writing around it.
        data = read_settings(settings_path)
    except (ValueError, OSError):
        return HookPruneResult(
            settings_path=settings_path, removed_per_event={}, total_removed=0,
        )
    hooks_obj = data.get(_HOOKS_KEY)
    if not isinstance(hooks_obj, dict):
        return HookPruneResult(
            settings_path=settings_path, removed_per_event={}, total_removed=0,
        )
    hooks_dict = cast(dict[str, object], hooks_obj)
    removed_per_event: dict[str, int] = {}
    duplicates_per_event: dict[str, int] = {}
    for event_name, event_list in list(hooks_dict.items()):
        if not isinstance(event_list, list):
            continue
        entries = cast(list[object], event_list)
        kept: list[object] = []
        n_removed = 0
        for entry in entries:
            if _entry_is_broken_aelf_hook(settings_path, entry):
                n_removed += 1
                continue
            kept.append(entry)
        # #1161: collapse `aelf-*` entries installed more than once for
        # the same (matcher, basenames). Runs after the broken-path pass
        # so a broken duplicate is removed as broken and the surviving
        # copy is the one kept. First occurrence wins, preserving the
        # user's relative hook ordering within the event.
        seen: set[tuple[str | None, str]] = set()
        deduped: list[object] = []
        n_duplicates = 0
        for entry in kept:
            key = _entry_duplicate_key(entry)
            if key is not None:
                if key in seen:
                    n_duplicates += 1
                    continue
                seen.add(key)
            deduped.append(entry)
        if n_removed:
            removed_per_event[event_name] = n_removed
        if n_duplicates:
            duplicates_per_event[event_name] = n_duplicates
        if n_removed or n_duplicates:
            event_list[:] = deduped
    total = sum(removed_per_event.values())
    total_duplicates = sum(duplicates_per_event.values())
    if (total or total_duplicates) and not dry_run:
        write_settings(settings_path, data)
    return HookPruneResult(
        settings_path=settings_path,
        removed_per_event=removed_per_event,
        total_removed=total,
        duplicates_per_event=duplicates_per_event,
        total_duplicates_removed=total_duplicates,
    )


def _entry_is_broken_aelf_hook(
    settings_path: Path, entry: object,
) -> bool:
    """True iff `entry` is an `aelf-*`-basename hook whose program is broken.

    The settings entry shape is::

        {"hooks": [{"type": "command", "command": "<cmd>"}, ...]}

    An entry is considered broken when ANY of its inner command hooks
    have an `aelf-*` basename and resolve to `status="broken"`. One
    broken inner command condemns the whole parent entry — Claude
    Code's hook runner spawns each inner command per fire, so leaving
    a half-broken parent in place would still emit ENOENT per call.
    """
    if not isinstance(entry, dict):
        return False
    entry_dict = cast(dict[str, object], entry)
    inner = entry_dict.get(_INNER_HOOKS_KEY)
    if not isinstance(inner, list):
        return False
    for hook in cast(list[object], inner):
        if not isinstance(hook, dict):
            continue
        hook_dict = cast(dict[str, object], hook)
        if hook_dict.get(_TYPE_KEY) != _HOOK_TYPE_COMMAND:
            continue
        cmd = hook_dict.get(_COMMAND_KEY)
        if not isinstance(cmd, str):
            continue
        stripped = cmd.strip()
        if not stripped:
            continue
        # #1412: the predicate that decides whether prune may delete this
        # entry. Under the old derivation a Windows launcher did not read as
        # `aelf-*`, so the entry was skipped -- benign. The damage came from
        # `_inspect_command` above, which then judged it broken. #1482: a
        # spaced POSIX path was skipped for the same reason, so a genuinely
        # broken one could never be pruned. Deletion still needs both
        # halves: an `aelf-*` candidate *and* a broken verdict from
        # `_inspect_command`, whose probe is the platform-neutral
        # `program_exists`.
        if not any(
            key.startswith(_AELF_HOOK_BASENAME_PREFIX)
            for key in launcher.command_program_keys(stripped)
        ):
            continue
        finding = _inspect_command(settings_path, "<prune>", cmd)
        if finding.status == "broken":
            return True
    return False


_HOOK_TYPE_COMMAND: Final[str] = "command"


def _atomic_rewrite_settings(path: Path, data: dict[str, object]) -> None:
    """Atomically replace `path` with the new JSON. Mirrors setup._atomic_write.

    The format matches setup's writer byte-for-byte (indent=2,
    ensure_ascii=False, trailing newline) so a setup→prune→setup round
    trip stays diff-stable.

    #1161: no longer used by the hook prune, which now goes through
    `setup.write_settings` so it can join an open settings transaction
    instead of writing around it. Retained as the unlocked writer for
    any future doctor repair that is genuinely independent of setup's
    transaction; a caller that mutates hooks should prefer
    `setup.write_settings`.
    """
    import os
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(serialized)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _format_stale_slash_commands_section(
    report: DoctorReport, lines: list[str],
) -> None:
    if not report.stale_slash_commands:
        return
    lines.append("")
    lines.append(
        "slash commands installed do not match this build "
        "(edited, or left stale by an upgrade):"
    )
    for sub in report.stale_slash_commands:
        lines.append(f"  - /aelf:{sub}")
    lines.append(
        "fix: re-run `aelf setup` to refresh installed slash commands."
    )


def _format_empty_scopes_report(report: DoctorReport) -> str:
    lines: list[str] = [
        "no settings.json found at user or project scope -- nothing to check",
    ]
    # Still render the telemetry sections if paths are available.
    _format_telemetry_section(report, lines)
    _format_user_prompt_submit_telemetry_section(report, lines)
    # #236: render the missing-dep block too — the install-broken
    # case is exactly when settings.json may be absent.
    _format_missing_runtime_deps_section(report, lines)
    _format_manifest_status_section(report, lines)
    # #696: HRR block is independent of settings.json scan.
    _format_hrr_section(report, lines)
    # #1161: so is the store's migration state, and an install with
    # no settings.json is exactly when the store may be the problem.
    _format_failed_migrations_section(report, lines)
    # #1375, #2050, #2026, #1658, #1650, #1236, #1359, #1622, #1681, #1944, #1652:
    # store- and config-derived sections, independent of settings.json.
    _format_dangling_edges_section(report, lines)
    _format_supersession_section(report, lines)
    _format_edge_declarations_section(report, lines)
    _format_ingest_rule_set_section(report, lines)
    _format_reworded_support_section(report, lines)
    _format_used_memory_capture_section(report, lines)
    _format_memory_block_section(report, lines)
    _format_lock_gaps_section(report, lines)
    _format_user_lock_duplicates_section(report, lines)
    _format_user_lock_share_section(report, lines)
    _format_ignored_home_config_section(report, lines)
    _format_stale_slash_commands_section(report, lines)
    return "\n".join(lines)


def _format_command_findings_sections(
    report: DoctorReport, lines: list[str],
) -> None:
    if report.aelf_broken:
        lines.append("")
        lines.append("broken commands:")
        for f in report.aelf_broken:
            lines.append(f"  - {f.settings_path}:{f.location}")
            lines.append(f"      command:  {f.command}")
            lines.append(f"      program:  {f.program or '(empty)'}")
            lines.append(f"      issue:    {f.detail}")
        lines.append("")
        lines.append(
            "fix: run 'aelf setup' from the project venv to rewrite the "
            "hook command, or edit the affected settings.json by hand."
        )
    if report.third_party_broken:
        lines.append("")
        lines.append("warning: non-aelfrice broken hook command(s) (leaving exit code 0):")
        for f in report.third_party_broken:
            lines.append(f"  - {f.settings_path}:{f.location}")
            lines.append(f"      command:  {f.command}")
            lines.append(f"      program:  {f.program or '(empty)'}")
            lines.append(f"      issue:    {f.detail}")
    if report.silent_failure:
        lines.append("")
        lines.append(
            "silent-failure pattern (`2>/dev/null || true`) hides script "
            "breakage from you:"
        )
        for f in report.silent_failure:
            lines.append(f"  - {f.settings_path}:{f.location}")
            lines.append(f"      command:  {f.command}")
        lines.append(
            "fix: rewrite the hook command to redirect stderr to "
            f"{_hook_failures_log()} (use `>>` not `>`), or remove the "
            "wrapper entirely if the script is meant to surface errors."
        )
    if report.hook_failures_tail:
        lines.append("")
        lines.append(f"recent hook failures ({report.hook_failures_log}):")
        for entry in report.hook_failures_tail:
            lines.append(f"  {entry}")
    if report.orphan_slash_commands:
        lines.append("")
        lines.append(
            "slash commands installed but missing from the active CLI "
            "(running them will print 'invalid choice' errors):"
        )
        for sub in report.orphan_slash_commands:
            lines.append(f"  - /aelf:{sub}  (no `aelf {sub}` subcommand)")
        lines.append(
            "fix: upgrade aelfrice (`aelf upgrade`) so the slash file's "
            "feature is available, or remove the stale slash file."
        )


def _format_tail_sections(report: DoctorReport, lines: list[str]) -> None:
    _format_stale_slash_commands_section(report, lines)
    _format_telemetry_section(report, lines)
    _format_user_prompt_submit_telemetry_section(report, lines)
    _format_missing_runtime_deps_section(report, lines)
    _format_manifest_status_section(report, lines)
    _format_missing_auto_capture_section(report, lines)
    _format_duplicate_hook_entries_section(report, lines)
    _format_cross_scope_logger_section(report, lines)
    _format_legacy_schema_section(report, lines)
    _format_failed_migrations_section(report, lines)
    _format_dangling_edges_section(report, lines)
    _format_supersession_section(report, lines)
    _format_edge_declarations_section(report, lines)
    _format_ingest_rule_set_section(report, lines)
    _format_reworded_support_section(report, lines)
    _format_used_memory_capture_section(report, lines)
    _format_hrr_section(report, lines)
    _format_memory_block_section(report, lines)
    _format_lock_gaps_section(report, lines)
    _format_user_lock_duplicates_section(report, lines)
    _format_user_lock_share_section(report, lines)
    _format_ignored_home_config_section(report, lines)
    _format_mirror_consent_section(report, lines)


def format_report(report: DoctorReport) -> str:
    """Render a DoctorReport as a human-readable string for the CLI."""
    if not report.scopes_scanned:
        return _format_empty_scopes_report(report)
    lines: list[str] = [
        f"scanned {scope}: {path}" for scope, path in report.scopes_scanned
    ]
    lines.append("")
    lines.append(
        f"summary: {report.ok_count} ok, "
        f"{len(report.broken)} broken, {report.skipped_count} skipped"
    )
    _format_command_findings_sections(report, lines)
    _format_tail_sections(report, lines)
    return "\n".join(lines)


def _format_mirror_consent_section(report: DoctorReport, lines: list[str]) -> None:
    """Warn when the mirror hook is installed but never switched on (#1657)."""
    if not report.mirror_consent_missing:
        return
    lines.append("")
    lines.append("warning: the claude-memory mirror hook is installed but the mirror is off")
    lines.append(
        "  consent was never recorded for this project, so memory you write is "
        "not mirrored into aelfrice."
    )
    lines.append(
        "  fix: run `aelf reconcile-claude-memory` from this project, or set "
        "[memory] mirror_claude_memory in .aelfrice.toml to decide either way."
    )


def _format_ignored_home_config_section(
    report: DoctorReport, lines: list[str],
) -> None:
    """Append a warning when `$HOME/.aelfrice.toml` is ignored (#1652).

    Rendered only when there is something to say: most installs have no
    per-user file.
    """
    path = report.ignored_home_config
    if path is None:
        return
    lines.append("")
    lines.append(f"warning: {path} is ignored")
    lines.append(
        "  aelfrice reads only a project .aelfrice.toml (#1582), and this "
        "project has none."
    )
    lines.append(
        "  fix: copy it to the project's root to keep its settings."
    )


# Last-resort default-on manifest rows if `hook_manifest.json` cannot be
# read (#1989). Contains zero default-off rows (such as `aelf-commit-ingest`).
_FALLBACK_DEFAULT_ON_ROWS: Final[tuple[tuple[str, str], ...]] = (
    ("user_prompt_submit_retrieval", "aelf-hook"),
    ("transcript_ingest", "aelf-transcript-logger"),
    ("session_start", "aelf-session-start-hook"),
    ("stop_lock_prompt", "aelf-stop-hook"),
    ("search_tool", "aelf-search-tool-hook"),
    ("search_tool_bash", "aelf-search-tool-hook"),
    ("lock_guard_edit", "aelf-search-tool-hook"),
    ("pre_issue_guard", "aelf-pre-issue-hook"),
    ("claude_memory_mirror", "aelf-claude-memory-mirror"),
    ("agent_context", "aelf-agent-context-hook"),
    ("subagent_stop", "aelf-subagent-stop-hook"),
)

_AUTO_CAPTURE_HOOK_BASENAMES_FALLBACK: Final[tuple[str, ...]] = tuple(
    dict.fromkeys(base for _name, base in _FALLBACK_DEFAULT_ON_ROWS)
)

# Single-source event + matcher spec per manifest row, reading the same
# constants `aelf setup` installs with (#1988).
_MANIFEST_EVENT_MATCHERS: Final[
    dict[str, tuple[tuple[str, ...], str | None]]
] = {
    "user_prompt_submit_retrieval": ((_setup._EVENT_KEY,), None),
    "transcript_ingest": (_setup.TRANSCRIPT_INGEST_EVENTS, None),
    "commit_ingest": (
        (_setup.COMMIT_INGEST_EVENT,),
        _setup.COMMIT_INGEST_MATCHER,
    ),
    "session_start": ((_setup.SESSION_START_EVENT_KEY,), None),
    "stop_lock_prompt": ((_setup.STOP_EVENT_KEY,), None),
    "search_tool": ((_setup.SEARCH_TOOL_EVENT,), _setup.SEARCH_TOOL_MATCHER),
    "search_tool_bash": (
        (_setup.SEARCH_TOOL_EVENT,),
        _setup.SEARCH_TOOL_BASH_MATCHER,
    ),
    "lock_guard_edit": (
        (_setup.LOCK_GUARD_EDIT_EVENT,),
        _setup.LOCK_GUARD_EDIT_MATCHER,
    ),
    "pre_issue_guard": (
        (_setup.PRE_ISSUE_GUARD_EVENT,),
        _setup.PRE_ISSUE_GUARD_MATCHER,
    ),
    "claude_memory_mirror": (
        (_setup.CLAUDE_MEMORY_MIRROR_EVENT,),
        _setup.CLAUDE_MEMORY_MIRROR_MATCHER,
    ),
    "agent_context": (
        (_setup.AGENT_CONTEXT_EVENT,),
        _setup.AGENT_CONTEXT_MATCHER,
    ),
    "subagent_stop": (
        (_setup.SUBAGENT_STOP_EVENT,),
        None,
    ),
}


def _read_opt_outs_safe() -> tuple[frozenset[str], str | None]:
    """Return ``(opted_out_names, error_text)`` without discarding manifest."""
    try:
        from aelfrice.auto_install import read_opt_outs  # noqa: PLC0415

        return frozenset(read_opt_outs()), None
    except Exception as exc:  # noqa: BLE001 — doctor must never fail to report
        return frozenset(), f"{type(exc).__name__}: {exc}"


def _active_manifest_rows() -> (
    tuple[list[tuple[str, str]], str | None, str | None, bool]
):
    """Return ``(active_rows, manifest_error, opt_outs_error, used_fallback)``."""
    opted_out, opt_outs_err = _read_opt_outs_safe()
    try:
        from aelfrice.auto_install import load_manifest  # noqa: PLC0415

        manifest = load_manifest()
    except Exception as exc:  # noqa: BLE001 — fail soft with announced fallback
        active = [
            (name, base)
            for name, base in _FALLBACK_DEFAULT_ON_ROWS
            if name not in opted_out
        ]
        return active, f"{type(exc).__name__}: {exc}", opt_outs_err, True
    active = [
        (hook.name, hook.basename)
        for hook in manifest.hooks
        if hook.default_on and hook.name not in opted_out
    ]
    return active, None, opt_outs_err, False


def _default_on_hook_basenames() -> tuple[str, ...]:
    """Basenames of every default-on manifest hook the user has not opted out of."""
    active_rows, _, _, _ = _active_manifest_rows()
    return tuple(dict.fromkeys(base for _name, base in active_rows))


def _check_auto_capture_hooks(
    findings: list[CommandFinding],
) -> list[str]:
    """Return basenames of default-on manifest hooks absent from all scopes."""
    missing: list[str] = []
    for basename in _default_on_hook_basenames():
        if not any(basename in f.command for f in findings):
            missing.append(basename)
    return missing


def _check_auto_capture_hooks_detailed(
    findings: list[CommandFinding],
    hook_entries: list[tuple[str, str | None, str]],
) -> tuple[list[str], list[str], str | None, str | None, bool]:
    """Per-row event/matcher presence check with separated manifest/opt-out errors."""
    active_rows, manifest_err, opt_outs_err, used_fallback = _active_manifest_rows()
    missing, superseded = _eval_manifest_rows(active_rows, findings, hook_entries)
    return missing, superseded, manifest_err, opt_outs_err, used_fallback


def _eval_manifest_rows(
    active_rows: list[tuple[str, str]],
    findings: list[CommandFinding],
    hook_entries: list[tuple[str, str | None, str]],
) -> tuple[list[str], list[str]]:
    """Evaluate active manifest rows by event and matcher (#1988)."""
    from collections import Counter  # noqa: PLC0415

    basename_counts = Counter(base for _name, base in active_rows)
    missing: list[str] = []
    superseded: list[str] = []
    for name, basename in active_rows:
        shared = basename_counts[basename] > 1
        label = f"{name} ({basename})" if shared else basename
        spec = _MANIFEST_EVENT_MATCHERS.get(name)
        if spec is None or not hook_entries:
            if not any(basename in f.command for f in findings):
                missing.append(label)
            continue
        expected_events, expected_matcher = spec
        matched = any(
            event in expected_events
            and basename in cmd
            and (
                expected_matcher is None
                or matcher == expected_matcher
            )
            for event, matcher, cmd in hook_entries
        )
        if matched:
            continue
        missing.append(label)
        if name == "search_tool" and any(
            event in expected_events
            and basename in cmd
            and matcher in _setup.SUPERSEDED_SEARCH_TOOL_MATCHERS
            for event, matcher, cmd in hook_entries
        ):
            superseded.append(label)
    return missing, superseded


def _format_manifest_status_section(
    report: DoctorReport, lines: list[str],
) -> None:
    """Announce manifest or opt-out read failures in `format_report()` (#1989)."""
    if report.manifest_error:
        lines.append("")
        lines.append(
            f"warning: bundled hook manifest could not be read ({report.manifest_error}); "
            "auto-install and `aelf setup` also depend on this file."
        )
        if report.used_manifest_fallback:
            lines.append(
                "note: missing-hook check used the built-in default-on fallback list."
            )
    if report.opt_outs_error:
        lines.append("")
        lines.append(
            f"warning: hook opt-outs file could not be read ({report.opt_outs_error}); "
            "checked all default-on manifest hooks without opt-out filtering."
        )


def _format_missing_auto_capture_section(
    report: DoctorReport, lines: list[str],
) -> None:
    """Append the v2.1 auto-capture nag block (#557) to `lines`.

    Quiet when no settings.json was scanned (the install-broken case
    is already covered by the no-scopes-scanned message at line 1 of
    format_report) or when every default-on hook is present.
    """
    if not report.scopes_scanned:
        return
    if not report.missing_auto_capture_hooks:
        return
    lines.append("")
    lines.append(
        "default-on hooks not installed (#529, #1161). missing: "
        + ", ".join(report.missing_auto_capture_hooks)
    )
    if report.superseded_auto_capture_hooks:
        lines.append(
            "note: superseded PreToolUse matcher detected for "
            + ", ".join(report.superseded_auto_capture_hooks)
            + " — re-run `aelf setup` to upgrade it."
        )
    lines.append(
        "fix: re-run 'aelf setup' to wire every default-on hook. to opt "
        "out per-hook, use the matching `aelf setup --no-*` flag (an "
        "opted-out hook is not reported here)."
    )


def _format_duplicate_hook_entries_section(
    report: DoctorReport, lines: list[str],
) -> None:
    """Append the #1161 duplicate-hook block to `lines`.

    Quiet when nothing is duplicated. Worth a loud line when it is: a
    duplicate resolves fine and breaks nothing, so the only symptom is
    that every aelfrice hook runs N times per event and the user's
    prompts get slower with no explanation.
    """
    if not report.duplicate_hook_entries:
        return
    lines.append("")
    total_extra = sum(d.count - 1 for d in report.duplicate_hook_entries)
    lines.append(
        f"duplicate aelf-* hook entries: {total_extra} redundant "
        f"entr{'y' if total_extra == 1 else 'ies'} (#1161). each copy "
        f"fires per event, so this is pure added latency:"
    )
    for dupe in sorted(
        report.duplicate_hook_entries,
        key=lambda d: (str(d.settings_path), d.event, d.basenames),
    ):
        lines.append(f"  {dupe.describe()}  [{dupe.settings_path}]")
    lines.append("fix: run 'aelf doctor hooks --fix' to collapse them.")


def _format_cross_scope_logger_section(
    report: DoctorReport, lines: list[str],
) -> None:
    """Append the #1956 cross-scope logger block to `lines`.

    Quiet when no event is wired in both settings files.
    """
    entries = report.cross_scope_logger_entries
    if not entries:
        return
    first = entries[0]
    lines.append("")
    lines.append(
        f"{_setup.TRANSCRIPT_LOGGER_SCRIPT_NAME} is wired in both the user "
        "and the project settings file (#1956), so both copies run on "
        "every event: " + ", ".join(e.event for e in entries)
    )
    lines.append(f"  user:    {first.user_path}")
    lines.append(f"  project: {first.project_path}")
    lines.append(
        f"fix: remove the {_setup.TRANSCRIPT_LOGGER_SCRIPT_NAME} entries "
        "from one of the two files."
    )


def _read_failed_store_migrations(store_path: str) -> dict[str, str]:
    """Return `{migration_name: error_repr}` for `store_path`, or `{}`.

    #1161. Reads the `migration_failed:*` rows written by
    `MemoryStore._run_guarded_migration` with a plain read-only sqlite
    connection rather than by constructing a `MemoryStore`. Opening a
    store *runs* its pending one-shot migrations, which would make a
    read-only diagnostic mutate the DB and pay the migration cost, and
    would race any concurrent writer for the write lock.

    Fail-soft: a missing file, a missing `schema_meta` table (pre-v1.3
    store), or any sqlite error yields `{}`. Reporting nothing is the
    correct degradation for a diagnostic.
    """
    if store_path == ":memory:" or not Path(store_path).exists():
        return {}
    from aelfrice.store import SCHEMA_META_MIGRATION_FAILED_PREFIX, read_only_uri

    prefix = SCHEMA_META_MIGRATION_FAILED_PREFIX
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(read_only_uri(store_path), uri=True)
        rows = conn.execute(
            "SELECT key, value FROM schema_meta WHERE key LIKE ? "
            "ORDER BY key ASC",
            (f"{prefix}%",),
        ).fetchall()
    except sqlite3.Error:
        return {}
    finally:
        if conn is not None:
            conn.close()
    return {str(k)[len(prefix):]: str(v) for k, v in rows}


def _debug_log(message: str, *args: object) -> None:
    """Emit a debug diagnostic without importing `logging` on the hot path."""
    import logging  # noqa: PLC0415

    try:
        logging.getLogger(__name__).debug(message, *args)
    except (OSError, ValueError):
        return


def _check_legacy_schema_dbs(
    *,
    projects_dir: Path | None = None,
) -> list[LegacySchemaDB]:
    """Return per-project DBs that are on the pre-v1.x schema (no `origin`).

    Scans `~/.aelfrice/projects/*/memory.db` (or `projects_dir` override).
    A DB is flagged when ALL of the following hold:
      1. The `beliefs` table exists.
      2. No column named `origin` is present.
      3. `SELECT COUNT(*) FROM beliefs` returns > 0.

    Opens each DB read-only (`file:...?mode=ro`) to avoid accidental writes.
    Any DB that raises a connection or query error is silently skipped —
    doctor is diagnostic only.
    """
    from aelfrice.store import read_only_uri  # noqa: PLC0415

    root = projects_dir if projects_dir is not None else _aelfrice_projects_dir()
    if not root.is_dir():
        return []

    results: list[LegacySchemaDB] = []
    now = time.time()

    for db_path in sorted(root.glob("*/memory.db")):
        try:
            uri = read_only_uri(str(db_path))
            con = sqlite3.connect(uri, uri=True)
        except Exception as exc:  # noqa: BLE001 - doctor skips unreadable DBs
            _debug_log("skipping unreadable DB %s: %s", db_path, exc)
            continue
        try:
            cur = con.execute("PRAGMA table_info(beliefs)")
            columns = cur.fetchall()
            if not columns:
                # No beliefs table — skip (uninitialised or unrelated DB).
                continue
            col_names = {row[1] for row in columns}  # row[1] is the column name
            if "origin" in col_names:
                # Modern schema — skip.
                continue
            # Legacy schema. Skip empty DBs — uninteresting.
            (row_count,) = con.execute("SELECT COUNT(*) FROM beliefs").fetchone()
            if row_count == 0:
                continue
            mtime = db_path.stat().st_mtime
            idle_days = int((now - mtime) / 86400)
            results.append(
                LegacySchemaDB(
                    path=db_path,
                    row_count=int(row_count),
                    idle_days=idle_days,
                )
            )
        except Exception as exc:  # noqa: BLE001 - doctor skips unreadable schemas
            _debug_log("skipping legacy schema probe for %s: %s", db_path, exc)
        finally:
            con.close()

    return results


# Default minimum idle period before a per-project DB is treated as
# dormant by `_check_dormant_dbs` (#594). Conservative: a project a
# user touches monthly stays out of the prune list. Override via the
# `idle_days` kwarg on the scanner (CLI: `--idle-days N`).
DORMANT_IDLE_DAYS_DEFAULT: Final[int] = 30


def _check_dormant_dbs(
    *,
    projects_dir: Path | None = None,
    idle_days: int = DORMANT_IDLE_DAYS_DEFAULT,
) -> list[DormantDB]:
    """Return per-project DBs whose mtime is at least `idle_days` days old.

    Scans `~/.aelfrice/projects/*/memory.db` (or `projects_dir`
    override). A DB is flagged when ALL of the following hold:
      1. The memory.db file exists and stat() succeeds.
      2. (now - mtime) / 86400 >= `idle_days`.

    Schema is irrelevant — both legacy and modern DBs can be dormant.
    Empty DBs (zero beliefs, or no `beliefs` table at all) are still
    flagged when dormant; an idle empty DB has zero forward value and
    is the cleanest prune target.

    Opens each DB read-only (`file:...?mode=ro`) for the row-count
    probe; any DB whose row-count probe fails (corrupt, no `beliefs`
    table) is reported with `row_count=0` rather than skipped — the
    file is still a pruneable artefact even when the schema is unreadable.
    """
    from aelfrice.store import read_only_uri  # noqa: PLC0415

    root = projects_dir if projects_dir is not None else _aelfrice_projects_dir()
    if not root.is_dir():
        return []

    results: list[DormantDB] = []
    now = time.time()
    threshold_seconds = idle_days * 86400

    for db_path in sorted(root.glob("*/memory.db")):
        try:
            stat = db_path.stat()
        except OSError:
            continue
        age_seconds = now - stat.st_mtime
        if age_seconds < threshold_seconds:
            continue

        row_count = 0
        try:
            uri = read_only_uri(str(db_path))
            con = sqlite3.connect(uri, uri=True)
        except Exception:  # noqa: BLE001
            con = None
        if con is not None:
            try:
                cur = con.execute("PRAGMA table_info(beliefs)")
                if cur.fetchall():
                    (rc,) = con.execute(
                        "SELECT COUNT(*) FROM beliefs"
                    ).fetchone()
                    row_count = int(rc)
            except Exception as exc:  # noqa: BLE001 - dormant probe defaults row_count to 0
                _debug_log(
                    "row-count probe failed for dormant DB %s: %s", db_path, exc
                )
            finally:
                con.close()

        results.append(
            DormantDB(
                path=db_path,
                row_count=row_count,
                idle_days=int(age_seconds / 86400),
                size_bytes=int(stat.st_size),
            )
        )

    return results


def _auto_migrate_legacy_dbs(
    legacy_dbs: list[LegacySchemaDB],
) -> tuple[list[MigratedDB], list[FailedMigrateDB]]:
    """Run `migrate_in_place` on every detected legacy DB (#593).

    Silent per the operator decision: no per-DB prompt, no banner.
    Successes populate `MigratedDB` rows for the format pass to render
    as one-line summaries. Failures populate `FailedMigrateDB` rows
    that fall back to the residual nag (the original #589 flow).

    Each migration is independent — a failure on DB N doesn't stop
    the pass on DB N+1.
    """
    if not legacy_dbs:
        return [], []

    # Local import keeps the doctor → migrate dep one-way and lets
    # tests stub the migrate path independently.
    from aelfrice.migrate import migrate_in_place

    migrated: list[MigratedDB] = []
    failed: list[FailedMigrateDB] = []
    for entry in legacy_dbs:
        try:
            report = migrate_in_place(entry.path)
        except Exception as exc:  # noqa: BLE001  # silent per #593 contract
            failed.append(
                FailedMigrateDB(path=entry.path, reason=type(exc).__name__)
            )
            continue
        migrated.append(
            MigratedDB(
                path=report.db_path,
                backup_path=report.backup_path,
                row_count=report.counts.inserted_beliefs,
                duration_ms=report.duration_ms,
            )
        )
    return migrated, failed


def _format_failed_migrations_section(
    report: DoctorReport, lines: list[str],
) -> None:
    """Append the incomplete-store-migration block to `lines` (#1161).

    Quiet on a healthy store. When a one-shot migration raised, the
    store still opened (that is the point of the #1161 guard), so this
    block is the only place the operator learns the store is running in
    a degraded shape and what the underlying error was.
    """
    if not report.failed_store_migrations:
        return
    lines.append("")
    lines.append(
        "store migration(s) INCOMPLETE — the store opens and is usable, "
        "but one or more one-shot migrations could not finish:"
    )
    for name, err in sorted(report.failed_store_migrations.items()):
        lines.append(f"  {name}: {err}")
    lines.append(
        "fix: these retry automatically on every open, so upgrading "
        "(`aelf upgrade`) is the first thing to try. If the same "
        "migration keeps failing, report the error above — the store "
        "will keep working in the meantime."
    )


def _format_legacy_schema_section(
    report: DoctorReport, lines: list[str],
) -> None:
    """Append legacy-schema migration outcomes to `lines` (#589, #593).

    Quiet when no legacy DBs were detected this run (parity with #557).
    Otherwise renders:
      * one summary line per successfully auto-migrated DB (`migrated_dbs`),
      * a residual nag block for DBs that auto-migrate could not action
        (`failed_migrate_dbs`).

    The pre-#593 detection-only nag is gone — `aelf doctor` now actions
    the migration in place rather than asking the operator to run a
    follow-up command.
    """
    for entry in report.migrated_dbs:
        lines.append("")
        lines.append(
            f"migrated {entry.path}: {entry.row_count:,} beliefs, "
            f"{entry.duration_ms}ms (backup at {entry.backup_path})"
        )
    if report.failed_migrate_dbs:
        lines.append("")
        lines.append(
            "legacy-schema auto-migrate FAILED for the following DB(s):"
        )
        for entry in report.failed_migrate_dbs:
            lines.append(f"  {entry.path} ({entry.reason})")
        lines.append(
            "fix: investigate manually with "
            "`aelf migrate --from <path> --apply`; the legacy file is "
            "untouched after a failed auto-migrate."
        )


def _format_missing_runtime_deps_section(
    report: DoctorReport, lines: list[str],
) -> None:
    """Append the [FAIL] missing-runtime-dep block (#236) to `lines`."""
    if not report.missing_runtime_deps:
        return
    lines.append("")
    for dep in report.missing_runtime_deps:
        lines.append(f"[FAIL] missing runtime dep: {dep}")
    lines.append(
        "fix: reinstall aelfrice to pull in all declared deps: "
        "`uv tool upgrade aelfrice` or `pip install --upgrade aelfrice`"
    )


def _format_hrr_section(
    report: DoctorReport, lines: list[str],
) -> None:
    """Append the HRR persist-state block to `lines` (#696).

    Quiet when ``hrr_persist_state`` was not populated (no store probe
    requested). Renders three rows under an ``HRR`` header:
    ``persist_enabled``, ``on_disk_bytes``, ``last_build_seconds``.
    """
    if report.hrr_persist_state is None:
        return
    state = report.hrr_persist_state
    lines.append("")
    lines.append("HRR")
    enabled = bool(state.get("enabled", False))
    reason = state.get("reason")
    if enabled:
        enabled_str = "true"
    else:
        reason_suffix = f" ({reason})" if reason else ""
        enabled_str = f"false{reason_suffix}"
    lines.append(f"  persist_enabled:      {enabled_str}")
    on_disk = int(state.get("on_disk_bytes", 0))  # type: ignore[arg-type]
    lines.append(f"  on_disk_bytes:        {on_disk}")
    lbs = state.get("last_build_seconds")
    if lbs is None:
        lbs_str = "n/a"
    else:
        lbs_str = f"{float(lbs):.3f}"  # type: ignore[arg-type]
    lines.append(f"  last_build_seconds:   {lbs_str}")


def _format_memory_block_section(
    report: DoctorReport, lines: list[str],
) -> None:
    """Append the memory-block injection state to `lines` (#1359).

    Quiet when the probe did not resolve. The disabled row names both
    spellings of the switch, because a user reaching doctor to ask why
    nothing is being injected needs the answer here, not in the docs.
    """
    if report.memory_block_enabled is None:
        return
    lines.append("")
    lines.append("Memory block")
    if report.memory_block_enabled:
        lines.append("  injection:            enabled")
    else:
        lines.append(
            "  injection:            disabled "
            "(AELFRICE_MEMORY_BLOCK=0 or [memory_block] enabled = false)"
        )


def _format_telemetry_section(report: DoctorReport, lines: list[str]) -> None:
    """Append the search_tool_hook telemetry block to `lines` (in-place)."""
    if report.search_tool_telemetry_path is None:
        return
    lines.append("")
    lines.append("search_tool_hook telemetry:")
    lines.append(f"  file: {report.search_tool_telemetry_path}")
    if report.search_tool_telemetry_corrupt:
        lines.append(
            "  status: CORRUPT (the file exists but cannot be read as telemetry); "
            "delete it to reset the ring buffer."
        )
    elif report.search_tool_telemetry is None:
        lines.append("  no fires recorded")
    else:
        st = report.search_tool_telemetry
        lines.append(f"  fires: {st.fire_count}")
        lines.append(f"  latency p50: {st.p50_ms:.1f} ms")
        lines.append(f"  latency p95: {st.p95_ms:.1f} ms")
        lines.append(
            f"  noise rate:  {st.noise_rate:.1%} "
            f"(fires with zero L0+L1 hits)"
        )


def _format_user_prompt_submit_telemetry_section(
    report: DoctorReport, lines: list[str],
) -> None:
    """Append the user_prompt_submit_hook telemetry block to `lines` (#218 AC4)."""
    if report.user_prompt_submit_telemetry_path is None:
        return
    lines.append("")
    lines.append("user_prompt_submit_hook telemetry:")
    lines.append(f"  file: {report.user_prompt_submit_telemetry_path}")
    if report.user_prompt_submit_telemetry_corrupt:
        lines.append(
            "  status: CORRUPT (the file exists but cannot be read as telemetry); "
            "delete it to reset the ring buffer."
        )
    elif report.user_prompt_submit_telemetry is None:
        lines.append("  no fires recorded")
    else:
        st = report.user_prompt_submit_telemetry
        lines.append(f"  fires: {st.fire_count}")
        lines.append(f"  injection size p50: {st.p50_chars:.0f} chars")
        lines.append(f"  injection size p95: {st.p95_chars:.0f} chars")
        lines.append(
            f"  dedup collapse rate (median): {st.median_collapse_rate:.2f}x "
            f"(n_returned / n_unique_hashes; 1.0 = no duplicates)"
        )


def _format_lock_gaps_section(report: DoctorReport, lines: list[str]) -> None:
    """Append the unapplied-typed-lock block to `lines` (#1622).

    Always rendered. Zero is printed as zero only when the detector could
    tell; otherwise the section says unknown and why.
    """
    st = report.lock_gaps
    lines.append("")
    lines.append("typed /aelf:lock requests that did not take effect:")
    if st is None:
        lines.append("  unknown: no store was checked")
        return
    if not st.known:
        lines.append(f"  unknown: {st.unknown_reason}")
        return
    since = f" since {st.first_ts}" if st.first_ts else ""
    if not st.gaps:
        lines.append(f"  none ({st.records_seen} recorded outcome(s){since})")
    else:
        lines.append(
            f"  {len(st.gaps)} still not locked "
            f"({st.records_seen} recorded outcome(s){since}):"
        )
        for g in st.gaps:
            tries = f", {g.attempts} attempts" if g.attempts > 1 else ""
            # #1681: a `/aelf:lock --user` request, judged against the
            # user lock store; its fix carries `--user`.
            scope = ", user scope" if g.user_scope else ""
            lines.append(
                f"  - {g.ts} ({g.reason}{tries}{scope}): {g.display_statement}"
            )
            lock_cmd = "aelf lock --user" if g.user_scope else "aelf lock"
            fix = g.fix_command
            if fix is not None:
                lines.append(f"      fix: {fix}")
            elif g.truncated:
                # No runnable command: one built from the prefix would
                # lock text the user never typed (#1622).
                lines.append(
                    f"      statement shown is the first {len(g.statement)} "
                    f"of {g.arg_len} characters; to fix it, run "
                    f"`{lock_cmd}` with the full statement"
                    + (", quoted for your shell" if _lock_gaps_on_windows() else "")
                )
            elif not g.valid_text:
                lines.append(
                    "      statement contains an unpaired surrogate and "
                    "cannot be locked; retype it"
                )
            else:
                # No runnable command on Windows: no single quoting is safe
                # in both cmd.exe and PowerShell (#1622).
                lines.append(
                    f"      to fix it, run `{lock_cmd}` with the statement "
                    "above, quoted for your shell"
                )
    lines.append(
        "  only requests typed since this check shipped are recorded; "
        "earlier failures are not listed."
    )


def _format_user_lock_duplicates_section(
    report: DoctorReport, lines: list[str],
) -> None:
    """Append the repository-locks-that-duplicate-a-user-lock block (#1681).

    Always rendered, like the lock-gap block. It lists; it never merges.
    """
    st = report.user_lock_duplicates
    lines.append("")
    lines.append("repository locks that near-duplicate a user lock:")
    if st is None:
        lines.append("  unknown: no store was checked")
        return
    if not st.known:
        lines.append(f"  unknown: {st.unknown_reason}")
        return
    if not st.user_store_present:
        lines.append(f"  none (no user lock store at {st.user_store})")
        return
    if not st.pairs:
        lines.append(f"  none (user lock store: {st.user_store})")
        return
    lines.append(
        f"  {len(st.pairs)} found (user lock store: {st.user_store}); "
        "this repository injects each one in place of the user lock it "
        "duplicates. Nothing is merged automatically."
    )
    for rid, content, uids in st.pairs:
        lines.append(f"  - {rid}: {content}")
        lines.append(f"      user lock: {', '.join(uids)}")
        lines.append(f"      fix: aelf unlock {rid}")


def _format_user_lock_share_section(
    report: DoctorReport, lines: list[str],
) -> None:
    """Warn when the user store holds more locks than its share shows (#1944).

    Silent otherwise, and when the check couldn't tell: the duplicate
    block above already reports an unreadable user store.
    """
    st = report.user_lock_share
    if st is None or not st.known or st.fit >= st.total:
        return
    lines.append("")
    lines.append(
        f"warning: the user lock store ({st.user_store}) holds {st.total} "
        f"locks, and about {st.fit} fit the user-lock share "
        f"({st.share:g} of the hook output limit, {st.share_chars} "
        "characters)."
    )
    lines.append(
        f"  On a prompt with retrieval hits, the other {st.total - st.fit} "
        "are shown only in room the hits leave, and the block's last line "
        "names the ones it can't show."
    )
    lines.append(
        "  fix: unlock user locks you no longer need with "
        "`aelf unlock --user <id>`, or raise `[retrieval] user_lock_share` "
        "in .aelfrice.toml."
    )


def _format_dangling_edges_section(
    report: DoctorReport, lines: list[str],
) -> None:
    """Append the dangling-edge block to `lines` (#1375).

    Rendered whenever the store could be read, including at zero — a
    check that is silent when clean is indistinguishable from a check
    that never ran, and "0 dangling" is the reading an operator wants
    confirmed before trusting a graph walk.
    """
    st = report.dangling_edges
    if st is None:
        return
    lines.append("")
    lines.append("dangling edges (endpoint missing from `beliefs`):")
    if st.total == 0:
        lines.append(f"  none of {st.total_edges} edge(s)")
        return
    lines.append(
        f"  {st.total} of {st.total_edges} edge(s) — "
        f"{st.missing_src} missing src, {st.missing_dst} missing dst"
    )
    for edge_type, n in st.by_type[:DANGLING_EDGE_TYPES_SHOWN]:
        lines.append(f"    {edge_type}: {n}")
    remainder = len(st.by_type) - DANGLING_EDGE_TYPES_SHOWN
    if remainder > 0:
        lines.append(f"    ... and {remainder} more type(s)")
    lines.append(
        "  cause: `edges` has no foreign key and `insert_edge` does not "
        "check that its endpoints exist, so a producer writing against a "
        "deleted or never-inserted belief id succeeds silently. These "
        "rows are not inert: BFS spends a `nodes_per_hop` slot on the "
        "neighbour before it tries to load it, so a dangling edge can "
        "displace a real one, and the edge-type rerank reads incoming "
        "edges by `dst` without checking that `src` exists, so a "
        "dangling POTENTIALLY_STALE row still demotes its target. They "
        "also inflate every edge count. Report-only: repairing them "
        "needs an `edges` table rebuild, which is out of scope here "
        "(#1161)."
    )


def _format_supersession_section(
    report: DoctorReport, lines: list[str],
) -> None:
    """Append the supersession block to `lines` (#2050).

    Informational, never a failure: never changes `aelf doctor`'s exit
    code. Rendered whenever the store could be read, including at zero.
    """
    st = report.supersession
    if st is None:
        return
    lines.append("")
    lines.append("supersession:")
    lines.append(f"  beliefs on a stored SUPERSEDES cycle: {st.cycle_beliefs}")
    lines.append(
        "  beliefs superseded directly by two or more current beliefs: "
        f"{st.multi_superseded_beliefs}"
    )
    lines.append(
        "  locked beliefs reached by a live unlocked belief: "
        f"{st.locked_reached_by_unlocked}"
    )


def _format_edge_declarations_section(
    report: DoctorReport, lines: list[str],
) -> None:
    """Append the edge-declaration check block to `lines` (#2026).

    Informational, never a failure: never changes `aelf doctor`'s exit
    code. Rendered whenever the store could be read, including at zero.
    """
    st = report.edge_declarations
    if st is None:
        return
    lines.append("")
    lines.append("edge declarations:")
    if st.total == 0:
        lines.append(
            f"  none of {st.total_edges} edge(s) break their declaration"
        )
        return
    lines.append(
        f"  {st.total} of {st.total_edges} edge(s) break their declaration:"
    )
    for edge_type, n in st.by_type:
        lines.append(f"    {edge_type}: {n}")
    shown = st.violations[:EDGE_DECLARATION_VIOLATIONS_SHOWN]
    for v in shown:
        lines.append(
            f"      {v.edge_type} {v.src} -> {v.dst} ({'; '.join(v.reasons)})"
        )
    remainder = len(st.violations) - len(shown)
    if remainder > 0:
        lines.append(f"      ... and {remainder} more edge(s)")


def _format_ingest_rule_set_section(
    report: DoctorReport, lines: list[str],
) -> None:
    """Append the ingest rule-set block to `lines` (#1658).

    Informational, never a failure: a changed rule set is expected after
    an upgrade. Rendered whenever the store could be read, including at
    zero, for the same reason as the dangling-edge block.
    """
    st = report.ingest_rule_set
    if st is None:
        return
    lines.append("")
    lines.append("ingest log rule set (`ingest_log.rule_set_hash`):")
    if st.current_hash is None:
        lines.append(
            "  current digest: unavailable, so rows cannot be compared"
        )
    else:
        lines.append(f"  current digest: {st.current_hash[:12]}")
    lines.append(f"  {st.total} row(s) in total")
    if st.mismatched is not None:
        lines.append(
            f"  {st.mismatched} row(s) carry a different digest "
            "(written under other classifier rules)"
        )
    lines.append(
        f"  {st.missing} row(s) carry no digest "
        "(written before digests were recorded, synthesized for legacy "
        "beliefs, or written when no digest could be computed)"
    )


def _format_used_memory_capture_section(
    report: DoctorReport, lines: list[str],
) -> None:
    """Append the ``AELF-USED`` capture compliance block to ``lines`` (#1236)."""
    st = report.used_memory_capture
    if st is None:
        return
    lines.append("")
    lines.append("AELF-USED memory capture (#1236):")
    lines.append(f"  captured turns:            {st.captured_turns}")
    lines.append(
        f"  report rate:               {st.reported_turns} of {st.captured_turns} "
        f"({st.report_rate * 100:.1f}%)"
    )
    lines.append(
        f"  fabricated/never-injected: {st.fabricated_ids} of {st.total_reported_ids} "
        f"({st.fabricated_rate * 100:.1f}%)"
    )
    lines.append(
        f"  all-ids turns:             {st.all_injected_turns} of {st.captured_turns} "
        f"({st.all_ids_rate * 100:.1f}%)"
    )
    lines.append(
        f"  distinct beliefs reported: {st.distinct_reported_beliefs}"
    )
    start_dt = _parse_utc_iso(st.first_captured_at)
    end_dt = _parse_utc_iso(st.last_captured_at)
    if start_dt is not None and end_dt is not None and end_dt >= start_dt:
        lines.append(
            f"  capture window:            "
            f"{start_dt.strftime('%Y-%m-%d')} -> {end_dt.strftime('%Y-%m-%d')} "
            f"({st.capture_days:.1f} / 14 days)"
        )


def _format_reworded_support_section(
    report: DoctorReport, lines: list[str],
) -> None:
    """Append the reworded-support log count to `lines` (#1650).

    Informational, never a failure. Rendered only when the log is on and
    the store could be read, including at zero, so a user who turned it
    on can see it is running.
    """
    count = report.reworded_support_logged
    if count is None:
        return
    lines.append("")
    lines.append(
        "reworded-support log (`[ingest] log_reworded_support`): on"
    )
    lines.append(
        f"  {count} reworded restatement(s) logged, none applied"
    )


# ---------------------------------------------------------------------------
# gc-orphan-feedback pass (issue #223)
# ---------------------------------------------------------------------------


@dataclass
class OrphanFeedbackReport:
    """Summary of one `gc_orphan_feedback` pass.

    `orphans_found` is the number of `feedback_history` rows whose
    `belief_id` no longer resolves in `beliefs`. `deleted` is the
    number actually removed (zero on dry-run).
    """

    orphans_found: int = 0
    deleted: int = 0
    dry_run: bool = True


def gc_orphan_feedback(
    store: "MemoryStore",
    *,
    dry_run: bool = True,
) -> OrphanFeedbackReport:
    """Identify and (with `dry_run=False`) delete `feedback_history`
    rows whose `belief_id` no longer resolves in `beliefs`. Issue #223.

    Pre-#283 re-ingest could leave a feedback row pointing at a
    deleted belief: the same content_hash got a fresh belief_id, the
    old row was dropped, but feedback_history kept the dangling
    reference. The mechanism is plugged going forward by the UNIQUE
    `content_hash` constraint plus `insert_or_corroborate`; this
    pass cleans the residue.

    Recovery is not attempted: feedback_history stores only
    `belief_id`, not `content_hash`, so the original target's content
    is unrecoverable. The pass deletes rather than re-links.

    `dry_run=True` (the default) counts without modifying the store.
    """
    report = OrphanFeedbackReport(dry_run=dry_run)
    report.orphans_found = store.count_orphan_feedback_events()
    if dry_run or report.orphans_found == 0:
        return report
    report.deleted = store.delete_orphan_feedback_events()
    return report


def format_orphan_feedback_report(report: OrphanFeedbackReport) -> str:
    """Human-readable rendering of `gc_orphan_feedback` output."""
    lines: list[str] = []
    lines.append(
        f"orphan feedback rows: {report.orphans_found}"
    )
    if report.dry_run:
        if report.orphans_found == 0:
            lines.append("nothing to do.")
        else:
            lines.append(
                "dry-run; re-run with --apply to delete these rows."
            )
    else:
        lines.append(f"deleted: {report.deleted}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# gc-filesystem-corroboration pass (issue #1669)
# ---------------------------------------------------------------------------


@dataclass
class FilesystemCorroborationReport:
    """Summary of one `gc_filesystem_corroboration` pass.

    `rows_found` is the number of corroboration rows from non-asserting
    sources, spread over `beliefs_affected` beliefs. `leaving_core` lists
    the active, unlocked beliefs that meet the `aelf core` rule now and
    don't once those rows are gone. `entering_core` lists the ones that
    don't now and do once the rows are gone. Both are computed by running
    the delete and reading core back, so a dry run reports the same ids an
    apply would. `deleted` is zero on a dry run.

    Core here includes the #1638 admission gate, which is not monotone in
    corroboration: a B-labeled belief is admitted only with fewer than two
    episode-qualified corroborations, so deleting rows can move it into
    core. Removing a sighting can also merge two short gaps into one long
    enough to start a new episode, so the episode rule alone can admit a
    belief too.
    """

    rows_found: int = 0
    beliefs_affected: int = 0
    leaving_core: list[str] = field(default_factory=list[str])
    entering_core: list[str] = field(default_factory=list[str])
    deleted: int = 0
    dry_run: bool = True


class _DryRunRollback(Exception):
    """Raised inside the transaction to undo a dry run's delete."""


def _core_members(
    store: "MemoryStore",
    belief_ids: list[str],
    qualifies: Callable[["Belief", int, int], bool],
) -> set[str]:
    """The subset of `belief_ids` in core: admitted by `qualifies` and
    then by the #1638 admission gate (`MemoryStore.gate_core_candidates`),
    as `aelf core` selects them.

    Locked beliefs are left out: they're in core through the lock arm,
    which corroboration rows never affect.
    """
    from aelfrice.models import LOCK_NONE  # noqa: PLC0415

    episodes = store.corroboration_episodes()
    feedback_counts = store.posterior_feedback_counts()
    qualifying: list["Belief"] = []
    for bid in belief_ids:
        b = store.get_belief(bid)
        if b is None or b.lock_level != LOCK_NONE:
            continue
        if qualifies(b, episodes.get(bid, 0), feedback_counts.get(bid, 0)):
            qualifying.append(b)
    admitted, _ = store.gate_core_candidates(qualifying, episodes)
    return {b.id for b in admitted}


def gc_filesystem_corroboration(
    store: "MemoryStore",
    *,
    qualifies: Callable[["Belief", int, int], bool],
    dry_run: bool = True,
) -> FilesystemCorroborationReport:
    """Count and (with `dry_run=False`) delete corroboration rows from
    non-asserting sources. Issue #1669.

    Before #1615, every onboard or repository scan re-read the same
    files under a new scan session and wrote a corroboration row for
    each paragraph it found again. Three scans gave every doc belief a
    count of 2, and enough wall-clock spread to pass the episode rule.
    #1615 stopped the writes; this pass removes the rows already
    stored. Rows of every other source are untouched.

    `qualifies(belief, episodes, feedback_events)` is the unlocked
    `aelf core` rule. The caller passes it, because the rule lives in `cli`, which imports
    this module.

    The dry run deletes inside a transaction, reads core membership
    back, and rolls the transaction back, so its `leaving_core` is
    measured rather than estimated. Every read happens under the write
    lock, so a concurrent writer can't change core between the two
    reads. The pass must own that transaction: it raises `RuntimeError`
    when one is already open on `store`, where the rollback would either
    not happen or discard the caller's writes.

    Raises `core_gate.ClassifierUnavailable`, reading and writing nothing,
    when the classifier has no version (#1719). The gate then admits no
    unlocked belief, so both membership reads would be empty: the report
    would show nothing leaving core, and `--apply` would delete rows that
    keep beliefs in core once the classifier is back.
    """
    from aelfrice.core_gate import current_classifier_version  # noqa: PLC0415
    from aelfrice.models import CORROBORATION_SOURCES_NON_ASSERTING  # noqa: PLC0415

    current_classifier_version()
    if store.transaction_open:
        raise RuntimeError(
            "gc_filesystem_corroboration needs its own transaction; "
            "call it outside store.transaction() and with no pending writes"
        )
    sources = CORROBORATION_SOURCES_NON_ASSERTING
    report = FilesystemCorroborationReport(dry_run=dry_run)
    try:
        with store.transaction(immediate=True):
            per_belief = store.count_corroborations_by_source(sources)
            report.rows_found = sum(per_belief.values())
            report.beliefs_affected = len(per_belief)
            if report.rows_found == 0:
                return report
            affected = sorted(per_belief)
            before = _core_members(store, affected, qualifies)
            deleted = store.delete_corroborations_by_source(sources)
            after = _core_members(store, affected, qualifies)
            report.leaving_core = sorted(before - after)
            report.entering_core = sorted(after - before)
            if dry_run:
                raise _DryRunRollback
    except _DryRunRollback:
        return report
    report.deleted = deleted
    return report


def format_filesystem_corroboration_report(
    report: FilesystemCorroborationReport,
) -> str:
    """Human-readable rendering of `gc_filesystem_corroboration` output."""
    lines: list[str] = [
        f"filesystem corroboration rows: {report.rows_found} "
        f"on {report.beliefs_affected} belief(s)",
        f"beliefs leaving `aelf core`: {len(report.leaving_core)}",
    ]
    for bid in report.leaving_core[:15]:
        lines.append(f"  {bid}")
    if len(report.leaving_core) > 15:
        lines.append(f"  ... and {len(report.leaving_core) - 15} more")
    # #1638: printed only when non-empty, so a report with nothing entering
    # core reads as it did before the gate.
    if report.entering_core:
        lines.append(f"beliefs entering `aelf core`: {len(report.entering_core)}")
        for bid in report.entering_core[:15]:
            lines.append(f"  {bid}")
        if len(report.entering_core) > 15:
            lines.append(f"  ... and {len(report.entering_core) - 15} more")
    if report.dry_run:
        if report.rows_found == 0:
            lines.append("nothing to do.")
        else:
            lines.append("dry-run; re-run with --apply to delete these rows.")
    else:
        lines.append(f"deleted: {report.deleted}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# core admission gate backlog (issue #1638)
# ---------------------------------------------------------------------------


def core_gate_candidates(
    store: "MemoryStore",
    qualifies: Callable[["Belief", int, int], bool],
) -> tuple[list["Belief"], dict[str, str]]:
    """The beliefs the core admission gate judges, with their labels.

    Returns the active, unlocked beliefs that `qualifies` admits to core
    (today's non-lock rule, before the gate), in ascending id order, and
    their labels under the current `CLASSIFIER_VERSION`, keyed by content
    hash, read in one lookup. A candidate without an entry is unlabeled.
    Locked beliefs are left out: the gate doesn't apply to them.
    """
    from aelfrice.core_gate import CLASSIFIER_VERSION  # noqa: PLC0415
    from aelfrice.models import LOCK_NONE  # noqa: PLC0415

    episodes = store.corroboration_episodes()
    feedback_counts = store.posterior_feedback_counts()
    candidates: list["Belief"] = []
    for bid in store.list_belief_ids():
        b = store.get_belief(bid)
        if b is None or b.lock_level != LOCK_NONE:
            continue
        if qualifies(b, episodes.get(bid, 0), feedback_counts.get(bid, 0)):
            candidates.append(b)
    labels = store.core_gate_labels_for(
        (b.content_hash for b in candidates), CLASSIFIER_VERSION,
    )
    return candidates, labels


@dataclass
class CoreGateCoverage:
    """How much of core's gated membership has a label (#1638).

    `candidates` counts the active, unlocked beliefs that meet today's
    non-lock core rule. `labeled` counts those with a label under
    `classifier_version`, per label; `unlabeled` counts the rest, which
    is the backlog `aelf doctor core-gate --emit` batches. Informational:
    it never changes doctor's exit code.
    """

    classifier_version: str | None
    candidates: int = 0
    labeled: dict[str, int] = field(
        default_factory=lambda: {"A": 0, "B": 0, "C": 0},
    )
    unlabeled: int = 0

    def as_dict(self) -> dict[str, object]:
        return {
            "classifier_version": self.classifier_version,
            "candidates": self.candidates,
            "labeled": dict(self.labeled),
            "unlabeled": self.unlabeled,
        }


def core_gate_coverage(
    store: "MemoryStore",
    qualifies: Callable[["Belief", int, int], bool],
) -> CoreGateCoverage:
    """Count labeled and unlabeled core candidates (#1638). Read-only."""
    from aelfrice.core_gate import CLASSIFIER_VERSION  # noqa: PLC0415

    candidates, labels = core_gate_candidates(store, qualifies)
    report = CoreGateCoverage(classifier_version=CLASSIFIER_VERSION)
    report.candidates = len(candidates)
    for b in candidates:
        label = labels.get(b.content_hash)
        if label is None:
            report.unlabeled += 1
        else:
            report.labeled[label] = report.labeled.get(label, 0) + 1
    return report


def format_core_gate_coverage(report: CoreGateCoverage) -> list[str]:
    """The core-gate coverage block, as lines."""
    a, b, c = (report.labeled.get(k, 0) for k in ("A", "B", "C"))
    if report.classifier_version is None:
        from aelfrice.core_gate import CLASSIFIER_UNAVAILABLE  # noqa: PLC0415

        return [
            "core admission gate (no classifier version):",
            f"  {report.candidates} unlocked core candidates, none admitted: "
            f"{CLASSIFIER_UNAVAILABLE}.",
        ]
    lines = [
        f"core admission gate ({report.classifier_version}):",
        f"  {report.candidates} unlocked core candidates: "
        f"{a + b + c} labeled (A {a}, B {b}, C {c}), "
        f"{report.unlabeled} unlabeled",
    ]
    if report.unlabeled:
        lines.append(
            "  unlabeled candidates follow today's rule; run "
            "`aelf doctor core-gate --emit` to batch them for the classifier."
        )
    return lines


def _format_usd(amount: float) -> str:
    if round(amount, 2) == round(amount, 4):
        return f"${amount:.2f}"
    return f"${amount:.4f}"


def core_gate_spend_status(
    store: "MemoryStore",
    *,
    env: Mapping[str, str] | None = None,
    start: Path | None = None,
    stderr: IO[str] | None = None,
    now: datetime | None = None,
) -> "CoreGateSpendDecision":
    """Read background core-gate spend/runs and evaluate configured caps (#1912)."""
    from aelfrice.core_gate_background import (  # noqa: PLC0415
        evaluate_spend_cap,
        load_spend_caps,
        summarize_spend,
    )

    caps = load_spend_caps(env=env, start=start, stderr=stderr)
    summary = summarize_spend(
        store.db_path, now=now, batch_sessions=store.core_gate_batch_sessions(),
    )
    return evaluate_spend_cap(summary, caps)


def format_core_gate_spend(decision: "CoreGateSpendDecision") -> list[str]:
    """Render background labeling spend and cap status for `aelf doctor core-gate`."""
    s = decision.summary
    c = decision.caps
    log_name = s.log_path.name if s.log_path is not None else "core_gate_background.jsonl"
    if not s.log_readable:
        return [
            f"  background labeling spend: unavailable (cannot read {log_name}: {s.log_error})",
            (
                f"  background labeling caps: session {_format_usd(c.max_session_usd)} / "
                f"{c.max_session_runs} runs, daily {_format_usd(c.max_daily_usd)} / "
                f"{c.max_daily_runs} runs (spawns paused)"
            ),
        ]
    lines = [
        (
            f"  background labeling today ({s.today_utc} UTC): "
            f"{_format_usd(s.daily_usd)} / {_format_usd(c.max_daily_usd)} "
            f"({s.daily_runs} / {c.max_daily_runs} runs)"
        ),
    ]
    if s.latest_session_id is not None:
        lines.append(
            f"  background labeling latest session ({s.latest_session_id}): "
            f"{_format_usd(s.latest_session_usd)} / {_format_usd(c.max_session_usd)} "
            f"({s.latest_session_runs} / {c.max_session_runs} runs)"
        )
    else:
        lines.append(
            f"  background labeling session cap: "
            f"{_format_usd(c.max_session_usd)} / {c.max_session_runs} runs "
            "(no runs logged)"
        )
    if s.malformed_lines > 0:
        lines.append(
            f"  background labeling log warning: {s.malformed_lines} malformed "
            f"line(s) in {log_name}; spawns paused"
        )
    elif s.daily_usd >= c.max_daily_usd - 1e-9 or s.daily_runs >= c.max_daily_runs:
        lines.append(
            "  background labeling status: daily cap reached; spawns paused until next UTC day"
        )
    elif s.latest_session_id is not None and (
        s.latest_session_usd >= c.max_session_usd - 1e-9
        or s.latest_session_runs >= c.max_session_runs
    ):
        lines.append("  background labeling status: latest session cap reached")
    return lines


@dataclass(frozen=True)
class CoreGateEmitBatch:
    """One batch `aelf doctor core-gate --emit` prints (#1638).

    `reused` is True for a batch an earlier emit created that isn't
    accepted yet, printed again rather than batched a second time.
    """

    batch_id: str
    prompt: str
    size: int
    created_at: str
    reused: bool


@dataclass
class CoreGateEmitReport:
    """The result of one `aelf doctor core-gate --emit` call (#1638).

    `backlog` counts the unlabeled core candidates. `batches` are the
    batches to print, the reused ones first. `left` counts the backlog
    beliefs in no printed batch, because `--limit` stopped the run.
    """

    classifier_version: str
    backlog: int = 0
    batches: list[CoreGateEmitBatch] = field(
        default_factory=list[CoreGateEmitBatch],
    )
    left: int = 0


_T = TypeVar("_T")


def balanced_chunks(items: list[_T], max_size: int) -> list[list[_T]]:
    """Split `items`, in order, into ceil(len / max_size) consecutive
    chunks whose sizes differ by at most one, the larger ones first.

    151 items at a maximum of 50 give 38, 38, 38, 37, not 50, 50, 50, 1.
    The self-check compares each batch's share of C labels with its
    siblings', and a remainder batch of one or a few snippets can only
    score a share near 0 or 1, so it would be flagged on healthy runs.
    """
    if not items:
        return []
    n = -(-len(items) // max_size)
    size, extra = divmod(len(items), n)
    chunks: list[list[_T]] = []
    start = 0
    for k in range(n):
        end = start + size + (1 if k < extra else 0)
        chunks.append(items[start:end])
        start = end
    return chunks


def emit_core_gate_batches(
    store: "MemoryStore",
    qualifies: Callable[["Belief", int, int], bool],
    *,
    limit: int | None,
    created_at: str,
) -> CoreGateEmitReport:
    """Batch the core-gate backlog for the host's classifier (#1638).

    The backlog is the active, unlocked beliefs that meet today's non-lock
    core rule (`qualifies`) and have no label under the current
    `CLASSIFIER_VERSION`, in ascending id order.

    A second emit doesn't batch a belief twice. A doctor batch from an
    earlier emit that isn't accepted yet is printed again, unchanged, when
    every one of its items is still in the backlog under the same content
    hash; its beliefs go into no new batch. An open batch with any item
    that has since been labeled, retired, locked, or changed, or that no
    longer meets the rule, is set aside: it's left as it is, and its
    remaining backlog beliefs go into new batches.

    New batches split the rest of the backlog evenly (`balanced_chunks`):
    as few batches as `core_gate.MAX_BATCH` allows, whose sizes differ by
    at most one, in backlog order. They're created with origin `doctor`, no session, and the one
    `created_at` this call is given, which marks them as one emit run for
    the accept-time self-check. All of them are written in one
    transaction; nothing else is written.

    `limit` caps the number of batches printed, the reused ones first
    (oldest first) and then the new ones; a new batch past the cap isn't
    created. None means no cap.

    The backlog read, the open-batch read, and the batch writes all run in
    one `BEGIN IMMEDIATE` transaction, so a concurrent emit waits for this
    one and then sees its batches, instead of batching the same beliefs a
    second time.
    """
    with store.transaction(immediate=True):
        return _emit_core_gate_batches_locked(
            store, qualifies, limit=limit, created_at=created_at,
        )


def _emit_core_gate_batches_locked(
    store: "MemoryStore",
    qualifies: Callable[["Belief", int, int], bool],
    *,
    limit: int | None,
    created_at: str,
) -> CoreGateEmitReport:
    """`emit_core_gate_batches`'s body, run under its write lock."""
    from aelfrice.core_gate import (  # noqa: PLC0415
        MAX_BATCH,
        build_prompt,
        current_classifier_version,
    )
    from aelfrice.models import (  # noqa: PLC0415
        CORE_GATE_ORIGIN_DOCTOR,
        CoreGateBatchItem,
    )

    # Raises `ClassifierUnavailable` before anything is read or written.
    classifier_version = current_classifier_version()
    candidates, labels = core_gate_candidates(store, qualifies)
    backlog = [b for b in candidates if b.content_hash not in labels]
    by_hash = {b.content_hash: b for b in backlog}
    report = CoreGateEmitReport(
        classifier_version=classifier_version, backlog=len(backlog),
    )

    claimed: set[str] = set()
    reused: list[CoreGateEmitBatch] = []
    for batch in store.list_open_core_gate_batches(
        origin=CORE_GATE_ORIGIN_DOCTOR, classifier_version=classifier_version,
    ):
        items = sorted(batch.items, key=lambda i: i.index)
        if not all(
            item.content_hash in by_hash
            and item.content_hash not in claimed
            for item in items
        ):
            continue
        claimed.update(item.content_hash for item in items)
        reused.append(CoreGateEmitBatch(
            batch_id=batch.batch_id,
            prompt=build_prompt([
                (item.index, by_hash[item.content_hash].content)
                for item in items
            ]),
            size=len(items),
            created_at=batch.created_at,
            reused=True,
        ))

    fresh = [b for b in backlog if b.content_hash not in claimed]
    chunks = balanced_chunks(fresh, MAX_BATCH)
    if limit is not None:
        reused = reused[:limit]
        chunks = chunks[:max(0, limit - len(reused))]

    created: list[CoreGateEmitBatch] = []
    for chunk in chunks:
        batch_id = store.create_core_gate_batch(
            [
                CoreGateBatchItem(
                    index=i, belief_id=b.id, content_hash=b.content_hash,
                )
                for i, b in enumerate(chunk)
            ],
            classifier_version=classifier_version,
            origin=CORE_GATE_ORIGIN_DOCTOR,
            session_id=None,
            created_at=created_at,
        )
        created.append(CoreGateEmitBatch(
            batch_id=batch_id,
            prompt=build_prompt([(i, b.content) for i, b in enumerate(chunk)]),
            size=len(chunk),
            created_at=created_at,
            reused=False,
        ))
    report.batches = reused + created
    report.left = report.backlog - sum(b.size for b in report.batches)
    return report


class CoreGateRerunRefused(ValueError):
    """`rerun_core_gate_batch` refused a batch; nothing was written."""


@dataclass
class CoreGateRerunReport:
    """The result of `aelf doctor core-gate --rerun <batch-id>` (#1638).

    `labels_dropped` counts the label rows the batch still owned and that
    were deleted. `kept` counts the batch's beliefs re-batched: still
    active, unlocked, in core under today's rule, unchanged, and still
    labeled by this batch. `batch` is the batch to print, or None when no
    belief was kept. `reopened` is True when `batch` is the original batch
    itself, reopened, and False when it is a new batch. `new_run` is True
    when the re-run batch is a session-end batch's: the new doctor batch
    starts an emit run of its own rather than joining one.
    """

    rerun_of: str
    classifier_version: str
    labels_dropped: int = 0
    kept: int = 0
    batch: CoreGateEmitBatch | None = None
    reopened: bool = False
    new_run: bool = False


def rerun_core_gate_batch(
    store: "MemoryStore",
    qualifies: Callable[["Belief", int, int], bool],
    batch_id: str,
    *,
    created_at: str | None = None,
) -> CoreGateRerunReport:
    """Re-run one accepted batch, for the spec's self-check step 2, or to
    relabel a session-end batch.

    In one `BEGIN IMMEDIATE` transaction: drop the labels the batch still
    owns (`core_gate_labels.batch_id`; a hash a later batch relabeled is
    left alone), and batch again the beliefs whose labels were dropped and
    that are still active, unlocked, in core under `qualifies`, and under
    the same content hash.

    The fresh batch joins the original emit run, so the self-check
    compares it with the same siblings: it carries the original
    `created_at`. A batch id is derived from the classifier version, the
    `created_at`, and the content hashes, so when every belief is kept the
    fresh batch's id is the original's. That case reopens the original
    row (clears `accepted_at`) instead of inserting a duplicate. When
    some beliefs drop out, the smaller set derives a new id, and a new
    batch at the original `created_at` is created. Either way the original
    batch then owns no labels, so the self-check doesn't count it.

    A session-end batch (operator ruling on #1638, 2026-10-06) is re-run
    the same way, except that the beliefs it keeps always go to a new
    doctor batch at `created_at` (the caller's clock, the same ISO form
    `--emit` stamps), never back into the session-end row. A session-end
    batch belongs to no emit run, so the new batch starts a run of its
    own: joining an existing run would compare it with batches it was
    never emitted with, and reusing the session-end batch's timestamp
    would derive that batch's own id when every belief is kept. A run of
    one batch is below `SELF_CHECK_MIN_BATCHES`, so the self-check doesn't
    cover it, as it doesn't cover the session-end batch either.

    Raises `CoreGateRerunRefused`, writing nothing, for an unknown batch,
    a batch not accepted, a batch from another classifier version, a
    batch that owns no labels any more (already re-run, or every label
    replaced by a later batch), or when there is no classifier version
    (#1719).
    """
    from aelfrice.core_gate import (  # noqa: PLC0415
        CLASSIFIER_UNAVAILABLE,
        CLASSIFIER_VERSION,
        build_prompt,
    )
    from aelfrice.models import (  # noqa: PLC0415
        CORE_GATE_ORIGIN_DOCTOR,
        CORE_GATE_ORIGIN_SESSION_END,
        LOCK_NONE,
        CoreGateBatchItem,
    )

    if CLASSIFIER_VERSION is None:
        raise CoreGateRerunRefused(CLASSIFIER_UNAVAILABLE)
    classifier_version: str = CLASSIFIER_VERSION
    with store.transaction(immediate=True):
        batch = store.get_core_gate_batch(batch_id)
        if batch is None:
            raise CoreGateRerunRefused(f"no core-gate batch {batch_id}")
        if batch.accepted_at is None:
            if batch.origin == CORE_GATE_ORIGIN_SESSION_END:
                # `--emit` never prints a session-end batch, so the doctor
                # advice below would be unreachable for one.
                raise CoreGateRerunRefused(
                    f"batch {batch_id} is a session-end batch that was "
                    "never accepted; accept it with `aelf core-gate accept "
                    f"{batch_id}`, or batch its beliefs again with "
                    "`aelf doctor core-gate --emit`"
                )
            raise CoreGateRerunRefused(
                f"batch {batch_id} was never accepted; accept it, or print "
                "it again with `aelf doctor core-gate --emit`"
            )
        if batch.classifier_version != classifier_version:
            raise CoreGateRerunRefused(
                f"batch {batch_id} was emitted under "
                f"{batch.classifier_version}, not the current "
                f"{classifier_version}; its labels no longer apply"
            )
        owned = store.core_gate_label_hashes_of_batch(
            batch_id, classifier_version,
        )
        if not owned:
            raise CoreGateRerunRefused(
                f"batch {batch_id} owns no labels: it was already re-run, "
                "or later batches relabeled all of its beliefs"
            )
        episodes = store.corroboration_episodes()
        feedback_counts = store.posterior_feedback_counts()
        items = sorted(batch.items, key=lambda i: i.index)
        kept: list[tuple["CoreGateBatchItem", "Belief"]] = []
        for item in items:
            if item.content_hash not in owned:
                continue
            b = store.get_belief(item.belief_id)
            if (
                b is None
                or b.lock_level != LOCK_NONE
                or b.content_hash != item.content_hash
                or not qualifies(
                    b, episodes.get(b.id, 0), feedback_counts.get(b.id, 0),
                )
            ):
                continue
            kept.append((item, b))
        report = CoreGateRerunReport(
            rerun_of=batch_id, classifier_version=classifier_version,
        )
        report.labels_dropped = store.delete_core_gate_labels_of_batch(
            batch_id, classifier_version,
        )
        report.kept = len(kept)
        if not kept:
            return report
        from_session_end = batch.origin == CORE_GATE_ORIGIN_SESSION_END
        new_created_at = batch.created_at
        if from_session_end:
            report.new_run = True
            new_created_at = (
                created_at if created_at is not None
                else datetime.now(timezone.utc).isoformat()
            )
        if len(kept) == len(items) and not from_session_end:
            store.reopen_core_gate_batch(batch_id)
            report.reopened = True
            new_id = batch_id
            snippets = [(item.index, b.content) for item, b in kept]
        else:
            try:
                new_id = store.create_core_gate_batch(
                    [
                        CoreGateBatchItem(
                            index=i, belief_id=b.id,
                            content_hash=b.content_hash,
                        )
                        for i, (_, b) in enumerate(kept)
                    ],
                    classifier_version=classifier_version,
                    origin=CORE_GATE_ORIGIN_DOCTOR,
                    session_id=None,
                    created_at=new_created_at,
                )
            except ValueError as exc:
                raise CoreGateRerunRefused(str(exc)) from exc
            existing = store.get_core_gate_batch(new_id)
            if existing is not None and existing.accepted_at is not None:
                # An identical batch already exists and was accepted: the
                # store returned its id instead of a new row.
                raise CoreGateRerunRefused(
                    f"the re-run batch would be {new_id}, which is already "
                    "accepted"
                )
            snippets = [(i, b.content) for i, (_, b) in enumerate(kept)]
        report.batch = CoreGateEmitBatch(
            batch_id=new_id,
            prompt=build_prompt(snippets),
            size=len(kept),
            created_at=new_created_at,
            reused=False,
        )
    return report


# ---------------------------------------------------------------------------
# repair-utc-created-at pass (issue #1660)
# ---------------------------------------------------------------------------


@dataclass
class UtcCreatedAtReport:
    """Summary of one `repair_utc_created_at` pass.

    `rows_found` counts beliefs whose `created_at` carries a non-zero UTC
    offset, spread over `sessions_affected` sessions. `log_rows_found`
    counts the `ingest_log.ts` values rewritten with them. The spine counts
    are the TEMPORAL_NEXT edges the re-chain removes and writes. Like the
    filesystem-corroboration pass, the dry run makes the change inside a
    transaction and rolls it back, so its counts are measured. `samples`
    holds up to five `(belief_id, before, after)` rows.
    """

    rows_found: int = 0
    log_rows_found: int = 0
    sessions_affected: int = 0
    spine_edges_removed: int = 0
    spine_edges_written: int = 0
    rewritten: int = 0
    dry_run: bool = True
    samples: list[tuple[str, str, str]] = field(
        default_factory=list[tuple[str, str, str]],
    )


def utc_z_form(value: str) -> str | None:
    """`value` rewritten as UTC with a `Z` suffix, or None to leave it.

    None when it doesn't parse, is naive, or is already UTC (`Z` or
    `+00:00`, the same instant). Fractional seconds are kept, so a value
    without them gets the `YYYY-MM-DDTHH:MM:SSZ` form the scanner has
    written since #1611.
    """
    try:
        dt = datetime.fromisoformat(value)
        offset = dt.utcoffset()
        if offset is None or offset == timedelta(0):
            return None
        utc = dt.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        # Unparseable, or an offset that moves it past year 1 or 9999.
        return None
    return utc.isoformat().replace("+00:00", "Z")


def repair_utc_created_at(
    store: "MemoryStore",
    *,
    dry_run: bool = True,
) -> UtcCreatedAtReport:
    """Rewrite `created_at` values with a non-zero UTC offset as UTC `Z`,
    then re-chain the spine of each session they're in. Issue #1660.

    Before #1611 the scanner stored git author dates with the author's
    local offset. Next to `Z` rows, text order then differs from real
    order, and the spine, ordered by `(created_at, rowid)`, links some
    pairs backwards in time. The matching `ingest_log.ts` values are
    rewritten too, because derivation copies them into `created_at` and
    the log is the source of truth (#1283). A store with no such value
    is left untouched: the pass returns before it opens a transaction.

    The dry run holds the write lock while it runs, so hook writes wait
    for it (about 0.3 s at 12k rows).

    Must own its transaction, for the same reason as
    `gc_filesystem_corroboration`: it raises `RuntimeError` when one is
    already open on `store`.
    """
    from aelfrice.temporal_spine import rechain_sessions  # noqa: PLC0415

    if store.transaction_open:
        raise RuntimeError(
            "repair_utc_created_at needs its own transaction; "
            "call it outside store.transaction() and with no pending writes"
        )
    report = UtcCreatedAtReport(dry_run=dry_run)
    candidates = (
        store.created_at_with_numeric_offset()
        + store.ingest_log_ts_with_numeric_offset()
    )
    if not any(utc_z_form(v) is not None for _, v in candidates):
        return report
    try:
        with store.transaction(immediate=True):
            changes = [
                (bid, old, new)
                for bid, old in store.created_at_with_numeric_offset()
                if (new := utc_z_form(old)) is not None
            ]
            sessions: set[str] = set()
            for bid, _, new in changes:
                store.set_belief_created_at(bid, new)
                b = store.get_belief(bid, include_retired=True)
                if b is not None and b.session_id is not None:
                    sessions.add(b.session_id)
            log_changes = [
                (log_id, new)
                for log_id, old in store.ingest_log_ts_with_numeric_offset()
                if (new := utc_z_form(old)) is not None
            ]
            for log_id, new in log_changes:
                store.set_ingest_log_ts(log_id, new)
            report.rows_found = len(changes)
            report.log_rows_found = len(log_changes)
            report.sessions_affected = len(sessions)
            report.samples = changes[:5]
            removed, written = rechain_sessions(store, sessions)
            report.spine_edges_removed = removed
            report.spine_edges_written = written
            if dry_run:
                raise _DryRunRollback
    except _DryRunRollback:
        return report
    report.rewritten = report.rows_found
    return report


def format_utc_created_at_report(report: UtcCreatedAtReport) -> str:
    """Human-readable rendering of `repair_utc_created_at` output."""
    lines: list[str] = [
        f"created_at rows with a non-UTC offset: {report.rows_found} "
        f"in {report.sessions_affected} session(s)",
        f"ingest_log rows with a non-UTC offset: {report.log_rows_found}",
        f"spine edges re-chained: {report.spine_edges_removed} removed, "
        f"{report.spine_edges_written} written",
    ]
    for bid, before, after in report.samples:
        lines.append(f"  {bid}: {before} -> {after}")
    if report.dry_run:
        if report.rows_found == 0:
            lines.append("nothing to do.")
        else:
            lines.append("dry-run; re-run with --apply to rewrite these rows.")
    else:
        lines.append(f"rewritten: {report.rewritten}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# promote-retention pass (issue #290 phase-3)
# ---------------------------------------------------------------------------

# Promotion thresholds from docs/design/historical/belief_retention_class.md §4.
# A snapshot belief is promoted to ``fact`` once it has been
# corroborated at least N times across at least M distinct sessions
# with no CONTRADICTS edge. Constants are module-level so
# tests can reference the canonical values.
PROMOTE_RETENTION_MIN_CORROBORATIONS: Final[int] = 3
PROMOTE_RETENTION_MIN_SESSIONS: Final[int] = 2

# Wire-format source string for the synthetic feedback_history row
# written on promotion. Operators auditing feedback_history grep on
# this; do not rename without a migration.
FEEDBACK_SOURCE_RETENTION_PROMOTION: Final[str] = "retention_promotion"


@dataclass
class PromotionRunReport:
    """Summary of one `promote_retention` pass.

    `candidates_found` is the count of snapshot beliefs meeting the
    corroboration / distinct-session / no-CONTRADICTS rule, before
    `max_n` is applied. `promoted` is the number actually flipped to
    `fact`. `dry_run` flags whether DB writes occurred.
    """

    candidates_found: int = 0
    promoted: int = 0
    dry_run: bool = False


def promote_retention(
    store: "MemoryStore",
    *,
    dry_run: bool = False,
    max_n: int | None = None,
    min_corroborations: int = PROMOTE_RETENTION_MIN_CORROBORATIONS,
    min_sessions: int = PROMOTE_RETENTION_MIN_SESSIONS,
) -> PromotionRunReport:
    """Promote snapshot beliefs to ``fact`` once corroborated enough.

    Per docs/design/historical/belief_retention_class.md §4 a snapshot is promoted when
    it has been re-asserted ``min_corroborations`` times across
    ``min_sessions`` distinct sessions with no CONTRADICTS
    edge. Promotion writes two things per belief:

      1. ``UPDATE beliefs SET retention_class = 'fact'`` via
         ``store.set_retention_class``.
      2. A synthetic ``feedback_history`` row with
         ``source = 'retention_promotion'`` and ``valence = 0.0``.
         The neutral valence keeps the Bayesian alpha/beta untouched;
         the row exists for audit trail only.

    ``dry_run=True`` returns the candidate count without mutating.
    ``max_n`` caps how many candidates are promoted per run.
    """

    report = PromotionRunReport(dry_run=dry_run)
    candidates = store.find_promotable_snapshots(
        min_corroborations=min_corroborations,
        min_sessions=min_sessions,
    )
    report.candidates_found = len(candidates)

    if dry_run or not candidates:
        return report

    to_promote = candidates[:max_n] if max_n is not None else candidates
    ts = datetime.now(timezone.utc).isoformat()
    for belief in to_promote:
        store.set_retention_class(belief.id, "fact")
        store.insert_feedback_event(
            belief.id,
            valence=0.0,
            source=FEEDBACK_SOURCE_RETENTION_PROMOTION,
            created_at=ts,
        )
        report.promoted += 1
    return report


def format_promotion_report(report: PromotionRunReport) -> str:
    """Render a `PromotionRunReport` for the CLI."""
    lines: list[str] = []
    prefix = "[dry-run] " if report.dry_run else ""
    lines.append(
        f"{prefix}promote-retention: {report.candidates_found} "
        f"snapshot(s) eligible for promotion"
    )
    if report.dry_run:
        if report.candidates_found == 0:
            lines.append("nothing to do.")
        else:
            lines.append(
                "dry-run; re-run without --dry-run to promote these beliefs."
            )
    else:
        lines.append(f"  promoted: {report.promoted}")
    return "\n".join(lines)
