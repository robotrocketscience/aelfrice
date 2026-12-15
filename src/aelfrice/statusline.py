"""Statusline prefix-snippet emitter for Claude Code (and any
shell-driven status bar).

Design (mirrors GSD's gsd-statusline.js):

* Reads the update-check cache only -- NEVER makes a network call.
  Statuslines are invoked frequently; any latency here is visible.
* Emits a *prefix snippet*, not a full statusline. When composed onto
  an existing statusline command via 'original ; aelf statusline
  2>/dev/null' the user's existing bar is unchanged unless an update
  is pending.
* When an update IS pending: emits an orange ANSI-coloured one-liner
  ending in ' | ' so it looks like a leading badge. Empty otherwise.
* Color: truecolor #FFA500 with 256-color (208) and basic-yellow (33)
  fallbacks. NO_COLOR env disables all colour.
"""
from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Final

from aelfrice.lifecycle import (
    UpdateStatus,
    format_update_banner,
    installed_version,
    is_newer,
    read_cache,
)

# CSS orange #FFA500 in truecolor, 256-color 208 (#FF8700), basic 33.
ANSI_RESET: Final[str] = "\x1b[0m"
ANSI_TRUECOLOR_ORANGE: Final[str] = "\x1b[38;2;255;165;0m"
ANSI_256_ORANGE: Final[str] = "\x1b[38;5;208m"
ANSI_BASIC_YELLOW: Final[str] = "\x1b[33m"
SEPARATOR: Final[str] = " │ "
ICON: Final[str] = "⬆"


def _no_color(env: dict[str, str] | None = None) -> bool:
    """Honour the NO_COLOR convention (https://no-color.org).

    Any value (including empty string) for NO_COLOR disables color.
    """
    src = os.environ if env is None else env
    return "NO_COLOR" in src


def _pick_color(
    env: dict[str, str] | None = None,
) -> str:
    """Choose the most-supported orange escape for this terminal.

    Truecolor support is signalled by COLORTERM in {'truecolor',
    '24bit'}. Otherwise we assume 256-color (~all modern terminals).
    Most-basic fallback is yellow (33) which has been universal since
    the 80s. NO_COLOR returns the empty string.
    """
    src = os.environ if env is None else env
    if _no_color(src):
        return ""
    colorterm = src.get("COLORTERM", "").strip().lower()
    if colorterm in {"truecolor", "24bit"}:
        return ANSI_TRUECOLOR_ORANGE
    term = src.get("TERM", "").strip().lower()
    if "256" in term or term in {"xterm", "screen", "tmux"}:
        return ANSI_256_ORANGE
    return ANSI_BASIC_YELLOW


def format_snippet(
    status: UpdateStatus,
    *,
    env: dict[str, str] | None = None,
    installed: str | None = None,
    host: str = "claude",
) -> str:
    """Return the statusline snippet for the given cache status.

    Empty when no update is pending. When an update is pending,
    returns 'COLOR_ON⬆ aelfrice X.Y.Z — run ...COLOR_OFF │ '. The trailing
    ' │ ' is the GSD-style separator so the snippet composes naturally
    as a leading badge. See `lifecycle.format_update_banner` for the
    single source of truth on wording per host.
    """
    if not status.update_available or not status.latest:
        return ""
    running = installed if installed is not None else installed_version()
    if running and not is_newer(status.latest, running):
        return ""
    color_on = _pick_color(env)
    color_off = ANSI_RESET if color_on else ""
    body = format_update_banner(status.latest, host=host)
    return f"{color_on}{body}{color_off}{SEPARATOR}"


COUNTS_ENV: Final[str] = "AELF_STATUSLINE_COUNTS"
"""Env var: set to '0' to suppress the L0/L1/? count badges. Statusline
integration is itself opt-in (the user wires `aelf statusline` into
their shell); the badges follow that opt-in, but this escape hatch
lets a user keep the upgrade prefix only."""

# Static SQL queries keyed by schema capability flags (`has_valid_to`,
# `has_writer`) so older DBs without `valid_to`/`lock_expires_at`/`writer`
# columns are queried without string interpolation.
_L0_EXPIRY_SQL: Final[dict[bool, str]] = {
    True: (
        "SELECT COUNT(*) FROM beliefs WHERE valid_to IS NULL "
        "AND lock_level != 'none' "
        "AND (lock_expires_at IS NULL OR lock_expires_at > ?)"
    ),
    False: (
        "SELECT COUNT(*) FROM beliefs WHERE 1=1 "
        "AND lock_level != 'none' "
        "AND (lock_expires_at IS NULL OR lock_expires_at > ?)"
    ),
}
_L1_EXPIRY_SQL: Final[dict[bool, str]] = {
    True: (
        "SELECT COUNT(*) FROM beliefs WHERE valid_to IS NULL "
        "AND (lock_level = 'none' "
        "OR (lock_expires_at IS NOT NULL AND lock_expires_at <= ?))"
    ),
    False: (
        "SELECT COUNT(*) FROM beliefs WHERE 1=1 "
        "AND (lock_level = 'none' "
        "OR (lock_expires_at IS NOT NULL AND lock_expires_at <= ?))"
    ),
}
_L0_LEGACY_SQL: Final[dict[bool, str]] = {
    True: (
        "SELECT COUNT(*) FROM beliefs WHERE valid_to IS NULL "
        "AND lock_level != 'none'"
    ),
    False: (
        "SELECT COUNT(*) FROM beliefs WHERE 1=1 "
        "AND lock_level != 'none'"
    ),
}
_L1_LEGACY_SQL: Final[dict[bool, str]] = {
    True: (
        "SELECT COUNT(*) FROM beliefs WHERE valid_to IS NULL "
        "AND lock_level = 'none'"
    ),
    False: (
        "SELECT COUNT(*) FROM beliefs WHERE 1=1 "
        "AND lock_level = 'none'"
    ),
}
_EDGE_LOG_STALE_SQL: Final[dict[tuple[bool, bool], str]] = {
    (True, True): (
        "SELECT DISTINCT e.dst FROM edge_log e "
        "JOIN beliefs dst ON dst.id = e.dst "
        "WHERE e.type = ? AND e.writer IS NOT ? AND dst.valid_to IS NULL"
    ),
    (True, False): (
        "SELECT DISTINCT e.dst FROM edge_log e "
        "JOIN beliefs dst ON dst.id = e.dst "
        "WHERE e.type = ? AND e.writer IS NOT ?"
    ),
    (False, True): (
        "SELECT DISTINCT e.dst FROM edge_log e "
        "JOIN beliefs dst ON dst.id = e.dst "
        "WHERE e.type = ? AND dst.valid_to IS NULL"
    ),
    (False, False): (
        "SELECT DISTINCT e.dst FROM edge_log e "
        "JOIN beliefs dst ON dst.id = e.dst "
        "WHERE e.type = ?"
    ),
}
_EDGES_STALE_SQL: Final[dict[tuple[bool, bool], str]] = {
    (True, True): (
        "SELECT DISTINCT e.dst FROM edges e "
        "JOIN beliefs dst ON dst.id = e.dst "
        "WHERE e.type = ? AND e.writer IS NOT ? AND dst.valid_to IS NULL"
    ),
    (True, False): (
        "SELECT DISTINCT e.dst FROM edges e "
        "JOIN beliefs dst ON dst.id = e.dst "
        "WHERE e.type = ? AND e.writer IS NOT ?"
    ),
    (False, True): (
        "SELECT DISTINCT e.dst FROM edges e "
        "JOIN beliefs dst ON dst.id = e.dst "
        "WHERE e.type = ? AND dst.valid_to IS NULL"
    ),
    (False, False): (
        "SELECT DISTINCT e.dst FROM edges e "
        "JOIN beliefs dst ON dst.id = e.dst "
        "WHERE e.type = ?"
    ),
}


def _query_stale_dsts(
    conn: sqlite3.Connection,
    sql_map: dict[tuple[bool, bool], str],
    *,
    has_writer: bool,
    has_valid_to: bool,
    edge_type: str,
    writer_onboard: str,
) -> set[str]:
    """Return distinct active destination IDs matching stale-edge criteria."""
    params: tuple[str, ...] = (
        (edge_type, writer_onboard) if has_writer else (edge_type,)
    )
    return {
        row[0]
        for row in conn.execute(sql_map[(has_writer, has_valid_to)], params)
    }


def _count_badges(
    env: dict[str, str] | None = None,
    db_path_fn: Callable[[], Path] | None = None,
    *,
    now: str | None = None,
) -> str:
    """Return the `aelf L0=N L1=N [?=M]` count snippet.

    Empty string when: counts suppressed via env var; DB file does
    not exist (no aelfrice setup in this repo); DB read raises (the
    statusline must never break the user's shell prompt); or the
    store holds no active beliefs (no L0 and no L1).

    Counts only active beliefs (``valid_to IS NULL``). ``L0`` and
    ``L1`` are exact complements: a time-boxed lock whose
    ``lock_expires_at`` is at or before ``now`` (``<=`` using the same
    ``datetime.now(timezone.utc).isoformat()`` format as
    ``MemoryStore.sweep_expired_locks()``) counts in ``L1`` without
    opening the store for writing.

    The ``?=M`` badge counts distinct active destination beliefs
    (``dst.valid_to IS NULL``) targeted by a non-onboard
    ``POTENTIALLY_STALE`` edge (``writer IS NOT 'onboard'``). A stale
    edge from a retired or absent source still counts, matching
    ``edge_rerank`` and ``introspect``. Omitted when M==0.
    """
    src = os.environ if env is None else env
    if src.get(COUNTS_ENV) == "0":
        return ""
    try:
        if db_path_fn is None:
            from aelfrice.db_paths import db_path as _db_path
            p = _db_path()
        else:
            p = db_path_fn()
        if not p.exists():
            return ""
        from aelfrice.models import EDGE_POTENTIALLY_STALE, EDGE_WRITER_ONBOARD
        from aelfrice.store import read_only_uri

        conn = sqlite3.connect(read_only_uri(str(p)), uri=True)
        try:
            belief_cols = {
                row[1] for row in conn.execute("PRAGMA table_info(beliefs)")
            }
            edge_cols = {
                row[1] for row in conn.execute("PRAGMA table_info(edges)")
            }
            has_valid_to = "valid_to" in belief_cols
            if "lock_expires_at" in belief_cols:
                now_iso = (
                    now if now is not None
                    else datetime.now(timezone.utc).isoformat()
                )
                l0 = conn.execute(
                    _L0_EXPIRY_SQL[has_valid_to], (now_iso,),
                ).fetchone()[0]
                l1 = conn.execute(
                    _L1_EXPIRY_SQL[has_valid_to], (now_iso,),
                ).fetchone()[0]
            else:
                l0 = conn.execute(_L0_LEGACY_SQL[has_valid_to]).fetchone()[0]
                l1 = conn.execute(_L1_LEGACY_SQL[has_valid_to]).fetchone()[0]
            has_edge_log = (
                conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'edge_log'"
                ).fetchone()
                is not None
            )
            stale_dsts: set[str] = set()
            if has_edge_log:
                log_cols = {row[1] for row in conn.execute("PRAGMA table_info(edge_log)")}
                stale_dsts.update(
                    _query_stale_dsts(
                        conn,
                        _EDGE_LOG_STALE_SQL,
                        has_writer="writer" in log_cols,
                        has_valid_to=has_valid_to,
                        edge_type=EDGE_POTENTIALLY_STALE,
                        writer_onboard=EDGE_WRITER_ONBOARD,
                    )
                )
            # Also include any unmigrated legacy POTENTIALLY_STALE rows in `edges`
            # (deduped by dst) so stale counts never drop mid-upgrade.
            stale_dsts.update(
                _query_stale_dsts(
                    conn,
                    _EDGES_STALE_SQL,
                    has_writer="writer" in edge_cols,
                    has_valid_to=has_valid_to,
                    edge_type=EDGE_POTENTIALLY_STALE,
                    writer_onboard=EDGE_WRITER_ONBOARD,
                )
            )
            stale = len(stale_dsts)
        finally:
            conn.close()
    except (sqlite3.Error, OSError, ImportError):
        return ""
    if l0 == 0 and l1 == 0:
        return ""
    parts = [f"L0={l0}", f"L1={l1}"]
    if stale > 0:
        parts.append(f"?={stale}")
    return f"aelf {' '.join(parts)}"


def render(*, host: str = "claude") -> str:
    """Read the cache and return the statusline snippet.

    Composition: `[upgrade-snippet-with-separator][count-badges]`.
    Either or both may be empty. When the upgrade snippet is present
    it carries its own trailing ' │ '; when only counts are present
    the output has no leading separator.
    """
    upgrade = format_snippet(read_cache(), host=host)
    counts = _count_badges()
    return upgrade + counts
