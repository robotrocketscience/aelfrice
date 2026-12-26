"""SQLite-backed store for Beliefs and Edges, with FTS5 full-text search.

Stdlib-only (sqlite3). WAL journal mode for concurrent reads. FTS5 virtual
table mirrors `beliefs.content` for keyword retrieval.

`propagate_valence` lives here so v0.1.0 stays a small module set.
Broker-confidence attenuation: each hop through an intermediate belief is
dampened by that belief's alpha/(alpha+beta), so low-confidence brokers
absorb propagation rather than amplify it.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import re
import secrets
import sqlite3
import sys
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import (
    IO,
    TYPE_CHECKING,
    Any,
    Callable,
    Final,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
    TypeVar,
    cast,
)

if TYPE_CHECKING:
    # #1126 belief categories. Imported lazily at runtime inside the
    # category store methods (the module is pure stdlib and does not
    # import store, so there is no cycle); the TYPE_CHECKING import is
    # only so the forward-ref return annotations resolve under pyright.
    from aelfrice.category import Category
    # The #435 doc-linker anchor type, for the same reason (#2023).
    from aelfrice.doc_linker_types import DocAnchor

from aelfrice.config_discovery import discover_config, hook_workspace

from aelfrice.models import (
    ANCHOR_TEXT_MAX_LEN,
    AUTO_WONDER_GENERATOR_FAMILY,
    ANCHOR_TEXT_MAX_LEN,
    BELIEF_SCOPE_PROJECT,
    BELIEF_SCOPE_USER,
    BELIEF_SPECULATIVE,
    BELIEF_TYPES,
    CORE_GATE_ORIGIN_SESSION_END,
    CORROBORATION_EPISODE_GAP_SECONDS,
    CORROBORATION_MIN_EPISODES,
    DEFAULT_LOCK_TIER,
    FEEDBACK_SOURCE_LOCK_EXPIRE,
    FEEDBACK_SOURCE_LOCK_RETIRE,
    LOCK_NONE,
    LOCK_TIERS,
    LOCK_USER,
    CORROBORATION_SOURCE_CONSOLIDATION_MIGRATION,
    CORROBORATION_SOURCE_TYPES,
    CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
    CORROBORATION_SPEAKER_USER,
    CORROBORATION_SPEAKERS,
    CORROBORATION_SOURCE_WONDER_INGEST,
    CORROBORATION_SOURCE_COMMIT_INGEST,
    CORROBORATION_SOURCES_NON_ASSERTING,
    CORROBORATION_SOURCES_USER_EXPLICIT,
    EDGE_DERIVED_FROM,
    EDGE_POTENTIALLY_STALE,
    EDGE_RELATES_TO,
    EDGE_SUPERSEDES,
    EDGE_VALENCE,
    EDGE_WRITER_ONBOARD,
    EXPOSURE_ONLY_FEEDBACK_SOURCES,
    FEEDBACK_SOURCE_REASSERT_REVIVE,
    ORIGIN_SPECULATIVE,
    ORIGIN_USER_STATED,
    ORIGIN_USER_TRANSCRIPT,
    ORIGIN_USER_VALIDATED,
    INGEST_SOURCE_GIT,
    INGEST_SOURCE_KINDS,
    INGEST_SOURCE_LEGACY_UNKNOWN,
    INGEST_SOURCE_TRANSCRIPT,
    ONBOARD_STATE_COMPLETED,
    ONBOARD_STATE_PENDING,
    ORIGIN_RETRIEVAL_PRIORITY,
    ORIGIN_RETRIEVAL_PRIORITY_DEFAULT,
    RETENTION_CLASSES,
    RETENTION_UNKNOWN,
    SUPPORT_EVIDENCE_KINDS,
    CORE_GATE_ORIGIN_DOCTOR,
    TRIGGER_PROPOSAL_PENDING,
    TRIGGER_PROPOSAL_STATUSES,
    Belief,
    CoreGateBatch,
    CoreGateBatchItem,
    Edge,
    EdgeLogEntry,
    FeedbackEvent,
    LockTriggerProposal,
    OnboardSession,
    PhantomLifecycleCounts,
    Session,
    SupportEvidence,
    validate_belief_scope,
)
from aelfrice.meta_beliefs import (
    MetaBeliefState,
    SignalPosterior,
    apply_evidence,
    decay_toward_default,
    encode_signal_weights,
    is_valid_signal_class,
    parse_signal_weights,
    prior_alpha_beta,
)
from aelfrice.ulid import ulid

# --- v2.x view-flip gate --------------------------------------------------
#
# When AELFRICE_WRITE_LOG_AUTHORITATIVE is on, `beliefs` becomes a
# materialized view of `ingest_log` and direct `insert_belief()` calls
# from outside the allowlist raise. The flag itself was wired in
# derivation_worker.is_write_log_authoritative (#265 PR-A); store reads
# os.environ inline to avoid a circular import (worker depends on store).
#
# Allowlist matches the ratification on PR #478:
#   - aelfrice.derivation_worker  — the single canonical writer
#   - aelfrice.wonder.simulator   — synthetic corpus seeder (test fixture)
#   - aelfrice.benchmark          — benchmarking fixtures
#   - aelfrice.migrate            — v1→v2 store migration; legacy_unknown
#                                    rows are emitted by the migration tool
#                                    itself, not through ingest_log
#
# Anything outside the allowlist must go through
# `record_ingest` + `run_worker` so the write trail starts on the log.

# #1096: a bare issue/PR number ("#879", "879") is a transient grounding
# token; an identifier with letters is a durable symbol. Used by
# `entity_persistence_scores`.
_BARE_NUMBER_RE: Final[re.Pattern[str]] = re.compile(r"^#?\d+$")


def _is_belief_current_graph(
    belief_id: str,
    get_state: Callable[[str], tuple[bool, bool] | None],
    get_predecessors: Callable[[str], Iterable[str]],
) -> bool:
    """Return True iff `belief_id` is live and not superseded by another live belief.

    `get_state(id)` returns `(is_live, is_locked)` or `None` when absent.
    `get_predecessors(id)` yields `src` ids of active `SUPERSEDES` edges
    pointing at `id`. A path from `belief_id` back to itself does not
    count, and a locked belief counts as reached only by a live locked
    belief.
    """
    state = get_state(belief_id)
    if state is None:
        return False
    is_live, is_locked = state
    if not is_live:
        return False

    visited: set[str] = {belief_id}
    queue: deque[str] = deque([belief_id])
    while queue:
        cur = queue.popleft()
        for src in get_predecessors(cur):
            if src in visited:
                continue
            visited.add(src)
            src_state = get_state(src)
            if src_state is not None:
                src_live, src_locked = src_state
                if src_live and (not is_locked or src_locked):
                    return False
            queue.append(src)
    return True


def _supersedes_cycle_nodes(
    supersedes_edges: Sequence[tuple[str, str]],
) -> set[str]:
    """Return every vertex on a directed cycle of length >= 1."""
    adj: dict[str, list[str]] = {}
    rev: dict[str, list[str]] = {}
    vertices: set[str] = set()
    cycle_nodes: set[str] = set()
    for src, dst in supersedes_edges:
        vertices.add(src)
        vertices.add(dst)
        adj.setdefault(src, []).append(dst)
        rev.setdefault(dst, []).append(src)
        if src == dst:
            cycle_nodes.add(src)

    visited: set[str] = set()
    order: list[str] = []
    for start in sorted(vertices):
        if start in visited:
            continue
        stack: list[tuple[str, bool]] = [(start, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                order.append(node)
                continue
            if node in visited:
                continue
            visited.add(node)
            stack.append((node, True))
            for nxt in adj.get(node, ()):
                if nxt not in visited:
                    stack.append((nxt, False))

    visited_rev: set[str] = set()
    for start in reversed(order):
        if start in visited_rev:
            continue
        scc: list[str] = []
        stack2 = [start]
        visited_rev.add(start)
        while stack2:
            node = stack2.pop()
            scc.append(node)
            for prev in rev.get(node, ()):
                if prev not in visited_rev:
                    visited_rev.add(prev)
                    stack2.append(prev)
        if len(scc) >= 2:
            cycle_nodes.update(scc)
    return cycle_nodes


def analyze_supersession_graph(
    belief_states: Mapping[str, tuple[bool, bool]],
    supersedes_edges: Sequence[tuple[str, str]],
) -> tuple[int, int, int]:
    """Compute doctor's three supersession counts (#2050).

    `belief_states` maps `belief_id -> (is_live, is_locked)`.
    Returns `(cycle_beliefs, multi_superseded_beliefs, locked_reached_by_unlocked)`.
    """
    adj: dict[str, list[str]] = {}
    rev: dict[str, list[str]] = {}
    for src, dst in supersedes_edges:
        adj.setdefault(src, []).append(dst)
        rev.setdefault(dst, []).append(src)

    cycle_nodes = _supersedes_cycle_nodes(supersedes_edges)
    cycle_beliefs = len(cycle_nodes & set(belief_states))

    current_ids = {
        bid
        for bid in belief_states
        if _is_belief_current_graph(
            bid, belief_states.get, lambda nid: rev.get(nid, ()),
        )
    }

    direct_current_superseding: dict[str, set[str]] = {}
    for src, dst in supersedes_edges:
        if src != dst and src in current_ids:
            direct_current_superseding.setdefault(dst, set()).add(src)
    multi_superseded_beliefs = sum(
        1
        for dst, srcs in direct_current_superseding.items()
        if dst in belief_states and len(srcs) >= 2
    )

    reached_from_unlocked: set[str] = set()
    queue: deque[str] = deque()
    for bid, (is_live, is_locked) in belief_states.items():
        if is_live and not is_locked:
            for nxt in adj.get(bid, ()):
                if nxt not in reached_from_unlocked:
                    reached_from_unlocked.add(nxt)
                    queue.append(nxt)
    while queue:
        cur = queue.popleft()
        for nxt in adj.get(cur, ()):
            if nxt not in reached_from_unlocked:
                reached_from_unlocked.add(nxt)
                queue.append(nxt)
    locked_reached_by_unlocked = sum(
        1
        for bid in reached_from_unlocked
        if belief_states.get(bid) == (True, True)
    )

    return (
        cycle_beliefs,
        multi_superseded_beliefs,
        locked_reached_by_unlocked,
    )

# #1946: the `raw_meta` keys of an `ingest_log` row whose text a hard
# delete cleared. `delete_belief` empties `raw_text` and replaces
# `raw_meta` with exactly these two keys once no belief the row derived
# still exists. `replay` skips such a row, and `lock_gaps` reads the
# hash to match a deleted lock to a failed lock request; it spells the
# key as a literal, which a test pins to this one.
INGEST_META_PURGED_AT: Final[str] = "purged_at"
INGEST_META_PURGED_SHA256: Final[str] = "raw_text_sha256"

_SCRUBBER_AUTOMATON_THRESHOLD: Final[int] = 8


class _StringScrubber:
    """Linear-time multi-pattern substring matcher and redactor (#1984)."""

    def __init__(self, patterns: Sequence[str]) -> None:
        unique: list[str] = []
        seen: set[str] = set()
        for pat in patterns:
            if pat and pat not in seen:
                seen.add(pat)
                unique.append(pat)
        self._patterns: tuple[str, ...] = tuple(unique)
        self._long_patterns: tuple[str, ...] = tuple(
            p for p in unique if len(p) > ANCHOR_TEXT_MAX_LEN
        )
        self._use_automaton: bool = len(unique) > _SCRUBBER_AUTOMATON_THRESHOLD
        self._goto: list[dict[str, int]] = []
        self._fail: list[int] = []
        self._out: list[list[int]] = []
        if self._use_automaton:
            self._build_automaton()

    def _build_automaton(self) -> None:
        goto: list[dict[str, int]] = [{}]
        fail: list[int] = [0]
        out: list[list[int]] = [[]]
        for idx, pat in enumerate(self._patterns):
            state = 0
            for ch in pat:
                nxt = goto[state].get(ch)
                if nxt is None:
                    nxt = len(goto)
                    goto[state][ch] = nxt
                    goto.append({})
                    fail.append(0)
                    out.append([])
                state = nxt
            out[state].append(idx)

        q: deque[int] = deque()
        for nxt in goto[0].values():
            fail[nxt] = 0
            q.append(nxt)
        while q:
            u = q.popleft()
            for ch, v in goto[u].items():
                f = fail[u]
                while f != 0 and ch not in goto[f]:
                    f = fail[f]
                fail[v] = goto[f].get(ch, 0)
                if out[fail[v]]:
                    out[v].extend(out[fail[v]])
                q.append(v)

        self._goto = goto
        self._fail = fail
        self._out = out

    def matched_texts(self, texts: Iterable[str]) -> set[str]:
        """Return all patterns that appear as a substring in `texts`."""
        if not self._patterns:
            return set()
        matched_ids: set[int] = set()
        total = len(self._patterns)
        if not self._use_automaton:
            remaining = set(range(total))
            for text in texts:
                if not remaining:
                    break
                for idx in list(remaining):
                    if self._patterns[idx] in text:
                        matched_ids.add(idx)
                        remaining.remove(idx)
        else:
            goto = self._goto
            fail = self._fail
            out = self._out
            for text in texts:
                if len(matched_ids) == total:
                    break
                state = 0
                for ch in text:
                    while state != 0 and ch not in goto[state]:
                        state = fail[state]
                    state = goto[state].get(ch, 0)
                    if out[state]:
                        matched_ids.update(out[state])
        return {self._patterns[idx] for idx in matched_ids}

    def contains_any(self, text: str) -> bool:
        """True if `text` contains any pattern (or is a full-length truncated prefix)."""
        if not self._patterns or not text:
            return False
        if len(text) == ANCHOR_TEXT_MAX_LEN and any(
            p.startswith(text) for p in self._long_patterns
        ):
            return True
        if not self._use_automaton:
            return any(p in text for p in self._patterns)
        goto = self._goto
        fail = self._fail
        out = self._out
        state = 0
        for ch in text:
            while state != 0 and ch not in goto[state]:
                state = fail[state]
            state = goto[state].get(ch, 0)
            if out[state]:
                return True
        return False

    def _find_spans(self, text: str) -> list[tuple[int, int]]:
        raw_spans: list[tuple[int, int]] = []
        if not self._use_automaton:
            for pat in self._patterns:
                plen = len(pat)
                start = 0
                while True:
                    pos = text.find(pat, start)
                    if pos < 0:
                        break
                    raw_spans.append((pos, pos + plen))
                    start = pos + 1
        else:
            goto = self._goto
            fail = self._fail
            out = self._out
            patterns = self._patterns
            state = 0
            for pos, ch in enumerate(text):
                while state != 0 and ch not in goto[state]:
                    state = fail[state]
                state = goto[state].get(ch, 0)
                if out[state]:
                    end = pos + 1
                    for idx in out[state]:
                        raw_spans.append((end - len(patterns[idx]), end))
        if not raw_spans:
            return []
        raw_spans.sort()
        merged: list[tuple[int, int]] = [raw_spans[0]]
        for s, e in raw_spans[1:]:
            prev_s, prev_e = merged[-1]
            if s <= prev_e:
                merged[-1] = (prev_s, max(prev_e, e))
            else:
                merged.append((s, e))
        return merged

    def scrub_anchor(self, text: str) -> str | None:
        """Remove all pattern occurrences from an edge `anchor_text`."""
        if not self._patterns or not text:
            return text
        if len(text) == ANCHOR_TEXT_MAX_LEN and any(
            p.startswith(text) for p in self._long_patterns
        ):
            return None
        spans = self._find_spans(text)
        if not spans:
            return text
        parts: list[str] = []
        cursor = 0
        for s, e in spans:
            if cursor < s:
                parts.append(text[cursor:s])
            cursor = e
        if cursor < len(text):
            parts.append(text[cursor:])
        cleaned = "".join(parts).strip()
        return cleaned if cleaned else None

_ENV_WRITE_LOG_AUTHORITATIVE: Final[str] = "AELFRICE_WRITE_LOG_AUTHORITATIVE"
_WLAUTH_TRUTHY: Final[frozenset[str]] = frozenset({"1", "true", "yes", "on"})

INSERT_BELIEF_ALLOWLIST: Final[frozenset[str]] = frozenset({
    "aelfrice.derivation_worker",
    "aelfrice.wonder.simulator",
    "aelfrice.wonder.lifecycle",
    "aelfrice.benchmark",
    "aelfrice.migrate",
})


class WriteLogAuthorityViolation(RuntimeError):
    """Raised when `MemoryStore.insert_belief` is called from outside
    `INSERT_BELIEF_ALLOWLIST` while `AELFRICE_WRITE_LOG_AUTHORITATIVE`
    is on. Indicates a code path that would write to `beliefs` without
    a corresponding `ingest_log` row — the write trail invariant the
    v2.x view-flip is designed to enforce.

    Resolution: route the caller through `record_ingest` + `run_worker`
    instead of calling `insert_belief` directly. Or, if the caller is a
    legitimate fixture/migration site, add it to `INSERT_BELIEF_ALLOWLIST`
    after design review.
    """


class CommitTripleRestoreConflictError(RuntimeError):
    """Raised when restoring a commit-triple undo snapshot collides with a
    differing row written after cleanup (#2051).

    The transaction rolls back and the undo snapshot table is preserved so no
    saved rows are discarded silently.
    """


class CoreGateAcceptRefused(ValueError):
    """`MemoryStore.accept_core_gate_batch` refused a batch (#1638).

    Raised for an unknown batch, a batch already accepted, a batch
    emitted under another classifier version, or labels that do not
    cover exactly the batch's indexes. The refusal is raised inside the
    accept transaction, so nothing the call would have written lands.
    """


class ReadOnlyStoreUnavailable(RuntimeError):
    """A read-only handle could not be opened against an existing store.

    #1416. `read_only=True` opens the file `mode=ro`, which is necessary
    but not sufficient: a WAL-mode database needs its `-shm` shared-memory
    sidecar, and SQLite creates that file in the database's *directory*.
    When the directory is not writable and no usable `-shm`/`-wal` pair is
    already there, even a `SELECT` fails with `SQLITE_READONLY_DIRECTORY`.

    The alternative SQLite offers — `immutable=1` — is deliberately not
    taken: it promises the engine the file never changes, and an aelfrice
    store can be written at any moment by a hook running outside the
    sandbox that protected the directory. A reader that made that promise
    could return silently stale or torn results. Refusing loudly is the
    honest outcome, so this carries an actionable message instead.
    """


class StoreSchemaTooOld(ReadOnlyStoreUnavailable):
    """The store predates a table the read surface needs (#1416 AC4).

    A read-only handle runs no DDL and no migration by construction, so a
    store written by an older binary is read at whatever shape it has.
    Without this check the shortfall surfaced as a bare
    `sqlite3.OperationalError: no such table: edges` from whichever
    query happened to run first — `aelf status` died in `count_edges`,
    four call frames from the open — which is the same traceback class
    #1416 was filed about, merely relocated.

    A subclass of `ReadOnlyStoreUnavailable` so the CLI's existing
    handler turns it into one actionable line rather than a traceback.
    """


#: Tables that at least one observational command cannot run without.
#: **Measured, not assumed** (#1416): each of the 24 tables `_SCHEMA`
#: creates was dropped in turn from a copy of a seeded store, which was
#: then opened `read_only=True` and driven through `search`, `status`,
#: `locked`, `speculative`, `core`, `stale`, `feed`, `introspect` and
#: `graph`. These seven are the tables whose absence raised; the other
#: seventeen — `exploration_events`, `ingest_log`, `sessions`,
#: `belief_touches`, … — are untouched by every one of those commands,
#: and refusing to read a store that merely lacks one of them would be a
#: gratuitous denial of the very service #1416 asks for.
#:
#: Tables only. Columns added by later `ALTER TABLE` migrations are NOT
#: covered, so a store old enough to be missing a *column* still reaches
#: the query that needs it; closing that would mean pinning the expected
#: column set of every table, and no such drift has been observed.
READ_ONLY_REQUIRED_TABLES: Final[frozenset[str]] = frozenset({
    "beliefs",
    "beliefs_fts",
    "belief_corroborations",
    "belief_entities",
    "edges",
    "feedback_history",
    "schema_meta",
})


def is_readonly_open_failure(exc: BaseException) -> bool:
    """True for the SQLite errors that mean "this store is not writable".

    Keys on `sqlite_errorname` (`SQLITE_READONLY*`, `SQLITE_CANTOPEN*`)
    rather than message text, and falls back to a substring probe only
    when the attribute is absent, so a translated or reworded message
    cannot silently turn a permission failure into a crash.

    Public rather than underscored because `db_paths.open_store_for_read`
    is the caller that decides whether to fall back to `mode=ro`, and the
    decision must be made from the *same* predicate the read-only open
    itself uses — a second copy would drift.
    """
    name = getattr(exc, "sqlite_errorname", "") or ""
    if name.startswith(("SQLITE_READONLY", "SQLITE_CANTOPEN")):
        return True
    if name:
        return False
    text = str(exc).lower()
    return "readonly" in text or "unable to open database file" in text


from aelfrice.config_discovery import (
    _file_uri as _file_uri,
    read_only_uri as read_only_uri,
)


def _is_unc_path(path: str, *, windows: bool | None = None) -> bool:
    """Whether `path` is a Windows UNC path, `\\\\server\\share\\...`.

    `windows` defaults to whether this is Windows; tests pass it to check
    either answer on any platform.
    """
    if not (os.name == "nt" if windows is None else windows):
        return False
    from pathlib import PureWindowsPath

    return PureWindowsPath(path).drive.startswith("\\\\")


def _is_write_log_authoritative_inline() -> bool:
    """Inline reader to avoid the store→derivation_worker→store cycle."""
    raw = os.environ.get(_ENV_WRITE_LOG_AUTHORITATIVE)
    if raw is None:
        return False
    return raw.strip().lower() in _WLAUTH_TRUTHY


def _check_insert_belief_authority() -> None:
    """Stack-walk gate for `insert_belief`.

    No-op when the flag is off (production default at this commit).
    When on, walks frames until it finds one outside `aelfrice.store`,
    then checks that frame's module against `INSERT_BELIEF_ALLOWLIST`.
    Raises `WriteLogAuthorityViolation` on a non-allowlisted caller.

    `insert_or_corroborate` calls `insert_belief` internally; the walk
    skips over `aelfrice.store` frames so the *true* caller (the worker
    or another module) is what gets checked.
    """
    if not _is_write_log_authoritative_inline():
        return
    frame = inspect.currentframe()
    if frame is None:  # platforms without frame inspection
        return
    # Skip our own frame plus any aelfrice.store frames (insert_belief,
    # insert_or_corroborate, …). The first non-store frame is the
    # true caller.
    caller = frame.f_back
    while caller is not None:
        mod = caller.f_globals.get("__name__", "")
        if not mod.startswith("aelfrice.store"):
            if mod in INSERT_BELIEF_ALLOWLIST:
                return
            raise WriteLogAuthorityViolation(
                f"insert_belief() called from {mod!r}; not in "
                f"INSERT_BELIEF_ALLOWLIST {sorted(INSERT_BELIEF_ALLOWLIST)}. "
                f"With AELFRICE_WRITE_LOG_AUTHORITATIVE on, only the "
                f"derivation worker and three allowlisted fixture/"
                f"migration modules may write to `beliefs` directly; "
                f"all other callers must go through "
                f"`record_ingest` + `run_worker`."
            )
        caller = caller.f_back
    # No non-store frame found (shouldn't happen in practice). Fail
    # closed — the caller is opaque, treat it as a violation.
    raise WriteLogAuthorityViolation(
        "insert_belief() called from an opaque caller; could not "
        "identify the calling module while the write-log gate is on."
    )


# --- Schema ---------------------------------------------------------------

_SCHEMA: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS beliefs (
        id                  TEXT PRIMARY KEY,
        content             TEXT NOT NULL,
        content_hash        TEXT NOT NULL UNIQUE,
        alpha               REAL NOT NULL,
        beta                REAL NOT NULL,
        type                TEXT NOT NULL,
        lock_level          TEXT NOT NULL,
        locked_at           TEXT,
        created_at          TEXT NOT NULL,
        last_retrieved_at   TEXT,
        session_id          TEXT,
        origin              TEXT NOT NULL DEFAULT 'unknown',
        -- #290: orthogonal-to-type retention axis. CHECK constraint
        -- enforces the four-value enum on fresh stores; migrated
        -- stores rely on the python-side RETENTION_CLASSES frozenset
        -- for validation (ALTER TABLE ADD COLUMN can't carry the
        -- CHECK across SQLite versions reliably). 'unknown' is the
        -- migration default; new writes pick one of the three live
        -- values per docs/design/historical/belief_retention_class.md § 2 defaults.
        retention_class     TEXT NOT NULL DEFAULT 'unknown'
            CHECK (retention_class IN ('fact', 'snapshot', 'transient', 'unknown')),
        -- #1016-B layered locks. Orthogonal to lock_level; only
        -- meaningful when lock_level='user'. CHECK enforces the enum on
        -- fresh stores; migrated stores rely on the python-side
        -- LOCK_TIERS frozenset (ALTER ADD COLUMN can't carry the CHECK
        -- reliably). Default 'frozen' = pre-#1016 always-verbatim.
        lock_tier           TEXT NOT NULL DEFAULT 'frozen'
            CHECK (lock_tier IN ('frozen', 'reference')),
        -- #1314 time-boxed locks. Absolute ISO-8601 UTC expiry;
        -- NULL = no expiry = the permanent lock. Only meaningful when
        -- lock_level='user'. Never read as a predicate: the open-time
        -- sweep materialises expiry by flipping due rows to
        -- lock_level='none', so the ~15 existing lock_level reads stay
        -- correct unchanged. Retained after the flip as the audit trace
        -- of why the belief is unlocked, so non-NULL does NOT imply
        -- "still locked". No CHECK — nothing to enumerate, and ALTER
        -- ADD COLUMN cannot carry one reliably anyway.
        lock_expires_at     TEXT,
        -- #2043 (IB-29) lock triggers. Canonical JSON of prompt-word /
        -- next-action triggers. NULL = unconditional lock.
        lock_trigger        TEXT,
        -- #1959 project/path filter for user-scope locks. Canonical JSON
        -- of repository names / path prefixes. NULL = global (every repo).
        lock_project        TEXT,
        -- #1964 subagent report capture. Subagent type that produced
        -- this belief (e.g. 'Explore', 'research'), or NULL otherwise.
        agent_type          TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS edges (
        src         TEXT NOT NULL,
        dst         TEXT NOT NULL,
        type        TEXT NOT NULL,
        weight      REAL NOT NULL,
        anchor_text TEXT,
        writer      TEXT,
        PRIMARY KEY (src, dst, type)
    )
    """,
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS beliefs_fts
    USING fts5(id UNINDEXED, content, tokenize='porter unicode61')
    """,
    """
    CREATE TABLE IF NOT EXISTS feedback_history (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        belief_id   TEXT NOT NULL,
        valence     REAL NOT NULL,
        source      TEXT NOT NULL,
        created_at  TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS onboard_sessions (
        session_id      TEXT PRIMARY KEY,
        repo_path       TEXT NOT NULL,
        state           TEXT NOT NULL,
        candidates_json TEXT NOT NULL,
        created_at      TEXT NOT NULL,
        completed_at    TEXT,
        pairs_json      TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS sessions (
        id              TEXT PRIMARY KEY,
        started_at      TEXT NOT NULL,
        completed_at    TEXT,
        model           TEXT,
        project_context TEXT
    )
    """,
    # v1.3.0 entity-index (L2.5 retrieval). One row per (belief, entity
    # span). Composite PK permits the same entity_lower to appear in
    # one belief at distinct span_starts (e.g. a file path mentioned
    # twice). Indexes cover the three lookup patterns: entity → beliefs
    # (hot path), belief → entities (refresh / debug), and kind filters
    # (future kind-weighted ranker). Additive: forward-compatible with
    # v1.0/v1.1/v1.2 stores per docs/design/entity_index.md § Migration story.
    """
    CREATE TABLE IF NOT EXISTS belief_entities (
        belief_id    TEXT NOT NULL,
        entity_lower TEXT NOT NULL,
        entity_raw   TEXT NOT NULL,
        kind         TEXT NOT NULL,
        span_start   INTEGER NOT NULL,
        span_end     INTEGER NOT NULL,
        PRIMARY KEY (belief_id, entity_lower, span_start)
    )
    """,
    # v1.3.0 schema_meta. Single-row registry of one-shot migrations
    # that need to be tracked across opens (currently: the entity-index
    # backfill flag). Key/value to keep the schema generic. Values are
    # ISO timestamps (or empty strings) — no booleans across SQLite.
    """
    CREATE TABLE IF NOT EXISTS schema_meta (
        key   TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )
    """,
    # v1.5.0 belief_corroborations (#190). Records each re-ingest of
    # content whose content_hash already exists in `beliefs`. The
    # canonical belief row is unchanged; this table makes re-assertions
    # observable as a first-class signal without disturbing the
    # existing dedup contract. ON DELETE CASCADE removes corroboration
    # rows when a belief is deleted (rare; covered for hygiene).
    # NOTE: belief_id is TEXT NOT NULL (not INTEGER) because beliefs.id
    # is TEXT PRIMARY KEY in this codebase; the spec sketch said INTEGER
    # but that was adapted to match the actual schema.
    """
    CREATE TABLE IF NOT EXISTS belief_corroborations (
        id                INTEGER PRIMARY KEY AUTOINCREMENT,
        belief_id         TEXT    NOT NULL REFERENCES beliefs(id) ON DELETE CASCADE,
        ingested_at       TEXT    NOT NULL,
        source_type       TEXT    NOT NULL,
        session_id        TEXT,
        source_path_hash  TEXT,
        speaker           TEXT
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_belief_corroborations_belief_id "
    "ON belief_corroborations(belief_id)",
    # v1.6.0 deferred_feedback_queue (#191). One row per surfaced
    # belief from `retrieve()`; processed by the `aelf sweep-feedback`
    # CLI subcommand after T_grace elapses. status transitions:
    # 'enqueued' -> 'applied' (no contradiction in grace window) or
    # 'cancelled' (explicit feedback / contradiction within grace).
    # event_type is open-ended so future signals (search exposure,
    # reads) can ride the same sweeper. ON DELETE CASCADE
    # keeps the queue consistent if a belief is deleted.
    """
    CREATE TABLE IF NOT EXISTS deferred_feedback_queue (
        id           INTEGER PRIMARY KEY AUTOINCREMENT,
        belief_id    TEXT    NOT NULL REFERENCES beliefs(id) ON DELETE CASCADE,
        enqueued_at  TEXT    NOT NULL,
        event_type   TEXT    NOT NULL,
        applied_at   TEXT,
        status       TEXT    NOT NULL DEFAULT 'enqueued'
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_dfq_status_enq "
    "ON deferred_feedback_queue(status, enqueued_at)",
    "CREATE INDEX IF NOT EXISTS idx_dfq_belief "
    "ON deferred_feedback_queue(belief_id)",
    "CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(src)",
    "CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst)",
    "CREATE INDEX IF NOT EXISTS idx_feedback_belief ON feedback_history(belief_id)",
    "CREATE INDEX IF NOT EXISTS idx_onboard_state ON onboard_sessions(state)",
    "CREATE INDEX IF NOT EXISTS idx_belief_entities_lower "
    "ON belief_entities(entity_lower)",
    "CREATE INDEX IF NOT EXISTS idx_belief_entities_belief "
    "ON belief_entities(belief_id)",
    "CREATE INDEX IF NOT EXISTS idx_belief_entities_kind "
    "ON belief_entities(kind)",
    # v1.5.0 #204 forward-compat for v3 federation. One row per
    # (belief, scope) so each belief carries a version vector
    # `{scope_id: counter}`. SQLite-idiomatic sidecar table beats
    # the JSON-column alternative because we never need to filter
    # in WHERE on individual scope counters; the rows are
    # accumulated locally and consumed by federation reconcile
    # (which lands at v3, not now).
    """
    CREATE TABLE IF NOT EXISTS belief_versions (
        belief_id TEXT NOT NULL,
        scope_id  TEXT NOT NULL,
        counter   INTEGER NOT NULL,
        PRIMARY KEY (belief_id, scope_id)
    )
    """,
    # Edge version vectors. Edges have a composite key
    # `(src, dst, type)` per the v1.0 schema; the version sidecar
    # mirrors that.
    """
    CREATE TABLE IF NOT EXISTS edge_versions (
        src       TEXT NOT NULL,
        dst       TEXT NOT NULL,
        type      TEXT NOT NULL,
        scope_id  TEXT NOT NULL,
        counter   INTEGER NOT NULL,
        PRIMARY KEY (src, dst, type, scope_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_belief_versions_belief "
    "ON belief_versions(belief_id)",
    "CREATE INDEX IF NOT EXISTS idx_edge_versions_edge "
    "ON edge_versions(src, dst, type)",
    # v2.0 #205 ingest_log. Append-only record of every raw input
    # that produced a belief or edge. Parallel-write for v2.0 first
    # slice; not yet authoritative. Spec: docs/design/write-log-as-truth.md.
    # `id` is a Crockford base32 ULID (26 chars) — lexicographic sort
    # equals time sort. `raw_meta`, `derived_belief_ids`, and
    # `derived_edge_ids` are JSON-encoded strings (TEXT) because
    # SQLite has no native JSON type and we never filter in WHERE
    # on their interior; access is read-then-deserialize. The
    # `(source_kind, source_path)` index covers the spec's required
    # O(log n) (source_path, raw_text) lookup. `classifier_version` and
    # `rule_set_hash` (#1658) name the ingest classifier rules a row was
    # written under: `classification_core.INGEST_CLASSIFIER_VERSION` and
    # `classification_core.rule_set_hash()`, stamped by every production
    # `record_ingest` call. NULL means the row predates #1658, is a
    # synthesized `legacy_unknown` row, or the digest could not be
    # computed; derive() and replay do not read
    # either column. Not core_gate.CLASSIFIER_VERSION (#1638).
    """
    CREATE TABLE IF NOT EXISTS ingest_log (
        id                 TEXT PRIMARY KEY,
        ts                 TEXT NOT NULL,
        source_kind        TEXT NOT NULL,
        source_path        TEXT,
        raw_text           TEXT NOT NULL,
        raw_meta           TEXT,
        derived_belief_ids TEXT,
        derived_edge_ids   TEXT,
        classifier_version TEXT,
        rule_set_hash      TEXT,
        session_id         TEXT
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_ingest_log_source "
    "ON ingest_log(source_kind, source_path)",
    "CREATE INDEX IF NOT EXISTS idx_ingest_log_session "
    "ON ingest_log(session_id)",
    # v2.0 #205 ingest_log version vectors. Mirrors the #204 pattern
    # so federation reconcile (v3) treats log rows as first-class
    # replication units. Local-write rule applies: vv[local_scope] +=
    # 1 on every record_ingest. Backfill stamps {local_scope: 1} on
    # every pre-existing log row at first v2.0 open.
    """
    CREATE TABLE IF NOT EXISTS log_versions (
        log_id   TEXT NOT NULL,
        scope_id TEXT NOT NULL,
        counter  INTEGER NOT NULL,
        PRIMARY KEY (log_id, scope_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_log_versions_log "
    "ON log_versions(log_id)",
    # v2.0 #435 doc linker. One row per (belief, doc_uri). PK gives
    # idempotency on re-ingest of the same belief from the same source.
    # ON DELETE CASCADE removes rows when a belief is hard-deleted (#440)
    # — anchors are a derived projection of belief origin, not an audit
    # trail (belief_corroborations #190 is the audit-trail sibling).
    # `created_at` is REAL (unix seconds) — the linker is hot enough that
    # we want numeric ordering rather than ISO-string comparison.
    """
    CREATE TABLE IF NOT EXISTS belief_documents (
        belief_id     TEXT NOT NULL,
        doc_uri       TEXT NOT NULL,
        anchor_type   TEXT NOT NULL CHECK (anchor_type IN ('ingest', 'manual', 'derived')),
        position_hint TEXT,
        created_at    REAL NOT NULL,
        PRIMARY KEY (belief_id, doc_uri),
        FOREIGN KEY (belief_id) REFERENCES beliefs(id) ON DELETE CASCADE
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_belief_documents_belief_id "
    "ON belief_documents(belief_id)",
    "CREATE INDEX IF NOT EXISTS idx_belief_documents_doc_uri "
    "ON belief_documents(doc_uri)",
    # v3.x #755 (umbrella #480): adaptive meta-belief layer.
    # `meta_beliefs` stores per-meta-belief configuration; the actual
    # Beta-Bernoulli sub-posteriors live in `meta_belief_signal_posteriors`
    # so the per-signal-class breakdown is queryable without parsing JSON.
    # Physical separation from `beliefs` is the leak-proofing for
    # umbrella #480 §1 — no path through retrieval, BFS, or edge
    # composition touches this table.
    """
    CREATE TABLE IF NOT EXISTS meta_beliefs (
        key                 TEXT PRIMARY KEY,
        static_default      REAL    NOT NULL,
        half_life_seconds   INTEGER NOT NULL,
        last_updated_ts     INTEGER NOT NULL,
        signal_classes      TEXT    NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS meta_belief_signal_posteriors (
        meta_key            TEXT    NOT NULL REFERENCES meta_beliefs(key) ON DELETE CASCADE,
        signal_class        TEXT    NOT NULL,
        alpha               REAL    NOT NULL,
        beta                REAL    NOT NULL,
        last_updated_ts     INTEGER NOT NULL,
        PRIMARY KEY (meta_key, signal_class)
    )
    """,
    # v3.x #779 Layer 1: live close-the-loop relevance-signal
    # infrastructure. One row per (UPS-or-pre_compact event, injected
    # belief). Sidecar audit table — never touched by BFS, edge
    # composition, or retrieval rerank. Drives the reference-detection
    # sweeper that surfaces `relevance` evidence into the meta-belief
    # substrate (#755). `active_consumers` is a canonical-sorted JSON
    # array of the meta-belief keys whose retrieval consumer fired on
    # this call — the sweeper iterates that list and writes one
    # update_meta_belief call per active consumer that subscribes to
    # the relevance signal-class. `referenced` is tri-state: NULL means
    # the sweeper hasn't scored this row yet; 0 / 1 is the scored
    # outcome. Schema ratified 2026-05-14 (issue #779 comment).
    """
    CREATE TABLE IF NOT EXISTS injection_events (
        id               INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id       TEXT    NOT NULL,
        turn_id          TEXT    NOT NULL,
        belief_id        TEXT    NOT NULL REFERENCES beliefs(id) ON DELETE CASCADE,
        injected_at      TEXT    NOT NULL,
        source           TEXT    NOT NULL,
        active_consumers TEXT    NOT NULL DEFAULT '[]',
        referenced       INTEGER,
        referenced_at    TEXT
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_injection_events_session_turn "
    "ON injection_events(session_id, turn_id)",
    "CREATE INDEX IF NOT EXISTS idx_injection_events_belief "
    "ON injection_events(belief_id)",
    "CREATE INDEX IF NOT EXISTS idx_injection_events_pending "
    "ON injection_events(session_id, referenced) "
    "WHERE referenced IS NULL",
    # #801: onboard rejection ledger. Records (text, source) pairs the
    # host classifier rejected with persist=False so re-running
    # `aelf onboard <path>` does not re-emit and re-classify the same
    # noise on every pass. belief_id is the same SHA used by `beliefs.id`
    # (sha256(source\\0text)[:16]); rejections and accepted beliefs share
    # a key space and a rejection-then-accept moves the row from this
    # table into `beliefs`. Forward-compat: empty on existing stores
    # because IF NOT EXISTS leaves prior schemas untouched.
    """
    CREATE TABLE IF NOT EXISTS onboard_rejections (
        belief_id   TEXT PRIMARY KEY,
        text        TEXT NOT NULL,
        source      TEXT NOT NULL,
        rejected_at TEXT NOT NULL
    )
    """,
    # Onboard pair-label ledger: one row per candidate pair the host has
    # labeled at `aelf onboard --accept-classifications`, `none` included,
    # so a re-run of `--emit-candidates` hands out only unlabeled pairs.
    # `pair_key` is the two contents' sha256 hashes, sorted and joined by
    # ':', so the key holds whether a pair end was a pending sentence or a
    # stored belief when it was labeled.
    """
    CREATE TABLE IF NOT EXISTS onboard_pair_labels (
        pair_key   TEXT NOT NULL,
        kind       TEXT NOT NULL,
        labeled_at TEXT NOT NULL,
        PRIMARY KEY (pair_key, kind)
    )
    """,
    # #1176 proposal 5: the exploration-slot ledger. One row per firing
    # turn, recording the whole draw so an exploration slot is a
    # *recorded* edge rather than a coin flip — "why was belief B in my
    # context?" answers from this table alone.
    #
    # `seed` is hex TEXT, not INTEGER, on purpose: SQLite's INTEGER is
    # signed 64-bit, so a seed at or above 2**63 does not round-trip.
    # `query_hash` rather than the query, so the prompt text does not
    # gain a second home in the store. `record_exploration` takes the
    # query and hashes it here (`hash_query`) so the raw prompt cannot
    # reach this column through the API at all.
    #
    # The id columns are JSON arrays with no foreign key. They are a
    # snapshot of what the pool and the pack looked like at that fire;
    # a later retire or delete must not rewrite or cascade away the
    # record of a decision that was made while the belief was live.
    #
    # Orphan rows here are CORRECT and must stay. This repo has a
    # precedent pointing the other way — `doctor.gc_orphan_feedback`
    # (#223) deletes `feedback_history` rows whose `belief_id` no
    # longer resolves, and `aelf doctor` exposes it. Do NOT extend that
    # GC to `exploration_events` by analogy: it would delete exactly
    # the audit trail this table exists to provide, and it would leave
    # the suite green, because the surviving-row test deletes a belief
    # and re-reads the row rather than running a separate GC pass.
    """
    CREATE TABLE IF NOT EXISTS exploration_events (
        id            INTEGER PRIMARY KEY AUTOINCREMENT,
        fire_idx      INTEGER NOT NULL,
        seed          TEXT    NOT NULL,
        query_hash    TEXT    NOT NULL,
        candidate_ids TEXT    NOT NULL,
        drawn_ids     TEXT    NOT NULL,
        displaced_ids TEXT    NOT NULL,
        created_at    TEXT    NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_exploration_events_fire "
    "ON exploration_events(fire_idx)",
    # v3.x #748 / #816 hot-path touch state. Sidecar table — sibling
    # to `injection_events` (#779), but smaller and write-deduplicated
    # via PK upsert. Records per-(belief, session) "last touched"
    # state; H4-only INJECTION events in v1 (bit 0 of
    # `event_kinds_bitmask`). Bits 1-3 reserved for v2 expansion
    # (`retrieve_hit`, `bfs_visit`, `user_action` — none populated in v1;
    # the lab campaign refuted their addition at the rerank gate).
    # `last_fire_idx` is a monotonic counter (NOT a wall-clock
    # timestamp) per locked PHILOSOPHY decision #605; the same query
    # + the same fire_idx + the same touch state must produce the same
    # ranking across replays. PK `(belief_id, session_id)` enforces
    # the per-session reset semantic from locked federation decision
    # #661 — touch state is local to the owning project DB; foreign
    # federated beliefs come in cold every read. Rerank consumer is
    # NOT wired in v1 (DESIGN.md v1 ship list item 7); the
    # originally-modelled posterior-rerank touch-temperature multiplier
    # is deferred-with-evidence post-R7c and is not scheduled (#848).
    # Writes are retained as substrate for any future H3 mechanism
    # that pre-registers different falsification criteria.
    """
    CREATE TABLE IF NOT EXISTS belief_touches (
        belief_id           TEXT    NOT NULL,
        session_id          TEXT    NOT NULL,
        last_fire_idx       INTEGER NOT NULL,
        touch_count         INTEGER NOT NULL DEFAULT 0,
        event_kinds_bitmask INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (belief_id, session_id),
        FOREIGN KEY (belief_id) REFERENCES beliefs(id) ON DELETE CASCADE
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_belief_touches_session_fire "
    "ON belief_touches(session_id, last_fire_idx DESC)",
    # #1658: `hrr_expand_neighbors` (#981) is no longer created. Nothing
    # wrote it outside a benchmark, and the HRR expand lane now always
    # probes the index live. Stores created before #1658 keep the
    # table; nothing reads it, and no migration drops it.
    # #1126 belief categories. Two additive tables — invisible to the
    # destructive-only migration-policy gate, and (being in _SCHEMA
    # rather than _MIGRATIONS) present on every fresh store. `categories`
    # holds one row per user-defined category with its trigger config as
    # a single read-once JSON blob (`trigger_json` — same pattern as
    # `onboard_sessions.candidates_json`); `always_on=1` injects every
    # turn, otherwise the trigger's keyword phrases gate injection.
    # `default_lock` is an advisory UI hint, not a constraint. There is
    # NO FK from `categories` into `beliefs` — a category is definitional,
    # independent of membership.
    """
    CREATE TABLE IF NOT EXISTS categories (
        name          TEXT PRIMARY KEY,
        always_on     INTEGER NOT NULL DEFAULT 0,
        trigger_json  TEXT    NOT NULL DEFAULT '{}',
        default_lock  TEXT    NOT NULL DEFAULT 'none',
        created_at    TEXT    NOT NULL
    )
    """,
    # M2M membership join, modeled on `belief_documents` (#435). A belief
    # may belong to several categories. ON DELETE CASCADE on both sides:
    # hard-deleting a belief or a category drops its membership rows.
    # PK gives idempotent assignment (INSERT OR IGNORE re-runs no-op).
    """
    CREATE TABLE IF NOT EXISTS belief_categories (
        belief_id     TEXT NOT NULL,
        category_name TEXT NOT NULL,
        created_at    TEXT NOT NULL,
        PRIMARY KEY (belief_id, category_name),
        FOREIGN KEY (belief_id) REFERENCES beliefs(id) ON DELETE CASCADE,
        FOREIGN KEY (category_name) REFERENCES categories(name) ON DELETE CASCADE
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_belief_categories_category "
    "ON belief_categories(category_name)",
    # #1638 core admission gate. Two additive tables, in _SCHEMA for the
    # same reason as the category pair: every fresh store has them, and
    # an older store gains them on its next open. `core_gate_labels` is
    # the label cache, keyed by the belief's `content_hash` column and the
    # classifier version, so a label never outlives either the content
    # it judged or the classifier that judged it. NO FK into `beliefs`:
    # the key is content, not a row, and a belief re-inserted with the
    # same content reuses its label.
    """
    CREATE TABLE IF NOT EXISTS core_gate_labels (
        content_hash       TEXT NOT NULL,
        classifier_version TEXT NOT NULL,
        label              TEXT NOT NULL CHECK (label IN ('A', 'B', 'C')),
        labeled_at         TEXT NOT NULL,
        batch_id           TEXT,
        PRIMARY KEY (content_hash, classifier_version)
    )
    """,
    # One row per emitted classifier batch. `items_json` holds the
    # `[{index, belief_id, content_hash}]` list the prompt was built
    # from, as a blob (the `onboard_sessions.candidates_json` pattern):
    # it is read whole at accept time, and the Stop hook's candidate query
    # (`list_core_gate_session_candidates`) reads its `content_hash`
    # fields with `json_each` to find hashes an open batch claims.
    # `accepted_at` is NULL until the host's labels are accepted; a batch
    # is accepted once, unless `aelf doctor core-gate --rerun` reopens it.
    """
    CREATE TABLE IF NOT EXISTS core_gate_batches (
        batch_id           TEXT PRIMARY KEY,
        classifier_version TEXT NOT NULL,
        origin             TEXT NOT NULL
                           CHECK (origin IN ('session_end', 'doctor')),
        session_id         TEXT,
        items_json         TEXT NOT NULL,
        created_at         TEXT NOT NULL,
        accepted_at        TEXT
    )
    """,
    # #1650 SUPPORTS evidence. One row per (supporter, target, kind)
    # match a SUPPORTS matcher found, whether or not an edge was written
    # for it. `applied` is 0 for a match that was only logged, which is
    # every match until the matcher passes its precision gate
    # (docs/design/feature-supports-writer.md). `target_sentence_index`
    # indexes `ingest.stored_sentences(target.content)`: a reworded
    # restatement supports one sentence of a phantom, not all of it.
    # The supporter's session and ingest_log id are copied in so the
    # per-session count needs no search of `derived_belief_ids`. They are
    # nullable so a later evidence kind without a session needs no table
    # rebuild. In _SCHEMA for the same reason as the category pair: an
    # older store gains the table on its next open. ON DELETE CASCADE on
    # both ids; the #219 beliefs table swap turns foreign keys off, so it
    # keeps these rows, and the #219 dedup pass moves a duplicate's rows
    # to its canonical belief before deleting it.
    """
    CREATE TABLE IF NOT EXISTS belief_support_evidence (
        supporter_id            TEXT    NOT NULL
            REFERENCES beliefs(id) ON DELETE CASCADE,
        target_id               TEXT    NOT NULL
            REFERENCES beliefs(id) ON DELETE CASCADE,
        kind                    TEXT    NOT NULL,
        target_sentence_index   INTEGER NOT NULL
            CHECK (target_sentence_index >= 0),
        supporter_session_id    TEXT,
        supporter_ingest_log_id TEXT,
        matched_span            TEXT    NOT NULL,
        applied                 INTEGER NOT NULL DEFAULT 0
            CHECK (applied IN (0, 1)),
        created_at              TEXT    NOT NULL,
        PRIMARY KEY (supporter_id, target_id, kind)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_belief_support_evidence_target "
    "ON belief_support_evidence(target_id)",
)

# Marker key for the entity-index one-shot backfill. Empty value =
# not yet run. ISO timestamp = completed at that time. Tracked in
# `schema_meta` so a v1.3+ binary opening a pre-v1.3 store knows to
# re-extract entities for every existing belief on first open.
SCHEMA_META_ENTITY_BACKFILL: Final[str] = "entity_backfill_complete"

# #1135: durable mutation counter for cross-process derived-state
# caches (the persistent BM25F sidecar). Bumped in the same SQLite
# transaction as every belief/edge content mutation — exactly the
# mutations that fire the in-process invalidation registry — so a
# cache blob stamped with generation G is valid iff the store still
# reads G. Feedback/touch/corroboration writes do NOT bump it (they
# change ranking inputs, not index content).
SCHEMA_META_STORE_GENERATION: Final[str] = "store_generation"

# #1893: durable structural-mutation counter for the HRR structural index.
# Bumped only on mutations that change belief IDs or in-use edge topology
# (`list_belief_ids` / `edges_from`), so non-structural writes (posterior bumps,
# lock sweeps, retire/restore, content edits) preserve warm persistence.
SCHEMA_META_STRUCT_GENERATION: Final[str] = "struct_generation"

# #1135: marker for the v1.2 origin backfill (_BACKFILL_STATEMENTS).
# The two UPDATE statements ran unguarded on every open — two
# full-table writes per open, compounding with the hook's multi-open
# pattern. #2013 removed the correction statement, so one remains.
# Contemporary writers set origin explicitly (derive() routes,
# cli lock upgrade), so the flip only ever matters once per legacy DB.
# ISO timestamp on completion; absence triggers the pass on next open.
SCHEMA_META_ORIGIN_BACKFILL: Final[str] = "origin_backfill_complete"

# #1294: store-level monotonic exploration fire counter. `fire_idx` used
# to come from the session ring, which holds exactly one session — so the
# counter restarted with every session and `exploration_cadence` meant
# "one turn in n *of a session*" rather than one turn in n. Measured
# before the change: at the specified cadence of 20 the slot reached a
# firing turn on 8 of 956 turns all-time and 0 of 259 in the current
# regime, because the median session is 2 injecting turns.
#
# Lives in `schema_meta` rather than a new table deliberately: a
# key-value row needs no migration, and an `edges`-adjacent migration is
# the operation that left stores unopenable in #1161. Absent key reads
# as 0, so a store written by an older binary needs no upgrade pass.
SCHEMA_META_EXPLORATION_FIRE_IDX: Final[str] = "exploration_fire_idx"

# #2042: set on the first non-zero posterior move (`bump_posterior`) so
# unseen memories are tried only after confidence has moved.
SCHEMA_META_CONFIDENCE_MOVED: Final[str] = "confidence_moved"

_EXPLORATION_UNSEEN_WHERE: Final[str] = (
    "  b.valid_to IS NULL "
    "  AND b.lock_level != 'user' "
    "  AND NOT EXISTS ("
    "    SELECT 1 FROM feedback_history fh WHERE fh.belief_id = b.id) "
    "  AND NOT EXISTS ("
    "    SELECT 1 FROM injection_events ie WHERE ie.belief_id = b.id) "
)

_NON_POSTERIOR_FEEDBACK_SOURCES: Final[frozenset[str]] = (
    EXPOSURE_ONLY_FEEDBACK_SOURCES
    | frozenset({
        "clamp_ghosts",
        "user_deleted",
        "user_deleted_force",
        "user_retired",
        "user_retired_force",
        "user_restored",
    })
)

# #1314 time-boxed locks. Timestamp and row count of the most recent
# open-time sweep that actually flipped at least one lock. Written only
# when the count is non-zero: an unconditional per-open write would take
# the write lock on every open even with nothing to do, which is the
# exact pattern the origin-backfill comment above records as a defect.
# So these report "the last sweep that did something", and their absence
# means no lock has ever expired on this store.
SCHEMA_META_LOCK_SWEEP_AT: Final[str] = "lock_expiry_sweep_at"
SCHEMA_META_LOCK_SWEEP_COUNT: Final[str] = "lock_expiry_sweep_count"
# #1945. Set after the one-time pass that unlocks every retired row an
# older release left at `lock_level = 'user'` (before the fix,
# `soft_delete_belief` set only `valid_to`). ISO timestamp on
# completion; fresh stores stamp it after a pass that matches nothing.
SCHEMA_META_RETIRED_LOCK_CLEANUP: Final[str] = "retired_lock_cleanup_complete"
# #1984. Set after the one-time pass that clears `ingest_log` text for
# beliefs deleted before #1946, redacts deleted text from neighbor
# `derived_from.prior_text` and `edges.anchor_text`, and drops deleted
# edges from `derived_edge_ids` while leaving #219 dedup-merged rows
# intact. ISO timestamp on completion; fresh stores stamp it after a
# pass that matches nothing.
SCHEMA_META_INGEST_DELETE_SCRUB_COMPLETE: Final[str] = (
    "ingest_delete_scrub_complete"
)

# v1.5.0 #204 federation forward-compat. Stable per-DB scope id,
# generated on first v1.5+ open and persisted in `schema_meta`.
# Today aelfrice is single-scope per DB; the local scope id is
# just a UUID. When federation ships at v3, peer scopes appear
# alongside this one in the version-vector dicts.
SCHEMA_META_LOCAL_SCOPE_ID: Final[str] = "local_scope_id"
# v3.x #970. Marker for the one-shot backfill that stamps the store's
# repo identity (passed in as `project_context_default`) onto every
# pre-existing project-scope, non-user-locked belief whose
# project_context is still '' (the #858 default). Locked/global rows
# stay '' (always-visible) per the #970 convention. ISO timestamp on
# completion; absence triggers the backfill on next open when a
# non-empty default is supplied.
SCHEMA_META_PROJECT_CONTEXT_BACKFILL: Final[str] = (
    "project_context_backfill_complete"
)
# #1948: one-shot backfill updating legacy user-store rows from
# scope='project' to scope='user' when opened with default_scope='user'.
SCHEMA_META_USER_SCOPE_BACKFILL: Final[str] = (
    "user_scope_backfill_complete"
)
# Marker for the v1.5.0 backfill that stamps `{local_scope: 1}`
# on every pre-#204 belief and edge row. ISO timestamp on
# completion; absence triggers the backfill on next open when version
# vectors are opted into (#1917).
SCHEMA_META_VERSION_VECTOR_BACKFILL: Final[str] = (
    "version_vector_backfill_complete"
)
# v2.0 #205. Marker for the one-shot backfill that stamps
# `{local_scope: 1}` on every pre-existing ingest_log row when a v2.0
# binary first opens a store with the new ingest_log table populated
# and version vectors opted into (#1917).
SCHEMA_META_LOG_VERSION_VECTOR_BACKFILL: Final[str] = (
    "log_version_vector_backfill_complete"
)

# #1917: version-vector tables (`belief_versions`, `edge_versions`,
# `log_versions`) have no shipped reader (federation reconcile #204
# never shipped). Writes and open-time backfills are off by default
# unless opted into via `AELFRICE_VERSION_VECTORS` or
# `[federation] version_vectors = true`.
ENV_VERSION_VECTORS: Final[str] = "AELFRICE_VERSION_VECTORS"
VERSION_VECTORS_SECTION: Final[str] = "federation"
VERSION_VECTORS_KEY: Final[str] = "version_vectors"
_VV_TRUTHY: Final[frozenset[str]] = frozenset({"1", "true", "yes", "on"})
_VV_FALSY: Final[frozenset[str]] = frozenset({"0", "false", "no", "off"})


def _env_version_vectors_override() -> bool | None:
    """Return True/False if ``AELFRICE_VERSION_VECTORS`` holds a recognised
    truthy/falsy value, else None."""
    raw = os.environ.get(ENV_VERSION_VECTORS)
    if raw is None:
        return None
    norm = raw.strip().lower()
    if norm in _VV_TRUTHY:
        return True
    if norm in _VV_FALSY:
        return False
    return None


def _read_version_vectors_toml(start: Path | None = None) -> bool | None:
    """Read ``[federation] version_vectors`` from ``.aelfrice.toml``.

    Returns None on missing file / section / key / malformed TOML /
    non-bool value; never raises.
    """
    import tomllib  # noqa: PLC0415

    try:
        candidate = discover_config(start)
    except (OSError, ValueError) as exc:
        try:
            print(
                f"aelfrice store: cannot look for .aelfrice.toml: {exc}",
                file=sys.stderr,
            )
        except OSError:
            # Best-effort stderr warning; broken stderr must not fail callers.
            pass
        return None
    if candidate is None:
        return None
    try:
        parsed: dict[str, Any] = tomllib.loads(
            candidate.read_bytes().decode("utf-8", errors="replace"),
        )
    except (OSError, tomllib.TOMLDecodeError, RecursionError) as exc:
        try:
            print(
                f"aelfrice store: cannot read {VERSION_VECTORS_KEY} in "
                f"{candidate}: {exc}",
                file=sys.stderr,
            )
        except OSError:
            # Best-effort stderr warning; broken stderr must not fail callers.
            pass
        return None
    section_obj: Any = parsed.get(VERSION_VECTORS_SECTION, {})
    if not isinstance(section_obj, dict):
        return None
    val: Any = cast("dict[str, Any]", section_obj).get(VERSION_VECTORS_KEY)
    if val is not None and not isinstance(val, bool):
        try:
            print(
                f"aelfrice store: expected boolean [{VERSION_VECTORS_SECTION}].{VERSION_VECTORS_KEY} in "
                f"{candidate}, got {type(val).__name__}; ignoring",
                file=sys.stderr,
            )
        except OSError:
            # Best-effort stderr warning; broken stderr must not fail callers.
            pass
        return None
    return val if isinstance(val, bool) else None


def is_version_vectors_enabled(
    explicit: bool | None = None,
    *,
    start: Path | None = None,
) -> bool:
    """Resolve whether version-vector writes and backfills run (#1917).

    Precedence (first decisive wins):
      1. ``AELFRICE_VERSION_VECTORS`` env var (truthy/falsy normalised).
      2. Explicit ``explicit`` kwarg from the caller.
      3. ``[federation] version_vectors`` in ``.aelfrice.toml``.
      4. Default: ``False`` (off since #1917; no reader has shipped).
    """
    env = _env_version_vectors_override()
    if env is not None:
        return env
    if explicit is not None:
        return explicit
    toml_val = _read_version_vectors_toml(start)
    if toml_val is not None:
        return toml_val
    return False


# Core #5 Q4: once-per-new-session restatement confidence boost (opt-in).
RESTATEMENT_BOOST_VALENCE: Final[float] = 0.5
RESTATEMENT_SOURCE_PREFIX: Final[str] = "restatement:"
ENV_RESTATEMENT_BOOST: Final[str] = "AELFRICE_FEEDBACK_RESTATEMENT_BOOST"
CONFIG_FEEDBACK_SECTION: Final[str] = "feedback"
CONFIG_RESTATEMENT_KEY: Final[str] = "restatement_boost"
_RESTATEMENT_ENV_TRUTHY: Final[frozenset[str]] = frozenset({"1", "true", "yes", "on"})
_RESTATEMENT_ENV_FALSY: Final[frozenset[str]] = frozenset({"0", "false", "no", "off"})


def _restatement_env_override(env: Mapping[str, str] | None) -> bool | None:
    """Return True/False when ``ENV_RESTATEMENT_BOOST`` is recognized, else None."""
    src = env if env is not None else os.environ
    raw = src.get(ENV_RESTATEMENT_BOOST)
    if raw is None:
        return None
    norm = raw.strip().lower()
    if norm in _RESTATEMENT_ENV_TRUTHY:
        return True
    if norm in _RESTATEMENT_ENV_FALSY:
        return False
    return None


def _read_restatement_toml(start: Path | None, stderr: IO[str]) -> bool | None:
    """Read ``[feedback] restatement_boost`` from the nearest ``.aelfrice.toml``.

    Returns None when the file, section, or key is absent, malformed, or not
    a boolean. Never raises.
    """
    import tomllib

    effective_start = start if start is not None else hook_workspace.get()
    candidate = discover_config(effective_start)
    if candidate is None:
        return None
    try:
        parsed: dict[str, Any] = tomllib.loads(
            candidate.read_bytes().decode("utf-8", errors="replace"),
        )
    except (OSError, tomllib.TOMLDecodeError) as exc:
        print(
            f"aelfrice feedback: cannot read {candidate}: {exc}",
            file=stderr,
        )
        return None
    section_obj: Any = parsed.get(CONFIG_FEEDBACK_SECTION, {})
    if not isinstance(section_obj, dict):
        return None
    val: Any = cast("dict[str, Any]", section_obj).get(CONFIG_RESTATEMENT_KEY)
    return val if isinstance(val, bool) else None


def is_restatement_boost_enabled(
    *,
    start: Path | None = None,
    env: Mapping[str, str] | None = None,
    stderr: IO[str] | None = None,
) -> bool:
    """Resolve the restatement boost flag. Precedence: env > TOML > False."""
    override = _restatement_env_override(env)
    if override is not None:
        return override
    serr = stderr if stderr is not None else sys.stderr
    from_toml = _read_restatement_toml(start, serr)
    return from_toml if from_toml is not None else False
# v2.x #263. Marker for the one-shot migration that synthesizes a
# `source_kind=legacy_unknown` ingest_log row for every pre-v2.0 belief
# (i.e. beliefs with no log row pointing at them when the migration
# runs). ISO timestamp on completion; absence triggers the migration on
# next open.
SCHEMA_META_LEGACY_LOG_SYNTH: Final[str] = "legacy_log_synth_complete"
# #219 content_hash dedup. One-shot pass that collapses duplicate
# content_hash rows onto the canonical (oldest created_at, then id ASC)
# belief before the UNIQUE constraint is applied. ISO timestamp on
# completion.
SCHEMA_META_CONTENT_HASH_DEDUP_COMPLETE: Final[str] = "content_hash_dedup_complete"
# #219 content_hash UNIQUE. Set after the table-swap that adds
# UNIQUE(content_hash) to the beliefs table. Fresh stores skip the
# swap because their _SCHEMA already includes the constraint.
SCHEMA_META_CONTENT_HASH_UNIQUE_APPLIED: Final[str] = "content_hash_unique_applied"
# #1161. Prefix for one row per one-shot migration that raised. The key
# is `migration_failed:<method-name>` and the value is the exception
# repr. Written by `_run_guarded_migration` so a failing migration
# degrades the store instead of bricking it: the completion marker stays
# unset (a fixed build retries the pass), the store still opens, and
# `aelf doctor` has something to report. Cleared when the pass later
# succeeds.
SCHEMA_META_MIGRATION_FAILED_PREFIX: Final[str] = "migration_failed:"
# v3.0 #644. Set after the one-shot rehash that switches speculative
# beliefs from the v1 `_constituent_key(constituent_ids)` hash to the
# v2 `_constituent_key(constituent_ids, generator)` hash. Recovers the
# generator from each row's wonder_ingest corroboration audit. ISO
# timestamp on completion. Absence triggers the rehash on next open.
SCHEMA_META_SPECULATIVE_HASH_V2_COMPLETE: Final[str] = (
    "speculative_hash_v2_complete"
)
# #762. Set after the one-shot column-retype that fixes legacy
# `belief_corroborations.belief_id INTEGER` columns to `TEXT` so the FK
# to `beliefs.id TEXT PRIMARY KEY` actually matches. The released v1.5
# package shipped with INTEGER for some users; CREATE TABLE IF NOT
# EXISTS kept the broken column on every subsequent open. ISO timestamp
# on completion; fresh stores stamp the marker without doing work.
SCHEMA_META_CORROBORATIONS_BELIEF_ID_RETYPED: Final[str] = (
    "belief_corroborations_belief_id_retyped"
)
# #1020. Set after the one-shot dedup + UNIQUE index that makes
# corroboration recording idempotent per (belief_id, session_id,
# source_path_hash). Before this, `record_corroboration` did an
# unconditional INSERT, so re-ingesting the same source (e.g. the #1012
# Stop-flush re-reading turns.jsonl) re-corroborated every sentence —
# ~74% of corroboration rows on a real store were same-source repeats,
# inflating `corroboration_count` and the "core" set. ISO timestamp on
# completion; fresh stores stamp the marker after a no-op dedup.
SCHEMA_META_CORROBORATION_SOURCE_DEDUP: Final[str] = (
    "corroboration_source_dedup_complete"
)
# #2003. Per-store one-shot temporal-spine backfill marker (replaces the
# per-host ~/.aelfrice/spine-backfilled sentinel). Stamped on completion
# by `_maybe_backfill_temporal_spine` / `maybe_backfill_temporal_spine`
# and by `clear_temporal_spine` (`aelf spine clear`) so cleared spines
# are not rebuilt automatically.
SCHEMA_META_TEMPORAL_SPINE_BACKFILL: Final[str] = (
    "temporal_spine_backfill_complete"
)

# #1945. Ends a lock on one belief, as `aelf unlock` does: `lock_level`
# back to 'none', `locked_at` and `lock_expires_at` cleared. Binds
# (LOCK_NONE, id, LOCK_NONE); the last guard makes the rowcount say
# whether a lock was actually ended.
_CLEAR_LOCK_SQL: Final[str] = (
    "UPDATE beliefs SET lock_level = ?, locked_at = NULL, "
    "lock_expires_at = NULL, lock_trigger = NULL, lock_project = NULL "
    "WHERE id = ? AND lock_level != ?"
)

# v1.0 -> v1.2 column additions. Each ALTER runs after _SCHEMA. ALTERs
# are idempotent: a duplicate-column OperationalError on a v1.2-fresh
# DB is caught and ignored. The CREATE INDEX after the ALTERs
# references a column that exists only post-migration; placing it here
# (rather than in _SCHEMA) is what lets a v1.0 store open at all.
_MIGRATIONS: tuple[str, ...] = (
    "ALTER TABLE beliefs ADD COLUMN session_id TEXT",
    "ALTER TABLE edges ADD COLUMN anchor_text TEXT",
    # Who wrote the edge, when the default readers must tell it apart
    # (`models.EDGE_WRITER_ONBOARD`). NULL on every other row.
    "ALTER TABLE edges ADD COLUMN writer TEXT",
    # The candidate pairs an onboard session handed out; accept refuses a
    # label for any other pair. NULL on a session from before the column.
    "ALTER TABLE onboard_sessions ADD COLUMN pairs_json TEXT",
    "ALTER TABLE beliefs ADD COLUMN origin TEXT NOT NULL DEFAULT 'unknown'",
    # The v2.0 #196 hibernation columns used to be added here. #1658
    # removed those ADD entries along with adding the DROP entries at
    # the end of this tuple: with both present, every open re-added the
    # columns and dropped them again, rewriting `beliefs` twice per open.
    # #290 retention class. CHECK constraint omitted — ALTER TABLE
    # ADD COLUMN with a CHECK is brittle across SQLite versions.
    # Python-side RETENTION_CLASSES validates inserts.
    "ALTER TABLE beliefs ADD COLUMN retention_class TEXT NOT NULL DEFAULT 'unknown'",
    # v2.1 #548 wonder lifecycle. Soft-delete timestamp: NULL = active,
    # non-NULL = GC'd by `wonder_gc`. Existing rows default to NULL
    # (active) which is correct — only speculative phantoms are GC'd.
    "ALTER TABLE beliefs ADD COLUMN valid_to TEXT",
    # #1650: who said a transcript corroboration's text. NULL on every
    # earlier row and on every non-transcript source; NULL never counts as
    # the user's. Not part of the #1020 unique key (see record_corroboration).
    "ALTER TABLE belief_corroborations ADD COLUMN speaker TEXT",
    # v3.0 #688 federation scope visibility. Default 'project' keeps
    # existing rows local — identical to pre-#688 behaviour. Peers only
    # surface rows where scope='global' or scope='shared:<name>'.
    # Distinct from scope_id (#204), which tags provenance (which DB
    # wrote the belief); scope tags the publishing decision (who may
    # read it). CHECK constraint omitted — ALTER TABLE ADD COLUMN
    # with CHECK is brittle across SQLite versions; Python-side
    # BELIEF_SCOPES validates writes.
    "ALTER TABLE beliefs ADD COLUMN scope TEXT NOT NULL DEFAULT 'project'",
    # v3.1 #814: drop the contradict-edge auto-demote machinery. The
    # column was always-zero in practice (zero CONTRADICTS edges
    # against any locked belief across production lifetime) and the
    # mechanism conflicts with locked PHILOSOPHY #605
    # (dedup/contradiction in the consuming agent, not aelfrice).
    # SQLite >= 3.35 supports DROP COLUMN; the migration loop's
    # OperationalError handler catches "no such column" on a v3.1-fresh
    # DB (the column was never created) the same way it catches
    # "duplicate column name" on prior ALTER TABLE ADD COLUMN entries.
    "ALTER TABLE beliefs DROP COLUMN demotion_pressure",
    # v3.2 #858 project-scoped retrieval filter. Default '' means
    # "cross-context — visible regardless of active project context",
    # which preserves pre-migration behaviour for every existing row.
    # Hook retrieval drops project-scope beliefs whose project_context
    # is non-empty AND does not match the active context resolved by
    # active_project_context(). Distinct from `scope` (federation
    # visibility): a row may be scope='project' (local-only across
    # peers) AND project_context='retrieval-v3' (visible only to that
    # within-repo context).
    "ALTER TABLE beliefs ADD COLUMN project_context TEXT NOT NULL DEFAULT ''",
    # v3.5 #936 review workflow. Records when the user last explicitly
    # confirmed a belief via `aelf review --apply` (verdict=keep).
    # NULL = never confirmed through the review workflow. The review
    # candidate sorter treats NULL as the oldest possible timestamp so
    # unreviewed beliefs surface before recently-confirmed ones.
    "ALTER TABLE beliefs ADD COLUMN last_confirmed_at TEXT",
    # v3.7 #1016-B layered locks. 'frozen' (always injected verbatim) vs
    # 'reference' (bounded — manifest only). Default 'frozen' migrates
    # every existing lock with no behaviour change (#379 no-silent-loss);
    # the user opts bulky locks down to 'reference'. Only meaningful when
    # lock_level='user'. CHECK omitted on ALTER (brittle across SQLite
    # versions); python-side LOCK_TIERS validates writes.
    "ALTER TABLE beliefs ADD COLUMN lock_tier TEXT NOT NULL DEFAULT 'frozen'",
    # v4.x #1314 time-boxed locks. Nullable with no default, so every
    # existing row migrates to NULL — no expiry — and is behaviourally
    # byte-identical to a pre-#1314 permanent lock. No CHECK on the
    # ALTER, matching the convention above.
    "ALTER TABLE beliefs ADD COLUMN lock_expires_at TEXT",
    # #1658: drop the #196 hibernation columns. No code path ever wrote a
    # non-NULL value, and the lifecycle that would have used them was
    # never built (docs/design/historical/hibernation_lifecycle.md).
    # Same shape as the #814 demotion_pressure drop: SQLite >= 3.35, and
    # the migration loop tolerates "no such column" on a fresh store and
    # on every later open. An older aelfrice that opens the store
    # afterwards re-adds both columns through its own ADD COLUMN entries.
    # An older aelfrice that already had the store open when the drop ran
    # does not: its `_row_to_belief`, INSERT and UPDATE still name the
    # columns, so its next belief read or write fails. #814 had the same
    # exposure. Long-lived holders include `aelf onboard` and the
    # detached sidecar_warm child a hook spawns, which outlives the hook
    # for its whole BM25F build. If versions alternate on one store, only
    # a switch to this version rewrites `beliefs` (these DROPs); a switch
    # to an older version runs ADD COLUMN, which does not rewrite it.
    "ALTER TABLE beliefs DROP COLUMN hibernation_score",
    "ALTER TABLE beliefs DROP COLUMN activation_condition",
)

# Indexes that depend on migrated columns. Run after _MIGRATIONS so
# they see the post-ALTER schema.
_POST_MIGRATION_INDEXES: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS idx_beliefs_session ON beliefs(session_id)",
    "CREATE INDEX IF NOT EXISTS idx_beliefs_origin ON beliefs(origin)",
    # v2.1 #548: partial index on active speculative beliefs for GC scans.
    "CREATE INDEX IF NOT EXISTS idx_beliefs_speculative_gc "
    "ON beliefs(origin, created_at) WHERE valid_to IS NULL",
    # v3.0 #688: scope visibility index for federation overlay filter.
    "CREATE INDEX IF NOT EXISTS idx_beliefs_scope ON beliefs(scope)",
    # v3.2 #858: project_context index for retrieval-time filter. Most
    # rows are '' (the legacy default), so the index is small in
    # practice and supports the "AND project_context IN ('', :ctx)"
    # branch of the hook filter.
    "CREATE INDEX IF NOT EXISTS idx_beliefs_project_context "
    "ON beliefs(project_context)",
    # #1314: partial index over time-boxed locks only. The open-time
    # expiry sweep runs on every store open, and without this its
    # predicate is a full `SCAN beliefs`: measured at 2.18 ms median on
    # a 44,594-belief store against 0.001 ms through this index, on a
    # latency-gated path the hook opens several times per turn. The
    # index stays tiny because it is partial on the same
    # `IS NOT NULL` term the sweep's query states verbatim, which is
    # what lets SQLite match it — permanent locks are NULL here and
    # never enter the index.
    "CREATE INDEX IF NOT EXISTS idx_beliefs_lock_expiry "
    "ON beliefs(lock_expires_at) WHERE lock_expires_at IS NOT NULL",
    # #1135: partial index for the derivation worker's unstamped scan.
    # ingest_log grows monotonically (one row per sentence, never
    # deleted) while the unstamped set stays tiny, so without this the
    # per-turn `WHERE derived_belief_ids IS NULL` scan is O(total log).
    "CREATE INDEX IF NOT EXISTS idx_ingest_log_unstamped "
    "ON ingest_log(id) WHERE derived_belief_ids IS NULL",
    # #1135: partial index for list_locked_beliefs — the L0 tier runs
    # up to three times per retrieve and was a full-table scan. Column
    # order matches the query's ORDER BY (locked_at DESC, id ASC).
    "CREATE INDEX IF NOT EXISTS idx_beliefs_locked "
    "ON beliefs(locked_at DESC, id) WHERE lock_level != 'none'",
    # #1135: has_edge_type() probes fire per non-empty query since the
    # #1064 temporal-spine lane flip; without an index on type the
    # miss case scans the whole edges table.
    "CREATE INDEX IF NOT EXISTS idx_edges_type ON edges(type)",
)

# One-shot backfill for v1.0/v1.1 stores opening on v1.2+. Each row
# only flips if it is still at the default 'unknown'. Idempotent —
# reruns find no candidates after the first pass. See promotion_path.md
# § 1: locked beliefs become user_stated, and everything else stays
# unknown to avoid retroactively claiming agent_inferred for content
# the v1.0 scanner didn't commit to that label. #2013: a correction
# belief no longer becomes user_corrected here. Its type does not show
# that the user made the correction.
_BACKFILL_STATEMENTS: tuple[str, ...] = (
    "UPDATE beliefs SET origin = 'user_stated' "
    "WHERE origin = 'unknown' AND lock_level = 'user'",
)


_SUPPORT_EVIDENCE_MISSING: Final[str] = "no such table: belief_support_evidence"
_ONBOARD_PAIR_LABELS_MISSING: Final[str] = "no such table: onboard_pair_labels"
_EDGE_LOG_MISSING: Final[str] = "no such table: edge_log"
"""The error a store without the #1650 table raises on a read of it."""

_FTS5_RAREST_TERMS: Final[int] = 3
"""How many query tokens the disjunctive MATCH keeps (#1177, #1158).

Measured on a live 44,584-belief store over 503 distinct logged
prompts: an OR over the 3 lowest-document-frequency tokens holds 91.3%
of the conjunctive lane's top-20 hits — indistinguishable from a full
OR's 91.4% — while costing 4.91 ms p50 on the user arm against the full
OR's 43.67 ms. Raising it buys no measurable agreement (a 5-token trim
also sits at 91.4%) and roughly doubles the latency, so 3 is the knee
rather than a round number.
"""


def _quote_fts5_token(token: str) -> str:
    """Double-quote-wrap one token, doubling embedded `"` per FTS5 syntax.

    Quoting is what protects against FTS5 special characters (`.`, `-`,
    `/`, parens, quotes, and the bare `AND`/`OR`/`NEAR` keywords) being
    read as operators and raising `OperationalError` on what is really
    an ordinary user query.
    """
    return '"' + token.replace('"', '""') + '"'


def _escape_fts5_query(query: str) -> str:
    """Convert free-form user input into a **conjunctive** FTS5 MATCH
    expression: quoted tokens joined with spaces, which FTS5 reads as an
    implicit AND.

    Retained for callers that genuinely want every token to be present.
    It is no longer what `search_beliefs` uses, because requiring every
    token is zero-recall on natural-language queries — see
    `MemoryStore._fts5_match_expression` (#1177).

    Empty / whitespace-only input returns the empty string; callers
    treat that as "no match" without hitting the FTS5 engine.
    """
    tokens = query.split()
    if not tokens:
        return ""
    return " ".join(_quote_fts5_token(t) for t in tokens if t)


def _escape_fts5_query_disjunctive(query: str) -> str:
    """Every token, OR-joined. The no-corpus-statistics fallback used
    when the document-frequency probe is unavailable — still fixes the
    recall cliff, just without the rarest-term trim that keeps it cheap.
    """
    tokens = query.split()
    if not tokens:
        return ""
    return " OR ".join(_quote_fts5_token(t) for t in tokens if t)


def _build_origin_priority_case() -> tuple[str, tuple[str, ...]]:
    """Build the #1089 axis-2 origin-priority ORDER BY fragment + its
    bound params.

    Returns a SQL ``CASE b.origin WHEN ? THEN <n> ... ELSE <default> END``
    where the origin strings are bound parameters (never interpolated —
    no injection surface) and the rank integers are literals drawn from
    the canonical `ORIGIN_RETRIEVAL_PRIORITY` map. Sorted ``DESC`` a
    higher-priority origin comes first, so curated `user_validated`
    outranks conversational `user_transcript` on a bm25 tie. Built once
    at import.
    """
    origins = tuple(ORIGIN_RETRIEVAL_PRIORITY)
    whens = " ".join(
        "WHEN ? THEN %d" % ORIGIN_RETRIEVAL_PRIORITY[o] for o in origins
    )
    clause = "CASE b.origin %s ELSE %d END" % (
        whens, ORIGIN_RETRIEVAL_PRIORITY_DEFAULT,
    )
    return clause, origins


_ORIGIN_PRIORITY_CASE, _ORIGIN_PRIORITY_PARAMS = _build_origin_priority_case()

# Two ORDER BY tails for the FTS search: the default (bm25, then id ASC)
# and the axis-2 tie-break (bm25, then origin priority DESC, then id ASC).
# Both are a total order. Assembled from constants (no f-string of user
# data) so the query text is fixed at import.
#
# The trailing `b.id` on the default tail is load-bearing (#1370 §5/§6,
# #1157): `search_beliefs` / `search_beliefs_scored` apply `LIMIT` to a
# bm25-ranked scan, and bm25 ties are common at the L1 cut boundary
# (`l1_limit` defaults to 50). Without a secondary key, *which* tied row
# survives the cut is decided by SQLite's scan order, so the top-K is not
# reproducible from the write log — and `retrieve()` hard-forces
# `origin_tiebreak=False`, so this tail is the one production uses. Same
# argument as `list_unexplored_belief_ids` (see its docstring).
_ORDER_BY_BM25: Final[str] = "ORDER BY bm25(beliefs_fts), b.id"
_ORDER_BY_BM25_ORIGIN: Final[str] = (
    "ORDER BY bm25(beliefs_fts), " + _ORIGIN_PRIORITY_CASE + " DESC, b.id"
)


def _row_to_category(row: sqlite3.Row) -> "Category":  # noqa: F821
    """Build a `Category` (#1126) from a `categories` row.

    `trigger_json` is parsed tolerantly by `CategoryTrigger.from_json`, so
    a malformed/forward-version blob degrades to an empty trigger rather
    than raising.
    """
    from aelfrice.category import Category, CategoryTrigger

    return Category(
        name=str(row["name"]),
        always_on=bool(row["always_on"]),
        trigger=CategoryTrigger.from_json(row["trigger_json"]),
        default_lock=str(row["default_lock"]),
        created_at=str(row["created_at"]),
    )


def _row_to_belief(row: sqlite3.Row) -> Belief:
    keys = row.keys()
    corroboration_count = int(row["corroboration_count"]) if "corroboration_count" in keys else 0
    # retention_class column added in v1.6 (#290). Pre-migration rows
    # don't have it — fall back to RETENTION_UNKNOWN. The store __init__
    # runs the ALTER on open, so this branch is mainly for queries that
    # project a custom column list excluding the new column.
    retention_class = (
        row["retention_class"] if "retention_class" in keys
        else RETENTION_UNKNOWN
    )
    # valid_to column added in v2.1 (#548). Pre-migration rows default
    # to None (active). Same fallback pattern as retention_class.
    valid_to = row["valid_to"] if "valid_to" in keys else None
    # scope column added in v3.0 (#688). Pre-migration rows default to
    # 'project' (the correct local-only semantics for existing beliefs).
    scope = row["scope"] if "scope" in keys else BELIEF_SCOPE_PROJECT
    # project_context column added in v3.2 (#858). Pre-migration rows
    # and queries that project a custom column list without it default
    # to '' — the cross-context "no filter" marker.
    project_context = row["project_context"] if "project_context" in keys else ""
    # last_confirmed_at column added in v3.5 (#936). Pre-migration rows
    # and queries that project a custom column list without it default
    # to None — meaning never confirmed through the review workflow.
    last_confirmed_at = row["last_confirmed_at"] if "last_confirmed_at" in keys else None
    # lock_tier column added in v3.7 (#1016-B). Pre-migration rows and
    # queries projecting a custom column list without it default to
    # 'frozen' — the always-verbatim tier, preserving prior behaviour.
    lock_tier = row["lock_tier"] if "lock_tier" in keys else DEFAULT_LOCK_TIER
    lock_expires_at = (
        row["lock_expires_at"] if "lock_expires_at" in keys else None
    )
    lock_trigger = (
        row["lock_trigger"] if "lock_trigger" in keys else None
    )
    lock_project = (
        row["lock_project"] if "lock_project" in keys else None
    )
    agent_type = (
        row["agent_type"] if "agent_type" in keys else None
    )
    return Belief(
        id=row["id"],
        content=row["content"],
        content_hash=row["content_hash"],
        alpha=row["alpha"],
        beta=row["beta"],
        type=row["type"],
        lock_level=row["lock_level"],
        locked_at=row["locked_at"],
        created_at=row["created_at"],
        last_retrieved_at=row["last_retrieved_at"],
        session_id=row["session_id"],
        origin=row["origin"],
        corroboration_count=corroboration_count,
        retention_class=retention_class,
        valid_to=valid_to,
        scope=scope,
        project_context=project_context,
        last_confirmed_at=last_confirmed_at,
        lock_tier=lock_tier,
        lock_expires_at=lock_expires_at,
        lock_trigger=lock_trigger,
        lock_project=lock_project,
        agent_type=agent_type,
    )


def _row_to_session(row: sqlite3.Row) -> Session:
    return Session(
        id=row["id"],
        started_at=row["started_at"],
        completed_at=row["completed_at"],
        model=row["model"],
        project_context=row["project_context"],
    )


def _row_to_edge(row: sqlite3.Row, *, has_writer: bool = True) -> Edge:
    # row["anchor_text"] safe: v1.2 migration guarantees the column on
    # any store this code instantiates. Legacy rows return None. Caller
    # probes `edges` once per connection so `_row_to_edge` avoids per-row
    # `row.keys()` allocations (#2089).
    return Edge(
        src=row["src"],
        dst=row["dst"],
        type=row["type"],
        weight=row["weight"],
        anchor_text=row["anchor_text"],
        writer=row["writer"] if has_writer else None,
    )


def _row_to_edge_log(row: sqlite3.Row) -> EdgeLogEntry:
    return EdgeLogEntry(
        src=str(row["src"]),
        dst=str(row["dst"]),
        type=str(row["type"]),
        weight=float(row["weight"]),
        anchor_text=row["anchor_text"],
        writer=row["writer"],
        applied=bool(row["applied"]),
        created_at=str(row["created_at"]),
    )


def _edge_to_log_entry(edge: Edge) -> EdgeLogEntry:
    return EdgeLogEntry(
        src=edge.src,
        dst=edge.dst,
        type=edge.type,
        weight=edge.weight,
        anchor_text=edge.anchor_text,
        writer=edge.writer,
        applied=False,
        created_at="",
    )


#: SQL predicate for an edge row the default readers use: every row but
#: onboarding's (`models.EDGE_WRITER_ONBOARD`), which are written but not
#: used until the edge study reports. `_E_EDGE_IN_USE` is the same test on
#: an `edges e` alias.
_EDGE_IN_USE: Final[str] = f"writer IS NOT '{EDGE_WRITER_ONBOARD}'"


def shadow_edges_without_writer(conn: sqlite3.Connection) -> bool:
    """Let edge reads run on a read-only store from before `edges.writer`.

    A read-only connection runs no migration, and edge readers select or
    filter on `writer`. A temporary view named `edges` takes precedence
    over `main.edges` for this connection and reads every row as
    unmarked. It lives in the connection's temp schema, so the file is
    not written. Returns whether an `edges` table (now with `writer`) exists.
    """
    cols = {r[1] for r in conn.execute("PRAGMA main.table_info(edges)")}
    if cols and "writer" not in cols:
        conn.execute(
            "CREATE TEMP VIEW edges AS SELECT *, NULL AS writer FROM main.edges"
        )
    return bool(cols)
_E_EDGE_IN_USE: Final[str] = f"e.{_EDGE_IN_USE}"


def _in_use(edges: list[Edge]) -> list[Edge]:
    """`edges` without onboarding's rows, for reads that can't filter in
    SQL (a peer store may predate the `writer` column)."""
    return [e for e in edges if e.writer != EDGE_WRITER_ONBOARD]


def _row_to_feedback(row: sqlite3.Row) -> FeedbackEvent:
    return FeedbackEvent(
        id=row["id"],
        belief_id=row["belief_id"],
        valence=row["valence"],
        source=row["source"],
        created_at=row["created_at"],
    )


# #1161. Batch size for migration `... IN (?, ?, ...)` predicates.
# SQLite's SQLITE_LIMIT_VARIABLE_NUMBER is 32766 on current builds and
# 999 on builds older than 3.32, and the effective value depends on the
# interpreter's bundled library rather than on anything this package
# controls. A migration that binds one parameter per affected row hits
# that ceiling as `sqlite3.OperationalError: too many SQL variables` —
# which, raised from a one-shot pass inside `__init__`, is the same
# unopenable-store failure mode as the edge collision. A fixed, small
# batch is well under both limits and keeps the behaviour identical
# across interpreters instead of varying with the host's SQLite.
#
# The bound is 999/2, not 999: the edge cleanup binds each chunk twice
# (`src IN (...) OR dst IN (...)`), so a chunk of 500 would bind 1000
# parameters and reintroduce the very error this constant prevents.
_MIGRATION_PARAM_CHUNK: Final[int] = 400


def _param_chunks(
    ids: Sequence[str], size: int = _MIGRATION_PARAM_CHUNK
) -> Iterator[list[str]]:
    """Yield `ids` in fixed-size lists for SQL `IN (...)` predicates.

    Empty input yields nothing, so a caller's loop body is skipped
    rather than executing a syntactically invalid `IN ()`.
    """
    for start in range(0, len(ids), size):
        yield list(ids[start:start + size])


def _drop_stale_ingest_log(conn: sqlite3.Connection) -> None:
    """Drop a pre-#205 experimental `ingest_log` table if present.

    Some local stores carry a stale `ingest_log` from prior off-branch
    experimentation (id INTEGER PK, `raw_meta_json` column, no
    `session_id`). The schema never landed on main, never persisted
    data, and is incompatible with the v2.0 #205 contract. We drop it
    on open if (a) it exists, AND (b) its column set differs from the
    canonical v2.0 schema, AND (c) it holds zero rows.

    Idempotent: a table that already matches the canonical schema is
    left alone. A non-empty stale table is left alone (operator must
    intervene; we will not silently destroy data).
    """
    cur = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='ingest_log'"
    )
    if cur.fetchone() is None:
        return
    cols = {
        r["name"] for r in conn.execute("PRAGMA table_info(ingest_log)").fetchall()
    }
    canonical = {
        "id", "ts", "source_kind", "source_path", "raw_text", "raw_meta",
        "derived_belief_ids", "derived_edge_ids", "classifier_version",
        "rule_set_hash", "session_id",
    }
    if cols == canonical:
        return
    n = conn.execute("SELECT COUNT(*) AS n FROM ingest_log").fetchone()["n"]
    if n != 0:
        # Operator must inspect: leaving the table in place will surface
        # as a CREATE INDEX failure later, which is the right signal.
        return
    conn.execute("DROP TABLE ingest_log")


_SCHEMA_CHANGED_MSG: Final[str] = "schema has changed"
_SCHEMA_RETRY_ATTEMPTS: Final[int] = 3

_RetryT = TypeVar("_RetryT")


def _retry_on_schema_change(
    op: Callable[[], _RetryT], *, attempts: int = _SCHEMA_RETRY_ATTEMPTS
) -> _RetryT:
    """Run `op`, retrying only `SQLITE_SCHEMA` ("schema has changed").

    #1310. SQLite raises `OperationalError: database schema has changed`
    when the schema cookie moves between a statement's prepare and its
    step — i.e. another connection committed DDL in between. Two
    processes opening the same store both run the open-time
    `CREATE TABLE IF NOT EXISTS` battery, so this is reachable on every
    multi-worktree open. `busy_timeout` does not cover it: that pragma
    retries `database is locked`, a different error.

    Re-preparing against the new cookie is the entire fix, so `op` must
    be idempotent. Every other `OperationalError` propagates unchanged —
    a malformed statement must stay loud rather than be retried into
    silence. `attempts` is bounded so a schema that keeps changing
    fails instead of spinning forever.
    """
    for i in range(attempts):
        try:
            return op()
        except sqlite3.OperationalError as e:
            if _SCHEMA_CHANGED_MSG not in str(e) or i == attempts - 1:
                raise
    # Unreachable: the loop either returns or raises on the last pass.
    raise AssertionError("attempts must be >= 1")


def _execute_reprepare(
    conn: sqlite3.Connection,
    stmt: str,
    *,
    attempts: int = _SCHEMA_RETRY_ATTEMPTS,
) -> sqlite3.Cursor:
    """Execute one parameterless statement, re-preparing on SQLITE_SCHEMA.

    #1310. Statement-level sibling of `_retry_on_schema_change`, used by
    the open-time DDL loops so the common case re-runs one `CREATE TABLE
    IF NOT EXISTS` rather than restarting the whole battery. The battery
    is wrapped as well — reads and parameterised writes are exposed to
    the same race, and a per-call-site patch would leave gaps as the
    constructor grows.
    """
    return _retry_on_schema_change(
        lambda: conn.execute(stmt), attempts=attempts
    )


def _ingest_row_to_dict(row: sqlite3.Row) -> dict[str, object]:
    """Decode an `ingest_log` sqlite row into a Python dict.

    JSON-encoded TEXT columns (raw_meta, derived_belief_ids,
    derived_edge_ids) are deserialized; absent values become None.
    Used by `MemoryStore.get_ingest_log_entry` and the validation
    harness.
    """
    def _maybe_json(v: object) -> object:
        if v is None:
            return None
        return json.loads(str(v))

    return {
        "id": str(row["id"]),
        "ts": str(row["ts"]),
        "source_kind": str(row["source_kind"]),
        "source_path": row["source_path"],
        "raw_text": str(row["raw_text"]),
        "raw_meta": _maybe_json(row["raw_meta"]),
        "derived_belief_ids": _maybe_json(row["derived_belief_ids"]),
        "derived_edge_ids": _maybe_json(row["derived_edge_ids"]),
        "classifier_version": row["classifier_version"],
        "rule_set_hash": row["rule_set_hash"],
        "session_id": row["session_id"],
    }


def _row_to_onboard_session(row: sqlite3.Row) -> OnboardSession:
    return OnboardSession(
        session_id=row["session_id"],
        repo_path=row["repo_path"],
        state=row["state"],
        candidates_json=row["candidates_json"],
        created_at=row["created_at"],
        completed_at=row["completed_at"],
        pairs_json=row["pairs_json"] if "pairs_json" in row.keys() else None,
    )


#: Hex characters of the sha256 digest that form a core-gate batch id.
CORE_GATE_BATCH_ID_LEN: Final[int] = 16

#: Most content hashes bound into one `IN (...)` label lookup. Far under
#: SQLite's host-parameter limit on every supported build.
_CORE_GATE_LOOKUP_CHUNK: Final[int] = 500


def core_gate_batch_id(
    classifier_version: str, content_hashes: Iterable[str], created_at: str,
) -> str:
    """The deterministic id of a core-gate batch (#1638).

    The first `CORE_GATE_BATCH_ID_LEN` hex characters of the sha256 of
    the classifier version, the creation timestamp, and the batch's
    content hashes in sorted order, NUL-separated. The same inputs give
    the same id in any process and in any item order.
    """
    parts = [classifier_version, created_at, *sorted(content_hashes)]
    digest = hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()
    return digest[:CORE_GATE_BATCH_ID_LEN]


def _core_gate_items_json(items: Sequence[CoreGateBatchItem]) -> str:
    """Canonical `items_json`: ordered by index, compact, sorted keys."""
    return json.dumps(
        [
            {
                "index": item.index,
                "belief_id": item.belief_id,
                "content_hash": item.content_hash,
            }
            for item in sorted(items, key=lambda i: i.index)
        ],
        separators=(",", ":"),
        sort_keys=True,
    )


def _row_to_core_gate_batch(row: sqlite3.Row) -> CoreGateBatch:
    raw: list[dict[str, object]] = json.loads(row["items_json"])
    items = tuple(
        CoreGateBatchItem(
            index=int(str(d["index"])),
            belief_id=str(d["belief_id"]),
            content_hash=str(d["content_hash"]),
        )
        for d in raw
    )
    return CoreGateBatch(
        batch_id=row["batch_id"],
        classifier_version=row["classifier_version"],
        origin=row["origin"],
        session_id=row["session_id"],
        items=items,
        created_at=row["created_at"],
        accepted_at=row["accepted_at"],
    )


def hash_query(query: str) -> str:
    """Digest a prompt for the `exploration_events.query_hash` column.

    `sha256(...)[:16]`, the same shape the rest of the store uses for
    content-addressed ids. Exposed so a reader can recompute the digest
    for a known query and match it against a stored row without the
    table ever holding the prompt itself.
    """
    return hashlib.sha256(query.encode("utf-8")).hexdigest()[:16]



# #1635: one definition of a belief's corroboration episodes, used by
# `MemoryStore.corroboration_episodes` and by both promotion selectors so
# none of them can drift from the others. A belief's sightings are its
# `created_at` and each corroboration row's `ingested_at`, taken as
# `julianday` instants -- not as text, because rows mix `Z` and `+HH:MM`
# offsets and text order is not time order. An unparseable timestamp is
# NULL and drops out. Consecutive sightings at least the gap apart start a
# new episode. `julianday` keeps time to the millisecond, and its
# arithmetic puts an exact hour at 3599.99998 seconds, so the difference
# is rounded to the millisecond: an exact hour counts, and so can a gap
# within a millisecond of it, while 3599.998 seconds does not. Only
# beliefs with at least one corroboration row are listed.
_CORROBORATION_EPISODES_SQL: Final[str] = f"""
    SELECT belief_id,
           1 + SUM(CASE WHEN prev IS NOT NULL
                         AND ROUND((t - prev) * 86400.0, 3)
                             >= {CORROBORATION_EPISODE_GAP_SECONDS}
                    THEN 1 ELSE 0 END) AS episodes
    FROM (
        SELECT belief_id, t,
               LAG(t) OVER (PARTITION BY belief_id ORDER BY t) AS prev
        FROM (
            SELECT b.id AS belief_id, julianday(b.created_at) AS t
            FROM beliefs b
            WHERE EXISTS (
                SELECT 1 FROM belief_corroborations c WHERE c.belief_id = b.id
            )
            UNION ALL
            SELECT belief_id, julianday(ingested_at) AS t
            FROM belief_corroborations
        )
        WHERE t IS NOT NULL
    )
    GROUP BY belief_id
"""  # noqa: S608 -- interpolates module constant CORROBORATION_EPISODE_GAP_SECONDS


# #1660: a timestamp column ending in a numeric UTC offset, with or
# without the colon (`-08:00`, `-0800`). `{col}` is a trusted column name.
_NUMERIC_OFFSET_SQL: Final[str] = (
    "({col} GLOB '*[+-][0-9][0-9]:[0-9][0-9]' "
    "OR {col} GLOB '*T*[+-][0-9][0-9][0-9][0-9]')"
)


def _is_commit_self_reread(
    existing: Belief, source_type: str, session_id: str | None,
) -> bool:
    """True when commit ingest hits a belief its own session created
    (#1698). See `MemoryStore.insert_or_corroborate`."""
    return (
        source_type == CORROBORATION_SOURCE_COMMIT_INGEST
        and session_id is not None
        and existing.session_id == session_id
    )


# #1650: the audit source `promotion.revert_evidence_promotion` writes. Kept
# here as a literal because `promotion` imports `store`; a test pins the two
# together.
_SOURCE_REVERT_EVIDENCE: Final[str] = "promotion:revert_evidence"


@dataclass(frozen=True)
class _CommitTripleUndoBuckets:
    belief_rows: list[tuple[str, str]]
    fts_rows: list[tuple[str, str]]
    edge_rows: list[tuple[str, str]]
    edge_log_rows: list[tuple[str, str]]
    child_rows: list[tuple[str, str]]
    log_restores: list[str]


@dataclass(frozen=True)
class _IdenticalRestoreKeys:
    belief_ids: set[str]
    edge_keys: set[tuple[str, str, str]]
    edge_log_keys: set[tuple[str, str, str]]


class MemoryStore:
    """SQLite store. Pass `:memory:` for tests, a path otherwise."""

    def __init__(
        self,
        path: str,
        *,
        project_context_default: str = "",
        default_scope: str = BELIEF_SCOPE_PROJECT,
        read_only: bool = False,
        busy_timeout_ms: int = 5000,
        create: bool = True,
        version_vectors: bool | None = None,
    ) -> None:
        """Open the store. `read_only=True` opens a diagnostic-safe handle.

        #1328. A bare open is a **write**: it runs the DDL battery, any
        pending migrations, the `schema_meta` seed, `_resolve_local_scope_id`
        (which generates and persists an id on a store that has none), and —
        since #1314 — `sweep_expired_locks`, which flips a user's expired
        locks to unlocked. Two shipped benchmarks pointed their `--store`
        default at the live `.git/aelfrice/memory.db` and therefore mutated
        the corpus they existed to measure; the sweep was observed changing
        `lock_level` on a real belief with no analysis code having run.

        `read_only=True` opens the file `mode=ro` and skips the entire
        open-time write window. SQLite then refuses writes at the engine
        level, so the guarantee does not rest on the caller's discipline —
        which is the point, since the previous guarantee was a sentence in a
        docstring and it did not hold.

        The schema is taken as found: no migration runs, so a store written
        by an older binary is read at whatever shape it has. That is correct
        for a diagnostic (it should observe the store, not upgrade it) and
        wrong for anything that needs the current schema, which is why this
        is opt-in rather than the default.

        `busy_timeout_ms` is how long a statement waits on another
        connection's lock, the open-time read included. The default, 5000,
        is the one every store has used (#89). A reader that must not
        stall, such as a hook reading the user-scope store (#1681), passes
        a short one and treats a timeout as an unreadable store.

        `create=False` opens a writable handle `mode=rw`, which fails with
        `SQLITE_CANTOPEN` instead of creating a missing file. A reporting
        command passes it so a store deleted after its presence check is
        not recreated (#2025). Writers keep the default.
        """
        # #970: repo identity stamped on new project-scope, non-user-locked
        # beliefs whose project_context is ''. Empty (the default) disables
        # stamping and the backfill — direct callers that open a store
        # without a repo identity keep the pre-#970 cross-context behaviour.
        # db_paths._open_store() injects the value derived from the DB path.
        validate_belief_scope(default_scope)
        self._default_scope: str = default_scope
        self._project_context_default: str = project_context_default
        self._version_vectors_enabled: bool = (
            False if read_only else is_version_vectors_enabled(version_vectors)
        )
        # #1135 write-group batching. Non-zero depth suppresses the
        # per-call commits issued by mutation methods (via `_commit`);
        # `transaction()` commits once at outermost exit. Must exist
        # before the schema battery below — the one-shot migration
        # helpers commit through `_commit` too.
        self._txn_depth: int = 0
        self._pending_invalidation: bool = False
        self._pending_structural_invalidation: bool = False
        self._pending_delete_scrub: bool = False
        # #1135: retained for sidecar-file placement (persistent BM25F
        # index). ":memory:" disables persistence.
        self._db_path: str = path
        # #1177: tri-state for the TEMP tables backing the disjunctive
        # MATCH builder. None = not attempted, True/False = built or not
        # available on this SQLite. Built lazily so a store that never
        # searches never pays for them.
        self._fts5_probe_state: bool | None = None
        # #1176: (store_generation, active_belief_count) memo for the
        # fan-effect lane. `None` = not yet computed.
        self._active_count_memo: tuple[int, int] | None = None
        self._read_only: bool = read_only
        self._conn: sqlite3.Connection = self._open_connection(
            path,
            read_only=read_only,
            busy_timeout_ms=busy_timeout_ms,
            create=create,
        )
        self._invalidation_callbacks: list[Callable[[], None]] = []
        self._structural_invalidation_callbacks: list[Callable[[], None]] = []
        self._confidence_moved_cache: bool = False
        # #1310: the whole open-time schema window runs under one
        # schema-cookie retry, not just the DDL loops. Every statement
        # in it — the `_drop_stale_ingest_log` reads, the schema_meta
        # queries, the backfill writes, and `_resolve_local_scope_id` —
        # is exposed to a concurrent opener committing DDL between
        # prepare and step. The window is idempotent by construction
        # (IF NOT EXISTS / OR IGNORE / marker-gated), so re-running it
        # is safe. See `_retry_on_schema_change`.
        if read_only:
            # #1328: no DDL, no migrations, no seed, no sweep. The scope id
            # is read if present and left absent otherwise — generating one
            # is a write, and a diagnostic has no business minting the
            # federation identity of the store it is inspecting.
            self._local_scope_id = self._read_only_scope_id()
            self._edges_has_writer: bool = self._shadow_edges_without_writer()
        else:
            self._local_scope_id: str = _retry_on_schema_change(
                self._apply_open_schema
            )
            self._edges_has_writer = True
        self._spine_backfill_result: object | None = None
        self._run_open_migrations()
        # #1135: process-lifetime BM25F cache slot, managed by
        # `aelfrice.retrieval._store_scoped_bm25f_cache`. Typed loosely
        # to avoid a store->bm25 import cycle. One cache per store also
        # means one invalidation-callback subscription per store — the
        # pre-#1135 per-retrieve construction leaked one callback per
        # query on long-running processes.
        self._bm25f_shared_cache: object | None = None
        # #1893: process-lifetime HRR structural-index cache slot, managed
        # by `aelfrice.retrieval._store_scoped_hrr_struct_cache`. Typed
        # loosely to avoid a store->hrr_index import cycle.
        self._hrr_struct_shared_cache: object | None = None
        # #655 read-only federation. Peer DBs are opened on demand via
        # `federation.open_peer_connection`; the deps list itself is
        # cached eagerly so `aelf health` can report missing peers
        # without paying a per-peer connect cost.
        self._peer_deps: list = []  # list[federation.PeerDep]; lazy fill
        self._peer_handles: dict[str, sqlite3.Connection] = {}
        self._peer_deps_loaded: bool = False
        # #2043 / #1959 / #1964: lazy schema helpers keep open-time statement counts at zero.

    @staticmethod
    def _open_connection(
        path: str,
        *,
        read_only: bool,
        busy_timeout_ms: int,
        create: bool,
    ) -> sqlite3.Connection:
        """Open and configure the SQLite connection for `MemoryStore`."""
        if read_only and path != ":memory:":
            # `mode=ro` requires the file to exist; a missing path raises
            # here rather than silently creating an empty store, which is
            # the right failure for a diagnostic pointed at the wrong file.
            conn = sqlite3.connect(
                read_only_uri(path), uri=True,
                timeout=busy_timeout_ms / 1000.0,
            )
            # #1416: prove the handle can actually READ before handing it
            # back. `sqlite3.connect` is lazy — it does not touch the
            # pager — so a WAL store whose `-shm` cannot be created in a
            # non-writable directory connects fine and then raises
            # `SQLITE_READONLY_DIRECTORY` from the first SELECT, wherever
            # that happens to be. One cheap probe here converts that into
            # one actionable error at the open site.
            try:
                conn.execute("SELECT count(*) FROM sqlite_master")
            except sqlite3.DatabaseError as exc:
                conn.close()
                if not is_readonly_open_failure(exc):
                    raise
                parent = os.path.dirname(os.path.abspath(path)) or "."
                raise ReadOnlyStoreUnavailable(
                    f"cannot read {path} without write access: SQLite needs "
                    f"to create the WAL sidecars (memory.db-shm/-wal) in "
                    f"{parent}, which is not writable, and no usable pair is "
                    f"already present ({exc}). Grant write access to that "
                    f"directory for one command, or run this against a store "
                    f"whose sidecars exist."
                ) from exc
            # #1416 AC4: a read-only handle runs no migration, so a store
            # older than the read surface must be refused *here* with a
            # migration instruction, not left to die on `no such table`
            # inside whichever command touched the missing one first.
            missing = READ_ONLY_REQUIRED_TABLES - {
                str(row[0])
                for row in conn.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type IN ('table', 'view')"
                )
            }
            if missing:
                conn.close()
                raise StoreSchemaTooOld(
                    f"{path} needs a migration this command cannot run: "
                    f"the read-only handle found no "
                    f"{', '.join(sorted(missing))} table. Opening the store "
                    f"with write access once migrates it — grant write "
                    f"access to the database and its directory, run any "
                    f"aelfrice command, then retry."
                )
        elif create or path == ":memory:" or _is_unc_path(path):
            # A UNC path keeps the plain open: its file URI would carry the
            # server as a host part, which SQLite refuses off Windows
            # ("invalid uri authority"); on Windows it is untested.
            conn = sqlite3.connect(path, timeout=busy_timeout_ms / 1000.0)
        else:
            conn = sqlite3.connect(
                _file_uri(path, "rw"), uri=True,
                timeout=busy_timeout_ms / 1000.0,
            )
        conn.row_factory = sqlite3.Row
        # WAL only meaningful on-disk; harmless on :memory:.
        # The documented WAL pairing: fsync on checkpoint, not on every
        # commit. Durability window is the WAL — an app crash loses
        # nothing; an OS crash can lose the tail of the WAL, which for a
        # memory store is re-derivable (ingest_log is append-only and
        # re-ingest is idempotent). Measured ~2x cheaper per commit than
        # the FULL default (#1135). Both are writes, so a read-only
        # handle skips them rather than relying on the except below.
        try:
            if not read_only:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
        except sqlite3.DatabaseError:
            pass
        # Block up to 5s waiting for a write lock instead of failing
        # with `database is locked` immediately. Required for safe
        # multi-worktree access where two processes share one .git/
        # aelfrice/memory.db. Per the v1.1.0 #89 concurrency tests.
        conn.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)}")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _run_open_migrations(self) -> None:
        """Run open-time guarded migrations and lock expiry sweep."""
        # #1161: every one-shot below runs through `_run_guarded_migration`
        # so a raising pass cannot make the store unopenable. Ordering is
        # unchanged and the guard does not alter the success path — see
        # that method for why a failure degrades rather than aborts.
        #
        # v1.3 entity-index one-shot backfill. Skipped on a v1.3-fresh
        # store (no rows in beliefs yet) — the marker just stamps to
        # the current time so the next open is a no-op. Idempotent.
        self._run_guarded_migration(self._maybe_backfill_entity_index)
        # v1.5.0 #204 version-vector backfill (opt-in since #1917).
        if self._version_vectors_enabled:
            self._run_guarded_migration(self._maybe_backfill_version_vectors)
        # v3.x #970 project_context backfill. Stamps the repo identity
        # onto pre-existing eligible rows the first time a binary opens
        # this DB with a non-empty default. Idempotent; no-op when the
        # default is '' (direct opens). Locked/global rows stay ''.
        self._run_guarded_migration(self._maybe_backfill_project_context)
        # #1948 user-store scope backfill. When opened as the user lock
        # store (`default_scope='user'`), rewrite legacy scope='project'
        # rows to scope='user' once. Skip calling the migration wrapper on
        # non-user stores so normal project opens avoid an extra schema_meta lookup.
        if self._default_scope == BELIEF_SCOPE_USER:
            self._run_guarded_migration(self._maybe_backfill_user_scope)
        # v2.x #263 legacy log synthesis. Must run BEFORE the log
        # version-vector backfill so synthesized rows are included in
        # the backfill's INSERT OR IGNORE pass on the same open.
        self._run_guarded_migration(self._maybe_synthesize_legacy_log_rows)
        # v2.0 #205 ingest_log version-vector backfill (opt-in since #1917).
        if self._version_vectors_enabled:
            self._run_guarded_migration(self._maybe_backfill_log_version_vectors)
        # #762 retype `belief_corroborations.belief_id` INTEGER -> TEXT
        # on legacy DBs. Must run BEFORE _maybe_consolidate_content_hash_
        # duplicates because that pass writes synthetic corroboration
        # rows whose TEXT belief ids fail the FK against the legacy
        # INTEGER column. Idempotent; no-op on canonical stores.
        self._run_guarded_migration(
            self._maybe_retype_belief_corroborations_belief_id
        )
        # #219 content_hash dedup. Must run BEFORE the table-swap that
        # adds UNIQUE(content_hash) so we eliminate all duplicates first.
        self._run_guarded_migration(
            self._maybe_consolidate_content_hash_duplicates
        )
        # #219 UNIQUE(content_hash). Table-swap migration; runs once
        # after the dedup pass guarantees no duplicates remain — the
        # method re-checks that precondition itself rather than trusting
        # it, because the dedup pass above is now allowed to fail.
        self._run_guarded_migration(self._maybe_apply_content_hash_unique)
        # #1020 corroboration source dedup + UNIQUE(belief_id, session,
        # source). Runs AFTER the content_hash consolidation above, which
        # rewrites belief_corroborations FK ids and inserts synthetic
        # rows — doing our dedup/UNIQUE first could collide with those
        # rewrites on a store upgrading past both migrations at once.
        # Idempotent; no-op on fresh / already-deduped stores.
        self._run_guarded_migration(self._maybe_dedup_corroboration_sources)
        # v3.0 #644 speculative_hash_v2 rehash. Re-derives
        # `content_hash` for every existing speculative belief using the
        # new (constituent_set, generator) key. Must run AFTER the
        # content-hash UNIQUE swap so any same-key collisions raise
        # cleanly. Idempotent via SCHEMA_META marker.
        self._run_guarded_migration(self._maybe_rehash_speculative_v2)
        # #1314 time-boxed locks. Not a one-shot: this runs on every
        # open, because expiry is materialized by this sweep rather than
        # evaluated as a predicate. It has to land before any read that
        # consults `lock_level`, and store open is that chokepoint.
        # Guarded like the passes above so a sweep failure degrades the
        # store rather than making it unopenable — the cost of a skipped
        # sweep is a lock that stays injected one session too long,
        # which is strictly better than a store that will not open.
        # #1945 one-time unlock of retired rows older releases left
        # locked. Before the expiry sweep, so a retired lock that is also
        # past its window is recorded as ended by the retire, which it was.
        self._run_guarded_migration(self._maybe_clear_retired_locks)
        # #1984 one-time scrub of pre-#1946 deleted ingest_log rows and
        # neighbor prior_text / anchor_text copies.
        self._run_guarded_migration(self._maybe_purge_pre_1946_ingest_text)
        # #2003 per-store one-shot temporal-spine backfill (after legacy log
        # synthesis and dedup so session_belief_ids_ordered sees canonical rows).
        self._run_guarded_migration(self._maybe_backfill_temporal_spine)
        self._run_guarded_migration(self.sweep_expired_locks)
        self._lock_columns_checked: bool = False
        self._agent_type_column_checked: bool = False
        self._lock_trigger_proposals_ensured: bool = False
        self._edge_log_ensured: bool = False

    def _ensure_lock_columns(self) -> bool:
        """Ensure ``beliefs.lock_trigger`` and ``beliefs.lock_project`` exist (#2043, #1959).

        Fresh stores include both columns directly in ``_SCHEMA``; this lazy
        upgrade only runs when writing to a legacy store, keeping
        ``MemoryStore.__init__`` statement counts unchanged.
        """
        if self._read_only:
            return False
        if self._lock_columns_checked:
            return True
        cols = {
            str(r[1])
            for r in self._conn.execute("PRAGMA table_info(beliefs)").fetchall()
        }
        for col_name in ("lock_trigger", "lock_project"):
            if col_name not in cols:
                _execute_reprepare(
                    self._conn,
                    f"ALTER TABLE beliefs ADD COLUMN {col_name} TEXT",
                )
        self._lock_columns_checked = True
        return True

    def _ensure_lock_trigger_column(self) -> bool:
        return self._ensure_lock_columns()

    def _ensure_agent_type_column(self) -> bool:
        """Ensure ``beliefs.agent_type`` exists on a writable store (#1964).

        Fresh stores include ``agent_type`` directly in ``_SCHEMA``; this
        lazy upgrade only runs when writing to a legacy store created before
        #1964, keeping ``MemoryStore.__init__`` statement counts unchanged.
        """
        if self._read_only:
            return False
        if self._agent_type_column_checked:
            return True
        cols = {
            str(r[1])
            for r in self._conn.execute("PRAGMA table_info(beliefs)").fetchall()
        }
        if "agent_type" not in cols:
            _execute_reprepare(
                self._conn,
                "ALTER TABLE beliefs ADD COLUMN agent_type TEXT",
            )
        self._agent_type_column_checked = True
        return True

    def _ensure_optional_belief_columns(self, exc: sqlite3.OperationalError) -> bool:
        """Lazily add ``lock_trigger`` / ``lock_project`` / ``agent_type`` on legacy stores."""
        msg = str(exc).lower()
        upgraded = False
        if ("lock_trigger" in msg or "lock_project" in msg) and self._ensure_lock_columns():
            upgraded = True
        if "agent_type" in msg and self._ensure_agent_type_column():
            upgraded = True
        return upgraded

    def _ensure_lock_trigger_proposals_table(self) -> None:
        """Create ``lock_trigger_proposals`` lazily on first proposal write."""
        if self._lock_trigger_proposals_ensured:
            return
        _execute_reprepare(
            self._conn,
            """
            CREATE TABLE IF NOT EXISTS lock_trigger_proposals (
                id           TEXT PRIMARY KEY,
                belief_id    TEXT,
                statement    TEXT NOT NULL,
                trigger_json TEXT NOT NULL,
                proposed_by  TEXT NOT NULL DEFAULT 'agent',
                session_id   TEXT,
                created_at   TEXT NOT NULL,
                status       TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'approved', 'rejected')),
                resolved_at  TEXT
            )
            """,
        )
        _execute_reprepare(
            self._conn,
            "CREATE INDEX IF NOT EXISTS idx_lock_trigger_proposals_status "
            "ON lock_trigger_proposals(status, created_at DESC)",
        )
        self._lock_trigger_proposals_ensured = True

    def ensure_edge_log(self) -> None:
        """Ensure ``edge_log`` exists and migrate legacy ``POTENTIALLY_STALE`` rows (#2027)."""
        self._ensure_edge_log_table()

    def _ensure_edge_log_table(self) -> None:
        """Create ``edge_log`` lazily on first log write and migrate legacy
        ``POTENTIALLY_STALE`` rows out of ``edges`` atomically (#2027).

        Lazy creation keeps ``MemoryStore.__init__`` statement counts at zero.
        """
        if self._read_only or self._edge_log_ensured:
            return
        with self.transaction(immediate=True):
            _execute_reprepare(
                self._conn,
                """
                CREATE TABLE IF NOT EXISTS edge_log (
                    src         TEXT NOT NULL,
                    dst         TEXT NOT NULL,
                    type        TEXT NOT NULL,
                    weight      REAL NOT NULL DEFAULT 1.0,
                    anchor_text TEXT,
                    writer      TEXT,
                    applied     INTEGER NOT NULL DEFAULT 0 CHECK (applied IN (0, 1)),
                    created_at  TEXT NOT NULL,
                    PRIMARY KEY (src, dst, type)
                )
                """,
            )
            _execute_reprepare(
                self._conn,
                "CREATE INDEX IF NOT EXISTS idx_edge_log_dst_type "
                "ON edge_log(dst, type)",
            )
            _execute_reprepare(
                self._conn,
                "CREATE INDEX IF NOT EXISTS idx_edge_log_type_applied "
                "ON edge_log(type, applied)",
            )
            legacy = self._conn.execute(
                "SELECT src, dst, type, weight, anchor_text, writer "
                "FROM edges WHERE type = ?",
                (EDGE_POTENTIALLY_STALE,),
            ).fetchall()
            if legacy:
                now = datetime.now(timezone.utc).isoformat()
                for r in legacy:
                    self._conn.execute(
                        "INSERT OR IGNORE INTO edge_log "
                        "(src, dst, type, weight, anchor_text, writer, applied, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, 0, ?)",
                        (
                            r["src"],
                            r["dst"],
                            r["type"],
                            r["weight"],
                            r["anchor_text"],
                            r["writer"] if self._edges_has_writer else None,
                            now,
                        ),
                    )
                self._conn.execute(
                    "DELETE FROM edges WHERE type = ?",
                    (EDGE_POTENTIALLY_STALE,),
                )
                self._commit_mutation(structural=True)
        if self._txn_depth == 0:
            self._edge_log_ensured = True

    def _execute_clear_lock(
        self, sql: str, params: tuple[object, ...],
    ) -> sqlite3.Cursor:
        """Execute a lock-clearing UPDATE, upgrading legacy schemas if needed."""
        try:
            return self._conn.execute(sql, params)
        except sqlite3.OperationalError as exc:
            msg = str(exc).lower()
            if "lock_trigger" not in msg and "lock_project" not in msg:
                raise
            if self._ensure_lock_columns():
                return self._conn.execute(sql, params)
            fallback_sql = sql.replace(", lock_trigger = NULL", "").replace(
                ", lock_project = NULL", "",
            )
            return self._conn.execute(fallback_sql, params)

    def _apply_open_schema(self) -> str:
        """Run the open-time DDL + seed + backfill window; return scope id.

        Extracted from `__init__` (#1310) so the whole window can be
        re-run as a unit when a concurrent opener moves the schema
        cookie — see `_retry_on_schema_change`, which is the only
        intended caller. Idempotent: every statement here is
        `IF NOT EXISTS`, `OR IGNORE`/`OR REPLACE`, or gated on a
        `schema_meta` marker, so a second pass is a no-op.
        """
        _drop_stale_ingest_log(self._conn)
        for stmt in _SCHEMA:
            _execute_reprepare(self._conn, stmt)
        for stmt in _MIGRATIONS:
            try:
                _execute_reprepare(self._conn, stmt)
            except sqlite3.OperationalError as e:
                # Idempotency catches:
                #   - "duplicate column name: X" — ADD COLUMN already
                #     present (fresh v1.2 DB or prior migration pass).
                #   - "no such column: X" — DROP COLUMN already done
                #     (fresh DB that never had the column, or prior
                #     migration pass).
                # It does NOT catch "database schema has changed" — that
                # class is handled by the retry above/around, not here.
                msg = str(e)
                if (
                    "duplicate column name" not in msg
                    and "no such column" not in msg
                ):
                    raise
        for stmt in _POST_MIGRATION_INDEXES:
            _execute_reprepare(self._conn, stmt)
        # #1135: one-shot. Ran unguarded on every open pre-v4.2; the
        # marker matches the other schema_meta-gated passes. Rides the
        # single open commit below.
        # #1135: seed the durable mutation counter. Read-first: an
        # unconditional INSERT OR IGNORE would take the write lock on
        # every open even when the row exists, blocking behind any
        # concurrent writer's open transaction. Rides the single open
        # commit below. Two connections racing the first-ever seed both
        # pass the SELECT; OR IGNORE makes the second insert a no-op.
        seeded = self._conn.execute(
            "SELECT 1 FROM schema_meta WHERE key = ?",
            (SCHEMA_META_STORE_GENERATION,),
        ).fetchone()
        if seeded is None:
            self._conn.execute(
                "INSERT OR IGNORE INTO schema_meta (key, value) "
                "VALUES (?, '0')",
                (SCHEMA_META_STORE_GENERATION,),
            )
        marker = self._conn.execute(
            "SELECT value FROM schema_meta WHERE key = ?",
            (SCHEMA_META_ORIGIN_BACKFILL,),
        ).fetchone()
        if marker is None:
            for stmt in _BACKFILL_STATEMENTS:
                self._conn.execute(stmt)
            self._conn.execute(
                "INSERT OR REPLACE INTO schema_meta (key, value) "
                "VALUES (?, ?)",
                (
                    SCHEMA_META_ORIGIN_BACKFILL,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
        self._commit()
        # v1.5.0 #204 federation forward-compat. Resolve (or generate)
        # the local scope id BEFORE any belief/edge write path runs —
        # write hooks consume `_local_scope_id` to bump the
        # version-vector counter.
        return self._resolve_local_scope_id()

    def close(self) -> None:
        for conn in self._peer_handles.values():
            try:
                conn.close()
            except sqlite3.Error:
                # Peer handle close errors are not recoverable at teardown —
                # swallow so the local store close still runs.
                pass
        self._peer_handles.clear()
        self._conn.close()

    # --- Invalidation callbacks ------------------------------------------
    #
    # External components (e.g. `BM25IndexCache`, `graph_spectral`) register
    # a zero-arg callback
    # that is fired on every belief/edge mutation. Used to wipe derived
    # state — query result caches, materialized views — that depends on the
    # store's contents. Callback order is registration order; exceptions
    # raised by a callback propagate (better to fail loudly than silently
    # serve stale data).

    def add_invalidation_callback(self, fn: Callable[[], None]) -> None:
        """Register a zero-arg callback fired after every store mutation."""
        self._invalidation_callbacks.append(fn)

    def add_structural_invalidation_callback(self, fn: Callable[[], None]) -> None:
        """Register a zero-arg callback fired after structural mutations (#1893)."""
        self._structural_invalidation_callbacks.append(fn)

    def _fire_invalidation(self) -> None:
        # Inside a transaction() the mutation is not yet visible to
        # readers; defer to one post-commit fire so callbacks never
        # observe uncommitted state (#1135).
        if self._txn_depth > 0:
            self._pending_invalidation = True
            return
        for fn in self._invalidation_callbacks:
            fn()

    def _fire_structural_invalidation(self) -> None:
        """Fire structural-only invalidation callbacks, deferring inside txns."""
        if self._txn_depth > 0:
            self._pending_structural_invalidation = True
            return
        for fn in self._structural_invalidation_callbacks:
            fn()

    # --- Write-group batching (#1135) ------------------------------------

    def _commit(self) -> None:
        """Commit unless inside `transaction()` (outermost commit wins)."""
        if self._txn_depth == 0:
            self._conn.commit()

    def _commit_mutation(self, *, structural: bool = False) -> None:
        """Commit a belief/edge content mutation.

        Bumps the durable store generation in the same transaction as
        the mutation (so cross-process caches keyed on the generation
        can never observe a stale-but-matching pair), then commits and
        fires the in-process invalidation registry. When ``structural``
        is True, also bumps ``struct_generation`` and fires structural
        invalidation callbacks (#1893). Inside ``transaction()`` the bump
        rides the outer commit and the fire is deferred, like any other
        write.
        """
        self._conn.execute(
            "UPDATE schema_meta SET value = CAST(value AS INTEGER) + 1 "
            "WHERE key = ?",
            (SCHEMA_META_STORE_GENERATION,),
        )
        if structural:
            self._conn.execute(
                "INSERT INTO schema_meta (key, value) VALUES (?, '1') "
                "ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1",
                (SCHEMA_META_STRUCT_GENERATION,),
            )
        self._commit()
        self._fire_invalidation()
        if structural:
            self._fire_structural_invalidation()

    @property
    def db_path(self) -> str:
        """The path this store was opened with (":memory:" for tests)."""
        return self._db_path

    @property
    def read_only(self) -> bool:
        """True when this handle was opened `mode=ro` (#1328/#1416).

        Public because byte-invariance is not only SQLite's business: the
        retrieval path writes a BM25F sidecar *next to* the database, which
        the engine's read-only handle does nothing to prevent.
        """
        return self._read_only

    @property
    def transaction_open(self) -> bool:
        """True when a `transaction()` block or an implicit SQLite
        transaction is open on this handle.

        #1669: a pass that writes and then rolls back to measure a change
        must own its whole transaction. Inside an outer block, its
        rollback would either not happen or discard the caller's writes.
        """
        return self._txn_depth > 0 or self._conn.in_transaction

    def store_generation(self) -> int:
        """Durable belief/edge mutation counter (#1135).

        Monotonically increasing across processes; bumped inside the
        same transaction as every content mutation. Missing key (a DB
        created before v4.2 that has not been reopened) reads as 0.
        """
        row = self._conn.execute(
            "SELECT value FROM schema_meta WHERE key = ?",
            (SCHEMA_META_STORE_GENERATION,),
        ).fetchone()
        if row is None:
            return 0
        try:
            return int(row["value"])
        except (TypeError, ValueError):
            return 0

    def struct_generation(self) -> int:
        """Durable structural-mutation counter (#1893).

        Bumped only on mutations that change belief IDs or in-use edge
        topology. Missing key (a store with no structural mutations since
        #1893 shipped) reads as 0.
        """
        row = self._conn.execute(
            "SELECT value FROM schema_meta WHERE key = ?",
            (SCHEMA_META_STRUCT_GENERATION,),
        ).fetchone()
        if row is None:
            return 0
        try:
            return int(row["value"])
        except (TypeError, ValueError):
            return 0

    @contextmanager
    def transaction(self, *, immediate: bool = False) -> Iterator[None]:
        """Group multiple mutating calls into one SQLite transaction.

        Per-call commits inside the block are suppressed; one commit is
        issued at outermost exit. Measured 33x cheaper than
        commit-per-row for a 200-insert group (#1135). Invalidation
        callbacks fire once, after that commit, so derived caches never
        read uncommitted state. Reentrant: nested blocks join the
        outermost transaction. On exception the outermost block rolls
        the whole group back and re-raises; a caller that swallows an
        inner block's exception keeps the outer group's prior writes
        (the rollback happens only at depth zero).

        `immediate=True` issues `BEGIN IMMEDIATE` so the write lock is
        taken before the block's first statement instead of on its first
        write, and `busy_timeout` covers the wait. Use it when the block
        reads a row and then writes something derived from that read: a
        deferred transaction can be upgraded only if no other writer got
        there first, and losing that race surfaces as `SQLITE_BUSY`
        rather than as a wait. Ignored on a nested block (the outermost
        transaction already holds the lock) and when a transaction is
        somehow already open, so it is safe to pass unconditionally.
        """
        if immediate and self._txn_depth == 0 and not self._conn.in_transaction:
            self._conn.execute("BEGIN IMMEDIATE")
        self._txn_depth += 1
        try:
            yield
        except BaseException:
            self._txn_depth -= 1
            if self._txn_depth == 0:
                self._pending_invalidation = False
                self._pending_structural_invalidation = False
                self._pending_delete_scrub = False
                try:
                    self._conn.rollback()
                except sqlite3.Error:
                    # A rollback that itself fails (e.g. the handle was
                    # closed mid-group) must not mask the original
                    # exception propagating below.
                    pass
            raise
        self._txn_depth -= 1
        if self._txn_depth == 0:
            self._conn.commit()
            if self._pending_delete_scrub:
                self._pending_delete_scrub = False
                self._vacuum_and_checkpoint_after_delete()
            if self._pending_invalidation:
                self._pending_invalidation = False
                self._fire_invalidation()
            if self._pending_structural_invalidation:
                self._pending_structural_invalidation = False
                self._fire_structural_invalidation()

    # --- Schema meta (v1.3+ migration tracker) ---------------------------

    def get_schema_meta(self, key: str) -> str | None:
        """Return the value stored under `key` in schema_meta, or None.

        Used by v1.3+ migrations (entity-index backfill) to decide
        whether a one-shot pass has already run on this DB.
        """
        cur = self._conn.execute(
            "SELECT value FROM schema_meta WHERE key = ?", (key,)
        )
        row = cur.fetchone()
        return row["value"] if row else None

    def _run_guarded_migration(self, pass_: Callable[[], object]) -> bool:
        """Run a one-shot migration; record, don't propagate, a failure.

        #1161. `__init__` runs ten one-shot migrations. Before this
        guard, any exception from any of them escaped the constructor,
        and because every completion marker is stamped *after* the work,
        the next open re-ran the same pass and raised again. The store
        became unopenable by every entry point — CLI, hook, and MCP
        alike — with no way back short of hand-editing SQLite. That is
        the only failure mode in the store that destroys access to a
        user's whole memory corpus, so the trade here is deliberate:

        - An unopenable store is total loss of the corpus from the
          user's point of view.
        - A store that opens with one migration incomplete is degraded
          in a bounded, nameable way: it keeps whatever pre-migration
          shape it had, every read and write path still works, and a
          later build that fixes the pass retries it, because the
          completion marker was never stamped.

        The second is strictly better, so a raising pass is recorded and
        skipped rather than aborting the open. The failure lands in
        `schema_meta` under `migration_failed:<name>` (see
        `SCHEMA_META_MIGRATION_FAILED_PREFIX`) and on the `aelfrice`
        logger at ERROR, so it is visible rather than silent — the
        marker is what `aelf doctor` reports.

        This guard wraps only the `__init__` call sites. The migration
        methods themselves still raise, so a test or repair tool that
        calls one directly sees the exception unchanged.

        Returns True if the pass completed *or was skipped*, False only
        if it raised. The skip case is the #1328 read-only handle below:
        there is no third return value, and True is the fail-safe of the
        two, because False is consumed as "record a failure marker" —
        which is itself a write.
        """
        if self._read_only:
            # #1328: every pass here writes, and a read-only handle exists
            # precisely so a diagnostic cannot. Gated once here rather than
            # at each of the eleven call sites, so a twelfth added later is
            # covered without anyone remembering to cover it.
            return True
        name = getattr(pass_, "__name__", repr(pass_))
        key = f"{SCHEMA_META_MIGRATION_FAILED_PREFIX}{name}"
        try:
            pass_()
        except Exception as err:  # noqa: BLE001 — see docstring
            # A pass that raised mid-transaction may have left the
            # connection inside an open transaction (an explicit
            # BEGIN whose ROLLBACK also failed). Roll back so the
            # remaining migrations and the caller start clean.
            try:
                if self._conn.in_transaction:
                    self._conn.rollback()
            except sqlite3.DatabaseError:
                # Nothing useful to do if the rollback itself fails: the
                # migration has already failed, and raising here would
                # reintroduce the unopenable store this guard exists to
                # prevent. The log line below still reports the original
                # error, which is the actionable one.
                pass
            import logging
            logging.getLogger("aelfrice").error(
                "store migration %s failed; the store will open with this "
                "migration incomplete and will retry it on the next open. "
                "Run `aelf doctor` for details. Error: %r",
                name,
                err,
            )
            try:
                self.set_schema_meta(key, repr(err))
            except sqlite3.DatabaseError:
                # Recording the failure is best-effort: if even
                # schema_meta is unwritable the log line above is the
                # only signal, and opening still beats raising.
                pass
            return False
        # Clear a stale failure row once the pass succeeds, so doctor
        # stops reporting a problem the user no longer has.
        if self.get_schema_meta(key) is not None:
            self._conn.execute("DELETE FROM schema_meta WHERE key = ?", (key,))
            self._commit()
        return True

    def failed_migrations(self) -> dict[str, str]:
        """Map each one-shot migration that raised to its error repr.

        #1161. Empty on a healthy store. Populated by
        `_run_guarded_migration`; consumed by `aelf doctor` to surface a
        migration that could not complete but no longer bricks the open.
        """
        prefix = SCHEMA_META_MIGRATION_FAILED_PREFIX
        rows = self._conn.execute(
            "SELECT key, value FROM schema_meta WHERE key LIKE ? "
            "ORDER BY key ASC",
            (f"{prefix}%",),
        ).fetchall()
        return {str(r["key"])[len(prefix):]: str(r["value"]) for r in rows}

    def set_schema_meta(self, key: str, value: str) -> None:
        """Insert or replace one schema_meta row. Idempotent."""
        self._conn.execute(
            "INSERT OR REPLACE INTO schema_meta (key, value) VALUES (?, ?)",
            (key, value),
        )
        self._commit()

    # --- v1.5.0 #204 version-vector helpers ------------------------------

    @property
    def local_scope_id(self) -> str:
        """The stable per-DB scope id used for federation forward-compat.

        Generated on first open of a v1.5+ binary against this DB and
        persisted in `schema_meta`. Stays stable for the life of the
        DB; never rotated.
        """
        return self._local_scope_id

    def _shadow_edges_without_writer(self) -> bool:
        return shadow_edges_without_writer(self._conn)

    def _read_only_scope_id(self) -> str:
        """The persisted scope id, or `""` if the store has none (#1328).

        `_resolve_local_scope_id` mints and persists an id when the key is
        absent, which is a write. On a read-only handle the honest answer
        for a store that has never had one is "none" — the value is only
        consumed by the write paths (`_bump_belief_version` and friends),
        and those cannot run here anyway.

        Tolerates a store whose `schema_meta` table does not exist yet,
        because a read-only open runs no DDL and must not assume the
        current schema.
        """
        try:
            return self.get_schema_meta(SCHEMA_META_LOCAL_SCOPE_ID) or ""
        except sqlite3.DatabaseError:
            return ""

    def _resolve_local_scope_id(self) -> str:
        """Read the persisted scope id, generating one on first open."""
        existing = self.get_schema_meta(SCHEMA_META_LOCAL_SCOPE_ID)
        if existing:
            return existing
        new_scope = secrets.token_hex(16)
        self.set_schema_meta(SCHEMA_META_LOCAL_SCOPE_ID, new_scope)
        return new_scope

    @property
    def version_vectors_enabled(self) -> bool:
        """True when version-vector writes and backfills are enabled (#1917)."""
        return self._version_vectors_enabled

    def _bump_belief_version(self, belief_id: str) -> None:
        """Increment `belief_versions[belief_id, local_scope_id]` by 1.

        No-op unless version vectors are opted into (#1917).
        Called from every belief insert / update path. Local-write
        rule per the #204 spec: `vv[local_scope] += 1` on every
        write. Idempotent `INSERT ... ON CONFLICT DO UPDATE` (increment)
        on the composite PK keeps the row count bounded by
        `n_beliefs * n_scopes`.
        """
        if not self._version_vectors_enabled:
            return
        self._conn.execute(
            "INSERT INTO belief_versions (belief_id, scope_id, counter) "
            "VALUES (?, ?, 1) "
            "ON CONFLICT(belief_id, scope_id) "
            "DO UPDATE SET counter = counter + 1",
            (belief_id, self._local_scope_id),
        )

    def _bump_log_version(self, log_id: str) -> None:
        """Increment `log_versions[log_id, local_scope_id]` by 1.

        No-op unless version vectors are opted into (#1917).
        v2.0 #205. Mirrors `_bump_belief_version` so ingest_log rows
        carry the same federation-replication primitive as beliefs and
        edges.
        """
        if not self._version_vectors_enabled:
            return
        self._conn.execute(
            "INSERT INTO log_versions (log_id, scope_id, counter) "
            "VALUES (?, ?, 1) "
            "ON CONFLICT(log_id, scope_id) "
            "DO UPDATE SET counter = counter + 1",
            (log_id, self._local_scope_id),
        )

    def get_log_version_vector(self, log_id: str) -> dict[str, int]:
        """Return `{scope_id: counter}` for one ingest_log row.

        Empty dict for rows that pre-date the v2.0 backfill (until the
        next open triggers it). v2.0 #205.
        """
        cur = self._conn.execute(
            "SELECT scope_id, counter FROM log_versions WHERE log_id = ?",
            (log_id,),
        )
        return {str(r["scope_id"]): int(r["counter"]) for r in cur.fetchall()}

    def _bump_edge_version(self, src: str, dst: str, type_: str) -> None:
        """Increment `edge_versions[(src, dst, type), local_scope_id]`.

        No-op unless version vectors are opted into (#1917).
        """
        if not self._version_vectors_enabled:
            return
        self._conn.execute(
            "INSERT INTO edge_versions (src, dst, type, scope_id, counter) "
            "VALUES (?, ?, ?, ?, 1) "
            "ON CONFLICT(src, dst, type, scope_id) "
            "DO UPDATE SET counter = counter + 1",
            (src, dst, type_, self._local_scope_id),
        )

    def get_belief_version_vector(self, belief_id: str) -> dict[str, int]:
        """Return `{scope_id: counter}` for `belief_id`.

        Empty dict on a belief that has no version rows yet (e.g., a
        store row written by a pre-v1.5 binary that has not yet been
        backfilled). Federation reconcile (v3) consumes this map.
        """
        cur = self._conn.execute(
            "SELECT scope_id, counter FROM belief_versions "
            "WHERE belief_id = ?",
            (belief_id,),
        )
        return {str(r["scope_id"]): int(r["counter"]) for r in cur.fetchall()}

    def get_edge_version_vector(
        self, src: str, dst: str, type_: str,
    ) -> dict[str, int]:
        """Return `{scope_id: counter}` for the edge `(src, dst, type)`."""
        cur = self._conn.execute(
            "SELECT scope_id, counter FROM edge_versions "
            "WHERE src = ? AND dst = ? AND type = ?",
            (src, dst, type_),
        )
        return {str(r["scope_id"]): int(r["counter"]) for r in cur.fetchall()}

    def _maybe_backfill_version_vectors(self) -> int:
        """One-shot backfill stamping `{local_scope: 1}` on every
        pre-existing belief and edge that lacks a version row.

        No-op unless version vectors are opted into (#1917).
        Idempotent: stamped marker short-circuits subsequent opens.
        Re-running by dropping the marker also no-ops because of
        `INSERT OR IGNORE` against the composite PK.

        Returns the count of rows inserted across both tables.
        """
        if not self._version_vectors_enabled:
            return 0
        if self.get_schema_meta(SCHEMA_META_VERSION_VECTOR_BACKFILL):
            return 0
        scope = self._local_scope_id
        belief_cur = self._conn.execute(
            "INSERT OR IGNORE INTO belief_versions "
            "(belief_id, scope_id, counter) "
            "SELECT id, ?, 1 FROM beliefs",
            (scope,),
        )
        belief_inserted = belief_cur.rowcount or 0
        edge_cur = self._conn.execute(
            "INSERT OR IGNORE INTO edge_versions "
            "(src, dst, type, scope_id, counter) "
            "SELECT src, dst, type, ?, 1 FROM edges",
            (scope,),
        )
        edge_inserted = edge_cur.rowcount or 0
        self._commit()
        self.set_schema_meta(
            SCHEMA_META_VERSION_VECTOR_BACKFILL,
            datetime.now(timezone.utc).isoformat(),
        )
        return belief_inserted + edge_inserted

    def _maybe_backfill_project_context(self) -> int:
        """One-shot backfill stamping the repo identity on eligible rows.

        Stamps `_project_context_default` onto every project-scope,
        non-user-locked belief whose `project_context` is still '' (the
        #858 default). Locked (L0) and federation-shared rows are left ''
        so user-global truths and shared beliefs stay visible across
        contexts and survive an `aelf migrate` without being scoped to one
        repo (#970 decision 3).

        Idempotent: stamped marker short-circuits subsequent opens. No-op
        when no default is set (direct opens), so it never touches a store
        opened without a repo identity. Reversible by design —
        `UPDATE beliefs SET project_context=''` restores the prior state.

        Returns the count of rows stamped.
        """
        if not self._project_context_default:
            return 0
        if self.get_schema_meta(SCHEMA_META_PROJECT_CONTEXT_BACKFILL):
            return 0
        cur = self._conn.execute(
            "UPDATE beliefs SET project_context = ? "
            "WHERE project_context = '' AND scope = ? AND lock_level != ?",
            (self._project_context_default, BELIEF_SCOPE_PROJECT, LOCK_USER),
        )
        stamped = cur.rowcount or 0
        self._commit()
        self.set_schema_meta(
            SCHEMA_META_PROJECT_CONTEXT_BACKFILL,
            datetime.now(timezone.utc).isoformat(),
        )
        return stamped

    def _maybe_backfill_user_scope(self) -> int:
        """One-shot backfill setting scope='user' on legacy user-store rows (#1948)."""
        if self._default_scope != BELIEF_SCOPE_USER:
            return 0
        if self.get_schema_meta(SCHEMA_META_USER_SCOPE_BACKFILL):
            return 0
        cur = self._conn.execute(
            "UPDATE beliefs SET scope = ? WHERE scope = ?",
            (BELIEF_SCOPE_USER, BELIEF_SCOPE_PROJECT),
        )
        stamped = cur.rowcount or 0
        self._commit()
        self.set_schema_meta(
            SCHEMA_META_USER_SCOPE_BACKFILL,
            datetime.now(timezone.utc).isoformat(),
        )
        return stamped

    def _maybe_backfill_log_version_vectors(self) -> int:
        """Stamp `{local_scope: 1}` on every pre-existing ingest_log row.

        No-op unless version vectors are opted into (#1917).
        v2.0 #205. Same shape as `_maybe_backfill_version_vectors`:
        idempotent via the schema-meta marker. Runs once when a v2.0
        binary first opens a store that already has ingest_log rows
        but no log_versions entries (e.g. after the parallel-write
        phase ships and stores accumulate log rows before federation).
        """
        if not self._version_vectors_enabled:
            return 0
        if self.get_schema_meta(SCHEMA_META_LOG_VERSION_VECTOR_BACKFILL):
            return 0
        scope = self._local_scope_id
        cur = self._conn.execute(
            "INSERT OR IGNORE INTO log_versions (log_id, scope_id, counter) "
            "SELECT id, ?, 1 FROM ingest_log",
            (scope,),
        )
        inserted = cur.rowcount or 0
        self._commit()
        self.set_schema_meta(
            SCHEMA_META_LOG_VERSION_VECTOR_BACKFILL,
            datetime.now(timezone.utc).isoformat(),
        )
        return inserted

    def _maybe_synthesize_legacy_log_rows(self) -> int:
        """One-shot migration: synthesize a `source_kind=legacy_unknown`
        ingest_log row for every belief that has no log row pointing at it.

        v2.x #263. Pre-v2.0 stores accumulate beliefs through ingest
        paths that pre-date the parallel-write log; those beliefs have
        no `derived_belief_ids` coverage and are flagged as orphans by
        the reachability check. This migration backfills exactly one
        synthesized row per orphan belief, using:
          - ts          = belief.created_at
          - raw_text    = belief.content
          - session_id  = belief.session_id (NULL when absent)
          - source_path = NULL
          - derived_belief_ids = [belief.id]
          - all other nullable columns = NULL

        Idempotent: the `SCHEMA_META_LEGACY_LOG_SYNTH` marker is stamped
        on completion; subsequent opens short-circuit on the marker and
        return 0 without touching any rows.

        Must run BEFORE `_maybe_backfill_log_version_vectors` in `__init__`
        so the synthesized rows get their version-vector stamp on the same
        open.

        Returns the number of synthesized rows inserted.
        """
        if self.get_schema_meta(SCHEMA_META_LEGACY_LOG_SYNTH):
            return 0
        # Find beliefs whose id does not appear in any
        # derived_belief_ids JSON array. json_each is available in
        # SQLite ≥ 3.38 (standard in Python 3.12+). The subquery
        # builds the set of covered belief ids from all log rows.
        cur = self._conn.execute(
            """
            SELECT b.id, b.content, b.created_at, b.session_id
            FROM beliefs b
            WHERE b.id NOT IN (
                SELECT je.value
                FROM ingest_log il, json_each(il.derived_belief_ids) je
                WHERE il.derived_belief_ids IS NOT NULL
            )
            """
        )
        orphan_rows = cur.fetchall()
        inserted = 0
        for row in orphan_rows:
            belief_id = str(row["id"])
            log_id = ulid()
            ts = str(row["created_at"])
            raw_text = str(row["content"])
            session_id = row["session_id"]
            self._conn.execute(
                """
                INSERT INTO ingest_log (
                    id, ts, source_kind, source_path, raw_text, raw_meta,
                    derived_belief_ids, derived_edge_ids,
                    classifier_version, rule_set_hash, session_id
                )
                VALUES (?, ?, ?, NULL, ?, NULL, ?, NULL, NULL, NULL, ?)
                """,
                (
                    log_id,
                    ts,
                    INGEST_SOURCE_LEGACY_UNKNOWN,
                    raw_text,
                    json.dumps([belief_id]),
                    session_id,
                ),
            )
            self._bump_log_version(log_id)
            inserted += 1
        self._commit()
        self.set_schema_meta(
            SCHEMA_META_LEGACY_LOG_SYNTH,
            datetime.now(timezone.utc).isoformat(),
        )
        return inserted

    def _maybe_retype_belief_corroborations_belief_id(self) -> bool:
        """One-shot column-retype: `belief_corroborations.belief_id` to TEXT.

        #762. Some legacy DBs were created when the table shipped with
        `belief_id INTEGER`. `beliefs.id` is `TEXT PRIMARY KEY`, so the
        FK silently misses on every INSERT of a hex belief id and raises
        `FOREIGN KEY constraint failed`. `CREATE TABLE IF NOT EXISTS`
        never corrects the column on a pre-existing table, so the
        canonical DDL update was a no-op on affected stores.

        Detection uses `PRAGMA table_info(belief_corroborations)`. If
        `belief_id` reports type `INTEGER` (case-insensitive), the
        retype runs. Any other type — including the canonical `TEXT`,
        the legacy table missing entirely (handled by the prior
        `CREATE TABLE IF NOT EXISTS` in `_SCHEMA`), or a future shape —
        just stamps the marker without touching the table.

        Recipe (SQLite-recommended column retype):

          1. CREATE TABLE belief_corroborations_new (... belief_id TEXT ...)
          2. INSERT INTO belief_corroborations_new SELECT * FROM old
          3. DROP TABLE belief_corroborations
          4. ALTER TABLE belief_corroborations_new RENAME TO ...
          5. Recreate the index.

        Wrapped in `PRAGMA foreign_keys=OFF` per SQLite's altertable
        guidance — the toggle must be outside any transaction, so the
        swap runs in its own explicit BEGIN/COMMIT.

        Idempotent via `SCHEMA_META_CORROBORATIONS_BELIEF_ID_RETYPED`.
        Returns True if the swap ran, False if it was already applied
        or unnecessary.
        """
        if self.get_schema_meta(SCHEMA_META_CORROBORATIONS_BELIEF_ID_RETYPED):
            return False

        col_info = self._conn.execute(
            "PRAGMA table_info(belief_corroborations)"
        ).fetchall()
        if not col_info:
            # Table missing entirely — _SCHEMA's CREATE IF NOT EXISTS in
            # __init__ already created the canonical shape on this open.
            # Just stamp so we never re-check.
            self.set_schema_meta(
                SCHEMA_META_CORROBORATIONS_BELIEF_ID_RETYPED,
                datetime.now(timezone.utc).isoformat(),
            )
            return False

        belief_id_type: str | None = None
        for col in col_info:
            if str(col["name"]) == "belief_id":
                belief_id_type = str(col["type"]).upper()
                break

        if belief_id_type != "INTEGER":
            # Canonical TEXT (or anything that is not the broken
            # INTEGER affinity) — nothing to fix. Stamp marker.
            self.set_schema_meta(
                SCHEMA_META_CORROBORATIONS_BELIEF_ID_RETYPED,
                datetime.now(timezone.utc).isoformat(),
            )
            return False

        # Legacy INTEGER schema detected. Run the swap.
        self._conn.execute("PRAGMA foreign_keys=OFF")
        try:
            self._conn.execute("BEGIN")
            try:
                # Drop any leftover temp table from a failed prior attempt.
                self._conn.execute(
                    "DROP TABLE IF EXISTS belief_corroborations_new"
                )
                self._conn.execute(
                    """
                    CREATE TABLE belief_corroborations_new (
                        id                INTEGER PRIMARY KEY AUTOINCREMENT,
                        belief_id         TEXT    NOT NULL
                            REFERENCES beliefs(id) ON DELETE CASCADE,
                        ingested_at       TEXT    NOT NULL,
                        source_type       TEXT    NOT NULL,
                        session_id        TEXT,
                        source_path_hash  TEXT,
                        speaker           TEXT
                    )
                    """
                )
                # Carry rows over. Existing belief_id values are hex
                # strings that SQLite stored under INTEGER affinity as
                # TEXT (affinity coerces on INSERT; hex digits are not
                # valid INTEGER literals so the original value
                # survives). The straight copy preserves them.
                self._conn.execute(
                    "INSERT INTO belief_corroborations_new "
                    "(id, belief_id, ingested_at, source_type, "
                    "session_id, source_path_hash) "
                    "SELECT id, belief_id, ingested_at, source_type, "
                    "session_id, source_path_hash "
                    "FROM belief_corroborations"
                )
                self._conn.execute("DROP TABLE belief_corroborations")
                self._conn.execute(
                    "ALTER TABLE belief_corroborations_new "
                    "RENAME TO belief_corroborations"
                )
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS "
                    "idx_belief_corroborations_belief_id "
                    "ON belief_corroborations(belief_id)"
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        finally:
            self._conn.execute("PRAGMA foreign_keys=ON")

        self.set_schema_meta(
            SCHEMA_META_CORROBORATIONS_BELIEF_ID_RETYPED,
            datetime.now(timezone.utc).isoformat(),
        )
        return True

    def _maybe_dedup_corroboration_sources(self) -> int:
        """One-shot: collapse same-source corroboration rows + add UNIQUE.

        #1020. `record_corroboration` historically did an unconditional
        INSERT, so re-ingesting the same source (notably the #1012
        Stop-flush, which re-reads the live `turns.jsonl` every N turns)
        recorded a fresh corroboration for every already-ingested
        sentence. On a real store ~74% of rows were same-source repeats,
        inflating `corroboration_count` (raw COUNT(*)) and the "core" set
        (the `corr >= 2` arm dropped 4258 -> 211 qualifiers under dedup).

        The corroboration signal means "independently re-asserted", which
        is keyed by `(belief_id, session_id, source_path_hash, source_type)`
        — the same source/channel in the same session is one corroboration,
        not N (different `source_type`s are distinct evidence channels and
        still count separately). This pass:

          1. Deletes duplicate rows, keeping `MIN(id)` (earliest) per key.
          2. Creates a UNIQUE index on that key so `record_corroboration`
             can `INSERT OR IGNORE` and stay idempotent going forward.

        The `consolidation_migration` source_type is EXEMPT (partial index
        `WHERE source_type != 'consolidation_migration'`, and skipped by the
        DELETE): #219 deliberately inserts one synthetic such row per
        content-hash duplicate consumed to preserve the merged beliefs'
        count signal, so those rows must not collapse into each other.

        NULL `session_id` / `source_path_hash` are coalesced to '' so they
        dedup (SQLite treats raw NULLs as distinct in a UNIQUE index).
        Migration-only — the index is NOT in `_SCHEMA`, since creating it
        there would fail on an existing dup-laden table before this pass
        runs. Fresh stores: dedup is a no-op, the index is created empty.

        Idempotent via `SCHEMA_META_CORROBORATION_SOURCE_DEDUP`. Returns
        the number of duplicate rows removed (0 on fresh / already-applied).
        """
        if self.get_schema_meta(SCHEMA_META_CORROBORATION_SOURCE_DEDUP):
            return 0

        # The exempt source_type is inlined as a SQL literal below (a
        # parameter cannot be bound in index DDL). Pin it to the model
        # constant so a rename is caught here rather than silently
        # disabling the exemption.
        assert (
            CORROBORATION_SOURCE_CONSOLIDATION_MIGRATION
            == "consolidation_migration"
        )

        removed = 0
        self._conn.execute("BEGIN")
        try:
            cur = self._conn.execute(
                """
                DELETE FROM belief_corroborations
                WHERE source_type != 'consolidation_migration'
                  AND id NOT IN (
                    SELECT MIN(id) FROM belief_corroborations
                    WHERE source_type != 'consolidation_migration'
                    GROUP BY belief_id,
                             COALESCE(session_id, ''),
                             COALESCE(source_path_hash, ''),
                             source_type
                )
                """
            )
            removed = cur.rowcount if cur.rowcount is not None else 0
            self._conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS
                    uq_belief_corroborations_source
                ON belief_corroborations(
                    belief_id,
                    COALESCE(session_id, ''),
                    COALESCE(source_path_hash, ''),
                    source_type
                )
                WHERE source_type != 'consolidation_migration'
                """
            )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

        self.set_schema_meta(
            SCHEMA_META_CORROBORATION_SOURCE_DEDUP,
            datetime.now(timezone.utc).isoformat(),
        )
        return removed

    def _maybe_consolidate_content_hash_duplicates(self) -> int:
        """One-shot migration: collapse duplicate content_hash rows.

        #219. Before UNIQUE(content_hash) can be applied the DB must
        have at most one belief row per content_hash. This pass finds
        all duplicate groups and merges them:

        - Canonical row: oldest created_at, tie-break id ASC.
        - alpha / beta: sum across the group (each carries Bayesian
          evidence).
        - lock_level: MAX (user > none).
        - origin: highest-precedence value across the group (user_*
          beats agent_* beats everything else).
        - last_retrieved_at: MAX (most recent retrieval).
        - FK rewrites: feedback_history, belief_corroborations, edges
          (src and dst), belief_support_evidence (supporter_id and
          target_id). belief_entities and belief_versions are
          dropped for duplicates (same content → same entities; the
          canonical row already has them).
        - One synthetic belief_corroborations row (source_type=
          'consolidation_migration') per duplicate consumed preserves
          the count signal.
        - Duplicate belief rows deleted from beliefs and beliefs_fts.

        Implementation uses bulk SQL (one SELECT + executemany) to
        stay well under 5 seconds on stores with tens of thousands of
        beliefs. The full pass on a 20K-belief store with ~2K duplicate
        groups takes < 2 seconds.

        Idempotent: the SCHEMA_META_CONTENT_HASH_DEDUP_COMPLETE marker
        short-circuits on subsequent opens. All work is inside a single
        transaction so a crash mid-migration leaves no partial state.

        Returns the count of duplicate rows eliminated.
        """
        if self.get_schema_meta(SCHEMA_META_CONTENT_HASH_DEDUP_COMPLETE):
            return 0

        # Fetch all beliefs in duplicate groups in one query, ordered
        # so the canonical (oldest created_at, then id ASC) is first.
        rows = self._conn.execute(
            """
            SELECT id, content_hash, alpha, beta, lock_level,
                   origin, last_retrieved_at
            FROM beliefs
            WHERE content_hash IN (
                SELECT content_hash FROM beliefs
                GROUP BY content_hash HAVING COUNT(*) > 1
            )
            ORDER BY content_hash ASC, created_at ASC, id ASC
            """
        ).fetchall()

        if not rows:
            self.set_schema_meta(
                SCHEMA_META_CONTENT_HASH_DEDUP_COMPLETE,
                datetime.now(timezone.utc).isoformat(),
            )
            return 0

        # Origin precedence: higher number = higher priority.
        _ORIGIN_RANK: dict[str, int] = {
            "user_stated": 10,
            "user_corrected": 9,
            "user_validated": 8,
            "agent_remembered": 5,
            "agent_inferred": 4,
            "document_recent": 3,
            "unknown": 0,
        }

        # Group in Python — O(n) pass.
        from collections import defaultdict as _defaultdict
        groups: dict[str, list[sqlite3.Row]] = _defaultdict(list)
        for row in rows:
            groups[str(row["content_hash"])].append(row)

        all_dupe_ids: list[str] = []
        canonical_updates: list[tuple[object, ...]] = []
        dupe_to_canon: dict[str, str] = {}
        corroboration_rows: list[tuple[str, str]] = []

        ts_now = datetime.now(timezone.utc).isoformat()

        for _ch, group in groups.items():
            if len(group) < 2:
                continue
            canonical_id = str(group[0]["id"])
            dupe_ids = [str(r["id"]) for r in group[1:]]
            all_dupe_ids.extend(dupe_ids)

            total_alpha = sum(float(r["alpha"]) for r in group)
            total_beta = sum(float(r["beta"]) for r in group)
            lock_level = (
                "user"
                if any(str(r["lock_level"]) == "user" for r in group)
                else "none"
            )
            origin = max(
                [str(r["origin"]) for r in group],
                key=lambda o: _ORIGIN_RANK.get(o, 0),
            )
            retrieved_vals = [
                str(r["last_retrieved_at"])
                for r in group
                if r["last_retrieved_at"] is not None
            ]
            last_retrieved_at = max(retrieved_vals) if retrieved_vals else None

            canonical_updates.append(
                (total_alpha, total_beta, lock_level, origin,
                 last_retrieved_at, canonical_id)
            )
            for did in dupe_ids:
                dupe_to_canon[did] = canonical_id
                corroboration_rows.append((canonical_id, did))

        if not all_dupe_ids:
            self.set_schema_meta(
                SCHEMA_META_CONTENT_HASH_DEDUP_COMPLETE,
                datetime.now(timezone.utc).isoformat(),
            )
            return 0

        # All writes in one transaction.
        with self._conn:
            # Update canonical belief rows (alpha/beta/lock/origin/lra).
            self._conn.executemany(
                """
                UPDATE beliefs SET
                    alpha = ?, beta = ?, lock_level = ?,
                    origin = ?, last_retrieved_at = ?
                WHERE id = ?
                """,
                canonical_updates,
            )

            # Rewrite FK references: feedback_history,
            # belief_corroborations, edges (src and dst).
            #
            # `feedback_history` has no uniqueness constraint on
            # belief_id, so a plain UPDATE cannot collide.
            self._conn.executemany(
                "UPDATE feedback_history SET belief_id = ? "
                "WHERE belief_id = ?",
                [(canon, dupe) for dupe, canon in dupe_to_canon.items()],
            )
            # `belief_corroborations` carries a partial UNIQUE index on
            # (belief_id, session, source) once #1020 has applied, so
            # rewriting a duplicate's row onto the canonical id can
            # collide with a row the canonical already has. OR IGNORE
            # leaves the loser attached to the duplicate; the
            # ON DELETE CASCADE from the `beliefs` delete below reaps
            # it. The surviving row is the canonical one, which is what
            # the count signal should reflect.
            self._conn.executemany(
                "UPDATE OR IGNORE belief_corroborations SET belief_id = ? "
                "WHERE belief_id = ?",
                [(canon, dupe) for dupe, canon in dupe_to_canon.items()],
            )
            # #1161: `edges` is keyed PRIMARY KEY (src, dst, type), and
            # both rewrites below used to be a bare UPDATE. Whenever a
            # duplicate and its canonical row shared an edge of the same
            # type to the same neighbour — the *expected* shape, since
            # duplicates are the same content ingested twice and the
            # edge builders derive edges from content — the rewrite hit
            # `UNIQUE constraint failed: edges.src, edges.dst,
            # edges.type`. The exception escaped `__init__` before the
            # completion marker was stamped, so every subsequent open
            # re-ran the pass and raised again: the store became
            # permanently unopenable by every entry point, CLI and hook
            # alike. See `_run_guarded_migration` for the second half of
            # the fix.
            #
            # Two changes make the rewrite total:
            #   - OR IGNORE, so a colliding row is skipped rather than
            #     raising. The canonical row's edge wins; the
            #     duplicate's redundant copy is reaped by the cleanup
            #     delete below. Weight is not merged — the canonical
            #     edge already expresses the relationship, and inventing
            #     an arithmetic here would be a silent semantic change.
            #   - The `NOT IN (canon, dupe)` guard, so an intra-group
            #     edge (duplicate -> canonical, or duplicate ->
            #     duplicate) is never rewritten into a (canon, canon)
            #     self-loop. Such an edge asserts a relationship between
            #     two rows that turned out to be one belief; it carries
            #     no information and the cleanup delete drops it.
            #     Pre-existing self-loops on the canonical row are left
            #     untouched.
            edge_rewrites = [
                (canon, dupe, canon, dupe)
                for dupe, canon in dupe_to_canon.items()
            ]
            self._conn.executemany(
                "UPDATE OR IGNORE edges SET src = ? "
                "WHERE src = ? AND dst NOT IN (?, ?)",
                edge_rewrites,
            )
            self._conn.executemany(
                "UPDATE OR IGNORE edges SET dst = ? "
                "WHERE dst = ? AND src NOT IN (?, ?)",
                edge_rewrites,
            )
            # The version-vector sidecar mirrors `edges`' composite key
            # (see `_bump_edge_version`), so it needs the same rewrite —
            # otherwise the migration leaves counters keyed on edges it
            # just moved or deleted, and federation reads a version
            # vector for a nonexistent edge.
            self._conn.executemany(
                "UPDATE OR IGNORE edge_versions SET src = ? "
                "WHERE src = ? AND dst NOT IN (?, ?)",
                edge_rewrites,
            )
            self._conn.executemany(
                "UPDATE OR IGNORE edge_versions SET dst = ? "
                "WHERE dst = ? AND src NOT IN (?, ?)",
                edge_rewrites,
            )
            # #1650: `belief_support_evidence` names two beliefs and is
            # keyed (supporter_id, target_id, kind), so it takes the
            # edges rewrite for the same reasons. OR IGNORE keeps the
            # canonical row's match on a key collision, and the guard
            # keeps an intra-group match from becoming self-support.
            # Rows left on a duplicate go with the ON DELETE CASCADE
            # from the `beliefs` delete below.
            self._conn.executemany(
                "UPDATE OR IGNORE belief_support_evidence "
                "SET supporter_id = ? "
                "WHERE supporter_id = ? AND target_id NOT IN (?, ?)",
                edge_rewrites,
            )
            self._conn.executemany(
                "UPDATE OR IGNORE belief_support_evidence "
                "SET target_id = ? "
                "WHERE target_id = ? AND supporter_id NOT IN (?, ?)",
                edge_rewrites,
            )
            has_edge_log = (
                self._conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'edge_log'"
                ).fetchone()
                is not None
            )
            if has_edge_log:
                self._conn.executemany(
                    "UPDATE OR IGNORE edge_log SET src = ? "
                    "WHERE src = ? AND dst NOT IN (?, ?)",
                    edge_rewrites,
                )
                self._conn.executemany(
                    "UPDATE OR IGNORE edge_log SET dst = ? "
                    "WHERE dst = ? AND src NOT IN (?, ?)",
                    edge_rewrites,
                )

            # belief_entities: same content → same entities extracted;
            # the canonical rows already exist. Drop duplicates to
            # avoid PK conflict.
            # belief_versions: drop duplicate rows; canonical
            # accumulates version bumps going forward.
            for chunk in _param_chunks(all_dupe_ids):
                chunk_json = json.dumps(chunk)
                self._conn.execute(
                    "DELETE FROM belief_entities "
                    "WHERE belief_id IN (SELECT je.value FROM json_each(?) je)",
                    (chunk_json,),
                )
                self._conn.execute(
                    "DELETE FROM belief_versions "
                    "WHERE belief_id IN (SELECT je.value FROM json_each(?) je)",
                    (chunk_json,),
                )
                # Anything still pointing at a duplicate after the
                # OR IGNORE rewrites above is a redundant copy of an
                # edge the canonical row already holds, or an
                # intra-group edge. `edges` has no FK to `beliefs`, so
                # the delete below would otherwise leave it dangling.
                # Chunking on either endpoint is complete: every
                # surviving row has at least one endpoint in some chunk.
                self._conn.execute(
                    "DELETE FROM edges "
                    "WHERE src IN (SELECT je.value FROM json_each(?) je) "
                    "OR dst IN (SELECT je.value FROM json_each(?) je)",
                    (chunk_json, chunk_json),
                )
                self._conn.execute(
                    "DELETE FROM edge_versions "
                    "WHERE src IN (SELECT je.value FROM json_each(?) je) "
                    "OR dst IN (SELECT je.value FROM json_each(?) je)",
                    (chunk_json, chunk_json),
                )
                if has_edge_log:
                    self._conn.execute(
                        "DELETE FROM edge_log "
                        "WHERE src IN (SELECT je.value FROM json_each(?) je) "
                        "OR dst IN (SELECT je.value FROM json_each(?) je)",
                        (chunk_json, chunk_json),
                    )

            # Synthetic corroboration rows: one per duplicate consumed.
            # Best-effort: log and skip on IntegrityError rather than
            # aborting the dedup work, but do not swallow silently —
            # #336 (silent count-signal loss) was caused by an earlier
            # blanket `except: pass` here combined with a CASCADE-on-
            # DROP wipe in the unique-applying migration. The cascade
            # bug is fixed in `_maybe_apply_content_hash_unique`; this
            # except is retained only as a guard against unforeseen
            # legacy-schema integrity failures.
            try:
                self._conn.executemany(
                    """
                    INSERT INTO belief_corroborations
                        (belief_id, ingested_at, source_type,
                         session_id, source_path_hash)
                    VALUES (?, ?, ?, NULL, NULL)
                    """,
                    [
                        (canon_id, ts_now,
                         CORROBORATION_SOURCE_CONSOLIDATION_MIGRATION)
                        for canon_id, _dupe_id in corroboration_rows
                    ],
                )
            except sqlite3.IntegrityError as err:
                import logging
                logging.getLogger(__name__).warning(
                    "consolidation-migration: synthetic corroboration "
                    "insert failed (%d rows skipped): %s",
                    len(corroboration_rows),
                    err,
                )

            # Delete duplicate rows from beliefs and FTS.
            for chunk in _param_chunks(all_dupe_ids):
                chunk_json = json.dumps(chunk)
                self._conn.execute(
                    "DELETE FROM beliefs "
                    "WHERE id IN (SELECT je.value FROM json_each(?) je)",
                    (chunk_json,),
                )
                self._conn.execute(
                    "DELETE FROM beliefs_fts "
                    "WHERE id IN (SELECT je.value FROM json_each(?) je)",
                    (chunk_json,),
                )

        self.set_schema_meta(
            SCHEMA_META_CONTENT_HASH_DEDUP_COMPLETE,
            datetime.now(timezone.utc).isoformat(),
        )
        return len(all_dupe_ids)

    def _maybe_apply_content_hash_unique(self) -> bool:
        """One-shot table-swap that adds UNIQUE(content_hash) to beliefs.

        #219. SQLite does not support ALTER TABLE ADD CONSTRAINT, so we
        use the standard rename/create/copy/drop pattern:

          1. CREATE TABLE beliefs_new (... UNIQUE(content_hash)).
          2. INSERT INTO beliefs_new SELECT * FROM beliefs.
          3. DROP TABLE beliefs.
          4. ALTER TABLE beliefs_new RENAME TO beliefs.
          5. Recreate all indexes that were on beliefs.

        Precondition: _maybe_consolidate_content_hash_duplicates must
        have already run (no duplicate content_hash rows exist). #1161:
        that is now checked rather than assumed. The dedup pass is
        allowed to fail without bricking the store, and attempting this
        swap over surviving duplicates would raise a UNIQUE violation
        from inside `__init__` — turning one incomplete migration into a
        second failure on the same open. When duplicates remain the swap
        is skipped with a warning and no marker, so it retries once a
        build that can complete the dedup arrives.

        Fresh stores skip this migration because _SCHEMA already
        includes UNIQUE(content_hash). Idempotent via
        SCHEMA_META_CONTENT_HASH_UNIQUE_APPLIED marker.

        Returns True if the swap ran, False if it was already applied.
        """
        if self.get_schema_meta(SCHEMA_META_CONTENT_HASH_UNIQUE_APPLIED):
            return False

        # Check whether the constraint already exists (e.g. fresh store
        # created with the new _SCHEMA that includes UNIQUE).
        idx_cur = self._conn.execute(
            "SELECT sql FROM sqlite_master "
            "WHERE type='table' AND name='beliefs'"
        )
        row = idx_cur.fetchone()
        if row and "UNIQUE" in str(row["sql"]):
            # Fresh store — constraint already present; just stamp marker.
            self.set_schema_meta(
                SCHEMA_META_CONTENT_HASH_UNIQUE_APPLIED,
                datetime.now(timezone.utc).isoformat(),
            )
            return False

        # #1161: verify the dedup precondition instead of assuming it.
        dupes_remaining = self._conn.execute(
            "SELECT COUNT(*) FROM ("
            "  SELECT 1 FROM beliefs GROUP BY content_hash HAVING COUNT(*) > 1"
            ")"
        ).fetchone()[0]
        if dupes_remaining:
            import logging
            logging.getLogger("aelfrice").warning(
                "content_hash UNIQUE swap skipped: %d duplicate content_hash "
                "group(s) remain, so the swap would raise. The dedup "
                "migration did not complete; both passes retry on the next "
                "open. Run `aelf doctor` for details.",
                dupes_remaining,
            )
            return False

        # Build CREATE TABLE DDL from the existing beliefs table.
        # Using PRAGMA table_info avoids parsing the sqlite_master DDL
        # string and correctly handles extra columns added by ALTER TABLE
        # on legacy stores (e.g. retention_class, lock_tier).
        col_info = self._conn.execute(
            "PRAGMA table_info(beliefs)"
        ).fetchall()
        col_defs: list[str] = []
        col_names: list[str] = []
        for col in col_info:
            cname = str(col["name"])
            ctype = str(col["type"])
            notnull = " NOT NULL" if col["notnull"] else ""
            dflt = f" DEFAULT {col['dflt_value']}" if col["dflt_value"] is not None else ""
            pk = " PRIMARY KEY" if col["pk"] else ""
            unique = " UNIQUE" if cname == "content_hash" else ""
            col_defs.append(f"    {cname} {ctype}{pk}{unique}{notnull}{dflt}")
            col_names.append(cname)

        create_sql = (
            "CREATE TABLE beliefs_new (\n"
            + ",\n".join(col_defs)
            + "\n)"
        )

        col_list = ", ".join(col_names)

        # Disable FK enforcement around the table swap. Without this,
        # `DROP TABLE beliefs` fires `ON DELETE CASCADE` on
        # belief_corroborations (and any other table referencing
        # beliefs.id), wiping rows that the dedup migration just
        # inserted. This is the SQLite-recommended pattern for
        # schema-mutation migrations — see
        # https://www.sqlite.org/lang_altertable.html#otheralter
        # ("disable foreign key constraints with PRAGMA foreign_keys=OFF").
        # Toggling foreign_keys must happen OUTSIDE any transaction,
        # so the swap runs in its own explicit BEGIN/COMMIT.
        self._conn.execute("PRAGMA foreign_keys=OFF")
        try:
            self._conn.execute("BEGIN")
            try:
                # Drop any leftover temp table from a failed previous attempt.
                self._conn.execute("DROP TABLE IF EXISTS beliefs_new")
                self._conn.execute(create_sql)
                self._conn.execute(
                    f"INSERT INTO beliefs_new ({col_list}) "  # noqa: S608 -- col_list comes from PRAGMA table_info(beliefs)
                    f"SELECT {col_list} FROM beliefs"
                )
                self._conn.execute("DROP TABLE beliefs")
                self._conn.execute(
                    "ALTER TABLE beliefs_new RENAME TO beliefs"
                )
                # Recreate indexes that were on the original beliefs table.
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_beliefs_session "
                    "ON beliefs(session_id)"
                )
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_beliefs_origin "
                    "ON beliefs(origin)"
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        finally:
            self._conn.execute("PRAGMA foreign_keys=ON")

        self.set_schema_meta(
            SCHEMA_META_CONTENT_HASH_UNIQUE_APPLIED,
            datetime.now(timezone.utc).isoformat(),
        )
        return True

    def _maybe_rehash_speculative_v2(self) -> int:
        """v3.0 #644 one-shot rehash of speculative beliefs.

        Re-derives ``content_hash`` for every existing speculative
        belief using the v2 ``_constituent_key`` format (sorted
        constituent set + generator). The v1 format was generator-
        agnostic; a v2 binary opening a pre-v2 store needs every
        on-disk speculative row to carry a v2 hash so future ingests
        of the same (constituent_set, generator) tuple correctly
        dedup against it.

        Generator is recovered from each row's ``wonder_ingest``
        corroboration audit. The audit row's ``source_path_hash`` is
        formatted as ``"<generator>@<score:.4f>"``; we strip the
        trailing ``@<score>`` with ``rsplit('@', 1)`` so generators
        that contain ``'@'`` (unconstrained by contract) round-trip
        cleanly.

        Rows we cannot recover are skipped, not failed:

        * No outgoing ``RELATES_TO`` edges → malformed; leave as-is.
        * No ``wonder_ingest`` corroboration row → cannot derive
          generator; leave as-is. The 14-day wonder_gc sweep will
          retire these naturally.

        The v2 hash is computed inline (rather than imported from
        ``wonder.lifecycle._constituent_key``) for two reasons: it
        avoids a circular import (store ← wonder.lifecycle), and a
        migration's algorithm must be frozen at the point the marker
        was set even if the live function changes shape later.

        Idempotent via ``SCHEMA_META_SPECULATIVE_HASH_V2_COMPLETE``.
        Returns the count of rows actually rewritten.
        """
        if self.get_schema_meta(SCHEMA_META_SPECULATIVE_HASH_V2_COMPLETE):
            return 0

        cur = self._conn.execute(
            "SELECT id, content_hash FROM beliefs WHERE origin = ?",
            (ORIGIN_SPECULATIVE,),
        )
        candidates = [(str(r["id"]), str(r["content_hash"])) for r in cur.fetchall()]

        rewritten = 0
        for belief_id, old_hash in candidates:
            edge_cur = self._conn.execute(
                f"SELECT dst FROM edges WHERE src = ? AND type = ? "  # noqa: S608 -- interpolates constant predicate _EDGE_IN_USE
                f"AND {_EDGE_IN_USE} ORDER BY dst ASC",
                (belief_id, EDGE_RELATES_TO),
            )
            constituent_ids = [str(r["dst"]) for r in edge_cur.fetchall()]
            if not constituent_ids:
                continue

            corr_cur = self._conn.execute(
                "SELECT source_path_hash FROM belief_corroborations "
                "WHERE belief_id = ? AND source_type = ? "
                "ORDER BY ingested_at ASC LIMIT 1",
                (belief_id, CORROBORATION_SOURCE_WONDER_INGEST),
            )
            corr_row = corr_cur.fetchone()
            if corr_row is None or corr_row["source_path_hash"] is None:
                continue

            sph = str(corr_row["source_path_hash"])
            if "@" not in sph:
                continue
            generator = sph.rsplit("@", 1)[0]

            new_hash = hashlib.sha256(
                (
                    "wonder_ingest:v2:"
                    + ":".join(sorted(constituent_ids))
                    + "|" + generator
                ).encode("utf-8")
            ).hexdigest()

            if new_hash == old_hash:
                continue

            self._conn.execute(
                "UPDATE beliefs SET content_hash = ? WHERE id = ?",
                (new_hash, belief_id),
            )
            rewritten += 1

        self._commit()
        self.set_schema_meta(
            SCHEMA_META_SPECULATIVE_HASH_V2_COMPLETE,
            datetime.now(timezone.utc).isoformat(),
        )
        return rewritten

    def list_belief_ids(self) -> list[str]:
        """All belief ids in ascending **id** order. Used by the v1.3
        entity-index backfill to walk every existing belief once.

        Not insertion order, which this said until #1442. Ids are
        content-addressed — `sha256(source + NUL + text)[:16]` — so `ORDER
        BY id` is hash order and carries no temporal meaning: on this
        repo's store 44,685 of 44,687 active rows sit at a different
        position here than they do ordered by `created_at`, and the 2
        that coincide are coincidence rather than order. A caller that needs
        recency wants `list_belief_ids_newest_first`; sorting on
        `created_at` is not enough on its own, because `created_at` ties
        are the norm here.
        """
        cur = self._conn.execute("SELECT id FROM beliefs ORDER BY id ASC")
        return [str(r["id"]) for r in cur.fetchall()]

    def list_belief_ids_newest_first(self) -> list[str]:
        """All belief ids in reverse insertion order, newest first (#1442).

        `rowid` rather than `created_at`, because `created_at` does not
        discriminate: on this repo's store 44,687 active rows carry only
        4,315 distinct `created_at` values, leaving **2,772 tie groups**,
        and the largest single session shares one timestamp across all
        6,427 of its beliefs. Ordering on `created_at` with a fallback to
        `id` resolves those ties in content-hash order, which is arbitrary
        — the failure this method exists to avoid.

        `rowid` is distinct within every one of those tie groups, and it
        agrees with `created_at` on 98.36% of adjacent pairs (733
        inversions in 44,687 rows, which are backdated or imported rows
        rather than noise). The table is not `WITHOUT ROWID`, so this is a
        real column and not a synthesised one.

        **This is reverse insertion order only while nothing rebuilds the
        table.** `INSERT INTO beliefs_new SELECT … FROM beliefs` renumbers
        rowids in the *SELECT*'s order, so a migration that rebuilds
        `beliefs` without an explicit `ORDER BY rowid` silently reorders
        what this returns, and no test would catch it — the schema dump
        already carries a quoted `CREATE TABLE IF NOT EXISTS "beliefs"`,
        so the table has been rebuilt before. Any future rebuild must
        preserve rowid order (#1161 is the cautionary case).
        """
        cur = self._conn.execute("SELECT id FROM beliefs ORDER BY rowid DESC")
        return [str(r["id"]) for r in cur.fetchall()]

    def list_lock_candidate_ids(self, session_id: str) -> list[str]:
        """Ids of `session_id`'s active, not-user-locked beliefs, newest first.

        The Stop hook's candidate predicate opens with two cheap conjuncts —
        same session, not already user-locked — and everything failing either
        one was previously fetched and discarded, once per assistant turn
        (#1521). Those two, plus the lifecycle filter `get_belief` applies
        anyway, are expressible in SQL; `idx_beliefs_session` serves the
        first. Correction-class and directive classification stay in Python,
        where they need the whole `Belief`.

        `rowid DESC` for the same reason as
        :meth:`list_belief_ids_newest_first`, whose contract this shares:
        `created_at` does not discriminate, and the cap in
        `_format_stop_prompt` takes the head, so the order is what the user
        sees. The rowid-stability caveat documented there applies here too.

        `lock_level` is `TEXT NOT NULL`, so the inequality cannot silently
        drop rows to SQL's NULL semantics.

        This narrows *which rows are read*, never which qualify: every id it
        omits is one the caller's predicate would have rejected, so the
        candidate list — and the withheld count #1442 derives from its
        length — is unchanged.
        """
        cur = self._conn.execute(
            "SELECT id FROM beliefs "
            "WHERE session_id = ? AND valid_to IS NULL AND lock_level != ? "
            "ORDER BY rowid DESC",
            (session_id, LOCK_USER),
        )
        return [str(r["id"]) for r in cur.fetchall()]

    def list_repeated_user_rule_candidates(
        self,
        session_id: str,
        user_origins: Iterable[str],
    ) -> list[str]:
        """Ids of earlier-session unlocked user-origin beliefs repeated in `session_id` (#1966).

        Matches beliefs with `origin in user_origins`, `valid_to IS NULL`,
        `lock_level != LOCK_USER`, and `(session_id IS NULL OR session_id != ?)`,
        that have either:
        - a user corroboration row in `session_id`, or
        - a `belief_support_evidence` row with `supporter_session_id = ?`.
        """
        origins = tuple(sorted(set(user_origins)))
        if not origins or not session_id:
            return []
        origins_json = json.dumps(origins)
        try:
            cur = self._conn.execute(
                "SELECT b.id FROM beliefs b "
                "WHERE b.valid_to IS NULL AND b.lock_level != ? "
                "AND b.origin IN (SELECT je.value FROM json_each(?) je) "
                "AND (b.session_id IS NULL OR b.session_id != ?) "
                "AND ("
                "  EXISTS (SELECT 1 FROM belief_corroborations bc "
                "          WHERE bc.belief_id = b.id AND bc.session_id = ? "
                "          AND (bc.speaker = ? OR bc.source_type IN (?, ?))) "
                "  OR EXISTS (SELECT 1 FROM belief_support_evidence sup "
                "             WHERE sup.target_id = b.id AND sup.supporter_session_id = ?)"
                ") "
                "ORDER BY b.rowid DESC",
                (
                    LOCK_USER,
                    origins_json,
                    session_id,
                    session_id,
                    CORROBORATION_SPEAKER_USER,
                    "cli_remember",
                    "mcp_remember",
                    session_id,
                ),
            )
        except sqlite3.OperationalError as exc:
            if _SUPPORT_EVIDENCE_MISSING not in str(exc):
                raise
            cur = self._conn.execute(
                "SELECT b.id FROM beliefs b "
                "WHERE b.valid_to IS NULL AND b.lock_level != ? "
                "AND b.origin IN (SELECT je.value FROM json_each(?) je) "
                "AND (b.session_id IS NULL OR b.session_id != ?) "
                "AND EXISTS (SELECT 1 FROM belief_corroborations bc "
                "            WHERE bc.belief_id = b.id AND bc.session_id = ? "
                "            AND (bc.speaker = ? OR bc.source_type IN (?, ?))) "
                "ORDER BY b.rowid DESC",
                (
                    LOCK_USER,
                    origins_json,
                    session_id,
                    session_id,
                    CORROBORATION_SPEAKER_USER,
                    "cli_remember",
                    "mcp_remember",
                ),
            )
        return [str(r["id"]) for r in cur.fetchall()]

    def count_user_sessions_for_beliefs(
        self,
        belief_ids: Sequence[str],
        user_origins: Iterable[str],
    ) -> dict[str, int]:
        """Count distinct non-empty user sessions per belief id (#1966 Change A)."""
        ids = [bid for bid in dict.fromkeys(belief_ids) if bid]
        origins = set(user_origins)
        if not ids:
            return {}
        sessions_by_id: dict[str, set[str]] = {bid: set() for bid in ids}
        cand_json = json.dumps(ids)
        for r in self._conn.execute(
            "SELECT b.id, b.session_id, b.origin FROM beliefs b "
            "JOIN json_each(?) AS c ON c.value = b.id",
            (cand_json,),
        ).fetchall():
            sid = r["session_id"]
            if isinstance(sid, str) and sid and r["origin"] in origins:
                sessions_by_id[str(r["id"])].add(sid)
        for r in self._conn.execute(
            "SELECT bc.belief_id, bc.session_id, bc.speaker, bc.source_type "
            "FROM belief_corroborations bc "
            "JOIN json_each(?) AS c ON c.value = bc.belief_id "
            "WHERE bc.session_id IS NOT NULL AND bc.session_id != ''",
            (cand_json,),
        ).fetchall():
            if (
                r["speaker"] == CORROBORATION_SPEAKER_USER
                or r["source_type"] in ("cli_remember", "mcp_remember")
            ):
                sessions_by_id[str(r["belief_id"])].add(str(r["session_id"]))
        try:
            for r in self._conn.execute(
                "SELECT sup.target_id, sup.supporter_session_id "
                "FROM belief_support_evidence sup "
                "JOIN json_each(?) AS c ON c.value = sup.target_id "
                "WHERE sup.supporter_session_id IS NOT NULL "
                "AND sup.supporter_session_id != ''",
                (cand_json,),
            ).fetchall():
                sessions_by_id[str(r["target_id"])].add(
                    str(r["supporter_session_id"]),
                )
        except sqlite3.OperationalError as exc:
            if _SUPPORT_EVIDENCE_MISSING not in str(exc):
                raise
        return {bid: len(sids) for bid, sids in sessions_by_id.items()}

    def list_canonical_orphans(
        self,
        limit: int | None = None,
    ) -> list[tuple[str, str | None]]:
        """Return `(belief_id, content_hash)` for every canonical orphan.

        A canonical belief is an orphan when every ingest_log row that
        points at it has ``source_kind = 'legacy_unknown'``, or when no
        ingest_log row points at it at all (pre-#205 stores).

        The set-based query avoids the N+1 per-belief iteration that
        ``_compute_replay_drift_report`` previously performed.  A single
        SQL pass over ``ingest_log`` builds the set of belief ids that
        have at least one non-legacy row; the outer ``NOT IN`` selects
        the complement.

        Results are ordered ``ORDER BY b.id ASC`` to preserve the same
        sample-stability guarantee as ``list_belief_ids()``.

        Args:
            limit: When given, cap the returned list.  ``None`` returns
                all orphans (used for the total count).
        """
        sql = """
            SELECT b.id, b.content_hash
            FROM beliefs b
            WHERE b.id NOT IN (
                SELECT je.value
                FROM ingest_log il, json_each(il.derived_belief_ids) je
                WHERE il.derived_belief_ids IS NOT NULL
                  AND il.source_kind != ?
            )
            ORDER BY b.id ASC
        """
        params: tuple[object, ...] = (INGEST_SOURCE_LEGACY_UNKNOWN,)
        if limit is not None:
            sql += " LIMIT ?"
            params = (INGEST_SOURCE_LEGACY_UNKNOWN, int(limit))
        cur = self._conn.execute(sql, params)
        return [
            (str(r["id"]), str(r["content_hash"]) if r["content_hash"] is not None else None)
            for r in cur.fetchall()
        ]

    # --- Belief CRUD ------------------------------------------------------

    def _project_context_for_insert(self, b: Belief) -> str:
        """Resolve the project_context to persist for a new belief (#970).

        An explicit non-empty `b.project_context` is always honoured. An
        empty one is stamped with the store's repo identity
        (`_project_context_default`) only for project-scope, non-user-locked
        beliefs — federation-shared rows (`scope != 'project'`) and L0
        user-locked truths stay '' so they remain cross-context / always
        visible. When no default is set (direct opens), the value is left ''
        and behaviour is identical to pre-#970.
        """
        if b.project_context != "":
            return b.project_context
        if not self._project_context_default:
            return ""
        if b.scope != BELIEF_SCOPE_PROJECT or b.lock_level == LOCK_USER:
            return ""
        return self._project_context_default

    def insert_belief(self, b: Belief) -> None:
        _check_insert_belief_authority()
        if b.retention_class not in RETENTION_CLASSES:
            raise ValueError(
                f"invalid retention_class {b.retention_class!r}; "
                f"must be one of {sorted(RETENTION_CLASSES)}"
            )
        if b.lock_tier not in LOCK_TIERS:
            raise ValueError(
                f"invalid lock_tier {b.lock_tier!r}; "
                f"must be one of {sorted(LOCK_TIERS)}"
            )
        validate_belief_scope(b.scope)
        try:
            datetime.fromisoformat(b.created_at)
        except (TypeError, ValueError):
            raise ValueError(
                f"invalid created_at {b.created_at!r}; must be an ISO-8601 "
                "timestamp (#1629)"
            ) from None
        project_context = self._project_context_for_insert(b)
        insert_params = (
            b.id, b.content, b.content_hash, b.alpha, b.beta, b.type,
            b.lock_level, b.locked_at,
            b.created_at, b.last_retrieved_at, b.session_id, b.origin,
            b.retention_class, b.valid_to, b.scope, project_context,
            b.last_confirmed_at, b.lock_tier, b.lock_expires_at,
            b.lock_trigger, b.lock_project, b.agent_type,
        )
        for attempt in range(3):
            try:
                self._conn.execute(
                    """
                    INSERT INTO beliefs (
                        id, content, content_hash, alpha, beta, type,
                        lock_level, locked_at,
                        created_at, last_retrieved_at, session_id, origin,
                        retention_class, valid_to, scope, project_context,
                        last_confirmed_at, lock_tier, lock_expires_at,
                        lock_trigger, lock_project, agent_type
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    insert_params,
                )
                break
            except sqlite3.OperationalError as exc:
                if (
                    attempt >= 2
                    or not self._ensure_optional_belief_columns(exc)
                ):
                    raise
        self._conn.execute(
            "INSERT INTO beliefs_fts (id, content) VALUES (?, ?)",
            (b.id, b.content),
        )
        self._write_belief_entities(b.id, b.content)
        self._bump_belief_version(b.id)
        self._commit_mutation(structural=True)

    def existing_belief_keys(
        self, belief_ids: list[str], content_hashes: list[str],
    ) -> tuple[set[str], set[str]]:
        """Which of `belief_ids` and `content_hashes` this store holds.

        Returns `(ids, hashes)`, each the subset found. Retired rows
        count: a tombstone still owns its id and its hash, so a copy that
        reuses either would trip the primary key or the UNIQUE
        constraint. `aelf store split` reads this to skip a belief that
        is already in the target (#1796). Each list is bound as one JSON
        array, so the SQL text stays static.
        """
        ids: set[str] = set()
        hashes: set[str] = set()
        if belief_ids:
            cur = self._conn.execute(
                "SELECT b.id FROM beliefs b "
                "JOIN json_each(?) AS cand ON cand.value = b.id",
                (json.dumps(sorted(set(belief_ids))),),
            )
            ids = {str(r["id"]) for r in cur.fetchall()}
        if content_hashes:
            cur = self._conn.execute(
                "SELECT b.content_hash FROM beliefs b "
                "JOIN json_each(?) AS cand ON cand.value = b.content_hash",
                (json.dumps(sorted(set(content_hashes))),),
            )
            hashes = {str(r["content_hash"]) for r in cur.fetchall()}
        return ids, hashes

    def get_belief_by_content_hash(
        self, content_hash: str, *, include_retired: bool = False
    ) -> Belief | None:
        """Look up a belief by its content_hash. Returns None if not found.

        Used by ingest paths to detect re-ingest of identical content
        across different (source, text) pairs, for example the same
        sentence ingested once via transcript-ingest and once via onboarding.
        When found, the caller records a belief_corroborations row
        instead of silently dropping the duplicate.

        Retired rows are excluded by default, matching :meth:`get_belief`
        (#1210). ``include_retired=True`` is for the two callers that use
        this as a *UNIQUE-constraint guard* rather than to read content:
        `content_hash` is `NOT NULL UNIQUE` (#219), so a tombstone still
        owns its hash and an insert that cannot see it trips the
        constraint. Those callers must then decide what a re-assertion of
        retired content means — see :meth:`insert_or_corroborate` (#1215).
        """
        lifecycle = "" if include_retired else "AND b.valid_to IS NULL"
        cur = self._conn.execute(
            f"""
            SELECT b.*,
                   (SELECT COUNT(*) FROM belief_corroborations bc
                    WHERE bc.belief_id = b.id) AS corroboration_count
            FROM beliefs b
            WHERE b.content_hash = ? {lifecycle}
            LIMIT 1
            """,  # noqa: S608 -- lifecycle is a compile-time literal
            (content_hash,),
        )
        row = cur.fetchone()
        return _row_to_belief(row) if row else None

    def get_belief(
        self, belief_id: str, *, include_retired: bool = False
    ) -> Belief | None:
        """Read one belief by id. Retired rows are excluded by default.

        A soft-deleted belief (``valid_to IS NOT NULL``) is a tombstone,
        not content. Before #1210 this method had no lifecycle filter, so
        everything downstream of it — BFS, `propagate_valence`, feedback,
        context assembly — still saw retired beliefs even though search
        did not. The measured consequence was that a retired belief
        accrued evidence: one `aelf feedback` on a *neighbour* propagated
        into it (alpha 9.0 -> 9.9 plus an audit row), invisibly, because
        the FTS prune kept it out of search but nothing kept it out of the
        graph. `aelf restore` then returned it at a posterior the user
        never endorsed.

        ``include_retired=True`` is the explicit opt-out, for the callers
        that must address a tombstone: the id-collision guard in
        :meth:`insert_belief` (a tombstone still owns its primary key),
        the `retire`/`delete` lifecycle commands, `lock` re-lock, and the
        migration existence checks. Everything that reads a belief in
        order to *use* it takes the default.
        """
        lifecycle = "" if include_retired else "AND b.valid_to IS NULL"
        cur = self._conn.execute(
            f"""
            SELECT b.*,
                   (SELECT COUNT(*) FROM belief_corroborations bc
                    WHERE bc.belief_id = b.id) AS corroboration_count
            FROM beliefs b
            WHERE b.id = ? {lifecycle}
            """,  # noqa: S608 -- lifecycle is a compile-time literal
            (belief_id,),
        )
        row = cur.fetchone()
        return _row_to_belief(row) if row else None

    def find_beliefs_by_id_prefix(
        self, prefix: str, *, limit: int = 10
    ) -> list[Belief]:
        """Resolve an id, or an id prefix, to belief rows (#1553).

        Tombstones are **included**, unlike :meth:`get_belief`. This is
        an addressing surface rather than a retrieval one, and the id a
        user holds — copied out of an injected block that may be weeks
        old — can perfectly well name a retired belief. A caller that
        wants active rows only filters on ``valid_to`` itself.

        An exact id wins outright: when some row's id equals ``prefix``
        that row comes back alone, so a short id that happens to prefix
        a longer one still addresses itself instead of reporting an
        ambiguity against its own neighbour.

        Otherwise every row whose id starts with ``prefix`` comes back,
        id-ascending, at most ``limit`` of them. Returning the whole
        matching set rather than the first row is the point: the caller
        names the ambiguity, and never guesses among them.

        An empty ``prefix`` matches nothing. "Every belief in the store"
        is the one answer an addressing call cannot have meant.

        The prefix arm is a table scan — ``substr(id, 1, ?) = ?`` uses
        no index — and is written that way on purpose. ``LIKE prefix ||
        '%'`` would index-scan, but a ``%`` or ``_`` anywhere in the id
        the user pasted would silently become a wildcard, turning the
        exact lookup this method exists to provide back into a search.
        """
        if not prefix:
            return []
        if limit < 1:
            raise ValueError(f"limit must be >= 1; got {limit!r}")
        cur = self._conn.execute(
            """
            SELECT b.*,
                   (SELECT COUNT(*) FROM belief_corroborations bc
                    WHERE bc.belief_id = b.id) AS corroboration_count
            FROM beliefs b
            WHERE b.id = ?
            """,
            (prefix,),
        )
        exact = cur.fetchone()
        if exact is not None:
            return [_row_to_belief(exact)]
        cur = self._conn.execute(
            """
            SELECT b.*,
                   (SELECT COUNT(*) FROM belief_corroborations bc
                    WHERE bc.belief_id = b.id) AS corroboration_count
            FROM beliefs b
            WHERE substr(b.id, 1, ?) = ?
            ORDER BY b.id ASC
            LIMIT ?
            """,
            (len(prefix), prefix, limit),
        )
        return [_row_to_belief(row) for row in cur.fetchall()]

    def update_belief(self, b: Belief) -> None:
        """Full-row update; every column on the `beliefs` row that is
        a property of the `Belief` dataclass round-trips through here."""
        if b.retention_class not in RETENTION_CLASSES:
            raise ValueError(
                f"invalid retention_class {b.retention_class!r}; "
                f"must be one of {sorted(RETENTION_CLASSES)}"
            )
        if b.lock_tier not in LOCK_TIERS:
            raise ValueError(
                f"invalid lock_tier {b.lock_tier!r}; "
                f"must be one of {sorted(LOCK_TIERS)}"
            )
        validate_belief_scope(b.scope)
        update_params = (
            b.content, b.content_hash, b.alpha, b.beta, b.type,
            b.lock_level, b.locked_at,
            b.created_at, b.last_retrieved_at, b.session_id,
            b.origin,
            b.retention_class, b.valid_to, b.scope, b.project_context,
            b.last_confirmed_at, b.lock_tier, b.lock_expires_at,
            b.lock_trigger, b.lock_project, b.agent_type, b.id,
        )
        for attempt in range(3):
            try:
                self._conn.execute(
                    """
                    UPDATE beliefs SET
                        content = ?,
                        content_hash = ?,
                        alpha = ?,
                        beta = ?,
                        type = ?,
                        lock_level = ?,
                        locked_at = ?,
                        created_at = ?,
                        last_retrieved_at = ?,
                        session_id = ?,
                        origin = ?,
                        retention_class = ?,
                        valid_to = ?,
                        scope = ?,
                        project_context = ?,
                        last_confirmed_at = ?,
                        lock_tier = ?,
                        lock_expires_at = ?,
                        lock_trigger = ?,
                        lock_project = ?,
                        agent_type = ?
                    WHERE id = ?
                    """,
                    update_params,
                )
                break
            except sqlite3.OperationalError as exc:
                if (
                    attempt >= 2
                    or not self._ensure_optional_belief_columns(exc)
                ):
                    raise
        self._conn.execute("DELETE FROM beliefs_fts WHERE id = ?", (b.id,))
        self._conn.execute(
            "INSERT INTO beliefs_fts (id, content) VALUES (?, ?)",
            (b.id, b.content),
        )
        # Rewrite entity rows for this belief: drop and re-extract.
        # Single-transaction with the FTS5 rewrite so we never expose
        # a half-updated index to readers between commits.
        self._conn.execute(
            "DELETE FROM belief_entities WHERE belief_id = ?", (b.id,)
        )
        self._write_belief_entities(b.id, b.content)
        self._bump_belief_version(b.id)
        self._commit_mutation()

    def bump_posterior(
        self, belief_id: str, d_alpha: float, d_beta: float,
    ) -> tuple[float, float] | None:
        """Add `(d_alpha, d_beta)` to a belief's posterior in one statement.

        Returns the post-update `(alpha, beta)`, or None when no row
        matched `belief_id`.

        This exists because `update_belief` is a whole-row write of an
        in-memory snapshot, which makes every posterior move an
        unsynchronised read-modify-write (#1168): concurrent hook
        processes each read the same alpha, each add their delta to that
        stale value, and the last writer wins — 180 of 240 events were
        lost in the reproduction on the issue. It also clobbers columns
        the caller never intended to touch, so a feedback write landing
        on a stale snapshot could revert a lock a concurrent `aelf lock`
        had just committed.

        `SET alpha = alpha + ?` is evaluated by SQLite against the
        committed row, so the increment is atomic without any read on
        the Python side. Callers pass non-negative deltas (the
        Beta-Bernoulli update only ever adds evidence); no floor is
        applied, so a negative delta can drive the posterior below zero
        exactly as the raw SQL paths already can.
        """
        cur = self._conn.execute(
            "UPDATE beliefs SET alpha = alpha + ?, beta = beta + ? "
            "WHERE id = ?",
            (d_alpha, d_beta, belief_id),
        )
        if cur.rowcount == 0:
            return None
        row = self._conn.execute(
            "SELECT alpha, beta FROM beliefs WHERE id = ?", (belief_id,)
        ).fetchone()
        if row is None:  # pragma: no cover - deleted between the two statements
            return None
        if d_alpha != 0.0 or d_beta != 0.0:
            self._conn.execute(
                "INSERT OR IGNORE INTO schema_meta (key, value) "
                "VALUES (?, '1')",
                (SCHEMA_META_CONFIDENCE_MOVED,),
            )
            if self._txn_depth == 0:
                self._confidence_moved_cache = True
        self._bump_belief_version(belief_id)
        self._commit_mutation()
        return (float(row["alpha"]), float(row["beta"]))

    def latest_feedback_timestamps(self, belief_ids: Sequence[str]) -> dict[str, str]:
        """Return latest earned ``feedback_history.created_at`` per belief id (#1942).

        Excludes passive hook exposure (``source = 'hook'``) and session fade rows
        (``source GLOB 'session_fade:*'``) so only real feedback refreshes a belief's
        read-time posterior decay anchor. Parses timestamps to UTC instants in Python
        so mixed timezone offsets and malformed strings cannot shadow valid instants.
        Uses ``idx_feedback_belief`` in batches of 500.
        """
        ids = list(dict.fromkeys(belief_ids))
        if not ids:
            return {}
        best_ts: dict[str, float] = {}
        best_iso: dict[str, str] = {}
        for start in range(0, len(ids), 500):
            chunk = ids[start : start + 500]
            placeholders = ",".join("?" for _ in chunk)
            rows = self._conn.execute(
                f"SELECT belief_id, created_at FROM feedback_history "
                f"WHERE belief_id IN ({placeholders}) "
                f"AND source != 'hook' AND source NOT GLOB 'session_fade:*'",
                chunk,
            ).fetchall()
            for bid, raw_ts in rows:
                if not raw_ts:
                    continue
                try:
                    dt = datetime.fromisoformat(str(raw_ts).replace("Z", "+00:00"))
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    dt_utc = dt.astimezone(timezone.utc)
                    epoch = dt_utc.timestamp()
                except (ValueError, OverflowError, OSError):
                    continue
                key = str(bid)
                if key not in best_ts or epoch > best_ts[key]:
                    best_ts[key] = epoch
                    best_iso[key] = dt_utc.isoformat()
        return best_iso

    def _set_secure_delete(self, enabled: bool) -> int | None:
        """Enable or disable SQLite `PRAGMA secure_delete`; return prior setting."""
        row = self._conn.execute("PRAGMA secure_delete").fetchone()
        prior = int(row[0]) if row is not None else None
        target = 1 if enabled else 0
        if prior != target:
            self._conn.execute(f"PRAGMA secure_delete = {'ON' if enabled else 'OFF'}")
        return prior

    def _restore_secure_delete(self, prior: int | None) -> None:
        if prior is None:
            return
        self._conn.execute(f"PRAGMA secure_delete = {'ON' if prior else 'OFF'}")

    def _unlink_bm25f_sidecar(self) -> None:
        """Remove any persisted `.bm25f` sidecar so deleted terms leave disk (#1984)."""
        if self._read_only or self._db_path == ":memory:":
            return
        try:
            Path(self._db_path + ".bm25f").unlink(missing_ok=True)
        except OSError:
            # Best-effort sidecar cleanup; unlink errors do not affect DB consistency and are retried on next rebuild.
            pass

    def _vacuum_and_checkpoint_after_delete(self) -> None:
        """Reclaim freed pages and truncate WAL after a scrub (#1961)."""
        if self._read_only:
            return
        prior = self._set_secure_delete(True)
        try:
            self._conn.execute("VACUUM")
            if self._db_path != ":memory:":
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        finally:
            self._restore_secure_delete(prior)

    @staticmethod
    def _scrub_log_row_meta(
        raw_meta_blob: object,
        scrubber: _StringScrubber | None,
    ) -> tuple[dict[str, object] | None, bool, bool, bool]:
        """Redact deleted `derived_from.prior_text` from one `ingest_log.raw_meta`."""
        if not isinstance(raw_meta_blob, str) or not raw_meta_blob:
            return (None, False, False, False)
        try:
            parsed = json.loads(raw_meta_blob)
        except (json.JSONDecodeError, TypeError):
            return (None, False, False, False)
        if not isinstance(parsed, dict):
            return (None, False, False, False)
        meta_dict = cast(dict[str, object], parsed)
        df = meta_dict.get("derived_from")
        if not isinstance(df, dict):
            return (meta_dict, False, False, False)
        df_dict = cast(dict[str, object], df)
        prior = df_dict.get("prior_text")
        if not isinstance(prior, str) or not prior:
            return (meta_dict, False, False, False)
        if scrubber is not None and scrubber.contains_any(prior):
            df_dict.pop("prior_text", None)
            if not df_dict:
                meta_dict.pop("derived_from", None)
            return (meta_dict, True, True, False)
        return (meta_dict, False, False, True)

    @staticmethod
    def _should_drop_derived_edge(
        elem: list[object],
        *,
        deleted_ids: set[str],
        live_ids: set[str] | None,
        prior_cleared: bool,
        has_live_prior: bool,
    ) -> bool:
        if len(elem) != 3:
            return False
        src_s = str(elem[0])
        dst_s = str(elem[1])
        etype_s = str(elem[2])
        points_deleted = src_s in deleted_ids or dst_s in deleted_ids
        if points_deleted and (prior_cleared or not has_live_prior):
            return True
        return bool(
            prior_cleared
            and etype_s == EDGE_DERIVED_FROM
            and (live_ids is None or dst_s not in live_ids)
        )

    @classmethod
    def _scrub_log_row_edges(
        cls,
        edge_blob: object,
        *,
        deleted_ids: set[str],
        live_ids: set[str] | None,
        prior_cleared: bool,
        has_live_prior: bool,
    ) -> tuple[str | None, bool]:
        """Filter deleted or orphaned entries out of `ingest_log.derived_edge_ids`."""
        new_edge_blob: str | None = (
            str(edge_blob) if edge_blob is not None else None
        )
        if not isinstance(edge_blob, str) or not edge_blob:
            return (new_edge_blob, False)
        try:
            parsed_edges = json.loads(edge_blob)
        except (json.JSONDecodeError, TypeError):
            return (new_edge_blob, False)
        if not isinstance(parsed_edges, list):
            return (new_edge_blob, False)

        kept_edges: list[object] = []
        edge_changed = False
        for item in cast(list[object], parsed_edges):
            if not isinstance(item, list):
                kept_edges.append(item)
                continue
            elem = cast(list[object], item)
            if cls._should_drop_derived_edge(
                elem,
                deleted_ids=deleted_ids,
                live_ids=live_ids,
                prior_cleared=prior_cleared,
                has_live_prior=has_live_prior,
            ):
                edge_changed = True
            else:
                kept_edges.append(elem)
        if edge_changed:
            new_edge_blob = json.dumps(kept_edges)
        return (new_edge_blob, edge_changed)

    def _fetch_neighbor_scrub_log_rows(
        self,
        deleted_ids: set[str],
    ) -> list[sqlite3.Row]:
        """Fetch candidate `ingest_log` rows that may carry neighbor text or edges."""
        if len(deleted_ids) == 1:
            only_id = next(iter(deleted_ids))
            return self._conn.execute(
                "SELECT id, raw_meta, derived_edge_ids FROM ingest_log "
                "WHERE (derived_edge_ids IS NOT NULL AND instr(derived_edge_ids, ?) > 0) "
                "   OR (raw_meta IS NOT NULL AND instr(raw_meta, '\"derived_from\"') > 0)",
                (only_id,),
            ).fetchall()
        return self._conn.execute(
            "SELECT id, raw_meta, derived_edge_ids FROM ingest_log "
            "WHERE (derived_edge_ids IS NOT NULL AND derived_edge_ids != '[]') "
            "   OR (raw_meta IS NOT NULL AND instr(raw_meta, '\"derived_from\"') > 0)",
        ).fetchall()

    def _plan_edge_anchor_scrubs(
        self,
        scrubber: _StringScrubber,
    ) -> list[tuple[str | None, str, str, str]]:
        """Compute `edges.anchor_text` redactions for `scrubber`."""
        edge_updates: list[tuple[str | None, str, str, str]] = []
        for erow in self._conn.execute(
            "SELECT src, dst, type, anchor_text FROM edges "
            "WHERE anchor_text IS NOT NULL AND anchor_text != ''"
        ):
            anchor = str(erow["anchor_text"])
            cleaned = scrubber.scrub_anchor(anchor)
            if cleaned != anchor:
                edge_updates.append(
                    (
                        cleaned,
                        str(erow["src"]),
                        str(erow["dst"]),
                        str(erow["type"]),
                    )
                )
        return edge_updates

    def _plan_neighbor_scrubs(
        self,
        *,
        deleted_ids: set[str],
        scrubber: _StringScrubber | None,
        live_ids: set[str] | None = None,
        log_rows: Sequence[sqlite3.Row] | None = None,
    ) -> tuple[list[tuple[str, str | None, str]], list[tuple[str | None, str, str, str]]]:
        """Compute `ingest_log` and `edges.anchor_text` redactions (#1984).

        Touches only `raw_meta.derived_from.prior_text`, `derived_edge_ids`,
        and `edges.anchor_text`. Other `raw_meta` keys (`role`, `call_site`,
        etc.) are preserved verbatim.
        """
        if log_rows is None:
            log_rows = self._fetch_neighbor_scrub_log_rows(deleted_ids)

        log_updates: list[tuple[str, str | None, str]] = []
        for row in log_rows:
            raw_meta_blob = row["raw_meta"]
            meta_dict, meta_changed, prior_cleared, has_live_prior = (
                self._scrub_log_row_meta(raw_meta_blob, scrubber)
            )
            new_edge_blob, edge_changed = self._scrub_log_row_edges(
                row["derived_edge_ids"],
                deleted_ids=deleted_ids,
                live_ids=live_ids,
                prior_cleared=prior_cleared,
                has_live_prior=has_live_prior,
            )
            if meta_changed or edge_changed:
                new_meta_str = (
                    json.dumps(meta_dict)
                    if meta_dict is not None
                    else (str(raw_meta_blob) if raw_meta_blob is not None else "{}")
                )
                log_updates.append((new_meta_str, new_edge_blob, str(row["id"])))

        edge_updates = (
            self._plan_edge_anchor_scrubs(scrubber)
            if scrubber is not None
            else []
        )
        return (log_updates, edge_updates)

    def delete_belief(self, belief_id: str) -> None:
        row = self._conn.execute(
            "SELECT content FROM beliefs WHERE id = ?", (belief_id,)
        ).fetchone()
        deleted_texts: list[str] = []
        if row is not None:
            content = str(row["content"])
            if content:
                deleted_texts.append(content)

        prior_secure_delete = self._set_secure_delete(True)
        try:
            self._conn.execute("DELETE FROM beliefs WHERE id = ?", (belief_id,))
            self._conn.execute("DELETE FROM beliefs_fts WHERE id = ?", (belief_id,))
            self._conn.execute(
                "DELETE FROM edges WHERE src = ? OR dst = ?",
                (belief_id, belief_id),
            )
            try:
                self._conn.execute(
                    "DELETE FROM edge_log WHERE src = ? OR dst = ?",
                    (belief_id, belief_id),
                )
            except sqlite3.OperationalError as exc:
                if _EDGE_LOG_MISSING not in str(exc):
                    raise
            self._conn.execute(
                "DELETE FROM belief_entities WHERE belief_id = ?", (belief_id,)
            )
            # #1948: prune exposure-only retrieval rows (`source = 'hook'`) so
            # hard-deleted beliefs do not leave hundreds of orphan exposure rows
            # behind, while preserving intentional audit rows (e.g.
            # `user_deleted`, `user_deleted_force`).
            self._conn.execute(
                "DELETE FROM feedback_history "
                "WHERE belief_id = ? "
                "AND source IN (SELECT je.value FROM json_each(?) je)",
                (belief_id, json.dumps(sorted(EXPOSURE_ONLY_FEEDBACK_SOURCES))),
            )
            purged_texts: list[str] = []
            self._purge_ingest_text(belief_id, cleared_texts=purged_texts)
            for pt in purged_texts:
                if pt and pt not in deleted_texts:
                    deleted_texts.append(pt)

            scrub_texts = [
                t
                for t in deleted_texts
                if self._conn.execute(
                    "SELECT 1 FROM beliefs WHERE instr(content, ?) > 0 LIMIT 1",
                    (t,),
                ).fetchone()
                is None
            ]
            scrubber = _StringScrubber(scrub_texts) if scrub_texts else None
            log_updates, edge_updates = self._plan_neighbor_scrubs(
                deleted_ids={belief_id},
                scrubber=scrubber,
            )
            if log_updates:
                self._conn.executemany(
                    "UPDATE ingest_log SET raw_meta = ?, derived_edge_ids = ? "
                    "WHERE id = ?",
                    log_updates,
                )
            if edge_updates:
                self._conn.executemany(
                    "UPDATE edges SET anchor_text = ? "
                    "WHERE src = ? AND dst = ? AND type = ?",
                    edge_updates,
                )
            self._conn.execute(
                "INSERT INTO beliefs_fts(beliefs_fts) VALUES('rebuild')"
            )
            self._commit_mutation(structural=True)
            self._unlink_bm25f_sidecar()
            if self._txn_depth == 0 and not self._conn.in_transaction:
                self._vacuum_and_checkpoint_after_delete()
            else:
                self._pending_delete_scrub = True
        finally:
            self._restore_secure_delete(prior_secure_delete)

    def _purge_ingest_text(
        self,
        belief_id: str,
        *,
        cleared_texts: list[str] | None = None,
    ) -> int:
        """Clear the text of the log rows that derived only deleted beliefs (#1946).

        A row is cleared when its `derived_belief_ids` names `belief_id`
        and no id it names is still a `beliefs` row. A retired belief is
        still a row and still holds its text, so a row that derived one
        keeps its text. `raw_text` becomes `''`, since the column is NOT
        NULL, and `raw_meta` becomes `INGEST_META_PURGED_AT` and
        `INGEST_META_PURGED_SHA256` only, so whatever the meta carried
        (frontmatter, spans, turn hashes) goes too. A row cleared before
        keeps its first marker. Runs inside the caller's transaction.
        Returns the number of rows cleared.
        """
        # `instr` narrows the scan; the JSON decode below decides, so an id
        # that is a substring of another id never matches.
        rows = self._conn.execute(
            "SELECT id, raw_text, derived_belief_ids FROM ingest_log "
            "WHERE derived_belief_ids IS NOT NULL "
            "AND instr(derived_belief_ids, ?) > 0",
            (belief_id,),
        ).fetchall()
        now = datetime.now(timezone.utc).isoformat()
        cleared = 0
        for row in rows:
            try:
                ids = json.loads(row["derived_belief_ids"])
            except (json.JSONDecodeError, TypeError):
                continue
            if not isinstance(ids, list):
                continue
            names = [str(i) for i in cast(list[object], ids)]
            if belief_id not in names:
                continue
            live = self._conn.execute(
                "SELECT 1 FROM beliefs "
                "WHERE id IN (SELECT je.value FROM json_each(?) je) LIMIT 1",
                (json.dumps(names),),
            ).fetchone()
            if live is not None:
                continue
            raw_text = str(row["raw_text"])
            if raw_text == "":
                continue
            meta = {
                INGEST_META_PURGED_AT: now,
                INGEST_META_PURGED_SHA256: hashlib.sha256(
                    raw_text.encode("utf-8", errors="surrogatepass")
                ).hexdigest(),
            }
            self._conn.execute(
                "UPDATE ingest_log SET raw_text = '', raw_meta = ? WHERE id = ?",
                (json.dumps(meta), row["id"]),
            )
            if cleared_texts is not None:
                cleared_texts.append(raw_text)
            cleared += 1
        return cleared

    def soft_delete_belief(self, belief_id: str, ts: str | None = None) -> None:
        """Set `valid_to` on a belief to soft-delete it (v2.1 #548 wonder GC).

        Only moves beliefs from active (valid_to IS NULL) to soft-deleted.
        Calling this on an already-GC'd belief is a no-op (idempotent via
        the WHERE clause). Does not remove edges, entity-index, or
        corroboration rows — the phantom's evidence trail is preserved for
        audit. The derived FTS index row *is* pruned (mirrors
        ``delete_belief``) so the soft-deleted belief stops matching
        keyword search; read-side queries also filter ``valid_to IS NULL``,
        so this is index hygiene plus defense-in-depth (#980).

        That last clause was aspirational until #1210: :meth:`get_belief`
        had no lifecycle filter, so the FTS prune was doing the whole job
        alone and everything reached by id rather than by search — BFS,
        ``propagate_valence``, feedback, context assembly — still saw the
        tombstone. It is true now, and :meth:`get_belief` is where it is
        enforced.

        Retiring a locked belief also ends its lock (#1945): it clears
        ``lock_level``, ``locked_at`` and ``lock_expires_at``, as
        ``aelf unlock`` does, and writes one ``lock:retire`` audit row
        stamped with the retire time. Before #1945 the retired row kept
        ``lock_level = 'user'``: ``aelf status`` counted it, ``aelf locked``
        did not list it, and ``aelf unlock`` could not find it.
        ``lock_tier`` is kept, as ``unlock`` keeps it; it means nothing
        without a lock.
        """
        now = ts if ts is not None else datetime.now(timezone.utc).isoformat()
        cur = self._conn.execute(
            "UPDATE beliefs SET valid_to = ? WHERE id = ? AND valid_to IS NULL",
            (now, belief_id),
        )
        if cur.rowcount > 0:
            self._conn.execute(
                "DELETE FROM beliefs_fts WHERE id = ?", (belief_id,)
            )
            unlocked = self._execute_clear_lock(
                _CLEAR_LOCK_SQL, (LOCK_NONE, belief_id, LOCK_NONE),
            )
            if unlocked.rowcount > 0:
                self._conn.execute(
                    "INSERT INTO feedback_history "
                    "(belief_id, valence, source, created_at) "
                    "VALUES (?, 0.0, ?, ?)",
                    (belief_id, FEEDBACK_SOURCE_LOCK_RETIRE, now),
                )
        self._bump_belief_version(belief_id)
        self._commit_mutation()

    def retire_belief_with_feedback(
        self,
        belief_id: str,
        source: str,
        ts: str | None = None,
        *,
        valence: float = 0.0,
    ) -> bool:
        """Retire a belief and write its `feedback_history` row (#2019).

        Sets `valid_to` as :meth:`soft_delete_belief` does and, in the same
        transaction, appends one row at `valence` (default 0.0) under
        `source`, so the log records when and why the belief left retrieval.
        If either write fails, neither lands. Inside an outer `transaction()`
        block, both writes join that block.

        Returns True when the belief moved from active to retired. On a
        belief that is already retired or unknown, it writes nothing and
        returns False.

        A locked belief also loses its lock, with one ``lock:retire`` row,
        as in :meth:`soft_delete_belief` (#1945). The automatic passes skip
        locked rows, but wonder GC and prune-noise choose their rows before
        this transaction starts, so a lock taken in between reaches here.
        """
        now = ts if ts is not None else datetime.now(timezone.utc).isoformat()
        with self.transaction():
            cur = self._conn.execute(
                "UPDATE beliefs SET valid_to = ? WHERE id = ? AND valid_to IS NULL",
                (now, belief_id),
            )
            if cur.rowcount == 0:
                return False
            self._conn.execute(
                "DELETE FROM beliefs_fts WHERE id = ?", (belief_id,)
            )
            self._conn.execute(
                "INSERT INTO feedback_history "
                "(belief_id, valence, source, created_at) VALUES (?, ?, ?, ?)",
                (belief_id, valence, source, now),
            )
            unlocked = self._execute_clear_lock(
                _CLEAR_LOCK_SQL, (LOCK_NONE, belief_id, LOCK_NONE),
            )
            if unlocked.rowcount > 0:
                self._conn.execute(
                    "INSERT INTO feedback_history "
                    "(belief_id, valence, source, created_at) "
                    "VALUES (?, 0.0, ?, ?)",
                    (belief_id, FEEDBACK_SOURCE_LOCK_RETIRE, now),
                )
            self._bump_belief_version(belief_id)
            self._commit_mutation()
        return True

    def clear_lock(self, belief_id: str) -> bool:
        """Clear the lock fields on one belief, retired or not.

        Sets `lock_level = 'none'` and nulls `locked_at` and
        `lock_expires_at`; `origin` and `lock_tier` are untouched. Returns
        True when a locked row was unlocked, False for an unlocked or
        unknown id. Writes no audit row: the caller owns that.

        `promotion.unlock` uses this rather than `update_belief` (#1945)
        because `update_belief` re-inserts the FTS row, which would put
        a retired belief back into keyword search, and because a
        three-column write cannot clobber a concurrent writer's columns
        the way a whole-row snapshot can (#1168).
        """
        cur = self._execute_clear_lock(
            _CLEAR_LOCK_SQL, (LOCK_NONE, belief_id, LOCK_NONE),
        )
        if cur.rowcount == 0:
            return False
        self._bump_belief_version(belief_id)
        self._commit_mutation()
        return True

    def restore_belief(self, belief_id: str) -> bool:
        """Clear ``valid_to`` on a soft-deleted belief, returning it to active.

        Inverse of ``soft_delete_belief`` (#1081 reversible curation).
        Moves a belief from soft-deleted (``valid_to`` non-NULL — a GC'd
        phantom or a ``retire``/``review --apply`` removal) back to active
        (``valid_to IS NULL``) and re-inserts its derived FTS index row,
        which ``soft_delete_belief`` pruned, so the belief re-enters keyword
        search. Edges, entity-index, and corroboration rows are never
        removed by the soft-delete, so nothing else needs rehydrating.

        Idempotent via the ``valid_to IS NOT NULL`` guard: restoring an
        already-active belief (or an unknown id) is a no-op that returns
        ``False``. Returns ``True`` only when a row actually transitioned
        from soft-deleted to active.
        """
        row = self._conn.execute(
            "SELECT content FROM beliefs WHERE id = ? AND valid_to IS NOT NULL",
            (belief_id,),
        ).fetchone()
        if row is None:
            return False
        self._conn.execute(
            "UPDATE beliefs SET valid_to = NULL "
            "WHERE id = ? AND valid_to IS NOT NULL",
            (belief_id,),
        )
        # Re-insert the FTS row soft_delete pruned. DELETE-then-INSERT is
        # defensive: soft_delete already removed it, but a stale row must
        # never survive into the rebuilt index.
        self._conn.execute("DELETE FROM beliefs_fts WHERE id = ?", (belief_id,))
        self._conn.execute(
            "INSERT INTO beliefs_fts (id, content) VALUES (?, ?)",
            (belief_id, row["content"]),
        )
        self._bump_belief_version(belief_id)
        self._commit_mutation()
        return True

    def update_last_confirmed_at(self, belief_id: str, ts_iso: str) -> None:
        """Set ``last_confirmed_at`` on a belief (v3.5 #936 review workflow).

        Called by ``aelf review --apply`` when the user marks a belief
        ``keep``. Updates only active beliefs (``valid_to IS NULL``) —
        a no-op on soft-deleted rows. Idempotent: calling again with a
        later timestamp advances the confirmation clock.
        """
        self._conn.execute(
            "UPDATE beliefs SET last_confirmed_at = ? WHERE id = ? AND valid_to IS NULL",
            (ts_iso, belief_id),
        )
        self._bump_belief_version(belief_id)
        self._commit_mutation()

    def list_review_candidates(self, *, limit: int = 10) -> list[Belief]:
        """Return active beliefs to surface in the weekly review file (#936).

        Candidates are active (``valid_to IS NULL``) non-user-locked beliefs,
        ordered by:
          1. never-confirmed first (``last_confirmed_at IS NULL`` then ASC)
          2. oldest-retrieved next (``last_retrieved_at IS NULL`` then ASC)
          3. oldest-created as final tiebreak

        SQLite-portable equivalent of ``NULLS FIRST`` is the
        ``(col IS NULL) DESC, col ASC`` pair, matching the convention
        used by ``aelf stale`` (#933).

        This ordering surfaces beliefs that have drifted furthest from
        any human-confirmation signal, making them the highest-priority
        candidates for the keep/remove/lock verdict.
        """
        cur = self._conn.execute(
            """
            SELECT b.*,
                   (SELECT COUNT(*) FROM belief_corroborations bc
                    WHERE bc.belief_id = b.id) AS corroboration_count
            FROM beliefs b
            WHERE b.valid_to IS NULL
              AND b.lock_level != 'user'
            ORDER BY
                (b.last_confirmed_at IS NULL) DESC, b.last_confirmed_at ASC,
                (b.last_retrieved_at IS NULL) DESC, b.last_retrieved_at ASC,
                b.created_at ASC
            LIMIT ?
            """,
            (int(limit),),
        )
        return [_row_to_belief(r) for r in cur.fetchall()]

    def query_wonder_gc_candidates(
        self,
        *,
        cutoff_ts: str,
        alpha_default: float = 0.3,
        beta_default: float = 1.0,
        alpha_epsilon: float = 1e-9,
        beta_epsilon: float = 1e-9,
    ) -> list[str]:
        """Return belief IDs eligible for wonder GC (v2.1 #548).

        Candidates satisfy ALL of:
        - type = 'speculative'
        - origin = ORIGIN_SPECULATIVE
        - valid_to IS NULL (still active)
        - created_at < cutoff_ts (older than ttl_days)
        - alpha <= alpha_default + epsilon AND beta <= beta_default + epsilon
          (priors unchanged from wonder_ingest defaults)
        - no *endorsement* feedback_history rows — rows whose source is in
          `EXPOSURE_ONLY_FEEDBACK_SOURCES` do not count (#1171). Every
          other row counts, including a valence-0 retire row (#2019)
        - no RESOLVES edges (incoming or outgoing)
        - lock_level != 'user' (#1658): GC never collects a phantom you
          locked, at either lock tier, whatever its evidence

        #1171: the feedback-row clause originally read "no feedback_history
        rows at all", as a proxy for "the posterior was never touched". #1086
        broke the proxy by writing an audit-only row per retrieval exposure
        *without* moving the posterior, so one hook surfacing made a phantom
        permanently uncollectable — the 14-day TTL never fired again. Excluding
        exposure-only sources is safe because the alpha/beta clause above is
        the exact guard: `_bayesian_update` only ever *increases* alpha or
        beta (zero valence is rejected at the `apply_feedback` boundary), so
        any posterior-moving event pushes the belief out of the epsilon band
        regardless of its source. Pinned by
        test_bayesian_update_is_monotone_so_the_prior_band_is_exact.

        This is the SQL pre-filter only. `wonder_gc` also keeps any phantom
        with a support that #1650 evidence promotion counts (#1658): your
        restatements land on twin beliefs, which this query can't see.

        The caller is responsible for computing `cutoff_ts` from `ttl_days`.
        Returns a list of belief IDs; order is not guaranteed.
        """
        # The exemption set arrives as a single bound JSON array rather than
        # an interpolated `IN (?, ?, …)` list, so the SQL text is fully static
        # — no f-string, nothing to keep in sync between placeholder count and
        # parameter count, and no injection-shaped construction for a reader
        # (or a scanner) to have to reason about. `json_each` is the same
        # mechanism the log-reachability queries above already use; available
        # in SQLite ≥ 3.38, standard in Python 3.12+.
        #
        # The empty case needs no special branch: `json_each('[]')` yields no
        # rows, so `NOT IN (<empty>)` is true for every row and the clause
        # becomes a no-op — which is exactly the pre-#1171 "any feedback row
        # protects it" behaviour.
        exposure_only_json = json.dumps(sorted(EXPOSURE_ONLY_FEEDBACK_SOURCES))
        cur = self._conn.execute(
            f"""
            SELECT b.id
            FROM beliefs b
            WHERE b.type = 'speculative'
              AND b.origin = 'speculative'
              AND b.valid_to IS NULL
              AND b.lock_level != ?
              AND b.created_at < ?
              AND b.alpha <= ?
              AND b.beta  <= ?
              AND NOT EXISTS (
                  SELECT 1 FROM feedback_history fh
                  WHERE fh.belief_id = b.id
                    AND fh.source NOT IN (
                        SELECT je.value FROM json_each(?) je
                    )
              )
              AND NOT EXISTS (
                  SELECT 1 FROM edges e
                  WHERE e.type = 'RESOLVES'
                    AND (e.src = b.id OR e.dst = b.id)
                    AND {_E_EDGE_IN_USE}
              )
            """,  # noqa: S608 -- interpolates constant predicate _E_EDGE_IN_USE
            (
                LOCK_USER,
                cutoff_ts,
                alpha_default + alpha_epsilon,
                beta_default + beta_epsilon,
                exposure_only_json,
            ),
        )
        return [row["id"] for row in cur.fetchall()]

    def list_active_speculative_beliefs(self) -> list["Belief"]:
        """Return all active (valid_to IS NULL) speculative phantom beliefs.

        Used by the Surface B phantom promotion trigger (#550): after
        `aelf lock <text>` writes, the caller scans this list for any
        phantom whose content_hash or normalized text matches the lock
        target, then promotes matches in the same transaction.

        Returns beliefs ordered by created_at ASC so the caller gets a
        deterministic ordering for logging. The list is expected to be
        small (< 100 rows in practice); no LIMIT is applied.
        """
        cur = self._conn.execute(
            """
            SELECT b.*,
                   (SELECT COUNT(*) FROM belief_corroborations bc
                    WHERE bc.belief_id = b.id) AS corroboration_count
            FROM beliefs b
            WHERE b.type = 'speculative'
              AND b.origin = 'speculative'
              AND b.valid_to IS NULL
            ORDER BY b.created_at ASC
            """
        )
        return [_row_to_belief(r) for r in cur.fetchall()]

    # --- Entity index (v1.3 L2.5 retrieval) ------------------------------

    def _write_belief_entities(self, belief_id: str, content: str) -> None:
        """Extract entities from `content` and insert one row per match.

        Called inside `insert_belief` and `update_belief` BEFORE the
        outer commit. Failure here aborts the parent transaction —
        the index ↔ store invariant is preserved (either both rows
        commit or neither does). The extractor is pure regex; it does
        not raise under normal input.

        Lazy import of `aelfrice.entity_extractor` to keep the import
        graph acyclic (entity_extractor imports only
        `aelfrice.np_pattern`, not store) and so the extra cost of
        regex compilation is paid once on first insert rather than at
        module load.
        """
        from aelfrice.entity_extractor import extract_entities

        entities = extract_entities(content)
        if not entities:
            return
        rows = [
            (belief_id, e.lower, e.raw, e.kind, e.span_start, e.span_end)
            for e in entities
        ]
        self._conn.executemany(
            "INSERT OR IGNORE INTO belief_entities "
            "(belief_id, entity_lower, entity_raw, kind, span_start, span_end) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            rows,
        )

    def lookup_entities(
        self,
        entity_lowers: Iterable[str],
        *,
        limit: int,
        origin_tiebreak: bool = False,
        fan_effect: bool = False,
    ) -> list[tuple[str, int]]:
        """Return [(belief_id, overlap_count)] sorted overlap DESC, id ASC.

        `entity_lowers` is the lowercased entity-text key per row in
        `belief_entities`. Distinct keys are GROUP BY'd so the same
        entity occurring twice in one belief still counts as one
        overlap (the spec ranks by entity overlap COUNT, not by
        match count).

        `origin_tiebreak` (#1089 axis 2, default off): when set, an
        equal-overlap tie is broken by origin priority (curated
        `user_validated` over conversational `user_transcript`) before
        the id tie-break, so the L2.5 entity tier ranks curated content
        above conversational capture on a tie — matching the L1
        behaviour. Off is byte-identical to the prior overlap/id order.

        `fan_effect` (#1176 proposal 3, default off): rank by ACT-R
        fan-weighted activation instead of the raw overlap count — see
        `_lookup_entities_fan`. The returned tuples keep the same shape
        and the second element is still the overlap count, and the row
        COUNT is `min(pool, limit)` either way. The ORDER differs — so
        under truncation the returned *set* differs too: at a top-k, a
        token budget, or any `[:n]`, which beliefs you get depends on
        whether this lane ran. Take the whole pool before slicing, or
        treat the selected set as lane-dependent. Only a caller whose
        `limit` covers the whole candidate pool can ignore which lane
        ran (#1462).

        Empty input returns [] without hitting SQLite. The L2.5
        retrieval tier consumes this via `lookup_entities` directly —
        there is no separate index object to keep in sync with the
        underlying table.
        """
        keys = [k for k in entity_lowers if k]
        if not keys or limit <= 0:
            return []
        if fan_effect:
            return self._lookup_entities_fan(
                keys, limit=limit, origin_tiebreak=origin_tiebreak,
            )
        # SQL placeholder expansion: avoid building a query with
        # unbounded `?` count by using a temp table-style IN clause.
        # SQLite's parameter cap is 999 by default; we trim above
        # that defensively (the L2.5 query-side extraction caps at
        # 16 entities per call so this is generous).
        keys = list(dict.fromkeys(keys))[:512]
        placeholders = ",".join("?" * len(keys))
        # Origin tie-break (#1089): break an equal-overlap tie by origin
        # priority DESC before the id tie-break. The CASE bounds the
        # origin strings as params (no injection); ranks are literals.
        if origin_tiebreak:
            order_by = (
                "ORDER BY overlap DESC, "
                + _ORIGIN_PRIORITY_CASE + " DESC, be.belief_id ASC"
            )
            order_params: tuple[str, ...] = _ORIGIN_PRIORITY_PARAMS
        else:
            order_by = "ORDER BY overlap DESC, be.belief_id ASC"
            order_params = ()
        # JOIN beliefs to exclude soft-deleted rows (valid_to NOT NULL):
        # a GC'd phantom or review-removed belief must not surface via the
        # entity-index lane. The belief_entities rows themselves are left
        # intact so the soft-deleted belief's entity audit trail survives;
        # the filter is applied at read time only (#980).
        sql = (
            "SELECT be.belief_id, COUNT(DISTINCT be.entity_lower) AS overlap "  # noqa: S608 -- placeholders are '?' repeats; order_by is from fixed constants
            "FROM belief_entities be "
            "JOIN beliefs b ON b.id = be.belief_id "
            f"WHERE be.entity_lower IN ({placeholders}) "
            "AND b.valid_to IS NULL "
            "GROUP BY be.belief_id "
            + order_by + " "
            "LIMIT ?"
        )
        cur = self._conn.execute(sql, (*keys, *order_params, limit))
        return [(str(r["belief_id"]), int(r["overlap"])) for r in cur.fetchall()]

    def _active_belief_count_for_fan(self) -> int:
        """`count_active_beliefs()`, memoised on `store_generation()` (#1176).

        The bare count is `SELECT COUNT(*) FROM beliefs WHERE valid_to IS
        NULL`, and no index covers that predicate for a bare count — the
        one partial index on it carries `(origin, created_at)`. So it
        scans every row, and measured on a 44,584-belief store it costs
        **1.125 ms p50**, against 0.055 ms for the entire shipped overlap
        lane. Called per query it would make the fan lane ~25x slower
        than the lane it replaces, with 80% of the cost in this one call.

        `store_generation()` is a single keyed lookup in `schema_meta`,
        bumped inside the same transaction as every content mutation, so
        keying the memo on it is exact rather than merely fresh: any
        write that could change the count also changes the key.

        **Generation 0 declines the memo.** `store_generation()` reads 0
        both for a store that has never been mutated and for a pre-v4.2
        DB that has not been reopened, and those are indistinguishable
        from here. Caching under an unmoving key on the second kind would
        pin a stale `N` for the life of the process. `N` enters only as
        `ln(N + 1)`, but it is multiplied by each belief's own overlap
        count, so a stale value does move the ranking between beliefs of
        differing overlap — it is not a free approximation. Paying the
        scan on those stores is the correct trade.
        """
        gen: int = self.store_generation()
        if gen == 0:
            return self.count_active_beliefs()
        memo = self._active_count_memo
        if memo is not None and memo[0] == gen:
            return memo[1]
        n: int = self.count_active_beliefs()
        self._active_count_memo = (gen, n)
        return n

    def _lookup_entities_fan(
        self,
        keys: list[str],
        *,
        limit: int,
        origin_tiebreak: bool,
    ) -> list[tuple[str, int]]:
        """Rank the L2.5 entity lane by ACT-R fan-weighted activation (#1176).

        The shipped lane orders by `COUNT(DISTINCT entity_lower)`, which
        treats every matched entity as worth the same. On this corpus it
        is not: `tmp` appears in 1,480 beliefs and `and` in 1,026, while
        86% of entities appear in exactly one — so a match on `tmp`
        outranks nothing and yet spends a slot on a lane that holds
        unconditional budget precedence.

        Anderson's fan effect replaces the count with a sum of source
        activations, ``A_i = Sum_j S_ji`` over the query entities `j` that
        belief `i` carries, where ``S_ji = S - ln(fan_j)``,
        ``fan_j = 1 + |active beliefs carrying j|`` and ``S = ln(N + 1)``
        over the active belief count. Written as
        ``ln((N + 1) / fan_j)`` this is algebraically IDF — Anderson (1993)
        makes that identification explicitly — so it lands in a system
        that already computes idf rather than introducing a second
        calibration. Every term is non-negative (``fan_j <= N + 1``), so a
        further match can never lower a belief's activation, and with all
        fans equal the ordering degenerates to the overlap count.

        **No `entity_fan` table and no migration** (operator disposition,
        2026-07-30). Fan is counted inline over the query's own keys —
        at most 512, in practice at most `query_entity_cap` — and the
        logarithm is taken in Python, because SQL ``LN()`` requires
        ``SQLITE_ENABLE_MATH_FUNCTIONS``, which is not guaranteed across
        the support matrix. Cost is at parity with the lane it replaces
        — 0.063 ms p50 against 0.054 ms — but only because `N` is
        memoised; see `_active_belief_count_for_fan`, where recomputing
        it per query costs 1.125 ms and dominates everything else.

        Determinism: the activation sum iterates entities in sorted key
        order, so float addition is associativity-stable, and beliefs
        matching the same entity set land on bit-identical activations
        rather than merely close ones. The final order is
        ``(-activation, [-origin_rank,] belief_id)`` — a total order, as
        `belief_id` is unique.

        The second element of each returned tuple is still the overlap
        **count**, not the activation: this method changes the lane's
        ordering, not its interface.
        """
        keys = list(dict.fromkeys(keys))[:512]
        placeholders = ",".join("?" * len(keys))
        n_active = self._active_belief_count_for_fan()
        # `fan_j` counts *active* beliefs only, matching the lane's own
        # `valid_to IS NULL` filter — otherwise a retired belief would
        # keep inflating the fan of every entity it once carried and
        # silently damp a term that is no longer common.
        fan_rows = self._conn.execute(
            "SELECT be.entity_lower AS ent, "  # noqa: S608 -- placeholders are '?' repeats
            "COUNT(DISTINCT be.belief_id) AS fan "
            "FROM belief_entities be "
            "JOIN beliefs b ON b.id = be.belief_id "
            f"WHERE be.entity_lower IN ({placeholders}) "
            "AND b.valid_to IS NULL "
            "GROUP BY be.entity_lower",
            tuple(keys),
        ).fetchall()
        fan: dict[str, int] = {
            str(r["ent"]): int(r["fan"]) for r in fan_rows
        }
        if not fan:
            return []
        pair_rows = self._conn.execute(
            "SELECT DISTINCT be.belief_id AS bid, be.entity_lower AS ent, "  # noqa: S608 -- placeholders are '?' repeats
            "b.origin AS origin "
            "FROM belief_entities be "
            "JOIN beliefs b ON b.id = be.belief_id "
            f"WHERE be.entity_lower IN ({placeholders}) "
            "AND b.valid_to IS NULL",
            tuple(keys),
        ).fetchall()
        matched: dict[str, set[str]] = {}
        origins: dict[str, str] = {}
        for r in pair_rows:
            bid = str(r["bid"])
            matched.setdefault(bid, set()).add(str(r["ent"]))
            origins[bid] = str(r["origin"] or "")
        source_activation: float = math.log(n_active + 1.0)
        scored: list[tuple[float, int, str, int]] = []
        for bid, ents in matched.items():
            # Sorted so the float sum is order-stable across runs and
            # across two beliefs carrying the same entity set.
            activation: float = 0.0
            for ent in sorted(ents):
                activation += source_activation - math.log(fan[ent] + 1.0)
            rank: int = (
                ORIGIN_RETRIEVAL_PRIORITY.get(
                    origins[bid], ORIGIN_RETRIEVAL_PRIORITY_DEFAULT,
                )
                if origin_tiebreak else 0
            )
            scored.append((activation, rank, bid, len(ents)))
        scored.sort(key=lambda t: (-t[0], -t[1], t[2]))
        return [(bid, overlap) for _a, _r, bid, overlap in scored[:limit]]

    def count_belief_entities(self) -> int:
        """Total row count in `belief_entities`. Telemetry / health surface."""
        cur = self._conn.execute(
            "SELECT COUNT(*) AS n FROM belief_entities"
        )
        row = cur.fetchone()
        return int(row["n"]) if row else 0

    def _maybe_backfill_entity_index(self) -> int:
        """One-shot backfill of belief_entities for pre-v1.3 stores.

        First open of a v1.3+ binary against any store (fresh or
        legacy) finds no `entity_backfill_complete` row in
        `schema_meta` and re-extracts entities for every existing
        belief. Idempotent: subsequent opens see the stamped marker
        and short-circuit. Re-running by dropping the marker also
        no-ops because `INSERT OR IGNORE` skips duplicates against
        the composite PK.

        Returns the number of new rows inserted (0 on a stamped
        store; positive on the first run against a non-empty
        legacy store; 0 on a fresh v1.3 store).
        """
        if self.get_schema_meta(SCHEMA_META_ENTITY_BACKFILL):
            return 0
        from aelfrice.entity_extractor import extract_entities
        ids = self.list_belief_ids()
        inserted = 0
        for bid in ids:
            cur = self._conn.execute(
                "SELECT content FROM beliefs WHERE id = ?", (bid,)
            )
            row = cur.fetchone()
            if row is None:
                continue
            content = str(row["content"])
            entities = extract_entities(content)
            if not entities:
                continue
            rows = [
                (bid, e.lower, e.raw, e.kind, e.span_start, e.span_end)
                for e in entities
            ]
            cur2 = self._conn.executemany(
                "INSERT OR IGNORE INTO belief_entities "
                "(belief_id, entity_lower, entity_raw, kind, "
                "span_start, span_end) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                rows,
            )
            if cur2.rowcount > 0:
                inserted += cur2.rowcount
        # Stamp the marker even on an empty-store run so later opens
        # short-circuit. The value is the ISO timestamp of the run;
        # health.py surfaces it as `entity_index_backfilled_at`.
        self.set_schema_meta(
            SCHEMA_META_ENTITY_BACKFILL,
            datetime.now(timezone.utc).isoformat(),
        )
        return inserted

    def _maybe_backfill_temporal_spine(self) -> int:
        """One-shot per-store temporal-spine backfill (#2003).

        Checks ``SCHEMA_META_TEMPORAL_SPINE_BACKFILL`` first so settled
        stores short-circuit with a single ``SELECT``. Otherwise delegates to
        ``temporal_spine.maybe_backfill_temporal_spine(self)``.
        """
        if self.get_schema_meta(SCHEMA_META_TEMPORAL_SPINE_BACKFILL) is not None:
            return 0
        if self._conn.execute("SELECT 1 FROM beliefs LIMIT 1").fetchone() is None:
            raw_env = os.environ.get("AELFRICE_TEMPORAL_SPINE_WRITE")
            if raw_env is not None and raw_env.strip().lower() in {
                "0", "false", "no", "off",
            }:
                return 0
            self.set_schema_meta(
                SCHEMA_META_TEMPORAL_SPINE_BACKFILL,
                f"noop:{datetime.now(timezone.utc).isoformat()}",
            )
            return 0
        from aelfrice.temporal_spine import maybe_backfill_temporal_spine

        result = maybe_backfill_temporal_spine(self)
        self._spine_backfill_result = result
        return int(getattr(result, "n_edges", 0))

    def belief_entities_for(self, belief_id: str) -> list[tuple[str, str, str]]:
        """List of (entity_lower, entity_raw, kind) for one belief.

        Used by tests and the future debug CLI; not on the hot path.
        """
        cur = self._conn.execute(
            "SELECT entity_lower, entity_raw, kind FROM belief_entities "
            "WHERE belief_id = ? ORDER BY span_start ASC",
            (belief_id,),
        )
        return [
            (str(r["entity_lower"]), str(r["entity_raw"]), str(r["kind"]))
            for r in cur.fetchall()
        ]

    def _ensure_fts5_query_probe(self) -> bool:
        """Build the per-connection TEMP tables the disjunctive MATCH
        builder needs. Returns False if they cannot be built.

        Two virtual tables, both views over data that already exists.
        Nothing is written to the database file and no schema migration
        is involved — they live in the `temp` schema for the life of the
        connection, so this is safe on a read-only DB:

        * `fts5_vocab_1177` — `fts5vocab` over `beliefs_fts`, giving the
          document frequency of an indexed term.
        * `fts5_probe_1177` — an empty FTS5 table declared with the
          *same* `porter unicode61` tokenizer, plus an `instance` vocab
          over it. Writing a token into it and reading the terms back
          out is how we ask FTS5 itself what a raw query token indexes
          as, rather than reimplementing its tokenizer in Python.

        That last point is the reason for the probe rather than reusing
        `aelfrice.bm25.tokenize_stemmed`. **The original reason is gone
        and the probe still earns its place — those are two different
        claims and the difference matters** (#1389). #1348 taught
        `tokenize_stemmed` to split on `_` and fold diacritics, so the
        gap that once justified this is closed; reading the docstring
        that preceded this one and concluding the probe is now redundant
        would be reasonable, and wrong.

        What still differs, re-derived 2026-08-06 by
        `benchmarks/bm25_fts5_divergence.py --store .git/aelfrice/memory.db`
        over 44,683 beliefs: **232 documents (0.52%)**. That script now
        prints the attribution itself rather than leaving it to be read
        off a residual dump, because two incompatible attributions of
        this same set shipped simultaneously (#1389) — this docstring
        carried one of them and it was the wrong one.

        Measured split of the residual, python-only side:

        - step-2 `-logi`  155 occurrences (68.3%), 15 distinct terms
        - step-2 `-bli`    49 occurrences (21.6%), 14 distinct terms
        - case stage       12 occurrences (5.3%), 1 term (U+00B5)
        - step-1b undoubling 11 occurrences (4.8%), 2 distinct terms

        So it is **step-2 that dominates at ~90%**: SQLite's Porter
        applies `logi -> log` and `bli -> bl`, snowballstemmer does not,
        and `methodologi`/`methodolog` alone is 53 of them. Step-1b
        consonant undoubling — SQLite taking any `*d and not (*L or *S
        or *Z)` where snowballstemmer restricts to an explicit nine-pair
        list, so `specced` indexes as `spec` here and `specc` there — is
        real but accounts for 4.8%, not the bulk. The case stage
        disagrees on **403 codepoints**
        (`benchmarks/bm25_fold_codepoint_sweep.py`) yet reaches only one
        term on this corpus. A query token landing in any of these
        classes resolves against the wrong vocabulary.

        The historical figures — 62.9% of tokens resolved against 99.7%
        for the native path — are a **measurement taken before #1348**,
        not a standing property, and are retained only to record why the
        probe was built. Do not quote them as current.

        The probe is not cheap: two TEMP virtual tables plus an INSERT
        and a vocab read per query token. Anyone costing it should price
        it against the 0.52%, not against the pre-#1348 gap. Unresolved
        tokens collapse to df 0 and masquerade as the rarest, which is
        exactly the failure #1158 records for the IDF-clip lane.
        """
        if self._fts5_probe_state is not None:
            return self._fts5_probe_state
        try:
            self._conn.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS temp.fts5_vocab_1177 "
                "USING fts5vocab('main', 'beliefs_fts', 'row')"
            )
            self._conn.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS temp.fts5_probe_1177 "
                "USING fts5(t, tokenize='porter unicode61')"
            )
            self._conn.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS temp.fts5_probe_terms_1177 "
                "USING fts5vocab('temp', 'fts5_probe_1177', 'instance')"
            )
        except sqlite3.DatabaseError:
            # An SQLite built without fts5vocab. The caller falls back to
            # a plain OR, which is slower but still fixes the cliff.
            self._fts5_probe_state = False
            return False
        self._fts5_probe_state = True
        return True

    def _fts5_rarest_tokens(
        self, tokens: list[str], keep: int,
    ) -> list[str] | None:
        """The `keep` rarest of `tokens`, ascending by `(document_frequency, token)`.

        Rarity is measured on the terms FTS5 derives from each token, but
        the returned values are the **original** tokens: re-emitting a
        stemmed term is not safe, because the porter stemmer is not
        idempotent — 416 of the 15,208 terms on a live store stem again
        to something else (`abus` -> `abu`), and those documents would
        silently stop matching.

        Repeated tokens are deduplicated before probing so duplicate words
        in a query cannot fill the `keep`-term cut, and ties on document
        frequency break lexicographically on `token` so the cut is
        independent of query word order (#2060).

        Tokens that index no terms at all are dropped: a term absent from
        the index matches nothing, so ORing it in is pure cost. Returns
        None when the probe is unavailable or nothing resolved, which
        tells the caller to fall back to a plain OR.
        """
        if not self._ensure_fts5_query_probe():
            return None
        unique_tokens = list(dict.fromkeys(tokens))
        try:
            self._conn.execute("DELETE FROM temp.fts5_probe_1177")
            self._conn.executemany(
                "INSERT INTO temp.fts5_probe_1177(rowid, t) VALUES (?, ?)",
                list(enumerate(unique_tokens)),
            )
            # One round trip: the instance vocab's `doc` is the rowid we
            # just assigned, so it maps each term back to its token.
            terms_for: dict[int, list[str]] = {}
            for row in self._conn.execute(
                "SELECT term, doc FROM temp.fts5_probe_terms_1177"
            ):
                terms_for.setdefault(int(row["doc"]), []).append(str(row["term"]))
            ranked: list[tuple[int, str]] = []
            for idx, token in enumerate(unique_tokens):
                freqs = [
                    int(r["doc"])
                    for term in terms_for.get(idx, ())
                    for r in self._conn.execute(
                        "SELECT doc FROM temp.fts5_vocab_1177 WHERE term = ?",
                        (term,),
                    )
                ]
                if not freqs:
                    continue
                # A multi-term token (`add_to_list`) is as rare as its
                # rarest part — that part is what will make it match.
                ranked.append((min(freqs), token))
        except sqlite3.DatabaseError:
            return None
        if not ranked:
            return None
        ranked.sort(key=lambda pair: (pair[0], pair[1]))
        return [token for _, token in ranked[:keep]]

    def _fts5_match_expression(
        self, query: str, *, keep: int = _FTS5_RAREST_TERMS,
    ) -> str:
        """Build the MATCH expression `search_beliefs` runs (#1177).

        Disjunctive over the `keep` rarest query tokens, so bm25 ranks
        partial matches instead of the engine filtering them out. This
        replaces the implicit AND, which required *every* token to be
        present and therefore went silent on exactly the multi-word
        natural-language queries the lane exists to serve: measured over
        503 distinct logged prompts against the live store, the
        conjunctive form returned nothing for 28.7% of user turns and
        100% of harness blocks.

        Trimming to the rarest tokens is what keeps the fix cheap. A full
        OR matches on the common terms too — 43.67 ms p50 on the user arm
        — while agreeing with the conjunctive lane's top-20 no better
        than the 3-token trim does (91.4% vs 91.3%, at 4.91 ms).

        "Rarest" is document frequency in *this* corpus, not a stopword
        list: on a memory store about retrieval, `retrieval` carries a
        df of 2,443 and `how` only 516, so `how` is kept and `retrieval`
        dropped. That reads wrong and measures right — the trim is a
        candidate-generation step feeding bm25, which then ranks on the
        full expression.

        Empty / whitespace-only input returns the empty string, matching
        `_escape_fts5_query`; callers treat that as "no match".
        """
        tokens = list(dict.fromkeys(t for t in query.split() if t))
        if not tokens:
            return ""
        if len(tokens) <= keep:
            return " OR ".join(_quote_fts5_token(t) for t in tokens)
        rarest = self._fts5_rarest_tokens(tokens, keep)
        if rarest is None:
            return _escape_fts5_query_disjunctive(query)
        return " OR ".join(_quote_fts5_token(t) for t in rarest)

    def search_beliefs(
        self, query: str, limit: int = 20, *, origin_tiebreak: bool = False,
    ) -> list[Belief]:
        """FTS5 keyword search over belief content. Ranked by bm25.

        User input is escaped before being passed to FTS5: each
        whitespace-separated token is wrapped in double quotes (with
        embedded `"` doubled per FTS5 syntax). This protects against FTS5
        special characters (., -, /, parens, quotes, AND/OR/NEAR
        keywords) raising OperationalError on what looks like an
        ordinary user query.

        The quoted tokens are **OR-joined over the rarest few** rather
        than AND-joined over all of them (#1177) — see
        `_fts5_match_expression` for why and at what measured cost. A
        caller that needs every token present wants
        `_escape_fts5_query`, not this method.

        Empty / whitespace-only queries return [] without hitting FTS5
        (which would raise on an empty MATCH expression).

        `origin_tiebreak` (#1089 axis 2, default off): when True, a bm25
        tie is broken by origin priority (curated `user_validated` over
        conversational `user_transcript`) then id. When False the tie is
        broken by id alone. Both orders are total, so the truncated
        result is reproducible either way (#1370 §5).
        """
        escaped = self._fts5_match_expression(query)
        if not escaped:
            return []
        order_by = (
            _ORDER_BY_BM25_ORIGIN if origin_tiebreak else _ORDER_BY_BM25
        )
        extra = _ORIGIN_PRIORITY_PARAMS if origin_tiebreak else ()
        cur = self._conn.execute(
            "SELECT b.*, "  # noqa: S608 -- order_by is selected from compile-time constants
            "(SELECT COUNT(*) FROM belief_corroborations bc "
            "WHERE bc.belief_id = b.id) AS corroboration_count "
            "FROM beliefs b JOIN beliefs_fts f ON f.id = b.id "
            "WHERE beliefs_fts MATCH ? AND b.valid_to IS NULL "
            + order_by + " LIMIT ?",
            (escaped, *extra, limit),
        )
        return [_row_to_belief(r) for r in cur.fetchall()]

    def search_beliefs_scored(
        self, query: str, limit: int = 20, *, origin_tiebreak: bool = False,
    ) -> list[tuple[Belief, float]]:
        """FTS5 keyword search returning `(belief, bm25_score)` pairs.

        Sibling of `search_beliefs`. Same MATCH construction — including
        the #1177 rarest-token disjunction — same ordering
        (ascending by `bm25(beliefs_fts)`, which SQLite returns as a
        non-positive number — smaller = more relevant, then `b.id` to
        make the truncation total). The raw FTS5
        BM25 score is exposed for callers that need to compose it with
        other signals (e.g. v1.3 partial Bayesian-weighted ranking,
        which combines `log(-bm25)` with `log(posterior_mean)` log-
        additively).

        `origin_tiebreak` (#1089 axis 2, default off): same bm25→origin
        priority→id ordering as `search_beliefs`. Only reorders the
        candidate set within a bm25 tie; the returned bm25 score is
        unchanged, so a caller that re-sorts by a composite score is
        unaffected.

        Empty / whitespace-only queries return [] without hitting
        FTS5.
        """
        escaped = self._fts5_match_expression(query)
        if not escaped:
            return []
        order_by = (
            _ORDER_BY_BM25_ORIGIN if origin_tiebreak else _ORDER_BY_BM25
        )
        extra = _ORIGIN_PRIORITY_PARAMS if origin_tiebreak else ()
        cur = self._conn.execute(
            "SELECT b.*, bm25(beliefs_fts) AS bm25_score, "  # noqa: S608 -- order_by is selected from compile-time constants
            "(SELECT COUNT(*) FROM belief_corroborations bc "
            "WHERE bc.belief_id = b.id) AS corroboration_count "
            "FROM beliefs b JOIN beliefs_fts f ON f.id = b.id "
            "WHERE beliefs_fts MATCH ? AND b.valid_to IS NULL "
            + order_by + " LIMIT ?",
            (escaped, *extra, limit),
        )
        rows = cur.fetchall()
        out: list[tuple[Belief, float]] = []
        for r in rows:
            score_obj = r["bm25_score"]
            score = float(score_obj) if score_obj is not None else 0.0
            out.append((_row_to_belief(r), score))
        return out

    def score_beliefs_fts5_for_ids(
        self, query: str, belief_ids: Sequence[str],
    ) -> dict[str, float]:
        """Return `{belief_id: bm25_score}` over the full disjunctive query (#1890).

        Unlike `search_beliefs_scored`, which trims the MATCH expression to the
        rarest `_FTS5_RAREST_TERMS` tokens, this probes every unique query token
        restricted to `belief_ids`. Used by the context rebuilder's floor so
        L1 keyword hits on common terms receive the same FTS5 BM25 score as
        1-token queries instead of falling back to `None -> 1.0`. Off-FTS5
        candidates remain absent from the returned dict.
        """
        unique_ids = list(dict.fromkeys(bid for bid in belief_ids if bid))
        if not unique_ids:
            return {}
        tokens = list(dict.fromkeys(t for t in query.split() if t))
        if not tokens:
            return {}
        escaped = " OR ".join(_quote_fts5_token(t) for t in tokens)
        out: dict[str, float] = {}
        chunk_size = 500
        for start in range(0, len(unique_ids), chunk_size):
            chunk = unique_ids[start : start + chunk_size]
            placeholders = ",".join("?" for _ in chunk)
            cur = self._conn.execute(
                "SELECT b.id, bm25(beliefs_fts) AS bm25_score "  # noqa: S608 -- placeholders are '?' repeats for chunked ids
                "FROM beliefs b JOIN beliefs_fts f ON f.id = b.id "
                f"WHERE beliefs_fts MATCH ? AND b.id IN ({placeholders}) "
                "AND b.valid_to IS NULL",
                (escaped, *chunk),
            )
            for r in cur.fetchall():
                score_obj = r["bm25_score"]
                out[str(r["id"])] = (
                    float(score_obj) if score_obj is not None else 0.0
                )
        return out

    # --- #1176 exploration slots -----------------------------------------

    def _exploration_project_context_sql(
        self, project_context: str | None = None
    ) -> tuple[str, tuple[object, ...]]:
        """SQL filter and bind params restricting project-scope rows."""
        ctx = (
            os.environ.get("AELFRICE_PROJECT_CONTEXT", "")
            if project_context is None
            else project_context
        ).strip()
        if not ctx:
            return "", ()
        return (
            "  AND (b.scope != ? OR b.project_context IN ('', ?))",
            (BELIEF_SCOPE_PROJECT, ctx),
        )

    def exploration_pool(
        self,
        query: str,
        *,
        limit: int = 200,
        project_context: str | None = None,
    ) -> list[str]:
        """Belief ids the ranker has never surfaced, restricted to `query`.

        The pool the exploration slot draws from: active, unlocked beliefs
        with **no `feedback_history` row and no `injection_events` row** —
        beliefs that have never been shown and therefore can never have
        earned or lost evidence. On the live store that is 37,489 of 44,586
        active beliefs (84.1%), and only 1,352 (3.0%) have ever been
        injected at all, so the loop this breaks is most of the corpus.

        Locks are excluded because L0 is injected unconditionally and never
        displaced; a lock is by definition not an unexplored belief.

        The pool is **restricted to FTS5 matches** rather than being the
        whole unexplored set. An exploration slot costs a ranked belief its
        place, so the belief that replaces it has to be plausibly on topic —
        otherwise the mechanism trades a relevant result for noise and the
        consuming agent learns to ignore the slot.

        Ordering is `bm25` then `id` and the truncation is deliberate: with
        `LIMIT` and no `ORDER BY`, *which* subset survives would be a
        function of SQLite's query plan, so the pool — and therefore the
        draw — could change under a version upgrade with no code change.
        Ranking the truncation by relevance also means a smaller `limit`
        narrows toward the most on-topic unexplored beliefs rather than an
        arbitrary slice.

        Empty / whitespace-only queries return `[]` without touching FTS5.
        """
        escaped = self._fts5_match_expression(query)
        if not escaped:
            return []
        ctx_sql, ctx_params = self._exploration_project_context_sql(
            project_context
        )
        cur = self._conn.execute(
            "SELECT b.id FROM beliefs b JOIN beliefs_fts f ON f.id = b.id "  # noqa: S608 -- _EXPLORATION_UNSEEN_WHERE and ctx_sql are fixed parameterized predicates
            "WHERE beliefs_fts MATCH ? "
            f"  AND {_EXPLORATION_UNSEEN_WHERE} "
            f"{ctx_sql} "
            "ORDER BY bm25(beliefs_fts), b.id LIMIT ?",
            (escaped, *ctx_params, limit),
        )
        return [str(r["id"]) for r in cur.fetchall()]

    def unseen_exploration_pool(
        self,
        *,
        limit: int | None = None,
        project_context: str | None = None,
    ) -> list[str]:
        """Active, unlocked belief ids never shown or given feedback (#2042).

        Unrestricted fallback for `exploration_pool(query)` when no FTS5
        match remains in the unseen set, so an unrelated unseen memory can
        be tried uniformly across the whole store after confidence moves.
        """
        ctx_sql, ctx_params = self._exploration_project_context_sql(
            project_context
        )
        sql = (
            "SELECT b.id FROM beliefs b "  # noqa: S608 -- _EXPLORATION_UNSEEN_WHERE and ctx_sql are fixed parameterized predicates
            f"WHERE {_EXPLORATION_UNSEEN_WHERE} "
            f"{ctx_sql} "
            "ORDER BY b.id ASC"
        )
        if limit is not None:
            cur = self._conn.execute(f"{sql} LIMIT ?", (*ctx_params, limit))
        else:
            cur = self._conn.execute(sql, ctx_params)
        return [str(r["id"]) for r in cur.fetchall()]

    def has_confidence_moved(self) -> bool:
        """Return True once any belief's posterior has moved on evidence (#2042).

        Reads the `SCHEMA_META_CONFIDENCE_MOVED` marker written by
        `bump_posterior`, with a read-only fallback to `feedback_history`
        for stores whose feedback landed before that marker existed
        (excluding exposure and lifecycle-audit rows, and unlocked beliefs
        only so a lock-floor no-op does not count). Once True, cached on
        the store instance so repeated checks in one process do not rescan.
        """
        if self._confidence_moved_cache:
            return True
        if self.get_schema_meta(SCHEMA_META_CONFIDENCE_MOVED) == "1":
            self._confidence_moved_cache = True
            return True
        ignored_json = json.dumps(sorted(_NON_POSTERIOR_FEEDBACK_SOURCES))
        row = self._conn.execute(
            "SELECT 1 FROM feedback_history fh "
            "JOIN beliefs b ON b.id = fh.belief_id "
            "WHERE fh.valence != 0.0 "
            "  AND b.lock_level != 'user' "
            "  AND fh.source NOT IN ("
            "    SELECT je.value FROM json_each(?) je) "
            "LIMIT 1",
            (ignored_json,),
        ).fetchone()
        if row is not None:
            self._confidence_moved_cache = True
            return True
        return False

    def next_exploration_fire_idx(self) -> int:
        """Claim the next global exploration fire index (#1294).

        Returns a 1-based, strictly increasing counter that spans
        sessions and processes. `should_explore` tests
        `fire_idx % cadence == 0`, so 1-based means the first fire lands
        on turn `cadence` rather than on the very first turn the lane is
        ever consulted.

        Replaces `session_ring.read_ring_state(...)["next_fire_idx"]`,
        which is **per-session** — the ring file holds exactly one
        session and `read_ring_state` returns `{}` on a session-id
        mismatch, so the counter restarted constantly and never reached
        a firing multiple. `exploration_cadence` now means one turn in
        *n* rather than one turn in *n of a session*.

        **Regime break for `exploration_events`.** `derive_seed` is
        unchanged in form — still blake2b over
        `(scope_id, fire_idx, query)` — but `fire_idx` is drawn from a
        different sequence, so a row written before this change and a
        row written after are not comparable and must not be pooled,
        the same way #1016-B partitions the injection-pack series.
        Rows are self-describing: pre-change indices restart from low
        values repeatedly, post-change ones never decrease.

        **Never re-issues an index the ledger already carries (#1308).**
        The claim is clamped to the ledger's high-water mark on *every*
        call, not only on the corrupt-value branch. Conditioning the
        clamp on "the stored value looks unusable" is what fails: the
        most likely hand-edit is a smaller *positive* value, which parses
        fine and is not negative, so a `5` in front of ledger rows at
        20/40/60 would sail through the guard and re-issue 6..60. Only
        the unconditional form makes `derive_seed`'s
        `(scope_id, fire_idx, query)` triple unique per draw, which is
        the property the ledger is read back through.

        The clamp costs one `MAX` on `idx_exploration_events_fire`, a
        single index seek, and this method is called at most once per
        `UserPromptSubmit` turn and only *after* the default-off enabled
        check (`hook._substitute_exploration_slots`), so it is not on any
        hot path worth conditioning against.

        The high-water read **pools both regimes**, because the schema
        offers no way to tell them apart: `exploration_events` has no
        regime column, and the absent-key-reads-as-0 design (see
        `SCHEMA_META_EXPLORATION_FIRE_IDX`) means the store records no
        timestamp for when it crossed over, so `created_at` cannot
        partition the rows either. Pooling is nonetheless the safe
        direction here: the value is used only as a *floor*, so a
        pre-change row can push the counter up but can never hand back an
        index below one already written. The cost is a bounded one-time
        skip on a store that carries pre-change rows — a gap, which the
        modulus test in `should_explore` and the self-contained ledger
        rows both tolerate. Do **not** read this `MAX` as a measurement
        of the post-change series; that is the pooling #1016-B forbids.

        Atomic across sister sessions sharing one store: the
        read-then-write runs under `BEGIN IMMEDIATE`, so two concurrent
        writers cannot be handed the same index — without it both would
        read the same value and write the same successor, and the ledger
        would carry two rows claiming to be the same draw.
        """
        with self.transaction(immediate=True):
            row = self._conn.execute(
                "SELECT value FROM schema_meta WHERE key = ?",
                (SCHEMA_META_EXPLORATION_FIRE_IDX,),
            ).fetchone()
            try:
                current = int(row["value"]) if row is not None else 0
            except (TypeError, ValueError):
                # A hand-edited or corrupt value must not wedge the lane
                # forever; fall through to the clamp rather than raise on
                # a path whose caller is fail-soft anyway. Restarting at
                # 0 was the #1308 defect: the clamp below is what keeps
                # the restart from re-issuing indices.
                current = 0
            # Unconditional, not corrupt-branch-only: a hand-edit to a
            # smaller *positive* value parses cleanly, so any "does this
            # look broken?" trigger misses the likeliest case. Pools both
            # `exploration_events` regimes because the schema cannot
            # separate them; safe because this is only ever a floor. See
            # the docstring.
            high = self._conn.execute(
                "SELECT MAX(fire_idx) AS m FROM exploration_events"
            ).fetchone()
            if high is not None and high["m"] is not None:
                current = max(current, int(high["m"]))
            nxt = current + 1
            self._conn.execute(
                "INSERT OR REPLACE INTO schema_meta (key, value) VALUES (?, ?)",
                (SCHEMA_META_EXPLORATION_FIRE_IDX, str(nxt)),
            )
        return nxt

    def record_exploration(
        self,
        *,
        fire_idx: int,
        seed: int,
        query: str,
        candidate_ids: Sequence[str],
        drawn_ids: Sequence[str],
        displaced_ids: Sequence[str],
        now: str | None = None,
    ) -> int:
        """Append one exploration-slot record. Returns the new row id.

        This is what converts a seeded draw into an auditable one: the seed
        and the full candidate list are both stored, so replay reproduces
        the draw from the row instead of re-deriving `fire_idx` from the
        environment.

        `seed` is written as zero-padded hex because SQLite's INTEGER is
        signed 64-bit and a seed at or above 2**63 would be stored as a
        negative number — reading it back and re-running the draw would then
        silently produce a different result.

        Id lists are stored as JSON arrays in the order given. Draw order is
        the point for `drawn_ids` (it says which slot each belief filled),
        so this deliberately does not sort them.

        The ids carry no foreign key and rows are deliberately
        **orphan-tolerant**: a belief retired or deleted after the fire
        leaves its id in this row, because the row records a decision
        that was made while the belief was live. Do not add an orphan GC
        for this table — `doctor.gc_orphan_feedback` (#223) is the
        precedent for `feedback_history` and must not be extended here.

        Takes the **query**, not a digest of it, and hashes here. The
        column exists so the prompt text does not gain a second home in
        the store, and that is a privacy property, so it is enforced by
        the signature rather than by the caller remembering. A
        `query_hash: str` parameter would accept the raw prompt and
        every test would still pass. Use `hash_query` to recompute the
        digest when reading a row back.
        """
        ts = now if now is not None else datetime.now(timezone.utc).isoformat()
        cur = self._conn.execute(
            "INSERT INTO exploration_events "
            "(fire_idx, seed, query_hash, candidate_ids, drawn_ids, "
            " displaced_ids, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                fire_idx,
                f"{seed:016x}",
                hash_query(query),
                json.dumps(list(candidate_ids)),
                json.dumps(list(drawn_ids)),
                json.dumps(list(displaced_ids)),
                ts,
            ),
        )
        self._conn.commit()
        return int(cur.lastrowid or 0)

    # --- #655 read-only federation ---------------------------------------
    #
    # Peer DBs (other aelfrice scopes referenced from this project's
    # `knowledge_deps.json`) are opened lazily on first use as fresh
    # read-only `sqlite3.Connection` handles. The local DB stays the
    # sole writer; the peer handles only serve `SELECT`s for the
    # retrieval-time UNION overlay and foreign-ID ownership lookups.
    #
    # No ATTACH is used because Python's `sqlite3.connect()` defaults
    # to URI mode off, so an ATTACH-with-URI cannot reliably open the
    # peer read-only on the main connection. A fresh URI connection
    # per peer is cleaner and isolates failures.

    def _load_peer_deps_if_needed(self) -> None:
        """Load `knowledge_deps.json` on first peer-related access. Idempotent."""
        if self._peer_deps_loaded:
            return
        # Local import — federation is a leaf module that imports nothing
        # from store, but importing it at module top would still pull
        # `subprocess` + `json` into every store consumer. Cheaper to
        # pay the import only when peers are actually consulted.
        from aelfrice import federation

        try:
            self._peer_deps = federation.load_peer_deps()
        except ValueError:
            # Malformed knowledge_deps.json: treat as no peers for the
            # store's perspective. Callers that care about config errors
            # (the CLI / `aelf health`) call `federation.load_peer_deps`
            # directly to surface the parse failure.
            self._peer_deps = []
        self._peer_deps_loaded = True

    def peer_deps(self) -> list:
        """Return the cached list of `federation.PeerDep` entries (may be empty)."""
        self._load_peer_deps_if_needed()
        return list(self._peer_deps)

    def _peer_conn(self, name: str) -> sqlite3.Connection | None:
        """Return a cached read-only `sqlite3.Connection` for peer `name`.

        Returns None when the peer is not configured, marked unreachable
        (file missing at load time), or fails to open. Open failures are
        swallowed silently — federation is opportunistic — but the peer
        is marked unreachable so subsequent calls don't retry.
        """
        from aelfrice import federation

        self._load_peer_deps_if_needed()
        if name in self._peer_handles:
            return self._peer_handles[name]
        for i, dep in enumerate(self._peer_deps):
            if dep.name != name:
                continue
            if not dep.reachable:
                return None
            try:
                conn = federation.open_peer_connection(dep.path)
            except sqlite3.Error:
                # Demote to unreachable so we don't retry every query.
                self._peer_deps[i] = federation.PeerDep(
                    name=dep.name, path=dep.path, reachable=False
                )
                return None
            self._peer_handles[name] = conn
            return conn
        return None

    def find_foreign_owner(self, belief_id: str) -> str | None:
        """Return the peer scope name that owns `belief_id`, or None.

        None means the belief is local (or absent everywhere). Used by
        mutation entry points to detect cross-scope write attempts and
        by `aelf health` to annotate retrieval results.
        """
        # Local owner short-circuit: most reads hit local rows.
        local = self._conn.execute(
            "SELECT 1 FROM beliefs WHERE id = ? LIMIT 1", (belief_id,)
        ).fetchone()
        if local is not None:
            return None
        self._load_peer_deps_if_needed()
        for dep in self._peer_deps:
            conn = self._peer_conn(dep.name)
            if conn is None:
                continue
            try:
                row = conn.execute(
                    "SELECT 1 FROM beliefs WHERE id = ? LIMIT 1", (belief_id,)
                ).fetchone()
            except sqlite3.OperationalError:
                # Peer DB without a `beliefs` table (or schema drift):
                # treat as not-owner, continue.
                continue
            if row is not None:
                return dep.name
        return None

    def assert_local_ownership(self, belief_id: str) -> None:
        """Raise `ForeignBeliefError` when `belief_id` is owned by a peer.

        Mutation entry points (`apply_feedback`, `lock`, `delete`,
        `unlock`, `promote`, `confirm`) call this at the start to honour
        the #661 read-only federation contract: foreign rows are
        retrieval-time display only and must not be mutated through the
        local DB.

        No-op when `belief_id` is local or absent (caller's existing
        "not found" path handles absence — federation does not invent
        new error semantics there).
        """
        from aelfrice.federation import ForeignBeliefError

        owner = self.find_foreign_owner(belief_id)
        if owner is not None:
            raise ForeignBeliefError(belief_id=belief_id, owning_scope=owner)

    def search_peer_beliefs(
        self, query: str, limit: int = 20,
    ) -> list[tuple[Belief, str, float]]:
        """FTS5 search across every reachable peer DB.

        Returns `(belief, peer_name, bm25_score)` triples merged from
        all peer query results and sorted ascending by `bm25_score`
        (smaller = more relevant, matching `search_beliefs_scored`).
        Empty query, no peers, or peers without a compatible
        `beliefs_fts` table all yield `[]`.

        Belief rows are reconstructed via `_row_to_belief` so callers
        get the same `Belief` shape as local search. Score values are
        peer-local — no cross-peer normalisation; the merge is a simple
        union sort.

        The MATCH expression is built once, from the **local** corpus's
        document frequencies (#1177), and sent to every peer. Which of
        the user's tokens are rare is a property of the query far more
        than of whichever peer is answering, and building a probe per
        peer would mean opening and scanning each peer's vocabulary on
        every federated search.

        Scope filter (v3.0 #688): only peer rows with ``scope='global'``
        or ``scope`` matching a shared-group name that this DB also
        declares as a dep (dep name starts with ``'shared:'``) are
        returned. ``scope='project'`` rows stay local to their owning
        DB and are never surfaced to peers.
        """
        escaped = self._fts5_match_expression(query)
        if not escaped:
            return []
        self._load_peer_deps_if_needed()
        # Collect shared-group names from this DB's own deps so we can
        # build the scope IN-clause for peer queries. 'global' is always
        # included; 'shared:X' dep names are added as-is.
        shared_names: list[str] = [
            dep.name for dep in self._peer_deps
            if dep.name.startswith("shared:")
        ]
        visible_scopes_json = json.dumps(["global"] + shared_names)

        merged: list[tuple[Belief, str, float]] = []
        for dep in self._peer_deps:
            conn = self._peer_conn(dep.name)
            if conn is None:
                continue
            try:
                cur = conn.execute(
                    """
                    SELECT b.*,
                           bm25(beliefs_fts) AS bm25_score,
                           (SELECT COUNT(*) FROM belief_corroborations bc
                            WHERE bc.belief_id = b.id) AS corroboration_count
                    FROM beliefs b
                    JOIN beliefs_fts f ON f.id = b.id
                    WHERE beliefs_fts MATCH ?
                      AND b.valid_to IS NULL
                      AND b.scope IN (SELECT je.value FROM json_each(?) je)
                    ORDER BY bm25(beliefs_fts)
                    LIMIT ?
                    """,
                    (escaped, visible_scopes_json, limit),
                )
                rows = cur.fetchall()
            except sqlite3.OperationalError:
                # Peer schema doesn't match (no `beliefs_fts`, no `scope`
                # column, or other schema drift): skip silently. Federation
                # must tolerate older or non-aelfrice SQLite files at the
                # configured paths without crashing the host query.
                continue
            for r in rows:
                score_obj = r["bm25_score"]
                score = float(score_obj) if score_obj is not None else 0.0
                merged.append((_row_to_belief(r), dep.name, score))
        merged.sort(key=lambda t: t[2])
        return merged[:limit]

    def peer_health(self) -> list[dict]:
        """Snapshot of configured peers for `aelf health` output.

        Returns a list of dicts shaped `{"name", "path", "reachable",
        "scope_id"}`. `scope_id` is the peer DB's persisted
        `local_scope_id` (read from `schema_meta` on the peer) when
        reachable; None otherwise. Read-only — never opens a write
        handle.
        """
        self._load_peer_deps_if_needed()
        out: list[dict] = []
        for dep in self._peer_deps:
            scope_id: str | None = None
            if dep.reachable:
                conn = self._peer_conn(dep.name)
                if conn is not None:
                    try:
                        row = conn.execute(
                            "SELECT value FROM schema_meta WHERE key = ?",
                            (SCHEMA_META_LOCAL_SCOPE_ID,),
                        ).fetchone()
                        if row is not None:
                            scope_id = str(row["value"])
                    except sqlite3.OperationalError:
                        scope_id = None
            out.append(
                {
                    "name": dep.name,
                    "path": str(dep.path),
                    "reachable": dep.reachable,
                    "scope_id": scope_id,
                }
            )
        return out

    # --- Retrieval recency -----------------------------------------------

    def stamp_retrieved(
        self,
        belief_ids: Iterable[str],
        ts: str | None = None,
    ) -> int:
        """Mark beliefs as retrieved at `ts` (defaults to UTC now).

        Single batched UPDATE; ids not present in the table are silently
        skipped (UPDATE matches zero rows). Returns the number of rows
        actually updated. Empty input is a no-op returning 0.

        This is the belief-side mirror of feedback_history writes for
        retrieval-driven feedback. The retrieval-audit-loop spec
        (v1.0.1 #127) requires both: feedback_history records the event,
        last_retrieved_at gives downstream consumers (decay moderation,
        recency-aware ranking, telemetry) an O(1) read.
        """
        ids = [bid for bid in belief_ids if bid]
        if not ids:
            return 0
        if ts is None:
            ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        cur = self._conn.execute(
            "UPDATE beliefs SET last_retrieved_at = ? "
            "WHERE id IN (SELECT je.value FROM json_each(?) je)",
            (ts, json.dumps(ids)),
        )
        self._commit()
        return cur.rowcount or 0

    # --- Feedback history ------------------------------------------------

    def insert_feedback_event(
        self,
        belief_id: str,
        valence: float,
        source: str,
        created_at: str,
    ) -> int:
        """Append one row to feedback_history; return its rowid.

        Called by apply_feedback() for every successful Bayesian update.
        """
        cur = self._conn.execute(
            """
            INSERT INTO feedback_history (belief_id, valence, source, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (belief_id, valence, source, created_at),
        )
        self._commit()
        rowid = cur.lastrowid
        if rowid is None:
            raise RuntimeError("feedback_history insert returned no rowid")
        return rowid

    def list_feedback_events(
        self,
        belief_id: str | None = None,
        limit: int = 100,
    ) -> list[FeedbackEvent]:
        """Recent feedback events, ordered by id DESC. Filter by belief if given."""
        if belief_id is None:
            cur = self._conn.execute(
                "SELECT * FROM feedback_history ORDER BY id DESC LIMIT ?",
                (limit,),
            )
        else:
            cur = self._conn.execute(
                """
                SELECT * FROM feedback_history
                WHERE belief_id = ?
                ORDER BY id DESC LIMIT ?
                """,
                (belief_id, limit),
            )
        return [_row_to_feedback(r) for r in cur.fetchall()]

    def count_feedback_events(self, belief_id: str | None = None) -> int:
        """Count rows; total or per-belief."""
        if belief_id is None:
            cur = self._conn.execute("SELECT COUNT(*) AS n FROM feedback_history")
        else:
            cur = self._conn.execute(
                "SELECT COUNT(*) AS n FROM feedback_history WHERE belief_id = ?",
                (belief_id,),
            )
        row = cur.fetchone()
        if row is None:
            return 0
        return int(row["n"])

    def has_feedback_with_source(self, belief_id: str, source: str) -> bool:
        """Return True when ``feedback_history`` holds ``(belief_id, source)``."""
        row = self._conn.execute(
            "SELECT 1 FROM feedback_history "
            "WHERE belief_id = ? AND source = ? LIMIT 1",
            (belief_id, source),
        ).fetchone()
        return row is not None

    def count_orphan_feedback_events(self) -> int:
        """Count `feedback_history` rows whose belief_id no longer
        exists in `beliefs` (issue #223).

        Pre-#283 re-ingest could create a fresh belief_id for the same
        content_hash and let the old row be deleted while leaving its
        feedback_history rows behind. The UNIQUE content_hash
        constraint and `insert_or_corroborate` plug the source going
        forward; this counter surfaces the residue still in user DBs.
        """
        cur = self._conn.execute(
            """
            SELECT COUNT(*) AS n
            FROM feedback_history fh
            LEFT JOIN beliefs b ON fh.belief_id = b.id
            WHERE b.id IS NULL
            """
        )
        row = cur.fetchone()
        if row is None:
            return 0
        return int(row["n"])

    def delete_orphan_feedback_events(self) -> int:
        """Delete `feedback_history` rows whose belief_id no longer
        resolves in `beliefs`. Returns the number deleted. Issue #223.

        Destructive — caller is responsible for confirmation. The audit
        trail for the deleted rows is unrecoverable: the original
        belief content is already gone and feedback_history stores
        only `belief_id`, not `content_hash`.
        """
        cur = self._conn.execute(
            """
            DELETE FROM feedback_history
            WHERE belief_id IN (
                SELECT fh.belief_id
                FROM feedback_history fh
                LEFT JOIN beliefs b ON fh.belief_id = b.id
                WHERE b.id IS NULL
            )
            """
        )
        self._commit()
        return cur.rowcount if cur.rowcount is not None else 0

    # --- Belief corroborations (v1.5+, #190) -----------------------------

    def insert_or_corroborate(
        self,
        b: Belief,
        *,
        source_type: str,
        session_id: str | None = None,
        source_path_hash: str | None = None,
        ts: str | None = None,
        speaker: str | None = None,
    ) -> tuple[str, bool]:
        """Insert belief or corroborate existing one with same content_hash.

        Returns (belief_id, was_inserted). On a content_hash hit the
        existing belief row is unchanged and record_corroboration is
        called to record the re-assertion signal. On a miss insert_belief
        is called and (b.id, True) is returned.

        `source_type` must be in CORROBORATION_SOURCE_TYPES; ValueError
        is raised immediately on an unknown value so the caller's test
        suite catches misconfigured mappings early.

        **File re-reads (#1615).** A hit from a source in
        `CORROBORATION_SOURCES_NON_ASSERTING` (filesystem ingest) records
        no corroboration row. A scan re-reads files that already exist on
        every run, so a row per read counted re-reading as re-assertion.
        New content is still inserted.

        **A commit re-reading itself (#1698).** A commit-ingest hit on a
        belief that the same commit session created records no row. The
        commit hook no longer writes, so a hit with this source comes only
        from replaying `git` rows an earlier release stored. Then, an
        amend, a retry after a crash, or a second hook fire on the same
        commit re-read that commit's own text, which is not independent
        evidence. A different commit's session still corroborates.

        **Re-assertion of retired content (#1215).** The content-hash
        lookup opts into retired rows because `content_hash` is UNIQUE
        (#219) — a tombstone still owns its hash, so an insert that could
        not see it would trip the constraint. That makes what happens
        next a policy question, and before #1215 the answer was the worst
        one available: the re-assertion was swallowed, a corroboration
        row was written against the tombstone, and nothing became
        visible. `aelf lock` on a retired statement printed success while
        `aelf locked` stayed empty.

        The ratified policy is tiered by who is asserting:

        - **A person** (`CORROBORATION_SOURCES_USER_EXPLICIT` — `aelf
          lock`, `aelf remember`) **revives** the
          belief. Re-typing a sentence is a deliberate act, and it comes
          back at the posterior it was retired at, with an audit row
          naming the revival.
        - **Background capture** (transcript, commit, filesystem, wonder,
          claude-memory mirror, migration) leaves the tombstone retired
          and records nothing. An agent re-observing text it already saw
          must not undo the user's curation.

        The skip path still returns ``(existing.id, False)``: the content
        genuinely did resolve to that row, and the ingest-log stamp
        should say so. The caller learns nothing was inserted, which is
        true either way.

        `ts` (#1373, #1157 §7) is passed straight through to
        `record_corroboration` and to the revival audit row, so a caller
        that already holds the event's timestamp (the derivation worker
        holds `inp.ts`) stamps every row of the group with it instead of
        letting each write resolve its own clock. Omitted, each write
        reads the wall clock as before.
        """
        # Validate source_type up-front so the error surfaces at the
        # call site, not inside record_corroboration after the lookup.
        if source_type not in CORROBORATION_SOURCE_TYPES:
            raise ValueError(
                f"Unknown source_type {source_type!r}. "
                f"Must be one of {sorted(CORROBORATION_SOURCE_TYPES)}"
            )
        existing = self.get_belief_by_content_hash(
            b.content_hash, include_retired=True
        )
        was_revived = False
        if existing is not None and existing.valid_to is not None:
            # #1215: re-assertion of retired content. Only a person
            # revives it; background capture leaves it retired and
            # writes nothing, so no tombstone accrues evidence.
            if source_type not in CORROBORATION_SOURCES_USER_EXPLICIT:
                return (existing.id, False)
            self.restore_belief(existing.id)
            was_revived = True
            self.insert_feedback_event(
                belief_id=existing.id,
                valence=0.0,
                source=FEEDBACK_SOURCE_REASSERT_REVIVE,
                created_at=(
                    ts if ts is not None
                    else datetime.now(timezone.utc).isoformat()
                ),
            )
        if existing is not None:
            # #1615: re-reading a file is not a re-assertion.
            if source_type in CORROBORATION_SOURCES_NON_ASSERTING:
                return (existing.id, False)
            if _is_commit_self_reread(existing, source_type, session_id):
                return (existing.id, False)
            self.record_corroboration(
                existing.id,
                source_type=source_type,
                session_id=session_id,
                source_path_hash=source_path_hash,
                ts=ts,
                speaker=speaker,
            )
            if not was_revived:
                self.apply_restatement_boost(
                    existing,
                    source_type=source_type,
                    session_id=session_id,
                    speaker=speaker,
                    ts=ts,
                )
            return (existing.id, False)
        # Race / migration guard (#264): same id may already exist under
        # a different content_hash — e.g. legacy migration backfilled
        # the row with a precomputed hash, or a sibling session inserted
        # between the get_belief_by_content_hash check above and our
        # INSERT. Treat as corroboration of the id-collision row so the
        # derivation worker never trips a UNIQUE constraint on id.
        # include_retired (#1210): a tombstone still owns its primary key,
        # so the collision this guard exists to prevent is not conditional
        # on the row being active. Taking the default here would let the
        # INSERT below trip a UNIQUE constraint on a retired id.
        existing_by_id = self.get_belief(b.id, include_retired=True)
        if existing_by_id is not None:
            if source_type in CORROBORATION_SOURCES_NON_ASSERTING:
                return (existing_by_id.id, False)
            if _is_commit_self_reread(existing_by_id, source_type, session_id):
                return (existing_by_id.id, False)
            self.record_corroboration(
                existing_by_id.id,
                source_type=source_type,
                session_id=session_id,
                source_path_hash=source_path_hash,
                ts=ts,
                speaker=speaker,
            )
            if existing_by_id.valid_to is None:
                self.apply_restatement_boost(
                    existing_by_id,
                    source_type=source_type,
                    session_id=session_id,
                    speaker=speaker,
                    ts=ts,
                )
            return (existing_by_id.id, False)
        self.insert_belief(b)
        return (b.id, True)

    def apply_restatement_boost(
        self,
        belief: Belief,
        *,
        source_type: str,
        session_id: str | None,
        speaker: str | None,
        ts: str | None = None,
        start: Path | None = None,
        env: Mapping[str, str] | None = None,
    ) -> tuple[int, float, float, float, float, str] | None:
        """Apply opt-in once-per-new-session restatement confidence boost.

        Returns ``(event_id, prior_alpha, prior_beta, new_alpha, new_beta, source)``
        when a boost lands, or ``None`` when disabled, ineligible, foreign, or
        already credited for ``(belief.id, session_id)``. Runs directly on the
        store so ``store.py`` never imports ``feedback.py`` (#1631).
        """
        if belief.valid_to is not None or belief.lock_level == LOCK_USER:
            return None
        if not session_id or not session_id.strip():
            return None
        if belief.session_id is not None and session_id == belief.session_id:
            return None
        is_user_restatement = (
            source_type in CORROBORATION_SOURCES_USER_EXPLICIT
            or (
                source_type == CORROBORATION_SOURCE_TRANSCRIPT_INGEST
                and speaker == CORROBORATION_SPEAKER_USER
            )
        )
        if not is_user_restatement:
            return None
        if not is_restatement_boost_enabled(start=start, env=env):
            return None
        try:
            self.assert_local_ownership(belief.id)
        except ValueError:
            return None
        boost_source = f"{RESTATEMENT_SOURCE_PREFIX}{session_id}"
        if self.has_feedback_with_source(belief.id, boost_source):
            return None
        timestamp = (
            ts
            if ts is not None
            else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        )
        with self.transaction(immediate=True):
            if self.has_feedback_with_source(belief.id, boost_source):
                return None
            current = self.get_belief(belief.id)
            if (
                current is None
                or current.valid_to is not None
                or current.lock_level == LOCK_USER
            ):
                return None
            bumped = self.bump_posterior(belief.id, RESTATEMENT_BOOST_VALENCE, 0.0)
            if bumped is None:
                return None
            new_alpha, new_beta = bumped
            prior_alpha = new_alpha - RESTATEMENT_BOOST_VALENCE
            prior_beta = new_beta
            event_id = self.insert_feedback_event(
                belief_id=belief.id,
                valence=RESTATEMENT_BOOST_VALENCE,
                source=boost_source,
                created_at=timestamp,
            )
        return (event_id, prior_alpha, prior_beta, new_alpha, new_beta, boost_source)

    def record_corroboration(
        self,
        belief_id: str,
        *,
        source_type: str,
        session_id: str | None = None,
        source_path_hash: str | None = None,
        ts: str | None = None,
        speaker: str | None = None,
    ) -> None:
        """Record one corroboration row for an already-existing belief.

        Called by the ingest path when an INSERT hits the content_hash
        UNIQUE constraint. Validates `source_type` against
        CORROBORATION_SOURCE_TYPES; raises ValueError on unknown values.

        `session_id` and `source_path_hash` are nullable: pass None
        when unavailable; no exception is raised.

        #1020: idempotent per `(belief_id, session_id, source_path_hash,
        source_type)` via `INSERT OR IGNORE` against the
        `uq_belief_corroborations_source`
        UNIQUE index. Re-ingesting the same source in the same session (the
        #1012 Stop-flush re-reading `turns.jsonl`) no longer inflates the
        count — corroboration measures *distinct* re-assertions, not raw
        re-ingests. A genuinely new session or source still records a row.

        `ts` (#1373, #1157 §7) is the clock-injection seam: pass the
        timestamp of the event this corroboration belongs to so every
        row written for one logical re-assertion carries one timestamp.
        Omitted, it reads the wall clock — which is what a caller that
        has no event time should do, and what every caller did before
        the seam existed.
        """
        if source_type not in CORROBORATION_SOURCE_TYPES:
            raise ValueError(
                f"Unknown source_type {source_type!r}. "
                f"Must be one of {sorted(CORROBORATION_SOURCE_TYPES)}"
            )
        if speaker is not None and speaker not in CORROBORATION_SPEAKERS:
            raise ValueError(
                f"Unknown speaker {speaker!r}. "
                f"Must be one of {sorted(CORROBORATION_SPEAKERS)} or None"
            )
        if ts is None:
            ts = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            """
            INSERT OR IGNORE INTO belief_corroborations
                (belief_id, ingested_at, source_type, session_id,
                 source_path_hash, speaker)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (belief_id, ts, source_type, session_id, source_path_hash, speaker),
        )
        # #1650: speaker is not in the #1020 unique key, so a second write
        # for the same source lands on the existing row. A user turn wins:
        # the row becomes the user's if either write came from one.
        if speaker == CORROBORATION_SPEAKER_USER:
            self._conn.execute(
                """
                UPDATE belief_corroborations SET speaker = ?
                 WHERE belief_id = ? AND source_type = ?
                   AND session_id IS ? AND source_path_hash IS ?
                   AND speaker IS NOT ?
                """,
                (speaker, belief_id, source_type, session_id,
                 source_path_hash, speaker),
            )
        self._commit()

    def corroboration_episodes(self) -> dict[str, int]:
        """Corroboration episodes per belief (#1635), in one grouped read.

        For the consumers that walk every belief. A belief with no
        corroboration row is absent; see `_CORROBORATION_EPISODES_SQL`
        for what an episode is.
        """
        cur = self._conn.execute(_CORROBORATION_EPISODES_SQL)
        return {str(r[0]): int(r[1] or 0) for r in cur.fetchall()}

    def posterior_feedback_counts(self) -> dict[str, int]:
        """Posterior-moving feedback events per belief, in one grouped read.

        The core posterior arm's evidence count
        (`CORE_MIN_POSTERIOR_FEEDBACK_EVENTS`). A row counts when its
        source is outside `_NON_POSTERIOR_FEEDBACK_SOURCES` and its
        valence is non-zero. A belief with no such row is absent.
        """
        non_posterior_json = json.dumps(sorted(_NON_POSTERIOR_FEEDBACK_SOURCES))
        cur = self._conn.execute(
            "SELECT belief_id, COUNT(*) FROM feedback_history "
            "WHERE valence != 0 "
            "AND source NOT IN (SELECT je.value FROM json_each(?) je) "
            "GROUP BY belief_id",
            (non_posterior_json,),
        )
        return {str(r[0]): int(r[1]) for r in cur.fetchall()}

    def count_corroborations(self, belief_id: str) -> int:
        """Return the count of belief_corroborations rows for one belief.

        Used by _row_to_belief to populate Belief.corroboration_count.
        """
        cur = self._conn.execute(
            "SELECT COUNT(*) AS n FROM belief_corroborations "
            "WHERE belief_id = ?",
            (belief_id,),
        )
        row = cur.fetchone()
        return int(row["n"]) if row else 0

    def list_corroborations(
        self,
        belief_id: str,
    ) -> list[tuple[str, str, str | None, str | None]]:
        """Return [(ingested_at, source_type, session_id, source_path_hash)]
        for one belief, ordered by ingested_at ASC.

        Used by tests and future debug CLI.
        """
        cur = self._conn.execute(
            """
            SELECT ingested_at, source_type, session_id, source_path_hash
            FROM belief_corroborations
            WHERE belief_id = ?
            ORDER BY ingested_at ASC
            """,
            (belief_id,),
        )
        return [
            (
                str(r["ingested_at"]),
                str(r["source_type"]),
                r["session_id"],
                r["source_path_hash"],
            )
            for r in cur.fetchall()
        ]

    def count_corroborations_by_source(
        self, source_types: Iterable[str],
    ) -> dict[str, int]:
        """Return {belief_id: row count} for corroboration rows of the
        given source types. Beliefs with no such row are absent.

        Used by `aelf doctor --gc-filesystem-corroboration` (#1669) to
        report what the cleanup would remove before it removes it.
        """
        types = sorted(set(source_types))
        if not types:
            return {}
        cur = self._conn.execute(
            "SELECT belief_id, COUNT(*) FROM belief_corroborations "
            "WHERE source_type IN (SELECT je.value FROM json_each(?) je) "
            "GROUP BY belief_id",
            (json.dumps(types),),
        )
        return {str(r[0]): int(r[1]) for r in cur.fetchall()}

    def delete_corroborations_by_source(
        self, source_types: Iterable[str],
    ) -> int:
        """Delete corroboration rows of the given source types. Returns
        the number deleted. Rows of every other source are untouched.

        #1669: removes the rows filesystem ingest wrote before #1615
        stopped it. Destructive; the caller is responsible for
        confirmation. Commits as a mutation, because the count is
        rendered into injected beliefs (`corr=`).
        """
        types = sorted(set(source_types))
        if not types:
            return 0
        cur = self._conn.execute(
            "DELETE FROM belief_corroborations "
            "WHERE source_type IN (SELECT je.value FROM json_each(?) je)",
            (json.dumps(types),),
        )
        self._commit_mutation()
        return cur.rowcount

    # --- #1650 SUPPORTS evidence ----------------------------------------
    #
    # `belief_support_evidence` records each SUPPORTS match, logged or
    # applied. These methods write no edge and move no posterior.

    def record_support_evidence(  # noqa: PLR0913 -- public MemoryStore API; external callers pass kwargs
        self,
        supporter_id: str,
        target_id: str,
        *,
        kind: str,
        target_sentence_index: int,
        supporter_session_id: str | None,
        supporter_ingest_log_id: str | None,
        matched_span: str,
        applied: bool = False,
        ts: str | None = None,
    ) -> bool:
        """Record one SUPPORTS match. Returns True if a row was inserted.

        Idempotent on `(supporter_id, target_id, kind)`: a repeat is an
        `INSERT OR IGNORE` no-op that leaves the first row unchanged and
        returns False. Raises ValueError for a kind outside
        SUPPORT_EVIDENCE_KINDS, a negative sentence index, or a belief
        that supports itself. Both ids must name existing beliefs; the
        foreign keys raise `sqlite3.IntegrityError` otherwise.

        `ts` is the clock-injection seam, as on `record_corroboration`.
        Commits without bumping the store generation: the row changes no
        indexed belief or edge content. Runs in `transaction()`, so a
        refused insert rolls back and releases the write lock; inside a
        caller's block it re-raises and leaves the rollback to the
        outermost block.
        """
        if kind not in SUPPORT_EVIDENCE_KINDS:
            raise ValueError(
                f"Unknown support evidence kind {kind!r}. "
                f"Must be one of {sorted(SUPPORT_EVIDENCE_KINDS)}"
            )
        if target_sentence_index < 0:
            raise ValueError(
                f"target_sentence_index must be >= 0, "
                f"got {target_sentence_index}"
            )
        if supporter_id == target_id:
            raise ValueError(f"belief {supporter_id!r} cannot support itself")
        if ts is None:
            ts = datetime.now(timezone.utc).isoformat()
        with self.transaction():
            cur = self._conn.execute(
                """
                INSERT OR IGNORE INTO belief_support_evidence
                    (supporter_id, target_id, kind, target_sentence_index,
                     supporter_session_id, supporter_ingest_log_id,
                     matched_span, applied, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (supporter_id, target_id, kind, target_sentence_index,
                 supporter_session_id, supporter_ingest_log_id,
                 matched_span, 1 if applied else 0, ts),
            )
        return cur.rowcount == 1

    def list_support_evidence(self, target_id: str) -> list[SupportEvidence]:
        """Return the evidence rows for one target belief.

        Ordered by `created_at`, then `supporter_id`, then `kind`: a
        total order, because those two ids and the target are the key.

        A store without the table has no rows, so this returns `[]`
        rather than raising: a store written before the table existed and
        opened `read_only=True` runs no migration. Every other
        `OperationalError` propagates.
        """
        try:
            cur = self._conn.execute(
                """
                SELECT supporter_id, target_id, kind, target_sentence_index,
                       supporter_session_id, supporter_ingest_log_id,
                       matched_span, applied, created_at
                  FROM belief_support_evidence
                 WHERE target_id = ?
                 ORDER BY created_at ASC, supporter_id ASC, kind ASC
                """,
                (target_id,),
            )
        except sqlite3.OperationalError as exc:
            if _SUPPORT_EVIDENCE_MISSING in str(exc):
                return []
            raise
        return [
            SupportEvidence(
                supporter_id=str(r["supporter_id"]),
                target_id=str(r["target_id"]),
                kind=str(r["kind"]),
                target_sentence_index=int(r["target_sentence_index"]),
                supporter_session_id=r["supporter_session_id"],
                supporter_ingest_log_id=r["supporter_ingest_log_id"],
                matched_span=str(r["matched_span"]),
                applied=bool(r["applied"]),
                created_at=str(r["created_at"]),
            )
            for r in cur.fetchall()
        ]

    def count_support_evidence(self, *, applied: bool) -> int:
        """Count evidence rows whose `applied` flag equals `applied`.

        Returns 0 on a store without the table, for the reason
        `list_support_evidence` returns `[]`.
        """
        try:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM belief_support_evidence "
                "WHERE applied = ?",
                (1 if applied else 0,),
            ).fetchone()
        except sqlite3.OperationalError as exc:
            if _SUPPORT_EVIDENCE_MISSING in str(exc):
                return 0
            raise
        return int(row[0])

    def support_candidates(
        self,
        terms: Sequence[str],
        *,
        limit: int,
        supporter_id: str,
        supporter_session_id: str,
        supporter_created_at: str,
        exclude_origins: Iterable[str],
    ) -> list[tuple[str, str]]:
        """Beliefs a user sentence may restate, as `(id, content)` pairs (#1650).

        An active belief is a candidate when its content holds every one
        of `terms` (a conjunctive FTS5 match: quoted terms joined by an
        implicit AND), its origin is not in `exclude_origins`, it is not
        `supporter_id`, it was not created in `supporter_session_id`, and
        it was created strictly before `supporter_created_at`: a sentence
        typed before a belief existed can't confirm it. Times compare as
        `julianday` instants, because rows mix `Z` and `+HH:MM`, and a
        time that does not parse keeps the belief out. A belief with no
        session is kept: nothing shows it came from the supporter's
        session.

        Ranked by `bm25` then id, a total order, and cut at `limit`, so
        the cost of matching each candidate is bounded however large the
        store is. Empty `terms` or a `limit` below 1 returns `[]` without
        touching FTS5.
        """
        expression = " ".join(_quote_fts5_token(t) for t in terms if t)
        if not expression or limit < 1:
            return []
        origins = tuple(sorted(set(exclude_origins)))
        origin_clause = (
            "AND b.origin NOT IN (" + ",".join("?" * len(origins)) + ") "
            if origins else ""
        )
        cur = self._conn.execute(
            "SELECT b.id, b.content "
            "FROM beliefs b JOIN beliefs_fts f ON f.id = b.id "
            "WHERE beliefs_fts MATCH ? AND b.valid_to IS NULL "
            "AND b.id != ? "
            "AND (b.session_id IS NULL OR b.session_id != ?) "
            "AND julianday(b.created_at) < julianday(?) "
            + origin_clause
            + "ORDER BY bm25(beliefs_fts), b.id LIMIT ?",
            (expression, supporter_id, supporter_session_id,
             supporter_created_at, *origins, limit),
        )
        return [(str(r["id"]), str(r["content"])) for r in cur.fetchall()]

    def support_user_rule_candidates(
        self,
        terms: Sequence[str],
        *,
        limit: int,
        supporter_id: str,
        supporter_session_id: str,
        supporter_created_at: str,
        include_origins: Iterable[str],
    ) -> list[tuple[str, str]]:
        """Earlier user-origin beliefs that may be restated by `terms` (#1966 Change B).

        Uses an OR FTS5 match so rule paraphrases that swap one or two
        words still surface as candidates for the deterministic matcher.
        """
        quoted = [_quote_fts5_token(t) for t in terms if t]
        expression = " OR ".join(quoted)
        origins = tuple(sorted(set(include_origins)))
        if not expression or limit < 1 or not origins:
            return []
        cur = self._conn.execute(
            "SELECT b.id, b.content "
            "FROM beliefs b JOIN beliefs_fts f ON f.id = b.id "
            "WHERE beliefs_fts MATCH ? AND b.valid_to IS NULL "
            "AND b.id != ? "
            "AND (b.session_id IS NULL OR b.session_id != ?) "
            "AND julianday(b.created_at) < julianday(?) "
            "AND b.origin IN (SELECT je.value FROM json_each(?) je) "
            "ORDER BY bm25(beliefs_fts), b.id LIMIT ?",
            (
                expression,
                supporter_id,
                supporter_session_id,
                supporter_created_at,
                json.dumps(origins),
                limit,
            ),
        )
        return [(str(r["id"]), str(r["content"])) for r in cur.fetchall()]

    # --- #435 doc linker --------------------------------------------------
    #
    # `belief_documents` rows are 1:1 with (belief_id, doc_uri) pairs.
    # `INSERT OR IGNORE` collapses re-ingest of the same belief from the
    # same source to the first-write row; `get_doc_anchors` returns the
    # canonical row regardless of how many times the writer was called.
    # See `aelfrice.doc_linker` for the public DocAnchor dataclass and
    # spec contract; this module owns the SQL only.

    def link_belief_to_document(
        self,
        *,
        belief_id: str,
        doc_uri: str,
        anchor_type: str,
        position_hint: str | None,
        created_at: float | None = None,
    ) -> "DocAnchor":  # noqa: F821 — forward ref to avoid a circular import
        """Persist one anchor row and return a `DocAnchor`.

        Idempotent on `(belief_id, doc_uri)`: the table's PK + INSERT OR
        IGNORE turns repeats into no-op writes. Returns the canonical
        (first-write) row regardless of whether this call inserted.

        `created_at` (unix seconds) defaults to now. `aelf store split`
        passes the source row's value so a copied anchor keeps it (#1796).
        """
        from aelfrice.doc_linker_types import ANCHOR_TYPES, DocAnchor

        if not doc_uri:
            raise ValueError("doc_uri must be non-empty")
        if anchor_type not in ANCHOR_TYPES:
            raise ValueError(
                f"Unknown anchor_type {anchor_type!r}. "
                f"Must be one of {sorted(ANCHOR_TYPES)}"
            )
        ts = (
            datetime.now(timezone.utc).timestamp()
            if created_at is None else created_at
        )
        self._conn.execute(
            """
            INSERT OR IGNORE INTO belief_documents
                (belief_id, doc_uri, anchor_type, position_hint, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (belief_id, doc_uri, anchor_type, position_hint, ts),
        )
        self._commit()
        cur = self._conn.execute(
            """
            SELECT belief_id, doc_uri, anchor_type, position_hint, created_at
            FROM belief_documents
            WHERE belief_id = ? AND doc_uri = ?
            """,
            (belief_id, doc_uri),
        )
        row = cur.fetchone()
        return DocAnchor(
            belief_id=str(row["belief_id"]),
            doc_uri=str(row["doc_uri"]),
            anchor_type=str(row["anchor_type"]),
            position_hint=row["position_hint"],
            created_at=float(row["created_at"]),
        )

    def get_doc_anchors(self, belief_id: str) -> list["DocAnchor"]:  # noqa: F821
        """Return every anchor for one belief, ordered by `created_at` ASC."""
        from aelfrice.doc_linker_types import DocAnchor

        cur = self._conn.execute(
            """
            SELECT belief_id, doc_uri, anchor_type, position_hint, created_at
            FROM belief_documents
            WHERE belief_id = ?
            ORDER BY created_at ASC
            """,
            (belief_id,),
        )
        return [
            DocAnchor(
                belief_id=str(r["belief_id"]),
                doc_uri=str(r["doc_uri"]),
                anchor_type=str(r["anchor_type"]),
                position_hint=r["position_hint"],
                created_at=float(r["created_at"]),
            )
            for r in cur.fetchall()
        ]

    def list_active_belief_ids_for_document(self, doc_uri: str) -> list[str]:
        """Ids of the active beliefs anchored to `doc_uri` (#2023).

        Ordered by anchor `created_at`, then id. A retired belief keeps
        its anchor and is left out.
        """
        cur = self._conn.execute(
            "SELECT d.belief_id FROM belief_documents d "
            "JOIN beliefs b ON b.id = d.belief_id "
            "WHERE d.doc_uri = ? AND b.valid_to IS NULL "
            "ORDER BY d.created_at, d.belief_id",
            (doc_uri,),
        )
        return [str(r[0]) for r in cur.fetchall()]

    def get_doc_anchors_batch(
        self,
        belief_ids: list[str],
    ) -> dict[str, list["DocAnchor"]]:  # noqa: F821
        """Batched fetch keyed by `belief_id`. Empty list for ids without anchors.

        Used by `retrieve(..., with_doc_anchors=True)` so the projection
        costs one indexed read per call rather than one per surfaced
        belief. Result dict has an entry for every requested id.
        """
        from aelfrice.doc_linker_types import DocAnchor

        out: dict[str, list[DocAnchor]] = {bid: [] for bid in belief_ids}
        if not belief_ids:
            return out
        cur = self._conn.execute(
            """
            SELECT belief_id, doc_uri, anchor_type, position_hint, created_at
            FROM belief_documents
            WHERE belief_id IN (SELECT je.value FROM json_each(?) je)
            ORDER BY belief_id ASC, created_at ASC
            """,
            (json.dumps(belief_ids),),
        )
        for r in cur.fetchall():
            out[str(r["belief_id"])].append(
                DocAnchor(
                    belief_id=str(r["belief_id"]),
                    doc_uri=str(r["doc_uri"]),
                    anchor_type=str(r["anchor_type"]),
                    position_hint=r["position_hint"],
                    created_at=float(r["created_at"]),
                )
            )
        return out

    # --- Belief categories (#1126) ---------------------------------------
    #
    # `categories` rows are definitional (name + trigger config + lock
    # hint); `belief_categories` is the M2M membership join. Writes commit
    # immediately, matching the doc-linker's per-call commit contract.

    def upsert_category(
        self,
        *,
        name: str,
        always_on: bool,
        trigger_json: str,
        default_lock: str,
    ) -> "Category":  # noqa: F821
        """Insert or update one category by name; return the stored row.

        Idempotent on `name`: a repeat call updates `always_on`,
        `trigger_json`, and `default_lock` in place and preserves the
        original `created_at`. The caller (CLI) is responsible for having
        validated `name`/`default_lock`/`trigger_json` via the
        `aelfrice.category` helpers before calling.
        """
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            """
            INSERT INTO categories (name, always_on, trigger_json, default_lock, created_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(name) DO UPDATE SET
                always_on = excluded.always_on,
                trigger_json = excluded.trigger_json,
                default_lock = excluded.default_lock
            """,
            (name, 1 if always_on else 0, trigger_json, default_lock, now),
        )
        self._commit()
        got = self.get_category(name)
        assert got is not None  # just wrote it
        return got

    def get_category(self, name: str) -> "Category | None":  # noqa: F821
        """Return one category by name, or None if absent."""
        cur = self._conn.execute(
            "SELECT name, always_on, trigger_json, default_lock, created_at "
            "FROM categories WHERE name = ?",
            (name,),
        )
        row = cur.fetchone()
        return _row_to_category(row) if row is not None else None

    def list_categories(self) -> "list[Category]":  # noqa: F821
        """Return every category, ordered by name ASC (deterministic)."""
        cur = self._conn.execute(
            "SELECT name, always_on, trigger_json, default_lock, created_at "
            "FROM categories ORDER BY name ASC"
        )
        return [_row_to_category(r) for r in cur.fetchall()]

    def set_category_trigger(self, name: str, trigger_json: str) -> bool:
        """Replace one category's trigger config. Returns False if the
        category does not exist (no row updated)."""
        cur = self._conn.execute(
            "UPDATE categories SET trigger_json = ? WHERE name = ?",
            (trigger_json, name),
        )
        self._commit()
        return cur.rowcount > 0

    def delete_category(self, name: str) -> bool:
        """Delete a category (cascading its membership rows). Returns
        False if the category did not exist."""
        cur = self._conn.execute(
            "DELETE FROM categories WHERE name = ?", (name,)
        )
        self._commit()
        return cur.rowcount > 0

    def assign_belief_to_category(
        self, belief_id: str, category_name: str
    ) -> None:
        """Add a belief to a category (idempotent on the pair).

        Raises `ValueError` if either the belief or the category does not
        exist, so the CLI can report a clear error rather than surfacing a
        raw FK `IntegrityError`.
        """
        if self.get_belief(belief_id) is None:
            raise ValueError(f"no such belief: {belief_id}")
        if self.get_category(category_name) is None:
            raise ValueError(f"no such category: {category_name}")
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            "INSERT OR IGNORE INTO belief_categories "
            "(belief_id, category_name, created_at) VALUES (?, ?, ?)",
            (belief_id, category_name, now),
        )
        self._commit()
        # `INSERT OR IGNORE` silently drops FK violations, so if the belief
        # or category was deleted between the checks above and this write,
        # the row never landed. Confirm membership and surface the race
        # rather than reporting a phantom success.
        row = self._conn.execute(
            "SELECT 1 FROM belief_categories "
            "WHERE belief_id = ? AND category_name = ?",
            (belief_id, category_name),
        ).fetchone()
        if row is None:
            raise ValueError(
                f"assignment failed: belief {belief_id} or category "
                f"{category_name!r} was removed concurrently"
            )

    def unassign_belief_from_category(
        self, belief_id: str, category_name: str
    ) -> bool:
        """Remove a belief from a category. Returns False if the pair was
        not a member."""
        cur = self._conn.execute(
            "DELETE FROM belief_categories "
            "WHERE belief_id = ? AND category_name = ?",
            (belief_id, category_name),
        )
        self._commit()
        return cur.rowcount > 0

    def get_categories_for_belief(self, belief_id: str) -> list[str]:
        """Return the category names a belief belongs to, name ASC."""
        cur = self._conn.execute(
            "SELECT category_name FROM belief_categories "
            "WHERE belief_id = ? ORDER BY category_name ASC",
            (belief_id,),
        )
        return [str(r["category_name"]) for r in cur.fetchall()]

    def get_beliefs_for_category(self, category_name: str) -> list[Belief]:
        """Return the active member beliefs of a category.

        Ordered by membership `created_at` ASC then belief id ASC
        (deterministic). Retired beliefs (`valid_to` set) are excluded so
        the injection lane never surfaces soft-deleted rules.
        """
        cur = self._conn.execute(
            """
            SELECT b.* FROM beliefs b
            JOIN belief_categories bc ON bc.belief_id = b.id
            WHERE bc.category_name = ? AND b.valid_to IS NULL
            ORDER BY bc.created_at ASC, b.id ASC
            """,
            (category_name,),
        )
        return [_row_to_belief(r) for r in cur.fetchall()]

    # --- Ingest log (v2.0, #205) -----------------------------------------

    def record_ingest(  # noqa: PLR0913 -- public MemoryStore API; external callers pass kwargs
        self,
        *,
        source_kind: str,
        raw_text: str,
        source_path: str | None = None,
        raw_meta: dict[str, object] | None = None,
        derived_belief_ids: list[str] | None = None,
        derived_edge_ids: list[tuple[str, str, str]] | None = None,
        classifier_version: str | None = None,
        rule_set_hash: str | None = None,
        session_id: str | None = None,
        ts: str | None = None,
        log_id: str | None = None,
    ) -> str:
        """Append one row to the v2.0 ingest_log. Returns the log id (ULID).

        Per the spec at docs/design/write-log-as-truth.md, every belief
        and edge must trace back to at least one ingest_log row. v2.0
        first slice writes the log in parallel; v2.x flips authority.

        `source_kind` must be one of INGEST_SOURCE_KINDS; raises
        ValueError otherwise. JSON-serializable fields (raw_meta,
        derived_belief_ids, derived_edge_ids) are encoded at write
        time so callers don't have to. `ts` and `log_id` are
        injectable for deterministic tests.

        Production callers pass `classifier_version` and `rule_set_hash`
        from `aelfrice.classification_core` (#1658); the None defaults
        exist for tests. The legacy backfill,
        `_maybe_synthesize_legacy_log_rows`, does not call this method:
        it inserts its rows directly, with NULL in both columns.
        """
        if source_kind not in INGEST_SOURCE_KINDS:
            raise ValueError(
                f"Unknown source_kind {source_kind!r}. "
                f"Must be one of {sorted(INGEST_SOURCE_KINDS)}"
            )
        log_id = log_id if log_id is not None else ulid()
        ts = ts if ts is not None else datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            """
            INSERT INTO ingest_log (
                id, ts, source_kind, source_path, raw_text, raw_meta,
                derived_belief_ids, derived_edge_ids,
                classifier_version, rule_set_hash, session_id
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                log_id, ts, source_kind, source_path, raw_text,
                json.dumps(raw_meta) if raw_meta is not None else None,
                json.dumps(derived_belief_ids)
                if derived_belief_ids is not None else None,
                json.dumps(derived_edge_ids)
                if derived_edge_ids is not None else None,
                classifier_version, rule_set_hash, session_id,
            ),
        )
        self._bump_log_version(log_id)
        self._commit()
        return log_id

    def copy_ingest_log_row(  # noqa: PLR0913 -- public MemoryStore API; external callers pass kwargs
        self,
        *,
        log_id: str,
        ts: str,
        source_kind: str,
        raw_text: str,
        source_path: str | None = None,
        raw_meta: str | None = None,
        derived_belief_ids: str | None = None,
        derived_edge_ids: str | None = None,
        classifier_version: str | None = None,
        rule_set_hash: str | None = None,
        session_id: str | None = None,
    ) -> bool:
        """Copy an existing `ingest_log` row into this store by id (#1948).

        Used by `migrate` to preserve source provenance (such as
        `cli_remember` on migrated locks). Unknown `source_kind` values
        from newer versions are normalized to `legacy_unknown`.
        Idempotent via `INSERT OR IGNORE` on `id`; returns True if a
        new row was inserted.
        """
        kind = (
            source_kind
            if source_kind in INGEST_SOURCE_KINDS
            else INGEST_SOURCE_LEGACY_UNKNOWN
        )
        cur = self._conn.execute(
            """
            INSERT OR IGNORE INTO ingest_log (
                id, ts, source_kind, source_path, raw_text, raw_meta,
                derived_belief_ids, derived_edge_ids,
                classifier_version, rule_set_hash, session_id
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                log_id, ts, kind, source_path, raw_text, raw_meta,
                derived_belief_ids, derived_edge_ids,
                classifier_version, rule_set_hash, session_id,
            ),
        )
        if (cur.rowcount or 0) == 0:
            return False
        self._bump_log_version(log_id)
        self._commit()
        return True

    def update_ingest_derived_ids(
        self,
        log_id: str,
        *,
        derived_belief_ids: list[str] | None = None,
        derived_edge_ids: list[tuple[str, str, str]] | None = None,
    ) -> None:
        """Set derived_belief_ids / derived_edge_ids on an existing log row.

        Used when the log row is written before classification produces
        belief/edge ids. Either argument may be None to leave that
        column untouched.
        """
        sets: list[str] = []
        params: list[object] = []
        if derived_belief_ids is not None:
            sets.append("derived_belief_ids = ?")
            params.append(json.dumps(derived_belief_ids))
        if derived_edge_ids is not None:
            sets.append("derived_edge_ids = ?")
            params.append(json.dumps(derived_edge_ids))
        if not sets:
            return
        params.append(log_id)
        self._conn.execute(
            f"UPDATE ingest_log SET {', '.join(sets)} WHERE id = ?",  # noqa: S608 -- sets contains only fixed column-assignment literals
            params,
        )
        self._commit()

    def get_ingest_log_entry(self, log_id: str) -> dict[str, object] | None:
        """Return a dict view of one ingest_log row, or None if missing.

        Decodes the JSON-encoded fields (raw_meta, derived_*_ids).
        Used by tests and the v2.0 replay validation harness.
        """
        cur = self._conn.execute(
            "SELECT * FROM ingest_log WHERE id = ?",
            (log_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return _ingest_row_to_dict(row)

    def count_ingest_log(self) -> int:
        cur = self._conn.execute("SELECT COUNT(*) AS n FROM ingest_log")
        return int(cur.fetchone()["n"])

    def list_unstamped_ingest_log(self) -> list[dict[str, object]]:
        """Return ingest_log rows whose `derived_belief_ids` is unstamped.

        Used by the v2.x derivation worker (#264). A row is considered
        unstamped when `derived_belief_ids` is SQL NULL — i.e. nothing
        has materialized beliefs from it yet. An explicit JSON `[]`
        means the worker visited the row but `derive()` produced no
        belief; that is a stamped no-op and is NOT returned here.

        Rows are returned in ULID order (== insertion / time order),
        same shape as `get_ingest_log_entry`.
        """
        cur = self._conn.execute(
            "SELECT id, ts, source_kind, source_path, raw_text, raw_meta, "
            "       derived_belief_ids, derived_edge_ids, "
            "       classifier_version, rule_set_hash, session_id "
            "FROM ingest_log "
            "WHERE derived_belief_ids IS NULL "
            "ORDER BY id"
        )
        return [_ingest_row_to_dict(r) for r in cur.fetchall()]

    def iter_ingest_log_for_belief(
        self, belief_id: str,
    ) -> list[dict[str, object]]:
        """All ingest_log rows whose derived_belief_ids contains belief_id.

        Linear scan — v2.0 first slice has no inverted index. Acceptable
        for the validation harness; revisit if interactive callers appear.
        """
        cur = self._conn.execute(
            "SELECT * FROM ingest_log WHERE derived_belief_ids IS NOT NULL"
        )
        out: list[dict[str, object]] = []
        for row in cur.fetchall():
            d = _ingest_row_to_dict(row)
            ids = d.get("derived_belief_ids") or []
            if isinstance(ids, list) and belief_id in ids:
                out.append(d)
        return out

    def list_ingest_turn_derivations(
        self,
    ) -> list[tuple[str, str | None, str | None]]:
        """`(belief_id, session_id, turn_sha)` per derivation in ingest_log.

        One tuple for each belief id in each row's `derived_belief_ids`,
        so a belief appears once per row that derived or corroborated it.
        `turn_sha` is the row's `raw_meta.turn_sha` (#1602), or None when
        the row has none. Ordered by belief id, then row id. #1780 reads
        it to find beliefs whose every deriving row is one turn class.
        """
        cur = self._conn.execute(
            """
            SELECT je.value AS belief_id,
                   il.session_id AS session_id,
                   CASE WHEN json_valid(il.raw_meta)
                        THEN json_extract(il.raw_meta, '$.turn_sha')
                   END AS turn_sha
            FROM ingest_log il, json_each(il.derived_belief_ids) je
            WHERE il.derived_belief_ids IS NOT NULL
            ORDER BY je.value, il.id
            """
        )
        out: list[tuple[str, str | None, str | None]] = []
        for row in cur.fetchall():
            sid = row["session_id"]
            sha = row["turn_sha"]
            out.append((
                str(row["belief_id"]),
                sid if isinstance(sid, str) else None,
                sha if isinstance(sha, str) else None,
            ))
        return out

    def list_ingest_derivation_rows(self) -> list[tuple[str, str]]:
        """`(belief_id, log_id)` per derivation in ingest_log, in that order.

        One pair for each belief id in each row's `derived_belief_ids`, so a
        belief appears once per row that derived or corroborated it. #1877
        reads it to find beliefs whose every deriving row is relay text.
        """
        cur = self._conn.execute(
            """
            SELECT je.value AS belief_id, il.id AS log_id
            FROM ingest_log il, json_each(il.derived_belief_ids) je
            WHERE il.derived_belief_ids IS NOT NULL
              AND json_valid(il.derived_belief_ids)
            ORDER BY je.value, il.id
            """
        )
        return [(str(r["belief_id"]), str(r["log_id"])) for r in cur.fetchall()]

    def list_transcript_sentences(
        self,
    ) -> list[tuple[str, str | None, str, str | None, str]]:
        """`(id, session_id, ts, source_path, raw_text)` per transcript row, by id.

        Row ids are ULIDs, monotonic within one process, and ingest writes a
        turn's rows one after another in a deferred transaction, so a turn's
        rows sit next to each other in this order unless another process's
        row sorts between them. That can happen because each process draws
        its first row's id before it takes the write lock. #1877 reads it to
        find relay rows.
        """
        cur = self._conn.execute(
            "SELECT id, session_id, ts, source_path, raw_text FROM ingest_log "
            "WHERE source_kind = ? ORDER BY id",
            (INGEST_SOURCE_TRANSCRIPT,),
        )
        return [
            (
                str(r["id"]),
                r["session_id"] if isinstance(r["session_id"], str) else None,
                str(r["ts"]),
                r["source_path"] if isinstance(r["source_path"], str) else None,
                str(r["raw_text"]),
            )
            for r in cur.fetchall()
        ]

    def latest_feedback_times(self, source: str) -> dict[str, str]:
        """Each belief's latest feedback_history `created_at` under `source`.

        Matches the label exactly. #1877 reads it to find the beliefs its
        pass retired.
        """
        cur = self._conn.execute(
            "SELECT belief_id, MAX(created_at) FROM feedback_history "
            "WHERE source = ? GROUP BY belief_id",
            (source,),
        )
        return {str(r[0]): str(r[1]) for r in cur.fetchall()}

    def list_derived_from_anchors(self) -> list[tuple[str, str, str]]:
        """`(src, dst, anchor_text)` of each DERIVED_FROM edge with an anchor.

        Between two user turns, `ingest_jsonl` anchors the edge on the
        earlier turn's text, line breaks kept, so `src` is the later turn's
        last belief and `dst` the earlier one's. Ordered by `(src, dst)`.
        """
        cur = self._conn.execute(
            "SELECT src, dst, anchor_text FROM edges "
            "WHERE type = ? AND anchor_text IS NOT NULL ORDER BY src, dst",
            (EDGE_DERIVED_FROM,),
        )
        return [
            (str(r["src"]), str(r["dst"]), str(r["anchor_text"]))
            for r in cur.fetchall()
        ]

    def list_beliefs_corroborated_outside(self, source_type: str) -> set[str]:
        """Ids of beliefs with a corroboration row of any other source type.

        A row whose `source_type` is not `source_type` counts, including a
        legacy value outside `CORROBORATION_SOURCE_TYPES`. #1780 reads it to
        keep a belief that a source other than transcript ingest asserted.
        """
        cur = self._conn.execute(
            "SELECT DISTINCT belief_id FROM belief_corroborations "
            "WHERE source_type != ?",
            (source_type,),
        )
        return {str(r[0]) for r in cur.fetchall()}

    @staticmethod
    def _positive_feedback_source_filter(
        exclude_sources: Iterable[str],
        exclude_prefixes: Iterable[str],
    ) -> tuple[str, list[object]]:
        """Build SQL predicates excluding non-evidence feedback sources."""
        names = sorted(set(exclude_sources))
        prefixes = sorted(set(exclude_prefixes))
        if "" in prefixes:
            raise ValueError("exclude_prefixes holds an empty prefix")
        clauses = ""
        params: list[object] = []
        if names:
            clauses += " AND source NOT IN (SELECT je.value FROM json_each(?) je)"
            params.append(json.dumps(names))
        for prefix in prefixes:
            # substr, not LIKE: LIKE folds ASCII case and reads `_` and
            # `%` in the prefix as wildcards.
            clauses += " AND substr(source, 1, ?) != ?"
            params.extend((len(prefix), prefix))
        return clauses, params

    @staticmethod
    def _parse_iso_utc(ts: str) -> datetime:
        """Parse an ISO-8601 timestamp into an aware UTC datetime."""
        normalized = ts[:-1] + "+00:00" if ts.endswith("Z") else ts
        dt = datetime.fromisoformat(normalized)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    def list_beliefs_with_positive_feedback(
        self,
        *,
        exclude_sources: Iterable[str] = (),
        exclude_prefixes: Iterable[str] = (),
    ) -> set[str]:
        """Ids of beliefs with a feedback_history row of positive valence
        whose `source` is not in `exclude_sources` and starts with none
        of `exclude_prefixes`.

        Both match case-sensitively. An empty prefix would exclude every
        row, so it raises `ValueError`.

        #1780 reads it to keep a belief the user affirmed with `aelf
        confirm` or `aelf feedback <id> used`. Those commands take any
        `--source` label, so #1782 names the sources to leave out rather
        than the ones to count.
        """
        clauses, params = self._positive_feedback_source_filter(
            exclude_sources, exclude_prefixes,
        )
        sql = (
            "SELECT DISTINCT belief_id FROM feedback_history "  # noqa: S608 -- clauses are fixed parameterized predicates from _positive_feedback_source_filter
            "WHERE valence > 0"
            f"{clauses}"
        )
        cur = self._conn.execute(sql, params)
        return {str(r[0]) for r in cur.fetchall()}

    def list_session_injected_beliefs(self, session_id: str) -> list[Belief]:
        """Distinct active, unlocked beliefs injected in `session_id`, sorted."""
        cur = self._conn.execute(
            """
            SELECT b.*
            FROM beliefs b
            WHERE b.valid_to IS NULL
              AND b.lock_level != ?
              AND EXISTS (
                  SELECT 1 FROM injection_events ie
                  WHERE ie.session_id = ? AND ie.belief_id = b.id
              )
            ORDER BY b.id ASC
            """,
            (LOCK_USER, session_id),
        )
        return [_row_to_belief(r) for r in cur.fetchall()]

    def session_fade_feedback_summary(  # noqa: PLR0913 -- public MemoryStore API; external callers pass kwargs
        self,
        session_id: str,
        belief_ids: Sequence[str],
        *,
        exclude_use_sources: Iterable[str] = (),
        exclude_use_prefixes: Iterable[str] = (),
        fade_source: str,
        revert_source: str,
        fade_prefix: str,
        revert_prefix: str,
    ) -> dict[str, tuple[bool, float, bool, float]]:
        """Summarize session feedback state for `belief_ids` in one scan.

        Returns ``{belief_id: (helped, faded_amount, reverted, neg_amount)}``:
        - ``helped``: True if positive direct-use feedback landed after the
          session's `feedback_history.id` watermark (or `MIN(injected_at)`
          fallback when no watermark row exists). Because `feedback_history`
          carries no `session_id` column, the watermark separates sequential
          sessions in the same UTC second; concurrent overlapping sessions
          share the feedback log.
        - ``faded_amount``: total ``abs(valence)`` on rows matching
          ``fade_source``.
        - ``reverted``: True if any row matches ``revert_source``.
        - ``neg_amount``: total ``abs(valence)`` on negative non-fade rows
          landing after the session watermark/cutoff.
        """
        if not belief_ids:
            return {}
        watermark: int | None = None
        try:
            wm = self._conn.execute(
                "SELECT min_feedback_id FROM session_fade_watermarks "
                "WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if wm is not None:
                watermark = int(wm[0])
        except sqlite3.OperationalError as exc:
            if "no such table" not in str(exc).lower():
                raise
        cutoff: datetime | None = None
        if watermark is None:
            first_row = self._conn.execute(
                "SELECT MIN(injected_at) FROM injection_events "
                "WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if first_row is not None and first_row[0] is not None:
                cutoff = self._parse_iso_utc(
                    str(first_row[0]),
                ).replace(microsecond=0)

        excl_sources = frozenset(exclude_use_sources)
        excl_prefixes = tuple(exclude_use_prefixes)
        helped: dict[str, bool] = {}
        faded_amount: dict[str, float] = {}
        reverted: dict[str, bool] = {}
        neg_amount: dict[str, float] = {}

        ids_json = json.dumps(list(belief_ids))
        rows = self._conn.execute(
            """
            SELECT id, belief_id, valence, source, created_at
            FROM feedback_history
            WHERE belief_id IN (SELECT je.value FROM json_each(?) je)
            """,
            (ids_json,),
        ).fetchall()
        for r in rows:
            bid = str(r["belief_id"])
            src = str(r["source"])
            val = float(r["valence"])
            if src == fade_source:
                faded_amount[bid] = faded_amount.get(bid, 0.0) + abs(val)
                continue
            if src == revert_source:
                reverted[bid] = True
                continue
            if watermark is not None:
                in_session = int(r["id"]) > watermark
            elif cutoff is not None:
                try:
                    in_session = self._parse_iso_utc(str(r["created_at"])) >= cutoff
                except ValueError:
                    in_session = False
            else:
                in_session = False
            if not in_session:
                continue
            if val > 0.0:
                if src not in excl_sources and not src.startswith(excl_prefixes):
                    helped[bid] = True
            elif val < 0.0:
                if not (
                    src.startswith(fade_prefix) or src.startswith(revert_prefix)
                ):
                    neg_amount[bid] = neg_amount.get(bid, 0.0) + abs(val)

        return {
            bid: (
                helped.get(bid, False),
                faded_amount.get(bid, 0.0),
                reverted.get(bid, False),
                neg_amount.get(bid, 0.0),
            )
            for bid in belief_ids
        }

    def revert_session_fade(
        self,
        belief_id: str,
        delta_beta: float,
        *,
        min_beta: float = 0.5,
        source: str,
        now: str,
    ) -> bool:
        """Undo a tentative same-session fade when positive feedback arrives later."""
        if delta_beta <= 0.0:
            raise ValueError("delta_beta must be positive")
        if not source:
            raise ValueError("source must be a non-empty string")
        with self.transaction(immediate=True):
            row = self._conn.execute(
                "SELECT beta, lock_level FROM beliefs WHERE id = ?",
                (belief_id,),
            ).fetchone()
            if row is None or str(row["lock_level"]) == LOCK_USER:
                return False
            prior_beta = float(row["beta"])
            new_beta = max(min_beta, prior_beta - delta_beta)
            actual_reverted = prior_beta - new_beta
            if actual_reverted <= 0.0:
                return False
            self._conn.execute(
                "UPDATE beliefs SET beta = ? WHERE id = ? AND lock_level != ?",
                (new_beta, belief_id, LOCK_USER),
            )
            self._bump_belief_version(belief_id)
            self.insert_feedback_event(
                belief_id=belief_id,
                valence=actual_reverted,
                source=source,
                created_at=now,
            )
            return True
    # --- Deferred feedback queue (v1.6+, #191) ---------------------------

    def enqueue_deferred_feedback(
        self,
        belief_id: str,
        *,
        event_type: str,
        enqueued_at: str,
    ) -> int:
        """Insert one row into deferred_feedback_queue with status='enqueued'.

        Returns the new rowid. Caller is responsible for grouping bulk
        enqueues (e.g. one retrieve() call producing N surfaced beliefs)
        by sharing a single `enqueued_at` timestamp so the grace-window
        check is well-defined for the batch.
        """
        cur = self._conn.execute(
            """
            INSERT INTO deferred_feedback_queue
                (belief_id, enqueued_at, event_type, status)
            VALUES (?, ?, ?, 'enqueued')
            """,
            (belief_id, enqueued_at, event_type),
        )
        self._commit()
        rowid = cur.lastrowid
        if rowid is None:
            raise RuntimeError(
                "deferred_feedback_queue insert returned no rowid"
            )
        return rowid

    def list_pending_deferred_feedback(
        self,
        *,
        cutoff_iso: str,
        limit: int = 1000,
    ) -> list[tuple[int, str, str, str]]:
        """Return [(id, belief_id, enqueued_at, event_type)] for queue
        rows with status='enqueued' and enqueued_at <= cutoff_iso.

        Ordered by id ASC for deterministic processing. The caller
        provides the cutoff (typically `now - T_grace`) so the sweeper
        only sees rows whose grace window has elapsed.
        """
        cur = self._conn.execute(
            """
            SELECT id, belief_id, enqueued_at, event_type
            FROM deferred_feedback_queue
            WHERE status = 'enqueued' AND enqueued_at <= ?
            ORDER BY id ASC
            LIMIT ?
            """,
            (cutoff_iso, limit),
        )
        return [
            (
                int(r["id"]),
                str(r["belief_id"]),
                str(r["enqueued_at"]),
                str(r["event_type"]),
            )
            for r in cur.fetchall()
        ]

    # ----- #779 injection_events -------------------------------------
    #
    # Schema ratified 2026-05-14 on issue #779. `source` is a string
    # enum: v1 ships with only `'ups'`; future sources (`'pre_compact'`,
    # `'sub_agent'`) drop in without a schema migration. `active_consumers`
    # is a canonical-sorted JSON array of meta-belief keys — the
    # encoder sorts so two stores with the same subscriptions produce
    # byte-identical column values (same determinism property as
    # `meta_beliefs.encode_signal_weights`).

    def _ensure_session_fade_watermarks_table(self) -> None:
        """Lazily create `session_fade_watermarks` outside `_SCHEMA`.

        Kept out of `_SCHEMA` so `MemoryStore.__init__` adds zero DDL
        statements on store open (#2040 / store_open_cost).
        """
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS session_fade_watermarks (
                session_id      TEXT PRIMARY KEY,
                min_feedback_id INTEGER NOT NULL,
                created_at      TEXT NOT NULL
            )
            """
        )

    def record_injection_event(
        self,
        *,
        session_id: str,
        turn_id: str,
        belief_id: str,
        injected_at: str,
        source: str,
        active_consumers: list[str],
    ) -> int:
        """Insert one injection_events row, return its rowid.

        The UPS hook writes one row per injected belief and gives every
        row of a fire the same ``turn_id`` and ``injected_at``. The
        ``turn_id`` is the host's ``prompt_id`` when the payload carries
        a valid one, which the transcript logger writes on that turn's
        lines too (#1954). Nothing scores ``referenced`` since the
        sweeper was removed (#1655), so it stays NULL; the one reader
        in this module is ``exploration_pool``, which treats a belief
        with any row as already shown.

        Raises ``ValueError`` on an empty ``source``. Other validation
        (e.g. the v1 ``source ∈ {'ups'}`` allowlist) lives in the
        caller so this method stays forward-compatible with sources
        added in later commits without a migration.
        """
        if not source:
            raise ValueError("source must be a non-empty string")
        encoded_consumers = json.dumps(
            sorted(set(active_consumers)), separators=(",", ":"),
        )
        self._ensure_session_fade_watermarks_table()
        self._conn.execute(
            """
            INSERT OR IGNORE INTO session_fade_watermarks
                (session_id, min_feedback_id, created_at)
            VALUES (
                ?,
                COALESCE((SELECT MAX(id) FROM feedback_history), 0),
                ?
            )
            """,
            (session_id, injected_at),
        )
        cur = self._conn.execute(
            """
            INSERT INTO injection_events
                (session_id, turn_id, belief_id, injected_at, source,
                 active_consumers)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (session_id, turn_id, belief_id, injected_at, source,
             encoded_consumers),
        )
        self._commit()
        rowid = cur.lastrowid
        if rowid is None:
            raise RuntimeError(
                "injection_events insert returned no rowid"
            )
        return rowid

    # ----- #1236 used_memory_reports (capture-only) --------------------

    def _has_used_memory_reports_table(self) -> bool:
        """True when ``used_memory_reports`` already exists in this DB."""
        row = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' "
            "AND name = 'used_memory_reports' LIMIT 1"
        ).fetchone()
        return row is not None

    def _ensure_used_memory_reports_table(self) -> None:
        """Lazily create ``used_memory_reports`` outside ``_SCHEMA``.

        Kept out of ``_SCHEMA`` so ``MemoryStore.__init__`` adds zero DDL
        statements on store open (store_open_cost).
        """
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS used_memory_reports (
                id                    INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id            TEXT    NOT NULL,
                prompt_id             TEXT,
                turn_id               TEXT,
                created_at            TEXT    NOT NULL,
                marker_present        INTEGER NOT NULL,
                reported_ids_json     TEXT    NOT NULL DEFAULT '[]',
                shown_ids_json        TEXT    NOT NULL DEFAULT '[]',
                fabricated_ids_json   TEXT    NOT NULL DEFAULT '[]',
                all_injected_reported INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_used_memory_reports_session "
            "ON used_memory_reports(session_id, created_at)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_used_memory_reports_prompt "
            "ON used_memory_reports(session_id, prompt_id)"
        )

    def _match_injection_events_for_report(
        self,
        *,
        session_id: str,
        prompt_id: str | None,
        table_exists: bool,
    ) -> list[tuple[int, str, str]]:
        """Return ``(event_id, belief_id, turn_id)`` rows for this turn."""
        if prompt_id is not None:
            rows = self._conn.execute(
                "SELECT id, belief_id, turn_id FROM injection_events "
                "WHERE session_id = ? AND turn_id = ? ORDER BY id ASC",
                (session_id, prompt_id),
            ).fetchall()
            return [(int(r[0]), str(r[1]), str(r[2])) for r in rows]

        last_report_at: str | None = None
        if table_exists:
            last_row = self._conn.execute(
                "SELECT MAX(created_at) FROM used_memory_reports "
                "WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if last_row is not None and last_row[0] is not None:
                last_report_at = str(last_row[0])

        if last_report_at is not None:
            rows = self._conn.execute(
                "SELECT id, belief_id, turn_id FROM injection_events "
                "WHERE session_id = ? AND referenced IS NULL "
                "AND injected_at > ? ORDER BY id ASC",
                (session_id, last_report_at),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT id, belief_id, turn_id FROM injection_events "
                "WHERE session_id = ? AND referenced IS NULL "
                "ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        return [(int(r[0]), str(r[1]), str(r[2])) for r in rows]

    def record_used_memory_report(
        self,
        *,
        session_id: str,
        prompt_id: str | None,
        marker_present: bool,
        reported_ids: Sequence[str],
        baseline_shown_ids: Iterable[str] = (),
        now: str | None = None,
    ) -> int | None:
        """Record an ``AELF-USED:`` capture row in ``used_memory_reports``.

        Capture-only (#1236, Core #5 Q1/Q2, r13 Q1): records compliance
        telemetry in ``used_memory_reports`` only, without updating legacy
        ``injection_events.referenced`` / ``referenced_at`` or modifying
        ``beliefs.alpha``, ``beliefs.beta``, or ``feedback_history``.

        Returns the inserted ``used_memory_reports`` rowid, or ``None`` when
        skipped (empty ``session_id``, already captured for ``(session_id,
        prompt_id)``, or neither ``marker_present`` nor matching
        ``injection_events`` exist for this turn).
        """
        if not session_id:
            return None

        table_exists = self._has_used_memory_reports_table()
        if table_exists and prompt_id is not None:
            existing = self._conn.execute(
                "SELECT 1 FROM used_memory_reports "
                "WHERE session_id = ? AND prompt_id = ? LIMIT 1",
                (session_id, prompt_id),
            ).fetchone()
            if existing is not None:
                return None

        if not marker_present:
            pre_rows = self._match_injection_events_for_report(
                session_id=session_id,
                prompt_id=prompt_id,
                table_exists=table_exists,
            )
            if not pre_rows:
                return None

        timestamp = now if now is not None else datetime.now(timezone.utc).isoformat()
        with self.transaction(immediate=True):
            self._ensure_used_memory_reports_table()
            if prompt_id is not None:
                existing = self._conn.execute(
                    "SELECT 1 FROM used_memory_reports "
                    "WHERE session_id = ? AND prompt_id = ? LIMIT 1",
                    (session_id, prompt_id),
                ).fetchone()
                if existing is not None:
                    return None

            matched_rows = self._match_injection_events_for_report(
                session_id=session_id,
                prompt_id=prompt_id,
                table_exists=True,
            )
            if not matched_rows and not marker_present:
                return None

            turn_injected_ids: list[str] = []
            seen_turn_ids: set[str] = set()
            for _eid, bid, _tid in matched_rows:
                if bid not in seen_turn_ids:
                    seen_turn_ids.add(bid)
                    turn_injected_ids.append(bid)

            reported_dedup: list[str] = []
            seen_reported: set[str] = set()
            for bid in reported_ids:
                if bid and bid not in seen_reported:
                    seen_reported.add(bid)
                    reported_dedup.append(bid)

            baseline_set = {str(bid) for bid in baseline_shown_ids if bid}
            shown_ids = list(turn_injected_ids)
            for bid in sorted(baseline_set):
                if bid not in seen_turn_ids:
                    shown_ids.append(bid)
            shown_set = seen_turn_ids | baseline_set

            fabricated_ids = [
                bid for bid in reported_dedup if bid not in shown_set
            ]
            if len(turn_injected_ids) >= 2:
                all_injected_reported = seen_turn_ids.issubset(seen_reported)
            elif not turn_injected_ids and len(shown_set) >= 2:
                all_injected_reported = shown_set.issubset(seen_reported)
            else:
                all_injected_reported = False

            matched_turn_id: str | None = (
                prompt_id
                if prompt_id is not None
                else (matched_rows[-1][2] if matched_rows else None)
            )
            cur = self._conn.execute(
                """
                INSERT INTO used_memory_reports (
                    session_id, prompt_id, turn_id, created_at,
                    marker_present, reported_ids_json, shown_ids_json,
                    fabricated_ids_json, all_injected_reported
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    prompt_id,
                    matched_turn_id,
                    timestamp,
                    1 if marker_present else 0,
                    json.dumps(reported_dedup, separators=(",", ":")),
                    json.dumps(shown_ids, separators=(",", ":")),
                    json.dumps(fabricated_ids, separators=(",", ":")),
                    1 if all_injected_reported else 0,
                ),
            )
            rowid = cur.lastrowid
            if rowid is None:
                raise RuntimeError(
                    "used_memory_reports insert returned no rowid"
                )
            return rowid

    def list_used_memory_reports(
        self, session_id: str | None = None,
    ) -> list[dict[str, object]]:
        """Return captured ``used_memory_reports`` rows, ordered by ``id`` ASC."""
        if not self._has_used_memory_reports_table():
            return []
        if session_id is None:
            rows = self._conn.execute(
                "SELECT id, session_id, prompt_id, turn_id, created_at, "
                "marker_present, reported_ids_json, shown_ids_json, "
                "fabricated_ids_json, all_injected_reported "
                "FROM used_memory_reports ORDER BY id ASC"
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT id, session_id, prompt_id, turn_id, created_at, "
                "marker_present, reported_ids_json, shown_ids_json, "
                "fabricated_ids_json, all_injected_reported "
                "FROM used_memory_reports WHERE session_id = ? "
                "ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        out: list[dict[str, object]] = []
        for r in rows:
            out.append({
                "id": int(r[0]),
                "session_id": str(r[1]),
                "prompt_id": str(r[2]) if r[2] is not None else None,
                "turn_id": str(r[3]) if r[3] is not None else None,
                "created_at": str(r[4]),
                "marker_present": bool(r[5]),
                "reported_ids": cast(list[str], json.loads(str(r[6]))),
                "shown_ids": cast(list[str], json.loads(str(r[7]))),
                "fabricated_ids": cast(list[str], json.loads(str(r[8]))),
                "all_injected_reported": bool(r[9]),
            })
        return out

    # ----- #816 belief_touches (hot-path v1) -------------------------
    #
    # Sidecar to `injection_events` (#779). Where `injection_events`
    # records every (turn × belief) inject-or-not row for the close-
    # the-loop sweeper, `belief_touches` records the *last* fire_idx
    # at which each (belief, session) pair was touched, plus the
    # event-kind bitmask. PK upsert keeps the table compact — one row
    # per (belief, session), not one per touch.
    #
    # DESIGN.md v1 (`6b40538`):
    # - INJECTION-only writes (bit 0). Other bits reserved.
    # - fire_idx is a monotonic counter, not wall-clock (#605).
    # - PK enforces per-session reset (#661 federation).
    # - No rerank consumer in v1; this table is a write-only substrate
    #   for the H3 fidelity test once R7c gates clear.
    #
    # Idempotency: `record_touch` does an INSERT ... ON CONFLICT DO
    # UPDATE — re-touching the same (belief, session) refreshes
    # `last_fire_idx` and bumps `touch_count`, OR-ing the new event
    # kind into the bitmask. The same input twice produces the same
    # row state (touch_count increments by 1 on each call).

    def record_touch(
        self,
        *,
        belief_id: str,
        session_id: str,
        fire_idx: int,
        event_kind: int,
    ) -> None:
        """Record one touch event.

        Inserts ``(belief_id, session_id)`` with ``last_fire_idx``,
        ``touch_count=1``, ``event_kinds_bitmask=event_kind``; or, on
        existing row, refreshes ``last_fire_idx`` to ``fire_idx``,
        increments ``touch_count`` by 1, and OR-s ``event_kind`` into
        the bitmask.

        Raises ``ValueError`` on empty ``belief_id`` / ``session_id``,
        a negative ``fire_idx``, or a non-positive ``event_kind``. The FK to
        ``beliefs(id)`` is enforced at write time when foreign keys
        are on (test fixtures must populate ``beliefs`` first or
        disable FK enforcement for isolated unit tests).
        """
        if not belief_id:
            raise ValueError("belief_id must be a non-empty string")
        if not session_id:
            raise ValueError("session_id must be a non-empty string")
        if fire_idx < 0:
            raise ValueError(f"fire_idx must be >= 0; got {fire_idx!r}")
        if event_kind <= 0:
            raise ValueError(
                f"event_kind must be a positive bitmask; got {event_kind!r}"
            )
        self._conn.execute(
            """
            INSERT INTO belief_touches
                (belief_id, session_id, last_fire_idx, touch_count,
                 event_kinds_bitmask)
            VALUES (?, ?, ?, 1, ?)
            ON CONFLICT(belief_id, session_id) DO UPDATE SET
                last_fire_idx = excluded.last_fire_idx,
                touch_count = belief_touches.touch_count + 1,
                event_kinds_bitmask =
                    belief_touches.event_kinds_bitmask | excluded.event_kinds_bitmask
            """,
            (belief_id, session_id, fire_idx, event_kind),
        )
        self._commit()

    def read_touch_set_in_window(
        self,
        session_id: str,
        *,
        current_fire_idx: int,
        window_k: int,
    ) -> set[str]:
        """Return the set of belief_ids touched within the window.

        A belief is in the window iff
        ``last_fire_idx >= current_fire_idx - window_k`` for the
        given ``session_id``. Boolean shape from DESIGN.md v1 §"Decay
        shape" — the lab campaign's H2 refutation locked this against
        the exponential alternative.

        Returns an empty set when ``session_id`` has no rows, when
        ``window_k`` is non-positive, or on any other input that
        produces an empty cross-section. No exception leaks for a
        missing-session caller — touch state is opportunistic
        substrate; the consumer (post-R7c) must work without it.
        """
        if window_k <= 0 or not session_id:
            return set()
        threshold = current_fire_idx - window_k
        cur = self._conn.execute(
            """
            SELECT belief_id FROM belief_touches
            WHERE session_id = ? AND last_fire_idx >= ?
            """,
            (session_id, threshold),
        )
        return {str(r["belief_id"]) for r in cur.fetchall()}

    def count_touches_for_session(self, session_id: str) -> int:
        """Number of ``belief_touches`` rows for ``session_id``.

        Read surface for ``aelf doctor --hot-path`` and the v1 test
        plan's per-session-reset property check. Returns 0 on an
        empty / unknown session.
        """
        if not session_id:
            return 0
        cur = self._conn.execute(
            "SELECT COUNT(*) AS n FROM belief_touches WHERE session_id = ?",
            (session_id,),
        )
        row = cur.fetchone()
        return int(row["n"]) if row is not None else 0

    def list_touch_sessions(self) -> list[tuple[str, int, int]]:
        """Return ``[(session_id, row_count, max_fire_idx)]`` per session.

        Ordered by ``max_fire_idx`` DESC (most-recent session first),
        with ``session_id`` as a stable tie-breaker. Surface for
        ``aelf doctor --hot-path``: gives the operator a view of how
        many beliefs each session has touched and what the latest
        fire_idx for that session is.
        """
        cur = self._conn.execute(
            """
            SELECT session_id,
                   COUNT(*) AS n,
                   COALESCE(MAX(last_fire_idx), -1) AS max_fire
            FROM belief_touches
            GROUP BY session_id
            ORDER BY max_fire DESC, session_id ASC
            """,
        )
        return [
            (str(r["session_id"]), int(r["n"]), int(r["max_fire"]))
            for r in cur.fetchall()
        ]

    def has_explicit_feedback_in_window(
        self,
        belief_id: str,
        *,
        window_start_iso: str,
        window_end_iso: str,
        retrieval_source: str,
    ) -> bool:
        """True if any feedback_history row exists for `belief_id` whose
        `created_at` falls within [window_start_iso, window_end_iso] and
        whose `source` is NOT `retrieval_source`.

        Used by the deferred-feedback sweeper to detect whether an
        explicit user correction or a contradiction-tiebreaker event
        landed during the grace window — either case cancels the
        pending implicit increment per the explicit-beats-implicit
        contract.
        """
        cur = self._conn.execute(
            """
            SELECT 1 FROM feedback_history
            WHERE belief_id = ?
              AND source != ?
              AND created_at >= ? AND created_at <= ?
            LIMIT 1
            """,
            (belief_id, retrieval_source, window_start_iso, window_end_iso),
        )
        return cur.fetchone() is not None

    def count_deferred_feedback_by_status(self) -> dict[str, int]:
        """Return a {status: count} dict over deferred_feedback_queue.

        Used by tests and `aelf doctor` to surface queue health.
        Statuses with zero rows are omitted from the dict.
        """
        cur = self._conn.execute(
            """
            SELECT status, COUNT(*) AS n
            FROM deferred_feedback_queue
            GROUP BY status
            """
        )
        return {str(r["status"]): int(r["n"]) for r in cur.fetchall()}

    def count_enqueued_deferred_feedback_in_grace(
        self, *, cutoff_iso: str
    ) -> int:
        """Count `status='enqueued'` rows whose grace window has NOT
        elapsed, i.e. `enqueued_at > cutoff_iso`.

        Counted directly rather than inferred by subtracting the swept
        page from the total. That subtraction attributes every row past
        the caller's `LIMIT` to the grace window, which is false for any
        queue larger than one page — and permanently so now that the
        sweeper is audit-only and never drains.
        """
        cur = self._conn.execute(
            """
            SELECT COUNT(*) AS n
            FROM deferred_feedback_queue
            WHERE status = 'enqueued' AND enqueued_at > ?
            """,
            (cutoff_iso,),
        )
        row = cur.fetchone()
        return int(row["n"]) if row else 0

    def purge_enqueued_deferred_feedback(self, row_ids: Sequence[int]) -> int:
        """Delete the given `status='enqueued'` queue rows; return the
        count actually removed.

        The #1162 backlog collector. Enqueuing was default-on inside
        every `retrieve()`, so stores carry six figures of pending rows
        that the audit-only sweeper can no longer act on. They are a
        record of exposure, not a pending mutation, and this drops them.

        **Takes explicit row ids rather than deleting every enqueued
        row.** The caller reports on a bounded page of the queue, and a
        destructive verb must not have wider scope than the report that
        justifies it — an unbounded delete under a report of the first
        `limit` rows would, on a six-figure queue, describe a few per
        cent of what it removed.

        Deletes in `_param_chunks`-sized batches inside one transaction:
        `limit` is user-settable, so an id list can exceed SQLite's bind
        cap and a single `IN (...)` would fail exactly when an operator
        widens the run to collect a large backlog.

        The `status = 'enqueued'` predicate is kept as a guard even
        though the ids come from a query that already filtered on it:
        `applied` and `cancelled` rows are the audit trail of sweeps
        that really did run, and no id list should be able to take one.
        Idempotent — re-deleting a removed id returns 0.
        """
        ids = list(row_ids)
        if not ids:
            return 0
        # Chunked because `limit` is user-settable and the sweeper's own
        # guidance is to raise it: one bind parameter per id would hit
        # SQLITE_LIMIT_VARIABLE_NUMBER (32,766 on this connection) and
        # turn "widen the audit to see the whole queue" into an opaque
        # `too many SQL variables`. Chunking inside the single
        # transaction, so atomicity and the audit-trail guarantee below
        # are unchanged — either every id goes or none does.
        removed = 0
        with self.transaction():
            for part in _param_chunks(ids):
                placeholders = ",".join("?" * len(part))
                cur = self._conn.execute(
                    "DELETE FROM deferred_feedback_queue "  # noqa: S608 -- placeholders are '?' repeats for chunked row_ids
                    f"WHERE status = 'enqueued' AND id IN ({placeholders})",
                    tuple(part),
                )
                removed += int(cur.rowcount or 0)
        return removed

    # --- Aggregations (used by aelf:health) ------------------------------

    def count_beliefs(self) -> int:
        cur = self._conn.execute("SELECT COUNT(*) AS n FROM beliefs")
        row = cur.fetchone()
        return int(row["n"]) if row else 0

    def count_active_beliefs(self) -> int:
        """Count active beliefs (``valid_to IS NULL``). The FTS5 mirror
        holds exactly these rows — soft-delete (#980/#1029) removes the
        FTS row but keeps the tombstoned belief row — so this, not
        ``count_beliefs()``, is the correct side of the fts-sync invariant.
        """
        cur = self._conn.execute(
            "SELECT COUNT(*) AS n FROM beliefs WHERE valid_to IS NULL"
        )
        row = cur.fetchone()
        return int(row["n"]) if row else 0

    def latest_belief_created_at(self, origins: Iterable[str]) -> str | None:
        """Most recent `created_at` among active beliefs with these origins.

        Used by the #1011 ingest-gap detector to find the newest
        conversation-derived belief (origins `agent_inferred` /
        `user_transcript`) so it can be compared against the newest turn
        in `turns.jsonl`. Returns None when no matching active belief
        exists. The returned value is the raw stored ISO string.
        """
        origin_list = list(origins)
        if not origin_list:
            return None
        cur = self._conn.execute(
            "SELECT MAX(created_at) AS ts FROM beliefs "
            "WHERE valid_to IS NULL "
            "AND origin IN (SELECT je.value FROM json_each(?) je)",
            (json.dumps(origin_list),),
        )
        row = cur.fetchone()
        ts = row["ts"] if row else None
        return ts if isinstance(ts, str) and ts else None

    def count_edges(self) -> int:
        cur = self._conn.execute("SELECT COUNT(*) AS n FROM edges")
        row = cur.fetchone()
        return int(row["n"]) if row else 0

    def _maybe_clear_retired_locks(self) -> int:
        """#1945 one-time pass: unlock every retired row still locked.

        Before #1945, `soft_delete_belief` set only `valid_to`, so
        `aelf retire --force` left the row at `lock_level = 'user'`.
        This clears `lock_level`, `locked_at` and `lock_expires_at` on
        each such row and writes one `lock:retire` audit row per row,
        stamped with the time of this pass (the retire time is the row's
        `valid_to`). Returns the number of rows unlocked.

        One-time via `SCHEMA_META_RETIRED_LOCK_CLEANUP`, and idempotent
        without it: an unlocked row no longer matches the select, so a
        rerun writes nothing. The marker saves the per-open query, since
        the fixed `soft_delete_belief` leaves no such row.

        Each row's UPDATE repeats the select's predicate and an audit row
        is written only when it matched. Two processes opening the store
        at once can both select the same rows; whichever updates a row
        second finds it already unlocked, so each row gets one
        `lock:retire` row.
        """
        if self.get_schema_meta(SCHEMA_META_RETIRED_LOCK_CLEANUP) is not None:
            return 0
        ts = datetime.now(timezone.utc).isoformat()
        due = [
            str(row["id"])
            for row in self._conn.execute(
                "SELECT id FROM beliefs "
                "WHERE valid_to IS NOT NULL AND lock_level != ?",
                (LOCK_NONE,),
            )
        ]
        cleared = [
            bid for bid in due
            if self._execute_clear_lock(
                _CLEAR_LOCK_SQL + " AND valid_to IS NOT NULL",
                (LOCK_NONE, bid, LOCK_NONE),
            ).rowcount > 0
        ]
        if cleared:
            self._conn.executemany(
                "INSERT INTO feedback_history "
                "(belief_id, valence, source, created_at) VALUES (?, 0.0, ?, ?)",
                [(bid, FEEDBACK_SOURCE_LOCK_RETIRE, ts) for bid in cleared],
            )
            for bid in cleared:
                self._bump_belief_version(bid)
        self._conn.execute(
            "INSERT OR REPLACE INTO schema_meta (key, value) VALUES (?, ?)",
            (SCHEMA_META_RETIRED_LOCK_CLEANUP, ts),
        )
        if cleared:
            self._commit_mutation()
        else:
            self._commit()
        return len(cleared)

    @staticmethod
    def _find_deleted_ingest_belief_ids(
        row: sqlite3.Row,
        *,
        live_ids: set[str],
        live_hashes: set[str],
    ) -> list[str] | None:
        """Return deleted belief ids if `row` belongs to deleted beliefs (not #219 merged)."""
        raw_text = str(row["raw_text"])
        db_blob = row["derived_belief_ids"]
        if not raw_text or not isinstance(db_blob, str) or not db_blob:
            return None
        try:
            parsed_ids = json.loads(db_blob)
        except (json.JSONDecodeError, TypeError):
            return None
        if not isinstance(parsed_ids, list) or not parsed_ids:
            return None
        names = [str(i) for i in cast(list[object], parsed_ids)]
        if any(bid in live_ids for bid in names):
            return None
        text_sha = hashlib.sha256(
            raw_text.encode("utf-8", errors="surrogatepass")
        ).hexdigest()
        if text_sha in live_hashes:
            return None
        if str(row["source_kind"]) == INGEST_SOURCE_GIT:
            norm = " ".join(raw_text.split()).lower()
            git_sha = hashlib.sha256(
                norm.encode("utf-8", errors="surrogatepass")
            ).hexdigest()
            if git_sha in live_hashes:
                return None
        return names

    @staticmethod
    def _has_live_derived_edge(edge_blob: object, live_ids: set[str]) -> bool:
        """True if `edge_blob` references a live `EDGE_DERIVED_FROM` target."""
        if not isinstance(edge_blob, str) or not edge_blob:
            return False
        try:
            ep = json.loads(edge_blob)
        except (json.JSONDecodeError, TypeError):
            return False
        if not isinstance(ep, list):
            return False
        for item in cast(list[object], ep):
            if not isinstance(item, list):
                continue
            elem = cast(list[object], item)
            if (
                len(elem) == 3
                and str(elem[2]) == EDGE_DERIVED_FROM
                and str(elem[1]) in live_ids
            ):
                return True
        return False

    @classmethod
    def _extract_unreferenced_prior_text(
        cls,
        row: sqlite3.Row,
        *,
        live_ids: set[str],
        live_hashes: set[str],
    ) -> str | None:
        """Return deleted `derived_from.prior_text` from `row`, or None if still live."""
        raw_meta_blob = row["raw_meta"]
        if (
            not isinstance(raw_meta_blob, str)
            or '"derived_from"' not in raw_meta_blob
        ):
            return None
        try:
            parsed_meta = json.loads(raw_meta_blob)
        except (json.JSONDecodeError, TypeError):
            return None
        if not isinstance(parsed_meta, dict):
            return None
        df = cast(dict[str, object], parsed_meta).get("derived_from")
        if not isinstance(df, dict):
            return None
        prior = cast(dict[str, object], df).get("prior_text")
        if not isinstance(prior, str) or not prior:
            return None
        prior_sha = hashlib.sha256(
            prior.encode("utf-8", errors="surrogatepass")
        ).hexdigest()
        if prior_sha in live_hashes:
            return None
        if cls._has_live_derived_edge(row["derived_edge_ids"], live_ids):
            return None
        return prior

    def _apply_pre_1946_purge_writes(
        self,
        *,
        ts: str,
        purge_rows: list[tuple[str, str]],
        log_updates: list[tuple[str, str | None, str]],
        edge_updates: list[tuple[str | None, str, str, str]],
    ) -> None:
        """Execute transactional purges, redactions, FTS rebuild, and vacuum."""
        prior_secure_delete = self._set_secure_delete(True)
        try:
            with self._conn:
                if purge_rows:
                    purge_params = [
                        (
                            json.dumps(
                                {
                                    INGEST_META_PURGED_AT: ts,
                                    INGEST_META_PURGED_SHA256: hashlib.sha256(
                                        rt.encode("utf-8", errors="surrogatepass")
                                    ).hexdigest(),
                                }
                            ),
                            lid,
                        )
                        for lid, rt in purge_rows
                    ]
                    self._conn.executemany(
                        "UPDATE ingest_log SET raw_text = '', raw_meta = ? "
                        "WHERE id = ? AND raw_text != ''",
                        purge_params,
                    )
                if log_updates:
                    self._conn.executemany(
                        "UPDATE ingest_log SET raw_meta = ?, derived_edge_ids = ? "
                        "WHERE id = ?",
                        log_updates,
                    )
                if edge_updates:
                    self._conn.executemany(
                        "UPDATE edges SET anchor_text = ? "
                        "WHERE src = ? AND dst = ? AND type = ?",
                        edge_updates,
                    )
                self._conn.execute(
                    "INSERT INTO beliefs_fts(beliefs_fts) VALUES('rebuild')"
                )
                self._conn.execute(
                    "UPDATE schema_meta SET value = CAST(value AS INTEGER) + 1 "
                    "WHERE key = ?",
                    (SCHEMA_META_STORE_GENERATION,),
                )
                self._conn.execute(
                    "INSERT OR REPLACE INTO schema_meta (key, value) VALUES (?, ?)",
                    (SCHEMA_META_INGEST_DELETE_SCRUB_COMPLETE, ts),
                )
            self._unlink_bm25f_sidecar()
            if self._txn_depth == 0 and not self._conn.in_transaction:
                self._vacuum_and_checkpoint_after_delete()
        finally:
            self._restore_secure_delete(prior_secure_delete)

    def _maybe_purge_pre_1946_ingest_text(self) -> int:
        """#1984 one-time pass: clear log rows whose beliefs were deleted before #1946.

        Runs all reads before opening any write transaction so hooks are not
        blocked behind a long scan on 20,000-belief stores. Preserves rows
        whose `derived_belief_ids` name a #219 content-hash dedup merged id
        whose text still lives in `beliefs`, preserves any text contained in
        a live belief (including as part of a longer belief), and redacts
        deleted text from neighbor `derived_from.prior_text`, `derived_edge_ids`,
        and `edges.anchor_text`.
        """
        if self.get_schema_meta(SCHEMA_META_INGEST_DELETE_SCRUB_COMPLETE) is not None:
            return 0

        ts = datetime.now(timezone.utc).isoformat()
        live_ids: set[str] = set()
        live_hashes: set[str] = set()
        live_contents: list[str] = []
        for brow in self._conn.execute(
            "SELECT id, content, content_hash FROM beliefs"
        ):
            live_ids.add(str(brow["id"]))
            live_hashes.add(str(brow["content_hash"]))
            live_contents.append(str(brow["content"]))

        log_rows = self._conn.execute(
            "SELECT id, source_kind, raw_text, raw_meta, derived_belief_ids, derived_edge_ids "
            "FROM ingest_log "
            "WHERE (raw_text != '' AND derived_belief_ids IS NOT NULL) "
            "   OR (raw_meta IS NOT NULL AND instr(raw_meta, '\"derived_from\"') > 0) "
            "   OR (derived_edge_ids IS NOT NULL AND derived_edge_ids != '[]')"
        ).fetchall()

        purge_rows: list[tuple[str, str]] = []
        purge_ids_set: set[str] = set()
        deleted_belief_ids: set[str] = set()
        candidate_texts_set: set[str] = set()

        for row in log_rows:
            row_id = str(row["id"])
            raw_text = str(row["raw_text"])
            deleted_names = self._find_deleted_ingest_belief_ids(
                row, live_ids=live_ids, live_hashes=live_hashes,
            )
            if deleted_names is not None:
                purge_rows.append((row_id, raw_text))
                purge_ids_set.add(row_id)
                deleted_belief_ids.update(deleted_names)
                candidate_texts_set.add(raw_text)
                continue
            prior = self._extract_unreferenced_prior_text(
                row, live_ids=live_ids, live_hashes=live_hashes,
            )
            if prior is not None:
                candidate_texts_set.add(prior)

        surviving_log_rows = [
            r for r in log_rows if str(r["id"]) not in purge_ids_set
        ]
        candidate_texts = sorted(candidate_texts_set)
        active_texts: list[str] = []
        if candidate_texts:
            live_matched = _StringScrubber(candidate_texts).matched_texts(
                live_contents
            )
            active_texts = [t for t in candidate_texts if t not in live_matched]

        scrubber = _StringScrubber(active_texts) if active_texts else None
        log_updates, edge_updates = self._plan_neighbor_scrubs(
            deleted_ids=deleted_belief_ids,
            scrubber=scrubber,
            live_ids=live_ids,
            log_rows=surviving_log_rows,
        )

        if not (purge_rows or log_updates or edge_updates):
            self._conn.execute(
                "INSERT OR REPLACE INTO schema_meta (key, value) VALUES (?, ?)",
                (SCHEMA_META_INGEST_DELETE_SCRUB_COMPLETE, ts),
            )
            self._commit()
            return 0

        self._apply_pre_1946_purge_writes(
            ts=ts,
            purge_rows=purge_rows,
            log_updates=log_updates,
            edge_updates=edge_updates,
        )
        return len(purge_rows) + len(log_updates) + len(edge_updates)

    def sweep_expired_locks(self, *, now: str | None = None) -> int:
        """Flip every due time-boxed lock to `lock_level='none'`.

        Returns the number of rows flipped. Idempotent: a second call
        matches nothing, because the rows it flipped no longer satisfy
        `lock_level = 'user'`.

        This is how #1314 materializes expiry, and the alternative was
        explicitly rejected. Adding
        `AND (lock_expires_at IS NULL OR lock_expires_at > :now)` to the
        lock predicates would mean getting ~15 call sites right and
        keeping them right — and `list_speculative_beliefs` (the issue
        calls it `list_unlocked_beliefs`; no such method exists, but the
        argument holds against the one that does) selects
        `lock_level = 'none'` and is the *complement* of
        `list_locked_beliefs`, so a `now`-aware predicate applied to one
        and not the other drops an expired lock out of both tiers and
        makes it invisible to L0 and L1 alike.
        After this sweep every existing `lock_level` read is correct
        unchanged. Read-only paths that open ``mode=ro`` without
        running this sweep (such as ``statusline._count_badges``) must
        therefore apply the expiry predicate on *both* ``L0`` and ``L1``
        as exact complements, for the same reason: applying it on only
        one side would drop an expired lock out of both tiers.

        Three properties the tests pin, each deliberate:

        * `origin` is untouched. The belief *was* user-asserted; only
          its injection privilege expired. Rewriting origin here would
          reproduce the autolock origin-laundering defect.
        * `lock_expires_at` and `locked_at` are retained, as the audit
          trace of why this belief is now unlocked.
        * one `lock:expire` audit row per flip, in the table
          `aelf unlock` writes to, so `aelf feed` shows the transition.

        Read-first, and index-backed: on a store with nothing due this
        is one index probe and takes no write lock. See
        `idx_beliefs_lock_expiry` for the measurement that made the
        index non-optional.
        """
        ts = now if now is not None else datetime.now(timezone.utc).isoformat()
        due = [
            str(row["id"])
            for row in self._conn.execute(
                "SELECT id FROM beliefs "
                "WHERE lock_expires_at IS NOT NULL "
                "  AND lock_expires_at <= ? "
                "  AND lock_level = ?",
                (ts, LOCK_USER),
            )
        ]
        if not due:
            return 0
        # Flip `lock_level` and clear `lock_trigger` / `lock_project` (#2043, #1959)
        # so re-locking an expired lock without those flags does not resurrect
        # old filters; `locked_at` and `lock_expires_at` stay as the audit trace.
        self._execute_clear_lock(
            "UPDATE beliefs SET lock_level = ?, lock_trigger = NULL, lock_project = NULL "
            "WHERE id IN (SELECT je.value FROM json_each(?) je)",
            (LOCK_NONE, json.dumps(due)),
        )
        self._conn.executemany(
            "INSERT INTO feedback_history "
            "(belief_id, valence, source, created_at) VALUES (?, 0.0, ?, ?)",
            [(bid, FEEDBACK_SOURCE_LOCK_EXPIRE, ts) for bid in due],
        )
        for bid in due:
            self._bump_belief_version(bid)
        self._conn.execute(
            "INSERT OR REPLACE INTO schema_meta (key, value) VALUES (?, ?)",
            (SCHEMA_META_LOCK_SWEEP_AT, ts),
        )
        self._conn.execute(
            "INSERT OR REPLACE INTO schema_meta (key, value) VALUES (?, ?)",
            (SCHEMA_META_LOCK_SWEEP_COUNT, str(len(due))),
        )
        self._commit_mutation()
        return len(due)

    def last_lock_sweep(self) -> tuple[str, int] | None:
        """`(iso_timestamp, count)` of the most recent sweep that flipped
        at least one lock, or None if no lock has ever expired here.

        Sweeps that flip nothing deliberately write no marker — see
        `SCHEMA_META_LOCK_SWEEP_AT` — so this is "the last sweep that did
        something", not "the last sweep".
        """
        rows = {
            str(r["key"]): str(r["value"])
            for r in self._conn.execute(
                "SELECT key, value FROM schema_meta WHERE key IN (?, ?)",
                (SCHEMA_META_LOCK_SWEEP_AT, SCHEMA_META_LOCK_SWEEP_COUNT),
            )
        }
        at = rows.get(SCHEMA_META_LOCK_SWEEP_AT)
        raw = rows.get(SCHEMA_META_LOCK_SWEEP_COUNT)
        if at is None or raw is None:
            return None
        try:
            return (at, int(raw))
        except ValueError:
            return None

    def list_expiring_locks(self, *, before: str) -> list[Belief]:
        """Active user-locks whose expiry falls at or before `before`.

        Feeds the `aelf doctor` warning. Ordered soonest-first so the
        most urgent line is the first one read.
        """
        rows = self._conn.execute(
            "SELECT * FROM beliefs "
            "WHERE lock_expires_at IS NOT NULL "
            "  AND lock_expires_at <= ? "
            "  AND lock_level = ? "
            "  AND valid_to IS NULL "
            "ORDER BY lock_expires_at ASC, id ASC",
            (before, LOCK_USER),
        ).fetchall()
        return [_row_to_belief(r) for r in rows]

    def count_locked(self) -> int:
        """Count active locks, with the filter `list_locked_beliefs` uses.

        #1945: without `valid_to IS NULL` this counted retired rows that
        `aelf locked` does not list.
        """
        cur = self._conn.execute(
            "SELECT COUNT(*) AS n FROM beliefs "
            "WHERE lock_level != 'none' AND valid_to IS NULL"
        )
        row = cur.fetchone()
        return int(row["n"]) if row else 0

    def alpha_beta_pairs(self) -> list[tuple[float, float]]:
        """Return every belief's (alpha, beta) for aggregate computation.

        Used by health.py to compute confidence mean / median and mass
        mean. Memory-bound at large scale (~16 bytes per belief); for
        v1.0 acceptable at the realistic 10^4-10^5 scale. Streams via
        sqlite cursor rather than fetchall to keep peak memory linear.
        """
        cur = self._conn.execute("SELECT alpha, beta FROM beliefs")
        return [(float(r["alpha"]), float(r["beta"])) for r in cur.fetchall()]

    def count_credal_gap(self) -> int:
        """Count beliefs that have never received feedback (#1894).

        Counts beliefs with no `feedback_history` row. If a minimal or
        pre-feedback store lacks the `feedback_history` table, falls back
        to counting beliefs whose `(alpha, beta)` equals the source-adjusted
        prior from `get_source_adjusted_prior` for their `type` and `origin`.
        """
        try:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM beliefs b "
                "WHERE NOT EXISTS ("
                "  SELECT 1 FROM feedback_history fh WHERE fh.belief_id = b.id"
                ")"
            ).fetchone()
            return int(row["n"]) if row else 0
        except sqlite3.OperationalError as exc:
            if "feedback_history" not in str(exc).lower():
                raise
            from aelfrice.classification_core import (
                USER_SOURCE,
                get_source_adjusted_prior,
            )

            cur = self._conn.execute(
                "SELECT alpha, beta, type, origin FROM beliefs"
            )
            count = 0
            for r in cur.fetchall():
                origin = str(r["origin"]) if r["origin"] is not None else ""
                source = (
                    USER_SOURCE
                    if origin in (
                        ORIGIN_USER_STATED,
                        ORIGIN_USER_VALIDATED,
                        ORIGIN_USER_TRANSCRIPT,
                    )
                    else "agent"
                )
                prior_a, prior_b = get_source_adjusted_prior(
                    str(r["type"]), source
                )
                if math.isclose(
                    float(r["alpha"]), prior_a, abs_tol=1e-9
                ) and math.isclose(float(r["beta"]), prior_b, abs_tol=1e-9):
                    count += 1
            return count

    def list_locked_beliefs(self) -> list[Belief]:
        """All beliefs with lock_level != 'none', ordered by locked_at DESC.

        Used by the L0 retrieval layer: locked beliefs are user-asserted
        ground truth and auto-load above any keyword-search results.
        """
        cur = self._conn.execute(
            """
            SELECT b.*,
                   (SELECT COUNT(*) FROM belief_corroborations bc
                    WHERE bc.belief_id = b.id) AS corroboration_count
            FROM beliefs b
            WHERE b.lock_level != 'none'
              AND b.valid_to IS NULL
            ORDER BY b.locked_at DESC, b.id ASC
            """
        )
        return [_row_to_belief(r) for r in cur.fetchall()]

    @staticmethod
    def _row_to_trigger_proposal(row: sqlite3.Row) -> LockTriggerProposal:
        return LockTriggerProposal(
            id=str(row["id"]),
            belief_id=row["belief_id"],
            statement=str(row["statement"]),
            trigger_json=str(row["trigger_json"]),
            proposed_by=str(row["proposed_by"]),
            session_id=row["session_id"],
            created_at=str(row["created_at"]),
            status=str(row["status"]),
            resolved_at=row["resolved_at"],
        )

    def create_trigger_proposal(
        self,
        *,
        statement: str,
        trigger_json: str,
        belief_id: str | None = None,
        proposed_by: str = "agent",
        session_id: str | None = None,
        created_at: str | None = None,
    ) -> LockTriggerProposal:
        """Record a proposed lock trigger awaiting user approval (#2043)."""
        self._ensure_lock_trigger_proposals_table()
        ts = created_at or datetime.now(timezone.utc).isoformat()
        pid = ulid().lower()
        self._conn.execute(
            """
            INSERT INTO lock_trigger_proposals (
                id, belief_id, statement, trigger_json,
                proposed_by, session_id, created_at, status, resolved_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)
            """,
            (
                pid, belief_id, statement, trigger_json,
                proposed_by, session_id, ts, TRIGGER_PROPOSAL_PENDING,
            ),
        )
        self._commit()
        return LockTriggerProposal(
            id=pid,
            belief_id=belief_id,
            statement=statement,
            trigger_json=trigger_json,
            proposed_by=proposed_by,
            session_id=session_id,
            created_at=ts,
            status=TRIGGER_PROPOSAL_PENDING,
            resolved_at=None,
        )

    def create_trigger_proposal_if_new(
        self,
        *,
        statement: str,
        trigger_json: str,
        belief_id: str | None = None,
        proposed_by: str = "auto",
        session_id: str | None = None,
        created_at: str | None = None,
    ) -> LockTriggerProposal | None:
        """Record a proposed lock trigger unless already pending or previously decided.

        Returns ``None`` (without writing) when:
        - a ``pending`` proposal already exists for ``belief_id`` (or for
          ``statement`` when ``belief_id`` is None), or
        - an identical ``(belief_id, trigger_json)`` (or
          ``(statement, trigger_json)``) proposal was already recorded in any
          status (``pending``, ``approved``, or ``rejected``), so rejected
          suggestions are never re-proposed.
        """
        self._ensure_lock_trigger_proposals_table()
        ts = created_at or datetime.now(timezone.utc).isoformat()
        pid = ulid().lower()
        with self.transaction(immediate=True):
            if belief_id is not None:
                existing = self._conn.execute(
                    "SELECT 1 FROM lock_trigger_proposals "
                    "WHERE (belief_id = ? OR (belief_id IS NULL AND statement = ?)) "
                    "AND (status = ? OR trigger_json = ?) "
                    "LIMIT 1",
                    (belief_id, statement, TRIGGER_PROPOSAL_PENDING, trigger_json),
                ).fetchone()
            else:
                existing = self._conn.execute(
                    "SELECT 1 FROM lock_trigger_proposals "
                    "WHERE belief_id IS NULL AND statement = ? "
                    "AND (status = ? OR trigger_json = ?) "
                    "LIMIT 1",
                    (statement, TRIGGER_PROPOSAL_PENDING, trigger_json),
                ).fetchone()
            if existing is not None:
                return None
            self._conn.execute(
                """
                INSERT INTO lock_trigger_proposals (
                    id, belief_id, statement, trigger_json,
                    proposed_by, session_id, created_at, status, resolved_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)
                """,
                (
                    pid, belief_id, statement, trigger_json,
                    proposed_by, session_id, ts, TRIGGER_PROPOSAL_PENDING,
                ),
            )
        return LockTriggerProposal(
            id=pid,
            belief_id=belief_id,
            statement=statement,
            trigger_json=trigger_json,
            proposed_by=proposed_by,
            session_id=session_id,
            created_at=ts,
            status=TRIGGER_PROPOSAL_PENDING,
            resolved_at=None,
        )

    def count_pending_trigger_proposals(self) -> int:
        """Count pending trigger proposals without creating the table if absent."""
        try:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM lock_trigger_proposals WHERE status = ?",
                (TRIGGER_PROPOSAL_PENDING,),
            ).fetchone()
        except sqlite3.OperationalError as exc:
            if "no such table" in str(exc).lower():
                return 0
            raise
        return int(row[0]) if row is not None else 0

    def get_trigger_proposal(
        self, proposal_id: str,
    ) -> LockTriggerProposal | None:
        """Fetch one trigger proposal by id, or None if absent."""
        try:
            row = self._conn.execute(
                "SELECT * FROM lock_trigger_proposals WHERE id = ?",
                (proposal_id,),
            ).fetchone()
        except sqlite3.OperationalError as exc:
            if "no such table" in str(exc).lower():
                return None
            raise
        return self._row_to_trigger_proposal(row) if row is not None else None

    def list_trigger_proposals(
        self, *, status: str | None = TRIGGER_PROPOSAL_PENDING,
    ) -> list[LockTriggerProposal]:
        """List trigger proposals, optionally filtered by status."""
        if status is not None and status not in TRIGGER_PROPOSAL_STATUSES:
            raise ValueError(
                f"invalid proposal status {status!r}; "
                f"must be one of {sorted(TRIGGER_PROPOSAL_STATUSES)}"
            )
        try:
            if status is None:
                cur = self._conn.execute(
                    "SELECT * FROM lock_trigger_proposals "
                    "ORDER BY created_at DESC, id ASC"
                )
            else:
                cur = self._conn.execute(
                    "SELECT * FROM lock_trigger_proposals WHERE status = ? "
                    "ORDER BY created_at DESC, id ASC",
                    (status,),
                )
        except sqlite3.OperationalError as exc:
            if "no such table" in str(exc).lower():
                return []
            raise
        return [self._row_to_trigger_proposal(r) for r in cur.fetchall()]

    def find_pending_trigger_proposals(
        self, target: str,
    ) -> list[LockTriggerProposal]:
        """Find pending proposals matching id, id prefix, belief_id, or statement."""
        pending = self.list_trigger_proposals(status=TRIGGER_PROPOSAL_PENDING)
        exact_id = [p for p in pending if p.id == target]
        if exact_id:
            return exact_id
        prefix_id = [p for p in pending if p.id.startswith(target)]
        if prefix_id:
            return prefix_id
        by_belief = [p for p in pending if p.belief_id == target]
        if by_belief:
            return by_belief
        return [p for p in pending if p.statement == target]

    def resolve_trigger_proposal(
        self,
        proposal_id: str,
        *,
        status: str,
        resolved_at: str | None = None,
        belief_id: str | None = None,
    ) -> bool:
        """Transition a pending proposal to approved or rejected."""
        if status not in TRIGGER_PROPOSAL_STATUSES or status == TRIGGER_PROPOSAL_PENDING:
            raise ValueError(f"invalid resolution status {status!r}")
        ts = resolved_at or datetime.now(timezone.utc).isoformat()
        try:
            if belief_id is not None:
                cur = self._conn.execute(
                    "UPDATE lock_trigger_proposals "
                    "SET status = ?, resolved_at = ?, belief_id = ? "
                    "WHERE id = ? AND status = ?",
                    (status, ts, belief_id, proposal_id, TRIGGER_PROPOSAL_PENDING),
                )
            else:
                cur = self._conn.execute(
                    "UPDATE lock_trigger_proposals "
                    "SET status = ?, resolved_at = ? "
                    "WHERE id = ? AND status = ?",
                    (status, ts, proposal_id, TRIGGER_PROPOSAL_PENDING),
                )
        except sqlite3.OperationalError as exc:
            if "no such table" in str(exc).lower():
                return False
            raise
        self._commit()
        return cur.rowcount > 0

    def list_speculative_beliefs(
        self,
        *,
        origin_filter: str | None = None,
        limit: int | None = None,
    ) -> list["Belief"]:
        """Active beliefs with lock_level = 'none', sorted by alpha DESC.

        These are the L1 (non-user-locked) beliefs: agent-inferred,
        wonder-generated, document-ingested, etc. Complementary to
        list_locked_beliefs(), which returns the L0 user-asserted tier.

        Args:
            origin_filter: if given, restrict to beliefs with this exact
                origin tag (e.g. 'agent_inferred', 'speculative').
            limit: cap the result count. When None all matching rows
                are returned; callers can also slice afterwards but
                passing it here lets the DB do the work.
        """
        # Build the query from static fragments (no interpolation of caller
        # input into the SQL text) so the static-analysis pass that flags
        # f-string SQL doesn't fire. All caller-supplied values go through
        # the parameterised ? placeholders.
        params: list[object] = []
        sql_parts: list[str] = [
            "SELECT b.*, "
            "(SELECT COUNT(*) FROM belief_corroborations bc "
            "WHERE bc.belief_id = b.id) AS corroboration_count "
            "FROM beliefs b "
            "WHERE b.lock_level = 'none' AND b.valid_to IS NULL",
        ]
        if origin_filter is not None:
            sql_parts.append("AND b.origin = ?")
            params.append(origin_filter)
        sql_parts.append("ORDER BY b.alpha DESC, b.id ASC")
        if limit is not None:
            sql_parts.append("LIMIT ?")
            params.append(limit)
        cur = self._conn.execute(" ".join(sql_parts), params)
        return [_row_to_belief(r) for r in cur.fetchall()]

    def find_orphan_beliefs(self, *, max_n: int | None = None) -> list[Belief]:
        """Return beliefs that have no classified type and no feedback signal.

        Orphan definition (two signals, both must be true):
          1. type = 'unknown' OR type IS NULL — never successfully typed by
             onboard or ingest.
          2. alpha + beta <= 2 — never received any feedback event
             (the default prior is alpha=1, beta=1, sum=2; any feedback
             pushes the sum above 2).

        Additional signals (entity_index miss, zero non-CONTAINS edges) are
        planned as future extensions once #143 and edge-type auditing land.

        `max_n` caps the result set. When None, all orphans are returned.
        Callers that want a per-run limit (--max N on the CLI) pass it here
        rather than slicing afterwards, so the SQL does the limiting.
        """
        cur = self._conn.execute(
            """
            SELECT * FROM beliefs
            WHERE (type = 'unknown' OR type IS NULL)
              AND (alpha + beta) <= 2
            ORDER BY created_at ASC
            LIMIT ?
            """,
            (-1 if max_n is None else int(max_n),),
        )
        return [_row_to_belief(r) for r in cur.fetchall()]

    def find_promotable_snapshots(
        self, *, min_corroborations: int = 3, min_sessions: int = 2,
        max_n: int | None = None,
    ) -> list[Belief]:
        """Return snapshot beliefs eligible for promotion to ``fact``.

        Per docs/design/historical/belief_retention_class.md §4 the promotion rule is:

          retention_class = 'snapshot'
          AND origin != 'speculative'
          AND COUNT(corroborations) >= min_corroborations
          AND COUNT(DISTINCT corroborations.session_id) >= min_sessions
          AND no CONTRADICTS edge touches the belief

        ``origin != 'speculative'`` keeps phantoms out of the count-driven
        retention promotion (#1132). Phantoms ingest with
        ``retention_class='snapshot'`` (``wonder_ingest``), so without this
        guard a corroborated phantom would be flipped to ``retention_class
        ='fact'`` on a pure corroboration count — the exact trigger shape the
        ratified #229 rule rejects on the origin axis. Phantom durability, like
        phantom trust promotion, routes only through explicit acknowledgment
        (``aelf validate`` / lock-match, #550). Retention and origin stay
        orthogonal, but neither advances a speculative belief on a count alone.

        ``session_id`` may be NULL on legacy corroboration rows (#192 T3
        backfill not yet landed). NULLs are excluded from the distinct
        count rather than treated as a single anonymous session — that
        avoids letting one un-attributed re-ingest masquerade as
        cross-session reuse.

        ``max_n`` caps the result set; the SQL does the limiting so a
        large store doesn't materialize the full candidate list.
        """
        cur = self._conn.execute(
            f"""
            SELECT b.* FROM beliefs b
            JOIN (
                SELECT belief_id,
                       COUNT(*) AS n_corr,
                       COUNT(DISTINCT session_id) AS n_sess
                FROM belief_corroborations
                GROUP BY belief_id
            ) bc ON bc.belief_id = b.id
            JOIN ({_CORROBORATION_EPISODES_SQL}) ep ON ep.belief_id = b.id
            WHERE b.retention_class = 'snapshot'
              AND b.origin != ?
              AND bc.n_corr >= ?
              AND bc.n_sess >= ?
              AND ep.episodes >= ?
              AND NOT EXISTS (
                  SELECT 1 FROM edges e
                  WHERE (e.src = b.id OR e.dst = b.id) AND e.type = 'CONTRADICTS' AND {_E_EDGE_IN_USE}
              )
            ORDER BY b.created_at ASC
            LIMIT ?
            """,  # noqa: S608 -- interpolates constants _CORROBORATION_EPISODES_SQL and _E_EDGE_IN_USE
            (ORIGIN_SPECULATIVE, int(min_corroborations), int(min_sessions),
             CORROBORATION_MIN_EPISODES, -1 if max_n is None else int(max_n)),
        )
        return [_row_to_belief(r) for r in cur.fetchall()]

    def find_promotable_phantoms(
        self, *, min_corroborations: int = 3, min_sessions: int = 2,
        max_n: int | None = None,
    ) -> list[Belief]:
        """Return live phantoms that have accumulated enough corroboration to
        be worth surfacing as a *promotion opportunity* (#1132 Q2).

        The predicate mirrors ``find_promotable_snapshots`` but selects the
        opposite population — speculative-origin beliefs — and adds a liveness
        filter:

          origin = 'speculative'
          AND valid_to IS NULL            (not GC'd by wonder_gc)
          AND COUNT(corroborations) >= min_corroborations
          AND COUNT(DISTINCT corroborations.session_id) >= min_sessions
          AND no CONTRADICTS edge touches the belief

        This is a **read-only detector**. It does NOT promote — under the
        ratified #229 rule a phantom's origin advances only through explicit
        user acknowledgment (``aelf validate`` / lock-match #550), and a
        corroboration count is explicitly a non-trigger for that write. The
        promotion-opportunity note built on this method surfaces the candidate
        for the user to validate; it never flips origin itself.

        ``session_id`` NULLs are excluded from the distinct-session count
        (same rationale as ``find_promotable_snapshots``). Results are ordered
        deterministically by ``created_at`` so the same store always surfaces
        the same candidate ordering; ``max_n`` caps the set in SQL.
        """
        cur = self._conn.execute(
            f"""
            SELECT b.* FROM beliefs b
            JOIN (
                SELECT belief_id,
                       COUNT(*) AS n_corr,
                       COUNT(DISTINCT session_id) AS n_sess
                FROM belief_corroborations
                GROUP BY belief_id
            ) bc ON bc.belief_id = b.id
            JOIN ({_CORROBORATION_EPISODES_SQL}) ep ON ep.belief_id = b.id
            WHERE b.origin = ?
              AND b.valid_to IS NULL
              AND bc.n_corr >= ?
              AND bc.n_sess >= ?
              AND ep.episodes >= ?
              AND NOT EXISTS (
                  SELECT 1 FROM edges e
                  WHERE (e.src = b.id OR e.dst = b.id) AND e.type = 'CONTRADICTS' AND {_E_EDGE_IN_USE}
              )
            ORDER BY b.created_at ASC
            LIMIT ?
            """,  # noqa: S608 -- interpolates constants _CORROBORATION_EPISODES_SQL and _E_EDGE_IN_USE
            (ORIGIN_SPECULATIVE, int(min_corroborations), int(min_sessions),
             CORROBORATION_MIN_EPISODES, -1 if max_n is None else int(max_n)),
        )
        return [_row_to_belief(r) for r in cur.fetchall()]

    def evidence_promotion_candidates(
        self, ids: Sequence[str] | None = None,
    ) -> list[Belief]:
        """Phantoms that could be promoted on evidence (#1650): live,
        unlocked, with no CONTRADICTS edge, no negative-valence
        feedback, and no earlier ``aelf demote`` of an automatic promotion
        (that undo is a veto). Ordered by ``created_at`` then ``id``.

        ``ids`` limits the result to those belief ids. Wonder GC (#1658)
        passes its candidates, so its guard applies these same gates.

        The evidence rule itself is
        :func:`aelfrice.phantom_promotion_opportunity.find_evidence_promotable_phantoms`.
        """
        ids_json = None if ids is None else json.dumps(list(ids))
        return [_row_to_belief(r) for r in self._conn.execute(
            f"""
            SELECT b.* FROM beliefs b
            WHERE b.origin = ? AND b.valid_to IS NULL AND b.lock_level != ?
              AND (? IS NULL OR b.id IN (SELECT je.value FROM json_each(?) je))
              AND NOT EXISTS (
                  SELECT 1 FROM edges e
                  WHERE (e.src = b.id OR e.dst = b.id) AND e.type = 'CONTRADICTS' AND {_E_EDGE_IN_USE})
              AND NOT EXISTS (
                  SELECT 1 FROM feedback_history f
                  WHERE f.belief_id = b.id AND f.valence < 0)
              AND NOT EXISTS (
                  SELECT 1 FROM feedback_history f
                  WHERE f.belief_id = b.id AND f.source = ?)
            ORDER BY b.created_at ASC, b.id ASC
            """,  # noqa: S608 -- interpolates constant predicate _E_EDGE_IN_USE
            (ORIGIN_SPECULATIVE, LOCK_USER, ids_json, ids_json,
             _SOURCE_REVERT_EVIDENCE),
        ).fetchall()]

    def user_corroborations(
        self, belief_id: str,
    ) -> list[tuple[str | None, str]]:
        """User-spoken transcript corroborations on one belief (#1650)."""
        return [
            (r[0], str(r[1])) for r in self._conn.execute(
                "SELECT session_id, ingested_at FROM belief_corroborations "
                "WHERE belief_id = ? AND source_type = ? AND speaker = ?",
                (belief_id, CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
                 CORROBORATION_SPEAKER_USER),
            ).fetchall()
        ]

    def restatement_events(
        self, text: str, *, exclude_id: str,
    ) -> list[tuple[str | None, str]]:
        """``(session_id, timestamp)`` for each time you typed ``text`` (#1650).

        Found through the indexed ``content_hash`` (the SHA-256 of the
        exact text, as ingest computes it). ``text`` comes from
        :func:`aelfrice.ingest.stored_sentences`, which already trims it the
        way ingest does.
        Each live same-text belief other than ``exclude_id`` contributes
        its user-spoken corroborations, and its own creation when you
        typed it (``user_transcript``). A belief with negative feedback or
        a CONTRADICTS edge contributes nothing.
        """
        twins = self._conn.execute(
            f"""
            SELECT t.id, t.origin, t.session_id, t.created_at FROM beliefs t
            WHERE t.content_hash = ?
              AND t.valid_to IS NULL AND t.id != ?
              AND NOT EXISTS (
                  SELECT 1 FROM edges e
                  WHERE (e.src = t.id OR e.dst = t.id) AND e.type = 'CONTRADICTS' AND {_E_EDGE_IN_USE})
              AND NOT EXISTS (
                  SELECT 1 FROM feedback_history f
                  WHERE f.belief_id = t.id AND f.valence < 0)
            """,  # noqa: S608 -- interpolates constant predicate _E_EDGE_IN_USE
            (hashlib.sha256(text.encode("utf-8")).hexdigest(), exclude_id),
        ).fetchall()
        events: list[tuple[str | None, str]] = []
        for tid, origin, sid, created in twins:
            if origin == ORIGIN_USER_TRANSCRIPT:
                events.append((sid, str(created)))
            events.extend(self.user_corroborations(str(tid)))
        return events

    def set_retention_class(self, belief_id: str, retention_class: str) -> None:
        """Targeted update of a belief's ``retention_class``.

        Phase-3 promotion writes through this rather than ``update_belief``
        to avoid the full-row rewrite (including the FTS5 delete/insert and
        entity re-extraction) that ``update_belief`` performs on every call
        — even though ``update_belief`` does also carry ``retention_class``
        in its UPDATE clause. A focused setter avoids that broader surgery
        and keeps the write atomic.
        """
        if retention_class not in RETENTION_CLASSES:
            raise ValueError(
                f"Unknown retention_class {retention_class!r}. "
                f"Must be one of {sorted(RETENTION_CLASSES)}"
            )
        self._conn.execute(
            "UPDATE beliefs SET retention_class = ? WHERE id = ?",
            (retention_class, belief_id),
        )
        self._bump_belief_version(belief_id)
        self._commit_mutation()

    def relabel_belief_type(self, belief_id: str, belief_type: str) -> bool:
        """Update ``beliefs.type`` for one active, unlocked, non-speculative belief (#2031).

        Locked beliefs (``lock_level != 'none'``), retired beliefs
        (``valid_to IS NOT NULL``), and speculative beliefs
        (``type == 'speculative'``) are never relabeled. Returns True if
        an eligible row matched and was updated, False otherwise.
        """
        if belief_type not in BELIEF_TYPES or belief_type == BELIEF_SPECULATIVE:
            raise ValueError(
                f"Unknown or immutable belief_type {belief_type!r}; "
                f"must be one of {sorted(BELIEF_TYPES - {BELIEF_SPECULATIVE})}"
            )
        cur = self._conn.execute(
            "UPDATE beliefs SET type = ? "
            "WHERE id = ? AND lock_level = ? AND valid_to IS NULL AND type != ?",
            (belief_type, belief_id, LOCK_NONE, BELIEF_SPECULATIVE),
        )
        if cur.rowcount == 0:
            return False
        self._bump_belief_version(belief_id)
        self._commit_mutation()
        return True

    def count_beliefs_by_type(self) -> dict[str, int]:
        """Return a mapping of belief type → count across all beliefs."""
        cur = self._conn.execute(
            "SELECT type, COUNT(*) AS n FROM beliefs GROUP BY type ORDER BY type"
        )
        return {str(r["type"]): int(r["n"]) for r in cur.fetchall()}

    def count_phantom_lifecycle(self) -> PhantomLifecycleCounts:
        """Lifecycle snapshot of phantom (``type='speculative'``) beliefs (#980).

        ``type='speculative'`` is the immutable phantom marker: it is set at
        ``wonder_ingest`` and is *not* changed by promotion (which flips only
        ``origin``) or GC (which sets only ``valid_to``). So the type column
        partitions every belief that was ever born a phantom into three
        mutually exclusive lifecycle states, computed in a single scan:

        - ``active``   — still a phantom (``origin='speculative'``) and live
          (``valid_to IS NULL``); awaiting promotion or GC.
        - ``promoted`` — origin flipped off ``'speculative'`` (``aelf promote``
          / lock-auto-promote, #550) and still live.
        - ``retired``  — soft-deleted (``valid_to IS NOT NULL``), i.e. GC'd by
          ``wonder_gc``. GC only ever soft-deletes speculative-origin rows, so
          this count is exactly the GC'd phantoms.

        ``latest`` is the ISO ``created_at`` of the most recent *live* phantom
        ingest, or ``None`` when no live phantoms exist. Read-only and
        deterministic — no clock, no network.
        """
        row = self._conn.execute(
            """
            SELECT
              COALESCE(SUM(
                CASE WHEN origin = 'speculative' AND valid_to IS NULL
                     THEN 1 ELSE 0 END), 0) AS active,
              COALESCE(SUM(
                CASE WHEN origin != 'speculative' AND valid_to IS NULL
                     THEN 1 ELSE 0 END), 0) AS promoted,
              COALESCE(SUM(
                CASE WHEN valid_to IS NOT NULL
                     THEN 1 ELSE 0 END), 0) AS retired,
              MAX(CASE WHEN origin = 'speculative' AND valid_to IS NULL
                       THEN created_at ELSE NULL END) AS latest
            FROM beliefs
            WHERE type = 'speculative'
            """
        ).fetchone()
        latest = row["latest"]
        return PhantomLifecycleCounts(
            active=int(row["active"]),
            promoted=int(row["promoted"]),
            retired=int(row["retired"]),
            latest=str(latest) if latest is not None else None,
        )

    def auto_wonder_contents(self, texts: Sequence[str]) -> set[str]:
        """Which of `texts` an automatic wonder phantom already holds (#1811).

        Live or retired, under any axis or anchor set. The pass skips
        these, so a claim GC retired stays retired when a later reply
        cites it with other anchors: `wonder_ingest` keys on the anchors
        and the generator, never on the text. A phantom belongs to the
        pass when its `wonder_ingest` corroboration row records a generator
        in `AUTO_WONDER_GENERATOR_FAMILY`, stored as `<generator>@<score>`.
        Read-only.
        """
        wanted = sorted(set(texts))
        if not wanted:
            return set()
        pattern = AUTO_WONDER_GENERATOR_FAMILY.replace("_", "\\_") + ":%"
        rows = self._conn.execute(
            """
            SELECT DISTINCT b.content AS content
            FROM beliefs b
            WHERE b.type = 'speculative'
              AND b.content IN (SELECT je.value FROM json_each(?) je)
              AND EXISTS (
              SELECT 1 FROM belief_corroborations c
              WHERE c.belief_id = b.id AND c.source_type = ?
                AND c.source_path_hash LIKE ? ESCAPE '\\'
            )
            """,
            (json.dumps(wanted), CORROBORATION_SOURCE_WONDER_INGEST, pattern),
        ).fetchall()
        return {str(r["content"]) for r in rows}

    def session_has_transcript_ingest(self, session_id: str) -> bool:
        """Whether a transcript ingest has recorded `session_id` (#1811).

        The wonder replay replays only such sessions, as a Stop hook trigger
        would wait for one: the transcript logger ingests a session's turns
        in the background every few turns, so a Stop before the first flush
        lands finds nothing. A flush of
        sentences the store already holds creates no belief but still
        writes an `ingest_log` row per sentence, so this reads the log
        rather than `beliefs.session_id`. A commit ingest that names the
        session doesn't count. `idx_ingest_log_session` serves the lookup.
        """
        row = self._conn.execute(
            "SELECT 1 FROM ingest_log WHERE session_id = ? AND source_kind = ? LIMIT 1",
            (session_id, INGEST_SOURCE_TRANSCRIPT),
        ).fetchone()
        return row is not None

    def count_beliefs_by_scope(self) -> dict[str, int]:
        """Return a mapping of scope value → count across all beliefs.

        Used by ``aelf health`` to surface per-scope belief counts in
        the federation JSON block. Rows without a scope value (pre-v3.0
        stores opened before the migration ran) are counted under
        'project' since that is the column default.
        """
        cur = self._conn.execute(
            "SELECT COALESCE(scope, 'project') AS scope_val, "
            "COUNT(*) AS n FROM beliefs GROUP BY scope_val ORDER BY scope_val"
        )
        return {str(r["scope_val"]): int(r["n"]) for r in cur.fetchall()}

    # --- Auditor queries (used by aelf health) ---------------------------

    def count_orphan_edges(self) -> int:
        """Edges whose `src` or `dst` no longer exists in `beliefs`.

        Should always be zero in a healthy store: `delete_belief` cascades
        to incident edges. A nonzero result indicates a foreign-key invariant
        violation (or a partial write the v1.0 schema's lack of FK enforcement
        let through).
        """
        cur = self._conn.execute(
            """
            SELECT COUNT(*) AS n FROM edges e
            WHERE NOT EXISTS (SELECT 1 FROM beliefs WHERE id = e.src)
               OR NOT EXISTS (SELECT 1 FROM beliefs WHERE id = e.dst)
            """
        )
        row = cur.fetchone()
        return int(row["n"]) if row else 0

    def count_fts_rows(self) -> int:
        """Row count of the `beliefs_fts` virtual table.

        Should equal `count_beliefs()` in a healthy store. Drift indicates
        an FTS5 / `beliefs` write was not properly mirrored — usually a
        crash mid-`update_belief` or a manual schema edit.
        """
        cur = self._conn.execute("SELECT COUNT(*) AS n FROM beliefs_fts")
        row = cur.fetchone()
        return int(row["n"]) if row else 0

    def list_locked_contradicts_pairs(self) -> list[tuple[str, str]]:
        """All `(a_id, b_id)` pairs where both beliefs are locked AND a
        `CONTRADICTS` edge exists between them in either direction.

        Pairs are deduplicated and ordered by `(min(a,b), max(a,b))` so the
        result is deterministic. The contradiction tie-breaker (v1.0.1)
        should resolve these via SUPERSEDES; remaining pairs indicate
        unresolved contradictions a reviewer or `aelf resolve` should act on.
        """
        cur = self._conn.execute(
            f"""
            SELECT DISTINCT
                MIN(e.src, e.dst) AS a,
                MAX(e.src, e.dst) AS b
            FROM edges e
            JOIN beliefs ba ON ba.id = e.src
            JOIN beliefs bb ON bb.id = e.dst
            WHERE e.type = 'CONTRADICTS'
              AND {_E_EDGE_IN_USE}
              AND ba.lock_level != 'none'
              AND bb.lock_level != 'none'
            ORDER BY a, b
            """  # noqa: S608 -- interpolates constant predicate _E_EDGE_IN_USE
        )
        return [(str(r["a"]), str(r["b"])) for r in cur.fetchall()]

    def list_contradicts_pairs(self) -> list[tuple[str, str]]:
        """All `(a_id, b_id)` CONTRADICTS pairs between two active beliefs.

        Canonicalised `(min, max)` and deduplicated, ordered by `(a, b)`,
        so the result is a stable set. Soft-deleted endpoints
        (`valid_to NOT NULL`) are excluded, consistent with the #980
        soft-delete retrieval contract — a contradiction touching a GC'd
        belief is not a live contradiction.

        The #980 phantom-generation signal (c) diffs this set against a
        per-session snapshot to detect newly-minted contradictions without
        an edge-creation event or an edge timestamp.
        """
        cur = self._conn.execute(
            f"""
            SELECT DISTINCT
                MIN(e.src, e.dst) AS a,
                MAX(e.src, e.dst) AS b
            FROM edges e
            JOIN beliefs ba ON ba.id = e.src
            JOIN beliefs bb ON bb.id = e.dst
            WHERE e.type = 'CONTRADICTS'
              AND {_E_EDGE_IN_USE}
              AND ba.valid_to IS NULL
              AND bb.valid_to IS NULL
            ORDER BY a, b
            """  # noqa: S608 -- interpolates constant predicate _E_EDGE_IN_USE
        )
        return [(str(r["a"]), str(r["b"])) for r in cur.fetchall()]

    def has_edge_type(self, type_: str) -> bool:
        """True when at least one edge of ``type_`` exists.

        LIMIT-1 existence probe — O(1) when an edge of the type exists
        (the #1064 lane's common on-path), bounded by one table scan
        when none does. Strictly cheaper than ``count_edges_by_type``
        (a full GROUP BY) for guards that only need presence; measured
        4.15 ms vs ~0 ms per call on a 24k-edge production store.
        """
        row = self._conn.execute(
            f"SELECT 1 FROM edges WHERE type = ? AND {_EDGE_IN_USE} LIMIT 1",  # noqa: S608 -- interpolates constant predicate _EDGE_IN_USE
            (type_,),
        ).fetchone()
        return row is not None

    def count_edges_by_type(self) -> dict[str, int]:
        """`{edge_type: count}` for every edge type in the store.

        Used by `aelf health` informational output and the v1.1.0 auditor
        feedback-coverage metric.
        """
        cur = self._conn.execute(
            "SELECT type, COUNT(*) AS n FROM edges GROUP BY type"
        )
        return {str(r["type"]): int(r["n"]) for r in cur.fetchall()}

    # --- Meta-belief substrate (#755 / umbrella #480) --------------------

    def install_meta_belief(
        self,
        key: str,
        *,
        static_default: float,
        half_life_seconds: int,
        signal_weights: dict[str, float],
        now_ts: int,
    ) -> bool:
        """Idempotent install of a meta-belief config row.

        Returns True on first install, False if the row already exists
        (existing rows are NOT overwritten — config changes require an
        explicit migration so the surfaced value can't silently shift
        under retrieval consumers). Subscriptions are stored as a
        canonical-sorted JSON blob via ``encode_signal_weights`` so two
        identical configs produce byte-identical column values.

        Raises ``ValueError`` if ``static_default`` is out of [0, 1],
        ``half_life_seconds`` is non-positive, or any subscribed signal
        class is unknown.
        """
        if not (0.0 <= static_default <= 1.0):
            raise ValueError(
                f"static_default must be in [0, 1]; got {static_default!r}"
            )
        if half_life_seconds <= 0:
            raise ValueError(
                f"half_life_seconds must be > 0; got {half_life_seconds!r}"
            )
        for cls in signal_weights:
            if not is_valid_signal_class(cls):
                raise ValueError(f"unknown signal class: {cls!r}")
        encoded = encode_signal_weights(signal_weights)
        cur = self._conn.execute(
            "INSERT OR IGNORE INTO meta_beliefs "
            "(key, static_default, half_life_seconds, last_updated_ts, signal_classes) "
            "VALUES (?, ?, ?, ?, ?)",
            (key, float(static_default), int(half_life_seconds),
             int(now_ts), encoded),
        )
        self._commit()
        return cur.rowcount > 0

    def update_meta_belief(
        self,
        key: str,
        signal_class: str,
        evidence: float,
        *,
        now_ts: int,
    ) -> bool:
        """Apply one evidence event to a meta-belief's signal sub-posterior.

        Steps: read current sub-posterior (or initialise at the
        ``static_default`` prior); decay it by ``now_ts -
        last_updated_ts``; apply the evidence; persist. The meta-belief's
        own ``last_updated_ts`` is also refreshed.

        Returns True if persisted, False if the meta-belief doesn't
        exist or the ``signal_class`` is not in its subscription list
        (no-op, no audit row in this commit; audit machinery is
        umbrella #480 sub-task scope).
        """
        cur = self._conn.execute(
            "SELECT static_default, half_life_seconds, signal_classes "
            "FROM meta_beliefs WHERE key = ?",
            (key,),
        )
        row = cur.fetchone()
        if row is None:
            return False
        static_default = float(row["static_default"])
        half_life = int(row["half_life_seconds"])
        weights = parse_signal_weights(row["signal_classes"])
        if signal_class not in weights:
            return False
        # Read existing sub-posterior or initialise at prior.
        cur2 = self._conn.execute(
            "SELECT alpha, beta, last_updated_ts "
            "FROM meta_belief_signal_posteriors "
            "WHERE meta_key = ? AND signal_class = ?",
            (key, signal_class),
        )
        prior_row = cur2.fetchone()
        if prior_row is None:
            a0, b0 = prior_alpha_beta(static_default)
            alpha, beta = a0, b0
            last_ts = now_ts
        else:
            alpha = float(prior_row["alpha"])
            beta = float(prior_row["beta"])
            last_ts = int(prior_row["last_updated_ts"])
        age = max(0, now_ts - last_ts)
        alpha, beta = decay_toward_default(
            alpha, beta,
            age_seconds=float(age),
            half_life_seconds=float(half_life),
            static_default=static_default,
        )
        alpha, beta = apply_evidence(alpha, beta, evidence)
        # UPSERT
        self._conn.execute(
            "INSERT INTO meta_belief_signal_posteriors "
            "(meta_key, signal_class, alpha, beta, last_updated_ts) "
            "VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(meta_key, signal_class) DO UPDATE SET "
            "alpha = excluded.alpha, beta = excluded.beta, "
            "last_updated_ts = excluded.last_updated_ts",
            (key, signal_class, float(alpha), float(beta), int(now_ts)),
        )
        self._conn.execute(
            "UPDATE meta_beliefs SET last_updated_ts = ? WHERE key = ?",
            (int(now_ts), key),
        )
        self._commit()
        return True

    def read_meta_belief_state(self, key: str) -> MetaBeliefState | None:
        """Return the raw materialised state of a meta-belief, or None.

        Sub-posteriors are returned **un-decayed** — i.e. with the
        ``(alpha, beta, last_updated_ts)`` exactly as persisted. Callers
        that want the decayed surfaced value should pass the result to
        ``aelfrice.meta_beliefs.decay_state`` with the current timestamp,
        or call ``read_meta_belief_value`` for the one-shot path.
        """
        cur = self._conn.execute(
            "SELECT key, static_default, half_life_seconds, "
            "last_updated_ts, signal_classes "
            "FROM meta_beliefs WHERE key = ?",
            (key,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        weights = parse_signal_weights(row["signal_classes"])
        posteriors: dict[str, SignalPosterior] = {}
        cur2 = self._conn.execute(
            "SELECT signal_class, alpha, beta, last_updated_ts "
            "FROM meta_belief_signal_posteriors WHERE meta_key = ? "
            "ORDER BY signal_class",
            (key,),
        )
        for pr in cur2.fetchall():
            cls = str(pr["signal_class"])
            posteriors[cls] = SignalPosterior(
                signal_class=cls,
                alpha=float(pr["alpha"]),
                beta=float(pr["beta"]),
                last_updated_ts=int(pr["last_updated_ts"]),
            )
        return MetaBeliefState(
            key=str(row["key"]),
            static_default=float(row["static_default"]),
            half_life_seconds=int(row["half_life_seconds"]),
            last_updated_ts=int(row["last_updated_ts"]),
            signal_weights=weights,
            posteriors=posteriors,
        )

    def read_meta_belief_value(self, key: str, *, now_ts: int) -> float | None:
        """One-shot read of the surfaced value with decay applied.

        Returns None when no such meta-belief exists. Returns the
        ``static_default`` when the meta-belief is installed but no
        sub-posterior has accumulated any evidence yet (cold start).
        """
        from aelfrice.meta_beliefs import decay_state  # local — avoid cycle
        state = self.read_meta_belief_state(key)
        if state is None:
            return None
        decayed = decay_state(state, now_ts=now_ts)
        return decayed.value

    def list_meta_beliefs(self) -> list[MetaBeliefState]:
        """All installed meta-beliefs, sorted by key.

        Sub-posteriors are un-decayed (same contract as
        ``read_meta_belief_state``). Used by ``aelf doctor`` diagnostic
        surface; callers needing the decayed read should map
        ``aelfrice.meta_beliefs.decay_state`` over the result.
        """
        cur = self._conn.execute(
            "SELECT key FROM meta_beliefs ORDER BY key"
        )
        keys = [str(r["key"]) for r in cur.fetchall()]
        out: list[MetaBeliefState] = []
        for k in keys:
            state = self.read_meta_belief_state(k)
            if state is not None:
                out.append(state)
        return out

    # --- Edge CRUD --------------------------------------------------------

    def insert_edge(self, e: Edge) -> bool:
        """Write one edge, after gating both endpoints on ownership.

        A self-loop is refused before the gate (see below), so a peer-owned
        `src == dst` returns False rather than raising `ForeignBeliefError`;
        nothing is written either way.

        Every other mutation entry point already calls
        `assert_local_ownership` — `apply_feedback`, `lock`, `unlock`,
        `promote`, `confirm`, `delete`, the deferred-feedback sweep and
        the CLI scope change. `insert_edge` was the one bare `INSERT`
        among them (#1254), so an edge could be written against a
        peer-owned endpoint that the #661 read-only federation contract
        says is display-only.

        Both `src` and `dst` are checked: an edge is a claim about a
        relationship, and either end being foreign makes it a claim the
        local store is not entitled to write.

        This gate cannot reject a legitimate write. Peers are opened
        `file:…?mode=ro`, so aelfrice never writes to a peer store at
        all, and the only shipped `POTENTIALLY_STALE` writer resolves
        both endpoints in one store before emitting. `assert_local_ownership`
        is additionally a no-op for an id that is local *or absent*, so
        edges naming ids this store has never seen are unaffected.

        **An edge from a belief to itself is not written (#1636).** It is
        not a relationship: BFS and propagation drop it, but it counts in
        edge statistics and reads as provenance. Some writers check for one
        themselves and others cannot produce one by the shape of their
        data; the ingest inter-turn writer,
        `contradiction.resolve_contradiction`, `migrate`, and the
        `bfs_latency_v3` benchmark corpus did neither. The check here
        covers them and any writer added later. Skipped, not raised,
        because hooks call this.

        Returns True when the edge was written and False when it was
        skipped, so a caller that counts writes counts only real ones.

        An unmarked edge replaces onboarding's edge of the same
        `(src, dst, type)`. Readers skip onboarding's edges, so a writer
        that found none through `get_edge` writes its own in that row.
        An onboard edge whose row is taken returns False.
        """
        if e.type == EDGE_POTENTIALLY_STALE:
            raise ValueError(
                "POTENTIALLY_STALE belongs in edge_log, not edges; "
                "use record_edge_log"
            )
        if e.src == e.dst:
            return False
        self.assert_local_ownership(e.src)
        self.assert_local_ownership(e.dst)
        # Take IMMEDIATE before the reverse-path check so two concurrent
        # standalone SUPERSEDES inserts cannot both pass reachability and
        # commit a mutual cycle (#2050).
        with self.transaction(immediate=True):
            if (
                e.type == EDGE_SUPERSEDES
                and e.writer != EDGE_WRITER_ONBOARD
                and self.supersedes_reaches(e.dst, e.src)
            ):
                return False
            if e.writer is None:
                self._conn.execute(
                    "DELETE FROM edges WHERE src = ? AND dst = ? AND type = ? AND writer = ?",
                    (e.src, e.dst, e.type, EDGE_WRITER_ONBOARD),
                )
            # An onboard edge never displaces a row already there, whoever
            # wrote it, so it is skipped rather than raised.
            cur = self._conn.execute(
                ("INSERT INTO edges" if e.writer is None else "INSERT OR IGNORE INTO edges")  # noqa: S608 -- verb is chosen from two fixed string literals
                + " (src, dst, type, weight, anchor_text, writer) VALUES (?, ?, ?, ?, ?, ?)",
                (e.src, e.dst, e.type, e.weight, e.anchor_text, e.writer),
            )
            if cur.rowcount == 0:
                return False
            self._bump_edge_version(e.src, e.dst, e.type)
            self._commit_mutation(structural=(e.writer != EDGE_WRITER_ONBOARD))
            return True

    def get_edge(self, src: str, dst: str, type_: str) -> Edge | None:
        """The edge in use for `(src, dst, type_)`; onboarding's is skipped."""
        cur = self._conn.execute(
            f"SELECT * FROM edges WHERE src = ? AND dst = ? AND type = ? AND {_EDGE_IN_USE}",  # noqa: S608 -- interpolates constant predicate _EDGE_IN_USE
            (src, dst, type_),
        )
        row = cur.fetchone()
        return _row_to_edge(row, has_writer=self._edges_has_writer) if row else None

    def update_edge(self, e: Edge) -> None:
        self._conn.execute(
            "UPDATE edges SET weight = ?, anchor_text = ? "
            "WHERE src = ? AND dst = ? AND type = ?",
            (e.weight, e.anchor_text, e.src, e.dst, e.type),
        )
        self._bump_edge_version(e.src, e.dst, e.type)
        self._commit_mutation()

    def delete_edge(self, src: str, dst: str, type_: str) -> None:
        with self.transaction(immediate=True):
            self._conn.execute(
                "DELETE FROM edges WHERE src = ? AND dst = ? AND type = ?",
                (src, dst, type_),
            )
            try:
                self._conn.execute(
                    "DELETE FROM edge_log WHERE src = ? AND dst = ? AND type = ?",
                    (src, dst, type_),
                )
            except sqlite3.OperationalError as exc:
                if _EDGE_LOG_MISSING not in str(exc):
                    raise
            self._commit_mutation(structural=True)

    def delete_edges_by_type(self, type_: str) -> int:
        """Delete every edge (and matching ``edge_log`` row) of ``type_``; return count.

        Bulk counterpart to ``delete_edge`` — one transaction, one commit.
        Beliefs are untouched; only matching edges and log rows are dropped.

        Type alone is *not* a provenance discriminator: a single edge
        type can have more than one writer. ``aelf spine clear`` used to
        call this and so deleted prose-derived TEMPORAL_NEXT rows it
        could not rebuild (#1379); it now calls ``delete_spine_edges``.
        Keep this method for callers that really do mean "every row of
        this type".
        """
        with self.transaction(immediate=True):
            cur = self._conn.execute(
                "DELETE FROM edges WHERE type = ?", (type_,)
            )
            removed = cur.rowcount
            try:
                log_cur = self._conn.execute(
                    "DELETE FROM edge_log WHERE type = ?", (type_,)
                )
                removed += log_cur.rowcount
            except sqlite3.OperationalError as exc:
                if _EDGE_LOG_MISSING not in str(exc):
                    raise
            self._commit_mutation(structural=removed > 0)
            return removed

    def delete_spine_edges(self, type_: str, weight: float) -> int:
        """Delete the *spine-written* rows of ``type_``; return the count.

        Narrower sibling of ``delete_edges_by_type``: the predicate adds
        ``anchor_text IS NULL AND weight = ?``, which is the shape the
        temporal-spine writer emits and which no prose-derived edge has
        (the triple extractor stamped an ``anchor_text`` and weight 1.0 on
        every edge the commit hook stored before it stopped writing).

        This exists because ``aelf spine clear`` is only reversible for
        rows its own backfill can rebuild. Deleting a prose-derived
        TEMPORAL_NEXT row and letting the backfill re-mint it from ingest
        order silently *reverses* it — same row count, opposite direction
        (#1379). Scoping the DELETE is what keeps the clear/backfill pair
        an actual round trip.

        The predicate is a shape match, not a provenance column — the
        ``edges`` table has none, and adding one means rebuilding a
        ``PRIMARY KEY (src, dst, type)`` table, which is off the table
        after #1161. Callers pass the weight rather than this module
        hard-coding it, so the constant stays owned by the writer.
        """
        cur = self._conn.execute(
            "DELETE FROM edges "
            "WHERE type = ? AND anchor_text IS NULL AND weight = ?",
            (type_, weight),
        )
        removed = cur.rowcount
        self._commit_mutation(structural=removed > 0)
        return removed

    # --- Edge log CRUD (#2027) --------------------------------------------

    @staticmethod
    def _merge_edge_log_with_legacy(
        entries: list[EdgeLogEntry],
        legacy_edges: Sequence[Edge],
        *,
        sort_key: Callable[[EdgeLogEntry], tuple[str, str]],
    ) -> list[EdgeLogEntry]:
        """Merge ``edge_log`` entries with unmigrated legacy ``POTENTIALLY_STALE`` edges."""
        merged: list[EdgeLogEntry] = list(entries)
        seen = {(e.src, e.dst, e.type) for e in merged}
        added = False
        for edge in legacy_edges:
            if edge.type != EDGE_POTENTIALLY_STALE:
                continue
            key = (edge.src, edge.dst, edge.type)
            if key in seen:
                continue
            seen.add(key)
            merged.append(_edge_to_log_entry(edge))
            added = True
        if added:
            merged.sort(key=sort_key)
        return merged

    def _legacy_stale_edge_entry(
        self, src: str, dst: str, *, include_onboard: bool = False,
    ) -> EdgeLogEntry | None:
        edge = self.get_edge(src, dst, EDGE_POTENTIALLY_STALE)
        if edge is None and include_onboard:
            row = self._conn.execute(
                "SELECT * FROM edges WHERE src = ? AND dst = ? AND type = ?",
                (src, dst, EDGE_POTENTIALLY_STALE),
            ).fetchone()
            edge = _row_to_edge(row, has_writer=self._edges_has_writer) if row else None
        return _edge_to_log_entry(edge) if edge is not None else None

    @staticmethod
    def _legacy_peer_stale_edges(conn: sqlite3.Connection, dst: str) -> list[Edge]:
        try:
            cols = {
                r[1] for r in conn.execute("PRAGMA table_info(edges)").fetchall()
            }
            cur = conn.execute(
                "SELECT * FROM edges WHERE dst = ? AND type = ? ORDER BY src, type",
                (dst, EDGE_POTENTIALLY_STALE),
            )
            return _in_use([
                _row_to_edge(r, has_writer=("writer" in cols))
                for r in cur.fetchall()
            ])
        except sqlite3.OperationalError:
            return []

    def record_edge_log(  # noqa: PLR0913 -- public MemoryStore API; external callers pass kwargs
        self,
        src: str,
        dst: str,
        type_: str,
        *,
        weight: float = 1.0,
        anchor_text: str | None = None,
        writer: str | None = None,
        applied: bool = False,
        ts: str | None = None,
        require_endpoints: bool = False,
    ) -> bool:
        """Record one candidate or marker relation in ``edge_log`` (#2027).

        Idempotent on ``(src, dst, type_)``. Self-loops return False.
        Checks local ownership (and active endpoint existence when
        ``require_endpoints=True``) and commits inside one IMMEDIATE
        transaction, bumping generations when a consumer-visible row
        is written.
        """
        if src == dst:
            return False
        if anchor_text is not None and len(anchor_text) > ANCHOR_TEXT_MAX_LEN:
            anchor_text = anchor_text[:ANCHOR_TEXT_MAX_LEN]
        created_at = ts if ts is not None else datetime.now(timezone.utc).isoformat()
        with self.transaction(immediate=True):
            self.assert_local_ownership(src)
            self.assert_local_ownership(dst)
            if require_endpoints:
                row = self._conn.execute(
                    "SELECT COUNT(DISTINCT id) AS n FROM beliefs "
                    "WHERE id IN (?, ?) AND valid_to IS NULL",
                    (src, dst),
                ).fetchone()
                if row is None or int(row["n"]) < 2:
                    return False
            self._ensure_edge_log_table()
            if writer is None:
                self._conn.execute(
                    "DELETE FROM edge_log WHERE src = ? AND dst = ? AND type = ? AND writer = ?",
                    (src, dst, type_, EDGE_WRITER_ONBOARD),
                )
            cur = self._conn.execute(
                "INSERT OR IGNORE INTO edge_log "
                "(src, dst, type, weight, anchor_text, writer, applied, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    src,
                    dst,
                    type_,
                    float(weight),
                    anchor_text,
                    writer,
                    1 if applied else 0,
                    created_at,
                ),
            )
            if cur.rowcount != 1:
                return False
            # Consumer-visible entries (POTENTIALLY_STALE or applied rows
            # from non-onboard writers) invalidate generation-keyed caches.
            if writer != EDGE_WRITER_ONBOARD and (
                applied or type_ == EDGE_POTENTIALLY_STALE
            ):
                self._commit_mutation(structural=True)
            return True

    def get_edge_log(
        self,
        src: str,
        dst: str,
        type_: str,
        *,
        include_onboard: bool = False,
    ) -> EdgeLogEntry | None:
        """Return one ``edge_log`` row (falling back to legacy ``POTENTIALLY_STALE`` edges), or None."""
        clause = "" if include_onboard else f" AND {_EDGE_IN_USE}"
        try:
            row = self._conn.execute(
                f"SELECT * FROM edge_log WHERE src = ? AND dst = ? AND type = ?{clause}",  # noqa: S608 -- clause is empty or constant predicate _EDGE_IN_USE
                (src, dst, type_),
            ).fetchone()
        except sqlite3.OperationalError as exc:
            if _EDGE_LOG_MISSING in str(exc):
                if type_ == EDGE_POTENTIALLY_STALE:
                    return self._legacy_stale_edge_entry(
                        src, dst, include_onboard=include_onboard,
                    )
                return None
            raise
        if row is not None:
            return _row_to_edge_log(row)
        if type_ == EDGE_POTENTIALLY_STALE:
            return self._legacy_stale_edge_entry(
                src, dst, include_onboard=include_onboard,
            )
        return None

    def has_edge_log_type(self, type_: str) -> bool:
        """True when at least one in-use ``edge_log`` (or legacy ``POTENTIALLY_STALE``) row exists."""
        try:
            row = self._conn.execute(
                f"SELECT 1 FROM edge_log WHERE type = ? AND {_EDGE_IN_USE} LIMIT 1",  # noqa: S608 -- interpolates constant predicate _EDGE_IN_USE
                (type_,),
            ).fetchone()
            if row is not None:
                return True
        except sqlite3.OperationalError as exc:
            if _EDGE_LOG_MISSING not in str(exc):
                raise
        if type_ == EDGE_POTENTIALLY_STALE:
            return self.has_edge_type(type_)
        return False

    def edge_log_to(
        self, dst: str, *, type_: str | None = None,
    ) -> list[EdgeLogEntry]:
        """Return in-use ``edge_log`` rows targeting ``dst``, ordered by ``(src, type)``."""
        try:
            if type_ is None:
                cur = self._conn.execute(
                    f"SELECT * FROM edge_log WHERE dst = ? AND {_EDGE_IN_USE} "  # noqa: S608 -- interpolates constant predicate _EDGE_IN_USE
                    "ORDER BY src, type",
                    (dst,),
                )
            else:
                cur = self._conn.execute(
                    f"SELECT * FROM edge_log WHERE dst = ? AND type = ? "  # noqa: S608 -- interpolates constant predicate _EDGE_IN_USE
                    f"AND {_EDGE_IN_USE} ORDER BY src, type",
                    (dst, type_),
                )
            entries = [_row_to_edge_log(r) for r in cur.fetchall()]
        except sqlite3.OperationalError as exc:
            if _EDGE_LOG_MISSING not in str(exc):
                raise
            entries = []
        if type_ in (None, EDGE_POTENTIALLY_STALE):
            return self._merge_edge_log_with_legacy(
                entries,
                self.edges_to(dst),
                sort_key=lambda e: (e.src, e.type),
            )
        return entries

    def edge_log_to_in_scope(
        self,
        dst: str,
        owning_scope: str | None,
        *,
        type_: str | None = None,
    ) -> list[EdgeLogEntry]:
        """Read-only ``edge_log_to`` against a named peer (or local)."""
        if owning_scope is None:
            return self.edge_log_to(dst, type_=type_)
        conn = self._peer_conn(owning_scope)
        if conn is None:
            return []
        try:
            if type_ is None:
                cur = conn.execute(
                    f"SELECT * FROM edge_log WHERE dst = ? AND {_EDGE_IN_USE} "  # noqa: S608 -- interpolates constant predicate _EDGE_IN_USE
                    "ORDER BY src, type",
                    (dst,),
                )
            else:
                cur = conn.execute(
                    f"SELECT * FROM edge_log WHERE dst = ? AND type = ? "  # noqa: S608 -- interpolates constant predicate _EDGE_IN_USE
                    f"AND {_EDGE_IN_USE} ORDER BY src, type",
                    (dst, type_),
                )
            entries = [_row_to_edge_log(r) for r in cur.fetchall()]
        except sqlite3.OperationalError as exc:
            if _EDGE_LOG_MISSING not in str(exc):
                return []
            entries = []
        if type_ in (None, EDGE_POTENTIALLY_STALE):
            return self._merge_edge_log_with_legacy(
                entries,
                self._legacy_peer_stale_edges(conn, dst),
                sort_key=lambda e: (e.src, e.type),
            )
        return entries

    def edge_log_from(
        self, src: str, *, type_: str | None = None,
    ) -> list[EdgeLogEntry]:
        """Return in-use ``edge_log`` rows originating at ``src``, ordered by ``(dst, type)``."""
        try:
            if type_ is None:
                cur = self._conn.execute(
                    f"SELECT * FROM edge_log WHERE src = ? AND {_EDGE_IN_USE} "  # noqa: S608 -- interpolates constant predicate _EDGE_IN_USE
                    "ORDER BY dst, type",
                    (src,),
                )
            else:
                cur = self._conn.execute(
                    f"SELECT * FROM edge_log WHERE src = ? AND type = ? "  # noqa: S608 -- interpolates constant predicate _EDGE_IN_USE
                    f"AND {_EDGE_IN_USE} ORDER BY dst, type",
                    (src, type_),
                )
            entries = [_row_to_edge_log(r) for r in cur.fetchall()]
        except sqlite3.OperationalError as exc:
            if _EDGE_LOG_MISSING not in str(exc):
                raise
            entries = []
        if type_ in (None, EDGE_POTENTIALLY_STALE):
            return self._merge_edge_log_with_legacy(
                entries,
                self.edges_from(src),
                sort_key=lambda e: (e.dst, e.type),
            )
        return entries

    def count_edge_log_by_type(
        self, type_: str | None = None, *, applied: bool | None = None,
    ) -> dict[str, int]:
        """Return ``{type: count}`` for rows in ``edge_log`` (including unmigrated legacy stale rows)."""
        clauses: list[str] = []
        params: list[object] = []
        if type_ is not None:
            clauses.append("type = ?")
            params.append(type_)
        if applied is not None:
            clauses.append("applied = ?")
            params.append(1 if applied else 0)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        has_table = True
        try:
            cur = self._conn.execute(
                f"SELECT type, COUNT(*) AS n FROM edge_log{where} GROUP BY type",  # noqa: S608 -- where joins only fixed parameterized predicates
                params,
            )
            counts = {str(r["type"]): int(r["n"]) for r in cur.fetchall()}
        except sqlite3.OperationalError as exc:
            if _EDGE_LOG_MISSING not in str(exc):
                raise
            has_table = False
            counts = {}
        if type_ in (None, EDGE_POTENTIALLY_STALE) and applied is not True:
            if has_table:
                row = self._conn.execute(
                    "SELECT COUNT(*) AS n FROM edges e "
                    "WHERE e.type = ? AND NOT EXISTS ("
                    "SELECT 1 FROM edge_log l "
                    "WHERE l.src = e.src AND l.dst = e.dst AND l.type = e.type"
                    ")",
                    (EDGE_POTENTIALLY_STALE,),
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT COUNT(*) AS n FROM edges WHERE type = ?",
                    (EDGE_POTENTIALLY_STALE,),
                ).fetchone()
            extra = int(row["n"]) if row is not None else 0
            if extra > 0:
                counts[EDGE_POTENTIALLY_STALE] = (
                    counts.get(EDGE_POTENTIALLY_STALE, 0) + extra
                )
        return counts

    def list_edge_log(
        self, *, type_: str | None = None, applied: bool | None = None,
    ) -> list[EdgeLogEntry]:
        """List ``edge_log`` rows deterministically by ``(src, dst, type)``."""
        clauses: list[str] = []
        params: list[object] = []
        if type_ is not None:
            clauses.append("type = ?")
            params.append(type_)
        if applied is not None:
            clauses.append("applied = ?")
            params.append(1 if applied else 0)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        try:
            cur = self._conn.execute(
                f"SELECT * FROM edge_log{where} ORDER BY src, dst, type",  # noqa: S608 -- where joins only fixed parameterized predicates
                params,
            )
            return [_row_to_edge_log(r) for r in cur.fetchall()]
        except sqlite3.OperationalError as exc:
            if _EDGE_LOG_MISSING in str(exc):
                return []
            raise

    def edges_from(self, src: str) -> list[Edge]:
        """Outbound edges of `src`, in a total order.

        `ORDER BY dst, type` (#1169). Without it the row order is
        `(src, rowid)` — physical insertion order, which SQLite does not
        contract and which `VACUUM`, a migration, or a different query
        plan will change. `propagate_valence` walks this list, so an
        unordered read made the posterior deltas it produces a function
        of storage layout rather than of the write log.

        The order is free: `edges` is `PRIMARY KEY (src, dst, type)`, so
        its autoindex already yields that sequence under `WHERE src = ?`.
        `EXPLAIN QUERY PLAN` shows a plain index search with no temp
        b-tree even at ~600 outbound edges from one belief — no extra
        index is needed to keep this O(k) in the outgoing degree.
        """
        cur = self._conn.execute(
            f"SELECT * FROM edges WHERE src = ? AND {_EDGE_IN_USE} "  # noqa: S608 -- interpolates constant predicate _EDGE_IN_USE
            "ORDER BY dst, type",
            (src,),
        )
        return [_row_to_edge(r, has_writer=self._edges_has_writer) for r in cur.fetchall()]

    def session_predecessor_id(self, belief_id: str) -> str | None:
        """Id of the belief immediately before `belief_id` in its session.

        Ordering is `(created_at, ingest_log.id, beliefs.id)` — creation time,
        with the belief's earliest qualifying `ingest_log` ULID (excluding
        `legacy_unknown` synth rows) as the durable tie-break and `beliefs.id`
        breaking any remaining tie, matching `spine_recompute.py` and ADR 0019
        (#2074). Returns None when the belief does not exist, carries a NULL or
        empty `session_id`, has no qualifying `ingest_log` row (never guess a
        link), or is the first qualifying belief of its session. Soft-deleted
        (`valid_to` set) beliefs are eligible predecessors — spine chain
        integrity must survive GC (#1064; skip-but-continue happens at traversal
        time, not here).

        Consumer: the #1064 temporal-spine writer
        (`aelfrice.temporal_spine.write_temporal_spine`). Uses
        `idx_beliefs_session` for the session lookup.
        """
        row = self._conn.execute(
            "SELECT session_id, created_at FROM beliefs WHERE id = ?",
            (belief_id,),
        ).fetchone()
        if row is None:
            return None
        session_id = row["session_id"]
        if not session_id:
            return None
        created_at = str(row["created_at"])

        peer_rows = self._conn.execute(
            "SELECT id, created_at FROM beliefs "
            "WHERE session_id = ? AND created_at <= ?",
            (str(session_id), created_at),
        ).fetchall()
        if len(peer_rows) <= 1:
            return None

        peer_ids = [str(r["id"]) for r in peer_rows]
        if belief_id not in peer_ids:
            return None

        log_rows = self._conn.execute(
            """
            SELECT je.value AS belief_id, MIN(il.id) AS log_id
            FROM ingest_log AS il
            JOIN json_each(
                CASE
                    WHEN json_valid(il.derived_belief_ids)
                     AND json_type(il.derived_belief_ids) = 'array'
                    THEN il.derived_belief_ids
                    ELSE '[]'
                END
            ) AS je
            WHERE il.derived_belief_ids IS NOT NULL
              AND il.source_kind != ?
              AND je.value IN (SELECT p.value FROM json_each(?) AS p)
            GROUP BY je.value
            """,
            (INGEST_SOURCE_LEGACY_UNKNOWN, json.dumps(peer_ids)),
        ).fetchall()
        log_keys = {str(r["belief_id"]): str(r["log_id"]) for r in log_rows}

        target_log_id = log_keys.get(belief_id)
        if target_log_id is None:
            return None

        target_key = (created_at, target_log_id, belief_id)
        best_key: tuple[str, str, str] | None = None
        best_id: str | None = None
        for r in peer_rows:
            pid = str(r["id"])
            if pid == belief_id:
                continue
            plog = log_keys.get(pid)
            if plog is None:
                continue
            pkey = (str(r["created_at"]), plog, pid)
            if pkey < target_key and (best_key is None or pkey > best_key):
                best_key = pkey
                best_id = pid
        return best_id

    def session_belief_ids_ordered(self) -> list[tuple[str, str]]:
        """All `(session_id, belief_id)` pairs with a non-empty session and a
        qualifying `ingest_log` row, ordered by
        `(session_id, created_at, ingest_log.id, beliefs.id)` (#2074).

        Beliefs with no qualifying `ingest_log` row (or only `legacy_unknown`
        rows) are omitted so repairs and backfills never invent guessed links
        (ADR 0019). Consecutive rows within one session are exactly the pairs
        the #1064 temporal-spine chain links. Consumer: `aelf spine backfill`
        (`aelfrice.temporal_spine.backfill_temporal_spine`) and
        `rechain_sessions`.
        """
        cur = self._conn.execute(
            """
            WITH qualifying_logs AS (
                SELECT je.value AS belief_id, MIN(il.id) AS log_id
                FROM ingest_log AS il
                JOIN json_each(
                    CASE
                        WHEN json_valid(il.derived_belief_ids)
                         AND json_type(il.derived_belief_ids) = 'array'
                        THEN il.derived_belief_ids
                        ELSE '[]'
                    END
                ) AS je
                WHERE il.derived_belief_ids IS NOT NULL
                  AND il.source_kind != ?
                GROUP BY je.value
            )
            SELECT b.session_id, b.id
            FROM beliefs AS b
            JOIN qualifying_logs AS ql ON ql.belief_id = b.id
            WHERE b.session_id IS NOT NULL AND b.session_id != ''
            ORDER BY b.session_id ASC, b.created_at ASC, ql.log_id ASC, b.id ASC
            """,
            (INGEST_SOURCE_LEGACY_UNKNOWN,),
        )
        return [(str(r["session_id"]), str(r["id"])) for r in cur.fetchall()]

    def created_at_with_numeric_offset(self) -> list[tuple[str, str]]:
        """`(belief_id, created_at)` for every belief, retired included,
        whose `created_at` ends in a numeric offset (`+HH:MM` or `+HHMM`).

        #1660: before #1611 the scanner stored git author dates with the
        author's local offset. Text order on such rows differs from real
        order next to `Z` rows, and the spine is ordered by that text.
        `+00:00` rows match too; the caller decides what to rewrite.
        """
        cur = self._conn.execute(
            "SELECT id, created_at FROM beliefs "  # noqa: S608 -- _NUMERIC_OFFSET_SQL is a constant template with fixed column literal
            f"WHERE {_NUMERIC_OFFSET_SQL.format(col='created_at')} "
            "ORDER BY rowid"
        )
        return [(str(r[0]), str(r[1])) for r in cur.fetchall()]

    def ingest_log_ts_with_numeric_offset(self) -> list[tuple[str, str]]:
        """`(log_id, ts)` for every `ingest_log` row whose `ts` ends in a
        numeric offset. The log-side twin of
        `created_at_with_numeric_offset`: derivation copies `ts` into
        `created_at`, so a repair that rewrote only the belief would be
        undone by a rebuild from the log (#1660, #1283).
        """
        cur = self._conn.execute(
            "SELECT id, ts FROM ingest_log "  # noqa: S608 -- _NUMERIC_OFFSET_SQL is a constant template with fixed column literal
            f"WHERE {_NUMERIC_OFFSET_SQL.format(col='ts')} "
            "ORDER BY rowid"
        )
        return [(str(r[0]), str(r[1])) for r in cur.fetchall()]

    def set_ingest_log_ts(self, log_id: str, ts: str) -> None:
        """Overwrite one `ingest_log.ts` (#1660 repair only)."""
        self._conn.execute(
            "UPDATE ingest_log SET ts = ? WHERE id = ?", (ts, log_id),
        )
        self._commit()

    def set_belief_created_at(self, belief_id: str, created_at: str) -> None:
        """Overwrite one belief's `created_at` (#1660 repair only).

        The caller passes a value it derived from the stored one. Commits
        as a mutation, because the spine and every recency consumer read
        this column.
        """
        self._conn.execute(
            "UPDATE beliefs SET created_at = ? WHERE id = ?",
            (created_at, belief_id),
        )
        self._commit_mutation()


    def edges_from_in_scope(
        self, src: str, owning_scope: str | None
    ) -> list[Edge]:
        """Read-only ``edges_from`` against a named peer (or local).

        ``owning_scope=None`` is the local DB and delegates to
        :meth:`edges_from`. A peer name routes to the cached
        read-only ``sqlite3.Connection`` from :meth:`_peer_conn`.
        Unreachable peers and schema-drift peer DBs (no ``edges``
        table) return ``[]`` rather than raising — federation is
        opportunistic per #661.
        """
        if owning_scope is None:
            return self.edges_from(src)
        conn = self._peer_conn(owning_scope)
        if conn is None:
            return []
        try:
            cur = conn.execute(
                "SELECT * FROM edges WHERE src = ? ORDER BY dst, type", (src,)
            )
            return _in_use([_row_to_edge(r, has_writer=self._edges_has_writer) for r in cur.fetchall()])
        except sqlite3.OperationalError:
            return []

    def get_belief_in_scope(
        self,
        belief_id: str,
        owning_scope: str | None,
        *,
        include_retired: bool = False,
    ) -> Belief | None:
        """Read-only ``get_belief`` against a named peer (or local).

        ``owning_scope=None`` delegates to :meth:`get_belief`. A peer
        name routes to the cached read-only ``sqlite3.Connection``
        from :meth:`_peer_conn`. Unreachable peers and schema-drift
        peer DBs return ``None`` rather than raising. Used by the
        peer-aware BFS walk (#690) to materialise foreign beliefs
        the walk steps into.

        ``include_retired`` carries through to *both* branches (#1210).
        The peer branch needs the filter in its own right: a retired
        belief in a peer store was as reachable through the walk as a
        local one, so filtering only the local branch would have left
        federated stores as a way back in.
        """
        if owning_scope is None:
            return self.get_belief(belief_id, include_retired=include_retired)
        conn = self._peer_conn(owning_scope)
        if conn is None:
            return None
        lifecycle = "" if include_retired else "AND valid_to IS NULL"
        try:
            row = conn.execute(
                f"SELECT * FROM beliefs WHERE id = ? {lifecycle}", (belief_id,)  # noqa: S608 -- lifecycle is a compile-time literal
            ).fetchone()
        except sqlite3.OperationalError:
            return None
        return _row_to_belief(row) if row else None

    def edges_for_beliefs(self, belief_ids: list[str]) -> list[Edge]:
        """Batched edge fetch for clustering (#436).

        Returns every edge whose `src` OR `dst` is in `belief_ids` —
        the candidate-induced subgraph plus its boundary. The clusterer
        filters down to the candidate-induced subgraph (both endpoints
        in the candidate set); the boundary edges come along for free
        because the SQL is one read.

        Empty input → empty list (no SQL).
        """
        if not belief_ids:
            return []
        ids_json = json.dumps(belief_ids)
        cur = self._conn.execute(
            "SELECT * FROM edges "  # noqa: S608 -- interpolates constant predicate _EDGE_IN_USE
            "WHERE (src IN (SELECT je.value FROM json_each(?) je) "
            "OR dst IN (SELECT je.value FROM json_each(?) je)) "
            f"AND {_EDGE_IN_USE}",
            (ids_json, ids_json),
        )
        return [_row_to_edge(r, has_writer=self._edges_has_writer) for r in cur.fetchall()]

    def superseded_belief_ids(self, belief_ids: list[str]) -> set[str]:
        """Which of `belief_ids` a SUPERSEDES edge points *at* (#1187).

        The canonical direction is the producers': `src` is the newer
        belief, `dst` the one it retires (#1170). So a belief is
        superseded when it appears as a `dst`, and this returns the
        subset of the candidate set that has been retired by something.

        One query over the candidate set rather than one per belief —
        this runs inside the L1 rerank, on the default retrieval path
        once the lane is enabled.

        The candidate set is bound as a single JSON array read through
        `json_each` rather than an interpolated `IN (?, ?, …)` list, so
        the SQL text stays static (the ca97776 convention). The empty
        case needs no branch beyond the early return: `json_each('[]')`
        yields no rows, so the join produces nothing.

        Empty input → empty set (no SQL).
        """
        if not belief_ids:
            return set()
        cur = self._conn.execute(
            f"""
            SELECT DISTINCT e.dst
            FROM edges e
            JOIN json_each(?) AS cand ON cand.value = e.dst
            WHERE e.type = ? AND {_E_EDGE_IN_USE}
            """,  # noqa: S608 -- interpolates constant predicate _E_EDGE_IN_USE
            (json.dumps(sorted(set(belief_ids))), EDGE_SUPERSEDES),
        )
        raw_dsts = {str(row["dst"]) for row in cur.fetchall()}
        return {bid for bid in raw_dsts if not self.is_current(bid)}

    def _supersedes_targets(self, src: str) -> list[str]:
        rows = self._conn.execute(
            f"SELECT dst FROM edges WHERE src = ? AND type = ? AND {_EDGE_IN_USE}",  # noqa: S608 -- interpolates constant predicate _EDGE_IN_USE
            (src, EDGE_SUPERSEDES),
        ).fetchall()
        return [str(r["dst"]) for r in rows]

    def _supersedes_sources(self, dst: str) -> list[str]:
        rows = self._conn.execute(
            f"SELECT src FROM edges WHERE dst = ? AND type = ? AND {_EDGE_IN_USE}",  # noqa: S608 -- interpolates constant predicate _EDGE_IN_USE
            (dst, EDGE_SUPERSEDES),
        ).fetchall()
        return [str(r["src"]) for r in rows]

    def supersedes_reaches(self, src: str, dst: str) -> bool:
        """Return True iff a `SUPERSEDES` path of length >= 1 goes from `src` to `dst`."""
        visited: set[str] = set()
        queue: deque[str] = deque()
        for nxt in self._supersedes_targets(src):
            if nxt == dst:
                return True
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
        while queue:
            cur = queue.popleft()
            for nxt in self._supersedes_targets(cur):
                if nxt == dst:
                    return True
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        return False

    def is_current(self, belief: str | Belief) -> bool:
        """Return True iff `belief` is live and no other live belief supersedes it (#2050).

        A belief `b` is current when `b` is live (`valid_to IS NULL`) and no
        other live belief reaches `b` by a `SUPERSEDES` path of length >= 1.
        A path from `b` back to itself does not count as superseding `b`. A
        locked `b` counts as reached only by a live locked belief.
        """
        belief_id = belief.id if isinstance(belief, Belief) else belief

        def _state(bid: str) -> tuple[bool, bool] | None:
            row = self._conn.execute(
                "SELECT valid_to, lock_level FROM beliefs WHERE id = ?",
                (bid,),
            ).fetchone()
            if row is None:
                return None
            return (row["valid_to"] is None, str(row["lock_level"]) == LOCK_USER)

        return _is_belief_current_graph(
            belief_id, _state, self._supersedes_sources,
        )

    def entity_persistence_scores(
        self, belief_ids: list[str]
    ) -> dict[str, float]:
        """Entity-persistence (referential grounding) score per belief (#1096).

        For each belief that has at least one extracted entity, returns

            S1 = durable / (durable + transient + 1)

        where *durable* entities ground to things that persist (file
        paths, error codes, symbol-like identifiers) and *transient*
        entities ground to ephemeral coordination tokens (version /
        branch tags, and bare issue/PR numbers). A low score marks
        ephemeral coordination chatter; a high score marks durable
        technical content. The `+1` smoothing sends a durable-free
        belief toward 0 (the discriminating case measured on the live
        store: ephemeral status has no durable grounding).

        Beliefs with **no** entity rows — and beliefs whose *only*
        entities are grounding-neutral (`noun_phrase` / `url`) — are
        deliberately absent from the result. The caller applies no
        demotion to an absent belief, so entity-free durable content
        (docstrings, formulae) and durable conversational prose that
        extracts only noun phrases are never penalised (#1098).

        Deterministic: pure counts over the `belief_entities` index.
        Empty input → empty dict (no SQL).
        """
        if not belief_ids:
            return {}
        cur = self._conn.execute(
            "SELECT belief_id, entity_lower, kind FROM belief_entities "
            "WHERE belief_id IN (SELECT je.value FROM json_each(?) je)",
            (json.dumps(belief_ids),),
        )
        durable: dict[str, int] = {}
        transient: dict[str, int] = {}
        for row in cur.fetchall():
            bid = row["belief_id"]
            kind = row["kind"]
            el = (row["entity_lower"] or "")
            is_bare_num = _BARE_NUMBER_RE.match(el) is not None
            if kind in ("file_path", "error_code") or (
                kind == "identifier" and not is_bare_num
            ):
                durable[bid] = durable.get(bid, 0) + 1
            elif kind in ("version", "branch") or (
                kind == "identifier" and is_bare_num
            ):
                transient[bid] = transient.get(bid, 0) + 1
            else:
                # noun_phrase / url — grounding-neutral. A belief whose
                # *only* entities are neutral must not enter the map: with
                # no durable/transient rows it would score 0.0 and be
                # demoted as hard as bare-number coordination junk (#1098).
                # Mixed beliefs already registered via their durable /
                # transient rows above, so skipping here leaves those
                # scores unchanged.
                continue
        out: dict[str, float] = {}
        for bid in set(durable) | set(transient):
            d = durable.get(bid, 0)
            t = transient.get(bid, 0)
            out[bid] = d / (d + t + 1)
        return out

    def edges_to(self, dst: str) -> list[Edge]:
        """Return every edge whose `dst` is `dst`, in a total order.

        Symmetric companion to `edges_from`. Used by the
        edge-type-keyed rerank pass (#421) to detect marker edges
        (e.g., POTENTIALLY_STALE) targeting a surfaced belief, and by
        the BFS walk to traverse SUPERSEDES in reverse (#1170).

        `ORDER BY src, type` for the same reason `edges_from` orders
        (#1169): the BFS frontier is determinism-load-bearing, and the
        raw row order here is physical layout. Unlike `edges_from` this
        one does cost a sort — the PK is `(src, dst, type)`, so a
        `dst`-keyed lookup cannot be index-ordered — but the row count
        per `dst` is the belief's in-degree, which is small.
        """
        cur = self._conn.execute(
            f"SELECT * FROM edges WHERE dst = ? AND {_EDGE_IN_USE} "  # noqa: S608 -- interpolates constant predicate _EDGE_IN_USE
            "ORDER BY src, type",
            (dst,),
        )
        return [_row_to_edge(r, has_writer=self._edges_has_writer) for r in cur.fetchall()]

    def edges_to_in_scope(
        self, dst: str, owning_scope: str | None
    ) -> list[Edge]:
        """Read-only ``edges_to`` against a named peer (or local).

        Mirrors :meth:`edges_from_in_scope`. ``owning_scope=None`` is the
        local DB. Unreachable peers and schema-drift peer DBs return
        ``[]`` rather than raising — federation is opportunistic per #661.
        """
        if owning_scope is None:
            return self.edges_to(dst)
        conn = self._peer_conn(owning_scope)
        if conn is None:
            return []
        try:
            cur = conn.execute(
                "SELECT * FROM edges WHERE dst = ? ORDER BY src, type", (dst,)
            )
            return _in_use([_row_to_edge(r, has_writer=self._edges_has_writer) for r in cur.fetchall()])
        except sqlite3.OperationalError:
            return []

    def iter_all_edges(self) -> Iterator[Edge]:
        """Stream every edge in the store. Ordering is insertion order
        (sqlite ROWID). Used by graph-wide builders such as the signed
        Laplacian eigenbasis (#149)."""
        cur = self._conn.execute(f"SELECT * FROM edges WHERE {_EDGE_IN_USE}")  # noqa: S608 -- interpolates constant predicate _EDGE_IN_USE
        for r in cur:
            yield _row_to_edge(r, has_writer=self._edges_has_writer)

    def iter_incoming_anchor_text(self) -> Iterable[tuple[str, str]]:
        """Yield `(dst_belief_id, anchor_text)` for indexable edges whose
        `anchor_text` is non-NULL and non-empty, ordered by
        `(dst, src, type)` for deterministic iteration.

        Used by `aelfrice.bm25.BM25Index.build` to construct each
        belief's BM25F augmented document — the belief's own content
        plus the concatenation of its incoming edges' anchor text
        (replicated by a fixed weight).

        #1953: skips inter-turn `DERIVED_FROM` edges (Writer 2 on existing
        databases where `src` and `dst` come from different turns), while
        preserving intra-turn `DERIVED_FROM` anchors (Writer 1, same
        `created_at` and `session_id`) and all non-`DERIVED_FROM` typed
        edge anchors (Writer 3).

        One row per edge (not per belief); callers group by `dst`.
        """
        cur = self._conn.execute(
            "SELECT e.dst, e.anchor_text "  # noqa: S608 -- interpolates constant predicate _E_EDGE_IN_USE
            "FROM edges e "
            "LEFT JOIN beliefs bs ON bs.id = e.src "
            "LEFT JOIN beliefs bd ON bd.id = e.dst "
            "WHERE e.anchor_text IS NOT NULL AND e.anchor_text != '' "
            f"AND {_E_EDGE_IN_USE} "
            "AND ("
            "  e.type != ? "
            "  OR ("
            "    bs.id IS NOT NULL AND bd.id IS NOT NULL "
            "    AND bs.created_at = bd.created_at "
            "    AND bs.session_id IS bd.session_id"
            "  )"
            ") "
            "ORDER BY e.dst ASC, e.src ASC, e.type ASC",
            (EDGE_DERIVED_FROM,),
        )
        for row in cur.fetchall():
            yield (str(row["dst"]), str(row["anchor_text"]))

    def list_beliefs_for_indexing(self) -> list[tuple[str, str]]:
        """Return `[(belief_id, content)]` for every active belief, ordered
        by `belief_id ASC` for deterministic indexing.

        Soft-deleted beliefs (`valid_to NOT NULL` — GC'd phantoms or
        review-removed beliefs) are excluded so they cannot resurface via
        the BM25/BM25F retrieval lane, dedup, or relationship detection
        (#980). Determinism is preserved: the same store state yields the
        same id-ASC filtered set.

        Used by `aelfrice.bm25.BM25Index.build` to walk the corpus once
        and assemble the (n_docs × n_terms) sparse term-frequency
        matrix. The id-ASC order is the canonical row order of the
        index — `BM25Index.belief_ids[i]` lines up with row `i` of
        `tf` and entry `i` of `dl`.
        """
        cur = self._conn.execute(
            "SELECT id, content FROM beliefs "
            "WHERE valid_to IS NULL ORDER BY id ASC"
        )
        return [(str(r["id"]), str(r["content"])) for r in cur.fetchall()]

    def list_active_beliefs(
        self,
        *,
        limit: int | None = None,
        order: str = "id_asc",
    ) -> list[Belief]:
        """Return active beliefs (``valid_to IS NULL``) for bulk export.

        ``order``:
          * ``"id_asc"`` (default) — stable deterministic order by id;
            byte-identical re-export semantic for #630.
          * ``"recent"`` — newest first by ``created_at DESC`` then id
            ASC for tie-break.

        ``limit`` caps the SQL row count. ``None`` returns every active
        belief. Soft-deleted phantoms (``valid_to IS NOT NULL``) are
        always excluded — they're tombstones, not exportable content.
        """
        order_sql = {
            "id_asc": "ORDER BY id ASC",
            "recent": "ORDER BY created_at DESC, id ASC",
        }[order]
        cur = self._conn.execute(
            f"SELECT * FROM beliefs WHERE valid_to IS NULL "  # noqa: S608 -- order_sql is from a fixed 2-entry allowlist dict
            f"{order_sql} LIMIT ?",
            (-1 if limit is None else int(limit),),
        )
        return [_row_to_belief(r) for r in cur.fetchall()]

    def list_unlocked_active_beliefs(self) -> list[Belief]:
        """Return all active, unlocked, non-speculative beliefs ordered by id (#2031)."""
        cur = self._conn.execute(
            """
            SELECT b.*,
                   (SELECT COUNT(*) FROM belief_corroborations bc
                    WHERE bc.belief_id = b.id) AS corroboration_count
            FROM beliefs b
            WHERE b.valid_to IS NULL AND b.lock_level = ? AND b.type != ?
            ORDER BY b.id ASC
            """,
            (LOCK_NONE, BELIEF_SPECULATIVE),
        )
        return [_row_to_belief(r) for r in cur.fetchall()]

    def list_unlocked_core_candidates(
        self,
        *,
        min_corroboration: int = 2,
        min_posterior: float = 2.0 / 3.0,
        min_alpha_beta: float = 4.0,
        project_context: str | None = None,
    ) -> list[Belief]:
        """Return active unlocked beliefs meeting either core threshold."""
        ctx_sql, ctx_params = self._exploration_project_context_sql(
            project_context
        )
        cur = self._conn.execute(
            f"""
            SELECT b.*,
                   COALESCE(bc.cnt, 0) AS corroboration_count
            FROM beliefs b
            LEFT JOIN (
                SELECT bc_inner.belief_id, COUNT(*) AS cnt
                FROM belief_corroborations bc_inner
                JOIN beliefs b_elig ON b_elig.id = bc_inner.belief_id
                WHERE b_elig.valid_to IS NULL
                  AND b_elig.lock_level = 'none'
                GROUP BY bc_inner.belief_id
            ) bc ON bc.belief_id = b.id
            WHERE b.valid_to IS NULL
              AND b.lock_level = 'none'
              AND (
                (b.alpha + b.beta >= ? AND (b.alpha / (b.alpha + b.beta)) >= ?)
                OR COALESCE(bc.cnt, 0) >= ?
              )
              {ctx_sql}
            ORDER BY b.id ASC
            """,  # noqa: S608 -- ctx_sql is empty or a fixed parameterized predicate
            (min_alpha_beta, min_posterior, min_corroboration, *ctx_params),
        )
        return [_row_to_belief(r) for r in cur.fetchall()]

    # --- Setr: propagate_valence -----------------------------------------

    def _resolve_broker_confidence(
        self,
        current_id: str,
        src_id: str,
        src_confidence: float | None,
    ) -> float | None:
        """Return broker confidence `alpha / (alpha + beta)` for `current_id`."""
        if current_id == src_id and src_confidence is not None:
            return src_confidence
        broker_belief = self.get_belief(current_id)
        if broker_belief is None:
            return None
        broker_denom = broker_belief.alpha + broker_belief.beta
        return (broker_belief.alpha / broker_denom) if broker_denom > 0 else 0.0

    def _collect_valence_hop_candidates(
        self,
        frontier: list[tuple[str, float, int]],
        *,
        src_id: str,
        max_hops: int,
        min_threshold: float,
        src_confidence: float | None,
        visited: set[str],
    ) -> list[tuple[str, float, int]]:
        """Collect and sort strongest-first candidate deliveries for one BFS hop."""
        candidates: list[tuple[str, float, int]] = []
        for current_id, carried, hops in frontier:
            if hops >= max_hops or abs(carried) < min_threshold:
                continue
            broker = self._resolve_broker_confidence(
                current_id, src_id, src_confidence,
            )
            if broker is None:
                continue
            for edge in self.edges_from(current_id):
                if edge.dst == src_id or edge.dst in visited:
                    continue
                multiplier = EDGE_VALENCE.get(edge.type, 0.0)
                if multiplier == 0.0 or self.get_belief(edge.dst) is None:
                    continue
                delta = carried * multiplier * broker
                if abs(delta) >= min_threshold:
                    candidates.append((edge.dst, delta, hops + 1))
        # Strongest path first; `dst` breaks ties into a total order.
        candidates.sort(key=lambda c: (-abs(c[1]), c[0]))
        return candidates

    @staticmethod
    def _apply_valence_hop_candidates(
        candidates: list[tuple[str, float, int]],
        *,
        cap: float,
        mass_used: float,
        min_threshold: float,
        visited: set[str],
        applied: dict[str, float],
    ) -> tuple[list[tuple[str, float, int]], float]:
        """Credit one hop's sorted deliveries within the remaining mass budget."""
        next_frontier: list[tuple[str, float, int]] = []
        for dst_id, delta, next_hops in candidates:
            if dst_id in visited:
                continue
            remaining = cap - mass_used
            if remaining <= 0.0:
                break
            if abs(delta) > remaining:
                # Clip to the budget rather than dropping the delivery.
                # Skipping instead would make a cap below the first
                # delta swallow the entire event — with the default cap
                # the two are identical, because a single delta can
                # never exceed abs(valence) <= abs(valence) * max_hops.
                delta = remaining if delta > 0.0 else -remaining
                if abs(delta) < min_threshold:
                    break
            visited.add(dst_id)
            mass_used += abs(delta)
            applied[dst_id] = delta
            next_frontier.append((dst_id, delta, next_hops))
        return next_frontier, mass_used

    def propagate_valence(
        self,
        src_id: str,
        valence: float,
        max_hops: int = 3,
        min_threshold: float = 0.05,
        max_total_mass: float | None = None,
        src_confidence: float | None = None,
    ) -> dict[str, float]:
        """Propagate a valence signal outward through edges, attenuated by
        broker confidence.

        BFS over outbound edges. For a hop out of belief `b`, the carried
        magnitude is multiplied by::

            EDGE_VALENCE[edge.type] * confidence(b)

        where ``confidence(b) = b.alpha / (b.alpha + b.beta)`` — the
        *broker*, the belief the signal is travelling through. Before
        #1169 this multiplied by the confidence of the belief being
        *written to*, which meant the amount of evidence a belief
        received was proportional to how confident it already was:
        high-posterior beliefs absorbed the most positive signal, and
        low-confidence beliefs were structurally shielded from negative
        feedback because their small factor pushed the delta under
        `min_threshold`. That is a rich-get-richer loop with no
        evidential justification, and a candidate mechanism for the
        recorded junk-percolation ranking inversion.

        Each reachable belief is credited **exactly once** per walk, at
        the shallowest hop that reaches it, by the strongest path within
        that hop. Shortest-path-wins, not largest-magnitude-wins: a
        longer chain of strong edges can carry more than a short weak
        one (`A -RELATES_TO(0.3)-> X` delivers 0.27 while
        `A -SUPPORTS-> B -SUPPORTS-> X` would deliver 0.81), and the
        shallower path is the one taken. Magnitude is non-increasing
        *along* a path, since every `EDGE_VALENCE` magnitude and every
        confidence is <= 1 — but that says nothing about two different
        paths of different lengths, so hop count is the tie-break in
        practice. Deliberate: crediting by the maximum over all paths
        would mean deferring every delivery until the walk completes,
        and hop distance is itself evidence of relatedness. Accumulating per
        in-edge (the pre-#1169 behaviour) meant a diamond delivered 2x
        and a 5-way fan-in 5x the source signal — one `aelf confirm` on
        the root of a convergent subgraph could add α += ~20 to the
        node at the convergence point. It also let a cycle between two
        non-source beliefs re-deliver to them on every event.

        Determinism: `edges_from` is totally ordered, and within a hop
        candidates are ranked by `(-abs(delta), dst)` so the strongest
        path wins and ties break on id. The result is a function of the
        graph, not of edge insertion order or physical layout.

        Stops when |carried| < `min_threshold`, when the hop count
        exceeds `max_hops`, or when the mass budget is exhausted.

        `max_total_mass` bounds the total absolute evidence one event can
        inject, defaulting to ``abs(valence) * max_hops``. Candidates are
        considered strongest-first, so when the budget binds it is the
        weakest paths that are dropped; the delivery that straddles the
        boundary is clipped to what remains rather than skipped, so an
        explicitly small budget scales the walk down instead of
        cancelling it. Without a cap, total injected mass grows with
        graph size — a property of the substrate rather than of the
        user's single click.

        `src_confidence` overrides the broker factor for the first hop.
        `apply_feedback` passes the source's confidence as it was *before*
        the event, because that is the trust the inference was judged
        against; reading it back off the row would fold the event's own
        increment into the strength of its own propagation, which is the
        self-reinforcement #1058 set out to remove.

        Returns: dict mapping touched belief_id -> applied delta. The
        `src_id` itself is NOT included (it's the source, not a
        recipient) — a cycle back into the source is dropped rather than
        delivered, so the signal can never feed back into the belief
        that emitted it (#1058).
        """
        cap = (
            abs(valence) * max_hops if max_total_mass is None
            else abs(max_total_mass)
        )
        applied: dict[str, float] = {}
        mass_used = 0.0
        # Frontier entries: (belief_id, magnitude_carried_into_it, hops_taken)
        # The source contributes its outbound edges at hop 1.
        frontier: list[tuple[str, float, int]] = [(src_id, valence, 0)]
        visited: set[str] = {src_id}

        while frontier:
            # Collect this hop's candidate deliveries, then resolve them
            # together: a belief reachable by several paths in the same
            # hop must be credited once, by its strongest path. Across
            # hops the earlier (shallower) delivery wins — see the
            # shortest-path-wins note in the method docstring.
            candidates = self._collect_valence_hop_candidates(
                frontier,
                src_id=src_id,
                max_hops=max_hops,
                min_threshold=min_threshold,
                src_confidence=src_confidence,
                visited=visited,
            )
            frontier, mass_used = self._apply_valence_hop_candidates(
                candidates,
                cap=cap,
                mass_used=mass_used,
                min_threshold=min_threshold,
                visited=visited,
                applied=applied,
            )

        return applied

    # --- Onboard sessions -------------------------------------------------

    def insert_onboard_session(self, s: OnboardSession) -> None:
        self._conn.execute(
            """
            INSERT INTO onboard_sessions (
                session_id, repo_path, state, candidates_json,
                created_at, completed_at, pairs_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                s.session_id, s.repo_path, s.state, s.candidates_json,
                s.created_at, s.completed_at, s.pairs_json,
            ),
        )
        self._commit()

    def get_onboard_session(self, session_id: str) -> OnboardSession | None:
        cur = self._conn.execute(
            "SELECT * FROM onboard_sessions WHERE session_id = ?",
            (session_id,),
        )
        row = cur.fetchone()
        return _row_to_onboard_session(row) if row else None

    def complete_onboard_session(
        self, session_id: str, completed_at: str,
    ) -> bool:
        """Mark a pending session completed. Returns True if a row was
        updated, False if no pending session with that id existed.

        Idempotent: re-completing an already-completed session updates
        `completed_at` to the new timestamp but the state stays
        `completed`. Caller is responsible for ensuring the session
        wasn't already completed if that matters to it.
        """
        cur = self._conn.execute(
            """
            UPDATE onboard_sessions
            SET state = ?, completed_at = ?
            WHERE session_id = ?
            """,
            (ONBOARD_STATE_COMPLETED, completed_at, session_id),
        )
        self._commit()
        return cur.rowcount > 0

    def count_onboard_sessions(self, state: str | None = None) -> int:
        if state is None:
            cur = self._conn.execute(
                "SELECT COUNT(*) AS n FROM onboard_sessions"
            )
        else:
            cur = self._conn.execute(
                "SELECT COUNT(*) AS n FROM onboard_sessions WHERE state = ?",
                (state,),
            )
        row = cur.fetchone()
        return int(row["n"]) if row else 0

    def insert_onboard_rejection(
        self, belief_id: str, text: str, source: str, rejected_at: str,
    ) -> None:
        """Record a host classifier `persist=False` verdict (#801).

        Idempotent on `belief_id`: subsequent rejections of the same
        `(text, source)` pair refresh `rejected_at` to the latest run.
        """
        self._conn.execute(
            """
            INSERT INTO onboard_rejections (belief_id, text, source, rejected_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(belief_id) DO UPDATE SET rejected_at = excluded.rejected_at
            """,
            (belief_id, text, source, rejected_at),
        )
        self._commit()

    def delete_onboard_rejection(self, belief_id: str) -> bool:
        """Drop a rejection ledger entry. Returns True if a row was
        removed. Called when a previously-rejected sentence is accepted
        on a `--force` re-run so the ledger only carries currently-
        rejected entries.
        """
        cur = self._conn.execute(
            "DELETE FROM onboard_rejections WHERE belief_id = ?",
            (belief_id,),
        )
        self._commit()
        return cur.rowcount > 0

    def is_onboard_rejected(self, belief_id: str) -> bool:
        cur = self._conn.execute(
            "SELECT 1 FROM onboard_rejections WHERE belief_id = ? LIMIT 1",
            (belief_id,),
        )
        return cur.fetchone() is not None

    def list_onboard_rejection_ids(self) -> set[str]:
        """Set of all rejected belief_ids. Used to bulk-filter
        candidates without one SELECT per row.
        """
        cur = self._conn.execute("SELECT belief_id FROM onboard_rejections")
        return {row["belief_id"] for row in cur.fetchall()}

    def record_onboard_pair_labels(
        self, labels: list[tuple[str, str]], labeled_at: str,
    ) -> None:
        """Record `(pair_key, kind)` for each onboard candidate pair the
        host labeled, in one write.

        A pair can carry several kinds, one label each (a pair can both
        contradict and replace). A second label of the same kind for the
        same pair is ignored; `accept_classifications` refuses it before
        it gets here.
        """
        if not labels:
            return
        self._conn.executemany(
            """
            INSERT OR IGNORE INTO onboard_pair_labels (pair_key, kind, labeled_at)
            VALUES (?, ?, ?)
            """,
            [(key, kind, labeled_at) for key, kind in labels],
        )
        self._commit()

    def list_onboard_pair_label_keys(self) -> set[str]:
        """Every labeled pair key, to filter candidate pairs in bulk."""
        try:
            cur = self._conn.execute("SELECT DISTINCT pair_key FROM onboard_pair_labels")
        except sqlite3.OperationalError as exc:
            if _ONBOARD_PAIR_LABELS_MISSING in str(exc):
                return set()
            raise
        return {str(row["pair_key"]) for row in cur.fetchall()}

    def list_onboard_pair_labels(self) -> set[tuple[str, str]]:
        """Every `(pair_key, kind)` label in the ledger."""
        try:
            cur = self._conn.execute("SELECT pair_key, kind FROM onboard_pair_labels")
        except sqlite3.OperationalError as exc:
            if _ONBOARD_PAIR_LABELS_MISSING in str(exc):
                return set()
            raise
        return {(str(row["pair_key"]), str(row["kind"])) for row in cur.fetchall()}

    def count_onboard_rejections(self) -> int:
        cur = self._conn.execute(
            "SELECT COUNT(*) AS n FROM onboard_rejections"
        )
        row = cur.fetchone()
        return int(row["n"]) if row else 0

    def onboard_plan_fingerprint(self) -> str:
        """Read-only digest of store state that affects onboard candidate
        filtering and pair selection (#2090)."""
        b_row = self._conn.execute(
            """
            SELECT
                COUNT(*),
                COALESCE(MAX(rowid), 0),
                COALESCE(SUM(CASE WHEN valid_to IS NULL THEN 1 ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN lock_level = 'none' THEN 0 ELSE 1 END), 0),
                COALESCE(MAX(valid_to), ''),
                COALESCE(MAX(locked_at), ''),
                COALESCE(MAX(created_at), '')
            FROM beliefs
            """
        ).fetchone()
        r_row = self._conn.execute(
            """
            SELECT COUNT(*), COALESCE(MAX(rowid), 0), COALESCE(MAX(rejected_at), '')
            FROM onboard_rejections
            """
        ).fetchone()
        p_row = self._conn.execute(
            """
            SELECT COUNT(*), COALESCE(MAX(rowid), 0), COALESCE(MAX(labeled_at), '')
            FROM onboard_pair_labels
            """
        ).fetchone()
        payload = json.dumps(
            {
                "beliefs": list(b_row) if b_row is not None else [],
                "rejections": list(r_row) if r_row is not None else [],
                "pairs": list(p_row) if p_row is not None else [],
            },
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def list_pending_onboard_sessions(self) -> list[OnboardSession]:
        """All sessions in `pending` state, oldest first.

        Used by the polymorphic onboard handshake to expose `aelf:onboard()`
        with no args as a status call: "what sessions are awaiting host
        classification?".
        """
        cur = self._conn.execute(
            """
            SELECT * FROM onboard_sessions
            WHERE state = ?
            ORDER BY created_at ASC, session_id ASC
            """,
            (ONBOARD_STATE_PENDING,),
        )
        return [_row_to_onboard_session(r) for r in cur.fetchall()]

    # --- Core admission gate (#1638) ------------------------------------
    #
    # The label cache and the classifier batches. Labels are keyed by
    # (content_hash, classifier_version); nothing here touches a belief
    # row or its posterior. Writes commit at once outside `transaction()`
    # and ride the outer commit inside it.

    def create_core_gate_batch(
        self,
        items: Sequence[CoreGateBatchItem],
        *,
        classifier_version: str,
        origin: str,
        session_id: str | None,
        created_at: str,
    ) -> str:
        """Record one classifier batch and return its id.

        The id is `core_gate_batch_id(...)`, so it is deterministic.
        Re-creating an identical batch returns the existing id and writes
        nothing. A different batch that derives the same id raises
        `ValueError` rather than overwrite the first.

        Raises `ValueError` for an empty batch, one over
        `core_gate.MAX_BATCH`, repeated indexes or content hashes, or an
        origin outside `CORE_GATE_ORIGINS`. A repeated content hash is
        refused because both items would share one cache key, and the
        model could label them differently.
        """
        from aelfrice.core_gate import MAX_BATCH
        from aelfrice.models import CORE_GATE_ORIGINS

        if not items:
            raise ValueError("a core-gate batch needs at least one item")
        if len(items) > MAX_BATCH:
            raise ValueError(
                f"a core-gate batch holds at most {MAX_BATCH} items, "
                f"got {len(items)}"
            )
        indexes = [item.index for item in items]
        if len(set(indexes)) != len(indexes):
            raise ValueError("core-gate batch indexes must be unique")
        hashes = [item.content_hash for item in items]
        if len(set(hashes)) != len(hashes):
            raise ValueError("core-gate batch content hashes must be unique")
        if origin not in CORE_GATE_ORIGINS:
            raise ValueError(
                f"core-gate batch origin must be one of "
                f"{sorted(CORE_GATE_ORIGINS)}, got {origin!r}"
            )
        batch_id = core_gate_batch_id(classifier_version, hashes, created_at)
        items_json = _core_gate_items_json(items)
        cur = self._conn.execute(
            """
            INSERT OR IGNORE INTO core_gate_batches (
                batch_id, classifier_version, origin, session_id,
                items_json, created_at, accepted_at
            ) VALUES (?, ?, ?, ?, ?, ?, NULL)
            """,
            (
                batch_id, classifier_version, origin, session_id,
                items_json, created_at,
            ),
        )
        if cur.rowcount == 0:
            row = self._conn.execute(
                "SELECT classifier_version, origin, session_id, items_json "
                "FROM core_gate_batches WHERE batch_id = ?",
                (batch_id,),
            ).fetchone()
            same = row is not None and (
                row["classifier_version"], row["origin"],
                row["session_id"], row["items_json"],
            ) == (classifier_version, origin, session_id, items_json)
            if not same:
                raise ValueError(
                    f"core-gate batch id {batch_id} already names a "
                    f"different batch"
                )
        self._commit()
        return batch_id

    def get_core_gate_batch(self, batch_id: str) -> CoreGateBatch | None:
        """Return one batch by id, or None if no batch has that id."""
        row = self._conn.execute(
            "SELECT * FROM core_gate_batches WHERE batch_id = ?",
            (batch_id,),
        ).fetchone()
        return _row_to_core_gate_batch(row) if row is not None else None

    def core_gate_batch_sessions(self) -> dict[str, str]:
        """Return ``{batch_id: session_id}`` for batches with a session id."""
        try:
            rows = self._conn.execute(
                "SELECT batch_id, session_id FROM core_gate_batches "
                "WHERE session_id IS NOT NULL AND session_id != ''",
            ).fetchall()
        except sqlite3.OperationalError as exc:
            if "no such table: core_gate_batches" in str(exc):
                return {}
            raise
        return {str(r[0]): str(r[1]) for r in rows}

    def list_core_gate_session_candidates(
        self, session_id: str, classifier_version: str,
    ) -> list[Belief]:
        """`session_id`'s beliefs the session-end batch may still ask about,
        newest first, in one query (#1638).

        The SQL half of the Stop hook's candidate rule: the belief's
        `beliefs.session_id` is `session_id`, it is active and not
        user-locked, its content hash has no label under
        `classifier_version`, and the hash is not claimed by an open batch.
        The core rule itself needs the whole `Belief`, so the caller applies
        it to what this returns.

        **Claimed** means the hash is in a batch under `classifier_version`
        that is not accepted yet and is either this session's own
        `session_end` batch or a `doctor` batch. An accepted batch claims
        nothing. Accepting it labeled its hashes, and the label excludes
        them; when `aelf doctor core-gate --rerun` later deletes those
        labels, the hashes are unlabeled again and must be askable, unless
        the re-run's own open batch claims them. Another session's
        `session_end` batch can't hold this session's beliefs, since a
        belief has one `session_id`, so it is not read. A batch under
        another classifier version can't be accepted, so it claims nothing.
        An open batch counts as claimed whether or not anyone answered it,
        so a Stop never asks about a hash a previous Stop already asked
        about. An unanswered batch's beliefs stay unlabeled, and the
        `aelf doctor` drain batches them again.

        Only doctor batches created at or after this session's earliest
        belief are read: a batch holds beliefs that existed when it was
        emitted, so an older one can't hold this session's. A `--rerun`
        batch keeps its emit's `created_at`, but it holds only beliefs
        from that emit, so the bound still holds for it. Without the
        bound, every open doctor batch's items were parsed on every Stop:
        about 5 ms per 100 open batches of 50 items. `julianday()` compares
        the two timestamp forms (`...Z` from the hook, `...+00:00` with
        microseconds from `--emit` and ingest) as instants; a string
        comparison would order `12:00:00Z` after `12:00:00.5+00:00`.

        `rowid DESC` for the reason `list_lock_candidate_ids` gives;
        `idx_beliefs_session` serves the session conjunct. The rows come
        back whole, with `corroboration_count` as `get_belief` computes it,
        because the Stop hook runs this on every Stop and a `get_belief`
        per row doubled its cost.
        """
        cur = self._conn.execute(
            """
            SELECT b.*,
                   (SELECT COUNT(*) FROM belief_corroborations bc
                    WHERE bc.belief_id = b.id) AS corroboration_count
            FROM beliefs b
            WHERE b.session_id = ?
              AND b.valid_to IS NULL
              AND b.lock_level != ?
              AND NOT EXISTS (
                SELECT 1 FROM core_gate_labels l
                WHERE l.content_hash = b.content_hash
                  AND l.classifier_version = ?
              )
              AND b.content_hash NOT IN (
                SELECT json_extract(je.value, '$.content_hash')
                FROM core_gate_batches cb, json_each(cb.items_json) je
                WHERE cb.classifier_version = ?
                  AND cb.accepted_at IS NULL
                  AND (
                    (cb.origin = ? AND cb.session_id = ?)
                    OR (
                      cb.origin = ?
                      AND julianday(cb.created_at) >= (
                        SELECT MIN(julianday(s.created_at)) FROM beliefs s
                        WHERE s.session_id = ?
                      )
                    )
                  )
              )
            ORDER BY b.rowid DESC
            """,
            (
                session_id, LOCK_USER, classifier_version, classifier_version,
                CORE_GATE_ORIGIN_SESSION_END, session_id, CORE_GATE_ORIGIN_DOCTOR,
                session_id,
            ),
        )
        return [_row_to_belief(r) for r in cur.fetchall()]

    def core_gate_labels_for(
        self, content_hashes: Iterable[str], classifier_version: str | None,
    ) -> dict[str, str]:
        """Map each content hash labeled under `classifier_version` to its
        label. Hashes with no label under that version are absent. A None
        version (the classifier's source is missing, #1719) matches no
        label: `classifier_version` is `NOT NULL` and the query compares
        with `=`, which is never true against NULL.

        One `IN (...)` query per `_CORE_GATE_LOOKUP_CHUNK` hashes, so a
        caller looks up a whole selection at once, never per belief.

        A store without the `core_gate_labels` table has no labels, so this
        returns an empty map rather than raising. That is a store written
        before the table existed and opened `read_only=True`, which runs no
        migration (`db_paths.open_store_for_read` falls back to such a
        handle). Every other `OperationalError` propagates.
        """
        unique = sorted(set(content_hashes))
        out: dict[str, str] = {}
        for start in range(0, len(unique), _CORE_GATE_LOOKUP_CHUNK):
            chunk = unique[start:start + _CORE_GATE_LOOKUP_CHUNK]
            try:
                rows = self._conn.execute(
                    "SELECT content_hash, label FROM core_gate_labels "
                    "WHERE classifier_version = ? "
                    "AND content_hash IN (SELECT je.value FROM json_each(?) je)",
                    (classifier_version, json.dumps(chunk)),
                ).fetchall()
            except sqlite3.OperationalError as exc:
                if "no such table: core_gate_labels" in str(exc):
                    return {}
                raise
            for row in rows:
                out[str(row["content_hash"])] = str(row["label"])
        return out

    def gate_core_candidates(
        self, candidates: Sequence[Belief], episodes: dict[str, int],
    ) -> tuple[list[Belief], dict[str, str]]:
        """Apply the #1638 core admission gate to a core selection.

        `candidates` are unlocked beliefs that already meet today's
        non-lock core rule; `episodes` is `corroboration_episodes()`.
        Returns the admitted candidates, in their given order, and the
        labels the lookup found, keyed by content hash.

        The labels are read in one lookup for the whole selection
        (`core_gate_labels_for`), keyed by each belief's
        `beliefs.content_hash` and the current `CLASSIFIER_VERSION`, so a
        label made under another classifier is not seen. The rule itself is
        `core_gate.admit`: a belief with no label passes through. Every core
        consumer (`aelf core`, the SessionStart `<core>` lane, and the
        `aelf doctor --gc-filesystem-corroboration` report) calls this, so
        none can drift from the others.

        With no candidates it returns at once, without importing
        `core_gate` or querying the store. When `CLASSIFIER_VERSION` is None
        (the classifier's source is missing, #1719) it admits none: the
        gate can't tell which beliefs its labels keep out, so it fails
        closed rather than letting them back into core.
        """
        if not candidates:
            return [], {}
        from aelfrice.core_gate import CLASSIFIER_VERSION, admit  # noqa: PLC0415

        if CLASSIFIER_VERSION is None:
            return [], {}
        from aelfrice.models import (  # noqa: PLC0415
            episode_qualified_corroborations,
        )

        labels = self.core_gate_labels_for(
            (b.content_hash for b in candidates), CLASSIFIER_VERSION,
        )
        admitted = [
            b for b in candidates
            if admit(
                labels.get(b.content_hash),
                episode_qualified_corroborations(
                    b.corroboration_count, episodes.get(b.id, 0),
                ),
            )
        ]
        return admitted, labels

    def put_core_gate_labels(
        self,
        labels: dict[str, str],
        *,
        classifier_version: str,
        batch_id: str | None,
        labeled_at: str,
    ) -> int:
        """Upsert `{content_hash: label}` under `classifier_version`.

        A hash already labeled under that version takes the new label,
        timestamp, and batch: the latest accepted label wins. The table's
        CHECK refuses a label outside A, B, and C. Returns the number of
        rows written.
        """
        self._conn.executemany(
            """
            INSERT INTO core_gate_labels (
                content_hash, classifier_version, label, labeled_at, batch_id
            ) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(content_hash, classifier_version) DO UPDATE SET
                label = excluded.label,
                labeled_at = excluded.labeled_at,
                batch_id = excluded.batch_id
            """,
            [
                (h, classifier_version, label, labeled_at, batch_id)
                for h, label in sorted(labels.items())
            ],
        )
        self._commit()
        return len(labels)

    def mark_core_gate_batch_accepted(
        self, batch_id: str, accepted_at: str,
    ) -> bool:
        """Stamp `accepted_at` on a batch not yet accepted.

        Returns False, and changes nothing, when no batch has that id or
        the batch was already accepted, so a batch is accepted once.
        """
        cur = self._conn.execute(
            "UPDATE core_gate_batches SET accepted_at = ? "
            "WHERE batch_id = ? AND accepted_at IS NULL",
            (accepted_at, batch_id),
        )
        self._commit()
        return cur.rowcount > 0

    def accept_core_gate_batch(
        self,
        batch_id: str,
        labels_by_index: dict[int, str],
        *,
        classifier_version: str,
        accepted_at: str,
    ) -> CoreGateBatch:
        """Cache a batch's labels and mark it accepted, atomically.

        Runs in one `BEGIN IMMEDIATE` transaction that re-reads the batch
        under the write lock, so two concurrent accepts of one batch
        cannot both succeed. Raises `CoreGateAcceptRefused`, writing
        nothing, when the batch is unknown, already accepted, or was
        emitted under a classifier version other than
        `classifier_version`, or when `labels_by_index` does not label
        exactly the batch's indexes with A, B, or C. Returns the batch as
        it was before acceptance.
        """
        with self.transaction(immediate=True):
            batch = self.get_core_gate_batch(batch_id)
            if batch is None:
                raise CoreGateAcceptRefused(f"no core-gate batch {batch_id}")
            if batch.accepted_at is not None:
                raise CoreGateAcceptRefused(
                    f"batch {batch_id} was already accepted at "
                    f"{batch.accepted_at}"
                )
            if batch.classifier_version != classifier_version:
                raise CoreGateAcceptRefused(
                    f"batch {batch_id} was emitted under "
                    f"{batch.classifier_version}, not the current "
                    f"{classifier_version}; emit a new batch"
                )
            by_index = {item.index: item for item in batch.items}
            if set(labels_by_index) != set(by_index):
                raise CoreGateAcceptRefused(
                    f"labels do not cover exactly the indexes of batch "
                    f"{batch_id}"
                )
            bad = sorted(
                i for i, label in labels_by_index.items()
                if label not in ("A", "B", "C")
            )
            if bad:
                raise CoreGateAcceptRefused(
                    f"labels for indexes {bad} are not A, B, or C"
                )
            if not self.mark_core_gate_batch_accepted(batch_id, accepted_at):
                raise CoreGateAcceptRefused(
                    f"batch {batch_id} was accepted concurrently"
                )
            self.put_core_gate_labels(
                {
                    by_index[i].content_hash: label
                    for i, label in labels_by_index.items()
                },
                classifier_version=classifier_version,
                batch_id=batch_id,
                labeled_at=accepted_at,
            )
        return batch

    def list_open_core_gate_batches(
        self, *, origin: str, classifier_version: str,
    ) -> list[CoreGateBatch]:
        """The batches of `origin` emitted under `classifier_version` that
        are not accepted yet, oldest first (`created_at`, then `batch_id`).

        `aelf doctor core-gate --emit` reads these so that a second emit
        prints a still-open batch again rather than batching its beliefs a
        second time.
        """
        rows = self._conn.execute(
            "SELECT * FROM core_gate_batches "
            "WHERE origin = ? AND classifier_version = ? "
            "AND accepted_at IS NULL "
            "ORDER BY created_at ASC, batch_id ASC",
            (origin, classifier_version),
        ).fetchall()
        return [_row_to_core_gate_batch(r) for r in rows]

    def core_gate_label_hashes_of_batch(
        self, batch_id: str, classifier_version: str,
    ) -> set[str]:
        """The content hashes whose label under `classifier_version` that
        batch still owns (`core_gate_labels.batch_id`).

        A hash a later batch relabeled belongs to the later batch, so it is
        absent here.
        """
        rows = self._conn.execute(
            "SELECT content_hash FROM core_gate_labels "
            "WHERE batch_id = ? AND classifier_version = ?",
            (batch_id, classifier_version),
        ).fetchall()
        return {str(r["content_hash"]) for r in rows}

    def delete_core_gate_labels_of_batch(
        self, batch_id: str, classifier_version: str,
    ) -> int:
        """Delete the labels under `classifier_version` that batch still
        owns, and return how many rows went.

        Only rows still carrying `batch_id` are deleted: a label a later
        batch wrote for the same hash is that batch's verdict and stays.
        Commits at once outside `transaction()` and rides the outer commit
        inside it.
        """
        cur = self._conn.execute(
            "DELETE FROM core_gate_labels "
            "WHERE batch_id = ? AND classifier_version = ?",
            (batch_id, classifier_version),
        )
        self._commit()
        return cur.rowcount

    def reopen_core_gate_batch(self, batch_id: str) -> bool:
        """Clear `accepted_at` on an accepted batch so it can be accepted
        again. Returns False, and changes nothing, for an unknown batch or
        one not accepted."""
        cur = self._conn.execute(
            "UPDATE core_gate_batches SET accepted_at = NULL "
            "WHERE batch_id = ? AND accepted_at IS NOT NULL",
            (batch_id,),
        )
        self._commit()
        return cur.rowcount > 0

    def core_gate_subset_reruns(self, batch_id: str) -> set[str]:
        """The subset re-run batches in `batch_id`'s doctor emit run.

        A subset re-run is the batch `aelf doctor core-gate --rerun`
        creates when some of the re-run batch's beliefs dropped out: it
        carries the run's `created_at` and holds a strict subset of the
        original batch's content hashes. The batches an emit creates are
        disjoint, and a whole-batch re-run reopens the original row, so a
        batch whose hashes are a strict subset of another batch's in the
        same run is exactly a subset re-run. Derived from `items_json`, so
        no column records it. Empty for an unknown or non-doctor batch.
        """
        rows = self._conn.execute(
            """
            SELECT b.batch_id AS batch_id, b.items_json AS items_json
            FROM core_gate_batches AS run
            JOIN core_gate_batches AS b
              ON b.origin = run.origin
             AND b.classifier_version = run.classifier_version
             AND b.created_at = run.created_at
            WHERE run.batch_id = ? AND run.origin = ?
            """,
            (batch_id, CORE_GATE_ORIGIN_DOCTOR),
        ).fetchall()
        hashes = {
            str(r["batch_id"]): frozenset(
                str(d["content_hash"]) for d in json.loads(r["items_json"])
            )
            for r in rows
        }
        return {
            bid for bid, hs in hashes.items()
            if any(hs < other for o, other in hashes.items() if o != bid)
        }

    def core_gate_run_label_counts(
        self, batch_id: str,
    ) -> dict[str, tuple[int, int]]:
        """C labels and all labels per accepted batch in `batch_id`'s emit run.

        An emit run is one `aelf doctor core-gate --emit` call. Every batch
        it creates carries the run's single `created_at`, which is also
        part of each batch id, so the run is the doctor batches that share
        `batch_id`'s `created_at` and classifier version. Session-end
        batches have no run, so a batch that is unknown or isn't a doctor
        batch maps to `{}`.

        Returns `{batch_id: (c_labels, labels)}` for the run's batches
        that own label rows (`core_gate_labels.batch_id`). Only an accept
        writes label rows, so a batch not accepted yet is absent. A label
        that a later batch replaced counts for the later batch. One
        grouped read.
        """
        rows = self._conn.execute(
            """
            SELECT b.batch_id AS batch_id,
                   SUM(CASE WHEN l.label = 'C' THEN 1 ELSE 0 END) AS c_labels,
                   COUNT(l.content_hash) AS labels
            FROM core_gate_batches AS run
            JOIN core_gate_batches AS b
              ON b.origin = run.origin
             AND b.classifier_version = run.classifier_version
             AND b.created_at = run.created_at
            JOIN core_gate_labels AS l
              ON l.batch_id = b.batch_id
             AND l.classifier_version = b.classifier_version
            WHERE run.batch_id = ? AND run.origin = ?
            GROUP BY b.batch_id
            ORDER BY b.batch_id
            """,
            (batch_id, CORE_GATE_ORIGIN_DOCTOR),
        ).fetchall()
        return {
            str(r["batch_id"]): (int(r["c_labels"]), int(r["labels"]))
            for r in rows
        }

    def create_session(
        self,
        model: str | None = None,
        project_context: str | None = None,
    ) -> Session:
        """Open an ingest session and persist it to the sessions table.

        Returns a Session handle whose `id` callers pass to ingest_turn /
        ingest_jsonl as `session_id` to tag every belief inserted under
        the session. Pair with `complete_session(id)` at the end of a
        logical group; orphaned sessions are harmless.

        Per the open question in docs/design/ingest_enrichment.md the session
        row is written immediately rather than lazily on first belief
        insert; the rare empty-session row is left to future GC.
        """
        s = Session(
            id=secrets.token_hex(16),
            started_at=datetime.now(timezone.utc).isoformat(),
            completed_at=None,
            model=model,
            project_context=project_context,
        )
        self._conn.execute(
            """
            INSERT INTO sessions (id, started_at, completed_at, model, project_context)
            VALUES (?, ?, ?, ?, ?)
            """,
            (s.id, s.started_at, s.completed_at, s.model, s.project_context),
        )
        self._commit()
        return s

    def complete_session(self, session_id: str) -> None:
        """Stamp the session row with completed_at. Idempotent.

        A second call on an already-completed session refreshes the
        timestamp rather than failing. Calls on unknown ids are silent
        no-ops (the UPDATE matches zero rows) — this matches the
        spec's idempotency requirement.
        """
        self._conn.execute(
            "UPDATE sessions SET completed_at = ? WHERE id = ?",
            (datetime.now(timezone.utc).isoformat(), session_id),
        )
        self._commit()

    def get_session(self, session_id: str) -> Session | None:
        cur = self._conn.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        )
        row = cur.fetchone()
        return _row_to_session(row) if row else None

    # --- Commit-triple cleanup & byte-for-byte undo (#2051) ---------------

    _COMMIT_TRIPLE_UNDO_TABLE: Final[str] = "commit_triple_cleanup_undo"
    _BELIEF_CHILD_TABLES: Final[tuple[str, ...]] = (
        "belief_versions",
        "belief_entities",
        "belief_corroborations",
        "feedback_history",
        "deferred_feedback_queue",
        "belief_documents",
        "injection_events",
        "belief_touches",
        "belief_categories",
    )
    _RESTORABLE_TABLES: Final[frozenset[str]] = frozenset({
        "beliefs",
        "beliefs_fts",
        "edges",
        "edge_log",
        "edge_versions",
        "belief_support_evidence",
        *_BELIEF_CHILD_TABLES,
    })

    def list_all_beliefs_including_retired(self) -> list[Belief]:
        """All rows in ``beliefs`` (active and retired), ordered by id."""
        cur = self._conn.execute("SELECT * FROM beliefs ORDER BY id ASC")
        return [_row_to_belief(r) for r in cur.fetchall()]

    def list_all_edges_including_onboard(self) -> list[Edge]:
        """All rows in ``edges`` (including onboard-written), sorted."""
        cur = self._conn.execute(
            "SELECT * FROM edges ORDER BY src ASC, dst ASC, type ASC"
        )
        return [_row_to_edge(r, has_writer=self._edges_has_writer) for r in cur.fetchall()]

    def list_ingest_log_belief_sources(self) -> dict[str, set[str]]:
        """Map each derived belief_id to the set of ingest_log source_kinds."""
        out: dict[str, set[str]] = {}
        cur = self._conn.execute(
            """
            SELECT je.value AS belief_id, il.source_kind AS source_kind
            FROM ingest_log il, json_each(il.derived_belief_ids) je
            WHERE il.derived_belief_ids IS NOT NULL
              AND json_valid(il.derived_belief_ids)
            """
        )
        for r in cur.fetchall():
            out.setdefault(str(r["belief_id"]), set()).add(str(r["source_kind"]))
        return out

    def list_beliefs_corroborated_by(self, source_type: str) -> set[str]:
        """Ids of beliefs with a corroboration row of ``source_type``."""
        cur = self._conn.execute(
            "SELECT DISTINCT belief_id FROM belief_corroborations "
            "WHERE source_type = ?",
            (source_type,),
        )
        return {str(r[0]) for r in cur.fetchall()}

    def list_commit_ingest_session_ids(self) -> set[str]:
        """Session ids created by commit-ingest."""
        cur = self._conn.execute(
            "SELECT id FROM sessions WHERE model = 'commit-ingest'"
        )
        return {str(r[0]) for r in cur.fetchall()}

    def _validate_restorable_cols(self, tbl: str, cols: Sequence[str]) -> None:
        """Verify ``tbl`` is allowlisted and ``cols`` exist on that table."""
        if tbl not in self._RESTORABLE_TABLES:
            raise ValueError(f"unexpected undo table: {tbl!r}")
        allowed = {
            str(r["name"])
            for r in self._conn.execute(f"PRAGMA table_info({tbl})").fetchall()
        }
        if not cols or not set(cols).issubset(allowed):
            raise ValueError(f"unexpected undo columns for {tbl!r}: {cols!r}")

    def _has_commit_triple_undo_table(self) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (self._COMMIT_TRIPLE_UNDO_TABLE,),
        ).fetchone()
        return row is not None

    def _ensure_commit_triple_undo_table(self) -> None:
        self._conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {self._COMMIT_TRIPLE_UNDO_TABLE} (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                kind       TEXT NOT NULL,
                table_name TEXT NOT NULL,
                row_json   TEXT NOT NULL
            )
            """
        )

    @staticmethod
    def _encode_sqlite_val(val: object) -> object:
        if val is None:
            return None
        if isinstance(val, bool):
            return ["i", int(val)]
        if isinstance(val, int):
            return ["i", val]
        if isinstance(val, float):
            return ["f", val.hex()]
        if isinstance(val, bytes):
            return ["b", val.hex()]
        if isinstance(val, str):
            return ["s", val]
        return ["s", str(val)]

    @staticmethod
    def _decode_sqlite_val(tagged: object) -> object:
        if tagged is None:
            return None
        if isinstance(tagged, list) and len(tagged) == 2:
            tag, raw = tagged[0], tagged[1]
            if tag == "i" and isinstance(raw, int):
                return raw
            if tag == "f" and isinstance(raw, str):
                return float.fromhex(raw)
            if tag == "b" and isinstance(raw, str):
                return bytes.fromhex(raw)
            if tag == "s" and isinstance(raw, str):
                return raw
        raise ValueError(f"invalid encoded sqlite value: {tagged!r}")

    def _snapshot_cursor_rows(
        self,
        kind: str,
        table_name: str,
        cur: sqlite3.Cursor,
    ) -> int:
        rows = cur.fetchall()
        if not rows:
            return 0
        cols = [str(d[0]) for d in (cur.description or ())]
        entries: list[tuple[str, str, str]] = []
        for r in rows:
            vals = [self._encode_sqlite_val(r[c]) for c in cols]
            payload = json.dumps(
                {"cols": cols, "vals": vals},
                separators=(",", ":"),
            )
            entries.append((kind, table_name, payload))
        self._conn.executemany(
            f"INSERT INTO {self._COMMIT_TRIPLE_UNDO_TABLE} "  # noqa: S608 -- _COMMIT_TRIPLE_UNDO_TABLE is a class Final constant
            "(kind, table_name, row_json) VALUES (?, ?, ?)",
            entries,
        )
        return len(entries)

    def commit_triple_undo_counts(self) -> tuple[int, int]:
        """Return ``(edges_count, beliefs_count)`` in the undo snapshot."""
        if not self._has_commit_triple_undo_table():
            return (0, 0)
        row = self._conn.execute(
            f"SELECT "  # noqa: S608 -- _COMMIT_TRIPLE_UNDO_TABLE is a class Final constant
            f"COALESCE(SUM(CASE WHEN kind = 'edge' THEN 1 ELSE 0 END), 0), "
            f"COALESCE(SUM(CASE WHEN kind = 'belief' THEN 1 ELSE 0 END), 0) "
            f"FROM {self._COMMIT_TRIPLE_UNDO_TABLE}"
        ).fetchone()
        if row is None:
            return (0, 0)
        return (int(row[0]), int(row[1]))

    def _expand_incident_edges(
        self,
        edge_set: set[tuple[str, str, str]],
        unique_bids: Sequence[str],
    ) -> list[tuple[str, str, str]]:
        """Expand `edge_set` with any edges incident to `unique_bids`."""
        expanded = set(edge_set)
        for bid in unique_bids:
            cur = self._conn.execute(
                "SELECT src, dst, type FROM edges WHERE src = ? OR dst = ?",
                (bid, bid),
            )
            for r in cur.fetchall():
                expanded.add((str(r["src"]), str(r["dst"]), str(r["type"])))
        return sorted(expanded)

    def _capture_pre_purge_ingest_logs(
        self,
        unique_bids: Sequence[str],
    ) -> dict[str, tuple[str, str | None]]:
        """Snapshot pre-purge `ingest_log` payloads referencing `unique_bids`."""
        pre_purge_logs: dict[str, tuple[str, str | None]] = {}
        for bid in unique_bids:
            cur = self._conn.execute(
                "SELECT id, raw_text, raw_meta FROM ingest_log "
                "WHERE raw_text != '' AND derived_belief_ids IS NOT NULL "
                "AND instr(derived_belief_ids, ?) > 0",
                (bid,),
            )
            for r in cur.fetchall():
                lid = str(r["id"])
                if lid not in pre_purge_logs:
                    rm = r["raw_meta"]
                    pre_purge_logs[lid] = (
                        str(r["raw_text"]),
                        str(rm) if rm is not None else None,
                    )
        return pre_purge_logs

    def _snapshot_support_evidence_for_beliefs(
        self,
        unique_bids: Sequence[str],
    ) -> None:
        """Deduplicated snapshot of `belief_support_evidence` rows for deleted beliefs."""
        if not unique_bids:
            return
        bid_set = set(unique_bids)
        seen_support_evidence: set[tuple[object, ...]] = set()
        for bid in unique_bids:
            cur = self._conn.execute(
                "SELECT * FROM belief_support_evidence "
                "WHERE supporter_id = ? OR target_id = ?",
                (bid, bid),
            )
            cols = [str(d[0]) for d in (cur.description or ())]
            for r in cur.fetchall():
                key = (
                    r["supporter_id"],
                    r["target_id"],
                    r["kind"],
                    r["target_sentence_index"],
                )
                if key in seen_support_evidence:
                    continue
                if (
                    str(r["supporter_id"]) in bid_set
                    or str(r["target_id"]) in bid_set
                ):
                    seen_support_evidence.add(key)
                    vals = [self._encode_sqlite_val(r[c]) for c in cols]
                    payload = json.dumps(
                        {"cols": cols, "vals": vals},
                        separators=(",", ":"),
                    )
                    self._conn.execute(
                        f"INSERT INTO {self._COMMIT_TRIPLE_UNDO_TABLE} "  # noqa: S608 -- _COMMIT_TRIPLE_UNDO_TABLE is a class Final constant
                        "(kind, table_name, row_json) VALUES (?, ?, ?)",
                        ("child", "belief_support_evidence", payload),
                    )

    def _snapshot_deleted_beliefs(
        self,
        unique_bids: Sequence[str],
    ) -> int:
        """Snapshot beliefs and all belief-child rows before deletion."""
        deleted_beliefs = 0
        for bid in unique_bids:
            deleted_beliefs += self._snapshot_cursor_rows(
                "belief",
                "beliefs",
                self._conn.execute(
                    "SELECT * FROM beliefs WHERE id = ?", (bid,)
                ),
            )
            self._snapshot_cursor_rows(
                "child",
                "beliefs_fts",
                self._conn.execute(
                    "SELECT id, content FROM beliefs_fts WHERE id = ?",
                    (bid,),
                ),
            )
            for tbl in self._BELIEF_CHILD_TABLES:
                self._snapshot_cursor_rows(
                    "child",
                    tbl,
                    self._conn.execute(
                        f"SELECT * FROM {tbl} WHERE belief_id = ?", (bid,)  # noqa: S608 -- tbl is from class Final tuple _BELIEF_CHILD_TABLES
                    ),
                )
        self._snapshot_support_evidence_for_beliefs(unique_bids)
        return deleted_beliefs

    def _snapshot_deleted_edges_and_edge_log(
        self,
        sorted_edges: Sequence[tuple[str, str, str]],
        edge_keys: Sequence[tuple[str, str, str]],
        unique_bids: Sequence[str],
    ) -> tuple[int, list[tuple[str, str, str]]]:
        """Snapshot edges, `edge_versions`, and `edge_log` rows before deletion."""
        deleted_edges = 0
        for src, dst, etype in sorted_edges:
            deleted_edges += self._snapshot_cursor_rows(
                "edge",
                "edges",
                self._conn.execute(
                    "SELECT * FROM edges WHERE src = ? AND dst = ? AND type = ?",
                    (src, dst, etype),
                ),
            )
            self._snapshot_cursor_rows(
                "child",
                "edge_versions",
                self._conn.execute(
                    "SELECT * FROM edge_versions "
                    "WHERE src = ? AND dst = ? AND type = ?",
                    (src, dst, etype),
                ),
            )

        has_edge_log = (
            self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'edge_log'"
            ).fetchone()
            is not None
        )
        sorted_edge_log: list[tuple[str, str, str]] = []
        if has_edge_log:
            edge_log_set: set[tuple[str, str, str]] = set(edge_keys)
            for bid in unique_bids:
                cur = self._conn.execute(
                    "SELECT src, dst, type FROM edge_log WHERE src = ? OR dst = ?",
                    (bid, bid),
                )
                for r in cur.fetchall():
                    edge_log_set.add((str(r["src"]), str(r["dst"]), str(r["type"])))
            sorted_edge_log = sorted(edge_log_set)
            for src, dst, etype in sorted_edge_log:
                self._snapshot_cursor_rows(
                    "edge_log",
                    "edge_log",
                    self._conn.execute(
                        "SELECT * FROM edge_log WHERE src = ? AND dst = ? AND type = ?",
                        (src, dst, etype),
                    ),
                )
        return (deleted_edges, sorted_edge_log)

    def _delete_commit_triple_targets_and_record_log_undo(
        self,
        *,
        sorted_edges: Sequence[tuple[str, str, str]],
        sorted_edge_log: Sequence[tuple[str, str, str]],
        unique_bids: Sequence[str],
        pre_purge_logs: dict[str, tuple[str, str | None]],
    ) -> None:
        """Delete snapshotted edges/beliefs, purge `ingest_log`, and save log undo."""
        for src, dst, etype in sorted_edges:
            self._conn.execute(
                "DELETE FROM edges WHERE src = ? AND dst = ? AND type = ?",
                (src, dst, etype),
            )
            self._conn.execute(
                "DELETE FROM edge_versions "
                "WHERE src = ? AND dst = ? AND type = ?",
                (src, dst, etype),
            )
        for src, dst, etype in sorted_edge_log:
            self._conn.execute(
                "DELETE FROM edge_log WHERE src = ? AND dst = ? AND type = ?",
                (src, dst, etype),
            )

        for bid in unique_bids:
            self._conn.execute("DELETE FROM beliefs_fts WHERE id = ?", (bid,))
            self._conn.execute(
                "DELETE FROM belief_support_evidence "
                "WHERE supporter_id = ? OR target_id = ?",
                (bid, bid),
            )
            for tbl in self._BELIEF_CHILD_TABLES:
                self._conn.execute(
                    f"DELETE FROM {tbl} WHERE belief_id = ?", (bid,)  # noqa: S608 -- tbl is from class Final tuple _BELIEF_CHILD_TABLES
                )
            self._conn.execute("DELETE FROM beliefs WHERE id = ?", (bid,))
            self._purge_ingest_text(bid)

        for lid in sorted(pre_purge_logs):
            row_now = self._conn.execute(
                "SELECT raw_text FROM ingest_log WHERE id = ?", (lid,)
            ).fetchone()
            if row_now is not None and str(row_now["raw_text"]) == "":
                old_text, old_meta = pre_purge_logs[lid]
                payload = json.dumps(
                    {
                        "id": lid,
                        "raw_text": old_text,
                        "raw_meta": old_meta,
                    },
                    separators=(",", ":"),
                )
                self._conn.execute(
                    f"INSERT INTO {self._COMMIT_TRIPLE_UNDO_TABLE} "  # noqa: S608 -- _COMMIT_TRIPLE_UNDO_TABLE is a class Final constant
                    "(kind, table_name, row_json) VALUES (?, ?, ?)",
                    ("ingest_log_restore", "ingest_log", payload),
                )

    def backup_and_delete_commit_triple_rows(
        self,
        edge_keys: Sequence[tuple[str, str, str]],
        belief_ids: Sequence[str],
    ) -> tuple[int, int]:
        """Snapshot and delete the named edges and stub beliefs (#2051).

        All deleted rows (including cascade/index/version/audit rows and
        purged ``ingest_log`` payloads) are backed up in
        ``commit_triple_cleanup_undo`` for byte-for-byte restoration until
        explicit purge.
        """
        unique_bids = sorted(set(belief_ids))
        edge_set: set[tuple[str, str, str]] = set(edge_keys)
        if not edge_set and not unique_bids:
            return (0, 0)

        with self.transaction(immediate=True):
            self._ensure_commit_triple_undo_table()
            sorted_edges = self._expand_incident_edges(edge_set, unique_bids)
            pre_purge_logs = self._capture_pre_purge_ingest_logs(unique_bids)
            deleted_beliefs = self._snapshot_deleted_beliefs(unique_bids)
            deleted_edges, sorted_edge_log = (
                self._snapshot_deleted_edges_and_edge_log(
                    sorted_edges, edge_keys, unique_bids,
                )
            )
            self._delete_commit_triple_targets_and_record_log_undo(
                sorted_edges=sorted_edges,
                sorted_edge_log=sorted_edge_log,
                unique_bids=unique_bids,
                pre_purge_logs=pre_purge_logs,
            )
            self._commit_mutation(structural=True)
        return (deleted_edges, deleted_beliefs)

    @staticmethod
    def _partition_commit_triple_undo_rows(
        rows: Sequence[sqlite3.Row],
    ) -> _CommitTripleUndoBuckets:
        """Group rows from `commit_triple_cleanup_undo` by restore phase."""
        belief_rows: list[tuple[str, str]] = []
        fts_rows: list[tuple[str, str]] = []
        edge_rows: list[tuple[str, str]] = []
        edge_log_rows: list[tuple[str, str]] = []
        child_rows: list[tuple[str, str]] = []
        log_restores: list[str] = []

        for r in rows:
            kind = str(r["kind"])
            tbl = str(r["table_name"])
            raw_json = str(r["row_json"])
            if kind == "belief":
                belief_rows.append((tbl, raw_json))
            elif kind == "edge":
                edge_rows.append((tbl, raw_json))
            elif kind == "edge_log":
                edge_log_rows.append((tbl, raw_json))
            elif kind == "child":
                if tbl == "beliefs_fts":
                    fts_rows.append((tbl, raw_json))
                else:
                    child_rows.append((tbl, raw_json))
            elif kind == "ingest_log_restore":
                log_restores.append(raw_json)
        return _CommitTripleUndoBuckets(
            belief_rows=belief_rows,
            fts_rows=fts_rows,
            edge_rows=edge_rows,
            edge_log_rows=edge_log_rows,
            child_rows=child_rows,
            log_restores=log_restores,
        )

    def _decode_undo_by_col(
        self,
        raw_json: str,
    ) -> tuple[list[str], list[object], dict[str, object]]:
        """Parse an undo JSON payload into `(cols, encoded_vals, by_col_encoded)`."""
        payload = json.loads(raw_json)
        cols = [str(c) for c in payload["cols"]]
        saved_vals = list(payload["vals"])
        by_col = dict(zip(cols, saved_vals, strict=True))
        return (cols, saved_vals, by_col)

    def _check_existing_undo_row(
        self,
        tbl: str,
        pk_cols: tuple[str, ...],
        payload_str: str,
    ) -> tuple[bool, str | None]:
        """Check whether a saved row already exists in `tbl` and whether it collides."""
        cols, saved_vals, by_col = self._decode_undo_by_col(payload_str)
        self._validate_restorable_cols(tbl, cols)
        pk_vals = [self._decode_sqlite_val(by_col[k]) for k in pk_cols]
        where_sql = " AND ".join(f"{k} = ?" for k in pk_cols)
        cols_sql = ", ".join(cols)
        existing = self._conn.execute(
            f"SELECT {cols_sql} FROM {tbl} WHERE {where_sql}",  # noqa: S608 -- tbl in _RESTORABLE_TABLES; cols validated via PRAGMA table_info; pk_cols are literals
            pk_vals,
        ).fetchone()
        if existing is None:
            return (False, None)
        live_vals = [self._encode_sqlite_val(existing[c]) for c in cols]
        if live_vals != saved_vals:
            key_desc = ", ".join(
                f"{k}={self._decode_sqlite_val(by_col[k])!r}"
                for k in pk_cols
            )
            return (True, f"{tbl}({key_desc})")
        return (True, None)

    def _extract_edge_undo_key(
        self,
        raw_json: str,
    ) -> tuple[str, str, str]:
        _, _, by_col = self._decode_undo_by_col(raw_json)
        return (
            str(self._decode_sqlite_val(by_col["src"])),
            str(self._decode_sqlite_val(by_col["dst"])),
            str(self._decode_sqlite_val(by_col["type"])),
        )

    def _collect_restore_conflicts(
        self,
        buckets: _CommitTripleUndoBuckets,
    ) -> _IdenticalRestoreKeys:
        """Verify no saved row collides with a modified live row; return identical keys."""
        conflicts: list[str] = []
        identical_belief_ids: set[str] = set()
        identical_edge_keys: set[tuple[str, str, str]] = set()
        identical_edge_log_keys: set[tuple[str, str, str]] = set()

        for tbl, raw_json in buckets.belief_rows:
            exists, conflict = self._check_existing_undo_row(
                tbl, ("id",), raw_json,
            )
            if conflict is not None:
                conflicts.append(conflict)
            elif exists:
                _, _, by_col = self._decode_undo_by_col(raw_json)
                identical_belief_ids.add(
                    str(self._decode_sqlite_val(by_col["id"]))
                )

        for tbl, raw_json in buckets.edge_rows:
            exists, conflict = self._check_existing_undo_row(
                tbl, ("src", "dst", "type"), raw_json,
            )
            if conflict is not None:
                conflicts.append(conflict)
            elif exists:
                identical_edge_keys.add(self._extract_edge_undo_key(raw_json))

        for tbl, raw_json in buckets.edge_log_rows:
            exists, conflict = self._check_existing_undo_row(
                tbl, ("src", "dst", "type"), raw_json,
            )
            if conflict is not None:
                conflicts.append(conflict)
            elif exists:
                identical_edge_log_keys.add(
                    self._extract_edge_undo_key(raw_json)
                )

        if conflicts:
            joined = ", ".join(conflicts)
            raise CommitTripleRestoreConflictError(
                "restore aborted because live store rows collide with saved "
                f"snapshot rows ({joined}); undo snapshot preserved"
            )
        return _IdenticalRestoreKeys(
            belief_ids=identical_belief_ids,
            edge_keys=identical_edge_keys,
            edge_log_keys=identical_edge_log_keys,
        )

    def _insert_saved_undo_row(self, tbl: str, payload_str: str) -> int:
        """Re-insert one snapshotted row into `tbl` via `INSERT OR IGNORE`."""
        cols, saved_vals, _ = self._decode_undo_by_col(payload_str)
        self._validate_restorable_cols(tbl, cols)
        vals = [self._decode_sqlite_val(v) for v in saved_vals]
        cols_sql = ", ".join(cols)
        marks = ", ".join("?" * len(cols))
        cur = self._conn.execute(
            f"INSERT OR IGNORE INTO {tbl} ({cols_sql}) VALUES ({marks})",  # noqa: S608 -- tbl in _RESTORABLE_TABLES; cols validated via PRAGMA table_info; marks are '?' repeats
            vals,
        )
        return int(cur.rowcount > 0)

    def _restore_saved_edge_bucket(
        self,
        rows: Sequence[tuple[str, str]],
        identical_keys: set[tuple[str, str, str]],
    ) -> int:
        """Restore `edges` or `edge_log` rows excluding identical live entries."""
        restored = 0
        for tbl, raw_json in rows:
            if self._extract_edge_undo_key(raw_json) in identical_keys:
                continue
            restored += self._insert_saved_undo_row(tbl, raw_json)
        return restored

    def _apply_commit_triple_restores(
        self,
        buckets: _CommitTripleUndoBuckets,
        identical: _IdenticalRestoreKeys,
    ) -> tuple[int, int, int]:
        """Apply all snapshotted restores and return `(edges, beliefs, edge_log)`."""
        restored_beliefs = 0
        restored_belief_ids: set[str] = set()
        for tbl, raw_json in buckets.belief_rows:
            _, _, by_col = self._decode_undo_by_col(raw_json)
            bid = str(self._decode_sqlite_val(by_col["id"]))
            if bid in identical.belief_ids:
                continue
            if self._insert_saved_undo_row(tbl, raw_json) > 0:
                restored_beliefs += 1
                restored_belief_ids.add(bid)

        for _tbl, raw_json in buckets.fts_rows:
            cols, saved_vals, _ = self._decode_undo_by_col(raw_json)
            vals = [self._decode_sqlite_val(v) for v in saved_vals]
            by_col = dict(zip(cols, vals, strict=True))
            if str(by_col["id"]) not in restored_belief_ids:
                continue
            self._conn.execute(
                "DELETE FROM beliefs_fts WHERE id = ?", (by_col["id"],)
            )
            self._conn.execute(
                "INSERT INTO beliefs_fts (id, content) VALUES (?, ?)",
                (by_col["id"], by_col["content"]),
            )

        restored_edges = self._restore_saved_edge_bucket(
            buckets.edge_rows, identical.edge_keys,
        )
        restored_edge_log = self._restore_saved_edge_bucket(
            buckets.edge_log_rows, identical.edge_log_keys,
        )

        for tbl, raw_json in buckets.child_rows:
            _, _, by_col = self._decode_undo_by_col(raw_json)
            if (
                "belief_id" in by_col
                and str(self._decode_sqlite_val(by_col["belief_id"]))
                in identical.belief_ids
            ):
                continue
            self._insert_saved_undo_row(tbl, raw_json)

        for raw_json in reversed(buckets.log_restores):
            rec = json.loads(raw_json)
            self._conn.execute(
                "UPDATE ingest_log SET raw_text = ?, raw_meta = ? "
                "WHERE id = ?",
                (rec["raw_text"], rec["raw_meta"], rec["id"]),
            )
        return (restored_edges, restored_beliefs, restored_edge_log)

    def restore_commit_triple_cleanup(self) -> tuple[int, int]:
        """Restore every row deleted by commit-triple cleanup byte-for-byte."""
        if not self._has_commit_triple_undo_table():
            return (0, 0)

        with self.transaction(immediate=True):
            rows = self._conn.execute(
                f"SELECT id, kind, table_name, row_json "  # noqa: S608 -- _COMMIT_TRIPLE_UNDO_TABLE is a class Final constant
                f"FROM {self._COMMIT_TRIPLE_UNDO_TABLE} ORDER BY id ASC"
            ).fetchall()
            if not rows:
                self._conn.execute(
                    f"DROP TABLE IF EXISTS {self._COMMIT_TRIPLE_UNDO_TABLE}"
                )
                self._commit()
                return (0, 0)

            buckets = self._partition_commit_triple_undo_rows(rows)
            if buckets.edge_log_rows:
                self._ensure_edge_log_table()
            identical = self._collect_restore_conflicts(buckets)
            restored_edges, restored_beliefs, restored_edge_log = (
                self._apply_commit_triple_restores(buckets, identical)
            )
            self._conn.execute(
                f"DROP TABLE IF EXISTS {self._COMMIT_TRIPLE_UNDO_TABLE}"
            )
            self._commit_mutation(
                structural=(
                    restored_beliefs > 0
                    or restored_edges > 0
                    or restored_edge_log > 0
                )
            )
        return (restored_edges, restored_beliefs)

    def purge_commit_triple_undo(self) -> tuple[int, int]:
        """Drop the undo snapshot permanently so cleanup can no longer be undone."""
        if not self._has_commit_triple_undo_table():
            return (0, 0)
        with self.transaction(immediate=True):
            edges_n, beliefs_n = self.commit_triple_undo_counts()
            self._conn.execute(
                f"DROP TABLE IF EXISTS {self._COMMIT_TRIPLE_UNDO_TABLE}"
            )
            self._commit()
        return (edges_n, beliefs_n)


_EdgeRepairTuple = tuple[str, str, str, float, str | None, str | None]


def _execute_edge_repair_update(
    conn: sqlite3.Connection,
    row: _EdgeRepairTuple,
    *,
    has_anchor: bool,
    has_writer: bool,
) -> None:
    """Execute one schema-compatible UPDATE on `edges`."""
    src, dst, etype, weight, anchor_text, writer = row
    if has_anchor and has_writer:
        conn.execute(
            "UPDATE edges SET weight = ?, anchor_text = ?, writer = ? "
            "WHERE src = ? AND dst = ? AND type = ?",
            (weight, anchor_text, writer, src, dst, etype),
        )
    elif has_anchor:
        conn.execute(
            "UPDATE edges SET weight = ?, anchor_text = ? "
            "WHERE src = ? AND dst = ? AND type = ?",
            (weight, anchor_text, src, dst, etype),
        )
    elif has_writer:
        conn.execute(
            "UPDATE edges SET weight = ?, writer = ? "
            "WHERE src = ? AND dst = ? AND type = ?",
            (weight, writer, src, dst, etype),
        )
    else:
        conn.execute(
            "UPDATE edges SET weight = ? WHERE src = ? AND dst = ? AND type = ?",
            (weight, src, dst, etype),
        )


def _execute_edge_repair_insert(
    conn: sqlite3.Connection,
    row: _EdgeRepairTuple,
    *,
    has_anchor: bool,
    has_writer: bool,
) -> None:
    """Execute one schema-compatible INSERT on `edges`."""
    src, dst, etype, weight, anchor_text, writer = row
    if has_anchor and has_writer:
        conn.execute(
            "INSERT INTO edges (src, dst, type, weight, anchor_text, writer) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (src, dst, etype, weight, anchor_text, writer),
        )
    elif has_anchor:
        conn.execute(
            "INSERT INTO edges (src, dst, type, weight, anchor_text) "
            "VALUES (?, ?, ?, ?, ?)",
            (src, dst, etype, weight, anchor_text),
        )
    elif has_writer:
        conn.execute(
            "INSERT INTO edges (src, dst, type, weight, writer) "
            "VALUES (?, ?, ?, ?, ?)",
            (src, dst, etype, weight, writer),
        )
    else:
        conn.execute(
            "INSERT INTO edges (src, dst, type, weight) VALUES (?, ?, ?, ?)",
            (src, dst, etype, weight),
        )


def _bump_edge_repair_generation_meta(conn: sqlite3.Connection) -> None:
    """Increment `store_generation` and `struct_generation` if `schema_meta` exists."""
    has_schema_meta = (
        conn.execute(
            "SELECT 1 FROM sqlite_master "
            "WHERE type = 'table' AND name = 'schema_meta'"
        ).fetchone()
        is not None
    )
    if not has_schema_meta:
        return
    conn.execute(
        "UPDATE schema_meta "
        "SET value = CAST(value AS INTEGER) + 1 "
        "WHERE key = ?",
        (SCHEMA_META_STORE_GENERATION,),
    )
    conn.execute(
        "INSERT INTO schema_meta (key, value) "
        "VALUES (?, '1') "
        "ON CONFLICT(key) DO UPDATE "
        "SET value = CAST(value AS INTEGER) + 1",
        (SCHEMA_META_STRUCT_GENERATION,),
    )


def apply_edge_repair_mutations(
    conn: sqlite3.Connection,
    *,
    deletes: Sequence[tuple[str, str, str]],
    updates: Sequence[_EdgeRepairTuple],
    inserts: Sequence[_EdgeRepairTuple],
) -> None:
    """Apply planned edge-declaration repairs inside the caller's transaction (#2026).

    All direct writes to the `edges` table live in `aelfrice.store` so the
    store-only edges-writer invariant holds. Caller owns the enclosing
    `BEGIN IMMEDIATE` transaction and rollback handling.
    """
    edge_cols = {
        str(row[1])
        for row in conn.execute("PRAGMA table_info(edges)").fetchall()
    }
    has_anchor = "anchor_text" in edge_cols
    has_writer = "writer" in edge_cols
    for src, dst, etype in deletes:
        conn.execute(
            "DELETE FROM edges WHERE src = ? AND dst = ? AND type = ?",
            (src, dst, etype),
        )
    for row in updates:
        _execute_edge_repair_update(
            conn, row, has_anchor=has_anchor, has_writer=has_writer,
        )
    for row in inserts:
        _execute_edge_repair_insert(
            conn, row, has_anchor=has_anchor, has_writer=has_writer,
        )
    _bump_edge_repair_generation_meta(conn)
