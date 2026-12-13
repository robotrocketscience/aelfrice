"""Temporal spine — per-session chronological TEMPORAL_NEXT chains (#1064).

The spine writer links each newly inserted belief to the previous belief
in the same ``session_id`` (ordered by ``created_at``, insertion order as
the tie-break) with a ``TEMPORAL_NEXT`` edge: src = the temporal
successor, dst = the predecessor (matching the ``models.py`` edge
semantics), weight ``TEMPORAL_SPINE_EDGE_WEIGHT``. One edge per belief,
O(1) per insert — the chain grows at the tail as the session grows.

The mechanism is complementary to lexical matching: a belief that shares
no salient term with a question is unreachable by any lexical means, but
becomes reachable through chronological adjacency to a belief that does
match. On the LoCoMo benchmark, a shuffled control (identical edge count,
permuted endpoints) recovered little of the coverage the spine added, so
on that benchmark the gain came from the chronology. That is a benchmark
result, and aelfrice claims no retrieval gain for the spine on a real
store (#2003).

Default-ON (``is_temporal_spine_write_enabled``): since the #1111 writer
flip a fresh install chains ``TEMPORAL_NEXT`` edges at ingest by default —
every pre-registered #1064 criterion (G1–G5) cleared. Opt out with
``AELFRICE_TEMPORAL_SPINE_WRITE=0`` or ``[ingest] write_temporal_spine =
false``. Deterministic, stdlib-only: no LLM, no embedding, no sampling
(#605).

Soft-deleted beliefs (``valid_to`` set) are not excluded from predecessor
selection: chain integrity must survive GC, so a successor links to the
most recent session predecessor regardless of its lifecycle state
(skip-but-continue happens at read time, in the traversal lane).
"""
from __future__ import annotations

import os
import sys
import tomllib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Final, Protocol, cast

from aelfrice.config_discovery import discover_config

from aelfrice.models import EDGE_TEMPORAL_NEXT, Belief, Edge

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence, Set as AbstractSet


class SpineStore(Protocol):
    """Structural store interface for temporal spine operations (avoids store import cycle)."""

    @property
    def read_only(self) -> bool:
        ...

    def get_belief(
        self, belief_id: str, *, include_retired: bool = False,
    ) -> Belief | None:
        ...

    def session_predecessor_id(self, belief_id: str) -> str | None:
        ...

    def session_belief_ids_ordered(self) -> list[tuple[str, str]]:
        ...

    def get_edge(self, src: str, dst: str, type_: str) -> Edge | None:
        ...

    def insert_edge(self, e: Edge) -> bool:
        ...

    def delete_spine_edges(self, type_: str, weight: float) -> int:
        ...

    def delete_edge(self, src: str, dst: str, type_: str) -> None:
        ...

    def edges_from(self, src: str) -> list[Edge]:
        ...

    def edges_for_beliefs(self, belief_ids: list[str]) -> list[Edge]:
        ...

    def get_schema_meta(self, key: str) -> str | None:
        ...

    def set_schema_meta(self, key: str, value: str) -> None:
        ...


SCHEMA_META_TEMPORAL_SPINE_BACKFILL: Final[str] = (
    "temporal_spine_backfill_complete"
)

ENV_TEMPORAL_SPINE_WRITE: Final[str] = "AELFRICE_TEMPORAL_SPINE_WRITE"
SECTION: Final[str] = "ingest"
WRITE_KEY: Final[str] = "write_temporal_spine"

# Chronological adjacency is a strong structural signal (stronger than
# the generic RELATES_TO tier) but carries no evidential content, so it
# sits below the evidential edges' 1.0. Distinct from the propagation
# valence in models.EDGE_VALENCE (0.2) — that family tunes feedback
# propagation, this is the graph-traversal edge weight.
TEMPORAL_SPINE_EDGE_WEIGHT: Final[float] = 0.8

_ENV_TRUTHY: Final[frozenset[str]] = frozenset({"1", "true", "yes", "on"})
_ENV_FALSY: Final[frozenset[str]] = frozenset({"0", "false", "no", "off"})


# --- Flag resolver (mirrors the #988 auto-detect resolver) --------------


def _env_spine_write_override() -> bool | None:
    """Return True/False if ``AELFRICE_TEMPORAL_SPINE_WRITE`` is set to a
    recognised truthy / falsy value, else None (env not decisive)."""
    raw = os.environ.get(ENV_TEMPORAL_SPINE_WRITE)
    if raw is None:
        return None
    norm = raw.strip().lower()
    if norm in _ENV_TRUTHY:
        return True
    if norm in _ENV_FALSY:
        return False
    return None


def _read_spine_write_toml(start: Path | None = None) -> bool | None:
    """Read ``[ingest] write_temporal_spine`` from the nearest
    `.aelfrice.toml`. Returns None on missing file / section / key /
    malformed TOML / non-bool value; never raises."""
    serr: IO[str] = sys.stderr
    # Shared discovery (#1304): inside a `config_discovery_scope`
    # N readers cost one walk instead of N. Semantics unchanged —
    # the loop this replaces already stopped at the first
    # `.aelfrice.toml` it found and never continued past it.
    candidate = discover_config(start)
    if candidate is not None:
        try:
            parsed: dict[str, Any] = tomllib.loads(
                candidate.read_bytes().decode("utf-8", errors="replace"),
            )
        except (OSError, tomllib.TOMLDecodeError) as exc:
            print(
                f"aelfrice temporal_spine: cannot read "
                f"{WRITE_KEY} in {candidate}: {exc}",
                file=serr,
            )
            return None
        section_obj: Any = parsed.get(SECTION, {})
        if not isinstance(section_obj, dict):
            return None
        val: Any = cast("dict[str, Any]", section_obj).get(WRITE_KEY)
        if isinstance(val, bool):
            return val
        return None
    return None


def is_temporal_spine_write_enabled(
    explicit: bool | None = None,
    *,
    start: Path | None = None,
) -> bool:
    """Resolve the ingest-time temporal-spine writer flag (#1064).

    Precedence (first decisive wins):
      1. ``AELFRICE_TEMPORAL_SPINE_WRITE`` env var (truthy / falsy
         normalised).
      2. Explicit ``explicit`` kwarg from the caller.
      3. ``[ingest] write_temporal_spine`` in `.aelfrice.toml`.
      4. Default: True (default-ON since v4.0, #1064 writer flip).

    Default-ON is the shipped posture: every pre-registered flip-gate
    criterion passed (G1 +14.6pp LoCoMo coverage, G2 production-budget
    trim survival + top-rank invariance, G3 latency in-band, G5
    determinism) and the G4 auto-once backfill (#1090) is on `main`, so
    fresh ingests chain `TEMPORAL_NEXT` edges by default and existing
    stores backfill on first ``aelf setup`` after upgrade. Opt out with
    ``AELFRICE_TEMPORAL_SPINE_WRITE=0`` or ``[ingest] write_temporal_spine
    = false``. The *retrieval* lane (``is_temporal_spine_enabled``) is
    likewise default-ON since the #1107 Phase-2 cutover put the spine lane
    on the production ``retrieve()`` path; the two flags still resolve
    independently.
    """
    env = _env_spine_write_override()
    if env is not None:
        return env
    if explicit is not None:
        return explicit
    toml_value = _read_spine_write_toml(start)
    if toml_value is not None:
        return toml_value
    return True


# --- Spine writer --------------------------------------------------------


@dataclass(frozen=True)
class SpineWriteReport:
    """Summary of one ``write_temporal_spine`` run.

    ``n_beliefs_seen``
        Distinct belief ids processed (input order, duplicates dropped).

    ``n_edges_written``
        Beliefs that produced a new TEMPORAL_NEXT edge this run.

    ``n_skipped_no_session``
        Beliefs skipped because they carry a NULL ``session_id`` (or the
        id resolved to no belief row at all) — no chain to join.

    ``n_skipped_no_predecessor``
        Beliefs that are the first of their session — nothing earlier to
        link to. The next insert in the session links back to them.

    ``n_skipped_existing``
        Beliefs whose spine edge already existed (idempotency guard).
    """

    n_beliefs_seen: int
    n_edges_written: int
    n_skipped_no_session: int
    n_skipped_no_predecessor: int
    n_skipped_existing: int


def _count_line(row: str, event: str) -> None:
    """Write `row`'s `event` line when this process's counter run may.

    Shared code never imports `aelfrice.feature_counters`: it reads the
    module only when counter code has already loaded it, and the run's
    `writes` check keeps the line to the stages and commands the design
    names. At most one line per run for each row and event. Any error
    from counter code is dropped, so counting never changes the caller.
    """
    fc = sys.modules.get("aelfrice.feature_counters")
    if fc is None:
        return
    try:
        run: Any = fc.current_run()
        if run is not None and run.writes(row):
            run.record(row, event, once=True)
    except Exception:  # noqa: BLE001 - counting never changes the caller
        return


def write_temporal_spine(
    store: "SpineStore",
    *,
    new_belief_ids: "Sequence[str]",
) -> SpineWriteReport:
    """Chain newly inserted beliefs into their session's temporal spine.

    For each belief in ``new_belief_ids`` (this turn's inserts), find the
    belief immediately before it in the same session — ordered by
    ``(created_at, rowid)``, i.e. creation time with insertion order as
    the tie-break — and insert one ``TEMPORAL_NEXT`` edge with
    src = successor, dst = predecessor, weight
    ``TEMPORAL_SPINE_EDGE_WEIGHT``.

    Per-belief work is independent (each new belief looks up its own
    predecessor, which is already in the store by the time this runs),
    so processing order does not affect the resulting edge set and the
    output is deterministic for a given store state.

    **Idempotent.** Each ``(src, dst, TEMPORAL_NEXT)`` triple is checked
    before insert and skipped if present; re-running over the same ids
    writes nothing new.

    Stdlib-only: no LLM, no embedding. O(1) per belief (one indexed
    predecessor lookup + one edge insert).
    """
    # W01 ran: ingest calls this only with the writer's switch on.
    _count_line("W01", "ran")
    n_seen = 0
    n_written = 0
    n_no_session = 0
    n_no_predecessor = 0
    n_existing = 0

    processed: set[str] = set()
    for belief_id in new_belief_ids:
        if belief_id in processed:
            continue
        processed.add(belief_id)
        n_seen += 1

        belief = store.get_belief(belief_id)
        if belief is None or belief.session_id is None:
            n_no_session += 1
            continue

        predecessor_id = store.session_predecessor_id(belief_id)
        if predecessor_id is None:
            n_no_predecessor += 1
            continue

        if store.get_edge(belief_id, predecessor_id, EDGE_TEMPORAL_NEXT) is not None:
            n_existing += 1
            continue

        store.insert_edge(Edge(
            src=belief_id,
            dst=predecessor_id,
            type=EDGE_TEMPORAL_NEXT,
            weight=TEMPORAL_SPINE_EDGE_WEIGHT,
        ))
        n_written += 1

    if n_written:
        _count_line("W01", "delivered")
    return SpineWriteReport(
        n_beliefs_seen=n_seen,
        n_edges_written=n_written,
        n_skipped_no_session=n_no_session,
        n_skipped_no_predecessor=n_no_predecessor,
        n_skipped_existing=n_existing,
    )


# --- Backfill (existing stores predate the writer) ------------------------


@dataclass(frozen=True)
class SpineBackfillReport:
    """Summary of one ``backfill_temporal_spine`` run.

    ``n_sessions``
        Distinct non-NULL sessions visited.

    ``n_beliefs_in_sessions``
        Beliefs carrying a session_id (chain members, including chain
        heads that get no outgoing spine edge).

    ``n_edges_written``
        Consecutive pairs that produced a new TEMPORAL_NEXT edge — or,
        under ``dry_run``, would have.

    ``n_edges_existing``
        Consecutive pairs whose spine edge already existed (idempotency
        guard fired; re-running the backfill writes nothing new).
    """

    n_sessions: int
    n_beliefs_in_sessions: int
    n_edges_written: int
    n_edges_existing: int


def backfill_temporal_spine(
    store: "SpineStore",
    *,
    dry_run: bool = False,
) -> SpineBackfillReport:
    """Build per-session TEMPORAL_NEXT chains over an existing store.

    Existing stores predate the ingest-time writer; the migration story
    cannot be "re-ingest everything". This walks every session's beliefs
    that carry a qualifying `ingest_log` row in ``(created_at,
    ingest_log.id, beliefs.id)`` order and links each consecutive pair
    with the same edge the writer would have produced (src = successor,
    dst = predecessor, weight ``TEMPORAL_SPINE_EDGE_WEIGHT``). Beliefs
    without a qualifying `ingest_log` row are left unlinked (ADR 0019).

    **Idempotent** per ``(src, dst, TEMPORAL_NEXT)`` triple: pairs whose
    edge exists are counted and skipped, so re-running after a partial
    build (or on a store the writer is already chaining) is safe.

    ``dry_run`` counts what a real run would write without touching the
    store.
    """
    from aelfrice.models import EDGE_TEMPORAL_NEXT as _EDGE  # noqa: PLC0415

    sessions: set[str] = set()
    n_beliefs = 0
    n_written = 0
    n_existing = 0

    prev_session: str | None = None
    prev_belief: str | None = None
    for session_id, belief_id in store.session_belief_ids_ordered():
        sessions.add(session_id)
        n_beliefs += 1
        if session_id == prev_session and prev_belief is not None:
            if store.get_edge(belief_id, prev_belief, _EDGE) is not None:
                n_existing += 1
            else:
                if not dry_run:
                    store.insert_edge(Edge(
                        src=belief_id,
                        dst=prev_belief,
                        type=_EDGE,
                        weight=TEMPORAL_SPINE_EDGE_WEIGHT,
                    ))
                n_written += 1
        prev_session = session_id
        prev_belief = belief_id

    return SpineBackfillReport(
        n_sessions=len(sessions),
        n_beliefs_in_sessions=n_beliefs,
        n_edges_written=n_written,
        n_edges_existing=n_existing,
    )


def clear_temporal_spine(store: "SpineStore") -> int:
    """Delete the spine's own ``TEMPORAL_NEXT`` edges and mark the store
    cleared; return the deleted count.

    The reversibility counterpart to ``backfill_temporal_spine`` — backs
    ``aelf spine clear`` (#1064 G4). Beliefs are untouched; only the
    per-session chain edges are dropped, so a later explicit backfill
    rebuilds them byte-identically (the G5 determinism property).

    Sets ``SCHEMA_META_TEMPORAL_SPINE_BACKFILL`` in ``schema_meta`` so
    subsequent writable opens and ``maybe_backfill_temporal_spine`` do
    not automatically rebuild a spine the user explicitly cleared (#2003).

    The byte-identical rebuild holds for rows *this module wrote* and
    only those. ``TEMPORAL_NEXT`` has a second writer: the triple
    extractor mints it from prose ("X succeeds Y"), with the opposite
    direction convention — there src is the belief the sentence asserts
    came later, here src is the belief that ingested later. The backfill
    reads ingest order, so it cannot reproduce a prose row; re-minting
    one from ingest order flips it, at an unchanged row count that no
    count-based check can see (#1379).

    So the delete is scoped to the writer's own shape — ``anchor_text IS
    NULL`` and weight ``TEMPORAL_SPINE_EDGE_WEIGHT`` — via
    ``store.delete_spine_edges``. Prose-derived rows survive the clear,
    which is the only reason the round trip is one.
    """
    removed = store.delete_spine_edges(
        EDGE_TEMPORAL_NEXT, TEMPORAL_SPINE_EDGE_WEIGHT,
    )
    if not getattr(store, "read_only", False):
        store.set_schema_meta(
            SCHEMA_META_TEMPORAL_SPINE_BACKFILL,
            f"cleared:{datetime.now(timezone.utc).isoformat()}",
        )
    return removed


def _is_spine_edge(e: Edge) -> bool:
    """The writer's own shape; see `clear_temporal_spine`."""
    return (
        e.type == EDGE_TEMPORAL_NEXT
        and e.anchor_text is None
        and e.weight == TEMPORAL_SPINE_EDGE_WEIGHT
    )


def rechain_sessions(
    store: "SpineStore", session_ids: "Iterable[str]",
) -> tuple[int, int]:
    """Rebuild the spine chain of each named session from the current
    `(created_at, ingest_log.id, beliefs.id)` order. Returns `(removed, written)`.

    For #1660: after `created_at` values change, a session's chain can
    link pairs out of order. Every spine-shaped edge out of a member that
    isn't in the rebuilt chain is removed, including one into another
    session, which the writer never makes and a full clear + backfill
    would drop too. Prose-derived TEMPORAL_NEXT rows survive (#1379). A
    session with no spine edge at all is left alone: the spine was never
    built there, or `aelf spine clear` removed it, and a repair must not
    rebuild what the user cleared.
    """
    wanted = set(session_ids)
    chains: dict[str, list[str]] = {}
    for session_id, belief_id in store.session_belief_ids_ordered():
        if session_id in wanted:
            chains.setdefault(session_id, []).append(belief_id)
    removed = 0
    written = 0
    for session_id in sorted(chains):
        ids = chains[session_id]
        desired = {(ids[i], ids[i - 1]) for i in range(1, len(ids))}
        current = [
            e for bid in ids for e in store.edges_from(bid)
            if _is_spine_edge(e)
        ]
        if not current:
            continue
        for e in current:
            if (e.src, e.dst) not in desired:
                store.delete_edge(e.src, e.dst, e.type)
                removed += 1
        for src, dst in sorted(desired):
            if store.get_edge(src, dst, EDGE_TEMPORAL_NEXT) is not None:
                continue
            if store.insert_edge(Edge(
                src=src, dst=dst, type=EDGE_TEMPORAL_NEXT,
                weight=TEMPORAL_SPINE_EDGE_WEIGHT,
            )):
                written += 1
    return removed, written


# --- Auto-backfill migration (G4 / #2003) ---------------------------------


@dataclass(frozen=True)
class SpineAutoBackfillResult:
    """Outcome of a ``maybe_backfill_temporal_spine()`` call.

    ``ran`` is True iff the backfill actually executed (the per-store
    ``schema_meta`` marker was absent and the writer was enabled).
    ``n_edges`` is what it wrote (0 on a fresh/empty or already-chained
    store). ``reason`` is a one-line description suitable for a stderr
    notice, populated in the skipped paths too.
    """

    ran: bool
    n_edges: int
    reason: str


def maybe_backfill_temporal_spine(
    store: "SpineStore",
    *,
    write_enabled: bool | None = None,
) -> SpineAutoBackfillResult:
    """One-shot per-store auto-backfill of the temporal spine (#1064 G4, #2003).

    Every store without a ``SCHEMA_META_TEMPORAL_SPINE_BACKFILL`` marker in
    ``schema_meta`` is backfilled once when first opened writable by a build
    with this fix (or when called from ``aelf setup``). Replacing the old
    per-host ``~/.aelfrice/spine-backfilled`` sentinel ensures additional
    stores on the same host also receive their historical spine (#2003).

    Marker-gated + idempotent. Short-circuit order (cheapest first):

      1. read-only store -> no-op.
      2. ``schema_meta`` marker exists -> no-op (already ran or cleared).
      3. the spine writer is disabled (opted out via env/toml; the
         writer is default-ON since the #1111 flip) -> no-op, and the
         marker is NOT written, so the check re-arms and fires on the
         first writable open/setup after the writer is enabled again.
      4. otherwise run ``backfill_temporal_spine`` (idempotent), write the
         per-store ``schema_meta`` marker, and report the edge count.

    Reversible via ``aelf spine clear`` (which sets the marker so the
    cleared spine is not rebuilt automatically). Never raises — any failure
    returns a result describing it and leaves the store untouched.
    """
    if getattr(store, "read_only", False):
        return SpineAutoBackfillResult(
            False, 0, "store is read-only — backfill skipped"
        )
    if store.get_schema_meta(SCHEMA_META_TEMPORAL_SPINE_BACKFILL) is not None:
        return SpineAutoBackfillResult(
            False, 0, "already backfilled (schema_meta marker exists)"
        )
    enabled = (
        write_enabled if write_enabled is not None
        else is_temporal_spine_write_enabled()
    )
    if not enabled:
        return SpineAutoBackfillResult(
            False, 0, "spine writer disabled — backfill deferred until enabled"
        )
    try:
        report = backfill_temporal_spine(store)
    except Exception as exc:  # noqa: BLE001 — never break store open or setup
        return SpineAutoBackfillResult(False, 0, f"backfill failed: {exc}")
    now_iso = datetime.now(timezone.utc).isoformat()
    marker_value = (
        f"backfilled:{report.n_edges_written}:{now_iso}"
        if report.n_edges_written > 0
        else f"noop:{now_iso}"
    )
    try:
        store.set_schema_meta(
            SCHEMA_META_TEMPORAL_SPINE_BACKFILL,
            marker_value,
        )
    except Exception as exc:  # noqa: BLE001 — marker failure shouldn't crash open
        return SpineAutoBackfillResult(
            True, report.n_edges_written,
            f"backfilled {report.n_edges_written} edges "
            f"(schema_meta marker write failed: {exc})",
        )
    return SpineAutoBackfillResult(
        True, report.n_edges_written,
        f"backfilled {report.n_edges_written} TEMPORAL_NEXT edge(s) over "
        f"{report.n_sessions} session(s)",
    )


# --- Retrieval-lane traversal ---------------------------------------------

DEFAULT_SPINE_SEED_COUNT: Final[int] = 5
DEFAULT_SPINE_DEPTH: Final[int] = 1
DEFAULT_SPINE_NODE_BUDGET: Final[int] = 32


def spine_neighbors(
    store: "SpineStore",
    seed_ids: "Sequence[str]",
    *,
    depth: int = DEFAULT_SPINE_DEPTH,
    node_budget: int = DEFAULT_SPINE_NODE_BUDGET,
    exclude_ids: AbstractSet[str] = frozenset(),
    excluded_out: "set[str] | None" = None,
) -> list["Belief"]:
    """Chronological neighbours of ``seed_ids`` over TEMPORAL_NEXT edges.

    Bidirectional: for each frontier belief, both its temporal
    successors (edges whose ``dst`` is the belief) and its predecessor
    (edges whose ``src`` is the belief) are visited. Traversal is
    breadth-first to ``depth`` hops, emitting at most ``node_budget``
    beliefs. The #1064 benchmark runs used depth 1 and budgets of 32,
    64, and 128. Those runs aren't evidence of a retrieval gain on a
    real store, and aelfrice claims no gain for the spine (#2003).

    Deterministic: seeds are processed in input order; within one
    frontier belief, successors come before the predecessor and each
    group is sorted by belief id. No sampling, no scores.

    Soft-deleted beliefs (``valid_to`` set) are skip-but-continue
    (#1064 open question 2): they are traversed *through* — kept on the
    frontier so a GC'd chain segment doesn't sever the spine — but are
    never emitted and never consume ``node_budget``.

    Seeds themselves are never emitted. Returns beliefs in discovery
    order (the caller packs them within its token budget).
    """
    if depth <= 0 or node_budget <= 0 or not seed_ids:
        return []

    visited: set[str] = set(seed_ids)
    emitted: list["Belief"] = []
    frontier: list[str] = list(dict.fromkeys(seed_ids))

    for _hop in range(depth):
        if not frontier:
            break
        edges = [
            e for e in store.edges_for_beliefs(list(frontier))
            if e.type == EDGE_TEMPORAL_NEXT
        ]
        successors: dict[str, list[str]] = {}
        predecessors: dict[str, list[str]] = {}
        for e in edges:
            # src = temporal successor of dst (models.py semantics).
            successors.setdefault(e.dst, []).append(e.src)
            predecessors.setdefault(e.src, []).append(e.dst)

        next_frontier: list[str] = []
        for node in frontier:
            neighbours = (
                sorted(successors.get(node, []))
                + sorted(predecessors.get(node, []))
            )
            for nid in neighbours:
                if nid in visited:
                    continue
                visited.add(nid)
                # include_retired (#1210): this walk implements its own
                # lifecycle policy two lines down — emit only active
                # beliefs, but keep traversing through retired ones so a
                # GC'd segment does not sever the chain. Taking the
                # default would collapse that distinction into the
                # `is None` branch and drop the rest of the chain with
                # it. `None` here now means a genuinely dangling edge,
                # which correctly stops the walk.
                belief = store.get_belief(nid, include_retired=True)
                if belief is None:
                    continue
                if nid in exclude_ids:
                    if excluded_out is not None:
                        excluded_out.add(nid)
                    next_frontier.append(nid)
                    continue
                if belief.valid_to is not None:
                    # skip-but-continue: traverse through GC'd segments.
                    next_frontier.append(nid)
                    continue
                emitted.append(belief)
                next_frontier.append(nid)
                if len(emitted) >= node_budget:
                    return emitted
        frontier = next_frontier

    return emitted
