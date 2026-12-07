"""Contradiction tie-breaker.

When the graph holds a `CONTRADICTS` edge between two beliefs, the
tie-breaker picks one as the winner via a deterministic precedence
rule and supersedes the loser. The result is a normal `SUPERSEDES`
edge from winner → loser, a `RESOLVES` edge in the same direction
(#1658), plus an audit row in `feedback_history` recording which rule
fired.

## The `RESOLVES` edge

`RESOLVES` uses the direction its readers expect: `src` is the belief
that resolves, `dst` is the belief it resolves. Here that is the winner
→ the loser, the same direction as `SUPERSEDES`.

- `aelf introspect` reports the loser as `decided` (an incoming
  `RESOLVES`) and the winner as `decides` (an outgoing one).
- `wonder_gc` never collects a phantom with a `RESOLVES` edge in either
  direction, so a speculative belief on either side of a resolved
  contradiction survives GC.

The edge leaves free-text retrieval ranking unchanged. Its valence is
0.0, the BFS walk has no weight for it (0.0, so the walk skips it), and
it is stamped with `RESOLVES_WEIGHT` = 0.0, under the clustering floor,
so it never joins two candidates into one cluster. The HRR structural
index is the exception: it binds every edge in `EDGE_TYPES`, so the
edge answers a `RESOLVES:<id>` marker query, and like any added edge it
adds crosstalk to the winner's row for other `<KIND>:<id>` queries. That
lane is not limited to tooling: `hrr_index.parse_structural_marker`
routes any one-line prompt that starts with an edge type, a colon and a
non-space character, such as `SUPERSEDES:the old plan`.

`aelf wonder` ignores the edge. The default seed
(`cli._wonder_pick_seed`, highest out-degree) does not count it, and the
random-walk strategy does not follow it, so the winner's extra edge moves
neither. `benchmarks/resolves_edge_effect_1658.py` measures the HRR
effect and confirms that the seed and the walk do not change on
synthetic stores.

## Precedence (v3.x #888, six classes)

1. **`user_stated`**: `lock_level == LOCK_USER` (short-circuit) or
   `origin == 'user_stated'`. The user explicitly asserted this
   belief as ground truth via `aelf lock` or `aelf:lock`. Highest.
2. **`user_corrected`**: `origin == 'user_corrected'`. Explicit
   correction signal.
3. **`user_validated`**: `origin == 'user_validated'`. The user
   acknowledged an onboard belief without locking it.
4. **`user_transcript`**: `origin in {'user_transcript',
   'evidence_promoted'}`. User-typed chat content, or a phantom that
   evidence promoted; outranks scanner-extracted document content but
   sits below explicit validation.
5. **`document_recent`**: any other origin, such as
   `document_recent`, `unknown`, `agent_remembered`, or `speculative`.
   Within-class breaks by recency.
6. **`agent_inferred`**: `origin == 'agent_inferred'`. Onboard
   scanner output that has not been validated. Lowest.

The class comes from the lock and the origin, never from the belief
type: a `correction` whose origin is `unknown` is `document_recent`.

When two beliefs have the same precedence class, **a user lock wins over
an unlocked belief** (`by_lock`). If both or neither are locked, **more
recent `created_at` wins**. When created_at also matches (rare; collision
implies identical-second insertion), **higher `id` wins** as a
deterministic tie-breaker.

## v1.0/v1.1 absorption

v1.0 stores opening on v1.2 are migrated by store.py: locked rows
become `user_stated`, and everything else stays `unknown`. A
correction row keeps `unknown` (#2013). The `unknown` origin is
treated as the same precedence class as `document_recent`, preserving
v1.0.1 tie-breaker behaviour for un-tagged content.

## When this fires

The function `resolve_contradiction(store, a, b)` runs on demand;
the integration is a CLI command (`aelf resolve`) and direct library
use. One path writes CONTRADICTS edges automatically: the ingest-time
relationship detector (`relationship_detector.write_semantic_edges`,
behind `[relationship_detector] auto_detect`, default off). The commit
hook's triple extractor ("contradicts", "disagrees with") wrote them too
until the hook stopped writing, and those rows stay in stores. Neither
triggers a resolution; `aelf resolve` reads whatever CONTRADICTS edges
exist.

## Audit

Every successful resolution writes one row to `feedback_history`:

- `belief_id` = loser's id (the belief being demoted)
- `valence` = `0.0` (bookkeeping; not a real feedback signal — this
  is intentional and replay logic should ignore zero-valence rows)
- `source` = `f"contradiction_tiebreaker:{rule}"` where `rule`
  encodes the winner's class, e.g.
  `"contradiction_tiebreaker:user_stated_beats_document_recent"`.
- `created_at` = now (or supplied)

Reading the audit log answers "which rule fired and against what?"
without needing to recompute precedence at query time.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Final, Optional, Sequence

from aelfrice.derivation import decision_text
from aelfrice.models import (
    EDGE_CONTRADICTS,
    EDGE_WRITER_ONBOARD,
    EDGE_RESOLVES,
    EDGE_SUPERSEDES,
    LOCK_USER,
    ORIGIN_AGENT_INFERRED,
    ORIGIN_USER_CORRECTED,
    ORIGIN_USER_STATED,
    ORIGIN_EVIDENCE_PROMOTED,
    ORIGIN_USER_TRANSCRIPT,
    ORIGIN_USER_VALIDATED,
    Belief,
    Edge,
)
from aelfrice.store import MemoryStore
from aelfrice.value_compare import ValueSlots, extract_values, find_conflicts

# Precedence classes. Higher value wins. Names are stable wire-format
# strings — they appear in feedback_history.source — so do not rename
# without a migration.
PRECEDENCE_USER_STATED: Final[int] = 6
PRECEDENCE_USER_CORRECTED: Final[int] = 5
PRECEDENCE_USER_VALIDATED: Final[int] = 4
# v3.x #888: user-typed chat content sits above scanner-extracted
# document content but below explicit promote/lock intent.
PRECEDENCE_USER_TRANSCRIPT: Final[int] = 3
PRECEDENCE_DOCUMENT_RECENT: Final[int] = 2
PRECEDENCE_AGENT_INFERRED: Final[int] = 1

CLASS_NAMES: Final[dict[int, str]] = {
    PRECEDENCE_USER_STATED: "user_stated",
    PRECEDENCE_USER_CORRECTED: "user_corrected",
    PRECEDENCE_USER_VALIDATED: "user_validated",
    PRECEDENCE_USER_TRANSCRIPT: "user_transcript",
    PRECEDENCE_DOCUMENT_RECENT: "document_recent",
    PRECEDENCE_AGENT_INFERRED: "agent_inferred",
}

# Audit-row source prefix. Anything written to feedback_history by the
# tie-breaker has this prefix; the suffix is the rule that fired.
SOURCE_PREFIX: Final[str] = "contradiction_tiebreaker"

# Edge weight for SUPERSEDES edges created by the tie-breaker. Per
# `models.EDGE_VALENCE`, SUPERSEDES has valence 0.0 (structural, no
# propagation), so the weight is informational only — kept at 1.0 by
# convention to match other structural-edge insert paths.
SUPERSEDES_WEIGHT: Final[float] = 1.0

# Edge weight for RESOLVES edges created by the tie-breaker (#1658).
# 0.0 on purpose: `Edge.weight` is the one edge field retrieval reads
# off the row rather than the type. `clustering` drops any edge below
# `DEFAULT_CLUSTER_EDGE_FLOOR` (0.4), so at 0.0 the RESOLVES edge never
# merges two candidates into a cluster, and ranking stays exactly what
# the SUPERSEDES edge already makes it. The edge is a status marker for
# `aelf introspect` and the wonder GC, not a retrieval signal.
RESOLVES_WEIGHT: Final[float] = 0.0


@dataclass(frozen=True)
class ResolutionResult:
    """Outcome of one tie-breaker call.

    `rule_fired` is the wire-format string written to the audit row;
    callers can read it without re-computing precedence. Format:
    `<winner_class>_beats_<loser_class>` — e.g.
    `user_stated_beats_document_recent`,
    `user_stated_beats_user_stated_by_recency`,
    `document_recent_beats_document_recent_by_id` for the
    final-tiebreak case.

    `supersedes_created` is True when the function inserted a new
    SUPERSEDES edge; False when an equivalent edge already existed
    (idempotent re-resolve). The audit row is written regardless.

    `resolves_created` is the same report for the RESOLVES edge
    (#1658), which the function writes beside the SUPERSEDES one.

    `audit_event_id` is the rowid of the feedback_history row, or None
    when the pair was refused (no edges or audit row written).

    `refused_reason` is None when resolved, or a short reason string
    when refused (e.g. locked loser vs unlocked winner, or would close
    a SUPERSEDES cycle).
    """
    winner_id: str
    loser_id: str
    rule_fired: str
    supersedes_created: bool
    audit_event_id: int | None
    resolves_created: bool
    refused_reason: str | None = None


def is_current(store: MemoryStore, belief: str | Belief) -> bool:
    """Return True iff `belief` is live and not superseded by another live belief."""
    return store.is_current(belief)


def precedence_class(belief: Belief) -> int:
    """Return the precedence class for `belief`.

    v3.x six-class precedence (highest first): user_stated,
    user_corrected, user_validated, user_transcript, document_recent,
    agent_inferred. user_transcript (#888) sits above document_recent —
    user-typed chat content outranks scanner-extracted document content
    — but below user_validated, which carries explicit promote intent.

    Resolution order:
      1. lock_level=user short-circuits to user_stated regardless of
         the origin field. Preserves the v1.0.1 invariant that locks
         always win the contradiction.
      2. Origin string maps directly to its class for the explicit
         origins set by v1.2+ producers.
      3. Any other origin, such as document_recent, unknown,
         agent_remembered, or speculative, maps to document_recent for
         every belief type. Honest 'don't know' bucket; preserves
         v1.0.1 absorption.
    """
    if belief.lock_level == LOCK_USER:
        return PRECEDENCE_USER_STATED
    if belief.origin == ORIGIN_USER_STATED:
        return PRECEDENCE_USER_STATED
    if belief.origin == ORIGIN_USER_CORRECTED:
        return PRECEDENCE_USER_CORRECTED
    if belief.origin == ORIGIN_USER_VALIDATED:
        return PRECEDENCE_USER_VALIDATED
    if belief.origin in (ORIGIN_USER_TRANSCRIPT, ORIGIN_EVIDENCE_PROMOTED):
        return PRECEDENCE_USER_TRANSCRIPT
    if belief.origin == ORIGIN_AGENT_INFERRED:
        return PRECEDENCE_AGENT_INFERRED
    return PRECEDENCE_DOCUMENT_RECENT


def precedence_class_name(belief: Belief) -> str:
    """Return the human-readable class name for `belief`."""
    return CLASS_NAMES[precedence_class(belief)]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _pick_winner(a: Belief, b: Belief) -> tuple[Belief, Belief, str]:
    """Return (winner, loser, rule_fired_suffix).

    Class wins first; if tied, a locked belief beats an unlocked belief;
    if still tied, more recent `created_at` wins; if also tied, higher
    `id` wins (deterministic). The rule_fired string encodes which axis
    decided.
    """
    a_cls = precedence_class(a)
    b_cls = precedence_class(b)
    if a_cls != b_cls:
        if a_cls > b_cls:
            return (
                a, b,
                f"{CLASS_NAMES[a_cls]}_beats_{CLASS_NAMES[b_cls]}",
            )
        return (
            b, a,
            f"{CLASS_NAMES[b_cls]}_beats_{CLASS_NAMES[a_cls]}",
        )

    # Same class — break by lock before recency.
    a_locked = a.lock_level == LOCK_USER
    b_locked = b.lock_level == LOCK_USER
    if a_locked != b_locked:
        winner, loser = (a, b) if a_locked else (b, a)
        return (
            winner, loser,
            f"{CLASS_NAMES[a_cls]}_beats_"
            f"{CLASS_NAMES[a_cls]}_by_lock",
        )

    # Same class, same lock state — break by recency.
    if a.created_at != b.created_at:
        if a.created_at > b.created_at:
            return (
                a, b,
                f"{CLASS_NAMES[a_cls]}_beats_"
                f"{CLASS_NAMES[a_cls]}_by_recency",
            )
        return (
            b, a,
            f"{CLASS_NAMES[a_cls]}_beats_"
            f"{CLASS_NAMES[a_cls]}_by_recency",
        )

    # Same class, same timestamp — break by id (alphabetical).
    if a.id > b.id:
        return (
            a, b,
            f"{CLASS_NAMES[a_cls]}_beats_"
            f"{CLASS_NAMES[a_cls]}_by_id",
        )
    return (
        b, a,
        f"{CLASS_NAMES[a_cls]}_beats_"
        f"{CLASS_NAMES[a_cls]}_by_id",
    )


def resolve_contradiction(
    store: MemoryStore,
    a_id: str,
    b_id: str,
    *,
    now: str | None = None,
) -> ResolutionResult:
    """Resolve a contradiction between two beliefs.

    Picks a winner via the precedence rules (see module docstring),
    inserts a SUPERSEDES edge and a RESOLVES edge (#1658) from winner
    → loser, each only if not already present, and writes one audit
    row to feedback_history tagged
    `source=f"{SOURCE_PREFIX}:{rule_fired}"`. The two edges and the
    audit row commit in one transaction: if any write fails, none of
    them persists.

    Raises ValueError if either belief is missing. Idempotent: a
    second call with the same args inserts no new SUPERSEDES or
    RESOLVES edge but still writes a fresh audit row (so re-resolves
    leave a visible trace).
    """
    timestamp = now if now is not None else _utc_now_iso()
    # #1658 / #2050: take the IMMEDIATE write lock before reading beliefs,
    # picking the winner, or checking locks/cycles so a concurrent lock or
    # edge insert cannot invalidate the decision before the writes land.
    with store.transaction(immediate=True):
        a = store.get_belief(a_id)
        if a is None:
            raise ValueError(f"belief not found: {a_id}")
        b = store.get_belief(b_id)
        if b is None:
            raise ValueError(f"belief not found: {b_id}")

        winner, loser, rule = _pick_winner(a, b)

        if loser.lock_level == LOCK_USER and winner.lock_level != LOCK_USER:
            return ResolutionResult(
                winner_id=winner.id,
                loser_id=loser.id,
                rule_fired=rule,
                supersedes_created=False,
                audit_event_id=None,
                resolves_created=False,
                refused_reason="loser is locked",
            )

        if winner.id != loser.id and store.supersedes_reaches(
            loser.id, winner.id,
        ):
            return ResolutionResult(
                winner_id=winner.id,
                loser_id=loser.id,
                rule_fired=rule,
                supersedes_created=False,
                audit_event_id=None,
                resolves_created=False,
                refused_reason="would close cycle",
            )
        existing = store.get_edge(
            winner.id, loser.id, EDGE_SUPERSEDES,
        )
        # `insert_edge` refuses a self-loop (#1636), so "created" is what it
        # reports, not an assumption: a belief paired with itself gets no edge.
        supersedes_created = existing is None and store.insert_edge(Edge(
            src=winner.id,
            dst=loser.id,
            type=EDGE_SUPERSEDES,
            weight=SUPERSEDES_WEIGHT,
        ))
        # #1658: the RESOLVES edge marks the same decision for its readers
        # (`introspect` status, the wonder GC exemption). It has its own
        # existence check, so a direct call on a pair that already has
        # SUPERSEDES still writes RESOLVES. `aelf resolve` never makes that
        # call: `find_unresolved_contradictions` skips any pair with a
        # SUPERSEDES edge in either direction, so a pair whose SUPERSEDES
        # edge came from another writer (such as a row the commit hook's
        # triple extractor stored before the hook stopped writing) gets no
        # RESOLVES edge and no audit row from `aelf resolve`.
        resolves_created = store.get_edge(
            winner.id, loser.id, EDGE_RESOLVES,
        ) is None and store.insert_edge(Edge(
            src=winner.id,
            dst=loser.id,
            type=EDGE_RESOLVES,
            weight=RESOLVES_WEIGHT,
        ))

        audit_id = store.insert_feedback_event(
            belief_id=loser.id,
            valence=0.0,  # bookkeeping; replay logic ignores zero-valence
            source=f"{SOURCE_PREFIX}:{rule}",
            created_at=timestamp,
        )

    return ResolutionResult(
        winner_id=winner.id,
        loser_id=loser.id,
        rule_fired=rule,
        supersedes_created=supersedes_created,
        audit_event_id=audit_id,
        resolves_created=resolves_created,
    )


def find_unresolved_contradictions(
    store: MemoryStore,
) -> list[tuple[str, str]]:
    """Find CONTRADICTS edges that lack a matching SUPERSEDES edge.

    Returns a deduplicated list of (a_id, b_id) pairs ordered for
    determinism (lexicographic on the smaller id, then larger).
    A CONTRADICTS edge in either direction (A→B or B→A) is treated
    as the same logical pair. A pair is "resolved" when a SUPERSEDES
    edge exists between the two beliefs in either direction.
    """
    pairs: set[tuple[str, str]] = set()
    for b in store.list_beliefs() if hasattr(store, "list_beliefs") else []:
        # Defensive: list_beliefs is not in the v1.0 store. Iterate via SQL.
        _ = b  # never reached; placeholder for future API
    # Fall through to direct SQL since list_beliefs is not exposed
    rows = store._conn.execute(  # type: ignore[attr-defined]
        # Onboarding's CONTRADICTS edges are written but not used
        # (`models.EDGE_WRITER_ONBOARD`), so they open no contradiction.
        "SELECT src, dst FROM edges WHERE type = ? AND writer IS NOT ?",
        (EDGE_CONTRADICTS, EDGE_WRITER_ONBOARD),
    ).fetchall()
    for row in rows:
        a, b = row["src"], row["dst"]
        # #1636: a belief does not contradict itself. A legacy CONTRADICTS
        # self-loop can never be resolved -- `insert_edge` refuses the
        # SUPERSEDES self-loop that would settle it -- so listing it would
        # re-resolve it, and write an audit row, on every run forever.
        if a == b:
            continue
        # Canonicalise pair (lower id first) so A→B and B→A dedupe.
        if a < b:
            pairs.add((a, b))
        else:
            pairs.add((b, a))
    out: list[tuple[str, str]] = []
    for a, b in sorted(pairs):
        if store.supersedes_reaches(a, b) or store.supersedes_reaches(b, a):
            continue
        out.append((a, b))
    return out


def auto_resolve_all_contradictions(
    store: MemoryStore,
    *,
    now: str | None = None,
) -> list[ResolutionResult]:
    """Resolve every unresolved CONTRADICTS edge in the store.

    Returns the list of ResolutionResult objects in the order they
    were resolved. Already-resolved pairs (those with an existing
    SUPERSEDES edge between them) are skipped — no audit row written.
    Pairs whose endpoint beliefs no longer exist are silently
    skipped.
    """
    out: list[ResolutionResult] = []
    for a_id, b_id in find_unresolved_contradictions(store):
        try:
            out.append(resolve_contradiction(store, a_id, b_id, now=now))
        except ValueError:
            # Either endpoint missing — skip, do not abort batch.
            continue
    return out


# ---------------------------------------------------------------------------
# Slot-conflict check (#938)
# ---------------------------------------------------------------------------


def _slot_conflict(
    belief: Belief,
    locked_set: Sequence[Belief],
) -> Optional[str]:
    """Return the id of the first locked belief whose value-slots conflict
    with ``belief``'s, or None if no conflict.

    Conflict = ``value_compare.find_conflicts`` returns ≥1 SlotConflict.

    Pure: no DB access, no state. Caller pre-computes ``locked_set`` once
    per invocation.
    """
    if not locked_set:
        return None
    b_slots = extract_values(belief.content)
    for locked in locked_set:
        l_slots = extract_values(locked.content)
        if find_conflicts(b_slots, l_slots):
            return locked.id
    return None


def _slot_conflict_preextracted(
    belief: Belief,
    locked_pairs: Sequence[tuple[Belief, ValueSlots]],
) -> Optional[str]:
    """Hot-path variant accepting pre-extracted locked-set slots.

    Avoids re-running ``extract_values`` on each locked belief per search
    hit. Caller builds ``locked_pairs`` once per query:
    ``[(b, extract_values(b.content)) for b in list_locked_beliefs()]``

    Returns the id of the first conflicting locked belief, or None.
    """
    if not locked_pairs:
        return None
    b_slots = extract_values(decision_text(belief.id, belief.content))
    for locked, l_slots in locked_pairs:
        if find_conflicts(b_slots, l_slots):
            return locked.id
    return None
