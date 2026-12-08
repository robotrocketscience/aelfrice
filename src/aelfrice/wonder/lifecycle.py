"""Wonder lifecycle: ingest and GC for speculative phantom beliefs (#548).

Two entry points:

* ``wonder_ingest`` — persists in-memory ``Phantom`` candidates to the
  store as ``type='speculative'`` beliefs with ``origin=ORIGIN_SPECULATIVE``,
  Bayesian prior α=0.3 / β=1.0, ``RELATES_TO`` edges to each constituent
  belief, and a ``wonder_ingest`` corroboration row for audit.

* ``wonder_gc`` — soft-deletes stale speculative beliefs by setting
  ``valid_to`` on candidates that have received no feedback and whose
  priors are still at the ingest defaults.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

from aelfrice.models import (
    BELIEF_SPECULATIVE,
    CORROBORATION_SOURCE_WONDER_INGEST,
    EDGE_RELATES_TO,
    FEEDBACK_SOURCE_WONDER_GC_RETIRE,
    LOCK_NONE,
    ORIGIN_SPECULATIVE,
    RETENTION_SNAPSHOT,
    Belief,
    Edge,
    Phantom,
)
if TYPE_CHECKING:
    from aelfrice.store import MemoryStore

# Default Bayesian priors for freshly ingested speculative beliefs.
# Calibrated conservatively: α=0.3 gives a weak positive prior;
# β=1.0 reflects genuine uncertainty. GC uses these as the "unchanged"
# threshold — any α-update above the epsilon band means a feedback event
# has touched the belief, so it survives.
_INGEST_ALPHA: float = 0.3
_INGEST_BETA: float = 1.0


_CONSTITUENT_KEY_VERSION: str = "v2"


def _constituent_key(
    constituent_belief_ids: tuple[str, ...],
    generator: str,
) -> str:
    """SHA-256 of the sorted constituent IDs + generator — the idempotency key.

    Keyed on the sorted constituent tuple *and* the generator so two
    phantoms produced from the same constituent set under different
    generators (e.g. an ``--axes`` dispatch run that returns N axis
    documents over the same anchor set) persist as N distinct rows
    rather than collapsing to one. Phantoms from *different* constituent
    sets with *identical* text remain distinct — content hash is not
    the dedup axis here.

    Key format prefix is ``wonder_ingest:v2:`` (v3.0 #644). The v1
    layout was generator-agnostic; existing speculative rows are
    rehashed on first open by
    ``MemoryStore._maybe_rehash_speculative_v2`` using the generator
    stored in the wonder_ingest corroboration row.
    """
    raw = (
        f"wonder_ingest:{_CONSTITUENT_KEY_VERSION}:"
        + ":".join(sorted(constituent_belief_ids))
        + "|" + generator
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# Belief-id width shared with `derivation._belief_id` and friends: every
# other belief in the store is `sha256(...)[:16]`. Phantoms were the lone
# exception until #1171.
_PHANTOM_ID_HEX_LEN: int = 16


def _phantom_belief_id(constituent_key: str) -> str:
    """Content-addressed phantom id: the constituent key truncated to 16 hex.

    #1171: phantoms were the only beliefs in the store with an
    entropy-derived primary key — ``ulid()`` is ``time.time()`` plus
    ``os.urandom(10)``, so two wonder runs over an identical store minted
    different ids for the same derivation and therefore a differently
    shaped ``RELATES_TO`` subgraph (different BFS order, different
    ``edges_for_beliefs`` batches). An operator could not answer "how did
    this store get from belief A to phantom P" from identity alone.

    Keyed on the same ``_constituent_key`` that drives dedup, so the id and
    the ``content_hash`` are two views of one fact: the same (constituent
    set, generator) pair always resolves to the same phantom id, on any
    machine, in any store. The id is a prefix of the ``content_hash`` by
    construction — that is intentional, not a coincidence to rely on.

    Pre-#1171 phantoms keep their ULID ids; dedup is on ``content_hash``,
    so a mixed-id store neither duplicates nor collides.
    """
    return constituent_key[:_PHANTOM_ID_HEX_LEN]


@dataclass(frozen=True)
class WonderIngestResult:
    """Summary returned by ``wonder_ingest``."""

    inserted: int
    skipped: int
    edges_created: int


@dataclass(frozen=True)
class WonderGCResult:
    """Summary returned by ``wonder_gc``."""

    scanned: int
    deleted: int
    surviving: int


def wonder_ingest(
    store: "MemoryStore",
    phantoms: list[Phantom],
    session_id: str | None = None,
) -> WonderIngestResult:
    """Persist speculative phantom candidates to the store.

    For each ``Phantom``:

    1. Derive a deterministic ``content_hash`` from the sorted
       ``constituent_belief_ids`` **and** the ``generator`` (v3.0 #644);
       if a belief with that hash already exists, skip insertion.
       Idempotent on the (constituent-set, generator) pair: re-running
       the same dispatch is a no-op; running a *different* generator
       over the same constituents produces a distinct phantom.
    2. Insert a ``Belief`` with ``type='speculative'``,
       ``origin=ORIGIN_SPECULATIVE``, α=0.3, β=1.0, and a
       content-addressed id derived from that same key (#1171) — so the
       same (constituent set, generator) pair yields the same phantom id
       in every store, not a fresh random one per run.
    3. Insert ``RELATES_TO`` edges from the new belief to every
       constituent.
    4. Record a ``wonder_ingest`` corroboration row; ``source_path_hash``
       encodes ``"<generator>@<score:.4f>"`` for audit.

    Returns ``WonderIngestResult(inserted, skipped, edges_created)``.
    """
    now = datetime.now(timezone.utc).isoformat()
    inserted = 0
    skipped = 0
    edges_created = 0

    for phantom in phantoms:
        key = _constituent_key(
            phantom.constituent_belief_ids, phantom.generator
        )
        # include_retired (#1215): this is a UNIQUE-constraint guard, not a
        # read. `content_hash` is `NOT NULL UNIQUE` (#219), so a GC'd phantom
        # still owns its constituent key — taking the default would re-insert
        # and trip the constraint. Skipping is also the right answer on its
        # own terms: a phantom the lifecycle already retired should not be
        # regenerated by the next wonder pass.
        existing = store.get_belief_by_content_hash(key, include_retired=True)
        if existing is not None:
            skipped += 1
            continue

        belief_id = _phantom_belief_id(key)
        belief = Belief(
            id=belief_id,
            content=phantom.content,
            content_hash=key,
            alpha=_INGEST_ALPHA,
            beta=_INGEST_BETA,
            type=BELIEF_SPECULATIVE,
            lock_level=LOCK_NONE,
            locked_at=None,
            created_at=now,
            last_retrieved_at=None,
            session_id=session_id,
            origin=ORIGIN_SPECULATIVE,
            retention_class=RETENTION_SNAPSHOT,
        )
        store.insert_belief(belief)

        for constituent_id in phantom.constituent_belief_ids:
            store.insert_edge(Edge(
                src=belief_id,
                dst=constituent_id,
                type=EDGE_RELATES_TO,
                weight=1.0,
            ))
            edges_created += 1

        audit_meta = f"{phantom.generator}@{phantom.score:.4f}"
        store.record_corroboration(
            belief_id,
            source_type=CORROBORATION_SOURCE_WONDER_INGEST,
            session_id=session_id,
            source_path_hash=audit_meta,
        )

        inserted += 1

    return WonderIngestResult(
        inserted=inserted,
        skipped=skipped,
        edges_created=edges_created,
    )


def wonder_gc(
    store: "MemoryStore",
    ttl_days: int = 14,
    dry_run: bool = False,
) -> WonderGCResult:
    """Soft-delete stale speculative beliefs that have received no feedback.

    Candidates must satisfy ALL of:
    - ``type = 'speculative'`` and ``origin = ORIGIN_SPECULATIVE``
    - ``valid_to IS NULL`` (still active)
    - ``created_at`` older than ``ttl_days`` days ago
    - α ≤ 0.3 + ε and β ≤ 1.0 + ε (priors unchanged from ingest defaults)
    - no ``feedback_history`` row other than the retrieval hook's
      exposure-only rows (#1171). Any other row keeps the phantom, such
      as the ``user_restored`` row ``aelf restore`` writes or a retire
      row (#2019)
    - no ``RESOLVES`` edges (incoming or outgoing)
    - no user lock, at either lock tier (#1658): GC never collects a
      phantom you locked, whatever its evidence
    - not a phantom that #1650 evidence promotion could promote and
      that has a support promotion counts: a user-spoken corroboration
      or a complete restatement you typed in another session (#1658,
      :func:`aelfrice.phantom_promotion_opportunity.promotion_guarded_ids`).
      A phantom that fails a promotion gate, such as one with an inbound
      CONTRADICTS edge or with text a restatement can't cover, is
      collected whatever support it has. A question passes those gates:
      a corroboration you spoke on it keeps it, but typing it again is no
      restatement, because ingest never keeps a question as yours.

    ``scanned`` counts only the phantoms GC deletes, or would delete in a
    dry run. Since #1658 it excludes the phantoms the promotion guard
    keeps.

    If ``dry_run`` is True, reports candidates without mutating the store
    (``deleted`` holds the count that would be retired).
    The second run in non-dry-run mode finds zero new candidates
    (idempotent because ``retire_belief_with_feedback`` guards on
    ``valid_to IS NULL``). Each phantom GC retires gets one
    ``feedback_history`` row at valence 0.0 under
    ``FEEDBACK_SOURCE_WONDER_GC_RETIRE`` (#2019); a dry run writes none.

    Returns ``WonderGCResult(scanned, deleted, surviving)``.
    """
    cutoff = datetime.now(timezone.utc) - timedelta(days=ttl_days)
    cutoff_ts = cutoff.isoformat()

    from aelfrice.phantom_promotion_opportunity import (  # noqa: PLC0415
        promotion_guarded_ids,
    )

    # #1658: the SQL predicate can't see your restatements, which land on
    # twin beliefs, so a phantom #1650 promotion could still promote is
    # kept here. Promotion's own gates decide which phantoms qualify.
    stale = store.query_wonder_gc_candidates(cutoff_ts=cutoff_ts)
    kept = promotion_guarded_ids(store, stale)
    candidate_ids = [belief_id for belief_id in stale if belief_id not in kept]
    scanned = len(candidate_ids)

    if dry_run:
        return WonderGCResult(scanned=scanned, deleted=scanned, surviving=0)

    # #2019: one transaction per phantom, holding the retirement and its
    # feedback row, so a failure leaves neither.
    now = datetime.now(timezone.utc).isoformat()
    for belief_id in candidate_ids:
        store.retire_belief_with_feedback(
            belief_id, FEEDBACK_SOURCE_WONDER_GC_RETIRE, ts=now,
        )

    return WonderGCResult(
        scanned=scanned,
        deleted=scanned,
        surviving=0,
    )


__all__ = [
    "WonderGCResult",
    "WonderIngestResult",
    "wonder_gc",
    "wonder_ingest",
]
