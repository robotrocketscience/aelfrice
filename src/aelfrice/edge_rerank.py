"""Edge-type-keyed rerank consumer for BFS expansion results (#421).

Problem: `BFS_EDGE_WEIGHTS` in `bfs_multihop` are non-negative path
multipliers — they bias what is *reached*, not how reached results
are *ranked*. Marker edges like ``POTENTIALLY_STALE`` need a
separate demotion pass that downgrades reachable beliefs after BFS,
not by path-multiplication during BFS expansion.

This module is that pass. It runs downstream of BFS / lane fusion,
takes the `ScoredHop` list, examines each hop's belief's incoming
edges, and applies a configurable multiplicative penalty per
matching edge type. The result is a new `list[ScoredHop]` with
rescored scores, re-sorted by ``(-score, belief.id)`` — the same
tie-breaking rule used by `expand_bfs` so two passes compose without
order surprises.

The producer for ``POTENTIALLY_STALE`` edges is `aelf doctor` (#387);
this module is its consumer-side substrate.

Multi-edge composition: when more than one penalty-keyed incoming
edge type fires on the same belief, penalties compose
**multiplicatively** (a belief reached via two penalty-keyed edge
types has its score multiplied by *both* factors). Same edge type
firing multiple times collapses to one factor — "at least one
matching incoming edge" is the trigger, not edge count.

Stdlib only.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Final, Mapping

from aelfrice.bfs_multihop import ScoredHop
from aelfrice.models import EDGE_POTENTIALLY_STALE
from aelfrice.store import MemoryStore

# Default penalty factor applied when at least one ``POTENTIALLY_STALE``
# incoming edge targets a surfaced belief. Conservative starting point:
# 0.5 halves the score, which preserves the belief's relative position
# below non-stale equivalents but does not drop it below the BFS floor
# (the rerank pass is a re-rank, not a hard filter). Operator-tunable
# per call via the `penalties` kwarg on `apply_edge_type_rerank`.
DEFAULT_STALE_PENALTY: Final[float] = 0.5

# Default penalty config — only ``POTENTIALLY_STALE`` is keyed today.
# Future marker edges that need rerank-time demotion add their entries
# here; non-marker (positive-weight) edges should never be in this
# table — those bias retrieval through `BFS_EDGE_WEIGHTS` at expansion
# time, not at rerank time.
EDGE_TYPE_PENALTIES_DEFAULT: Final[Mapping[str, float]] = {
    EDGE_POTENTIALLY_STALE: DEFAULT_STALE_PENALTY,
}


def apply_edge_type_rerank(
    hops: list[ScoredHop],
    store: MemoryStore,
    *,
    penalties: Mapping[str, float] | None = None,
) -> list[ScoredHop]:
    """Rerank `hops` by applying per-edge-type penalties.

    For each hop's belief, query incoming edges via `store.edges_to`.
    If any incoming edge type appears in `penalties`, multiply the
    hop's score by the corresponding penalty factor. Multiple distinct
    matching edge types compose multiplicatively. The same matching
    edge type appearing on multiple incoming edges fires once — the
    presence test is "at least one matching edge of this type."

    Determinism contract: the returned list is sorted by
    ``(-score, belief.id)``, matching `expand_bfs`'s tie-breaking
    rule. The same `(hops, store, penalties)` input produces
    byte-identical output.

    Args:
      hops: BFS expansion results from `expand_bfs`. Empty list is
        a no-op (returns empty list).
      store: MemoryStore providing `edges_to(dst)`.
      penalties: per-edge-type penalty factors, typically in
        ``[0.0, 1.0]`` for demotion semantics. ``None`` selects
        `EDGE_TYPE_PENALTIES_DEFAULT` (``POTENTIALLY_STALE`` @ 0.5).
        An explicit ``{}`` is identity (re-sort only).

    Returns:
      A new `list[ScoredHop]` with rescored `score` fields, sorted
      by ``(-score, belief.id)``.
    """
    if not hops:
        return []
    cfg: Mapping[str, float] = (
        EDGE_TYPE_PENALTIES_DEFAULT if penalties is None else penalties
    )
    if not cfg:
        return sorted(hops, key=lambda h: (-h.score, h.belief.id))
    # Existence probe before the per-hop loop (#1207). `expand_bfs`
    # calls this on every walk, but the producer (`aelf doctor
    # --detect-stale`) is opt-in, so on nearly every store the penalty
    # table's edge types have zero rows and the loop below issues one
    # `edges_to_in_scope` per hop to learn that N times over. One
    # LIMIT-1 probe per keyed type answers it once — measured ~28x
    # cheaper than the per-hop queries on a 600-belief / 9-hop walk.
    # This also makes the "identity when no marker edges exist" property
    # structural rather than incidental.
    #
    # Gated on every hop being local, because `has_edge_type` probes the
    # local DB only. A federated hop's marker edges live in its peer, so
    # short-circuiting on a local miss would reintroduce exactly the
    # scope bug the read below fixes. There is no `has_edge_type_in_scope`,
    # and a mixed walk is rare enough that paying the full loop for it is
    # the right trade.
    if all(hop.owning_scope is None for hop in hops) and not any(
        (store.has_edge_log_type(t) if t == EDGE_POTENTIALLY_STALE else store.has_edge_type(t))
        for t in cfg
    ):
        return sorted(hops, key=lambda h: (-h.score, h.belief.id))
    non_log_keys = cfg.keys() - {EDGE_POTENTIALLY_STALE}
    rescored: list[ScoredHop] = []
    for hop in hops:
        # Scope-aware read (#1207, #2027). POTENTIALLY_STALE lives in
        # `edge_log` rather than `edges`, so read `edge_log_to_in_scope`
        # for it and `edges_to_in_scope` for any structural edge type
        # keyed in `cfg`.
        firing: set[str] = set()
        if EDGE_POTENTIALLY_STALE in cfg and store.edge_log_to_in_scope(
            hop.belief.id, hop.owning_scope, type_=EDGE_POTENTIALLY_STALE,
        ):
            firing.add(EDGE_POTENTIALLY_STALE)
        if non_log_keys:
            incoming = store.edges_to_in_scope(hop.belief.id, hop.owning_scope)
            for e in incoming:
                if e.type in non_log_keys:
                    firing.add(e.type)
        new_score = hop.score
        # `sorted` is load-bearing, not cosmetic (#1375). `firing` is a
        # `set[str]`, whose iteration order depends on the per-process
        # string hash seed, and float multiplication is not associative
        # — so folding the penalties in set order makes the last bits of
        # `new_score` vary between interpreter runs on any belief with
        # two or more distinct firing edge types. The docstring above
        # promises byte-identical output for the same input; a total
        # order over the fold is what makes that true.
        for edge_type in sorted(firing):
            new_score *= cfg[edge_type]
        # `replace` rather than a field-by-field rebuild (#1207).
        # `ScoredHop` gained `belief_id_trail` (#658) and
        # `owning_scope` (#690) after this module was written, and both
        # carry defaults — so an enumerated constructor call kept
        # type-checking while silently erasing them. A federated hop
        # came out relabelled as local, and the compound-confidence
        # derivation lost the trail it consumes. Copying the hop and
        # overriding only what this pass changes means the next field
        # added upstream arrives here for free.
        rescored.append(replace(hop, score=new_score))
    rescored.sort(key=lambda h: (-h.score, h.belief.id))
    return rescored
