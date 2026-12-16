"""#1953 — drop Writer 2 inter-turn DERIVED_FROM anchor indexing.

Verifies that:
1. `ingest_jsonl` (Writer 2) writes inter-turn `DERIVED_FROM` edges with
   `anchor_text=None` while keeping `src -> dst` edge linkage intact.
2. `MemoryStore.iter_incoming_anchor_text()` and `BM25Index` skip legacy
   inter-turn `DERIVED_FROM` edges (different turn timestamp or session)
   on existing databases.
3. Intra-turn `DERIVED_FROM` edges (Writer 1, sub-floor clauses within one
   turn) still write `anchor_text`, are yielded by
   `iter_incoming_anchor_text()`, and are indexed by `BM25Index`.
4. Typed non-`DERIVED_FROM` edges (Writer 3: `CITES`, `SUPPORTS`,
   `CONTRADICTS`, `SUPERSEDES`, `RELATES_TO`) still index `anchor_text`
   even when endpoints were created in different turns/sessions.
"""
from __future__ import annotations

import json
from pathlib import Path

from aelfrice.bm25 import BM25Index
from aelfrice.derivation import belief_id
from aelfrice.ingest import ingest_jsonl, ingest_turn_result
from aelfrice.models import (
    BELIEF_FACTUAL,
    EDGE_CITES,
    EDGE_CONTRADICTS,
    EDGE_DERIVED_FROM,
    EDGE_RELATES_TO,
    EDGE_SUPERSEDES,
    EDGE_SUPPORTS,
    EDGE_WRITER_ONBOARD,
    INGEST_SOURCE_TRANSCRIPT,
    LOCK_NONE,
    Belief,
    Edge,
)
from aelfrice.retrieval import retrieve
from aelfrice.store import MemoryStore


def _mk(
    bid: str,
    content: str,
    *,
    created_at: str = "2026-12-01T00:00:00Z",
    session_id: str | None = "sess-1",
) -> Belief:
    return Belief(
        id=bid,
        content=content,
        content_hash=f"h_{bid}",
        alpha=3.0,
        beta=1.0,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_NONE,
        locked_at=None,
        created_at=created_at,
        last_retrieved_at=None,
        session_id=session_id,
    )


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )


def test_ingest_jsonl_inter_turn_omits_anchor_text_and_not_indexed(
    tmp_path: Path,
) -> None:
    """Writer 2 (`ingest_jsonl`) emits DERIVED_FROM with anchor_text=None,
    so unique terms from an earlier multi-sentence turn do not enter BM25F's
    anchor stream on the turn's head belief.
    """
    jsonl = tmp_path / "turns.jsonl"
    _write_jsonl(
        jsonl,
        [
            {
                "role": "user",
                "text": (
                    "Nebula flux calibration runs at dawn. "
                    "The baseline threshold is five volts."
                ),
                "session_id": "s-1953",
                "ts": "2026-12-01T00:00:00Z",
            },
            {
                "role": "user",
                "text": "Always log the post-run voltage summary.",
                "session_id": "s-1953",
                "ts": "2026-12-01T00:01:00Z",
            },
        ],
    )
    store = MemoryStore(":memory:")
    try:
        res = ingest_jsonl(store, jsonl)
        assert res.edges_inserted == 1

        head_t1 = belief_id(
            "The baseline threshold is five volts.", INGEST_SOURCE_TRANSCRIPT,
        )
        head_t2 = belief_id(
            "Always log the post-run voltage summary.", INGEST_SOURCE_TRANSCRIPT,
        )
        edge = store.get_edge(head_t2, head_t1, EDGE_DERIVED_FROM)
        assert edge is not None
        assert edge.anchor_text is None

        assert list(store.iter_incoming_anchor_text()) == []

        idx = BM25Index.build(store, anchor_weight=3)
        # "nebula" appears only in turn 1's first sentence; it must not leak
        # onto head_t1 via an inter-turn anchor.
        hits = {bid for bid, _ in idx.score("nebula", top_k=10)}
        assert head_t1 not in hits
    finally:
        store.close()


def test_existing_db_inter_turn_derived_from_anchors_skipped_at_read(
    tmp_path: Path,
) -> None:
    """Pre-existing databases that already store Writer 2 inter-turn
    `DERIVED_FROM` `anchor_text` skip those anchors in
    `iter_incoming_anchor_text()` and `BM25Index`.
    """
    store = MemoryStore(str(tmp_path / "legacy.db"))
    try:
        store.insert_belief(
            _mk(
                "b_turn1",
                "The baseline threshold is five volts.",
                created_at="2026-12-01T00:00:00Z",
                session_id="s-1953",
            )
        )
        store.insert_belief(
            _mk(
                "b_turn2",
                "Always log the post-run voltage summary.",
                created_at="2026-12-01T00:01:00Z",
                session_id="s-1953",
            )
        )
        store.insert_belief(
            _mk(
                "b_other_sess",
                "Check the telemetry channel weekly.",
                created_at="2026-12-01T00:00:00Z",
                session_id="s-other",
            )
        )
        # Legacy inter-turn DERIVED_FROM (different created_at).
        store.insert_edge(
            Edge(
                src="b_turn2",
                dst="b_turn1",
                type=EDGE_DERIVED_FROM,
                weight=1.0,
                anchor_text="quasar_legacy_anchor_token prior turn prose",
            )
        )
        # Different session_id at same timestamp is also not intra-turn.
        store.insert_edge(
            Edge(
                src="b_other_sess",
                dst="b_turn1",
                type=EDGE_DERIVED_FROM,
                weight=1.0,
                anchor_text="pulsar_cross_session_token",
            )
        )

        assert list(store.iter_incoming_anchor_text()) == []

        idx = BM25Index.build(store, anchor_weight=3)
        assert "quasar_legacy_anchor_token" not in idx.vocabulary
        assert "pulsar_cross_session_token" not in idx.vocabulary
        assert idx.score("quasar_legacy_anchor_token", top_k=10) == []
    finally:
        store.close()


def test_intra_turn_derived_from_anchors_still_written_and_indexed() -> None:
    """Writer 1 (intra-turn sub-floor clauses between sentences of one turn)
    keeps writing `anchor_text` and keeps being indexed by BM25F.
    """
    store = MemoryStore(":memory:")
    try:
        turn = ingest_turn_result(
            store,
            (
                "The primary pipeline runs on schedule.\n"
                "zqxintraanchor:\n"
                "The secondary pipeline validates outputs."
            ),
            source=INGEST_SOURCE_TRANSCRIPT,
            session_id="s-intra",
            created_at="2026-12-01T00:05:00Z",
            role="user",
        )
        assert len(turn.resolved) == 2
        earlier_id = turn.resolved[0]
        later_id = turn.resolved[1]
        assert earlier_id is not None and later_id is not None

        edge = store.get_edge(later_id, earlier_id, EDGE_DERIVED_FROM)
        assert edge is not None
        assert edge.anchor_text == "zqxintraanchor:"

        incoming = list(store.iter_incoming_anchor_text())
        assert incoming == [(earlier_id, "zqxintraanchor:")]

        idx = BM25Index.build(store, anchor_weight=3)
        assert "zqxintraanchor" in idx.vocabulary
        hits = [bid for bid, _ in idx.score("zqxintraanchor", top_k=10)]
        assert earlier_id in hits

        ret_hits = {
            b.id
            for b in retrieve(store, "zqxintraanchor", use_bm25f_anchors=True)
        }
        assert earlier_id in ret_hits
    finally:
        store.close()


def test_typed_edge_anchors_still_indexed_across_turns() -> None:
    """Writer 3 typed edges (`CITES`, `SUPPORTS`, `CONTRADICTS`, `SUPERSEDES`,
    `RELATES_TO`) keep their `anchor_text` indexed regardless of endpoint
    timestamps or sessions; onboard-written edges stay excluded.
    """
    store = MemoryStore(":memory:")
    try:
        store.insert_belief(
            _mk(
                "dst_1",
                "Primary target statement.",
                created_at="2026-12-01T00:00:00Z",
                session_id="s1",
            )
        )
        store.insert_belief(
            _mk(
                "src_1",
                "Later citing statement.",
                created_at="2026-12-01T01:00:00Z",
                session_id="s2",
            )
        )

        typed_specs = [
            (EDGE_CITES, "cites_anchor_alpha"),
            (EDGE_SUPPORTS, "supports_anchor_beta"),
            (EDGE_CONTRADICTS, "contradicts_anchor_gamma"),
            (EDGE_SUPERSEDES, "supersedes_anchor_delta"),
            (EDGE_RELATES_TO, "relates_anchor_epsilon"),
        ]
        for etype, anchor in typed_specs:
            store.insert_edge(
                Edge(
                    src="src_1",
                    dst="dst_1",
                    type=etype,
                    weight=1.0,
                    anchor_text=anchor,
                )
            )
        # Onboard edges remain excluded by _E_EDGE_IN_USE.
        store.insert_edge(
            Edge(
                src="dst_1",
                dst="src_1",
                type=EDGE_RELATES_TO,
                weight=0.5,
                anchor_text="onboard_excluded_zeta",
                writer=EDGE_WRITER_ONBOARD,
            )
        )

        incoming = list(store.iter_incoming_anchor_text())
        expected = sorted(
            [("dst_1", anchor) for _, anchor in typed_specs],
            key=lambda pair: pair[1],
        )
        assert sorted(incoming, key=lambda pair: pair[1]) == expected

        idx = BM25Index.build(store, anchor_weight=3)
        for _, anchor in typed_specs:
            hits = {bid for bid, _ in idx.score(anchor, top_k=10)}
            assert "dst_1" in hits
        assert "onboard_excluded_zeta" not in idx.vocabulary
    finally:
        store.close()
