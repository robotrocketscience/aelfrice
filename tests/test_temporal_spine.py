"""Unit tests for the #1064 temporal-spine writer + ingest wiring.

Covers ``write_temporal_spine`` (per-session TEMPORAL_NEXT chains,
src = successor / dst = predecessor / weight 0.8), the
``session_predecessor_id`` store accessor's ordering contract
(created_at, insertion order as tie-break), the default-off
``write_temporal_spine`` flag resolver, idempotency, and the
byte-identical off-path through ``ingest_turn``.

All tests use a real ``MemoryStore(":memory:")`` — no mocks.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from aelfrice.ingest import ingest_turn
from aelfrice.models import (
    BELIEF_FACTUAL,
    EDGE_TEMPORAL_NEXT,
    INGEST_SOURCE_LEGACY_UNKNOWN,
    INGEST_SOURCE_TRANSCRIPT,
    LOCK_NONE,
    Belief,
)
from aelfrice.spine_recompute import spine_divergence
from aelfrice.store import MemoryStore
from aelfrice.temporal_spine import (
    ENV_TEMPORAL_SPINE_WRITE,
    TEMPORAL_SPINE_EDGE_WEIGHT,
    backfill_temporal_spine,
    clear_temporal_spine,
    is_temporal_spine_write_enabled,
    maybe_backfill_temporal_spine,
    write_temporal_spine,
)


def _make_belief(
    store: MemoryStore,
    *,
    belief_id: str,
    content: str,
    session_id: str | None = None,
    created_at: str = "2026-01-01T00:00:00Z",
    log_id: str | None = None,
    with_log: bool = True,
    source_kind: str = INGEST_SOURCE_TRANSCRIPT,
) -> Belief:
    b = Belief(
        id=belief_id,
        content=content,
        content_hash=hashlib.sha256(content.encode()).hexdigest(),
        alpha=1.0,
        beta=1.0,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_NONE,
        locked_at=None,
        created_at=created_at,
        last_retrieved_at=None,
        session_id=session_id,
    )
    store.insert_belief(b)
    if with_log and session_id is not None:
        if log_id is not None:
            import json
            store._conn.execute(  # type: ignore[attr-defined]  # noqa: SLF001
                "INSERT INTO ingest_log (id, source_kind, raw_text, session_id, ts, "
                "derived_belief_ids) VALUES (?, ?, ?, ?, ?, ?)",
                (log_id, source_kind, content, session_id, created_at, json.dumps([belief_id])),
            )
            store._conn.commit()  # type: ignore[attr-defined]  # noqa: SLF001
        else:
            store.record_ingest(
                source_kind=source_kind,
                raw_text=content,
                session_id=session_id,
                ts=created_at,
                derived_belief_ids=[belief_id],
            )
    return b


def _spine_edges(store: MemoryStore) -> list[tuple[str, str, float]]:
    """All TEMPORAL_NEXT edges as (src, dst, weight), sorted."""
    rows = store._conn.execute(  # type: ignore[attr-defined]
        "SELECT src, dst, weight FROM edges WHERE type = ? ORDER BY src, dst",
        (EDGE_TEMPORAL_NEXT,),
    ).fetchall()
    return [(r[0], r[1], r[2]) for r in rows]


@pytest.fixture
def store() -> MemoryStore:
    return MemoryStore(":memory:")


# ---------------------------------------------------------------------------
# Flag resolver precedence
# ---------------------------------------------------------------------------


def test_flag_defaults_on(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    # Default-ON since the v4.0 #1064 writer flip: no env, no .aelfrice.toml.
    monkeypatch.delenv(ENV_TEMPORAL_SPINE_WRITE, raising=False)
    # start at an empty dir so no repo .aelfrice.toml is found
    assert is_temporal_spine_write_enabled(start=tmp_path) is True


def test_flag_explicit_opt_out(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    # The writer is opt-out now that the default is ON; the env var and the
    # TOML key must still be able to force it back off.
    monkeypatch.setenv(ENV_TEMPORAL_SPINE_WRITE, "off")
    assert is_temporal_spine_write_enabled(start=tmp_path) is False
    monkeypatch.delenv(ENV_TEMPORAL_SPINE_WRITE, raising=False)
    (tmp_path / ".aelfrice.toml").write_text(
        "[ingest]\nwrite_temporal_spine = false\n"
    )
    assert is_temporal_spine_write_enabled(start=tmp_path) is False


def test_flag_env_wins_over_kwarg(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_TEMPORAL_SPINE_WRITE, "off")
    assert is_temporal_spine_write_enabled(explicit=True) is False
    monkeypatch.setenv(ENV_TEMPORAL_SPINE_WRITE, "on")
    assert is_temporal_spine_write_enabled(explicit=False) is True


def test_flag_unrecognised_env_not_decisive(
    monkeypatch: pytest.MonkeyPatch, tmp_path,
) -> None:
    monkeypatch.setenv(ENV_TEMPORAL_SPINE_WRITE, "maybe")
    assert is_temporal_spine_write_enabled(explicit=True, start=tmp_path) is True
    # Non-decisive env falls through to the next rung; prove it against the
    # explicit=False lower rung rather than the (now default-ON) default, so
    # the assertion still isolates "unrecognised env did not decide."
    assert is_temporal_spine_write_enabled(explicit=False, start=tmp_path) is False


def test_flag_kwarg_wins_over_toml(
    monkeypatch: pytest.MonkeyPatch, tmp_path,
) -> None:
    monkeypatch.delenv(ENV_TEMPORAL_SPINE_WRITE, raising=False)
    (tmp_path / ".aelfrice.toml").write_text(
        "[ingest]\nwrite_temporal_spine = true\n"
    )
    assert is_temporal_spine_write_enabled(explicit=False, start=tmp_path) is False


def test_flag_toml_read(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.delenv(ENV_TEMPORAL_SPINE_WRITE, raising=False)
    (tmp_path / ".aelfrice.toml").write_text(
        "[ingest]\nwrite_temporal_spine = true\n"
    )
    assert is_temporal_spine_write_enabled(start=tmp_path) is True
    (tmp_path / ".aelfrice.toml").write_text(
        "[ingest]\nwrite_temporal_spine = false\n"
    )
    assert is_temporal_spine_write_enabled(start=tmp_path) is False


def test_flag_malformed_toml_not_decisive(
    monkeypatch: pytest.MonkeyPatch, tmp_path,
) -> None:
    monkeypatch.delenv(ENV_TEMPORAL_SPINE_WRITE, raising=False)
    (tmp_path / ".aelfrice.toml").write_text(
        "[ingest]\nwrite_temporal_spine = 'yes'\n"
    )
    # Malformed TOML value is non-decisive; prove it against the explicit=False
    # lower rung rather than the (now default-ON) default.
    assert is_temporal_spine_write_enabled(explicit=False, start=tmp_path) is False


# ---------------------------------------------------------------------------
# session_predecessor_id ordering contract
# ---------------------------------------------------------------------------


def test_predecessor_orders_by_created_at(store: MemoryStore) -> None:
    _make_belief(store, belief_id="b1", content="first fact",
                 session_id="s1", created_at="2026-01-01T00:00:01Z")
    _make_belief(store, belief_id="b2", content="second fact",
                 session_id="s1", created_at="2026-01-01T00:00:02Z")
    _make_belief(store, belief_id="b3", content="third fact",
                 session_id="s1", created_at="2026-01-01T00:00:03Z")
    assert store.session_predecessor_id("b1") is None
    assert store.session_predecessor_id("b2") == "b1"
    assert store.session_predecessor_id("b3") == "b2"


def test_predecessor_tie_breaks_on_insertion_order(store: MemoryStore) -> None:
    # Identical created_at: qualifying ingest_log ULID decides the chain.
    ts = "2026-01-01T00:00:00Z"
    _make_belief(store, belief_id="z-late", content="inserted first",
                 session_id="s1", created_at=ts)
    _make_belief(store, belief_id="a-early", content="inserted second",
                 session_id="s1", created_at=ts)
    assert store.session_predecessor_id("z-late") is None
    assert store.session_predecessor_id("a-early") == "z-late"


def test_predecessor_scoped_to_session(store: MemoryStore) -> None:
    _make_belief(store, belief_id="b1", content="session one fact",
                 session_id="s1", created_at="2026-01-01T00:00:01Z")
    _make_belief(store, belief_id="b2", content="session two fact",
                 session_id="s2", created_at="2026-01-01T00:00:02Z")
    assert store.session_predecessor_id("b2") is None


def test_predecessor_null_session_and_missing(store: MemoryStore) -> None:
    _make_belief(store, belief_id="b1", content="no session fact",
                 session_id=None)
    assert store.session_predecessor_id("b1") is None
    assert store.session_predecessor_id("nonexistent") is None


# ---------------------------------------------------------------------------
# write_temporal_spine
# ---------------------------------------------------------------------------


def test_writer_chains_session(store: MemoryStore) -> None:
    _make_belief(store, belief_id="b1", content="first fact",
                 session_id="s1", created_at="2026-01-01T00:00:01Z")
    _make_belief(store, belief_id="b2", content="second fact",
                 session_id="s1", created_at="2026-01-01T00:00:02Z")

    report = write_temporal_spine(store, new_belief_ids=["b1", "b2"])

    assert report.n_beliefs_seen == 2
    assert report.n_edges_written == 1
    assert report.n_skipped_no_predecessor == 1
    assert _spine_edges(store) == [
        ("b2", "b1", TEMPORAL_SPINE_EDGE_WEIGHT),
    ]


def test_writer_links_batch_to_prior_session_tail(store: MemoryStore) -> None:
    # b1 chained in an earlier turn; a later turn's batch must link its
    # first belief back to the store's existing session tail.
    _make_belief(store, belief_id="b1", content="prior turn fact",
                 session_id="s1", created_at="2026-01-01T00:00:01Z")
    write_temporal_spine(store, new_belief_ids=["b1"])

    _make_belief(store, belief_id="b2", content="next turn fact",
                 session_id="s1", created_at="2026-01-01T00:00:02Z")
    _make_belief(store, belief_id="b3", content="another next turn fact",
                 session_id="s1", created_at="2026-01-01T00:00:03Z")
    report = write_temporal_spine(store, new_belief_ids=["b2", "b3"])

    assert report.n_edges_written == 2
    assert _spine_edges(store) == [
        ("b2", "b1", TEMPORAL_SPINE_EDGE_WEIGHT),
        ("b3", "b2", TEMPORAL_SPINE_EDGE_WEIGHT),
    ]


def test_writer_sessions_isolated(store: MemoryStore) -> None:
    _make_belief(store, belief_id="a1", content="session a first",
                 session_id="sa", created_at="2026-01-01T00:00:01Z")
    _make_belief(store, belief_id="b1", content="session b first",
                 session_id="sb", created_at="2026-01-01T00:00:02Z")
    _make_belief(store, belief_id="a2", content="session a second",
                 session_id="sa", created_at="2026-01-01T00:00:03Z")

    report = write_temporal_spine(store, new_belief_ids=["a1", "b1", "a2"])

    assert report.n_edges_written == 1
    assert _spine_edges(store) == [
        ("a2", "a1", TEMPORAL_SPINE_EDGE_WEIGHT),
    ]


def test_writer_skips_null_session(store: MemoryStore) -> None:
    _make_belief(store, belief_id="b1", content="no session fact",
                 session_id=None)
    report = write_temporal_spine(store, new_belief_ids=["b1", "ghost"])
    assert report.n_beliefs_seen == 2
    assert report.n_skipped_no_session == 2
    assert _spine_edges(store) == []


def test_writer_idempotent(store: MemoryStore) -> None:
    _make_belief(store, belief_id="b1", content="first fact",
                 session_id="s1", created_at="2026-01-01T00:00:01Z")
    _make_belief(store, belief_id="b2", content="second fact",
                 session_id="s1", created_at="2026-01-01T00:00:02Z")

    first = write_temporal_spine(store, new_belief_ids=["b1", "b2"])
    second = write_temporal_spine(store, new_belief_ids=["b1", "b2"])

    assert first.n_edges_written == 1
    assert second.n_edges_written == 0
    assert second.n_skipped_existing == 1
    assert len(_spine_edges(store)) == 1


def test_writer_dedupes_input_ids(store: MemoryStore) -> None:
    _make_belief(store, belief_id="b1", content="first fact",
                 session_id="s1", created_at="2026-01-01T00:00:01Z")
    _make_belief(store, belief_id="b2", content="second fact",
                 session_id="s1", created_at="2026-01-01T00:00:02Z")
    report = write_temporal_spine(store, new_belief_ids=["b2", "b2", "b1"])
    assert report.n_beliefs_seen == 2
    assert report.n_edges_written == 1


# ---------------------------------------------------------------------------
# Ingest wiring
# ---------------------------------------------------------------------------

_TURN_ONE = "The staging database runs on port 5433."
_TURN_TWO = "The staging cache was flushed after the last deploy."


def test_ingest_default_on_chains_turns(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Default-ON since the #1064 writer flip: env unset → ingest chains.
    monkeypatch.delenv(ENV_TEMPORAL_SPINE_WRITE, raising=False)
    ingest_turn(store, _TURN_ONE, "test-source", session_id="s1",
                created_at="2026-01-01T00:00:01Z")
    ingest_turn(store, _TURN_TWO, "test-source", session_id="s1",
                created_at="2026-01-01T00:00:02Z")
    assert len(_spine_edges(store)) == 1


def test_ingest_explicit_off_writes_no_spine_edges(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Writer is opt-out now that the default is ON: forcing the env off must
    # suppress spine edges at ingest.
    monkeypatch.setenv(ENV_TEMPORAL_SPINE_WRITE, "0")
    ingest_turn(store, _TURN_ONE, "test-source", session_id="s1")
    ingest_turn(store, _TURN_TWO, "test-source", session_id="s1")
    assert _spine_edges(store) == []


def test_ingest_on_path_chains_consecutive_turns(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENV_TEMPORAL_SPINE_WRITE, "1")
    n1 = ingest_turn(store, _TURN_ONE, "test-source", session_id="s1",
                     created_at="2026-01-01T00:00:01Z")
    n2 = ingest_turn(store, _TURN_TWO, "test-source", session_id="s1",
                     created_at="2026-01-01T00:00:02Z")
    assert n1 == 1 and n2 == 1
    edges = _spine_edges(store)
    assert len(edges) == 1
    src, dst, weight = edges[0]
    assert weight == TEMPORAL_SPINE_EDGE_WEIGHT
    # src is the later turn's belief, dst the earlier turn's belief.
    src_belief = store.get_belief(src)
    dst_belief = store.get_belief(dst)
    assert src_belief is not None and dst_belief is not None
    assert src_belief.created_at > dst_belief.created_at


def test_ingest_on_path_skips_other_sessions(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENV_TEMPORAL_SPINE_WRITE, "1")
    ingest_turn(store, _TURN_ONE, "test-source", session_id="s1",
                created_at="2026-01-01T00:00:01Z")
    ingest_turn(store, _TURN_TWO, "test-source", session_id="s2",
                created_at="2026-01-01T00:00:02Z")
    assert _spine_edges(store) == []


# ---------------------------------------------------------------------------
# backfill_temporal_spine
# ---------------------------------------------------------------------------


def _seed_two_sessions(store: MemoryStore) -> None:
    _make_belief(store, belief_id="a1", content="session a first",
                 session_id="sa", created_at="2026-01-01T00:00:01Z")
    _make_belief(store, belief_id="a2", content="session a second",
                 session_id="sa", created_at="2026-01-01T00:00:02Z")
    _make_belief(store, belief_id="a3", content="session a third",
                 session_id="sa", created_at="2026-01-01T00:00:03Z")
    _make_belief(store, belief_id="b1", content="session b first",
                 session_id="sb", created_at="2026-01-01T00:00:02Z")
    _make_belief(store, belief_id="b2", content="session b second",
                 session_id="sb", created_at="2026-01-01T00:00:04Z")
    _make_belief(store, belief_id="n1", content="no session fact",
                 session_id=None)


def test_backfill_chains_all_sessions(store: MemoryStore) -> None:
    _seed_two_sessions(store)
    report = backfill_temporal_spine(store)
    assert report.n_sessions == 2
    assert report.n_beliefs_in_sessions == 5
    assert report.n_edges_written == 3
    assert report.n_edges_existing == 0
    assert _spine_edges(store) == [
        ("a2", "a1", TEMPORAL_SPINE_EDGE_WEIGHT),
        ("a3", "a2", TEMPORAL_SPINE_EDGE_WEIGHT),
        ("b2", "b1", TEMPORAL_SPINE_EDGE_WEIGHT),
    ]


def test_backfill_dry_run_writes_nothing(store: MemoryStore) -> None:
    _seed_two_sessions(store)
    report = backfill_temporal_spine(store, dry_run=True)
    assert report.n_edges_written == 3
    assert _spine_edges(store) == []


def test_backfill_idempotent(store: MemoryStore) -> None:
    _seed_two_sessions(store)
    first = backfill_temporal_spine(store)
    second = backfill_temporal_spine(store)
    assert first.n_edges_written == 3
    assert second.n_edges_written == 0
    assert second.n_edges_existing == 3
    assert len(_spine_edges(store)) == 3


def test_backfill_matches_writer_output(store: MemoryStore) -> None:
    """A backfilled store and a writer-chained store produce the same
    spine — the migration path and the ingest path are equivalent."""
    _seed_two_sessions(store)
    incremental = MemoryStore(":memory:")
    _seed_two_sessions(incremental)
    for bid in ("a1", "a2", "a3", "b1", "b2", "n1"):
        write_temporal_spine(incremental, new_belief_ids=[bid])

    backfill_temporal_spine(store)
    assert _spine_edges(store) == _spine_edges(incremental)


def test_backfill_empty_store(store: MemoryStore) -> None:
    report = backfill_temporal_spine(store)
    assert report.n_sessions == 0
    assert report.n_beliefs_in_sessions == 0
    assert report.n_edges_written == 0


# ---------------------------------------------------------------------------
# spine_neighbors traversal
# ---------------------------------------------------------------------------

from aelfrice.temporal_spine import spine_neighbors  # noqa: E402


def _chain(store: MemoryStore, ids: list[str], *, session: str = "s1") -> None:
    for i, bid in enumerate(ids):
        _make_belief(store, belief_id=bid, content=f"unique fact number {bid}",
                     session_id=session,
                     created_at=f"2026-01-01T00:00:{i:02d}Z")
    backfill_temporal_spine(store)


def test_neighbors_bidirectional_depth_one(store: MemoryStore) -> None:
    _chain(store, ["b1", "b2", "b3"])
    hits = spine_neighbors(store, ["b2"])
    assert [b.id for b in hits] == ["b3", "b1"]  # successor first, then pred


def test_neighbors_depth_two(store: MemoryStore) -> None:
    _chain(store, ["b1", "b2", "b3", "b4", "b5"])
    hits = spine_neighbors(store, ["b3"], depth=2)
    assert {b.id for b in hits} == {"b1", "b2", "b4", "b5"}


def test_neighbors_budget_caps_output(store: MemoryStore) -> None:
    _chain(store, ["b1", "b2", "b3", "b4", "b5"])
    hits = spine_neighbors(store, ["b3"], depth=2, node_budget=2)
    assert len(hits) == 2
    assert spine_neighbors(store, ["b3"], node_budget=0) == []


def test_neighbors_skip_but_continue_soft_deleted(store: MemoryStore) -> None:
    _chain(store, ["b1", "b2", "b3"])
    store.soft_delete_belief("b2")
    hits = spine_neighbors(store, ["b1"], depth=2)
    # b2 is traversed through (chain integrity) but never emitted.
    assert [b.id for b in hits] == ["b3"]


def test_neighbors_seeds_never_emitted(store: MemoryStore) -> None:
    _chain(store, ["b1", "b2"])
    hits = spine_neighbors(store, ["b1", "b2"], depth=3)
    assert hits == []


# ---------------------------------------------------------------------------
# Retrieval lane (retrieve_v2 wiring)
# ---------------------------------------------------------------------------

from aelfrice.retrieval import (  # noqa: E402
    ENV_TEMPORAL_SPINE,
    is_temporal_spine_enabled,
    last_lane_telemetry,
    resolve_temporal_spine_budget,
    retrieve_v2,
)

# The query shares terms with the anchor belief only; the chronological
# neighbours are lexically disjoint from it (the #1064 mechanism: ~84%
# of missing gold shares zero salient terms with the question).
_ANCHOR = "the kubernetes deployment rollout failed during the canary stage"
_BEFORE = "morning standup covered vacation plans and a birthday cake"
_AFTER = "someone watered the office plants and refilled the coffee pot"
_QUERY = "kubernetes canary rollout failure"


def _seed_lane_store(store: MemoryStore) -> None:
    _make_belief(store, belief_id="before", content=_BEFORE,
                 session_id="s1", created_at="2026-01-01T00:00:01Z")
    _make_belief(store, belief_id="anchor", content=_ANCHOR,
                 session_id="s1", created_at="2026-01-01T00:00:02Z")
    _make_belief(store, belief_id="after", content=_AFTER,
                 session_id="s1", created_at="2026-01-01T00:00:03Z")
    backfill_temporal_spine(store)


def test_lane_default_on_flag(
    monkeypatch: pytest.MonkeyPatch, tmp_path,
) -> None:
    # Default-ON since the #1064 lane flip (#1107 Phase 2). Start at an
    # empty dir so no repo .aelfrice.toml is found.
    monkeypatch.delenv(ENV_TEMPORAL_SPINE, raising=False)
    assert is_temporal_spine_enabled(start=tmp_path) is True
    assert is_temporal_spine_enabled(explicit=False, start=tmp_path) is False
    assert resolve_temporal_spine_budget() == 32
    assert resolve_temporal_spine_budget(explicit=7) == 7


def test_lane_explicit_opt_out(
    monkeypatch: pytest.MonkeyPatch, tmp_path,
) -> None:
    # The lane is opt-out now that the default is ON; the env var and the
    # TOML key must still force it back off.
    monkeypatch.setenv(ENV_TEMPORAL_SPINE, "off")
    assert is_temporal_spine_enabled(start=tmp_path) is False
    monkeypatch.delenv(ENV_TEMPORAL_SPINE, raising=False)
    (tmp_path / ".aelfrice.toml").write_text(
        "[retrieval]\nuse_temporal_spine = false\n"
    )
    assert is_temporal_spine_enabled(start=tmp_path) is False


def test_lane_off_omits_neighbours(store: MemoryStore) -> None:
    _seed_lane_store(store)
    result = retrieve_v2(store, _QUERY, use_temporal_spine=False)
    ids = {b.id for b in result.beliefs}
    assert "anchor" in ids
    assert "before" not in ids and "after" not in ids
    tel = last_lane_telemetry()
    assert tel.temporal_spine == 0
    assert tel.temporal_spine_candidates == 0


def test_lane_on_appends_chronological_neighbours(store: MemoryStore) -> None:
    _seed_lane_store(store)
    result = retrieve_v2(store, _QUERY, use_temporal_spine=True)
    ids = [b.id for b in result.beliefs]
    assert "anchor" in ids
    assert "before" in ids and "after" in ids
    # Never displaces L1 pre-packing: neighbours come after the anchor.
    assert ids.index("anchor") < ids.index("before")
    assert ids.index("anchor") < ids.index("after")
    tel = last_lane_telemetry()
    assert tel.temporal_spine == 2
    assert tel.temporal_spine_candidates == 2


def test_lane_env_var_enables(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _seed_lane_store(store)
    monkeypatch.setenv(ENV_TEMPORAL_SPINE, "1")
    result = retrieve_v2(store, _QUERY)
    ids = {b.id for b in result.beliefs}
    assert "before" in ids and "after" in ids


def test_lane_noop_guard_without_spine_edges(store: MemoryStore) -> None:
    # Same store shape but NO spine edges: lane on must be byte-identical
    # to lane off (the no-op guard for spineless stores).
    _make_belief(store, belief_id="anchor", content=_ANCHOR,
                 session_id="s1", created_at="2026-01-01T00:00:02Z")
    _make_belief(store, belief_id="other", content=_BEFORE,
                 session_id="s1", created_at="2026-01-01T00:00:01Z")
    off = retrieve_v2(store, _QUERY, use_temporal_spine=False)
    on = retrieve_v2(store, _QUERY, use_temporal_spine=True)
    assert [b.id for b in on.beliefs] == [b.id for b in off.beliefs]
    tel = last_lane_telemetry()
    assert tel.temporal_spine == 0


def test_lane_node_budget_kwarg(store: MemoryStore) -> None:
    _seed_lane_store(store)
    result = retrieve_v2(
        store, _QUERY, use_temporal_spine=True,
        temporal_spine_node_budget=1,
    )
    ids = {b.id for b in result.beliefs}
    # Budget 1 → exactly one neighbour emitted by the traversal.
    assert len(ids & {"before", "after"}) == 1
    tel = last_lane_telemetry()
    assert tel.temporal_spine_candidates == 1


# ---------------------------------------------------------------------------
# G4 — `aelf spine clear` (reversibility) + sentinel-gated auto-backfill
# ---------------------------------------------------------------------------


def _seed_two_session_beliefs(store: MemoryStore) -> None:
    _make_belief(store, belief_id="a1", content="alpha one",
                 session_id="s1", created_at="2026-01-01T00:00:00Z")
    _make_belief(store, belief_id="a2", content="alpha two",
                 session_id="s1", created_at="2026-01-01T00:01:00Z")
    _make_belief(store, belief_id="b1", content="beta one",
                 session_id="s2", created_at="2026-01-01T00:00:30Z")
    _make_belief(store, belief_id="b2", content="beta two",
                 session_id="s2", created_at="2026-01-01T00:02:00Z")


def test_clear_temporal_spine_removes_all_edges(store: MemoryStore) -> None:
    _seed_two_session_beliefs(store)
    backfill_temporal_spine(store)
    assert store.has_edge_type(EDGE_TEMPORAL_NEXT)
    removed = clear_temporal_spine(store)
    assert removed == 2                       # one edge per 2-belief session
    assert not store.has_edge_type(EDGE_TEMPORAL_NEXT)


def test_clear_temporal_spine_empty_is_zero(store: MemoryStore) -> None:
    assert clear_temporal_spine(store) == 0


def test_clear_leaves_beliefs_intact(store: MemoryStore) -> None:
    _seed_two_session_beliefs(store)
    backfill_temporal_spine(store)
    clear_temporal_spine(store)
    assert store.get_belief("a1") is not None
    assert store.get_belief("b2") is not None


def test_clear_then_rebuild_is_byte_identical(store: MemoryStore) -> None:
    """Deterministic backfill: clear + re-backfill reproduces the exact
    same spine (the G5 property the reversibility path relies on)."""
    _seed_two_session_beliefs(store)
    backfill_temporal_spine(store)
    before = _spine_edges(store)
    clear_temporal_spine(store)
    backfill_temporal_spine(store)
    assert _spine_edges(store) == before


def test_delete_edges_by_type_counts_and_scopes(store: MemoryStore) -> None:
    _seed_two_session_beliefs(store)
    backfill_temporal_spine(store)
    # A non-spine edge must survive a TEMPORAL_NEXT-scoped delete.
    from aelfrice.models import Edge
    store.insert_edge(Edge(src="a1", dst="b1", type="RELATES_TO", weight=0.5))
    removed = store.delete_edges_by_type(EDGE_TEMPORAL_NEXT)
    assert removed == 2
    assert store.edges_from("a1")  # RELATES_TO edge still present


# --- #1379: the clear must not eat rows the backfill cannot rebuild -------


def _all_temporal_next(store: MemoryStore) -> set[tuple[str, str, float, str | None]]:
    """Every TEMPORAL_NEXT row as (src, dst, weight, anchor_text)."""
    rows = store._conn.execute(  # type: ignore[attr-defined]
        "SELECT src, dst, weight, anchor_text FROM edges WHERE type = ?",
        (EDGE_TEMPORAL_NEXT,),
    ).fetchall()
    return {(r[0], r[1], r[2], r[3]) for r in rows}


def test_delete_spine_edges_keeps_anchored_and_off_weight_rows(
    store: MemoryStore,
) -> None:
    """Both conjuncts of the scope predicate are load-bearing.

    An anchored row at the spine weight and an unanchored row at another
    weight each survive; only the (anchor_text IS NULL, weight 0.8) row
    goes. Dropping either conjunct from the DELETE fails this.
    """
    from aelfrice.models import Edge
    _make_belief(store, belief_id="p1", content="p1", session_id="s")
    _make_belief(store, belief_id="p2", content="p2", session_id="s")
    _make_belief(store, belief_id="p3", content="p3", session_id="s")
    spine = Edge(
        src="p2", dst="p1", type=EDGE_TEMPORAL_NEXT,
        weight=TEMPORAL_SPINE_EDGE_WEIGHT,
    )
    anchored = Edge(
        src="p1", dst="p2", type=EDGE_TEMPORAL_NEXT,
        weight=TEMPORAL_SPINE_EDGE_WEIGHT, anchor_text="p1 succeeds p2",
    )
    off_weight = Edge(
        src="p3", dst="p1", type=EDGE_TEMPORAL_NEXT, weight=1.0,
    )
    for e in (spine, anchored, off_weight):
        store.insert_edge(e)

    removed = store.delete_spine_edges(
        EDGE_TEMPORAL_NEXT, TEMPORAL_SPINE_EDGE_WEIGHT,
    )

    assert removed == 1
    assert _all_temporal_next(store) == {
        ("p1", "p2", TEMPORAL_SPINE_EDGE_WEIGHT, "p1 succeeds p2"),
        ("p3", "p1", 1.0, None),
    }


def test_clear_then_backfill_preserves_prose_edge_direction(
    store: MemoryStore,
) -> None:
    """A prose-derived TEMPORAL_NEXT survives clear+backfill unreversed.

    The commit hook's triple extractor wrote src = the belief the sentence
    says came later; the backfill writes src = the belief that ingested
    later. For "X succeeds Y" those are opposite, so an unscoped clear
    followed by a backfill re-mints the row *inverted*, at an identical row
    count, which is why a count assertion cannot see it (#1379). Assert
    direction. The hook no longer writes, so the row is built here the way
    it stored one: subject ingested first, weight 1.0, the anchor text.
    """
    from aelfrice.models import Edge

    src, dst = "phase-two", "phase-one"
    _make_belief(
        store, belief_id=src, content="deployment phase two",
        session_id="sess1", created_at="2026-01-01T00:00:00Z",
    )
    _make_belief(
        store, belief_id=dst, content="deployment phase one",
        session_id="sess1", created_at="2026-01-01T00:00:01Z",
    )
    store.insert_edge(Edge(
        src=src, dst=dst, type=EDGE_TEMPORAL_NEXT, weight=1.0,
        anchor_text="deployment phase two succeeds deployment phase one",
    ))
    before = _all_temporal_next(store)
    assert before == {
        (src, dst, 1.0,
         "deployment phase two succeeds deployment phase one"),
    }

    clear_temporal_spine(store)
    backfill_temporal_spine(store)

    after = _all_temporal_next(store)
    # The prose row is still there, pointing the way it was asserted.
    assert before <= after
    # And whatever the backfill re-minted is separable from the prose row
    # by the exact predicate the scoped DELETE keys on. Asserting instead
    # that the *inverted prose tuple* is absent would be vacuous: the
    # backfill only ever writes weight 0.8 with a NULL anchor, so a row
    # carrying weight 1.0 and this anchor text is not a shape it can
    # produce, and that assertion would pass with the fix reverted.
    # This one cannot: if the two writers ever agreed on (weight,
    # anchor_text), the scoped DELETE would have no discriminator and
    # would go back to eating prose rows.
    for edge_src, edge_dst, weight, anchor in after - before:
        assert anchor is None, (
            f"backfill wrote an anchored row ({edge_src}->{edge_dst}); the "
            "scoped DELETE keys on anchor_text IS NULL and can no longer "
            "tell the two writers apart"
        )
        assert weight == 0.8, (
            f"backfill wrote weight {weight}; the scoped DELETE keys on "
            "weight = 0.8 and can no longer tell the two writers apart"
        )


# --- maybe_backfill_temporal_spine (per-store schema_meta auto migration) ---


def _clear_backfill_marker(store: MemoryStore) -> None:
    """Simulate a pre-#2003 store with no temporal_spine_backfill_complete row."""
    from aelfrice.temporal_spine import SCHEMA_META_TEMPORAL_SPINE_BACKFILL

    store._conn.execute(  # type: ignore[attr-defined]  # noqa: SLF001
        "DELETE FROM schema_meta WHERE key = ?",
        (SCHEMA_META_TEMPORAL_SPINE_BACKFILL,),
    )
    store._conn.commit()  # type: ignore[attr-defined]  # noqa: SLF001


def test_auto_backfill_deferred_when_writer_off(store: MemoryStore) -> None:
    from aelfrice.temporal_spine import SCHEMA_META_TEMPORAL_SPINE_BACKFILL

    _seed_two_session_beliefs(store)
    _clear_backfill_marker(store)
    result = maybe_backfill_temporal_spine(store, write_enabled=False)
    assert result.ran is False
    assert result.n_edges == 0
    # Deferred, NOT marker-written — so it re-arms after the flip.
    assert store.get_schema_meta(SCHEMA_META_TEMPORAL_SPINE_BACKFILL) is None
    assert not store.has_edge_type(EDGE_TEMPORAL_NEXT)


def test_auto_backfill_runs_when_enabled_and_writes_marker(
    store: MemoryStore,
) -> None:
    from aelfrice.temporal_spine import SCHEMA_META_TEMPORAL_SPINE_BACKFILL

    _seed_two_session_beliefs(store)
    _clear_backfill_marker(store)
    result = maybe_backfill_temporal_spine(store, write_enabled=True)
    assert result.ran is True
    assert result.n_edges == 2
    assert store.get_schema_meta(SCHEMA_META_TEMPORAL_SPINE_BACKFILL) is not None
    assert store.has_edge_type(EDGE_TEMPORAL_NEXT)


def test_auto_backfill_marker_makes_it_one_shot(
    store: MemoryStore,
) -> None:
    _seed_two_session_beliefs(store)
    _clear_backfill_marker(store)
    first = maybe_backfill_temporal_spine(store, write_enabled=True)
    second = maybe_backfill_temporal_spine(store, write_enabled=True)
    assert first.ran is True
    assert second.ran is False
    assert "schema_meta" in second.reason


def test_auto_backfill_rearms_after_flip(store: MemoryStore) -> None:
    """Writer-off leaves the check un-armed; a later writer-on call (the
    flip) fires it exactly once."""
    _seed_two_session_beliefs(store)
    _clear_backfill_marker(store)
    deferred = maybe_backfill_temporal_spine(store, write_enabled=False)
    fired = maybe_backfill_temporal_spine(store, write_enabled=True)
    assert deferred.ran is False
    assert fired.ran is True
    assert fired.n_edges == 2


def test_auto_backfill_default_gate_reads_writer_flag(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With write_enabled unset, the gate falls to the real resolver —
    default-ON since the #1064 writer flip means the backfill runs once
    without an explicit kwarg."""
    from aelfrice.temporal_spine import SCHEMA_META_TEMPORAL_SPINE_BACKFILL

    monkeypatch.delenv(ENV_TEMPORAL_SPINE_WRITE, raising=False)
    _seed_two_session_beliefs(store)
    _clear_backfill_marker(store)
    result = maybe_backfill_temporal_spine(store)
    assert result.ran is True
    assert store.get_schema_meta(SCHEMA_META_TEMPORAL_SPINE_BACKFILL) is not None


def test_auto_backfill_deferred_when_writer_opted_out(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit opt-out (env=0) defers the auto-backfill and leaves no
    marker, so re-enabling later still runs it once."""
    from aelfrice.temporal_spine import SCHEMA_META_TEMPORAL_SPINE_BACKFILL

    monkeypatch.setenv(ENV_TEMPORAL_SPINE_WRITE, "0")
    _seed_two_session_beliefs(store)
    _clear_backfill_marker(store)
    result = maybe_backfill_temporal_spine(store)
    assert result.ran is False
    assert store.get_schema_meta(SCHEMA_META_TEMPORAL_SPINE_BACKFILL) is None


@pytest.mark.timeout(20)
def test_per_store_backfill_runs_once_per_store_on_first_writable_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#2003: every unmarked store on the host gets backfilled once on first
    writable open, and a second writable open writes nothing."""
    from aelfrice.temporal_spine import SCHEMA_META_TEMPORAL_SPINE_BACKFILL

    monkeypatch.delenv(ENV_TEMPORAL_SPINE_WRITE, raising=False)
    stores = []
    for name in ("store_a.db", "store_b.db"):
        db = tmp_path / name
        seed = MemoryStore(str(db))
        _seed_two_session_beliefs(seed)
        _clear_backfill_marker(seed)
        assert not seed.has_edge_type(EDGE_TEMPORAL_NEXT)
        seed.close()
        stores.append(db)

    # Read-only open on an unmarked store must write nothing and leave no marker.
    ro = MemoryStore(str(stores[0]), read_only=True)
    try:
        assert not ro.has_edge_type(EDGE_TEMPORAL_NEXT)
        assert ro.get_schema_meta(SCHEMA_META_TEMPORAL_SPINE_BACKFILL) is None
    finally:
        ro.close()

    # Opening store_a writable backfills store_a; opening store_b still
    # backfills store_b (previously blocked by the host-wide sentinel).
    for db in stores:
        opened = MemoryStore(str(db))
        try:
            assert opened._conn.total_changes > 0  # type: ignore[attr-defined]  # noqa: SLF001
            assert len(_spine_edges(opened)) == 2
            assert opened.get_schema_meta(SCHEMA_META_TEMPORAL_SPINE_BACKFILL) is not None
        finally:
            opened.close()

        reopened = MemoryStore(str(db))
        try:
            assert reopened._conn.total_changes == 0  # type: ignore[attr-defined]  # noqa: SLF001
            assert len(_spine_edges(reopened)) == 2
        finally:
            reopened.close()


@pytest.mark.timeout(20)
def test_spine_clear_sets_marker_and_blocks_rebackfill_on_next_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#2003 / #1379: clearing the spine sets the per-store marker so
    neither a subsequent writable open nor maybe_backfill_temporal_spine
    rebuilds it automatically."""
    from aelfrice import cli
    from aelfrice.temporal_spine import SCHEMA_META_TEMPORAL_SPINE_BACKFILL

    # Part 1: unmarked store cleared directly -> marker must be written by
    # clear_temporal_spine itself so the next writable open does not rebuild.
    db_direct = tmp_path / "cleared-direct.db"
    seed_direct = MemoryStore(str(db_direct))
    _seed_two_session_beliefs(seed_direct)
    backfill_temporal_spine(seed_direct)
    _clear_backfill_marker(seed_direct)
    assert clear_temporal_spine(seed_direct) == 2
    marker = seed_direct.get_schema_meta(SCHEMA_META_TEMPORAL_SPINE_BACKFILL)
    assert marker is not None and marker.startswith("cleared:")
    seed_direct.close()

    reopened_direct = MemoryStore(str(db_direct))
    try:
        assert not reopened_direct.has_edge_type(EDGE_TEMPORAL_NEXT)
        assert reopened_direct._conn.total_changes == 0  # type: ignore[attr-defined]  # noqa: SLF001
    finally:
        reopened_direct.close()

    # Part 2: CLI `aelf spine clear` sets the cleared marker and stays cleared.
    db = tmp_path / "cleared.db"
    monkeypatch.setenv("AELFRICE_DB", str(db))
    seed = MemoryStore(str(db))
    _seed_two_session_beliefs(seed)
    backfill_temporal_spine(seed)
    assert len(_spine_edges(seed)) == 2
    seed.close()

    assert cli.main(["spine", "clear"]) == 0

    reopened = MemoryStore(str(db))
    try:
        assert not reopened.has_edge_type(EDGE_TEMPORAL_NEXT)
        cli_marker = reopened.get_schema_meta(SCHEMA_META_TEMPORAL_SPINE_BACKFILL)
        assert cli_marker is not None and cli_marker.startswith("cleared:")
        assert reopened._conn.total_changes == 0  # type: ignore[attr-defined]  # noqa: SLF001
        res = maybe_backfill_temporal_spine(reopened)
        assert res.ran is False
        assert not reopened.has_edge_type(EDGE_TEMPORAL_NEXT)
    finally:
        reopened.close()


@pytest.mark.timeout(20)
def test_docs_and_readme_claim_no_spine_gain_and_per_store_marker() -> None:
    """#2003: docs and README make no unmeasured real-store spine gain claim,
    do not claim TEMPORAL_NEXT/DERIVED_FROM are written for every
    conversation, and document the per-store schema_meta marker."""
    root = Path(__file__).resolve().parent.parent
    benchmarks_md = (root / "docs" / "concepts" / "BENCHMARKS.md").read_text(encoding="utf-8")
    config_md = (root / "docs" / "user" / "CONFIG.md").read_text(encoding="utf-8")
    design_md = (root / "docs" / "design" / "feature-temporal-spine.md").read_text(encoding="utf-8")
    readme_md = (root / "README.md").read_text(encoding="utf-8")

    assert "claims\n> no retrieval gain for the temporal spine" in benchmarks_md
    assert "aelfrice claims no retrieval gain\n# for this lane (#2003)" in config_md
    assert "aelfrice claims no gain\n> for it" in design_md
    assert "per-store" in design_md
    assert "temporal_spine_backfill_complete" in design_md
    assert "sentinel-gated on\n    `~/.aelfrice/spine-backfilled`" not in design_md
    assert "written for every conversation" not in readme_md


# --- CLI dispatch (`aelf spine {backfill,clear}`) --------------------------


def test_cli_spine_clear_dispatches(tmp_path, monkeypatch, capsys) -> None:
    from aelfrice import cli

    db = tmp_path / "store.db"
    monkeypatch.setenv("AELFRICE_DB", str(db))
    seed = MemoryStore(str(db))
    _seed_two_session_beliefs(seed)
    backfill_temporal_spine(seed)
    seed.close()

    assert cli.main(["spine", "clear"]) == 0
    out = capsys.readouterr().out
    assert "deleted 2 TEMPORAL_NEXT edge(s)" in out

    check = MemoryStore(str(db))
    assert not check.has_edge_type(EDGE_TEMPORAL_NEXT)
    check.close()


def test_cli_spine_clear_empty_store_is_zero(tmp_path, monkeypatch, capsys) -> None:
    from aelfrice import cli

    db = tmp_path / "store.db"
    monkeypatch.setenv("AELFRICE_DB", str(db))
    MemoryStore(str(db)).close()
    assert cli.main(["spine", "clear"]) == 0
    assert "deleted 0 TEMPORAL_NEXT edge(s)" in capsys.readouterr().out


# --- #2074: order by ingest_log ULID, never guess on no-log beliefs ----------


def test_spine_writers_order_by_ingest_log_ulid_and_verify_zero_gap(
    tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#2074: tied created_at with rowid order != ingest_log ULID order.

    Both the live writer (`write_temporal_spine`) and `aelf spine backfill`
    must emit the ingest_log ULID order, and `aelf spine verify` must report
    zero gap.
    """
    import io
    from aelfrice import cli

    db = tmp_path / "spine-2074.db"
    monkeypatch.setenv("AELFRICE_DB", str(db))
    ts = "2026-06-01T12:00:00Z"

    # Insert in rowid order: b_mid (rowid 1), c_last (rowid 2), a_first (rowid 3)
    # while ingest_log ULIDs order them: c_last (01AAA) < a_first (01BBB) < b_mid (01CCC).
    # Note belief IDs ("a_first" < "b_mid" < "c_last") also disagree with ULIDs.
    seed = MemoryStore(str(db))
    try:
        _make_belief(
            seed, belief_id="b_mid", content="second by rowid-1, third by log",
            session_id="s-2074", created_at=ts, log_id="01CCCCCCCCCCCCCCCCCCCCCCCC",
        )
        _make_belief(
            seed, belief_id="c_last", content="second by rowid-2, first by log",
            session_id="s-2074", created_at=ts, log_id="01AAAAAAAAAAAAAAAAAAAAAAAA",
        )
        _make_belief(
            seed, belief_id="a_first", content="third by rowid-3, second by log",
            session_id="s-2074", created_at=ts, log_id="01BBBBBBBBBBBBBBBBBBBBBBBB",
        )
        # Later corroboration on c_last must not reorder it after a_first/b_mid.
        seed._conn.execute(  # type: ignore[attr-defined]  # noqa: SLF001
            "INSERT INTO ingest_log (id, source_kind, raw_text, session_id, ts, "
            "derived_belief_ids) VALUES (?, ?, ?, ?, ?, ?)",
            (
                "01ZZZZZZZZZZZZZZZZZZZZZZZZ",
                INGEST_SOURCE_TRANSCRIPT,
                "corroboration",
                "s-2074",
                ts,
                '["c_last"]',
            ),
        )
        seed._conn.commit()  # type: ignore[attr-defined]  # noqa: SLF001

        assert seed.session_predecessor_id("c_last") is None
        assert seed.session_predecessor_id("a_first") == "c_last"
        assert seed.session_predecessor_id("b_mid") == "a_first"
        assert seed.session_belief_ids_ordered() == [
            ("s-2074", "c_last"),
            ("s-2074", "a_first"),
            ("s-2074", "b_mid"),
        ]

        report = write_temporal_spine(seed, new_belief_ids=["b_mid", "c_last", "a_first"])
        assert report.n_edges_written == 2
        expected = [
            ("a_first", "c_last", TEMPORAL_SPINE_EDGE_WEIGHT),
            ("b_mid", "a_first", TEMPORAL_SPINE_EDGE_WEIGHT),
        ]
        assert _spine_edges(seed) == expected

        div_live = spine_divergence(seed)
        assert div_live.missing_other == 0
        assert div_live.n_recomputed_only == 0
        assert div_live.reproduced_share == 1.0
    finally:
        seed.close()

    # Clear and rebuild via `aelf spine backfill`, then verify via `aelf spine verify`.
    assert cli.main(["spine", "clear"], out=io.StringIO()) == 0
    assert cli.main(["spine", "backfill"], out=io.StringIO()) == 0
    verify_buf = io.StringIO()
    assert cli.main(["spine", "verify"], out=verify_buf) == 0
    verify_out = verify_buf.getvalue()
    assert "reproduced (eligible) : 2 (100.00% of the 2 fan-in-1 eligible)" in verify_out
    assert "recomputed-only       : 0" in verify_out
    assert "other               : 0" in verify_out

    check = MemoryStore(str(db))
    try:
        assert _spine_edges(check) == [
            ("a_first", "c_last", TEMPORAL_SPINE_EDGE_WEIGHT),
            ("b_mid", "a_first", TEMPORAL_SPINE_EDGE_WEIGHT),
        ]
    finally:
        check.close()


def test_no_qualifying_ingest_log_row_gets_no_guessed_link(
    store: MemoryStore,
) -> None:
    """#2074 / ADR 0019 AC2: beliefs lacking a qualifying ingest_log row
    (missing row or legacy_unknown-only) get no guessed link from either writer.
    """
    ts = "2026-06-01T12:00:00Z"
    _make_belief(
        store, belief_id="q1", content="qualifying first",
        session_id="s1", created_at=ts, log_id="01AAAAAAAAAAAAAAAAAAAAAAAA",
    )
    _make_belief(
        store, belief_id="orphan", content="no ingest log row",
        session_id="s1", created_at=ts, with_log=False,
    )
    _make_belief(
        store, belief_id="synth", content="legacy_unknown synth row only",
        session_id="s1", created_at=ts, log_id="01BBBBBBBBBBBBBBBBBBBBBBBB",
        source_kind=INGEST_SOURCE_LEGACY_UNKNOWN,
    )
    _make_belief(
        store, belief_id="q2", content="qualifying second",
        session_id="s1", created_at=ts, log_id="01CCCCCCCCCCCCCCCCCCCCCCCC",
    )

    assert store.session_predecessor_id("orphan") is None
    assert store.session_predecessor_id("synth") is None
    assert store.session_predecessor_id("q2") == "q1"
    assert store.session_belief_ids_ordered() == [("s1", "q1"), ("s1", "q2")]

    live_report = write_temporal_spine(store, new_belief_ids=["q1", "orphan", "synth", "q2"])
    assert live_report.n_edges_written == 1
    assert _spine_edges(store) == [("q2", "q1", TEMPORAL_SPINE_EDGE_WEIGHT)]

    clear_temporal_spine(store)
    bf_report = backfill_temporal_spine(store)
    assert bf_report.n_edges_written == 1
    assert _spine_edges(store) == [("q2", "q1", TEMPORAL_SPINE_EDGE_WEIGHT)]
