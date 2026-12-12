"""Tests for `aelfrice.auditor` — the v1.1.0 structural auditor.

Three checks: orphan_edges, fts_sync, locked_contradicts. Each test
seeds a state that triggers exactly one check, asserting the report's
`failed` flag and the specific finding's severity / count.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from aelfrice.auditor import (
    CHECK_CORPUS_VOLUME,
    CHECK_FTS_SYNC,
    CHECK_INGEST_GAP,
    CHECK_LOCK_BUDGET,
    CHECK_LOCKED_CONTRADICTS,
    CHECK_ORPHAN_EDGES,
    CORPUS_MIN_DEFAULT,
    CORPUS_MIN_PROJECT_AGE_DAYS,
    SEVERITY_FAIL,
    SEVERITY_INFO,
    SEVERITY_WARN,
    audit,
)
from aelfrice.models import (
    BELIEF_FACTUAL,
    EDGE_CONTRADICTS,
    EDGE_SUPPORTS,
    LOCK_NONE,
    LOCK_USER,
    ORIGIN_AGENT_INFERRED,
    Belief,
    Edge,
)
from aelfrice.render_cost import BELIEF_LINE_WRAPPER_CHARS
from aelfrice.retrieval import (
    DEFAULT_TOKEN_BUDGET,
    RELEVANCE_BUDGET_FLOOR_FRACTION,
)
from aelfrice.store import MemoryStore


@pytest.fixture
def store(tmp_path: Path):
    s = MemoryStore(str(tmp_path / "audit.db"))
    yield s
    s.close()


def _belief(bid: str, *, content: str = None, locked: bool = False) -> Belief:
    return Belief(
        id=bid,
        content=content or f"belief content for {bid}",
        content_hash=f"hash-{bid}",
        alpha=9.0 if locked else 1.0,
        beta=0.5,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_USER if locked else LOCK_NONE,
        locked_at="2026-04-27T00:00:00Z" if locked else None,
        created_at="2026-04-27T00:00:00Z",
        last_retrieved_at=None,
    )


def _find(report, check: str):
    for f in report.findings:
        if f.check == check:
            return f
    raise AssertionError(f"finding for {check!r} not in report")


# --- Empty store -----------------------------------------------------


def test_audit_empty_store_passes_all_checks(store: MemoryStore) -> None:
    report = audit(store)
    assert not report.failed
    for f in report.findings:
        assert f.severity == SEVERITY_INFO


def test_audit_empty_store_metrics_are_zeros(store: MemoryStore) -> None:
    report = audit(store)
    assert report.metrics["beliefs"] == 0
    assert report.metrics["threads"] == 0
    assert report.metrics["locked"] == 0


# --- orphan_edges ----------------------------------------------------


def test_audit_flags_orphan_edge(store: MemoryStore) -> None:
    """An edge whose dst doesn't exist must fail the orphan_edges check."""
    a = _belief("aaaa")
    store.insert_belief(a)
    # Insert an edge to a missing dst by going under the API:
    store._conn.execute(  # type: ignore[attr-defined]
        "INSERT INTO edges (src, dst, type, weight) VALUES (?, ?, ?, ?)",
        (a.id, "ghost", EDGE_SUPPORTS, 1.0),
    )
    store._conn.commit()  # type: ignore[attr-defined]
    report = audit(store)
    assert report.failed
    f = _find(report, CHECK_ORPHAN_EDGES)
    assert f.severity == SEVERITY_FAIL
    assert f.count == 1


def test_audit_clean_edges_pass_orphan_check(store: MemoryStore) -> None:
    a, b = _belief("aaaa"), _belief("bbbb")
    store.insert_belief(a)
    store.insert_belief(b)
    store.insert_edge(Edge(src=a.id, dst=b.id, type=EDGE_SUPPORTS, weight=1.0))
    report = audit(store)
    f = _find(report, CHECK_ORPHAN_EDGES)
    assert f.severity == SEVERITY_INFO
    assert f.count == 0


# --- fts_sync --------------------------------------------------------


def test_audit_flags_fts_drift(store: MemoryStore) -> None:
    """A belief without its FTS mirror row must fail fts_sync."""
    a = _belief("aaaa")
    store.insert_belief(a)
    # Manually delete the FTS row so beliefs and beliefs_fts disagree:
    store._conn.execute(  # type: ignore[attr-defined]
        "DELETE FROM beliefs_fts WHERE id = ?", (a.id,),
    )
    store._conn.commit()  # type: ignore[attr-defined]
    report = audit(store)
    assert report.failed
    f = _find(report, CHECK_FTS_SYNC)
    assert f.severity == SEVERITY_FAIL
    assert f.count == 1


def test_audit_passes_fts_sync_after_normal_inserts(store: MemoryStore) -> None:
    for bid in ("aa", "bb", "cc"):
        store.insert_belief(_belief(bid))
    report = audit(store)
    f = _find(report, CHECK_FTS_SYNC)
    assert f.severity == SEVERITY_INFO


# --- locked_contradicts ---------------------------------------------


def test_audit_flags_locked_contradicts_pair(store: MemoryStore) -> None:
    """Two locked beliefs joined by CONTRADICTS must fail."""
    a = _belief("aaaa", content="rule one is true", locked=True)
    b = _belief("bbbb", content="rule one is false", locked=True)
    store.insert_belief(a)
    store.insert_belief(b)
    store.insert_edge(Edge(src=a.id, dst=b.id, type=EDGE_CONTRADICTS, weight=1.0))
    report = audit(store)
    assert report.failed
    f = _find(report, CHECK_LOCKED_CONTRADICTS)
    assert f.severity == SEVERITY_FAIL
    assert f.count == 1


def test_audit_ignores_unlocked_contradicts(store: MemoryStore) -> None:
    """A CONTRADICTS edge between unlocked beliefs is informational."""
    a = _belief("aaaa", content="rule one is true")
    b = _belief("bbbb", content="rule one is false")
    store.insert_belief(a)
    store.insert_belief(b)
    store.insert_edge(Edge(src=a.id, dst=b.id, type=EDGE_CONTRADICTS, weight=1.0))
    report = audit(store)
    f = _find(report, CHECK_LOCKED_CONTRADICTS)
    assert f.severity == SEVERITY_INFO
    assert not report.failed


def test_audit_locked_contradicts_pair_is_undirected(store: MemoryStore) -> None:
    """CONTRADICTS dst→src is the same finding as src→dst — pair-level."""
    a = _belief("aaaa", content="rule one is true", locked=True)
    b = _belief("bbbb", content="rule one is false", locked=True)
    store.insert_belief(a)
    store.insert_belief(b)
    # Two contradicts edges — one each direction. Should still be ONE pair.
    store.insert_edge(Edge(src=a.id, dst=b.id, type=EDGE_CONTRADICTS, weight=1.0))
    store.insert_edge(Edge(src=b.id, dst=a.id, type=EDGE_CONTRADICTS, weight=1.0))
    report = audit(store)
    f = _find(report, CHECK_LOCKED_CONTRADICTS)
    assert f.count == 1


# --- failed flag aggregation ----------------------------------------


def test_audit_failed_when_any_check_fails(store: MemoryStore) -> None:
    a = _belief("aaaa")
    store.insert_belief(a)
    store._conn.execute(  # type: ignore[attr-defined]
        "DELETE FROM beliefs_fts WHERE id = ?", (a.id,),
    )
    store._conn.commit()  # type: ignore[attr-defined]
    report = audit(store)
    assert report.failed


def test_audit_metrics_include_avg_confidence(store: MemoryStore) -> None:
    a = _belief("aaaa")
    store.insert_belief(a)
    report = audit(store)
    # alpha=1.0, beta=0.5 → posterior mean 0.667
    assert 0.6 <= report.metrics["avg_confidence"] <= 0.7


# --- corpus_volume check (issue #116) -------------------------------


def test_corpus_volume_warns_on_low_count_in_old_project(
    store: MemoryStore,
) -> None:
    """Established project (>7d) with few beliefs gets a warn finding."""
    a = _belief("aaaa")
    store.insert_belief(a)
    report = audit(store, corpus_min=50, project_age_days=30)
    f = _find(report, CHECK_CORPUS_VOLUME)
    assert f.severity == SEVERITY_WARN
    assert f.count == 1
    assert "aelf onboard" in f.detail


def test_corpus_volume_silent_on_brand_new_project(
    store: MemoryStore,
) -> None:
    """Project under threshold age never warns even with empty store."""
    report = audit(store, corpus_min=50, project_age_days=2)
    f = _find(report, CHECK_CORPUS_VOLUME)
    assert f.severity == SEVERITY_INFO
    assert f.count == 0


def test_corpus_volume_silent_when_age_unknown(store: MemoryStore) -> None:
    """No git, no commits, etc → never warn (we cannot tell)."""
    report = audit(store, corpus_min=50, project_age_days=None)
    f = _find(report, CHECK_CORPUS_VOLUME)
    assert f.severity == SEVERITY_INFO


def test_corpus_volume_passes_when_threshold_met(
    store: MemoryStore,
) -> None:
    for i in range(5):
        store.insert_belief(_belief(f"b{i:03d}"))
    report = audit(store, corpus_min=3, project_age_days=30)
    f = _find(report, CHECK_CORPUS_VOLUME)
    assert f.severity == SEVERITY_INFO
    assert f.count == 5


def test_corpus_volume_does_not_affect_failed_flag(
    store: MemoryStore,
) -> None:
    """The check is informational; never flips report.failed."""
    report = audit(store, corpus_min=50, project_age_days=30)
    assert report.failed is False


def test_corpus_volume_default_threshold_is_50() -> None:
    assert CORPUS_MIN_DEFAULT == 50
    assert CORPUS_MIN_PROJECT_AGE_DAYS == 7


# --- lock budget pressure (#1016-D) ----------------------------------


def _lock(bid: str, n_chars: int) -> Belief:
    """A locked belief whose content is `n_chars` long (≈ n_chars/4 tok)."""
    return Belief(
        id=bid,
        content="x" * n_chars,
        content_hash=f"hash-{bid}",
        alpha=9.0,
        beta=0.5,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_USER,
        locked_at="2026-04-27T00:00:00Z",
        created_at="2026-04-27T00:00:00Z",
        last_retrieved_at=None,
    )


def test_lock_budget_info_when_no_locks(store: MemoryStore) -> None:
    store.insert_belief(_belief("plain"))  # unlocked → not counted
    f = _find(audit(store), CHECK_LOCK_BUDGET)
    assert f.severity == SEVERITY_INFO
    assert f.count == 0
    assert "no locked beliefs" in f.detail


# #1526: these three thresholds are sized off the constants the check reads,
# not off literals. The check compares `_belief_tokens(locked)` against
# `DEFAULT_TOKEN_BUDGET`. The budget did not move, but the cost function did
# -- a belief now costs its rendered `<belief>` line -- so a lock length
# written as "12000 chars, which is over 2400 tokens" stopped meaning what it
# said, and a literal would go stale again on the next cost change.
def _chars_for_tokens(n_tokens: int) -> int:
    """Content length whose #1526 pack cost is about `n_tokens` tokens."""
    return max(1, n_tokens * 4 - BELIEF_LINE_WRAPPER_CHARS)


def test_lock_budget_info_when_under_budget(store: MemoryStore) -> None:
    store.insert_belief(_lock("small", _chars_for_tokens(100)))
    f = _find(audit(store), CHECK_LOCK_BUDGET)
    assert f.severity == SEVERITY_INFO
    assert 0 < f.count < DEFAULT_TOKEN_BUDGET


def test_lock_budget_warns_when_locks_meet_or_exceed_budget(
    store: MemoryStore,
) -> None:
    store.insert_belief(
        _lock("fat", _chars_for_tokens(DEFAULT_TOKEN_BUDGET + 500))
    )
    report = audit(store)
    f = _find(report, CHECK_LOCK_BUDGET)
    assert f.severity == SEVERITY_WARN
    assert f.count >= DEFAULT_TOKEN_BUDGET
    assert "#1016" in f.detail
    # Advisory only — never flips the failed flag.
    assert report.failed is False


def test_lock_budget_info_notes_relevance_floor_engagement(
    store: MemoryStore,
) -> None:
    # Between the relevance floor and the budget: info, but the detail flags
    # that the floor caps query results.
    floor = int(DEFAULT_TOKEN_BUDGET * RELEVANCE_BUDGET_FLOOR_FRACTION)
    store.insert_belief(
        _lock("mid", _chars_for_tokens((floor + DEFAULT_TOKEN_BUDGET) // 2))
    )
    f = _find(audit(store), CHECK_LOCK_BUDGET)
    assert f.severity == SEVERITY_INFO
    assert "relevance floor" in f.detail


# --- ingest gap (#1011) ----------------------------------------------


def _conv_belief(bid: str, created_at: str) -> Belief:
    """A conversation-derived (agent_inferred) belief at `created_at`."""
    return Belief(
        id=bid,
        content=f"conversational fact {bid}",
        content_hash=f"hash-{bid}",
        alpha=1.0,
        beta=0.5,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_NONE,
        locked_at=None,
        created_at=created_at,
        last_retrieved_at=None,
        origin=ORIGIN_AGENT_INFERRED,
    )


def test_ingest_gap_info_when_no_turn_ts(store: MemoryStore) -> None:
    """No transcript supplied → no-op info (caller owns the FS read)."""
    f = _find(audit(store), CHECK_INGEST_GAP)
    assert f.severity == SEVERITY_INFO
    assert f.count == 0


def test_ingest_gap_info_when_turn_ts_unparseable(store: MemoryStore) -> None:
    f = _find(audit(store, latest_turn_ts="not-a-timestamp"), CHECK_INGEST_GAP)
    assert f.severity == SEVERITY_INFO


def test_ingest_gap_warns_when_turns_newer_than_last_belief(
    store: MemoryStore,
) -> None:
    store.insert_belief(_conv_belief("b1", "2026-06-20T00:00:00+00:00"))
    report = audit(store, latest_turn_ts="2026-06-25T00:00:00+00:00")
    f = _find(report, CHECK_INGEST_GAP)
    assert f.severity == SEVERITY_WARN
    assert f.count == 5  # ~5 days of gap
    assert "#1011" in f.detail
    assert report.failed is False  # advisory only


def test_ingest_gap_warns_when_nothing_ingested(store: MemoryStore) -> None:
    """Turns logged but zero conversation-derived beliefs → warn."""
    f = _find(
        audit(store, latest_turn_ts="2026-06-25T00:00:00+00:00"),
        CHECK_INGEST_GAP,
    )
    assert f.severity == SEVERITY_WARN
    assert "nothing has been ingested" in f.detail


def test_ingest_gap_info_when_belief_newer_than_turns(
    store: MemoryStore,
) -> None:
    store.insert_belief(_conv_belief("b1", "2026-06-25T00:00:00+00:00"))
    f = _find(
        audit(store, latest_turn_ts="2026-06-20T00:00:00+00:00"),
        CHECK_INGEST_GAP,
    )
    assert f.severity == SEVERITY_INFO
    assert "up to date" in f.detail


def test_ingest_gap_handles_z_suffix_belief_vs_offset_turn(
    store: MemoryStore,
) -> None:
    """Mixed ISO formats (belief `Z`, turn `+00:00`) compare correctly."""
    store.insert_belief(_conv_belief("b1", "2026-06-20T00:00:00Z"))
    f = _find(
        audit(store, latest_turn_ts="2026-06-22T00:00:00+00:00"),
        CHECK_INGEST_GAP,
    )
    assert f.severity == SEVERITY_WARN
    assert f.count == 2


# --- credal_gap (#1894) ----------------------------------------------


def test_credal_gap_counts_untested_user_factual_not_tested_agent_factual(
    store: MemoryStore,
) -> None:
    """#1894: credal_gap counts beliefs with no feedback_history row.

    An untested user factual belief at (3.0, 1.0) (mass 4.0 > 3.5) MUST
    be counted, while an agent factual belief with one feedback event
    moving it from (0.6, 1.0) to (1.6, 1.0) (mass 2.6 <= 3.5) MUST NOT
    be counted. Both assertions fail under the stale `a + b <= 3.5` rule.
    """
    from aelfrice.classification_core import USER_SOURCE, get_source_adjusted_prior
    from aelfrice.feedback import apply_feedback
    from aelfrice.models import ORIGIN_USER_TRANSCRIPT

    ua, ub = get_source_adjusted_prior(BELIEF_FACTUAL, USER_SOURCE)
    assert (ua, ub) == (3.0, 1.0)
    aa, ab = get_source_adjusted_prior(BELIEF_FACTUAL, "agent")
    assert aa == pytest.approx(0.6)
    assert ab == 1.0

    user_fact = Belief(
        id="u-fact-1",
        content="The test suite runs on Archon over SSH.",
        content_hash="hash-u-fact-1",
        alpha=ua,
        beta=ub,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_NONE,
        locked_at=None,
        created_at="2026-10-01T00:00:00Z",
        last_retrieved_at=None,
        origin=ORIGIN_USER_TRANSCRIPT,
    )
    store.insert_belief(user_fact)
    # Untested user factual belief alone: mass 4.0, zero feedback rows -> 1.
    assert audit(store).metrics["credal_gap"] == 1

    agent_fact = Belief(
        id="a-fact-1",
        content="The cache warms lazily on first read.",
        content_hash="hash-a-fact-1",
        alpha=aa,
        beta=ab,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_NONE,
        locked_at=None,
        created_at="2026-10-01T00:00:00Z",
        last_retrieved_at=None,
        origin=ORIGIN_AGENT_INFERRED,
    )
    store.insert_belief(agent_fact)
    apply_feedback(store, agent_fact.id, valence=1.0, source="used")
    updated = store.get_belief(agent_fact.id)
    assert updated is not None
    assert updated.alpha == pytest.approx(1.6)
    assert updated.beta == 1.0

    # Combined: only the untested user factual belief is counted (1, not 1
    # from the wrong belief; removing user_fact leaves 0, not 1).
    assert audit(store).metrics["credal_gap"] == 1
    store.delete_belief(user_fact.id)
    assert audit(store).metrics["credal_gap"] == 0


def test_credal_gap_fallback_when_feedback_table_absent(tmp_path: Path) -> None:
    """#1894: when feedback_history does not exist, fall back to exact prior."""
    from aelfrice.models import ORIGIN_USER_TRANSCRIPT

    db = tmp_path / "no-fh.db"
    s = MemoryStore(str(db))
    try:
        s.insert_belief(Belief(
            id="uf",
            content="User factual prior",
            content_hash="h-uf",
            alpha=3.0,
            beta=1.0,
            type=BELIEF_FACTUAL,
            lock_level=LOCK_NONE,
            locked_at=None,
            created_at="2026-10-01T00:00:00Z",
            last_retrieved_at=None,
            origin=ORIGIN_USER_TRANSCRIPT,
        ))
        s.insert_belief(Belief(
            id="af-tested",
            content="Agent factual with feedback delta",
            content_hash="h-af-tested",
            alpha=1.6,
            beta=1.0,
            type=BELIEF_FACTUAL,
            lock_level=LOCK_NONE,
            locked_at=None,
            created_at="2026-10-01T00:00:00Z",
            last_retrieved_at=None,
            origin=ORIGIN_AGENT_INFERRED,
        ))
        s._conn.execute("DROP TABLE feedback_history")  # pyright: ignore[reportPrivateUsage]
        s._conn.commit()  # pyright: ignore[reportPrivateUsage]
        assert audit(s).metrics["credal_gap"] == 1
    finally:
        s.close()
