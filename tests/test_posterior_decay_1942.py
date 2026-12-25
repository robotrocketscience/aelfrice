"""Tests for #1942 read-time Jeffreys (0.5, 0.5) exponential posterior decay."""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from aelfrice.feedback import apply_feedback
from aelfrice.models import BELIEF_FACTUAL, LOCK_NONE, LOCK_USER, Belief
from aelfrice.retrieval import (
    ENV_POSTERIOR_DECAY_HALF_LIFE_DAYS,
    resolve_posterior_decay_half_life_days,
    retrieve,
    retrieve_v2,
    retrieve_with_tiers,
)
from aelfrice.scoring import (
    DEFAULT_POSTERIOR_DECAY_HALF_LIFE_DAYS,
    JEFFREYS_PRIOR_ALPHA,
    JEFFREYS_PRIOR_BETA,
    decayed_posterior,
    posterior_mean,
)
from aelfrice.store import MemoryStore


def test_decayed_posterior_exact_half_life_math() -> None:
    """One half-life moves (alpha, beta) halfway toward Jeffreys (0.5, 0.5)."""
    a, b = decayed_posterior(3.0, 1.0, age_days=30.0, half_life_days=30.0)
    assert math.isclose(a, 1.75, rel_tol=1e-12)
    assert math.isclose(b, 0.75, rel_tol=1e-12)
    # After 60d (2 half-lives), stale birth prior (3.0, 1.0) drops below 2/3.
    a60, b60 = decayed_posterior(3.0, 1.0, age_days=60.0, half_life_days=30.0)
    assert posterior_mean(a60, b60) < 2.0 / 3.0
    # Corroborated belief (10.0, 1.0) stays well above 2/3 even after 60d.
    ac, bc = decayed_posterior(10.0, 1.0, age_days=60.0, half_life_days=30.0)
    assert posterior_mean(ac, bc) > 0.80


@pytest.mark.parametrize(
    ("age_days", "half_life"),
    [
        (0.0, 30.0),
        (-5.0, 30.0),
        (90.0, 0.0),
        (90.0, -10.0),
        (float("nan"), 30.0),
        (90.0, float("inf")),
    ],
)
def test_decayed_posterior_noop_guards(age_days: float, half_life: float) -> None:
    """Zero/negative/non-finite age or half-life leaves (alpha, beta) unchanged."""
    assert decayed_posterior(4.0, 1.5, age_days=age_days, half_life_days=half_life) == (
        4.0,
        1.5,
    )


def test_decayed_posterior_converges_to_jeffreys_prior() -> None:
    a, b = decayed_posterior(50.0, 2.0, age_days=10000.0, half_life_days=30.0)
    assert math.isclose(a, JEFFREYS_PRIOR_ALPHA, abs_tol=1e-9)
    assert math.isclose(b, JEFFREYS_PRIOR_BETA, abs_tol=1e-9)


def test_resolve_posterior_decay_half_life_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Precedence: env > explicit kwarg > TOML > default (0.0 opt-in), negative -> 0.0."""
    monkeypatch.delenv(ENV_POSTERIOR_DECAY_HALF_LIFE_DAYS, raising=False)
    assert resolve_posterior_decay_half_life_days(start=tmp_path) == 0.0
    assert resolve_posterior_decay_half_life_days(start=tmp_path) == (
        DEFAULT_POSTERIOR_DECAY_HALF_LIFE_DAYS
    )

    toml_file = tmp_path / ".aelfrice.toml"
    toml_file.write_text("[retrieval]\nposterior_decay_half_life_days = 14.0\n")
    assert resolve_posterior_decay_half_life_days(start=tmp_path) == 14.0
    assert resolve_posterior_decay_half_life_days(45.0, start=tmp_path) == 45.0
    assert resolve_posterior_decay_half_life_days(-5.0, start=tmp_path) == 0.0

    monkeypatch.setenv(ENV_POSTERIOR_DECAY_HALF_LIFE_DAYS, "0")
    assert resolve_posterior_decay_half_life_days(45.0, start=tmp_path) == 0.0

    monkeypatch.setenv(ENV_POSTERIOR_DECAY_HALF_LIFE_DAYS, "not-a-number")
    assert resolve_posterior_decay_half_life_days(45.0, start=tmp_path) == 45.0

    # Non-finite values fall through consistently at env and explicit layers.
    monkeypatch.setenv(ENV_POSTERIOR_DECAY_HALF_LIFE_DAYS, "nan")
    assert resolve_posterior_decay_half_life_days(45.0, start=tmp_path) == 45.0
    monkeypatch.delenv(ENV_POSTERIOR_DECAY_HALF_LIFE_DAYS, raising=False)
    assert resolve_posterior_decay_half_life_days(float("inf"), start=tmp_path) == 14.0


def test_retrieval_ranks_fresh_or_corroborated_above_stale_birth_prior(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stale birth-prior L1 belief loses to fresh equal-BM25 belief under 30d decay."""
    monkeypatch.delenv(ENV_POSTERIOR_DECAY_HALF_LIFE_DAYS, raising=False)
    store = MemoryStore(":memory:")
    now_dt = datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc)
    now_ts = int(now_dt.timestamp())
    old_iso = (now_dt - timedelta(days=120)).isoformat()
    fresh_iso = (now_dt - timedelta(days=1)).isoformat()

    # Identical BM25 text match on query token "quasar_flux", same stored (alpha, beta).
    stale_b = Belief(
        id="aaaa_stale",
        content="quasar_flux calibration constant alpha",
        content_hash="h_stale",
        alpha=3.0,
        beta=1.0,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_NONE,
        locked_at=None,
        created_at=old_iso,
        last_retrieved_at=None,
    )
    fresh_b = Belief(
        id="zzzz_fresh",
        content="quasar_flux calibration constant beta",
        content_hash="h_fresh",
        alpha=3.0,
        beta=1.0,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_NONE,
        locked_at=None,
        created_at=fresh_iso,
        last_retrieved_at=None,
    )
    store.insert_belief(stale_b)
    store.insert_belief(fresh_b)

    # With 30d decay enabled: fresh_b ranks ahead of stale_b even though id "aaaa" < "zzzz".
    decayed_hits = retrieve_v2(
        store,
        "quasar_flux calibration constant",
        now_ts=now_ts,
        posterior_weight=0.5,
        posterior_decay_half_life_days=30.0,
        use_entity_index=False,
        use_bfs=False,
        use_bm25f=False,
        use_entity_persist_demote=False,
        use_origin_tiebreak=False,
        use_intentional_clustering=False,
        use_temporal_spine=False,
    )
    ids_decayed = [b.id for b in decayed_hits.beliefs]
    assert ids_decayed == ["zzzz_fresh", "aaaa_stale"]

    # Stored SQLite (alpha, beta) MUST NOT be mutated by read-time decay.
    reloaded = store.get_belief("aaaa_stale")
    assert reloaded is not None
    assert reloaded.alpha == 3.0
    assert reloaded.beta == 1.0

    # Disabling decay (half_life=0.0) restores lexicographic id tie-break ("aaaa" before "zzzz").
    no_decay_hits = retrieve_v2(
        store,
        "quasar_flux calibration constant",
        now_ts=now_ts,
        posterior_weight=0.5,
        posterior_decay_half_life_days=0.0,
        use_entity_index=False,
        use_bfs=False,
        use_bm25f=False,
        use_entity_persist_demote=False,
        use_origin_tiebreak=False,
        use_intentional_clustering=False,
        use_temporal_spine=False,
    )
    assert [b.id for b in no_decay_hits.beliefs] == ["aaaa_stale", "zzzz_fresh"]
    store.close()


def test_activity_anchor_preserves_recently_confirmed_belief(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An old belief with a recent last_confirmed_at does NOT decay from created_at."""
    monkeypatch.delenv(ENV_POSTERIOR_DECAY_HALF_LIFE_DAYS, raising=False)
    store = MemoryStore(":memory:")
    now_dt = datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc)
    now_ts = int(now_dt.timestamp())
    old_iso = (now_dt - timedelta(days=120)).isoformat()
    recent_iso = (now_dt - timedelta(days=1)).isoformat()

    confirmed_old = Belief(
        id="zzzz_confirmed",
        content="nebula_drift threshold rule one",
        content_hash="h_conf",
        alpha=3.0,
        beta=1.0,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_NONE,
        locked_at=None,
        created_at=old_iso,
        last_retrieved_at=None,
        last_confirmed_at=recent_iso,
    )
    unconfirmed_old = Belief(
        id="aaaa_unconfirmed",
        content="nebula_drift threshold rule two",
        content_hash="h_unconf",
        alpha=3.0,
        beta=1.0,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_NONE,
        locked_at=None,
        created_at=old_iso,
        last_retrieved_at=None,
    )
    store.insert_belief(unconfirmed_old)
    store.insert_belief(confirmed_old)

    hits = retrieve_v2(
        store,
        "nebula_drift threshold rule",
        now_ts=now_ts,
        posterior_weight=0.5,
        posterior_decay_half_life_days=30.0,
        use_entity_index=False,
        use_bfs=False,
        use_bm25f=False,
        use_entity_persist_demote=False,
        use_origin_tiebreak=False,
        use_intentional_clustering=False,
        use_temporal_spine=False,
    )
    assert [b.id for b in hits.beliefs] == ["zzzz_confirmed", "aaaa_unconfirmed"]
    store.close()


def test_locked_belief_never_decays_in_l1_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LOCK_USER beliefs are strictly exempt from read-time posterior decay."""
    from aelfrice.retrieval import _L1RerankConfig, _effective_posterior_ab

    monkeypatch.delenv(ENV_POSTERIOR_DECAY_HALF_LIFE_DAYS, raising=False)

    now_dt = datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc)
    old_iso = (now_dt - timedelta(days=365)).isoformat()
    locked_b = Belief(
        id="lock_1",
        content="never mutate prod directly",
        content_hash="h_lock",
        alpha=9.0,
        beta=0.5,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_USER,
        locked_at=old_iso,
        created_at=old_iso,
        last_retrieved_at=None,
    )
    cfg = _L1RerankConfig(
        l1_limit=10,
        posterior_weight=0.5,
        eigenbasis_cache=None,
        heat_active=False,
        gamma_temperature=None,
        zeta_params=None,
        use_entity_persist_demote=False,
        use_origin_tiebreak=False,
        use_supersession_demote=False,
        supersession_treatment="demote",
        supersession_factor=0.5,
        utterance_prior_weight=0.0,
        up_penalty_fn=None,
        hash_n_literals=frozenset(),
        use_dirichlet_ql=False,
        posterior_decay_half_life_days=30.0,
        now_ts=int(now_dt.timestamp()),
    )
    assert _effective_posterior_ab(locked_b, cfg) == (9.0, 0.5)
    # Sanity check: retrieve() accepts posterior_decay_half_life_days kwarg
    store = MemoryStore(":memory:")
    store.insert_belief(locked_b)
    res = retrieve(store, "mutate prod", posterior_decay_half_life_days=30.0)
    assert any(b.id == "lock_1" for b in res)
    store.close()


def test_fresh_earned_feedback_refreshes_decay_anchor_on_old_belief(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fresh earned feedback on a 180d-old belief refreshes its decay anchor,
    while passive hook exposure does not."""
    monkeypatch.delenv(ENV_POSTERIOR_DECAY_HALF_LIFE_DAYS, raising=False)
    store = MemoryStore(":memory:")
    now_dt = datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc)
    now_ts = int(now_dt.timestamp())
    old_iso = (now_dt - timedelta(days=180)).isoformat()
    recent_iso = (now_dt - timedelta(hours=1)).isoformat()

    old_passive = Belief(
        id="aaaa_old_passive",
        content="pulsar_timing offset calibration one",
        content_hash="h_op",
        alpha=3.0,
        beta=1.0,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_NONE,
        locked_at=None,
        created_at=old_iso,
        last_retrieved_at=None,
    )
    old_earned = Belief(
        id="zzzz_old_earned",
        content="pulsar_timing offset calibration two",
        content_hash="h_oe",
        alpha=2.0,
        beta=1.0,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_NONE,
        locked_at=None,
        created_at=old_iso,
        last_retrieved_at=None,
    )
    store.insert_belief(old_passive)
    store.insert_belief(old_earned)

    # Passive exposure audit row on old_passive must NOT refresh decay anchor.
    apply_feedback(
        store,
        "aaaa_old_passive",
        valence=0.1,
        source="hook",
        now=recent_iso,
        propagate=False,
        update_posterior=False,
    )
    # Real positive feedback (non-confirm source that does not touch last_confirmed_at)
    # moves (2.0, 1.0) -> (3.0, 1.0) and refreshes the feedback_history decay anchor.
    apply_feedback(
        store,
        "zzzz_old_earned",
        valence=1.0,
        source="cli_feedback",
        now=recent_iso,
        propagate=False,
    )
    # A newer passive hook row after earned feedback must not hide the earned timestamp.
    newer_iso = (now_dt - timedelta(minutes=5)).isoformat()
    apply_feedback(
        store,
        "zzzz_old_earned",
        valence=0.1,
        source="hook",
        now=newer_iso,
        propagate=False,
        update_posterior=False,
    )
    # Verify both beliefs have identical stored posteriors and NULL last_confirmed_at.
    reloaded_p = store.get_belief("aaaa_old_passive")
    reloaded_e = store.get_belief("zzzz_old_earned")
    assert reloaded_p is not None and reloaded_e is not None
    assert (reloaded_p.alpha, reloaded_p.beta) == (3.0, 1.0)
    assert (reloaded_e.alpha, reloaded_e.beta) == (3.0, 1.0)
    assert reloaded_e.last_confirmed_at is None
    fb_map = store.latest_feedback_timestamps(["aaaa_old_passive", "zzzz_old_earned"])
    assert "aaaa_old_passive" not in fb_map
    assert "zzzz_old_earned" in fb_map

    hits = retrieve_v2(
        store,
        "pulsar_timing offset calibration",
        now_ts=now_ts,
        posterior_weight=0.5,
        posterior_decay_half_life_days=30.0,
        use_entity_index=False,
        use_bfs=False,
        use_bm25f=False,
        use_entity_persist_demote=False,
        use_origin_tiebreak=False,
        use_intentional_clustering=False,
        use_temporal_spine=False,
    )
    assert [b.id for b in hits.beliefs] == ["zzzz_old_earned", "aaaa_old_passive"]
    store.close()


def test_latest_feedback_timestamps_offset_malformed_and_session_fade() -> None:
    """UTC instant comparison beats lexicographic MAX; malformed/session_fade rows ignored."""
    store = MemoryStore(":memory:")
    b = Belief(
        id="b_tz",
        content="offset timestamp test belief",
        content_hash="h_tz",
        alpha=3.0,
        beta=1.0,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_NONE,
        locked_at=None,
        created_at="2025-01-01T00:00:00+00:00",
        last_retrieved_at=None,
    )
    store.insert_belief(b)
    # Earlier instant that sorts lexicographically AFTER the later UTC instant:
    # 2026-01-02T00:30:00+02:00 == 2026-01-01T22:30:00Z (< 2026-01-01T23:00:00Z).
    apply_feedback(store, "b_tz", 1.0, "cli_feedback", now="2026-01-02T00:30:00+02:00", propagate=False)
    apply_feedback(store, "b_tz", 1.0, "cli_feedback", now="2026-01-01T23:00:00Z", propagate=False)
    # Malformed string and out-of-range offset (OverflowError in astimezone) must not shadow valid rows.
    store._conn.execute(
        "INSERT INTO feedback_history (belief_id, valence, source, created_at) VALUES (?, ?, ?, ?)",
        ("b_tz", 1.0, "cli_feedback", "9999-not-a-timestamp"),
    )
    store._conn.execute(
        "INSERT INTO feedback_history (belief_id, valence, source, created_at) VALUES (?, ?, ?, ?)",
        ("b_tz", 1.0, "cli_feedback", "9999-12-31T23:59:59-05:00"),
    )
    # session_fade:* must be excluded, while sessionXfade:manual must NOT be excluded.
    apply_feedback(store, "b_tz", -0.1, "session_fade:abc", now="2026-06-01T00:00:00Z", propagate=False)
    got = store.latest_feedback_timestamps(["b_tz"])
    assert got["b_tz"] == "2026-01-01T23:00:00+00:00"

    apply_feedback(store, "b_tz", 1.0, "sessionXfade:manual", now="2026-03-01T00:00:00Z", propagate=False)
    got2 = store.latest_feedback_timestamps(["b_tz"])
    assert got2["b_tz"] == "2026-03-01T00:00:00+00:00"
    store.close()


def test_passive_last_retrieved_at_does_not_reset_decay_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Passive retrieval exposure (last_retrieved_at) must NOT reset the decay anchor."""
    monkeypatch.delenv(ENV_POSTERIOR_DECAY_HALF_LIFE_DAYS, raising=False)
    store = MemoryStore(":memory:")
    now_dt = datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc)
    now_ts = int(now_dt.timestamp())
    old_iso = (now_dt - timedelta(days=120)).isoformat()
    recent_iso = (now_dt - timedelta(hours=1)).isoformat()

    exposed_only = Belief(
        id="aaaa_exposed_only",
        content="solaris_wave phase lock alpha",
        content_hash="h_exp",
        alpha=3.0,
        beta=1.0,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_NONE,
        locked_at=None,
        created_at=old_iso,
        last_retrieved_at=recent_iso,
    )
    fresh = Belief(
        id="zzzz_fresh_wave",
        content="solaris_wave phase lock beta",
        content_hash="h_frw",
        alpha=3.0,
        beta=1.0,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_NONE,
        locked_at=None,
        created_at=recent_iso,
        last_retrieved_at=None,
    )
    store.insert_belief(exposed_only)
    store.insert_belief(fresh)

    hits = retrieve_v2(
        store,
        "solaris_wave phase lock",
        now_ts=now_ts,
        posterior_weight=0.5,
        posterior_decay_half_life_days=30.0,
        use_entity_index=False,
        use_bfs=False,
        use_bm25f=False,
        use_entity_persist_demote=False,
        use_origin_tiebreak=False,
        use_intentional_clustering=False,
        use_temporal_spine=False,
    )
    assert [b.id for b in hits.beliefs] == ["zzzz_fresh_wave", "aaaa_exposed_only"]
    store.close()


def test_default_bm25f_dirichlet_ql_paths_apply_and_disable_decay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unlocked ranking through default BM25F + Dirichlet QL via retrieve_with_tiers() and retrieve()."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(ENV_POSTERIOR_DECAY_HALF_LIFE_DAYS, raising=False)
    store = MemoryStore(":memory:")
    now_dt = datetime.now(timezone.utc)
    now_ts = int(now_dt.timestamp())
    old_iso = (now_dt - timedelta(days=120)).isoformat()
    fresh_iso = (now_dt - timedelta(hours=1)).isoformat()

    stale_b = Belief(
        id="aaaa_bm25f_stale",
        content="magnetar_spin harmonic resonance alpha",
        content_hash="h_bm_s",
        alpha=3.0,
        beta=1.0,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_NONE,
        locked_at=None,
        created_at=old_iso,
        last_retrieved_at=None,
    )
    fresh_b = Belief(
        id="zzzz_bm25f_fresh",
        content="magnetar_spin harmonic resonance beta",
        content_hash="h_bm_f",
        alpha=3.0,
        beta=1.0,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_NONE,
        locked_at=None,
        created_at=fresh_iso,
        last_retrieved_at=None,
    )
    store.insert_belief(stale_b)
    store.insert_belief(fresh_b)

    # retrieve_with_tiers with default BM25F + Dirichlet QL on and 30d decay enabled
    merged, _, _, l1_ids, _ = retrieve_with_tiers(
        store,
        "magnetar_spin harmonic resonance",
        now_ts=now_ts,
        posterior_decay_half_life_days=30.0,
        entity_index_enabled=False,
        bfs_enabled=False,
        use_bm25f_anchors=True,
        use_dirichlet_ql_rerank=True,
        use_entity_persist_demote=False,
        use_origin_tiebreak=False,
        use_intentional_clustering=False,
        temporal_spine_enabled=False,
    )
    assert l1_ids == ["zzzz_bm25f_fresh", "aaaa_bm25f_stale"]
    assert [b.id for b in merged] == ["zzzz_bm25f_fresh", "aaaa_bm25f_stale"]

    # Default (0.0) restores lexicographic tie-break on the same path.
    _, _, _, l1_no_decay, _ = retrieve_with_tiers(
        store,
        "magnetar_spin harmonic resonance",
        now_ts=now_ts,
        entity_index_enabled=False,
        bfs_enabled=False,
        use_bm25f_anchors=True,
        use_dirichlet_ql_rerank=True,
        use_entity_persist_demote=False,
        use_origin_tiebreak=False,
        use_intentional_clustering=False,
        temporal_spine_enabled=False,
    )
    assert l1_no_decay == ["aaaa_bm25f_stale", "zzzz_bm25f_fresh"]

    # Top-level retrieve() honors env/kwarg opt-in and defaults off cleanly.
    top_hits = retrieve(
        store,
        "magnetar_spin harmonic resonance",
        entity_index_enabled=False,
        bfs_enabled=False,
        posterior_decay_half_life_days=30.0,
    )
    assert [b.id for b in top_hits] == ["zzzz_bm25f_fresh", "aaaa_bm25f_stale"]
    top_no_decay = retrieve(
        store,
        "magnetar_spin harmonic resonance",
        entity_index_enabled=False,
        bfs_enabled=False,
    )
    assert [b.id for b in top_no_decay] == ["aaaa_bm25f_stale", "zzzz_bm25f_fresh"]
    store.close()
