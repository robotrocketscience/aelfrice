"""Tests for Core #5 Q4 restatement boost and f16 1-hop unit-capped sentiment spread."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

import pytest

from aelfrice.feedback import (
    ENV_RESTATEMENT_BOOST,
    PROPAGATION_SOURCE_PREFIX,
    RESTATEMENT_BOOST_VALENCE,
    RESTATEMENT_SOURCE_PREFIX,
    is_restatement_boost_enabled,
    maybe_boost_on_restatement,
)
from aelfrice.hook import (
    AUDIT_HOOK_USER_PROMPT_SUBMIT,
    _audit_path_for_db,  # pyright: ignore[reportPrivateUsage]
    apply_sentiment_feedback,
    user_prompt_submit,
)
from aelfrice.models import (
    BELIEF_FACTUAL,
    CORROBORATION_SOURCE_CLAUDE_MEMORY,
    CORROBORATION_SOURCE_CLI_REMEMBER,
    CORROBORATION_SOURCE_COMMIT_INGEST,
    CORROBORATION_SOURCE_FILESYSTEM_INGEST,
    CORROBORATION_SOURCE_MCP_REMEMBER,
    CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
    CORROBORATION_SOURCE_WONDER_INGEST,
    CORROBORATION_SPEAKER_ASSISTANT,
    CORROBORATION_SPEAKER_USER,
    EDGE_CITES,
    EDGE_CONTRADICTS,
    EDGE_DERIVED_FROM,
    EDGE_RELATES_TO,
    EDGE_RESOLVES,
    EDGE_SUPERSEDES,
    EDGE_SUPPORTS,
    EDGE_TEMPORAL_NEXT,
    EDGE_VALENCE,
    EDGE_WRITER_ONBOARD,
    LOCK_NONE,
    LOCK_USER,
    Belief,
    Edge,
)
from aelfrice.sentiment_feedback import (
    ENV_SENTIMENT,
    ENV_SENTIMENT_NEGATIVE,
    ENV_SENTIMENT_SPREAD,
    NEGATIVE,
    POSITIVE,
    SENTIMENT_INFERRED_SOURCE,
    SentimentSignal,
    apply_sentiment_to_pending,
    is_spread_enabled,
    sentiment_receivers,
)
from aelfrice.store import MemoryStore


def _mk_belief(
    bid: str,
    content: str = "Deploy target uses uv.",
    *,
    content_hash: str | None = None,
    alpha: float = 1.0,
    beta: float = 1.0,
    lock_level: str = LOCK_NONE,
    session_id: str | None = "sess-origin",
    created_at: str = "2026-12-01T00:00:00Z",
) -> Belief:
    return Belief(
        id=bid,
        content=content,
        content_hash=content_hash if content_hash is not None else f"hash-{bid}",
        alpha=alpha,
        beta=beta,
        type=BELIEF_FACTUAL,
        lock_level=lock_level,
        locked_at=created_at if lock_level == LOCK_USER else None,
        created_at=created_at,
        last_retrieved_at=None,
        session_id=session_id,
    )


def _clear_aelfrice_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in [k for k in os.environ if k.startswith("AELFRICE_")]:
        monkeypatch.delenv(key, raising=False)


# ---------------------------------------------------------------------------
# Core #5 Q4: once-per-new-session restatement boost
# ---------------------------------------------------------------------------


def test_restatement_flag_default_off_and_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_aelfrice_env(monkeypatch)
    monkeypatch.setenv("HOME", str(tmp_path))
    proj = tmp_path / "proj"
    proj.mkdir()

    assert is_restatement_boost_enabled(start=proj, env={}) is False

    (proj / ".aelfrice.toml").write_text(
        "[feedback]\nrestatement_boost = true\n", encoding="utf-8",
    )
    assert is_restatement_boost_enabled(start=proj, env={}) is True
    assert is_restatement_boost_enabled(
        start=proj, env={ENV_RESTATEMENT_BOOST: "0"},
    ) is False

    (proj / ".aelfrice.toml").write_text(
        "[feedback]\nrestatement_boost = false\n", encoding="utf-8",
    )
    assert is_restatement_boost_enabled(start=proj, env={}) is False
    assert is_restatement_boost_enabled(
        start=proj, env={ENV_RESTATEMENT_BOOST: "1"},
    ) is True


def test_restatement_default_off_is_noop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_aelfrice_env(monkeypatch)
    monkeypatch.setenv("HOME", str(tmp_path))
    proj = tmp_path / "proj"
    proj.mkdir()
    monkeypatch.chdir(proj)

    store = MemoryStore(str(tmp_path / "m.db"))
    try:
        orig = _mk_belief("b1", session_id="s1")
        store.insert_belief(orig)

        dup = _mk_belief("b2", content_hash=orig.content_hash, session_id="s2")
        actual_id, inserted = store.insert_or_corroborate(
            dup,
            source_type=CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
            session_id="s2",
            speaker=CORROBORATION_SPEAKER_USER,
            ts="2026-12-02T00:00:00Z",
        )
        assert actual_id == "b1" and inserted is False
        after = store.get_belief("b1")
        assert after is not None
        assert after.alpha == 1.0 and after.beta == 1.0
        assert store.list_feedback_events("b1") == []
    finally:
        store.close()


def test_restatement_boost_opt_in_via_toml_and_idempotent_across_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_aelfrice_env(monkeypatch)
    monkeypatch.setenv("HOME", str(tmp_path))
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / ".aelfrice.toml").write_text(
        "[feedback]\nrestatement_boost = true\n", encoding="utf-8",
    )
    monkeypatch.chdir(proj)

    store = MemoryStore(str(tmp_path / "m.db"))
    try:
        orig = _mk_belief("b1", session_id="s1")
        store.insert_belief(orig)

        # Originating session: no boost.
        store.insert_or_corroborate(
            _mk_belief("b_same", content_hash=orig.content_hash, session_id="s1"),
            source_type=CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
            session_id="s1",
            speaker=CORROBORATION_SPEAKER_USER,
            ts="2026-12-01T01:00:00Z",
        )
        b = store.get_belief("b1")
        assert b is not None and b.alpha == 1.0

        # New session s2 (first time): boosts +0.5.
        ts_s2 = "2026-12-02T00:00:00Z"
        store.insert_or_corroborate(
            _mk_belief("b_s2a", content_hash=orig.content_hash, session_id="s2"),
            source_type=CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
            session_id="s2",
            speaker=CORROBORATION_SPEAKER_USER,
            ts=ts_s2,
        )
        b = store.get_belief("b1")
        assert b is not None
        assert b.alpha == pytest.approx(1.0 + RESTATEMENT_BOOST_VALENCE)
        assert b.beta == 1.0

        # Second restatement in the SAME session s2: idempotent (no second boost).
        store.insert_or_corroborate(
            _mk_belief("b_s2b", content_hash=orig.content_hash, session_id="s2"),
            source_type=CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
            session_id="s2",
            speaker=CORROBORATION_SPEAKER_USER,
            ts="2026-12-02T02:00:00Z",
        )
        b = store.get_belief("b1")
        assert b is not None
        assert b.alpha == pytest.approx(1.0 + RESTATEMENT_BOOST_VALENCE)

        # Third distinct session s3: boosts +0.5 once more.
        ts_s3 = "2026-12-03T05:00:00Z"
        store.insert_or_corroborate(
            _mk_belief("b_s3", content_hash=orig.content_hash, session_id="s3"),
            source_type=CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
            session_id="s3",
            speaker=CORROBORATION_SPEAKER_USER,
            ts=ts_s3,
        )
        b = store.get_belief("b1")
        assert b is not None
        assert b.alpha == pytest.approx(1.0 + 2 * RESTATEMENT_BOOST_VALENCE)

        # Counts as earned feedback in posterior_feedback_counts,
        # latest_feedback_timestamps, and has_confidence_moved.
        assert store.posterior_feedback_counts().get("b1") == 2
        latest = store.latest_feedback_timestamps(["b1"])
        assert "b1" in latest
        assert latest["b1"].startswith("2026-12-03T05:00:00")
        assert store.has_confidence_moved() is True
        sources = {ev.source for ev in store.list_feedback_events("b1")}
        assert sources == {
            f"{RESTATEMENT_SOURCE_PREFIX}s2",
            f"{RESTATEMENT_SOURCE_PREFIX}s3",
        }
    finally:
        store.close()


def test_restatement_boost_explicit_user_and_empty_origin_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_aelfrice_env(monkeypatch)
    monkeypatch.setenv(ENV_RESTATEMENT_BOOST, "1")

    store = MemoryStore(str(tmp_path / "m.db"))
    try:
        # Origin session is None -> a non-empty session boosts once per session.
        orig = _mk_belief("b1", session_id=None)
        store.insert_belief(orig)

        store.insert_or_corroborate(
            _mk_belief("b_cli", content_hash=orig.content_hash, session_id="s10"),
            source_type=CORROBORATION_SOURCE_CLI_REMEMBER,
            session_id="s10",
            ts="2026-12-04T00:00:00Z",
        )
        b = store.get_belief("b1")
        assert b is not None and b.alpha == pytest.approx(1.5)

        # MCP remember in another session also qualifies.
        store.insert_or_corroborate(
            _mk_belief("b_mcp", content_hash=orig.content_hash, session_id="s11"),
            source_type=CORROBORATION_SOURCE_MCP_REMEMBER,
            session_id="s11",
            ts="2026-12-05T00:00:00Z",
        )
        b = store.get_belief("b1")
        assert b is not None and b.alpha == pytest.approx(2.0)

        # Missing session_id never boosts.
        store.insert_or_corroborate(
            _mk_belief("b_nosess", content_hash=orig.content_hash, session_id=None),
            source_type=CORROBORATION_SOURCE_CLI_REMEMBER,
            session_id=None,
        )
        b = store.get_belief("b1")
        assert b is not None and b.alpha == pytest.approx(2.0)
    finally:
        store.close()


@pytest.mark.parametrize(
    ("source_type", "speaker"),
    [
        (CORROBORATION_SOURCE_TRANSCRIPT_INGEST, CORROBORATION_SPEAKER_ASSISTANT),
        (CORROBORATION_SOURCE_TRANSCRIPT_INGEST, None),
        (CORROBORATION_SOURCE_COMMIT_INGEST, None),
        (CORROBORATION_SOURCE_FILESYSTEM_INGEST, None),
        (CORROBORATION_SOURCE_WONDER_INGEST, None),
        (CORROBORATION_SOURCE_CLAUDE_MEMORY, None),
    ],
)
def test_restatement_never_boosts_non_user_sources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source_type: str,
    speaker: str | None,
) -> None:
    _clear_aelfrice_env(monkeypatch)
    monkeypatch.setenv(ENV_RESTATEMENT_BOOST, "1")

    store = MemoryStore(str(tmp_path / "m.db"))
    try:
        orig = _mk_belief("b1", session_id="s1")
        store.insert_belief(orig)

        store.insert_or_corroborate(
            _mk_belief("b2", content_hash=orig.content_hash, session_id="s2"),
            source_type=source_type,
            session_id="s2",
            speaker=speaker,
            ts="2026-12-02T00:00:00Z",
        )
        b = store.get_belief("b1")
        assert b is not None and b.alpha == 1.0 and b.beta == 1.0
        assert store.list_feedback_events("b1") == []
    finally:
        store.close()


def test_restatement_skips_locked_and_revived_beliefs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_aelfrice_env(monkeypatch)
    monkeypatch.setenv(ENV_RESTATEMENT_BOOST, "1")

    store = MemoryStore(str(tmp_path / "m.db"))
    try:
        locked = _mk_belief("b_lock", lock_level=LOCK_USER, session_id="s1")
        store.insert_belief(locked)
        store.insert_or_corroborate(
            _mk_belief("b_lock2", content_hash=locked.content_hash, session_id="s2"),
            source_type=CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
            session_id="s2",
            speaker=CORROBORATION_SPEAKER_USER,
        )
        after_lock = store.get_belief("b_lock")
        assert after_lock is not None and after_lock.alpha == 1.0
        assert store.list_feedback_events("b_lock") == []

        # Retired belief revived by explicit user command in s2: no double-credit.
        retired = _mk_belief("b_ret", content="Use ruff for lint.", session_id="s1")
        store.insert_belief(retired)
        store.soft_delete_belief("b_ret")
        store.insert_or_corroborate(
            _mk_belief("b_ret2", content="Use ruff for lint.", content_hash=retired.content_hash, session_id="s2"),
            source_type=CORROBORATION_SOURCE_CLI_REMEMBER,
            session_id="s2",
            ts="2026-12-02T00:00:00Z",
        )
        after_revive = store.get_belief("b_ret")
        assert after_revive is not None and after_revive.valid_to is None
        assert after_revive.alpha == 1.0
        assert not store.has_feedback_with_source("b_ret", f"{RESTATEMENT_SOURCE_PREFIX}s2")

        # Direct call on a retired belief object returns None.
        retired_obj = _mk_belief("b_ret3", session_id="s1")
        retired_obj.valid_to = "2026-12-01T12:00:00Z"
        assert (
            maybe_boost_on_restatement(
                store,
                retired_obj,
                source_type=CORROBORATION_SOURCE_CLI_REMEMBER,
                session_id="s3",
                speaker=None,
                env={ENV_RESTATEMENT_BOOST: "1"},
            )
            is None
        )
    finally:
        store.close()


def test_restatement_existing_by_id_branch_boosts_active_belief(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_aelfrice_env(monkeypatch)
    monkeypatch.setenv(ENV_RESTATEMENT_BOOST, "1")

    store = MemoryStore(str(tmp_path / "m.db"))
    try:
        orig = _mk_belief("b_same_id", content_hash="h_orig", session_id="s1")
        store.insert_belief(orig)

        # Collides on id with a different content_hash -> existing_by_id branch.
        store.insert_or_corroborate(
            _mk_belief("b_same_id", content_hash="h_other", session_id="s2"),
            source_type=CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
            session_id="s2",
            speaker=CORROBORATION_SPEAKER_USER,
            ts="2026-12-02T00:00:00Z",
        )
        b = store.get_belief("b_same_id")
        assert b is not None and b.alpha == pytest.approx(1.5)
    finally:
        store.close()


# ---------------------------------------------------------------------------
# f16: 1-hop unit-capped sentiment spread
# ---------------------------------------------------------------------------


def _praise(valence: float = 1.0) -> SentimentSignal:
    return SentimentSignal(
        sentiment=POSITIVE,
        valence=valence,
        confidence=0.6 if valence == 1.0 else 0.9,
        pattern="great" if valence == 1.0 else "perfect",
        matched_text="great" if valence == 1.0 else "perfect",
    )


def _complaint(valence: float = -1.0) -> SentimentSignal:
    return SentimentSignal(
        sentiment=NEGATIVE,
        valence=valence,
        confidence=0.6 if valence == -1.0 else 0.9,
        pattern="nope" if valence == -1.0 else "wrong",
        matched_text="nope" if valence == -1.0 else "wrong",
    )


def test_spread_flag_default_off_and_precedence() -> None:
    assert is_spread_enabled(None, env={}) is False
    assert is_spread_enabled({}, env={}) is False
    assert is_spread_enabled({"feedback": {"sentiment_spread": True}}, env={}) is True
    assert (
        is_spread_enabled(
            {"feedback": {"sentiment_spread": True}},
            env={ENV_SENTIMENT_SPREAD: "0"},
        )
        is False
    )
    assert (
        is_spread_enabled(
            {"feedback": {"sentiment_spread": False}},
            env={ENV_SENTIMENT_SPREAD: "1"},
        )
        is True
    )


def test_spread_false_is_byte_identical_no_neighbor_updates(tmp_path: Path) -> None:
    store = MemoryStore(str(tmp_path / "m.db"))
    try:
        store.insert_belief(_mk_belief("A", alpha=2.0, beta=1.0))
        store.insert_belief(_mk_belief("N1", alpha=1.0, beta=1.0))
        store.insert_edge(Edge(src="A", dst="N1", type=EDGE_SUPPORTS, weight=1.0))

        results = apply_sentiment_to_pending(store, _praise(1.0), ["A"], spread=False)
        assert [r.belief_id for r in results] == ["A"]
        assert results[0].valence == pytest.approx(1.0)
        n1 = store.get_belief("N1")
        assert n1 is not None and n1.alpha == 1.0 and n1.beta == 1.0
    finally:
        store.close()


def test_spread_reaches_1_hop_only_and_skips_onboard_edges(tmp_path: Path) -> None:
    store = MemoryStore(str(tmp_path / "m.db"))
    try:
        # A (conf 0.5) -> N1 (SUPPORTS, normal) -> N2 (SUPPORTS, 2-hop)
        # A -> N_onboard (SUPPORTS, writer='onboard')
        store.insert_belief(_mk_belief("A", alpha=1.0, beta=1.0))
        store.insert_belief(_mk_belief("N1", alpha=1.0, beta=1.0))
        store.insert_belief(_mk_belief("N2", alpha=1.0, beta=1.0))
        store.insert_belief(_mk_belief("N_onboard", alpha=1.0, beta=1.0))
        store.insert_edge(Edge(src="A", dst="N1", type=EDGE_SUPPORTS, weight=1.0))
        store.insert_edge(Edge(src="N1", dst="N2", type=EDGE_SUPPORTS, weight=1.0))
        store.insert_edge(
            Edge(
                src="A",
                dst="N_onboard",
                type=EDGE_SUPPORTS,
                weight=1.0,
                writer=EDGE_WRITER_ONBOARD,
            )
        )

        results = apply_sentiment_to_pending(store, _praise(1.0), ["A"], spread=True)
        by_id = {r.belief_id: r for r in results}
        assert set(by_id) == {"A", "N1"}
        assert by_id["A"].source == SENTIMENT_INFERRED_SOURCE
        assert by_id["N1"].source == f"{PROPAGATION_SOURCE_PREFIX}{SENTIMENT_INFERRED_SOURCE}"

        # w(N1) = 1.0 * 0.5 = 0.5; total_weight = 1 + 0.5 = 1.5
        assert by_id["A"].valence == pytest.approx(1.0 / 1.5)
        assert by_id["N1"].valence == pytest.approx(0.5 / 1.5)
        assert sum(abs(r.valence) for r in results if r.posterior_applied) == pytest.approx(1.0)

        # 2-hop N2 and onboard-linked N_onboard untouched.
        n2 = store.get_belief("N2")
        n_onb = store.get_belief("N_onboard")
        assert n2 is not None and (n2.alpha, n2.beta) == (1.0, 1.0)
        assert n_onb is not None and (n_onb.alpha, n_onb.beta) == (1.0, 1.0)
    finally:
        store.close()


@pytest.mark.parametrize(
    "edge_type",
    [
        EDGE_SUPPORTS,
        EDGE_DERIVED_FROM,
        EDGE_CITES,
        EDGE_TEMPORAL_NEXT,
        EDGE_RELATES_TO,
        EDGE_CONTRADICTS,
    ],
)
def test_spread_all_valence_edge_types_and_contradicts_sign_flip(
    tmp_path: Path, edge_type: str,
) -> None:
    store = MemoryStore(str(tmp_path / "m.db"))
    try:
        # Broker confidence = 3 / (3 + 1) = 0.75 so even TEMPORAL_NEXT (0.2*0.75=0.15 >= 0.05) passes.
        store.insert_belief(_mk_belief("A", alpha=3.0, beta=1.0))
        store.insert_belief(_mk_belief("N", alpha=1.0, beta=1.0))
        store.insert_edge(Edge(src="A", dst="N", type=edge_type, weight=1.0))

        expected_w = EDGE_VALENCE[edge_type] * 0.75
        total_w = 1.0 + abs(expected_w)

        results = apply_sentiment_to_pending(store, _praise(1.0), ["A"], spread=True)
        by_id = {r.belief_id: r for r in results}
        assert set(by_id) == {"A", "N"}
        assert by_id["A"].valence == pytest.approx(1.0 / total_w)
        assert by_id["N"].valence == pytest.approx(expected_w / total_w)

        n_after = store.get_belief("N")
        assert n_after is not None
        if edge_type == EDGE_CONTRADICTS:
            # Praise on A demotes contradicted neighbor N (raises beta, not alpha).
            assert n_after.alpha == 1.0
            assert n_after.beta == pytest.approx(1.0 + abs(expected_w) / total_w)
        else:
            assert n_after.alpha == pytest.approx(1.0 + expected_w / total_w)
            assert n_after.beta == 1.0

        assert sum(abs(r.valence) for r in results if r.posterior_applied) == pytest.approx(1.0)
    finally:
        store.close()


def test_spread_skips_zero_weight_locked_retired_and_shown_neighbors_and_conserves_unit(
    tmp_path: Path,
) -> None:
    store = MemoryStore(str(tmp_path / "m.db"))
    try:
        # Shown pack: L0 (locked), U1 (unlocked, conf 0.8), U2 (unlocked, conf 0.5)
        store.insert_belief(_mk_belief("L0", lock_level=LOCK_USER, alpha=4.0, beta=1.0))
        store.insert_belief(_mk_belief("U1", alpha=4.0, beta=1.0))
        store.insert_belief(_mk_belief("U2", alpha=1.0, beta=1.0))

        # Neighbors:
        store.insert_belief(_mk_belief("N_ok1"))
        store.insert_belief(_mk_belief("N_ok2"))
        store.insert_belief(_mk_belief("N_shared"))
        store.insert_belief(_mk_belief("N_locked", lock_level=LOCK_USER))
        store.insert_belief(_mk_belief("N_retired"))
        store.soft_delete_belief("N_retired")
        store.insert_belief(_mk_belief("N_zero"))
        store.insert_belief(_mk_belief("N_from_locked"))

        # Edges from locked shown belief must NOT spread (L0 is not an unlocked receiver).
        store.insert_edge(Edge(src="L0", dst="N_from_locked", type=EDGE_SUPPORTS, weight=1.0))
        # Edge to another shown belief must NOT double-credit.
        store.insert_edge(Edge(src="U1", dst="U2", type=EDGE_SUPPORTS, weight=1.0))
        # Valid neighbors + locked/retired/zero-weight neighbors.
        store.insert_edge(Edge(src="U1", dst="N_ok1", type=EDGE_SUPPORTS, weight=1.0))      # w = 0.8
        store.insert_edge(Edge(src="U1", dst="N_locked", type=EDGE_SUPPORTS, weight=1.0))
        store.insert_edge(Edge(src="U1", dst="N_retired", type=EDGE_SUPPORTS, weight=1.0))
        store.insert_edge(Edge(src="U1", dst="N_zero", type=EDGE_SUPERSEDES, weight=1.0))
        store.insert_edge(Edge(src="U1", dst="N_zero", type=EDGE_RESOLVES, weight=1.0))
        store.insert_edge(Edge(src="U2", dst="N_ok2", type=EDGE_CONTRADICTS, weight=1.0))   # w = -0.25
        # Shared neighbor reached from both U1 (0.8*0.5=0.4) and U2 (0.5*1.0=0.5) -> U2 wins (0.5).
        store.insert_edge(Edge(src="U1", dst="N_shared", type=EDGE_DERIVED_FROM, weight=1.0))
        store.insert_edge(Edge(src="U2", dst="N_shared", type=EDGE_SUPPORTS, weight=1.0))

        sig = _praise(1.5)
        results = apply_sentiment_to_pending(store, sig, ["L0", "U1", "U2"], spread=True)
        by_id = {r.belief_id: r for r in results}

        assert set(by_id) == {"L0", "U1", "U2", "N_ok1", "N_ok2", "N_shared"}
        assert by_id["L0"].skipped_locked is True and by_id["L0"].posterior_applied is False

        # Exact 1-unit (abs(valence) == 1.5) conservation across all posterior moves!
        applied_abs = sum(abs(r.valence) for r in results if r.posterior_applied)
        moved_abs = sum(
            (r.new_alpha - r.prior_alpha) + (r.new_beta - r.prior_beta)
            for r in results
        )
        assert applied_abs == pytest.approx(abs(sig.valence))
        assert moved_abs == pytest.approx(abs(sig.valence))

        # Check N_shared accumulated U1 (0.8*0.5=0.4) + U2 (0.5*1.0=0.5) = 0.9.
        # total_weight = 2 (U1, U2) + 0.8 (N_ok1) + 0.25 (N_ok2) + 0.9 (N_shared) = 3.95
        assert by_id["N_shared"].valence == pytest.approx(1.5 * (0.9 / 3.95))

        # Untouched beliefs stayed at prior.
        for untouched in ("N_locked", "N_zero", "N_from_locked"):
            b = store.get_belief(untouched)
            assert b is not None and (b.alpha, b.beta) == (1.0, 1.0)
    finally:
        store.close()


def test_spread_all_locked_pack_credits_no_neighbors(tmp_path: Path) -> None:
    store = MemoryStore(str(tmp_path / "m.db"))
    try:
        store.insert_belief(_mk_belief("L1", lock_level=LOCK_USER))
        store.insert_belief(_mk_belief("N1"))
        store.insert_edge(Edge(src="L1", dst="N1", type=EDGE_SUPPORTS, weight=1.0))

        results = apply_sentiment_to_pending(store, _praise(1.0), ["L1"], spread=True)
        assert [r.belief_id for r in results] == ["L1"]
        assert results[0].skipped_locked is True
        n1 = store.get_belief("N1")
        assert n1 is not None and (n1.alpha, n1.beta) == (1.0, 1.0)
    finally:
        store.close()


def test_spread_negative_complaint_and_contradicts_inversion(tmp_path: Path) -> None:
    store = MemoryStore(str(tmp_path / "m.db"))
    try:
        store.insert_belief(_mk_belief("A", alpha=2.0, beta=2.0))  # conf 0.5
        store.insert_belief(_mk_belief("N_sup"))
        store.insert_belief(_mk_belief("N_con"))
        store.insert_edge(Edge(src="A", dst="N_sup", type=EDGE_SUPPORTS, weight=1.0))      # w = +0.5
        store.insert_edge(Edge(src="A", dst="N_con", type=EDGE_CONTRADICTS, weight=1.0))   # w = -0.25

        sig = _complaint(-1.5)
        results = apply_sentiment_to_pending(store, sig, ["A"], spread=True)
        by_id = {r.belief_id: r for r in results}

        # total_weight = 1.0 + 0.5 + 0.25 = 1.75
        assert by_id["A"].valence == pytest.approx(-1.5 / 1.75)
        assert by_id["N_sup"].valence == pytest.approx(-1.5 * (0.5 / 1.75))
        # Complaint on A flips sign across CONTRADICTS -> promotes N_con!
        assert by_id["N_con"].valence == pytest.approx(+1.5 * (0.25 / 1.75))

        n_sup = store.get_belief("N_sup")
        n_con = store.get_belief("N_con")
        assert n_sup is not None and n_sup.alpha == 1.0 and n_sup.beta > 1.0
        assert n_con is not None and n_con.alpha > 1.0 and n_con.beta == 1.0
        assert sum(abs(r.valence) for r in results if r.posterior_applied) == pytest.approx(1.5)
    finally:
        store.close()


def test_hook_user_prompt_submit_wires_sentiment_spread_from_toml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_aelfrice_env(monkeypatch)
    monkeypatch.setenv("HOME", str(tmp_path))
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / ".aelfrice.toml").write_text(
        "[feedback]\nsentiment_spread = true\nsentiment_negative = true\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(proj)

    db = tmp_path / "memory.db"
    monkeypatch.setenv("AELFRICE_DB", str(db))
    store = MemoryStore(str(db))
    try:
        store.insert_belief(_mk_belief("F1", content="Prefer uv for Python builds."))
        store.insert_belief(_mk_belief("N1", content="Lockfile is uv.lock."))
        store.insert_belief(_mk_belief("N2", content="Two hops away belief."))
        store.insert_edge(Edge(src="F1", dst="N1", type=EDGE_SUPPORTS, weight=1.0))
        store.insert_edge(Edge(src="N1", dst="N2", type=EDGE_SUPPORTS, weight=1.0))
    finally:
        store.close()

    audit_path = _audit_path_for_db(db)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(
        json.dumps(
            {
                "hook": AUDIT_HOOK_USER_PROMPT_SUBMIT,
                "session_id": "s-hook",
                "beliefs": [{"id": "F1"}],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    payload = json.dumps(
        {
            "session_id": "s-hook",
            "transcript_path": "/dev/null",
            "cwd": str(proj),
            "hook_event_name": "UserPromptSubmit",
            "prompt": "great, thanks",
        }
    )
    rc = user_prompt_submit(
        stdin=io.StringIO(payload),
        stdout=io.StringIO(),
        stderr=io.StringIO(),
    )
    assert rc == 0

    store = MemoryStore(str(db))
    try:
        f1 = store.get_belief("F1")
        n1 = store.get_belief("N1")
        n2 = store.get_belief("N2")
        assert f1 is not None and n1 is not None and n2 is not None
        # F1 conf=0.5, SUPPORTS=1.0 -> total_weight=1.5, valence=1.0
        assert f1.alpha == pytest.approx(1.0 + 1.0 / 1.5)
        assert n1.alpha == pytest.approx(1.0 + 0.5 / 1.5)
        assert n2.alpha == 1.0

        # Now test negative complaint spread via apply_sentiment_feedback on same session.
        # Reset audit prior turn to F1 so the next prompt attributes cleanly to F1.
        audit_path.write_text(
            json.dumps(
                {
                    "hook": AUDIT_HOOK_USER_PROMPT_SUBMIT,
                    "session_id": "s-neg",
                    "beliefs": [{"id": "F1"}],
                }
            )
            + "\n",
            encoding="utf-8",
        )
    finally:
        store.close()

    monkeypatch.setenv(ENV_SENTIMENT, "1")
    monkeypatch.setenv(ENV_SENTIMENT_NEGATIVE, "1")
    n_updated = apply_sentiment_feedback("no, that's wrong", "s-neg")
    assert n_updated == 2

    store = MemoryStore(str(db))
    try:
        f1 = store.get_belief("F1")
        n1 = store.get_belief("N1")
        n2 = store.get_belief("N2")
        assert f1 is not None and n1 is not None and n2 is not None
        assert f1.beta > 1.0
        assert n1.beta > 1.0
        assert n2.beta == 1.0
    finally:
        store.close()


@pytest.mark.parametrize("pos_edge_type", [EDGE_DERIVED_FROM, EDGE_CITES])
def test_spread_opposite_sign_edges_cancel_without_alphabetical_bias(
    tmp_path: Path, pos_edge_type: str,
) -> None:
    """DERIVED_FROM (+0.5) + CONTRADICTS (-0.5) and CITES (+0.5) + CONTRADICTS (-0.5)
    both sum to 0.0 and leave the neighbor untouched regardless of edge-type spelling."""
    store = MemoryStore(str(tmp_path / "m.db"))
    try:
        store.insert_belief(_mk_belief("A", alpha=3.0, beta=1.0))  # conf 0.75
        store.insert_belief(_mk_belief("N_cancel"))
        store.insert_belief(_mk_belief("N_asym"))
        store.insert_edge(Edge(src="A", dst="N_cancel", type=pos_edge_type, weight=1.0))
        store.insert_edge(Edge(src="A", dst="N_cancel", type=EDGE_CONTRADICTS, weight=1.0))
        # Asymmetric mixed signs: SUPPORTS (+1.0) + CONTRADICTS (-0.5) -> net +0.5 * 0.75 = +0.375.
        store.insert_edge(Edge(src="A", dst="N_asym", type=EDGE_SUPPORTS, weight=1.0))
        store.insert_edge(Edge(src="A", dst="N_asym", type=EDGE_CONTRADICTS, weight=1.0))

        results = apply_sentiment_to_pending(store, _praise(1.0), ["A"], spread=True)
        by_id = {r.belief_id: r for r in results}
        assert set(by_id) == {"A", "N_asym"}

        n_cancel = store.get_belief("N_cancel")
        assert n_cancel is not None and (n_cancel.alpha, n_cancel.beta) == (1.0, 1.0)

        net_asym = 0.5 * 0.75
        total_w = 1.0 + net_asym
        assert by_id["A"].valence == pytest.approx(1.0 / total_w)
        assert by_id["N_asym"].valence == pytest.approx(net_asym / total_w)
        assert sum(abs(r.valence) for r in results if r.posterior_applied) == pytest.approx(1.0)
    finally:
        store.close()


def test_spread_clamps_accumulated_neighbor_weight_to_unit(tmp_path: Path) -> None:
    """Multiple shown receivers supporting one neighbor clamp its net weight to 1.0."""
    store = MemoryStore(str(tmp_path / "m.db"))
    try:
        # Both receivers have conf 0.8 -> raw sum 1.6 clamps to 1.0.
        store.insert_belief(_mk_belief("U1", alpha=4.0, beta=1.0))
        store.insert_belief(_mk_belief("U2", alpha=4.0, beta=1.0))
        store.insert_belief(_mk_belief("N"))
        store.insert_edge(Edge(src="U1", dst="N", type=EDGE_SUPPORTS, weight=1.0))
        store.insert_edge(Edge(src="U2", dst="N", type=EDGE_SUPPORTS, weight=1.0))

        results = apply_sentiment_to_pending(store, _praise(1.0), ["U1", "U2"], spread=True)
        by_id = {r.belief_id: r for r in results}
        # total_weight = 2.0 + 1.0 (clamped) = 3.0; each direct and neighbor gets 1/3.
        assert by_id["U1"].valence == pytest.approx(1.0 / 3.0)
        assert by_id["U2"].valence == pytest.approx(1.0 / 3.0)
        assert by_id["N"].valence == pytest.approx(1.0 / 3.0)
        assert sum(abs(r.valence) for r in results if r.posterior_applied) == pytest.approx(1.0)
    finally:
        store.close()


def test_spread_deduplicates_pending_belief_ids(tmp_path: Path) -> None:
    store = MemoryStore(str(tmp_path / "m.db"))
    try:
        store.insert_belief(_mk_belief("A", alpha=1.0, beta=1.0))  # conf 0.5
        store.insert_belief(_mk_belief("N1"))
        store.insert_edge(Edge(src="A", dst="N1", type=EDGE_SUPPORTS, weight=1.0))

        results = apply_sentiment_to_pending(
            store, _praise(1.0), ["A", "A", "A"], spread=True,
        )
        assert [r.belief_id for r in results] == ["A", "N1"]
        assert sentiment_receivers(store, ["A", "A", "A"]) == ["A"]
        # w(N1) = 0.5, total_weight = 1.5
        assert results[0].valence == pytest.approx(1.0 / 1.5)
        assert results[1].valence == pytest.approx(0.5 / 1.5)
        assert sum(abs(r.valence) for r in results if r.posterior_applied) == pytest.approx(1.0)
        a_after = store.get_belief("A")
        assert a_after is not None and a_after.alpha == pytest.approx(1.0 + 1.0 / 1.5)
    finally:
        store.close()


def test_spread_is_atomic_rolls_back_direct_write_on_mid_loop_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If a neighbor write fails mid-loop, the enclosing write transaction rolls
    back the already-applied direct receiver update so zero partial evidence commits."""
    import aelfrice.sentiment_feedback as sf

    store = MemoryStore(str(tmp_path / "m.db"))
    try:
        store.insert_belief(_mk_belief("A", alpha=1.0, beta=1.0))
        store.insert_belief(_mk_belief("N1", alpha=1.0, beta=1.0))
        store.insert_edge(Edge(src="A", dst="N1", type=EDGE_SUPPORTS, weight=1.0))

        real_apply = sf.apply_feedback
        seen_in_txn: list[bool] = []

        def flaky_apply(*args: object, **kwargs: object) -> object:
            seen_in_txn.append(store.transaction_open)
            bid = kwargs.get("belief_id")
            if bid == "N1":
                raise RuntimeError("injected mid-loop write failure")
            return real_apply(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(sf, "apply_feedback", flaky_apply)
        with pytest.raises(RuntimeError, match="injected mid-loop write failure"):
            apply_sentiment_to_pending(store, _praise(1.0), ["A"], spread=True)

        assert seen_in_txn == [True, True]
        assert store.transaction_open is False
        a_after = store.get_belief("A")
        n1_after = store.get_belief("N1")
        assert a_after is not None and (a_after.alpha, a_after.beta) == (1.0, 1.0)
        assert n1_after is not None and (n1_after.alpha, n1_after.beta) == (1.0, 1.0)
        assert store.list_feedback_events("A") == []
        assert store.list_feedback_events("N1") == []
    finally:
        store.close()


def test_spread_skips_foreign_federated_neighbor_and_conserves_unit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aelfrice.federation import ForeignBeliefError

    store = MemoryStore(str(tmp_path / "m.db"))
    try:
        store.insert_belief(_mk_belief("A", alpha=1.0, beta=1.0))
        store.insert_belief(_mk_belief("N_local"))
        store.insert_belief(_mk_belief("N_foreign"))
        store.insert_edge(Edge(src="A", dst="N_local", type=EDGE_SUPPORTS, weight=1.0))
        store.insert_edge(Edge(src="A", dst="N_foreign", type=EDGE_SUPPORTS, weight=1.0))

        real_assert = store.assert_local_ownership

        def guard_foreign(belief_id: str) -> None:
            if belief_id == "N_foreign":
                raise ForeignBeliefError(belief_id=belief_id, owning_scope="peer-a")
            real_assert(belief_id)

        monkeypatch.setattr(store, "assert_local_ownership", guard_foreign)

        results = apply_sentiment_to_pending(store, _praise(1.0), ["A"], spread=True)
        by_id = {r.belief_id: r for r in results}
        assert set(by_id) == {"A", "N_local"}
        assert sum(abs(r.valence) for r in results if r.posterior_applied) == pytest.approx(1.0)

        n_foreign = store.get_belief("N_foreign")
        assert n_foreign is not None and (n_foreign.alpha, n_foreign.beta) == (1.0, 1.0)
        assert store.list_feedback_events("N_foreign") == []
    finally:
        store.close()


def test_restatement_boost_inside_outer_transaction_rollback_and_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Matches derivation_worker's outer transaction: rollback undoes the boost
    cleanly, and a subsequent retry commits exactly one +0.5 boost."""
    _clear_aelfrice_env(monkeypatch)
    monkeypatch.setenv(ENV_RESTATEMENT_BOOST, "1")

    store = MemoryStore(str(tmp_path / "m.db"))
    try:
        orig = _mk_belief("b1", session_id="s1")
        store.insert_belief(orig)

        # Outer transaction aborts after insert_or_corroborate -> everything rolls back.
        with (
            pytest.raises(RuntimeError, match="outer failure"),
            store.transaction(immediate=True),
        ):
            store.insert_or_corroborate(
                _mk_belief("b_retry1", content_hash=orig.content_hash, session_id="s2"),
                source_type=CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
                session_id="s2",
                speaker=CORROBORATION_SPEAKER_USER,
                ts="2026-12-02T00:00:00Z",
            )
            raise RuntimeError("outer failure")

        after_abort = store.get_belief("b1")
        assert after_abort is not None and after_abort.alpha == 1.0
        assert store.list_feedback_events("b1") == []

        # Retry inside an outer transaction commits cleanly with exactly one boost.
        with store.transaction(immediate=True):
            store.insert_or_corroborate(
                _mk_belief("b_retry2", content_hash=orig.content_hash, session_id="s2"),
                source_type=CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
                session_id="s2",
                speaker=CORROBORATION_SPEAKER_USER,
                ts="2026-12-02T00:01:00Z",
            )
            # Second call in same session inside same outer transaction is idempotent.
            store.insert_or_corroborate(
                _mk_belief("b_retry3", content_hash=orig.content_hash, session_id="s2"),
                source_type=CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
                session_id="s2",
                speaker=CORROBORATION_SPEAKER_USER,
                ts="2026-12-02T00:02:00Z",
            )

        after_commit = store.get_belief("b1")
        assert after_commit is not None
        assert after_commit.alpha == pytest.approx(1.0 + RESTATEMENT_BOOST_VALENCE)
        assert len(store.list_feedback_events("b1")) == 1
    finally:
        store.close()


def test_spread_respects_0_05_min_weight_cutoff(tmp_path: Path) -> None:
    """Neighbors with abs(net_weight) < 0.05 are dropped; >= 0.05 are kept."""
    store = MemoryStore(str(tmp_path / "m.db"))
    try:
        # B_low conf = 0.08 / (0.08 + 0.92) = 0.08 -> 0.08 * 0.5 = 0.04 < 0.05 (dropped)
        # B_ok  conf = 0.12 / (0.12 + 0.88) = 0.12 -> 0.12 * 0.5 = 0.06 >= 0.05 (kept)
        store.insert_belief(_mk_belief("B_low", alpha=0.08, beta=0.92))
        store.insert_belief(_mk_belief("B_ok", alpha=0.12, beta=0.88))
        store.insert_belief(_mk_belief("N_drop"))
        store.insert_belief(_mk_belief("N_keep"))
        store.insert_edge(Edge(src="B_low", dst="N_drop", type=EDGE_DERIVED_FROM, weight=1.0))
        store.insert_edge(Edge(src="B_ok", dst="N_keep", type=EDGE_DERIVED_FROM, weight=1.0))

        results = apply_sentiment_to_pending(store, _praise(1.0), ["B_low", "B_ok"], spread=True)
        by_id = {r.belief_id: r for r in results}
        assert set(by_id) == {"B_low", "B_ok", "N_keep"}

        n_drop = store.get_belief("N_drop")
        assert n_drop is not None and (n_drop.alpha, n_drop.beta) == (1.0, 1.0)
        # total_weight = 2.0 + 0.06 = 2.06
        assert by_id["N_keep"].valence == pytest.approx(0.06 / 2.06)
        assert sum(abs(r.valence) for r in results if r.posterior_applied) == pytest.approx(1.0)
    finally:
        store.close()
