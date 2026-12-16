"""Unit and integration tests for #1933 T0 Dirichlet QL rerank (mu=25, log1p)."""
from __future__ import annotations

import io
import json
import math
import os
import statistics
import time
from pathlib import Path

import numpy as np
import pytest

from aelfrice import hook
from aelfrice.bm25 import (
    _SERIALIZE_MAGIC,
    _SERIALIZE_VERSION,
    BM25Index,
    BM25IndexCache,
    CollectionTermStats,
    sidecar_path_for,
)
from aelfrice.models import BELIEF_FACTUAL, LOCK_NONE, Belief
from aelfrice.retrieval import (
    ENV_DIRICHLET_QL_RERANK,
    resolve_use_dirichlet_ql_rerank,
    retrieve_v2,
    retrieve_with_tiers,
)
from aelfrice.scoring import (
    DEFAULT_DIRICHLET_MU,
    dirichlet_ql_bayesian_score,
    dirichlet_ql_score,
    dirichlet_ql_term_score,
)
from aelfrice.store import MemoryStore


def _mk(
    bid: str,
    content: str,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> Belief:
    return Belief(
        id=bid,
        content=content,
        content_hash=f"h_{bid}",
        alpha=alpha,
        beta=beta,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_NONE,
        locked_at=None,
        created_at="2026-12-15T00:00:00Z",
        last_retrieved_at=None,
    )


def _seed_synth_distractor_store(
    store: MemoryStore,
    *,
    n_distractors: int = 1,
    n_background: int = 80,
    checkpoint_every: int = 5,
) -> tuple[str, list[str]]:
    """Seed a corpus replicating the #1933 Synth-2500 failure mode.

    The target belief is ~11 tokens and matches all 4 query terms once (tf=1).
    Each distractor is ~47 tokens and repeats three query terms 5x while
    omitting the fourth query term, while background docs average ~40 tokens.
    """
    target_id = "b_target_short"
    store.insert_belief(
        _mk(
            target_id,
            "quokka telemetry shard checkpoint pipeline uses wal journal compaction cleanly",
        )
    )

    distractor_ids: list[str] = []
    filler = " ".join(f"padword{k}" for k in range(32))
    for i in range(n_distractors):
        did = f"b_distractor_{i:03d}"
        distractor_ids.append(did)
        store.insert_belief(
            _mk(
                did,
                f"quokka quokka quokka quokka quokka "
                f"telemetry telemetry telemetry telemetry telemetry "
                f"shard shard shard shard shard {filler}",
            )
        )

    bg_pad = " ".join(f"bgterm{k}" for k in range(36))
    with store.transaction():
        for j in range(n_background):
            extra = "checkpoint" if j % checkpoint_every == 0 else f"other{j}"
            store.insert_belief(
                _mk(f"b_bg_{j:03d}", f"background record {j} {extra} {bg_pad}")
            )
    return target_id, distractor_ids


def test_short_multiterm_beats_verbose_tf_repeater_vs_bm25_and_mu1000() -> None:
    """T0 (mu=25, log1p) beats both BM25 and mu=1000 raw on TF-repeating distractors."""
    s = MemoryStore(":memory:")
    try:
        target_id, distractor_ids = _seed_synth_distractor_store(
            s, n_distractors=1, n_background=80,
        )
        distractor_id = distractor_ids[0]
        query = "quokka telemetry shard checkpoint"
        idx = BM25Index.build(s)

        # Raw BM25 ranks the TF-repeating distractor ahead of the short 4-term belief.
        bm25_order = [bid for bid, _ in idx.score(query, top_k=200)]
        assert bm25_order.index(distractor_id) < bm25_order.index(target_id)

        # mu=1000 with raw TF also lets repetition + mu*p(w|C) drown out missing terms.
        ql_mu1000_raw = idx.score_dirichlet_ql(
            query, [target_id, distractor_id], mu=1000.0, saturate_log1p=False,
        )
        assert ql_mu1000_raw[distractor_id] > ql_mu1000_raw[target_id]

        # T0 (mu=25.0, log1p) puts the short all-4-term belief cleanly ahead.
        ql_t0 = idx.score_dirichlet_ql(
            query,
            [target_id, distractor_id],
            mu=DEFAULT_DIRICHLET_MU,
            saturate_log1p=True,
        )
        assert ql_t0[target_id] > ql_t0[distractor_id]

        # Through retrieve_v2() with T0 off vs on (default).
        off_hits = [
            b.id
            for b in retrieve_v2(
                s,
                query,
                use_entity_index=False,
                use_dirichlet_ql_rerank=False,
                use_intentional_clustering=False,
            ).beliefs
        ]
        on_hits = [
            b.id
            for b in retrieve_v2(
                s,
                query,
                use_entity_index=False,
                use_intentional_clustering=False,
            ).beliefs
        ]
        assert off_hits.index(distractor_id) < off_hits.index(target_id)
        assert on_hits[0] == target_id
    finally:
        s.close()


def test_top_200_candidate_rerank_rescues_belief_outside_bm25_top_50() -> None:
    """BM25 top-200 expansion lets T0 surface a belief ranked >50 by raw BM25."""
    s = MemoryStore(":memory:")
    try:
        # 65 distractors outscore the short target on raw BM25, pushing it past rank 50.
        target_id, _ = _seed_synth_distractor_store(
            s, n_distractors=65, n_background=400, checkpoint_every=2,
        )
        query = "quokka telemetry shard checkpoint"

        off_hits = [
            b.id
            for b in retrieve_v2(
                s,
                query,
                l1_limit=10,
                use_entity_index=False,
                use_dirichlet_ql_rerank=False,
                use_intentional_clustering=False,
            ).beliefs
        ]
        assert target_id not in off_hits

        on_hits, _, _, l1_ids, _ = retrieve_with_tiers(
            s,
            query,
            l1_limit=10,
            entity_index_enabled=False,
            use_intentional_clustering=False,
        )
        assert l1_ids[0] == target_id
        assert on_hits[0].id == target_id
    finally:
        s.close()


def test_incremental_collection_counts_match_full_rebuild() -> None:
    """Incremental insert/update/retire on CollectionTermStats & BM25Index match rebuild."""
    s = MemoryStore(":memory:")
    try:
        initial = [
            ("b1", "alpha beta gamma delta"),
            ("b2", "beta gamma epsilon zeta"),
            ("b3", "uniqueonly alpha theta"),
            ("b4", "gamma delta iota kappa"),
        ]
        stats = CollectionTermStats()
        for bid, content in initial:
            s.insert_belief(_mk(bid, content))
            stats.add_doc(bid, content)

        # Insert new belief.
        s.insert_belief(_mk("b5", "alpha lambda mu nu"))
        stats.add_doc("b5", "alpha lambda mu nu")

        # Update existing belief.
        b2 = s.get_belief("b2")
        assert b2 is not None
        s.update_belief(
            Belief(
                id=b2.id,
                content="beta xi omicron",
                content_hash="h_b2_v2",
                alpha=b2.alpha,
                beta=b2.beta,
                type=b2.type,
                lock_level=b2.lock_level,
                locked_at=b2.locked_at,
                created_at=b2.created_at,
                last_retrieved_at=b2.last_retrieved_at,
            )
        )
        stats.update_doc("b2", "beta xi omicron")

        # Retire belief carrying a unique term ("uniqueonly", "theta").
        assert s.retire_belief_with_feedback("b3", source="test_retire")
        assert stats.retire_doc("b3") is True
        assert stats.retire_doc("missing") is False

        rebuilt_stats = CollectionTermStats.build(s)
        assert stats.cf == rebuilt_stats.cf
        assert stats.total_tokens == rebuilt_stats.total_tokens
        assert stats.vocab_size == rebuilt_stats.vocab_size
        assert stats.doc_tfs == rebuilt_stats.doc_tfs
        assert stats.doc_log1p_len == pytest.approx(rebuilt_stats.doc_log1p_len)

        # Also verify BM25Index.update_from matches BM25Index.build on QL stats.
        base_idx = BM25Index.build(s)
        # Mutate once more and compare incremental update_from vs full build.
        s.insert_belief(_mk("b6", "alpha gamma sigma tau"))
        s.retire_belief_with_feedback("b4", source="test_retire")
        stats.add_doc("b6", "alpha gamma sigma tau")
        stats.retire_doc("b4")

        inc_idx = BM25Index.update_from(base_idx, s)
        full_idx = BM25Index.build(s)
        assert inc_idx is not None
        assert inc_idx.total_tokens == full_idx.total_tokens
        assert inc_idx.vocab_size == full_idx.vocab_size
        assert np.array_equal(inc_idx.cf, full_idx.cf)
        assert np.allclose(inc_idx.dl_log1p, full_idx.dl_log1p)

        live_ids = ["b1", "b2", "b5", "b6"]
        q = "alpha beta gamma uniqueonly"
        ql_inc = inc_idx.score_dirichlet_ql(q, live_ids)
        ql_full = full_idx.score_dirichlet_ql(q, live_ids)
        ql_stats = stats.score_candidates(q, live_ids)
        for bid in live_ids:
            assert ql_inc[bid] == pytest.approx(ql_full[bid], rel=1e-12)
            assert ql_stats[bid] == pytest.approx(ql_full[bid], rel=1e-12)
    finally:
        s.close()


def test_sidecar_roundtrip_v7_reload_and_old_version_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """v7 sidecar persists QL stats, loads without rebuild, and rejects older versions."""
    db = tmp_path / "ql.db"
    s = MemoryStore(str(db))
    try:
        s.insert_belief(_mk("b1", "quokka telemetry shard checkpoint"))
        s.insert_belief(_mk("b2", "quokka quokka padding words alpha beta"))
        s.insert_belief(_mk("b3", "unrelated storage schema index"))
        built = BM25IndexCache(s).get()
        assert built.total_tokens > 0
        assert built.vocab_size == len(built.vocabulary)
        assert built.cf is not None and built.dl_log1p is not None
    finally:
        s.close()

    # Fresh process stand-in: must load sidecar without calling build().
    monkeypatch.setattr(
        BM25Index,
        "build",
        classmethod(lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unexpected build"))),
    )
    s2 = MemoryStore(str(db))
    try:
        loaded = BM25IndexCache(s2).get()
        assert loaded.total_tokens == built.total_tokens
        assert loaded.vocab_size == built.vocab_size
        assert np.array_equal(loaded.cf, built.cf)
        assert np.allclose(loaded.dl_log1p, built.dl_log1p)
        assert loaded.score_dirichlet_ql("quokka shard", ["b1", "b2"]) == pytest.approx(
            built.score_dirichlet_ql("quokka shard", ["b1", "b2"])
        )
    finally:
        s2.close()

    # Restore build() and forge an older serialize version to verify auto-rebuild.
    monkeypatch.undo()
    sidecar = sidecar_path_for(MemoryStore(str(db)))
    assert sidecar is not None
    raw = bytearray(sidecar.read_bytes())
    magic_off = raw.find(_SERIALIZE_MAGIC)
    assert magic_off >= 0
    ver_off = magic_off + len(_SERIALIZE_MAGIC)
    raw[ver_off:ver_off + 4] = np.uint32(_SERIALIZE_VERSION - 1).tobytes()
    sidecar.write_bytes(bytes(raw))

    s3 = MemoryStore(str(db))
    try:
        cache3 = BM25IndexCache(s3)
        assert cache3._load_sidecar() is None
        rebuilt = cache3.get()
        assert rebuilt.total_tokens == built.total_tokens
        assert rebuilt.vocab_size == built.vocab_size
    finally:
        s3.close()


def test_determinism_and_tie_breaking_by_belief_id() -> None:
    """Identical QL scores tie-break deterministically by belief_id ASC."""
    s = MemoryStore(":memory:")
    try:
        for bid in ("z_row", "m_row", "a_row"):
            s.insert_belief(_mk(bid, "deterministic tie break target"))
        hits = retrieve_v2(
            s,
            "deterministic tie",
            use_entity_index=False,
            use_intentional_clustering=False,
        ).beliefs
        assert [b.id for b in hits] == ["a_row", "m_row", "z_row"]
    finally:
        s.close()


def test_warm_rerank_uses_cached_row_lookup_and_avoids_rescan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Warm T0 rerank reuses cached row lookup and tokenizes only the query."""
    import aelfrice.bm25 as bm25_mod

    s = MemoryStore(":memory:")
    try:
        with s.transaction():
            for i in range(400):
                extra = "quokka shard" if i < 210 else f"topic{i % 40}"
                s.insert_belief(
                    _mk(f"b{i:04d}", f"telemetry pipeline {extra} worker node {i % 97}")
                )
        idx = BM25IndexCache(s).get()
        query = "quokka telemetry shard worker"
        cands = [bid for bid, _ in idx.score(query, top_k=200)]
        assert len(cands) == 200

        # First call populates _row_of_id_cache; second call must reuse it and
        # invoke tokenize_stemmed exactly once (for the query only).
        first_scores = idx.score_dirichlet_ql(query, cands)
        cached_map = idx._row_of_id_cache
        assert cached_map is not None and len(cached_map) == 400

        tok_calls = 0
        real_tok = bm25_mod.tokenize_stemmed

        def counting_tok(text: str) -> list[str]:
            nonlocal tok_calls
            tok_calls += 1
            return real_tok(text)

        monkeypatch.setattr(bm25_mod, "tokenize_stemmed", counting_tok)
        second_scores = idx.score_dirichlet_ql(query, cands)
        assert tok_calls == 1
        assert idx._row_of_id_cache is cached_map
        assert second_scores == first_scores
    finally:
        s.close()


def test_warm_rerank_latency_under_budget(request: pytest.FixtureRequest) -> None:
    """Warm T0 rerank over 200 candidates in a 2,500-belief store stays fast (--run-perf)."""
    if not bool(request.config.getoption("--run-perf", default=False)):
        pytest.skip("perf test gated on --run-perf")
    s = MemoryStore(":memory:")
    try:
        with s.transaction():
            for i in range(2500):
                extra = "quokka shard" if i < 250 else f"topic{i % 40}"
                s.insert_belief(
                    _mk(f"b{i:04d}", f"telemetry pipeline {extra} worker node {i % 97}")
                )
        cache = BM25IndexCache(s)
        idx = cache.get()
        query = "quokka telemetry shard worker"
        cands = [bid for bid, _ in idx.score(query, top_k=200)]
        assert len(cands) == 200

        # Warm up once then measure 25 rerank calls.
        idx.score_dirichlet_ql(query, cands)
        samples_ms: list[float] = []
        for _ in range(25):
            t0 = time.perf_counter()
            scores = idx.score_dirichlet_ql(query, cands)
            samples_ms.append((time.perf_counter() - t0) * 1000.0)
            assert len(scores) == 200
        assert statistics.median(samples_ms) < 25.0
    finally:
        s.close()


def test_user_prompt_submit_uses_t0_dirichlet_ql_rerank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end UserPromptSubmit surfaces the short multi-term belief over distractor."""
    db = tmp_path / "memory.db"
    s = MemoryStore(str(db))
    try:
        target_id, _ = _seed_synth_distractor_store(s, n_distractors=3, n_background=30)
    finally:
        s.close()

    for k in list(os.environ):
        if k.startswith(("AELFRICE_", "AELF_")):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AELFRICE_DOTDIR", str(tmp_path / ".aelfrice"))
    monkeypatch.setenv("AELFRICE_DB", str(db))
    monkeypatch.setenv("AELF_NO_UPDATE_CHECK", "1")
    monkeypatch.setenv("AELF_NO_SIDECAR_WARM", "1")
    monkeypatch.chdir(tmp_path)

    out = io.StringIO()
    rc = hook.user_prompt_submit(
        stdin=io.StringIO(
            json.dumps({
                "hook_event_name": "UserPromptSubmit",
                "session_id": "s-1933-t0",
                "cwd": str(tmp_path),
                "prompt": "how does the quokka telemetry shard checkpoint pipeline work",
            })
        ),
        stdout=out,
        stderr=io.StringIO(),
    )
    assert rc == 0
    rendered = out.getvalue()
    assert target_id in rendered
    assert rendered.index(target_id) < rendered.index("b_distractor_000")


def test_resolver_precedence_and_scoring_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resolver honors env > kwarg > TOML > True, and scoring helpers guard edges."""
    monkeypatch.delenv(ENV_DIRICHLET_QL_RERANK, raising=False)
    assert resolve_use_dirichlet_ql_rerank(start=tmp_path) is True

    (tmp_path / ".aelfrice.toml").write_text(
        "[retrieval]\nuse_dirichlet_ql_rerank = false\n", encoding="utf-8",
    )
    assert resolve_use_dirichlet_ql_rerank(start=tmp_path) is False
    assert resolve_use_dirichlet_ql_rerank(True, start=tmp_path) is True

    monkeypatch.setenv(ENV_DIRICHLET_QL_RERANK, "0")
    assert resolve_use_dirichlet_ql_rerank(True, start=tmp_path) is False
    monkeypatch.setenv(ENV_DIRICHLET_QL_RERANK, "1")
    assert resolve_use_dirichlet_ql_rerank(False, start=tmp_path) is True

    # Scoring edge cases: empty query, zero total_tokens, posterior weight 0 vs >0.
    assert dirichlet_ql_score({}, {"a": 1}, 1.0, {"a": 1}, 1, 1) == 0.0
    t = dirichlet_ql_term_score(1.0, math.log1p(1.0), 0, 0, 0, mu=25.0)
    assert math.isfinite(t)
    ql = -5.0
    assert dirichlet_ql_bayesian_score(ql, 1.0, 1.0, posterior_weight=0.0) == ql
    assert dirichlet_ql_bayesian_score(ql, 9.0, 1.0, posterior_weight=0.5) > (
        dirichlet_ql_bayesian_score(ql, 1.0, 9.0, posterior_weight=0.5)
    )
