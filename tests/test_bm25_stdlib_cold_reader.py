# pyright: reportPrivateUsage=false
"""Tests for v8 CSC BM25F sidecar and pure-stdlib `BM25ColdReader`."""
from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

from aelfrice.bm25 import (
    _SERIALIZE_MAGIC,
    _SERIALIZE_VERSION,
    _V8_FOOTER_MAGIC,
    _V8_FOOTER_STRUCT,
    SIDECAR_FRESH,
    BM25ColdReader,
    BM25Index,
    BM25IndexCache,
    last_sidecar_outcome,
    reset_sidecar_outcome,
    sidecar_path_for,
)
from aelfrice.models import BELIEF_FACTUAL, LOCK_NONE, LOCK_USER, Belief, Edge
from aelfrice.retrieval import _coverage_inputs, retrieve_with_tiers
from aelfrice.store import MemoryStore


def _mk(
    bid: str,
    content: str,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
    locked: bool = False,
) -> Belief:
    return Belief(
        id=bid,
        content=content,
        content_hash=f"h_{bid}",
        alpha=alpha,
        beta=beta,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_USER if locked else LOCK_NONE,
        locked_at="2026-08-01T00:00:00Z" if locked else None,
        created_at="2026-08-01T00:00:00Z",
        last_retrieved_at=None,
    )


def _resign_v8_crc(inner: bytearray) -> bytes:
    """Recompute the v8 footer CRC32 after an intentional mutation."""
    payload_end = len(inner) - _V8_FOOTER_STRUCT.size
    fields = list(_V8_FOOTER_STRUCT.unpack_from(inner, payload_end))
    fields[9] = zlib.crc32(memoryview(inner)[:payload_end]) & 0xFFFFFFFF
    _V8_FOOTER_STRUCT.pack_into(inner, payload_end, *fields)
    return bytes(inner)


def _assert_score_parity(
    idx: BM25Index,
    reader: BM25ColdReader,
    query: str,
    *,
    top_k: int = 50,
    tol: float = 1e-5,
) -> None:
    expected = idx.score(query, top_k=top_k)
    actual = reader.score(query, top_k=top_k)
    assert [bid for bid, _ in actual] == [bid for bid, _ in expected], (
        f"ranking mismatch for query={query!r}, top_k={top_k}"
    )
    for (bid_e, sc_e), (bid_a, sc_a) in zip(expected, actual, strict=True):
        assert bid_a == bid_e
        assert abs(sc_a - sc_e) < tol, (
            f"score mismatch for {bid_e} on {query!r}: {sc_a} vs {sc_e}"
        )


def _assert_ql_parity(
    idx: BM25Index,
    reader: BM25ColdReader,
    query: str,
    candidate_ids: list[str],
    *,
    mu: float = 250.0,
    saturate_log1p: bool = True,
    tol: float = 1e-5,
) -> None:
    expected = idx.score_dirichlet_ql(
        query, candidate_ids, mu=mu, saturate_log1p=saturate_log1p,
    )
    actual = reader.score_dirichlet_ql(
        query, candidate_ids, mu=mu, saturate_log1p=saturate_log1p,
    )
    assert set(actual.keys()) == set(expected.keys())
    for bid, sc_e in expected.items():
        assert abs(actual[bid] - sc_e) < tol, (
            f"QL score mismatch for {bid} on {query!r}: {actual[bid]} vs {sc_e}"
        )


def _seed_rich_store(store: MemoryStore) -> None:
    docs = [
        ("b01", "the quick brown fox jumps over the lazy dog"),
        ("b02", "sqlite stores beliefs durably with transactions"),
        ("b03", "the fox likes sqlite indexing and fast queries"),
        ("b04", "quokka telemetry pipeline shard checkpoint worker"),
        ("b05", "quokka quokka padding words telemetry alpha beta gamma"),
        ("b06", "deterministic tie break target content"),
        ("b07", "deterministic tie break target content"),
        ("b08", "deterministic tie break target content"),
        ("b09", "perceptron synapse activation gradient"),
        ("b10", "the is are was were how what where"),
    ]
    with store.transaction():
        for bid, content in docs:
            store.insert_belief(_mk(bid, content))
        store.insert_edge(
            Edge(
                src="b04",
                dst="b09",
                type="CITES",
                weight=1.0,
                anchor_text="neural networks fox telemetry",
            )
        )
        store.insert_edge(
            Edge(
                src="b02",
                dst="b09",
                type="SUPPORTS",
                weight=1.0,
                anchor_text="neural networks perceptron gradient",
            )
        )
        store.insert_edge(
            Edge(
                src="b01",
                dst="b03",
                type="CITES",
                weight=1.0,
                anchor_text="fox sqlite quick",
            )
        )


# --- Numerical parity tests -------------------------------------------------


def test_parity_empty_index() -> None:
    store = MemoryStore(":memory:")
    try:
        idx = BM25Index.build(store)
        blob = idx.serialize()
        reader = BM25ColdReader.from_bytes(blob)
        assert reader.belief_ids == []
        assert reader.vocabulary == {}
        assert reader.score("anything", top_k=10) == []
        assert reader.score_dirichlet_ql("anything", ["b1"]) == {}
        assert reader.term_df("anything") == 0
        # Also round-trips through BM25Index.deserialize.
        assert BM25Index.deserialize(blob).serialize() == blob
    finally:
        store.close()


def test_parity_docs_with_no_indexable_tokens() -> None:
    store = MemoryStore(":memory:")
    try:
        store.insert_belief(_mk("e1", ""))
        store.insert_belief(_mk("e2", "   !!! --- ___   "))
        idx = BM25Index.build(store)
        reader = BM25ColdReader.from_bytes(idx.serialize())
        assert reader.score("fox", top_k=5) == []
        _assert_ql_parity(idx, reader, "fox telemetry", ["e1", "e2"])
    finally:
        store.close()


def test_parity_single_doc_index() -> None:
    store = MemoryStore(":memory:")
    try:
        store.insert_belief(_mk("only1", "the fox builds sqlite indexes"))
        for per_field in (False, True):
            idx = BM25Index.build(store, per_field=per_field)
            reader = BM25ColdReader.from_bytes(idx.serialize())
            for q in ("fox", "the", "the fox", "missingterm", "", "   "):
                _assert_score_parity(idx, reader, q, top_k=5)
                _assert_ql_parity(idx, reader, q, ["only1", "unknown_id"])
    finally:
        store.close()


@pytest.mark.parametrize("per_field", [False, True])
@pytest.mark.parametrize("anchor_weight", [0, 3])
@pytest.mark.parametrize("k3", [0.0, 8.0])
def test_parity_multi_doc_modes_and_k3(
    per_field: bool,
    anchor_weight: int,
    k3: float,
) -> None:
    store = MemoryStore(":memory:")
    try:
        _seed_rich_store(store)
        idx = BM25Index.build(
            store,
            anchor_weight=anchor_weight,
            k1=1.4,
            b=0.72,
            k3=k3,
            per_field=per_field,
            b_anchor=0.65,
        )
        blob = idx.serialize()
        # Deterministic v8 round-trip.
        assert BM25Index.deserialize(blob).serialize() == blob
        reader = BM25ColdReader.from_bytes(blob)

        queries = [
            "fox",
            "fox fox fox sqlite",
            "neural networks",
            "neural perceptron gradient",
            "quokka telemetry shard",
            "quokka quokka quokka shard",
            "deterministic tie break target",
            "the",
            "the fox",
            "the is are was",
            "completely unknown oov words",
            "fox completelyunknownterm",
            "",
            "   ",
        ]
        all_ids = [*idx.belief_ids, "nonexistent_id"]
        for q in queries:
            _assert_score_parity(idx, reader, q, top_k=50)
            _assert_score_parity(idx, reader, q, top_k=2)
            _assert_ql_parity(idx, reader, q, all_ids, mu=250.0, saturate_log1p=True)
            _assert_ql_parity(idx, reader, q, all_ids, mu=100.0, saturate_log1p=False)
            assert abs(
                reader.score_dirichlet_ql_text(q, "external quokka fox rule")
                - idx.score_dirichlet_ql_text(q, "external quokka fox rule")
            ) < 1e-12
    finally:
        store.close()


def test_parity_ql_large_postings_bisect_and_heapq_topk() -> None:
    """Exercise both bisect_left QL lookup (df > 4 * len(cands)) and heapq top-k."""
    store = MemoryStore(":memory:")
    try:
        with store.transaction():
            for i in range(180):
                extra = "raremarker" if i % 19 == 0 else f"topic{i % 13}"
                store.insert_belief(
                    _mk(f"d{i:03d}", f"commonterm sharedword {extra} node {i % 7}")
                )
        idx = BM25Index.build(store, k3=4.0)
        reader = BM25ColdReader.from_bytes(idx.serialize())

        # top_k=5 < 180 // 4 triggers heapq.nsmallest path in score().
        _assert_score_parity(idx, reader, "commonterm raremarker", top_k=5)
        _assert_score_parity(idx, reader, "commonterm sharedword", top_k=10)
        _assert_score_parity(idx, reader, "commonterm raremarker", top_k=200)

        # 8 candidates vs df=180 for "commonterm" triggers bisect_left path;
        # raremarker (df=10) triggers linear scan path.
        cands = [f"d{i:03d}" for i in (0, 5, 19, 38, 57, 100, 150, 179)]
        _assert_ql_parity(
            idx, reader, "commonterm raremarker oovterm", cands, saturate_log1p=True,
        )
        _assert_ql_parity(
            idx, reader, "commonterm raremarker oovterm", cands, saturate_log1p=False,
        )
        assert reader.term_df("commonterm") == 180
        assert reader.term_df("raremark") == 10
        assert reader.term_df("nonexistent") == 0
    finally:
        store.close()


def test_cold_reader_unaligned_offset_zero_copy() -> None:
    """`from_bytes(blob, offset=pad)` works at arbitrary unaligned offsets."""
    store = MemoryStore(":memory:")
    try:
        _seed_rich_store(store)
        idx = BM25Index.build(store, per_field=True)
        inner = idx.serialize()
        for pad in (1, 3, 5, 7, 13):
            padded = (b"X" * pad) + inner
            reader = BM25ColdReader.from_bytes(padded, offset=pad)
            _assert_score_parity(idx, reader, "neural fox telemetry", top_k=10)
            _assert_ql_parity(idx, reader, "quokka telemetry", idx.belief_ids)
    finally:
        store.close()


# --- Corruption, version mismatch, freshness & fallback tests ---------------


def test_corrupt_and_legacy_v8_blobs_rejected_and_fallback_rebuilds(
    tmp_path: Path,
) -> None:
    db = tmp_path / "m.db"
    store = MemoryStore(str(db))
    try:
        _seed_rich_store(store)
        built = BM25IndexCache(store).get()
        sidecar = sidecar_path_for(store)
        assert sidecar is not None and sidecar.is_file()
        valid_sidecar = sidecar.read_bytes()

        # 1. Fresh v8 hit returns BM25ColdReader and records SIDECAR_FRESH.
        reset_sidecar_outcome()
        fresh_cache = BM25IndexCache(store)
        reader = fresh_cache.get_reader()
        assert isinstance(reader, BM25ColdReader)
        assert last_sidecar_outcome() == SIDECAR_FRESH
        _assert_score_parity(built, reader, "fox sqlite", top_k=10)

        # 2. Corrupt garbage sidecar falls back cleanly and rewrites v8.
        sidecar.write_bytes(b"corrupt garbage bytes")
        assert BM25IndexCache(store)._load_sidecar_cold() is None
        fallback_cache = BM25IndexCache(store)
        rebuilt = fallback_cache.get_reader()
        assert isinstance(rebuilt, BM25Index)
        # Subsequent fresh cache hits the stdlib cold reader again.
        assert isinstance(BM25IndexCache(store).get_reader(), BM25ColdReader)

        # 3. Corrupted v8 footer magic is rejected by both readers.
        bad_footer = bytearray(valid_sidecar)
        assert bad_footer.endswith(_V8_FOOTER_MAGIC)
        bad_footer[-1] ^= 0xFF
        inner_off = valid_sidecar.find(_SERIALIZE_MAGIC)
        assert inner_off >= 0
        with pytest.raises(ValueError, match="footer magic"):
            BM25ColdReader.from_bytes(bytes(bad_footer), offset=inner_off)
        with pytest.raises(ValueError, match="footer magic"):
            BM25Index.deserialize(bytes(bad_footer[inner_off:]))
        sidecar.write_bytes(bytes(bad_footer))
        assert BM25IndexCache(store)._load_sidecar_cold() is None
        assert isinstance(BM25IndexCache(store).get_reader(), BM25Index)
        assert isinstance(BM25IndexCache(store).get_reader(), BM25ColdReader)

        # 4. Truncated v8 trailer is rejected.
        trunc = built.serialize()[:-10]
        with pytest.raises(ValueError):
            BM25ColdReader.from_bytes(trunc)
        with pytest.raises(ValueError):
            BM25Index.deserialize(trunc)

        # 5. Legacy v7 version dword is rejected and cleanly rebuilt into v8.
        legacy = bytearray(valid_sidecar)
        ver_off = legacy.find(_SERIALIZE_MAGIC) + len(_SERIALIZE_MAGIC)
        legacy[ver_off:ver_off + 4] = int(_SERIALIZE_VERSION - 1).to_bytes(
            4, sys.byteorder,
        )
        sidecar.write_bytes(bytes(legacy))
        assert BM25IndexCache(store)._load_sidecar_cold() is None
        rebuilt_v8 = BM25IndexCache(store).get_reader()
        assert isinstance(rebuilt_v8, BM25Index)
        assert isinstance(BM25IndexCache(store).get_reader(), BM25ColdReader)
    finally:
        store.close()


def test_stale_store_mutation_and_config_mismatch_fallback(tmp_path: Path) -> None:
    db = tmp_path / "m.db"
    store = MemoryStore(str(db))
    try:
        _seed_rich_store(store)
        BM25IndexCache(store).get()

        # Config mismatches must reject the v8 sidecar on the cold path.
        assert BM25IndexCache(store, anchor_weight=5)._load_sidecar_cold() is None
        assert (
            BM25IndexCache(store, k1=math.nextafter(1.5, math.inf))._load_sidecar_cold()
            is None
        )
        assert BM25IndexCache(store, k3=4.0)._load_sidecar_cold() is None
        assert BM25IndexCache(store, per_field=True)._load_sidecar_cold() is None

        # Mutate the store so generation bumps -> cold load rejects stale blob,
        # get_reader() falls back to incremental/rebuild and rewrites v8.
        store.insert_belief(_mk("b_new", "brandnew uniquetoken telemetry"))
        assert BM25IndexCache(store)._load_sidecar_cold() is None
        updated = BM25IndexCache(store).get_reader()
        assert isinstance(updated, BM25Index)
        assert any(
            bid == "b_new" for bid, _ in updated.score("brandnew uniquetoken", top_k=5)
        )

        # Subsequent fresh cache hits the stdlib cold reader and sees b_new.
        cold_after = BM25IndexCache(store).get_reader()
        assert isinstance(cold_after, BM25ColdReader)
        assert any(
            bid == "b_new"
            for bid, _ in cold_after.score("brandnew uniquetoken", top_k=5)
        )
    finally:
        store.close()


def test_footer_struct_size_pinned() -> None:
    assert _V8_FOOTER_STRUCT.size == 84


@pytest.mark.parametrize("per_field", [False, True])
def test_codex_tie_break_and_100_term_float32_parity(per_field: bool) -> None:
    """Float64 dot-product accumulation + 12-decimal quantization avoids ARM64 FMA tie flips & drift."""
    # 0. Symmetric 2-term tie repro (triggers ARM64 hardware fmaf 1-ULP flip
    #    under float32 csr_matvec): a="word0 word1 word1" vs b="word0 word0 word1".
    s0 = MemoryStore(":memory:")
    try:
        s0.insert_belief(_mk("a", "word0 word1 word1"))
        s0.insert_belief(_mk("b", "word0 word0 word1"))
        if per_field:
            s0.insert_edge(
                Edge(src="b", dst="a", type="CITES", weight=1.0, anchor_text="word1")
            )
            s0.insert_edge(
                Edge(src="a", dst="b", type="CITES", weight=1.0, anchor_text="word0")
            )
        idx0 = BM25Index.build(s0, per_field=per_field)
        reader0 = BM25ColdReader.from_bytes(idx0.serialize())
        for q in ("word0 word1", "word1 word0"):
            exp_all = idx0.score(q, top_k=10)
            act_all = reader0.score(q, top_k=10)
            assert act_all == exp_all
            assert [bid for bid, _ in act_all] == ["a", "b"]
            assert act_all[0][1] == act_all[1][1]
            assert reader0.score(q, top_k=1) == idx0.score(q, top_k=1) == [exp_all[0]]
    finally:
        s0.close()

    # 1. Exact tie-break repro: query "word0..word6", doc a has query+word0,
    #    doc b has query+word6.
    s1 = MemoryStore(":memory:")
    try:
        q7 = " ".join(f"word{i}" for i in range(7))
        s1.insert_belief(_mk("a", f"{q7} word0"))
        s1.insert_belief(_mk("b", f"{q7} word6"))
        if per_field:
            s1.insert_edge(
                Edge(src="b", dst="a", type="CITES", weight=1.0, anchor_text="word0 word3")
            )
            s1.insert_edge(
                Edge(src="a", dst="b", type="CITES", weight=1.0, anchor_text="word6 word3")
            )
        idx = BM25Index.build(s1, per_field=per_field)
        reader = BM25ColdReader.from_bytes(idx.serialize())
        # Reverse query order as well to prove term_id sorting is invariant to query order.
        for q in (q7, " ".join(reversed(q7.split()))):
            _assert_score_parity(idx, reader, q, top_k=10, tol=1e-12)
            assert reader.score(q, top_k=10) == idx.score(q, top_k=10)
    finally:
        s1.close()

    # 2. 100-term query across multiple documents (exact equality & < 1e-12 tolerance).
    s2 = MemoryStore(":memory:")
    try:
        terms100 = [f"tok{i:03d}" for i in range(100)]
        with s2.transaction():
            s2.insert_belief(_mk("d_all", " ".join(terms100)))
            s2.insert_belief(_mk("d_even", " ".join(terms100[::2]) + " filler " * 15))
            s2.insert_belief(_mk("d_odd", " ".join(terms100[1::2]) + " extra " * 10))
            s2.insert_belief(_mk("d_dup", " ".join(terms100) + " " + " ".join(terms100[:25])))
            if per_field:
                s2.insert_edge(
                    Edge(
                        src="d_all",
                        dst="d_odd",
                        type="CITES",
                        weight=1.0,
                        anchor_text=" ".join(terms100[:40]),
                    )
                )
        idx2 = BM25Index.build(s2, per_field=per_field, k3=4.0)
        reader2 = BM25ColdReader.from_bytes(idx2.serialize())
        q100 = " ".join(reversed(terms100)) + " tok000 tok050 tok099"
        _assert_score_parity(idx2, reader2, q100, top_k=10, tol=1e-12)
        assert reader2.score(q100, top_k=10) == idx2.score(q100, top_k=10)
    finally:
        s2.close()


def test_corrupt_csc_rows_and_indptr_rejected_before_fresh(tmp_path: Path) -> None:
    """Invalid CSC rows (-1, >= n_docs, unsorted, duplicate) and indptr fail both readers."""
    db = tmp_path / "csc_corrupt.db"
    store = MemoryStore(str(db))
    try:
        store.insert_belief(_mk("b0", "alpha beta gamma"))
        store.insert_belief(_mk("b1", "alpha delta"))
        store.insert_belief(_mk("b2", "alpha beta epsilon"))
        idx = BM25IndexCache(store).get()
        sidecar = sidecar_path_for(store)
        assert sidecar is not None
        valid_sidecar = sidecar.read_bytes()
        inner_off = valid_sidecar.find(_SERIALIZE_MAGIC)
        assert inner_off >= 0
        outer_prefix = valid_sidecar[:inner_off]
        valid_inner = valid_sidecar[inner_off:]

        payload_end = len(valid_inner) - _V8_FOOTER_STRUCT.size
        footer = _V8_FOOTER_STRUCT.unpack_from(valid_inner, payload_end)
        csc_off = footer[7]
        n_terms = len(idx.vocabulary)
        indptr_end = csc_off + (n_terms + 1) * 8
        indices_off = indptr_end + 8
        # "alpha" is term 0 with postings rows [0, 1, 2].
        assert idx.vocabulary["alpha"] == 0

        mutations: list[tuple[str, bytes]] = []

        # Row = -1 (with recomputed CRC so structural check is exercised).
        m1 = bytearray(valid_inner)
        struct.pack_into("=q", m1, indices_off, -1)
        mutations.append(("row_neg1", _resign_v8_crc(m1)))

        # Row = n_docs (out of range).
        m2 = bytearray(valid_inner)
        struct.pack_into("=q", m2, indices_off + 16, len(idx.belief_ids))
        mutations.append(("row_oob", _resign_v8_crc(m2)))

        # Unsorted rows in column 0: [1, 0, 2].
        m3 = bytearray(valid_inner)
        struct.pack_into("=qq", m3, indices_off, 1, 0)
        mutations.append(("row_unsorted", _resign_v8_crc(m3)))

        # Duplicate row in column 0: [0, 0, 2].
        m4 = bytearray(valid_inner)
        struct.pack_into("=qq", m4, indices_off, 0, 0)
        mutations.append(("row_dup", _resign_v8_crc(m4)))

        # Non-monotonic interior indptr (swap indptr[1] and indptr[2] where indptr[2] > indptr[1]).
        m5 = bytearray(valid_inner)
        struct.pack_into("=q", m5, csc_off + 8, 5)
        struct.pack_into("=q", m5, csc_off + 16, 3)
        mutations.append(("indptr_non_monotonic", _resign_v8_crc(m5)))

        # Non-zero indptr[0].
        m6 = bytearray(valid_inner)
        struct.pack_into("=q", m6, csc_off, 1)
        mutations.append(("indptr_nonzero_start", _resign_v8_crc(m6)))

        # Raw bit flip without re-signing CRC (caught by CRC32).
        m7 = bytearray(valid_inner)
        struct.pack_into("=q", m7, indices_off, 2)
        mutations.append(("raw_crc_mismatch", bytes(m7)))

        for label, bad_inner in mutations:
            with pytest.raises(ValueError, match="BM25Index v8"):
                BM25ColdReader.from_bytes(bad_inner)
            with pytest.raises(ValueError, match="BM25Index v8"):
                BM25Index.deserialize(bad_inner)

            sidecar.write_bytes(outer_prefix + bad_inner)
            reset_sidecar_outcome()
            cache = BM25IndexCache(store)
            assert cache._load_sidecar_cold() is None, label
            rebuilt = cache.get_reader()
            assert isinstance(rebuilt, BM25Index), label
            assert last_sidecar_outcome() != SIDECAR_FRESH, label
            # Next cold cache sees the cleanly rewritten v8 sidecar.
            assert isinstance(BM25IndexCache(store).get_reader(), BM25ColdReader), label
    finally:
        store.close()


def test_footer_offset_aliasing_rejected_in_both_readers(tmp_path: Path) -> None:
    """Aliased or bogus footer offsets fail BOTH readers and force a clean rebuild."""
    db = tmp_path / "footer_alias.db"
    store = MemoryStore(str(db))
    try:
        _seed_rich_store(store)
        BM25IndexCache(store).get()
        sidecar = sidecar_path_for(store)
        assert sidecar is not None
        valid_sidecar = sidecar.read_bytes()
        inner_off = valid_sidecar.find(_SERIALIZE_MAGIC)
        assert inner_off >= 0
        outer_prefix = valid_sidecar[:inner_off]
        valid_inner = valid_sidecar[inner_off:]
        payload_end = len(valid_inner) - _V8_FOOTER_STRUCT.size
        base_footer = list(_V8_FOOTER_STRUCT.unpack_from(valid_inner, payload_end))
        # Indices: 0:belief_ids_off, 1:vocab_off, 2:dl_off, 3:idf_off,
        #          4:per_field_off, 5:dl_anchor_off, 6:ql_off, 7:csc_off,
        #          8:anchor_csc_off, 9:crc32, 10:magic
        cases = [
            ("idf_aliases_dl", 3, base_footer[2]),
            ("ql_aliases_csc", 6, base_footer[7]),
            ("idf_u64_max", 3, (1 << 64) - 1),
            ("per_field_aliases_idf", 4, base_footer[3]),
            ("nonzero_dl_anchor_legacy", 5, base_footer[2]),
            ("nonzero_anchor_csc_legacy", 8, base_footer[7]),
        ]
        for label, field_idx, bad_val in cases:
            mutated = bytearray(valid_inner)
            f = list(base_footer)
            f[field_idx] = bad_val
            _V8_FOOTER_STRUCT.pack_into(mutated, payload_end, *f)
            bad_inner = _resign_v8_crc(mutated)

            with pytest.raises(ValueError):
                BM25ColdReader.from_bytes(bad_inner)
            with pytest.raises(ValueError):
                BM25Index.deserialize(bad_inner)

            sidecar.write_bytes(outer_prefix + bad_inner)
            reset_sidecar_outcome()
            rebuilt = BM25IndexCache(store).get_reader()
            assert isinstance(rebuilt, BM25Index), label
            assert last_sidecar_outcome() != SIDECAR_FRESH, label
            assert isinstance(BM25IndexCache(store).get_reader(), BM25ColdReader), label
    finally:
        store.close()


def test_direct_config_mutation_invalidates_resident_reader_and_index(
    tmp_path: Path,
) -> None:
    """Mutating cache.k3 invalidates both resident BM25ColdReader and BM25Index."""
    db = tmp_path / "mutate_cfg.db"
    store = MemoryStore(str(db))
    try:
        _seed_rich_store(store)
        BM25IndexCache(store).get()

        cache = BM25IndexCache(store)
        r0 = cache.get_reader()
        assert isinstance(r0, BM25ColdReader)
        assert r0.k3 == 0.0

        # Mutate k3 while BM25ColdReader is resident -> must invalidate & rebuild.
        cache.k3 = 4.0
        r4 = cache.get_reader()
        assert isinstance(r4, BM25Index)
        assert r4.k3 == 4.0
        expected_k3_4 = BM25Index.build(store, k3=4.0).score("fox fox fox sqlite")
        assert r4.score("fox fox fox sqlite") == expected_k3_4

        # Mutate k3 again while BM25Index is resident -> cache.get() must rebuild.
        cache.k3 = 8.0
        r8 = cache.get()
        assert r8.k3 == 8.0
        expected_k3_8 = BM25Index.build(store, k3=8.0).score("fox fox fox sqlite")
        assert r8.score("fox fox fox sqlite") == expected_k3_8
    finally:
        store.close()


@pytest.mark.parametrize("per_field", [False, True])
def test_score_beliefs_and_anchor_only_term_df_parity(per_field: bool) -> None:
    """`score_beliefs` and anchor-only `term_df` match `BM25Index` in both modes."""
    store = MemoryStore(":memory:")
    try:
        _seed_rich_store(store)
        store.insert_edge(
            Edge(
                src="b01",
                dst="b02",
                type="CITES",
                weight=1.0,
                anchor_text="anchoronlyuniqueterm",
            )
        )
        idx = BM25Index.build(store, per_field=per_field)
        reader = BM25ColdReader.from_bytes(idx.serialize())

        for q in ("fox sqlite", "neural networks", "anchoronlyuniqueterm"):
            assert [b.id for b in reader.score_beliefs(store, q, top_k=5)] == [
                b.id for b in idx.score_beliefs(store, q, top_k=5)
            ]

        for term in ("fox", "sqlit", "anchoronlyuniqueterm", "oovmissingterm"):
            assert reader.term_df(term) == idx.term_df(term)
        # Specifically pin the anchor-only distinction between modes:
        expected_anchor_df = 0 if per_field else 1
        assert reader.term_df("anchoronlyuniqueterm") == expected_anchor_df
        assert idx.term_df("anchoronlyuniqueterm") == expected_anchor_df
    finally:
        store.close()


@pytest.mark.timeout(60)
def test_subprocess_gated_locks_and_coverage_inputs_zero_numpy_or_scipy(
    tmp_path: Path,
) -> None:
    """`gate_locks=True` and `_coverage_inputs` stay zero-numpy/scipy on warm v8."""
    db = tmp_path / "gated_cov.db"
    store = MemoryStore(str(db))
    try:
        with store.transaction():
            for i in range(14):
                store.insert_belief(
                    _mk(f"bg{i:02d}", f"background topic{i} telemetry worker node")
                )
            store.insert_belief(
                _mk("lock_hit", "always verify quokka shard checksums before deploy", locked=True)
            )
            store.insert_belief(
                _mk("lock_miss", "unrelated zebra botanical garden naming convention", locked=True)
            )
        cache_ref = BM25IndexCache(store)
        cache_ref.get()
        query = "verify quokka shard checksums"
        ref_beliefs, ref_locked, _, ref_l1, _ = retrieve_with_tiers(
            store,
            query,
            token_budget=1500,
            gate_locks=True,
            bm25f_cache=cache_ref,
        )
        ref_cov, ref_weights = _coverage_inputs(query, ref_beliefs, cache_ref)
    finally:
        store.close()

    assert "lock_hit" in ref_locked
    assert "lock_miss" not in ref_locked

    code = f"""
import json, os, sys
for k in [k for k in os.environ if k.startswith(("AELFRICE_", "AELF_"))]:
    del os.environ[k]
tmp = {str(tmp_path)!r}
os.environ["HOME"] = tmp
os.environ["AELFRICE_DOTDIR"] = os.path.join(tmp, ".aelfrice")
os.environ["AELFRICE_DB"] = {str(db)!r}
os.environ["AELF_NO_UPDATE_CHECK"] = "1"
os.environ["AELF_NO_SIDECAR_WARM"] = "1"
os.chdir(tmp)

from aelfrice.bm25 import BM25IndexCache
from aelfrice.retrieval import _coverage_inputs, retrieve_with_tiers
from aelfrice.store import MemoryStore

store = MemoryStore({str(db)!r})
try:
    beliefs, locked_ids, _, l1_ids, _ = retrieve_with_tiers(
        store,
        {query!r},
        token_budget=1500,
        gate_locks=True,
    )
    cov, weights = _coverage_inputs({query!r}, beliefs, BM25IndexCache(store))
finally:
    store.close()

roots = {{m.split(".")[0] for m in sys.modules}}
assert "numpy" not in sys.modules and "numpy" not in roots, sorted(roots)
assert "scipy" not in sys.modules and "scipy" not in roots, sorted(roots)
print(json.dumps({{
    "belief_ids": [b.id for b in beliefs],
    "locked_ids": locked_ids,
    "l1_ids": l1_ids,
    "cov_keys": sorted(cov.keys()),
    "weights": weights,
}}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    out = json.loads(proc.stdout.strip())
    assert out["belief_ids"] == [b.id for b in ref_beliefs]
    assert out["locked_ids"] == ref_locked
    assert out["l1_ids"] == ref_l1
    assert out["cov_keys"] == sorted(ref_cov.keys())
    for k, w_ref in ref_weights.items():
        assert abs(out["weights"][k] - w_ref) < 1e-6


# --- Subprocess zero-import proof tests -------------------------------------


@pytest.mark.timeout(60)
def test_subprocess_cold_retrieve_with_tiers_imports_zero_numpy_or_scipy(
    tmp_path: Path,
) -> None:
    """Warm v8 sidecar + fresh Python subprocess: zero numpy/scipy imports and exact parity."""
    db = tmp_path / "memory.db"
    store = MemoryStore(str(db))
    try:
        _seed_rich_store(store)
        # Warm the v8 sidecar and record reference retrieval output via BM25Index.
        cache_ref = BM25IndexCache(store)
        idx = cache_ref.get()
        query = "quokka telemetry pipeline shard fox"
        ref_ql_on_beliefs, _, _, ref_ql_on_l1, _ = retrieve_with_tiers(
            store,
            query,
            token_budget=1500,
            bm25f_cache=cache_ref,
            use_dirichlet_ql_rerank=True,
        )
        ref_ql_off_beliefs, _, _, ref_ql_off_l1, _ = retrieve_with_tiers(
            store,
            query,
            token_budget=1500,
            bm25f_cache=cache_ref,
            use_dirichlet_ql_rerank=False,
        )
        ref_score = idx.score(query, top_k=10)
    finally:
        store.close()

    expected_ql_on_ids = [b.id for b in ref_ql_on_beliefs]
    expected_ql_off_ids = [b.id for b in ref_ql_off_beliefs]
    assert expected_ql_on_ids, "seeded query should return hits"
    assert expected_ql_off_ids, "seeded query should return hits"
    assert ref_ql_on_l1 and ref_ql_off_l1

    code = f"""
import json, os, sys
for k in [k for k in os.environ if k.startswith(("AELFRICE_", "AELF_"))]:
    del os.environ[k]
tmp = {str(tmp_path)!r}
os.environ["HOME"] = tmp
os.environ["AELFRICE_DOTDIR"] = os.path.join(tmp, ".aelfrice")
os.environ["AELFRICE_DB"] = {str(db)!r}
os.environ["AELF_NO_UPDATE_CHECK"] = "1"
os.environ["AELF_NO_SIDECAR_WARM"] = "1"
os.chdir(tmp)

from aelfrice.bm25 import BM25ColdReader, BM25IndexCache
from aelfrice.retrieval import retrieve_with_tiers
from aelfrice.sidecar_outcome import last_sidecar_outcome, reset_sidecar_outcome
from aelfrice.store import MemoryStore

store = MemoryStore({str(db)!r})
try:
    reset_sidecar_outcome()
    r_on_beliefs, _, _, r_on_l1, _ = retrieve_with_tiers(
        store,
        {query!r},
        token_budget=1500,
        use_dirichlet_ql_rerank=True,
    )
    outcome_on = last_sidecar_outcome()
    r_off_beliefs, _, _, r_off_l1, _ = retrieve_with_tiers(
        store,
        {query!r},
        token_budget=1500,
        use_dirichlet_ql_rerank=False,
    )
    cache = BM25IndexCache(store)
    reader = cache.get_reader()
    assert isinstance(reader, BM25ColdReader), type(reader)
    scores = reader.score({query!r}, top_k=10)
finally:
    store.close()

roots = {{m.split(".")[0] for m in sys.modules}}
assert "numpy" not in sys.modules and "numpy" not in roots, sorted(roots)
assert "scipy" not in sys.modules and "scipy" not in roots, sorted(roots)
print(json.dumps({{
    "ql_on_ids": [b.id for b in r_on_beliefs],
    "ql_off_ids": [b.id for b in r_off_beliefs],
    "ql_on_l1": r_on_l1,
    "ql_off_l1": r_off_l1,
    "outcome_on": outcome_on,
    "scores": scores,
}}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    payload = json.loads(proc.stdout.strip())
    assert payload["outcome_on"] == SIDECAR_FRESH
    assert payload["ql_on_ids"] == expected_ql_on_ids
    assert payload["ql_off_ids"] == expected_ql_off_ids
    assert payload["ql_on_l1"] == ref_ql_on_l1
    assert payload["ql_off_l1"] == ref_ql_off_l1
    assert [bid for bid, _ in payload["scores"]] == [bid for bid, _ in ref_score]
    for (_, sc_a), (_, sc_e) in zip(payload["scores"], ref_score, strict=True):
        assert abs(sc_a - sc_e) < 1e-5


@pytest.mark.timeout(60)
def test_subprocess_cold_ups_hook_warm_sidecar_imports_zero_numpy_or_scipy(
    tmp_path: Path,
) -> None:
    """Warm v8 sidecar + fresh UserPromptSubmit subprocess imports zero numpy/scipy."""
    db = tmp_path / "memory.db"
    store = MemoryStore(str(db))
    try:
        _seed_rich_store(store)
        BM25IndexCache(store).get()
    finally:
        store.close()

    code = f"""
import io, json, os, sys
for k in [k for k in os.environ if k.startswith(("AELFRICE_", "AELF_"))]:
    del os.environ[k]
tmp = {str(tmp_path)!r}
os.environ["HOME"] = tmp
os.environ["AELFRICE_DOTDIR"] = os.path.join(tmp, ".aelfrice")
os.environ["AELFRICE_DB"] = {str(db)!r}
os.environ["AELF_NO_UPDATE_CHECK"] = "1"
os.environ["AELF_NO_SIDECAR_WARM"] = "1"
os.chdir(tmp)

import aelfrice.hook as hook
out = io.StringIO()
rc = hook.user_prompt_submit(
    stdin=io.StringIO(json.dumps({{
        "hook_event_name": "UserPromptSubmit",
        "session_id": "s-cold-v8-ups",
        "cwd": tmp,
        "prompt": "how does the quokka telemetry pipeline shard checkpoint work",
    }})),
    stdout=out,
    stderr=io.StringIO(),
)
assert rc == 0
assert "quokka telemetry pipeline" in out.getvalue(), out.getvalue()
roots = {{m.split(".")[0] for m in sys.modules}}
assert "numpy" not in sys.modules and "numpy" not in roots, sorted(roots)
assert "scipy" not in sys.modules and "scipy" not in roots, sorted(roots)
print("ok")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert proc.stdout.strip() == "ok"


@pytest.mark.timeout(60)
def test_subprocess_cold_reader_type_hints_without_numpy_scipy() -> None:
    """`typing.get_type_hints(BM25ColdReader)` works without importing numpy/scipy."""
    code = """
import sys, typing
from aelfrice.bm25 import BM25ColdReader
hints = typing.get_type_hints(BM25ColdReader)
assert "vocabulary" in hints
assert "idf" in hints
roots = {m.split(".")[0] for m in sys.modules}
assert "numpy" not in roots and "scipy" not in roots
print("ok")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"
