"""Regression tests for #1984 (copy scrubbing + pre-#1946 pass) and #1961 (raw DB byte scrub).

Covers every acceptance criterion of Issues #1984 and #1961:
- Delete-time redaction of `raw_meta.derived_from.prior_text`, `derived_edge_ids`,
  and `edges.anchor_text` (including multi-sentence Turn 1 anchors).
- Preservation of other `raw_meta` keys (`role`, `call_site`, etc.).
- Preservation of text contained in any remaining live belief (including as a
  substring of a longer belief).
- One-time `schema_meta`-gated pass clearing pre-#1946 deleted rows while
  leaving #219 content-hash dedup merged rows untouched.
- Linear scaling across edge anchors and multi-pattern (>8) scrubbing.
- Invalidation of `memory.db.bm25f` sidecar so unique deleted terms vanish.
- Zero drift and zero deleted text in `aelf doctor --replay` after delete and
  after the one-time migration pass.
- Zero raw bytes of a unique deleted marker in `memory.db` (including
  `beliefs_fts_data` and freed pages) and `-wal`, both directly and inside
  `store.transaction()`.
"""
from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import time
from pathlib import Path
from typing import cast

import pytest

from aelfrice import cli
from aelfrice.bm25 import BM25IndexCache, sidecar_path_for
from aelfrice.derivation import _belief_id  # pyright: ignore[reportPrivateUsage]
from aelfrice.ingest import (
    _ingest_turn,  # pyright: ignore[reportPrivateUsage]
    ingest_jsonl,
)
from aelfrice.models import (
    BELIEF_FACTUAL,
    EDGE_DERIVED_FROM,
    INGEST_SOURCE_TRANSCRIPT,
    LOCK_NONE,
    ORIGIN_AGENT_INFERRED,
    Belief,
    Edge,
)
from aelfrice.replay import replay_full_equality
from aelfrice.store import (
    INGEST_META_PURGED_AT,
    INGEST_META_PURGED_SHA256,
    SCHEMA_META_INGEST_DELETE_SCRUB_COMPLETE,
    MemoryStore,
)

DELETED_TEXT = "Always keep the staging token zq7x9k2m1984marker offline."
SURVIVING_TEXT = "Always rotate deployment keys weekly."
LONGER_LIVE_TEXT = f"Policy note: {DELETED_TEXT} Please verify before deploy."


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    db = tmp_path / "repo" / "memory.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("AELFRICE_DB", str(db))
    monkeypatch.setenv("AELFRICE_USER_DB", str(tmp_path / "user" / "memory.db"))
    monkeypatch.delenv("AELFRICE_HOOK_AUDIT", raising=False)
    return db


def _make_belief(bid: str, content: str, *, ch: str | None = None) -> Belief:
    digest = ch or hashlib.sha256(content.encode("utf-8")).hexdigest()
    return Belief(
        id=bid,
        content=content,
        content_hash=digest,
        alpha=2.0,
        beta=1.0,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_NONE,
        locked_at=None,
        created_at="2026-11-20T00:00:00Z",
        last_retrieved_at=None,
        origin=ORIGIN_AGENT_INFERRED,
    )


def _reset_scrub_marker(db: Path) -> None:
    conn = sqlite3.connect(db)
    try:
        conn.execute(
            "DELETE FROM schema_meta WHERE key = ?",
            (SCHEMA_META_INGEST_DELETE_SCRUB_COMPLETE,),
        )
        conn.commit()
    finally:
        conn.close()


def _wal_checkpoint(db: Path) -> None:
    conn = sqlite3.connect(db)
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.commit()
    finally:
        conn.close()


def _dump_all_tables_text(db: Path) -> str:
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        tables = [
            str(r[0])
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name NOT LIKE 'beliefs_fts%'"
            )
        ]
        chunks: list[str] = []
        for tbl in tables:
            for row in conn.execute(f"SELECT * FROM {tbl}"):
                chunks.append(" ".join(str(v) for v in row if v is not None))
        return "\n".join(chunks)
    finally:
        conn.close()


def test_delete_scrubs_neighbor_prior_text_edge_anchor_and_keeps_replay_clean(
    isolated_env: Path,
) -> None:
    """Deleting a sentence clears neighbor `prior_text`, `derived_edge_ids`, and
    cross-turn `edges.anchor_text` while keeping `aelf doctor --replay` clean.
    """
    store = MemoryStore(str(isolated_env))
    try:
        turn1 = _ingest_turn(
            store,
            f"{DELETED_TEXT}\nNotes:\n{SURVIVING_TEXT}",
            source=INGEST_SOURCE_TRANSCRIPT,
            role="user",
            session_id="sess-1",
            created_at="2026-11-20T01:00:00Z",
        )
        assert len(turn1.resolved) == 2
        deleted_id = turn1.resolved[0]
        surviving_id = turn1.resolved[1]
        assert deleted_id is not None and surviving_id is not None

        # Cross-turn edge where neither endpoint is `deleted_id`, yet
        # `anchor_text` carries the full earlier turn (including DELETED_TEXT).
        turn2 = _ingest_turn(
            store,
            "Always verify backups after every deploy.",
            source=INGEST_SOURCE_TRANSCRIPT,
            role="user",
            session_id="sess-1",
            created_at="2026-11-20T01:01:00Z",
        )
        later_id = turn2.resolved[0]
        assert later_id is not None
        store.insert_edge(
            Edge(
                src=later_id,
                dst=surviving_id,
                type=EDGE_DERIVED_FROM,
                weight=1.0,
                anchor_text=f"{DELETED_TEXT}\nNotes:\n{SURVIVING_TEXT}",
            )
        )

        # Build BM25F sidecar so we also prove #1984 invalidates it.
        BM25IndexCache(store).get()
        sidecar = sidecar_path_for(store)
        assert sidecar is not None and sidecar.exists()

        store.delete_belief(deleted_id)

        # Sidecar invalidated; rebuilding yields no deleted unique term.
        assert not sidecar.exists()
        rebuilt = BM25IndexCache(store).get()
        assert "zq7x9k2m1984marker" not in rebuilt.vocabulary
        assert sidecar.exists()
        assert b"zq7x9k2m1984marker" not in sidecar.read_bytes()

        # Neighbor ingest_log row has no prior_text, keeps role/call_site,
        # and drops the deleted edge from derived_edge_ids.
        neighbor_rows = store.iter_ingest_log_for_belief(surviving_id)
        assert len(neighbor_rows) == 1
        nrow = neighbor_rows[0]
        meta = nrow["raw_meta"]
        assert isinstance(meta, dict)
        meta_d = cast(dict[str, object], meta)
        assert meta_d.get("role") == "user"
        assert meta_d.get("call_site")
        df = meta_d.get("derived_from")
        assert df is None or (
            isinstance(df, dict) and "prior_text" not in cast(dict[str, object], df)
        )
        assert nrow["derived_edge_ids"] == []

        # Cross-turn edge keeps SURVIVING_TEXT in anchor_text, removes DELETED_TEXT.
        edge = store.get_edge(later_id, surviving_id, EDGE_DERIVED_FROM)
        assert edge is not None
        assert edge.anchor_text is not None
        assert "zq7x9k2m1984marker" not in edge.anchor_text
        assert SURVIVING_TEXT in edge.anchor_text

        # Replay reports zero drift and prints no deleted text.
        report = replay_full_equality(store)
        assert not report.has_drift
        assert report.mismatched == 0
        assert report.derived_orphan == 0
        assert report.edge_set_divergence == 0
    finally:
        store.close()

    # No non-FTS table holds the deleted marker, and raw DB bytes hold 0 copies.
    assert "zq7x9k2m1984marker" not in _dump_all_tables_text(isolated_env)
    assert b"zq7x9k2m1984marker" not in isolated_env.read_bytes()

    # CLI `aelf doctor --replay` exits 0 and prints no deleted text.
    out = io.StringIO()
    rc = cli.main(["doctor", "--replay"], out=out)
    assert rc == 0
    assert "zq7x9k2m1984marker" not in out.getvalue()


def test_delete_preserves_other_raw_meta_keys_even_when_matching_deleted_text(
    isolated_env: Path,
) -> None:
    """#1984 AC3: redaction touches only `derived_from.prior_text` and
    `edges.anchor_text`; `role` and `call_site` are never blanked.
    """
    store = MemoryStore(str(isolated_env))
    try:
        b_del = _make_belief("del00001", DELETED_TEXT)
        b_keep = _make_belief("keep0001", SURVIVING_TEXT)
        store.insert_belief(b_del)
        store.insert_belief(b_keep)
        store.record_ingest(
            source_kind=INGEST_SOURCE_TRANSCRIPT,
            raw_text=DELETED_TEXT,
            raw_meta={"role": "user", "call_site": "test"},
            derived_belief_ids=[b_del.id],
        )
        lid_keep = store.record_ingest(
            source_kind=INGEST_SOURCE_TRANSCRIPT,
            raw_text=SURVIVING_TEXT,
            raw_meta={
                "role": DELETED_TEXT,
                "call_site": DELETED_TEXT,
                "derived_from": {
                    "prior_text": DELETED_TEXT,
                    "anchor_text": "- bullet",
                },
            },
            derived_belief_ids=[b_keep.id],
            derived_edge_ids=[(b_keep.id, b_del.id, EDGE_DERIVED_FROM)],
        )

        store.delete_belief(b_del.id)

        entry = store.get_ingest_log_entry(lid_keep)
        assert entry is not None
        meta = entry["raw_meta"]
        assert isinstance(meta, dict)
        meta_d = cast(dict[str, object], meta)
        assert meta_d["role"] == DELETED_TEXT
        assert meta_d["call_site"] == DELETED_TEXT
        df = meta_d.get("derived_from")
        assert isinstance(df, dict)
        df_d = cast(dict[str, object], df)
        assert "prior_text" not in df_d
        assert df_d["anchor_text"] == "- bullet"
        assert entry["derived_edge_ids"] == []
    finally:
        store.close()


def test_delete_preserves_text_contained_in_a_live_longer_belief(
    isolated_env: Path,
) -> None:
    """#1984 AC2: text contained in a live belief (even as part of a longer
    belief) is not stripped from `derived_from.prior_text` or `edges.anchor_text`.
    """
    store = MemoryStore(str(isolated_env))
    try:
        b_del = _make_belief("del00002", DELETED_TEXT)
        b_long = _make_belief("long0002", LONGER_LIVE_TEXT)
        b_other = _make_belief("oth00002", SURVIVING_TEXT)
        store.insert_belief(b_del)
        store.insert_belief(b_long)
        store.insert_belief(b_other)

        lid_other = store.record_ingest(
            source_kind=INGEST_SOURCE_TRANSCRIPT,
            raw_text=SURVIVING_TEXT,
            raw_meta={
                "role": "user",
                "derived_from": {"prior_text": DELETED_TEXT},
            },
            derived_belief_ids=[b_other.id],
            derived_edge_ids=[
                (
                    b_other.id,
                    _belief_id(DELETED_TEXT, INGEST_SOURCE_TRANSCRIPT),
                    EDGE_DERIVED_FROM,
                )
            ],
        )
        store.insert_edge(
            Edge(
                src=b_other.id,
                dst=b_long.id,
                type=EDGE_DERIVED_FROM,
                weight=1.0,
                anchor_text=LONGER_LIVE_TEXT,
            )
        )

        store.delete_belief(b_del.id)

        entry = store.get_ingest_log_entry(lid_other)
        assert entry is not None
        meta = entry["raw_meta"]
        assert isinstance(meta, dict)
        meta_d = cast(dict[str, object], meta)
        df = meta_d.get("derived_from")
        assert isinstance(df, dict)
        assert cast(dict[str, object], df).get("prior_text") == DELETED_TEXT
        edge = store.get_edge(b_other.id, b_long.id, EDGE_DERIVED_FROM)
        assert edge is not None
        assert edge.anchor_text == LONGER_LIVE_TEXT
    finally:
        store.close()


def test_one_time_pass_clears_pre_1946_rows_skips_219_merges_and_fixes_replay(
    isolated_env: Path,
) -> None:
    """#1984 one-time migration clears pre-#1946 deleted rows, scrubs neighbor
    copies and edges, keeps sha256 + clear time, leaves #219 dedup-merged rows
    alone, and leaves `doctor --replay` clean.
    """
    merged_text = "Merged canonical surviving belief content."
    merged_id = "merged_dupe_id_01"
    canon_id = "merged_canon_id_1"

    store = MemoryStore(str(isolated_env))
    try:
        b_canon = _make_belief(canon_id, merged_text)
        b_neighbor = _make_belief("neigh_001", SURVIVING_TEXT)
        b_other = _make_belief("other_001", "Another active belief for edge endpoint.")
        store.insert_belief(b_canon)
        store.insert_belief(b_neighbor)
        store.insert_belief(b_other)

        # 1. Pre-#1946 deleted belief row (belief already absent from `beliefs`).
        deleted_bid = _belief_id(DELETED_TEXT, INGEST_SOURCE_TRANSCRIPT)
        lid_pre1946 = store.record_ingest(
            source_kind=INGEST_SOURCE_TRANSCRIPT,
            raw_text=DELETED_TEXT,
            raw_meta={"role": "user", "call_site": "legacy"},
            derived_belief_ids=[deleted_bid],
        )

        # 2. #219 content-hash dedup row: `merged_id` is absent from `beliefs`,
        #    but `b_canon` holds the same content_hash.
        lid_merged = store.record_ingest(
            source_kind=INGEST_SOURCE_TRANSCRIPT,
            raw_text=merged_text,
            raw_meta={"role": "user", "call_site": "legacy"},
            derived_belief_ids=[merged_id],
        )

        # 3. Neighbor row referencing pre-#1946 deleted belief in prior_text
        #    and derived_edge_ids, while also holding custom raw_meta keys.
        lid_neighbor = store.record_ingest(
            source_kind=INGEST_SOURCE_TRANSCRIPT,
            raw_text=SURVIVING_TEXT,
            raw_meta={
                "role": "user",
                "call_site": DELETED_TEXT,
                "derived_from": {"prior_text": DELETED_TEXT},
            },
            derived_belief_ids=[b_neighbor.id],
            derived_edge_ids=[(b_neighbor.id, deleted_bid, EDGE_DERIVED_FROM)],
        )

        # 4. Edge between two live beliefs carrying DELETED_TEXT in anchor_text.
        store.insert_edge(
            Edge(
                src=b_other.id,
                dst=b_neighbor.id,
                type=EDGE_DERIVED_FROM,
                weight=1.0,
                anchor_text=f"{DELETED_TEXT} {SURVIVING_TEXT}",
            )
        )
    finally:
        store.close()

    # Reset the migration marker to simulate upgrading an existing store.
    _reset_scrub_marker(isolated_env)

    # Reopen writable: the one-time pass runs and stamps schema_meta.
    store2 = MemoryStore(str(isolated_env))
    try:
        assert store2.get_schema_meta(SCHEMA_META_INGEST_DELETE_SCRUB_COMPLETE) is not None

        # Pre-#1946 row cleared, keeping sha256 and purged_at.
        pre_row = store2.get_ingest_log_entry(lid_pre1946)
        assert pre_row is not None
        assert pre_row["raw_text"] == ""
        pre_meta = pre_row["raw_meta"]
        assert isinstance(pre_meta, dict)
        pre_meta_d = cast(dict[str, object], pre_meta)
        assert INGEST_META_PURGED_AT in pre_meta_d
        assert pre_meta_d.get(INGEST_META_PURGED_SHA256) == hashlib.sha256(
            DELETED_TEXT.encode("utf-8")
        ).hexdigest()

        # #219 merged row left untouched!
        merged_row = store2.get_ingest_log_entry(lid_merged)
        assert merged_row is not None
        assert merged_row["raw_text"] == merged_text
        assert merged_row["derived_belief_ids"] == [merged_id]

        # Neighbor row cleared prior_text and dropped edge, kept call_site.
        neigh_row = store2.get_ingest_log_entry(lid_neighbor)
        assert neigh_row is not None
        neigh_meta = neigh_row["raw_meta"]
        assert isinstance(neigh_meta, dict)
        neigh_meta_d = cast(dict[str, object], neigh_meta)
        assert neigh_meta_d["call_site"] == DELETED_TEXT
        assert "derived_from" not in neigh_meta_d
        assert neigh_row["derived_edge_ids"] == []

        # Edge anchor scrubbed of deleted text while keeping surviving text.
        edge = store2.get_edge(b_other.id, b_neighbor.id, EDGE_DERIVED_FROM)
        assert edge is not None
        assert edge.anchor_text == SURVIVING_TEXT

        # Replay on non-merged rows has zero drift and zero deleted text.
        report = replay_full_equality(store2)
        assert report.edge_set_divergence == 0
        assert report.mismatched == 0
        assert report.excluded_purged == 1
        drift_blob = json.dumps(
            cast(object, report.drift_examples)  # pyright: ignore[reportUnknownMemberType]
        )
        assert "zq7x9k2m1984marker" not in drift_blob
    finally:
        store2.close()

    # Settled reopen issues 0 writes.
    store3 = MemoryStore(str(isolated_env))
    try:
        assert store3._conn.total_changes == 0  # pyright: ignore[reportPrivateUsage]
    finally:
        store3.close()


def test_one_time_pass_handles_many_deleted_texts_with_automaton_and_live_guard(
    isolated_env: Path,
) -> None:
    """Exercise the Aho-Corasick (>8 patterns) path in the one-time pass,
    preserving any pattern contained in a longer live belief.
    """
    store = MemoryStore(str(isolated_env))
    try:
        kept_substr = "unique_live_substring_1984_keep"
        b_live = _make_belief("live_long_01", f"prefix {kept_substr} suffix")
        b_a = _make_belief("live_a", "endpoint a")
        b_b = _make_belief("live_b", "endpoint b")
        store.insert_belief(b_live)
        store.insert_belief(b_a)
        store.insert_belief(b_b)

        # 12 deleted rows (> _SCRUBBER_AUTOMATON_THRESHOLD = 8), plus one whose
        # text appears inside `b_live`.
        deleted_markers = [f"deltok_{i:02d}_zq9" for i in range(12)]
        for i, tok in enumerate(deleted_markers):
            store.record_ingest(
                source_kind=INGEST_SOURCE_TRANSCRIPT,
                raw_text=tok,
                derived_belief_ids=[f"gone_{i:02d}"],
            )
        store.record_ingest(
            source_kind=INGEST_SOURCE_TRANSCRIPT,
            raw_text=kept_substr,
            derived_belief_ids=["gone_kept_id"],
        )
        store.insert_edge(
            Edge(
                src=b_a.id,
                dst=b_b.id,
                type=EDGE_DERIVED_FROM,
                weight=1.0,
                anchor_text=f"{deleted_markers[0]} {kept_substr} {deleted_markers[11]}",
            )
        )
    finally:
        store.close()

    _reset_scrub_marker(isolated_env)
    store2 = MemoryStore(str(isolated_env))
    try:
        edge = store2.get_edge("live_a", "live_b", EDGE_DERIVED_FROM)
        assert edge is not None
        assert edge.anchor_text == kept_substr
    finally:
        store2.close()


def test_hard_delete_leaves_zero_copies_in_raw_db_and_wal_bytes_1961(
    isolated_env: Path,
) -> None:
    """#1961: after hard delete, raw bytes of `memory.db` (including
    `beliefs_fts_data` internal tables and freed pages) and `-wal` contain
    zero copies of a unique deleted marker, even when `secure_delete` started OFF.
    """
    marker = "zq7x9k2m1961uniquemarker"
    pad = "ordinary context words " * 220  # > 5 KB so overflow pages are used

    store = MemoryStore(str(isolated_env))
    try:
        store._conn.execute("PRAGMA secure_delete = OFF")  # pyright: ignore[reportPrivateUsage]
        for i in range(40):
            store.insert_belief(_make_belief(f"pre_{i:03d}", f"pre belief {i} ordinary text"))
        target = _make_belief("target_1961", f"{pad} {marker} {pad}")
        store.insert_belief(target)
        for i in range(40):
            store.insert_belief(_make_belief(f"post_{i:03d}", f"post belief {i} ordinary text"))
    finally:
        store.close()
    _wal_checkpoint(isolated_env)

    assert marker.encode("utf-8") in isolated_env.read_bytes()

    store2 = MemoryStore(str(isolated_env))
    try:
        store2._conn.execute("PRAGMA secure_delete = OFF")  # pyright: ignore[reportPrivateUsage]
        store2.delete_belief("target_1961")
        assert isolated_env.read_bytes().count(marker.encode("utf-8")) == 0
        wal = isolated_env.with_name(isolated_env.name + "-wal")
        if wal.exists():
            assert wal.read_bytes().count(marker.encode("utf-8")) == 0
    finally:
        store2.close()

    assert isolated_env.read_bytes().count(marker.encode("utf-8")) == 0


def test_hard_delete_inside_transaction_scrubs_raw_bytes_on_commit(
    isolated_env: Path,
) -> None:
    """Calling `delete_belief` inside `store.transaction()` defers VACUUM and
    WAL checkpoint until commit and still leaves zero marker bytes on disk.
    """
    marker = "zq7txn1961marker"
    store = MemoryStore(str(isolated_env))
    try:
        for i in range(20):
            store.insert_belief(_make_belief(f"tx_pre_{i:02d}", f"tx pre {i}"))
        store.insert_belief(_make_belief("tx_target", f"secret {marker} text"))
        for i in range(20):
            store.insert_belief(_make_belief(f"tx_post_{i:02d}", f"tx post {i}"))
    finally:
        store.close()
    _wal_checkpoint(isolated_env)

    store2 = MemoryStore(str(isolated_env))
    try:
        with store2.transaction():
            store2.delete_belief("tx_target")
        assert isolated_env.read_bytes().count(marker.encode("utf-8")) == 0
    finally:
        store2.close()


def test_ingest_jsonl_multi_sentence_turn_scrubbed_on_first_sentence_delete(
    isolated_env: Path, tmp_path: Path,
) -> None:
    """End-to-end #1984 scenario: Turn 1 has two sentences; Turn 2 links to Turn 1's
    tail with Turn 1's full text as `anchor_text`. Deleting Turn 1's first belief
    scrubs its text from that edge anchor without touching Turn 1's second belief.
    """
    jsonl_path = tmp_path / "turns.jsonl"
    records = [
        {
            "role": "user",
            "text": f"{DELETED_TEXT} {SURVIVING_TEXT}",
            "session_id": "sess-e2e",
            "ts": "2026-11-20T02:00:00Z",
        },
        {
            "role": "user",
            "text": "Always run the integration tests in CI.",
            "session_id": "sess-e2e",
            "ts": "2026-11-20T02:01:00Z",
        },
    ]
    jsonl_path.write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
    )
    store = MemoryStore(str(isolated_env))
    try:
        res = ingest_jsonl(store, jsonl_path)
        assert res.edges_inserted >= 1
        del_id = _belief_id(DELETED_TEXT, INGEST_SOURCE_TRANSCRIPT)
        surv_id = _belief_id(SURVIVING_TEXT, INGEST_SOURCE_TRANSCRIPT)
        third_id = _belief_id("Always run the integration tests in CI.", INGEST_SOURCE_TRANSCRIPT)

        edge_before = store.get_edge(third_id, surv_id, EDGE_DERIVED_FROM)
        assert edge_before is not None
        # #1953: fresh ingest_jsonl leaves inter-turn anchor_text as None.
        assert edge_before.anchor_text is None
        # Seed a legacy pre-#1953 cross-turn anchor_text to keep #1984 scrubbing covered.
        store.update_edge(
            Edge(
                src=third_id,
                dst=surv_id,
                type=EDGE_DERIVED_FROM,
                weight=1.0,
                anchor_text=f"{DELETED_TEXT} {SURVIVING_TEXT}",
            )
        )

        store.delete_belief(del_id)

        edge_after = store.get_edge(third_id, surv_id, EDGE_DERIVED_FROM)
        assert edge_after is not None
        assert edge_after.anchor_text is not None
        assert "zq7x9k2m1984marker" not in edge_after.anchor_text
        assert SURVIVING_TEXT in edge_after.anchor_text
        assert b"zq7x9k2m1984marker" not in isolated_env.read_bytes()
    finally:
        store.close()


def test_delete_redaction_and_one_time_pass_scale_linearly_with_edge_anchors(
    isolated_env: Path,
) -> None:
    """#1984 AC4: scaling from 200 to 2,000 edge anchors stays roughly linear
    (well below quadratic 100x growth).
    """
    def _measure(n_anchors: int) -> tuple[float, float]:
        db = isolated_env.parent / f"scale_{n_anchors}.db"
        store = MemoryStore(str(db))
        try:
            with store.transaction():
                for i in range(n_anchors + 2):
                    store.insert_belief(_make_belief(f"n_{i:04d}", f"node content {i}"))
                for i in range(n_anchors):
                    store.insert_edge(
                        Edge(
                            src=f"n_{i:04d}",
                            dst=f"n_{i + 1:04d}",
                            type=EDGE_DERIVED_FROM,
                            weight=1.0,
                            anchor_text=f"anchor payload {i}",
                        )
                    )
                for i in range(10):
                    store.record_ingest(
                        source_kind=INGEST_SOURCE_TRANSCRIPT,
                        raw_text=f"old_deleted_text_{i}",
                        derived_belief_ids=[f"gone_{i}"],
                    )
            t0 = time.perf_counter()
            store.delete_belief("n_0000")
            dt_del = time.perf_counter() - t0
        finally:
            store.close()

        _reset_scrub_marker(db)
        t1 = time.perf_counter()
        store2 = MemoryStore(str(db))
        dt_mig = time.perf_counter() - t1
        store2.close()
        return dt_del, dt_mig

    d_small, m_small = _measure(200)
    d_large, m_large = _measure(2000)
    # 10x input size: linear is ~10x; allow generous 40x CI noise ceiling vs 100x quadratic.
    assert d_large < max(d_small * 40.0, 0.5)
    assert m_large < max(m_small * 40.0, 0.5)
