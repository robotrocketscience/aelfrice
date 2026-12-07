"""Acceptance tests for #2051: remove IMPLEMENTS/TESTS and clean commit-triple rows.

Covers all six acceptance criteria:
  AC1. Undoable commit-triple cleanup (all 9 edge types, unprotected stubs,
       locked/corroborated exemptions, pre-write count output, byte-for-byte
       undo until explicit purge).
  AC2. `triple_extractor` + `rebuild_log` import cleanly and build identical
       queries for `"the parser implements the tokenizer and tests the lexer"`.
  AC3. `IMPLEMENTS` / `TESTS` removed from `EDGE_TYPES`, `EDGE_VALENCE`, BFS,
       Laplacian, graph export colors, `aelf graph --help`, and `hrr_expand`.
  AC4. `expansion_gate` names, regex, pin, and `IMPLEMENTS` decision unchanged.
  AC5. `aelf health`, `aelf graph`, `aelf search` (`AELFRICE_BFS=1`), and
       Obsidian export exit 0 on a store holding `IMPLEMENTS` / `TESTS` edges.
  AC6. Regression assertions killing each listed mutant.
"""
from __future__ import annotations

import importlib
import io
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from aelfrice import cli, expansion_gate, models
from aelfrice.bfs_multihop import BFS_EDGE_WEIGHTS
from aelfrice.classification_core import INGEST_CLASSIFIER_VERSION, rule_set_hash
from aelfrice.commit_triple_cleanup import (
    TRIPLE_EDGE_TYPES,
    clean_commit_triples,
    plan_commit_triple_cleanup,
    purge_commit_triples,
    restore_commit_triples,
)
from aelfrice.derivation import triple_belief_id, triple_content_hash
from aelfrice.derivation_worker import run_worker
from aelfrice.detector_thresholds import THRESHOLDS, pin_value
from aelfrice.graph_export import EDGE_DOT_COLOR
from aelfrice.graph_spectral import EDGE_LAPLACIAN_WEIGHTS, missing_laplacian_weights
from aelfrice.hrr_expand import hrr_expand_edge_types
from aelfrice.models import (
    BELIEF_FACTUAL,
    CORROBORATION_SOURCE_COMMIT_INGEST,
    CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
    CORROBORATION_SPEAKER_USER,
    EDGE_CONTRADICTS,
    EDGE_DERIVED_FROM,
    EDGE_SUPERSEDES,
    EDGE_SUPPORTS,
    EDGE_TEMPORAL_NEXT,
    EDGE_TYPES,
    EDGE_VALENCE,
    EDGE_WRITER_ONBOARD,
    INGEST_SOURCE_GIT,
    INGEST_SOURCE_TRANSCRIPT,
    LOCK_NONE,
    LOCK_USER,
    ORIGIN_AGENT_INFERRED,
    ORIGIN_USER_TRANSCRIPT,
    Belief,
    Edge,
)
from aelfrice.ingest import ingest_turn
from aelfrice.obsidian_export import select_beliefs, write_vault
from aelfrice.rebuild_log import RecentTurn, _query_for_recent_turns
from aelfrice.store import CommitTripleRestoreConflictError, MemoryStore
from aelfrice.triple_extractor import extract_triples


def _run_cli(
    monkeypatch: pytest.MonkeyPatch,
    db_path: Path,
    *argv: str,
) -> tuple[int, str]:
    monkeypatch.setenv("AELFRICE_DB", str(db_path))
    buf = io.StringIO()
    code = cli.main(list(argv), out=buf)
    return code, buf.getvalue()


def _dump_table_rows(db_path: Path, table: str) -> list[tuple[Any, ...]]:
    conn = sqlite3.connect(str(db_path))
    try:
        cols = [r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()]
        order = ", ".join(cols) if cols else "rowid"
        return conn.execute(f"SELECT * FROM {table} ORDER BY {order}").fetchall()
    finally:
        conn.close()


def _seed_synthetic_store(db_path: Path) -> dict[str, str]:
    """Build a synthetic store with:
    - two unprotected triple-only stub beliefs (one active, one retired)
    - one locked triple stub belief
    - one transcript-corroborated triple stub belief
    - one triple edge of each of the 9 types between kept stubs (so edge
      type coverage is tested independently of stub cascade!)
    - triple edges between unprotected stubs
    - control non-triple beliefs and non-triple edges (spine, transcript
      DERIVED_FROM, contradiction SUPERSEDES, detector CONTRADICTS, onboard
      IMPLEMENTS)
    """
    store = MemoryStore(str(db_path))
    try:
        ts = "2026-06-01T00:00:00+00:00"
        phrases = {
            "stub_only_a": "the legacy hook",
            "stub_only_b": "the old cache",
            "stub_locked": "the locked invariant",
            "stub_corr": "the shared tokenizer",
        }
        for phrase in phrases.values():
            store.record_ingest(
                source_kind=INGEST_SOURCE_GIT,
                raw_text=phrase,
                session_id="commit-sess-1",
                ts=ts,
                raw_meta={"call_site": CORROBORATION_SOURCE_COMMIT_INGEST},
                classifier_version=INGEST_CLASSIFIER_VERSION,
                rule_set_hash=rule_set_hash(),
            )
        run_worker(store)

        ids = {k: triple_belief_id(v) for k, v in phrases.items()}

        # Lock `stub_locked`.
        locked_b = store.get_belief(ids["stub_locked"])
        assert locked_b is not None
        locked_b.lock_level = LOCK_USER
        locked_b.locked_at = ts
        store.update_belief(locked_b)

        # Corroborate `stub_corr` via transcript ingest.
        store.record_corroboration(
            ids["stub_corr"],
            source_type=CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
            session_id="transcript-sess-1",
            speaker=CORROBORATION_SPEAKER_USER,
            ts=ts,
        )
        store.record_ingest(
            source_kind=INGEST_SOURCE_TRANSCRIPT,
            source_path="transcript",
            raw_text=phrases["stub_corr"],
            session_id="transcript-sess-1",
            ts=ts,
            derived_belief_ids=[ids["stub_corr"]],
            classifier_version=INGEST_CLASSIFIER_VERSION,
            rule_set_hash=rule_set_hash(),
        )

        # Retire `stub_only_b` to verify retired triple-only stubs also clean.
        store.soft_delete_belief(ids["stub_only_b"], ts=ts)

        # Add one triple edge of EACH of the 9 types between kept stubs.
        # Kept stubs are NOT deleted, so an omitted type in TRIPLE_EDGE_TYPES
        # leaves an edge behind!
        for etype in sorted(TRIPLE_EDGE_TYPES):
            anchor = (
                "the locked invariant is derived from the shared tokenizer"
                if etype == EDGE_DERIVED_FROM
                else f"the locked invariant {etype.lower()} the shared tokenizer"
            )
            store.insert_edge(
                Edge(
                    src=ids["stub_locked"],
                    dst=ids["stub_corr"],
                    type=etype,
                    weight=1.0,
                    anchor_text=anchor,
                )
            )

        # Triple edge between unprotected stubs.
        store.insert_edge(
            Edge(
                src=ids["stub_only_a"],
                dst=ids["stub_only_b"],
                type="IMPLEMENTS",
                weight=1.0,
                anchor_text="the legacy hook implements the old cache",
            )
        )

        # Control non-triple beliefs and non-triple edges that MUST remain.
        u1 = Belief(
            id="u1_user_belief_00",
            content="User stated parser rule one.",
            content_hash="h_u1_user_belief",
            alpha=3.0,
            beta=1.0,
            type=BELIEF_FACTUAL,
            lock_level=LOCK_NONE,
            locked_at=None,
            created_at=ts,
            last_retrieved_at=None,
            origin=ORIGIN_USER_TRANSCRIPT,
        )
        u2 = Belief(
            id="u2_user_belief_00",
            content="User stated parser rule two.",
            content_hash="h_u2_user_belief",
            alpha=3.0,
            beta=1.0,
            type=BELIEF_FACTUAL,
            lock_level=LOCK_NONE,
            locked_at=None,
            created_at=ts,
            last_retrieved_at=None,
            origin=ORIGIN_USER_TRANSCRIPT,
        )
        store.insert_belief(u1)
        store.insert_belief(u2)
        store.insert_edge(Edge(src=u2.id, dst=u1.id, type=EDGE_TEMPORAL_NEXT, weight=0.2))
        store.insert_edge(
            Edge(
                src=u2.id,
                dst=u1.id,
                type=EDGE_DERIVED_FROM,
                weight=1.0,
                anchor_text="Okay, let us check that rule next.",
            )
        )
        store.insert_edge(Edge(src=u1.id, dst=u2.id, type=EDGE_CONTRADICTS, weight=1.0))
        store.insert_edge(Edge(src=u2.id, dst=u1.id, type=EDGE_SUPERSEDES, weight=1.0))
        store.insert_edge(
            Edge(
                src=u1.id,
                dst=u2.id,
                type="IMPLEMENTS",
                weight=0.5,
                writer=EDGE_WRITER_ONBOARD,
            )
        )
        # Detector edge between kept stubs (no anchor_text) must stay too.
        store.insert_edge(
            Edge(
                src=ids["stub_corr"],
                dst=ids["stub_locked"],
                type=EDGE_CONTRADICTS,
                weight=1.0,
            )
        )
        ids["u1"] = u1.id
        ids["u2"] = u2.id
        return ids
    finally:
        store.close()


# --- AC1: Data step & byte-for-byte undo until explicit purge -------------


def test_ac1_cleanup_deletes_triple_rows_keeps_protected_prints_before_write_and_undoes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "memory.db"
    ids = _seed_synthetic_store(db_path)

    tables_to_verify = (
        "beliefs",
        "beliefs_fts",
        "edges",
        "belief_corroborations",
        "belief_entities",
        "belief_versions",
        "edge_versions",
        "feedback_history",
        "ingest_log",
    )
    before_dump = {t: _dump_table_rows(db_path, t) for t in tables_to_verify}

    # 1. Dry-run leaves the store untouched and reports exact counts.
    dry_code, dry_out = _run_cli(
        monkeypatch, db_path, "doctor", "--clean-commit-triples",
    )
    assert dry_code == 0
    assert "commit-triple edges to delete: 10" in dry_out
    assert "commit-triple stub beliefs to delete: 2" in dry_out
    assert "locked stub beliefs kept: 1" in dry_out
    assert "corroborated stub beliefs kept: 1" in dry_out
    assert "dry-run" in dry_out
    for t in tables_to_verify:
        assert _dump_table_rows(db_path, t) == before_dump[t]

    # 2. Verify counts are printed BEFORE backup_and_delete_commit_triple_rows runs.
    store = MemoryStore(str(db_path))
    try:
        out_buf = io.StringIO()
        observed_before_write: list[str] = []
        orig_delete = store.backup_and_delete_commit_triple_rows

        def spy_delete(edge_keys: Any, belief_ids: Any) -> tuple[int, int]:
            observed_before_write.append(out_buf.getvalue())
            return orig_delete(edge_keys, belief_ids)

        monkeypatch.setattr(store, "backup_and_delete_commit_triple_rows", spy_delete)
        report = clean_commit_triples(store, dry_run=False, out=out_buf)
        assert report.deleted_edges == 10
        assert report.deleted_stubs == 2
        assert len(observed_before_write) == 1
        pre_write_text = observed_before_write[0]
        assert "commit-triple edges to delete: 10" in pre_write_text
        for etype in TRIPLE_EDGE_TYPES:
            expected_count = 2 if etype == "IMPLEMENTS" else 1
            assert f"  {etype}: {expected_count}" in pre_write_text
        assert "commit-triple stub beliefs to delete: 2" in pre_write_text
        assert "locked stub beliefs kept: 1" in pre_write_text
        assert "corroborated stub beliefs kept: 1" in pre_write_text
    finally:
        store.close()

    # 3. Verify post-cleanup store state.
    store = MemoryStore(str(db_path))
    try:
        # Unprotected stubs are gone; locked, corroborated, and user beliefs stay.
        assert store.get_belief(ids["stub_only_a"], include_retired=True) is None
        assert store.get_belief(ids["stub_only_b"], include_retired=True) is None
        assert store.get_belief(ids["stub_locked"]) is not None
        assert store.get_belief(ids["stub_corr"]) is not None
        assert store.get_belief(ids["u1"]) is not None
        assert store.get_belief(ids["u2"]) is not None

        # All 9 triple edges between kept stubs + stub_only edge are gone.
        remaining_edges = {
            (e.src, e.dst, e.type, e.writer)
            for e in store.list_all_edges_including_onboard()
        }
        for etype in TRIPLE_EDGE_TYPES:
            assert (ids["stub_locked"], ids["stub_corr"], etype, None) not in remaining_edges
        assert (ids["stub_only_a"], ids["stub_only_b"], "IMPLEMENTS", None) not in remaining_edges

        # Control non-triple edges stay untouched.
        assert (ids["u2"], ids["u1"], EDGE_TEMPORAL_NEXT, None) in remaining_edges
        assert (ids["u2"], ids["u1"], EDGE_DERIVED_FROM, None) in remaining_edges
        assert (ids["u1"], ids["u2"], EDGE_CONTRADICTS, None) in remaining_edges
        assert (ids["u2"], ids["u1"], EDGE_SUPERSEDES, None) in remaining_edges
        assert (ids["u1"], ids["u2"], "IMPLEMENTS", EDGE_WRITER_ONBOARD) in remaining_edges
        assert (ids["stub_corr"], ids["stub_locked"], EDGE_CONTRADICTS, None) in remaining_edges
    finally:
        store.close()

    # 4. Undo dry-run shows counts without modifying; --apply restores byte-for-byte.
    undo_dry_code, undo_dry_out = _run_cli(
        monkeypatch, db_path, "doctor", "--restore-commit-triples",
    )
    assert undo_dry_code == 0
    assert "undo snapshot edges: 10" in undo_dry_out
    assert "undo snapshot stub beliefs: 2" in undo_dry_out

    undo_code, undo_out = _run_cli(
        monkeypatch, db_path, "doctor", "--restore-commit-triples", "--apply",
    )
    assert undo_code == 0
    assert "restored 10 edge(s) and 2 stub belief(s)." in undo_out
    for t in tables_to_verify:
        assert _dump_table_rows(db_path, t) == before_dump[t], f"mismatch in {t}"

    # 5. Re-apply cleanup, then purge undo snapshot permanently.
    code2, out2 = _run_cli(
        monkeypatch, db_path, "doctor", "--clean-commit-triples", "--apply",
    )
    assert code2 == 0
    assert "deleted 10 edge(s) and 2 stub belief(s)" in out2

    purge_dry_code, purge_dry_out = _run_cli(
        monkeypatch, db_path, "doctor", "--purge-commit-triples",
    )
    assert purge_dry_code == 0
    assert "undo snapshot edges to purge: 10" in purge_dry_out

    purge_code, purge_out = _run_cli(
        monkeypatch, db_path, "doctor", "--purge-commit-triples", "--apply",
    )
    assert purge_code == 0
    assert "purged undo snapshot (10 edge(s), 2 stub belief(s))." in purge_out

    # After purge, restore has nothing left to restore.
    post_purge_code, post_purge_out = _run_cli(
        monkeypatch, db_path, "doctor", "--restore-commit-triples", "--apply",
    )
    assert post_purge_code == 0
    assert "nothing to restore." in post_purge_out


def test_ac1_cleanup_skips_undo_copy_would_fail_restore(tmp_path: Path) -> None:
    """Mutant killer: skipping the undo copy breaks restoration."""
    db_path = tmp_path / "undo_check.db"
    ids = _seed_synthetic_store(db_path)
    store = MemoryStore(str(db_path))
    try:
        clean_commit_triples(store, dry_run=False)
        assert store.commit_triple_undo_counts() == (10, 2)
        res = restore_commit_triples(store, dry_run=False)
        assert res.restored_edges == 10
        assert res.restored_beliefs == 2
        assert store.get_belief(ids["stub_only_a"]) is not None
    finally:
        store.close()


# --- AC2: Triple extractor & rebuild_log ----------------------------------


def test_ac2_triple_extractor_and_rebuild_log_preserve_phrases() -> None:
    importlib.import_module("aelfrice.rebuild_log")
    importlib.import_module("aelfrice.triple_extractor")

    turn = "the parser implements the tokenizer and tests the lexer"
    triples = extract_triples(turn)
    by_rel = {t.relation: (t.subject, t.object) for t in triples}
    assert by_rel["IMPLEMENTS"] == (
        "the parser",
        "the tokenizer and tests the lexer",
    )
    assert by_rel["TESTS"] == (
        "the parser implements the tokenizer and",
        "the lexer",
    )

    query = _query_for_recent_turns([RecentTurn(role="user", text=turn)])
    assert query == (
        "the parser implements the tokenizer and tests the lexer "
        "the parser the tokenizer and tests the lexer the lexer"
    )


# --- AC3: Schema removal & totality & hrr_expand --------------------------


def test_ac3_schema_and_tables_exclude_implements_and_tests() -> None:
    assert not hasattr(models, "EDGE_IMPLEMENTS")
    assert not hasattr(models, "EDGE_TESTS")
    assert "IMPLEMENTS" not in EDGE_TYPES
    assert "TESTS" not in EDGE_TYPES
    assert "IMPLEMENTS" not in EDGE_VALENCE
    assert "TESTS" not in EDGE_VALENCE
    assert "IMPLEMENTS" not in BFS_EDGE_WEIGHTS
    assert "TESTS" not in BFS_EDGE_WEIGHTS
    assert "IMPLEMENTS" not in EDGE_LAPLACIAN_WEIGHTS
    assert "TESTS" not in EDGE_LAPLACIAN_WEIGHTS
    assert "IMPLEMENTS" not in EDGE_DOT_COLOR
    assert "TESTS" not in EDGE_DOT_COLOR
    assert missing_laplacian_weights(EDGE_LAPLACIAN_WEIGHTS, EDGE_TYPES) == frozenset()
    assert hrr_expand_edge_types() == (
        "CITES",
        "CONTRADICTS",
        "SUPERSEDES",
        "SUPPORTS",
    )


def test_ac3_graph_help_excludes_implements_and_tests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    buf = io.StringIO()
    with pytest.raises(SystemExit) as exc:
        monkeypatch.setattr("sys.stdout", buf)
        cli.main(["graph", "--help"], out=buf)
    assert exc.value.code == 0
    help_text = buf.getvalue()
    assert "IMPLEMENTS" not in help_text
    assert "TESTS" not in help_text


# --- AC4: Expansion gate unchanged ----------------------------------------


def test_ac4_expansion_gate_keeps_implements_and_tests(tmp_path: Path) -> None:
    assert "IMPLEMENTS" in expansion_gate._EDGE_TYPE_NAMES
    assert "TESTS" in expansion_gate._EDGE_TYPE_NAMES
    pin = [
        t
        for t in THRESHOLDS
        if t.module == "aelfrice.expansion_gate" and t.name == "_EDGE_TYPE_RE"
    ]
    assert len(pin) == 1
    assert pin[0].value == pin_value(expansion_gate._EDGE_TYPE_RE)
    assert "IMPLEMENTS" in pin[0].edge_types
    assert "TESTS" in pin[0].edge_types

    dec = expansion_gate.should_run_expansion("IMPLEMENTS check", start=tmp_path)
    assert dec.run_bfs is True
    assert dec.reason == "narrow"


# --- AC5: Readers stay safe on stores holding IMPLEMENTS / TESTS edges ----


def test_ac5_readers_exit_zero_on_store_with_implements_and_tests_edges(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "legacy_edges.db"
    store = MemoryStore(str(db_path))
    try:
        ts = "2026-06-01T00:00:00+00:00"
        for bid, content in (
            ("b1", "alpha widget implementation"),
            ("b2", "beta specification claim"),
            ("b3", "gamma verification suite"),
        ):
            store.insert_belief(
                Belief(
                    id=bid,
                    content=content,
                    content_hash=f"h_{bid}",
                    alpha=1.0,
                    beta=1.0,
                    type=BELIEF_FACTUAL,
                    lock_level=LOCK_NONE,
                    locked_at=None,
                    created_at=ts,
                    last_retrieved_at=None,
                    origin=ORIGIN_AGENT_INFERRED,
                )
            )
        store.insert_edge(Edge(src="b1", dst="b2", type="IMPLEMENTS", weight=1.0))
        store.insert_edge(Edge(src="b3", dst="b2", type="TESTS", weight=1.0))
    finally:
        store.close()

    # 1. aelf health & aelf health --json
    h_code, h_out = _run_cli(monkeypatch, db_path, "health")
    assert h_code == 0, h_out
    hj_code, hj_out = _run_cli(monkeypatch, db_path, "health", "--json")
    assert hj_code == 0, hj_out
    ebt = json.loads(hj_out)["features"]["edges_by_type"]
    assert ebt["IMPLEMENTS"] == 1
    assert ebt["TESTS"] == 1

    # 2. aelf graph (dot and json)
    gd_code, gd_out = _run_cli(monkeypatch, db_path, "graph", "--seed-id", "b1")
    assert gd_code == 0, gd_out
    assert "digraph aelfrice" in gd_out
    gj_code, gj_out = _run_cli(
        monkeypatch, db_path, "graph", "--seed-id", "b1", "--format", "json",
    )
    assert gj_code == 0, gj_out
    assert json.loads(gj_out)["nodes"]

    # 3. aelf search with AELFRICE_BFS=1
    monkeypatch.setenv("AELFRICE_BFS", "1")
    s_code, s_out = _run_cli(monkeypatch, db_path, "search", "alpha widget")
    assert s_code == 0, s_out

    # 4. Obsidian export
    vault_root = tmp_path / "vault"
    vault_root.mkdir()
    exp_code, exp_out = _run_cli(
        monkeypatch, db_path, "export-obsidian", str(vault_root), "--scope", "all",
    )
    assert exp_code == 0, exp_out
    store_ro = MemoryStore(str(db_path), read_only=True)
    try:
        beliefs = select_beliefs(
            store_ro,
            scope="all",
            query=None,
            max_notes=10,
            neighborhood_hops=2,
            k_seeds=5,
        )
        res = write_vault(beliefs, store_ro, tmp_path / "vault_direct")
        assert res.notes_written == 3
    finally:
        store_ro.close()


# --- Unused-import guard for _triple_content_hash / purge_commit_triples ---


def test_triple_helpers_smoke(tmp_path: Path) -> None:
    assert len(triple_content_hash("the parser")) == 64
    s = MemoryStore(str(tmp_path / "p.db"))
    try:
        assert purge_commit_triples(s, dry_run=True).undo_edges == 0
    finally:
        s.close()


def test_restore_conflict_aborts_cleanly_without_dropping_undo_or_corrupting_fts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#2051 B-2 + A-11 regression: colliding edge or belief key during
    undo raises CommitTripleRestoreConflictError / exits 1, preserves the undo
    snapshot, and leaves FTS and live replacement rows uncorrupted."""
    db_path = tmp_path / "memory.db"
    ids = _seed_synthetic_store(db_path)

    code, out = _run_cli(
        monkeypatch, db_path, "doctor", "--clean-commit-triples", "--apply",
    )
    assert code == 0, out

    # Case 1: colliding replacement edge on the same (src, dst, type).
    store = MemoryStore(str(db_path))
    try:
        store.insert_edge(Edge(
            src=ids["stub_locked"],
            dst=ids["stub_corr"],
            type=EDGE_SUPPORTS,
            weight=0.3,
            anchor_text="replacement",
        ))
        with pytest.raises(CommitTripleRestoreConflictError):
            restore_commit_triples(store, dry_run=False)
        edge_now = store.get_edge(ids["stub_locked"], ids["stub_corr"], EDGE_SUPPORTS)
        assert edge_now is not None
        assert edge_now.weight == 0.3
        assert edge_now.anchor_text == "replacement"
        assert store.commit_triple_undo_counts() == (10, 2)
    finally:
        store.close()

    r_code, r_out = _run_cli(
        monkeypatch, db_path, "doctor", "--restore-commit-triples", "--apply",
    )
    assert r_code == 1
    assert "undo snapshot preserved" in r_out

    # Case 2: once the colliding edge is removed, a colliding belief with
    # different content capitalization (same content-hash stub id) also
    # aborts restore without rewriting beliefs_fts with stale lowercase text.
    store = MemoryStore(str(db_path))
    try:
        store._conn.execute(
            "DELETE FROM edges WHERE src = ? AND dst = ? AND type = ?",
            (ids["stub_locked"], ids["stub_corr"], EDGE_SUPPORTS),
        )
        store._commit_mutation()
        orig = store.get_belief(ids["stub_only_a"])
        assert orig is None
        upper_content = "THE OLD CACHE TRACKS INVALIDATED PAGES"
        store.insert_belief(Belief(
            id=ids["stub_only_a"],
            content=upper_content,
            content_hash=triple_content_hash(upper_content),
            alpha=2.0,
            beta=1.0,
            type=BELIEF_FACTUAL,
            lock_level=LOCK_NONE,
            locked_at=None,
            created_at="2026-01-01T00:00:00+00:00",
            last_retrieved_at=None,
            origin=ORIGIN_AGENT_INFERRED,
        ))
        with pytest.raises(CommitTripleRestoreConflictError):
            restore_commit_triples(store, dry_run=False)
        fts_row = store._conn.execute(
            "SELECT content FROM beliefs_fts WHERE id = ?",
            (ids["stub_only_a"],),
        ).fetchone()
        assert fts_row is not None and fts_row["content"] == upper_content
        assert store.commit_triple_undo_counts() == (10, 2)
    finally:
        store.close()


def test_clean_commit_triples_holds_immediate_lock_from_plan_to_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#2051 B-1 regression: planning, printing counts, and deletion run inside
    a single BEGIN IMMEDIATE write lock so another connection cannot lock a
    planned stub mid-flight."""
    db_path = tmp_path / "memory.db"
    ids = _seed_synthetic_store(db_path)

    s1 = MemoryStore(str(db_path))
    s2 = MemoryStore(str(db_path))
    try:
        s2._conn.execute("PRAGMA busy_timeout = 0")
        orig_plan = plan_commit_triple_cleanup

        lock_held_at_plan: list[bool] = []
        orig_delete = s1.backup_and_delete_commit_triple_rows

        def spy_plan(store: MemoryStore) -> Any:
            with pytest.raises(sqlite3.OperationalError):
                s2._conn.execute("BEGIN IMMEDIATE")
            lock_held_at_plan.append(store.transaction_open)
            return orig_plan(store)

        lock_held_at_delete: list[bool] = []

        def spy_delete(edge_keys: Any, belief_ids: Any) -> tuple[int, int]:
            with pytest.raises(sqlite3.OperationalError):
                s2._conn.execute("BEGIN IMMEDIATE")
            lock_held_at_delete.append(s1.transaction_open)
            return orig_delete(edge_keys, belief_ids)

        monkeypatch.setattr(
            "aelfrice.commit_triple_cleanup.plan_commit_triple_cleanup",
            spy_plan,
        )
        monkeypatch.setattr(s1, "backup_and_delete_commit_triple_rows", spy_delete)
        out = io.StringIO()
        report = clean_commit_triples(s1, dry_run=False, out=out)
        assert lock_held_at_plan == [True]
        assert lock_held_at_delete == [True]
        assert report.deleted_stubs == 2
        assert s1.get_belief(ids["stub_only_a"], include_retired=True) is None
    finally:
        s2.close()
        s1.close()


def test_clean_commit_triples_preserves_transcript_derived_from_edge(
    tmp_path: Path,
) -> None:
    """#2051 Challenge 3 regression: intra-turn DERIVED_FROM written by
    `ingest_turn` between two canonical stub-shaped beliefs is preserved."""
    db_path = tmp_path / "memory.db"
    store = MemoryStore(str(db_path))
    try:
        p0 = "always validate input before touching the database handle."
        p1 = "never commit a partial migration inside an open transaction."
        for bid_phrase in (p0, p1):
            store.record_ingest(
                source_kind=INGEST_SOURCE_GIT,
                source_path="git",
                raw_text=bid_phrase,
                session_id="commit-sess-1",
                ts="2026-01-01T00:00:00+00:00",
            )
        run_worker(store)
        b0 = triple_belief_id(p0)
        b1 = triple_belief_id(p1)
        ingest_turn(
            store,
            f"{p0}\n\nAcceptance criteria:\n\n{p1}",
            source="user",
            session_id="transcript-sess-2",
        )
        edge_before = store.get_edge(b1, b0, EDGE_DERIVED_FROM)
        assert edge_before is not None

        report = clean_commit_triples(store, dry_run=False)
        assert report.stubs_to_delete == 0
        assert store.get_belief(b0) is not None
        assert store.get_belief(b1) is not None
        edge_after = store.get_edge(b1, b0, EDGE_DERIVED_FROM)
        assert edge_after is not None
        assert edge_after.anchor_text == edge_before.anchor_text
    finally:
        store.close()


def test_clean_restore_purge_dry_run_do_not_create_missing_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#2051 B-10 regression: dry-run previews must not create a missing store."""
    missing_db = tmp_path / "nonexistent" / "memory.db"
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("AELFRICE_USER_DB", str(tmp_path / "user.db"))
    for flag in (
        "--clean-commit-triples",
        "--restore-commit-triples",
        "--purge-commit-triples",
    ):
        code, _out = _run_cli(
            monkeypatch, missing_db, "doctor", flag, "--project-root", str(tmp_path),
        )
        assert code == 0
        assert not missing_db.exists()
