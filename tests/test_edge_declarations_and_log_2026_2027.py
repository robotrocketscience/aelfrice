"""Acceptance and regression tests for #2026 and #2027.

Covers:
  - #2026: Edge type declarations in ``models.py``, totality guard,
    ``doctor.find_edge_declaration_violations``, and ``aelf doctor``
    reporting without changing exit code.
  - #2027: ``edge_log`` table, deterministic ``CITES`` candidate logging
    at ingest (``applied=0``, zero ``edges`` rows), and moving
    ``POTENTIALLY_STALE`` out of ``edges`` into ``edge_log`` with full
    reader parity (``edge_rerank``, ``expand_bfs``, ``introspect``,
    ``statusline``, ``health``, ``graph_export``, ``obsidian_export``).
"""
from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest

from aelfrice import cli, db_paths, statusline
from aelfrice.bfs_multihop import ScoredHop, expand_bfs
from aelfrice.canvas_export import export_canvas
from aelfrice.cites_log import extract_cites_target_ids, log_cites_candidates
from aelfrice.derivation import belief_id as derive_belief_id
from aelfrice.derivation_worker import run_worker
from aelfrice.doctor import (
    _cycle_edges,  # pyright: ignore[reportPrivateUsage]
    diagnose_edge_declarations,
    find_edge_declaration_violations,
)
from aelfrice.edge_rerank import DEFAULT_STALE_PENALTY, apply_edge_type_rerank
from aelfrice.graph_export import export_dot, export_graph_json
from aelfrice.health import compute_features
from aelfrice.ingest import ingest_jsonl, ingest_turn
from aelfrice.introspect import STATUS_STALE, build_report
from aelfrice.migrate import migrate
from aelfrice.models import (
    BELIEF_FACTUAL,
    BELIEF_SPECULATIVE,
    CORROBORATION_SOURCE_FILESYSTEM_INGEST,
    EDGE_CITES,
    EDGE_CONTRADICTS,
    EDGE_POTENTIALLY_STALE,
    EDGE_SUPERSEDES,
    EDGE_SUPPORTS,
    EDGE_TEMPORAL_NEXT,
    EDGE_TYPE_DECLARATIONS,
    EDGE_TYPES,
    INGEST_SOURCE_FILESYSTEM,
    LOCK_NONE,
    ONBOARD_STATE_COMPLETED,
    ORIGIN_AGENT_INFERRED,
    ORIGIN_SPECULATIVE,
    Belief,
    Edge,
    OnboardSession,
    missing_edge_declarations,
)
from aelfrice.obsidian_export import write_vault
from aelfrice.relationship_detector import write_potentially_stale_edges
from aelfrice.store import MemoryStore
from aelfrice.store_split import split_store


def _mk(
    bid: str,
    content: str | None = None,
    *,
    btype: str = BELIEF_FACTUAL,
    origin: str = ORIGIN_AGENT_INFERRED,
    created_at: str = "2026-01-01T00:00:00Z",
) -> Belief:
    text = content if content is not None else f"content of {bid}"
    return Belief(
        id=bid,
        content=text,
        content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        alpha=1.0,
        beta=1.0,
        type=btype,
        lock_level=LOCK_NONE,
        locked_at=None,
        created_at=created_at,
        last_retrieved_at=None,
        origin=origin,
    )


# ---------------------------------------------------------------------------
# #2026: Edge type declarations, totality, and doctor checks
# ---------------------------------------------------------------------------


@pytest.mark.timeout(30)
def test_every_edge_type_has_declaration_and_missing_fails() -> None:
    """#2026 AC1: total over EDGE_TYPES, and dropping one fails."""
    assert missing_edge_declarations(EDGE_TYPE_DECLARATIONS, EDGE_TYPES) == frozenset()
    assert set(EDGE_TYPE_DECLARATIONS) >= set(EDGE_TYPES)
    for etype, decl in EDGE_TYPE_DECLARATIONS.items():
        assert decl.src_types, f"{etype} missing src_types"
        assert decl.dst_types, f"{etype} missing dst_types"
        assert not (decl.symmetric and decl.asymmetric), (
            f"{etype} cannot be both symmetric and asymmetric"
        )

    truncated = dict(EDGE_TYPE_DECLARATIONS)
    truncated.pop(EDGE_SUPERSEDES)
    assert missing_edge_declarations(truncated, EDGE_TYPES) == frozenset(
        {EDGE_SUPERSEDES}
    )

    augmented_types = EDGE_TYPES | {"UNDECLARED_TEST_EDGE"}
    assert missing_edge_declarations(
        EDGE_TYPE_DECLARATIONS, augmented_types
    ) == frozenset({"UNDECLARED_TEST_EDGE"})

    # Also test the real module import-time guard in a fresh subprocess.
    script = (
        "import builtins\n"
        "_OrigFrozenset = builtins.frozenset\n"
        "_injected = False\n"
        "class _Frozenset(_OrigFrozenset):\n"
        "    def __new__(cls, iterable=()):\n"
        "        global _injected\n"
        "        res = _OrigFrozenset(iterable)\n"
        "        if not _injected and 'SUPPORTS' in res and 'TEMPORAL_NEXT' in res:\n"
        "            _injected = True\n"
        "            return _OrigFrozenset(set(res) | {'__UNDECLARED_TEST_EDGE__'})\n"
        "        return res\n"
        "builtins.frozenset = _Frozenset\n"
        "try:\n"
        "    import aelfrice.models\n"
        "except RuntimeError as exc:\n"
        "    assert '__UNDECLARED_TEST_EDGE__' in str(exc), str(exc)\n"
        "else:\n"
        "    raise AssertionError('models import guard did not raise RuntimeError')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_acyclic_check_does_not_flag_diamond_dag() -> None:
    """Diamond DAG edges must not be misclassified as directed cycles."""
    pairs = [
        ("A", "B"),
        ("A", "C"),
        ("B", "C"),
        ("A", "D"),
        ("B", "D"),
        ("C", "D"),
    ]
    assert _cycle_edges(pairs) == set()  # pyright: ignore[reportPrivateUsage]
    belief_types = {k: BELIEF_FACTUAL for k in ("A", "B", "C", "D")}
    # Use SUPPORTS (non-functional, acyclic) for diamond DAG checks.
    stats = find_edge_declaration_violations(
        belief_types,
        [(s, d, EDGE_SUPPORTS) for s, d in pairs],
    )
    assert stats.total == 0


def test_unknown_edge_type_flagged_as_declaration_violation() -> None:
    """Edges with undeclared types outside EDGE_TYPE_DECLARATIONS are flagged."""
    belief_types = {"A": BELIEF_FACTUAL, "B": BELIEF_FACTUAL}
    stats = find_edge_declaration_violations(
        belief_types,
        [("A", "B", "UNREGISTERED_EDGE")],
    )
    assert stats.total == 1
    assert stats.by_type == (("UNREGISTERED_EDGE", 1),)
    assert stats.violations[0].edge_type == "UNREGISTERED_EDGE"
    assert any("undeclared edge type" in r for r in stats.violations[0].reasons)


def test_find_edge_declaration_violations_covers_all_characteristics() -> None:
    """#2026: endpoint types, irreflexive, symmetric, asymmetric, functional, acyclic."""
    belief_types = {
        "A": BELIEF_FACTUAL,
        "B": BELIEF_FACTUAL,
        "C": BELIEF_FACTUAL,
        "D": BELIEF_FACTUAL,
        "E": BELIEF_FACTUAL,
        "BAD": "bogus_node_type",
    }
    edges = [
        # Self-loop SUPERSEDES
        ("A", "A", EDGE_SUPERSEDES),
        # 3-cycle SUPERSEDES: B -> C -> D -> B, plus non-cycle feed E -> B
        ("B", "C", EDGE_SUPERSEDES),
        ("C", "D", EDGE_SUPERSEDES),
        ("D", "B", EDGE_SUPERSEDES),
        ("E", "B", EDGE_SUPERSEDES),
        # CONTRADICTS higher id first
        ("z_id", "a_id", EDGE_CONTRADICTS),
        # CONTRADICTS lower id first (valid)
        ("a_id", "b_id", EDGE_CONTRADICTS),
        # Asymmetric violation on SUPPORTS (A <-> B)
        ("A", "B", EDGE_SUPPORTS),
        ("B", "A", EDGE_SUPPORTS),
        # Functional violation on TEMPORAL_NEXT (C -> B and C -> D)
        ("C", "B", EDGE_TEMPORAL_NEXT),
        ("C", "D", EDGE_TEMPORAL_NEXT),
        # Disallowed src type on CITES
        ("BAD", "A", EDGE_CITES),
    ]
    stats = find_edge_declaration_violations(belief_types, edges)
    counts = dict(stats.by_type)
    assert counts[EDGE_SUPERSEDES] == 4  # A->A and the 3-cycle (not E->B)
    assert counts[EDGE_CONTRADICTS] == 1  # z_id -> a_id only
    assert counts[EDGE_SUPPORTS] == 2
    assert counts[EDGE_TEMPORAL_NEXT] == 2
    assert counts[EDGE_CITES] == 1
    assert stats.total == 10
    assert stats.total_edges == len(edges)

    # Mutant (#2026 AC3): dropping acyclic misses the 3-cycle B->C->D->B.
    no_acyclic = {
        k: (replace(v, acyclic=False) if k == EDGE_SUPERSEDES else v)
        for k, v in EDGE_TYPE_DECLARATIONS.items()
    }
    mutated = find_edge_declaration_violations(
        belief_types, edges, declarations=no_acyclic
    )
    assert dict(mutated.by_type)[EDGE_SUPERSEDES] == 1


def test_doctor_reports_edge_violations_and_preserves_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#2026 AC2: self-loop SUPERSEDES, 3-cycle SUPERSEDES, higher-first CONTRADICTS."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("AELFRICE_USER_DB", str(tmp_path / "user.db"))

    clean_db = tmp_path / "clean.db"
    s_clean = MemoryStore(str(clean_db))
    for bid in ("A", "B", "C", "D", "a_node", "z_node"):
        s_clean.insert_belief(_mk(bid))
    s_clean.insert_edge(Edge(src="a_node", dst="z_node", type=EDGE_CONTRADICTS, weight=1.0))
    s_clean.close()

    dirty_db = tmp_path / "dirty.db"
    s_dirty = MemoryStore(str(dirty_db))
    for bid in ("A", "B", "C", "D", "a_node", "z_node"):
        s_dirty.insert_belief(_mk(bid))
    s_dirty.close()

    # Seed violations directly in SQLite (insert_edge prevents self-loops/cycles).
    conn = sqlite3.connect(str(dirty_db))
    try:
        conn.executemany(
            "INSERT INTO edges (src, dst, type, weight) VALUES (?, ?, ?, ?)",
            [
                ("A", "A", EDGE_SUPERSEDES, 1.0),
                ("B", "C", EDGE_SUPERSEDES, 1.0),
                ("C", "D", EDGE_SUPERSEDES, 1.0),
                ("D", "B", EDGE_SUPERSEDES, 1.0),
                ("z_node", "a_node", EDGE_CONTRADICTS, 1.0),
            ],
        )
        conn.commit()
    finally:
        conn.close()

    stats = diagnose_edge_declarations(str(dirty_db))
    assert stats is not None
    assert stats.total == 5
    assert dict(stats.by_type) == {EDGE_SUPERSEDES: 4, EDGE_CONTRADICTS: 1}

    monkeypatch.setenv("AELFRICE_DB", str(clean_db))
    out_clean = io.StringIO()
    rc_clean = cli.main(["doctor", "--project-root", str(tmp_path)], out=out_clean)

    monkeypatch.setenv("AELFRICE_DB", str(dirty_db))
    out_dirty = io.StringIO()
    rc_dirty = cli.main(["doctor", "--project-root", str(tmp_path)], out=out_dirty)

    assert rc_dirty == rc_clean == 0
    assert "none of 1 edge(s) break their declaration" in out_clean.getvalue()

    rendered = out_dirty.getvalue()
    assert "edge declarations:" in rendered
    assert "5 of 5 edge(s) break their declaration:" in rendered
    assert "SUPERSEDES: 4" in rendered
    assert "CONTRADICTS: 1" in rendered
    assert "SUPERSEDES A -> A" in rendered
    assert "SUPERSEDES B -> C" in rendered
    assert "SUPERSEDES C -> D" in rendered
    assert "SUPERSEDES D -> B" in rendered
    assert "CONTRADICTS z_node -> a_node" in rendered


# ---------------------------------------------------------------------------
# #2027: edge_log, CITES candidate writer, and POTENTIALLY_STALE move
# ---------------------------------------------------------------------------


def test_ingest_writes_cites_log_applied_zero_and_no_edge(tmp_path: Path) -> None:
    """#2027 AC1 & Mutant 1: CITES goes to edge_log (applied=0), never edges."""
    db = tmp_path / "memory.db"
    store = MemoryStore(str(db))
    try:
        assert ingest_turn(
            store,
            "SQLite WAL mode allows concurrent readers.",
            "user",
            session_id="s1",
            created_at="2026-01-01T00:00:00Z",
        ) == 1
        target_id = derive_belief_id(
            "SQLite WAL mode allows concurrent readers.", "user"
        )
        assert len(target_id) == 16

        assert ingest_turn(
            store,
            f"The compaction change relies on {target_id} for lock safety.",
            "user",
            session_id="s1",
            created_at="2026-01-01T00:01:00Z",
        ) == 1
        src_id = derive_belief_id(
            f"The compaction change relies on {target_id} for lock safety.",
            "user",
        )

        # No CITES edge in edges table.
        assert store.get_edge(src_id, target_id, EDGE_CITES) is None
        cites_edges = store._conn.execute(  # pyright: ignore[reportPrivateUsage]
            "SELECT COUNT(*) FROM edges WHERE type = ?", (EDGE_CITES,)
        ).fetchone()[0]
        assert cites_edges == 0

        # One row in edge_log with applied=0.
        rows = store.list_edge_log(type_=EDGE_CITES)
        assert len(rows) == 1
        row = rows[0]
        assert row.src == src_id
        assert row.dst == target_id
        assert row.type == EDGE_CITES
        assert row.applied is False

        raw_applied = store._conn.execute(  # pyright: ignore[reportPrivateUsage]
            "SELECT applied FROM edge_log WHERE src = ? AND dst = ? AND type = ?",
            (src_id, target_id, EDGE_CITES),
        ).fetchone()[0]
        assert raw_applied == 0
    finally:
        store.close()


def test_cites_rule_filters_tokens_self_retired_and_phantoms(tmp_path: Path) -> None:
    """#2027: whole-token 16-hex, distinct ends, active, non-phantom checks."""
    db = tmp_path / "memory.db"
    store = MemoryStore(str(db))
    try:
        active_id = "0123456789abcdef"
        retired_id = "fedcba9876543210"
        phantom_id = "1111222233334444"
        phantom_src_id = "5555666677778888"

        store.insert_belief(_mk(active_id, "Active target belief."))
        store.insert_belief(_mk(retired_id, "Retired target belief."))
        store.soft_delete_belief(retired_id)
        store.insert_belief(
            _mk(
                phantom_id,
                "Phantom target belief.",
                btype=BELIEF_SPECULATIVE,
                origin=ORIGIN_SPECULATIVE,
            )
        )
        store.insert_belief(
            _mk(
                phantom_src_id,
                f"Phantom citing {active_id}.",
                btype=BELIEF_SPECULATIVE,
                origin=ORIGIN_SPECULATIVE,
            )
        )

        # Non-whole tokens must not match.
        assert extract_cites_target_ids(
            f"foo_{active_id} {active_id}abcd {active_id[:15]} 0x{active_id}"
        ) == ()
        assert extract_cites_target_ids(
            f"See ({active_id.upper()}) and {active_id}."
        ) == (active_id,)

        # Phantom source writes nothing.
        assert log_cites_candidates(store, phantom_src_id) == 0

        # Source citing self, retired target, phantom target, embedded token, and active target.
        src_text = (
            f"Ref {retired_id}, phantom {phantom_id}, embedded x{active_id}y, "
            f"and real {active_id}."
        )
        # Predict deterministic self id and include it in text via another turn.
        self_text = "Self citing sentence."
        self_id = derive_belief_id(self_text, "user")
        turns_file = tmp_path / "turns.jsonl"
        turns_file.write_text(
            "\n".join([
                json.dumps({
                    "role": "user",
                    "text": src_text,
                    "session_id": "s2",
                    "ts": "2026-01-02T00:00:00Z",
                }),
                json.dumps({
                    "role": "user",
                    "text": f"Self token {derive_belief_id('placeholder', 'transcript')}.",
                    "session_id": "s2",
                    "ts": "2026-01-02T00:01:00Z",
                }),
            ]) + "\n",
            encoding="utf-8",
        )
        ingest_jsonl(store, turns_file)

        # Check explicit self-loop rejection via log_cites_candidates directly.
        self_citing_id = "aaaa0000bbbb1111"
        store.insert_belief(_mk(self_citing_id, f"This cites {self_citing_id} and {active_id}."))
        assert log_cites_candidates(store, self_citing_id) == 1

        logged = {(r.src, r.dst, r.applied) for r in store.list_edge_log(type_=EDGE_CITES)}
        assert logged == {
            (derive_belief_id(src_text, "transcript"), active_id, False),
            (self_citing_id, active_id, False),
        }
        assert self_id != ""
        # Zero CITES edges in edges table.
        assert store._conn.execute(  # pyright: ignore[reportPrivateUsage]
            "SELECT COUNT(*) FROM edges WHERE type = ?", (EDGE_CITES,)
        ).fetchone()[0] == 0
    finally:
        store.close()


def test_detect_stale_writes_edge_log_and_readers_match_pre_move(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#2027 AC2 & Mutant 2: --detect-stale writes edge_log, 0 edges rows, rerank & readers work."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("AELFRICE_USER_DB", str(tmp_path / "user.db"))

    db = tmp_path / "memory.db"
    monkeypatch.setenv("AELFRICE_DB", str(db))

    seed_id = "s" + "0" * 15
    older_id = "a" + "1" * 15
    newer_id = "b" + "2" * 15
    plain_id = "c" + "3" * 15

    store = MemoryStore(str(db))
    try:
        store.insert_belief(_mk(seed_id, "Database migration seed topic."))
        store.insert_belief(
            _mk(
                older_id,
                "BM25 retrieval is always fast",
                created_at="2026-01-01T00:00:00Z",
            )
        )
        store.insert_belief(
            _mk(
                newer_id,
                "BM25 retrieval is rarely fast",
                created_at="2026-02-01T00:00:00Z",
            )
        )
        store.insert_belief(_mk(plain_id, "Unrelated healthy control belief."))

        # Equal SUPPORTS paths from seed to older (stale target) and plain (control).
        store.insert_edge(Edge(src=seed_id, dst=older_id, type=EDGE_SUPPORTS, weight=1.0))
        store.insert_edge(Edge(src=seed_id, dst=plain_id, type=EDGE_SUPPORTS, weight=1.0))
    finally:
        store.close()

    out = io.StringIO()
    rc = cli.main(["doctor", "--detect-stale"], out=out)
    assert rc == 0

    store = MemoryStore(str(db))
    try:
        # Zero POTENTIALLY_STALE rows in edges table.
        stale_in_edges = store._conn.execute(  # pyright: ignore[reportPrivateUsage]
            "SELECT COUNT(*) FROM edges WHERE type = ?", (EDGE_POTENTIALLY_STALE,)
        ).fetchone()[0]
        assert stale_in_edges == 0

        # One POTENTIALLY_STALE row in edge_log (newer -> older, applied=0).
        log_rows = store.list_edge_log(type_=EDGE_POTENTIALLY_STALE)
        assert len(log_rows) == 1
        assert (log_rows[0].src, log_rows[0].dst, log_rows[0].applied) == (
            newer_id,
            older_id,
            False,
        )

        # Rerank via expand_bfs matches pre-move demotion.
        seed = store.get_belief(seed_id)
        assert seed is not None
        raw = {h.belief.id: h.score for h in expand_bfs([seed], store, rerank=False)}
        reranked_hops = expand_bfs([seed], store)
        reranked = {h.belief.id: h.score for h in reranked_hops}
        assert raw[older_id] == pytest.approx(raw[plain_id])
        assert reranked[older_id] == pytest.approx(
            raw[older_id] * DEFAULT_STALE_PENALTY
        )
        assert reranked[plain_id] == pytest.approx(raw[plain_id])
        assert [h.belief.id for h in reranked_hops] == [plain_id, older_id]

        # Direct apply_edge_type_rerank matches expand_bfs reranked output.
        direct = apply_edge_type_rerank(
            expand_bfs([seed], store, rerank=False), store
        )
        assert [(h.belief.id, h.score) for h in direct] == [
            (h.belief.id, h.score) for h in reranked_hops
        ]

        # Other readers also read POTENTIALLY_STALE from edge_log.
        intro = build_report(store)
        by_id = {b.id: b for g in intro.groups for b in g.beliefs}
        assert by_id[older_id].status == STATUS_STALE

        feats = compute_features(store)
        assert feats.edges_by_type[EDGE_POTENTIALLY_STALE] == 1
        # 2 SUPPORTS edges (seed->older, seed->plain) + 1 POTENTIALLY_STALE in edge_log across 4 beliefs.
        assert feats.edge_per_belief == pytest.approx(3.0 / 4.0)

        newer_b = store.get_belief(newer_id)
        older_b = store.get_belief(older_id)
        assert newer_b is not None and older_b is not None
        dot = export_dot(
            [newer_b, older_b],
            [],
            store,
        )
        assert 'color="gray70"' in dot
        graph_doc = export_graph_json(
            [newer_b, older_b],
            [],
            store,
        )
        assert [
            (e["src"], e["dst"], e["type"])
            for e in graph_doc["edges"]
            if e["type"] == EDGE_POTENTIALLY_STALE
        ] == [(newer_id, older_id, EDGE_POTENTIALLY_STALE)]

        canvas_doc = export_canvas([newer_b, older_b], [], store)
        assert [
            (e["fromNode"], e["toNode"], e["label"])
            for e in canvas_doc["edges"]
            if e["label"] == EDGE_POTENTIALLY_STALE
        ] == [(newer_id, older_id, EDGE_POTENTIALLY_STALE)]

        vault = tmp_path / "vault"
        write_vault([newer_b], store, vault)
        note_text = next((vault / "aelfrice").glob("*.md")).read_text(encoding="utf-8")
        assert f"potentially_stale:\n  - \"[[{older_id[:12]}]]\"" in note_text

        # Direct insert_edge of POTENTIALLY_STALE is refused.
        with pytest.raises(ValueError, match="edge_log"):
            store.insert_edge(
                Edge(src=newer_id, dst=plain_id, type=EDGE_POTENTIALLY_STALE, weight=1.0)
            )
    finally:
        store.close()

    # Statusline reads ?=1 from edge_log.
    assert statusline._count_badges(env={}, db_path_fn=lambda: db) == "aelf L0=0 L1=4 ?=1"  # pyright: ignore[reportPrivateUsage]


def test_legacy_potentially_stale_in_edges_migrates_to_edge_log(tmp_path: Path) -> None:
    """Pre-move POTENTIALLY_STALE rows in `edges` move into `edge_log` cleanly."""
    db = tmp_path / "legacy.db"
    s = MemoryStore(str(db))
    s.insert_belief(_mk("a1"))
    s.insert_belief(_mk("b1"))
    s.close()

    conn = sqlite3.connect(str(db))
    conn.execute(
        "INSERT INTO edges (src, dst, type, weight) VALUES (?, ?, ?, ?)",
        ("a1", "b1", EDGE_POTENTIALLY_STALE, 1.0),
    )
    conn.commit()
    conn.close()

    s2 = MemoryStore(str(db))
    try:
        s2.ensure_edge_log()
        assert s2._conn.execute(  # pyright: ignore[reportPrivateUsage]
            "SELECT COUNT(*) FROM edges WHERE type = ?", (EDGE_POTENTIALLY_STALE,)
        ).fetchone()[0] == 0
        row = s2.get_edge_log("a1", "b1", EDGE_POTENTIALLY_STALE)
        assert row is not None
        assert row.applied is False
    finally:
        s2.close()


def test_migrate_moves_legacy_stale_when_target_already_has_legacy_row(
    tmp_path: Path,
) -> None:
    """Target legacy POTENTIALLY_STALE rows migrate into edge_log instead of staying in edges."""
    legacy_db = tmp_path / "legacy_src.db"
    target_db = tmp_path / "target.db"

    for db in (legacy_db, target_db):
        s = MemoryStore(str(db))
        s.insert_belief(_mk("a1", "Fact A one in legacy migration"))
        s.insert_belief(_mk("b1", "Fact B one in legacy migration"))
        s.close()
        with sqlite3.connect(str(db)) as conn:
            conn.execute(
                "INSERT INTO edges (src, dst, type, weight) VALUES (?, ?, ?, ?)",
                ("a1", "b1", EDGE_POTENTIALLY_STALE, 1.0),
            )
            conn.commit()

    migrate(
        legacy_path=legacy_db,
        target_path=target_db,
        project_root=tmp_path,
        copy_all=True,
        apply=True,
    )
    target = MemoryStore(str(target_db))
    try:
        assert target._conn.execute(  # pyright: ignore[reportPrivateUsage]
            "SELECT COUNT(*) FROM edges WHERE type = ?", (EDGE_POTENTIALLY_STALE,)
        ).fetchone()[0] == 0
        row = target.get_edge_log("a1", "b1", EDGE_POTENTIALLY_STALE)
        assert row is not None
        assert row.applied is False
    finally:
        target.close()


def test_readers_fall_back_to_legacy_edges_even_after_edge_log_created(
    tmp_path: Path,
) -> None:
    """Readers include unmigrated edges.POTENTIALLY_STALE rows without double-counting."""
    db = tmp_path / "mixed.db"
    s = MemoryStore(str(db))
    s.insert_belief(_mk("src1", "Newer source belief"))
    s.insert_belief(_mk("dst1", "Older target belief"))
    # Create empty edge_log first (e.g. via CITES write), then close and
    # simulate an unmigrated legacy POTENTIALLY_STALE row remaining in `edges`.
    s.ensure_edge_log()
    s.close()

    with sqlite3.connect(str(db)) as conn:
        conn.execute(
            "INSERT INTO edges (src, dst, type, weight) VALUES (?, ?, ?, ?)",
            ("src1", "dst1", EDGE_POTENTIALLY_STALE, 1.0),
        )
        conn.commit()

    ro = MemoryStore(str(db), read_only=True)
    try:
        assert ro.has_edge_log_type(EDGE_POTENTIALLY_STALE)
        assert len(ro.edge_log_to("dst1", type_=EDGE_POTENTIALLY_STALE)) == 1
        assert len(ro.edge_log_from("src1", type_=EDGE_POTENTIALLY_STALE)) == 1
        assert ro.count_edge_log_by_type(EDGE_POTENTIALLY_STALE) == {
            EDGE_POTENTIALLY_STALE: 1,
        }
        feats = compute_features(ro)
        assert feats.edges_by_type[EDGE_POTENTIALLY_STALE] == 1
        assert feats.edge_per_belief == pytest.approx(0.5)
        b_dst = ro.get_belief("dst1")
        assert b_dst is not None
        reranked = apply_edge_type_rerank(
            [ScoredHop(belief=b_dst, score=1.0, depth=1, path=["SUPPORTS"])],
            ro,
        )
        assert reranked[0].score == pytest.approx(DEFAULT_STALE_PENALTY)
    finally:
        ro.close()

    assert statusline._count_badges(env={}, db_path_fn=lambda: db) == "aelf L0=0 L1=2 ?=1"  # pyright: ignore[reportPrivateUsage]


def test_delete_edge_delete_edges_by_type_and_commit_triple_cleanup_include_edge_log() -> None:
    """Edge deletion and commit-triple backup/restore include matching edge_log rows."""
    s = MemoryStore(":memory:")
    try:
        for bid in ("b1", "b2", "b3"):
            s.insert_belief(_mk(bid, f"Belief text {bid}"))
        assert s.record_edge_log("b1", "b2", EDGE_POTENTIALLY_STALE, weight=1.0)
        assert s.record_edge_log("b2", "b3", EDGE_POTENTIALLY_STALE, weight=1.0)
        assert s.record_edge_log("b1", "b3", EDGE_CITES, weight=1.0, applied=False)

        s.delete_edge("b1", "b2", EDGE_POTENTIALLY_STALE)
        assert s.get_edge_log("b1", "b2", EDGE_POTENTIALLY_STALE) is None
        assert s.get_edge_log("b2", "b3", EDGE_POTENTIALLY_STALE) is not None

        # Commit-triple cleanup snapshots & removes incident edge_log rows, and restore recovers them.
        s.backup_and_delete_commit_triple_rows(
            edge_keys=[("b1", "b3", EDGE_CITES)],
            belief_ids=["b2"],
        )
        assert s.get_edge_log("b2", "b3", EDGE_POTENTIALLY_STALE) is None
        assert s.get_edge_log("b1", "b3", EDGE_CITES) is None

        s.restore_commit_triple_cleanup()
        assert s.get_edge_log("b2", "b3", EDGE_POTENTIALLY_STALE) is not None
        assert s.get_edge_log("b1", "b3", EDGE_CITES) is not None

        removed = s.delete_edges_by_type(EDGE_POTENTIALLY_STALE)
        assert removed == 1
        assert not s.has_edge_log_type(EDGE_POTENTIALLY_STALE)
        assert s.has_edge_log_type(EDGE_CITES)
    finally:
        s.close()


def test_record_edge_log_generation_endpoint_check_and_stale_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """record_edge_log bumps generations on stale writes, rejects deleted endpoints, and avoids overcount."""
    s = MemoryStore(":memory:")
    try:
        s.insert_belief(_mk("n1", "The deploy service port is 8080 only", created_at="2026-01-01T00:00:00Z"))
        s.insert_belief(_mk("n2", "The deploy service port is never 8080 now", created_at="2026-01-02T00:00:00Z"))
        gen0 = s.store_generation()
        sgen0 = s.struct_generation()

        # Applied=False CITES candidate does not invalidate caches.
        assert s.record_edge_log("n2", "n1", EDGE_CITES, applied=False)
        assert s.store_generation() == gen0
        assert s.struct_generation() == sgen0

        # Missing or soft-deleted endpoint refused when require_endpoints=True.
        assert not s.record_edge_log("n2", "missing999", EDGE_POTENTIALLY_STALE, require_endpoints=True)
        s.insert_belief(_mk("gone1", "Temporary retired belief"))
        s.soft_delete_belief("gone1")
        assert not s.record_edge_log("n2", "gone1", EDGE_POTENTIALLY_STALE, require_endpoints=True)

        # POTENTIALLY_STALE bumps both generations & invalidates caches.
        invalidated: list[bool] = []
        struct_invalidated: list[bool] = []
        s.add_invalidation_callback(lambda: invalidated.append(True))
        s.add_structural_invalidation_callback(lambda: struct_invalidated.append(True))
        assert s.record_edge_log("n2", "n1", EDGE_POTENTIALLY_STALE, require_endpoints=True)
        assert s.store_generation() > gen0
        assert s.struct_generation() > sgen0
        assert invalidated == [True]
        assert struct_invalidated == [True]

        # When record_edge_log returns False (e.g. concurrent winner), n_edges_written stays 0.
        s.delete_edges_by_type(EDGE_POTENTIALLY_STALE)

        def _deny_insert(*_args: object, **_kwargs: object) -> bool:
            return False

        monkeypatch.setattr(s, "record_edge_log", _deny_insert)
        rep = write_potentially_stale_edges(s, jaccard_min=0.1, confidence_min=0.9)
        assert rep.n_sub_confidence >= 1
        assert rep.n_edges_written == 0
    finally:
        s.close()


@pytest.mark.timeout(30)
def test_store_split_copies_edge_log_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """aelf store split --apply copies edge_log rows (CITES & POTENTIALLY_STALE)."""
    monkeypatch.delenv("AELFRICE_DB", raising=False)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setattr(db_paths, "DEFAULT_DB_DIR", home / ".aelfrice")
    db_paths.clear_git_common_dir_cache()

    repo = (tmp_path / "repo").resolve()
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True, timeout=20)
    sub = repo / "sub"
    sub.mkdir()
    (sub / ".aelfrice.toml").write_text('[store]\npath = ".aelfrice/store"\n', encoding="utf-8")
    (sub / "note.md").write_text("note\n", encoding="utf-8")

    src_db = repo / ".git" / "aelfrice" / "memory.db"
    src_db.parent.mkdir(parents=True, exist_ok=True)
    s = MemoryStore(str(src_db))
    ts = "2026-01-01T00:00:00Z"
    try:
        s.insert_onboard_session(
            OnboardSession(
                session_id="s1",
                repo_path=str(repo),
                state=ONBOARD_STATE_COMPLETED,
                candidates_json="[]",
                created_at=ts,
                completed_at=ts,
            )
        )
        log1 = s.record_ingest(
            source_kind=INGEST_SOURCE_FILESYSTEM,
            source_path="doc:sub/note.md:p0",
            raw_text="The alpha parser validates configuration files cleanly before startup.",
            session_id="s1",
            ts=ts,
            raw_meta={"call_site": CORROBORATION_SOURCE_FILESYSTEM_INGEST},
        )
        log2 = s.record_ingest(
            source_kind=INGEST_SOURCE_FILESYSTEM,
            source_path="doc:sub/note.md:p1",
            raw_text="The beta loader reads environment overrides deterministically at boot.",
            session_id="s1",
            ts=ts,
            raw_meta={"call_site": CORROBORATION_SOURCE_FILESYSTEM_INGEST},
        )
        run_worker(s)
        entry1 = s.get_ingest_log_entry(log1)
        entry2 = s.get_ingest_log_entry(log2)
        assert entry1 is not None and entry2 is not None
        b1_id = cast("list[str]", entry1["derived_belief_ids"])[0]
        b2_id = cast("list[str]", entry2["derived_belief_ids"])[0]
        assert s.record_edge_log(b2_id, b1_id, EDGE_POTENTIALLY_STALE, ts=ts)
        assert s.record_edge_log(b1_id, b2_id, EDGE_CITES, applied=False, ts=ts)
    finally:
        s.close()

    report = split_store(repo, apply=True)
    assert not report.failed
    assert len(report.targets) == 1
    assert report.targets[0].copied["beliefs"] == 2
    assert report.targets[0].copied["edge_log"] == 2

    target = MemoryStore(str(sub / ".aelfrice" / "store" / "memory.db"))
    try:
        stale = target.get_edge_log(b2_id, b1_id, EDGE_POTENTIALLY_STALE)
        cites = target.get_edge_log(b1_id, b2_id, EDGE_CITES)
        assert stale is not None and not stale.applied
        assert cites is not None and not cites.applied
        assert target._conn.execute(  # pyright: ignore[reportPrivateUsage]
            "SELECT COUNT(*) FROM edges WHERE type IN (?, ?)",
            (EDGE_POTENTIALLY_STALE, EDGE_CITES),
        ).fetchone()[0] == 0
    finally:
        target.close()
