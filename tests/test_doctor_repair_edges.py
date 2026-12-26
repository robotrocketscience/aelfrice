"""Tests for `aelf doctor --repair-edges` (#2026, KG_SCHEMA_CORE D6)."""
from __future__ import annotations

import hashlib
import io
import json
import os
import sqlite3
from collections.abc import Sequence
from pathlib import Path

import pytest

from aelfrice import cli
from aelfrice.doctor import (
    EdgeRepairReport,
    diagnose_edge_declarations,
    format_edge_repair_report,
    repair_edge_declarations,
)
from aelfrice.models import (
    BELIEF_FACTUAL,
    EDGE_CITES,
    EDGE_CONTRADICTS,
    EDGE_DERIVED_FROM,
    EDGE_RELATES_TO,
    EDGE_RESOLVES,
    EDGE_SUPERSEDES,
    EDGE_SUPPORTS,
    EDGE_TEMPORAL_NEXT,
    EDGE_WRITER_ONBOARD,
    LOCK_NONE,
    ORIGIN_AGENT_INFERRED,
    Belief,
)
from aelfrice.store import MemoryStore

pytestmark = pytest.mark.timeout(30)


def _mk(
    bid: str,
    *,
    created_at: str = "2026-01-01T00:00:00Z",
    btype: str = BELIEF_FACTUAL,
) -> Belief:
    text = f"belief content for {bid}"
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
        origin=ORIGIN_AGENT_INFERRED,
    )


def _seed_store(
    db_path: Path,
    beliefs: Sequence[Belief],
    raw_edges: Sequence[tuple[str, str, str, float, str | None, str | None]],
) -> None:
    store = MemoryStore(str(db_path))
    try:
        for b in beliefs:
            store.insert_belief(b)
    finally:
        store.close()

    conn = sqlite3.connect(str(db_path))
    try:
        conn.executemany(
            "INSERT INTO edges (src, dst, type, weight, anchor_text, writer) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            raw_edges,
        )
        conn.commit()
    finally:
        conn.close()


def _read_edges(
    db_path: Path,
) -> dict[tuple[str, str, str], tuple[float, str | None, str | None]]:
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute(
            "SELECT src, dst, type, weight, anchor_text, writer FROM edges"
        ).fetchall()
    finally:
        conn.close()
    return {
        (str(src), str(dst), str(etype)): (
            float(weight),
            str(anchor) if anchor is not None else None,
            str(writer) if writer is not None else None,
        )
        for src, dst, etype, weight, anchor, writer in rows
    }


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_dry_run_leaves_db_byte_identical_and_read_only_safe(
    tmp_path: Path,
) -> None:
    db = tmp_path / "memory.db"
    _seed_store(
        db,
        [
            _mk("a", created_at="2026-01-01T00:00:00Z"),
            _mk("b", created_at="2026-01-01T00:01:00Z"),
        ],
        [
            ("a", "a", EDGE_DERIVED_FROM, 1.0, None, None),
            ("b", "a", "IMPLEMENTS", 1.0, None, None),
            ("b", "a", EDGE_CONTRADICTS, 0.9, "note", None),
        ],
    )
    before_bytes = _file_sha256(db)
    before_edges = _read_edges(db)

    os.chmod(db, 0o400)
    try:
        report = repair_edge_declarations(str(db), apply=False)
    finally:
        os.chmod(db, 0o600)

    assert report.applied is False
    assert report.total_edges_before == 3
    assert report.total_edges_after == 1
    assert report.violations_before == 3
    assert report.violations_after == 0
    assert report.self_loops_deleted == 1
    assert report.legacy_types_deleted == 1
    assert report.contradicts_canonicalized == 1
    assert report.contradicts_duplicates_deleted == 0
    assert report.cycle_edges_deleted == 0
    assert report.by_type_deleted == {
        EDGE_DERIVED_FROM: 1,
        "IMPLEMENTS": 1,
    }

    assert _file_sha256(db) == before_bytes
    assert _read_edges(db) == before_edges
    rendered = format_edge_repair_report(report)
    assert "dry-run; re-run with --apply" in rendered


def test_self_loops_deleted_on_irreflexive_types(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _seed_store(
        db,
        [
            _mk("n1", created_at="2026-01-01T00:00:00Z"),
            _mk("n2", created_at="2026-01-01T00:01:00Z"),
        ],
        [
            ("n1", "n1", EDGE_DERIVED_FROM, 1.0, None, None),
            ("n2", "n2", EDGE_TEMPORAL_NEXT, 0.8, None, None),
            ("n1", "n1", EDGE_CITES, 0.5, None, None),
            ("n2", "n2", EDGE_RELATES_TO, 0.3, None, None),
            ("n2", "n1", EDGE_DERIVED_FROM, 1.0, "valid", None),
        ],
    )

    report = repair_edge_declarations(str(db), apply=True)
    assert report.applied is True
    assert report.self_loops_deleted == 4
    assert report.total_edges_before == 5
    assert report.total_edges_after == 1
    assert report.violations_after == 0
    assert _read_edges(db) == {
        ("n2", "n1", EDGE_DERIVED_FROM): (1.0, "valid", None),
    }


def test_legacy_implements_and_tests_edges_deleted(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    _seed_store(
        db,
        [
            _mk("a", created_at="2026-01-01T00:00:00Z"),
            _mk("b", created_at="2026-01-01T00:01:00Z"),
        ],
        [
            ("a", "b", "IMPLEMENTS", 1.0, "impl", None),
            ("a", "a", "IMPLEMENTS", 1.0, None, None),
            ("b", "a", "TESTS", 0.7, "test", None),
            ("b", "a", EDGE_SUPPORTS, 1.0, "keep", None),
        ],
    )

    report = repair_edge_declarations(str(db), apply=True)
    assert report.legacy_types_deleted == 3
    assert report.self_loops_deleted == 0
    assert report.by_type_deleted == {"IMPLEMENTS": 2, "TESTS": 1}
    assert report.violations_before == 3
    assert report.violations_after == 0
    assert _read_edges(db) == {
        ("b", "a", EDGE_SUPPORTS): (1.0, "keep", None),
    }


def test_contradicts_canonicalization_flip_and_duplicate_merge(
    tmp_path: Path,
) -> None:
    db = tmp_path / "memory.db"
    _seed_store(
        db,
        [
            _mk("a"),
            _mk("b"),
            _mk("c"),
            _mk("d"),
            _mk("e"),
            _mk("f"),
        ],
        [
            # Case 1: only non-canonical (b, a) exists -> flip to (a, b)
            ("b", "a", EDGE_CONTRADICTS, 0.75, "flipped anchor", None),
            # Case 2: both (c, d) and (d, c) exist; (d, c) has higher weight,
            # non-empty anchor_text, and non-onboard writer -> merge into (c, d)
            ("c", "d", EDGE_CONTRADICTS, 0.4, None, EDGE_WRITER_ONBOARD),
            ("d", "c", EDGE_CONTRADICTS, 0.95, "from dup", None),
            # Case 3: both (e, f) and (f, e) exist; canonical (e, f) already has
            # higher weight and non-empty anchor_text -> keep canonical values
            ("e", "f", EDGE_CONTRADICTS, 0.9, "keep me", None),
            ("f", "e", EDGE_CONTRADICTS, 0.2, "ignore me", EDGE_WRITER_ONBOARD),
        ],
    )

    report = repair_edge_declarations(str(db), apply=True)
    assert report.contradicts_canonicalized == 1
    assert report.contradicts_duplicates_deleted == 2
    assert report.total_edges_before == 5
    assert report.total_edges_after == 3
    assert report.violations_before == 3
    assert report.violations_after == 0
    assert report.by_type_deleted == {EDGE_CONTRADICTS: 2}

    edges = _read_edges(db)
    assert edges == {
        ("a", "b", EDGE_CONTRADICTS): (0.75, "flipped anchor", None),
        ("c", "d", EDGE_CONTRADICTS): (0.95, "from dup", None),
        ("e", "f", EDGE_CONTRADICTS): (0.9, "keep me", None),
    }


@pytest.mark.parametrize(
    "edge_type",
    [EDGE_TEMPORAL_NEXT, EDGE_DERIVED_FROM, EDGE_SUPERSEDES, EDGE_SUPPORTS, EDGE_RESOLVES],
)
def test_reverse_pairs_and_cycles_broken_in_verified_chronological_direction(
    tmp_path: Path, edge_type: str,
) -> None:
    """Break cycles via newer -> older (natural for TEMPORAL_NEXT/DERIVED_FROM; tie-break heuristic for SUPERSEDES/RESOLVES/SUPPORTS)."""
    db = tmp_path / f"cycle_{edge_type}.db"
    # t1 < t2 < t3 < t4 (with mixed UTC offset on t3 to verify proper parsing)
    beliefs = [
        _mk("p_old", created_at="2026-01-01T00:00:00Z"),
        _mk("p_new", created_at="2026-01-01T00:05:00Z"),
        _mk("c1", created_at="2026-01-01T01:00:00Z"),
        _mk("c2", created_at="2026-01-01T02:00:00Z"),
        _mk("c3", created_at="2026-01-01T03:00:00Z"),
        _mk("d1", created_at="2026-01-02T01:00:00Z"),
        _mk("d2", created_at="2026-01-02T02:00:00Z"),
        _mk("d3", created_at="2026-01-01T22:00:00-05:00"),  # == 2026-01-02T03:00:00Z
        _mk("d4", created_at="2026-01-02T04:00:00Z"),
    ]
    raw_edges = [
        # 2-node reverse pair: valid is p_new -> p_old; inverted is p_old -> p_new
        ("p_new", "p_old", edge_type, 1.0, None, None),
        ("p_old", "p_new", edge_type, 1.0, None, None),
        # 3-node cycle: valid chain c3 -> c2 -> c1; inverted back-edge c1 -> c3
        ("c3", "c2", edge_type, 1.0, None, None),
        ("c2", "c1", edge_type, 1.0, None, None),
        ("c1", "c3", edge_type, 1.0, None, None),
        # 4-node cycle: valid chain d4 -> d3 -> d2 -> d1; inverted back-edge d1 -> d4
        ("d4", "d3", edge_type, 1.0, None, None),
        ("d3", "d2", edge_type, 1.0, None, None),
        ("d2", "d1", edge_type, 1.0, None, None),
        ("d1", "d4", edge_type, 1.0, None, None),
    ]
    _seed_store(db, beliefs, raw_edges)

    report = repair_edge_declarations(str(db), apply=True)
    assert report.cycle_edges_deleted == 3
    assert report.violations_after == 0
    assert report.by_type_deleted == {edge_type: 3}

    remaining = set(_read_edges(db).keys())
    assert remaining == {
        ("p_new", "p_old", edge_type),
        ("c3", "c2", edge_type),
        ("c2", "c1", edge_type),
        ("d4", "d3", edge_type),
        ("d3", "d2", edge_type),
        ("d2", "d1", edge_type),
    }
    stats = diagnose_edge_declarations(str(db))
    assert stats is not None and stats.total == 0


def test_nested_scc_and_equal_timestamp_determinism(tmp_path: Path) -> None:
    """Overlapping cycles (figure-8 SCC) and equal timestamps break deterministically."""
    db = tmp_path / "nested.db"
    beliefs = [
        _mk("a", created_at="2026-01-01T00:00:00Z"),
        _mk("b", created_at="2026-01-01T00:01:00Z"),
        _mk("c", created_at="2026-01-01T00:02:00Z"),
        _mk("d", created_at="2026-01-01T00:03:00Z"),
        # Equal-timestamp 3-cycle
        _mk("t1", created_at="2026-01-01T05:00:00Z"),
        _mk("t2", created_at="2026-01-01T05:00:00Z"),
        _mk("t3", created_at="2026-01-01T05:00:00Z"),
    ]
    raw_edges = [
        # Valid chain d -> c -> b -> a, plus two inverted back-edges a -> c and c -> d
        ("d", "c", EDGE_DERIVED_FROM, 1.0, None, None),
        ("c", "b", EDGE_DERIVED_FROM, 1.0, None, None),
        ("b", "a", EDGE_DERIVED_FROM, 1.0, None, None),
        ("a", "c", EDGE_DERIVED_FROM, 1.0, None, None),
        ("c", "d", EDGE_DERIVED_FROM, 1.0, None, None),
        # Equal-timestamp cycle t1 -> t2 -> t3 -> t1; largest (src, dst) is (t3, t1)
        ("t1", "t2", EDGE_DERIVED_FROM, 1.0, None, None),
        ("t2", "t3", EDGE_DERIVED_FROM, 1.0, None, None),
        ("t3", "t1", EDGE_DERIVED_FROM, 1.0, None, None),
    ]
    _seed_store(db, beliefs, raw_edges)

    report = repair_edge_declarations(str(db), apply=True)
    assert report.cycle_edges_deleted == 3
    assert report.violations_after == 0
    remaining = set(_read_edges(db).keys())
    assert remaining == {
        ("d", "c", EDGE_DERIVED_FROM),
        ("c", "b", EDGE_DERIVED_FROM),
        ("b", "a", EDGE_DERIVED_FROM),
        ("t1", "t2", EDGE_DERIVED_FROM),
        ("t2", "t3", EDGE_DERIVED_FROM),
    }


def test_temporal_next_functional_violation_keeps_closest_predecessor(
    tmp_path: Path,
) -> None:
    """Multiple outgoing TEMPORAL_NEXT edges trim to the closest earlier predecessor."""
    db = tmp_path / "functional.db"
    beliefs = [
        _mk("t1", created_at="2026-01-01T00:01:00Z"),
        _mk("t2", created_at="2026-01-01T00:02:00Z"),
        _mk("t3", created_at="2026-01-01T00:03:00Z"),
        _mk("t4", created_at="2026-01-01T00:04:00Z"),
    ]
    raw_edges = [
        ("t3", "t1", EDGE_TEMPORAL_NEXT, 0.8, None, None),
        ("t3", "t2", EDGE_TEMPORAL_NEXT, 0.8, None, None),
        ("t3", "t4", EDGE_TEMPORAL_NEXT, 0.8, None, None),
    ]
    _seed_store(db, beliefs, raw_edges)

    report = repair_edge_declarations(str(db), apply=True)
    assert report.functional_edges_deleted == 2
    assert report.violations_after == 0
    assert set(_read_edges(db).keys()) == {
        ("t3", "t2", EDGE_TEMPORAL_NEXT),
    }
    stats = diagnose_edge_declarations(str(db))
    assert stats is not None and stats.total == 0


def test_combined_all_violation_classes_repaired_to_zero_and_idempotent(
    tmp_path: Path,
) -> None:
    """Seed every violation class at once -> 0 violations after apply -> idempotent re-run."""
    db = tmp_path / "all_violations.db"
    beliefs = [
        _mk("a", created_at="2026-01-01T00:00:00Z"),
        _mk("b", created_at="2026-01-01T00:01:00Z"),
        _mk("c", created_at="2026-01-01T00:02:00Z"),
        _mk("d", created_at="2026-01-01T00:03:00Z"),
        _mk("z", created_at="2026-01-01T00:04:00Z"),
    ]
    raw_edges = [
        # Self-loops
        ("a", "a", EDGE_DERIVED_FROM, 1.0, None, None),
        ("b", "b", EDGE_TEMPORAL_NEXT, 0.8, None, None),
        # Legacy types
        ("a", "b", "IMPLEMENTS", 1.0, None, None),
        ("b", "c", "TESTS", 1.0, None, None),
        # CONTRADICTS flip + duplicate merge
        ("z", "a", EDGE_CONTRADICTS, 0.6, "z-a", None),
        ("b", "c", EDGE_CONTRADICTS, 0.5, None, None),
        ("c", "b", EDGE_CONTRADICTS, 0.85, "merged", None),
        # TEMPORAL_NEXT 3-cycle + functional excess
        ("c", "b", EDGE_TEMPORAL_NEXT, 0.8, None, None),
        ("b", "a", EDGE_TEMPORAL_NEXT, 0.8, None, None),
        ("a", "c", EDGE_TEMPORAL_NEXT, 0.8, None, None),
        ("c", "a", EDGE_TEMPORAL_NEXT, 0.8, None, None),
        # DERIVED_FROM reverse pair
        ("d", "c", EDGE_DERIVED_FROM, 1.0, None, None),
        ("c", "d", EDGE_DERIVED_FROM, 1.0, None, None),
        # SUPERSEDES 3-cycle
        ("d", "c", EDGE_SUPERSEDES, 1.0, None, None),
        ("c", "b", EDGE_SUPERSEDES, 1.0, None, None),
        ("b", "d", EDGE_SUPERSEDES, 1.0, None, None),
    ]
    _seed_store(db, beliefs, raw_edges)

    pre = diagnose_edge_declarations(str(db))
    assert pre is not None and pre.total > 0

    dry = repair_edge_declarations(str(db), apply=False)
    assert dry.applied is False
    assert dry.violations_before == pre.total
    assert dry.violations_after == 0

    applied = repair_edge_declarations(str(db), apply=True)
    assert applied.applied is True
    assert applied.violations_before == pre.total
    assert applied.violations_after == 0
    assert applied.self_loops_deleted == 2
    assert applied.legacy_types_deleted == 2
    assert applied.contradicts_canonicalized == 1
    assert applied.contradicts_duplicates_deleted == 1
    assert applied.cycle_edges_deleted == 3
    assert applied.functional_edges_deleted == 1
    assert (
        applied.total_edges_before - applied.total_edges_after
        == sum(applied.by_type_deleted.values())
    )

    post = diagnose_edge_declarations(str(db))
    assert post is not None
    assert post.total == 0
    assert post.total_edges == applied.total_edges_after

    # Check store_generation / struct_generation were bumped and stay stable on no-op.
    conn = sqlite3.connect(str(db))
    try:
        gen_after_first = dict(
            conn.execute(
                "SELECT key, value FROM schema_meta "
                "WHERE key IN ('store_generation', 'struct_generation')"
            ).fetchall()
        )
    finally:
        conn.close()

    # Second run is a clean idempotent no-op.
    second = repair_edge_declarations(str(db), apply=True)
    assert second == EdgeRepairReport(
        applied=True,
        total_edges_before=applied.total_edges_after,
        total_edges_after=applied.total_edges_after,
        violations_before=0,
        violations_after=0,
        self_loops_deleted=0,
        legacy_types_deleted=0,
        contradicts_canonicalized=0,
        contradicts_duplicates_deleted=0,
        cycle_edges_deleted=0,
        by_type_deleted={},
        functional_edges_deleted=0,
    )

    conn = sqlite3.connect(str(db))
    try:
        gen_after_second = dict(
            conn.execute(
                "SELECT key, value FROM schema_meta "
                "WHERE key IN ('store_generation', 'struct_generation')"
            ).fetchall()
        )
    finally:
        conn.close()
    assert gen_after_second == gen_after_first


def test_cli_doctor_repair_edges_dry_run_apply_json_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("AELFRICE_USER_DB", str(tmp_path / "user.db"))
    monkeypatch.setenv("AELFRICE_NO_AUTO_INSTALL", "1")
    monkeypatch.setenv("AELF_NO_UPDATE_CHECK", "1")

    # Missing store exits 1 and creates no file.
    missing_db = tmp_path / "missing.db"
    monkeypatch.setenv("AELFRICE_DB", str(missing_db))
    out_missing = io.StringIO()
    rc_missing = cli.main(["doctor", "--repair-edges"], out=out_missing)
    assert rc_missing == 1
    assert not missing_db.exists()

    # Combining with another doctor pass exits 2.
    db = tmp_path / "memory.db"
    _seed_store(
        db,
        [
            _mk("a", created_at="2026-01-01T00:00:00Z"),
            _mk("b", created_at="2026-01-01T00:01:00Z"),
        ],
        [
            ("a", "a", EDGE_DERIVED_FROM, 1.0, None, None),
            ("b", "a", EDGE_CONTRADICTS, 0.8, None, None),
            ("a", "b", "TESTS", 1.0, None, None),
        ],
    )
    monkeypatch.setenv("AELFRICE_DB", str(db))
    rc_conflict = cli.main(
        ["doctor", "--repair-edges", "--retire-relay-rows"], out=io.StringIO(),
    )
    assert rc_conflict == 2

    # Dry-run text output.
    out_dry = io.StringIO()
    rc_dry = cli.main(["doctor", "--repair-edges"], out=out_dry)
    assert rc_dry == 0
    assert "edge declaration repair (dry-run):" in out_dry.getvalue()
    assert "dry-run; re-run with --apply" in out_dry.getvalue()
    pre_check = diagnose_edge_declarations(str(db))
    assert pre_check is not None and pre_check.total == 3

    # Dry-run JSON output.
    out_json = io.StringIO()
    rc_json = cli.main(["doctor", "--repair-edges", "--json"], out=out_json)
    assert rc_json == 0
    payload = json.loads(out_json.getvalue())
    assert payload["applied"] is False
    assert payload["violations_before"] == 3
    assert payload["violations_after"] == 0
    assert payload["self_loops_deleted"] == 1
    assert payload["legacy_types_deleted"] == 1
    assert payload["contradicts_canonicalized"] == 1

    # Apply run.
    out_apply = io.StringIO()
    rc_apply = cli.main(["doctor", "--repair-edges", "--apply"], out=out_apply)
    assert rc_apply == 0
    assert "edge declaration repair (applied):" in out_apply.getvalue()
    assert "violations: 3 -> 0" in out_apply.getvalue()

    post_check = diagnose_edge_declarations(str(db))
    assert post_check is not None and post_check.total == 0

    # Follow-up apply prints "nothing to do."
    out_noop = io.StringIO()
    rc_noop = cli.main(["doctor", "--repair-edges", "--apply"], out=out_noop)
    assert rc_noop == 0
    assert "nothing to do." in out_noop.getvalue()


def test_minimal_legacy_schema_without_anchor_or_writer_columns(
    tmp_path: Path,
) -> None:
    """Repair works on older SQLite stores lacking anchor_text / writer columns."""
    db = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db))
    try:
        conn.execute(
            "CREATE TABLE beliefs (id TEXT PRIMARY KEY, type TEXT NOT NULL)"
        )
        conn.execute(
            "CREATE TABLE edges ("
            "src TEXT NOT NULL, dst TEXT NOT NULL, type TEXT NOT NULL, "
            "weight REAL NOT NULL, PRIMARY KEY (src, dst, type))"
        )
        conn.executemany(
            "INSERT INTO beliefs (id, type) VALUES (?, ?)",
            [("a", BELIEF_FACTUAL), ("b", BELIEF_FACTUAL)],
        )
        conn.executemany(
            "INSERT INTO edges (src, dst, type, weight) VALUES (?, ?, ?, ?)",
            [
                ("b", "a", EDGE_CONTRADICTS, 0.9),
                ("a", "b", EDGE_CONTRADICTS, 0.4),
                ("a", "a", EDGE_DERIVED_FROM, 1.0),
                ("a", "b", "IMPLEMENTS", 1.0),
            ],
        )
        conn.commit()
    finally:
        conn.close()

    report = repair_edge_declarations(str(db), apply=True)
    assert report.applied is True
    assert report.violations_after == 0
    assert report.self_loops_deleted == 1
    assert report.legacy_types_deleted == 1
    assert report.contradicts_duplicates_deleted == 1

    conn = sqlite3.connect(str(db))
    try:
        rows = conn.execute("SELECT src, dst, type, weight FROM edges").fetchall()
    finally:
        conn.close()
    assert rows == [("a", "b", EDGE_CONTRADICTS, 0.9)]


def test_all_undeclared_edge_types_deleted_including_potentially_stale_and_unknown(
    tmp_path: Path,
) -> None:
    """Pre-migration POTENTIALLY_STALE and arbitrary unknown undeclared types delete cleanly."""
    db = tmp_path / "undeclared.db"
    _seed_store(
        db,
        [
            _mk("a", created_at="2026-01-01T00:00:00Z"),
            _mk("b", created_at="2026-01-01T00:01:00Z"),
        ],
        [
            ("b", "a", "POTENTIALLY_STALE", 1.0, None, None),
            ("a", "b", "ELABORATES", 0.7, None, None),
            ("a", "b", "IMPLEMENTS", 1.0, None, None),
            ("b", "a", EDGE_DERIVED_FROM, 1.0, "keep", None),
        ],
    )

    report = repair_edge_declarations(str(db), apply=True)
    assert report.legacy_types_deleted == 3
    assert report.violations_before == 3
    assert report.violations_after == 0
    assert report.unrepaired_endpoint_type_violations == 0
    assert report.by_type_deleted == {
        "ELABORATES": 1,
        "IMPLEMENTS": 1,
        "POTENTIALLY_STALE": 1,
    }
    assert _read_edges(db) == {
        ("b", "a", EDGE_DERIVED_FROM): (1.0, "keep", None),
    }
    stats = diagnose_edge_declarations(str(db))
    assert stats is not None and stats.total == 0


def test_disallowed_endpoint_belief_type_preserved_and_reported_honestly(
    tmp_path: Path,
) -> None:
    """Belief with invalid `beliefs.type` is never deleted; remaining violation is reported."""
    db = tmp_path / "bad_endpoint_type.db"
    _seed_store(
        db,
        [
            _mk("ok", created_at="2026-01-01T00:00:00Z"),
            _mk("bad", created_at="2026-01-01T00:01:00Z"),
        ],
        [
            ("bad", "ok", EDGE_DERIVED_FROM, 1.0, None, None),
            ("ok", "ok", EDGE_DERIVED_FROM, 1.0, None, None),
        ],
    )
    # Seed a legacy/disallowed beliefs.type directly in SQLite.
    conn = sqlite3.connect(str(db))
    try:
        conn.execute("UPDATE beliefs SET type = 'legacy_kind' WHERE id = 'bad'")
        conn.commit()
    finally:
        conn.close()

    dry = repair_edge_declarations(str(db), apply=False)
    assert dry.self_loops_deleted == 1
    assert dry.violations_before == 2
    assert dry.violations_after == 1
    assert dry.unrepaired_endpoint_type_violations == 1
    dry_text = format_edge_repair_report(dry)
    assert "unrepaired endpoint belief-type violations: 1" in dry_text
    assert "retyping those beliefs directly" in dry_text

    applied = repair_edge_declarations(str(db), apply=True)
    assert applied.self_loops_deleted == 1
    assert applied.violations_after == 1
    assert applied.unrepaired_endpoint_type_violations == 1

    # Belief row and its edge remain intact.
    conn = sqlite3.connect(str(db))
    try:
        btype = conn.execute(
            "SELECT type FROM beliefs WHERE id = 'bad'"
        ).fetchone()[0]
    finally:
        conn.close()
    assert btype == "legacy_kind"
    assert ("bad", "ok", EDGE_DERIVED_FROM) in _read_edges(db)

    # Second dry-run on only the unrepaired endpoint violation does not say "nothing to do."
    followup = repair_edge_declarations(str(db), apply=False)
    followup_text = format_edge_repair_report(followup)
    assert "nothing to do." not in followup_text
    assert "no repairable edge-level violations found." in followup_text
    assert "retyping those beliefs directly" in followup_text


def test_mixed_endpoint_belief_type_and_edge_level_violations(
    tmp_path: Path,
) -> None:
    """Edge-level repairs (self-loop delete, CONTRADICTS flip) still run on invalid-type endpoints."""
    db = tmp_path / "mixed_endpoint.db"
    _seed_store(
        db,
        [
            _mk("a", created_at="2026-01-01T00:00:00Z"),
            _mk("z", created_at="2026-01-01T00:01:00Z"),
        ],
        [
            ("z", "z", EDGE_DERIVED_FROM, 1.0, None, None),
            ("z", "a", EDGE_CONTRADICTS, 0.8, "flip me", None),
        ],
    )
    conn = sqlite3.connect(str(db))
    try:
        conn.execute("UPDATE beliefs SET type = 'legacy_kind' WHERE id = 'z'")
        conn.commit()
    finally:
        conn.close()

    report = repair_edge_declarations(str(db), apply=True)
    assert report.self_loops_deleted == 1
    assert report.contradicts_canonicalized == 1
    assert report.total_edges_before == 2
    assert report.total_edges_after == 1
    assert report.violations_before == 2
    assert report.violations_after == 1
    assert report.unrepaired_endpoint_type_violations == 1

    # Self-loop removed, CONTRADICTS canonicalized to (a, z), both beliefs preserved.
    assert _read_edges(db) == {
        ("a", "z", EDGE_CONTRADICTS): (0.8, "flip me", None),
    }
    conn = sqlite3.connect(str(db))
    try:
        belief_types = dict(
            conn.execute("SELECT id, type FROM beliefs").fetchall()
        )
    finally:
        conn.close()
    assert belief_types == {"a": BELIEF_FACTUAL, "z": "legacy_kind"}

    post = diagnose_edge_declarations(str(db))
    assert post is not None
    assert post.total == 1
    assert post.violations[0].src == "a"
    assert post.violations[0].dst == "z"
    assert post.violations[0].edge_type == EDGE_CONTRADICTS
    assert post.violations[0].reasons == ("disallowed dst type 'legacy_kind'",)


def test_rollback_atomicity_on_mid_transaction_write_failure(
    tmp_path: Path,
) -> None:
    """Mid-transaction failure rolls back all edge changes and generation counters."""
    db = tmp_path / "rollback.db"
    _seed_store(
        db,
        [
            _mk("a", created_at="2026-01-01T00:00:00Z"),
            _mk("b", created_at="2026-01-01T00:01:00Z"),
        ],
        [
            ("a", "a", EDGE_DERIVED_FROM, 1.0, None, None),
            ("b", "a", "IMPLEMENTS", 1.0, None, None),
            ("b", "a", EDGE_CONTRADICTS, 0.8, None, None),
        ],
    )
    before_edges = _read_edges(db)
    conn = sqlite3.connect(str(db))
    try:
        before_gen = dict(
            conn.execute(
                "SELECT key, value FROM schema_meta "
                "WHERE key IN ('store_generation', 'struct_generation')"
            ).fetchall()
        )
        # Abort on deleting the second planned delete (`CONTRADICTS` flip delete),
        # AFTER `IMPLEMENTS` and self-loop deletes have already executed.
        conn.execute(
            "CREATE TRIGGER fail_on_contradicts_delete "
            "BEFORE DELETE ON edges "
            "WHEN OLD.type = 'CONTRADICTS' "
            "BEGIN SELECT RAISE(ABORT, 'simulated failure'); END"
        )
        conn.commit()
    finally:
        conn.close()

    with pytest.raises(sqlite3.IntegrityError, match="simulated failure"):
        repair_edge_declarations(str(db), apply=True)

    assert _read_edges(db) == before_edges
    conn = sqlite3.connect(str(db))
    try:
        after_gen = dict(
            conn.execute(
                "SELECT key, value FROM schema_meta "
                "WHERE key IN ('store_generation', 'struct_generation')"
            ).fetchall()
        )
    finally:
        conn.close()
    assert after_gen == before_gen


def test_dangling_endpoints_and_malformed_created_at_repaired_deterministically(
    tmp_path: Path,
) -> None:
    """Dangling belief ids and malformed/empty created_at values resolve to 0 violations."""
    db = tmp_path / "dangling_malformed.db"
    _seed_store(
        db,
        [
            _mk("valid_a", created_at="2026-01-01T00:00:00Z"),
            _mk("valid_b", created_at="2026-01-01T00:01:00Z"),
        ],
        [
            # Cycle involving a dangling belief id (`ghost`) and malformed timestamps
            ("valid_a", "valid_b", EDGE_DERIVED_FROM, 1.0, None, None),
            ("valid_b", "ghost", EDGE_DERIVED_FROM, 1.0, None, None),
            ("ghost", "valid_a", EDGE_DERIVED_FROM, 1.0, None, None),
            # Non-canonical CONTRADICTS referencing a dangling endpoint
            ("ghost_z", "ghost_a", EDGE_CONTRADICTS, 0.5, None, None),
        ],
    )
    conn = sqlite3.connect(str(db))
    try:
        conn.execute(
            "UPDATE beliefs SET created_at = 'not-a-timestamp' WHERE id = 'valid_a'"
        )
        conn.execute("UPDATE beliefs SET created_at = '' WHERE id = 'valid_b'")
        conn.commit()
    finally:
        conn.close()

    report = repair_edge_declarations(str(db), apply=True)
    assert report.cycle_edges_deleted == 1
    assert report.contradicts_canonicalized == 1
    assert report.violations_after == 0
    stats = diagnose_edge_declarations(str(db))
    assert stats is not None and stats.total == 0
    assert ("ghost_a", "ghost_z", EDGE_CONTRADICTS) in _read_edges(db)


def test_cli_doctor_repair_edges_handles_sqlite_error_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Corrupt or non-aelfrice SQLite DB returns exit 1 with stderr error and no traceback."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("AELFRICE_USER_DB", str(tmp_path / "user.db"))
    monkeypatch.setenv("AELFRICE_NO_AUTO_INSTALL", "1")
    monkeypatch.setenv("AELF_NO_UPDATE_CHECK", "1")

    corrupt_db = tmp_path / "corrupt.db"
    corrupt_db.write_bytes(b"definitely not a sqlite database file")
    monkeypatch.setenv("AELFRICE_DB", str(corrupt_db))

    out = io.StringIO()
    rc = cli.main(["doctor", "--repair-edges"], out=out)
    captured = capsys.readouterr()
    assert rc == 1
    assert "database error:" in captured.err
    assert "Traceback" not in captured.err
    assert out.getvalue() == ""

