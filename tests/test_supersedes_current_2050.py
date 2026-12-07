"""Tests for #2050: compute current belief from SUPERSEDES and guard cycles.

Covers all five acceptance criteria:
1. Multi-hop `is_current`, retiring intermediates, self-loops/cycles, and
   lock protection (`locked` reached only by `live locked`).
2. Same-class `_pick_winner` tie-break by lock before recency (`_by_lock`),
   plus refusal when a loser is locked and winner is unlocked.
3. `insert_edge` cycle guard for `SUPERSEDES`, `resolve_contradiction` /
   `aelf resolve` refusal (`refused: <a> <b> (<reason>)`, exit 0, no edge
   and no audit row, not listed on next run), and multi-hop settlement in
   both `find_unresolved_contradictions` and `wonder.dispatch.analyze_gaps`.
4. `aelf doctor` `supersession` section (cycle count, multi-superseded by
   current count, locked-reached-by-live-unlocked count) printed without
   changing exit code.
5. Explicit coverage for all four named mutants:
   - drop the lock check in `is_current`
   - break ties by recency before lock
   - skip the cycle check in `insert_edge`
   - make the doctor supersession count change the exit code
"""
from __future__ import annotations

import io
import sqlite3
from pathlib import Path

import pytest

from aelfrice import cli, contradiction
from aelfrice.contradiction import (
    auto_resolve_all_contradictions,
    find_unresolved_contradictions,
    is_current,
    resolve_contradiction,
)
from aelfrice.doctor import (
    SupersessionStats,
    diagnose,
    diagnose_supersession,
    format_report,
)
from aelfrice.models import (
    BELIEF_FACTUAL,
    EDGE_CONTRADICTS,
    EDGE_RESOLVES,
    EDGE_SUPERSEDES,
    EDGE_SUPPORTS,
    LOCK_NONE,
    LOCK_USER,
    ORIGIN_DOCUMENT_RECENT,
    ORIGIN_USER_STATED,
    ORIGIN_USER_TRANSCRIPT,
    ORIGIN_USER_VALIDATED,
    Belief,
    Edge,
)
from aelfrice.store import MemoryStore
from aelfrice.wonder.dispatch import analyze_gaps


def _mk(
    bid: str,
    *,
    content: str | None = None,
    lock: str = LOCK_NONE,
    origin: str = "unknown",
    created_at: str = "2026-08-05T00:00:00Z",
) -> Belief:
    return Belief(
        id=bid,
        content=content or f"greenhouse claim {bid}",
        content_hash=f"h_{bid}",
        alpha=1.0,
        beta=1.0,
        type=BELIEF_FACTUAL,
        lock_level=lock,
        locked_at="2026-08-05T01:00:00Z" if lock == LOCK_USER else None,
        created_at=created_at,
        last_retrieved_at=None,
        origin=origin,
    )


def _raw_edge(store: MemoryStore, src: str, dst: str, etype: str = EDGE_SUPERSEDES) -> None:
    store._conn.execute(  # type: ignore[attr-defined]
        "INSERT INTO edges (src, dst, type, weight) VALUES (?, ?, ?, 1.0)",
        (src, dst, etype),
    )
    store._commit_mutation()  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# AC1: is_current
# ---------------------------------------------------------------------------


def test_is_current_chain_and_retire_progression() -> None:
    """B SUPERSEDES A and C SUPERSEDES B: only C is current.
    Retiring B leaves A superseded; retiring C as well makes A current."""
    s = MemoryStore(":memory:")
    try:
        for bid in ("A", "B", "C"):
            s.insert_belief(_mk(bid))
        assert s.insert_edge(Edge(src="B", dst="A", type=EDGE_SUPERSEDES, weight=1.0))
        assert s.insert_edge(Edge(src="C", dst="B", type=EDGE_SUPERSEDES, weight=1.0))

        assert s.is_current("C") is True
        assert is_current(s, "C") is True
        assert s.is_current("B") is False
        assert s.is_current("A") is False

        s.soft_delete_belief("B")
        assert s.is_current("B") is False
        assert s.is_current("A") is False
        assert s.is_current("C") is True

        s.soft_delete_belief("C")
        assert s.is_current("C") is False
        assert s.is_current("A") is True
    finally:
        s.close()


def test_is_current_ignores_path_from_belief_back_to_itself() -> None:
    """A self-loop or cycle through retired nodes does not supersede `b`."""
    s = MemoryStore(":memory:")
    try:
        s.insert_belief(_mk("A"))
        s.insert_belief(_mk("B"))
        _raw_edge(s, "A", "A")
        assert s.is_current("A") is True

        _raw_edge(s, "A", "B")
        _raw_edge(s, "B", "A")
        # Both live: B reaches A, so A is not current.
        assert s.is_current("A") is False
        # Retire B: only A reaches A (through retired B), so A is current.
        s.soft_delete_belief("B")
        assert s.is_current("A") is True
        assert s.is_current("nonexistent") is False
    finally:
        s.close()


def test_is_current_locked_belief_only_reached_by_live_locked_belief() -> None:
    """Kills mutant: drop the lock check in `is_current`."""
    s = MemoryStore(":memory:")
    try:
        s.insert_belief(_mk("A", lock=LOCK_USER, origin=ORIGIN_USER_STATED))
        s.insert_belief(_mk("U", lock=LOCK_NONE, origin=ORIGIN_USER_STATED))
        _raw_edge(s, "U", "A")

        # Live unlocked U cannot supersede locked A.
        assert s.is_current("A") is True
        assert s.is_current("U") is True

        # A live locked belief reaching A (even through unlocked U) DOES supersede A.
        s.insert_belief(_mk("L", lock=LOCK_USER, origin=ORIGIN_USER_STATED))
        assert s.insert_edge(Edge(src="L", dst="U", type=EDGE_SUPERSEDES, weight=1.0))
        assert s.is_current("A") is False

        # Retiring L restores A as current (U is still live unlocked).
        s.soft_delete_belief("L")
        assert s.is_current("A") is True
    finally:
        s.close()


# ---------------------------------------------------------------------------
# AC2: _pick_winner breaks same-class tie by lock before recency + refusal
# ---------------------------------------------------------------------------


def test_same_class_tie_broken_by_lock_before_recency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kills mutant: break ties by recency before lock.

    With A locked and a newer unlocked B of the same class (user_stated),
    `aelf resolve` leaves A current, writes no edge B -> A, and uses `_by_lock`.
    """
    db = tmp_path / "memory.db"
    s = MemoryStore(str(db))
    try:
        s.insert_belief(_mk(
            "A", lock=LOCK_USER, origin=ORIGIN_USER_STATED,
            created_at="2026-08-01T00:00:00Z",
        ))
        s.insert_belief(_mk(
            "B", lock=LOCK_NONE, origin=ORIGIN_USER_STATED,
            created_at="2026-08-05T00:00:00Z",  # newer!
        ))
        s.insert_edge(Edge(src="A", dst="B", type=EDGE_CONTRADICTS, weight=1.0))
    finally:
        s.close()

    monkeypatch.setenv("AELFRICE_DB", str(db))
    out = io.StringIO()
    rc = cli.main(["resolve"], out=out)
    assert rc == 0
    assert "resolved: A supersedes B (user_stated_beats_user_stated_by_lock)" in out.getvalue()

    s2 = MemoryStore(str(db))
    try:
        assert s2.is_current("A") is True
        assert s2.is_current("B") is False
        assert s2.get_edge("A", "B", EDGE_SUPERSEDES) is not None
        assert s2.get_edge("B", "A", EDGE_SUPERSEDES) is None
        # Supersession writes no valid_to on the loser.
        b_row = s2.get_belief("B")
        assert b_row is not None and b_row.valid_to is None
    finally:
        s2.close()


def test_resolve_refuses_locked_loser_with_unlocked_winner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the tie-breaker ever returns an unlocked winner vs locked loser,
    `resolve_contradiction` refuses without writing edges or audit rows."""
    s = MemoryStore(":memory:")
    try:
        a = _mk("A", lock=LOCK_USER, origin=ORIGIN_USER_STATED)
        b = _mk("B", lock=LOCK_NONE, origin=ORIGIN_USER_STATED)
        s.insert_belief(a)
        s.insert_belief(b)
        s.insert_edge(Edge(src="A", dst="B", type=EDGE_CONTRADICTS, weight=1.0))

        monkeypatch.setattr(
            contradiction, "_pick_winner",
            lambda _a, _b: (b, a, "user_stated_beats_user_stated_by_recency"),
        )
        res = resolve_contradiction(s, "A", "B")
        assert res.refused_reason == "loser is locked"
        assert res.supersedes_created is False
        assert res.resolves_created is False
        assert res.audit_event_id is None
        assert s.get_edge("B", "A", EDGE_SUPERSEDES) is None
        assert s.get_edge("B", "A", EDGE_RESOLVES) is None
        assert s.count_feedback_events() == 0
    finally:
        s.close()


# ---------------------------------------------------------------------------
# AC3: cycle guard in insert_edge, resolve_contradiction, aelf resolve, finders
# ---------------------------------------------------------------------------


def test_insert_edge_refuses_supersedes_cycle() -> None:
    """Kills mutant: skip the cycle check in `insert_edge`."""
    s = MemoryStore(":memory:")
    try:
        for bid in ("A", "B", "C"):
            s.insert_belief(_mk(bid))
        assert s.insert_edge(Edge(src="B", dst="A", type=EDGE_SUPERSEDES, weight=1.0)) is True
        # 2-cycle refused
        assert s.insert_edge(Edge(src="A", dst="B", type=EDGE_SUPERSEDES, weight=1.0)) is False
        assert s.get_edge("A", "B", EDGE_SUPERSEDES) is None

        # 3-cycle refused
        assert s.insert_edge(Edge(src="C", dst="B", type=EDGE_SUPERSEDES, weight=1.0)) is True
        assert s.insert_edge(Edge(src="A", dst="C", type=EDGE_SUPERSEDES, weight=1.0)) is False
        assert s.get_edge("A", "C", EDGE_SUPERSEDES) is None

        # Non-SUPERSEDES cycle is still allowed
        assert s.insert_edge(Edge(src="A", dst="B", type=EDGE_SUPPORTS, weight=1.0)) is True
        assert s.insert_edge(Edge(src="B", dst="A", type=EDGE_SUPPORTS, weight=1.0)) is True
    finally:
        s.close()


def test_insert_edge_allows_supersedes_dag_diamond() -> None:
    """Two beliefs superseding a common target and one superseding the other is a DAG."""
    s = MemoryStore(":memory:")
    try:
        for bid in ("A", "B", "C"):
            s.insert_belief(_mk(bid))
        assert s.insert_edge(Edge(src="B", dst="A", type=EDGE_SUPERSEDES, weight=1.0)) is True
        assert s.insert_edge(Edge(src="C", dst="A", type=EDGE_SUPERSEDES, weight=1.0)) is True
        assert s.insert_edge(Edge(src="C", dst="B", type=EDGE_SUPERSEDES, weight=1.0)) is True
    finally:
        s.close()


def test_aelf_resolve_refuses_cycle_writes_nothing_and_not_listed_next_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC3: a pair whose SUPERSEDES edge would close a cycle prints `refused:`,
    writes no edge and no audit row, exits 0, and isn't listed on the next run."""
    db = tmp_path / "memory.db"
    s = MemoryStore(str(db))
    try:
        s.insert_belief(_mk("A", origin=ORIGIN_USER_VALIDATED))
        s.insert_belief(_mk("B", origin=ORIGIN_DOCUMENT_RECENT))
        s.insert_belief(_mk("C", origin=ORIGIN_USER_TRANSCRIPT))
        # Prior edge: B supersedes A.
        assert s.insert_edge(Edge(src="B", dst="A", type=EDGE_SUPERSEDES, weight=1.0)) is True
        # Two unresolved contradictions: (A, C) and (B, C).
        # Step 1 resolves (A, C) -> A supersedes C.
        # Step 2 tries (B, C) -> C beats B -> C -> B closes C -> B -> A -> C!
        s.insert_edge(Edge(src="A", dst="C", type=EDGE_CONTRADICTS, weight=1.0))
        s.insert_edge(Edge(src="B", dst="C", type=EDGE_CONTRADICTS, weight=1.0))
    finally:
        s.close()

    monkeypatch.setenv("AELFRICE_DB", str(db))
    out1 = io.StringIO()
    rc1 = cli.main(["resolve"], out=out1)
    assert rc1 == 0
    text1 = out1.getvalue()
    assert "resolved: A supersedes C (user_validated_beats_user_transcript)" in text1
    assert "refused: C B (" in text1

    s_mid = MemoryStore(str(db))
    try:
        assert s_mid.get_edge("A", "C", EDGE_SUPERSEDES) is not None
        assert s_mid.get_edge("C", "B", EDGE_SUPERSEDES) is None
        assert s_mid.get_edge("C", "B", EDGE_RESOLVES) is None
        # Only one audit row (for C losing to A), none for B.
        events = s_mid.list_feedback_events()
        assert [(e.belief_id, e.valence) for e in events] == [("C", 0.0)]
    finally:
        s_mid.close()

    # Next run: B -> A -> C settles (B, C), so nothing is listed.
    out2 = io.StringIO()
    rc2 = cli.main(["resolve"], out=out2)
    assert rc2 == 0
    assert out2.getvalue().strip() == "no unresolved contradictions"


def test_finders_treat_multihop_supersedes_path_as_settled() -> None:
    """Both `find_unresolved_contradictions` and `wonder.dispatch.analyze_gaps`
    skip a CONTRADICTS pair when either end reaches the other by a SUPERSEDES path."""
    s = MemoryStore(":memory:")
    try:
        s.insert_belief(_mk("A", content="aurora borealis protocol alpha"))
        s.insert_belief(_mk("B", content="unrelated bridge note"))
        s.insert_belief(_mk("C", content="aurora borealis protocol gamma"))
        s.insert_edge(Edge(src="C", dst="B", type=EDGE_SUPERSEDES, weight=1.0))
        s.insert_edge(Edge(src="B", dst="A", type=EDGE_SUPERSEDES, weight=1.0))
        s.insert_edge(Edge(src="A", dst="C", type=EDGE_CONTRADICTS, weight=1.0))

        assert find_unresolved_contradictions(s) == []
        assert auto_resolve_all_contradictions(s) == []

        ga = analyze_gaps(s, "aurora borealis")
        assert ga.unresolved_contradicts_pairs == ()
        assert not any(g.startswith("unresolved_contradictions:") for g in ga.gaps)
    finally:
        s.close()


# ---------------------------------------------------------------------------
# AC4: aelf doctor supersession section and unchanged exit code
# ---------------------------------------------------------------------------


def test_doctor_supersession_counts_all_three_cases(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    s = MemoryStore(str(db))
    try:
        for bid in ("A", "B", "C", "D", "E", "C1", "C2", "X", "U", "M", "L", "R", "L2"):
            lock = LOCK_USER if bid in ("L", "L2") else LOCK_NONE
            s.insert_belief(_mk(bid, lock=lock))
        # 1) Stored 3-cycle A -> B -> C -> A, plus non-cycle D -> A and C -> E.
        _raw_edge(s, "A", "B")
        _raw_edge(s, "B", "C")
        _raw_edge(s, "C", "A")
        _raw_edge(s, "D", "A")
        _raw_edge(s, "C", "E")
        # 2) Two current beliefs C1, C2 directly superseding X.
        _raw_edge(s, "C1", "X")
        _raw_edge(s, "C2", "X")
        # 3) Live unlocked U reaches locked L via M; retired R reaches L2 (does not count).
        _raw_edge(s, "U", "M")
        _raw_edge(s, "M", "L")
        _raw_edge(s, "R", "L2")
        s.soft_delete_belief("R")
    finally:
        s.close()

    stats = diagnose_supersession(str(db))
    assert stats == SupersessionStats(
        cycle_beliefs=3,
        multi_superseded_beliefs=1,
        locked_reached_by_unlocked=1,
    )

    report = diagnose(
        user_settings=tmp_path / "missing-user.json",
        project_root=tmp_path / "missing-project",
        store_path=str(db),
    )
    rendered = format_report(report)
    assert "supersession:" in rendered
    assert "beliefs on a stored SUPERSEDES cycle: 3" in rendered
    assert "beliefs superseded directly by two or more current beliefs: 1" in rendered
    assert "locked beliefs reached by a live unlocked belief: 1" in rendered


def test_doctor_cli_prints_cycle_count_and_keeps_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC4 & Mutant 4: `aelf doctor` on a store holding a stored cycle prints
    the cycle count and exits as it would without it."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("AELFRICE_USER_DB", str(tmp_path / "user.db"))

    clean_db = tmp_path / "clean.db"
    s1 = MemoryStore(str(clean_db))
    s1.insert_belief(_mk("A"))
    s1.insert_belief(_mk("B"))
    s1.close()

    cycle_db = tmp_path / "cycle.db"
    s2 = MemoryStore(str(cycle_db))
    s2.insert_belief(_mk("A"))
    s2.insert_belief(_mk("B"))
    _raw_edge(s2, "A", "B")
    _raw_edge(s2, "B", "A")
    s2.close()

    monkeypatch.setenv("AELFRICE_DB", str(clean_db))
    out_clean = io.StringIO()
    rc_clean = cli.main(["doctor", "--project-root", str(tmp_path)], out=out_clean)

    monkeypatch.setenv("AELFRICE_DB", str(cycle_db))
    out_cycle = io.StringIO()
    rc_cycle = cli.main(["doctor", "--project-root", str(tmp_path)], out=out_cycle)

    assert rc_cycle == rc_clean == 0
    assert "beliefs on a stored SUPERSEDES cycle: 0" in out_clean.getvalue()
    assert "beliefs on a stored SUPERSEDES cycle: 2" in out_cycle.getvalue()


def test_resolve_and_insert_hold_write_lock_before_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#2050 B-3 regression: both `resolve_contradiction` and `insert_edge` hold
    the SQLite IMMEDIATE write lock before reading lock state or checking cycles."""
    db = tmp_path / "memory.db"
    s1 = MemoryStore(str(db))
    s2 = MemoryStore(str(db))
    try:
        s1.insert_belief(_mk("A", origin=ORIGIN_USER_STATED))
        s1.insert_belief(_mk("B", origin=ORIGIN_USER_STATED))
        s2._conn.execute("PRAGMA busy_timeout = 0")

        orig_get_belief = s1.get_belief
        lock_observed_in_resolve: list[bool] = []

        def spy_get_belief(bid: str) -> Belief | None:
            if not lock_observed_in_resolve:
                with pytest.raises(sqlite3.OperationalError):
                    s2._conn.execute("BEGIN IMMEDIATE")
                lock_observed_in_resolve.append(s1.transaction_open)
            return orig_get_belief(bid)

        monkeypatch.setattr(s1, "get_belief", spy_get_belief)
        res = resolve_contradiction(s1, "A", "B")
        assert res.supersedes_created is True
        assert lock_observed_in_resolve == [True]

        s1.insert_belief(_mk("C", origin=ORIGIN_USER_STATED))
        orig_reaches = s1.supersedes_reaches
        lock_observed_in_insert: list[bool] = []

        def spy_reaches(src: str, dst: str) -> bool:
            with pytest.raises(sqlite3.OperationalError):
                s2._conn.execute("BEGIN IMMEDIATE")
            lock_observed_in_insert.append(s1.transaction_open)
            return orig_reaches(src, dst)

        monkeypatch.setattr(s1, "supersedes_reaches", spy_reaches)
        assert s1.insert_edge(
            Edge(src="C", dst="A", type=EDGE_SUPERSEDES, weight=1.0),
        ) is True
        assert lock_observed_in_insert == [True]
    finally:
        s2.close()
        s1.close()


def test_superseded_belief_ids_aligns_with_is_current() -> None:
    """#2050 B-9: legacy unlocked->locked SUPERSEDES and retired superseders
    keep the target current in both `is_current` and `superseded_belief_ids`."""
    s = MemoryStore(":memory:")
    try:
        s.insert_belief(_mk("L", lock=LOCK_USER, origin=ORIGIN_USER_STATED))
        s.insert_belief(_mk("U", lock=LOCK_NONE, origin=ORIGIN_USER_STATED))
        s.insert_belief(_mk("R", lock=LOCK_NONE, origin=ORIGIN_USER_STATED))
        s.insert_belief(_mk("A", lock=LOCK_NONE, origin=ORIGIN_USER_STATED))
        _raw_edge(s, "U", "L")
        _raw_edge(s, "R", "A")
        s.soft_delete_belief("R")

        assert s.is_current("L") is True
        assert s.is_current("U") is True
        assert s.is_current("A") is True
        assert s.superseded_belief_ids(["L", "U", "A"]) == set()
    finally:
        s.close()
