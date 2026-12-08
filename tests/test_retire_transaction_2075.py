"""Tests for #2075: single-transaction retire + feedback in `aelf retire` and `aelf review`."""
from __future__ import annotations

import io
import sqlite3
from pathlib import Path

import pytest

from aelfrice import cli, review
from aelfrice.models import BELIEF_FACTUAL, LOCK_NONE, LOCK_USER, Belief
from aelfrice.store import MemoryStore


def _seed(db_path: Path, belief_id: str, *, lock_level: str = LOCK_NONE) -> None:
    store = MemoryStore(str(db_path))
    try:
        store.insert_belief(
            Belief(
                id=belief_id,
                content="Atomic retire and feedback must commit together.",
                content_hash=f"h_{belief_id}",
                alpha=1.0,
                beta=1.0,
                type=BELIEF_FACTUAL,
                lock_level=lock_level,
                locked_at="2026-01-01T00:00:00Z" if lock_level == LOCK_USER else None,
                created_at="2026-01-01T00:00:00Z",
                last_retrieved_at=None,
            ),
        )
    finally:
        store.close()


def _install_abort_on_feedback_insert(db_path: Path) -> None:
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            """
            CREATE TRIGGER abort_feedback_insert
            AFTER INSERT ON feedback_history
            BEGIN
                SELECT RAISE(ABORT, 'simulated second write failure');
            END;
            """
        )
        conn.commit()


def test_cmd_retire_preserves_source_and_valence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "memory.db"
    _seed(db_path, "b_retire_ok")
    monkeypatch.setenv("AELFRICE_DB", str(db_path))

    out = io.StringIO()
    rc = cli.main(["retire", "b_retire_ok"], out=out)
    assert rc == 0

    store = MemoryStore(str(db_path))
    try:
        b = store.get_belief("b_retire_ok", include_retired=True)
        assert b is not None and b.valid_to is not None
        events = store.list_feedback_events(belief_id="b_retire_ok")
        assert len(events) == 1
        assert events[0].source == "user_retired"
        assert events[0].valence == -1.0
    finally:
        store.close()


def test_cmd_retire_force_locked_preserves_lock_retire_order_for_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "memory.db"
    _seed(db_path, "b_retire_locked", lock_level=LOCK_USER)
    monkeypatch.setenv("AELFRICE_DB", str(db_path))

    out = io.StringIO()
    assert cli.main(["retire", "b_retire_locked", "--force"], out=out) == 0

    store = MemoryStore(str(db_path))
    try:
        events = store.list_feedback_events(belief_id="b_retire_locked")
        assert [e.source for e in events] == ["lock:retire", "user_retired_force"]
        assert events[1].valence == -1.0
    finally:
        store.close()


def test_cmd_retire_rolls_back_both_writes_when_second_write_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the second write inside retire fails, neither valid_to nor feedback lands."""
    db_path = tmp_path / "memory.db"
    _seed(db_path, "b_retire_fail")
    _install_abort_on_feedback_insert(db_path)
    monkeypatch.setenv("AELFRICE_DB", str(db_path))

    with pytest.raises(sqlite3.DatabaseError, match="simulated second write failure"):
        cli.main(["retire", "b_retire_fail"], out=io.StringIO())

    store = MemoryStore(str(db_path))
    try:
        b = store.get_belief("b_retire_fail", include_retired=True)
        assert b is not None
        assert b.valid_to is None
        assert store.list_feedback_events(belief_id="b_retire_fail") == []
    finally:
        store.close()


def test_review_apply_decisions_remove_rolls_back_both_writes_on_failure(
    tmp_path: Path,
) -> None:
    """If the feedback insert fails during review removal, valid_to also rolls back."""
    db_path = tmp_path / "memory.db"
    _seed(db_path, "b_review_fail")
    _install_abort_on_feedback_insert(db_path)

    store = MemoryStore(str(db_path))
    try:
        decisions = [
            review.ParsedDecision(
                belief_id="b_review_fail",
                verdict="remove",
                row_text="- [remove] b_review_fail",
            ),
        ]
        with pytest.raises(sqlite3.DatabaseError, match="simulated second write failure"):
            review.apply_decisions(
                store, decisions, now="2026-06-04T10:00:00Z",
            )
    finally:
        store.close()

    check = MemoryStore(str(db_path))
    try:
        b = check.get_belief("b_review_fail", include_retired=True)
        assert b is not None
        assert b.valid_to is None
        assert check.list_feedback_events(belief_id="b_review_fail") == []
    finally:
        check.close()
