"""Onboarding's marked edge never blocks another writer's edge.

`edges` keys on `(src, dst, type)`, so an onboard label and a detected
edge of the same kind compete for one row. Readers skip the onboard row,
so the writers that check `get_edge` before writing must see none, and
their write must replace the onboard row rather than fail on the key.
"""
from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from aelfrice.models import EDGE_CONTRADICTS, EDGE_SUPERSEDES, EDGE_WRITER_ONBOARD, Edge
from aelfrice.store import MemoryStore, read_only_uri
from aelfrice.store_split import (
    _read_rows,  # pyright: ignore[reportPrivateUsage]
    _SourceRows,  # pyright: ignore[reportPrivateUsage]
)


@pytest.fixture(autouse=True)
def _pinned_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AELFRICE_DOTDIR", str(tmp_path / "dotdir"))
    monkeypatch.setenv("AELFRICE_DB", str(tmp_path / "pinned.db"))


@pytest.fixture
def store(tmp_path: Path) -> Iterator[MemoryStore]:
    s = MemoryStore(str(tmp_path / "mark.db"))
    yield s
    s.close()


def _onboard(store: MemoryStore) -> None:
    store.insert_edge(Edge("a", "b", EDGE_CONTRADICTS, 1.0, writer=EDGE_WRITER_ONBOARD))


def test_get_edge_skips_the_onboard_row(store: MemoryStore) -> None:
    _onboard(store)
    assert store.get_edge("a", "b", EDGE_CONTRADICTS) is None


def test_a_second_onboard_label_is_skipped(store: MemoryStore) -> None:
    _onboard(store)
    assert store.insert_edge(
        Edge("a", "b", EDGE_CONTRADICTS, 1.0, writer=EDGE_WRITER_ONBOARD)
    ) is False


def test_an_unmarked_write_replaces_the_onboard_row(store: MemoryStore) -> None:
    _onboard(store)
    assert store.insert_edge(Edge("a", "b", EDGE_CONTRADICTS, 0.5)) is True
    got = store.get_edge("a", "b", EDGE_CONTRADICTS)
    assert got is not None and got.writer is None and got.weight == 0.5
    assert [e.writer for e in store.edges_from("a")] == [None]


def test_an_unmarked_duplicate_still_raises(store: MemoryStore) -> None:
    store.insert_edge(Edge("a", "b", EDGE_CONTRADICTS, 0.5))
    with pytest.raises(sqlite3.IntegrityError):
        store.insert_edge(Edge("a", "b", EDGE_CONTRADICTS, 0.5))


def test_an_onboard_label_leaves_a_detected_edge_alone(store: MemoryStore) -> None:
    store.insert_edge(Edge("a", "b", EDGE_CONTRADICTS, 0.5))
    assert store.insert_edge(
        Edge("a", "b", EDGE_CONTRADICTS, 1.0, writer=EDGE_WRITER_ONBOARD)
    ) is False
    got = store.get_edge("a", "b", EDGE_CONTRADICTS)
    assert got is not None and got.writer is None


def test_a_read_only_store_from_before_the_mark_reads_edges(tmp_path: Path) -> None:
    """A read-only open runs no migration, so the column may be missing."""
    path = str(tmp_path / "old.db")
    s = MemoryStore(path)
    s.insert_edge(Edge("a", "b", EDGE_CONTRADICTS, 0.5))
    s.close()
    conn = sqlite3.connect(path)
    conn.execute("ALTER TABLE edges DROP COLUMN writer")
    conn.commit()
    conn.close()
    r = MemoryStore(path, read_only=True)
    try:
        assert [e.dst for e in r.edges_from("a")] == ["b"]
        assert [e.src for e in r.edges_to("b")] == ["a"]
        assert r.get_edge("a", "b", EDGE_CONTRADICTS) is not None
    finally:
        r.close()
    cols = [row[1] for row in sqlite3.connect(path).execute("PRAGMA table_info(edges)")]
    assert "writer" not in cols, "the read-only open wrote to the file"


def _split_rows(path: str, ids: set[str]) -> _SourceRows:
    # As `store split` opens its source: read-only, in one read transaction.
    conn = sqlite3.connect(read_only_uri(path), uri=True, isolation_level=None)
    try:
        conn.execute("BEGIN")
        return _read_rows(conn, ids)
    finally:
        conn.close()


def test_split_reads_a_store_from_before_the_mark(tmp_path: Path) -> None:
    """`aelf store split` reads its source through a raw read-only
    connection, which runs no migration."""
    path = str(tmp_path / "old.db")
    s = MemoryStore(path)
    s.insert_edge(Edge("a", "b", EDGE_CONTRADICTS, 0.5))
    s.close()
    conn = sqlite3.connect(path)
    conn.execute("ALTER TABLE edges DROP COLUMN writer")
    conn.commit()
    conn.close()
    rows = _split_rows(path, {"a", "b"})
    assert [(e.src, e.dst, e.writer) for e in rows.edges] == [("a", "b", None)]


def test_split_superseders_skip_onboard_replaces(store: MemoryStore, tmp_path: Path) -> None:
    store.insert_edge(Edge("new", "old", EDGE_SUPERSEDES, 1.0, writer=EDGE_WRITER_ONBOARD))
    store.insert_edge(Edge("newer", "older", EDGE_SUPERSEDES, 1.0))
    rows = _split_rows(str(tmp_path / "mark.db"), {"new", "old", "newer", "older"})
    assert {e.writer for e in rows.edges} == {EDGE_WRITER_ONBOARD, None}
    assert rows.superseders == {"older": {"newer"}}
