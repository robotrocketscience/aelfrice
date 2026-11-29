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

from aelfrice.models import EDGE_CONTRADICTS, EDGE_WRITER_ONBOARD, Edge
from aelfrice.store import MemoryStore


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
    with pytest.raises(sqlite3.IntegrityError):
        _onboard(store)
    got = store.get_edge("a", "b", EDGE_CONTRADICTS)
    assert got is not None and got.writer is None
