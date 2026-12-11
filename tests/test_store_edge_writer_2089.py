"""Regression tests for avoiding per-row row.keys() allocation in _row_to_edge (#2089)."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from aelfrice.models import (
    BELIEF_FACTUAL,
    EDGE_SUPPORTS,
    LOCK_NONE,
    Belief,
    Edge,
)
from aelfrice.store import MemoryStore, _row_to_edge


class _NoKeysRow:
    """Mapping row proxy that fails if `.keys()` is called per row."""

    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def keys(self) -> list[str]:
        raise AssertionError("row.keys() must not be called per row")


def _mk_belief(bid: str) -> Belief:
    return Belief(
        id=bid,
        content=f"Statement {bid}",
        content_hash=f"h_{bid}",
        alpha=1.0,
        beta=1.0,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_NONE,
        locked_at=None,
        created_at="2026-05-01T00:00:00Z",
        last_retrieved_at=None,
    )


def test_row_to_edge_does_not_call_keys_and_honors_has_writer_flag() -> None:
    """_row_to_edge must not call .keys() per row and must decode with or without writer."""
    with_writer = _NoKeysRow(
        {
            "src": "a",
            "dst": "b",
            "type": EDGE_SUPPORTS,
            "weight": 0.8,
            "anchor_text": "anchor",
            "writer": "onboard",
        }
    )
    assert _row_to_edge(with_writer, has_writer=True) == Edge(  # type: ignore[arg-type]
        src="a",
        dst="b",
        type=EDGE_SUPPORTS,
        weight=0.8,
        anchor_text="anchor",
        writer="onboard",
    )

    without_writer = _NoKeysRow(
        {
            "src": "a",
            "dst": "b",
            "type": EDGE_SUPPORTS,
            "weight": 0.8,
            "anchor_text": "anchor",
        }
    )
    assert _row_to_edge(without_writer, has_writer=False) == Edge(  # type: ignore[arg-type]
        src="a",
        dst="b",
        type=EDGE_SUPPORTS,
        weight=0.8,
        anchor_text="anchor",
        writer=None,
    )


def test_readonly_legacy_store_without_writer_decodes_edges_cleanly(
    tmp_path: Path,
) -> None:
    """Normal stores decode writer cleanly; pre-writer read-only stores decode writer=None."""
    db_path = tmp_path / "legacy.db"
    st = MemoryStore(str(db_path))
    st.insert_belief(_mk_belief("b1"))
    st.insert_belief(_mk_belief("b2"))
    st.insert_edge(
        Edge(src="b1", dst="b2", type=EDGE_SUPPORTS, weight=0.9, anchor_text="k", writer="onboard")
    )
    assert st.list_all_edges_including_onboard()[0].writer == "onboard"
    st.close()

    # Rebuild `edges` without the `writer` column to simulate a pre-writer peer store.
    raw = sqlite3.connect(str(db_path))
    raw.execute(
        "CREATE TABLE edges_legacy (src TEXT, dst TEXT, type TEXT, weight REAL, anchor_text TEXT)"
    )
    raw.execute(
        "INSERT INTO edges_legacy SELECT src, dst, type, weight, anchor_text FROM edges"
    )
    raw.execute("DROP TABLE edges")
    raw.execute("ALTER TABLE edges_legacy RENAME TO edges")
    raw.commit()
    raw.close()

    ro = MemoryStore(str(db_path), read_only=True)
    try:
        edges = ro.edges_from("b1")
        assert len(edges) == 1
        assert edges[0].src == "b1"
        assert edges[0].dst == "b2"
        assert edges[0].writer is None
        all_edges = ro.list_all_edges_including_onboard()
        assert len(all_edges) == 1
        assert all_edges[0].writer is None
    finally:
        ro.close()
