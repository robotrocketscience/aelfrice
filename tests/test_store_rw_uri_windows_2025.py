"""#2025: on Windows, the reporting open reads an existing local store.

A reporting command opens an existing store that is not on a UNC path
through a `mode=rw` file URI (`create=False`), so a store deleted during
the open is not recreated. The CLI tests for #2025 skip on Windows, where
their launcher is a bash script, so this test drives
`open_store_for_read()` in process on a populated local store and reads a
belief back. The Windows smoke job runs it.
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

from aelfrice import store as store_mod
from aelfrice.db_paths import STORE_RULE_ENV, StoreSelection, open_store_for_read
from aelfrice.models import BELIEF_FACTUAL, LOCK_NONE, Belief
from aelfrice.store import MemoryStore

pytestmark = pytest.mark.skipif(
    sys.platform != "win32", reason="the open at issue is the Windows one",
)


def test_the_reporting_open_reads_an_existing_local_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(tmp_path / "home"))
    monkeypatch.setenv("AELFRICE_USER_DB", str(tmp_path / "user" / "memory.db"))
    monkeypatch.setenv("AELFRICE_TRANSCRIPTS_DIR", str(tmp_path / "transcripts"))
    path = tmp_path / "store" / "memory.db"
    monkeypatch.setenv("AELFRICE_DB", str(path))
    path.parent.mkdir()
    writer = MemoryStore(str(path))
    try:
        writer.insert_belief(Belief(
            id="win2025belief", content="the windows store opens mode=rw",
            content_hash="win2025belief-hash", alpha=1.0, beta=1.0,
            type=BELIEF_FACTUAL, lock_level=LOCK_NONE, locked_at=None,
            created_at="2026-11-29T00:00:00+00:00", last_retrieved_at=None,
        ))
    finally:
        writer.close()
    assert not store_mod._is_unc_path(str(path))

    targets: list[str] = []
    real_connect = sqlite3.connect

    def spy(database: str, *args: object, **kwargs: object) -> sqlite3.Connection:
        targets.append(str(database))
        return real_connect(database, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(sqlite3, "connect", spy)
    store = open_store_for_read(StoreSelection(path, STORE_RULE_ENV))
    try:
        assert store.read_only is False
        belief = store.get_belief("win2025belief")
        assert belief is not None
        assert belief.content == "the windows store opens mode=rw"
    finally:
        store.close()
    # The open that ran is the file URI one, not the plain path.
    assert targets[0] == path.absolute().as_uri() + "?mode=rw", targets
