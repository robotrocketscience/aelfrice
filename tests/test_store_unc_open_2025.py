"""#2025: a reporting open of a Windows UNC store path keeps the plain open.

The reporting open passes `create=False`, which opens the store through a
`mode=rw` file URI so a deleted store is not recreated. `Path.as_uri()`
gives a UNC path a host part, `file://server/share/...`, which SQLite
refuses off Windows ("invalid uri authority") and is untested on it, so a
UNC path keeps the plain open it had before #2025. These tests pin that
decision on every platform, and the Windows smoke job runs them there. No
share is mounted, so the plain open against a real share stays unproven.
"""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path, PureWindowsPath

import pytest

from aelfrice import store as store_mod
from aelfrice.store import MemoryStore

_UNC = r"\\server\share\dir\memory.db"


def test_a_unc_path_gets_a_host_part_in_its_file_uri() -> None:
    # The reason for the fallback: the URI carries the server as its host.
    assert PureWindowsPath(_UNC).as_uri() == "file://server/share/dir/memory.db"


@pytest.mark.skipif(os.name == "nt", reason="unknown on Windows; the point at issue")
def test_sqlite_refuses_a_uri_host_here() -> None:
    with pytest.raises(sqlite3.OperationalError, match="authority"):
        sqlite3.connect("file://server/share/dir/memory.db?mode=rw", uri=True)


def test_is_unc_path_on_this_host() -> None:
    assert store_mod._is_unc_path(_UNC) is (os.name == "nt")


@pytest.mark.parametrize(
    ("path", "windows", "unc"),
    [
        (_UNC, True, True),
        ("//server/share/dir/memory.db", True, True),
        (r"C:\Users\me\memory.db", True, False),
        ("relative/memory.db", True, False),
        (_UNC, False, False),
        ("/home/me/memory.db", False, False),
    ],
)
def test_is_unc_path(path: str, windows: bool, unc: bool) -> None:
    assert store_mod._is_unc_path(path, windows=windows) is unc


def test_the_reporting_open_uses_a_mode_rw_uri(tmp_path: Path) -> None:
    missing = tmp_path / "memory.db"
    with pytest.raises(sqlite3.OperationalError):
        MemoryStore(str(missing), create=False)
    assert not missing.exists()


def test_a_unc_path_keeps_the_plain_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Stand in a local path for the share: the plain open creates it, the
    # same as before #2025, where a mode=rw URI would have refused it.
    monkeypatch.setattr(store_mod, "_is_unc_path", lambda path, windows=None: True)
    path = tmp_path / "memory.db"
    MemoryStore(str(path), create=False).close()
    assert path.is_file()
