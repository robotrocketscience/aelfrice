"""The counters log is readable and writable by its owner only (#2034).

CodeQL flagged the counters log's create mode, 0o644, as world readable.
The log records which features ran in a store, so both writers create it
with 0o600: the append that adds a line and the rewrite that trims it.
"""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import pytest

from aelfrice import feature_counters

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX permission bits"
)


@pytest.fixture
def loose_umask():
    old = os.umask(0o022)
    try:
        yield
    finally:
        os.umask(old)


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_append_creates_the_log_owner_only(tmp_path: Path, loose_umask) -> None:
    log = tmp_path / "feature_counters.jsonl"
    feature_counters._append(str(log), b"{}\n")
    assert _mode(log) == 0o600


def test_trim_rewrite_leaves_the_log_owner_only(tmp_path: Path, loose_umask) -> None:
    log = tmp_path / "feature_counters.jsonl"
    feature_counters._write_atomic(str(log), b"{}\n")
    assert _mode(log) == 0o600
