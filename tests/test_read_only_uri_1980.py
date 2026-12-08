"""Tests for #1980: every read-only SQLite open must route through read_only_uri."""
from __future__ import annotations

import ast
import os
import sqlite3
import time
from pathlib import Path

import pytest

from aelfrice import cli, doctor, federation, lock_gaps, migrate, statusline
from aelfrice.models import (
    BELIEF_FACTUAL,
    EDGE_SUPPORTS,
    LOCK_NONE,
    LOCK_USER,
    Belief,
)
from aelfrice.store import MemoryStore, read_only_uri

_PKG = Path(cli.__file__).resolve().parent
_SPECIAL_DIRS = ("repo#1", "repo?x", "repo%41")


class _ModeRoUriVisitor(ast.NodeVisitor):
    """Find non-docstring string/f-string expressions building `file:...?mode=ro` URIs."""

    def __init__(self, filename: str) -> None:
        self.filename = filename
        self.hits: list[str] = []

    def visit_Expr(self, node: ast.Expr) -> None:
        # Ignore standalone string-literal docstrings/comments.
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            return
        self.generic_visit(node)

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        parts = [
            v.value for v in node.values
            if isinstance(v, ast.Constant) and isinstance(v.value, str)
        ]
        joined = "".join(parts)
        if "file:" in joined and "mode=ro" in joined:
            self.hits.append(f"{self.filename}:{node.lineno}")

    def visit_Constant(self, node: ast.Constant) -> None:
        if (
            isinstance(node.value, str)
            and "file:" in node.value
            and "mode=ro" in node.value
        ):
            self.hits.append(f"{self.filename}:{node.lineno}")


def _find_hand_built_mode_ro_uris(src_by_file: dict[str, str]) -> list[str]:
    """Scan Python AST expressions for hand-built `mode=ro` URIs."""
    hits: list[str] = []
    for filename, source in sorted(src_by_file.items()):
        if filename == "store.py":
            continue
        tree = ast.parse(source, filename=filename)
        visitor = _ModeRoUriVisitor(filename)
        visitor.visit(tree)
        hits.extend(visitor.hits)
    return hits


@pytest.mark.source_scan
def test_no_source_file_builds_hand_coded_mode_ro_uri() -> None:
    """No module outside store.py may build a `file:...?mode=ro` URI by hand (#1980)."""
    sources = {
        str(p.relative_to(_PKG)): p.read_text(encoding="utf-8")
        for p in sorted(_PKG.rglob("*.py"))
    }
    assert _find_hand_built_mode_ro_uris(sources) == []


def test_source_scanner_detects_planted_hand_built_uri() -> None:
    planted = {
        "example.py": (
            "import sqlite3\n"
            "def f(p):\n"
            "    return sqlite3.connect(f'file:{p}?mode=ro', uri=True)\n"
        ),
    }
    assert _find_hand_built_mode_ro_uris(planted) == ["example.py:3"]


def _seed_store(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    store = MemoryStore(str(db_path))
    try:
        store.insert_belief(
            Belief(
                id="b_locked",
                content="Always verify database paths.",
                content_hash="h_locked",
                alpha=2.0,
                beta=1.0,
                type=BELIEF_FACTUAL,
                lock_level=LOCK_USER,
                locked_at="2026-01-01T00:00:00Z",
                created_at="2026-01-01T00:00:00Z",
                last_retrieved_at=None,
            ),
        )
        store.insert_belief(
            Belief(
                id="b_unlocked",
                content="SQLite URIs must percent-encode reserved chars.",
                content_hash="h_unlocked",
                alpha=1.0,
                beta=1.0,
                type=BELIEF_FACTUAL,
                lock_level=LOCK_NONE,
                locked_at=None,
                created_at="2026-01-01T00:00:00Z",
                last_retrieved_at=None,
            ),
        )
    finally:
        store.close()


def _assert_no_stray_prefix(parent: Path) -> None:
    # `repo#1` / `repo?x` truncated at `#` / `?` would create `<parent>/repo`.
    assert not (parent / "repo").exists()


@pytest.mark.parametrize("dirname", _SPECIAL_DIRS)
def test_doctor_dangling_edges_reads_special_path(
    tmp_path: Path, dirname: str,
) -> None:
    db_path = tmp_path / dirname / "memory.db"
    _seed_store(db_path)
    # Insert a dangling edge directly so diagnose_dangling_edges sees 1 dangling row.
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "INSERT INTO edges (src, dst, type, weight) "
            "VALUES ('b_locked', 'missing_dst', ?, 1.0)",
            (EDGE_SUPPORTS,),
        )
        conn.commit()
    stats = doctor.diagnose_dangling_edges(str(db_path))
    assert stats is not None
    assert stats.total == 1
    assert stats.missing_dst == 1
    assert stats.total_edges == 1
    _assert_no_stray_prefix(tmp_path)


@pytest.mark.parametrize("dirname", _SPECIAL_DIRS)
def test_doctor_ingest_rule_set_reads_special_path(
    tmp_path: Path, dirname: str,
) -> None:
    db_path = tmp_path / dirname / "memory.db"
    _seed_store(db_path)
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "INSERT INTO ingest_log (id, ts, source_kind, raw_text, rule_set_hash) "
            "VALUES ('ing1', '2026-01-01T00:00:00Z', 'turn', 'raw', 'hash_abc')",
        )
        conn.commit()
    stats = doctor.diagnose_ingest_rule_set(str(db_path), current_hash="hash_abc")
    assert stats is not None
    assert stats.total == 1
    assert stats.mismatched == 0
    _assert_no_stray_prefix(tmp_path)


@pytest.mark.parametrize("dirname", _SPECIAL_DIRS)
def test_doctor_failed_store_migrations_reads_special_path(
    tmp_path: Path, dirname: str,
) -> None:
    db_path = tmp_path / dirname / "memory.db"
    _seed_store(db_path)
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO schema_meta (key, value) VALUES (?, ?)",
            ("migration_failed:test_mig", "boom"),
        )
        conn.commit()
    failed = doctor._read_failed_store_migrations(str(db_path))
    assert failed == {"test_mig": "boom"}
    _assert_no_stray_prefix(tmp_path)


@pytest.mark.parametrize("dirname", _SPECIAL_DIRS)
def test_doctor_legacy_schema_and_dormant_dbs_read_special_path(
    tmp_path: Path, dirname: str,
) -> None:
    projects = tmp_path / "projects"
    db_path = projects / dirname / "memory.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("CREATE TABLE beliefs (id TEXT PRIMARY KEY, content TEXT)")
        conn.execute("INSERT INTO beliefs (id, content) VALUES ('b1', 'legacy')")
        conn.commit()
    old_ts = time.time() - 40 * 86400
    os.utime(db_path, (old_ts, old_ts))

    legacy = doctor._check_legacy_schema_dbs(projects_dir=projects)
    assert len(legacy) == 1
    assert legacy[0].path == db_path
    assert legacy[0].row_count == 1

    dormant = doctor._check_dormant_dbs(projects_dir=projects, idle_days=30)
    assert len(dormant) == 1
    assert dormant[0].path == db_path
    assert dormant[0].row_count == 1
    _assert_no_stray_prefix(projects)


@pytest.mark.parametrize("dirname", _SPECIAL_DIRS)
def test_cli_remove_store_if_empty_reads_special_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], dirname: str,
) -> None:
    db_path = tmp_path / dirname / "memory.db"
    _seed_store(db_path)
    st = os.stat(db_path)
    cli._remove_store_if_still_ours_and_empty(db_path, (st.st_dev, st.st_ino))
    err = capsys.readouterr().err
    assert "another writer has stored data in it" in err
    assert db_path.exists()
    _assert_no_stray_prefix(tmp_path)


@pytest.mark.parametrize("dirname", _SPECIAL_DIRS)
def test_lock_gaps_open_gaps_reads_special_path(
    tmp_path: Path, dirname: str,
) -> None:
    db_path = tmp_path / dirname / "memory.db"
    _seed_store(db_path)
    import hashlib

    sha = hashlib.sha256(b"Always verify database paths.").hexdigest()
    # Update content_hash to real sha256 so _open_gaps matches the active lock.
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "UPDATE beliefs SET content_hash = ? WHERE id = 'b_locked'",
            (sha,),
        )
        conn.commit()
    cand = lock_gaps.LockGap(
        arg_sha256=sha,
        statement="Always verify database paths.",
        arg_len=len("Always verify database paths."),
        reason="nonzero_exit",
        ts="2026-01-01T00:00:00Z",
        session_id="s1",
        attempts=1,
        scope="repo",
    )
    unresolved = lock_gaps.LockGap(
        arg_sha256="0" * 64,
        statement="Missing lock.",
        arg_len=len("Missing lock."),
        reason="nonzero_exit",
        ts="2026-01-01T00:00:00Z",
        session_id="s1",
        attempts=1,
        scope="repo",
    )
    assert lock_gaps._open_gaps(str(db_path), [cand, unresolved]) == [unresolved]
    _assert_no_stray_prefix(tmp_path)


@pytest.mark.parametrize("dirname", _SPECIAL_DIRS)
def test_statusline_count_badges_reads_special_path(
    tmp_path: Path, dirname: str,
) -> None:
    db_path = tmp_path / dirname / "memory.db"
    _seed_store(db_path)
    badges = statusline._count_badges(db_path_fn=lambda: db_path, env={})
    assert badges == "aelf L0=1 L1=1"
    _assert_no_stray_prefix(tmp_path)


@pytest.mark.parametrize("dirname", _SPECIAL_DIRS)
def test_federation_open_peer_connection_reads_special_path(
    tmp_path: Path, dirname: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / dirname / "memory.db"
    _seed_store(db_path)
    conn = federation.open_peer_connection(db_path)
    try:
        count = conn.execute("SELECT COUNT(*) FROM beliefs").fetchone()[0]
    finally:
        conn.close()
    assert count == 2
    _assert_no_stray_prefix(tmp_path)

    # Also verify the immutable=1 fallback path uses read_only_uri(..., immutable=True).
    seen_uris: list[str] = []
    real_connect = sqlite3.connect

    class _ReadonlyProxy:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner
            self.row_factory: object = None

        def execute(self, sql: str, *a: object, **k: object) -> object:
            if sql == "PRAGMA schema_version":
                raise sqlite3.OperationalError("attempt to write a readonly database")
            return self._inner.execute(sql, *a, **k)

        def close(self) -> None:
            self._inner.close()

    def fake_connect(database: str, *args: object, **kwargs: object) -> object:
        seen_uris.append(database)
        c = real_connect(database, *args, **kwargs)
        if len(seen_uris) == 1:
            return _ReadonlyProxy(c)
        return c

    monkeypatch.setattr(federation.sqlite3, "connect", fake_connect)
    fb_conn = federation.open_peer_connection(db_path)
    fb_conn.close()
    resolved = str(db_path.resolve())
    assert seen_uris == [
        read_only_uri(resolved),
        read_only_uri(resolved, immutable=True),
    ]
    _assert_no_stray_prefix(tmp_path)


@pytest.mark.parametrize("dirname", _SPECIAL_DIRS)
def test_migrate_reads_legacy_special_path(
    tmp_path: Path, dirname: str,
) -> None:
    legacy_db = tmp_path / dirname / "memory.db"
    _seed_store(legacy_db)
    target_db = tmp_path / "target" / "memory.db"
    report = migrate.migrate(
        legacy_path=legacy_db,
        target_path=target_db,
        project_root=tmp_path,
        copy_all=True,
        apply=False,
    )
    assert report.counts.legacy_beliefs == 2
    _assert_no_stray_prefix(tmp_path)
