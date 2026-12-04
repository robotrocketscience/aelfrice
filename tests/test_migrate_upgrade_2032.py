"""#2032 (IB-13): `aelf migrate --upgrade` upgrades on a copy and confirms before swap.

Tests cover subprocess runs of `aelf migrate --upgrade` and direct calls
to `upgrade_store`:
- answering `n` leaves the store byte-identical, prints the before-and-after
  report, and exits 0;
- answering `y` (or `--yes`) swaps in the upgraded copy, prints the report,
  upgrades legacy schema tables/columns while preserving beliefs/locks/edges,
  and exits 0;
- closed stdin (`EOF`) aborts without touching the store and exits 1;
- missing, 0-byte, or non-SQLite stores exit 1 without creating files;
- flag conflicts exit 2 without touching the store;
- mutant check: `confirm` runs strictly before the page-level swap, so swapping
  before prompting fails both the in-callback check and the `n` byte-identity
  check.
"""
from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from aelfrice.migrate import (
    ConcurrentStoreWriteError,
    UpgradeReport,
    upgrade_store,
)
from aelfrice.models import EDGE_CITES, LOCK_NONE, LOCK_USER
from aelfrice.store import MemoryStore, read_only_uri

pytestmark = pytest.mark.timeout(120)

_SCRIPTS_DIR = Path(sys.executable).parent
_SUBPROCESS_TIMEOUT_S = 60

_V1_0_SCHEMA: tuple[str, ...] = (
    """
    CREATE TABLE beliefs (
        id                  TEXT PRIMARY KEY,
        content             TEXT NOT NULL,
        content_hash        TEXT NOT NULL,
        alpha               REAL NOT NULL,
        beta                REAL NOT NULL,
        type                TEXT NOT NULL,
        lock_level          TEXT NOT NULL,
        locked_at           TEXT,
        demotion_pressure   INTEGER NOT NULL DEFAULT 0,
        created_at          TEXT NOT NULL,
        last_retrieved_at   TEXT
    )
    """,
    """
    CREATE TABLE edges (
        src     TEXT NOT NULL,
        dst     TEXT NOT NULL,
        type    TEXT NOT NULL,
        weight  REAL NOT NULL,
        PRIMARY KEY (src, dst, type)
    )
    """,
)


def _aelf_bin() -> str:
    for suffix in ("", ".exe", ".cmd", ".bat"):
        candidate = _SCRIPTS_DIR / f"aelf{suffix}"
        if candidate.exists():
            return str(candidate)
    raise AssertionError(f"aelf console script not found in {_SCRIPTS_DIR}")


def _sandbox_env(tmp_path: Path, db_path: Path) -> tuple[dict[str, str], Path]:
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.pop("ANTHROPIC_API_KEY", None)
    env.update(
        HOME=str(home),
        USERPROFILE=str(home),
        AELFRICE_DB=str(db_path),
        AELFRICE_USER_DB=str(tmp_path / "user" / "memory.db"),
        AELFRICE_TRANSCRIPTS_DIR=str(tmp_path / "transcripts"),
        AELFRICE_NO_AUTO_INSTALL="1",
        AELF_NO_UPDATE_CHECK="1",
        AELF_NO_SIDECAR_WARM="1",
        AELF_NO_GIT_HOOK_INSTALL="1",
        AELFRICE_CORE_GATE_BACKGROUND="0",
    )
    return env, home


def _run_aelf(
    env: dict[str, str],
    cwd: Path,
    *args: str,
    stdin: str | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [_aelf_bin(), *args],
        input=stdin,
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(cwd),
        env=env,
        timeout=_SUBPROCESS_TIMEOUT_S,
        check=False,
    )


def _seed_v1_0_store(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        for stmt in _V1_0_SCHEMA:
            conn.execute(stmt)
        conn.execute(
            """
            INSERT INTO beliefs (
                id, content, content_hash, alpha, beta, type,
                lock_level, locked_at, created_at, last_retrieved_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "legacy-locked-1",
                "Run the formatter before each commit.",
                "hash-1",
                9.0,
                0.5,
                "factual",
                LOCK_USER,
                "2025-01-01T00:00:00+00:00",
                "2025-01-01T00:00:00+00:00",
                None,
            ),
        )
        conn.execute(
            """
            INSERT INTO beliefs (
                id, content, content_hash, alpha, beta, type,
                lock_level, locked_at, created_at, last_retrieved_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "legacy-open-2",
                "The retry worker backs off exponentially.",
                "hash-2",
                2.0,
                1.0,
                "factual",
                LOCK_NONE,
                None,
                "2025-01-02T00:00:00+00:00",
                None,
            ),
        )
        conn.execute(
            "INSERT INTO edges (src, dst, type, weight) VALUES (?, ?, ?, ?)",
            ("legacy-locked-1", "legacy-open-2", EDGE_CITES, 1.0),
        )
        conn.commit()
    finally:
        conn.close()


def _table_names(db_path: Path) -> set[str]:
    conn = sqlite3.connect(read_only_uri(str(db_path)), uri=True)
    try:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
    finally:
        conn.close()
    return {str(r[0]) for r in rows}


def _belief_columns(db_path: Path) -> set[str]:
    conn = sqlite3.connect(read_only_uri(str(db_path)), uri=True)
    try:
        rows = conn.execute("PRAGMA table_info(beliefs)").fetchall()
    finally:
        conn.close()
    return {str(r[1]) for r in rows}


def test_decline_leaves_legacy_store_byte_identical_and_prints_report(
    tmp_path: Path,
) -> None:
    db = tmp_path / "store" / "memory.db"
    _seed_v1_0_store(db)
    before_bytes = db.read_bytes()
    env, cwd = _sandbox_env(tmp_path, db)

    proc = _run_aelf(env, cwd, "migrate", "--upgrade", stdin="n\n")

    assert proc.returncode == 0, proc.stderr
    assert db.read_bytes() == before_bytes
    assert "before:" in proc.stdout.lower()
    assert "after:" in proc.stdout.lower()
    assert "origin" not in _belief_columns(db)
    assert "belief_corroborations" not in _table_names(db)
    assert not list(db.parent.glob(".aelf-upgrade-*"))


def test_confirm_swaps_upgraded_copy_and_preserves_rows(
    tmp_path: Path,
) -> None:
    db = tmp_path / "store" / "memory.db"
    _seed_v1_0_store(db)
    before_bytes = db.read_bytes()
    env, cwd = _sandbox_env(tmp_path, db)

    proc = _run_aelf(env, cwd, "migrate", "--upgrade", stdin="y\n")

    assert proc.returncode == 0, proc.stderr
    assert db.read_bytes() != before_bytes
    assert "before:" in proc.stdout.lower()
    assert "after:" in proc.stdout.lower()
    assert "origin" in _belief_columns(db)
    assert "valid_to" in _belief_columns(db)
    assert "belief_corroborations" in _table_names(db)
    assert "schema_meta" in _table_names(db)
    assert not list(db.parent.glob(".aelf-upgrade-*"))

    conn = sqlite3.connect(read_only_uri(str(db)), uri=True)
    try:
        beliefs = {
            r[0]: (r[1], r[2], r[3])
            for r in conn.execute(
                "SELECT id, content, lock_level, origin FROM beliefs"
            ).fetchall()
        }
        edges = conn.execute("SELECT src, dst, type FROM edges").fetchall()
    finally:
        conn.close()

    assert set(beliefs) == {"legacy-locked-1", "legacy-open-2"}
    assert beliefs["legacy-locked-1"][1:] == (LOCK_USER, "user_stated")
    assert edges == [("legacy-locked-1", "legacy-open-2", EDGE_CITES)]


def test_yes_flag_upgrades_without_prompt(tmp_path: Path) -> None:
    db = tmp_path / "store" / "memory.db"
    _seed_v1_0_store(db)
    env, cwd = _sandbox_env(tmp_path, db)

    proc = _run_aelf(env, cwd, "migrate", "--upgrade", "--yes", stdin="")

    assert proc.returncode == 0, proc.stderr
    assert "before:" in proc.stdout.lower()
    assert "after:" in proc.stdout.lower()
    assert "origin" in _belief_columns(db)


def test_eof_aborts_without_modifying_store(tmp_path: Path) -> None:
    db = tmp_path / "store" / "memory.db"
    _seed_v1_0_store(db)
    before_bytes = db.read_bytes()
    env, cwd = _sandbox_env(tmp_path, db)

    proc = _run_aelf(env, cwd, "migrate", "--upgrade", stdin="")

    assert proc.returncode == 1
    assert db.read_bytes() == before_bytes
    assert "before:" in proc.stdout.lower()
    assert "after:" in proc.stdout.lower()
    assert "aborted" in proc.stderr.lower()


def test_missing_zero_byte_and_non_sqlite_stores_fail_cleanly(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "absent" / "memory.db"
    env, cwd = _sandbox_env(tmp_path, missing)
    proc_missing = _run_aelf(env, cwd, "migrate", "--upgrade", "--yes")
    assert proc_missing.returncode == 1
    assert not missing.exists()
    assert not missing.parent.exists()

    zero = tmp_path / "zero.db"
    zero.write_bytes(b"")
    env_z, _ = _sandbox_env(tmp_path, zero)
    proc_zero = _run_aelf(env_z, cwd, "migrate", "--upgrade", "--yes")
    assert proc_zero.returncode == 1
    assert zero.read_bytes() == b""

    garbage = tmp_path / "garbage.db"
    garbage.write_bytes(b"not a sqlite database")
    env_g, _ = _sandbox_env(tmp_path, garbage)
    proc_garbage = _run_aelf(env_g, cwd, "migrate", "--upgrade", "--yes")
    assert proc_garbage.returncode == 1
    assert garbage.read_bytes() == b"not a sqlite database"


@pytest.mark.parametrize(
    "extra_args",
    [
        ("--from", "other.db"),
        ("--apply",),
        ("--all",),
        ("--remove-mcp-config",),
    ],
)
def test_conflicting_flags_exit_2_without_touching_store(
    tmp_path: Path,
    extra_args: tuple[str, ...],
) -> None:
    db = tmp_path / "store" / "memory.db"
    _seed_v1_0_store(db)
    before_bytes = db.read_bytes()
    env, cwd = _sandbox_env(tmp_path, db)

    proc = _run_aelf(env, cwd, "migrate", "--upgrade", *extra_args, stdin="y\n")

    assert proc.returncode == 2
    assert db.read_bytes() == before_bytes


def test_upgrade_store_confirms_before_swapping_mutant_guard(
    tmp_path: Path,
) -> None:
    """Mutant guard: swapping before `confirm` must fail both checks below."""
    db = tmp_path / "store" / "memory.db"
    _seed_v1_0_store(db)
    before_bytes = db.read_bytes()
    observed: list[tuple[bool, int, int]] = []

    def _decline(report: UpgradeReport) -> bool:
        assert db.read_bytes() == before_bytes
        assert not report.swapped
        observed.append(
            (report.swapped, report.before.tables, report.after.tables)
        )
        return False

    report = upgrade_store(db, confirm=_decline)
    assert not report.swapped
    assert db.read_bytes() == before_bytes
    assert len(observed) == 1
    assert observed[0][2] > observed[0][1]


def test_concurrent_write_during_confirm_aborts_swap_without_losing_write(
    tmp_path: Path,
) -> None:
    db = tmp_path / "store" / "memory.db"
    _seed_v1_0_store(db)

    def _concurrent_writer(report: UpgradeReport) -> bool:
        conn = sqlite3.connect(str(db))
        try:
            conn.execute(
                """
                INSERT INTO beliefs (
                    id, content, content_hash, alpha, beta, type,
                    lock_level, locked_at, created_at, last_retrieved_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "concurrent-3",
                    "Added while prompt was open.",
                    "hash-3",
                    2.0,
                    1.0,
                    "factual",
                    LOCK_NONE,
                    None,
                    "2025-01-03T00:00:00+00:00",
                    None,
                ),
            )
            conn.commit()
        finally:
            conn.close()
        return True

    with pytest.raises(ConcurrentStoreWriteError):
        upgrade_store(db, confirm=_concurrent_writer)

    conn = sqlite3.connect(read_only_uri(str(db)), uri=True)
    try:
        ids = {r[0] for r in conn.execute("SELECT id FROM beliefs").fetchall()}
    finally:
        conn.close()
    assert "concurrent-3" in ids


def test_wal_update_only_during_confirm_aborts_swap_without_losing_update(
    tmp_path: Path,
) -> None:
    """WAL-mode UPDATE (same row counts) during prompt must abort the swap."""
    db = tmp_path / "store" / "memory.db"
    _seed_v1_0_store(db)
    init = sqlite3.connect(str(db))
    try:
        init.execute("PRAGMA journal_mode=WAL")
    finally:
        init.close()

    def _concurrent_update(report: UpgradeReport) -> bool:
        conn = sqlite3.connect(str(db))
        try:
            conn.execute(
                "UPDATE beliefs SET alpha = 99.0 WHERE id = 'legacy-open-2'"
            )
            conn.commit()
        finally:
            conn.close()
        return True

    with pytest.raises(ConcurrentStoreWriteError):
        upgrade_store(db, confirm=_concurrent_update)

    conn = sqlite3.connect(read_only_uri(str(db)), uri=True)
    try:
        alpha = conn.execute(
            "SELECT alpha FROM beliefs WHERE id = 'legacy-open-2'"
        ).fetchone()[0]
    finally:
        conn.close()
    assert alpha == 99.0


def test_wal_active_store_copies_uncheckpointed_rows_and_cleans_sidecar(
    tmp_path: Path,
) -> None:
    db = tmp_path / "store" / "memory.db"
    _seed_v1_0_store(db)

    # Commit a row while an open reader prevents automatic WAL checkpointing,
    # then close both so a second WAL session exercises decline vs accept.
    writer = sqlite3.connect(str(db))
    reader = sqlite3.connect(str(db))
    try:
        writer.execute("PRAGMA journal_mode=WAL")
        reader.execute("BEGIN")
        reader.execute("SELECT COUNT(*) FROM beliefs").fetchone()
        writer.execute(
            """
            INSERT INTO beliefs (
                id, content, content_hash, alpha, beta, type,
                lock_level, locked_at, created_at, last_retrieved_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "wal-row-3",
                "Committed in WAL only.",
                "hash-wal-3",
                2.0,
                1.0,
                "factual",
                LOCK_NONE,
                None,
                "2025-01-04T00:00:00+00:00",
                None,
            ),
        )
        writer.commit()
        assert db.with_name(db.name + "-wal").exists()
        writer.close()
        reader.rollback()
        reader.close()
    except Exception:
        writer.close()
        reader.close()
        raise

    writer2 = sqlite3.connect(str(db))
    reader2 = sqlite3.connect(str(db))
    try:
        reader2.execute("BEGIN")
        reader2.execute("SELECT COUNT(*) FROM beliefs").fetchone()
        writer2.execute(
            """
            INSERT INTO beliefs (
                id, content, content_hash, alpha, beta, type,
                lock_level, locked_at, created_at, last_retrieved_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "wal-row-4",
                "Still in WAL during decline.",
                "hash-wal-4",
                2.0,
                1.0,
                "factual",
                LOCK_NONE,
                None,
                "2025-01-05T00:00:00+00:00",
                None,
            ),
        )
        writer2.commit()
        wal_path = db.with_name(db.name + "-wal")
        assert wal_path.exists() and wal_path.stat().st_size > 0
        wal_bytes_before = wal_path.read_bytes()
        db_bytes_before = db.read_bytes()

        declined = upgrade_store(db, confirm=lambda _r: False)
        assert not declined.swapped
        assert declined.before.beliefs == 4
        assert declined.after.beliefs == 4
        assert db.read_bytes() == db_bytes_before
        assert wal_path.read_bytes() == wal_bytes_before
    finally:
        reader2.rollback()
        reader2.close()
        writer2.close()

    accepted = upgrade_store(db, confirm=lambda _r: True)
    assert accepted.swapped
    assert "origin" in _belief_columns(db)
    assert not db.with_name(db.name + "-wal").exists()
    conn = sqlite3.connect(read_only_uri(str(db)), uri=True)
    try:
        ids = {r[0] for r in conn.execute("SELECT id FROM beliefs").fetchall()}
    finally:
        conn.close()
    assert {"legacy-locked-1", "legacy-open-2", "wal-row-3", "wal-row-4"} <= ids


def test_failed_migration_on_copy_skips_confirm_and_swap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = tmp_path / "store" / "memory.db"
    _seed_v1_0_store(db)
    before_bytes = db.read_bytes()
    monkeypatch.setattr(
        MemoryStore,
        "failed_migrations",
        lambda self: {"_maybe_test": "RuntimeError('boom')"},
    )
    called = False

    def _should_not_run(_report: UpgradeReport) -> bool:
        nonlocal called
        called = True
        return True

    report = upgrade_store(db, confirm=_should_not_run)
    assert not called
    assert not report.swapped
    assert report.failed_migrations == {"_maybe_test": "RuntimeError('boom')"}
    assert db.read_bytes() == before_bytes


def test_symlink_store_upgrades_resolved_target(tmp_path: Path) -> None:
    real_db = tmp_path / "real" / "memory.db"
    _seed_v1_0_store(real_db)
    link_db = tmp_path / "link" / "memory.db"
    link_db.parent.mkdir(parents=True)
    link_db.symlink_to(real_db)

    report = upgrade_store(link_db, yes=True)
    assert report.swapped
    assert link_db.is_symlink()
    assert "origin" in _belief_columns(real_db)
