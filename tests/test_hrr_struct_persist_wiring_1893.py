"""Production persistence wiring tests for HRR structural index (#1893)."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import aelfrice.hrr_index as hi
from aelfrice import cli, db_paths
from aelfrice.doctor import diagnose
from aelfrice.models import (
    BELIEF_FACTUAL,
    EDGE_CITES,
    EDGE_CONTRADICTS,
    EDGE_SUPPORTS,
    LOCK_NONE,
    Belief,
    Edge,
)
from aelfrice.retrieval import retrieve, retrieve_v2
from aelfrice.store import MemoryStore

pytestmark = pytest.mark.timeout(120)


_EMPTY_EPHEMERAL: frozenset[str] = frozenset()


def _mk(bid: str, content: str | None = None) -> Belief:
    text = content or f"belief content for {bid}"
    return Belief(
        id=bid,
        content=text,
        content_hash=f"h_{bid}",
        alpha=1.0,
        beta=1.0,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_NONE,
        locked_at=None,
        created_at="2026-11-01T00:00:00Z",
        last_retrieved_at=None,
    )


def _plant_store(tmp_path: Path) -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    store_dir = tmp_path / "store"
    store_dir.mkdir(parents=True, exist_ok=True)
    db = store_dir / "memory.db"
    s = MemoryStore(str(db))
    try:
        for i in range(1, 6):
            s.insert_belief(_mk(f"b{i}"))
        s.insert_edge(Edge(src="b1", dst="b2", type=EDGE_CONTRADICTS, weight=1.0))
        s.insert_edge(Edge(src="b3", dst="b2", type=EDGE_SUPPORTS, weight=1.0))
        s.insert_edge(Edge(src="b4", dst="b5", type=EDGE_CITES, weight=1.0))
    finally:
        s.close()
    return repo, db


def _pin_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, db: Path,
) -> dict[str, str]:
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    user_db = tmp_path / "user" / "memory.db"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("AELFRICE_DB", str(db))
    monkeypatch.setenv("AELFRICE_USER_DB", str(user_db))
    monkeypatch.delenv("AELFRICE_HRR_PERSIST", raising=False)
    monkeypatch.delenv("AELFRICE_HRR_STRUCTURAL", raising=False)
    monkeypatch.delenv("AELFRICE_HRR_EXPAND", raising=False)
    monkeypatch.setattr(db_paths, "DEFAULT_DB_DIR", home / ".aelfrice")
    db_paths.clear_git_common_dir_cache()
    env = dict(os.environ)
    return env


def test_cli_search_persists_and_second_process_warm_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """aelf search with default flags persists .hrr_struct_index/ and a
    second process warm-loads it without rebuilding (#1893)."""
    repo, db = _plant_store(tmp_path)
    env = _pin_env(tmp_path, monkeypatch, db)
    persist_dir = db.parent / ".hrr_struct_index"
    assert not persist_dir.exists()

    # Process 1: cold CLI search with default flags (only ephemeral prefix
    # check is neutralized so Linux /tmp pytest dirs behave as non-ephemeral).
    code_p1 = (
        "import sys; "
        "import aelfrice.hrr_index as hi; "
        "hi._EPHEMERAL_PATH_PREFIXES = frozenset(); "
        "from aelfrice.cli import main; "
        "rc = main(['search', 'SUPPORTS:b2']); "
        "print('BUILD_SEC=' + repr(hi.last_build_seconds())); "
        "sys.exit(rc)"
    )
    p1 = subprocess.run(
        [sys.executable, "-c", code_p1],
        cwd=str(repo),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert p1.returncode == 0, p1.stderr
    assert "belief content for b3" in p1.stdout
    assert "BUILD_SEC=None" not in p1.stdout
    assert (persist_dir / "struct.npy").is_file()
    assert (persist_dir / "meta.npz").is_file()

    # Process 2: second process runs CLI search + status and must warm-load
    # without calling HRRStructIndex.build() (last_build_seconds stays None).
    code_p2 = (
        "import sys; "
        "import aelfrice.hrr_index as hi; "
        "hi._EPHEMERAL_PATH_PREFIXES = frozenset(); "
        "from aelfrice.cli import main; "
        "rc1 = main(['search', 'CITES:b5']); "
        "lbs = hi.last_build_seconds(); "
        "rc2 = main(['status']); "
        "print('BUILD_SEC=' + repr(lbs)); "
        "sys.exit(rc1 or rc2)"
    )
    p2 = subprocess.run(
        [sys.executable, "-c", code_p2],
        cwd=str(repo),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert p2.returncode == 0, p2.stderr
    assert "belief content for b4" in p2.stdout
    assert "BUILD_SEC=None" in p2.stdout
    expected_bytes = (
        (persist_dir / "struct.npy").stat().st_size
        + (persist_dir / "meta.npz").stat().st_size
    )
    assert f"hrr.persist_state:  on {expected_bytes} bytes" in p2.stdout


def test_hook_user_prompt_submit_persists_and_warm_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """UserPromptSubmit hook persists .hrr_struct_index/ and warm-loads
    in a second hook process (#1893)."""
    repo, db = _plant_store(tmp_path)
    (repo / ".aelfrice.toml").write_text(
        "[user_prompt_submit_hook]\nprompt_shape_gate_enabled = false\n",
        encoding="utf-8",
    )
    env = _pin_env(tmp_path, monkeypatch, db)
    persist_dir = db.parent / ".hrr_struct_index"

    hook_code = (
        "import sys; "
        "import aelfrice.hrr_index as hi; "
        "hi._EPHEMERAL_PATH_PREFIXES = frozenset(); "
        "from aelfrice.hook import main; "
        "rc = main(); "
        "print('BUILD_SEC=' + repr(hi.last_build_seconds()), file=sys.stderr); "
        "sys.exit(rc or 0)"
    )
    payload1 = json.dumps({
        "hook_event_name": "UserPromptSubmit",
        "prompt": "SUPPORTS:b2",
        "session_id": "s1",
        "cwd": str(repo),
    })
    p1 = subprocess.run(
        [sys.executable, "-c", hook_code],
        input=payload1,
        cwd=str(repo),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert p1.returncode == 0, p1.stderr
    assert "belief content for b3" in p1.stdout
    assert (persist_dir / "struct.npy").is_file()
    assert (persist_dir / "meta.npz").is_file()

    payload2 = json.dumps({
        "hook_event_name": "UserPromptSubmit",
        "prompt": "CITES:b5",
        "session_id": "s2",
        "cwd": str(repo),
    })
    p2 = subprocess.run(
        [sys.executable, "-c", hook_code],
        input=payload2,
        cwd=str(repo),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert p2.returncode == 0, p2.stderr
    assert "belief content for b4" in p2.stdout
    assert "BUILD_SEC=None" in p2.stderr


def test_non_structural_writes_preserve_persisted_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Posterior bumps, lock clears, soft-deletes, retention updates, and
    edge weight updates do not wipe .hrr_struct_index/ (#1893)."""
    _repo, db = _plant_store(tmp_path)
    _pin_env(tmp_path, monkeypatch, db)
    monkeypatch.setattr(hi, "_EPHEMERAL_PATH_PREFIXES", _EMPTY_EPHEMERAL)
    persist_dir = db.parent / ".hrr_struct_index"

    s1 = MemoryStore(str(db))
    try:
        hits1 = retrieve(s1, "SUPPORTS:b2", user_locks=())
        assert any(b.id == "b3" for b in hits1)
        assert (persist_dir / "struct.npy").is_file()
        assert (persist_dir / "meta.npz").is_file()

        s1.bump_posterior("b3", 2.0, 0.5)
        b3 = s1.get_belief("b3")
        assert b3 is not None
        s1.update_belief(_mk("b3", "updated belief content for b3"))
        s1.clear_lock("b1")
        s1.soft_delete_belief("b4")
        s1.restore_belief("b4")
        s1.set_retention_class("b2", "fact")
        s1.update_edge(Edge(src="b3", dst="b2", type=EDGE_SUPPORTS, weight=2.0))

        assert (persist_dir / "struct.npy").is_file()
        assert (persist_dir / "meta.npz").is_file()
    finally:
        s1.close()

    hi._HRR_BUILD_STATS["last_build_seconds"] = None  # pyright: ignore[reportPrivateUsage]
    s2 = MemoryStore(str(db))
    try:
        hits2 = retrieve(s2, "CITES:b5", user_locks=())
        assert any(b.id == "b4" for b in hits2)
        assert hi.last_build_seconds() is None
    finally:
        s2.close()


def test_structural_writes_invalidate_in_process_and_cross_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Structural writes invalidate in-process caches and bump
    struct_generation so a separate process detects staleness (#1893)."""
    _repo, db = _plant_store(tmp_path)
    _pin_env(tmp_path, monkeypatch, db)
    monkeypatch.setattr(hi, "_EPHEMERAL_PATH_PREFIXES", _EMPTY_EPHEMERAL)
    persist_dir = db.parent / ".hrr_struct_index"

    s1 = MemoryStore(str(db))
    try:
        hits1 = retrieve(s1, "SUPPORTS:b2", user_locks=())
        assert "b6" not in [b.id for b in hits1]
        assert (persist_dir / "struct.npy").is_file()

        # Sibling writer mutates topology without touching HRRStructIndexCache.
        writer = MemoryStore(str(db))
        try:
            writer.insert_belief(_mk("b6"))
            writer.insert_edge(
                Edge(src="b6", dst="b2", type=EDGE_SUPPORTS, weight=1.0),
            )
        finally:
            writer.close()

        # Cross-process / separate-handle reader must detect stale generation.
        hi._HRR_BUILD_STATS["last_build_seconds"] = None  # pyright: ignore[reportPrivateUsage]
        reader = MemoryStore(str(db))
        try:
            hits2 = retrieve(reader, "SUPPORTS:b2", user_locks=())
            assert hi.last_build_seconds() is not None
            assert "b6" in [b.id for b in hits2]
        finally:
            reader.close()

        # Same-handle in-process structural mutation also invalidates s1.
        s1.insert_edge(Edge(src="b5", dst="b2", type=EDGE_SUPPORTS, weight=1.0))
        hits3 = retrieve(s1, "SUPPORTS:b2", user_locks=())
        assert "b5" in [b.id for b in hits3]
    finally:
        s1.close()


def test_status_and_doctor_honor_hrr_persist_toml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[retrieval] hrr_persist = false disables persistence in search,
    aelf status, and aelf doctor (#1893)."""
    repo, db = _plant_store(tmp_path)
    _pin_env(tmp_path, monkeypatch, db)
    monkeypatch.setattr(hi, "_EPHEMERAL_PATH_PREFIXES", _EMPTY_EPHEMERAL)
    (repo / ".aelfrice.toml").write_text(
        "[retrieval]\nhrr_persist = false\n", encoding="utf-8",
    )
    monkeypatch.chdir(repo)

    buf = io.StringIO()
    assert cli.main(["search", "SUPPORTS:b2"], out=buf) == 0
    assert "belief content for b3" in buf.getvalue()
    assert not (db.parent / ".hrr_struct_index").exists()

    status_buf = io.StringIO()
    assert cli.main(["status"], out=status_buf) == 0
    assert "hrr.persist_state:  off (hrr_persist=false)" in status_buf.getvalue()

    report = diagnose(
        user_settings=tmp_path / "no-settings.json",
        project_root=repo,
        hrr_store_path=str(db),
    )
    assert report.hrr_persist_state is not None
    assert report.hrr_persist_state["enabled"] is False
    assert report.hrr_persist_state["reason"] == "hrr_persist=false"


def test_read_only_store_warm_loads_without_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """read_only=True handles warm-load an existing .hrr_struct_index/
    without creating files on a cold store (#1893 / #1416)."""
    _repo, db = _plant_store(tmp_path)
    _pin_env(tmp_path, monkeypatch, db)
    monkeypatch.setattr(hi, "_EPHEMERAL_PATH_PREFIXES", _EMPTY_EPHEMERAL)
    persist_dir = db.parent / ".hrr_struct_index"

    ro_cold = MemoryStore(str(db), read_only=True)
    try:
        hits = retrieve(ro_cold, "SUPPORTS:b2", user_locks=())
        assert any(b.id == "b3" for b in hits)
        assert not persist_dir.exists()
    finally:
        ro_cold.close()

    rw = MemoryStore(str(db))
    try:
        retrieve(rw, "SUPPORTS:b2", user_locks=())
        assert (persist_dir / "struct.npy").is_file()
    finally:
        rw.close()

    hi._HRR_BUILD_STATS["last_build_seconds"] = None  # pyright: ignore[reportPrivateUsage]
    ro_warm = MemoryStore(str(db), read_only=True)
    try:
        hits = retrieve(ro_warm, "CITES:b5", user_locks=())
        assert any(b.id == "b4" for b in hits)
        assert hi.last_build_seconds() is None
    finally:
        ro_warm.close()


def test_retrieve_v2_hrr_expand_persists_on_disk_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """retrieve_v2 with use_hrr_expand=True persists .hrr_struct_index/ on
    on-disk stores when no explicit cache is passed (#1893)."""
    _repo, db = _plant_store(tmp_path)
    _pin_env(tmp_path, monkeypatch, db)
    monkeypatch.setattr(hi, "_EPHEMERAL_PATH_PREFIXES", _EMPTY_EPHEMERAL)
    persist_dir = db.parent / ".hrr_struct_index"

    s = MemoryStore(str(db))
    try:
        res = retrieve_v2(
            s, "belief content for b2",
            use_hrr_structural=False,
            use_hrr_expand=True,
        )
        assert any(b.id == "b1" for b in res.beliefs)
        assert (persist_dir / "struct.npy").is_file()
        assert (persist_dir / "meta.npz").is_file()
    finally:
        s.close()
