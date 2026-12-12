"""Regression tests for #1970 (migrate concurrency) and #1948 (lock provenance, user scope, delete exposure pruning)."""
from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import sys
import threading
import time
from pathlib import Path

import pytest

from aelfrice import cli, db_paths
from aelfrice.hook_search import HOOK_FEEDBACK_SOURCE
from aelfrice.migrate import MigrateReport, migrate
from aelfrice.models import (
    BELIEF_FACTUAL,
    BELIEF_SCOPE_PROJECT,
    BELIEF_SCOPE_USER,
    EDGE_SUPPORTS,
    INGEST_SOURCE_CLI_REMEMBER,
    INGEST_SOURCE_LEGACY_UNKNOWN,
    LOCK_NONE,
    LOCK_USER,
    ORIGIN_USER_STATED,
    Belief,
    Edge,
)
from aelfrice.replay import check_log_reachability, replay_full_equality
from aelfrice.store import MemoryStore


def _belief(
    bid: str,
    content: str,
    *,
    locked: bool = False,
    scope: str = BELIEF_SCOPE_PROJECT,
    content_hash: str | None = None,
) -> Belief:
    digest = (
        content_hash
        if content_hash is not None
        else hashlib.sha256(content.encode("utf-8")).hexdigest()
    )
    return Belief(
        id=bid,
        content=content,
        content_hash=digest,
        alpha=9.0 if locked else 1.0,
        beta=0.5,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_USER if locked else LOCK_NONE,
        locked_at="2026-10-01T00:00:00+00:00" if locked else None,
        created_at="2026-10-01T00:00:00+00:00",
        last_retrieved_at=None,
        origin=ORIGIN_USER_STATED if locked else "unknown",
        scope=scope,
    )


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    old_err = sys.stderr
    sys.stderr = err
    try:
        rc = cli.main(argv, out=out)
    finally:
        sys.stderr = old_err
    return rc, out.getvalue(), err.getvalue()


# --- #1970: concurrent migrate --apply ------------------------------------


@pytest.mark.timeout(60)
def test_migrate_apply_concurrent_writer_skips_duplicate_and_copies_rest_1970(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#1970: forcing a second `--apply` between check and insert must not fail.

    Thread 1 pauses inside `get_belief` on `b1` right after signaling Thread 2
    to run `migrate(..., apply=True)`. Without `BEGIN IMMEDIATE` before the
    existence check, Thread 2 inserts `b1` first and Thread 1 aborts with
    `IntegrityError: UNIQUE constraint failed` before copying `b2` and `b1->b2`.
    With the fix, Thread 1 holds the write lock across check+insert, Thread 2
    waits cleanly and skips existing beliefs, and both runs finish cleanly.
    """
    src = tmp_path / "src.db"
    dst = tmp_path / "dst.db"

    s_src = MemoryStore(str(src))
    try:
        s_src.insert_belief(_belief("b1", "first migrated rule", locked=True))
        s_src.insert_belief(_belief("b2", "second migrated rule", locked=True))
        s_src.insert_edge(Edge(src="b1", dst="b2", type=EDGE_SUPPORTS, weight=1.0))
    finally:
        s_src.close()

    # Pre-create target schema so both threads compete only on belief inserts.
    s_init = MemoryStore(str(dst))
    s_init.close()

    checked_b1 = threading.Event()
    hook_lock = threading.Lock()
    triggered = False
    orig_get_belief = MemoryStore.get_belief

    def staggered_get_belief(
        self: MemoryStore,
        belief_id: str,
        *,
        include_retired: bool = False,
    ) -> Belief | None:
        nonlocal triggered
        res = orig_get_belief(self, belief_id, include_retired=include_retired)
        if belief_id == "b1" and self.db_path == str(dst):
            fire = False
            with hook_lock:
                if not triggered:
                    triggered = True
                    fire = True
            if fire:
                checked_b1.set()
                time.sleep(0.15)
        return res

    monkeypatch.setattr(MemoryStore, "get_belief", staggered_get_belief)

    results: list[MigrateReport] = []
    errors: list[BaseException] = []

    def run_second() -> None:
        try:
            if not checked_b1.wait(timeout=5.0):
                raise TimeoutError("timed out waiting for Thread 1 existence check")
            rep = migrate(
                legacy_path=src,
                target_path=dst,
                project_root=tmp_path,
                apply=True,
                copy_all=True,
            )
            results.append(rep)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    t2 = threading.Thread(target=run_second, daemon=True)
    t2.start()
    rep1 = migrate(
        legacy_path=src,
        target_path=dst,
        project_root=tmp_path,
        apply=True,
        copy_all=True,
    )
    t2.join(timeout=10.0)
    assert not t2.is_alive()
    assert errors == []
    assert len(results) == 1
    rep2 = results[0]

    assert rep1.counts.inserted_beliefs + rep1.counts.skipped_existing_beliefs == 2
    assert rep2.counts.inserted_beliefs + rep2.counts.skipped_existing_beliefs == 2
    assert rep1.counts.inserted_beliefs == 2
    assert rep2.counts.skipped_existing_beliefs == 2

    s_dst = MemoryStore(str(dst))
    try:
        assert s_dst.count_beliefs() == 2
        assert s_dst.get_belief("b1") is not None
        assert s_dst.get_belief("b2") is not None
        assert s_dst.get_edge("b1", "b2", EDGE_SUPPORTS) is not None
    finally:
        s_dst.close()


@pytest.mark.timeout(60)
def test_migrate_apply_holds_immediate_lock_before_existence_check_1970(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#1970: target holds BEGIN IMMEDIATE before id and content_hash checks."""
    src = tmp_path / "src.db"
    dst = tmp_path / "dst.db"

    s_src = MemoryStore(str(src))
    try:
        s_src.insert_belief(_belief("b1", "lock probe belief"))
    finally:
        s_src.close()

    probe_conn = MemoryStore(str(dst))
    probe_conn._conn.execute("PRAGMA busy_timeout = 0")  # pyright: ignore[reportPrivateUsage]

    seen_id_check_locked: list[bool] = []
    seen_hash_check_locked: list[bool] = []
    orig_get = MemoryStore.get_belief
    orig_get_hash = MemoryStore.get_belief_by_content_hash

    def spy_get(
        self: MemoryStore, belief_id: str, *, include_retired: bool = False,
    ) -> Belief | None:
        if self.db_path == str(dst) and belief_id == "b1" and not seen_id_check_locked:
            with pytest.raises(sqlite3.OperationalError):
                probe_conn._conn.execute("BEGIN IMMEDIATE")  # pyright: ignore[reportPrivateUsage]
            seen_id_check_locked.append(self.transaction_open)
        return orig_get(self, belief_id, include_retired=include_retired)

    def spy_get_hash(
        self: MemoryStore, content_hash: str, *, include_retired: bool = False,
    ) -> Belief | None:
        if self.db_path == str(dst) and not seen_hash_check_locked:
            with pytest.raises(sqlite3.OperationalError):
                probe_conn._conn.execute("BEGIN IMMEDIATE")  # pyright: ignore[reportPrivateUsage]
            seen_hash_check_locked.append(self.transaction_open)
        return orig_get_hash(self, content_hash, include_retired=include_retired)

    monkeypatch.setattr(MemoryStore, "get_belief", spy_get)
    monkeypatch.setattr(MemoryStore, "get_belief_by_content_hash", spy_get_hash)
    try:
        report = migrate(
            legacy_path=src,
            target_path=dst,
            project_root=tmp_path,
            apply=True,
            copy_all=True,
        )
    finally:
        probe_conn.close()

    assert report.counts.inserted_beliefs == 1
    assert seen_id_check_locked == [True]
    assert seen_hash_check_locked == [True]


@pytest.mark.timeout(60)
def test_migrate_apply_skips_same_content_hash_under_different_id_1970(
    tmp_path: Path,
) -> None:
    """#1970: matching content_hash under another id is skipped cleanly."""
    src = tmp_path / "src.db"
    dst = tmp_path / "dst.db"

    shared_text = "Always verify backups before rotating keys."
    s_src = MemoryStore(str(src))
    try:
        s_src.insert_belief(_belief("src-1", shared_text))
        s_src.insert_belief(_belief("src-2", "Later rule one."))
        s_src.insert_belief(_belief("src-3", "Later rule two."))
        s_src.insert_edge(Edge(src="src-2", dst="src-3", type=EDGE_SUPPORTS, weight=1.0))
    finally:
        s_src.close()

    s_dst = MemoryStore(str(dst))
    try:
        s_dst.insert_belief(_belief("existing-other-id", shared_text))
    finally:
        s_dst.close()

    dry = migrate(
        legacy_path=src, target_path=dst, project_root=tmp_path,
        apply=False, copy_all=True,
    )
    assert dry.counts.skipped_existing_beliefs == 1
    assert dry.counts.inserted_beliefs == 2

    applied = migrate(
        legacy_path=src, target_path=dst, project_root=tmp_path,
        apply=True, copy_all=True,
    )
    assert applied.counts.skipped_existing_beliefs == 1
    assert applied.counts.inserted_beliefs == 2
    assert applied.counts.inserted_edges == 1


# --- #1948-A: migrate preserves ingest_log provenance ---------------------


@pytest.mark.timeout(60)
def test_migrate_preserves_lock_ingest_log_provenance_1948(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#1948: migrated locks keep their cli_remember ingest_log row;
    beliefs without source log rows get a legacy_unknown provenance row."""
    src = tmp_path / "src.db"
    dst = tmp_path / "dst.db"
    monkeypatch.setenv("AELFRICE_DB", str(src))
    monkeypatch.setenv("AELFRICE_USER_DB", str(tmp_path / "user.db"))
    monkeypatch.delenv("AELFRICE_HOOK_AUDIT", raising=False)

    rc, out, err = _run_cli(["lock", "Always run tests before committing."])
    assert rc == 0, err
    lock_id = out.split("locked:", 1)[1].split()[0]

    # Also add a pre-v2-style belief directly with no ingest_log row in src.
    s_src = MemoryStore(str(src))
    try:
        s_src.insert_belief(_belief("legacy-no-log", "Pre-v2 belief with no log row."))
    finally:
        s_src.close()

    migrate(
        legacy_path=src,
        target_path=dst,
        project_root=tmp_path,
        apply=True,
        copy_all=True,
    )

    s_dst = MemoryStore(str(dst))
    try:
        lock_logs = s_dst.iter_ingest_log_for_belief(lock_id)
        assert len(lock_logs) == 1
        assert lock_logs[0]["source_kind"] == INGEST_SOURCE_CLI_REMEMBER
        assert lock_logs[0]["raw_text"] == "Always run tests before committing."

        legacy_logs = s_dst.iter_ingest_log_for_belief("legacy-no-log")
        assert len(legacy_logs) == 1
        assert legacy_logs[0]["source_kind"] == INGEST_SOURCE_LEGACY_UNKNOWN
        assert legacy_logs[0]["raw_meta"] == {"migrated_from": str(src)}

        assert check_log_reachability(s_dst).all_reachable
        assert not replay_full_equality(s_dst).has_drift
    finally:
        s_dst.close()


# --- #1948-B: user store rows carry scope = 'user' ------------------------


@pytest.mark.timeout(60)
def test_user_store_rows_carry_scope_user_and_backfill_1948(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#1948: user-store writes, promotes, migrations, and legacy backfills use scope='user'."""
    repo = tmp_path / "repo" / "memory.db"
    user = tmp_path / "home" / ".aelfrice" / "user" / "memory.db"
    repo.parent.mkdir(parents=True)
    monkeypatch.setenv("AELFRICE_DB", str(repo))
    monkeypatch.setenv("AELFRICE_USER_DB", str(user))
    monkeypatch.delenv("AELFRICE_HOOK_AUDIT", raising=False)

    # 1. aelf lock --user writes scope='user'.
    rc, out, err = _run_cli(["lock", "--user", "Always route decisions via ask_question."])
    assert rc == 0, err
    user_lock_id = out.split("locked:", 1)[1].split()[0]

    ustore = db_paths.open_user_store_if_present()
    assert ustore is not None
    try:
        b = ustore.get_belief(user_lock_id)
        assert b is not None
        assert b.scope == BELIEF_SCOPE_USER
    finally:
        ustore.close()

    rc_show, show_out, show_err = _run_cli(["show", user_lock_id])
    assert rc_show == 0, show_err
    assert "scope: user" in show_out

    # 2. aelf lock --promote-user writes scope='user' into user store.
    rc_repo, out_repo, err_repo = _run_cli(["lock", "This repo uses uv offline sync."])
    assert rc_repo == 0, err_repo
    repo_lock_id = out_repo.split("locked:", 1)[1].split()[0]
    rc_prom, _, err_prom = _run_cli(["lock", "--promote-user", repo_lock_id])
    assert rc_prom == 0, err_prom

    ustore = db_paths.open_user_store_if_present()
    assert ustore is not None
    try:
        b_prom = ustore.get_belief(repo_lock_id)
        assert b_prom is not None
        assert b_prom.scope == BELIEF_SCOPE_USER
    finally:
        ustore.close()

    # 3. Pre-existing legacy user-store row at scope='project' backfills to 'user'.
    conn = sqlite3.connect(user)
    try:
        conn.execute(
            "UPDATE beliefs SET scope = 'project' WHERE id = ?",
            (user_lock_id,),
        )
        conn.execute(
            "DELETE FROM schema_meta WHERE key = 'user_scope_backfill_complete'",
        )
        conn.commit()
    finally:
        conn.close()

    ustore = db_paths.open_user_store()
    try:
        b_fixed = ustore.get_belief(user_lock_id)
        assert b_fixed is not None
        assert b_fixed.scope == BELIEF_SCOPE_USER
    finally:
        ustore.close()

    # 4. Exporting/migrating from user store preserves scope='user' in target.
    exported = tmp_path / "exported.db"
    migrate(
        legacy_path=user,
        target_path=exported,
        project_root=tmp_path,
        apply=True,
        copy_all=True,
    )
    s_exp = MemoryStore(str(exported))
    try:
        b_exp = s_exp.get_belief(user_lock_id)
        assert b_exp is not None
        assert b_exp.scope == BELIEF_SCOPE_USER
    finally:
        s_exp.close()

    # 5. Migrating a project-scope lock into user_db_path() writes scope='user'.
    extra_src = tmp_path / "extra_src.db"
    s_extra = MemoryStore(str(extra_src))
    try:
        s_extra.insert_belief(
            _belief("mig-u1", "Migrated into user store.", locked=True, scope=BELIEF_SCOPE_PROJECT)
        )
    finally:
        s_extra.close()
    migrate(
        legacy_path=extra_src,
        target_path=user,
        project_root=tmp_path,
        apply=True,
        copy_all=True,
    )
    ustore = db_paths.open_user_store_if_present()
    assert ustore is not None
    try:
        b_mig = ustore.get_belief("mig-u1")
        assert b_mig is not None
        assert b_mig.scope == BELIEF_SCOPE_USER
    finally:
        ustore.close()


# --- #1948-C: delete --force prunes hook exposure rows, keeps audit row ---


@pytest.mark.timeout(60)
def test_delete_force_prunes_hook_exposures_keeps_audit_row_1948(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#1948: hard delete prunes `source='hook'` exposure rows for the deleted
    belief while preserving the intentional `user_deleted_force` audit row."""
    db = tmp_path / "memory.db"
    monkeypatch.setenv("AELFRICE_DB", str(db))
    monkeypatch.setenv("AELFRICE_USER_DB", str(tmp_path / "user.db"))
    monkeypatch.delenv("AELFRICE_HOOK_AUDIT", raising=False)

    s = MemoryStore(str(db))
    try:
        s.insert_belief(_belief("del-1", "Locked secret rule to delete.", locked=True))
        s.insert_belief(_belief("keep-1", "Surviving rule.", locked=False))
        for i in range(4):
            s.insert_feedback_event(
                belief_id="del-1",
                valence=0.1,
                source=HOOK_FEEDBACK_SOURCE,
                created_at=f"2026-10-01T00:00:0{i}Z",
            )
        s.insert_feedback_event(
            belief_id="keep-1",
            valence=0.1,
            source=HOOK_FEEDBACK_SOURCE,
            created_at="2026-10-01T00:00:05Z",
        )
    finally:
        s.close()

    rc, out, err = _run_cli(["delete", "del-1", "--force", "--yes"])
    assert rc == 0, err
    assert "deleted: del-1" in out

    s2 = MemoryStore(str(db))
    try:
        assert s2.get_belief("del-1", include_retired=True) is None
        del_events = s2.list_feedback_events(belief_id="del-1")
        assert [e.source for e in del_events] == ["user_deleted_force"]
        assert del_events[0].valence == -1.0
        # Surviving belief's hook exposure rows are untouched.
        keep_events = s2.list_feedback_events(belief_id="keep-1")
        assert [e.source for e in keep_events] == [HOOK_FEEDBACK_SOURCE]
        # Zero hook exposure rows left as orphans for del-1.
        rows = json.loads(
            json.dumps([e.source for e in s2.list_feedback_events()])
        )
        assert rows.count(HOOK_FEEDBACK_SOURCE) == 1
    finally:
        s2.close()
