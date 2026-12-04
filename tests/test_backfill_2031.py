"""Tests for `aelf backfill` (IB-07, #2031).

Covers:
1. Random batch selection excludes locked, retired, and speculative beliefs.
2. First-pass relabeling routes every disagreement to a second label.
3. Second-label agreement updates the stored type; conflict escalates
   to the user without overwriting.
4. Locked and speculative beliefs are never emitted and never relabeled,
   even if targeted directly by id.
5. Without `--accept-labels`, second-pass labels run dry-run without
   modifying the store; with `--accept-labels`, relabels persist and
   log `belief.relabeled` to `feed.jsonl`.
6. Mutant check: dropping the lock filter in candidate selection fails
   the IB-07 batch invariant.
7. CLI subprocess round-trip, `--emit-candidates` field guard, and
   read-no-create guards.
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from aelfrice.backfill import (
    BackfillDisagreement,
    BackfillLabel,
    apply_backfill_labels,
    run_backfill,
    select_backfill_batch,
)
from aelfrice.models import (
    BELIEF_CORRECTION,
    BELIEF_FACTUAL,
    BELIEF_PREFERENCE,
    BELIEF_REQUIREMENT,
    BELIEF_SPECULATIVE,
    LOCK_NONE,
    LOCK_USER,
    ORIGIN_AGENT_INFERRED,
    ORIGIN_SPECULATIVE,
    ORIGIN_USER_STATED,
    Belief,
)
from aelfrice.store import MemoryStore

pytestmark = pytest.mark.timeout(60)

_CMD_TIMEOUT = 30


def _belief(
    bid: str,
    content: str,
    *,
    btype: str = BELIEF_FACTUAL,
    lock_level: str = LOCK_NONE,
    valid_to: str | None = None,
    origin: str | None = None,
) -> Belief:
    resolved_origin = origin or (
        ORIGIN_SPECULATIVE
        if btype == BELIEF_SPECULATIVE
        else ORIGIN_USER_STATED
        if lock_level != LOCK_NONE
        else ORIGIN_AGENT_INFERRED
    )
    return Belief(
        id=bid,
        content=content,
        content_hash=f"hash-{bid}",
        alpha=3.0,
        beta=1.0,
        type=btype,
        lock_level=lock_level,
        locked_at="2026-12-01T00:00:00Z" if lock_level != LOCK_NONE else None,
        created_at="2026-12-01T00:00:00Z",
        last_retrieved_at=None,
        session_id="test-session",
        origin=resolved_origin,
        valid_to=valid_to,
    )


def _seed_store(store: MemoryStore) -> tuple[str, list[str], str, str]:
    locked_id = "b-locked"
    retired_id = "b-retired"
    speculative_id = "b-speculative"
    unlocked_ids = ["b-1", "b-2", "b-3", "b-4"]
    store.insert_belief(
        _belief(
            locked_id,
            "Always run the formatter before commit.",
            btype=BELIEF_FACTUAL,
            lock_level=LOCK_USER,
        )
    )
    store.insert_belief(
        _belief(
            retired_id,
            "Legacy retired note.",
            btype=BELIEF_FACTUAL,
            valid_to="2026-12-02T00:00:00Z",
        )
    )
    store.insert_belief(
        _belief(
            speculative_id,
            "Synthesized speculative phantom claim.",
            btype=BELIEF_SPECULATIVE,
        )
    )
    store.insert_belief(_belief("b-1", "We must use uv for packaging.", btype=BELIEF_FACTUAL))
    store.insert_belief(_belief("b-2", "I prefer short commit titles.", btype=BELIEF_FACTUAL))
    store.insert_belief(_belief("b-3", "The worker retries three times.", btype=BELIEF_FACTUAL))
    store.insert_belief(_belief("b-4", "Actually the limit is 64, not 32.", btype=BELIEF_FACTUAL))
    return locked_id, unlocked_ids, retired_id, speculative_id


def _cli_env(tmp_path: Path) -> dict[str, str]:
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.pop("ANTHROPIC_API_KEY", None)
    env.update(
        HOME=str(home),
        AELFRICE_DB=str(tmp_path / "memory.db"),
        AELFRICE_USER_DB=str(tmp_path / "user" / "memory.db"),
        AELFRICE_TRANSCRIPTS_DIR=str(tmp_path / "transcripts"),
        AELFRICE_CORE_GATE_BACKGROUND="0",
        AELFRICE_FEED_LOG="1",
        AELF_NO_UPDATE_CHECK="1",
        AELFRICE_NO_AUTO_INSTALL="1",
    )
    return env


def _run_cli(
    env: dict[str, str], *args: str, stdin: str | None = None, cwd: Path | None = None
) -> subprocess.CompletedProcess[str]:
    script = Path(sys.executable).parent / "aelf"
    cmd = [str(script), *args] if script.exists() else [sys.executable, "-m", "aelfrice.cli", *args]
    return subprocess.run(
        cmd,
        cwd=str(cwd or Path(env["HOME"])),
        env=env,
        input=stdin,
        text=True,
        capture_output=True,
        timeout=_CMD_TIMEOUT,
    )


def test_select_batch_excludes_locked_retired_and_speculative() -> None:
    store = MemoryStore(":memory:")
    try:
        locked_id, unlocked_ids, retired_id, speculative_id = _seed_store(store)
        full = select_backfill_batch(store, batch_size=100, rng=random.Random(1))
        full_ids = {c.id for c in full}
        assert locked_id not in full_ids
        assert retired_id not in full_ids
        assert speculative_id not in full_ids
        assert full_ids == set(unlocked_ids)

        small = select_backfill_batch(store, batch_size=2, rng=random.Random(7))
        assert len(small) == 2
        assert {c.id for c in small} <= set(unlocked_ids)
        assert locked_id not in {c.id for c in small}
    finally:
        store.close()


def test_mutant_dropping_lock_filter_breaks_ib07_invariant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryStore(":memory:")
    try:
        locked_id, unlocked_ids, _, _ = _seed_store(store)

        def _check() -> None:
            batch = select_backfill_batch(store, batch_size=100, rng=random.Random(0))
            ids = {c.id for c in batch}
            assert locked_id not in ids
            assert ids == set(unlocked_ids)

        _check()
        # Mutant: drop the lock_level filter from the candidate query.
        monkeypatch.setattr(
            store,
            "list_unlocked_active_beliefs",
            store.list_active_beliefs,
        )
        with pytest.raises(AssertionError):
            _check()
    finally:
        store.close()


def test_disagreements_go_to_second_label_and_locked_and_speculative_untouched() -> None:
    store = MemoryStore(":memory:")
    try:
        locked_id, _, _, speculative_id = _seed_store(store)
        seen_disagreements: list[BackfillDisagreement] = []

        def first_labeler(batch: object) -> list[BackfillLabel]:
            del batch
            return [
                BackfillLabel(id="b-1", belief_type=BELIEF_REQUIREMENT),  # disagrees -> second agrees
                BackfillLabel(id="b-2", belief_type=BELIEF_PREFERENCE),   # disagrees -> second conflicts
                BackfillLabel(id="b-3", belief_type=BELIEF_FACTUAL),      # agrees with stored
                BackfillLabel(id="b-4", belief_type=BELIEF_CORRECTION),   # disagrees -> second agrees
                BackfillLabel(id=locked_id, belief_type=BELIEF_REQUIREMENT),
                BackfillLabel(id=speculative_id, belief_type=BELIEF_FACTUAL),
            ]

        def second_labeler(disagreements: object) -> list[BackfillLabel]:
            items = list(disagreements)  # type: ignore[arg-type]
            seen_disagreements.extend(items)
            return [
                BackfillLabel(id="b-1", belief_type=BELIEF_REQUIREMENT),
                BackfillLabel(id="b-2", belief_type=BELIEF_REQUIREMENT),
                BackfillLabel(id="b-4", belief_type=BELIEF_CORRECTION),
                BackfillLabel(id=locked_id, belief_type=BELIEF_REQUIREMENT),
                BackfillLabel(id=speculative_id, belief_type=BELIEF_FACTUAL),
            ]

        result = run_backfill(
            store,
            batch_size=100,
            rng=random.Random(42),
            labeler=first_labeler,
            second_labeler=second_labeler,
        )

        assert {d.id for d in seen_disagreements} == {"b-1", "b-2", "b-4"}
        assert locked_id not in {d.id for d in seen_disagreements}
        assert speculative_id not in {d.id for d in seen_disagreements}
        assert result.agreed == 1
        assert result.relabeled == 2
        assert result.escalated == 1
        assert result.skipped_locked == 1
        assert result.skipped_speculative == 1
        assert result.dry_run is False
        assert set(result.relabeled_ids) == {"b-1", "b-4"}
        assert result.escalations[0].id == "b-2"
        assert result.escalations[0].first_type == BELIEF_PREFERENCE
        assert result.escalations[0].second_type == BELIEF_REQUIREMENT

        b1 = store.get_belief("b-1")
        b2 = store.get_belief("b-2")
        b3 = store.get_belief("b-3")
        b4 = store.get_belief("b-4")
        locked = store.get_belief(locked_id)
        spec = store.get_belief(speculative_id)
        assert b1 is not None and b1.type == BELIEF_REQUIREMENT
        assert b2 is not None and b2.type == BELIEF_FACTUAL  # escalated, untouched
        assert b3 is not None and b3.type == BELIEF_FACTUAL
        assert b4 is not None and b4.type == BELIEF_CORRECTION
        assert locked is not None and locked.type == BELIEF_FACTUAL
        assert spec is not None and spec.type == BELIEF_SPECULATIVE
    finally:
        store.close()


def test_relabel_belief_type_refuses_locked_retired_and_speculative() -> None:
    store = MemoryStore(":memory:")
    try:
        locked_id, _, retired_id, speculative_id = _seed_store(store)
        assert store.relabel_belief_type(locked_id, BELIEF_REQUIREMENT) is False
        assert store.relabel_belief_type(retired_id, BELIEF_REQUIREMENT) is False
        assert store.relabel_belief_type(speculative_id, BELIEF_FACTUAL) is False
        assert store.relabel_belief_type("missing", BELIEF_REQUIREMENT) is False
        locked = store.get_belief(locked_id)
        spec = store.get_belief(speculative_id)
        assert locked is not None and locked.type == BELIEF_FACTUAL
        assert spec is not None and spec.type == BELIEF_SPECULATIVE
    finally:
        store.close()


def test_apply_without_second_label_leaves_disagreements_unchanged() -> None:
    store = MemoryStore(":memory:")
    try:
        _seed_store(store)
        result = apply_backfill_labels(
            store,
            [BackfillLabel(id="b-1", belief_type=BELIEF_REQUIREMENT)],
            second_labels=None,
        )
        assert result.relabeled == 0
        assert result.pending_second_label == 1
        assert [d.id for d in result.disagreements] == ["b-1"]
        b1 = store.get_belief("b-1")
        assert b1 is not None and b1.type == BELIEF_FACTUAL
    finally:
        store.close()


def test_cli_backfill_roundtrip_dry_run_and_guards(tmp_path: Path) -> None:
    env = _cli_env(tmp_path)

    # Missing store: --emit-candidates returns [] without creating memory.db.
    empty_proc = _run_cli(env, "backfill", "--emit-candidates", "--batch", "10")
    assert empty_proc.returncode == 0
    assert json.loads(empty_proc.stdout) == []
    assert not Path(env["AELFRICE_DB"]).exists()

    # Seed store on disk.
    store = MemoryStore(env["AELFRICE_DB"])
    try:
        locked_id, unlocked_ids, _, speculative_id = _seed_store(store)
    finally:
        store.close()

    # Step 1: emit random batch; locked and speculative beliefs must never appear.
    emit = _run_cli(env, "backfill", "--emit-candidates", "--batch", "100", "--seed", "3")
    assert emit.returncode == 0
    candidates = json.loads(emit.stdout)
    assert {c["id"] for c in candidates} == set(unlocked_ids)
    assert locked_id not in {c["id"] for c in candidates}
    assert speculative_id not in {c["id"] for c in candidates}
    assert all("current_type" in c and "belief_type" not in c for c in candidates)

    # Feeding --emit-candidates output directly back as --labels-file must fail loudly.
    cand_file = tmp_path / "candidates.json"
    cand_file.write_text(emit.stdout, encoding="utf-8")
    assert _run_cli(env, "backfill", "--accept-labels", "--labels-file", str(cand_file)).returncode == 1

    # Step 2: first-pass labels (including locked and speculative targets).
    first_file = tmp_path / "first.json"
    first_file.write_text(
        json.dumps([
            {"id": "b-1", "belief_type": BELIEF_REQUIREMENT},
            {"id": "b-2", "belief_type": BELIEF_PREFERENCE},
            {"id": "b-3", "belief_type": BELIEF_FACTUAL},
            {"id": locked_id, "belief_type": BELIEF_REQUIREMENT},
            {"id": speculative_id, "belief_type": BELIEF_FACTUAL},
        ]),
        encoding="utf-8",
    )
    dis = _run_cli(env, "backfill", "--emit-disagreements", "--labels-file", str(first_file))
    assert dis.returncode == 0
    disagreements = json.loads(dis.stdout)
    assert {d["id"] for d in disagreements} == {"b-1", "b-2"}

    # Feeding --emit-disagreements output directly back as --second-labels-file
    # must fail loudly (no self-confirmation bypass).
    dis_file = tmp_path / "disagreements.json"
    dis_file.write_text(dis.stdout, encoding="utf-8")
    assert _run_cli(
        env,
        "backfill",
        "--accept-labels",
        "--labels-file",
        str(first_file),
        "--second-labels-file",
        str(dis_file),
    ).returncode == 1

    # Step 3a: second-pass labels WITHOUT --accept-labels must NOT modify the store.
    second_file = tmp_path / "second.json"
    second_file.write_text(
        json.dumps([
            {"id": "b-1", "belief_type": BELIEF_REQUIREMENT},
            {"id": "b-2", "belief_type": BELIEF_FACTUAL},
            {"id": locked_id, "belief_type": BELIEF_REQUIREMENT},
            {"id": speculative_id, "belief_type": BELIEF_FACTUAL},
        ]),
        encoding="utf-8",
    )
    dry = _run_cli(
        env,
        "backfill",
        "--labels-file",
        str(first_file),
        "--second-labels-file",
        str(second_file),
        "--json",
    )
    assert dry.returncode == 0
    dry_summary = json.loads(dry.stdout)
    assert dry_summary["dry_run"] is True
    assert dry_summary["relabeled"] == 1

    ro_store = MemoryStore(env["AELFRICE_DB"], read_only=True)
    try:
        b1_before = ro_store.get_belief("b-1")
        assert b1_before is not None and b1_before.type == BELIEF_FACTUAL
    finally:
        ro_store.close()

    # Step 3b: with --accept-labels, confirmed relabel persists and writes feed.jsonl.
    acc = _run_cli(
        env,
        "backfill",
        "--accept-labels",
        "--labels-file",
        str(first_file),
        "--second-labels-file",
        str(second_file),
    )
    assert acc.returncode == 0
    summary = json.loads(acc.stdout)
    assert summary["dry_run"] is False
    assert summary["relabeled"] == 1
    assert summary["agreed"] == 1
    assert summary["escalated"] == 1
    assert summary["skipped_locked"] == 1
    assert summary["skipped_speculative"] == 1
    assert summary["relabeled_ids"] == ["b-1"]

    verify_store = MemoryStore(env["AELFRICE_DB"], read_only=True)
    try:
        b1 = verify_store.get_belief("b-1")
        b2 = verify_store.get_belief("b-2")
        locked = verify_store.get_belief(locked_id)
        spec = verify_store.get_belief(speculative_id)
        assert b1 is not None and b1.type == BELIEF_REQUIREMENT
        assert b2 is not None and b2.type == BELIEF_FACTUAL
        assert locked is not None and locked.type == BELIEF_FACTUAL
        assert spec is not None and spec.type == BELIEF_SPECULATIVE
    finally:
        verify_store.close()

    feed_file = Path(env["AELFRICE_DB"]).parent / "feed.jsonl"
    assert feed_file.exists()
    events = [json.loads(ln) for ln in feed_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert any(
        ev.get("event") == "belief.relabeled"
        and ev.get("id") == "b-1"
        and ev.get("old_type") == BELIEF_FACTUAL
        and ev.get("new_type") == BELIEF_REQUIREMENT
        for ev in events
    )

    # Invalid flag combinations exit 2.
    assert _run_cli(env, "backfill", "--emit-candidates", "--batch", "0").returncode == 2
    assert _run_cli(env, "backfill", "--accept-labels").returncode == 2
