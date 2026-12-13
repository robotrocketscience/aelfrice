"""Unseen memories are tried only after confidence moves (#2042, IB-28)."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from aelfrice.feedback import apply_feedback
from aelfrice.hook import _substitute_exploration_slots
from aelfrice.hook_search import record_retrieval
from aelfrice.models import BELIEF_FACTUAL, LOCK_NONE, LOCK_USER, Belief
from aelfrice.retrieval import is_exploration_enabled
from aelfrice.store import SCHEMA_META_CONFIDENCE_MOVED, MemoryStore

pytestmark = pytest.mark.timeout(120)

_SCRIPTS_DIR = Path(sys.executable).parent


def _script(name: str) -> str:
    for suffix in ("", ".exe", ".cmd", ".bat"):
        candidate = _SCRIPTS_DIR / f"{name}{suffix}"
        if candidate.exists():
            return str(candidate)
    raise AssertionError(f"console script {name} missing in {_SCRIPTS_DIR}")


def _run(
    env: dict[str, str],
    *argv: str,
    stdin: str | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [_script(argv[0]), *argv[1:]],
        env=env,
        input=stdin,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        cwd=env["HOME"],
        check=False,
    )


def _temp_env(tmp_path: Path) -> dict[str, str]:
    root = tmp_path / "env"
    (root / "home").mkdir(parents=True)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("AELFRICE_", "AELF_"))
    }
    env.pop("ANTHROPIC_API_KEY", None)
    env.update(
        HOME=str(root / "home"),
        AELFRICE_DB=str(root / "memory.db"),
        AELFRICE_USER_DB=str(root / "user" / "memory.db"),
        AELFRICE_TRANSCRIPTS_DIR=str(root / "transcripts"),
        AELFRICE_CORE_GATE_BACKGROUND="0",
    )
    return env


def _mk(bid: str, content: str, *, lock: str = LOCK_NONE) -> Belief:
    return Belief(
        id=bid,
        content=content,
        content_hash=hashlib.sha256(content.encode()).hexdigest(),
        alpha=1.0,
        beta=1.0,
        type=BELIEF_FACTUAL,
        lock_level=lock,
        locked_at="2026-07-31T00:00:00Z" if lock == LOCK_USER else None,
        created_at="2026-07-31T00:00:00Z",
        last_retrieved_at=None,
    )


def test_prompt_hook_tries_unseen_memory_only_after_feedback(tmp_path: Path) -> None:
    env = _temp_env(tmp_path)
    # Isolate #2042 confidence-gated exploration across repeated identical prompts from #1960.
    env["AELFRICE_SKIP_SEEN_BELIEFS"] = "0"
    store = MemoryStore(env["AELFRICE_DB"])
    matching_a = _mk("m1", "The billing worker retries a failed charge three times.")
    matching_b = _mk("m2", "The billing worker waits ten minutes between retries.")
    unseen = _mk("u1", "The office plants are watered every Friday morning.")
    for b in (matching_a, matching_b, unseen):
        store.insert_belief(b)
    store.close()

    payload = json.dumps({
        "hook_event_name": "UserPromptSubmit",
        "session_id": "sess-2042",
        "prompt": "How does the billing worker retry a charge?",
        "cwd": env["HOME"],
    })
    before = [
        _run(env, "aelf-hook", stdin=payload),
        _run(env, "aelf-hook", stdin=payload),
    ]
    for proc in before:
        assert proc.returncode == 0, proc.stderr
        assert matching_a.content in proc.stdout
        assert unseen.content not in proc.stdout

    fb = _run(env, "aelf", "feedback", matching_a.id, "used")
    assert fb.returncode == 0, fb.stderr

    after = _run(env, "aelf-hook", stdin=payload)
    assert after.returncode == 0, after.stderr
    assert unseen.content in after.stdout

    follow_up = _run(env, "aelf-hook", stdin=payload)
    assert follow_up.returncode == 0, follow_up.stderr
    assert unseen.content not in follow_up.stdout


def test_exposure_and_non_posterior_events_do_not_move_confidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AELFRICE_EXPLORATION", raising=False)
    monkeypatch.chdir(tmp_path)
    store = MemoryStore(str(tmp_path / "memory.db"))
    try:
        b1 = _mk("b1", "The billing worker retries a failed charge three times.")
        locked = _mk("lk", "Never drop production tables.", lock=LOCK_USER)
        unseen = _mk("u1", "The office plants are watered every Friday morning.")
        for b in (b1, locked, unseen):
            store.insert_belief(b)

        assert store.has_confidence_moved() is False
        assert is_exploration_enabled(start=tmp_path, store=store) is False

        record_retrieval(store, [b1])
        apply_feedback(store, locked.id, 1.0, "user")
        store.insert_feedback_event(b1.id, 0.0, "promote:user", "2026-07-31T00:00:00Z")

        assert store.has_confidence_moved() is False
        assert is_exploration_enabled(start=tmp_path, store=store) is False

        apply_feedback(store, b1.id, 1.0, "user")
        assert store.has_confidence_moved() is True
        assert is_exploration_enabled(start=tmp_path, store=store) is True
    finally:
        store.close()


def test_explicit_disable_overrides_confidence_moved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AELFRICE_EXPLORATION", raising=False)
    store = MemoryStore(str(tmp_path / "memory.db"))
    try:
        b1 = _mk("b1", "The billing worker retries a failed charge three times.")
        b2 = _mk("b2", "The billing worker waits ten minutes between retries.")
        unseen = _mk("u1", "The office plants are watered every Friday morning.")
        for b in (b1, b2, unseen):
            store.insert_belief(b)
        apply_feedback(store, b1.id, 1.0, "user")

        project = tmp_path / "proj"
        project.mkdir()
        (project / ".aelfrice.toml").write_text(
            "[retrieval]\nexploration_enabled = false\n", encoding="utf-8"
        )
        assert is_exploration_enabled(start=project, store=store) is False

        monkeypatch.setenv("AELFRICE_EXPLORATION", "0")
        assert is_exploration_enabled(start=tmp_path, store=store) is False

        out = _substitute_exploration_slots(
            [b1, b2],
            session_id="s1",
            query="billing worker retry",
            store=store,
            serr=sys.stderr,
            cwd=tmp_path,
        )
        assert out == [b1, b2]
    finally:
        store.close()


def test_cadence_zero_disables_even_after_confidence_moves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AELFRICE_EXPLORATION", raising=False)
    monkeypatch.setenv("AELFRICE_EXPLORATION_CADENCE", "0")
    monkeypatch.chdir(tmp_path)
    store = MemoryStore(str(tmp_path / "memory.db"))
    try:
        b1 = _mk("b1", "The billing worker retries a failed charge three times.")
        b2 = _mk("b2", "The billing worker waits ten minutes between retries.")
        unseen = _mk("u1", "The office plants are watered every Friday morning.")
        for b in (b1, b2, unseen):
            store.insert_belief(b)
        apply_feedback(store, b1.id, 1.0, "user")

        out = _substitute_exploration_slots(
            [b1, b2],
            session_id="s1",
            query="billing worker retry",
            store=store,
            serr=sys.stderr,
            cwd=tmp_path,
        )
        assert out == [b1, b2]
    finally:
        store.close()


def test_legacy_feedback_history_without_marker_counts_as_moved(tmp_path: Path) -> None:
    store = MemoryStore(str(tmp_path / "memory.db"))
    try:
        b1 = _mk("b1", "The billing worker retries a failed charge three times.")
        store.insert_belief(b1)
        store.insert_feedback_event(b1.id, 1.0, "user", "2026-07-31T00:00:00Z")
        assert store.get_schema_meta(SCHEMA_META_CONFIDENCE_MOVED) is None
        assert store.has_confidence_moved() is True
    finally:
        store.close()


def test_unseen_exploration_pool_excludes_locked_retired_and_seen(tmp_path: Path) -> None:
    store = MemoryStore(str(tmp_path / "memory.db"))
    try:
        unseen = _mk("u1", "The office plants are watered every Friday morning.")
        locked = _mk("lk", "Never drop production tables.", lock=LOCK_USER)
        retired = _mk("rt", "Old office schedule.")
        shown = _mk("sh", "Already injected fact.")
        fed = _mk("fd", "Already given feedback.")
        for b in (unseen, locked, retired, shown, fed):
            store.insert_belief(b)
        store.soft_delete_belief(retired.id)
        store.record_injection_event(
            session_id="s1",
            turn_id="t1",
            belief_id=shown.id,
            injected_at="2026-07-31T00:00:00Z",
            source="ups",
            active_consumers=[],
        )
        store.insert_feedback_event(fed.id, 1.0, "user", "2026-07-31T00:00:00Z")
        assert store.unseen_exploration_pool() == [unseen.id]
    finally:
        store.close()


def test_bm25_ignores_high_df_stopwords_but_keeps_negation_and_pronouns(
    tmp_path: Path,
) -> None:
    from aelfrice.bm25 import BM25Index

    store = MemoryStore(str(tmp_path / "memory.db"))
    try:
        m = _mk("m1", "The billing worker retries a failed charge.")
        u = _mk("u1", "The office plants are watered every Friday morning.")
        n_only = _mk("n_not", "Do not deploy without migrations.")
        it_only = _mk("n_it", "Restart IT gateway processes gracefully.")
        for b in (m, u, n_only, it_only):
            store.insert_belief(b)
        idx = BM25Index.build(store, anchor_weight=0)
        assert [
            bid for bid, _ in idx.score("How does the billing worker retry a charge?")
        ] == [m.id]
        assert [bid for bid, _ in idx.score("not")] == [n_only.id]
        assert [bid for bid, _ in idx.score("IT")] == [it_only.id]
    finally:
        store.close()


def test_first_turn_shortcut_does_not_repeat_when_draw_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AELFRICE_EXPLORATION", raising=False)
    monkeypatch.delenv("AELFRICE_EXPLORATION_CADENCE", raising=False)
    monkeypatch.chdir(tmp_path)
    store = MemoryStore(str(tmp_path / "memory.db"))
    try:
        lk = _mk("lk", "Never drop production tables.", lock=LOCK_USER)
        b1 = _mk("b1", "The billing worker retries a failed charge three times.")
        b2 = _mk("b2", "The billing worker waits ten minutes between retries.")
        unseen = _mk("u1", "The office plants are watered every Friday morning.")
        for b in (lk, b1, b2, unseen):
            store.insert_belief(b)
        apply_feedback(store, b1.id, 1.0, "user")

        pool_calls: list[int] = []
        orig_pool = store.exploration_pool

        def _spy_pool(*args: object, **kwargs: object) -> list[str]:
            pool_calls.append(1)
            return orig_pool(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(store, "exploration_pool", _spy_pool)

        # Turn 1 (fire_idx=1) attempts the draw via the first-turn shortcut,
        # reaching the pool before seeing only locks can be displaced.
        assert _substitute_exploration_slots(
            [lk], session_id="s1", query="billing", store=store, serr=sys.stderr, cwd=tmp_path,
        ) == [lk]
        assert len(pool_calls) == 1
        pool_calls.clear()
        # Turn 2 (fire_idx=2) must NOT keep bypassing cadence=20.
        assert _substitute_exploration_slots(
            [b1, b2], session_id="s1", query="billing", store=store, serr=sys.stderr, cwd=tmp_path,
        ) == [b1, b2]
        assert pool_calls == []
    finally:
        store.close()


def test_unseen_exploration_pool_is_not_truncated_to_200(tmp_path: Path) -> None:
    store = MemoryStore(str(tmp_path / "memory.db"))
    try:
        for i in range(205):
            store.insert_belief(_mk(f"u{i:03d}", f"Unseen fact number {i}."))
        assert len(store.unseen_exploration_pool()) == 205
    finally:
        store.close()


def test_unseen_exploration_pool_respects_project_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace

    from aelfrice.models import BELIEF_SCOPE_GLOBAL

    store = MemoryStore(str(tmp_path / "memory.db"))
    try:
        same_ctx = replace(_mk("ctx_a", "Project A fact."), project_context="repo-a")
        other_ctx = replace(_mk("ctx_b", "Project B fact."), project_context="repo-b")
        blank_ctx = _mk("ctx_blank", "Cross-project unset fact.")
        global_other = replace(
            _mk("ctx_global", "Global fact."),
            scope=BELIEF_SCOPE_GLOBAL,
            project_context="repo-b",
        )
        for b in (same_ctx, other_ctx, blank_ctx, global_other):
            store.insert_belief(b)

        monkeypatch.setenv("AELFRICE_PROJECT_CONTEXT", "repo-a")
        assert store.unseen_exploration_pool() == [
            same_ctx.id,
            blank_ctx.id,
            global_other.id,
        ]
    finally:
        store.close()
