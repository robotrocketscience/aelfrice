"""Tests for session-scoped fading of unused beliefs (#2040, IB-26)."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import IO

import pytest

from aelfrice import hook
from aelfrice.deferred_feedback import RETRIEVAL_DRIVEN_FEEDBACK_SOURCE
from aelfrice.feedback import (
    ENV_SESSION_FADE,
    PROPAGATION_SOURCE_PREFIX,
    SESSION_FADE_DELTA,
    SESSION_FADE_REVERT_SOURCE_PREFIX,
    SESSION_FADE_SOURCE_PREFIX,
    apply_feedback,
    fade_unused_session_beliefs,
    is_session_fade_explicitly_enabled,
)
from aelfrice.models import (
    BELIEF_FACTUAL,
    EDGE_SUPPORTS,
    LOCK_NONE,
    LOCK_USER,
    Belief,
    Edge,
)
from aelfrice.retrieval import retrieve
from aelfrice.scoring import posterior_mean
from aelfrice.store import MemoryStore

pytestmark = pytest.mark.timeout(240)

_SCRIPTS_DIR = Path(sys.executable).parent
_CMD_TIMEOUT = 60


def _mk(
    bid: str,
    content: str,
    *,
    alpha: float = 0.6,
    beta: float = 1.0,
    lock_level: str = LOCK_NONE,
    scope: str = "project",
) -> Belief:
    return Belief(
        id=bid,
        content=content,
        content_hash=f"h_{bid}",
        alpha=alpha,
        beta=beta,
        type=BELIEF_FACTUAL,
        lock_level=lock_level,
        locked_at="2026-01-01T00:00:00Z" if lock_level == LOCK_USER else None,
        created_at="2026-01-01T00:00:00Z",
        last_retrieved_at=None,
        scope=scope,
    )


def _inject(store: MemoryStore, session_id: str, belief_ids: list[str], turn_id: str = "t1") -> None:
    for bid in belief_ids:
        store.record_injection_event(
            session_id=session_id,
            turn_id=turn_id,
            belief_id=bid,
            injected_at="2026-06-01T00:00:01+00:00",
            source="ups",
            active_consumers=[],
        )


def test_unused_retrieved_belief_fades_while_used_and_locked_do_not() -> None:
    store = MemoryStore(":memory:")
    try:
        kept = _mk("b_kept", "The deploy cache clears nightly by cron.")
        faded = _mk("b_faded", "The deploy cache clears nightly by systemd.")
        unseen = _mk("b_unseen", "Unrelated memory never retrieved in session two.")
        rule = _mk("b_rule", "Never alter deploy cache without a peer review.", alpha=9.0, beta=0.5, lock_level=LOCK_USER)
        for b in (kept, faded, unseen, rule):
            store.insert_belief(b)

        # Session 1: faded helped 3x, kept helped 1x.
        _inject(store, "s1", [kept.id, faded.id, rule.id])
        apply_feedback(store, kept.id, valence=1.0, source="user", now="2026-06-01T00:00:01Z")
        for _ in range(3):
            apply_feedback(store, faded.id, valence=1.0, source="user", now="2026-06-01T00:00:01Z")

        # Session 2 (same UTC second): both retrieved, only kept helped.
        _inject(store, "s2", [kept.id, faded.id, rule.id])
        apply_feedback(store, kept.id, valence=1.0, source="user", now="2026-06-01T00:00:01Z")

        res = fade_unused_session_beliefs(store, "s2", now="2026-06-01T00:00:02Z")
        assert [r.belief_id for r in res] == [faded.id]

        got_kept = store.get_belief(kept.id)
        got_faded = store.get_belief(faded.id)
        got_unseen = store.get_belief(unseen.id)
        got_rule = store.get_belief(rule.id)
        assert got_kept and got_faded and got_unseen and got_rule

        assert (got_kept.alpha, got_kept.beta) == (2.6, 1.0)
        assert (got_faded.alpha, got_faded.beta) == (3.6, 1.0 + SESSION_FADE_DELTA)
        assert (got_unseen.alpha, got_unseen.beta) == (0.6, 1.0)
        assert (got_rule.alpha, got_rule.beta) == (9.0, 0.5)
        assert posterior_mean(got_kept.alpha, got_kept.beta) > posterior_mean(got_faded.alpha, got_faded.beta)
    finally:
        store.close()


def test_stop_fade_is_idempotent_within_one_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryStore(":memory:")
    try:
        b = _mk("b1", "Deploy cache uses cron.", alpha=3.6, beta=1.0)
        store.insert_belief(b)
        txns: list[bool] = []
        real_txn = store.transaction

        def counting_txn(*, immediate: bool = False):
            txns.append(immediate)
            return real_txn(immediate=immediate)

        monkeypatch.setattr(store, "transaction", counting_txn)
        # No session injections -> zero transactions opened.
        assert fade_unused_session_beliefs(store, "empty-session", now="2026-06-01T00:00:01Z") == []
        assert txns == []

        _inject(store, "s1", [b.id], turn_id="t1")
        first = fade_unused_session_beliefs(store, "s1", now="2026-06-01T00:00:02Z")
        _inject(store, "s1", [b.id], turn_id="t2")
        second = fade_unused_session_beliefs(store, "s1", now="2026-06-01T00:00:03Z")
        assert len(first) == 1
        assert second == []
        # Only the firing call took a transaction; the non-firing second call did not.
        assert len(txns) == 2  # outer + inner apply_feedback on first call
        got = store.get_belief(b.id)
        assert got is not None
        assert got.beta == 1.0 + SESSION_FADE_DELTA
    finally:
        store.close()


def test_turn_by_turn_stop_reverts_tentative_fade_and_keeps_audit_sum() -> None:
    store = MemoryStore(":memory:")
    try:
        b = _mk("b1", "Deploy cache uses cron.", alpha=1.6, beta=1.0)
        store.insert_belief(b)
        _inject(store, "s1", [b.id], turn_id="t1")
        fade_unused_session_beliefs(store, "s1", now="2026-06-01T00:00:02Z")
        mid = store.get_belief(b.id)
        assert mid is not None and mid.beta == 1.0 + SESSION_FADE_DELTA

        apply_feedback(store, b.id, valence=1.0, source="user", now="2026-06-01T00:00:03Z")
        fade_unused_session_beliefs(store, "s1", now="2026-06-01T00:00:04Z")
        # Calling Stop again remains idempotent.
        fade_unused_session_beliefs(store, "s1", now="2026-06-01T00:00:05Z")

        end = store.get_belief(b.id)
        assert end is not None
        assert (end.alpha, end.beta) == (2.6, 1.0)
        events = store.list_feedback_events(belief_id=b.id)
        fade_net = sum(
            ev.valence for ev in events
            if ev.source.startswith((SESSION_FADE_SOURCE_PREFIX, SESSION_FADE_REVERT_SOURCE_PREFIX))
        )
        assert fade_net == pytest.approx(0.0)
    finally:
        store.close()


@pytest.mark.parametrize("flag_val", ["0", "false", "no", "off"])
def test_kill_switch_disables_session_fade(flag_val: str) -> None:
    store = MemoryStore(":memory:")
    try:
        b = _mk("b1", "Deploy cache uses cron.", alpha=3.6, beta=1.0)
        store.insert_belief(b)
        _inject(store, "s1", [b.id])
        res = fade_unused_session_beliefs(
            store, "s1", env={ENV_SESSION_FADE: flag_val},
        )
        assert res == []
        got = store.get_belief(b.id)
        assert got is not None and got.beta == 1.0
    finally:
        store.close()


@pytest.mark.parametrize(
    "non_use_source",
    ["hook", RETRIEVAL_DRIVEN_FEEDBACK_SOURCE, f"{PROPAGATION_SOURCE_PREFIX}user"],
)
def test_non_direct_use_sources_do_not_prevent_fading(non_use_source: str) -> None:
    store = MemoryStore(":memory:")
    try:
        b = _mk("b1", "Deploy cache uses cron.", alpha=3.6, beta=1.0)
        store.insert_belief(b)
        _inject(store, "s1", [b.id])
        apply_feedback(
            store, b.id, valence=0.1, source=non_use_source,
            update_posterior=False, now="2026-06-01T00:00:02Z",
        )
        res = fade_unused_session_beliefs(store, "s1", now="2026-06-01T00:00:03Z")
        assert len(res) == 1
        got = store.get_belief(b.id)
        assert got is not None and got.beta == 1.0 + SESSION_FADE_DELTA
    finally:
        store.close()


def test_neighbor_propagation_does_not_shield_unused_belief() -> None:
    store = MemoryStore(":memory:")
    try:
        src = _mk("b_src", "Deploy cache uses cron.", alpha=1.6, beta=1.0)
        dst = _mk("b_dst", "Deploy cache uses systemd.", alpha=3.6, beta=1.0)
        store.insert_belief(src)
        store.insert_belief(dst)
        store.insert_edge(Edge(src=src.id, dst=dst.id, type=EDGE_SUPPORTS, weight=1.0))

        _inject(store, "s1", [src.id, dst.id])
        apply_feedback(store, src.id, valence=1.0, source="user", now="2026-06-01T00:00:02Z")
        mid_dst = store.get_belief(dst.id)
        assert mid_dst is not None and mid_dst.alpha > 3.6 and mid_dst.beta == 1.0

        res = fade_unused_session_beliefs(store, "s1", now="2026-06-01T00:00:03Z")
        assert [r.belief_id for r in res] == [dst.id]
        got_dst = store.get_belief(dst.id)
        assert got_dst is not None and got_dst.beta == 1.0 + SESSION_FADE_DELTA
    finally:
        store.close()


def test_negative_session_feedback_avoids_double_penalty() -> None:
    store = MemoryStore(":memory:")
    try:
        b = _mk("b1", "Deploy cache uses cron.", alpha=3.6, beta=1.0)
        store.insert_belief(b)
        _inject(store, "s1", [b.id])
        apply_feedback(store, b.id, valence=-0.2, source="sentiment_inferred", now="2026-06-01T00:00:02Z")
        res = fade_unused_session_beliefs(store, "s1", now="2026-06-01T00:00:03Z")
        assert len(res) == 1
        got = store.get_belief(b.id)
        assert got is not None
        assert got.beta == pytest.approx(1.0 + SESSION_FADE_DELTA)
    finally:
        store.close()


def test_retired_and_foreign_beliefs_are_skipped_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryStore(":memory:")
    try:
        retired = _mk("b_ret", "Retired belief.")
        foreign = _mk("b_for", "Foreign peer belief.", scope="shared:peer-a")
        local = _mk("b_loc", "Local unused belief.")
        for b in (retired, foreign, local):
            store.insert_belief(b)
        _inject(store, "s1", [retired.id, foreign.id, local.id])
        store.soft_delete_belief(retired.id, "2026-06-01T00:00:02Z")
        monkeypatch.setattr(
            store,
            "find_foreign_owner",
            lambda bid: "peer-a" if bid == foreign.id else None,
        )

        res = fade_unused_session_beliefs(store, "s1", now="2026-06-01T00:00:03Z")
        assert [r.belief_id for r in res] == [local.id]
        got_for = store.get_belief(foreign.id)
        assert got_for is not None and got_for.beta == 1.0
    finally:
        store.close()


def test_locking_mid_session_protects_from_further_fading() -> None:
    store = MemoryStore(":memory:")
    try:
        b = _mk("b1", "Deploy cache uses cron.", alpha=3.6, beta=1.0)
        store.insert_belief(b)
        _inject(store, "s1", [b.id])
        b.lock_level = LOCK_USER
        b.locked_at = "2026-06-01T00:00:02Z"
        store.update_belief(b)
        res = fade_unused_session_beliefs(store, "s1", now="2026-06-01T00:00:03Z")
        assert res == []
        got = store.get_belief(b.id)
        assert got is not None and got.beta == 1.0
    finally:
        store.close()


def test_fallback_without_watermark_row_uses_timestamp() -> None:
    store = MemoryStore(":memory:")
    try:
        # Fresh stores must not create session_fade_watermarks on open.
        tbl = store._conn.execute(  # pyright: ignore[reportPrivateUsage]
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='session_fade_watermarks'"
        ).fetchone()
        assert tbl is None

        kept = _mk("b_kept", "Deploy cache uses cron.", alpha=1.6, beta=1.0)
        faded = _mk("b_faded", "Deploy cache uses systemd.", alpha=2.6, beta=1.0)
        store.insert_belief(kept)
        store.insert_belief(faded)
        # Raw SQL insert without session_fade_watermarks row.
        for bid in (kept.id, faded.id):
            store._conn.execute(  # pyright: ignore[reportPrivateUsage]
                "INSERT INTO injection_events "
                "(session_id, turn_id, belief_id, injected_at, source, active_consumers) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                ("raw-s2", "t1", bid, "2026-06-01T00:05:00+00:00", "ups", "[]"),
            )
        store._commit()  # pyright: ignore[reportPrivateUsage]
        apply_feedback(store, faded.id, valence=1.0, source="user", now="2026-06-01T00:01:00Z")
        apply_feedback(store, kept.id, valence=1.0, source="user", now="2026-06-01T00:06:00Z")

        res = fade_unused_session_beliefs(store, "raw-s2", now="2026-06-01T00:07:00Z")
        assert [r.belief_id for r in res] == [faded.id]
        hits = retrieve(store, "deploy cache", user_locks=())
        contents = [h.content for h in hits]
        assert contents.index(kept.content) < contents.index(faded.content)
    finally:
        store.close()


def _script(name: str) -> str:
    for suffix in ("", ".exe", ".cmd", ".bat"):
        candidate = _SCRIPTS_DIR / f"{name}{suffix}"
        if candidate.exists():
            return str(candidate)
    raise AssertionError(f"missing console script {name}")


def _run(env: dict[str, str], *argv: str, stdin: str | None = None) -> str:
    proc = subprocess.run(
        [_script(argv[0]), *argv[1:]],
        env=env,
        input=stdin,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=_CMD_TIMEOUT,
        cwd=env["HOME"],
        check=False,
    )
    assert proc.returncode == 0, f"{argv!r} failed: {proc.stderr}"
    return proc.stdout


def test_two_sessions_subprocess_fade_keeps_lock_in_place(tmp_path: Path) -> None:
    root = tmp_path / "store"
    (root / "home").mkdir(parents=True)
    env = dict(os.environ)
    env.pop("ANTHROPIC_API_KEY", None)
    env.update(
        HOME=str(root / "home"),
        AELFRICE_DB=str(root / "memory.db"),
        AELFRICE_USER_DB=str(root / "user" / "memory.db"),
        AELFRICE_TRANSCRIPTS_DIR=str(root / "transcripts"),
        AELFRICE_CORE_GATE_BACKGROUND="0",
    )
    s = MemoryStore(env["AELFRICE_DB"])
    try:
        kept = _mk("k1", "The deploy pipeline cache is cleared nightly by cron.")
        faded = _mk("f1", "The deploy pipeline cache is cleared nightly by systemd.")
        s.insert_belief(kept)
        s.insert_belief(faded)
    finally:
        s.close()

    rule = "Deploy pipeline cache changes need a second reviewer."
    _run(env, "aelf", "lock", rule)
    query = "deploy pipeline cache cleared nightly"

    _run(env, "aelf-hook", stdin=json.dumps({
        "hook_event_name": "UserPromptSubmit", "session_id": "sub-1",
        "prompt": query, "cwd": env["HOME"],
    }))
    for bid in (kept.id, faded.id, faded.id, faded.id):
        _run(env, "aelf", "feedback", bid, "used")

    before = [h["content"] for h in json.loads(_run(env, "aelf", "search", "--json", query))]
    assert before.index(rule) == 0
    assert before.index(faded.content) < before.index(kept.content)

    for _ in range(3):
        _run(env, "aelf-hook", stdin=json.dumps({
            "hook_event_name": "UserPromptSubmit", "session_id": "sub-2",
            "prompt": query, "cwd": env["HOME"],
        }))
    _run(env, "aelf", "feedback", kept.id, "used")
    _run(env, "aelf-stop-hook", stdin=json.dumps({
        "hook_event_name": "Stop", "session_id": "sub-2", "cwd": env["HOME"],
    }))

    after = [h["content"] for h in json.loads(_run(env, "aelf", "search", "--json", query))]
    assert after.index(rule) == before.index(rule)
    assert after.index(kept.content) < after.index(faded.content)


def test_interleaved_prompt_stop_sentiment_turn_cycle(tmp_path: Path) -> None:
    root = tmp_path / "interleaved"
    (root / "home").mkdir(parents=True)
    env = dict(os.environ)
    env.pop("ANTHROPIC_API_KEY", None)
    env.update(
        HOME=str(root / "home"),
        AELFRICE_DB=str(root / "memory.db"),
        AELFRICE_USER_DB=str(root / "user" / "memory.db"),
        AELFRICE_TRANSCRIPTS_DIR=str(root / "transcripts"),
        AELFRICE_CORE_GATE_BACKGROUND="0",
    )
    s = MemoryStore(env["AELFRICE_DB"])
    try:
        helped = _mk("h1", "The deploy pipeline cache is cleared nightly by cron.", alpha=1.6, beta=1.0)
        s.insert_belief(helped)
    finally:
        s.close()

    # Turn 1 injects helped, then Stop tentatively fades it.
    _run(env, "aelf-hook", stdin=json.dumps({
        "hook_event_name": "UserPromptSubmit", "session_id": "inter-1",
        "prompt": "deploy pipeline cache cleared nightly", "cwd": env["HOME"],
    }))
    _run(env, "aelf-stop-hook", stdin=json.dumps({
        "hook_event_name": "Stop", "session_id": "inter-1", "cwd": env["HOME"],
    }))
    s_mid = MemoryStore(env["AELFRICE_DB"])
    try:
        mid = s_mid.get_belief("h1")
        assert mid is not None
        assert mid.beta == 1.0 + SESSION_FADE_DELTA
    finally:
        s_mid.close()

    # Turn 2 gives positive sentiment feedback on Turn 1, then Stop reverts the fade.
    _run(env, "aelf-hook", stdin=json.dumps({
        "hook_event_name": "UserPromptSubmit", "session_id": "inter-1",
        "prompt": "Thanks, that worked!", "cwd": env["HOME"],
    }))
    _run(env, "aelf-stop-hook", stdin=json.dumps({
        "hook_event_name": "Stop", "session_id": "inter-1", "cwd": env["HOME"],
    }))

    s2 = MemoryStore(env["AELFRICE_DB"])
    try:
        got = s2.get_belief("h1")
        assert got is not None
        assert got.alpha > 1.6
        assert got.beta == 1.0
    finally:
        s2.close()


def _seed_capture_fade_store(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    root = tmp_path / "capture_fade"
    (root / "home").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.pop("ANTHROPIC_API_KEY", None)
    env.pop(ENV_SESSION_FADE, None)
    env.pop("AELFRICE_USED_MEMORY_CAPTURE", None)
    env.update(
        HOME=str(root / "home"),
        AELFRICE_DB=str(root / "memory.db"),
        AELFRICE_USER_DB=str(root / "user" / "memory.db"),
        AELFRICE_TRANSCRIPTS_DIR=str(root / "transcripts"),
        AELFRICE_CORE_GATE_BACKGROUND="0",
    )
    s = MemoryStore(env["AELFRICE_DB"])
    try:
        s.insert_belief(
            _mk("c1", "The deploy pipeline cache is cleared nightly by cron.", alpha=1.6, beta=1.0)
        )
    finally:
        s.close()
    return root / "home", env


def _used_memory_report_count(db_path: str) -> int:
    s = MemoryStore(db_path)
    try:
        row = s._conn.execute(  # pyright: ignore[reportPrivateUsage]
            "SELECT COUNT(*) FROM used_memory_reports"
        ).fetchone()
        return int(row[0]) if row is not None else 0
    finally:
        s.close()


def test_stop_skips_session_fade_when_used_memory_capture_env_is_enabled(
    tmp_path: Path,
) -> None:
    home, env = _seed_capture_fade_store(tmp_path)
    env["AELFRICE_USED_MEMORY_CAPTURE"] = "1"
    _run(env, "aelf-hook", stdin=json.dumps({
        "hook_event_name": "UserPromptSubmit", "session_id": "cap-env-1",
        "prompt": "deploy pipeline cache cleared nightly", "cwd": str(home),
    }))
    _run(env, "aelf-stop-hook", stdin=json.dumps({
        "hook_event_name": "Stop", "session_id": "cap-env-1", "cwd": str(home),
        "last_assistant_message": "Done.\nAELF-USED: none",
    }))
    assert _used_memory_report_count(env["AELFRICE_DB"]) == 1
    s = MemoryStore(env["AELFRICE_DB"])
    try:
        got = s.get_belief("c1")
        assert got is not None and got.beta == 1.0
        fade_events = [
            ev for ev in s.list_feedback_events(belief_id="c1")
            if ev.source.startswith(SESSION_FADE_SOURCE_PREFIX)
        ]
        assert fade_events == []
    finally:
        s.close()


def test_stop_skips_session_fade_when_used_memory_capture_toml_is_enabled(
    tmp_path: Path,
) -> None:
    home, env = _seed_capture_fade_store(tmp_path)
    proj = home / "proj"
    proj.mkdir()
    (proj / ".git").mkdir()
    (proj / ".aelfrice.toml").write_text(
        "[hook]\nused_memory_capture = true\n", encoding="utf-8",
    )
    _run(env, "aelf-hook", stdin=json.dumps({
        "hook_event_name": "UserPromptSubmit", "session_id": "cap-toml-1",
        "prompt": "deploy pipeline cache cleared nightly", "cwd": str(proj),
    }))
    _run(env, "aelf-stop-hook", stdin=json.dumps({
        "hook_event_name": "Stop", "session_id": "cap-toml-1", "cwd": str(proj),
        "last_assistant_message": "Done.\nAELF-USED: none",
    }))
    assert _used_memory_report_count(env["AELFRICE_DB"]) == 1
    s = MemoryStore(env["AELFRICE_DB"])
    try:
        got = s.get_belief("c1")
        assert got is not None and got.beta == 1.0
    finally:
        s.close()


def test_stop_runs_session_fade_when_explicitly_enabled_with_used_memory_capture(
    tmp_path: Path,
) -> None:
    home, env = _seed_capture_fade_store(tmp_path)
    env["AELFRICE_USED_MEMORY_CAPTURE"] = "1"
    env[ENV_SESSION_FADE] = "1"
    _run(env, "aelf-hook", stdin=json.dumps({
        "hook_event_name": "UserPromptSubmit", "session_id": "cap-optin-1",
        "prompt": "deploy pipeline cache cleared nightly", "cwd": str(home),
    }))
    _run(env, "aelf-stop-hook", stdin=json.dumps({
        "hook_event_name": "Stop", "session_id": "cap-optin-1", "cwd": str(home),
        "last_assistant_message": "Done.\nAELF-USED: none",
    }))
    assert _used_memory_report_count(env["AELFRICE_DB"]) == 1
    s = MemoryStore(env["AELFRICE_DB"])
    try:
        got = s.get_belief("c1")
        assert got is not None and got.beta == 1.0 + SESSION_FADE_DELTA
    finally:
        s.close()


def test_is_session_fade_explicitly_enabled_requires_explicit_truthy() -> None:
    assert is_session_fade_explicitly_enabled({ENV_SESSION_FADE: "1"}) is True
    assert is_session_fade_explicitly_enabled({ENV_SESSION_FADE: "true"}) is True
    assert is_session_fade_explicitly_enabled({ENV_SESSION_FADE: "TRUE"}) is True
    assert is_session_fade_explicitly_enabled({ENV_SESSION_FADE: " yes "}) is True
    assert is_session_fade_explicitly_enabled({ENV_SESSION_FADE: "on"}) is True

    assert is_session_fade_explicitly_enabled({}) is False
    for raw in ("", "   ", "0", "false", "no", "off", "flase", "maybe"):
        assert is_session_fade_explicitly_enabled({ENV_SESSION_FADE: raw}) is False


def test_stop_skips_session_fade_on_unrecognized_env_value_with_capture(
    tmp_path: Path,
) -> None:
    home, env = _seed_capture_fade_store(tmp_path)
    env["AELFRICE_USED_MEMORY_CAPTURE"] = "1"
    env[ENV_SESSION_FADE] = "flase"
    _run(env, "aelf-hook", stdin=json.dumps({
        "hook_event_name": "UserPromptSubmit", "session_id": "cap-typo-1",
        "prompt": "deploy pipeline cache cleared nightly", "cwd": str(home),
    }))
    _run(env, "aelf-stop-hook", stdin=json.dumps({
        "hook_event_name": "Stop", "session_id": "cap-typo-1", "cwd": str(home),
        "last_assistant_message": "Done.\nAELF-USED: none",
    }))
    assert _used_memory_report_count(env["AELFRICE_DB"]) == 1
    s = MemoryStore(env["AELFRICE_DB"])
    try:
        got = s.get_belief("c1")
        assert got is not None and got.beta == 1.0
        fade_events = [
            ev for ev in s.list_feedback_events(belief_id="c1")
            if ev.source.startswith(SESSION_FADE_SOURCE_PREFIX)
        ]
        assert fade_events == []
    finally:
        s.close()


def test_stop_resolves_used_memory_capture_once_and_skips_fade(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home, env = _seed_capture_fade_store(tmp_path)
    proj = home / "proj"
    proj.mkdir()
    (proj / ".git").mkdir()
    (proj / ".aelfrice.toml").write_text(
        "[hook]\nused_memory_capture = true\n", encoding="utf-8",
    )
    _run(env, "aelf-hook", stdin=json.dumps({
        "hook_event_name": "UserPromptSubmit", "session_id": "cap-once-1",
        "prompt": "deploy pipeline cache cleared nightly", "cwd": str(proj),
    }))
    for key in (
        "HOME",
        "AELFRICE_DB",
        "AELFRICE_USER_DB",
        "AELFRICE_TRANSCRIPTS_DIR",
        "AELFRICE_CORE_GATE_BACKGROUND",
    ):
        monkeypatch.setenv(key, env[key])
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv(ENV_SESSION_FADE, raising=False)
    monkeypatch.delenv("AELFRICE_USED_MEMORY_CAPTURE", raising=False)
    orig_resolve = hook._resolve_used_memory_capture  # pyright: ignore[reportPrivateUsage]
    calls: list[bool] = []

    def _counting_resolve(
        *,
        start: Path | None = None,
        env: Mapping[str, str] | None = None,
        stderr: IO[str] | None = None,
    ) -> bool:
        result = orig_resolve(start=start, env=env, stderr=stderr)
        calls.append(result)
        return result

    monkeypatch.setattr(hook, "_resolve_used_memory_capture", _counting_resolve)
    hook.stop(
        stdin=io.StringIO(json.dumps({
            "hook_event_name": "Stop", "session_id": "cap-once-1", "cwd": str(proj),
            "last_assistant_message": "Done.\nAELF-USED: none",
        })),
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        env=env,
    )
    assert calls == [True]
    assert _used_memory_report_count(env["AELFRICE_DB"]) == 1
    s = MemoryStore(env["AELFRICE_DB"])
    try:
        got = s.get_belief("c1")
        assert got is not None and got.beta == 1.0
    finally:
        s.close()
