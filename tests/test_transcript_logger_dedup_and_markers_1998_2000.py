"""Tests for #1998, #1999, #2000 (transcript logger dedup, large turns, skipped markers)."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import pytest

from aelfrice import context_rebuilder as cr
from aelfrice import hook
from aelfrice import transcript_logger as tl
from aelfrice.models import BELIEF_FACTUAL, LOCK_NONE, Belief
from aelfrice.store import MemoryStore


@pytest.fixture
def isolated_logger_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, Path]:
    db_path = tmp_path / "brain.db"
    tdir = tmp_path / "transcripts"
    monkeypatch.setenv("AELFRICE_DB", str(db_path))
    monkeypatch.setenv("AELFRICE_TRANSCRIPTS_DIR", str(tdir))
    return db_path, tdir


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_large_turn_over_tail_read_bytes_logged_once_1999(
    isolated_logger_env: tuple[Path, Path],
) -> None:
    _, tdir = isolated_logger_env
    assert tl._TAIL_READ_BYTES == 65536  # pyright: ignore[reportPrivateUsage]
    large_prompt = (
        "Always verify large multi-paragraph requirements cleanly. " * 1300
    )
    assert len(large_prompt.encode("utf-8")) > 70_000
    payload: dict[str, object] = {
        "hook_event_name": "UserPromptSubmit",
        "session_id": "sess-1999",
        "prompt": large_prompt,
    }
    assert tl.main(stdin=io.StringIO(json.dumps(payload)), stderr=io.StringIO()) == 0
    assert tl.main(stdin=io.StringIO(json.dumps(payload)), stderr=io.StringIO()) == 0

    rows = [r for r in _read_jsonl(tdir / "turns.jsonl") if "role" in r]
    assert len(rows) == 1
    assert rows[0]["text"] == large_prompt


def test_prompt_id_dedup_across_intervening_session_rotation_and_delay_2000(
    isolated_logger_env: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, tdir = isolated_logger_env
    cur_ts = ["2026-12-01T00:00:00Z"]
    monkeypatch.setattr(tl, "_now_iso", lambda: cur_ts[0])
    monkeypatch.setattr(tl, "_spawn_background_ingest", lambda _p: False)

    def send(payload: dict[str, object]) -> None:
        assert tl.main(stdin=io.StringIO(json.dumps(payload)), stderr=io.StringIO()) == 0

    # 1. Intervening turn from another session + PostCompact marker.
    p_intervene = {
        "hook_event_name": "UserPromptSubmit",
        "session_id": "sess-a",
        "prompt_id": "pid-intervene-1",
        "prompt": "Always prefer linear fast-forward merges on main.",
    }
    p_other_sess = {
        "hook_event_name": "UserPromptSubmit",
        "session_id": "sess-b",
        "prompt_id": "pid-other-sess-1",
        "prompt": "We deploy worker processes with systemd units cleanly.",
    }
    send(p_intervene)
    send(p_other_sess)
    cur_ts[0] = "2026-12-01T00:00:01Z"
    send({"hook_event_name": "PostCompact", "session_id": "sess-b"})
    send(p_intervene)

    # 2. Delay > DUP_WINDOW_SECONDS with same host prompt_id.
    p_delay = {
        "hook_event_name": "UserPromptSubmit",
        "session_id": "sess-a",
        "prompt_id": "pid-delay-1",
        "prompt": "Keep schema migrations idempotent across restarts.",
    }
    cur_ts[0] = "2026-12-01T00:00:02Z"
    send(p_delay)
    cur_ts[0] = "2026-12-01T00:00:20Z"
    send(p_delay)

    # 3. Missing prompt_id keeps text-and-time guard unchanged.
    p_no_pid = {
        "hook_event_name": "UserPromptSubmit",
        "session_id": "sess-a",
        "prompt": "Store audit entries without dropping raw metadata fields.",
    }
    cur_ts[0] = "2026-12-01T00:01:00Z"
    send(p_no_pid)
    cur_ts[0] = "2026-12-01T00:01:01Z"
    send(p_no_pid)
    cur_ts[0] = "2026-12-01T00:01:10Z"
    send(p_no_pid)

    live_before_rotate = [r for r in _read_jsonl(tdir / "turns.jsonl") if "role" in r]
    assert sum(1 for r in live_before_rotate if r.get("turn_id") == "pid-intervene-1") == 1
    assert sum(1 for r in live_before_rotate if r.get("turn_id") == "pid-other-sess-1") == 1
    assert sum(1 for r in live_before_rotate if r.get("turn_id") == "pid-delay-1") == 1
    assert sum(1 for r in live_before_rotate if r["text"] == p_no_pid["prompt"]) == 2

    # 4. PreCompact rotation + PostCompact marker between two copies of same prompt_id.
    p_rotate = {
        "hook_event_name": "UserPromptSubmit",
        "session_id": "sess-a",
        "prompt_id": "pid-rotate-1",
        "prompt": "Flush buffered telemetry before closing the store handle.",
    }
    cur_ts[0] = "2026-12-01T00:02:00Z"
    send(p_rotate)
    cur_ts[0] = "2026-12-01T00:02:01Z"
    send({"hook_event_name": "PreCompact", "session_id": "sess-a"})
    cur_ts[0] = "2026-12-01T00:02:02Z"
    send({"hook_event_name": "PostCompact", "session_id": "sess-a"})
    send(p_rotate)

    archives = list((tdir / tl.ARCHIVE_DIRNAME).glob("turns-*.jsonl"))
    assert len(archives) == 1
    archived_turns = [r for r in _read_jsonl(archives[0]) if "role" in r]
    live_after_rotate = [r for r in _read_jsonl(tdir / "turns.jsonl") if "role" in r]
    assert sum(1 for r in archived_turns if r.get("turn_id") == "pid-rotate-1") == 1
    assert sum(1 for r in live_after_rotate if r.get("turn_id") == "pid-rotate-1") == 0


def test_dropped_prompt_writes_joinable_marker_without_polluting_rebuilder_1998(
    isolated_logger_env: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AELFRICE_SKIP_SEEN_BELIEFS", "0")
    db_path, tdir = isolated_logger_env
    seed_content = "cellar door barrels casks storage rule must stay durable"
    store = MemoryStore(str(db_path))
    try:
        store.insert_belief(
            Belief(
                id="b-1998-match",
                content=seed_content,
                content_hash=hashlib.sha256(seed_content.encode("utf-8")).hexdigest(),
                alpha=3.0,
                beta=1.0,
                type=BELIEF_FACTUAL,
                lock_level=LOCK_NONE,
                locked_at=None,
                created_at="2026-12-01T00:00:00Z",
                last_retrieved_at=None,
                session_id="seed",
            )
        )
    finally:
        store.close()

    sched_text = "Check cellar door barrels casks storage inventory now."
    host_log = tmp_path / "host_transcript.jsonl"
    host_log.write_text(
        json.dumps(
            {
                "type": "user",
                "sessionId": "sess-1998",
                "isMeta": True,
                "turnOrigin": "scheduled",
                "message": {"role": "user", "content": sched_text},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    sched_payload = {
        "hook_event_name": "UserPromptSubmit",
        "session_id": "sess-1998",
        "prompt_id": "pid-sched-1998",
        "prompt": sched_text,
        "transcript_path": str(host_log),
    }
    shell_payload = {
        "hook_event_name": "UserPromptSubmit",
        "session_id": "sess-1998",
        "prompt_id": "pid-shell-1998",
        "prompt": "git grep cellar door barrels casks storage",
    }

    for payload in (sched_payload, shell_payload):
        assert (
            hook.main(
                ["--host", "claude"],
                stdin=io.StringIO(json.dumps(payload)),
                stdout=io.StringIO(),
                stderr=io.StringIO(),
            )
            == 0
        )
        assert (
            tl.main(stdin=io.StringIO(json.dumps(payload)), stderr=io.StringIO())
            == 0
        )

    store = MemoryStore(str(db_path), read_only=True)
    try:
        ev_rows = store._conn.execute(  # pyright: ignore[reportPrivateUsage]
            "SELECT DISTINCT turn_id FROM injection_events ORDER BY id"
        ).fetchall()
        injected_turn_ids = {str(r["turn_id"]) for r in ev_rows}
    finally:
        store.close()

    assert "pid-sched-1998" in injected_turn_ids
    assert "pid-shell-1998" in injected_turn_ids

    turns_file = tdir / "turns.jsonl"
    records = _read_jsonl(turns_file)
    markers = {
        str(rec["turn_id"]): rec
        for rec in records
        if rec.get("event") == "prompt_skipped"
    }
    assert "pid-sched-1998" in markers
    assert markers["pid-sched-1998"]["reason"] == "scheduled"
    assert "pid-shell-1998" in markers
    assert markers["pid-shell-1998"]["reason"] in {"scaffolding", "noise"}
    for marker in markers.values():
        assert "role" not in marker
        assert "text" not in marker

    # Rebuilder recent-turns reader keeps only real turns, ignoring markers.
    assert cr.read_recent_turns_aelfrice(turns_file, 10) == []
