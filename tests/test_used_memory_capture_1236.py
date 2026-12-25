"""Tests for opt-in capture-only agent-reported used-memory IDs (#1236)."""
from __future__ import annotations

import hashlib
import io
import json
import sqlite3
from pathlib import Path
from typing import cast

import pytest

from aelfrice.doctor import (
    DoctorReport,
    UsedMemoryCaptureStats,
    diagnose,
    format_report,
)
from aelfrice.feedback import fade_unused_session_beliefs
from aelfrice.hook import (
    _FRAMING_HEADER,  # pyright: ignore[reportPrivateUsage]
    _format_baseline_hits,  # pyright: ignore[reportPrivateUsage]
    _format_hits,  # pyright: ignore[reportPrivateUsage]
    _format_hits_with_session_start,  # pyright: ignore[reportPrivateUsage]
    session_start,
    stop,
    user_prompt_submit,
)
from aelfrice.hook_agent_context import (
    _build_block as build_agent_context_block,  # pyright: ignore[reportPrivateUsage]
)
from aelfrice.ingest import ingest_turn
from aelfrice.models import (
    BELIEF_FACTUAL,
    LOCK_NONE,
    LOCK_USER,
    ORIGIN_AGENT_INFERRED,
    ORIGIN_USER_STATED,
    Belief,
)
from aelfrice.noise_filter import is_noise
from aelfrice.store import MemoryStore
from aelfrice.transcript_logger import last_assistant_text
from aelfrice.used_memory_capture import (
    ENV_USED_MEMORY_CAPTURE,
    USED_MEMORY_INSTRUCTION,
    is_used_memory_capture_enabled,
    parse_used_memory_report,
)


def _make_belief(
    bid: str,
    content: str,
    *,
    lock_level: str = LOCK_NONE,
    alpha: float = 2.0,
    beta: float = 2.0,
    origin: str = ORIGIN_AGENT_INFERRED,
) -> Belief:
    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    return Belief(
        id=bid,
        content=content,
        content_hash=content_hash,
        alpha=alpha,
        beta=beta,
        type=BELIEF_FACTUAL,
        lock_level=lock_level,
        locked_at="2026-12-01T00:00:00+00:00" if lock_level == LOCK_USER else None,
        created_at="2026-12-01T00:00:00+00:00",
        last_retrieved_at=None,
        origin=origin,
    )


def _init_git_project(root: Path, toml_body: str | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / ".git").mkdir(exist_ok=True)
    if toml_body is not None:
        (root / ".aelfrice.toml").write_text(toml_body, encoding="utf-8")
    return root


def test_flag_defaults_false_and_respects_env_and_toml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(ENV_USED_MEMORY_CAPTURE, raising=False)
    proj = _init_git_project(tmp_path / "proj")
    assert is_used_memory_capture_enabled(start=proj, env={}) is False

    (proj / ".aelfrice.toml").write_text(
        "[hook]\nused_memory_capture = true\n", encoding="utf-8",
    )
    assert is_used_memory_capture_enabled(start=proj, env={}) is True
    assert is_used_memory_capture_enabled(
        start=proj, env={ENV_USED_MEMORY_CAPTURE: "0"},
    ) is False

    (proj / ".aelfrice.toml").write_text(
        "[hook]\nused_memory_capture = false\n", encoding="utf-8",
    )
    assert is_used_memory_capture_enabled(
        start=proj, env={ENV_USED_MEMORY_CAPTURE: "1"},
    ) is True

    # Malformed TOML fails soft to False with a stderr notice.
    (proj / ".aelfrice.toml").write_text("[hook\nbroken", encoding="utf-8")
    err = io.StringIO()
    assert is_used_memory_capture_enabled(
        start=proj, env={}, stderr=err,
    ) is False
    assert "used_memory_capture" in err.getvalue()


def test_parse_used_memory_report_variants() -> None:
    assert parse_used_memory_report(None).marker_present is False
    assert parse_used_memory_report("").marker_present is False

    r_ids = parse_used_memory_report(
        "Here is the answer.\n\nAELF-USED: id_one, id_two, id_one"
    )
    assert r_ids.marker_present is True
    assert r_ids.reported_ids == ("id_one", "id_two")

    r_none = parse_used_memory_report("No beliefs needed.\nAELF-USED: none\n")
    assert r_none.marker_present is True
    assert r_none.reported_ids == ()

    r_wrapped = parse_used_memory_report("Done.\n- `AELF-USED: abc12345`")
    assert r_wrapped.marker_present is True
    assert r_wrapped.reported_ids == ("abc12345",)

    # Earlier prose mentioning AELF-USED is ignored when not the final line.
    r_mid = parse_used_memory_report(
        "We discussed AELF-USED: foo earlier.\nFinal answer has no marker."
    )
    assert r_mid.marker_present is False
    assert r_mid.reported_ids == ()


def test_prompt_instruction_gated_and_excluded_from_subagent_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(ENV_USED_MEMORY_CAPTURE, raising=False)
    hits = [_make_belief("0123456789abcdef", "Deploy via systemd.")]

    assert USED_MEMORY_INSTRUCTION not in _format_hits(hits, used_memory_capture=False)
    assert USED_MEMORY_INSTRUCTION not in _format_hits_with_session_start(
        hits, "<session-start/>", used_memory_capture=False,
    )
    assert USED_MEMORY_INSTRUCTION not in _format_baseline_hits(
        hits, used_memory_capture=False,
    )
    assert len(_FRAMING_HEADER) == 502

    block_ups = _format_hits(hits, used_memory_capture=True)
    block_ss_sub = _format_hits_with_session_start(
        hits, "<session-start/>", used_memory_capture=True,
    )
    block_baseline = _format_baseline_hits(hits, used_memory_capture=True)
    assert USED_MEMORY_INSTRUCTION in block_ups
    assert USED_MEMORY_INSTRUCTION in block_ss_sub
    assert USED_MEMORY_INSTRUCTION in block_baseline

    # Subagent worker-context blocks never emit AELF-USED instructions even with env=1.
    monkeypatch.setenv(ENV_USED_MEMORY_CAPTURE, "1")
    worker_block = build_agent_context_block(list[object](hits))
    assert USED_MEMORY_INSTRUCTION not in worker_block


def test_aelf_used_lines_are_never_ingested_as_beliefs() -> None:
    assert is_noise("AELF-USED: 0123456789abcdef") is True
    store = MemoryStore(":memory:")
    try:
        n = ingest_turn(
            store,
            "Our staging cluster runs PostgreSQL 16 on port 5432.\n"
            "AELF-USED: 0123456789abcdef, fedcba9876543210\n"
            "`AELF-USED: none`",
            source="transcript",
            session_id="s-ingest",
            created_at="2026-12-01T00:00:00+00:00",
        )
        assert n >= 1
        contents: list[str] = []
        for bid in store.list_belief_ids():
            got = store.get_belief(bid)
            if got is not None:
                contents.append(got.content)
        assert all("AELF-USED" not in c for c in contents)
        assert (
            ingest_turn(
                store,
                "AELF-USED: none",
                source="transcript",
                session_id="s-ingest",
                created_at="2026-12-01T00:01:00+00:00",
            )
            == 0
        )
    finally:
        store.close()


def test_lazy_table_zero_ddl_on_store_open(tmp_path: Path) -> None:
    db_file = tmp_path / "memory.db"
    store = MemoryStore(str(db_file))
    store.close()
    with sqlite3.connect(str(db_file)) as conn:
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='used_memory_reports'"
        ).fetchone()
    assert row is None


def test_stop_capture_records_reports_without_modifying_posteriors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    proj = _init_git_project(
        tmp_path / "repo",
        "[hook]\nused_memory_capture = true\n",
    )
    aelf_dir = proj / ".git" / "aelfrice"
    aelf_dir.mkdir(parents=True)
    db_file = aelf_dir / "memory.db"
    monkeypatch.setenv("AELFRICE_USER_DB", str(tmp_path / "missing_user.db"))

    b_used = _make_belief("b1" + "0" * 14, "Use uv run pytest on archon.", alpha=2.5, beta=1.5)
    b_unused = _make_belief("b2" + "0" * 14, "Keep migrations reversible.", alpha=3.0, beta=1.0)
    b_core = _make_belief("b3" + "0" * 14, "Core architectural rule.", alpha=9.0, beta=1.0)
    b_lock = _make_belief(
        "b4" + "0" * 14, "User-locked standing instruction.",
        lock_level=LOCK_USER, alpha=10.0, beta=1.0, origin=ORIGIN_USER_STATED,
    )

    store = MemoryStore(str(db_file))
    try:
        for b in (b_used, b_unused, b_core, b_lock):
            store.insert_belief(b)
        store.record_injection_event(
            session_id="sess-1",
            turn_id="prompt-1",
            belief_id=b_used.id,
            injected_at="2026-12-01T10:00:00+00:00",
            source="ups",
            active_consumers=[],
        )
        store.record_injection_event(
            session_id="sess-1",
            turn_id="prompt-1",
            belief_id=b_unused.id,
            injected_at="2026-12-01T10:00:00+00:00",
            source="ups",
            active_consumers=[],
        )
    finally:
        store.close()

    monkeypatch.chdir(proj)
    monkeypatch.setenv("AELFRICE_DB", str(db_file))
    monkeypatch.delenv(ENV_USED_MEMORY_CAPTURE, raising=False)

    stop_payload = {
        "session_id": "sess-1",
        "prompt_id": "prompt-1",
        "cwd": str(proj),
        "last_assistant_message": (
            "We ran tests remotely.\n"
            f"AELF-USED: {b_used.id}, {b_lock.id}, deadbeef00000000"
        ),
    }
    assert stop(
        stdin=io.StringIO(json.dumps(stop_payload)),
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        env={"AELFRICE_SESSION_FADE": "0"},
    ) == 0
    # Re-firing Stop for the same (session_id, prompt_id) is idempotent.
    assert stop(
        stdin=io.StringIO(json.dumps(stop_payload)),
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        env={"AELFRICE_SESSION_FADE": "0"},
    ) == 0

    store = MemoryStore(str(db_file))
    try:
        reports = store.list_used_memory_reports("sess-1")
        assert len(reports) == 1
        rep = reports[0]
        assert rep["prompt_id"] == "prompt-1"
        assert rep["marker_present"] is True
        assert rep["reported_ids"] == [b_used.id, b_lock.id, "deadbeef00000000"]
        assert rep["fabricated_ids"] == ["deadbeef00000000"]
        assert rep["all_injected_reported"] is False
        shown_ids = cast(list[str], rep["shown_ids"])
        assert b_used.id in shown_ids
        assert b_lock.id in shown_ids

        with sqlite3.connect(str(db_file)) as conn:
            ie_rows = conn.execute(
                "SELECT belief_id, referenced, referenced_at FROM injection_events "
                "WHERE session_id = ? AND turn_id = ? ORDER BY id ASC",
                ("sess-1", "prompt-1"),
            ).fetchall()
            fb_rows = conn.execute("SELECT COUNT(*) FROM feedback_history").fetchone()
        # r13 Q1: record_used_memory_report writes only to used_memory_reports
        # and leaves legacy injection_events.referenced / referenced_at NULL.
        assert [(r[0], r[1], r[2]) for r in ie_rows] == [
            (b_used.id, None, None),
            (b_unused.id, None, None),
        ]

        # Core #5 Q1/Q2: posteriors and feedback_history must remain untouched.
        got_used = store.get_belief(b_used.id)
        got_unused = store.get_belief(b_unused.id)
        assert got_used is not None and (got_used.alpha, got_used.beta) == (2.5, 1.5)
        assert got_unused is not None and (got_unused.alpha, got_unused.beta) == (3.0, 1.0)
        assert fb_rows is not None and int(fb_rows[0]) == 0

        # #2040 isolation: baseline core/locked beliefs are not in injection_events
        # and are never faded by session fading.
        fade_unused_session_beliefs(store, "sess-1")
        got_core = store.get_belief(b_core.id)
        got_lock = store.get_belief(b_lock.id)
        assert got_core is not None and (got_core.alpha, got_core.beta) == (9.0, 1.0)
        assert got_lock is not None and (got_lock.alpha, got_lock.beta) == (10.0, 1.0)
    finally:
        store.close()


def test_stop_capture_prompt_id_fallback_transcript_none_and_all_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    proj = _init_git_project(tmp_path / "repo")
    aelf_dir = proj / ".git" / "aelfrice"
    aelf_dir.mkdir(parents=True)
    db_file = aelf_dir / "memory.db"
    monkeypatch.setenv("AELFRICE_USER_DB", str(tmp_path / "missing_user.db"))

    b1 = _make_belief("c1" + "0" * 14, "First belief.")
    b2 = _make_belief("c2" + "0" * 14, "Second belief.")
    b3 = _make_belief("c3" + "0" * 14, "Third belief.")

    store = MemoryStore(str(db_file))
    try:
        for b in (b1, b2, b3):
            store.insert_belief(b)
        # Turn 1 (no prompt_id): missing AELF-USED marker leaves referenced NULL.
        store.record_injection_event(
            session_id="sess-fb",
            turn_id="turn_minted_1",
            belief_id=b1.id,
            injected_at="2026-12-01T10:00:00+00:00",
            source="ups",
            active_consumers=[],
        )
        r1 = store.record_used_memory_report(
            session_id="sess-fb",
            prompt_id=None,
            marker_present=False,
            reported_ids=(),
            now="2026-12-01T10:01:00+00:00",
        )
        assert r1 is not None

        # Turn 2 (no prompt_id): only events after r1 timestamp match; all-ids reported.
        store.record_injection_event(
            session_id="sess-fb",
            turn_id="turn_minted_2",
            belief_id=b2.id,
            injected_at="2026-12-01T10:02:00+00:00",
            source="ups",
            active_consumers=[],
        )
        store.record_injection_event(
            session_id="sess-fb",
            turn_id="turn_minted_2",
            belief_id=b3.id,
            injected_at="2026-12-01T10:02:00+00:00",
            source="ups",
            active_consumers=[],
        )
        r2 = store.record_used_memory_report(
            session_id="sess-fb",
            prompt_id=None,
            marker_present=True,
            reported_ids=(b2.id, b3.id),
            now="2026-12-01T10:03:00+00:00",
        )
        assert r2 is not None

        reports = store.list_used_memory_reports("sess-fb")
        assert len(reports) == 2
        assert reports[0]["marker_present"] is False
        assert reports[1]["marker_present"] is True
        assert reports[1]["all_injected_reported"] is True
    finally:
        store.close()

    with sqlite3.connect(str(db_file)) as conn:
        ie_t1 = conn.execute(
            "SELECT referenced, referenced_at FROM injection_events "
            "WHERE turn_id = 'turn_minted_1'"
        ).fetchone()
        ie_t2 = conn.execute(
            "SELECT belief_id, referenced, referenced_at FROM injection_events "
            "WHERE turn_id = 'turn_minted_2' ORDER BY id ASC"
        ).fetchall()
    assert ie_t1 == (None, None)
    assert [(r[0], r[1], r[2]) for r in ie_t2] == [
        (b2.id, None, None),
        (b3.id, None, None),
    ]

    # Verify Stop reads Claude transcript_path when last_assistant_message is absent.
    transcript = tmp_path / "claude_transcript.jsonl"
    transcript.write_text(
        json.dumps({"type": "user", "message": {"role": "user", "content": "hi"}})
        + "\n"
        + json.dumps({
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": "Handled.\nAELF-USED: none"}],
            },
        })
        + "\n",
        encoding="utf-8",
    )
    store = MemoryStore(str(db_file))
    try:
        store.record_injection_event(
            session_id="sess-fb",
            turn_id="prompt-claude-3",
            belief_id=b1.id,
            injected_at="2026-12-01T10:04:00+00:00",
            source="ups",
            active_consumers=[],
        )
    finally:
        store.close()

    monkeypatch.chdir(proj)
    monkeypatch.setenv("AELFRICE_DB", str(db_file))
    monkeypatch.setenv(ENV_USED_MEMORY_CAPTURE, "1")
    assert stop(
        stdin=io.StringIO(json.dumps({
            "session_id": "sess-fb",
            "prompt_id": "prompt-claude-3",
            "cwd": str(proj),
            "transcript_path": str(transcript),
        })),
        stdout=io.StringIO(),
        stderr=io.StringIO(),
    ) == 0

    with sqlite3.connect(str(db_file)) as conn:
        ref = conn.execute(
            "SELECT referenced, referenced_at FROM injection_events "
            "WHERE turn_id = 'prompt-claude-3'"
        ).fetchone()
    assert ref == (None, None)

    store = MemoryStore(str(db_file))
    try:
        reports_after = store.list_used_memory_reports("sess-fb")
        assert len(reports_after) == 3
        rep3 = reports_after[-1]
        assert rep3["prompt_id"] == "prompt-claude-3"
        assert rep3["marker_present"] is True
        assert rep3["reported_ids"] == []
        assert b1.id in cast(list[str], rep3["shown_ids"])
    finally:
        store.close()


def test_doctor_reports_aelf_used_capture_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(ENV_USED_MEMORY_CAPTURE, raising=False)
    monkeypatch.setenv("AELFRICE_USER_DB", str(tmp_path / "missing_user.db"))
    proj = _init_git_project(tmp_path / "docproj")
    db_file = proj / ".git" / "aelfrice" / "memory.db"
    db_file.parent.mkdir(parents=True)

    store = MemoryStore(str(db_file))
    try:
        b1 = _make_belief("d1" + "0" * 14, "Belief one.")
        b2 = _make_belief("d2" + "0" * 14, "Belief two.")
        store.insert_belief(b1)
        store.insert_belief(b2)
        for p_id in ("p1", "p2"):
            store.record_injection_event(
                session_id="s-doc",
                turn_id=p_id,
                belief_id=b1.id,
                injected_at="2026-12-01T10:00:00+00:00",
                source="ups",
                active_consumers=[],
            )
            store.record_injection_event(
                session_id="s-doc",
                turn_id=p_id,
                belief_id=b2.id,
                injected_at="2026-12-01T10:00:00+00:00",
                source="ups",
                active_consumers=[],
            )
    finally:
        store.close()

    # Quiet when flag is off and table has not been created yet.
    rep_quiet = diagnose(
        user_settings=tmp_path / "missing_user.json",
        project_root=proj,
        store_path=str(db_file),
    )
    assert rep_quiet.used_memory_capture is None

    store = MemoryStore(str(db_file))
    try:
        store.record_used_memory_report(
            session_id="s-doc",
            prompt_id="p1",
            marker_present=True,
            reported_ids=(b1.id, "bogus12345678901"),
            now="2026-12-01T10:01:00+00:00",
        )
        store.record_used_memory_report(
            session_id="s-doc",
            prompt_id="p2",
            marker_present=True,
            reported_ids=(b1.id, b2.id),
            now="2026-12-01T10:02:00+00:00",
        )
    finally:
        store.close()

    rep = diagnose(
        user_settings=tmp_path / "missing_user.json",
        project_root=proj,
        store_path=str(db_file),
    )
    st = rep.used_memory_capture
    assert st is not None
    assert st.captured_turns == 2
    assert st.reported_turns == 2
    assert st.total_reported_ids == 4
    assert st.fabricated_ids == 1
    assert st.all_injected_turns == 1
    assert st.distinct_reported_beliefs == 2

    text = format_report(rep)
    assert "AELF-USED memory capture (#1236):" in text
    assert "captured turns:            2" in text
    assert "report rate:               2 of 2 (100.0%)" in text
    assert "fabricated/never-injected: 1 of 4 (25.0%)" in text
    assert "all-ids turns:             1 of 2 (50.0%)" in text
    assert "distinct beliefs reported: 2" in text
    assert "capture window:            2026-12-01 -> 2026-12-01 (0.0 / 14 days)" in text


def test_hook_end_to_end_ups_and_session_start_respect_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    proj = _init_git_project(
        tmp_path / "e2e",
        "[hook]\nused_memory_capture = true\n",
    )
    aelf_dir = proj / ".git" / "aelfrice"
    aelf_dir.mkdir(parents=True)
    db_file = aelf_dir / "memory.db"
    monkeypatch.setenv("AELFRICE_USER_DB", str(tmp_path / "missing_user.db"))
    b = _make_belief(
        "e1" + "0" * 14,
        "Run remote pytest verification on archon before committing.",
        lock_level=LOCK_USER,
        origin=ORIGIN_USER_STATED,
    )
    store = MemoryStore(str(db_file))
    try:
        store.insert_belief(b)
    finally:
        store.close()

    monkeypatch.chdir(proj)
    monkeypatch.setenv("AELFRICE_DB", str(db_file))
    monkeypatch.delenv(ENV_USED_MEMORY_CAPTURE, raising=False)

    ss_out = io.StringIO()
    assert session_start(
        stdin=io.StringIO(json.dumps({
            "session_id": "s-e2e",
            "source": "startup",
            "cwd": str(proj),
        })),
        stdout=ss_out,
        stderr=io.StringIO(),
    ) == 0
    assert USED_MEMORY_INSTRUCTION in ss_out.getvalue()

    ups_out = io.StringIO()
    assert user_prompt_submit(
        stdin=io.StringIO(json.dumps({
            "session_id": "s-e2e",
            "prompt_id": "p-e2e-1",
            "prompt": "How do we run remote pytest verification on archon?",
            "cwd": str(proj),
        })),
        stdout=ups_out,
        stderr=io.StringIO(),
    ) == 0
    assert USED_MEMORY_INSTRUCTION in ups_out.getvalue()


def _ag_record(
    rec_type: str,
    source: str,
    **extra: object,
) -> str:
    row: dict[str, object] = {"type": rec_type, "source": source}
    row.update(extra)
    return json.dumps(row)


def test_antigravity_transcript_last_assistant_text_and_turn_boundary(
    tmp_path: Path,
) -> None:
    # Visible PLANNER_RESPONSE with content wins even when followed by
    # tool-only PLANNER_RESPONSE, GENERIC tool outputs, SYSTEM_MESSAGE,
    # CHECKPOINT, and ERROR_MESSAGE records.
    transcript = tmp_path / "ag_transcript.jsonl"
    transcript.write_text(
        "\n".join([
            _ag_record("USER_INPUT", "USER_EXPLICIT", content="First prompt"),
            _ag_record(
                "PLANNER_RESPONSE",
                "MODEL",
                content="Turn 1 reply.\nAELF-USED: aaaa000000000000",
            ),
            _ag_record("USER_INPUT", "USER_EXPLICIT", content="Second prompt"),
            _ag_record(
                "PLANNER_RESPONSE",
                "MODEL",
                thinking="Let me check the file.",
                tool_calls=[{"name": "read_file", "args": {"Path": "/tmp/a"}}],
            ),
            _ag_record("GENERIC", "MODEL", content="tool output payload"),
            _ag_record("SYSTEM_MESSAGE", "SYSTEM_SDK", content="hook context"),
            _ag_record(
                "PLANNER_RESPONSE",
                "MODEL",
                content="Turn 2 reply.\nAELF-USED: bbbb000000000000",
            ),
            _ag_record(
                "PLANNER_RESPONSE",
                "MODEL",
                thinking="Trailing tool-only planner step without content.",
                tool_calls=[{"name": "run_command", "args": {"CommandLine": "true"}}],
            ),
            _ag_record("GENERIC", "MODEL", content="trailing tool result"),
            _ag_record("SYSTEM_MESSAGE", "SYSTEM", content="trailing system note"),
            _ag_record("CHECKPOINT", "SYSTEM", content="checkpoint payload"),
            _ag_record("ERROR_MESSAGE", "SYSTEM", content="non-fatal note"),
        ]) + "\n",
        encoding="utf-8",
    )
    assert (
        last_assistant_text(str(transcript))
        == "Turn 2 reply.\nAELF-USED: bbbb000000000000"
    )

    # A new USER_INPUT/USER_EXPLICIT turn with only tool calls / system rows
    # must stop at the turn boundary and return None rather than leaking the
    # previous turn's reply.
    bounded = tmp_path / "ag_bounded.jsonl"
    bounded.write_text(
        "\n".join([
            _ag_record("USER_INPUT", "USER_EXPLICIT", content="First prompt"),
            _ag_record(
                "PLANNER_RESPONSE",
                "MODEL",
                content="Turn 1 reply.\nAELF-USED: aaaa000000000000",
            ),
            _ag_record("USER_INPUT", "USER_EXPLICIT", content="Interrupted turn"),
            _ag_record(
                "PLANNER_RESPONSE",
                "MODEL",
                thinking="Calling tool before interruption.",
                tool_calls=[{"name": "read_file", "args": {"Path": "/tmp/b"}}],
            ),
            _ag_record("GENERIC", "MODEL", content="tool result"),
            _ag_record("ERROR_MESSAGE", "SYSTEM", content="USER_CANCELED"),
        ]) + "\n",
        encoding="utf-8",
    )
    assert last_assistant_text(str(bounded)) is None

    # Non-MODEL PLANNER_RESPONSE or whitespace-only content is skipped.
    skipped = tmp_path / "ag_skipped.jsonl"
    skipped.write_text(
        "\n".join([
            _ag_record("USER_INPUT", "USER_EXPLICIT", content="Prompt"),
            _ag_record("PLANNER_RESPONSE", "MODEL", content="Real answer."),
            _ag_record("PLANNER_RESPONSE", "MODEL", content="   \n  "),
            _ag_record("PLANNER_RESPONSE", "SYSTEM", content="Not model output."),
        ]) + "\n",
        encoding="utf-8",
    )
    assert last_assistant_text(str(skipped)) == "Real answer."


def test_antigravity_truncated_content_resolves_sibling_full_transcript(
    tmp_path: Path,
) -> None:
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    compact = logs_dir / "transcript.jsonl"
    full = logs_dir / "transcript_full.jsonl"

    full_reply = (
        "Intro paragraph.\n"
        + ("Detailed verification body. " * 20)
        + "\nAELF-USED: aaaa000000000000, bbbb000000000000"
    )
    compact_reply = (
        "Intro paragraph.\n... <truncated 512 bytes> ...\n"
        "AELF-USED: aaaa000000000000, bbbb000000000000"
    )

    compact.write_text(
        "\n".join([
            _ag_record("USER_INPUT", "USER_EXPLICIT", step_index=1, content="Summarize."),
            _ag_record(
                "PLANNER_RESPONSE",
                "MODEL",
                step_index=2,
                content=compact_reply,
                truncated_fields=["content"],
            ),
        ]) + "\n",
        encoding="utf-8",
    )
    full.write_text(
        "\n".join([
            _ag_record("USER_INPUT", "USER_EXPLICIT", step_index=1, content="Summarize."),
            _ag_record(
                "PLANNER_RESPONSE",
                "MODEL",
                step_index=2,
                content=full_reply,
            ),
        ]) + "\n",
        encoding="utf-8",
    )
    assert last_assistant_text(str(compact)) == full_reply

    # Truncated mid-character UTF-8 bytes in sibling transcript_full.jsonl fall
    # back cleanly to the compact content instead of raising UnicodeDecodeError.
    full.write_bytes(b'{"step_index": 2, "type": "PLANNER_RESPONSE"}\n\xc3')
    utf8_fallback = last_assistant_text(str(compact))
    assert utf8_fallback == compact_reply
    parsed_utf8 = parse_used_memory_report(utf8_fallback)
    assert parsed_utf8.marker_present is True
    assert parsed_utf8.reported_ids == ("aaaa000000000000", "bbbb000000000000")

    # When sibling transcript_full.jsonl is missing, gracefully fall back to compact text.
    full.unlink()
    fallback_text = last_assistant_text(str(compact))
    assert fallback_text == compact_reply
    parsed = parse_used_memory_report(fallback_text)
    assert parsed.marker_present is True
    assert parsed.reported_ids == ("aaaa000000000000", "bbbb000000000000")


def test_antigravity_stop_captures_aelf_used_from_transcript_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    proj = _init_git_project(
        tmp_path / "ag_proj",
        "[hook]\nused_memory_capture = true\n",
    )
    aelf_dir = proj / ".git" / "aelfrice"
    aelf_dir.mkdir(parents=True)
    db_file = aelf_dir / "memory.db"
    monkeypatch.setenv("AELFRICE_USER_DB", str(tmp_path / "missing_user.db"))
    monkeypatch.setenv("AELFRICE_DB", str(db_file))
    monkeypatch.delenv(ENV_USED_MEMORY_CAPTURE, raising=False)

    b_used = _make_belief("a1" + "0" * 14, "Verify remote builds cleanly.", alpha=2.5, beta=1.5)
    b_unused = _make_belief("a2" + "0" * 14, "Keep hooks non-blocking.", alpha=3.0, beta=1.0)
    store = MemoryStore(str(db_file))
    try:
        store.insert_belief(b_used)
        store.insert_belief(b_unused)
        store.record_injection_event(
            session_id="ag-conv-99",
            turn_id="ag-prompt-1",
            belief_id=b_used.id,
            injected_at="2026-12-01T10:00:00+00:00",
            source="ups",
            active_consumers=[],
        )
        store.record_injection_event(
            session_id="ag-conv-99",
            turn_id="ag-prompt-1",
            belief_id=b_unused.id,
            injected_at="2026-12-01T10:00:00+00:00",
            source="ups",
            active_consumers=[],
        )
    finally:
        store.close()

    transcript = tmp_path / "ag_stop_transcript.jsonl"
    transcript.write_text(
        "\n".join([
            _ag_record("SYSTEM_MESSAGE", "SYSTEM_SDK", content="<aelfrice-baseline/>"),
            _ag_record("USER_INPUT", "USER_EXPLICIT", content="Check the build."),
            _ag_record(
                "PLANNER_RESPONSE",
                "MODEL",
                tool_calls=[{"name": "run_command", "args": {"CommandLine": "true"}}],
            ),
            _ag_record("GENERIC", "MODEL", content="Command exited with code 0"),
            _ag_record(
                "PLANNER_RESPONSE",
                "MODEL",
                content=f"Build verified.\nAELF-USED: {b_used.id}",
            ),
        ]) + "\n",
        encoding="utf-8",
    )

    stop_payload = {
        "conversationId": "ag-conv-99",
        "promptId": "ag-prompt-1",
        "workspacePaths": [str(proj)],
        "transcriptPath": str(transcript),
        "hookEventName": "Stop",
        "terminationReason": "NO_TOOL_CALL",
    }
    sout = io.StringIO()
    assert stop(
        stdin=io.StringIO(json.dumps(stop_payload)),
        stdout=sout,
        stderr=io.StringIO(),
        env={"AELFRICE_SESSION_FADE": "0"},
        host="antigravity",
    ) == 0
    assert json.loads(sout.getvalue()) == {}

    store = MemoryStore(str(db_file))
    try:
        reports = store.list_used_memory_reports("ag-conv-99")
        assert len(reports) == 1
        rep = reports[0]
        assert rep["prompt_id"] == "ag-prompt-1"
        assert rep["marker_present"] is True
        assert rep["reported_ids"] == [b_used.id]
        assert rep["fabricated_ids"] == []
        assert rep["all_injected_reported"] is False
        shown_ids = cast(list[str], rep["shown_ids"])
        assert b_used.id in shown_ids
        assert b_unused.id in shown_ids

        # Legacy injection_events.referenced and belief posteriors remain untouched.
        with sqlite3.connect(str(db_file)) as conn:
            ie_rows = conn.execute(
                "SELECT belief_id, referenced, referenced_at FROM injection_events "
                "WHERE session_id = ? AND turn_id = ? ORDER BY id ASC",
                ("ag-conv-99", "ag-prompt-1"),
            ).fetchall()
        assert [(r[0], r[1], r[2]) for r in ie_rows] == [
            (b_used.id, None, None),
            (b_unused.id, None, None),
        ]
        got_used = store.get_belief(b_used.id)
        got_unused = store.get_belief(b_unused.id)
        assert got_used is not None and (got_used.alpha, got_used.beta) == (2.5, 1.5)
        assert got_unused is not None and (got_unused.alpha, got_unused.beta) == (3.0, 1.0)
    finally:
        store.close()


def test_doctor_capture_window_single_day_and_multi_day(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(ENV_USED_MEMORY_CAPTURE, raising=False)
    monkeypatch.setenv("AELFRICE_USER_DB", str(tmp_path / "missing_user.db"))
    proj = _init_git_project(tmp_path / "winproj")
    db_file = proj / ".git" / "aelfrice" / "memory.db"
    db_file.parent.mkdir(parents=True)

    b1 = _make_belief("w1" + "0" * 14, "Window belief one.")
    store = MemoryStore(str(db_file))
    try:
        store.insert_belief(b1)
        store.record_used_memory_report(
            session_id="s-win",
            prompt_id="p-day1",
            marker_present=True,
            reported_ids=(b1.id,),
            baseline_shown_ids=(b1.id,),
            now="2026-12-01T10:00:00+00:00",
        )
    finally:
        store.close()

    # Single-day / single-report span renders 0.0 / 14 days.
    rep_single = diagnose(
        user_settings=tmp_path / "missing_user.json",
        project_root=proj,
        store_path=str(db_file),
    )
    assert rep_single.used_memory_capture is not None
    assert rep_single.used_memory_capture.first_captured_at == "2026-12-01T10:00:00+00:00"
    assert rep_single.used_memory_capture.last_captured_at == "2026-12-01T10:00:00+00:00"
    assert rep_single.used_memory_capture.capture_days == 0.0
    text_single = format_report(rep_single)
    assert (
        "capture window:            2026-12-01 -> 2026-12-01 (0.0 / 14 days)"
        in text_single
    )

    # Multi-day span (7.5 days) renders exact elapsed days.
    store = MemoryStore(str(db_file))
    try:
        store.record_used_memory_report(
            session_id="s-win",
            prompt_id="p-day8",
            marker_present=True,
            reported_ids=(b1.id,),
            baseline_shown_ids=(b1.id,),
            now="2026-12-08T22:00:00+00:00",
        )
    finally:
        store.close()

    rep_multi = diagnose(
        user_settings=tmp_path / "missing_user.json",
        project_root=proj,
        store_path=str(db_file),
    )
    assert rep_multi.used_memory_capture is not None
    assert rep_multi.used_memory_capture.capture_days == pytest.approx(7.5)
    text_multi = format_report(rep_multi)
    assert (
        "capture window:            2026-12-01 -> 2026-12-08 (7.5 / 14 days)"
        in text_multi
    )

    # Missing or unparseable timestamps degrade safely to 0.0.
    empty_stats = UsedMemoryCaptureStats(0, 0, 0, 0, 0, 0)
    assert empty_stats.capture_days == 0.0
    bad_stats = UsedMemoryCaptureStats(
        2, 2, 2, 0, 0, 1,
        first_captured_at="not-a-timestamp",
        last_captured_at="2026-12-08T22:00:00+00:00",
    )
    assert bad_stats.capture_days == 0.0


def test_doctor_capture_window_utc_normalization_and_edge_formatting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(ENV_USED_MEMORY_CAPTURE, raising=False)
    monkeypatch.setenv("AELFRICE_USER_DB", str(tmp_path / "missing_user.db"))
    proj = _init_git_project(tmp_path / "tzproj")
    db_file = proj / ".git" / "aelfrice" / "memory.db"
    db_file.parent.mkdir(parents=True)

    b1 = _make_belief("z1" + "0" * 14, "Timezone belief one.")
    store = MemoryStore(str(db_file))
    try:
        store.insert_belief(b1)
        # Mixed offsets + an unparseable row:
        # - 2026-12-01T23:30:00-08:00 == 2026-12-02T07:30:00Z (later instant,
        #   even though lexicographically smaller than "2026-12-02T01:00:00Z")
        # - 2026-12-02T01:00:00Z == 2026-12-02T01:00:00Z (earliest instant)
        # - 2026-12-05T19:00:00+06:00 == 2026-12-05T13:00:00Z (latest instant: +3.5 days)
        store.record_used_memory_report(
            session_id="s-tz",
            prompt_id="p-offset-mid",
            marker_present=True,
            reported_ids=(b1.id,),
            baseline_shown_ids=(b1.id,),
            now="2026-12-01T23:30:00-08:00",
        )
        store.record_used_memory_report(
            session_id="s-tz",
            prompt_id="p-z-first",
            marker_present=True,
            reported_ids=(b1.id,),
            baseline_shown_ids=(b1.id,),
            now="2026-12-02T01:00:00Z",
        )
        store.record_used_memory_report(
            session_id="s-tz",
            prompt_id="p-offset-last",
            marker_present=True,
            reported_ids=(b1.id,),
            baseline_shown_ids=(b1.id,),
            now="2026-12-05T19:00:00+06:00",
        )
        store.record_used_memory_report(
            session_id="s-tz",
            prompt_id="p-garbage",
            marker_present=True,
            reported_ids=(b1.id,),
            baseline_shown_ids=(b1.id,),
            now="zzzz-not-a-timestamp",
        )
    finally:
        store.close()

    rep_tz = diagnose(
        user_settings=tmp_path / "missing_user.json",
        project_root=proj,
        store_path=str(db_file),
    )
    assert rep_tz.used_memory_capture is not None
    assert rep_tz.used_memory_capture.first_captured_at == "2026-12-02T01:00:00+00:00"
    assert rep_tz.used_memory_capture.last_captured_at == "2026-12-05T13:00:00+00:00"
    assert rep_tz.used_memory_capture.capture_days == pytest.approx(3.5)
    text_tz = format_report(rep_tz)
    assert (
        "capture window:            2026-12-02 -> 2026-12-05 (3.5 / 14 days)"
        in text_tz
    )

    def _render(first: str | None, last: str | None) -> tuple[UsedMemoryCaptureStats, str]:
        stats = UsedMemoryCaptureStats(
            captured_turns=2,
            reported_turns=2,
            total_reported_ids=2,
            fabricated_ids=0,
            all_injected_turns=0,
            distinct_reported_beliefs=1,
            first_captured_at=first,
            last_captured_at=last,
        )
        report = DoctorReport(used_memory_capture=stats)
        return stats, format_report(report)

    # Malformed timestamps omit the capture window line cleanly (no garbage dates).
    st_bad, out_bad = _render("not-a-timestamp", "2026-12-05T00:00:00Z")
    assert st_bad.capture_days == 0.0
    assert "capture window:" not in out_bad

    # Reversed timestamps report 0.0 days and omit the capture window line.
    st_rev, out_rev = _render("2026-12-08T10:00:00+00:00", "2026-12-01T10:00:00+00:00")
    assert st_rev.capture_days == 0.0
    assert "capture window:" not in out_rev

    # Naive timestamps are interpreted as UTC.
    st_naive, out_naive = _render("2026-12-01T10:00:00", "2026-12-03T22:00:00")
    assert st_naive.capture_days == pytest.approx(2.5)
    assert (
        "capture window:            2026-12-01 -> 2026-12-03 (2.5 / 14 days)"
        in out_naive
    )

    # Z-suffix timestamps render UTC dates and exact span.
    st_z, out_z = _render("2026-12-01T00:00:00Z", "2026-12-05T00:00:00Z")
    assert st_z.capture_days == pytest.approx(4.0)
    assert (
        "capture window:            2026-12-01 -> 2026-12-05 (4.0 / 14 days)"
        in out_z
    )

    # Non-UTC offset timestamps shift to UTC dates matching capture_days.
    # 2026-12-01T23:30:00-08:00 == 2026-12-02T07:30:00Z
    # 2026-12-03T19:30:00+04:00 == 2026-12-03T15:30:00Z (+32h = 1.333... days)
    st_off, out_off = _render("2026-12-01T23:30:00-08:00", "2026-12-03T19:30:00+04:00")
    assert st_off.capture_days == pytest.approx(32.0 / 24.0)
    assert (
        "capture window:            2026-12-02 -> 2026-12-03 (1.3 / 14 days)"
        in out_off
    )

    # DB where every created_at is unparseable leaves span None and omits line.
    bad_proj = _init_git_project(tmp_path / "badtzproj")
    bad_db = bad_proj / ".git" / "aelfrice" / "memory.db"
    bad_db.parent.mkdir(parents=True)
    store = MemoryStore(str(bad_db))
    try:
        store.insert_belief(b1)
        store.record_used_memory_report(
            session_id="s-bad",
            prompt_id="p-bad-1",
            marker_present=True,
            reported_ids=(b1.id,),
            baseline_shown_ids=(b1.id,),
            now="not-a-timestamp",
        )
    finally:
        store.close()
    rep_all_bad = diagnose(
        user_settings=tmp_path / "missing_user.json",
        project_root=bad_proj,
        store_path=str(bad_db),
    )
    assert rep_all_bad.used_memory_capture is not None
    assert rep_all_bad.used_memory_capture.first_captured_at is None
    assert rep_all_bad.used_memory_capture.last_captured_at is None
    assert "capture window:" not in format_report(rep_all_bad)
