"""ingest_jsonl: turns.jsonl -> beliefs + DERIVED_FROM edges, idempotent."""
from __future__ import annotations

import json
from pathlib import Path

from aelfrice.ingest import ingest_jsonl
from aelfrice.models import (
    EDGE_DERIVED_FROM,
    INGEST_SOURCE_TRANSCRIPT,
    ORIGIN_USER_TRANSCRIPT,
)
from aelfrice.store import MemoryStore


def _write_jsonl(path: Path, lines: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for line in lines:
            f.write(json.dumps(line) + "\n")


def test_missing_file_returns_empty(tmp_path: Path) -> None:
    store = MemoryStore(":memory:")
    try:
        r = ingest_jsonl(store, tmp_path / "nope.jsonl")
        assert r.lines_read == 0
        assert r.turns_ingested == 0
    finally:
        store.close()


def test_ingest_writes_beliefs_with_session_id(tmp_path: Path) -> None:
    p = tmp_path / "turns.jsonl"
    _write_jsonl(p, [
        {
            "schema_version": 1, "ts": "2026-04-27T00:00:00Z",
            "role": "user", "text": "The project uses SQLite for storage.",
            "session_id": "S1", "turn_id": "t1", "context": {},
        },
    ])
    store = MemoryStore(":memory:")
    try:
        r = ingest_jsonl(store, p)
        assert r.turns_ingested == 1
        assert r.beliefs_inserted >= 1
        rows = store._conn.execute(  # pyright: ignore[reportPrivateUsage]
            "SELECT session_id FROM beliefs"
        ).fetchall()
        for row in rows:
            assert row["session_id"] == "S1"
    finally:
        store.close()


def test_user_role_turns_become_user_transcript_origin(tmp_path: Path) -> None:
    """#888: a role='user' turn ingested via ingest_jsonl produces a
    belief with origin=user_transcript and the undeflated factual
    prior (alpha=3.0, beta=1.0). Without role plumbing the belief
    would land at origin=agent_inferred with alpha=0.6, identical to
    scanner output."""
    p = tmp_path / "turns.jsonl"
    _write_jsonl(p, [
        {
            "schema_version": 1, "ts": "2026-04-27T00:00:00Z",
            "role": "user",
            "text": "The K2 interview is a Microsoft Teams call.",
            "session_id": "S1", "turn_id": "t1",
        },
    ])
    store = MemoryStore(":memory:")
    try:
        r = ingest_jsonl(store, p)
        assert r.turns_ingested == 1
        assert r.beliefs_inserted >= 1
        rows = store._conn.execute(  # pyright: ignore[reportPrivateUsage]
            "SELECT origin, alpha, beta FROM beliefs"
        ).fetchall()
        assert rows, "expected at least one belief row"
        for row in rows:
            assert row["origin"] == ORIGIN_USER_TRANSCRIPT
            assert row["alpha"] == 3.0
            assert row["beta"] == 1.0
    finally:
        store.close()


def test_transcript_ingest_tags_ingest_log_source_kind(tmp_path: Path) -> None:
    """#1089: conversational capture records source_kind=transcript in
    ingest_log, not the filesystem masquerade it used before. Falsifiable
    if any ingest_log row for a transcript belief carries 'filesystem'."""
    p = tmp_path / "turns.jsonl"
    _write_jsonl(p, [
        {
            "schema_version": 1, "ts": "2026-04-27T00:00:00Z",
            "role": "user", "text": "The store lives under .git/aelfrice.",
            "session_id": "S1", "turn_id": "t1",
        },
    ])
    store = MemoryStore(":memory:")
    try:
        ingest_jsonl(store, p)
        belief_ids = store.list_belief_ids()
        assert belief_ids, "expected at least one transcript belief"
        for bid in belief_ids:
            log_rows = store.iter_ingest_log_for_belief(bid)
            assert log_rows, f"no ingest_log row for {bid}"
            for lr in log_rows:
                assert lr["source_kind"] == INGEST_SOURCE_TRANSCRIPT
    finally:
        store.close()


def test_consecutive_turns_get_derived_from_edge(tmp_path: Path) -> None:
    p = tmp_path / "turns.jsonl"
    _write_jsonl(p, [
        {"role": "user", "text": "Pi equals 3.14.", "session_id": "S",
         "turn_id": "t1"},
        {"role": "user", "text": "Tau equals 6.28.", "session_id": "S",
         "turn_id": "t2"},
    ])
    store = MemoryStore(":memory:")
    try:
        r = ingest_jsonl(store, p)
        assert r.edges_inserted >= 1
        edges = store._conn.execute(  # pyright: ignore[reportPrivateUsage]
            "SELECT * FROM edges WHERE type = ?", (EDGE_DERIVED_FROM,)
        ).fetchall()
        assert len(edges) >= 1
        # #1953: inter-turn DERIVED_FROM edges no longer populate anchor_text.
        assert all(e["anchor_text"] is None for e in edges)
    finally:
        store.close()


def test_no_edge_across_different_sessions(tmp_path: Path) -> None:
    p = tmp_path / "turns.jsonl"
    _write_jsonl(p, [
        {"role": "user", "text": "Pi equals 3.14.", "session_id": "S1",
         "turn_id": "t1"},
        {"role": "user", "text": "Tau equals 6.28.", "session_id": "S2",
         "turn_id": "t2"},
    ])
    store = MemoryStore(":memory:")
    try:
        r = ingest_jsonl(store, p)
        assert r.edges_inserted == 0
    finally:
        store.close()


def test_no_edge_when_session_id_missing(tmp_path: Path) -> None:
    p = tmp_path / "turns.jsonl"
    _write_jsonl(p, [
        {"role": "user", "text": "Pi equals 3.14.", "turn_id": "t1"},
        {"role": "user", "text": "Tau equals 6.28.", "turn_id": "t2"},
    ])
    store = MemoryStore(":memory:")
    try:
        r = ingest_jsonl(store, p)
        assert r.edges_inserted == 0
    finally:
        store.close()


def test_idempotent_re_ingest(tmp_path: Path) -> None:
    p = tmp_path / "turns.jsonl"
    _write_jsonl(p, [
        {"role": "user", "text": "Pi equals 3.14.", "session_id": "S",
         "turn_id": "t1"},
        {"role": "user", "text": "Tau equals 6.28.", "session_id": "S",
         "turn_id": "t2"},
    ])
    store = MemoryStore(":memory:")
    try:
        r1 = ingest_jsonl(store, p)
        r2 = ingest_jsonl(store, p)
        assert r2.beliefs_inserted == 0
        assert r2.edges_inserted == 0
        assert r2.turns_ingested == r1.turns_ingested  # turns "ingested" still counted
    finally:
        store.close()


def test_compaction_markers_skipped(tmp_path: Path) -> None:
    p = tmp_path / "turns.jsonl"
    _write_jsonl(p, [
        {"event": "compaction_start", "ts": "2026-01-01"},
        {"role": "user", "text": "x.", "session_id": "S", "turn_id": "t1"},
        {"event": "compaction_complete", "ts": "2026-01-02"},
    ])
    store = MemoryStore(":memory:")
    try:
        r = ingest_jsonl(store, p)
        assert r.lines_read == 3
        assert r.turns_ingested == 1
        assert r.skipped_lines == 2
    finally:
        store.close()


def test_malformed_lines_counted_and_skipped(tmp_path: Path) -> None:
    p = tmp_path / "turns.jsonl"
    p.write_text(
        "{not json\n"
        "[]\n"
        '{"role": "user", "text": "ok.", "session_id": "S", "turn_id": "t1"}\n'
        "\n",
        encoding="utf-8",
    )
    store = MemoryStore(":memory:")
    try:
        r = ingest_jsonl(store, p)
        assert r.turns_ingested == 1
        assert r.skipped_lines == 3
    finally:
        store.close()


def test_anchor_text_truncated_at_cap(tmp_path: Path) -> None:
    from aelfrice.models import ANCHOR_TEXT_MAX_LEN

    overlong = "x" * (ANCHOR_TEXT_MAX_LEN + 200)
    p = tmp_path / "turns.jsonl"
    _write_jsonl(p, [
        {"role": "user", "text": overlong + ".", "session_id": "S",
         "turn_id": "t1"},
        {"role": "user", "text": "Follow-up.", "session_id": "S",
         "turn_id": "t2"},
    ])
    store = MemoryStore(":memory:")
    try:
        ingest_jsonl(store, p)
        edges = store._conn.execute(  # pyright: ignore[reportPrivateUsage]
            "SELECT anchor_text FROM edges WHERE type = ?",
            (EDGE_DERIVED_FROM,),
        ).fetchall()
        assert len(edges) >= 1
        # #1953: inter-turn DERIVED_FROM omits anchor_text even for overlong turns.
        for e in edges:
            assert e["anchor_text"] is None
    finally:
        store.close()


def test_source_label_passed_through(tmp_path: Path) -> None:
    p = tmp_path / "turns.jsonl"
    _write_jsonl(p, [
        {"role": "user", "text": "Pi equals 3.14.", "session_id": "S",
         "turn_id": "t1"},
    ])
    store = MemoryStore(":memory:")
    try:
        # First ingest inserts the belief; second ingest from a different
        # source label hits the same content_hash and records a corroboration
        # instead of inflating a duplicate row (#219 dedup fix).
        r1 = ingest_jsonl(store, p, source_label="conv-A")
        r2 = ingest_jsonl(store, p, source_label="conv-B")
        assert r1.beliefs_inserted >= 1
        # Second ingest deduplicates by content_hash -> 0 new rows.
        assert r2.beliefs_inserted == 0
        # Corroboration row recorded for the re-assertion.
        belief_ids = store.list_belief_ids()
        assert len(belief_ids) >= 1
        total_corroborations = sum(
            store.count_corroborations(bid) for bid in belief_ids
        )
        assert total_corroborations >= 1
    finally:
        store.close()


# --- #785 §1: speaker-attribution gate -----------------------------


def test_transcript_logger_skips_assistant_role_for_belief_creation(
    tmp_path: Path,
) -> None:
    """#785 §1: assistant-role rows are read for boundary tracking but
    excluded from belief creation. Only user-role content reaches the
    ingest entrypoint, so belief rows derive exclusively from user
    turns. Pre-existing assistant rows in the store are NOT
    back-purged here (separate stratum-aware cleanup campaign per
    spec Non-decisions)."""
    p = tmp_path / "turns.jsonl"
    _write_jsonl(p, [
        {"role": "user", "text": "Pi equals 3.14.", "session_id": "S",
         "turn_id": "t1"},
        {"role": "assistant", "text": "Tau equals 6.28.", "session_id": "S",
         "turn_id": "t2"},
        {"role": "user", "text": "Phi is 1.618.", "session_id": "S",
         "turn_id": "t3"},
    ])
    store = MemoryStore(":memory:")
    try:
        r = ingest_jsonl(store, p)
        # User turns ingested, assistant turn counted under skipped_lines.
        assert r.turns_ingested == 2
        assert r.skipped_lines >= 1
        # No belief row should contain the assistant text.
        rows = store._conn.execute(  # pyright: ignore[reportPrivateUsage]
            "SELECT content FROM beliefs"
        ).fetchall()
        contents = [row["content"] for row in rows]
        assert not any("Tau equals 6.28" in c for c in contents), (
            f"assistant text leaked into beliefs: {contents}"
        )
        # User content did reach belief creation.
        assert any("Pi equals 3.14" in c for c in contents)
        assert any("Phi is 1.618" in c for c in contents)
    finally:
        store.close()


def test_transcript_logger_assistant_role_edges_still_construct(
    tmp_path: Path,
) -> None:
    """#785 §1: DERIVED_FROM edges between user-turn beliefs are still
    built across an intervening assistant turn. The last_per_session
    pointer keeps tracking the prior USER turn's last belief, so
    consecutive user turns get linked even when an assistant turn
    sits between them in the JSONL."""
    p = tmp_path / "turns.jsonl"
    _write_jsonl(p, [
        {"role": "user", "text": "Pi equals 3.14.", "session_id": "S",
         "turn_id": "t1"},
        {"role": "assistant", "text": "Reply about pi.", "session_id": "S",
         "turn_id": "t2"},
        {"role": "user", "text": "Tau equals 6.28.", "session_id": "S",
         "turn_id": "t3"},
    ])
    store = MemoryStore(":memory:")
    try:
        r = ingest_jsonl(store, p)
        assert r.edges_inserted >= 1
        edges = store._conn.execute(  # pyright: ignore[reportPrivateUsage]
            "SELECT src, dst, anchor_text FROM edges WHERE type = ?",
            (EDGE_DERIVED_FROM,),
        ).fetchall()
        # The gate skips assistant rows without updating last_per_session, so
        # edges chain user→user across intervening assistant turns (#785 §1),
        # with anchor_text omitted (#1953).
        from aelfrice.derivation import belief_id

        pi_id = belief_id("Pi equals 3.14.", INGEST_SOURCE_TRANSCRIPT)
        tau_id = belief_id("Tau equals 6.28.", INGEST_SOURCE_TRANSCRIPT)
        assert any(e["src"] == tau_id and e["dst"] == pi_id for e in edges), (
            f"expected user→user edge {tau_id} -> {pi_id}; got {[(e['src'], e['dst']) for e in edges]}"
        )
        assert all(e["anchor_text"] is None for e in edges)
    finally:
        store.close()


# --- Claude Code internal JSONL format (issue #115) ----------------


def test_ingest_claude_code_session_string_content(tmp_path: Path) -> None:
    """Claude Code v1.x session lines: type=user, message.content is str."""
    p = tmp_path / "session.jsonl"
    _write_jsonl(p, [
        {
            "type": "user",
            "message": {"role": "user", "content": "we use SQLite for storage."},
            "sessionId": "claude-S1",
            "timestamp": "2026-04-27T00:00:00Z",
            "cwd": "/path/proj",
        },
    ])
    store = MemoryStore(":memory:")
    try:
        r = ingest_jsonl(store, p)
        assert r.turns_ingested == 1
        assert r.beliefs_inserted >= 1
    finally:
        store.close()


def test_ingest_claude_code_v2_content_array(tmp_path: Path) -> None:
    """v2 session-JSONL shape: message.content is [{type:text,text:...}].

    Uses `type=user` so the #785 §1 speaker-gate does not suppress
    belief creation; the v2 content-array parsing path is shared
    between user/assistant rows, so this test exercises the array
    decoder, not the role gate.
    """
    p = tmp_path / "session.jsonl"
    _write_jsonl(p, [
        {
            "type": "user",
            "message": {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Pi is 3.14."},
                    {"type": "tool_use", "id": "x"},
                    {"type": "text", "text": "And the project uses SQLite."},
                ],
            },
            "sessionId": "claude-S2",
            "timestamp": "2026-04-27T00:00:00Z",
        },
    ])
    store = MemoryStore(":memory:")
    try:
        r = ingest_jsonl(store, p)
        assert r.turns_ingested == 1
        assert r.beliefs_inserted >= 1
    finally:
        store.close()


def test_ingest_claude_code_skips_snapshots_and_tool_results(
    tmp_path: Path,
) -> None:
    """File-history snapshots, tool results, and meta lines all skip."""
    p = tmp_path / "session.jsonl"
    _write_jsonl(p, [
        {"type": "file-history-snapshot", "messageId": "x"},
        {"type": "tool-result", "result": "ok"},
        {
            "type": "user",
            "message": {"role": "user", "content": "Real text. We use SQLite."},
            "sessionId": "S",
        },
    ])
    store = MemoryStore(":memory:")
    try:
        r = ingest_jsonl(store, p)
        assert r.turns_ingested == 1
        assert r.skipped_lines == 2
    finally:
        store.close()


# --- ingest_jsonl_dir batch + since (issue #115) -------------------


def test_ingest_dir_walks_recursive(tmp_path: Path) -> None:
    from aelfrice.ingest import ingest_jsonl_dir

    a = tmp_path / "p1" / "s1.jsonl"
    b = tmp_path / "p2" / "deep" / "s2.jsonl"
    _write_jsonl(a, [
        {"role": "user", "text": "Pi equals 3.14.", "session_id": "S1"},
    ])
    _write_jsonl(b, [
        {
            "type": "user",
            "message": {"role": "user", "content": "We use SQLite for storage."},
            "sessionId": "S2",
        },
    ])
    store = MemoryStore(":memory:")
    try:
        r = ingest_jsonl_dir(store, tmp_path)
        assert r.files_walked == 2
        assert r.files_ingested == 2
        assert r.turns_ingested == 2
    finally:
        store.close()


def test_ingest_dir_since_filters_by_mtime(tmp_path: Path) -> None:
    from datetime import datetime

    from aelfrice.ingest import ingest_jsonl_dir

    old = tmp_path / "old.jsonl"
    new = tmp_path / "new.jsonl"
    _write_jsonl(old, [
        {"role": "user", "text": "Pi equals 3.14.", "session_id": "S1"},
    ])
    _write_jsonl(new, [
        {"role": "user", "text": "We use SQLite.", "session_id": "S2"},
    ])
    # Force `old` to look one year older.
    import os
    old_mtime = datetime(2025, 1, 1).timestamp()
    os.utime(old, (old_mtime, old_mtime))

    store = MemoryStore(":memory:")
    try:
        cutoff = datetime(2025, 6, 1)
        r = ingest_jsonl_dir(store, tmp_path, since=cutoff)
        assert r.files_walked == 2
        assert r.files_ingested == 1  # only `new`
        assert r.files_skipped_age == 1
    finally:
        store.close()


def test_ingest_dir_missing_directory_returns_zeros(tmp_path: Path) -> None:
    from aelfrice.ingest import ingest_jsonl_dir

    store = MemoryStore(":memory:")
    try:
        r = ingest_jsonl_dir(store, tmp_path / "no-such-dir")
        assert r.files_walked == 0
        assert r.files_ingested == 0
    finally:
        store.close()


def test_ingest_dir_idempotent_on_rerun(tmp_path: Path) -> None:
    from aelfrice.ingest import ingest_jsonl_dir

    a = tmp_path / "s.jsonl"
    _write_jsonl(a, [
        {"role": "user", "text": "Pi equals 3.14.", "session_id": "S"},
    ])
    store = MemoryStore(":memory:")
    try:
        r1 = ingest_jsonl_dir(store, tmp_path)
        r2 = ingest_jsonl_dir(store, tmp_path)
        assert r1.beliefs_inserted >= 1
        assert r2.beliefs_inserted == 0  # second run is a no-op insert-wise
    finally:
        store.close()
