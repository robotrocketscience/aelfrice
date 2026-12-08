"""B-4: `/aelf:onboard` (`--check` / `--emit-candidates` / `--accept-classifications`)
includes past session transcripts via `extract_transcripts` in `_scan_pool`.
"""
from __future__ import annotations

import contextlib
import io
import json
import sqlite3
from pathlib import Path

import pytest

from aelfrice.classification import (
    HostClassification,
    accept_classifications,
    check_onboard_candidates,
    start_onboard_session,
)
from aelfrice.cli import main
from aelfrice.models import BELIEF_FACTUAL, BELIEF_REQUIREMENT, ORIGIN_AGENT_INFERRED
from aelfrice.replay import replay_full_equality
from aelfrice.scanner import extract_transcripts, scan_repo
from aelfrice.store import MemoryStore


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(r) for r in records) + "\n",
        encoding="utf-8",
    )


def _run_cli(
    db_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *argv: str,
    stdin: str | None = None,
) -> tuple[int, str]:
    monkeypatch.setenv("AELFRICE_DB", str(db_path))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    if stdin is not None:
        monkeypatch.setattr("sys.stdin", io.StringIO(stdin))
    buf = io.StringIO()
    code = main(argv=list(argv), out=buf)
    return code, buf.getvalue()


def _ro_count(db_path: Path, table: str) -> int:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        row = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
        return int(row[0]) if row is not None else 0
    finally:
        conn.close()


def test_extract_transcripts_handles_empty_missing_and_non_transcript_jsonl(
    tmp_path: Path,
) -> None:
    assert extract_transcripts(tmp_path / "missing") == []

    plain_file = tmp_path / "single.jsonl"
    _write_jsonl(
        plain_file,
        [{"role": "user", "text": "File path root must return empty list."}],
    )
    assert extract_transcripts(plain_file) == []

    folder = tmp_path / "folder"
    folder.mkdir()
    assert extract_transcripts(folder) == []

    # Non-transcript JSONL, assistant turns, headless print-mode, sidechain,
    # meta, compact summaries, excluded dirs, INEDIBLE paths, and symlinks.
    _write_jsonl(folder / "metrics.jsonl", [{"latency_ms": 12, "ok": True}])
    _write_jsonl(
        folder / "assistant_only.jsonl",
        [
            {"role": "assistant", "text": "Assistant turns never become candidates."},
            {
                "type": "assistant",
                "message": {"role": "assistant", "content": "Also assistant only."},
            },
        ],
    )
    _write_jsonl(
        folder / "headless.jsonl",
        [
            {
                "type": "user",
                "entrypoint": "sdk-cli",
                "message": {"role": "user", "content": "Headless sdk prompt skipped."},
            },
            {
                "type": "user",
                "isSidechain": True,
                "message": {"role": "user", "content": "Sidechain prompt skipped."},
            },
            {
                "type": "user",
                "isMeta": True,
                "message": {"role": "user", "content": "Meta prompt skipped."},
            },
            {
                "type": "user",
                "isCompactSummary": True,
                "message": {"role": "user", "content": "Compact summary skipped."},
            },
        ],
    )
    for skip_dir in (".git", ".claude", ".venv", "node_modules"):
        _write_jsonl(
            folder / skip_dir / "ignored.jsonl",
            [{"role": "user", "text": f"Skipped inside {skip_dir} directory."}],
        )
    _write_jsonl(
        folder / "INEDIBLE_private.jsonl",
        [{"role": "user", "text": "Private inedible transcript must stay excluded."}],
    )
    _write_jsonl(
        folder / "INEDIBLE_dir" / "nested.jsonl",
        [{"role": "user", "text": "Nested inedible directory must stay excluded."}],
    )
    outside = tmp_path / "outside.jsonl"
    _write_jsonl(
        outside,
        [{"role": "user", "text": "Symlink outside folder must not be followed."}],
    )
    # Windows or restricted sandboxes may disallow symlink creation (OSError).
    with contextlib.suppress(OSError):
        (folder / "link.jsonl").symlink_to(outside)

    assert extract_transcripts(folder) == []


def test_extract_transcripts_emits_user_sentences_with_source_date_and_dedup(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "repo"
    s1 = "The billing worker must retry each failed charge three times."
    s2 = "We always run the migration check before restarting workers."
    s3 = "The checkout service prefers idempotency keys on every request."
    assistant = "Assistant output must never be extracted as a belief."

    # Corrupt trailing UTF-8 bytes must not hide earlier valid turns.
    (folder / "sessions" / "a_turns.jsonl").parent.mkdir(parents=True, exist_ok=True)
    (folder / "sessions" / "a_turns.jsonl").write_bytes(
        (
            "\n".join(
                [
                    json.dumps({
                        "role": "user",
                        "text": f"{s1} {s2}",
                        "session_id": "s-alpha",
                        "ts": "2026-02-01T12:00:00+02:00",
                    }),
                    json.dumps({
                        "role": "assistant",
                        "text": assistant,
                        "session_id": "s-alpha",
                        "ts": "2026-02-01T12:00:05+02:00",
                    }),
                    json.dumps({
                        "role": "user",
                        "text": s1,
                        "session_id": "s-alpha",
                        "ts": "2026-02-01T12:01:00+02:00",
                    }),
                ]
            )
            + "\n"
        ).encode("utf-8")
        + b'\xff\xfe{"role":"user","text":"bad"}\n'
    )

    _write_jsonl(
        folder / "sessions" / "b_claude.jsonl",
        [
            {
                "type": "user",
                "sessionId": "s-beta",
                "timestamp": "2026-02-02T15:30:00Z",
                "message": {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": s3},
                        {"type": "text", "text": s1},
                    ],
                },
            },
            {
                "type": "user",
                "sessionId": "s-beta",
                "timestamp": "not-a-timestamp",
                "message": {
                    "role": "user",
                    "content": "The ledger keeps immutable audit entries forever.",
                },
            },
        ],
    )

    candidates = extract_transcripts(folder)
    assert [c.text for c in candidates] == [
        s1,
        s2,
        s3,
        "The ledger keeps immutable audit entries forever.",
    ]
    assert [c.source for c in candidates] == [
        "transcript:sessions/a_turns.jsonl",
        "transcript:sessions/a_turns.jsonl",
        "transcript:sessions/b_claude.jsonl",
        "transcript:sessions/b_claude.jsonl",
    ]
    assert [c.commit_date for c in candidates] == [
        "2026-02-01T10:00:00Z",
        "2026-02-01T10:00:00Z",
        "2026-02-02T15:30:00Z",
        None,
    ]


def test_check_and_emit_candidates_include_transcript_only_folder_without_writing_db(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "memory.db"
    MemoryStore(str(db_path)).close()

    folder = tmp_path / "transcript_only"
    turn_one = "The billing worker must retry each failed charge three times."
    turn_two = "We always run the migration check before restarting workers."
    _write_jsonl(
        folder / "sessions" / "turns.jsonl",
        [
            {
                "role": "user",
                "text": turn_one,
                "session_id": "sess-1",
                "ts": "2026-03-01T10:00:00Z",
            },
            {
                "role": "assistant",
                "text": "Assistant suggestions must not appear.",
                "session_id": "sess-1",
                "ts": "2026-03-01T10:00:05Z",
            },
            {
                "role": "user",
                "text": turn_two,
                "session_id": "sess-1",
                "ts": "2026-03-01T10:01:00Z",
            },
        ],
    )

    code_check, out_check = _run_cli(db_path, monkeypatch, "onboard", str(folder), "--check")
    assert code_check == 0
    assert "new since last onboard: 2 candidates" in out_check
    assert "beliefs to label: 2" in out_check
    assert _ro_count(db_path, "beliefs") == 0
    assert _ro_count(db_path, "onboard_sessions") == 0
    assert _ro_count(db_path, "ingest_log") == 0

    code_preview, out_preview = _run_cli(
        db_path, monkeypatch, "onboard", str(folder), "--emit-candidates",
    )
    assert code_preview == 0
    assert "beliefs to label: 2" in out_preview
    assert '"sentences"' not in out_preview
    assert _ro_count(db_path, "beliefs") == 0
    assert _ro_count(db_path, "onboard_sessions") == 0

    code_emit, out_emit = _run_cli(
        db_path, monkeypatch, "onboard", str(folder), "--emit-candidates", "--yes",
    )
    assert code_emit == 0
    payload = json.loads(out_emit)
    sentences = payload["sentences"]
    assert [s["text"] for s in sentences] == [turn_one, turn_two]
    assert [s["source"] for s in sentences] == [
        "transcript:sessions/turns.jsonl",
        "transcript:sessions/turns.jsonl",
    ]
    assert _ro_count(db_path, "beliefs") == 0
    assert _ro_count(db_path, "ingest_log") == 0
    assert _ro_count(db_path, "onboard_sessions") == 1


def test_check_ignores_non_transcript_and_assistant_only_jsonl(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "non_transcript"
    _write_jsonl(folder / "metrics.jsonl", [{"latency_ms": 5, "status": "ok"}])
    _write_jsonl(
        folder / "turns.jsonl",
        [{"role": "assistant", "text": "Only assistant messages live in this file."}],
    )
    store = MemoryStore(str(tmp_path / "memory.db"))
    try:
        res = check_onboard_candidates(store, folder)
        assert res.n_new == 0
        assert res.n_already_present == 0
        assert store.count_beliefs() == 0
        assert store.count_onboard_sessions() == 0
    finally:
        store.close()


def test_accept_classifications_commits_transcript_candidates_cleanly(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "transcript_only"
    req_line = "The billing worker must retry each failed charge three times."
    fact_line = "The ledger keeps immutable audit rows in SQLite."
    _write_jsonl(
        folder / "sessions" / "turns.jsonl",
        [
            {
                "role": "user",
                "text": req_line,
                "session_id": "sess-1",
                "ts": "2026-03-01T10:00:00Z",
            },
            {
                "role": "user",
                "text": fact_line,
                "session_id": "sess-1",
                "ts": "2026-03-02T11:00:00Z",
            },
        ],
    )
    store = MemoryStore(str(tmp_path / "memory.db"))
    try:
        before = check_onboard_candidates(store, folder)
        assert before.n_new == 2
        assert store.count_beliefs() == 0

        started = start_onboard_session(store, folder, now="2026-05-01T00:00:00Z")
        assert len(started.sentences) == 2

        labels = [
            HostClassification(
                index=s.index,
                belief_type=(
                    BELIEF_REQUIREMENT if "must" in s.text else BELIEF_FACTUAL
                ),
                persist=True,
            )
            for s in started.sentences
        ]
        summary = accept_classifications(
            store, started.session_id, labels, now="2026-05-01T00:01:00Z",
        )
        assert summary.inserted == 2
        assert summary.skipped_existing == 0
        assert summary.skipped_unclassified == 0
        assert store.count_beliefs() == 2
        assert store.list_unstamped_ingest_log() == []

        beliefs_by_text = {}
        for bid in store.list_belief_ids():
            b = store.get_belief(bid)
            assert b is not None
            beliefs_by_text[b.content] = b
        assert beliefs_by_text[req_line].created_at == "2026-03-01T10:00:00Z"
        assert beliefs_by_text[fact_line].created_at == "2026-03-02T11:00:00Z"
        assert beliefs_by_text[req_line].origin == ORIGIN_AGENT_INFERRED

        anchors = store.get_doc_anchors(beliefs_by_text[req_line].id)
        assert any(
            a.doc_uri == "file:transcript:sessions/turns.jsonl" for a in anchors
        )

        replay = replay_full_equality(store)
        assert replay.total_log_rows == 2
        assert replay.matched == 2
        assert replay.mismatched == 0
        assert replay.derived_orphan == 0
        assert replay.canonical_orphan == 0

        after = check_onboard_candidates(store, folder)
        assert after.n_new == 0
        assert after.n_already_present == 2
    finally:
        store.close()


def test_check_reports_already_present_after_scan_repo_ingests_transcripts(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "transcript_only"
    said = "The billing worker must retry each failed charge three times."
    _write_jsonl(
        folder / "sessions" / "turns.jsonl",
        [
            {
                "role": "user",
                "text": said,
                "session_id": "sess-1",
                "ts": "2026-03-01T10:00:00Z",
            },
        ],
    )
    store = MemoryStore(str(tmp_path / "memory.db"))
    try:
        scanned = scan_repo(store, folder)
        assert scanned.inserted == 1

        check = check_onboard_candidates(store, folder)
        assert check.n_new == 0
        assert check.n_already_present == 1
    finally:
        store.close()
