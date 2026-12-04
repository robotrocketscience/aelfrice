"""#2030 / IB-04c: `aelf onboard <path>` ingests past session transcripts."""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from aelfrice.models import (
    EDGE_DERIVED_FROM,
    EDGE_TEMPORAL_NEXT,
    INGEST_SOURCE_TRANSCRIPT,
    ORIGIN_USER_TRANSCRIPT,
)
from aelfrice.scanner import scan_repo
from aelfrice.store import MemoryStore

pytestmark = pytest.mark.timeout(120)

_SCRIPTS_DIR = Path(sys.executable).parent
_CMD_TIMEOUT = 60


def _script(name: str) -> str:
    for suffix in ("", ".exe", ".cmd", ".bat"):
        candidate = _SCRIPTS_DIR / f"{name}{suffix}"
        if candidate.exists():
            return str(candidate)
    raise AssertionError(f"console script {name} not installed in {_SCRIPTS_DIR}")


def _store_env(tmp_path: Path, name: str = "store") -> dict[str, str]:
    root = tmp_path / name
    (root / "home").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.pop("ANTHROPIC_API_KEY", None)
    env.update(
        HOME=str(root / "home"),
        AELFRICE_DB=str(root / "memory.db"),
        AELFRICE_USER_DB=str(root / "user" / "memory.db"),
        AELFRICE_TRANSCRIPTS_DIR=str(root / "transcripts"),
        AELFRICE_CORE_GATE_BACKGROUND="0",
    )
    return env


def _run_aelf(env: dict[str, str], *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [_script("aelf"), *args],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=_CMD_TIMEOUT,
        cwd=env["HOME"],
        check=False,
    )


def _git(repo: Path, *args: str) -> None:
    env = dict(os.environ)
    env.update(
        GIT_AUTHOR_DATE="2026-01-01T00:00:00Z",
        GIT_COMMITTER_DATE="2026-01-01T00:00:00Z",
    )
    proc = subprocess.run(
        [
            "git",
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=_CMD_TIMEOUT,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(r) for r in records) + "\n",
        encoding="utf-8",
    )


def _query(
    env: dict[str, str], sql: str, params: tuple[object, ...] = (),
) -> list[tuple[object, ...]]:
    conn = sqlite3.connect(f"file:{env['AELFRICE_DB']}?mode=ro", uri=True)
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def test_onboard_subprocess_ingests_turns_and_claude_logs_as_transcripts(
    tmp_path: Path,
) -> None:
    env = _store_env(tmp_path)
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    (repo / "README.md").write_text(
        "The project keeps its deployment guide in the repository root.\n",
        encoding="utf-8",
    )

    turn_one = "The billing worker must retry each failed charge three times."
    turn_two = "We always run the migration check before restarting workers."
    assistant_line = "Assistant suggestions must never enter the belief graph."
    claude_line = "The checkout service prefers idempotency keys on every request."

    _write_jsonl(
        repo / "sessions" / "turns.jsonl",
        [
            {
                "role": "user",
                "text": turn_one,
                "session_id": "sess-alpha",
                "ts": "2026-02-01T10:00:00Z",
            },
            {
                "role": "assistant",
                "text": assistant_line,
                "session_id": "sess-alpha",
                "ts": "2026-02-01T10:00:05Z",
            },
            {
                "role": "user",
                "text": turn_two,
                "session_id": "sess-alpha",
                "ts": "2026-02-01T10:01:00Z",
            },
        ],
    )
    _write_jsonl(
        repo / "archive" / "claude-session.jsonl",
        [
            {
                "type": "user",
                "sessionId": "sess-beta",
                "timestamp": "2026-02-02T12:00:00Z",
                "message": {"role": "user", "content": claude_line},
            },
        ],
    )

    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "chore: seed docs and past transcripts")

    first = _run_aelf(env, "onboard", str(repo))
    assert first.returncode == 0, first.stderr

    beliefs = {
        str(content): (str(bid), str(origin), str(session_id))
        for bid, content, origin, session_id in _query(
            env,
            "SELECT id, content, origin, session_id FROM beliefs",
        )
    }
    assert turn_one in beliefs
    assert turn_two in beliefs
    assert claude_line in beliefs
    assert assistant_line not in beliefs

    assert beliefs[turn_one][1] == ORIGIN_USER_TRANSCRIPT
    assert beliefs[turn_one][2] == "sess-alpha"
    assert beliefs[claude_line][1] == ORIGIN_USER_TRANSCRIPT
    assert beliefs[claude_line][2] == "sess-beta"

    for text in (turn_one, turn_two, claude_line):
        bid = beliefs[text][0]
        log_rows = _query(
            env,
            "SELECT source_kind, source_path FROM ingest_log WHERE raw_text = ?",
            (text,),
        )
        assert (INGEST_SOURCE_TRANSCRIPT, "transcript") in log_rows
        doc_rows = _query(
            env,
            "SELECT doc_uri FROM belief_documents WHERE belief_id = ?",
            (bid,),
        )
        assert any(str(uri).startswith("file:transcript#") for (uri,) in doc_rows)

    edges = {
        (str(src), str(dst), str(etype))
        for src, dst, etype in _query(env, "SELECT src, dst, type FROM edges")
    }
    id_one = beliefs[turn_one][0]
    id_two = beliefs[turn_two][0]
    assert (id_two, id_one, EDGE_DERIVED_FROM) in edges
    assert (id_two, id_one, EDGE_TEMPORAL_NEXT) in edges

    # Re-onboarding the same repo is idempotent and inserts nothing new.
    second = _run_aelf(env, "onboard", str(repo))
    assert second.returncode == 0, second.stderr
    assert "0 added," in second.stdout
    assert "skipped (already present)" in second.stdout


def test_onboard_skips_excluded_dirs_symlinks_inedible_and_bad_jsonl(
    tmp_path: Path,
) -> None:
    env = _store_env(tmp_path)
    folder = tmp_path / "plain_folder"
    folder.mkdir()

    kept = "The worker pool drains pending jobs before shutting down."
    _write_jsonl(
        folder / "logs" / "session.jsonl",
        [
            {"role": "user", "text": kept, "session_id": "s1", "ts": "2026-03-01T00:00:00Z"},
        ],
    )

    for skip_dir in (".git", ".claude", ".venv", "node_modules"):
        _write_jsonl(
            folder / skip_dir / "ignored.jsonl",
            [
                {
                    "role": "user",
                    "text": f"Sentence inside {skip_dir} must never be ingested.",
                    "session_id": "s-skip",
                    "ts": "2026-03-01T00:00:00Z",
                },
            ],
        )

    _write_jsonl(
        folder / "INEDIBLE_private.jsonl",
        [
            {
                "role": "user",
                "text": "Private secret inside inedible file must be skipped.",
                "session_id": "s-ined",
                "ts": "2026-03-01T00:00:00Z",
            },
        ],
    )
    _write_jsonl(
        folder / "INEDIBLE_dir" / "nested.jsonl",
        [
            {
                "role": "user",
                "text": "Private secret inside inedible directory must be skipped.",
                "session_id": "s-ined-dir",
                "ts": "2026-03-01T00:00:00Z",
            },
        ],
    )

    outside = tmp_path / "outside.jsonl"
    _write_jsonl(
        outside,
        [
            {
                "role": "user",
                "text": "Symlink target outside folder must never be followed.",
                "session_id": "s-sym",
                "ts": "2026-03-01T00:00:00Z",
            },
        ],
    )
    try:
        (folder / "link.jsonl").symlink_to(outside)
    except OSError:
        # Symlink creation can fail without elevated privilege on Windows;
        # skip only the symlink fixture while running all other assertions.
        pass

    # Non-transcript JSONL and invalid UTF-8 bytes must not fail onboarding,
    # and valid turns in the same file before a bad byte are still counted.
    (folder / "metrics.jsonl").write_text(
        json.dumps({"latency_ms": 12, "ok": True}) + "\n",
        encoding="utf-8",
    )
    partial_ok = "The cache warms up before serving traffic."
    (folder / "corrupt.jsonl").write_bytes(
        (
            json.dumps({
                "role": "user",
                "text": partial_ok,
                "session_id": "s-partial",
                "ts": "2026-03-01T00:00:00Z",
            })
            + "\n"
        ).encode("utf-8")
        + b'\xff\xfe{"role":"user","text":"bad"}\n'
    )

    proc = _run_aelf(env, "onboard", str(folder))
    assert proc.returncode == 0, proc.stderr

    contents = {str(c) for (c,) in _query(env, "SELECT content FROM beliefs")}
    assert contents == {kept, partial_ok}
    assert "2 added," in proc.stdout


def test_scan_repo_ingests_transcript_when_root_has_inedible_ancestor(
    tmp_path: Path,
) -> None:
    root = tmp_path / "INEDIBLE_parent" / "project"
    said = "The scheduler retries failed dispatches after five seconds."
    _write_jsonl(
        root / "sessions" / "turns.jsonl",
        [
            {
                "role": "user",
                "text": said,
                "session_id": "s-root",
                "ts": "2026-04-01T00:00:00Z",
            },
        ],
    )
    store = MemoryStore(":memory:")
    try:
        result = scan_repo(store, root)
        assert result.inserted == 1
        assert result.total_candidates == 1
        beliefs = store.search_beliefs("scheduler")
        assert [b.content for b in beliefs] == [said]

        again = scan_repo(store, root)
        assert again.inserted == 0
        assert again.skipped_existing == 1
    finally:
        store.close()
