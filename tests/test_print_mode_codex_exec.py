"""A `codex exec` run is not logged as the user's words.

A manager session that starts `codex exec` from its shell passes its own
environment on, including `CLAUDE_CODE_ENTRYPOINT=cli`, and Codex runs
hooks with that environment. The worker's scripted prompt then reached the
turn log as a user line. Codex puts nothing in the hook payload that marks
`codex exec`; the first line of the rollout at `transcript_path` does: a
`session_meta` record whose `payload.source` is `"exec"`.

Every test drives the `aelf-transcript-logger` entry point with a Codex
payload on stdin, under the label a manager session passes on.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from aelfrice import transcript_logger

_PROMPT = "Refactor the retry loop in the deploy client to cap backoff at 30 seconds."
_REPLY = "The retry loop now caps backoff at thirty seconds."


@pytest.fixture(autouse=True)
def _pinned_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AELFRICE_DOTDIR", str(tmp_path / "dotdir"))
    monkeypatch.setenv("AELFRICE_DB", str(tmp_path / "pinned.db"))
    monkeypatch.setenv("AELFRICE_TRANSCRIPTS_DIR", str(tmp_path / "transcripts"))
    # No Stop-cadence ingest: the tests read the turn log, not a store.
    monkeypatch.setenv("AELFRICE_INGEST_STOP_FLUSH_TURNS", "0")
    monkeypatch.delenv("AELFRICE_CAPTURE_PRINT_MODE", raising=False)
    # The label an interactive Claude Code session passes to its children.
    monkeypatch.setenv("CLAUDE_CODE_ENTRYPOINT", "cli")
    work = tmp_path / "proc-cwd"
    work.mkdir()
    monkeypatch.chdir(work)


def _rollout(tmp_path: Path, source: object, *, first_line: str | None = None) -> Path:
    """A Codex rollout file: a session_meta header, then one user message."""
    path = tmp_path / "rollout-2026-12-01T00-00-00-0000.jsonl"
    header = first_line if first_line is not None else json.dumps({
        "timestamp": "2026-12-01T00:00:00.000Z",
        "type": "session_meta",
        "payload": {
            "id": "019d0000-0000-7000-8000-000000000001",
            "timestamp": "2026-12-01T00:00:00.000Z",
            "cwd": str(tmp_path),
            "originator": "codex_exec" if source == "exec" else "codex-tui",
            "cli_version": "0.173.0",
            "source": source,
            "model_provider": "openai",
            "base_instructions": {"text": "x" * 15_000},
        },
    })
    body = json.dumps({
        "timestamp": "2026-12-01T00:00:01.000Z",
        "type": "response_item",
        "payload": {"type": "message", "role": "user",
                    "content": [{"type": "input_text", "text": _PROMPT}]},
    })
    path.write_text(header + "\n" + body + "\n", encoding="utf-8")
    return path


def _payload(
    event: str, transcript: Path | str | None, cwd: Path,
) -> dict[str, object]:
    """A Codex hook payload, keys as the Codex hook input schema names them."""
    base: dict[str, object] = {
        "session_id": "019d0000-0000-7000-8000-000000000001",
        "transcript_path": str(transcript) if transcript is not None else None,
        "cwd": str(cwd),
        "hook_event_name": event,
        "model": "gpt-5.5-codex",
        "permission_mode": "bypassPermissions",
        "turn_id": "turn-1",
    }
    if event == "UserPromptSubmit":
        base["prompt"] = _PROMPT
    else:
        base["stop_hook_active"] = False
        base["last_assistant_message"] = _REPLY
    return base


def _run(payload: dict[str, object]) -> str:
    err = io.StringIO()
    rc = transcript_logger.main(stdin=io.StringIO(json.dumps(payload)), stderr=err)
    assert rc == 0
    return err.getvalue()


def _rows(tmp_path: Path) -> list[dict[str, object]]:
    out = tmp_path / "transcripts" / transcript_logger.TURNS_FILENAME
    if not out.exists():
        return []
    return [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()
            if x.strip()]


def _turn(tmp_path: Path, transcript: Path | str | None, cwd: Path | None = None) -> list[str]:
    """Run one prompt and its Stop; return the roles of the rows written."""
    where = cwd if cwd is not None else tmp_path
    _run(_payload("UserPromptSubmit", transcript, where))
    _run(_payload("Stop", transcript, where))
    return [str(r.get("role")) for r in _rows(tmp_path)]


# --- the defect -------------------------------------------------------------

@pytest.mark.timeout(30)
def test_a_codex_exec_prompt_is_not_logged(tmp_path: Path) -> None:
    _run(_payload("UserPromptSubmit", _rollout(tmp_path, "exec"), tmp_path))
    assert _rows(tmp_path) == []


@pytest.mark.timeout(30)
def test_a_codex_exec_reply_is_not_logged(tmp_path: Path) -> None:
    _run(_payload("Stop", _rollout(tmp_path, "exec"), tmp_path))
    assert _rows(tmp_path) == []


# --- what stays captured ----------------------------------------------------

@pytest.mark.timeout(30)
@pytest.mark.parametrize("source", ["cli", "vscode"])
def test_an_interactive_codex_session_is_logged(tmp_path: Path, source: str) -> None:
    """Codex 0.173.0's terminal UI writes `vscode`, not `cli`, so only
    `exec` may count as headless."""
    assert _turn(tmp_path, _rollout(tmp_path, source)) == ["user", "assistant"]


@pytest.mark.timeout(30)
@pytest.mark.parametrize("source", [
    "mcp", "", "EXEC", ["exec"], {"subagent": "review"}, None, 7,
], ids=["mcp", "empty", "upper", "list", "object", "null", "int"])
def test_only_the_exec_source_is_headless(tmp_path: Path, source: object) -> None:
    assert _turn(tmp_path, _rollout(tmp_path, source)) == ["user", "assistant"]


@pytest.mark.timeout(30)
@pytest.mark.parametrize("first_line", [
    "",
    "not json",
    "[1, 2]",
    json.dumps({"type": "response_item", "payload": {"source": "exec"}}),
    json.dumps({"type": "session_meta", "payload": "exec"}),
    json.dumps({"type": "session_meta"}),
], ids=["empty", "not-json", "not-object", "not-session-meta",
        "payload-not-object", "no-payload"])
def test_a_header_that_says_nothing_keeps_the_turn(
    tmp_path: Path, first_line: str,
) -> None:
    rollout = _rollout(tmp_path, "exec", first_line=first_line)
    assert _turn(tmp_path, rollout) == ["user", "assistant"]


@pytest.mark.timeout(30)
@pytest.mark.parametrize("transcript", [
    None, "", "missing.jsonl", "a\x00b",
], ids=["null", "empty", "missing", "nul"])
def test_no_readable_rollout_keeps_the_turn(
    tmp_path: Path, transcript: str | None,
) -> None:
    """`codex exec --ephemeral` gives no rollout; nothing marks it, so it
    is logged unless the dispatcher sets the entrypoint (below)."""
    path = str(tmp_path / transcript) if transcript == "missing.jsonl" else transcript
    assert _turn(tmp_path, path) == ["user", "assistant"]


@pytest.mark.timeout(30)
def test_a_directory_as_the_rollout_keeps_the_turn(tmp_path: Path) -> None:
    folder = tmp_path / "rollout-dir"
    folder.mkdir()
    assert _turn(tmp_path, folder) == ["user", "assistant"]


@pytest.mark.timeout(30)
def test_a_header_past_the_read_bound_keeps_the_turn(tmp_path: Path) -> None:
    """The header read is bounded; a longer first line is not parsed."""
    from aelfrice import print_mode

    pad = "x" * (print_mode.CODEX_HEADER_MAX_BYTES + 1)
    header = json.dumps({"type": "session_meta",
                         "payload": {"source": "exec", "pad": pad}})
    assert _turn(tmp_path, _rollout(tmp_path, "exec", first_line=header)) == [
        "user", "assistant"]


@pytest.mark.timeout(30)
def test_a_header_inside_the_read_bound_is_read(tmp_path: Path) -> None:
    """The other side of the bound: a header that ends on its last byte."""
    from aelfrice import print_mode

    stub = json.dumps({"type": "session_meta",
                       "payload": {"source": "exec", "pad": ""}})
    # The header line is the JSON plus its newline.
    pad = "x" * (print_mode.CODEX_HEADER_MAX_BYTES - len(stub) - 1)
    header = json.dumps({"type": "session_meta",
                         "payload": {"source": "exec", "pad": pad}})
    assert len(header) + 1 == print_mode.CODEX_HEADER_MAX_BYTES
    assert _turn(tmp_path, _rollout(tmp_path, "exec", first_line=header)) == []


@pytest.mark.timeout(30)
def test_a_payload_without_a_codex_turn_id_is_not_read_as_codex(
    tmp_path: Path,
) -> None:
    """The header is Codex's; a Claude payload's transcript is not read."""
    payload = _payload("UserPromptSubmit", _rollout(tmp_path, "exec"), tmp_path)
    del payload["turn_id"]
    _run(payload)
    assert [r.get("role") for r in _rows(tmp_path)] == ["user"]


# --- the override -----------------------------------------------------------

@pytest.mark.timeout(30)
def test_the_env_override_logs_a_codex_exec_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AELFRICE_CAPTURE_PRINT_MODE", "1")
    assert _turn(tmp_path, _rollout(tmp_path, "exec")) == ["user", "assistant"]


@pytest.mark.timeout(30)
def test_the_toml_override_logs_a_codex_exec_run(tmp_path: Path) -> None:
    """Read from the payload's `cwd`, the worker's project."""
    project = tmp_path / "project"
    project.mkdir()
    (project / ".aelfrice.toml").write_text("[ingest]\ncapture_print_mode = true\n")
    rollout = _rollout(tmp_path, "exec")
    assert _turn(tmp_path, rollout, cwd=project) == ["user", "assistant"]


# --- the dispatcher contract ------------------------------------------------

@pytest.mark.timeout(30)
@pytest.mark.parametrize("transcript", ["none", "interactive"])
def test_a_dispatcher_label_skips_a_run_with_no_exec_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, transcript: str,
) -> None:
    """The contract for a host with no headless signal (agy, or
    `codex exec --ephemeral`): the dispatcher sets
    `CLAUDE_CODE_ENTRYPOINT=sdk-cli` in the worker's environment."""
    monkeypatch.setenv("CLAUDE_CODE_ENTRYPOINT", "sdk-cli")
    path = None if transcript == "none" else _rollout(tmp_path, "cli")
    assert _turn(tmp_path, path) == []
