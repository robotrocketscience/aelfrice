"""A `codex exec` turn is not logged as the user's words.

A manager session that starts `codex exec` from its shell passes its own
environment on, including `CLAUDE_CODE_ENTRYPOINT=cli`, and Codex runs
hooks with that environment. The worker's scripted prompt then reached the
turn log as a user line.

The primary signal is the dispatcher's label, `CLAUDE_CODE_ENTRYPOINT=sdk-cli`.
Without it, the logger reads the Codex rollout at `transcript_path`: the
start record of the current turn (`task_started`, keyed by the payload's
`turn_id`) carries `turn_attribution.turn_trigger`, `exec` for a turn
`codex exec` submits and `user` for one typed in the terminal. The prompt
decides and marks the turn; its Stop reads only the mark.

The behavior tests drive the `aelf-transcript-logger` entry point with
Codex payloads, under the label a manager session passes on. The parser
tests call `print_mode.is_codex_exec_turn` directly, so a guard that
raises is seen, not swallowed by the logger's fail-open handler.
"""
from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

import pytest

from aelfrice import print_mode, transcript_logger

_SID = "019d0000-0000-7000-8000-000000000001"
_T1 = "019d0000-0000-7000-8000-0000000000a1"
_T2 = "019d0000-0000-7000-8000-0000000000a2"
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


def _header(session_id: str = _SID, source: str = "exec") -> str:
    return json.dumps({
        "timestamp": "2026-12-01T00:00:00.000Z",
        "type": "session_meta",
        "payload": {
            "session_id": session_id, "id": session_id,
            "timestamp": "2026-12-01T00:00:00.000Z", "cwd": "/work",
            "originator": "codex_exec" if source == "exec" else "codex-tui",
            "cli_version": "0.173.0", "source": source,
            "base_instructions": {"text": "x" * 15_000},
        },
    })


def _turn_start(turn_id: str, trigger: object = "exec", *, attribution: object = None) -> str:
    """A turn-start record as Codex 0.173.0 writes it."""
    attr = attribution if attribution is not None else {
        "turn_id": turn_id, "turn_trigger": trigger,
        "parent_turn_id": None, "initiating_agent_path": None,
        "root_turn_id": turn_id,
    }
    payload: dict[str, object] = {"type": "task_started", "turn_id": turn_id}
    if attr != "absent":
        payload["turn_attribution"] = attr
    return json.dumps({
        "timestamp": "2026-12-01T00:00:01.000Z", "type": "event_msg",
        "payload": payload,
    })


def _message(text: str = _PROMPT) -> str:
    return json.dumps({
        "timestamp": "2026-12-01T00:00:02.000Z", "type": "response_item",
        "payload": {"type": "message", "role": "user",
                    "content": [{"type": "input_text", "text": text}]},
    })


def _write(tmp_path: Path, lines: list[str], *, end: str = "\n") -> Path:
    path = tmp_path / "rollout-2026-12-01T00-00-00-0000.jsonl"
    path.write_bytes(("\n".join(lines) + end).encode("utf-8"))
    return path


def _rollout(
    tmp_path: Path, turns: list[tuple[str, object]], *, source: str = "exec",
    session_id: str = _SID,
) -> Path:
    lines = [_header(session_id, source)]
    for turn_id, trigger in turns:
        lines += [_turn_start(turn_id, trigger), _message()]
    return _write(tmp_path, lines)


def _payload(
    event: str, transcript: Path | str | None, cwd: Path, turn_id: str = _T1,
) -> dict[str, object]:
    """A Codex hook payload: the common fields plus the event's own."""
    base: dict[str, object] = {
        "session_id": _SID,
        "transcript_path": str(transcript) if transcript is not None else None,
        "cwd": str(cwd),
        "hook_event_name": event,
        "model": "gpt-5.5-codex",
        "permission_mode": "bypassPermissions",
        "turn_id": turn_id,
    }
    if event == "UserPromptSubmit":
        base["prompt"] = _PROMPT
    else:
        base["stop_hook_active"] = False
        base["last_assistant_message"] = _REPLY
    return base


def _run(payload: dict[str, object]) -> None:
    rc = transcript_logger.main(
        stdin=io.StringIO(json.dumps(payload)), stderr=io.StringIO())
    assert rc == 0


def _roles(tmp_path: Path) -> list[str]:
    out = tmp_path / "transcripts" / transcript_logger.TURNS_FILENAME
    if not out.exists():
        return []
    return [str(json.loads(x).get("role"))
            for x in out.read_text(encoding="utf-8").splitlines() if x.strip()]


def _prompt(tmp_path: Path, transcript: Path | str | None,
            turn_id: str = _T1, cwd: Path | None = None) -> None:
    _run(_payload("UserPromptSubmit", transcript, cwd or tmp_path, turn_id))


def _stop(tmp_path: Path, transcript: Path | str | None,
          turn_id: str = _T1, cwd: Path | None = None) -> None:
    _run(_payload("Stop", transcript, cwd or tmp_path, turn_id))


def _turn(tmp_path: Path, transcript: Path | str | None,
          turn_id: str = _T1, cwd: Path | None = None) -> list[str]:
    _prompt(tmp_path, transcript, turn_id, cwd)
    _stop(tmp_path, transcript, turn_id, cwd)
    return _roles(tmp_path)


_BOTH = ["user", "assistant"]


# --- the defect -------------------------------------------------------------

@pytest.mark.timeout(30)
def test_a_codex_exec_turn_is_not_logged(tmp_path: Path) -> None:
    assert _turn(tmp_path, _rollout(tmp_path, [(_T1, "exec")])) == []


@pytest.mark.timeout(30)
def test_an_interactive_codex_turn_is_logged(tmp_path: Path) -> None:
    assert _turn(tmp_path, _rollout(tmp_path, [(_T1, "user")], source="vscode")) == _BOTH


# --- resume: the current turn decides, not the thread ----------------------

@pytest.mark.timeout(30)
def test_resuming_an_exec_thread_in_the_terminal_is_logged(tmp_path: Path) -> None:
    """`codex resume --include-non-interactive` on an exec thread: the
    header still says `exec`, the new turn says `user`."""
    rollout = _rollout(tmp_path, [(_T1, "exec"), (_T2, "user")], source="exec")
    assert _turn(tmp_path, rollout, _T2) == _BOTH


@pytest.mark.timeout(30)
def test_codex_exec_resume_of_an_interactive_thread_is_not_logged(tmp_path: Path) -> None:
    rollout = _rollout(tmp_path, [(_T1, "user"), (_T2, "exec")], source="vscode")
    assert _turn(tmp_path, rollout, _T2) == []


@pytest.mark.timeout(30)
def test_an_earlier_exec_turn_does_not_skip_a_later_interactive_one(
    tmp_path: Path,
) -> None:
    """The mark of the exec turn must not carry over to the next turn's Stop."""
    rollout = _rollout(tmp_path, [(_T1, "exec")])
    assert _turn(tmp_path, rollout, _T1) == []
    rollout = _rollout(tmp_path, [(_T1, "exec"), (_T2, "user")])
    assert _turn(tmp_path, rollout, _T2) == _BOTH


# --- what the rollout must say ---------------------------------------------

@pytest.mark.timeout(30)
@pytest.mark.parametrize("trigger", [
    "user", "memory_consolidation", "EXEC", "", None, ["exec"], {"t": "exec"}, 7,
], ids=["user", "memory", "upper", "empty", "null", "list", "object", "int"])
def test_only_the_exec_trigger_is_headless(tmp_path: Path, trigger: object) -> None:
    assert _turn(tmp_path, _rollout(tmp_path, [(_T1, trigger)])) == _BOTH


@pytest.mark.timeout(30)
def test_a_turn_start_without_attribution_is_logged(tmp_path: Path) -> None:
    """Codex before 0.173.0 writes no `turn_attribution`."""
    rollout = _write(tmp_path, [_header(), _turn_start(_T1, attribution="absent"), _message()])
    assert _turn(tmp_path, rollout) == _BOTH


@pytest.mark.timeout(30)
def test_a_turn_missing_from_the_rollout_is_logged(tmp_path: Path) -> None:
    assert _turn(tmp_path, _rollout(tmp_path, [(_T2, "exec")]), _T1) == _BOTH


@pytest.mark.timeout(30)
def test_a_header_for_another_session_is_logged(tmp_path: Path) -> None:
    rollout = _rollout(tmp_path, [(_T1, "exec")], session_id="other-session")
    assert _turn(tmp_path, rollout) == _BOTH


@pytest.mark.timeout(30)
def test_a_header_with_only_an_id_is_matched_on_it(tmp_path: Path) -> None:
    header = json.dumps({"type": "session_meta",
                         "payload": {"id": _SID, "source": "exec"}})
    rollout = _write(tmp_path, [header, _turn_start(_T1), _message()])
    assert _turn(tmp_path, rollout) == []


@pytest.mark.timeout(30)
def test_a_turn_start_without_a_newline_is_not_read(tmp_path: Path) -> None:
    rollout = _write(tmp_path, [_header(), _turn_start(_T1)], end="")
    assert _turn(tmp_path, rollout) == _BOTH


@pytest.mark.timeout(30)
def test_only_a_turn_start_event_counts(tmp_path: Path) -> None:
    """A later event of another `*_started` type does not decide the turn."""
    other = json.dumps({"type": "event_msg", "payload": {
        "type": "item_started", "turn_id": _T1,
        "turn_attribution": {"turn_id": _T1, "turn_trigger": "exec"}}})
    rollout = _write(tmp_path, [_header(), _turn_start(_T1, "user"), other])
    assert _turn(tmp_path, rollout) == _BOTH


# --- Stop follows its prompt and reads no rollout --------------------------

@pytest.mark.timeout(30)
def test_a_reply_is_logged_when_its_prompt_was(tmp_path: Path) -> None:
    """The turn start appears between the prompt and Stop: the prompt was
    logged, so the reply is too."""
    rollout = _rollout(tmp_path, [])
    _prompt(tmp_path, rollout)
    _rollout(tmp_path, [(_T1, "exec")])
    _stop(tmp_path, rollout)
    assert _roles(tmp_path) == _BOTH


@pytest.mark.timeout(30)
def test_a_reply_is_skipped_when_its_prompt_was(tmp_path: Path) -> None:
    """The rollout is gone by Stop; the prompt's mark still decides."""
    rollout = _rollout(tmp_path, [(_T1, "exec")])
    _prompt(tmp_path, rollout)
    rollout.unlink()
    _stop(tmp_path, rollout)
    assert _roles(tmp_path) == []


@pytest.mark.timeout(30)
def test_a_mark_that_cannot_be_written_keeps_the_whole_turn(tmp_path: Path) -> None:
    """Skipping the prompt without a mark would log a reply with no prompt."""
    transcripts = tmp_path / "transcripts"
    transcripts.mkdir()
    (transcripts / transcript_logger.CODEX_EXEC_MARKER_DIRNAME).write_text("x")
    assert _turn(tmp_path, _rollout(tmp_path, [(_T1, "exec")])) == _BOTH


@pytest.mark.timeout(30)
def test_a_failed_sweep_still_skips_the_whole_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The mark is written before the sweep; a sweep error must not then
    log the prompt while Stop skips the reply."""
    def _refuse(_path: object) -> None:
        raise PermissionError("sweep refused")

    rollout = _rollout(tmp_path, [(_T1, "exec")])
    with monkeypatch.context() as patched:
        patched.setattr(transcript_logger.os, "scandir", _refuse)
        _prompt(tmp_path, rollout)
    _stop(tmp_path, rollout)
    assert _roles(tmp_path) == []


@pytest.mark.timeout(30)
def test_stop_alone_does_not_read_the_rollout(tmp_path: Path) -> None:
    _stop(tmp_path, _rollout(tmp_path, [(_T1, "exec")]))
    assert _roles(tmp_path) == ["assistant"]


@pytest.mark.timeout(30)
def test_an_old_mark_is_swept_when_a_new_one_is_written(tmp_path: Path) -> None:
    marks = tmp_path / "transcripts" / transcript_logger.CODEX_EXEC_MARKER_DIRNAME
    marks.mkdir(parents=True)
    old, fresh = marks / "old", marks / "fresh"
    old.write_text("t", encoding="utf-8")
    fresh.write_text("t", encoding="utf-8")
    past = 1_000_000.0
    os.utime(old, (past, past))
    _prompt(tmp_path, _rollout(tmp_path, [(_T1, "exec")]))
    assert not old.exists()
    assert fresh.exists()


@pytest.mark.timeout(30)
@pytest.mark.parametrize("message", ["absent", "", "   \n"], ids=["absent", "empty", "whitespace"])
@pytest.mark.parametrize("trigger", ["exec", "user"])
def test_a_skipped_stop_does_not_read_the_rollout_for_its_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, message: str, trigger: str,
) -> None:
    """With no reply text on the payload, a logged Stop falls back on the
    transcript; a skipped one must not open it. `user` is the control
    that shows the spy sees the fallback."""
    reads: list[object] = []

    def _spy(path: object) -> None:
        reads.append(path)

    monkeypatch.setattr(transcript_logger, "_last_assistant_text", _spy)
    rollout = _rollout(tmp_path, [(_T1, trigger)])
    _prompt(tmp_path, rollout)
    payload = _payload("Stop", rollout, tmp_path)
    if message == "absent":
        del payload["last_assistant_message"]
    else:
        payload["last_assistant_message"] = message
    _run(payload)
    if trigger == "exec":
        assert reads == []
        assert _roles(tmp_path) == []
    else:
        assert reads == [str(rollout)]
        assert _roles(tmp_path) == _BOTH


class _ScandirWithAVanishedEntry:
    """`os.scandir` whose first entry is removed after it was listed, as
    when another session's sweep or atomic rename gets there first."""

    def __init__(self, path: str, gone: Path) -> None:
        self._it = _REAL_SCANDIR(path)
        entries = list(self._it)
        entries.sort(key=lambda e: e.name != gone.name)
        gone.unlink()
        self._entries = iter(entries)

    def __enter__(self) -> _ScandirWithAVanishedEntry:
        return self

    def __exit__(self, *exc: object) -> None:
        self._it.close()

    def __iter__(self) -> _ScandirWithAVanishedEntry:
        return self

    def __next__(self) -> os.DirEntry[str]:
        return next(self._entries)


_REAL_SCANDIR = os.scandir


@pytest.mark.timeout(30)
def test_a_mark_that_vanishes_mid_sweep_does_not_stop_the_sweep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    marks = tmp_path / "transcripts" / transcript_logger.CODEX_EXEC_MARKER_DIRNAME
    marks.mkdir(parents=True)
    gone, old = marks / "gone", marks / "old"
    for path in (gone, old):
        path.write_text("t", encoding="utf-8")
        os.utime(path, (1_000_000.0, 1_000_000.0))
    monkeypatch.setattr(
        transcript_logger.os, "scandir",
        lambda path: _ScandirWithAVanishedEntry(str(path), gone))
    _prompt(tmp_path, _rollout(tmp_path, [(_T1, "exec")]))
    assert not old.exists()


# --- the read is safe -------------------------------------------------------

@pytest.mark.timeout(30)
def test_a_relative_rollout_path_is_not_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    rollout = _rollout(tmp_path, [(_T1, "exec")])
    monkeypatch.chdir(tmp_path)
    assert _turn(tmp_path, rollout.name) == _BOTH


@pytest.mark.timeout(30)
def test_a_dotdot_rollout_path_is_not_read(tmp_path: Path) -> None:
    rollout = _rollout(tmp_path, [(_T1, "exec")])
    (tmp_path / "sub").mkdir()
    dotted = str(tmp_path / "sub" / ".." / rollout.name)
    assert _turn(tmp_path, dotted) == _BOTH


@pytest.mark.timeout(30)
def test_a_symlinked_rollout_is_not_read(tmp_path: Path) -> None:
    rollout = _rollout(tmp_path, [(_T1, "exec")])
    link = tmp_path / "link.jsonl"
    try:
        link.symlink_to(rollout)
    except (OSError, NotImplementedError):
        pytest.skip("this platform cannot create a symlink here")
    assert _turn(tmp_path, link) == _BOTH


@pytest.mark.timeout(10)
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX FIFO")
def test_a_fifo_is_not_opened(tmp_path: Path) -> None:
    """A FIFO with no writer would block `open`; this reader must not.

    Called directly: the logger's older scheduled-prompt scan (#1780) opens
    `transcript_path` on its own and is outside this check.
    """
    fifo = tmp_path / "rollout.fifo"
    os.mkfifo(fifo)
    assert print_mode.is_codex_exec_turn(str(fifo), _SID, _T1) is False


@pytest.mark.timeout(30)
@pytest.mark.parametrize("transcript", [None, "", "missing", "dir", "nul"])
def test_no_readable_rollout_keeps_the_turn(tmp_path: Path, transcript: str | None) -> None:
    """`codex exec --ephemeral` gives no rollout: logged unless labeled."""
    if transcript == "missing":
        transcript = str(tmp_path / "missing.jsonl")
    elif transcript == "dir":
        (tmp_path / "d").mkdir()
        transcript = str(tmp_path / "d")
    elif transcript == "nul":
        transcript = str(tmp_path / "a\x00b")
    assert _turn(tmp_path, transcript) == _BOTH


@pytest.mark.timeout(30)
def test_a_header_line_past_the_bound_is_not_read(tmp_path: Path) -> None:
    """Valid JSON, then whitespace past the bound: the line is incomplete
    within the bound, so it is not parsed."""
    header = _header() + " " * print_mode.CODEX_HEADER_MAX_BYTES
    rollout = _write(tmp_path, [header, _turn_start(_T1), _message()])
    assert _turn(tmp_path, rollout) == _BOTH


@pytest.mark.timeout(30)
def test_a_header_line_that_ends_on_the_bound_is_read(tmp_path: Path) -> None:
    base = _header()
    header = base + " " * (print_mode.CODEX_HEADER_MAX_BYTES - len(base) - 1)
    assert len(header) + 1 == print_mode.CODEX_HEADER_MAX_BYTES
    rollout = _write(tmp_path, [header, _turn_start(_T1), _message()])
    assert _turn(tmp_path, rollout) == []


@pytest.mark.timeout(30)
def test_the_current_turn_is_found_past_a_long_history(tmp_path: Path) -> None:
    """A resumed thread can be far longer than the window; the current
    turn's start sits at its end."""
    filler = [_message("y" * 1000) for _ in range(2 * print_mode.CODEX_TAIL_MAX_BYTES // 1000)]
    rollout = _write(tmp_path, [_header(), *filler, _turn_start(_T1), _message()])
    assert _turn(tmp_path, rollout) == []


@pytest.mark.timeout(30)
def test_a_turn_start_before_the_window_is_not_read(tmp_path: Path) -> None:
    filler = [_message("y" * 1000) for _ in range(2 * print_mode.CODEX_TAIL_MAX_BYTES // 1000)]
    rollout = _write(tmp_path, [_header(), _turn_start(_T1), *filler])
    assert _turn(tmp_path, rollout) == _BOTH


@pytest.mark.timeout(30)
def test_a_line_cut_by_the_window_is_not_read(tmp_path: Path) -> None:
    """The window opens exactly where a turn-start record begins inside a
    longer line; that piece is the end of another line and must not count."""
    record = _turn_start(_T1)
    filler_len = print_mode.CODEX_TAIL_MAX_BYTES - len(record) - 1
    lines = [_header(), "garbage" + record, "z" * (filler_len - 1)]
    rollout = _write(tmp_path, lines)
    size = rollout.stat().st_size
    assert size - print_mode.CODEX_TAIL_MAX_BYTES == len(lines[0]) + 1 + len("garbage")
    assert _turn(tmp_path, rollout) == _BOTH


# --- the overrides and the dispatcher label --------------------------------

@pytest.mark.timeout(30)
def test_the_env_override_logs_a_codex_exec_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AELFRICE_CAPTURE_PRINT_MODE", "1")
    assert _turn(tmp_path, _rollout(tmp_path, [(_T1, "exec")])) == _BOTH


@pytest.mark.timeout(30)
def test_the_toml_override_logs_a_codex_exec_turn(tmp_path: Path) -> None:
    """Read from the payload's `cwd`, the worker's project."""
    project = tmp_path / "project"
    project.mkdir()
    (project / ".aelfrice.toml").write_text("[ingest]\ncapture_print_mode = true\n")
    rollout = _rollout(tmp_path, [(_T1, "exec")])
    assert _turn(tmp_path, rollout, cwd=project) == _BOTH


@pytest.mark.timeout(30)
@pytest.mark.parametrize("transcript", ["none", "interactive-turn"])
def test_the_dispatcher_label_skips_any_codex_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, transcript: str,
) -> None:
    """The primary signal, and the only one for `codex exec --ephemeral`
    and for a host with no headless signal of its own."""
    monkeypatch.setenv("CLAUDE_CODE_ENTRYPOINT", "sdk-cli")
    path = None if transcript == "none" else _rollout(tmp_path, [(_T1, "user")])
    assert _turn(tmp_path, path) == []


@pytest.mark.timeout(30)
def test_a_claude_payload_is_not_read_as_codex(tmp_path: Path) -> None:
    payload = _payload("UserPromptSubmit", _rollout(tmp_path, [(_T1, "exec")]), tmp_path)
    del payload["turn_id"]
    _run(payload)
    assert _roles(tmp_path) == ["user"]


# --- the parser never raises (called directly, so nothing masks a raise) ----

def _rollout_line(tmp_path: Path, line: str, header: str | None = None) -> str:
    return str(_write(tmp_path, [header if header is not None else _header(), line]))


@pytest.mark.timeout(30)
@pytest.mark.parametrize("line", [
    json.dumps(["task_started", _T1]),
    json.dumps({"type": "event_msg", "payload": ["task_started", _T1]}),
    json.dumps({"type": "event_msg", "payload": {"type": "task_started",
                "turn_id": _T1, "turn_attribution": ["exec"]}}),
    json.dumps({"type": "response_item", "payload": {"type": "task_started",
                "turn_id": _T1, "turn_attribution": {"turn_trigger": "exec"}}}),
    "[" * 100_000 + "task_started",
], ids=["record-list", "payload-list", "attribution-list", "not-event-msg", "deep"])
def test_a_malformed_turn_record_is_not_exec(tmp_path: Path, line: str) -> None:
    assert print_mode.is_codex_exec_turn(_rollout_line(tmp_path, line), _SID, _T1) is False


@pytest.mark.timeout(30)
@pytest.mark.parametrize("header", [
    json.dumps(["session_meta"]),
    json.dumps({"type": "session_meta", "payload": [_SID]}),
    json.dumps({"type": "event_msg", "payload": {"session_id": _SID}}),
], ids=["header-list", "header-payload-list", "header-not-session-meta"])
def test_a_malformed_header_is_not_exec(tmp_path: Path, header: str) -> None:
    path = _rollout_line(tmp_path, _turn_start(_T1), header=header)
    assert print_mode.is_codex_exec_turn(path, _SID, _T1) is False


@pytest.mark.timeout(30)
@pytest.mark.parametrize("args", [
    (7, _SID, _T1), ("PATH", 7, _T1), ("PATH", _SID, None), ("PATH", "", _T1),
    ("PATH", _SID, ""),
], ids=["path-int", "session-int", "turn-none", "session-empty", "turn-empty"])
def test_non_string_arguments_are_not_exec(tmp_path: Path, args: tuple[object, ...]) -> None:
    path = _rollout_line(tmp_path, _turn_start(_T1))
    resolved = tuple(path if a == "PATH" else a for a in args)
    assert print_mode.is_codex_exec_turn(*resolved) is False


@pytest.mark.timeout(30)
def test_the_parser_reads_a_well_formed_exec_turn(tmp_path: Path) -> None:
    """The positive control for the parser tests above."""
    path = _rollout_line(tmp_path, _turn_start(_T1))
    assert print_mode.is_codex_exec_turn(path, _SID, _T1) is True


@pytest.mark.timeout(30)
def test_a_rollout_that_grew_after_its_size_was_read_is_read_only_that_far(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Codex can still be writing line 1 when the hook stats the file, so
    the size can be smaller than the header read next. A negative count
    would make `read` run to the end of the file, unbounded."""
    path = _rollout_line(tmp_path, _turn_start(_T1))
    real_open = print_mode._open_regular_file  # pyright: ignore[reportPrivateUsage]

    def _stat_when_empty(p: str) -> tuple[object, int] | None:
        opened = real_open(p)
        return None if opened is None else (opened[0], 0)

    monkeypatch.setattr(print_mode, "_open_regular_file", _stat_when_empty)
    assert print_mode.is_codex_exec_turn(path, _SID, _T1) is False
