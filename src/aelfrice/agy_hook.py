"""`aelf-agy-hook`: the one hook command the Antigravity CLI (agy) runs.

agy runs this for each of its six hook events (``host_antigravity``
writes the table). It reads the agy payload, builds Claude-shaped
payloads with `aelfrice.agy_payload`, runs the existing hooks in process
on them, and writes the output agy reads. Event mapping, from
``docs/design/antigravity_hook_surface.md``:

==================  ==========================================================
agy event           aelfrice roles
==================  ==========================================================
SessionStart        session_start (baseline); marks the conversation
PreInvocation, 0    session_start if the conversation has no baseline marker,
                    transcript_ingest (user half), user_prompt_submit
PreInvocation, >0   search_tool_bash: injects context queued by PreToolUse
PreToolUse          pre_issue_guard and search_tool_bash on ``run_command``
PostToolUse         commit_ingest on ``run_command``
Stop                transcript_ingest (assistant half), stop
==================  ==========================================================

``--skip a,b`` drops roles, so `aelf setup --no-X` flags carry over.

Contract: always exit 0. agy blocks the tool when a PreToolUse hook exits
non-zero, so any failure is caught, reported on stderr, and turned into
the pass output. A PreToolUse pass prints nothing (``{}`` would deny the
tool); every other event prints a JSON object. Input the hook can't read
(past `MAX_PAYLOAD_BYTES`, not UTF-8, or JSON that doesn't parse, nesting
too deep included) may be a PreToolUse, so it prints nothing.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import traceback
from collections.abc import Callable, Mapping
from typing import IO, Final, cast

from aelfrice import agy_payload as ap
from aelfrice import agy_state
from aelfrice.agy_payload import (
    ROLE_COMMIT,
    ROLE_PRE_ISSUE,
    ROLE_SEARCH_BASH,
    ROLE_SESSION_START,
    ROLE_STOP,
    ROLE_TRANSCRIPT,
    ROLE_USER_PROMPT,
    parse_skip,
)
MAX_PAYLOAD_BYTES: Final[int] = 4 * 1024 * 1024
_DRAIN_CHUNK_BYTES: Final[int] = 64 * 1024
STOP_ALLOW: Final[dict[str, object]] = {"decision": "stop"}
EMPTY: Final[dict[str, object]] = {}
PRE_ISSUE_BLOCK_CODE: Final[int] = 2
_PRE_ISSUE_DEFAULT_REASON: Final[str] = (
    "aelfrice pre-issue guard: a similar issue or commit already exists"
)

# A hook entrypoint taking (stdin, stdout, stderr) keyword streams.
_StreamHook = Callable[..., int]


def _call(fn: _StreamHook, payload: Mapping[str, object], stderr: IO[str]) -> str:
    """Run a Claude hook entrypoint on `payload`; return what it wrote."""
    sin = io.StringIO(json.dumps(dict(payload)))
    sout = io.StringIO()
    fn(stdin=sin, stdout=sout, stderr=stderr)
    return sout.getvalue()


def _session_start_hook(payload: Mapping[str, object], stderr: IO[str]) -> str:
    from aelfrice.hook import session_start  # noqa: PLC0415

    return ap.hook_output_context(
        _call(session_start, ap.to_claude_session_start(payload), stderr)
    )


def _user_prompt_hook(claude: Mapping[str, object], stderr: IO[str]) -> str:
    from aelfrice.hook import user_prompt_submit  # noqa: PLC0415

    return ap.hook_output_context(_call(user_prompt_submit, claude, stderr))


def _transcript_hook(claude: Mapping[str, object], stderr: IO[str]) -> None:
    from aelfrice.transcript_logger import main as logger_main  # noqa: PLC0415

    logger_main(stdin=io.StringIO(json.dumps(dict(claude))), stderr=stderr)


def on_session_start(
    payload: Mapping[str, object], skip: frozenset[str], stderr: IO[str],
) -> dict[str, object]:
    agy_state.sweep_stale()
    cid = ap.conversation_id(payload)
    if ROLE_SESSION_START in skip:
        return EMPTY
    context = _session_start_hook(payload, stderr)
    if cid is not None:
        agy_state.mark_baseline(cid)
    return ap.inject_output([context]) or EMPTY


def on_pre_invocation(
    payload: Mapping[str, object], skip: frozenset[str], stderr: IO[str],
) -> dict[str, object]:
    cid = ap.conversation_id(payload)
    if ap.invocation_num(payload) > 0:
        if cid is None or ROLE_SEARCH_BASH in skip:
            return EMPTY
        return ap.inject_output([agy_state.take_pending(cid)]) or EMPTY
    texts: list[str] = []
    if cid is not None:
        # Context queued in a turn that ended before its next model call
        # (a cancel) belongs to that turn, not this one.
        agy_state.take_pending(cid)
        # The marker records a baseline sent, so a skipped role writes none.
        if ROLE_SESSION_START not in skip and not agy_state.has_baseline(cid):
            texts.append(_session_start_hook(payload, stderr))
            agy_state.mark_baseline(cid)
    claude = ap.to_claude_prompt(payload)
    if claude is not None:
        if ROLE_TRANSCRIPT not in skip:
            _transcript_hook(claude, stderr)
        if ROLE_USER_PROMPT not in skip:
            texts.append(_user_prompt_hook(claude, stderr))
    return ap.inject_output(texts) or EMPTY


def _pre_issue_reason(claude: dict[str, object], stderr: IO[str]) -> str | None:
    from aelfrice.pre_issue_create_hook import run_guard  # noqa: PLC0415

    buf = io.StringIO()
    code = run_guard(claude, stderr_out=buf)
    if code != PRE_ISSUE_BLOCK_CODE:
        return None
    reason = buf.getvalue().strip()
    stderr.write(reason + "\n")
    return reason or _PRE_ISSUE_DEFAULT_REASON


def on_pre_tool(
    payload: Mapping[str, object], skip: frozenset[str], stderr: IO[str],
) -> dict[str, object] | None:
    # Only `run_command` maps to a Claude tool; any other tool, such as
    # `invoke_subagent`, passes with nothing printed (see TOOL_ALIASES).
    claude = ap.to_claude_tool(payload)
    if claude is None:
        return None
    if ROLE_PRE_ISSUE not in skip:
        reason = _pre_issue_reason(claude, stderr)
        if reason is not None:
            return ap.pre_tool_output(deny_reason=reason)
    cid = ap.conversation_id(payload)
    if ROLE_SEARCH_BASH not in skip and cid is not None:
        from aelfrice.hook_search_tool import main as search_main  # noqa: PLC0415

        context = ap.hook_output_context(_call(search_main, claude, stderr))
        agy_state.append_pending(cid, context)
    return None


def on_post_tool(
    payload: Mapping[str, object], skip: frozenset[str], stderr: IO[str],
) -> dict[str, object]:
    if ROLE_COMMIT in skip:
        return EMPTY
    call = ap.tool_call(payload)
    if call is None or call[0] != ap.SHELL_TOOL:
        return EMPTY
    claude = ap.to_claude_tool(payload, tool_output=ap.read_tool_output(payload))
    if claude is None:
        return EMPTY
    from aelfrice.hook_commit_ingest import main as commit_main  # noqa: PLC0415

    commit_main(stdin=io.StringIO(json.dumps(claude)), stderr=stderr, argv=[])
    return EMPTY


def on_stop(
    payload: Mapping[str, object], skip: frozenset[str], stderr: IO[str],
) -> dict[str, object]:
    transcript = payload.get("transcriptPath")
    text = ap.last_assistant_text(transcript if isinstance(transcript, str) else None)
    claude = ap.to_claude_stop(payload, text)
    # No reply in reach (a tool-only step, a missing transcript): an empty
    # assistant row would carry nothing for the turn log.
    if ROLE_TRANSCRIPT not in skip and text:
        _transcript_hook(claude, stderr)
    if ROLE_STOP in skip:
        return STOP_ALLOW
    from aelfrice.hook import stop  # noqa: PLC0415

    context = ap.hook_output_context(_call(stop, claude, stderr))
    return ap.stop_output(context, payload) or STOP_ALLOW


_Handler = Callable[
    [Mapping[str, object], frozenset[str], IO[str]], "dict[str, object] | None"
]

HANDLERS: Final[dict[str, _Handler]] = {
    ap.EVENT_SESSION_START: on_session_start,
    ap.EVENT_PRE_INVOCATION: on_pre_invocation,
    ap.EVENT_PRE_TOOL: on_pre_tool,
    ap.EVENT_POST_TOOL: on_post_tool,
    ap.EVENT_STOP: on_stop,
}


def _enter_project(payload: Mapping[str, object]) -> dict[str, object] | None:
    """chdir to the session's project; the hook starts in agy's config dir.

    Tries `cwd`, then each workspace path, and returns the payload with
    `cwd` set to the folder it entered. None when no candidate is a
    folder: the store found from agy's config dir would be the wrong one.
    """
    for candidate in ap.project_dirs(payload):
        if os.path.isdir(candidate):
            os.chdir(candidate)
            return {**payload, "cwd": candidate}
    return None


def parse_payload(raw: str) -> dict[str, object]:
    """The payload object; {} for empty input or a JSON value of another type.

    Raises on JSON that doesn't parse, `RecursionError` for nesting too
    deep included.
    """
    obj: object = json.loads(raw) if raw.strip() else {}
    return cast(dict[str, object], obj) if isinstance(obj, dict) else {}


def dispatch(
    event: str | None, payload: Mapping[str, object], skip: frozenset[str], stderr: IO[str],
) -> dict[str, object] | None:
    """The output object, or None, for one parsed hook fire. May raise."""
    handler = HANDLERS.get(event) if event is not None else None
    entered = _enter_project(payload) if handler is not None else None
    if handler is None or entered is None:
        if handler is not None:
            stderr.write("aelf-agy-hook: no project folder in the payload exists; skipped\n")
        return _fallback_output(event)
    return handler(entered, skip, stderr)


def _fallback_output(event: str | None) -> dict[str, object] | None:
    """The pass output for `event`; nothing when it is PreToolUse or unknown.

    An unknown event may be a PreToolUse, where ``{}`` denies the tool.
    """
    if event is None or event == ap.EVENT_PRE_TOOL:
        return None
    return STOP_ALLOW if event == ap.EVENT_STOP else EMPTY


def read_payload(stdin: IO[str], stderr: IO[str]) -> str | None:
    """The payload as text, or None when it is past the cap or not UTF-8.

    Reads at most `MAX_PAYLOAD_BYTES` + 1 before decoding anything. Past
    the cap, the rest is read in chunks and dropped, so the writer isn't
    left with a broken pipe. A stream without `.buffer` (`io.StringIO` in
    tests) is read the same way in characters.
    """
    buffer: object = getattr(stdin, "buffer", None)
    source = cast(IO[bytes], buffer) if buffer is not None else stdin
    head = source.read(MAX_PAYLOAD_BYTES + 1)
    if len(head) > MAX_PAYLOAD_BYTES:
        while source.read(_DRAIN_CHUNK_BYTES):
            pass
        stderr.write(f"aelf-agy-hook: payload over {MAX_PAYLOAD_BYTES} bytes; skipped\n")
        return None
    if isinstance(head, str):
        return head
    try:
        return head.decode("utf-8")
    except UnicodeDecodeError:
        stderr.write("aelf-agy-hook: payload is not UTF-8; skipped\n")
        return None


def main(
    *,
    stdin: IO[str] | None = None,
    stdout: IO[str] | None = None,
    stderr: IO[str] | None = None,
    argv: list[str] | None = None,
) -> int:
    """Hook entry point. Always returns 0."""
    sin = stdin if stdin is not None else sys.stdin
    sout = stdout if stdout is not None else sys.stdout
    serr = stderr if stderr is not None else sys.stderr
    skip = parse_skip(sys.argv[1:] if argv is None else argv)
    # Set once the payload parses; the error path reads it and never
    # parses again, since the parse may be what raised.
    event: str | None = None
    output: dict[str, object] | None = None
    try:
        text = read_payload(sin, serr)
        if text is not None:
            payload = parse_payload(text)
            event = ap.event_name(payload)
            # A stray print() in a wrapped hook must not corrupt the one JSON
            # object agy parses, so process stdout points at stderr meanwhile.
            with contextlib.redirect_stdout(serr):
                output = dispatch(event, payload, skip, serr)
    except Exception:  # never block agy: report and fall back to the pass output
        traceback.print_exc(file=serr)
        output = _fallback_output(event)
    if output is not None:
        sout.write(json.dumps(output))
    sout.flush()
    return 0


def console_main() -> int:
    """`aelf-agy-hook` console script."""
    from aelfrice.stream_encoding import ensure_utf8_streams  # noqa: PLC0415

    ensure_utf8_streams()
    return main()


if __name__ == "__main__":
    sys.exit(console_main())
