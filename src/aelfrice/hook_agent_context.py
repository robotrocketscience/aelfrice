"""PreToolUse hook that carries belief-store context into dispatched
subagent prompts (#1068).

Dispatched subagents receive none of the parent
session's injection lanes — no SessionStart baseline, no per-prompt
retrieval, no locked constraints. This hook closes the locked-constraint
gap: on an Agent dispatch it rewrites ``tool_input.prompt`` through the
PreToolUse ``updatedInput`` channel, prepending a tagged block of the L0
locked beliefs (repository and user locks).

Locks only (#1949): the block used to carry keyword hits too, and on real
stores most of them were fragments of the user's own past messages.
In front of a worker's task they read as instructions with no stated
source, and auto mode's reviewer denied a dispatch over them.

Hook contract (probed live on the target harness, 2026-07-03 — see
issue #1068 for the probe record):

- payload: ``tool_name == "Agent"`` (``"Task"`` on older harnesses);
  ``tool_input`` carries ``prompt`` plus dispatch metadata, snake_case.
- Emitting ``{"hookSpecificOutput": {"hookEventName": "PreToolUse",
  "updatedInput": {...}}}`` replaces the tool input before dispatch.
  ``permissionDecision`` is deliberately NOT emitted — the probe
  confirmed ``updatedInput`` applies without it, and emitting
  ``"allow"`` would silently bypass stricter permission modes.
- ``SubagentStart`` is not used for this lane: its payload carries no
  prompt text to rewrite.

Behavior contract:

- All failure modes return exit 0 with **no stdout** — the harness
  proceeds with the original tool input. Dispatch may never feel
  broken (same non-blocking posture as ``hook_search_tool``).
- Idempotent: a prompt already carrying the worker-context open tag
  (nested dispatch, retried tool call) passes through unchanged.
- No rewrite in auto mode (``permission_mode == "auto"``), and none for
  an Agent call a subagent makes (non-empty ``agent_id``), #1949. Auto
  mode reviews the call before PreToolUse runs and can deny a call whose
  input a hook changed after that review; a subagent that reads the
  denial as "I can't start agents" stops its team. Field semantics from
  the host's hooks reference, common input fields
  (https://code.claude.com/docs/en/hooks).
- Deterministic: the L0 lock listing only; no ranking machinery (#605).

Local-only: brain-graph reads never cross the git boundary or any
network boundary.
"""
from __future__ import annotations

import json
import os
import sys
import traceback
from collections.abc import Sequence
from pathlib import Path
from typing import IO, TYPE_CHECKING, Final, cast

if TYPE_CHECKING:
    from aelfrice.models import Belief

from aelfrice import feature_sites
from aelfrice.env_names import ENV_AGENT_CONTEXT as ENV_AGENT_CONTEXT
from aelfrice.hook_payload import (
    format_antigravity_pre_tool_use,
    normalize_hook_payload,
)
from aelfrice.hosts import ANTIGRAVITY_HOST, DEFAULT_HOST, resolve_hook_host
from aelfrice.search_tool_names import ANTIGRAVITY_SUBAGENT_TOOL_NAME
from aelfrice.stream_encoding import ensure_utf8_streams, read_payload_text

AGENT_TOOL_NAMES: Final[tuple[str, ...]] = ("Agent", "Task")
"""Exact tool names treated as a subagent dispatch. "Agent" is the
current harness name; "Task" is the legacy name on older harnesses.
Exact membership (not substring) so TaskCreate/TaskUpdate/etc. never
match even if the settings matcher over-matches."""

WORKER_CONTEXT_OPEN_TAG: Final[str] = "<aelfrice-worker-context>"
WORKER_CONTEXT_CLOSE_TAG: Final[str] = "</aelfrice-worker-context>"

INJECTED_TOKEN_BUDGET: Final[int] = 600
"""The retrieval budget this lane used before #1949 made it locks only.

The hook no longer reads it. `benchmarks/injection_budget_bytes.py` and
`scripts/budget_discriminability_census.py` still model the pre-#1949
lane with it and with `INJECTED_L1_LIMIT`."""

INJECTED_L1_LIMIT: Final[int] = 10
"""L1 result cap of the pre-#1949 lane; see `INJECTED_TOKEN_BUDGET`."""

# `ENV_AGENT_CONTEXT`, the kill switch, lives in `env_names` (bound above).

_DISABLED_VALUES: Final[frozenset[str]] = frozenset({"0", "false", "no", "off"})


AUTO_PERMISSION_MODE: Final[str] = "auto"
"""`permission_mode` value of auto mode, per the hooks reference."""


def _is_disabled() -> bool:
    return os.environ.get(ENV_AGENT_CONTEXT, "").strip().lower() in _DISABLED_VALUES


def _skips_payload(payload: dict[str, object]) -> bool:
    """True in auto mode or when a subagent made the call (#1949).

    `agent_id` alone marks a subagent: `agent_type` is also set at top
    level when the session runs with `--agent`.
    """
    if payload.get("permission_mode") == AUTO_PERMISSION_MODE:
        return True
    agent_id = payload.get("agent_id")
    return isinstance(agent_id, str) and bool(agent_id)


def _read_payload(
    stdin: IO[str],
    stderr: IO[str] | None = None,
    *,
    host: str = DEFAULT_HOST,
) -> dict[str, object] | None:
    raw = read_payload_text(stdin, stderr)
    if raw is None or not raw.strip():
        return None
    try:
        parsed = json.loads(raw)  # pyright: ignore[reportAny]
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    return normalize_hook_payload(cast(dict[str, object], parsed), host=host)


def _extract_dispatch(
    payload: dict[str, object],
    *,
    host: str = DEFAULT_HOST,
) -> tuple[dict[str, object], str] | None:
    """Return ``(tool_input, prompt)`` for a subagent dispatch, else None.

    None means "not our tool call / nothing to inject into" — the caller
    passes through silently.
    """
    allowed = (
        (ANTIGRAVITY_SUBAGENT_TOOL_NAME,)
        if host == ANTIGRAVITY_HOST
        else AGENT_TOOL_NAMES
    )
    if payload.get("tool_name") not in allowed:
        return None
    tool_input = payload.get("tool_input")
    if not isinstance(tool_input, dict):
        return None
    ti = cast(dict[str, object], tool_input)
    prompt = ti.get("prompt")
    if (
        (not isinstance(prompt, str) or not prompt.strip())
        and host == ANTIGRAVITY_HOST
    ):
        prompt = ti.get("Prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return None
    return ti, prompt


def _build_block(hits: list[object]) -> str:
    """Render hits as the tagged worker-context block.

    Reuses the UserPromptSubmit formatters (`_split_belief_lines` /
    `_manifest_block_lines` and the trust-tier framing header) so the
    worker sees the same belief shape — including #1016-B reference-lock
    manifest bounding and #1037 envelope escaping — as a parent session.
    """
    from aelfrice.hook import (  # noqa: PLC0415
        _framing_header_for,
        _manifest_block_lines,
        _split_belief_lines,
    )
    belief_lines, manifest_lines = _split_belief_lines(hits)  # type: ignore[arg-type]
    lines: list[str] = [
        WORKER_CONTEXT_OPEN_TAG,
        _framing_header_for(hits),  # type: ignore[arg-type]
    ]
    lines.extend(belief_lines)
    lines.extend(_manifest_block_lines(manifest_lines))
    lines.append(WORKER_CONTEXT_CLOSE_TAG)
    return "\n".join(lines)


def agent_context_belief_cost(b: Belief) -> int:
    """Pack cost of one belief in the worker-context line shape (#1547).

    ``_build_block`` renders each belief through ``hook._split_belief_lines``
    (``<belief ...>`` lines capped at ``BELIEF_CONTENT_CHAR_CAP`` and
    ``lock_manifest_line`` entries for reference-tier locks), which is the
    same line currency ``hook._ups_belief_line_cost`` prices. Exposed for
    callers and tests passing ``belief_cost_fn`` for this renderer;
    ``_do_inject`` itself became locks-only in #1949 via ``l0_lock_set``.
    """
    from aelfrice.hook import _ups_belief_line_cost  # noqa: PLC0415  # pyright: ignore[reportPrivateUsage]

    return _ups_belief_line_cost(b)


def _emit(
    stdout: IO[str],
    tool_input: dict[str, object],
    new_prompt: str,
    *,
    host: str = DEFAULT_HOST,
) -> None:
    """Write the host-specific prompt rewrite payload.

    On the default host, emits ``updatedInput`` without
    ``permissionDecision`` so this hook never alters the user's
    permission flow. On Antigravity, emits
    ``{"decision": "allow", "overwrite": {"Prompt": ...}}``.
    """
    if host == ANTIGRAVITY_HOST:
        ag_out = format_antigravity_pre_tool_use(
            "allow", overwrite={"Prompt": new_prompt},
        )
        stdout.write(json.dumps(ag_out) + "\n")
        return
    updated: dict[str, object] = dict(tool_input)
    updated["prompt"] = new_prompt
    payload = {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "updatedInput": updated,
        }
    }
    stdout.write(json.dumps(payload))


def _do_inject(
    payload: dict[str, object],
    stdout: IO[str],
    stderr: IO[str] | None = None,
    *,
    host: str = DEFAULT_HOST,
) -> bool:
    """Core hook body. Returns True when an output payload was written.

    Lazy imports keep the cold-start path light: store import cost is
    paid only on an actual subagent dispatch with a resolvable store.
    """
    if _is_disabled() or _skips_payload(payload):
        return False
    feature_sites.ran("H10")
    dispatch = _extract_dispatch(payload, host=host)
    if dispatch is None:
        return False
    tool_input, prompt = dispatch
    if WORKER_CONTEXT_OPEN_TAG in prompt:
        # Already injected (nested dispatch or retried call) — never
        # stack a second block.
        return False

    session_obj = payload.get("session_id")
    session_id = session_obj if isinstance(session_obj, str) else None

    # Guard against stale installs missing a runtime dep (issue #236).
    try:
        from aelfrice.db_paths import db_path  # noqa: PLC0415
        from aelfrice.store import MemoryStore  # noqa: PLC0415
    except ImportError as _ie:
        missing = getattr(_ie, "name", None) or str(_ie)
        import sys as _sys  # noqa: PLC0415
        print(
            f"aelf-agent-context-hook: install incomplete (missing "
            f"{missing}); skipping",
            file=_sys.stderr,
        )
        return False

    p = db_path()
    if str(p) != ":memory:" and not p.exists():
        # No store: passthrough. Unlike the search-tool lane there is no
        # value in a "no beliefs" sentinel — the worker cannot skip its
        # dispatch, so an empty block would be pure noise.
        return False

    cwd_obj = payload.get("cwd")
    payload_cwd = Path(cwd_obj) if isinstance(cwd_obj, str) and cwd_obj else None
    store = MemoryStore(str(p))
    feature_sites.join_store()
    try:
        # #1949: locks only. #1681: read the user locks with this hook's
        # stderr, so an unreadable user store warns there.
        from aelfrice.user_locks import (  # noqa: PLC0415
            l0_lock_set,
            read_user_locks,
        )

        hits = l0_lock_set(
            store,
            user_locks=read_user_locks(
                store.db_path, stderr=stderr, project_dir=payload_cwd,
            ),
        )
        from aelfrice.lock_triggers import (  # noqa: PLC0415
            LockTrigger,
            dedup_rules_once,
            lock_fires_on_action,
            lock_fires_on_prompt,
        )

        hits = [
            b
            for b in hits
            if LockTrigger.from_json(getattr(b, "lock_trigger", None)) is None
            or lock_fires_on_action(b.lock_trigger, payload)
            or lock_fires_on_prompt(b.lock_trigger, prompt)
        ]
        hits = dedup_rules_once(hits)
        # Same filters as the UserPromptSubmit lane applies: the
        # worker inherits the parent session's project-context scoping
        # (#858) and session scope-outs (#856). Intra-package private
        # reuse, same precedent as hook_search_tool -> lock_manifest.lock_topic.
        from aelfrice.hook import (  # noqa: PLC0415
            _filter_by_project_context,
            _filter_session_exclusions,
        )
        hits = _filter_by_project_context(hits)
        hits = _filter_session_exclusions(hits, session_id)
        if not hits:
            return False
        # Close the feedback loop for this lane like the UPS lane does:
        # exposure-valence audit rows, best-effort.
        from aelfrice.hook_search import record_retrieval  # noqa: PLC0415
        record_retrieval(store, hits, stderr=stderr)
    finally:
        store.close()

    block = _build_block(list(hits))
    _emit(stdout, tool_input, f"{block}\n\n{prompt}", host=host)
    feature_sites.delivered("H10")
    return True


def main(
    argv: Sequence[str] | None = None,
    *,
    stdin: IO[str] | None = None,
    stdout: IO[str] | None = None,
    stderr: IO[str] | None = None,
    host: str | None = None,
) -> int:
    """Hook entry point. Always returns 0 (non-blocking contract)."""
    resolved_host = resolve_hook_host(argv, stdin=stdin, host=host)
    sin = stdin if stdin is not None else sys.stdin
    sout = stdout if stdout is not None else sys.stdout
    serr = stderr if stderr is not None else sys.stderr
    ensure_utf8_streams((sout, serr))
    wrote = False
    from aelfrice.config_discovery import hook_workspace  # noqa: PLC0415

    workspace_token = None
    try:
        payload = _read_payload(sin, serr, host=resolved_host)
        if payload is None:
            return 0
        if stdin is None:
            # Stage 0: the console script's run, not an in-process call.
            feature_sites.begin_payload_hook("K06", payload)
        cwd = payload.get("cwd")
        if resolved_host == ANTIGRAVITY_HOST and isinstance(cwd, str) and cwd:
            workspace_token = hook_workspace.set(Path(cwd))
        wrote = _do_inject(payload, sout, stderr=serr, host=resolved_host)
    except Exception:  # non-blocking: surface but never raise
        traceback.print_exc(file=serr)
    finally:
        if resolved_host == ANTIGRAVITY_HOST and not wrote:
            sout.write(
                json.dumps(format_antigravity_pre_tool_use("allow")) + "\n"
            )
        feature_sites.finish()
        if workspace_token is not None:
            hook_workspace.reset(workspace_token)
    return 0


if __name__ == "__main__":
    sys.exit(main())
