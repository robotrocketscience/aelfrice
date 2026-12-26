"""Lock triggers: prompt-word and next-action gating + rule dedup (#2043, IB-29).

A lock can carry an optional activation trigger:

- ``word:<phrase>`` (or ``words:<phrase>``): fires on user prompts that
  contain the literal phrase on word boundaries (case-insensitive, internal
  whitespace relaxed to ``\\s+``), matching ``category._compile_keywords``.
- ``action:<pattern>`` or ``next-action``: fires on ``PreToolUse`` actions
  whose tool name, command string, or file path matches ``<pattern>``
  (or any tool action when ``<pattern>`` is ``next`` / ``*`` /
  ``next-action``).
- Both can be combined on a single lock.

When ``lock_trigger`` is ``None`` (or empty), the lock is unconditional and
injected everywhere L0 locks go. When ``lock_trigger`` is set, the lock is
trigger-gated: it stays out of unconditional prompt/baseline injection and
fires only where its trigger matches.

Stdlib-only, and it imports nothing from ``aelfrice``, so the CLI,
``models``, ``store``, ``retrieval``, and all hooks can reach it without
an import cycle or added cold-start weight.
"""
from __future__ import annotations

import contextlib
import contextvars
import fnmatch
import json
import re
from collections.abc import Generator, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypeVar, cast

__all__ = [
    "LockTrigger",
    "LockTriggerError",
    "action_matches",
    "current_prompt_override",
    "dedup_rules_once",
    "format_trigger",
    "lock_fires_on_action",
    "lock_fires_on_prompt",
    "merge_triggers",
    "parse_trigger_spec",
    "parse_trigger_specs",
    "prompt_matches",
    "prompt_override_scope",
]

_GLOB_CHARS: Final[frozenset[str]] = frozenset({"*", "?", "["})
_ANY_ACTION_TOKENS: Final[frozenset[str]] = frozenset({"*", "next", "next-action"})
_NEXT_ACTION_CANONICAL: Final[str] = "next"

# Cross-host tool equivalence groups so `action:Bash` also matches Antigravity
# `run_command` and Codex `shell`, `action:Edit` matches `edit_file` /
# `replace_file_content` / `apply_patch`, `action:Write` matches `write_file` /
# `write_to_file`, etc. Each tool name maps to its canonical group of
# lowercase aliases.
_CROSS_HOST_TOOL_GROUPS: Final[tuple[frozenset[str], ...]] = (
    frozenset({"bash", "shell", "run_command"}),
    frozenset({
        "edit",
        "multiedit",
        "notebookedit",
        "edit_file",
        "replace_file_content",
        "multi_replace_file_content",
        "apply_patch",
    }),
    frozenset({"write", "write_file", "write_to_file", "apply_patch"}),
    frozenset({"read", "read_file", "view_file"}),
    frozenset({"grep", "grep_search"}),
    frozenset({"glob", "find_by_name"}),
    frozenset({"websearch", "search_web"}),
    frozenset({"agent", "task", "invoke_subagent", "spawn_agent"}),
)


def _build_tool_alias_map() -> dict[str, frozenset[str]]:
    merged: dict[str, set[str]] = {}
    for group in _CROSS_HOST_TOOL_GROUPS:
        for alias in group:
            merged.setdefault(alias, set()).update(group)
    return {alias: frozenset(names) for alias, names in merged.items()}


_TOOL_ALIASES_LOWER: Final[dict[str, frozenset[str]]] = _build_tool_alias_map()

_PROMPT_OVERRIDE: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "aelfrice_lock_trigger_prompt_override",
    default=None,
)


class LockTriggerError(ValueError):
    """A ``--trigger`` or ``--propose-trigger`` spec cannot be parsed."""


@dataclass(frozen=True)
class LockTrigger:
    """Activation trigger stored on a locked belief (``beliefs.lock_trigger``)."""

    keywords: tuple[str, ...] = ()
    actions: tuple[str, ...] = ()

    def is_empty(self) -> bool:
        """True when neither prompt words nor action patterns are set."""
        return not (self.keywords or self.actions)

    def to_json(self) -> str | None:
        """Canonical JSON for ``beliefs.lock_trigger``, or ``None`` if empty."""
        if self.is_empty():
            return None
        return json.dumps(
            {
                "actions": list(self.actions),
                "keywords": list(self.keywords),
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )

    @classmethod
    def from_json(cls, raw: str | None) -> "LockTrigger | None":
        """Parse a ``lock_trigger`` JSON blob.

        Tolerant: malformed or empty values return ``None`` rather than
        raising, so a hand-edited or forward-version store never breaks a hook.
        """
        if not raw:
            return None
        try:
            parsed: object = json.loads(raw)
        except (ValueError, TypeError):
            return None
        if not isinstance(parsed, dict):
            return None
        obj = cast("dict[str, object]", parsed)
        keywords = _dedup_strings(_str_tuple(obj.get("keywords")))
        actions = _dedup_strings(_str_tuple(obj.get("actions")))
        if not keywords and not actions:
            return None
        return cls(keywords=keywords, actions=actions)

    def format_human(self) -> str:
        """Human-readable representation (e.g. ``word:deploy, action:Bash``)."""
        parts: list[str] = [f"word:{kw}" for kw in self.keywords]
        for act in self.actions:
            if act.lower() in _ANY_ACTION_TOKENS:
                parts.append("action:next")
            else:
                parts.append(f"action:{act}")
        return ", ".join(parts)


def _str_tuple(value: object) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    items = cast("list[object]", value)
    out: list[str] = []
    for item in items:
        if isinstance(item, str) and item.strip():
            out.append(item.strip())
    return tuple(out)


def _dedup_strings(values: Iterable[str]) -> tuple[str, ...]:
    """Deduplicate strings case-insensitively while preserving order."""
    seen: set[str] = set()
    out: list[str] = []
    for raw in values:
        cleaned = raw.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(cleaned)
    return tuple(out)


def parse_trigger_spec(spec: str) -> LockTrigger:
    """Parse one ``--trigger`` / ``--propose-trigger`` argument.

    Accepted forms:
      - ``word:<phrase>`` or ``words:<phrase>``
      - ``action:<pattern>``
      - ``next-action`` (shorthand for ``action:next``, matching any action)
    """
    raw = (spec or "").strip()
    if not raw:
        raise LockTriggerError(
            "empty trigger; expected 'word:<phrase>', 'action:<pattern>', "
            "or 'next-action'"
        )
    if raw.lower() == "next-action":
        return LockTrigger(actions=(_NEXT_ACTION_CANONICAL,))
    kind, sep, value = raw.partition(":")
    if not sep:
        raise LockTriggerError(
            f"invalid trigger {spec!r}; expected 'word:<phrase>', "
            "'action:<pattern>', or 'next-action'"
        )
    lane = kind.strip().lower()
    arg = value.strip()
    if lane in {"word", "words"}:
        if not arg:
            raise LockTriggerError(
                f"invalid trigger {spec!r}; word trigger requires a phrase"
            )
        return LockTrigger(keywords=(arg,))
    if lane == "action":
        if not arg:
            raise LockTriggerError(
                f"invalid trigger {spec!r}; action trigger requires a pattern"
            )
        if arg.lower() in _ANY_ACTION_TOKENS:
            arg = _NEXT_ACTION_CANONICAL
        return LockTrigger(actions=(arg,))
    raise LockTriggerError(
        f"unknown trigger kind {kind!r} in {spec!r}; expected 'word', "
        "'action', or 'next-action'"
    )


def merge_triggers(
    base: LockTrigger | None, addition: LockTrigger,
) -> LockTrigger:
    """Merge two triggers, deduplicating phrases and patterns."""
    kw = list(base.keywords) if base is not None else []
    act = list(base.actions) if base is not None else []
    kw.extend(addition.keywords)
    act.extend(addition.actions)
    return LockTrigger(
        keywords=_dedup_strings(kw),
        actions=_dedup_strings(act),
    )


def parse_trigger_specs(specs: Sequence[str]) -> LockTrigger:
    """Parse and merge one or more ``--trigger`` arguments."""
    if not specs:
        raise LockTriggerError("at least one trigger must be specified")
    merged: LockTrigger | None = None
    for spec in specs:
        parsed = parse_trigger_spec(spec)
        merged = merge_triggers(merged, parsed)
    if merged is None or merged.is_empty():
        raise LockTriggerError("trigger cannot be empty")
    return merged


def format_trigger(raw_or_trigger: str | LockTrigger | None) -> str:
    """Format a trigger JSON string or ``LockTrigger`` for display."""
    if raw_or_trigger is None:
        return ""
    if isinstance(raw_or_trigger, LockTrigger):
        return raw_or_trigger.format_human()
    parsed = LockTrigger.from_json(raw_or_trigger)
    return parsed.format_human() if parsed is not None else ""


def _compile_keywords(keywords: tuple[str, ...]) -> re.Pattern[str] | None:
    """Compile case-insensitive boundary alternation for literal phrases.

    Uses ``(?<!\\w)`` / ``(?!\\w)`` instead of ``\\b`` so phrases that start
    or end with punctuation (e.g. ``--force``, ``.env``, ``rm -rf /``) match
    while still rejecting word-internal substrings.
    """
    parts: list[str] = []
    for kw in keywords:
        token = kw.strip()
        if not token:
            continue
        escaped = re.escape(token)
        escaped = re.sub(r"(?:\\ )+", r"\\s+", escaped)
        parts.append(escaped)
    if not parts:
        return None
    return re.compile(r"(?<!\w)(?:" + "|".join(parts) + r")(?!\w)", re.IGNORECASE)


def prompt_matches(trigger: LockTrigger, prompt: str) -> bool:
    """True when any prompt-word phrase in ``trigger`` appears in ``prompt``."""
    if not prompt or not trigger.keywords:
        return False
    pat = _compile_keywords(trigger.keywords)
    return bool(pat is not None and pat.search(prompt))


def _has_glob(pattern: str) -> bool:
    return any(ch in _GLOB_CHARS for ch in pattern)


def _extract_action_fields(
    payload: Mapping[str, object],
) -> tuple[str, str, list[str]]:
    """Extract ``(tool_name, command, file_paths)`` from a PreToolUse payload.

    Handles both normalized snake_case inputs and raw Antigravity camelCase /
    Codex ``apply_patch`` inputs so callers do not have to pre-normalize.
    """
    tool_obj = payload.get("tool_name")
    if not isinstance(tool_obj, str) or not tool_obj.strip():
        tc = payload.get("toolCall")
        if isinstance(tc, dict):
            tool_obj = cast("dict[str, object]", tc).get("name")
    tool_name = tool_obj.strip() if isinstance(tool_obj, str) else ""
    tool_input = payload.get("tool_input")
    if not isinstance(tool_input, dict):
        tc = payload.get("toolCall")
        if isinstance(tc, dict):
            tc_dict = cast("dict[str, object]", tc)
            tool_input = next(
                (
                    tc_dict[k]
                    for k in ("args", "arguments", "input")
                    if isinstance(tc_dict.get(k), dict)
                ),
                None,
            )
    if not isinstance(tool_input, dict):
        return tool_name, "", []
    ti = cast("dict[str, object]", tool_input)
    command = ""
    for cmd_key in ("command", "CommandLine"):
        cmd_obj = ti.get(cmd_key)
        if isinstance(cmd_obj, str) and cmd_obj.strip():
            command = cmd_obj.strip()
            break
    paths: list[str] = []
    seen_paths: set[str] = set()
    for key in (
        "file_path",
        "path",
        "notebook_path",
        "target_file",
        "TargetFile",
        "Path",
        "AbsolutePath",
        "SearchPath",
        "SearchDirectory",
    ):
        val = ti.get(key)
        if isinstance(val, str):
            stripped = val.strip()
            if stripped and stripped not in seen_paths:
                seen_paths.add(stripped)
                paths.append(stripped)
    if tool_name.lower() == "apply_patch":
        patch_val = ti.get("patch") or ti.get("input")
        if isinstance(patch_val, str):
            for line in patch_val.splitlines():
                if line.startswith("*** ") and "File:" in line:
                    candidate = line.split("File:", 1)[1].strip()
                    if candidate and candidate not in seen_paths:
                        seen_paths.add(candidate)
                        paths.append(candidate)
    return tool_name, command, paths


def _command_matches_action_pattern(
    command: str, cmd_lower: str, pat: str, pat_lower: str,
) -> bool:
    if not command:
        return False
    if _has_glob(pat):
        return fnmatch.fnmatchcase(cmd_lower, pat_lower)
    kw_pat = _compile_keywords((pat,))
    return kw_pat is not None and kw_pat.search(command) is not None


def _paths_match_action_pattern(
    paths: list[str], pat: str, pat_lower: str,
) -> bool:
    check_basename = "/" not in pat and "\\" not in pat
    for p in paths:
        if fnmatch.fnmatchcase(p.lower(), pat_lower):
            return True
        if check_basename and fnmatch.fnmatchcase(Path(p).name.lower(), pat_lower):
            return True
    return False


def _tool_matches_action_pattern(tool_lower: str, pat_lower: str) -> bool:
    """True when ``tool_lower`` or any cross-host alias matches ``pat_lower``."""
    if fnmatch.fnmatchcase(tool_lower, pat_lower):
        return True
    aliases = _TOOL_ALIASES_LOWER.get(tool_lower)
    if aliases is None:
        return False
    return pat_lower in aliases


def action_matches(trigger: LockTrigger, payload: Mapping[str, object]) -> bool:
    """True when a PreToolUse ``payload`` matches any action trigger pattern."""
    if not trigger.actions:
        return False
    tool_name, command, paths = _extract_action_fields(payload)
    if not tool_name:
        return False
    tool_lower = tool_name.lower()
    cmd_lower = command.lower()
    for pat in trigger.actions:
        pat_lower = pat.lower()
        if (
            pat_lower in _ANY_ACTION_TOKENS
            or _tool_matches_action_pattern(tool_lower, pat_lower)
            or _command_matches_action_pattern(command, cmd_lower, pat, pat_lower)
            or _paths_match_action_pattern(paths, pat, pat_lower)
        ):
            return True
    return False


def lock_fires_on_prompt(raw_trigger: str | None, prompt: str) -> bool:
    """Whether a lock with ``raw_trigger`` is active for ``prompt``.

    An unconditional lock (``raw_trigger`` is None/empty) always fires.
    A triggered lock fires only if it carries ``keywords`` that match
    ``prompt``.
    """
    trigger = LockTrigger.from_json(raw_trigger)
    if trigger is None:
        return True
    return prompt_matches(trigger, prompt)


def lock_fires_on_action(
    raw_trigger: str | None, payload: Mapping[str, object],
) -> bool:
    """Whether a lock with ``raw_trigger`` is active for a PreToolUse action.

    An unconditional lock (``raw_trigger`` is None/empty) always fires.
    A triggered lock fires only if it carries ``actions`` that match
    ``payload``.
    """
    trigger = LockTrigger.from_json(raw_trigger)
    if trigger is None:
        return True
    return action_matches(trigger, payload)


def current_prompt_override() -> str | None:
    """Return the raw prompt bound by ``prompt_override_scope``, if any."""
    return _PROMPT_OVERRIDE.get()


@contextlib.contextmanager
def prompt_override_scope(prompt: str | None) -> Generator[None]:
    """Bind the raw user prompt for trigger evaluation during retrieval."""
    token = _PROMPT_OVERRIDE.set(prompt)
    try:
        yield
    finally:
        _PROMPT_OVERRIDE.reset(token)


_BeliefT = TypeVar("_BeliefT")


def dedup_rules_once(beliefs: Iterable[_BeliefT]) -> list[_BeliefT]:
    """Keep each locked rule id at most once, and each triggered rule text once.

    Preserves input order (first occurrence wins). Untriggered beliefs with
    distinct ids keep their existing lock/collapse contracts
    (``collapse_duplicate_hashes`` and ``#379``); a triggered lock or a
    duplicate locked id never prints the same rule twice in one output.
    """
    seen_locked_ids: set[str] = set()
    seen_locked_content: set[str] = set()
    out: list[_BeliefT] = []
    for item in beliefs:
        lock_level: object = getattr(item, "lock_level", None)
        if lock_level == "user":
            bid: object = getattr(item, "id", None)
            if isinstance(bid, str) and bid:
                if bid in seen_locked_ids:
                    continue
                seen_locked_ids.add(bid)
            content: object = getattr(item, "content", None)
            raw_trigger: object = getattr(item, "lock_trigger", None)
            is_triggered = isinstance(raw_trigger, str) and bool(raw_trigger.strip())
            if isinstance(content, str):
                if is_triggered and content in seen_locked_content:
                    continue
                seen_locked_content.add(content)
        out.append(item)
    return out
