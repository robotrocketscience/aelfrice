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
    "suggest_lock_trigger",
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


# ---------------------------------------------------------------------------
# Deterministic lock-trigger suggestion (#2043, Feature 40)
# ---------------------------------------------------------------------------

_SUGGEST_MAX_ACTIONS: Final[int] = 3
_SUGGEST_MAX_KEYWORDS: Final[int] = 2
_SUGGEST_MAX_FILENAME_LEN: Final[int] = 80

# Rules that explicitly govern every reply/response/turn are global instructions
# and must stay unconditional rather than getting a narrow file/keyword trigger.
_UNIVERSAL_SCOPE_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:every|all|any)\s+(?:[A-Za-z]+\s+){0,2}"
    r"(?:repl(?:y|ies)|response(?:s)?|message(?:s)?|turn(?:s)?|"
    r"prompt(?:s)?|conversation(?:s)?|output(?:s)?)\b",
    re.IGNORECASE,
)

_FILE_REF_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9_/:.-])"
    r"((?:\*\.[A-Za-z0-9]{1,8})"
    r"|(?:[A-Za-z0-9_.-]{1,64}/){0,8}[A-Za-z0-9_.-]{1,80}\."
    r"(?:py|ts|tsx|js|jsx|sql|toml|json|yaml|yml|md|sh|rs|go|env|lock|cfg|ini|conf|proto|tf|txt|csv)"
    r"|\.(?:env|gitignore|aelfrice\.toml|pre-commit-config\.yaml))"
    r"(?![A-Za-z0-9_.-])",
    re.IGNORECASE,
)

# Command action patterns intentionally omit a trailing `*` so `action_matches`
# evaluates them with word-boundary search anywhere in the command line
# (matching both `pytest` and `uv run pytest`, `git push` and `cd repo && git push`).
_COMMAND_PATTERNS: Final[tuple[tuple[re.Pattern[str], str], ...]] = (
    (re.compile(r"(?<!\w)git\s+(?:-[A-Za-z](?:\s+\S{1,64})?\s+){0,2}push(?!\w)", re.IGNORECASE), "git push"),
    (re.compile(r"(?<!\w)git\s+(?:-[A-Za-z](?:\s+\S{1,64})?\s+){0,2}commit(?!\w)", re.IGNORECASE), "git commit"),
    (re.compile(r"(?<!\w)git\s+(?:-[A-Za-z](?:\s+\S{1,64})?\s+){0,2}rebase(?!\w)", re.IGNORECASE), "git rebase"),
    (re.compile(r"(?<!\w)git\s+(?:-[A-Za-z](?:\s+\S{1,64})?\s+){0,2}reset(?!\w)", re.IGNORECASE), "git reset"),
    (re.compile(r"(?<!\w)git\s+(?:-[A-Za-z](?:\s+\S{1,64})?\s+){0,2}merge(?!\w)", re.IGNORECASE), "git merge"),
    (re.compile(r"(?<!\w)git\s+(?:-[A-Za-z](?:\s+\S{1,64})?\s+){0,2}tag(?!\w)", re.IGNORECASE), "git tag"),
    (re.compile(r"(?<!\w)git\s+(?:-[A-Za-z](?:\s+\S{1,64})?\s+){0,2}clean(?!\w)", re.IGNORECASE), "git clean"),
    (re.compile(r"(?<!\w)pip3\s+install(?!\w)", re.IGNORECASE), "pip3 install"),
    (re.compile(r"(?<!\w)pip\s+install(?!\w)", re.IGNORECASE), "pip install"),
    (re.compile(r"(?<!\w)uv\s+tool\s+install(?!\w)", re.IGNORECASE), "uv tool install"),
    (re.compile(r"(?<!\w)npm\s+install(?!\w)", re.IGNORECASE), "npm install"),
    (re.compile(r"(?<!\w)pnpm\s+install(?!\w)", re.IGNORECASE), "pnpm install"),
    (re.compile(r"(?<!\w)yarn\s+install(?!\w)", re.IGNORECASE), "yarn install"),
    (re.compile(r"(?<!\w)rm\s+-[a-z]{0,4}r[a-z]{0,4}f(?!\w)", re.IGNORECASE), "rm -rf"),
    (re.compile(r"(?<!\w)rm\s+-[a-z]{0,4}f[a-z]{0,4}r(?!\w)", re.IGNORECASE), "rm -fr"),
    (re.compile(r"(?<!\w)gh\s+pr(?!\w)", re.IGNORECASE), "gh pr"),
    (re.compile(r"(?<!\w)gh\s+issue(?!\w)", re.IGNORECASE), "gh issue"),
    (re.compile(r"(?<!\w)docker(?!\w)", re.IGNORECASE), "docker"),
    (re.compile(r"(?<!\w)kubectl(?!\w)", re.IGNORECASE), "kubectl"),
    (re.compile(r"(?<!\w)terraform(?!\w)", re.IGNORECASE), "terraform"),
    (re.compile(r"(?<!\w)pytest(?!\w)", re.IGNORECASE), "pytest"),
    (re.compile(r"(?<!\w)pyright(?!\w)", re.IGNORECASE), "pyright"),
    (re.compile(r"(?<!\w)alembic(?!\w)", re.IGNORECASE), "alembic"),
)

_IMPLICIT_GIT_PUSH_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:force[\s-]?push|push(?:ing)?(?:\s+\S{1,40}){0,3}\s+(?:to\s+)?"
    r"(?:main|master|origin|github|gitlab|gitea|remote|branches?|tags?))\b",
    re.IGNORECASE,
)
_IMPLICIT_GIT_COMMIT_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:sign(?:ed)?\s+commits?|co-?author(?:ship)?|amend\s+commits?|squash\s+(?:the\s+)?(?:whole\s+)?pr|atomic\s+commits?)\b",
    re.IGNORECASE,
)

_DOMAIN_KEYWORD_PATTERNS: Final[tuple[tuple[re.Pattern[str], str], ...]] = (
    (re.compile(r"\bdeployments?\b|\bdeploy(?:ing|s)?\b", re.IGNORECASE), "deploy"),
    (re.compile(r"\brelease(?:s|d|ing)?\b", re.IGNORECASE), "release"),
    (re.compile(r"\bpublish(?:ing|ed)?\b", re.IGNORECASE), "publish"),
    (re.compile(r"\bmigration(?:s)?\b", re.IGNORECASE), "migration"),
    (re.compile(r"\bschema(?:s)?\b", re.IGNORECASE), "schema"),
    (re.compile(r"\bbilling\b", re.IGNORECASE), "billing"),
    (re.compile(r"\bproduction\b", re.IGNORECASE), "production"),
    (re.compile(r"\bstaging\b", re.IGNORECASE), "staging"),
    (re.compile(r"\bchangelog\b", re.IGNORECASE), "changelog"),
    (re.compile(r"\bterraform\b", re.IGNORECASE), "terraform"),
    (re.compile(r"\bkubernetes\b", re.IGNORECASE), "kubernetes"),
    (re.compile(r"\bk8s\b", re.IGNORECASE), "k8s"),
    (re.compile(r"\bdocker\b", re.IGNORECASE), "docker"),
    (re.compile(r"\bcredentials\b", re.IGNORECASE), "credentials"),
    (
        re.compile(
            r"\bcredential\s+(?:files?|stores?|helpers?|managers?|leaks?|rotations?)\b",
            re.IGNORECASE,
        ),
        "credential",
    ),
    (re.compile(r"\bsecret(?:s)?\b", re.IGNORECASE), "secrets"),
    (re.compile(r"\bbackup(?:s)?\b", re.IGNORECASE), "backup"),
    (re.compile(r"\brestore\b", re.IGNORECASE), "restore"),
    (re.compile(r"\bonboard(?:ing)?\b", re.IGNORECASE), "onboard"),
    (re.compile(r"\bbenchmark(?:s|ing)?\b", re.IGNORECASE), "benchmark"),
    (re.compile(r"\bupgrade(?:s|ing)?\b", re.IGNORECASE), "upgrade"),
    (re.compile(r"\buninstall(?:ing)?\b", re.IGNORECASE), "uninstall"),
)

_SENTENCE_SPLIT_RE: Final[re.Pattern[str]] = re.compile(
    r"""[?!;\n]+|\.(?:['")\]]*)(?:\s+|$)"""
)

# Imperative / normative cues indicating a sentence states an actionable rule
# rather than a factual finding, status note, or historical record.
_IMPERATIVE_VERBS: Final[str] = (
    r"never|always|do\s+not|don't|avoid|stop|keep|use|run|check|verify|"
    r"ensure|confirm|require|rotate|bump|update|edit|modify|delete|remove|drop|"
    r"create|add|commit|push|merge|rebase|squash|tag|release|publish|deploy|"
    r"backup|back\s+up|restore|migrate|format|lint|test|pin|lock|freeze|prefer|"
    r"treat|include|exclude|skip|limit|cap|guard|scrub|redact|encrypt|sign|"
    r"take|get|ask|obtain"
)
_NON_IMPERATIVE_FOLLOW_RE: Final[str] = (
    r"(?!\s+(?:was|were|is|are|has|had|ended|failed|succeeded|started|"
    r"completed|began|occurred|happened)\b)"
)
_DIRECTIVE_CUE_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?:^\s*(?:(?:{_IMPERATIVE_VERBS})\b{_NON_IMPERATIVE_FOLLOW_RE}|no\s+[A-Za-z])"
    rf"|,\s*(?:first\s+)?(?:{_IMPERATIVE_VERBS})\b{_NON_IMPERATIVE_FOLLOW_RE}"
    r"|\b(?:never|always|must|should|shall|do\s+not|don't|cannot|can't|"
    r"avoid|prefers?|requires?|(?:is|are)\s+required|mandatory|forbidden|prohibited|"
    r"only\s+(?:when|if|after|before|via|through|use))\b)",
    re.IGNORECASE,
)

# Citation contexts where a filename points to reference docs or sources rather
# than identifying a file to gate edits/actions on.
_SOURCES_LIST_SENTENCE_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*sources?\s*:", re.IGNORECASE,
)
_FILE_CITATION_PREFIX_RE: Final[re.Pattern[str]] = re.compile(
    r"""(?:sources?\s*:|\b(?:per|from|see|refer(?:ring)?\s+to|consult(?:ing)?|"""
    r"""re-?read(?:ing)?|described\s+in|documented\s+in|defined\s+in|recorded\s+in|"""
    r"""noted\s+in|cited\s+in|mentioned\s+in|quoted\s+in|listed\s+in)\s+(?:the\s+)?)"""
    r"""[`'"(\[]*$""",
    re.IGNORECASE,
)
_FILE_CITATION_SUFFIX_RE: Final[re.Pattern[str]] = re.compile(
    r"""^[`'")\]]*\s+(?:says|states|specifies|lists|documents|notes|describes|"""
    r"""explains|out-of-scope|variance\s+log|seed\b)""",
    re.IGNORECASE,
)
_FILE_ACTION_BEFORE_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:edits?|editing|modify|modifies|modifying|modifications?|"
    r"changes?|changing|updates?|updating|writes?|writing|"
    r"rewrites?|rewriting|touch(?:es|ing)?|deletes?|deleting|"
    r"removes?|removing|commit|committing|stages?|staging|"
    r"formats?|formatting|lints?|linting|regenerates?|regenerating|"
    r"overwrites?|overwriting|patches?|patching|creates?|creating|"
    r"bumps?|bumping|keeps?|keeping|exposes?|exposing|leaks?|leaking|"
    r"tracks?|tracking|ignores?|ignoring|hand[\s-]?edits?|"
    r"hand[\s-]?editing|(?:never|do\s+not|don't)\s+read(?:ing)?)\b",
    re.IGNORECASE,
)
_FILE_ACTION_AFTER_RE: Final[re.Pattern[str]] = re.compile(
    r"""^[`'")\]]*\s*(?:files?\s+)?(?:"""
    r"""(?:must|should|cannot|can't|may)\s+(?:not\s+|never\s+)?(?:only\s+)?(?:be\s+)?"""
    r"""(?:edited|modified|changed|updated|written|rewritten|touched|deleted|removed|"""
    r"""committed|staged|formatted|linted|regenerated|overwritten|patched|read|exposed|tracked)"""
    r"""|(?:edits?|changes?|modifications?|updates?)\s+(?:require|must|should|need)"""
    r""")\b""",
    re.IGNORECASE,
)
_PASSIVE_LIST_ITEM_RE: Final[re.Pattern[str]] = re.compile(
    r"""^[`'")\]]*(?:\s*,\s*(?:(?:and|or|nor)\s+)?|\s+(?:and|or|nor)\s+)[`'"]*"""
    r"""(?:[A-Za-z0-9_.*./-]+)[`'"]*""",
    re.IGNORECASE,
)
_FILE_TARGET_GAP_WORDS: Final[frozenset[str]] = frozenset({
    "the", "a", "an", "any", "all", "and", "or", "nor", "of", "in", "to", "on",
    "for", "at", "files", "file", "paths", "path", "existing", "these", "those",
    "this", "that", "our", "your", "new", "old", "local", "repo", "repository",
    "shared", "directly", "manually", "by", "hand",
})


_URL_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"https?://\S+", re.IGNORECASE)
_URL_TRAILING_PUNCT: Final[str] = ".,;:!?)]\"'"
_FILE_ACTION_WINDOW: Final[int] = 512


def _strip_urls(text: str) -> str:
    """Replace URLs with whitespace while keeping trailing sentence punctuation."""

    def _replace(m: re.Match[str]) -> str:
        token = m.group(0)
        stripped = token.rstrip(_URL_TRAILING_PUNCT)
        return " " + token[len(stripped) :]

    return _URL_TOKEN_RE.sub(_replace, text)


def _split_sentences(text: str) -> list[str]:
    return [seg.strip() for seg in _SENTENCE_SPLIT_RE.split(text) if seg.strip()]


def _is_directive_sentence(sentence: str) -> bool:
    return _DIRECTIVE_CUE_RE.search(sentence) is not None


def _is_file_target_gap(gap: str) -> bool:
    """True when text between an action verb and file match is only connectors/files."""
    cleaned = (
        gap.replace(",", " ")
        .replace("`", " ")
        .replace("'", " ")
        .replace('"', " ")
        .replace("(", " ")
        .replace(")", " ")
    )
    for tok in cleaned.split():
        lower = tok.lower()
        if lower in _FILE_TARGET_GAP_WORDS:
            continue
        if "." in tok or "/" in tok or "*" in tok:
            continue
        return False
    return True


def _has_preceding_file_action(prefix: str) -> bool:
    """True when ``prefix`` has a file-action verb directly governing the match."""
    colon_pos = prefix.rfind(":")
    if colon_pos != -1:
        prefix = prefix[colon_pos + 1 :]
    last_match: re.Match[str] | None = None
    for m in _FILE_ACTION_BEFORE_RE.finditer(prefix):
        last_match = m
    if last_match is None:
        return False
    return _is_file_target_gap(prefix[last_match.end() :])


def _has_following_file_action(suffix: str) -> bool:
    """True when ``suffix`` (possibly after sibling coordinate files) has a passive action."""
    remaining = suffix
    for _ in range(4):
        if _FILE_ACTION_AFTER_RE.search(remaining) is not None:
            return True
        item = _PASSIVE_LIST_ITEM_RE.match(remaining)
        if item is None:
            return False
        remaining = remaining[item.end() :]
    return _FILE_ACTION_AFTER_RE.search(remaining) is not None


def _is_file_action_target(
    sentence: str, start: int, end: int, raw: str, *, is_directive: bool,
) -> bool:
    """True when a matched file/glob is an edit/action target, not a doc citation."""
    if _SOURCES_LIST_SENTENCE_RE.match(sentence) is not None:
        return False
    prefix = sentence[max(0, start - _FILE_ACTION_WINDOW) : start]
    suffix = sentence[end : min(len(sentence), end + _FILE_ACTION_WINDOW)]
    if _FILE_CITATION_PREFIX_RE.search(prefix) is not None:
        return False
    if _FILE_CITATION_SUFFIX_RE.search(suffix) is not None:
        return False
    if raw.startswith("*."):
        return is_directive
    if _has_following_file_action(suffix):
        return True
    return _has_preceding_file_action(prefix)


def _escape_glob_literal(text: str) -> str:
    """Wrap a literal command containing glob metacharacters for `fnmatchcase`."""
    escaped = "".join(
        f"[{ch}]" if ch in _GLOB_CHARS else ch for ch in text
    )
    return f"*{escaped}*"


def _extract_file_actions_and_mask_citations(
    sentence_entries: list[tuple[str, bool]],
) -> tuple[list[str], list[tuple[str, bool]]]:
    """Extract file-action targets and mask rejected citation filenames from text."""
    actions: list[str] = []
    masked_entries: list[tuple[str, bool]] = []
    for sentence, is_directive in sentence_entries:
        rejected_spans: list[tuple[int, int]] = []
        for m in _FILE_REF_RE.finditer(sentence):
            raw = m.group(1).strip()
            if not raw or not _is_file_action_target(
                sentence, m.start(1), m.end(1), raw, is_directive=is_directive,
            ):
                rejected_spans.append((m.start(1), m.end(1)))
                continue
            pat = raw if raw.startswith("*.") else Path(raw).name
            if not pat or len(pat) > _SUGGEST_MAX_FILENAME_LEN:
                continue
            if pat not in actions and len(actions) < _SUGGEST_MAX_ACTIONS:
                actions.append(pat)
        if rejected_spans:
            parts: list[str] = []
            cursor = 0
            for s, e in rejected_spans:
                parts.append(sentence[cursor:s])
                parts.append(" ")
                cursor = e
            parts.append(sentence[cursor:])
            masked_entries.append(("".join(parts), is_directive))
        else:
            masked_entries.append((sentence, is_directive))
    return actions, masked_entries


def _extract_suggested_actions(
    masked_text: str, file_actions: list[str],
) -> list[str]:
    actions = list(file_actions)
    if len(actions) >= _SUGGEST_MAX_ACTIONS:
        return actions[:_SUGGEST_MAX_ACTIONS]
    for regex, default_pat in _COMMAND_PATTERNS:
        for m in regex.finditer(masked_text):
            matched_cmd = re.sub(r"\s+", " ", m.group(0).strip())
            matched_lower = matched_cmd.lower()
            if _command_matches_action_pattern(
                matched_cmd, matched_lower, default_pat, default_pat.lower(),
            ):
                pat = default_pat
            else:
                pat = (
                    _escape_glob_literal(matched_lower)
                    if _has_glob(matched_lower)
                    else matched_lower
                )
                if not _command_matches_action_pattern(
                    matched_cmd, matched_lower, pat, pat.lower(),
                ):
                    continue
            if pat not in actions:
                actions.append(pat)
                if len(actions) >= _SUGGEST_MAX_ACTIONS:
                    return actions
    if not any("git" in a and "push" in a for a in actions) and _IMPLICIT_GIT_PUSH_RE.search(masked_text):
        actions.append("git push")
    if (
        len(actions) < _SUGGEST_MAX_ACTIONS
        and not any("git" in a and "commit" in a for a in actions)
        and _IMPLICIT_GIT_COMMIT_RE.search(masked_text)
    ):
        actions.append("git commit")
    return actions[:_SUGGEST_MAX_ACTIONS]


def _extract_suggested_keywords(sentence_entries: list[tuple[str, bool]]) -> list[str]:
    keywords: list[str] = []
    for sentence, is_directive in sentence_entries:
        if not is_directive:
            continue
        for regex, kw in _DOMAIN_KEYWORD_PATTERNS:
            if regex.search(sentence) and kw not in keywords:
                keywords.append(kw)
                if len(keywords) >= _SUGGEST_MAX_KEYWORDS:
                    return keywords
    return keywords


def suggest_lock_trigger(content: str) -> LockTrigger | None:
    """Heuristically suggest a ``LockTrigger`` for an unconditional lock.

    Deterministic and stdlib-only. Returns ``None`` for general/global rules
    (including rules scoped to every reply/response/turn) and factual/reference
    notes that do not target a specific file action, CLI command, or directive
    workflow domain so global and factual locks stay unconditional.
    """
    text = content.strip()
    if not text or _UNIVERSAL_SCOPE_RE.search(text):
        return None
    cleaned = _strip_urls(text)
    sentence_entries = [(s, _is_directive_sentence(s)) for s in _split_sentences(cleaned)]
    file_actions, masked_entries = _extract_file_actions_and_mask_citations(sentence_entries)
    masked_text = "\n".join(s for s, _ in masked_entries)
    actions = _extract_suggested_actions(masked_text, file_actions)
    keywords = _extract_suggested_keywords(masked_entries)
    if not actions and not keywords:
        return None
    return LockTrigger(
        keywords=tuple(keywords),
        actions=tuple(actions),
    )
