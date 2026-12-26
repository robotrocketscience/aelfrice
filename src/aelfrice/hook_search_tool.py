"""PreToolUse hook that runs `aelf search` against the per-project belief
store before a search tool call runs, and emits the results as
`additionalContext`.

When the model sees them (#1646): the host shows a PreToolUse hook's
`additionalContext` next to the tool's result (hooks reference,
https://code.claude.com/docs/en/hooks). By then the model has already
chosen the tool and its query, so the results can't change the search
that fired the hook. They arrive beside its output and shape the model's
next step: whether to search again, refine, or stop. The value is that
every search comes back with the relevant brain-graph context attached,
with no separate choice by the model to consult memory, which is the
choice aelfrice exists to remove.

Hook contract (Claude Code PreToolUse):
- payload includes `tool_name`, `tool_input`, `cwd`, plus the standard
  event fields. We act only when:
    * tool_name is in `SEARCH_TOOL_NAMES` — the single source for this,
      in the leaf module `aelfrice.search_tool_names`, so a tool added
      there needs no edit here. It currently covers the local tools
      (`Grep`, `Glob`) and the web tools (`WebSearch`, `WebFetch`);
      `SEARCH_TOOL_MATCHER`, the matcher `aelf setup` installs, is
      derived from the same tuple.
    * the query field for that tool is a string with at least one
      extractable token. The field differs by tool and is tried in
      order: `pattern` for Grep and Glob, `query` for WebSearch,
      `prompt` for WebFetch. The prompt, not the URL — a bare URL
      tokenises into host fragments that match nothing useful, so
      searching it would satisfy the matcher while defeating the point.
- Failure modes return exit 0 silently so a search tool never feels
  broken. When an actionable tool call breaks an active prohibitive user
  lock (#2041), the hook prints the violated lock to stderr and exits 2
  to block the call.

Latency budget per docs/design/search_tool_hook.md:
    median <= 50 ms, p95 <= 200 ms

Tactics:
- Lazy imports of retrieval / store (cold-start dominates).
- Skip on empty token sets up front.
- Cap query at 5 tokens; require 3+ chars per token.
- Lower retrieval budget (token_budget=600, l1_limit=10) than the
  user-facing default — this is auxiliary context.

Local-only: brain-graph reads never cross the git boundary or any
network boundary.
"""
from __future__ import annotations

import io
import json
import os
import re
import sys
import tempfile
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, IO, Final, cast

if TYPE_CHECKING:
    from aelfrice.models import Belief

from aelfrice.hook_payload import (
    FILE_EDIT_TOOLS,
    HOOK_PAYLOAD_CHAR_LIMIT,
    check_lock_violation,
    escape_attr,
    escape_for_hook_block,
    format_antigravity_pre_tool_use,
    is_actionable_tool_call,
    lock_overflow_line,
    normalize_hook_payload,
    score_lock_relevance,
)
from aelfrice.render_cost import chars_to_tokens
from aelfrice.hosts import ANTIGRAVITY_HOST, DEFAULT_HOST, resolve_hook_host
# Re-exported for the matcher binding test (#1626), which reads the claude
# names from this module. The `as` form marks the re-export for pyright.
from aelfrice.search_tool_names import SEARCH_TOOL_NAMES as SEARCH_TOOL_NAMES
from aelfrice.search_tool_names import (
    SEARCH_TOOL_NAMES_BY_HOST,
    SHELL_TOOL_NAME_BY_HOST,
)
from aelfrice import feature_sites
from aelfrice.stream_encoding import ensure_utf8_streams, read_payload_text

QUERY_TOKEN_LIMIT: Final[int] = 5
"""Maximum number of tokens joined into the FTS5 OR query.
Bounds query complexity; longer patterns rarely add useful signal."""

MIN_TOKEN_LEN: Final[int] = 3
"""Minimum token length to be considered a query term.
Filters single-letter regex anchors (\\b, \\d) and 2-char noise."""

INJECTED_TOKEN_BUDGET: Final[int] = 600
"""Token budget for retrieve() — one-quarter of the user-facing default.
Auxiliary context should not crowd out the user's primary turn budget.

**#1526 did not move this number, and it changed what the number buys.**
This lane emits `[L0] <id-prefix>: <content>` truncated to
`PER_LINE_CHAR_CAP`, not the `<belief …>` element the other injection
lanes render, and before #1526 it was nonetheless charged that element:
the `[L0] <id-prefix>: ` prefix was 23 characters it paid nothing for and
the truncation was bytes it paid for twice over. It now passes
`_belief_line_cost` to `retrieve()` as `belief_cost_fn`, so the budget is
spent in the currency this lane emits. The direction of the change is
length-dependent — on short beliefs the uncharged prefix dominates and the
block shrinks; past the per-line cap the truncation dominates and it grows.
`benchmarks/injection_budget_bytes.py` publishes the curve."""

INJECTED_L1_LIMIT: Final[int] = 10
"""L1 result cap. Lower than retrieval default to bound injection size."""

PER_LINE_CHAR_CAP: Final[int] = 200
"""Truncate each emitted belief line to this many chars. Keeps the
injection bounded even when individual beliefs have long content."""

_TOKEN_RE: Final[re.Pattern[str]] = re.compile(
    rf"[A-Za-z][A-Za-z0-9_-]{{{MIN_TOKEN_LEN - 1},}}"
)


# --- v1.5.0 Bash matcher (#155) ------------------------------------------

# Halved budget vs. the search-tool lane (the v1.2.x Grep|Glob path,
# now Grep, Glob, WebSearch, and WebFetch). Bash extraction is one
# parse hop further from the agent's intent so the auxiliary-context
# allowance shrinks correspondingly. Spec § Token budget.
#
# #1526 did not move it. It is spent through `_belief_line_cost` now, the
# same as `INJECTED_TOKEN_BUDGET` above — this lane renders the same line
# shape at a smaller `BASH_INJECTED_L1_LIMIT`.
BASH_INJECTED_TOKEN_BUDGET: Final[int] = 300
BASH_INJECTED_L1_LIMIT: Final[int] = 5

# Per-turn fire cap. State lives in the session ring's per-session Bash
# map, and resets when the UserPromptSubmit hook stamps a new turn for
# that session (#1522). Prevents pipeline storms (e.g. a `for` loop
# running `rg` ten times). Spec § Per-turn fire cap.
BASH_FIRE_CAP_PER_TURN: Final[int] = 3

# Truncated `cmd` attribute on the emitted block. Keeps the
# additionalContext payload bounded.
BASH_CMD_ATTR_CHAR_CAP: Final[int] = 80

# Longest Bash command the parser reads; a longer one silent-skips
# before the first split, so the character-by-character chain lexer
# never walks it. A search a model sends is a short line. Not named
# `..._CHAR_CAP`: tests/test_render_cost_1526.py reads that name shape
# as a cap on a belief's text, and this bounds a command.
BASH_COMMAND_LENGTH_CAP: Final[int] = 4096

# Per-command flag table. Each entry maps a flag to whether the flag
# consumes the next token as its value. The parser walks token-by-
# token and skips both the flag and (if applicable) its value.
#
# Long-form flags with `=value` are recognised by the parser
# regardless of this table — only space-separated `--flag value`
# pairs need the takes-arg signal.
_GREP_FLAGS_WITH_ARG: Final[frozenset[str]] = frozenset({
    "-A", "-B", "-C", "-e", "-f", "-m",
    "--after-context", "--before-context", "--context",
    "--regexp", "--file", "--max-count",
    "--include", "--exclude", "--exclude-dir",
    "-d", "--directories",
})
_RG_FLAGS_WITH_ARG: Final[frozenset[str]] = frozenset(_GREP_FLAGS_WITH_ARG | {
    "-t", "-T", "--type", "--type-not",
    "-g", "--glob", "--iglob",
    "--max-depth", "--maxdepth",
})
_GIT_GREP_FLAGS_WITH_ARG: Final[frozenset[str]] = frozenset(_GREP_FLAGS_WITH_ARG | {
    "--max-depth", "--threads",
})
# `git grep` short options that take a value, attached (`-A3`) or as the
# next token (`-A 3`), anywhere in a cluster (`-iA 3`). `-e` and `-f`
# are handled on their own.
_GIT_GREP_SHORT_WITH_ARG: Final[frozenset[str]] = frozenset("ABCm")
# Git accepts any unambiguous prefix of a long option, so `--reg foo` is
# `--regexp foo`; `_parse_git_grep` reads only the full names.
_GIT_GREP_LONG_PATTERN: Final[str] = "regexp"
_GIT_GREP_LONG_FILE: Final[str] = "file"
# Git global options that sit between `git` and the subcommand and
# take a separate value: `git -C repo grep foo`.
_GIT_GLOBAL_FLAGS_WITH_ARG: Final[frozenset[str]] = frozenset({
    "-C", "-c", "--git-dir", "--work-tree", "--namespace",
})
_FIND_FLAGS_WITH_ARG: Final[frozenset[str]] = frozenset({
    "-name", "-iname", "-path", "-ipath",
    "-type", "-mindepth", "-maxdepth",
    "-newer", "-mtime", "-atime", "-ctime",
    "-size", "-user", "-group", "-perm",
    "-exec", "-execdir", "-ok", "-okdir",
})
_FD_FLAGS_WITH_ARG: Final[frozenset[str]] = frozenset({
    "-t", "-T", "--type", "--type-not",
    "-e", "--extension",
    "-d", "--max-depth", "--min-depth",
    "-x", "--exec", "-X", "--exec-batch",
    "--changed-within", "--changed-before",
    "--owner",
})

# Tokens that abort the Bash parser immediately. Pipeline / shell-
# control / command-substitution / redirection. Conservative: any
# of these implies the actual search query is something the parser
# can't reliably lift, so we silent-skip rather than guess.
_BASH_ABORT_TOKENS: Final[frozenset[str]] = frozenset({
    "|", "||", "&&", "&", ";", ";;",
    ">", ">>", "<", "<<", "<<<", "<<-", "2>", "2>>", "&>", "&>>",
    "$(", "`", ")", "(",
    "for", "while", "until", "if", "case", "do", "done", "fi", "esac",
    "then", "else", "elif",
})

# Allowlisted commands grouped by their micro-parser. The map
# value is the flag-value table the parser consults.
_BASH_ALLOWLIST: Final[dict[str, frozenset[str]]] = {
    "grep":     _GREP_FLAGS_WITH_ARG,
    "egrep":    _GREP_FLAGS_WITH_ARG,
    "fgrep":    _GREP_FLAGS_WITH_ARG,
    "rg":       _RG_FLAGS_WITH_ARG,
    "ripgrep":  _RG_FLAGS_WITH_ARG,
    "ack":      _GREP_FLAGS_WITH_ARG,
    "find":     _FIND_FLAGS_WITH_ARG,
    "fd":       _FD_FLAGS_WITH_ARG,
    "fdfind":   _FD_FLAGS_WITH_ARG,
    # `git grep`; `_strip_command_prefix` folds `git [opts] grep` here.
    "git-grep": _GIT_GREP_FLAGS_WITH_ARG,
}

# Separators that join the commands of a chain. `_split_chain` splits
# on these outside quotes and `_parse_bash_command` lifts the query
# from the first command that parses as a search. Some hosts send nearly
# every command as an `&&` chain (`git diff ... && grep -n foo ...`),
# so before this split they got no search injection at all. `||` and a
# bare `&` still abort: the first runs only on failure and the second
# backgrounds a job, and neither is a plain sequence.
_BASH_CHAIN_SEPARATORS: Final[frozenset[str]] = frozenset({"&&", ";"})

# Characters that abort the whole command when `_split_chain` meets one
# outside quotes, spaced or not: a subshell or group (`(cd x && grep
# foo f)`), a redirection (`2>/dev/null`), or a backtick substitution.
_BASH_UNQUOTED_ABORT_CHARS: Final[frozenset[str]] = frozenset("()<>`")

# Commands that may follow a search in a pipeline. Each one only trims,
# counts, or orders the search's output, so the query still sits in the
# first stage and lifting it from there cannot pick a wrong query.
# `grep foo src/ | head -3` is the commonest shape a model sends; before
# this set the whole command silent-skipped, on every host.
_BASH_PIPE_FILTERS: Final[frozenset[str]] = frozenset({
    "head", "tail", "wc", "sort", "uniq", "cut",
})

# Filter options that do more than trim, count or order: `sort -o FILE`
# writes a file and `tail -f` never ends. A stage carrying one is not a
# filter: a short option anywhere in a cluster (`-no`, `-ofile`) or a
# long option by prefix (`--output=file`).
_BASH_PIPE_FILTER_REFUSED_OPTIONS: Final[dict[str, tuple[str, tuple[str, ...]]]] = {
    "sort": ("o", ("--output",)),
    "tail": ("fF", ("--follow", "--retry")),
}


def _is_abort_token(token: str) -> bool:
    """Return True if `token` matches an abort-list entry exactly OR
    contains one as a prefix / substring (covers naive whitespace
    splits of $(cmd) / $cmd / backtick-quoted / inline backticks).
    """
    if token in _BASH_ABORT_TOKENS:
        return True
    # Command substitution / process substitution / arithmetic
    # expansion all start with `$(` or backtick. Backslash is not
    # in the regular tokens. Substring `$(` covers both naked and
    # quoted forms.
    if "$(" in token:
        return True
    if "`" in token:
        return True
    if "<(" in token or ">(" in token:
        return True
    return False


def _strip_command_prefix(tokens: list[str]) -> list[str]:
    """Skip leading no-op prefix tokens until an allowlisted command
    is reached.

    Handles:
      - env-assignment prefixes:  `RUST_LOG=trace rg ...`
      - `nohup` / `time` / `command` wrappers:  `nohup rg ...`
      - `git [global opts] grep ...`, folded to `git-grep ...`
      - a leading `cd foo &&` never reaches this function:
        `_split_chain` has already cut the chain into commands.

    Returns the suffix starting at the allowlisted command, or
    `[]` if no allowlisted command is found.
    """
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t in _BASH_ABORT_TOKENS:
            return []
        # KEY=VALUE env assignments at the start of a command are
        # standard shell syntax. Skip them.
        if "=" in t and t.split("=", 1)[0].isidentifier():
            i += 1
            continue
        if t in ("nohup", "time", "command", "exec"):
            i += 1
            continue
        # Strip path prefix on a real command (`/usr/bin/grep` -> `grep`).
        basename = t.rsplit("/", 1)[-1]
        if basename == "git":
            return _git_grep_suffix(tokens[i + 1:])
        if basename in _BASH_ALLOWLIST:
            return [basename, *tokens[i + 1:]]
        return []
    return []


def _git_grep_suffix(tokens: list[str]) -> list[str]:
    """Return `["git-grep", *args]` when `tokens` (after `git`) run `grep`.

    Skips git's global options (`-C repo`, `--no-pager`,
    `--git-dir=x`) to reach the subcommand. Any other subcommand, or
    options that run off the end, return `[]`.
    """
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t == "grep":
            return ["git-grep", *tokens[i + 1:]]
        if t in _GIT_GLOBAL_FLAGS_WITH_ARG:
            i += 2
            continue
        if t.startswith("-"):
            i += 1
            continue
        return []
    return []


def _split_chain(command: str) -> list[list[str]] | None:
    """Split `command` into commands at `&&` and `;`, and each command
    into its pipeline stages at `|`, all outside quotes.

    Single quotes, double quotes and backslash escapes are honoured, so
    `python3 -c 'a; grep x'` stays one command and `grep "x | head"`
    one stage. Returns `None`, so the caller silent-skips, when a quote
    is left open, on `||` or a bare `&` (which also covers `|&`), on any
    character in `_BASH_UNQUOTED_ABORT_CHARS`, and on an empty command
    before the last one (`a; ; grep`, and so `a;; grep`), and on an
    unquoted `#` that starts a word, a comment.
    """
    commands: list[list[str]] = []
    stages: list[str] = []
    current: list[str] = []
    quote = ""
    escaped = False
    n = len(command)
    i = 0
    while i < n:
        ch = command[i]
        if escaped:
            current.append(ch)
            escaped = False
        elif ch == "\\" and quote != "'":
            current.append(ch)
            escaped = True
        elif quote:
            current.append(ch)
            if ch == quote:
                quote = ""
        elif ch in ("'", '"'):
            current.append(ch)
            quote = ch
        elif ch == ";" or command.startswith("&&", i):
            if ch == "&":
                i += 1
            stages.append("".join(current))
            if not "".join(stages).strip():
                return None
            commands.append(stages)
            stages, current = [], []
        elif ch in _BASH_UNQUOTED_ABORT_CHARS or ch == "&":
            return None
        elif ch == "#" and (not current or current[-1].isspace()):
            # A comment: Bash ignores the rest of the line, so a search
            # after it (`echo ready # ; grep foo f`) never runs.
            return None
        elif ch == "|":
            if command.startswith("|", i + 1):
                return None
            stages.append("".join(current))
            current = []
        else:
            current.append(ch)
        i += 1
    if quote:
        return None
    stages.append("".join(current))
    commands.append(stages)
    return commands


def _parse_grep_like(tokens: list[str], flags_with_arg: frozenset[str]) -> str | None:
    """Walk grep / rg / ack tokens; return the first positional as the query.

    Skips flag tokens (leading `-`) and their values when the table
    indicates the flag takes an argument. `--flag=value` form is
    treated as flag-only (the value is embedded). Returns `None` if
    no positional remains or any token is in the abort set.
    """
    i = 1  # skip the command name itself
    while i < len(tokens):
        t = tokens[i]
        if t in _BASH_ABORT_TOKENS:
            return None
        if t.startswith("-"):
            # Long-form `--flag=value`: consume only the flag.
            if "=" in t:
                i += 1
                continue
            if t in flags_with_arg:
                # Skip flag + its value. If we run off the end, that's
                # a malformed command; abort.
                if i + 1 >= len(tokens):
                    return None
                if tokens[i + 1] in _BASH_ABORT_TOKENS:
                    return None
                i += 2
                continue
            # Bare flag with no argument.
            i += 1
            continue
        # First non-flag positional is the query.
        return t
    return None


def _option_value(opts: list[str], i: int, attached: str) -> tuple[str, int] | None:
    """(value, index of the next token) for an option at `opts[i]`.

    `attached` is the value written into the option token itself
    (`-efoo`, `--regexp=foo`); empty means it is the next token, which
    must exist and not be an abort token.
    """
    if attached:
        return attached, i + 1
    if i + 1 >= len(opts) or opts[i + 1] in _BASH_ABORT_TOKENS:
        return None
    return opts[i + 1], i + 2


def _parse_git_grep_long_opt(
    opts: list[str], i: int, token: str,
) -> tuple[bool, str | None, int]:
    """Parse one `--opt` token in `git grep`. Returns `(abort, pattern, next_i)`."""
    name, eq, attached = token[2:].partition("=")
    if name == _GIT_GREP_LONG_PATTERN:
        taken = _option_value(opts, i, attached if eq else "")
        if taken is None or (eq and not attached):
            return True, None, i
        return False, taken[0], taken[1]
    if _GIT_GREP_LONG_PATTERN.startswith(name) or _GIT_GREP_LONG_FILE.startswith(name):
        return True, None, i
    next_i = i + (2 if (not eq and token in _GIT_GREP_FLAGS_WITH_ARG) else 1)
    return False, None, next_i


def _parse_git_grep_short_opt(
    opts: list[str], i: int, token: str,
) -> tuple[bool, str | None, int]:
    """Parse one `-...` token in `git grep`. Returns `(abort, pattern, next_i)`."""
    nxt = i + 1
    found: str | None = None
    for j, c in enumerate(token[1:], start=1):
        if c == "f":
            return True, None, i
        if c == "O":  # optional value, only ever attached
            break
        if c == "e" or c in _GIT_GREP_SHORT_WITH_ARG:
            taken = _option_value(opts, i, token[j + 1:])
            if taken is None:
                return True, None, i
            if c == "e":
                found = taken[0]
            nxt = taken[1]
            break
    return False, found, nxt


def _parse_git_grep(tokens: list[str]) -> str | None:
    """Walk `["git-grep", *args]`; a pattern option's value is the query.

    Git's option forms are read in full: `-e PAT`, `-ePAT`, `-ie PAT`,
    `--regexp PAT` and `--regexp=PAT` give the pattern, and the
    positionals after one are revisions or paths, so the first pattern
    option wins. With no pattern option the first positional is the
    pattern. Everything after `--` is a path (`git grep foo -- -e bar`
    searches for `foo`). A pattern file (`-f FILE`, `-fFILE`, `f` in a
    short-option cluster, `--file`, `--file=FILE`) or an abbreviated
    `--regexp`/`--file` means the query isn't readable here: `None`.
    """
    end = tokens.index("--") if "--" in tokens else len(tokens)
    opts = tokens[:end]
    query: str | None = None
    positional: str | None = None
    i = 1  # opts[0] is the folded command name
    while i < len(opts):
        t = opts[i]
        if t in _BASH_ABORT_TOKENS:
            return None
        if t.startswith("--"):
            abort, pat, i = _parse_git_grep_long_opt(opts, i, t)
        elif t.startswith("-") and len(t) > 1:
            abort, pat, i = _parse_git_grep_short_opt(opts, i, t)
        else:
            if positional is None:
                positional = t
            i += 1
            continue
        if abort:
            return None
        if pat is not None and query is None:
            query = pat
    return query if query is not None else positional


def _parse_find(tokens: list[str]) -> str | None:
    """Walk `find` tokens; return the `-name` / `-iname` value.

    Find's contract is stricter than grep's: only `-name` or
    `-iname` produces a query. `find . -type f` and similar
    name-less invocations silent-skip.
    """
    i = 1
    while i < len(tokens):
        t = tokens[i]
        if t in _BASH_ABORT_TOKENS:
            return None
        if t in ("-name", "-iname"):
            if i + 1 >= len(tokens):
                return None
            value = tokens[i + 1]
            if value in _BASH_ABORT_TOKENS:
                return None
            return value
        if t.startswith("-") and t in _FIND_FLAGS_WITH_ARG:
            # Consume the flag's value.
            i += 2
            continue
        i += 1
    return None


def _parse_fd(tokens: list[str]) -> str | None:
    """Walk `fd` / `fdfind` tokens; return first non-flag positional."""
    return _parse_grep_like(tokens, _FD_FLAGS_WITH_ARG)


def _first_stage_of_filter_pipeline(stages: list[list[str]]) -> list[str] | None:
    """Return the tokens of a command's first pipeline stage, or `None`.

    A command with one stage is its own first stage. A pipeline is
    accepted only when every later stage is non-empty and starts with a
    command in `_BASH_PIPE_FILTERS`; anything else returns `None`, so
    `grep foo src/ | xargs rm` still silent-skips, and so does a filter
    stage holding an option in `_BASH_PIPE_FILTER_REFUSED_OPTIONS`.
    """
    for stage in stages[1:]:
        if not stage:
            return None
        name = stage[0].rsplit("/", 1)[-1]
        if name not in _BASH_PIPE_FILTERS:
            return None
        short, long_prefixes = _BASH_PIPE_FILTER_REFUSED_OPTIONS.get(name, ("", ()))
        for t in stage[1:]:
            if t.startswith("--"):
                if t.startswith(long_prefixes):
                    return None
            elif t.startswith("-") and any(c in short for c in t[1:]):
                return None
    return stages[0]


def _parse_bash_command(command: str) -> tuple[str, str] | None:
    """Lift `(query, command_name)` from a raw Bash `tool_input.command`.

    Returns `None` when the command is longer than
    `BASH_COMMAND_LENGTH_CAP`, no command in the chain is an allowlisted
    search, the parser cannot find a query, or the command contains
    command-substitution / shell-control / redirection tokens anywhere.
    A chain joined by `&&` or `;` yields the query of its first command
    that parses (`git diff x && grep -n foo f` lifts `foo`). Within that
    command a pipeline is accepted only when every stage after the
    first is an output filter (`head`, `tail`, `wc`, `sort`, `uniq`,
    `cut`); the query comes from the first stage.

    Tokenisation is a naive whitespace split. We deliberately do
    NOT shell-evaluate the command. Quoted arguments with embedded
    whitespace will tokenise incorrectly here; the parser's
    failure mode is to return `None` rather than guess.
    """
    if len(command) > BASH_COMMAND_LENGTH_CAP:
        return None
    if not command or not command.strip():
        return None
    # Reject the entire command if any abort token (shell control,
    # command substitution, redirection) appears anywhere, in any
    # command of the chain. The narrow parser cannot reliably lift a
    # query out of a loop, subshell or heredoc; silent-skip beats
    # wrong-query. A bare `|` is judged stage by stage below, and the
    # chain separators are cut by `_split_chain`.
    if any(
        t != "|" and t not in _BASH_CHAIN_SEPARATORS and _is_abort_token(t)
        for t in command.split()
    ):
        return None
    commands = _split_chain(command)
    if commands is None:
        return None
    for stages in commands:
        parsed = _parse_single_command(stages)
        if parsed is not None:
            return parsed
    return None


def _parse_single_command(stages: list[str]) -> tuple[str, str] | None:
    """Lift `(query, command_name)` from one command of a chain.

    `stages` are the command's pipeline stages from `_split_chain`. Any
    abort token in any stage returns `None`: the real separators are
    already cut, so a `|`, `&&` or `;` token left here sat inside quotes
    (`grep "x | head f"`), where the whitespace split cannot tell the
    pattern from the arguments.
    """
    staged = [stage.split() for stage in stages]
    if not staged[0]:
        return None
    if any(_is_abort_token(t) for tokens in staged for t in tokens):
        return None
    first_stage = _first_stage_of_filter_pipeline(staged)
    if first_stage is None:
        return None
    suffix = _strip_command_prefix(first_stage)
    if not suffix:
        return None
    cmd = suffix[0]
    flags_table = _BASH_ALLOWLIST.get(cmd)
    if flags_table is None:
        return None
    if cmd in ("find",):
        query = _parse_find(suffix)
    elif cmd in ("fd", "fdfind"):
        query = _parse_fd(suffix)
    elif cmd == "git-grep":
        query = _parse_git_grep(suffix)
    else:
        query = _parse_grep_like(suffix, flags_table)
    if query is None:
        return None
    # Strip wrapping quotes.
    cleaned = query.strip("'\"")
    if not cleaned:
        return None
    return cleaned, cmd


def _extract_bash_query(
    payload: dict[str, object],
    host: str = DEFAULT_HOST,
) -> tuple[str, str, str] | None:
    """Return `(fts5_query, command_name, raw_cmd_truncated)` for a
    Bash payload, or `None` to silent-skip.

    Tokenises the lifted query string the same way the search-tool
    lane does (3-char minimum, FTS5 OR-join, 5-token cap), so the
    Bash matcher's downstream `retrieve()` call sees the same
    shape of query the v1.2.x matcher emits.
    """
    if payload.get("tool_name") != SHELL_TOOL_NAME_BY_HOST[host]:
        return None
    tool_input = payload.get("tool_input")
    if not isinstance(tool_input, dict):
        return None
    raw_cmd = cast(dict[str, object], tool_input).get("command")
    if not isinstance(raw_cmd, str) or not raw_cmd.strip():
        return None
    parsed = _parse_bash_command(raw_cmd)
    if parsed is None:
        return None
    query_str, cmd_name = parsed
    tokens = _TOKEN_RE.findall(query_str)
    if not tokens:
        return None
    fts5_query = " OR ".join(tokens[:QUERY_TOKEN_LIMIT])
    truncated = raw_cmd.strip().replace("\n", " ")
    if len(truncated) > BASH_CMD_ATTR_CHAR_CAP:
        truncated = truncated[: BASH_CMD_ATTR_CHAR_CAP - 3] + "..."
    return fts5_query, cmd_name, truncated


def _read_bash_ring_fires(session_id: str | None) -> int:
    """Return this session's fire count for the current turn. Fail-soft.

    `0` means "the ring has nothing to say" — no session_id, an
    in-memory DB, an absent / malformed ring, no record for this
    session yet, or an import failure on a partial install. Every one of
    those degrades to "no cap", never to "cap reached": a hook that
    suppressed retrieval because it could not read a file would be a
    worse defect than the unbounded firing this cap exists to bound.
    """
    if not session_id:
        return 0
    try:
        from aelfrice.session_ring import (  # noqa: PLC0415
            read_bash_fire_state as _read_bash_fire_state,
        )
        state = _read_bash_fire_state(session_id)
    except Exception:
        return 0
    fires = state.get("fires")
    if not isinstance(fires, int) or isinstance(fires, bool) or fires < 0:
        return 0
    return fires


def _bash_fire_cap_reached(session_id: str | None) -> bool:
    """Return True if `session_id` has hit BASH_FIRE_CAP_PER_TURN
    within the current turn.

    The counter lives in the session ring (#1522), keyed by session_id
    inside it. It cannot be a module-level dict: this hook is registered
    as a `"type": "command"` hook, so the host spawns one OS process per
    fire and a process-global counter is empty on every one of them.
    Nor can it be a plain field on the ring record, which is one record
    per repo checkout — every git worktree of a repo shares one ring
    file, so a neighbouring session's fire would zero this session's
    count.

    A `session_id` of `None` (missing from the payload) has no
    substrate to count in and is therefore uncapped. That is the
    fail-soft direction, and it already described the deployed
    behaviour: the process-global counter it replaces was empty on
    every fire regardless of session_id.
    """
    return _read_bash_ring_fires(session_id) >= BASH_FIRE_CAP_PER_TURN


def _record_bash_fire(session_id: str | None) -> None:
    """Count one retrieval-performing fire against this session's budget.

    Fail-soft: a ring that cannot be written leaves the count where it
    was, which costs an uncapped lane, never a wrongly suppressed one.
    """
    if not session_id:
        return
    try:
        from aelfrice.session_ring import (  # noqa: PLC0415
            record_bash_fire as _ring_record_bash_fire,
        )
        _ring_record_bash_fire(session_id)
    except Exception:
        return


# --- Telemetry (v1.5.0 #155 AC3 prerequisite) ----------------------------

TELEMETRY_RING_CAP: Final[int] = 1000
"""Maximum entries retained in the JSONL ring buffer."""


def telemetry_path_for_db(db_path: Path) -> Path:
    """Return the search-tool telemetry file beside the store at `db_path`.

    The hook writes here and `aelf doctor` reads here (#2055), both from
    the store in use, so a store chosen by `AELFRICE_DB` or a marker keeps
    its telemetry next to it.
    """
    return db_path.parent / "telemetry" / "search_tool_hook.jsonl"


def _append_telemetry(  # noqa: PLR0913 -- keyword signature pinned by telemetry tests
    telemetry_path: Path,
    *,
    session_id: str | None,
    command: str,
    query: str,
    latency_ms: float,
    injected_l1: int,
    injected_l0: int,
    stderr: IO[str] | None = None,
) -> None:
    """Append one telemetry record to the JSONL ring buffer. Fail-soft.

    Read-all → trim → rewrite-atomically (tempfile + os.replace), under
    an exclusive advisory lock (#1145) so concurrent hook processes can't
    lose each other's records to a read-then-rewrite race. `os.replace`
    keeps the file untorn for lock-less readers (`read_telemetry`, `aelf
    doctor`). No per-append `fsync`: this is best-effort observability,
    the atomic rename already prevents torn reads, and the fsync was the
    dominant per-append cost. If the write fails for any reason
    (read-only, disk-full, missing parent), traces one line to stderr
    and continues.
    """
    from aelfrice.session_ring import exclusive_file_lock

    record: dict[str, object] = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "session_id": session_id or "",
        "command": command,
        "query": query,
        "latency_ms": round(latency_ms, 3),
        "injected_l1": injected_l1,
        "injected_l0": injected_l0,
    }
    try:
        telemetry_path.parent.mkdir(parents=True, exist_ok=True)
        with exclusive_file_lock(telemetry_path):
            if telemetry_path.exists():
                lines = [
                    ln
                    for ln in telemetry_path.read_text(
                        encoding="utf-8"
                    ).splitlines()
                    if ln.strip()
                ]
            else:
                lines = []
            lines.append(json.dumps(record))
            # Evict oldest to hold the ring cap.
            if len(lines) > TELEMETRY_RING_CAP:
                lines = lines[-TELEMETRY_RING_CAP:]
            payload = "\n".join(lines) + "\n"
            fd, tmp_name = tempfile.mkstemp(
                prefix=telemetry_path.name + ".", suffix=".tmp",
                dir=str(telemetry_path.parent),
            )
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(payload)
                os.replace(tmp_path, telemetry_path)
            except Exception:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
                raise
        # Stage 0: H07's first-delivery line comes with every row this
        # log gets.
        feature_sites.first_delivery("H07")
    except Exception as exc:  # fail-soft contract
        serr = stderr if stderr is not None else sys.stderr
        print(
            f"aelfrice: telemetry write failed (non-fatal): {exc}",
            file=serr,
        )


def read_telemetry(path: Path) -> list[dict[str, object]]:
    """Read the JSONL ring buffer at `path`. Returns [] when missing.

    Raises `ValueError` if the file exists but contains a line that
    is not valid JSON (real corruption). Lines that are valid JSON
    but not objects are silently skipped (defensive).
    """
    if not path.exists():
        return []
    records: list[dict[str, object]] = []
    text = path.read_text(encoding="utf-8")
    for i, line in enumerate(text.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"telemetry file {path} line {i + 1} is not valid JSON: {exc}"
            ) from exc
        if not isinstance(parsed, dict):
            continue
        records.append(cast(dict[str, object], parsed))
    return records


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


# `SEARCH_TOOL_NAMES` (read per host above): #1626 widened it to the web
# tools; #1628 moved it to a leaf module so the installed matcher in
# `setup` derives from the same tuple instead of copying it.


def _is_search_tool_call(
    payload: dict[str, object], host: str = DEFAULT_HOST,
) -> bool:
    return payload.get("tool_name") in SEARCH_TOOL_NAMES_BY_HOST[host]


def _extract_query(payload: dict[str, object]) -> str | None:
    """Lift the search query out of the tool's query field.

    Grep and Glob use `pattern`, WebSearch uses `query`, and WebFetch
    uses `prompt`. Strips regex/glob
    metacharacters by extracting only alphanumeric word tokens, then
    joins the first QUERY_TOKEN_LIMIT with FTS5 ` OR ` to form a query.
    Returns None when no usable tokens are present (pure-glob patterns,
    single-character regexes, etc.) — caller treats None as "skip".
    """
    tool_input = payload.get("tool_input")
    if not isinstance(tool_input, dict):
        return None
    ti = cast(dict[str, object], tool_input)
    # #1626: each search tool names its query differently. Grep and Glob
    # use `pattern`; WebSearch uses `query`; WebFetch carries a `url`
    # plus the `prompt` describing what is wanted from it, and the
    # prompt is the part worth searching memory for — a bare URL
    # tokenises into host fragments that match nothing useful.
    raw: object = None
    is_pattern = False
    for field in ("pattern", "query", "prompt", "file_path", "path"):
        candidate = ti.get(field)
        if isinstance(candidate, str) and candidate.strip():
            raw = candidate
            is_pattern = field in ("pattern", "file_path", "path")
            break
    if not isinstance(raw, str) or not raw.strip():
        return None
    tokens = _query_terms(
        _TOKEN_RE.findall(raw), stopwords=frozenset() if is_pattern else _QUERY_STOPWORDS,
    )
    if not tokens:
        return None
    return " OR ".join(tokens[:QUERY_TOKEN_LIMIT])


# Function words that pass `_TOKEN_RE` (three letters or more) but match
# almost every belief, so an OR query built from them returns noise. A
# WebSearch query or WebFetch prompt is a sentence ("what is the ..."). A Grep
# or Glob pattern is code, where `get` and `from` are identifiers, so it keeps
# them.
_QUERY_STOPWORDS: Final[frozenset[str]] = frozenset({
    "the", "and", "for", "are", "was", "were", "with", "from", "this",
    "that", "these", "those", "what", "which", "who", "whom", "whose",
    "when", "where", "why", "how", "does", "did", "doing", "done", "has",
    "have", "had", "having", "can", "could", "should", "would", "will",
    "shall", "may", "might", "must", "not", "but", "you", "your", "our",
    "their", "they", "them", "its", "his", "her", "him", "she", "about",
    "into", "onto", "over", "than", "then", "there", "here", "also",
    "any", "all", "some", "just", "very", "more", "most", "such", "own",
    "being", "been", "out", "use", "using", "used", "get", "got",
})


def _query_terms(tokens: list[str], *, stopwords: frozenset[str]) -> list[str]:
    """`tokens` with `stopwords` and repeats removed, in first-seen order.

    FTS5 matching is case-insensitive, so "Paper" and "paper" are one term,
    and a repeat would spend one of the `QUERY_TOKEN_LIMIT` slots twice. Each
    term keeps its original case.
    """
    seen: set[str] = set()
    out: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low in stopwords or low in seen:
            continue
        seen.add(low)
        out.append(tok)
    return out


def _belief_line(b: object, locked_ids: "set[str] | frozenset[str]") -> str | None:
    """Render one result line, or None for a belief this lane drops.

    `[{tier}] {id-prefix}: {content}`, newline-flattened and truncated to
    `PER_LINE_CHAR_CAP`. This is the whole of what the lane emits per
    belief -- there is no `<belief …>` element on this path.

    Extracted (#1526) so `_belief_line_cost` charges exactly this, by
    building it. A width transcribed into the cost function instead would
    be a second copy free to drift, and the truncation is not expressible
    as a width at all.
    """
    from aelfrice.models import (  # noqa: PLC0415
        LOCK_TIER_REFERENCE,
        LOCK_USER,
    )
    from aelfrice.lock_manifest import lock_topic as _lock_topic  # noqa: PLC0415

    bid = getattr(b, "id", "") or ""
    content = getattr(b, "content", "") or ""
    if not bid or not content:
        return None
    # #1016-B: a reference-tier lock shows its bounded topic (full
    # text on demand via `aelf locked`), not full content. getattr-based
    # so this stays tolerant of the partial-stub `object` inputs the
    # function already accepts (not the full is_reference_lock helper).
    is_ref = (
        getattr(b, "lock_level", "") == LOCK_USER
        and getattr(b, "lock_tier", "") == LOCK_TIER_REFERENCE
    )
    if is_ref:
        tier = "L0-ref"
        content = _lock_topic(content)
    else:
        tier = "L0" if bid in locked_ids else "L1"
    prefix = bid[:16]
    line = f"[{tier}] {prefix}: {escape_for_hook_block(content)}".replace(
        "\n", " ",
    )
    if len(line) > PER_LINE_CHAR_CAP:
        line = line[: PER_LINE_CHAR_CAP - 3] + "..."
    return line


def _belief_line_cost(b: object) -> int:
    """Pack cost of one belief, in the currency this lane emits (#1526).

    Passed to `retrieve()` as `belief_cost_fn`, because this lane does not
    render the `<belief …>` element `retrieval._belief_tokens` charges. A
    500-character belief costs 138 tokens under that function and emits a
    line of 200 characters -- 51 tokens with its newline -- here, because
    `PER_LINE_CHAR_CAP` truncates it. Charging the element made this lane's
    budget buy less the longer the store's beliefs were, for bytes it never
    emitted.

    Built from `_belief_line`, so the truncation and the escaping are
    charged because they happened, not because a width was transcribed.
    The line's newline is charged as well: `_format_results` joins the
    lines and the block ends with one, so every line carries exactly one.

    `locked_ids` is deliberately not threaded in: the tier label is `[L0]`
    or `[L1]` for every non-reference belief and those are the same width,
    so the tier this function assumes cannot change the count. The
    reference-lock tier `[L0-ref]` is wider and IS detected, off the
    belief's own `lock_tier`. `tests/test_render_cost_1526.py` pins both
    halves of that claim.

    Returns 0 for a belief `_belief_line` drops, which is what it costs:
    the renderer emits no line for it.
    """
    line = _belief_line(b, frozenset())
    if line is None:
        return 0
    return chars_to_tokens(len(line) + 1)


ATTR_CHAR_CAP: Final[int] = 400
"""Longest `query` / `cmd` attribute value the block carries (#1639).

Both come from the agent's own tool call and are otherwise unbounded: a
Grep for a 20,000-character pattern wrote a block of more than 20,000
characters, twice the host's inline limit, with no result line to cut. Truncated before
escaping, and marked, so the block stays under `HOOK_PAYLOAD_CHAR_LIMIT`
whatever the call carries.
"""


def _cap_attr(value: str) -> str:
    if len(value) <= ATTR_CHAR_CAP:
        return value
    return value[: ATTR_CHAR_CAP - 1] + "…"


def _format_results(
    query: str,
    beliefs: list[object],
    locked_ids: set[str],
    *,
    bash_source: tuple[str, str] | None = None,
    suppressed_recent: int = 0,
    latest_fire_idx: int = -1,
) -> str:
    """The block `_format_results_with_ids` renders, without the ids."""
    return _format_results_with_ids(
        query, beliefs, locked_ids, bash_source=bash_source,
        suppressed_recent=suppressed_recent, latest_fire_idx=latest_fire_idx,
    )[0]


def _format_search_attrs(
    query: str,
    bash_source: tuple[str, str] | None,
) -> str:
    """Build escaped XML attributes for `<aelfrice-search ...>`."""
    if bash_source is None:
        return f'query="{escape_attr(_cap_attr(query))}"'
    cmd_name, raw_cmd = bash_source
    return (
        f'query="{escape_attr(_cap_attr(query))}" '
        f'source="bash:{escape_attr(_cap_attr(cmd_name))}" '
        f'cmd="{escape_attr(_cap_attr(raw_cmd))}"'
    )


def _collect_search_lines(
    beliefs: list[object],
    locked_ids: set[str],
) -> tuple[list[str], list[tuple[str, bool]], list[str]]:
    """Render candidate beliefs and collect `(id, is_locked)` and contents."""
    lines: list[str] = []
    line_ids: list[tuple[str, bool]] = []
    line_contents: list[str] = []
    for b in beliefs:
        line = _belief_line(b, locked_ids)
        if line is not None:
            lines.append(line)
            bid = str(getattr(b, "id", "") or "")
            line_ids.append((bid, bid in locked_ids))
            line_contents.append(str(getattr(b, "content", "") or ""))
    return lines, line_ids, line_contents


def _format_empty_search_block(
    attrs: str,
    suppressed_recent: int,
    latest_fire_idx: int,
) -> str:
    """Format `<aelfrice-search ...>` when no belief lines remain."""
    if suppressed_recent > 0:
        turn_attr = (
            f' turn="{latest_fire_idx}"' if latest_fire_idx >= 0 else ""
        )
        return (
            f"<aelfrice-search {attrs}"
            f' note="answer already in prompt context"'
            f' suppressed="{suppressed_recent}"{turn_attr}/>'
        )
    return (
        f'<aelfrice-search {attrs}>'
        f"no matching beliefs in store; the tool result will fill the gap"
        f"</aelfrice-search>"
    )


def _trim_search_context_to_limit(
    query: str,
    lines: list[str],
    line_ids: list[tuple[str, bool]],
    line_contents: list[str],
    assemble: Callable[[list[str], list[str]], str],
) -> tuple[str, list[tuple[str, bool]]]:
    """Shed L1 lines then lowest-relevance locks to fit `HOOK_PAYLOAD_CHAR_LIMIT`."""
    l1_drop = [i for i in range(len(lines) - 1, -1, -1) if not line_ids[i][1]]
    l0_indices = [i for i in range(len(lines)) if line_ids[i][1]]
    lock_pairs = [(line_ids[i][0], line_contents[i]) for i in l0_indices]
    scores = score_lock_relevance(query, lock_pairs)
    # Lowest relevance first, ties broken tail-first (-i).
    l0_drop = sorted(
        l0_indices,
        key=lambda i: (scores.get(line_ids[i][0], 0.0), -i),
    )
    dropped_idx: set[int] = set()
    dropped_locks: list[int] = []
    context = assemble(list(lines), [])
    for idx in (*l1_drop, *l0_drop):
        if len(context) <= HOOK_PAYLOAD_CHAR_LIMIT:
            break
        dropped_idx.add(idx)
        if line_ids[idx][1]:
            dropped_locks.append(idx)
        kept = [lines[i] for i in range(len(lines)) if i not in dropped_idx]
        omitted = [
            line_ids[i][0]
            for i in range(len(lines))
            if i in dropped_idx and line_ids[i][1]
        ]
        context = assemble(kept, omitted)
    # Take cut locks back in priority order (highest relevance first,
    # ties in render order), each only if the block still fits. Never
    # take back an L1 line.
    for idx in reversed(dropped_locks):
        trial_dropped = dropped_idx - {idx}
        trial_kept = [
            lines[i] for i in range(len(lines)) if i not in trial_dropped
        ]
        trial_omitted = [
            line_ids[i][0]
            for i in range(len(lines))
            if i in trial_dropped and line_ids[i][1]
        ]
        trial = assemble(trial_kept, trial_omitted)
        if len(trial) <= HOOK_PAYLOAD_CHAR_LIMIT:
            dropped_idx, context = trial_dropped, trial
    kept_ids = [
        line_ids[i] for i in range(len(lines)) if i not in dropped_idx
    ]
    return context, kept_ids


def _format_results_with_ids(
    query: str,
    beliefs: list[object],
    locked_ids: set[str],
    *,
    bash_source: tuple[str, str] | None = None,
    suppressed_recent: int = 0,
    latest_fire_idx: int = -1,
) -> tuple[str, list[str]]:
    """Render retrieve() output as a flat text block for additionalContext.

    Returns the block and the ids of the beliefs it shows, in order. Since
    #1639 the block can cut lines to fit the host's inline limit, so the
    ids shown are not always the ids passed in, and only the ids shown may
    be recorded as injected.

    Format: "[L0] {id-prefix}: {content}" for locked, "[L1] ..." for
    BM25-ranked. One belief per line, truncated to PER_LINE_CHAR_CAP.

    When `bash_source` is set (v1.5.0 #155 Bash matcher), the
    emitted block carries `source="bash:<cmd>"` and `cmd="<truncated>"`
    attributes so the agent can tell which Bash invocation triggered
    the injection. Default `None` preserves the v1.2.x output shape.

    #740 dedup: when `beliefs` is empty *and* `suppressed_recent > 0`,
    emit a short ``note="answer already in prompt context (turn N)"``
    pointer instead of the full block. When the call is mixed
    (`beliefs` non-empty *and* `suppressed_recent > 0`), append a
    trailing "(N more already in context)" line so the agent knows the
    block has been deduped.
    """
    # Every interpolated value below is attacker-reachable: `query` and
    # `raw_cmd` come from the agent's own tool call, and belief `content`
    # comes from ingested transcript / commit text. Unescaped, any of them
    # can close the attribute or the element and forge a framing tag inside
    # a block the model reads as elevated context. Escape at the boundary.
    attrs = _format_search_attrs(query, bash_source)
    lines, line_ids, line_contents = _collect_search_lines(beliefs, locked_ids)
    if not lines:
        return _format_empty_search_block(
            attrs, suppressed_recent, latest_fire_idx,
        ), []
    trailer = ""
    if suppressed_recent > 0:
        trailer = (
            f"\n({suppressed_recent} more matching belief(s) already in prompt "
            f"context from earlier this session)"
        )

    def assemble(kept: list[str], omitted_locks: list[str]) -> str:
        note = ""
        if omitted_locks:
            note = lock_overflow_line(omitted_locks).rstrip("\n")
        return (
            f'<aelfrice-search {attrs}>aelf search ran on this query before '
            f"the tool fires; results:\n" + "\n".join(kept)
            + f"{trailer}{note}\n"
            # #1646: this arrives beside the tool's result, after the call
            # ran, so it can only guide the next step.
            f"If this answers the question, there is no need to search "
            f"further. Otherwise use the tool's result to fill the gaps."
            f"</aelfrice-search>"
        )

    # #1639 / #2041: the host inlines at most 10,000 characters of a hook's
    # `additionalContext`, and user locks bypass this lane's token budget,
    # so a store of many locks wrote 55,108. Shed L1 lines first (tail-first),
    # then drop locks farthest from `query` (ties tail-first), and name every
    # lock that does not fit rather than dropping it silently.
    context = assemble(list(lines), [])
    if len(context) > HOOK_PAYLOAD_CHAR_LIMIT:
        context, kept_ids = _trim_search_context_to_limit(
            query, lines, line_ids, line_contents, assemble,
        )
    else:
        kept_ids = list(line_ids)
    return context, [bid for bid, _ in kept_ids]


def _format_action_triggers(
    tool_name: str,
    beliefs: list[object],
) -> str:
    """Format action-triggered locks for PreToolUse ``additionalContext``."""
    attrs = f'tool="{escape_attr(_cap_attr(tool_name))}"'
    open_tag = f"<aelfrice-triggers {attrs}>\n"
    close_tag = "\n</aelfrice-triggers>"
    kept: list[str] = []
    used = len(open_tag) + len(close_tag)
    for b in beliefs:
        bid = str(getattr(b, "id", "") or "")
        content = str(getattr(b, "content", "") or "")
        if not bid or not content:
            continue
        prefix = f'<belief id="{escape_attr(bid)}" lock="user">'
        suffix = "</belief>"
        escaped = escape_for_hook_block(content)
        line = prefix + escaped + suffix
        sep = 1 if kept else 0
        if used + sep + len(line) > HOOK_PAYLOAD_CHAR_LIMIT:
            if not kept:
                # Truncate content inside the element so tags remain closed.
                avail = max(
                    0,
                    HOOK_PAYLOAD_CHAR_LIMIT - used - len(prefix) - len(suffix) - 3,
                )
                clipped = escaped[:avail]
                # Avoid splitting an HTML entity (&lt; / &gt;) at the cut.
                amp = clipped.rfind("&")
                if amp != -1 and ";" not in clipped[amp:]:
                    clipped = clipped[:amp]
                kept.append(f"{prefix}{clipped}...{suffix}")
            break
        kept.append(line)
        used += sep + len(line)
    if not kept:
        return ""
    return open_tag + "\n".join(kept) + close_tag


ENV_REINJECT_LOCKS: Final[str] = "AELFRICE_REINJECT_LOCKS"
_REINJECT_LOCKS_KEY: Final[str] = "reinject_locks"
ENV_REINJECT_LOCK_TOKEN_CAP: Final[str] = "AELFRICE_REINJECT_LOCK_TOKEN_CAP"  # noqa: S105 -- env var name, not a credential
_REINJECT_LOCK_TOKEN_CAP_KEY: Final[str] = "reinject_lock_token_cap"  # noqa: S105 -- config key name, not a credential
DEFAULT_REINJECT_LOCK_TOKEN_CAP: Final[int] = 300
_REINJECT_QUERY_CHAR_CAP: Final[int] = 2000

ENV_LOCK_GUARD: Final[str] = "AELFRICE_LOCK_GUARD"
_LOCK_GUARD_KEY: Final[str] = "lock_guard"
LOCK_GUARD_BLOCK: Final[str] = "block"
LOCK_GUARD_WARN: Final[str] = "warn"
LOCK_GUARD_OFF: Final[str] = "off"
DEFAULT_LOCK_GUARD: Final[str] = LOCK_GUARD_BLOCK
_LOCK_GUARD_MODES: Final[dict[str, str]] = {
    "block": LOCK_GUARD_BLOCK,
    "1": LOCK_GUARD_BLOCK,
    "true": LOCK_GUARD_BLOCK,
    "yes": LOCK_GUARD_BLOCK,
    "on": LOCK_GUARD_BLOCK,
    "warn": LOCK_GUARD_WARN,
    "off": LOCK_GUARD_OFF,
    "0": LOCK_GUARD_OFF,
    "false": LOCK_GUARD_OFF,
    "no": LOCK_GUARD_OFF,
}


def resolve_lock_guard_mode(
    *,
    start: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    """Resolve pre-action prohibitive lock guard mode: ``block``, ``warn``, or ``off``.

    Precedence: ``AELFRICE_LOCK_GUARD`` > ``[search_tool_hook] lock_guard`` > ``"block"``.
    """
    env_map = env if env is not None else os.environ
    raw = env_map.get(ENV_LOCK_GUARD)
    if raw is not None:
        mapped = _LOCK_GUARD_MODES.get(raw.strip().lower())
        if mapped is not None:
            return mapped
    val = _read_search_tool_section(start).get(_LOCK_GUARD_KEY)
    if isinstance(val, bool):
        return LOCK_GUARD_BLOCK if val else LOCK_GUARD_OFF
    if isinstance(val, str):
        mapped = _LOCK_GUARD_MODES.get(val.strip().lower())
        if mapped is not None:
            return mapped
    return DEFAULT_LOCK_GUARD


def _log_ignored_exc(context: str, exc: BaseException) -> None:
    """Log a swallowed fail-soft exception at DEBUG without eager logging import."""
    import logging  # noqa: PLC0415

    logging.getLogger(__name__).debug("%s: %s", context, exc)


def _read_search_tool_section(start: Path | None) -> dict[str, object]:
    try:
        from aelfrice.config_discovery import discover_config  # noqa: PLC0415

        candidate = discover_config(start)
    except (OSError, ValueError):
        return {}
    if candidate is None:
        return {}
    try:
        import tomllib  # noqa: PLC0415

        parsed = tomllib.loads(
            candidate.read_bytes().decode("utf-8", errors="replace"),
        )
    except (OSError, Exception):
        return {}
    section = parsed.get(_SEARCH_FIRST_SECTION)
    return cast("dict[str, object]", section) if isinstance(section, dict) else {}


def is_reinject_locks_enabled(
    *,
    start: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Whether Edit/Write/non-search Bash re-sends relevant locks (#1966 C).

    Env (`AELFRICE_REINJECT_LOCKS`) > `.aelfrice.toml`
    `[search_tool_hook] reinject_locks` > `True`.
    """
    env_map = env if env is not None else os.environ
    raw = env_map.get(ENV_REINJECT_LOCKS)
    if raw is not None:
        norm = raw.strip().lower()
        if norm in _ENV_TRUTHY:
            return True
        if norm in _ENV_FALSY:
            return False
    val = _read_search_tool_section(start).get(_REINJECT_LOCKS_KEY)
    if isinstance(val, bool):
        return val
    return True


def reinject_lock_token_cap(
    *,
    start: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> int:
    """Token cap for pre-edit / Bash lock reinjection (#1966 C). Default 300."""
    env_map = env if env is not None else os.environ
    raw = env_map.get(ENV_REINJECT_LOCK_TOKEN_CAP)
    if raw is not None:
        try:
            return max(0, int(raw.strip()))
        except ValueError:
            pass
    val = _read_search_tool_section(start).get(_REINJECT_LOCK_TOKEN_CAP_KEY)
    if isinstance(val, int) and not isinstance(val, bool):
        return max(0, val)
    return DEFAULT_REINJECT_LOCK_TOKEN_CAP


def _extract_action_reinjection_query(
    tool_name: str,
    tool_input: object,
    *,
    shell_tool_name: str,
) -> str:
    """Build a bounded query string from an Edit/Write/Bash tool_input."""
    if not isinstance(tool_input, dict):
        return ""
    ti = cast("dict[str, object]", tool_input)
    parts: list[str] = []
    if tool_name == shell_tool_name:
        for key in ("command", "CommandLine"):
            val = ti.get(key)
            if isinstance(val, str) and val.strip():
                parts.append(val.strip())
    elif tool_name in FILE_EDIT_TOOLS:
        for key in (
            "file_path",
            "path",
            "TargetFile",
            "AbsolutePath",
            "old_string",
            "new_string",
            "content",
            "ReplacementContent",
            "TargetContent",
            "CodeContent",
        ):
            val = ti.get(key)
            if isinstance(val, str) and val.strip():
                parts.append(val.strip())
        edits_obj = ti.get("edits")
        if isinstance(edits_obj, list):
            for entry in cast("list[object]", edits_obj):
                if not isinstance(entry, dict):
                    continue
                ed = cast("dict[str, object]", entry)
                for key in ("old_string", "new_string", "ReplacementContent", "TargetContent"):
                    val = ed.get(key)
                    if isinstance(val, str) and val.strip():
                        parts.append(val.strip())
    joined = " ".join(parts)
    return joined[:_REINJECT_QUERY_CHAR_CAP]


def _select_relevant_unconditional_locks(
    tool_name: str,
    unconditional: Sequence[Belief],
    query: str,
    *,
    token_cap: int,
) -> list[Belief]:
    """Select BM25-relevant unconditional locks within `token_cap`."""
    if not unconditional or not query.strip() or token_cap <= 0:
        return []
    pairs = [(b.id, b.content) for b in unconditional if b.id and b.content]
    if not pairs:
        return []
    scores = score_lock_relevance(query, pairs)
    ranked = sorted(
        (
            (scores.get(b.id, 0.0), idx, b)
            for idx, b in enumerate(unconditional)
            if scores.get(b.id, 0.0) > 0.0
        ),
        key=lambda item: (-item[0], item[1]),
    )
    if not ranked:
        return []
    attrs = f'tool="{escape_attr(_cap_attr(tool_name))}"'
    wrapper = f"<aelfrice-triggers {attrs}>\n\n</aelfrice-triggers>"
    used = chars_to_tokens(len(wrapper))
    selected: list[Belief] = []
    for _score, _idx, b in ranked:
        line = (
            f'<belief id="{escape_attr(b.id)}" lock="user">'
            f"{escape_for_hook_block(b.content)}</belief>"
        )
        cost = chars_to_tokens(len(line) + 1)
        if used + cost > token_cap:
            continue
        selected.append(b)
        used += cost
    return selected


def _emit_action_triggers_only(
    payload: dict[str, object],
    stdout: IO[str],
    stderr: IO[str] | None = None,
    *,
    host: str = DEFAULT_HOST,
) -> None:
    """Emit matching action-triggered locks (and relevant locks on edits/Bash).

    Opens the repository and user stores read-only (no DDL, no migrations,
    no write lock) and does not import ``session_ring`` or ``retrieval``
    so non-search Bash calls keep their light import graph (#1522).
    """
    tool_obj = payload.get("tool_name")
    if not isinstance(tool_obj, str) or not tool_obj.strip():
        return
    tool_name = tool_obj.strip()
    cwd_obj = payload.get("cwd")
    payload_cwd = Path(cwd_obj) if isinstance(cwd_obj, str) and cwd_obj else None
    try:
        import sqlite3  # noqa: PLC0415

        from aelfrice.db_paths import (  # noqa: PLC0415
            check_database_header,
            db_path,
            store_file_present,
        )
        from aelfrice.lock_triggers import (  # noqa: PLC0415
            LockTrigger,
            dedup_rules_once,
            lock_fires_on_action,
        )
        from aelfrice.store import (  # noqa: PLC0415
            MemoryStore,
            ReadOnlyStoreUnavailable,
        )
        from aelfrice.user_locks import (  # noqa: PLC0415
            USER_STORE_BUSY_TIMEOUT_MS,
            merge_lock_sets,
            read_user_locks,
        )
    except ImportError:
        return

    p = db_path()
    now_iso = datetime.now(timezone.utc).isoformat()
    user_locks = read_user_locks(
        str(p), now=now_iso, stderr=stderr, project_dir=payload_cwd,
    )
    repo_locks = []
    if str(p) != ":memory:" and store_file_present(p):
        try:
            check_database_header(p)
            store = MemoryStore(
                str(p),
                project_context_default="",
                read_only=True,
                busy_timeout_ms=USER_STORE_BUSY_TIMEOUT_MS,
            )
            try:
                repo_locks = [
                    b
                    for b in store.list_locked_beliefs()
                    if b.lock_expires_at is None or b.lock_expires_at > now_iso
                ]
            finally:
                store.close()
        except (sqlite3.Error, OSError, ReadOnlyStoreUnavailable):
            repo_locks = []
    if not repo_locks and not user_locks:
        return
    all_locked = merge_lock_sets(repo_locks, user_locks)
    triggered = [
        b
        for b in all_locked
        if LockTrigger.from_json(getattr(b, "lock_trigger", None)) is not None
        and lock_fires_on_action(b.lock_trigger, payload)
    ]
    reinjected: list[Belief] = []
    shell_name = SHELL_TOOL_NAME_BY_HOST[host]
    if tool_name in FILE_EDIT_TOOLS or tool_name == shell_name:
        cwd_obj = payload.get("cwd")
        start_dir = (
            Path(cwd_obj) if isinstance(cwd_obj, str) and cwd_obj.strip() else None
        )
        if is_reinject_locks_enabled(start=start_dir):
            cap = reinject_lock_token_cap(start=start_dir)
            query = _extract_action_reinjection_query(
                tool_name, payload.get("tool_input"), shell_tool_name=shell_name,
            )
            unconditional = [
                b
                for b in all_locked
                if LockTrigger.from_json(getattr(b, "lock_trigger", None)) is None
            ]
            reinjected = _select_relevant_unconditional_locks(
                tool_name, unconditional, query, token_cap=cap,
            )
    matched = [*triggered, *reinjected]
    if not matched:
        return
    deduped = dedup_rules_once(matched)
    context = _format_action_triggers(tool_name, list(deduped))
    if context:
        _emit(stdout, context)


def _emit(
    stdout: IO[str],
    context: str,
    *,
    deny_reason: str | None = None,
) -> None:
    hook_specific: dict[str, object] = {
        "hookEventName": "PreToolUse",
        "additionalContext": context,
    }
    if deny_reason:
        hook_specific["permissionDecision"] = "deny"
        hook_specific["permissionDecisionReason"] = deny_reason
    payload = {"hookSpecificOutput": hook_specific}
    stdout.write(json.dumps(payload))


ENV_SEARCH_FIRST: Final[str] = "AELFRICE_SEARCH_FIRST"
_SEARCH_FIRST_SECTION: Final[str] = "search_tool_hook"
_SEARCH_FIRST_KEY: Final[str] = "search_first"
_ENV_TRUTHY: Final[frozenset[str]] = frozenset({"1", "true", "yes", "on"})
_ENV_FALSY: Final[frozenset[str]] = frozenset({"0", "false", "no", "off"})


def _read_search_first_toml(start: Path | None) -> bool | None:
    try:
        from aelfrice.config_discovery import discover_config  # noqa: PLC0415

        candidate = discover_config(start)
    except (OSError, ValueError):
        return None
    if candidate is None:
        return None
    try:
        import tomllib  # noqa: PLC0415

        parsed = tomllib.loads(
            candidate.read_bytes().decode("utf-8", errors="replace"),
        )
    except (OSError, Exception):
        return None
    section = parsed.get(_SEARCH_FIRST_SECTION)
    if not isinstance(section, dict):
        return None
    val = cast(dict[str, object], section).get(_SEARCH_FIRST_KEY)
    return val if isinstance(val, bool) else None


def is_search_first_enabled(
    *,
    start: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Whether PreToolUse search tools deny once on unshown memory hits (#2135).

    Env (`AELFRICE_SEARCH_FIRST`) > `.aelfrice.toml`
    `[search_tool_hook] search_first` > `True`.
    """
    env_map = env if env is not None else os.environ
    raw = env_map.get(ENV_SEARCH_FIRST)
    if raw is not None:
        norm = raw.strip().lower()
        if norm in _ENV_TRUTHY:
            return True
        if norm in _ENV_FALSY:
            return False
    toml_val = _read_search_first_toml(start)
    if toml_val is not None:
        return toml_val
    return True


def _search_first_deny_reason(tool_name: str, shown_count: int) -> str:
    return (
        f"aelfrice memory already holds {shown_count} matching belief(s) "
        f"shown in additionalContext; retry {tool_name} only if the tool "
        f"result is still needed."
    )


def _resolve_search_request(
    payload: dict[str, object],
    stdout: IO[str],
    stderr: IO[str] | None,
    *,
    host: str,
    session_id: str | None,
) -> tuple[str, tuple[str, str] | None, float | None] | None:
    """Resolve `(query, bash_source, t0)` or emit action triggers and return `None`."""
    if _is_search_tool_call(payload, host):
        feature_sites.ran("H06")
        query = _extract_query(payload)
        if query is None:
            _emit_action_triggers_only(payload, stdout, stderr, host=host)
            return None
        return query, None, None
    if payload.get("tool_name") == SHELL_TOOL_NAME_BY_HOST[host]:
        feature_sites.ran("H07")
        t0 = time.perf_counter()
        # Extraction first, cap second (#1522): see `_extract_bash_query` vs
        # `_bash_fire_cap_reached` ordering invariant in tests.
        bash_extracted = _extract_bash_query(payload, host)
        if bash_extracted is None or _bash_fire_cap_reached(session_id):
            _emit_action_triggers_only(payload, stdout, stderr, host=host)
            return None
        query, cmd_name, raw_cmd = bash_extracted
        _record_bash_fire(session_id)
        return query, (cmd_name, raw_cmd), t0
    _emit_action_triggers_only(payload, stdout, stderr, host=host)
    return None


def _dedup_search_beliefs(
    session_id: str | None,
    beliefs: list[object],
    locked_ids: set[str],
    stderr: IO[str] | None,
) -> tuple[list[object], int, int, list[str], set[str]]:
    """Apply session-ring and same-prompt dedup to retrieved beliefs."""
    suppressed_recent = 0
    latest_fire_idx = -1
    new_ids: list[str] = []
    retry_keys: set[str] = set()
    try:
        from aelfrice.session_ring import (  # noqa: PLC0415
            filter_against_ring as _ring_filter,
            read_search_first_state as _read_sf_state,
        )
        filter_result = _ring_filter(
            session_id, list(beliefs), locked_ids=locked_ids, stderr=stderr,
        )
        beliefs = filter_result.new_beliefs
        suppressed_recent = len(filter_result.recent_ids)
        latest_fire_idx = filter_result.latest_fire_idx
        sf_state = _read_sf_state(session_id)
        seen_this_prompt = cast("set[str]", sf_state.get("seen_ids", set()))
        retry_keys = cast("set[str]", sf_state.get("retry_keys", set()))
        if seen_this_prompt:
            remaining: list[object] = []
            for b in beliefs:
                bid = getattr(b, "id", "")
                if isinstance(bid, str) and bid in seen_this_prompt:
                    suppressed_recent += 1
                else:
                    remaining.append(b)
            beliefs = remaining
        new_ids = [
            getattr(b, "id", "") for b in beliefs if getattr(b, "id", None)
        ]
    except Exception as exc:
        _log_ignored_exc("search-tool dedup failed", exc)
    return beliefs, suppressed_recent, latest_fire_idx, new_ids, retry_keys


@dataclass(frozen=True)
class _BashSearchTelemetry:
    """Payload for Bash-matcher search telemetry."""

    db_file: Path
    session_id: str | None
    command: str
    query: str
    t0: float
    shown_ids: list[str]
    locked_ids: set[str]
    stderr: IO[str] | None


def _record_bash_search_telemetry(event: _BashSearchTelemetry) -> None:
    """Append Bash-matcher telemetry using post-trim `shown_ids`."""
    latency_ms = (time.perf_counter() - event.t0) * 1000.0
    n_l0 = sum(1 for bid in event.shown_ids if bid in event.locked_ids)
    n_l1 = len(event.shown_ids) - n_l0
    _append_telemetry(
        telemetry_path_for_db(event.db_file),
        session_id=event.session_id,
        command=event.command,
        query=event.query,
        latency_ms=latency_ms,
        injected_l1=n_l1,
        injected_l0=n_l0,
        stderr=event.stderr,
    )


def _do_search(
    payload: dict[str, object],
    stdout: IO[str],
    stderr: IO[str] | None = None,
    *,
    host: str = DEFAULT_HOST,
) -> None:
    """Core hook body. Returns silently on any non-budget failure.

    Lazy imports keep the cold-start path light: the hook does not pay
    for `aelfrice.store` / `aelfrice.retrieval` import cost on tool
    calls whose tool is not in `SEARCH_TOOL_NAMES`, or on queries that
    have no extractable tokens.
    """
    session_obj = payload.get("session_id")
    session_id = session_obj if isinstance(session_obj, str) else None
    resolved = _resolve_search_request(
        payload, stdout, stderr, host=host, session_id=session_id,
    )
    if resolved is None:
        return
    query, bash_source, t0 = resolved

    # Lazy imports: cold-start cost is paid only when we actually search.
    # Guard against stale installs missing a runtime dep (issue #236).
    try:
        from aelfrice.db_paths import db_path  # noqa: PLC0415
        from aelfrice.retrieval import retrieve  # noqa: PLC0415
        from aelfrice.store import MemoryStore  # noqa: PLC0415
    except ImportError as _ie:
        missing = getattr(_ie, "name", None) or str(_ie)
        import sys as _sys  # noqa: PLC0415
        print(
            f"aelf-hook: install incomplete (missing {missing}); skipping",
            file=_sys.stderr,
        )
        return

    p = db_path()
    if str(p) != ":memory:" and not p.exists():
        _emit(stdout, _format_results(query, [], set(), bash_source=bash_source))
        if bash_source is not None and t0 is not None:
            _record_bash_search_telemetry(_BashSearchTelemetry(
                db_file=p,
                session_id=session_id,
                command=bash_source[0],
                query=query,
                t0=t0,
                shown_ids=[],
                locked_ids=set(),
                stderr=stderr,
            ))
        return

    token_budget = BASH_INJECTED_TOKEN_BUDGET if bash_source else INJECTED_TOKEN_BUDGET
    l1_limit = BASH_INJECTED_L1_LIMIT if bash_source else INJECTED_L1_LIMIT
    store = MemoryStore(str(p))
    feature_sites.join_store()
    cwd_obj = payload.get("cwd")
    payload_cwd = Path(cwd_obj) if isinstance(cwd_obj, str) and cwd_obj else None
    try:
        from aelfrice.user_locks import (  # noqa: PLC0415
            merge_lock_sets,
            read_user_locks,
        )
        user_locks = read_user_locks(
            store.db_path, stderr=stderr, project_dir=payload_cwd,
        )
        locked = merge_lock_sets(store.list_locked_beliefs(), user_locks)
        locked_ids = {b.id for b in locked}
        beliefs = retrieve(
            store,
            query,
            token_budget=token_budget,
            l1_limit=l1_limit,
            manifest_reference_locks=True,
            belief_cost_fn=_belief_line_cost,
            user_locks=user_locks,
            trigger_prompt="",
            action_payload=payload,
        )
    finally:
        store.close()

    beliefs, suppressed_recent, latest_fire_idx, new_ids, retry_keys = (
        _dedup_search_beliefs(session_id, list(beliefs), locked_ids, stderr)
    )
    from aelfrice.lock_triggers import dedup_rules_once  # noqa: PLC0415

    beliefs = dedup_rules_once(beliefs)
    context, shown_ids = _format_results_with_ids(
        query, beliefs, locked_ids, bash_source=bash_source,
        suppressed_recent=suppressed_recent,
        latest_fire_idx=latest_fire_idx,
    )
    deny_reason: str | None = None
    tool_label = str(payload.get("tool_name") or "search tool")
    retry_key = f"{tool_label}:{query}"
    if (
        shown_ids
        and session_id
        and retry_key not in retry_keys
        and is_search_first_enabled()
    ):
        try:
            from aelfrice.session_ring import (  # noqa: PLC0415
                record_search_first_retry as _record_sf_retry,
            )
            if _record_sf_retry(
                session_id, retry_key, shown_ids, stderr=stderr,
            ):
                deny_reason = _search_first_deny_reason(tool_label, len(shown_ids))
        except Exception as exc:
            _log_ignored_exc("search-first retry record failed", exc)
    _emit(stdout, context, deny_reason=deny_reason)
    if bash_source is None and shown_ids:
        feature_sites.delivered("H06")
    shown = set(shown_ids)
    new_ids = [bid for bid in new_ids if bid in shown]
    if new_ids:
        try:
            from aelfrice.session_ring import (  # noqa: PLC0415
                append_ids as _ring_append_ids,
            )
            _ring_append_ids(
                session_id, new_ids, locked_ids=locked_ids, stderr=stderr,
            )
        except Exception as exc:
            _log_ignored_exc("session ring append failed", exc)
    if bash_source is not None and t0 is not None:
        _record_bash_search_telemetry(_BashSearchTelemetry(
            db_file=p,
            session_id=session_id,
            command=bash_source[0],
            query=query,
            t0=t0,
            shown_ids=shown_ids,
            locked_ids=locked_ids,
            stderr=stderr,
        ))


def _filter_active_locks_for_action(
    active_locked: Sequence[Belief],
    payload: Mapping[str, object],
) -> list[Belief]:
    """Keep unconditional locks and triggered locks whose action trigger matches.

    Lazily imports ``lock_triggers`` only when at least one lock carries a
    trigger so stores without triggered locks keep the light import graph.
    """
    if not any(getattr(b, "lock_trigger", None) for b in active_locked):
        return list(active_locked)
    from aelfrice.lock_triggers import lock_fires_on_action  # noqa: PLC0415

    return [
        b
        for b in active_locked
        if lock_fires_on_action(getattr(b, "lock_trigger", None), payload)
    ]


def _load_active_locks_for_action(
    payload: Mapping[str, object],
    payload_cwd: Path | None,
    stderr: IO[str],
) -> list[Belief]:
    """Load unexpired, action-active repo and user locks (filter before merge)."""
    try:
        from aelfrice.db_paths import db_path  # noqa: PLC0415
        from aelfrice.store import MemoryStore  # noqa: PLC0415
        from aelfrice.user_locks import (  # noqa: PLC0415
            merge_lock_sets,
            read_user_locks,
        )
    except ImportError:
        return []
    try:
        p = db_path()
    except Exception:
        return []
    repo_locks: list[Belief] = []
    if str(p) != ":memory:" and p.exists():
        try:
            store = MemoryStore(str(p), read_only=True)
            try:
                repo_locks = store.list_locked_beliefs()
            finally:
                store.close()
        except Exception as exc:
            stderr.write(
                f"aelfrice: repo lock read failed (checking user locks): {exc}\n"
            )
    try:
        user_locks = (
            read_user_locks(str(p), stderr=stderr, project_dir=payload_cwd)
            if str(p) != ":memory:"
            else []
        )
    except Exception:
        user_locks = []
    if not repo_locks and not user_locks:
        return []
    now_iso = datetime.now(timezone.utc).isoformat()
    active_repo = _filter_active_locks_for_action(
        [
            b for b in repo_locks
            if b.lock_expires_at is None or b.lock_expires_at > now_iso
        ],
        payload,
    )
    active_user = _filter_active_locks_for_action(
        [
            b for b in user_locks
            if b.lock_expires_at is None or b.lock_expires_at > now_iso
        ],
        payload,
    )
    return merge_lock_sets(active_repo, active_user)


def _check_action_lock_violation_reason(
    payload: dict[str, object],
    stderr: IO[str],
    *,
    host: str = DEFAULT_HOST,
) -> str | None:
    """Return block reason when a PreToolUse tool call breaks an active user lock (#2041).

    Pure-stdlib pre-check runs first so read-only / search calls return None
    without importing `db_paths` / `store` / `user_locks` or opening the DB.
    Fail-open (returns None) on missing store, unsupported tool input, or
    import/database errors. Never imports `aelfrice.session_ring`.
    """
    tool_name = payload.get("tool_name")
    tool_input = payload.get("tool_input")
    if not isinstance(tool_name, str) or not isinstance(tool_input, dict):
        return None
    ti = cast(dict[str, object], tool_input)
    shell_name = SHELL_TOOL_NAME_BY_HOST[host]
    if not is_actionable_tool_call(
        tool_name=tool_name, tool_input=ti, shell_tool_name=shell_name,
    ):
        return None
    cwd_obj = payload.get("cwd")
    cwd_str = cwd_obj if isinstance(cwd_obj, str) and cwd_obj.strip() else None
    payload_cwd = Path(cwd_str) if cwd_str is not None else None
    if resolve_lock_guard_mode(start=payload_cwd) == LOCK_GUARD_OFF:
        return None
    active_locked = _load_active_locks_for_action(payload, payload_cwd, stderr)
    if not active_locked:
        return None
    hit = check_lock_violation(
        [(b.id, b.content) for b in active_locked],
        tool_name=tool_name,
        tool_input=ti,
        shell_tool_name=shell_name,
        cwd=cwd_str,
    )
    if hit is None:
        return None
    bid, content = hit
    return f"aelfrice: blocked {tool_name} call; breaks user lock {bid}: {content}"


def _format_lock_warning_context(reason: str) -> str:
    warn_text = reason.replace("aelfrice: blocked ", "aelfrice: warning for ", 1)
    return (
        f"<aelfrice-lock-warning>{escape_for_hook_block(warn_text)}"
        "</aelfrice-lock-warning>"
    )


def _merge_pre_tool_warning(raw_output: str, warning_block: str) -> str:
    """Merge a warn-mode lock warning into one valid Claude/Codex PreToolUse JSON object."""
    if not raw_output.strip():
        buf = io.StringIO()
        _emit(buf, warning_block)
        return buf.getvalue()
    try:
        parsed = json.loads(raw_output)
    except json.JSONDecodeError:
        return raw_output
    if isinstance(parsed, dict):
        parsed_dict = cast(dict[str, object], parsed)
        hs = parsed_dict.get("hookSpecificOutput")
        if isinstance(hs, dict):
            hs_dict = cast(dict[str, object], hs)
            existing = hs_dict.get("additionalContext")
            if isinstance(existing, str) and existing.strip():
                hs_dict["additionalContext"] = f"{warning_block}\n{existing}"
            else:
                hs_dict["additionalContext"] = warning_block
            return json.dumps(parsed_dict)
    return raw_output


_LAST_LOCK_WARNING: Final[ContextVar[str | None]] = ContextVar(
    "aelfrice_last_lock_warning", default=None,
)


def _check_action_lock_violation(
    payload: dict[str, object],
    stderr: IO[str],
    *,
    host: str = DEFAULT_HOST,
) -> int:
    """Exit 2 when a PreToolUse tool call breaks an active user lock (#2041)."""
    _LAST_LOCK_WARNING.set(None)
    cwd_obj = payload.get("cwd")
    start_dir = Path(cwd_obj) if isinstance(cwd_obj, str) and cwd_obj.strip() else None
    mode = resolve_lock_guard_mode(start=start_dir)
    if mode == LOCK_GUARD_OFF:
        return 0
    reason = _check_action_lock_violation_reason(payload, stderr, host=host)
    if reason is None:
        return 0
    if mode == LOCK_GUARD_WARN:
        stderr.write(
            f"{reason.replace('aelfrice: blocked ', 'aelfrice: warning for ', 1)}\n"
        )
        _LAST_LOCK_WARNING.set(_format_lock_warning_context(reason))
        return 0
    stderr.write(f"{reason}\n")
    return 2


def _extract_pre_tool_result(raw_output: str) -> tuple[str, str]:
    if not raw_output.strip():
        return "allow", ""
    try:
        parsed = json.loads(raw_output)
    except json.JSONDecodeError:
        return "allow", raw_output.strip()
    if isinstance(parsed, dict):
        hs = cast(dict[str, object], parsed).get("hookSpecificOutput")
        if isinstance(hs, dict):
            hs_dict = cast(dict[str, object], hs)
            raw_dec = hs_dict.get("permissionDecision")
            decision = raw_dec if isinstance(raw_dec, str) and raw_dec else "allow"
            ctx = hs_dict.get("additionalContext") or hs_dict.get("permissionDecisionReason")
            if isinstance(ctx, str):
                return decision, ctx
    return "allow", ""


def _run_antigravity_pre_tool_use(
    payload: dict[str, object],
    stdout: IO[str],
    stderr: IO[str],
) -> int:
    cwd_obj = payload.get("cwd")
    start_dir = Path(cwd_obj) if isinstance(cwd_obj, str) and cwd_obj.strip() else None
    mode = resolve_lock_guard_mode(start=start_dir)
    warning_block = ""
    if mode != LOCK_GUARD_OFF:
        reason = _check_action_lock_violation_reason(
            payload, stderr, host=ANTIGRAVITY_HOST,
        )
        if reason is not None:
            if mode == LOCK_GUARD_WARN:
                warn_text = reason.replace(
                    "aelfrice: blocked ", "aelfrice: warning for ", 1,
                )
                stderr.write(f"{warn_text}\n")
                warning_block = _format_lock_warning_context(reason)
            else:
                stderr.write(f"{reason}\n")
                stdout.write(
                    json.dumps(format_antigravity_pre_tool_use("deny", reason)) + "\n"
                )
                return 0
    buf = io.StringIO()
    _do_search(payload, buf, stderr=stderr, host=ANTIGRAVITY_HOST)
    decision, context = _extract_pre_tool_result(buf.getvalue())
    if warning_block:
        context = f"{warning_block}\n{context}" if context else warning_block
    stdout.write(
        json.dumps(format_antigravity_pre_tool_use(decision, context)) + "\n"
    )
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    stdin: IO[str] | None = None,
    stdout: IO[str] | None = None,
    stderr: IO[str] | None = None,
    host: str | None = None,
) -> int:
    """Hook entry point. Returns 2 if a tool call breaks a lock, else 0.

    `host` selects the tool names and output shape the payload is read with
    (#1812). When omitted, `--host` is parsed from `argv` (or `sys.argv[1:]`
    on console script runs), defaulting to `DEFAULT_HOST`.
    """
    host = resolve_hook_host(argv, stdin=stdin, host=host)
    sin = stdin if stdin is not None else sys.stdin
    sout = stdout if stdout is not None else sys.stdout
    serr = stderr if stderr is not None else sys.stderr
    ensure_utf8_streams((sout, serr))
    from aelfrice.config_discovery import hook_workspace  # noqa: PLC0415

    workspace_token = None
    try:
        payload = _read_payload(sin, serr, host=host)
        if payload is None:
            if host == ANTIGRAVITY_HOST:
                sout.write(
                    json.dumps(format_antigravity_pre_tool_use("allow")) + "\n"
                )
            return 0
        if stdin is None:
            # Stage 0: the console script's run, not an in-process call.
            feature_sites.begin_payload_hook("K05", payload)
        if host == ANTIGRAVITY_HOST:
            cwd = payload.get("cwd")
            if isinstance(cwd, str) and cwd:
                workspace_token = hook_workspace.set(Path(cwd))
            return _run_antigravity_pre_tool_use(payload, sout, serr)
        rc = _check_action_lock_violation(payload, serr, host=host)
        if rc != 0:
            return rc
        warning_block = _LAST_LOCK_WARNING.get()
        if warning_block:
            buf = io.StringIO()
            _do_search(payload, buf, stderr=serr, host=host)
            sout.write(_merge_pre_tool_warning(buf.getvalue(), warning_block))
        else:
            _do_search(payload, sout, stderr=serr, host=host)
    except Exception:  # non-blocking: surface but never raise
        traceback.print_exc(file=serr)
        if host == ANTIGRAVITY_HOST:
            sout.write(
                json.dumps(format_antigravity_pre_tool_use("allow")) + "\n"
            )
    finally:
        _LAST_LOCK_WARNING.set(None)
        feature_sites.finish()
        if workspace_token is not None:
            hook_workspace.reset(workspace_token)
    return 0


if __name__ == "__main__":
    sys.exit(main())
