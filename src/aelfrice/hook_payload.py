"""The whole-output bound every aelfrice hook fire shares (#1639).

A leaf module on purpose. The PreToolUse search hook and the
UserPromptSubmit and SessionStart hooks all charge their output against
this bound and name the locks it cuts with the same line. The search
hook importing them from `aelfrice.hook` closed an import cycle (CodeQL
py/cyclic-import), so both hooks import from here. This is not a
latency change: a search-hook fire loads `aelfrice.hook` through other
imports either way, measured on 2026-09-30.

The render-time escapers live here for the same reason (#1631). The
search hook and `aelfrice.provenance_render` imported them from
`aelfrice.hook`, and both of those imports closed a cycle through `hook`.
They are pure string substitution with no hook state, so they belong with
the other things every hook fire's output shares. `aelfrice.hook` still
binds them under their old private names. Check the cycles with
`scripts/import_cycles.py`.

The host's prompt id lives here too (#1954). The retrieval hook and the
transcript logger both read it as the turn id, and the logger must not
import `aelfrice.hook`.
"""
from __future__ import annotations

import json
import math
import posixpath
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Final, cast

_CLAUDE_HOST: Final[str] = "claude"
_ANTIGRAVITY_HOST: Final[str] = "antigravity"

HOOK_PAYLOAD_CHAR_LIMIT: Final[int] = 9_500
"""Characters one hook fire may write to stdout in total (#1639).

The host inlines at most 10,000 characters of a hook's output. Anything
longer is saved to a file and replaced in the model's context by a
2,000-character preview and the file's path
(https://code.claude.com/docs/en/hooks.md). A block over that limit is
therefore not a large injection but a small one: the model reads the
first 2,000 characters and nothing after them unless it opens the file.
Measured on transcripts before this constant existed, 41% of aelfrice
hook outputs were saved rather than inlined, and of the saved ones that
carried user locks, 46% lost at least one lock from the preview.

The limit is 9,500, not 10,000, by operator ruling: 5% headroom for the
host's framing. It is counted in characters with `len()`, as the host's
documentation states its limit, not in estimated tokens. Whether the host
counts code points or UTF-16 units is not documented; the headroom covers
the difference for text that is mostly outside the astral planes.

This is the payload-wide bound #1560 ruled out. #1639 reopened that
ruling for this one change, because the host's cap applies to a fire's
whole stdout and a set of per-block bounds cannot guarantee a sum.
`HOOK_BLOCK_TOKEN_CEILING` and every per-block bound still hold; this
constant sits outside them. It does not add a shed order: the memory
envelope gets whatever room the fire's other blocks leave, and
`enforce_block_ceiling` trims to that room in the order it already uses.
The one new behaviour is what happens when the user locks alone do not
fit, described on `_choose_locks_for_room`.
"""

LOCK_POINTER_ID_CAP: Final[int] = 20
"""Most lock ids the #1639 overflow line names before it says "and N more".

Every omitted id is named when there are this many or fewer. Past it, the
line names the first ones and counts the rest, because on a store of
hundreds of locks the full list alone would fill the limit and leave no
room for a single lock to be shown.
"""

LOCK_POINTER_ID_CHARS: Final[int] = 40
"""Longest id the overflow line prints whole (#1639). Store ids are 16
characters; one longer than this is shown cut, so no id can make the line
itself outgrow the room it is priced into."""


def lock_overflow_line(omitted: list[str]) -> str:
    """The #1639 line that names user locks the block cut.

    The payload bound cuts them, and so does the #1944 user-lock share,
    so the line says they did not fit the output space, which covers
    both. "space" keeps the line the length "limit" gave it, which the
    published `scripts/measure_block_ceiling.py` figures are priced at.
    """
    named = [
        b if len(b) <= LOCK_POINTER_ID_CHARS
        else b[:LOCK_POINTER_ID_CHARS - 1] + "…"
        for b in omitted[:LOCK_POINTER_ID_CAP]
    ]
    more = len(omitted) - len(named)
    ids = ", ".join(named) + (f", and {more} more" if more else "")
    return (
        f"\naelfrice: {len(omitted)} user lock(s) did not fit this hook's "
        f"output space and are not shown in full here: {ids}. Run "
        f"`aelf locked` to read "
        "every lock.\n"
    )


def escape_for_hook_block(content: str) -> str:
    """Entity-escape every angle bracket in belief content at render time.

    Pure string substitution — no XML/HTML parser. Called once per belief
    from `_format_hits` and `_format_baseline_hits`.

    This was a closed blocklist of framing tags (#280). A blocklist cannot
    hold: it omitted the two tags that carry the *trust* semantics —
    `<locked>` and `<core>` — and `str.replace` is case-sensitive, so
    `</CORE><LOCKED>` passed through untouched. Stored content that reaches
    the `<core>` section could therefore close its own element and re-open
    inside the user-locked tier, which the framing header presents to the
    model as the user's standing instructions. Ingested transcript and
    commit text is attacker-reachable, so this is a privilege boundary, not
    a cosmetic one.

    Escaping every `<` / `>` is the only form that does not require the
    escaper to know the emitter's full tag vocabulary. Content is unchanged
    in the store; this is render-time only.
    """
    return content.replace("<", "&lt;").replace(">", "&gt;")


def escape_attr(value: str) -> str:
    """Escape a string for use inside a double-quoted XML attribute."""
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


PROMPT_ID_KEY: Final[str] = "prompt_id"
"""The payload field that names the user prompt being processed (#1954).

`aelf-hook` and `aelf-transcript-logger` run as separate processes on one
UserPromptSubmit, and each used to mint its own random turn id, so
`injection_events.turn_id` never equalled the logged turn's `turn_id`.
The host sends this field on its UserPromptSubmit, Stop and PostToolUse
payloads: "UUID identifying the user prompt currently being processed"
(https://code.claude.com/docs/en/hooks, common input fields). When a
payload carries a valid one, both writers use it as the turn id, so the
two records join exactly. When it is absent or invalid, each writer mints
its own id as before. There is no content-key fallback: on the measured
turn logs, most records shared their text with another record of the same
session.
"""

PROMPT_ID_MAX_CHARS: Final[int] = 128
"""Longest `prompt_id` accepted as a turn id (#1954).

The host sends a UUID, 36 characters. The bound keeps a malformed value
from writing an unbounded string into every turn line and every
`injection_events` row; a longer value counts as absent.
"""


_PROMPT_ID_RE: Final[re.Pattern[str]] = re.compile(
    r"[0-9A-Za-z_-]{1,%d}" % PROMPT_ID_MAX_CHARS,
)
"""A usable `prompt_id`: ASCII letters, digits, `_` and `-` only.

An allowlist, so a value the writers can't store never gets through. A
lone surrogate passed a deny list of control characters, and then the
logger's UTF-8 write raised and lost the user line, and the hook lost its
whole `injection_events` batch. Padding and non-ASCII letters are refused
the same way.
"""


def payload_prompt_id(payload: Mapping[str, object]) -> str | None:
    """The payload's `prompt_id` when it is usable as a turn id, else None.

    Usable means a string of 1 to `PROMPT_ID_MAX_CHARS` ASCII letters,
    digits, `_` or `-`. Any other value, including a missing key, reads as
    absent, and the caller mints its own id.
    """
    value = payload.get(PROMPT_ID_KEY)
    if not isinstance(value, str):
        return None
    if _PROMPT_ID_RE.fullmatch(value) is None:
        return None
    return value


# ---------------------------------------------------------------------------
# Lock relevance ranking on overflow & before-action lock blocking (#2041)
# ---------------------------------------------------------------------------

_RELEVANCE_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"[a-z0-9]{2,}")

_RELEVANCE_STOPWORDS: Final[frozenset[str]] = frozenset({
    "a", "an", "and", "any", "are", "as", "at", "be", "been", "being", "but",
    "by", "can", "could", "did", "do", "does", "for", "from", "had", "has",
    "have", "he", "her", "here", "his", "how", "if", "in", "into", "is", "it",
    "its", "may", "might", "must", "my", "no", "not", "of", "on", "onto",
    "or", "our", "out", "over", "shall", "she", "should", "so", "some",
    "such", "than", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "those", "to", "too", "very", "was", "we", "were",
    "what", "when", "where", "which", "who", "why", "will", "with", "would",
    "you", "your",
})


def relevance_tokens(text: str) -> list[str]:
    """Tokenize *text* into lowercase alphanumeric terms, dropping stopwords."""
    raw = _RELEVANCE_TOKEN_RE.findall(text.lower())
    filtered = [tok for tok in raw if tok not in _RELEVANCE_STOPWORDS]
    return filtered if filtered else raw


def score_lock_relevance(
    query: str, locks: Sequence[tuple[str, str]],
) -> dict[str, float]:
    """Score each `(lock_id, lock_text)` against *query* with BM25.

    Pure stdlib so leaf hook modules never load numpy/scipy. Empty queries
    or queries with no overlapping terms yield 0.0 for every lock.
    """
    if not locks:
        return {}
    scores: dict[str, float] = {bid: 0.0 for bid, _ in locks}
    q_tokens = relevance_tokens(query)
    if not q_tokens:
        return scores

    docs: list[tuple[str, list[str]]] = []
    seen: set[str] = set()
    df: Counter[str] = Counter()
    total_len = 0
    for bid, text in locks:
        if bid in seen:
            continue
        seen.add(bid)
        toks = relevance_tokens(text)
        docs.append((bid, toks))
        total_len += len(toks)
        for tok in set(toks):
            df[tok] += 1

    if not docs or total_len == 0:
        return scores

    n_docs = len(docs)
    avgdl = total_len / n_docs
    k1 = 1.5
    b = 0.75
    q_unique = set(q_tokens)
    for bid, toks in docs:
        if not toks:
            continue
        tf = Counter(toks)
        dl = len(toks)
        score = 0.0
        for term in q_unique:
            freq = tf.get(term, 0)
            if freq <= 0:
                continue
            doc_freq = df.get(term, 0)
            idf = math.log((n_docs - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0)
            denom = freq + k1 * (1.0 - b + b * dl / avgdl)
            score += idf * (freq * (k1 + 1.0)) / denom
        scores[bid] = score
    return scores


def rank_locks_by_relevance(
    locks: Sequence[tuple[str, str]], query: str,
) -> list[str]:
    """Return lock ids ordered by relevance to *query* descending.

    Ties (including empty queries or zero-match locks) preserve input order.
    """
    ordered: list[tuple[str, str]] = []
    seen: set[str] = set()
    for bid, text in locks:
        if bid not in seen:
            seen.add(bid)
            ordered.append((bid, text))
    if not ordered:
        return []
    if not query.strip():
        return [bid for bid, _ in ordered]
    scores = score_lock_relevance(query, ordered)
    indexed = list(enumerate(ordered))
    indexed.sort(key=lambda item: (-scores.get(item[1][0], 0.0), item[0]))
    return [bid for _, (bid, _) in indexed]


# ---------------------------------------------------------------------------
# Before-action prohibitive lock enforcement (#2041)
# ---------------------------------------------------------------------------

_PROHIBITION_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:never|do not|don't|must not|mustn't|cannot|can't|"
    r"forbidden|forbid|prohibited|prohibit|disallowed|disallow|not allowed)\b",
    re.IGNORECASE,
)

_NARRATION_RE: Final[re.Pattern[str]] = re.compile(
    r"\bi\s+(?:never|don't|do not|cannot|can't|must not)\b"
    r"(?:\s+\w+){1,8}\s+(?:when|while|if|because|since)\b",
    re.IGNORECASE,
)

_EXCEPTION_SPLIT_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:without|unless|except)\b", re.IGNORECASE,
)

_CLAUSE_SPLIT_RE: Final[re.Pattern[str]] = re.compile(
    r"[.;\n]+|,\s*(?=(?:use|prefer|always|never|do not|don't|must|instead|run)\b)",
    re.IGNORECASE,
)

_ACTION_LEMMAS: Final[dict[str, str]] = {
    "edit": "edit", "editing": "edit", "edited": "edit",
    "modify": "modify", "modifying": "modify", "modified": "modify",
    "write": "write", "writing": "write", "written": "write",
    "update": "update", "updating": "update", "updated": "update",
    "change": "change", "changing": "change", "changed": "change",
    "alter": "alter", "altering": "alter", "altered": "alter",
    "patch": "patch", "patching": "patch", "patched": "patch",
    "replace": "replace", "replacing": "replace", "replaced": "replace",
    "overwrite": "overwrite", "overwriting": "overwrite",
    "touch": "touch", "touching": "touch",
    "delete": "delete", "deleting": "delete", "deleted": "delete",
    "remove": "remove", "removing": "remove", "removed": "remove",
    "rm": "rm", "drop": "drop", "dropping": "drop",
    "truncate": "truncate", "truncating": "truncate",
    "unlink": "unlink", "purge": "purge", "wipe": "wipe",
    "destroy": "destroy", "erase": "erase", "rmdir": "rmdir",
    "push": "push", "pushing": "push", "pushed": "push",
    "commit": "commit", "committing": "commit", "committed": "commit",
    "merge": "merge", "merging": "merge", "merged": "merge",
    "rebase": "rebase", "rebasing": "rebase",
    "reset": "reset", "resetting": "reset",
    "checkout": "checkout", "force": "force",
    "run": "run", "running": "run",
    "exec": "execute", "execute": "execute", "executing": "execute",
    "use": "use", "using": "use", "used": "use",
    "invoke": "invoke", "call": "call",
    "install": "install", "installing": "install",
    "read": "read", "reading": "read",
    "search": "search", "searching": "search",
    "fetch": "fetch", "fetching": "fetch",
}

_EDIT_ACTIONS: Final[frozenset[str]] = frozenset({
    "edit", "modify", "write", "update", "change", "alter", "patch",
    "replace", "overwrite", "touch",
})
_DELETE_ACTIONS: Final[frozenset[str]] = frozenset({
    "delete", "remove", "rm", "drop", "truncate", "unlink", "purge",
    "wipe", "destroy", "erase", "rmdir",
})
_GIT_ACTIONS: Final[frozenset[str]] = frozenset({
    "push", "commit", "merge", "rebase", "reset", "checkout", "force",
})
_EXEC_ACTIONS: Final[frozenset[str]] = frozenset({
    "run", "execute", "use", "invoke", "call", "install",
})
_READ_ACTIONS: Final[frozenset[str]] = frozenset({"read", "search", "fetch"})

_PROHIBITION_META_WORDS: Final[frozenset[str]] = frozenset({
    "never", "don", "must", "mustn", "cannot", "can", "forbidden", "forbid",
    "prohibited", "prohibit", "disallowed", "disallow", "allowed", "ever",
    "always", "directly", "anymore", "instead", "please",
})

_GENERIC_EXCEPTION_WORDS: Final[frozenset[str]] = frozenset({
    "file", "files", "step", "steps", "way", "first", "one",
})
_GENERIC_TARGET_WORDS: Final[frozenset[str]] = frozenset({
    "branch", "file", "files", "directory", "directories", "folder", "folders",
    "path", "paths",
})
# Git object nouns that, when 2+ appear together in a git-push/remote rule
# (e.g. "Never push internalrepo branches, commits, or tags to GitHub"), act as an
# enumerated catch-all rather than restricting the rule to one object kind.
# Kept distinct from `_GENERIC_TARGET_WORDS` so single-noun rules like
# "Never push tags to origin" or "Never run repo sync" keep their exact targets.
_GIT_ENUM_OBJECT_NOUNS: Final[frozenset[str]] = frozenset({
    "branch", "branches", "commit", "commits", "tag", "tags",
    "change", "changes",
})
_GIT_REMOTE_ACTIONS: Final[frozenset[str]] = frozenset({
    "push", "pull", "fetch",
})
# Generic git/branch/remote names that must never be inferred from a directory
# basename (e.g. a checkout folder named `main`, `tags`, or `github`).
_NON_REPO_IDENTITY_TOKENS: Final[frozenset[str]] = _GIT_ENUM_OBJECT_NOUNS | frozenset({
    "main", "master", "origin", "upstream", "github", "gitlab", "gitea",
})
# Conversational / non-tool verbs that appear in prose notes ("don't ask",
# "never claim", "never flag bonus payout") and must not synthesize a shell
# execution prohibition when no explicit tool/edit/delete/git verb is present.
_PROSE_NON_EXEC_VERBS: Final[frozenset[str]] = frozenset({
    "ask", "asking", "assume", "assuming", "bury", "claim", "claiming",
    "discuss", "discussing", "expect", "expecting", "explain", "explaining",
    "fabricate", "fabricating", "flag", "flagging", "frame", "framing",
    "guess", "guessing", "hallucinate", "hallucinating", "invent",
    "inventing", "mention", "mentioning", "pretend", "pretending",
    "promise", "promising", "recommend", "recommending", "reply",
    "replying", "route", "routing", "say", "saying", "speculate",
    "speculating", "suggest", "suggesting", "surface", "surfacing",
    "tell", "telling",
})
_GIT_GLOBAL_FLAGS_WITH_ARG: Final[frozenset[str]] = frozenset({
    "-C", "-c", "--git-dir", "--work-tree", "--namespace",
})

_FILE_EDIT_TOOLS: Final[frozenset[str]] = frozenset({
    "Edit", "Write", "MultiEdit", "NotebookEdit", "apply_patch",
    "write_to_file", "replace_file_content", "multi_replace_file_content",
    "edit_file", "write_file",
})
FILE_EDIT_TOOLS: Final[frozenset[str]] = _FILE_EDIT_TOOLS
_READ_SEARCH_TOOLS: Final[frozenset[str]] = frozenset({
    "Read", "Grep", "Glob", "WebSearch", "WebFetch",
    "grep_search", "find_by_name", "view_file", "read_file", "search_web",
})
_ANTIGRAVITY_READ_TOOLS: Final[frozenset[str]] = frozenset({
    "Read", "view_file", "read_file",
})
_READONLY_SHELL_CMDS: Final[frozenset[str]] = frozenset({
    "cat", "head", "tail", "less", "more", "grep", "egrep", "fgrep", "rg",
    "ripgrep", "ack", "ag", "find", "fd", "fdfind", "ls", "ll", "stat",
    "file", "wc", "diff", "cmp", "pwd", "which", "type", "echo", "printf",
})
_READONLY_GIT_SUBCMDS: Final[frozenset[str]] = frozenset({
    "status", "log", "diff", "show", "grep", "rev-parse", "describe",
    "ls-files",
})
_WRITE_SHELL_CMDS: Final[frozenset[str]] = frozenset({
    "tee", "cp", "mv", "dd", "truncate", "patch", "touch", "mkdir",
    "chmod", "chown",
})
_DELETE_SHELL_CMDS: Final[frozenset[str]] = frozenset({
    "rm", "rmdir", "unlink", "shred",
})
_PKG_SHELL_CMDS: Final[frozenset[str]] = frozenset({
    "pip", "pip3", "npm", "pnpm", "yarn", "uv", "cargo", "brew", "apt",
    "apt-get",
})


_HEREDOC_OP_RE: Final[re.Pattern[str]] = re.compile(
    r"<<(-?)\s*(?:'([^']+)'|\"([^\"]+)\"|([A-Za-z_][A-Za-z0-9_]*))"
)


def _strip_heredocs(command: str) -> str:
    """Drop heredoc body lines while preserving the command header line."""
    if "<<" not in command:
        return command
    lines = command.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        out.append(line)
        # Collect heredoc delimiters on this line (in appearance order).
        delims: list[tuple[bool, str]] = []
        quote = ""
        escaped = False
        idx = 0
        n = len(line)
        while idx < n:
            ch = line[idx]
            if escaped:
                escaped = False
            elif ch == "\\" and quote != "'":
                escaped = True
            elif quote:
                if ch == quote:
                    quote = ""
            elif ch in ("'", '"'):
                quote = ch
            elif line.startswith("<<", idx) and not line.startswith("<<<", idx):
                m = _HEREDOC_OP_RE.match(line, idx)
                if m is not None:
                    strip_tabs = bool(m.group(1))
                    delim = m.group(2) or m.group(3) or m.group(4) or ""
                    if delim:
                        delims.append((strip_tabs, delim))
                    idx = m.end() - 1
            idx += 1
        i += 1
        for strip_tabs, delim in delims:
            while i < len(lines):
                body_line = lines[i].lstrip("\t") if strip_tabs else lines[i]
                i += 1
                if body_line == delim:
                    break
    return "\n".join(out)


def _read_redirect_target(command: str, gt_pos: int) -> tuple[str | None, int]:
    """Return `(file_target_or_None, last_consumed_index)` for an unquoted `>`."""
    n = len(command)
    j = gt_pos + 1
    if j < n and command[j] in (">", "|"):
        j += 1
    while j < n and command[j] in (" ", "\t"):
        j += 1
    if j >= n:
        return None, gt_pos
    if command[j] == "&":
        k = j + 1
        while k < n and (command[k].isdigit() or command[k] == "-"):
            k += 1
        return None, k - 1
    k = j
    quote = ""
    while k < n:
        ch = command[k]
        if quote:
            if ch == quote:
                quote = ""
            k += 1
        elif ch in ("'", '"'):
            quote = ch
            k += 1
        elif ch in (" ", "\t", "\n", ";", "|", "&", "<", ">"):
            break
        else:
            k += 1
    raw = command[j:k]
    target = raw[1:-1] if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"') else raw
    if not target or target == "/dev/null":
        return None, k - 1
    return target, k - 1


def _split_shell_stages_with_redirects(
    command: str,
) -> list[tuple[list[str], list[str]]]:
    """Split *command* into `(stage_tokens, file_redirect_targets)`."""
    cleaned = _strip_heredocs(command)
    stages: list[tuple[list[str], list[str]]] = []
    tokens: list[str] = []
    redirects: list[str] = []
    cur: list[str] = []
    has_token = False
    quote = ""
    escaped = False
    i = 0
    n = len(cleaned)

    def flush_token() -> None:
        nonlocal has_token
        if has_token:
            tokens.append("".join(cur))
            cur.clear()
            has_token = False

    def flush_stage() -> None:
        flush_token()
        if tokens or redirects:
            stages.append((list(tokens), list(redirects)))
            tokens.clear()
            redirects.clear()

    while i < n:
        ch = cleaned[i]
        if escaped:
            cur.append(ch)
            has_token = True
            escaped = False
        elif ch == "\\" and quote != "'":
            escaped = True
        elif quote:
            if ch == quote:
                quote = ""
            else:
                cur.append(ch)
            has_token = True
        elif ch in ("'", '"'):
            quote = ch
            has_token = True
        elif ch in (" ", "\t"):
            flush_token()
        elif cleaned.startswith(("&&", "||"), i):
            flush_stage()
            i += 1
        elif ch in ("|", ";", "\n"):
            flush_stage()
        elif ch == ">":
            # Drop optional fd digit / `&` prefix glued to `>` (e.g. `2>`, `&>`).
            if cur and ("".join(cur).isdigit() or "".join(cur) == "&"):
                cur.clear()
                has_token = False
            else:
                flush_token()
            target, adv = _read_redirect_target(cleaned, i)
            if target is not None:
                redirects.append(target)
            i = adv
        else:
            cur.append(ch)
            has_token = True
        i += 1
    flush_stage()
    return stages


def _strip_shell_stage_prefix(tokens: list[str]) -> list[str]:
    """Drop leading env assignments and wrapper builtins from one stage."""
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if "=" in tok and tok.split("=", 1)[0].isidentifier():
            i += 1
            continue
        if tok in ("nohup", "time", "command", "exec"):
            i += 1
            continue
        return tokens[i:]
    return []


def _git_subcommand_and_args(args: list[str]) -> tuple[str, list[str]]:
    """Return `(subcommand, remaining_args)` skipping git global options."""
    i = 0
    while i < len(args):
        arg = args[i]
        if arg in _GIT_GLOBAL_FLAGS_WITH_ARG:
            i += 2
            continue
        if arg.startswith("-"):
            i += 1
            continue
        return arg.lower(), args[i + 1 :]
    return "", []


def _strip_git_commit_messages(tokens: list[str]) -> list[str]:
    """Drop `-m <msg>` / `--message=<msg>` / `-F <file>` from a commit stage."""
    out: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("-m", "--message", "-F", "--file"):
            i += 2
            continue
        if tok.startswith(("--message=", "--file=")) or (
            tok.startswith("-m") and len(tok) > 2
        ):
            i += 1
            continue
        out.append(tok)
        i += 1
    return out


def _resolve_bash_subcmd(cmd: str, args: list[str]) -> tuple[str, list[str]]:
    """Return `(subcmd, sub_args)` for `git` and `python -m` stages."""
    if cmd == "git":
        return _git_subcommand_and_args(args)
    if cmd in ("python", "python3"):
        for idx, arg in enumerate(args):
            if arg == "-m" and idx + 1 < len(args):
                return args[idx + 1].lower(), args
    return "", args


def _is_readonly_bash_stage(cmd: str, subcmd: str, args: list[str]) -> bool:
    """True when the shell command stage only reads/searches."""
    if cmd in _READONLY_SHELL_CMDS:
        if cmd == "find" and any(a in ("-delete", "-exec", "-execdir") for a in args):
            return False
        return not (cmd == "tail" and any(a in ("-f", "-F", "--follow") for a in args))
    if cmd == "git" and subcmd in _READONLY_GIT_SUBCMDS:
        return True
    return (
        cmd == "aelf"
        and bool(args)
        and args[0].lower() in ("search", "status", "show", "locked", "core")
    )


def _collect_nested_bash_stages(
    cmd: str,
    subcmd: str,
    args: list[str],
    invoked: set[str],
    depth: int,
    *,
    cwd: str | None = None,
) -> list[tuple[set[str], set[str], set[str], set[str]]]:
    """Record invoked subcommands/runners and expand `sh -c ...` stages."""
    if (cmd == "git" or cmd in ("python", "python3")) and subcmd:
        invoked.add(subcmd)
    elif cmd == "uv" and args and args[0] == "run":
        for arg in args[1:]:
            if not arg.startswith("-"):
                invoked.add(arg.rsplit("/", 1)[-1].lower())
                break
    elif cmd in ("sh", "bash", "zsh"):
        nested_cmd: str | None = None
        for idx, arg in enumerate(args):
            if (
                arg.startswith("-")
                and not arg.startswith("--")
                and "c" in arg[1:]
                and idx + 1 < len(args)
            ):
                nested_cmd = args[idx + 1]
                break
            if not arg.startswith("-"):
                invoked.add(arg.rsplit("/", 1)[-1].lower())
                break
        if nested_cmd and depth < 3:
            return _classify_bash_stages(nested_cmd, _depth=depth + 1, cwd=cwd)
    return []


def _classify_bash_stage_actions(
    cmd: str,
    subcmd: str,
    args: list[str],
    sub_args: list[str],
    redirects: list[str],
) -> set[str]:
    """Return action verbs for a non-readonly shell command stage."""
    actions: set[str] = {"execute", "run", "use"}
    if redirects:
        actions.update(_EDIT_ACTIONS)
    if cmd in _WRITE_SHELL_CMDS:
        actions.update(_EDIT_ACTIONS)
    elif cmd in ("sed", "perl", "ruby"):
        if any(
            a == "--in-place"
            or a.startswith("--in-place=")
            or (a.startswith("-") and "i" in a[1:])
            for a in args
        ):
            actions.update(_EDIT_ACTIONS)
    elif cmd in _DELETE_SHELL_CMDS or (
        cmd == "find" and any(a == "-delete" for a in args)
    ):
        actions.update(_DELETE_ACTIONS)
    elif cmd == "git":
        if subcmd in _GIT_ACTIONS:
            actions.add(subcmd)
        if subcmd in ("rm", "clean"):
            actions.update(_DELETE_ACTIONS)
        if any(
            a in ("-f", "--force", "--force-with-lease", "--force-if-includes")
            or a.startswith("--force-")
            for a in sub_args
        ):
            actions.add("force")
    elif cmd in _PKG_SHELL_CMDS and "install" in args:
        actions.add("install")
    return actions


def _git_targets_explicit_dir(args: list[str]) -> bool:
    """True when ``git`` points ``-C``, ``--git-dir``, or ``--work-tree`` outside ``cwd``."""
    n = len(args)
    for idx, arg in enumerate(args):
        target: str | None = None
        if arg in ("-C", "--git-dir", "--work-tree"):
            target = args[idx + 1] if idx + 1 < n else ""
        elif arg.startswith("-C") and len(arg) > 2:
            target = arg[2:]
        elif arg.startswith("--git-dir="):
            target = arg.split("=", 1)[1]
        elif arg.startswith("--work-tree="):
            target = arg.split("=", 1)[1]
        if target is None:
            continue
        norm = posixpath.normpath(target.replace("\\", "/")) if target else ""
        if norm not in (".", ".git"):
            return True
    return False


def _advance_cwd_for_cd(cur_cwd: str | None, args: list[str]) -> str | None:
    """Update tracked ``cwd`` after a ``cd`` stage without touching the filesystem."""
    target = ""
    for arg in args:
        if arg == "--":
            continue
        if arg.startswith("-") and arg != "-":
            continue
        target = arg
        break
    if not target or target == "-" or target.startswith("~"):
        return None
    norm_target = target.replace("\\", "/")
    if norm_target.startswith("/"):
        return posixpath.normpath(norm_target)
    if not cur_cwd:
        return posixpath.normpath(norm_target)
    base = cur_cwd.replace("\\", "/").rstrip("/")
    joined = f"{base}/{norm_target}" if base else norm_target
    return posixpath.normpath(joined)


def _cwd_repo_basename(cwd: str | None) -> str:
    """Return the final path segment of ``cwd`` (without touching the filesystem)."""
    if not cwd or not cwd.strip():
        return ""
    trimmed = cwd.strip().rstrip("/\\")
    if not trimmed:
        return ""
    return trimmed.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]


def _classify_bash_stages(
    command: str,
    *,
    _depth: int = 0,
    cwd: str | None = None,
) -> list[tuple[set[str], set[str], set[str], set[str]]]:
    """Return per-stage `(actions, invoked_commands, target_tokens, repo_tokens)`."""
    parsed_stages = _split_shell_stages_with_redirects(command)
    if not parsed_stages:
        return []

    cur_cwd = cwd
    out: list[tuple[set[str], set[str], set[str], set[str]]] = []
    for raw_tokens, redirects in parsed_stages:
        stage = _strip_shell_stage_prefix(raw_tokens)
        if not stage and not redirects:
            continue
        if not stage:
            out.append((set(_EDIT_ACTIONS), set(), set(relevance_tokens(" ".join(redirects))), set()))
            continue

        cmd = stage[0].rsplit("/", 1)[-1].lower()
        args = stage[1:]
        if cmd == "cd":
            cur_cwd = _advance_cwd_for_cd(cur_cwd, args)
        subcmd, sub_args = _resolve_bash_subcmd(cmd, args)
        if _is_readonly_bash_stage(cmd, subcmd, args):
            if redirects:
                # Only the redirect destination is being written; read inputs stay safe.
                out.append((set(_EDIT_ACTIONS), set(), set(relevance_tokens(" ".join(redirects))), set()))
            else:
                out.append(({"read", "search"}, set(), set(relevance_tokens(" ".join(raw_tokens))), set()))
            continue

        invoked: set[str] = {cmd}
        out.extend(
            _collect_nested_bash_stages(cmd, subcmd, args, invoked, _depth, cwd=cur_cwd)
        )
        actions = _classify_bash_stage_actions(cmd, subcmd, args, sub_args, redirects)
        token_parts: list[str] = list(redirects)
        if cmd == "git" and subcmd == "commit":
            token_parts.extend(_strip_git_commit_messages(raw_tokens))
        else:
            token_parts.extend(raw_tokens)
        # For git remote commands (`push`/`pull`/`fetch`) without an explicit
        # `-C`/`--git-dir`/`--work-tree`, track the repo directory name
        # separately so multi-token remote rules naming the repo (e.g. "Never
        # push internalrepo to GitHub") match without polluting edit/commit/
        # exception matching or triggering on generic folder names like `main`,
        # `tags`, or `github`.
        repo_tokens: set[str] = set()
        if (
            cur_cwd
            and cmd == "git"
            and subcmd in _GIT_REMOTE_ACTIONS
            and not _git_targets_explicit_dir(args)
        ):
            repo_name = _cwd_repo_basename(cur_cwd)
            if repo_name:
                repo_tokens = {
                    tok
                    for tok in relevance_tokens(repo_name)
                    if tok not in _NON_REPO_IDENTITY_TOKENS
                }
        out.append((actions, invoked, set(relevance_tokens(" ".join(token_parts))), repo_tokens))
    return out


def _classify_edit_tool_stage(
    tool_name: str,
    tool_input: Mapping[str, object],
) -> list[tuple[set[str], set[str], set[str], set[str]]]:
    """Classify a file-editing tool call into a single stage."""
    parts: list[str] = []
    for key in (
        "file_path", "path", "notebook_path", "target_file",
        "TargetFile", "Path", "AbsolutePath",
    ):
        val = tool_input.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(val)
    patch_val = tool_input.get("patch") or tool_input.get("input")
    if tool_name == "apply_patch" and not parts and isinstance(patch_val, str):
        parts.extend(
            line.split("File:", 1)[1]
            for line in patch_val.splitlines()
            if line.startswith("*** ") and "File:" in line
        )
    if not parts:
        return []
    actions = set(_EDIT_ACTIONS)
    if (
        tool_name == "apply_patch"
        and isinstance(patch_val, str)
        and "*** Delete File:" in patch_val
    ):
        actions.update(_DELETE_ACTIONS)
    return [(actions, set(), set(relevance_tokens(" ".join(parts))), set())]


def _classify_read_search_stage(
    tool_name: str,
    tool_input: Mapping[str, object],
) -> list[tuple[set[str], set[str], set[str], set[str]]]:
    """Classify a read/search/fetch tool call into a single stage."""
    parts: list[str] = []
    for key in (
        "file_path", "path", "pattern", "query", "prompt", "url",
        "Path", "AbsolutePath", "Pattern", "Query", "SearchPath",
        "SearchDirectory",
    ):
        val = tool_input.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(val)
    if not parts:
        return []
    if tool_name in _ANTIGRAVITY_READ_TOOLS:
        actions = {"read"}
    elif tool_name == "WebFetch":
        actions = {"fetch", "read"}
    else:
        actions = {"search"}
    return [(actions, set(), set(relevance_tokens(" ".join(parts))), set())]


def _classify_tool_stages(
    *,
    tool_name: str,
    tool_input: Mapping[str, object],
    shell_tool_name: str,
    cwd: str | None = None,
) -> list[tuple[set[str], set[str], set[str], set[str]]]:
    """Return per-stage `(actions, invoked_commands, target_tokens, repo_tokens)`."""
    if tool_name == shell_tool_name or tool_name in ("Bash", "shell", "run_command"):
        cmd = tool_input.get("command") or tool_input.get("CommandLine")
        if not isinstance(cmd, str) or not cmd.strip():
            return []
        return _classify_bash_stages(cmd, cwd=cwd)
    if tool_name in _FILE_EDIT_TOOLS:
        return _classify_edit_tool_stage(tool_name, tool_input)
    if tool_name in _READ_SEARCH_TOOLS:
        return _classify_read_search_stage(tool_name, tool_input)
    return []


def _extract_clause_actions_and_targets(
    main_part: str,
) -> tuple[set[str], set[str], list[str]]:
    """Extract `(actions, required_actions, target_tokens)` from the main clause body."""
    actions: set[str] = set()
    required_actions: set[str] = set()
    target_tokens: list[str] = []
    seen_target: set[str] = set()
    for tok in relevance_tokens(main_part):
        if tok in _PROHIBITION_META_WORDS:
            continue
        lemma = _ACTION_LEMMAS.get(tok)
        if lemma is not None:
            if lemma in _EDIT_ACTIONS:
                actions.update(_EDIT_ACTIONS)
                required_actions.add("edit")
            elif lemma in _DELETE_ACTIONS:
                actions.update(_DELETE_ACTIONS)
                required_actions.add("delete")
            elif lemma in _GIT_ACTIONS:
                actions.add(lemma)
                required_actions.add(lemma)
            elif lemma in _EXEC_ACTIONS:
                actions.update({"run", "execute", "use"})
                if lemma == "install":
                    actions.add("install")
            elif lemma in _READ_ACTIONS:
                actions.add(lemma)
            continue
        if tok not in seen_target:
            seen_target.add(tok)
            target_tokens.append(tok)
    return actions, required_actions, target_tokens


def _is_prose_non_exec_prohibition(
    main_part: str, prohib_match: re.Match[str], effective_targets: list[str],
) -> bool:
    """True when an actionless prohibitive clause is conversational prose, not a command rule."""
    tail_tokens = [
        tok
        for tok in relevance_tokens(main_part[prohib_match.end() :])
        if tok not in _PROHIBITION_META_WORDS
    ]
    if tail_tokens:
        first = tail_tokens[0]
        if first in _PROSE_NON_EXEC_VERBS:
            return True
        if first == "re" and len(tail_tokens) >= 2 and tail_tokens[1] in _PROSE_NON_EXEC_VERBS:
            return True
    return bool(effective_targets and effective_targets[0] in _PROSE_NON_EXEC_VERBS)


def _parse_single_prohibitive_clause(
    clause: str,
) -> tuple[set[str], set[str], list[str], list[str]] | None:
    """Parse one prohibitive clause, or return `None` if it is non-actionable."""
    prohib_match = _PROHIBITION_RE.search(clause)
    if prohib_match is None:
        return None
    parts = _EXCEPTION_SPLIT_RE.split(clause, maxsplit=1)
    main_part = parts[0]
    exc_part = parts[1] if len(parts) > 1 else ""

    actions, required_actions, target_tokens = _extract_clause_actions_and_targets(
        main_part,
    )
    exc_tokens_all = [
        tok for tok in relevance_tokens(exc_part)
        if tok not in _PROHIBITION_META_WORDS and tok not in _ACTION_LEMMAS
    ]
    exc_substantive = [
        tok for tok in exc_tokens_all if tok not in _GENERIC_EXCEPTION_WORDS
    ]
    exc_tokens = exc_substantive if exc_substantive else exc_tokens_all

    non_generic = [
        tok for tok in target_tokens if tok not in _GENERIC_TARGET_WORDS
    ]
    if actions & _GIT_REMOTE_ACTIONS:
        git_nouns = [tok for tok in non_generic if tok in _GIT_ENUM_OBJECT_NOUNS]
        if len(git_nouns) >= 2:
            stripped_enum = [
                tok for tok in non_generic if tok not in _GIT_ENUM_OBJECT_NOUNS
            ]
            if stripped_enum:
                non_generic = stripped_enum
    effective_targets = non_generic if non_generic else target_tokens

    if effective_targets:
        if not actions:
            if _is_prose_non_exec_prohibition(main_part, prohib_match, effective_targets):
                return None
            actions = set(_EXEC_ACTIONS)
        return (actions, set(), effective_targets, exc_tokens)
    if len(required_actions) >= 2 or (
        required_actions and required_actions <= (_GIT_ACTIONS - {"force"})
    ):
        # Action-only prohibition such as "Never force push." or "Never push."
        return (actions, required_actions, [], exc_tokens)
    return None


def _parse_prohibitive_clauses(
    lock_content: str,
) -> list[tuple[set[str], set[str], list[str], list[str]]]:
    """Extract `(prohibited_actions, required_actions, target_tokens, exception_tokens)`."""
    stripped = lock_content.strip()
    if not stripped or stripped.endswith("?") or _NARRATION_RE.search(stripped):
        return []

    clauses: list[tuple[set[str], set[str], list[str], list[str]]] = []
    for raw_clause in _CLAUSE_SPLIT_RE.split(stripped):
        clause = raw_clause.strip()
        if not clause:
            continue
        parsed = _parse_single_prohibitive_clause(clause)
        if parsed is not None:
            clauses.append(parsed)
    return clauses


def _token_present_with_plural(tok: str, bag: Iterable[str]) -> bool:
    bag_set = bag if isinstance(bag, (set, frozenset)) else set(bag)
    if tok in bag_set or f"{tok}s" in bag_set or f"{tok}es" in bag_set:
        return True
    return tok.endswith("s") and len(tok) > 3 and tok[:-1] in bag_set


def is_actionable_tool_call(
    *,
    tool_name: str,
    tool_input: Mapping[str, object],
    shell_tool_name: str = "Bash",
) -> bool:
    """True when any stage performs a non-read-only action worth checking."""
    stages = _classify_tool_stages(
        tool_name=tool_name,
        tool_input=tool_input,
        shell_tool_name=shell_tool_name,
    )
    return any(
        actions and tokens and not (actions <= _READ_ACTIONS)
        for actions, _invoked, tokens, _repo_tokens in stages
    )


def _clause_matches_stage(
    stage_actions: set[str],
    invoked: set[str],
    stage_tokens: set[str],
    repo_tokens: set[str],
    clause: tuple[set[str], set[str], list[str], list[str]],
    actionable_stage_tokens: set[str],
) -> bool:
    """True when a parsed prohibitive clause is violated by the given stage."""
    prohibited_actions, required_actions, target_tokens, exc_tokens = clause
    if prohibited_actions and not (stage_actions & prohibited_actions):
        return False
    if required_actions and not (required_actions <= stage_actions):
        return False
    exc_satisfied = bool(
        exc_tokens
        and all(
            _token_present_with_plural(tok, actionable_stage_tokens)
            for tok in exc_tokens
        )
    )
    if not target_tokens:
        return not exc_satisfied
    if (
        invoked
        and prohibited_actions <= _EXEC_ACTIONS
        and not (invoked & set(target_tokens))
    ):
        return False
    cmd_matched = sum(
        1 for tok in target_tokens
        if _token_present_with_plural(tok, stage_tokens)
    )
    use_repo = (
        bool(repo_tokens)
        and bool(prohibited_actions & _GIT_REMOTE_ACTIONS)
        and len(target_tokens) >= 2
        and cmd_matched >= 1
    )
    if use_repo:
        match_tokens = stage_tokens | repo_tokens
        matched = sum(
            1 for tok in target_tokens
            if _token_present_with_plural(tok, match_tokens)
        )
    else:
        matched = cmd_matched
    n_target = len(target_tokens)
    target_hit = (
        matched == n_target
        if n_target <= 3
        else matched >= 2 and (matched / n_target) >= 0.75
    )
    return target_hit and not exc_satisfied


def check_lock_violation(
    locks: Sequence[tuple[str, str]],
    *,
    tool_name: str,
    tool_input: Mapping[str, object],
    shell_tool_name: str = "Bash",
    cwd: str | None = None,
) -> tuple[str, str] | None:
    """Return `(lock_id, lock_content)` if the tool call breaks a prohibitive lock.

    Deterministic and read-only. Returns None when every stage is read-only
    relative to the rule, satisfies an explicit exception (`without`/`unless`),
    or does not match any prohibitive lock target strongly enough.
    """
    if not locks:
        return None
    stages = _classify_tool_stages(
        tool_name=tool_name,
        tool_input=tool_input,
        shell_tool_name=shell_tool_name,
        cwd=cwd,
    )
    actionable = [
        (actions, invoked, tokens, repo_tokens)
        for actions, invoked, tokens, repo_tokens in stages
        if actions and tokens and not (actions <= _READ_ACTIONS)
    ]
    if not actionable:
        return None

    actionable_stage_tokens: set[str] = set()
    for _actions, _invoked, tokens, _repo_tokens in actionable:
        actionable_stage_tokens.update(tokens)

    for bid, content in locks:
        clauses = _parse_prohibitive_clauses(content)
        if not clauses:
            continue
        for stage_actions, invoked, stage_tokens, repo_tokens in actionable:
            if any(
                _clause_matches_stage(
                    stage_actions, invoked, stage_tokens, repo_tokens, clause,
                    actionable_stage_tokens,
                )
                for clause in clauses
            ):
                return bid, content
    return None


# ---------------------------------------------------------------------------
# Antigravity camelCase payload normalization & stdout formatting
# ---------------------------------------------------------------------------

_ANTIGRAVITY_CAMEL_KEYS: Final[frozenset[str]] = frozenset({
    "conversationId",
    "lastUserInput",
    "transcriptPath",
    "workspacePaths",
    "hookEventName",
    "toolCall",
    "toolResponse",
})

_ANTIGRAVITY_ARG_ALIASES: Final[tuple[tuple[str, tuple[str, ...]], ...]] = (
    ("command", ("CommandLine",)),
    ("file_path", ("TargetFile", "AbsolutePath", "Path")),
    ("query", ("Query",)),
    ("pattern", ("Pattern",)),
    ("path", ("SearchPath", "SearchDirectory")),
    ("prompt", ("Prompt",)),
)


def _first_nonempty_str(mapping: Mapping[str, object], keys: Sequence[str]) -> str | None:
    for key in keys:
        val = mapping.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return None


def _normalize_tool_input(raw_input: Mapping[str, object]) -> dict[str, object]:
    out = dict(raw_input)
    for target_key, source_keys in _ANTIGRAVITY_ARG_ALIASES:
        existing = out.get(target_key)
        if isinstance(existing, str) and existing.strip():
            continue
        candidate = _first_nonempty_str(out, source_keys)
        if candidate is not None:
            out[target_key] = candidate
    return out


def is_antigravity_payload(
    payload: Mapping[str, object], *, host: str = _CLAUDE_HOST,
) -> bool:
    """True when `host` is Antigravity or `payload` carries camelCase keys."""
    if host == _ANTIGRAVITY_HOST:
        return True
    return any(key in payload for key in _ANTIGRAVITY_CAMEL_KEYS)


_ANTIGRAVITY_TOP_LEVEL_STR_ALIASES: Final[tuple[tuple[str, str], ...]] = (
    ("session_id", "conversationId"),
    ("prompt", "lastUserInput"),
    ("prompt_id", "promptId"),
    ("transcript_path", "transcriptPath"),
    ("hook_event_name", "hookEventName"),
)


def _has_nonempty_str(mapping: Mapping[str, object], key: str) -> bool:
    val = mapping.get(key)
    return isinstance(val, str) and bool(val.strip())


def _normalize_antigravity_cwd(out: dict[str, object]) -> None:
    if _has_nonempty_str(out, "cwd"):
        return
    ws = out.get("workspacePaths")
    if isinstance(ws, list):
        for entry in cast(list[object], ws):
            if isinstance(entry, str) and entry.strip():
                out["cwd"] = entry
                return


def _normalize_antigravity_tool_call(out: dict[str, object]) -> None:
    tool_call = out.get("toolCall")
    if not isinstance(tool_call, dict):
        return
    tc = cast(dict[str, object], tool_call)
    if not _has_nonempty_str(out, "tool_name"):
        tc_name = tc.get("name")
        if isinstance(tc_name, str) and tc_name.strip():
            out["tool_name"] = tc_name
    if isinstance(out.get("tool_input"), dict):
        return
    raw_args = next(
        (tc[k] for k in ("args", "arguments", "input") if isinstance(tc.get(k), dict)),
        None,
    )
    if isinstance(raw_args, dict):
        out["tool_input"] = _normalize_tool_input(cast(dict[str, object], raw_args))


def normalize_hook_payload(
    payload: Mapping[str, object], *, host: str = _CLAUDE_HOST,
) -> dict[str, object]:
    """Normalize Antigravity camelCase fields into snake_case hook fields.

    Preserves all original keys. Runs when `host == "antigravity"` or when
    Antigravity camelCase keys are auto-detected on `payload`.
    """
    out: dict[str, object] = dict(payload)
    if not is_antigravity_payload(out, host=host):
        return out

    for target_key, source_key in _ANTIGRAVITY_TOP_LEVEL_STR_ALIASES:
        if not _has_nonempty_str(out, target_key):
            val = out.get(source_key)
            if isinstance(val, str) and val.strip():
                out[target_key] = val

    _normalize_antigravity_cwd(out)
    _normalize_antigravity_tool_call(out)

    existing_ti = out.get("tool_input")
    if isinstance(existing_ti, dict):
        out["tool_input"] = _normalize_tool_input(
            cast(dict[str, object], existing_ti),
        )
    if "tool_response" not in out and "toolResponse" in out:
        out["tool_response"] = out["toolResponse"]
    return out


def format_antigravity_inject_steps(
    context: str, *, user_markdown: str | None = None
) -> dict[str, object]:
    """Format SessionStart / PreInvocation context for Antigravity stdout."""
    steps: list[dict[str, object]] = []
    if context.strip():
        steps.append({"systemMessage": {"systemMessage": context}})
    if user_markdown and user_markdown.strip():
        steps.append(
            {
                "systemMessage": {
                    "systemMessage": "",
                    "metadata": {"user_markdown": user_markdown.strip()},
                }
            }
        )
    if not steps:
        return {}
    return {"injectSteps": steps}


def format_codex_session_start(
    context: str, *, system_message: str | None = None
) -> str:
    """Format Codex SessionStart stdout with an optional UI systemMessage.

    When no `system_message` is provided, return `context` unchanged so the
    plain-text SessionStart contract stays identical when up to date.
    When present, wrap in Codex's SessionStart JSON structure so `systemMessage`
    surfaces directly in the UI while preserving `additionalContext`.
    """
    if not system_message or not system_message.strip():
        return context
    payload: dict[str, object] = {"systemMessage": system_message.strip()}
    if context.strip():
        payload["hookSpecificOutput"] = {
            "hookEventName": "SessionStart",
            "additionalContext": context,
        }
    return json.dumps(payload) + "\n"


def format_antigravity_pre_tool_use(
    decision: str,
    reason: str = "",
    *,
    overwrite: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Format a PreToolUse decision dict for Antigravity stdout."""
    norm = decision.strip().lower()
    if norm in ("block", "deny"):
        mapped = "deny"
    elif norm in ("allow", "ask", "force_ask"):
        mapped = norm
    else:
        mapped = "allow"
    out: dict[str, object] = {"decision": mapped}
    if reason:
        out["reason"] = reason
    if overwrite:
        out["overwrite"] = dict(overwrite)
    return out


def antigravity_pre_tool_use_from_hook_output(
    output: Mapping[str, object],
) -> dict[str, object]:
    """Translate a Claude-style PreToolUse output dict to Antigravity shape."""
    hook_specific = output.get("hookSpecificOutput")
    reason = ""
    raw_decision = output.get("decision")
    if isinstance(hook_specific, dict):
        hs = cast(dict[str, object], hook_specific)
        perm = hs.get("permissionDecision")
        if isinstance(perm, str) and perm.strip():
            raw_decision = perm
        r = hs.get("permissionDecisionReason") or hs.get("additionalContext")
        if isinstance(r, str):
            reason = r
    if not reason:
        r_top = output.get("reason")
        if isinstance(r_top, str):
            reason = r_top
    decision_str = raw_decision if isinstance(raw_decision, str) else "allow"
    return format_antigravity_pre_tool_use(decision_str, reason=reason)


def format_antigravity_stop(
    decision: str | None = None, reason: str = "",
) -> dict[str, object]:
    """Format Stop output for Antigravity stdout."""
    if isinstance(decision, str) and decision.strip().lower() in ("block", "continue"):
        out: dict[str, object] = {"decision": "continue"}
        if reason:
            out["reason"] = reason
        return out
    return {}
