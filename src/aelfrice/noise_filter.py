"""Noise filter for the synchronous onboard path.

Drops candidate paragraphs that match well-known *non-belief* shapes
before they reach `aelfrice.classification.classify_sentence`. The
intent is signal-to-noise: keep prose that asserts or describes
something specific to the project; drop structural scaffolding,
boilerplate, and stubs that are present in nearly every repository
and contribute nothing distinguishable to retrieval.

Four noise categories, one predicate (`is_noise`) that returns True
when any category fires:

1. **Markdown heading blocks.** A paragraph whose every non-empty line
   starts with `#…#######` (1–6 leading hashes followed by whitespace
   and at least one non-whitespace token). Matches both single-line
   headings (`# Title`) and contiguous heading runs (`# Title\n## Sub`).
   A paragraph that mixes heading and prose is *not* noise.

2. **Checklist blocks.** A paragraph whose every non-empty line begins
   with a markdown task-list marker `- [ ]`, `- [x]`, `* [ ]`, etc.
   Matches both single-line and multi-line checklist runs. A paragraph
   that mixes checklist and prose is not noise.

3. **Three-word fragments.** A paragraph with fewer than four
   whitespace-separated tokens. The existing
   `scanner._MIN_PARAGRAPH_CHARS` threshold (24) catches *short* text;
   this catches *low-content* text — a 24-char paragraph can still be
   only one or two words ("INSTRUCTIONS:", "TODO list incoming").

4. **License-header boilerplate.** A paragraph matching one of seven
   canonical license-preamble signatures: copyright lines (©/(c)),
   the MIT permissive grant, the Apache 2.0 cite, the BSD
   redistribution clause, GPL/LGPL banner, and the bare phrases
   "MIT License" / "All rights reserved." Conservative — false
   negatives (some boilerplate slips through) are preferred to false
   positives (real prose mentioning copyright dropped).

Wired into `aelfrice.scanner.scan_repo`: candidates that match
`is_noise` are skipped before classification and counted in
`ScanResult.skipped_noise`.

## Power-user configuration

The user-facing surface is a single TOML file: `.aelfrice.toml` at the
project root (or any ancestor directory). One file, one schema, no
regex required to use it correctly.

```toml
# .aelfrice.toml
[noise]
# Turn off any of the four built-in categories. Subset of:
# headings | checklists | fragments | license
disable = ["fragments"]

# Override the default fragment threshold (defaults to 4).
min_words = 3

# Drop paragraphs containing any of these whole words.
# Match is case-insensitive and word-bounded — "jso" drops paragraphs
# containing the standalone word "jso", but NOT "json" or "jso-files".
exclude_words = ["jso", "DRAFT", "WIP"]

# Drop paragraphs containing any of these substrings, anywhere in the
# text. Match is case-insensitive but otherwise literal — punctuation
# and whitespace inside the phrase are matched verbatim.
exclude_phrases = ["Last updated:", "TODO:", "FIXME"]
```

`scan_repo` discovers `.aelfrice.toml` by walking up from `root`. The
first `.aelfrice.toml` found wins, and the walk is bounded by the
project — see `config_discovery.discover_config` for the exact stop
rules (#1582). If none is found, the default config ships (all four sub-predicates on,
`min_words = 4`, no excludes). Malformed TOML, unknown keys, or
wrong-typed values degrade silently to the default or skip the bad
entry; the failure is traced to `stderr` so onboard remains
non-blocking.

The `NoiseConfig` dataclass is also exposed for library use (tests,
programmatic callers): `is_noise(text, config)` and
`scan_repo(store, root, noise_config=...)`. The TOML file is the
*recommended* surface; the dataclass is the implementation.
"""
from __future__ import annotations

import re
import sys
from array import array
from bisect import bisect_right
import tomllib
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, Final, Mapping

from aelfrice.config_discovery import discover_config
from aelfrice.used_memory_capture import is_used_memory_marker_line

# Markdown heading line: 1–6 leading hashes, whitespace, then at least
# one non-whitespace character. Matches `# Title`, `### Sub`, but not
# `#tag` (no space) or `# ` (heading with no body).
_HEADING_RE: Final[re.Pattern[str]] = re.compile(r"^\s*#{1,6}\s+\S")

# Markdown task-list marker: `- [ ]`, `- [x]`, `* [X]`, `+ [ ]`.
# Whitespace inside the brackets is `[ ]`; checked-off uses `[x]` /
# `[X]`. The trailing `\s` requires at least one space after the
# bracket (so `- [x]done` is not a task list — it's prose with weird
# punctuation).
_CHECKLIST_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*[-*+]\s*\[[ xX]\]\s"
)

# Default below this many whitespace-separated tokens: treat as a
# fragment (slogan, label, single-symbol stub). 4 means "you need at
# least subject + verb + object + one more" worth of words.
DEFAULT_MIN_WORDS: Final[int] = 4

# License-header signatures. Tuned conservatively: each pattern picks
# out a phrase that is unmistakably part of an OSI license preamble,
# not a casual mention. Compile-once for speed in onboard hot path.
_LICENSE_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"\bcopyright\s*(\([cC]\)|©)", re.IGNORECASE),
    re.compile(
        r"permission is hereby granted,?\s+free of charge",
        re.IGNORECASE,
    ),
    re.compile(r"licensed under the apache license", re.IGNORECASE),
    re.compile(
        r"redistribution and use in source and binary",
        re.IGNORECASE,
    ),
    re.compile(r"gnu (lesser )?general public license", re.IGNORECASE),
    re.compile(r"^[^\S\n]*MIT License[^\S\n]*$", re.IGNORECASE | re.MULTILINE),
    re.compile(r"\ball rights reserved\b\.?\s*$", re.IGNORECASE),
)

# Recognised category names for the `disable` field of [noise].
_VALID_DISABLE_TOKENS: Final[frozenset[str]] = frozenset({
    "headings", "checklists", "fragments", "license",
})


# ---------------------------------------------------------------------------
# Transcript-noise filter — compiled once at module load
# ---------------------------------------------------------------------------
#
# Five categories of sentences that appear in transcript turns but carry
# zero belief content. Each category is documented below and tested in
# tests/test_noise_filter.py.
#
# 1. Shell-command shape: starts with a recognised shell prefix at the
#    leftmost position (case-sensitive) AND does not end like a written
#    sentence. Covers `cd /`, `git `, `gh `, `uv run`, `pytest`,
#    `python `. The leading space in `git ` and `gh ` is intentional — it
#    distinguishes the command from prose that starts with a word that
#    merely contains the token (e.g. "ghosts"). The prose escape hatch is
#    #1371 §1: bare `startswith` discarded every sentence *about* one of
#    these tools ("pytest is the only test runner we support.").
#
# 2. Tool-call rendering glyph: ⏺ (U+23FA). Emitted at the start
#    of tool-call narration lines by some transcript surfaces.
#
# 3. Pseudo-XML worktree/task tags: `<worktree`, `<output-file`,
#    `<task-`, `<summary>Background`. These are structural delimiters
#    injected by orchestration layers; they are not prose beliefs.
#
# 4. Single-word progress emits: matches `^[A-Z][a-z]+ing\.$` — a lone
#    capitalised gerund followed by a full stop. Examples: "Polling.",
#    "Running.", "Waiting." Note that "Standing by." does NOT match
#    this pattern (two words); it is caught by category 5.
#
# 5. Agent ack emits: short one-line acknowledgements that convey no
#    project-specific knowledge. Three arms, in order: a bare keyword
#    ("Yes.", "Standing by."); a member of the closed
#    `_TRANSCRIPT_ACK_PHRASES` allowlist ("Ready when you are.",
#    "Nothing to report.", "No changes needed."); or the keyword plus a
#    continuation of up to 40 characters that does NOT end like a written
#    sentence ("Yes keep working"). The last clause is #1371 §1 — matching
#    the keyword pattern is necessary, not sufficient, because the
#    40-character tail also matched the product's own policy statements
#    ("No vector embeddings, ever.").

_TRANSCRIPT_SHELL_PREFIXES: Final[tuple[str, ...]] = (
    "cd /",
    "git ",
    "gh ",
    "uv run",
    "pytest",
    "python ",
    # #1620: aelfrice's own CLI. A prompt of `aelf lock <statement>` is
    # an instruction to the tool, not a claim about the world, and
    # storing it spends the evidence that a command was requested on a
    # belief ABOUT the request. `uv run` above already covers the
    # `uv run aelf …` form.
    #
    # Prose-escaped like its neighbours, deliberately: "aelf locks are
    # injected verbatim in every session." is a claim and must survive.
    # The `/aelf:` slash form is NOT escaped — see the XML group below.
    "aelf ",
)

# U+23FA — tool-call rendering glyph emitted by some transcript surfaces.
_TRANSCRIPT_GLYPH_PREFIX: Final[str] = "⏺"

_TRANSCRIPT_XML_PREFIXES: Final[tuple[str, ...]] = (
    # #1620: the `/aelf:` slash invocation, and aelfrice's own rendered
    # injection blocks. Unconditional, unlike the shell prefixes above,
    # for two different reasons.
    #
    # `/aelf:lock <statement>` carries a statement that usually DOES end
    # like written prose, so the prose escape hatch would rescue exactly
    # the string this rule exists to drop. No English sentence opens with
    # `/aelf:`, so nothing is lost by matching it outright. Two such rows
    # exist on the reporting store, and neither produced a lock.
    #
    # The rendered blocks are aelfrice's own output being read back in: a
    # belief whose content is the XML of another belief. One such row
    # exists, dated 2026-08-19.
    "/aelf:",
    "<aelfrice-",
    "<belief ",
    "<belief>",
    "<locked>",
    "<core>",
    "<session-start>",
    "<recent-work>",
    "<cadence-checkpoint>",
    "<worktree",
    "<output-file",
    "<task-",
    "<summary>Background",
    "<summary>Monitor",
    # #1025: harness tool/usage metadata blocks captured verbatim from
    # transcripts (e.g. "<tool-use-id>toolu_…</tool-use-id>",
    # "<usage><total_tokens>…</usage>"). Structured scaffolding, not beliefs.
    "<tool-use-id",
    "<usage",
    "<event",
    "<total_tokens",
    # #1371 §9: reminder and slash-command scaffolding the harness injects
    # into the turn. These reach ingest as `type in ("user","assistant")`
    # like anything else in the transcript, so `derivation` stamps them
    # ORIGIN_USER_TRANSCRIPT with the undeflated user prior — i.e. stored
    # as if the user had typed them. Additive prefixes only; the positive
    # marker for genuinely user-authored text is a separate redesign that
    # #1371 explicitly holds out of scope.
    "<system-reminder",
    "<command-name",
    "<command-message",
    "<command-args",
    "<local-command-stdout",
    # Emitted in the same block as the three <command-* tags above, so
    # omitting it filtered one slash-command invocation inconsistently.
    # Named individually rather than broadened to "<local-command": the
    # wider stem would also eat a belief that opens by naming the tag.
    # Other harness tags (<bash-input, <bash-stdout, <user-prompt-submit-hook)
    # are NOT added here — they are a separate inventory, not this block.
    "<local-command-caveat",
)

# Patterns that ingest and `cut_relay` both read. Ingest imports them.

# #1649: harness blocks that reach a transcript inside a *user* record. A
# background task's completion notice carries the task agent's report in its
# `<result>`; another session's message arrives in `<cross-session-message>`;
# `<bash-stdout>`, `<tool-result>` and the rest carry machine output. None
# of it is user speech. A harness block opens on its own line, so only a
# tag at the start of a line is cut: a tag a user mentions mid-sentence is
# their text. The list is checked against real session files, not guessed.
HARNESS_BLOCK_TAGS: Final[tuple[str, ...]] = (
    "task-notification", "system-reminder", "tool-result",
    "cross-session-message", "aelfrice-worker-context",
    # A notice's own parts, cut even when its wrapper is missing.
    "task-id", "tool-use-id", "output-file", "status", "summary", "result",
    "usage",
    "bash-input", "bash-stdout", "bash-stderr",
    "local-command-stdout", "local-command-stderr", "local-command-caveat",
    "user-prompt-submit-hook", "command-name", "command-message",
    "command-args",
)
HARNESS_TAG_ALT: Final[str] = "|".join(re.escape(t) for t in HARNESS_BLOCK_TAGS)
# A slash command: its wrapper is followed by the command's expanded body,
# which is the command's text and not the user's, so the record goes whole.
COMMAND_WRAPPER_RE: Final[re.Pattern[str]] = re.compile(
    r"\A\s*<command-(?:name|message|args)\b", re.IGNORECASE,
)
# The host's own marker lines, cut wherever they sit and nothing more: the
# background-task banner is four fixed lines, and an interrupted request
# leaves one. Matching the lines themselves, not "the paragraph after the
# banner", means a user paragraph next to one is never taken with it.
HOST_MARKER_LINE_RE: Final[re.Pattern[str]] = re.compile(
    r"^[ \t]*(?:"
    r"\[SYSTEM NOTIFICATION[^\]\n]*\]"
    r"|This is an automated background-task event\b[^\n]*"
    r"|Do NOT interpret this as user acknowledgement\b[^\n]*"
    r"|No human input has been received since\b[^\n]*"
    r"|\[Request interrupted by user[^\]\n]*\]"
    r")[ \t]*$\n?",
    re.MULTILINE,
)

# Relay text from other agents: a teammate's brief, a background agent's report,
# and another session's message. The host writes each as a user record. See
# `cut_relay` for when one counts. Names match by ASCII case only: a case-blind
# match also takes the long s (U+017F) for `s`, and a name spelled that way
# doesn't compare equal to its closer's.
RELAY_TAG_NAMES: Final[tuple[str, ...]] = (
    "teammate-message",
    "agent-message",
    "cross-session-message",
)
RELAY_NOTICE_PREFIX: Final[str] = "[Cross-session "
RELAY_PROMPT_PREFIXES: Final[tuple[str, ...]] = (
    *(f"<{tag}" for tag in RELAY_TAG_NAMES),
    RELAY_NOTICE_PREFIX,
)
_RELAY_TAG_ALT: Final[str] = (
    "(?a:" + "|".join(re.escape(tag) for tag in RELAY_TAG_NAMES) + ")"
)
# The tag name ends at whitespace or `>`. Attributes stay on the tag's line, and
# a `>` inside a quoted value doesn't end the tag. The repeat is possessive, so
# it can't back up: a long run of attributes with no `>` costs one pass.
_RELAY_TAG: Final[str] = (
    r"<(" + _RELAY_TAG_ALT + r")"
    r"(?:[^\S\n\r]+[^\s=>/\"'<]+"
    r"(?:=(?:\"[^\"\n\r]*\"|'[^'\n\r]*'|[^\s>/\"'<]*))?)*+"
    r"[^\S\n\r]*>"
)
_RELAY_LEAD: Final[str] = r"[\s\ufeff]*"
_RELAY_LEAD_RE: Final[re.Pattern[str]] = re.compile(_RELAY_LEAD)
# After whitespace, an opening tag with nothing else on its line.
_RELAY_OPENER_RE: Final[re.Pattern[str]] = re.compile(
    _RELAY_LEAD + _RELAY_TAG + r"[^\S\n\r]*(?:\r\n|\n|\r|\Z)", re.IGNORECASE,
)
_RELAY_CLOSER_RE: Final[re.Pattern[str]] = re.compile(
    r"</(" + _RELAY_TAG_ALT + r")[^\S\n\r]*>", re.IGNORECASE,
)
# The rest of a closer's line when only whitespace is left on it. The line has to
# end with LF, CRLF, or the record, which is where ingest's patterns see a line
# start, so a cut never moves the next tag to the start of a line.
_LINE_END_RE: Final[re.Pattern[str]] = re.compile(r"[^\S\n\r]*(?:\r?\n|\Z)")
_RELAY_HINT_RE: Final[re.Pattern[str]] = re.compile(
    _RELAY_LEAD + r"(?:<(?:" + _RELAY_TAG_ALT + r")|" + re.escape(RELAY_NOTICE_PREFIX) + r")",
    re.IGNORECASE,
)
# The host's cross-session notices, by the words its templates fix, after
# whitespace. A notice is one line ending in LF, CRLF, or the record, and the
# whole line goes. A line that only resembles one stays, even one that quotes
# the header.
_CROSS_SESSION_NOTICE: Final[str] = (
    r"(?:"
    r"\[Cross-session delivery notice\] (?:"
    r"(?:Your message to another session was"
    r"|\d+ of your messages to another session were) (?:"
    r"held by that session"
    r"|denied by the recipient user"
    r"|not approved before expiry"
    r"|approved and released to that session"
    r"|refused)"
    r"|Do not resend now: (?:one of your messages to another session was"
    r"|\d+ of your messages to another session were)"
    r" dropped at that session's inbox"
    r")|\[Cross-session idle notice\] (?:"
    r"\"[^\"\n\r]*\"(?:, which you asked to be notified about, (?:is idle now|has exited)"
    r"| is not holding your idle subscription \()"
    r"|No idle signal arrived from \"[^\"\n\r]*\" within"
    r"))"
)
_CROSS_SESSION_NOTICE_RE: Final[re.Pattern[str]] = re.compile(
    _RELAY_LEAD + _CROSS_SESSION_NOTICE + r"[^\n\r]*(?:\r?\n|\Z)",
)
# A notice line that ends at its template's last fixed word, with only
# punctuation and spaces after it. #1877 reads stored rows with it, since a
# word after the template may be the user's.
_NOTICE_TEMPLATE_LINE_RE: Final[re.Pattern[str]] = re.compile(
    _RELAY_LEAD + _CROSS_SESSION_NOTICE + r"[^\w\n\r]*(?:\r?\n|\Z)",
)
_SPACE_RUN_RE: Final[re.Pattern[str]] = re.compile(r"\s*")
_BLANKS_RE: Final[re.Pattern[str]] = re.compile(r"[ \t]*")
# A closed reminder, found the way ingest's reminder pattern finds one. The
# attribute run is bounded, so a flood of unclosed openers stays linear.
_REMINDER_OPENER_RE: Final[re.Pattern[str]] = re.compile(
    r"^[ \t]*<system-reminder\b[^>]{0,2000}>", re.IGNORECASE | re.MULTILINE,
)
_REMINDER_CLOSER_RE: Final[re.Pattern[str]] = re.compile(
    r"</(system-reminder)\s*>", re.IGNORECASE,
)
# The opening part of ingest's reminder and harness block patterns, and the
# harness closer. `_block_spans` reads the rest of each block the way the
# regex engine does.
_REMINDER_TAG_RE: Final[re.Pattern[str]] = re.compile(
    r"^[ \t]*<(system-reminder)\b", re.IGNORECASE | re.MULTILINE,
)
_HARNESS_OPENER_RE: Final[re.Pattern[str]] = re.compile(
    r"^[ \t]*<(" + HARNESS_TAG_ALT + r")\b", re.IGNORECASE | re.MULTILINE,
)
_HARNESS_CLOSER_RE: Final[re.Pattern[str]] = re.compile(
    r"</(" + HARNESS_TAG_ALT + r")\s*>", re.IGNORECASE,
)
_HARNESS_TAG_RE: Final[re.Pattern[str]] = re.compile(
    r"<(?:" + HARNESS_TAG_ALT + r")\b", re.IGNORECASE,
)
# Blank lines and the closed reminders that open lines, from a line start up
# to the first word, read as ingest's reminder pattern reads each one. The
# group is atomic, so a reminder with words after it on its line can't stretch
# to a later closer.
_REMINDER_BLOCK: Final[str] = r"(?>[ \t]*<system-reminder\b[^>]*>.*?</system-reminder\s*>)"
_LEADING_REMINDERS_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:[^\S\n]*\n|" + _REMINDER_BLOCK + r"[^\S\n]*\n)*+" + _REMINDER_BLOCK + "?",
    re.DOTALL | re.IGNORECASE,
)
# A paste's opening tag, as ingest reads one.
_PASTE_OPENER_RE: Final[re.Pattern[str]] = re.compile(
    r"<pasted_content\b[^>\n]{0,200}>", re.IGNORECASE,
)
# #1691: a `<pasted_content>` opening or closing tag, with or without an id.
# The attribute run is bounded, so a flood of unterminated tags stays linear.
# `paste_segments` is its one reader, shared by ingest and the transcript
# logger (#1955) so the two read a paste the same way.
PASTE_TAG_RE: Final[re.Pattern[str]] = re.compile(
    r"<(/?)pasted_content\b[^>\n]{0,200}>", re.IGNORECASE,
)


def paste_segments(text: str) -> list[tuple[int, int, int]]:
    """`text` cut at its paste tags into `(block, start, end)` pieces.

    `block` is -1 for typed text and otherwise the paste's 0-based index.
    The pieces cover `text` in order with every tag left out. A paste runs
    from an opening tag to the next closing tag of any id, or to the end of
    the record when none follows. An opening tag inside a paste is dropped
    and the paste goes on, so its text after the tag is a further piece of
    the same block. A closing tag outside a paste is dropped. Every tag is
    found once, so the scan is linear however many tags there are.
    """
    out: list[tuple[int, int, int]] = []
    pos = 0
    block = -1
    start: int | None = None
    for m in PASTE_TAG_RE.finditer(text):
        closing = m.group(1) == "/"
        if start is None:
            out.append((-1, pos, m.start()))
            if not closing:
                block += 1
                start = m.end()
        else:
            out.append((block, start, m.start()))
            start = None if closing else m.end()
        pos = m.end()
    if start is not None:
        out.append((block, start, len(text)))
    else:
        out.append((-1, pos, len(text)))
    return out


# Opens on its own line, like every harness block: a reminder a user quotes
# mid-sentence is their text (review, PR #1671).
SYSTEM_REMINDER_RE: Final[re.Pattern[str]] = re.compile(
    r"^[ \t]*<system-reminder\b[^>]*>.*?</system-reminder\s*>",
    re.DOTALL | re.IGNORECASE | re.MULTILINE,
)
# A closed block of a harness tag (`HARNESS_BLOCK_TAGS`), from its opening
# line to its closer. Words after the closer on the same line are the user's
# and stay.
HARNESS_BLOCK_RE: Final[re.Pattern[str]] = re.compile(
    r"^[ \t]*<(" + HARNESS_TAG_ALT + r")\b[^>]*>.*?</\1\s*>",
    re.DOTALL | re.IGNORECASE | re.MULTILINE,
)
# A harness opening line whose block never closes: cut from it to the end.
UNCLOSED_HARNESS_RE: Final[re.Pattern[str]] = re.compile(
    r"^[ \t]*<(?:" + HARNESS_TAG_ALT + r")\b[^>]*>.*\Z",
    re.DOTALL | re.IGNORECASE | re.MULTILINE,
)


def _indexed_alt(tags: tuple[str, ...]) -> str:
    """`(?:(t0)|(t1)|...)`, so a match's `lastindex` names its tag."""
    return "(?:" + "|".join("(" + re.escape(t) + ")" for t in tags) + ")"


# The opening and closing tags of ingest's reminder and harness block
# patterns, one group per tag name, for `_exact_block_spans`.
_REMINDER_OPENER_IDX_RE: Final[re.Pattern[str]] = re.compile(
    r"^[ \t]*<" + _indexed_alt(("system-reminder",)) + r"\b",
    re.IGNORECASE | re.MULTILINE,
)
_REMINDER_CLOSER_IDX_RE: Final[re.Pattern[str]] = re.compile(
    r"</" + _indexed_alt(("system-reminder",)) + r"\s*>", re.IGNORECASE,
)
_HARNESS_OPENER_IDX_RE: Final[re.Pattern[str]] = re.compile(
    r"^[ \t]*<" + _indexed_alt(HARNESS_BLOCK_TAGS) + r"\b",
    re.IGNORECASE | re.MULTILINE,
)
_HARNESS_CLOSER_IDX_RE: Final[re.Pattern[str]] = re.compile(
    r"</" + _indexed_alt(HARNESS_BLOCK_TAGS) + r"\s*>", re.IGNORECASE,
)
# The regex engine's own case-blind backreference, applied to two names
# joined by a NUL, which no tag name holds.
_SAME_NAME_RE: Final[re.Pattern[str]] = re.compile(
    r"([^\x00]*)\x00\1", re.IGNORECASE | re.DOTALL,
)


class _NameClasses:
    """Name classes under the engine's case-blind backreference.

    The backreference accepts a closer name when each of its characters
    lowercases, as the engine lowercases, to the same character as the
    opener name's character at that position. That is equality of the two
    names mapped character by character, so it splits names into classes,
    and each character's class is found once by testing it against one
    member of each class already seen. Few distinct characters can spell a
    tag name, so the tests stay few however many spellings the text holds.
    """

    def __init__(self) -> None:
        self._char: dict[str, int] = {}
        self._reps: list[str] = []
        self._name: dict[str, tuple[int, ...]] = {}

    def _of_char(self, c: str) -> int:
        cid = self._char.get(c)
        if cid is None:
            for i, rep in enumerate(self._reps):
                if _SAME_NAME_RE.fullmatch(c + "\x00" + rep) is not None:
                    cid = i
                    break
            else:
                cid = len(self._reps)
                self._reps.append(c)
            self._char[c] = cid
        return cid

    def of(self, name: str) -> tuple[int, ...]:
        key = self._name.get(name)
        if key is None:
            key = tuple(self._of_char(c) for c in name)
            self._name[name] = key
        return key


def _exact_block_spans(
    text: str,
    opener_re: re.Pattern[str],
    closer_re: re.Pattern[str],
    *,
    backref: bool,
) -> list[tuple[int, int]]:
    """The spans a lazy block pattern removes, for any tag name, linearly.

    `_block_spans` gives up on a name that isn't ASCII, because it compares
    names with `str.lower`. This reads the same blocks the way the pattern
    does: an opener at a line start, the next `>`, then the first closer of
    the same tag after it, with no overlap. With `backref`, as in
    `HARNESS_BLOCK_RE`'s `\\1`, a closer counts only when its name is in
    the opener name's class under the engine's case-blind backreference
    (`_NameClasses`); without it, as in `SYSTEM_REMINDER_RE`, any closer of
    the tag counts. Closers are grouped by tag and class, and each group
    keeps one cursor that only moves forward, so the scan is linear in the
    text: each opener reads one group, and each closer is passed once.
    """
    classes = _NameClasses()

    def group(idx: int, name: str) -> tuple[int, tuple[int, ...]]:
        return (idx, classes.of(name) if backref else ())

    closers: dict[tuple[int, tuple[int, ...]], tuple[list[int], list[int]]] = {}
    for m in closer_re.finditer(text):
        idx = m.lastindex or 0
        found = closers.setdefault(group(idx, m.group(idx)), ([], []))
        found[0].append(m.start())
        found[1].append(m.end())
    cursors: dict[tuple[int, tuple[int, ...]], int] = {}
    spans: list[tuple[int, int]] = []
    gt = -1
    no_gt = False
    done = 0
    for m in opener_re.finditer(text):
        if m.start() < done:
            continue
        idx = m.lastindex or 0
        if not no_gt and gt < m.end():
            gt = text.find(">", m.end())
            no_gt = gt < 0
        if no_gt:
            continue
        key = group(idx, m.group(idx))
        pair = closers.get(key)
        if pair is None:
            continue
        starts, ends = pair
        k = cursors.get(key, 0)
        while k < len(starts) and starts[k] <= gt:
            k += 1
        cursors[key] = k
        if k == len(starts):
            continue
        spans.append((m.start(), ends[k]))
        done = ends[k]
    return spans


def _cut_blocks(
    text: str,
    opener_re: re.Pattern[str],
    closer_re: re.Pattern[str],
    indexed: tuple[re.Pattern[str], re.Pattern[str], bool],
) -> str:
    """A lazy block pattern's `sub("", text)`, computed in one forward scan.

    The pattern, `SYSTEM_REMINDER_RE` or `HARNESS_BLOCK_RE`, rescans the
    rest of the record for every opener that never closes: quadratic on a
    flood of unclosed openers at line starts (#1955). `_block_spans` finds
    the same spans linearly for ASCII tag names, and `_exact_block_spans`
    for any others, from the `indexed` opener, closer and backref setting.
    The output is the text outside the spans.
    """
    found = _block_spans(text, opener_re, closer_re)
    if found is None:
        spans = _exact_block_spans(
            text, indexed[0], indexed[1], backref=indexed[2],
        )
    else:
        spans = list(zip(found[0], found[1]))
    out: list[str] = []
    pos = 0
    for s, e in spans:
        out.append(text[pos:s])
        pos = e
    out.append(text[pos:])
    return "".join(out)


def _cut_unclosed_harness(text: str) -> str:
    """`UNCLOSED_HARNESS_RE.sub("", text)` in linear time.

    The pattern cuts from the first harness opener at a line start that
    has a `>` somewhere after it to the end of the text. A later opener
    has a `>` after it only if the first one does, so only the first
    opener is checked.
    """
    m = _HARNESS_OPENER_RE.search(text)
    if m is None or text.find(">", m.end()) < 0:
        return text
    return text[:m.start()]


def speech_before_pastes(cut: str) -> str | None:
    """A relay-cut user record with all but speech and pastes cut, or None.

    The steps of `ingest._user_speech` between `cut_relay` and reading
    pastes, here so the transcript logger's paste counts (#1955) read the
    same text: the host's marker lines, `<system-reminder>` blocks, and
    harness blocks, closed or not. `cut` is `cut_relay`'s output; each
    caller makes that call itself. None when nothing is left or the record
    is a slash command's wrapper, which ingest drops whole.

    The output equals `SYSTEM_REMINDER_RE`, `HARNESS_BLOCK_RE` and
    `UNCLOSED_HARNESS_RE` applied with `sub`, but each cut is one forward
    scan, so the time is linear in the record's length, whatever the tag
    names are spelled with.
    """
    rest = HOST_MARKER_LINE_RE.sub("", cut)
    rest = _cut_blocks(
        rest, _REMINDER_TAG_RE, _REMINDER_CLOSER_RE,
        (_REMINDER_OPENER_IDX_RE, _REMINDER_CLOSER_IDX_RE, False),
    ).strip()
    if not rest or COMMAND_WRAPPER_RE.match(rest):
        return None
    rest = _cut_blocks(
        rest, _HARNESS_OPENER_RE, _HARNESS_CLOSER_RE,
        (_HARNESS_OPENER_IDX_RE, _HARNESS_CLOSER_IDX_RE, True),
    )
    return _cut_unclosed_harness(rest)


def paste_fields(text: str) -> tuple[int, int]:
    """(pastes ingest reads in a user record, UTF-8 bytes of their text).

    Counted on `speech_before_pastes(cut_relay(text))` with
    `paste_segments`, the text and the rule `ingest._user_speech` uses. The
    bytes leave tags out and keep line breaks. A record with no pastes left,
    or none at all, gives (0, 0). The work is linear in the record's length.
    """
    rest = speech_before_pastes(cut_relay(text))
    if rest is None:
        return 0, 0
    segments = paste_segments(rest)
    blocks = 1 + max((b for b, _, _ in segments), default=-1)
    nbytes = sum(
        len(rest[s:e].encode("utf-8")) for b, s, e in segments if b >= 0
    )
    return blocks, nbytes


class _Reminders:
    """The closed reminders in a record, read from its start as far as asked.

    Each runs from an opener to the first closer after it. An opener inside a
    reminder gives a span that ends at the same closer, so it changes no
    lookup. Spans are kept as two int arrays, and closers are read as needed.
    """

    def __init__(self, text: str) -> None:
        self._openers = _REMINDER_OPENER_RE.finditer(text)
        self._closers = _REMINDER_CLOSER_RE.finditer(text)
        self._opener = next(self._openers, None)
        self._closer = next(self._closers, None)
        self._starts: array[int] = array("q")
        self._ends: array[int] = array("q")

    def hold(self, index: int) -> bool:
        """True when `index` falls inside a closed reminder."""
        while self._opener is not None and self._opener.start() <= index:
            opener = self._opener
            self._opener = next(self._openers, None)
            while self._closer is not None and self._closer.start() < opener.end():
                self._closer = next(self._closers, None)
            if self._closer is None:
                self._opener = None
                break
            self._starts.append(opener.start())
            self._ends.append(self._closer.end())
        at = bisect_right(self._starts, index) - 1
        return at >= 0 and index < self._ends[at]


def cut_relay(text: str) -> str:
    """`text` without the relay blocks it opens with, or `text` unchanged.

    The host writes relay text from other agents, and its own cross-session
    notices, as a user record. A tag named `teammate-message`, `agent-message`,
    or `cross-session-message`, in any ASCII case, counts only at the start of
    the record, after optional whitespace or a byte order mark, and only as an
    opening tag with nothing else on its line.

    - A closed block runs from that opener through the first closer of its tag
      and the end of the closer's line. The closer must come before the first
      paste, and a closer inside a closed `<system-reminder>` doesn't count.
      Text before the closer on its line goes with the block. When anything
      but whitespace follows the closer on its line, or the line ends in a
      lone CR, that block stays and the cut ends before it.
    - A host notice counts the same way: a whole line, ending in LF, CRLF, or
      the record before the first paste, that opens with the host's delivery
      or idle header and the fixed words of one of its templates. The whole
      line goes. A notice line that holds a paste isn't one.
    - The cut repeats while the next thing, after optional whitespace, is
      another such opener or notice.
    - An opener with no closer takes the record up to the first paste, the
      user's own words in it included. A block with a paste inside it reads as
      unclosed, so its relay text after the paste stays.

    Past the cut, the record stays, including any later relay block. A one-line
    block, a tag with prose on its line, a self-closed tag, a name that only
    starts like a tag (`<agent-messages>`), and a tag whose attributes don't
    end on its line aren't openers. A bracketed line that only resembles a
    notice isn't one. A paste is never cut.

    What's left comes back as it was, from the start of the line after the cut.
    Nothing is cut when the cut could make ingest keep less of what's left than
    it keeps of that part in the whole record: when a reminder or harness tag
    left open before the cut has a closer after it, when what's left opens with
    a slash command's wrapper, or when its first word, once marker lines and
    reminders are gone, is a harness tag that a cut would move to a line start.
    A tag name that isn't ASCII also stops the cut. A cut can keep more than
    the whole record does: a harness tag that opens inside the relay and never
    closes takes the rest of the whole record, and it goes with the cut.
    """
    if not _RELAY_HINT_RE.match(text):
        return text
    reminders = _Reminders(text)
    limit = len(text)
    for m in _PASTE_OPENER_RE.finditer(text):
        if not reminders.hold(m.start()):
            limit = m.start()
            break
    pos = 0
    # Each round moves `pos` forward or ends the scan, so the bound is never hit.
    for _ in range(len(text) + 1):
        # Matched to the record's end, so the line can't end at a paste.
        notice = _CROSS_SESSION_NOTICE_RE.match(text, pos)
        if notice and notice.end() <= limit:
            pos = notice.end()
            continue
        opener = _RELAY_OPENER_RE.match(text, pos)
        if not opener:
            break
        tag = opener.group(1).lower()
        closer = next(
            (m for m in _RELAY_CLOSER_RE.finditer(text, opener.end(), limit)
             if m.group(1).lower() == tag and not reminders.hold(m.start())),
            None,
        )
        if closer is None:
            pos = limit
            break
        line_end = _LINE_END_RE.match(text, closer.end())
        if not line_end:
            break
        pos = line_end.end()
    if pos == 0 or not _reads_the_same(text, pos):
        return text
    return text[pos:]


def starts_with_relay_prefix(text: str) -> bool:
    """True when `text` (after leading whitespace/BOM) opens with a relay prefix."""
    lead = _RELAY_LEAD_RE.match(text)
    rest = text[lead.end():] if lead is not None else text
    if not rest:
        return False
    lowered = rest.lower()
    return any(lowered.startswith(prefix.lower()) for prefix in RELAY_PROMPT_PREFIXES)


RELAY_ROW_OPENER: Final[str] = "opener"
RELAY_ROW_NOTICE: Final[str] = "notice"

# The attributes the host writes on each relay tag, which a tag a person types
# seldom carries. All 232 relay openers stored in 24 local stores carry `from`
# and `from-name` (#1877). The other two follow #1875's fixtures.
HOST_RELAY_ATTRIBUTES: Final[dict[str, frozenset[str]]] = {
    "cross-session-message": frozenset({"from", "from-name"}),
    "agent-message": frozenset({"from"}),
    "teammate-message": frozenset({"teammate_id"}),
}
_RELAY_TAG_RE: Final[re.Pattern[str]] = re.compile(_RELAY_TAG, re.IGNORECASE)
_RELAY_NAME_RE: Final[re.Pattern[str]] = re.compile(
    r"<(" + _RELAY_TAG_ALT + r")\b", re.IGNORECASE,
)
# The tag as the host writes it, a narrower form of `_RELAY_TAG`: tag and
# attribute names in lower case, one ASCII space before each attribute, each
# value double-quoted, and `>` right after the last one. `_host_value` checks
# each value. All 232 stored relay openers have this form (#1877).
_HOST_TAG_RE: Final[re.Pattern[str]] = re.compile(
    r"<(" + _RELAY_TAG_ALT + r')((?: [a-z0-9_-]+="[^"]+")+)>',
)
_HOST_ATTRIBUTE_RE: Final[re.Pattern[str]] = re.compile(r' ([a-z0-9_-]+)="([^"]*)"')


def _host_value(value: str) -> bool:
    """True when `value` has no line break `str.splitlines` reads, and a visible character."""
    return value.splitlines() == [value] and any(
        c.isprintable() and not c.isspace() for c in value
    )


def _host_shaped(tag: str) -> bool:
    """True when `tag` is a relay tag in the host's form with its attributes.

    `tag` is the tag alone. A value can't hold `"`, so every name the
    attribute pattern finds is an attribute's own.
    """
    host = _HOST_TAG_RE.fullmatch(tag)
    if host is None:
        return False
    attributes = _HOST_ATTRIBUTE_RE.findall(host.group(2))
    if not all(_host_value(value) for _, value in attributes):
        return False
    return HOST_RELAY_ATTRIBUTES[host.group(1)] <= {name for name, _ in attributes}


def relay_row_shape(text: str) -> str | None:
    """The relay shape one stored sentence holds by itself, or None (#1877).

    A stored row is one sentence and keeps no line breaks. `opener` is a row
    that holds a relay opening tag as `cut_relay` reads one and nothing else,
    in the host's form with the attributes in `HOST_RELAY_ATTRIBUTES`
    (`_HOST_TAG_RE`): the sentence splitter gives
    a tag on its own line a sentence of its own. `notice` is a row that opens
    with one of the host's cross-session notices, by the fixed words
    `cut_relay` reads, and holds no word after its template's last fixed word.
    A bare tag, a tag with words after it in the row, a closer, and a line that
    only resembles a notice give None. The row can't show whether it opened its
    record, so the caller has to.
    """
    opener = _RELAY_OPENER_RE.match(text)
    tag = _RELAY_TAG_RE.search(opener.group(0)) if opener is not None else None
    if (
        opener is not None and tag is not None
        and not text[opener.end():].strip() and _host_shaped(tag.group(0))
    ):
        return RELAY_ROW_OPENER
    if _NOTICE_TEMPLATE_LINE_RE.match(text):
        return RELAY_ROW_NOTICE
    return None


# Where the notice patterns end a line: LF, CRLF, or a lone CR.
_LINE_BREAK_RE: Final[re.Pattern[str]] = re.compile(r"\r\n|\n|\r")


def relay_cut_is_host_shaped(cut: str) -> bool:
    """True when every relay tag and notice line in `cut` is the host's (#1877).

    `cut` is the part `cut_relay` takes from a record. Every relay tag in it,
    opener or not, has to be in the host's form with the attributes in
    `HOST_RELAY_ATTRIBUTES`, and every notice line, ended by LF, CRLF, or CR,
    has to end at its template's last fixed word.
    """
    for m in _RELAY_NAME_RE.finditer(cut):
        tag = _RELAY_TAG_RE.match(cut, m.start())
        if tag is None or not _host_shaped(tag.group(0)):
            return False
    return not any(
        _CROSS_SESSION_NOTICE_RE.match(line) and not _NOTICE_TEMPLATE_LINE_RE.match(line)
        for line in _LINE_BREAK_RE.split(cut)
    )


def _block_spans(
    text: str, opener_re: re.Pattern[str], closer_re: re.Pattern[str],
) -> tuple[array[int], array[int], set[str]] | None:
    """The blocks in `text`, in order, and the tags of openers that never close.

    A block is what ingest's lazy pattern matches: an `opener_re` match, the
    next `>`, and the first `closer_re` match of the same tag after it, with
    no overlap. One forward scan finds them, where the pattern rescans the rest
    of the record for every opener that never closes. None when a tag name
    isn't ASCII, since ingest's case-blind match of one can't be repeated here.
    """
    closers: dict[str, tuple[array[int], array[int]]] = {}
    for m in closer_re.finditer(text):
        name = m.group(1)
        if not name.isascii():
            return None
        found = closers.setdefault(name.lower(), (array("q"), array("q")))
        found[0].append(m.start())
        found[1].append(m.end())
    at = dict.fromkeys(closers, 0)
    starts: array[int] = array("q")
    ends: array[int] = array("q")
    pending: set[str] = set()
    gt = -1
    no_gt = False
    done = 0
    for m in opener_re.finditer(text):
        if m.start() < done:
            continue
        name = m.group(1)
        if not name.isascii():
            return None
        key = name.lower()
        if not no_gt and gt < m.end():
            gt = text.find(">", m.end())
            no_gt = gt < 0
        pair = closers.get(key)
        if no_gt or pair is None:
            pending.add(key)
            continue
        closer_starts, closer_ends = pair
        k = at[key]
        while k < len(closer_starts) and closer_starts[k] <= gt:
            k += 1
        at[key] = k
        if k == len(closer_starts):
            pending.add(key)
            continue
        starts.append(m.start())
        ends.append(closer_ends[k])
        done = closer_ends[k]
    return starts, ends, pending


def _reads_the_same(text: str, pos: int) -> bool:
    """True when ingest keeps no less of `text[pos:]` alone than of that part of `text`.

    Ingest drops host marker lines and closed reminders, strips the record,
    drops a record that opens with a slash command's wrapper, and cuts harness
    blocks that open at a line start. The cut at `pos` changes none of that
    when no reminder or harness tag left open before it has a closer after it,
    the rest doesn't open with a command wrapper, and the part before it holds
    no paste opener. A first word that is a harness tag must also still open
    its line once markers and reminders are gone, or the cut would hand that
    tag the words after it. A closer after the cut stops it even when ingest
    wouldn't pair the two, so this can refuse a cut that was safe. A harness
    tag that never closes inside the part before `pos` takes the rest of
    `text` in ingest, so the part after `pos` alone can keep more.
    """
    if _space_end(text, pos) == len(text):
        return True
    # A marker is a whole line and `pos` starts a line, so dropping the markers
    # from each part gives the record without its markers.
    cut = HOST_MARKER_LINE_RE.sub("", text[:pos])
    rest = HOST_MARKER_LINE_RE.sub("", text[pos:])
    found = _block_spans(cut, _REMINDER_TAG_RE, _REMINDER_CLOSER_RE)
    # An opener left open before the cut may close after it.
    if found is None or (found[2] and _REMINDER_CLOSER_RE.search(rest)):
        return False
    kept: list[str] = []
    prev = 0
    for start, end in zip(found[0], found[1]):
        kept.append(cut[prev:start])
        prev = end
    kept.append(cut[prev:])
    cut = "".join(kept)
    lead = _space_end(cut, 0)
    # The rest opens a line, and so does what follows its leading blank lines
    # and reminders, since a reminder goes with the spaces before it.
    run = _LEADING_REMINDERS_RE.match(rest)
    first = run.end() if run else 0
    blanks = _BLANKS_RE.match(rest, first)
    first = blanks.end() if blanks else first
    opens_line = first == len(rest) or not rest[first].isspace()
    first = _space_end(rest, first)
    if first == len(rest):
        return True
    if (
        COMMAND_WRAPPER_RE.match(rest[first:first + 32])
        or (not opens_line and _HARNESS_TAG_RE.match(rest, first))
        or _PASTE_OPENER_RE.search(cut, lead)
    ):
        return False
    # Ingest reads harness blocks in the stripped record, where `lead` is 0.
    found = _block_spans(cut[lead:], _HARNESS_OPENER_RE, _HARNESS_CLOSER_RE)
    return found is not None and not any(
        re.compile(r"</" + re.escape(tag) + r"\s*>", re.IGNORECASE).search(rest)
        for tag in found[2]
    )


def _space_end(text: str, pos: int) -> int:
    """Where the whitespace run that starts at `pos` ends."""
    space = _SPACE_RUN_RE.match(text, pos)
    return space.end() if space else pos


# #1025: a sentence that begins with a CLOSING tag ("</…") is a stray
# harness fragment (e.g. "</task-notification>", "</event>"). No prose
# belief starts with a closing tag, so this is high-precision.
_TRANSCRIPT_CLOSING_TAG_PREFIX: Final[str] = "</"

# #1025: box-drawing glyphs begin rendered table/tree borders that some
# transcript surfaces emit (┌─┐ ├ │ …). A leading box glyph marks a
# layout fragment, never a belief.
_TRANSCRIPT_BOXDRAW_CHARS: Final[frozenset[str]] = frozenset("┌┐└┘├┤┬┴┼─│╭╮╰╯╞╡═")

# Single-word capitalised gerund followed by a full stop: "Polling.", "Running."
_TRANSCRIPT_PROGRESS_RE: Final[re.Pattern[str]] = re.compile(
    r"^[A-Z][a-z]+ing\.$"
)

# Agent ack emit: bare keyword or keyword + optional short trailing text.
# Kept as the *candidate* pattern only — matching it is necessary but no
# longer sufficient (#1371 §1). See `_looks_like_written_prose`.
_TRANSCRIPT_ACK_RE: Final[re.Pattern[str]] = re.compile(
    r"^(Yes|No|Standing by|Ready|Nothing|Polling)( .{0,40})?\.?$"
)

# The ack keyword with nothing after it. Always contentless.
_TRANSCRIPT_ACK_BARE_RE: Final[re.Pattern[str]] = re.compile(
    r"^(Yes|No|Standing by|Ready|Nothing|Polling)\.?$"
)

# #1371 §1. Terminal sentence punctuation is what separates *written prose*
# from a pasted command or a chat ack, and it is the one signal that
# distinguishes the two populations without a growing denylist:
#
#   "No telemetry, no network calls, no accounts."  <- a durable belief
#   "Yes keep working"                              <- a chat ack
#   "git push is forbidden on main."                <- a durable belief
#   "git add ."                                     <- a pasted command
#
# The word-character requirement before the stop is what keeps `git add .`
# and `cd /tmp/.` on the noise side: their trailing dot is an argument, not
# a full stop. Measured over 17,592 user sentences from this repo's own
# archived transcripts, this rescues 19 rows — 10 distinct sentences,
# because three of them recur four times each — while introducing zero new
# discards, and it changes nothing for the 135 shell-prefixed rows, which
# all stay discarded. That zero is a limit of the rule and not a property
# of the population; `is_transcript_scaffolding` below carries the reason
# and the two counterexamples. Do not read it as "those 135 are all
# genuine pasted commands".
#
# Not all ten are the same kind of thing, and the earlier claim that every
# rescued row was real content was wrong. Two are the product's own policy
# statements ("No telemetry, no network calls, no accounts.", "No action
# required after aelf setup.", 8 of the 19 rows); two are operator
# directives ("No work around.", the #1371 §1 acceptance case); and six —
# 9 of the 19 rows — are **ephemeral session status** ("No failures yet.",
# "No mutations attempted."), true of one run and of nothing after it.
# Driven through the real ingest path (`ingest_jsonl` with role="user",
# source_label="transcript") those six store as `factual`/`user_transcript`
# at alpha=3.0, beta=1.0, i.e. a posterior mean of 0.75. `user_transcript`,
# not `agent_inferred`: `derive()` routes a role=user transcript row to the
# undeflated USER_SOURCE prior (#888), so nothing scales alpha down and the
# rows land at origin rank 3 rather than 1. That is a real percolation
# concern, and a different signal class from the ack and shell arms this
# rule addresses.
# It is disclosed rather than filtered here: a recency/scope rule for
# session status is its own change, not a clause bolted onto a punctuation
# test. An eleventh rescued sentence *was* a pure acknowledgement; it is
# now a member of `_TRANSCRIPT_ACK_PHRASES` below.
#
# #1490 — the split above is stamped, and it is NOT reproducible today.
#
#   measurement of record   6 distinct / 9 rows, 17,628 sentences
#                           corpus_sha256 3ad68670ef811ff62ba885c68356d12a
#                                         4241fa6aa8730779e8ee796bc2fac2eb
#                           tree c6f0c0c3, dirty=false, 2026-08-12
#   re-run 2026-08-19       0 distinct / 0 rows, 18 sentences
#                           corpus_sha256 cffcf5572f2c7da57041734d4071990a
#                                         6bd44f0047d3dd680e1edda69217c6fa
#
# Both are recorded because the second does not supersede the first. The
# transcript archive behind the 17,628-sentence corpus was removed from disk
# around 2026-08-13 — not by rotation; `transcript_logger` contains no
# pruning code — so the figure of record cannot be re-derived, and today's
# 18-sentence archive is too small to say anything. Quoting only the fresh
# run would report a degenerate corpus as the finding; quoting only the old
# one would imply it is still checkable.
#
# The population was flat across corpus growth before the loss (6 distinct at
# both 17,592 and 17,628 sentences), which is the reason this stayed a
# disclosure rather than becoming a filter.
#
# `benchmarks/transcript_noise_admission.py` now reports the rescued set split
# by kind (`rescue_buckets_distinct`). CI can never watch that number, because
# the corpus is an untracked local archive, so its `unclassified` column is
# the only growth signal available: a rise there means the three classes above
# have stopped describing what the filter admits.
_TRANSCRIPT_PROSE_END_RE: Final[re.Pattern[str]] = re.compile(r"[\w)\"']\.$")

# Genuine acknowledgements that *do* carry terminal punctuation, so the
# prose test alone would rescue them. A closed set rather than a pattern:
# each is a complete contentless utterance, and the list only grows by
# someone naming a specific phrase.
_TRANSCRIPT_ACK_PHRASES: Final[frozenset[str]] = frozenset({
    "Ready when you are.",
    "Nothing to report.",
    "Polling for results.",
    "No changes needed.",
    "Nothing further.",
    "No problem.",
    "Standing by for your direction.",
    "Yes that's what I want you to do.",
})

# The allowlist is matched by equality, so a typographic apostrophe would
# walk straight past it — and that is the form the corpus actually carries:
# the one occurrence of the phrase above in this repo's archived transcripts
# is "Yes that’s …", because the operator's keyboard substitutes it.
# Folded rather than listed twice, so a phrase cannot be half-covered.
_APOSTROPHE_FOLD: Final[dict[int, str]] = str.maketrans({"’": "'"})

# #2214: conversational transcript noise that slips past `?`-only question
# detection and the #1371 ack allowlist (which is pinned at 8 entries).
# High-precision, length-capped, and guarded against durable policy words so
# project rules, directives, and architectural facts are never dropped.
_CONV_POLICY_GUARD_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:always|never|must|shall|should|requires?|required|forbidden|"
    r"prohibited|mandatory|whenever|unless|until|only|after|before|without|"
    r"except|instead|every\s+time)\b",
    re.IGNORECASE,
)
_TRANSCRIPT_CONV_ACK_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:(?:ok(?:ay)?|alright|all\s+right|sure|cool|great|good|yes|yeah|yep|no|nope|nah)[,!]?\s+)?"
    r"(?:ok(?:ay)?|sure(?:\s+thing)?|sounds\s+(?:good|great|right|fair|reasonable)"
    r"|looks\s+(?:good|great)(?:\s+to\s+me)?|lgtm|got\s+it|makes\s+sense"
    r"|all\s+good|fair\s+enough|will\s+do|understood|copy\s+that|acknowledged"
    r"|thanks?(?:\s+a\s+lot|\s+so\s+much)?|thank\s+you(?:\s+so\s+much)?"
    r"|cool|nice|great|awesome|perfect|alright|all\s+right|yep|yeah|yup|nah|nope"
    r"|fine\s+by\s+me|works\s+for\s+me|good(?:\s+to\s+go)?|please\s+verify)[.!?]*$",
    re.IGNORECASE,
)
_TRANSCRIPT_STATUS_QUESTION_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:(?:ok(?:ay)?|hey|so|good)[,!\s]+)*"
    r"(?:what(?:'?s|\s+is)\s+(?:the\s+)?(?:status|state|progress|latest|update|eta)"
    r"(?:\s+(?:of|on|with|for)\b[^\n!?]*)?"
    r"|what(?:'?s|\s+is)\s+next(?:\s+[^\n!?]*)?"
    r"|how(?:'?s|\s+is)\s+(?:that|it|this|the\s+\S+(?:\s+\S+){0,4})\s+(?:going|looking|coming\s+along)\b[^\n!?]*"
    r"|any\s+updates?(?:\s+(?:on|for|about)\b[^\n!?]*)?"
    r"|where\s+(?:are\s+we|do\s+we\s+stand)(?:\s+(?:on|with|at)\b[^\n!?]*)?)[.!?]*$",
    re.IGNORECASE,
)
_TRANSCRIPT_SESSION_STATUS_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:(?:ok(?:ay)?|alright|all\s+right|cool|great|hey|so)[,!\s]+)*"
    r"(?:(?:i'?m|i\s+am)\s+(?:(?:back|here|ready)(?:\s+now)?|looking\s+at\s+it|checking\s+now"
    r"|(?:in|on)\s+(?:the|a|my|this)\s+(?:[^.!?;]{0,40}\s+)?"
    r"(?:session|terminal|shell|window|tab|pane|branch|worktree|repo|dir|directory|folder|vm)(?:\s+(?:now|here))?)"
    r"|(?:ok(?:ay)?|alright|all\s+right)[,!\s]+(?:i'?m|i\s+am)\s+(?:in|on|at|back|here|ready|done|good|set)\b[^.!?;]{0,60})[.!?]*$",
    re.IGNORECASE,
)
_TRANSCRIPT_BARE_IMPERATIVE_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:(?:ok(?:ay)?|alright|all\s+right|good|great|sure|yes|yeah|yep|please|now|then)[,!\s]+)*"
    r"(?:let'?s\s+)?"
    r"(?:(?:proceed|continue|carry\s+on)(?:\s+(?:with|on|to)(?:\s+[a-z0-9_-]+){1,5})?"
    r"|go\s+ahead(?:\s+(?:and|with)(?:\s+[a-z0-9_-]+){1,5})?"
    r"|keep\s+going(?:\s+(?:with|on)(?:\s+[a-z0-9_-]+){1,4})?"
    r"|go\s+(?:for|with)\s+(?:it|that|this)(?:\s+(?:now|please))?"
    r"|(?:do|run|ship|send|push|merge|try|check|fix|verify|test|start|stop|resume|restart)"
    r"\s+(?:it|that|this)(?:\s+(?:now|please|again))?)[.!?]*$",
    re.IGNORECASE,
)
_CONV_STATUS_QUESTION_MAX_CHARS: Final[int] = 120
_CONV_SESSION_STATUS_MAX_CHARS: Final[int] = 100
_CONV_BARE_IMPERATIVE_MAX_CHARS: Final[int] = 65


def is_bare_lead_ack_noise(sentence: str) -> bool:
    """True when `sentence` following a bare lead ('Nope.', 'No.') is pure ack noise (#2214).

    Deliberately excludes `_TRANSCRIPT_ACK_RE` ('No <40 chars>') so unpunctuated
    prohibitions like 'Nope.\\nNo network calls' are preserved as corrections.
    """
    stripped = sentence.strip()
    if not stripped:
        return False
    folded = stripped.translate(_APOSTROPHE_FOLD)
    if _TRANSCRIPT_ACK_BARE_RE.match(stripped) is not None:
        return True
    if folded in _TRANSCRIPT_ACK_PHRASES:
        return True
    return _TRANSCRIPT_CONV_ACK_RE.match(folded) is not None


def is_transcript_ack_noise(sentence: str) -> bool:
    """True when `sentence` is a contentless conversational acknowledgment (#2214)."""
    stripped = sentence.strip()
    if not stripped:
        return False
    if is_bare_lead_ack_noise(stripped):
        return True
    return (
        _TRANSCRIPT_ACK_RE.match(stripped) is not None
        and not _looks_like_written_prose(stripped)
    )


def is_conversational_transcript_noise(sentence: str) -> bool:
    """True for ephemeral conversational prompts, status remarks, or bare turn imperatives (#2214)."""
    stripped = sentence.strip()
    if not stripped:
        return False
    if is_transcript_ack_noise(stripped):
        return True
    folded = stripped.translate(_APOSTROPHE_FOLD)
    if len(folded) <= _CONV_STATUS_QUESTION_MAX_CHARS and _TRANSCRIPT_STATUS_QUESTION_RE.match(folded) is not None:
        return True
    if _CONV_POLICY_GUARD_RE.search(folded) is not None:
        return False
    if len(folded) <= _CONV_SESSION_STATUS_MAX_CHARS and _TRANSCRIPT_SESSION_STATUS_RE.match(folded) is not None:
        return True
    if len(folded) <= _CONV_BARE_IMPERATIVE_MAX_CHARS and _TRANSCRIPT_BARE_IMPERATIVE_RE.match(folded) is not None:
        return True
    return False


def _looks_like_written_prose(sentence: str) -> bool:
    """True when `sentence` ends the way a written sentence ends.

    A word character (or a closing bracket / quote) immediately followed
    by a full stop. `git add .` and `cd /tmp/.` fail this because the dot
    follows a space or a slash.
    """
    return _TRANSCRIPT_PROSE_END_RE.search(sentence.rstrip()) is not None

# #1081: an orphan section header — a short capitalised phrase terminated
# by a colon with nothing after it ("Recommendation:", "Two paths:",
# "Session summary:"). A stored belief carrying this shape is a stranded
# label: a captured assistant turn was split on sentence boundaries, the
# body landed as separate beliefs, and the header was left content-free.
# High-precision: a real assertion never *ends* at a bare colon (a fact
# with a colon keeps going — "Recommendation: use the cache" has text
# after the colon and is NOT matched). Requires >=2 leading chars so a
# lone-letter label with a formula ("K:") cannot match, and caps the
# phrase at four whitespace/slash-separated words.
_STRANDED_HEADER_RE: Final[re.Pattern[str]] = re.compile(
    r"^[A-Z][A-Za-z0-9]+(?:[ /][A-Za-z0-9]+){0,3}:\s*$"
)

# #1081: a shell-output echo captured verbatim — a line beginning with a
# bare prompt ("$ python run_all.py"). No prose belief opens with "$ ".
_STRANDED_DOLLAR_PROMPT_PREFIX: Final[str] = "$ "



@dataclass(frozen=True)
class NoiseConfig:
    """Configuration surface for the noise filter.

    All defaults match the v1.0.1 ship behaviour. A power user
    overrides via a `.aelfrice.toml` file at the project root (or any
    ancestor); see module docstring for the schema. The dataclass
    itself is exposed for tests and library use.

    Disabling a sub-predicate (`drop_<category> = False`) means the
    category never fires. Setting `min_words = 0` disables the
    fragment check (no paragraph has fewer than zero tokens).

    `exclude_words` is a tuple of strings. Each word is compiled to a
    case-insensitive word-boundary regex at construction
    (`\\bword\\b`), so "jso" drops paragraphs containing the standalone
    token "jso" but NOT "json" or "jso-files". Empty tuple by default.

    `exclude_phrases` is a tuple of strings. Each phrase is matched
    case-insensitively as a literal substring anywhere in the text;
    punctuation and whitespace inside the phrase are matched verbatim.
    Empty tuple by default.

    No regex is exposed at the user surface. If you need true regex
    semantics, extend the module — that is a deliberate v1.0.1
    constraint, not an oversight.
    """
    drop_headings: bool = True
    drop_checklists: bool = True
    drop_fragments: bool = True
    drop_license: bool = True
    min_words: int = DEFAULT_MIN_WORDS
    exclude_words: tuple[str, ...] = ()
    exclude_phrases: tuple[str, ...] = ()
    # Internal pre-compiled forms. Populated in __post_init__ so the
    # hot path (is_noise) does no work per call.
    _word_patterns: tuple[re.Pattern[str], ...] = field(
        default=(), init=False, repr=False, compare=False,
    )
    _phrase_lowers: tuple[str, ...] = field(
        default=(), init=False, repr=False, compare=False,
    )

    def __post_init__(self) -> None:
        compiled = tuple(
            re.compile(rf"\b{re.escape(w)}\b", re.IGNORECASE)
            for w in self.exclude_words
            if w
        )
        lowers = tuple(p.lower() for p in self.exclude_phrases if p)
        # frozen=True forbids normal assignment; use object.__setattr__.
        object.__setattr__(self, "_word_patterns", compiled)
        object.__setattr__(self, "_phrase_lowers", lowers)

    @classmethod
    def default(cls) -> "NoiseConfig":
        """Return the canonical v1.0.1 configuration."""
        return cls()

    @classmethod
    def from_mapping(
        cls,
        section: Mapping[str, Any],
        *,
        stderr: IO[str] | None = None,
    ) -> "NoiseConfig":
        """Build from a parsed `[noise]` table.

        Tolerant of unknown keys (forward-compat) and wrong-typed
        values (skip-and-warn). Non-string entries in `exclude_words`
        or `exclude_phrases` are skipped individually; the rest of
        the config still loads.
        """
        serr: IO[str] = stderr if stderr is not None else sys.stderr

        disabled = _parse_string_list(
            section, "disable", stderr=serr,
        )
        disabled_lower = {s.lower() for s in disabled}

        min_words_raw = section.get("min_words", DEFAULT_MIN_WORDS)
        if not isinstance(min_words_raw, int) or isinstance(
            min_words_raw, bool
        ):
            print(
                f"aelfrice noise_filter: ignoring [noise] min_words "
                f"(expected int, got {type(min_words_raw).__name__})",
                file=serr,
            )
            min_words = DEFAULT_MIN_WORDS
        else:
            min_words = max(0, min_words_raw)

        words = _parse_string_list(
            section, "exclude_words", stderr=serr,
        )
        phrases = _parse_string_list(
            section, "exclude_phrases", stderr=serr,
        )

        return cls(
            drop_headings="headings" not in disabled_lower,
            drop_checklists="checklists" not in disabled_lower,
            drop_fragments="fragments" not in disabled_lower,
            drop_license="license" not in disabled_lower,
            min_words=min_words,
            exclude_words=tuple(words),
            exclude_phrases=tuple(phrases),
        )

    @classmethod
    def from_toml_path(
        cls,
        path: Path,
        *,
        stderr: IO[str] | None = None,
    ) -> "NoiseConfig":
        """Load a NoiseConfig from a specific `.aelfrice.toml` path.

        Reads the file, parses TOML, looks for the `[noise]` table.
        Returns the default config if the file is missing, unreadable,
        malformed, or has no `[noise]` table. All failures trace to
        `stderr` (defaults to `sys.stderr`); none raise.
        """
        serr: IO[str] = stderr if stderr is not None else sys.stderr
        try:
            raw = path.read_bytes()
        except (OSError, PermissionError) as exc:
            print(
                f"aelfrice noise_filter: cannot read {path}: {exc}",
                file=serr,
            )
            return cls.default()
        try:
            parsed = tomllib.loads(raw.decode("utf-8", errors="replace"))
        except tomllib.TOMLDecodeError as exc:
            print(
                f"aelfrice noise_filter: malformed TOML in {path}: {exc}",
                file=serr,
            )
            return cls.default()
        section = parsed.get("noise", {})
        if not isinstance(section, dict):
            print(
                f"aelfrice noise_filter: [noise] in {path} is not a table",
                file=serr,
            )
            return cls.default()
        return cls.from_mapping(section, stderr=serr)

    @classmethod
    def discover(
        cls,
        start: Path | None = None,
        *,
        stderr: IO[str] | None = None,
    ) -> "NoiseConfig":
        """Walk up from `start` looking for `.aelfrice.toml`.

        First file found wins. If none is found before the walk hits
        the project boundary (`config_discovery.discover_config`, whose
        docstring states the stop rules), the default config is
        returned. `start=None` uses the current working directory.
        """
        # Shared discovery (#1304): inside a `config_discovery_scope`
        # N readers cost one walk instead of N. Semantics unchanged —
        # the loop this replaces already stopped at the first
        # `.aelfrice.toml` it found and never continued past it.
        candidate = discover_config(start)
        if candidate is not None:
            return cls.from_toml_path(candidate, stderr=stderr)
        return cls.default()


_DEFAULT_CONFIG: Final[NoiseConfig] = NoiseConfig.default()


def _resolve(config: NoiseConfig | None) -> NoiseConfig:
    return config if config is not None else _DEFAULT_CONFIG


def _parse_string_list(
    section: Mapping[str, Any],
    key: str,
    *,
    stderr: IO[str],
) -> list[str]:
    """Pull a list-of-strings field from a TOML section. Tolerant: a
    missing key returns []; a non-list value warns and returns [];
    non-string entries inside the list are dropped with a warning."""
    raw = section.get(key, [])
    if not isinstance(raw, list):
        print(
            f"aelfrice noise_filter: ignoring [noise] {key} "
            f"(expected list, got {type(raw).__name__})",
            file=stderr,
        )
        return []
    out: list[str] = []
    for item in raw:  # type: ignore[union-attr]
        if isinstance(item, str):
            out.append(item)
        else:
            print(
                f"aelfrice noise_filter: skipping non-string entry "
                f"in [noise] {key}",
                file=stderr,
            )
    return out


def _matches_configured_noise(text: str, cfg: NoiseConfig) -> bool:
    """Check category and user-pattern noise rules under resolved `cfg`."""
    if cfg.drop_headings and is_heading_block(text, cfg):
        return True
    if cfg.drop_checklists and is_checklist_block(text, cfg):
        return True
    if cfg.drop_fragments and is_three_word_fragment(text, cfg):
        return True
    if cfg.drop_license and is_license_boilerplate(text, cfg):
        return True
    if cfg._word_patterns and any(
        p.search(text) is not None for p in cfg._word_patterns
    ):
        return True
    if cfg._phrase_lowers:
        text_lower = text.lower()
        if any(phr in text_lower for phr in cfg._phrase_lowers):
            return True
    return False


def is_noise(text: str, config: NoiseConfig | None = None) -> bool:
    """Return True if `text` should be dropped before classification.

    Empty or whitespace-only text is noise unconditionally
    (cannot be opted out via config). Otherwise: short-circuit on
    the four categories under `config`; first match wins. User
    `exclude_words` and `exclude_phrases` run last.
    """
    if not text or not text.strip():
        return True
    non_empty_lines = [ln for ln in text.splitlines() if ln.strip()]
    if non_empty_lines and all(is_used_memory_marker_line(ln) for ln in non_empty_lines):
        return True
    return _matches_configured_noise(text, _resolve(config))


def is_three_word_fragment(
    text: str, config: NoiseConfig | None = None,
) -> bool:
    """True when `text` has fewer than `config.min_words` whitespace tokens."""
    cfg = _resolve(config)
    return len(text.split()) < cfg.min_words


def is_heading_block(
    text: str, config: NoiseConfig | None = None,
) -> bool:
    """True when every non-empty line in `text` is a markdown heading.

    A paragraph that mixes heading and prose returns False — only
    pure heading runs are filtered. The `config` argument is currently
    only consulted for forward-compatibility; the heading regex itself
    is fixed by the markdown spec.
    """
    _ = config
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return False
    return all(_HEADING_RE.match(ln) is not None for ln in lines)


def is_checklist_block(
    text: str, config: NoiseConfig | None = None,
) -> bool:
    """True when every non-empty line in `text` is a checklist item.

    A paragraph that mixes a task-list line with prose returns False.
    `config` reserved for forward-compatibility.
    """
    _ = config
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return False
    return all(_CHECKLIST_RE.match(ln) is not None for ln in lines)


def is_license_boilerplate(
    text: str, config: NoiseConfig | None = None,
) -> bool:
    """True when `text` matches any of the seven license signatures.

    Conservative: only well-known license-preamble phrases match.
    Casual mentions of copyright in prose ("copyright disputes are
    a frequent issue in this domain") will not match because none
    of the seven patterns picks up a bare word.
    `config` reserved for forward-compatibility.
    """
    _ = config
    return any(p.search(text) is not None for p in _LICENSE_PATTERNS)


def is_transcript_noise(sentence: str) -> bool:
    """Return True if `sentence` is transcript scaffolding, not a belief.

    Checks five categories in order; first match returns True:

    1. **Shell-command shape** — starts with a recognised shell prefix
       (`cd /`, `git `, `gh `, `uv run`, `pytest`, `python `) and does
       *not* end like a written sentence. Match is case-sensitive and
       position-anchored at index 0; the prose escape hatch (#1371 §1)
       is what keeps `pytest is the only test runner we support.` while
       still dropping `git add .`.
    2. **Tool-call rendering glyph** — starts with ⏺ (U+23FA).
    3. **Pseudo-XML structural tags** — starts with `<worktree`,
       `<output-file`, `<task-`, `<summary>Background`,
       `<summary>Monitor`, or a harness tool/usage tag (`<tool-use-id`,
       `<usage`, `<event`, `<total_tokens`); OR begins with a closing
       tag (`</…`) or a box-drawing glyph (┌─┐ …) — both stray
       harness layout fragments (#1025).
    4. **Single-word progress emit** — matches `^[A-Z][a-z]+ing\\.$`
       (a lone capitalised gerund and a full stop, nothing else).
    5. **Agent ack emit** — a bare keyword
       (`^(Yes|No|Standing by|Ready|Nothing|Polling)\\.?$`), a member of
       the closed `_TRANSCRIPT_ACK_PHRASES` allowlist, or the keyword
       plus a trailing phrase of up to 40 characters that does *not*
       end like a written sentence. The last clause is #1371 §1: the
       old rule allowed 40 characters of arbitrary content, so
       `"No vector embeddings, ever."` read as an acknowledgement.

    All patterns are case-sensitive as written. Empty or whitespace-only
    strings return False (they are handled upstream by `is_noise`).

    Note: orphan section headers ("Recommendation:") and shell-output
    echoes ("$ …") are handled on the ingest path by
    `aelfrice.sentence_partition._looks_like_subfloor_noise` (which correctly demotes
    an *inline* header to edge anchor_text and drops only unanchored
    ones). For the store-cleanup path — where every candidate is already
    a standalone row — see `is_stranded_capture_noise` (#1081).
    """
    if not sentence or not sentence.strip():
        return False

    if is_used_memory_marker_line(sentence):
        return True

    if is_transcript_scaffolding(sentence):
        return True

    # Category 4: single-word progress emit
    if _TRANSCRIPT_PROGRESS_RE.match(sentence) is not None:
        return True

    # Category 5: agent ack emit.
    #
    # #1371 §1: matching the keyword pattern is necessary, not sufficient.
    # The old rule allowed 40 characters of *arbitrary* content after the
    # keyword, so it discarded the product's own policy statements —
    # "No vector embeddings, ever.", "No telemetry, no network calls, no
    # accounts.". Of the 32 rows it dropped across 17,592 archived user
    # sentences, 19 are rescued here — 10 distinct sentences, not all of
    # them durable; see the `_TRANSCRIPT_PROSE_END_RE` block above for the
    # breakdown and for what is knowingly left admitted.
    #
    # A bare keyword is always an ack. A keyword with a continuation is an
    # ack only when it is not written prose (see `_looks_like_written_prose`),
    # which is what separates "Yes keep working" from "No behavior change."
    if is_conversational_transcript_noise(sentence):
        return True

    return False


def is_transcript_scaffolding(sentence: str) -> bool:
    """True for the *structural* transcript-noise categories only (#1371 §1).

    Categories 1, 2, 3 and 3b of `is_transcript_noise`: a pasted shell
    command, a tool-call glyph, a pseudo-XML harness tag, a stray closing
    tag, a box-drawing border.

    Split out because these say something the ack and progress categories
    do not: they mark the **whole payload** as machine-generated, not just
    the sentence they appear in. `transcript_logger` needs that
    distinction — dropping a whole user prompt is right for a
    `<task-notification>` block and wrong for a prompt that merely opens
    with "Yes.".

    Measured on this repo's 6,279 archived user prompts, the 805
    whole-prompt drops the pre-#1371 gate made split **773 structural /
    32 ack / 0 progress**: 759 category 3 (pseudo-XML), 8 category 2
    (glyph), 3 category 1 (pasted command), 3 category 3b (box-draw).
    773 is also exactly the count this predicate returns True for on
    those 805, which is the cross-check that the split is this
    function's and not a re-derivation of it.
    """
    if not sentence or not sentence.strip():
        return False

    if is_used_memory_marker_line(sentence):
        return True

    # Category 1: shell-command shape.
    #
    # #1371 §1: the prefixes are matched by bare `startswith`, so before
    # this any sentence *about* one of these tools was discarded —
    # "pytest is the only test runner we support." A pasted command does
    # not end in prose punctuation and a sentence about one does, which
    # keeps `git add .` on the noise side while rescuing the sentence.
    #
    # Honest scope: unlike the ack arm, this rescues **nothing** on the
    # measured corpus — all 135 shell-prefixed rows (37 distinct) in 17,592 are
    # still discarded. That is a limit of *this* rule, not a property of
    # the population: at least two of those rows are prose about a tool,
    # not pasted commands —
    #
    #   "pytest suites should be extremely fast and deterministically
    #    terminate"
    #   "pytest and pytest-timeout to dev dependencies — unrelated to
    #    #242, should be dropped"
    #
    # — and they stay discarded because they carry no terminal full stop
    # for `_looks_like_written_prose` to find. The transcript logger
    # writes prompts verbatim, so unpunctuated prose is common in this
    # corpus. Closing that needs a signal other than terminal
    # punctuation; do not read the zero as "no false positives remain".
    for prefix in _TRANSCRIPT_SHELL_PREFIXES:
        if sentence.startswith(prefix):
            return not _looks_like_written_prose(sentence)

    # Category 2: tool-call rendering glyph (U+23FA)
    if sentence.startswith(_TRANSCRIPT_GLYPH_PREFIX):
        return True

    # Category 3: pseudo-XML structural tags
    for prefix in _TRANSCRIPT_XML_PREFIXES:
        if sentence.startswith(prefix):
            return True

    # Category 3b (#1025): lone closing tag or box-draw border at the start.
    stripped = sentence.lstrip()
    if stripped.startswith(_TRANSCRIPT_CLOSING_TAG_PREFIX):
        return True
    if stripped and stripped[0] in _TRANSCRIPT_BOXDRAW_CHARS:
        return True

    return False


def is_stranded_capture_noise(sentence: str) -> bool:
    """Return True if a *stored, standalone* belief is capture scaffolding.

    Distinct from `is_transcript_noise` (which runs at the ingest sentence
    boundary, where surrounding sentences give the sub-floor detector the
    context to demote an inline header to edge anchor_text rather than
    drop it). This predicate is for the **store-cleanup / GC path**
    (`aelf doctor prune-noise`): every candidate is already an isolated
    belief row, so there is no neighbour to anchor to and a scaffolding
    shape is unambiguously stranded junk.

    Two high-precision classes (see the module constants for the FP
    reasoning):

    1. **Orphan section header** — a short capitalised phrase ending at a
       bare colon ("Recommendation:", "Two paths:"). Content after the
       colon ("Recommendation: use X") is a real assertion and survives.
    2. **Shell-output echo** — a line beginning with a bare prompt
       ("$ python run_all.py").

    Empty / whitespace-only strings return False (handled upstream).
    """
    if not sentence or not sentence.strip():
        return False

    if is_used_memory_marker_line(sentence):
        return True
    stripped = sentence.lstrip()
    if _STRANDED_HEADER_RE.match(stripped) is not None:
        return True
    if stripped.startswith(_STRANDED_DOLLAR_PROMPT_PREFIX):
        return True
    return False


# Punctuation characters stripped during N-gram tokenisation. We remove
# everything that is not a word character or whitespace so that
# "features," and "features" are treated as the same token.
_PUNCT_RE: Final[re.Pattern[str]] = re.compile(r"[^\w\s]", re.UNICODE)


def _tokenise(text: str) -> list[str]:
    """Lowercase, strip punctuation, split on whitespace.

    Used by `similarity_to_reference` for both the query text and the
    reference document so that tokenisation is symmetric.
    """
    return _PUNCT_RE.sub(" ", text.lower()).split()


def _ngrams(tokens: list[str], n: int) -> frozenset[tuple[str, ...]]:
    """Return the set of unique N-gram tuples from *tokens*.

    A text shorter than *n* tokens produces an empty set, which
    results in a Jaccard score of 0.0 (disjoint — no shared N-grams).
    """
    if len(tokens) < n:
        return frozenset()
    return frozenset(
        tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)
    )


def similarity_to_reference(
    text: str,
    reference_path: Path,
    *,
    n: int = 3,
    threshold: float = 0.6,
) -> tuple[bool, float, str | None]:
    """N-gram Jaccard similarity gate against a reference document.

    Tokenises both ``text`` and the file at ``reference_path`` into
    normalised N-gram windows (default n=3 words, lowercased, with
    punctuation stripped). Computes Jaccard similarity over the
    N-gram sets.

    Returns ``(over_threshold, score, matched_passage_excerpt)``.

    * ``over_threshold`` — True when ``score >= threshold``.
    * ``score`` — Jaccard similarity in [0.0, 1.0].
    * ``matched_passage_excerpt`` — a short excerpt of the best
      matching window from ``text`` when ``over_threshold`` is True,
      else None.

    **Failure mode (important):** this is a *surface-similarity* gate,
    not a *plagiarism* gate. It catches near-verbatim paraphrase —
    re-orderings, minor substitutions, mild expansions of the same
    surface tokens. It does **not** catch semantic paraphrase (content
    reworded into entirely different vocabulary). False positives are
    expected for short technical phrases that legitimately share many
    tokens with the reference (e.g. repeated API names, standard error
    messages). Tune ``threshold`` upward to reduce false positives at
    the cost of sensitivity.

    Mirrors the shape of ``is_noise`` / ``is_three_word_fragment``:
    pure function, no side effects, stdlib only, deterministic across
    re-runs.

    Callers that need only the boolean can write::

        flagged, _, _ = similarity_to_reference(text, ref)

    The ``reference_path`` is read fresh on every call so that the
    caller controls caching. For high-volume use, pre-read the file and
    call ``_ngrams(_tokenise(content), n)`` once, then reuse the
    frozenset.
    """
    ref_text = reference_path.read_text(encoding="utf-8", errors="replace")
    ref_tokens = _tokenise(ref_text)
    ref_set = _ngrams(ref_tokens, n)

    text_tokens = _tokenise(text)
    text_set = _ngrams(text_tokens, n)

    if not text_set and not ref_set:
        # Both sides have fewer than n tokens — no N-grams possible.
        # Treat as perfectly similar (both are empty / trivially the same).
        return (True, 1.0, text.strip()[:120] or None) if text.strip() else (False, 0.0, None)

    union = text_set | ref_set
    if not union:
        return (False, 0.0, None)

    intersection = text_set & ref_set
    score = len(intersection) / len(union)

    over = score >= threshold
    excerpt: str | None = None
    if over:
        # Find the contiguous window of tokens in *text* that contributes
        # the most matching N-grams, then reconstruct a short excerpt.
        best_start = 0
        best_count = 0
        window = n * 5  # ~5x the gram width: enough context without being verbose
        for i in range(max(1, len(text_tokens) - window + 1)):
            chunk = frozenset(
                tuple(text_tokens[j : j + n])
                for j in range(i, min(i + window, len(text_tokens) - n + 1))
            )
            count = len(chunk & ref_set)
            if count > best_count:
                best_count = count
                best_start = i
        end = min(best_start + window, len(text_tokens))
        excerpt = " ".join(text_tokens[best_start:end])[:200]

    return (over, score, excerpt)
