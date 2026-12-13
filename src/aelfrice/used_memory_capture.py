"""Agent-reported used-memory capture (#1236).

Opt-in, capture-only instrumentation behind ``[hook] used_memory_capture``
(``AELFRICE_USED_MEMORY_CAPTURE=1``), off by default per Core #5 Q1/Q2 rulings
and ADR 0006/0028. When enabled:

1. ``UserPromptSubmit`` and ``SessionStart`` memory blocks include a concise
   instruction asking the model to end its response with one final line
   ``AELF-USED: <comma-separated ids>`` (or ``AELF-USED: none``).
2. ``Stop`` extracts the trailing ``AELF-USED:`` line from the assistant reply,
   records turn-level compliance metrics in ``used_memory_reports``, and stamps
   ``referenced`` (``1``/``0``) on matching ``injection_events`` rows without
   modifying any belief ``alpha``/``beta`` posteriors.
"""
from __future__ import annotations

import os
import re
import sys
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Final, cast

from aelfrice.config_discovery import discover_config

SECTION: Final[str] = "hook"
USED_MEMORY_CAPTURE_KEY: Final[str] = "used_memory_capture"
ENV_USED_MEMORY_CAPTURE: Final[str] = "AELFRICE_USED_MEMORY_CAPTURE"

USED_MEMORY_MARKER_PREFIX: Final[str] = "AELF-USED:"
USED_MEMORY_INSTRUCTION: Final[str] = (
    'End your response with one final line `AELF-USED: ` followed by '
    'the comma-separated ids of the `<belief id="...">` memories you '
    'relied on, or `none` if you relied on none.'
)

_ENV_TRUTHY: Final[frozenset[str]] = frozenset({"1", "true", "yes", "on"})
_ENV_FALSY: Final[frozenset[str]] = frozenset({"0", "false", "no", "off"})

# Match a single line carrying the AELF-USED protocol marker. Accepts an
# optional list bullet, bolding, or surrounding inline-code backticks so minor
# markdown wrapping by a model still parses cleanly, while anchoring the match
# to the start of the line so prose mentioning `AELF-USED:` mid-sentence does
# not trigger.
_MARKER_LINE_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:[-*]\s+)?(?:`|\*{1,2})?\s*AELF-USED\s*(?:\*{1,2})?\s*:\s*(?P<body>.*?)\s*(?:`|\*{1,2})?\s*$",
    re.IGNORECASE,
)
_EMPTY_REPORT_VALUES: Final[frozenset[str]] = frozenset(
    {"", "none", "(none)", "n/a", "[]"}
)
_ID_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"[\s,]+")
_ID_STRIP_CHARS: Final[str] = " \t\r\n`'\"[]().,;"


@dataclass(frozen=True)
class ParsedUsedMemoryReport:
    """Result of parsing an assistant reply for a trailing ``AELF-USED:`` line."""

    marker_present: bool
    reported_ids: tuple[str, ...]


def _env_override(env: Mapping[str, str] | None) -> bool | None:
    """Return True/False when ``ENV_USED_MEMORY_CAPTURE`` is recognised, else None."""
    src = env if env is not None else os.environ
    raw = src.get(ENV_USED_MEMORY_CAPTURE)
    if raw is None:
        return None
    norm = raw.strip().lower()
    if norm in _ENV_TRUTHY:
        return True
    if norm in _ENV_FALSY:
        return False
    return None


def _read_toml(start: Path | None, stderr: IO[str]) -> bool | None:
    """Read ``[hook] used_memory_capture`` from the nearest ``.aelfrice.toml``.

    Returns None when the file, section, or key is absent, malformed, or not
    a boolean. Never raises.
    """
    candidate = discover_config(start)
    if candidate is None:
        return None
    try:
        parsed: dict[str, Any] = tomllib.loads(
            candidate.read_bytes().decode("utf-8", errors="replace"),
        )
    except (OSError, tomllib.TOMLDecodeError) as exc:
        print(
            f"aelfrice used_memory_capture: cannot read {candidate}: {exc}",
            file=stderr,
        )
        return None
    section_obj: Any = parsed.get(SECTION, {})
    if not isinstance(section_obj, dict):
        return None
    val: Any = cast(dict[str, Any], section_obj).get(USED_MEMORY_CAPTURE_KEY)
    return val if isinstance(val, bool) else None


def is_used_memory_capture_enabled(
    *,
    start: Path | None = None,
    env: Mapping[str, str] | None = None,
    stderr: IO[str] | None = None,
) -> bool:
    """Resolve the opt-in flag. Precedence: env > TOML > False."""
    override = _env_override(env)
    if override is not None:
        return override
    serr = stderr if stderr is not None else sys.stderr
    from_toml = _read_toml(start, serr)
    return from_toml if from_toml is not None else False


def is_used_memory_marker_line(line: str) -> bool:
    """True when ``line`` is an ``AELF-USED:`` reporting line."""
    return bool(line) and _MARKER_LINE_RE.match(line.strip()) is not None


def parse_used_memory_report(assistant_text: str | None) -> ParsedUsedMemoryReport:
    """Extract the trailing ``AELF-USED:`` report from ``assistant_text``.

    Only inspects the final non-empty line so earlier occurrences in prose,
    code blocks, or documentation are never treated as the turn's report.
    """
    if not assistant_text:
        return ParsedUsedMemoryReport(marker_present=False, reported_ids=())
    last_line = ""
    for raw_line in reversed(assistant_text.splitlines()):
        stripped = raw_line.strip()
        if stripped:
            last_line = stripped
            break
    if not last_line:
        return ParsedUsedMemoryReport(marker_present=False, reported_ids=())
    match = _MARKER_LINE_RE.match(last_line)
    if match is None:
        return ParsedUsedMemoryReport(marker_present=False, reported_ids=())
    body = match.group("body").strip().strip("`").strip()
    if body.rstrip(".").strip().lower() in _EMPTY_REPORT_VALUES:
        return ParsedUsedMemoryReport(marker_present=True, reported_ids=())
    seen: set[str] = set()
    ids: list[str] = []
    for raw_tok in _ID_SPLIT_RE.split(body):
        tok = raw_tok.strip(_ID_STRIP_CHARS)
        if not tok or tok.lower() == "none":
            continue
        if tok not in seen:
            seen.add(tok)
            ids.append(tok)
    return ParsedUsedMemoryReport(marker_present=True, reported_ids=tuple(ids))


__all__ = [
    "ENV_USED_MEMORY_CAPTURE",
    "ParsedUsedMemoryReport",
    "SECTION",
    "USED_MEMORY_CAPTURE_KEY",
    "USED_MEMORY_INSTRUCTION",
    "USED_MEMORY_MARKER_PREFIX",
    "is_used_memory_capture_enabled",
    "is_used_memory_marker_line",
    "parse_used_memory_report",
]
