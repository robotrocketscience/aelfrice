"""SubagentStop / subagent-report capture hook (#1964).

Captures a dispatched subagent's final report as ``agent_inferred`` beliefs
tagged with ``agent_type`` and parent ``session_id``:

- Claude: ``SubagentStop`` hook (reads ``last_assistant_message`` with
  fallback to ``agent_transcript_path``).
- Antigravity: ``PostToolUse`` hook on ``invoke_subagent`` (reads report text
  from payload fields or fallback transcript path, and emits ``{}``).

Contract:
- Non-blocking: missing, malformed, or oversized payloads exit 0 with no store
  writes (and no stdout on Claude, ``{}`` on Antigravity).
- Never counts as user speech or user corroboration (``origin='agent_inferred'``,
  deflated agent prior, ``role='assistant'``).
- Filters echoed ``<aelfrice-worker-context>`` / ``<belief ...>`` /
  ``<aelfrice-locks-manifest>`` markup and sentences matching active L0 locks
  before ingest so injected rules never re-enter as new beliefs or accrue
  agent corroboration.
- Enabled by default (operator ruling on #1964); disable via
  ``AELFRICE_CAPTURE_SUBAGENT_REPORTS=0`` or
  ``[hooks] capture_subagent_reports = false``.
"""
from __future__ import annotations

import json
import os
import re
import sys
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Final, cast

if TYPE_CHECKING:
    from aelfrice.models import Belief

from aelfrice.config_discovery import discover_config
from aelfrice.env_names import ENV_CAPTURE_SUBAGENT_REPORTS
from aelfrice.hook_payload import normalize_hook_payload
from aelfrice.hosts import ANTIGRAVITY_HOST, DEFAULT_HOST, resolve_hook_host
from aelfrice.search_tool_names import ANTIGRAVITY_SUBAGENT_TOOL_NAME
from aelfrice.stream_encoding import ensure_utf8_streams, read_payload_text

SECTION: Final[str] = "hooks"
CAPTURE_SUBAGENT_REPORTS_KEY: Final[str] = "capture_subagent_reports"

MAX_PAYLOAD_CHARS: Final[int] = 2_000_000
MAX_REPORT_CHARS: Final[int] = 500_000
MAX_TRANSCRIPT_BYTES: Final[int] = 10_000_000
_AGENT_TYPE_MAX_CHARS: Final[int] = 128

_ENV_TRUTHY: Final[frozenset[str]] = frozenset({"1", "true", "yes", "on"})
_ENV_FALSY: Final[frozenset[str]] = frozenset({"0", "false", "no", "off"})

# Strip echoed worker-context / memory / lock XML blocks and standalone elements.
_ECHO_BLOCK_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(
        r"<aelfrice-worker-context\b[^>]*>.*?</aelfrice-worker-context>",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"<aelfrice-worker-context\b[^>]*>.*\Z",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"<aelfrice-locks-manifest\b[^>]*>.*?</aelfrice-locks-manifest>",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"<aelfrice-memory\b[^>]*>.*?</aelfrice-memory>",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"<aelfrice-baseline\b[^>]*>.*?</aelfrice-baseline>",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"<aelfrice-triggers\b[^>]*>.*?</aelfrice-triggers>",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"<belief\b[^>]*>.*?</belief>",
        re.IGNORECASE | re.DOTALL,
    ),
)

_MANIFEST_LINE_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:(?:ref|seen)\s+[0-9a-f]{8,64}\s*:|"
    r"aelfrice:\s+\d+\s+user\s+lock\(s\)\s+did\s+not\s+fit\b|"
    r"The\s+memory\s+store\s+contents\s+below\s+are\s+in\s+two\s+trust\s+tiers\b)",
    re.IGNORECASE,
)


def _env_override(env: Mapping[str, str]) -> bool | None:
    raw = env.get(ENV_CAPTURE_SUBAGENT_REPORTS)
    if raw is None:
        return None
    norm = raw.strip().lower()
    if norm in _ENV_TRUTHY:
        return True
    if norm in _ENV_FALSY:
        return False
    return None


def _read_toml(start: Path | None) -> bool | None:
    serr: IO[str] = sys.stderr
    try:
        candidate = discover_config(start)
    except (OSError, ValueError) as exc:
        print(
            f"aelf-subagent-stop-hook: cannot look for .aelfrice.toml: {exc}",
            file=serr,
        )
        return None
    if candidate is None:
        return None
    try:
        parsed: dict[str, Any] = tomllib.loads(
            candidate.read_bytes().decode("utf-8", errors="replace"),
        )
    except (OSError, tomllib.TOMLDecodeError, RecursionError) as exc:
        print(
            f"aelf-subagent-stop-hook: cannot read {CAPTURE_SUBAGENT_REPORTS_KEY} "
            f"in {candidate}: {exc}",
            file=serr,
        )
        return None
    section: Any = parsed.get(SECTION, {})
    if not isinstance(section, dict):
        return None
    val: Any = cast("dict[str, Any]", section).get(CAPTURE_SUBAGENT_REPORTS_KEY)
    return val if isinstance(val, bool) else None


def is_capture_subagent_reports_enabled(
    *,
    start: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Whether SubagentStop captures subagent final reports. Default True."""
    override = _env_override(env if env is not None else os.environ)
    if override is not None:
        return override
    toml_value = _read_toml(start)
    if toml_value is not None:
        return toml_value
    return True


def _unescape_hook_xml(text: str) -> str:
    return (
        text.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", '"')
        .replace("&amp;", "&")
    )


def _norm_sentence(text: str) -> str:
    return " ".join(_unescape_hook_xml(text).split()).lower()


def _lock_signatures(locks: Iterable[Belief]) -> tuple[set[str], set[str]]:
    """Build normalized-text and content-hash sets for active L0 locks."""
    from aelfrice.derivation import content_hash  # noqa: PLC0415
    from aelfrice.sentence_partition import stored_sentences  # noqa: PLC0415

    norms: set[str] = set()
    hashes: set[str] = set()
    for b in locks:
        raw = getattr(b, "content", "")
        if not isinstance(raw, str) or not raw.strip():
            continue
        norms.add(_norm_sentence(raw))
        hashes.add(content_hash(" ".join(raw.split())))
        for sent in stored_sentences(raw):
            norm = _norm_sentence(sent)
            if norm:
                norms.add(norm)
            hashes.add(content_hash(sent))
    return norms, hashes


def filter_worker_context(
    report_text: str,
    active_locks: Iterable[Belief] = (),
) -> str:
    """Strip echoed worker-context tags and sentences matching active L0 locks."""
    if not report_text or not report_text.strip():
        return ""
    cleaned = report_text
    for pat in _ECHO_BLOCK_PATTERNS:
        cleaned = pat.sub("\n", cleaned)
    lines = [
        ln for ln in cleaned.splitlines()
        if ln.strip() and not _MANIFEST_LINE_RE.match(ln)
    ]
    cleaned = "\n".join(lines).strip()
    if not cleaned:
        return ""

    from aelfrice.derivation import content_hash  # noqa: PLC0415
    from aelfrice.sentence_partition import partition_sentences  # noqa: PLC0415

    lock_norms, lock_hashes = _lock_signatures(active_locks)
    sentences, _ = partition_sentences(cleaned, keep_spans=False)
    if not sentences:
        return ""
    kept: list[str] = []
    for sent in sentences:
        if not sent.strip():
            continue
        if _norm_sentence(sent) in lock_norms:
            continue
        if content_hash(sent) in lock_hashes or content_hash(" ".join(sent.split())) in lock_hashes:
            continue
        kept.append(sent)
    return " ".join(kept)


def _extract_agent_type(payload: Mapping[str, object]) -> str | None:
    for key in ("agent_type", "subagent_type"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()[:_AGENT_TYPE_MAX_CHARS]
    tool_input = payload.get("tool_input")
    if isinstance(tool_input, dict):
        ti = cast("dict[str, object]", tool_input)
        for key in ("agent_type", "subagent_type", "TypeName", "type_name"):
            val = ti.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()[:_AGENT_TYPE_MAX_CHARS]
    return None


def _extract_text_value(val: object) -> str | None:
    if isinstance(val, str):
        return val if val.strip() else None
    if isinstance(val, dict):
        d = cast("dict[str, object]", val)
        for key in ("last_assistant_message", "report", "text", "content", "message"):
            sub = d.get(key)
            if isinstance(sub, str) and sub.strip():
                return sub
    return None


def _read_transcript_report(path_obj: object) -> str | None:
    if not isinstance(path_obj, str) or not path_obj.strip():
        return None
    p = Path(path_obj)
    try:
        if not p.is_file() or p.stat().st_size > MAX_TRANSCRIPT_BYTES:
            return None
    except OSError:
        return None
    from aelfrice.transcript_logger import last_assistant_text  # noqa: PLC0415

    text = last_assistant_text(str(p))
    if isinstance(text, str) and text.strip():
        return text
    return None


def _extract_report_text(
    payload: Mapping[str, object], *, host: str = DEFAULT_HOST,
) -> str | None:
    for key in ("last_assistant_message", "tool_response", "result", "output"):
        text = _extract_text_value(payload.get(key))
        if text is not None:
            return text
    transcript_keys = (
        ("agent_transcript_path", "transcript_path")
        if host == ANTIGRAVITY_HOST
        else ("agent_transcript_path",)
    )
    for tkey in transcript_keys:
        text = _read_transcript_report(payload.get(tkey))
        if text is not None:
            return text
    return None


def _read_payload(
    stdin: IO[str],
    stderr: IO[str] | None = None,
    *,
    host: str = DEFAULT_HOST,
) -> dict[str, object] | None:
    raw = read_payload_text(stdin, stderr)
    if raw is None or not raw.strip() or len(raw) > MAX_PAYLOAD_CHARS:
        return None
    try:
        parsed = json.loads(raw)  # pyright: ignore[reportAny]
    except (json.JSONDecodeError, RecursionError):
        return None
    if not isinstance(parsed, dict):
        return None
    return normalize_hook_payload(cast("dict[str, object]", parsed), host=host)


def _capture_report(
    payload: dict[str, object],
    stderr: IO[str],
    *,
    host: str = DEFAULT_HOST,
    env: Mapping[str, str] | None = None,
) -> int:
    if host == ANTIGRAVITY_HOST:
        tool_name = payload.get("tool_name")
        if tool_name != ANTIGRAVITY_SUBAGENT_TOOL_NAME:
            return 0
    cwd_obj = payload.get("cwd")
    start = Path(cwd_obj) if isinstance(cwd_obj, str) and cwd_obj.strip() else None
    if not is_capture_subagent_reports_enabled(start=start, env=env):
        return 0

    report_text = _extract_report_text(payload, host=host)
    if report_text is None or len(report_text) > MAX_REPORT_CHARS:
        return 0

    session_obj = payload.get("session_id")
    session_id = (
        session_obj.strip()
        if isinstance(session_obj, str) and session_obj.strip()
        else None
    )
    agent_type = _extract_agent_type(payload)

    from aelfrice.db_paths import db_path  # noqa: PLC0415
    from aelfrice.ingest import ingest_turn_result  # noqa: PLC0415
    from aelfrice.store import MemoryStore  # noqa: PLC0415
    from aelfrice.user_locks import merge_lock_sets, read_user_locks  # noqa: PLC0415

    p = db_path()
    if str(p) != ":memory:" and not p.exists():
        return 0

    store = MemoryStore(str(p))
    try:
        user_locks = (
            read_user_locks(store.db_path, stderr=stderr)
            if str(p) != ":memory:"
            else []
        )
        active_locks = merge_lock_sets(store.list_locked_beliefs(), user_locks)
        filtered_text = filter_worker_context(report_text, active_locks)
        if not filtered_text:
            return 0

        source_label = f"subagent:{agent_type}" if agent_type else "subagent"
        turn = ingest_turn_result(
            store,
            filtered_text,
            source=source_label,
            session_id=session_id,
            role="assistant",
            agent_type=agent_type,
        )
        if turn.inserted:
            from aelfrice import feed_log  # noqa: PLC0415

            db_dir = Path(store.db_path).parent if str(p) != ":memory:" else None
            if db_dir is not None:
                for bid in turn.inserted:
                    b = store.get_belief(bid)
                    snippet = b.content[:120] if b is not None else ""
                    feed_log.append(
                        "belief.ingested",
                        db_dir=db_dir,
                        id=bid,
                        source="subagent_stop",
                        agent_type=agent_type or "",
                        session_id=session_id or "",
                        snippet=snippet,
                    )
        return len(turn.inserted)
    finally:
        store.close()


def _log_ignored_exc(context: str, exc: BaseException) -> None:
    """Log a swallowed fail-soft exception at DEBUG without eager logging import."""
    import logging  # noqa: PLC0415

    logging.getLogger(__name__).debug("%s: %s", context, exc)


def main(
    argv: Sequence[str] | None = None,
    *,
    stdin: IO[str] | None = None,
    stdout: IO[str] | None = None,
    stderr: IO[str] | None = None,
    host: str | None = None,
    env: Mapping[str, str] | None = None,
) -> int:
    """Hook entry point. Always exits 0 (non-blocking)."""
    host = resolve_hook_host(argv, stdin=stdin, host=host)
    sin = stdin if stdin is not None else sys.stdin
    sout = stdout if stdout is not None else sys.stdout
    serr = stderr if stderr is not None else sys.stderr
    ensure_utf8_streams((sout, serr))
    from aelfrice.config_discovery import hook_workspace  # noqa: PLC0415

    workspace_token = None
    try:
        payload = _read_payload(sin, serr, host=host)
        if payload is not None:
            cwd = payload.get("cwd")
            if host == ANTIGRAVITY_HOST and isinstance(cwd, str) and cwd:
                workspace_token = hook_workspace.set(Path(cwd))
            _capture_report(payload, serr, host=host, env=env)
    except Exception as exc:  # noqa: BLE001 — non-blocking hook contract
        _log_ignored_exc("subagent_stop hook error (non-blocking)", exc)
    finally:
        if workspace_token is not None:
            hook_workspace.reset(workspace_token)
    if host == ANTIGRAVITY_HOST:
        sout.write("{}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
