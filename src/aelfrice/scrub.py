"""Find and remove credential-shaped text from an aelfrice store (#1878)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import tempfile
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Final, NamedTuple, cast

from aelfrice import extraction
from aelfrice.models import LOCK_USER
from aelfrice.store import (
    INGEST_META_PURGED_AT,
    INGEST_META_PURGED_SHA256,
    MemoryStore,
    read_only_uri,
)

REDACTED_TOKEN: Final[str] = "[REDACTED]"  # noqa: S105 - redaction placeholder literal, not a credential

SHAPE_KNOWN_PREFIX: Final[str] = "known_prefix"
SHAPE_PRIVATE_KEY: Final[str] = "private_key"
SHAPE_JWT: Final[str] = "jwt"
SHAPE_BEARER_AUTH: Final[str] = "bearer_auth"
SHAPE_URL_PASSWORD: Final[str] = "url_password"  # noqa: S105 - shape category identifier, not a credential
SHAPE_CREDENTIAL_ASSIGNMENT: Final[str] = "credential_assignment"
SHAPE_HIGH_ENTROPY: Final[str] = "high_entropy"

ALL_SHAPES: Final[tuple[str, ...]] = (
    SHAPE_KNOWN_PREFIX,
    SHAPE_PRIVATE_KEY,
    SHAPE_JWT,
    SHAPE_BEARER_AUTH,
    SHAPE_URL_PASSWORD,
    SHAPE_CREDENTIAL_ASSIGNMENT,
    SHAPE_HIGH_ENTROPY,
)

_PRIVATE_KEY_RE: Final[re.Pattern[str]] = re.compile(
    r"-{0,5}[ \t]*BEGIN [A-Z0-9 ]*PRIVATE KEY[ \t]*-{0,5}"
    r"(?:[\s\S]*?-{0,5}[ \t]*END [A-Z0-9 ]*PRIVATE KEY[ \t]*-{0,5})?",
    re.IGNORECASE,
)

_JWT_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9_-])eyJ[\w-]{5,}\.[\w-]{5,}\.[\w-]*"
)

_WEBHOOK_URL_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:https?://)?(?:hooks\.slack\.com/|(?:[A-Za-z0-9-]+\.)?"
    r"discord(?:app)?\.com/api/(?:v\d+/)?webhooks/)[^\s\"'<>`\)\]]+",
    re.IGNORECASE,
)

_URL_PASSWORD_RE: Final[re.Pattern[str]] = re.compile(
    r"\b[A-Za-z][A-Za-z0-9+.-]*://"
    r"([^\s/:@\"'<>`\[\]]+):([^\s/@\"'<>`\[\]]+)@([^\s\"'<>`]+)"
)

_AUTH_HEADER_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i:\bAuthorization\s*:\s*"
    r"(?:(?:Bearer|Basic|Token|ApiKey|Digest|AWS4-HMAC-SHA256)\s+)?)"
    r"(?:\"([^\"\r\n]{6,})\"|'([^'\r\n]{6,})'|([A-Za-z0-9._~+/=-]{8,}))"
)

_BEARER_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i:\bBearer\s+)"
    r"(?:\"([^\"\r\n]{6,})\"|'([^'\r\n]{6,})'|([A-Za-z0-9._~+/=-]{8,}))"
)

_ASSIGNMENT_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(?:[A-Za-z0-9_]*(?:api[_-]?key|access[_-]?key|secret[_-]?key|private[_-]?key"
    r"|auth[_-]?token|access[_-]?token|refresh[_-]?token|client[_-]?secret"
    r"|session[_-]?token|signing[_-]?key|encryption[_-]?key|webhook[_-]?secret"
    r"|bearer[_-]?token|password|passwd|pwd|secret|token|credential)s?)"
    r"[\"']?\s*(?<![=!<>])[:=](?!=)\s*"
    r"(?:\"([^\"\r\n]{6,})\"|'([^'\r\n]{6,})'|([^\s,;\"'<>`\[\]{}()]{6,}))",
    re.IGNORECASE,
)

_CLI_FLAG_ASSIGNMENT_RE: Final[re.Pattern[str]] = re.compile(
    r"--(?:api[-_]?key|access[-_]?key|secret[-_]?key|auth[-_]?token"
    r"|access[-_]?token|refresh[-_]?token|client[-_]?secret|password|passwd"
    r"|secret|token)\s+"
    r"(?:\"([^\"\r\n]{6,})\"|'([^'\r\n]{6,})'|([^\s,;\"'<>`\[\]{}()]{6,}))",
    re.IGNORECASE,
)

_ENV_VAR_RE: Final[re.Pattern[str]] = re.compile(r"^\$[A-Z_][A-Z0-9_]*$")

_PLACEHOLDER_WORDS: Final[frozenset[str]] = frozenset({
    "true",
    "false",
    "null",
    "none",
    "undefined",
    "redacted",
    "[redacted]",
    "changeme",
    "placeholder",
    "example",
})

_PLACEHOLDER_PREFIXES: Final[tuple[str, ...]] = (
    "<",
    "${",
    "{{",
    "your_",
    "your-",
    "os.environ",
    "os.getenv",
    "process.env",
)


class StoreBusyError(RuntimeError):
    """Raised when another process holds an incompatible lock on the store."""


class LockedBeliefsRequireForceError(RuntimeError):
    """Raised when `--apply` hits `lock_level='user'` beliefs without `--force`."""

    def __init__(self, locked_count: int) -> None:
        super().__init__(
            f"{locked_count} matching belief(s) are locked (lock_level=user); "
            "re-run with --force to delete them"
        )
        self.locked_count = locked_count


class CredentialMatch(NamedTuple):
    """One non-overlapping credential-shaped span inside a string."""

    start: int
    end: int
    shape: str
    replacement: str = REDACTED_TOKEN


@dataclass(frozen=True)
class ScrubReport:
    """Count-only report of credential-shaped text in one store.

    Never stores or prints any matched value, prefix, or length.
    """

    dry_run: bool
    store_path: str
    store_exists: bool
    include_high_entropy: bool
    total_matches: int
    by_shape: dict[str, int] = field(default_factory=dict[str, int])
    by_target: dict[str, int] = field(default_factory=dict[str, int])
    matched_beliefs: int = 0
    locked_beliefs: int = 0
    backups_found: list[str] = field(default_factory=list[str])


def _is_placeholder(value: str) -> bool:
    """True when `value` is clearly a template/placeholder rather than a secret."""
    stripped = value.strip()
    if not stripped:
        return True
    lowered = stripped.lower()
    if lowered in _PLACEHOLDER_WORDS:
        return True
    if any(lowered.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES):
        return True
    if stripped.startswith("<") and stripped.endswith(">"):
        return True
    if _ENV_VAR_RE.match(stripped):
        return True
    if set(stripped) <= {".", "*", "x", "X", "_"}:
        return True
    if len(set(stripped)) == 1:
        return True
    return False


def _overlaps_any(start: int, end: int, taken: list[tuple[int, int]]) -> bool:
    return any(start < s_end and end > s_start for s_start, s_end in taken)


def _first_group_span(
    match: re.Match[str], indices: tuple[int, ...],
) -> tuple[int, int, str, bool] | None:
    """Return `(start, end, text, is_unquoted)` for the first matched group."""
    for idx in indices:
        val = match.group(idx)
        if val is not None:
            return (match.start(idx), match.end(idx), val, idx == indices[-1])
    return None


def _scan_group_patterns(
    text: str,
    patterns: tuple[re.Pattern[str], ...],
    *,
    strip_chars: str,
    min_unquoted_len: int,
    shape: str,
    add: Callable[[int, int, str], None],
) -> None:
    for pattern in patterns:
        for m in pattern.finditer(text):
            span = _first_group_span(m, (1, 2, 3))
            if span is None:
                continue
            s, e, val, is_unquoted = span
            if is_unquoted:
                trimmed = val.rstrip(strip_chars)
                if len(trimmed) < min_unquoted_len:
                    continue
                e = s + len(trimmed)
                val = trimmed
            if not _is_placeholder(val):
                add(s, e, shape)


def _scan_known_and_url_shapes(
    text: str, add: Callable[[int, int, str], None],
) -> None:
    for m in _PRIVATE_KEY_RE.finditer(text):
        add(m.start(), m.end(), SHAPE_PRIVATE_KEY)
    for m in _JWT_RE.finditer(text):
        add(m.start(), m.end(), SHAPE_JWT)
    for m in _WEBHOOK_URL_RE.finditer(text):
        raw = m.group(0).rstrip(".,;:!?")
        add(m.start(), m.start() + len(raw), SHAPE_KNOWN_PREFIX)
    for m in extraction.KNOWN_CREDENTIAL_RE.finditer(text):
        low = m.group(0).lower()
        if low.startswith(("eyj", "begin ", "hooks.slack.com/")) or "webhooks/" in low:
            continue
        add(m.start(), m.end(), SHAPE_KNOWN_PREFIX)
    for m in _URL_PASSWORD_RE.finditer(text):
        if not _is_placeholder(m.group(2)):
            add(m.start(2), m.end(2), SHAPE_URL_PASSWORD)


def find_credential_matches(
    text: str, *, include_high_entropy: bool = False,
) -> list[CredentialMatch]:
    """Return non-overlapping credential-shaped matches sorted by start offset."""
    if not text:
        return []
    matches: list[CredentialMatch] = []
    taken: list[tuple[int, int]] = []

    def add(start: int, end: int, shape: str) -> None:
        if end <= start or _overlaps_any(start, end, taken):
            return
        matches.append(CredentialMatch(start=start, end=end, shape=shape))
        taken.append((start, end))

    _scan_known_and_url_shapes(text, add)
    _scan_group_patterns(
        text,
        (_AUTH_HEADER_RE, _BEARER_RE),
        strip_chars=".,;:!?",
        min_unquoted_len=8,
        shape=SHAPE_BEARER_AUTH,
        add=add,
    )
    _scan_group_patterns(
        text,
        (_ASSIGNMENT_RE, _CLI_FLAG_ASSIGNMENT_RE),
        strip_chars=".?!",
        min_unquoted_len=6,
        shape=SHAPE_CREDENTIAL_ASSIGNMENT,
        add=add,
    )
    if include_high_entropy:
        for m in extraction.LONG_TOKEN_RE.finditer(text):
            if extraction.bits_per_char(m.group(0)) >= extraction.RANDOM_MIN_BITS:
                add(m.start(), m.end(), SHAPE_HIGH_ENTROPY)

    matches.sort(key=lambda item: item.start)
    return matches


def redact_text(
    text: str, *, include_high_entropy: bool = False,
) -> tuple[str, list[CredentialMatch]]:
    """Replace matched spans in `text` with `[REDACTED]`."""
    found = find_credential_matches(text, include_high_entropy=include_high_entropy)
    if not found:
        return text, []
    parts: list[str] = []
    cursor = 0
    for item in found:
        if cursor < item.start:
            parts.append(text[cursor:item.start])
        parts.append(item.replacement)
        cursor = item.end
    if cursor < len(text):
        parts.append(text[cursor:])
    return "".join(parts), found


def _redact_json_leaves(
    obj: object, *, include_high_entropy: bool,
) -> tuple[object, list[CredentialMatch]]:
    """Recursively redact string leaves inside parsed JSON without altering keys."""
    all_matches: list[CredentialMatch] = []

    def walk(node: object) -> object:
        if isinstance(node, str):
            cleaned, found = redact_text(
                node, include_high_entropy=include_high_entropy,
            )
            if found:
                all_matches.extend(found)
            return cleaned
        if isinstance(node, list):
            return [walk(child) for child in cast(list[object], node)]
        if isinstance(node, dict):
            return {
                k: walk(v)
                for k, v in cast(dict[str, object], node).items()
            }
        return node

    return walk(obj), all_matches


def _redact_json_or_text(
    blob: str, *, include_high_entropy: bool,
) -> tuple[str, list[CredentialMatch]]:
    """Redact a JSON-encoded column/line while preserving valid JSON syntax."""
    if not blob:
        return blob, []
    try:
        parsed = json.loads(blob)
    except (json.JSONDecodeError, TypeError, ValueError):
        return redact_text(blob, include_high_entropy=include_high_entropy)
    cleaned, found = _redact_json_leaves(
        parsed, include_high_entropy=include_high_entropy,
    )
    if not found:
        return blob, []
    return json.dumps(cleaned), found


def _is_busy_error(exc: sqlite3.OperationalError) -> bool:
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg


def check_store_exclusive(db_path: Path) -> None:
    """Fail immediately (`busy_timeout=0`) if another process holds `db_path`."""
    if str(db_path) == ":memory:":
        return
    try:
        st = db_path.stat()
    except FileNotFoundError:
        return
    if st.st_size == 0:
        return
    conn = sqlite3.connect(str(db_path), timeout=0.0, isolation_level=None)
    try:
        conn.execute("PRAGMA busy_timeout = 0")
        try:
            conn.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            if _is_busy_error(exc):
                raise StoreBusyError(
                    f"another process holds the store ({db_path}); "
                    "close other sessions and re-run"
                ) from exc
            raise
        conn.execute("ROLLBACK")
    finally:
        conn.close()


def _existing_tables(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table'"
    ).fetchall()
    return {str(r[0]) for r in rows}


def _find_store_backups(db_path: Path) -> list[Path]:
    """Find backup files sitting beside `db_path` (never modifies them)."""
    if str(db_path) == ":memory:":
        return []
    parent = db_path.parent
    if not parent.is_dir():
        return []
    db_name = db_path.name
    ignored_suffixes = ("-wal", "-shm", "-journal", ".bm25f", ".lock")
    backups: list[Path] = []
    for child in sorted(parent.iterdir()):
        if not child.is_file() and not child.is_symlink():
            continue
        name = child.name
        if name == db_name:
            continue
        if any(name == db_name + suf for suf in ignored_suffixes):
            continue
        if name.startswith(db_name + ".") and (
            "bak" in name.lower() or "backup" in name.lower()
        ):
            backups.append(child)
            continue
        if name.endswith(".pre-v1x.bak") or name.endswith(".bak"):
            backups.append(child)
    return sorted(set(backups))


def _companion_jsonl_files(db_path: Path) -> list[tuple[str, Path]]:
    """Return `(relative_label, path)` for existing companion JSONL logs beside `db_path`."""
    if str(db_path) == ":memory:":
        return []
    parent = db_path.parent
    if not parent.is_dir():
        return []
    candidates: list[tuple[str, Path]] = []
    turns = parent / "transcripts" / "turns.jsonl"
    if turns.is_file() and not turns.is_symlink():
        candidates.append(("transcripts/turns.jsonl", turns))
    archive_dir = parent / "transcripts" / "archive"
    if archive_dir.is_dir() and not archive_dir.is_symlink():
        for p in sorted(archive_dir.glob("*.jsonl")):
            if p.is_file() and not p.is_symlink():
                candidates.append((f"transcripts/archive/{p.name}", p))
    for fixed in (
        "feed.jsonl",
        "hook_audit.jsonl",
        "hook_audit.jsonl.1",
        "command_outcomes.jsonl",
    ):
        p = parent / fixed
        if p.is_file() and not p.is_symlink():
            candidates.append((fixed, p))
    for p in sorted(parent.glob("feed.*.jsonl.archive")):
        if p.is_file() and not p.is_symlink():
            candidates.append((p.name, p))
    return candidates


def _scan_jsonl_file(
    path: Path, *, include_high_entropy: bool,
) -> tuple[list[CredentialMatch], list[str] | None]:
    """Scan a JSONL file and return `(matches, rewritten_lines_or_None)`."""
    raw = path.read_bytes()
    text = raw.decode("utf-8", errors="surrogateescape")
    lines = text.splitlines(keepends=True)
    matches: list[CredentialMatch] = []
    out_lines: list[str] = []
    changed = False
    for line in lines:
        ending = "\n" if line.endswith("\n") else ""
        body = line[:-1] if ending else line
        if body.endswith("\r"):
            ending = "\r" + ending
            body = body[:-1]
        cleaned_body, found = _redact_json_or_text(
            body, include_high_entropy=include_high_entropy,
        )
        if found:
            matches.extend(found)
            out_lines.append(cleaned_body + ending)
            changed = True
        else:
            out_lines.append(line)
    return matches, (out_lines if changed else None)


def _atomic_rewrite_file(path: Path, lines: list[str]) -> None:
    """Atomically overwrite `path` with `lines`, preserving permissions."""
    payload = "".join(lines).encode("utf-8", errors="surrogateescape")
    fd, tmp_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.chmod(tmp_path, path.stat().st_mode & 0o777)
        except OSError:
            # Permission copy is best-effort; mkstemp's 0600 mode suffices.
            pass
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink()
        except OSError:
            # Temp file may already be gone before re-raising.
            pass
        raise


def _record_scan_matches(
    by_shape: Counter[str],
    by_target: Counter[str],
    target: str,
    found: list[CredentialMatch],
) -> None:
    if not found:
        return
    by_target[target] += len(found)
    for item in found:
        by_shape[item.shape] += 1


def _scan_beliefs_and_entities(
    conn: sqlite3.Connection,
    tables: set[str],
    by_shape: Counter[str],
    by_target: Counter[str],
    *,
    include_high_entropy: bool,
) -> list[tuple[str, bool]]:
    belief_hits: list[tuple[str, bool]] = []
    if "beliefs" in tables:
        for row in conn.execute("SELECT id, content, lock_level FROM beliefs"):
            found = find_credential_matches(
                str(row["content"]), include_high_entropy=include_high_entropy,
            )
            if found:
                _record_scan_matches(by_shape, by_target, "beliefs.content", found)
                belief_hits.append(
                    (str(row["id"]), str(row["lock_level"]) == LOCK_USER)
                )
    if "belief_entities" in tables:
        for row in conn.execute(
            "SELECT entity_raw, entity_lower FROM belief_entities"
        ):
            found = find_credential_matches(
                str(row["entity_raw"]), include_high_entropy=include_high_entropy,
            )
            if found:
                _record_scan_matches(
                    by_shape, by_target, "belief_entities.entity_raw", found,
                )
                continue
            found_lower = find_credential_matches(
                str(row["entity_lower"]),
                include_high_entropy=include_high_entropy,
            )
            _record_scan_matches(
                by_shape, by_target, "belief_entities.entity_lower", found_lower,
            )
    return belief_hits


def _scan_edges_and_docs(
    conn: sqlite3.Connection,
    tables: set[str],
    by_shape: Counter[str],
    by_target: Counter[str],
    *,
    include_high_entropy: bool,
) -> None:
    if "edges" in tables:
        for row in conn.execute(
            "SELECT anchor_text FROM edges "
            "WHERE anchor_text IS NOT NULL AND anchor_text != ''"
        ):
            _record_scan_matches(
                by_shape,
                by_target,
                "edges.anchor_text",
                find_credential_matches(
                    str(row["anchor_text"]),
                    include_high_entropy=include_high_entropy,
                ),
            )
    if "belief_documents" in tables:
        for row in conn.execute("SELECT doc_uri FROM belief_documents"):
            _record_scan_matches(
                by_shape,
                by_target,
                "belief_documents.doc_uri",
                find_credential_matches(
                    str(row["doc_uri"]),
                    include_high_entropy=include_high_entropy,
                ),
            )


def _scan_ingest_log_table(
    conn: sqlite3.Connection,
    by_shape: Counter[str],
    by_target: Counter[str],
    *,
    include_high_entropy: bool,
) -> None:
    for row in conn.execute("SELECT raw_text, raw_meta FROM ingest_log"):
        raw_text = row["raw_text"]
        if isinstance(raw_text, str) and raw_text:
            _record_scan_matches(
                by_shape,
                by_target,
                "ingest_log.raw_text",
                find_credential_matches(
                    raw_text, include_high_entropy=include_high_entropy,
                ),
            )
        raw_meta = row["raw_meta"]
        if isinstance(raw_meta, str) and raw_meta:
            _, found_meta = _redact_json_or_text(
                raw_meta, include_high_entropy=include_high_entropy,
            )
            _record_scan_matches(
                by_shape, by_target, "ingest_log.raw_meta", found_meta,
            )


def _scan_onboard_tables(
    conn: sqlite3.Connection,
    tables: set[str],
    by_shape: Counter[str],
    by_target: Counter[str],
    *,
    include_high_entropy: bool,
) -> None:
    if "onboard_rejections" in tables:
        for row in conn.execute("SELECT text, source FROM onboard_rejections"):
            _record_scan_matches(
                by_shape,
                by_target,
                "onboard_rejections.text",
                find_credential_matches(
                    str(row["text"]), include_high_entropy=include_high_entropy,
                ),
            )
            _record_scan_matches(
                by_shape,
                by_target,
                "onboard_rejections.source",
                find_credential_matches(
                    str(row["source"]), include_high_entropy=include_high_entropy,
                ),
            )
    if "onboard_sessions" in tables:
        for row in conn.execute(
            "SELECT candidates_json, pairs_json FROM onboard_sessions"
        ):
            for col, target in (
                ("candidates_json", "onboard_sessions.candidates_json"),
                ("pairs_json", "onboard_sessions.pairs_json"),
            ):
                val = row[col]
                if isinstance(val, str) and val:
                    _, found = _redact_json_or_text(
                        val, include_high_entropy=include_high_entropy,
                    )
                    _record_scan_matches(by_shape, by_target, target, found)


def _scan_store_and_files(
    conn: sqlite3.Connection | None,
    db_path: Path,
    *,
    include_high_entropy: bool,
) -> tuple[Counter[str], Counter[str], list[tuple[str, bool]], int]:
    """Scan all SQLite targets and companion JSONLs without modifying anything."""
    by_shape: Counter[str] = Counter()
    by_target: Counter[str] = Counter()
    belief_hits: list[tuple[str, bool]] = []

    if conn is not None:
        tables = _existing_tables(conn)
        belief_hits = _scan_beliefs_and_entities(
            conn, tables, by_shape, by_target,
            include_high_entropy=include_high_entropy,
        )
        _scan_edges_and_docs(
            conn, tables, by_shape, by_target,
            include_high_entropy=include_high_entropy,
        )
        if "ingest_log" in tables:
            _scan_ingest_log_table(
                conn, by_shape, by_target,
                include_high_entropy=include_high_entropy,
            )
        _scan_onboard_tables(
            conn, tables, by_shape, by_target,
            include_high_entropy=include_high_entropy,
        )

    for label, path in _companion_jsonl_files(db_path):
        found_file, _ = _scan_jsonl_file(
            path, include_high_entropy=include_high_entropy,
        )
        _record_scan_matches(by_shape, by_target, label, found_file)

    locked_count = sum(1 for _, is_locked in belief_hits if is_locked)
    return by_shape, by_target, belief_hits, locked_count


def _scrub_belief_entities_table(
    conn: sqlite3.Connection, *, include_high_entropy: bool,
) -> None:
    del_entities = [
        (
            str(row["belief_id"]),
            str(row["entity_lower"]),
            int(row["span_start"]),
        )
        for row in conn.execute(
            "SELECT belief_id, entity_lower, span_start, entity_raw "
            "FROM belief_entities"
        )
        if find_credential_matches(
            str(row["entity_raw"]), include_high_entropy=include_high_entropy,
        ) or find_credential_matches(
            str(row["entity_lower"]), include_high_entropy=include_high_entropy,
        )
    ]
    if del_entities:
        conn.executemany(
            "DELETE FROM belief_entities "
            "WHERE belief_id = ? AND entity_lower = ? AND span_start = ?",
            del_entities,
        )


def _scrub_edges_table(
    conn: sqlite3.Connection, *, include_high_entropy: bool,
) -> None:
    edge_updates: list[tuple[str, str, str, str]] = []
    for row in conn.execute(
        "SELECT src, dst, type, anchor_text FROM edges "
        "WHERE anchor_text IS NOT NULL AND anchor_text != ''"
    ):
        cleaned, found = redact_text(
            str(row["anchor_text"]), include_high_entropy=include_high_entropy,
        )
        if found:
            edge_updates.append((
                cleaned, str(row["src"]), str(row["dst"]), str(row["type"]),
            ))
    if edge_updates:
        conn.executemany(
            "UPDATE edges SET anchor_text = ? "
            "WHERE src = ? AND dst = ? AND type = ?",
            edge_updates,
        )


def _build_purged_ingest_meta(
    raw_text: str, new_meta: str | None, *, now: str,
) -> str:
    meta_obj: dict[str, object] = {}
    if new_meta:
        try:
            parsed_m = json.loads(new_meta)
            if isinstance(parsed_m, dict):
                meta_obj = cast(dict[str, object], parsed_m)
        except (json.JSONDecodeError, TypeError, ValueError):
            # Malformed or non-dict ingest metadata is replaced with purge keys.
            pass
    meta_obj.setdefault(INGEST_META_PURGED_AT, now)
    meta_obj.setdefault(
        INGEST_META_PURGED_SHA256,
        hashlib.sha256(
            raw_text.encode("utf-8", errors="surrogatepass")
        ).hexdigest(),
    )
    return json.dumps(meta_obj)


def _scrub_ingest_log_table(
    conn: sqlite3.Connection, *, now: str, include_high_entropy: bool,
) -> None:
    log_updates: list[tuple[str, str | None, str]] = []
    for row in conn.execute("SELECT id, raw_text, raw_meta FROM ingest_log"):
        raw_text = str(row["raw_text"] or "")
        raw_meta = str(row["raw_meta"]) if row["raw_meta"] is not None else None
        new_text, found_text = redact_text(
            raw_text, include_high_entropy=include_high_entropy,
        )
        new_meta = raw_meta
        meta_changed = False
        if raw_meta:
            cleaned_meta, found_meta = _redact_json_or_text(
                raw_meta, include_high_entropy=include_high_entropy,
            )
            if found_meta:
                new_meta = cleaned_meta
                meta_changed = True
        if found_text:
            new_meta = _build_purged_ingest_meta(raw_text, new_meta, now=now)
            meta_changed = True
        if found_text or meta_changed:
            log_updates.append((new_text, new_meta, str(row["id"])))
    if log_updates:
        conn.executemany(
            "UPDATE ingest_log SET raw_text = ?, raw_meta = ? WHERE id = ?",
            log_updates,
        )


def _scrub_belief_documents_table(
    conn: sqlite3.Connection, *, include_high_entropy: bool,
) -> None:
    doc_rows = conn.execute(
        "SELECT belief_id, doc_uri FROM belief_documents"
    ).fetchall()
    for row in doc_rows:
        bid = str(row["belief_id"])
        uri = str(row["doc_uri"])
        cleaned_uri, found_uri = redact_text(
            uri, include_high_entropy=include_high_entropy,
        )
        if not found_uri or cleaned_uri == uri:
            continue
        clash = conn.execute(
            "SELECT 1 FROM belief_documents "
            "WHERE belief_id = ? AND doc_uri = ? LIMIT 1",
            (bid, cleaned_uri),
        ).fetchone()
        if clash is not None:
            conn.execute(
                "DELETE FROM belief_documents "
                "WHERE belief_id = ? AND doc_uri = ?",
                (bid, uri),
            )
        else:
            conn.execute(
                "UPDATE belief_documents SET doc_uri = ? "
                "WHERE belief_id = ? AND doc_uri = ?",
                (cleaned_uri, bid, uri),
            )


def _scrub_onboard_rejections_table(
    conn: sqlite3.Connection, *, include_high_entropy: bool,
) -> None:
    rej_updates: list[tuple[str, str, str]] = []
    for row in conn.execute(
        "SELECT belief_id, text, source FROM onboard_rejections"
    ):
        t_clean, t_found = redact_text(
            str(row["text"]), include_high_entropy=include_high_entropy,
        )
        s_clean, s_found = redact_text(
            str(row["source"]), include_high_entropy=include_high_entropy,
        )
        if t_found or s_found:
            rej_updates.append((t_clean, s_clean, str(row["belief_id"])))
    if rej_updates:
        conn.executemany(
            "UPDATE onboard_rejections SET text = ?, source = ? "
            "WHERE belief_id = ?",
            rej_updates,
        )


def _scrub_onboard_sessions_table(
    conn: sqlite3.Connection, *, include_high_entropy: bool,
) -> None:
    sess_updates: list[tuple[str, str | None, str]] = []
    for row in conn.execute(
        "SELECT session_id, candidates_json, pairs_json FROM onboard_sessions"
    ):
        cand = str(row["candidates_json"] or "")
        pairs = str(row["pairs_json"]) if row["pairs_json"] is not None else None
        c_clean, c_found = _redact_json_or_text(
            cand, include_high_entropy=include_high_entropy,
        )
        p_clean = pairs
        p_found: list[CredentialMatch] = []
        if pairs:
            p_clean, p_found = _redact_json_or_text(
                pairs, include_high_entropy=include_high_entropy,
            )
        if c_found or p_found:
            sess_updates.append((c_clean, p_clean, str(row["session_id"])))
    if sess_updates:
        conn.executemany(
            "UPDATE onboard_sessions "
            "SET candidates_json = ?, pairs_json = ? "
            "WHERE session_id = ?",
            sess_updates,
        )


def _apply_scrub_inside_transaction(
    store: MemoryStore,
    belief_hits: list[tuple[str, bool]],
    *,
    now: str,
    audit_source: str,
    include_high_entropy: bool,
) -> None:
    conn = store._conn  # pyright: ignore[reportPrivateUsage]
    for bid, _ in belief_hits:
        store.insert_feedback_event(
            belief_id=bid,
            valence=-1.0,
            source=audit_source,
            created_at=now,
        )
        store.delete_belief(bid)

    tables = _existing_tables(conn)
    if "belief_entities" in tables:
        _scrub_belief_entities_table(
            conn, include_high_entropy=include_high_entropy,
        )
    if "edges" in tables:
        _scrub_edges_table(conn, include_high_entropy=include_high_entropy)
    if "ingest_log" in tables:
        _scrub_ingest_log_table(
            conn, now=now, include_high_entropy=include_high_entropy,
        )
    if "belief_documents" in tables:
        _scrub_belief_documents_table(
            conn, include_high_entropy=include_high_entropy,
        )
    if "onboard_rejections" in tables:
        _scrub_onboard_rejections_table(
            conn, include_high_entropy=include_high_entropy,
        )
    if "onboard_sessions" in tables:
        _scrub_onboard_sessions_table(
            conn, include_high_entropy=include_high_entropy,
        )
    if "beliefs_fts" in tables:
        conn.execute("INSERT INTO beliefs_fts(beliefs_fts) VALUES('rebuild')")
    store._commit_mutation(structural=True)  # pyright: ignore[reportPrivateUsage]
    store._unlink_bm25f_sidecar()  # pyright: ignore[reportPrivateUsage]
    store._pending_delete_scrub = True  # pyright: ignore[reportPrivateUsage]


def _apply_sql_scrubs(
    store: MemoryStore,
    belief_hits: list[tuple[str, bool]],
    *,
    force: bool,
    include_high_entropy: bool,
) -> None:
    """Delete matching beliefs and redact remaining tables inside one transaction."""
    conn = store._conn  # pyright: ignore[reportPrivateUsage]
    now = datetime.now(timezone.utc).isoformat()
    audit_source = "user_deleted_force" if force else "user_deleted"

    prior_timeout_row = conn.execute("PRAGMA busy_timeout").fetchone()
    prior_timeout = int(prior_timeout_row[0]) if prior_timeout_row is not None else 5000
    conn.execute("PRAGMA busy_timeout = 0")
    try:
        try:
            conn.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            if _is_busy_error(exc):
                raise StoreBusyError(
                    "another process holds the store; close other sessions and re-run"
                ) from exc
            raise

        with store.transaction():
            prior_sd = store._set_secure_delete(True)  # pyright: ignore[reportPrivateUsage]
            try:
                _apply_scrub_inside_transaction(
                    store,
                    belief_hits,
                    now=now,
                    audit_source=audit_source,
                    include_high_entropy=include_high_entropy,
                )
            finally:
                store._restore_secure_delete(prior_sd)  # pyright: ignore[reportPrivateUsage]
    finally:
        conn.execute(f"PRAGMA busy_timeout = {prior_timeout}")


def scrub_store(
    db_path: Path,
    *,
    apply: bool = False,
    include_high_entropy: bool = False,
    force: bool = False,
) -> ScrubReport:
    """Scan (and optionally scrub) credential-shaped text in one store and its logs."""
    store_exists = (
        str(db_path) == ":memory:"
        or (db_path.is_file() and db_path.stat().st_size > 0)
    )
    backups = [str(p) for p in _find_store_backups(db_path)]
    if store_exists:
        check_store_exclusive(db_path)

    conn: sqlite3.Connection | None = None
    ro_store: MemoryStore | None = None
    try:
        if store_exists:
            if str(db_path) == ":memory:":
                ro_store = MemoryStore(":memory:")
                conn = ro_store._conn  # pyright: ignore[reportPrivateUsage]
            else:
                conn = sqlite3.connect(
                    read_only_uri(str(db_path)), uri=True, timeout=0.0,
                )
                conn.row_factory = sqlite3.Row
        by_shape, by_target, belief_hits, locked_count = _scan_store_and_files(
            conn, db_path, include_high_entropy=include_high_entropy,
        )
    finally:
        if ro_store is not None:
            ro_store.close()
        elif conn is not None:
            conn.close()

    total_matches = sum(by_shape.values())
    companion_files = _companion_jsonl_files(db_path)
    companion_labels = {label for label, _ in companion_files}
    sql_matches = sum(
        count for target, count in by_target.items() if target not in companion_labels
    )
    if apply:
        if locked_count > 0 and not force:
            raise LockedBeliefsRequireForceError(locked_count)
        if store_exists and sql_matches > 0:
            check_store_exclusive(db_path)
            rw_store = MemoryStore(str(db_path))
            try:
                _apply_sql_scrubs(
                    rw_store,
                    belief_hits,
                    force=force,
                    include_high_entropy=include_high_entropy,
                )
            finally:
                rw_store.close()
        for _, path in companion_files:
            _, rewritten = _scan_jsonl_file(
                path, include_high_entropy=include_high_entropy,
            )
            if rewritten is not None:
                _atomic_rewrite_file(path, rewritten)

    return ScrubReport(
        dry_run=not apply,
        store_path=str(db_path),
        store_exists=store_exists,
        include_high_entropy=include_high_entropy,
        total_matches=total_matches,
        by_shape={k: by_shape[k] for k in sorted(by_shape)},
        by_target={k: by_target[k] for k in sorted(by_target)},
        matched_beliefs=len(belief_hits),
        locked_beliefs=locked_count,
        backups_found=backups,
    )
