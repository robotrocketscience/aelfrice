"""Deterministic CITES candidate log writer (#2027).

Records CITES candidate relations in ``edge_log`` with ``applied = 0``
without writing any row to ``edges`` until a precision test passes
(ADR 0017).

Rule: a source belief's text names a target belief's 16-hex id as a
whole token, the endpoints differ, and both endpoints are active
(``valid_to IS NULL``) and not phantoms (``origin != 'speculative'``).
"""
from __future__ import annotations

import re
from typing import Final

from aelfrice.models import EDGE_CITES, ORIGIN_SPECULATIVE
from aelfrice.store import MemoryStore

_HEX16_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"\b([0-9a-fA-F]{16})\b")


def extract_cites_target_ids(text: str) -> tuple[str, ...]:
    """Return unique lowercased 16-hex whole tokens from ``text`` in order."""
    seen: set[str] = set()
    out: list[str] = []
    for m in _HEX16_TOKEN_RE.finditer(text):
        tok = m.group(1).lower()
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    return tuple(out)


def log_cites_candidates(
    store: MemoryStore,
    src_id: str,
    *,
    ts: str | None = None,
) -> int:
    """Record CITES candidate log rows for ``src_id``; return count inserted.

    Writes only to ``edge_log`` with ``applied = 0``. Never writes to
    ``edges``.
    """
    if store.read_only:
        return 0
    src = store.get_belief(src_id)
    if src is None or src.origin == ORIGIN_SPECULATIVE:
        return 0
    candidates = extract_cites_target_ids(src.content)
    if not candidates:
        return 0
    written = 0
    for dst_id in candidates:
        if dst_id == src.id:
            continue
        dst = store.get_belief(dst_id)
        if dst is None or dst.origin == ORIGIN_SPECULATIVE:
            continue
        if store.record_edge_log(
            src.id,
            dst.id,
            EDGE_CITES,
            weight=1.0,
            anchor_text=dst.id,
            applied=False,
            ts=ts,
        ):
            written += 1
    return written


__all__ = [
    "extract_cites_target_ids",
    "log_cites_candidates",
]
