"""One-line manifest entries for reference-tier locks (#1016-B).

A reference lock is surfaced as one line, `ref <id>: "<topic>"`, so
injection stays about constant whatever the lock's full length; the agent
reads the full text on demand. A belief already rendered this epoch is
surfaced as `seen <id>: "<topic>"` (#1382).

Moved out of `retrieval` so `user_locks` can price a reference lock
without importing `retrieval`, which imports `user_locks` (#1971 review).
`retrieval` re-exports every name here, so existing callers keep working.
Imports only `aelfrice.models`.
"""
from __future__ import annotations

from typing import Final

from aelfrice.models import LOCK_TIER_REFERENCE, LOCK_USER, Belief

# Cap on the manifest topic. A reference lock is surfaced as one line,
# `ref <id>: "<topic>"`, so injection stays about constant whatever the
# lock's full length; the agent reads full text on demand.
LOCK_TOPIC_MAX: Final[int] = 80


def lock_topic(content: str) -> str:
    """Deterministic one-line topic for a reference lock's manifest entry.

    Whitespace-collapsed; the first sentence if it ends within the cap,
    else a hard char-cap with an ellipsis. No ML: a pure string
    transform so the manifest is reproducible. Internal double-quotes are
    flattened to single so the `"<topic>"` wrapper stays unambiguous.
    """
    collapsed = " ".join(content.split()).replace('"', "'")
    if not collapsed:
        return ""
    for sep in (". ", "? ", "! "):
        idx = collapsed.find(sep)
        if 0 <= idx < LOCK_TOPIC_MAX:
            return collapsed[: idx + 1].strip()
    if len(collapsed) <= LOCK_TOPIC_MAX:
        return collapsed
    return collapsed[:LOCK_TOPIC_MAX].rstrip() + "…"


def lock_manifest_line(b: Belief) -> str:
    """One-line manifest entry for a reference-tier lock (#1016-B)."""
    return f'ref {b.id}: "{lock_topic(b.content)}"'


def seen_manifest_line(b: Belief) -> str:
    """One-line reference to a belief already rendered verbatim this epoch.

    #1382: the full text is already in this context window, above, so the
    entry points at it rather than telling the reader to go fetch it, which is
    what a `ref` entry means. Same escaping path and same topic extraction as
    `lock_manifest_line`, so a differential entry cannot spoof the envelope
    any more than a reference entry can.
    """
    return f'seen {b.id}: "{lock_topic(b.content)}"'


def is_reference_lock(b: Belief) -> bool:
    """True iff `b` is a user lock demoted to the bounded reference tier."""
    return b.lock_level == LOCK_USER and b.lock_tier == LOCK_TIER_REFERENCE
