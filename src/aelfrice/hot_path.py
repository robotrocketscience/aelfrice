"""Hot-path touch state — v1 storage substrate (#748 / #816).

Pure helpers + constants for the per-(belief, session) touch-state
sidecar table (`belief_touches`). The schema and the store-side write /
read APIs live in :mod:`aelfrice.store`; this module owns the
fire-window predicate, the event-kind bitmask values, and the default
window-K module constant.

DESIGN.md v1 (`6b40538`, lab `experiments/hot-path/DESIGN.md`) is the
source of truth for the scope this module ships against:

- **Boolean decay only.** No exponential `tau`. H2 refuted at R2c/R2d
  on the lab corpus — exponential and boolean produce indistinguishable
  rerank orderings at the pre-registered gate. The decay shape here is
  a window check against a monotonic counter, not a sum over touches
  with a decay kernel.
- **INJECTION-only events.** H4 refuted at R4/R4b/R4c/R4d/R4e/R5 — the
  top-K Jaccard between INJECTION-only and INJECTION + retrieve_hit is
  1.000 across the lab corpus. `retrieve_hit`, `bfs_visit`, and
  `user_action` are out for v1; the bitmask reserves the bits.
- **No rerank consumer.** Touch state is written but not read at
  rerank time. R7c (2026-05-15) found production posterior-touch
  correlation above the 0.60 crossover R7b pre-committed
  (rho_mixed = +0.87 on the aelfrice corpus, +0.72 on an
  independent corpus); the originally-modelled posterior-rerank
  touch-temperature multiplier is deferred-with-evidence and is not
  scheduled. The multiplier helper in this module has no production
  caller and is not slated to get one. See #848 for the tracker.

Locked decisions honored:

- **Determinism** (`c06f8d575fad71fb`, #605). ``current_fire_idx`` and
  ``last_fire_idx`` are monotonic integers, never wall-clock. Same
  query + same store + same fire_idx → same predicate verdict across
  replays.
- **Federation** (`d0c5ecdebb3f0f4d`, #661). Touch state is per-DB;
  foreign federated beliefs come in cold every read. The store table's
  composite PK ``(belief_id, session_id)`` is the structural guarantee
  — no cross-scope rows exist by construction.
- **PHILOSOPHY narrow surface** (#605). Pure stdlib. No ML, no
  embeddings, no LLM. The predicate is one integer comparison.
"""

from __future__ import annotations

import os
import sys
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import IO, Any, Final, cast

from aelfrice.config_discovery import discover_config

ENV_HOT_PATH_TOUCHES: Final[str] = "AELFRICE_HOT_PATH_TOUCHES"
SECTION: Final[str] = "hot_path"
RECORD_TOUCHES_KEY: Final[str] = "record_touches"

_ENV_TRUTHY: Final[frozenset[str]] = frozenset({"1", "true", "yes", "on"})
_ENV_FALSY: Final[frozenset[str]] = frozenset({"0", "false", "no", "off"})

DEFAULT_TOUCH_WINDOW_K: Final[int] = 50
"""Default K for the "touched in last K fires" predicate.

Sourced from R2c's per-session corpus scale (`HYPOTHESES.md §H2`,
canonical cell). Promotion to a `meta:retrieval.hot_window_K` knob is
an explicit follow-up if H3 lands and motivates tuning — DESIGN.md v1
locks the constant per the ratified "non-decisions" section: move it
only by re-measurement, not by config knob.
"""

# Event-kind bitmask values. Only ``INJECTION`` (bit 0) is populated in
# v1; bits 1-3 are schema-reserved for v2 expansion if a future
# campaign re-opens H4 under different telemetry.
TOUCH_EVENT_KIND_INJECTION: Final[int] = 1 << 0
"""Bit 0. Set on the UPS + PreToolUse output-side injection path."""

TOUCH_EVENT_KIND_RETRIEVE_HIT: Final[int] = 1 << 1
"""Bit 1. Reserved. v1 does not write this bit; H4 refuted at R4."""

TOUCH_EVENT_KIND_BFS_VISIT: Final[int] = 1 << 2
"""Bit 2. Reserved. v1 does not write this bit."""

TOUCH_EVENT_KIND_USER_ACTION: Final[int] = 1 << 3
"""Bit 3. Reserved. v1 does not write this bit (H4a deferred)."""


def is_hot(
    *,
    last_fire_idx: int,
    current_fire_idx: int,
    window_k: int = DEFAULT_TOUCH_WINDOW_K,
) -> bool:
    """True iff ``last_fire_idx`` falls inside the last ``window_k`` fires.

    Boolean decay shape from DESIGN.md v1 §"Decay shape — H2 REFUTED
    for exponential":

        is_hot(b) iff touch.last_fire_idx >= current_fire_idx - window_k

    No wall-clock; ``fire_idx`` is a monotonic per-session counter.
    Negative ``last_fire_idx`` (sentinel for "never touched in this
    session") returns False at any positive ``window_k`` because the
    comparison ``-1 >= current_fire_idx - window_k`` is false whenever
    ``current_fire_idx > window_k - 1`` — which always holds at the
    point the predicate is queried (current_fire_idx is the *next* fire
    about to write, never zero on a populated touch row).
    """
    if window_k <= 0:
        raise ValueError(f"window_k must be > 0; got {window_k!r}")
    if current_fire_idx < 0:
        raise ValueError(
            f"current_fire_idx must be >= 0; got {current_fire_idx!r}"
        )
    return last_fire_idx >= current_fire_idx - window_k


def _env_override(env: Mapping[str, str] | None) -> bool | None:
    """Return True/False if ``AELFRICE_HOT_PATH_TOUCHES`` holds a recognised
    truthy/falsy value, else None."""
    src = env if env is not None else os.environ
    raw = src.get(ENV_HOT_PATH_TOUCHES)
    if raw is None:
        return None
    norm = raw.strip().lower()
    if norm in _ENV_TRUTHY:
        return True
    if norm in _ENV_FALSY:
        return False
    return None


def _read_toml(start: Path | None, stderr: IO[str]) -> bool | None:
    """Read ``[hot_path] record_touches`` from ``.aelfrice.toml``.

    Returns None on missing file / section / key / malformed TOML /
    non-bool value; never raises.
    """
    try:
        candidate = discover_config(start)
    except (OSError, ValueError) as exc:
        try:
            print(
                f"aelfrice hot_path: cannot look for .aelfrice.toml: {exc}",
                file=stderr,
            )
        except OSError:
            # Best-effort stderr warning; broken stderr must not fail callers.
            pass
        return None
    if candidate is None:
        return None
    try:
        parsed: dict[str, Any] = tomllib.loads(
            candidate.read_bytes().decode("utf-8", errors="replace"),
        )
    except (OSError, tomllib.TOMLDecodeError, RecursionError) as exc:
        try:
            print(
                f"aelfrice hot_path: cannot read {RECORD_TOUCHES_KEY} in "
                f"{candidate}: {exc}",
                file=stderr,
            )
        except OSError:
            # Best-effort stderr warning; broken stderr must not fail callers.
            pass
        return None
    section_obj: Any = parsed.get(SECTION, {})
    if not isinstance(section_obj, dict):
        return None
    val: Any = cast("dict[str, Any]", section_obj).get(RECORD_TOUCHES_KEY)
    if val is not None and not isinstance(val, bool):
        try:
            print(
                f"aelfrice hot_path: expected boolean [{SECTION}].{RECORD_TOUCHES_KEY} in "
                f"{candidate}, got {type(val).__name__}; ignoring",
                file=stderr,
            )
        except OSError:
            # Best-effort stderr warning; broken stderr must not fail callers.
            pass
        return None
    return val if isinstance(val, bool) else None


def is_hot_path_touches_enabled(
    explicit: bool | None = None,
    *,
    start: Path | None = None,
    env: Mapping[str, str] | None = None,
    stderr: IO[str] | None = None,
) -> bool:
    """Resolve whether ``UserPromptSubmit`` writes ``belief_touches`` (#1917).

    Precedence (first decisive wins):
      1. ``AELFRICE_HOT_PATH_TOUCHES`` env var (truthy/falsy normalised).
      2. Explicit ``explicit`` kwarg from the caller.
      3. ``[hot_path] record_touches`` in ``.aelfrice.toml``.
      4. Default: ``False`` (off since #1917; no retrieval consumer has
         shipped).
    """
    override = _env_override(env)
    if override is not None:
        return override
    if explicit is not None:
        return explicit
    serr = stderr if stderr is not None else sys.stderr
    from_toml = _read_toml(start, serr)
    return from_toml if from_toml is not None else False


__all__ = [
    "DEFAULT_TOUCH_WINDOW_K",
    "ENV_HOT_PATH_TOUCHES",
    "RECORD_TOUCHES_KEY",
    "SECTION",
    "TOUCH_EVENT_KIND_BFS_VISIT",
    "TOUCH_EVENT_KIND_INJECTION",
    "TOUCH_EVENT_KIND_RETRIEVE_HIT",
    "TOUCH_EVENT_KIND_USER_ACTION",
    "is_hot",
    "is_hot_path_touches_enabled",
]
