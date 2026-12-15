"""Phase 0 gated lock delivery (#1931).

When enabled on ``UserPromptSubmit`` (prompt 2+ of a session), unconditional
user locks are sent at ``SessionStart`` (startup and compaction) and on the
session's first prompt, and re-sent on a later prompt only when:

1. **Keyword matcher:** the raw prompt and the lock share at least two word
   stems (Porter-stemmed via ``bm25.tokenize_stemmed``) of 3 or more
   characters, counting only stems that appear in at most 10% of the store's
   active beliefs (the 10% DF cap applies when the store has at least 10
   active beliefs; smaller stores keep all stems >= 3 chars).
2. **Category matcher:** ``belief_categories`` is enabled and the lock belongs
   to a category whose keyword trigger matches the raw prompt
   (``category.keyword_hit`` only; ``Category.always_on`` does not pin locks).

Matched unconditional locks are pinned in ``L0``. Unmatched unconditional
locks are not pinned: repository locks compete in the normal retrieval lanes
(L2.5/L1/BFS/spine), and user-scope locks compete via
``hook_payload.score_lock_relevance`` merged into L1 candidates. Explicit
``#2043`` triggered locks (``lock_trigger`` set) stay strictly governed by
``lock_fires_on_prompt`` / ``lock_fires_on_action``.
"""
from __future__ import annotations

import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast

from aelfrice import category as catmod
from aelfrice.config_discovery import discover_config
from aelfrice.lock_triggers import (
    LockTrigger,
    dedup_rules_once,
    lock_fires_on_action,
    lock_fires_on_prompt,
)
from aelfrice.models import LOCK_USER, Belief
from aelfrice.user_locks import is_user_scope_lock

if TYPE_CHECKING:
    from aelfrice.bm25 import BM25IndexCache
    from aelfrice.store import MemoryStore

KEYWORD_MIN_STEM_LEN: Final[int] = 3
KEYWORD_MIN_SHARED_STEMS: Final[int] = 2
KEYWORD_MAX_DF_FRACTION: Final[float] = 0.10
KEYWORD_SMALL_STORE_FLOOR: Final[int] = 10


@dataclass(frozen=True)
class LockPartition:
    """Result of partitioning locks for a single retrieval call."""

    pinned: list[Belief]
    excluded_ids: set[str]
    unpinned_user_locks: list[Belief]


def _stems_ge3(text: str) -> set[str]:
    """Return distinct Porter stems of length >= 3 from ``text``."""
    from aelfrice.bm25 import tokenize_stemmed  # noqa: PLC0415

    return {
        stem
        for stem in tokenize_stemmed(text)
        if len(stem) >= KEYWORD_MIN_STEM_LEN
    }


def _rare_prompt_stems(
    store: MemoryStore,
    prompt: str,
    *,
    bm25f_cache: BM25IndexCache | None = None,
) -> set[str]:
    """Return prompt stems >= 3 chars passing the <= 10% corpus DF rule."""
    prompt_stems = _stems_ge3(prompt)
    if len(prompt_stems) < KEYWORD_MIN_SHARED_STEMS:
        return set()

    if bm25f_cache is None:
        if store.count_active_beliefs() < KEYWORD_SMALL_STORE_FLOOR:
            return prompt_stems
        from aelfrice.bm25 import BM25IndexCache as _BM25IndexCache  # noqa: PLC0415

        index = _BM25IndexCache(store).get()
    else:
        index = bm25f_cache.get()

    n_docs = len(index.belief_ids)
    if n_docs < KEYWORD_SMALL_STORE_FLOOR:
        return prompt_stems

    import numpy as np  # noqa: PLC0415

    max_df = int(KEYWORD_MAX_DF_FRACTION * n_docs)
    tf_any: Any = index.tf
    indices: Any = np.asarray(tf_any.indices)
    rare: set[str] = set()
    for stem in prompt_stems:
        col = index.vocabulary.get(stem)
        if col is None:
            rare.add(stem)
            continue
        df = int(np.count_nonzero(indices == col))
        if df <= max_df:
            rare.add(stem)
    return rare


def _load_category_toml_config(
    start: Path | None = None,
) -> dict[str, object] | None:
    """Read ``.aelfrice.toml`` for ``category.is_enabled`` when caller omitted it."""
    candidate = discover_config(start)
    if candidate is None:
        return None
    try:
        raw = candidate.read_bytes()
        parsed: Any = tomllib.loads(raw.decode("utf-8", errors="replace"))
    except (OSError, tomllib.TOMLDecodeError):
        return None
    if not isinstance(parsed, dict):
        return None
    return cast("dict[str, object]", parsed)


def _category_matched_lock_ids(
    store: MemoryStore,
    prompt: str,
    *,
    category_config: Mapping[str, object] | None = None,
) -> set[str]:
    """Return repo unconditional-lock ids matched by an enabled category keyword."""
    cfg = (
        dict(category_config)
        if category_config is not None
        else _load_category_toml_config()
    )
    if not catmod.is_enabled(cfg):
        return set()

    matched_ids: set[str] = set()
    for cat in store.list_categories():
        # #1931 decision: match on keyword_hit only, never Category.always_on.
        if not catmod.keyword_hit(prompt, cat.trigger):
            continue
        for member in store.get_beliefs_for_category(cat.name):
            if (
                member.lock_level == LOCK_USER
                and LockTrigger.from_json(getattr(member, "lock_trigger", None)) is None
            ):
                matched_ids.add(member.id)
    return matched_ids


def partition_locks(  # noqa: PLR0913 -- public lock-partitioning API called from retrieval
    store: MemoryStore,
    all_locked: Sequence[Belief],
    *,
    effective_prompt: str,
    query_nonempty: bool,
    action_payload: Mapping[str, object] | None = None,
    gate_locks: bool = False,
    bm25f_cache: BM25IndexCache | None = None,
    category_config: Mapping[str, object] | None = None,
) -> LockPartition:
    """Partition ``all_locked`` into pinned L0 locks, excluded ids, and unpinned user locks.

    - ``#2043`` triggered locks (``lock_trigger`` set) stay strictly governed
      by ``lock_fires_on_prompt`` / ``lock_fires_on_action``. Missed triggered
      locks remain in ``excluded_ids`` so no matcher or lane can surface them.
    - When ``gate_locks`` is False (or ``query_nonempty`` is False), every
      unconditional lock is pinned, preserving existing behavior.
    - When ``gate_locks`` and ``query_nonempty`` are True, an unconditional
      lock is pinned iff it matches the keyword matcher (>= 2 rare shared
      stems) or the category keyword matcher. Unmatched repo locks stay out of
      ``excluded_ids`` so retrieval lanes can surface them; unmatched
      user-scope locks are returned in ``unpinned_user_locks`` for L1 merge.
    """
    pinned_raw: list[Belief] = []
    missed_triggered_ids: set[str] = set()
    unconditional: list[Belief] = []

    for b in all_locked:
        raw_trigger = getattr(b, "lock_trigger", None)
        trigger = LockTrigger.from_json(raw_trigger)
        if trigger is not None:
            fired = False
            if effective_prompt and lock_fires_on_prompt(raw_trigger, effective_prompt):
                fired = True
            if (
                not fired
                and action_payload is not None
                and lock_fires_on_action(raw_trigger, action_payload)
            ):
                fired = True
            if fired:
                pinned_raw.append(b)
            else:
                missed_triggered_ids.add(b.id)
        else:
            unconditional.append(b)

    unpinned_user_locks: list[Belief] = []
    if not (gate_locks and query_nonempty):
        pinned_raw.extend(unconditional)
    elif unconditional:
        empty_set: set[str] = set()
        rare_stems: set[str] = (
            _rare_prompt_stems(store, effective_prompt, bm25f_cache=bm25f_cache)
            if effective_prompt.strip()
            else empty_set
        )
        cat_ids: set[str] = (
            _category_matched_lock_ids(
                store, effective_prompt, category_config=category_config,
            )
            if effective_prompt.strip()
            else empty_set
        )
        for b in unconditional:
            kw_match = (
                len(rare_stems) >= KEYWORD_MIN_SHARED_STEMS
                and len(rare_stems & _stems_ge3(b.content)) >= KEYWORD_MIN_SHARED_STEMS
            )
            cat_match = (not is_user_scope_lock(b)) and (b.id in cat_ids)
            if kw_match or cat_match:
                pinned_raw.append(b)
            elif is_user_scope_lock(b):
                unpinned_user_locks.append(b)

    pinned = dedup_rules_once(pinned_raw)
    excluded_ids = {b.id for b in pinned} | missed_triggered_ids
    return LockPartition(
        pinned=pinned,
        excluded_ids=excluded_ids,
        unpinned_user_locks=unpinned_user_locks,
    )
