"""Context-rebuilder: post-compaction retrieval-curated context block.

When the harness compacts context, it fires a SessionStart
hook with `source == "compact"` immediately afterward. (Per #1031, a
PreCompact hook cannot inject `additionalContext` and is neutered --
see `aelfrice.hook.pre_compact`.) This module supplies the retrieval
half of that path: it reads the most recent N turns from a transcript
log, runs aelfrice retrieval against those turns to surface load-
bearing beliefs, and returns a single XML-tag-delimited context block
that `aelfrice.hook.session_start()` writes to stdout when it fires
post-compaction, which the harness then injects above the next prompt.

v1.4.0 (closes #139) replaces the v1.2.0a0 alpha's per-token union
retrieval workaround with the v1.3 `retrieve()` codepath (L0 + L1 +
L2.5 in one call). It also wires:

  * **Session-scoped retrieval.** When the latest transcript turn
    carries a `session_id`, beliefs whose `session_id` matches are
    pulled from the store and ranked above L1 BM25 hits (but below
    L0 locked beliefs and L2.5 entity hits).
  * **Triple/entity-extracted query construction.** The query fed
    to `retrieve()` is built from entities and triples extracted
    from the recent turns -- no more flat whitespace concatenation.
  * **Configurable budgets via `.aelfrice.toml`.** The
    `[rebuilder] turn_window_n` and `[rebuilder] token_budget`
    keys override the defaults of 50 and 4000 respectively.
  * **Raw stdout, no JSON envelope.** Since #1031 the harness rejects
    `additionalContext` emitted from a PreCompact hook, so the block
    is written as raw text to stdout by `aelfrice.hook.session_start()`
    on `source == "compact"` instead.

Augment-mode only at v1.4.0. Both the harness's compaction summary
and the rebuilder's block land in the new context. Suppress mode
(replacing the harness compaction entirely) is parked for v2.x per
[ROADMAP.md](../docs/concepts/ROADMAP.md).

The pure rebuild() function is decoupled from the I/O paths so the
eval harness can drive it directly with a pre-loaded list of recent
turns. Two adapters convert different on-disk transcript formats
into that list: read_recent_turns_aelfrice() for the canonical
turns.jsonl format described in docs/design/transcript_ingest.md, and
read_recent_turns_claude_transcript() for Claude Code's internal
transcript format.

Output schema:

    <aelfrice-rebuild>
      <recent-turns>
        <turn role="user">...</turn>
        <turn role="assistant">...</turn>
      </recent-turns>
      <retrieved-beliefs budget_used="N/M">
        <belief id="..." locked="true">...</belief>
        <belief id="..." session_scoped="true">...</belief>
        <belief id="..." locked="false">...</belief>
      </retrieved-beliefs>
      <continue/>
    </aelfrice-rebuild>

The <continue/> marker is the stable signal the model interprets as
"resume the prior task using the above context, do not greet, do not
summarize."

`locked` has a machine consumer outside this module. The #871
`<cadence-resume>` recap is this block spliced into the hook's own
injection envelope, and `hook._element_is_locked` reads the attribute
back off the rendered element to decide what the block ceiling may shed.
Read that function before changing the spelling; the hook spells the same
thing `lock="user"` and accepts both (#1570).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, IO, cast

from aelfrice.hook_payload import lock_overflow_line
from aelfrice.stream_encoding import read_payload_text

from aelfrice.models import LOCK_USER, Belief
from aelfrice.query_understanding import transform_query
from aelfrice.compression import compress_for_retrieval
from aelfrice.lock_manifest import lock_topic as _lock_topic
from aelfrice.retrieval import (
    filter_active_locks,
    is_reference_lock,
    resolve_use_type_aware_compression,
    retrieve,
)
from aelfrice.scoring import posterior_mean
from aelfrice.store import MemoryStore
from aelfrice.user_locks import (
    is_user_scope_lock,
    merge_lock_sets,
    read_user_locks,
)

# Re-exported, not re-implemented (#1527). The rebuilder config and the
# phase-1a rebuild_log moved into `aelfrice.rebuild_log`, a module that imports
# no part of the retrieval subtree, so `hook.py`'s prompt-shape gate can
# resolve them on a skipped fire without loading the very thing it is skipping.
# Every name kept its old spelling and behaviour; this block exists so
# `from aelfrice.context_rebuilder import ...` keeps working for the CLI, the
# benchmarks and the existing tests. Written in the redundant-alias form,
# which is how a type checker is told an import is a deliberate re-export
# rather than a dead one.
from aelfrice.rebuild_log import (
    DEFAULT_FLOOR_L1 as DEFAULT_FLOOR_L1,
    DEFAULT_FLOOR_SESSION as DEFAULT_FLOOR_SESSION,
    DEFAULT_QUERY_ENTITY_CAP as DEFAULT_QUERY_ENTITY_CAP,
    DEFAULT_QUERY_STRATEGY as DEFAULT_QUERY_STRATEGY,
    DEFAULT_REBUILD_LOG_ENABLED as DEFAULT_REBUILD_LOG_ENABLED,
    DEFAULT_REBUILDER_TOKEN_BUDGET as DEFAULT_REBUILDER_TOKEN_BUDGET,
    DEFAULT_THRESHOLD_FRACTION as DEFAULT_THRESHOLD_FRACTION,
    DEFAULT_TRIGGER_MODE as DEFAULT_TRIGGER_MODE,
    DEFAULT_TURN_WINDOW_N as DEFAULT_TURN_WINDOW_N,
    MIN_QUERY_TOKEN_LENGTH as MIN_QUERY_TOKEN_LENGTH,
    QUERY_STRATEGY_KEY as QUERY_STRATEGY_KEY,
    REBUILD_FLOOR_L1_KEY as REBUILD_FLOOR_L1_KEY,
    REBUILD_FLOOR_SECTION as REBUILD_FLOOR_SECTION,
    REBUILD_FLOOR_SESSION_KEY as REBUILD_FLOOR_SESSION_KEY,
    REBUILD_LOG_DIRNAME as REBUILD_LOG_DIRNAME,
    REBUILD_LOG_ENABLED_KEY as REBUILD_LOG_ENABLED_KEY,
    REBUILD_LOG_ENV as REBUILD_LOG_ENV,
    REBUILD_LOG_MAX_BYTES as REBUILD_LOG_MAX_BYTES,
    REBUILD_LOG_SECTION as REBUILD_LOG_SECTION,
    REBUILDER_SECTION as REBUILDER_SECTION,
    THRESHOLD_FRACTION_KEY as THRESHOLD_FRACTION_KEY,
    TOKEN_BUDGET_KEY as TOKEN_BUDGET_KEY,
    TRIGGER_MODE_DYNAMIC as TRIGGER_MODE_DYNAMIC,
    TRIGGER_MODE_KEY as TRIGGER_MODE_KEY,
    TRIGGER_MODE_MANUAL as TRIGGER_MODE_MANUAL,
    TRIGGER_MODE_THRESHOLD as TRIGGER_MODE_THRESHOLD,
    TURN_WINDOW_KEY as TURN_WINDOW_KEY,
    VALID_TRIGGER_MODES as VALID_TRIGGER_MODES,
    RebuilderConfig as RebuilderConfig,
    RecentTurn as RecentTurn,
    load_rebuilder_config as load_rebuilder_config,
    record_user_prompt_submit_log as record_user_prompt_submit_log,
)

# The private half. `rebuild_v14` and the floor path below still call these,
# so they are imports this module uses, not just re-exports -- but a leading
# underscore across a module boundary is what `reportPrivateUsage` exists to
# flag, and it cannot tell a leaked internal from a subsystem deliberately
# split across two files. Suppressed per name so a genuinely new private
# import still has to justify itself.
from aelfrice.rebuild_log import (
    _append_rebuild_log_record as _append_rebuild_log_record,  # pyright: ignore[reportPrivateUsage]
    _belief_lock_level_for_log as _belief_lock_level_for_log,  # pyright: ignore[reportPrivateUsage]
    _build_rebuild_log_record as _build_rebuild_log_record,  # pyright: ignore[reportPrivateUsage]
    _empty_scores as _empty_scores,  # pyright: ignore[reportPrivateUsage]
    _query_for_recent_turns as _query_for_recent_turns,  # pyright: ignore[reportPrivateUsage]
    _query_tokens as _query_tokens,  # pyright: ignore[reportPrivateUsage]
    _rebuild_log_dir_for_db as _rebuild_log_dir_for_db,  # pyright: ignore[reportPrivateUsage]
    _rebuild_log_disabled_via_env as _rebuild_log_disabled_via_env,  # pyright: ignore[reportPrivateUsage]
)

if TYPE_CHECKING:
    from aelfrice.working_state import WorkingState

# --- Legacy v1.2.0a0 constants (preserved for backwards compatibility) ----

DEFAULT_N_RECENT_TURNS: Final[int] = 10
"""Legacy default kept for v1.2.0a0 callers. v1.4.0 callers should
use `DEFAULT_TURN_WINDOW_N` (50) instead. The hook entry point in
`aelfrice.hook` reads the v1.4 default by default."""

DEFAULT_TOKEN_BUDGET: Final[int] = 2000
"""Legacy default kept for v1.2.0a0 callers of the plain `rebuild()`
function (exercised only by the unit-test suite). `aelf rebuild
--budget` and the v1.4 hook path both resolve to
`DEFAULT_REBUILDER_TOKEN_BUDGET` (4000) via `rebuild_v14()`."""

DEFAULT_PER_TOKEN_LIMIT: Final[int] = 20

# --- Relevance floor (#289 / #364) ---------------------------------------

FLOOR_SCORED_QUERY_LIMIT: Final[int] = 200
"""Cap on `search_beliefs_scored()` rows pulled to derive bm25_raw
for the floor's composite score. Generous enough to cover the
retrieve()-returned candidate set in normal operation; bounded so a
pathological store cannot turn the floor into an O(N) scan."""

# --- Format constants -----------------------------------------------------

_CHARS_PER_TOKEN: Final[float] = 4.0
MAX_TURN_TEXT_CHARS: Final[int] = 500
"""Per-turn text truncation in the rebuild block.

Recent turns are decoration, not load-bearing -- the retrieved beliefs
carry the durable session state. Cap each turn's quoted text so the
block size stays bounded even when one turn is enormous (e.g., a
pasted log)."""

RECENT_TURNS_ROOM_SHARE: Final[float] = 0.35
"""Maximum share of `room_chars` that `<recent-turns>` may claim (#1981).

Only applied on the room-bounded cadence-checkpoint path (`room_chars is
not None`). Ranks turns below beliefs per `MAX_TURN_TEXT_CHARS`, so a
50-turn window drops its oldest turns first instead of starving
`<retrieved-beliefs>`."""

OPEN_TAG: Final[str] = "<aelfrice-rebuild>"
CLOSE_TAG: Final[str] = "</aelfrice-rebuild>"


# --- Hook envelope --------------------------------------------------------

HOOK_EVENT_NAME: Final[str] = "PreCompact"
"""Value Claude Code expects in `hookSpecificOutput.hookEventName`
when a PreCompact hook emits its `additionalContext` payload."""




# --- Public rebuild API ---------------------------------------------------


def rebuild(
    recent_turns: list[RecentTurn],
    store: MemoryStore,
    *,
    token_budget: int = DEFAULT_TOKEN_BUDGET,
) -> str:
    """Build the rebuild context block. Pure function.

    Legacy v1.2.0a0 entry point. Retained for the direct-caller
    unit-test suite (`tests/test_context_rebuilder.py`); the `aelf
    rebuild` CLI and the eval harness have both moved to
    `rebuild_v14()`. Uses the legacy per-token union retrieval. New
    callers (the v1.4 hook) should use `rebuild_v14()` for the
    L0+L1+L2.5 path.

    Given a list of recent turns and an open MemoryStore, retrieve the
    most relevant beliefs and emit the formatted XML block.
    Deterministic given the same inputs and store contents -- the
    eval harness depends on this.

    Empty recent_turns: retrieval returns L0 locked only, the block is
    still well-formed (no <recent-turns> section).
    """
    hits = _retrieve_for_rebuild(
        store, recent_turns, token_budget=token_budget
    )
    return _format_block(
        recent_turns, hits, set(), token_budget=token_budget,
    )


@dataclass
class _RebuildPackState:
    """Mutable packing state and counters shared across `rebuild_v14` tiers."""

    token_budget: int
    compress_on: bool
    rendered_line_budget: bool
    clamped_room: int | None
    outside_chars: int
    out: list[Belief]
    omitted_lock_ids: list[str]
    seen_hashes: set[str]
    hash_to_packed_id: dict[str, str]
    log_candidates: list[dict[str, object]]
    used: int = 0
    used_chars: int = 0
    n_dropped_by_dedup: int = 0
    n_dropped_by_budget: int = 0
    n_dropped_by_floor: int = 0
    locks_overflowed: bool = False

    def fits_room(
        self,
        next_belief_chars: int,
        omitted: Sequence[str] = (),
    ) -> bool:
        if self.clamped_room is None:
            return True
        return (
            _projected_block_chars(
                self.outside_chars,
                self.used_chars + next_belief_chars,
                self.token_budget,
                omitted_lock_ids=omitted,
            )
            <= self.clamped_room
        )


def _all_locks_fit_room(
    state: _RebuildPackState,
    candidate_locks: list[Belief],
) -> bool:
    if state.clamped_room is None or not candidate_locks:
        return True
    total_lock_tokens = sum(
        _estimate_belief_tokens(
            b,
            compress_on=state.compress_on,
            rendered_line=state.rendered_line_budget,
            session_scoped=False,
        )
        for b in candidate_locks
    )
    total_lock_chars = sum(
        len(_format_belief_line(b, session_scoped=False)) + 1
        for b in candidate_locks
    )
    return (
        total_lock_tokens <= state.token_budget
        and _projected_block_chars(
            state.outside_chars,
            total_lock_chars,
            state.token_budget,
        )
        <= state.clamped_room
    )


def _pack_candidate_locks(
    state: _RebuildPackState,
    candidate_locks: list[Belief],
    *,
    bound_locks: bool,
) -> None:
    """Pack L0 locks into `state`, enforcing `bound_locks` when enabled."""
    all_locks_fit = (
        _all_locks_fit_room(state, candidate_locks) if bound_locks else True
    )
    for idx, b in enumerate(candidate_locks):
        cost = _estimate_belief_tokens(
            b,
            compress_on=state.compress_on,
            rendered_line=state.rendered_line_budget,
            session_scoped=False,
        )
        line_chars = (
            len(_format_belief_line(b, session_scoped=False)) + 1
            if state.clamped_room is not None
            else 0
        )
        over_room = False
        if bound_locks:
            if state.locks_overflowed or state.used + cost > state.token_budget:
                over_room = True
            elif state.clamped_room is not None and not all_locks_fit:
                projected_omitted = [c.id for c in candidate_locks[idx + 1 :]]
                over_room = not projected_omitted or not state.fits_room(
                    line_chars, omitted=projected_omitted,
                )
        if over_room:
            state.locks_overflowed = True
            state.omitted_lock_ids.append(b.id)
            state.n_dropped_by_budget += 1
            state.log_candidates.append(
                {
                    "belief_id": b.id,
                    "rank": len(state.log_candidates) + 1,
                    "scores": _empty_scores(),
                    "lock_level": _belief_lock_level_for_log(b),
                    "decision": "dropped",
                    "reason": "budget_exceeded",
                }
            )
            continue
        state.out.append(b)
        state.used += cost
        state.used_chars += line_chars
        state.seen_hashes.add(b.content_hash)
        state.hash_to_packed_id[b.content_hash] = b.id
        state.log_candidates.append(
            {
                "belief_id": b.id,
                "rank": len(state.log_candidates) + 1,
                "scores": _empty_scores(),
                "lock_level": _belief_lock_level_for_log(b),
                "decision": "packed",
                "reason": None,
            }
        )


def _pack_scored_tier(
    state: _RebuildPackState,
    candidates: list[Belief],
    bm25_lookup: dict[str, float],
    *,
    session_scoped: bool,
    floor: float,
    floor_label: str,
    skip_ids: set[str] | None = None,
) -> None:
    """Pack session-scoped or L1/L2.5 candidates against dedup, floor, and budget."""
    budget_exceeded = state.locks_overflowed
    for b in candidates:
        if skip_ids is not None and b.id in skip_ids:
            continue
        bm25_raw = bm25_lookup.get(b.id)
        composite = floor_composite_score(bm25_raw, b.alpha, b.beta)
        decision: str
        reason: str | None
        if b.content_hash in state.seen_hashes:
            decision = "dropped"
            reason = (
                f"content_hash_collision_with:{state.hash_to_packed_id[b.content_hash]}"
            )
            state.n_dropped_by_dedup += 1
        elif composite < floor:
            decision = "dropped"
            reason = f"{floor_label}:{composite:.4f}<{floor:.4f}"
            state.n_dropped_by_floor += 1
        elif budget_exceeded:
            decision = "dropped"
            reason = "budget_exceeded"
            state.n_dropped_by_budget += 1
        else:
            cost = _estimate_belief_tokens(
                b,
                compress_on=state.compress_on,
                rendered_line=state.rendered_line_budget,
                session_scoped=session_scoped,
            )
            line_chars = (
                len(_format_belief_line(b, session_scoped=session_scoped)) + 1
                if state.clamped_room is not None
                else 0
            )
            if (
                state.used + cost > state.token_budget
                or not state.fits_room(line_chars)
            ):
                budget_exceeded = True
                decision = "dropped"
                reason = "budget_exceeded"
                state.n_dropped_by_budget += 1
            else:
                state.out.append(b)
                state.used += cost
                state.used_chars += line_chars
                state.seen_hashes.add(b.content_hash)
                state.hash_to_packed_id[b.content_hash] = b.id
                decision = "packed"
                reason = None
        state.log_candidates.append(
            {
                "belief_id": b.id,
                "rank": len(state.log_candidates) + 1,
                "scores": {
                    "bm25": bm25_raw,
                    "posterior_mean": posterior_mean(b.alpha, b.beta),
                    "reranker": None,
                    "final": composite,
                },
                "lock_level": _belief_lock_level_for_log(b),
                "decision": decision,
                "reason": reason,
            }
        )


def _maybe_append_rebuild_log(
    state: _RebuildPackState,
    recent_turns: list[RecentTurn],
    *,
    rebuild_log_enabled: bool,
    rebuild_log_path: Path | None,
    session_id_for_log: str | None,
    query: str,
    has_working_state: bool,
) -> None:
    if not (
        rebuild_log_enabled
        and not _rebuild_log_disabled_via_env()
        and rebuild_log_path is not None
        and (state.log_candidates or has_working_state)
    ):
        return
    n_packed = sum(
        1 for c in state.log_candidates if c["decision"] == "packed"
    )
    total_chars_packed = sum(len(b.content) for b in state.out)
    pack_summary: dict[str, int] = {
        "n_candidates": len(state.log_candidates),
        "n_packed": n_packed,
        "n_dropped_by_floor": state.n_dropped_by_floor,
        "n_dropped_by_dedup": state.n_dropped_by_dedup,
        "n_dropped_by_budget": state.n_dropped_by_budget,
        "total_chars_packed": total_chars_packed,
    }
    record = _build_rebuild_log_record(
        recent_turns=recent_turns,
        session_id=session_id_for_log,
        candidates=state.log_candidates,
        pack_summary=pack_summary,
        # The post-transform string handed to retrieve() above, not a
        # re-derivation (#1405).
        scored_query=query,
        working_state_built=has_working_state,
    )
    _append_rebuild_log_record(rebuild_log_path, record)


def rebuild_v14(  # noqa: PLR0913 -- public rebuilder API; callers pass keyword arguments
    recent_turns: list[RecentTurn],
    store: MemoryStore,
    *,
    token_budget: int = DEFAULT_REBUILDER_TOKEN_BUDGET,
    rebuild_log_path: Path | None = None,
    rebuild_log_enabled: bool = DEFAULT_REBUILD_LOG_ENABLED,
    session_id_for_log: str | None = None,
    floor_session: float = 0.0,
    floor_l1: float = 0.0,
    query_strategy: str = DEFAULT_QUERY_STRATEGY,
    working_state: "WorkingState | None" = None,
    use_type_aware_compression: bool | None = None,
    user_locks: Sequence[Belief] | None = None,
    rendered_line_budget: bool = False,
    bound_locks: bool = False,
    exclude_lock_ids: Collection[str] = (),
    room_chars: int | None = None,
) -> str:
    """v1.4 rebuild: L0 + session-scoped + L2.5/L1 via `retrieve()`.

    Replaces the v1.2.0a0 per-token union with one `retrieve()` call
    that handles L0 locked beliefs, L2.5 entity-index, and L1 BM25
    in one pass (and inherits posterior-weighted ranking when #146
    lands). Session-scoping injects beliefs whose `session_id`
    matches the latest turn's session above the L2.5/L1 tail.

    Pack order:
      1. L0 locked (full, never trimmed).
      2. Session-scoped beliefs whose `session_id` matches the
         latest recent_turn's `session_id` (if any).
      3. L2.5 + L1 hits from `retrieve()`, in retrieve()'s native
         order, deduplicated against L0 + session-scoped.

    Pure function. Deterministic given the same inputs and store
    contents -- the regression test for issue #139 relies on this.
    Empty recent_turns: returns L0 only, block is still well-formed.

    v1.7 (#289 / #364): per-lane relevance floor. L0 locked always
    packs (no floor). Session-scoped (L2) packs above `floor_session`.
    L1 / L2.5 packs above `floor_l1`. When all hits are floored out
    AND no locks exist the function returns the empty string —
    `rebuild_v14`'s "I don't know — say nothing" path. See
    `docs/design/historical/relevance_floor.md` for the composite-score formula and
    the rationale for the split.

    The function-signature defaults are `floor_session=0.0,
    floor_l1=0.0` — backwards-compatible no-floor behavior for
    direct callers. The production hook path threads the
    placeholder values (`DEFAULT_FLOOR_SESSION`,
    `DEFAULT_FLOOR_L1`) from `RebuilderConfig`, so operators get
    the floor end-to-end while existing tests and ad-hoc callers
    are unaffected.

    v1.7 (#291 PR-2): `query_strategy` selects the query rewriter.
    Default `legacy-bm25` — byte-identical to the v1.4 path, the raw
    query passed through. `stack-r1-r3` runs the R1 entity-expansion
    + R3 per-store IDF-clip stack from `aelfrice.query_understanding`;
    it was the default from v3.0 (#718) and was reverted in #1501.
    See `query_understanding.strategy.DEFAULT_STRATEGY` for why.

    `user_locks` (#1681) is the same parameter `retrieve()` takes: `None`
    reads the user lock store; `()` keeps L0 to the repository's locks,
    which a measurement over a fixed corpus passes.
    """
    # #798: resolve compression flag once, thread through pack accounting
    # so rebuild_v14's trim matches retrieve()'s trim under the same flag.
    compress_on: bool = resolve_use_type_aware_compression(
        use_type_aware_compression,
    )

    # #1681: the L0 set includes user-scope locks. Read them once and hand
    # the same list to `retrieve()`, so both see one set.
    if user_locks is None:
        user_locks = read_user_locks(store.db_path)
    all_locked: list[Belief] = merge_lock_sets(
        store.list_locked_beliefs(), user_locks,
    )
    locked_ids: set[str] = {b.id for b in all_locked}

    sid = _latest_session_id(recent_turns)

    raw_query = _query_for_recent_turns(recent_turns)
    query = transform_query(raw_query, store, query_strategy)
    locked: list[Belief] = filter_active_locks(
        all_locked,
        query=raw_query,
        trigger_prompt=raw_query,
        action_payload=None,
    )

    excluded_locks = frozenset(exclude_lock_ids)
    candidate_locks: list[Belief] = (
        [b for b in locked if b.id not in excluded_locks]
        if excluded_locks
        else locked
    )

    session_hits: list[Belief] = _session_scoped_hits(
        store, sid, exclude_ids=locked_ids,
    )
    session_ids: set[str] = {b.id for b in session_hits}

    # retrieve() returns L0 + L2.5 + L1 in that order. We already
    # have L0 from list_locked_beliefs(); we'll rebuild the
    # composite ourselves so we can interleave session-scoped
    # beliefs in the right slot.
    def _belief_cost(b: Belief) -> int:
        if b.id in excluded_locks:
            return 0
        return _rendered_belief_tokens(b, session_scoped=(b.id in session_ids))

    belief_cost_fn: Callable[[Belief], int] | None = (
        _belief_cost if rendered_line_budget else None
    )
    retrieved: list[Belief] = retrieve(
        store,
        query,
        token_budget=token_budget,
        use_type_aware_compression=compress_on,
        # #1016-B: this injection path renders reference locks as a bounded
        # topic, so budget them at manifest size too (byte-identical until
        # a lock is demoted to reference).
        manifest_reference_locks=True,
        user_locks=user_locks,
        trigger_prompt=raw_query,
        belief_cost_fn=belief_cost_fn,
    )
    # Drop L0 from retrieved (we'll prepend our own copy).
    non_locked_hits: list[Belief] = [
        b for b in retrieved if b.id not in locked_ids
    ]

    # v1.7 (#289 / #364): per-lane composite-score floor. Pull bm25_raw
    # for every candidate via FTS5, including a full-OR fallback for
    # candidates missed by the rarest-3 trim or FLOOR_SCORED_QUERY_LIMIT
    # (#1890). Off-FTS5 candidates (entity-only, BFS, session-only) still
    # score with bm25_normalized=1.0 so the floor decision rests on
    # posterior_mean alone for them.
    bm25_lookup: dict[str, float] = _bm25_lookup_for_query(
        store,
        query,
        candidate_ids=[b.id for b in (*session_hits, *non_locked_hits)],
    )

    # Pack, accounting tokens. When `bound_locks` is enabled (#2024), locks
    # keep render order up to `token_budget` and omitted ids are named in an
    # overflow pointer line; otherwise L0 always survives.
    # When `room_chars` is provided (#1981), keep `token_budget` as the first
    # constraint and also enforce the hard rendered-character room (room minus
    # everything `_format_block` renders outside `<retrieved-beliefs>`, the
    # `<retrieved-beliefs>` tags, and any lock-overflow pointer line).
    turns_for_block: list[RecentTurn] = recent_turns
    clamped_room: int | None = None
    outside_chars = 0
    if room_chars is not None:
        clamped_room = max(0, room_chars)
        turns_for_block = _fit_recent_turns_to_room(
            recent_turns,
            int(clamped_room * RECENT_TURNS_ROOM_SHARE),
        )
        outside_chars = _outside_beliefs_chars(turns_for_block, working_state)

    # Output-level content_hash dedup (#281): different belief_ids can
    # share a content_hash (re-ingest before #219, multi-source ingest,
    # or any future dedup gap). Without this, the rebuild block can
    # surface 10+ identical lines. Locked wins (it's prepended whole);
    # subsequent tiers skip any hash already packed.
    # #288 phase-1a: track per-candidate decision metadata so the
    # rebuild_log records every belief the rebuilder considered, not
    # just those it packed. Order: L0, then session-scoped, then L2.5/L1.
    state = _RebuildPackState(
        token_budget=token_budget,
        compress_on=compress_on,
        rendered_line_budget=rendered_line_budget,
        clamped_room=clamped_room,
        outside_chars=outside_chars,
        out=[],
        omitted_lock_ids=[],
        seen_hashes={
            b.content_hash for b in locked if b.id in excluded_locks
        },
        hash_to_packed_id={
            b.content_hash: b.id for b in locked if b.id in excluded_locks
        },
        log_candidates=[],
    )

    _pack_candidate_locks(state, candidate_locks, bound_locks=bound_locks)
    _pack_scored_tier(
        state,
        session_hits,
        bm25_lookup,
        session_scoped=True,
        floor=floor_session,
        floor_label="below_floor_session",
    )
    _pack_scored_tier(
        state,
        non_locked_hits,
        bm25_lookup,
        session_scoped=False,
        floor=floor_l1,
        floor_label="below_floor_l1",
        skip_ids=session_ids,
    )

    has_working_state = working_state is not None and not working_state.is_empty()
    _maybe_append_rebuild_log(
        state,
        recent_turns,
        rebuild_log_enabled=rebuild_log_enabled,
        rebuild_log_path=rebuild_log_path,
        session_id_for_log=session_id_for_log,
        query=query,
        has_working_state=has_working_state,
    )

    # v1.7 (#289 / #364) silent path: when no candidate cleared any
    # lane (no L0 locks, no above-floor session/L1), return "" so
    # downstream callers do not inject an empty memory block. The
    # PreCompact hook's `if body:` guard already drops the envelope
    # on falsy output (hook.py L966), so empty input -> no
    # additionalContext written.
    #
    # v1.5 (#587): the working-state sub-block is its own load-bearing
    # signal (state-of-work, not retrieval). When there are no belief
    # hits but working-state has content, still emit — the rebuild
    # block becomes "no beliefs to surface, here's where you were."
    if (
        not state.out
        and not state.omitted_lock_ids
        and not (excluded_locks and recent_turns)
        and not has_working_state
    ):
        return ""

    return _format_block(
        turns_for_block,
        state.out,
        session_ids,
        token_budget=token_budget,
        working_state=working_state,
        omitted_lock_ids=state.omitted_lock_ids,
    )


# --- Hook envelope helpers ------------------------------------------------


def emit_pre_compact_envelope(block: str) -> str:
    """Wrap a rebuild block in the JSON envelope the pre-#1031
    PreCompact contract used.

    Retained for the legacy `main()` entry point and tests only: the
    harness rejects `additionalContext` emitted from a PreCompact
    hook, so this envelope is not part of the live
    SessionStart(source == "compact") injection path, which writes
    the raw block to stdout instead. Identical wire shape to the
    v1.2.x search-tool hook (`hook_search_tool.py`).
    """
    payload: dict[str, object] = {
        "hookSpecificOutput": {
            "hookEventName": HOOK_EVENT_NAME,
            "additionalContext": block,
        }
    }
    return json.dumps(payload)


# --- Config resolution ----------------------------------------------------




# --- Internal: legacy retrieval path (v1.2.0a0) ---------------------------


def _retrieve_for_rebuild(
    store: MemoryStore,
    recent_turns: list[RecentTurn],
    *,
    token_budget: int,
) -> list[Belief]:
    """Per-token union retrieval over recent-turn text.

    Legacy v1.2.0a0 path, reachable only via `rebuild()` (now
    unit-test-only); the `aelf rebuild` CLI moved to the
    `retrieve()`-based `rebuild_v14()` path.

    L0 locked beliefs always come first and are never trimmed.
    """
    all_locked: list[Belief] = store.list_locked_beliefs()
    locked_ids: set[str] = {b.id for b in all_locked}
    raw_query = _query_for_recent_turns(recent_turns)
    locked: list[Belief] = filter_active_locks(
        all_locked,
        query=raw_query,
        trigger_prompt=raw_query,
        action_payload=None,
    )

    tokens = _query_tokens(recent_turns)
    l1: list[Belief] = []
    seen_ids: set[str] = set(locked_ids)
    for tok in tokens:
        for b in store.search_beliefs(tok, limit=DEFAULT_PER_TOKEN_LIMIT):
            if b.id in seen_ids:
                continue
            seen_ids.add(b.id)
            l1.append(b)

    used: int = sum(_estimate_belief_tokens(b) for b in locked)
    out: list[Belief] = list(locked)
    for b in l1:
        cost: int = _estimate_belief_tokens(b)
        if used + cost > token_budget:
            break
        out.append(b)
        used += cost
    return out




# --- Internal: v1.4 query construction -----------------------------------




def _latest_session_id(recent_turns: list[RecentTurn]) -> str | None:
    """Return the most recent turn's `session_id`, or None.

    Walks from the tail because (a) the latest session is the live
    one and (b) earlier turns in a long-running window may carry
    stale session ids if the harness ever rotates a session in the
    middle of a transcript.
    """
    for t in reversed(recent_turns):
        if t.session_id and t.session_id.strip():
            return t.session_id
    return None


def _session_scoped_hits(
    store: MemoryStore,
    session_id: str | None,
    *,
    exclude_ids: set[str],
) -> list[Belief]:
    """Return beliefs tagged with `session_id`, dedup against L0.

    Uses the public `MemoryStore` connection directly because there
    is no v1.x public accessor for "list beliefs by session_id."
    Read-only; returns at most a generous bound (1000) so a runaway
    session doesn't blow the rebuild block's budget on session
    membership alone -- the budget cap in the caller still trims.

    Empty `session_id` -> []. No matching rows -> [].
    """
    if not session_id or not session_id.strip():
        return []
    cur = store._conn.execute(  # pyright: ignore[reportPrivateUsage]
        """
        SELECT * FROM beliefs
        WHERE session_id = ?
        ORDER BY created_at DESC, id ASC
        LIMIT 1000
        """,
        (session_id,),
    )
    out: list[Belief] = []
    # Reuse the store's row-to-belief converter so the dataclass
    # shape stays in sync with whatever schema migrations land.
    from aelfrice.store import _row_to_belief  # noqa: PLC0415  # pyright: ignore[reportPrivateUsage]
    for row in cur.fetchall():
        b = _row_to_belief(row)  # pyright: ignore[reportPrivateUsage]
        if b.id in exclude_ids:
            continue
        out.append(b)
    return out


# --- Rebuild diagnostic log (#288 phase-1a) -------------------------------




def floor_composite_score(
    bm25_raw: float | None, alpha: float, beta: float,
) -> float:
    """Composite floor score: `bm25_normalized * (0.5 + 0.5 * posterior_mean)`.

    `bm25_raw` is SQLite's signed FTS5 score (smaller = better, ≤ 0
    in normal cases). It is converted to `bm25_normalized` ∈ [0, 1]
    via `min(-bm25_raw, 1.0) / 1.0` style clamping. `None` means the
    candidate is not in the FTS5 hit set (e.g. L2.5 entity-only or
    L3 BFS expansion); the floor gives such candidates the
    benefit-of-doubt `bm25_normalized = 1.0` so the decision rests
    on `posterior_mean`. Locked beliefs bypass the floor entirely;
    callers should not call this for them.

    Composite formula and clamp behavior pinned by
    `docs/design/historical/relevance_floor.md` §1. Coefficient 0.5/0.5 is the
    placeholder split; tuning lands post-#288.
    """
    if bm25_raw is None:
        bm25_normalized = 1.0
    else:
        # SQLite FTS5 returns a non-positive score; flip sign and
        # clamp to [0, 1] against a unit baseline. Above-baseline
        # raw scores saturate at 1.0 — the floor is about whether
        # there is a signal at all, not how strong it is.
        signed = -float(bm25_raw)
        if signed <= 0.0:
            bm25_normalized = 0.0
        elif signed >= 1.0:
            bm25_normalized = 1.0
        else:
            bm25_normalized = signed
    pm = posterior_mean(alpha, beta)
    return bm25_normalized * (0.5 + 0.5 * pm)


def _bm25_lookup_for_query(
    store: MemoryStore,
    query: str,
    *,
    candidate_ids: Sequence[str] | None = None,
) -> dict[str, float]:
    """Return `{belief_id: bm25_raw}` for the query.

    Used to score floor candidates against the same BM25 raw values
    SQLite would return inside `retrieve()`. For candidates missed by
    the rarest-3 FTS5 lookup or `FLOOR_SCORED_QUERY_LIMIT`, runs a
    full-OR FTS5 rescore restricted to those candidate ids (#1890).
    Off-FTS5 candidates (entity index, BFS expansion, session-scoped)
    remain absent from the dict — callers treat absence as "no FTS5
    signal" and pass `None` to `floor_composite_score`.

    Empty / whitespace-only query: returns `{}`.
    """
    if not query or not query.strip():
        return {}
    try:
        scored = store.search_beliefs_scored(
            query, limit=FLOOR_SCORED_QUERY_LIMIT,
        )
    except Exception:  # pyright: ignore[reportBroadException]
        # Floor must never block rebuild on a transient store error.
        return {}
    lookup = {b.id: bm25_raw for b, bm25_raw in scored}
    if candidate_ids:
        missing = [bid for bid in candidate_ids if bid not in lookup]
        if missing:
            unique_tokens = list(dict.fromkeys(t for t in query.split() if t))
            if len(unique_tokens) > 3 or len(scored) >= FLOOR_SCORED_QUERY_LIMIT:
                try:
                    lookup.update(
                        store.score_beliefs_fts5_for_ids(query, missing),
                    )
                except Exception:  # pyright: ignore[reportBroadException]
                    # Floor must never block rebuild on a transient store error.
                    return lookup
    return lookup




# --- Format helpers --------------------------------------------------------


def _format_belief_line(b: Belief, *, session_scoped: bool) -> str:
    """Render one `<belief>` element line for `_format_block` (#2024)."""
    is_ref = is_reference_lock(b)
    content = (
        _lock_topic(b.content) if is_ref else _normalize_turn_text(b.content)
    )
    attrs: list[str] = [f'id="{_xml_attr_value(b.id)}"']
    is_locked = b.lock_level == LOCK_USER
    attrs.append(f'locked="{"true" if is_locked else "false"}"')
    # #1681: the same provenance marker the hook renders.
    if is_user_scope_lock(b):
        attrs.append('scope="user"')
    if not is_locked and session_scoped:
        attrs.append('session_scoped="true"')
    if is_ref:
        attrs.append('tier="reference"')
    return f'    <belief {" ".join(attrs)}>{_xml_escape(content)}</belief>'


def _rendered_belief_tokens(b: Belief, *, session_scoped: bool = False) -> int:
    """Token cost of one rendered `<belief>` line, newline included (#2024)."""
    line = _format_belief_line(b, session_scoped=session_scoped)
    return int((len(line) + 1 + _CHARS_PER_TOKEN - 1) // _CHARS_PER_TOKEN)


def _estimate_belief_tokens(
    b: Belief,
    *,
    compress_on: bool = False,
    rendered_line: bool = False,
    session_scoped: bool = False,
) -> int:
    # Verbatim cost by default; compressed render cost when compress_on=True.
    # Mirrors retrieval._cost so rebuild_v14's pack accounting matches
    # retrieve()'s pack accounting under the same flag — closes #798.
    # Locks always render verbatim (compress_for_retrieval honors locked=True).
    # When `rendered_line=True` (#2024), charge the full `<belief>` line
    # including element attributes, capped content, and trailing newline.
    if rendered_line:
        return _rendered_belief_tokens(b, session_scoped=session_scoped)
    if not b.content:
        return 0
    # #1016-B: a reference-tier lock renders as its bounded topic (see
    # _format_block), so cost it at topic size — not full content — or it
    # would over-budget the pack and crowd out later hits.
    if is_reference_lock(b):
        return int(
            (len(_lock_topic(b.content)) + _CHARS_PER_TOKEN - 1)
            // _CHARS_PER_TOKEN
        )
    if compress_on:
        cb = compress_for_retrieval(b, locked=(b.lock_level == LOCK_USER))
        return cb.rendered_tokens
    return int((len(b.content) + _CHARS_PER_TOKEN - 1) // _CHARS_PER_TOKEN)


def _format_turn_line(t: RecentTurn) -> str:
    """Render one `<turn>` element line for `_format_block` (#1981)."""
    text = _normalize_turn_text(t.text)
    role = _xml_attr_value(t.role)
    return f'    <turn role="{role}">{_xml_escape(text)}</turn>'


def _fit_recent_turns_to_room(
    recent_turns: list[RecentTurn],
    max_turn_chars: int,
) -> list[RecentTurn]:
    """Keep newest `<turn>` suffix fitting in `max_turn_chars`, dropping oldest first (#1981)."""
    if not recent_turns or max_turn_chars <= 0:
        return []
    wrapper_chars = len("  <recent-turns>") + 1 + len("  </recent-turns>") + 1
    if wrapper_chars >= max_turn_chars:
        return []
    used = wrapper_chars
    kept_reversed: list[RecentTurn] = []
    for t in reversed(recent_turns):
        cost = len(_format_turn_line(t)) + 1
        if used + cost > max_turn_chars:
            break
        used += cost
        kept_reversed.append(t)
    kept_reversed.reverse()
    return kept_reversed


def _outside_beliefs_chars(
    turns_for_block: list[RecentTurn],
    working_state: "WorkingState | None",
) -> int:
    """Exact rendered character length outside `<retrieved-beliefs>` (#1981)."""
    chars = len(OPEN_TAG) + 1
    if turns_for_block:
        chars += len("  <recent-turns>") + 1
        for t in turns_for_block:
            chars += len(_format_turn_line(t)) + 1
        chars += len("  </recent-turns>") + 1
    if working_state is not None and not working_state.is_empty():
        chars += sum(len(line) + 1 for line in _format_working_state(working_state))
    chars += len("  <continue/>") + 1
    chars += len(CLOSE_TAG) + 1
    return chars


def _projected_block_chars(
    outside_chars: int,
    belief_chars: int,
    token_budget: int,
    omitted_lock_ids: Sequence[str] = (),
) -> int:
    """Exact projected length of `_format_block` with `belief_chars` and optional overflow (#1981)."""
    if belief_chars == 0 and not omitted_lock_ids:
        return outside_chars
    open_rb = (
        len('  <retrieved-beliefs budget_used="')
        + len(str(belief_chars))
        + 1
        + len(str(token_budget * 4))
        + len('">')
        + 1
    )
    close_rb = len("  </retrieved-beliefs>") + 1
    overflow_chars = (
        len(f"    {lock_overflow_line(list(omitted_lock_ids)).strip()}") + 1
        if omitted_lock_ids
        else 0
    )
    return outside_chars + open_rb + belief_chars + overflow_chars + close_rb


def _format_block(
    recent_turns: list[RecentTurn],
    hits: list[Belief],
    session_ids: set[str],
    *,
    token_budget: int,
    working_state: "WorkingState | None" = None,
    omitted_lock_ids: Sequence[str] = (),
) -> str:
    lines: list[str] = [OPEN_TAG]
    if recent_turns:
        lines.append("  <recent-turns>")
        for t in recent_turns:
            lines.append(_format_turn_line(t))
        lines.append("  </recent-turns>")
    if working_state is not None and not working_state.is_empty():
        lines.extend(_format_working_state(working_state))
    if hits or omitted_lock_ids:
        # #1016-B: a reference-tier lock renders its bounded topic, not
        # full content (full text on demand via `aelf locked`), so it
        # cannot bloat the rebuild block. Frozen/other beliefs unchanged.
        belief_lines: list[str] = [
            _format_belief_line(b, session_scoped=(b.id in session_ids))
            for b in hits
        ]
        # #1526: the numerator is what this section actually emits — the
        # rendered lines, each with the newline the join puts after it —
        # not the belief text inside them. It used to report the text
        # alone, which is not a number any reader of the block can check
        # against the block, and which understated the section by the
        # `<belief>` elements around it.
        #
        # The numerator can now exceed the denominator, and that is the
        # defect being surfaced rather than a bug in the report:
        # `_estimate_belief_tokens` still packs against content length, so
        # the pack genuinely overruns.
        #
        # It is left uncorrected, and the reason given in #1526 round 1 --
        # "correcting it would move this block's emitted bytes" -- is not
        # the reason. What this block emits is mostly unmoved by #1526:
        # `rebuild_v14` gets its non-locked candidates from `retrieve()`,
        # whose budget loop #1526 changed, so the hits reaching this
        # formatter can be a different set -- but on 300-belief synthetic
        # stores, re-derivable with `benchmarks/injection_budget_bytes.py`,
        # they are the same set at two of the three measured lengths:
        # 9,011 -> 9,011 bytes at 92 content characters, 12,178 -> 12,178
        # at 150, and 19,293 -> 16,421 only at 300. Byte-neutrality here is
        # a property of where the rebuilder's own budget lands, not a thing
        # this change preserved or spent.
        # <!-- derived: benchmarks/injection_budget_bytes.py#rebuild_bytes_before_92 = 9011 -->
        # <!-- derived: benchmarks/injection_budget_bytes.py#rebuild_bytes_after_92 = 9011 -->
        # <!-- derived: benchmarks/injection_budget_bytes.py#rebuild_bytes_before_150 = 12178 -->
        # <!-- derived: benchmarks/injection_budget_bytes.py#rebuild_bytes_after_150 = 12178 -->
        # <!-- derived: benchmarks/injection_budget_bytes.py#rebuild_bytes_before_300 = 19293 -->
        # <!-- derived: benchmarks/injection_budget_bytes.py#rebuild_bytes_after_300 = 16421 -->
        #
        # The reason it is left alone is the one #1526 gives for
        # `[retrieval] token_budget`, and here it actually bites:
        # `DEFAULT_REBUILDER_TOKEN_BUDGET` **is** reachable from
        # `.aelfrice.toml` as `[rebuilder] token_budget`
        # (`rebuild_log.RebuilderConfig`), unlike the retrieval key, which
        # the hook shadows with an explicit kwarg. Re-denominating the cost
        # function this budget is spent in would silently reinterpret every
        # value a user has already written against the old
        # content-character currency, cutting their rebuild block without a
        # word. Correcting it means a migration or a currency marker on the
        # key, not a constant edit, and that is a separate decision.
        used_chars = sum(len(line) + 1 for line in belief_lines)
        lines.append(
            f'  <retrieved-beliefs budget_used="{used_chars}/{token_budget * 4}">'
        )
        lines.extend(belief_lines)
        if omitted_lock_ids:
            overflow = lock_overflow_line(list(omitted_lock_ids)).strip()
            lines.append(f"    {overflow}")
        lines.append("  </retrieved-beliefs>")
    lines.append("  <continue/>")
    lines.append(CLOSE_TAG)
    lines.append("")
    return "\n".join(lines)


def _format_working_state(ws: "WorkingState") -> list[str]:
    """Render a WorkingState into the rebuild-block sub-block (#587).

    Empty fields are individually omitted so the sub-block stays terse.
    Caller (`_format_block`) gates on `ws.is_empty()` for the all-empty
    case.
    """
    out: list[str] = ["  <working-state>"]
    if ws.branch:
        out.append(f"    <branch>{_xml_escape(ws.branch)}</branch>")
    if ws.status_porcelain:
        out.append("    <git-status>")
        for line in ws.status_porcelain:
            out.append(f"      <line>{_xml_escape(line)}</line>")
        out.append("    </git-status>")
    if ws.recent_log:
        out.append("    <recent-commits>")
        for line in ws.recent_log:
            out.append(f"      <commit>{_xml_escape(line)}</commit>")
        out.append("    </recent-commits>")
    if ws.recent_user_prompts:
        out.append("    <recent-user-prompts>")
        for prompt in ws.recent_user_prompts:
            text = _normalize_turn_text(prompt)
            out.append(f"      <prompt>{_xml_escape(text)}</prompt>")
        out.append("    </recent-user-prompts>")
    if ws.session_commits:
        out.append("    <session-commits>")
        for line in ws.session_commits:
            out.append(f"      <commit>{_xml_escape(line)}</commit>")
        out.append("    </session-commits>")
    out.append("  </working-state>")
    return out


def _normalize_turn_text(text: str) -> str:
    """Collapse whitespace and truncate to MAX_TURN_TEXT_CHARS."""
    collapsed = " ".join(text.split())
    if len(collapsed) > MAX_TURN_TEXT_CHARS:
        return collapsed[:MAX_TURN_TEXT_CHARS] + "..."
    return collapsed


def _xml_escape(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _xml_attr_value(s: str) -> str:
    return _xml_escape(s).replace('"', "&quot;")


# --- Transcript adapters --------------------------------------------------


def read_recent_turns_aelfrice(
    path: Path, n: int, *, session_id: str | None = None,
) -> list[RecentTurn]:
    """Read tail of an aelfrice turns.jsonl into RecentTurn records.

    Schema per docs/design/transcript_ingest.md: each line is a JSON object
    with at least {"role": str, "text": str}. The optional
    `session_id` and `ts` fields are plumbed through to
    `RecentTurn.session_id` and `RecentTurn.ts` so v1.4's session-
    scoped retrieval and v1.5's working-state projector (#587) have
    per-turn signals. Other fields (turn_id, context) are ignored.

    #1744: every session and linked worktree of a repository appends to
    one log. With `session_id`, only that session's lines are kept,
    before the tail is taken; a line with no `session_id` can't be
    attributed and is dropped. Without it, every line is read.

    Robust: malformed lines are skipped, missing files return empty.
    """
    turns = _parse_aelfrice_turns(path)
    if session_id is not None:
        turns = [t for t in turns if t.session_id == session_id]
    return turns[-n:] if n > 0 else []


def read_recent_turns_latest_session(path: Path, n: int) -> list[RecentTurn]:
    """The tail of the log's most recent session (#1744).

    For a reader with no hook payload, such as `aelf rebuild`: keeps the
    session of the last line that carries a `session_id`. A log with no
    attributed line, written before the logger recorded sessions, is
    read whole.
    """
    turns = _parse_aelfrice_turns(path)
    latest = _latest_session_id(turns)
    if latest is not None:
        turns = [t for t in turns if t.session_id == latest]
    return turns[-n:] if n > 0 else []


def payload_session_id(payload: dict[str, object]) -> str | None:
    """The hook payload's `session_id`, or None when absent or blank.

    With None, the hook readers skip the shared turn log, since none of
    its lines can be attributed to this session, and read the payload's
    `transcript_path` instead (#1744).
    """
    sid = payload.get("session_id") or payload.get("conversationId")
    return sid if isinstance(sid, str) and sid.strip() else None


def _parse_aelfrice_turns(path: Path) -> list[RecentTurn]:
    """Every well-formed user or assistant line of an aelfrice turn log."""
    if not path.exists():
        return []
    out: list[RecentTurn] = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(r, dict):
            continue
        rd = cast(dict[str, object], r)
        role = rd.get("role")
        body = rd.get("text")
        if not isinstance(role, str) or role not in ("user", "assistant"):
            continue
        if not isinstance(body, str) or not body.strip():
            continue
        sid_obj = rd.get("session_id")
        sid = sid_obj if isinstance(sid_obj, str) and sid_obj else None
        ts_obj = rd.get("ts")
        ts = ts_obj if isinstance(ts_obj, str) and ts_obj else None
        out.append(RecentTurn(role=role, text=body, session_id=sid, ts=ts))
    return out


def read_recent_turns_claude_transcript(
    path: Path, n: int
) -> list[RecentTurn]:
    """Adapter for Claude Code's internal transcript format.

    Fallback used when the canonical aelfrice turns.jsonl does not
    exist (typical pre-transcript_ingest setup). Reads Claude Code's
    per-session JSONL at ~/.claude/projects/<hash>/<session>.jsonl.
    Schema is internal-harness JSON and subject to change between
    Claude Code releases; this adapter is best-effort and fails
    closed (returns [] on shape mismatch).

    `session_id` on the returned `RecentTurn` is set from the
    record's `sessionId` field when present (Claude Code's wire
    name); v1.4 session-scoped retrieval falls back to None when
    the record doesn't carry it.

    Records of interest:
      {"type": "user", "message": {"role": "user", "content": "..."}}
      {"type": "assistant", "message": {"role": "assistant",
        "content": [{"type": "text", "text": "..."}, ...]}}

    Tool-call records, sub-agent records, and meta records are
    skipped.
    """
    if not path.exists():
        return []
    out: list[RecentTurn] = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(r, dict):
            continue
        rd = cast(dict[str, object], r)
        record_type = rd.get("type")
        if record_type not in ("user", "assistant"):
            continue
        msg = rd.get("message")
        if not isinstance(msg, dict):
            continue
        msg_typed = cast(dict[str, object], msg)
        role = msg_typed.get("role")
        if not isinstance(role, str) or role not in ("user", "assistant"):
            continue
        content = msg_typed.get("content")
        body = _extract_text_from_claude_content(content)
        if not body:
            continue
        sid_obj = rd.get("sessionId")
        sid = sid_obj if isinstance(sid_obj, str) and sid_obj else None
        out.append(RecentTurn(role=role, text=body, session_id=sid))
    return out[-n:] if n > 0 else []


def _extract_text_from_claude_content(content: object) -> str:
    """Pull the human-readable text out of a Claude message content field.

    Claude's content is either a bare string (user prompts) or a list
    of content blocks (assistant turns and structured user messages).
    We concatenate every "text"-typed block; non-text blocks (tool
    use, tool result, images) are ignored.
    """
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in cast(list[object], content):
        if not isinstance(block, dict):
            continue
        bd = cast(dict[str, object], block)
        if bd.get("type") != "text":
            continue
        t = bd.get("text")
        if isinstance(t, str) and t.strip():
            parts.append(t.strip())
    return "\n".join(parts).strip()


def find_aelfrice_log() -> Path:
    """Path of aelfrice's turn log, where the transcript logger writes it.

    Returns the path even if the file does not exist -- callers use
    Path.exists() to decide.

    #1706: this reuses the writer's resolver (`transcript_logger.turns_path`):
    `$AELFRICE_TRANSCRIPTS_DIR`, else the git common dir of the process cwd,
    else `~/.aelfrice/transcripts/`. It used to walk up from the payload cwd
    to the first `.git` entry. In a linked worktree `.git` is a file, so the
    walk built a path under it that could never exist, and the rebuilder
    never read the turn log from a worktree. It now resolves from the process
    cwd like every other in-turn consumer (#1630).
    """
    from aelfrice.transcript_logger import turns_path  # noqa: PLC0415

    return turns_path()


# --- v1.4 hook entry point -----------------------------------------------


def main(
    *,
    stdin: IO[str] | None = None,
    stdout: IO[str] | None = None,
    stderr: IO[str] | None = None,
) -> int:
    """Legacy v1.4 PreCompact entry point -- NOT the live hook.

    Retained for tests/benchmarks parity only. Since #1031 the harness
    rejects `additionalContext` emitted from a PreCompact hook, so
    production wiring runs `aelfrice.hook.pre_compact()` (emits
    nothing) and `aelfrice.hook.session_start()` (`source ==
    "compact"`) instead. This function still reads the harness's
    PreCompact JSON payload from stdin, locates a transcript log
    (canonical aelfrice turns.jsonl preferred, harness-internal
    transcript as fallback), runs the v1.4 rebuild against it, wraps
    the block in the (harness-rejected) `additionalContext` envelope,
    and writes the JSON to stdout, matching the pre-#1031 contract.

    Hook contract: never block, never raise, never propagate. Every
    failure mode (empty payload, malformed JSON, missing transcript,
    missing store, internal exception) returns exit 0 with no
    `additionalContext` written. Internal exceptions write a stack
    trace to stderr (the bash hook wrapper appends stderr to
    `~/.aelfrice/logs/hook-failures.log`).
    """
    from aelfrice.db_paths import db_path

    sin = stdin if stdin is not None else sys.stdin
    sout = stdout if stdout is not None else sys.stdout
    serr = stderr if stderr is not None else sys.stderr
    try:
        raw = read_payload_text(sin, serr) or ""
        payload = _parse_payload(raw)
        if payload is None:
            return 0

        cwd_obj = payload.get("cwd")
        cwd_str = cwd_obj if isinstance(cwd_obj, str) and cwd_obj else None
        cwd = Path(cwd_str) if cwd_str else Path.cwd()

        config = load_rebuilder_config(cwd)

        # v1.4 trigger-mode gating (issue #141). Manual + dynamic
        # short-circuit before any retrieval or transcript work.
        # See `aelfrice.hook.pre_compact` for the same gate; both
        # entry points must agree.
        if config.trigger_mode == TRIGGER_MODE_MANUAL:
            return 0
        if config.trigger_mode == TRIGGER_MODE_DYNAMIC:
            print(
                "aelfrice rebuilder: trigger_mode='dynamic' is parked "
                "at v1.4, ships v1.5; falling back to no-op. See "
                "docs/design/context_rebuilder.md § Dynamic mode (parked v1.5).",
                file=serr,
            )
            return 0

        recent = _read_recent_for_pre_compact(payload, config.turn_window_n)
        if not recent:
            # Empty transcript: emit nothing per the issue's edge-
            # case acceptance criterion.
            _maybe_emit_locked_only(sout, cwd, config.token_budget)
            return 0

        p = db_path()
        if str(p) != ":memory:" and not p.exists():
            # Missing store: emit nothing (issue acceptance criterion).
            return 0

        store = MemoryStore(str(p))
        # #288 phase-1a: route the rebuild_log alongside the brain-
        # graph DB. Disabled when the store is in-memory (no on-disk
        # location to write to) or when the operator opted out.
        sid_for_log = _latest_session_id(recent)
        log_path: Path | None = None
        if str(p) != ":memory:" and sid_for_log:
            log_path = (
                _rebuild_log_dir_for_db(p) / f"{sid_for_log}.jsonl"
            )
        # v1.5 (#587): post-compact hot-start. Project working-state from
        # cwd + recent turns; rebuild_v14 surfaces it under a
        # <working-state> sub-block alongside the retrieved beliefs.
        # Best-effort: any projector failure returns an empty
        # WorkingState that the formatter omits.
        # Lazy import to break the working_state ↔ context_rebuilder
        # cyclic-import that CodeQL `py/unsafe-cyclic-import` flagged.
        from aelfrice.working_state import WorkingState, project_working_state

        try:
            working_state = project_working_state(cwd, recent)
        except Exception:  # noqa: BLE001 -- hook contract: never raise
            working_state = WorkingState()
        try:
            block = rebuild_v14(
                recent,
                store,
                token_budget=config.token_budget,
                rebuild_log_path=log_path,
                rebuild_log_enabled=config.rebuild_log_enabled,
                session_id_for_log=sid_for_log,
                working_state=working_state,
            )
        finally:
            store.close()
        sout.write(emit_pre_compact_envelope(block))
    except Exception:  # non-blocking: surface but do not fail
        import traceback  # noqa: PLC0415
        traceback.print_exc(file=serr)
    return 0


def _parse_payload(raw: str) -> dict[str, object] | None:
    if not raw.strip():
        return None
    try:
        payload = json.loads(raw)  # pyright: ignore[reportAny]
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    return cast(dict[str, object], payload)


def _read_recent_for_pre_compact(
    payload: dict[str, object], n_recent_turns: int
) -> list[RecentTurn]:
    """Locate a transcript and read its tail.

    Resolution order:
      1. aelfrice's own turn log, where the transcript logger writes it
         (`find_aelfrice_log`, #1706). Resolved from the process cwd, not
         the payload's. Every session of the repository shares it, so
         only the payload's `session_id` turns are read, and a payload
         without one skips the log (#1744).
      2. <payload.transcript_path> -- the host's own per-session
         transcript JSONL. Fallback used when the turn log is absent or
         holds no turns for this session.
      3. Empty list -- both sources missing or unreadable.
    """
    sid = payload_session_id(payload)
    try:
        log_path: Path | None = find_aelfrice_log()
    except OSError:
        log_path = None
    if sid is not None and log_path is not None and log_path.exists():
        recent = read_recent_turns_aelfrice(
            log_path, n=n_recent_turns, session_id=sid,
        )
        if recent:
            return recent
    tp_obj = payload.get("transcript_path")
    if isinstance(tp_obj, str) and tp_obj.strip():
        tp = Path(tp_obj)
        if tp.exists():
            return read_recent_turns_claude_transcript(
                tp, n=n_recent_turns,
            )
    return []


def _maybe_emit_locked_only(
    stdout: IO[str], cwd: Path, token_budget: int,
) -> None:
    """Empty-transcript edge case: emit nothing.

    Per issue #139 acceptance criterion, an empty transcript exits 0
    without `additionalContext`. The store may still hold L0 locked
    beliefs, but the SessionStart hook handles that channel; the
    rebuilder's job is to surface state from the *current* session
    tail. With no tail to point at, the right answer is silence.
    """
    _ = stdout, cwd, token_budget  # kept for future suppress-mode
