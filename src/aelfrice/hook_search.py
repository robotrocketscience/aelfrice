"""Hook-driven retrieval audit: route the UserPromptSubmit hook through
`aelfrice.retrieval.retrieve()` and record every retrieval to
`feedback_history` so the "feedback updates the math" loop closes for
beliefs surfaced during normal session activity.

This module exists because:

1. The retrieval-side of the feedback loop needs an audit row for every
   belief the hook injects. Without it, `apply_feedback`'s posterior
   moves only on explicit `aelf feedback` calls and never on the
   high-volume implicit signal of "this belief was retrieved and shown
   to the agent". The README's Bayesian-memory claim depends on this
   loop closing.

2. A retrieval is exposure, not endorsement. Since #1086 the hook
   records the exposure event to `feedback_history` (so surfacing
   frequency stays recoverable) but does NOT move the Bayesian posterior
   by default: counting every surfacing as positive evidence let whatever
   recurs float above genuine knowledge. The legacy behaviour — a small
   positive `HOOK_RETRIEVAL_VALENCE = 0.1` per retrieval — is restored by
   setting `AELFRICE_EXPOSURE_UPDATES_POSTERIOR=1` (benchmark A/B and
   rollback).

The module exposes two functions: `search_for_prompt`, the read plus an
optional record, and `record_retrieval`, the audit half on its own. Both
are best-effort on the write side: a failure to record does not prevent
the retrieved beliefs from being returned.

**Which half production actually uses, as of #1551.** Exposure is a claim
that the model saw the belief, and nothing the read can see decides that:
the #1359 off-switch may discard the block, and the block ceiling deletes
elements after the block is assembled. So `aelfrice.hook._retrieve` — the
one production caller of `search_for_prompt` — hard-codes
`record_exposure=False` and calls `record_retrieval` itself at the emit
boundary, against the set of beliefs the block actually carried. The other
production caller of `record_retrieval` is
`hook_agent_context`, on its own lane. That leaves the `if
record_exposure:` branch inside `search_for_prompt` exercised only by this
repo's tests and by out-of-tree callers; it is kept, and kept defaulting
to True, because the alternative readings are both worse — a function that
always records could not be used by the hook at all, and one that never
records is a rename of `retrieve` with two kwargs pinned. A future caller
that wants the pair back should first be able to say what makes its read
an exposure.

Non-blocking guarantee: `record_retrieval` swallows write-side failures
with a stderr trace; the caller still gets the retrieval results. The
read side (retrieve) is allowed to raise; `aelfrice.hook` catches at
the outer try/except and degrades to "no memory injected" per the
hook contract.
"""
from __future__ import annotations

import os
import sys
import traceback
from collections.abc import Iterable, Mapping
from collections.abc import Set as AbstractSet
from datetime import datetime, timezone
from typing import IO, Any, Callable, Final

from aelfrice import feature_sites
from aelfrice.feedback import apply_feedback
from aelfrice.models import Belief
from aelfrice.retrieval import DEFAULT_TOKEN_BUDGET, retrieve
from aelfrice.store import MemoryStore

HOOK_FEEDBACK_SOURCE: Final[str] = "hook"
"""`source` value written into feedback_history for every hook-driven
retrieval row. ARCHITECTURE.md commits this string publicly; downstream
analysis (e.g. `SELECT ... WHERE source = 'hook'`) depends on it."""

ENV_EXPOSURE_UPDATES_POSTERIOR: Final[str] = "AELFRICE_EXPOSURE_UPDATES_POSTERIOR"
"""Opt-in to the legacy behaviour where a hook retrieval moves the
Bayesian posterior. Default is OFF (#1086): a retrieval is exposure, not
endorsement, and counting every surfacing as positive evidence inflated
whatever recurs — measured on a real store, junk (session scaffolding,
fragments) accumulated MORE exposure than genuine knowledge and floated
above it. With the flag unset, hook retrievals are recorded to
feedback_history (so exposure frequency stays recoverable) but leave the
posterior untouched. Set to "1" to restore the pre-#1086 posterior update
(kept for benchmark A/B and rollback). Read per call so a flip is honoured
without restart."""


def _exposure_updates_posterior() -> bool:
    return os.environ.get(ENV_EXPOSURE_UPDATES_POSTERIOR, "0") == "1"


def _utc_now_iso() -> str:
    """ISO-8601 UTC timestamp suffixed Z. Matches `feedback._utc_now_iso`
    so a timestamp resolved here is byte-comparable with one resolved
    there."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


HOOK_RETRIEVAL_VALENCE: Final[float] = 0.1
"""Per-belief positive valence written for each hook-driven retrieval.

Smaller than the conventional ±1.0 because a hook retrieval is implicit
exposure, not explicit user endorsement. Tuned conservatively at v1.0.1
to keep posterior drift slow under high-volume hook activity. v1.x may
introduce source-weighted decay or per-source valence calibration; this
is the simplest defensible value."""


def search_for_prompt(  # noqa: PLR0913 -- public entry point called with keyword options by hook and tests
    store: MemoryStore,
    prompt: str,
    token_budget: int = DEFAULT_TOKEN_BUDGET,
    *,
    stderr: IO[str] | None = None,
    record_exposure: bool = True,
    belief_cost_fn: Callable[[Belief], int] | None = None,
    exclude_ids: AbstractSet[str] = frozenset(),
    gate_locks: bool = False,
    category_config: Mapping[str, object] | None = None,
) -> list[Belief]:
    """Retrieve hits for a hook prompt, optionally recording the exposure.

    Wraps `retrieve(store, prompt, token_budget=...)` and, when
    `record_exposure` is left True, calls `record_retrieval` to write one
    audit row per returned belief.

    **The production hook passes False, always.** `aelfrice.hook._retrieve`
    is the only production caller and hard-codes it (#1551), so the record
    half below runs for tests and out-of-tree callers only. A
    `source='hook'` feedback_history row is this codebase's canonical
    exposure record (`models.EXPOSURE_ONLY_FEEDBACK_SOURCES`), and its live
    consumer `store.exploration_pool` selects beliefs with no such row — so
    a row written for a belief the model never saw permanently evicts it
    from the never-shown pool. Two things upstream of the model can discard
    a retrieved belief after this function has returned: the #1359
    suppression switch throws the block away, and the block ceiling deletes
    elements at the emit boundary. Neither is visible from here, which is
    why the hook writes the rows itself against what it emitted. Retrieval
    still runs on a suppressed fire, because the correction and relevance
    lanes read its output. Declining the whole call rather than parts of it
    keeps the audit row and the `last_retrieved_at` mirror in agreement,
    which is the invariant #1373 established.

    `belief_cost_fn` (#1551) is handed to `retrieve` unchanged. The
    UserPromptSubmit hook passes `hook._ups_belief_line_cost`, because
    that lane caps a belief's content at render and would otherwise reserve
    budget against bytes it has already decided not to send. `None` — any
    other caller — leaves `retrieve`'s own costing in place.
    """
    # #1016-B: this is a hook injection path whose formatter renders
    # reference-tier locks as a one-line manifest, so budget them at
    # manifest size (frees relevance budget; byte-identical until a lock
    # is demoted to reference).
    extra_kwargs: dict[str, Any] = {}
    if gate_locks:
        extra_kwargs["gate_locks"] = True
        if category_config is not None:
            extra_kwargs["category_config"] = category_config
    hits: list[Belief] = retrieve(
        store, prompt, token_budget=token_budget,
        manifest_reference_locks=True,
        belief_cost_fn=belief_cost_fn,
        exclude_ids=exclude_ids,
        **extra_kwargs,
    )
    if record_exposure:
        record_retrieval(store, hits, stderr=stderr)
    return hits


def record_retrieval(
    store: MemoryStore,
    beliefs: Iterable[Belief],
    *,
    valence: float = HOOK_RETRIEVAL_VALENCE,
    source: str = HOOK_FEEDBACK_SOURCE,
    now: str | None = None,
    stderr: IO[str] | None = None,
) -> int:
    """Write one feedback_history row per belief; return rows written.

    **Call this with the beliefs that reached the model, not the ones a
    retrieval returned.** The two production callers both do: the
    UserPromptSubmit hook calls it at the emit boundary with the elements
    that survived the block ceiling (#1551); `hook_agent_context` calls it
    with its post-filter hits, which that lane renders in full and does not
    trim. The row is permanent evidence that a
    belief has been shown, and `store.exploration_pool` will never draw a
    belief that has one.

    For each belief, calls `apply_feedback(store, belief.id, valence,
    source)`. Since #1086 that writes an audit row only — the
    Beta-Bernoulli posterior is left untouched unless
    `AELFRICE_EXPOSURE_UPDATES_POSTERIOR=1` restores the pre-#1086
    behaviour. The default is audit-row-only.

    Best-effort: any per-belief failure is logged to `stderr` (defaults
    to `sys.stderr`) and the loop continues. Returns the number of
    successful writes — callers can use this as a smoke metric without
    needing to inspect the audit log.

    One retrieval is one event, so it gets one timestamp (#1373, #1157
    §7): `now` is resolved once here and threaded to both
    `apply_feedback` and `stamp_retrieved`. #1135 made the two writes
    one transaction; until this they were still two independent clock
    reads, so the audit row and the `last_retrieved_at` projection could
    disagree about when the retrieval happened. Callers may pass `now`
    to stamp a whole batch at a caller-chosen instant.
    """
    from aelfrice.user_locks import is_user_scope_lock  # noqa: PLC0415

    serr: IO[str] = stderr if stderr is not None else sys.stderr
    update_posterior: bool = _exposure_updates_posterior()
    if update_posterior:
        # Stage 0, F04: K01 only (`run.writes` drops it elsewhere).
        feature_sites.step_ran("F04")
    # #1681: a user-scope lock lives in the user store, not this one, so
    # it has no row here to record an exposure against.
    beliefs = [b for b in beliefs if not is_user_scope_lock(b)]
    stamped_at: str = now if now is not None else _utc_now_iso()
    written: int = 0
    stamped_ids: list[str] = []
    # #1135: one write group per retrieval instead of a commit per hit
    # (~15 commits per hook prompt pre-batching). Per-row failures are
    # still swallowed individually — the surviving rows commit together.
    # The outer try preserves the non-blocking contract when the group
    # itself cannot commit (e.g. the store handle was closed): nothing
    # persisted, so report zero rows written.
    try:
        with store.transaction():
            for b in beliefs:
                try:
                    apply_feedback(
                        store,
                        b.id,
                        valence,
                        source,
                        now=stamped_at,
                        update_posterior=update_posterior,
                    )
                    written += 1
                    stamped_ids.append(b.id)
                except Exception:  # non-blocking: log and continue
                    traceback.print_exc(file=serr)
            # Mirror the audit row to beliefs.last_retrieved_at so
            # downstream consumers (decay moderation, recency-aware
            # ranking, telemetry) get an O(1) read instead of having to
            # join feedback_history. Same best-effort posture as the
            # loop above.
            if stamped_ids:
                try:
                    store.stamp_retrieved(stamped_ids, stamped_at)
                except Exception:
                    traceback.print_exc(file=serr)
    except Exception:  # non-blocking: the whole group rolled back
        traceback.print_exc(file=serr)
        return 0
    if update_posterior and written:
        feature_sites.delivered("F04", once=True)
    return written
