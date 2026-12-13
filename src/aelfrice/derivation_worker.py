"""Derivation worker — materializes beliefs from ingest_log rows.

v2.x slice of the write-log-as-truth refactor (#264). Today every ingest
entry point calls `derive()` itself and writes to `beliefs` directly,
with `record_ingest()` running in parallel as audit. After this worker
lands, the desired call shape is:

    1. Entry point appends a row to `ingest_log` with no derived ids.
    2. Entry point invokes `run_worker(store)` (synchronously, end of
       batch).
    3. Worker tails unstamped rows, calls `derive()`, writes the canonical
       belief (and edges) via the existing `insert_or_corroborate()` API,
       and stamps the log row with the derived ids.

`beliefs` becomes computed state; `ingest_log` is canonical. The view
flip in a later issue stops the parallel write entirely.

The worker is a function called synchronously after each ingest batch in
v2.x. Async / daemon mode is a v3 concern.

Design properties:

- **Idempotency.** Re-invoking `run_worker()` over the same log produces
  identical canonical state. A row whose `derived_belief_ids` is non-empty
  is skipped. A row whose stamp is empty but whose derived belief already
  exists in `beliefs` is re-stamped without a duplicate `insert_belief`
  (deterministic id + content_hash UNIQUE on belief gives idempotency at
  the storage layer; the worker just stamps the orphan).

- **Crash recovery.** If the worker dies between `insert_belief` and
  `update_ingest_derived_ids`, the next run notices the orphan (row with
  empty derived_belief_ids whose deterministic belief id already exists
  in `beliefs`) and stamps it.

- **Concurrency.** Belief id is sha256(source + NUL + text)[:16]; two parallel
  workers producing the same id converge on one row via the content_hash
  UNIQUE constraint inside `insert_or_corroborate`. Each worker stamps its
  own log row independently — log rows are 1:1 with raw inputs, not
  beliefs.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Final, cast

from aelfrice.cites_log import extract_cites_target_ids, log_cites_candidates
from aelfrice.derivation import (
    DerivationInput,
    META_PASTED,
    META_TURN_SHA,
    DerivationOutput,
    RouteOverrides,
    derive,
)
from aelfrice.doc_linker import (
    ANCHOR_INGEST,
    file_uri_from_path,
    turn_position_hint,
)
from aelfrice.models import (
    CORROBORATION_SOURCE_CLAUDE_MEMORY,
    CORROBORATION_SOURCE_CLI_REMEMBER,
    CORROBORATION_SOURCE_COMMIT_INGEST,
    CORROBORATION_SOURCE_FILESYSTEM_INGEST,
    CORROBORATION_SOURCE_MCP_REMEMBER,
    CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
    CORROBORATION_SOURCES_NON_ASSERTING,
    CORROBORATION_SPEAKERS,
    INGEST_SOURCE_CLAUDE_MEMORY,
    INGEST_SOURCE_CLI_REMEMBER,
    INGEST_SOURCE_FILESYSTEM,
    INGEST_SOURCE_GIT,
    INGEST_SOURCE_MCP_REMEMBER,
    INGEST_SOURCE_TRANSCRIPT,
)
from aelfrice.store import MemoryStore

# Multiple call sites share `source_kind=filesystem` (transcript ingest
# vs scanner / classification). The log row carries the disambiguating
# `call_site` key in `raw_meta`; when absent we fall back to the
# `source_kind`-implied default below. Entry points migrating into this
# worker SHOULD stash `call_site` explicitly so the corroboration audit
# is unambiguous on replay.
_CORROBORATION_BY_SOURCE_KIND: dict[str, str] = {
    INGEST_SOURCE_FILESYSTEM: CORROBORATION_SOURCE_FILESYSTEM_INGEST,
    INGEST_SOURCE_GIT: CORROBORATION_SOURCE_COMMIT_INGEST,
    INGEST_SOURCE_CLI_REMEMBER: CORROBORATION_SOURCE_CLI_REMEMBER,
    INGEST_SOURCE_MCP_REMEMBER: CORROBORATION_SOURCE_MCP_REMEMBER,
    INGEST_SOURCE_CLAUDE_MEMORY: CORROBORATION_SOURCE_CLAUDE_MEMORY,
    # #1615: a transcript row without `call_site` used to fall through to
    # the filesystem default below. That default no longer corroborates,
    # so the fall-through would drop a real re-assertion, not only
    # mislabel it.
    INGEST_SOURCE_TRANSCRIPT: CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
}

# Sentinel keys recognised inside `raw_meta` by the worker.
_META_CALL_SITE: str = "call_site"
_META_OVERRIDE_BELIEF_TYPE: str = "override_belief_type"
_META_SOURCE_PATH_HASH: str = "source_path_hash"
# #265 PR-B route_overrides sub-dict — group-keyed so the LLM-router's
# per-candidate fields don't pollute the flat raw_meta namespace.
_META_ROUTE_OVERRIDES: str = "route_overrides"
_RO_BELIEF_TYPE: str = "belief_type"
_RO_ORIGIN: str = "origin"
_RO_ALPHA: str = "alpha"
_RO_BETA: str = "beta"
_RO_AUDIT_SOURCE: str = "audit_source"

# Valence written on the worker-emitted audit row when an LLM route
# carries an `audit_source`. Matches the scanner's pre-migration value
# at scanner.py:307 — no semantic shift, just relocation.
_AUDIT_VALENCE: float = 0.0

# v2.x #265 view-flip flag. Default off. When on, `beliefs` becomes a
# materialized view of `ingest_log` and direct `insert_belief()` calls
# from outside the derivation worker raise. The flag itself is wired
# here in PR-A and consumed by PR-B (insert_belief gating) + PR-C
# (`aelf rebuild` re-derive). Reading inline matches the pattern used
# by AELFRICE_BFS / AELFRICE_BM25F / AELFRICE_HEAT_KERNEL in retrieval.py.
ENV_WRITE_LOG_AUTHORITATIVE: Final[str] = "AELFRICE_WRITE_LOG_AUTHORITATIVE"
_ENV_TRUTHY: Final[frozenset[str]] = frozenset({"1", "true", "yes", "on"})


def is_write_log_authoritative(env: dict[str, str] | None = None) -> bool:
    """Return True iff `AELFRICE_WRITE_LOG_AUTHORITATIVE` is set truthy.

    Two-state (vs the tri-state pattern used by AELFRICE_BFS) because
    no kwarg / TOML precedence layer exists for this flag — env is the
    only signal. Default off; any unset / unrecognised value is off.
    `env` is `os.environ`-like; `None` reads the live process env.
    """
    src = os.environ if env is None else env
    raw = src.get(ENV_WRITE_LOG_AUTHORITATIVE)
    if raw is None:
        return False
    return raw.strip().lower() in _ENV_TRUTHY


@dataclass(frozen=True)
class WorkerResult:
    """Aggregate counts from one `run_worker()` invocation.

    `rows_scanned` is every unstamped row visited.
    `beliefs_inserted` counts new canonical rows written to `beliefs`.
    `beliefs_corroborated` counts hits on an existing belief from a
        source that corroborates. A filesystem hit (#1615) resolves to
        the belief but records no row, so it is not counted. A hit the
        #1020 unique index or the #1215 tombstone rule declines is
        still counted: the worker cannot see that outcome.
    `rows_stamped` counts log rows whose `derived_belief_ids` we wrote
        (orphan recovery + new derivations both contribute).
    `rows_skipped_no_belief` counts rows where `derive()` returned no
        belief (classifier marked persist=False).
    `outcomes` (#1135) maps every log row id stamped by THIS invocation
        to `(belief_id, was_inserted)` — `belief_id` is None when
        `derive()` produced no belief, `was_inserted` is True only for
        brand-new canonical rows (False for corroborations and no-belief
        stamps). Lets callers that just wrote log rows learn their
        per-row fate without re-reading the log or snapshotting the
        belief-id set — the pre-#1135 `set(list_belief_ids())` diff in
        `_ingest_turn_ids` was a full-table scan per turn.
    """

    rows_scanned: int = 0
    beliefs_inserted: int = 0
    beliefs_corroborated: int = 0
    rows_stamped: int = 0
    rows_skipped_no_belief: int = 0
    outcomes: dict[str, tuple[str | None, bool]] = field(
        default_factory=dict,
    )


_TRANSCRIPT_CALL_SITE: str = CORROBORATION_SOURCE_TRANSCRIPT_INGEST


def _resolve_corroboration_source(row: dict[str, object]) -> str:
    raw_meta = row.get("raw_meta") if isinstance(row, dict) else None
    if isinstance(raw_meta, dict):
        explicit = raw_meta.get(_META_CALL_SITE)
        if isinstance(explicit, str) and explicit:
            return explicit
    source_kind = str(row.get("source_kind") or "")
    return _CORROBORATION_BY_SOURCE_KIND.get(
        source_kind, CORROBORATION_SOURCE_FILESYSTEM_INGEST,
    )


def _route_overrides_from_raw_meta(
    raw_meta: dict[str, object] | None,
) -> RouteOverrides | None:
    """Reconstruct a `RouteOverrides` from `raw_meta["route_overrides"]`.

    Returns `None` when the sub-dict is absent or malformed; the caller
    treats `None` as "no override" and lets `derive()` run its
    deterministic path. Strict on types (#265 ratification: schema is
    fixed) — silently dropping a malformed sub-dict beats partial
    application.
    """
    if not isinstance(raw_meta, dict):
        return None
    block = raw_meta.get(_META_ROUTE_OVERRIDES)
    if not isinstance(block, dict):
        return None
    belief_type = block.get(_RO_BELIEF_TYPE)
    origin = block.get(_RO_ORIGIN)
    alpha = block.get(_RO_ALPHA)
    beta = block.get(_RO_BETA)
    if not (
        isinstance(belief_type, str) and belief_type
        and isinstance(origin, str) and origin
        and isinstance(alpha, (int, float))
        and isinstance(beta, (int, float))
    ):
        return None
    audit_source = block.get(_RO_AUDIT_SOURCE)
    return RouteOverrides(
        belief_type=belief_type,
        origin=origin,
        alpha=float(alpha),
        beta=float(beta),
        audit_source=(
            audit_source if isinstance(audit_source, str) and audit_source
            else None
        ),
    )


def _turn_position_hint(inp: DerivationInput) -> str | None:
    """The #1602 turn fragment for this row, or None when it lacks one.

    None for every row written before #1602 and for any turn ingested
    without both a session id and its own timestamp, which then keeps
    the label-only anchor.
    """
    turn_sha = inp.raw_meta.get(META_TURN_SHA) if inp.raw_meta else None
    if not (isinstance(turn_sha, str) and turn_sha
            and inp.session_id and inp.ts):
        return None
    return turn_position_hint(inp.session_id, inp.ts, turn_sha)


def _derivation_input_from_row(row: dict[str, object]) -> DerivationInput:
    raw_meta_obj = row.get("raw_meta")
    raw_meta: dict[str, object] | None = (
        raw_meta_obj if isinstance(raw_meta_obj, dict) else None
    )
    override = None
    if raw_meta is not None:
        ov = raw_meta.get(_META_OVERRIDE_BELIEF_TYPE)
        if isinstance(ov, str) and ov:
            override = ov
    route_overrides = _route_overrides_from_raw_meta(raw_meta)
    source_path = row.get("source_path")
    session_id = row.get("session_id")
    classifier_version = row.get("classifier_version")
    rule_set_hash = row.get("rule_set_hash")
    return DerivationInput(
        raw_text=str(row.get("raw_text") or ""),
        source_kind=str(row.get("source_kind") or ""),
        source_path=source_path if isinstance(source_path, str) else None,
        raw_meta=raw_meta,
        session_id=session_id if isinstance(session_id, str) else None,
        ts=str(row.get("ts") or ""),
        classifier_version=(
            classifier_version if isinstance(classifier_version, str) else None
        ),
        rule_set_hash=(
            rule_set_hash if isinstance(rule_set_hash, str) else None
        ),
        override_belief_type=override,
        route_overrides=route_overrides,
    )


def run_worker(store: MemoryStore) -> WorkerResult:
    """Materialize beliefs for every unstamped ingest_log row.

    Synchronous, all-rows-in-one-pass. Safe to call after every batch.

    Returns aggregate `WorkerResult` counts. Caller can ignore them in
    production paths and inspect them in tests.
    """
    rows = store.list_unstamped_ingest_log()
    out = WorkerResult()
    for row in rows:
        out = _process_row(store, row, out)
    return out


def _process_row(
    store: MemoryStore,
    row: dict[str, object],
    acc: WorkerResult,
) -> WorkerResult:
    """Derive one log row and write its results as one transaction.

    The derivation itself (`derive()`) is pure and runs outside the
    transaction so the write lock is not held across it. Everything the
    row produces — the belief, its corroboration row, the LLM-route
    audit row, edges, the doc anchor and the log stamp — commits as one
    group or not at all (#1373, #1157 §3). Before this, each of those
    was its own commit, so a crash mid-row left `ingest_log` and
    `beliefs` disagreeing: exactly the divergence the write-log-as-truth
    refactor exists to rule out. On failure the row stays unstamped and
    the next `run_worker()` pass re-derives it from scratch, which the
    module's idempotency contract already requires.
    """
    log_id = str(row.get("id") or "")
    if not log_id:
        return acc

    inp = _derivation_input_from_row(row)
    out = derive(inp)
    with store.transaction(immediate=True):
        return _write_derived_row(
            store, row, acc, log_id=log_id, inp=inp, out=out,
        )


def _write_derived_row(
    store: MemoryStore,
    row: dict[str, object],
    acc: WorkerResult,
    *,
    log_id: str,
    inp: DerivationInput,
    out: DerivationOutput,
) -> WorkerResult:
    """Write one derived row's results. Runs inside `_process_row`'s
    transaction — every store call below defers its commit to it."""
    rows_scanned = acc.rows_scanned + 1

    if out.belief is None:
        # Stamp the row with an explicit empty list so a subsequent
        # worker pass treats it as covered (vs ambiguous NULL = unstamped).
        # `derived_edge_ids` gets the same treatment for the same reason
        # (#1354): NULL now means "no edge-aware writer ever saw this
        # row", which is what makes the column's population forward-only.
        store.update_ingest_derived_ids(
            log_id, derived_belief_ids=[], derived_edge_ids=[],
        )
        acc.outcomes[log_id] = (None, False)
        return WorkerResult(
            rows_scanned=rows_scanned,
            beliefs_inserted=acc.beliefs_inserted,
            beliefs_corroborated=acc.beliefs_corroborated,
            rows_stamped=acc.rows_stamped + 1,
            rows_skipped_no_belief=acc.rows_skipped_no_belief + 1,
            outcomes=acc.outcomes,
        )

    corroboration_source = _resolve_corroboration_source(row)
    raw_meta = row.get("raw_meta") if isinstance(row, dict) else None
    source_path_hash: str | None = None
    if isinstance(raw_meta, dict):
        sph = raw_meta.get(_META_SOURCE_PATH_HASH)
        if isinstance(sph, str) and sph:
            source_path_hash = sph
    # #1650: a transcript row records who spoke in `raw_meta["role"]`; the
    # corroboration keeps it so promotion can count only the user's words.
    # A sentence the user pasted records no speaker (#1955): the user didn't
    # write it, so it can't count as the user restating a belief.
    speaker: str | None = None
    if (
        corroboration_source == CORROBORATION_SOURCE_TRANSCRIPT_INGEST
        and isinstance(raw_meta, dict)
    ):
        meta = cast("dict[str, object]", raw_meta)
        role = meta.get("role")
        if (
            isinstance(role, str) and role in CORROBORATION_SPEAKERS
            and meta.get(META_PASTED) is not True
        ):
            speaker = role

    # `ts=inp.ts` (#1373, #1157 §7): the log row's own timestamp is the
    # time of this ingest event, so the corroboration row carries it
    # rather than resolving a second, later clock. Falls back to None —
    # i.e. store-side wall clock — when the log row has no `ts`.
    actual_id, was_inserted = store.insert_or_corroborate(
        out.belief,
        source_type=corroboration_source,
        session_id=inp.session_id,
        source_path_hash=source_path_hash,
        ts=inp.ts or None,
        speaker=speaker,
    )

    # #265 PR-B: relocate scanner's post-insert audit row into the
    # worker. Only fires when the LLM router stamped an `audit_source`
    # AND the belief was newly inserted (matches scanner.py:301-310's
    # `if was_inserted` guard intent — corroborations don't need a
    # second audit row).
    #
    # #1373: this window used to be a loss path. The insert committed
    # on its own, so a failure here (or in any later write in the row)
    # left the belief durable and the audit row missing — and the retry
    # could never recover it, because the re-derive would find the
    # belief by content_hash, take the corroboration branch, and skip
    # the `was_inserted`-gated write forever. Inside the transaction the
    # belief rolls back with the audit row, so the retry re-inserts and
    # the guard fires. The window closes rather than changing shape.
    if (
        was_inserted
        and inp.route_overrides is not None
        and inp.route_overrides.audit_source is not None
    ):
        store.insert_feedback_event(
            belief_id=actual_id,
            valence=_AUDIT_VALENCE,
            source=inp.route_overrides.audit_source,
            created_at=inp.ts,
        )

    derived_edge_ids: list[tuple[str, str, str]] = []
    for edge in out.edges:
        # The column records what `derive()` DERIVED, so the id is
        # appended unconditionally. The INSERT is separately guarded:
        # `store.insert_edge` is a bare INSERT (store.py) into a table
        # keyed `PRIMARY KEY (src, dst, type)`, and `run_worker` has no
        # per-row `try/except` — so a duplicate raises IntegrityError
        # and aborts the whole turn, which on the entry points that do
        # not wrap the worker in a transaction is a permanent crash
        # loop on re-ingest. `ingest.py` remains the authority on the
        # live edge set (it resolves ids post-derivation), so the
        # worker must never widen it either.
        derived_edge_ids.append((edge.src, edge.dst, edge.type))
        if store.get_edge(edge.src, edge.dst, edge.type) is not None:
            continue
        if store.get_belief(edge.src, include_retired=True) is None:
            continue
        if store.get_belief(edge.dst, include_retired=True) is None:
            continue
        store.insert_edge(edge)

    # #435 doc-linker. When source_path is materialised on the ingest
    # row, write a belief↔document anchor. Idempotent on (belief_id,
    # doc_uri) at the storage layer, so re-derive of the same row is a
    # no-op. Skip when source_path is None (transcript-ingest, lock /
    # remember without --doc, etc.) per spec § "Linker invocation point".
    #
    # #1602: a transcript row that carries its turn's fingerprint anchors
    # to that turn, not to the bare source label -- which is one of a few
    # constants and so names no part of any transcript. The label stays
    # the URI's prefix; the turn is the fragment. A belief corroborated
    # in N turns gets N anchors, one per turn that asserted it.
    if inp.source_path:
        position_hint = _turn_position_hint(inp)
        store.link_belief_to_document(
            belief_id=actual_id,
            doc_uri=file_uri_from_path(
                inp.source_path, position_hint=position_hint,
            ),
            anchor_type=ANCHOR_INGEST,
            position_hint=position_hint,
        )

    if extract_cites_target_ids(out.belief.content):
        log_cites_candidates(store, actual_id, ts=inp.ts or None)

    store.update_ingest_derived_ids(
        log_id,
        derived_belief_ids=[actual_id],
        # #1354: always a list, never None. `None` would leave the
        # column NULL and make a zero-edge row indistinguishable from a
        # row that predates the edge-aware writer — which is precisely
        # the distinction the replay probe's watermark reads.
        derived_edge_ids=derived_edge_ids,
    )

    acc.outcomes[log_id] = (actual_id, was_inserted)
    return WorkerResult(
        rows_scanned=rows_scanned,
        beliefs_inserted=acc.beliefs_inserted + (1 if was_inserted else 0),
        beliefs_corroborated=(
            acc.beliefs_corroborated
            + (0 if was_inserted
               or corroboration_source in CORROBORATION_SOURCES_NON_ASSERTING
               else 1)
        ),
        rows_stamped=acc.rows_stamped + 1,
        rows_skipped_no_belief=acc.rows_skipped_no_belief,
        outcomes=acc.outcomes,
    )
