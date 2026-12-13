"""Pure belief-derivation function.

Separates the deterministic "raw text -> Belief + edges" computation
from the store I/O so:

- Every ingest entry point calls `derive()`, then does its own I/O.
- The v2.x replay harness can call `derive()` on rows from `ingest_log`
  without touching a live store.

No `MemoryStore` dependency anywhere in this module.
"""
from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Final

from aelfrice.classification_core import (
    USER_SOURCE,
    classify_sentence,
    get_source_adjusted_prior,
)
from aelfrice.extraction import holed_form
from aelfrice.models import (
    BELIEF_FACTUAL,
    EDGE_DERIVED_FROM,
    INGEST_SOURCE_CLAUDE_MEMORY,
    INGEST_SOURCE_CLI_REMEMBER,
    INGEST_SOURCE_GIT,
    INGEST_SOURCE_MCP_REMEMBER,
    INGEST_SOURCE_TRANSCRIPT,
    LOCK_NONE,
    LOCK_USER,
    ORIGIN_AGENT_INFERRED,
    ORIGIN_USER_STATED,
    ORIGIN_USER_TRANSCRIPT,
    Belief,
    Edge,
    retention_class_for_source,
)

# Source label used by the transcript-ingest path
# (`_handle_pre_compact` -> `aelf ingest-transcript`). When combined
# with `raw_meta["role"] == "user"`, `derive()` recognises this as
# user-typed chat content (#888) and applies the undeflated prior +
# ORIGIN_USER_TRANSCRIPT, distinguishing it from scanner-extracted
# document content (origin=agent_inferred, deflated alpha). A row that
# also carries `META_PASTED` gets the deflated prior and agent_inferred.
_TRANSCRIPT_SOURCE_LABEL: Final[str] = "transcript"


def is_typed_by_user(source: str, role: object) -> bool:
    """True for a transcript row the user typed, on the default label (#888).

    Every other transcript row is `agent_inferred`, the origin onboard text uses.
    """
    return source == _TRANSCRIPT_SOURCE_LABEL and role == "user"

_BELIEF_ID_HEX_LEN: Final[int] = 16

# Source label in the id of a belief derived from a `git` ingest row.
# The commit hook wrote those rows and no longer does, so this namespace
# exists for replay of rows already stored: re-deriving one must yield the
# id it got when it was written.
_TRIPLE_BELIEF_SOURCE: Final[str] = "triple"

# #1354 — the reserved `raw_meta` block carrying the one input `derive()`
# needs to emit a DERIVED_FROM edge: the verbatim text of the preceding
# belief-bearing sentence in the same turn.
#
# It travels in `raw_meta` rather than as a `DerivationInput` field
# because `raw_meta` is already passed through verbatim by BOTH
# reconstructors (`derivation_worker._derivation_input_from_row` and the
# replay harness), so a new key costs no edit to either and cannot drift
# between them. `prior_text` rather than a prior belief id keeps the id
# scheme in this module alone — `_belief_id` is the single minter, and
# stamping ids at the ingest entry point would re-open that.
#
# A row that lacks the block derives no edge, which is exactly what makes
# the population forward-only: no historical row carries it.
META_DERIVED_FROM: Final[str] = "derived_from"
_DF_PRIOR_TEXT: Final[str] = "prior_text"
_DF_ANCHOR_TEXT: Final[str] = "anchor_text"

# #1602: the sha256 of the whole user turn a transcript row came from,
# truncated to TURN_SHA_LEN hex characters. The worker, not `derive()`,
# reads it to write a per-turn document anchor, so it rides in `raw_meta`
# for the same reason as META_DERIVED_FROM: the worker sees one sentence,
# and only the ingest entry point sees the turn. `derive()` never reads
# it, which keeps replay equality independent of it.
META_TURN_SHA: Final[str] = "turn_sha"

# #1874: what the classifier reads for a sentence that keeps a span. It rides in
# `raw_meta` for the same reason, and only when it differs from the sentence. The
# stored text can't give it back: a URL that markdown emphasis assembled reads
# the same as one that was held, and the classifier reads the first and not the
# second. A row without it reads as stored, as every row before #1874 does.
META_HOLED: Final[str] = "holed"

# A user-turn sentence that ingest found only inside a `<pasted_content>`
# block. The host writes those tags around a paste it collapses to a
# placeholder. The user picked the text but didn't write it, so `derive()`
# gives the row the agent prior and `agent_inferred` origin. Ingest sets it,
# to True, only on such rows; any other value, or no key, reads as typed, as
# every row from before the key does.
META_PASTED: Final[str] = "pasted"
# #1964: subagent type recorded on subagent final-report ingest rows.
META_AGENT_TYPE: Final[str] = "agent_type"
TURN_SHA_LEN: Final[int] = 16


# ---------------------------------------------------------------------------
# Input / output dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RouteOverrides:
    """LLM-router post-derivation splice (#265 PR-B).

    The scanner's LLM-classify path produces a per-candidate decision
    that the deterministic `derive()` cannot reconstruct from raw text.
    Carrying these fields on the `DerivationInput` lets the worker apply
    them as a post-derivation splice on the classifier-path output: the
    `(type, origin, alpha, beta)` of the produced belief are replaced
    with router-supplied values; everything else (id, content_hash,
    edges) flows through `derive()` unchanged.

    `audit_source` is not a `Belief` field. The worker inspects it
    after insert and emits a `feedback_history` row when set and the
    belief was newly inserted (not corroborated). Mirrors today's
    direct-write scanner audit at `scanner.py:304-310`.

    Frozen at ingest time per the #265 ratification: rebuilds replay
    these values verbatim rather than re-rolling the LLM router.
    """

    belief_type: str
    origin: str
    alpha: float
    beta: float
    audit_source: str | None = None


@dataclass(frozen=True)
class DerivationInput:
    """Everything `derive()` needs; no store references.

    Fields match the columns written to `ingest_log` by each call site
    so that a replay harness can reconstruct a `DerivationInput` from a
    single log row.

    `source_kind` must be one of `INGEST_SOURCE_KINDS`.
    `ts` is an ISO-8601 timestamp string; callers are responsible for
    supplying it (so tests can inject a stable clock). Empty string
    triggers UTC-now inside `derive()`.
    """

    raw_text: str
    source_kind: str        # one of INGEST_SOURCE_KINDS
    source_path: str | None = None
    raw_meta: dict[str, object] | None = None
    session_id: str | None = None
    ts: str = ""            # ISO-8601; empty string -> utc-now
    classifier_version: str | None = None
    rule_set_hash: str | None = None
    # Optional pre-classified type from a host LLM (polymorphic onboard
    # handshake). When set, `derive()` skips `classify_sentence` and uses
    # this type to look up the source-adjusted prior.
    override_belief_type: str | None = None
    # Optional LLM-router post-derivation splice (#265 PR-B). Applied
    # only on the classifier path (filesystem / python_ast). On the
    # lock/remember and triple-extraction paths the deterministic
    # output is the contract; route_overrides is silently ignored
    # there.
    route_overrides: RouteOverrides | None = None


@dataclass(frozen=True)
class DerivationOutput:
    """Result of `derive()`.

    `belief` is None when the classifier sets `persist=False` (questions,
    empty text, etc.).  Callers should check `belief is not None` before
    writing to the store.

    `edges` is the list of edges to insert after the belief lands.

    Non-empty only on the three `_belief_id`-scheme return paths, and
    only when `raw_meta` carries a well-formed `derived_from` block —
    see `_derived_from_edges` (#1354). The lock/remember and
    triple-extraction paths mint ids under different schemes and always
    return `[]`, as does the `persist=False` path.

    The list is what `derive()` DERIVED, which is not the same as what
    was inserted: `derivation_worker` records every entry in
    `ingest_log.derived_edge_ids` but guards the INSERT on both
    endpoints existing, so an edge can be logged without landing in
    `edges`. That is the correct reading for a write-log column — replay
    re-derives this list, not the edge table.

    `skip_reason` is a short string explaining why `belief` is None, or
    None when the belief will be persisted.
    """

    belief: Belief | None
    edges: list[Edge] = field(default_factory=list)
    skip_reason: str | None = None


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def typed_text(raw: str, raw_meta: Mapping[str, object] | None) -> str:
    """The text the classifier reads for an ingest_log row the user typed (#1874)."""
    holed = (raw_meta or {}).get(META_HOLED)
    return holed if isinstance(holed, str) else raw


def decision_text(belief_id: str, content: str) -> str:
    """A stored belief's text as a detector reads it (#1874).

    Only a sentence the user typed keeps its inline code and URLs, and a rule or
    value quoted inside a span doesn't count as stated. The id names the source,
    so the answer survives what validate, demote, and lock do to the origin.

    An assistant or role-less row on the same label shares the id. It holds no
    held span, so only a URL that emphasis assembled reads differently.
    """
    typed = belief_id == _belief_id(content, _TRANSCRIPT_SOURCE_LABEL)
    return holed_form(content) if typed else content


def is_claude_memory_id(belief_id: str, content: str) -> bool:
    """True when the claude-memory mirror minted `belief_id` for `content` (#2023).

    The mirror derives each fact file's body under its own source kind,
    so the id names the source, as `decision_text` reads it for
    transcripts.
    """
    return belief_id == _belief_id(content, INGEST_SOURCE_CLAUDE_MEMORY)


def belief_id(text: str, source: str) -> str:
    """Deterministic id from sha256(source + NUL + text)[:16].

    Shared scheme with the derivation-worker path used by `ingest.py`
    and `scanner.py` — both route belief creation through
    `derivation_worker.run_worker` -> `derive()` -> `belief_id`; neither
    module defines its own id helper — so the same (text, source) pair
    always resolves to the same id regardless of call site.
    """
    h = hashlib.sha256(f"{source}\x00{text}".encode("utf-8")).hexdigest()
    return h[:_BELIEF_ID_HEX_LEN]


_belief_id = belief_id


def _derived_from_edges(
    raw_meta: dict[str, object] | None,
    raw_text: str,
    source: str,
) -> list[Edge]:
    """DERIVED_FROM edges recoverable from this log row alone (#1354).

    Mirrors the intra-turn wiring in `ingest.py`: `src` is the later
    belief, `dst` the earlier one — "this is derived from that earlier
    one" — with `weight=1.0` and the demoted sub-floor clauses as
    `anchor_text`.

    Returns `[]` whenever the block is absent or malformed. That absence
    is what makes pre-#1354 rows self-exempting: no historical row
    carries the key, so re-deriving one yields no edge.

    Both endpoints go through `_belief_id`, so only the return paths that
    mint their id the same way may attach these edges — the lock/remember
    and triple paths use different schemes and would name a `dst` that
    does not exist.
    """
    if not isinstance(raw_meta, dict):
        return []
    block = raw_meta.get(META_DERIVED_FROM)
    if not isinstance(block, dict):
        return []
    prior = block.get(_DF_PRIOR_TEXT)
    if not isinstance(prior, str) or not prior or prior == raw_text:
        # The `prior == raw_text` arm is the self-loop guard; `ingest.py`
        # skips those explicitly and an edge from a belief to itself is
        # not a relationship.
        return []
    anchor = block.get(_DF_ANCHOR_TEXT)
    return [
        Edge(
            src=_belief_id(raw_text, source),
            dst=_belief_id(prior, source),
            type=EDGE_DERIVED_FROM,
            weight=1.0,
            anchor_text=anchor if isinstance(anchor, str) and anchor else None,
        )
    ]


def _lock_id(text: str) -> str:
    """Deterministic id for lock/remember call sites.

    This id becomes `derived.belief.id`; `cli.py`
    call `derive()` directly and read that id rather than
    re-deriving it locally — neither module defines its own id
    helper.
    """
    h = hashlib.sha256(f"lock\x00{text}".encode("utf-8")).hexdigest()
    return h[:_BELIEF_ID_HEX_LEN]


def triple_belief_id(phrase: str) -> str:
    """Deterministic id for a noun-phrase belief from a `git` ingest row.

    The commit hook wrote those rows until it stopped writing. Keyed on
    `_TRIPLE_BELIEF_SOURCE` so the same normalised phrase resolves to
    the same id, and replay of a stored row matches the stored belief.
    """
    normalized = " ".join(phrase.split()).lower()
    h = hashlib.sha256(
        f"{_TRIPLE_BELIEF_SOURCE}\x00{normalized}".encode("utf-8")
    ).hexdigest()
    return h[:_BELIEF_ID_HEX_LEN]


_triple_belief_id = triple_belief_id


def content_hash(text: str) -> str:
    """Deterministic SHA-256 hex digest of belief text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


_content_hash = content_hash


def triple_content_hash(phrase: str) -> str:
    """Content hash for a belief from a `git` ingest row (normalised +
    lower). Pairs with `triple_belief_id`.
    """
    normalized = " ".join(phrase.split()).lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


_triple_content_hash = triple_content_hash


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def derive(inp: DerivationInput) -> DerivationOutput:
    """Pure function: raw text in, belief (or skip) out. No I/O.

    Dispatch rules (in evaluation order):

    1. Lock / remember paths (`source_kind` in {mcp_remember,
       cli_remember}): always persist with a USER lock, no classifier.
    2. Triple-extraction path (`source_kind == git`): always persist as
       factual with alpha=1.0 / beta=1.0; the id is assigned here. No
       writer adds `git` rows now that the commit hook stores nothing;
       the branch keeps replay of stored rows exact.
    3. Override paths: when `override_belief_type` is set, skip
       `classify_sentence` and look up the source-adjusted prior
       directly (origin=agent_inferred). When `route_overrides` is
       set, skip `classify_sentence` and use the router-supplied
       (type, origin, alpha, beta) verbatim.
    4. All other paths (filesystem, python_ast, feedback_loop_synthesis,
       legacy_unknown), when neither override is set: run
       `classify_sentence`; skip when `persist=False`. Transcript-ingest
       rows that carry `raw_meta["role"]=="user"` (#888) get the
       undeflated USER_SOURCE prior and `origin=user_transcript`; all
       other classifier-path rows get the deflated prior and
       `origin=agent_inferred`.

    The belief `id` is derived deterministically from the input so that
    re-deriving the same input yields the same id — replay equality is
    id-stable.
    """
    ts = inp.ts if inp.ts else _utc_now_iso()
    raw = inp.raw_text

    # 1. Lock / remember paths -------------------------------------------
    if inp.source_kind in (INGEST_SOURCE_MCP_REMEMBER, INGEST_SOURCE_CLI_REMEMBER):
        bid = _lock_id(raw)
        belief = Belief(
            id=bid,
            content=raw,
            content_hash=_content_hash(raw),
            alpha=9.0,
            beta=0.5,
            type=BELIEF_FACTUAL,
            lock_level=LOCK_USER,
            locked_at=ts,
            created_at=ts,
            last_retrieved_at=None,
            session_id=inp.session_id,
            origin=ORIGIN_USER_STATED,
            retention_class=retention_class_for_source(inp.source_kind),
        )
        return DerivationOutput(belief=belief, edges=[])

    # 2. Triple-extraction path (stored git commit-ingest rows) -----------
    if inp.source_kind == INGEST_SOURCE_GIT:
        normalized = " ".join(raw.split())
        bid = _triple_belief_id(raw)
        belief = Belief(
            id=bid,
            content=normalized,
            content_hash=_triple_content_hash(raw),
            alpha=1.0,
            beta=1.0,
            type=BELIEF_FACTUAL,
            lock_level=LOCK_NONE,
            locked_at=None,
            created_at=ts,
            last_retrieved_at=None,
            session_id=inp.session_id,
            origin=ORIGIN_AGENT_INFERRED,
            retention_class=retention_class_for_source(inp.source_kind),
        )
        return DerivationOutput(belief=belief, edges=[])

    # claude-memory write-through mirror (#985) has no dedicated branch
    # here: it flows through the route_overrides path (below) when the mirror
    # hook supplies a frozen (origin=user_validated) decision for a
    # `type: user`/`feedback` file, and otherwise through the deterministic
    # classifier path as origin=agent_inferred. Keeping the per-type origin
    # decision out of the deterministic path (it depends on the file's
    # frontmatter, carried in raw_meta, which replay nulls) is what lets the
    # mirror stay replay-equality-stable — see `hook_claude_memory_mirror`.

    # 3. Classifier paths (filesystem, python_ast, etc.) ------------------
    source = inp.source_path or inp.source_kind

    # #1354. Every return path below mints its id with `_belief_id(raw,
    # source)`, so both endpoints of this edge are scheme-compatible.
    # Paths 1 and 2 above deliberately do not attach it: they use
    # `_lock_id` / `_triple_belief_id`, so a `_belief_id`-scheme `dst`
    # would name a belief that does not exist.
    df_edges = _derived_from_edges(inp.raw_meta, raw, source)

    if inp.override_belief_type is not None:
        # Host-LLM-classified path (polymorphic onboard handshake): the
        # caller has already determined the belief type; skip regex
        # classify_sentence and look up the source-adjusted prior directly.
        alpha, beta = get_source_adjusted_prior(inp.override_belief_type, source)
        bid = _belief_id(raw, source)
        belief = Belief(
            id=bid,
            content=raw,
            content_hash=_content_hash(raw),
            alpha=alpha,
            beta=beta,
            type=inp.override_belief_type,
            lock_level=LOCK_NONE,
            locked_at=None,
            created_at=ts,
            last_retrieved_at=None,
            session_id=inp.session_id,
            origin=ORIGIN_AGENT_INFERRED,
            retention_class=retention_class_for_source(inp.source_kind),
        )
        return DerivationOutput(belief=belief, edges=df_edges)

    if inp.route_overrides is not None:
        # LLM-router path: skip the regex classifier entirely. The
        # router has already produced (type, origin, alpha, beta);
        # `derive()`'s job is to mint the deterministic id +
        # content_hash and assemble the Belief shell. `persist=False`
        # routes are filtered upstream (scanner.py) before reaching
        # the worker, so we can assume persist=True here.
        ro = inp.route_overrides
        bid = _belief_id(raw, source)
        belief = Belief(
            id=bid,
            content=raw,
            content_hash=_content_hash(raw),
            alpha=ro.alpha,
            beta=ro.beta,
            type=ro.belief_type,
            lock_level=LOCK_NONE,
            locked_at=None,
            created_at=ts,
            last_retrieved_at=None,
            session_id=inp.session_id,
            origin=ro.origin,
            retention_class=retention_class_for_source(inp.source_kind),
        )
        return DerivationOutput(belief=belief, edges=df_edges)

    # 4. Transcript ingest, role=user (#888). User-typed chat content
    #    enters via the source_kind=transcript path (#1089), and within
    #    that path the user turn is distinguished from agent capture by
    #    raw_meta["role"]=="user". Without this branch, the user's own
    #    statements get the agent-inferred deflated prior (alpha *= 0.2)
    #    that is calibrated for scanner-extracted document text — which
    #    means user-typed facts can sit below uniform-prior distractors
    #    in posterior rerank and never escape the noise floor. Treat
    #    them as USER_SOURCE for the prior; tag with ORIGIN_USER_TRANSCRIPT
    #    so they remain distinct from explicit `aelf lock` intent.
    #    A user-turn row marked `META_PASTED` came from a paste: it keeps
    #    the user turn's span handling but takes the agent prior and origin.
    raw_meta = inp.raw_meta or {}
    in_user_turn = (
        inp.source_kind == INGEST_SOURCE_TRANSCRIPT
        and is_typed_by_user(source, raw_meta.get("role"))
    )
    is_user_transcript = in_user_turn and raw_meta.get(META_PASTED) is not True
    classify_source = USER_SOURCE if is_user_transcript else source
    # #1874: a sentence in a user turn keeps its inline code and URLs in the
    # store, and the classifier reads it without them.
    classify_text = typed_text(raw, raw_meta) if in_user_turn else raw
    result = classify_sentence(classify_text, classify_source)
    if not result.persist:
        return DerivationOutput(
            belief=None,
            edges=[],
            skip_reason="persist=False",
        )

    raw_agent_type = raw_meta.get(META_AGENT_TYPE)
    agent_type = (
        raw_agent_type.strip()
        if not is_user_transcript
        and isinstance(raw_agent_type, str)
        and raw_agent_type.strip()
        else None
    )

    bid = _belief_id(raw, source)
    belief = Belief(
        id=bid,
        content=raw,
        content_hash=_content_hash(raw),
        alpha=result.alpha,
        beta=result.beta,
        type=result.belief_type,
        lock_level=LOCK_NONE,
        locked_at=None,
        created_at=ts,
        last_retrieved_at=None,
        session_id=inp.session_id,
        origin=(
            ORIGIN_USER_TRANSCRIPT if is_user_transcript
            else ORIGIN_AGENT_INFERRED
        ),
        retention_class=retention_class_for_source(inp.source_kind),
        agent_type=agent_type,
    )
    return DerivationOutput(belief=belief, edges=df_edges)
