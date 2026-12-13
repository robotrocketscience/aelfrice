"""Domain dataclasses for aelfrice.

Load-bearing fields only. 5 belief types, 8 edge types, 2 lock levels. No
multi-source tagging, no rigor tier, no bitemporal event_time — those are
deferred to a later release.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Set as AbstractSet
from dataclasses import dataclass
from typing import Final

# --- Belief types ---
BELIEF_FACTUAL: Final[str] = "factual"
BELIEF_CORRECTION: Final[str] = "correction"
BELIEF_PREFERENCE: Final[str] = "preference"
BELIEF_REQUIREMENT: Final[str] = "requirement"
# v2.1 #548 wonder lifecycle. Speculative beliefs are wonder-generated
# candidates. `type` is a PERMANENT provenance marker: nothing retags it,
# and promotion deliberately does not. `promotion.promote` flips `origin`
# speculative → user_validated and leaves alpha/beta/type/lock_level alone,
# so a phantom the user has validated stays typed 'speculative' for the
# life of the row. Read `origin` for the trust tier and `type` for where
# the row came from — the hook's speculative marker keys on origin for
# exactly that reason (#1171).
#
# This comment previously claimed "C4 retags this → real type on threshold".
# No such retag was ever implemented, on any path; the claim is struck
# rather than built, because synthesising a replacement type would mean
# classifying content at promotion time — a call the operator has not made
# and not one to smuggle in behind a docstring.
BELIEF_SPECULATIVE: Final[str] = "speculative"

BELIEF_TYPES: Final[frozenset[str]] = frozenset({
    BELIEF_FACTUAL,
    BELIEF_CORRECTION,
    BELIEF_PREFERENCE,
    BELIEF_REQUIREMENT,
    BELIEF_SPECULATIVE,
})

# --- Edge types ---
EDGE_SUPPORTS: Final[str] = "SUPPORTS"
EDGE_CITES: Final[str] = "CITES"
EDGE_CONTRADICTS: Final[str] = "CONTRADICTS"
EDGE_SUPERSEDES: Final[str] = "SUPERSEDES"
EDGE_RELATES_TO: Final[str] = "RELATES_TO"
EDGE_DERIVED_FROM: Final[str] = "DERIVED_FROM"
EDGE_TEMPORAL_NEXT: Final[str] = "TEMPORAL_NEXT"
# v2.1 #548 wonder lifecycle. RESOLVES marks that `src` resolves (answers
# or supersedes) `dst`. A phantom with any RESOLVES edge (incoming or
# outgoing) is excluded from GC — the edge signals human-observable intent
# that the phantom should persist. The writer is the contradiction
# tie-breaker (#1658): `resolve_contradiction` writes RESOLVES winner ->
# loser beside its SUPERSEDES edge, which `aelf introspect` reads as the
# winner "decides" and the loser "decided".
EDGE_RESOLVES: Final[str] = "RESOLVES"

# Marker edge — semantically distinct from the relational edge types
# above. POTENTIALLY_STALE tags a target belief as suspected stale; it
# carries no propagation valence and is skipped during BFS expansion
# (`BFS_EDGE_WEIGHTS[POTENTIALLY_STALE] = 0.0`). The consumer is the
# edge-type-keyed rerank pass in `aelfrice.edge_rerank` (#421), which
# `expand_bfs` calls on its way out (#1207); the producer is `aelf
# doctor --detect-stale` (#387), which is opt-in — a store that never
# ran it holds no edges of this type and the pass is an identity.
# Deliberately NOT in `EDGE_TYPES`
# or `EDGE_VALENCE` — those enumerate structural relational edges,
# this is a tag.
EDGE_POTENTIALLY_STALE: Final[str] = "POTENTIALLY_STALE"

# Edge-type valence multipliers for propagation.
# Positive = propagate same sign; negative = invert; 0.0 = no propagation.
# DERIVED_FROM mirrors CITES (0.5): both indicate B's content depends on A,
# distinct because DERIVED_FROM carries stronger contextual coupling
# (sibling becomes stale if A is superseded).
# TEMPORAL_NEXT (0.2): chronological-adjacency edge — source is the temporal
# successor of target. Pure structural signal with no evidential or
# argumentative content, so valence is positive-but-small. Placed below
# RELATES_TO (0.3) because temporal ordering carries even less
# content-correlation than the catch-all relational edge.
# RESOLVES (0.0): resolution marker. No propagation valence because
# resolution intent (a contradiction winner over its loser, #1658) doesn't
# carry evidential weight in the Bayesian update chain.
EDGE_VALENCE: Final[dict[str, float]] = {
    EDGE_SUPPORTS: 1.0,
    EDGE_CITES: 0.5,
    EDGE_CONTRADICTS: -0.5,
    EDGE_SUPERSEDES: 0.0,
    EDGE_RELATES_TO: 0.3,
    EDGE_DERIVED_FROM: 0.5,
    EDGE_TEMPORAL_NEXT: 0.2,
    EDGE_RESOLVES: 0.0,
}

EDGE_TYPES: Final[frozenset[str]] = frozenset(EDGE_VALENCE.keys())


@dataclass(frozen=True)
class EdgeTypeDeclaration:
    """Allowed endpoint node types and graph characteristics for an edge type (#2026)."""

    src_types: frozenset[str]
    dst_types: frozenset[str]
    symmetric: bool = False
    asymmetric: bool = False
    irreflexive: bool = False
    functional: bool = False
    acyclic: bool = False


EDGE_TYPE_DECLARATIONS: Final[dict[str, EdgeTypeDeclaration]] = {
    EDGE_SUPPORTS: EdgeTypeDeclaration(
        src_types=BELIEF_TYPES,
        dst_types=BELIEF_TYPES,
        asymmetric=True,
        irreflexive=True,
        acyclic=True,
    ),
    EDGE_CITES: EdgeTypeDeclaration(
        src_types=BELIEF_TYPES,
        dst_types=BELIEF_TYPES,
        irreflexive=True,
    ),
    EDGE_CONTRADICTS: EdgeTypeDeclaration(
        src_types=BELIEF_TYPES,
        dst_types=BELIEF_TYPES,
        symmetric=True,
        irreflexive=True,
    ),
    EDGE_SUPERSEDES: EdgeTypeDeclaration(
        src_types=BELIEF_TYPES,
        dst_types=BELIEF_TYPES,
        asymmetric=True,
        irreflexive=True,
        acyclic=True,
    ),
    EDGE_RELATES_TO: EdgeTypeDeclaration(
        src_types=BELIEF_TYPES,
        dst_types=BELIEF_TYPES,
        irreflexive=True,
    ),
    EDGE_DERIVED_FROM: EdgeTypeDeclaration(
        src_types=BELIEF_TYPES,
        dst_types=BELIEF_TYPES,
        asymmetric=True,
        irreflexive=True,
        acyclic=True,
    ),
    EDGE_TEMPORAL_NEXT: EdgeTypeDeclaration(
        src_types=BELIEF_TYPES,
        dst_types=BELIEF_TYPES,
        asymmetric=True,
        irreflexive=True,
        functional=True,
        acyclic=True,
    ),
    EDGE_RESOLVES: EdgeTypeDeclaration(
        src_types=BELIEF_TYPES,
        dst_types=BELIEF_TYPES,
        asymmetric=True,
        irreflexive=True,
        acyclic=True,
    ),
}


def missing_edge_declarations(
    declarations: Mapping[str, EdgeTypeDeclaration],
    edge_types: AbstractSet[str],
) -> frozenset[str]:
    """Return edge types in `edge_types` without a declaration (#2026)."""
    return frozenset(edge_types) - frozenset(declarations)


_UNDECLARED_EDGE_TYPES: Final[frozenset[str]] = missing_edge_declarations(
    EDGE_TYPE_DECLARATIONS, EDGE_TYPES
)
if _UNDECLARED_EDGE_TYPES:  # pragma: no cover - import-time invariant
    raise RuntimeError(
        "EDGE_TYPE_DECLARATIONS is not total over EDGE_TYPES; "
        f"missing: {sorted(_UNDECLARED_EDGE_TYPES)}"
    )

# --- Edge writers ---
# `edges.writer` names the writer of an edge row when that writer must be
# told apart from the rest. NULL is every writer that predates the column
# or needs no mark. Onboarding marks its edges so the default readers can
# skip them: the four kinds `/aelf:onboard` labels are written but not
# used (no retrieval, clustering, contradiction, or feedback-propagation
# read sees them) until the edge study decides how they should be used.
# Plain edge counts (status, health, doctor) still include them.
EDGE_WRITER_ONBOARD: Final[str] = "onboard"

# --- Lock levels ---
LOCK_NONE: Final[str] = "none"
LOCK_USER: Final[str] = "user"

LOCK_LEVELS: Final[frozenset[str]] = frozenset({LOCK_NONE, LOCK_USER})

# --- Lock tiers (#1016-B layered locks) ---
# Orthogonal to lock_level: only meaningful when lock_level == LOCK_USER.
# 'frozen' locks are always injected verbatim (identity + always-relevant
# invariants); 'reference' locks are bounded — surfaced as a one-line
# manifest, full text read on demand — so lock injection stays ~constant
# regardless of lock count (#379/#1016). Default 'frozen' preserves the
# pre-#1016 always-verbatim behaviour for every existing lock.
LOCK_TIER_FROZEN: Final[str] = "frozen"
LOCK_TIER_REFERENCE: Final[str] = "reference"
LOCK_TIERS: Final[frozenset[str]] = frozenset(
    {LOCK_TIER_FROZEN, LOCK_TIER_REFERENCE}
)
DEFAULT_LOCK_TIER: Final[str] = LOCK_TIER_FROZEN

# --- Retention class (#290) ---
# Orthogonal axis to `type`: type describes the *form* of a claim
# (factual / correction / preference / requirement); retention_class
# describes its *expected lifetime* (slow-aging fact, snapshot of
# thought, transient debugging state). Wire-format strings; do not
# rename without a migration. `unknown` exists only for the migration
# window — new writes always pick one of the three live values per
# the ingest-path defaults documented at
# `docs/design/historical/belief_retention_class.md` § 2.
RETENTION_FACT: Final[str] = "fact"
RETENTION_SNAPSHOT: Final[str] = "snapshot"
RETENTION_TRANSIENT: Final[str] = "transient"
RETENTION_UNKNOWN: Final[str] = "unknown"

RETENTION_CLASSES: Final[frozenset[str]] = frozenset({
    RETENTION_FACT,
    RETENTION_SNAPSHOT,
    RETENTION_TRANSIENT,
    RETENTION_UNKNOWN,
})

# Per-ingest-source defaults from docs/design/historical/belief_retention_class.md § 2.
# `transient` is never a default — it is operator-supplied only,
# reserved for a future `aelf remember --transient` flag.
# Sources outside this table fall back to RETENTION_UNKNOWN; use
# retention_class_for_source() rather than reading directly.
_RETENTION_DEFAULT_BY_SOURCE: Final[dict[str, str]] = {
    "filesystem": RETENTION_FACT,
    "git": RETENTION_FACT,
    "python_ast": RETENTION_FACT,
    "mcp_remember": RETENTION_FACT,
    "cli_remember": RETENTION_FACT,
    "transcript": RETENTION_FACT,
    "claude_memory": RETENTION_FACT,
    "feedback_loop_synthesis": RETENTION_SNAPSHOT,
    "legacy_unknown": RETENTION_UNKNOWN,
}


def retention_class_for_source(source_kind: str) -> str:
    """Return the default retention_class for a given ingest source_kind.

    Phase-2 wiring for #290: every ingest path that constructs a Belief
    asks here rather than hard-coding a value, so the spec table stays
    the single source of truth. Unknown source_kinds (e.g. test
    fixtures, future ingest paths not yet ratified) fall back to
    RETENTION_UNKNOWN — safer than guessing.
    """
    return _RETENTION_DEFAULT_BY_SOURCE.get(source_kind, RETENTION_UNKNOWN)

# --- Origin (provenance tier, v1.2+) ---
# Wire-format strings; appear in feedback_history.source for promotion
# events. Do not rename without a migration. Tier ordering matches
# contradiction.py precedence numbering.
ORIGIN_USER_STATED: Final[str] = "user_stated"
ORIGIN_USER_CORRECTED: Final[str] = "user_corrected"
ORIGIN_USER_VALIDATED: Final[str] = "user_validated"
# v3.x #888: user-typed chat content captured via the transcript-ingest
# pipeline (UserPromptSubmit -> turns.jsonl -> PreCompact -> ingest_jsonl).
# Distinct from user_stated (which requires explicit `aelf lock` /
# `aelf remember` intent) and from agent_inferred (which covers
# scanner-extracted code beliefs at deflated prior). Carries the full
# undeflated factual prior because the user actually typed the words.
# A sentence found only in a `<pasted_content>` block of a user turn is
# agent_inferred instead (#1955): the user chose it but didn't write it.
ORIGIN_USER_TRANSCRIPT: Final[str] = "user_transcript"
ORIGIN_AGENT_INFERRED: Final[str] = "agent_inferred"
ORIGIN_AGENT_REMEMBERED: Final[str] = "agent_remembered"
ORIGIN_DOCUMENT_RECENT: Final[str] = "document_recent"
ORIGIN_UNKNOWN: Final[str] = "unknown"
# v2.0 #389 phantom-belief scaffolding: wonder-generated speculative
# beliefs that have not been user-validated. Not in ORIGINS yet —
# store-write integration deferred to a follow-up issue (#229
# promotion-trigger lane). Constant lands now so the integration
# sub-issue has the wire-format string to wire into.
ORIGIN_SPECULATIVE: Final[str] = "speculative"
# #1650: a phantom promoted automatically on evidence the user produced
# (restatements they typed, from two or more sessions). Ranks with
# user_transcript, below user_validated: nobody validated it by hand.
ORIGIN_EVIDENCE_PROMOTED: Final[str] = "evidence_promoted"

ORIGINS: Final[frozenset[str]] = frozenset({
    ORIGIN_USER_STATED,
    ORIGIN_USER_CORRECTED,
    ORIGIN_USER_VALIDATED,
    ORIGIN_USER_TRANSCRIPT,
    ORIGIN_AGENT_INFERRED,
    ORIGIN_AGENT_REMEMBERED,
    ORIGIN_DOCUMENT_RECENT,
    ORIGIN_UNKNOWN,
    ORIGIN_EVIDENCE_PROMOTED,
})

# #1089 axis-2 retrieval tie-break priority (higher = more trusted).
# When two candidates tie on bm25, the higher-priority origin sorts
# first, so curated user/feedback claude-memory (`user_validated`)
# outranks conversational transcript capture (`user_transcript`). The
# values MIRROR `contradiction.PRECEDENCE_*` (the canonical trust
# numbering the origin tier ordering already follows); a test in
# tests/test_origin_tiebreak.py asserts they stay in sync so the two
# copies cannot drift. Origins absent here (document_recent, unknown,
# agent_remembered) fall to ORIGIN_RETRIEVAL_PRIORITY_DEFAULT, matching
# `contradiction.precedence_class`'s document_recent bucket.
ORIGIN_RETRIEVAL_PRIORITY: Final[dict[str, int]] = {
    ORIGIN_USER_STATED: 6,
    ORIGIN_USER_CORRECTED: 5,
    ORIGIN_USER_VALIDATED: 4,
    ORIGIN_USER_TRANSCRIPT: 3,
    ORIGIN_EVIDENCE_PROMOTED: 3,
    ORIGIN_AGENT_INFERRED: 1,
}
ORIGIN_RETRIEVAL_PRIORITY_DEFAULT: Final[int] = 2

# --- Corroboration source types (v1.5+) ---
# Wire-format strings. Do not rename without a migration. Distinguishes
# which ingest path produced the corroboration row. Used by T2 (#191)
# for grace-window cross-checking.
CORROBORATION_SOURCE_COMMIT_INGEST: Final[str] = "commit_ingest"
CORROBORATION_SOURCE_TRANSCRIPT_INGEST: Final[str] = "transcript_ingest"
# #1650: who said the text behind a transcript corroboration. Only
# transcript rows carry one; every other source leaves it NULL, and a
# NULL speaker never counts as the user's (feature-supports-writer.md).
CORROBORATION_SPEAKER_USER: Final[str] = "user"
CORROBORATION_SPEAKER_ASSISTANT: Final[str] = "assistant"
CORROBORATION_SPEAKERS: Final[frozenset[str]] = frozenset(
    {CORROBORATION_SPEAKER_USER, CORROBORATION_SPEAKER_ASSISTANT}
)
CORROBORATION_SOURCE_MCP_REMEMBER: Final[str] = "mcp_remember"
# filesystem_ingest: scanner / onboard paths that read local files
# (not git history). Distinct from transcript_ingest (conversation
# turns) and commit_ingest (git history).
CORROBORATION_SOURCE_FILESYSTEM_INGEST: Final[str] = "filesystem_ingest"
# cli_remember: `aelf lock` / `aelf remember` terminal command, where
# the user explicitly types a statement to lock.
CORROBORATION_SOURCE_CLI_REMEMBER: Final[str] = "cli_remember"
# consolidation_migration: synthetic row inserted by the one-shot
# content_hash dedup pass (commit 3). Records that a duplicate row was
# absorbed into the canonical belief; the source_type is preserved so
# downstream consumers know the row is migration-produced, not a live
# re-ingest.
CORROBORATION_SOURCE_CONSOLIDATION_MIGRATION: Final[str] = "consolidation_migration"
# v2.1 #548 wonder lifecycle. Records the `wonder_ingest` assertion that
# produced a speculative phantom. The `source_path_hash` field carries
# `"<generator>@<score:.4f>"` so the provenance is auditable without a
# dedicated audit_log table (Track A3 is deferred).
CORROBORATION_SOURCE_WONDER_INGEST: Final[str] = "wonder_ingest"
# v3 #985 claude-memory write-through mirror. Records a re-assertion when a
# claude-memory file is re-written with byte-identical body content;
# the mirror hook calls insert_or_corroborate with this source_type.
CORROBORATION_SOURCE_CLAUDE_MEMORY: Final[str] = "claude_memory_mirror"

# #1650: kinds of row in `belief_support_evidence`. Wire-format strings;
# do not rename without a migration. A user sentence that rewords one
# sentence of an existing belief. Further kinds (check, commit, praise)
# join the set when their matchers exist.
SUPPORT_EVIDENCE_KIND_REWORDED: Final[str] = "reworded_restatement"
SUPPORT_EVIDENCE_KIND_USER_RULE_PARAPHRASE: Final[str] = "user_rule_paraphrase"
SUPPORT_EVIDENCE_KINDS: Final[frozenset[str]] = frozenset({
    SUPPORT_EVIDENCE_KIND_REWORDED,
    SUPPORT_EVIDENCE_KIND_USER_RULE_PARAPHRASE,
})

# #1171: feedback_history `source` values written for *exposure* rather than
# endorsement. `apply_feedback(..., update_posterior=False)` records the event
# for the recurrence axis (#1086) without moving the posterior — a retrieval is
# exposure, not evidence. Consumers that read feedback_history as "someone
# vouched for this belief" must exclude these, or a single surfacing reads as
# endorsement. `wonder_gc` is the one that did: one hook retrieval made a
# phantom permanently uncollectable while its posterior sat at the ingest
# prior. Pinned to `hook_search.HOOK_FEEDBACK_SOURCE` by
# test_exposure_only_sources_match_their_owning_module (literal here to keep
# models.py free of intra-package imports).
EXPOSURE_ONLY_FEEDBACK_SOURCES: Final[frozenset[str]] = frozenset({"hook"})

CORROBORATION_SOURCE_TYPES: Final[frozenset[str]] = frozenset({
    CORROBORATION_SOURCE_COMMIT_INGEST,
    CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
    CORROBORATION_SOURCE_MCP_REMEMBER,
    CORROBORATION_SOURCE_FILESYSTEM_INGEST,
    CORROBORATION_SOURCE_CLI_REMEMBER,
    CORROBORATION_SOURCE_CONSOLIDATION_MIGRATION,
    CORROBORATION_SOURCE_WONDER_INGEST,
    CORROBORATION_SOURCE_CLAUDE_MEMORY,
})

# #1215: the corroboration sources that are a *person* asserting a statement,
# as opposed to background capture re-observing text. Only these revive a
# retired belief when the same content is asserted again — re-typing a
# sentence is a deliberate act, whereas a transcript or commit scan finding
# it again must not silently undo the user's curation. Consulted by
# `MemoryStore.insert_or_corroborate`; every other source in
# CORROBORATION_SOURCE_TYPES leaves the tombstone retired.
CORROBORATION_SOURCES_USER_EXPLICIT: Final[frozenset[str]] = frozenset({
    CORROBORATION_SOURCE_CLI_REMEMBER,
    CORROBORATION_SOURCE_MCP_REMEMBER,
})

# #1615: sources that re-read stored text rather than assert anything.
# `aelf onboard` and `scan_repo` rescan the same files under a new scan
# session every run, so each pass looked like a fresh re-assertion: three
# scans gave every doc belief a corroboration count of 2. A paragraph
# copied into a second file is copy-paste, not independent evidence
# either. Content from these sources is still inserted when new; a hit on
# an existing belief records no corroboration row. Ruled 2026-09-30.
#
# Commit ingest is deliberately NOT here: each new commit was its own
# event, and a phrase that recurred across distinct commits corroborated.
# A rebase or amend re-ingesting an unchanged message under a new hash was
# the remaining re-read on that path (see #1669). The commit hook stores
# nothing now, so no new row arrives under this source.
CORROBORATION_SOURCES_NON_ASSERTING: Final[frozenset[str]] = frozenset({
    CORROBORATION_SOURCE_FILESYSTEM_INGEST,
})

# #1215: feedback_history `source` for the revival above. Audit only — it
# records *why* a retired belief came back so the transition is not silent,
# and carries valence 0.0 because the posterior is deliberately preserved at
# the value the belief was retired at. The re-assertion itself is recorded as
# a belief_corroborations row, which is where that signal belongs.
FEEDBACK_SOURCE_REASSERT_REVIVE: Final[str] = "reassert:revive"
# #1314: written once per lock the open-time sweep expires. Lives here
# rather than beside `SOURCE_LOCK_UNLOCK` in `promotion` because the
# writer is `store.sweep_expired_locks`, and store cannot import
# promotion — promotion imports store. Valence 0.0, like the unlock it
# is the automatic sibling of: an expiry says nothing about whether the
# belief is true, only that its injection privilege ran out.
FEEDBACK_SOURCE_LOCK_EXPIRE: Final[str] = "lock:expire"
# #1945: written once per lock that a soft-delete clears. Retiring a
# locked belief ends its lock, and this row records that the belief was
# at lock level `user` when it was retired, the only level a lock can
# have, so `aelf feed` shows the lock ended there. The one-time open
# migration writes the same row for retired rows that older releases
# left locked. Valence 0.0, like `lock:expire`.
FEEDBACK_SOURCE_LOCK_RETIRE: Final[str] = "lock:retire"
# #2019: written once per belief that an automatic pass retires, in the
# same transaction as the retirement, so the log records when and why the
# belief left retrieval. Valence 0.0: a retirement says nothing about
# whether the belief is true, and the posterior stays where it was.
# `aelf retire` writes its own `user_retired` row at valence -1.0.
FEEDBACK_SOURCE_WONDER_GC_RETIRE: Final[str] = "wonder_gc:retire"
FEEDBACK_SOURCE_PRUNE_NOISE_RETIRE: Final[str] = "prune_noise:retire"
FEEDBACK_SOURCE_SCHEDULED_PROMPT_RETIRE: Final[str] = "scheduled_prompt:retire"
# #2023: the claude-memory mirror retires the earlier version of a fact
# file when the file changes, and brings back a version it retired when
# the file returns to that text. Both rows carry valence 0.0.
FEEDBACK_SOURCE_CLAUDE_MEMORY_RETIRE: Final[str] = "claude_memory:retire"
FEEDBACK_SOURCE_CLAUDE_MEMORY_RESTORE: Final[str] = "claude_memory:restore"

# v2.0 #205 ingest_log source_kind enum. Wire-format strings; do not
# rename without a migration. Spec: docs/design/write-log-as-truth.md.
INGEST_SOURCE_FILESYSTEM: Final[str] = "filesystem"
INGEST_SOURCE_GIT: Final[str] = "git"
INGEST_SOURCE_PYTHON_AST: Final[str] = "python_ast"
INGEST_SOURCE_MCP_REMEMBER: Final[str] = "mcp_remember"
INGEST_SOURCE_CLI_REMEMBER: Final[str] = "cli_remember"
# #1089 axis-2 prerequisite: conversational / passive transcript capture.
# Before this it masqueraded as `filesystem` (the project-file scanner
# source); naming it gives passive capture a first-class source kind, so
# provenance is honest in `ingest_log` and "rank curated claude-memory
# above conversational capture" becomes expressible. The wire string
# matches the existing source_path label (`_TRANSCRIPT_SOURCE_LABEL`);
# retention default stays RETENTION_FACT (identical to the prior
# filesystem tag — this rename does not change decay/GC behaviour).
INGEST_SOURCE_TRANSCRIPT: Final[str] = "transcript"
INGEST_SOURCE_FEEDBACK_LOOP_SYNTHESIS: Final[str] = "feedback_loop_synthesis"
# v3 #985 claude-memory write-through. A per-memory `.md` fact file mirrored
# from the upstream auto-memory store. Carries `raw_meta["memory_type"]`
# (the file's `metadata.type`) so derive() can map it to an origin.
INGEST_SOURCE_CLAUDE_MEMORY: Final[str] = "claude_memory"
# `legacy_unknown` is reserved for migration: pre-v2.0 beliefs get
# synthesized log rows at their `created_at` timestamp.
INGEST_SOURCE_LEGACY_UNKNOWN: Final[str] = "legacy_unknown"

INGEST_SOURCE_KINDS: Final[frozenset[str]] = frozenset({
    INGEST_SOURCE_FILESYSTEM,
    INGEST_SOURCE_GIT,
    INGEST_SOURCE_PYTHON_AST,
    INGEST_SOURCE_MCP_REMEMBER,
    INGEST_SOURCE_CLI_REMEMBER,
    INGEST_SOURCE_TRANSCRIPT,
    INGEST_SOURCE_FEEDBACK_LOOP_SYNTHESIS,
    INGEST_SOURCE_CLAUDE_MEMORY,
    INGEST_SOURCE_LEGACY_UNKNOWN,
})

# --- Onboard-session states ---
# A polymorphic onboard handshake passes through exactly two persisted
# states: `pending` after `start_onboard_session` records the scanner
# candidates, `completed` after the host's classifications have been
# accepted and beliefs inserted. No `aborted` state in v1.0 — abandoned
# sessions are simply garbage-collected later by id and timestamp.
ONBOARD_STATE_PENDING: Final[str] = "pending"
ONBOARD_STATE_COMPLETED: Final[str] = "completed"

ONBOARD_STATES: Final[frozenset[str]] = frozenset({
    ONBOARD_STATE_PENDING,
    ONBOARD_STATE_COMPLETED,
})


# --- Core admission gate batches (#1638) ---
# Where a classifier batch was emitted: the session-end Stop continuation
# or the `aelf doctor` backlog drain. `core_gate_batches.origin` holds a
# CHECK over exactly this set.
CORE_GATE_ORIGIN_SESSION_END: Final[str] = "session_end"
CORE_GATE_ORIGIN_DOCTOR: Final[str] = "doctor"

CORE_GATE_ORIGINS: Final[frozenset[str]] = frozenset({
    CORE_GATE_ORIGIN_SESSION_END,
    CORE_GATE_ORIGIN_DOCTOR,
})


# --- Belief scope (visibility category, v3.0 #688) ---
# Scope controls which peer DBs may read a belief through the federation
# overlay. Distinct from scope_id (#204), which tags provenance (which
# DB wrote the row). Wire-format strings; do not rename without a migration.
BELIEF_SCOPE_PROJECT: Final[str] = "project"
"""Default. Visible only within the owning DB. Not surfaced to peers."""
BELIEF_SCOPE_GLOBAL: Final[str] = "global"
"""Visible to any peer DB that depends on the owning DB."""
BELIEF_SCOPE_USER: Final[str] = "user"
"""User-scope row (shared user lock store; not surfaced to peer DBs)."""

# shared:<name> is open-ended; no constant defined for the name part.
# Validation via BELIEF_SCOPE_RE below.

BELIEF_SCOPE_RE: Final[re.Pattern[str]] = re.compile(
    r"^project$|^global$|^user$|^shared:[a-z0-9_-]+$"
)
"""Compiled regex for write-time scope validation.

Valid values: 'project', 'global', 'user', 'shared:<name>' where <name>
matches ``[a-z0-9_-]+``. Invalid values must raise ``ValueError`` at write
time.
"""


def validate_belief_scope(scope: str) -> None:
    """Raise ValueError if scope is not a valid belief scope string."""
    if not BELIEF_SCOPE_RE.match(scope):
        raise ValueError(
            f"invalid belief scope {scope!r}; must match "
            r"^project$|^global$|^user$|^shared:[a-z0-9_-]+$"
        )


@dataclass
class Belief:
    """A unit of memory with Bayesian confidence and lock state.

    Fields: id, content, content_hash, alpha, beta, type, lock_level,
    locked_at, lock_expires_at, created_at, last_retrieved_at, session_id, origin.

    `session_id` (v1.2+) tags the belief with the ingest session that
    inserted it. Optional: ingest paths that don't open a session
    leave it None and downstream session-coherent retrieval simply
    does not fire on those rows.

    `origin` (v1.2+) is the provenance tier for the contradiction
    tie-breaker. Defaults to `unknown` for forward compatibility with
    v1.0/v1.1 stores; first-startup migration backfills locked beliefs
    to `user_stated`. A correction belief keeps `unknown` (#2013). New
    inserts should pass an explicit value (scanner: `agent_inferred`;
    lock: `user_stated`).

    `valid_to` (v2.1 #548) is the soft-delete timestamp for wonder GC.
    NULL = active. Non-NULL = GC'd by `wonder_gc`; the belief is excluded
    from retrieval once set. Only speculative phantoms are GC-eligible.

    `scope` (v3.0 #688) is the visibility category for federation. One
    of 'project' (local-only, default), 'global' (any dependent peer),
    or 'shared:<name>' (named peer group). Validated at write time by
    `validate_belief_scope`; invalid values raise ``ValueError``.

    `project_context` (v3.2 #858) is the retrieval scope tag. Per ADR
    0003 (#970) the convention is **repo identity** (the
    `<repo-root-basename>-<hash>` token from `db_paths.repo_identity`),
    auto-stamped on write for project-scope, non-user-locked beliefs.
    Default '' means "cross-context — visible regardless of active project
    context"; L0 user-locked truths and federation-shared rows keep ''.
    Distinct from `scope` (federation visibility): `project_context`
    filters retrieval against the active in-process context resolved by
    `db_paths.active_project_context()` (opt-in via
    `AELFRICE_PROJECT_CONTEXT`), whereas `scope` controls whether peer DBs
    may surface the row.

    `last_confirmed_at` (v3.5 #936) is an ISO timestamp set by
    `aelf review --apply` when the user marks a belief `keep`. NULL
    means the belief has never been explicitly confirmed through the
    review workflow. The review candidate sorter treats NULL as the
    oldest possible timestamp so unreviewed beliefs surface first.

    `lock_tier` (v3.8 #1016-B) is the layered-lock tier — 'frozen'
    (always injected verbatim) or 'reference' (bounded, manifest-only).
    Only meaningful when `lock_level == LOCK_USER`. Defaults to 'frozen'
    so every existing lock keeps its pre-#1016 always-verbatim behaviour
    until the user opts a lock down to 'reference'.

    `lock_expires_at` (#1314) is the time-boxed lock's absolute UTC
    expiry, ISO-8601. NULL means no expiry — the permanent lock that
    every pre-#1314 row migrates to, byte-identical in behaviour. Only
    meaningful when `lock_level == LOCK_USER`. It is never evaluated as
    a predicate: an idempotent sweep at store open flips due rows to
    `lock_level='none'`, so every existing `lock_level` read stays
    correct without becoming `now`-aware. The column is *retained*
    after that flip as the audit trace of why the belief is unlocked,
    which is why a non-NULL value does not imply "still locked".

    `lock_trigger` (#2043, IB-29) is an optional JSON blob describing a
    prompt-word and/or next-action trigger for this lock. NULL means
    unconditional (always injected when locked). Non-NULL restricts the
    lock to fire only when its trigger matches; approved by the user
    before it is written here.

    `lock_project` (#1959) is an optional JSON blob describing a project
    name or path-prefix filter for user-scope locks. NULL means global
    (injected in every repository). Non-NULL restricts injection to
    sessions whose project matches.

    `agent_type` (#1964) is the subagent type (e.g. ``Explore``, ``research``)
    that produced this belief via a ``SubagentStop`` / subagent-report hook,
    or NULL for beliefs from all other ingest paths.
    """

    id: str
    content: str
    content_hash: str
    alpha: float
    beta: float
    type: str
    lock_level: str
    locked_at: str | None
    created_at: str
    last_retrieved_at: str | None
    session_id: str | None = None
    origin: str = ORIGIN_UNKNOWN
    corroboration_count: int = 0
    retention_class: str = RETENTION_UNKNOWN
    valid_to: str | None = None
    scope: str = BELIEF_SCOPE_PROJECT
    project_context: str = ""
    last_confirmed_at: str | None = None
    lock_tier: str = DEFAULT_LOCK_TIER
    lock_expires_at: str | None = None
    lock_trigger: str | None = None
    lock_project: str | None = None
    agent_type: str | None = None


ANCHOR_TEXT_MAX_LEN: Final[int] = 1000
"""Soft cap on edge anchor_text. Real anchor text is short prose
(20-200 chars). Cap protects against pathological writes; callers
truncate with a warning rather than reject."""


@dataclass
class Edge:
    """A typed, weighted directed link between two beliefs.

    `anchor_text` is the citing belief's own phrasing of the
    relationship (e.g. "the WAL discussion" on a CITES edge). Set
    by ingest paths that have access to source prose at edge-
    creation time; left None on programmatic / bulk inserts.
    Truncated to ANCHOR_TEXT_MAX_LEN characters on construction.

    `writer` is the `edges.writer` mark (`EDGE_WRITER_ONBOARD` or None).
    """

    src: str
    dst: str
    type: str
    weight: float
    anchor_text: str | None = None
    writer: str | None = None

    def __post_init__(self) -> None:
        if self.anchor_text is not None and len(self.anchor_text) > ANCHOR_TEXT_MAX_LEN:
            self.anchor_text = self.anchor_text[:ANCHOR_TEXT_MAX_LEN]


@dataclass
class OnboardSession:
    """One polymorphic-onboard handshake row.

    `candidates_json` is the JSON-serialized list of scanner candidates
    awaiting host classification. Stored as a blob (rather than a
    side-table) because the candidate list is read/written exactly once
    per session and never queried by field — JSON keeps the schema
    minimal without imposing a second table.
    """

    session_id: str
    repo_path: str
    state: str
    candidates_json: str
    created_at: str
    completed_at: str | None
    #: JSON list of the `[src, dst]` pairs this session handed out for
    #: edge labeling. None on a row written before the column existed,
    #: which hands out no pair.
    pairs_json: str | None = None


@dataclass(frozen=True)
class CoreGateBatchItem:
    """One snippet of a core-gate classifier batch (#1638).

    `index` is the number the prompt shows the model, and the number its
    reply labels. `content_hash` is the belief's `beliefs.content_hash`
    column at emit time: the label is cached under that hash, so a belief
    whose content changes afterwards is unlabeled under its new hash.
    """

    index: int
    belief_id: str
    content_hash: str


@dataclass(frozen=True)
class CoreGateBatch:
    """One `core_gate_batches` row (#1638).

    A batch is emitted once, labeled by the host's model, and accepted at
    most once. `accepted_at` is None until then.
    """

    batch_id: str
    classifier_version: str
    origin: str
    session_id: str | None
    items: tuple[CoreGateBatchItem, ...]
    created_at: str
    accepted_at: str | None


@dataclass(frozen=True)
class EdgeLogEntry:
    """One `edge_log` row recording a candidate or marker relation (#2027)."""

    src: str
    dst: str
    type: str
    weight: float
    anchor_text: str | None
    writer: str | None
    applied: bool
    created_at: str


@dataclass(frozen=True)
class SupportEvidence:
    """One `belief_support_evidence` row (#1650).

    A SUPPORTS match from `supporter_id` to one sentence of `target_id`.
    `applied` is False for a match that was logged without writing an
    edge. `target_sentence_index` indexes
    `ingest.stored_sentences(target.content)`.
    """

    supporter_id: str
    target_id: str
    kind: str
    target_sentence_index: int
    supporter_session_id: str | None
    supporter_ingest_log_id: str | None
    matched_span: str
    applied: bool
    created_at: str


@dataclass
class FeedbackEvent:
    """One row in the feedback_history audit log.

    Recorded for every successful apply_feedback call so the project's
    feedback regime can be characterized after the fact. Closes the v2.0
    gap where the audit table only logged ignored/superseded events.
    """

    id: int
    belief_id: str
    valence: float
    source: str
    created_at: str


@dataclass
class Session:
    """Session identifier produced by MemoryStore.create_session.

    Persisted since v1.2.0 in a real `sessions` table: `create_session`
    / `complete_session` write and update rows rather than acting as
    no-op stubs. Fields mirror the table 1:1 and give academic-suite
    benchmark adapters that group ingest calls by session_id
    (LongMemEval, LoCoMo, MAB, StructMemEval, AMA-Bench) a stable
    handle to pass through; `telemetry.py`'s per-session duration calc
    reads this same table via `get_session`.
    """

    id: str
    started_at: str
    completed_at: str | None
    model: str | None
    project_context: str | None


@dataclass(frozen=True)
class Phantom:
    """Wonder-generated speculative belief candidate (#389 scaffolding).

    `aelf wonder` produces these in-memory; they are NOT inserted into
    the store in v2.0. The integration sub-issue (#229 lane) wires
    insertion via `Belief(..., origin=ORIGIN_SPECULATIVE)` plus a
    `wonder_ingest` path, gc, and promotion trigger.

    Until then, `Phantom` is the wire-format the on-line wonder surface
    emits via `--emit-phantoms` JSON output. Downstream tooling can
    accumulate phantoms across sessions for offline review.
    """

    constituent_belief_ids: tuple[str, ...]
    generator: str
    content: str
    score: float


AUTO_WONDER_GENERATOR_FAMILY: Final[str] = "auto_wonder"
"""Generator family of the phantoms the automatic wonder pass writes (#1811).

A generator reads `auto_wonder:v1:<axis>:<claim sha8>`; `wonder_ingest`
records it in the phantom's `wonder_ingest` corroboration row. The pass was
measured on store copies by `benchmarks/wonder_auto_replay.py` and doesn't
run on its own."""


@dataclass(frozen=True)
class PhantomLifecycleCounts:
    """Snapshot of the phantom (speculative) belief lifecycle (#980).

    Produced by ``MemoryStore.count_phantom_lifecycle`` and surfaced by
    ``aelf status`` so phantom generation,
    promotion, and GC are observable rather than silent. The three counts
    partition every ``type='speculative'`` belief into mutually exclusive
    lifecycle states; ``latest`` is the ISO ``created_at`` of the most
    recent live phantom, or ``None`` when none exist.
    """

    active: int
    promoted: int
    retired: int
    latest: str | None


# --- Lock trigger proposals (#2043, IB-29) ---
TRIGGER_PROPOSAL_PENDING: Final[str] = "pending"
TRIGGER_PROPOSAL_APPROVED: Final[str] = "approved"
TRIGGER_PROPOSAL_REJECTED: Final[str] = "rejected"
TRIGGER_PROPOSAL_STATUSES: Final[frozenset[str]] = frozenset({
    TRIGGER_PROPOSAL_PENDING,
    TRIGGER_PROPOSAL_APPROVED,
    TRIGGER_PROPOSAL_REJECTED,
})


@dataclass(frozen=True)
class LockTriggerProposal:
    """A proposed lock trigger waiting for user approval (#2043, IB-29)."""

    id: str
    belief_id: str | None
    statement: str
    trigger_json: str
    proposed_by: str
    session_id: str | None
    created_at: str
    status: str = TRIGGER_PROPOSAL_PENDING
    resolved_at: str | None = None


CORROBORATION_EPISODE_GAP_SECONDS: Final[int] = 3600
"""Gap that separates two corroboration episodes (#1635).

A belief's corroboration count was read as independent re-assertion, but
a scripted replay gets a new session id every few seconds: one afternoon
of headless evaluation runs gave 67 beliefs 13 or 27 rows each, all
inside about 1.5 minutes, and every one reached `aelf core`. Sightings
closer together than this, measured to the millisecond, are one
episode, however many sessions they name. One hour of elapsed time, not a calendar day, which leaked bursts
that straddle midnight. The measured bursts spread over about 1.5
minutes, so an hour separates them with room to spare; a longer gap only
merges more real recurrence (on one store, measured read-only on
2026-09-29, core held 698 non-lock beliefs at 1 h, 685 at 24 h, and 670
at 72 h).

A belief's sightings are its `created_at` and the `ingested_at` of each
corroboration row. The transcript-ingest path stamps each with the turn's
own time, so a bulk backfill of old sessions keeps its real spread. A timestamp
that cannot be parsed is not a sighting.
"""

CORROBORATION_MIN_EPISODES: Final[int] = 2
"""Episodes a belief needs before its corroboration count is evidence (#1635).

Two: the belief was seen, and then seen again at least
`CORROBORATION_EPISODE_GAP_SECONDS` later. A belief born inside a burst
has one episode however many rows the burst wrote, so it does not
qualify. A belief that already existed and is then hit by one burst has
two, and does -- the operator accepted that residual case over a rule
that would also drop a belief re-asserted in one sitting days after it
was first said.
"""


CORE_MIN_POSTERIOR_FEEDBACK_EVENTS: Final[int] = 2
"""Posterior-moving feedback events the core posterior arm needs.

A belief's alpha and beta start at its type prior, not at Beta(1, 1).
`derive()` stamps the undeflated `TYPE_PRIORS` on user-sourced rows, so
a `factual` row lands at Beta(3, 1) and a `correction` at Beta(9, 0.5),
both above the posterior arm's mean and mass thresholds on insert. The
arm therefore counts evidence, not mass: it admits a belief only after
this many `feedback_history` rows that moved its posterior. A row
counts when its source is outside `store._NON_POSTERIOR_FEEDBACK_SOURCES`
(exposure-only and lifecycle-audit rows such as `user_retired`,
`user_restored`, `user_deleted`, and `clamp_ghosts`) and its valence is
non-zero (`apply_feedback` rejects zero valence, so a zero-valence row is
an audit record such as a lock expiry).

Counting events instead of subtracting the ingest prior's mass keeps the
rule correct when a belief's type changes after ingest, since the prior
it was born with is not stored.
"""


def episode_qualified_corroborations(corroboration_count: int, episodes: int) -> int:
    """A belief's corroboration count as the corroboration arm counts it.

    The arm counts a belief's corroboration rows only when they span
    `CORROBORATION_MIN_EPISODES` or more episodes (#1635). Below that, the
    rows are one burst and count as none, so this returns 0. Otherwise it
    returns `corroboration_count` unchanged.

    `episodes` is the belief's entry in `MemoryStore.corroboration_episodes`
    (0 when absent). The #1638 core admission gate compares this count, not
    the raw row count or the episode count, against its B threshold, so
    core has one definition of corroboration.
    """
    if episodes < CORROBORATION_MIN_EPISODES:
        return 0
    return corroboration_count

