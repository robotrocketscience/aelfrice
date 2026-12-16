"""Ingest pipeline: split a conversation turn into sentences,
classify each, and insert classified sentences as beliefs.

The signature is compatible with the lab adapters in `benchmarks/`:

    ingest_turn(store, text, source, session_id, created_at, source_id)

`session_id` is persisted on every belief inserted under the call
(v1.2+). `source_id` is still accepted for adapter parity but
remains unpersisted pending its own schema slot.

`ingest_jsonl` (v1.2+) reads a turns.jsonl file produced by the
transcript-logger hooks and ingests each line; consecutive turns
within a session get DERIVED_FROM edges so the conversation
structure is recoverable downstream by the v1.4.0 context rebuilder.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Final, NamedTuple, cast

from aelfrice.classification_core import INGEST_CLASSIFIER_VERSION, rule_set_hash
from aelfrice.derivation import (
    META_AGENT_TYPE,
    META_DERIVED_FROM,
    META_HOLED,
    META_PASTED,
    META_TURN_SHA,
    TURN_SHA_LEN,
)
from aelfrice.derivation_worker import WorkerResult, run_worker
from aelfrice.noise_filter import (
    PASTE_TAG_RE,
    cut_relay,
    paste_segments,
    speech_before_pastes,
)
from aelfrice.session_resolution import resolve_session_id
from aelfrice.models import (
    ANCHOR_TEXT_MAX_LEN,
    CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
    EDGE_DERIVED_FROM,
    INGEST_SOURCE_TRANSCRIPT,
    Edge,
)
from aelfrice.derivation import is_typed_by_user
from aelfrice.sentence_partition import (
    partition_sentences,
    stored_sentences as stored_sentences,
)
from aelfrice.store import MemoryStore
from aelfrice.used_memory_capture import is_used_memory_marker_line


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def ingest_turn(
    store: MemoryStore,
    text: str,
    source: str,
    session_id: str | None = None,
    created_at: str | None = None,
    source_id: str = "",  # noqa: ARG001
    *,
    bulk: bool = False,
) -> int:
    """Ingest a single conversation turn.

    Steps:
      1. Sentence-split via :func:`aelfrice.extraction.extract_sentences`.
      2. Classify each sentence via :func:`aelfrice.classification.classify_sentence`.
      3. Insert classifications with `persist=True` as beliefs.

    Idempotent on (source, sentence) pairs: re-ingesting the same turn
    resolves to the same belief id (sha256 of source + sentence) via a
    content-hash lookup in `insert_or_corroborate`, which corroborates
    the existing row instead of re-inserting it. Sentences whose
    classification returns `persist=False` (questions, empty text) are
    skipped.

    When `session_id` is provided it is written to `beliefs.session_id`
    on every newly inserted row (v1.2+). Calls without a session leave
    the column NULL — downstream session-coherent retrieval skips
    NULL rows, no false positives on legacy data.

    `source_id` is still accepted for adapter parity but is not yet
    persisted.

    `bulk` (v1.6+, keyword-only) is now a no-op (kept for API parity).
    Under #264 the entry point no longer owns dedup-or-corroborate
    decisions — every raw sentence appends a row to `ingest_log` and
    the derivation worker handles canonical-belief insert vs
    corroborate via `insert_or_corroborate`. The pre-#264 bulk
    fast-path that suppressed `record_corroboration` on duplicates is
    gone; both `bulk=True` and `bulk=False` now produce identical
    audit-table state. The keyword-only signature is preserved so
    existing batch callers do not need to change.

    Returns the number of beliefs inserted (or that would have been
    inserted if not already present).

    When the caller omits `session_id`, the helper
    :func:`aelfrice.session_resolution.resolve_session_id` reads
    ``$AELF_SESSION_ID`` as the inference fallback (#192 Q1.a). If
    neither is set, the call proceeds with a NULL session_id and
    emits a one-shot stderr warn keyed on the entry-point name.
    """
    return len(_ingest_turn_ids(
        store=store, text=text, source=source,
        session_id=resolve_session_id(session_id, surface_name="ingest_turn"),
        created_at=created_at,
        bulk=bulk,
    ))


@dataclass(frozen=True)
class TurnIngest:
    """Both readings of "what beliefs did this turn produce" (#1364).

    `inserted` — brand-new canonical rows only, deduped, in input order.
    This is the public count: `ingest_turn` returns its length, and that
    contract predates #264.

    `resolved` — one entry per belief-bearing sentence, in input order,
    naming the belief the sentence RESOLVED to whether it was newly
    inserted or corroborated onto an existing row. `None` where the
    sentence produced no belief.

    The two differ exactly when a turn corroborates, and conflating them
    is what made the inter-turn `DERIVED_FROM` chain skip such a turn:
    `inserted` is empty for a fully-corroborating turn, so the caller
    saw "no beliefs here" and linked across it, asserting a derivation
    the transcript does not support.

    `sources` pairs each `inserted` id, in the same order, with the
    `ingest_log` row that produced it (#1650), so a caller can check who
    typed it without searching `derived_belief_ids`.
    """

    inserted: list[str]
    resolved: list[str | None]
    sources: tuple[tuple[str, str], ...] = ()

    @property
    def head(self) -> str | None:
        """The last belief this turn resolved to, or None if it made none.

        The anchor for the next turn's `DERIVED_FROM` edge. Last
        *resolved*, not last *inserted* — that distinction is the whole
        of #1364.
        """
        for bid in reversed(self.resolved):
            if bid is not None:
                return bid
        return None




def turn_sha(text: str) -> str:
    """The fingerprint ingest stamps on a turn's rows as `raw_meta.turn_sha`.

    #1602 anchors each sentence to its turn with it. #1780 joins host
    transcript records to `ingest_log` rows through it.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:TURN_SHA_LEN]


def _ingest_turn_ids(
    store: MemoryStore,
    text: str,
    source: str,
    session_id: str | None = None,
    created_at: str | None = None,
    *,
    bulk: bool = False,
    role: str | None = None,
) -> list[str]:
    """Newly-inserted belief ids for one turn, deduped, in input order.

    **This is not the per-sentence list**, and the difference is
    load-bearing: a sentence that corroborates an existing belief
    contributes nothing here, so a turn that corroborates entirely
    returns `[]`. `ingest_turn` returns this list's length as its public
    count of newly-inserted beliefs, which is why the contract stays
    (#1364, operator ruling 2026-08-05).

    Callers that need "which belief did each sentence resolve to" —
    edge wiring, chain anchors — want `_ingest_turn` and its `resolved`
    / `head`, not this. Reading this list as per-sentence is the defect
    #1364 was filed for.
    """
    return _ingest_turn(
        store, text, source, session_id, created_at,
        bulk=bulk, role=role,
    ).inserted


def ingest_turn_result(  # noqa: PLR0913 -- public turn-ingest API signature preserved for callers
    store: MemoryStore,
    text: str,
    source: str,
    session_id: str | None = None,
    created_at: str | None = None,
    *,
    bulk: bool = False,
    role: str | None = None,
    agent_type: str | None = None,
) -> TurnIngest:
    """Public turn-ingest helper returning the full `TurnIngest` record."""
    return _ingest_turn(
        store,
        text,
        source,
        session_id,
        created_at,
        bulk=bulk,
        role=role,
        agent_type=agent_type,
    )


@dataclass(frozen=True)
class _TurnLogBatch:
    """Per-turn sentence partitions and shared metadata for log-row recording."""

    full_sentences: list[str]
    subfloor_between: list[list[str]]
    holed_sentences: list[str]
    pasted_only: set[str]
    raw_meta: dict[str, object]


def _build_turn_raw_meta(
    text: str,
    session_id: str | None,
    created_at: str | None,
    *,
    role: str | None,
    agent_type: str | None,
    keep_spans: bool,
) -> dict[str, object]:
    # #888: when the caller supplies a `role` (typically 'user' from
    # ingest_jsonl after the #785 assistant-row gate), stamp it on the
    # ingest_log row so `derive()` can read it from raw_meta and route
    # user-typed transcript text to the undeflated, user_transcript-
    # origin branch. Without the role tag every transcript row falls
    # into the scanner-origin agent_inferred path.
    raw_meta: dict[str, object] = {
        "call_site": CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
    }
    if role is not None:
        raw_meta["role"] = role
    if isinstance(agent_type, str) and agent_type.strip() and not keep_spans:
        raw_meta[META_AGENT_TYPE] = agent_type.strip()
    # #1602: fingerprint the whole turn so the worker can anchor each
    # sentence to the turn it came from rather than to the source label.
    # Only when the caller supplied both halves of the turn's identity: a
    # `ts` minted from the clock above would give a re-ingest of the same
    # turn a different anchor, which AC4/AC5 rule out.
    if session_id and created_at:
        raw_meta[META_TURN_SHA] = turn_sha(text)
    return raw_meta


def _execute_turn_transaction(
    store: MemoryStore,
    batch: _TurnLogBatch,
    *,
    source: str,
    session_id: str | None,
    ts: str,
) -> TurnIngest:
    full_sentences = batch.full_sentences
    subfloor_between = batch.subfloor_between
    holed_sentences = batch.holed_sentences
    pasted_only = batch.pasted_only
    raw_meta = batch.raw_meta
    rule_hash = rule_set_hash()

    # #1135: one write group per turn so crashes leave no unstamped orphans.
    with store.transaction():
        log_ids: list[str] = []
        for idx, sentence in enumerate(full_sentences):
            # #1354: carry the intra-turn DERIVED_FROM anchor on the log row itself,
            # under the same condition the edge loop below uses. Per-sentence copy:
            # `raw_meta` above is shared across the turn, and mutating it in place
            # would leak sentence i's predecessor onto every other row.
            row_meta = raw_meta
            between = subfloor_between[idx]
            if idx > 0 and between:
                row_meta = dict(raw_meta)
                row_meta[META_DERIVED_FROM] = {
                    "prior_text": full_sentences[idx - 1],
                    "anchor_text": " | ".join(between)[:ANCHOR_TEXT_MAX_LEN],
                }
            if holed_sentences[idx] != sentence:
                row_meta = {**row_meta, META_HOLED: holed_sentences[idx]}
            if sentence in pasted_only:
                row_meta = {**row_meta, META_PASTED: True}
            log_id = store.record_ingest(
                source_kind=INGEST_SOURCE_TRANSCRIPT,
                source_path=source,
                raw_text=sentence,
                session_id=session_id,
                ts=ts,
                raw_meta=row_meta,
                classifier_version=INGEST_CLASSIFIER_VERSION,
                rule_set_hash=rule_hash,
            )
            log_ids.append(log_id)

        worker_result = run_worker(store)
        log_belief_ids, inserted, sources = _resolve_turn_outcomes(
            store, log_ids, worker_result,
        )
        _wire_intra_turn_edges(store, log_belief_ids, subfloor_between)
        if inserted:
            _run_post_insert_passes(store, inserted)

    return TurnIngest(
        inserted=inserted, resolved=log_belief_ids, sources=tuple(sources),
    )


def _fallback_log_belief_id(store: MemoryStore, log_id: str) -> str | None:
    """Read the resolved belief id from an externally stamped log row."""
    entry = store.get_ingest_log_entry(log_id)
    if entry is None:
        return None
    ids = entry.get("derived_belief_ids") or []
    if isinstance(ids, list) and ids and isinstance(ids[0], str):
        return ids[0]
    return None


def _resolve_turn_outcomes(
    store: MemoryStore,
    log_ids: list[str],
    worker_result: WorkerResult,
) -> tuple[list[str | None], list[str], list[tuple[str, str]]]:
    log_belief_ids: list[str | None] = []
    inserted: list[str] = []
    sources: list[tuple[str, str]] = []
    seen: set[str] = set()
    for log_id in log_ids:
        outcome = worker_result.outcomes.get(log_id)
        if outcome is not None:
            bid, was_inserted = outcome
        else:
            # A sibling process stamped this row in the window between
            # record_ingest and our run_worker pass.
            was_inserted = False
            bid = _fallback_log_belief_id(store, log_id)
        log_belief_ids.append(bid)
        if bid is not None and was_inserted and bid not in seen:
            seen.add(bid)
            inserted.append(bid)
            sources.append((bid, log_id))
    return log_belief_ids, inserted, sources


def _wire_intra_turn_edges(
    store: MemoryStore,
    log_belief_ids: list[str | None],
    subfloor_between: list[list[str]],
) -> None:
    # #809: wire intra-turn DERIVED_FROM edges between consecutive
    # full-length beliefs separated by sub-floor clauses.
    for i in range(1, len(log_belief_ids)):
        between = subfloor_between[i]
        if not between:
            continue
        prior_bid = log_belief_ids[i - 1]
        curr_bid = log_belief_ids[i]
        if prior_bid is None or curr_bid is None or prior_bid == curr_bid:
            continue
        anchor = " | ".join(between)[:ANCHOR_TEXT_MAX_LEN]
        if store.get_edge(curr_bid, prior_bid, EDGE_DERIVED_FROM) is not None:
            continue
        store.insert_edge(Edge(
            src=curr_bid, dst=prior_bid,
            type=EDGE_DERIVED_FROM, weight=1.0,
            anchor_text=anchor,
        ))


def _run_post_insert_passes(store: MemoryStore, inserted: list[str]) -> None:
    # #988/#1000: optionally build the semantic-edge substrate at ingest.
    # Writes CONTRADICTS edges across the store for this turn's new beliefs
    # so the graph lanes (HRR-expand #981, BFS) are no longer inert on
    # benchmark corpora. Default-OFF (is_auto_relationship_detection_enabled):
    # when off, this branch is never entered and ingest is byte-identical to
    # today. Gated on `inserted` so corroboration-only turns skip the audit.
    # The CONTRADICTS build is incremental (delta-scoped, #1000): only pairs
    # touching at least one belief from `inserted` are evaluated, which is
    # provably equivalent to a full-store audit for discovering new edges
    # while avoiding the O(n²) re-scan of the whole store every turn.
    # #1299: the thresholds come from the same `[relationship_detector]`
    # section as the flag. Resolving both in one walk keeps the per-turn
    # `.aelfrice.toml` probe count identical to the flag-only version
    # (#1289/#1298 — this is a hot path; a second walk is not free).
    from aelfrice.relationship_detector import (
        resolve_ingest_relationship_config,
        write_semantic_edges,
    )

    auto_relationships, rel_config = resolve_ingest_relationship_config()
    if auto_relationships:
        write_semantic_edges(
            store,
            jaccard_min=rel_config.jaccard_min,
            residual_overlap_min=rel_config.residual_overlap_min,
            confidence_min=rel_config.confidence_min,
            max_candidate_pairs=rel_config.max_candidate_pairs,
            new_belief_ids=inserted,
        )

    # #1064: optionally chain this turn's new beliefs into the
    # per-session temporal spine (TEMPORAL_NEXT, src = successor,
    # dst = predecessor). Default-ON
    # (is_temporal_spine_write_enabled) since v4.0; when a user turns
    # it off, this branch is never entered. Gated on `inserted` so
    # corroboration-only turns skip the predecessor lookups.
    from aelfrice.temporal_spine import (
        is_temporal_spine_write_enabled,
        write_temporal_spine,
    )

    if is_temporal_spine_write_enabled():
        write_temporal_spine(store, new_belief_ids=inserted)


def _ingest_turn(  # noqa: PLR0913 -- internal entry point called directly by existing test suites
    store: MemoryStore,
    text: str,
    source: str,
    session_id: str | None = None,
    created_at: str | None = None,
    *,
    bulk: bool = False,  # noqa: ARG001
    role: str | None = None,
    parts: SpeechParts | None = None,
    agent_type: str | None = None,
) -> TurnIngest:
    """Ingest one turn; return both the inserted and the resolved views.

    Under #264 the entry point's job collapses to: split the turn into
    sentences, append one log row per sentence (unstamped), then invoke
    the derivation worker once at end-of-batch. The worker handles
    `derive()` + `insert_or_corroborate` + log-stamping.

    #809 adds a pattern-based subfloor filter: sentences matching
    `sentence_partition._looks_like_subfloor_noise` (code-fence prefix,
    header ending in `:`, bullet stub) do not become belief rows. When a sub-floor
    sentence sits between two full-length-belief sentences in the
    same turn, it attaches as `anchor_text` on an intra-turn
    DERIVED_FROM edge between the surrounding beliefs; unanchored
    sub-floor sentences are silently dropped.

    `parts` is the user record `text` was cut from. A sentence found only
    in one of its host-written pastes is logged with `META_PASTED`, so
    `derive()` gives it the agent prior (#1955). Without `parts`, every
    sentence reads as typed.
    """
    # #1874: only a sentence the user typed keeps its inline code and URLs, so
    # every other row, including agent_inferred ones, reads as it did before.
    keep_spans = is_typed_by_user(source, role)
    full_sentences, subfloor_between = partition_sentences(text, keep_spans=keep_spans)
    if not full_sentences:
        return TurnIngest(inserted=[], resolved=[])
    holed_sentences = (
        partition_sentences(text, keep_spans=False)[0] if keep_spans else full_sentences
    )

    ts = created_at or _now_utc_iso()
    pasted_only = _pasted_only_sentences(parts, keep_spans=keep_spans)
    raw_meta = _build_turn_raw_meta(
        text,
        session_id,
        created_at,
        role=role,
        agent_type=agent_type,
        keep_spans=keep_spans,
    )
    batch = _TurnLogBatch(
        full_sentences=full_sentences,
        subfloor_between=subfloor_between,
        holed_sentences=holed_sentences,
        pasted_only=pasted_only,
        raw_meta=raw_meta,
    )

    return _execute_turn_transaction(
        store, batch, source=source, session_id=session_id, ts=ts,
    )


@dataclass(frozen=True)
class IngestJsonlResult:
    """Aggregate counts from one ingest_jsonl run."""

    lines_read: int
    turns_ingested: int
    beliefs_inserted: int
    edges_inserted: int
    skipped_lines: int


def _normalize_jsonl_turn(obj: dict[str, object]) -> dict[str, str | None] | None:
    """Normalize one JSONL line to `{role, text, session_id, ts}` or None.

    Two shapes are recognised; everything else (compaction markers,
    file-history snapshots, tool results) returns None and is counted
    as skipped by the caller. None of the v2-shape Claude Code
    sub-fields are required to be present -- only `text` matters.

    Always preserves the literal `text` field; role flows through so
    `ingest_jsonl` can apply the #785 speaker-attribution gate;
    ts/session_id flow into the belief row when present.
    """
    # Shape 1: aelfrice transcript-logger turns.jsonl
    role = obj.get("role")
    text = obj.get("text")
    if isinstance(role, str) and isinstance(text, str) and text:
        sess = obj.get("session_id")
        ts = obj.get("ts")
        return {
            "role": role,
            "text": text,
            "session_id": sess if isinstance(sess, str) and sess else None,
            "ts": ts if isinstance(ts, str) else None,
        }
    # Shape 2: Claude Code internal session JSONL
    type_field = obj.get("type")
    if type_field not in ("user", "assistant"):
        return None
    msg = obj.get("message")
    if not isinstance(msg, dict):
        return None
    msg_typed = cast(dict[str, object], msg)
    content = msg_typed.get("content")
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        # v2 content array: [{"type":"text","text":"..."}, ...].
        # Concatenate every "text"-type chunk in order.
        parts: list[str] = []
        for chunk in cast(list[object], content):
            if not isinstance(chunk, dict):
                continue
            chunk_typed = cast(dict[str, object], chunk)
            if chunk_typed.get("type") != "text":
                continue
            t = chunk_typed.get("text")
            if isinstance(t, str) and t:
                parts.append(t)
        text = "\n".join(parts)
    else:
        return None
    if not isinstance(text, str) or not text:
        return None
    sess = obj.get("sessionId")
    ts = obj.get("timestamp")
    return {
        "role": cast(str, type_field),
        "text": text,
        "session_id": sess if isinstance(sess, str) and sess else None,
        "ts": ts if isinstance(ts, str) else None,
    }




# An interactive shell prompt followed by a command. Shells print the short
# host name, with no dot, so an email address (a dotted domain) that opens a
# sentence is never a prompt:
#   fish  `user@host ~/dir (branch) [1]> cmd`
#   bash  `user@host:~/dir$ cmd`
#   zsh   `user@host dir % cmd`
_SHELL_PROMPT_RE: Final[re.Pattern[str]] = re.compile(
    r"^[\w.-]+@[\w-]+"
    r"(?::[~/][^\s>$#%]*| +[~/\w.-][^\s>$#%]*)"
    r"(?: +\([^()\n]*\))?(?: +\[\d+\])? *[>$#%](?: |$)",
)
# Lines that programs and the host print in a fixed form, never prose. Each
# alternative matches the whole line in that form, so a sentence that only
# opens like one ("Your branch is behind on reviews") stays.
_PASTED_OUTPUT_LINE_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:"
    # git status, hints, commit, merge and diffstat.
    r"On branch [^\s]+"
    r"|Your branch is (?:up to date with|ahead of|behind) '[^'\n]+'.*"
    r"|Your branch and '[^'\n]+' have diverged,"
    r"|Changes (?:not staged for commit|to be committed):"
    r"|Untracked files:"
    r"|Unmerged paths:"
    r"|\(use \"git [^\n]*"
    r"|no changes added to commit(?: \(use \"git [^\n]*)?"
    r"|nothing to commit(?:, working tree clean| \(use \"git [^\n]*)?"
    r"|nothing added to commit but untracked files present(?: \(use \"git [^\n]*)?"
    r"|(?:(?:modified|deleted|new file|renamed|both modified|both added): {2,}"
    r"|typechange: +)[^\s]+(?: -> [^\s]+)?"
    r"|\[[^\]\s]+ [0-9a-f]{7,40}\] .*"
    r"|\d+ files? changed(?:, \d+ insertions?\(\+\))?(?:, \d+ deletions?\(-\))?"
    r"|(?=[^\s|]*[./])[^\s|]+ +\| +\d+ ?[+\-]*"
    r"|Updating [0-9a-f]{7,}\.\.[0-9a-f]{7,}"
    r"|Fast-forward"
    r"|(?:create|delete) mode \d{6} [^\n]*"
    # The host's tool-count and timing lines.
    r"|Ran \d+ (?:shell )?commands?"
    r"|[✻✽✶✳✢] [^\s]+ for (?:\d+h )?(?:\d+m )?\d+s(?: · [^\n]*)?"
    # A shell's own error line.
    r"|(?:fish|bash|zsh|sh): (?:[^\n:]+: )?(?i:command not found|no such file or directory"
    r"|permission denied|unknown command|unsupported use|syntax error)[^\n]*"
    # A log line: an ISO timestamp, or a clock time followed by a column
    # gap or a level word. "10:30:00 is when we deploy" stays.
    r"|\[?\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[^\n]*"
    r"|\[?\d{1,2}:\d{2}:\d{2}(?:[.,]\d+)?\]?"
    r"(?:\t| {2,}| +(?:DEBUG|INFO|WARN|WARNING|ERROR|CRITICAL)\b)[^\n]*"
    r") *$",
)
# A column gap: a tab, or two or more spaces, after a character that does
# not end a sentence. Prose typed with two spaces after a period has none.
_COLUMN_GAP_RE: Final[re.Pattern[str]] = re.compile(r"[^\s.?!,;:](?:\t+| {2,})(?=\S)")
# The host's glyphs in front of a copied transcript line: the prompt marker
# and the reply bullet. What follows is judged on its own.
_HOST_GLYPH_RE: Final[re.Pattern[str]] = re.compile(r"^[❯⏺●⎿] +")
# Bare tokens with no sentence around them. Every pattern is linear: no two
# unbounded runs can trade characters.
_URL_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9+.-]*://[^\s]+$")
_PATH_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"^[~.]{0,2}/?[\w.+@-]+(?:/[\w.+@-]+)*/?$")
_FILE_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"^[\w+@-]*(?:\.[\w-]+)*\.[A-Za-z][A-Za-z0-9]{0,7}$")
_SLUG_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"^\w+(?:\+\w+){2,}$")


def _is_bare_token(s: str) -> bool:
    """A URL, a file path, a file name, or a `+`-joined slug, alone on a line.

    A path needs a sign that it is one: a leading `~`, `.` or `/`, a
    trailing `/`, or a file name as its last part. "and/or" and
    "read/write/execute" have none of them. A file name needs an extension
    that starts with a letter, so "e.g.", "Thanks." and "3.14" stay; "C++"
    and "x=1" are not paths, names or slugs.
    """
    if " " in s or "\t" in s:
        return False
    if _URL_TOKEN_RE.match(s) or _SLUG_TOKEN_RE.match(s):
        return True
    if "/" in s and _PATH_TOKEN_RE.match(s):
        last = s.rstrip("/").rsplit("/", 1)[-1]
        return s[0] in "~./" or s.endswith("/") or bool(_FILE_TOKEN_RE.match(last))
    return bool(_FILE_TOKEN_RE.match(s)) and not s.endswith(".")


def _is_pasted_output_line(line: str) -> bool:
    """True when a pasted line is program or host output, not prose."""
    s = _HOST_GLYPH_RE.sub("", line.strip())
    if not s:
        return False
    if _SHELL_PROMPT_RE.match(s) or _PASTED_OUTPUT_LINE_RE.match(s):
        return True
    if is_used_memory_marker_line(s):
        return True
    if _is_bare_token(s):
        return True
    return len(_COLUMN_GAP_RE.findall(s)) >= 2 and not s.endswith((".", "?", "!"))


def _pasted_prose(body: str) -> str:
    """The prose in a pasted block, with terminal and tool output removed.

    A block that opens with a shell prompt is a terminal transcript and goes
    whole: its command and the command's output are both machine text. In
    any other block, only lines in a fixed output format are dropped, so the
    prose around them stays (operator ruling, 2026-10-02, #1691).
    """
    lines = body.splitlines()
    first = next((ln.strip() for ln in lines if ln.strip()), "")
    if _SHELL_PROMPT_RE.match(first):
        return ""
    return "\n".join(ln for ln in lines if not _is_pasted_output_line(ln))


def _filter_pastes(text: str) -> str:
    """`text` with each pasted block reduced to its prose, in one pass.

    What counts as a paste is `noise_filter.paste_segments`, which the
    transcript logger's paste counts read too (#1955).
    """
    return "".join(
        text[s:e] if block < 0 else _pasted_prose(text[s:e])
        for block, s, e in paste_segments(text)
    )


# The `id` attribute of a paste tag, quoted or bare.
_PASTE_ID_RE: Final[re.Pattern[str]] = re.compile(
    r"""\bid\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+))""", re.IGNORECASE,
)


def _paste_tag_id(tag: str) -> str | None:
    m = _PASTE_ID_RE.search(tag)
    if m is None:
        return None
    return next((g for g in m.groups() if g), None)


def _host_blocks(text: str, segments: list[tuple[int, int, int]]) -> set[int]:
    """The paste blocks of `text` the host wrote: closed, one id on both tags.

    The host writes each collapsed paste with the same id on its opener and
    its closer (#1955). For the prior, a block counts as pasted only then.
    An unclosed block, one whose tags carry no id, and one whose closer
    names another id read as typed, so a tag the user types in a sentence
    never takes the words after it. `paste_segments` still reads every
    opener as a paste, and the logger's paste counts keep that rule.
    """
    tags = {m.start(): m for m in PASTE_TAG_RE.finditer(text)}
    openers = {m.end(): m for m in tags.values() if m.group(1) != "/"}
    first: dict[int, int] = {}
    last: dict[int, int] = {}
    for block, s, e in segments:
        if block >= 0:
            first.setdefault(block, s)
            last[block] = e
    out: set[int] = set()
    for block, s in first.items():
        opener = openers.get(s)
        closer = tags.get(last[block])
        # A block's last piece ends at a closer, or at the end of `text`.
        if opener is None or closer is None:
            continue
        pid = _paste_tag_id(opener.group(0))
        if pid is not None and pid == _paste_tag_id(closer.group(0)):
            out.add(block)
    return out


class SpeechParts(NamedTuple):
    """A user record's speech, split into what was typed and what was pasted.

    `speech` is what `_user_speech` returns. `pasted` holds the prose of
    each block the host wrote (`_host_blocks`), in order, and `typed` is
    the rest of `speech`. A block a nested opener splits is one entry, its
    pieces joined as `speech` joins them.
    """

    speech: str
    typed: str
    pasted: tuple[str, ...]


def _user_speech(text: str) -> str | None:
    """The part of a user record the user wrote, or None if there is none.

    The transcript logger drops a harness prompt whole before writing it
    (#747, #1371), but `ingest_jsonl` also reads logs other loggers wrote
    and the host's own session files. There a notice can follow a marker
    line, whitespace or the user's own words, and the per-sentence filter
    passes a report's plain sentences as the user's beliefs (#1649).

    The host's marker lines and `<system-reminder>` blocks are cut first,
    because the host puts them in front of real prompts. A record that then
    opens with a slash command's wrapper goes whole: the wrapper is
    followed by the command's expanded body, which is not the user's
    either. Otherwise every harness block is cut, closed or not, and what
    is left is the user's. An unclosed block is cut to the end of the
    record, since nothing marks where it would have ended. What is left
    still goes through the per-sentence filter in `_ingest_turn`, which
    drops a pasted tool glyph or shell line on its own sentence, without
    taking the user's other sentences in the record with it.

    Prose the user pasted (`<pasted_content>`) is kept, even when it quotes
    another session. The user picked it but didn't write it, so ingest
    stores each sentence found only in a paste with the agent prior
    (`_user_speech_parts`, `META_PASTED`, #1955). The host decides which
    pastes it wraps in these tags. A paste it leaves untagged is read as
    typed: quoted model prose with no wrapper cannot be told from the
    user's own by any deterministic test.
    Pasted terminal and tool output is not kept: before #1691 each line of
    a pasted `git status` became a belief (`_pasted_prose`).

    Relay text from other agents is cut first, and only where it opens the
    record, by the rule in `noise_filter.cut_relay`. The transcript logger
    writes the same cut, or the whole prompt when its gates would drop what
    the cut leaves, and ingest cuts that row the same way, so a record and the
    row logged for it give the same speech.
    A relay after the user's first word, or behind a marker or a reminder,
    stays. No cut is made that would make this function keep less of the rest
    than it keeps from the whole record, though a cut can keep more: a harness
    tag that opens inside the relay and never closes no longer takes the words
    after it. A relay opener with no closer still takes the record up to the
    first paste, the user's words in it included. Since the speech of a
    relay-opened record changes, so does its `user_turn_key`.
    """
    rest = speech_before_pastes(cut_relay(text))
    if rest is None:
        return None
    rest = _filter_pastes(rest).strip()
    return rest or None


def _user_speech_parts(text: str) -> SpeechParts | None:
    """`_user_speech`, with the typed text and each paste's prose kept apart.

    It cuts the record as `_user_speech` does, through `speech_before_pastes`
    and `paste_segments`, so `speech` equals `_user_speech(text)` and None
    comes back exactly when that is None. Only the blocks `_host_blocks`
    takes are pasted; the text of any other block is typed.
    """
    rest = speech_before_pastes(cut_relay(text))
    if rest is None:
        return None
    segments = paste_segments(rest)
    host = _host_blocks(rest, segments)
    pieces = [
        (block, rest[s:e] if block < 0 else _pasted_prose(rest[s:e]))
        for block, s, e in segments
    ]
    speech = "".join(piece for _, piece in pieces).strip()
    if not speech:
        return None
    return SpeechParts(
        speech=speech,
        typed="".join(piece for block, piece in pieces if block not in host),
        pasted=tuple(
            "".join(piece for block, piece in pieces if block == n)
            for n in sorted(host)
        ),
    )


def _pasted_only_sentences(
    parts: SpeechParts | None, *, keep_spans: bool,
) -> frozenset[str]:
    """The sentences a turn's pastes give that its typed text doesn't.

    Each part is split on its own, by the rule `_ingest_turn` splits the
    whole speech with. A sentence the user also typed stays typed. A
    sentence that runs across a paste's edge matches no sentence of a
    paste, so it reads as typed too.
    """
    if parts is None or not parts.pasted:
        return frozenset()
    from_pastes: set[str] = set()
    for block in parts.pasted:
        from_pastes.update(partition_sentences(block, keep_spans=keep_spans)[0])
    if not from_pastes:
        return frozenset()
    typed = partition_sentences(parts.typed, keep_spans=keep_spans)[0]
    return frozenset(from_pastes.difference(typed))


def user_turn_key(obj: dict[str, object]) -> tuple[str, str] | None:
    """`(session_id, turn_sha)` that ingest stamps for this user record (#1780).

    Takes one transcript record in either shape `ingest_jsonl` reads, and
    derives the key the same way: the record's text, cut to the user's
    speech, then fingerprinted. None when the record is not a user turn,
    has no session, or holds no user speech, because ingest stamps no
    `turn_sha` for such a record.
    """
    normalized = _normalize_jsonl_turn(obj)
    if normalized is None or normalized["role"] != "user":
        return None
    session_id = normalized["session_id"]
    text = normalized["text"]
    if not session_id or not text:
        return None
    speech = _user_speech(text)
    if speech is None:
        return None
    return session_id, turn_sha(speech)


def ingest_jsonl(
    store: MemoryStore,
    jsonl_path: Path | str,
    *,
    source_label: str = "transcript",
    inedible_root: Path | None = None,
) -> IngestJsonlResult:
    """Ingest a turns.jsonl produced by the transcript-logger hooks
    OR a Claude Code internal session JSONL from `~/.claude/projects/`.

    Auto-detects format on a per-line basis. Two shapes are handled:

      * transcript-logger turns.jsonl (aelfrice's own format from
        v1.2.0): `{"role": "user"|"assistant", "text": ...,
        "session_id": ..., "ts": ...}`.
      * Claude Code session JSONL (v1.x onwards): `{"type":
        "user"|"assistant", "message": {"role": ..., "content":
        ...}, "sessionId": ..., "timestamp": ..., "cwd": ...}`. The
        adapter pulls the text out of either a string `content` or
        the v2-shape `[{"type": "text", "text": ...}]` content
        array, falling back to the empty string when neither is
        usable (issue #115 — retroactive ingestion of historical
        Claude Code session logs).

    Within a session, consecutive user turns are linked with DERIVED_FROM
    edges from turn N+1's last belief back to turn N's last belief, with
    `anchor_text=None` (inter-turn anchor indexing dropped per #1953).
    Assistant-role lines are excluded from belief
    creation and edge-wiring by the #785 speaker-attribution gate, so
    edges bridge across any intervening assistant turns rather than
    linking strictly consecutive lines.

    Idempotency: ingest_turn dedupes per (source_label, sentence), so
    re-running on the same file produces zero new beliefs. Edge
    inserts are wrapped in a duplicate-PK guard for the same reason.

    Lines without role/text (compaction markers, file-history
    snapshots, tool-result entries, malformed), plus well-formed
    assistant-role lines excluded by the #785 speaker-attribution gate,
    are counted under `skipped_lines` and ignored without raising. So is
    a session-log record from a headless host session (#1634) --
    `entrypoint` of `sdk-cli`, `sdk-ts`, or `sdk-py` -- unless capture is
    on (`AELFRICE_CAPTURE_PRINT_MODE`, or `[ingest] capture_print_mode`).

    With `AELFRICE_LOG_REWORDED_SUPPORT` or `[ingest] log_reworded_support`
    on (default off), each user turn's new beliefs are matched against
    non-user beliefs from other sessions after the turn commits, and
    each reworded restatement is logged with applied=0 (#1650,
    `aelfrice.supports_log`). Nothing is applied, and a failure in that
    pass never fails or rolls back ingest.
    """
    result, _, _, _ = ingest_jsonl_with_counts(
        store, jsonl_path, source_label=source_label,
        inedible_root=inedible_root,
    )
    return result


@dataclass(frozen=True)
class JsonlUserTurn:
    """One eligible user-side turn parsed from a transcript JSONL line."""

    speech: str
    role: str
    session_id: str | None
    ts: str | None
    parts: SpeechParts | None = None


def _decode_jsonl_dict(raw: str) -> dict[str, object] | None:
    line = raw.strip()
    if not line:
        return None
    try:
        obj = json.loads(line)  # pyright: ignore[reportAny]
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    return cast(dict[str, object], obj)


def _parse_jsonl_user_turn(
    raw: str,
    *,
    capture_print_mode: bool | None,
) -> tuple[JsonlUserTurn | None, bool | None]:
    """Parse one raw JSONL line for ingest or read-only transcript scanning.

    Returns ``(turn, capture_print_mode)`` where ``turn`` is ``None`` when
    the line is empty, malformed, non-transcript, headless print-mode
    (when capture is off), harness/sidechain/compact-summary, assistant-role,
    or holds no user speech.
    """
    from aelfrice.print_mode import (
        is_print_mode_capture_enabled,
        is_print_mode_record,
    )

    obj_typed = _decode_jsonl_dict(raw)
    if obj_typed is None:
        return None, capture_print_mode
    # #1634: a record from a headless (print-mode) host session is
    # a scripted prompt, not a user's; skipped unless capture is
    # configured. Resolved once, on the first such record.
    if is_print_mode_record(obj_typed):
        if capture_print_mode is None:
            capture_print_mode = is_print_mode_capture_enabled()
        if not capture_print_mode:
            return None, capture_print_mode
    # #1649: host records that are not a person typing. A sidechain
    # record is a sub-agent's prompt or reply, `isMeta` marks harness
    # text (the transcript logger skips it too), and a compaction
    # summary is the model's own digest of the session.
    if (obj_typed.get("isSidechain") or obj_typed.get("isMeta")
            or obj_typed.get("isCompactSummary")):
        return None, capture_print_mode
    normalized = _normalize_jsonl_turn(obj_typed)
    if normalized is None:
        # compaction markers, file-history snapshots, tool
        # results, malformed -- not user/assistant text.
        return None, capture_print_mode
    role = normalized["role"]
    text = normalized["text"]
    # #785 §1 speaker-attribution gate: assistant-role rows are
    # read for normalization (so the rebuilder's transcript view
    # stays whole) but excluded from belief creation.
    if role == "assistant" or not isinstance(role, str) or not isinstance(text, str):
        return None, capture_print_mode
    # #1649: keep only what the user wrote. See `_user_speech`.
    speech = _user_speech(text)
    if speech is None:
        return None, capture_print_mode
    # #1955: the parts say which sentences came from a paste. They count only
    # when they give the same speech, so a caller that replaces `_user_speech`
    # gets every sentence read as typed.
    parts = _user_speech_parts(text)
    if parts is not None and parts.speech != speech:
        parts = None
    return (
        JsonlUserTurn(
            speech=speech,
            role=role,
            session_id=normalized["session_id"],
            ts=normalized["ts"],
            parts=parts,
        ),
        capture_print_mode,
    )


def iter_jsonl_user_turns(
    jsonl_path: Path | str,
    *,
    inedible_root: Path | None = None,
    encoding_errors: str = "replace",
) -> Iterator[JsonlUserTurn]:
    """Read-only iterator over eligible ``role == "user"`` turns in ``jsonl_path``.

    Performs zero store writes. Applies the same line normalization,
    inedible-path check, print-mode gate, harness/sidechain filter,
    speaker gate, and user-speech stripping as ``ingest_jsonl_with_counts``,
    additionally requiring ``turn.role == "user"``.
    """
    from aelfrice.inedible import is_inedible_path

    path = Path(jsonl_path)
    if not path.is_file():
        return
    if is_inedible_path(path, root=inedible_root):
        return
    capture_print_mode: bool | None = None
    with path.open("r", encoding="utf-8", errors=encoding_errors) as f:
        for raw in f:
            parsed, capture_print_mode = _parse_jsonl_user_turn(
                raw, capture_print_mode=capture_print_mode,
            )
            if parsed is None or parsed.role != "user":
                continue
            yield parsed


def _inter_turn_anchor_text(_prior_text: str) -> str | None:
    """Anchor text for inter-turn DERIVED_FROM edges (omitted since #1953)."""
    return None


def ingest_jsonl_with_counts(
    store: MemoryStore,
    jsonl_path: Path | str,
    *,
    source_label: str = "transcript",
    inedible_root: Path | None = None,
    encoding_errors: str = "strict",
) -> tuple[IngestJsonlResult, int, int, int]:
    """Ingest a JSONL transcript and also return per-sentence scan counts:
    `(result, beliefs_existing, beliefs_non_persisting, sentences_seen)`."""
    from aelfrice.inedible import is_inedible_path
    from aelfrice.supports_log import (
        is_reworded_support_log_enabled,
        is_user_reworded_support_log_enabled,
        log_reworded_support,
        log_user_reworded_support,
    )

    path = Path(jsonl_path)
    lines_read = 0
    turns_ingested = 0
    beliefs_inserted = 0
    beliefs_existing = 0
    beliefs_non_persisting = 0
    sentences_seen = 0
    edges_inserted = 0
    skipped = 0
    last_per_session: dict[str, tuple[str, str]] = {}
    # session_id -> (last_belief_id_resolved, last_turn_speech)
    capture_print_mode: bool | None = None
    log_support: bool | None = None
    log_user_support: bool | None = None

    if not path.is_file():
        return IngestJsonlResult(0, 0, 0, 0, 0), 0, 0, 0
    if is_inedible_path(path, root=inedible_root):
        # Privacy opt-out — file (or an ancestor directory) carries the
        # INEDIBLE marker, so it is excluded from the brain graph by
        # name. No content read, zero side effects on the store (#958).
        return IngestJsonlResult(0, 0, 0, 0, 0), 0, 0, 0

    with path.open("r", encoding="utf-8", errors=encoding_errors) as f:
        for raw in f:
            lines_read += 1
            parsed, capture_print_mode = _parse_jsonl_user_turn(
                raw, capture_print_mode=capture_print_mode,
            )
            if parsed is None:
                skipped += 1
                continue
            role = parsed.role
            speech = parsed.speech
            sess_str = parsed.session_id
            created_at = parsed.ts
            turn = _ingest_turn(
                store=store, text=speech, source=source_label,
                session_id=sess_str, created_at=created_at,
                role=role,
                parts=parsed.parts,
            )
            turns_ingested += 1
            new_count = len(turn.inserted)
            resolved_count = sum(1 for bid in turn.resolved if bid is not None)
            beliefs_inserted += new_count
            beliefs_existing += resolved_count - new_count
            beliefs_non_persisting += len(turn.resolved) - resolved_count
            sentences_seen += len(turn.resolved)
            # #1650: log reworded restatements by the sentences this user
            # turn inserted. The turn has committed, and the pass fails
            # open, so it never undoes the turn. Resolved once, on the
            # first user turn that inserts a belief.
            if turn.sources and role == "user":
                if log_support is None:
                    log_support = is_reworded_support_log_enabled()
                if log_support:
                    log_reworded_support(store, turn.sources)
                if log_user_support is None:
                    log_user_support = is_user_reworded_support_log_enabled()
                if log_user_support:
                    log_user_reworded_support(store, turn.sources)
            # #1364: the chain anchors on the last belief this turn
            # RESOLVED to, not the last it newly inserted. Those differ
            # exactly when the turn corroborates, and reading the
            # inserted list here is what made a fully-corroborating turn
            # return nothing, skip the `continue` below, and leave
            # `last_per_session` pointing at the turn before it — so the
            # next turn linked across it and claimed a derivation from a
            # turn that was not its predecessor.
            head_id = turn.head
            if head_id is None or sess_str is None:
                continue
            prior = last_per_session.get(sess_str)
            # #1636: a turn that repeats the one before it resolves to the
            # same head. `insert_edge` refuses the resulting self-loop and
            # reports it did, so it is not counted; the pointer still
            # advances below so the next turn links to this one.
            # #1953: omit anchor_text on inter-turn DERIVED_FROM edges (Writer 2);
            # intra-turn DERIVED_FROM (Writer 1) and typed edges (Writer 3) keep theirs.
            if prior is not None:
                prior_id, prior_text = prior
                edge = Edge(
                    src=head_id, dst=prior_id, type=EDGE_DERIVED_FROM,
                    weight=1.0, anchor_text=_inter_turn_anchor_text(prior_text),
                )
                if (
                    store.get_edge(edge.src, edge.dst, edge.type) is None
                    and store.insert_edge(edge)
                ):
                    edges_inserted += 1
            last_per_session[sess_str] = (head_id, speech)

    return (
        IngestJsonlResult(
            lines_read=lines_read,
            turns_ingested=turns_ingested,
            beliefs_inserted=beliefs_inserted,
            edges_inserted=edges_inserted,
            skipped_lines=skipped,
        ),
        beliefs_existing,
        beliefs_non_persisting,
        sentences_seen,
    )


@dataclass
class IngestJsonlBatchResult:
    """Aggregate counts from one ingest_jsonl_dir run.

    `files_ingested` is the count of files that contributed at least
    one ingestable line (including no-ingest files when the dir was
    walked but all lines were skipped). `files_skipped_age` is the
    count of files filtered out by `--since`. Per-file counts add up
    to the same totals `ingest_jsonl` would have produced if called
    per file.
    """

    files_walked: int
    files_ingested: int
    files_skipped_age: int
    lines_read: int
    turns_ingested: int
    beliefs_inserted: int
    edges_inserted: int
    skipped_lines: int
    files_skipped_inedible: int = 0


def ingest_jsonl_dir(
    store: MemoryStore,
    directory: Path | str,
    *,
    since: datetime | None = None,
    source_label: str = "transcript",
    pattern: str = "**/*.jsonl",
) -> IngestJsonlBatchResult:
    """Walk `directory` and ingest every JSONL file via `ingest_jsonl`.

    `since` filters out files whose mtime is before the cutoff (file
    mtime is the cheapest robust proxy for "this session was last
    appended after X" — Claude Code session JSONLs are
    append-only). `pattern` is the glob pattern relative to
    `directory`; default is recursive `**/*.jsonl`.

    Aggregates per-file counts; idempotent on re-run thanks to
    `ingest_jsonl`'s per-line dedup. Skips files that do not exist
    or cannot be stat'd without raising. Issue #115.
    """
    from aelfrice.inedible import is_inedible_path

    root = Path(directory)
    if not root.is_dir():
        return IngestJsonlBatchResult(0, 0, 0, 0, 0, 0, 0, 0)
    cutoff_ts = since.timestamp() if since is not None else None
    walked = 0
    ingested = 0
    skipped_age = 0
    skipped_inedible = 0
    lines_total = 0
    turns_total = 0
    beliefs_total = 0
    edges_total = 0
    skipped_lines_total = 0
    for path in sorted(root.glob(pattern)):
        if not path.is_file():
            continue
        walked += 1
        if is_inedible_path(path, root=root):
            skipped_inedible += 1
            continue
        if cutoff_ts is not None:
            try:
                mtime = path.stat().st_mtime
            except OSError:
                continue
            if mtime < cutoff_ts:
                skipped_age += 1
                continue
        result = ingest_jsonl(store, path, source_label=source_label)
        if result.lines_read > 0:
            ingested += 1
        lines_total += result.lines_read
        turns_total += result.turns_ingested
        beliefs_total += result.beliefs_inserted
        edges_total += result.edges_inserted
        skipped_lines_total += result.skipped_lines
    return IngestJsonlBatchResult(
        files_walked=walked,
        files_ingested=ingested,
        files_skipped_age=skipped_age,
        files_skipped_inedible=skipped_inedible,
        lines_read=lines_total,
        turns_ingested=turns_total,
        beliefs_inserted=beliefs_total,
        edges_inserted=edges_total,
        skipped_lines=skipped_lines_total,
    )
