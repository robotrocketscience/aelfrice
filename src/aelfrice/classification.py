"""Sentence classification: assign one of the four belief types and a
source-adjusted Beta prior.

v1.0 ships the synchronous regex/keyword fallback only. This is the
single classifier used in onboarding, CI, and any environment without a
host LLM. The polymorphic onboard handshake — where a host LLM
classifies sentences in its own context and returns results — lands in
v0.6.0, when there's actually a host present.

Aelfrice never imports the `anthropic` SDK at any point in v1.0
(pre-commit #7). Classification calls flow through the host's existing
LLM context via the polymorphic protocol, never via aelfrice's own
network calls.

Type priors (alpha, beta) are calibrated for user-sourced content. Non-
user sources (scanner extracts, document text, agent-inferred) get
deflated alpha so the feedback loop earns confidence rather than
inheriting it.

The four belief types correspond exactly to the v1.0 surface in
`models.py` — `factual`, `correction`, `preference`, `requirement`.
The richer agentmemory-v4 type catalog (DECISION, ASSUMPTION, ANALYSIS,
TODO etc.) is collapsed into `factual` here; v1.x can re-expand the
catalog if usage data justifies it.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import textwrap
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from importlib import resources as importlib_resources
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast

from aelfrice.classification_core import (
    INGEST_CLASSIFIER_VERSION,
    ClassificationResult,
    TYPE_PRIORS,
    USER_SOURCE,
    classify_sentence,
    get_source_adjusted_prior,
    rule_set_hash,
)
from aelfrice.models import (
    BELIEF_TYPES,
    CORROBORATION_SOURCE_FILESYSTEM_INGEST,
    EDGE_CONTRADICTS,
    EDGE_RELATES_TO,
    EDGE_SUPERSEDES,
    EDGE_SUPPORTS,
    EDGE_WRITER_ONBOARD,
    INGEST_SOURCE_FILESYSTEM,
    LOCK_NONE,
    ONBOARD_STATE_PENDING,
    Belief,
    Edge,
    OnboardSession,
)

if TYPE_CHECKING:
    from aelfrice.store import MemoryStore

# Re-exports for backward compatibility — `aelfrice.classification` was
# the historical entry point for these symbols. New code should import
# from `aelfrice.classification_core` directly (see #499).
__all__ = [
    "ClassificationResult",
    "TYPE_PRIORS",
    "USER_SOURCE",
    "classify_sentence",
    "get_source_adjusted_prior",
    "HostClassification",
    "HostEdgeLabel",
    "OnboardEstimate",
    "OnboardPair",
    "OnboardSentence",
    "PoolItem",
    "StartOnboardResult",
    "AcceptOnboardResult",
    "OnboardCheckResult",
    "start_onboard_session",
    "accept_classifications",
    "check_onboard_candidates",
    "onboard_estimate",
    "onboard_typing_prompt_hash",
    "select_candidate_pairs",
]

_ONBOARD_PROMPT_MARKER: Final[str] = (
    "You are classifying candidate sentences extracted from a code repo"
)


def onboard_typing_prompt_hash() -> str:
    """SHA-256 hex digest of the shipped step-4 host typing prompt (#2094)."""
    md_text = (
        importlib_resources.files("aelfrice")
        .joinpath("slash_commands", "onboard.md")
        .read_text(encoding="utf-8")
    )
    target = md_text
    for block in re.findall(r"```[^\n]*\n(.*?)```", md_text, flags=re.DOTALL):
        if _ONBOARD_PROMPT_MARKER in block:
            target = textwrap.dedent(block).strip()
            break
    return hashlib.sha256(target.encode("utf-8")).hexdigest()


# --- Polymorphic onboard handshake (v0.6.0) -----------------------------
#
# The host LLM is asked to classify scanner candidates in its own context
# (where it already has the surrounding repo context loaded), then hands
# the typed results back. Classifications produced this way carry
# `pending_classification=False` — they were typed by an actual LLM, not
# by the regex fallback.
#
# Three persisted states transit through onboard_sessions:
#
#   start_onboard_session(repo_path)
#       -> session_id + list of OnboardSentence(index, text, source)
#       -> row written with state=PENDING, candidates_json populated
#
#   accept_classifications(session_id, [HostClassification, ...])
#       -> beliefs inserted with refined types
#       -> row updated to state=COMPLETED, completed_at populated
#
# A full circular import with scanner is avoided by importing extractors
# lazily inside `start_onboard_session`; classification.py is imported by
# scanner.py at module-load, and the reverse import only happens when an
# onboard session is actually started.

_ONBOARD_SESSION_ID_BYTES: Final[int] = 12
_ONBOARD_BELIEF_ID_HEX_LEN: Final[int] = 16

#: Edge kinds the host labels, and the edge type each one is stored as.
#: `none` is a label (the pair was looked at and is unrelated) that
#: writes no edge. A replaces edge points from the replacing belief to
#: the replaced one, the SUPERSEDES direction (#1170).
ONBOARD_EDGE_KINDS: Final[dict[str, str | None]] = {
    "supports": EDGE_SUPPORTS,
    "contradicts": EDGE_CONTRADICTS,
    "replaces": EDGE_SUPERSEDES,
    "relates_to": EDGE_RELATES_TO,
    "none": None,
}
ONBOARD_EDGE_KIND_NEEDS_REASON: Final[str] = "relates_to"
ONBOARD_EDGE_WEIGHT: Final[float] = 1.0

#: Sentences per belief-typing subagent call (onboard.md step 3).
ONBOARD_TYPING_BATCH: Final[int] = 50
#: Candidate pairs per edge-labeling subagent call. A pair carries two
#: texts, so half the typing batch.
ONBOARD_EDGE_BATCH: Final[int] = 25

# Candidate pair rule (docs/user/COMMANDS.md, "Candidate pairs"). Two
# items pair when they come from the same source file or commit and
# share a rare term: a word of four or more letters or digits that at
# most `_RARE_TERM_MAX_DF` items of this onboard run contain. Each item
# joins at most `_MAX_PAIRS_PER_ITEM` pairs and a run hands out at most
# `_MAX_PAIRS` pairs; a re-run hands out the next unlabeled ones.
_TERM_RE: Final[re.Pattern[str]] = re.compile(r"[a-z0-9]{4,}")
_RARE_TERM_MAX_DF: Final[int] = 3
_MAX_PAIRS_PER_ITEM: Final[int] = 5
_MAX_PAIRS: Final[int] = 2000


@dataclass
class OnboardSentence:
    """One scanner candidate awaiting host classification.

    `index` is the position used by HostClassification to refer back; it
    is stable across the JSON round-trip in `onboard_sessions.candidates_json`.

    `commit_date` mirrors `scanner.SentenceCandidate.commit_date` (#1609):
    the ISO-8601 author date of the candidate's most recent touching
    commit, or `None` when the scanner found none. `accept_classifications`
    uses it as `belief.created_at` in place of the handshake completion
    time, matching what `scan_repo` already does for direct ingestion.
    """

    index: int
    text: str
    source: str
    commit_date: str | None = None


@dataclass(frozen=True)
class OnboardPair:
    """One candidate pair for the host to label with an edge kind.

    Each end is a sentence `index` from the session (an `int`) or the id
    of a belief already in the store (a `str`). The texts, sources, and
    optional ISO-8601 timestamps ride along so the labeler can verify
    whether chronology establishes `replaces` (#2096).
    """

    src: int | str
    dst: int | str
    src_text: str
    dst_text: str
    src_source: str | None = None
    dst_source: str | None = None
    src_date: str | None = None
    dst_date: str | None = None


@dataclass(frozen=True)
class OnboardEstimate:
    """What an onboard run would hand out, and the subagent calls it
    would take: one per typing batch and one per edge-labeling batch."""

    beliefs: int
    candidate_pairs: int
    belief_typing_calls: int
    edge_labeling_calls: int

    @property
    def subagent_calls(self) -> int:
        return self.belief_typing_calls + self.edge_labeling_calls

    def as_dict(self) -> dict[str, int]:
        return {**asdict(self), "subagent_calls": self.subagent_calls}


def onboard_estimate(n_beliefs: int, n_pairs: int) -> OnboardEstimate:
    return OnboardEstimate(
        beliefs=n_beliefs,
        candidate_pairs=n_pairs,
        belief_typing_calls=math.ceil(n_beliefs / ONBOARD_TYPING_BATCH),
        edge_labeling_calls=math.ceil(n_pairs / ONBOARD_EDGE_BATCH),
    )


@dataclass
class StartOnboardResult:
    """Output of `start_onboard_session`.

    `sentences` is what the host needs to classify, and `pairs` what it
    needs to label with an edge kind. `n_already_present` counts
    candidates that were dropped before the host saw them because
    a belief with the deterministic id already exists — re-running
    onboard on a tree the brain has already seen does not re-ask the
    host to classify the same content. `n_already_rejected` (#801)
    counts candidates the host previously rejected with persist=False;
    they sit in the rejection ledger and are bypassed unless the caller
    passes `force=True`.
    """

    session_id: str
    sentences: list[OnboardSentence]
    n_already_present: int
    n_already_rejected: int = 0
    pairs: list[OnboardPair] = field(default_factory=list[OnboardPair])

    @property
    def estimate(self) -> OnboardEstimate:
        return onboard_estimate(len(self.sentences), len(self.pairs))


@dataclass
class HostClassification:
    """One classification result from the host LLM, addressed by index.

    `persist` is the host's verdict: True to insert as a belief, False to
    drop (questions, meta-commentary, anything ephemeral). Mirrors the
    `persist` field on ClassificationResult so the regex-fallback and
    host-handshake paths share semantics.
    """

    index: int
    belief_type: str
    persist: bool
    model: str | None = None
    prompt: str | None = None


@dataclass
class HostEdgeLabel:
    """One edge label from the host for a candidate pair.

    `src` and `dst` are pair ends as `OnboardPair` gives them. `kind` is
    a key of `ONBOARD_EDGE_KINDS`. `reason` is required for relates_to
    and stored as the edge's anchor text.
    """

    src: int | str
    dst: int | str
    kind: str
    reason: str | None = None


@dataclass
class OnboardCheckResult:
    """Output of `check_onboard_candidates`.

    Read-only pre-scan: runs the three extractors and counts how many
    candidates would be filtered as already-present vs handed to the
    classifier, and how many candidate pairs would go to edge labeling,
    without writing an onboard_sessions row or inserting any beliefs.
    Lets callers decide whether re-onboard is worth the subagent calls
    before dispatching classification (#761).

    `n_already_rejected` (#801) counts candidates currently in the
    rejection ledger (host previously verdict persist=False); they are
    excluded from `n_new` unless the caller passes `force=True`.
    """

    n_already_present: int
    n_new: int
    repo_path: str
    n_already_rejected: int = 0
    n_candidate_pairs: int = 0

    @property
    def estimate(self) -> OnboardEstimate:
        return onboard_estimate(self.n_new, self.n_candidate_pairs)


@dataclass
class AcceptOnboardResult:
    """Output of `accept_classifications`.

    Mirrors `scanner.ScanResult` shape so callers can render either path
    uniformly. `edges_written` counts edges stored and `edges_none`
    pairs labeled `none`. Every other label is refused and counted once,
    under the first reason that applies, in this order:
    `edges_invalid` (an entry that is not an edge label, an unknown
    kind, or a `relates_to` with no reason),
    `edges_not_handed_out` (a pair this session did not hand out),
    `edges_duplicate` (a second label of one kind for one pair, in this
    accept or already in the ledger; a pair can carry several kinds), `edges_locked` (an end is a locked belief),
    and `edges_skipped` (an end names no stored belief, such as a
    dropped or unclassified sentence, or the edge row is already taken).
    A written edge, a `none`, and a label whose row another writer holds
    are recorded as labeled; any other refused pair is handed out again
    on the next run.
    """

    session_id: str
    inserted: int
    skipped_non_persisting: int
    skipped_existing: int
    skipped_unclassified: int
    edges_written: int = 0
    edges_none: int = 0
    edges_skipped: int = 0
    edges_invalid: int = 0
    edges_not_handed_out: int = 0
    edges_duplicate: int = 0
    edges_locked: int = 0


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _session_id_for(root: str, candidates_json: str, pairs_json: str, n: int) -> str:
    """The session id, from what the session hands out and `n`, the
    store's session count before it. The same store and corpus give the
    same id, so emit output repeats byte for byte, and a second emit on
    one store opens a second session."""
    blob = json.dumps([root, candidates_json, pairs_json, n])
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[: 2 * _ONBOARD_SESSION_ID_BYTES]


def _derive_belief_id(text: str, source: str) -> str:
    h = hashlib.sha256(f"{source}\x00{text}".encode("utf-8")).hexdigest()
    return h[:_ONBOARD_BELIEF_ID_HEX_LEN]


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _pair_key(text_a: str, text_b: str) -> str:
    return _hash_pair_key(_content_hash(text_a), _content_hash(text_b))


def _hash_pair_key(hash_a: str, hash_b: str) -> str:
    return ":".join(sorted((hash_a, hash_b)))


def _present_belief(store: "MemoryStore", text: str, bid: str) -> Belief | None:
    """The stored belief this candidate already is, or None.

    The store dedups on `content_hash`, and a belief keeps the id derived
    from the first source that ingested it, so a lookup by `bid` alone
    misses the same paragraph at a second path (a moved file, repeated
    boilerplate) and reported it as new on every re-onboard (#1615).

    Retired content counts as present (#1673). Capture never revives a
    retired belief (#1215), so offering its paragraph again only made the
    host classify it again on every run, to no effect.
    """
    found = store.get_belief(bid)
    if found is not None:
        return found
    return store.get_belief_by_content_hash(
        _content_hash(text), include_retired=True,
    )


def _parse_iso_timestamp(ts: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp into UTC for chronological pair comparison."""
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


@dataclass(frozen=True)
class PoolItem:
    """One pair end: a pending sentence (`ref` is its index) or a stored,
    unlocked, active belief from the same corpus (`ref` is its id)."""

    ref: int | str
    text: str
    source: str
    commit_date: str | None = None


@dataclass
class _Pool:
    pending: list[OnboardSentence]
    stored: list[PoolItem]
    n_already_present: int
    n_already_rejected: int


def _scan_pool(
    store: "MemoryStore",
    repo_path: Path,
    *,
    force: bool,
    with_recency: bool,
) -> _Pool:
    """Run the scanner extractors and sort every candidate into pending
    (to type), stored (already a belief), or rejected (#801 ledger)."""
    # Lazy import: scanner imports classification at module-load (it
    # calls `classify_sentence`); importing scanner at top-level here
    # would form a circular import. Doing it inside the function defers
    # resolution until the cycle is already broken.
    from aelfrice.noise_filter import NoiseConfig, is_noise
    from aelfrice.scanner import (
        _build_file_recency_map,  # pyright: ignore[reportPrivateUsage]
        extract_ast,
        extract_filesystem,
        extract_git_log,
        extract_transcripts,
    )

    # #1892: apply the same noise filter (built-in categories + .aelfrice.toml
    # [noise] rules) that scan_repo uses before counting or emitting candidates.
    noise_cfg = NoiseConfig.discover(repo_path)
    # #1609: mirror scan_repo's git-recency wiring so doc/ast candidates
    # carry commit_date too, not only git:commit:* ones (which the
    # extractor dates itself, recency map or not).
    recency = _build_file_recency_map(repo_path) if with_recency else None
    candidates = (
        extract_filesystem(repo_path, recency=recency)
        + extract_git_log(repo_path)
        + extract_ast(repo_path, recency=recency)
        + extract_transcripts(repo_path, recency=recency)
    )
    rejected_ids: set[str] = (
        set() if force else store.list_onboard_rejection_ids()
    )
    pool = _Pool(pending=[], stored=[], n_already_present=0, n_already_rejected=0)
    seen_stored: set[str] = set()
    for c in candidates:
        if is_noise(c.text, noise_cfg):
            continue
        bid = _derive_belief_id(c.text, c.source)
        present = _present_belief(store, c.text, bid)
        if present is not None:
            pool.n_already_present += 1
            # Locked beliefs are never relabeled, so they join no pair.
            if (
                present.lock_level == LOCK_NONE
                and present.valid_to is None
                and present.id not in seen_stored
            ):
                seen_stored.add(present.id)
                pool.stored.append(
                    PoolItem(
                        present.id,
                        present.content,
                        c.source,
                        commit_date=present.created_at or c.commit_date,
                    )
                )
            continue
        if bid in rejected_ids:
            pool.n_already_rejected += 1
            continue
        pool.pending.append(
            OnboardSentence(
                index=len(pool.pending),
                text=c.text,
                source=c.source,
                commit_date=c.commit_date,
            )
        )
    return pool


def _source_key(source: str) -> str:
    """The file or commit a scanner source names: `doc:<path>:p3` and
    `ast:<path>:func:f` reduce to `doc:<path>` and `ast:<path>`."""
    # Imported here: store_split loads the store, which this module
    # keeps off its import path.
    from aelfrice.store_split import file_source_rel

    rel = file_source_rel(source)
    return source if rel is None else f"{source.split(':', 1)[0]}:{rel}"


def _rare_terms_and_groups(
    items: list[PoolItem],
    hashes: list[str],
) -> tuple[list[list[str]], dict[str, list[int]]]:
    """Extract per-item rare terms and group item indices by source key."""
    terms = [frozenset(_TERM_RE.findall(it.text.lower())) for it in items]
    df: dict[str, int] = {}
    for ts in terms:
        for t in ts:
            df[t] = df.get(t, 0) + 1
    rare = [[t for t in ts if df[t] <= _RARE_TERM_MAX_DF] for ts in terms]
    groups: dict[str, list[int]] = {}
    for i, it in enumerate(items):
        groups.setdefault(_source_key(it.source), []).append(i)
    for key in groups:
        groups[key].sort(key=lambda i: hashes[i])
    return rare, groups


def _group_postings(
    members: list[int],
    rare: list[list[str]],
) -> dict[str, list[int]]:
    """Map each rare term in `members` to its member positions."""
    postings: dict[str, list[int]] = {}
    for x, i in enumerate(members):
        for t in rare[i]:
            postings.setdefault(t, []).append(x)
    return postings


def select_candidate_pairs(
    items: list[PoolItem], labeled: set[str]
) -> list[OnboardPair]:
    """The pairs to hand out for edge labeling, by the rule above.

    Deterministic: items are grouped by source key in sorted order and
    ordered by content hash within a group, and pairs are taken in that
    order. Pairs in `labeled` (by `_pair_key`) are left out before the
    caps apply.
    """
    hashes = [_content_hash(it.text) for it in items]
    rare, groups = _rare_terms_and_groups(items, hashes)
    per_item = [0] * len(items)
    pairs: list[OnboardPair] = []
    for key in sorted(groups):
        members = groups[key]
        # A rare term is in at most _RARE_TERM_MAX_DF items, so each
        # item's partners come from its terms' postings, not the group.
        postings = _group_postings(members, rare)
        for x, i in enumerate(members):
            later = sorted({y for t in rare[i] for y in postings[t] if y > x})
            for y in later:
                j = members[y]
                if len(pairs) >= _MAX_PAIRS:
                    return pairs
                if per_item[i] >= _MAX_PAIRS_PER_ITEM:
                    break
                if per_item[j] >= _MAX_PAIRS_PER_ITEM:
                    continue
                a, b = items[i], items[j]
                if hashes[i] == hashes[j] or _hash_pair_key(hashes[i], hashes[j]) in labeled:
                    continue
                dt_a = _parse_iso_timestamp(a.commit_date)
                dt_b = _parse_iso_timestamp(b.commit_date)
                if dt_a is not None and dt_b is not None and dt_b > dt_a:
                    src_item, dst_item = b, a
                else:
                    src_item, dst_item = a, b
                pairs.append(
                    OnboardPair(
                        src_item.ref,
                        dst_item.ref,
                        src_item.text,
                        dst_item.text,
                        src_source=src_item.source,
                        dst_source=dst_item.source,
                        src_date=src_item.commit_date,
                        dst_date=dst_item.commit_date,
                    )
                )
                per_item[i] += 1
                per_item[j] += 1
    return pairs


def _pool_pairs(store: "MemoryStore", pool: _Pool) -> list[OnboardPair]:
    items = [
        PoolItem(s.index, s.text, s.source, commit_date=s.commit_date)
        for s in pool.pending
    ] + pool.stored
    return select_candidate_pairs(items, store.list_onboard_pair_label_keys())


ONBOARD_PLAN_VERSION: Final[int] = 1


def _write_onboard_plan(
    plan_out: Path,
    *,
    recorded_root: str,
    force: bool,
    store: "MemoryStore",
    pool: _Pool,
    pairs: list[OnboardPair],
) -> None:
    payload = {
        "version": ONBOARD_PLAN_VERSION,
        "repo_path": recorded_root,
        "force": bool(force),
        "store_fingerprint": store.onboard_plan_fingerprint(),
        "n_already_present": pool.n_already_present,
        "n_already_rejected": pool.n_already_rejected,
        "sentences": [
            {
                "index": s.index,
                "text": s.text,
                "source": s.source,
                "commit_date": s.commit_date,
            }
            for s in pool.pending
        ],
        "pairs": [
            {
                "src": p.src,
                "dst": p.dst,
                "src_text": p.src_text,
                "dst_text": p.dst_text,
                "src_source": p.src_source,
                "dst_source": p.dst_source,
                "src_date": p.src_date,
                "dst_date": p.dst_date,
            }
            for p in pairs
        ],
    }
    plan_out.parent.mkdir(parents=True, exist_ok=True)
    plan_out.write_text(json.dumps(payload), encoding="utf-8")


def _parse_opt_str(value: Any) -> tuple[bool, str | None]:
    if value is None or isinstance(value, str):
        return True, value
    return False, None


def _parse_plan_header(
    data: dict[str, Any],
    *,
    store: "MemoryStore",
    recorded_root: str,
    force: bool,
) -> tuple[int, int, list[Any], list[Any]] | None:
    version = data.get("version")
    plan_force = data.get("force")
    if (
        isinstance(version, bool)
        or version != ONBOARD_PLAN_VERSION
        or data.get("repo_path") != recorded_root
        or not isinstance(plan_force, bool)
        or plan_force != bool(force)
        or data.get("store_fingerprint") != store.onboard_plan_fingerprint()
    ):
        return None
    n_present = data.get("n_already_present")
    n_rejected = data.get("n_already_rejected")
    raw_sentences = data.get("sentences")
    raw_pairs = data.get("pairs")
    if (
        isinstance(n_present, bool)
        or not isinstance(n_present, int)
        or n_present < 0
        or isinstance(n_rejected, bool)
        or not isinstance(n_rejected, int)
        or n_rejected < 0
        or not isinstance(raw_sentences, list)
        or not isinstance(raw_pairs, list)
    ):
        return None
    return (
        n_present,
        n_rejected,
        cast(list[Any], raw_sentences),
        cast(list[Any], raw_pairs),
    )


def _parse_plan_sentences(raw_sentences: list[Any]) -> list[OnboardSentence] | None:
    sentences: list[OnboardSentence] = []
    for item in raw_sentences:
        if not isinstance(item, dict):
            return None
        row = cast(dict[str, Any], item)
        idx = row.get("index")
        text = row.get("text")
        source = row.get("source")
        ok_date, commit_date = _parse_opt_str(row.get("commit_date"))
        if (
            isinstance(idx, bool)
            or not isinstance(idx, int)
            or idx < 0
            or not isinstance(text, str)
            or not isinstance(source, str)
            or not ok_date
        ):
            return None
        sentences.append(
            OnboardSentence(
                index=idx,
                text=text,
                source=source,
                commit_date=commit_date,
            )
        )
    return sentences


def _parse_plan_pairs(raw_pairs: list[Any]) -> list[OnboardPair] | None:
    pairs: list[OnboardPair] = []
    for item in raw_pairs:
        if not isinstance(item, dict):
            return None
        row = cast(dict[str, Any], item)
        src = row.get("src")
        dst = row.get("dst")
        src_text = row.get("src_text")
        dst_text = row.get("dst_text")
        if (
            isinstance(src, bool)
            or not isinstance(src, (int, str))
            or isinstance(dst, bool)
            or not isinstance(dst, (int, str))
            or not isinstance(src_text, str)
            or not isinstance(dst_text, str)
        ):
            return None
        ok_ss, src_source = _parse_opt_str(row.get("src_source"))
        ok_ds, dst_source = _parse_opt_str(row.get("dst_source"))
        ok_sd, src_date = _parse_opt_str(row.get("src_date"))
        ok_dd, dst_date = _parse_opt_str(row.get("dst_date"))
        if not (ok_ss and ok_ds and ok_sd and ok_dd):
            return None
        pairs.append(
            OnboardPair(
                src=src,
                dst=dst,
                src_text=src_text,
                dst_text=dst_text,
                src_source=src_source,
                dst_source=dst_source,
                src_date=src_date,
                dst_date=dst_date,
            )
        )
    return pairs


def _load_valid_onboard_plan(
    plan_file: Path,
    *,
    store: "MemoryStore",
    recorded_root: str,
    force: bool,
) -> tuple[list[OnboardSentence], list[OnboardPair], int, int] | None:
    try:
        raw = json.loads(plan_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    header = _parse_plan_header(
        cast(dict[str, Any], raw),
        store=store,
        recorded_root=recorded_root,
        force=force,
    )
    if header is None:
        return None
    n_present, n_rejected, raw_sentences, raw_pairs = header
    sentences = _parse_plan_sentences(raw_sentences)
    if sentences is None:
        return None
    pairs = _parse_plan_pairs(raw_pairs)
    if pairs is None:
        return None
    return sentences, pairs, n_present, n_rejected


def start_onboard_session(
    store: "MemoryStore",
    repo_path: Path,
    *,
    now: str | None = None,
    force: bool = False,
    plan_file: Path | None = None,
) -> StartOnboardResult:
    """Run the three scanner extractors against `repo_path`, filter out
    candidates the store already holds, by id or by content and retired
    beliefs included (see `_present_belief`), or that are in the
    rejection ledger when `force=False`, persist the rest
    as a pending onboard_sessions row, and return the payload the host
    should classify, with the candidate pairs it should label.

    Idempotent: re-calling against the same tree returns a fresh
    session_id whose `sentences` list excludes anything already present
    *and* anything the host previously rejected with persist=False,
    and whose `pairs` exclude every pair already labeled, `none`
    included. The host can answer with an empty list of
    classifications and the session will close cleanly.

    `force=True` (#801) bypasses the rejection ledger so previously
    rejected candidates are re-emitted for the host to re-classify.
    Already-present beliefs are still filtered: `force` only opts back
    in to noise the host already saw, not to duplicate-stored content.

    Raises `OSError`, before it scans or writes, when a relative
    `repo_path` can't be resolved because the current folder was
    removed or can't be searched (#1798).
    """
    # #1798: record the resolved folder, since a relative path such as
    # `.` names nothing once the shell that typed it is gone. The
    # extractors below still read `repo_path` as given. realpath raises
    # OSError for a relative path when the current folder was removed or
    # can't be searched, so that run records no session.
    recorded_root = os.path.realpath(repo_path)
    timestamp = now if now is not None else _utc_now_iso()
    loaded_plan = (
        _load_valid_onboard_plan(
            plan_file,
            store=store,
            recorded_root=recorded_root,
            force=force,
        )
        if plan_file is not None
        else None
    )
    if loaded_plan is not None:
        pending_sentences, pairs, n_already_present, n_already_rejected = loaded_plan
    else:
        pool = _scan_pool(store, repo_path, force=force, with_recency=True)
        pairs = _pool_pairs(store, pool)
        pending_sentences = pool.pending
        n_already_present = pool.n_already_present
        n_already_rejected = pool.n_already_rejected

    candidates_json = json.dumps(
        [
            {
                "index": s.index,
                "text": s.text,
                "source": s.source,
                "commit_date": s.commit_date,
            }
            for s in pending_sentences
        ]
    )
    pairs_json = json.dumps([[p.src, p.dst] for p in pairs])
    # Count and insert inside BEGIN IMMEDIATE so concurrent --emit-candidates
    # runs on one store cannot read the same session count and collide on
    # session_id (#2065).
    with store.transaction(immediate=True):
        n = store.count_onboard_sessions()
        session_id = _session_id_for(recorded_root, candidates_json, pairs_json, n)
        while store.get_onboard_session(session_id) is not None:
            n += 1
            session_id = _session_id_for(recorded_root, candidates_json, pairs_json, n)
        store.insert_onboard_session(
            OnboardSession(
                session_id=session_id,
                repo_path=recorded_root,
                state=ONBOARD_STATE_PENDING,
                candidates_json=candidates_json,
                created_at=timestamp,
                completed_at=None,
                pairs_json=pairs_json,
            )
        )
    return StartOnboardResult(
        session_id=session_id,
        sentences=pending_sentences,
        n_already_present=n_already_present,
        n_already_rejected=n_already_rejected,
        pairs=pairs,
    )


def check_onboard_candidates(
    store: "MemoryStore",
    repo_path: Path,
    *,
    force: bool = False,
    plan_out: Path | None = None,
) -> OnboardCheckResult:
    """Pre-scan a repo without persisting a session or inserting beliefs.

    Runs the same extractor, dedup, and pair selection as
    `start_onboard_session` but returns only counts. No
    `onboard_sessions` row is written and no beliefs are touched, so
    the call is side-effect free and safe to repeat.

    Surfaces the same `n_already_present` signal the polymorphic
    handshake exposes via `--emit-candidates`, but at the human-facing
    `aelf onboard <path> --check` entry — letting callers see what a
    re-onboard would do before paying the classification cost (#761).

    `n_already_rejected` (#801) reports candidates currently in the
    rejection ledger; they are excluded from `n_new` unless `force=True`.

    When `plan_out` is supplied (#2090), also writes the validated JSON
    candidate/pair snapshot for reuse by `--emit-candidates --yes --plan-file`
    while leaving the store untouched.
    """
    recorded_root = os.path.realpath(repo_path) if plan_out is not None else ""
    pool = _scan_pool(
        store,
        repo_path,
        force=force,
        with_recency=plan_out is not None,
    )
    pairs = _pool_pairs(store, pool)
    if plan_out is not None:
        _write_onboard_plan(
            plan_out,
            recorded_root=recorded_root,
            force=force,
            store=store,
            pool=pool,
            pairs=pairs,
        )
    return OnboardCheckResult(
        n_already_present=pool.n_already_present,
        n_new=len(pool.pending),
        repo_path=str(repo_path),
        n_already_rejected=pool.n_already_rejected,
        n_candidate_pairs=len(pairs),
    )


def _edge_label_valid(e: HostEdgeLabel) -> bool:
    """A known kind, with the reason `relates_to` requires."""
    if e.kind not in ONBOARD_EDGE_KINDS:
        return False
    return e.kind != ONBOARD_EDGE_KIND_NEEDS_REASON or bool((e.reason or "").strip())


@dataclass
class _EdgeCounts:
    written: int = 0
    none: int = 0
    skipped: int = 0
    invalid: int = 0
    not_handed_out: int = 0
    duplicate: int = 0
    locked: int = 0


def _handed_out(pairs_json: str | None) -> set[frozenset[int | str]]:
    """The unordered `{src, dst}` pairs a session handed out."""
    if not pairs_json:
        return set()
    return {frozenset(pair) for pair in json.loads(pairs_json)}


def _write_edge_labels(
    store: "MemoryStore",
    edges: list[HostEdgeLabel],
    handed_out: set[frozenset[int | str]],
    text_of_index: dict[int, str],
    belief_of_index: dict[int, str],
    timestamp: str,
) -> _EdgeCounts:
    """Store each acceptable edge label, marked as onboarding's, and
    record each written edge, `none`, or row another writer holds in
    the ledger. See
    `AcceptOnboardResult` for the refusals and their order."""
    n = _EdgeCounts()
    ledger: list[tuple[str, str]] = []
    labeled = store.list_onboard_pair_labels()
    # `labeled` catches a repeat by content; `seen` also catches one whose
    # end has no text to key on.
    seen: set[tuple[frozenset[int | str], str]] = set()
    ends: dict[int | str, tuple[str | None, Belief | None]] = {}

    def resolve(ref: int | str) -> tuple[str | None, Belief | None]:
        """(text, stored belief) of a pair end; either may be None. One
        lookup per end, however many pairs it is in."""
        if ref not in ends:
            if isinstance(ref, int):
                bid = belief_of_index.get(ref)
                ends[ref] = (text_of_index.get(ref), None if bid is None else store.get_belief(bid))
            else:
                b = store.get_belief(ref)
                ends[ref] = (None, None) if b is None else (b.content, b)
        return ends[ref]

    # One transaction: one commit for the batch, not one per edge.
    with store.transaction():
        for e in edges:
            refs = frozenset((e.src, e.dst))
            if not _edge_label_valid(e):
                n.invalid += 1
                continue
            if refs not in handed_out:
                n.not_handed_out += 1
                continue
            (src_text, src), (dst_text, dst) = resolve(e.src), resolve(e.dst)
            key = None if src_text is None or dst_text is None else _pair_key(src_text, dst_text)
            if (refs, e.kind) in seen or (key, e.kind) in labeled:
                n.duplicate += 1
                continue
            seen.add((refs, e.kind))
            if any(b is not None and b.lock_level != LOCK_NONE for b in (src, dst)):
                n.locked += 1
                continue
            edge_type = ONBOARD_EDGE_KINDS[e.kind]
            if edge_type is None:
                n.none += 1
            elif src is None or dst is None:
                # An end was never stored: the pair is handed out again.
                n.skipped += 1
                continue
            else:
                edge_src, edge_dst = (
                    (min(src.id, dst.id), max(src.id, dst.id))
                    if edge_type == EDGE_CONTRADICTS
                    else (src.id, dst.id)
                )
                if store.insert_edge(
                    Edge(
                        src=edge_src,
                        dst=edge_dst,
                        type=edge_type,
                        weight=ONBOARD_EDGE_WEIGHT,
                        anchor_text=e.reason if e.kind == ONBOARD_EDGE_KIND_NEEDS_REASON else None,
                        writer=EDGE_WRITER_ONBOARD,
                    )
                ):
                    n.written += 1
                else:
                    # Another writer, or an earlier label, holds this
                    # (src, dst, type) row. The pair is labeled all the same,
                    # so it is not handed out again.
                    n.skipped += 1
            if key is not None:
                ledger.append((key, e.kind))
                labeled.add((key, e.kind))
        store.record_onboard_pair_labels(ledger, timestamp)
    return n


def _index_valid_classifications(
    classifications: list[HostClassification],
    handed_indices: set[int],
) -> dict[int, HostClassification]:
    by_index: dict[int, HostClassification] = {}
    for c in classifications:
        idx_obj = cast(object, c.index)
        persist_obj = cast(object, c.persist)
        if isinstance(idx_obj, bool) or not isinstance(idx_obj, int) or idx_obj < 0:
            raise ValueError(f"invalid classification index: {c.index!r}")
        if not isinstance(persist_obj, bool):
            raise ValueError(f"invalid classification persist: {c.persist!r}")
        if idx_obj in by_index:
            raise ValueError(f"duplicate classification index: {idx_obj}")
        if idx_obj not in handed_indices:
            raise ValueError(f"unknown classification index: {idx_obj}")
        if c.model is not None and not isinstance(cast(object, c.model), str):
            raise ValueError(f"invalid classification model: {c.model!r}")
        if c.prompt is not None and not isinstance(cast(object, c.prompt), str):
            raise ValueError(f"invalid classification prompt: {c.prompt!r}")
        by_index[idx_obj] = c
    return by_index


def _resolve_prompt_hash(
    c: HostClassification,
    default_prompt_hash: str | None,
) -> tuple[str, str | None]:
    if c.prompt is not None and c.prompt.strip():
        return hashlib.sha256(c.prompt.encode("utf-8")).hexdigest(), default_prompt_hash
    if default_prompt_hash is None:
        default_prompt_hash = onboard_typing_prompt_hash()
    return default_prompt_hash, default_prompt_hash


def _derive_and_count_beliefs(
    store: "MemoryStore",
    persisting_log_ids: list[tuple[int, str]],
    ids_before: set[str],
) -> tuple[dict[int, str], int, int]:
    # Lazy import: derivation_worker -> derivation -> classification (this
    # module). Importing at module load forms a cycle.
    from aelfrice.derivation_worker import run_worker  # noqa: PLC0415

    belief_of_index: dict[int, str] = {}
    inserted = 0
    skipped_existing = 0
    if not persisting_log_ids:
        return belief_of_index, inserted, skipped_existing
    run_worker(store)
    for idx, log_id in persisting_log_ids:
        entry = store.get_ingest_log_entry(log_id)
        if entry is None:
            continue
        ids = entry.get("derived_belief_ids") or []
        if not isinstance(ids, list):
            continue
        for bid in ids:
            if not isinstance(bid, str):
                continue
            belief_of_index.setdefault(idx, bid)
            if bid in ids_before:
                skipped_existing += 1
            else:
                inserted += 1
                # Subsequent log rows that resolve to the same bid
                # in this batch should count as skipped_existing,
                # matching the pre-#264 per-iteration contract.
                ids_before.add(bid)
    return belief_of_index, inserted, skipped_existing


def accept_classifications(
    store: "MemoryStore",
    session_id: str,
    classifications: list[HostClassification],
    *,
    edges: list[HostEdgeLabel] | None = None,
    now: str | None = None,
) -> AcceptOnboardResult:
    """Apply host-provided classifications and edge labels to a pending
    onboard session.

    Insert one belief per (sentence, classification) pair where the host
    set `persist=True`. Beliefs land with `pending_classification=False`
    semantics — they were typed by an actual LLM, not the regex
    fallback. Sentences with no matching classification index are
    counted as `skipped_unclassified` (host chose to elide them).

    Then store each edge label as an edge of its kind's type, marked
    `EDGE_WRITER_ONBOARD` so the default readers skip it, and record
    each written edge and each `none` as labeled, so a re-run does not
    hand that pair out again.

    Raises ValueError, before any write, on:
    - unknown session_id
    - session already in COMPLETED state (re-accepting is rejected so
      callers can't double-insert by replaying a stale message)
    - any classification whose `belief_type` is not in BELIEF_TYPES
    - invalid `index`/`persist`, duplicate `index`, or an `index` the
      session never handed out

    A bad edge label is refused and counted, not raised, so one bad
    label does not discard the rest of the run.
    """
    edge_labels = edges or []
    session = store.get_onboard_session(session_id)
    if session is None:
        raise ValueError(f"unknown session: {session_id}")
    if session.state != ONBOARD_STATE_PENDING:
        raise ValueError(
            f"session not pending (state={session.state}): {session_id}"
        )
    for c in classifications:
        if c.belief_type not in BELIEF_TYPES:
            raise ValueError(f"unknown belief_type: {c.belief_type}")
    sentences_data = json.loads(session.candidates_json)
    handed_indices = {int(sd["index"]) for sd in sentences_data}
    by_index = _index_valid_classifications(classifications, handed_indices)

    timestamp = now if now is not None else _utc_now_iso()

    skipped_non_persisting = 0
    skipped_unclassified = 0

    # #264 slice 2: route through the derivation worker. Each persisting
    # sentence appends one ingest_log row carrying the host-decided
    # `override_belief_type` and the `call_site` for the corroboration
    # audit; one worker invocation at end-of-batch derives + writes
    # canonical beliefs and stamps the rows. Snapshot the canonical id
    # set so the post-worker count of newly-inserted beliefs matches the
    # pre-#264 contract.
    ids_before: set[str] = set(store.list_belief_ids())
    persisting_log_ids: list[tuple[int, str]] = []
    text_of_index: dict[int, str] = {}
    default_prompt_hash: str | None = None

    for sd in sentences_data:
        idx = int(sd["index"])
        text = str(sd["text"])
        source = str(sd["source"])
        text_of_index[idx] = text
        # #1609: older sessions persisted before commit_date was carried
        # in candidates_json have no such key at all — .get() rather than
        # sd["commit_date"] keeps those sessions loadable.
        commit_date = sd.get("commit_date")
        created_at = commit_date if commit_date else timestamp
        c = by_index.get(idx)
        if c is None:
            skipped_unclassified += 1
            continue
        if not c.persist:
            # #801: record the rejection so the next `aelf onboard` pass
            # filters this candidate out instead of re-classifying it.
            store.insert_onboard_rejection(
                _derive_belief_id(text, source), text, source, timestamp,
            )
            skipped_non_persisting += 1
            continue
        # #801: a persisted sentence may have been previously rejected
        # and surfaced again via --force. Drop the stale ledger entry so
        # the ledger only carries currently-rejected candidates.
        store.delete_onboard_rejection(_derive_belief_id(text, source))
        prompt_hash, default_prompt_hash = _resolve_prompt_hash(
            c, default_prompt_hash,
        )
        ingest_meta: dict[str, Any] = {
            "call_site": CORROBORATION_SOURCE_FILESYSTEM_INGEST,
            "override_belief_type": c.belief_type,
            "host_prompt_hash": prompt_hash,
        }
        if c.model is not None and c.model.strip():
            ingest_meta["host_model"] = c.model.strip()
        log_id = store.record_ingest(
            source_kind=INGEST_SOURCE_FILESYSTEM,
            source_path=source,
            raw_text=text,
            session_id=session_id,
            ts=created_at,
            raw_meta=ingest_meta,
            classifier_version=INGEST_CLASSIFIER_VERSION,
            rule_set_hash=rule_set_hash(),
        )
        persisting_log_ids.append((idx, log_id))

    belief_of_index, inserted, skipped_existing = _derive_and_count_beliefs(
        store, persisting_log_ids, ids_before,
    )

    n = _write_edge_labels(
        store, edge_labels, _handed_out(session.pairs_json),
        text_of_index, belief_of_index, timestamp,
    )
    store.complete_onboard_session(session_id, timestamp)
    return AcceptOnboardResult(
        session_id=session_id,
        inserted=inserted,
        skipped_non_persisting=skipped_non_persisting,
        skipped_existing=skipped_existing,
        skipped_unclassified=skipped_unclassified,
        edges_written=n.written,
        edges_none=n.none,
        edges_skipped=n.skipped,
        edges_invalid=n.invalid,
        edges_not_handed_out=n.not_handed_out,
        edges_duplicate=n.duplicate,
        edges_locked=n.locked,
    )
