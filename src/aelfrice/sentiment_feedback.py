"""Implicit sentiment-from-prose feedback (#193, v2.0 opt-in).

Reads each user prompt, regex-matches against 9 positive and
11 negative sentiment patterns, and emits a `SentimentSignal`.
The signal is split equally across the previous turn's retrieved
beliefs via `apply_sentiment_to_pending`, which calls
`feedback.apply_feedback` once per *live* pending belief id with 1/N of
the signal's magnitude — N being the live ids that are not user-locked,
since the #1168 floor refuses a posterior move on a lock. When every
live id is locked there is no such id, and N falls back to the live
count so the offered magnitudes still sum to one unit.

Design contract (spec: `docs/design/v2_sentiment_feedback.md`):

  * **Positive on, negative opt-in (#1647).** Measured on real prompts
    by two graders, positive fires were 95-98% precise and negative fires
    58-64%, then 62-74% on 34 graded held-out prompts after the patterns
    were tightened. The pre-registered bar was 70% on both graders, and
    one grader's 61.8% fell short. So positive signals
    apply by default, and negative signals only with
    `[feedback] sentiment_negative = true` or
    `AELFRICE_FEEDBACK_SENTIMENT_NEGATIVE=1`. A negative fire with the lane
    off is still recorded in the hook audit, which is what a later
    re-measurement reads. `[feedback] sentiment_from_prose = false` or
    `AELFRICE_FEEDBACK_SENTIMENT_FROM_PROSE=0` turns both off.
  * **Inbound only.** Pure regex over text the hook already receives.
    No outbound calls. No LLM. Deterministic.
  * **Length guard.** Prompts longer than `MAX_PROMPT_CHARS` (200) are
    assumed task content, not user feedback. `detect_sentiment` returns
    `None` for these so the regex bank does not match incidental phrases
    in long pastes.
  * **Pattern provenance.** 9 positive patterns (the ported 12 from the
    research-line `agentmemory/sentiment_feedback.py` per the v2.0
    ratification, narrowed by #2053 after R6 blind-graded measurement
    found `yes` at 6.7%, `yeah` at 6.7%, and `works` at 20.0% precision),
    and 11 negative patterns: the ported set, narrowed by
    #1647 after a two-grader measurement on real prompts found negative
    fires 58-64% precise. A bare "no" anywhere, "fix it" and "try again"
    mostly open a new instruction rather than judge the previous answer,
    so "no" now counts only when it opens the prompt, "wrong" only as a
    verdict, and the other two are gone. Those two counts and the length guard
    above are store-free figures: `benchmarks/published_constants.py`
    re-derives them by importing this module, and CI hard-fails if a
    pattern is added or dropped without this prose moving with it
    (#1469).
    <!-- derived: benchmarks/published_constants.py#sentiment_positive_patterns = 9 -->
    <!-- derived: benchmarks/published_constants.py#sentiment_negative_patterns = 11 -->
    <!-- derived: benchmarks/published_constants.py#sentiment_max_prompt_chars = 200 -->
    Two strong-amplifier subsets
    (STRONG_POSITIVE, STRONG_NEGATIVE) escalate `confidence` when the
    matched pattern carries higher signal-to-noise than the base set.
  * **Audit row source.** All apply_feedback calls from this module use
    `source = SENTIMENT_INFERRED_SOURCE` so the audit trail can split
    explicit-user feedback from sentiment-inferred feedback.
  * **Correction-frequency escalator.** `detect_correction_frequency`
    fires a stronger negative signal when >= CORRECTION_FREQ_THRESHOLD
    fraction of the recent N turns were corrections. Stateless beyond
    the caller-supplied window.

Distribution shape: `apply_sentiment_to_pending` splits the signal
equally across the live pending belief ids that can take it — each gets
`valence / N`, so one utterance is worth one unit of evidence in total
rather than one unit per belief (#1372 §13). Per-rank scaling remains
out of scope on the second half of the 2026-04-29 ratification —
"matches the research-line behavior; ranked distribution adds a knob
without an evidence-gate" — quoted in full because its first clause is
now the weaker one: the ported behaviour it named passed the *full*
valence to every pending id, and this function no longer does. The
evidence-gate clause is what survives #1372, and it is the one that was
load-bearing. The equal split is not a claim that the beliefs are
equally implicated, only a refusal to manufacture evidence in
proportion to pack size.

This module does NOT decide *when* to call into it. The hook layer is
responsible for: (a) checking the config flag, (b) resolving the
"previous turn's retrieved beliefs" set, and (c) calling
`apply_sentiment_to_pending`. That wiring is a separate concern; the
module surface here is pure.
"""
from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from aelfrice.feedback import (
    PROPAGATION_SOURCE_PREFIX,
    FeedbackResult,
    apply_feedback,
)
from aelfrice.models import EDGE_VALENCE, LOCK_USER, Belief
from aelfrice.store import MemoryStore

# --- Public constants ---------------------------------------------------

MAX_PROMPT_CHARS: Final[int] = 200
"""Prompts longer than this are assumed task content; detector returns None."""

SENTIMENT_INFERRED_SOURCE: Final[str] = "sentiment_inferred"
"""Source string written to feedback_history rows from this module."""

CONFIG_FEEDBACK_SECTION: Final[str] = "feedback"
CONFIG_SENTIMENT_KEY: Final[str] = "sentiment_from_prose"
ENV_SENTIMENT: Final[str] = "AELFRICE_FEEDBACK_SENTIMENT_FROM_PROSE"
CONFIG_SENTIMENT_NEGATIVE_KEY: Final[str] = "sentiment_negative"
ENV_SENTIMENT_NEGATIVE: Final[str] = "AELFRICE_FEEDBACK_SENTIMENT_NEGATIVE"
CONFIG_SENTIMENT_SPREAD_KEY: Final[str] = "sentiment_spread"
ENV_SENTIMENT_SPREAD: Final[str] = "AELFRICE_FEEDBACK_SENTIMENT_SPREAD"

# Minimum attenuated neighbor weight for 1-hop sentiment spread (matches
# propagate_valence's min_threshold so negligible links are skipped).
_SPREAD_MIN_WEIGHT: Final[float] = 0.05

# Openings of the harness records a prompt hook can receive (#1647).
# Relay blocks (`<teammate-message>`, `<agent-message>`,
# `<cross-session-message>`, `[Cross-session ... notice]`) share their
# single definition in `aelfrice.noise_filter` (`cut_relay` +
# `starts_with_relay_prefix`) with `ingest.py` (#1880).
_HARNESS_PROMPT_PREFIXES: Final[tuple[str, ...]] = (
    "<task-notification", "<command-", "<local-command-", "<bash-",
    "<system-reminder", "<user-prompt-submit-hook", "<tool-result",
    "<cross-session-message", "[SYSTEM NOTIFICATION",
)
# Fast pre-check so normal prompts ("ok", "yes", ...) never import noise_filter
# on the UserPromptSubmit skipped path (#1527).
_MAYBE_SCAFFOLDING_RE: Final[re.Pattern[str]] = re.compile(r"^[\s\ufeff]*[<[]")

POSITIVE: Final[str] = "positive"
NEGATIVE: Final[str] = "negative"

BASE_VALENCE: Final[float] = 1.0
"""Magnitude passed to apply_feedback for a base-pattern match."""

AMPLIFIED_VALENCE: Final[float] = 1.5
"""Magnitude for a strong-pattern match (50% boost over base)."""

ESCALATED_NEGATIVE_VALENCE: Final[float] = 2.0
"""Magnitude for a correction-frequency escalation. Doubles the base."""

CORRECTION_FREQ_THRESHOLD: Final[float] = 0.4
"""Fraction of recent turns that must be negative to fire the escalator."""

CORRECTION_FREQ_MIN_TURNS: Final[int] = 5
"""Minimum recent-turn count before the escalator can fire (avoids
firing on a 2-of-2 sample)."""

_ENV_TRUTHY: Final[frozenset[str]] = frozenset({"1", "true", "yes", "on"})
_ENV_FALSY: Final[frozenset[str]] = frozenset({"0", "false", "no", "off"})


# --- Pattern banks ------------------------------------------------------
# Word-boundary anchored, case-insensitive. Compiled once at import.
# Order matters only insofar as the first match wins; the strong subsets
# are checked separately so a base-set match still wins when the prompt
# does not also hit a strong pattern.

_CORRECT_PRAISE: Final[str] = (
    r"\b(?:that'?s|that is|this is|it'?s|it is|you'?re|you are)\s+correct\b"
    r"|^\s*correct[\s.!]*$"
)
r"""`correct` as a verdict, not as a verb.

A bare `\bcorrect\b` scored the corrective imperative "Correct the
import path in the hook." as strong-positive +1.5 — the inverse of the
signal the user sent, at the largest magnitude the lane emits (#1372).
Praise therefore requires an evaluative frame: a copula subject in
front of the word ("that's correct", "you're correct"), or the word
standing alone as the whole prompt ("Correct."). The copula frame
excludes the imperative outright, since the imperative that matters here
carries its object — "correct THE PATH", "correct THAT". The whole-prompt
form does admit the elliptical imperative: a bare "Correct." still scores
positive/+1.5, and would whether the user meant "that is correct" or
"correct it". That one is kept as praise because the verdict reading
dominates and the utterance carries no object to attribute a correction
to. Framing was chosen over "sentence-initial `correct` is
negative" because that rule asserts a correction where there may be
none; this one abstains instead. Unframed praise that is not the whole
prompt ("Correct, keep going") now scores neutral rather than positive
— a lost positive delays a small posterior gain, where the bug it
replaces inverted a correction into praise.

The frame is copulas only. An earlier draft also admitted bare
interjections (`yes|yep|yup|absolutely|exactly|totally|all`), which
reopened the defect at full magnitude: "yes correct the path" is an
agreement followed by a corrective imperative, and it scored
positive/+1.5 on the `correct` pattern. Those alternatives are gone.
#2053 subsequently removed the standalone `yes` (along with `yeah` and
`works`) pattern from `_POSITIVE_PATTERNS` after R6 measured 6.7%-20.0%
precision, so "yes correct the path" now stays neutral (`None`).
"""

# #2053: pruned `yes` (6.7%), `yeah` (6.7%), and `works` (20.0%) after R6
# blind-graded measurement found them too imprecise for auto-feedback.
_POSITIVE_PATTERNS: Final[tuple[tuple[str, str], ...]] = (
    ("ok_good", r"\bok(ay)?[\s,!.]+good\b"),
    ("perfect", r"\bperfect\b"),
    ("great", r"\bgreat\b"),
    ("nice", r"\bnice\b"),
    ("thanks", r"\bthanks?\b"),
    ("correct", _CORRECT_PRAISE),
    ("right", r"\bthat'?s right\b"),
    ("looks_good", r"\blooks? good\b"),
    ("good_job", r"\bgood (job|work)\b"),
)

_NEGATIVE_PATTERNS: Final[tuple[tuple[str, str], ...]] = (
    # #1647: only a "no" that opens the prompt is a verdict on the answer;
    # mid-prompt it is almost always part of an instruction ("no paths").
    ("no", r"^\W*no\b"),
    ("still", r"\bstill (wrong|broken|no|not|does ?n'?t|isn'?t|hanging|failing)\b"),
    ("nope", r"\bnope\b"),
    # A verdict that something *is* wrong, or a prompt that opens with it;
    # not "wrong" in "what was wrong last week" or "the wrong primary".
    ("wrong", r"\b(that'?s|this is|it'?s|its|you'?re|is|are) (still )?wrong\b|^\W*wrong\b"),
    ("incorrect", r"\bincorrect\b"),
    ("not_what", r"\bnot what i\b"),
    ("broken", r"\bbroken\b"),
    ("doesnt_work", r"\bdoes ?n'?t work\b"),
    ("stop", r"\bstop (doing |that)\b"),
    ("i_told_you", r"\bi (already )?told you\b"),
    ("undo", r"\bundo (that|it|this)\b"),
)

_STRONG_POSITIVE: Final[frozenset[str]] = frozenset({
    "perfect", "correct", "right", "good_job",
})

_STRONG_NEGATIVE: Final[frozenset[str]] = frozenset({
    "wrong", "incorrect", "i_told_you", "broken",
})

_COMPILED_POSITIVE: Final[tuple[tuple[str, re.Pattern[str]], ...]] = tuple(
    (name, re.compile(pat, re.IGNORECASE)) for name, pat in _POSITIVE_PATTERNS
)
_COMPILED_NEGATIVE: Final[tuple[tuple[str, re.Pattern[str]], ...]] = tuple(
    (name, re.compile(pat, re.IGNORECASE)) for name, pat in _NEGATIVE_PATTERNS
)


# --- Signal dataclass ---------------------------------------------------


@dataclass(frozen=True)
class SentimentSignal:
    """One sentiment classification of one prompt.

    `sentiment` is POSITIVE or NEGATIVE.
    `valence` is the magnitude+sign passed to `apply_feedback`. Positive
    signals carry positive valence; negative carry negative.
    `confidence` is in [0.0, 1.0] and reflects whether the match came
    from the base or strong subset. Future versions may layer additional
    signals; today it is a two-level enum encoded as 0.6 (base) or 0.9
    (strong-amplified).
    `pattern` is the named pattern that matched. Stable identifier for
    the audit trail; the matched substring itself is captured in
    `matched_text`.
    `matched_text` is the literal substring from the prompt. Used by the
    audit row to record what triggered the classification without
    storing the full prompt.
    """

    sentiment: str
    valence: float
    confidence: float
    pattern: str
    matched_text: str


# --- Detector -----------------------------------------------------------


def detect_sentiment(prompt: str) -> SentimentSignal | None:
    """Classify one prompt. Returns None if no pattern matches or the
    prompt exceeds the length guard.

    Detection order:
      1. Strip leading relay blocks via `noise_filter.cut_relay` (#1880),
         falling back to `noise_filter.starts_with_relay_prefix` so any
         relay shape moves no posterior while a typed reaction after a
         stripped relay block still classifies normally.
      2. Length guard. > MAX_PROMPT_CHARS -> None (assumed task content).
         A harness record (`_HARNESS_PROMPT_PREFIXES`) -> None too.
      3. Strong negatives, then strong positives. Strong wins over base
         when both match because the higher-confidence interpretation
         is the safer one to act on.
      4. Base negatives, then base positives. Negatives are checked
         first within each tier on the asymmetric-cost principle: a
         missed correction silently entrenches a wrong belief, while
         a missed positive only delays a small posterior gain.
    """
    if not prompt:
        return None
    if _MAYBE_SCAFFOLDING_RE.match(prompt):
        from aelfrice.noise_filter import (  # noqa: PLC0415
            cut_relay,
            starts_with_relay_prefix,
        )

        prompt = cut_relay(prompt)
        if not prompt.strip() or starts_with_relay_prefix(prompt):
            return None
    if len(prompt) > MAX_PROMPT_CHARS:
        return None
    # #1647: a harness record the hook receives as a prompt (a background
    # task's notice, a slash command's wrapper) is not the user reacting.
    # A prefix check, not `noise_filter.is_transcript_scaffolding`: that
    # import costs ~1.8 ms on every short prompt's skipped fire (#1527).
    if prompt.lstrip().startswith(_HARNESS_PROMPT_PREFIXES):
        return None

    for compiled, restrict_to, sentiment, strong in (
        (_COMPILED_NEGATIVE, _STRONG_NEGATIVE, NEGATIVE, True),
        (_COMPILED_POSITIVE, _STRONG_POSITIVE, POSITIVE, True),
        (_COMPILED_NEGATIVE, None, NEGATIVE, False),
        (_COMPILED_POSITIVE, None, POSITIVE, False),
    ):
        hit = _first_match(compiled, prompt, restrict_to)
        if hit is not None:
            return _make_signal(sentiment, hit, strong=strong)

    return None


def _first_match(
    compiled: tuple[tuple[str, re.Pattern[str]], ...],
    prompt: str,
    restrict_to: frozenset[str] | None,
) -> tuple[str, str] | None:
    """Return (pattern_name, matched_text) for the first hit, or None.
    `restrict_to` filters the candidate set; None means consider all.
    """
    for name, pat in compiled:
        if restrict_to is not None and name not in restrict_to:
            continue
        m = pat.search(prompt)
        if m is not None:
            return (name, m.group(0))
    return None


def _make_signal(
    sentiment: str, hit: tuple[str, str], strong: bool
) -> SentimentSignal:
    name, text = hit
    if strong:
        magnitude = AMPLIFIED_VALENCE
        confidence = 0.9
    else:
        magnitude = BASE_VALENCE
        confidence = 0.6
    valence = magnitude if sentiment == POSITIVE else -magnitude
    return SentimentSignal(
        sentiment=sentiment,
        valence=valence,
        confidence=confidence,
        pattern=name,
        matched_text=text,
    )


def classify(prompt: str) -> str:
    """Three-way label adapter: "positive" | "negative" | "neutral".

    Used by the bench-gate harness (#319 / #193) to score against the
    labeled corpus. Returns "neutral" when no pattern matches or the
    prompt fails the length guard.
    """
    signal = detect_sentiment(prompt)
    if signal is None:
        return "neutral"
    return signal.sentiment


def detect_correction_frequency(
    recent_signals: Sequence[SentimentSignal | None],
    *,
    threshold: float = CORRECTION_FREQ_THRESHOLD,
    min_turns: int = CORRECTION_FREQ_MIN_TURNS,
) -> bool:
    """Return True if the recent-signal window indicates the user is
    correcting at or above `threshold` fraction. Returns False when the
    window is shorter than `min_turns` to avoid firing on tiny samples.

    Counts NEGATIVE-classified signals only; None and POSITIVE entries
    contribute to the denominator without raising the rate.
    """
    if len(recent_signals) < min_turns:
        return False
    negatives = sum(
        1 for s in recent_signals if s is not None and s.sentiment == NEGATIVE
    )
    return (negatives / len(recent_signals)) >= threshold


@dataclass(frozen=True)
class RelaySentimentAuditCount:
    """Aggregate count of past sentiment_feedback audit rows from relay text (#1880)."""

    events: int
    applied_events: int
    belief_updates: int


def count_relay_sentiment_audit_events(
    records: Iterable[Mapping[str, object]],
) -> RelaySentimentAuditCount:
    """Count past ``sentiment_feedback`` audit records whose ``prompt_prefix``
    opens with a relay shape, returning aggregates only (#1880).

    Designed for read-only store/audit censuses deciding whether historical
    posteriors need repair; never inspects or returns prompt text.
    """
    from aelfrice.noise_filter import (  # noqa: PLC0415
        cut_relay,
        starts_with_relay_prefix,
    )

    events = 0
    applied_events = 0
    belief_updates = 0
    for row in records:
        if row.get("hook") != "sentiment_feedback":
            continue
        prefix = row.get("prompt_prefix")
        if not isinstance(prefix, str) or not prefix:
            continue
        if not (starts_with_relay_prefix(prefix) or cut_relay(prefix) != prefix):
            continue
        events += 1
        raw_n = row.get("n_beliefs", 0)
        n_beliefs = raw_n if isinstance(raw_n, int) and not isinstance(raw_n, bool) else 0
        if n_beliefs > 0:
            applied_events += 1
            belief_updates += n_beliefs
    return RelaySentimentAuditCount(
        events=events,
        applied_events=applied_events,
        belief_updates=belief_updates,
    )


# --- Application --------------------------------------------------------


def _collect_spread_neighbors(
    store: MemoryStore,
    receivers: Sequence[Belief],
    live_ids: frozenset[str],
) -> dict[str, float]:
    """Collect 1-hop outbound neighbor net weights for unlocked shown receivers.

    Uses ``store.edges_from`` (which skips ``writer='onboard'`` edges per #2064)
    and accumulates signed ``EDGE_VALENCE[edge.type] * broker_conf`` across all
    qualifying outbound edges to each eligible neighbor ``dst``. Each neighbor's
    net weight is clamped to ``[-1.0, 1.0]`` so no neighbor outweighs a directly
    shown memory, and neighbors with ``abs(net_weight) < _SPREAD_MIN_WEIGHT``
    (including opposite-sign cancellations such as ``+0.5`` + ``-0.5``) are
    dropped.
    """
    net_weights: dict[str, float] = {}
    eligible_cache: dict[str, bool] = {}
    for broker in receivers:
        denom = broker.alpha + broker.beta
        if denom <= 0.0:
            continue
        broker_conf = broker.alpha / denom
        for edge in store.edges_from(broker.id):
            dst = edge.dst
            if dst in live_ids:
                continue
            edge_valence = EDGE_VALENCE.get(edge.type, 0.0)
            if edge_valence == 0.0:
                continue
            eligible = eligible_cache.get(dst)
            if eligible is None:
                dst_belief = store.get_belief(dst)
                if (
                    dst_belief is None
                    or dst_belief.valid_to is not None
                    or dst_belief.lock_level == LOCK_USER
                ):
                    eligible = False
                else:
                    try:
                        store.assert_local_ownership(dst)
                        eligible = True
                    except ValueError:
                        eligible = False
                eligible_cache[dst] = eligible
            if not eligible:
                continue
            raw_w = edge_valence * broker_conf
            net_weights[dst] = net_weights.get(dst, 0.0) + raw_w

    clamped: dict[str, float] = {}
    for dst, total_w in net_weights.items():
        w = max(-1.0, min(1.0, total_w))
        if abs(w) >= _SPREAD_MIN_WEIGHT:
            clamped[dst] = w
    return clamped


def apply_sentiment_to_pending(
    store: MemoryStore,
    signal: SentimentSignal,
    pending_belief_ids: Sequence[str],
    *,
    now: str | None = None,
    escalated: bool = False,
    spread: bool = False,
) -> list[FeedbackResult]:
    """Split one sentiment signal across the pending belief set. Calls
    `apply_feedback` once per belief id that still exists.

    Returns the list of FeedbackResults. Beliefs that no longer exist
    in the store are skipped silently (not an error: the previous turn
    may have surfaced a belief that has since been deleted). Duplicate
    ids in `pending_belief_ids` are deduplicated preserving first-seen
    order so a belief cannot be credited twice.

    `escalated` upgrades a negative signal's magnitude to
    `ESCALATED_NEGATIVE_VALENCE`. Has no effect on positive signals;
    the correction-frequency path only escalates negatives by design.

    **Divides by the count of live, unlocked ids** — or by the live count
    when every live id is locked, since a zero divisor is not a
    distribution (#1372 §13). The signal is one utterance about (at most)
    one of the beliefs on the prior turn, so it is worth one unit of
    evidence in total, not one unit *per belief*. Applying the full
    magnitude N times manufactured N-1 units of evidence out of nothing
    and grew the fabrication with the size of the retrieval pack. Each id
    that can take a posterior update now receives `valence / N`, so the
    sum of the magnitudes that move a posterior
    equals the signal's own magnitude regardless of N. Live-but-locked
    ids are excluded from N because the #1168 floor refuses them; they
    still get their audit-only row, carrying the share they were offered
    and refused (`skipped_locked`), so the log records that the signal
    reached them. `feedback_history` has no applied/refused column, so
    summing its `valence` over a mixed pack exceeds the signal — as it
    did before #1372; the conservation claim here is about the magnitudes
    that move a posterior. This is the cheap fix, not the principled one:
    the principled fix attributes the signal to the beliefs the user's
    words demonstrably reference, and nothing here does that — a uniform
    split still puts evidence on beliefs the utterance was not about,
    merely without inflating the total.

    **Does not propagate by default** (#1291). When `spread=True` (opt-in
    behind `[feedback] sentiment_spread`), direct unlocked receivers also
    share the same single unit of evidence (`abs(valence)`) across their
    1-hop outbound non-onboard neighbors using signed net `EDGE_VALENCE`
    weights attenuated by broker confidence (clamped to `[-1.0, 1.0]`).
    Total absolute applied magnitude across direct and 1-hop neighbors
    remains capped at `abs(valence)`, and propagation never reaches 2+ hops.
    """
    unique_ids = list(dict.fromkeys(pending_belief_ids))
    if not unique_ids:
        return []

    valence = signal.valence
    if escalated and signal.sentiment == NEGATIVE:
        valence = -ESCALATED_NEGATIVE_VALENCE

    with store.transaction(immediate=True):
        # Resolve liveness first inside the write transaction so a concurrent
        # delete cannot race between scanning live beliefs/neighbors and
        # applying their normalized shares.
        live = [b for b in map(store.get_belief, unique_ids) if b is not None]
        if not live:
            return []

        unlocked_receivers = [b for b in live if b.lock_level != LOCK_USER]
        if not spread or not unlocked_receivers:
            # Non-spread path or all-locked pack (no receiver; divide by live
            # count so offered magnitudes sum to the signal and the lock floor
            # refuses every one of them — no neighbors credited when no direct
            # receiver can accept evidence).
            share = valence / (len(unlocked_receivers) or len(live))
            results: list[FeedbackResult] = []
            for b in live:
                result = apply_feedback(
                    store=store,
                    belief_id=b.id,
                    valence=share,
                    source=SENTIMENT_INFERRED_SOURCE,
                    now=now,
                    propagate=False,
                )
                results.append(result)
            return results

        neighbor_weights = _collect_spread_neighbors(
            store,
            unlocked_receivers,
            frozenset(b.id for b in live),
        )
        total_weight = float(len(unlocked_receivers)) + sum(
            abs(w) for w in neighbor_weights.values()
        )
        direct_share = valence / total_weight

        results = []
        for b in live:
            results.append(
                apply_feedback(
                    store=store,
                    belief_id=b.id,
                    valence=direct_share,
                    source=SENTIMENT_INFERRED_SOURCE,
                    now=now,
                    propagate=False,
                )
            )
        spread_source = f"{PROPAGATION_SOURCE_PREFIX}{SENTIMENT_INFERRED_SOURCE}"
        for dst, weight in sorted(neighbor_weights.items()):
            neighbor_delta = valence * (weight / total_weight)
            if neighbor_delta == 0.0:
                continue
            results.append(
                apply_feedback(
                    store=store,
                    belief_id=dst,
                    valence=neighbor_delta,
                    source=spread_source,
                    now=now,
                    propagate=False,
                )
            )
        return results


def sentiment_receivers(store: MemoryStore, pending_belief_ids: list[str]) -> list[str]:
    """The ids a signal on `pending_belief_ids` would move (#1677).

    The same rule `apply_sentiment_to_pending` applies: duplicate ids are
    deduplicated preserving first-seen order, deleted beliefs are skipped,
    and the lock floor refuses any move on a LOCK_USER belief.
    """
    return [
        b.id for b in map(store.get_belief, dict.fromkeys(pending_belief_ids))
        if b is not None and b.lock_level != LOCK_USER
    ]


# --- Config -------------------------------------------------------------


def is_enabled(config: Mapping[str, Mapping[str, object]] | None = None) -> bool:
    """Whether sentiment-from-prose runs at all.

    Resolution order:
      1. Env var `AELFRICE_FEEDBACK_SENTIMENT_FROM_PROSE` if set.
      2. `[feedback] sentiment_from_prose` in the supplied config dict.
      3. Default True since #1647. Negative signals need
         `is_negative_enabled` as well; this gate alone applies positive
         ones.

    The hook layer is the caller; this module does not read disk.
    """
    return _resolve_flag(config, ENV_SENTIMENT, CONFIG_SENTIMENT_KEY,
                         default=True)


def is_negative_enabled(config: Mapping[str, Mapping[str, object]] | None = None) -> bool:
    """Whether a negative signal may move a posterior (#1647).

    Resolution order: `AELFRICE_FEEDBACK_SENTIMENT_NEGATIVE`, then
    `[feedback] sentiment_negative`, then False. Held out of the default
    because negative fires measured 62-74% precise on held-out prompts
    and the pre-registered bar was 70% on both graders.
    """
    return _resolve_flag(config, ENV_SENTIMENT_NEGATIVE,
                         CONFIG_SENTIMENT_NEGATIVE_KEY, default=False)


def is_spread_enabled(
    config: Mapping[str, Mapping[str, object]] | None = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Whether sentiment feedback spreads 1 hop to direct outbound neighbors.

    Resolution order: `AELFRICE_FEEDBACK_SENTIMENT_SPREAD`, then
    `[feedback] sentiment_spread`, then False (opt-in until gated).
    """
    return _resolve_flag(
        config,
        ENV_SENTIMENT_SPREAD,
        CONFIG_SENTIMENT_SPREAD_KEY,
        default=False,
        env_map=env,
    )


def _resolve_flag(
    config: Mapping[str, Mapping[str, object]] | None,
    env: str,
    key: str,
    *,
    default: bool,
    env_map: Mapping[str, str] | None = None,
) -> bool:
    source = env_map if env_map is not None else os.environ
    raw = source.get(env)
    if raw is not None:
        token = raw.strip().lower()
        if token in _ENV_TRUTHY:
            return True
        if token in _ENV_FALSY:
            return False
    if config is None:
        return default
    section = config.get(CONFIG_FEEDBACK_SECTION)
    if not isinstance(section, Mapping):
        return default
    value = section.get(key)
    return value if isinstance(value, bool) else default
