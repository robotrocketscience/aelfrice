"""Implicit sentiment-from-prose feedback (#193, v2.0 opt-in).

Reads each user prompt, regex-matches against 12 positive and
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
  * **Pattern provenance.** 12 positive patterns ported from the
    research-line `agentmemory/sentiment_feedback.py` per the v2.0
    ratification, and 11 negative patterns: the ported set, narrowed by
    #1647 after a two-grader measurement on real prompts found negative
    fires 58-64% precise. A bare "no" anywhere, "fix it" and "try again"
    mostly open a new instruction rather than judge the previous answer,
    so "no" now counts only when it opens the prompt, "wrong" only as a
    verdict, and the other two are gone. Those two counts and the length guard
    above are store-free figures: `benchmarks/published_constants.py`
    re-derives them by importing this module, and CI hard-fails if a
    pattern is added or dropped without this prose moving with it
    (#1469).
    <!-- derived: benchmarks/published_constants.py#sentiment_positive_patterns = 12 -->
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
from dataclasses import dataclass
from typing import Final, Iterable, Mapping, Sequence

from aelfrice.feedback import FeedbackResult, apply_feedback
from aelfrice.models import LOCK_USER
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
None of them is load-bearing for praise, because an interjection that
means praise stands on its own ("yes", "exactly") rather than needing
`correct` after it. Residual, not introduced here: the pre-existing
standalone `("yes", r"\byes\b")` pattern still scores "yes correct the
path" positive at the *base* tier (+1.0, pattern `yes`). Narrowing that
one is a different change — it is the whole of what fires on a plain
"yes" — and is left for #1372's successor.
"""

_POSITIVE_PATTERNS: Final[tuple[tuple[str, str], ...]] = (
    ("ok_good", r"\bok(ay)?[\s,!.]+good\b"),
    ("yes", r"\byes\b"),
    ("yeah", r"\byeah\b"),
    ("perfect", r"\bperfect\b"),
    ("great", r"\bgreat\b"),
    ("nice", r"\bnice\b"),
    ("thanks", r"\bthanks?\b"),
    ("correct", _CORRECT_PRAISE),
    ("right", r"\bthat'?s right\b"),
    ("works", r"\b(it|that) works?\b"),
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

    strong_neg = _first_match(_COMPILED_NEGATIVE, prompt, _STRONG_NEGATIVE)
    if strong_neg is not None:
        return _make_signal(NEGATIVE, strong_neg, strong=True)

    strong_pos = _first_match(_COMPILED_POSITIVE, prompt, _STRONG_POSITIVE)
    if strong_pos is not None:
        return _make_signal(POSITIVE, strong_pos, strong=True)

    base_neg = _first_match(_COMPILED_NEGATIVE, prompt, None)
    if base_neg is not None:
        return _make_signal(NEGATIVE, base_neg, strong=False)

    base_pos = _first_match(_COMPILED_POSITIVE, prompt, None)
    if base_pos is not None:
        return _make_signal(POSITIVE, base_pos, strong=False)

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


def apply_sentiment_to_pending(
    store: MemoryStore,
    signal: SentimentSignal,
    pending_belief_ids: Sequence[str],
    *,
    now: str | None = None,
    escalated: bool = False,
) -> list[FeedbackResult]:
    """Split one sentiment signal across the pending belief set. Calls
    `apply_feedback` once per belief id that still exists.

    Returns the list of FeedbackResults. Beliefs that no longer exist
    in the store are skipped silently (not an error: the previous turn
    may have surfaced a belief that has since been deleted).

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

    **Does not propagate** (#1291). One prose signal already credits
    every belief on the prior turn, which is not a set of exchangeable
    Bernoulli trials about any one of them; letting that walk the edge
    graph as well multiplies an attribution the signal never had. The
    direct application is the part with a defensible — if coarse — link
    to the user's words, so it is the part that is kept. Explicit
    sources (`aelf feedback`) still propagate; this restriction is
    specific to the inferred lane.
    """
    if not pending_belief_ids:
        return []

    valence = signal.valence
    if escalated and signal.sentiment == NEGATIVE:
        valence = -ESCALATED_NEGATIVE_VALENCE

    # Resolve liveness first: the divisor has to be the number of beliefs
    # that actually receive evidence, or the applied total drifts below
    # one unit whenever the prior turn surfaced a since-deleted belief.
    live = [b for b in map(store.get_belief, pending_belief_ids) if b is not None]
    if not live:
        return []

    # Liveness is necessary but not sufficient: `apply_feedback` refuses
    # a posterior move on a LOCK_USER belief (the #1168 lock floor) and
    # writes an audit-only row instead. Counting locks in the divisor
    # therefore shrinks the delivered total by the locked fraction —
    # measured against the lock-counting divisor, a 4-id pack with three
    # LOCK_USER ids under a 1.5 signal moves 0.375, i.e. 0.25 of a unit.
    # As written below that same pack moves the full 1.5 (1.0 unit) onto
    # its one unlocked id, which is what github/main moves too; the divisor
    # is what keeps that true. Locked packs are the ordinary shape rather
    # than the corner case: L0 locks are injected on every prompt, which
    # is the premise the lock floor itself argues from (feedback.py).
    # Dividing by the ids that can take the evidence keeps
    # the delivered total at one unit whatever the lock mix.
    receivers = sum(1 for b in live if b.lock_level != LOCK_USER)
    # An all-locked pack has no receiver; divide by the live count so the
    # offered magnitudes still sum to the signal, and let the floor refuse
    # every one of them. Nothing moves, which is what #1168 requires.
    share = valence / (receivers or len(live))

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


def sentiment_receivers(store: MemoryStore, pending_belief_ids: list[str]) -> list[str]:
    """The ids a signal on `pending_belief_ids` would move (#1677).

    The same rule `apply_sentiment_to_pending` applies: deleted beliefs are
    skipped, and the lock floor refuses any move on a LOCK_USER belief.
    """
    return [
        b.id for b in map(store.get_belief, pending_belief_ids)
        if b is not None and b.lock_level != LOCK_USER
    ]


# --- Config -------------------------------------------------------------


def is_enabled(config: dict[str, dict[str, object]] | None = None) -> bool:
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


def is_negative_enabled(config: dict[str, dict[str, object]] | None = None) -> bool:
    """Whether a negative signal may move a posterior (#1647).

    Resolution order: `AELFRICE_FEEDBACK_SENTIMENT_NEGATIVE`, then
    `[feedback] sentiment_negative`, then False. Held out of the default
    because negative fires measured 62-74% precise on held-out prompts
    and the pre-registered bar was 70% on both graders.
    """
    return _resolve_flag(config, ENV_SENTIMENT_NEGATIVE,
                         CONFIG_SENTIMENT_NEGATIVE_KEY, default=False)


def _resolve_flag(
    config: dict[str, dict[str, object]] | None, env: str, key: str, *, default: bool,
) -> bool:
    raw = os.environ.get(env)
    if raw is not None:
        token = raw.strip().lower()
        if token in _ENV_TRUTHY:
            return True
        if token in _ENV_FALSY:
            return False
    if config is None:
        return default
    section = config.get(CONFIG_FEEDBACK_SECTION)
    if not isinstance(section, dict):
        return default
    value = section.get(key)
    return value if isinstance(value, bool) else default
