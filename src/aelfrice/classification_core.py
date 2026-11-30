"""Leaf-side of `aelfrice.classification`: pure regex/keyword
classifier and source-adjusted Beta priors.

Split out of `classification.py` so `derivation.py` (and other
non-orchestration consumers) can use `classify_sentence` /
`get_source_adjusted_prior` without closing the
classification ↔ derivation ↔ derivation_worker module-import cycle
that scanner.py and the onboard handshake live inside.

Imports here must stay leaf: `aelfrice.correction` (no aelfrice deps)
and `aelfrice.models` (constants + dataclasses) only. Anything that
touches `scanner` / `derivation_worker` belongs in `classification.py`,
not here.
"""
from __future__ import annotations

import functools
import hashlib
import json
import re
from dataclasses import dataclass
from typing import Final

from aelfrice import correction as _correction
from aelfrice.correction import announces_correction, detect_correction
from aelfrice.models import (
    BELIEF_CORRECTION,
    BELIEF_FACTUAL,
    BELIEF_PREFERENCE,
    BELIEF_REQUIREMENT,
)

# --- Priors (per Exp 61, restricted to v1.0's 4-type catalog) -----------

TYPE_PRIORS: Final[dict[str, tuple[float, float]]] = {
    BELIEF_REQUIREMENT: (9.0, 0.5),  # 94.7% prior — hard constraints
    BELIEF_CORRECTION: (9.0, 0.5),   # 94.7% — user corrections
    BELIEF_PREFERENCE: (7.0, 1.0),   # 87.5% — user preferences
    BELIEF_FACTUAL: (3.0, 1.0),      # 75.0% — stated facts and analyses
}

# Deflation factor for non-user sources. TYPE_PRIORS are calibrated for
# user-stated content; agent-inferred or document-extracted content
# starts at lower alpha so the feedback loop earns the rest of the
# confidence rather than inheriting it. Without this, scanner-extracted
# beliefs would cluster at 90-95% confidence on day one and Thompson
# sampling would lose discriminative power.
_AGENT_INFERRED_DEFLATION: Final[float] = 0.2
_DEFLATED_ALPHA_FLOOR: Final[float] = 0.5

USER_SOURCE: Final[str] = "user"

# Version of the ingest-time classifier, `classify_sentence` (#1658).
# Every production `record_ingest` call stamps it on its `ingest_log` row
# as `classifier_version`, so a row says which classifier rules were live
# when it was written. Bump it when the classification rules change: the
# keyword and pattern tables below, the correction detector's tables in
# `aelfrice.correction`, the priors, or the order of the steps in
# `classify_sentence`. `rule_set_hash()` changes on its own when a table
# changes; this version is the human-readable name for the change.
#
# Not `core_gate.CLASSIFIER_VERSION` (#1638): that one versions the
# post-ingest core-admission rubric, which never derives an ingest row.
INGEST_CLASSIFIER_VERSION: Final[str] = "1.1.0"

# --- Heuristic keyword sets ---------------------------------------------

# #1159 §6: these were tested with bare substring containment, which typed
# "See requirements.txt …", "Mustard is not a dependency." and any SQL
# sentence mentioning a FOREIGN KEY `constraint` as BELIEF_REQUIREMENT at
# the 94.7% prior. Two changes:
#  - matching is a word-boundary alternation (`_REQUIREMENT_RE`), the shape
#    `directive_detector.py` already uses. Inflections that used to ride in
#    on the substring ("requires", "required") are now spelled out; the
#    plural "requirements" is deliberately absent so a bare mention of the
#    filename stem cannot type a belief on its own.
#
# `constraint` STAYS in this set, and that is a deliberate exclusion rather
# than an oversight. #1368's acceptance asks for it to be dropped or
# tightened, but the operator ruling of 2026-08-06 split this issue: the
# word-boundary work is mechanical and ships now, while dropping a keyword
# is a judgment call deferred behind a funded must-survive corpus, because
# the write path is irreversible for beliefs it discards. So the FOREIGN KEY
# sentence in that acceptance list still types as a requirement here; the
# boundary fix narrows `constraint` to the whole word, nothing more.
#
# The inflection compensation has to be SYMMETRIC or the boundary fix
# becomes a silent recall cut. Substring containment matched every plural
# for free — `"constraint" in "constraints"` — so spelling out only the
# `require` family and leaving the others singular costs the type on real
# beliefs. Measured on a 44,687-belief live store: 96 beliefs typed
# `requirement` under substring containment and stop typing under a
# boundary regex built from the singular set. **46** of them are plurals
# of keywords already in this set — 42 `constraints`, 4 `hard rules` —
# and the remaining **50** are the intended false-positive removals
# (beliefs, not occurrences: `requirements` 17, `constraint_failure` 10, `mustang` 5,
# `belief_requirement` 3, `required_status_checks`, …). The two halves
# partition the 96, and the 50 is the loss the shipped set below actually
# takes: those two plurals are added for that reason, not to widen the
# surface.
#
# `requirements` is deliberately still absent, and this is the one
# judgment call in the group. The dotted-stem guard below makes it safe to
# add (`requirements.txt` and `requirements.in` stay non-matching), so the
# reason is not safety: the 17 live beliefs it would recover are dominated
# by document headings rather than stated requirements, and a bare mention
# of the filename stem should not type a belief on its own. Recorded here
# the way the `constraint` deferral is, so an omission does not read as an
# oversight.
_REQUIREMENT_KEYWORDS: Final[tuple[str, ...]] = (
    "must",
    "require",
    "requires",
    "required",
    "requirement",
    "mandatory",
    "hard cap",
    "constraint",
    "constraints",
    "hard rule",
    "hard rules",
)

# Word-boundary alternation, length-descending so multi-word phrases match
# ahead of their single-word prefixes. The trailing guard rejects a keyword
# that is really a dotted filename stem ("requirements.txt",
# "requirements.in", "requirement.md"): those are paths a document points
# at, not requirements a document states.
_REQUIREMENT_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:"
    + "|".join(
        re.escape(kw)
        for kw in sorted(_REQUIREMENT_KEYWORDS, key=len, reverse=True)
    )
    + r")\b(?!\.[a-z0-9])"
)

_PREFERENCE_KEYWORDS: Final[tuple[str, ...]] = (
    "prefer",
    "favorite",
    "always use",
    "never use",
    "i like",
    "i hate",
    "i want",
)

_QUESTION_PREFIXES: Final[tuple[str, ...]] = (
    "what ",
    "how ",
    "why ",
    "when ",
    "where ",
    "can ",
    "does ",
    "is there",
    "should ",
    "would ",
    "could ",
)

# Statement-form speculative floats (#1081). Unlike `_is_question` these do
# NOT end in `?` — they are declarative in *form* but tentative in *force*:
# a floated idea or musing ("Maybe we need X", "What if we tried Y") rather
# than an assertion. Passive transcript capture was storing these as
# `factual` beliefs; they read as conversation, not durable knowledge.
#
# Two high-precision arms keep false positives low:
#  - LEADING hedge: the sentence *opens* with a hedge marker. A sentence
#    that starts with "Maybe " / "What if " / "Should we " (no `?`) is almost
#    always a float; a genuine assertion that merely *contains* "maybe"
#    mid-sentence is not matched.
#  - a small set of unambiguous proposal-hedge PHRASES ("we probably need",
#    "maybe we") that signal a floated proposal wherever they appear.
#
# Applied only to the default-factual bucket (see `classify_sentence` step
# 6), so a typed requirement / correction / preference is never dropped for
# being hedged. Bald hedge-free musings ("All averages are not useful.")
# have no deterministic signal and are intentionally out of scope for this
# ingest gate — they are handled by the retrieval / curation lanes
# (#1081 directions C/D), not here. Pure/deterministic: replay-stable.
_FLOAT_LEADING_HEDGES: Final[tuple[str, ...]] = (
    "maybe ",
    "maybe,",
    "perhaps ",
    "perhaps,",
    "what if ",
    "how about ",
    "what about ",
    "i wonder ",
    "i wonder if",
    "wondering if ",
    "not sure ",
    "i guess ",
    "i suppose ",
    "or maybe ",
    "or perhaps ",
    "or should ",
    "or we could ",
    "or we should ",
    "should we ",
    "could we ",
    "shouldn't we ",
    "shouldnt we ",
)

_FLOAT_INTERNAL_HEDGES: Final[tuple[str, ...]] = (
    "maybe we ",
    "maybe there ",
    "maybe it would ",
    "we probably need ",
    "we could probably ",
    "we might want ",
    "we should probably ",
    "not sure if ",
    "not sure whether ",
)

# An internal sentence boundary: ./!/? — optionally followed by a closing
# quote/paren/bracket — then whitespace. The closers matter: a prior
# sentence ending in `."` / `.)` / `?"` must still register as a boundary so
# the #1027 single-sentence-question rule never drops a multi-sentence
# belief that merely closes with a question (its declarative content is real
# and must persist).
_SENTENCE_BOUNDARY_RE: Final[re.Pattern[str]] = re.compile(r'''[.!?]['")\]]*\s''')


# --- Output ---------------------------------------------------------------


@dataclass
class ClassificationResult:
    """Output of classify_sentence.

    Fields:
    - belief_type: one of `factual / correction / preference / requirement`.
      For non-persistable sentences (questions, coordination, meta), still
      returns `factual` but `persist=False`.
    - alpha, beta: Beta-Bernoulli prior, source-adjusted.
    - persist: False for ephemeral content (questions, etc.); True
      otherwise. Caller (scanner / onboarding) is responsible for
      skipping non-persisting sentences before insertion.
    - pending_classification: True when this was the regex-fallback path
      and a future host-LLM pass could refine the type. Always True as of
      v3.8.0; no code path currently flips it to False — the
      polymorphic-host-handshake integration remains unimplemented.
    """

    belief_type: str
    alpha: float
    beta: float
    persist: bool
    pending_classification: bool


# --- Helpers --------------------------------------------------------------


def get_source_adjusted_prior(
    belief_type: str,
    source: str,
) -> tuple[float, float]:
    """Resolve the Beta prior for a (type, source) pair.

    User-sourced content gets the full TYPE_PRIORS value. Non-user
    sources get alpha deflated by `_AGENT_INFERRED_DEFLATION`, with a
    `_DEFLATED_ALPHA_FLOOR` so the deflated alpha never drops below 0.5
    (which would make posterior_mean numerically degenerate at low beta).
    """
    prior = TYPE_PRIORS.get(belief_type)
    if prior is None:
        # Unknown type collapses to factual prior — keeps the function
        # total without surfacing a partial-failure mode to callers.
        prior = TYPE_PRIORS[BELIEF_FACTUAL]
    alpha, beta = prior
    if source != USER_SOURCE:
        alpha = max(_DEFLATED_ALPHA_FLOOR, alpha * _AGENT_INFERRED_DEFLATION)
    return (alpha, beta)


def _is_question(text_lower: str) -> bool:
    """True when the sentence is a question and therefore non-persistable.

    Two arms, both requiring a trailing `?`:
    - wh-prefixed interrogative (covers multi-clause "what … and how …?").
    - #1027: any SINGLE-sentence interrogative ("want me to run it?",
      "which way?") — conversational questions the wh-prefix list misses.
      Restricted to single sentences (no internal `[.!?]\\s` boundary, no
      newline) so a multi-sentence belief that merely closes with a
      question keeps its declarative content. Questions are still LOGGED
      to the transcript (this only blocks belief creation, not logging).
    """
    s = text_lower.strip()
    if not s.endswith("?"):
        return False
    if s.startswith(_QUESTION_PREFIXES):
        return True
    if "\n" in s:
        return False
    return _SENTENCE_BOUNDARY_RE.search(s[:-1]) is None


def _is_speculative_float(text_lower: str) -> bool:
    """True when the sentence is a hedged/hypothetical float (#1081).

    Declarative in form (no trailing `?`, so `_is_question` misses it) but
    tentative in force — a floated idea or musing rather than an assertion.
    Matches only high-precision markers: a LEADING hedge (the sentence opens
    with "maybe …" / "what if …" / "should we …" and friends) or one of a
    small set of unambiguous proposal-hedge phrases ("we probably need …",
    "maybe we …"). Callers apply this only to the default-factual bucket, so
    a typed requirement / correction / preference is never dropped for being
    hedged. Pure and deterministic — re-runs identically on `aelf rebuild`.
    """
    s = text_lower.strip()
    if not s:
        return False
    if s.startswith(_FLOAT_LEADING_HEDGES):
        return True
    return any(phrase in s for phrase in _FLOAT_INTERNAL_HEDGES)


def _has_any(text_lower: str, keywords: tuple[str, ...]) -> bool:
    return any(kw in text_lower for kw in keywords)


# The steps of `classify_sentence`, in evaluation order. The rule-set
# digest hashes this tuple and the pattern tables, so it changes when
# one of them changes. It doesn't see an edit to the logic of
# `classify_sentence` or `announces_correction`: when you reorder the
# steps, update this tuple so that `aelf doctor` counts the rows typed
# under the earlier order.
_STEP_ORDER: Final[tuple[str, ...]] = (
    "empty",
    "question",
    "announced_correction",
    "requirement",
    "correction",
    "preference",
    "speculative_float",
    "factual",
)


# --- Public API -----------------------------------------------------------


def classify_sentence(text: str, source: str) -> ClassificationResult:
    """Synchronous, deterministic classification.

    Pipeline (in evaluation order):
    1. Empty / whitespace-only -> factual, persist=False.
    2. Question form -> factual, persist=False.
    3. Correction-detector positive that also announces a correction
       (`announces_correction`) -> correction, even when the sentence
       states a rule.
    4. Requirement keywords -> requirement.
    5. Correction-detector positive -> correction.
    6. Preference keywords -> preference.
    7. Speculative float (hedged musing, #1081) -> factual, persist=False.
    8. Default -> factual.

    `_STEP_ORDER` names these steps in this order for the rule-set
    digest; keep the two in step.

    Always sets pending_classification=True in v1.0; the host-handshake
    path that flips it to False ships at v0.6.0.

    Pure function. No I/O, no third-party deps, deterministic for any
    (text, source) pair.
    """
    text_lower = text.lower().strip()

    # 1. Empty.
    if not text_lower:
        alpha, beta = get_source_adjusted_prior(BELIEF_FACTUAL, source)
        return ClassificationResult(
            belief_type=BELIEF_FACTUAL,
            alpha=alpha,
            beta=beta,
            persist=False,
            pending_classification=True,
        )

    # 2. Questions don't persist.
    if _is_question(text_lower):
        alpha, beta = get_source_adjusted_prior(BELIEF_FACTUAL, source)
        return ClassificationResult(
            belief_type=BELIEF_FACTUAL,
            alpha=alpha,
            beta=beta,
            persist=False,
            pending_classification=True,
        )

    # 3. Announced correction. A sentence the detector flags that also
    #    announces a correction (a correction anchor such as "instead"
    #    or "actually", a prior-reference term, or a leading "No" or
    #    "Nope" as `announces_correction` defines them) is typed
    #    correction even when it states a rule (ruled 2026-11-29).
    #    The announcement matters because "must not" alone counts as an
    #    imperative signal and "not" as negation, so a plain negated
    #    rule such as "The build must not fail." clears the detector's
    #    threshold without correcting anything; it stays a requirement.
    cresult = detect_correction(text)
    if cresult.is_correction and announces_correction(text):
        alpha, beta = get_source_adjusted_prior(BELIEF_CORRECTION, source)
        return ClassificationResult(
            belief_type=BELIEF_CORRECTION,
            alpha=alpha,
            beta=beta,
            persist=True,
            pending_classification=True,
        )

    # 4. Requirement keywords (must, mandatory, hard rule, ...)
    #    Originally gated on `source == USER_SOURCE` to suppress
    #    document-text false positives. Per #226: that gate caused
    #    every onboard-extracted requirement (source = `doc:…`,
    #    `ast:…`, `git:…`) to mis-classify, producing zero
    #    requirement counts on the labeled corpus. The
    #    source-prior-deflation in `get_source_adjusted_prior`
    #    already lowers alpha for non-user sources, so the
    #    false-positive risk is handled at the scoring layer
    #    rather than by gating classification.
    if _REQUIREMENT_RE.search(text_lower) is not None:
        alpha, beta = get_source_adjusted_prior(BELIEF_REQUIREMENT, source)
        return ClassificationResult(
            belief_type=BELIEF_REQUIREMENT,
            alpha=alpha,
            beta=beta,
            persist=True,
            pending_classification=True,
        )

    # 5. Correction (per the no-LLM detector). Same #226 reasoning:
    #    the user-only gate suppressed onboard-extracted corrections;
    #    deflated alpha at non-user sources handles the false-positive
    #    concern.
    if cresult.is_correction:
        alpha, beta = get_source_adjusted_prior(BELIEF_CORRECTION, source)
        return ClassificationResult(
            belief_type=BELIEF_CORRECTION,
            alpha=alpha,
            beta=beta,
            persist=True,
            pending_classification=True,
        )

    # 6. Preference keywords (any source).
    if _has_any(text_lower, _PREFERENCE_KEYWORDS):
        alpha, beta = get_source_adjusted_prior(BELIEF_PREFERENCE, source)
        return ClassificationResult(
            belief_type=BELIEF_PREFERENCE,
            alpha=alpha,
            beta=beta,
            persist=True,
            pending_classification=True,
        )

    # 7. Speculative float (#1081): a hedged musing that reached the
    #    default-factual bucket (not a typed requirement/correction/
    #    preference). Declarative in form but tentative in force — passive
    #    capture was storing these conversational fragments as beliefs.
    #    persist=False, like questions. Placed last so a hedged sentence
    #    that IS a requirement/correction/preference is kept.
    if _is_speculative_float(text_lower):
        alpha, beta = get_source_adjusted_prior(BELIEF_FACTUAL, source)
        return ClassificationResult(
            belief_type=BELIEF_FACTUAL,
            alpha=alpha,
            beta=beta,
            persist=False,
            pending_classification=True,
        )

    # 8. Default: factual.
    alpha, beta = get_source_adjusted_prior(BELIEF_FACTUAL, source)
    return ClassificationResult(
        belief_type=BELIEF_FACTUAL,
        alpha=alpha,
        beta=beta,
        persist=True,
        pending_classification=True,
    )


# --- Rule-set digest (#1658) ----------------------------------------------


def _pattern_entry(pattern: re.Pattern[str]) -> dict[str, object]:
    return {"pattern": pattern.pattern, "flags": pattern.flags}


def _rule_set_payload() -> dict[str, object]:
    """Every rule table the ingest classifiers read, as plain data.

    It hashes the data structures themselves, never source text:
    `inspect.getsource` fails on a bytecode-only install (#1719). The LLM
    classifier's prompt comes from `aelfrice.llm_prompt`, a leaf module
    the removed API-key classifier sent it from, imported here rather than at module
    level so an import failure degrades the digest to None. The
    user-message entry is the message `build_user_message` builds for one
    fixed candidate, so a change to the request format counts too.
    """
    from aelfrice import llm_prompt as _llm  # noqa: PLC0415

    sample = _llm.build_user_message(
        [_llm.CandidateInput(index=0, text="sample", source="doc:sample")]
    )
    c = _correction
    return {
        "classification_core": {
            "type_priors": {k: list(v) for k, v in TYPE_PRIORS.items()},
            "agent_inferred_deflation": _AGENT_INFERRED_DEFLATION,
            "deflated_alpha_floor": _DEFLATED_ALPHA_FLOOR,
            "user_source": USER_SOURCE,
            "requirement_keywords": list(_REQUIREMENT_KEYWORDS),
            "requirement_re": _pattern_entry(_REQUIREMENT_RE),
            "preference_keywords": list(_PREFERENCE_KEYWORDS),
            "question_prefixes": list(_QUESTION_PREFIXES),
            "float_leading_hedges": list(_FLOAT_LEADING_HEDGES),
            "float_internal_hedges": list(_FLOAT_INTERNAL_HEDGES),
            "sentence_boundary_re": _pattern_entry(_SENTENCE_BOUNDARY_RE),
            "step_order": list(_STEP_ORDER),
        },
        "correction": {
            "imperative_re": _pattern_entry(c._IMPERATIVE_RE),  # pyright: ignore[reportPrivateUsage]
            "correction_anchor_re": _pattern_entry(c._CORRECTION_ANCHOR_RE),  # pyright: ignore[reportPrivateUsage]
            "requirement_anchor_re": _pattern_entry(c._REQUIREMENT_ANCHOR_RE),  # pyright: ignore[reportPrivateUsage]
            "declarative_re": _pattern_entry(c._DECLARATIVE_RE),  # pyright: ignore[reportPrivateUsage]
            "always_never_re": _pattern_entry(c._ALWAYS_NEVER_RE),  # pyright: ignore[reportPrivateUsage]
            "negation_re": _pattern_entry(c._NEGATION_RE),  # pyright: ignore[reportPrivateUsage]
            "emphasis_re": _pattern_entry(c._EMPHASIS_RE),  # pyright: ignore[reportPrivateUsage]
            "prior_ref_re": _pattern_entry(c._PRIOR_REF_RE),  # pyright: ignore[reportPrivateUsage]
            "announcement_lead_re": _pattern_entry(c._ANNOUNCEMENT_LEAD_RE),  # pyright: ignore[reportPrivateUsage]
            "signal_threshold": c.CORRECTION_SIGNAL_THRESHOLD,
            "confidence_per_signal": c._CONFIDENCE_PER_SIGNAL,  # pyright: ignore[reportPrivateUsage]
        },
        "llm_classifier": {
            "system_prompt": _llm.SYSTEM_PROMPT,
            "user_message_sample": sample,
        },
    }


def compute_rule_set_hash() -> str | None:
    """Return the sha256 hex of the ingest classifiers' rule tables, uncached.

    The serialization is canonical JSON (sorted keys, no whitespace), so
    the digest depends only on what the tables hold, not on dict order or
    the hash seed. It returns None instead of raising when any input is
    unavailable, so ingest never fails over a missing digest.
    """
    try:
        blob = json.dumps(
            _rule_set_payload(), sort_keys=True, separators=(",", ":"),
            ensure_ascii=False,
        )
    except Exception:  # noqa: BLE001 - a digest must never break ingest
        return None
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@functools.cache
def rule_set_hash() -> str | None:
    """Return the ingest rule-set digest, computed once per process (#1658).

    Every production `record_ingest` call stamps it on its `ingest_log`
    row as `rule_set_hash`, and `aelf doctor` counts the rows whose
    digest differs from this one. See `compute_rule_set_hash`.
    """
    return compute_rule_set_hash()
