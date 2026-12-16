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
INGEST_CLASSIFIER_VERSION: Final[str] = "2.0.0"

# --- Syntactic / regex rule tables (#1937, v2.0.0) ----------------------
#
# Refit from R5 (#1937) Variant (a) (`classify_rules_tightened`): pure
# deterministic syntactic guards + regexes (#605 compliant, zero external
# weight blobs). Replaces the v1.1.0 bare keyword + 2-signal correction
# heuristic, which over-triggered `correction` / `requirement` on
# descriptive prose containing negation or modal words.

_DOC_SCHEMA_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:^---\s*\n"
    r"|^\|.+\|\s*\n\|[-:| ]+\|"
    r"|type\s*[∈=:]\s*\{?\"?(?:factual|requirement|correction|preference)"
    r"|\bbelief_(?:factual|requirement|correction|preference)\b)"
)
_MD_TABLE_ROW_RE: Final[re.Pattern[str]] = re.compile(r"^\|.+\|.+\|$", re.M)
_DATED_REPORT_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:as\s+of|measured|worked|found|hit|verified|confirmed)\s+\d{4}-\d{2}-\d{2}\b"
)
_CORR_LEAD_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:no\s*[,.!;:—–-]|nope(?![\w-])|wrong\b|(?:actually|instead)\b\s*[,—–:-]"
    r"|correction\s*[:(\[]|\[invalidated\]|\*\*correction\b)"
)
_CORR_STRONG_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:"
    r"\b(?:was|were|is|are)\s+(?:fundamentally\s+)?(?:wrong|incorrect|broken|stale|phantom|contaminated)\b"
    r"|\b(?:invalidated|falsified|superseded\s+by|supersedes)\b"
    r"|\binstead\s+of\b"
    r"|\binstead,\s+not\b"
    r"|\b(?:as\s+)?we\s+(?:agreed|decided|discussed)\b"
    r"|\bnot\s+[^.!?\n]{1,35}\s+as\s+(?:claimed|stated|previously|expected|said)\b"
    r"|\b(?:prior|previous|earlier)\s+[^.!?\n]{1,40}\s+(?:wrong|broken|stale|counted|claimed|asserted|missed|did\s+not)\b"
    r"|\bpremise\s+stale\b"
    r"|\b(?:actually|correction)\s*[:—–-]"
    r"|\bit\s+should\s+say\b[^.!?\n]{1,50}\bnot\b"
    r"|\bis\s+not\s+(?:a|an|the)\s+[^.!?\n]{1,30}\s*[—–-]\s*it\s+is\b"
    r"|\b(?:is|was|are)\s+about\s+[^.!?\n]{1,40},\s*not\s+\w"
    r"|\bis\s+\d+,\s*not\s+\d+\b"
    r")"
)
_CORR_KEEP_TERMS: Final[tuple[str, ...]] = (
    "invalidated",
    "wrong",
    "correction",
    "superseded",
    "broken",
    "we agreed",
    "we decided",
    "we discussed",
)
_PREF_STRONG_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:"
    r"\b(?:i|we)(?:'d\s+like|\s+(?:would\s+like|prefer|hate|love|want\s+to))\b"
    r"|\b(?:im|i'm|i\s+am)\s+interested\s+in\b"
    r"|\b(?:should\s+prefer|prefer\s+\(|prefer\s+to|prefer\s+using|preferable|preferably|favorite)\b"
    r"|^prefer(?:ence\s*:|\b)"
    r"|\b(?:reads\s+better|better\s+for\s+a|default\s+to\s+[a-z]+ing|would\s+be\s+worth|reasonable\s+defensive)\b"
    r")"
)
_PREF_PERSONAL_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:i'd\s+like|i\s+want|im\s+interested|prefer)\b"
)
_REQ_STRONG_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:"
    r"\b(?:must\s+not|mustn't|shall\s+not|should\s+never|should\s+always|do\s+not|don't|dont)\b"
    r"|\b(?:mandatory|forbidden|prohibited|hard\s+cap|hard\s+rules?|never-inline|ground\s+rule)\b"
    r"|\bnever\s+(?:use|call|run|edit|modify|commit|push|delete|touch|leave|allow|skip|bypass|expose|ignore|emit|write|read|trust|assume|poll|sleep|print|spawn|inline|exceed|build|keep|drop|merge)\b"
    r"|\balways\s+(?:use|run|check|verify|pass|include|set|keep|read|write|return|validate|enforce|open)\b"
    r"|\b(?:cannot|can't)\s+(?:override|extend|bypass|skip|commit|push|modify)\b"
    r")"
)
_REQ_MODAL_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:must|shall|should|needs?\s+to|required\s+to|have\s+to)\b"
    r"(?!\s+(?:have|be\s+because|be\s+that|be\s+the\s+case))"
)
# Hard obligation modals that survive speculative-float hedging ("maybe the
# commits must be signed.") while softer "should" floats ("maybe we should
# cache the tree.") still drop with persist=False.
_REQ_HARD_MODAL_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:must|shall)\b"
    r"(?!\s+(?:have|be\s+because|be\s+that|be\s+the\s+case))"
)
_IMP_VERBS: Final[str] = (
    r"(?:use|add|remove|update|follow|convert|make|do|try|run|keep|leave|report|"
    r"copy|stop|never|always|avoid|ensure|check|verify|prefer|pick|choose|write|"
    r"read|pass|set|call|open|close|wait|skip|drop|enforce|require|route|give|"
    r"ask|treat|limit|restrict|pin|put|create|build|test|push|merge|rebase|"
    r"install|send|remember|cite|record|output|return|cap|express|question|"
    r"email|review|pre-register)"
)
_REQ_IMP_LEAD_RE: Final[re.Pattern[str]] = re.compile(
    rf"^(?:[-*]\s+|\d+\.\s+)?{_IMP_VERBS}\b"
)
_REQ_COLON_IMP_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?::|;)\s*{_IMP_VERBS}\b"
)
_DESCRIPTIVE_SUBJECT_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:claim:|note:|summary:|pattern:|result:|status:|observed:|measured:|"
    r"for\s+example|the\s+(?:module|parser|function|class|script|store|test|"
    r"sim|system|article|paper|benchmark|code|doc|docs|issue|pr)\b)"
)
_EPISTEMIC_MUST_RE: Final[re.Pattern[str]] = re.compile(r"\b(?:must|should)\s+have\b")
_NON_IMP_LEAD_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:use\s+case|run\s+\d|make\s+sense|set\s+of|check\s+out|read\s+only|"
    r"open\s+issue|test\s+(?:failed|passed|run)|build\s+(?:failed|passed)|"
    r"review\s+(?:is|was|are|were)\b)"
)
_DESCRIPTIVE_REQ_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:is\s+required\s+for|(?:is|are)\s+required\b(?!\s+to))"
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


def _result(
    belief_type: str,
    source: str,
    *,
    persist: bool = True,
) -> ClassificationResult:
    """Build a ClassificationResult with source-adjusted Beta priors."""
    alpha, beta = get_source_adjusted_prior(belief_type, source)
    return ClassificationResult(
        belief_type=belief_type,
        alpha=alpha,
        beta=beta,
        persist=persist,
        pending_classification=True,
    )


def _is_doc_schema_or_table(text_lower: str) -> bool:
    """True when text is markdown frontmatter/table/schema documentation."""
    return (
        _DOC_SCHEMA_RE.search(text_lower) is not None
        or len(_MD_TABLE_ROW_RE.findall(text_lower)) >= 2
    )


def _is_correction_type(text_lower: str) -> bool:
    """True when text leads with or strongly states a correction."""
    has_lead = _CORR_LEAD_RE.search(text_lower) is not None
    if not has_lead and _CORR_STRONG_RE.search(text_lower) is None:
        return False
    return not (
        not has_lead
        and _REQ_STRONG_RE.search(text_lower) is not None
        and not any(term in text_lower for term in _CORR_KEEP_TERMS)
    )


def _classify_preference_or_requirement(text_lower: str) -> str | None:
    """Return preference or requirement when a preference pattern matches."""
    if _PREF_STRONG_RE.search(text_lower) is None:
        return None
    if (
        _REQ_STRONG_RE.search(text_lower) is not None
        and _PREF_PERSONAL_RE.search(text_lower) is None
    ):
        return BELIEF_REQUIREMENT
    return BELIEF_PREFERENCE


def _is_weak_requirement(text_lower: str) -> bool:
    """True for unguarded imperative or modal requirement phrasing."""
    if text_lower.endswith("?") or _DESCRIPTIVE_SUBJECT_RE.match(text_lower) is not None:
        return False
    has_imp = (
        _REQ_IMP_LEAD_RE.match(text_lower) is not None
        or _REQ_COLON_IMP_RE.search(text_lower) is not None
    )
    if has_imp and _NON_IMP_LEAD_RE.match(text_lower) is None:
        return True
    return (
        _REQ_MODAL_RE.search(text_lower) is not None
        and _EPISTEMIC_MUST_RE.search(text_lower) is None
        and _DESCRIPTIVE_REQ_RE.search(text_lower) is None
    )


def _is_hard_modal_requirement(text_lower: str) -> bool:
    """True for hard obligation modals (`must`/`shall`) in hedged sentences."""
    return (
        not text_lower.endswith("?")
        and _DESCRIPTIVE_SUBJECT_RE.match(text_lower) is None
        and _REQ_HARD_MODAL_RE.search(text_lower) is not None
        and _EPISTEMIC_MUST_RE.search(text_lower) is None
        and _DESCRIPTIVE_REQ_RE.search(text_lower) is None
    )


def _classify_typed_non_float(text_lower: str) -> str | None:
    """Evaluate doc-schema, correction, preference, dated-report, and strong req."""
    if _is_doc_schema_or_table(text_lower):
        return (
            BELIEF_CORRECTION
            if _CORR_LEAD_RE.search(text_lower) is not None
            else BELIEF_FACTUAL
        )
    if _is_correction_type(text_lower):
        return BELIEF_CORRECTION
    pref_or_req = _classify_preference_or_requirement(text_lower)
    if pref_or_req is not None:
        return pref_or_req
    if _DATED_REPORT_RE.match(text_lower) is not None:
        return BELIEF_FACTUAL
    if _REQ_STRONG_RE.search(text_lower) is not None:
        return BELIEF_REQUIREMENT
    return None


# The steps of `classify_sentence`, in evaluation order. The rule-set
# digest hashes this tuple and the pattern tables, so it changes when
# one of them changes. It doesn't see an edit to the logic of
# `classify_sentence`: when you reorder the steps, update this tuple so
# that `aelf doctor` counts the rows typed under the earlier order.
_STEP_ORDER: Final[tuple[str, ...]] = (
    "empty",
    "question",
    "doc_schema_or_table",
    "correction",
    "preference",
    "dated_report",
    "strong_requirement",
    "speculative_float",
    "weak_requirement",
    "factual",
)


# --- Public API -----------------------------------------------------------


def classify_sentence(text: str, source: str) -> ClassificationResult:
    """Synchronous, deterministic classification (v2.0.0 syntactic refit, #1937).

    Pipeline (in evaluation order):
    1. Empty / whitespace-only -> factual, persist=False.
    2. Question form -> factual, persist=False.
    3. Doc-schema / markdown table guard -> correction if leading correction,
       else factual.
    4. Leading or strong correction -> correction (unless non-leading strong
       requirement overrides without keep terms).
    5. Explicit preference -> preference (unless non-personal strong
       requirement overrides).
    6. Dated report lead -> factual.
    7. Strong requirement -> requirement.
    8. Speculative float (#1081) -> factual, persist=False (unless hard
       `must`/`shall` obligation modal survives hedging).
    9. Unguarded imperative or modal requirement (excluding descriptive
       subjects, epistemic `must/should have`, and `is/are required`) ->
       requirement.
    10. Default -> factual.

    `_STEP_ORDER` names these steps in this order for the rule-set
    digest; keep the two in step.

    Always sets pending_classification=True in v1.0; the host-handshake
    path that flips it to False ships at v0.6.0.

    Pure function. No I/O, no third-party deps, deterministic for any
    (text, source) pair.
    """
    text_lower = text.lower().strip()

    if not text_lower or _is_question(text_lower):
        return _result(BELIEF_FACTUAL, source, persist=False)

    typed = _classify_typed_non_float(text_lower)
    if typed is not None:
        return _result(typed, source)

    if _is_speculative_float(text_lower):
        if _is_hard_modal_requirement(text_lower):
            return _result(BELIEF_REQUIREMENT, source)
        return _result(BELIEF_FACTUAL, source, persist=False)

    if _is_weak_requirement(text_lower):
        return _result(BELIEF_REQUIREMENT, source)

    return _result(BELIEF_FACTUAL, source)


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
            "doc_schema_re": _pattern_entry(_DOC_SCHEMA_RE),
            "md_table_row_re": _pattern_entry(_MD_TABLE_ROW_RE),
            "dated_report_re": _pattern_entry(_DATED_REPORT_RE),
            "corr_lead_re": _pattern_entry(_CORR_LEAD_RE),
            "corr_strong_re": _pattern_entry(_CORR_STRONG_RE),
            "corr_keep_terms": list(_CORR_KEEP_TERMS),
            "pref_strong_re": _pattern_entry(_PREF_STRONG_RE),
            "pref_personal_re": _pattern_entry(_PREF_PERSONAL_RE),
            "req_strong_re": _pattern_entry(_REQ_STRONG_RE),
            "req_modal_re": _pattern_entry(_REQ_MODAL_RE),
            "req_hard_modal_re": _pattern_entry(_REQ_HARD_MODAL_RE),
            "req_imp_lead_re": _pattern_entry(_REQ_IMP_LEAD_RE),
            "req_colon_imp_re": _pattern_entry(_REQ_COLON_IMP_RE),
            "descriptive_subject_re": _pattern_entry(_DESCRIPTIVE_SUBJECT_RE),
            "epistemic_must_re": _pattern_entry(_EPISTEMIC_MUST_RE),
            "non_imp_lead_re": _pattern_entry(_NON_IMP_LEAD_RE),
            "descriptive_req_re": _pattern_entry(_DESCRIPTIVE_REQ_RE),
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
