"""Mechanical (subject, relation, object) triple extraction from prose.

Pure regex over a fixed pattern bank. No POS tagger, no embedding,
no LLM. The one call site is the context-rebuilder's query-enrichment
pass (`rebuild_log.py`), which adds each triple's phrases to the query
it records for a prompt. Nothing stores the triples.

`extract_triples(text)` -> list[Triple] is pure, with no store
side-effects. See docs/design/triple_extractor.md.

Pattern set is intentionally narrow (six relation families). The
roadmap notes a minimal set + a future health metric that surfaces
"X messages parsed; Y triples produced" so users can see when their
corpus needs broader patterns.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Final

# `np_pattern` is a leaf module (no aelfrice imports) so
# `entity_extractor` can share the NP regex without closing a
# store ↔ extractors cycle through this module (#499).
from aelfrice.np_pattern import NOUN_PHRASE_PATTERN, _NP
from aelfrice.models import (
    EDGE_CITES,
    EDGE_CONTRADICTS,
    EDGE_DERIVED_FROM,
    EDGE_RELATES_TO,
    EDGE_SUPERSEDES,
    EDGE_SUPPORTS,
    EDGE_TEMPORAL_NEXT,
)

# Module-local relation labels for phrase groups whose edge types left
# `models.EDGE_TYPES` (#2051). `rebuild_log` still calls `extract_triples`
# to enrich its query with subject/object phrases, so the phrase patterns
# stay with these local labels.
_RELATION_IMPLEMENTS: Final[str] = "IMPLEMENTS"
_RELATION_TESTS: Final[str] = "TESTS"

ANCHOR_CONTEXT_TARGET: Final[int] = 80
"""Soft target for anchor_text length — match span plus a little
surrounding prose if the match itself is shorter. Spec calls for
~80 chars; the absolute cap is enforced by `Edge.anchor_text` itself
(ANCHOR_TEXT_MAX_LEN at the dataclass boundary)."""


@dataclass(frozen=True)
class Triple:
    """One extracted (subject, relation, object) tuple.

    `subject` and `object` are short noun phrases drawn from the
    source prose. `relation` is an `EDGE_TYPES` name or a module-local
    label (`_RELATION_IMPLEMENTS`, `_RELATION_TESTS`). `anchor_text`
    is the citing prose's literal phrasing for the relationship —
    typically the matched substring of `text` plus a little context.
    """
    subject: str
    relation: str
    object: str
    anchor_text: str


# --- Pattern bank --------------------------------------------------------


def _np(group_name: str) -> str:
    """Build a named non-greedy noun-phrase capture group."""
    return rf"(?P<{group_name}>{_NP})"


# Each entry: (compiled regex, edge_type, swap_subject_object).
# swap=True flips subject/object so passive forms ("X is supported by Y")
# emit the canonical (active-voice) ordering with X as subject and Y as
# object — matching the active-voice form's semantics.
@dataclass(frozen=True)
class _RelationPattern:
    regex: re.Pattern[str]
    edge_type: str
    swap: bool
    # The verb phrase this pattern was built from. Nothing reads it now,
    # but the `_PATTERNS` digest pin in `detector_thresholds` covers it.
    template: str


def _compile_pattern(
    template: str,
    edge_type: str,
    *,
    swap: bool = False,
) -> _RelationPattern:
    """Compile a template like 'supports' or 'is supported by' into a
    full regex with NP captures around it. The verb phrase tokens are
    space-separated; `\\s+` is inserted between each so multi-space
    inputs still match.
    """
    verb_pattern = r"\s+".join(re.escape(t) for t in template.split())
    full = rf"(?<![\w-]){_np('subject')}\s+{verb_pattern}\s+{_np('object')}"
    regex = re.compile(full, re.IGNORECASE)
    return _RelationPattern(
        regex=regex,
        edge_type=edge_type,
        swap=swap,
        template=template,
    )


def _build_pattern(
    template: str,
    edge_type: str,
    *,
    swap: bool = False,
) -> tuple[str, str, bool]:
    """Return a lazy pattern spec compiled on demand by `extract_triples` (#1934)."""
    return (template, edge_type, swap)


_PATTERN_SPECS: Final[tuple[tuple[str, str, bool], ...]] = (
    _build_pattern("supports", EDGE_SUPPORTS),
    _build_pattern("is supported by", EDGE_SUPPORTS, swap=True),
    _build_pattern("cites", EDGE_CITES),
    _build_pattern("mentions", EDGE_CITES),
    _build_pattern("contradicts", EDGE_CONTRADICTS),
    _build_pattern("disagrees with", EDGE_CONTRADICTS),
    _build_pattern("supersedes", EDGE_SUPERSEDES),
    _build_pattern("replaces", EDGE_SUPERSEDES),
    _build_pattern("relates to", EDGE_RELATES_TO),
    _build_pattern("is related to", EDGE_RELATES_TO),
    _build_pattern("is derived from", EDGE_DERIVED_FROM),
    _build_pattern("is based on", EDGE_DERIVED_FROM),
    _build_pattern("extends", EDGE_DERIVED_FROM),
    # Implementation-spec phrases kept for `rebuild_log` query enrichment
    # under the module-local `_RELATION_IMPLEMENTS` label (#2051):
    # "implements" / "is an implementation of" / "realizes" / "fulfills"
    # match when the subject satisfies or concretizes the object spec.
    _build_pattern("implements", _RELATION_IMPLEMENTS),
    _build_pattern("is an implementation of", _RELATION_IMPLEMENTS),
    _build_pattern("realizes", _RELATION_IMPLEMENTS),
    _build_pattern("fulfills", _RELATION_IMPLEMENTS),
    # TEMPORAL_NEXT: source = temporal successor, target = temporal predecessor.
    # "follows" / "comes after" / "is after" / "succeeds" all express
    # that the subject belief occurred or applies chronologically after
    # the object belief. Patterns require multi-token verb phrases or
    # unambiguous verbs to avoid over-firing on common prose ("after"
    # alone, "next" alone, bare "follows" with a direct object).
    _build_pattern("follows", EDGE_TEMPORAL_NEXT),
    _build_pattern("comes after", EDGE_TEMPORAL_NEXT),
    _build_pattern("is after", EDGE_TEMPORAL_NEXT),
    _build_pattern("succeeds", EDGE_TEMPORAL_NEXT),
    # Test-coverage phrases kept for `rebuild_log` query enrichment
    # under the module-local `_RELATION_TESTS` label (#2051):
    # "tests" / "is a test for" / "is test of" / "covers" match when
    # the subject exercises the object.
    _build_pattern("tests", _RELATION_TESTS),
    _build_pattern("is a test for", _RELATION_TESTS),
    _build_pattern("is test of", _RELATION_TESTS),
    _build_pattern("covers", _RELATION_TESTS),
)

_PATTERN_CACHE: list[_RelationPattern | None] = [None] * len(_PATTERN_SPECS)
_patterns_all: tuple[_RelationPattern, ...] | None = None
_verb_prefilter_re: re.Pattern[str] | None = None
_VERB_ITEM_RES: list[re.Pattern[str] | None] = [None] * len(_PATTERN_SPECS)


def _verb_regex_source(template: str) -> str:
    return r"\s+".join(re.escape(t) for t in template.split())


def _get_verb_prefilter() -> re.Pattern[str]:
    global _verb_prefilter_re
    if _verb_prefilter_re is None:
        alts = "|".join(_verb_regex_source(t) for t, _, _ in _PATTERN_SPECS)
        _verb_prefilter_re = re.compile(rf"\b(?:{alts})\b", re.IGNORECASE)
    return _verb_prefilter_re


def _get_pattern(idx: int) -> _RelationPattern:
    pat = _PATTERN_CACHE[idx]
    if pat is None:
        template, edge_type, swap = _PATTERN_SPECS[idx]
        pat = _compile_pattern(template, edge_type, swap=swap)
        _PATTERN_CACHE[idx] = pat
    return pat


def _get_all_patterns() -> tuple[_RelationPattern, ...]:
    global _patterns_all
    if _patterns_all is None:
        _patterns_all = tuple(_get_pattern(i) for i in range(len(_PATTERN_SPECS)))
    return _patterns_all


def __getattr__(name: str) -> Any:
    if name == "_PATTERNS":
        return _get_all_patterns()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# --- Extraction -----------------------------------------------------------


def _normalize_phrase(phrase: str) -> str:
    """Trim + collapse whitespace, so two triples that disagree only in
    whitespace carry the same phrase."""
    return " ".join(phrase.split())


def _expand_anchor(text: str, start: int, end: int) -> str:
    """Return `text[start:end]` widened to ~ANCHOR_CONTEXT_TARGET chars
    if the raw match is shorter, breaking on word boundaries.

    The widening keeps the citing prose's framing intact when the
    match itself is just "X supports Y" — useful for downstream
    anchor-aware retrieval that wants the surrounding clause.
    """
    span = text[start:end]
    if len(span) >= ANCHOR_CONTEXT_TARGET:
        return span
    extra = ANCHOR_CONTEXT_TARGET - len(span)
    left_budget = extra // 2
    right_budget = extra - left_budget
    new_start = max(0, start - left_budget)
    new_end = min(len(text), end + right_budget)
    while new_start > 0 and text[new_start].isalnum():
        new_start -= 1
    while new_end < len(text) and text[new_end].isalnum():
        new_end += 1
    return text[new_start:new_end].strip()


def extract_triples(text: str) -> list[Triple]:
    """Extract (subject, relation, object) triples from `text`.

    Returns the triples in left-to-right order of their match start
    in the input. Overlapping matches from different patterns are
    each reported. Empty / non-relational input returns an empty list.
    """
    if not text:
        return []
    if _get_verb_prefilter().search(text) is None:
        return []
    triples: list[Triple] = []
    for idx in range(len(_PATTERN_SPECS)):
        verb_re = _VERB_ITEM_RES[idx]
        if verb_re is None:
            verb_re = re.compile(
                rf"\b{_verb_regex_source(_PATTERN_SPECS[idx][0])}\b",
                re.IGNORECASE,
            )
            _VERB_ITEM_RES[idx] = verb_re
        if verb_re.search(text) is None:
            continue
        pat = _get_pattern(idx)
        for m in pat.regex.finditer(text):
            subj_raw = m.group("subject")
            obj_raw = m.group("object")
            subj = _normalize_phrase(subj_raw)
            obj = _normalize_phrase(obj_raw)
            if not subj or not obj:
                continue
            anchor = _expand_anchor(text, m.start(), m.end())
            if pat.swap:
                subj, obj = obj, subj
            triples.append(Triple(
                subject=subj, relation=pat.edge_type,
                object=obj, anchor_text=anchor,
            ))
    triples.sort(key=lambda t: text.find(t.anchor_text))
    return triples
