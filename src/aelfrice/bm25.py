# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownVariableType=false, reportUnknownParameterType=false, reportMissingTypeStubs=false, reportOptionalSubscript=false, reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""BM25F sparse-matvec retrieval index (v1.5.0, #148).

Augments standard BM25 over each belief's own content with
**incoming-edge anchor text** as a weighted secondary stream
(BM25F per Robertson 2004), and replaces the per-document Python
scoring loop with a single sparse matvec over a precomputed
``(n_docs × n_terms)`` term-frequency matrix.

Two complementary changes:

1. **Quality lever — anchor-text augmentation.** Each belief's
   indexed document is its own tokens plus the concatenation of
   its incoming edges' anchor-text tokens, replicated by a fixed
   weight ``W`` (default ``W = 3``). The stream-replication form
   is BM25F-compatible because BM25's length-normalisation
   absorbs the inflated token count correctly. Vocab-shifted
   beliefs that would be unreachable by BM25 over their own text
   become recoverable through their citers' anchor text.
2. **Latency lever — sparse matvec.** The index materialises
   ``(n_docs × n_terms)`` scipy.sparse CSR `tf`, the per-document
   document length vector `dl`, and the per-term inverse-document-
   frequency vector `idf`. Per-query cost is one sparse matvec
   plus a length-normalisation broadcast — constant overhead per
   query rather than O(n_docs) Python work.

`BM25Index` is the **default L1 lane** since v1.7.0: the
`use_bm25f_anchors` flag defaults to True per the #154 bench
evidence (see `resolve_use_bm25f_anchors` in `aelfrice.retrieval`,
precedence step 4). The standard FTS5 BM25 path in
`aelfrice.store.search_beliefs` remains available by disabling the
flag — set `AELFRICE_BM25F=0`, pass `use_bm25f_anchors=False`, or
write `[retrieval] use_bm25f_anchors = false` in `.aelfrice.toml`.

The module imports numpy + scipy unconditionally. The v1.5.0
release promotes both to runtime deps; see CHANGELOG and
`pyproject.toml` for the dep-policy break.
"""
from __future__ import annotations

import bisect
import hashlib
import heapq
import io
import math
import os
import re
import struct
import sys
import tempfile
import unicodedata
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    import numpy as np
    import scipy.sparse as sp
else:
    class _LazyModuleProxy:
        """Defer numpy/scipy imports until attribute access (e.g. get_type_hints)."""

        __slots__ = ("_mod", "_module_name")

        def __init__(self, module_name: str) -> None:
            self._module_name = module_name
            self._mod: Any = None

        def __getattr__(self, item: str) -> Any:
            if self._mod is None:
                import importlib  # noqa: PLC0415

                self._mod = importlib.import_module(self._module_name)
            return getattr(self._mod, item)

    np = _LazyModuleProxy("numpy")
    sp = _LazyModuleProxy("scipy.sparse")

from aelfrice.models import Belief
from aelfrice.scoring import (
    DEFAULT_DIRICHLET_MU,
    DIRICHLET_MU_FLOOR,
    PARTIAL_BAYESIAN_BM25_FLOOR,
    dirichlet_ql_score,
)
from aelfrice.sidecar_outcome import (
    SIDECAR_FRESH,
    SIDECAR_FULL_REBUILD,
    SIDECAR_INCREMENTAL,
    SIDECAR_OUTCOMES,
    _record_sidecar_outcome,
    last_sidecar_outcome,
    reset_sidecar_outcome,
)
from aelfrice.store import MemoryStore

# v1.7.0 #154: Porter stemmer for FTS5 parity. snowballstemmer's
# "porter" implementation is the original Porter (1980) algorithm,
# which matches SQLite FTS5's `tokenize='porter unicode61'` behavior
# closely enough that q="banana" against content "bananas" hits in
# both lanes. Lazily constructed on first `_stem()` call so lightweight
# imports (`from aelfrice.bm25 import tokenize`, `sidecar_anchor_weight`)
# avoid importing snowballstemmer / numpy / scipy (#1913).
_porter_stemmer_instance: Any = None


def _get_porter_stemmer() -> Any:
    global _porter_stemmer_instance
    if _porter_stemmer_instance is None:
        import snowballstemmer  # noqa: PLC0415

        _porter_stemmer_instance = snowballstemmer.stemmer("porter")
    return _porter_stemmer_instance


@lru_cache(maxsize=65_536)
def _stem(token: str) -> str:
    """LRU-memoised Porter stem.

    snowballstemmer's `stemWord` is pure-Python and slow per-call
    (~10-30 µs); at 10k+ beliefs the per-doc tokenisation dominates
    the BM25Index build. Real corpora have small vocabulary
    relative to total tokens (Zipfian), so a 64K-entry LRU has very
    high hit rate after warm-up. Cache is module-global; reset on
    process exit.

    The length guards reproduce SQLite's, and they are the larger half
    of #1348. `fts5_porter_tokenizer` leaves a token alone unless it is
    3..64 **bytes** long; snowballstemmer stems it regardless. That
    single disagreement covers only 64 of 21,751 vocabulary terms, but
    the terms it covers are the most frequent words in English — `is`
    stemmed to `i` 14,021 times on the live store, `as` to `a` 3,670,
    and `s` to the empty string 5,426 — so it reaches 31.26% of
    *documents*. Fixing the word class alone leaves all of it in place.

    Bytes, not characters, and measured on the already-folded token:
    `μs` is two characters but three bytes and IS stemmed, while `és`
    folds to `es` (two bytes) and is not.
    """
    n_bytes = len(token.encode("utf-8"))
    if n_bytes < 3 or n_bytes > 64:
        return token
    return _get_porter_stemmer().stemWord(token)

# Default weight for the incoming-anchor token stream, per the #148
# spec. Synthetic-graph evaluation at N=50k under a 15%-vocab-shifted
# regime: rank of vocab-shifted relevant beliefs drops from ~132 to
# ~14 with W=3; clean queries also lift (NDCG@10 ~0.61 -> ~0.77).
DEFAULT_ANCHOR_WEIGHT: Final[int] = 3

# Standard BM25 hyperparameters (Robertson & Walker 1994).
DEFAULT_K1: Final[float] = 1.5
DEFAULT_B: Final[float] = 0.75

# Per-field length-normalisation strength for the anchor stream (#1180),
# used only when `per_field=True`.
#
# Held equal to `DEFAULT_B` deliberately. The per-field split already
# changes the functional form, so the bench that gates the flip has to
# attribute its result to exactly one change; giving the anchor stream a
# different `b` at the same time would confound "fields were separated"
# with "the anchor stream is normalised more/less strongly". 0.75 is also
# the value implied by the worked example in #1180 — it reproduces that
# issue's stated target figures (uncited 0.5714 / cited 0.7835) exactly.
#
# The constraint that matters is `b_anchor > 0`. At `b_anchor = 0` the
# anchor stream pays no length penalty and its contribution grows
# linearly with citation volume; any positive value bounds it, because
# `dl_anchor` grows in step with `tf_anchor` for a constant-density
# stream. Tuning it away from 0.75 is a separate, separately-benched
# decision.
DEFAULT_B_ANCHOR: Final[float] = DEFAULT_B

# Above this fraction of the corpus changed, `update_from` declines and
# the caller does a full build (#1199). Reusing a row is not free — it
# costs a fingerprint compare, a gather and a column remap — so past
# roughly half the corpus the bookkeeping exceeds the tokenisation it
# saves. The measured working case is nowhere near it: ~37 writes per
# retrieval-running prompt against ~45k documents is a change ratio
# under 0.1%.
DEFAULT_MAX_CHANGE_RATIO: Final[float] = 0.5

# Query-term-frequency saturation (Robertson & Walker 1994's `k3`,
# the query-side analogue of `k1`). `score()` weights each query
# term by ``idf * (k3 + 1) * qf / (k3 + qf)``.
#
# `k3 = 0` collapses that factor to exactly 1.0 for every qf >= 1, so
# the default reproduces the pre-#1166 scoring **byte-for-byte** — the
# old code assigned `q_vec[j] = idf[j]` and thereby discarded qf
# entirely. Keeping 0.0 as the default makes the qf mechanism inert
# until an operator flips it, which is deliberate: three shipped
# components encode their boost as term repetition
# (`query_understanding.entity_expand`, `query_understanding.idf_clip`,
# and `hook._build_conversation_aware_query`) and have therefore been
# no-ops on this lane since it became the default. Turning them on is a
# retrieval-quality change whose constants were tuned against the FTS5
# lane, so the flip is bench-gated separately rather than ridden in on
# this bug fix. Set `AELFRICE_BM25_K3` / `[retrieval] bm25_k3` to opt in;
# k3 ~ 8 gives qf=2 -> 1.8x and qf=3 -> 2.45x, close to the linear
# weighting those components assume.
DEFAULT_K3: Final[float] = 0.0

# Default top-K for the score() return when the caller omits it.
# Mirrors `aelfrice.retrieval.DEFAULT_L1_LIMIT` so a drop-in swap of
# the FTS5 path for the BM25Index path returns the same result count
# by default.
DEFAULT_TOP_K: Final[int] = 50

# Tokenisation regex for `tokenize()` — `\w+` over Unicode. This is the
# word-form-preserving vocabulary; it deliberately keeps `_` inside a
# token so `snake_case` identifiers survive whole. Its consumers
# (`consolidate` blocking shingles, `dedup`, `relationship_detector`,
# `query_understanding.strategy`) compare against their own vocabularies
# and have no parity obligation to FTS5, so #1348 left it alone.
_TOKEN_PATTERN: Final[re.Pattern[str]] = re.compile(r"\w+", re.UNICODE)

# Tokenisation regex for `tokenize_stemmed()` — the BM25F *index* lane,
# which does have a parity obligation: it must key its vocabulary the
# same way `beliefs_fts` (declared `porter unicode61`, `store.py`) keys
# its own, or the two lanes describe different corpora.
#
# `[^\W_]+` is `\w+` minus the underscore, because unicode61 treats `_`
# as a separator: `ADD_TO_LIST` indexes as `add`/`to`/`list`, not as one
# opaque term. That single character is the bulk of the fix — measured
# over 44,683 live beliefs it takes tokeniser-attributable divergence
# from 22.52% of documents to 0.07%.
#
# No Python character class reproduces unicode61's word class exactly
# (they disagree on 3,368 assigned codepoints, mostly `So` symbols that
# unicode61 counts as word characters). The residual is stated rather
# than chased — see `benchmarks/bm25_fts5_divergence.py`, which measures
# it against a real FTS5 table.
#
# Pinned by `tests/test_bm25_fts5_parity_1348.py`, which compares this
# against terms an actual `fts5vocab` reports and asserts its own corpus
# would fail under the old rule. The comment that used to sit here cited
# `test_w0_equivalence_with_fts5`, which never existed; do not replace
# this reference with a test name without checking that it resolves.
_FTS5_TOKEN_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"[^\W_]+", re.UNICODE,
)

# Pure grammatical articles, copulas, do-support, and wh-words ignored on
# the query side ONLY when both (1) their corpus IDF is at or below
# ln(2) (meaning df >= N/2 in this corpus) and (2) at least one other
# in-vocabulary query token remains. Negation ("not"), pronouns ("it"),
# and modal verbs stay intact (#2042).
_HALF_CORPUS_IDF: Final[float] = math.log(2.0) + 1e-6
_high_df_stopword_stems_cache: frozenset[str] | None = None
_HIGH_DF_STOPWORD_WORDS: Final[tuple[str, ...]] = (
    "a", "an", "the", "is", "are", "was", "were", "be", "been",
    "being", "am", "do", "does", "did", "how", "what", "which",
    "who", "whom", "whose", "when", "where", "why",
)


def _high_df_stopword_stems() -> frozenset[str]:
    global _high_df_stopword_stems_cache
    if _high_df_stopword_stems_cache is None:
        _high_df_stopword_stems_cache = frozenset(
            _stem(w) for w in _HIGH_DF_STOPWORD_WORDS
        )
    return _high_df_stopword_stems_cache


def __getattr__(name: str) -> Any:
    if name == "_PORTER_STEMMER":
        return _get_porter_stemmer()
    if name == "_HIGH_DF_STOPWORD_STEMS":
        return _high_df_stopword_stems()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# Serialisation magic + version. Bumped if the on-disk layout
# changes incompatibly. The format is documented in
# `BM25Index.serialize` / `BM25Index.deserialize`.
_SERIALIZE_MAGIC: Final[bytes] = b"AELFBM25"
# v2 (#1135): k1/b/avgdl widened float32 -> float64 so a deserialised
# index scores byte-identically to a fresh build. No v1 blobs exist in
# the wild — nothing called serialize() before the sidecar cache.
# v3 (#1166): appends `k3` (float64). Like k1/b it is a scoring-time
# parameter carried on the index, so a sidecar written under one k3
# must not be reused under another. v2 blobs DO exist in the wild;
# `_load_sidecar` rejects a version mismatch and rebuilds, so the
# upgrade costs one rebuild per store and never mis-scores.
# v4 (#1180): appends `per_field` (uint8), `b_anchor` + `avgdl_anchor`
# (float64), and the anchor stream's `dl_anchor` / `tf_anchor` arrays.
# The anchor arrays are empty in legacy (`per_field=False`) blobs, so the
# size cost of the bump is 17 bytes there. Same rebuild-on-mismatch
# posture as v3.
# v5 (#1199): appends the per-document source fingerprints that let
# `update_from` re-tokenise only the documents whose indexed text
# actually changed. 16 bytes per belief; a rebuild without them is
# still correct, just not incremental.
# v6 (#1348): no bytes changed. The bump is a validity token for the
# *tokenisation* the rows were built under, and it is load-bearing —
# do not "clean it up" because the layout looks identical to v5.
# Nothing else in `_load_sidecar` describes the tokenizer, and
# `store_generation()` moves only on belief/edge mutation, so a code
# upgrade alone would hand the new query tokenizer an index keyed by
# the old one and every disagreeing term would silently match nothing.
# The #1199 fingerprints cannot cover this either: they digest the
# source text, not the tokens, so `update_from` would rebuild nothing
# and return a hybrid index. Rejecting the blob at deserialize is what
# closes both paths. Costs one rebuild per store, same posture as v3.
# v7 (#1933): appends T0 Dirichlet Query-Likelihood collection and doc
# stats (`total_tokens`, `vocab_size`, `cf`, `dl_log1p`) so warm sidecar
# reload supplies O(1) collection frequencies and log1p-saturated doc
# lengths without rescanning the corpus. Older v6 blobs are rejected on
# load and cleanly rebuilt.
# v8: appends canonical CSC (column-compressed, term -> postings) blocks
# for `tf` (and `tf_anchor` when `per_field=True`) plus a fixed-size
# trailing offset table so `BM25ColdReader` can score queries directly
# from a fresh sidecar using only the Python standard library (zero
# numpy/scipy imports, zero CSR scan). Older v7 blobs are rejected on
# load and cleanly rebuilt once into v8.
_SERIALIZE_VERSION: Final[int] = 8
_V8_HEADER_STRUCT: Final[struct.Struct] = struct.Struct("=8sIi4d2Q")
_V8_PER_FIELD_STRUCT: Final[struct.Struct] = struct.Struct("=B2d")
_V8_QL_HEADER_STRUCT: Final[struct.Struct] = struct.Struct("=2Q")
_V8_FOOTER_MAGIC: Final[bytes] = b"AELFCSC8"
_V8_FOOTER_STRUCT: Final[struct.Struct] = struct.Struct("=9QI8s")
_F32_STRUCT: Final[struct.Struct] = struct.Struct("=f")


def _f32(x: float) -> float:
    """Round a Python float to IEEE-754 binary32 (matches numpy float32)."""
    return float(_F32_STRUCT.unpack(_F32_STRUCT.pack(x))[0])


def _quantize_bm25_score(score: float) -> float:
    """Round float64 BM25 score to 12 decimals so cross-arch FMA 1-ULP noise cannot break ties."""
    rounded = round(score, 12)
    return rounded if rounded > 0.0 else score


def tokenize(text: str) -> list[str]:
    """Lowercase + Unicode-word tokenisation. No stemming.

    Returned tokens are the canonical form used by callers that need
    word-form-preserving tokens (e.g.,
    `aelfrice.relationship_detector` matches against unstemmed
    quantifier tokens like ``"always"`` and ``"rarely"``). Two pieces
    of text that differ only in case or punctuation tokenise
    identically. Empty / whitespace-only input returns ``[]``.

    BM25 indexing uses `tokenize_stemmed()` instead — that's where
    Porter stemming lives so `q="banana"` matches content `"bananas"`
    on the BM25F path (FTS5 already stems).
    """
    if not text:
        return []
    return [m.group(0).lower() for m in _TOKEN_PATTERN.finditer(text)]


# The complete set of combining marks a bare `unicode61` declaration
# removes — `remove_diacritics=1`, which is what `beliefs_fts` gets.
# Derived by probing SQLite itself rather than from the Unicode
# categories, and re-derived on every test run by
# `test_removed_marks_matches_sqlite`.
#
# The size is the point. Only these 25 marks are *removed*; unicode61
# treats 628 other combining marks as token **separators**, so stripping
# a mark it does not remove concatenates two tokens FTS5 keeps apart.
# That is why this is a set membership test and not
# `unicodedata.combining(ch)` — the categorical test is wrong for 628 of
# 653 marks, across Hebrew points, Arabic harakat, Devanagari matras and
# Khmer.
_REMOVED_MARKS: Final[frozenset[str]] = frozenset(
    chr(cp) for cp in (
        0x300, 0x301, 0x302, 0x303, 0x304, 0x306, 0x307, 0x308,
        0x309, 0x30A, 0x30B, 0x30C, 0x30F, 0x311, 0x31B, 0x323,
        0x324, 0x325, 0x326, 0x327, 0x328, 0x32D, 0x32E, 0x330,
        0x331,
    )
)


def _fold_diacritics(text: str) -> str:
    """Remove the diacritics `unicode61` removes — and only those.

    Per character, never over the whole string. A blanket `NFD` +
    strip-every-combining-mark is wrong in two independent ways, both
    measured against a real `porter unicode61` table before this was
    written:

    * It strips the 628 marks unicode61 uses as **separators**, welding
      together tokens FTS5 splits. ``"الوَلَد"`` became one token where
      FTS5 yields three; Hebrew, Devanagari and Khmer behave the same.
    * NFD is a normalisation change, not just a fold, and it reaches
      12,189 codepoints carrying no combining mark at all — every one of
      the 11,172 Hangul syllables decomposes into conjoining jamo, which
      are ``Lo`` and so survive a combining-mark filter. ``"한국어"`` came
      out as jamo that print identically to the syllables, compare
      unequal, and match no row in ``beliefs_fts``.

    Only a base plus **exactly one** removed mark folds. Two marks is
    the documented limit of ``remove_diacritics=1``: SQLite leaves
    ``"ǖ"`` (U+01D5, u + diaeresis + macron) alone, and so does this.

    A standalone mark in the set is dropped, because unicode61 drops it:
    decomposed ``"áb"`` is the single token ``"ab"`` to FTS5. A
    standalone mark outside the set is kept, and `_FTS5_TOKEN_PATTERN`
    then splits on it — which is what unicode61 does with it.

    The **base must be an ASCII letter**, and that condition is the whole
    difference between folding Latin and corrupting everything else.
    ``remove_diacritics=1`` is a per-*codepoint* fold table, not a
    per-*mark* rule: `_REMOVED_MARKS` is learned by probing with an ASCII
    base, so it establishes "U+0301 is removable **after a**", which is
    simply not evidence about U+0301 after alpha or after ie. SQLite has
    no fold entry for those, and applying the mark set across scripts
    turned ``"мой"`` into ``"мои"``, ``"ёлка"`` into ``"елка"`` and
    ``"πότε"``/``"ποτέ"`` into a single ``"ποτε"`` — collapsing two
    distinct Greek words into one term, which is a precision loss inside
    the lane rather than a cross-lane gap.

    Swept exhaustively against the oracle. The 727 codepoints whose NFD
    is a base plus exactly one mark partition exactly:

        375  folded to the base
        284  kept as-is
         67  separators, producing no single token
          1  U+1E9B (see the residual below)
        ---
        727

    The 375 are exactly those with an ASCII base — no false folds, no
    false keeps — which is why the test pins the rule against all 727
    rather than against a sample. The nine near-misses are the reason the condition
    is ASCII rather than "Latin": SQLite leaves ``"ǣ"``, ``"ǯ"``,
    ``"ǽ"`` and ``"ǿ"`` alone, whose bases are ae, ezh and o-stroke.

    Two residuals remain, stated rather than chased, and they are the
    same class: SQLite applies a **compatibility** mapping that no
    canonical decomposition performs, so a rule built on NFD cannot
    reach either. U+00B5 MICRO SIGN folds to Greek mu (12 of 44,683 live
    beliefs), and U+1E9B LATIN SMALL LETTER LONG S WITH DOT ABOVE folds
    to plain `s` — its NFD base is U+017F LONG S, which is not ASCII, so
    this rule correctly declines to fold it and SQLite maps it anyway.
    U+1E9B is the single codepoint in the 727 where the two still
    differ; it has no occurrences on the live corpus.

    An all-ASCII string returns unchanged without entering the loop, and
    that shortcut is **identity rather than an approximation**: the loop
    has exactly two branches and ASCII takes neither. No ASCII codepoint
    is combining, so the first branch never fires; and no ASCII codepoint
    has a multi-codepoint NFD, so ``len(decomposed) == 2`` is never true
    and the second branch always falls through to ``out.append(ch)``.
    The guard is worth its line because the loop is per character over
    every document on `BM25Index.build` and the corpus is overwhelmingly
    ASCII — `benchmarks/bm25_fold_ascii_guard.py` re-derives the saving.
    """
    if text.isascii():
        return text
    out: list[str] = []
    for ch in text:
        if unicodedata.combining(ch):
            if ch not in _REMOVED_MARKS:
                out.append(ch)
            continue
        decomposed = unicodedata.normalize("NFD", ch)
        if (
            len(decomposed) == 2
            and decomposed[1] in _REMOVED_MARKS
            and decomposed[0].isascii()
            and decomposed[0].isalpha()
        ):
            out.append(decomposed[0])
        else:
            out.append(ch)
    return "".join(out)


def tokenize_stemmed(text: str) -> list[str]:
    """Tokenise the way `beliefs_fts` does: fold, split, lowercase, stem.

    Used by `BM25Index.build` and `BM25Index.score`. This is the BM25F
    *index* vocabulary, and it is the one surface here that owes FTS5
    parity — `retrieval` advertises the BM25F and FTS5 lanes as
    interchangeable, and `AELFRICE_BM25F=0` is the documented way to
    debug one against the other, so the two must describe one corpus.

    The pipeline mirrors `porter unicode61` stage for stage:
    `_fold_diacritics` (per character, and only the 25 marks unicode61
    removes), `_FTS5_TOKEN_PATTERN` (word class excluding `_`),
    lowercase, then `_stem` — which carries SQLite's own length guards.
    Order is load-bearing at every step; see each helper for why.

    **The lowercase stage is `str.lower()`, and that is not unicode61's
    fold** (#1389). SQLite's table is frozen; Python's tracks Unicode.
    They disagree on **403 codepoints** in U+0020..U+2FFFF, re-derived by
    `benchmarks/bm25_fold_codepoint_sweep.py`: final sigma (SQLite maps
    `ς` to `σ`, Python does not), long s, the Greek symbol variants, and
    the uppercase letters added after SQLite's table was fixed — 86 of
    them Cherokee. So `ο λόγος` keys as `λόγοσ` in `beliefs_fts` and
    `λόγος` here, and the two lanes disagree on Greek text. Named at the
    stage that causes it, the way the word-class residual is named at
    `_FTS5_TOKEN_PATTERN`. **Changing the case fold is a separate,
    measured decision and is deliberately not made here** — it would
    move every term in the index.

    Parity is close but not exact, and the residual is measured rather
    than asserted: 232 of 44,683 live beliefs (0.52%) still tokenise
    differently, against 19,918 (44.58%) before #1348.
    `benchmarks/bm25_fts5_divergence.py` re-derives both numbers against
    a real FTS5 table. Two stemmer rules account for most of it: SQLite's
    Porter step-2 `-logi -> -log` and `-bli -> -ble`, which
    snowballstemmer's original Porter does not implement (`methodologi`
    vs `methodolog`). **They do not account for all of it.** SQLite
    implements original Porter's step-1b undoubling as *"\\*d and not
    (\\*L or \\*S or \\*Z)"*, while snowballstemmer restricts it to the
    explicit pairs `bb dd ff gg mm nn pp rr tt`. The diverging class is
    the pairs SQLite undoubles that snowball does not — which is **not**
    simply "outside those nine": `ll`, `ss` and `zz` are outside them and
    are also exempted by SQLite's own `not (*L or *S or *Z)`, so both
    stemmers keep those doubled and they do not diverge. Swept against a
    real `porter unicode61` table over every consonant, stemming
    `gra<XX>ed` so the stem ends in the doubled pair:

        diverge  cc hh jj kk qq vv ww xx yy
        agree    bb dd ff gg ll mm nn pp rr ss tt zz

    So `specced` indexes as `spec` in `beliefs_fts` and `specc` in this
    lane, and `trekked` as `trek` against `trekk`, while `summed` and
    `banned` agree. Nine pairs, stated as a closed set rather than as the
    11 documents it reached when #1389 was filed — the document count
    moves with the corpus, the set does not. Anyone re-deriving the
    residual who searches only for step-2 rules will find these
    unexplained.
    Switching to snowballstemmer's `english` (Porter2) makes it 11x worse.

    Non-BM25 callers (relationship_detector, scoring helpers, etc.)
    that depend on word-form-preserving tokens should keep using
    `tokenize()`; stemming is BM25-specific, and so is the `_` split.
    """
    if not text:
        return []
    return [
        _stem(m.group(0).lower())
        for m in _FTS5_TOKEN_PATTERN.finditer(_fold_diacritics(text))
    ]


def _gather_csr_rows(
    mat: sp.csr_matrix, rows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Flat positions into `mat.indices` / `mat.data` for `rows`, plus
    each row's stored-entry count (#1199).

    Vectorised on purpose. Slicing `mat[rows]` would build an
    intermediate CSR per call and copy the data twice; this returns the
    gather index so the caller concatenates once.
    """
    import numpy as np  # noqa: PLC0415

    if rows.size == 0:
        return (
            np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64),
        )
    starts = mat.indptr[rows].astype(np.int64)
    lens = (mat.indptr[rows + 1] - mat.indptr[rows]).astype(np.int64)
    total = int(lens.sum())
    if total == 0:
        return np.zeros(0, dtype=np.int64), lens
    within = np.arange(total, dtype=np.int64) - np.repeat(
        np.cumsum(lens) - lens, lens,
    )
    return np.repeat(starts, lens) + within, lens


# Digest of the empty anchor list, hoisted out of the hot loop.
_EMPTY_ANCHOR_FINGERPRINT: Final[int] = int.from_bytes(
    hashlib.blake2b(digest_size=8).digest(), "little",
)


def _source_fingerprint(text: str) -> int:
    """64-bit digest of one document's source text (#1199).

    Fingerprints what was actually tokenised rather than reusing
    `beliefs.content_hash`: that column is written by callers
    (`classification._content_hash`, `derivation._content_hash`) and is
    not enforced by the store, so keying index validity on it would let
    one writer's wrong hash silently serve stale retrieval results.
    This digest owes nothing to a convention the store does not
    guarantee.

    blake2b truncated to 64 bits. A collision would reuse a stale row;
    at a corpus of 1e5 documents the birthday probability is ~3e-10,
    which is well under the rate at which the sidecar is discarded for
    ordinary reasons.
    """
    return int.from_bytes(
        hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(),
        "little",
    )


def _anchor_fingerprint(anchors: Sequence[str]) -> int:
    """64-bit digest of one belief's incoming anchor texts (#1199).

    Order-independent by construction — the anchors are sorted before
    hashing. Anchor order cannot change the index (it feeds per-term
    counts and a total length, both commutative), so hashing in
    iteration order would invalidate documents whose index is provably
    identical. Each anchor is length-prefixed so `["ab", "c"]` and
    `["a", "bc"]` cannot collide.
    """
    if not anchors:
        # The common case by a wide margin — measured 4.2k anchored
        # edges against 44.6k beliefs on a production store — and
        # hashing nothing 40k times was 10% of the incremental path.
        return _EMPTY_ANCHOR_FINGERPRINT
    h = hashlib.blake2b(digest_size=8)
    for a in sorted(anchors):
        raw = a.encode("utf-8")
        h.update(len(raw).to_bytes(8, "little"))
        h.update(raw)
    return int.from_bytes(h.digest(), "little")


def _build_stream(
    token_lists: list[list[str]],
    vocab: dict[str, int],
    n_docs: int,
    n_terms: int,
) -> tuple[sp.csr_matrix, np.ndarray, list[set[int]]]:
    """Materialise one field's CSR `tf`, its `dl` vector, and the
    per-document set of column indices it contributes.

    The returned term sets let the caller compute `df` over the
    **union** of streams — a term occurring in both a belief's content
    and its anchor text must count once, not twice, or `idf` would be
    depressed for exactly the terms BM25F is meant to reward
    (Robertson, Zaragoza & Taylor 2004 §3).
    """
    import numpy as np  # noqa: PLC0415
    import scipy.sparse as sp  # noqa: PLC0415

    rows_idx: list[int] = []
    cols_idx: list[int] = []
    data: list[int] = []
    dl_list: list[int] = []
    per_doc_terms: list[set[int]] = []
    for i, doc_tokens in enumerate(token_lists):
        counts: dict[int, int] = {}
        for t in doc_tokens:
            j = vocab[t]
            counts[j] = counts.get(j, 0) + 1
        dl_list.append(len(doc_tokens))
        for j, c in counts.items():
            rows_idx.append(i)
            cols_idx.append(j)
            data.append(c)
        per_doc_terms.append(set(counts))

    if n_docs == 0 or n_terms == 0:
        tf = sp.csr_matrix((max(n_docs, 0), max(n_terms, 0)), dtype=np.float32)
    else:
        tf = sp.csr_matrix(
            (
                np.asarray(data, dtype=np.float32),
                (np.asarray(rows_idx, dtype=np.int64),
                 np.asarray(cols_idx, dtype=np.int64)),
            ),
            shape=(n_docs, n_terms),
        )
    return tf, np.asarray(dl_list, dtype=np.float32), per_doc_terms


def _collect_store_corpus(
    store: MemoryStore,
    anchor_weight: int,
) -> tuple[list[str], dict[str, str], dict[str, list[str]]]:
    """Fetch ordered belief ids, content map, and incoming anchor texts."""
    rows = store.list_beliefs_for_indexing()
    belief_ids: list[str] = [bid for bid, _ in rows]
    contents: dict[str, str] = dict(rows)
    incoming: dict[str, list[str]] = {bid: [] for bid in belief_ids}
    if anchor_weight > 0:
        for dst, anchor in store.iter_incoming_anchor_text():
            if dst in incoming:
                incoming[dst].append(anchor)
    return belief_ids, contents, incoming


def _tokenize_build_corpus(
    belief_ids: list[str],
    contents: dict[str, str],
    incoming: dict[str, list[str]],
    anchor_weight: int,
    per_field: bool,
) -> tuple[
    list[list[str]],
    list[list[str]],
    dict[str, int],
    list[int],
    list[int],
]:
    """Tokenise corpus documents, collect sorted vocabulary, and fingerprint rows."""
    vocab: dict[str, int] = {}
    tokens_per_doc: list[list[str]] = []
    anchor_tokens_per_doc: list[list[str]] = []
    # #1199: fingerprint each document's source as it is tokenised,
    # so a later `update_from` can identify the unchanged rows
    # without re-tokenising them.
    content_fp_list: list[int] = []
    anchor_fp_list: list[int] = []
    for bid in belief_ids:
        content = contents.get(bid, "")
        doc_tokens = tokenize_stemmed(content)
        doc_anchors = incoming.get(bid, ())
        content_fp_list.append(_source_fingerprint(content))
        anchor_fp_list.append(_anchor_fingerprint(doc_anchors))
        anchor_token_lists = [
            tokenize_stemmed(anchor) for anchor in doc_anchors
        ]
        if per_field:
            # Two streams. Anchor counts stay unreplicated —
            # `anchor_weight` is applied as a field weight at score
            # time, after each stream has paid its own length
            # normalisation.
            flat_anchor = [t for lst in anchor_token_lists for t in lst]
            anchor_tokens_per_doc.append(flat_anchor)
            tokens_per_doc.append(doc_tokens)
            for t in doc_tokens:
                if t not in vocab:
                    vocab[t] = len(vocab)
            for t in flat_anchor:
                if t not in vocab:
                    vocab[t] = len(vocab)
        else:
            for anchor_tokens in anchor_token_lists:
                for _ in range(anchor_weight):
                    doc_tokens.extend(anchor_tokens)
            tokens_per_doc.append(doc_tokens)
            for t in doc_tokens:
                if t not in vocab:
                    vocab[t] = len(vocab)

    sorted_terms: list[str] = sorted(vocab)
    vocab = {t: i for i, t in enumerate(sorted_terms)}
    return (
        tokens_per_doc,
        anchor_tokens_per_doc,
        vocab,
        content_fp_list,
        anchor_fp_list,
    )


def _compute_build_idf(
    content_terms: list[set[int]],
    anchor_terms: list[set[int]] | None,
    n_docs: int,
    n_terms: int,
) -> np.ndarray:
    """Compute Robertson 2004 smoothed idf from per-document term sets."""
    import numpy as np  # noqa: PLC0415

    df_counts = np.zeros(n_terms, dtype=np.int64)
    if anchor_terms is not None:
        # df over the union of the two streams (see `_build_stream`).
        for c_terms, a_terms in zip(content_terms, anchor_terms, strict=True):
            for j in c_terms | a_terms:
                df_counts[j] += 1
    else:
        for c_terms in content_terms:
            for j in c_terms:
                df_counts[j] += 1

    if n_docs > 0:
        return np.log(
            1.0 + (n_docs - df_counts + 0.5) / (df_counts + 0.5)
        ).astype(np.float32)
    return np.zeros(0, dtype=np.float32)


def _compute_ql_stats(
    tf: sp.csr_matrix,
    n_docs: int,
    n_terms: int,
) -> tuple[np.ndarray, int, int, np.ndarray]:
    """Compute collection term counts and per-doc log1p lengths from `tf`."""
    import numpy as np  # noqa: PLC0415

    if n_docs <= 0 or n_terms <= 0:
        return (
            np.zeros(max(n_terms, 0), dtype=np.int64),
            0,
            0,
            np.zeros(max(n_docs, 0), dtype=np.float64),
        )
    cf = np.asarray(tf.sum(axis=0)).ravel().astype(np.int64)
    total_tokens = int(cf.sum())
    vocab_size = int(np.count_nonzero(cf))
    if tf.nnz == 0:
        dl_log1p = np.zeros(n_docs, dtype=np.float64)
    else:
        row_idx = np.repeat(
            np.arange(n_docs, dtype=np.int64), np.diff(tf.indptr),
        )
        dl_log1p = np.bincount(
            row_idx,
            weights=np.log1p(tf.data.astype(np.float64, copy=False)),
            minlength=n_docs,
        ).astype(np.float64, copy=False)
    return cf, total_tokens, vocab_size, dl_log1p


@dataclass(frozen=True)
class _UpdatedStreamContext:
    reuse_new_arr: np.ndarray
    reuse_old_arr: np.ndarray
    col_remap: np.ndarray
    vocab: dict[str, int]
    n_docs: int
    n_terms: int


def _partition_reused_rows(
    base: BM25Index,
    belief_ids: list[str],
    contents: dict[str, str],
    incoming: dict[str, list[str]],
    max_change_ratio: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int]] | None:
    """Compare source fingerprints against `base` and partition reused vs changed rows."""
    import numpy as np  # noqa: PLC0415

    n_docs = len(belief_ids)
    new_content_fp = np.empty(n_docs, dtype=np.uint64)
    new_anchor_fp = np.empty(n_docs, dtype=np.uint64)
    for i, bid in enumerate(belief_ids):
        new_content_fp[i] = _source_fingerprint(contents.get(bid, ""))
        new_anchor_fp[i] = _anchor_fingerprint(incoming.get(bid, ()))

    assert base.content_fp is not None
    assert base.anchor_fp is not None
    old_row_of: dict[str, int] = {
        bid: i for i, bid in enumerate(base.belief_ids)
    }
    reuse_new: list[int] = []
    reuse_old: list[int] = []
    changed: list[int] = []
    for i, bid in enumerate(belief_ids):
        j = old_row_of.get(bid)
        if (
            j is not None
            and base.content_fp[j] == new_content_fp[i]
            and base.anchor_fp[j] == new_anchor_fp[i]
        ):
            reuse_new.append(i)
            reuse_old.append(j)
        else:
            changed.append(i)
    if len(changed) > max_change_ratio * n_docs:
        return None
    return (
        new_content_fp,
        new_anchor_fp,
        np.asarray(reuse_new, dtype=np.int64),
        np.asarray(reuse_old, dtype=np.int64),
        changed,
    )


def _tokenize_changed_docs(
    changed: list[int],
    belief_ids: list[str],
    contents: dict[str, str],
    incoming: dict[str, list[str]],
    anchor_weight: int,
    per_field: bool,
) -> tuple[dict[int, list[str]], dict[int, list[str]]]:
    """Tokenise only the changed rows for `BM25Index.update_from`."""
    changed_tokens: dict[int, list[str]] = {}
    changed_anchor_tokens: dict[int, list[str]] = {}
    for i in changed:
        bid = belief_ids[i]
        doc_tokens = tokenize_stemmed(contents.get(bid, ""))
        anchor_token_lists = [
            tokenize_stemmed(a) for a in incoming.get(bid, ())
        ]
        if per_field:
            changed_anchor_tokens[i] = [
                t for lst in anchor_token_lists for t in lst
            ]
        else:
            for anchor_tokens in anchor_token_lists:
                for _ in range(anchor_weight):
                    doc_tokens.extend(anchor_tokens)
        changed_tokens[i] = doc_tokens
    return changed_tokens, changed_anchor_tokens


def _build_updated_vocab(
    base_vocabulary: dict[str, int],
    c_cols_old: np.ndarray,
    a_cols_old: np.ndarray | None,
    changed_tokens: dict[int, list[str]],
    changed_anchor_tokens: dict[int, list[str]],
) -> tuple[dict[str, int], np.ndarray] | None:
    """Build the sorted updated vocabulary and column remap array."""
    import numpy as np  # noqa: PLC0415

    base_terms: list[str] = [""] * len(base_vocabulary)
    for term, col in base_vocabulary.items():
        base_terms[col] = term
    used_old = (
        c_cols_old if a_cols_old is None
        else np.concatenate((c_cols_old, a_cols_old))
    )
    used_old_cols = np.unique(used_old) if used_old.size else used_old
    terms: set[str] = {base_terms[c] for c in used_old_cols.tolist()}
    for toks in changed_tokens.values():
        terms.update(toks)
    for toks in changed_anchor_tokens.values():
        terms.update(toks)
    sorted_terms: list[str] = sorted(terms)
    vocab: dict[str, int] = {t: i for i, t in enumerate(sorted_terms)}
    if not vocab:
        return None
    col_remap = np.full(len(base_terms), -1, dtype=np.int64)
    for c in used_old_cols.tolist():
        col_remap[c] = vocab[base_terms[c]]
    return vocab, col_remap


def _assemble_updated_stream(
    ctx: _UpdatedStreamContext,
    cols_old: np.ndarray,
    vals: np.ndarray,
    lens: np.ndarray,
    token_map: dict[int, list[str]],
    base_dl: np.ndarray,
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Assemble one stream's CSR plus its `dl` from reused and changed rows."""
    import numpy as np  # noqa: PLC0415
    import scipy.sparse as sp  # noqa: PLC0415

    rows_r = np.repeat(ctx.reuse_new_arr, lens) if lens.size else (
        np.zeros(0, dtype=np.int64)
    )
    cols_r = ctx.col_remap[cols_old]
    rows_parts = [rows_r]
    cols_parts = [cols_r]
    data_parts = [vals.astype(np.float32, copy=False)]
    dl = np.zeros(ctx.n_docs, dtype=np.float32)
    if ctx.reuse_new_arr.size:
        # Copied, not recomputed: a reused row's length is
        # already the float32 `build` produced for it.
        dl[ctx.reuse_new_arr] = base_dl[ctx.reuse_old_arr]
    n_rows: list[int] = []
    n_cols: list[int] = []
    n_vals: list[int] = []
    for i, toks in token_map.items():
        counts: dict[int, int] = {}
        for t in toks:
            j = ctx.vocab[t]
            counts[j] = counts.get(j, 0) + 1
        dl[i] = len(toks)
        for j, c in counts.items():
            n_rows.append(i)
            n_cols.append(j)
            n_vals.append(c)
    rows_parts.append(np.asarray(n_rows, dtype=np.int64))
    cols_parts.append(np.asarray(n_cols, dtype=np.int64))
    data_parts.append(np.asarray(n_vals, dtype=np.float32))
    mat = sp.csr_matrix(
        (
            np.concatenate(data_parts),
            (np.concatenate(rows_parts), np.concatenate(cols_parts)),
        ),
        shape=(ctx.n_docs, ctx.n_terms),
    )
    return mat, dl


@dataclass
class BM25Index:
    """Precomputed BM25F sparse term-frequency index.

    Attributes
    ----------
    belief_ids
        Row-aligned list of belief ids. ``belief_ids[i]`` is the
        belief whose tf is row ``i`` of `tf` and whose document
        length is ``dl[i]``.
    vocabulary
        Map from token string to column index in `tf`. Stable across
        builds with the same input (sorted insertion order).
    tf
        Sparse CSR matrix of shape ``(n_docs, n_terms)``. Cell
        ``[i, j]`` is the count of vocabulary term ``j`` in belief
        ``i``'s document. Under `per_field` this is the **content
        stream alone**; otherwise it is the augmented document
        (content plus `anchor_weight` replicas of the anchor text).
    dl
        Per-document length vector of shape ``(n_docs,)``. Sum of
        cell values across columns for each row, so it tracks `tf`:
        content-only under `per_field`, combined otherwise.
    avgdl
        Mean of `dl`. Used in BM25 length normalisation.
    per_field
        True when the index carries content and anchor as two
        separately-normalised BM25F fields (#1180) rather than one
        concatenated document. Selects the `score()` branch.
    tf_anchor, dl_anchor, avgdl_anchor
        The anchor stream's counterparts to `tf` / `dl` / `avgdl`.
        `tf_anchor` holds **unreplicated** raw anchor counts —
        `anchor_weight` acts as a field weight at score time rather
        than as a replication factor. All three are None / 0.0 when
        `per_field` is False.
    b_anchor
        Length-normalisation strength for the anchor stream. Unused
        when `per_field` is False.
    content_fp, anchor_fp
        Per-document `uint64` fingerprints of the source text each row
        was built from, aligned with `belief_ids` (#1199). Not used in
        scoring — they exist so `update_from` can tell which documents
        actually changed and re-tokenise only those. None on an index
        built by a caller that did not supply them, which disables the
        incremental path but leaves scoring untouched.
    idf
        Per-term inverse-document-frequency vector of shape
        ``(n_terms,)``. Computed as
        ``log(1 + (n_docs - df + 0.5) / (df + 0.5))`` (Robertson 2004
        smoothed form).
    anchor_weight
        Replication factor for each belief's incoming-anchor token
        stream. Stored on the index so `score()` does not need it,
        but `serialize()` round-trips it for diagnostics.
    k1, b
        BM25 hyperparameters used at score time.
    k3
        Query-term-frequency saturation constant (#1166). ``0.0``
        weights every query term by its idf alone, discarding qf —
        the pre-#1166 behaviour, kept as the default.
    """

    belief_ids: list[str]
    vocabulary: dict[str, int]
    tf: sp.csr_matrix
    dl: np.ndarray
    avgdl: float
    idf: np.ndarray
    anchor_weight: int = DEFAULT_ANCHOR_WEIGHT
    k1: float = DEFAULT_K1
    b: float = DEFAULT_B
    k3: float = DEFAULT_K3
    per_field: bool = False
    tf_anchor: sp.csr_matrix | None = None
    dl_anchor: np.ndarray | None = None
    avgdl_anchor: float = 0.0
    b_anchor: float = DEFAULT_B_ANCHOR
    content_fp: np.ndarray | None = None
    anchor_fp: np.ndarray | None = None
    cf: np.ndarray | None = None
    total_tokens: int = 0
    vocab_size: int = 0
    dl_log1p: np.ndarray | None = None
    _row_of_id_cache: dict[str, int] | None = field(
        default=None, init=False, repr=False, compare=False,
    )

    # --- Construction -----------------------------------------------------

    @classmethod
    def build(
        cls,
        store: MemoryStore,
        *,
        anchor_weight: int = DEFAULT_ANCHOR_WEIGHT,
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B,
        k3: float = DEFAULT_K3,
        per_field: bool = False,
        b_anchor: float = DEFAULT_B_ANCHOR,
    ) -> BM25Index:
        """Construct a fresh index from `store`.

        Walks every belief in `belief_id` ASC order and every edge
        with non-NULL `anchor_text`.

        **Legacy (`per_field=False`, the default).** The augmented
        document for belief ``b`` is::

            tokens(b.content) + anchor_weight * concat_tokens(incoming_anchors(b))

        This is the single-field stream-replication approximation.
        Setting ``anchor_weight = 0`` reproduces standard BM25 over the
        belief's own content — used by the AC3 W=0 equivalence test.

        **Per-field (`per_field=True`, #1180).** Content and anchor are
        kept as two streams with their own lengths and their own
        `avgdl`, and `anchor_weight` becomes a *field weight* rather
        than a replication count. Replication is not BM25F: because the
        replicas land in the same `dl`, a belief's own content terms are
        length-penalised in proportion to how much text its citers
        wrote about it. Measured on a synthetic two-belief corpus, a
        belief carrying 90 anchor tokens scores its own twice-occurring
        term 1.79x lower than an otherwise identical uncited belief.

        Deterministic in both modes: same store + same parameters
        produces the same `belief_ids`, `vocabulary`, `tf`, `dl`, `idf`
        (and, under `per_field`, the same `tf_anchor` / `dl_anchor`).
        """
        if anchor_weight < 0:
            raise ValueError("anchor_weight must be >= 0")
        if k3 < 0.0:
            raise ValueError("k3 must be >= 0")
        if b_anchor < 0.0:
            raise ValueError("b_anchor must be >= 0")

        import numpy as np  # noqa: PLC0415

        belief_ids, contents, incoming = _collect_store_corpus(
            store, anchor_weight,
        )
        n_docs: int = len(belief_ids)

        # First pass: tokenise every augmented document, build the
        # vocabulary in deterministic insertion order (sorted ASC at
        # the end, then re-mapped). The tf entries accumulate in a
        # COO-style triple list; we materialise the CSR at the end.
        (
            tokens_per_doc,
            anchor_tokens_per_doc,
            vocab,
            content_fp_list,
            anchor_fp_list,
        ) = _tokenize_build_corpus(
            belief_ids, contents, incoming, anchor_weight, per_field,
        )
        n_terms: int = len(vocab)

        # Second pass: construct CSR via aggregated COO triples. We
        # accumulate per-document term counts in a dict to fold
        # repeats before handing them to scipy.
        tf, dl, content_terms = _build_stream(
            tokens_per_doc, vocab, n_docs, n_terms,
        )
        tf_anchor: sp.csr_matrix | None = None
        dl_anchor: np.ndarray | None = None
        avgdl_anchor: float = 0.0
        anchor_terms: list[set[int]] | None = None
        if per_field:
            tf_anchor, dl_anchor, anchor_terms = _build_stream(
                anchor_tokens_per_doc, vocab, n_docs, n_terms,
            )
            avgdl_anchor = float(dl_anchor.mean()) if n_docs > 0 else 0.0

        avgdl: float = float(dl.mean()) if n_docs > 0 else 0.0
        # Robertson 2004 smoothed idf. Always non-negative on
        # df <= n_docs, so no clamping needed.
        idf = _compute_build_idf(content_terms, anchor_terms, n_docs, n_terms)
        cf, total_tokens, vocab_size, dl_log1p = _compute_ql_stats(
            tf, n_docs, n_terms,
        )

        return cls(
            belief_ids=belief_ids,
            vocabulary=vocab,
            tf=tf,
            dl=dl,
            avgdl=avgdl,
            idf=idf,
            anchor_weight=anchor_weight,
            k1=k1,
            b=b,
            k3=k3,
            per_field=per_field,
            tf_anchor=tf_anchor,
            dl_anchor=dl_anchor,
            avgdl_anchor=avgdl_anchor,
            b_anchor=b_anchor,
            content_fp=np.asarray(content_fp_list, dtype=np.uint64),
            anchor_fp=np.asarray(anchor_fp_list, dtype=np.uint64),
            cf=cf,
            total_tokens=total_tokens,
            vocab_size=vocab_size,
            dl_log1p=dl_log1p,
        )

    @classmethod
    def update_from(  # noqa: PLR0913 -- public BM25 incremental-build API; callers pass keyword arguments
        cls,
        base: BM25Index,
        store: MemoryStore,
        *,
        anchor_weight: int = DEFAULT_ANCHOR_WEIGHT,
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B,
        k3: float = DEFAULT_K3,
        per_field: bool = False,
        b_anchor: float = DEFAULT_B_ANCHOR,
        max_change_ratio: float = DEFAULT_MAX_CHANGE_RATIO,
    ) -> BM25Index | None:
        """Rebuild `base` against `store`, re-tokenising only the
        documents whose indexed text changed (#1199).

        Returns an index **identical** to ``build(store, ...)`` — same
        `belief_ids`, `vocabulary`, CSR `indptr` / `indices` / `data`,
        `dl`, `avgdl` and `idf`, bit for bit — or None when the
        incremental path does not apply and the caller should build.
        The equality is the point: #1135's contract is that retrieval
        output is a deterministic function of store content, so "almost
        the same index" would be a correctness regression wearing a
        performance improvement's clothes.

        Identity is reached by deriving every value the same way
        `build` does rather than by patching it forward:

        * `dl` for a reused row is copied, not recomputed, so no float
          re-rounding can creep in.
        * `df` is counted from the assembled sparsity pattern, not
          carried and adjusted, so a mis-tracked increment cannot
          accumulate across generations.
        * `idf` and `avgdl` are computed from those, by the same
          expressions, at the end.

        Returns None (build instead) when the base carries no
        fingerprints, when the tokenisation parameters differ so its
        rows describe different documents, when either side is empty,
        or when more than `max_change_ratio` of the corpus changed —
        past that point re-tokenising everything is cheaper than
        bookkeeping which rows to keep.
        """
        if base.content_fp is None or base.anchor_fp is None:
            return None
        # `anchor_weight` and `per_field` decide what text each row was
        # built from; a base built under different ones is describing
        # different documents and cannot be reused. `k1`/`b`/`k3`/
        # `b_anchor` are scoring-time scalars carried on the index, so
        # they are simply taken from this call.
        if base.anchor_weight != anchor_weight or base.per_field != per_field:
            return None
        if len(base.belief_ids) != len(base.content_fp):
            return None

        belief_ids, contents, incoming = _collect_store_corpus(
            store, anchor_weight,
        )
        n_docs: int = len(belief_ids)
        if n_docs == 0 or len(base.belief_ids) == 0:
            return None

        import numpy as np  # noqa: PLC0415

        partition = _partition_reused_rows(
            base, belief_ids, contents, incoming, max_change_ratio,
        )
        if partition is None:
            return None
        new_content_fp, new_anchor_fp, reuse_new_arr, reuse_old_arr, changed = (
            partition
        )

        # Tokenise the changed documents only — this is the whole point
        # of the exercise, and the 96% of `build()` being avoided.
        changed_tokens, changed_anchor_tokens = _tokenize_changed_docs(
            changed, belief_ids, contents, incoming, anchor_weight, per_field,
        )

        # Gather the reused rows out of the base CSRs.
        c_pos, c_lens = _gather_csr_rows(base.tf, reuse_old_arr)
        c_cols_old = base.tf.indices[c_pos]
        c_vals = base.tf.data[c_pos]
        a_pos = a_lens = a_cols_old = a_vals = None
        if per_field:
            if base.tf_anchor is None or base.dl_anchor is None:
                return None
            a_pos, a_lens = _gather_csr_rows(base.tf_anchor, reuse_old_arr)
            a_cols_old = base.tf_anchor.indices[a_pos]
            a_vals = base.tf_anchor.data[a_pos]

        # Vocabulary = exactly the terms present in the final corpus,
        # sorted — the same set `build` would produce. Terms that only
        # survived through a document that has since been deleted must
        # drop out, or `n_terms` (and every column index after them)
        # would diverge from a fresh build.
        vocab_built = _build_updated_vocab(
            base.vocabulary, c_cols_old, a_cols_old,
            changed_tokens, changed_anchor_tokens,
        )
        if vocab_built is None:
            return None
        vocab, col_remap = vocab_built
        n_terms: int = len(vocab)

        ctx = _UpdatedStreamContext(
            reuse_new_arr=reuse_new_arr,
            reuse_old_arr=reuse_old_arr,
            col_remap=col_remap,
            vocab=vocab,
            n_docs=n_docs,
            n_terms=n_terms,
        )
        tf, dl = _assemble_updated_stream(
            ctx, c_cols_old, c_vals, c_lens, changed_tokens, base.dl,
        )
        tf_anchor: sp.csr_matrix | None = None
        dl_anchor: np.ndarray | None = None
        avgdl_anchor: float = 0.0
        if per_field:
            assert a_cols_old is not None and a_vals is not None and a_lens is not None
            assert base.dl_anchor is not None
            tf_anchor, dl_anchor = _assemble_updated_stream(
                ctx, a_cols_old, a_vals, a_lens,
                changed_anchor_tokens, base.dl_anchor,
            )
            avgdl_anchor = float(dl_anchor.mean())

        # `df` counted off the assembled pattern rather than carried
        # forward. Each (doc, term) is stored at most once, so a column
        # bincount over the union of the streams is exactly `build`'s
        # per-document set-union count.
        pattern = tf if tf_anchor is None else (tf + tf_anchor).tocsr()
        df_counts = np.bincount(pattern.indices, minlength=n_terms).astype(
            np.int64
        )
        avgdl: float = float(dl.mean())
        idf = np.log(
            1.0 + (n_docs - df_counts + 0.5) / (df_counts + 0.5)
        ).astype(np.float32)
        cf, total_tokens, vocab_size, dl_log1p = _compute_ql_stats(
            tf, n_docs, n_terms,
        )

        return cls(
            belief_ids=belief_ids,
            vocabulary=vocab,
            tf=tf,
            dl=dl,
            avgdl=avgdl,
            idf=idf,
            anchor_weight=anchor_weight,
            k1=k1,
            b=b,
            k3=k3,
            per_field=per_field,
            tf_anchor=tf_anchor,
            dl_anchor=dl_anchor,
            avgdl_anchor=avgdl_anchor,
            b_anchor=b_anchor,
            content_fp=new_content_fp,
            anchor_fp=new_anchor_fp,
            cf=cf,
            total_tokens=total_tokens,
            vocab_size=vocab_size,
            dl_log1p=dl_log1p,
        )

    # --- Scoring ----------------------------------------------------------

    def _row_index(self, mat: sp.csr_matrix) -> np.ndarray:
        """Per-nonzero row index for `mat`, expanded from its indptr."""
        import numpy as np  # noqa: PLC0415

        return np.repeat(
            np.arange(mat.shape[0], dtype=np.int64), np.diff(mat.indptr),
        )

    @staticmethod
    def _length_norm(dl: np.ndarray, avgdl: float, b: float) -> np.ndarray:
        """Robertson's ``B_f(d) = (1 - b) + b * dl_f(d) / avgdl_f``.

        Falls back to all-ones on an empty stream (`avgdl == 0`), which
        makes the stream's contribution its raw `tf` — correct, since an
        empty stream has no nonzero cells to scale.
        """
        if avgdl > 0.0:
            return (1.0 - b) + b * (dl / avgdl)
        import numpy as np  # noqa: PLC0415

        return np.ones_like(dl)

    def _saturated_per_field(self) -> sp.csr_matrix:
        """Per-field BM25F saturated weights (#1180).

        Robertson, Zaragoza & Taylor (2004), *Simple BM25 Extension to
        Multiple Weighted Fields*::

            B_f(d)   = (1 - b_f) + b_f * dl_f(d) / avgdl_f
            tf~(t,d) = SUM_f  w_f * tf_f(t,d) / B_f(d)
            weight   = (k1 + 1) * tf~ / (k1 + tf~)

        Length normalisation is applied to each stream's raw `tf`
        *before* the streams are summed, and the saturation denominator
        is the plain constant `k1` — not `tf + k1 * B` as in the
        single-field form, where a mixed `B` would let one stream's
        length decide the other's penalty.

        The `(k1 + 1)` numerator is not in the paper's rank-equivalent
        presentation, which drops it as a constant factor. It is kept
        here because it is the term that makes `anchor_weight = 0`
        collapse onto the legacy single-field scorer exactly rather than
        uniformly 1/(k1+1) of it: with one stream of weight 1,
        ``(k1+1)*(tf/B) / (k1 + tf/B)`` is algebraically
        ``tf*(k1+1) / (tf + k1*B)``. Dropping it would leave every score
        2.5x smaller at the shipped `k1 = 1.5` — rank-neutral, but it
        would break the W=0 equivalence guarantee and shift the
        magnitudes that `scoring.partial_bayesian_score` feeds to
        `log()`.
        """
        import numpy as np  # noqa: PLC0415
        import scipy.sparse as sp  # noqa: PLC0415

        content_norm = self._length_norm(self.dl, self.avgdl, self.b)
        weighted = self.tf.copy()
        if weighted.nnz:
            weighted.data = (
                weighted.data / content_norm[self._row_index(weighted)]
            ).astype(np.float32)

        if (
            self.tf_anchor is not None
            and self.dl_anchor is not None
            and self.anchor_weight > 0
            and self.tf_anchor.nnz
        ):
            anchor_norm = self._length_norm(
                self.dl_anchor, self.avgdl_anchor, self.b_anchor,
            )
            a = self.tf_anchor.copy()
            a.data = (
                float(self.anchor_weight) * a.data
                / anchor_norm[self._row_index(a)]
            ).astype(np.float32)
            # CSR addition takes the union of the sparsity patterns and
            # returns canonical (sorted-index) output, so the result is
            # a deterministic function of the two inputs.
            weighted = (weighted + a).tocsr()

        if not weighted.nnz:
            return weighted
        wt = weighted.data
        sat = ((self.k1 + 1.0) * wt / (self.k1 + wt)).astype(np.float32)
        return sp.csr_matrix(
            (sat, weighted.indices.copy(), weighted.indptr.copy()),
            shape=weighted.shape,
        )

    def score(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[tuple[str, float]]:
        """Return the top-K ``(belief_id, score)`` pairs for `query`.

        Empty / whitespace-only query returns ``[]``. Queries with
        no in-vocabulary terms also return ``[]`` (no document will
        score above 0). Ties on score break by `belief_id` ASC for
        deterministic ordering.

        A repeated query term contributes ``(k3 + 1) * qf / (k3 + qf)``
        times its idf (#1166). At the default ``k3 = 0`` that factor is
        exactly 1.0, so repetition is ignored and the output matches
        the pre-#1166 lane bit-for-bit; raise `k3` to let callers
        express weight as duplicated tokens.
        """
        if not query or not query.strip():
            return []
        if self.tf.shape[0] == 0 or self.tf.shape[1] == 0:
            return []
        q_tokens = tokenize_stemmed(query)
        if not q_tokens:
            return []
        import numpy as np  # noqa: PLC0415
        import scipy.sparse as sp  # noqa: PLC0415

        stopword_stems = _high_df_stopword_stems()
        # Build the query weight vector in dense form (n_terms is small
        # enough that this is faster than the alternative sparse
        # construction).
        #
        # #1166: accumulate query-term frequency instead of assigning.
        # The previous `q_vec[j] = self.idf[j]` overwrote on every
        # repeat, so `score("t") == score("t t t")` and any caller that
        # expressed a boost as a duplicated token was silently ignored.
        qf: dict[int, int] = {}
        non_stop_qf: dict[int, int] = {}
        for t in q_tokens:
            j = self.vocabulary.get(t)
            if j is None:
                continue
            qf[j] = qf.get(j, 0) + 1
            if not (
                t in stopword_stems
                and float(self.idf[j]) <= _HALF_CORPUS_IDF
            ):
                non_stop_qf[j] = non_stop_qf.get(j, 0) + 1
        if non_stop_qf:
            qf = non_stop_qf
        if not qf:
            return []
        q_vec = np.zeros(self.tf.shape[1], dtype=np.float64)
        for j, count in qf.items():
            # Robertson & Walker (1994) query saturation. At k3 = 0
            # this is idf * 1.0 for every count >= 1, i.e. bit-identical
            # to the pre-#1166 assignment; as k3 -> inf it approaches
            # raw idf * qf. Kept float64 so `sat @ q_vec` accumulates in
            # float64 without float32 FMA drift across x86_64 / ARM64.
            q_vec[j] = float(self.idf[j]) * (
                (self.k3 + 1.0) * count / (self.k3 + count)
            )

        # BM25 numerator: tf * (k1 + 1)
        # BM25 denominator: tf + k1 * (1 - b + b * dl/avgdl)
        # We compute the sparse scoring in two passes: a TF saturation
        # transform on the nonzero cells, then a sparse matvec with
        # the (idf-weighted) query vector.
        if self.per_field:
            sat = self._saturated_per_field()
        else:
            tf_csr = self.tf
            len_norm = self._length_norm(self.dl, self.avgdl, self.b)
            # tf_sat[i, j] = tf[i, j] * (k1 + 1) / (tf[i, j] + k1 * len_norm[i])
            # Operate on the CSR data array to keep this O(nnz).
            tf_data = tf_csr.data.astype(np.float32, copy=False)
            # Per-cell row index from indptr. expand to nnz length.
            row_idx = self._row_index(tf_csr)
            per_cell_norm = (self.k1 * len_norm[row_idx]).astype(np.float32)
            sat_data = tf_data * (self.k1 + 1.0) / (tf_data + per_cell_norm)
            sat = sp.csr_matrix(
                (sat_data, tf_csr.indices.copy(), tf_csr.indptr.copy()),
                shape=tf_csr.shape,
            )
        scores = sat @ q_vec  # shape (n_docs,)

        # Top-K with deterministic tie-break on belief_id ASC.
        nonzero_mask = scores > 0.0
        if not nonzero_mask.any():
            return []
        nonzero_idx = np.flatnonzero(nonzero_mask)
        # Quantize to 12 decimal places before sorting so 1-ULP float64 FMA
        # differences on ARM64 vs x86_64 never flip a mathematical tie.
        score_vals = [
            _quantize_bm25_score(float(scores[int(i)])) for i in nonzero_idx
        ]
        # argsort by (-score, belief_id) — numpy lexsort sorts on
        # the last key as primary. Negate score so descending.
        ids_arr = np.asarray(self.belief_ids, dtype=object)[nonzero_idx]
        score_arr = np.asarray(score_vals, dtype=np.float64)
        order = np.lexsort((ids_arr, -score_arr))
        picked_ord = order[:top_k]
        return [
            (self.belief_ids[int(nonzero_idx[int(k)])], score_vals[int(k)])
            for k in picked_ord
        ]

    def _ensure_ql_stats(self) -> tuple[np.ndarray, int, int, np.ndarray]:
        """Return ``(cf, total_tokens, vocab_size, dl_log1p)``, computing lazily."""
        if self.cf is None or self.dl_log1p is None:
            cf, total_tokens, vocab_size, dl_log1p = _compute_ql_stats(
                self.tf, len(self.belief_ids), len(self.vocabulary),
            )
            self.cf = cf
            self.total_tokens = total_tokens
            self.vocab_size = vocab_size
            self.dl_log1p = dl_log1p
        return self.cf, self.total_tokens, self.vocab_size, self.dl_log1p

    def _row_of_id(self) -> dict[str, int]:
        """Cached mapping from belief_id to CSR row index."""
        if self._row_of_id_cache is None:
            self._row_of_id_cache = {
                bid: i for i, bid in enumerate(self.belief_ids)
            }
        return self._row_of_id_cache

    def score_dirichlet_ql(
        self,
        query: str,
        candidate_ids: Sequence[str],
        *,
        mu: float = DEFAULT_DIRICHLET_MU,
        saturate_log1p: bool = True,
    ) -> dict[str, float]:
        """Score `candidate_ids` using Dirichlet-smoothed query likelihood (#1933).

        Returns a dict mapping each known candidate `belief_id` to its
        Dirichlet query log-likelihood ``sum_{t in Q} log P(t | theta_d)``
        using ``log1p``-saturated TF (when `saturate_log1p` is True) and
        stored collection counts ``(cf, total_tokens, vocab_size)``.
        """
        if not query or not query.strip() or not candidate_ids:
            return {}
        q_tokens = tokenize_stemmed(query)
        if not q_tokens:
            return {}

        import numpy as np  # noqa: PLC0415

        cf, total_tokens, vocab_size, dl_log1p = self._ensure_ql_stats()
        row_of_id = self._row_of_id()

        rows: list[int] = []
        matched_ids: list[str] = []
        for bid in candidate_ids:
            r = row_of_id.get(bid)
            if r is not None:
                rows.append(r)
                matched_ids.append(bid)
        if not rows:
            return {}

        stopword_stems = _high_df_stopword_stems()
        q_counts: dict[str, int] = {}
        non_stop_counts: dict[str, int] = {}
        for t in q_tokens:
            q_counts[t] = q_counts.get(t, 0) + 1
            col = self.vocabulary.get(t)
            if not (
                col is not None
                and t in stopword_stems
                and float(self.idf[col]) <= _HALF_CORPUS_IDF
            ):
                non_stop_counts[t] = non_stop_counts.get(t, 0) + 1
        if non_stop_counts:
            q_counts = non_stop_counts

        mu_safe = float(mu) if mu > DIRICHLET_MU_FLOOR else DIRICHLET_MU_FLOOR
        denom_c = float(total_tokens + vocab_size)
        if denom_c <= 0.0:
            denom_c = 1.0

        in_cols: list[int] = []
        in_qfs: list[float] = []
        in_mu_p: list[float] = []
        oov_qf_total = 0.0
        oov_mu_p = mu_safe * (1.0 / denom_c)

        for term, qf_count in q_counts.items():
            # Apply Robertson-Walker query-term saturation so k3=0 weights each
            # unique query term once (preventing repeated prompt wrappers from
            # drowning out recent-turn domain terms).
            q_weight = (self.k3 + 1.0) * qf_count / (self.k3 + qf_count)
            col = self.vocabulary.get(term)
            if col is None:
                oov_qf_total += q_weight
            else:
                in_cols.append(col)
                in_qfs.append(q_weight)
                in_mu_p.append(mu_safe * ((float(cf[col]) + 1.0) / denom_c))

        row_arr = np.asarray(rows, dtype=np.int64)
        len_arr = dl_log1p[row_arr] if saturate_log1p else self.dl[row_arr].astype(np.float64)
        denom_d = len_arr + mu_safe

        scores_arr = np.zeros(len(rows), dtype=np.float64)
        if in_cols:
            col_arr = np.asarray(in_cols, dtype=np.int64)
            tf_sub = self.tf[row_arr][:, col_arr].toarray().astype(np.float64)
            tf_eff = np.log1p(tf_sub) if saturate_log1p else tf_sub
            mu_p_arr = np.asarray(in_mu_p, dtype=np.float64)
            qf_arr = np.asarray(in_qfs, dtype=np.float64)
            probs = (tf_eff + mu_p_arr[None, :]) / denom_d[:, None]
            np.maximum(probs, PARTIAL_BAYESIAN_BM25_FLOOR, out=probs)
            scores_arr += np.log(probs) @ qf_arr

        if oov_qf_total > 0.0:
            # Clamp per-doc ratio safely against floor as well.
            oov_probs = np.maximum(oov_mu_p / denom_d, PARTIAL_BAYESIAN_BM25_FLOOR)
            scores_arr += oov_qf_total * np.log(oov_probs)

        return {
            bid: float(scores_arr[i])
            for i, bid in enumerate(matched_ids)
        }

    def score_dirichlet_ql_text(
        self,
        query: str,
        text: str,
        *,
        mu: float = DEFAULT_DIRICHLET_MU,
        saturate_log1p: bool = True,
    ) -> float:
        """Score raw `text` (e.g. an external user lock) against index stats."""
        if not query or not query.strip():
            return 0.0
        q_tokens = tokenize_stemmed(query)
        if not q_tokens:
            return 0.0
        from aelfrice.scoring import dirichlet_ql_term_score  # noqa: PLC0415

        cf, total_tokens, vocab_size, _ = self._ensure_ql_stats()
        doc_tokens = tokenize_stemmed(text)
        doc_tfs: dict[str, int] = {}
        for t in doc_tokens:
            doc_tfs[t] = doc_tfs.get(t, 0) + 1
        doc_eff_len = (
            sum(math.log1p(c) for c in doc_tfs.values())
            if saturate_log1p
            else float(len(doc_tokens))
        )
        stopword_stems = _high_df_stopword_stems()
        q_counts: dict[str, int] = {}
        non_stop_counts: dict[str, int] = {}
        for t in q_tokens:
            q_counts[t] = q_counts.get(t, 0) + 1
            col = self.vocabulary.get(t)
            if not (
                col is not None
                and t in stopword_stems
                and float(self.idf[col]) <= _HALF_CORPUS_IDF
            ):
                non_stop_counts[t] = non_stop_counts.get(t, 0) + 1
        if non_stop_counts:
            q_counts = non_stop_counts
        total = 0.0
        for term, qf_count in q_counts.items():
            q_weight = (self.k3 + 1.0) * qf_count / (self.k3 + qf_count)
            col = self.vocabulary.get(term)
            cf_term = int(cf[col]) if col is not None else 0
            total += q_weight * dirichlet_ql_term_score(
                float(doc_tfs.get(term, 0)),
                doc_eff_len,
                cf_term,
                total_tokens,
                vocab_size,
                mu=mu,
                saturate_log1p=saturate_log1p,
            )
        return total

    def score_beliefs(
        self,
        store: MemoryStore,
        query: str,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[Belief]:
        """Return the top-K Belief objects for `query`, materialised
        from `store`. Convenience wrapper around `score()`.

        Beliefs whose ids no longer exist in the store (deleted
        between index build and query) are silently skipped — the
        caller should rebuild the index after such mutations via
        the invalidation callback.
        """
        out: list[Belief] = []
        for bid, _ in self.score(query, top_k=top_k):
            b = store.get_belief(bid)
            if b is not None:
                out.append(b)
        return out

    def term_df(self, term: str) -> int:
        """Return document frequency of `term` in the primary `tf` stream."""
        col = self.vocabulary.get(term)
        if col is None:
            return 0
        import numpy as np  # noqa: PLC0415

        return int(np.count_nonzero(self.tf.indices == col))

    # --- Serialisation ----------------------------------------------------

    def serialize(self) -> bytes:
        """Return a deterministic byte representation of the index.

        Same inputs (store contents + same `anchor_weight`) round-trip
        to identical bytes, satisfying AC7. Format (v3)::

            magic              8 bytes  b"AELFBM25"
            version            uint32   _SERIALIZE_VERSION
            anchor_weight      int32
            k1, b, avgdl       float64 x 3
            k3                 float64
            n_docs, n_terms    uint64 x 2
            belief_ids         length-prefixed UTF-8 strings
            vocabulary terms   length-prefixed UTF-8 strings
            dl                 float32 x n_docs
            idf                float32 x n_terms
            tf.indptr          int64 x (n_docs + 1)
            nnz                uint64   len(tf.data)
            tf.indices         int64 x nnz
            tf.data            float32 x nnz

        Vocabulary terms are written in column-index order, which
        matches the sorted-ASC order produced by `build()`.

        v2 (#1135) widened k1/b/avgdl from float32 to float64: `build()`
        keeps them as Python floats, and the sidecar cache requires a
        deserialised index to score byte-identically to a fresh build —
        a float32 round-trip perturbed the low-order bits of every
        score. dl/idf/tf stay float32 (already float32 in the built
        index, so their round-trip is exact).

        v3 (#1166) appends `k3` after avgdl, for the same reason v2
        widened k1/b: it is a scoring-time parameter carried on the
        index, so a blob written under one k3 must not be reused under
        another. Written float64 so the round-trip is exact.

        v4 (#1180) appends the per-field mode flag, `b_anchor` and
        `avgdl_anchor` (float64, same exactness reason), and — only
        when `per_field` is set — the anchor stream's `dl_anchor`,
        `indptr`, `indices` and `data`, laid out exactly as the content
        stream's are. A legacy blob carries `per_field = 0` and stops
        after `avgdl_anchor`, so the bump costs 17 bytes there::

            per_field          uint8
            b_anchor           float64
            avgdl_anchor       float64
            [if per_field]
              dl_anchor        float32 x n_docs
              tf_anchor.indptr int64 x (n_docs + 1)
              nnz_anchor       uint64
              tf_anchor.indices int64 x nnz_anchor
              tf_anchor.data   float32 x nnz_anchor

        v5 (#1199) appends the per-document source fingerprints that let
        `update_from` re-tokenise only the beliefs whose indexed text
        changed — 16 bytes per belief, and an index built without them
        is still correct, only not incrementally updatable.

        v6 (#1348) changes no bytes. It marks the *tokenisation* the
        rows were built under, because nothing else in the blob or in
        `_load_sidecar` describes it and the v5 fingerprints cannot:
        they digest the source text, which a tokenizer change leaves
        untouched. See `_SERIALIZE_VERSION`.
        """
        import numpy as np  # noqa: PLC0415

        buf = io.BytesIO()
        buf.write(_SERIALIZE_MAGIC)
        buf.write(np.uint32(_SERIALIZE_VERSION).tobytes())
        buf.write(np.int32(self.anchor_weight).tobytes())
        buf.write(np.float64(self.k1).tobytes())
        buf.write(np.float64(self.b).tobytes())
        buf.write(np.float64(self.avgdl).tobytes())
        buf.write(np.float64(self.k3).tobytes())

        n_docs = len(self.belief_ids)
        n_terms = len(self.vocabulary)
        buf.write(np.uint64(n_docs).tobytes())
        buf.write(np.uint64(n_terms).tobytes())

        belief_ids_off = buf.tell()
        for bid in self.belief_ids:
            data = bid.encode("utf-8")
            buf.write(np.uint32(len(data)).tobytes())
            buf.write(data)

        # Reverse-lookup vocab to write in column-index order.
        vocab_off = buf.tell()
        terms_by_index: list[str] = ["" for _ in range(n_terms)]
        for term, idx in self.vocabulary.items():
            terms_by_index[idx] = term
        for term in terms_by_index:
            data = term.encode("utf-8")
            buf.write(np.uint32(len(data)).tobytes())
            buf.write(data)

        dl_off = buf.tell()
        buf.write(np.asarray(self.dl, dtype=np.float32).tobytes())
        idf_off = buf.tell()
        buf.write(np.asarray(self.idf, dtype=np.float32).tobytes())

        # CSR uses int32 for indptr/indices on small matrices. Coerce
        # to int64 for forward-compat with corpora past 2**31 cells.
        _write_csr_section(buf, self.tf)

        # v4 (#1180): per-field mode + the anchor stream.
        per_field_off = buf.tell()
        buf.write(np.uint8(1 if self.per_field else 0).tobytes())
        buf.write(np.float64(self.b_anchor).tobytes())
        buf.write(np.float64(self.avgdl_anchor).tobytes())
        dl_anchor_off = 0
        if self.per_field:
            if self.tf_anchor is None or self.dl_anchor is None:
                raise ValueError(
                    "per_field index missing tf_anchor / dl_anchor"
                )
            dl_anchor_off = buf.tell()
            buf.write(
                np.asarray(self.dl_anchor, dtype=np.float32).tobytes()
            )
            _write_csr_section(buf, self.tf_anchor)

        # v5 (#1199): per-document source fingerprints. Flagged rather
        # than mandatory because an index constructed directly (tests,
        # and any future caller that assembles one by hand) has none;
        # such a blob still round-trips and still scores identically,
        # it just cannot seed an incremental update.
        have_fp = self.content_fp is not None and self.anchor_fp is not None
        buf.write(np.uint8(1 if have_fp else 0).tobytes())
        if have_fp:
            buf.write(np.asarray(self.content_fp, dtype=np.uint64).tobytes())
            buf.write(np.asarray(self.anchor_fp, dtype=np.uint64).tobytes())

        # v7 (#1933): T0 Dirichlet QL collection counts and doc log1p lengths.
        ql_off = buf.tell()
        cf, total_tokens, vocab_size, dl_log1p = self._ensure_ql_stats()
        buf.write(np.uint64(total_tokens).tobytes())
        buf.write(np.uint64(vocab_size).tobytes())
        buf.write(np.asarray(cf, dtype=np.int64).tobytes())
        buf.write(np.asarray(dl_log1p, dtype=np.float64).tobytes())

        # v8: canonical CSC postings + CRC32 + fixed-size trailing offset table
        # so `BM25ColdReader` can score queries directly with zero CSR scan.
        csc_off = buf.tell()
        _write_csc_section(buf, self.tf)
        anchor_csc_off = 0
        if self.per_field:
            assert self.tf_anchor is not None
            anchor_csc_off = buf.tell()
            _write_csc_section(buf, self.tf_anchor)
        payload_crc32 = zlib.crc32(buf.getbuffer()) & 0xFFFFFFFF
        buf.write(
            _V8_FOOTER_STRUCT.pack(
                belief_ids_off,
                vocab_off,
                dl_off,
                idf_off,
                per_field_off,
                dl_anchor_off,
                ql_off,
                csc_off,
                anchor_csc_off,
                payload_crc32,
                _V8_FOOTER_MAGIC,
            )
        )

        return buf.getvalue()

    @classmethod
    def deserialize(cls, blob: bytes) -> BM25Index:
        """Inverse of `serialize`. Raises `ValueError` on a corrupt
        or version-mismatched payload.
        """
        import numpy as np  # noqa: PLC0415

        view = memoryview(blob)
        if len(view) < len(_SERIALIZE_MAGIC) + 4:
            raise ValueError("BM25Index payload too short")
        if bytes(view[: len(_SERIALIZE_MAGIC)]) != _SERIALIZE_MAGIC:
            raise ValueError("BM25Index payload missing magic header")
        if len(view) < _V8_HEADER_STRUCT.size:
            raise ValueError("BM25Index payload too short")
        (
            _magic,
            version,
            anchor_weight,
            k1,
            b,
            avgdl,
            k3,
            n_docs,
            n_terms,
        ) = _V8_HEADER_STRUCT.unpack_from(view, 0)
        if version != _SERIALIZE_VERSION:
            raise ValueError(
                f"BM25Index version mismatch: payload {version}, "
                f"expected {_SERIALIZE_VERSION}"
            )
        offset = _V8_HEADER_STRUCT.size

        def _read(dtype: np.dtype, count: int) -> np.ndarray:
            nonlocal offset
            n_bytes = dtype.itemsize * count
            arr = np.frombuffer(view, dtype=dtype, count=count, offset=offset)
            offset += n_bytes
            return arr

        _unpack_u32 = struct.Struct("=I").unpack_from

        def _read_string() -> str:
            nonlocal offset
            length = _unpack_u32(view, offset)[0]
            offset += 4
            data = bytes(view[offset:offset + length])
            offset += length
            return data.decode("utf-8")

        belief_ids_off = offset
        belief_ids: list[str] = [_read_string() for _ in range(n_docs)]
        vocab_off = offset
        terms: list[str] = [_read_string() for _ in range(n_terms)]
        vocab: dict[str, int] = {t: i for i, t in enumerate(terms)}

        dl_off = offset
        dl = np.array(_read(np.dtype(np.float32), n_docs), copy=True)
        idf_off = offset
        idf = np.array(_read(np.dtype(np.float32), n_terms), copy=True)
        tf, offset = _read_csr_section(view, offset, n_docs, n_terms)

        per_field_off = offset
        per_field_u8 = int(_read(np.dtype(np.uint8), 1)[0])
        if per_field_u8 not in (0, 1):
            raise ValueError("BM25Index v8 invalid per_field flag")
        per_field = bool(per_field_u8)
        b_anchor = float(_read(np.dtype(np.float64), 1)[0])
        avgdl_anchor = float(_read(np.dtype(np.float64), 1)[0])
        tf_anchor: sp.csr_matrix | None = None
        dl_anchor: np.ndarray | None = None
        dl_anchor_off = 0
        if per_field:
            dl_anchor_off = offset
            dl_anchor = np.array(_read(np.dtype(np.float32), n_docs), copy=True)
            tf_anchor, offset = _read_csr_section(view, offset, n_docs, n_terms)

        # v5 (#1199): per-document source fingerprints, if the writer
        # had them.
        content_fp: np.ndarray | None = None
        anchor_fp: np.ndarray | None = None
        have_fp_u8 = int(_read(np.dtype(np.uint8), 1)[0])
        if have_fp_u8 not in (0, 1):
            raise ValueError("BM25Index v8 invalid fingerprint flag")
        if have_fp_u8:
            content_fp = np.array(
                _read(np.dtype(np.uint64), n_docs), copy=True,
            )
            anchor_fp = np.array(
                _read(np.dtype(np.uint64), n_docs), copy=True,
            )

        # v7 (#1933): T0 Dirichlet QL collection & doc log1p stats.
        ql_off = offset
        total_tokens = int(_read(np.dtype(np.uint64), 1)[0])
        vocab_size = int(_read(np.dtype(np.uint64), 1)[0])
        cf = np.array(_read(np.dtype(np.int64), n_terms), copy=True)
        dl_log1p = np.array(_read(np.dtype(np.float64), n_docs), copy=True)

        # v8: validate trailing CSC section(s), CRC32, and every footer offset
        # so corrupt, truncated, or aliased v8 blobs raise ValueError on both readers.
        _validate_v8_trailer(
            view,
            _V8ExpectedLayout(
                n_docs=n_docs,
                n_terms=n_terms,
                per_field=per_field,
                belief_ids_off=belief_ids_off,
                vocab_off=vocab_off,
                dl_off=dl_off,
                idf_off=idf_off,
                per_field_off=per_field_off,
                dl_anchor_off=dl_anchor_off,
                ql_off=ql_off,
                csc_off=offset,
                csr_nnz=int(tf.nnz),
                anchor_csr_nnz=int(tf_anchor.nnz) if tf_anchor is not None else 0,
            ),
        )

        return cls(
            belief_ids=belief_ids,
            vocabulary=vocab,
            tf=tf,
            dl=dl,
            avgdl=avgdl,
            idf=idf,
            anchor_weight=anchor_weight,
            k1=k1,
            b=b,
            k3=k3,
            per_field=per_field,
            tf_anchor=tf_anchor,
            dl_anchor=dl_anchor,
            avgdl_anchor=avgdl_anchor,
            b_anchor=b_anchor,
            content_fp=content_fp,
            anchor_fp=anchor_fp,
            cf=cf,
            total_tokens=total_tokens,
            vocab_size=vocab_size,
            dl_log1p=dl_log1p,
        )


def _write_csr_section(buf: io.BytesIO, mat: sp.csr_matrix) -> None:
    """Write a CSR matrix block (`indptr`, `nnz`, `indices`, `data`) to `buf`."""
    import numpy as np  # noqa: PLC0415

    indptr = np.asarray(mat.indptr, dtype=np.int64)
    indices = np.asarray(mat.indices, dtype=np.int64)
    data_arr = np.asarray(mat.data, dtype=np.float32)
    buf.write(indptr.tobytes())
    buf.write(np.uint64(data_arr.size).tobytes())
    buf.write(indices.tobytes())
    buf.write(data_arr.tobytes())


def _read_csr_section(
    view: memoryview,
    offset: int,
    n_docs: int,
    n_terms: int,
) -> tuple[sp.csr_matrix, int]:
    """Read a CSR matrix block from `view` starting at `offset`."""
    import numpy as np  # noqa: PLC0415
    import scipy.sparse as sp  # noqa: PLC0415

    indptr = np.array(
        np.frombuffer(view, dtype=np.int64, count=n_docs + 1, offset=offset),
        copy=True,
    )
    offset += 8 * (n_docs + 1)
    nnz = int(np.frombuffer(view, dtype=np.uint64, count=1, offset=offset)[0])
    offset += 8
    indices = np.array(
        np.frombuffer(view, dtype=np.int64, count=nnz, offset=offset),
        copy=True,
    )
    offset += 8 * nnz
    data_arr = np.array(
        np.frombuffer(view, dtype=np.float32, count=nnz, offset=offset),
        copy=True,
    )
    offset += 4 * nnz
    if n_docs == 0 or n_terms == 0:
        mat = sp.csr_matrix(
            (max(n_docs, 0), max(n_terms, 0)), dtype=np.float32,
        )
    else:
        mat = sp.csr_matrix((data_arr, indices, indptr), shape=(n_docs, n_terms))
    return mat, offset


def _write_csc_section(buf: io.BytesIO, mat: sp.csr_matrix) -> None:
    """Write a canonical (deduplicated, sorted-row) CSC block to `buf`."""
    import numpy as np  # noqa: PLC0415

    csc = mat.tocsc()
    csc.sum_duplicates()
    csc.sort_indices()
    csc_indptr = np.asarray(csc.indptr, dtype=np.int64)
    csc_indices = np.asarray(csc.indices, dtype=np.int64)
    csc_data = np.asarray(csc.data, dtype=np.float32)
    buf.write(csc_indptr.tobytes())
    buf.write(np.uint64(csc_data.size).tobytes())
    buf.write(csc_indices.tobytes())
    buf.write(csc_data.tobytes())


def _slice_typed_view(
    view: memoryview,
    off: int,
    count: int,
    itemsize: int,
    fmt: str,
    limit: int,
) -> memoryview:
    """Return a bounds-checked zero-copy typed `memoryview` slice."""
    end = off + count * itemsize
    if off < 0 or end < off or end > limit:
        raise ValueError("BM25Index v8 payload slice out of bounds")
    return view[off:end].cast(fmt)


@dataclass(frozen=True)
class _V8ExpectedLayout:
    n_docs: int
    n_terms: int
    per_field: bool
    belief_ids_off: int
    vocab_off: int
    dl_off: int
    idf_off: int
    per_field_off: int
    dl_anchor_off: int
    ql_off: int
    csc_off: int
    csr_nnz: int
    anchor_csr_nnz: int


@dataclass(frozen=True)
class _V8Footer:
    belief_ids_off: int
    vocab_off: int
    dl_off: int
    idf_off: int
    per_field_off: int
    dl_anchor_off: int
    ql_off: int
    csc_off: int
    anchor_csc_off: int
    payload_crc32: int


def _unpack_and_verify_v8_footer(view: memoryview) -> tuple[_V8Footer, int]:
    """Unpack the trailing v8 footer and verify magic + CRC32 over payload."""
    total_len = len(view)
    if total_len < _V8_HEADER_STRUCT.size + _V8_FOOTER_STRUCT.size:
        raise ValueError("BM25Index v8 payload too short")
    payload_end = total_len - _V8_FOOTER_STRUCT.size
    (
        belief_ids_off,
        vocab_off,
        dl_off,
        idf_off,
        per_field_off,
        dl_anchor_off,
        ql_off,
        csc_off,
        anchor_csc_off,
        payload_crc32,
        footer_magic,
    ) = _V8_FOOTER_STRUCT.unpack_from(view, payload_end)
    if footer_magic != _V8_FOOTER_MAGIC:
        raise ValueError("BM25Index v8 footer magic mismatch")
    actual_crc32 = zlib.crc32(view[:payload_end]) & 0xFFFFFFFF
    if actual_crc32 != payload_crc32:
        raise ValueError("BM25Index v8 payload CRC32 mismatch")
    return (
        _V8Footer(
            belief_ids_off=belief_ids_off,
            vocab_off=vocab_off,
            dl_off=dl_off,
            idf_off=idf_off,
            per_field_off=per_field_off,
            dl_anchor_off=dl_anchor_off,
            ql_off=ql_off,
            csc_off=csc_off,
            anchor_csc_off=anchor_csc_off,
            payload_crc32=payload_crc32,
        ),
        payload_end,
    )


def _validate_csc_structure(
    indptr: memoryview,
    indices: memoryview,
    n_terms: int,
    n_docs: int,
    nnz: int,
) -> None:
    """Validate CSC `indptr` monotonicity and strict per-column row bounds."""
    indptr_list: list[int] = indptr.tolist()
    if indptr_list[0] != 0 or indptr_list[n_terms] != nnz:
        raise ValueError("BM25Index v8 CSC indptr inconsistent with nnz")
    indices_list: list[int] = indices.tolist()
    prev_ptr = 0
    for j in range(n_terms):
        end = indptr_list[j + 1]
        if end < prev_ptr:
            raise ValueError("BM25Index v8 CSC indptr not monotonic")
        prev_row = -1
        for p in range(prev_ptr, end):
            row = indices_list[p]
            if row <= prev_row or row >= n_docs:
                raise ValueError(
                    "BM25Index v8 CSC row index out of range or unsorted"
                )
            prev_row = row
        prev_ptr = end


def _parse_csc_views(
    view: memoryview,
    off: int,
    n_terms: int,
    n_docs: int,
    limit: int,
    *,
    expected_nnz: int | None = None,
) -> tuple[memoryview, memoryview, memoryview, int]:
    """Validate and slice a v8 CSC block into `(indptr, indices, data, end_off)`."""
    indptr_end = off + (n_terms + 1) * 8
    if off < 0 or indptr_end + 8 > limit:
        raise ValueError("BM25Index v8 CSC header truncated")
    indptr = view[off:indptr_end].cast("q")
    nnz = int(struct.unpack_from("=Q", view, indptr_end)[0])
    if expected_nnz is not None and nnz != expected_nnz:
        raise ValueError("BM25Index v8 CSC nnz disagrees with CSR nnz")
    indices_off = indptr_end + 8
    indices_end = indices_off + nnz * 8
    data_end = indices_end + nnz * 4
    if data_end > limit:
        raise ValueError("BM25Index v8 CSC postings truncated")
    indices = view[indices_off:indices_end].cast("q")
    data = view[indices_end:data_end].cast("f")
    _validate_csc_structure(indptr, indices, n_terms, n_docs, nnz)
    return indptr, indices, data, data_end


def _validate_v8_trailer(
    view: memoryview,
    layout: _V8ExpectedLayout,
) -> None:
    """Validate the v8 CRC32, exact footer offsets, and CSC block(s)."""
    footer, payload_end = _unpack_and_verify_v8_footer(view)
    if (
        footer.belief_ids_off != layout.belief_ids_off
        or footer.vocab_off != layout.vocab_off
        or footer.dl_off != layout.dl_off
        or footer.idf_off != layout.idf_off
        or footer.per_field_off != layout.per_field_off
        or footer.dl_anchor_off != layout.dl_anchor_off
        or footer.ql_off != layout.ql_off
        or footer.csc_off != layout.csc_off
    ):
        raise ValueError("BM25Index v8 footer offsets do not match layout")
    _, _, _, next_off = _parse_csc_views(
        view,
        footer.csc_off,
        layout.n_terms,
        layout.n_docs,
        payload_end,
        expected_nnz=layout.csr_nnz,
    )
    if layout.per_field:
        if footer.anchor_csc_off != next_off:
            raise ValueError("BM25Index v8 anchor CSC offset mismatch")
        _, _, _, next_off = _parse_csc_views(
            view,
            footer.anchor_csc_off,
            layout.n_terms,
            layout.n_docs,
            payload_end,
            expected_nnz=layout.anchor_csr_nnz,
        )
    elif footer.anchor_csc_off != 0:
        raise ValueError("BM25Index v8 unexpected anchor CSC offset")
    if next_off != payload_end:
        raise ValueError("BM25Index v8 trailing bytes before footer")


def _verify_v8_cold_offsets(
    view: memoryview,
    footer: _V8Footer,
    n_docs: int,
    n_terms: int,
    payload_end: int,
) -> tuple[bool, float, float, int, int]:
    """Verify exact contiguous v8 section boundaries in O(1) without scanning CSR."""
    if footer.belief_ids_off != _V8_HEADER_STRUCT.size:
        raise ValueError("BM25Index v8 belief_ids offset mismatch")
    if not (footer.belief_ids_off <= footer.vocab_off <= footer.dl_off):
        raise ValueError("BM25Index v8 string table offsets out of order")
    if footer.idf_off != footer.dl_off + n_docs * 4:
        raise ValueError("BM25Index v8 idf offset mismatch")
    csr_off = footer.idf_off + n_terms * 4
    csr_nnz_off = csr_off + (n_docs + 1) * 8
    if csr_nnz_off + 8 > payload_end:
        raise ValueError("BM25Index v8 CSR header truncated")
    csr_nnz = int(struct.unpack_from("=Q", view, csr_nnz_off)[0])
    if footer.per_field_off != csr_nnz_off + 8 + csr_nnz * 12:
        raise ValueError("BM25Index v8 per_field offset mismatch")
    if footer.per_field_off + _V8_PER_FIELD_STRUCT.size > payload_end:
        raise ValueError("BM25Index v8 per_field header truncated")
    per_field_u8, b_anchor, avgdl_anchor = _V8_PER_FIELD_STRUCT.unpack_from(
        view, footer.per_field_off,
    )
    if per_field_u8 not in (0, 1):
        raise ValueError("BM25Index v8 invalid per_field flag")
    per_field = bool(per_field_u8)
    a_csr_nnz = 0
    if per_field:
        expected_dl_anchor = footer.per_field_off + _V8_PER_FIELD_STRUCT.size
        if footer.dl_anchor_off != expected_dl_anchor:
            raise ValueError("BM25Index v8 dl_anchor offset mismatch")
        a_csr_off = expected_dl_anchor + n_docs * 4
        a_csr_nnz_off = a_csr_off + (n_docs + 1) * 8
        if a_csr_nnz_off + 8 > payload_end:
            raise ValueError("BM25Index v8 anchor CSR header truncated")
        a_csr_nnz = int(struct.unpack_from("=Q", view, a_csr_nnz_off)[0])
        fp_off = a_csr_nnz_off + 8 + a_csr_nnz * 12
    else:
        if footer.dl_anchor_off != 0 or footer.anchor_csc_off != 0:
            raise ValueError("BM25Index v8 unexpected anchor offsets")
        fp_off = footer.per_field_off + _V8_PER_FIELD_STRUCT.size
    if fp_off + 1 > payload_end:
        raise ValueError("BM25Index v8 fingerprint flag truncated")
    have_fp_u8 = int(view[fp_off])
    if have_fp_u8 not in (0, 1):
        raise ValueError("BM25Index v8 invalid fingerprint flag")
    expected_ql_off = fp_off + 1 + (n_docs * 16 if have_fp_u8 else 0)
    if footer.ql_off != expected_ql_off:
        raise ValueError("BM25Index v8 QL offset mismatch")
    expected_csc_off = (
        footer.ql_off + _V8_QL_HEADER_STRUCT.size + n_terms * 8 + n_docs * 8
    )
    if footer.csc_off != expected_csc_off:
        raise ValueError("BM25Index v8 CSC offset mismatch")
    return per_field, float(b_anchor), float(avgdl_anchor), csr_nnz, a_csr_nnz


def _read_len_prefixed_strings(
    raw: bytes | bytearray,
    base_offset: int,
    start: int,
    end: int,
    count: int,
) -> list[str]:
    """Decode `count` uint32-length-prefixed UTF-8 strings from `raw`."""
    abs_pos = base_offset + start
    abs_end = base_offset + end
    if start < 0 or end < start or abs_end > len(raw):
        raise ValueError("BM25Index v8 string table out of bounds")
    unpack_u32 = struct.Struct("=I").unpack_from
    out: list[str] = []
    append = out.append
    for _ in range(count):
        if abs_pos + 4 > abs_end:
            raise ValueError("BM25Index v8 string length truncated")
        length = int(unpack_u32(raw, abs_pos)[0])
        abs_pos += 4
        next_pos = abs_pos + length
        if next_pos > abs_end:
            raise ValueError("BM25Index v8 string payload truncated")
        append(raw[abs_pos:next_pos].decode("utf-8"))
        abs_pos = next_pos
    if abs_pos != abs_end:
        raise ValueError("BM25Index v8 string table length mismatch")
    return out


def _cold_query_term_counts(
    q_tokens: Sequence[str],
    vocabulary: dict[str, int],
    idf: Any,
) -> dict[int, int]:
    """Accumulate in-vocabulary query term counts with `#2042` stopword guard."""
    stopword_stems = _high_df_stopword_stems()
    qf: dict[int, int] = {}
    non_stop_qf: dict[int, int] = {}
    for t in q_tokens:
        j = vocabulary.get(t)
        if j is None:
            continue
        qf[j] = qf.get(j, 0) + 1
        if not (
            t in stopword_stems
            and float(idf[j]) <= _HALF_CORPUS_IDF
        ):
            non_stop_qf[j] = non_stop_qf.get(j, 0) + 1
    return non_stop_qf if non_stop_qf else qf


def _cold_ql_query_counts(
    q_tokens: Sequence[str],
    vocabulary: dict[str, int],
    idf: Any,
) -> dict[str, int]:
    """Accumulate query term counts (including OOV) with `#2042` stopword guard."""
    stopword_stems = _high_df_stopword_stems()
    q_counts: dict[str, int] = {}
    non_stop_counts: dict[str, int] = {}
    for t in q_tokens:
        q_counts[t] = q_counts.get(t, 0) + 1
        col = vocabulary.get(t)
        if not (
            col is not None
            and t in stopword_stems
            and float(idf[col]) <= _HALF_CORPUS_IDF
        ):
            non_stop_counts[t] = non_stop_counts.get(t, 0) + 1
    return non_stop_counts if non_stop_counts else q_counts


@dataclass
class BM25ColdReader:
    """Pure-stdlib cold query reader for v8 BM25F sidecar blobs.

    Reads the fixed header, trailing offset table, `belief_ids`, `vocabulary`,
    and zero-copy `memoryview` slices over 1D arrays and CSC term postings
    without importing `numpy` or `scipy`. Scoring touches only the query
    terms' CSC posting slices and matches `BM25Index.score`,
    `BM25Index.score_dirichlet_ql`, and `BM25Index.score_dirichlet_ql_text`.
    """

    belief_ids: list[str]
    vocabulary: dict[str, int]
    dl: memoryview
    idf: memoryview
    avgdl: float
    anchor_weight: int
    k1: float
    b: float
    k3: float
    per_field: bool
    dl_anchor: memoryview | None
    avgdl_anchor: float
    b_anchor: float
    cf: memoryview
    total_tokens: int
    vocab_size: int
    dl_log1p: memoryview
    _csc_indptr: memoryview = field(repr=False)
    _csc_indices: memoryview = field(repr=False)
    _csc_data: memoryview = field(repr=False)
    _anchor_csc_indptr: memoryview | None = field(default=None, repr=False)
    _anchor_csc_indices: memoryview | None = field(default=None, repr=False)
    _anchor_csc_data: memoryview | None = field(default=None, repr=False)
    _row_of_id_cache: dict[str, int] | None = field(
        default=None, init=False, repr=False, compare=False,
    )

    @classmethod
    def from_bytes(
        cls,
        blob: bytes | bytearray,
        *,
        offset: int = 0,
    ) -> BM25ColdReader:
        """Parse a v8 `BM25Index.serialize()` payload without numpy or scipy."""
        if offset < 0 or offset > len(blob):
            raise ValueError("BM25ColdReader offset out of bounds")
        view = memoryview(blob)[offset:]
        total_len = len(view)
        min_len = _V8_HEADER_STRUCT.size + _V8_FOOTER_STRUCT.size
        if total_len < min_len:
            raise ValueError("BM25Index v8 payload too short")

        (
            magic,
            version,
            anchor_weight,
            k1,
            b,
            avgdl,
            k3,
            n_docs,
            n_terms,
        ) = _V8_HEADER_STRUCT.unpack_from(view, 0)
        if magic != _SERIALIZE_MAGIC:
            raise ValueError("BM25Index payload missing magic header")
        if version != _SERIALIZE_VERSION:
            raise ValueError(
                f"BM25Index version mismatch: payload {version}, "
                f"expected {_SERIALIZE_VERSION}"
            )

        footer, payload_end = _unpack_and_verify_v8_footer(view)
        per_field, b_anchor, avgdl_anchor, csr_nnz, a_csr_nnz = (
            _verify_v8_cold_offsets(view, footer, n_docs, n_terms, payload_end)
        )

        belief_ids = _read_len_prefixed_strings(
            blob, offset, footer.belief_ids_off, footer.vocab_off, n_docs,
        )
        terms = _read_len_prefixed_strings(
            blob, offset, footer.vocab_off, footer.dl_off, n_terms,
        )
        vocabulary = {t: i for i, t in enumerate(terms)}

        dl = _slice_typed_view(view, footer.dl_off, n_docs, 4, "f", payload_end)
        idf = _slice_typed_view(view, footer.idf_off, n_terms, 4, "f", payload_end)
        dl_anchor: memoryview | None = (
            _slice_typed_view(
                view, footer.dl_anchor_off, n_docs, 4, "f", payload_end,
            )
            if per_field
            else None
        )

        total_tokens, vocab_size = _V8_QL_HEADER_STRUCT.unpack_from(
            view, footer.ql_off,
        )
        cf_off = footer.ql_off + _V8_QL_HEADER_STRUCT.size
        cf = _slice_typed_view(view, cf_off, n_terms, 8, "q", payload_end)
        dl_log1p_off = cf_off + n_terms * 8
        dl_log1p = _slice_typed_view(
            view, dl_log1p_off, n_docs, 8, "d", payload_end,
        )

        csc_indptr, csc_indices, csc_data, next_off = _parse_csc_views(
            view,
            footer.csc_off,
            n_terms,
            n_docs,
            payload_end,
            expected_nnz=csr_nnz,
        )
        a_csc_indptr: memoryview | None = None
        a_csc_indices: memoryview | None = None
        a_csc_data: memoryview | None = None
        if per_field:
            if footer.anchor_csc_off != next_off:
                raise ValueError("BM25Index v8 anchor CSC offset mismatch")
            a_csc_indptr, a_csc_indices, a_csc_data, next_off = _parse_csc_views(
                view,
                footer.anchor_csc_off,
                n_terms,
                n_docs,
                payload_end,
                expected_nnz=a_csr_nnz,
            )
        if next_off != payload_end:
            raise ValueError("BM25Index v8 trailing bytes before footer")

        return cls(
            belief_ids=belief_ids,
            vocabulary=vocabulary,
            dl=dl,
            idf=idf,
            avgdl=float(avgdl),
            anchor_weight=int(anchor_weight),
            k1=float(k1),
            b=float(b),
            k3=float(k3),
            per_field=per_field,
            dl_anchor=dl_anchor,
            avgdl_anchor=float(avgdl_anchor),
            b_anchor=float(b_anchor),
            cf=cf,
            total_tokens=int(total_tokens),
            vocab_size=int(vocab_size),
            dl_log1p=dl_log1p,
            _csc_indptr=csc_indptr,
            _csc_indices=csc_indices,
            _csc_data=csc_data,
            _anchor_csc_indptr=a_csc_indptr,
            _anchor_csc_indices=a_csc_indices,
            _anchor_csc_data=a_csc_data,
        )

    def _row_of_id(self) -> dict[str, int]:
        """Cached mapping from belief_id to row index."""
        if self._row_of_id_cache is None:
            self._row_of_id_cache = {
                bid: i for i, bid in enumerate(self.belief_ids)
            }
        return self._row_of_id_cache

    def term_df(self, term: str) -> int:
        """Return document frequency of `term` in the content stream in O(1)."""
        col = self.vocabulary.get(term)
        if col is None:
            return 0
        return int(self._csc_indptr[col + 1]) - int(self._csc_indptr[col])

    def _score_single_field(self, qf: dict[int, int]) -> dict[int, float]:
        """Accumulate legacy single-field BM25F scores over CSC postings.

        Computes per-cell float32 TF saturation matching `BM25Index.score` and
        accumulates the dot product in float64 in ascending `term_id` (CSR
        column) order.
        """
        f32 = _f32
        k1_f32 = f32(self.k1)
        k1_plus_1_f32 = f32(self.k1 + 1.0)
        b_f32 = f32(self.b)
        one_minus_b_f32 = f32(1.0 - self.b)
        use_len_norm = self.avgdl > 0.0
        avgdl_f32 = f32(self.avgdl) if use_len_norm else 1.0
        k3 = self.k3
        k3_plus_1 = k3 + 1.0

        dl = self.dl
        idf = self.idf
        indptr = self._csc_indptr
        indices = self._csc_indices
        data = self._csc_data

        doc_scores: dict[int, float] = {}
        for j, count in sorted(qf.items()):
            q_weight = float(idf[j]) * (k3_plus_1 * count / (k3 + count))
            if q_weight == 0.0:
                continue
            start = int(indptr[j])
            end = int(indptr[j + 1])
            for p in range(start, end):
                doc = int(indices[p])
                tf_val = float(data[p])
                ln = (
                    f32(one_minus_b_f32 + f32(b_f32 * f32(float(dl[doc]) / avgdl_f32)))
                    if use_len_norm
                    else 1.0
                )
                per_cell_norm = f32(k1_f32 * ln)
                sat = f32(f32(tf_val * k1_plus_1_f32) / f32(tf_val + per_cell_norm))
                doc_scores[doc] = doc_scores.get(doc, 0.0) + sat * q_weight
        return doc_scores

    def _score_per_field(self, qf: dict[int, int]) -> dict[int, float]:
        """Accumulate `#1180` per-field BM25F scores over content + anchor CSC.

        Computes per-cell float32 saturated weights matching
        `BM25Index._saturated_per_field` and accumulates the dot product in
        float64 in ascending `term_id` order.
        """
        f32 = _f32
        k1_f32 = f32(self.k1)
        k1_plus_1_f32 = f32(self.k1 + 1.0)
        b_f32 = f32(self.b)
        one_minus_b_f32 = f32(1.0 - self.b)
        use_c_norm = self.avgdl > 0.0
        avgdl_f32 = f32(self.avgdl) if use_c_norm else 1.0

        ba_f32 = f32(self.b_anchor)
        one_minus_ba_f32 = f32(1.0 - self.b_anchor)
        use_a_norm = self.avgdl_anchor > 0.0
        avgdla_f32 = f32(self.avgdl_anchor) if use_a_norm else 1.0
        aw_f32 = f32(float(self.anchor_weight))
        k3 = self.k3
        k3_plus_1 = k3 + 1.0

        dl = self.dl
        dl_anchor = self.dl_anchor
        idf = self.idf
        c_indptr = self._csc_indptr
        c_indices = self._csc_indices
        c_data = self._csc_data

        a_indptr = self._anchor_csc_indptr
        a_indices = self._anchor_csc_indices
        a_data = self._anchor_csc_data
        use_anchor = (
            self.anchor_weight > 0
            and dl_anchor is not None
            and a_indptr is not None
            and a_indices is not None
            and a_data is not None
            and len(a_indices) > 0
        )

        doc_scores: dict[int, float] = {}
        for j, count in sorted(qf.items()):
            q_weight = float(idf[j]) * (k3_plus_1 * count / (k3 + count))
            if q_weight == 0.0:
                continue
            term_wt: dict[int, float] = {}
            for p in range(int(c_indptr[j]), int(c_indptr[j + 1])):
                doc = int(c_indices[p])
                ln = (
                    f32(one_minus_b_f32 + f32(b_f32 * f32(float(dl[doc]) / avgdl_f32)))
                    if use_c_norm
                    else 1.0
                )
                term_wt[doc] = f32(float(c_data[p]) / ln)

            if use_anchor:
                assert dl_anchor is not None
                assert a_indptr is not None
                assert a_indices is not None
                assert a_data is not None
                for p in range(int(a_indptr[j]), int(a_indptr[j + 1])):
                    doc = int(a_indices[p])
                    aln = (
                        f32(
                            one_minus_ba_f32
                            + f32(ba_f32 * f32(float(dl_anchor[doc]) / avgdla_f32))
                        )
                        if use_a_norm
                        else 1.0
                    )
                    a_val = f32(f32(aw_f32 * float(a_data[p])) / aln)
                    prev_wt = term_wt.get(doc)
                    term_wt[doc] = a_val if prev_wt is None else f32(prev_wt + a_val)

            for doc, wt in term_wt.items():
                if wt > 0.0:
                    sat = f32(f32(k1_plus_1_f32 * wt) / f32(k1_f32 + wt))
                    doc_scores[doc] = doc_scores.get(doc, 0.0) + sat * q_weight
        return doc_scores

    def score(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[tuple[str, float]]:
        """Return the top-K ``(belief_id, score)`` pairs for `query`."""
        if not query or not query.strip():
            return []
        if not self.belief_ids or not self.vocabulary:
            return []
        q_tokens = tokenize_stemmed(query)
        if not q_tokens:
            return []
        qf = _cold_query_term_counts(q_tokens, self.vocabulary, self.idf)
        if not qf:
            return []

        doc_scores = (
            self._score_per_field(qf)
            if self.per_field
            else self._score_single_field(qf)
        )
        if not doc_scores:
            return []

        belief_ids = self.belief_ids
        items = [
            (belief_ids[doc], _quantize_bm25_score(sc))
            for doc, sc in doc_scores.items()
            if sc > 0.0
        ]
        if not items:
            return []
        if 0 <= top_k < len(items) // 4:
            return heapq.nsmallest(
                top_k, items, key=lambda pair: (-pair[1], pair[0]),
            )
        items.sort(key=lambda pair: (-pair[1], pair[0]))
        return items[:top_k]

    def _lookup_term_tfs_for_candidates(
        self,
        col: int,
        cand_rows: dict[int, str],
    ) -> dict[int, float]:
        """Extract `tf[row, col]` for candidate rows using CSC column `col`."""
        start = int(self._csc_indptr[col])
        end = int(self._csc_indptr[col + 1])
        indices = self._csc_indices
        data = self._csc_data
        df = end - start
        out: dict[int, float] = {}
        if df <= len(cand_rows) * 4:
            for p in range(start, end):
                r = int(indices[p])
                if r in cand_rows:
                    out[r] = float(data[p])
            return out
        for r in cand_rows:
            pos = bisect.bisect_left(indices, r, start, end)
            if pos < end and int(indices[pos]) == r:
                out[r] = float(data[pos])
        return out

    def score_dirichlet_ql(
        self,
        query: str,
        candidate_ids: Sequence[str],
        *,
        mu: float = DEFAULT_DIRICHLET_MU,
        saturate_log1p: bool = True,
    ) -> dict[str, float]:
        """Score `candidate_ids` using Dirichlet-smoothed query likelihood (#1933)."""
        if not query or not query.strip() or not candidate_ids:
            return {}
        q_tokens = tokenize_stemmed(query)
        if not q_tokens:
            return {}

        row_of_id = self._row_of_id()
        cand_rows: dict[int, str] = {}
        for bid in candidate_ids:
            r = row_of_id.get(bid)
            if r is not None:
                cand_rows[r] = bid
        if not cand_rows:
            return {}

        q_counts = _cold_ql_query_counts(q_tokens, self.vocabulary, self.idf)
        mu_safe = float(mu) if mu > DIRICHLET_MU_FLOOR else DIRICHLET_MU_FLOOR
        denom_c = float(self.total_tokens + self.vocab_size)
        if denom_c <= 0.0:
            denom_c = 1.0
        oov_mu_p = mu_safe * (1.0 / denom_c)

        in_terms: list[tuple[int, float, float]] = []
        oov_qf_total = 0.0
        k3 = self.k3
        k3_plus_1 = k3 + 1.0
        for term, qf_count in q_counts.items():
            q_weight = k3_plus_1 * qf_count / (k3 + qf_count)
            col = self.vocabulary.get(term)
            if col is None:
                oov_qf_total += q_weight
            else:
                mu_p = mu_safe * ((float(self.cf[col]) + 1.0) / denom_c)
                in_terms.append((col, q_weight, mu_p))

        len_arr = self.dl_log1p if saturate_log1p else self.dl
        denom_by_row: dict[int, float] = {
            r: float(len_arr[r]) + mu_safe for r in cand_rows
        }
        scores_by_row: dict[int, float] = dict.fromkeys(cand_rows, 0.0)

        for col, q_weight, mu_p in in_terms:
            term_tfs = self._lookup_term_tfs_for_candidates(col, cand_rows)
            for r, denom_d in denom_by_row.items():
                tf_val = term_tfs.get(r, 0.0)
                tf_eff = (
                    math.log1p(tf_val)
                    if (saturate_log1p and tf_val > 0.0)
                    else tf_val
                )
                prob = (tf_eff + mu_p) / denom_d
                if prob < PARTIAL_BAYESIAN_BM25_FLOOR:
                    prob = PARTIAL_BAYESIAN_BM25_FLOOR
                scores_by_row[r] += q_weight * math.log(prob)

        if oov_qf_total > 0.0:
            for r, denom_d in denom_by_row.items():
                prob = oov_mu_p / denom_d
                if prob < PARTIAL_BAYESIAN_BM25_FLOOR:
                    prob = PARTIAL_BAYESIAN_BM25_FLOOR
                scores_by_row[r] += oov_qf_total * math.log(prob)

        return {bid: scores_by_row[r] for r, bid in cand_rows.items()}

    def score_dirichlet_ql_text(
        self,
        query: str,
        text: str,
        *,
        mu: float = DEFAULT_DIRICHLET_MU,
        saturate_log1p: bool = True,
    ) -> float:
        """Score raw `text` (e.g. an external user lock) against index stats."""
        if not query or not query.strip():
            return 0.0
        q_tokens = tokenize_stemmed(query)
        if not q_tokens:
            return 0.0
        from aelfrice.scoring import dirichlet_ql_term_score  # noqa: PLC0415

        doc_tokens = tokenize_stemmed(text)
        doc_tfs: dict[str, int] = {}
        for t in doc_tokens:
            doc_tfs[t] = doc_tfs.get(t, 0) + 1
        doc_eff_len = (
            sum(math.log1p(c) for c in doc_tfs.values())
            if saturate_log1p
            else float(len(doc_tokens))
        )
        q_counts = _cold_ql_query_counts(q_tokens, self.vocabulary, self.idf)
        total = 0.0
        k3 = self.k3
        k3_plus_1 = k3 + 1.0
        for term, qf_count in q_counts.items():
            q_weight = k3_plus_1 * qf_count / (k3 + qf_count)
            col = self.vocabulary.get(term)
            cf_term = int(self.cf[col]) if col is not None else 0
            total += q_weight * dirichlet_ql_term_score(
                float(doc_tfs.get(term, 0)),
                doc_eff_len,
                cf_term,
                self.total_tokens,
                self.vocab_size,
                mu=mu,
                saturate_log1p=saturate_log1p,
            )
        return total

    def score_beliefs(
        self,
        store: MemoryStore,
        query: str,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[Belief]:
        """Return the top-K Belief objects for `query`, materialised from `store`."""
        out: list[Belief] = []
        for bid, _ in self.score(query, top_k=top_k):
            b = store.get_belief(bid)
            if b is not None:
                out.append(b)
        return out


# Sidecar file framing (#1135). The payload after the header is the
# `BM25Index.serialize()` blob, which carries its own magic + version.
_SIDECAR_MAGIC: Final[bytes] = b"AELFB25S"
_SIDECAR_VERSION: Final[int] = 1
_SIDECAR_SUFFIX: Final[str] = ".bm25f"


def sidecar_path_for(
    store: MemoryStore, *, for_write: bool = False
) -> Path | None:
    """The persistent-index sidecar path for `store`, or None when there
    is nothing to persist against.

    None for an in-memory store — nothing to key a sidecar to — and,
    when `for_write` is set, for a read-only handle (#1416). `mode=ro`
    stops the engine writing the *database*; it does nothing about a
    file aelfrice writes beside it, and a retrieval through a read-only
    handle was observed creating `memory.db.bm25f` in a directory the
    caller was only supposed to be reading. That also reaches the #1328
    diagnostics, which open the live store `mode=ro` precisely so they
    cannot change it.

    Only the write is suppressed. A read-only handle still *loads* an
    existing sidecar: reading a blob costs the directory nothing, and
    disabling the load as well would silently make every read-only
    retrieval rebuild the index from scratch.
    """
    db_path = store.db_path
    if db_path == ":memory:":
        return None
    if for_write and store.read_only:
        return None
    return Path(db_path + _SIDECAR_SUFFIX)


def _read_outer_sidecar_header(
    fh: Any,
    store: MemoryStore,
    outer_len: int,
) -> bool:
    """Validate outer sidecar header magic, version, scope, and generation."""
    head = fh.read(outer_len)
    if len(head) < outer_len or head[: len(_SIDECAR_MAGIC)] != _SIDECAR_MAGIC:
        return False
    off = len(_SIDECAR_MAGIC)
    version, generation, scope_len = struct.unpack_from("=IQI", head, off)
    if version != _SIDECAR_VERSION or generation != store.store_generation():
        return False
    scope = fh.read(scope_len)
    if len(scope) < scope_len:
        return False
    return bool(scope.decode("utf-8") == store.local_scope_id)


def _read_inner_anchor_weight(fh: Any, inner_len: int) -> int | None:
    """Read and validate the inner BM25 header to extract `anchor_weight`."""
    inner = fh.read(inner_len)
    if len(inner) < inner_len or inner[: len(_SERIALIZE_MAGIC)] != _SERIALIZE_MAGIC:
        return None
    ioff = len(_SERIALIZE_MAGIC)
    serialize_version, anchor_weight = struct.unpack_from("=Ii", inner, ioff)
    if serialize_version != _SERIALIZE_VERSION:
        return None
    return int(anchor_weight)


def sidecar_anchor_weight(store: MemoryStore) -> int | None:
    """The `anchor_weight` a *fresh* sidecar for `store` was built under.

    Returns None when there is no readable sidecar, when the blob belongs to
    another store, when its generation stamp is stale, or when either header
    fails to parse. Reads the two fixed-width headers and nothing else — a
    few dozen bytes — so a caller can consult it on the path that decides
    what to build, before any deserialisation happens.

    Why the parameter is worth reading back off the blob: `anchor_weight` is
    the one index parameter resolved from a *decaying* posterior (#757), so
    two processes that read their own wall clocks seconds apart can decode
    different integers out of the `[1, 10]` band. `_load_sidecar` then
    rejects the blob, which is correct — the two describe different
    documents — but it makes the out-of-band warm (#1513) pay a full build
    and leave the fire it was meant to spare rebuilding anyway.
    """
    path = sidecar_path_for(store)
    if path is None:
        return None
    outer_len = len(_SIDECAR_MAGIC) + 4 + 8 + 4
    inner_len = len(_SERIALIZE_MAGIC) + 4 + 4
    try:
        with path.open("rb") as fh:
            if not _read_outer_sidecar_header(fh, store, outer_len):
                return None
            return _read_inner_anchor_weight(fh, inner_len)
    except Exception:  # noqa: BLE001 — an unreadable sidecar just means "resolve normally"
        return None


# #1407. The per-fire sidecar-outcome snapshot lives in `aelfrice.sidecar_outcome`,
# a leaf module that imports nothing outside the standard library. `bm25` writes it
# and re-exports it here so existing callers keep working; the hook reads and resets
# it through the leaf module, so a gate-skipped fire never pulls numpy / scipy /
# snowballstemmer in just to record that it did no index work (#1351).


@dataclass
class BM25IndexCache:
    """Lazy, invalidation-aware wrapper around a single `BM25Index`.

    Subscribes to the store's invalidation callback registry on
    construction, so any belief / edge mutation drops the cached
    index. The next `get()` rebuilds.

    #1135: for on-disk stores the built index is also persisted to a
    sidecar file (`<db-path>.bm25f`) stamped with the store's durable
    generation counter and scope id. A fresh process (the
    UserPromptSubmit hook is one per prompt) deserialises the sidecar
    instead of re-tokenising + re-stemming the whole corpus — measured
    584 ms build vs low-ms load at 5k beliefs. Staleness is decided by
    the stamp: any belief/edge content mutation bumps the generation
    in the same transaction (see `MemoryStore._commit_mutation`), so a
    matching stamp proves the blob reflects current content. Loads and
    writes are fail-soft — a missing, corrupt, foreign (scope-id
    mismatch), stale, or parameter-mismatched sidecar falls back to a
    build; an unwritable sidecar is skipped silently.

    Per-instance: two caches pointing at different stores never share
    state. Thread safety is the caller's responsibility.
    """

    store: MemoryStore
    anchor_weight: int = DEFAULT_ANCHOR_WEIGHT
    k1: float = DEFAULT_K1
    b: float = DEFAULT_B
    k3: float = DEFAULT_K3
    per_field: bool = False
    b_anchor: float = DEFAULT_B_ANCHOR
    _index: BM25Index | None = field(default=None, init=False, repr=False)
    _cold_reader: BM25ColdReader | None = field(default=None, init=False, repr=False)
    _generation: int | None = field(default=None, init=False, repr=False)
    _subscribed: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        if not self._subscribed:
            self.store.add_invalidation_callback(self.invalidate)
            self._subscribed = True

    def get(self) -> BM25Index:
        """Return the current index; load the sidecar or build as needed."""
        if self._index is not None and self._generation is not None:
            # Revalidate against the durable counter: the in-process
            # invalidation callback only covers own-process mutations,
            # so without this a long-running process would
            # never see a sibling process's writes (the default-on
            # ingest hooks). One indexed point-read per get(); the
            # pre-#1135 behavior was a full rebuild per query.
            if (
                self.store.store_generation() != self._generation
                or not self._matches_sidecar_config(self._index)
            ):
                self._index = None
                self._cold_reader = None
        if self._index is None:
            self._index = self._load_sidecar()
        if self._index is not None:
            # #1407: reached with no build work — either the in-process
            # index survived revalidation, or the sidecar loaded fresh.
            _record_sidecar_outcome(SIDECAR_FRESH)
        if self._index is None:
            # Read the stamp BEFORE building: a mutation that lands
            # during the build makes the stamp stale, so the next
            # reader rebuilds rather than trusting a torn snapshot.
            generation = self.store.store_generation()
            # #1199: a stale sidecar is still a near-complete answer.
            # Measured on production traffic, 86% of retrieval-running
            # prompts landed here and re-tokenised ~45k documents to
            # absorb a change ratio under 0.1%. `update_from` reuses the
            # rows whose source text is unchanged and returns an index
            # identical to a full build; it declines (None) whenever it
            # cannot guarantee that, and then we build as before.
            index: BM25Index | None = None
            stale = self._load_sidecar(require_fresh=False)
            if stale is not None:
                index = BM25Index.update_from(
                    stale,
                    self.store,
                    anchor_weight=self.anchor_weight,
                    k1=self.k1,
                    b=self.b,
                    k3=self.k3,
                    per_field=self.per_field,
                    b_anchor=self.b_anchor,
                )
                if index is not None:
                    # #1407: stale sidecar reused via update_from.
                    _record_sidecar_outcome(SIDECAR_INCREMENTAL)
            if index is None:
                # #1407: built from scratch — the outcome #1380 is priced on.
                _record_sidecar_outcome(SIDECAR_FULL_REBUILD)
                index = BM25Index.build(
                    self.store,
                    anchor_weight=self.anchor_weight,
                    k1=self.k1,
                    b=self.b,
                    k3=self.k3,
                    per_field=self.per_field,
                    b_anchor=self.b_anchor,
                )
            self._index = index
            self._write_sidecar(self._index, generation)
            self._generation = generation
        return self._index

    def get_reader(self) -> BM25ColdReader | BM25Index:
        """Return a query-ready reader without importing numpy/scipy on a fresh v8 hit.

        If an in-process `BM25Index` or `BM25ColdReader` matches the store's
        current durable generation, returns it immediately. Otherwise tries to
        open the on-disk v8 sidecar through the pure-stdlib `BM25ColdReader`.
        On any miss, stale generation, pre-v8 format, corrupt payload, or
        config mismatch, falls back cleanly to `self.get()`, which rebuilds or
        updates the index and persists a fresh v8 sidecar for subsequent cold
        reads.
        """
        if self._index is not None and self._generation is not None:
            if (
                self.store.store_generation() == self._generation
                and self._matches_sidecar_config(self._index)
            ):
                _record_sidecar_outcome(SIDECAR_FRESH)
                return self._index
            self._index = None
            self._cold_reader = None
        if self._cold_reader is not None and self._generation is not None:
            if (
                self.store.store_generation() == self._generation
                and self._matches_sidecar_config(self._cold_reader)
            ):
                _record_sidecar_outcome(SIDECAR_FRESH)
                return self._cold_reader
            self._cold_reader = None
        reader = self._load_sidecar_cold()
        if reader is not None:
            self._cold_reader = reader
            _record_sidecar_outcome(SIDECAR_FRESH)
            return reader
        return self.get()

    def score_query(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[tuple[str, float]]:
        """Score `query` using the cold stdlib fast path when a fresh v8 sidecar exists."""
        return self.get_reader().score(query, top_k=top_k)

    def invalidate(self) -> None:
        """Drop the cached index. Wired to the store mutation hook.

        The sidecar file is left in place — its generation stamp no
        longer matches after the mutation, so every reader treats it
        as stale; the next `get()` rebuild overwrites it.
        """
        self._index = None
        self._cold_reader = None
        self._generation = None

    # --- Sidecar persistence (#1135) ----------------------------------

    def _matches_sidecar_config(
        self,
        index: BM25Index | BM25ColdReader,
    ) -> bool:
        """Return True iff `index` matches every scoring/tokenisation parameter."""
        # v2 stores k1/b as float64, so the round-trip is exact;
        # compare at full precision so a nearly-equal config never
        # reuses another config's sidecar.
        # v3 (#1166) stores k3 as float64 for the same exactness
        # reason; a blob written with qf saturation off must not be
        # served to a cache configured with it on.
        # v4 (#1180): the field split changes the scoring functional
        # form, not just a constant, so a legacy blob must never be
        # served to a per-field cache or vice versa. `b_anchor` only
        # participates in scoring under per_field, so it is compared
        # only there — otherwise flipping an inert knob would force a
        # pointless rebuild.
        return (
            index.anchor_weight == self.anchor_weight
            and index.k1 == self.k1
            and index.b == self.b
            and index.k3 == self.k3
            and index.per_field == self.per_field
            and (not self.per_field or index.b_anchor == self.b_anchor)
        )

    def _load_sidecar(self, *, require_fresh: bool = True) -> BM25Index | None:
        """Deserialise a valid sidecar, or None on any miss/mismatch.

        `require_fresh=False` accepts a blob whose generation stamp is
        stale, for use as the base of an incremental update (#1199).
        Every other check still applies — a blob from another store, an
        older format, or different tokenisation parameters describes
        different documents and is rejected either way. A stale-accepted
        load does not set `_generation`: the caller has not yet produced
        an index matching any generation.
        """
        path = sidecar_path_for(self.store)
        if path is None:
            return None
        try:
            blob = path.read_bytes()
            header_len = len(_SIDECAR_MAGIC) + 4 + 8 + 4
            if (
                len(blob) < header_len
                or blob[: len(_SIDECAR_MAGIC)] != _SIDECAR_MAGIC
            ):
                return None
            off = len(_SIDECAR_MAGIC)
            version, generation, scope_len = struct.unpack_from("=IQI", blob, off)
            if version != _SIDECAR_VERSION:
                return None
            off += 16
            scope = blob[off:off + scope_len].decode("utf-8")
            off += scope_len
            # Scope id catches a swapped-in different DB at the same
            # path; the generation stamp catches every content
            # mutation on this DB.
            if scope != self.store.local_scope_id:
                return None
            if require_fresh and generation != self.store.store_generation():
                return None
            index = BM25Index.deserialize(blob[off:])
            if not self._matches_sidecar_config(index):
                return None
            if require_fresh:
                self._generation = generation
            return index
        except Exception:  # noqa: BLE001 — any bad sidecar => rebuild
            return None

    def _read_fresh_sidecar_payload(self) -> tuple[bytes, int, int] | None:
        """Read sidecar bytes and verify outer header + fresh generation."""
        path = sidecar_path_for(self.store)
        if path is None:
            return None
        blob = path.read_bytes()
        header_len = len(_SIDECAR_MAGIC) + 4 + 8 + 4
        if (
            len(blob) < header_len
            or blob[: len(_SIDECAR_MAGIC)] != _SIDECAR_MAGIC
        ):
            return None
        off = len(_SIDECAR_MAGIC)
        version, generation, scope_len = struct.unpack_from("=IQI", blob, off)
        off += 16
        if version != _SIDECAR_VERSION or off + scope_len > len(blob):
            return None
        scope = blob[off:off + scope_len].decode("utf-8")
        off += scope_len
        if (
            scope != self.store.local_scope_id
            or generation != self.store.store_generation()
        ):
            return None
        return blob, off, generation

    def _load_sidecar_cold(self) -> BM25ColdReader | None:
        """Open a fresh v8 sidecar through the pure-stdlib reader, or None."""
        try:
            loaded = self._read_fresh_sidecar_payload()
            if loaded is None:
                return None
            blob, off, generation = loaded
            if len(blob) - off < _V8_HEADER_STRUCT.size:
                return None
            magic, payload_version, aw, k1, b, _avgdl, k3, _, _ = (
                _V8_HEADER_STRUCT.unpack_from(blob, off)
            )
            if (
                magic != _SERIALIZE_MAGIC
                or payload_version != _SERIALIZE_VERSION
                or aw != self.anchor_weight
                or k1 != self.k1
                or b != self.b
                or k3 != self.k3
            ):
                return None
            reader = BM25ColdReader.from_bytes(blob, offset=off)
            if not self._matches_sidecar_config(reader):
                return None
            self._generation = generation
            return reader
        except Exception:  # noqa: BLE001 — any bad/stale sidecar => fallback
            return None

    def _write_sidecar(self, index: BM25Index, generation: int) -> None:
        """Atomically persist `index` stamped with `generation`.

        Best-effort: any failure (read-only dir, disk full) is traced
        to stderr and swallowed — persistence is an optimisation, not
        a correctness requirement. `os.replace` of a same-directory
        temp file keeps concurrent readers safe: they see either the
        old blob or the new one, never a torn write.
        """
        path = sidecar_path_for(self.store, for_write=True)
        if path is None:
            return
        try:
            scope = self.store.local_scope_id.encode("utf-8")
            buf = io.BytesIO()
            buf.write(_SIDECAR_MAGIC)
            buf.write(struct.pack("=IQI", _SIDECAR_VERSION, generation, len(scope)))
            buf.write(scope)
            buf.write(index.serialize())
            fd, tmp_name = tempfile.mkstemp(
                prefix=path.name + ".", dir=str(path.parent),
            )
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(buf.getvalue())
                os.replace(tmp_name, str(path))
            except BaseException:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
        except Exception as exc:  # noqa: BLE001 — persistence is optional
            print(
                f"aelfrice bm25: sidecar write failed (non-fatal): {exc}",
                file=sys.stderr,
            )


@dataclass
class CollectionTermStats:
    """Incremental collection & per-doc stemmed TF index for T0 QL (#1933).

    Maintains ``cf``, ``total_tokens``, ``vocab_size``, ``doc_tfs``, and
    ``doc_log1p_len`` with O(|doc|) insert, retire, and update operations
    whose state matches a full store rebuild exactly.
    """

    cf: dict[str, int] = field(default_factory=dict)
    total_tokens: int = 0
    vocab_size: int = 0
    doc_tfs: dict[str, dict[str, int]] = field(default_factory=dict)
    doc_log1p_len: dict[str, float] = field(default_factory=dict)
    doc_raw_len: dict[str, int] = field(default_factory=dict)

    def add_doc_tokens(self, belief_id: str, stemmed_tokens: Sequence[str]) -> None:
        """Insert or replace `belief_id` using pre-stemmed tokens."""
        if belief_id in self.doc_tfs:
            self.retire_doc(belief_id)
        tf_map: dict[str, int] = {}
        for tok in stemmed_tokens:
            tf_map[tok] = tf_map.get(tok, 0) + 1
        log1p_len = 0.0
        for tok, count in tf_map.items():
            prev = self.cf.get(tok, 0)
            if prev == 0:
                self.vocab_size += 1
            self.cf[tok] = prev + count
            log1p_len += math.log1p(count)
        raw_len = len(stemmed_tokens)
        self.total_tokens += raw_len
        self.doc_tfs[belief_id] = tf_map
        self.doc_log1p_len[belief_id] = log1p_len
        self.doc_raw_len[belief_id] = raw_len

    def add_doc(self, belief_id: str, content: str) -> None:
        """Insert or replace `belief_id` from raw belief `content`."""
        self.add_doc_tokens(belief_id, tokenize_stemmed(content))

    def retire_doc(self, belief_id: str) -> bool:
        """Remove `belief_id` from collection counts in O(|unique doc terms|)."""
        tf_map = self.doc_tfs.pop(belief_id, None)
        if tf_map is None:
            return False
        self.doc_log1p_len.pop(belief_id, None)
        raw_len = self.doc_raw_len.pop(belief_id, 0)
        self.total_tokens -= raw_len
        for tok, count in tf_map.items():
            rem = self.cf.get(tok, 0) - count
            if rem <= 0:
                self.cf.pop(tok, None)
                self.vocab_size = max(0, self.vocab_size - 1)
            else:
                self.cf[tok] = rem
        return True

    def update_doc(self, belief_id: str, content: str) -> None:
        """Update `belief_id` content incrementally."""
        self.retire_doc(belief_id)
        self.add_doc(belief_id, content)

    @classmethod
    def build(
        cls,
        store: MemoryStore,
        *,
        anchor_weight: int = 0,
    ) -> CollectionTermStats:
        """Build fresh stats from all active beliefs in `store`."""
        stats = cls()
        belief_ids, contents, incoming = _collect_store_corpus(
            store, anchor_weight,
        )
        for bid in belief_ids:
            tokens = tokenize_stemmed(contents.get(bid, ""))
            if anchor_weight > 0:
                for anchor in incoming.get(bid, ()):
                    a_tokens = tokenize_stemmed(anchor)
                    for _ in range(anchor_weight):
                        tokens.extend(a_tokens)
            stats.add_doc_tokens(bid, tokens)
        return stats

    def score_candidates(
        self,
        query: str,
        candidate_ids: Sequence[str],
        *,
        mu: float = DEFAULT_DIRICHLET_MU,
        saturate_log1p: bool = True,
    ) -> dict[str, float]:
        """Score `candidate_ids` using Dirichlet-smoothed query likelihood."""
        if not query or not query.strip() or not candidate_ids:
            return {}
        q_tokens = tokenize_stemmed(query)
        if not q_tokens:
            return {}
        q_counts: dict[str, int] = {}
        for t in q_tokens:
            q_counts[t] = q_counts.get(t, 0) + 1
        out: dict[str, float] = {}
        for bid in candidate_ids:
            tf_map = self.doc_tfs.get(bid)
            if tf_map is None:
                continue
            eff_len = (
                self.doc_log1p_len[bid]
                if saturate_log1p
                else float(self.doc_raw_len[bid])
            )
            out[bid] = dirichlet_ql_score(
                q_counts,
                tf_map,
                eff_len,
                self.cf,
                self.total_tokens,
                self.vocab_size,
                mu=mu,
                saturate_log1p=saturate_log1p,
            )
        return out


__all__ = [
    "DEFAULT_ANCHOR_WEIGHT",
    "DEFAULT_K1",
    "DEFAULT_B",
    "DEFAULT_B_ANCHOR",
    "DEFAULT_K3",
    "DEFAULT_TOP_K",
    "BM25ColdReader",
    "BM25Index",
    "BM25IndexCache",
    "CollectionTermStats",
    "tokenize",
    # #1407 re-exports from `aelfrice.sidecar_outcome`. Listed so the
    # import above reads as a deliberate re-export rather than dead weight:
    # the writer is here, the definitions are in a leaf module the hook can
    # import without the numeric stack.
    "SIDECAR_FRESH",
    "SIDECAR_INCREMENTAL",
    "SIDECAR_FULL_REBUILD",
    "SIDECAR_OUTCOMES",
    "last_sidecar_outcome",
    "reset_sidecar_outcome",
]
