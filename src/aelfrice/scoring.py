"""Scoring primitives: Beta-Bernoulli posterior, read-time decay, and relevance.

Read-time posterior decay (#1942)
---------------------------------

`decayed_posterior(alpha, beta, age_days, half_life_days)` ages an unlocked
belief's `(alpha, beta)` exponentially toward the Jeffreys `(0.5, 0.5)` prior
at read time during L1 retrieval ranking. Stored `(alpha, beta)` values in
SQLite are never mutated by decay, and locked beliefs (`lock_level != LOCK_NONE`)
are exempt. The old unwired stored-mutation surface (`decay`, `type_half_life`,
`TYPE_HALF_LIFE_SECONDS`) remains removed (#1369). Two other mechanisms keep
the word *decay* and remain separate: `retrieval._apply_temporal_decay`
discounts a ranking score by age behind opt-in `temporal_sort`, and
`meta_beliefs.decay_toward_default` ages a meta-belief toward its static
default.

v1.3.0 partial Bayesian-weighted ranking
-----------------------------------------

`partial_bayesian_score(bm25_raw, alpha, beta, posterior_weight)`
combines an FTS5 BM25 score (SQLite signs it non-positive: smaller
= better) with the existing Beta-Bernoulli posterior mean log-
additively, per `docs/design/bayesian_ranking.md` § Algorithm:

    score = log(max(-bm25_raw, EPS))
          + posterior_weight * log(posterior_mean(alpha, beta))

The first term flips SQLite's BM25 sign so `log()` is defined
(SQLite returns `0` for non-matches; an `EPS` floor keeps that
case finite without crashing). At `posterior_weight = 0.0` the
second term is zero and ranking collapses to `log(-bm25_raw)`,
which is monotone with `-bm25_raw` ascending — i.e., byte-
identical to the v1.0.x `ORDER BY bm25(beliefs_fts)` ordering. The
Jeffreys prior (0.5, 0.5) is preserved at the ranking layer; do
not introduce a Laplace `(α+1) / (α+β+2)` form here. See the spec
for the rejected-alternative analysis.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Final

from aelfrice.models import Belief

# #1933 T0 Dirichlet-smoothed Query-Likelihood reranking defaults.
# Pinned by the R3 mu x TF-saturation sweep & two-family blind grading
# (mu=25.0, log1p saturated TF over BM25 top-200 candidates).
DEFAULT_DIRICHLET_MU: Final[float] = 25.0
DEFAULT_DIRICHLET_QL_CANDIDATES: Final[int] = 200
DIRICHLET_MU_FLOOR: Final[float] = 1e-6

# Numerical floor for the BM25-side log term. SQLite FTS5 returns
# `0.0` for non-matches and very small magnitudes (~1e-6) for
# weak matches; the floor protects against `log(0)` while sitting
# well below any matched-document score on practical corpora.
PARTIAL_BAYESIAN_BM25_FLOOR: Final[float] = 1e-12

# v1.3.0 default weight on the posterior_mean log term. Picked
# from #151's synthetic-graph calibration (NDCG@10 ≈ 0.95 at
# λ=0.5; collapses to 0.91 at λ=1.0; minimal effect at λ=0.0).
DEFAULT_POSTERIOR_WEIGHT: Final[float] = 0.5

# #1942 read-time Jeffreys-targeted exponential posterior decay.
# Opt-in by default (0.0 disables) until a dedicated retrieval-quality gate
# clears a default flip; 30.0 days is the opt-in half-life from the #1942
# R7 sweep (stored SQLite (alpha, beta) is never mutated and locked beliefs
# are exempt).
JEFFREYS_PRIOR_ALPHA: Final[float] = 0.5
JEFFREYS_PRIOR_BETA: Final[float] = 0.5
DEFAULT_POSTERIOR_DECAY_HALF_LIFE_DAYS: Final[float] = 0.0
RECOMMENDED_POSTERIOR_DECAY_HALF_LIFE_DAYS: Final[float] = 30.0

# #796 γ rerank — minimum temperature accepted by
# `gamma_posterior_score`. T must be strictly positive (division);
# values below this floor clamp upward so a misconfigured meta-belief
# or env override never raises at retrieval time.
GAMMA_TEMPERATURE_FLOOR: Final[float] = 1e-6

# #800 / #817 ζ rerank — pinned defaults from the R&D campaign
# verdict at `experiments/zeta-posterior/` (lab-side, R0–R4,
# commits `2baac93` through `82ec453`). At
# (α=1.0, β=0.25, scale=14.5) ζ dominates γ on rank_biased_overlap
# for similar rank_changed_fraction (R2 head-to-head). Tunability
# via kwargs preserved for tests; env/TOML knobs for α / β / scale
# are deferred per #817 § "Out of scope".
ZETA_ALPHA_DEFAULT: Final[float] = 1.0
ZETA_BETA_DEFAULT: Final[float] = 0.25
ZETA_SCALE_DEFAULT: Final[float] = 14.5

# Floor on the `posterior_mean` argument to `zeta_posterior_score`.
# A corrupted store row reading `posterior_mean = 0.0` would otherwise
# raise `ValueError: math domain error` at the inner `log()` call;
# the floor clamps such inputs upward to `PARTIAL_BAYESIAN_BM25_FLOOR`
# so retrieval never crashes on degenerate posteriors.
ZETA_POSTERIOR_FLOOR: Final[float] = PARTIAL_BAYESIAN_BM25_FLOOR


def posterior_mean(alpha: float, beta: float) -> float:
    """Beta-Bernoulli posterior mean: alpha / (alpha + beta).

    With the Jeffreys prior (0.5, 0.5), an unobserved belief reads 0.5.
    """
    total = alpha + beta
    if total <= 0.0:
        # Degenerate: fall back to prior. Should not occur in practice
        # since alpha,beta start at 0.5,0.5 and only grow.
        return 0.5
    return alpha / total


def decayed_posterior(
    alpha: float,
    beta: float,
    age_days: float,
    half_life_days: float,
    *,
    prior_alpha: float = JEFFREYS_PRIOR_ALPHA,
    prior_beta: float = JEFFREYS_PRIOR_BETA,
) -> tuple[float, float]:
    """Read-time exponential decay of ``(alpha, beta)`` toward Jeffreys ``(0.5, 0.5)``.

    Returns ``(alpha, beta)`` unchanged when ``half_life_days <= 0`` (disabled),
    ``age_days <= 0`` (fresh or clock-skewed), or either input is non-finite.
    """
    if (
        half_life_days <= 0.0
        or age_days <= 0.0
        or not math.isfinite(half_life_days)
        or not math.isfinite(age_days)
    ):
        return (alpha, beta)
    factor = 0.5 ** (age_days / half_life_days)
    return (
        prior_alpha + (alpha - prior_alpha) * factor,
        prior_beta + (beta - prior_beta) * factor,
    )


def relevance(belief: Belief, query_overlap_score: float) -> float:
    """Basic relevance: confidence * query overlap.

    query_overlap_score is supplied by retrieval. Document-class multipliers
    and other layered weights are deferred to a later release.
    """
    return posterior_mean(belief.alpha, belief.beta) * query_overlap_score


def _digamma(x: float) -> float:
    """Digamma function ψ(x) via asymptotic series with recurrence shift.

    Recurrence ψ(x) = ψ(x+1) − 1/x shifts x ≥ 6, then applies:
        ψ(x) ≈ ln(x) − 1/(2x) − 1/(12x²) + 1/(120x⁴) − 1/(252x⁶)
    Accuracy ~1e-10 for x ≥ 6 (adequate for entropy scoring).
    """
    # Shift via recurrence until x >= 6
    result = 0.0
    while x < 6.0:
        result -= 1.0 / x
        x += 1.0
    # Asymptotic series
    inv_x = 1.0 / x
    inv_x2 = inv_x * inv_x
    result += (
        math.log(x)
        - 0.5 * inv_x
        - inv_x2 / 12.0
        + inv_x2 * inv_x2 / 120.0
        - inv_x2 * inv_x2 * inv_x2 / 252.0
    )
    return result


def uncertainty_score(alpha: float, beta: float) -> float:
    """Beta differential entropy H(α, β) as an uncertainty scalar.

    H(α, β) = ln B(α, β) − (α−1)·ψ(α) − (β−1)·ψ(β) + (α+β−2)·ψ(α+β)
    where ln B(α, β) = lgamma(α) + lgamma(β) − lgamma(α+β) and ψ is digamma.
    """
    ln_beta = math.lgamma(alpha) + math.lgamma(beta) - math.lgamma(alpha + beta)
    return (
        ln_beta
        - (alpha - 1.0) * _digamma(alpha)
        - (beta - 1.0) * _digamma(beta)
        + (alpha + beta - 2.0) * _digamma(alpha + beta)
    )


def partial_bayesian_score(
    bm25_raw: float,
    alpha: float,
    beta: float,
    posterior_weight: float = DEFAULT_POSTERIOR_WEIGHT,
) -> float:
    """v1.3 partial Bayesian-weighted retrieval score.

    `score = log(max(-bm25_raw, EPS)) + posterior_weight * log(posterior_mean)`

    `bm25_raw` is FTS5's signed score (non-positive: SQLite returns
    smaller-magnitude-negative for stronger matches). We negate to
    get a positive relevance magnitude before taking `log`. `EPS`
    (`PARTIAL_BAYESIAN_BM25_FLOOR`) prevents `log(0)` for non-
    matches without contaminating any real-match ordering.

    `posterior_weight = 0.0` collapses the second term to zero and
    makes the score a monotone function of `-bm25_raw` — byte-
    identical to v1.0.x `ORDER BY bm25(beliefs_fts)`.

    `posterior_mean` reuses the existing module-level helper, which
    returns `α / (α + β)` (Jeffreys prior, reads 0.5 for unobserved
    beliefs). Do not switch to Laplace at this layer — the prior
    must agree with `aelf stats`.

    Higher score = more relevant (matches the convention used by
    sort-descending callers).
    """
    relevance_pos = max(-bm25_raw, PARTIAL_BAYESIAN_BM25_FLOOR)
    log_bm25 = math.log(relevance_pos)
    if posterior_weight == 0.0:
        return log_bm25
    p = posterior_mean(alpha, beta)
    # `posterior_mean` returns 0.5 in the degenerate (alpha+beta<=0)
    # case, so `p > 0` is guaranteed; floor defensively for the
    # pathological `alpha = 0` operator-fed case to avoid `log(0)`.
    p_safe = p if p > 0.0 else PARTIAL_BAYESIAN_BM25_FLOOR
    return log_bm25 + posterior_weight * math.log(p_safe)


def gamma_posterior_score(
    bm25_raw: float,
    alpha: float,
    beta: float,
    temperature: float,
) -> float:
    """#796 γ rerank — Boltzmann temperature on the posterior log term.

    `score = log(max(-bm25_raw, EPS)) + (1 / T) * log(posterior_mean)`

    At `T = 1.0` this collapses to `partial_bayesian_score` with
    `posterior_weight = 1.0` (byte-identical). Lower `T` sharpens the
    posterior contribution (high-posterior beliefs pull harder);
    higher `T` flattens it toward BM25-only ranking.

    Temperatures at or below `GAMMA_TEMPERATURE_FLOOR` clamp upward —
    a misconfigured meta-belief value never raises at retrieval time.
    Negative temperatures are likewise clamped: the Boltzmann reading
    is undefined for `T <= 0` and the safest fall-back is the floor.

    γ was to be the precursor to #758's adaptive temperature, learned
    from the relevance signal. #1655 removed that signal, so callers pin
    `T = 1.0` and the bench panel measures the γ vs log-additive surface
    (#796 R&D campaign verdict).
    """
    t_safe = temperature if temperature > GAMMA_TEMPERATURE_FLOOR else (
        GAMMA_TEMPERATURE_FLOOR
    )
    return partial_bayesian_score(
        bm25_raw, alpha, beta, posterior_weight=(1.0 / t_safe),
    )


def zeta_posterior_score(
    bm25_raw: float,
    alpha: float,
    beta: float,
    scale: float,
    posterior_mean: float,
) -> float:
    """#817 / #800 ζ rerank — bounded sigmoid posterior contribution.

    `score = log(max(-bm25_raw, EPS))
           + alpha * (sigmoid(beta * (log(p) - log(0.5))) - 0.5) * scale`

    Where `p = posterior_mean` (already computed by the caller, typically
    via `posterior_mean(α_beta, β_beta)`). `alpha`, `beta`, `scale` are
    the ζ shape parameters — not the Beta-Bernoulli `(α, β)` pair.

    Bounded contribution: the posterior term lies in
    `[-α·scale/2, +α·scale/2]`. No belief gets unboundedly leveraged
    by extreme posteriors — the structural difference from γ, where
    `(1/T)·log(p)` is unbounded as T → 0.

    Posterior-neutral point: at `p = 0.5`, `log(p) − log(0.5) = 0`, the
    sigmoid is 0.5, the bracket is 0, and the entire posterior term
    collapses. A store of all-uniform posteriors is rank-equivalent to
    log-BM25 alone — the same edge-case property `partial_bayesian_score`
    has at `posterior_weight = 0.0`.

    Floor clamp: `posterior_mean <= ZETA_POSTERIOR_FLOOR` clamps upward
    so a corrupted store row never raises `math domain error` at
    retrieval time.

    ζ is **not** byte-identical to `partial_bayesian_score` or
    `gamma_posterior_score` at any (α, β, scale) — the additive term
    is bounded around `log(0.5)`, not a free log of the posterior. ζ
    is the new long-term shape, not a continuous extension of γ. See
    `docs/feature-zeta-posterior-rerank.md` § "Contract" for the
    full derivation.
    """
    relevance_pos = max(-bm25_raw, PARTIAL_BAYESIAN_BM25_FLOOR)
    log_bm25 = math.log(relevance_pos)
    p_safe = posterior_mean if posterior_mean > ZETA_POSTERIOR_FLOOR else (
        ZETA_POSTERIOR_FLOOR
    )
    # `sigmoid(x) = 1 / (1 + exp(-x))`. Centred so p=0.5 → contribution=0.
    x = beta * (math.log(p_safe) - math.log(0.5))
    sigmoid = 1.0 / (1.0 + math.exp(-x))
    return log_bm25 + alpha * (sigmoid - 0.5) * scale


def dirichlet_ql_term_score(
    tf_doc: float,
    doc_eff_len: float,
    cf_term: int,
    total_tokens: int,
    vocab_size: int,
    mu: float = DEFAULT_DIRICHLET_MU,
    *,
    saturate_log1p: bool = True,
) -> float:
    """Single-term Dirichlet-smoothed query log-likelihood (#1933 T0).

    Computes ``log((tf_eff + mu * p(w|C)) / (doc_eff_len + mu))`` where
    ``tf_eff = log1p(tf_doc)`` when ``saturate_log1p`` is True and
    ``p(w|C) = (cf_term + 1.0) / (total_tokens + vocab_size)``.
    """
    mu_safe = mu if mu > DIRICHLET_MU_FLOOR else DIRICHLET_MU_FLOOR
    tf_eff = (
        math.log1p(tf_doc)
        if saturate_log1p and tf_doc > 0.0
        else max(0.0, tf_doc)
    )
    denom_c = total_tokens + vocab_size
    p_c = (cf_term + 1.0) / denom_c if denom_c > 0 else 1.0
    prob = (tf_eff + mu_safe * p_c) / (max(0.0, doc_eff_len) + mu_safe)
    return math.log(max(prob, PARTIAL_BAYESIAN_BM25_FLOOR))


def dirichlet_ql_score(
    query_tfs: Mapping[str, int],
    doc_tfs: Mapping[str, int],
    doc_eff_len: float,
    cf: Mapping[str, int],
    total_tokens: int,
    vocab_size: int,
    *,
    mu: float = DEFAULT_DIRICHLET_MU,
    saturate_log1p: bool = True,
) -> float:
    """Multinomial Dirichlet-smoothed query log-likelihood (#1933 T0)."""
    if not query_tfs:
        return 0.0
    total = 0.0
    for term, qf in query_tfs.items():
        if qf <= 0:
            continue
        total += qf * dirichlet_ql_term_score(
            float(doc_tfs.get(term, 0)),
            doc_eff_len,
            cf.get(term, 0),
            total_tokens,
            vocab_size,
            mu=mu,
            saturate_log1p=saturate_log1p,
        )
    return total


def dirichlet_ql_bayesian_score(
    ql_log_score: float,
    alpha: float,
    beta: float,
    posterior_weight: float = DEFAULT_POSTERIOR_WEIGHT,
) -> float:
    """Combine Dirichlet QL log-probability with Beta-Bernoulli posterior."""
    if posterior_weight == 0.0:
        return ql_log_score
    p = posterior_mean(alpha, beta)
    p_safe = p if p > 0.0 else PARTIAL_BAYESIAN_BM25_FLOOR
    return ql_log_score + posterior_weight * math.log(p_safe)
