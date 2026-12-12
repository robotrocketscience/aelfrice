"""Structural auditor for `aelf health`.

Six mechanical checks. Three (from v1.1.0) fire `severity='fail'` when
the invariant is violated; `aelf health` exits 1 if any failure is
present so CI can gate on it. Three more added since — `corpus_volume`
(#116), `lock_budget` (#1016-D), `ingest_gap` (#1011) — fire
`severity='warn'` instead and do not affect exit status. Informational
metrics (credal gap, thread counts, feedback coverage, average
confidence) are reported alongside but do not affect exit status.

Checks:
  - orphan_threads     threads (graph relationships) whose src or dst
                       no longer exists in beliefs
  - fts_sync           beliefs_fts row count matches the ACTIVE belief count
  - locked_contradicts pairs of locked beliefs joined by a CONTRADICTS thread
  - corpus_volume      established project has too few beliefs (warn)
  - lock_budget        locked beliefs meet/exceed the retrieval budget (warn,
                       #1016-D) — locks subtract from the relevance budget
  - ingest_gap         turns.jsonl has turns newer than the last
                       conversation-derived belief (warn, #1011) — logged
                       but not ingested; needs caller-supplied newest turn ts

Threshold-tuned checks (isolated clusters, decay anomalies) are deferred
to v1.2.0+ — they require calibration data the v1.1.0 store doesn't yet
make available.

The internal schema and code keep "edges"; user-facing labels surface as
"threads" per the v1.1.0 cosmetic rename. `CHECK_ORPHAN_EDGES` is kept
as a deprecated alias for the constant (same value as
`CHECK_ORPHAN_THREADS`) for v1.0 importer compatibility; still present
as of v3.8.0, not yet removed.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from typing import Final

from aelfrice.models import ORIGIN_AGENT_INFERRED, ORIGIN_USER_TRANSCRIPT
from aelfrice.store import MemoryStore

SEVERITY_FAIL: Final[str] = "fail"
SEVERITY_INFO: Final[str] = "info"
SEVERITY_WARN: Final[str] = "warn"

CHECK_ORPHAN_THREADS: Final[str] = "orphan_threads"
# Deprecated alias for v1.0 importer compatibility. Drop in v1.2.0.
CHECK_ORPHAN_EDGES: Final[str] = CHECK_ORPHAN_THREADS
CHECK_FTS_SYNC: Final[str] = "fts_sync"
CHECK_LOCKED_CONTRADICTS: Final[str] = "locked_contradicts"
CHECK_CORPUS_VOLUME: Final[str] = "corpus_volume"
CHECK_LOCK_BUDGET: Final[str] = "lock_budget"
CHECK_INGEST_GAP: Final[str] = "ingest_gap"

# Belief origins that come from conversational ingestion (vs explicit
# commands or document chunks). The ingest-gap check (#1011) compares the
# newest of these against the newest turn in turns.jsonl.
CONVERSATION_ORIGINS: Final[tuple[str, ...]] = (
    ORIGIN_AGENT_INFERRED,
    ORIGIN_USER_TRANSCRIPT,
)

# Default minimum belief count below which the corpus_volume check warns.
# Override via AELFRICE_CORPUS_MIN env var (read in the CLI handler).
CORPUS_MIN_DEFAULT: Final[int] = 50

# Project must be at least this many days old before a low corpus is
# considered alarming -- a brand-new project legitimately has 0 beliefs.
CORPUS_MIN_PROJECT_AGE_DAYS: Final[int] = 7


@dataclass(frozen=True)
class AuditFinding:
    """One row of the audit report."""

    check: str
    severity: str
    count: int
    detail: str


@dataclass(frozen=True)
class AuditReport:
    """Result of `audit(store)`."""

    findings: list[AuditFinding]
    metrics: dict[str, float | int] = field(default_factory=dict)

    @property
    def failed(self) -> bool:
        """True iff any finding has severity `fail`."""
        return any(f.severity == SEVERITY_FAIL for f in self.findings)


def _check_orphan_edges(store: MemoryStore) -> AuditFinding:
    n = store.count_orphan_edges()
    if n == 0:
        return AuditFinding(
            check=CHECK_ORPHAN_THREADS,
            severity=SEVERITY_INFO,
            count=0,
            detail="all threads resolve to existing beliefs",
        )
    return AuditFinding(
        check=CHECK_ORPHAN_THREADS,
        severity=SEVERITY_FAIL,
        count=n,
        detail=f"{n} thread(s) reference deleted or missing beliefs",
    )


def _check_fts_sync(store: MemoryStore) -> AuditFinding:
    # The FTS5 mirror holds one row per ACTIVE belief; soft-deleted
    # (tombstoned) beliefs keep their `beliefs` row but have their FTS row
    # removed (#980/#1029), so compare against the active count, not the
    # total — otherwise every soft-delete reads as spurious drift.
    beliefs = store.count_active_beliefs()
    fts = store.count_fts_rows()
    if beliefs == fts:
        return AuditFinding(
            check=CHECK_FTS_SYNC,
            severity=SEVERITY_INFO,
            count=0,
            detail=f"FTS5 mirror in sync ({beliefs} rows)",
        )
    drift = abs(beliefs - fts)
    return AuditFinding(
        check=CHECK_FTS_SYNC,
        severity=SEVERITY_FAIL,
        count=drift,
        detail=f"beliefs={beliefs} vs beliefs_fts={fts} (drift {drift})",
    )


def _check_corpus_volume(
    store: MemoryStore,
    *,
    threshold: int,
    project_age_days: int | None,
) -> AuditFinding:
    """Warn when an established project has too few beliefs to be useful.

    Fires `severity='warn'` when belief count is below `threshold` AND
    the project has been active for at least `CORPUS_MIN_PROJECT_AGE_DAYS`
    days. Brand-new projects (project_age_days < threshold age, or
    unknown) are never warned — they legitimately start empty (issue
    #116).

    Severity is `warn` rather than `fail` because a low corpus is not
    a structural failure of the store; it is a usage signal. `aelf
    health` keeps exiting 0 in this case so CI is unaffected.
    """
    n = store.count_beliefs()
    if project_age_days is None or project_age_days < CORPUS_MIN_PROJECT_AGE_DAYS:
        return AuditFinding(
            check=CHECK_CORPUS_VOLUME,
            severity=SEVERITY_INFO,
            count=n,
            detail=(
                f"{n} belief(s); project age check skipped"
                if project_age_days is None
                else f"{n} belief(s); project ~{project_age_days}d old (under "
                     f"{CORPUS_MIN_PROJECT_AGE_DAYS}d threshold, no warning)"
            ),
        )
    if n >= threshold:
        return AuditFinding(
            check=CHECK_CORPUS_VOLUME,
            severity=SEVERITY_INFO,
            count=n,
            detail=(
                f"{n} belief(s) (>= {threshold}; project ~{project_age_days}d old)"
            ),
        )
    return AuditFinding(
        check=CHECK_CORPUS_VOLUME,
        severity=SEVERITY_WARN,
        count=n,
        detail=(
            f"{n} belief(s) — project is ~{project_age_days}d old but corpus "
            f"is below {threshold}. Run `aelf onboard <path>` to populate the "
            f"belief graph, or check if hooks are recording activity (`aelf "
            f"doctor`)."
        ),
    )


def _check_locked_contradicts(store: MemoryStore) -> AuditFinding:
    pairs = store.list_locked_contradicts_pairs()
    if not pairs:
        return AuditFinding(
            check=CHECK_LOCKED_CONTRADICTS,
            severity=SEVERITY_INFO,
            count=0,
            detail="no unresolved contradictions between locked beliefs",
        )
    sample = ", ".join(f"({a},{b})" for a, b in pairs[:3])
    if len(pairs) > 3:
        sample += f", … ({len(pairs) - 3} more)"
    return AuditFinding(
        check=CHECK_LOCKED_CONTRADICTS,
        severity=SEVERITY_FAIL,
        count=len(pairs),
        detail=f"{len(pairs)} locked CONTRADICTS thread(s): {sample} — run `aelf resolve`",
    )


def _check_lock_budget_pressure(store: MemoryStore) -> AuditFinding:
    """Warn when locked beliefs alone meet or exceed the retrieval budget.

    Locks are injected unconditionally and never trimmed (#379); their
    tokens subtract from the L2.5/L1 relevance budget. When the locked
    set alone reaches the default retrieval budget, query-relevant
    retrieval is served only by the reserved relevance floor (#1015/#1023)
    and the injection runs over the nominal budget — the #1016 lock-growth
    problem. This is the #1016-D budget-pressure warning.

    Advisory only (`severity='warn'`); `aelf health` keeps exiting 0 — a
    fat lock set is a usage signal, not a structural failure. The token
    figure is the same cheap char-based estimate retrieval uses, compared
    against retrieval's documented default budget (the analysis baseline);
    an operator who raises the budget sees an approximate threshold, which
    is fine for an advisory.
    """
    # Local import: keeps the auditor's module-level surface store-only and
    # defers retrieval's (heavier) import cost off the common audit path.
    from aelfrice.retrieval import (  # noqa: PLC0415
        DEFAULT_TOKEN_BUDGET,
        RELEVANCE_BUDGET_FLOOR_FRACTION,
        _belief_tokens,
    )

    locked = store.list_locked_beliefs()
    if not locked:
        return AuditFinding(
            check=CHECK_LOCK_BUDGET,
            severity=SEVERITY_INFO,
            count=0,
            detail="no locked beliefs",
        )
    total = sum(_belief_tokens(b) for b in locked)
    budget = DEFAULT_TOKEN_BUDGET
    floor_engages_at = int(budget * RELEVANCE_BUDGET_FLOOR_FRACTION)
    if total < budget:
        headroom = (
            f"; {total}/{budget} tok"
            + (
                f" — past the {floor_engages_at}-tok mark the relevance "
                f"floor (#1015) caps query results"
                if total >= floor_engages_at
                else ""
            )
        )
        return AuditFinding(
            check=CHECK_LOCK_BUDGET,
            severity=SEVERITY_INFO,
            count=total,
            detail=f"{len(locked)} locked belief(s){headroom}",
        )
    return AuditFinding(
        check=CHECK_LOCK_BUDGET,
        severity=SEVERITY_WARN,
        count=total,
        detail=(
            f"{len(locked)} locked belief(s) ≈{total} tok meet/exceed the "
            f"{budget}-tok retrieval budget — query-relevant retrieval is "
            f"served only by the reserved relevance floor (#1015) and the "
            f"injection runs over budget. Trim with `aelf review` / lock "
            f"hygiene, or see the frozen/reference lock tiers in #1016."
        ),
    )


def _parse_iso(value: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp, tolerating a trailing `Z`.

    Belief `created_at` and turn `ts` are written by different code paths
    (some `+00:00`, some `Z`), so string comparison is unsafe — parse both
    sides to aware datetimes. Returns None on any malformedness.
    """
    if not value:
        return None
    # Normalize only a *trailing* Z (UTC designator) — never an interior
    # character — before delegating to fromisoformat.
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        return datetime.fromisoformat(normalized)
    except ValueError:
        return None


def _check_ingest_gap(
    store: MemoryStore,
    *,
    latest_turn_ts: str | None = None,
) -> AuditFinding:
    """Warn when logged turns are newer than the last ingested belief.

    The #1011 logged-but-not-ingested signal: `turns.jsonl` captures every
    turn in real time, but conversational *ingestion* only folds them into
    beliefs on certain triggers — so a session can log turns that never
    become retrievable. This check compares the newest turn timestamp
    (supplied by the caller, which owns the filesystem read) against the
    newest conversation-derived belief (`CONVERSATION_ORIGINS`).

    Advisory only (`severity='warn'`, exit stays 0). When the caller does
    not supply `latest_turn_ts` (no `turns.jsonl`), the check is a no-op
    info — mirroring how `corpus_volume` skips without a project age.
    """
    if latest_turn_ts is None:
        return AuditFinding(
            check=CHECK_INGEST_GAP,
            severity=SEVERITY_INFO,
            count=0,
            detail="no transcript log to evaluate",
        )
    turn_dt = _parse_iso(latest_turn_ts)
    if turn_dt is None:
        return AuditFinding(
            check=CHECK_INGEST_GAP,
            severity=SEVERITY_INFO,
            count=0,
            detail="newest transcript turn has no parseable timestamp",
        )
    belief_ts = store.latest_belief_created_at(CONVERSATION_ORIGINS)
    belief_dt = _parse_iso(belief_ts)
    if belief_dt is not None and belief_dt >= turn_dt:
        return AuditFinding(
            check=CHECK_INGEST_GAP,
            severity=SEVERITY_INFO,
            count=0,
            detail="conversational capture up to date with the transcript",
        )
    gap_days = (turn_dt - belief_dt).days if belief_dt is not None else 0
    if belief_dt is None:
        detail = (
            "transcript has logged turns but no conversation-derived belief "
            "exists yet — nothing has been ingested. Run `aelf "
            "ingest-transcript`, or check the Stop/PreCompact ingest hooks."
        )
    else:
        detail = (
            f"newest logged turn is ~{gap_days}d newer than the last "
            f"conversation-derived belief — turns logged but not ingested "
            f"(#1011). Run `aelf ingest-transcript --since`, or check the "
            f"Stop/PreCompact ingest hooks."
        )
    return AuditFinding(
        check=CHECK_INGEST_GAP,
        severity=SEVERITY_WARN,
        count=gap_days,
        detail=detail,
    )


def _gather_metrics(store: MemoryStore) -> dict[str, float | int]:
    """Informational metrics displayed alongside the audit. Read-only."""
    n_beliefs = store.count_beliefs()
    n_edges = store.count_edges()
    n_locked = store.count_locked()
    try:
        n_feedback = store.count_feedback_events()
    except sqlite3.OperationalError as exc:
        if "feedback_history" not in str(exc).lower():
            raise
        n_feedback = 0
    edges_by_type = store.count_edges_by_type()
    pairs = store.alpha_beta_pairs()
    if pairs:
        avg_confidence = sum(a / (a + b) for a, b in pairs if a + b > 0) / len(pairs)
        # credal gap (#1894): beliefs that have never received feedback — i.e.
        # rows with no `feedback_history` row (with an exact-prior fallback
        # against `get_source_adjusted_prior` when `feedback_history` is absent).
        # Prior mass varies by type and source (e.g. requirement (9.0, 0.5) = 9.5,
        # correction (9.0, 0.5) = 9.5, preference (7.0, 1.0) = 8.0, user factual
        # (3.0, 1.0) = 4.0, deflated agent factual (0.6, 1.0) = 1.6), so no
        # fixed mass threshold separates untested beliefs from tested ones.
        credal_gap = store.count_credal_gap()
    else:
        avg_confidence = 0.0
        credal_gap = 0
    metrics: dict[str, float | int] = {
        "beliefs": n_beliefs,
        # v1.1.0 user-facing rename: graph relationships surface as
        # "threads" in CLI output. Internal schema keeps `edges`.
        "threads": n_edges,
        "locked": n_locked,
        "feedback_events": n_feedback,
        "avg_confidence": round(avg_confidence, 3),
        "credal_gap": credal_gap,
    }
    for edge_type, count in sorted(edges_by_type.items()):
        metrics[f"threads_{edge_type.lower()}"] = count
    return metrics


def audit(
    store: MemoryStore,
    *,
    corpus_min: int = CORPUS_MIN_DEFAULT,
    project_age_days: int | None = None,
    latest_turn_ts: str | None = None,
) -> AuditReport:
    """Run the v1.1.0+ mechanical-auditor checks against `store`.

    Pure read-only operation. Returns a structured report; the caller
    decides how to render it and what exit code to emit. The
    corpus-volume check (added in #116) needs `project_age_days`
    supplied by the caller; the ingest-gap check (#1011) needs
    `latest_turn_ts` (the newest `turns.jsonl` timestamp) — auditor.py
    stays pure-store and never reads the filesystem or shells out to git.
    """
    findings = [
        _check_orphan_edges(store),
        _check_fts_sync(store),
        _check_locked_contradicts(store),
        _check_corpus_volume(
            store,
            threshold=corpus_min,
            project_age_days=project_age_days,
        ),
        _check_lock_budget_pressure(store),
        _check_ingest_gap(store, latest_turn_ts=latest_turn_ts),
    ]
    return AuditReport(findings=findings, metrics=_gather_metrics(store))
