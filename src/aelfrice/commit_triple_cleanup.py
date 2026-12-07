"""Delete commit-triple edges and unprotected triple-only stub beliefs (#2051).

Before PR #2014, ``aelf-commit-ingest`` extracted triples from commit
messages and stored noun-phrase stub beliefs plus edges of up to nine
relation types (including the removed ``IMPLEMENTS`` and ``TESTS`` types).

This pass removes:
  - every stored edge written by commit-triple ingest (all nine types), and
  - every stub belief that only commit-triple ingest created.

A stub belief that is user-locked (``lock_level == 'user'``) or backed by
another source (transcript/filesystem/memory corroboration, non-git
``ingest_log`` entry, user origin, review confirmation, or explicit user
feedback) is kept and loses only its commit-triple edges.

Every count is printed before any write occurs, and every deleted row
(beliefs, FTS entries, edges, version vectors, corroborations, feedback,
entities, documents, categories, touches, support evidence, and purged
``ingest_log`` text) is copied to an undo snapshot for byte-for-byte
restoration until an explicit purge.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import IO, TYPE_CHECKING, Final

from aelfrice.derivation import triple_belief_id, triple_content_hash
from aelfrice.models import (
    CORROBORATION_SOURCE_COMMIT_INGEST,
    EDGE_CITES,
    EDGE_CONTRADICTS,
    EDGE_DERIVED_FROM,
    EDGE_RELATES_TO,
    EDGE_SUPERSEDES,
    EDGE_SUPPORTS,
    EDGE_TEMPORAL_NEXT,
    INGEST_SOURCE_GIT,
    INGEST_SOURCE_LEGACY_UNKNOWN,
    LOCK_USER,
    ORIGIN_AGENT_INFERRED,
    ORIGIN_UNKNOWN,
)
from aelfrice.scheduled_prompts import (
    AUTOMATIC_FEEDBACK_SOURCE_PREFIXES,
    AUTOMATIC_FEEDBACK_SOURCES,
)
from aelfrice.triple_extractor import extract_triples

if TYPE_CHECKING:
    from aelfrice.store import MemoryStore

# All nine edge types commit-triple ingest could emit.
TRIPLE_EDGE_TYPES: Final[frozenset[str]] = frozenset({
    EDGE_SUPPORTS,
    EDGE_CITES,
    EDGE_CONTRADICTS,
    EDGE_SUPERSEDES,
    EDGE_RELATES_TO,
    EDGE_DERIVED_FROM,
    "IMPLEMENTS",
    EDGE_TEMPORAL_NEXT,
    "TESTS",
})

# Removed schema types that only commit-triple ingest wrote unmarked.
REMOVED_TRIPLE_EDGE_TYPES: Final[frozenset[str]] = frozenset({
    "IMPLEMENTS",
    "TESTS",
})

_NON_EVIDENCE_FEEDBACK_SOURCES: Final[frozenset[str]] = (
    AUTOMATIC_FEEDBACK_SOURCES
    | frozenset({
        "user_deleted",
        "user_deleted_force",
        "user_retired",
        "user_retired_force",
        "user_restored",
    })
)


@dataclass
class CommitTripleCleanupReport:
    """Summary of one ``clean_commit_triples`` run."""

    dry_run: bool
    edges_to_delete: int = 0
    edges_by_type: dict[str, int] = field(default_factory=dict[str, int])
    stubs_to_delete: int = 0
    stub_ids: list[str] = field(default_factory=list[str])
    kept_locked: list[str] = field(default_factory=list[str])
    kept_corroborated: list[str] = field(default_factory=list[str])
    deleted_edges: int = 0
    deleted_stubs: int = 0


@dataclass
class CommitTripleRestoreReport:
    """Summary of one ``restore_commit_triples`` run."""

    dry_run: bool
    undo_edges: int = 0
    undo_beliefs: int = 0
    restored_edges: int = 0
    restored_beliefs: int = 0


@dataclass
class CommitTriplePurgeReport:
    """Summary of one ``purge_commit_triples`` run."""

    dry_run: bool
    undo_edges: int = 0
    undo_beliefs: int = 0
    purged_edges: int = 0
    purged_beliefs: int = 0


def _write_out(out: IO[str] | None, text: str) -> None:
    if out is None:
        return
    out.write(text + "\n")
    if hasattr(out, "flush"):
        out.flush()


def plan_commit_triple_cleanup(
    store: "MemoryStore",
) -> tuple[list[tuple[str, str, str]], list[str], CommitTripleCleanupReport]:
    """Identify commit-triple edges and unprotected stub beliefs."""
    beliefs = store.list_all_beliefs_including_retired()
    log_sources = store.list_ingest_log_belief_sources()
    corroborated_outside = store.list_beliefs_corroborated_outside(
        CORROBORATION_SOURCE_COMMIT_INGEST,
    )
    commit_corr_ids = store.list_beliefs_corroborated_by(
        CORROBORATION_SOURCE_COMMIT_INGEST,
    )
    commit_session_ids = store.list_commit_ingest_session_ids()
    user_affirmed = store.list_beliefs_with_positive_feedback(
        exclude_sources=_NON_EVIDENCE_FEEDBACK_SOURCES,
        exclude_prefixes=AUTOMATIC_FEEDBACK_SOURCE_PREFIXES,
    )

    triple_touched_ids: set[str] = set()
    triple_shaped_ids: set[str] = set()
    stubs_to_delete: list[str] = []
    kept_locked: list[str] = []
    kept_corroborated: list[str] = []

    for b in beliefs:
        is_triple_shape = (
            b.id == triple_belief_id(b.content)
            and b.content_hash == triple_content_hash(b.content)
        )
        b_log_kinds = log_sources.get(b.id, set())
        has_git_log = INGEST_SOURCE_GIT in b_log_kinds
        has_commit_corr = b.id in commit_corr_ids
        has_commit_session = (
            b.session_id is not None and b.session_id in commit_session_ids
        )
        if not (
            is_triple_shape
            or has_git_log
            or has_commit_corr
            or has_commit_session
        ):
            continue

        triple_touched_ids.add(b.id)
        if is_triple_shape:
            triple_shaped_ids.add(b.id)

        if b.lock_level == LOCK_USER:
            kept_locked.append(b.id)
            continue

        has_other_log = bool(
            b_log_kinds - {INGEST_SOURCE_GIT, INGEST_SOURCE_LEGACY_UNKNOWN}
        )
        has_other_corr = b.id in corroborated_outside
        has_other_origin = b.origin not in (
            ORIGIN_AGENT_INFERRED,
            ORIGIN_UNKNOWN,
        )
        has_user_affirm = (
            b.id in user_affirmed or b.last_confirmed_at is not None
        )
        if (
            has_other_log
            or has_other_corr
            or has_other_origin
            or has_user_affirm
        ):
            kept_corroborated.append(b.id)
            continue

        stubs_to_delete.append(b.id)

    deleted_stub_set = set(stubs_to_delete)
    edge_keys: list[tuple[str, str, str]] = []
    type_counts: Counter[str] = Counter()

    for e in store.list_all_edges_including_onboard():
        delete_edge = False
        if e.src in deleted_stub_set or e.dst in deleted_stub_set:
            delete_edge = True
        elif e.writer is None and e.type in TRIPLE_EDGE_TYPES:
            if e.type in REMOVED_TRIPLE_EDGE_TYPES:
                delete_edge = True
            elif (
                e.weight == 1.0
                and bool(e.anchor_text)
                and e.src in triple_touched_ids
                and e.dst in triple_touched_ids
            ):
                if e.type == EDGE_DERIVED_FROM:
                    if any(
                        t.relation == EDGE_DERIVED_FROM
                        for t in extract_triples(e.anchor_text or "")
                    ):
                        delete_edge = True
                else:
                    delete_edge = True

        if delete_edge:
            edge_keys.append((e.src, e.dst, e.type))
            type_counts[e.type] += 1

    report = CommitTripleCleanupReport(
        dry_run=True,
        edges_to_delete=len(edge_keys),
        edges_by_type=dict(sorted(type_counts.items())),
        stubs_to_delete=len(stubs_to_delete),
        stub_ids=sorted(stubs_to_delete),
        kept_locked=sorted(kept_locked),
        kept_corroborated=sorted(kept_corroborated),
    )
    return edge_keys, sorted(stubs_to_delete), report


def format_commit_triple_cleanup_counts(
    report: CommitTripleCleanupReport,
) -> str:
    """Format the pre-write count summary (without action footer)."""
    lines = [
        f"commit-triple edges to delete: {report.edges_to_delete}",
    ]
    for etype, count in report.edges_by_type.items():
        lines.append(f"  {etype}: {count}")
    lines.extend([
        f"commit-triple stub beliefs to delete: {report.stubs_to_delete}",
        f"locked stub beliefs kept: {len(report.kept_locked)}",
        f"corroborated stub beliefs kept: {len(report.kept_corroborated)}",
    ])
    return "\n".join(lines)


def clean_commit_triples(
    store: "MemoryStore",
    *,
    dry_run: bool = True,
    out: IO[str] | None = None,
) -> CommitTripleCleanupReport:
    """Count and (with ``dry_run=False``) delete commit-triple rows.

    Prints each count to ``out`` before writing. Every deleted row is
    copied to the undo snapshot for byte-for-byte restoration until
    explicit purge.
    """
    if dry_run:
        edge_keys, stub_ids, report = plan_commit_triple_cleanup(store)
        report.dry_run = True
        _write_out(out, format_commit_triple_cleanup_counts(report))
        return report

    with store.transaction(immediate=True):
        edge_keys, stub_ids, report = plan_commit_triple_cleanup(store)
        report.dry_run = False
        _write_out(out, format_commit_triple_cleanup_counts(report))
        if edge_keys or stub_ids:
            deleted_edges, deleted_stubs = store.backup_and_delete_commit_triple_rows(
                edge_keys, stub_ids,
            )
            report.deleted_edges = deleted_edges
            report.deleted_stubs = deleted_stubs
    return report


def restore_commit_triples(
    store: "MemoryStore",
    *,
    dry_run: bool = True,
    out: IO[str] | None = None,
) -> CommitTripleRestoreReport:
    """Report and (with ``dry_run=False``) undo commit-triple cleanup."""
    undo_edges, undo_beliefs = store.commit_triple_undo_counts()
    report = CommitTripleRestoreReport(
        dry_run=dry_run,
        undo_edges=undo_edges,
        undo_beliefs=undo_beliefs,
    )
    _write_out(
        out,
        f"undo snapshot edges: {undo_edges}\n"
        f"undo snapshot stub beliefs: {undo_beliefs}",
    )
    if dry_run:
        return report
    if undo_edges or undo_beliefs:
        restored_edges, restored_beliefs = store.restore_commit_triple_cleanup()
        report.restored_edges = restored_edges
        report.restored_beliefs = restored_beliefs
    return report


def purge_commit_triples(
    store: "MemoryStore",
    *,
    dry_run: bool = True,
    out: IO[str] | None = None,
) -> CommitTriplePurgeReport:
    """Report and (with ``dry_run=False``) permanently drop the undo snapshot."""
    undo_edges, undo_beliefs = store.commit_triple_undo_counts()
    report = CommitTriplePurgeReport(
        dry_run=dry_run,
        undo_edges=undo_edges,
        undo_beliefs=undo_beliefs,
    )
    _write_out(
        out,
        f"undo snapshot edges to purge: {undo_edges}\n"
        f"undo snapshot stub beliefs to purge: {undo_beliefs}",
    )
    if dry_run:
        return report
    if undo_edges or undo_beliefs:
        purged_edges, purged_beliefs = store.purge_commit_triple_undo()
        report.purged_edges = purged_edges
        report.purged_beliefs = purged_beliefs
    return report
