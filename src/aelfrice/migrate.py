"""One-shot migration from the v1.0 global DB to the v1.1.0 per-project store.

v1.0 ships a single global DB at ~/.aelfrice/memory.db. v1.1.0 (#88)
introduces per-project resolution that defaults to .git/aelfrice/
memory.db inside git repos. Existing users have all of their
accumulated beliefs in the legacy global store; they need a way to
copy the project-relevant subset into each project's new in-repo
store without losing the global DB itself.

`aelf migrate`:
- reads the legacy DB read-only (path defaults to ~/.aelfrice/memory.db)
- writes into the active project's resolved DB path
- by default applies a path-mention filter (beliefs whose content
  references the absolute project root)
- dry-run by default; --apply commits writes
- --all opts into copying every belief regardless of project relevance
- never deletes from the source DB

In-place migration (#593) reuses the same `migrate()` core: rename
the legacy per-project DB to a `.pre-v1x.bak` sibling, then run
`migrate(legacy=bak, target=original, copy_all=True, apply=True)`.
Used by `aelf doctor` to silently bring pre-v1.x per-project DBs
forward to the modern schema. Backup-first means the operation is
recoverable even if the migration crashes mid-write.

Out of scope for v1.1.0: feedback_history copy (audit-log fidelity
across stores), in-place delete from legacy, --pattern filter,
interactive selection. All v1.2.0+.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import sqlite3
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Final, cast

from aelfrice.config_discovery import safe_home
from aelfrice.db_paths import (
    check_database_header,
    db_path,
    repo_identity_from_db_path,
    store_file_size,
    user_db_path,
)
from aelfrice.models import (
    BELIEF_SCOPE_PROJECT,
    BELIEF_SCOPE_USER,
    CORROBORATION_SOURCE_CONSOLIDATION_MIGRATION,
    CORROBORATION_SOURCE_TYPES,
    CORROBORATION_SPEAKER_USER,
    CORROBORATION_SPEAKERS,
    DEFAULT_LOCK_TIER,
    EDGE_POTENTIALLY_STALE,
    INGEST_SOURCE_LEGACY_UNKNOWN,
    LOCK_TIERS,
    LOCK_USER,
    ORIGIN_UNKNOWN,
    ORIGIN_USER_STATED,
    RETENTION_CLASSES,
    RETENTION_UNKNOWN,
    Belief,
    Edge,
)
from aelfrice.store import MemoryStore, read_only_uri
from aelfrice.ulid import ulid

LEGACY_DB_NAME: Final[str] = "memory.db"
LEGACY_DB_DIR_RELATIVE_TO_HOME: Final[str] = ".aelfrice"


def default_legacy_db_path() -> Path:
    """Where the v1.0 global DB lives by default."""
    return safe_home() / LEGACY_DB_DIR_RELATIVE_TO_HOME / LEGACY_DB_NAME


@dataclass(frozen=True)
class MigrateCounts:
    legacy_beliefs: int
    legacy_edges: int
    matched_beliefs: int
    inserted_beliefs: int
    skipped_existing_beliefs: int
    inserted_edges: int
    skipped_orphan_edges: int
    # #1911: corroboration rows of the inserted beliefs. An applied run
    # counts the rows that landed in the target, a dry run the rows it
    # would copy. A row whose source type or speaker this version does not
    # know is skipped and counted, and the rest of the migrate goes on.
    copied_corroborations: int = 0
    skipped_unknown_corroborations: int = 0
    # #1911: retention_class values of the inserted beliefs, and lock_tier
    # values of the inserted locked beliefs, that this version does not
    # know. Each one is written as `unknown` or the default lock tier, as
    # before #1911, so the belief still copies. An unlocked belief gets
    # the default tier too, but it is not counted.
    normalized_unknown_values: int = 0


@dataclass(frozen=True)
class MigrateReport:
    """Result of a migrate run. `applied=False` for dry-run."""

    legacy_path: Path
    target_path: Path
    counts: MigrateCounts
    applied: bool


def _belongs_to_project(content: str, project_root: Path) -> bool:
    """Heuristic: belief content references the absolute project root.

    v1.1.0 heuristic — narrow on purpose. Misses beliefs that mention
    the project obliquely (relative paths, project name only). Users
    who want a wider net pass --all to skip the filter entirely.
    """
    abs_root = str(project_root.absolute())
    return abs_root in content


_BELIEF_FIELDS: Final[tuple[str, ...]] = tuple(
    f.name for f in dataclasses.fields(Belief)
)


def _read_legacy_beliefs(
    conn: sqlite3.Connection, *, source_identity: str = "",
) -> tuple[list[Belief], dict[str, int]]:
    """Read beliefs from a source DB, preserving project_context provenance.

    Returns the beliefs and, per belief id, how many of its
    retention_class and lock_tier values this version does not know.
    Those values are replaced with `unknown` and the default lock tier,
    so `insert_belief` accepts the row (#1911).

    #970: a migrate must not collapse every row to project_context=''. An
    already-stamped source value is carried over verbatim. A source row
    still at '' (pre-#970 data) is stamped with `source_identity` — the
    repo identity of the *source* store — when it is project-scope and not
    user-locked, so the merged store can still tell which repo each belief
    came from. Locked/global rows stay '' (cross-context). `source_identity`
    is '' for a home-dir / non-repo source, which leaves rows '' as before.
    """
    cur = conn.execute("SELECT * FROM beliefs")
    rows = cur.fetchall()
    keys = set(rows[0].keys()) if rows else set()
    has_origin = "origin" in keys
    has_scope = "scope" in keys
    has_project_context = "project_context" in keys
    out: list[Belief] = []
    normalized: dict[str, int] = {}
    for row in rows:
        scope = row["scope"] if has_scope else BELIEF_SCOPE_PROJECT
        lock_level = row["lock_level"]
        pc = row["project_context"] if has_project_context else ""
        if (
            pc == ""
            and source_identity
            and scope == BELIEF_SCOPE_PROJECT
            and lock_level != LOCK_USER
        ):
            pc = source_identity
        # #1135: the v1.2 origin catch-up (promotion_path.md § 1) used
        # to be re-applied by the target store on every open; it is a
        # marker-gated one-shot now, and the target's marker is already
        # stamped by the time legacy rows land. Apply the same mapping
        # during conversion instead, so migrate output matches the
        # backfill: a still-'unknown' locked row was user-stated.
        # #2013: a still-'unknown' correction row keeps 'unknown',
        # because its type does not show that the user made it.
        origin = row["origin"] if has_origin else ORIGIN_UNKNOWN
        if origin == ORIGIN_UNKNOWN and lock_level == LOCK_USER:
            origin = ORIGIN_USER_STATED
        # #1911: every Belief field the source row has comes across. A
        # column an older source schema lacks takes the dataclass default.
        fields = {name: row[name] for name in _BELIEF_FIELDS if name in keys}
        fields.update(
            alpha=float(row["alpha"]),
            beta=float(row["beta"]),
            origin=origin,
            scope=scope,
            project_context=pc,
        )
        # A source written by a newer version, or edited by hand, can hold
        # a value `insert_belief` refuses. Normalize it so the migrate
        # copies the belief instead of stopping at this row.
        n = 0
        if fields.get("retention_class", RETENTION_UNKNOWN) not in RETENTION_CLASSES:
            fields["retention_class"] = RETENTION_UNKNOWN
            n += 1
        if fields.get("lock_tier", DEFAULT_LOCK_TIER) not in LOCK_TIERS:
            fields["lock_tier"] = DEFAULT_LOCK_TIER
            # A tier takes effect only on a locked belief, so only there
            # does the replaced value change anything.
            if lock_level == LOCK_USER:
                n += 1
        if n:
            normalized[row["id"]] = n
        out.append(Belief(**fields))
    return out, normalized


def _read_legacy_edges(conn: sqlite3.Connection) -> list[Edge]:
    cur = conn.execute("SELECT * FROM edges")
    rows = cur.fetchall()
    has_anchor = bool(rows) and "anchor_text" in rows[0].keys()
    # Onboarding's mark travels with its edge, so the target skips it too.
    has_writer = bool(rows) and "writer" in rows[0].keys()
    return [
        Edge(
            src=row["src"],
            dst=row["dst"],
            type=row["type"],
            weight=float(row["weight"]),
            anchor_text=row["anchor_text"] if has_anchor else None,
            writer=row["writer"] if has_writer else None,
        )
        for row in rows
    ]


@dataclass(frozen=True)
class _CorroborationRow:
    belief_id: str
    ingested_at: str
    source_type: str
    session_id: str | None
    source_path_hash: str | None
    speaker: str | None


def _read_legacy_corroborations(
    conn: sqlite3.Connection,
) -> list[_CorroborationRow]:
    """Read `belief_corroborations` rows, oldest first (#1911).

    A source older than the table (v1.5.0, #190) has none. A source older
    than the `speaker` column reads every row with speaker None.
    `corroboration_count` is computed from these rows, so copying them is
    how the count reaches the target.
    """
    has_table = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' "
        "AND name = 'belief_corroborations'"
    ).fetchone()
    if has_table is None:
        return []
    cur = conn.execute("SELECT * FROM belief_corroborations ORDER BY id")
    rows = cur.fetchall()
    has_speaker = bool(rows) and "speaker" in rows[0].keys()
    return [
        _CorroborationRow(
            belief_id=row["belief_id"],
            ingested_at=row["ingested_at"],
            source_type=row["source_type"],
            session_id=row["session_id"],
            source_path_hash=row["source_path_hash"],
            speaker=row["speaker"] if has_speaker else None,
        )
        for row in rows
    ]


@dataclass(frozen=True)
class _IngestLogRow:
    id: str
    ts: str
    source_kind: str
    source_path: str | None
    raw_text: str
    raw_meta: str | None
    derived_belief_ids: str
    derived_edge_ids: str | None
    classifier_version: str | None
    rule_set_hash: str | None
    session_id: str | None


def _read_legacy_ingest_logs(
    conn: sqlite3.Connection,
) -> dict[str, list[_IngestLogRow]]:
    """Read `ingest_log` rows indexed by each derived belief id (#1948)."""
    has_table = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' "
        "AND name = 'ingest_log'"
    ).fetchone()
    if has_table is None:
        return {}
    rows = conn.execute(
        "SELECT * FROM ingest_log "
        "WHERE derived_belief_ids IS NOT NULL ORDER BY id"
    ).fetchall()
    if not rows:
        return {}
    keys = set(rows[0].keys())
    by_belief: dict[str, list[_IngestLogRow]] = {}
    for row in rows:
        raw_ids = row["derived_belief_ids"]
        try:
            parsed = json.loads(raw_ids)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(parsed, list):
            continue
        entry = _IngestLogRow(
            id=str(row["id"]),
            ts=str(row["ts"]),
            source_kind=str(row["source_kind"]),
            source_path=row["source_path"] if "source_path" in keys else None,
            raw_text=str(row["raw_text"]),
            raw_meta=row["raw_meta"] if "raw_meta" in keys else None,
            derived_belief_ids=str(raw_ids),
            derived_edge_ids=(
                row["derived_edge_ids"] if "derived_edge_ids" in keys else None
            ),
            classifier_version=(
                row["classifier_version"]
                if "classifier_version" in keys
                else None
            ),
            rule_set_hash=(
                row["rule_set_hash"] if "rule_set_hash" in keys else None
            ),
            session_id=row["session_id"] if "session_id" in keys else None,
        )
        seen_bids: set[str] = set()
        for raw_bid in cast("list[object]", parsed):
            bid = str(raw_bid)
            if bid not in seen_bids:
                seen_bids.add(bid)
                by_belief.setdefault(bid, []).append(entry)
    return by_belief


def _raw_meta_with_migrated_from(
    raw_meta: str | None,
    legacy_path: Path,
) -> str:
    """Attach `migrated_from` to a copied `ingest_log.raw_meta` JSON object."""
    if raw_meta:
        try:
            parsed = json.loads(raw_meta)
        except (json.JSONDecodeError, TypeError):
            parsed = None
        if isinstance(parsed, dict):
            parsed_dict = cast(dict[str, object], parsed)
            parsed_dict.setdefault("migrated_from", str(legacy_path))
            return json.dumps(parsed_dict)
        return raw_meta
    return json.dumps({"migrated_from": str(legacy_path)})


def _target_is_user_store(target_path: Path) -> bool:
    """True when `target_path` resolves to the user lock store (not repo store)."""
    if str(target_path) == ":memory:":
        return False
    try:
        resolved_target = target_path.resolve()
        return (
            resolved_target == user_db_path().resolve()
            and resolved_target != db_path().resolve()
        )
    except OSError:
        return False


def _is_known_corroboration(c: _CorroborationRow) -> bool:
    """True when `record_corroboration` accepts this row's values.

    A source written by a newer version, or edited by hand, can hold a
    source type or speaker this version does not know. Checking every row
    before the first write lets migrate skip those rows instead of
    stopping partway with a `ValueError`.
    """
    return c.source_type in CORROBORATION_SOURCE_TYPES and (
        c.speaker is None or c.speaker in CORROBORATION_SPEAKERS
    )


@dataclass(frozen=True)
class _LegacySnapshot:
    beliefs: list[Belief]
    normalized_by_belief: dict[str, int]
    edges: list[Edge]
    corroborations: list[_CorroborationRow]
    ingest_logs_by_belief: dict[str, list[_IngestLogRow]]


def _read_legacy_snapshot(legacy_path: Path) -> _LegacySnapshot:
    """Read legacy beliefs, edges, corroborations, and ingest_log rows read-only."""
    legacy_uri = read_only_uri(str(legacy_path))
    legacy_conn = sqlite3.connect(legacy_uri, uri=True)
    legacy_conn.row_factory = sqlite3.Row
    # #970: stamp source-'' project rows with the SOURCE repo identity so
    # provenance survives the merge instead of collapsing to ''. '' for a
    # home-dir / non-repo source.
    source_identity = repo_identity_from_db_path(legacy_path)
    try:
        beliefs, normalized = _read_legacy_beliefs(
            legacy_conn, source_identity=source_identity,
        )
        edges = _read_legacy_edges(legacy_conn)
        corroborations = _read_legacy_corroborations(legacy_conn)
        ingest_logs = _read_legacy_ingest_logs(legacy_conn)
    finally:
        legacy_conn.close()
    return _LegacySnapshot(
        beliefs=beliefs,
        normalized_by_belief=normalized,
        edges=edges,
        corroborations=corroborations,
        ingest_logs_by_belief=ingest_logs,
    )


def _group_legacy_corroborations(
    legacy_corroborations: list[_CorroborationRow],
) -> tuple[dict[str, list[_CorroborationRow]], dict[str, int]]:
    """Deduplicate known corroboration rows per belief and count unknown rows."""
    by_belief: dict[str, list[_CorroborationRow]] = {}
    unknown: dict[str, int] = {}
    # A source from before v3.8.0 can hold duplicate rows for one source.
    # `record_corroboration` keeps the first row per this key, the key of
    # `uq_belief_corroborations_source`, so the dry run counts it once too.
    # That index exempts consolidation_migration rows: #219 writes one per
    # merged duplicate, so every one of them copies and counts. A user
    # write wins, as in `record_corroboration`: a duplicate from the user
    # makes the kept row the user's.
    kept_at: dict[tuple[str, str, str, str], int] = {}
    for c in legacy_corroborations:
        if not _is_known_corroboration(c):
            unknown[c.belief_id] = unknown.get(c.belief_id, 0) + 1
            continue
        kept = by_belief.setdefault(c.belief_id, [])
        if c.source_type != CORROBORATION_SOURCE_CONSOLIDATION_MIGRATION:
            key = (
                c.belief_id,
                c.session_id or "",
                c.source_path_hash or "",
                c.source_type,
            )
            if key in kept_at:
                if c.speaker == CORROBORATION_SPEAKER_USER:
                    i = kept_at[key]
                    kept[i] = dataclasses.replace(kept[i], speaker=c.speaker)
                continue
            kept_at[key] = len(kept)
        kept.append(c)
    return by_belief, unknown


def _insert_migrated_belief_and_provenance(
    target: MemoryStore,
    b: Belief,
    *,
    corroborations: list[_CorroborationRow],
    src_logs: list[_IngestLogRow],
    legacy_path: Path,
) -> None:
    """Insert one belief, its corroboration rows, and its ingest_log provenance."""
    if b.valid_to is None:
        target.insert_belief(b)
    else:
        # A retired belief arrives retired, with the same valid_to. Retiring
        # through the store also prunes the FTS row, as it does for the source.
        target.insert_belief(dataclasses.replace(b, valid_to=None))
        target.soft_delete_belief(b.id, ts=b.valid_to)
    for c in corroborations:
        target.record_corroboration(
            c.belief_id,
            source_type=c.source_type,
            session_id=c.session_id,
            source_path_hash=c.source_path_hash,
            ts=c.ingested_at,
            speaker=c.speaker,
        )
    # #1948: preserve matching ingest_log provenance (e.g. cli_remember on
    # migrated locks), or write a legacy_unknown migration row when absent.
    if src_logs:
        for lg in src_logs:
            target.copy_ingest_log_row(
                log_id=lg.id,
                ts=lg.ts,
                source_kind=lg.source_kind,
                raw_text=lg.raw_text,
                source_path=lg.source_path,
                raw_meta=_raw_meta_with_migrated_from(lg.raw_meta, legacy_path),
                derived_belief_ids=lg.derived_belief_ids,
                derived_edge_ids=lg.derived_edge_ids,
                classifier_version=lg.classifier_version,
                rule_set_hash=lg.rule_set_hash,
                session_id=lg.session_id,
            )
        return
    target.copy_ingest_log_row(
        log_id=ulid(),
        ts=b.created_at,
        source_kind=INGEST_SOURCE_LEGACY_UNKNOWN,
        raw_text=b.content,
        raw_meta=json.dumps({"migrated_from": str(legacy_path)}),
        derived_belief_ids=json.dumps([b.id]),
        classifier_version=None,
        rule_set_hash=None,
        session_id=b.session_id,
    )


def _copy_one_legacy_edge(target: MemoryStore, e: Edge) -> bool:
    """Copy a single legacy edge or POTENTIALLY_STALE log entry into `target`."""
    with target.transaction(immediate=True):
        if e.type == EDGE_POTENTIALLY_STALE:
            # Migrate any legacy POTENTIALLY_STALE rows already sitting in
            # `target.edges` before checking `edge_log`.
            target.ensure_edge_log()
            if (
                target.get_edge_log(
                    e.src, e.dst, e.type, include_onboard=True
                )
                is not None
            ):
                return False
            return target.record_edge_log(
                e.src,
                e.dst,
                e.type,
                weight=e.weight,
                anchor_text=e.anchor_text,
                writer=e.writer,
                applied=False,
            )
        if target.get_edge(e.src, e.dst, e.type) is not None:
            return False
        return target.insert_edge(e)


def _copy_matched_edges(
    target: MemoryStore,
    legacy_edges: list[Edge],
    matched: list[Belief],
) -> tuple[int, int]:
    """Copy edges whose endpoints landed in `target`, counting orphans skipped."""
    valid_endpoints = {
        b.id
        for b in matched
        if target.get_belief(b.id, include_retired=True) is not None
    }
    inserted_edges = 0
    skipped_orphan_edges = 0
    for e in legacy_edges:
        if e.src not in valid_endpoints or e.dst not in valid_endpoints:
            skipped_orphan_edges += 1
        elif _copy_one_legacy_edge(target, e):
            inserted_edges += 1
    return inserted_edges, skipped_orphan_edges


def _dry_run_migrate_counts(
    target_path: Path,
    matched: list[Belief],
    snapshot: _LegacySnapshot,
    corroborations_by_belief: dict[str, list[_CorroborationRow]],
    unknown_corroborations: dict[str, int],
) -> MigrateCounts:
    """Compute dry-run migration counts without modifying `target_path`."""
    if target_path.exists():
        target = MemoryStore(str(target_path))
        try:
            would_insert = [
                b for b in matched
                if target.get_belief(b.id, include_retired=True) is None
                and target.get_belief_by_content_hash(
                    b.content_hash, include_retired=True
                )
                is None
            ]
        finally:
            target.close()
    else:
        would_insert = matched

    matched_ids: set[str] = {b.id for b in matched}
    copied_corroborations = sum(
        len(corroborations_by_belief.get(b.id, ())) for b in would_insert
    )
    skipped_unknown_corroborations = sum(
        unknown_corroborations.get(b.id, 0) for b in would_insert
    )
    normalized_unknown_values = sum(
        snapshot.normalized_by_belief.get(b.id, 0) for b in would_insert
    )
    inserted_edges = sum(
        1 for e in snapshot.edges if e.src in matched_ids and e.dst in matched_ids
    )
    return MigrateCounts(
        legacy_beliefs=len(snapshot.beliefs),
        legacy_edges=len(snapshot.edges),
        matched_beliefs=len(matched),
        inserted_beliefs=len(would_insert),
        skipped_existing_beliefs=len(matched) - len(would_insert),
        inserted_edges=inserted_edges,
        skipped_orphan_edges=len(snapshot.edges) - inserted_edges,
        copied_corroborations=copied_corroborations,
        skipped_unknown_corroborations=skipped_unknown_corroborations,
        normalized_unknown_values=normalized_unknown_values,
    )


def migrate(
    *,
    legacy_path: Path,
    target_path: Path,
    project_root: Path,
    apply: bool,
    copy_all: bool,
) -> MigrateReport:
    """Copy beliefs, their corroboration rows, and their incident edges
    from `legacy_path` into `target_path`.

    Pure read on `legacy_path`; opens it via `file:...?mode=ro` URI so
    accidental writes are rejected at the SQLite layer.

    `project_root` is the active project's root; used by the default
    filter to decide which legacy beliefs are project-relevant.

    `apply=False` (dry-run) returns the counts without writing.
    `copy_all=True` skips the project-filter and treats every legacy
    belief as a candidate.

    Raises `FileNotFoundError` if `legacy_path` doesn't exist.
    Raises `ValueError` if `legacy_path == target_path`.
    """
    if legacy_path.resolve() == target_path.resolve():
        raise ValueError(
            f"legacy and target are the same DB: {legacy_path} — refusing to migrate"
        )
    if not legacy_path.exists():
        raise FileNotFoundError(legacy_path)

    # Read-only connection to the legacy DB. The mode=ro URI rejects
    # writes at the SQLite layer.
    snapshot = _read_legacy_snapshot(legacy_path)
    if copy_all:
        matched = snapshot.beliefs
    else:
        matched = [
            b for b in snapshot.beliefs
            if _belongs_to_project(b.content, project_root)
        ]
    corroborations_by_belief, unknown_corroborations = _group_legacy_corroborations(
        snapshot.corroborations,
    )

    if not apply:
        counts = _dry_run_migrate_counts(
            target_path,
            matched,
            snapshot,
            corroborations_by_belief,
            unknown_corroborations,
        )
        return MigrateReport(
            legacy_path=legacy_path,
            target_path=target_path,
            counts=counts,
            applied=False,
        )

    inserted_beliefs = 0
    skipped_existing = 0
    inserted_edges = 0
    skipped_orphan_edges = 0
    copied_corroborations = 0
    skipped_unknown_corroborations = 0
    normalized_unknown_values = 0

    if apply:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_is_user = _target_is_user_store(target_path)
        target = MemoryStore(
            str(target_path),
            default_scope=(
                BELIEF_SCOPE_USER if target_is_user else BELIEF_SCOPE_PROJECT
            ),
        )
        try:
            for b in matched:
                if target_is_user and b.scope == BELIEF_SCOPE_PROJECT:
                    b = dataclasses.replace(b, scope=BELIEF_SCOPE_USER)
                # #1970 / #1911: take the SQLite IMMEDIATE write lock before
                # checking existence so two concurrent `--apply` runs serialize
                # check+insert per belief without tripping UNIQUE(content_hash).
                # include_retired (#1210): tombstones still own id & content_hash.
                with target.transaction(immediate=True):
                    if (
                        target.get_belief(b.id, include_retired=True) is not None
                        or target.get_belief_by_content_hash(
                            b.content_hash, include_retired=True
                        )
                        is not None
                    ):
                        skipped_existing += 1
                        continue
                    _insert_migrated_belief_and_provenance(
                        target,
                        b,
                        corroborations=corroborations_by_belief.get(b.id, []),
                        src_logs=snapshot.ingest_logs_by_belief.get(b.id, []),
                        legacy_path=legacy_path,
                    )
                inserted_beliefs += 1
                copied_corroborations += target.count_corroborations(b.id)
                skipped_unknown_corroborations += unknown_corroborations.get(
                    b.id, 0,
                )
                normalized_unknown_values += snapshot.normalized_by_belief.get(
                    b.id, 0,
                )

            # Copy edges only when both endpoints landed in the target.
            # Edges that reference an unmatched legacy belief are
            # skipped — they'd create orphan edges in the target.
            inserted_edges, skipped_orphan_edges = _copy_matched_edges(
                target, snapshot.edges, matched,
            )
        finally:
            target.close()

    counts = MigrateCounts(
        legacy_beliefs=len(snapshot.beliefs),
        legacy_edges=len(snapshot.edges),
        matched_beliefs=len(matched),
        inserted_beliefs=inserted_beliefs,
        skipped_existing_beliefs=skipped_existing,
        inserted_edges=inserted_edges,
        skipped_orphan_edges=skipped_orphan_edges,
        copied_corroborations=copied_corroborations,
        skipped_unknown_corroborations=skipped_unknown_corroborations,
        normalized_unknown_values=normalized_unknown_values,
    )
    return MigrateReport(
        legacy_path=legacy_path,
        target_path=target_path,
        counts=counts,
        applied=apply,
    )


def copy_belief(target: MemoryStore, belief: Belief) -> None:
    """Insert `belief` into `target` under its own id.

    For a copy between two stores, such as `aelf store split` (#1796).
    The insert runs here, in a module the write-log gate allows to call
    `insert_belief` directly, because a copy has no ingest row of its own
    to derive the belief from. The caller checks first that neither the
    id nor the content hash is in `target`.
    """
    target.insert_belief(belief)


IN_PLACE_BACKUP_SUFFIX: Final[str] = ".pre-v1x.bak"


@dataclass(frozen=True)
class InPlaceMigrateReport:
    """Result of an in-place migration of a pre-v1.x per-project DB.

    `db_path`     — path of the now-modern-schema DB (same as input).
    `backup_path` — sibling preserving the original pre-v1.x file.
    `counts`      — copy counts from the underlying `migrate()` call.
    `duration_ms` — wall-clock time for the full operation.
    """

    db_path: Path
    backup_path: Path
    counts: MigrateCounts
    duration_ms: int


def migrate_in_place(
    db_path: Path,
    *,
    backup_suffix: str = IN_PLACE_BACKUP_SUFFIX,
) -> InPlaceMigrateReport:
    """Migrate a pre-v1.x per-project DB in place, preserving a backup.

    Steps:
      1. Validate `db_path` exists and the backup target is free.
      2. Rename `db_path` → `db_path + backup_suffix` (atomic on POSIX).
      3. Read every belief + edge from the backup via the existing
         `migrate()` core (`copy_all=True`, `apply=True`). The target
         is `db_path`, freshly created with the modern schema by
         `MemoryStore`.
      4. Beliefs missing the `origin` column land as `ORIGIN_UNKNOWN`
         (handled by `_read_legacy_beliefs`).

    Raises:
      FileNotFoundError — `db_path` doesn't exist.
      FileExistsError   — backup target already exists; refuses to
                          overwrite to keep prior backups recoverable.

    Used by `aelf doctor` (#593) to silently bring legacy per-project
    DBs forward. Operator-direct invocation is also valid for one-off
    recovery (any caller that owns a legacy per-project DB path).
    """
    if not db_path.exists():
        raise FileNotFoundError(db_path)

    backup_path = db_path.with_name(db_path.name + backup_suffix)
    if backup_path.exists():
        raise FileExistsError(
            f"backup target already exists: {backup_path} — "
            f"refusing to overwrite a prior backup"
        )

    start_ns = time.monotonic_ns()

    # Atomic rename — POSIX guarantees no partial state.
    db_path.rename(backup_path)

    # migrate() requires a project_root, but with copy_all=True the
    # filter is bypassed; any path works.
    report = migrate(
        legacy_path=backup_path,
        target_path=db_path,
        project_root=Path("/"),
        apply=True,
        copy_all=True,
    )

    duration_ms = (time.monotonic_ns() - start_ns) // 1_000_000

    return InPlaceMigrateReport(
        db_path=db_path,
        backup_path=backup_path,
        counts=report.counts,
        duration_ms=duration_ms,
    )


class ConcurrentStoreWriteError(RuntimeError):
    """Raised when the target store changed while waiting for swap confirmation."""


@dataclass(frozen=True)
class StoreSnapshot:
    """Read-only summary of a store's schema and row counts."""

    beliefs: int
    active_beliefs: int
    retired_beliefs: int
    locked_beliefs: int
    edges: int
    corroborations: int
    tables: int
    belief_columns: int
    schema_markers: int
    size_bytes: int


@dataclass(frozen=True)
class UpgradeReport:
    """Result of an `aelf migrate --upgrade` run on a copy."""

    store_path: Path
    before: StoreSnapshot
    after: StoreSnapshot
    failed_migrations: dict[str, str]
    swapped: bool


def _snapshot_store(db_file: Path, *, size_bytes: int) -> StoreSnapshot:
    """Read schema and row counts from `db_file` via a read-only connection."""
    conn = sqlite3.connect(read_only_uri(str(db_file)), uri=True)
    conn.row_factory = sqlite3.Row
    try:
        tables = int(
            conn.execute(
                "SELECT COUNT(*) FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            ).fetchone()[0]
        )
        belief_cols = conn.execute("PRAGMA table_info(beliefs)").fetchall()
        belief_columns = len(belief_cols)
        col_names = {str(r["name"]) for r in belief_cols}

        if belief_columns > 0:
            beliefs = int(
                conn.execute("SELECT COUNT(*) FROM beliefs").fetchone()[0]
            )
            if "valid_to" in col_names:
                active_beliefs = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM beliefs WHERE valid_to IS NULL"
                    ).fetchone()[0]
                )
                retired_beliefs = beliefs - active_beliefs
            else:
                active_beliefs = beliefs
                retired_beliefs = 0
            if "lock_level" in col_names:
                locked_beliefs = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM beliefs WHERE lock_level = 'user'"
                    ).fetchone()[0]
                )
            else:
                locked_beliefs = 0
        else:
            beliefs = active_beliefs = retired_beliefs = locked_beliefs = 0

        has_edges = (
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'edges'"
            ).fetchone()
            is not None
        )
        edges = (
            int(conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0])
            if has_edges
            else 0
        )

        has_corr = (
            conn.execute(
                "SELECT 1 FROM sqlite_master "
                "WHERE type = 'table' AND name = 'belief_corroborations'"
            ).fetchone()
            is not None
        )
        corroborations = (
            int(
                conn.execute(
                    "SELECT COUNT(*) FROM belief_corroborations"
                ).fetchone()[0]
            )
            if has_corr
            else 0
        )

        has_meta = (
            conn.execute(
                "SELECT 1 FROM sqlite_master "
                "WHERE type = 'table' AND name = 'schema_meta'"
            ).fetchone()
            is not None
        )
        schema_markers = (
            int(conn.execute("SELECT COUNT(*) FROM schema_meta").fetchone()[0])
            if has_meta
            else 0
        )
    finally:
        conn.close()

    return StoreSnapshot(
        beliefs=beliefs,
        active_beliefs=active_beliefs,
        retired_beliefs=retired_beliefs,
        locked_beliefs=locked_beliefs,
        edges=edges,
        corroborations=corroborations,
        tables=tables,
        belief_columns=belief_columns,
        schema_markers=schema_markers,
        size_bytes=size_bytes,
    )


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _store_fingerprint(conn: sqlite3.Connection) -> tuple[int, bytes]:
    """Hash schema DDL, user_version, and every table's rows inside `conn`'s active snapshot."""
    schema_version = int(conn.execute("PRAGMA schema_version").fetchone()[0])
    user_version = int(conn.execute("PRAGMA user_version").fetchone()[0])
    h = hashlib.blake2b(digest_size=32)
    h.update(f"USER_VERSION:{user_version}\0".encode("utf-8"))
    items = conn.execute(
        "SELECT type, name, COALESCE(sql, '') "
        "FROM sqlite_master "
        "WHERE name NOT LIKE 'sqlite_%' OR name = 'sqlite_sequence' "
        "ORDER BY type, name"
    ).fetchall()
    tables: list[str] = []
    for item_type, name, sql in items:
        t = str(item_type)
        n = str(name)
        s = str(sql)
        h.update(repr((t, n, s)).encode("utf-8"))
        if t == "table" and not s.lstrip().upper().startswith(
            "CREATE VIRTUAL TABLE"
        ):
            tables.append(n)
    for tbl in tables:
        q = _quote_ident(tbl)
        cols = conn.execute(f"PRAGMA table_info({q})").fetchall()
        if not cols:
            continue
        order_cols = ", ".join(str(i) for i in range(1, len(cols) + 1))
        h.update(f"TABLE:{tbl}\0".encode("utf-8"))
        for row in conn.execute(f"SELECT * FROM {q} ORDER BY {order_cols}"):  # noqa: S608 -- table name from sqlite_master quoted with _quote_ident; order_cols are integer ordinals
            h.update(
                repr(tuple((type(v).__name__, v) for v in row)).encode("utf-8")
            )
    return schema_version, h.digest()


def _upgrade_copy_and_checkpoint(
    copy_path: Path,
    project_context_default: str,
) -> dict[str, str]:
    """Open `copy_path` to run schema upgrades, then truncate and close WAL."""
    upgraded = MemoryStore(
        str(copy_path),
        project_context_default=project_context_default,
        create=False,
    )
    try:
        failed = upgraded.failed_migrations()
    finally:
        upgraded.close()

    flush_conn = sqlite3.connect(str(copy_path))
    try:
        flush_conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        flush_conn.execute("PRAGMA journal_mode=DELETE")
    finally:
        flush_conn.close()
    return failed


def _swap_upgraded_copy(
    dest: Path,
    copy_path: Path,
    store_path: Path,
    before_fp: tuple[int, bytes],
) -> None:
    """Lock `dest` exclusively, verify fingerprint, and overwrite via SQLite backup."""
    lock_conn = sqlite3.connect(str(dest), timeout=5.0)
    try:
        lock_conn.execute("PRAGMA locking_mode=EXCLUSIVE")
        lock_conn.execute("BEGIN IMMEDIATE")
        if _store_fingerprint(lock_conn) != before_fp:
            lock_conn.execute("ROLLBACK")
            raise ConcurrentStoreWriteError(
                f"store {store_path} changed during confirmation; "
                "aborting swap so concurrent writes are not lost"
            )
        # Hold the EXCLUSIVE OS lock across COMMIT so no writer can
        # interleave between WAL teardown and the page-level swap.
        uv = int(lock_conn.execute("PRAGMA user_version").fetchone()[0])
        lock_conn.execute(f"PRAGMA user_version = {uv}")
        lock_conn.execute("COMMIT")
        lock_conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        lock_conn.execute("PRAGMA journal_mode=DELETE")
        if _store_fingerprint(lock_conn) != before_fp:
            raise ConcurrentStoreWriteError(
                f"store {store_path} changed during WAL teardown; "
                "aborting swap so concurrent writes are not lost"
            )
        copy_conn = sqlite3.connect(
            read_only_uri(str(copy_path)), uri=True
        )
        try:
            copy_conn.backup(lock_conn)
        finally:
            copy_conn.close()
        Path(f"{dest}.bm25f").unlink(missing_ok=True)
    except sqlite3.OperationalError as exc:
        msg = str(exc).lower()
        if "locked" in msg or "busy" in msg:
            raise sqlite3.OperationalError(
                f"{exc}; another process has {store_path} open, "
                "close other sessions and rerun"
            ) from exc
        raise
    finally:
        lock_conn.close()


def upgrade_store(
    store_path: Path,
    *,
    project_context_default: str = "",
    confirm: Callable[[UpgradeReport], bool] | None = None,
    yes: bool = False,
) -> UpgradeReport:
    """Upgrade `store_path` on a sibling copy and swap it in only if confirmed.

    Uses SQLite's online backup API to snapshot `store_path` without touching
    it, upgrades the copy in a sibling temporary directory, and acquires an
    exclusive SQLite lock before swapping so concurrent writes during the
    confirmation prompt are detected and preserved.
    """
    if str(store_path) == ":memory:":
        raise ValueError("cannot upgrade an in-memory store")
    size = store_file_size(store_path)
    wal_path = store_path.parent / f"{store_path.name}-wal"
    if size is None or (size == 0 and not wal_path.exists()):
        raise FileNotFoundError(store_path)
    check_database_header(store_path)

    dest = store_path.resolve() if store_path.is_symlink() else store_path
    with tempfile.TemporaryDirectory(
        dir=dest.parent, prefix=".aelf-upgrade-"
    ) as tmp_dir:
        copy_path = Path(tmp_dir) / dest.name

        src_conn = sqlite3.connect(
            read_only_uri(str(dest)), uri=True, timeout=5.0
        )
        try:
            src_conn.execute("BEGIN")
            src_conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
            before_fp = _store_fingerprint(src_conn)
            dst_conn = sqlite3.connect(str(copy_path))
            try:
                src_conn.backup(dst_conn)
            finally:
                dst_conn.close()
            src_conn.execute("ROLLBACK")
        finally:
            src_conn.close()

        before = _snapshot_store(copy_path, size_bytes=copy_path.stat().st_size)
        failed = _upgrade_copy_and_checkpoint(
            copy_path, project_context_default,
        )
        after = _snapshot_store(copy_path, size_bytes=copy_path.stat().st_size)
        report = UpgradeReport(
            store_path=store_path,
            before=before,
            after=after,
            failed_migrations=failed,
            swapped=False,
        )
        if failed:
            return report

        approved = (
            bool(confirm(report)) if confirm is not None else bool(yes)
        )
        if approved:
            _swap_upgraded_copy(dest, copy_path, store_path, before_fp)
            report = dataclasses.replace(report, swapped=True)
        return report
