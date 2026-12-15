"""Full-set reconciliation of the claude-memory fact-file set into the
belief graph (#1089), plus the shared per-file ingest core it reuses from
the #985 PostToolUse mirror.

The #985 mirror is write-event-triggered: it ingests a fact file when the
agent writes or edits it in-session, mapping the ``metadata.type``
frontmatter to a belief origin/prior. Pre-existing files, and any write the
hook did not observe, never reach the graph. This module closes that hole
with a full-set sweep of the project's ``.../memory/<name>.md`` files, via
the same :func:`ingest_memory_text` the hook now delegates to (so the two
cannot drift).

Following the G4 temporal-spine migration pattern (#1064), the sweep runs
**once per project** behind a sentinel, is announced at ``aelf setup``, and
is gated on the user not having explicitly opted the mirror out. The same
first-run event flips the mirror's effective default on (see
:func:`aelfrice.claude_memory.is_mirror_enabled`), so curated memory stays
in sync thereafter without an operator flag flip.

Contract (inherited from #985): one-way and non-authoritative — aelfrice
never writes back to the memory files. Idempotent — belief ids are
content-derived, so a re-run corroborates rather than duplicates.

Each fact file keeps one active belief (#2023). The ingest anchors the
belief to the file's :func:`mirror_source_uri` in ``belief_documents``, and
when the file's body changes it retires the earlier version anchored to
the same file.

The heavy derivation/store imports are module-top here (this module is not
a hot path); the PostToolUse hook keeps its lazy-import discipline by
importing this module only once a memory-file write is confirmed.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from collections.abc import Container
from typing import TYPE_CHECKING, Final

from aelfrice.classification_core import (
    USER_SOURCE,
    classify_sentence,
    get_source_adjusted_prior,
)
from aelfrice.claude_memory import (
    derive_memory_dir, is_memory_index, parse_memory_file,
)
from aelfrice.derivation import (
    DerivationInput,
    RouteOverrides,
    derive,
    is_claude_memory_id,
)
from aelfrice.doc_linker_types import ANCHOR_INGEST, DocAnchor
from aelfrice.models import (
    BELIEF_FACTUAL,
    CORROBORATION_SOURCE_CLAUDE_MEMORY,
    FEEDBACK_SOURCE_CLAUDE_MEMORY_RESTORE,
    FEEDBACK_SOURCE_CLAUDE_MEMORY_RETIRE,
    INGEST_SOURCE_CLAUDE_MEMORY,
    LOCK_USER,
    ORIGIN_USER_VALIDATED,
    Belief,
)

if TYPE_CHECKING:
    from aelfrice.store import MemoryStore

# `belief_documents.doc_uri` prefix of a fact file's source anchor (#2023).
MIRROR_SOURCE_URI_PREFIX: Final[str] = "claude-memory:"

# Cap the body we ingest so a pathologically large memory file cannot blow
# the latency budget or the belief content column (mirrors the #985 hook).
_BODY_BYTE_CAP: Final[int] = 16384


def _truncate(text: str) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= _BODY_BYTE_CAP:
        return text
    return encoded[:_BODY_BYTE_CAP].decode("utf-8", errors="ignore")


def mirror_source_uri(path: str | Path) -> str:
    """The stable source identity of one fact file (#2023).

    Keyed on the project directory name and the file name, the parts that
    the host's write path and :func:`derive_memory_dir` share, so the hook
    and the sweep give one file the same identity. Hashed, so the anchor
    holds no local path.
    """
    p = Path(path)
    key = f"{p.parent.parent.name}/{p.name}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    return MIRROR_SOURCE_URI_PREFIX + digest


def derive_memory_belief(text: str) -> Belief | None:
    """Parse one memory fact-file's ``text`` and derive its belief.

    Returns ``None`` when there is no frontmatter, the body is empty, or
    the classification doesn't persist. Writes nothing.

    This is the single home for the #985 frontmatter -> origin/prior
    mapping (ratified 2026-06-23) so the PostToolUse mirror and the #1089
    reconcile sweep cannot drift:

    - ``metadata.type`` ``user`` / ``feedback`` -> ``origin=user_validated``
      with the undeflated prior, frozen as a ``route_overrides`` decision
      (the driving frontmatter lives in ``raw_meta``, which replay nulls,
      so we freeze the decision rather than recompute it).
    - ``project`` / ``reference`` / absent -> ``route_overrides=None``, which
      lets ``derive()`` run the deterministic classifier path ->
      ``origin=agent_inferred`` with the deflated prior.
    - The mirror NEVER locks: L0 stays reserved for explicit ``aelf lock``.
    """
    parsed = parse_memory_file(text)
    if parsed is None:
        return None  # no frontmatter / empty body -> nothing to mirror

    body = _truncate(parsed.body)

    route_overrides = None
    if parsed.memory_type in ("user", "feedback"):
        result = classify_sentence(body, USER_SOURCE)
        if result.persist:
            belief_type, alpha, beta = (
                result.belief_type,
                result.alpha,
                result.beta,
            )
        else:
            belief_type = BELIEF_FACTUAL
            alpha, beta = get_source_adjusted_prior(BELIEF_FACTUAL, USER_SOURCE)
        route_overrides = RouteOverrides(
            belief_type=belief_type,
            origin=ORIGIN_USER_VALIDATED,
            alpha=alpha,
            beta=beta,
        )

    return derive(
        DerivationInput(
            raw_text=body,
            source_kind=INGEST_SOURCE_CLAUDE_MEMORY,
            source_path=None,
            route_overrides=route_overrides,
        )
    ).belief


def _current_ids_in_dir(
    memory_dir: Path, *, exclude_path: Path | None = None,
) -> set[str]:
    """Current belief ids derived from fact files under ``memory_dir``."""
    if not memory_dir.is_dir():
        return set()
    excluded = exclude_path.resolve() if exclude_path is not None else None
    ids: set[str] = set()
    for path, text in _fact_files(memory_dir):
        if excluded is not None and path.resolve() == excluded:
            continue
        belief = derive_memory_belief(text)
        if belief is not None:
            ids.add(belief.id)
    return ids


def _other_projects_current_ids(memory_dir: Path) -> set[str]:
    """The current version's id of each fact file in the other projects'
    claude-memory directories beside ``memory_dir``."""
    projects_dir = memory_dir.parent.parent
    if not projects_dir.is_dir():
        return set()
    resolved_self = memory_dir.resolve()
    ids: set[str] = set()
    for other in sorted(projects_dir.glob("*/memory")):
        if not other.is_dir() or other.resolve() == resolved_self:
            continue
        ids.update(_current_ids_in_dir(other))
    return ids


def _held_elsewhere_ids_for_file(source_path: Path) -> set[str]:
    """Current belief ids held by any other existing fact file on disk (#2084).

    Covers both sibling fact files in the same ``memory/`` directory and,
    when ``source_path`` sits inside ``.../memory/<name>.md``, fact files in
    other projects' ``*/memory/`` directories. Read before taking the write
    lock so directory scans do not stall concurrent writers.
    """
    memory_dir = source_path.parent
    ids = _current_ids_in_dir(memory_dir, exclude_path=source_path)
    if memory_dir.name == "memory":
        ids.update(_other_projects_current_ids(memory_dir))
    return ids


def ingest_memory_text(
    store: "MemoryStore",
    text: str,
    source_path: str | Path | None = None,
) -> str | None:
    """Derive one memory fact-file's belief from ``text`` and
    ``insert_or_corroborate`` it into ``store``. Returns the stored belief
    id, else ``None`` (see :func:`derive_memory_belief`).

    With ``source_path``, the file the text was read from, the belief
    becomes that file's one active version (:func:`store_current_version`,
    then :func:`retire_other_versions`).

    The caller owns ``store`` (the sweep opens one and loops; the hook opens
    one per write) so this function neither opens nor closes it.
    """
    belief = derive_memory_belief(text)
    if belief is None:
        return None
    held_elsewhere_ids: set[str] = (
        _held_elsewhere_ids_for_file(Path(source_path))
        if source_path is not None
        else set()
    )
    with store.transaction(immediate=True):
        if source_path is None:
            belief_id, _ = store.insert_or_corroborate(
                belief, source_type=CORROBORATION_SOURCE_CLAUDE_MEMORY,
            )
            return belief_id
        source_uri = mirror_source_uri(source_path)
        belief_id = store_current_version(store, belief, source_uri)
        retire_other_versions(
            store, belief_id, source_uri,
            held_elsewhere_ids=held_elsewhere_ids,
        )
    return belief_id


def store_current_version(
    store: "MemoryStore", belief: Belief, source_uri: str,
) -> str:
    """Store ``belief`` as the current version of the file at ``source_uri``.

    ``insert_or_corroborate`` it, then anchor it to the file when the mirror
    minted it (#2023). A belief that another source stored with the same
    text is corroborated and never anchored, so no edit of the file retires
    it. A version this mirror retired, because the file went back to that
    text, is restored under ``claude_memory:restore``. A version that a
    person or another pass retired stays retired. Returns the stored id.
    """
    belief_id, inserted = store.insert_or_corroborate(
        belief, source_type=CORROBORATION_SOURCE_CLAUDE_MEMORY,
    )
    if belief_id != belief.id:
        return belief_id
    if (
        not inserted and _mirror_retired(store, belief_id)
        and store.restore_belief(belief_id)
    ):
        store.insert_feedback_event(
            belief_id, 0.0, FEEDBACK_SOURCE_CLAUDE_MEMORY_RESTORE,
            datetime.now(timezone.utc).isoformat(),
        )
    store.link_belief_to_document(
        belief_id=belief_id, doc_uri=source_uri,
        anchor_type=ANCHOR_INGEST, position_hint=None,
    )
    return belief_id


def _mirror_retired(store: "MemoryStore", belief_id: str) -> bool:
    """Whether the latest ``feedback_history`` row of ``belief_id`` is this
    mirror's retire, the case :func:`store_current_version` restores."""
    last = store.list_feedback_events(belief_id, limit=1)
    return bool(last) and last[0].source == FEEDBACK_SOURCE_CLAUDE_MEMORY_RETIRE


def retire_other_versions(
    store: "MemoryStore",
    belief_id: str,
    source_uri: str,
    *,
    held_elsewhere_ids: Container[str] = (),
) -> list[str]:
    """Retire each active belief anchored to ``source_uri`` but ``belief_id``.

    Retires as :meth:`MemoryStore.retire_belief_with_feedback` does, under
    ``claude_memory:retire`` (#2023), and keeps what
    :func:`_kept_reason` keeps. When ``belief_id`` itself stayed retired
    outside the mirror, keeps the newest retirable active version so the
    file does not end with zero active beliefs (#2084). Returns the
    retired ids.
    """
    current_active = store.get_belief(belief_id) is not None
    retirable: list[str] = []
    for old_id in store.list_active_belief_ids_for_document(source_uri):
        if old_id == belief_id:
            continue
        old = store.get_belief(old_id)
        if old is None or _kept_reason(old, held_elsewhere_ids):
            continue
        retirable.append(old_id)
    if not current_active and retirable:
        retirable.pop()
    retired: list[str] = []
    for old_id in retirable:
        if store.retire_belief_with_feedback(
            old_id, FEEDBACK_SOURCE_CLAUDE_MEMORY_RETIRE,
        ):
            retired.append(old_id)
    return retired


def _kept_reason(
    belief: Belief, held_elsewhere_ids: Container[str],
) -> str | None:
    """Why an earlier version stays active, or ``None`` to retire it.

    ``"locked"`` for a user lock. ``"elsewhere"`` when an existing fact
    file outside the current file(s) still derives ``belief.id`` on disk
    (#2084).
    """
    if belief.lock_level == LOCK_USER:
        return "locked"
    if belief.id in held_elsewhere_ids:
        return "elsewhere"
    return None


# What the repair's ``--apply`` does to a fact file's current version.
CURRENT_KEEP: Final[str] = "keep"
CURRENT_STORE: Final[str] = "store"
CURRENT_RESTORE: Final[str] = "restore"
CURRENT_ANCHOR: Final[str] = "anchor"
CURRENT_STAYS_RETIRED: Final[str] = "stays retired"


@dataclass
class MirrorVersionReport:
    """Outcome of :func:`retire_mirror_versions` (#2023).

    Each list entry pairs fact file names with a belief id. Each
    ``current`` entry also names what ``--apply`` does to the file's
    current version: one of the ``CURRENT_*`` values. Its id is ``None``
    for a version a dry run finds not stored yet; after ``--apply`` it is
    the stored id.
    """

    dry_run: bool
    files_read: int = 0
    current: list[tuple[str, str | None, str]] = field(
        default_factory=list[tuple[str, str | None, str]],
    )
    candidates: list[tuple[str, str]] = field(
        default_factory=list[tuple[str, str]],
    )
    locked: list[tuple[str, str]] = field(
        default_factory=list[tuple[str, str]],
    )
    elsewhere: list[tuple[str, str]] = field(
        default_factory=list[tuple[str, str]],
    )
    unattributed: list[str] = field(default_factory=list[str])
    ambiguous: list[str] = field(default_factory=list[str])
    retired: int = 0


def _first_line(content: str) -> str:
    return content.strip().split("\n", 1)[0].strip()


def _fact_files(memory_dir: Path) -> list[tuple[Path, str]]:
    """``(path, text)`` of each readable fact file, ``MEMORY.md`` skipped."""
    files: list[tuple[Path, str]] = []
    for path in sorted(memory_dir.glob("*.md")):
        if is_memory_index(path) or not path.is_file():
            continue
        try:
            files.append(
                (path, path.read_text(encoding="utf-8", errors="replace")),
            )
        except OSError:
            continue
    return files


def retire_mirror_versions(
    store: "MemoryStore", memory_dir: Path, *, dry_run: bool = True,
) -> MirrorVersionReport:
    """List, and with ``dry_run=False`` retire, earlier fact file versions.

    The repair for stores written before #2023. For each fact file under
    ``memory_dir``, the current version is the belief its body derives
    today. Every other active mirrored belief that came from the same file
    is a candidate. A belief comes from a file when it carries that file's
    source anchor or, for a belief stored before anchors existed, when
    the mirror minted it and its first line matches the first line of
    exactly one fact file's current body. A mirrored belief that matches
    no file, or more than one, is listed and kept, and so is one that
    :func:`_kept_reason` keeps (a locked belief or one that is still the
    current version of a fact file in another project's claude-memory
    directory, whether anchored or pre-#2023).

    With ``dry_run=False`` it reads and derives the other projects' fact
    files before taking the write lock (#2084), then inside the lock
    reads ``memory_dir``, stores each file's current version as
    :func:`store_current_version` does, restore included, and retires
    exactly the candidates the dry run lists, under
    ``claude_memory:retire``. ``aelf restore <id>`` undoes one. The dry
    run writes nothing.
    """
    if dry_run:
        return _plan_mirror_versions(store, memory_dir, dry_run=True)[0]
    other_ids = _other_projects_current_ids(memory_dir)
    with store.transaction(immediate=True):
        report, derived = _plan_mirror_versions(
            store, memory_dir, dry_run=False, other_ids=other_ids,
        )
        for i, (source_uri, belief) in enumerate(derived):
            name, _, action = report.current[i]
            report.current[i] = (
                name, store_current_version(store, belief, source_uri), action,
            )
        report.retired = sum(
            store.retire_belief_with_feedback(
                bid, FEEDBACK_SOURCE_CLAUDE_MEMORY_RETIRE,
            )
            for _, bid in report.candidates
        )
    return report


def _current_action(
    store: "MemoryStore", stored: Belief | None, belief: Belief,
    source_uri: str,
) -> str:
    """What :func:`store_current_version` does to the file at
    ``source_uri`` whose body derives ``belief``, with ``stored`` the
    belief that holds its text now. A belief another source stored is
    never anchored, so it is kept as it is.
    """
    if stored is None:
        return CURRENT_STORE
    if stored.valid_to is not None:
        if _mirror_retired(store, stored.id):
            return CURRENT_RESTORE
        return CURRENT_STAYS_RETIRED
    if stored.id == belief.id and all(
        a.doc_uri != source_uri for a in store.get_doc_anchors(stored.id)
    ):
        return CURRENT_ANCHOR
    return CURRENT_KEEP


@dataclass
class _MirrorFileScan:
    """Intermediate index of current mirror fact files."""

    name_by_uri: dict[str, str]
    derived: list[tuple[str, Belief]]
    current_ids: set[str]
    anchored_ids: set[str]
    by_first_line: dict[str, list[str]]


def _scan_mirror_fact_files(
    store: "MemoryStore",
    files: list[tuple[Path, str]],
    report: MirrorVersionReport,
) -> _MirrorFileScan:
    name_by_uri = {mirror_source_uri(path): path.name for path, _ in files}
    current_ids: set[str] = set()
    anchored_ids: set[str] = set()
    by_first_line: dict[str, list[str]] = {}
    derived: list[tuple[str, Belief]] = []
    for path, text in files:
        belief = derive_memory_belief(text)
        if belief is None:
            continue
        source_uri = mirror_source_uri(path)
        derived.append((source_uri, belief))
        stored = store.get_belief_by_content_hash(
            belief.content_hash, include_retired=True,
        )
        report.current.append((
            path.name, stored.id if stored else None,
            _current_action(store, stored, belief, source_uri),
        ))
        if stored is not None:
            current_ids.add(stored.id)
        anchored_ids.update(store.list_active_belief_ids_for_document(source_uri))
        by_first_line.setdefault(_first_line(belief.content), []).append(
            path.name,
        )
    return _MirrorFileScan(
        name_by_uri=name_by_uri,
        derived=derived,
        current_ids=current_ids,
        anchored_ids=anchored_ids,
        by_first_line=by_first_line,
    )


def _resolve_pool_owners(
    bid: str,
    doc_anchors: list[DocAnchor],
    mirrored: dict[str, str],
    scan: _MirrorFileScan,
) -> tuple[list[str], bool]:
    """Return ``(owners, is_ambiguous)`` for one pooled mirror belief."""
    mirror_uris = [
        a.doc_uri for a in doc_anchors
        if a.doc_uri.startswith(MIRROR_SOURCE_URI_PREFIX)
    ]
    if mirror_uris:
        return (
            sorted(
                scan.name_by_uri[uri]
                for uri in mirror_uris
                if uri in scan.name_by_uri
            ),
            False,
        )
    # Stored before #2023: attribute by the first line, and only to one file.
    owners = scan.by_first_line.get(_first_line(mirrored[bid]), [])
    return owners, len(owners) > 1


def _prune_stays_retired_candidates(
    report: MirrorVersionReport,
    candidate_order: dict[str, tuple[str, str]],
    candidate_owners: dict[str, list[str]],
) -> None:
    stays_retired_files = {
        name for name, _, action in report.current
        if action == CURRENT_STAYS_RETIRED
    }
    if not (stays_retired_files and report.candidates):
        return
    keep_ids: set[str] = set()
    for fname in stays_retired_files:
        file_cands = [
            bid for _, bid in report.candidates
            if fname in candidate_owners[bid]
        ]
        if file_cands:
            keep_ids.add(max(file_cands, key=lambda bid: candidate_order[bid]))
    if keep_ids:
        report.candidates = [
            entry for entry in report.candidates
            if entry[1] not in keep_ids
        ]


def _plan_mirror_versions(
    store: "MemoryStore",
    memory_dir: Path,
    *,
    dry_run: bool,
    other_ids: set[str] | None = None,
) -> tuple[MirrorVersionReport, list[tuple[str, Belief]]]:
    """The report :func:`retire_mirror_versions` prints, and each fact
    file's source URI with its current version's belief. Writes nothing.
    """
    report = MirrorVersionReport(dry_run=dry_run)
    files = _fact_files(memory_dir) if memory_dir.is_dir() else []
    report.files_read = len(files)
    scan = _scan_mirror_fact_files(store, files, report)

    mirrored = {
        bid: content for bid, content in store.list_beliefs_for_indexing()
        if is_claude_memory_id(bid, content)
    }
    pool = sorted((set(mirrored) | scan.anchored_ids) - scan.current_ids)
    if other_ids is None:
        other_ids = _other_projects_current_ids(memory_dir)
    anchors = store.get_doc_anchors_batch(pool)
    candidate_order: dict[str, tuple[str, str]] = {}
    candidate_owners: dict[str, list[str]] = {}
    for bid in pool:
        owners, is_ambiguous = _resolve_pool_owners(
            bid, anchors.get(bid, []), mirrored, scan,
        )
        if is_ambiguous:
            report.ambiguous.append(bid)
            continue
        belief = store.get_belief(bid)
        if not owners or belief is None:
            report.unattributed.append(bid)
            continue
        entry = (", ".join(owners), bid)
        reason = _kept_reason(belief, other_ids)
        if reason == "locked":
            report.locked.append(entry)
        elif reason == "elsewhere":
            report.elsewhere.append(entry)
        else:
            candidate_order[bid] = (belief.created_at, bid)
            candidate_owners[bid] = owners
            report.candidates.append(entry)
    _prune_stays_retired_candidates(report, candidate_order, candidate_owners)
    return report, scan.derived


_CURRENT_WRITES: Final[frozenset[str]] = frozenset(
    {CURRENT_STORE, CURRENT_RESTORE, CURRENT_ANCHOR},
)
_CURRENT_NOTES: Final[dict[str, str]] = {
    CURRENT_KEEP: "",
    CURRENT_STORE: "",
    CURRENT_RESTORE: "retired; --apply restores it",
    CURRENT_ANCHOR: "not anchored; --apply anchors it",
    CURRENT_STAYS_RETIRED: "retired outside the mirror; stays retired",
}
_CURRENT_DONE: Final[dict[str, str]] = {
    CURRENT_KEEP: "",
    CURRENT_STORE: "stored",
    CURRENT_RESTORE: "restored",
    CURRENT_ANCHOR: "anchored",
    CURRENT_STAYS_RETIRED: "retired outside the mirror; stays retired",
}


def format_mirror_version_report(report: MirrorVersionReport) -> str:
    """Human-readable rendering of :func:`retire_mirror_versions`.

    Prints file names and belief ids, and no belief text.
    """
    verb = "would retire" if report.dry_run else "retired"
    lines = [f"claude-memory fact files read: {report.files_read}"]
    notes = _CURRENT_NOTES if report.dry_run else _CURRENT_DONE
    for name, bid, action in report.current:
        if bid is None:
            lines.append(f"  {name}: current version not stored yet")
        else:
            note = notes[action]
            lines.append(f"  {name}: current {bid}{note and f' ({note})'}")
    lines.append(f"earlier versions: {len(report.candidates)}")
    for name, bid in report.candidates:
        lines.append(f"  {name}: {verb} {bid}")
    groups = (
        ("locked, kept", [f"{name}: {bid}" for name, bid in report.locked]),
        ("still the current version of a fact file this directory doesn't "
         "hold, kept", [f"{name}: {bid}" for name, bid in report.elsewhere]),
        ("mirrored beliefs no fact file accounts for, kept",
         report.unattributed),
        ("mirrored beliefs whose first line matches more than one fact "
         "file, kept", report.ambiguous),
    )
    for label, entries in groups:
        if entries:
            lines.append(f"{label}: {len(entries)}")
            lines.extend(f"  {e}" for e in entries)
    if not report.dry_run:
        lines.append(f"retired {report.retired} belief(s).")
    elif report.candidates or any(
        action in _CURRENT_WRITES for _, _, action in report.current
    ):
        lines.append(
            "dry run: re-run with --apply to store, restore or anchor each "
            "current version and retire the earlier ones (`aelf restore <id>` "
            "undoes one)."
        )
    else:
        lines.append("nothing to do.")
    return "\n".join(lines)


@dataclass(frozen=True)
class ReconcileResult:
    """Outcome of a reconcile call.

    ``ran`` is True iff the sweep actually executed (in ``maybe_*`` this
    means the sentinel was absent and the mirror was not opted out).
    ``n_files`` is the fact files seen; ``n_ingested`` is how many produced
    a belief (parse/classify may drop some, and re-runs corroborate rather
    than insert). ``reason`` is a one-line description for a stderr notice,
    populated on the skipped paths too.
    """

    ran: bool
    n_files: int
    n_ingested: int
    reason: str


def reconcile_claude_memory(
    store: "MemoryStore",
    memory_dir: Path,
) -> ReconcileResult:
    """Ingest every fact file under ``memory_dir`` into ``store``.

    Scans ``<memory_dir>/*.md`` (non-recursive — the upstream tool writes
    fact files flat), skipping the ``MEMORY.md`` index. Each file goes
    through :func:`ingest_memory_text`, so the sweep and the write-through
    mirror share one code path and one provenance mapping. Idempotent:
    re-running ingests no duplicates. An unreadable file is skipped, not
    fatal.
    """
    if not memory_dir.is_dir():
        return ReconcileResult(True, 0, 0, f"no memory dir at {memory_dir}")

    n_files = 0
    n_ingested = 0
    for path in sorted(memory_dir.glob("*.md")):
        if path.name == "MEMORY.md" or not path.is_file():
            continue
        n_files += 1
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if ingest_memory_text(store, text, path) is not None:
            n_ingested += 1

    return ReconcileResult(
        True,
        n_files,
        n_ingested,
        f"reconciled {n_ingested}/{n_files} fact file(s) from {memory_dir}",
    )


def maybe_reconcile_claude_memory(
    store: "MemoryStore",
    *,
    project_path: str | Path,
    sentinel_path: Path,
    opted_out: bool | None = None,
) -> ReconcileResult:
    """One-shot, sentinel-gated reconcile for a project (#1089).

    Mirrors the G4 ``maybe_backfill_temporal_spine`` shape so ``aelf setup``
    can call it every run and it fires exactly once per project. The first
    run is the "consent event": it is announced by the caller and it flips
    the mirror's effective default on (the sentinel it writes is what
    :func:`claude_memory.is_mirror_enabled` reads).

    The caller passes ``project_path`` (to derive the memory dir) and
    ``sentinel_path`` (see :func:`reconcile_sentinel_path`) rather than
    having this reach into store internals — ``aelf setup`` already resolves
    both.

    Short-circuit order (cheapest first):

      1. sentinel exists -> no-op (already reconciled + consented).
      2. the mirror is explicitly opted out (``AELFRICE_MIRROR_CLAUDE_MEMORY``
         / ``[memory] mirror_claude_memory`` set false) -> no-op, and the
         sentinel is NOT written, so the check re-arms and fires on the
         first setup after the opt-out is removed.
      3. otherwise reconcile, write the sentinel, and report the counts.

    Never raises — any failure returns a result describing it and leaves the
    store untouched. Reversible: delete the sentinel (or use the CLI
    ``--force``) to re-run; the ingested beliefs are removed with the normal
    belief-delete tooling.
    """
    if sentinel_path.exists():
        return ReconcileResult(
            False, 0, 0, "already reconciled (sentinel exists)"
        )

    if opted_out is None:
        from aelfrice.claude_memory import mirror_opted_out  # noqa: PLC0415

        opted_out = mirror_opted_out()
    if opted_out:
        return ReconcileResult(
            False, 0, 0,
            "mirror opted out — reconcile deferred until opt-out removed",
        )

    memory_dir = derive_memory_dir(project_path)
    try:
        result = reconcile_claude_memory(store, memory_dir)
    except Exception as exc:  # noqa: BLE001 — never break `aelf setup`
        return ReconcileResult(False, 0, 0, f"reconcile failed: {exc}")

    try:
        sentinel_path.parent.mkdir(parents=True, exist_ok=True)
        sentinel_path.write_text(
            f"claude-memory reconciled {result.n_ingested} fact(s) "
            f"at {time.time():.0f}\n",
            encoding="utf-8",
        )
    except OSError as exc:
        # Reconcile is done + idempotent; a missing sentinel only costs a
        # harmless re-run next setup (which corroborates, ingesting 0 new).
        return ReconcileResult(
            True, result.n_files, result.n_ingested,
            f"{result.reason} (sentinel write failed: {exc})",
        )
    return result
