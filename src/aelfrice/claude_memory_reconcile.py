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
from typing import TYPE_CHECKING, Final

from aelfrice.classification_core import (
    USER_SOURCE,
    classify_sentence,
    get_source_adjusted_prior,
)
from aelfrice.claude_memory import derive_memory_dir, parse_memory_file
from aelfrice.derivation import (
    DerivationInput,
    RouteOverrides,
    derive,
    is_claude_memory_id,
)
from aelfrice.doc_linker_types import ANCHOR_INGEST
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


def ingest_memory_text(
    store: "MemoryStore",
    text: str,
    source_path: str | Path | None = None,
) -> str | None:
    """Derive one memory fact-file's belief from ``text`` and
    ``insert_or_corroborate`` it into ``store``. Returns the stored belief
    id, else ``None`` (see :func:`derive_memory_belief`).

    With ``source_path``, the file the text was read from, the belief
    becomes that file's one active version (:func:`keep_one_version`).

    The caller owns ``store`` (the sweep opens one and loops; the hook opens
    one per write) so this function neither opens nor closes it.
    """
    belief = derive_memory_belief(text)
    if belief is None:
        return None
    with store.transaction(immediate=True):
        belief_id, _ = store.insert_or_corroborate(
            belief,
            source_type=CORROBORATION_SOURCE_CLAUDE_MEMORY,
        )
        if source_path is not None:
            keep_one_version(store, belief_id, mirror_source_uri(source_path))
    return belief_id


def keep_one_version(
    store: "MemoryStore", belief_id: str, source_uri: str,
) -> list[str]:
    """Make ``belief_id`` the one active belief anchored to ``source_uri``.

    Anchors ``belief_id`` to the file, then retires each other active
    belief anchored to it, as :meth:`MemoryStore.retire_belief_with_feedback`
    does, under ``claude_memory:retire`` (#2023). Two beliefs are kept: a
    locked one, and one that is still the only active version of another
    fact file with the same body. When ``belief_id`` itself is a version
    this mirror retired, because the file went back to that text, it is
    restored first under ``claude_memory:restore``. A version that a person
    or another pass retired stays retired. Returns the retired ids.
    """
    current = store.get_belief(belief_id, include_retired=True)
    if current is not None and current.valid_to is not None:
        last = store.list_feedback_events(belief_id, limit=1)
        if (
            last and last[0].source == FEEDBACK_SOURCE_CLAUDE_MEMORY_RETIRE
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
    retired: list[str] = []
    for old_id in store.list_active_belief_ids_for_document(source_uri):
        if old_id == belief_id:
            continue
        old = store.get_belief(old_id)
        if old is None or old.lock_level == LOCK_USER:
            continue
        if _only_version_elsewhere(store, old_id, source_uri):
            continue
        if store.retire_belief_with_feedback(
            old_id, FEEDBACK_SOURCE_CLAUDE_MEMORY_RETIRE,
        ):
            retired.append(old_id)
    return retired


def _only_version_elsewhere(
    store: "MemoryStore", belief_id: str, source_uri: str,
) -> bool:
    """True when ``belief_id`` is the only active version of another file."""
    return any(
        a.doc_uri != source_uri
        and a.doc_uri.startswith(MIRROR_SOURCE_URI_PREFIX)
        and store.list_active_belief_ids_for_document(a.doc_uri) == [belief_id]
        for a in store.get_doc_anchors(belief_id)
    )


@dataclass
class MirrorVersionReport:
    """Outcome of :func:`retire_mirror_versions` (#2023).

    Each list entry pairs a fact file's name with a belief id. ``current``
    holds ``None`` for a file whose belief isn't stored yet.
    """

    dry_run: bool
    files_read: int = 0
    current: list[tuple[str, str | None]] = field(
        default_factory=list[tuple[str, str | None]],
    )
    candidates: list[tuple[str, str]] = field(
        default_factory=list[tuple[str, str]],
    )
    locked: list[tuple[str, str]] = field(default_factory=list[tuple[str, str]])
    unattributed: list[str] = field(default_factory=list[str])
    ambiguous: list[str] = field(default_factory=list[str])
    retired: int = 0


def _first_line(content: str) -> str:
    return content.strip().split("\n", 1)[0].strip()


def _fact_files(memory_dir: Path) -> list[tuple[Path, str]]:
    """``(path, text)`` of each readable fact file, ``MEMORY.md`` skipped."""
    files: list[tuple[Path, str]] = []
    for path in sorted(memory_dir.glob("*.md")):
        if path.name == "MEMORY.md" or not path.is_file():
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
    no file, or more than one, is listed and kept, and so is a locked one.

    With ``dry_run=False`` it stores and anchors each file's current
    version, as the mirror does, then retires the candidates under
    ``claude_memory:retire``. ``aelf restore <id>`` undoes one. The dry
    run writes nothing.
    """
    report = MirrorVersionReport(dry_run=dry_run)
    files = _fact_files(memory_dir) if memory_dir.is_dir() else []
    report.files_read = len(files)
    current_ids: set[str] = set()
    anchored_to: dict[str, list[str]] = {}
    by_first_line: dict[str, list[str]] = {}
    for path, text in files:
        belief = derive_memory_belief(text)
        if belief is None:
            continue
        stored = store.get_belief_by_content_hash(
            belief.content_hash, include_retired=True,
        )
        report.current.append((path.name, stored.id if stored else None))
        if stored is not None:
            current_ids.add(stored.id)
        for bid in store.list_active_belief_ids_for_document(
            mirror_source_uri(path),
        ):
            anchored_to.setdefault(bid, []).append(path.name)
        by_first_line.setdefault(_first_line(belief.content), []).append(
            path.name,
        )

    mirrored = {
        bid: content for bid, content in store.list_beliefs_for_indexing()
        if is_claude_memory_id(bid, content)
    }
    pool = sorted((set(mirrored) | set(anchored_to)) - current_ids)
    anchors = store.get_doc_anchors_batch(
        [bid for bid in pool if bid not in anchored_to],
    )
    for bid in pool:
        owners = sorted(anchored_to.get(bid, []))
        if not owners and not any(
            a.doc_uri.startswith(MIRROR_SOURCE_URI_PREFIX)
            for a in anchors.get(bid, [])
        ):
            owners = by_first_line.get(_first_line(mirrored[bid]), [])
        if not owners:
            report.unattributed.append(bid)
        elif len(owners) > 1:
            report.ambiguous.append(bid)
        else:
            belief = store.get_belief(bid)
            if belief is not None and belief.lock_level == LOCK_USER:
                report.locked.append((owners[0], bid))
            else:
                report.candidates.append((owners[0], bid))
    if dry_run:
        return report

    with store.transaction(immediate=True):
        for path, text in files:
            ingest_memory_text(store, text, path)
        for _, bid in report.candidates:
            store.retire_belief_with_feedback(
                bid, FEEDBACK_SOURCE_CLAUDE_MEMORY_RETIRE,
            )
    report.retired = sum(
        1 for _, bid in report.candidates
        if store.get_belief(bid) is None
    )
    return report


def format_mirror_version_report(report: MirrorVersionReport) -> str:
    """Human-readable rendering of :func:`retire_mirror_versions`.

    Prints file names and belief ids, and no belief text.
    """
    verb = "would retire" if report.dry_run else "retired"
    lines = [f"claude-memory fact files read: {report.files_read}"]
    for name, bid in report.current:
        if bid is None:
            lines.append(f"  {name}: current version not stored yet")
        else:
            lines.append(f"  {name}: current {bid}")
    lines.append(f"earlier versions: {len(report.candidates)}")
    for name, bid in report.candidates:
        lines.append(f"  {name}: {verb} {bid}")
    groups = (
        ("locked, kept", [f"{name}: {bid}" for name, bid in report.locked]),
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
    elif report.candidates or any(b is None for _, b in report.current):
        lines.append(
            "dry run: re-run with --apply to store each current version and "
            "retire the earlier ones (`aelf restore <id>` undoes one)."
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
