"""Retire beliefs that only scheduled prompts produced (#1780).

The host replays a scheduled continuation prompt as a user turn. Before
#1780 the transcript logger wrote those prompts to `turns.jsonl`, and
ingest stored them as the user's beliefs. The host flags the prompt's
record in its own session transcript (`isMeta`, `turnOrigin:
"scheduled"`), so this pass reads those files to find the turns.

The join key is `(session_id, turn_sha)`, computed by
`ingest.user_turn_key` the same way ingest stamps it on each
`ingest_log` row. A key that the same session also holds for an
unflagged record is ambiguous, because a typed prompt with the same text
produced the same key, and it is dropped. A belief is retired only when
every `ingest_log` row that derived or corroborated it carries a flagged
key. Some evidence never reaches `ingest_log`, so a belief is also kept
when it is locked, when its origin is no longer `user_transcript` (a
promotion to `user_validated`, say), when the user affirmed it (`aelf
confirm`), restored it (`aelf restore`) or kept it in `aelf review`, or
when a source other than transcript ingest corroborated it (the host
memory mirror, say). Positive feedback under a source that aelfrice
writes on its own, such as a retrieval exposure, keeps nothing. The pass
reads only the label, so `aelf confirm --source hook` keeps nothing
either.

`aelf doctor --retire-scheduled-prompts PATH...` runs the pass. It is a
dry run unless `--apply` is given.
"""
from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, cast

from aelfrice.ingest import user_turn_key
from aelfrice.models import (
    CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
    FEEDBACK_SOURCE_SCHEDULED_PROMPT_RETIRE,
    LOCK_USER,
    ORIGIN_USER_TRANSCRIPT,
)
from aelfrice.transcript_logger import is_scheduled_host_record

if TYPE_CHECKING:
    from aelfrice.store import MemoryStore

TurnKey = tuple[str, str]

# Feedback sources that aelfrice writes on its own, with no person picking
# the belief: a hook retrieval (`hook`), the deferred-feedback sweep that
# #1162 made read-only (`retrieval_driven_feedback`, still in older
# stores), a prompt's sentiment spread over the beliefs it was shown
# (`sentiment_inferred`), and the reversal row of `aelf clamp-ghosts`
# (`clamp_ghosts`). A positive row from any other source keeps a belief.
# `aelf confirm` and `aelf feedback` take any `--source` label, so a list
# of the labels a person writes can't be complete (#1782). A person who
# passes one of these labels gets no protection either. `aelf restore`
# writes `user_restored`, so a belief restored after `--apply` stays.
# These are literals so that this module doesn't import the retrieval
# stack; a test pins each one to the constant its writer uses.
AUTOMATIC_FEEDBACK_SOURCES: frozenset[str] = frozenset({
    "hook", "retrieval_driven_feedback", "sentiment_inferred", "clamp_ghosts",
})
# A source that starts with one of these is automatic too. `propagation:`
# marks the share of a feedback event that reaches a neighboring belief,
# whatever the source of the event itself; `session_fade_reverted:` marks
# an automatic same-session fade reversal; `restatement:` marks an opt-in
# cross-session restatement boost, which must not protect a scheduled
# prompt that replays identical text across sessions.
AUTOMATIC_FEEDBACK_SOURCE_PREFIXES: tuple[str, ...] = (
    "propagation:",
    "session_fade_reverted:",
    "restatement:",
)


@dataclass
class HostTurnScan:
    """Turn keys read from host session files."""

    files_read: int = 0
    unreadable: list[str] = field(default_factory=list[str])
    flagged_records: int = 0
    flagged: set[TurnKey] = field(default_factory=set[TurnKey])
    ambiguous: set[TurnKey] = field(default_factory=set[TurnKey])


@dataclass
class ScheduledPromptReport:
    """Result of `retire_scheduled_prompt_beliefs`."""

    dry_run: bool
    scan: HostTurnScan
    candidates: list[tuple[str, str]] = field(
        default_factory=list[tuple[str, str]],
    )
    locked: list[str] = field(default_factory=list[str])
    other_evidence: list[str] = field(default_factory=list[str])
    retired: int = 0


def host_session_files(paths: Iterable[Path]) -> list[Path]:
    """Each file as given, and each directory's `*.jsonl` files, recursively.

    A directory is walked the way `aelf ingest-transcript --batch` walks
    one. The result is deduplicated and sorted.
    """
    out: set[Path] = set()
    for p in paths:
        if p.is_dir():
            out.update(q for q in p.rglob("*.jsonl") if q.is_file())
        else:
            out.add(p)
    return sorted(out)


def _queued_prompt_key(rec: dict[str, object]) -> TurnKey | None:
    """Turn key of a prompt the host queued, or None for a scheduled one.

    A prompt the user types while a turn runs reaches the host file only as
    an `attachment` record of type `queued_command`, with no `user` record.
    The transcript logger still writes it to `turns.jsonl`. The key is
    derived as for a `user` record holding the queued `prompt`.
    """
    att = rec.get("attachment")
    if not isinstance(att, dict):
        return None
    att_rec = cast(dict[str, object], att)
    if att_rec.get("type") != "queued_command":
        return None
    origin = att_rec.get("origin")
    if (
        isinstance(origin, dict)
        and cast(dict[str, object], origin).get("kind") == "scheduled"
    ):
        return None
    return user_turn_key({
        "type": "user",
        "sessionId": rec.get("sessionId"),
        "message": {"role": "user", "content": att_rec.get("prompt")},
    })


def _scan_host_session_file(
    path: Path,
    scan: HostTurnScan,
    flagged: set[TurnKey],
    unflagged: set[TurnKey],
) -> None:
    """Scan one host session JSONL file for flagged/unflagged user turn keys."""
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            if not raw.strip():
                continue
            try:
                obj = json.loads(raw)  # pyright: ignore[reportAny]
            except (json.JSONDecodeError, RecursionError):
                # A line nested past the decoder's limit is bad too.
                continue
            if not isinstance(obj, dict):
                continue
            rec = cast(dict[str, object], obj)
            if rec.get("type") == "attachment":
                queued = _queued_prompt_key(rec)
                if queued is not None:
                    unflagged.add(queued)
                continue
            if rec.get("type") != "user":
                continue
            key = user_turn_key(rec)
            if key is None:
                continue
            if is_scheduled_host_record(rec):
                scan.flagged_records += 1
                flagged.add(key)
            else:
                unflagged.add(key)


def scan_host_sessions(paths: Iterable[Path]) -> HostTurnScan:
    """Collect the flagged turn keys from host session JSONL files.

    A record counts as flagged when `is_scheduled_host_record` says so,
    the same test the transcript logger applies. A prompt the host queued
    counts as unflagged unless its origin is scheduled. A line that is not a
    JSON object is skipped. A file that cannot be read is listed in
    `unreadable` and skipped.
    """
    scan = HostTurnScan()
    flagged: set[TurnKey] = set()
    unflagged: set[TurnKey] = set()
    for path in host_session_files(paths):
        try:
            _scan_host_session_file(path, scan, flagged, unflagged)
        except OSError:
            scan.unreadable.append(str(path))
            continue
        scan.files_read += 1
    scan.ambiguous = flagged & unflagged
    scan.flagged = flagged - unflagged
    return scan


def _select(
    store: "MemoryStore", flagged: set[TurnKey],
) -> tuple[list[tuple[str, str]], list[str], list[str]]:
    """Active beliefs whose every deriving row is flagged.

    Returns the candidates, then the ids kept because they are locked,
    then the ids kept because evidence outside `ingest_log` backs them.
    """
    every_row_flagged: dict[str, bool] = {}
    for bid, sid, sha in store.list_ingest_turn_derivations():
        hit = sid is not None and sha is not None and (sid, sha) in flagged
        every_row_flagged[bid] = every_row_flagged.get(bid, True) and hit
    return split_by_evidence(
        store, (b for b, ok in every_row_flagged.items() if ok),
    )


def split_by_evidence(
    store: "MemoryStore", ids: Iterable[str],
) -> tuple[list[tuple[str, str]], list[str], list[str]]:
    """Split active beliefs among `ids` by the evidence outside `ingest_log`.

    Returns `(id, content)` for each one a retire pass may take, then the
    ids kept because they are locked, then the ids kept because evidence
    outside `ingest_log` backs them, each in id order. An id with no active
    belief is in none of them. #1877 shares the rule.
    """
    corroborated_elsewhere = store.list_beliefs_corroborated_outside(
        CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
    )
    user_affirmed = store.list_beliefs_with_positive_feedback(
        exclude_sources=AUTOMATIC_FEEDBACK_SOURCES,
        exclude_prefixes=AUTOMATIC_FEEDBACK_SOURCE_PREFIXES,
    )
    candidates: list[tuple[str, str]] = []
    locked: list[str] = []
    other_evidence: list[str] = []
    for bid in sorted(set(ids)):
        belief = store.get_belief(bid)
        if belief is None:
            continue
        if belief.lock_level == LOCK_USER:
            locked.append(bid)
            continue
        if (
            belief.origin != ORIGIN_USER_TRANSCRIPT
            # A `keep` verdict in `aelf review` sets only this column.
            or belief.last_confirmed_at is not None
            or bid in corroborated_elsewhere
            or bid in user_affirmed
        ):
            other_evidence.append(bid)
            continue
        candidates.append((bid, belief.content))
    return candidates, locked, other_evidence


def retire_scheduled_prompt_beliefs(
    store: "MemoryStore", paths: Iterable[Path], *, dry_run: bool = True,
) -> ScheduledPromptReport:
    """List, and with `dry_run=False` retire, beliefs only scheduled turns made.

    Retiring sets `valid_to`, so `aelf restore <id>` undoes it. Each
    retired belief gets one `feedback_history` row at valence 0.0 under
    `FEEDBACK_SOURCE_SCHEDULED_PROMPT_RETIRE`, in the same transaction
    (#2019). The dry run writes nothing.
    """
    scan = scan_host_sessions(paths)
    report = ScheduledPromptReport(dry_run=dry_run, scan=scan)
    if not scan.flagged:
        return report
    if dry_run:
        report.candidates, report.locked, report.other_evidence = _select(
            store, scan.flagged,
        )
        return report
    with store.transaction(immediate=True):
        report.candidates, report.locked, report.other_evidence = _select(
            store, scan.flagged,
        )
        for bid, _ in report.candidates:
            store.retire_belief_with_feedback(
                bid, FEEDBACK_SOURCE_SCHEDULED_PROMPT_RETIRE,
            )
    report.retired = len(report.candidates)
    return report


def format_scheduled_prompt_report(report: ScheduledPromptReport) -> str:
    """Human-readable rendering of `retire_scheduled_prompt_beliefs`."""
    scan = report.scan
    lines = [
        f"host session files read: {scan.files_read}",
        f"scheduled or meta user records: {scan.flagged_records} "
        f"({len(scan.flagged)} turn(s); {len(scan.ambiguous)} skipped "
        "because a typed record in the same session has the same text)",
    ]
    for path in scan.unreadable:
        lines.append(f"unreadable, skipped: {path}")
    verb = "would retire" if report.dry_run else "retired"
    lines.append(
        f"beliefs derived only from those turns: {len(report.candidates)}"
    )
    for bid, content in report.candidates:
        lines.append(f"  {verb} {bid}  {content.strip()[:72]}")
    if report.locked:
        lines.append(f"locked, kept: {len(report.locked)}")
        for bid in report.locked:
            lines.append(f"  {bid}")
    if report.other_evidence:
        lines.append(
            "promoted, confirmed, restored, kept in review or "
            "corroborated by another source, kept: "
            f"{len(report.other_evidence)}"
        )
        for bid in report.other_evidence:
            lines.append(f"  {bid}")
    if report.dry_run:
        if report.candidates:
            lines.append(
                "dry run: re-run with --apply to retire them "
                "(`aelf restore <id>` undoes one)."
            )
        else:
            lines.append("nothing to do.")
    else:
        lines.append(f"retired {report.retired} belief(s).")
    return "\n".join(lines)
