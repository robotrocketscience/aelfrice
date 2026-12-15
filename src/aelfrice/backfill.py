"""Backfill relabeling for stored beliefs (IB-07, #2031).

Picks a random batch of active, unlocked, non-speculative beliefs,
relabels each, sends every disagreement between the stored label and the
new label to a second independent label, and escalates unresolved
disagreements to the user. Locked and speculative beliefs are never
selected and never relabeled.
"""
from __future__ import annotations

import random
import secrets
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from aelfrice.classification_core import classify_sentence
from aelfrice.models import (
    BELIEF_CORRECTION,
    BELIEF_FACTUAL,
    BELIEF_PREFERENCE,
    BELIEF_REQUIREMENT,
    BELIEF_SPECULATIVE,
    LOCK_NONE,
)

if TYPE_CHECKING:
    from aelfrice.store import MemoryStore

BACKFILL_DEFAULT_BATCH: Final[int] = 50
BACKFILL_VALID_TYPES: Final[frozenset[str]] = frozenset({
    BELIEF_FACTUAL,
    BELIEF_CORRECTION,
    BELIEF_PREFERENCE,
    BELIEF_REQUIREMENT,
})


@dataclass(frozen=True)
class BackfillCandidate:
    """One unlocked active belief sampled for backfill relabeling."""

    id: str
    text: str
    current_type: str


@dataclass(frozen=True)
class BackfillLabel:
    """One label assignment (first pass or second pass) for a belief."""

    id: str
    belief_type: str


@dataclass(frozen=True)
class BackfillDisagreement:
    """A belief whose new label disagrees with its stored type."""

    id: str
    text: str
    old_type: str
    new_type: str


@dataclass(frozen=True)
class BackfillEscalation:
    """A belief whose first and second new labels disagreed, for user review."""

    id: str
    text: str
    old_type: str
    first_type: str
    second_type: str


@dataclass(frozen=True)
class BackfillResult:
    """Outcome of a backfill relabeling pass."""

    batch_size: int
    agreed: int
    relabeled: int
    pending_second_label: int
    escalated: int
    skipped_locked: int
    skipped_speculative: int
    skipped_missing: int
    dry_run: bool
    disagreements: tuple[BackfillDisagreement, ...]
    escalations: tuple[BackfillEscalation, ...]
    relabeled_ids: tuple[str, ...]


LabelFn = Callable[[Sequence[BackfillCandidate]], Sequence[BackfillLabel]]
SecondLabelFn = Callable[[Sequence[BackfillDisagreement]], Sequence[BackfillLabel]]


def select_backfill_batch(
    store: MemoryStore,
    *,
    batch_size: int = BACKFILL_DEFAULT_BATCH,
    rng: random.Random | None = None,
) -> list[BackfillCandidate]:
    """Select a random batch of up to ``batch_size`` eligible beliefs.

    Locked beliefs (``lock_level != 'none'``), retired beliefs, and
    speculative beliefs (``type == 'speculative'``) are never returned.
    When fewer than ``batch_size`` eligible beliefs exist, every
    eligible belief is returned in random order.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")
    eligible = store.list_unlocked_active_beliefs()
    if not eligible:
        return []
    sampler = rng if rng is not None else secrets.SystemRandom()
    chosen = sampler.sample(eligible, min(batch_size, len(eligible)))
    return [
        BackfillCandidate(id=b.id, text=b.content, current_type=b.type)
        for b in chosen
    ]


def relabel_with_classifier(
    candidates: Sequence[BackfillCandidate],
) -> list[BackfillLabel]:
    """Deterministically relabel candidates with the local rule classifier."""
    return [
        BackfillLabel(
            id=c.id,
            belief_type=classify_sentence(c.text, source="backfill").belief_type,
        )
        for c in candidates
    ]


def _validate_labels(
    labels: Sequence[BackfillLabel], *, role: str
) -> dict[str, str]:
    seen: dict[str, str] = {}
    for item in labels:
        if item.belief_type not in BACKFILL_VALID_TYPES:
            raise ValueError(
                f"unknown {role} belief_type {item.belief_type!r} for {item.id}; "
                f"must be one of {sorted(BACKFILL_VALID_TYPES)}"
            )
        if item.id in seen:
            raise ValueError(f"duplicate {role} label for belief {item.id!r}")
        seen[item.id] = item.belief_type
    return seen


def find_disagreements(
    store: MemoryStore,
    first_labels: Sequence[BackfillLabel],
) -> tuple[list[BackfillDisagreement], int, int, int, int]:
    """Compare first-pass labels against stored unlocked active beliefs.

    Returns ``(disagreements, agreed, skipped_locked, skipped_speculative,
    skipped_missing)``. Locked and speculative beliefs are always skipped
    and never enter ``disagreements``.
    """
    _validate_labels(first_labels, role="first-pass")
    disagreements: list[BackfillDisagreement] = []
    agreed = 0
    skipped_locked = 0
    skipped_speculative = 0
    skipped_missing = 0
    for lbl in first_labels:
        belief = store.get_belief(lbl.id, include_retired=False)
        if belief is None:
            skipped_missing += 1
            continue
        if belief.lock_level != LOCK_NONE:
            skipped_locked += 1
            continue
        if belief.type == BELIEF_SPECULATIVE:
            skipped_speculative += 1
            continue
        if lbl.belief_type == belief.type:
            agreed += 1
            continue
        disagreements.append(
            BackfillDisagreement(
                id=belief.id,
                text=belief.content,
                old_type=belief.type,
                new_type=lbl.belief_type,
            )
        )
    return disagreements, agreed, skipped_locked, skipped_speculative, skipped_missing


def _apply_disagreements(
    store: MemoryStore,
    batch_size: int,
    disagreements: list[BackfillDisagreement],
    agreed: int,
    skipped_locked: int,
    skipped_speculative: int,
    skipped_missing: int,
    second_labels: Sequence[BackfillLabel] | None,
    *,
    dry_run: bool,
) -> BackfillResult:
    second_by_id = (
        _validate_labels(second_labels, role="second-pass")
        if second_labels is not None
        else {}
    )
    relabeled = 0
    pending_second_label = 0
    escalations: list[BackfillEscalation] = []
    relabeled_ids: list[str] = []

    for d in disagreements:
        second = second_by_id.get(d.id)
        if second is None:
            pending_second_label += 1
            continue
        if second == d.new_type:
            if dry_run:
                relabeled += 1
                relabeled_ids.append(d.id)
            elif store.relabel_belief_type(d.id, second):
                relabeled += 1
                relabeled_ids.append(d.id)
            else:
                current = store.get_belief(d.id, include_retired=False)
                if current is None:
                    skipped_missing += 1
                elif current.type == BELIEF_SPECULATIVE:
                    skipped_speculative += 1
                else:
                    skipped_locked += 1
            continue
        escalations.append(
            BackfillEscalation(
                id=d.id,
                text=d.text,
                old_type=d.old_type,
                first_type=d.new_type,
                second_type=second,
            )
        )

    return BackfillResult(
        batch_size=batch_size,
        agreed=agreed,
        relabeled=relabeled,
        pending_second_label=pending_second_label,
        escalated=len(escalations),
        skipped_locked=skipped_locked,
        skipped_speculative=skipped_speculative,
        skipped_missing=skipped_missing,
        dry_run=dry_run,
        disagreements=tuple(disagreements),
        escalations=tuple(escalations),
        relabeled_ids=tuple(relabeled_ids),
    )


def apply_backfill_labels(
    store: MemoryStore,
    first_labels: Sequence[BackfillLabel],
    second_labels: Sequence[BackfillLabel] | None = None,
    *,
    dry_run: bool = False,
) -> BackfillResult:
    """Apply first-pass and optional second-pass backfill labels.

    - Locked and speculative beliefs are never relabeled.
    - Beliefs whose first-pass label matches the stored type stay unchanged.
    - Disagreements without a second label stay pending (not relabeled).
    - Disagreements whose second label matches the first new label are
      relabeled to that new type (unless ``dry_run=True``).
    - Disagreements whose second label differs from the first new label are
      escalated to the user without modifying the stored type.
    """
    (
        disagreements,
        agreed,
        skipped_locked,
        skipped_speculative,
        skipped_missing,
    ) = find_disagreements(store, first_labels)
    return _apply_disagreements(
        store,
        len(first_labels),
        disagreements,
        agreed,
        skipped_locked,
        skipped_speculative,
        skipped_missing,
        second_labels,
        dry_run=dry_run,
    )


def run_backfill(
    store: MemoryStore,
    *,
    batch_size: int = BACKFILL_DEFAULT_BATCH,
    rng: random.Random | None = None,
    labeler: LabelFn | None = None,
    second_labeler: SecondLabelFn | None = None,
    dry_run: bool = False,
) -> BackfillResult:
    """Select a random batch, relabel each item, and route disagreements.

    When ``second_labeler`` is supplied and disagreements exist, every
    disagreement is sent to ``second_labeler`` before any relabel writes.
    """
    candidates = select_backfill_batch(store, batch_size=batch_size, rng=rng)
    first_fn = labeler if labeler is not None else relabel_with_classifier
    first_labels = list(first_fn(candidates))
    (
        disagreements,
        agreed,
        skipped_locked,
        skipped_speculative,
        skipped_missing,
    ) = find_disagreements(store, first_labels)
    second_labels: Sequence[BackfillLabel] | None = None
    if disagreements and second_labeler is not None:
        second_labels = list(second_labeler(disagreements))
    return _apply_disagreements(
        store,
        len(first_labels),
        disagreements,
        agreed,
        skipped_locked,
        skipped_speculative,
        skipped_missing,
        second_labels,
        dry_run=dry_run,
    )
