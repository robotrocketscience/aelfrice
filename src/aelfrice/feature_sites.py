"""Shared helpers for the feature-counter sites in hooks and shared code.

A leaf module on purpose: it imports only the standard library, and only
the begin functions (`begin_hook`, `begin_payload_hook`) and
`helper_finished` import `aelfrice.feature_counters`. Code that isn't counter code, such
as retrieval or the feedback lanes, calls these helpers on every run, and
when the process began no counter run they cost one `sys.modules` lookup
and write nothing. The counter module is loaded only by a hook's or
helper's entry point, after it has read its start time.

Each caller reads its start time before calling one of those, and calls
it only from its console or child entry point.

Every helper is fail-soft: an error in counter code drops the line and
the caller goes on, so a hook's output never depends on its counters.

Step tags (K01 only): while the prompt hook collects them, retrieval and
the hook's own steps record which steps added or moved each belief
(`tag`) and which steps changed the rendered block (`block_step`). The
prompt hook writes them into its `hook_audit.jsonl` row as each belief
record's `steps` list and the row's `block_steps` list. Collection starts
only when the run writes K01's rows, so with C01 off the row is the same
as before the build.
"""
from __future__ import annotations

import sys
import time
from collections.abc import Generator, Iterable, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Final

_COUNTERS_MODULE: Final[str] = "aelfrice.feature_counters"

BELIEF_STEPS_KEY: Final[str] = "steps"
"""The key of a belief record's step tags in the prompt hook's audit row."""

BLOCK_STEPS_KEY: Final[str] = "block_steps"
"""The key of the audit row's list of steps that changed the block."""

_TAG_ROW: Final[str] = "H01"
"""A K01 row; tags are collected only while the run writes it (C01 on)."""

_tags: dict[str, set[str]] | None = None
_block: set[str] | None = None


def _begin(stage: str, *, started: float, start: Path | None = None) -> bool:
    """Begin a hook run; the counter module is imported here, after `started`,
    and resolves the store itself, so the lookup counts as counter code."""
    try:
        from aelfrice import feature_counters as fc  # noqa: PLC0415

        fc.begin_hook_run(stage, started=started, store_path=None, start=start)
    except Exception:
        return False
    return True


def begin_hook(stage: str, *, started: float) -> bool:
    """Begin a hook run (K01, K03, K04, K09); `started` read by the caller."""
    return _begin(stage, started=started)


def begin_payload_hook(stage: str, payload: Mapping[str, object]) -> bool:
    """Begin a fast-path hook's counter run (K02, K05 to K08). Fail-soft.

    The counter module finds the store from the payload's `cwd`, with no
    `db_paths` or `session_ring` import, to keep the fast path fast. The clock
    starts here, before the counter module's first import. Returns True
    when a run began.
    """
    cwd = payload.get("cwd")
    start = Path(cwd) if isinstance(cwd, str) and cwd else None
    return _begin(stage, started=time.perf_counter(), start=start)


def helper_finished(helper: str, row: str, store_path: Path | None,
                    *, started: float, **extra: object) -> None:
    """Write a K11 helper's `finished` line for `row`, then end the run.

    `helper` names a `feature_counters` constant (`HELPER_SIDECAR_WARM`,
    `HELPER_CORE_GATE`). `store_path` None lets the counter module look
    the store up. The row follows the starting hook's setting, which the
    counter module reads. Fail-soft.
    """
    try:
        from aelfrice import feature_counters as fc  # noqa: PLC0415

        run = fc.begin_helper_run(getattr(fc, helper), started=started, store_path=store_path)
        run.finished(row, **extra)
        run.finish()
    except Exception:  # noqa: S110 - fail-soft: helper counters never affect exit code
        pass


HELPER_FLAG: Final[str] = "--counters-helper"
"""`feature_counters.HELPER_FLAG`, readable without importing that module."""


def current_run() -> Any | None:
    """The process's counter run, or None when it began none."""
    fc = sys.modules.get(_COUNTERS_MODULE)
    if fc is None:
        return None
    try:
        return fc.current_run()
    except Exception:
        return None


@contextmanager
def _span(run: Any) -> Generator[None]:
    """Time the block as counter code when the run can; never raise."""
    try:
        cm = run.span()
        cm.__enter__()
    except Exception:
        yield
        return
    try:
        yield
    finally:
        try:
            cm.__exit__(None, None, None)
        except Exception:  # noqa: S110 - fail-soft: timing teardown never raises into hook code
            pass


@contextmanager
def counting() -> Generator[None]:
    """Time the block as counter code: a switch read only a counter needs."""
    run = current_run()
    if run is None:
        yield
        return
    with _span(run):
        yield


def record(row: str, event: str = "ran", *, once: bool = False, **extra: object) -> bool:
    """Write one counters-log line for `row` when this run may write it.

    The caller check (does this run own the row, is its setting on) is
    `run.writes(row)`, timed as counter code. Returns True when a line
    was written or buffered.
    """
    run = current_run()
    if run is None:
        return False
    try:
        with _span(run):
            if not run.writes(row):
                return False
            return bool(run.record(row, event, once=once, **extra))
    except Exception:
        return False


def record_check(row: str) -> bool:
    """True when this run may write `row`'s lines: the caller check alone."""
    run = current_run()
    if run is None:
        return False
    try:
        with _span(run):
            return bool(run.writes(row))
    except Exception:
        return False


def ran(row: str, *, once: bool = False, **extra: object) -> bool:
    """`record(row, "ran")`."""
    return record(row, "ran", once=once, **extra)


def step_ran(row: str) -> bool:
    """A step row's ran line: at most one per run, however many times
    the run's retrievals reach the step's check."""
    return record(row, "ran", once=True)


def delivered(row: str, *, once: bool = False) -> bool:
    """`record(row, "delivered")`."""
    return record(row, "delivered", once=once)


def first_delivery(row: str) -> bool:
    """`record(row, "first_delivery")`, with every write to the row's log."""
    return record(row, "first_delivery")


def flush() -> None:
    """Write buffered lines now, before a helper starts."""
    run = current_run()
    if run is None:
        return
    try:
        run.flush()
    except Exception:  # noqa: S110 - fail-soft: counter flush errors never reach hook callers
        pass


def join_store() -> None:
    """Join the store list once the hook has opened its store read-write."""
    run = current_run()
    if run is None:
        return
    try:
        run.join_store()
    except Exception:  # noqa: S110 - fail-soft: store-list registration never raises into hook code
        pass


def finish() -> None:
    """Flush and write the timing line. Idempotent."""
    run = current_run()
    if run is None:
        return
    try:
        run.finish()
    except Exception:  # noqa: S110 - fail-soft: counter finish errors never change hook exit codes
        pass


# ---------------------------------------------------------------------------
# Step tags and the block-level field (K01)
# ---------------------------------------------------------------------------


def begin_tags() -> bool:
    """Start collecting step tags for the prompt hook's main retrieval.

    Starts only while the run writes K01's rows. Returns whether
    collection is on.
    """
    global _tags, _block
    run = current_run()
    if run is None:
        _tags = None
        _block = None
        return False
    try:
        with _span(run):
            on = bool(run.writes(_TAG_ROW))
    except Exception:
        on = False
    _tags = {} if on else None
    _block = set() if on else None
    return on


def reset_belief_tags() -> None:
    """Drop the belief tags collected so far and keep collecting.

    The prompt hook calls it before its main retrieval, so tags from the
    fire's earlier retrievals don't land on the row's beliefs. The
    block-level field is kept.
    """
    if _tags is not None:
        _tags.clear()


def end_tags() -> None:
    """Stop collecting and drop what was collected."""
    global _tags, _block
    _tags = None
    _block = None


def collecting() -> bool:
    """True while step tags are being collected."""
    return _tags is not None


def tag_ids(row: str, ids: Iterable[str]) -> None:
    """Tag each belief id with `row`: the step added or moved it."""
    tags = _tags
    if tags is None:
        return
    run = current_run()
    if run is None:
        return
    try:
        with _span(run):
            for bid in ids:
                tags.setdefault(bid, set()).add(row)
    except Exception:
        return


def tag(row: str, beliefs: Iterable[Any]) -> None:
    """Tag each belief (anything with an `id`) with `row`."""
    if _tags is None:
        return
    try:
        ids = (b.id for b in beliefs)
    except Exception:
        return
    tag_ids(row, ids)


def block_step(row: str) -> None:
    """Record that step `row` changed the rendered block."""
    block = _block
    if block is None:
        return
    try:
        block.add(row)
    except Exception:
        return


def belief_steps(belief_id: str) -> list[str] | None:
    """The sorted step tags for one belief, or None when not collecting."""
    tags = _tags
    if tags is None:
        return None
    return sorted(tags.get(belief_id, ()))


def block_steps() -> list[str] | None:
    """The sorted block-level field, or None when not collecting."""
    block = _block
    if block is None:
        return None
    return sorted(block)
