"""Per-session belief-injection dedup ring (#740).

Tracks the belief IDs that have already been injected into the agent's
prompt context during the current session, so subsequent
``PreToolUse`` search-tool and Bash hook fires can suppress redundant
re-injection of beliefs the agent has already seen.

Persistence: a single JSON file at
``<git-common-dir>/aelfrice/session_injected_ids.json`` (sibling of
``memory.db`` and ``session_first_prompt.json``). Bounded rolling window
(default 200 IDs, FIFO eviction) keyed by ``session_id`` — a new session
wipes the ring entirely.

Locked beliefs are exempt: they are tagged on insertion and always count
as ``new`` when filtering so the session-start guarantee (locked beliefs
re-ship on every fire) is preserved.

Concurrency: read-modify-write of the JSON file is serialized by an
exclusive advisory lock on a sibling ``.session-ring.lock``
file. Multiple hook processes (UPS + PreToolUse) can fire near
simultaneously; the lock keeps appends from clobbering each other. The
critical section is tiny (parse JSON, append, atomic write) so no
timeout is needed.

All public functions are fail-soft: filesystem, JSON, or lock errors
return a no-op result and never raise. The injection lane is not
allowed to break the hook.
"""

from __future__ import annotations

import errno
import json
import os
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Callable, Iterable, Iterator
from typing import IO, Any, Final, cast

from aelfrice.db_paths import db_path
from aelfrice.file_lock import (
    lock_exclusive,
    try_lock_exclusive,
    unlock,
)

SESSION_RING_FILENAME: Final[str] = "session_injected_ids.json"
"""Sentinel filename; sibling of ``memory.db``."""

SESSION_RING_LOCK_FILENAME: Final[str] = ".session-ring.lock"
"""Advisory-lock filename; sibling of the sentinel."""

DEFAULT_RING_MAX: Final[int] = 200
"""Default rolling-window cap. Override via ``AELFRICE_INJECTION_RING_MAX``.

Sized so a heavy turn (1 UPS + 5 Grep + 3 Bash-search) emitting up to
~12 beliefs each comfortably fits a multi-turn dedup window without
evicting beliefs from earlier turns the agent may still be reasoning
about.
"""

RING_MAX_ENV: Final[str] = "AELFRICE_INJECTION_RING_MAX"
"""Env var overriding the rolling-window cap. Must parse as a positive int."""

BASH_STATE_MAX_SESSIONS: Final[int] = 8
"""How many sessions' Bash fire-cap records the ring file keeps (#1522).

The dedup ring proper is one record per repo: a fire from a second
session rewrites it wholesale. The Bash fire counters cannot live in
that record, because every git worktree of a repo shares one ring file
and the operator's normal configuration is several concurrent sessions
against it — a single fire from a neighbour would zero the count and
hand the first session an unbounded budget. They live in a separate
per-session map that survives a session switch, bounded here so the
file cannot grow without limit across a machine's lifetime. Eight
covers the concurrent-session width with room to spare, at 99 JSON
bytes an entry for a UUID session id and 789 bytes for a full
eight-entry map — ``scripts/bash_fire_cap_latency.py bytes`` re-derives
both from the file this module writes. The least recently touched entry
is evicted first, and evicting a live session's entry costs it one turn
of a reset cap, never a wrong suppression.
"""


def _resolve_ring_max() -> int:
    raw = os.environ.get(RING_MAX_ENV, "").strip()
    if not raw:
        return DEFAULT_RING_MAX
    try:
        n = int(raw)
    except ValueError:
        return DEFAULT_RING_MAX
    if n < 1:
        return DEFAULT_RING_MAX
    return n


@dataclass(frozen=True)
class RingFilterResult:
    """Outcome of :func:`filter_against_ring`.

    Attributes:
        new_beliefs: Beliefs not present in the ring (or locked — locked
            beliefs always pass through as ``new`` to preserve the
            session-start guarantee).
        recent_ids: IDs of the input beliefs that are already in the
            ring and not locked. Surface for "N more matches already in
            context" callouts.
        latest_fire_idx: The largest ``fire_idx`` among ``recent_ids`` in
            the ring, or -1 when ``recent_ids`` is empty. Lets emitters
            point at "injected at turn N".
    """

    new_beliefs: list[Any]
    recent_ids: list[str]
    latest_fire_idx: int


def _session_ring_path() -> Path | None:
    """Return the ring sentinel path, or ``None`` for in-memory DBs."""
    try:
        p = db_path()
    except Exception:
        return None
    if str(p) == ":memory:":
        return None
    return p.parent / SESSION_RING_FILENAME


def _session_ring_lock_path(ring_path: Path) -> Path:
    return ring_path.parent / SESSION_RING_LOCK_FILENAME


def _read_ring_unlocked(ring_path: Path) -> dict[str, Any]:
    """Parse the ring file. Returns an empty dict on missing / malformed."""
    if not ring_path.exists():
        return {}
    try:
        data = json.loads(ring_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    if not isinstance(data, dict):
        return {}
    return data


def _atomic_write(ring_path: Path, payload: str) -> None:
    """Tempfile + ``os.replace`` write. Caller holds the advisory lock."""
    ring_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=ring_path.name + ".",
        suffix=".tmp",
        dir=str(ring_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, ring_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _open_lock(lock_path: Path) -> int:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    return os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)


# #1161. Poll interval for the bounded-wait lock. Small enough that a
# handoff between two cooperating processes is not perceptible, large
# enough not to spin. `flock` has no portable timed variant, and the
# SIGALRM alternative is not usable off the main thread.
_LOCK_POLL_SECONDS: Final[float] = 0.02


def _flock_until(lock_fd: int, *, timeout: float, lock_path: Path) -> None:
    """Take ``LOCK_EX`` on `lock_fd`, or raise after `timeout` seconds.

    Polls with ``LOCK_NB``. Always attempts at least one acquisition, so
    a non-positive `timeout` degrades to a single try rather than to an
    unconditional failure.
    """
    deadline = time.monotonic() + max(timeout, 0.0)
    while True:
        try:
            try_lock_exclusive(lock_fd)
            return
        except OSError as err:
            if err.errno not in (errno.EACCES, errno.EAGAIN):
                # Not contention — locking is unsupported here. Let the
                # caller's OSError handler take the unlocked path.
                raise
            if time.monotonic() >= deadline:
                raise FileLockTimeout(
                    f"could not acquire {lock_path} within {timeout}s"
                ) from err
            time.sleep(_LOCK_POLL_SECONDS)


class FileLockTimeout(TimeoutError):
    """Raised when ``exclusive_file_lock`` cannot acquire within `timeout`.

    #1161. Distinct from the unlocked fall-through that an ``OSError``
    triggers: an ``OSError`` means advisory locking is unavailable on
    this filesystem and there is nothing to wait for, whereas a timeout
    means another process holds the lock right now and proceeding would
    perform exactly the unserialised read-modify-write the lock exists
    to prevent. Callers that can defer (a hook, a best-effort merge)
    should skip; callers that cannot should report and let the user
    retry.
    """


@contextmanager
def exclusive_file_lock(
    target_path: Path, *, timeout: float | None = None
) -> Iterator[None]:
    """Advisory ``LOCK_EX`` serialising a sibling-file read-modify-write
    across processes, held for the duration of the ``with`` block.

    `timeout` (#1161) bounds the wait, in seconds. The default ``None``
    blocks indefinitely, which is the pre-#1161 behaviour and remains
    correct for the short ring/telemetry appends this helper was written
    for. A positive value polls with ``LOCK_NB`` until the deadline and
    then raises `FileLockTimeout` — required on any path with a latency
    contract, since an interactive command or a hook must not stall
    behind another process's lock for an unbounded time.

    The lock is taken on a sibling ``<target>.lock`` file (never on the
    target itself, so the target can be atomically replaced underneath
    it). Exposed for callers outside the session ring — the telemetry
    JSONL appenders in ``hook`` and ``hook_search_tool`` perform the same
    read-all → rewrite pattern and share the same lost-update race that
    this lock closes for the ring (#1145).

    Fail-soft: if the lock cannot be acquired (advisory locking unsupported
    on the backing filesystem, or absent entirely — see
    ``file_lock.HAVE_ADVISORY_LOCKS``), the block still runs unlocked rather
    than drop the caller's write — matching the best-effort contract of the
    surfaces that use it.
    """
    lock_path = target_path.with_name(target_path.name + ".lock")
    lock_fd: int | None = None
    try:
        lock_fd = _open_lock(lock_path)
        if timeout is None:
            lock_exclusive(lock_fd)
        else:
            _flock_until(lock_fd, timeout=timeout, lock_path=lock_path)
    except FileLockTimeout:
        if lock_fd is not None:
            try:
                os.close(lock_fd)
            except OSError:
                # Best-effort close on the timeout path; the fd is
                # unlocked either way and the process is about to
                # surface the timeout to its caller.
                pass
        raise
    except OSError:
        # Unlocked fall-through: a best-effort writer must not lose its
        # record just because the lock file could not be taken.
        pass
    try:
        yield
    finally:
        if lock_fd is not None:
            try:
                unlock(lock_fd)
            except OSError:
                # Best-effort unlock: closing the fd below releases the
                # lock regardless, so a failed explicit unlock is moot.
                pass
            try:
                os.close(lock_fd)
            except OSError:
                # Best-effort close on teardown; nothing actionable if
                # the fd is already gone.
                pass


def _coerce_counter(value: Any) -> int:
    """Return ``value`` when it is a non-negative int, else 0.

    `bool` is excluded explicitly: it is an `int` subclass, and a ring
    field that arrived as `true` must read as the default 0, not as 1.
    """
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        return 0
    return value


_EMPTY_BASH_ENTRY: Final[dict[str, int]] = {
    "turn_id": 0, "fires": 0, "fires_turn_id": 0, "seq": 0,
}
"""Defaults for a session with no Bash fire-cap record yet (#1522).

Copied, never mutated in place — callers do ``dict(bash.get(sid,
_EMPTY_BASH_ENTRY))``.
"""


def _normalize_bash_state(raw: Any) -> dict[str, dict[str, int]]:
    """Return the per-session Bash fire-cap map, coerced and bounded (#1522).

    Shape: ``{session_id: {"turn_id", "fires", "fires_turn_id", "seq"}}``.
    Anything that is not a str -> dict entry is dropped, every counter
    is coerced through :func:`_coerce_counter`, and the map is trimmed
    to :data:`BASH_STATE_MAX_SESSIONS` least-recently-touched-first so a
    hand-edited or hostile ring file cannot make it unbounded.

    Deliberately *not* keyed off the ring's ``session_id``: this map
    outlives the session switch that resets the dedup ring, which is
    the whole point of holding the counters here rather than beside it.
    """
    if not isinstance(raw, dict):
        return {}
    clean: dict[str, dict[str, int]] = {}
    for sid, entry in cast("dict[Any, Any]", raw).items():
        if not isinstance(sid, str) or not sid or not isinstance(entry, dict):
            continue
        fields = cast("dict[Any, Any]", entry)
        clean[sid] = {
            "turn_id": _coerce_counter(fields.get("turn_id")),
            "fires": _coerce_counter(fields.get("fires")),
            "fires_turn_id": _coerce_counter(fields.get("fires_turn_id")),
            "seq": _coerce_counter(fields.get("seq")),
        }
    _evict_bash_state(clean)
    return clean


def _evict_lru_by_seq(entries: dict[str, Any]) -> None:
    """Trim a per-session map to :data:`BASH_STATE_MAX_SESSIONS` entries."""
    for _ in range(len(entries)):
        if len(entries) <= BASH_STATE_MAX_SESSIONS:
            return
        victim = min(
            entries,
            key=lambda s: (
                int(cast("dict[str, Any]", entries[s]).get("seq", 0)),
                s,
            ),
        )
        del entries[victim]


def _evict_bash_state(bash: dict[str, dict[str, int]]) -> None:
    """Trim `bash` to :data:`BASH_STATE_MAX_SESSIONS` entries in place.

    Lowest ``seq`` (least recently touched) goes first, ties broken on
    session_id so the outcome is deterministic. Bounded by the map size
    rather than looping on the predicate alone.
    """
    _evict_lru_by_seq(cast("dict[str, Any]", bash))


def _touch_bash_entry(
    bash: dict[str, dict[str, int]], session_id: str, entry: dict[str, int],
) -> None:
    """Store `entry` under `session_id` as the most recently touched.

    ``seq`` is one past the largest in the map, so the freshly written
    entry is never the eviction victim.
    """
    entry["seq"] = max((e["seq"] for e in bash.values()), default=0) + 1
    bash[session_id] = entry
    _evict_bash_state(bash)


_SEARCH_FIRST_MAX_IDS: Final[int] = 200
_SEARCH_FIRST_MAX_RETRY_KEYS: Final[int] = 64


def _empty_search_first_entry() -> dict[str, Any]:
    return {
        "prompt_key": "",
        "prompt_text_key": "",
        "seen_ids": [],
        "retry_keys": [],
        "invocation_num": None,
        "needs_reinject": False,
        "seq": 0,
    }


def _dedup_str_list(raw: Any, cap: int) -> list[str]:
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in cast("list[Any]", raw):
        if isinstance(item, str) and item and item not in seen:
            seen.add(item)
            out.append(item)
    return out[-cap:] if len(out) > cap else out


def _normalize_search_first_state(raw: Any) -> dict[str, dict[str, Any]]:
    """Return the per-session search-first retry & prompt-dedup map (#2135).

    Keyed by ``session_id`` so co-tenant sessions sharing a ring file do
    not wipe each other's retry keys or current-prompt seen IDs.
    """
    if not isinstance(raw, dict):
        return {}
    clean: dict[str, dict[str, Any]] = {}
    for sid, entry in cast("dict[Any, Any]", raw).items():
        if not isinstance(sid, str) or not sid or not isinstance(entry, dict):
            continue
        fields = cast("dict[Any, Any]", entry)
        pk = fields.get("prompt_key")
        text_key = fields.get("prompt_text_key", pk)
        inv = fields.get("invocation_num")
        inv_num = (
            inv
            if isinstance(inv, int) and not isinstance(inv, bool) and inv >= 0
            else None
        )
        clean[sid] = {
            "prompt_key": pk if isinstance(pk, str) else "",
            "prompt_text_key": text_key if isinstance(text_key, str) else "",
            "seen_ids": _dedup_str_list(fields.get("seen_ids"), _SEARCH_FIRST_MAX_IDS),
            "retry_keys": _dedup_str_list(
                fields.get("retry_keys"), _SEARCH_FIRST_MAX_RETRY_KEYS,
            ),
            "invocation_num": inv_num,
            "needs_reinject": fields.get("needs_reinject") is True,
            "seq": _coerce_counter(fields.get("seq")),
        }
    _evict_lru_by_seq(cast("dict[str, Any]", clean))
    return clean


def _touch_search_first_entry(
    state: dict[str, dict[str, Any]], session_id: str, entry: dict[str, Any],
) -> None:
    entry["seq"] = max((int(e.get("seq", 0)) for e in state.values()), default=0) + 1
    state[session_id] = entry
    _evict_lru_by_seq(cast("dict[str, Any]", state))


def _normalize_for_session(
    data: dict[str, Any], session_id: str, ring_max: int
) -> dict[str, Any]:
    """Return ``data`` shaped for ``session_id``.

    If the stored ``session_id`` differs (or is missing), start a fresh
    ring. Otherwise normalize the existing ring shape (clamp ring_max,
    coerce missing fields, trim oversize).

    P3 cadence state (#876): ``bytes_at_last_fire`` and
    ``classifications`` are optional slots used by p3_velocity and
    p3_substantive respectively. Pre-#876 ring files lack these fields;
    we default them on read so backward-compat is automatic — no
    schema migration needed.
    """
    raw = data if isinstance(data, dict) else {}
    stored_sid = raw.get("session_id")
    # #1522: the Bash fire-cap map is read once, before the session
    # comparison below, because it is the one field a session switch
    # must NOT wipe. Every worktree of a repo shares this file, so the
    # neighbouring session whose fire triggers a fresh ring still owns a
    # live per-turn budget.
    bash = _normalize_bash_state(raw.get("bash"))
    search_first = _normalize_search_first_state(raw.get("search_first"))
    if not isinstance(stored_sid, str) or stored_sid != session_id:
        return {
            "session_id": session_id,
            "ring": [],
            "ring_max": ring_max,
            "next_fire_idx": 0,
            "evicted_total": 0,
            "bytes_at_last_fire": 0,
            "fire_idx_at_last_fire": 0,
            "classifications": [],
            "phantom_fires": 0,
            "phantom_dedup": [],
            "phantom_contradicts": [],
            "phantom_init": False,
            "search_first": search_first,
            "promotion_fires": 0,
            "promotion_dedup": [],
            "bash": bash,
        }
    ring = data.get("ring")
    if not isinstance(ring, list):
        ring = []
    next_idx = data.get("next_fire_idx")
    if not isinstance(next_idx, int) or next_idx < 0:
        next_idx = 0
    evicted = data.get("evicted_total")
    if not isinstance(evicted, int) or evicted < 0:
        evicted = 0
    # P3-velocity state — non-negative ints; default 0 for pre-#876 rings.
    # fire_idx_at_last_fire pairs with bytes_at_last_fire so the dispatcher
    # can compute turns_since_last_fire = next_fire_idx - fire_idx_at_last_fire.
    bytes_at_last_fire = data.get("bytes_at_last_fire")
    if (
        not isinstance(bytes_at_last_fire, int)
        or isinstance(bytes_at_last_fire, bool)
        or bytes_at_last_fire < 0
    ):
        bytes_at_last_fire = 0
    fire_idx_at_last_fire = data.get("fire_idx_at_last_fire")
    if (
        not isinstance(fire_idx_at_last_fire, int)
        or isinstance(fire_idx_at_last_fire, bool)
        or fire_idx_at_last_fire < 0
    ):
        fire_idx_at_last_fire = 0
    # P3-substantive state — list of bools; default [] for pre-#876 rings
    classifications_raw = data.get("classifications")
    if isinstance(classifications_raw, list):
        classifications = [bool(c) for c in classifications_raw if isinstance(c, bool)]
    else:
        classifications = []
    # Phantom-generation state (#980) — fire counter + dedup-key list +
    # CONTRADICTS-snapshot list; default for pre-#980 rings, no migration.
    phantom_fires = data.get("phantom_fires")
    if (
        not isinstance(phantom_fires, int)
        or isinstance(phantom_fires, bool)
        or phantom_fires < 0
    ):
        phantom_fires = 0
    phantom_dedup_raw = data.get("phantom_dedup")
    phantom_dedup = (
        [s for s in phantom_dedup_raw if isinstance(s, str)]
        if isinstance(phantom_dedup_raw, list)
        else []
    )
    phantom_contradicts_raw = data.get("phantom_contradicts")
    phantom_contradicts = (
        [s for s in phantom_contradicts_raw if isinstance(s, str)]
        if isinstance(phantom_contradicts_raw, list)
        else []
    )
    # phantom_init guards signal (c): until the CONTRADICTS snapshot has been
    # baselined once this session, pre-existing contradictions are not treated
    # as "newly minted" (avoids a turn-1 false-positive burst).
    phantom_init = bool(data.get("phantom_init")) if isinstance(
        data.get("phantom_init"), bool
    ) else False
    # Phantom promotion-opportunity state (#1132 Q2) — a fire counter + a
    # dedup-key list, independent of the #980 generation budget so the two
    # opportunity lanes bound their notes separately. Default for pre-#1132
    # rings, no migration.
    promotion_fires = data.get("promotion_fires")
    if (
        not isinstance(promotion_fires, int)
        or isinstance(promotion_fires, bool)
        or promotion_fires < 0
    ):
        promotion_fires = 0
    promotion_dedup_raw = data.get("promotion_dedup")
    promotion_dedup = (
        [s for s in promotion_dedup_raw if isinstance(s, str)]
        if isinstance(promotion_dedup_raw, list)
        else []
    )
    # `bash` (#1522) was read at the top of this function, before the
    # session comparison. Per entry: the turn counter the
    # UserPromptSubmit hook stamps, the fire count inside a turn, and
    # the turn that count belongs to. Three counters rather than two:
    # the count has to name its own turn so a reader can tell "3 fires
    # this turn" from "3 fires two turns ago", which is what makes the
    # cap reset on a turn boundary instead of becoming a permanent
    # per-session cap. Empty for pre-#1522 rings, no migration.
    return {
        "session_id": session_id,
        "ring": [e for e in ring if isinstance(e, dict) and isinstance(e.get("id"), str)],
        "ring_max": ring_max,
        "next_fire_idx": next_idx,
        "evicted_total": evicted,
        "bytes_at_last_fire": bytes_at_last_fire,
        "fire_idx_at_last_fire": fire_idx_at_last_fire,
        "classifications": classifications,
        "phantom_fires": phantom_fires,
        "phantom_dedup": phantom_dedup,
        "phantom_contradicts": phantom_contradicts,
        "phantom_init": phantom_init,
        "search_first": search_first,
        "promotion_fires": promotion_fires,
        "promotion_dedup": promotion_dedup,
        "bash": bash,
    }


_RING_RECORD_FIELDS: Final[frozenset[str]] = frozenset(
    _normalize_for_session({}, "", 0),
)
"""Every field a ring record on disk is expected to carry.

Derived from :func:`_normalize_for_session`'s own fresh-record shape
rather than restated, so a field added there cannot drift out of
:func:`_complete_ring_record`'s idea of "complete".
"""


def _complete_ring_record(
    data: dict[str, Any], session_id: str,
) -> dict[str, Any]:
    """Return ``data`` with the ring fields it is missing filled in (#1522).

    Only *absent* fields are added, each with the default
    :func:`_normalize_for_session` gives a fresh record; every field
    ``data`` already carries is passed through untouched, including a
    neighbouring session's ``session_id`` and ring. That is the whole
    point — the caller, :func:`_locked_bash_mutate`, exists precisely
    because reshaping a co-tenant's record discards it.

    Needed because "is there a record here at all" is not the same
    question as "is the record here complete". A file holding
    ``{"bash": {}}`` — what an aelfrice that only ever stamped a turn
    leaves behind, and what a hand edit can leave behind — is truthy,
    so an emptiness check alone lets it through and the record is
    written back still missing ``ring_max``, ``evicted_total`` and the
    rest. The raw readers of this file do not normalize: ``aelf
    doctor`` renders that record as "0/None ids (evicted None this
    session)".

    Out of scope, deliberately: a field that is *present* but of the
    wrong type. It was on disk before this function ran and is left as
    it was found, because coercing it would mean rewriting a
    co-tenant's record — the defect this path was built to avoid. Every
    reader that consumes the record for its owner already coerces on
    read through :func:`_normalize_for_session`.
    """
    if _RING_RECORD_FIELDS <= data.keys():
        return data
    seeded = _normalize_for_session({}, session_id, _resolve_ring_max())
    return {**seeded, **data}


def filter_against_ring(
    session_id: str | None,
    beliefs: list[Any],
    *,
    locked_ids: set[str] | None = None,
    stderr: IO[str] | None = None,
) -> RingFilterResult:
    """Partition ``beliefs`` into ``new`` vs ``recent`` against the ring.

    A belief is ``recent`` iff its id is present in the session's ring AND
    not in ``locked_ids``. Locked beliefs are never deduped — the
    session-start guarantee requires them on every fire.

    Read-only: does not mutate the ring file. Use :func:`append_ids` after
    emitting the (possibly filtered) block to record what was injected.

    Returns an empty-filter result (everything ``new``) when:

    - ``session_id`` is empty / None,
    - the ring sentinel does not exist (first fire of session),
    - the ring file is malformed,
    - the stored ``session_id`` differs (cross-session — fresh ring),
    - any I/O error occurs.
    """
    if not session_id:
        return RingFilterResult(new_beliefs=list(beliefs), recent_ids=[], latest_fire_idx=-1)
    ring_path = _session_ring_path()
    if ring_path is None:
        return RingFilterResult(new_beliefs=list(beliefs), recent_ids=[], latest_fire_idx=-1)
    locked = locked_ids if locked_ids is not None else set()
    try:
        data = _read_ring_unlocked(ring_path)
    except Exception as exc:  # pragma: no cover — defensive
        _warn(stderr, f"session_ring: read failed (non-fatal): {exc}")
        return RingFilterResult(new_beliefs=list(beliefs), recent_ids=[], latest_fire_idx=-1)
    if not isinstance(data, dict) or data.get("session_id") != session_id:
        return RingFilterResult(new_beliefs=list(beliefs), recent_ids=[], latest_fire_idx=-1)
    ring = data.get("ring") if isinstance(data.get("ring"), list) else []
    id_to_fire: dict[str, int] = {}
    for entry in ring:
        if not isinstance(entry, dict):
            continue
        bid = entry.get("id")
        fire_idx = entry.get("fire_idx")
        if isinstance(bid, str) and bid:
            id_to_fire[bid] = fire_idx if isinstance(fire_idx, int) else -1
    new_beliefs: list[Any] = []
    recent_ids: list[str] = []
    latest_fire = -1
    for b in beliefs:
        bid = getattr(b, "id", None)
        if not isinstance(bid, str) or not bid:
            new_beliefs.append(b)
            continue
        if bid in locked:
            new_beliefs.append(b)
            continue
        if bid in id_to_fire:
            recent_ids.append(bid)
            fire_idx = id_to_fire[bid]
            if fire_idx > latest_fire:
                latest_fire = fire_idx
            continue
        new_beliefs.append(b)
    return RingFilterResult(
        new_beliefs=new_beliefs,
        recent_ids=recent_ids,
        latest_fire_idx=latest_fire,
    )


def append_ids(
    session_id: str | None,
    ids: list[str],
    *,
    locked_ids: set[str] | None = None,
    stderr: IO[str] | None = None,
) -> int:
    """Append ``ids`` to the ring under ``session_id``. Returns next fire_idx.

    A new session_id (or missing ring file) starts a fresh ring. IDs
    already in the ring have their ``fire_idx`` refreshed to the new
    value (so the FIFO eviction order tracks most-recent-injection, not
    first-injection). Locked IDs are tagged ``locked: true`` in the ring
    so future filter calls treat them as exempt regardless of caller
    intent.

    Eviction: when the ring exceeds ``ring_max`` after the append,
    oldest entries (lowest ``fire_idx``) are evicted FIFO until the cap
    holds. The total evicted count is tracked in ``evicted_total`` for
    telemetry.

    Returns the ``next_fire_idx`` written to the ring (i.e. one past the
    fire_idx these IDs were tagged with). Returns -1 on any error,
    short-circuiting the caller without raising. Empty ``ids`` is not a
    no-op: ``next_fire_idx`` is still bumped by one and persisted, so the
    call returns ``fire_idx + 1`` (1 on a freshly-created ring, not 0).
    """
    if not session_id:
        return -1
    ring_path = _session_ring_path()
    if ring_path is None:
        return -1
    ring_max = _resolve_ring_max()
    lock_path = _session_ring_lock_path(ring_path)
    try:
        lock_fd = _open_lock(lock_path)
    except OSError as exc:
        _warn(stderr, f"session_ring: lock open failed (non-fatal): {exc}")
        return -1
    try:
        try:
            lock_exclusive(lock_fd)
        except OSError as exc:
            _warn(stderr, f"session_ring: flock failed (non-fatal): {exc}")
            return -1
        try:
            data = _read_ring_unlocked(ring_path)
            data = _normalize_for_session(data, session_id, ring_max)
            fire_idx = int(data["next_fire_idx"])
            ring_list: list[dict[str, Any]] = data["ring"]
            locked = locked_ids if locked_ids is not None else set()
            # Index existing entries by id so we can refresh in place.
            id_to_pos = {
                entry["id"]: i
                for i, entry in enumerate(ring_list)
                if isinstance(entry, dict) and isinstance(entry.get("id"), str)
            }
            for bid in ids:
                if not isinstance(bid, str) or not bid:
                    continue
                entry: dict[str, Any] = {
                    "id": bid,
                    "fire_idx": fire_idx,
                    "locked": bid in locked,
                }
                if bid in id_to_pos:
                    ring_list[id_to_pos[bid]] = entry
                else:
                    ring_list.append(entry)
                    id_to_pos[bid] = len(ring_list) - 1
            # FIFO evict oldest until cap holds.
            evicted = 0
            if len(ring_list) > ring_max:
                # Stable sort by fire_idx ascending; keep last ``ring_max``.
                ring_list.sort(key=lambda e: (e.get("fire_idx", -1), 0))
                evicted = len(ring_list) - ring_max
                ring_list[:] = ring_list[-ring_max:]
            next_fire_idx = fire_idx + 1
            data["ring"] = ring_list
            data["next_fire_idx"] = next_fire_idx
            data["evicted_total"] = int(data.get("evicted_total", 0)) + evicted
            data["ring_max"] = ring_max
            # P3 state slots (#876) are preserved through normalize_for_session
            # at read time and round-trip unchanged through this append path.
            _atomic_write(ring_path, json.dumps(data))
            return next_fire_idx
        except Exception as exc:
            _warn(stderr, f"session_ring: append failed (non-fatal): {exc}")
            return -1
        finally:
            try:
                unlock(lock_fd)
            except OSError:
                # Best-effort cleanup; lock_fd may already be closed.
                pass
    finally:
        try:
            os.close(lock_fd)
        except OSError:
            # Best-effort close; nothing actionable if the fd is gone.
            pass


def update_bytes_at_last_fire(
    session_id: str | None,
    transcript_bytes: int,
    *,
    stderr: IO[str] | None = None,
) -> bool:
    """Update the p3_velocity ``bytes_at_last_fire`` slot (#876).

    Kept for backward-compat with the PR 2 surface; new callers should
    prefer :func:`update_p3_velocity_state` which updates both
    ``bytes_at_last_fire`` and ``fire_idx_at_last_fire`` atomically so
    the velocity predicate's two state inputs stay in sync.

    Takes the same advisory lock as :func:`append_ids`. Fail-soft.
    """
    return _update_p3_velocity_fields(
        session_id, bytes_at_last_fire=transcript_bytes, fire_idx_at_last_fire=None,
        stderr=stderr,
    )


def update_p3_velocity_state(
    session_id: str | None,
    *,
    transcript_bytes: int,
    fire_idx: int,
    stderr: IO[str] | None = None,
) -> bool:
    """Update both p3_velocity state slots atomically (#876).

    Called by the cadence dispatcher after a p3_velocity fire — the
    next predicate evaluation reads both values to compute:

      density = (current_transcript_bytes - bytes_at_last_fire)
              / (current_next_fire_idx - fire_idx_at_last_fire)

    Keeping these two in lock-step under a single ring write avoids the
    sub-window where one is updated and the other isn't (which would
    distort the density calculation on the next fire).

    Takes the same advisory lock as :func:`append_ids`. Fail-soft:
    returns False on any error.
    """
    if not isinstance(transcript_bytes, int) or transcript_bytes < 0:
        return False
    if not isinstance(fire_idx, int) or fire_idx < 0:
        return False
    return _update_p3_velocity_fields(
        session_id,
        bytes_at_last_fire=transcript_bytes,
        fire_idx_at_last_fire=fire_idx,
        stderr=stderr,
    )


def _update_p3_velocity_fields(
    session_id: str | None,
    *,
    bytes_at_last_fire: int | None,
    fire_idx_at_last_fire: int | None,
    stderr: IO[str] | None,
) -> bool:
    """Shared inner for ``update_bytes_at_last_fire`` + ``update_p3_velocity_state``.

    Either field can be None to mean 'leave unchanged'. Validation of
    non-None values happens at the public callers.
    """
    if not session_id:
        return False
    if bytes_at_last_fire is not None and (
        not isinstance(bytes_at_last_fire, int) or bytes_at_last_fire < 0
    ):
        return False
    if fire_idx_at_last_fire is not None and (
        not isinstance(fire_idx_at_last_fire, int) or fire_idx_at_last_fire < 0
    ):
        return False
    ring_path = _session_ring_path()
    if ring_path is None:
        return False
    ring_max = _resolve_ring_max()
    lock_path = _session_ring_lock_path(ring_path)
    try:
        lock_fd = _open_lock(lock_path)
    except OSError as exc:
        _warn(stderr, f"session_ring: lock open failed (non-fatal): {exc}")
        return False
    try:
        try:
            lock_exclusive(lock_fd)
        except OSError as exc:
            _warn(stderr, f"session_ring: flock failed (non-fatal): {exc}")
            return False
        try:
            data = _read_ring_unlocked(ring_path)
            data = _normalize_for_session(data, session_id, ring_max)
            if bytes_at_last_fire is not None:
                data["bytes_at_last_fire"] = bytes_at_last_fire
            if fire_idx_at_last_fire is not None:
                data["fire_idx_at_last_fire"] = fire_idx_at_last_fire
            _atomic_write(ring_path, json.dumps(data))
            return True
        except Exception as exc:
            _warn(
                stderr,
                f"session_ring: update_p3_velocity_state failed (non-fatal): {exc}",
            )
            return False
        finally:
            try:
                unlock(lock_fd)
            except OSError:
                # Best-effort cleanup; lock_fd may already be closed.
                pass
    finally:
        try:
            os.close(lock_fd)
        except OSError:
            # Best-effort cleanup; fd may already be closed.
            pass


def push_classification(
    session_id: str | None,
    is_substantive: bool,
    *,
    window_cap: int,
    stderr: IO[str] | None = None,
) -> bool:
    """Push one classification onto the p3_substantive rolling window (#876).

    Called by the cadence dispatcher per turn (Stop or UPS) regardless
    of whether cadence fires — the window is a running classification
    history independent of fire decisions. The predicate sums True
    values across the window to compute the substantive-ratio.

    ``window_cap`` caps the list length: oldest classifications are
    evicted FIFO once the cap is exceeded. The cap typically equals
    ``CadenceConfig.p3_substantive_window`` but the ring module stays
    cadence-config-agnostic — caller passes the cap explicitly.

    Takes the same advisory lock as :func:`append_ids`. Fail-soft:
    returns False on any error.

    Returns True on successful write, False on no-op or error.
    """
    if not session_id:
        return False
    if not isinstance(is_substantive, bool):
        return False
    if not isinstance(window_cap, int) or window_cap < 1:
        return False
    ring_path = _session_ring_path()
    if ring_path is None:
        return False
    ring_max = _resolve_ring_max()
    lock_path = _session_ring_lock_path(ring_path)
    try:
        lock_fd = _open_lock(lock_path)
    except OSError as exc:
        _warn(stderr, f"session_ring: lock open failed (non-fatal): {exc}")
        return False
    try:
        try:
            lock_exclusive(lock_fd)
        except OSError as exc:
            _warn(stderr, f"session_ring: flock failed (non-fatal): {exc}")
            return False
        try:
            data = _read_ring_unlocked(ring_path)
            data = _normalize_for_session(data, session_id, ring_max)
            classifications: list[bool] = data["classifications"]
            classifications.append(is_substantive)
            if len(classifications) > window_cap:
                classifications[:] = classifications[-window_cap:]
            data["classifications"] = classifications
            _atomic_write(ring_path, json.dumps(data))
            return True
        except Exception as exc:
            _warn(
                stderr,
                f"session_ring: push_classification failed (non-fatal): {exc}",
            )
            return False
        finally:
            try:
                unlock(lock_fd)
            except OSError:
                # Best-effort cleanup; lock_fd may already be closed.
                pass
    finally:
        try:
            os.close(lock_fd)
        except OSError:
            # Best-effort cleanup; fd may already be closed.
            pass


def _locked_bash_mutate(
    session_id: str,
    apply_fn: Callable[[dict[str, dict[str, int]]], None],
    *,
    stderr: IO[str] | None,
) -> bool:
    """Run ``apply_fn`` against the ring file's Bash map alone (#1522).

    Reads the ring file under the same advisory lock as
    :func:`_locked_phantom_mutate`, hands ``apply_fn`` the normalized
    ``bash`` map, and writes every other key the record carries back
    exactly as it was read. Keys it does *not* carry are filled in with
    their defaults by :func:`_complete_ring_record`, so a partial
    record on disk is completed rather than written back partial.

    Deliberately not :func:`_locked_phantom_mutate`, which reshapes the
    whole record for the calling session and therefore *discards* it
    when a neighbouring session owns the ring. Every git worktree of a
    repo shares one ring file and several concurrent sessions against it
    is a normal configuration, so a Bash counter write routed through
    that path would take a co-tenant's #740 dedup ring,
    ``next_fire_idx`` and #876 cadence state with it — on every turn
    stamp, which is every prompt, including one that injects nothing.

    Fail-soft: returns False on any error.
    """
    ring_path = _session_ring_path()
    if ring_path is None:
        return False
    lock_path = _session_ring_lock_path(ring_path)
    try:
        lock_fd = _open_lock(lock_path)
    except OSError as exc:
        _warn(stderr, f"session_ring: lock open failed (non-fatal): {exc}")
        return False
    try:
        try:
            lock_exclusive(lock_fd)
        except OSError as exc:
            _warn(stderr, f"session_ring: flock failed (non-fatal): {exc}")
            return False
        try:
            data = _read_ring_unlocked(ring_path)
            # Fill in whichever ring fields are absent — nothing on
            # disk at all, or a record that carries some of them.
            # Emptiness alone was not the right test: `{"bash": {}}`
            # is truthy and would be written back still missing
            # `ring_max` and `evicted_total`, which the raw readers of
            # this file expect to be present. Whatever the record does
            # carry, including a co-tenant's ring, is passed through.
            data = _complete_ring_record(data, session_id)
            bash = _normalize_bash_state(data.get("bash"))
            apply_fn(bash)
            data["bash"] = bash
            _atomic_write(ring_path, json.dumps(data))
            return True
        except Exception as exc:
            _warn(
                stderr,
                f"session_ring: bash mutate failed (non-fatal): {exc}",
            )
            return False
        finally:
            try:
                unlock(lock_fd)
            except OSError:
                # Best-effort unlock; the fd is closed below regardless.
                pass
    finally:
        try:
            os.close(lock_fd)
        except OSError:
            # Best-effort close; nothing actionable if the fd is gone.
            pass


def _locked_phantom_mutate(
    session_id: str | None,
    apply_fn: Callable[[dict[str, Any]], None],
    *,
    stderr: IO[str] | None,
) -> bool:
    """Run ``apply_fn`` against the normalized ring dict under the advisory
    lock, then atomically write it back. Fail-soft: returns False on any
    error. Shares the lock discipline of :func:`push_classification` (#980).
    """
    if not session_id:
        return False
    ring_path = _session_ring_path()
    if ring_path is None:
        return False
    ring_max = _resolve_ring_max()
    lock_path = _session_ring_lock_path(ring_path)
    try:
        lock_fd = _open_lock(lock_path)
    except OSError as exc:
        _warn(stderr, f"session_ring: lock open failed (non-fatal): {exc}")
        return False
    try:
        try:
            lock_exclusive(lock_fd)
        except OSError as exc:
            _warn(stderr, f"session_ring: flock failed (non-fatal): {exc}")
            return False
        try:
            data = _read_ring_unlocked(ring_path)
            data = _normalize_for_session(data, session_id, ring_max)
            apply_fn(data)
            _atomic_write(ring_path, json.dumps(data))
            return True
        except Exception as exc:
            _warn(
                stderr,
                f"session_ring: locked mutate failed (non-fatal): {exc}",
            )
            return False
        finally:
            try:
                unlock(lock_fd)
            except OSError:
                # Best-effort unlock; the fd is closed below regardless.
                pass
    finally:
        try:
            os.close(lock_fd)
        except OSError:
            # Best-effort close; nothing actionable if the fd is gone.
            pass


def record_phantom_fire(
    session_id: str | None,
    dedup_key: str,
    *,
    stderr: IO[str] | None = None,
) -> bool:
    """Record one phantom-opportunity fire (#980): bump the per-session
    fire counter and remember ``dedup_key`` so the same opportunity is not
    re-surfaced this session.

    Idempotent on ``dedup_key`` within the dedup list, but the fire counter
    increments on every call — callers must check the budget (and dedup)
    *before* calling, exactly as the cadence dispatcher checks its predicate
    before firing. Fail-soft: returns False on any error.
    """
    if not isinstance(dedup_key, str) or not dedup_key:
        return False

    def _apply(data: dict[str, Any]) -> None:
        data["phantom_fires"] = int(data.get("phantom_fires", 0)) + 1
        dedup = data.get("phantom_dedup")
        if not isinstance(dedup, list):
            dedup = []
        if dedup_key not in dedup:
            dedup.append(dedup_key)
        data["phantom_dedup"] = dedup

    return _locked_phantom_mutate(session_id, _apply, stderr=stderr)


def update_phantom_contradicts(
    session_id: str | None,
    pair_keys: list[str],
    *,
    stderr: IO[str] | None = None,
) -> bool:
    """Replace the per-session CONTRADICTS-edge snapshot (#980).

    ``pair_keys`` is the full current set of CONTRADICTS pair keys (sorted,
    deduped on write). The next turn's signal-(c) predicate diffs the live
    edge set against this snapshot to detect newly-minted contradictions.
    Writing the snapshot also marks the session's CONTRADICTS baseline as
    initialised (``phantom_init``), so the first write is a silent baseline
    and only later diffs fire. Fail-soft: returns False on any error.
    """
    if not isinstance(pair_keys, list):
        return False
    clean = sorted({k for k in pair_keys if isinstance(k, str) and k})

    def _apply(data: dict[str, Any]) -> None:
        data["phantom_contradicts"] = clean
        data["phantom_init"] = True

    return _locked_phantom_mutate(session_id, _apply, stderr=stderr)


def read_phantom_state(session_id: str | None) -> dict[str, Any]:
    """Return the phantom-generation state for ``session_id`` (#980).

    Shape: ``{"phantom_fires": int, "phantom_dedup": list[str],
    "phantom_contradicts": list[str], "phantom_init": bool}`` with safe
    defaults when the ring is absent, cross-session, or predates the phantom
    fields. Read-only.
    """
    state = read_ring_state(session_id)
    fires = state.get("phantom_fires", 0)
    if not isinstance(fires, int) or isinstance(fires, bool) or fires < 0:
        fires = 0
    dedup_raw = state.get("phantom_dedup")
    dedup = (
        [s for s in dedup_raw if isinstance(s, str)]
        if isinstance(dedup_raw, list)
        else []
    )
    contradicts_raw = state.get("phantom_contradicts")
    contradicts = (
        [s for s in contradicts_raw if isinstance(s, str)]
        if isinstance(contradicts_raw, list)
        else []
    )
    init_raw = state.get("phantom_init")
    return {
        "phantom_fires": fires,
        "phantom_dedup": dedup,
        "phantom_contradicts": contradicts,
        # Strict bool: a malformed truthy non-bool (e.g. the string
        # "false") must default to False, not enable contradiction diffing.
        "phantom_init": init_raw if isinstance(init_raw, bool) else False,
    }


def record_promotion_fire(
    session_id: str | None,
    dedup_key: str,
    *,
    stderr: IO[str] | None = None,
) -> bool:
    """Record one phantom promotion-opportunity fire (#1132 Q2): bump the
    per-session promotion counter and remember ``dedup_key`` (the phantom's
    belief id) so the same candidate is not re-surfaced this session.

    Independent of the #980 ``record_phantom_fire`` counter — the generation
    and promotion opportunity lanes carry separate budgets. Idempotent on
    ``dedup_key`` within the dedup list, but the counter increments on every
    call, so callers must check budget + dedup *before* firing. Fail-soft:
    returns False on any error.
    """
    if not isinstance(dedup_key, str) or not dedup_key:
        return False

    def _apply(data: dict[str, Any]) -> None:
        data["promotion_fires"] = int(data.get("promotion_fires", 0)) + 1
        dedup = data.get("promotion_dedup")
        if not isinstance(dedup, list):
            dedup = []
        if dedup_key not in dedup:
            dedup.append(dedup_key)
        data["promotion_dedup"] = dedup

    return _locked_phantom_mutate(session_id, _apply, stderr=stderr)


def read_promotion_state(session_id: str | None) -> dict[str, Any]:
    """Return the phantom promotion-opportunity state for ``session_id``
    (#1132 Q2).

    Shape: ``{"promotion_fires": int, "promotion_dedup": list[str]}`` with
    safe defaults when the ring is absent, cross-session, or predates the
    promotion fields. Read-only.
    """
    state = read_ring_state(session_id)
    fires = state.get("promotion_fires", 0)
    if not isinstance(fires, int) or isinstance(fires, bool) or fires < 0:
        fires = 0
    dedup_raw = state.get("promotion_dedup")
    dedup = (
        [s for s in dedup_raw if isinstance(s, str)]
        if isinstance(dedup_raw, list)
        else []
    )
    return {"promotion_fires": fires, "promotion_dedup": dedup}


def stamp_bash_turn(
    session_id: str | None,
    *,
    stderr: IO[str] | None = None,
) -> bool:
    """Advance the Bash-fire turn boundary for ``session_id`` (#1522).

    Called once per turn from the ``UserPromptSubmit`` hook — the only
    hook the host guarantees fires exactly once per turn. It bumps
    ``turn_id`` in this session's own entry of the ring's Bash map; the
    fire count is *not* zeroed here. :func:`read_bash_fire_state`
    reports 0 fires as soon as the stamped turn and the counted turn
    disagree, so the reset is a consequence of the comparison rather
    than a second write that a crash between the two could skip.

    Writes through :func:`_locked_bash_mutate`, so the rest of the ring
    record — whichever session owns it — is written back as it was read.
    That matters because this runs on every prompt in every session
    sharing a repo checkout: routed through the record-reshaping path it
    would wipe a co-tenant's dedup ring and cadence state each time.
    Other sessions' Bash entries are likewise untouched, except that a
    ninth session evicts the least recently touched one
    (:data:`BASH_STATE_MAX_SESSIONS`).

    Fail-soft: returns False on a failed lock, read, or write, and a
    missed stamp costs one turn of a stale cap. It is not raise-proof.
    The warning path prints to the ``serr`` it was handed, so an
    unwritable stream raises ``ValueError`` or ``OSError`` out of this
    function. The caller in ``hook.user_prompt_submit`` guards the call
    for that reason.
    """
    if not session_id:
        return False

    def _apply(bash: dict[str, dict[str, int]]) -> None:
        entry = dict(bash.get(session_id, _EMPTY_BASH_ENTRY))
        entry["turn_id"] = entry["turn_id"] + 1
        _touch_bash_entry(bash, session_id, entry)

    return _locked_bash_mutate(session_id, _apply, stderr=stderr)


def record_bash_fire(
    session_id: str | None,
    *,
    stderr: IO[str] | None = None,
) -> dict[str, int]:
    """Count one retrieval-performing Bash fire in the current turn (#1522).

    Read-modify-write under the ring's advisory lock, so the count is
    shared across the one-OS-process-per-fire hook deployment that made
    the process-global counter in ``hook_search_tool`` unreachable.

    Touches the ``bash`` map only, through :func:`_locked_bash_mutate`,
    for the same reason :func:`stamp_bash_turn` does: a search fire that
    retrieves nothing writes no injection, so this would otherwise be a
    second path on which one session's Bash activity discarded a
    co-tenant's ring record.

    Returns ``{"turn_id": int, "fires": int}`` — the turn the fire was
    counted in and the new count within it — or ``{}`` when the ring is
    unavailable (no session_id, in-memory DB, unwritable ring). Callers
    check the cap *before* calling; this only counts.
    """
    captured: dict[str, int] = {}
    if not session_id:
        return {}

    def _apply(bash: dict[str, dict[str, int]]) -> None:
        entry = dict(bash.get(session_id, _EMPTY_BASH_ENTRY))
        turn = entry["turn_id"]
        fires = entry["fires"] if entry["fires_turn_id"] == turn else 0
        entry["fires_turn_id"] = turn
        entry["fires"] = fires + 1
        _touch_bash_entry(bash, session_id, entry)
        captured["turn_id"] = turn
        captured["fires"] = fires + 1

    if not _locked_bash_mutate(session_id, _apply, stderr=stderr):
        return {}
    return captured


def read_bash_fire_state(session_id: str | None) -> dict[str, int]:
    """Return ``{"turn_id": int, "fires": int}`` for ``session_id`` (#1522).

    ``fires`` is 0 whenever the recorded turn differs from the stamped
    one, which is what makes the cap per-turn rather than per-session.
    Read-only and lock-free — the ring is written through
    ``os.replace``, so a reader never sees a torn file, and the cap
    check runs ahead of the hook's lazy imports where a lock is not
    worth its latency.

    Reads the Bash map directly rather than through
    :func:`read_ring_state`, which returns ``{}`` as soon as the ring's
    own ``session_id`` names a different session. That gate is right for
    the dedup ring and wrong here: the counters are per session by
    construction, and honouring it would mean any neighbour's fire
    erased this session's budget.

    Returns ``{}`` when the ring is absent or malformed, or when this
    session has no entry yet. Callers must read that as "no cap", never
    as "cap reached".
    """
    if not session_id:
        return {}
    ring_path = _session_ring_path()
    if ring_path is None:
        return {}
    try:
        data = _read_ring_unlocked(ring_path)
    except Exception:
        return {}
    entry = _normalize_bash_state(data.get("bash")).get(session_id)
    if entry is None:
        return {}
    turn = entry["turn_id"]
    fires = entry["fires"] if entry["fires_turn_id"] == turn else 0
    return {"turn_id": turn, "fires": fires}


def read_ring_state(session_id: str | None) -> dict[str, Any]:
    """Return the ring shape for ``session_id``, or ``{}`` when absent.

    Read-only. Primary surface for the hook's cadence dispatcher
    (``aelfrice.hook``) to read P1/P3/phantom ring state on each fire;
    ``aelf doctor`` instead uses the session-agnostic ``read_ring_file()``.
    """
    if not session_id:
        return {}
    ring_path = _session_ring_path()
    if ring_path is None:
        return {}
    data = _read_ring_unlocked(ring_path)
    if not isinstance(data, dict) or data.get("session_id") != session_id:
        return {}
    return data


def read_ring_file() -> dict[str, Any]:
    """Return the raw ring shape, ignoring session_id matching.

    Surface for ``aelf doctor`` which has no session_id at hand but
    still wants to display whatever ring is currently persisted.
    Returns ``{}`` when the sentinel does not exist or is malformed.
    """
    ring_path = _session_ring_path()
    if ring_path is None:
        return {}
    if not ring_path.exists():
        return {}
    data = _read_ring_unlocked(ring_path)
    if not isinstance(data, dict):
        return {}
    return data


def _locked_search_first_mutate(
    session_id: str,
    apply_fn: Callable[[dict[str, dict[str, Any]]], None],
    *,
    stderr: IO[str] | None,
) -> bool:
    """Run ``apply_fn`` against the ring file's ``search_first`` map alone.

    Uses :func:`_complete_ring_record` so co-tenant sessions' dedup rings
    and counters are preserved unchanged (#2135).
    """
    ring_path = _session_ring_path()
    if ring_path is None:
        return False
    lock_path = _session_ring_lock_path(ring_path)
    try:
        lock_fd = _open_lock(lock_path)
    except OSError as exc:
        _warn(stderr, f"session_ring: lock open failed (non-fatal): {exc}")
        return False
    try:
        try:
            lock_exclusive(lock_fd)
        except OSError as exc:
            _warn(stderr, f"session_ring: flock failed (non-fatal): {exc}")
            return False
        try:
            data = _read_ring_unlocked(ring_path)
            data = _complete_ring_record(data, session_id)
            search_first = _normalize_search_first_state(data.get("search_first"))
            apply_fn(search_first)
            data["search_first"] = search_first
            _atomic_write(ring_path, json.dumps(data))
            return True
        except Exception as exc:
            _warn(
                stderr,
                f"session_ring: search_first mutate failed (non-fatal): {exc}",
            )
            return False
        finally:
            try:
                unlock(lock_fd)
            except OSError:
                pass
    finally:
        try:
            os.close(lock_fd)
        except OSError:
            pass


def reset_prompt_turn_state(
    session_id: str | None,
    *,
    needs_reinject: bool = False,
    stderr: IO[str] | None = None,
) -> bool:
    """Reset per-session turn-gate state on SessionStart / PreCompact (#2189).

    On compaction boundaries (``needs_reinject=True``), arms a one-shot
    re-injection so the next Antigravity ``PreInvocation`` re-injects once
    even when ``invocationNum > 0``.
    """
    if not session_id:
        return False

    def _apply(state: dict[str, dict[str, Any]]) -> None:
        entry = _empty_search_first_entry()
        entry["needs_reinject"] = bool(needs_reinject)
        _touch_search_first_entry(state, session_id, entry)

    return _locked_search_first_mutate(session_id, _apply, stderr=stderr)


def begin_prompt_turn(
    session_id: str | None,
    *,
    prompt_key: str = "",
    prompt_text_key: str = "",
    explicit_new_prompt: bool | None = None,
    invocation_num: int | None = None,
    stderr: IO[str] | None = None,
) -> bool:
    """Advance or preserve search-first prompt state for ``session_id``.

    Returns True when a new user prompt starts (resetting ``seen_ids`` and
    ``retry_keys``), or False when the call continues the same prompt
    (e.g. an Antigravity ``PreInvocation`` model-call continuation).(#2135, #2189)
    """
    fallback_new = (
        bool(explicit_new_prompt)
        if explicit_new_prompt is not None
        else (invocation_num is None or invocation_num == 0)
    )
    if not session_id:
        return fallback_new
    started_new = False

    def _apply(state: dict[str, dict[str, Any]]) -> None:
        nonlocal started_new
        prev = state.get(session_id)
        if explicit_new_prompt is True:
            is_new = True
        elif explicit_new_prompt is False:
            is_new = False
        elif prev is not None and prev.get("needs_reinject") is True:
            is_new = True
        elif invocation_num is not None:
            # Background wakeups can restart invocation numbering.
            is_new = invocation_num == 0 and (
                prev is None
                or (prompt_key.startswith("id:") and prev["prompt_key"] != prompt_key)
                or prev["prompt_text_key"] != (prompt_text_key or prompt_key)
                or not prev["prompt_key"]
            )
        elif prev is None:
            is_new = True
        elif not prompt_key:
            is_new = False
        else:
            is_new = prev["prompt_key"] != prompt_key

        if is_new:
            entry = _empty_search_first_entry()
            entry["prompt_key"] = prompt_key
            entry["prompt_text_key"] = prompt_text_key or prompt_key
            entry["invocation_num"] = invocation_num
            started_new = True
        else:
            entry = dict(prev) if prev is not None else _empty_search_first_entry()
            entry["needs_reinject"] = False
            if prompt_key and not entry["prompt_key"]:
                entry["prompt_key"] = prompt_key
            if invocation_num is not None:
                entry["invocation_num"] = invocation_num
            started_new = False
        _touch_search_first_entry(state, session_id, entry)

    if not _locked_search_first_mutate(session_id, _apply, stderr=stderr):
        return fallback_new
    return started_new


def read_search_first_state(session_id: str | None) -> dict[str, Any]:
    """Return current-prompt ``seen_ids`` and ``retry_keys`` for ``session_id``."""
    empty: dict[str, Any] = {
        "prompt_key": "",
        "seen_ids": set[str](),
        "retry_keys": set[str](),
    }
    if not session_id:
        return empty
    ring_path = _session_ring_path()
    if ring_path is None:
        return empty
    try:
        data = _read_ring_unlocked(ring_path)
    except Exception:
        return empty
    entry = _normalize_search_first_state(data.get("search_first")).get(session_id)
    if entry is None:
        return empty
    return {
        "prompt_key": str(entry.get("prompt_key", "")),
        "seen_ids": set(cast("list[str]", entry.get("seen_ids", []))),
        "retry_keys": set(cast("list[str]", entry.get("retry_keys", []))),
    }


def record_prompt_seen_ids(
    session_id: str | None,
    belief_ids: Iterable[str],
    *,
    stderr: IO[str] | None = None,
) -> bool:
    """Append ``belief_ids`` shown in the current prompt to ``seen_ids``."""
    ids = [bid for bid in belief_ids if bid]
    if not session_id or not ids:
        return False

    def _apply(state: dict[str, dict[str, Any]]) -> None:
        entry = dict(state.get(session_id, _empty_search_first_entry()))
        seen = list(cast("list[str]", entry.get("seen_ids", [])))
        seen_set = set(seen)
        for bid in ids:
            if bid not in seen_set:
                seen_set.add(bid)
                seen.append(bid)
        entry["seen_ids"] = seen[-_SEARCH_FIRST_MAX_IDS:]
        _touch_search_first_entry(state, session_id, entry)

    return _locked_search_first_mutate(session_id, _apply, stderr=stderr)


def record_search_first_retry(
    session_id: str | None,
    retry_key: str,
    belief_ids: Iterable[str] = (),
    *,
    stderr: IO[str] | None = None,
) -> bool:
    """Record a search-first retry allowance key and shown belief IDs."""
    if not session_id or not retry_key:
        return False
    ids = [bid for bid in belief_ids if bid]

    def _apply(state: dict[str, dict[str, Any]]) -> None:
        entry = dict(state.get(session_id, _empty_search_first_entry()))
        retries = list(cast("list[str]", entry.get("retry_keys", [])))
        if retry_key not in retries:
            retries.append(retry_key)
        entry["retry_keys"] = retries[-_SEARCH_FIRST_MAX_RETRY_KEYS:]
        if ids:
            seen = list(cast("list[str]", entry.get("seen_ids", [])))
            seen_set = set(seen)
            for bid in ids:
                if bid not in seen_set:
                    seen_set.add(bid)
                    seen.append(bid)
            entry["seen_ids"] = seen[-_SEARCH_FIRST_MAX_IDS:]
        _touch_search_first_entry(state, session_id, entry)

    return _locked_search_first_mutate(session_id, _apply, stderr=stderr)


def _warn(stderr: IO[str] | None, msg: str) -> None:
    print(msg, file=stderr if stderr is not None else sys.stderr)
