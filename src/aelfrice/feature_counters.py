"""Feature counters: the counters log, its settings, the store list, and timing.

Every counter line lands in `feature_counters.jsonl` beside the store it
serves. One JSON object per line, written in one `os.write` under the
counters-log lock:

    ran             {"feature": "H01", "ts": "<TS>", "event": "ran"}
    delivered       {"feature": "F05", "ts": "<TS>", "event": "delivered"}
    finished        {"feature": "B01", "ts": "<TS>", "event": "finished"}
    first-delivery  {"feature": "H07", "ts": "<TS>", "event": "first_delivery"}
    peer (L15)      {"feature": "L15", "ts": "<TS>", "event": "ran"} and
                    {"feature": "L15", "ts": "<TS>", "event": "delivered"}

`<TS>` is the UTC time from `time.time()` as `YYYY-MM-DDTHH:MM:SS.ffffffZ`.
Two line kinds carry extra fields, after the three above:

    H04 ran         "turn_log_dir": "<absolute turn-log folder>",
                    "session": "<session id or null>"
    B05 finished    "outcome": "<the warm child's sidecar_outcome value>"

Nothing else is added to a line. Keys are written in the order shown.

Files beside the store (`<store folder>` is the folder holding
`memory.db`):

* `feature_counters.jsonl`: the counters log.
* `feature_counters.jsonl.lock`: the lock file every append and the trim
  take. Fast-path stages lock it through `aelfrice.file_lock`; the other
  stages through `session_ring.exclusive_file_lock`, which locks the same
  file, so the two exclude each other. A run's waits for this lock and
  for the store list's lock share one budget of `LOCK_WAIT_S` in total.
  Once it runs out, each later lock in the run gets one try, and a run
  that can't take a lock skips that append, trim, or join and carries on.
* `feature_counters.joined`: the join marker. Its presence means the store
  is in the store list.
* `feature_counters.trimmed`: the trim stamp, the UTC date of the last
  trim as `YYYY-MM-DD` and a newline.

The store list is `<HOME>/.aelfrice/stores.jsonl`, one line per join:
`{"path": "<absolute store path>", "ts": "<TS>"}`. Its lock file is
`stores.jsonl.lock` beside it.

The timing hand-off file is the absolute path in `AELFRICE_COUNTERS_TIMING`.
With the setting unset, empty, or relative, nothing is written. Each hook
run and each helper run appends one line:

    {"hook": "<name>", "pid": <int>, "ts": "<TS>", "counter_ms": <float>,
     "join_ms": <float or null>, "trim_ms": <float or null>}

`hook` is the console script's name for a hook run (`HOOK_NAMES`) or a
helper name (`HELPER_NAMES`). Helpers always write null for `join_ms` and
`trim_ms`. `counter_ms` runs from the `started` value the caller passes,
read with `time.perf_counter()` before its first import of this module,
to the end of the run's last counter call, with the join and the trim
left out and the lock waits kept in.

Import rule: only counter code imports this module, and only after it has
read its `started` time. Shared code (retrieval, feedback) never imports
it; it reads `sys.modules.get("aelfrice.feature_counters")` and, when that
is set, `current_run()`. This module imports neither `aelfrice.db_paths`
nor `aelfrice.session_ring` at load time.
"""

from __future__ import annotations

import atexit
import os
import time
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Final, NamedTuple, cast

if TYPE_CHECKING:
    from pathlib import Path

StrPath = str | os.PathLike[str]
"""A path argument: a `str` or a `Path`. `pathlib` stays off the hook path."""

# ---------------------------------------------------------------------------
# File names and paths
# ---------------------------------------------------------------------------

COUNTERS_LOG_NAME: Final[str] = "feature_counters.jsonl"
"""The counters log, beside the store."""

COUNTERS_LOCK_NAME: Final[str] = "feature_counters.jsonl.lock"
"""The lock file beside the counters log."""

JOIN_MARKER_NAME: Final[str] = "feature_counters.joined"
"""The join marker beside a store that has joined the store list."""

TRIM_STAMP_NAME: Final[str] = "feature_counters.trimmed"
"""The trim stamp beside the store: the last trim's UTC date and a newline."""

STORE_LIST_DIRNAME: Final[str] = ".aelfrice"
STORE_LIST_NAME: Final[str] = "stores.jsonl"
"""The store list is `<HOME>/.aelfrice/stores.jsonl`."""

TIMING_ENV: Final[str] = "AELFRICE_COUNTERS_TIMING"
"""Names the timing hand-off file. Test setting only."""

HELPER_FLAG: Final[str] = "--counters-helper"
"""The hidden flag the transcript logger passes `aelf ingest-transcript`.

Only a run that carries it writes K11 lines."""

RETENTION_DAYS: Final[int] = 7
"""The trim drops lines whose `ts` is more than this many days old."""

LOCK_WAIT_S: Final[float] = 1.0
"""The longest a run waits, in total, for the counters log's and the store
list's locks. Past it, the run skips that counter work rather than stall a
hook."""

_LOCK_POLL_S: Final[float] = 0.005
"""The fast path's poll interval while another process holds the lock."""

# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------

EVENT_RAN: Final[str] = "ran"
EVENT_DELIVERED: Final[str] = "delivered"
EVENT_FINISHED: Final[str] = "finished"
EVENT_FIRST_DELIVERY: Final[str] = "first_delivery"
EVENTS: Final[frozenset[str]] = frozenset(
    {EVENT_RAN, EVENT_DELIVERED, EVENT_FINISHED, EVENT_FIRST_DELIVERY}
)

# ---------------------------------------------------------------------------
# Stages, hooks, helpers
# ---------------------------------------------------------------------------

HOOK_NAMES: Final[Mapping[str, str]] = {
    "K01": "aelf-hook",
    "K02": "aelf-transcript-logger",
    "K03": "aelf-session-start-hook",
    "K04": "aelf-stop-hook",
    "K05": "aelf-search-tool-hook",
    "K06": "aelf-agent-context-hook",
    "K07": "aelf-pre-issue-hook",
    "K08": "aelf-claude-memory-mirror",
    "K09": "aelf-pre-compact-hook",
    "K10": "aelf-commit-ingest",
}
"""Hook stage to the console script name the timing line carries."""

HELPER_SIDECAR_WARM: Final[str] = "sidecar_warm"
HELPER_CORE_GATE: Final[str] = "core_gate_background"
HELPER_INGEST: Final[str] = "ingest-transcript"
HELPER_NAMES: Final[frozenset[str]] = frozenset(
    {HELPER_SIDECAR_WARM, HELPER_CORE_GATE, HELPER_INGEST}
)
"""The K11 helper names the timing line carries."""

NO_STORE: Final[str] = ""
"""Pass as `store_path` when the caller's own lookup found no store. The
run skips the lookup, writes no counter line, and still writes its timing
line."""

LEFT_OUT_STAGES: Final[frozenset[str]] = frozenset()
"""Stages a build leaves out. `aelf status` shows each of their rows as
`no counter`. Empty in the full build."""

FAST_PATH_STAGES: Final[frozenset[str]] = frozenset({"K02", "K05", "K06", "K07", "K08"})
"""Stages that lock through `aelfrice.file_lock` and find the store through
`aelfrice.feature_store_path`, which runs no git."""

STAGE_ROWS: Final[Mapping[str, frozenset[str]]] = {
    "K01": frozenset(
        {"H01"}
        | {f"L{n:02d}" for n in range(1, 19) if n != 15}
        | {f"P{n:02d}" for n in range(1, 19) if n != 15}
        | {"A01", "A02", "A03", "A04", "F01", "F04", "F05"}
    ),
    "K02": frozenset({"H04", "W04", "W05", "B01"}),
    "K03": frozenset({"H02", "B05", "B06", "B07"}),
    "K04": frozenset({"H03", "P15", "B02", "B03", "B04"}),
    "K05": frozenset({"H06", "H07"}),
    "K06": frozenset({"H10"}),
    "K07": frozenset({"H08"}),
    "K08": frozenset({"H09"}),
    "K09": frozenset({"H05"}),
    "K10": frozenset({"H11"}),
    "K11": frozenset({"W01", "W02", "W03"}),
}
"""Rows whose ran line each stage writes. The stage's setting governs them."""

HELPER_FINISHED_ROWS: Final[Mapping[str, str]] = {
    HELPER_INGEST: "B01",
    HELPER_CORE_GATE: "B02",
    HELPER_SIDECAR_WARM: "B05",
}
"""The row each helper writes its `finished` line for. The starting hook's
setting governs it (B01 by C02, B02 by C04, B05 by C03)."""

HELPER_STORE_WRITER_ROWS: Final[frozenset[str]] = frozenset({"W01", "W02", "W03"})
"""Rows only the ingest helper writes, under C11."""

HELPER_ROWS: Final[Mapping[str, frozenset[str]]] = {
    HELPER_INGEST: frozenset({"B01"}) | HELPER_STORE_WRITER_ROWS,
    HELPER_CORE_GATE: frozenset({"B02"}),
    HELPER_SIDECAR_WARM: frozenset({"B05"}),
}
"""Every row each helper writes: its `finished` row, and for the ingest
helper the store-writer rows."""

COMMAND_ROWS: Final[Mapping[str, frozenset[str]]] = {
    "confirm": frozenset({"F05"}),
    "search": frozenset({"L15"}),
    "reason": frozenset({"L15"}),
    "graph": frozenset({"L15"}),
    "export-canvas": frozenset({"L15"}),
}
"""The `aelf` commands that write counter lines, and the rows each writes."""

# ---------------------------------------------------------------------------
# Settings C01 to C12
# ---------------------------------------------------------------------------

TOML_SECTION: Final[str] = "feature_counters"


class CounterSetting:
    """One counter setting row of the status table.

    A plain class rather than a dataclass or NamedTuple, whose imports
    would add to the counter time on the hook path.

    Attributes:
        id: The row ID, `C01` to `C12`.
        stage: The stage it switches, `K01` to `K11`, or `L15` for C12.
        env: The env switch. Env wins over TOML.
        toml_key: The key in the `[feature_counters]` table.
        default: The state with neither set. Every setting defaults on.
    """

    __slots__ = ("default", "env", "id", "stage", "toml_key")

    def __init__(
        self, *, id: str, stage: str, env: str, toml_key: str, default: bool = True
    ) -> None:
        self.id = id
        self.stage = stage
        self.env = env
        self.toml_key = toml_key
        self.default = default

    def __repr__(self) -> str:
        return f"CounterSetting(id={self.id!r}, env={self.env!r}, toml_key={self.toml_key!r})"


SETTINGS: Final[tuple[CounterSetting, ...]] = tuple(
    CounterSetting(
        id=f"C{n:02d}",
        stage=f"K{n:02d}",
        env=f"AELFRICE_COUNTERS_K{n:02d}",
        toml_key=f"k{n:02d}",
    )
    for n in range(1, 12)
) + (
    CounterSetting(id="C12", stage="L15", env="AELFRICE_COUNTERS_L15", toml_key="l15"),
)
"""C01 to C12, in table order."""

SETTINGS_BY_ID: Final[Mapping[str, CounterSetting]] = {s.id: s for s in SETTINGS}
SETTING_BY_STAGE: Final[Mapping[str, CounterSetting]] = {s.stage: s for s in SETTINGS}

ROW_SETTING: Final[Mapping[str, str]] = {
    **{
        row: SETTING_BY_STAGE[stage].id
        for stage, rows in STAGE_ROWS.items()
        for row in rows
    },
    "L15": "C12",
}
"""Row ID to the ID of its governing setting. Rows absent here (F02, F03,
B08, G01 to G03, C01 to C12) have no governing counter setting."""


def setting_enabled(
    setting_id: str,
    start: StrPath | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Whether a counter setting is on.

    The env switch wins when it holds a true value (`1`, `true`, `yes`,
    `on`) or a false one (`0`, `false`, `no`, `off`), case and spaces
    ignored. Otherwise the `[feature_counters]` key in the nearest
    `.aelfrice.toml` (`config_discovery.discover_config(start)`) wins
    when it is a bool. Otherwise the default, on.

    Args:
        setting_id: `C01` to `C12`.
        start: Folder the TOML walk starts from; None for the cwd.
        env: Environment to read; None for `os.environ`.

    Returns:
        True when the setting is on.

    Raises:
        KeyError: `setting_id` names no setting.
    """
    setting = SETTINGS_BY_ID[setting_id]
    return _SettingsReader(start, env).enabled(setting)


def settings_state(
    start: StrPath | None = None, *, env: Mapping[str, str] | None = None
) -> dict[str, bool]:
    """Every setting's state, keyed `C01` to `C12`, from one TOML read."""
    reader = _SettingsReader(start, env)
    return {s.id: reader.enabled(s) for s in SETTINGS}


def row_enabled(
    row: str, start: StrPath | None = None, *, env: Mapping[str, str] | None = None
) -> bool:
    """Whether `row`'s governing setting is on. True for a row with none."""
    setting_id = ROW_SETTING.get(row)
    if setting_id is None:
        return True
    return setting_enabled(setting_id, start, env=env)


_ENV_TRUE: Final[frozenset[str]] = frozenset({"1", "true", "yes", "on"})
_ENV_FALSE: Final[frozenset[str]] = frozenset({"0", "false", "no", "off"})
_TOML_NEEDLE: Final[bytes] = TOML_SECTION.encode("ascii")


class _SettingsReader:
    """Reads settings with one TOML read, made only when an env value
    doesn't decide and the config file names the section."""

    def __init__(self, start: StrPath | None, env: Mapping[str, str] | None) -> None:
        self._start = None if start is None else os.fspath(start)
        self._env: Mapping[str, str] = os.environ if env is None else env
        self._table: dict[str, Any] | None = None

    def enabled(self, setting: CounterSetting) -> bool:
        raw = self._env.get(setting.env)
        if raw is not None:
            norm = raw.strip().lower()
            if norm in _ENV_TRUE:
                return True
            if norm in _ENV_FALSE:
                return False
        value = self._toml().get(setting.toml_key)
        if isinstance(value, bool):
            return value
        return setting.default

    def _toml(self) -> dict[str, Any]:
        if self._table is None:
            self._table = _read_toml_section(self._start)
        return self._table


def _read_toml_section(start: str | None) -> dict[str, Any]:
    """The `[feature_counters]` table of the nearest `.aelfrice.toml`, or {}.

    A file that can't be read or parsed, or a section that isn't a table,
    reads as {}. The file is parsed only when its bytes name the section.
    """
    from aelfrice.feature_store_path import find_config

    config = find_config(start)
    if config is None:
        return {}
    try:
        with open(config, "rb") as fh:
            raw = fh.read()
    except OSError:
        return {}
    if _TOML_NEEDLE not in raw:
        return {}
    import tomllib

    try:
        parsed: dict[str, Any] = tomllib.loads(raw.decode("utf-8", errors="replace"))
    except (tomllib.TOMLDecodeError, RecursionError):
        return {}
    section: Any = parsed.get(TOML_SECTION)
    if not isinstance(section, dict):
        return {}
    return cast("dict[str, Any]", section)


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------


def counters_log_path(store_path: StrPath) -> Path:
    """`feature_counters.jsonl` beside `store_path` (the `memory.db` path)."""
    from pathlib import Path

    return Path(_log_file(store_path))


def _log_file(store_path: StrPath) -> str:
    return os.path.join(os.path.dirname(os.fspath(store_path)), COUNTERS_LOG_NAME)


def _store_list_file() -> str:
    return os.path.join(os.path.expanduser("~"), STORE_LIST_DIRNAME, STORE_LIST_NAME)


def store_list_path() -> Path:
    """`<HOME>/.aelfrice/stores.jsonl`, with HOME read at call time."""
    from pathlib import Path

    return Path(_store_list_file())


def format_ts(epoch: float) -> str:
    """`epoch` as `YYYY-MM-DDTHH:MM:SS.ffffffZ`, UTC."""
    secs, micros = divmod(int(epoch * 1_000_000), 1_000_000)
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(secs)) + f".{micros:06d}Z"


def _utc_date(epoch: float) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(epoch))


def parse_ts(value: object) -> float | None:
    """A line's `ts` as epoch seconds, or None when it isn't a UTC ISO time.

    Accepts the form `format_ts` writes and the whole-second
    `YYYY-MM-DDTHH:MM:SSZ` form.
    """
    if not isinstance(value, str) or not value.endswith("Z"):
        return None
    import datetime

    try:
        parsed = datetime.datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.utcoffset() != datetime.timedelta(0):
        return None
    return parsed.timestamp()


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


class _RunSpec(NamedTuple):
    """Initialisation parameters for `CounterRun`."""

    kind: str
    stage: str
    name: str
    rows: frozenset[str]
    store_path: StrPath | None
    start: StrPath | None
    fast: bool
    started: float | None


class CounterRun:
    """One process's counter state: a hook run, a helper run, or a command run.

    Built only by `begin_hook_run`, `begin_helper_run`, or
    `begin_command_run`. The newest run is `current_run()`.

    A run with no store (the lookup failed, or the store folder is
    missing) writes nothing and creates nothing. A hook run also writes
    nothing unless the store file itself exists. Every write is
    best-effort: an `OSError` drops the line and the hook goes on.
    """

    stage: str
    """`K01` to `K11`, or `command`."""

    name: str
    """The hook name, helper name, or command name."""

    store_path: str | None
    """The store path this run's lines go beside, as a string, or None."""

    def __init__(self, spec: _RunSpec) -> None:
        self.stage = spec.stage
        self.name = spec.name
        self.store_path: str | None = None
        self._kind = spec.kind
        self._rows = spec.rows
        self._fast = spec.fast
        self._settings = _SettingsReader(spec.start, None)
        self._setting_cache: dict[str, bool] = {}
        self._once: set[tuple[str, str]] = set()
        self._buffer: list[bytes] = []
        self._batch_depth = 0
        self._clocking = False
        self._counter_s = 0.0
        self._join_ms: float | None = None
        self._trim_ms: float | None = None
        self._joined = True
        self._done = False
        self._started = spec.started
        # The previous run's last flush spends its own budget and time, not
        # this run's: it finishes before this run's budget is set, and the
        # time it takes is left out of this run's `counter_ms`.
        spent = _finish_current()
        if self._started is not None:
            self._started += spent
        _reset_lock_budget()
        self._open(spec.store_path, spec.start)

    # -- timing ---------------------------------------------------------

    @contextmanager
    def span(self) -> Generator[None]:
        """Add the block's time to `counter_ms`. For counter code outside
        this module, such as the caller check in shared code."""
        with self._span(time.perf_counter()):
            yield

    @contextmanager
    def _span(self, t0: float) -> Generator[None]:
        """Add the time from `t0` to the block's end, unless a span is open."""
        if self._clocking:
            yield
            return
        self._clocking = True
        try:
            yield
        finally:
            self._counter_s += time.perf_counter() - t0
            self._clocking = False

    @contextmanager
    def _excluded(self) -> Generator[list[float]]:
        """Time a join or trim: its span is taken back out of `counter_ms`
        and handed to the caller in milliseconds."""
        box: list[float] = []
        t0 = time.perf_counter()
        try:
            yield box
        finally:
            elapsed = time.perf_counter() - t0
            if self._clocking:
                self._counter_s -= elapsed
            box.append(elapsed * 1000.0)

    # -- writes ---------------------------------------------------------

    def _log_ready(self) -> str | None:
        """The counters log, when the store folder exists."""
        if self.store_path is None:
            return None
        log = _log_file(self.store_path)
        return log if os.path.isdir(os.path.dirname(log)) else None

    def writes(self, row: str) -> bool:
        """True when this run may write `row`'s lines now.

        The row must belong to this run (its stage's rows, its helper's
        rows, or its command's rows), and its governing setting, read once
        at the run's start, must be on.
        """
        if row not in self._rows:
            return False
        setting_id = ROW_SETTING.get(row)
        if setting_id is None:
            return True
        cached = self._setting_cache.get(setting_id)
        if cached is None:
            cached = self._settings.enabled(SETTINGS_BY_ID[setting_id])
            self._setting_cache[setting_id] = cached
        return cached

    def record(
        self, row: str, event: str, *, once: bool = False, **extra: object
    ) -> bool:
        """Append one line for `row`, when `writes(row)` allows it.

        Args:
            row: The row ID.
            event: One of `EVENTS`.
            once: Write at most one line per run for this row and event
                (F05's ran and delivered lines).
            **extra: Extra fields, only for H04 ran (`turn_log_dir`,
                `session`) and B05 finished (`outcome`).

        Returns:
            True when the line was written or buffered.
        """
        with self.span():
            if (
                self._done
                or self.store_path is None
                or event not in EVENTS
                or not self.writes(row)
            ):
                return False
            if once:
                key = (row, event)
                if key in self._once:
                    return False
                self._once.add(key)
            stamp = format_ts(time.time())
            if extra:
                import json

                line: dict[str, object] = {"feature": row, "ts": stamp, "event": event}
                line.update(extra)
                try:
                    text = json.dumps(line, ensure_ascii=False, default=str)
                except (TypeError, ValueError):
                    return False
            else:
                # Row IDs, events, and the stamp hold no character JSON
                # escapes, so this is the text `json.dumps` gives, without
                # loading `json` on the hook path.
                text = f'{{"feature": "{row}", "ts": "{stamp}", "event": "{event}"}}'
            try:
                data = (text + "\n").encode("utf-8")
            except UnicodeError:
                return False
            self._buffer.append(data)
            if not self._batch_depth:
                self._flush()
            return True

    def ran(self, row: str, *, once: bool = False, **extra: object) -> bool:
        """`record(row, "ran", once=once, **extra)`."""
        return self.record(row, EVENT_RAN, once=once, **extra)

    def delivered(self, row: str, *, once: bool = False) -> bool:
        """`record(row, "delivered", once=once)`."""
        return self.record(row, EVENT_DELIVERED, once=once)

    def finished(self, row: str, **extra: object) -> bool:
        """`record(row, "finished", **extra)`."""
        return self.record(row, EVENT_FINISHED, once=False, **extra)

    def first_delivery(self, row: str) -> bool:
        """`record(row, "first_delivery")`. Call it with every write to the
        row's own log (H02, H07, B06), with no check."""
        return self.record(row, EVENT_FIRST_DELIVERY)

    @contextmanager
    def batched(self) -> Generator[None]:
        """Buffer lines inside the block and write them under one lock at
        its end. Flush before starting a helper."""
        self._batch_depth += 1
        try:
            yield
        finally:
            self._batch_depth -= 1
            if not self._batch_depth:
                self.flush()

    def flush(self) -> None:
        """Write any buffered lines now, under one lock."""
        with self.span():
            self._flush()

    def _flush(self) -> None:
        if not self._buffer:
            return
        data = b"".join(self._buffer)
        self._buffer.clear()
        log = self._log_ready()
        if log is None:
            return
        try:
            with _counters_lock(log, fast=self._fast):
                _append(log, data)
        except OSError:
            return

    # -- join, trim, finish ---------------------------------------------

    def _open(self, store_path: StrPath | None, start: StrPath | None) -> None:
        """Find the store and, for a hook run, check the marker and trim.

        The span counts from `started`, so the caller's import of this
        module is inside `counter_ms`; the trim is taken back out.
        """
        t0 = time.perf_counter() if self._started is None else self._started
        with self._span(t0):
            if store_path is None:
                self.store_path = _resolve_store(start, fast=self._fast)
            else:
                self.store_path = os.fspath(store_path) or None
            if self._kind == _KIND_HOOK:
                # A hook run beside a store file that doesn't exist yet
                # writes nothing: no counters log, lock, or trim stamp.
                if self.store_path is not None and not os.path.exists(self.store_path):
                    self.store_path = None
                self._check_marker()
                self._maybe_trim()

    def _check_marker(self) -> None:
        if self.store_path is None:
            return
        self._joined = os.path.exists(
            os.path.join(os.path.dirname(self.store_path), JOIN_MARKER_NAME)
        )

    def join_store(self) -> None:
        """Join the store list if the marker is absent. Hook runs only.

        Call it once the hook has opened the store read-write. Timed as
        `join_ms`, outside `counter_ms`. A no-op for helpers, commands, a
        store already joined, or a run with no store.
        """
        with self.span():
            store = self.store_path
            if (
                self._kind != _KIND_HOOK
                or self._joined
                or store is None
                or self._log_ready() is None
            ):
                return
            with self._excluded() as box:
                self._joined = True
                _join(store, fast=self._fast)
            self._join_ms = box[0]

    def _maybe_trim(self) -> None:
        log = self._log_ready()
        if log is None:
            return
        now = time.time()
        today = _utc_date(now)
        stamp = os.path.join(os.path.dirname(log), TRIM_STAMP_NAME)
        if _read_stamp(stamp) == today:
            return
        with self._excluded() as box:
            try:
                with _counters_lock(log, fast=self._fast):
                    if _read_stamp(stamp) != today:
                        _trim(log, now)
                        _write_atomic(stamp, (today + "\n").encode("ascii"))
            except OSError:
                # Fail-soft: skip daily trim when lock or filesystem fails.
                pass
        self._trim_ms = box[0]

    def _finish_at_exit(self) -> None:
        """`finish`, registered with `atexit`. Any error is dropped, so a
        counter fault prints nothing at exit."""
        try:
            self.finish()
        except Exception:  # noqa: BLE001, S110 - counting never changes the output
            pass

    def finish(self) -> None:
        """End the run: flush, stop the clock, clear `current_run()` when
        it is this run, and write the timing line when
        `AELFRICE_COUNTERS_TIMING` names an absolute path. Idempotent;
        `_finish_at_exit` calls it at exit when the run begins. A command
        calls it when it returns, so a later caller in the same process
        doesn't write through this run."""
        global _current
        if self._done:
            return
        self.flush()
        self._done = True
        atexit.unregister(self._finish_at_exit)
        if _current is self:
            _current = None
        if self._kind == _KIND_COMMAND or self._started is None:
            return
        target = os.environ.get(TIMING_ENV, "")
        if not target or not os.path.isabs(target):
            return
        import json

        line = {
            "hook": self.name,
            "pid": os.getpid(),
            "ts": format_ts(time.time()),
            "counter_ms": round(self._counter_s * 1000.0, 4),
            "join_ms": None if self._join_ms is None else round(self._join_ms, 4),
            "trim_ms": None if self._trim_ms is None else round(self._trim_ms, 4),
        }
        try:
            _append(target, (json.dumps(line) + "\n").encode("utf-8"))
        except OSError:
            # Fail-soft: timing log write errors never block hook exit.
            pass


_KIND_HOOK: Final[str] = "hook"
_KIND_HELPER: Final[str] = "helper"
_KIND_COMMAND: Final[str] = "command"

_current: CounterRun | None = None

_lock_wait_left: float = LOCK_WAIT_S
"""What is left of the current run's lock-wait budget."""


def _finish_current() -> float:
    """Finish and clear `current_run()`, if any; return the seconds spent.

    Any error from its finish is dropped and the run is cleared anyway, so
    the run being built always begins and no later begin meets the stale
    run.
    """
    global _current
    if _current is None:
        return 0.0
    t0 = time.perf_counter()
    try:
        _current.finish()
    except Exception:  # noqa: BLE001, S110 - a counter error never stops the next run
        pass
    _current = None
    return time.perf_counter() - t0


def _reset_lock_budget() -> None:
    """Give a new run the whole lock-wait budget."""
    global _lock_wait_left
    _lock_wait_left = LOCK_WAIT_S


def _append(path: str, data: bytes) -> None:
    """Append `data` with one `write` on an `O_APPEND` descriptor.

    The log is created owner-only, like the lock beside it.
    """
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)


def _write_atomic(path: str, data: bytes) -> None:
    """Write `data` to a temp file beside `path`, then rename it over."""
    tmp = f"{path}.tmp.{os.getpid()}"
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            # Best-effort cleanup of temp file before re-raising.
            pass
        raise


@contextmanager
def _counters_lock(target: str, *, fast: bool) -> Generator[None]:
    """The lock on `<target>.lock`, waiting at most what is left of the
    run's `LOCK_WAIT_S` budget, and trying once when none is left.

    Fast-path stages take `file_lock`'s lock directly; the rest take
    `session_ring.exclusive_file_lock`, which is built on it, so both
    exclude each other on the same file. A wait that runs out raises
    `TimeoutError`, an `OSError`, so every caller skips its counter work.
    """
    global _lock_wait_left
    t0 = time.monotonic()
    budget = _lock_wait_left
    if not fast:
        from pathlib import Path

        from aelfrice.session_ring import exclusive_file_lock

        try:
            with exclusive_file_lock(Path(target), timeout=budget):
                _lock_wait_left = max(0.0, budget - (time.monotonic() - t0))
                yield
        except TimeoutError:
            _lock_wait_left = 0.0
            raise
        return
    from aelfrice import file_lock

    lock_path = target + ".lock"
    fd: int | None = None
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    except OSError:
        # Fail-soft: fall through unlocked if the lock file cannot be opened.
        pass
    if fd is not None:
        try:
            _lock_until(fd, t0 + budget)
            _lock_wait_left = max(0.0, budget - (time.monotonic() - t0))
        except TimeoutError:
            _lock_wait_left = 0.0
            os.close(fd)
            raise
        except OSError:
            # Unlocked fall-through, as exclusive_file_lock does: a write
            # is not dropped because this file system can't lock.
            pass
    try:
        yield
    finally:
        if fd is not None:
            try:
                file_lock.unlock(fd)
            except OSError:
                # Best-effort unlock; closing fd below releases the lock too.
                pass
            try:
                os.close(fd)
            except OSError:
                # Best-effort descriptor close during cleanup.
                pass


def _lock_until(fd: int, deadline: float) -> None:
    """Take the exclusive lock on `fd`, or raise `TimeoutError` once
    `time.monotonic()` passes `deadline`. Tries at least once."""
    from aelfrice import file_lock

    while True:
        try:
            file_lock.try_lock_exclusive(fd)
            return
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise TimeoutError("counters lock held past the wait bound") from None
            time.sleep(_LOCK_POLL_S)


def _read_stamp(stamp: str) -> str | None:
    try:
        with open(stamp, encoding="ascii", errors="replace") as fh:
            return fh.read().strip()
    except OSError:
        return None


def _trim(log: str, now: float) -> None:
    """Drop every line whose `ts` is more than 7 days before `now`, and
    every line with no `ts` that `parse_ts` reads, since status skips
    those. Runs under the counters-log lock.
    """
    try:
        with open(log, "rb") as fh:
            raw = fh.read()
    except FileNotFoundError:
        return
    cutoff = now - RETENTION_DAYS * 86400
    kept: list[bytes] = []
    dropped = 0
    for line in raw.splitlines(keepends=True):
        ts = _line_ts(line)
        if ts is None or ts < cutoff:
            dropped += 1
            continue
        kept.append(line if line.endswith(b"\n") else line + b"\n")
    if dropped:
        _write_atomic(log, b"".join(kept))


def _json_obj(line: bytes | str) -> dict[str, Any] | None:
    """`line` parsed as a JSON object, or None."""
    import json

    try:
        obj: Any = json.loads(line)
    except (ValueError, RecursionError):
        return None
    return cast("dict[str, Any]", obj) if isinstance(obj, dict) else None


def _line_ts(line: bytes) -> float | None:
    obj = _json_obj(line)
    return None if obj is None else parse_ts(obj.get("ts"))


def _join(store_path: str, *, fast: bool) -> None:
    """Append the store to the list and write its marker."""
    import json

    listed = _store_list_file()
    path = os.path.abspath(store_path)
    line = json.dumps({"path": path, "ts": format_ts(time.time())}, ensure_ascii=False)
    try:
        data = (line + "\n").encode("utf-8")
    except UnicodeError:
        return
    try:
        os.makedirs(os.path.dirname(listed), exist_ok=True)
        with _counters_lock(listed, fast=fast):
            _append(listed, data)
        _write_atomic(
            os.path.join(os.path.dirname(path), JOIN_MARKER_NAME),
            (format_ts(time.time()) + "\n").encode("ascii"),
        )
    except OSError:
        return


def _resolve_store(start: StrPath | None, *, fast: bool) -> str | None:
    """The store path for a run that wasn't handed one, or None on error."""
    try:
        if fast:
            from aelfrice.feature_store_path import store_path

            return store_path(start)
        from pathlib import Path

        from aelfrice.db_paths import db_path

        return str(db_path(None if start is None else Path(start)))
    except Exception:  # noqa: BLE001 - a lookup failure means no lines, never a crash
        return None


def _begin(run: CounterRun) -> CounterRun:
    """Set `run` as `current_run()`; its constructor has finished the
    previous one."""
    global _current
    _current = run
    atexit.register(run._finish_at_exit)  # pyright: ignore[reportPrivateUsage]
    return run


def begin_hook_run(
    stage: str,
    *,
    started: float,
    store_path: StrPath | None = None,
    start: StrPath | None = None,
) -> CounterRun:
    """Start a hook run's counters: settings, marker check, stamp check, trim.

    Runs the marker check and the stamp check in every call, and the trim
    on the day's first run, whatever the settings say.

    Args:
        stage: `K01` to `K10`.
        started: `time.perf_counter()` read before the caller's first
            import of this module.
        store_path: The store path the hook already resolved, or
            `NO_STORE` when its own lookup found none: the run then writes
            no counter line but still writes its timing line. When None,
            fast-path stages look it up with `feature_store_path`, and
            the others with `db_paths.db_path(start)`.
        start: The folder the store and TOML lookups start from; None for
            the cwd.

    Returns:
        The run, also set as `current_run()`.
    """
    run = CounterRun(_RunSpec(
        kind=_KIND_HOOK,
        stage=stage,
        name=HOOK_NAMES.get(stage, stage),
        rows=STAGE_ROWS.get(stage, frozenset()),
        store_path=store_path,
        start=start,
        fast=stage in FAST_PATH_STAGES,
        started=started,
    ))
    return _begin(run)


def begin_helper_run(
    helper: str,
    *,
    started: float,
    store_path: StrPath | None = None,
    start: StrPath | None = None,
) -> CounterRun:
    """Start a K11 helper run. Helpers never join or trim.

    Args:
        helper: One of `HELPER_NAMES`. The ingest helper must call this
            only when its argv carries `HELPER_FLAG`.
        started: As for `begin_hook_run`.
        store_path: The store path the helper already resolved; None to
            resolve with `db_paths.db_path(start)`.
        start: As for `begin_hook_run`.
    """
    run = CounterRun(_RunSpec(
        kind=_KIND_HELPER,
        stage="K11",
        name=helper,
        rows=HELPER_ROWS.get(helper, frozenset()),
        store_path=store_path,
        start=start,
        fast=False,
        started=started,
    ))
    return _begin(run)


def begin_command_run(
    command: str,
    *,
    store_path: StrPath | None = None,
    start: StrPath | None = None,
) -> CounterRun:
    """Start an `aelf` command's counters. No join, trim, or timing line.

    Args:
        command: A key of `COMMAND_ROWS`.
        store_path: The store the command uses; None to resolve with
            `db_paths.db_path(start)`.
        start: As for `begin_hook_run`.
    """
    run = CounterRun(_RunSpec(
        kind=_KIND_COMMAND,
        stage=_KIND_COMMAND,
        name=command,
        rows=COMMAND_ROWS.get(command, frozenset()),
        store_path=store_path,
        start=start,
        fast=False,
        started=None,
    ))
    return _begin(run)


def current_run() -> CounterRun | None:
    """The run this process began last, or None."""
    return _current


# ---------------------------------------------------------------------------
# Readers for `aelf status`
# ---------------------------------------------------------------------------


class StoreList:
    """The store list as `aelf status --all-stores` reads it.

    Attributes:
        state: `ok`, `missing`, or `unreadable`.
        paths: Distinct `path` strings in byte order.
        skipped: Lines that weren't JSON objects with a `path` string.
    """

    __slots__ = ("paths", "skipped", "state")

    def __init__(self, *, state: str, paths: tuple[str, ...], skipped: int) -> None:
        self.state = state
        self.paths = paths
        self.skipped = skipped

    def __repr__(self) -> str:
        return f"StoreList(state={self.state!r}, paths={self.paths!r}, skipped={self.skipped!r})"


def read_store_list() -> StoreList:
    """Read `store_list_path()`. Never writes."""

    try:
        with open(_store_list_file(), "rb") as fh:
            raw = fh.read()
    except FileNotFoundError:
        return StoreList(state="missing", paths=(), skipped=0)
    except OSError:
        return StoreList(state="unreadable", paths=(), skipped=0)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return StoreList(state="unreadable", paths=(), skipped=0)
    found: set[str] = set()
    skipped = 0
    for line in text.splitlines():
        obj = _json_obj(line)
        path: Any = None if obj is None else obj.get("path")
        if not isinstance(path, str) or not path:
            skipped += 1
            continue
        found.add(path)
    ordered = sorted(found, key=lambda p: p.encode("utf-8", "surrogatepass"))
    return StoreList(state="ok", paths=tuple(ordered), skipped=skipped)


def read_counter_lines(store_path: StrPath) -> list[dict[str, object]] | None:
    """Every parsable line of the store's counters log, in file order.

    Returns None when the log doesn't exist or can't be read. Lines that
    aren't JSON objects with string `feature` and `event` and a `ts` that
    `parse_ts` reads are skipped. The next trim drops a line with no such
    `ts`; it keeps a line with a readable `ts` and no string `feature` or
    `event` until the line is more than 7 days old.
    """

    try:
        with open(_log_file(store_path), "rb") as fh:
            raw = fh.read()
    except OSError:
        return None
    out: list[dict[str, object]] = []
    for line in raw.splitlines():
        rec = _json_obj(line)
        if (
            rec is not None
            and isinstance(rec.get("feature"), str)
            and isinstance(rec.get("event"), str)
            and parse_ts(rec.get("ts")) is not None
        ):
            out.append(rec)
    return out
