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
  file, so the two exclude each other.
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

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final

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


@dataclass(frozen=True)
class CounterSetting:
    """One counter setting row (DESIGN.md section 10.7b).

    Attributes:
        id: The row ID, `C01` to `C12`.
        stage: The stage it switches, `K01` to `K11`, or `L15` for C12.
        env: The env switch. Env wins over TOML.
        toml_key: The key in the `[feature_counters]` table.
        default: The state with neither set. Every setting defaults on.
    """

    id: str
    stage: str
    env: str
    toml_key: str
    default: bool = True


SETTINGS: Final[tuple[CounterSetting, ...]] = tuple(
    CounterSetting(
        id=f"C{n:02d}",
        stage=f"K{n:02d}",
        env=f"AELFRICE_COUNTERS_K{n:02d}",
        toml_key=f"k{n:02d}",
    )
    for n in range(1, 12)
) + (CounterSetting(id="C12", stage="L15", env="AELFRICE_COUNTERS_L15", toml_key="l15"),)
"""C01 to C12, in table order."""

SETTINGS_BY_ID: Final[Mapping[str, CounterSetting]] = {s.id: s for s in SETTINGS}
SETTING_BY_STAGE: Final[Mapping[str, CounterSetting]] = {s.stage: s for s in SETTINGS}

ROW_SETTING: Final[Mapping[str, str]] = {
    **{row: SETTING_BY_STAGE[stage].id for stage, rows in STAGE_ROWS.items() for row in rows},
    "L15": "C12",
}
"""Row ID to the ID of its governing setting. Rows absent here (F02, F03,
B08, G01 to G03, C01 to C12) have no governing counter setting."""


def setting_enabled(
    setting_id: str,
    start: Path | None = None,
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
    raise NotImplementedError


def settings_state(
    start: Path | None = None, *, env: Mapping[str, str] | None = None
) -> dict[str, bool]:
    """Every setting's state, keyed `C01` to `C12`, from one TOML read."""
    raise NotImplementedError


def row_enabled(
    row: str, start: Path | None = None, *, env: Mapping[str, str] | None = None
) -> bool:
    """Whether `row`'s governing setting is on. True for a row with none."""
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------


def counters_log_path(store_path: Path) -> Path:
    """`feature_counters.jsonl` beside `store_path` (the `memory.db` path)."""
    raise NotImplementedError


def store_list_path() -> Path:
    """`<HOME>/.aelfrice/stores.jsonl`, with HOME read at call time."""
    raise NotImplementedError


def format_ts(epoch: float) -> str:
    """`epoch` as `YYYY-MM-DDTHH:MM:SS.ffffffZ`, UTC."""
    raise NotImplementedError


def parse_ts(value: object) -> float | None:
    """A line's `ts` as epoch seconds, or None when it isn't a UTC ISO time.

    Accepts the form `format_ts` writes and the whole-second
    `YYYY-MM-DDTHH:MM:SSZ` form.
    """
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


class CounterRun:
    """One process's counter state: a hook run, a helper run, or a command run.

    Built only by `begin_hook_run`, `begin_helper_run`, or
    `begin_command_run`. The newest run is `current_run()`.

    A run with no store (the lookup failed, or the store folder is
    missing) writes nothing and creates nothing. Every write is
    best-effort: an `OSError` drops the line and the hook goes on.
    """

    stage: str
    """`K01` to `K11`, or `command`."""

    name: str
    """The hook name, helper name, or command name."""

    store_path: Path | None
    """The store this run's lines go beside, or None."""

    def writes(self, row: str) -> bool:
        """True when this run may write `row`'s lines now.

        The row must belong to this run (its stage's rows, its helper's
        rows, or its command's rows), and its governing setting, read once
        at the run's start, must be on.
        """
        raise NotImplementedError

    def record(self, row: str, event: str, *, once: bool = False, **extra: object) -> bool:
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
        raise NotImplementedError

    def ran(self, row: str, **extra: object) -> bool:
        """`record(row, "ran", **extra)`."""
        raise NotImplementedError

    def delivered(self, row: str) -> bool:
        """`record(row, "delivered")`."""
        raise NotImplementedError

    def finished(self, row: str, **extra: object) -> bool:
        """`record(row, "finished", **extra)`."""
        raise NotImplementedError

    def first_delivery(self, row: str) -> bool:
        """`record(row, "first_delivery")`. Call it with every write to the
        row's own log (H02, H07, B06), with no check."""
        raise NotImplementedError

    @contextmanager
    def batched(self) -> Generator[None]:
        """Buffer lines inside the block and write them under one lock at
        its end. Flush before starting a helper."""
        raise NotImplementedError
        yield  # pragma: no cover

    def flush(self) -> None:
        """Write any buffered lines now, under one lock."""
        raise NotImplementedError

    @contextmanager
    def span(self) -> Generator[None]:
        """Add the block's time to `counter_ms`. For counter code outside
        this module, such as the caller check in shared code."""
        raise NotImplementedError
        yield  # pragma: no cover

    def join_store(self) -> None:
        """Join the store list if the marker is absent. Hook runs only.

        Call it once the hook has opened the store read-write. Timed as
        `join_ms`, outside `counter_ms`. A no-op for helpers, commands, a
        store already joined, or a run with no store.
        """
        raise NotImplementedError

    def finish(self) -> None:
        """Flush, stop the clock, and write the timing line when
        `AELFRICE_COUNTERS_TIMING` names an absolute path. Idempotent;
        also registered with `atexit` when the run begins."""
        raise NotImplementedError


def begin_hook_run(
    stage: str,
    *,
    started: float,
    store_path: Path | None = None,
    start: Path | None = None,
) -> CounterRun:
    """Start a hook run's counters: settings, marker check, stamp check, trim.

    Runs the marker check and the stamp check in every call, and the trim
    on the day's first run, whatever the settings say.

    Args:
        stage: `K01` to `K10`.
        started: `time.perf_counter()` read before the caller's first
            import of this module.
        store_path: The store path the hook already resolved. When None,
            fast-path stages look it up with `feature_store_path`, and
            the others with `db_paths.db_path(start)`.
        start: The folder the store and TOML lookups start from; None for
            the cwd.

    Returns:
        The run, also set as `current_run()`.
    """
    raise NotImplementedError


def begin_helper_run(
    helper: str,
    *,
    started: float,
    store_path: Path | None = None,
    start: Path | None = None,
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
    raise NotImplementedError


def begin_command_run(
    command: str,
    *,
    store_path: Path | None = None,
    start: Path | None = None,
) -> CounterRun:
    """Start an `aelf` command's counters. No join, trim, or timing line.

    Args:
        command: A key of `COMMAND_ROWS`.
        store_path: The store the command uses; None to resolve with
            `db_paths.db_path(start)`.
        start: As for `begin_hook_run`.
    """
    raise NotImplementedError


def current_run() -> CounterRun | None:
    """The run this process began last, or None."""
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Readers for `aelf status`
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StoreList:
    """The store list as `aelf status --all-stores` reads it.

    Attributes:
        state: `ok`, `missing`, or `unreadable`.
        paths: Distinct `path` strings in byte order.
        skipped: Lines that weren't JSON objects with a `path` string.
    """

    state: str
    paths: tuple[str, ...]
    skipped: int


def read_store_list() -> StoreList:
    """Read `store_list_path()`. Never writes."""
    raise NotImplementedError


def read_counter_lines(store_path: Path) -> list[dict[str, object]] | None:
    """Every parsable line of the store's counters log, in file order.

    Returns None when the log doesn't exist. Lines that aren't JSON
    objects with string `feature` and `event` are skipped.
    """
    raise NotImplementedError
