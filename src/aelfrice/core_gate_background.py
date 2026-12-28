"""Label core-gate batches in the background, with no conversation turn (#1741).

The Stop hook records a session-end batch of this session's unlabeled core
candidates, then starts this module as a detached child. The child rebuilds
the batch's classifier prompt from the store, runs the host's `claude` CLI on
its smallest model, and caches the labels the way `aelf core-gate accept`
does. Nothing is written to the hook's stdout, so the user's conversation
gets no turn and sees nothing (#1740 turned the turn-taking path off).

The runner's flags were measured on #1741 before it was built:

- `--tools ""`, `--strict-mcp-config`, `--disable-slash-commands`,
  `--system-prompt`, and the two `CLAUDE_CODE_DISABLE_*` variables keep
  the CLI's own context out of the run. Without them each run carried
  about 51,000-64,000 input tokens; with them, about 2,300.
- `--setting-sources ""` loads none of the user's, project's, or local
  settings files, so no hook, `apiKeyHelper`, or settings `env` block
  reaches the run (verified: the login still authenticates). Managed
  settings an organization deploys still apply.
- `--settings <file>` turns hooks off as well, so the run can't fire
  aelfrice's hooks and recurse. The file holds `{"disableAllHooks":
  true}` and nothing else; it is written per run (`settings_file`) and
  removed when the run returns. The JSON was passed inline before #1761;
  a file keeps it out of the quoting that an npm `claude.cmd` shim on
  Windows passes its arguments through.
- `--no-session-persistence` keeps the run out of the session history.
- Thinking stays on: with it off, agreement with the reference labels fell
  by about 19 points.
- `--max-budget-usd 0.10` caps each run (operator ruling, 2026-10-08).

The labels are the classifier's own: the prompt is `core_gate.build_prompt`
and the reply goes through `core_gate.parse_labels`, the same parser
`aelf core-gate accept` uses. The child's environment drops any API key,
so the run always uses the `claude` login (`runner_env`).

On Windows (#1761) the child starts with `CREATE_NO_WINDOW` and
`CREATE_NEW_PROCESS_GROUP` in place of `start_new_session`, which Popen
ignores there, and runs the CLI with `CREATE_NO_WINDOW`, so neither
opens a console window. The child has a console with no window, which
the python.exe a venv's launcher starts inherits (`spawn`). `find_claude`
resolves `claude` through the `PATHEXT` extensions, so an npm
`claude.cmd` shim is found, and only in the folders named on `PATH`, so
a `claude.cmd` in the project the hook runs in is not. The reply is
decoded as UTF-8 rather than through the ANSI code page. A run that
passes its timeout ends with its whole process tree (`run_bounded`), so
the node process behind a `claude.cmd` doesn't outlive it.

Never raises into the hook. A failed run leaves the batch open; an open
batch claims its beliefs, so no later Stop asks about them, and
`aelf doctor core-gate --emit` batches them again. Unlabeled beliefs keep
today's core rule, so a failure costs nothing but the label.
"""
from __future__ import annotations

import json
import math
import ntpath
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timezone
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Callable, Final, Generator, cast

from aelfrice import launcher
from aelfrice.print_mode import ENV_HOST_ENTRYPOINT

if TYPE_CHECKING:
    from aelfrice.store import MemoryStore

BACKGROUND_ENV: Final[str] = "AELFRICE_CORE_GATE_BACKGROUND"
"""`0`/`false`/`no`/`off` turns background labeling off and
`1`/`true`/`yes`/`on` turns it on, overriding the TOML key in both
directions; any other value falls through to the key."""

BACKGROUND_KEY: Final[str] = "background"
"""`[core_gate] background` in `.aelfrice.toml`. Default `true`."""

MAX_SESSION_USD_ENV: Final[str] = "AELFRICE_CORE_GATE_MAX_SESSION_USD"
MAX_DAILY_USD_ENV: Final[str] = "AELFRICE_CORE_GATE_MAX_DAILY_USD"
MAX_SESSION_RUNS_ENV: Final[str] = "AELFRICE_CORE_GATE_MAX_SESSION_RUNS"
MAX_DAILY_RUNS_ENV: Final[str] = "AELFRICE_CORE_GATE_MAX_DAILY_RUNS"

MAX_SESSION_USD_KEY: Final[str] = "max_session_usd"
MAX_DAILY_USD_KEY: Final[str] = "max_daily_usd"
MAX_SESSION_RUNS_KEY: Final[str] = "max_session_runs"
MAX_DAILY_RUNS_KEY: Final[str] = "max_daily_runs"

DEFAULT_MAX_SESSION_USD: Final[float] = 0.50
DEFAULT_MAX_DAILY_USD: Final[float] = 2.00
DEFAULT_MAX_SESSION_RUNS: Final[int] = 10
DEFAULT_MAX_DAILY_RUNS: Final[int] = 50

CLAUDE_BIN: Final[str] = "claude"
RUNNER_MODEL: Final[str] = "haiku"
RUNNER_BUDGET_USD: Final[str] = "0.10"
RUNNER_TIMEOUT_SECONDS: Final[int] = 300
#: After a timeout, the most `run_bounded` waits for `taskkill`, and then
#: for the run's pipes to close (see `run_bounded`).
RUNNER_KILL_WAIT_SECONDS: Final[int] = 10
RUNNER_SYSTEM_PROMPT: Final[str] = (
    "You label short text snippets. Follow the user's instructions exactly."
)
LOG_FILENAME: Final[str] = "core_gate_background.jsonl"

#: The whole content of the per-run `--settings` file (see `settings_file`).
RUNNER_SETTINGS_JSON: Final[str] = '{"disableAllHooks": true}'
RUNNER_SETTINGS_PREFIX: Final[str] = "aelfrice-core-gate-"

#: All the child's environment keeps of the parent's (see `runner_env`),
#: in upper case. `CLAUDE_CONFIG_DIR` says which `claude` login to read.
RUNNER_ENV_ALLOWED: Final[frozenset[str]] = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "TZ",
    "LANG", "LANGUAGE", "TMPDIR", "TEMP", "TMP",
    "TERM", "COLORTERM", "NO_COLOR", "CLAUDE_CONFIG_DIR",
    "LC_ALL", "LC_ADDRESS", "LC_COLLATE", "LC_CTYPE", "LC_IDENTIFICATION",
    "LC_MEASUREMENT", "LC_MESSAGES", "LC_MONETARY", "LC_NAME", "LC_NUMERIC",
    "LC_PAPER", "LC_RESPONSE", "LC_TELEPHONE", "LC_TIME",
})

#: The same on Windows, where a process needs these to start or to find
#: its home folder.
RUNNER_ENV_ALLOWED_WINDOWS: Final[frozenset[str]] = frozenset({
    "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "PATHEXT",
    "USERPROFILE", "USERNAME", "HOMEDRIVE", "HOMEPATH", "APPDATA",
    "LOCALAPPDATA", "PROGRAMDATA", "PROGRAMFILES", "PROGRAMFILES(X86)",
    "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE",
})

#: The headless entrypoint the child runs under (see `runner_env`).
RUNNER_ENTRYPOINT: Final[str] = "sdk-cli"

#: Inherited entrypoints `runner_env` replaces with `RUNNER_ENTRYPOINT`.
#: Others, such as a desktop label, also select how the host
#: authenticates, so they are kept.
RUNNER_REPLACED_ENTRYPOINTS: Final[frozenset[str | None]] = frozenset({None, "", "cli"})

#: Outcomes written to the log, one per run.
OUTCOME_ACCEPTED: Final[str] = "accepted"
OUTCOME_NO_BATCH: Final[str] = "no_batch"
OUTCOME_NOT_OPEN: Final[str] = "not_open"
OUTCOME_STALE_VERSION: Final[str] = "stale_version"
OUTCOME_STALE_BELIEF: Final[str] = "stale_belief"
OUTCOME_RUN_FAILED: Final[str] = "run_failed"
OUTCOME_BAD_REPLY: Final[str] = "bad_reply"
OUTCOME_SPAWN_FAILED: Final[str] = "spawn_failed"
OUTCOME_CAP_REACHED: Final[str] = "cap_reached"
OUTCOME_LOG_ERROR: Final[str] = "log_error"
OUTCOME_REFUSED: Final[str] = "refused"
OUTCOME_STORE_ERROR: Final[str] = "store_error"

_NON_RUN_OUTCOMES: Final[frozenset[str]] = frozenset({
    OUTCOME_NO_BATCH,
    OUTCOME_NOT_OPEN,
    OUTCOME_STALE_VERSION,
    OUTCOME_STALE_BELIEF,
    OUTCOME_SPAWN_FAILED,
    OUTCOME_CAP_REACHED,
    OUTCOME_LOG_ERROR,
})
_COST_EPSILON: Final[float] = 1e-9

_ON: Final[frozenset[str]] = frozenset({"1", "true", "yes", "on"})
_OFF: Final[frozenset[str]] = frozenset({"0", "false", "no", "off"})

#: Windows `CreateProcess` flags by value (processthreadsapi.h), used when
#: `subprocess` lacks the name, which it does on every other platform.
_WIN32_CREATION_FLAGS: Final[dict[str, int]] = {
    "DETACHED_PROCESS": 0x00000008,
    "CREATE_NEW_PROCESS_GROUP": 0x00000200,
    "CREATE_NO_WINDOW": 0x08000000,
}

#: The executable extensions `find_claude` tries when `PATHEXT` is unset.
_WIN32_DEFAULT_PATHEXT: Final[str] = ".COM;.EXE;.BAT;.CMD"


def _is_win32() -> bool:
    return sys.platform == "win32"


def _creationflags(*names: str) -> int:
    """The named Windows flags, combined, resolved through `subprocess`."""
    flags = 0
    for name in names:
        flags |= int(getattr(subprocess, name, _WIN32_CREATION_FLAGS[name]))
    return flags


def _env_override(env: dict[str, str] | None) -> bool | None:
    raw = (env if env is not None else os.environ).get(BACKGROUND_ENV)
    if raw is None:
        return None
    norm = raw.strip().lower()
    if norm in _ON:
        return True
    if norm in _OFF:
        return False
    return None


CORE_GATE_CONFIG_SECTION: Final[str] = "core_gate"


def _load_toml(start: Path | None, stderr: IO[str]) -> dict[str, Any]:
    """The nearest `.aelfrice.toml`, parsed, or `{}`. Never raises.

    The same discovery and failure handling as the hook's
    `_load_aelfrice_toml`, kept here because this module must not import
    `aelfrice.hook`, which imports it (#1631 keeps the hook out of import
    cycles).
    """
    import tomllib  # noqa: PLC0415

    from aelfrice.config_discovery import discover_config  # noqa: PLC0415

    try:
        candidate = discover_config(start)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"aelfrice hook: cannot look for .aelfrice.toml: {exc}", file=stderr)
        return {}
    if candidate is None:
        return {}
    try:
        raw = candidate.read_bytes()
    except OSError as exc:
        print(f"aelfrice hook: cannot read {candidate}: {exc}", file=stderr)
        return {}
    try:
        return tomllib.loads(raw.decode("utf-8", errors="replace"))
    except tomllib.TOMLDecodeError as exc:
        print(f"aelfrice hook: malformed TOML in {candidate}: {exc}", file=stderr)
        return {}


def background_enabled(
    env: dict[str, str] | None, start: Path | None, stderr: IO[str],
) -> bool:
    """Whether the Stop hook labels in the background. Default True.

    The env var decides when it holds an on or off value; otherwise
    `[core_gate] background` in the nearest `.aelfrice.toml`. A missing
    file, section, or key reads as the default; a non-bool value reads as
    the default with a stderr trace. Never raises.
    """
    override = _env_override(env)
    if override is not None:
        return override
    section: Any = _load_toml(start, stderr).get(CORE_GATE_CONFIG_SECTION, {})
    if not isinstance(section, dict):
        return True
    val: Any = cast(dict[str, Any], section).get(BACKGROUND_KEY, True)
    if not isinstance(val, bool):
        print(
            f"aelfrice hook: ignoring [{CORE_GATE_CONFIG_SECTION}] "
            f"{BACKGROUND_KEY} (expected bool)",
            file=stderr,
        )
        return True
    return val


@dataclass(frozen=True)
class CoreGateSpendCaps:
    """Configured spend and run caps for background core-gate labeling (#1912)."""

    max_session_usd: float = DEFAULT_MAX_SESSION_USD
    max_daily_usd: float = DEFAULT_MAX_DAILY_USD
    max_session_runs: int = DEFAULT_MAX_SESSION_RUNS
    max_daily_runs: int = DEFAULT_MAX_DAILY_RUNS


@dataclass(frozen=True)
class CoreGateSpendSummary:
    """Spend and run totals read from `core_gate_background.jsonl` (#1912)."""

    log_path: Path | None
    log_exists: bool
    log_readable: bool
    log_error: str | None
    malformed_lines: int
    today_utc: str
    daily_usd: float
    daily_runs: int
    session_id: str | None
    session_usd: float
    session_runs: int
    latest_session_id: str | None = None
    latest_session_usd: float = 0.0
    latest_session_runs: int = 0


@dataclass(frozen=True)
class CoreGateSpendDecision:
    """Result of checking whether a background core-gate run may spawn (#1912)."""

    allowed: bool
    reason: str | None
    message: str | None
    summary: CoreGateSpendSummary
    caps: CoreGateSpendCaps


def _warn(msg: str, stderr: IO[str] | None) -> None:
    """Write a diagnostic line to `stderr`, ignoring closed or broken streams."""
    target = stderr if stderr is not None else sys.stderr
    with suppress(OSError, ValueError):
        print(msg, file=target)


def _parse_nonneg_number(
    raw: object, *, from_env: bool, integer: bool,
) -> float | int | None:
    """Parse a non-negative finite int or float from env (`str`) or TOML."""
    if isinstance(raw, bool):
        return None
    if from_env:
        if not isinstance(raw, str):
            return None
        text = raw.strip()
        if not text:
            return None
        try:
            val: float | int = int(text) if integer else float(text)
        except ValueError:
            return None
    else:
        if integer:
            if not isinstance(raw, int):
                return None
            val = raw
        else:
            if not isinstance(raw, (int, float)):
                return None
            val = float(raw)
    if isinstance(val, float) and not math.isfinite(val):
        return None
    return val if val >= 0 else None


def _resolve_cap(
    env_map: Mapping[str, str],
    get_section: Callable[[], dict[str, Any] | None],
    spec: tuple[str, str, float | int, bool],
    stderr: IO[str] | None,
) -> float | int:
    """Resolve one cap with precedence: env > `[core_gate]` TOML > default."""
    env_name, toml_key, default, integer = spec
    expected = "non-negative int" if integer else "non-negative finite number"
    raw_env = env_map.get(env_name)
    if raw_env is not None and raw_env.strip():
        parsed = _parse_nonneg_number(raw_env, from_env=True, integer=integer)
        if parsed is not None:
            return parsed
        _warn(
            f"aelfrice hook: ignoring {env_name}={raw_env!r} (expected {expected})",
            stderr,
        )
    section = get_section()
    if section is not None and toml_key in section:
        parsed = _parse_nonneg_number(section[toml_key], from_env=False, integer=integer)
        if parsed is not None:
            return parsed
        _warn(
            f"aelfrice hook: ignoring [{CORE_GATE_CONFIG_SECTION}] "
            f"{toml_key} (expected {expected})",
            stderr,
        )
    return default


def load_spend_caps(
    env: Mapping[str, str] | None = None,
    start: Path | None = None,
    stderr: IO[str] | None = None,
) -> CoreGateSpendCaps:
    """Load background core-gate spend and run caps (#1912). Never raises."""
    env_map: Mapping[str, str] = env if env is not None else os.environ
    err = stderr if stderr is not None else sys.stderr
    cached: list[dict[str, Any] | None] = []

    def get_section() -> dict[str, Any] | None:
        if not cached:
            raw_section: Any = _load_toml(start, err).get(CORE_GATE_CONFIG_SECTION)
            cached.append(
                cast(dict[str, Any], raw_section)
                if isinstance(raw_section, dict)
                else None
            )
        return cached[0]

    return CoreGateSpendCaps(
        max_session_usd=float(_resolve_cap(
            env_map, get_section,
            (MAX_SESSION_USD_ENV, MAX_SESSION_USD_KEY, DEFAULT_MAX_SESSION_USD, False),
            err,
        )),
        max_daily_usd=float(_resolve_cap(
            env_map, get_section,
            (MAX_DAILY_USD_ENV, MAX_DAILY_USD_KEY, DEFAULT_MAX_DAILY_USD, False),
            err,
        )),
        max_session_runs=int(_resolve_cap(
            env_map, get_section,
            (MAX_SESSION_RUNS_ENV, MAX_SESSION_RUNS_KEY, DEFAULT_MAX_SESSION_RUNS, True),
            err,
        )),
        max_daily_runs=int(_resolve_cap(
            env_map, get_section,
            (MAX_DAILY_RUNS_ENV, MAX_DAILY_RUNS_KEY, DEFAULT_MAX_DAILY_RUNS, True),
            err,
        )),
    )


def log_path_for(store_path: str) -> Path | None:
    """Return the path to `core_gate_background.jsonl`, or None for `:memory:`."""
    if store_path == ":memory:":
        return None
    return Path(store_path).parent / LOG_FILENAME


def _parse_log_timestamp(raw: object) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        dt = datetime.fromisoformat(raw.strip())
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _parse_log_cost(entry: dict[str, Any]) -> tuple[bool, float]:
    """Return `(valid, cost_usd)` for a log entry."""
    if "cost_usd" in entry:
        raw_cost: object = entry["cost_usd"]
    elif "total_cost_usd" in entry:
        raw_cost = entry["total_cost_usd"]
    else:
        return True, 0.0
    if raw_cost is None:
        return True, 0.0
    if isinstance(raw_cost, bool) or not isinstance(raw_cost, (int, float)):
        return False, 0.0
    val = float(raw_cost)
    if not math.isfinite(val) or val < 0.0:
        return False, 0.0
    return True, val


def _entry_is_run(entry: dict[str, Any], cost: float) -> tuple[bool, bool]:
    """Return `(valid, counts_as_run)` for a parsed log entry."""
    outcome: object = entry.get("outcome")
    if outcome is not None and not isinstance(outcome, str):
        return False, False
    if outcome in _NON_RUN_OUTCOMES:
        return True, False
    if outcome == OUTCOME_STORE_ERROR:
        return True, (cost > 0.0 or "seconds" in entry)
    return True, True


def _resolve_entry_session(
    entry: dict[str, Any],
    batch_sessions: Mapping[str, str] | None,
) -> str | None:
    raw_sid: object = entry.get("session_id")
    if isinstance(raw_sid, str) and raw_sid:
        return raw_sid
    if batch_sessions is not None:
        raw_bid: object = entry.get("batch_id")
        if isinstance(raw_bid, str) and raw_bid:
            return batch_sessions.get(raw_bid)
    return None


def _parse_log_line(
    raw_line: bytes,
    batch_sessions: Mapping[str, str] | None,
) -> tuple[datetime, float, bool, str | None] | None:
    """Parse one non-empty JSONL line; return None if malformed."""
    try:
        text = raw_line.decode("utf-8")
        obj: object = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(obj, dict):
        return None
    entry = cast(dict[str, Any], obj)
    ts = _parse_log_timestamp(entry.get("ts"))
    if ts is None:
        return None
    cost_ok, cost = _parse_log_cost(entry)
    if not cost_ok:
        return None
    outcome_ok, is_run = _entry_is_run(entry, cost)
    if not outcome_ok:
        return None
    return ts, cost, is_run, _resolve_entry_session(entry, batch_sessions)


def summarize_spend(
    store_path: str,
    *,
    session_id: str | None = None,
    now: datetime | None = None,
    batch_sessions: Mapping[str, str] | None = None,
) -> CoreGateSpendSummary:
    """Summarize daily and session spend from `core_gate_background.jsonl` (#1912)."""
    ref = now.astimezone(UTC) if now is not None else datetime.now(UTC)
    today_date = ref.date()
    today_utc = today_date.isoformat()
    path = log_path_for(store_path)
    if path is None:
        return CoreGateSpendSummary(
            log_path=None, log_exists=False, log_readable=True, log_error=None,
            malformed_lines=0, today_utc=today_utc, daily_usd=0.0, daily_runs=0,
            session_id=session_id, session_usd=0.0, session_runs=0,
        )
    try:
        raw_bytes = path.read_bytes()
    except FileNotFoundError:
        return CoreGateSpendSummary(
            log_path=path, log_exists=False, log_readable=True, log_error=None,
            malformed_lines=0, today_utc=today_utc, daily_usd=0.0, daily_runs=0,
            session_id=session_id, session_usd=0.0, session_runs=0,
        )
    except OSError as exc:
        return CoreGateSpendSummary(
            log_path=path, log_exists=True, log_readable=False,
            log_error=f"{type(exc).__name__}: {exc}",
            malformed_lines=0, today_utc=today_utc, daily_usd=0.0, daily_runs=0,
            session_id=session_id, session_usd=0.0, session_runs=0,
        )

    malformed = 0
    daily_usd = 0.0
    daily_runs = 0
    session_totals: dict[str, tuple[float, int]] = {}
    latest_sid: str | None = None
    for raw_line in raw_bytes.splitlines():
        if not raw_line.strip():
            continue
        parsed = _parse_log_line(raw_line, batch_sessions)
        if parsed is None:
            malformed += 1
            continue
        ts, cost, is_run, entry_sid = parsed
        if ts.date() == today_date:
            daily_usd += cost
            if is_run:
                daily_runs += 1
        if entry_sid is not None:
            prev_usd, prev_runs = session_totals.get(entry_sid, (0.0, 0))
            session_totals[entry_sid] = (
                prev_usd + cost,
                prev_runs + (1 if is_run else 0),
            )
            latest_sid = entry_sid

    sess_usd, sess_runs = session_totals.get(session_id, (0.0, 0)) if session_id else (0.0, 0)
    lat_usd, lat_runs = session_totals.get(latest_sid, (0.0, 0)) if latest_sid else (0.0, 0)
    return CoreGateSpendSummary(
        log_path=path,
        log_exists=True,
        log_readable=True,
        log_error=None,
        malformed_lines=malformed,
        today_utc=today_utc,
        daily_usd=round(daily_usd, 6),
        daily_runs=daily_runs,
        session_id=session_id,
        session_usd=round(sess_usd, 6),
        session_runs=sess_runs,
        latest_session_id=latest_sid,
        latest_session_usd=round(lat_usd, 6),
        latest_session_runs=lat_runs,
    )


def evaluate_spend_cap(
    summary: CoreGateSpendSummary, caps: CoreGateSpendCaps,
) -> CoreGateSpendDecision:
    """Decide whether a new background run is allowed under `caps` (#1912)."""
    if not summary.log_readable:
        msg = f"cannot read {summary.log_path} ({summary.log_error})"
        return CoreGateSpendDecision(False, "log_unreadable", msg, summary, caps)
    if summary.malformed_lines > 0:
        msg = (
            f"{summary.malformed_lines} malformed record(s) in "
            f"{summary.log_path}"
        )
        return CoreGateSpendDecision(False, "log_malformed", msg, summary, caps)
    if summary.session_id is not None:
        if summary.session_usd >= caps.max_session_usd - _COST_EPSILON:
            msg = (
                f"session spend cap reached (${summary.session_usd:.2f} >= "
                f"${caps.max_session_usd:.2f})"
            )
            return CoreGateSpendDecision(False, "session_usd_cap", msg, summary, caps)
        if summary.session_runs >= caps.max_session_runs:
            msg = (
                f"session run cap reached ({summary.session_runs} >= "
                f"{caps.max_session_runs})"
            )
            return CoreGateSpendDecision(False, "session_runs_cap", msg, summary, caps)
    if summary.daily_usd >= caps.max_daily_usd - _COST_EPSILON:
        msg = (
            f"daily spend cap reached (${summary.daily_usd:.2f} >= "
            f"${caps.max_daily_usd:.2f})"
        )
        return CoreGateSpendDecision(False, "daily_usd_cap", msg, summary, caps)
    if summary.daily_runs >= caps.max_daily_runs:
        msg = (
            f"daily run cap reached ({summary.daily_runs} >= "
            f"{caps.max_daily_runs})"
        )
        return CoreGateSpendDecision(False, "daily_runs_cap", msg, summary, caps)
    return CoreGateSpendDecision(True, None, None, summary, caps)


def check_spend_cap(
    store_path: str,
    *,
    session_id: str | None = None,
    env: Mapping[str, str] | None = None,
    start: Path | None = None,
    stderr: IO[str] | None = None,
    store: "MemoryStore | None" = None,
) -> CoreGateSpendDecision:
    """Read `core_gate_background.jsonl` + caps and decide if a run may start (#1912)."""
    caps = load_spend_caps(env=env, start=start, stderr=stderr)
    batch_sessions = store.core_gate_batch_sessions() if store is not None else None
    summary = summarize_spend(
        store_path, session_id=session_id, batch_sessions=batch_sessions,
    )
    return evaluate_spend_cap(summary, caps)


def find_claude() -> str | None:
    """Path of the host's `claude` CLI, or None when it isn't on PATH.

    On Windows (#1761) it asks for `claude` with each `PATHEXT` extension
    in turn, so the native installer's `claude.exe` and the npm shim
    `claude.cmd` both resolve, and the first extension found anywhere on
    PATH wins. It never asks for the bare name: npm installs an
    extensionless `sh` script beside the shim, which `CreateProcess` can't
    start, and Python 3.12.0's `which` tries the bare name first.

    Each lookup goes through `launcher.which_on_path` (#1412), because
    `shutil.which` on Windows searches the working directory before PATH,
    and the Stop hook's working directory is the user's project. A hit
    outside the PATH folders is dropped, so a `claude.cmd` planted in the
    project never runs. It still hides the PATH `claude` with its
    extension, and the loop moves on to the next extension: this returns
    a PATH `claude` with a later extension when there is one, which can
    differ from the one the user's shell runs, and None otherwise.
    """
    if not _is_win32():
        return shutil.which(CLAUDE_BIN)
    pathext = os.environ.get("PATHEXT") or _WIN32_DEFAULT_PATHEXT
    for ext in pathext.split(";"):
        if not ext:
            continue
        found = launcher.which_on_path(CLAUDE_BIN + ext)
        if found is not None:
            return str(found)
    return None


@contextmanager
def settings_file() -> Generator[str, None, None]:
    """A file holding `RUNNER_SETTINGS_JSON`, removed on exit.

    One file per run, in the temp directory, created by `mkstemp`, so on
    POSIX it is readable by its owner only. It holds no belief text. The
    `finally` removes it on every exit the child's completion path can
    take: a normal return, a timeout, or a failed start. `run_bounded`
    makes the timeout exit come at most `RUNNER_TIMEOUT_SECONDS` plus
    three times `RUNNER_KILL_WAIT_SECONDS` after the start (kill wait,
    pipe wait, and bounded stdin-feeder join). Only a child killed
    outright leaves the file behind, as a 25-byte file whose name starts
    with `RUNNER_SETTINGS_PREFIX`.
    """
    fd, name = tempfile.mkstemp(prefix=RUNNER_SETTINGS_PREFIX, suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(RUNNER_SETTINGS_JSON)
        yield name
    finally:
        try:
            os.unlink(name)
        except OSError:
            # Already gone, or the temp directory refused: nothing to do,
            # and the run's outcome must not depend on it.
            pass


def runner_argv(
    claude: str,
    settings: str,
    *,
    system_prompt: str = RUNNER_SYSTEM_PROMPT,
    budget_usd: str = RUNNER_BUDGET_USD,
) -> list[str]:
    """The measured classifier invocation (see the module docstring).

    `settings` is the path `settings_file` yields. The wonder replay
    (#1811) runs the same flags with its own system prompt and budget;
    the defaults are the classifier's.
    """
    return [
        claude, "-p",
        "--model", RUNNER_MODEL,
        "--tools", "",
        "--setting-sources", "",
        "--settings", settings,
        "--no-session-persistence",
        "--output-format", "json",
        "--max-budget-usd", budget_usd,
        "--system-prompt", system_prompt,
        "--strict-mcp-config",
        "--disable-slash-commands",
    ]


def runner_env(base: dict[str, str]) -> dict[str, str]:
    """The environment for the child run: an allowlist of `base`.

    Only what a CLI needs to start passes: the path, home folder, user,
    shell, locale, temp folder, and terminal. So no credential, provider
    switch, endpoint, proxy, custom certificate authority, model override,
    thinking cap, or identity of the host session reaches the child,
    whatever it is called. In `-p` mode an exported `ANTHROPIC_API_KEY` is
    always used when present (https://code.claude.com/docs/en/authentication),
    so passing one would bill that key's account instead of the login the
    user chose (operator ruling on #1741, 2026-10-08). A user whose only
    login is an environment variable then gets no background labels: the
    run fails with nothing spent, and the batch stays open.

    A missing or `cli` entrypoint becomes the headless `sdk-cli`, so if a
    hook fired in the child anyway, aelfrice's headless check would skip
    it. Any other entrypoint is kept: the host also uses a desktop label to
    choose how it authenticates, so replacing it could break the run. For
    those, the disabled hooks and settings are the only guard. CLAUDE.md
    and auto memory are off.
    """
    # Windows names variables without regard to case, and `os.environ`
    # there reports them in upper case.
    win32 = _is_win32()
    allowed = RUNNER_ENV_ALLOWED | RUNNER_ENV_ALLOWED_WINDOWS if win32 else RUNNER_ENV_ALLOWED
    env = {
        name: value for name, value in base.items()
        if (name.upper() if win32 else name) in allowed
        or name == ENV_HOST_ENTRYPOINT
    }
    if env.get(ENV_HOST_ENTRYPOINT) in RUNNER_REPLACED_ENTRYPOINTS:
        env[ENV_HOST_ENTRYPOINT] = RUNNER_ENTRYPOINT
    env["CLAUDE_CODE_DISABLE_CLAUDE_MDS"] = "1"
    env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] = "1"
    return env


Runner = Callable[..., "subprocess.CompletedProcess[str]"]


def _taskkill_path() -> str:
    """System32's `taskkill.exe`, by full path.

    `CreateProcess` searches the working directory, here the user's
    project, before System32 for a bare name, so a bare `taskkill` would
    run a `taskkill.exe` planted there.
    """
    root = os.environ.get("SystemRoot") or "C:\\Windows"
    return ntpath.join(root, "System32", "taskkill.exe")


def _kill_group(pid: int) -> None:
    """SIGKILL the process group `pid` leads. POSIX only. Never raises.

    `os.killpg` and `signal.SIGKILL` don't exist on Windows, so only a
    branch that `_is_win32` sent to POSIX calls this, and a test that sends
    it there on Windows replaces this function.
    """
    try:
        os.killpg(pid, signal.SIGKILL)
    except OSError:
        # The group is gone, or empty.
        pass


def _kill_tree(proc: "subprocess.Popen[str]") -> None:
    """End `proc` and every process it started. Never raises.

    An npm `claude.cmd` runs as cmd.exe, which starts node.exe and waits
    on it, and node.exe holds the run's pipes. `Popen.kill` ends cmd.exe
    only, so on Windows `taskkill /F /T` ends the tree first, while
    cmd.exe is alive to link it. On POSIX a wrapper script's children are
    in the group `run_bounded` started `proc` in, so a kill of the group
    ends them. `Popen.kill` follows either way, so a `taskkill` that fails
    or is missing still ends the direct child.
    """
    if not _is_win32():
        _kill_group(proc.pid)
    else:
        try:
            subprocess.run(  # noqa: S603 - a fixed System32 path and a pid
                [_taskkill_path(), "/F", "/T", "/PID", str(proc.pid)],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, timeout=RUNNER_KILL_WAIT_SECONDS,
                check=False, creationflags=_creationflags("CREATE_NO_WINDOW"),
            )
        except (OSError, subprocess.SubprocessError):
            # No taskkill, or it hung: the kill below still ends cmd.exe.
            pass
    try:
        proc.kill()
    except OSError:
        # Already exited.
        pass


def _end_group(proc: "subprocess.Popen[str]") -> None:
    """On POSIX, kill what is left of the group `run_bounded` started `proc` in. Never raises.

    A wrapper that starts the CLI in the background and exits leaves it
    running with no timeout. Windows has no group here, and `taskkill /T`
    can't link a child to a parent that has exited, so nothing ends it there.
    """
    if _is_win32():
        return
    _kill_group(proc.pid)


#: Signals whose default ends a process and that aren't faults, by name. On
#: Linux SIGIO and the others below end a process; on macOS SIGIO is ignored.
_ENDING_SIGNAL_NAMES: Final[tuple[str, ...]] = (
    "SIGTERM", "SIGHUP", "SIGINT", "SIGQUIT", "SIGUSR1", "SIGUSR2", "SIGALRM",
    "SIGXCPU", "SIGXFSZ", "SIGVTALRM", "SIGPROF", "SIGEMT",
)
_ENDING_SIGNAL_NAMES_LINUX: Final[tuple[str, ...]] = (
    "SIGIO", "SIGPOLL", "SIGPWR", "SIGSTKFLT", "SIGLOST",
)


def ending_signals() -> frozenset[int]:
    """The signals `run_bounded` turns into an exit that ends the run first.

    Every signal whose default ends a process on this platform, Linux's
    real-time signals included, except SIGKILL and SIGSTOP, which can't be
    caught, and the fault signals (SIGABRT, SIGBUS, SIGFPE, SIGILL, SIGSEGV,
    SIGSYS, SIGTRAP), which keep their default and leave the run going.
    """
    names = _ENDING_SIGNAL_NAMES + (_ENDING_SIGNAL_NAMES_LINUX if sys.platform.startswith("linux") else ())
    found = {int(getattr(signal, name)) for name in names if hasattr(signal, name)}
    rt_min, rt_max = getattr(signal, "SIGRTMIN", None), getattr(signal, "SIGRTMAX", None)
    if rt_min is not None and rt_max is not None:
        found |= set(range(int(rt_min), int(rt_max) + 1))
    return frozenset(found)


def _stops_the_caller(signum: int) -> BaseException:
    """What a held or armed signal raises: Ctrl-C keeps its own exception."""
    if signum == signal.SIGINT:
        return KeyboardInterrupt()
    return SystemExit(128 + signum)


def _debug_log(message: str, *args: object) -> None:
    """Emit a debug diagnostic without importing `logging` on the hot path."""
    import logging  # noqa: PLC0415

    try:
        logging.getLogger(__name__).debug(message, *args)
    except (OSError, ValueError):
        return


class _SignalArm:
    """Callable arm handle yielded by :func:`_signals_end_the_run` (#2088).

    Existing callers invoke ``arm()`` with no arguments. Callers that hold a
    child process can pass ``on_signal`` so the signal handler kills the child
    process tree before raising, and call ``raise_if_signaled()`` after
    ``communicate()`` returns in case a finalizer (``__del__``) swallowed the
    exception raised inside the signal handler.
    """

    def __init__(self, held: list[int], armed: list[bool]) -> None:
        self._held = held
        self._armed = armed
        self._on_signal: Callable[[], None] | None = None

    def run_callback(self) -> None:
        cb = self._on_signal
        if cb is None:
            return
        try:
            cb()
        except Exception as exc:  # noqa: BLE001 -- best-effort signal cleanup must not mask signal
            _debug_log("signal cleanup callback failed: %s", exc)

    def __call__(self, on_signal: Callable[[], None] | None = None) -> None:
        self._on_signal = on_signal
        self._armed[0] = True
        if self._held:
            self.run_callback()
            raise _stops_the_caller(self._held[0])

    def raise_if_signaled(self) -> None:
        if self._held:
            self.run_callback()
            raise _stops_the_caller(self._held[0])


@contextmanager
def _signals_end_the_run() -> Generator[_SignalArm]:
    """For the block, an `ending_signals` signal raises once armed.

    SIGINT raises `KeyboardInterrupt`, the rest `SystemExit(128 + signum)`.
    Before the caller calls the yielded `arm`, a signal is held, so one that
    lands inside `Popen`, before there is a process to kill, isn't lost:
    `arm` raises it. Even after `arm` runs, every delivered signal is
    recorded in `held`, and `on_signal` runs before raising so a child group
    is killed immediately even if Python discards an exception raised inside a
    `__del__` finalizer; `arm.raise_if_signaled()` then re-raises once
    `communicate` unwinds (#2088). A held signal the block never armed for,
    because `Popen` failed, is sent again once the old handlers are back. Only
    on the main thread, the one Python delivers signals to, and only for a
    signal whose handler is still Python's own default, so a handler the
    program set, such as pytest-timeout's SIGALRM, stays, and so does one
    Python ignores.
    """
    held: list[int] = []
    armed = [False]
    arm_handle = _SignalArm(held, armed)

    def handle(signum: int, _frame: object) -> None:
        held.append(signum)
        if armed[0]:
            arm_handle.run_callback()
            raise _stops_the_caller(signum)

    saved: dict[int, Any] = {}
    if threading.current_thread() is threading.main_thread():
        for num in sorted(ending_signals()):
            try:
                current = signal.getsignal(num)
            except (OSError, ValueError):
                continue
            if current is signal.SIG_DFL or current is signal.default_int_handler:
                saved[num] = signal.signal(num, handle)
    try:
        yield arm_handle
    finally:
        for num, handler in saved.items():
            signal.signal(num, handler)
        if held and not armed[0]:
            os.kill(os.getpid(), held[0])


def _feed_stdin(stdin: IO[str] | None, data: str) -> None:
    """Write `data` to the run's stdin, then close it. Never raises.

    `run_bounded` calls this on a thread of its own, because a write to a
    pipe the run isn't reading blocks once the pipe's buffer is full.
    """
    if stdin is None:
        return
    try:
        stdin.write(data)
    except (OSError, ValueError):
        # A broken pipe: the run exited, or was killed, before it read all
        # of its input. Its exit and reply decide the outcome.
        pass
    try:
        stdin.close()
    except (OSError, ValueError):
        # The same broken pipe, met again when the close flushes.
        pass


def run_bounded(
    argv: list[str], *, input: str, timeout: float, capture_output: bool = True,
    **kwargs: Any,
) -> "subprocess.CompletedProcess[str]":
    """`subprocess.run` for the CLI, with a timeout that holds through a shim.

    On a timeout, `subprocess.run` kills only its direct child, and on
    Windows it then waits with no limit for the pipes to close (`kill()`,
    then `communicate()` with no timeout, in CPython 3.12-3.14). Through
    an npm `claude.cmd` the direct child is cmd.exe and node.exe holds the
    pipes, so that wait lasts as long as the hung run. Here a timeout ends
    the process tree (`_kill_tree`, which needs the run in a process group
    of its own on POSIX), waits at most
    `RUNNER_KILL_WAIT_SECONDS` for the pipes, and raises `TimeoutExpired`
    whether or not they closed. The call returns or raises within
    `timeout` plus three times `RUNNER_KILL_WAIT_SECONDS` (kill wait,
    pipe wait, and bounded stdin-feeder join).

    `input` goes to the run on a daemon thread (`_feed_stdin`), and
    `communicate` never sees stdin. On Windows, CPython 3.12's
    `communicate` writes `input` before it starts the timeout, so a run
    that never reads a prompt larger than the pipe's buffer would block
    that write, and the call, with no limit. The kill on a timeout breaks
    the pipe, which ends the thread's write.

    On POSIX the run's group is killed when the call returns too, and a
    signal in `ending_signals` to this process, even one that lands inside
    `Popen`, raises after the group is killed.
    """
    if capture_output:
        kwargs["stdout"] = subprocess.PIPE
        kwargs["stderr"] = subprocess.PIPE
    if not _is_win32():
        kwargs["start_new_session"] = True
    feeder: threading.Thread | None = None
    try:
        with _signals_end_the_run() as arm:
            proc: subprocess.Popen[str] = subprocess.Popen(  # noqa: S603 -- argv is caller-built CLI arg list without shell
                argv, stdin=subprocess.PIPE, **kwargs,
            )
            try:
                arm(lambda: _kill_tree(proc))
                stdin, proc.stdin = proc.stdin, None
                feeder = threading.Thread(
                    target=_feed_stdin, args=(stdin, input), daemon=True,
                )
                feeder.start()
                out, err = proc.communicate(timeout=timeout)
                arm.raise_if_signaled()
            except subprocess.TimeoutExpired:
                _kill_tree(proc)
                try:
                    proc.communicate(timeout=RUNNER_KILL_WAIT_SECONDS)
                except subprocess.TimeoutExpired:
                    # A process the kill didn't reach still holds the pipes. The
                    # bound matters more than the output of a run that failed.
                    pass
                raise
            except BaseException:
                _kill_tree(proc)
                raise
            _end_group(proc)
    finally:
        # Join the stdin feeder before returning or unwinding so interpreter
        # shutdown cannot SIGABRT on a live daemon thread (#2088). Bounded
        # by RUNNER_KILL_WAIT_SECONDS if an escaped descendant keeps stdin
        # open; runs after signal handlers are restored so a duplicate signal
        # cannot re-enter the handler.
        if feeder is not None:
            feeder.join(timeout=RUNNER_KILL_WAIT_SECONDS)
    return subprocess.CompletedProcess(argv, proc.returncode, out, err)


def label_batch(
    store: "MemoryStore",
    batch_id: str,
    *,
    claude: str,
    run: Runner | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, object]:
    """Run the classifier on one open batch and cache its labels.

    Returns a log record whose `outcome` is one of the `OUTCOME_*` values.
    Writes labels only on `accepted`; every other outcome writes nothing.
    Never raises: an exception from the store, such as a lock held past
    its timeout, is `store_error`, and the record keeps whatever it had
    gathered, including the cost of a run that already happened.
    """
    record: dict[str, object] = {"batch_id": batch_id}
    try:
        _label_batch(store, batch_id, record, claude=claude, run=run, env=env)
    except Exception as exc:
        record["outcome"] = OUTCOME_STORE_ERROR
        record["error"] = type(exc).__name__
    return record


def _prepare_batch_run(
    store: "MemoryStore",
    batch_id: str,
    record: dict[str, object],
    *,
    env: dict[str, str] | None,
) -> tuple[str, set[int], str] | None:
    """Validate batch, check spend caps, and build prompt; fills `record` on skip."""
    from aelfrice import core_gate  # noqa: PLC0415

    try:
        version = core_gate.current_classifier_version()
    except core_gate.ClassifierUnavailable:
        record["outcome"] = OUTCOME_STALE_VERSION
        return None
    batch = store.get_core_gate_batch(batch_id)
    if batch is None:
        record["outcome"] = OUTCOME_NO_BATCH
        return None
    if batch.session_id is not None:
        record["session_id"] = batch.session_id
    if batch.accepted_at is not None:
        record["outcome"] = OUTCOME_NOT_OPEN
        return None
    if batch.classifier_version != version:
        record["outcome"] = OUTCOME_STALE_VERSION
        return None
    snippets: list[tuple[int, str]] = []
    for item in sorted(batch.items, key=lambda i: i.index):
        belief = store.get_belief(item.belief_id)
        if belief is None or belief.content_hash != item.content_hash:
            # The label is cached under the hash, so the model must see
            # the content that hash names.
            record["outcome"] = OUTCOME_STALE_BELIEF
            return None
        snippets.append((item.index, belief.content))
    decision = check_spend_cap(
        store.db_path, session_id=batch.session_id, env=env, store=store,
    )
    if not decision.allowed:
        record["outcome"] = (
            OUTCOME_LOG_ERROR
            if decision.reason in {"log_unreadable", "log_malformed"}
            else OUTCOME_CAP_REACHED
        )
        if decision.reason is not None:
            record["reason"] = decision.reason
        return None
    return (
        core_gate.build_prompt(snippets),
        {item.index for item in batch.items},
        version,
    )


def _label_batch(
    store: "MemoryStore",
    batch_id: str,
    record: dict[str, object],
    *,
    claude: str,
    run: Runner | None,
    env: dict[str, str] | None,
) -> None:
    """`label_batch`'s body. Fills `record` in place, so a raise keeps it."""
    from aelfrice import core_gate  # noqa: PLC0415
    from aelfrice.store import CoreGateAcceptRefused  # noqa: PLC0415

    prepared = _prepare_batch_run(store, batch_id, record, env=env)
    if prepared is None:
        return
    prompt, item_indices, version = prepared
    runner = run if run is not None else run_bounded
    platform_kwargs: dict[str, Any] = {}
    if _is_win32():
        # The CLI gets a console of its own with no window, whatever
        # console this process has (`spawn`).
        platform_kwargs["creationflags"] = _creationflags("CREATE_NO_WINDOW")
    started = time.monotonic()
    try:
        with settings_file() as settings:
            # `encoding`: the CLI writes UTF-8; `text=True` alone would
            # decode it through the ANSI code page on Windows (#1441).
            proc = runner(
                runner_argv(claude, settings), input=prompt, capture_output=True,
                text=True, encoding="utf-8", timeout=RUNNER_TIMEOUT_SECONDS,
                env=runner_env(dict(env if env is not None else os.environ)),
                **platform_kwargs,
            )
    except (OSError, subprocess.SubprocessError) as exc:
        record["outcome"] = OUTCOME_RUN_FAILED
        record["error"] = type(exc).__name__
        return
    record["seconds"] = round(time.monotonic() - started, 1)
    try:
        out = json.loads(proc.stdout)
    except (json.JSONDecodeError, TypeError):
        out = None
    if isinstance(out, dict):
        cost = cast(dict[str, Any], out).get("total_cost_usd")
        if isinstance(cost, (int, float)) and not isinstance(cost, bool):
            record["cost_usd"] = cost
    if proc.returncode != 0 or not isinstance(out, dict):
        record["outcome"] = OUTCOME_RUN_FAILED
        record["returncode"] = proc.returncode
        return
    result = cast(dict[str, Any], out).get("result")
    if not isinstance(result, str):
        record["outcome"] = OUTCOME_BAD_REPLY
        return
    try:
        labels = core_gate.parse_labels(result, item_indices)
    except ValueError:
        record["outcome"] = OUTCOME_BAD_REPLY
        return
    try:
        store.accept_core_gate_batch(
            batch_id, labels, classifier_version=version,
            accepted_at=datetime.now(UTC).isoformat(),
        )
    except CoreGateAcceptRefused:
        record["outcome"] = OUTCOME_REFUSED
        return
    record["outcome"] = OUTCOME_ACCEPTED
    record["labels"] = len(labels)
    return


def _append_log(store_path: str, record: dict[str, object]) -> None:
    """One JSON line per run beside the store. Holds no snippet text."""
    if store_path == ":memory:":
        return
    record = {"ts": datetime.now(timezone.utc).isoformat(), **record}
    try:
        with open(Path(store_path).parent / LOG_FILENAME, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    except OSError:
        # A diagnostic only: an unwritable log must not fail the run or the
        # hook. The batch stays open either way.
        pass


def spawn(batch_id: str, *, db_path: str, claude: str) -> bool:
    """Start the detached child for `batch_id`. True iff it was launched.

    The child gets the hook's store path and `claude` path explicitly, so
    it doesn't depend on resolving them again. Never raises.
    """
    env = dict(os.environ)
    env["AELFRICE_DB"] = db_path
    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL, "close_fds": True, "env": env,
    }
    if _is_win32():
        # Popen ignores `start_new_session` on Windows (#1761).
        # `CREATE_NO_WINDOW` gives the child a console with no window. In
        # a venv, `sys.executable` is a launcher that starts the real
        # python.exe with no creation flags, and that python.exe inherits
        # the hidden console. Under `DETACHED_PROCESS` the launcher would
        # have no console, so Windows would give python.exe a new, visible
        # one, and Windows ignores `CREATE_NO_WINDOW` next to
        # `DETACHED_PROCESS`, so that flag is left out. Its own process
        # group keeps the host's Ctrl+C from reaching it.
        kwargs["creationflags"] = _creationflags(
            "CREATE_NO_WINDOW", "CREATE_NEW_PROCESS_GROUP",
        )
    else:
        kwargs["start_new_session"] = True
    try:
        subprocess.Popen(  # noqa: S603 - args are package-internal
            # `-P`: `python -m` would otherwise put the working directory,
            # the project the hook ran in, first on the import path, so an
            # `aelfrice` package there would run instead of this one.
            [sys.executable, "-P", "-m", "aelfrice.core_gate_background", batch_id, claude],
            **kwargs,
        )
    except Exception:
        return False
    return True


def report_spawn_failure(
    store_path: str,
    batch_id: str,
    stderr: IO[str],
    *,
    session_id: str | None = None,
) -> None:
    """One line to the hook's stderr, and one log record, when `spawn` fails.

    The batch stays open, as it does after a failed run. The record is
    written first, and a stderr that can't be written to is ignored, so
    neither stops the other or raises into the hook.
    """
    record: dict[str, object] = {"batch_id": batch_id, "outcome": OUTCOME_SPAWN_FAILED}
    if session_id is not None:
        record["session_id"] = session_id
    _append_log(store_path, record)
    _warn(
        f"aelfrice hook: could not start background core-gate labeling for "
        f"batch {batch_id}; `aelf doctor core-gate --emit` batches its beliefs again",
        stderr,
    )


def report_spend_cap_skip(
    decision: CoreGateSpendDecision, stderr: IO[str],
) -> None:
    """Write one diagnostic line to `stderr` when a spend/run cap or log error blocks spawn."""
    _warn(
        f"aelfrice hook: skipping background core-gate labeling "
        f"({decision.message}); `aelf doctor core-gate --emit` batches its beliefs later",
        stderr,
    )


def main(argv: list[str] | None = None) -> int:
    """The detached child: `python -m aelfrice.core_gate_background BATCH CLAUDE`."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        return 2
    batch_id, claude = args
    from aelfrice.db_paths import db_path  # noqa: PLC0415
    from aelfrice.store import MemoryStore  # noqa: PLC0415

    path = str(db_path())
    try:
        store = MemoryStore(path)
    except Exception as exc:
        _append_log(path, {"batch_id": batch_id, "outcome": OUTCOME_RUN_FAILED,
                           "error": type(exc).__name__})
        if argv is None:
            _counters_finished(path)
        return 1
    record: dict[str, object]
    try:
        record = label_batch(store, batch_id, claude=claude)
    except Exception as exc:  # never let the child die silently without a trace
        record = {"batch_id": batch_id, "outcome": OUTCOME_RUN_FAILED,
                  "error": type(exc).__name__}
    finally:
        store.close()
    _append_log(path, record)
    if argv is None:
        # Stage 0: the detached child only, not an in-process call.
        _counters_finished(path)
    return 0 if record.get("outcome") == OUTCOME_ACCEPTED else 1


def _counters_finished(store_path: str) -> None:
    """Write B02's `finished` line after the child's own log record.

    A K11 helper run: B02 follows the Stop hook's setting (C04). The clock
    starts before the counter module's first import, so the import counts
    as counter time.
    """
    import time  # noqa: PLC0415

    started = time.perf_counter()
    from aelfrice import feature_sites  # noqa: PLC0415

    feature_sites.helper_finished(
        "HELPER_CORE_GATE", "B02",
        None if store_path == ":memory:" else Path(store_path),
        started=started,
    )


if __name__ == "__main__":
    sys.exit(main())
