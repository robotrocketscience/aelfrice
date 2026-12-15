"""Claude Code wiring: idempotent install/uninstall of UserPromptSubmit hooks.

This module mutates a Claude Code `settings.json` file (project- or
user-scoped) to add or remove an entry under
`hooks.UserPromptSubmit`, the hook event Claude Code fires every
time a user submits a prompt. Hook stdout is injected as additional
context for the model — that is the channel through which retrieval
is delivered.

The functions here only manipulate JSON; the actual hook script /
command (which calls aelfrice retrieval and prints context) is
supplied by the caller as a `command` string. That keeps this module
purely about "wiring", with no opinion about *what* the hook does.

Schema reference (a single UserPromptSubmit entry, taken from the
Claude Code settings.json contract):

    {
      "hooks": {
        "UserPromptSubmit": [
          {
            "hooks": [
              {
                "type": "command",
                "command": "aelf retrieve --hook",
                "timeout": 5,
                "statusMessage": "Searching aelfrice..."
              }
            ]
          }
        ]
      }
    }

Idempotency contract: two install calls with the same `command`
string produce a settings.json with exactly one matching entry.
Uninstall is keyed off the same `command` string and is a no-op if
no match exists.

Atomicity contract: the on-disk settings.json either reflects the
prior state or the post-mutation state — never a partial write. We
write to a sibling tempfile and `os.replace` it into place.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.resources
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal, cast, overload

from aelfrice import launcher
from aelfrice.config_discovery import safe_home
from aelfrice.search_tool_names import SEARCH_TOOL_MATCHER
from aelfrice.session_ring import exclusive_file_lock

# #1161. How long a settings mutation waits for another aelfrice writer
# to finish. Interactive commands can afford to wait — a `setup` that
# silently did nothing because a sibling held the lock is worse than one
# that pauses — but not indefinitely, since a stale lock would otherwise
# hang the CLI. Hook-driven callers pass a much shorter bound.
_SETTINGS_LOCK_TIMEOUT: Final[float] = 10.0
SETTINGS_LOCK_TIMEOUT_BACKGROUND: Final[float] = 2.0

SettingsScope = Literal["user", "project"]

# Declarations only: resolved lazily via `__getattr__` so importing `setup`
# never calls `Path.home()` when `HOME` starts with `~` (#1930).
USER_SETTINGS_PATH: Path
PROJECT_SETTINGS_RELPATH: Final[Path] = Path(".claude") / "settings.json"
SLASH_COMMANDS_DIR_DEFAULT: Path


def _user_settings_path() -> Path:
    override = globals().get("USER_SETTINGS_PATH")
    if isinstance(override, Path):
        return override
    return safe_home() / ".claude" / "settings.json"


def _slash_commands_dir_default() -> Path:
    override = globals().get("SLASH_COMMANDS_DIR_DEFAULT")
    if isinstance(override, Path):
        return override
    return safe_home() / ".claude" / "commands" / "aelf"


def __getattr__(name: str) -> Any:
    if name == "USER_SETTINGS_PATH":
        return _user_settings_path()
    if name == "SLASH_COMMANDS_DIR_DEFAULT":
        return _slash_commands_dir_default()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
_SLASH_COMMANDS_PACKAGE: Final[str] = "aelfrice"
_SLASH_COMMANDS_SUBDIR: Final[str] = "slash_commands"
_HOOK_SCRIPT_NAME: Final[str] = "aelf-hook"
_PRE_COMPACT_HOOK_SCRIPT_NAME: Final[str] = "aelf-pre-compact-hook"
# Legacy / pre-pipx shim locations we will silently clean up if they
# point at a deleted target. Keep this list narrow: only paths the
# package itself ever wrote, never user-managed binaries.
_DANGLING_SHIM_CANDIDATES: Final[tuple[Path, ...]] = (
    Path("/usr/local/bin/aelf"),
    Path("/usr/local/bin/aelf-hook"),
)

_HOOKS_KEY: Final[str] = "hooks"
_EVENT_KEY: Final[str] = "UserPromptSubmit"
_PRE_COMPACT_EVENT_KEY: Final[str] = "PreCompact"
_INNER_HOOKS_KEY: Final[str] = "hooks"
_TYPE_KEY: Final[str] = "type"
_COMMAND_KEY: Final[str] = "command"
_TIMEOUT_KEY: Final[str] = "timeout"
_STATUS_MESSAGE_KEY: Final[str] = "statusMessage"
_HOOK_TYPE_COMMAND: Final[str] = "command"
_STATUSLINE_KEY: Final[str] = "statusLine"
STATUSLINE_COMMAND: Final[str] = "aelf statusline"
STATUSLINE_SUFFIX: Final[str] = " ; aelf statusline 2>/dev/null"
# Shell metacharacters that signal a "complex" existing statusline command
# we do NOT want to mutate. If any of these are already in the user's
# command we leave it alone and ask them to compose manually.
_COMPLEX_SHELL_TOKENS: Final[tuple[str, ...]] = (
    "|", "<<", "&&", "||", "`", "\\",
)


@dataclass(frozen=True)
class InstallResult:
    """Outcome of `install_user_prompt_submit_hook`.

    `installed` is True when the entry was newly written, False when
    an entry with the same command was already present (idempotent
    no-op). `path` is the settings.json path that was inspected.
    """
    path: Path
    installed: bool
    already_present: bool


@dataclass(frozen=True)
class UninstallResult:
    """Outcome of `uninstall_user_prompt_submit_hook`.

    `removed` counts how many entries with the matching command
    were stripped (typically 0 or 1). `path` is the settings.json
    path that was inspected.
    """
    path: Path
    removed: int


def default_settings_path(
    scope: SettingsScope, project_root: Path | None = None
) -> Path:
    """Resolve the conventional Claude Code settings.json path.

    `scope="user"` returns `~/.claude/settings.json`.
    `scope="project"` returns `<project_root>/.claude/settings.json`.
    `project_root` defaults to the current working directory.
    """
    if scope == "user":
        return _user_settings_path()
    root = project_root if project_root is not None else Path.cwd()
    return root / PROJECT_SETTINGS_RELPATH


def _venv_bin_dir() -> Path:
    """Return the directory holding entry-point scripts for the active interpreter.

    #1412: this was ``Path(sys.prefix) / "bin"``, which hardcodes the POSIX
    leaf. On Windows the scripts live in ``Scripts``, so the venv branch
    below probed a directory that does not exist and every caller silently
    degraded to a bare `PATH` search. `sysconfig.get_path("scripts")` is
    derived from the same `sys.prefix` and gets the leaf right on both.
    """
    return launcher.scripts_dir()


def _executable_in_dir(directory: Path, name: str) -> Path | None:
    """Return the launcher for `name` inside `directory`, else None.

    #1412: `os.access(..., X_OK)` is meaningless on Windows — it returns
    True for any existing file — and the old ``directory / name`` probe had
    no extension, so ``aelf-hook`` never found ``aelf-hook.exe``.
    `shutil.which` with an explicit `path=` applies PATHEXT on win32 and the
    executable-bit check on POSIX.
    """
    return launcher.which_in(directory, name)


def _is_worktree_path(path: Path) -> bool:
    """True if `path` lives under a `.claude/worktrees/<id>/` directory.

    Worktrees there are ephemeral — the surrounding agent harness
    creates and removes them around individual sessions. Pinning a
    hook into a worktree's `.venv/bin/` produces a settings.json
    entry that survives the worktree's deletion, causing non-blocking
    "No such file or directory" errors on every subsequent session.
    Detect this structural pattern so resolvers can skip the worktree
    binary in favor of a stable `$PATH` entry.
    """
    parts = path.parts
    for i, part in enumerate(parts[:-1]):
        if part == ".claude" and i + 1 < len(parts) and parts[i + 1] == "worktrees":
            return True
    return False


def resolve_hook_command(scope: SettingsScope) -> str:
    """Pick the absolute `aelf-hook` path appropriate for `scope`.

    Project scope: prefer the entry point next to `sys.executable` so
    project-scope settings always pin to that project's venv. This is
    the routing primitive — `~/projects/aelfrice` and
    `~/projects/aelfrice-lab` each get their own venv's `aelf-hook`.

    User scope: prefer `shutil.which("aelf-hook")` so the hook resolves
    to whatever the user has on $PATH (typically a pipx-installed
    `~/.local/bin/aelf-hook`). Fallback chain ensures we never write a
    bare `aelf-hook` that depends on a venv being active later.

    Last-resort fallback is the bare name; tested but emitted only when
    no executable is found anywhere on the system, in which case the
    user has bigger problems and `aelf doctor` will flag it.
    """
    return _resolve_script(_HOOK_SCRIPT_NAME, scope)


def resolve_pre_compact_hook_command(scope: SettingsScope) -> str:
    """Pick the absolute `aelf-pre-compact-hook` path for `scope`.

    Same resolution rules as `resolve_hook_command`; different script
    name. Used by `aelf setup --rebuilder`.
    """
    return _resolve_script(_PRE_COMPACT_HOOK_SCRIPT_NAME, scope)


def _resolve_script(script_name: str, scope: SettingsScope) -> str:
    venv_bin = _venv_bin_dir()
    venv_hook = _executable_in_dir(venv_bin, script_name)
    # #928: a venv under .claude/worktrees/<id>/ is ephemeral; refuse to
    # write its absolute path into settings.json regardless of scope.
    if venv_hook is not None and _is_worktree_path(venv_hook):
        venv_hook = None
    # #1412: NOT a bare `shutil.which(script_name)`. On win32 CPython
    # prepends `os.curdir` to the search path when `path is None`, so a
    # stray `aelf-hook.exe` in whatever directory `aelf setup` was run from
    # could be resolved and pinned into settings.json as an absolute path.
    path_hook = launcher.which_on_path(script_name)
    command = _pick_script(script_name, scope, venv_hook, path_hook)
    prediction = _active_programs_prediction()
    if prediction is None:
        return command
    after = _pick_script(
        script_name, scope, venv_hook,
        launcher.which_on_path(script_name, installed_in=prediction.folder),
    )
    if after != command:
        prediction.moved.setdefault(script_name, (command, after))
    return after


def _pick_script(
    script_name: str, scope: SettingsScope,
    venv_hook: Path | None, path_hook: Path | None,
) -> str:
    if scope == "project":
        chosen = venv_hook or path_hook
    else:
        chosen = path_hook or venv_hook
    if chosen is None:
        return script_name
    return launcher.quote_command_path(str(chosen))


# #1812: the programs folder `programs_installed_in` predicts, per thread,
# as `_TXN_STATE` holds the open settings transaction.
_PROGRAMS_STATE = threading.local()


def _active_programs_prediction() -> _ProgramsInstalledIn | None:
    return cast(
        "_ProgramsInstalledIn | None",
        getattr(_PROGRAMS_STATE, "prediction", None),
    )


class _ProgramsInstalledIn:
    """The context manager `programs_installed_in` returns (#1812).

    `moved` maps each program whose command the prediction changes to
    its command now and its command after the install, in the order
    setup resolved them.
    """

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.moved: dict[str, tuple[str, str]] = {}

    def __enter__(self) -> _ProgramsInstalledIn:
        if _active_programs_prediction() is not None:
            raise RuntimeError("programs_installed_in does not nest")
        _PROGRAMS_STATE.prediction = self
        return self

    def __exit__(self, *_exc: object) -> None:
        _PROGRAMS_STATE.prediction = None


def programs_installed_in(folder: Path) -> _ProgramsInstalledIn:
    """Resolve setup's program commands, inside the block, as they will
    resolve once `uv tool install` has written every aelfrice program in
    `folder` (#1812).

    A uv migration installs every program the package declares, and setup
    resolves only those, so each one setup asks for counts as present in
    `folder`. Inside the block, the checks that decide whether a settings
    command is broken count a program the package declares as present in
    `folder` too (`predicted_install_folder`, `predicted_program_at`), so
    the prune of broken `aelf-*` hooks keeps a command that names one, as
    it does after the install. The block changes nothing on disk.
    """
    return _ProgramsInstalledIn(folder)


#: Every program the aelfrice package installs, its `[project.scripts]` in
#: pyproject.toml, which `uv tool install aelfrice` writes in uv's
#: programs folder. A test fails when the two differ (#1812).
PACKAGE_PROGRAM_NAMES: Final[frozenset[str]] = frozenset({
    "aelf",
    "aelf-hook",
    "aelf-transcript-logger",
    "aelf-pre-compact-hook",
    "aelf-commit-ingest",
    "aelf-search-tool-hook",
    "aelf-agent-context-hook",
    "aelf-subagent-stop-hook",
    "aelf-session-start-hook",
    "aelf-stop-hook",
    "aelf-pre-issue-hook",
    "aelf-claude-memory-mirror",
})


_PACKAGE_PROGRAM_NAMES_FOLDED: Final[frozenset[str]] = frozenset(
    name.casefold() for name in PACKAGE_PROGRAM_NAMES
)


def _is_predicted_program_name(name: str, folder: Path) -> bool:
    """Whether `name` matches a declared package program in `folder`,
    case-insensitively on a case-insensitive filesystem (#1957)."""
    if name in PACKAGE_PROGRAM_NAMES:
        return True
    return (
        launcher.is_case_insensitive_dir(folder)
        and name.casefold() in _PACKAGE_PROGRAM_NAMES_FOLDED
    )


def predicted_install_folder(name: str) -> Path | None:
    """The folder `programs_installed_in` predicts holds the program
    `name`, or None (#1812).

    None outside a `programs_installed_in` block, and for a name that
    isn't in `PACKAGE_PROGRAM_NAMES`: the install writes only those, so a
    command that names another program in uv's folder still finds none
    there after it.
    """
    prediction = _active_programs_prediction()
    if prediction is None or not _is_predicted_program_name(name, prediction.folder):
        return None
    return prediction.folder


def predicted_program_at(path: Path) -> bool:
    """Whether `programs_installed_in` predicts a program at `path`: its
    name is in `PACKAGE_PROGRAM_NAMES` and its folder resolves to the
    predicted one (#1812)."""
    prediction = _active_programs_prediction()
    if prediction is None or not _is_predicted_program_name(path.name, prediction.folder):
        return False
    return launcher.same_path_location(path.parent, prediction.folder)


def detect_default_scope(cwd: Path | None = None) -> SettingsScope:
    """Pick `project` if the active interpreter is the venv at `cwd`, else `user`.

    The strict test: `sys.prefix` (the active venv root) must equal
    `<cwd>/.venv`. We deliberately do not `.resolve()` `sys.executable`
    because on uv-managed venvs the `python` shim resolves through to
    the *base* interpreter, which would defeat the comparison. Comparing
    venv roots is the correct primitive.
    """
    project_root = cwd if cwd is not None else Path.cwd()
    venv_dir = project_root / ".venv"
    if not venv_dir.exists():
        return "user"
    try:
        venv_resolved = venv_dir.resolve()
        prefix_resolved = Path(sys.prefix).resolve()
    except OSError:
        return "user"
    if prefix_resolved != venv_resolved:
        return "user"
    return "project"


@dataclass(frozen=True)
class DanglingShimCleanup:
    """Outcome of `clean_dangling_shims`.

    `removed` lists the absolute paths that were unlinked (each was a
    symlink whose target no longer existed). Empty when nothing to do.
    `skipped` lists paths we declined to touch (real files, symlinks
    whose target still exists, or non-symlinks owned by another tool).
    """
    removed: tuple[Path, ...]
    skipped: tuple[Path, ...]


def clean_dangling_shims(
    candidates: tuple[Path, ...] | None = None,
) -> DanglingShimCleanup:
    """Silently remove dangling symlinks the package itself ever wrote.

    Only acts on paths in `_DANGLING_SHIM_CANDIDATES` (or the override
    list for tests). A path is removed iff it is a symlink AND its
    target does not exist. Real files and live symlinks are skipped —
    we never destroy a working install.
    """
    targets = candidates if candidates is not None else _DANGLING_SHIM_CANDIDATES
    removed: list[Path] = []
    skipped: list[Path] = []
    for path in targets:
        try:
            is_symlink = path.is_symlink()
        except OSError:
            skipped.append(path)
            continue
        if not is_symlink:
            if path.exists():
                skipped.append(path)
            continue
        try:
            target_exists = path.resolve(strict=True).exists()
        except (OSError, RuntimeError):
            target_exists = False
        if target_exists:
            skipped.append(path)
            continue
        try:
            path.unlink()
        except OSError:
            skipped.append(path)
            continue
        removed.append(path)
    return DanglingShimCleanup(
        removed=tuple(removed), skipped=tuple(skipped)
    )


def install_user_prompt_submit_hook(
    settings_path: Path,
    *,
    command: str,
    timeout: int | None = None,
    status_message: str | None = None,
) -> InstallResult:
    """Add a UserPromptSubmit hook entry running `command`."""
    return _install_event_hook(
        settings_path,
        event_key=_EVENT_KEY,
        command=command,
        timeout=timeout,
        status_message=status_message,
    )


def install_pre_compact_hook(
    settings_path: Path,
    *,
    command: str,
    timeout: int | None = None,
    status_message: str | None = None,
) -> InstallResult:
    """Add a PreCompact hook entry running `command`.

    Mirrors install_user_prompt_submit_hook for the PreCompact event,
    which the harness fires before its default context compaction.
    Since #1031, this event no longer emits the rebuild block (the
    harness rejects `additionalContext` from PreCompact); it is wired
    only for trigger-mode config resolution and the parked
    `dynamic`-mode trace. The context-rebuilder's actual output now
    lives behind the SessionStart hook (`aelf-session-start-hook`) on
    `source == "compact"`. The command string here typically resolves
    to `aelf-pre-compact-hook`.
    """
    return _install_event_hook(
        settings_path,
        event_key=_PRE_COMPACT_EVENT_KEY,
        command=command,
        timeout=timeout,
        status_message=status_message,
    )


def _install_event_hook(
    settings_path: Path,
    *,
    event_key: str,
    command: str,
    timeout: int | None,
    status_message: str | None,
    matcher: str | None = None,
) -> InstallResult:
    """Shared install logic for any hook event.

    Creates `settings_path` (and parent dirs) if missing. Preserves
    every other key in the file. Idempotent: a second call with the
    same `command` is a no-op and returns `already_present=True`. A
    call whose `command` shares a basename with an existing entry but
    points at a different absolute path (typical of venv recreation)
    replaces the existing entry instead of appending — see #781.
    """
    if not command:
        raise ValueError("command must be a non-empty string")
    data = _load_settings(settings_path)
    entries = _get_event_list(data, event_key, create=True)
    if _install_or_replace_entry(
        entries,
        command=command,
        timeout=timeout,
        status_message=status_message,
        matcher=matcher,
    ):
        return InstallResult(
            path=settings_path, installed=False, already_present=True
        )
    _atomic_write(settings_path, data)
    return InstallResult(
        path=settings_path, installed=True, already_present=False
    )


def uninstall_user_prompt_submit_hook(
    settings_path: Path,
    *,
    command: str | None = None,
    command_basename: str | None = None,
) -> UninstallResult:
    """Remove UserPromptSubmit entries matching `command` or `command_basename`."""
    return _uninstall_event_hook(
        settings_path,
        event_key=_EVENT_KEY,
        command=command,
        command_basename=command_basename,
    )


def uninstall_pre_compact_hook(
    settings_path: Path,
    *,
    command: str | None = None,
    command_basename: str | None = None,
) -> UninstallResult:
    """Remove PreCompact entries matching `command` or `command_basename`."""
    return _uninstall_event_hook(
        settings_path,
        event_key=_PRE_COMPACT_EVENT_KEY,
        command=command,
        command_basename=command_basename,
    )


def _uninstall_event_hook(
    settings_path: Path,
    *,
    event_key: str,
    command: str | None,
    command_basename: str | None,
    matcher: str | None = None,
) -> UninstallResult:
    """Shared uninstall logic for any hook event.

    Pass exactly one of:
      * `command` -- exact-string match of the stored hook command.
      * `command_basename` -- match every hook whose stored command,
        treated as a path, has this basename. Lets a bare-name install
        and an absolute-path install be cleaned up by the same call.

    When `matcher` is given, only entries with `entry.get("matcher") == matcher`
    are removed.

    Returns `removed=0` if the file does not exist, has no matching
    entry, or has no `hooks.<event_key>` block at all.
    """
    if command is None and command_basename is None:
        raise ValueError("provide command or command_basename")
    if command is not None and command_basename is not None:
        raise ValueError("command and command_basename are mutually exclusive")
    if command is not None and not command:
        raise ValueError("command must be a non-empty string")
    if command_basename is not None and not command_basename:
        raise ValueError("command_basename must be a non-empty string")
    if not settings_path.exists():
        return UninstallResult(path=settings_path, removed=0)
    data = _load_settings(settings_path)
    entries = _get_event_list(data, event_key, create=False)
    if entries is None:
        return UninstallResult(path=settings_path, removed=0)
    before = len(entries)
    if command is not None:
        kept = [
            entry for entry in entries
            if not (
                (matcher is None or entry.get("matcher") == matcher)
                and _entry_matches(entry, command)
            )
        ]
    else:
        assert command_basename is not None
        kept = [
            entry for entry in entries
            if not (
                (matcher is None or entry.get("matcher") == matcher)
                and _entry_matches_basename(entry, command_basename)
            )
        ]
    removed = before - len(kept)
    if removed == 0:
        return UninstallResult(path=settings_path, removed=0)
    entries[:] = kept
    if not kept:
        _prune_empty_event_key(data, event_key)
    _atomic_write(settings_path, data)
    return UninstallResult(path=settings_path, removed=removed)


# --- Transcript-ingest hooks (v1.2+) ------------------------------------

# The four hook events the transcript-logger wires onto. All four use
# the no-matcher `{"hooks": [{type, command}]}` entry shape (Stop and
# the compaction events do not take a matcher).
TRANSCRIPT_INGEST_EVENTS: Final[tuple[str, ...]] = (
    "UserPromptSubmit", "Stop", "PreCompact", "PostCompact",
)
TRANSCRIPT_LOGGER_SCRIPT_NAME: Final[str] = "aelf-transcript-logger"
SESSION_START_EVENT_KEY: Final[str] = "SessionStart"
SESSION_START_HOOK_SCRIPT_NAME: Final[str] = "aelf-session-start-hook"

# #582: separate Stop entry for the session-end correction-lock prompt.
# Distinct from aelf-transcript-logger which already wires onto Stop;
# the two coexist as separate entries under the Stop event key.
STOP_EVENT_KEY: Final[str] = "Stop"
STOP_HOOK_SCRIPT_NAME: Final[str] = "aelf-stop-hook"


def resolve_transcript_logger_command(scope: SettingsScope) -> str:
    """Pick the absolute aelf-transcript-logger path for `scope`.

    Same routing primitive as `resolve_hook_command`: project scope
    pins to the venv next to sys.executable; user scope prefers
    $PATH (typically a pipx install).
    """
    return _resolve_script(TRANSCRIPT_LOGGER_SCRIPT_NAME, scope)


@dataclass(frozen=True)
class TranscriptIngestInstallResult:
    """Per-event outcome of `install_transcript_ingest_hooks`.

    `installed` lists events where a fresh entry was added. `already`
    lists events where an entry with the same command was already
    present (idempotent no-op).
    """
    path: Path
    installed: tuple[str, ...]
    already: tuple[str, ...]


@dataclass(frozen=True)
class TranscriptIngestUninstallResult:
    """Outcome of `uninstall_transcript_ingest_hooks`.

    `removed` maps each event to how many entries with the matching
    command (or basename) were stripped.
    """
    path: Path
    removed: dict[str, int]


def install_transcript_ingest_hooks(
    settings_path: Path, *, command: str, timeout: int | None = None,
) -> TranscriptIngestInstallResult:
    """Wire the four transcript-logger events to `command`. Idempotent.

    Each event gets its own entry under `hooks.<EventName>`. The same
    `command` is reused across all four events; the logger dispatches
    internally on the `hook_event_name` field of the JSON payload.
    """
    if not command:
        raise ValueError("command must be a non-empty string")
    data = _load_settings(settings_path)
    installed: list[str] = []
    already: list[str] = []
    for event in TRANSCRIPT_INGEST_EVENTS:
        entries = _get_event_list(data, event, create=True)
        if _install_or_replace_entry(
            entries, command=command, timeout=timeout, status_message=None,
        ):
            already.append(event)
        else:
            installed.append(event)
    if installed:
        _atomic_write(settings_path, data)
    return TranscriptIngestInstallResult(
        path=settings_path,
        installed=tuple(installed),
        already=tuple(already),
    )


def uninstall_transcript_ingest_hooks(
    settings_path: Path, *,
    command: str | None = None,
    command_basename: str | None = None,
) -> TranscriptIngestUninstallResult:
    """Strip transcript-logger entries from all four events. Idempotent.

    Pass exactly one of `command` (exact match) or `command_basename`
    (basename match — lets a bare-name install and an absolute-path
    install be cleaned up by the same call).
    """
    if command is None and command_basename is None:
        raise ValueError("provide command or command_basename")
    if command is not None and command_basename is not None:
        raise ValueError("command and command_basename are mutually exclusive")
    removed: dict[str, int] = {}
    if not settings_path.exists():
        return TranscriptIngestUninstallResult(path=settings_path, removed=removed)
    data = _load_settings(settings_path)
    any_removed = False
    for event in TRANSCRIPT_INGEST_EVENTS:
        entries = _get_event_list(data, event, create=False)
        if entries is None:
            continue
        before = len(entries)
        if command is not None:
            kept = [e for e in entries if not _entry_matches(e, command)]
        else:
            assert command_basename is not None
            kept = [
                e for e in entries
                if not _entry_matches_basename(e, command_basename)
            ]
        n_removed = before - len(kept)
        if n_removed:
            entries[:] = kept
            if not kept:
                _prune_empty_event_key(data, event)
            removed[event] = n_removed
            any_removed = True
    if any_removed:
        _atomic_write(settings_path, data)
    return TranscriptIngestUninstallResult(path=settings_path, removed=removed)


# --- Commit-ingest hook (v1.2+) -----------------------------------------

COMMIT_INGEST_EVENT: Final[str] = "PostToolUse"
COMMIT_INGEST_MATCHER: Final[str] = "Bash"
COMMIT_INGEST_SCRIPT_NAME: Final[str] = "aelf-commit-ingest"


def resolve_commit_ingest_command(scope: SettingsScope) -> str:
    """Pick the absolute aelf-commit-ingest path for `scope`.

    Same routing primitive as `resolve_hook_command`: project scope
    pins to the venv next to sys.executable; user scope prefers
    $PATH (typically a pipx install).
    """
    return _resolve_script(COMMIT_INGEST_SCRIPT_NAME, scope)


def install_commit_ingest_hook(
    settings_path: Path, *, command: str, timeout: int | None = None,
) -> InstallResult:
    """Add a PostToolUse:matcher=Bash hook entry running `command`.

    Idempotent against the same `command`. Coexists with other Bash-
    matcher PostToolUse entries — appending only after confirming no
    matching entry already exists for the same command.
    """
    if not command:
        raise ValueError("command must be a non-empty string")
    data = _load_settings(settings_path)
    entries = _get_event_list(data, COMMIT_INGEST_EVENT, create=True)
    if _install_or_replace_entry(
        entries,
        command=command,
        timeout=timeout,
        status_message=None,
        matcher=COMMIT_INGEST_MATCHER,
    ):
        return InstallResult(
            path=settings_path, installed=False, already_present=True,
        )
    _atomic_write(settings_path, data)
    return InstallResult(
        path=settings_path, installed=True, already_present=False,
    )


def uninstall_commit_ingest_hook(
    settings_path: Path, *,
    command: str | None = None,
    command_basename: str | None = None,
) -> UninstallResult:
    """Strip PostToolUse entries matching `command` or `command_basename`.

    Pass exactly one of the two. Other PostToolUse entries (other
    matchers, other tools) are left alone.
    """
    if command is None and command_basename is None:
        raise ValueError("provide command or command_basename")
    if command is not None and command_basename is not None:
        raise ValueError("command and command_basename are mutually exclusive")
    if not settings_path.exists():
        return UninstallResult(path=settings_path, removed=0)
    data = _load_settings(settings_path)
    entries = _get_event_list(data, COMMIT_INGEST_EVENT, create=False)
    if entries is None:
        return UninstallResult(path=settings_path, removed=0)
    before = len(entries)
    if command is not None:
        kept = [e for e in entries if not _entry_matches(e, command)]
    else:
        assert command_basename is not None
        kept = [e for e in entries if not _entry_matches_basename(e, command_basename)]
    removed = before - len(kept)
    if removed == 0:
        return UninstallResult(path=settings_path, removed=0)
    entries[:] = kept
    if not kept:
        _prune_empty_event_key(data, COMMIT_INGEST_EVENT)
    _atomic_write(settings_path, data)
    return UninstallResult(path=settings_path, removed=removed)


# --- Commit-ingest git hook (#1698) -------------------------------------
#
# Commit ingest runs from git's own `post-commit` hook rather than an
# agent-host PostToolUse hook: git knows exactly which commit it made, in
# which repository. The hook is per repository. It goes into the directory
# git reads hooks from (`git rev-parse --git-path hooks`, shared by every
# worktree), as a marked block right after the shebang. An existing
# `post-commit` keeps its content byte for byte; the block goes first so an
# `exit` later in that script can't skip it. The block resolves `HEAD` and
# checks for a rebase synchronously, then hands the hash to a background
# process, so a commit never waits on it. That process stores nothing:
# the hook stays installed until a later design gives it a job.
#
# The installer only edits what it can restore exactly: an executable,
# LF-only, UTF-8 file that starts with a plain `sh` or `bash` shebang line.
# It accepts a hooks directory only inside this repository's git directory:
# anywhere else it may be shared with other repositories, or tracked in the
# work tree with your local paths.

GIT_HOOK_NAME: Final[str] = "post-commit"
GIT_HOOK_BEGIN: Final[str] = "# >>> aelfrice commit-ingest (#1698) >>>"
GIT_HOOK_END: Final[str] = "# <<< aelfrice commit-ingest <<<"
GIT_HOOK_CREATED: Final[str] = "# aelfrice created this file."
_SHELL_SHEBANGS: Final[tuple[str, ...]] = (
    "#!/bin/sh", "#!/bin/bash", "#!/usr/bin/env sh", "#!/usr/bin/env bash",
)


@dataclass(frozen=True)
class GitHookResult:
    """Outcome of installing or removing the commit-ingest git hook.

    `status` is one of:

    - `installed`, `already_present`, `removed`, `absent`
    - `not_a_repo`: the directory is not in a git repository.
    - `foreign_hook`: an existing `post-commit` that aelfrice can't edit
      and restore exactly (not executable, a symlink, not UTF-8, CRLF line
      endings, or no plain `sh`/`bash` shebang line).
    - `shared_hooks_dir`: the hooks directory is outside this repository's
      git directory, so other repositories may use it too.
    - `tracked_hooks_dir`: the hooks directory is inside the work tree, so
      the hook file would be committed.
    """

    path: Path | None
    status: str


def _git_text(args: list[str], repo: Path) -> str | None:
    import subprocess  # noqa: PLC0415

    git_path = launcher.which_on_path("git")
    if git_path is None:
        return None
    try:
        r = subprocess.run(  # noqa: S603 -- git_path resolved via PATH; callers pass fixed git subcommands
            [str(git_path), *args], cwd=repo, capture_output=True, text=True,
            encoding="utf-8", errors="replace", check=False, timeout=10,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout if r.returncode == 0 else None


def _git_hooks_dir(repo: Path) -> Path | None:
    out = _git_text(["rev-parse", "--git-path", "hooks"], repo)
    if out is None or not out.strip():
        return None
    hooks = Path(out.strip())
    return Path(os.path.normpath(hooks if hooks.is_absolute() else (repo / hooks)))


def _hooks_dir_problem(repo: Path, hooks: Path) -> str | None:
    """`not_a_repo`, `shared_hooks_dir`, `tracked_hooks_dir`, or None.

    The hooks directory is accepted only inside this repository's own git
    directory, which is where git keeps hooks by default and where this
    project's `core.hooksPath` points. Anywhere else, it may be shared with
    other repositories (a global `core.hooksPath`, or one directory named
    in several repositories' config), or tracked in the work tree.
    """
    inside = _git_text(["rev-parse", "--is-inside-work-tree"], repo)
    if inside is None or inside.strip() != "true":
        return "not_a_repo"  # bare, or inside .git: the hook would never run
    # A core.hooksPath that doesn't come from this repository's own config
    # (global, system, or environment) applies to other repositories too,
    # even when it names this repository's .git/hooks.
    effective = _git_text(["config", "--get", "core.hooksPath"], repo)
    local = _git_text(["config", "--local", "--get", "core.hooksPath"], repo)
    if effective is not None and effective != local:
        return "shared_hooks_dir"
    common = _git_text(["rev-parse", "--path-format=absolute", "--git-common-dir"], repo)
    if common is None:
        return "not_a_repo"
    h = hooks.resolve()
    try:
        h.relative_to(Path(common.strip()).resolve())
        return None
    except ValueError:
        pass
    top = _git_text(["rev-parse", "--show-toplevel"], repo)
    if top:
        try:
            h.relative_to(Path(top.strip()).resolve())
            return "tracked_hooks_dir"
        except ValueError:
            pass
    return "shared_hooks_dir"


def git_hook_command_line(command: str) -> str:
    """The shell lines the block runs; also what setup prints when it
    can't edit a hook itself.

    One `git rev-parse` yields this worktree's git directory, where a
    rebase keeps its state, and the commit just made. The rebase check
    and the hash are settled here, synchronously, so the background
    process gets exactly this commit.
    """
    quoted = "'" + command.replace("'", "'\\''") + "'"
    return (
        "_aelf_out=$(git rev-parse --absolute-git-dir HEAD 2>/dev/null) &&\n"
        "_aelf_dir=${_aelf_out%%\n*} && _aelf_rev=${_aelf_out##*\n} &&\n"
        '[ ! -d "$_aelf_dir/rebase-merge" ] && [ ! -d "$_aelf_dir/rebase-apply" ] &&\n'
        f'( {quoted} --git-hook "$_aelf_rev" </dev/null >/dev/null 2>&1 & )\n'
    )


def _git_hook_block(command: str, *, created: bool) -> str:
    return (
        f"{GIT_HOOK_BEGIN}\n"
        + (f"{GIT_HOOK_CREATED}\n" if created else "")
        + "# Starts aelf-commit-ingest in the background after each commit,\n"
        "# so the commit doesn't wait. The command stores nothing in\n"
        "# aelfrice memory. Skips commits that a rebase replays. Delete\n"
        "# this block to stop it.\n"
        + git_hook_command_line(command)
        + f"{GIT_HOOK_END}\n"
    )


def _split_git_hook_block(text: str) -> tuple[str, str | None]:
    """`(text without the block, the block or None)`."""
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    block: list[str] = []
    inside = False
    for ln in lines:
        if ln.rstrip("\n") == GIT_HOOK_BEGIN:
            inside = True
            block.append(ln)
            continue
        if inside:
            block.append(ln)
            if ln.rstrip("\n") == GIT_HOOK_END:
                inside = False
            continue
        out.append(ln)
    return "".join(out), ("".join(block) if block else None)


def _write_lf(path: Path, text: str) -> None:
    """Write `text` as UTF-8 bytes. `write_text` would turn every `\\n`
    into `\\r\\n` on Windows, which `sh` can't run and this installer
    then refuses to edit."""
    path.write_bytes(text.encode("utf-8"))


def _editable_hook_text(path: Path) -> str | None:
    """The hook's text if aelfrice can edit and restore it exactly."""
    if path.is_symlink() or not os.access(path, os.X_OK):
        return None
    try:
        text = path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    if "\r" in text:
        return None
    first, sep, _ = text.partition("\n")
    if not sep or first not in _SHELL_SHEBANGS:
        return None
    return text


def install_commit_ingest_git_hook(repo: Path, *, command: str) -> GitHookResult:
    """Add the commit-ingest block to `repo`'s `post-commit` hook.

    Idempotent: a block for the same command is left alone, and a block
    for a different command is replaced. An existing hook keeps every
    byte it had, and its mode. See `GitHookResult` for the refusals.
    """
    if not command:
        raise ValueError("command must be a non-empty string")
    hooks = _git_hooks_dir(repo)
    if hooks is None:
        return GitHookResult(path=None, status="not_a_repo")
    problem = _hooks_dir_problem(repo, hooks)
    if problem == "not_a_repo":
        return GitHookResult(path=None, status=problem)
    if problem is not None:
        return GitHookResult(path=hooks / GIT_HOOK_NAME, status=problem)
    path = hooks / GIT_HOOK_NAME
    if path.exists() or path.is_symlink():
        text = _editable_hook_text(path)
        if text is None:
            return GitHookResult(path=path, status="foreign_hook")
        rest, old_block = _split_git_hook_block(text)
        created = old_block is not None and GIT_HOOK_CREATED in old_block
        block = _git_hook_block(command, created=created)
        if old_block == block:
            return GitHookResult(path=path, status="already_present")
        shebang, _, body = rest.partition("\n")
        _write_lf(path, shebang + "\n" + block + body)
    else:
        hooks.mkdir(parents=True, exist_ok=True)
        _write_lf(path, "#!/bin/sh\n" + _git_hook_block(command, created=True))
        path.chmod(0o755)
    return GitHookResult(path=path, status="installed")


def uninstall_commit_ingest_git_hook(repo: Path) -> GitHookResult:
    """Remove the commit-ingest block from `repo`'s `post-commit` hook.

    The rest of the hook is restored exactly. A hook aelfrice created is
    deleted.
    """
    hooks = _git_hooks_dir(repo)
    if hooks is None:
        return GitHookResult(path=None, status="not_a_repo")
    path = hooks / GIT_HOOK_NAME
    if not path.exists() or path.is_symlink():
        return GitHookResult(path=path, status="absent")
    try:
        text = path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return GitHookResult(path=path, status="absent")
    rest, block = _split_git_hook_block(text)
    if block is None:
        return GitHookResult(path=path, status="absent")
    if GIT_HOOK_CREATED in block and not rest.partition("\n")[2].strip():
        path.unlink()
    else:
        _write_lf(path, rest)
    return GitHookResult(path=path, status="removed")


def commit_ingest_git_hook_path(repo: Path) -> Path | None:
    """Return `repo`'s `post-commit` path when it holds aelfrice's block, else None."""
    hooks = _git_hooks_dir(repo)
    if hooks is None:
        return None
    path = hooks / GIT_HOOK_NAME
    if not path.exists() or path.is_symlink():
        return None
    try:
        text = path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    _, block = _split_git_hook_block(text)
    return path if block is not None else None


def _nearest_existing_ancestor(path: Path) -> Path | None:
    curr = path
    while True:
        if curr.exists() or curr.is_symlink():
            return curr
        parent = curr.parent
        if parent == curr:
            return None
        curr = parent


def _dir_writable_error(target: Path, container: Path, action: str) -> str | None:
    if container.is_symlink() and not container.exists():
        return f"cannot {action} {target}: {container} is a broken symlink"
    if container.exists() and not container.is_dir():
        return f"cannot {action} {target}: {container} is not a directory"
    if container.exists() and not os.access(container, os.W_OK | os.X_OK):
        return f"cannot {action} {target}: {container} is not writable"
    return None


def _preflight_existing_git_hook(path: Path, hooks: Path, command: str) -> str | None:
    text = _editable_hook_text(path)
    if text is None:
        return None
    _, old_block = _split_git_hook_block(text)
    created = old_block is not None and GIT_HOOK_CREATED in old_block
    if old_block == _git_hook_block(command, created=created):
        return None
    if not os.access(hooks, os.X_OK) or not os.access(path, os.W_OK):
        return f"cannot update git hook {path}: permission denied"
    return None


def preflight_commit_ingest_git_hook_install(repo: Path, *, command: str) -> str | None:
    """Return an error string if installing the git `post-commit` hook would fail."""
    if not command:
        return "commit-ingest hook command must be a non-empty string"
    hooks = _git_hooks_dir(repo)
    if hooks is None or _hooks_dir_problem(repo, hooks) is not None:
        return None
    path = hooks / GIT_HOOK_NAME
    if path.exists() or path.is_symlink():
        return _preflight_existing_git_hook(path, hooks, command)
    ancestor = _nearest_existing_ancestor(hooks)
    if ancestor is None:
        return None
    return _dir_writable_error(path, ancestor, "create git hook")


def preflight_commit_ingest_git_hook_uninstall(repo: Path) -> str | None:
    """Return an error string if removing the git `post-commit` hook would fail."""
    hooks = _git_hooks_dir(repo)
    if hooks is None:
        return None
    path = hooks / GIT_HOOK_NAME
    if not path.exists() or path.is_symlink():
        return None
    try:
        text = path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    rest, block = _split_git_hook_block(text)
    if block is None:
        return None
    if GIT_HOOK_CREATED in block and not rest.partition("\n")[2].strip():
        if not os.access(hooks, os.W_OK | os.X_OK):
            return f"cannot remove git hook {path}: {hooks} is not writable"
        return None
    if not os.access(hooks, os.X_OK) or not os.access(path, os.W_OK):
        return f"cannot update git hook {path}: permission denied"
    return None


# --- Claude-memory mirror wiring (#985) -------------------------------


CLAUDE_MEMORY_MIRROR_EVENT: Final[str] = "PostToolUse"
CLAUDE_MEMORY_MIRROR_MATCHER: Final[str] = "Write|Edit|MultiEdit"
CLAUDE_MEMORY_MIRROR_SCRIPT_NAME: Final[str] = "aelf-claude-memory-mirror"


def resolve_claude_memory_mirror_command(scope: SettingsScope) -> str:
    """Pick the absolute aelf-claude-memory-mirror path for `scope`.

    Same routing primitive as `resolve_commit_ingest_command`.
    """
    return _resolve_script(CLAUDE_MEMORY_MIRROR_SCRIPT_NAME, scope)


def install_claude_memory_mirror_hook(
    settings_path: Path, *, command: str, timeout: int | None = None,
) -> InstallResult:
    """Add a PostToolUse:matcher=Write|Edit|MultiEdit hook entry (#985).

    Idempotent against the same `command`. Coexists with the commit-ingest
    PostToolUse:Bash entry — the matcher-aware dedup in
    `_install_or_replace_entry` keys on (command, matcher), so the two
    PostToolUse hooks never collide.

    The installed hook is inert until the user enables the mirror flag
    (`AELFRICE_MIRROR_CLAUDE_MEMORY` env or `[memory] mirror_claude_memory`
    in `.aelfrice.toml`); see `claude_memory.is_mirror_enabled`.
    """
    if not command:
        raise ValueError("command must be a non-empty string")
    data = _load_settings(settings_path)
    entries = _get_event_list(data, CLAUDE_MEMORY_MIRROR_EVENT, create=True)
    if _install_or_replace_entry(
        entries,
        command=command,
        timeout=timeout,
        status_message=None,
        matcher=CLAUDE_MEMORY_MIRROR_MATCHER,
    ):
        return InstallResult(
            path=settings_path, installed=False, already_present=True,
        )
    _atomic_write(settings_path, data)
    return InstallResult(
        path=settings_path, installed=True, already_present=False,
    )


def uninstall_claude_memory_mirror_hook(
    settings_path: Path, *,
    command: str | None = None,
    command_basename: str | None = None,
) -> UninstallResult:
    """Strip the PostToolUse mirror entry matching `command` or
    `command_basename`. Pass exactly one. Other PostToolUse entries
    (commit-ingest Bash, other tools) are left alone.
    """
    if command is None and command_basename is None:
        raise ValueError("provide command or command_basename")
    if command is not None and command_basename is not None:
        raise ValueError("command and command_basename are mutually exclusive")
    if not settings_path.exists():
        return UninstallResult(path=settings_path, removed=0)
    data = _load_settings(settings_path)
    entries = _get_event_list(data, CLAUDE_MEMORY_MIRROR_EVENT, create=False)
    if entries is None:
        return UninstallResult(path=settings_path, removed=0)
    before = len(entries)
    if command is not None:
        kept = [e for e in entries if not _entry_matches(e, command)]
    else:
        assert command_basename is not None
        kept = [e for e in entries if not _entry_matches_basename(e, command_basename)]
    removed = before - len(kept)
    if removed == 0:
        return UninstallResult(path=settings_path, removed=0)
    entries[:] = kept
    if not kept:
        _prune_empty_event_key(data, CLAUDE_MEMORY_MIRROR_EVENT)
    _atomic_write(settings_path, data)
    return UninstallResult(path=settings_path, removed=removed)


# --- Search-tool wiring -----------------------------------------------


SEARCH_TOOL_EVENT: Final[str] = "PreToolUse"
# SEARCH_TOOL_MATCHER, imported above, is the installed matcher. #1626
# added the web tools to the local ones: aelfrice must run BEFORE any
# search, or the ordering that makes this hook valuable is lost. #1628
# moved it to `aelfrice.search_tool_names`, where it derives from the
# same `SEARCH_TOOL_NAMES` tuple the hook dispatches on.

# Matcher strings this hook used to ship under.
#
# `_install_or_replace_entry` keys on (command, matcher), so widening the
# matcher does NOT replace an entry installed under the old one — it
# appends a second. Both then match Grep and Glob, so every Grep call
# would run the hook twice: two store opens, two retrievals, and the
# locked block injected twice, because `filter_against_ring` lets locked
# beliefs through as new every time. `prune_broken_aelf_hooks` does not
# remove it either; the entry is not broken, just superseded.
#
# Every existing install is the affected case, so install removes these
# before appending. Append to this tuple whenever SEARCH_TOOL_MATCHER
# changes, and never remove an entry: a user upgrading from any prior
# version has to land on exactly one.
SUPERSEDED_SEARCH_TOOL_MATCHERS: Final[tuple[str, ...]] = ("Grep|Glob",)
SEARCH_TOOL_SCRIPT_NAME: Final[str] = "aelf-search-tool-hook"

SEARCH_TOOL_BASH_MATCHER: Final[str] = "Bash"
# The Bash matcher reuses the same entry-point script as the search-tool hook;
# both matchers route into aelfrice.hook_search_tool:main which dispatches
# on tool_name internally.
SEARCH_TOOL_BASH_SCRIPT_NAME: Final[str] = "aelf-search-tool-hook"

LOCK_GUARD_EDIT_EVENT: Final[str] = "PreToolUse"
LOCK_GUARD_EDIT_MATCHER: Final[str] = "Write|Edit|MultiEdit|NotebookEdit"
# Reuses `aelf-search-tool-hook`: `hook_search_tool.main` runs the prohibitive
# user-lock guard before search dispatch, blocking violating edits/writes
# with exit code 2 without injecting search context.
LOCK_GUARD_EDIT_SCRIPT_NAME: Final[str] = "aelf-search-tool-hook"


def resolve_search_tool_command(scope: SettingsScope) -> str:
    """Pick the absolute aelf-search-tool-hook path for `scope`.

    Same routing primitive as resolve_commit_ingest_command: project
    scope pins to the venv next to sys.executable; user scope prefers
    $PATH (typically a pipx install).
    """
    return _resolve_script(SEARCH_TOOL_SCRIPT_NAME, scope)


def _drop_superseded_search_entries(
    entries: list[dict[str, object]], *, command: str
) -> bool:
    """Retire this hook from a superseded matcher. True if anything went.

    Scoped to `command`, so a user's own PreToolUse entry that happens to
    sit on the old matcher is left alone: only hooks running THIS command
    are retired, and only from a matcher aelfrice itself used to install.

    Granular to the inner hook, not the entry. A settings file may group
    our hook and a user's onto one matcher; retiring the whole entry
    would delete theirs, and keeping the whole entry leaves the duplicate
    this exists to prevent. So our hooks are dropped out of the inner
    list and the entry survives if anything else does.

    Compared by ownership key rather than a raw basename, because the
    same hook is installed by absolute path and the path differs between
    a venv install and a `uv tool` one. `Path(command).name` is not that
    rule: it keeps a trailing argument (`aelf-hook --debug`), a closing
    quote (`"…/my bin/aelf-hook"`), and a Windows `.EXE` suffix, and in
    each of those shapes the old entry survived. `_command_basename` and
    `launcher.command_program_keys` are the rule the rest of this file
    already uses, hardened against those exact shapes by #1412/#1482.
    """
    target = _command_basename(command)
    if not target:
        return False
    keep: list[dict[str, object]] = []
    removed = False
    for entry in entries:
        matcher = entry.get("matcher")
        inner = entry.get(_INNER_HOOKS_KEY)
        if matcher not in SUPERSEDED_SEARCH_TOOL_MATCHERS or not isinstance(
            inner, list
        ):
            keep.append(entry)
            continue
        # Drop only OUR hooks out of the inner list, and keep the entry
        # if anything of someone else's survives. An earlier revision
        # required *every* inner hook to be ours before retiring the
        # entry, which was safe but incomplete: a settings file that
        # grouped a user's own hook onto the same matcher kept the
        # superseded entry, and the duplicate this exists to prevent
        # came back for exactly those installs.
        surviving: list[object] = []
        dropped_here = False
        for hook in cast(list[object], inner):
            # A bare string is a command too. The settings schema wants
            # `{"type": ..., "command": ...}`, but a hand-edited file
            # may hold the command string directly, and skipping those
            # left the superseded entry -- and so the duplicate -- in
            # place for exactly the users most likely to have edited
            # the file by hand.
            if isinstance(hook, str):
                if target in launcher.command_program_keys(hook):
                    dropped_here = True
                    continue
                surviving.append(hook)
                continue
            if not isinstance(hook, dict):
                surviving.append(hook)
                continue
            hook_dict = cast(dict[str, object], hook)
            stored = str(hook_dict.get(_COMMAND_KEY, ""))
            # Asymmetric on purpose, per #1482. `target` is the most
            # specific reading of a path THIS project resolved; the
            # stored side is a command someone else may have written, so
            # it is accepted under ANY reading. Symmetrising either way
            # reintroduces #1412: two first-token keys make every hook
            # of a spaced install compare equal, and two most-specific
            # keys stop matching an entry whose path splits differently.
            if target in launcher.command_program_keys(stored):
                dropped_here = True
                continue
            surviving.append(hook_dict)
        if not dropped_here:
            keep.append(entry)
            continue
        removed = True
        if surviving:
            entry[_INNER_HOOKS_KEY] = surviving
            keep.append(entry)
    if removed:
        entries[:] = keep
    return removed


def install_search_tool_hook(
    settings_path: Path, *, command: str, timeout: int | None = None,
) -> InstallResult:
    """Add a PreToolUse hook entry on `SEARCH_TOOL_MATCHER` running `command`.

    Idempotent against the same `command`. Coexists with other PreToolUse
    entries — appending only after confirming no matching entry already
    exists for the same command.
    """
    if not command:
        raise ValueError("command must be a non-empty string")
    data = _load_settings(settings_path)
    entries = _get_event_list(data, SEARCH_TOOL_EVENT, create=True)
    # #1626: retire entries on a superseded matcher first, or widening
    # the matcher leaves every existing install with two entries that
    # both match Grep and Glob, firing this hook twice per call.
    removed_superseded = _drop_superseded_search_entries(entries, command=command)
    if _install_or_replace_entry(
        entries,
        command=command,
        timeout=timeout,
        status_message=None,
        matcher=SEARCH_TOOL_MATCHER,
    ) and not removed_superseded:
        return InstallResult(
            path=settings_path, installed=False, already_present=True,
        )
    _atomic_write(settings_path, data)
    return InstallResult(
        path=settings_path, installed=True, already_present=False,
    )


def uninstall_search_tool_hook(
    settings_path: Path, *,
    command: str | None = None,
    command_basename: str | None = None,
) -> UninstallResult:
    """Strip PreToolUse entries matching `command` or `command_basename`.

    Pass exactly one of the two. Other PreToolUse entries (other matchers,
    other tools) are left alone, including sibling matchers on the same
    script (`SEARCH_TOOL_BASH_MATCHER`, `LOCK_GUARD_EDIT_MATCHER`).
    """
    if command is None and command_basename is None:
        raise ValueError("provide command or command_basename")
    if command is not None and command_basename is not None:
        raise ValueError("command and command_basename are mutually exclusive")
    if not settings_path.exists():
        return UninstallResult(path=settings_path, removed=0)
    data = _load_settings(settings_path)
    entries = _get_event_list(data, SEARCH_TOOL_EVENT, create=False)
    if entries is None:
        return UninstallResult(path=settings_path, removed=0)
    before = len(entries)
    sibling_matchers = (SEARCH_TOOL_BASH_MATCHER, LOCK_GUARD_EDIT_MATCHER)
    if command is not None:
        kept = [
            e for e in entries
            if not (
                e.get("matcher") not in sibling_matchers
                and _entry_matches(e, command)
            )
        ]
    else:
        assert command_basename is not None
        kept = [
            e for e in entries
            if not (
                e.get("matcher") not in sibling_matchers
                and _entry_matches_basename(e, command_basename)
            )
        ]
    removed = before - len(kept)
    if removed == 0:
        return UninstallResult(path=settings_path, removed=0)
    entries[:] = kept
    if not kept:
        _prune_empty_event_key(data, SEARCH_TOOL_EVENT)
    _atomic_write(settings_path, data)
    return UninstallResult(path=settings_path, removed=removed)


def resolve_search_tool_bash_command(scope: SettingsScope) -> str:
    """Pick the absolute aelf-search-tool-hook path for the Bash matcher.

    The Bash-matcher PreToolUse hook reuses the same script as the
    search-tool hook (aelf-search-tool-hook). Both matchers dispatch
    internally on tool_name. Resolution rules mirror resolve_search_tool_command.
    """
    return _resolve_script(SEARCH_TOOL_BASH_SCRIPT_NAME, scope)


def install_search_tool_bash_hook(
    settings_path: Path, *, command: str, timeout: int | None = None,
) -> InstallResult:
    """Add a PreToolUse:matcher=Bash hook entry running `command`.

    Idempotent: a second call with the same `command` and a Bash matcher
    already present is a no-op. Coexists with the search-tool
    entry — both hooks may share the same command string (the script
    dispatches on tool_name internally) and will be stored as separate
    entries distinguished by their `matcher` field.

    The Bash matcher uses a separate hook entry (different matcher field)
    from the search-tool matcher so they can be installed / removed
    independently per the v1.5.0 spec (§ AC7).
    """
    if not command:
        raise ValueError("command must be a non-empty string")
    data = _load_settings(settings_path)
    entries = _get_event_list(data, SEARCH_TOOL_EVENT, create=True)
    # _install_or_replace_entry's matcher-aware dedup keeps this entry
    # distinct from the search-tool-matcher entry (same script
    # basename, different matcher → different hook per the v1.5.0 spec).
    if _install_or_replace_entry(
        entries,
        command=command,
        timeout=timeout,
        status_message=None,
        matcher=SEARCH_TOOL_BASH_MATCHER,
    ):
        return InstallResult(
            path=settings_path, installed=False, already_present=True,
        )
    _atomic_write(settings_path, data)
    return InstallResult(
        path=settings_path, installed=True, already_present=False,
    )


def uninstall_search_tool_bash_hook(
    settings_path: Path, *,
    command: str | None = None,
    command_basename: str | None = None,
) -> UninstallResult:
    """Strip PreToolUse Bash-matcher entries matching `command` or `command_basename`.

    Pass exactly one of the two. Other PreToolUse entries (the
    search-tool entry or other matchers) are left alone. Since the Bash
    and search-tool hooks share the same script name,
    uninstall_search_tool_bash_hook only removes entries whose matcher
    field is "Bash" — an entry on `SEARCH_TOOL_MATCHER`, or on any
    matcher in `SUPERSEDED_SEARCH_TOOL_MATCHERS` that an older install
    left behind, is unaffected.
    """
    if command is None and command_basename is None:
        raise ValueError("provide command or command_basename")
    if command is not None and command_basename is not None:
        raise ValueError("command and command_basename are mutually exclusive")
    if not settings_path.exists():
        return UninstallResult(path=settings_path, removed=0)
    data = _load_settings(settings_path)
    entries = _get_event_list(data, SEARCH_TOOL_EVENT, create=False)
    if entries is None:
        return UninstallResult(path=settings_path, removed=0)
    before = len(entries)
    if command is not None:
        kept = [
            e for e in entries
            if not (
                e.get("matcher") == SEARCH_TOOL_BASH_MATCHER
                and _entry_matches(e, command)
            )
        ]
    else:
        assert command_basename is not None
        kept = [
            e for e in entries
            if not (
                e.get("matcher") == SEARCH_TOOL_BASH_MATCHER
                and _entry_matches_basename(e, command_basename)
            )
        ]
    removed = before - len(kept)
    if removed == 0:
        return UninstallResult(path=settings_path, removed=0)
    entries[:] = kept
    if not kept:
        _prune_empty_event_key(data, SEARCH_TOOL_EVENT)
    _atomic_write(settings_path, data)
    return UninstallResult(path=settings_path, removed=removed)


def resolve_lock_guard_edit_command(scope: SettingsScope) -> str:
    """Pick the absolute aelf-search-tool-hook path for the edit lock-guard."""
    return _resolve_script(LOCK_GUARD_EDIT_SCRIPT_NAME, scope)


def install_lock_guard_edit_hook(
    settings_path: Path, *, command: str, timeout: int | None = None,
) -> InstallResult:
    """Add a PreToolUse:matcher=Write|Edit|MultiEdit|NotebookEdit hook entry.

    Coexists with the search-tool and Bash entries on `aelf-search-tool-hook`
    because `_install_or_replace_entry` keys on `(matcher, basename)`.
    """
    return _install_event_hook(
        settings_path,
        event_key=LOCK_GUARD_EDIT_EVENT,
        command=command,
        timeout=timeout,
        status_message=None,
        matcher=LOCK_GUARD_EDIT_MATCHER,
    )


def uninstall_lock_guard_edit_hook(
    settings_path: Path, *,
    command: str | None = None,
    command_basename: str | None = None,
) -> UninstallResult:
    """Strip PreToolUse edit-guard entries matching `command` or `command_basename`.

    Only removes entries whose `matcher` is `LOCK_GUARD_EDIT_MATCHER` so the
    sibling `SEARCH_TOOL_MATCHER` and `SEARCH_TOOL_BASH_MATCHER` entries remain
    untouched.
    """
    return _uninstall_event_hook(
        settings_path,
        event_key=LOCK_GUARD_EDIT_EVENT,
        command=command,
        command_basename=command_basename,
        matcher=LOCK_GUARD_EDIT_MATCHER,
    )


# --- Agent-context wiring (#1068) ----------------------------------------


AGENT_CONTEXT_EVENT: Final[str] = "PreToolUse"
# Anchored so the regex can never partial-match TaskCreate / TaskGet /
# TaskUpdate etc. "Agent" is the current dispatch-tool name; "Task" the
# legacy one. The hook re-checks tool_name exactly, so an over-broad
# matcher would only waste process spawns — anchor anyway.
AGENT_CONTEXT_MATCHER: Final[str] = "^(Agent|Task)$"
AGENT_CONTEXT_SCRIPT_NAME: Final[str] = "aelf-agent-context-hook"


def resolve_agent_context_command(scope: SettingsScope) -> str:
    """Pick the absolute aelf-agent-context-hook path for `scope`.

    Same routing primitive as resolve_search_tool_command: project
    scope pins to the venv next to sys.executable; user scope prefers
    $PATH.
    """
    return _resolve_script(AGENT_CONTEXT_SCRIPT_NAME, scope)


def install_agent_context_hook(
    settings_path: Path, *, command: str, timeout: int | None = None,
) -> InstallResult:
    """Add a PreToolUse:matcher=^(Agent|Task)$ hook entry running `command`.

    Idempotent against the same `command`. Coexists with other PreToolUse
    entries (search-tool / Bash matchers) — appending only after confirming
    no matching entry already exists for the same command.
    """
    if not command:
        raise ValueError("command must be a non-empty string")
    data = _load_settings(settings_path)
    entries = _get_event_list(data, AGENT_CONTEXT_EVENT, create=True)
    if _install_or_replace_entry(
        entries,
        command=command,
        timeout=timeout,
        status_message=None,
        matcher=AGENT_CONTEXT_MATCHER,
    ):
        return InstallResult(
            path=settings_path, installed=False, already_present=True,
        )
    _atomic_write(settings_path, data)
    return InstallResult(
        path=settings_path, installed=True, already_present=False,
    )


def uninstall_agent_context_hook(
    settings_path: Path, *,
    command: str | None = None,
    command_basename: str | None = None,
) -> UninstallResult:
    """Strip PreToolUse entries matching `command` or `command_basename`.

    Pass exactly one of the two. The script name is unique to this hook,
    so basename matching cannot collide with the search-tool entries.
    Other PreToolUse entries are left alone.
    """
    if command is None and command_basename is None:
        raise ValueError("provide command or command_basename")
    if command is not None and command_basename is not None:
        raise ValueError("command and command_basename are mutually exclusive")
    if not settings_path.exists():
        return UninstallResult(path=settings_path, removed=0)
    data = _load_settings(settings_path)
    entries = _get_event_list(data, AGENT_CONTEXT_EVENT, create=False)
    if entries is None:
        return UninstallResult(path=settings_path, removed=0)
    before = len(entries)
    if command is not None:
        kept = [e for e in entries if not _entry_matches(e, command)]
    else:
        assert command_basename is not None
        kept = [e for e in entries if not _entry_matches_basename(e, command_basename)]
    removed = before - len(kept)
    if removed == 0:
        return UninstallResult(path=settings_path, removed=0)
    entries[:] = kept
    if not kept:
        _prune_empty_event_key(data, AGENT_CONTEXT_EVENT)
    _atomic_write(settings_path, data)
    return UninstallResult(path=settings_path, removed=removed)


# --- SubagentStop wiring (#1964) ---------------------------------------


SUBAGENT_STOP_EVENT: Final[str] = "SubagentStop"
SUBAGENT_STOP_SCRIPT_NAME: Final[str] = "aelf-subagent-stop-hook"


def resolve_subagent_stop_hook_command(scope: SettingsScope) -> str:
    """Pick the absolute aelf-subagent-stop-hook path for `scope`."""
    return _resolve_script(SUBAGENT_STOP_SCRIPT_NAME, scope)


def install_subagent_stop_hook(
    settings_path: Path,
    *,
    command: str,
    timeout: int | None = None,
    status_message: str | None = None,
) -> InstallResult:
    """Add a SubagentStop hook entry running `command`. Idempotent."""
    if not command:
        raise ValueError("command must be a non-empty string")
    data = _load_settings(settings_path)
    entries = _get_event_list(data, SUBAGENT_STOP_EVENT, create=True)
    if _install_or_replace_entry(
        entries,
        command=command,
        timeout=timeout,
        status_message=status_message,
    ):
        return InstallResult(
            path=settings_path, installed=False, already_present=True,
        )
    _atomic_write(settings_path, data)
    return InstallResult(
        path=settings_path, installed=True, already_present=False,
    )


def uninstall_subagent_stop_hook(
    settings_path: Path,
    *,
    command: str | None = None,
    command_basename: str | None = None,
) -> UninstallResult:
    """Remove SubagentStop entries matching `command` or `command_basename`."""
    if command is None and command_basename is None:
        raise ValueError("provide command or command_basename")
    if command is not None and command_basename is not None:
        raise ValueError("command and command_basename are mutually exclusive")
    if not settings_path.exists():
        return UninstallResult(path=settings_path, removed=0)
    data = _load_settings(settings_path)
    entries = _get_event_list(data, SUBAGENT_STOP_EVENT, create=False)
    if entries is None:
        return UninstallResult(path=settings_path, removed=0)
    before = len(entries)
    if command is not None:
        kept = [e for e in entries if not _entry_matches(e, command)]
    else:
        assert command_basename is not None
        kept = [
            e for e in entries
            if not _entry_matches_basename(e, command_basename)
        ]
    removed = before - len(kept)
    if removed == 0:
        return UninstallResult(path=settings_path, removed=0)
    entries[:] = kept
    if not kept:
        _prune_empty_event_key(data, SUBAGENT_STOP_EVENT)
    _atomic_write(settings_path, data)
    return UninstallResult(path=settings_path, removed=removed)


# --- SessionStart wiring -----------------------------------------------


def resolve_session_start_hook_command(scope: SettingsScope) -> str:
    """Pick the absolute aelf-session-start-hook path for `scope`.

    Same routing primitive as resolve_hook_command and
    resolve_transcript_logger_command: project scope pins to the venv
    next to sys.executable; user scope prefers $PATH.
    """
    return _resolve_script(SESSION_START_HOOK_SCRIPT_NAME, scope)


def install_session_start_hook(
    settings_path: Path,
    *,
    command: str,
    timeout: int | None = None,
    status_message: str | None = None,
) -> InstallResult:
    """Add a SessionStart hook entry running `command`. Idempotent.

    SessionStart fires once per Claude Code session, before any user
    message. The aelfrice handler injects L0 locked beliefs as the
    session's baseline context.

    Coexists with the UserPromptSubmit and transcript-ingest hooks
    independently; the three events live under separate keys in
    settings.json's hooks block and never disturb each other.
    """
    if not command:
        raise ValueError("command must be a non-empty string")
    data = _load_settings(settings_path)
    entries = _get_event_list(data, SESSION_START_EVENT_KEY, create=True)
    if _install_or_replace_entry(
        entries,
        command=command,
        timeout=timeout,
        status_message=status_message,
    ):
        return InstallResult(
            path=settings_path, installed=False, already_present=True
        )
    _atomic_write(settings_path, data)
    return InstallResult(
        path=settings_path, installed=True, already_present=False
    )


def uninstall_session_start_hook(
    settings_path: Path,
    *,
    command: str | None = None,
    command_basename: str | None = None,
) -> UninstallResult:
    """Remove SessionStart entries matching `command` or `command_basename`.

    Same exact/basename match semantics as
    uninstall_user_prompt_submit_hook. Returns removed=0 if the file
    does not exist or has no matching entry.
    """
    if command is None and command_basename is None:
        raise ValueError("provide command or command_basename")
    if command is not None and command_basename is not None:
        raise ValueError("command and command_basename are mutually exclusive")
    if command is not None and not command:
        raise ValueError("command must be a non-empty string")
    if command_basename is not None and not command_basename:
        raise ValueError("command_basename must be a non-empty string")
    if not settings_path.exists():
        return UninstallResult(path=settings_path, removed=0)
    data = _load_settings(settings_path)
    entries = _get_event_list(data, SESSION_START_EVENT_KEY, create=False)
    if entries is None:
        return UninstallResult(path=settings_path, removed=0)
    before = len(entries)
    if command is not None:
        kept = [e for e in entries if not _entry_matches(e, command)]
    else:
        assert command_basename is not None
        kept = [
            e for e in entries
            if not _entry_matches_basename(e, command_basename)
        ]
    removed = before - len(kept)
    if removed == 0:
        return UninstallResult(path=settings_path, removed=0)
    entries[:] = kept
    if not kept:
        _prune_empty_event_key(data, SESSION_START_EVENT_KEY)
    _atomic_write(settings_path, data)
    return UninstallResult(path=settings_path, removed=removed)


# --- Stop hook wiring (#582) ------------------------------------------


def resolve_stop_hook_command(scope: SettingsScope) -> str:
    """Pick the absolute aelf-stop-hook path for `scope`.

    Same routing primitive as resolve_session_start_hook_command: project
    scope pins to the venv next to sys.executable; user scope prefers
    $PATH.
    """
    return _resolve_script(STOP_HOOK_SCRIPT_NAME, scope)


def install_stop_hook(
    settings_path: Path,
    *,
    command: str,
    timeout: int | None = None,
    status_message: str | None = None,
) -> InstallResult:
    """Add a Stop hook entry running `command`. Idempotent.

    Stop fires once per assistant-turn end. The aelfrice handler
    enumerates correction-class beliefs created in the current session
    that aren't yet user-locked and prompts the user to lock them so
    they survive context resets (#582).

    Coexists with the transcript-ingest Stop entry (which appends
    assistant-turn rows to turns.jsonl); the two are separate entries
    under the same Stop event key and never disturb each other.
    """
    if not command:
        raise ValueError("command must be a non-empty string")
    data = _load_settings(settings_path)
    entries = _get_event_list(data, STOP_EVENT_KEY, create=True)
    if _install_or_replace_entry(
        entries,
        command=command,
        timeout=timeout,
        status_message=status_message,
    ):
        return InstallResult(
            path=settings_path, installed=False, already_present=True
        )
    _atomic_write(settings_path, data)
    return InstallResult(
        path=settings_path, installed=True, already_present=False
    )


def uninstall_stop_hook(
    settings_path: Path,
    *,
    command: str | None = None,
    command_basename: str | None = None,
) -> UninstallResult:
    """Remove Stop entries matching `command` or `command_basename`.

    Same exact/basename match semantics as
    uninstall_session_start_hook. Returns removed=0 if the file does
    not exist or has no matching entry.
    """
    if command is None and command_basename is None:
        raise ValueError("provide command or command_basename")
    if command is not None and command_basename is not None:
        raise ValueError("command and command_basename are mutually exclusive")
    if command is not None and not command:
        raise ValueError("command must be a non-empty string")
    if command_basename is not None and not command_basename:
        raise ValueError("command_basename must be a non-empty string")
    if not settings_path.exists():
        return UninstallResult(path=settings_path, removed=0)
    data = _load_settings(settings_path)
    entries = _get_event_list(data, STOP_EVENT_KEY, create=False)
    if entries is None:
        return UninstallResult(path=settings_path, removed=0)
    before = len(entries)
    if command is not None:
        kept = [e for e in entries if not _entry_matches(e, command)]
    else:
        assert command_basename is not None
        kept = [
            e for e in entries
            if not _entry_matches_basename(e, command_basename)
        ]
    removed = before - len(kept)
    if removed == 0:
        return UninstallResult(path=settings_path, removed=0)
    entries[:] = kept
    if not kept:
        _prune_empty_event_key(data, STOP_EVENT_KEY)
    _atomic_write(settings_path, data)
    return UninstallResult(path=settings_path, removed=removed)


# --- Pre-issue-create guard wiring (#941) --------------------------------


PRE_ISSUE_GUARD_EVENT: Final[str] = "PreToolUse"
PRE_ISSUE_GUARD_MATCHER: Final[str] = "Bash"
PRE_ISSUE_GUARD_SCRIPT_NAME: Final[str] = "aelf-pre-issue-hook"


def resolve_pre_issue_guard_command(scope: SettingsScope) -> str:
    """Pick the absolute aelf-pre-issue-hook path for `scope`.

    Same routing primitive as resolve_search_tool_bash_command: project
    scope pins to the venv next to sys.executable; user scope prefers
    $PATH (typically a uv tool install).
    """
    return _resolve_script(PRE_ISSUE_GUARD_SCRIPT_NAME, scope)


def install_pre_issue_guard_hook(
    settings_path: Path, *, command: str, timeout: int | None = None,
) -> InstallResult:
    """Add a PreToolUse:Bash hook entry running *command* for issue-dup detection.

    Idempotent: a second call with the same *command* is a no-op.  Coexists
    with the search-tool Bash-matcher entry — both hooks have the same
    ``matcher`` value but different ``command`` values, so the dedup key
    (basename) distinguishes them.
    """
    if not command:
        raise ValueError("command must be a non-empty string")
    data = _load_settings(settings_path)
    entries = _get_event_list(data, PRE_ISSUE_GUARD_EVENT, create=True)
    if _install_or_replace_entry(
        entries,
        command=command,
        timeout=timeout,
        status_message=None,
        matcher=PRE_ISSUE_GUARD_MATCHER,
    ):
        return InstallResult(
            path=settings_path, installed=False, already_present=True,
        )
    _atomic_write(settings_path, data)
    return InstallResult(
        path=settings_path, installed=True, already_present=False,
    )


def uninstall_pre_issue_guard_hook(
    settings_path: Path, *,
    command: str | None = None,
    command_basename: str | None = None,
) -> UninstallResult:
    """Strip PreToolUse Bash-matcher entries for the pre-issue guard.

    Pass exactly one of *command* (exact) or *command_basename* (basename
    match).  Only entries whose ``matcher`` field is ``"Bash"`` and whose
    command matches are removed; other PreToolUse entries are left alone.
    """
    if command is None and command_basename is None:
        raise ValueError("provide command or command_basename")
    if command is not None and command_basename is not None:
        raise ValueError("command and command_basename are mutually exclusive")
    if not settings_path.exists():
        return UninstallResult(path=settings_path, removed=0)
    data = _load_settings(settings_path)
    entries = _get_event_list(data, PRE_ISSUE_GUARD_EVENT, create=False)
    if entries is None:
        return UninstallResult(path=settings_path, removed=0)
    before = len(entries)
    if command is not None:
        kept = [
            e for e in entries
            if not (
                e.get("matcher") == PRE_ISSUE_GUARD_MATCHER
                and _entry_matches(e, command)
            )
        ]
    else:
        assert command_basename is not None
        kept = [
            e for e in entries
            if not (
                e.get("matcher") == PRE_ISSUE_GUARD_MATCHER
                and _entry_matches_basename(e, command_basename)
            )
        ]
    removed = before - len(kept)
    if removed == 0:
        return UninstallResult(path=settings_path, removed=0)
    entries[:] = kept
    if not kept:
        _prune_empty_event_key(data, PRE_ISSUE_GUARD_EVENT)
    _atomic_write(settings_path, data)
    return UninstallResult(path=settings_path, removed=removed)


# --- Statusline auto-wiring ---------------------------------------------


@dataclass(frozen=True)
class StatuslineInstallResult:
    """Outcome of `install_statusline`.

    `mode` describes what we did:
      'installed'   - settings had no statusLine; we wrote a fresh one.
      'composed'    - settings had a simple existing statusLine; we
                      appended our snippet to its command.
      'already'     - settings already had our statusline (idempotent).
      'skipped'     - existing statusLine was complex (shell
                      metacharacters); we left it alone. The caller
                      should print the documented manual-compose hint.
    """
    path: Path
    mode: Literal["installed", "composed", "already", "skipped"]
    existing_command: str | None = None


@dataclass(frozen=True)
class StatuslineUninstallResult:
    """Outcome of `uninstall_statusline`.

    `mode` describes what we did:
      'removed'   - statusLine was just `aelf statusline`; field deleted.
      'unwrapped' - statusLine was a composed `<orig> ; aelf statusline ...`;
                    we restored the original command.
      'absent'    - no statusLine matched ours; no-op.
    """
    path: Path
    mode: Literal["removed", "unwrapped", "absent"]


def _looks_complex(command: str) -> bool:
    """True iff `command` contains shell tokens we refuse to wrap."""
    return any(tok in command for tok in _COMPLEX_SHELL_TOKENS)


def _has_our_statusline(
    command: str, statusline_command: str = STATUSLINE_COMMAND
) -> bool:
    """True iff `command` already invokes our statusline snippet."""
    return STATUSLINE_COMMAND in command or statusline_command in command


def _statusline_suffix(
    statusline_command: str, statusline_suffix: str | None
) -> str:
    if statusline_suffix is not None:
        return statusline_suffix
    if statusline_command == STATUSLINE_COMMAND:
        return STATUSLINE_SUFFIX
    return f" ; {statusline_command} 2>/dev/null"


def install_statusline(
    settings_path: Path,
    *,
    statusline_command: str = STATUSLINE_COMMAND,
    statusline_suffix: str | None = None,
    extra_fields: Mapping[str, object] | None = None,
) -> StatuslineInstallResult:
    """Add or compose `aelf statusline` into a host's statusLine setting.

    Deterministic rules:
      * No `statusLine` set -> write fresh `{type, command, ...extra_fields}`.
      * Already our statusline -> idempotent no-op.
      * Existing simple command -> append `statusline_suffix`.
      * Existing complex command -> skip with a 'skipped' result.
    """
    data = _load_settings(settings_path)
    existing = data.get(_STATUSLINE_KEY)
    if existing is None:
        entry: dict[str, object] = (
            dict(extra_fields) if extra_fields is not None else {}
        )
        entry[_TYPE_KEY] = _HOOK_TYPE_COMMAND
        entry[_COMMAND_KEY] = statusline_command
        data[_STATUSLINE_KEY] = entry
        _atomic_write(settings_path, data)
        return StatuslineInstallResult(
            path=settings_path, mode="installed", existing_command=None
        )
    if not isinstance(existing, dict):
        # Malformed -- leave alone, signal as skipped so caller can warn.
        return StatuslineInstallResult(
            path=settings_path, mode="skipped",
            existing_command=str(existing),
        )
    existing_dict = cast(dict[str, object], existing)
    cmd_obj = existing_dict.get(_COMMAND_KEY)
    if not isinstance(cmd_obj, str):
        return StatuslineInstallResult(
            path=settings_path, mode="skipped", existing_command=None
        )
    if _has_our_statusline(cmd_obj, statusline_command):
        return StatuslineInstallResult(
            path=settings_path, mode="already", existing_command=cmd_obj
        )
    if _looks_complex(cmd_obj):
        return StatuslineInstallResult(
            path=settings_path, mode="skipped", existing_command=cmd_obj
        )
    suffix = _statusline_suffix(statusline_command, statusline_suffix)
    existing_dict[_COMMAND_KEY] = cmd_obj + suffix
    _atomic_write(settings_path, data)
    return StatuslineInstallResult(
        path=settings_path, mode="composed", existing_command=cmd_obj
    )


def uninstall_statusline(
    settings_path: Path,
    *,
    statusline_command: str = STATUSLINE_COMMAND,
    statusline_suffix: str | None = None,
) -> StatuslineUninstallResult:
    """Reverse `install_statusline` surgically.

    Recognises both the standalone form (drop the field) and the
    composed form (strip our suffix, restore the original command).
    Leaves anything else alone.
    """
    if not settings_path.exists():
        return StatuslineUninstallResult(path=settings_path, mode="absent")
    data = _load_settings(settings_path)
    existing = data.get(_STATUSLINE_KEY)
    if not isinstance(existing, dict):
        return StatuslineUninstallResult(path=settings_path, mode="absent")
    existing_dict = cast(dict[str, object], existing)
    cmd_obj = existing_dict.get(_COMMAND_KEY)
    if not isinstance(cmd_obj, str):
        return StatuslineUninstallResult(path=settings_path, mode="absent")
    if cmd_obj == statusline_command:
        del data[_STATUSLINE_KEY]
        _atomic_write(settings_path, data)
        return StatuslineUninstallResult(path=settings_path, mode="removed")
    suffix = _statusline_suffix(statusline_command, statusline_suffix)
    if cmd_obj.endswith(suffix):
        existing_dict[_COMMAND_KEY] = cmd_obj[: -len(suffix)]
        _atomic_write(settings_path, data)
        return StatuslineUninstallResult(path=settings_path, mode="unwrapped")
    return StatuslineUninstallResult(path=settings_path, mode="absent")


# --- Slash-commands installer -------------------------------------------


def _bundled_slash_files() -> dict[str, str]:
    """Return a mapping of filename -> text for every bundled slash command.

    Uses importlib.resources so the files are readable whether the package
    is installed as a wheel (zip), an editable install, or a plain source
    tree.  The source of truth is the filesystem under
    `src/aelfrice/slash_commands/`; hatchling ships those files verbatim
    in the wheel.
    """
    pkg = importlib.resources.files(_SLASH_COMMANDS_PACKAGE).joinpath(
        _SLASH_COMMANDS_SUBDIR
    )
    result: dict[str, str] = {}
    for entry in pkg.iterdir():
        name = entry.name
        if not name.endswith(".md"):
            continue
        text = entry.read_text(encoding="utf-8")
        result[name] = text
    return result


def bundled_slash_files() -> dict[str, str]:
    """Public view of the bundled slash commands (filename -> text).

    The Codex-skills installer (`host_codex`) transforms this same bundle
    so the two hosts share one source of truth; exposed as a stable public
    accessor so cross-module use doesn't reach into the private helper.
    """
    return _bundled_slash_files()


@dataclass(frozen=True)
class SlashCommandsResult:
    """Outcome of `install_slash_commands` or `uninstall_slash_commands`.

    `dest_dir` is the directory that was inspected/written.
    `written` lists files that were created or overwritten.
    `already` lists files that were already present and identical (no-op).
    `pruned` lists files that were removed because they are not in the
    canonical bundle (orphan cleanup).
    """
    dest_dir: Path
    written: tuple[str, ...]
    already: tuple[str, ...]
    pruned: tuple[str, ...]


def install_slash_commands(
    dest_dir: Path | None = None,
) -> SlashCommandsResult:
    """Write all bundled /aelf:* slash-command files into `dest_dir`.

    Default `dest_dir` is `~/.claude/commands/aelf/`.

    Idempotency: if a file on disk already matches the bundled content
    byte-for-byte, it is left alone and reported under `already`.  Any
    `.md` file in `dest_dir` that is NOT in the canonical bundle is
    removed (orphan pruning — handles renames such as `stats.md` ->
    `status.md`).

    Atomicity: each file is written to a sibling `.tmp` file and then
    `os.replace`d into place, matching the settings-json write pattern.
    """
    target = dest_dir if dest_dir is not None else _slash_commands_dir_default()
    bundle = _bundled_slash_files()

    written: list[str] = []
    already: list[str] = []
    pruned: list[str] = []

    target.mkdir(parents=True, exist_ok=True)

    # Write (or skip) bundled files.
    for name, text in sorted(bundle.items()):
        dest_file = target / name
        if dest_file.exists():
            existing = dest_file.read_text(encoding="utf-8")
            if existing == text:
                already.append(name)
                continue
        # Atomic write: temp + replace.
        encoded = text.encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(
            prefix=name + ".", suffix=".tmp", dir=str(target)
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(encoded)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, dest_file)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise
        written.append(name)

    # Prune orphans: .md files present in dest_dir but not in the bundle.
    for md in sorted(target.glob("*.md")):
        if md.name not in bundle:
            try:
                md.unlink()
            except OSError:
                pass
            else:
                pruned.append(md.name)

    return SlashCommandsResult(
        dest_dir=target,
        written=tuple(written),
        already=tuple(already),
        pruned=tuple(pruned),
    )


def uninstall_slash_commands(
    dest_dir: Path | None = None,
) -> SlashCommandsResult:
    """Remove all bundled /aelf:* slash-command files from `dest_dir`.

    Only removes files whose names match the canonical bundle; user files
    with other names are left alone.  Returns `pruned` listing every file
    that was deleted.  `written` and `already` are always empty.
    """
    target = dest_dir if dest_dir is not None else _slash_commands_dir_default()
    bundle = _bundled_slash_files()

    pruned: list[str] = []

    if target.is_dir():
        for name in sorted(bundle):
            f = target / name
            if f.exists():
                try:
                    f.unlink()
                except OSError:
                    pass
                else:
                    pruned.append(name)

    return SlashCommandsResult(
        dest_dir=target,
        written=(),
        already=(),
        pruned=tuple(pruned),
    )


_ONBOARD_EMIT_WITHOUT_YES_RE: Final[re.Pattern[str]] = re.compile(
    r"aelf\s+onboard\b[^\n]*--emit-candidates(?![^\n]*--yes)"
)


def is_stale_onboard_slash_text(text: str) -> bool:
    """Return True when an onboard slash/skill text uses pre-#2064 flags.

    Detects the removed `--llm-classify` option and `--emit-candidates`
    invocations without `--yes` (which now print only an estimate).
    """
    return "--llm-classify" in text or bool(
        _ONBOARD_EMIT_WITHOUT_YES_RE.search(text)
    )


def scan_stale_slash_commands(slash_dir: Path | None = None) -> list[str]:
    """Return installed Claude slash-command stems whose content differs
    from the current bundled file (#2065).
    """
    target = slash_dir if slash_dir is not None else _slash_commands_dir_default()
    if target.is_symlink() or not target.is_dir():
        return []
    bundle = _bundled_slash_files()
    stale: list[str] = []
    for name, expected in sorted(bundle.items()):
        dest = target / name
        if dest.is_symlink() or not dest.is_file():
            continue
        try:
            actual = dest.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            stale.append(dest.stem)
            continue
        if actual != expected:
            stale.append(dest.stem)
    return stale


def stale_onboard_slash_files(
    *, host: str | None = None,
) -> list[tuple[str, Path, str]]:
    """Return ``(host, path, fix_command)`` for installed pre-#2064
    `/aelf:onboard` slash or skill files.

    Read-only and fail-soft: missing, unreadable, or symlinked paths are
    ignored. When ``host`` is given (``claude``, ``antigravity``, or
    ``codex``), checks only that host.
    """
    findings: list[tuple[str, Path, str]] = []

    def _check_file(host_name: str, path: Path, fix_cmd: str) -> None:
        try:
            if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
                return
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return
        if is_stale_onboard_slash_text(text):
            findings.append((host_name, path, fix_cmd))

    if host in (None, "claude"):
        _check_file(
            "claude",
            _slash_commands_dir_default() / "onboard.md",
            "aelf setup",
        )

    host_specs: tuple[tuple[str, str, str, str, str], ...] = (
        (
            "antigravity",
            "aelfrice.host_antigravity",
            "resolve_antigravity_skills_dir",
            "AntigravityHomeError",
            "aelf setup --host antigravity",
        ),
        (
            "codex",
            "aelfrice.host_codex",
            "resolve_agents_skills_dir",
            "CodexHomeError",
            "aelf setup --host codex",
        ),
    )
    for host_name, mod_name, resolver_name, error_name, fix_cmd in host_specs:
        if host not in (None, host_name):
            continue
        # Dynamic import avoids a setup <-> host_* static import cycle while
        # keeping host path resolution single-sourced in the host modules.
        host_mod = importlib.import_module(mod_name)
        resolver = cast(Callable[[], Path], getattr(host_mod, resolver_name))
        home_error = cast(type[Exception], getattr(host_mod, error_name))
        try:
            skills_dir = resolver()
        except (home_error, OSError, ValueError):
            # Unconfigured or inaccessible host home is reported by doctor.
            continue
        _check_file(host_name, skills_dir / "aelf-onboard" / "SKILL.md", fix_cmd)

    return findings


# --- internal helpers ---------------------------------------------------


def _read_settings_file(path: Path) -> dict[str, object]:
    """Parse `path` as a settings document, or `{}` when absent/empty."""
    if not path.exists():
        return {}
    raw = path.read_text(encoding="utf-8")
    if not raw.strip():
        return {}
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError(
            f"settings file must contain a JSON object at top level: {path}"
        )
    return cast(dict[str, object], parsed)


class SetupInputError(Exception):
    """A file `aelf setup` reads can't be used, so setup changes nothing
    (#1812).

    Setup reads every such file before its first write, so a refusal
    leaves no part of an install behind. `cause` names the file and what
    is wrong with it, and `remedy` says what to do.
    """

    def __init__(
        self, cause: str, remedy: str = "Fix or move it, and run setup again",
    ) -> None:
        super().__init__(f"{cause}; nothing was written. {remedy}")
        self.cause = cause
        self.remedy = remedy


#: The bytes of a UTF-8 byte order mark (BOM) at the start of a file.
_UTF8_BOM: Final[bytes] = b"\xef\xbb\xbf"


def unreadable_cause(path: Path, exc: OSError) -> str:
    """Why `path` can't be read, for a `SetupInputError` (#1812)."""
    if isinstance(exc, NotADirectoryError):
        # A plain loop up the folders above `path` avoids flagging the
        # #1304 private config walk census check.
        parent = path.parent
        while parent != parent.parent:
            if os.path.lexists(parent) and not os.path.isdir(parent):
                return f"{path} can't be read, because {parent} isn't a folder"
            parent = parent.parent
    return f"{path} can't be read ({exc.strerror or exc})"


def read_setup_input(path: Path) -> bytes | None:
    """The bytes of a file `aelf setup` reads, or None when it doesn't
    exist (#1812).

    Raises `SetupInputError` naming `path` when it exists and can't be
    read: a folder, something other than a regular file, such as a FIFO
    that would block the read, a file or a folder above it that you have no
    permission for, or a path under a file.
    """
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise SetupInputError(unreadable_cause(path, exc)) from exc
    if stat.S_ISDIR(st.st_mode):
        raise SetupInputError(f"{path} is a folder, not a file")
    if not stat.S_ISREG(st.st_mode):
        raise SetupInputError(f"{path} isn't a regular file")
    try:
        return path.read_bytes()
    except OSError as exc:
        raise SetupInputError(unreadable_cause(path, exc)) from exc


def decode_setup_input(path: Path, raw: bytes) -> str:
    """`raw`, the bytes of `path`, as UTF-8 text, or `SetupInputError`
    naming the first byte that isn't UTF-8, as setup names one in a
    hooks.json (#1812)."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SetupInputError(
            f"{path} isn't UTF-8 text: byte {exc.start} is "
            f"{raw[exc.start]:#04x}"
        ) from exc


class SetupJSONSyntaxError(SetupInputError):
    """The `SetupInputError` for a file that isn't JSON at all (#1812).

    A caller that reads such a file as empty, as the opt-out ledger's
    readers do, catches this one and lets the others through.
    """


#: The deepest nesting of arrays and objects, with the top-level value at
#: level 1, that setup reads in a file it may write back (#1812). Python
#: 3.12 writes `json.dumps(indent=2)` with one Python frame per level, so
#: at the default recursion limit of 1000 it raises `RecursionError` past
#: about 980 levels near the bottom of the stack, and past fewer as the
#: stack grows; 3.13 writes, and `json.loads` reads on both, about 9990.
#: A fixed bound far below these refuses the same files on both versions.
SETUP_JSON_MAX_DEPTH: Final[int] = 256

#: An array or object bracket, or a JSON string, which `load_setup_json`
#: skips. A string runs to its closing quote or to the end of the text.
_JSON_NESTING_TOKEN: Final[re.Pattern[str]] = re.compile(
    r'"(?:[^"\\]|\\.)*"?|[\[\]{}]', re.DOTALL,
)


class JSONTooDeepError(ValueError):
    """Text that nests arrays or objects more than `SETUP_JSON_MAX_DEPTH`
    levels deep, which `load_setup_json` refuses before `json.loads`
    reads it (#1812)."""


def load_setup_json(text: str) -> object:
    """`json.loads(text)`, or `JSONTooDeepError` when `text` nests arrays
    or objects more than `SETUP_JSON_MAX_DEPTH` levels deep (#1812).

    It counts the brackets outside strings before it parses, with a loop,
    so the refusal doesn't depend on the Python version or the stack, and
    text that isn't JSON past that depth is refused too.
    """
    depth = 0
    for match in _JSON_NESTING_TOKEN.finditer(text):
        token = match.group()
        if token in ("[", "{"):
            depth += 1
            if depth > SETUP_JSON_MAX_DEPTH:
                raise JSONTooDeepError(
                    f"more than {SETUP_JSON_MAX_DEPTH} levels deep",
                )
        elif token in ("]", "}"):
            depth -= 1
    return json.loads(text)


def json_unreadable_cause(
    exc: RecursionError | ValueError, *, actor: str = "setup",
) -> str:
    """Why `actor` doesn't read a document that may be JSON, from the error
    `load_setup_json` raised for it other than `JSONDecodeError` (#1812).

    That is `JSONTooDeepError` for arrays or objects nested more than
    `SETUP_JSON_MAX_DEPTH` levels deep, `RecursionError`, which the depth
    check keeps `json.loads` from raising, and `ValueError` for an integer
    longer than `sys.get_int_max_str_digits()` digits.
    """
    if isinstance(exc, (JSONTooDeepError, RecursionError)):
        return (
            f"nests arrays or objects more than {SETUP_JSON_MAX_DEPTH} "
            f"levels deep, which {actor} can't read"
        )
    return (
        f"holds an integer of more than {sys.get_int_max_str_digits()} "
        f"digits, which {actor} can't read"
    )


#: A UTF-16 surrogate code point. Python's `json` reads a `\ud800` escape
#: that no low surrogate follows, or a lone `\udc00`, as one of these, and
#: no UTF-8 text can hold it.
_SURROGATE: Final[re.Pattern[str]] = re.compile("[\ud800-\udfff]")

#: A key `_json_place` writes after a dot, unquoted.
_PLAIN_KEY: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9_-]+")


def _json_place(parts: tuple[str | int, ...]) -> str:
    """`parts`, the keys and indexes from the top of a JSON document, as a
    path such as `hooks.Stop[0]`, each odd key as an ASCII JSON string."""
    out = ""
    for part in parts:
        if isinstance(part, int):
            out += f"[{part}]"
        elif _PLAIN_KEY.fullmatch(part):
            out += f".{part}" if out else part
        else:
            out += f"[{json.dumps(part)}]"
    return out


def _lone_surrogate_place(doc: object) -> str | None:
    """Where the first key or string of `doc`, in document order, holds a
    lone UTF-16 surrogate, or None. A loop with a stack, not recursion,
    so a document `json.loads` could read can't stop it."""
    stack: list[tuple[tuple[str | int, ...], object]] = [((), doc)]
    while stack:
        parts, value = stack.pop()
        if isinstance(value, str):
            if _SURROGATE.search(value):
                return f"the string at `{_json_place(parts)}`" if parts else (
                    "the string at the top level"
                )
        elif isinstance(value, dict):
            items = list(cast(dict[str, object], value).items())
            for key, _child in items:
                if _SURROGATE.search(key):
                    return f"a key in `{_json_place(parts)}`" if parts else (
                        "a key at the top level"
                    )
            stack.extend(((*parts, key), child) for key, child in reversed(items))
        elif isinstance(value, list):
            children = cast(list[object], value)
            stack.extend(
                ((*parts, index), children[index])
                for index in reversed(range(len(children)))
            )
    return None


def lone_surrogate_cause(doc: object, *, actor: str = "setup") -> str | None:
    """Why `doc` cannot be written back as UTF-8 text if it holds a lone
    UTF-16 surrogate, or None (#1957)."""
    place = _lone_surrogate_place(doc)
    if place is None:
        return None
    return (
        f"holds a lone UTF-16 surrogate escape in {place}, which "
        f"{actor} can't write back as UTF-8 text"
    )


def parse_setup_json(path: Path, text: str) -> object:
    """`text`, the contents of `path`, read as JSON, or `SetupInputError`
    naming `path` and the cause (#1812).

    It refuses text that isn't JSON (`SetupJSONSyntaxError`), JSON that
    setup doesn't read (see `json_unreadable_cause`), and a key or string
    that holds a lone UTF-16 surrogate escape, such as `"\\ud800"`, which
    setup's writers can't write back as UTF-8 text.
    """
    try:
        parsed: object = load_setup_json(text)
    except json.JSONDecodeError as exc:
        raise SetupJSONSyntaxError(f"{path} isn't valid JSON ({exc})") from exc
    except (RecursionError, ValueError) as exc:
        raise SetupInputError(f"{path} {json_unreadable_cause(exc)}") from exc
    surrogate = lone_surrogate_cause(parsed)
    if surrogate is not None:
        raise SetupInputError(f"{path} {surrogate}") from None
    return parsed


def json_type_name(value: object) -> str:
    """Name `value`'s type as JSON names it, for a message about JSON.

    `type(None).__name__` is `NoneType`, which is a Python detail leaking
    into a refusal the user is meant to act on by editing a `.json` file.
    """
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def check_can_create(folder: Path) -> None:
    """Raise `SetupInputError` unless `mkdir -p` can create `folder`,
    which doesn't exist: the nearest folder above it that does must be a
    folder you can write in (#1812)."""
    probe = folder
    while not os.path.lexists(probe) and probe.parent != probe:
        probe = probe.parent
    if not os.path.isdir(probe):
        raise SetupInputError(
            f"{probe} isn't a folder, so setup can't create {folder}",
        )
    if not os.access(probe, os.W_OK | os.X_OK):
        raise SetupInputError(
            f"{probe} can't be written to (Permission denied), so setup "
            f"can't create {folder}",
            "Fix its permissions, and run setup again",
        )


def _dangling_link_cause(link: Path) -> str:
    """Describe why symlink `link` cannot reach an existing target (#1957)."""
    cur = link
    seen: set[str] = set()
    first_raw: str | None = None
    for hop in range(40):
        key = os.path.abspath(os.fspath(cur))
        if key in seen:
            return f"{link} is a symbolic link loop (Too many levels of symbolic links)"
        seen.add(key)
        try:
            raw_target = os.readlink(cur)
        except OSError as exc:
            if hop == 0:
                return f"{link} is a symbolic link that can't be read ({exc.strerror or exc})"
            return f"{link} can't be followed to {cur} ({exc.strerror or exc})"
        if first_raw is None:
            first_raw = raw_target
        nxt = Path(raw_target) if os.path.isabs(raw_target) else cur.parent / raw_target
        try:
            nxt_is_link = os.path.islink(nxt)
        except OSError as exc:
            return f"{link} can't be followed to {nxt} ({exc.strerror or exc})"
        if not nxt_is_link:
            if hop == 0:
                return f"{link} is a symbolic link to {first_raw}, which doesn't exist"
            return (
                f"{link} is a symbolic link chain ending at {nxt}, "
                "which doesn't exist"
            )
        cur = nxt
    return f"{link} is a symbolic link loop (Too many levels of symbolic links)"


def check_can_write_in(folder: Path) -> None:
    """Raise `SetupInputError` unless setup can write a file in `folder`,
    creating the folder when it doesn't exist (#1812).

    It refuses a folder that `mkdir -p` can't create, a path that isn't a
    folder, such as a file or a symbolic link to a path that doesn't
    exist, on which `mkdir -p` stops, and a folder you can't write in.
    """
    if not os.path.lexists(folder):
        check_can_create(folder)
        return
    if not os.path.isdir(folder):
        if os.path.islink(folder) and not os.path.exists(folder):
            raise SetupInputError(_dangling_link_cause(folder))
        raise SetupInputError(f"{folder} isn't a folder")
    if not os.access(folder, os.W_OK | os.X_OK):
        raise SetupInputError(
            f"{folder} can't be written to (Permission denied)",
            "Fix its permissions, and run setup again",
        )


def check_slash_commands_dest(dest_dir: Path | None = None) -> None:
    """Raise `SetupInputError` where `install_slash_commands(dest_dir)`
    would stop partway (#1812).

    Setup runs this before its first write, so a refusal leaves no part of
    an install behind. It refuses a commands folder that `mkdir -p` can't
    create or that isn't a folder, one you can't search, a bundled
    command's `.md` that is a folder, isn't a regular file, can't be read
    or isn't UTF-8 text, and a folder setup would write a command in but
    can't. It compares each `.md` with the bundled text as
    `install_slash_commands` does, newlines read as `read_text` reads them,
    so it asks for no write access the install wouldn't use.
    """
    target = dest_dir if dest_dir is not None else _slash_commands_dir_default()
    if not os.path.lexists(target) or not os.path.isdir(target):
        check_can_write_in(target)
        return
    if not os.access(target, os.X_OK):
        raise SetupInputError(
            f"{target} can't be read (Permission denied)",
            "Fix its permissions, and run setup again",
        )
    writes = False
    for name, text in sorted(_bundled_slash_files().items()):
        dest_file = target / name
        raw = read_setup_input(dest_file)
        if raw is None:
            writes = True
            continue
        existing = decode_setup_input(dest_file, raw)
        if existing.replace("\r\n", "\n").replace("\r", "\n") != text:
            writes = True
    if writes:
        check_can_write_in(target)


#: The events whose entries `aelf setup` reads or writes in the Claude
#: settings (#1812).
_SETUP_EVENTS: Final[tuple[str, ...]] = tuple(dict.fromkeys((
    _EVENT_KEY,
    _PRE_COMPACT_EVENT_KEY,
    *TRANSCRIPT_INGEST_EVENTS,
    SESSION_START_EVENT_KEY,
    STOP_EVENT_KEY,
    COMMIT_INGEST_EVENT,
    CLAUDE_MEMORY_MIRROR_EVENT,
    SEARCH_TOOL_EVENT,
    LOCK_GUARD_EDIT_EVENT,
    AGENT_CONTEXT_EVENT,
    PRE_ISSUE_GUARD_EVENT,
)))


def _settings_shape_refusal(path: Path, data: dict[str, object]) -> str | None:
    """Why setup can't edit the settings document `data` read from `path`,
    or None (#1812).

    Setup edits only the documented `{"hooks": {"<Event>": [{...}]}}`
    shape: a `hooks` value that is an object, and for each event it
    edits, a list of objects. A missing or `null` value is one setup fills
    in. As with `json.loads`, the last of two `hooks` keys is the one read.

    The `hooks` list inside an entry, which `aelf setup --host codex` reads
    under every event to find an aelfrice handler, must be a list or
    `null` under every event, as both halves of setup read the file by one
    rule.
    """
    hooks = data.get(_HOOKS_KEY)
    if hooks is None:
        return None
    if not isinstance(hooks, dict):
        return f"{path} has a non-object `hooks` value ({json_type_name(hooks)})"
    events = cast(dict[str, object], hooks)
    for event in _SETUP_EVENTS:
        entries = events.get(event)
        if entries is None:
            continue
        if not isinstance(entries, list):
            return (
                f"{path} has a non-list value for the `{event}` event "
                f"({json_type_name(entries)})"
            )
        for index, entry in enumerate(cast(list[object], entries)):
            if not isinstance(entry, dict):
                return (
                    f"{path} has a non-object entry at `hooks.{event}[{index}]` "
                    f"({json_type_name(entry)})"
                )
    for event, entries in events.items():
        if not isinstance(entries, list):
            continue
        for index, entry in enumerate(cast(list[object], entries)):
            if not isinstance(entry, dict):
                continue
            inner = cast(dict[str, object], entry).get(_HOOKS_KEY)
            if inner is not None and not isinstance(inner, list):
                return (
                    f"{path} has a non-list `hooks` value in "
                    f"`hooks.{event}[{index}]` ({json_type_name(inner)})"
                )
    return None


def _dangling_folder_link(path: Path) -> Path | None:
    """The folder above `path` that is a symbolic link to a path that
    doesn't exist, or None (#1812).

    `path` itself isn't checked: a settings file that is such a link reads
    as missing, as Claude reads it, and the settings commit replaces the
    link with a file. A folder above it that is one leaves `mkdir -p`
    unable to create the folder the file goes in.
    """
    folder = path.parent
    while folder != folder.parent:
        if os.path.islink(folder) and not os.path.exists(folder):
            return folder
        folder = folder.parent
    return None


def check_settings_for_setup(path: Path) -> dict[str, object] | None:
    """Raise `SetupInputError` unless `aelf setup` can edit the settings
    file at `path`, and return its document, or None for a missing or empty
    file (#1812).

    A missing or empty file is fine. Setup refuses a file it can't read,
    one that isn't UTF-8 text, one that isn't JSON, one whose top level
    isn't an object, and one whose shape it can't edit (see
    `_settings_shape_refusal`). It also refuses a file that starts with a
    UTF-8 byte order mark (BOM), and names the BOM, instead of removing it:
    the rewrite would drop it without telling you. A missing file under a
    folder that is a symbolic link to a path that doesn't exist, such as a
    `~/.claude` link to a dotfiles folder that is gone, is refused and the
    link named, as `check_can_write_in` names it, instead of read as no
    file.
    """
    raw = read_setup_input(path)
    if raw is None:
        link = _dangling_folder_link(path)
        if link is not None:
            raise SetupInputError(_dangling_link_cause(link))
        return None
    if raw.startswith(_UTF8_BOM):
        raise SetupInputError(
            f"{path} starts with a UTF-8 byte order mark (BOM)",
            "Save it as UTF-8 without a BOM, and run setup again",
        )
    text = decode_setup_input(path, raw)
    if not text.strip():
        return None
    parsed = parse_setup_json(path, text)
    if not isinstance(parsed, dict):
        raise SetupInputError(
            f"{path} doesn't hold a JSON object at the top level",
        )
    data = cast(dict[str, object], parsed)
    refusal = _settings_shape_refusal(path, data)
    if refusal is not None:
        raise SetupInputError(refusal)
    return data


def _settings_fingerprint(path: Path) -> str:
    """Content hash of `path`, or `""` when it does not exist.

    #1161. Compared at commit against the value captured at load, so a
    write by a process that does not take our lock — notably the host
    harness, which owns this file too and cannot be made to cooperate —
    is detected instead of silently overwritten. Hashing the bytes
    rather than trusting mtime/size avoids both coarse filesystem
    timestamp granularity and the same-size-different-content case.
    """
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except FileNotFoundError:
        return ""


@dataclass
class _SettingsTransaction:
    """In-flight buffered mutation of one settings file. See
    `settings_transaction`."""

    path: Path
    fingerprint: str
    data: dict[str, object] | None = None
    dirty: bool = False


# #1161. The active transaction, or None. Ambient rather than threaded
# through every installer's signature: `_load_settings`/`_atomic_write`
# have 22 and 24 call sites respectively across thirteen public
# `install_*` functions, and adding a parameter to each would make the
# diff for a concurrency fix mostly mechanical churn. The slot is set and
# cleared in a `finally` and refuses to nest, so the reachable states
# stay enumerable. Outside a transaction both helpers behave exactly as
# they did pre-#1161, which is what keeps direct API callers and the
# existing tests unaffected.
#
# Thread-local, not a plain module global: a process can run two of these
# concurrently (a threaded host), and with a shared slot
# one thread would see another's transaction — buffering its writes into
# the wrong document, or tripping the nesting guard for no reason. Each
# thread opens its own lock fd, and `flock` is per open file description,
# so two threads in one process still serialise against each other.
_TXN_STATE = threading.local()


def _active_transaction() -> _SettingsTransaction | None:
    return cast(
        "_SettingsTransaction | None", getattr(_TXN_STATE, "txn", None)
    )


class SettingsChangedDuringTransaction(RuntimeError):
    """Raised at commit when the settings file changed under an open
    transaction.

    #1161. Means another writer — the host harness, or any process that
    does not take aelfrice's settings lock — replaced the file after we
    loaded it. Committing would discard that writer's change, so the
    transaction aborts instead. Every mutation aelfrice performs on this
    file is convergent, so re-running the command is safe and is the
    documented remedy.
    """


@contextmanager
def settings_transaction(
    path: Path, *, timeout: float | None = _SETTINGS_LOCK_TIMEOUT
) -> Iterator[None]:
    """Serialise and batch every settings mutation inside the block.

    #1161. `aelf setup` performed roughly ten independent
    read-modify-write cycles on `settings.json` while holding no lock of
    any kind, racing `aelf doctor --fix`, the auto-install merge, and any
    concurrent session. `_atomic_write` is atomic per write but is not a
    compare-and-swap, so a concurrent writer's whole-file state was
    silently discarded — reproducible with two threads that load the
    same document and write in sequence.

    Inside the block:

    * an exclusive advisory lock is held on a sibling `<name>.lock`, so
      aelfrice's own writers serialise against each other. The lock is
      never taken on the settings file itself, because `_atomic_write`
      replaces that inode.
    * the document is read once and cached; `_load_settings` returns the
      same object to every caller, so mutations accumulate in memory.
    * `_atomic_write` buffers instead of touching the disk. One write
      happens at commit, and only if something actually changed — so the
      "already present, skip the write" path still writes nothing.

    Deliberately *not* done: the filed fix asked to collapse the ten
    cycles into one write for its own sake. Collapsing alone would make
    this worse, not better. Each cycle currently re-reads the file, so a
    host write landing *between* two installers survives today (measured:
    a permission grant injected mid-install is still present afterwards);
    a single load-once/write-once pass would widen that window from ten
    microsecond-scale gaps to the whole duration of `aelf setup`. The
    fingerprint check is what makes batching safe: a change under us
    raises `SettingsChangedDuringTransaction` rather than overwriting.

    `timeout` bounds the wait for the lock; `None` waits indefinitely.
    `FileLockTimeout` propagates, so a caller with a latency contract can
    skip its merge rather than stall.
    """
    open_txn = _active_transaction()
    if open_txn is not None:
        raise RuntimeError(
            "settings_transaction does not nest: already open for "
            f"{open_txn.path}"
        )
    with exclusive_file_lock(path, timeout=timeout):
        txn = _SettingsTransaction(
            path=path, fingerprint=_settings_fingerprint(path)
        )
        _TXN_STATE.txn = txn
        try:
            yield
        finally:
            _TXN_STATE.txn = None
        # Commit outside the `finally` so an exception in the block
        # discards the buffered mutations instead of persisting a
        # half-applied document.
        if txn.dirty and txn.data is not None:
            if _settings_fingerprint(path) != txn.fingerprint:
                raise SettingsChangedDuringTransaction(
                    f"{path} was modified by another process while aelfrice "
                    "was writing it; no changes were made. Re-run the command."
                )
            _write_settings_file(path, txn.data)


class _SettingsDryRun:
    """The context manager `settings_dry_run` returns (#1812)."""

    def __init__(self, path: Path) -> None:
        self.txn = _SettingsTransaction(path=path, fingerprint="")

    def __enter__(self) -> _SettingsTransaction:
        open_txn = _active_transaction()
        if open_txn is not None:
            raise RuntimeError(
                "settings_dry_run does not nest: a transaction is already "
                f"open for {open_txn.path}"
            )
        _TXN_STATE.txn = self.txn
        return self.txn

    def __exit__(self, *_exc: object) -> None:
        _TXN_STATE.txn = None


def settings_dry_run(path: Path) -> _SettingsDryRun:
    """A `settings_transaction` for `path` that takes no lock and writes
    nothing (#1812).

    The installers edit the document in memory as they do in a
    transaction, and the transaction this yields is `dirty` after the
    block exactly when a `settings_transaction` would have written the
    file. Setup runs its edits in one to learn whether it would write in
    a settings folder you can't write in.
    """
    return _SettingsDryRun(path)


def read_settings(path: Path) -> dict[str, object]:
    """Transaction-aware settings read, for callers outside this module.

    #1161. `doctor`'s hook prune performs the same read-modify-write on
    the same file and must join an open `settings_transaction` rather
    than write around it — a write that bypasses the transaction changes
    the file under it and trips the fingerprint check at commit.
    """
    return _load_settings(path)


def validate_settings_file(
    path: Path,
    *,
    check_events: tuple[str, ...] = (),
    check_writable: bool = False,
) -> None:
    """Validate `path` before entering a transaction or mutating external state."""
    if path.is_symlink() and not path.exists():
        raise ValueError(f"settings path is a broken symlink: {path}")
    try:
        st = path.stat()
    except FileNotFoundError:
        if check_writable:
            ancestor = _nearest_existing_ancestor(path.parent)
            if ancestor is not None:
                err = _dir_writable_error(path, ancestor, "write settings")
                if err is not None:
                    raise OSError(err)
        return
    except OSError as exc:
        if str(path) in str(exc):
            raise
        raise OSError(f"{path}: {exc}") from exc
    if stat.S_ISDIR(st.st_mode):
        raise IsADirectoryError(f"settings path is a directory, not a file: {path}")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"settings path is not a regular file: {path}")
    if check_writable:
        err = _dir_writable_error(path, path.parent, "write settings")
        if err is not None:
            raise OSError(err)
    try:
        data = _read_settings_file(path)
        json.dumps(data, ensure_ascii=False).encode("utf-8")
        if check_events:
            hooks_obj = data.get(_HOOKS_KEY)
            if hooks_obj is not None:
                if not isinstance(hooks_obj, dict):
                    raise ValueError(
                        f"'{_HOOKS_KEY}' must be a JSON object in {path}"
                    )
                hooks_dict = cast(dict[str, object], hooks_obj)
                for event in check_events:
                    ev_obj = hooks_dict.get(event)
                    if ev_obj is not None and not isinstance(ev_obj, list):
                        raise ValueError(
                            f"'{_HOOKS_KEY}.{event}' must be a list in {path}"
                        )
    except (json.JSONDecodeError, UnicodeError, RecursionError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    except (ValueError, OSError) as exc:
        if str(path) in str(exc):
            raise
        raise ValueError(f"{path}: {exc}") from exc


def write_settings(path: Path, data: dict[str, object]) -> None:
    """Transaction-aware settings write. See `read_settings`."""
    _atomic_write(path, data)


def _load_settings(path: Path) -> dict[str, object]:
    """Read the settings document at `path`.

    Inside a `settings_transaction` for the same path, returns the shared
    cached document so mutations from successive installers accumulate.
    """
    txn = _active_transaction()
    if txn is None or txn.path != path:
        return _read_settings_file(path)
    if txn.data is None:
        txn.data = _read_settings_file(path)
    return txn.data


@overload
def _get_event_list(
    data: dict[str, object], event: str, *, create: Literal[True]
) -> list[dict[str, object]]: ...


@overload
def _get_event_list(
    data: dict[str, object], event: str, *, create: Literal[False]
) -> list[dict[str, object]] | None: ...


def _get_event_list(
    data: dict[str, object], event: str, *, create: bool
) -> list[dict[str, object]] | None:
    """Return `data['hooks'][event]` as a list, optionally creating it.

    Generic over event name so the same machinery can wire
    UserPromptSubmit, Stop, PreCompact, PostCompact, PreToolUse,
    PostToolUse, etc.
    """
    hooks_obj = data.get(_HOOKS_KEY)
    if hooks_obj is None:
        if not create:
            return None
        hooks_obj = {}
        data[_HOOKS_KEY] = hooks_obj
    if not isinstance(hooks_obj, dict):
        raise ValueError(f"'{_HOOKS_KEY}' must be an object")
    hooks_dict = cast(dict[str, object], hooks_obj)
    event_list = hooks_dict.get(event)
    if event_list is None:
        if not create:
            return None
        event_list = []
        hooks_dict[event] = event_list
    if not isinstance(event_list, list):
        raise ValueError(f"'{_HOOKS_KEY}.{event}' must be a list")
    return cast(list[dict[str, object]], event_list)


def _prune_empty_event_key(data: dict[str, object], event: str) -> None:
    """Remove empty ``hooks[event]`` lists and empty ``hooks`` objects (#1915)."""
    hooks_obj = data.get(_HOOKS_KEY)
    if not isinstance(hooks_obj, dict):
        return
    hooks_dict = cast(dict[str, object], hooks_obj)
    if hooks_dict.get(event) == []:
        del hooks_dict[event]
    if not hooks_dict:
        del data[_HOOKS_KEY]




def _build_entry(
    *,
    command: str,
    timeout: int | None,
    status_message: str | None,
    matcher: str | None = None,
) -> dict[str, object]:
    inner: dict[str, object] = {
        _TYPE_KEY: _HOOK_TYPE_COMMAND,
        _COMMAND_KEY: command,
    }
    if timeout is not None:
        inner[_TIMEOUT_KEY] = timeout
    if status_message is not None:
        inner[_STATUS_MESSAGE_KEY] = status_message
    entry: dict[str, object] = {_INNER_HOOKS_KEY: [inner]}
    if matcher is not None:
        # PreToolUse / PostToolUse entries gate the inner hooks on a
        # tool-name matcher. UserPromptSubmit / Stop / PreCompact /
        # PostCompact entries omit the field entirely.
        entry["matcher"] = matcher
    return entry


def _find_entry_index(
    entries: list[dict[str, object]], command: str
) -> int | None:
    for i, entry in enumerate(entries):
        if _entry_matches(entry, command):
            return i
    return None


def _entry_matches(entry: dict[str, object], command: str) -> bool:
    inner = entry.get(_INNER_HOOKS_KEY)
    if not isinstance(inner, list):
        return False
    for hook in cast(list[object], inner):
        if not isinstance(hook, dict):
            continue
        hook_dict = cast(dict[str, object], hook)
        if (
            hook_dict.get(_TYPE_KEY) == _HOOK_TYPE_COMMAND
            and hook_dict.get(_COMMAND_KEY) == command
        ):
            return True
    return False


def _entry_matches_basename(
    entry: dict[str, object], basename: str
) -> bool:
    """True iff any inner command's program resolves to the key `basename`.

    #1412: `basename` is produced by `_command_basename`, so this side must
    use the identical derivation. Leaving one end on
    ``Path(first).name`` while the other normalises is how a comparison
    silently stops matching — the pair is only correct together.

    #1482: together, not identical. The two sides are now deliberately
    asymmetric and must stay that way. This side reads a command someone
    else may have written, so it accepts *any* reading of it; the other
    side names the hook being installed, from a path this project resolved,
    so it commits to the most specific one. Symmetrising them reintroduces
    the bug either way round: two first-token keys make every hook of a
    spaced install compare equal (``/home/first last/bin/aelf-hook`` and
    ``.../aelf-stop-hook`` both key to ``first``, so installing the second
    *replaces* the first and the event ends up one hook short), while two
    most-specific keys stop matching an entry whose recorded path splits
    differently from the one being installed.
    """
    inner = entry.get(_INNER_HOOKS_KEY)
    if not isinstance(inner, list):
        return False
    for hook in cast(list[object], inner):
        if not isinstance(hook, dict):
            continue
        hook_dict = cast(dict[str, object], hook)
        if hook_dict.get(_TYPE_KEY) != _HOOK_TYPE_COMMAND:
            continue
        cmd = hook_dict.get(_COMMAND_KEY)
        if not isinstance(cmd, str):
            continue
        if any(key == basename for key in launcher.command_program_keys(cmd)):
            return True
    return False


def _command_basename(command: str) -> str:
    """The name of the hook `command` installs, '' when there is none.

    The value `_entry_matches_basename` deduplicates against. Returns `""`
    for an empty / whitespace-only command (callers treat that as "no
    basename, append").

    #1412: routes through the shared platform-gated key, so the dedupe rule
    here cannot drift from the ownership rule in `host_codex`. On Windows
    ``...\\Scripts\\aelf-hook.EXE`` and ``aelf-hook`` are the same entry.

    #1482: the *most specific* reading, not the first. Callers pass a path
    this project resolved, so the last candidate is the console script's own
    name; the first would be the fragment before a space in the install path
    (``/home/first last/bin/aelf-hook`` -> ``first``), which every hook in
    that install shares. Deduplicating on a shared fragment does not merely
    fail to match — it matches too much, and each hook installed into an
    event replaces the previous one.
    """
    keys = launcher.command_program_keys(command)
    return keys[-1] if keys else ""


def _install_or_replace_entry(
    entries: list[dict[str, object]],
    *,
    command: str,
    timeout: int | None,
    status_message: str | None,
    matcher: str | None = None,
) -> bool:
    """Install or replace a hook entry, deduping by `(matcher, basename)`.

    Mutates `entries` in place. Dedupe key: any existing entry whose
    `matcher` field matches `matcher` (both None for events without a
    matcher) AND whose first inner-command basename matches the
    basename of `command`'s first whitespace token is the same logical
    hook — even if the absolute path differs.

    Returns True iff `entries` already contained exactly one matching,
    byte-identical entry and was NOT mutated; caller can skip the
    atomic write. Returns False iff `entries` was mutated (new entry
    appended, path-stale entry replaced, or a duplicate collapsed);
    caller must atomic-write.

    Replacement (rather than append) collapses the duplicate-hook
    accumulation #781 documents: a venv recreation (uv tool upgrade,
    pipx → uv migration, tmpdir scratch install) changes the absolute
    path but keeps the basename, so the existing entry is found by
    basename and overwritten instead of an additional stale-path entry
    being appended.

    #1161: the scan covers *every* match, not just the first. The
    previous version returned on the first `(matcher, basename)` hit,
    so a settings.json that already held two entries for one logical
    hook stayed that way permanently — and because the first match was
    byte-identical, the early `return True` reported "already
    installed" and skipped the write, so `aelf setup` could never
    converge. That state is reachable without any concurrent writer
    (a host settings migration, a dotfiles merge, hand-editing) and
    was live on the maintainer's own machine for all ten default-on
    hooks, doubling every hook's per-event cost. Keeping the *first*
    match and dropping the rest preserves the user's relative hook
    ordering within the event, which decides injection order when
    several hooks write context for the same event.
    """
    new_entry = _build_entry(
        command=command,
        timeout=timeout,
        status_message=status_message,
        matcher=matcher,
    )
    target_base = _command_basename(command)
    if not target_base:
        entries.append(new_entry)
        return False
    matched = [
        i
        for i, entry in enumerate(entries)
        if entry.get("matcher") == matcher
        and _entry_matches_basename(entry, target_base)
    ]
    if not matched:
        entries.append(new_entry)
        return False
    # Drop the extras before touching the keeper. Deleting from the
    # tail backwards keeps the lower indices (including `matched[0]`)
    # valid throughout.
    for i in reversed(matched[1:]):
        del entries[i]
    keeper = matched[0]
    if not matched[1:] and entries[keeper] == new_entry:
        return True
    entries[keeper] = new_entry
    return False


def _atomic_write(path: Path, data: dict[str, object]) -> None:
    """Persist `data` to `path`, or buffer it into the open transaction.

    Inside a `settings_transaction` for the same path this records the
    document and marks the transaction dirty; the single write happens at
    commit. Outside one it writes immediately, as it always has.
    """
    txn = _active_transaction()
    if txn is not None and txn.path == path:
        txn.data = data
        txn.dirty = True
        return
    _write_settings_file(path, data)


def _write_settings_file(path: Path, data: dict[str, object]) -> None:
    # #1906: resolve symlinks so atomic replace updates the link target rather
    # than replacing a symlinked settings.json with a regular file.
    target = Path(os.path.realpath(path))
    target.parent.mkdir(parents=True, exist_ok=True)
    existing_mode: int | None = None
    try:
        existing_mode = stat.S_IMODE(target.stat().st_mode)
    except OSError:
        pass
    serialized = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=target.name + ".", suffix=".tmp", dir=str(target.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(serialized)
            f.flush()
            os.fsync(f.fileno())
        if existing_mode is not None:
            os.chmod(tmp_path, existing_mode)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
