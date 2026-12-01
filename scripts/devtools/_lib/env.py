"""The pinned environment: the suite's pins from `tests/conftest.py`, for a child.

`build` takes the caller's environment and returns the child's. Every path it
sets is under `ROOT/NAME/`, in conftest's layout:

  * HOME, the three store variables, the uv tool install targets, the host
    config folders, and the XDG folders, all under `ROOT/NAME/home`;
  * git's global config under that home, no system config, and
    `GIT_CEILING_DIRECTORIES` at the root;
  * the four kill switches conftest sets, with conftest's values.

Every pin under that home goes through `paths.resolve_under`, so a symlink
there that leads out of the root is refused.

It removes git's location and config variables and every other `AELFRICE_*`,
`AELF_*`, and `CLAUDE_CODE_*` variable unless `keep` names it. PATH starts
with `TREE/.venv/bin` when a tree is given, then the pinned `UV_TOOL_BIN_DIR`,
and loses every entry that is the real home's `.local/bin` or the caller's
`UV_TOOL_BIN_DIR` or `XDG_BIN_HOME`. `UV_CACHE_DIR` keeps the cache the caller
uses.
`tests/test_devtools_pinned.py::test_pinned_matches_conftest` fails when
conftest's `_sandbox_real_home` or `_no_background_labeler` sets a name this
module leaves unset, or `GIT_LOCATION_VARS` or `GIT_CONFIG_CLEARED_VARS`
names one it keeps.
"""
from __future__ import annotations

import fcntl
import os
import re
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from . import paths
from .cli import UsageError

#: conftest's `GIT_LOCATION_VARS` and `GIT_CONFIG_CLEARED_VARS`.
GIT_LOCATION_VARS = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_CEILING_DIRECTORIES",
    "GIT_DISCOVERY_ACROSS_FILESYSTEM",
)
GIT_CONFIG_CLEARED_VARS = ("GIT_CONFIG_SYSTEM", "GIT_CONFIG_COUNT", "GIT_CONFIG_PARAMETERS", "GIT_TEMPLATE_DIR")

KILL_SWITCHES = {
    "AELF_NO_UPDATE_CHECK": "1",
    "AELF_NO_SIDECAR_WARM": "1",
    "AELF_NO_GIT_HOOK_INSTALL": "1",
    "AELFRICE_CORE_GATE_BACKGROUND": "0",
}
STRIP_PREFIXES = ("AELFRICE_", "AELF_", "CLAUDE_CODE_")
DEFAULT_NAME = "default"
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


@dataclass(frozen=True)
class Pinned:
    env: dict[str, str]
    pins: dict[str, str]
    root: Path
    home: Path
    cwd: Path


def _git_removed(name: str) -> bool:
    return name in GIT_LOCATION_VARS or name in GIT_CONFIG_CLEARED_VARS or name.startswith("GIT_CONFIG_")


def _uv_cache(caller: Mapping[str, str]) -> str:
    """The cache uv would use for the caller: UV_CACHE_DIR, else the XDG or HOME default."""
    if caller.get("UV_CACHE_DIR"):
        return caller["UV_CACHE_DIR"]
    base = caller.get("XDG_CACHE_HOME") or os.path.join(caller.get("HOME") or str(paths.real_home()), ".cache")
    return os.path.join(base, "uv")


def _same_dir(entry: str, target: Path) -> bool:
    if os.path.realpath(entry) == os.path.realpath(target):
        return True
    try:
        return os.path.samefile(entry, target)
    except OSError:
        return False


def _path(caller: Mapping[str, str], tree: Path | None, tool_bin: str) -> str:
    dropped = [paths.real_home() / ".local" / "bin"]
    dropped += [Path(caller[var]) for var in ("UV_TOOL_BIN_DIR", "XDG_BIN_HOME") if caller.get(var)]
    entries = [
        e for e in caller.get("PATH", os.defpath).split(os.pathsep) if e and not any(_same_dir(e, d) for d in dropped)
    ]
    entries.insert(0, tool_bin)
    if tree is not None:
        venv_bin = tree / ".venv" / "bin"
        if not venv_bin.is_dir():
            raise UsageError("the tree has no .venv/bin")
        entries.insert(0, str(venv_bin))
    return os.pathsep.join(entries)


def _pins(root: Path, home: Path, caller: Mapping[str, str]) -> dict[str, str]:
    return {
        "HOME": str(home),
        "AELFRICE_DB": str(home / "memory.db"),
        "AELFRICE_USER_DB": str(home / "user" / "memory.db"),
        "AELFRICE_TRANSCRIPTS_DIR": str(home / "transcripts"),
        "UV_TOOL_DIR": str(home / ".local" / "share" / "uv" / "tools"),
        "UV_TOOL_BIN_DIR": str(home / ".local" / "bin"),
        "UV_CACHE_DIR": _uv_cache(caller),
        "CODEX_HOME": str(home / ".codex"),
        "CLAUDE_CONFIG_DIR": str(home / ".claude"),
        "XDG_DATA_HOME": str(home / ".local" / "share"),
        "XDG_CONFIG_HOME": str(home / ".config"),
        "XDG_CACHE_HOME": str(home / ".cache"),
        "XDG_STATE_HOME": str(home / ".local" / "state"),
        "XDG_BIN_HOME": str(home / ".local" / "bin"),
        "GIT_CONFIG_GLOBAL": str(home / ".gitconfig"),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CEILING_DIRECTORIES": str(root),
        **KILL_SWITCHES,
    }


def build(
    root: Path,
    name: str,
    caller: Mapping[str, str],
    *,
    tree: Path | None = None,
    cwd: str | None = None,
    keep: Sequence[str] = (),
) -> Pinned:
    """The child's environment and working folder for `ROOT/NAME/`."""
    if not _NAME.fullmatch(name):
        raise UsageError("--name must be one folder name of letters, digits, '.', '_', or '-'")
    home = root / name / "home"
    pins = _pins(root, home, caller)
    for value in pins.values():
        if Path(value).is_relative_to(home):
            paths.resolve_under(root, value)
    for var in keep:
        if var in pins or _git_removed(var):
            raise UsageError(f"--keep can't name {var}: pinned sets or removes it")
    env = {k: v for k, v in caller.items() if not _git_removed(k)}
    for k in [k for k in env if k.startswith(STRIP_PREFIXES) and k not in keep]:
        del env[k]
    env.update(pins)
    env["PATH"] = _path(caller, tree, pins["UV_TOOL_BIN_DIR"])
    work = paths.resolve_under(root, cwd if cwd is not None else os.path.join(name, "work"))
    return Pinned(env=env, pins=pins, root=root, home=home, cwd=work)


def report(pinned: Pinned) -> dict[str, object]:
    """What `pinned` shows: pinned values and PATH, and only the names of passed-through variables."""
    shown = {**pinned.pins, "PATH": pinned.env["PATH"]}
    return {"env": shown, "kept": sorted(set(pinned.env) - set(shown)), "cwd": str(pinned.cwd)}


def make_folders(pinned: Pinned) -> None:
    """Create the home, the store folders, and the working folder.

    Each folder is made one level at a time from the root, and each level
    is checked with `os.lstat`, so a symlink planted after `build` is
    refused instead of followed.
    """
    for folder in (pinned.home / "user", pinned.home / "transcripts", pinned.cwd):
        level = pinned.root
        for part in folder.relative_to(pinned.root).parts:
            level = level / part
            try:
                os.mkdir(level)
            except FileExistsError:
                # An existing level is fine; the lstat check below still
                # refuses one that is a symlink or a file.
                pass
            if not stat.S_ISDIR(os.lstat(level).st_mode):
                raise paths.PathRefused("a folder under the root is a symlink or a file")


def lock(pinned: Pinned) -> int:
    """Hold `ROOT/NAME/pinned.lock` for this run, so two write runs never share a name.

    Returns the open descriptor; the lock lasts until it is closed or the
    process exits. Call it after `make_folders`, which made `ROOT/NAME`.
    """
    try:
        fd = os.open(pinned.home.parent / "pinned.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    except OSError:
        raise paths.PathRefused("the lock file under the root can't be opened") from None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        raise UsageError("another pinned run is using this --name; wait for it or pass another --name") from None
    return fd
