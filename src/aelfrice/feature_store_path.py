"""Store-path lookup for the counter fast path, with no git process.

`aelfrice.feature_counters` imports this module, and nothing else does.
It gives the path `db_paths.resolve_store(start).path` gives, by the same
rules in the same order, without importing `aelfrice.db_paths` (which
loads the store module) and without running `git`:

1. `AELFRICE_DB`.
2. The nearest `[store] path` marker in a `.aelfrice.toml`, found the way
   `db_paths._find_store_marker` finds it. A marker that names no usable
   store raises `StoreMarkerError`, on each branch where `db_paths` does.
3. `<git-common-dir>/aelfrice/memory.db`, with the common dir found by
   reading `.git` entries on disk.
4. `<HOME>/.aelfrice/memory.db`.

When any of git's location settings is set (`GIT_DIR`, `GIT_COMMON_DIR`,
`GIT_WORK_TREE`, `GIT_CEILING_DIRECTORIES`,
`GIT_DISCOVERY_ACROSS_FILESYSTEM`), the lookup calls
`db_paths.db_path(start)` instead, which runs git.

Paths are plain strings and `pathlib` is never imported, which keeps the
module's load cost inside the counter time budget. Not handled on disk:
`safe.directory` refusals and filesystem boundaries, which git applies
and this lookup does not (not checked).
"""

from __future__ import annotations

import os
import re
from typing import Any, Final, cast

CONFIG_FILENAME: Final[str] = ".aelfrice.toml"
"""The project config file, as `config_discovery.CONFIG_FILENAME`."""

_WORKTREE_MARKER: Final[str] = ".git"
_REPO_STORE_PARENT_DIRNAME: Final[str] = "aelfrice"
_DB_FILENAME: Final[str] = "memory.db"
_GIT_STORES_DIRNAME: Final[str] = "stores"
_SECTION: Final[str] = "store"
_KEY: Final[str] = "path"
_GIT_PREFIX: Final[str] = "git:"
_FILE_SUFFIX: Final[str] = ".db"
_WALK_LIMIT: Final[int] = 64
_DIR_WALK_LIMIT: Final[int] = 256

GIT_LOCATION_ENV: Final[tuple[str, ...]] = (
    "GIT_DIR",
    "GIT_COMMON_DIR",
    "GIT_WORK_TREE",
    "GIT_CEILING_DIRECTORIES",
    "GIT_DISCOVERY_ACROSS_FILESYSTEM",
)
"""Settings that change what git discovers; any one sends the lookup to
`db_paths`."""

# The patterns below copy db_paths' own (db_paths.py:261-287), so an
# unparsable file is read as holding a marker in the same cases.
_GIT_STORE_NAME_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_STORE_HEADER_RE: Final[re.Pattern[str]] = re.compile(
    r"""^﻿?\s*\[\[?\s*(["']?)store\1\s*[\].]""",
    re.MULTILINE,
)
_STORE_KEY_RE: Final[re.Pattern[str]] = re.compile(
    r"""^﻿?\s*(["']?)store\1\s*[.=]""",
)
_KEY_PART: Final[str] = r"""(?:"[^"]*"|'[^']*'|[A-Za-z0-9_-]+)"""
_ANY_HEADER_RE: Final[re.Pattern[str]] = re.compile(
    rf"^﻿?\s*\[\[?\s*{_KEY_PART}(?:\s*\.\s*{_KEY_PART})*\s*\]\]?\s*(?:#.*)?$",
)
_HEAD_OID_RE: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{40,64}")


class StoreMarkerError(ValueError):
    """A `[store]` marker that names no usable store, as in `db_paths`."""


def store_path(start: str | os.PathLike[str] | None = None) -> str:
    """The store path `db_paths.db_path(start)` would give.

    Args:
        start: The folder to resolve for; None for the cwd.

    Returns:
        The `memory.db` path. It may not exist.

    Raises:
        StoreMarkerError: The nearest marker names no usable store.
    """
    begin = None if start is None else os.fspath(start)
    if any(os.environ.get(name) for name in GIT_LOCATION_ENV):
        from aelfrice import db_paths

        try:
            from pathlib import Path

            return str(db_paths.db_path(None if begin is None else Path(begin)))
        except db_paths.StoreMarkerError as exc:
            raise StoreMarkerError(str(exc)) from exc
    override = os.environ.get("AELFRICE_DB")
    if override:
        return override
    found = _find_store_marker(begin)
    if found is not None:
        config, value = found
        return _marker_store_path(config, value, begin)
    git_dir = git_common_dir(begin)
    if git_dir is not None:
        return os.path.join(git_dir, _REPO_STORE_PARENT_DIRNAME, _DB_FILENAME)
    return os.path.join(os.path.expanduser("~"), ".aelfrice", _DB_FILENAME)


def _home_dir() -> str | None:
    """HOME, resolved, or None (`config_discovery._home_dir`)."""
    try:
        home = os.path.expanduser("~")
        if home == "~":
            return None
        return os.path.realpath(home)
    except (OSError, ValueError):
        return None


def find_config(start: str | None = None) -> str | None:
    """`config_discovery.discover_config(start)` as a string, or None.

    Goes through the shared walk so its bounds and memo apply here too.
    """
    from pathlib import Path

    from aelfrice.config_discovery import discover_config

    try:
        found = discover_config(None if start is None else Path(start))
    except (OSError, ValueError):
        return None
    return None if found is None else str(found)


def _read_text(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8", errors="strict") as fh:
            return fh.read()
    except (OSError, ValueError):
        return None


def _is_git_dir(path: str) -> bool:
    """True when `path` holds `objects`, `refs`, and a `HEAD` with a ref
    or an object id (the test `db_paths._is_git_dir` makes)."""
    if not (
        os.path.isdir(os.path.join(path, "objects"))
        and os.path.isdir(os.path.join(path, "refs"))
    ):
        return False
    try:
        with open(os.path.join(path, "HEAD"), encoding="utf-8", errors="replace") as fh:
            head = fh.read().strip()
    except (OSError, ValueError):
        return False
    return head.startswith("ref: ") or bool(_HEAD_OID_RE.fullmatch(head))


def _gitdir_from_file(dot_git: str) -> str | None:
    """The folder a `.git` file's `gitdir:` line names, or None."""
    text = _read_text(dot_git)
    first = text.splitlines()[0] if text else ""
    if not first.startswith("gitdir:"):
        return None
    target = first[len("gitdir:") :].strip()
    return os.path.join(os.path.dirname(dot_git), target)


def _common_dir(git_dir: str) -> str:
    """`git_dir`'s common dir: the `commondir` file's folder, else itself."""
    text = _read_text(os.path.join(git_dir, "commondir"))
    line = text.strip() if text else ""
    return os.path.join(git_dir, line) if line else git_dir


def git_common_dir(start: str | None = None) -> str | None:
    """The git common dir for `start`, read from disk, or None outside git.

    Walks up from `start` (the cwd when None), checking each folder as git
    does: its `.git` entry first, then the folder itself as a git dir
    (inside `.git`, or a bare repository). A `.git` folder answers when it
    is a git dir; a `.git` file answers through its `gitdir:` line and that
    folder's `commondir` file, which is how a worktree reaches the main
    repository. A `.git` file that names no git dir stops the walk, as git
    stops with "not a git repository". A `start` that isn't a folder gives
    None, as `git` run there fails.
    """
    try:
        current = os.path.realpath(os.getcwd() if start is None else start)
    except (OSError, ValueError):
        return None
    if not os.path.isdir(current):
        return None
    for _ in range(_DIR_WALK_LIMIT):
        dot_git = os.path.join(current, _WORKTREE_MARKER)
        if os.path.isdir(dot_git):
            if _is_git_dir(dot_git):
                return os.path.realpath(_common_dir(dot_git))
        elif os.path.isfile(dot_git):
            target = _gitdir_from_file(dot_git)
            if target is not None:
                # A worktree's own git dir holds HEAD and `commondir` but
                # no objects; the common dir it names holds them.
                common = _common_dir(target)
                if _is_git_dir(common) and os.path.isfile(os.path.join(target, "HEAD")):
                    return os.path.realpath(common)
            return None
        if _is_git_dir(current):
            return os.path.realpath(_common_dir(current))
        parent = os.path.dirname(current)
        if parent == current:
            return None
        current = parent
    return None


def _declares_store_table(raw: str) -> bool:
    """`db_paths._declares_store_table`: an unparsable file's text declares
    a `store` table."""
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    if _STORE_HEADER_RE.search(raw):
        return True
    for line in raw.split("\n"):
        if _ANY_HEADER_RE.match(line):
            return False
        if _STORE_KEY_RE.match(line):
            return True
    return False


def _read_store_marker(config: str) -> str | None:
    """`db_paths._read_store_marker`: the `[store] path` value, or None."""
    import tomllib

    try:
        with open(config, "rb") as fh:
            raw = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    try:
        parsed: dict[str, Any] = tomllib.loads(raw)
    except (tomllib.TOMLDecodeError, RecursionError) as exc:
        if _declares_store_table(raw):
            raise StoreMarkerError(
                f"{config}: cannot parse the [{_SECTION}] marker: {exc}"
            ) from exc
        return None
    if _SECTION not in parsed:
        return None
    section: Any = parsed[_SECTION]
    if not isinstance(section, dict):
        raise StoreMarkerError(f"{config}: [{_SECTION}] must be a table")
    value: Any = cast("dict[str, Any]", section).get(_KEY)
    if not isinstance(value, str) or not value.strip():
        raise StoreMarkerError(
            f"{config}: [{_SECTION}] needs a non-empty {_KEY} string"
        )
    if "\x00" in value:
        raise StoreMarkerError(f"{config}: [{_SECTION}] {_KEY} contains a NUL byte")
    return value


def _in_work_tree(folder: str) -> bool:
    """`db_paths._in_work_tree`: `folder` or an ancestor up to HOME holds
    `.git`."""
    home = _home_dir()
    current = folder
    for _ in range(_DIR_WALK_LIMIT):
        if os.path.exists(os.path.join(current, _WORKTREE_MARKER)):
            return True
        parent = os.path.dirname(current)
        if current == home or parent == current:
            return False
        current = parent
    return False


def _find_store_marker(start: str | None) -> tuple[str, str] | None:
    """`db_paths._find_store_marker`: the nearest config with a `[store]`
    table, and its value."""
    config = find_config(start)
    for _ in range(_WALK_LIMIT):
        if config is None:
            return None
        value = _read_store_marker(config)
        if value is not None:
            return config, value
        folder = os.path.dirname(config)
        if os.path.exists(os.path.join(folder, _WORKTREE_MARKER)) or not _in_work_tree(
            folder
        ):
            return None
        config = find_config(os.path.dirname(folder))
    return None


def _marker_store_path(config: str, value: str, start: str | None) -> str:
    """`db_paths._marker_store_path`, with the git dir read from disk."""
    if value.startswith(_GIT_PREFIX):
        name = value[len(_GIT_PREFIX) :]
        if not _GIT_STORE_NAME_RE.fullmatch(name):
            raise StoreMarkerError(
                f"{config}: [{_SECTION}] {_KEY} = {value!r}: bad store name"
            )
        git_dir = git_common_dir(start)
        if git_dir is None:
            raise StoreMarkerError(
                f"{config}: [{_SECTION}] {_KEY} = {value!r} needs a git repository"
            )
        return os.path.join(
            git_dir, _REPO_STORE_PARENT_DIRNAME, _GIT_STORES_DIRNAME, name, _DB_FILENAME
        )
    if value.startswith("~"):
        expanded = os.path.expanduser(value)
        if expanded.startswith("~"):
            # `~name` for a user that doesn't exist; pathlib raises here.
            raise StoreMarkerError(
                f"{config}: [{_SECTION}] {_KEY} = {value!r}: cannot expand the home directory"
            )
        value = expanded
    if os.path.basename(value.rstrip("/\\") or value).endswith(_FILE_SUFFIX):
        raise StoreMarkerError(
            f"{config}: [{_SECTION}] {_KEY} = {value!r} names a file"
        )
    target = (
        value if os.path.isabs(value) else os.path.join(os.path.dirname(config), value)
    )
    return os.path.join(target, _DB_FILENAME)
