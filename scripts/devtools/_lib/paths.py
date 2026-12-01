"""The path guard every tool shares.

A tool writes only under an allowed root, from `--root` or `AELF_TOOLS_ROOT`.
`allowed_root` refuses a root that is `/`, the real home or a folder above
it, a system temp top or a folder above one, a live store location, or a folder inside a git work
tree. `resolve_under` resolves a path with `os.path.realpath`, refuses it
outside the root, and passes it to `refuse_live`, which refuses:

  * whatever the census guard `guard.live_reason` refuses;
  * the folder `AELFRICE_TRANSCRIPTS_DIR` names, and anything below it;
  * a path when it, or a folder between it and the root, holds a `.git`
    entry, so a repository inside the root stays out of reach;
  * anything under the real home's host config folders.

The real home comes from the account database, never from HOME, and is used
only to refuse paths. Refusal messages carry no path.
"""
from __future__ import annotations

import os
import pwd
import tempfile
from pathlib import Path

from . import census
from .cli import UsageError

ROOT_ENV = "AELF_TOOLS_ROOT"
HOST_DIRS = (".aelfrice", ".claude", ".codex", ".gemini", ".agents", ".config", ".local")
TEMP_TOPS = ("/tmp", "/private/tmp", "/var/tmp", "/private/var/tmp")


class PathRefused(UsageError):
    """A path the guard refuses. The tool exits 2."""


def real_home() -> Path:
    """The account's home folder from the account database, not HOME."""
    try:
        return Path(pwd.getpwuid(os.getuid()).pw_dir)
    except KeyError:
        raise PathRefused("this uid has no account database entry, so the real home is unknown") from None


def _real(path: str | os.PathLike[str]) -> Path:
    return Path(os.path.realpath(path))


def allowed_root(given: str | None) -> Path:
    """The resolved allowed root from `given` or `AELF_TOOLS_ROOT`."""
    value = given or os.environ.get(ROOT_ENV)
    if not value:
        raise UsageError(f"no allowed root: pass --root or set {ROOT_ENV}")
    root = _real(value)
    if not root.is_dir():
        raise PathRefused("the root is not an existing folder")
    home = real_home()
    if root == Path(root.anchor) or _real(home).is_relative_to(root) or census.guard.inside(home, root):
        raise PathRefused("wide root: the root is /, the real home, or a folder above it")
    if any(census.guard.same(root, Path(top)) for top in (*TEMP_TOPS, tempfile.gettempdir())):
        raise PathRefused("wide root: the root is a system temp folder; use a folder below it")
    if any(_real(top).is_relative_to(root) for top in TEMP_TOPS + (tempfile.gettempdir(),)):
        raise PathRefused("wide root: the root is above a system temp folder")
    why = census.guard.live_reason(root)
    if why:
        raise PathRefused(f"the root is a live store location ({why})")
    if any(os.path.lexists(folder / ".git") for folder in (root, *root.parents)):
        raise PathRefused("the root is inside a git work tree")
    return root


def resolve_under(root: Path, path: str | os.PathLike[str]) -> Path:
    """`path` resolved, relative to `root` when relative, and guarded."""
    resolved = _real(os.path.join(root, path))
    if not resolved.is_relative_to(root):
        raise PathRefused("the path is outside the allowed root")
    refuse_live(resolved, root)
    return resolved


def refuse_live(path: Path, root: Path) -> None:
    """Raise `PathRefused` when `path` is a live or host location."""
    why = census.guard.live_reason(path)
    if why:
        raise PathRefused(f"the path is a live store location ({why})")
    transcripts = os.environ.get("AELFRICE_TRANSCRIPTS_DIR")
    if transcripts and (_real(path).is_relative_to(_real(transcripts)) or census.guard.inside(path, Path(transcripts))):
        raise PathRefused("the path is in the transcripts folder AELFRICE_TRANSCRIPTS_DIR names")
    for folder in (path, *path.parents):
        if folder == root:
            break
        if os.path.lexists(folder / ".git"):
            raise PathRefused("the path or a folder between it and the root holds a .git entry")
    home = real_home()
    for name in HOST_DIRS:
        top = home / name
        if _real(path).is_relative_to(_real(top)) or census.guard.inside(path, top):
            raise PathRefused(f"the path is under the real home's {name}")
