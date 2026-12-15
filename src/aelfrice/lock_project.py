"""Project and path filters for user-scope locks (#1959).

A user-scope lock (``aelf lock --user``) applies globally by default.
When ``--project <FILTER>`` is given, the lock is stored in
``beliefs.lock_project`` and is injected only in sessions whose repository
name or path matches at least one configured filter.

Accepted filter forms:
- **Repository / directory name** (no path separator, e.g. ``aelfrice``):
  matches when the session's repository root (including main checkout for
  linked worktrees) or working directory has that basename.
- **Path prefix** (contains ``/`` or ``\\``, or starts with ``~``, ``.``,
  or ``..``): matches when the session's working directory or repository
  root equals or lies beneath that path on a directory boundary.

Stdlib-only (plus ``aelfrice.config_discovery.safe_home``, which is itself
stdlib-only) so CLI, ``models``, ``store``, ``retrieval``, ``doctor``, and
all hooks can import it without cycles or cold-start overhead.
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from aelfrice.config_discovery import WORKTREE_MARKER, safe_home

__all__ = [
    "LockProjectFilter",
    "LockProjectFilterError",
    "format_project_filter",
    "parse_project_filter",
    "parse_project_filters",
    "project_matches",
]


class LockProjectFilterError(ValueError):
    """A ``--project`` filter spec cannot be parsed."""


def _is_path_pattern(raw: str) -> bool:
    return (
        "/" in raw
        or "\\" in raw
        or raw in {".", ".."}
        or raw == "~"
        or raw.startswith(("~/", "~\\", "./", ".\\", "../", "..\\"))
    )


def _expand_path_pattern(raw: str) -> Path:
    if raw == "~":
        p = safe_home()
    elif raw.startswith(("~/", "~\\")):
        p = safe_home() / raw[2:]
    else:
        p = Path(raw)
        if not p.is_absolute():
            p = Path.cwd() / p
    return Path(os.path.normpath(str(p))).resolve()


def _dedup_preserve(values: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for v in values:
        cleaned = v.strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        out.append(cleaned)
    return tuple(out)


@dataclass(frozen=True)
class LockProjectFilter:
    """Optional project/path filter stored on a user-scope lock (``beliefs.lock_project``)."""

    patterns: tuple[str, ...] = ()

    def is_empty(self) -> bool:
        """True when no filter patterns are configured (global user lock)."""
        return not self.patterns

    def to_json(self) -> str | None:
        """Canonical JSON for ``beliefs.lock_project``, or ``None`` if empty."""
        if self.is_empty():
            return None
        return json.dumps(
            {"patterns": list(self.patterns)},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )

    @classmethod
    def from_json(cls, raw: str | None) -> "LockProjectFilter | None":
        """Parse a ``lock_project`` JSON blob.

        Tolerant: malformed or empty values return ``None`` (treated as
        unfiltered/global) so a hand-edited or forward-version store never
        breaks a hook.
        """
        if not raw:
            return None
        stripped = raw.strip()
        if not stripped:
            return None
        try:
            parsed: object = json.loads(stripped)
        except (ValueError, TypeError):
            return None
        if not isinstance(parsed, dict):
            return None
        obj = cast("dict[str, object]", parsed)
        raw_patterns = obj.get("patterns")
        if not isinstance(raw_patterns, list):
            return None
        items = cast("list[object]", raw_patterns)
        patterns = _dedup_preserve(
            item for item in items if isinstance(item, str)
        )
        if not patterns:
            return None
        return cls(patterns=patterns)

    def format_human(self) -> str:
        """Human-readable comma-separated representation."""
        return ", ".join(self.patterns)


def parse_project_filter(spec: str) -> str:
    """Validate and normalize one ``--project`` filter string."""
    raw = (spec or "").strip()
    if not raw:
        raise LockProjectFilterError(
            "empty --project filter; expected a repository name or path prefix"
        )
    if _is_path_pattern(raw):
        return str(_expand_path_pattern(raw))
    return raw


def parse_project_filters(specs: Sequence[str]) -> LockProjectFilter:
    """Parse and combine one or more ``--project`` filter arguments."""
    if not specs:
        raise LockProjectFilterError("at least one --project filter must be specified")
    normalized = [parse_project_filter(s) for s in specs]
    deduped = _dedup_preserve(normalized)
    if not deduped:
        raise LockProjectFilterError("--project filter cannot be empty")
    return LockProjectFilter(patterns=deduped)


def format_project_filter(raw_or_filter: str | LockProjectFilter | None) -> str:
    """Format a ``lock_project`` JSON string or ``LockProjectFilter`` for display."""
    if raw_or_filter is None:
        return ""
    if isinstance(raw_or_filter, LockProjectFilter):
        return raw_or_filter.format_human()
    parsed = LockProjectFilter.from_json(raw_or_filter)
    return parsed.format_human() if parsed is not None else ""


def _add_worktree_main_root(
    dot_git: Path, root: Path, paths: list[Path], names: set[str],
) -> None:
    """Resolve the main repository root from a worktree ``.git`` file."""
    try:
        text = dot_git.read_text(encoding="utf-8", errors="replace").strip()
        if not text.startswith("gitdir:"):
            return
        gitdir = (root / text[len("gitdir:"):].strip()).resolve()
        commondir_file = gitdir / "commondir"
        if commondir_file.is_file():
            common_rel = commondir_file.read_text(
                encoding="utf-8", errors="replace",
            ).strip()
            common = (gitdir / common_rel).resolve()
            if common.name == WORKTREE_MARKER:
                main_root = common.parent.resolve()
                paths.append(main_root)
                names.add(main_root.name)
        elif (
            gitdir.parent.name == "worktrees"
            and gitdir.parent.parent.name == WORKTREE_MARKER
        ):
            main_root = gitdir.parent.parent.parent.resolve()
            paths.append(main_root)
            names.add(main_root.name)
    except OSError:
        # Git worktree metadata unreadable; keep the path-derived root.
        pass


def _add_git_roots(
    start: Path, paths: list[Path], names: set[str],
) -> bool:
    """Discover git root / main checkout from ``start`` without subprocesses.

    Returns True when a ``.git`` marker was found at or above ``start``.
    """
    try:
        resolved_start = start.resolve()
    except OSError:
        resolved_start = start
    found_git = False
    for root in (resolved_start, *resolved_start.parents):
        dot_git = root / WORKTREE_MARKER
        try:
            is_dir = dot_git.is_dir()
            is_file = not is_dir and dot_git.is_file()
        except OSError:
            continue
        if is_dir:
            found_git = True
            paths.append(root)
            names.add(root.name)
            break
        if is_file:
            found_git = True
            paths.append(root)
            names.add(root.name)
            _add_worktree_main_root(dot_git, root, paths, names)
            break
    return found_git


def _is_global_store_db(db_p: Path) -> bool:
    """Whether ``db_p`` is the non-repo global store ``~/.aelfrice/memory.db``."""
    global_db = safe_home() / ".aelfrice" / "memory.db"
    try:
        return db_p.resolve() == global_db.resolve()
    except OSError:
        return db_p == global_db


def _add_repo_db_roots(
    repo_db_path: str, paths: list[Path], names: set[str],
) -> bool:
    """Extract project roots/names from a store DB path when possible.

    Returns True if ``repo_db_path`` identified a concrete project/repo
    location (as opposed to ``:memory:`` or the global home store).
    """
    if not repo_db_path or repo_db_path == ":memory:":
        return False
    db_p = Path(repo_db_path)
    if db_p.parent.name == "aelfrice" and db_p.parent.parent.name == WORKTREE_MARKER:
        repo_root = db_p.parent.parent.parent.resolve()
        paths.append(repo_root)
        names.add(repo_root.name)
        return True
    if (
        db_p.parent.parent.name == "stores"
        and db_p.parent.parent.parent.name == "aelfrice"
        and db_p.parent.parent.parent.parent.name == WORKTREE_MARKER
    ):
        repo_root = db_p.parent.parent.parent.parent.parent.resolve()
        paths.append(repo_root)
        names.add(repo_root.name)
        return True
    if _is_global_store_db(db_p):
        return False
    parent = db_p.parent
    if not _add_git_roots(parent, paths, names):
        try:
            resolved_parent = parent.resolve()
        except OSError:
            resolved_parent = parent
        paths.append(resolved_parent)
        if resolved_parent.name:
            names.add(resolved_parent.name)
    return True


def _session_project_identity(
    *,
    cwd: Path | None = None,
    repo_db_path: str | None = None,
) -> tuple[tuple[Path, ...], frozenset[str]]:
    """Resolve candidate project paths and repository/directory names."""
    paths: list[Path] = []
    names: set[str] = set()

    if cwd is not None:
        try:
            resolved_cwd = cwd.resolve()
        except OSError:
            resolved_cwd = cwd
        paths.append(resolved_cwd)
        if not _add_git_roots(resolved_cwd, paths, names) and resolved_cwd.name:
            names.add(resolved_cwd.name)

    db_identified = False
    if repo_db_path is not None:
        db_identified = _add_repo_db_roots(repo_db_path, paths, names)

    if cwd is None and not db_identified:
        cur = Path.cwd().resolve()
        paths.append(cur)
        if not _add_git_roots(cur, paths, names) and cur.name:
            names.add(cur.name)

    # Deduplicate paths preserving order.
    dedup_paths: list[Path] = []
    seen_paths: set[Path] = set()
    for p in paths:
        if p not in seen_paths:
            seen_paths.add(p)
            dedup_paths.append(p)
    return tuple(dedup_paths), frozenset(n for n in names if n)


def _pattern_matches(
    pattern: str,
    paths: Sequence[Path],
    names: frozenset[str],
) -> bool:
    if _is_path_pattern(pattern):
        prefix = _expand_path_pattern(pattern)
        return any(p == prefix or p.is_relative_to(prefix) for p in paths)
    return pattern in names


def project_matches(
    raw_or_filter: str | LockProjectFilter | None,
    *,
    cwd: Path | None = None,
    repo_db_path: str | None = None,
) -> bool:
    """Whether a user lock's project filter matches the current session/project.

    An absent, empty, or unparseable filter always matches (global user lock).
    """
    if raw_or_filter is None:
        return True
    parsed = (
        raw_or_filter
        if isinstance(raw_or_filter, LockProjectFilter)
        else LockProjectFilter.from_json(raw_or_filter)
    )
    if parsed is None or parsed.is_empty():
        return True
    paths, names = _session_project_identity(cwd=cwd, repo_db_path=repo_db_path)
    return any(_pattern_matches(pat, paths, names) for pat in parsed.patterns)
