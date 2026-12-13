"""Antigravity host target for setup / doctor / uninstall.

Writes, validates, and removes the aelfrice hook entry in Antigravity's
``$ANTIGRAVITY_HOME/hooks.json`` (``~/.gemini/config/hooks.json`` when
that variable is unset — see ``resolve_antigravity_home``) and installs
skills into ``<antigravity_home>/skills/aelf-<name>/SKILL.md``.

Spec summary (see ``agy-customizations`` skill & ``docs/hooks.md``):
- ``hooks.json`` is a JSON object keyed by **named hook**
  (``{"aelfrice": {"enabled": true, ...}}``). Unrelated named hooks are
  preserved untouched.
- ``SessionStart``, ``PreInvocation``, and ``Stop`` are flat lists of
  handler objects ``{"type": "command", "command": "...", "timeout": N}``.
- ``PreToolUse`` is a grouped list of ``{"matcher": "...", "hooks": [...]}``.
- Skills live under ``<antigravity_home>/skills/aelf-<name>/SKILL.md``
  with YAML frontmatter ``name`` and ``description``.
"""
from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, cast

from aelfrice.config_discovery import safe_home
from aelfrice.host_codex import (
    ABSENT_SENTINEL,
    UNPARSEABLE_SENTINEL,
    claude_host_has_aelfrice_hooks,
    commit_hooks_json_transaction,
    direct_cli_invocations,
    json_type_name,
    parse_slash_frontmatter,
    remove_owned_skill_dir,
)
from aelfrice.launcher import (
    command_launcher_key,
    command_program_keys,
    is_unquoted_spaced_command,
    owned_keys,
    program_exists,
    program_token,
    quote_command_path,
)
from aelfrice.search_tool_names import (
    ANTIGRAVITY_SEARCH_TOOL_NAMES,
    ANTIGRAVITY_SHELL_TOOL_NAME,
    ANTIGRAVITY_SUBAGENT_TOOL_NAME,
)
from aelfrice.setup import (
    SettingsScope,
    bundled_slash_files,
    resolve_agent_context_command,
    resolve_hook_command,
    resolve_search_tool_command,
    resolve_session_start_hook_command,
    resolve_stop_hook_command,
    resolve_subagent_stop_hook_command,
    resolve_transcript_logger_command,
)

ANTIGRAVITY_HOME_ENV: Final[str] = "ANTIGRAVITY_HOME"
ANTIGRAVITY_DEFAULT_PARTS: Final[tuple[str, str]] = (".gemini", "config")
ANTIGRAVITY_CLI_SETTINGS_ENV: Final[str] = "ANTIGRAVITY_CLI_SETTINGS"
ANTIGRAVITY_CLI_SETTINGS_PARTS: Final[tuple[str, str, str]] = (
    ".gemini",
    "antigravity-cli",
    "settings.json",
)
ANTIGRAVITY_STATUSLINE_COMMAND: Final[str] = "aelf statusline --host antigravity"
ANTIGRAVITY_STATUSLINE_SUFFIX: Final[str] = (
    " ; aelf statusline --host antigravity 2>/dev/null"
)
ANTIGRAVITY_HOOKS_FILENAME: Final[str] = "hooks.json"
ANTIGRAVITY_HOOK_KEY: Final[str] = "aelfrice"
ANTIGRAVITY_SKILLS_DIRNAME: Final[str] = "skills"

ANTIGRAVITY_PRE_TOOL_MATCHER: Final[str] = "|".join((
    "write_to_file",
    "replace_file_content",
    "multi_replace_file_content",
    "edit_file",
    "write_file",
    ANTIGRAVITY_SHELL_TOOL_NAME,
    *ANTIGRAVITY_SEARCH_TOOL_NAMES,
))
ANTIGRAVITY_SUBAGENT_MATCHER: Final[str] = ANTIGRAVITY_SUBAGENT_TOOL_NAME

_OWNED_BASENAMES: Final[frozenset[str]] = frozenset({
    "aelf-hook",
    "aelf-session-start-hook",
    "aelf-stop-hook",
    "aelf-subagent-stop-hook",
    "aelf-search-tool-hook",
    "aelf-agent-context-hook",
    "aelf-transcript-logger",
})

_FLAT_EVENTS: Final[frozenset[str]] = frozenset({
    "SessionStart",
    "PreInvocation",
    "Stop",
})

_GROUPED_EVENTS: Final[frozenset[str]] = frozenset({
    "PreToolUse",
    "PostToolUse",
})

_SKILL_MARKER: Final[str] = "AELFRICE-ANTIGRAVITY-SKILL"
_SKILL_PREFIX: Final[str] = "aelf-"
_SKILL_FILENAME: Final[str] = "SKILL.md"

_HOST_MANAGEMENT_SKILLS: Final[frozenset[str]] = frozenset({
    "aelf-setup",
    "aelf-doctor",
    "aelf-uninstall",
    "aelf-upgrade",
})

_SETUP_DESCRIPTION_OVERRIDE: Final[str] = (
    "Install the aelfrice hooks in the Antigravity home's hooks.json "
    "($ANTIGRAVITY_HOME, else ~/.gemini/config) and the aelf-* "
    "agent skills under <antigravity_home>/skills/ on this host."
)

_HOST_MANAGEMENT_NOTE: Final[str] = (
    "<host-adapter>\n"
    "IMPORTANT — on Antigravity, every `aelf setup`, `aelf doctor`,\n"
    "`aelf unsetup`, or `aelf uninstall` invocation in the steps below\n"
    "MUST use the `--host antigravity` form (e.g.\n"
    "`aelf setup --host antigravity`, `aelf doctor --host antigravity`,\n"
    "`aelf unsetup --host antigravity`,\n"
    "`aelf uninstall <flags> --host antigravity`). The bare form\n"
    "targets another host's configuration — it would not touch this\n"
    "host's install and must not be run here.\n"
    "</host-adapter>"
)


class AntigravityHomeError(RuntimeError):
    """`$ANTIGRAVITY_HOME` is invalid, missing, symlinked, or escapes via `..`."""


def resolve_antigravity_home() -> Path:
    """Resolve the Antigravity configuration directory.

    Uses ``$ANTIGRAVITY_HOME`` when non-empty (expanding ``~``, rejecting
    ``..`` relative escapes, rejecting symlinks, non-existent paths, and
    non-directories), otherwise falls back to ``~/.gemini/config``.
    """
    raw = os.environ.get(ANTIGRAVITY_HOME_ENV)
    if not raw:
        return Path.home() / ANTIGRAVITY_DEFAULT_PARTS[0] / ANTIGRAVITY_DEFAULT_PARTS[1]
    if ".." in Path(raw).parts:
        raise AntigravityHomeError(
            f"${ANTIGRAVITY_HOME_ENV} is set to {raw!r}, which contains a "
            "relative escape (`..`); fix or unset it"
        )
    try:
        expanded = Path(raw).expanduser()
    except (OSError, ValueError, RuntimeError) as exc:
        raise AntigravityHomeError(
            f"${ANTIGRAVITY_HOME_ENV} is set to {raw!r}, which is not a usable "
            f"path ({exc}); fix or unset it"
        ) from exc
    if ".." in expanded.parts:
        raise AntigravityHomeError(
            f"${ANTIGRAVITY_HOME_ENV} is set to {raw!r}, which contains a "
            "relative escape (`..`); fix or unset it"
        )
    home = expanded.absolute()
    if home.is_symlink():
        raise AntigravityHomeError(
            f"${ANTIGRAVITY_HOME_ENV} points to {home}, which is a symlink; "
            "refusing symlinked configuration home"
        )
    if not home.exists():
        raise AntigravityHomeError(
            f"${ANTIGRAVITY_HOME_ENV} points to {home}, but that path does not "
            "exist; create the directory, fix the value, or unset it to use "
            "~/.gemini/config"
        )
    if not home.is_dir():
        raise AntigravityHomeError(
            f"${ANTIGRAVITY_HOME_ENV} points to {home}, but that path is not "
            "a directory; fix or unset it"
        )
    return home


def antigravity_hooks_path(ag_dir: Path | None = None) -> Path:
    """Return ``<antigravity_home>/hooks.json``."""
    adir = ag_dir if ag_dir is not None else resolve_antigravity_home()
    return adir / ANTIGRAVITY_HOOKS_FILENAME


def antigravity_cli_settings_path() -> Path:
    """Return the Antigravity CLI settings file path.

    Honors ``$ANTIGRAVITY_CLI_SETTINGS`` when non-empty (expanding ``~``);
    otherwise returns ``~/.gemini/antigravity-cli/settings.json``.
    """
    raw = os.environ.get(ANTIGRAVITY_CLI_SETTINGS_ENV)
    if raw:
        return Path(raw).expanduser()
    return (
        safe_home()
        / ANTIGRAVITY_CLI_SETTINGS_PARTS[0]
        / ANTIGRAVITY_CLI_SETTINGS_PARTS[1]
        / ANTIGRAVITY_CLI_SETTINGS_PARTS[2]
    )


def resolve_antigravity_skills_dir(ag_dir: Path | None = None) -> Path:
    """Return ``<antigravity_home>/skills``."""
    adir = ag_dir if ag_dir is not None else resolve_antigravity_home()
    return adir / ANTIGRAVITY_SKILLS_DIRNAME


def _with_host_flag(command: str) -> str:
    """Append ``--host antigravity`` to a resolved console script path."""
    return f"{quote_command_path(command)} --host antigravity"


def _handler(command: str, *, timeout: int) -> dict[str, object]:
    return {"type": "command", "command": command, "timeout": timeout}


def desired_antigravity_hooks(
    scope: SettingsScope = "user",
) -> dict[str, object]:
    """The aelfrice named hook config in Antigravity ``hooks.json`` shape."""
    session_cmd = _with_host_flag(resolve_session_start_hook_command(scope))
    prompt_cmd = _with_host_flag(resolve_hook_command(scope))
    transcript_cmd = _with_host_flag(resolve_transcript_logger_command(scope))
    pre_tool_cmd = _with_host_flag(resolve_search_tool_command(scope))
    agent_context_cmd = _with_host_flag(resolve_agent_context_command(scope))
    subagent_stop_cmd = _with_host_flag(resolve_subagent_stop_hook_command(scope))
    stop_cmd = _with_host_flag(resolve_stop_hook_command(scope))
    return {
        "enabled": True,
        "SessionStart": [_handler(session_cmd, timeout=15)],
        "PreInvocation": [
            _handler(prompt_cmd, timeout=15),
            _handler(transcript_cmd, timeout=30),
        ],
        "PreToolUse": [
            {
                "matcher": ANTIGRAVITY_PRE_TOOL_MATCHER,
                "hooks": [_handler(pre_tool_cmd, timeout=15)],
            },
            {
                "matcher": ANTIGRAVITY_SUBAGENT_MATCHER,
                "hooks": [_handler(agent_context_cmd, timeout=15)],
            },
        ],
        "PostToolUse": [
            {
                "matcher": ANTIGRAVITY_SUBAGENT_MATCHER,
                "hooks": [_handler(subagent_stop_cmd, timeout=30)],
            },
        ],
        "Stop": [
            _handler(stop_cmd, timeout=30),
            _handler(transcript_cmd, timeout=30),
        ],
    }


def _owned_command_key(cmd: str, *, windows: bool | None = None) -> str:
    owned = owned_keys(_OWNED_BASENAMES, windows=windows)
    return next(
        (k for k in command_program_keys(cmd, windows=windows) if k in owned),
        "",
    )


def _handler_is_owned(handler: object, *, windows: bool | None = None) -> bool:
    if not isinstance(handler, dict):
        return False
    hd = cast(dict[str, object], handler)
    cmd = hd.get("command")
    if not isinstance(cmd, str) or not cmd.strip():
        return False
    owned = owned_keys(_OWNED_BASENAMES, windows=windows)
    return any(k in owned for k in command_program_keys(cmd, windows=windows))


def _symlink_error(path: Path) -> str | None:
    if path.is_symlink():
        return f"refusing symlinked path {path}"
    if path.parent.is_symlink():
        return f"refusing symlinked parent directory {path.parent}"
    return None


@dataclass
class AntigravityInstallResult:
    """Outcome of installing or removing Antigravity ``hooks.json`` entries."""

    path: Path
    changed: bool
    installed_events: list[str] = field(default_factory=list[str])
    guidance: list[str] = field(default_factory=list[str])
    error: str | None = None


def _plan_install(
    text: str | None,
    scope: SettingsScope,
    force: bool,
    hooks_path: Path,
) -> tuple[str | None, AntigravityInstallResult]:
    def refuse(msg: str) -> tuple[str | None, AntigravityInstallResult]:
        return None, AntigravityInstallResult(
            path=hooks_path, changed=False, error=msg,
        )

    existing: dict[str, object] = {}
    if text is not None:
        parsed: object = UNPARSEABLE_SENTINEL
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            if not force:
                return refuse(
                    f"existing hooks.json is invalid JSON ({exc}); "
                    "re-run with --force to replace it"
                )
        if isinstance(parsed, dict):
            existing = cast(dict[str, object], parsed)
        elif parsed is not UNPARSEABLE_SENTINEL and not force:
            return refuse(
                "existing hooks.json is not a JSON object; "
                "re-run with --force to replace it"
            )

    current_entry = existing.get(ANTIGRAVITY_HOOK_KEY, ABSENT_SENTINEL)
    if (
        current_entry is not ABSENT_SENTINEL
        and not isinstance(current_entry, dict)
        and not force
    ):
        return refuse(
            f"existing hooks.json has a non-object `{ANTIGRAVITY_HOOK_KEY}` "
            f"value ({json_type_name(current_entry)}); it is not ours to "
            "reshape — fix it, or re-run with --force to replace it"
        )

    desired = desired_antigravity_hooks(scope)
    events = sorted(
        k for k in desired if k in _FLAT_EVENTS or k in _GROUPED_EVENTS
    )
    before = json.dumps(existing, sort_keys=True)
    updated = dict(existing)
    updated[ANTIGRAVITY_HOOK_KEY] = desired
    after = json.dumps(updated, sort_keys=True)
    changed = before != after or text is None
    result = AntigravityInstallResult(
        path=hooks_path,
        changed=changed,
        installed_events=events,
        guidance=[
            (
                "Antigravity reads global hooks from "
                f"{hooks_path}; restart or start a new Antigravity session "
                "to load updated hook definitions."
            ),
        ],
    )
    if not changed:
        return None, result
    return json.dumps(updated, indent=2) + "\n", result


def _plan_remove(
    text: str | None,
    hooks_path: Path,
) -> tuple[str | None, AntigravityInstallResult]:
    if text is None:
        return None, AntigravityInstallResult(path=hooks_path, changed=False)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, AntigravityInstallResult(
            path=hooks_path,
            changed=False,
            error=f"hooks.json is invalid JSON ({exc}); not modified",
        )
    if not isinstance(parsed, dict):
        return None, AntigravityInstallResult(
            path=hooks_path,
            changed=False,
            error="hooks.json is not a JSON object; not modified",
        )
    doc = cast(dict[str, object], parsed)
    if ANTIGRAVITY_HOOK_KEY not in doc:
        return None, AntigravityInstallResult(path=hooks_path, changed=False)

    removed_entry = doc.pop(ANTIGRAVITY_HOOK_KEY)
    removed_events: list[str] = []
    if isinstance(removed_entry, dict):
        removed_events = sorted(
            k
            for k in cast(dict[str, object], removed_entry)
            if k in _FLAT_EVENTS or k in _GROUPED_EVENTS
        )
    result = AntigravityInstallResult(
        path=hooks_path,
        changed=True,
        installed_events=removed_events,
    )
    return json.dumps(doc, indent=2) + "\n", result


def _error_result_factory(hooks_path: Path) -> Callable[[str], AntigravityInstallResult]:
    def _on_error(msg: str) -> AntigravityInstallResult:
        return AntigravityInstallResult(
            path=hooks_path, changed=False, error=msg,
        )
    return _on_error


def install_antigravity_hooks(
    hooks_path: Path,
    *,
    scope: SettingsScope = "user",
    force: bool = False,
) -> AntigravityInstallResult:
    """Install the ``aelfrice`` named hook into ``hooks_path``, merge-aware."""
    sym_err = _symlink_error(hooks_path)
    if sym_err is not None:
        return AntigravityInstallResult(
            path=hooks_path, changed=False, error=sym_err,
        )
    return commit_hooks_json_transaction(
        hooks_path,
        lambda text: _plan_install(text, scope, force, hooks_path),
        _error_result_factory(hooks_path),
    )


def remove_antigravity_hooks(hooks_path: Path) -> AntigravityInstallResult:
    """Remove the ``aelfrice`` named hook from ``hooks_path``, preserving others."""
    sym_err = _symlink_error(hooks_path)
    if sym_err is not None:
        return AntigravityInstallResult(
            path=hooks_path, changed=False, error=sym_err,
        )
    if not hooks_path.is_file():
        return AntigravityInstallResult(path=hooks_path, changed=False)
    return commit_hooks_json_transaction(
        hooks_path,
        lambda text: _plan_remove(text, hooks_path),
        _error_result_factory(hooks_path),
    )


# --- Antigravity skills (<antigravity_home>/skills/aelf-<name>/SKILL.md) ---


def _yaml_scalar(value: str) -> str:
    """Render a single-line YAML scalar safely without external dependencies."""
    needs_quotes = (
        not value
        or ": " in value
        or value.endswith(":")
        or value[0] in ("'", '"', "{", "[", ">", "|", "*", "&", "!", "%", "@", "`", "#", "-", "?")
    )
    if needs_quotes:
        return json.dumps(value)
    return value


def antigravity_skill_from_slash(filename: str, text: str) -> tuple[str, str]:
    """Transform one slash-command markdown file into ``(skill_name, SKILL.md)``."""
    front, body = parse_slash_frontmatter(text)
    raw_name = front.get("name") or (_SKILL_PREFIX + filename.removesuffix(".md"))
    skill_name = raw_name.replace(":", "-")
    slash_name = raw_name
    description = front.get("description", "")
    if skill_name == "aelf-setup":
        description = _SETUP_DESCRIPTION_OVERRIDE

    adapter: list[str] = [
        f"<!-- {_SKILL_MARKER}: auto-generated from "
        f"src/aelfrice/slash_commands/{filename}. Edit the source file, "
        "not this copy. -->",
        "",
        f"This is the Antigravity skill port of the `/{slash_name}` command "
        f"(`{skill_name}`).",
    ]
    hint = front.get("argument-hint")
    if hint:
        adapter.append(f"Arguments: {hint}")
    if "$ARGUMENTS" in body:
        adapter.append(
            "Where the steps below reference `$ARGUMENTS`, substitute the "
            "arguments the user provided (their query and/or flags)."
        )
    if "Task" in body and ("subagent" in body or "Task tool" in body or "Task subagent" in body):
        adapter.append(
            "Where the steps mention the host's `Task` tool / subagents, "
            "use Antigravity's `invoke_subagent` tool to fan out the "
            "equivalent work; the dispatch logic and CLI calls are unchanged."
        )
    if "low-cost model" in body:
        adapter.append(
            "Where the steps mention the host's low-cost model, pass "
            '`Model="flash"` to `invoke_subagent` (do not use `flash_lite`).'
        )
    if skill_name in _HOST_MANAGEMENT_SKILLS:
        adapter.append(_HOST_MANAGEMENT_NOTE)
    adapter.append(
        "Run each `aelf ...` command with `run_command` and show its "
        "output to the user. Invoke `aelf` directly, exactly as written."
    )

    lines = [
        "---",
        f"name: {skill_name}",
        f"description: {_yaml_scalar(description)}",
        "---",
        *adapter,
        "",
        direct_cli_invocations(body.rstrip("\n")),
        "",
    ]
    return skill_name, "\n".join(lines)


def _bundled_antigravity_skills() -> dict[str, str]:
    result: dict[str, str] = {}
    for filename, text in bundled_slash_files().items():
        skill_name, skill_text = antigravity_skill_from_slash(filename, text)
        result[skill_name] = skill_text
    return result


def _is_owned_skill_dir(skill_dir: Path) -> bool:
    if (
        not skill_dir.name.startswith(_SKILL_PREFIX)
        or skill_dir.is_symlink()
        or not skill_dir.is_dir()
    ):
        return False
    skill_md = skill_dir / _SKILL_FILENAME
    if skill_md.is_symlink() or not skill_md.is_file():
        return False
    try:
        return _SKILL_MARKER in skill_md.read_text(encoding="utf-8")
    except OSError:
        return False


@dataclass(frozen=True)
class AntigravitySkillsResult:
    """Outcome of install/uninstall of Antigravity ``aelf-*`` skills."""

    dest_dir: Path
    written: tuple[str, ...] = ()
    already: tuple[str, ...] = ()
    pruned: tuple[str, ...] = ()
    skipped: tuple[str, ...] = ()
    failed: tuple[str, ...] = ()


def _orphan_skill_dirs(target: Path, bundle: dict[str, str]) -> list[Path]:
    return [
        child
        for child in sorted(target.glob(f"{_SKILL_PREFIX}*"))
        if child.name not in bundle and _is_owned_skill_dir(child)
    ]


def onboard_antigravity_skill_installed(dest_dir: Path | None = None) -> bool:
    target = (
        dest_dir if dest_dir is not None else resolve_antigravity_skills_dir()
    )
    try:
        return _is_owned_skill_dir(target / f"{_SKILL_PREFIX}onboard")
    except (OSError, ValueError):
        return False


def install_antigravity_skills(
    dest_dir: Path | None = None,
) -> AntigravitySkillsResult:
    """Write every bundled slash command as an Antigravity skill."""
    target = (
        dest_dir if dest_dir is not None else resolve_antigravity_skills_dir()
    )
    if target.is_symlink() or target.parent.is_symlink():
        return AntigravitySkillsResult(
            dest_dir=target,
            failed=(f"{target}: refusing symlinked skills directory",),
        )
    bundle = _bundled_antigravity_skills()

    written: list[str] = []
    already: list[str] = []
    pruned: list[str] = []
    skipped: list[str] = []
    failed: list[str] = []

    target.mkdir(parents=True, exist_ok=True)

    for skill_name, text in sorted(bundle.items()):
        skill_dir = target / skill_name
        dest_file = skill_dir / _SKILL_FILENAME
        if skill_dir.is_symlink() or dest_file.is_symlink():
            skipped.append(skill_name)
            continue
        if dest_file.is_file():
            try:
                if dest_file.read_text(encoding="utf-8") == text:
                    already.append(skill_name)
                    continue
            except OSError:
                # Treat unreadable existing SKILL.md files as non-matching so ownership checks run.
                pass
            if not _is_owned_skill_dir(skill_dir):
                skipped.append(skill_name)
                continue
        skill_dir.mkdir(parents=True, exist_ok=True)
        encoded = text.encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(
            prefix=_SKILL_FILENAME + ".", suffix=".tmp", dir=str(skill_dir),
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
        written.append(skill_name)

    for child in _orphan_skill_dirs(target, bundle):
        remove_owned_skill_dir(child, pruned, failed)

    return AntigravitySkillsResult(
        dest_dir=target,
        written=tuple(written),
        already=tuple(already),
        pruned=tuple(pruned),
        skipped=tuple(skipped),
        failed=tuple(failed),
    )


def remove_antigravity_skills(
    dest_dir: Path | None = None,
) -> AntigravitySkillsResult:
    """Remove all marker-carrying ``aelf-*`` Antigravity skills."""
    target = (
        dest_dir if dest_dir is not None else resolve_antigravity_skills_dir()
    )
    if target.is_symlink() or target.parent.is_symlink():
        return AntigravitySkillsResult(
            dest_dir=target,
            failed=(f"{target}: refusing symlinked skills directory",),
        )
    pruned: list[str] = []
    failed: list[str] = []
    if target.is_dir():
        for child in sorted(target.glob(f"{_SKILL_PREFIX}*")):
            if _is_owned_skill_dir(child):
                remove_owned_skill_dir(child, pruned, failed)
    return AntigravitySkillsResult(
        dest_dir=target,
        pruned=tuple(pruned),
        failed=tuple(failed),
    )


def count_installed_antigravity_skills(dest_dir: Path | None = None) -> int:
    target = (
        dest_dir if dest_dir is not None else resolve_antigravity_skills_dir()
    )
    if target.is_symlink() or not target.is_dir():
        return 0
    return sum(
        1 for child in target.glob(f"{_SKILL_PREFIX}*")
        if _is_owned_skill_dir(child)
    )


def modified_antigravity_skills(dest_dir: Path | None = None) -> list[str]:
    target = (
        dest_dir if dest_dir is not None else resolve_antigravity_skills_dir()
    )
    if target.is_symlink() or not target.is_dir():
        return []
    modified: list[str] = []
    for skill_name, expected in sorted(_bundled_antigravity_skills().items()):
        skill_dir = target / skill_name
        if not _is_owned_skill_dir(skill_dir):
            continue
        try:
            actual = (skill_dir / _SKILL_FILENAME).read_text(encoding="utf-8")
        except OSError:
            modified.append(skill_name)
            continue
        if actual != expected:
            modified.append(skill_name)
    return modified


def orphaned_antigravity_skills(dest_dir: Path | None = None) -> list[str]:
    target = (
        dest_dir if dest_dir is not None else resolve_antigravity_skills_dir()
    )
    if target.is_symlink() or not target.is_dir():
        return []
    return [
        child.name
        for child in _orphan_skill_dirs(target, _bundled_antigravity_skills())
    ]


# --- doctor_antigravity ---------------------------------------------------


@dataclass
class AntigravityDoctorReport:
    """Structured result of the Antigravity host scan."""

    antigravity_dir_present: bool
    antigravity_dir: Path | None = None
    hooks_file_present: bool = False
    hooks_file_valid: bool = False
    hooks_file_symlink: bool = False
    parse_error: str | None = None
    hook_enabled: bool | None = None
    owned_handler_count: int = 0
    missing_events: list[str] = field(default_factory=list[str])
    missing_handlers: list[str] = field(default_factory=list[str])
    stale_commands: list[str] = field(default_factory=list[str])
    unquoted_commands: list[str] = field(default_factory=list[str])
    warnings: list[str] = field(default_factory=list[str])

    def tampering(self) -> list[str]:
        reasons: list[str] = []
        if self.hooks_file_symlink:
            reasons.append("hooks.json is a symlink (refused)")
        if not self.owned_handler_count:
            return reasons
        if self.stale_commands:
            reasons.append(
                "hook command(s) configured but not present on disk: "
                + ", ".join(self.stale_commands),
            )
        if self.unquoted_commands:
            reasons.append(
                "hook command(s) have unquoted spaces and will be split by a shell: "
                + ", ".join(self.unquoted_commands),
            )
        if self.missing_events:
            reasons.append(
                "aelfrice hooks are partially installed; missing events: "
                + ", ".join(self.missing_events),
            )
        if self.missing_handlers:
            reasons.append(
                "aelfrice handlers are missing from events that are "
                "otherwise installed: " + ", ".join(self.missing_handlers),
            )
        if self.hook_enabled is False:
            reasons.append(
                f"aelfrice hooks are disabled (`{ANTIGRAVITY_HOOK_KEY}.enabled = false`)"
            )
        return reasons


def _expected_keys_for_event(
    desired: dict[str, object], *, windows: bool | None = None,
) -> dict[str, set[str]]:
    expected: dict[str, set[str]] = {}
    for event, val in desired.items():
        if event == "enabled":
            continue
        keys: set[str] = set()
        if event in _FLAT_EVENTS and isinstance(val, list):
            for h in cast(list[object], val):
                if isinstance(h, dict):
                    cmd = cast(dict[str, object], h).get("command")
                    if isinstance(cmd, str):
                        keys.add(
                            _owned_command_key(cmd, windows=windows)
                            or command_launcher_key(cmd, windows=windows)
                        )
        elif event in _GROUPED_EVENTS and isinstance(val, list):
            for group in cast(list[object], val):
                if not isinstance(group, dict):
                    continue
                handlers = cast(dict[str, object], group).get("hooks")
                if not isinstance(handlers, list):
                    continue
                for h in cast(list[object], handlers):
                    if isinstance(h, dict):
                        cmd = cast(dict[str, object], h).get("command")
                        if isinstance(cmd, str):
                            keys.add(
                                _owned_command_key(cmd, windows=windows)
                                or command_launcher_key(cmd, windows=windows)
                            )
        expected[event] = keys
    return expected


def doctor_antigravity(
    ag_dir: Path | None = None, *, windows: bool | None = None,
) -> AntigravityDoctorReport:
    """Scan the Antigravity host configuration. Read-only."""
    adir = ag_dir if ag_dir is not None else resolve_antigravity_home()
    if adir.is_symlink():
        report = AntigravityDoctorReport(
            antigravity_dir_present=False, antigravity_dir=adir,
        )
        report.warnings.append(f"{adir} is a symlink (refused)")
        return report
    report = AntigravityDoctorReport(
        antigravity_dir_present=adir.is_dir(), antigravity_dir=adir,
    )
    if not report.antigravity_dir_present:
        report.warnings.append(f"{adir} not found — Antigravity not configured?")
        return report

    hooks_path = antigravity_hooks_path(adir)
    if hooks_path.is_symlink():
        report.hooks_file_present = True
        report.hooks_file_symlink = True
        report.warnings.append(f"{hooks_path} is a symlink (refused)")
        return report

    report.hooks_file_present = hooks_path.is_file()
    aelf_entry: dict[str, object] = {}
    if report.hooks_file_present:
        try:
            parsed = json.loads(hooks_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                report.hooks_file_valid = True
                obj = cast(dict[str, object], parsed).get(ANTIGRAVITY_HOOK_KEY)
                if isinstance(obj, dict):
                    aelf_entry = cast(dict[str, object], obj)
            else:
                report.parse_error = "top-level JSON is not an object"
        except (json.JSONDecodeError, OSError) as exc:
            report.parse_error = str(exc)
        if not report.hooks_file_valid:
            report.warnings.append(
                f"{hooks_path} is unreadable as hooks config "
                f"({report.parse_error}); Antigravity will ignore or reject it",
            )

    if aelf_entry:
        enabled_val = aelf_entry.get("enabled")
        report.hook_enabled = True if enabled_val is None else (enabled_val is True)
        if report.hook_enabled is False:
            report.warnings.append(
                f"{ANTIGRAVITY_HOOK_KEY}.enabled is false in {hooks_path}"
            )

    desired = desired_antigravity_hooks()
    expected_keys = _expected_keys_for_event(desired, windows=windows)
    expected_events = set(expected_keys.keys())
    covered: set[str] = set()
    found_keys: dict[str, set[str]] = {}

    def _scan_handler(event: str, handler: object) -> None:
        if not _handler_is_owned(handler, windows=windows):
            return
        covered.add(event)
        report.owned_handler_count += 1
        cmd = cast(dict[str, object], handler).get("command")
        if isinstance(cmd, str):
            found_keys.setdefault(event, set()).add(
                _owned_command_key(cmd, windows=windows)
                or command_launcher_key(cmd, windows=windows)
            )
            if is_unquoted_spaced_command(cmd, windows=windows):
                if cmd not in report.unquoted_commands:
                    report.unquoted_commands.append(cmd)
            else:
                exe = Path(program_token(cmd, windows=windows))
                if (
                    exe.is_absolute()
                    and not program_exists(cmd, windows=windows)
                    and cmd not in report.stale_commands
                ):
                    report.stale_commands.append(cmd)

    for event in expected_events:
        raw_val = aelf_entry.get(event)
        if not isinstance(raw_val, list):
            continue
        if event in _FLAT_EVENTS:
            for h in cast(list[object], raw_val):
                _scan_handler(event, h)
        elif event in _GROUPED_EVENTS:
            for group in cast(list[object], raw_val):
                if not isinstance(group, dict):
                    continue
                handlers = cast(dict[str, object], group).get("hooks")
                if not isinstance(handlers, list):
                    continue
                for h in cast(list[object], handlers):
                    _scan_handler(event, h)

    report.missing_events = sorted(expected_events - covered)
    report.missing_handlers = sorted(
        f"{event}:{key}"
        for event in sorted(expected_keys)
        if event in covered
        for key in sorted(expected_keys[event] - found_keys.get(event, set()))
    )
    for cmd in report.stale_commands:
        report.warnings.append(f"hook command not found on disk: {cmd}")
    for cmd in report.unquoted_commands:
        report.warnings.append(
            f"hook command has unquoted spaces (shell will split it): {cmd} "
            "— re-run `aelf setup --host antigravity`",
        )
    if report.missing_events:
        if report.owned_handler_count:
            report.warnings.append(
                "aelfrice hook coverage incomplete; missing events: "
                + ", ".join(report.missing_events),
            )
        elif report.hooks_file_present and report.hooks_file_valid:
            report.warnings.append(
                "no aelfrice hook handlers recognised in "
                f"{hooks_path}; expected events are all missing "
                "(run `aelf setup --host antigravity`)",
            )
        elif not report.hooks_file_present:
            report.warnings.append(
                f"{hooks_path} does not exist; no aelfrice hooks are "
                "installed for the Antigravity host "
                "(run `aelf setup --host antigravity`)",
            )
    return report


__all__ = [
    "ANTIGRAVITY_CLI_SETTINGS_ENV",
    "ANTIGRAVITY_CLI_SETTINGS_PARTS",
    "ANTIGRAVITY_DEFAULT_PARTS",
    "ANTIGRAVITY_HOOKS_FILENAME",
    "ANTIGRAVITY_HOOK_KEY",
    "ANTIGRAVITY_HOME_ENV",
    "ANTIGRAVITY_PRE_TOOL_MATCHER",
    "ANTIGRAVITY_SKILLS_DIRNAME",
    "ANTIGRAVITY_STATUSLINE_COMMAND",
    "ANTIGRAVITY_STATUSLINE_SUFFIX",
    "ANTIGRAVITY_SUBAGENT_MATCHER",
    "AntigravityDoctorReport",
    "AntigravityHomeError",
    "AntigravityInstallResult",
    "AntigravitySkillsResult",
    "antigravity_cli_settings_path",
    "antigravity_hooks_path",
    "antigravity_skill_from_slash",
    "claude_host_has_aelfrice_hooks",
    "count_installed_antigravity_skills",
    "desired_antigravity_hooks",
    "doctor_antigravity",
    "install_antigravity_hooks",
    "install_antigravity_skills",
    "modified_antigravity_skills",
    "onboard_antigravity_skill_installed",
    "orphaned_antigravity_skills",
    "remove_antigravity_hooks",
    "remove_antigravity_skills",
    "resolve_antigravity_home",
    "resolve_antigravity_skills_dir",
]
