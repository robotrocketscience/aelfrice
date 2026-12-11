"""Tests for #1915: mirror opt-out persistence, malformed settings refusal, and uninstall cleanup."""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from aelfrice.auto_install import maybe_install_manifest
from aelfrice.setup import CLAUDE_MEMORY_MIRROR_SCRIPT_NAME


def _sandbox_env(tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    """Build isolated HOME/AELFRICE_DOTDIR/AELFRICE_DB env and clean cwd."""
    home = tmp_path / "home"
    work = tmp_path / "work"
    (home / ".claude").mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["HOME"] = str(home)
    env["AELFRICE_DOTDIR"] = str(home / ".aelfrice")
    env["AELFRICE_DB"] = str(home / "memory.db")
    env["AELFRICE_NO_AUTO_INSTALL"] = "1"
    env["AELF_NO_UPDATE_CHECK"] = "1"
    env["AELF_NO_GIT_HOOK_INSTALL"] = "1"
    return home, work, env


def _run_cli(
    args: list[str], *, cwd: Path, env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from aelfrice.cli import main; sys.exit(main(sys.argv[1:]))",
            *args,
        ],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=25,
    )


def _installed_commands(settings: dict[str, object]) -> list[str]:
    commands: list[str] = []
    hooks = settings.get("hooks")
    if not isinstance(hooks, dict):
        return commands
    for event_entries in hooks.values():
        if not isinstance(event_entries, list):
            continue
        for entry in event_entries:
            if not isinstance(entry, dict):
                continue
            inner = entry.get("hooks")
            if not isinstance(inner, list):
                continue
            for item in inner:
                if isinstance(item, dict) and isinstance(item.get("command"), str):
                    commands.append(item["command"])
    return commands


@pytest.mark.timeout(30)
def test_no_claude_memory_mirror_optout_persists_across_auto_install_1915(
    tmp_path: Path,
) -> None:
    """`--no-claude-memory-mirror` writes opt-out so auto-install does not re-add it."""
    home, work, env = _sandbox_env(tmp_path)
    settings_path = home / ".claude" / "settings.json"
    dotdir = home / ".aelfrice"
    opt_out_path = dotdir / "opt-out-hooks.json"
    stamp_path = dotdir / "installed-manifest-version"

    res = _run_cli(["setup", "--no-claude-memory-mirror"], cwd=work, env=env)
    assert res.returncode == 0, res.stderr

    opt_outs = json.loads(opt_out_path.read_text(encoding="utf-8"))
    assert "claude_memory_mirror" in opt_outs.get("opt_out", [])
    cmds = _installed_commands(json.loads(settings_path.read_text(encoding="utf-8")))
    assert not any(CLAUDE_MEMORY_MIRROR_SCRIPT_NAME in c for c in cmds)

    # Simulate auto-install on a newer release: the opted-out mirror must stay absent.
    auto_res = maybe_install_manifest(
        installed_version="99.0.0",
        settings_path=settings_path,
        stamp_path=stamp_path,
        opt_out_path=opt_out_path,
    )
    assert auto_res.ran is True
    assert "claude_memory_mirror" in auto_res.opted_out
    cmds_after = _installed_commands(
        json.loads(settings_path.read_text(encoding="utf-8"))
    )
    assert not any(CLAUDE_MEMORY_MIRROR_SCRIPT_NAME in c for c in cmds_after)

    # Re-running setup without --no-claude-memory-mirror rescinds the opt-out.
    res_enable = _run_cli(["setup"], cwd=work, env=env)
    assert res_enable.returncode == 0, res_enable.stderr
    assert (
        not opt_out_path.exists()
        or "claude_memory_mirror"
        not in json.loads(opt_out_path.read_text(encoding="utf-8")).get("opt_out", [])
    )
    cmds_enabled = _installed_commands(
        json.loads(settings_path.read_text(encoding="utf-8"))
    )
    assert any(CLAUDE_MEMORY_MIRROR_SCRIPT_NAME in c for c in cmds_enabled)


@pytest.mark.timeout(30)
@pytest.mark.parametrize("bad_content", ['{ "hooks": {},, }', "[]"])
def test_malformed_or_array_settings_rejected_cleanly_without_side_effects_1915(
    tmp_path: Path, bad_content: str
) -> None:
    """Malformed or array settings.json prints a single-line error, exits 1, no lock/dotdir."""
    home, work, env = _sandbox_env(tmp_path)
    settings_path = home / ".claude" / "settings.json"
    settings_path.write_text(bad_content, encoding="utf-8")

    res = _run_cli(["setup"], cwd=work, env=env)
    assert res.returncode == 1
    assert "Traceback" not in res.stderr
    lines = [line for line in res.stderr.splitlines() if line.strip()]
    assert len(lines) == 1
    assert str(settings_path) in lines[0]
    assert not (home / ".claude" / "settings.json.lock").exists()
    assert not (home / ".aelfrice").exists()


@pytest.mark.timeout(30)
def test_uninstall_prunes_empty_hooks_and_removes_lock_file_1915(
    tmp_path: Path,
) -> None:
    """`aelf uninstall --keep-db` removes empty hook arrays, empty hooks key, and .lock."""
    home, work, env = _sandbox_env(tmp_path)
    settings_path = home / ".claude" / "settings.json"
    settings_path.write_text('{"theme": "dark"}\n', encoding="utf-8")
    os.chmod(settings_path, 0o600)

    res_setup = _run_cli(["setup"], cwd=work, env=env)
    assert res_setup.returncode == 0, res_setup.stderr
    assert (home / ".claude" / "settings.json.lock").exists()

    res_uninstall = _run_cli(["uninstall", "--keep-db"], cwd=work, env=env)
    assert res_uninstall.returncode == 0, res_uninstall.stderr

    after = json.loads(settings_path.read_text(encoding="utf-8"))
    assert after == {"theme": "dark"}
    assert not (home / ".claude" / "settings.json.lock").exists()


@pytest.mark.timeout(30)
def test_setup_preserves_settings_file_mode_1915(tmp_path: Path) -> None:
    """`aelf setup` keeps the pre-existing file mode (e.g. 0600) on settings.json."""
    home, work, env = _sandbox_env(tmp_path)
    settings_path = home / ".claude" / "settings.json"
    settings_path.write_text('{"theme": "dark"}\n', encoding="utf-8")
    os.chmod(settings_path, 0o600)

    res = _run_cli(["setup"], cwd=work, env=env)
    assert res.returncode == 0, res.stderr
    assert stat.S_IMODE(settings_path.stat().st_mode) == 0o600
