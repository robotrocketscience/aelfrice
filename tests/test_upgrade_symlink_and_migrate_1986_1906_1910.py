"""Tests for #1986 (off-PATH/quoted uv), #1906 (symlinked settings), and #1910 (--migrate-to-uv)."""
from __future__ import annotations

import io
import json
import os
import shlex
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from aelfrice import cli as cli_mod
from aelfrice import lifecycle
from aelfrice import setup as setup_mod
from aelfrice.lifecycle import MigrationResult, UpdateStatus


@pytest.mark.timeout(30)
def test_upgrade_cmd_finds_uv_off_path_quotes_spaces_and_errors_when_missing_1986(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    spaced_dir = tmp_path / "first last" / "bin"
    spaced_dir.mkdir(parents=True)
    marker = tmp_path / "uv_called.txt"
    uv_bin = spaced_dir / "uv"
    uv_bin.write_text(
        f"#!/bin/sh\nprintf '%s\\n' \"$*\" >> {shlex.quote(str(marker))}\n",
        encoding="utf-8",
    )
    uv_bin.chmod(0o755)

    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    monkeypatch.setattr(lifecycle, "_uv_candidate_paths", lambda: [uv_bin])
    monkeypatch.setattr(lifecycle, "_is_uv_tool_install", lambda: True)
    monkeypatch.setattr(lifecycle, "_is_windows", lambda: False)

    advice = lifecycle.upgrade_advice()
    assert advice.uv_available is True
    assert advice.context == "uv_tool"
    assert advice.command == f"{shlex.quote(str(uv_bin))} tool upgrade aelfrice"

    # Windows hosts run via Git Bash: verify forward slashes inside quotes.
    monkeypatch.setattr(lifecycle, "_is_windows", lambda: True)
    win_tok = lifecycle._format_uv_command_token(  # pyright: ignore[reportPrivateUsage]
        Path("C:\\Users\\first last\\Scripts\\uv.exe")
    )
    assert "\\" not in win_tok
    assert "/" in win_tok
    assert shlex.split(win_tok) == ["C:/Users/first last/Scripts/uv.exe"]

    monkeypatch.setattr(lifecycle, "_is_windows", lambda: False)
    monkeypatch.setattr(cli_mod, "_update_check_disabled", lambda: False)
    monkeypatch.setattr(
        cli_mod,
        "check_for_update",
        lambda: UpdateStatus(
            installed="1.0.0",
            latest="9.9.9",
            update_available=True,
            checked=1.0,
        ),
    )
    monkeypatch.setattr(cli_mod, "detect_reachable_installs", lambda: [])

    out = io.StringIO()
    rc = cli_mod.main(argv=["upgrade-cmd"], out=out)
    assert rc == 0
    run_lines = [ln for ln in out.getvalue().splitlines() if ln.startswith("run: ")]
    assert len(run_lines) == 1
    cmd = run_lines[0].removeprefix("run: ")
    if os.name == "posix":
        subprocess.run(["/bin/sh", "-c", cmd], check=True, timeout=15)
        assert marker.read_text(encoding="utf-8").strip() == "tool upgrade aelfrice"

    # Missing uv everywhere -> non-zero exit with stderr message and no `run:` line.
    monkeypatch.setattr(lifecycle, "_uv_candidate_paths", lambda: [])
    out_missing = io.StringIO()
    rc_missing = cli_mod.main(argv=["upgrade-cmd"], out=out_missing)
    captured = capsys.readouterr()
    assert rc_missing == 1
    assert "run:" not in out_missing.getvalue()
    assert "uv" in captured.err.lower()


def test_setup_preserves_symlinked_settings_and_mode_1906(tmp_path: Path) -> None:
    dotfiles = tmp_path / "dotfiles"
    dotfiles.mkdir()
    target = dotfiles / "claude-settings.json"
    target.write_text(json.dumps({"theme": "dark", "hooks": {}}) + "\n", encoding="utf-8")
    target.chmod(0o644)

    claude_dir = tmp_path / ".claude"
    claude_dir.mkdir()
    symlink = claude_dir / "settings.json"
    symlink.symlink_to(target)

    updated = {"theme": "dark", "hooks": {"Stop": [{"hooks": [{"type": "command", "command": "aelf-stop"}]}]}}
    setup_mod._write_settings_file(symlink, updated)  # pyright: ignore[reportPrivateUsage]

    assert symlink.is_symlink()
    assert os.path.realpath(symlink) == os.path.realpath(target)
    written = json.loads(target.read_text(encoding="utf-8"))
    assert written == updated
    if os.name == "posix":
        assert stat.S_IMODE(target.stat().st_mode) == 0o644


def test_setup_does_not_migrate_to_uv_unless_flag_passed_1910(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("AELFRICE_DB", str(tmp_path / "brain.db"))
    monkeypatch.setenv("AELF_NO_UPDATE_CHECK", "1")
    monkeypatch.setenv("AELFRICE_NO_AUTO_INSTALL", "1")

    repo = tmp_path / "repo"
    repo.mkdir()
    calls = 0

    def record_migration() -> MigrationResult:
        nonlocal calls
        calls += 1
        return MigrationResult(False, False, "already on uv tool")

    monkeypatch.setattr(cli_mod, "maybe_migrate_to_uv", record_migration)
    monkeypatch.setattr(cli_mod, "_setup_commit_ingest_git_hook", lambda *a, **k: None)
    monkeypatch.setattr(cli_mod, "_maybe_reconcile_claude_memory_at_setup", lambda: None)

    common = [
        "setup",
        "--scope",
        "project",
        "--project-root",
        str(repo),
        "--no-statusline",
    ]
    out1 = io.StringIO()
    assert cli_mod.main(argv=common, out=out1) == 0
    assert calls == 0

    out2 = io.StringIO()
    assert cli_mod.main(argv=[*common, "--migrate-to-uv"], out=out2) == 0
    assert calls == 1
