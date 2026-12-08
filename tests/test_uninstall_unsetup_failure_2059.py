"""Tests for #2059: `aelf uninstall` must propagate `_cmd_unsetup` failure."""
from __future__ import annotations

import io
from pathlib import Path

import pytest

from aelfrice import auto_install, cli, setup as setup_mod


def _isolate_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("AELFRICE_DB", str(tmp_path / "memory.db"))
    monkeypatch.setenv("AELFRICE_USER_DB", str(tmp_path / "user" / "memory.db"))
    monkeypatch.setenv("AELFRICE_TRANSCRIPTS_DIR", str(tmp_path / "transcripts"))
    monkeypatch.setenv("AELFRICE_NO_AUTO_INSTALL", "1")
    monkeypatch.setenv("AELF_NO_UPDATE_CHECK", "1")
    monkeypatch.setattr(auto_install, "AELFRICE_DOTDIR", home / ".aelfrice")
    monkeypatch.setattr(
        auto_install, "STAMP_PATH", home / ".aelfrice" / "installed-manifest-version",
    )
    monkeypatch.setattr(
        auto_install, "OPT_OUT_PATH", home / ".aelfrice" / "opt-out-hooks.json",
    )
    monkeypatch.setattr(setup_mod, "USER_SETTINGS_PATH", home / ".claude" / "settings.json")
    monkeypatch.setattr(
        setup_mod, "SLASH_COMMANDS_DIR_DEFAULT", home / ".claude" / "commands" / "aelf",
    )
    return home


def test_uninstall_codex_exits_nonzero_and_does_not_claim_cleanup_on_corrupt_hooks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    home = _isolate_home(tmp_path, monkeypatch)
    codex_dir = home / ".codex"
    codex_dir.mkdir(parents=True)
    (codex_dir / "hooks.json").write_text("{ not valid json", encoding="utf-8")
    monkeypatch.setenv("CODEX_HOME", str(codex_dir))

    buf = io.StringIO()
    rc = cli.main(["uninstall", "--keep-db", "--host", "codex"], out=buf)
    stdout = buf.getvalue()
    stderr = capsys.readouterr().err

    assert rc != 0
    assert "invalid JSON" in stderr
    assert "hook cleanup ran on the codex host" not in stdout
    assert "hook cleanup failed on the codex host" in stdout


def test_uninstall_claude_exits_nonzero_and_does_not_claim_cleanup_on_corrupt_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    home = _isolate_home(tmp_path, monkeypatch)
    claude_dir = home / ".claude"
    claude_dir.mkdir(parents=True)
    user_settings = claude_dir / "settings.json"
    user_settings.write_text("{ not valid json", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    buf = io.StringIO()
    rc = cli.main(["uninstall", "--keep-db"], out=buf)
    stdout = buf.getvalue()
    stderr = capsys.readouterr().err

    assert rc != 0
    assert "unsetup failed:" in stderr
    assert f"hook cleanup ran on: {user_settings}" not in stdout
    assert f"hook cleanup failed on: {user_settings}" in stdout


def test_uninstall_claude_partial_failure_lists_only_succeeded_targets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    home = _isolate_home(tmp_path, monkeypatch)
    (home / ".claude").mkdir(parents=True)
    user_settings = home / ".claude" / "settings.json"
    user_settings.write_text("{}", encoding="utf-8")

    project = tmp_path / "proj"
    (project / ".claude").mkdir(parents=True)
    project_settings = project / ".claude" / "settings.json"
    project_settings.write_text("{ not valid json", encoding="utf-8")
    monkeypatch.chdir(project)

    buf = io.StringIO()
    rc = cli.main(["uninstall", "--keep-db"], out=buf)
    stdout = buf.getvalue()
    _ = capsys.readouterr()

    assert rc != 0
    assert f"hook cleanup ran on: {user_settings}" in stdout
    assert f"hook cleanup failed on: {project_settings}" in stdout
