"""Regression tests for #1935: setup, unsetup, and Codex preflight hardening."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from aelfrice.cli import _effective_scope  # pyright: ignore[reportPrivateUsage]
from aelfrice.host_codex import install_codex_hooks


def _sandbox_env(
    tmp_path: Path, *, allow_git_hooks: bool = True,
) -> tuple[Path, Path, dict[str, str]]:
    """Build isolated HOME/AELFRICE_DOTDIR/AELFRICE_DB env and clean workdir."""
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
    if allow_git_hooks:
        env.pop("AELF_NO_GIT_HOOK_INSTALL", None)
    else:
        env["AELF_NO_GIT_HOOK_INSTALL"] = "1"
    return home, work, env


def _run_git(args: list[str], *, cwd: Path, env: dict[str, str]) -> None:
    subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=25,
    )


def _run_cli(
    args: list[str], *, cwd: Path, env: dict[str, str],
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


def _require_unprivileged_posix() -> None:
    if os.name == "nt":
        pytest.skip("POSIX permission bits required")
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root bypasses POSIX chmod permissions")


@pytest.mark.timeout(30)
def test_setup_refuses_malformed_other_scope_before_mutating_1935(
    tmp_path: Path,
) -> None:
    """Other-scope settings failure rejects setup before any disk mutation (#1935)."""
    home, work, env = _sandbox_env(tmp_path, allow_git_hooks=False)
    project_settings = work / ".claude" / "settings.json"
    project_settings.parent.mkdir(parents=True, exist_ok=True)
    project_settings.write_text(
        json.dumps({"hooks": {"PostToolUse": "not-a-list"}}),
        encoding="utf-8",
    )

    proc = _run_cli(["setup", "--scope", "user"], cwd=work, env=env)

    assert proc.returncode == 1
    assert "setup failed:" in proc.stderr
    assert str(project_settings) in proc.stderr
    assert not (home / ".claude" / "settings.json").exists()
    assert not (home / ".claude" / "settings.json.lock").exists()
    assert not (home / ".aelfrice").exists()


@pytest.mark.timeout(30)
def test_setup_refuses_lone_surrogate_settings_before_mutating_1935(
    tmp_path: Path,
) -> None:
    """Settings with lone UTF-16 surrogates are rejected before any mutation (#1935)."""
    home, work, env = _sandbox_env(tmp_path, allow_git_hooks=False)
    user_settings = home / ".claude" / "settings.json"
    raw_surrogate = b'{"hooks": {}, "note": "\\ud800"}'
    user_settings.write_bytes(raw_surrogate)

    proc = _run_cli(["setup", "--scope", "user"], cwd=work, env=env)

    assert proc.returncode == 1
    assert "setup failed:" in proc.stderr
    assert str(user_settings) in proc.stderr
    assert user_settings.read_bytes() == raw_surrogate
    assert not (home / ".claude" / "settings.json.lock").exists()
    assert not (home / ".aelfrice").exists()


@pytest.mark.timeout(30)
def test_setup_and_unsetup_refuse_unwritable_git_hook_before_settings_mutation_1935(
    tmp_path: Path,
) -> None:
    """Git post-commit preflight refuses unwritable hooks dir/file atomically (#1935)."""
    _require_unprivileged_posix()
    home, work, env = _sandbox_env(tmp_path, allow_git_hooks=True)
    _run_git(["init"], cwd=work, env=env)
    hooks_dir = work / ".git" / "hooks"
    hooks_dir.mkdir(parents=True, exist_ok=True)
    user_settings = home / ".claude" / "settings.json"

    hooks_dir.chmod(0o500)
    try:
        fail_setup = _run_cli(["setup", "--scope", "user"], cwd=work, env=env)
    finally:
        hooks_dir.chmod(0o700)

    assert fail_setup.returncode == 1
    assert "setup failed:" in fail_setup.stderr
    assert not user_settings.exists()
    assert not (home / ".claude" / "settings.json.lock").exists()
    assert not (home / ".aelfrice").exists()

    ok_setup = _run_cli(["setup", "--scope", "user"], cwd=work, env=env)
    assert ok_setup.returncode == 0, ok_setup.stderr
    installed_snapshot = user_settings.read_bytes()
    post_commit = hooks_dir / "post-commit"
    assert post_commit.exists()

    hooks_dir.chmod(0o500)
    try:
        fail_unsetup = _run_cli(["unsetup", "--scope", "user"], cwd=work, env=env)
    finally:
        hooks_dir.chmod(0o700)

    assert fail_unsetup.returncode == 1
    assert "unsetup failed:" in fail_unsetup.stderr
    assert user_settings.read_bytes() == installed_snapshot
    assert post_commit.exists()

    # Now append custom body lines and make the hook file itself read-only.
    post_commit.write_text(
        post_commit.read_text(encoding="utf-8") + "echo user-hook\n",
        encoding="utf-8",
    )
    post_commit.chmod(0o500)
    try:
        fail_file_unsetup = _run_cli(["unsetup", "--scope", "user"], cwd=work, env=env)
    finally:
        post_commit.chmod(0o700)

    assert fail_file_unsetup.returncode == 1
    assert "unsetup failed:" in fail_file_unsetup.stderr
    assert user_settings.read_bytes() == installed_snapshot

    ok_unsetup = _run_cli(["unsetup", "--scope", "user"], cwd=work, env=env)
    assert ok_unsetup.returncode == 0, ok_unsetup.stderr
    assert "user-hook" in post_commit.read_text(encoding="utf-8")


@pytest.mark.timeout(30)
def test_setup_refuses_dangling_dotdir_symlink_and_partial_namespace_1935(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dangling AELFRICE_DOTDIR symlink fails before touching settings; Namespace omits project_root (#1935)."""
    home, work, env = _sandbox_env(tmp_path, allow_git_hooks=False)
    dotdir = Path(env["AELFRICE_DOTDIR"])
    dotdir.symlink_to(tmp_path / "missing-target")

    proc = _run_cli(["setup", "--scope", "user"], cwd=work, env=env)

    assert proc.returncode == 1
    assert "setup failed:" in proc.stderr
    assert not (home / ".claude" / "settings.json").exists()
    assert not (home / ".claude" / "settings.json.lock").exists()

    monkeypatch.chdir(work)
    assert _effective_scope(argparse.Namespace(scope=None)) == "user"


@pytest.mark.timeout(15)
def test_codex_hooks_transaction_refuses_fifo_and_malformed_without_lock_residue_1935(
    tmp_path: Path,
) -> None:
    """Codex transaction rejects FIFOs without blocking and leaves no lock residue on refusals (#1935)."""
    if os.name == "nt":
        pytest.skip("POSIX FIFO required")

    fifo_dir = tmp_path / "fifo"
    fifo_dir.mkdir(mode=0o700)
    fifo_path = fifo_dir / "hooks.json"
    os.mkfifo(fifo_path, 0o600)

    fifo_res = install_codex_hooks(fifo_path)
    assert fifo_res.changed is False
    assert fifo_res.error is not None
    assert "not a regular file" in fifo_res.error
    assert not (fifo_dir / "hooks.json.lock").exists()

    bad_dir = tmp_path / "bad"
    bad_dir.mkdir(mode=0o700)
    bad_path = bad_dir / "hooks.json"
    bad_path.write_text("{not-json", encoding="utf-8")

    bad_res = install_codex_hooks(bad_path)
    assert bad_res.changed is False
    assert bad_res.error is not None
    assert not (bad_dir / "hooks.json.lock").exists()

    good_dir = tmp_path / "good"
    good_dir.mkdir(mode=0o700)
    good_path = good_dir / "hooks.json"
    first = install_codex_hooks(good_path)
    assert first.error is None
    assert first.changed is True
    lock_path = good_dir / "hooks.json.lock"
    if lock_path.exists():
        lock_path.unlink()

    noop = install_codex_hooks(good_path)
    assert noop.error is None
    assert noop.changed is False
    assert not lock_path.exists()
