"""Regression tests for #1907: Codex commit ingest via the git post-commit block."""
from __future__ import annotations

import io
import json
import os
import subprocess
from pathlib import Path

import pytest

from aelfrice import auto_install, cli, host_codex, setup


def _init_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True, timeout=30)


def _sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, with_repo: bool = True,
) -> dict[str, Path]:
    home = tmp_path / "home"
    codex = home / ".codex"
    claude = home / ".claude"
    dotdir = home / ".aelfrice"
    codex.mkdir(parents=True)
    claude.mkdir(parents=True)
    dotdir.mkdir(parents=True)
    repo = tmp_path / "repo"
    if with_repo:
        _init_repo(repo)
    else:
        repo.mkdir(parents=True)

    monkeypatch.chdir(repo)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("CODEX_HOME", str(codex))
    monkeypatch.setenv("AELFRICE_DB", str(home / "memory.db"))
    monkeypatch.setenv("AELF_NO_UPDATE_CHECK", "1")
    monkeypatch.setenv("AELFRICE_NO_AUTO_INSTALL", "1")
    monkeypatch.delenv("AELF_NO_GIT_HOOK_INSTALL", raising=False)

    monkeypatch.setattr(auto_install, "AELFRICE_DOTDIR", dotdir)
    monkeypatch.setattr(auto_install, "OPT_OUT_PATH", dotdir / "opt-out-hooks.json")
    monkeypatch.setattr(auto_install, "STAMP_PATH", dotdir / "installed-manifest-version")
    monkeypatch.setattr(setup, "USER_SETTINGS_PATH", claude / "settings.json")
    monkeypatch.setattr(setup, "_slash_commands_dir_default", lambda: claude / "commands" / "aelf")
    monkeypatch.setattr(cli, "_maybe_reconcile_claude_memory_at_setup", lambda: None)
    return {
        "home": home,
        "codex": codex,
        "hooks": codex / "hooks.json",
        "claude_settings": claude / "settings.json",
        "repo": repo,
        "post_commit": repo / ".git" / "hooks" / "post-commit",
        "skills": home / ".agents" / "skills",
    }


@pytest.mark.timeout(60)
def test_codex_setup_installs_git_post_commit_and_omits_post_tool_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sb = _sandbox(tmp_path, monkeypatch)
    out = io.StringIO()
    rc = cli.main(["setup", "--host", "codex"], out)
    assert rc == 0
    doc = json.loads(sb["hooks"].read_text(encoding="utf-8"))
    assert "PostToolUse" not in doc["hooks"]
    assert sb["post_commit"].is_file()
    hook_text = sb["post_commit"].read_text(encoding="utf-8")
    assert setup.GIT_HOOK_BEGIN in hook_text
    assert "aelf-commit-ingest" in hook_text
    assert not sb["claude_settings"].exists()
    assert f"installed the commit-ingest git hook in {sb['post_commit']}" in out.getvalue()


@pytest.mark.timeout(60)
def test_codex_setup_strips_legacy_post_tool_use_and_preserves_foreign(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sb = _sandbox(tmp_path, monkeypatch)
    sb["hooks"].write_text(
        json.dumps({
            "hooks": {
                "PostToolUse": [
                    {"matcher": "Bash", "hooks": [{"type": "command", "command": "/old/bin/aelf-commit-ingest"}]},
                    {"matcher": "Write", "hooks": [{"type": "command", "command": "/usr/local/bin/lint-hook"}]},
                ],
            },
        }),
        encoding="utf-8",
    )
    out = io.StringIO()
    rc = cli.main(["setup", "--host", "codex"], out)
    assert rc == 0
    doc = json.loads(sb["hooks"].read_text(encoding="utf-8"))
    post = doc["hooks"]["PostToolUse"]
    assert len(post) == 1
    assert post[0]["hooks"][0]["command"] == "/usr/local/bin/lint-hook"

    # When only our handler was in PostToolUse, the empty event is pruned.
    sb["hooks"].write_text(
        json.dumps({
            "hooks": {
                "PostToolUse": [
                    {"matcher": "Bash", "hooks": [{"type": "command", "command": "/old/bin/aelf-commit-ingest"}]},
                ],
            },
        }),
        encoding="utf-8",
    )
    assert cli.main(["setup", "--host", "codex"], io.StringIO()) == 0
    doc2 = json.loads(sb["hooks"].read_text(encoding="utf-8"))
    assert "PostToolUse" not in doc2["hooks"]


@pytest.mark.timeout(60)
def test_codex_commit_ingest_opt_out_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sb = _sandbox(tmp_path, monkeypatch)
    rc = cli.main(["setup", "--host", "codex", "--no-commit-ingest"], io.StringIO())
    assert rc == 0
    assert sb["hooks"].is_file()
    assert not sb["post_commit"].exists()

    # Now install the git block, then unsetup with --no-commit-ingest to keep it.
    assert cli.main(["setup", "--host", "codex"], io.StringIO()) == 0
    assert sb["post_commit"].is_file()
    assert cli.main(["unsetup", "--host", "codex", "--no-commit-ingest"], io.StringIO()) == 0
    assert sb["post_commit"].is_file()
    assert setup.GIT_HOOK_BEGIN in sb["post_commit"].read_text(encoding="utf-8")


@pytest.mark.timeout(60)
def test_shared_post_commit_block_survives_until_last_host_unsets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sb = _sandbox(tmp_path, monkeypatch)
    assert cli.main(["setup", "--scope", "user"], io.StringIO()) == 0
    assert cli.main(["setup", "--host", "codex"], io.StringIO()) == 0
    assert sb["post_commit"].is_file()

    # Unsetup Codex first: Claude still has hooks, so post-commit stays.
    out_codex = io.StringIO()
    assert cli.main(["unsetup", "--host", "codex"], out_codex) == 0
    assert sb["post_commit"].is_file()
    assert setup.GIT_HOOK_BEGIN in sb["post_commit"].read_text(encoding="utf-8")
    assert "kept the commit-ingest block" in out_codex.getvalue()

    # Unsetup Claude second: now neither host has hooks, so post-commit is removed.
    assert cli.main(["unsetup", "--scope", "user"], io.StringIO()) == 0
    assert not sb["post_commit"].exists()

    # Reverse order: re-install both, unsetup Claude first, then Codex.
    assert cli.main(["setup", "--scope", "user"], io.StringIO()) == 0
    assert cli.main(["setup", "--host", "codex"], io.StringIO()) == 0
    out_claude = io.StringIO()
    assert cli.main(["unsetup", "--scope", "user"], out_claude) == 0
    assert sb["post_commit"].is_file()
    assert "kept the commit-ingest block" in out_claude.getvalue()

    assert cli.main(["unsetup", "--host", "codex"], io.StringIO()) == 0
    assert not sb["post_commit"].exists()


@pytest.mark.timeout(60)
def test_codex_doctor_flags_stale_post_tool_use_and_ignores_git_post_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sb = _sandbox(tmp_path, monkeypatch, with_repo=False)
    # No git repo (no post-commit hook), clean Codex hooks.json -> exit 0.
    assert cli.main(["setup", "--host", "codex"], io.StringIO()) == 0
    assert not sb["post_commit"].exists()
    assert cli.main(["doctor", "--host", "codex"], io.StringIO()) == 0

    # Inject a stale PostToolUse aelf-commit-ingest entry into hooks.json -> exit 1.
    doc = json.loads(sb["hooks"].read_text(encoding="utf-8"))
    doc["hooks"]["PostToolUse"] = [
        {"matcher": "Bash", "hooks": [{"type": "command", "command": "/usr/local/bin/aelf-commit-ingest"}]},
    ]
    sb["hooks"].write_text(json.dumps(doc), encoding="utf-8")
    out = io.StringIO()
    rc = cli.main(["doctor", "--host", "codex"], out)
    assert rc == 1
    text = out.getvalue()
    assert "PostToolUse runs aelf-commit-ingest" in text
    assert "aelf setup --host codex" in text

    report = host_codex.doctor_codex(sb["codex"])
    assert report.stale_commit_ingest_handlers == ["/usr/local/bin/aelf-commit-ingest"]


@pytest.mark.timeout(60)
@pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="needs POSIX permissions and non-root",
)
def test_codex_setup_and_unsetup_preflight_git_hook_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sb = _sandbox(tmp_path, monkeypatch)
    hooks_dir = sb["post_commit"].parent
    hooks_dir.mkdir(parents=True, exist_ok=True)

    hooks_dir.chmod(0o500)
    try:
        rc = cli.main(["setup", "--host", "codex"], io.StringIO())
    finally:
        hooks_dir.chmod(0o700)
    assert rc == 1
    assert not sb["hooks"].exists()

    assert cli.main(["setup", "--host", "codex"], io.StringIO()) == 0
    before = sb["hooks"].read_bytes()

    hooks_dir.chmod(0o500)
    try:
        rc_un = cli.main(["unsetup", "--host", "codex"], io.StringIO())
    finally:
        hooks_dir.chmod(0o700)
    assert rc_un == 1
    assert sb["hooks"].read_bytes() == before
    assert sb["post_commit"].exists()
