"""Regression tests for Codex parity nits and surviving mutants (#1957)."""
# pyright: reportPrivateUsage=false
from __future__ import annotations

import argparse
import errno
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from aelfrice import (
    auto_install,
    cli,
    doctor,
    host_codex,
    launcher,
    lifecycle,
    mcp_cleanup,
    setup,
    temporal_spine,
)

_needs_sh = pytest.mark.skipif(
    os.name == "nt", reason="fake uv helper uses a POSIX sh script",
)
_needs_chmod = pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="needs POSIX permissions and a non-root user",
)


def _write_exe(path: Path, body: str = "#!/bin/sh\nexit 0\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(0o700)
    return path


def _hook_entry(command: str) -> dict[str, object]:
    return {"hooks": [{"type": "command", "command": command}]}


def _write_fake_uv(folder: Path, body: str) -> Path:
    uv = folder / "uv"
    _write_exe(uv, body)
    return uv


def _setup_claude_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    home = tmp_path / "home"
    claude = home / ".claude"
    commands = claude / "commands"
    slash = commands / "aelf"
    dotdir = home / ".aelfrice"
    dotdir.mkdir(parents=True)
    settings = claude / "settings.json"
    ledger = dotdir / "opt-out-hooks.json"

    monkeypatch.setattr(setup, "USER_SETTINGS_PATH", settings)
    monkeypatch.setattr(setup, "_slash_commands_dir_default", lambda: slash)
    monkeypatch.setattr(auto_install, "AELFRICE_DOTDIR", dotdir)
    monkeypatch.setattr(auto_install, "OPT_OUT_PATH", ledger)
    monkeypatch.setattr(auto_install, "STAMP_PATH", dotdir / "installed-manifest-version")
    monkeypatch.setattr(cli, "_maybe_reconcile_claude_memory_at_setup", lambda: None)
    def _not_ran(*_a: object, **_k: object) -> argparse.Namespace:
        return argparse.Namespace(ran=False, notes=(), reason="disabled")

    monkeypatch.setattr(mcp_cleanup, "maybe_clean_up_mcp", _not_ran)
    monkeypatch.setattr(temporal_spine, "maybe_backfill_temporal_spine", _not_ran)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("AELFRICE_DB", str(dotdir / "memory.db"))
    monkeypatch.setenv("AELF_NO_GIT_HOOK_INSTALL", "1")
    monkeypatch.setenv("AELF_NO_AUTO_INSTALL", "1")
    monkeypatch.setenv("AELF_NO_UPDATE_CHECK", "1")

    return {
        "home": home,
        "claude": claude,
        "settings": settings,
        "slash": slash,
        "dotdir": dotdir,
        "ledger": ledger,
    }


@pytest.mark.timeout(20)
def test_prune_broken_aelf_hooks_handles_overlong_path_component(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A >255-byte path component must not crash `prune_broken_aelf_hooks` (#1957)."""
    long_cmd = f"/{'a' * 260}/aelf-hook"
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps({"hooks": {"UserPromptSubmit": [_hook_entry(long_cmd)]}}),
        encoding="utf-8",
    )

    dry = doctor.prune_broken_aelf_hooks(settings, dry_run=True)
    assert dry.total_removed == 1
    assert json.loads(settings.read_text(encoding="utf-8"))["hooks"]["UserPromptSubmit"]

    applied = doctor.prune_broken_aelf_hooks(settings, dry_run=False)
    assert applied.total_removed == 1
    assert json.loads(settings.read_text(encoding="utf-8"))["hooks"]["UserPromptSubmit"] == []

    # Simulate Python 3.12/3.13 ENAMETOOLONG from Path.is_file explicitly so
    # this fails without the OSError guard even on Python 3.14.
    settings.write_text(
        json.dumps({"hooks": {"UserPromptSubmit": [_hook_entry(long_cmd)]}}),
        encoding="utf-8",
    )
    orig_is_file = Path.is_file

    def raising_is_file(self: Path) -> bool:
        if "a" * 260 in os.fspath(self):
            raise OSError(errno.ENAMETOOLONG, "File name too long", os.fspath(self))
        return orig_is_file(self)

    monkeypatch.setattr(Path, "is_file", raising_is_file)
    dry_err = doctor.prune_broken_aelf_hooks(settings, dry_run=True)
    assert dry_err.total_removed == 1


@pytest.mark.timeout(20)
def test_setup_codex_refuses_foreign_handler_with_lone_surrogate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """`aelf setup --host codex` refuses a foreign handler with a lone surrogate
    unless `--force` is passed, and `--force` drops it (#1957)."""
    hooks = tmp_path / "codex" / "hooks.json"
    hooks.parent.mkdir(parents=True)
    raw = b'{"hooks": {"UserPromptSubmit": [{"hooks": [{"type": "command", "command": "echo \\ud800"}]}]}}'
    hooks.write_bytes(raw)

    args = argparse.Namespace(
        host="codex", force=False, status_message=None, codex_skills=False,
    )
    assert cli._cmd_setup_codex(args, io.StringIO(), hooks_path=hooks) == 1  # noqa: SLF001
    err = capsys.readouterr().err
    assert "holds a lone UTF-16 surrogate escape" in err
    assert hooks.read_bytes() == raw

    args.force = True
    assert cli._cmd_setup_codex(args, io.StringIO(), hooks_path=hooks) == 0  # noqa: SLF001
    written = hooks.read_text(encoding="utf-8")
    assert "\\ud800" not in written
    assert json.loads(written)["hooks"]["UserPromptSubmit"]


@pytest.mark.timeout(20)
@pytest.mark.parametrize("place", ["handler_input", "top_level"])
def test_setup_codex_refuses_hooks_json_depth_between_128_and_256(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], place: str,
) -> None:
    """`aelf setup --host codex` refuses depth 128..256 that Codex rejects unless
    `--force` replaces it, while keeping depth <= 256 under skipped keys (#1957)."""
    hooks = tmp_path / "codex" / "hooks.json"
    hooks.parent.mkdir(parents=True)
    nested_130 = "[" * 130 + "]" * 130
    if place == "handler_input":
        payload = (
            '{"hooks": {"PreToolUse": [{"matcher": "Bash", "hooks": '
            '[{"type": "mcp_tool", "server": "s", "tool": "t", '
            f'"input": {nested_130}' + "}]}]}}"
        ).encode("utf-8")
    else:
        payload = f'{{"hooks": {{}}, "x": {nested_130}}}'.encode("utf-8")
    hooks.write_bytes(payload)

    args = argparse.Namespace(
        host="codex", force=False, status_message=None, codex_skills=False,
    )
    assert cli._cmd_setup_codex(args, io.StringIO(), hooks_path=hooks) == 1  # noqa: SLF001
    err = capsys.readouterr().err
    assert "128 levels deep" in err
    assert "which Codex rejects" in err
    assert hooks.read_bytes() == payload

    args.force = True
    assert cli._cmd_setup_codex(args, io.StringIO(), hooks_path=hooks) == 0  # noqa: SLF001
    assert "x" not in json.loads(hooks.read_text(encoding="utf-8"))

    # Skipped key at depth 200 (<= 256) succeeds and preserves the skipped value.
    nested_200 = "[" * 198 + "]" * 198
    hooks.write_text(f'{{"hooks": {{"Bogus": {nested_200}}}}}', encoding="utf-8")
    args.force = False
    assert cli._cmd_setup_codex(args, io.StringIO(), hooks_path=hooks) == 0  # noqa: SLF001
    assert "Bogus" in json.loads(hooks.read_text(encoding="utf-8"))["hooks"]


@pytest.mark.timeout(20)
def test_plain_setup_allows_lone_surrogate_ledger_when_not_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plain `aelf setup` with no flags does not refuse a lone-surrogate ledger
    when it writes no ledger, and refuses when it would rewrite it (#1957)."""
    p = _setup_claude_env(tmp_path, monkeypatch)
    ledger_bytes = b'{"opt_out": ["\\ud800"], "opt_out_hosts": []}'
    p["ledger"].write_bytes(ledger_bytes)

    plain_args = cli.build_parser().parse_args(["setup", "--scope", "user"])
    assert cli._setup_input_refusal(plain_args) is None  # noqa: SLF001
    assert p["ledger"].read_bytes() == ledger_bytes

    no_stop_args = cli.build_parser().parse_args(["setup", "--scope", "user", "--no-stop"])
    refusal = cli._setup_input_refusal(no_stop_args)  # noqa: SLF001
    assert refusal is not None
    assert "holds a lone UTF-16 surrogate escape" in refusal


@pytest.mark.timeout(20)
def test_case_insensitive_predicted_program_and_path_matching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Case-variant program names and PATH entries match in prediction on
    case-insensitive filesystems (#1957)."""
    uv_bin = tmp_path / "UvBin"
    uv_bin_alt = tmp_path / "uvbin"
    other = tmp_path / "other"
    other.mkdir()
    _write_exe(other / "aelf-hook")

    def _case_insensitive(_d: Path) -> bool:
        return True

    monkeypatch.setattr(launcher, "is_case_insensitive_dir", _case_insensitive)
    # Use tail matching when dirs don't exist yet (works identically on Linux & macOS).
    assert launcher.same_path_location(uv_bin, uv_bin_alt)
    monkeypatch.setenv("PATH", f"{uv_bin_alt}{os.pathsep}{other}")
    found = launcher.which_on_path("aelf-hook", installed_in=uv_bin)
    assert found == uv_bin_alt / "aelf-hook"

    with setup.programs_installed_in(uv_bin):
        assert setup.predicted_install_folder("aelf-Hook") == uv_bin
        assert setup.predicted_program_at(uv_bin_alt / "aelf-Hook")


@pytest.mark.timeout(20)
@_needs_chmod
@_needs_sh
def test_main_setup_asks_uv_tool_dir_once_even_when_preflight_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`main(['setup', '--migrate-to-uv', ...])` asks `uv tool dir --bin` at most
    once across preflight and executor (#1957)."""
    p = _setup_claude_env(tmp_path, monkeypatch)
    uv_dir = tmp_path / "fake-uv"
    uv_dir.mkdir()
    uv_bin = tmp_path / "uv-bin"
    log_file = uv_dir / "uv.log"
    uv = _write_fake_uv(
        uv_dir,
        "#!/bin/sh\n"
        f'printf "%s\\n" "$*" >> "{log_file}"\n'
        'if [ "$1 $2 $3" = "tool dir --bin" ]; then\n'
        '  echo "$UV_TOOL_BIN_DIR"; exit 0\n'
        "fi\n"
        'if [ "$1 $2" = "tool install" ]; then\n'
        '  mkdir -p "$UV_TOOL_BIN_DIR"\n'
        '  for n in aelf aelf-hook aelf-transcript-logger aelf-pre-compact-hook '
        'aelf-commit-ingest aelf-search-tool-hook aelf-agent-context-hook '
        'aelf-session-start-hook aelf-stop-hook aelf-subagent-stop-hook aelf-pre-issue-hook '
        'aelf-claude-memory-mirror; do\n'
        '    printf "#!/bin/sh\\nexit 0\\n" > "$UV_TOOL_BIN_DIR/$n"\n'
        '    chmod 700 "$UV_TOOL_BIN_DIR/$n"\n'
        "  done\n"
        "fi\n"
        "exit 0\n",
    )
    for name in setup.PACKAGE_PROGRAM_NAMES:
        _write_exe(uv_bin / name)

    monkeypatch.setenv("UV_TOOL_BIN_DIR", str(uv_bin))
    monkeypatch.setenv("PATH", f"{uv.parent}{os.pathsep}{uv_bin}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(lifecycle, "MIGRATED_TO_UV_SENTINEL", p["dotdir"] / "migrated-to-uv")
    def _pipx_advice() -> argparse.Namespace:
        return argparse.Namespace(context="pipx")

    monkeypatch.setattr(lifecycle, "upgrade_advice", _pipx_advice)

    # Wire settings pointing to uv_bin, then remove uv_bin so settings already
    # match the post-migration state.
    assert cli.main(["setup", "--scope", "user"]) == 0
    for child in list(uv_bin.iterdir()):
        child.unlink()
    uv_bin.rmdir()
    if log_file.exists():
        log_file.unlink()

    os.chmod(p["claude"], 0o500)
    try:
        rc = cli.main(["setup", "--scope", "user", "--migrate-to-uv"], out=io.StringIO())
    finally:
        os.chmod(p["claude"], 0o700)

    assert rc == 0
    calls = log_file.read_text(encoding="utf-8").splitlines()
    assert calls.count("tool dir --bin") == 1, calls


@pytest.mark.timeout(20)
@_needs_chmod
@_needs_sh
def test_premigration_refusal_names_other_edits_and_bare_command_in_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pre-migration refusal names the bare command actually in settings.json and
    notes when other edits also change settings.json (#1957)."""
    p = _setup_claude_env(tmp_path, monkeypatch)
    uv_dir = tmp_path / "fake-uv"
    uv_dir.mkdir()
    uv_bin = tmp_path / "uv-bin"
    current = tmp_path / "current-bin"
    _write_exe(current / "aelf-hook")
    _write_fake_uv(
        uv_dir,
        "#!/bin/sh\n"
        'if [ "$1 $2 $3" = "tool dir --bin" ]; then echo "$UV_TOOL_BIN_DIR"; fi\n'
        "exit 0\n",
    )
    monkeypatch.setenv("UV_TOOL_BIN_DIR", str(uv_bin))
    monkeypatch.setenv("PATH", f"{uv_dir}{os.pathsep}{uv_bin}{os.pathsep}{current}{os.environ['PATH']}")
    monkeypatch.setattr(lifecycle, "MIGRATED_TO_UV_SENTINEL", p["dotdir"] / "migrated-to-uv")
    def _pipx_advice() -> argparse.Namespace:
        return argparse.Namespace(context="pipx")

    monkeypatch.setattr(lifecycle, "upgrade_advice", _pipx_advice)

    # Settings holds a bare `aelf-hook` and is missing `Stop` (another edit).
    p["claude"].mkdir(parents=True)
    p["settings"].write_text(
        json.dumps({"hooks": {"UserPromptSubmit": [_hook_entry("aelf-hook")]}}),
        encoding="utf-8",
    )

    args = cli.build_parser().parse_args(["setup", "--scope", "user", "--migrate-to-uv"])
    os.chmod(p["claude"], 0o500)
    try:
        refusal = cli._setup_input_refusal(args)  # noqa: SLF001
    finally:
        os.chmod(p["claude"], 0o700)

    assert refusal is not None
    assert "in addition to other edits setup would make" in refusal
    assert f": aelf-hook to {uv_bin / 'aelf-hook'}" in refusal
    assert str(current / "aelf-hook") not in refusal


@pytest.mark.timeout(20)
def test_migration_stdout_stderr_order_on_success_and_no_em_dash_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Cleared-opt-out prints to `out` before migration notice prints to stderr,
    and failed migrations print `migration failed:` without an em dash (#1957)."""
    p = _setup_claude_env(tmp_path, monkeypatch)
    events: list[tuple[str, str]] = []

    class _RecordingOut:
        def write(self, text: str) -> int:
            if text.strip():
                events.append(("out", text.strip()))
            return len(text)

        def flush(self) -> None:
            pass

    orig_stderr = sys.stderr

    class _RecordingStderr:
        def write(self, text: str) -> int:
            if text.strip():
                events.append(("err", text.strip()))
            return orig_stderr.write(text)

        def flush(self) -> None:
            orig_stderr.flush()

    p["ledger"].write_text('{"opt_out": [], "opt_out_hosts": ["claude"]}\n', encoding="utf-8")
    monkeypatch.setattr(
        cli, "maybe_migrate_to_uv",
        lambda: lifecycle.MigrationResult(True, True, "orphan pipx"),
    )
    monkeypatch.setattr(cli, "clean_dangling_shims", lambda: argparse.Namespace(removed=[]))
    def _fake_slash(*_a: object, **_k: object) -> argparse.Namespace:
        return argparse.Namespace(written=(), pruned=(), dest_dir=p["slash"])

    monkeypatch.setattr(cli, "install_slash_commands", _fake_slash)
    args = cli.build_parser().parse_args(["setup", "--scope", "user", "--migrate-to-uv"])
    monkeypatch.setattr(sys, "stderr", _RecordingStderr())
    rc = cli._cmd_setup_claude(args, _RecordingOut())  # noqa: SLF001
    assert rc == 0
    assert ("out", "cleared claude host auto-install opt-out (#1053)") in events
    err_lines = [i for i, (s, line) in enumerate(events) if s == "err" and "aelfrice: migrated:" in line]
    out_idx = next(i for i, (s, line) in enumerate(events) if s == "out" and "cleared claude" in line)
    assert err_lines and out_idx < err_lines[0], events
    assert all("\u2014" not in line for s, line in events if s == "err" and "migrated" in line)

    # Check failed install label and no em dash.
    capsys.readouterr()
    monkeypatch.setattr(
        cli, "maybe_migrate_to_uv",
        lambda: lifecycle.MigrationResult(True, False, "uv tool install exited 1: offline"),
    )
    rc2 = cli._cmd_setup_claude(args, io.StringIO())  # noqa: SLF001
    assert rc2 == 0
    err2 = capsys.readouterr().err
    assert "aelfrice: migration failed: uv tool install exited 1: offline" in err2
    assert "\u2014" not in err2


@pytest.mark.timeout(20)
def test_dangling_symlink_chain_does_not_blame_middle_link(tmp_path: Path) -> None:
    """A dangling link chain `link1 -> link2 -> missing` names `missing`, not `link2` (#1957)."""
    missing = tmp_path / "missing-target"
    link2 = tmp_path / "mid-link"
    link1 = tmp_path / "top-link"
    os.symlink(missing, link2)
    os.symlink(link2, link1)

    with pytest.raises(setup.SetupInputError) as caught:
        setup.check_can_write_in(link1)
    assert str(missing) in caught.value.cause
    assert f"to {link2}, which doesn't exist" not in caught.value.cause

    with pytest.raises(setup.SetupInputError) as caught_settings:
        setup.check_settings_for_setup(link1 / "settings.json")
    assert str(missing) in caught_settings.value.cause
    assert f"to {link2}, which doesn't exist" not in caught_settings.value.cause

    loop_a = tmp_path / "loop-a"
    loop_b = tmp_path / "loop-b"
    os.symlink(loop_b, loop_a)
    os.symlink(loop_a, loop_b)
    with pytest.raises(setup.SetupInputError) as caught_loop:
        setup.check_can_write_in(loop_a)
    assert "loop" in caught_loop.value.cause


@pytest.mark.timeout(20)
def test_unsetup_codex_says_unsetup_not_setup_on_unreadable_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """`aelf unsetup --host codex` says `which unsetup can't read` (#1957)."""
    hooks = tmp_path / "codex" / "hooks.json"
    hooks.parent.mkdir(parents=True)
    hooks.write_bytes(b'{"hooks": ' + b"[" * 260 + b"]" * 260 + b"}")

    args = argparse.Namespace(host="codex")
    rc = cli._cmd_unsetup_codex(  # noqa: SLF001
        args, io.StringIO(), hooks_path=hooks, skills_dest=tmp_path / "skills",
    )
    assert rc == 1
    err = capsys.readouterr().err
    assert "which unsetup can't read" in err
    assert "which setup can't read" not in err


@pytest.mark.timeout(20)
def test_uv_tool_bin_dir_default_timeout_and_stderr_on_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pins the 5s default uv timeout (BO_timeout_60) and ignores stderr when rc=0 (BO_stderr_read)."""
    assert lifecycle.UV_TOOL_DIR_TIMEOUT_SECONDS == 5

    recorded_timeouts: list[object] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        recorded_timeouts.append(kwargs.get("timeout"))
        return subprocess.CompletedProcess(
            cmd, 0, stdout=b"/opt/uv/bin\n", stderr=b"warning: cache notice\n",
        )

    monkeypatch.setattr(lifecycle.subprocess, "run", fake_run)
    res = lifecycle.uv_tool_bin_dir("/usr/bin/uv")
    assert recorded_timeouts == [5]
    assert res == lifecycle.UvToolBinDir(Path("/opt/uv/bin"), "")


@pytest.mark.timeout(20)
def test_which_on_path_uses_defpath_when_path_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`which_on_path` falls back to `os.defpath` when PATH is unset (BO_path_defpath)."""
    uv_bin = tmp_path / "defbin"
    monkeypatch.delenv("PATH", raising=False)
    monkeypatch.setattr(os, "defpath", str(uv_bin))
    assert launcher.which_on_path("aelf-hook", installed_in=uv_bin) == uv_bin / "aelf-hook"


@pytest.mark.timeout(20)
@pytest.mark.skipif(os.name == "nt", reason="Codex expands ~/ on POSIX")
def test_codex_home_tilde_once_utf8_guard_and_doctor_ignores_cwd_skills(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kills AP_tilde_once, AX_no_utf8_guard, and AP_doctor_reads_cwd_skills (#1957)."""
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.delenv("CODEX_HOME", raising=False)

    # Non-UTF-8 HOME starting with `~/` must NOT be tilde-expanded (AX_no_utf8_guard).
    bad_home = os.fsdecode(b"~/h\xff")
    monkeypatch.setenv("HOME", bad_home)
    assert host_codex.resolve_codex_home() == work / bad_home / ".codex"

    # `HOME='~/h'` expands `~/` once, and skills dir rejects non-absolute HOME (AP_tilde_once).
    monkeypatch.setenv("HOME", "~/h")
    assert host_codex.resolve_codex_home() == work / "~" / "h" / "h" / ".codex"
    with pytest.raises(host_codex.CodexHomeError):
        host_codex.resolve_agents_skills_dir()

    # Doctor must NOT read cwd-relative `.agents/skills` when HOME is relative (AP_doctor_reads_cwd_skills).
    monkeypatch.setenv("HOME", "rel")
    codex_dir = work / "rel" / ".codex"
    codex_dir.mkdir(parents=True)
    host_codex.install_codex_hooks(codex_dir / "hooks.json")

    cwd_skills = work / "rel" / ".agents" / "skills"
    host_codex.install_codex_skills(cwd_skills)
    (cwd_skills / "aelf-onboard" / "SKILL.md").write_text("tampered", encoding="utf-8")

    out = io.StringIO()
    rc = cli._cmd_doctor_codex(argparse.Namespace(host="codex"), out)  # noqa: SLF001
    text = out.getvalue()
    assert rc == 0, text
    assert "[i] codex skills ($aelf-*): none read:" in text


@pytest.mark.timeout(20)
def test_check_slash_commands_dest_honors_dest_dir_and_cli_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`check_slash_commands_dest(dest_dir)` inspects `dest_dir`, not default (BA_dest_arg_ignored)."""
    p = _setup_claude_env(tmp_path, monkeypatch)
    custom = tmp_path / "custom-slash"
    custom.mkdir()
    (custom / "setup.md").write_bytes(b"\xff")

    with pytest.raises(setup.SetupInputError) as caught:
        setup.check_slash_commands_dest(custom)
    assert str(custom / "setup.md") in caught.value.cause
    assert not p["slash"].exists()

    args = argparse.Namespace(
        host="claude",
        scope="user",
        settings_path=None,
        slash_commands_dir=str(custom),
        migrate_to_uv=False,
    )
    with pytest.raises(setup.SetupInputError) as caught_cli:
        cli._setup_claude_preflight(args)  # noqa: SLF001
    assert str(custom / "setup.md") in caught_cli.value.cause
