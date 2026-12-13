"""Tests for #1908: quote spaced hook command paths and flag unquoted ones in doctor."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from aelfrice import launcher

_SCRIPTS: tuple[str, ...] = (
    "aelf",
    "aelf-hook",
    "aelf-transcript-logger",
    "aelf-pre-compact-hook",
    "aelf-commit-ingest",
    "aelf-search-tool-hook",
    "aelf-agent-context-hook",
    "aelf-session-start-hook",
    "aelf-stop-hook",
    "aelf-subagent-stop-hook",
    "aelf-pre-issue-hook",
    "aelf-claude-memory-mirror",
)


def _make_spaced_stubs(tmp_path: Path) -> Path:
    bin_dir = tmp_path / "first last" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    body = '#!/bin/sh\necho "${0##*/} $*" >> "$AELF_STUB_LOG"\n'
    for name in _SCRIPTS:
        stub = bin_dir / name
        stub.write_text(body, encoding="utf-8")
        stub.chmod(0o700)
    return bin_dir


def _sandbox_env(tmp_path: Path, bin_dir: Path) -> tuple[Path, Path, dict[str, str]]:
    home = tmp_path / "home"
    work = tmp_path / "work"
    codex_home = tmp_path / "codex_home"
    ag_home = tmp_path / "ag_home"
    ag_cli = tmp_path / "ag_cli"
    for d in (home / ".claude", work, codex_home, ag_home, ag_cli):
        d.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["HOME"] = str(home)
    env["CODEX_HOME"] = str(codex_home)
    env["ANTIGRAVITY_HOME"] = str(ag_home)
    env["ANTIGRAVITY_CLI_SETTINGS"] = str(ag_cli / "settings.json")
    env["AELFRICE_DOTDIR"] = str(home / ".aelfrice")
    env["AELFRICE_DB"] = str(home / "memory.db")
    env["AELFRICE_NO_AUTO_INSTALL"] = "1"
    env["AELF_NO_UPDATE_CHECK"] = "1"
    env["AELF_NO_GIT_HOOK_INSTALL"] = "1"
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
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


def _extract_claude_commands(data: dict[str, object]) -> list[str]:
    hooks = data.get("hooks")
    if not isinstance(hooks, dict):
        return []
    commands: list[str] = []
    for entries in hooks.values():
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            for inner in entry.get("hooks", []):
                if isinstance(inner, dict) and isinstance(inner.get("command"), str):
                    commands.append(inner["command"])
    return commands


def _extract_codex_commands(data: dict[str, object]) -> list[str]:
    return _extract_claude_commands(data)


def _extract_antigravity_commands(data: dict[str, object]) -> list[str]:
    entry = data.get("aelfrice")
    if not isinstance(entry, dict):
        return []
    commands: list[str] = []
    for key, val in entry.items():
        if key == "enabled" or not isinstance(val, list):
            continue
        for item in val:
            if not isinstance(item, dict):
                continue
            if isinstance(item.get("command"), str):
                commands.append(item["command"])
            elif isinstance(item.get("hooks"), list):
                for inner in item["hooks"]:
                    if isinstance(inner, dict) and isinstance(inner.get("command"), str):
                        commands.append(inner["command"])
    return commands


def test_quote_command_path_unit_and_idempotency_1908() -> None:
    """`quote_command_path` quotes spaced paths only once and preserves normal paths."""
    assert launcher.quote_command_path("/usr/local/bin/aelf-hook", windows=False) == (
        "/usr/local/bin/aelf-hook"
    )
    assert launcher.quote_command_path("aelf-hook", windows=False) == "aelf-hook"
    spaced = "/tmp/first last/bin/aelf-hook"
    quoted = launcher.quote_command_path(spaced, windows=False)
    assert quoted == "'/tmp/first last/bin/aelf-hook'"
    assert launcher.quote_command_path(quoted, windows=False) == quoted

    win_plain = r"C:\Scripts\aelf-hook.exe"
    assert launcher.quote_command_path(win_plain, windows=True) == win_plain
    win_spaced = r"C:\Program Files\aelfrice\aelf-hook.exe"
    win_quoted = launcher.quote_command_path(win_spaced, windows=True)
    assert win_quoted == f'"{win_spaced}"'
    assert launcher.quote_command_path(win_quoted, windows=True) == win_quoted


@pytest.mark.timeout(30)
def test_spaced_install_executes_via_sh_and_passes_doctor_all_hosts_1908(
    tmp_path: Path,
) -> None:
    """End-to-end #1908: setup quotes spaced commands so `/bin/sh -c` and doctor pass."""
    bin_dir = _make_spaced_stubs(tmp_path)
    home, work, env = _sandbox_env(tmp_path, bin_dir)
    log_path = tmp_path / "stub_runs.log"
    run_env = dict(env)
    run_env["AELF_STUB_LOG"] = str(log_path)

    for setup_args in (
        ["setup"],
        ["setup", "--host", "codex", "--no-codex-skills"],
        ["setup", "--host", "antigravity"],
    ):
        res = _run_cli(setup_args, cwd=work, env=run_env)
        assert res.returncode == 0, f"{setup_args}: {res.stderr}\n{res.stdout}"

    claude_cmds = _extract_claude_commands(
        json.loads((home / ".claude" / "settings.json").read_text(encoding="utf-8"))
    )
    codex_cmds = _extract_codex_commands(
        json.loads((Path(env["CODEX_HOME"]) / "hooks.json").read_text(encoding="utf-8"))
    )
    ag_cmds = _extract_antigravity_commands(
        json.loads(
            (Path(env["ANTIGRAVITY_HOME"]) / "hooks.json").read_text(encoding="utf-8")
        )
    )
    all_cmds = [*claude_cmds, *codex_cmds, *ag_cmds]
    assert len(claude_cmds) >= 8
    assert len(codex_cmds) >= 7
    assert len(ag_cmds) >= 6

    for cmd in all_cmds:
        proc = subprocess.run(
            ["/bin/sh", "-c", cmd],
            env=run_env,
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        assert proc.returncode == 0, f"failed executing {cmd!r}: {proc.stderr}"

    ran_lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(ran_lines) == len(all_cmds)

    for doctor_args in (
        ["doctor"],
        ["doctor", "--host", "codex"],
        ["doctor", "--host", "antigravity"],
    ):
        res = _run_cli(doctor_args, cwd=work, env=run_env)
        assert res.returncode == 0, f"{doctor_args}: {res.stdout}\n{res.stderr}"


@pytest.mark.timeout(30)
def test_doctor_flags_unquoted_spaced_hooks_and_setup_repairs_them_1908(
    tmp_path: Path,
) -> None:
    """Doctor rejects unquoted spaced paths with exit 1; setup replaces them cleanly."""
    bin_dir = _make_spaced_stubs(tmp_path)
    home, work, env = _sandbox_env(tmp_path, bin_dir)

    claude_settings = home / ".claude" / "settings.json"
    claude_settings.write_text(
        json.dumps(
            {
                "hooks": {
                    "UserPromptSubmit": [
                        {
                            "hooks": [
                                {"type": "command", "command": str(bin_dir / "aelf-hook")}
                            ]
                        }
                    ]
                }
            }
        )
        + "\n",
        encoding="utf-8",
    )

    codex_hooks = Path(env["CODEX_HOME"]) / "hooks.json"
    codex_hooks.write_text(
        json.dumps(
            {
                "hooks": {
                    "SessionStart": [
                        {
                            "matcher": "startup|resume|clear|compact",
                            "hooks": [
                                {
                                    "type": "command",
                                    "command": f"{bin_dir / 'aelf-session-start-hook'} --host codex",
                                }
                            ],
                        }
                    ]
                }
            }
        )
        + "\n",
        encoding="utf-8",
    )

    ag_hooks = Path(env["ANTIGRAVITY_HOME"]) / "hooks.json"
    ag_hooks.write_text(
        json.dumps(
            {
                "aelfrice": {
                    "enabled": True,
                    "SessionStart": [
                        {
                            "type": "command",
                            "command": f"{bin_dir / 'aelf-session-start-hook'} --host antigravity",
                            "timeout": 15,
                        }
                    ],
                }
            }
        )
        + "\n",
        encoding="utf-8",
    )

    for doctor_args in (
        ["doctor"],
        ["doctor", "--host", "codex"],
        ["doctor", "--host", "antigravity"],
    ):
        res = _run_cli(doctor_args, cwd=work, env=env)
        assert res.returncode == 1, f"{doctor_args} unexpectedly succeeded: {res.stdout}"
        combined = f"{res.stdout}\n{res.stderr}".lower()
        assert "unquoted" in combined

    for setup_args, doctor_args in (
        (["setup"], ["doctor"]),
        (["setup", "--host", "codex", "--no-codex-skills"], ["doctor", "--host", "codex"]),
        (["setup", "--host", "antigravity"], ["doctor", "--host", "antigravity"]),
    ):
        setup_res = _run_cli(setup_args, cwd=work, env=env)
        assert setup_res.returncode == 0, setup_res.stderr
        doc_res = _run_cli(doctor_args, cwd=work, env=env)
        assert doc_res.returncode == 0, f"{doctor_args}: {doc_res.stdout}\n{doc_res.stderr}"

    claude_cmds = _extract_claude_commands(
        json.loads(claude_settings.read_text(encoding="utf-8"))
    )
    assert all(str(bin_dir / "aelf-hook") != c for c in claude_cmds)
    assert sum(1 for c in claude_cmds if "aelf-hook" in c and "'" in c) == 1

    codex_cmds = _extract_codex_commands(json.loads(codex_hooks.read_text(encoding="utf-8")))
    assert sum(1 for c in codex_cmds if "aelf-session-start-hook" in c and "'" in c) == 1

    ag_cmds = _extract_antigravity_commands(json.loads(ag_hooks.read_text(encoding="utf-8")))
    assert sum(1 for c in ag_cmds if "aelf-session-start-hook" in c and "'" in c) == 1
