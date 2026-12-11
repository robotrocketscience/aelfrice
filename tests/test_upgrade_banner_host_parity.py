"""Upgrade banner parity tests for Antigravity and Codex hosts."""
from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

import pytest

from aelfrice import cli as cli_mod
from aelfrice import hook as hook_mod
from aelfrice import host_codex
from aelfrice import lifecycle
from aelfrice import statusline as statusline_mod
from aelfrice.hook_payload import (
    format_antigravity_inject_steps,
    format_codex_session_start,
)


def _pending(latest: str = "6.0.0") -> lifecycle.UpdateStatus:
    return lifecycle.UpdateStatus(
        update_available=True,
        installed="5.9.0",
        latest=latest,
        checked=time.time(),
        sha256=None,
    )


def _current() -> lifecycle.UpdateStatus:
    return lifecycle.UpdateStatus(
        update_available=False,
        installed="5.9.0",
        latest="5.9.0",
        checked=time.time(),
        sha256=None,
    )


def test_format_update_banner_by_host() -> None:
    assert (
        lifecycle.format_update_banner("6.0.0", host="claude")
        == "⬆ aelfrice 6.0.0 — run /aelf:upgrade"
    )
    assert (
        lifecycle.format_update_banner("6.0.0", host="antigravity")
        == "⬆ aelfrice 6.0.0 — run /aelf-upgrade"
    )
    assert (
        lifecycle.format_update_banner("6.0.0", host="codex")
        == "⬆ aelfrice 6.0.0 — run $aelf-upgrade"
    )
    assert (
        lifecycle.format_update_banner(
            "6.0.0", command="uv tool upgrade aelfrice", host="antigravity"
        )
        == "⬆ aelfrice 6.0.0 — run: uv tool upgrade aelfrice"
    )


def test_statusline_snippet_and_cli_respect_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pending = _pending("6.0.0")
    monkeypatch.setattr(statusline_mod, "read_cache", lambda: pending)
    monkeypatch.setattr(statusline_mod, "installed_version", lambda: "5.9.0")
    monkeypatch.setattr(statusline_mod, "_count_badges", lambda: "")

    ag_snippet = statusline_mod.format_snippet(
        pending, env={"NO_COLOR": "1"}, installed="5.9.0", host="antigravity"
    )
    assert ag_snippet == "⬆ aelfrice 6.0.0 — run /aelf-upgrade │ "

    codex_snippet = statusline_mod.format_snippet(
        pending, env={"NO_COLOR": "1"}, installed="5.9.0", host="codex"
    )
    assert codex_snippet == "⬆ aelfrice 6.0.0 — run $aelf-upgrade │ "

    out_ag = io.StringIO()
    monkeypatch.setattr("sys.stdout", out_ag)
    monkeypatch.setenv("NO_COLOR", "1")
    assert cli_mod.main(["statusline", "--host", "antigravity"]) == 0
    assert out_ag.getvalue() == "⬆ aelfrice 6.0.0 — run /aelf-upgrade │ "

    out_codex = io.StringIO()
    monkeypatch.setattr("sys.stdout", out_codex)
    assert cli_mod.main(["statusline", "--host", "codex"]) == 0
    assert out_codex.getvalue() == "⬆ aelfrice 6.0.0 — run $aelf-upgrade │ "


def test_setup_and_unsetup_antigravity_statusline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AELFRICE_DB", str(tmp_path / "test.db"))
    monkeypatch.setenv("AELFRICE_USER_DB", str(tmp_path / "user.db"))
    ag_home = tmp_path / "ag-home"
    ag_home.mkdir()
    monkeypatch.setenv("ANTIGRAVITY_HOME", str(ag_home))
    skills_dir = ag_home / "skills"
    hooks_path = ag_home / "hooks.json"
    cli_settings = tmp_path / "antigravity-cli" / "settings.json"
    cli_settings.parent.mkdir(parents=True)
    cli_settings.write_text(
        json.dumps({"statusLine": {"type": "command", "command": "~/.gemini/antigravity-cli/statusline.sh", "enabled": True}}),
        encoding="utf-8",
    )

    # 1. --no-statusline leaves existing statusLine untouched
    out = io.StringIO()
    rc = cli_mod._cmd_setup_antigravity(
        argparse.Namespace(host="antigravity", force=False, no_statusline=True),
        out,
        hooks_path=hooks_path,
        skills_dest=skills_dir,
        cli_settings_path=cli_settings,
    )
    assert rc == 0
    doc = json.loads(cli_settings.read_text(encoding="utf-8"))
    assert doc["statusLine"]["command"] == "~/.gemini/antigravity-cli/statusline.sh"

    # 2. Default setup composes Antigravity statusline command cleanly
    out = io.StringIO()
    rc = cli_mod._cmd_setup_antigravity(
        argparse.Namespace(host="antigravity", force=False, no_statusline=False),
        out,
        hooks_path=hooks_path,
        skills_dest=skills_dir,
        cli_settings_path=cli_settings,
    )
    assert rc == 0
    doc = json.loads(cli_settings.read_text(encoding="utf-8"))
    assert doc["statusLine"]["command"] == (
        "~/.gemini/antigravity-cli/statusline.sh ; aelf statusline --host antigravity 2>/dev/null"
    )
    assert "composed statusline" in out.getvalue()

    # 3. Unsetup restores original statusLine command
    out = io.StringIO()
    rc = cli_mod._cmd_unsetup_antigravity(
        argparse.Namespace(host="antigravity"),
        out,
        hooks_path=hooks_path,
        skills_dest=skills_dir,
        cli_settings_path=cli_settings,
    )
    assert rc == 0
    doc = json.loads(cli_settings.read_text(encoding="utf-8"))
    assert doc["statusLine"]["command"] == "~/.gemini/antigravity-cli/statusline.sh"
    assert "restored prior statusline command" in out.getvalue()

    # 4. Fresh setup installs statusLine with enabled=True and unsetup removes it
    fresh_settings = tmp_path / "fresh" / "settings.json"
    out = io.StringIO()
    rc = cli_mod._cmd_setup_antigravity(
        argparse.Namespace(host="antigravity", force=False, no_statusline=False),
        out,
        hooks_path=hooks_path,
        skills_dest=skills_dir,
        cli_settings_path=fresh_settings,
    )
    assert rc == 0
    doc = json.loads(fresh_settings.read_text(encoding="utf-8"))
    assert doc["statusLine"] == {
        "enabled": True,
        "type": "command",
        "command": "aelf statusline --host antigravity",
    }

    out = io.StringIO()
    rc = cli_mod._cmd_unsetup_antigravity(
        argparse.Namespace(host="antigravity"),
        out,
        hooks_path=hooks_path,
        skills_dest=skills_dir,
        cli_settings_path=fresh_settings,
    )
    assert rc == 0
    doc = json.loads(fresh_settings.read_text(encoding="utf-8"))
    assert "statusLine" not in doc


def test_format_helpers_and_codex_hook_flag() -> None:
    ag_both = format_antigravity_inject_steps(
        "baseline context", user_markdown="⬆ aelfrice 6.0.0 — run /aelf-upgrade"
    )
    assert ag_both == {
        "injectSteps": [
            {"systemMessage": {"systemMessage": "baseline context"}},
            {
                "systemMessage": {
                    "systemMessage": "",
                    "metadata": {
                        "user_markdown": "⬆ aelfrice 6.0.0 — run /aelf-upgrade"
                    },
                }
            },
        ]
    }
    assert format_codex_session_start("plain", system_message=None) == "plain"
    codex_json = json.loads(
        format_codex_session_start(
            "baseline context",
            system_message="⬆ aelfrice 6.0.0 — run $aelf-upgrade",
        )
    )
    assert codex_json == {
        "systemMessage": "⬆ aelfrice 6.0.0 — run $aelf-upgrade",
        "hookSpecificOutput": {
            "hookEventName": "SessionStart",
            "additionalContext": "baseline context",
        },
    }

    codex_cfg = host_codex.desired_codex_hooks()
    ss_cmd = codex_cfg["SessionStart"][0]["hooks"][0]["command"]  # type: ignore[index]
    assert "--host codex" in ss_cmd


def test_session_start_emits_host_banners_from_cache_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fake_session_start(**kwargs: object) -> int:
        out = kwargs["stdout"]
        assert hasattr(out, "write")
        out.write("<aelfrice-baseline>ok</aelfrice-baseline>\n")
        return 0

    monkeypatch.setattr(hook_mod, "_session_start_impl", _fake_session_start)
    monkeypatch.setattr(lifecycle, "read_cache", lambda: _pending("6.0.0"))
    monkeypatch.setattr(lifecycle, "installed_version", lambda: "5.9.0")

    # Antigravity SessionStart emits baseline first + user_markdown banner second
    ag_out = io.StringIO()
    assert hook_mod.session_start(stdin=io.StringIO("{}"), stdout=ag_out, stderr=io.StringIO(), host="antigravity") == 0
    ag_payload = json.loads(ag_out.getvalue())
    assert ag_payload["injectSteps"][0]["systemMessage"]["systemMessage"].startswith("<aelfrice-baseline>")
    assert ag_payload["injectSteps"][1]["systemMessage"]["metadata"]["user_markdown"] == (
        "⬆ aelfrice 6.0.0 — run /aelf-upgrade"
    )

    # Codex SessionStart emits JSON systemMessage + additionalContext
    codex_out = io.StringIO()
    assert hook_mod.session_start(stdin=io.StringIO("{}"), stdout=codex_out, stderr=io.StringIO(), host="codex") == 0
    codex_payload = json.loads(codex_out.getvalue())
    assert codex_payload["systemMessage"] == "⬆ aelfrice 6.0.0 — run $aelf-upgrade"
    assert codex_payload["hookSpecificOutput"]["hookEventName"] == "SessionStart"
    assert codex_payload["hookSpecificOutput"]["additionalContext"].startswith("<aelfrice-baseline>")

    # Up-to-date: no banner on either host, Codex returns plain text
    monkeypatch.setattr(lifecycle, "read_cache", _current)
    ag_clean = io.StringIO()
    assert hook_mod.session_start(stdin=io.StringIO("{}"), stdout=ag_clean, stderr=io.StringIO(), host="antigravity") == 0
    ag_clean_payload = json.loads(ag_clean.getvalue())
    assert len(ag_clean_payload["injectSteps"]) == 1

    codex_clean = io.StringIO()
    assert hook_mod.session_start(stdin=io.StringIO("{}"), stdout=codex_clean, stderr=io.StringIO(), host="codex") == 0
    assert codex_clean.getvalue() == "<aelfrice-baseline>ok</aelfrice-baseline>\n"
