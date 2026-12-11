"""Regression tests for doctor manifest fallback (#1989), per-row matchers (#1988), and shell/exit/telemetry (#1914)."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from aelfrice import auto_install
from aelfrice import cli as cli_mod
from aelfrice import doctor as doctor_mod
from aelfrice.auto_install import load_manifest
from aelfrice.doctor import _MANIFEST_EVENT_MATCHERS, diagnose, format_report
from aelfrice.setup import SUPERSEDED_SEARCH_TOOL_MATCHERS


def _exec(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def _full_hooks_doc(bin_dir: Path, *, skip_rows: set[str] | None = None) -> dict[str, object]:
    hooks_cfg: dict[str, list[dict[str, object]]] = {}
    for row in load_manifest().hooks:
        if not row.default_on or (skip_rows and row.name in skip_rows):
            continue
        events, matcher = _MANIFEST_EVENT_MATCHERS[row.name]
        cmd = str(_exec(bin_dir / row.basename))
        block: dict[str, object] = {
            "hooks": [{"type": "command", "command": cmd}]
        }
        if matcher is not None:
            block["matcher"] = matcher
        hooks_cfg.setdefault(events[0], []).append(block)
    return {"hooks": hooks_cfg}


def test_manifest_fallback_exact_and_announced_1989(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = load_manifest()
    expected_default_on = tuple(
        dict.fromkeys(h.basename for h in manifest.hooks if h.default_on)
    )
    default_off = {h.basename for h in manifest.hooks if not h.default_on}
    assert doctor_mod._AUTO_CAPTURE_HOOK_BASENAMES_FALLBACK == expected_default_on
    assert not (set(doctor_mod._AUTO_CAPTURE_HOOK_BASENAMES_FALLBACK) & default_off)

    monkeypatch.setattr(auto_install, "read_opt_outs", lambda *a, **k: frozenset())

    def _bad_manifest() -> object:
        raise ValueError("unreadable manifest")

    monkeypatch.setattr(auto_install, "load_manifest", _bad_manifest)
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps({"hooks": {"UserPromptSubmit": [{"hooks": [{"type": "command", "command": str(_exec(tmp_path / "bin" / "aelf-hook"))}]}]}}),
        encoding="utf-8",
    )
    rep = diagnose(
        user_settings=settings,
        project_root=tmp_path / "proj",
        aelfrice_projects_dir=tmp_path / "projects",
    )
    rendered = format_report(rep)
    assert rep.used_manifest_fallback is True
    assert rep.manifest_error == "ValueError: unreadable manifest"
    assert "unreadable manifest" in rendered
    assert "built-in default-on fallback list" in rendered
    assert "aelf-commit-ingest" not in rep.missing_auto_capture_hooks
    assert "aelf-search-tool-hook" in " ".join(rep.missing_auto_capture_hooks)


def test_opt_outs_read_error_preserves_manifest_and_warns_1989(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _bad_opt_outs(*_a: object, **_k: object) -> frozenset[str]:
        raise PermissionError("opt-out unreadable")

    monkeypatch.setattr(auto_install, "read_opt_outs", _bad_opt_outs)
    bin_dir = tmp_path / "bin"
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(_full_hooks_doc(bin_dir, skip_rows={"agent_context"})),
        encoding="utf-8",
    )
    rep = diagnose(
        user_settings=settings,
        project_root=tmp_path / "proj",
        aelfrice_projects_dir=tmp_path / "projects",
    )
    rendered = format_report(rep)
    assert rep.used_manifest_fallback is False
    assert rep.opt_outs_error == "PermissionError: opt-out unreadable"
    assert "PermissionError: opt-out unreadable" in rendered
    assert "aelf-agent-context-hook" in rep.missing_auto_capture_hooks


def test_per_row_search_tool_and_superseded_matchers_1988(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(auto_install, "read_opt_outs", lambda *a, **k: frozenset())
    bin_dir = tmp_path / "bin"
    settings = tmp_path / "settings.json"

    for missing_row in ("search_tool", "search_tool_bash", "lock_guard_edit"):
        settings.write_text(
            json.dumps(_full_hooks_doc(bin_dir, skip_rows={missing_row})),
            encoding="utf-8",
        )
        rep = diagnose(
            user_settings=settings,
            project_root=tmp_path / "proj",
            aelfrice_projects_dir=tmp_path / "projects",
        )
        assert any(missing_row in entry for entry in rep.missing_auto_capture_hooks)
        assert missing_row in format_report(rep)

    # Superseded matcher (Grep|Glob) must report search_tool as needing aelf setup
    doc = _full_hooks_doc(bin_dir, skip_rows={"search_tool"})
    doc["hooks"]["PreToolUse"].append({  # type: ignore[index,union-attr]
        "matcher": SUPERSEDED_SEARCH_TOOL_MATCHERS[0],
        "hooks": [{"type": "command", "command": str(_exec(bin_dir / "aelf-search-tool-hook"))}],
    })
    settings.write_text(json.dumps(doc), encoding="utf-8")
    rep_sup = diagnose(
        user_settings=settings,
        project_root=tmp_path / "proj",
        aelfrice_projects_dir=tmp_path / "projects",
    )
    assert any("search_tool" in entry for entry in rep_sup.missing_auto_capture_hooks)
    assert any("search_tool" in entry for entry in rep_sup.superseded_auto_capture_hooks)
    assert "superseded" in format_report(rep_sup).lower()

    # Opted-out shared row stays excluded
    monkeypatch.setattr(
        auto_install, "read_opt_outs", lambda *a, **k: frozenset({"search_tool_bash"})
    )
    settings.write_text(
        json.dumps(_full_hooks_doc(bin_dir, skip_rows={"search_tool_bash"})),
        encoding="utf-8",
    )
    rep_opt = diagnose(
        user_settings=settings,
        project_root=tmp_path / "proj",
        aelfrice_projects_dir=tmp_path / "projects",
    )
    assert rep_opt.missing_auto_capture_hooks == []


def test_shell_expansion_third_party_warning_and_telemetry_store_1914(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    script = _exec(home / "bin" / "n.sh")
    _ = script
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("AELFRICE_DB", str(tmp_path / "store.db"))
    monkeypatch.setenv("AELFRICE_USER_DB", str(tmp_path / "user.db"))
    monkeypatch.setenv("AELFRICE_NO_AUTO_INSTALL", "1")

    settings = home / ".claude" / "settings.json"
    settings.parent.mkdir(parents=True)
    settings.write_text(
        json.dumps({
            "hooks": {
                "Notification": [{
                    "matcher": "",
                    "hooks": [
                        {"type": "command", "command": "~/bin/n.sh"},
                        {"type": "command", "command": "$HOME/bin/n.sh"},
                        {"type": "command", "command": "FOO=1 $HOME/bin/n.sh"},
                    ],
                }],
            },
        }),
        encoding="utf-8",
    )
    buf = io.StringIO()
    code = cli_mod.main(
        argv=[
            "doctor", "hooks",
            "--user-settings", str(settings),
            "--project-root", str(tmp_path / "proj"),
        ],
        out=buf,
    )
    assert code == 0
    assert "3 ok, 0 broken" in buf.getvalue()

    # Telemetry path reads from db_path().parent / "telemetry" when AELFRICE_DB is pinned
    rep = diagnose(
        user_settings=settings,
        project_root=tmp_path / "proj",
        store_path=str(tmp_path / "store.db"),
    )
    assert rep.search_tool_telemetry_path == tmp_path / "telemetry" / "search_tool_hook.jsonl"

    # Third-party broken hook is a warning leaving exit code 0; broken aelf-* exits 1
    settings.write_text(
        json.dumps({
            "hooks": {
                "Notification": [{
                    "hooks": [{"type": "command", "command": "/no/such/third-party.sh"}],
                }],
            },
        }),
        encoding="utf-8",
    )
    warn_buf = io.StringIO()
    warn_code = cli_mod.main(
        argv=[
            "doctor", "hooks",
            "--user-settings", str(settings),
            "--project-root", str(tmp_path / "proj"),
        ],
        out=warn_buf,
    )
    assert warn_code == 0
    assert "non-aelfrice broken hook" in warn_buf.getvalue()

    settings.write_text(
        json.dumps({
            "hooks": {
                "UserPromptSubmit": [{
                    "hooks": [{"type": "command", "command": "/no/such/aelf-hook"}],
                }],
            },
        }),
        encoding="utf-8",
    )
    err_buf = io.StringIO()
    err_code = cli_mod.main(
        argv=[
            "doctor", "hooks",
            "--user-settings", str(settings),
            "--project-root", str(tmp_path / "proj"),
        ],
        out=err_buf,
    )
    assert err_code == 1
    assert "broken commands:" in err_buf.getvalue()
