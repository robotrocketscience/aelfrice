"""Antigravity host support (`--host antigravity`) tests."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

import aelfrice.auto_install as auto_install
import aelfrice.cli as cli
import aelfrice.hook as hook
import aelfrice.hook_search_tool as search_hook
import aelfrice.setup as setup_mod
from aelfrice.host_antigravity import (
    ANTIGRAVITY_PRE_TOOL_MATCHER,
    AntigravityHomeError,
    antigravity_hooks_path,
    antigravity_skill_from_slash,
    count_installed_antigravity_skills,
    desired_antigravity_hooks,
    doctor_antigravity,
    install_antigravity_hooks,
    install_antigravity_skills,
    remove_antigravity_hooks,
    remove_antigravity_skills,
    resolve_antigravity_home,
    resolve_antigravity_skills_dir,
)
from aelfrice.hook_payload import (
    antigravity_pre_tool_use_from_hook_output,
    format_antigravity_inject_steps,
    format_antigravity_pre_tool_use,
    format_antigravity_stop,
    normalize_hook_payload,
)
from aelfrice.store import MemoryStore


@pytest.fixture()
def ag_sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    ag_home = home / ".gemini" / "config"
    ag_home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("ANTIGRAVITY_HOME", raising=False)
    monkeypatch.setenv("AELF_NO_UPDATE_CHECK", "1")
    monkeypatch.setenv("AELF_NO_GIT_HOOK_INSTALL", "1")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    dotdir = home / ".aelfrice"
    monkeypatch.setattr(auto_install, "AELFRICE_DOTDIR", dotdir)
    monkeypatch.setattr(
        auto_install, "OPT_OUT_PATH", dotdir / "opt-out-hooks.json",
    )
    monkeypatch.setattr(
        auto_install, "STAMP_PATH", dotdir / "installed-manifest-version",
    )
    monkeypatch.setattr(
        setup_mod, "USER_SETTINGS_PATH", home / ".claude" / "settings.json",
    )
    monkeypatch.setattr(
        setup_mod,
        "SLASH_COMMANDS_DIR_DEFAULT",
        home / ".claude" / "commands" / "aelf",
    )
    return home


def _read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


# --- Home resolution -------------------------------------------------------


def test_resolve_antigravity_home_defaults_to_gemini_config(
    ag_sandbox: Path,
) -> None:
    assert resolve_antigravity_home() == ag_sandbox / ".gemini" / "config"
    assert antigravity_hooks_path() == ag_sandbox / ".gemini" / "config" / "hooks.json"
    assert resolve_antigravity_skills_dir() == ag_sandbox / ".gemini" / "config" / "skills"


def test_resolve_antigravity_home_env_and_tilde(
    ag_sandbox: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    custom = ag_sandbox / "custom-ag"
    custom.mkdir()
    monkeypatch.setenv("ANTIGRAVITY_HOME", "~/custom-ag")
    assert resolve_antigravity_home() == custom


@pytest.mark.parametrize("bad_path", ["../escape", "~/../escape", "sub/../../escape"])
def test_resolve_antigravity_home_rejects_relative_escapes(
    ag_sandbox: Path, monkeypatch: pytest.MonkeyPatch, bad_path: str,
) -> None:
    _ = ag_sandbox
    monkeypatch.setenv("ANTIGRAVITY_HOME", bad_path)
    with pytest.raises(AntigravityHomeError, match="relative escape"):
        resolve_antigravity_home()


def test_resolve_antigravity_home_rejects_missing_non_dir_and_symlink(
    tmp_path: Path, ag_sandbox: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ = ag_sandbox
    monkeypatch.setenv("ANTIGRAVITY_HOME", str(tmp_path / "does-not-exist"))
    with pytest.raises(AntigravityHomeError, match="does not exist"):
        resolve_antigravity_home()

    not_dir = tmp_path / "file.txt"
    not_dir.write_text("x", encoding="utf-8")
    monkeypatch.setenv("ANTIGRAVITY_HOME", str(not_dir))
    with pytest.raises(AntigravityHomeError, match="not a directory"):
        resolve_antigravity_home()

    real_dir = tmp_path / "real-ag"
    real_dir.mkdir()
    link_dir = tmp_path / "link-ag"
    try:
        link_dir.symlink_to(real_dir, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable")
    monkeypatch.setenv("ANTIGRAVITY_HOME", str(link_dir))
    with pytest.raises(AntigravityHomeError, match="symlink"):
        resolve_antigravity_home()


# --- hooks.json contract ---------------------------------------------------


def test_desired_hooks_shape_and_events() -> None:
    desired = desired_antigravity_hooks()
    assert desired["enabled"] is True
    assert set(desired.keys()) == {
        "enabled",
        "SessionStart",
        "PreInvocation",
        "PreToolUse",
        "Stop",
    }
    for flat_event in ("SessionStart", "PreInvocation", "Stop"):
        handlers = desired[flat_event]
        assert isinstance(handlers, list) and len(handlers) == 1
        h = handlers[0]
        assert h["type"] == "command"
        assert "--host antigravity" in str(h["command"])
        assert isinstance(h["timeout"], int) and h["timeout"] > 0

    pre_tool = desired["PreToolUse"]
    assert isinstance(pre_tool, list) and len(pre_tool) == 1
    assert pre_tool[0]["matcher"] == ANTIGRAVITY_PRE_TOOL_MATCHER
    assert len(pre_tool[0]["hooks"]) == 1
    assert "--host antigravity" in str(pre_tool[0]["hooks"][0]["command"])


def test_install_preserves_other_named_hooks_and_is_idempotent(
    tmp_path: Path,
) -> None:
    hooks_path = tmp_path / "hooks.json"
    hooks_path.write_text(
        json.dumps({
            "lint-checker": {
                "PostToolUse": [
                    {
                        "matcher": "run_command",
                        "hooks": [{"type": "command", "command": "./lint.sh"}],
                    }
                ]
            },
            "safety-gate": {"enabled": False, "PreInvocation": []},
        }),
        encoding="utf-8",
    )
    res1 = install_antigravity_hooks(hooks_path)
    assert res1.error is None
    assert res1.changed is True
    first_bytes = hooks_path.read_text(encoding="utf-8")
    doc = _read_json(hooks_path)
    assert "lint-checker" in doc
    assert doc["safety-gate"] == {"enabled": False, "PreInvocation": []}
    assert doc["aelfrice"]["enabled"] is True

    res2 = install_antigravity_hooks(hooks_path)
    assert res2.error is None
    assert res2.changed is False
    assert hooks_path.read_text(encoding="utf-8") == first_bytes


def test_install_refuses_broken_json_and_symlinks(tmp_path: Path) -> None:
    hooks_path = tmp_path / "hooks.json"
    hooks_path.write_text('{"broken":', encoding="utf-8")
    res = install_antigravity_hooks(hooks_path)
    assert res.error is not None
    assert res.changed is False
    assert hooks_path.read_text(encoding="utf-8") == '{"broken":'

    res_force = install_antigravity_hooks(hooks_path, force=True)
    assert res_force.error is None
    assert res_force.changed is True

    target = tmp_path / "target.json"
    target.write_text("{}", encoding="utf-8")
    link_hooks = tmp_path / "link-hooks.json"
    try:
        link_hooks.symlink_to(target)
    except OSError:
        pytest.skip("symlinks unavailable")
    sym_res = install_antigravity_hooks(link_hooks)
    assert sym_res.error is not None
    assert "symlink" in sym_res.error
    assert target.read_text(encoding="utf-8") == "{}"

    sym_rm = remove_antigravity_hooks(link_hooks)
    assert sym_rm.error is not None
    assert "symlink" in sym_rm.error


def test_remove_preserves_other_hooks_and_missing_is_noop(tmp_path: Path) -> None:
    missing = tmp_path / "absent" / "hooks.json"
    noop = remove_antigravity_hooks(missing)
    assert noop.error is None
    assert noop.changed is False
    assert not missing.parent.exists()

    hooks_path = tmp_path / "hooks.json"
    hooks_path.write_text(
        json.dumps({"other-hook": {"Stop": [{"command": "echo hi"}]}}),
        encoding="utf-8",
    )
    install_antigravity_hooks(hooks_path)
    rm = remove_antigravity_hooks(hooks_path)
    assert rm.error is None
    assert rm.changed is True
    after = _read_json(hooks_path)
    assert "aelfrice" not in after
    assert after["other-hook"] == {"Stop": [{"command": "echo hi"}]}


# --- Skills conversion & install/remove ------------------------------------


def test_antigravity_skills_avoid_codex_rewrites_and_install_cleanly(
    tmp_path: Path,
) -> None:
    files = setup_mod.bundled_slash_files()
    assert files
    for fname, raw in sorted(files.items()):
        skill_name, skill_md = antigravity_skill_from_slash(fname, raw)
        assert skill_name.startswith("aelf-")
        head = skill_md.split("---", 2)[1]
        preamble = skill_md.split("\n\n<objective>", 1)[0]
        assert f"name: {skill_name}" in head
        assert "description:" in head
        assert "allowed-tools" not in head
        assert "Codex" not in preamble
        assert "$aelf-" not in preamble
        assert "--host codex" not in preamble
        assert "-mini" not in preamble
        assert "uv run aelf " not in skill_md

    _, setup_md = antigravity_skill_from_slash("setup.md", files["setup.md"])
    assert "--host antigravity" in setup_md
    assert "ANTIGRAVITY_HOME" in setup_md

    skills_dir = tmp_path / "skills"
    # Pre-seed an unrelated user skill and an unmarked aelf-* skill
    (skills_dir / "my-custom-skill").mkdir(parents=True)
    (skills_dir / "my-custom-skill" / "SKILL.md").write_text("keep", encoding="utf-8")
    (skills_dir / "aelf-search").mkdir(parents=True)
    (skills_dir / "aelf-search" / "SKILL.md").write_text("user own", encoding="utf-8")

    res = install_antigravity_skills(skills_dir)
    assert "aelf-search" in res.skipped
    assert (skills_dir / "aelf-search" / "SKILL.md").read_text(encoding="utf-8") == "user own"
    assert (skills_dir / "aelf-status" / "SKILL.md").is_file()
    assert count_installed_antigravity_skills(skills_dir) == len(files) - 1

    rm = remove_antigravity_skills(skills_dir)
    assert not rm.failed
    assert (skills_dir / "my-custom-skill" / "SKILL.md").read_text(encoding="utf-8") == "keep"
    assert (skills_dir / "aelf-search" / "SKILL.md").read_text(encoding="utf-8") == "user own"
    assert not (skills_dir / "aelf-status").exists()


# --- CLI setup / doctor / unsetup / uninstall & gemini rejection -----------


def test_cli_antigravity_lifecycle_and_gemini_rejected(
    ag_sandbox: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AELFRICE_DB", str(ag_sandbox / "memory.db"))
    MemoryStore(str(ag_sandbox / "memory.db")).close()

    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args(["setup", "--host", "gemini"])
    assert exc.value.code == 2

    out = io.StringIO()
    assert cli.main(["setup", "--host", "antigravity"], out) == 0
    ag_dir = ag_sandbox / ".gemini" / "config"
    assert (ag_dir / "hooks.json").is_file()
    assert (ag_dir / "skills" / "aelf-status" / "SKILL.md").is_file()
    assert not (ag_sandbox / ".claude" / "settings.json").exists()

    # Inapplicable Claude/Codex options are rejected cleanly with exit 2.
    assert cli.main(["setup", "--host", "antigravity", "--codex-skills"], io.StringIO()) == 2
    assert cli.main(["setup", "--host", "antigravity", "--settings-path", "/tmp/x"], io.StringIO()) == 2

    # Doctor reports healthy install.
    doc_out = io.StringIO()
    assert cli.main(["doctor", "--host", "antigravity"], doc_out) == 0
    assert "valid=True" in doc_out.getvalue()

    # Tampered hook (enabled: false) fails doctor.
    hooks_doc = _read_json(ag_dir / "hooks.json")
    hooks_doc["aelfrice"]["enabled"] = False  # type: ignore[index]
    (ag_dir / "hooks.json").write_text(json.dumps(hooks_doc), encoding="utf-8")
    assert cli.main(["doctor", "--host", "antigravity"], io.StringIO()) == 1

    # Re-run setup restores enabled=true; uninstall --host antigravity cleans up.
    assert cli.main(["setup", "--host", "antigravity"], io.StringIO()) == 0
    un_out = io.StringIO()
    assert cli.main(["uninstall", "--keep-db", "--host", "antigravity"], un_out) == 0
    assert "aelfrice" not in _read_json(ag_dir / "hooks.json")
    assert not (ag_dir / "skills" / "aelf-status").exists()
    assert "antigravity host" in un_out.getvalue()


def test_doctor_antigravity_reports_missing_and_stale(tmp_path: Path) -> None:
    report_missing = doctor_antigravity(tmp_path / "absent")
    assert not report_missing.antigravity_dir_present
    assert report_missing.tampering() == []

    ag_dir = tmp_path / "ag"
    ag_dir.mkdir()
    hooks_path = ag_dir / "hooks.json"
    install_antigravity_hooks(hooks_path)
    doc = _read_json(hooks_path)
    doc["aelfrice"]["SessionStart"][0]["command"] = "/no/such/bin/aelf-session-start-hook --host antigravity"  # type: ignore[index]
    hooks_path.write_text(json.dumps(doc), encoding="utf-8")
    rep = doctor_antigravity(ag_dir)
    assert rep.stale_commands
    assert rep.tampering()


# --- Payload normalization & stdout formatting -----------------------------


def test_payload_normalization_and_stdout_helpers() -> None:
    raw = {
        "conversationId": "conv-123",
        "lastUserInput": "How should we deploy?",
        "transcriptPath": "/tmp/ag/transcript.jsonl",
        "workspacePaths": ["/repo/proj"],
        "hookEventName": "PreToolUse",
        "toolCall": {
            "id": "tc_1",
            "name": "write_to_file",
            "args": {"TargetFile": "db/schema.sql", "CodeContent": "-- hi"},
        },
    }
    norm = normalize_hook_payload(raw)
    assert norm["session_id"] == "conv-123"
    assert norm["prompt"] == "How should we deploy?"
    assert norm["transcript_path"] == "/tmp/ag/transcript.jsonl"
    assert norm["cwd"] == "/repo/proj"
    assert norm["hook_event_name"] == "PreToolUse"
    assert norm["tool_name"] == "write_to_file"
    assert norm["tool_input"]["file_path"] == "db/schema.sql"

    assert format_antigravity_inject_steps("") == {}
    assert format_antigravity_inject_steps("  \n") == {}
    assert format_antigravity_inject_steps("<aelfrice-memory>hi</aelfrice-memory>") == {
        "injectSteps": [
            {"systemMessage": {"systemMessage": "<aelfrice-memory>hi</aelfrice-memory>"}},
        ],
    }

    assert format_antigravity_pre_tool_use("block", "violates lock") == {
        "decision": "deny",
        "reason": "violates lock",
    }
    assert format_antigravity_pre_tool_use("allow") == {"decision": "allow"}
    assert antigravity_pre_tool_use_from_hook_output({
        "hookSpecificOutput": {
            "permissionDecision": "deny",
            "permissionDecisionReason": "locked",
        }
    }) == {"decision": "deny", "reason": "locked"}
    assert format_antigravity_stop() == {}
    assert format_antigravity_stop("block", "more work") == {
        "decision": "continue",
        "reason": "more work",
    }


def _seed_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    db = tmp_path / "memory.db"
    monkeypatch.setenv("AELFRICE_DB", str(db))
    assert cli.main(
        ["lock", "Never edit the billing ledger schema without a migration file."],
        io.StringIO(),
    ) == 0
    assert cli.main(
        ["lock", "Deployment uses uv tool install for all host releases."],
        io.StringIO(),
    ) == 0
    return db


def test_antigravity_hooks_end_to_end_session_preinvocation_pretool_stop(
    ag_sandbox: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ = ag_sandbox
    _seed_store(tmp_path, monkeypatch)

    # 1. SessionStart
    ss_out = io.StringIO()
    ss_in = io.StringIO(json.dumps({
        "conversationId": "ag-conv-1",
        "workspacePaths": [str(tmp_path)],
        "hookEventName": "SessionStart",
    }))
    assert hook.main_session_start(
        argv=["--host", "antigravity"],
        stdin=ss_in,
        stdout=ss_out,
        stderr=io.StringIO(),
    ) == 0
    ss_json = json.loads(ss_out.getvalue())
    assert "injectSteps" in ss_json
    msg = ss_json["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "billing ledger schema" in msg

    # 2. PreInvocation (UserPromptSubmit)
    pi_out = io.StringIO()
    pi_in = io.StringIO(json.dumps({
        "conversationId": "ag-conv-1",
        "lastUserInput": "How does deployment work for host releases?",
        "workspacePaths": [str(tmp_path)],
        "hookEventName": "PreInvocation",
    }))
    assert hook.main(
        argv=["--host", "antigravity"],
        stdin=pi_in,
        stdout=pi_out,
        stderr=io.StringIO(),
    ) == 0
    pi_json = json.loads(pi_out.getvalue())
    assert "injectSteps" in pi_json
    pi_msg = pi_json["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "uv tool install" in pi_msg

    # 3. PreToolUse lock guard blocks Antigravity edit tools and run_command
    for tool_name, args in (
        ("write_to_file", {"TargetFile": "db/billing_ledger_schema.sql", "CodeContent": "x"}),
        ("replace_file_content", {"TargetFile": "db/billing_ledger_schema.sql"}),
        ("multi_replace_file_content", {"TargetFile": "db/billing_ledger_schema.sql"}),
        ("edit_file", {"Path": "db/billing_ledger_schema.sql"}),
        ("write_file", {"Path": "db/billing_ledger_schema.sql"}),
        ("run_command", {"CommandLine": "sed -i 's/a/b/' db/billing_ledger_schema.sql"}),
    ):
        pt_out = io.StringIO()
        pt_err = io.StringIO()
        pt_in = io.StringIO(json.dumps({
            "conversationId": "ag-conv-1",
            "hookEventName": "PreToolUse",
            "toolCall": {"id": "tc-1", "name": tool_name, "args": args},
        }))
        rc = hook.hook_lock_guard(
            stdin=pt_in, stdout=pt_out, stderr=pt_err, host="antigravity",
        )
        assert rc == 0
        pt_json = json.loads(pt_out.getvalue())
        assert pt_json["decision"] == "deny", (tool_name, pt_json)
        assert "billing ledger schema" in pt_json["reason"]

    # 4. PreToolUse allows unrelated edits and grep_search
    allow_out = io.StringIO()
    allow_in = io.StringIO(json.dumps({
        "conversationId": "ag-conv-1",
        "hookEventName": "PreToolUse",
        "toolCall": {
            "id": "tc-2",
            "name": "grep_search",
            "args": {"Query": "billing_ledger_schema"},
        },
    }))
    assert search_hook.main(
        argv=["--host", "antigravity"],
        stdin=allow_in,
        stdout=allow_out,
        stderr=io.StringIO(),
    ) == 0
    allow_json = json.loads(allow_out.getvalue())
    assert allow_json["decision"] == "allow"

    # 5. Stop
    stop_out = io.StringIO()
    stop_in = io.StringIO(json.dumps({
        "conversationId": "ag-conv-1",
        "hookEventName": "Stop",
    }))
    assert hook.main_stop(
        argv=["--host", "antigravity"],
        stdin=stop_in,
        stdout=stop_out,
        stderr=io.StringIO(),
    ) == 0
    assert json.loads(stop_out.getvalue()) == {}


def test_antigravity_empty_session_start_and_rejected_gemini_hook_flag() -> None:
    empty_out = io.StringIO()
    assert hook.session_start(
        stdin=io.StringIO("{}"),
        stdout=empty_out,
        stderr=io.StringIO(),
        host="antigravity",
    ) == 0
    assert json.loads(empty_out.getvalue()) == {}

    with pytest.raises(SystemExit) as exc:
        hook.main(argv=["--host", "gemini"], stdin=io.StringIO("{}"))
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc2:
        search_hook.main(argv=["--host", "gemini"], stdin=io.StringIO("{}"))
    assert exc2.value.code == 2


def test_feature_status_detects_antigravity_registration(
    ag_sandbox: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aelfrice import feature_status

    monkeypatch.setenv("AELFRICE_DB", str(ag_sandbox / "memory.db"))
    MemoryStore(str(ag_sandbox / "memory.db")).close()
    reg_before = feature_status.registration(None, ag_sandbox)
    assert reg_before["H01"] is False

    assert cli.main(["setup", "--host", "antigravity"], io.StringIO()) == 0
    reg_after = feature_status.registration(None, ag_sandbox)
    assert reg_after["H01"] is True
    assert reg_after["H02"] is True
    assert reg_after["H03"] is True
    assert reg_after["H07"] is True
