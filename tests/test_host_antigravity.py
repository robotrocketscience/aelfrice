"""Antigravity host support (`--host antigravity`) tests."""
from __future__ import annotations

import io
import json
import os
import re
import sys
from pathlib import Path

import pytest

import aelfrice.auto_install as auto_install
import aelfrice.cli as cli
import aelfrice.hook as hook
import aelfrice.hook_agent_context as agent_context_hook
import aelfrice.hook_search_tool as search_hook
import aelfrice.setup as setup_mod
import aelfrice.transcript_logger as transcript_logger
from aelfrice.host_antigravity import (
    ANTIGRAVITY_PRE_TOOL_MATCHER,
    ANTIGRAVITY_SUBAGENT_MATCHER,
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
from aelfrice.models import (
    BELIEF_FACTUAL,
    LOCK_NONE,
    LOCK_USER,
    ORIGIN_AGENT_INFERRED,
    ORIGIN_USER_STATED,
    Belief,
)
from aelfrice.search_tool_names import ANTIGRAVITY_SEARCH_TOOL_NAMES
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
        "PostToolUse",
        "Stop",
    }
    assert len(desired["SessionStart"]) == 1  # type: ignore[arg-type]
    assert len(desired["PreInvocation"]) == 2  # type: ignore[arg-type]
    assert len(desired["Stop"]) == 2  # type: ignore[arg-type]
    for flat_event in ("SessionStart", "PreInvocation", "Stop"):
        handlers = desired[flat_event]
        assert isinstance(handlers, list) and handlers
        for h in handlers:
            assert h["type"] == "command"
            assert "--host antigravity" in str(h["command"])
            assert isinstance(h["timeout"], int) and h["timeout"] > 0

    pre_inv_cmds = " ".join(
        str(h["command"]) for h in desired["PreInvocation"]  # type: ignore[attr-defined]
    )
    stop_cmds = " ".join(
        str(h["command"]) for h in desired["Stop"]  # type: ignore[attr-defined]
    )
    assert "aelf-hook" in pre_inv_cmds
    assert "aelf-transcript-logger" in pre_inv_cmds
    assert "aelf-stop-hook" in stop_cmds
    assert "aelf-transcript-logger" in stop_cmds

    pre_tool = desired["PreToolUse"]
    assert isinstance(pre_tool, list) and len(pre_tool) == 2
    assert pre_tool[0]["matcher"] == ANTIGRAVITY_PRE_TOOL_MATCHER
    assert re.search(str(pre_tool[0]["matcher"]), "search_web") is not None
    assert "search_web" in ANTIGRAVITY_SEARCH_TOOL_NAMES
    assert len(pre_tool[0]["hooks"]) == 1
    assert "--host antigravity" in str(pre_tool[0]["hooks"][0]["command"])
    assert "aelf-search-tool-hook" in str(pre_tool[0]["hooks"][0]["command"])

    assert pre_tool[1]["matcher"] == ANTIGRAVITY_SUBAGENT_MATCHER
    assert pre_tool[1]["matcher"] == "invoke_subagent"
    assert len(pre_tool[1]["hooks"]) == 1
    assert "--host antigravity" in str(pre_tool[1]["hooks"][0]["command"])
    assert "aelf-agent-context-hook" in str(pre_tool[1]["hooks"][0]["command"])

    post_tool = desired["PostToolUse"]
    assert isinstance(post_tool, list) and len(post_tool) == 1
    assert post_tool[0]["matcher"] == ANTIGRAVITY_SUBAGENT_MATCHER
    assert len(post_tool[0]["hooks"]) == 1
    assert "--host antigravity" in str(post_tool[0]["hooks"][0]["command"])
    assert "aelf-subagent-stop-hook" in str(post_tool[0]["hooks"][0]["command"])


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
    assert reg_after["H04"] is True
    assert reg_after["H06"] is True
    assert reg_after["H07"] is True
    assert reg_after["H10"] is True


def _seed_row(
    st: MemoryStore,
    bid: str,
    content: str,
    *,
    locked: bool = False,
) -> None:
    st.insert_belief(
        Belief(
            id=bid,
            content=content,
            content_hash=f"h_{bid}",
            alpha=9.0 if locked else 1.0,
            beta=0.5 if locked else 1.0,
            type=BELIEF_FACTUAL,
            lock_level=LOCK_USER if locked else LOCK_NONE,
            locked_at="2026-04-27T00:00:00Z" if locked else None,
            created_at="2026-04-27T00:00:00Z",
            last_retrieved_at=None,
            origin=ORIGIN_USER_STATED if locked else ORIGIN_AGENT_INFERRED,
        )
    )


def test_antigravity_preinvocation_preserves_search_first_retry_key_and_prohibitive_lock_2135(
    ag_sandbox: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bug #1 (#2135): PreInvocation before model retry must not wipe search-first retry key,
    only a new user prompt resets it, and #2041 prohibitive locks still block every retry.
    """
    _ = ag_sandbox
    db = tmp_path / "memory.db"
    monkeypatch.setenv("AELFRICE_DB", str(db))
    monkeypatch.setenv("AELFRICE_TRANSCRIPTS_DIR", str(tmp_path / "transcripts"))
    st = MemoryStore(str(db))
    _seed_row(st, "SF_ALPHA01", "alpha_ledger uses token bucket rate limiting in gateway.")
    _seed_row(st, "SF_BETA002", "beta_cache uses TTL eviction every thirty seconds.")
    _seed_row(
        st,
        "LOCK_2041",
        "Never edit the billing ledger schema without a migration file.",
        locked=True,
    )
    st.close()

    def _fire_preinvocation(prompt: str, inv: int | None = None) -> dict[str, object]:
        payload: dict[str, object] = {
            "conversationId": "ag-retry-sess",
            "lastUserInput": prompt,
            "workspacePaths": [str(tmp_path)],
            "hookEventName": "PreInvocation",
        }
        if inv is not None:
            payload["invocationNum"] = inv
        out = io.StringIO()
        assert hook.run_user_prompt_submit(
            stdin=io.StringIO(json.dumps(payload)),
            stdout=out,
            stderr=io.StringIO(),
            host="antigravity",
        ) == 0
        return json.loads(out.getvalue())

    def _fire_pretool(tool_name: str, args: dict[str, object]) -> dict[str, object]:
        out = io.StringIO()
        assert search_hook.main(
            argv=["--host", "antigravity"],
            stdin=io.StringIO(json.dumps({
                "conversationId": "ag-retry-sess",
                "hookEventName": "PreToolUse",
                "toolCall": {"id": "tc-1", "name": tool_name, "args": args},
            })),
            stdout=out,
            stderr=io.StringIO(),
        ) == 0
        return json.loads(out.getvalue())

    import sqlite3

    def _audit_count() -> int:
        audit_path = hook._audit_path_for_db(db)
        return len(hook.read_hook_audit(audit_path)) if audit_path.exists() else 0

    def _inj_count() -> int:
        with sqlite3.connect(str(db)) as conn:
            return int(conn.execute("SELECT COUNT(*) FROM injection_events").fetchone()[0])

    # 1. Initial user prompt PreInvocation (unrelated topic) -> search_first blocks grep_search once.
    first_pre = _fire_preinvocation("Inspect repository layout overview", inv=0)
    assert "<aelfrice-memory>" in json.dumps(first_pre)
    audit_after_p1 = _audit_count()
    inj_after_p1 = _inj_count()
    assert audit_after_p1 == 1
    assert inj_after_p1 >= 1
    first_grep = _fire_pretool("grep_search", {"Query": "alpha_ledger"})
    assert first_grep["decision"] == "deny"
    assert "alpha_ledger uses token bucket rate limiting" in str(first_grep["reason"])

    # 2. Same-prompt PreInvocation fires before the model retries grep_search -> retry passes,
    #    and the continuation PreInvocation itself emits {} with zero extra audit/exposure rows (#2189)!
    cont1 = _fire_preinvocation("Inspect repository layout overview", inv=1)
    assert cont1 == {}
    assert _audit_count() == audit_after_p1
    assert _inj_count() == inj_after_p1
    retry_grep = _fire_pretool("grep_search", {"Query": "alpha_ledger"})
    assert retry_grep["decision"] == "allow"

    # 3. Same guarantee for search_web even when invocationNum is omitted!
    first_web = _fire_pretool("search_web", {"Query": "beta_cache"})
    assert first_web["decision"] == "deny"
    assert "beta_cache uses TTL eviction" in str(first_web["reason"])
    cont_none = _fire_preinvocation("Inspect repository layout overview", inv=None)
    assert cont_none == {}
    assert _audit_count() == audit_after_p1
    assert _inj_count() == inj_after_p1
    retry_web = _fire_pretool("search_web", {"Query": "beta_cache"})
    assert retry_web["decision"] == "allow"

    # 4. #2041 prohibitive lock ALWAYS blocks on every retry, even across PreInvocation,
    #    and same-prompt PreInvocation does not reset the per-turn Bash fire count.
    from aelfrice.session_ring import (
        read_bash_fire_state,
        read_search_first_state,
        record_bash_fire,
    )

    assert {"grep_search:alpha_ledger", "search_web:beta_cache"} <= read_search_first_state(
        "ag-retry-sess"
    )["retry_keys"]
    assert record_bash_fire("ag-retry-sess")["fires"] == 1

    lock_try1 = _fire_pretool(
        "write_to_file",
        {"TargetFile": "db/billing_ledger_schema.sql", "CodeContent": "-- edit"},
    )
    assert lock_try1["decision"] == "deny"
    assert "billing ledger schema" in str(lock_try1["reason"])
    cont2 = _fire_preinvocation("Inspect repository layout overview", inv=2)
    assert cont2 == {}
    assert _audit_count() == audit_after_p1
    assert _inj_count() == inj_after_p1
    assert read_bash_fire_state("ag-retry-sess")["fires"] == 1
    lock_try2 = _fire_pretool(
        "write_to_file",
        {"TargetFile": "db/billing_ledger_schema.sql", "CodeContent": "-- edit"},
    )
    assert lock_try2["decision"] == "deny"
    assert "billing ledger schema" in str(lock_try2["reason"])

    # 5. New user prompt resets search-first retry keys, seen_ids, and Bash turn counter.
    st2 = MemoryStore(str(db))
    _seed_row(st2, "SF_ALPHA02", "alpha_ledger v2 supports sliding window rate limiting.")
    st2.close()

    second_pre = _fire_preinvocation("Switch to another task entirely", inv=0)
    assert "<aelfrice-memory>" in json.dumps(second_pre)
    assert _audit_count() == audit_after_p1 + 1
    sf_after_reset = read_search_first_state("ag-retry-sess")
    assert sf_after_reset["retry_keys"] == set()
    # SF_ALPHA01 and SF_BETA002 were cleared on the new prompt; only LOCK_2041
    # (emitted by the new prompt's own PreInvocation) is in seen_ids.
    assert "SF_ALPHA01" not in sf_after_reset["seen_ids"]
    assert "SF_BETA002" not in sf_after_reset["seen_ids"]
    assert read_bash_fire_state("ag-retry-sess")["fires"] == 0
    reset_grep = _fire_pretool("grep_search", {"Query": "alpha_ledger"})
    assert reset_grep["decision"] == "deny"


def test_antigravity_search_web_invoke_subagent_and_transcript_logger_parity(
    ag_sandbox: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Parity #3 (#2135): kills mutants dropping search_web or renaming invoke_subagent."""
    _ = ag_sandbox
    db = tmp_path / "memory.db"
    monkeypatch.setenv("AELFRICE_DB", str(db))
    monkeypatch.setenv("AELFRICE_TRANSCRIPTS_DIR", str(tmp_path / "transcripts"))
    st = MemoryStore(str(db))
    _seed_row(st, "LOCK_SUB01", "LOCKED_RULE: always migrate schema safely.", locked=True)
    _seed_row(
        st,
        "L1_SUB0002",
        "UNLOCKEd_L1_MEMORY: canary note that must stay off subagent spawn.",
        locked=False,
    )
    st.close()

    # Mutant killer 1: search_web in ANTIGRAVITY_SEARCH_TOOL_NAMES & matcher & normalization
    assert "search_web" in ANTIGRAVITY_SEARCH_TOOL_NAMES
    norm_web = normalize_hook_payload(
        {
            "conversationId": "conv-web",
            "hookEventName": "PreToolUse",
            "toolCall": {"name": "search_web", "args": {"Query": "canary"}},
        },
        host="antigravity",
    )
    assert norm_web["tool_name"] == "search_web"
    assert norm_web["tool_input"]["query"] == "canary"

    desired = desired_antigravity_hooks()
    pre_tool_groups = desired["PreToolUse"]
    assert isinstance(pre_tool_groups, list)
    search_matcher = str(pre_tool_groups[0]["matcher"])
    subagent_matcher = str(pre_tool_groups[1]["matcher"])
    assert re.fullmatch(search_matcher, "search_web") is not None
    # Mutant killer 2: invoke_subagent matcher must match "invoke_subagent"
    assert re.fullmatch(subagent_matcher, "invoke_subagent") is not None
    assert subagent_matcher == "invoke_subagent"

    # Prompt alias ("prompt", ("Prompt",)) + invoke_subagent overwrite & #1949 locks-only
    norm_sub = normalize_hook_payload(
        {
            "conversationId": "conv-sub",
            "hookEventName": "PreToolUse",
            "toolCall": {"name": "invoke_subagent", "args": {"Prompt": "Audit canary"}},
        },
        host="antigravity",
    )
    assert norm_sub["tool_input"]["prompt"] == "Audit canary"

    sub_out = io.StringIO()
    assert agent_context_hook.main(
        argv=["--host", "antigravity"],
        stdin=io.StringIO(json.dumps({
            "conversationId": "conv-sub",
            "hookEventName": "PreToolUse",
            "toolCall": {
                "id": "tc-sub",
                "name": "invoke_subagent",
                "args": {"Prompt": "Audit canary"},
            },
        })),
        stdout=sub_out,
        stderr=io.StringIO(),
    ) == 0
    sub_json = json.loads(sub_out.getvalue())
    assert sub_json["decision"] == "allow"
    rewritten_prompt = str(sub_json["overwrite"]["Prompt"])
    assert "LOCKED_RULE: always migrate schema safely." in rewritten_prompt
    assert "UNLOCKEd_L1_MEMORY" not in rewritten_prompt
    assert rewritten_prompt.endswith("\n\nAudit canary")

    # Idempotency + auto skip on invoke_subagent both emit plain allow without overwrite
    already_out = io.StringIO()
    assert agent_context_hook.main(
        argv=["--host", "antigravity"],
        stdin=io.StringIO(json.dumps({
            "conversationId": "conv-sub",
            "hookEventName": "PreToolUse",
            "toolCall": {
                "name": "invoke_subagent",
                "args": {"Prompt": rewritten_prompt},
            },
        })),
        stdout=already_out,
        stderr=io.StringIO(),
    ) == 0
    assert json.loads(already_out.getvalue()) == {"decision": "allow"}

    auto_out = io.StringIO()
    assert agent_context_hook.main(
        argv=["--host", "antigravity"],
        stdin=io.StringIO(json.dumps({
            "conversationId": "conv-sub",
            "hookEventName": "PreToolUse",
            "permission_mode": "auto",
            "toolCall": {"name": "invoke_subagent", "args": {"Prompt": "Audit"}},
        })),
        stdout=auto_out,
        stderr=io.StringIO(),
    ) == 0
    assert json.loads(auto_out.getvalue()) == {"decision": "allow"}

    # Transcript logger --host antigravity works on PreInvocation and Stop with {}\n stdout
    tdir = tmp_path / "transcripts"
    monkeypatch.setenv("AELFRICE_TRANSCRIPTS_DIR", str(tdir))
    tl_pre_out = io.StringIO()
    tl_pre_err = io.StringIO()
    assert transcript_logger.main(
        argv=["--host", "antigravity"],
        stdin=io.StringIO(json.dumps({
            "conversationId": "conv-tl",
            "hookEventName": "PreInvocation",
            "lastUserInput": "Check Antigravity turn logging.",
        })),
        stdout=tl_pre_out,
        stderr=tl_pre_err,
    ) == 0
    assert json.loads(tl_pre_out.getvalue()) == {}
    assert tl_pre_err.getvalue() == ""

    tl_stop_out = io.StringIO()
    tl_stop_err = io.StringIO()
    assert transcript_logger.main(
        argv=["--host", "antigravity"],
        stdin=io.StringIO(json.dumps({
            "conversationId": "conv-tl",
            "hookEventName": "Stop",
        })),
        stdout=tl_stop_out,
        stderr=tl_stop_err,
    ) == 0
    assert json.loads(tl_stop_out.getvalue()) == {}
    assert tl_stop_err.getvalue() == ""
    turns_lines = [
        json.loads(line)
        for line in (tdir / transcript_logger.TURNS_FILENAME).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["role"] for r in turns_lines] == ["user", "assistant"]
    assert turns_lines[0]["text"] == "Check Antigravity turn logging."

    # Doctor detects missing invoke_subagent / transcript-logger handlers when stripped
    hooks_file = ag_sandbox / ".gemini" / "config" / "hooks.json"
    install_antigravity_hooks(hooks_file)
    assert doctor_antigravity(hooks_file.parent).missing_handlers == []
    doc = json.loads(hooks_file.read_text(encoding="utf-8"))
    doc["aelfrice"]["PreToolUse"] = [doc["aelfrice"]["PreToolUse"][0]]
    doc["aelfrice"]["PreInvocation"] = [doc["aelfrice"]["PreInvocation"][0]]
    hooks_file.write_text(json.dumps(doc), encoding="utf-8")
    broken = doctor_antigravity(hooks_file.parent)
    assert "PreToolUse:aelf-agent-context-hook" in broken.missing_handlers
    assert "PreInvocation:aelf-transcript-logger" in broken.missing_handlers


def test_resolve_hook_host_ignores_positional_argv_and_hook_states_antigravity_opt_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Implicit sys.argv fallback ignores positional script args, and Antigravity
    rows do not keep H06/H10 set on when only Claude is opted out and Antigravity
    hooks are absent (#2135)."""
    from aelfrice import feature_status
    from aelfrice.hosts import resolve_hook_host

    monkeypatch.setattr(sys, "argv", ["script", "/tmp/reads", "a", "2.0", "15.0"])
    assert resolve_hook_host(None) == "claude"
    monkeypatch.setattr(
        sys, "argv", ["script", "--host", "antigravity", "/tmp/reads", "a"],
    )
    assert resolve_hook_host(None) == "antigravity"

    home = tmp_path / "home"
    (home / ".aelfrice").mkdir(parents=True)
    (home / ".aelfrice" / "opt-out-hooks.json").write_text(
        json.dumps({"opt_out_hosts": ["claude"]}),
        encoding="utf-8",
    )
    ag_hooks = home / ".gemini" / "config" / "hooks.json"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("AELFRICE_ANTIGRAVITY_HOME", str(ag_hooks.parent))
    monkeypatch.setenv("AELFRICE_CODEX_HOME", str(home / ".codex"))

    states_absent = feature_status.hook_states(
        tmp_path, home, os.environ, project=tmp_path,
    )
    assert states_absent["H06"] == (False, False)
    assert states_absent["H10"] == (False, False)

    install_antigravity_hooks(ag_hooks)
    states_present = feature_status.hook_states(
        tmp_path, home, os.environ, project=tmp_path,
    )
    assert states_present["H06"] == (True, True)
    assert states_present["H10"] == (True, True)


def test_antigravity_onboard_skill_pins_flash_model(tmp_path: Path) -> None:
    """Antigravity aelf-onboard skill explicitly pins Model=\"flash\" rather than flash_lite."""
    skills_dir = tmp_path / "skills"
    install_antigravity_skills(skills_dir)
    onboard_path = skills_dir / "aelf-onboard" / "SKILL.md"
    assert onboard_path.is_file()
    onboard_text = onboard_path.read_text(encoding="utf-8")
    assert 'Model="flash"' in onboard_text
    assert "do not use `flash_lite`" in onboard_text

    status_text = (skills_dir / "aelf-status" / "SKILL.md").read_text(encoding="utf-8")
    assert 'Model="flash"' not in status_text


def test_antigravity_preinvocation_gates_continuations_and_compaction_reinject_2189(
    ag_sandbox: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #2189: Antigravity PreInvocation injects only once per user prompt (plus compaction)."""
    import sqlite3
    from datetime import datetime, timezone

    _ = ag_sandbox
    db = tmp_path / "memory.db"
    monkeypatch.setenv("AELFRICE_DB", str(db))
    monkeypatch.setenv("AELFRICE_TRANSCRIPTS_DIR", str(tmp_path / "transcripts"))
    st = MemoryStore(str(db))
    _seed_row(st, "GATE_ALPHA_01", "alpha_service gateway uses token bucket rate limiting.")
    _seed_row(st, "GATE_BETA_002", "beta_queue worker pool drains jobs on shutdown.")
    _seed_row(
        st,
        "GATE_LOCK_003",
        "Never deploy billing changes without running schema checks.",
        locked=True,
    )
    st.close()

    _UNSET = object()

    def _fire_preinvocation(
        prompt: str, inv: object = _UNSET, *, prompt_id: str | None = None,
    ) -> dict[str, object]:
        payload: dict[str, object] = {
            "conversationId": "ag-2189-sess",
            "lastUserInput": prompt,
            "workspacePaths": [str(tmp_path)],
            "hookEventName": "PreInvocation",
        }
        if inv is not _UNSET:
            payload["invocationNum"] = inv
        if prompt_id is not None:
            payload["promptId"] = prompt_id
        out = io.StringIO()
        assert hook.run_user_prompt_submit(
            stdin=io.StringIO(json.dumps(payload)),
            stdout=out,
            stderr=io.StringIO(),
            host="antigravity",
        ) == 0
        return json.loads(out.getvalue())

    def _audit_count() -> int:
        audit_path = hook._audit_path_for_db(db)
        return len(hook.read_hook_audit(audit_path)) if audit_path.exists() else 0

    def _db_counts() -> tuple[int, float]:
        with sqlite3.connect(str(db)) as conn:
            inj = conn.execute("SELECT COUNT(*) FROM injection_events").fetchone()[0]
            alpha = conn.execute(
                "SELECT alpha FROM beliefs WHERE id = 'GATE_ALPHA_01'",
            ).fetchone()[0]
        return int(inj), float(alpha)

    # 1. invocationNum=0 injects <aelfrice-memory> and records audit + exposure.
    first = _fire_preinvocation("Check alpha_service gateway retry", inv=0)
    assert "<aelfrice-memory>" in json.dumps(first)
    assert "alpha_service" in json.dumps(first)
    audit_after_first = _audit_count()
    inj_after_first, alpha_after_first = _db_counts()
    assert audit_after_first == 1
    assert inj_after_first >= 1

    # 2. Continuations (invocationNum > 0) return {} and skip audit, exposure, feedback, and /aelf:.
    cont_praise = _fire_preinvocation("thanks, great catch! Check alpha_service", inv=1)
    assert cont_praise == {}
    assert _audit_count() == audit_after_first
    assert _db_counts() == (inj_after_first, alpha_after_first)

    cont_cmd = _fire_preinvocation("/aelf status", inv=2)
    assert cont_cmd == {}
    assert _audit_count() == audit_after_first
    assert _db_counts() == (inj_after_first, alpha_after_first)

    # Background wakeups can reuse the same text with a reset invocation counter.
    assert _fire_preinvocation("Check alpha_service gateway retry", inv=0) == {}
    assert _db_counts() == (inj_after_first, alpha_after_first)

    # 3. Absent or malformed invocationNum falls back to prompt_key dedup.
    for bad_inv in (_UNSET, None, "1", True, -1):
        dup_out = _fire_preinvocation("Check alpha_service gateway retry", inv=bad_inv)
        assert dup_out == {}
    assert _audit_count() == audit_after_first

    new_fallback = _fire_preinvocation("Check beta_queue worker pool", inv=None)
    assert "<aelfrice-memory>" in json.dumps(new_fallback)
    assert "beta_queue" in json.dumps(new_fallback)
    assert _fire_preinvocation("Check beta_queue worker pool", inv="not-an-int") == {}

    # 4. PreCompact arms one-shot mid-turn re-injection, consumed by next PreInvocation.
    assert hook.pre_compact(
        stdin=io.StringIO(json.dumps({"conversationId": "ag-2189-sess"})),
        stdout=io.StringIO(),
        stderr=io.StringIO(),
    ) == 0
    reinject_pc = _fire_preinvocation("Check beta_queue worker pool", inv=3)
    assert "<aelfrice-memory>" in json.dumps(reinject_pc)
    assert _fire_preinvocation("Check beta_queue worker pool", inv=4) == {}

    # 5. SessionStart(source="compact") also arms one-shot mid-turn re-injection.
    assert hook.session_start(
        stdin=io.StringIO(
            json.dumps({"conversationId": "ag-2189-sess", "source": "compact"}),
        ),
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        host="antigravity",
    ) == 0
    reinject_ss = _fire_preinvocation("Check beta_queue worker pool", inv=5)
    assert "<aelfrice-memory>" in json.dumps(reinject_ss)
    assert _fire_preinvocation("Check beta_queue worker pool", inv=6) == {}

    # 6. Non-compaction SessionStart resets turn state with needs_reinject=False.
    assert hook.session_start(
        stdin=io.StringIO(
            json.dumps({"conversationId": "ag-2189-sess", "source": "startup"}),
        ),
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        host="antigravity",
    ) == 0
    assert _fire_preinvocation("Check beta_queue worker pool", inv=3) == {}
    prompt = "Check beta_queue worker pool"
    assert _fire_preinvocation(prompt, inv=0, prompt_id="first")
    assert _fire_preinvocation(prompt, inv=0, prompt_id="first") == {}
    assert _fire_preinvocation(prompt, inv=0) == {}
    assert _fire_preinvocation(prompt, inv=0, prompt_id="second")
    _ = datetime.now(timezone.utc)


def test_antigravity_transcript_logger_skips_preinvocation_continuations_2189(
    ag_sandbox: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #2189: transcript_logger drops PreInvocation continuations and window-free dupes."""
    from datetime import datetime, timedelta, timezone

    _ = ag_sandbox
    db = tmp_path / "memory.db"
    tdir = tmp_path / "transcripts"
    monkeypatch.setenv("AELFRICE_DB", str(db))
    monkeypatch.setenv("AELFRICE_TRANSCRIPTS_DIR", str(tdir))
    MemoryStore(str(db)).close()

    def _log_pre(prompt: str, *, inv: object = ...) -> dict[str, object]:
        payload: dict[str, object] = {
            "conversationId": "ag-tl-2189",
            "hookEventName": "PreInvocation",
            "lastUserInput": prompt,
        }
        if inv is not ...:
            payload["invocationNum"] = inv
        out = io.StringIO()
        assert transcript_logger.main(
            argv=["--host", "antigravity"],
            stdin=io.StringIO(json.dumps(payload)),
            stdout=out,
            stderr=io.StringIO(),
        ) == 0
        return json.loads(out.getvalue())

    turns_file = tdir / transcript_logger.TURNS_FILENAME

    def _rows() -> list[dict[str, object]]:
        return [
            json.loads(line)
            for line in turns_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    # 1. invocationNum=0 logs the user prompt once.
    assert _log_pre("First real user prompt", inv=0) == {}
    rows = _rows()
    assert len(rows) == 1
    assert rows[0]["text"] == "First real user prompt"

    # 2. Continuations (invocationNum > 0) are skipped before touching turns.jsonl.
    assert _log_pre("First real user prompt", inv=1) == {}
    assert _log_pre("Tool-loop continuation payload", inv=2) == {}
    assert len(_rows()) == 1

    # 3. Backdate previous row beyond DUP_WINDOW_SECONDS; omitted invocationNum still deduplicates.
    old_ts = (datetime.now(timezone.utc) - timedelta(seconds=60)).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows[0]["ts"] = old_ts
    turns_file.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")

    assert _log_pre("First real user prompt") == {}
    assert len(_rows()) == 1

    # 4. Distinct prompt without invocationNum logs once, and explicit invocationNum=0 after window logs again.
    assert _log_pre("Second distinct user prompt") == {}
    rows = _rows()
    assert len(rows) == 2
    assert rows[1]["text"] == "Second distinct user prompt"

    rows[1]["ts"] = old_ts
    turns_file.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8",
    )
    assert _log_pre("Second distinct user prompt", inv=0) == {}
    assert len(_rows()) == 3



def test_antigravity_routes_workspace_store_from_outside_workspace(
    ag_sandbox: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aelfrice.injection_ledger import SEEN_BELIEFS_FILENAME, read_seen_beliefs

    workspace = tmp_path / "workspace"
    store_dir = workspace / "memory"
    store_dir.mkdir(parents=True)
    (workspace / ".aelfrice.toml").write_text('[store]\npath = "memory"\n', encoding="utf-8")
    monkeypatch.chdir(ag_sandbox)
    monkeypatch.delenv("AELFRICE_DB", raising=False)
    monkeypatch.delenv("AELFRICE_TRANSCRIPTS_DIR", raising=False)
    db = store_dir / "memory.db"
    store = MemoryStore(str(db))
    try:
        _seed_row(store, "WORK_LOCK", "Always verify the sapphire gateway release.", locked=True)
        _seed_row(store, "WORK_HIT", "Sapphire gateway certificates rotate before release.")
    finally:
        store.close()

    sid = "workspace-session"
    common = {"conversationId": sid, "workspacePaths": [str(workspace)]}

    def payload(event: str, **extra: object) -> io.StringIO:
        return io.StringIO(json.dumps({**common, **extra, "hookEventName": event}))

    out = io.StringIO()
    assert hook.session_start(
        stdin=payload("SessionStart"), stdout=out, stderr=io.StringIO(), host="antigravity",
    ) == 0
    assert "WORK_LOCK" in out.getvalue()

    out = io.StringIO()
    assert hook.run_user_prompt_submit(
        stdin=payload("PreInvocation", invocationNum=0, lastUserInput="Check sapphire gateway certificates"),
        stdout=out, stderr=io.StringIO(), host="antigravity",
    ) == 0
    assert "WORK_HIT" in out.getvalue()
    assert read_seen_beliefs(sid, path=store_dir / SEEN_BELIEFS_FILENAME) == {"WORK_HIT"}

    out = io.StringIO()
    assert agent_context_hook.main(
        stdin=payload("PreToolUse", toolCall={"name": "invoke_subagent", "args": {"Prompt": "Audit release"}}),
        stdout=out, stderr=io.StringIO(), host="antigravity",
    ) == 0
    assert "WORK_LOCK" in out.getvalue()

    assert hook.pre_compact(stdin=payload("PreCompact"), stderr=io.StringIO()) == 0
    assert not read_seen_beliefs(sid, path=store_dir / SEEN_BELIEFS_FILENAME)

    assert hook.stop(
        stdin=payload("Stop"), stdout=io.StringIO(), stderr=io.StringIO(), host="antigravity",
    ) == 0
    assert not (ag_sandbox / ".aelfrice" / "memory.db").exists()
