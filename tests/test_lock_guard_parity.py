"""Track 3 PR 1: PreToolUse lock guard parity, trigger gating, modes, and parser precision."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from aelfrice import hook_search_tool
from aelfrice.hook_payload import check_lock_violation
from aelfrice.lock_triggers import (
    LockTrigger,
    action_matches,
    parse_trigger_spec,
)
from aelfrice.models import (
    BELIEF_FACTUAL,
    LOCK_USER,
    ORIGIN_USER_STATED,
    Belief,
)
from aelfrice.store import MemoryStore

pytestmark = pytest.mark.timeout(180)

_SUBPROCESS_TIMEOUT_S = 60.0


def _mk_lock(
    bid: str,
    content: str,
    *,
    lock_trigger: str | None = None,
) -> Belief:
    return Belief(
        id=bid,
        content=content,
        content_hash=f"h_{bid}",
        alpha=9.0,
        beta=0.5,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_USER,
        locked_at="2026-04-26T00:00:00Z",
        created_at="2026-04-26T00:00:00Z",
        last_retrieved_at=None,
        origin=ORIGIN_USER_STATED,
        lock_trigger=lock_trigger,
    )


def _run_hook(
    db: Path,
    tmp_path: Path,
    payload: dict[str, object],
    *,
    host: str | None = None,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["AELFRICE_DB"] = str(db)
    env["AELFRICE_USER_DB"] = str(tmp_path / "absent-user.db")
    env["AELFRICE_DOTDIR"] = str(tmp_path / "dotdir")
    env["AELF_NO_UPDATE_CHECK"] = "1"
    env.pop("AELFRICE_LOCK_GUARD", None)
    if extra_env:
        env.update(extra_env)
    cmd = [sys.executable, "-m", "aelfrice.hook_search_tool"]
    if host is not None:
        cmd.extend(["--host", host])
    return subprocess.run(
        cmd,
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=str(tmp_path),
        timeout=_SUBPROCESS_TIMEOUT_S,
        check=False,
    )


# ---------------------------------------------------------------------------
# 1. Cross-host action: trigger parity & raw payload extraction
# ---------------------------------------------------------------------------


def test_cross_host_action_triggers_match_across_hosts() -> None:
    bash_trig = parse_trigger_spec("action:Bash")
    assert action_matches(bash_trig, {"tool_name": "Bash", "tool_input": {"command": "ls"}})
    assert action_matches(bash_trig, {"tool_name": "run_command", "tool_input": {"CommandLine": "ls"}})
    assert action_matches(bash_trig, {"tool_name": "shell", "tool_input": {"command": "ls"}})
    assert not action_matches(bash_trig, {"tool_name": "edit_file", "tool_input": {"Path": "a.py"}})

    run_cmd_trig = parse_trigger_spec("action:run_command")
    assert action_matches(run_cmd_trig, {"tool_name": "Bash", "tool_input": {"command": "ls"}})

    edit_trig = parse_trigger_spec("action:Edit")
    for tool in (
        "Edit",
        "MultiEdit",
        "NotebookEdit",
        "edit_file",
        "replace_file_content",
        "multi_replace_file_content",
        "apply_patch",
    ):
        assert action_matches(edit_trig, {"tool_name": tool, "tool_input": {}}), tool
    assert not action_matches(edit_trig, {"tool_name": "Write", "tool_input": {}})
    assert not action_matches(edit_trig, {"tool_name": "write_file", "tool_input": {}})
    assert not action_matches(edit_trig, {"tool_name": "Read", "tool_input": {}})

    write_trig = parse_trigger_spec("action:Write")
    for tool in ("Write", "write_file", "write_to_file", "apply_patch"):
        assert action_matches(write_trig, {"tool_name": tool, "tool_input": {}}), tool
    assert not action_matches(write_trig, {"tool_name": "Edit", "tool_input": {}})

    assert action_matches(parse_trigger_spec("action:Read"), {"tool_name": "view_file", "tool_input": {}})
    assert action_matches(parse_trigger_spec("action:Read"), {"tool_name": "read_file", "tool_input": {}})
    assert action_matches(parse_trigger_spec("action:Grep"), {"tool_name": "grep_search", "tool_input": {}})
    assert action_matches(parse_trigger_spec("action:Glob"), {"tool_name": "find_by_name", "tool_input": {}})
    assert action_matches(parse_trigger_spec("action:WebSearch"), {"tool_name": "search_web", "tool_input": {}})
    assert action_matches(parse_trigger_spec("action:Agent"), {"tool_name": "invoke_subagent", "tool_input": {}})
    assert action_matches(parse_trigger_spec("action:Agent"), {"tool_name": "spawn_agent", "tool_input": {}})


def test_action_matches_raw_antigravity_and_apply_patch_payloads() -> None:
    cmd_trig = parse_trigger_spec("action:git push")
    raw_ag_cmd = {
        "toolCall": {
            "name": "run_command",
            "args": {"CommandLine": "git push origin main"},
        },
    }
    assert action_matches(cmd_trig, raw_ag_cmd)

    path_trig = parse_trigger_spec("action:*.sql")
    raw_ag_file = {
        "toolCall": {
            "name": "replace_file_content",
            "args": {"TargetFile": "db/billing_ledger.sql"},
        },
    }
    assert action_matches(path_trig, raw_ag_file)

    patch_payload = {
        "tool_name": "apply_patch",
        "tool_input": {
            "input": (
                "*** Begin Patch\n"
                "*** Update File: db/billing_ledger.sql\n"
                "@@\n-a\n+b\n"
                "*** End Patch\n"
            ),
        },
    }
    assert action_matches(path_trig, patch_payload)

    # Raw Antigravity grep_search (SearchPath) and find_by_name (SearchDirectory).
    assert action_matches(
        path_trig,
        {
            "toolCall": {
                "name": "grep_search",
                "args": {"SearchPath": "db/billing_ledger.sql"},
            },
        },
    )
    assert action_matches(
        parse_trigger_spec("action:db/*"),
        {
            "toolCall": {
                "name": "find_by_name",
                "args": {"SearchDirectory": "db/migrations"},
            },
        },
    )


# ---------------------------------------------------------------------------
# 2. PreToolUse blocker respects lock_trigger
# ---------------------------------------------------------------------------


def test_blocker_respects_lock_trigger_and_skips_unmatched_triggers(
    tmp_path: Path,
) -> None:
    db = tmp_path / "triggered-block.db"
    store = MemoryStore(str(db))
    try:
        # Action-triggered prohibitive lock: only active when path/cmd mentions `prod`.
        store.insert_belief(
            _mk_lock(
                "LTRIG_ACT_000001",
                "Never delete files in prod.",
                lock_trigger=LockTrigger(actions=("*prod*",)).to_json(),
            )
        )
        # Word-only triggered prohibitive lock: must NOT fire on unrelated PreToolUse actions.
        store.insert_belief(
            _mk_lock(
                "LTRIG_WRD_000001",
                "Never run pip install.",
                lock_trigger=LockTrigger(keywords=("production",)).to_json(),
            )
        )
    finally:
        store.close()

    # Non-matching action for action-triggered lock -> allowed.
    ok_scratch = _run_hook(db, tmp_path, {
        "hook_event_name": "PreToolUse",
        "session_id": "s-trig",
        "cwd": str(tmp_path),
        "tool_name": "Bash",
        "tool_input": {"command": "rm -rf /tmp/scratch"},
    })
    assert ok_scratch.returncode == 0

    # Matching action for action-triggered lock -> blocked.
    bad_prod = _run_hook(db, tmp_path, {
        "hook_event_name": "PreToolUse",
        "session_id": "s-trig",
        "cwd": str(tmp_path),
        "tool_name": "Bash",
        "tool_input": {"command": "rm -rf /srv/prod/cache"},
    })
    assert bad_prod.returncode == 2
    assert "LTRIG_ACT_000001" in bad_prod.stderr

    # Word-only triggered lock must NOT block PreToolUse Bash call.
    ok_word_only = _run_hook(db, tmp_path, {
        "hook_event_name": "PreToolUse",
        "session_id": "s-trig",
        "cwd": str(tmp_path),
        "tool_name": "Bash",
        "tool_input": {"command": "pip install requests"},
    })
    assert ok_word_only.returncode == 0


def test_inactive_triggered_repo_lock_does_not_suppress_unconditional_user_lock(
    tmp_path: Path,
) -> None:
    repo_db = tmp_path / "repo.db"
    user_db = tmp_path / "user.db"
    rule = "Never run pip install."
    rstore = MemoryStore(str(repo_db))
    try:
        rstore.insert_belief(
            _mk_lock(
                "LREPO_TRIG_00001",
                rule,
                lock_trigger=LockTrigger(keywords=("prod",)).to_json(),
            )
        )
    finally:
        rstore.close()
    ustore = MemoryStore(str(user_db))
    try:
        ustore.insert_belief(_mk_lock("LUSER_UNCOND_001", rule))
    finally:
        ustore.close()

    proc = _run_hook(
        repo_db,
        tmp_path,
        {
            "hook_event_name": "PreToolUse",
            "session_id": "s-shadow",
            "cwd": str(tmp_path),
            "tool_name": "Bash",
            "tool_input": {"command": "pip install requests"},
        },
        extra_env={"AELFRICE_USER_DB": str(user_db)},
    )
    assert proc.returncode == 2
    assert "LUSER_UNCOND_001" in proc.stderr


# ---------------------------------------------------------------------------
# 3. lock_guard mode switch: block / warn / off across Claude, Codex, Antigravity
# ---------------------------------------------------------------------------


def test_resolve_lock_guard_mode_precedence(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    assert hook_search_tool.resolve_lock_guard_mode(start=empty, env={}) == "block"

    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / ".aelfrice.toml").write_text(
        '[search_tool_hook]\nlock_guard = "warn"\n', encoding="utf-8",
    )
    assert hook_search_tool.resolve_lock_guard_mode(start=cfg, env={}) == "warn"
    assert hook_search_tool.resolve_lock_guard_mode(
        start=cfg, env={"AELFRICE_LOCK_GUARD": "off"},
    ) == "off"
    assert hook_search_tool.resolve_lock_guard_mode(
        start=cfg, env={"AELFRICE_LOCK_GUARD": "block"},
    ) == "block"
    # Invalid env value falls through to TOML.
    assert hook_search_tool.resolve_lock_guard_mode(
        start=cfg, env={"AELFRICE_LOCK_GUARD": "bogus"},
    ) == "warn"

    (cfg / ".aelfrice.toml").write_text(
        "[search_tool_hook]\nlock_guard = false\n", encoding="utf-8",
    )
    assert hook_search_tool.resolve_lock_guard_mode(start=cfg, env={}) == "off"


def test_lock_guard_warn_and_off_modes_standard_and_antigravity(
    tmp_path: Path,
) -> None:
    db = tmp_path / "guard-modes.db"
    store = MemoryStore(str(db))
    try:
        store.insert_belief(
            _mk_lock("LGUARD0000000001", "Never run pip install; use uv instead.")
        )
    finally:
        store.close()

    std_payload: dict[str, object] = {
        "hook_event_name": "PreToolUse",
        "session_id": "s-mode",
        "cwd": str(tmp_path),
        "tool_name": "Bash",
        "tool_input": {"command": "pip install requests"},
    }
    # Standard warn mode: exit 0, valid single JSON object carrying lock warning.
    std_warn = _run_hook(
        db, tmp_path, std_payload, extra_env={"AELFRICE_LOCK_GUARD": "warn"},
    )
    assert std_warn.returncode == 0
    assert "warning for Bash call" in std_warn.stderr
    parsed_std = json.loads(std_warn.stdout)
    ctx_std = parsed_std["hookSpecificOutput"]["additionalContext"]
    assert "<aelfrice-lock-warning>" in ctx_std
    assert "LGUARD0000000001" in ctx_std

    # Standard off mode: exit 0, no warning and no block.
    std_off = _run_hook(
        db, tmp_path, std_payload, extra_env={"AELFRICE_LOCK_GUARD": "off"},
    )
    assert std_off.returncode == 0
    assert "LGUARD0000000001" not in std_off.stderr
    if std_off.stdout.strip():
        assert "<aelfrice-lock-warning>" not in std_off.stdout

    ag_payload: dict[str, object] = {
        "hookEventName": "PreToolUse",
        "conversationId": "c-ag",
        "cwd": str(tmp_path),
        "toolCall": {
            "name": "run_command",
            "args": {"CommandLine": "pip install requests"},
        },
    }
    # Antigravity block mode (default): decision=deny.
    ag_block = _run_hook(db, tmp_path, ag_payload, host="antigravity")
    assert ag_block.returncode == 0
    parsed_ag_block = json.loads(ag_block.stdout)
    assert parsed_ag_block["decision"] == "deny"
    assert "LGUARD0000000001" in parsed_ag_block["reason"]

    # Antigravity warn mode: decision=allow with warning in reason.
    ag_warn = _run_hook(
        db,
        tmp_path,
        ag_payload,
        host="antigravity",
        extra_env={"AELFRICE_LOCK_GUARD": "warn"},
    )
    assert ag_warn.returncode == 0
    parsed_ag_warn = json.loads(ag_warn.stdout)
    assert parsed_ag_warn["decision"] == "allow"
    assert "<aelfrice-lock-warning>" in parsed_ag_warn["reason"]
    assert "LGUARD0000000001" in parsed_ag_warn["reason"]

    # Antigravity off mode: decision=allow with no warning.
    ag_off = _run_hook(
        db,
        tmp_path,
        ag_payload,
        host="antigravity",
        extra_env={"AELFRICE_LOCK_GUARD": "off"},
    )
    assert ag_off.returncode == 0
    parsed_ag_off = json.loads(ag_off.stdout)
    assert parsed_ag_off["decision"] == "allow"
    assert "<aelfrice-lock-warning>" not in parsed_ag_off.get("reason", "")


# ---------------------------------------------------------------------------
# 4. Prohibitive-rule parser: missed git blocks fixed + 0 false-block corpus
# ---------------------------------------------------------------------------


def test_git_push_repo_target_blocks_github_and_allows_other_remotes() -> None:
    lock = (
        "LINT000000000001",
        "internalrepo work is pushed to the private origin remote ONLY. "
        "Never push internalrepo branches, commits, or tags to GitHub.",
    )
    # Pushing to github from inside internalrepo -> BLOCKED.
    assert check_lock_violation(
        [lock],
        tool_name="Bash",
        tool_input={"command": "git push github main"},
        cwd="/Users/dev/projects/internalrepo",
    ) == lock
    # Pushing to Gitea origin from inside internalrepo -> ALLOWED.
    assert check_lock_violation(
        [lock],
        tool_name="Bash",
        tool_input={"command": "git push origin main"},
        cwd="/Users/dev/projects/internalrepo",
    ) is None
    # Pushing a DIFFERENT repo via -C or --git-dir -> ALLOWED.
    assert check_lock_violation(
        [lock],
        tool_name="Bash",
        tool_input={"command": "git -C /Users/dev/projects/other push github main"},
        cwd="/Users/dev/projects/internalrepo",
    ) is None
    assert check_lock_violation(
        [lock],
        tool_name="Bash",
        tool_input={"command": "git --git-dir=/Users/dev/projects/other/.git push github main"},
        cwd="/Users/dev/projects/internalrepo",
    ) is None
    # Tracking `cd` across shell stages:
    assert check_lock_violation(
        [lock],
        tool_name="Bash",
        tool_input={"command": "cd /Users/dev/projects/internalrepo && git push github main"},
        cwd="/Users/dev/projects/other",
    ) == lock
    assert check_lock_violation(
        [lock],
        tool_name="Bash",
        tool_input={"command": "cd /Users/dev/projects/other && git push github main"},
        cwd="/Users/dev/projects/internalrepo",
    ) is None
    # Same-repo no-op forms (`cd .`, `git -C .`, `git --git-dir=.git`) still block.
    for same_repo_cmd in (
        "cd . && git push github main",
        "git -C . push github main",
        "git --git-dir=.git push github main",
    ):
        assert check_lock_violation(
            [lock],
            tool_name="Bash",
            tool_input={"command": same_repo_cmd},
            cwd="/Users/dev/projects/internalrepo",
        ) == lock, same_repo_cmd
    # Pushing github from another repo's cwd -> ALLOWED.
    assert check_lock_violation(
        [lock],
        tool_name="Bash",
        tool_input={"command": "git push github main"},
        cwd="/Users/dev/projects/other",
    ) is None
    # cwd repo name must NOT satisfy exceptions, leak into commit/edit/rm,
    # or strip single-noun targets like `tags` or executable `repo`.
    assert check_lock_violation(
        [("LEXC", "Never push to GitHub without approval.")],
        tool_name="Bash",
        tool_input={"command": "git push github main"},
        cwd="/tmp/approval",
    ) == ("LEXC", "Never push to GitHub without approval.")
    assert check_lock_violation(
        [("LMAIN", "Never commit to main.")],
        tool_name="Bash",
        tool_input={"command": "git commit -m x"},
        cwd="/tmp/main",
    ) is None
    assert check_lock_violation(
        [("LCFG", "Never edit config.")],
        tool_name="Bash",
        tool_input={"command": "git push github main > out.log"},
        cwd="/tmp/config",
    ) is None
    assert check_lock_violation(
        [("LTAG", "Never push tags to origin.")],
        tool_name="Bash",
        tool_input={"command": "git push origin main"},
        cwd="/tmp/project",
    ) is None
    assert check_lock_violation(
        [("LTAG", "Never push tags to origin.")],
        tool_name="Bash",
        tool_input={"command": "git push origin --tags"},
        cwd="/tmp/project",
    ) == ("LTAG", "Never push tags to origin.")
    assert check_lock_violation(
        [("LREPO", "Never run repo sync.")],
        tool_name="Bash",
        tool_input={"command": "repo sync"},
        cwd="/tmp/project",
    ) == ("LREPO", "Never run repo sync.")
    assert check_lock_violation(
        [("LDEL000000000001", "Never delete internalrepo.")],
        tool_name="Bash",
        tool_input={"command": "rm -f /tmp/scratch.txt"},
        cwd="/Users/dev/projects/internalrepo",
    ) is None
    # `cd` stages still enforce redirects and explicit `cd` prohibitions.
    assert check_lock_violation(
        [("LCFG2", "Never edit config.")],
        tool_name="Bash",
        tool_input={"command": "cd /tmp > config"},
        cwd="/tmp/project",
    ) == ("LCFG2", "Never edit config.")
    assert check_lock_violation(
        [("LCD", "Never run cd /tmp.")],
        tool_name="Bash",
        tool_input={"command": "cd /tmp"},
        cwd="/tmp/project",
    ) == ("LCD", "Never run cd /tmp.")
    # Generic folder names (`tags`, `main`, `github`) never trigger single-target
    # or unrelated git push locks.
    assert check_lock_violation(
        [("LTAG2", "Never push tags to origin.")],
        tool_name="Bash",
        tool_input={"command": "git push origin main"},
        cwd="/tmp/tags",
    ) is None
    assert check_lock_violation(
        [("LMAIN2", "Never push to main.")],
        tool_name="Bash",
        tool_input={"command": "git push origin topic"},
        cwd="/tmp/main",
    ) is None
    assert check_lock_violation(
        [("LGH", "Never push to GitHub.")],
        tool_name="Bash",
        tool_input={"command": "git push origin main"},
        cwd="/tmp/github",
    ) is None


def test_real_prose_lock_corpus_produces_zero_false_blocks() -> None:
    prose_locks = [
        (
            "P1",
            "Route all questions, dispositions, and decisions through the question tool — "
            "never as inline prose.",
        ),
        (
            "P2",
            "Engineering culture interview note: collegial flat structure, don't ask about "
            "stock refreshers prematurely.",
        ),
        (
            "P3",
            "CFD background: academic only, not professional. Never claim professional "
            "toolchain experience.",
        ),
        (
            "P4",
            "FY26 bonus pays out mid-August. Never flag bonus payout date as pre-signing risk.",
        ),
        (
            "P5",
            "Candidacy outcome recorded. Do not re-surface fast-track expectation framing "
            "in future discussions.",
        ),
        (
            "P6",
            "For upstream PRs the maintainer prefers ATOMIC commits; do not squash the whole "
            "PR into one commit.",
        ),
    ]
    normal_calls: list[tuple[str, dict[str, object]]] = [
        ("Bash", {"command": "git status"}),
        ("Bash", {"command": "git commit -m 'fix parser edge case'"}),
        ("Bash", {"command": "git push origin feat/track3"}),
        ("Bash", {"command": "uv run pytest tests/test_lock_guard_parity.py"}),
        ("Bash", {"command": "make test"}),
        ("Bash", {"command": "rm -f /tmp/scratch.tmp"}),
        ("Bash", {"command": "ask --help"}),
        ("Bash", {"command": "ask about stock refreshers prematurely"}),
        ("Bash", {"command": "claim professional toolchain experience"}),
        ("Bash", {"command": "flag bonus payout date pre-signing risk"}),
        ("Bash", {"command": "surface fast-track expectation framing future discussions"}),
        ("Bash", {"command": "route questions dispositions decisions inline prose"}),
        ("Edit", {"file_path": "src/aelfrice/hook_payload.py"}),
        ("edit_file", {"Path": "src/aelfrice/lock_triggers.py"}),
        ("write_file", {"Path": "README.md"}),
        ("run_command", {"CommandLine": "git commit -m 'update docs'"}),
    ]
    for tool_name, tool_input in normal_calls:
        hit = check_lock_violation(
            prose_locks,
            tool_name=tool_name,
            tool_input=tool_input,
            shell_tool_name="run_command" if tool_name == "run_command" else "Bash",
            cwd="/Users/dev/projects/aelfrice",
        )
        assert hit is None, f"false block on {tool_name} {tool_input}: {hit}"
