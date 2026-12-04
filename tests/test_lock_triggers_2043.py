"""Tests for issue #2043 (IB-29): lock triggers, proposal/approval, and once-per-output dedup."""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from aelfrice.lock_triggers import (
    LockTrigger,
    LockTriggerError,
    action_matches,
    dedup_rules_once,
    lock_fires_on_action,
    lock_fires_on_prompt,
    parse_trigger_spec,
    parse_trigger_specs,
    prompt_matches,
)
from aelfrice.models import (
    BELIEF_FACTUAL,
    LOCK_NONE,
    LOCK_USER,
    ORIGIN_USER_STATED,
    Belief,
)
from aelfrice.store import MemoryStore

pytestmark = pytest.mark.timeout(180)

_SCRIPTS_DIR = Path(sys.executable).parent
_CMD_TIMEOUT = 60


def _script(name: str) -> str:
    for suffix in ("", ".exe", ".cmd", ".bat"):
        candidate = _SCRIPTS_DIR / f"{name}{suffix}"
        if candidate.exists():
            return str(candidate)
    raise AssertionError(f"console script {name} missing in {_SCRIPTS_DIR}")


def _env(tmp_path: Path, name: str = "store") -> dict[str, str]:
    root = tmp_path / name
    (root / "home").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.pop("ANTHROPIC_API_KEY", None)
    env.update(
        HOME=str(root / "home"),
        AELFRICE_DB=str(root / "memory.db"),
        AELFRICE_USER_DB=str(root / "user" / "memory.db"),
        AELFRICE_TRANSCRIPTS_DIR=str(root / "transcripts"),
        AELFRICE_CORE_GATE_BACKGROUND="0",
        AELF_NO_UPDATE_CHECK="1",
    )
    return env


def _run(
    env: dict[str, str], *argv: str, stdin: str | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [_script(argv[0]), *argv[1:]],
        env=env,
        input=stdin,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=_CMD_TIMEOUT,
        cwd=env["HOME"],
        check=False,
    )


def _prompt(env: dict[str, str], session: str, prompt: str) -> str:
    proc = _run(
        env,
        "aelf-hook",
        stdin=json.dumps({
            "hook_event_name": "UserPromptSubmit",
            "session_id": session,
            "prompt": prompt,
            "cwd": env["HOME"],
        }),
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def _pre_tool(
    env: dict[str, str],
    tool_name: str,
    tool_input: dict[str, object],
    *,
    script: str = "aelf-search-tool-hook",
    session: str = "s-tool",
) -> subprocess.CompletedProcess[str]:
    return _run(
        env,
        script,
        stdin=json.dumps({
            "hook_event_name": "PreToolUse",
            "session_id": session,
            "cwd": env["HOME"],
            "tool_name": tool_name,
            "tool_input": tool_input,
        }),
    )


# --- Pure unit tests --------------------------------------------------------


def test_parse_and_match_word_and_action_triggers() -> None:
    trig = parse_trigger_specs(["word:deploy", "word:deploy", "action:Bash"])
    assert trig.keywords == ("deploy",)
    assert trig.actions == ("Bash",)
    raw = trig.to_json()
    assert raw is not None
    assert LockTrigger.from_json(raw) == trig

    assert prompt_matches(trig, "Please deploy to staging.") is True
    assert prompt_matches(trig, "Deployment failed") is False  # word boundary
    assert prompt_matches(trig, "Check billing status.") is False

    assert action_matches(trig, {"tool_name": "Bash", "tool_input": {"command": "ls"}}) is True
    assert action_matches(trig, {"tool_name": "Grep", "tool_input": {"pattern": "x"}}) is False

    next_trig = parse_trigger_spec("next-action")
    assert next_trig.actions == ("next",)
    assert action_matches(next_trig, {"tool_name": "Write", "tool_input": {"file_path": "a.py"}}) is True

    glob_trig = parse_trigger_spec("action:git push*")
    assert action_matches(
        glob_trig,
        {"tool_name": "Bash", "tool_input": {"command": "git push origin main"}},
    ) is True
    assert action_matches(
        glob_trig,
        {"tool_name": "Bash", "tool_input": {"command": "git status"}},
    ) is False

    file_trig = parse_trigger_spec("action:*.sql")
    assert action_matches(
        file_trig,
        {"tool_name": "Edit", "tool_input": {"file_path": "db/migrations/001.sql"}},
    ) is True
    assert action_matches(
        file_trig,
        {"tool_name": "Edit", "tool_input": {"file_path": "src/app.py"}},
    ) is False


@pytest.mark.parametrize("bad", ["", "   ", "deploy", "word:", "action:", "bogus:x"])
def test_invalid_trigger_specs_raise(bad: str) -> None:
    with pytest.raises(LockTriggerError):
        parse_trigger_spec(bad)


def test_dedup_rules_once_keeps_first_id_and_locked_content() -> None:
    trig_word = LockTrigger(keywords=("deploy",)).to_json()
    trig_act = LockTrigger(actions=("Bash",)).to_json()
    b1 = Belief(
        id="id1", content="Rule A", content_hash="h1", alpha=2.0, beta=1.0,
        type=BELIEF_FACTUAL, lock_level=LOCK_USER, locked_at="2026-01-01T00:00:00Z",
        created_at="2026-01-01T00:00:00Z", last_retrieved_at=None,
        origin=ORIGIN_USER_STATED, lock_trigger=trig_word,
    )
    b1_dup_id = Belief(
        id="id1", content="Rule A", content_hash="h1", alpha=2.0, beta=1.0,
        type=BELIEF_FACTUAL, lock_level=LOCK_USER, locked_at="2026-01-01T00:00:00Z",
        created_at="2026-01-01T00:00:00Z", last_retrieved_at=None,
        origin=ORIGIN_USER_STATED, lock_trigger=trig_word,
    )
    b2_same_rule = Belief(
        id="id2", content="Rule A", content_hash="h2", alpha=2.0, beta=1.0,
        type=BELIEF_FACTUAL, lock_level=LOCK_USER, locked_at="2026-01-01T00:00:00Z",
        created_at="2026-01-01T00:00:00Z", last_retrieved_at=None,
        origin=ORIGIN_USER_STATED, lock_trigger=trig_act,
    )
    untrig_a = Belief(
        id="u1", content="Plain lock", content_hash="hu1", alpha=2.0, beta=1.0,
        type=BELIEF_FACTUAL, lock_level=LOCK_USER, locked_at="2026-01-01T00:00:00Z",
        created_at="2026-01-01T00:00:00Z", last_retrieved_at=None,
        origin=ORIGIN_USER_STATED,
    )
    untrig_b = Belief(
        id="u2", content="Plain lock", content_hash="hu2", alpha=2.0, beta=1.0,
        type=BELIEF_FACTUAL, lock_level=LOCK_USER, locked_at="2026-01-01T00:00:00Z",
        created_at="2026-01-01T00:00:00Z", last_retrieved_at=None,
        origin=ORIGIN_USER_STATED,
    )
    unlocked_same = Belief(
        id="id3", content="Rule A", content_hash="h3", alpha=2.0, beta=1.0,
        type=BELIEF_FACTUAL, lock_level=LOCK_NONE, locked_at=None,
        created_at="2026-01-01T00:00:00Z", last_retrieved_at=None,
    )
    out = dedup_rules_once([b1, b1_dup_id, b2_same_rule, untrig_a, untrig_b, unlocked_same])
    assert [b.id for b in out] == ["id1", "u1", "u2", "id3"]


def test_lock_trigger_fires_on_prompt_and_action_helpers() -> None:
    raw = LockTrigger(keywords=("deploy",), actions=("Bash",)).to_json()
    assert lock_fires_on_prompt(raw, "Deploy now") is True
    assert lock_fires_on_prompt(raw, "Check status") is False
    assert lock_fires_on_action(raw, {"tool_name": "Bash", "tool_input": {"command": "ls"}}) is True
    assert lock_fires_on_action(raw, {"tool_name": "Read", "tool_input": {"file_path": "a"}}) is False
    assert lock_fires_on_prompt(None, "anything") is True
    assert lock_fires_on_action(None, {"tool_name": "Read"}) is True


# --- Subprocess tests -------------------------------------------------------


def test_prompt_word_trigger_injected_on_match_and_omitted_otherwise(
    tmp_path: Path,
) -> None:
    env = _env(tmp_path)
    rule = "Run the smoke suite before you deploy."
    proc = _run(env, "aelf", "lock", "--trigger", "word:deploy", rule)
    assert proc.returncode == 0, proc.stderr

    # Matching prompt (even short prompt under the shape gate) receives rule once.
    short_match = _prompt(env, "s-short", "deploy now")
    assert short_match.count(rule) == 1

    # Prompt matching the rule's own text ("smoke suite") but NOT its trigger
    # word ("deploy") must still omit the triggered rule.
    non_trigger_words = _prompt(env, "s-miss-1", "How does the smoke suite work on staging?")
    assert non_trigger_words.count(rule) == 0

    # SessionStart baseline omits triggered locks as well.
    ss = _run(
        env,
        "aelf-session-start-hook",
        stdin=json.dumps({
            "hook_event_name": "SessionStart",
            "session_id": "s-start",
            "source": "startup",
            "cwd": env["HOME"],
        }),
    )
    assert ss.returncode == 0
    assert rule not in ss.stdout


def test_output_matching_trigger_twice_prints_rule_once(tmp_path: Path) -> None:
    env = _env(tmp_path)
    rule = "Verify canary metrics before any rollout."
    proc = _run(
        env,
        "aelf",
        "lock",
        "--trigger",
        "word:rollout",
        "--trigger",
        "word:canary",
        "--trigger",
        "action:Bash",
        "--trigger",
        "action:git push*",
        rule,
    )
    assert proc.returncode == 0, proc.stderr

    # Prompt matches both "rollout" twice and "canary" once -> prints once.
    prompt_out = _prompt(
        env,
        "s-double",
        "Start the canary rollout, monitor the rollout, then finish the rollout.",
    )
    assert prompt_out.count(rule) == 1

    # PreToolUse matches both action:Bash and action:git push* -> prints once.
    tool_proc = _pre_tool(
        env,
        "Bash",
        {"command": "git push origin main"},
    )
    assert tool_proc.returncode == 0, tool_proc.stderr
    assert tool_proc.stdout.count(rule) == 1

    # Search-tool PreToolUse matches action:Bash + search query -> prints once.
    search_rule = "Check index coverage before running rg."
    assert _run(env, "aelf", "lock", "--trigger", "action:Bash", search_rule).returncode == 0
    bash_search = _pre_tool(
        env,
        "Bash",
        {"command": "rg coverage src/"},
        session="s-search-once",
    )
    assert bash_search.returncode == 0
    assert bash_search.stdout.count(search_rule) == 1


def test_proposed_trigger_has_no_effect_until_user_approves(tmp_path: Path) -> None:
    env = _env(tmp_path)
    rule = "Drain connections before restarting workers."

    # Agent proposes trigger on a new statement: no lock written, no firing.
    prop = _run(env, "aelf", "lock", "--propose-trigger", "word:restart", rule)
    assert prop.returncode == 0, prop.stderr
    assert "proposed trigger:" in prop.stdout

    # Before approval: prompt with "restart" must not inject the rule.
    before = _prompt(env, "s-before-approve", "Please restart the billing workers now.")
    assert before.count(rule) == 0

    # `aelf locked` does not list the unapproved proposal as a lock.
    locked_before = _run(env, "aelf", "locked", "--json")
    assert locked_before.returncode == 0
    assert json.loads(locked_before.stdout) == []

    # `aelf lock --proposals` lists the pending proposal.
    listed = _run(env, "aelf", "lock", "--proposals")
    assert listed.returncode == 0
    assert rule in listed.stdout
    assert "word:restart" in listed.stdout

    # User approves by statement (or proposal id) -> lock + trigger take effect.
    approved = _run(env, "aelf", "lock", "--approve-trigger", rule)
    assert approved.returncode == 0, approved.stderr
    assert "approved proposal:" in approved.stdout

    after_match = _prompt(env, "s-after-approve", "Please restart the billing workers now.")
    assert after_match.count(rule) == 1

    after_miss = _prompt(env, "s-after-miss", "Check the ledger balance.")
    assert after_miss.count(rule) == 0


def test_proposed_trigger_on_existing_lock_waits_for_approval_and_can_be_rejected(
    tmp_path: Path,
) -> None:
    env = _env(tmp_path)
    rule = "Tag release candidates before pushing."
    assert _run(env, "aelf", "lock", "--trigger", "action:git push*", rule).returncode == 0

    # Agent proposes adding a prompt-word trigger for the existing lock.
    prop = _run(env, "aelf", "lock", "--propose-trigger", "word:release", rule)
    assert prop.returncode == 0, prop.stderr

    # Unapproved word trigger has no effect on matching prompt.
    before = _prompt(env, "s-existing-before", "Prepare the release notes today.")
    assert before.count(rule) == 0

    # Rejecting clears the pending proposal without altering the existing trigger.
    rejected = _run(env, "aelf", "lock", "--reject-trigger", rule)
    assert rejected.returncode == 0, rejected.stderr
    assert "no pending trigger proposals" in _run(env, "aelf", "lock", "--proposals").stdout

    still_off = _prompt(env, "s-existing-after-reject", "Prepare the release notes today.")
    assert still_off.count(rule) == 0

    # Existing action trigger still works.
    push_proc = _pre_tool(env, "Bash", {"command": "git push origin main"})
    assert push_proc.stdout.count(rule) == 1


def test_next_action_trigger_behavior(tmp_path: Path) -> None:
    env = _env(tmp_path)
    next_rule = "Check clean git status before your next action."
    bash_rule = "Run tests before running shell deploys."
    agent_rule = "Pass repo conventions to dispatched subagents."

    assert _run(env, "aelf", "lock", "--trigger", "next-action", next_rule).returncode == 0
    assert _run(env, "aelf", "lock", "--trigger", "action:Bash", bash_rule).returncode == 0
    assert _run(env, "aelf", "lock", "--trigger", "action:Agent", agent_rule).returncode == 0

    # None of the action-only triggers fire on a user prompt.
    prompt_out = _prompt(env, "s-action-prompt", "What should we work on next?")
    assert next_rule not in prompt_out
    assert bash_rule not in prompt_out
    assert agent_rule not in prompt_out

    # Non-Bash Write action fires only `next-action`.
    write_proc = _pre_tool(env, "Write", {"file_path": "notes.txt", "content": "hi"})
    assert write_proc.returncode == 0, write_proc.stderr
    assert write_proc.stdout.count(next_rule) == 1
    assert bash_rule not in write_proc.stdout
    assert agent_rule not in write_proc.stdout

    # Bash action fires `next-action` and `action:Bash` (each once).
    bash_proc = _pre_tool(env, "Bash", {"command": "echo deploy"})
    assert bash_proc.returncode == 0, bash_proc.stderr
    assert bash_proc.stdout.count(next_rule) == 1
    assert bash_proc.stdout.count(bash_rule) == 1
    assert agent_rule not in bash_proc.stdout

    # Agent dispatch fires `next-action` and `action:Agent`, omits `action:Bash`.
    agent_proc = _pre_tool(
        env,
        "Agent",
        {"prompt": "Investigate test failure."},
        script="aelf-agent-context-hook",
    )
    assert agent_proc.returncode == 0, agent_proc.stderr
    payload = json.loads(agent_proc.stdout)
    injected_prompt = payload["hookSpecificOutput"]["updatedInput"]["prompt"]
    assert injected_prompt.count(next_rule) == 1
    assert injected_prompt.count(agent_rule) == 1
    assert bash_rule not in injected_prompt


def test_cli_locked_show_clear_and_promote_preserve_trigger(tmp_path: Path) -> None:
    env = _env(tmp_path)
    rule = "Always verify backup checksums before restore."
    assert _run(env, "aelf", "lock", "--trigger", "word:restore", rule).returncode == 0

    listed = _run(env, "aelf", "locked")
    assert listed.returncode == 0
    assert "[trigger: word:restore]" in listed.stdout

    listed_json = json.loads(_run(env, "aelf", "locked", "--json").stdout)
    assert len(listed_json) == 1
    assert listed_json[0]["lock_trigger"] == {"keywords": ["restore"], "actions": []}
    bid = listed_json[0]["id"]

    shown = _run(env, "aelf", "show", bid)
    assert shown.returncode == 0
    assert "trigger: word:restore" in shown.stdout

    # Promote to user scope preserves lock_trigger.
    prom = _run(env, "aelf", "lock", "--promote-user", bid)
    assert prom.returncode == 0, prom.stderr
    user_conn = sqlite3.connect(env["AELFRICE_USER_DB"])
    try:
        row = user_conn.execute(
            "SELECT lock_trigger FROM beliefs WHERE content = ?", (rule,),
        ).fetchone()
    finally:
        user_conn.close()
    assert row is not None
    assert LockTrigger.from_json(row[0]) == LockTrigger(keywords=("restore",))

    # --clear-trigger makes the repo lock unconditional again.
    cleared = _run(env, "aelf", "lock", "--clear-trigger", rule)
    assert cleared.returncode == 0, cleared.stderr
    # Prime turn 1 (first prompt includes <session-start> + manifest seen
    # pointer); turn 2 has only the unconditional lock element.
    _prompt(env, "s-cleared", "What does the billing worker do on Fridays?")
    unconditional = _prompt(env, "s-cleared", "What does the billing worker do on Mondays?")
    assert unconditional.count(rule) == 1


def test_expired_lock_clears_trigger_and_non_search_bash_stays_readonly(
    tmp_path: Path,
) -> None:
    env = _env(tmp_path)
    rule = "Check temporary deploy freeze before shipping."
    assert _run(
        env, "aelf", "lock", "--trigger", "word:ship", "--for", "1d", rule,
    ).returncode == 0
    # Force expiry in the past and reopen store to trigger sweep.
    conn = sqlite3.connect(env["AELFRICE_DB"])
    conn.execute("UPDATE beliefs SET lock_expires_at = '2020-01-01T00:00:00+00:00'")
    conn.commit()
    conn.close()
    s = MemoryStore(env["AELFRICE_DB"])
    s.close()
    conn = sqlite3.connect(env["AELFRICE_DB"])
    row = conn.execute(
        "SELECT lock_level, lock_trigger FROM beliefs WHERE content = ?", (rule,),
    ).fetchone()
    conn.close()
    assert row == ("none", None)

    # Non-search Bash with no matching action trigger emits nothing and does not
    # create a missing store or write anything.
    empty_env = _env(tmp_path, "empty")
    proc = _pre_tool(empty_env, "Bash", {"command": "echo ok"})
    assert proc.returncode == 0
    assert proc.stdout == ""
    assert not Path(empty_env["AELFRICE_DB"]).exists()


def test_cli_flag_guards_and_oversized_action_trigger_markup(
    tmp_path: Path,
) -> None:
    env = _env(tmp_path)
    # --promote-user without id exits 2 cleanly instead of querying id 'None'.
    no_id = _run(env, "aelf", "lock", "--promote-user")
    assert no_id.returncode == 2
    assert "None" not in no_id.stderr

    # --propose-trigger refuses lock-only flags rather than ignoring them.
    bad_prop = _run(
        env, "aelf", "lock", "--propose-trigger", "word:deploy", "--for", "7d", "Rule.",
    )
    assert bad_prop.returncode == 1

    # Oversized action-triggered rule stays well-formed XML under payload bound.
    from aelfrice.hook_search_tool import _format_action_triggers

    long_rule = "Never force push " + ("x < y & z " * 1500)
    b = Belief(
        id="b_long",
        content=long_rule,
        content_hash="h_long",
        alpha=9.0,
        beta=0.5,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_USER,
        locked_at="2026-01-01T00:00:00Z",
        created_at="2026-01-01T00:00:00Z",
        last_retrieved_at=None,
    )
    rendered = _format_action_triggers("Bash", [b])
    assert len(rendered) <= 9_500
    assert rendered.endswith("</belief>\n</aelfrice-triggers>")


def test_invalid_trigger_does_not_create_store(tmp_path: Path) -> None:
    env = _env(tmp_path)
    proc = _run(env, "aelf", "lock", "--trigger", "badformat", "Some rule.")
    assert proc.returncode != 0
    assert not Path(env["AELFRICE_DB"]).exists()


def test_store_migration_adds_lock_trigger_column(tmp_path: Path) -> None:
    from aelfrice.lock_triggers import LockTrigger
    from aelfrice.models import BELIEF_PREFERENCE, LOCK_USER, Belief

    db = tmp_path / "legacy.db"
    conn = sqlite3.connect(db)
    conn.execute(
        """
        CREATE TABLE beliefs (
            id TEXT PRIMARY KEY,
            content TEXT NOT NULL,
            content_hash TEXT NOT NULL UNIQUE,
            alpha REAL NOT NULL,
            beta REAL NOT NULL,
            type TEXT NOT NULL,
            lock_level TEXT NOT NULL,
            locked_at TEXT,
            created_at TEXT NOT NULL,
            last_retrieved_at TEXT
        )
        """
    )
    conn.commit()
    conn.close()

    store = MemoryStore(str(db))
    try:
        # Opening a legacy store runs no open-time ALTER/CREATE for #2043.
        cols_before = {
            r[1] for r in store._conn.execute("PRAGMA table_info(beliefs)").fetchall()
        }
        assert "lock_trigger" not in cols_before
        assert store.list_trigger_proposals() == []
        assert store.resolve_trigger_proposal("missing", status="rejected") is False

        # Writing a belief lazily adds `beliefs.lock_trigger`; proposing lazily
        # creates `lock_trigger_proposals`.
        b = Belief(
            id="legacy-1",
            content="Check legacy rule carefully.",
            content_hash="h-legacy-1",
            alpha=3.0,
            beta=1.0,
            type=BELIEF_PREFERENCE,
            lock_level=LOCK_USER,
            locked_at="2026-04-26T00:00:00Z",
            created_at="2026-04-26T00:00:00Z",
            last_retrieved_at=None,
            lock_trigger=LockTrigger(keywords=("legacy",)).to_json(),
        )
        store.insert_belief(b)
        cols_after = {
            r[1] for r in store._conn.execute("PRAGMA table_info(beliefs)").fetchall()
        }
        assert "lock_trigger" in cols_after
        fetched = store.get_belief("legacy-1")
        assert fetched is not None
        assert fetched.lock_trigger == b.lock_trigger

        prop = store.create_trigger_proposal(
            statement="Another rule",
            trigger_json=LockTrigger(actions=("Bash",)).to_json() or "{}",
        )
        assert store.get_trigger_proposal(prop.id) is not None
    finally:
        store.close()


def test_punctuation_bounded_triggers_match_commands_and_dotfiles() -> None:
    from aelfrice.lock_triggers import (
        LockTrigger,
        action_matches,
        prompt_matches,
    )

    flag_trig = LockTrigger(actions=("--force",))
    assert action_matches(flag_trig, {"tool_name": "Bash", "tool_input": {"command": "git push --force"}})
    assert not action_matches(flag_trig, {"tool_name": "Bash", "tool_input": {"command": "git status"}})

    slash_trig = LockTrigger(actions=("rm -rf /",))
    assert action_matches(slash_trig, {"tool_name": "Bash", "tool_input": {"command": "rm -rf /"}})
    assert not action_matches(slash_trig, {"tool_name": "Bash", "tool_input": {"command": "ls /tmp"}})

    dot_trig = LockTrigger(keywords=(".env",))
    assert prompt_matches(dot_trig, "Update the .env file before booting")
    assert prompt_matches(dot_trig, "Inspect config/.env for missing keys")
    assert not prompt_matches(dot_trig, "Inspect config/foo.env for missing keys")


def test_context_rebuilder_filters_triggered_locks_and_dedups(tmp_path: Path) -> None:
    from aelfrice.context_rebuilder import rebuild_v14
    from aelfrice.lock_triggers import LockTrigger
    from aelfrice.models import BELIEF_PREFERENCE, LOCK_USER, Belief
    from aelfrice.rebuild_log import RecentTurn

    db = tmp_path / "rebuild.db"
    store = MemoryStore(str(db))
    try:
        always = Belief(
            id="always-1",
            content="Always keep test fixtures deterministic.",
            content_hash="h-always",
            alpha=3.0,
            beta=1.0,
            type=BELIEF_PREFERENCE,
            lock_level=LOCK_USER,
            locked_at="2026-04-26T00:00:00Z",
            created_at="2026-04-26T00:00:00Z",
            last_retrieved_at=None,
        )
        word_trig = Belief(
            id="trig-word-1",
            content="Check database migrations before deploy.",
            content_hash="h-word",
            alpha=3.0,
            beta=1.0,
            type=BELIEF_PREFERENCE,
            lock_level=LOCK_USER,
            locked_at="2026-04-26T00:00:00Z",
            created_at="2026-04-26T00:00:00Z",
            last_retrieved_at=None,
            lock_trigger=LockTrigger(keywords=("deploy",)).to_json(),
        )
        act_trig = Belief(
            id="trig-act-1",
            content="Confirm clean branch before Bash deploy.",
            content_hash="h-act",
            alpha=3.0,
            beta=1.0,
            type=BELIEF_PREFERENCE,
            lock_level=LOCK_USER,
            locked_at="2026-04-26T00:00:00Z",
            created_at="2026-04-26T00:00:00Z",
            last_retrieved_at=None,
            lock_trigger=LockTrigger(actions=("next-action",)).to_json(),
        )
        for b in (always, word_trig, act_trig):
            store.insert_belief(b)

        empty_block = rebuild_v14([], store, token_budget=2000, user_locks=())
        assert always.content in empty_block
        assert word_trig.content not in empty_block
        assert act_trig.content not in empty_block

        matching_block = rebuild_v14(
            [
                RecentTurn(
                    role="user",
                    text="Prepare the deploy checklist",
                    session_id="s1",
                )
            ],
            store,
            token_budget=2000,
            user_locks=(),
        )
        assert always.content in matching_block
        assert matching_block.count(word_trig.content) == 1
        assert act_trig.content not in matching_block
    finally:
        store.close()
