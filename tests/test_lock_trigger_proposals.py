"""Track 3 PR 2: Automatic lock-trigger suggestions, CLI workflow, and Stop surfacing."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from aelfrice import hook
from aelfrice.lock_triggers import (
    LockTrigger,
    action_matches,
    prompt_matches,
    suggest_lock_trigger,
)
from aelfrice.models import (
    BELIEF_FACTUAL,
    LOCK_USER,
    ORIGIN_USER_STATED,
    TRIGGER_PROPOSAL_REJECTED,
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


def _env(tmp_path: Path, name: str = "proj") -> dict[str, str]:
    root = tmp_path / name
    (root / "home").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.pop("AELFRICE_SUGGEST_LOCK_TRIGGERS", None)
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


# ---------------------------------------------------------------------------
# 1. Deterministic suggest_lock_trigger unit tests
# ---------------------------------------------------------------------------


def test_suggest_lock_trigger_extracts_files_commands_and_domains() -> None:
    sql_trig = suggest_lock_trigger(
        "Never edit db/billing_ledger.sql without adding a migration."
    )
    assert sql_trig is not None
    assert "billing_ledger.sql" in sql_trig.actions
    assert "migration" in sql_trig.keywords

    pip_trig = suggest_lock_trigger("Never run pip install; use uv instead.")
    assert pip_trig is not None
    assert "pip install" in pip_trig.actions
    assert action_matches(pip_trig, {"tool_name": "Bash", "tool_input": {"command": "pip install requests"}})

    pip3_trig = suggest_lock_trigger("Never run pip3 install.")
    assert pip3_trig is not None
    assert action_matches(pip3_trig, {"tool_name": "Bash", "tool_input": {"command": "pip3 install requests"}})

    pytest_trig = suggest_lock_trigger("Run pytest via uv run pytest.")
    assert pytest_trig is not None
    assert action_matches(pytest_trig, {"tool_name": "Bash", "tool_input": {"command": "uv run pytest tests/"}})

    rm_fr_trig = suggest_lock_trigger("Never run rm -fr on shared folders.")
    assert rm_fr_trig is not None
    assert action_matches(rm_fr_trig, {"tool_name": "Bash", "tool_input": {"command": "rm -fr /tmp/x"}})

    rm_rvf_trig = suggest_lock_trigger("Never run rm -rvf on shared folders.")
    assert rm_rvf_trig is not None
    assert action_matches(rm_rvf_trig, {"tool_name": "Bash", "tool_input": {"command": "rm -rvf /tmp/x"}})

    git_c_trig = suggest_lock_trigger("Never run git -C repo push.")
    assert git_c_trig is not None
    assert action_matches(git_c_trig, {"tool_name": "Bash", "tool_input": {"command": "git -C repo push origin main"}})

    multi_git_trig = suggest_lock_trigger("Never run git push or git -C repo push.")
    assert multi_git_trig is not None
    assert action_matches(multi_git_trig, {"tool_name": "Bash", "tool_input": {"command": "git push origin main"}})
    assert action_matches(multi_git_trig, {"tool_name": "Bash", "tool_input": {"command": "git -C repo push origin main"}})

    bracket_trig = suggest_lock_trigger("Never run git -C repo[1] push.")
    assert bracket_trig is not None
    assert action_matches(bracket_trig, {"tool_name": "Bash", "tool_input": {"command": "git -C repo[1] push origin main"}})

    push_trig = suggest_lock_trigger(
        "Never push internalrepo branches, commits, or tags to GitHub."
    )
    assert push_trig is not None
    assert "git push" in push_trig.actions
    assert action_matches(
        push_trig,
        {"tool_name": "Bash", "tool_input": {"command": "cd repo && git push github main"}},
    )

    secrets_trig = suggest_lock_trigger("Rotate team secrets quarterly.")
    assert secrets_trig is not None
    assert prompt_matches(secrets_trig, "Where are the secrets stored?")

    # Rules explicitly scoped to every reply/response must remain unconditional.
    assert suggest_lock_trigger("Never disclose secrets in any response.") is None
    assert suggest_lock_trigger("Never disclose secrets in every single reply.") is None
    assert suggest_lock_trigger("Use style.md for every reply.") is None

    changelog_trig = suggest_lock_trigger("Do not edit CHANGELOG.md directly.")
    assert changelog_trig is not None
    assert "CHANGELOG.md" in changelog_trig.actions
    assert "changelog" in changelog_trig.keywords

    # URLs (including uppercase scheme) must not be mistaken for local files.
    assert suggest_lock_trigger("See https://example.com/guide.md for tone.") is None
    assert suggest_lock_trigger("See HTTPS://example.com/docs/guide.md for tone.") is None

    # Pathological inputs stay bounded and ignore oversized filenames.
    assert suggest_lock_trigger("rm -" + "r" * 4000) is None
    assert suggest_lock_trigger("Never edit " + "x" * 200 + ".py") is None

    # Truly global communication/style rules stay unconditional.
    assert suggest_lock_trigger("Keep responses concise and direct.") is None
    assert suggest_lock_trigger("Always verify your work before replying.") is None
    assert suggest_lock_trigger("Route all questions through the question tool.") is None


# ---------------------------------------------------------------------------
# 2. Store dedup & rejection persistence
# ---------------------------------------------------------------------------


def test_create_trigger_proposal_if_new_dedups_and_respects_rejection(
    tmp_path: Path,
) -> None:
    db = tmp_path / "prop.db"
    store = MemoryStore(str(db))
    try:
        assert store.count_pending_trigger_proposals() == 0
        trig_json = LockTrigger(actions=("pip install*",)).to_json()
        assert trig_json is not None

        first = store.create_trigger_proposal_if_new(
            statement="Never run pip install.",
            trigger_json=trig_json,
            belief_id="L1",
            proposed_by="cli",
        )
        assert first is not None
        assert store.count_pending_trigger_proposals() == 1

        # Second identical call is deduped.
        dup = store.create_trigger_proposal_if_new(
            statement="Never run pip install.",
            trigger_json=trig_json,
            belief_id="L1",
            proposed_by="stop_hook",
        )
        assert dup is None

        # Different trigger while one is already pending for L1 is also skipped.
        alt_json = LockTrigger(keywords=("deploy",)).to_json()
        assert alt_json is not None
        assert (
            store.create_trigger_proposal_if_new(
                statement="Never run pip install.",
                trigger_json=alt_json,
                belief_id="L1",
                proposed_by="stop_hook",
            )
            is None
        )

        # Rejecting permanently prevents re-proposing the same trigger.
        assert store.resolve_trigger_proposal(
            first.id, status=TRIGGER_PROPOSAL_REJECTED,
        )
        assert store.count_pending_trigger_proposals() == 0
        assert (
            store.create_trigger_proposal_if_new(
                statement="Never run pip install.",
                trigger_json=trig_json,
                belief_id="L1",
                proposed_by="stop_hook",
            )
            is None
        )
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 3. CLI: aelf lock --suggest-triggers & aelf locked pending-proposal note
# ---------------------------------------------------------------------------


def test_cli_suggest_triggers_propose_only_and_locked_surfaces_pending_note(
    tmp_path: Path,
) -> None:
    env = _env(tmp_path)
    # Missing or zero-byte store must not be created or initialized.
    empty_res = _run(env, "aelf", "lock", "--suggest-triggers")
    assert empty_res.returncode == 0
    assert not Path(env["AELFRICE_DB"]).exists()

    zero_db = Path(env["AELFRICE_DB"])
    zero_db.parent.mkdir(parents=True, exist_ok=True)
    zero_db.touch()
    zero_res = _run(env, "aelf", "lock", "--suggest-triggers")
    assert zero_res.returncode == 0
    assert zero_db.stat().st_size == 0
    zero_db.unlink()

    # Seed one triggerable lock and one global lock.
    assert _run(
        env, "aelf", "lock", "Never run pip install; use uv instead.",
    ).returncode == 0
    assert _run(
        env, "aelf", "lock", "Keep responses concise and direct.",
    ).returncode == 0

    sug = _run(env, "aelf", "lock", "--suggest-triggers")
    assert sug.returncode == 0, sug.stderr
    assert "created 1 pending trigger proposal" in sug.stdout
    assert "pip install" in sug.stdout

    # Proposal must NOT have modified the lock yet (propose-only).
    locked_json = _run(env, "aelf", "locked", "--json")
    assert locked_json.returncode == 0
    rows = json.loads(locked_json.stdout)
    assert all(r["lock_trigger"] is None for r in rows)

    # Human-readable `aelf locked` surfaces the pending proposal count on stderr
    # while leaving stdout listing format untouched.
    locked_human = _run(env, "aelf", "locked")
    assert locked_human.returncode == 0
    assert "1 pending lock trigger proposal(s)" in locked_human.stderr
    assert "aelf lock --proposals" in locked_human.stderr
    assert "pending lock trigger" not in locked_human.stdout

    # Re-running --suggest-triggers creates 0 duplicates.
    sug2 = _run(env, "aelf", "lock", "--suggest-triggers")
    assert sug2.returncode == 0
    assert "no new trigger proposals" in sug2.stdout

    # Stray statement and incompatible flags rejected cleanly.
    bad = _run(env, "aelf", "lock", "--suggest-triggers", "extra")
    assert bad.returncode == 1
    bad_proj = _run(env, "aelf", "lock", "--suggest-triggers", "--project", "foo")
    assert bad_proj.returncode == 1


def test_approve_suggested_trigger_preserves_expiry_and_refuses_unlocked_or_rejected(
    tmp_path: Path,
) -> None:
    env = _env(tmp_path, name="approve")
    # 1. Approving a suggestion on a time-boxed lock preserves its expiry window.
    assert _run(
        env, "aelf", "lock", "Never run pip install", "--for", "7d",
    ).returncode == 0
    rows_before = json.loads(_run(env, "aelf", "locked", "--json").stdout)
    orig_expiry = rows_before[0]["lock_expires_at"]
    assert orig_expiry is not None

    sug = _run(env, "aelf", "lock", "--suggest-triggers")
    assert sug.returncode == 0
    pid = sug.stdout.split()[1]
    assert _run(env, "aelf", "lock", "--approve-trigger", pid).returncode == 0
    rows_after = json.loads(_run(env, "aelf", "locked", "--json").stdout)
    assert rows_after[0]["lock_expires_at"] == orig_expiry
    assert rows_after[0]["lock_trigger"] == {"keywords": [], "actions": ["pip install"]}

    # 2. Approving a suggestion after the belief was unlocked refuses without re-locking.
    assert _run(env, "aelf", "lock", "Do not edit CHANGELOG.md directly.").returncode == 0
    sug2 = _run(env, "aelf", "lock", "--suggest-triggers")
    assert sug2.returncode == 0
    pid2 = sug2.stdout.split()[1]
    rows_mid = json.loads(_run(env, "aelf", "locked", "--json").stdout)
    changelog_id = next(r["id"] for r in rows_mid if "CHANGELOG.md" in r["content"])
    assert _run(env, "aelf", "unlock", changelog_id).returncode == 0
    refused = _run(env, "aelf", "lock", "--approve-trigger", pid2)
    assert refused.returncode == 1
    assert "no longer locked" in refused.stderr
    rows_final = json.loads(_run(env, "aelf", "locked", "--json").stdout)
    assert all(r["id"] != changelog_id for r in rows_final)

    # 3. Concurrent rejection between resolution and transaction rolls back cleanly.
    from unittest.mock import patch
    from aelfrice import cli

    assert _run(env, "aelf", "lock", "Never run pytest locally.").returncode == 0
    sug3 = _run(env, "aelf", "lock", "--suggest-triggers")
    assert sug3.returncode == 0
    pid3 = sug3.stdout.split()[1]
    db_path_str = env["AELFRICE_DB"]
    orig_resolve = cli._resolve_proposal_target  # pyright: ignore[reportPrivateUsage]

    def _reject_concurrently(store: MemoryStore, target: str, verb: str):
        res = orig_resolve(store, target, verb)
        other = MemoryStore(db_path_str)
        try:
            assert other.resolve_trigger_proposal(pid3, status=TRIGGER_PROPOSAL_REJECTED)
        finally:
            other.close()
        return res

    with (
        patch.dict("os.environ", env, clear=False),
        patch.object(cli, "_resolve_proposal_target", _reject_concurrently),
    ):
        rc_race = cli.main(["lock", "--approve-trigger", pid3])
    assert rc_race == 1
    check_store = MemoryStore(db_path_str)
    try:
        prop3 = check_store.get_trigger_proposal(pid3)
        assert prop3 is not None and prop3.status == TRIGGER_PROPOSAL_REJECTED
        pytest_lock = next(
            b for b in check_store.list_locked_beliefs() if "pytest" in b.content
        )
        assert pytest_lock.lock_trigger is None
    finally:
        check_store.close()


# ---------------------------------------------------------------------------
# 4. Stop hook automatic trigger suggestions (thresholded, propose-only, no spam)
# ---------------------------------------------------------------------------


def test_stop_hook_suggest_lock_triggers_config_precedence(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    assert hook.is_suggest_lock_triggers_enabled(start=empty, env={}) is True

    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / ".aelfrice.toml").write_text(
        "[stop_hook]\nsuggest_lock_triggers = false\n", encoding="utf-8",
    )
    assert hook.is_suggest_lock_triggers_enabled(start=cfg, env={}) is False
    assert (
        hook.is_suggest_lock_triggers_enabled(
            start=cfg, env={"AELFRICE_SUGGEST_LOCK_TRIGGERS": "1"},
        )
        is True
    )
    assert (
        hook.is_suggest_lock_triggers_enabled(
            start=empty, env={"AELFRICE_SUGGEST_LOCK_TRIGGERS": "0"},
        )
        is False
    )


def test_stop_hook_proposes_triggers_on_noisy_locks_once_without_activating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = tmp_path / "stop-suggest.db"
    monkeypatch.setenv("AELFRICE_DB", str(db))
    monkeypatch.setenv("AELFRICE_USER_DB", str(tmp_path / "absent-user.db"))
    monkeypatch.setenv("AELFRICE_DOTDIR", str(tmp_path / "dotdir"))
    monkeypatch.setenv("AELF_NO_UPDATE_CHECK", "1")
    monkeypatch.setenv("AELFRICE_CORE_GATE_BACKGROUND", "0")
    monkeypatch.delenv("AELFRICE_SUGGEST_LOCK_TRIGGERS", raising=False)

    store = MemoryStore(str(db))
    try:
        locks = [
            ("L1", "Never edit db/billing_ledger.sql without a migration."),
            ("L2", "Never run pip install; use uv instead."),
            ("L3", "Never force push to main."),
            ("L4", "Do not edit CHANGELOG.md by hand."),
            ("L5", "Keep responses concise and direct."),
        ]
        for bid, text in locks:
            store.insert_belief(_mk_lock(bid, text))
    finally:
        store.close()

    payload = json.dumps({"session_id": "s-stop-trig", "cwd": str(tmp_path)})
    # Turn 1: creates at most 2 pending proposals, emits stderr hint, never stdout.
    out1, err1 = io.StringIO(), io.StringIO()
    rc1 = hook.main_stop(stdin=io.StringIO(payload), stdout=out1, stderr=err1)
    assert rc1 == 0
    assert out1.getvalue() == ""
    assert "suggested lock trigger(s)" in err1.getvalue()
    assert "--approve-trigger" in err1.getvalue()

    reopened = MemoryStore(str(db))
    try:
        pending_1 = reopened.list_trigger_proposals()
        assert len(pending_1) == 2
        # Locks themselves remain unconditional until user approves.
        assert all(b.lock_trigger is None for b in reopened.list_locked_beliefs())
    finally:
        reopened.close()

    # Turn 2: proposes remaining 2 triggerable locks (4 total triggerable).
    out2, err2 = io.StringIO(), io.StringIO()
    assert hook.main_stop(stdin=io.StringIO(payload), stdout=out2, stderr=err2) == 0
    assert "suggested lock trigger(s)" in err2.getvalue()

    # Turn 3: all triggerable locks already have proposals -> zero spam!
    out3, err3 = io.StringIO(), io.StringIO()
    assert hook.main_stop(stdin=io.StringIO(payload), stdout=out3, stderr=err3) == 0
    assert "suggested lock trigger(s)" not in err3.getvalue()
