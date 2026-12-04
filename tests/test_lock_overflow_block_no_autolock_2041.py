"""IB-27 (#2041): lock overflow relevance, before-action blocking, no autolock."""
from __future__ import annotations

import io
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from aelfrice import hook
from aelfrice.hook_payload import (
    HOOK_PAYLOAD_CHAR_LIMIT,
    check_lock_violation,
    rank_locks_by_relevance,
)
from aelfrice.hook_search_tool import _format_results
from aelfrice.models import (
    BELIEF_CORRECTION,
    BELIEF_FACTUAL,
    LOCK_NONE,
    LOCK_TIER_FROZEN,
    LOCK_USER,
    ORIGIN_AGENT_INFERRED,
    ORIGIN_USER_STATED,
    Belief,
)
from aelfrice.store import MemoryStore

pytestmark = pytest.mark.timeout(180)

_SUBPROCESS_TIMEOUT_S = 60.0


def _mk_belief(
    bid: str,
    content: str,
    *,
    locked: bool = False,
    locked_at: str | None = None,
    belief_type: str = BELIEF_FACTUAL,
    origin: str = ORIGIN_USER_STATED,
    session_id: str | None = None,
) -> Belief:
    return Belief(
        id=bid,
        content=content,
        content_hash=f"h_{bid}",
        alpha=9.0 if locked else 1.0,
        beta=0.5 if locked else 1.0,
        type=belief_type,
        lock_level=LOCK_USER if locked else LOCK_NONE,
        locked_at=(locked_at or "2026-04-26T00:00:00Z") if locked else None,
        created_at="2026-04-26T00:00:00Z",
        last_retrieved_at=None,
        origin=origin,
        session_id=session_id,
    )


def _filler_locks(count: int, *, seed: int = 2041) -> list[str]:
    words = sorted(
        f"{a}{b}"
        for a in ("tor", "vel", "mar", "sun", "kel", "dra", "pim", "lox")
        for b in ("ant", "ost", "una", "ika", "ell", "omb", "ode", "ard")
    )
    rng = random.Random(seed)
    return [" ".join(rng.choices(words, k=120)) + "." for _ in range(count)]


# ---------------------------------------------------------------------------
# Part 1: Lock overflow keeps the rules closest to the prompt
# ---------------------------------------------------------------------------


def test_rank_locks_by_relevance_places_matching_lock_first() -> None:
    locks = [
        ("L0", "Always format markdown tables with aligned columns."),
        ("L1", "Never edit the billing ledger schema without a migration file."),
        ("L2", "Use single quotes for shell examples in documentation."),
    ]
    ranked = rank_locks_by_relevance(
        locks, "I need to edit the billing ledger schema today.",
    )
    assert ranked[0] == "L1"
    assert ranked[1:] == ["L0", "L2"]
    assert rank_locks_by_relevance(locks, "") == ["L0", "L1", "L2"]


def test_ups_overflow_keeps_older_lock_closest_to_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When locks overflow, an older matching lock survives over newer filler."""
    db = tmp_path / "overflow.db"
    monkeypatch.setenv("AELFRICE_DB", str(db))
    monkeypatch.setenv("AELFRICE_DOTDIR", str(tmp_path / "dotdir"))
    monkeypatch.delenv("AELFRICE_HOOK_BLOCK_CEILING", raising=False)

    near_id = "LNEAR00000000001"
    near_text = "Never edit the billing ledger schema without a migration file."
    filler = _filler_locks(10)

    store = MemoryStore(str(db))
    try:
        store.insert_belief(
            _mk_belief(
                near_id,
                near_text,
                locked=True,
                locked_at="2026-04-01T00:00:00Z",
            )
        )
        for idx, text in enumerate(filler):
            store.insert_belief(
                _mk_belief(
                    f"LFILL{idx:011d}",
                    text,
                    locked=True,
                    locked_at=f"2026-05-{idx + 1:02d}T00:00:00Z",
                )
            )
    finally:
        store.close()

    for session_turn in range(2):
        sout = io.StringIO()
        serr = io.StringIO()
        payload = json.dumps({
            "session_id": "overflow-s1",
            "transcript_path": "/dev/null",
            "cwd": str(tmp_path),
            "hook_event_name": "UserPromptSubmit",
            "prompt": "I need to edit the billing ledger schema today.",
        })
        rc = hook.user_prompt_submit(
            stdin=io.StringIO(payload), stdout=sout, stderr=serr,
        )
        assert rc == 0
        out = sout.getvalue()
        assert len(out) <= HOOK_PAYLOAD_CHAR_LIMIT
        assert near_text in out, f"turn {session_turn}: matching lock dropped"
        assert "user lock(s) did not fit" in out
        assert not all(text in out for text in filler)


def test_search_hook_overflow_keeps_lock_closest_to_query() -> None:
    near = SimpleNamespace(
        id="LNEAR00000000001",
        content="Never edit the billing ledger schema without a migration file.",
        lock_level=LOCK_USER,
        lock_tier=LOCK_TIER_FROZEN,
    )
    filler = [
        SimpleNamespace(
            id=f"LFILL{i:011d}",
            content="lockword " + "q" * 150,
            lock_level=LOCK_USER,
            lock_tier=LOCK_TIER_FROZEN,
        )
        for i in range(120)
    ]
    # Put matching lock last in render order so only relevance keeps it.
    locks = [*filler, near]
    ctx = _format_results(
        "billing OR ledger OR schema",
        locks,
        {b.id for b in locks},
    )
    assert len(ctx) <= HOOK_PAYLOAD_CHAR_LIMIT
    assert near.id in ctx and "billing ledger schema" in ctx
    assert "user lock(s) did not fit" in ctx


# ---------------------------------------------------------------------------
# Part 2: Before-action hook blocks an action that breaks a lock
# ---------------------------------------------------------------------------


def _run_pre_tool_hook(
    db: Path, tmp_path: Path, payload: dict[str, object],
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["AELFRICE_DB"] = str(db)
    env["AELFRICE_DOTDIR"] = str(tmp_path / "dotdir")
    env["AELF_NO_UPDATE_CHECK"] = "1"
    return subprocess.run(
        [sys.executable, "-m", "aelfrice.hook_search_tool"],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=str(tmp_path),
        timeout=_SUBPROCESS_TIMEOUT_S,
        check=False,
    )


def test_before_action_hook_subprocess_blocks_lock_breaking_bash_and_edit(
    tmp_path: Path,
) -> None:
    db = tmp_path / "block.db"
    store = MemoryStore(str(db))
    try:
        store.insert_belief(
            _mk_belief(
                "LBLOCK0000000001",
                "Never edit the billing ledger schema without a migration file.",
                locked=True,
            )
        )
        store.insert_belief(
            _mk_belief(
                "LBLOCK0000000002",
                "Never run pip install; use uv instead.",
                locked=True,
            )
        )
        store.insert_belief(
            _mk_belief(
                "LPOS000000000001",
                "Run the formatter before each commit.",
                locked=True,
            )
        )
    finally:
        store.close()

    # Breaks billing ledger edit prohibition -> blocked (exit 2).
    bad_sed = _run_pre_tool_hook(db, tmp_path, {
        "hook_event_name": "PreToolUse",
        "session_id": "s-block",
        "cwd": str(tmp_path),
        "tool_name": "Bash",
        "tool_input": {
            "command": "sed -i 's/amount/total/' db/billing_ledger_schema.sql",
        },
    })
    assert bad_sed.returncode == 2
    assert "LBLOCK0000000001" in bad_sed.stderr

    # Edit tool targeting the same forbidden file -> blocked (exit 2).
    bad_edit = _run_pre_tool_hook(db, tmp_path, {
        "hook_event_name": "PreToolUse",
        "session_id": "s-block",
        "cwd": str(tmp_path),
        "tool_name": "Edit",
        "tool_input": {
            "file_path": "db/billing_ledger_schema.sql",
            "old_string": "amount",
            "new_string": "total",
        },
    })
    assert bad_edit.returncode == 2

    # Breaks pip prohibition -> blocked (exit 2).
    bad_pip = _run_pre_tool_hook(db, tmp_path, {
        "hook_event_name": "PreToolUse",
        "session_id": "s-block",
        "cwd": str(tmp_path),
        "tool_name": "Bash",
        "tool_input": {"command": "pip install requests"},
    })
    assert bad_pip.returncode == 2
    assert "LBLOCK0000000002" in bad_pip.stderr

    # Allowed controls -> exit 0:
    # 1. Read-only inspection of the schema file.
    ok_cat = _run_pre_tool_hook(db, tmp_path, {
        "hook_event_name": "PreToolUse",
        "session_id": "s-block",
        "cwd": str(tmp_path),
        "tool_name": "Bash",
        "tool_input": {"command": "cat db/billing_ledger_schema.sql"},
    })
    assert ok_cat.returncode == 0

    # 2. Editing an unrelated file.
    ok_other = _run_pre_tool_hook(db, tmp_path, {
        "hook_event_name": "PreToolUse",
        "session_id": "s-block",
        "cwd": str(tmp_path),
        "tool_name": "Bash",
        "tool_input": {"command": "sed -i 's/a/b/' src/app.py"},
    })
    assert ok_other.returncode == 0

    # 3. Satisfies the explicit migration exception.
    ok_migration = _run_pre_tool_hook(db, tmp_path, {
        "hook_event_name": "PreToolUse",
        "session_id": "s-block",
        "cwd": str(tmp_path),
        "tool_name": "Bash",
        "tool_input": {
            "command": (
                "touch db/migrations/002_ledger.sql && "
                "sed -i 's/amount/total/' db/billing_ledger_schema.sql"
            ),
        },
    })
    assert ok_migration.returncode == 0

    # 4. Uses uv rather than pip.
    ok_uv = _run_pre_tool_hook(db, tmp_path, {
        "hook_event_name": "PreToolUse",
        "session_id": "s-block",
        "cwd": str(tmp_path),
        "tool_name": "Bash",
        "tool_input": {"command": "uv pip install requests"},
    })
    assert ok_uv.returncode == 0


def test_check_lock_violation_unit_cases() -> None:
    locks = [("L1", "Never force push to main.")]
    assert check_lock_violation(
        locks,
        tool_name="Bash",
        tool_input={"command": "git push --force origin main"},
    ) == locks[0]
    assert check_lock_violation(
        locks,
        tool_name="Bash",
        tool_input={"command": "git push origin feat/2041"},
    ) is None
    assert check_lock_violation(
        locks,
        tool_name="Bash",
        tool_input={"command": "git log main"},
    ) is None

    # Harmless stderr/devnull redirects on read-only commands must not block.
    changelog_lock = [("L2", "Do not edit the CHANGELOG.")]
    assert check_lock_violation(
        changelog_lock,
        tool_name="Bash",
        tool_input={"command": "grep -n foo CHANGELOG.md 2>/dev/null"},
    ) is None
    assert check_lock_violation(
        changelog_lock,
        tool_name="Bash",
        tool_input={"command": "cat CHANGELOG.md 2>&1 | head"},
    ) is None
    assert check_lock_violation(
        changelog_lock,
        tool_name="Bash",
        tool_input={"command": "echo bad > CHANGELOG.md"},
    ) == changelog_lock[0]

    # Commit message prose must not count as committed file targets.
    commit_lock = [("L3", "Do not commit large data files or results files.")]
    assert check_lock_violation(
        commit_lock,
        tool_name="Bash",
        tool_input={"command": "git commit -m 'add results for data files'"},
    ) is None

    # Comma-separated alternative ("use uv instead") splits cleanly.
    pip_lock = [("L4", "Do not use pip, use uv instead.")]
    assert check_lock_violation(
        pip_lock,
        tool_name="Bash",
        tool_input={"command": "uv pip install requests"},
    ) is None
    assert check_lock_violation(
        pip_lock,
        tool_name="Bash",
        tool_input={"command": "pip install requests"},
    ) == pip_lock[0]

    # Git global flags (-C repo) do not mask the subcommand.
    push_lock = [("L5", "Never push to main.")]
    assert check_lock_violation(
        push_lock,
        tool_name="Bash",
        tool_input={"command": "git -C repo push origin main"},
    ) == push_lock[0]

    # Generic target nouns ("files") do not suppress path matching.
    gen_lock = [("L6", "Don't edit generated files.")]
    assert check_lock_violation(
        gen_lock,
        tool_name="Edit",
        tool_input={"file_path": "src/generated/x.py"},
    ) == gen_lock[0]

    # Round-2 regressions: multi-word commit messages, cross-stage &&,
    # cat > /tmp/x, uv run pytest test_pip_detect.py, heredocs, force-push.
    assert check_lock_violation(
        push_lock,
        tool_name="Bash",
        tool_input={"command": 'git commit -m "docs: main page" && git push origin feat/x'},
    ) is None
    assert check_lock_violation(
        pip_lock,
        tool_name="Bash",
        tool_input={"command": "uv run pytest tests/test_pip_detect.py"},
    ) is None
    assert check_lock_violation(
        [("L7", "Use uv for installs, never pip.")],
        tool_name="Bash",
        tool_input={"command": "uv run pytest tests/test_pip_detect.py"},
    ) is None
    assert check_lock_violation(
        [("L8", "Never edit the billing ledger schema without a migration file.")],
        tool_name="Bash",
        tool_input={"command": "cat db/billing_ledger_schema.sql > /tmp/x"},
    ) is None
    assert check_lock_violation(
        [("L9", "Do not add co-authorship to commits.")],
        tool_name="Bash",
        tool_input={"command": 'git commit -m "feat: add co-op mode"'},
    ) is None
    assert check_lock_violation(
        push_lock,
        tool_name="Bash",
        tool_input={
            "command": (
                "python3 - <<'EOF'\n"
                'print("Never push to main")\n'
                "EOF\n"
            ),
        },
    ) is None
    force_lock = [("L10", "Never force push.")]
    assert check_lock_violation(
        force_lock,
        tool_name="Bash",
        tool_input={"command": "git push -f"},
    ) == force_lock[0]
    assert check_lock_violation(
        force_lock,
        tool_name="Bash",
        tool_input={"command": "git push --force-with-lease origin feat/x"},
    ) == force_lock[0]
    assert check_lock_violation(
        force_lock,
        tool_name="Bash",
        tool_input={"command": "git push origin feat/x"},
    ) is None


def test_readonly_bash_does_not_import_store_and_expired_lock_does_not_block(
    tmp_path: Path,
) -> None:
    db = tmp_path / "expired.db"
    expired = _mk_belief(
        "LEXP000000000001",
        "Never push to main.",
        locked=True,
    )
    expired.lock_expires_at = "2020-01-01T00:00:00+00:00"
    store = MemoryStore(str(db))
    try:
        store.insert_belief(expired)
    finally:
        store.close()

    # Expired lock must not block even under read-only open.
    proc_exp = _run_pre_tool_hook(db, tmp_path, {
        "hook_event_name": "PreToolUse",
        "session_id": "s-exp",
        "cwd": str(tmp_path),
        "tool_name": "Bash",
        "tool_input": {"command": "git push origin main"},
    })
    assert proc_exp.returncode == 0

    # Non-search read-only Bash call must not import aelfrice.store in the
    # violation check, nor session_ring/retrieval across full main().
    probe = (
        "import io, json, sys\n"
        "import aelfrice.hook_search_tool as h\n"
        "p = json.dumps({'hook_event_name': 'PreToolUse', 'tool_name': 'Bash', "
        "'tool_input': {'command': 'cat notes.txt 2>/dev/null'}, "
        "'cwd': sys.argv[1], 'session_id': 's-ro'})\n"
        "rc_v = h._check_action_lock_violation(json.loads(p), io.StringIO())\n"
        "store_after_violation = 'aelfrice.store' in sys.modules\n"
        "rc = h.main(stdin=io.StringIO(p), stdout=io.StringIO(), stderr=io.StringIO())\n"
        "heavy = ('aelfrice.session_ring' in sys.modules) or ('aelfrice.retrieval' in sys.modules)\n"
        "print(rc_v, store_after_violation, rc, heavy)\n"
    )
    env = dict(os.environ)
    env["AELFRICE_DB"] = str(db)
    env["AELF_NO_UPDATE_CHECK"] = "1"
    proc_ro = subprocess.run(
        [sys.executable, "-c", probe, str(tmp_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=str(tmp_path),
        timeout=_SUBPROCESS_TIMEOUT_S,
        check=False,
    )
    assert proc_ro.returncode == 0
    assert proc_ro.stdout.strip() == "0 False 0 False", proc_ro.stdout


# ---------------------------------------------------------------------------
# Part 3: Nothing locks a belief automatically
# ---------------------------------------------------------------------------


def test_stop_hook_subprocess_never_autolocks_even_with_env_set(
    tmp_path: Path,
) -> None:
    db = tmp_path / "autolock.db"
    store = MemoryStore(str(db))
    try:
        store.insert_belief(
            _mk_belief(
                "C1",
                "No, that is wrong: we use uv for every install, never pip.",
                locked=False,
                belief_type=BELIEF_CORRECTION,
                origin=ORIGIN_AGENT_INFERRED,
                session_id="s-auto",
            )
        )
    finally:
        store.close()

    env = dict(os.environ)
    env["AELFRICE_DB"] = str(db)
    env["AELFRICE_DOTDIR"] = str(tmp_path / "dotdir")
    env["AELF_NO_UPDATE_CHECK"] = "1"
    env["AELF_AUTOLOCK_CORRECTIONS"] = "1"

    proc = subprocess.run(
        [sys.executable, "-c", "from aelfrice.hook import main_stop; raise SystemExit(main_stop())"],
        input=json.dumps({"session_id": "s-auto", "cwd": str(tmp_path)}),
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=str(tmp_path),
        timeout=_SUBPROCESS_TIMEOUT_S,
        check=False,
    )
    assert proc.returncode == 0
    assert "aelf lock" in proc.stderr
    assert "AELF_AUTOLOCK_CORRECTIONS" not in proc.stderr
    assert "auto-locked" not in proc.stderr

    reopened = MemoryStore(str(db))
    try:
        assert reopened.count_locked() == 0
        b = reopened.get_belief("C1")
        assert b is not None
        assert b.lock_level == LOCK_NONE
        assert b.origin == ORIGIN_AGENT_INFERRED
    finally:
        reopened.close()


def test_review_regressions_single_action_shell_wrapper_and_readonly_exception() -> None:
    # Single-action git lock ("Never push.") and multi-word ("main branch") lock.
    assert check_lock_violation(
        [("LPUSH", "Never push.")],
        tool_name="Bash",
        tool_input={"command": "git push origin feat/x"},
    ) == ("LPUSH", "Never push.")
    assert check_lock_violation(
        [("LBRANCH", "Never push to the main branch.")],
        tool_name="Bash",
        tool_input={"command": "git push origin main"},
    ) == ("LBRANCH", "Never push to the main branch.")

    # Shell wrapper (-c) still enforces edit prohibitions on inner command.
    assert check_lock_violation(
        [("L8", "Never edit the billing ledger schema without a migration file.")],
        tool_name="Bash",
        tool_input={"command": "bash -c \"sed -i 's/a/b/' db/billing_ledger_schema.sql\""},
    ) == ("L8", "Never edit the billing ledger schema without a migration file.")

    # Read-only echo mentioning exception word does not satisfy exception clause.
    assert check_lock_violation(
        [("L8", "Never edit the billing ledger schema without a migration file.")],
        tool_name="Bash",
        tool_input={"command": "echo migration && sed -i 's/a/b/' db/billing_ledger_schema.sql"},
    ) == ("L8", "Never edit the billing ledger schema without a migration file.")
