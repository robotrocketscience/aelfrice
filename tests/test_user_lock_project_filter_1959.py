"""Tests for per-project / per-path filters on user-scope locks (#1959)."""
from __future__ import annotations

import io
import json
import sqlite3
from pathlib import Path

import pytest

from aelfrice import hook_agent_context, hook_search_tool
from aelfrice.cli import main as cli_main
from aelfrice.doctor import diagnose_user_lock_duplicates, diagnose_user_lock_share
from aelfrice.hook import session_start, user_prompt_submit
from aelfrice.lock_project import (
    LockProjectFilter,
    LockProjectFilterError,
    format_project_filter,
    parse_project_filters,
    project_matches,
)
from aelfrice.models import BELIEF_FACTUAL, LOCK_USER, Belief
from aelfrice.replay import (
    MUTABLE_FIELDS,
    _mutable_fields_diff,  # pyright: ignore[reportPrivateUsage]
)
from aelfrice.store import MemoryStore


def _run_cli(
    argv: list[str],
    *,
    monkeypatch: pytest.MonkeyPatch | None = None,
    cwd: Path | None = None,
) -> tuple[int, str, str]:
    if monkeypatch is not None and cwd is not None:
        monkeypatch.chdir(cwd)
    out = io.StringIO()
    err = io.StringIO()
    old_out = __import__("sys").stdout
    old_err = __import__("sys").stderr
    try:
        __import__("sys").stdout = out
        __import__("sys").stderr = err
        try:
            rc = cli_main(argv)
        except SystemExit as exc:
            rc = int(exc.code) if isinstance(exc.code, int) else 1
    finally:
        __import__("sys").stdout = old_out
        __import__("sys").stderr = old_err
    return rc, out.getvalue(), err.getvalue()


def _make_git_repo(root: Path, *, name: str | None = None) -> Path:
    repo = root if name is None else (root / name)
    git_dir = repo / ".git"
    (git_dir / "objects").mkdir(parents=True, exist_ok=True)
    (git_dir / "refs").mkdir(parents=True, exist_ok=True)
    (git_dir / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    return repo


def _setup_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path, Path, Path]:
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    user_db = home / ".aelfrice" / "user" / "memory.db"
    repo_a = _make_git_repo(tmp_path / "workspace", name="alpha-repo")
    repo_b = _make_git_repo(tmp_path / "other", name="beta-repo")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("AELFRICE_USER_DB", str(user_db))
    monkeypatch.delenv("AELFRICE_DB", raising=False)
    monkeypatch.delenv("AELFRICE_MEMORY_BLOCK", raising=False)
    monkeypatch.setenv("AELFRICE_SKIP_SEEN_BELIEFS", "0")
    monkeypatch.setenv("AELFRICE_ENTITY_INDEX", "0")
    return user_db, repo_a, repo_b, home


def test_lock_project_filter_name_path_prefix_and_worktree_matching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))

    work_dir = tmp_path / "work"
    repo_alpha = _make_git_repo(work_dir, name="alpha")
    repo_alpha_sub = repo_alpha / "packages" / "core"
    repo_alpha_sub.mkdir(parents=True)
    repo_alphabeta = _make_git_repo(tmp_path / "work2", name="alphabeta")

    # Linked worktree pointing back to repo_alpha/.git/worktrees/wt1
    wt_git_meta = repo_alpha / ".git" / "worktrees" / "wt1"
    wt_git_meta.mkdir(parents=True)
    (wt_git_meta / "commondir").write_text("../..\n", encoding="utf-8")
    wt_dir = tmp_path / "worktrees" / "alpha-feature"
    wt_dir.mkdir(parents=True)
    (wt_dir / ".git").write_text(f"gitdir: {wt_git_meta}\n", encoding="utf-8")

    # Repo-name filter matches repo root, subdir, and linked worktree, not prefix sibling.
    flt_name = parse_project_filters(["alpha"])
    assert flt_name.patterns == ("alpha",)
    raw_name = flt_name.to_json()
    assert raw_name is not None
    assert project_matches(raw_name, cwd=repo_alpha) is True
    assert project_matches(raw_name, cwd=repo_alpha_sub) is True
    assert project_matches(raw_name, cwd=wt_dir) is True
    assert project_matches(raw_name, cwd=repo_alphabeta) is False

    # Path-prefix filter matches exact and descendant dirs, respects path boundaries.
    flt_path = parse_project_filters([str(work_dir)])
    raw_path = flt_path.to_json()
    assert project_matches(raw_path, cwd=repo_alpha) is True
    assert project_matches(raw_path, cwd=repo_alpha_sub) is True
    assert project_matches(raw_path, cwd=repo_alphabeta) is False
    # Linked worktree matches via its common main checkout under work_dir!
    assert project_matches(raw_path, cwd=wt_dir) is True

    # Multiple filters match via OR.
    flt_multi = parse_project_filters(["beta-only", str(work_dir)])
    assert project_matches(flt_multi.to_json(), cwd=repo_alpha) is True

    # Null / empty / malformed JSON gracefully falls back to global.
    assert project_matches(None, cwd=repo_alphabeta) is True
    assert project_matches("", cwd=repo_alphabeta) is True
    assert project_matches("{broken", cwd=repo_alphabeta) is True
    assert LockProjectFilter.from_json(None) is None
    assert LockProjectFilter.from_json("{broken") is None
    assert format_project_filter(raw_name) == "alpha"

    with pytest.raises(LockProjectFilterError):
        parse_project_filters(["   "])


def test_store_migration_persistence_clear_and_replay_roundtrip(
    tmp_path: Path,
) -> None:
    db = tmp_path / "legacy.db"
    # Simulate an existing DB without the lock_project column.
    conn = sqlite3.connect(str(db))
    conn.execute(
        """
        CREATE TABLE beliefs (
            id TEXT PRIMARY KEY,
            content TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            alpha REAL DEFAULT 1.0,
            beta REAL DEFAULT 1.0,
            type TEXT DEFAULT 'factual',
            retention_class TEXT,
            topic TEXT,
            valid_from TEXT,
            valid_to TEXT,
            lock_level TEXT,
            locked_at TEXT,
            lock_expires_at TEXT,
            lock_trigger TEXT,
            corroboration_count INTEGER DEFAULT 0,
            created_at TEXT,
            last_retrieved_at TEXT,
            last_confirmed_at TEXT,
            last_decay_at TEXT,
            origin TEXT DEFAULT 'user_typed',
            origin_ref TEXT,
            confidence REAL DEFAULT 0.5,
            retrieval_count INTEGER DEFAULT 0,
            session_id TEXT,
            project_context TEXT,
            scope TEXT DEFAULT 'project'
        )
        """
    )
    conn.commit()
    conn.close()

    store = MemoryStore(str(db))
    try:
        flt = parse_project_filters(["repo-x", "/srv/repos"]).to_json()
        b = Belief(
            id="ULP01",
            content="Always verify deployment checksums in repo-x.",
            content_hash="h_ulp01",
            alpha=9.0,
            beta=0.5,
            type=BELIEF_FACTUAL,
            lock_level=LOCK_USER,
            locked_at="2026-04-26T00:00:00Z",
            lock_expires_at="2000-01-01T00:00:00Z",
            lock_project=flt,
            created_at="2026-04-26T00:00:00Z",
            last_retrieved_at=None,
        )
        store.insert_belief(b)
        got = store.get_belief("ULP01")
        assert got is not None
        assert got.lock_project == flt

        # Update lock_project
        flt2 = parse_project_filters(["repo-y"]).to_json()
        got.lock_project = flt2
        store.update_belief(got)
        got2 = store.get_belief("ULP01")
        assert got2 is not None
        assert got2.lock_project == flt2

        # Expired lock sweep clears lock_project along with lock metadata.
        swept = store.sweep_expired_locks()
        assert swept == 1
        after_sweep = store.get_belief("ULP01")
        assert after_sweep is not None
        assert after_sweep.lock_project is None
    finally:
        store.close()

    # Replay classifies lock_project as a mutable field and detects diffs cleanly.
    assert "lock_project" in MUTABLE_FIELDS
    b_a = Belief(
        id="R01",
        content="Replay project lock rule.",
        content_hash="h_r01",
        alpha=9.0,
        beta=0.5,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_USER,
        locked_at="2026-04-26T00:00:00Z",
        lock_project=parse_project_filters(["alpha"]).to_json(),
        created_at="2026-04-26T00:00:00Z",
        last_retrieved_at=None,
    )
    b_b = Belief(
        id="R01",
        content="Replay project lock rule.",
        content_hash="h_r01",
        alpha=9.0,
        beta=0.5,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_USER,
        locked_at="2026-04-26T00:00:00Z",
        lock_project=None,
        created_at="2026-04-26T00:00:00Z",
        last_retrieved_at=None,
    )
    diff = _mutable_fields_diff(b_a, b_b)
    assert "lock_project" in diff


def test_cli_lock_project_flags_preserve_clear_locked_and_show(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    user_db, repo_a, repo_b, _ = _setup_env(tmp_path, monkeypatch)

    # --project without --user fails cleanly
    rc, _, err = _run_cli(
        ["lock", "Rule without user flag.", "--project", "alpha-repo"],
        monkeypatch=monkeypatch,
        cwd=repo_a,
    )
    assert rc == 1
    assert "--project requires --user" in err

    # --clear-project without --user fails cleanly
    rc, _, err = _run_cli(
        ["lock", "Rule without user flag.", "--clear-project"],
        monkeypatch=monkeypatch,
        cwd=repo_a,
    )
    assert rc == 1
    assert "--clear-project requires --user" in err

    # Seed repo lock and reject --promote-user with --project / --clear-project
    rc, _, _ = _run_cli(
        ["lock", "Repo rule to promote."],
        monkeypatch=monkeypatch,
        cwd=repo_a,
    )
    assert rc == 0
    rstore = MemoryStore(str(repo_a / ".git" / "aelfrice" / "memory.db"))
    try:
        repo_id = rstore.list_locked_beliefs()[0].id
    finally:
        rstore.close()

    rc, _, err = _run_cli(
        ["lock", "--promote-user", repo_id, "--project", "alpha-repo"],
        monkeypatch=monkeypatch,
        cwd=repo_a,
    )
    assert rc == 1
    assert "--promote-user" in err

    # Lock in user store with repeatable --project
    stmt = "Never bypass alpha-repo smoke checks."
    rc, out, _ = _run_cli(
        ["lock", "--user", stmt, "--project", "alpha-repo", "--project", str(repo_b)],
        monkeypatch=monkeypatch,
        cwd=repo_a,
    )
    assert rc == 0
    assert "project: alpha-repo," in out
    assert "matching repositories" in out

    # Re-lock --user without --project / --clear-project preserves filter
    rc, out, _ = _run_cli(
        ["lock", "--user", stmt],
        monkeypatch=monkeypatch,
        cwd=repo_a,
    )
    assert rc == 0
    assert "project: alpha-repo," in out

    # aelf locked / locked --user / locked --json / aelf show display filter
    rc, out, _ = _run_cli(
        ["locked", "--user"], monkeypatch=monkeypatch, cwd=repo_a
    )
    assert rc == 0
    assert "Repo rule to promote." not in out
    assert f"[user] [project: alpha-repo, {repo_b.resolve()}]" in out

    rc, jout, _ = _run_cli(
        ["locked", "--user", "--json"], monkeypatch=monkeypatch, cwd=repo_a
    )
    assert rc == 0
    rows = json.loads(jout)
    assert len(rows) == 1
    assert rows[0]["lock_project"] == ["alpha-repo", str(repo_b.resolve())]

    uid = str(rows[0]["id"])
    rc, sout, _ = _run_cli(["show", uid], monkeypatch=monkeypatch, cwd=repo_a)
    assert rc == 0
    assert f"project: alpha-repo, {repo_b.resolve()}" in sout

    # --clear-project removes the filter
    rc, out, _ = _run_cli(
        ["lock", "--user", stmt, "--clear-project"],
        monkeypatch=monkeypatch,
        cwd=repo_a,
    )
    assert rc == 0
    assert "project: cleared (global)" in out

    rc, jout2, _ = _run_cli(
        ["locked", "--user", "--json"], monkeypatch=monkeypatch, cwd=repo_a
    )
    assert rc == 0
    assert json.loads(jout2)[0]["lock_project"] is None
    assert user_db.exists()


def test_hooks_inject_only_matching_user_locks_across_repos_and_subagent_and_search_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _user_db, repo_a, repo_b, _ = _setup_env(tmp_path, monkeypatch)

    rc, _, _ = _run_cli(
        ["lock", "--user", "Global invariant for all repositories."],
        monkeypatch=monkeypatch,
        cwd=repo_a,
    )
    assert rc == 0
    rc, _, _ = _run_cli(
        ["lock", "--user", "Alpha-only database migration constraint.", "--project", "alpha-repo"],
        monkeypatch=monkeypatch,
        cwd=repo_a,
    )
    assert rc == 0
    rc, _, _ = _run_cli(
        ["lock", "--user", "Beta-only release pipeline safeguard.", "--project", "beta-repo"],
        monkeypatch=monkeypatch,
        cwd=repo_a,
    )
    assert rc == 0
    # Add prohibitive lock only for beta-repo to test hook_search_tool
    rc, _, _ = _run_cli(
        [
            "lock",
            "--user",
            "NEVER run grep directly in beta-repo codebase.",
            "--project",
            "beta-repo",
            "--trigger",
            "action:Bash",
        ],
        monkeypatch=monkeypatch,
        cwd=repo_a,
    )
    assert rc == 0

    def _ups_for(repo: Path) -> str:
        monkeypatch.chdir(repo)
        out = io.StringIO()
        payload = json.dumps(
            {
                "session_id": f"s-{repo.name}",
                "transcript_path": "/dev/null",
                "cwd": str(repo),
                "hook_event_name": "UserPromptSubmit",
                "prompt": "Check release pipeline migration safeguard.",
            }
        )
        assert user_prompt_submit(
            stdin=io.StringIO(payload), stdout=out, stderr=io.StringIO()
        ) == 0
        return out.getvalue()

    ups_a = _ups_for(repo_a)
    assert "Global invariant for all repositories." in ups_a
    assert "Alpha-only database migration constraint." in ups_a
    assert "Beta-only release pipeline safeguard." not in ups_a

    ups_b = _ups_for(repo_b)
    assert "Global invariant for all repositories." in ups_b
    assert "Beta-only release pipeline safeguard." in ups_b
    assert "Alpha-only database migration constraint." not in ups_b

    # SessionStart uses payload cwd even when process cwd is elsewhere
    monkeypatch.chdir(tmp_path)
    ss_out = io.StringIO()
    assert session_start(
        stdin=io.StringIO(
            json.dumps(
                {
                    "session_id": "ss-a",
                    "source": "startup",
                    "cwd": str(repo_a),
                    "hook_event_name": "SessionStart",
                }
            )
        ),
        stdout=ss_out,
        stderr=io.StringIO(),
    ) == 0
    assert "Alpha-only database migration constraint." in ss_out.getvalue()
    assert "Beta-only release pipeline safeguard." not in ss_out.getvalue()

    # Ensure both repos have an initialized store for hook_agent_context/search_tool
    MemoryStore(str(repo_a / ".git" / "aelfrice" / "memory.db")).close()
    MemoryStore(str(repo_b / ".git" / "aelfrice" / "memory.db")).close()

    # hook_agent_context only surfaces matching project locks
    monkeypatch.chdir(repo_a)
    ac_out = io.StringIO()
    ac_err = io.StringIO()
    assert hook_agent_context.main(
        stdin=io.StringIO(
            json.dumps(
                {
                    "hook_event_name": "PreToolUse",
                    "tool_name": next(iter(hook_agent_context.AGENT_TOOL_NAMES)),
                    "tool_input": {"prompt": "check migration constraint"},
                    "cwd": str(repo_a),
                    "session_id": "ac-a",
                }
            )
        ),
        stdout=ac_out,
        stderr=ac_err,
    ) == 0
    assert ac_err.getvalue() == ""
    ac_text = ac_out.getvalue()
    assert "Alpha-only database migration constraint." in ac_text
    assert "Beta-only release pipeline safeguard." not in ac_text

    # hook_search_tool ignores beta-only prohibitive lock when cwd is repo_a
    st_a_out = io.StringIO()
    rc_a = hook_search_tool.main(
        stdin=io.StringIO(
            json.dumps(
                {
                    "hook_event_name": "PreToolUse",
                    "tool_name": "Bash",
                    "tool_input": {"command": "grep foo bar"},
                    "cwd": str(repo_a),
                    "session_id": "st-a",
                }
            )
        ),
        stdout=st_a_out,
        stderr=io.StringIO(),
    )
    assert rc_a == 0
    assert "Beta-only" not in st_a_out.getvalue()
    assert "NEVER run grep directly in beta-repo" not in st_a_out.getvalue()

    # In beta-repo, both hook_agent_context and hook_search_tool include beta-repo locks.
    monkeypatch.chdir(repo_b)
    ac_b_out = io.StringIO()
    assert hook_agent_context.main(
        stdin=io.StringIO(
            json.dumps(
                {
                    "hook_event_name": "PreToolUse",
                    "tool_name": next(iter(hook_agent_context.AGENT_TOOL_NAMES)),
                    "tool_input": {"prompt": "check release pipeline"},
                    "cwd": str(repo_b),
                    "session_id": "ac-b",
                }
            )
        ),
        stdout=ac_b_out,
        stderr=io.StringIO(),
    ) == 0
    assert "Beta-only release pipeline safeguard." in ac_b_out.getvalue()
    assert "Alpha-only database migration constraint." not in ac_b_out.getvalue()

    st_b_out = io.StringIO()
    hook_search_tool.main(
        stdin=io.StringIO(
            json.dumps(
                {
                    "hook_event_name": "PreToolUse",
                    "tool_name": "Bash",
                    "tool_input": {"command": "grep foo bar"},
                    "cwd": str(repo_b),
                    "session_id": "st-b",
                }
            )
        ),
        stdout=st_b_out,
        stderr=io.StringIO(),
    )
    assert "Beta-only release pipeline safeguard." in st_b_out.getvalue() or "NEVER run grep directly in beta-repo" in st_b_out.getvalue()


def test_doctor_and_in_both_scopes_ignore_non_matching_project_user_locks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _user_db, repo_a, repo_b, _ = _setup_env(tmp_path, monkeypatch)

    dup_text = "Always validate checksums before applying release manifest."
    rc, _, _ = _run_cli(["lock", dup_text], monkeypatch=monkeypatch, cwd=repo_a)
    assert rc == 0
    # Same text in user store, scoped ONLY to beta-repo -> shouldn't collide in alpha-repo!
    rc, _, _ = _run_cli(
        ["lock", "--user", dup_text, "--project", "beta-repo"],
        monkeypatch=monkeypatch,
        cwd=repo_a,
    )
    assert rc == 0

    monkeypatch.chdir(repo_a)
    rc, _, lerr = _run_cli(["locked"], monkeypatch=monkeypatch, cwd=repo_a)
    assert rc == 0
    assert "locked in both" not in lerr

    repo_a_db = str(repo_a / ".git" / "aelfrice" / "memory.db")
    dup_a = diagnose_user_lock_duplicates(repo_a_db)
    assert dup_a.known is True
    assert dup_a.pairs == ()

    # Extra non-matching user locks do not count toward user_lock_share
    share_a = diagnose_user_lock_share(repo_a_db, project_root=repo_a)
    assert share_a.known is True
    assert share_a.total == 0

    # In beta-repo with beta-repo repo lock, near-duplicate warning DOES fire
    rc, _, _ = _run_cli(["lock", dup_text], monkeypatch=monkeypatch, cwd=repo_b)
    assert rc == 0
    monkeypatch.chdir(repo_b)
    repo_b_db = str(repo_b / ".git" / "aelfrice" / "memory.db")
    dup_b = diagnose_user_lock_duplicates(repo_b_db)
    assert dup_b.known is True
    assert len(dup_b.pairs) == 1
    share_b = diagnose_user_lock_share(repo_b_db, project_root=repo_b)
    assert share_b.known is True
    assert share_b.total == 0  # dropped due to near-dup repo lock in beta-repo
    # Add another unique beta-only lock and verify total == 1 (only beta lock counts)
    rc, _, _ = _run_cli(
        ["lock", "--user", "Unique beta safety rule.", "--project", "beta-repo"],
        monkeypatch=monkeypatch,
        cwd=repo_b,
    )
    assert rc == 0
    share_b2 = diagnose_user_lock_share(repo_b_db, project_root=repo_b)
    assert share_b2.total == 1
    assert diagnose_user_lock_share(repo_a_db, project_root=repo_a).total == 0
