"""Regression tests for #2065: follow-ups from #2064 onboard typing.

Covers:
1. Stale pre-#2064 `/aelf:onboard` slash/skill detection across Claude,
   Antigravity, and Codex, surfacing warnings in `aelf doctor`,
   `aelf upgrade-cmd`, and `SessionStart`, and refreshing via `aelf setup`.
2. Concurrent `start_onboard_session` / `--emit-candidates --yes` runs on
   one store serialize under `BEGIN IMMEDIATE` without `IntegrityError`.
3. `aelf store split` copies `onboard_pair_labels` rows matching copied
   beliefs (and handles pre-#2064 stores lacking `onboard_pair_labels`).
4. `MemoryStore._maybe_rehash_speculative_v2` skips `EDGE_WRITER_ONBOARD`
   `RELATES_TO` edges when recomputing speculative `content_hash`.
5. `PoolItem` is public and exported in `aelfrice.classification.__all__`
   alongside `select_candidate_pairs`.
"""
from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import subprocess
import threading
from pathlib import Path

import pytest

from aelfrice import classification
from aelfrice import cli as cli_mod
from aelfrice import hook as hook_mod
from aelfrice import lifecycle
from aelfrice import setup as setup_mod
from aelfrice.classification import (
    HostClassification,
    HostEdgeLabel,
    PoolItem,
    accept_classifications,
    select_candidate_pairs,
    start_onboard_session,
)
from aelfrice.doctor import diagnose, format_report
from aelfrice.host_antigravity import (
    antigravity_skill_from_slash,
    install_antigravity_skills,
    modified_antigravity_skills,
)
from aelfrice.models import (
    BELIEF_FACTUAL,
    EDGE_RELATES_TO,
    EDGE_WRITER_ONBOARD,
    LOCK_NONE,
    RETENTION_FACT,
    Belief,
    Edge,
    Phantom,
)
from aelfrice.setup import (
    install_slash_commands,
    is_stale_onboard_slash_text,
    stale_onboard_slash_files,
)
from aelfrice.store import (
    SCHEMA_META_SPECULATIVE_HASH_V2_COMPLETE,
    MemoryStore,
)
from aelfrice.wonder.lifecycle import wonder_ingest

_PRE_2064_ONBOARD_MD = """---
name: aelf:onboard
description: Scan a project directory and ingest beliefs into aelfrice memory.
---
1. Parse `$ARGUMENTS`. If it contains `--no-subagents`, run
   `aelf onboard "<path>" --llm-classify=false` and stop.
2. Run `aelf onboard "<path>" --emit-candidates` and capture `session_id`.
"""


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        [
            "git",
            "-c",
            "user.email=test@example.com",
            "-c",
            "user.name=Test",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        cwd=str(cwd),
        check=True,
        capture_output=True,
        timeout=60,
    )


# ---------------------------------------------------------------------------
# 1. Stale pre-#2064 /aelf:onboard slash/skill detection and refresh
# ---------------------------------------------------------------------------


def test_stale_onboard_slash_detection_warns_and_refreshes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    db = tmp_path / "memory.db"
    MemoryStore(str(db)).close()
    monkeypatch.setenv("AELFRICE_DB", str(db))
    monkeypatch.setenv("AELFRICE_USER_DB", str(tmp_path / "user.db"))

    slash_dir = home / ".claude" / "commands" / "aelf"
    slash_dir.mkdir(parents=True)
    monkeypatch.setattr(setup_mod, "SLASH_COMMANDS_DIR_DEFAULT", slash_dir)
    claude_onboard = slash_dir / "onboard.md"
    claude_onboard.write_text(_PRE_2064_ONBOARD_MD, encoding="utf-8")

    ag_home = tmp_path / "ag-home"
    ag_home.mkdir()
    monkeypatch.setenv("ANTIGRAVITY_HOME", str(ag_home))
    ag_skills = ag_home / "skills"
    ag_onboard_dir = ag_skills / "aelf-onboard"
    ag_onboard_dir.mkdir(parents=True)
    _, pre_ag_text = antigravity_skill_from_slash(
        "onboard.md", _PRE_2064_ONBOARD_MD
    )
    (ag_onboard_dir / "SKILL.md").write_text(pre_ag_text, encoding="utf-8")

    # Current bundled onboard.md is NOT stale.
    bundled = setup_mod.bundled_slash_files()["onboard.md"]
    assert not is_stale_onboard_slash_text(bundled)
    _, cur_ag_text = antigravity_skill_from_slash("onboard.md", bundled)
    assert not is_stale_onboard_slash_text(cur_ag_text)
    assert is_stale_onboard_slash_text(_PRE_2064_ONBOARD_MD)
    assert is_stale_onboard_slash_text(
        "Run `aelf onboard . --emit-candidates` now."
    )

    findings = stale_onboard_slash_files()
    assert {h for h, _, _ in findings} >= {"claude", "antigravity"}

    # Claude doctor warns about stale slash commands.
    report = diagnose(
        user_settings=tmp_path / "no-settings.json",
        project_root=tmp_path / "noproj",
        hook_failures_log=tmp_path / "no-failures.log",
        aelfrice_projects_dir=tmp_path / "no-projects",
        slash_commands_dir=slash_dir,
        known_cli_subcommands=frozenset({"onboard"}),
    )
    assert report.stale_slash_commands == ["onboard"]
    rendered = format_report(report)
    assert "/aelf:onboard" in rendered
    assert "aelf setup" in rendered

    # Antigravity modified skill check flags stale aelf-onboard.
    assert "aelf-onboard" in modified_antigravity_skills(ag_skills)

    # `aelf upgrade-cmd` warns without emitting a `run:` line when up to date.
    monkeypatch.setattr(
        cli_mod,
        "upgrade_advice",
        lambda: lifecycle.UpgradeAdvice(
            command="uv tool upgrade aelfrice", context="uv_tool"
        ),
    )
    monkeypatch.setattr(cli_mod, "detect_reachable_installs", lambda: ())
    current = lifecycle.UpdateStatus(
        update_available=False,
        installed="6.0.0",
        latest="6.0.0",
        checked=0.0,
        sha256=None,
    )
    monkeypatch.setattr(cli_mod, "check_for_update", lambda: current)
    monkeypatch.setattr(cli_mod, "_read_update_cache", lambda: current)
    monkeypatch.setattr(cli_mod, "_update_check_disabled", lambda: False)
    monkeypatch.setattr(cli_mod, "_clear_update_cache", lambda: None)
    up_buf = io.StringIO()
    assert cli_mod.main(["upgrade-cmd"], out=up_buf) == 0
    up_out = up_buf.getvalue()
    assert "warning: stale /aelf:onboard file" in up_out
    assert "aelf setup --host antigravity" in up_out
    assert "run:" not in up_out

    # SessionStart emits a one-line notice for Claude and Antigravity,
    # skipping post-compaction fires.
    cl_out = io.StringIO()
    rc = hook_mod.session_start(
        stdin=io.StringIO(json.dumps({"session_id": "s1", "source": "startup"})),
        stdout=cl_out,
        stderr=io.StringIO(),
    )
    assert rc == 0
    assert "stale /aelf:onboard file" in cl_out.getvalue()
    assert "aelf setup" in cl_out.getvalue()

    ag_out = io.StringIO()
    rc_ag = hook_mod.session_start(
        stdin=io.StringIO(json.dumps({"session_id": "s2", "source": "startup"})),
        stdout=ag_out,
        stderr=io.StringIO(),
        host="antigravity",
    )
    assert rc_ag == 0
    ag_payload = json.loads(ag_out.getvalue())
    ag_steps = ag_payload.get("injectSteps", [])
    assert any(
        "stale /aelf:onboard file" in str(step)
        and "aelf setup --host antigravity" in str(step)
        for step in ag_steps
    ), ag_payload

    compact_out = io.StringIO()
    assert hook_mod.session_start(
        stdin=io.StringIO(json.dumps({"session_id": "s1", "source": "compact"})),
        stdout=compact_out,
        stderr=io.StringIO(),
    ) == 0
    assert "stale /aelf:onboard file" not in compact_out.getvalue()

    # Refreshing via setup clears all stale findings.
    install_slash_commands(slash_dir)
    install_antigravity_skills(ag_skills)
    assert stale_onboard_slash_files() == []
    assert modified_antigravity_skills(ag_skills) == []

    after_cl = io.StringIO()
    hook_mod.session_start(
        stdin=io.StringIO(json.dumps({"session_id": "s3", "source": "startup"})),
        stdout=after_cl,
        stderr=io.StringIO(),
    )
    assert "stale /aelf:onboard file" not in after_cl.getvalue()


# ---------------------------------------------------------------------------
# 2. Concurrent --emit-candidates / start_onboard_session on one store
# ---------------------------------------------------------------------------


@pytest.mark.timeout(120)
def test_concurrent_start_onboard_session_never_collides(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "README.md").write_text(
        "# Service\n\n"
        "The cache uses redis for session tokens.\n\n"
        "All requests require TLS 1.3 in production.\n",
        encoding="utf-8",
    )
    db = tmp_path / "shared.db"
    MemoryStore(str(db)).close()

    barrier = threading.Barrier(2)
    results: list[str] = []
    errors: list[Exception] = []
    lock = threading.Lock()

    def worker() -> None:
        s = MemoryStore(str(db), busy_timeout_ms=10_000)
        try:
            barrier.wait(timeout=10)
            res = start_onboard_session(
                s, repo, now="2026-12-01T00:00:00Z"
            )
            with lock:
                results.append(res.session_id)
        except Exception as exc:
            with lock:
                errors.append(exc)
        finally:
            s.close()

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)

    assert not errors, errors
    assert len(results) == 2
    assert len(set(results)) == 2
    verify = MemoryStore(str(db))
    try:
        assert verify.count_onboard_sessions() == 2
    finally:
        verify.close()


# ---------------------------------------------------------------------------
# 3. aelf store split copies onboard_pair_labels
# ---------------------------------------------------------------------------


@pytest.mark.timeout(120)
def test_store_split_copies_onboard_pair_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    folder = repo / "proj"
    folder.mkdir(parents=True)
    (folder / ".aelfrice.toml").write_text(
        '[store]\npath = ".aelfrice/store"\n', encoding="utf-8"
    )
    (repo / ".gitignore").write_text(".aelfrice/\n", encoding="utf-8")
    (folder / "README.md").write_text(
        "# Widget\n\n"
        "Widget cache timeout defaults to thirty seconds in production.\n\n"
        "Widget cache timeout defaults to sixty seconds in staging.\n",
        encoding="utf-8",
    )
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "init")

    monkeypatch.delenv("AELFRICE_DB", raising=False)
    monkeypatch.chdir(repo)

    git_dir = Path(
        subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=str(repo),
            text=True,
            timeout=30,
        ).strip()
    )
    if not git_dir.is_absolute():
        git_dir = (repo / git_dir).resolve()
    repo_db = git_dir / "aelfrice" / "memory.db"
    repo_db.parent.mkdir(parents=True, exist_ok=True)
    src_store = MemoryStore(str(repo_db))
    try:
        started = start_onboard_session(
            src_store, folder, now="2026-12-01T00:00:00Z"
        )
        assert len(started.sentences) == 2
        assert len(started.pairs) == 1
        pair = started.pairs[0]
        accepted = accept_classifications(
            src_store,
            started.session_id,
            [
                HostClassification(s.index, BELIEF_FACTUAL, True)
                for s in started.sentences
            ],
            edges=[
                HostEdgeLabel(
                    pair.src, pair.dst, "relates_to", "both configure cache timeout"
                )
            ],
            now="2026-12-01T00:01:00Z",
        )
        assert accepted.edges_written == 1
        src_labels = src_store.list_onboard_pair_labels()
        assert len(src_labels) == 1
    finally:
        src_store.close()

    from aelfrice.store_split import split_store

    dry = split_store(repo, apply=False)
    assert not dry.failed
    assert len(dry.targets) == 1
    assert dry.targets[0].copied["pair_labels"] == 1

    applied = split_store(repo, apply=True)
    assert not applied.failed
    assert applied.targets[0].copied["pair_labels"] == 1

    target_db = folder / ".aelfrice" / "store" / "memory.db"
    target_store = MemoryStore(str(target_db))
    try:
        assert target_store.list_onboard_pair_labels() == src_labels
        # Re-running emit-candidates on the folder store does NOT hand out
        # the already-labeled pair again.
        again = start_onboard_session(
            target_store, folder, now="2026-12-01T00:02:00Z"
        )
        assert again.pairs == []
    finally:
        target_store.close()

    # Second split copies nothing.
    second = split_store(repo, apply=True)
    assert all(v == 0 for v in second.targets[0].copied.values())


@pytest.mark.timeout(120)
def test_store_split_handles_missing_onboard_pair_labels_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    folder = repo / "proj"
    folder.mkdir(parents=True)
    (folder / ".aelfrice.toml").write_text(
        '[store]\npath = ".aelfrice/store"\n', encoding="utf-8"
    )
    (repo / ".gitignore").write_text(".aelfrice/\n", encoding="utf-8")
    (folder / "README.md").write_text(
        "# Legacy\n\nLegacy store predates onboard pair labels table.\n",
        encoding="utf-8",
    )
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "init")

    monkeypatch.delenv("AELFRICE_DB", raising=False)
    monkeypatch.chdir(repo)

    git_dir = Path(
        subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=str(repo),
            text=True,
            timeout=30,
        ).strip()
    )
    if not git_dir.is_absolute():
        git_dir = (repo / git_dir).resolve()
    repo_db = git_dir / "aelfrice" / "memory.db"
    repo_db.parent.mkdir(parents=True, exist_ok=True)
    src_store = MemoryStore(str(repo_db))
    try:
        started = start_onboard_session(
            src_store, folder, now="2026-12-01T00:00:00Z"
        )
        accept_classifications(
            src_store,
            started.session_id,
            [
                HostClassification(s.index, BELIEF_FACTUAL, True)
                for s in started.sentences
            ],
            now="2026-12-01T00:01:00Z",
        )
    finally:
        src_store.close()

    # Drop onboard_pair_labels from source (and pre-create a target lacking it)
    # to simulate pre-#2064 stores.
    con = sqlite3.connect(str(repo_db))
    try:
        con.execute("DROP TABLE onboard_pair_labels")
        con.commit()
    finally:
        con.close()

    target_db = folder / ".aelfrice" / "store" / "memory.db"
    target_db.parent.mkdir(parents=True, exist_ok=True)
    MemoryStore(str(target_db)).close()
    con_t = sqlite3.connect(str(target_db))
    try:
        con_t.execute("DROP TABLE onboard_pair_labels")
        con_t.commit()
    finally:
        con_t.close()

    from aelfrice.store_split import split_store

    dry = split_store(repo, apply=False)
    assert not dry.failed
    assert dry.targets[0].copied["beliefs"] == 1
    assert dry.targets[0].copied["pair_labels"] == 0

    applied = split_store(repo, apply=True)
    assert not applied.failed
    assert applied.targets[0].copied["beliefs"] == 1
    assert applied.targets[0].copied["pair_labels"] == 0


# ---------------------------------------------------------------------------
# 4. _maybe_rehash_speculative_v2 filters out EDGE_WRITER_ONBOARD edges
# ---------------------------------------------------------------------------


def test_maybe_rehash_speculative_v2_skips_onboard_relates_to_edges(
    tmp_path: Path,
) -> None:
    db = str(tmp_path / "spec_onboard_edge.db")
    s = MemoryStore(db)
    for bid in ("a", "b", "c"):
        s.insert_belief(
            Belief(
                id=bid,
                content=f"constituent {bid}",
                content_hash=f"ch_{bid}",
                alpha=1.0,
                beta=1.0,
                type=BELIEF_FACTUAL,
                lock_level=LOCK_NONE,
                locked_at=None,
                created_at="2026-05-01T00:00:00+00:00",
                last_retrieved_at=None,
                retention_class=RETENTION_FACT,
            )
        )
    wonder_ingest(
        s,
        [
            Phantom(
                constituent_belief_ids=("a", "b"),
                generator="subagent_dispatch:axis_A",
                content="phantom content",
                score=0.75,
            )
        ],
    )
    phantom_candidates = [
        bid for bid in s.list_belief_ids() if bid not in ("a", "b", "c")
    ]
    assert len(phantom_candidates) == 1
    phantom_id = phantom_candidates[0]
    phantom_belief = s.get_belief(phantom_id)
    assert phantom_belief is not None
    expected_v2 = phantom_belief.content_hash

    # Add an onboarding RELATES_TO edge from the phantom to an unrelated belief.
    s.insert_edge(
        Edge(
            src=phantom_id,
            dst="c",
            type=EDGE_RELATES_TO,
            weight=0.3,
            anchor_text="shared topic",
            writer=EDGE_WRITER_ONBOARD,
        )
    )
    s.close()

    v1_hash = hashlib.sha256(b"wonder_ingest:a:b").hexdigest()
    con = sqlite3.connect(db)
    try:
        con.execute(
            "UPDATE beliefs SET content_hash = ? WHERE id = ?",
            (v1_hash, phantom_id),
        )
        con.execute(
            "DELETE FROM schema_meta WHERE key = ?",
            (SCHEMA_META_SPECULATIVE_HASH_V2_COMPLETE,),
        )
        con.commit()
    finally:
        con.close()

    reopened = MemoryStore(db)
    reopened.close()
    con2 = sqlite3.connect(db)
    try:
        got = con2.execute(
            "SELECT content_hash FROM beliefs WHERE id = ?",
            (phantom_id,),
        ).fetchone()
        assert got is not None
        assert str(got[0]) == expected_v2
    finally:
        con2.close()


# ---------------------------------------------------------------------------
# 5. PoolItem is public alongside select_candidate_pairs
# ---------------------------------------------------------------------------


def test_pool_item_is_public_and_exported() -> None:
    assert "PoolItem" in classification.__all__
    assert "select_candidate_pairs" in classification.__all__
    items = [
        PoolItem(
            ref=0,
            text="Cache server listens on port 6379 for sessions.",
            source="doc:README.md:p0",
        ),
        PoolItem(
            ref=1,
            text="Cache server listens on port 6380 for metrics.",
            source="doc:README.md:p1",
        ),
    ]
    pairs = select_candidate_pairs(items, set())
    assert len(pairs) == 1
