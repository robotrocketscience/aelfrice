"""Tests for #1889 (live working-state projection + rebuild_log) and #1547
(path-specific belief_cost_fn on hook_agent_context, context_rebuilder, wonder/dispatch).
"""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
from pathlib import Path

import pytest

from aelfrice import cli as cli_module
from aelfrice import hook, hook_agent_context
from aelfrice.context_rebuilder import (
    _format_block,  # pyright: ignore[reportPrivateUsage]
    _rendered_belief_tokens,  # pyright: ignore[reportPrivateUsage]
    RecentTurn,
    rebuild_v14,
)
from aelfrice.models import (
    BELIEF_FACTUAL,
    LOCK_NONE,
    LOCK_TIER_REFERENCE,
    LOCK_USER,
    RETENTION_FACT,
    RETENTION_SNAPSHOT,
    RETENTION_TRANSIENT,
    Belief,
)
from aelfrice.render_cost import chars_to_tokens
from aelfrice.store import MemoryStore
from aelfrice.wonder.dispatch import (
    _belief_summary,  # pyright: ignore[reportPrivateUsage]
    _belief_summary_cost,  # pyright: ignore[reportPrivateUsage]
    analyze_gaps,
)

pytestmark = pytest.mark.timeout(60)


def _mk(
    bid: str,
    content: str,
    *,
    locked: bool = False,
    lock_tier: str = "frozen",
    retention_class: str = RETENTION_FACT,
    session_id: str | None = None,
) -> Belief:
    h = hashlib.sha256(f"{bid}:{content}".encode("utf-8")).hexdigest()
    return Belief(
        id=bid,
        content=content,
        content_hash=h,
        alpha=1.0,
        beta=1.0,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_USER if locked else LOCK_NONE,
        locked_at="2026-04-26T00:00:00Z" if locked else None,
        lock_tier=lock_tier,
        created_at="2026-04-26T00:00:00Z",
        last_retrieved_at=None,
        session_id=session_id,
        retention_class=retention_class,
    )


def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    for args in (
        ["git", "init", "-q"],
        ["git", "config", "user.email", "test@example.com"],
        ["git", "config", "user.name", "Test User"],
    ):
        subprocess.run(args, cwd=str(repo), check=True, timeout=30)
    (repo / "README.md").write_text("hello\n", encoding="utf-8")
    subprocess.run(
        ["git", "add", "README.md"], cwd=str(repo), check=True, timeout=30
    )
    subprocess.run(
        ["git", "commit", "-q", "-m", "initial commit"],
        cwd=str(repo),
        check=True,
        timeout=30,
    )


def _write_turns_log(transcripts_dir: Path, session_id: str) -> Path:
    transcripts_dir.mkdir(parents=True, exist_ok=True)
    log = transcripts_dir / "turns.jsonl"
    turns = [
        {
            "role": "user" if i % 2 == 0 else "assistant",
            "text": f"turn {i} about the widget config",
            "session_id": session_id,
            "ts": f"2026-04-26T00:0{i}:00Z",
        }
        for i in range(6)
    ]
    log.write_text(
        "\n".join(json.dumps(t) for t in turns) + "\n",
        encoding="utf-8",
    )
    return log


def _isolate_env(
    tmp_path: Path,
    db: Path,
    transcripts_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("AELFRICE_DB", str(db))
    monkeypatch.setenv("AELFRICE_USER_DB", str(home / "user.db"))
    monkeypatch.setenv("AELFRICE_TRANSCRIPTS_DIR", str(transcripts_dir))
    monkeypatch.setenv("AELF_NO_SIDECAR_WARM", "1")
    monkeypatch.setenv("AELFRICE_WONDER_AUTOGC", "0")


# --- #1889: live post-compact working-state projection & rebuild_log --------


@pytest.mark.parametrize("with_lock", [True, False], ids=["lock", "empty"])
def test_session_start_compact_emits_working_state_and_logs_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    with_lock: bool,
) -> None:
    """SessionStart(source='compact') passes project_working_state(cwd, recent)
    to rebuild_v14 in both lock and empty-store modes and records
    `working_state_built: True` in rebuild_log."""
    work = tmp_path / "work"
    _init_git_repo(work)
    db = tmp_path / "memory.db"
    store = MemoryStore(str(db))
    try:
        if with_lock:
            store.insert_belief(
                _mk("L000000000000001", "Always keep working state.", locked=True)
            )
    finally:
        store.close()

    tdir = tmp_path / "transcripts"
    _write_turns_log(tdir, "sess-a104")
    _isolate_env(tmp_path, db, tdir, monkeypatch)
    monkeypatch.chdir(work)

    payload = json.dumps({
        "session_id": "sess-a104",
        "cwd": str(work),
        "source": "compact",
        "hook_event_name": "SessionStart",
        "transcript_path": "",
    })
    sout, serr = io.StringIO(), io.StringIO()
    rc = hook.session_start(stdin=io.StringIO(payload), stdout=sout, stderr=serr)
    assert rc == 0
    assert "Traceback" not in serr.getvalue()
    out = sout.getvalue()
    assert out.count("<aelfrice-rebuild>") == 1
    assert out.count("<working-state>") == 1
    assert "<recent-user-prompts>" in out

    rebuild_log = db.parent / "rebuild_logs" / "sess-a104.jsonl"
    assert rebuild_log.is_file()
    record = json.loads(rebuild_log.read_text(encoding="utf-8").splitlines()[-1])
    assert record["working_state_built"] is True


def test_session_start_compact_manual_mode_skips_working_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Working-state projection sits behind trigger-mode gating: manual mode
    neither invokes project_working_state nor emits <working-state>."""
    work = tmp_path / "work"
    _init_git_repo(work)
    (work / ".aelfrice.toml").write_text(
        '[rebuilder]\ntrigger_mode = "manual"\n',
        encoding="utf-8",
    )
    db = tmp_path / "memory.db"
    store = MemoryStore(str(db))
    try:
        store.insert_belief(_mk("L000000000000001", "pinned rule", locked=True))
    finally:
        store.close()

    tdir = tmp_path / "transcripts"
    _write_turns_log(tdir, "sess-manual")
    _isolate_env(tmp_path, db, tdir, monkeypatch)
    monkeypatch.chdir(work)

    from aelfrice import working_state as ws_mod

    called = False

    def _fail_if_called(*_a: object, **_kw: object) -> object:
        nonlocal called
        called = True
        raise AssertionError("project_working_state should not run in manual mode")

    monkeypatch.setattr(ws_mod, "project_working_state", _fail_if_called)

    payload = json.dumps({
        "session_id": "sess-manual",
        "cwd": str(work),
        "source": "compact",
        "hook_event_name": "SessionStart",
        "transcript_path": "",
    })
    sout, serr = io.StringIO(), io.StringIO()
    rc = hook.session_start(stdin=io.StringIO(payload), stdout=sout, stderr=serr)
    assert rc == 0
    assert not called
    assert "<working-state>" not in sout.getvalue()
    assert "<aelfrice-rebuild>" not in sout.getvalue()


def test_aelf_rebuild_emits_working_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`aelf rebuild` passes project_working_state(cwd, recent) to rebuild_v14
    and emits one <working-state> tag in stdout."""
    work = tmp_path / "work"
    _init_git_repo(work)
    db = tmp_path / "memory.db"
    store = MemoryStore(str(db))
    try:
        store.insert_belief(
            _mk("L000000000000001", "Keep rebuild working state.", locked=True)
        )
    finally:
        store.close()

    tdir = tmp_path / "transcripts"
    _write_turns_log(tdir, "sess-cli")
    _isolate_env(tmp_path, db, tdir, monkeypatch)
    monkeypatch.chdir(work)

    out = io.StringIO()
    rc = cli_module.main(argv=["rebuild"], out=out)
    assert rc == 0
    stdout = out.getvalue()
    assert stdout.count("<aelfrice-rebuild>") == 1
    assert stdout.count("<working-state>") == 1
    assert "<recent-user-prompts>" in stdout


def test_rebuild_v14_logs_working_state_built_false_when_omitted(
    tmp_path: Path,
) -> None:
    """rebuild_v14 records `working_state_built: False` in rebuild_log when
    `working_state` is None or empty."""
    db = tmp_path / "memory.db"
    log_path = tmp_path / "rebuild_logs" / "s1.jsonl"
    store = MemoryStore(str(db))
    try:
        store.insert_belief(_mk("L000000000000001", "lock rule", locked=True))
        rebuild_v14(
            [RecentTurn(role="user", text="lock rule", session_id="s1")],
            store,
            rebuild_log_path=log_path,
            rebuild_log_enabled=True,
            session_id_for_log="s1",
            working_state=None,
        )
    finally:
        store.close()
    record = json.loads(log_path.read_text(encoding="utf-8").splitlines()[-1])
    assert record["working_state_built"] is False


# --- #1547: path-specific belief_cost_fn matches emitted tokens ------------


def test_agent_context_belief_cost_matches_emitted_line() -> None:
    """`hook_agent_context.agent_context_belief_cost` charges the exact tokens
    emitted by `_build_block` across verbatim, oversized snapshot/transient, and
    reference-lock beliefs."""
    long_text = "Headline sentence. " + ("detail " * 2500)
    samples = [
        _mk("A000000000000001", "short fact belief", retention_class=RETENTION_FACT),
        _mk("A000000000000002", long_text, retention_class=RETENTION_SNAPSHOT),
        _mk("A000000000000003", long_text, retention_class=RETENTION_TRANSIENT),
        _mk(
            "A000000000000004",
            "Large reference rule. " + ("extra " * 100),
            locked=True,
            lock_tier=LOCK_TIER_REFERENCE,
        ),
    ]
    for b in samples:
        block = hook_agent_context._build_block([b])  # pyright: ignore[reportPrivateUsage]
        lines = block.splitlines()
        if b.lock_tier == LOCK_TIER_REFERENCE:
            emitted_lines = [ln for ln in lines if f"ref {b.id}:" in ln]
            assert len(emitted_lines) == 1
            # `_ups_belief_line_cost` charges 2-space indent + manifest text + '\n'.
            assert hook_agent_context.agent_context_belief_cost(b) == chars_to_tokens(
                len("  " + emitted_lines[0].lstrip()) + 1
            )
        else:
            emitted_lines = [ln for ln in lines if ln.lstrip().startswith("<belief ")]
            assert len(emitted_lines) == 1
            expected = chars_to_tokens(len(emitted_lines[0]) + 1)
            assert hook_agent_context.agent_context_belief_cost(b) == expected


def test_context_rebuilder_belief_cost_fn_charges_emitted_line_and_session_attr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`rebuild_v14(..., rendered_line_budget=True)` passes a `belief_cost_fn`
    to `retrieve()` that charges the exact rendered `<belief>` line `_format_block`
    emits, including `session_scoped="true"`."""
    from aelfrice import context_rebuilder

    long_snap = "Snapshot headline. " + ("detail " * 120)
    b_l1 = _mk("B000000000000001", long_snap, retention_class=RETENTION_SNAPSHOT)
    b_sess = _mk(
        "B000000000000002",
        "session note about widget",
        session_id="s-cost",
    )
    store = MemoryStore(str(tmp_path / "m.db"))
    try:
        store.insert_belief(b_l1)
        store.insert_belief(b_sess)

        captured_costs: list[tuple[str, int]] = []
        real_retrieve = context_rebuilder.retrieve

        def _spy_retrieve(s: MemoryStore, q: str, **kwargs: object) -> list[Belief]:
            cost_fn = kwargs.get("belief_cost_fn")
            assert callable(cost_fn), "rendered_line_budget=True must pass belief_cost_fn"
            captured_costs.append((b_l1.id, int(cost_fn(b_l1))))
            captured_costs.append((b_sess.id, int(cost_fn(b_sess))))
            return real_retrieve(s, q, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(context_rebuilder, "retrieve", _spy_retrieve)
        rebuild_v14(
            [RecentTurn(role="user", text="widget", session_id="s-cost")],
            store,
            rendered_line_budget=True,
            user_locks=(),
        )
    finally:
        store.close()

    cost_map = dict(captured_costs)
    block = _format_block([], [b_l1, b_sess], {b_sess.id}, token_budget=4000)
    belief_lines = [
        ln for ln in block.splitlines() if ln.lstrip().startswith("<belief ")
    ]
    assert len(belief_lines) == 2
    assert cost_map[b_l1.id] == chars_to_tokens(len(belief_lines[0]) + 1)
    assert cost_map[b_sess.id] == chars_to_tokens(len(belief_lines[1]) + 1)
    assert cost_map[b_l1.id] == _rendered_belief_tokens(b_l1, session_scoped=False)
    assert cost_map[b_sess.id] == _rendered_belief_tokens(b_sess, session_scoped=True)


def test_wonder_dispatch_analyze_gaps_charges_verbatim_summary_tokens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`wonder.dispatch.analyze_gaps` passes `_belief_summary_cost` as
    `belief_cost_fn` so oversized snapshot beliefs are charged at the full
    verbatim JSON summary emitted by `GapAnalysis.to_dict()`."""
    from aelfrice.wonder import dispatch

    long_snap = "Widget headline. " + ("detail " * 2500)
    snap = _mk("W000000000000001", long_snap, retention_class=RETENTION_SNAPSHOT)
    store = MemoryStore(str(tmp_path / "m.db"))
    try:
        store.insert_belief(snap)

        seen_cost_fn: list[object] = []
        real_retrieve = dispatch.retrieve

        def _spy_retrieve(s: MemoryStore, q: str, **kwargs: object) -> list[Belief]:
            seen_cost_fn.append(kwargs.get("belief_cost_fn"))
            return real_retrieve(s, q, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(dispatch, "retrieve", _spy_retrieve)
        ga = analyze_gaps(store, "widget detail", budget=24, depth=0)
    finally:
        store.close()

    assert seen_cost_fn and callable(seen_cost_fn[0])
    expected_tokens = chars_to_tokens(len(json.dumps(_belief_summary(snap))))
    assert _belief_summary_cost(snap) == expected_tokens
    # Must NOT charge the ~31-token compressed headline when emitting ~4,500 tokens.
    assert expected_tokens > 4000
    # Default retrieve token_budget is 1500, so the ~4,500-token snapshot belief
    # cannot silently pack under budget=1500.
    assert snap.id not in {b.id for b in ga.known_beliefs}
