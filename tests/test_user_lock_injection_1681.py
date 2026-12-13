"""User-scope locks in the L0 lock set (#1681, PR2 of 3).

A lock written with `aelf lock --user` joins the repository's locks in
every injection path. These tests pin that it is injected, that the user
store is opened read-only and never created, that a missing store changes
nothing, that an unreadable one warns once, that a near-duplicate of a
repository lock loses to the repository copy, that the order is fixed,
and that user locks spend the same budget as repository locks.

Every path is a temp path. The conftest pins `AELFRICE_DB` and
`AELFRICE_USER_DB` at a sandbox; each test repoints both.
"""

from __future__ import annotations

import io
import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest

from aelfrice import user_locks as ul
from aelfrice.context_rebuilder import RecentTurn, rebuild_v14
from aelfrice.hook import (
    _record_injection_events,  # pyright: ignore[reportPrivateUsage]
    _retrieve_baseline_with_block,  # pyright: ignore[reportPrivateUsage]
    session_start,
    user_prompt_submit,
)
from aelfrice.hook_search import record_retrieval
from aelfrice.hrr_index import HRRStructIndexCache
from aelfrice.models import (
    BELIEF_FACTUAL,
    EDGE_CONTRADICTS,
    LOCK_NONE,
    LOCK_USER,
    Belief,
    Edge,
)
from aelfrice.retrieval import retrieve, retrieve_v2
from aelfrice.store import MemoryStore

REPO_RULE = "This repository builds with make, not cmake."
USER_RULE = "Route all questions and decisions through the question tool."
# Near-duplicate of REPO_RULE: same tokens, one character apart.
USER_NEAR_DUP = "This repository builds with make, not cmake!"


def _lock(
    bid: str,
    content: str,
    *,
    locked_at: str = "2026-10-01T00:00:00+00:00",
    expires: str | None = None,
) -> Belief:
    return Belief(
        id=bid,
        content=content,
        content_hash=f"h_{bid}",
        alpha=9.0,
        beta=0.5,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_USER,
        locked_at=locked_at,
        created_at="2026-10-01T00:00:00+00:00",
        last_retrieved_at=None,
        lock_expires_at=expires,
    )


def _plain(bid: str, content: str) -> Belief:
    return Belief(
        id=bid,
        content=content,
        content_hash=f"h_{bid}",
        alpha=1.0,
        beta=1.0,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_NONE,
        locked_at=None,
        created_at="2026-10-01T00:00:00+00:00",
        last_retrieved_at=None,
    )


def _seed(path: Path, beliefs: list[Belief]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    s = MemoryStore(str(path))
    try:
        for b in beliefs:
            s.insert_belief(b)
    finally:
        s.close()


@pytest.fixture()
def stores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """(repo_db, user_db), both temp paths, neither created yet."""
    repo = tmp_path / "repo" / "memory.db"
    user = tmp_path / "home" / ".aelfrice" / "user" / "memory.db"
    repo.parent.mkdir(parents=True)
    monkeypatch.setenv("AELFRICE_DB", str(repo))
    monkeypatch.setenv("AELFRICE_USER_DB", str(user))
    monkeypatch.delenv("AELFRICE_HOOK_AUDIT", raising=False)
    return repo, user


@pytest.fixture(autouse=True)
def _reset_warned() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    ul._WARNED.clear()  # pyright: ignore[reportPrivateUsage]
    ul._CACHE.clear()  # pyright: ignore[reportPrivateUsage]
    yield
    ul._WARNED.clear()  # pyright: ignore[reportPrivateUsage]
    ul._CACHE.clear()  # pyright: ignore[reportPrivateUsage]


def _retrieve_ids(repo: Path, query: str = "", **kw: object) -> list[str]:
    s = MemoryStore(str(repo))
    try:
        return [b.id for b in retrieve(s, query, **kw)]  # type: ignore[arg-type]
    finally:
        s.close()


def _lock_level_on_disk(path: Path, bid: str) -> str:
    conn = sqlite3.connect(str(path))
    try:
        row = conn.execute(
            "SELECT lock_level FROM beliefs WHERE id = ?", (bid,)
        ).fetchone()
    finally:
        conn.close()
    return str(row[0])


# --- injection --------------------------------------------------------------


@pytest.mark.timeout(60)
def test_retrieve_injects_a_user_lock_after_the_repo_locks(
    stores: tuple[Path, Path],
) -> None:
    repo, user = stores
    _seed(repo, [_lock("r1", REPO_RULE)])
    _seed(user, [_lock("u1", USER_RULE)])
    assert _retrieve_ids(repo) == ["r1", "u1"]


@pytest.mark.timeout(60)
def test_session_start_baseline_carries_the_user_lock(
    stores: tuple[Path, Path],
) -> None:
    repo, user = stores
    _seed(repo, [_lock("r1", REPO_RULE)])
    _seed(user, [_lock("u1", USER_RULE)])
    out, err = io.StringIO(), io.StringIO()
    assert session_start(
        stdin=io.StringIO(json.dumps({"session_id": "ss1681"})),
        stdout=out, stderr=err,
    ) == 0
    text = out.getvalue()
    assert f'<belief id="u1" lock="user" scope="user">{USER_RULE}</belief>' in text
    assert text.index('id="r1"') < text.index('id="u1"')


@pytest.mark.timeout(60)
def test_prompt_hook_injects_the_user_lock_and_writes_no_traceback(
    stores: tuple[Path, Path], tmp_path: Path,
) -> None:
    repo, user = stores
    _seed(repo, [_lock("r1", REPO_RULE), _plain("p1", "questions go to a tool")])
    _seed(user, [_lock("u1", USER_RULE)])
    out, err = io.StringIO(), io.StringIO()
    payload = json.dumps({
        "prompt": "which tool do questions go through",
        "session_id": "ups1681", "cwd": str(tmp_path),
    })
    assert user_prompt_submit(
        stdin=io.StringIO(payload), stdout=out, stderr=err,
    ) == 0
    text = out.getvalue()
    # The first prompt's `<locked>` section is built apart from retrieval,
    # so check the user lock is inside it, not only among the hits.
    locked_section = text[text.index("<locked>"):text.index("</locked>")]
    assert f'<belief id="u1" lock="user" scope="user">{USER_RULE}</belief>' in locked_section
    assert locked_section.index('id="r1"') < locked_section.index('id="u1"')
    # The exposure and injection-event writes skip the user lock; before
    # they did, each one printed a traceback for an id this store lacks.
    assert "Traceback" not in err.getvalue()


@pytest.mark.timeout(60)
def test_search_tool_hook_tags_the_user_lock_l0(
    stores: tuple[Path, Path],
) -> None:
    from aelfrice import hook_search_tool as hst

    repo, user = stores
    _seed(repo, [_plain("p1", "the question tool routes decisions")])
    _seed(user, [_lock("u1", USER_RULE)])
    out = io.StringIO()
    payload = {
        "hook_event_name": "PreToolUse", "tool_name": "Grep",
        "tool_input": {"pattern": "question tool"}, "cwd": "/tmp",
        "session_id": "st1681",
    }
    assert hst.main(
        stdin=io.StringIO(json.dumps(payload)), stdout=out,
        stderr=io.StringIO(),
    ) == 0
    assert "[L0] u1" in out.getvalue()


@pytest.mark.timeout(60)
def test_rebuild_puts_the_user_lock_in_l0(stores: tuple[Path, Path]) -> None:
    """L0 is never trimmed; a budget too small for the lock proves the tier."""
    repo, user = stores
    big_rule = "Always explain the widget plan before writing code. " * 10
    _seed(repo, [_lock("r1", REPO_RULE)])
    _seed(user, [_lock("u1", big_rule)])
    s = MemoryStore(str(repo))
    try:
        block = rebuild_v14(
            [RecentTurn(role="user", text="widget plan code")], s,
            token_budget=20,
        )
    finally:
        s.close()
    # The rebuild block shortens long content, so match its start.
    assert "Always explain the widget plan" in block
    assert block.index(REPO_RULE) < block.index("Always explain the widget")


@pytest.mark.timeout(60)
def test_structural_lane_pins_the_user_lock_too(
    stores: tuple[Path, Path],
) -> None:
    repo, _ = stores
    _seed(repo, [_plain("b1", "one"), _plain("b2", "two")])
    s = MemoryStore(str(repo))
    try:
        s.insert_edge(Edge(src="b1", dst="b2", type=EDGE_CONTRADICTS, weight=1.0))
        result = retrieve_v2(
            s, "CONTRADICTS:b2",
            use_hrr_structural=True,
            hrr_struct_index_cache=HRRStructIndexCache(store=s, dim=512, seed=42),
            user_locks=[_lock("u1", USER_RULE)],
        )
    finally:
        s.close()
    assert result.locked_ids == ["u1"]
    assert result.beliefs[0].id == "u1"


# --- read-only, never create ------------------------------------------------


@pytest.mark.timeout(60)
def test_missing_user_store_is_never_created(stores: tuple[Path, Path]) -> None:
    repo, user = stores
    _seed(repo, [_lock("r1", REPO_RULE)])
    assert _retrieve_ids(repo) == ["r1"]
    _retrieve_baseline_with_block()
    assert not user.exists()
    assert not user.parent.exists()


@pytest.mark.timeout(60)
def test_user_store_is_read_without_the_expiry_sweep_writing(
    stores: tuple[Path, Path],
) -> None:
    """A writable open would sweep the expired lock to 'none' on disk."""
    repo, user = stores
    _seed(repo, [_lock("r1", REPO_RULE)])
    _seed(user, [
        _lock("u1", USER_RULE),
        _lock("u2", "Expired rule about tabs.", expires="2026-01-01T00:00:00+00:00"),
    ])
    assert _lock_level_on_disk(user, "u2") == LOCK_USER
    assert _retrieve_ids(repo) == ["r1", "u1"]
    assert _lock_level_on_disk(user, "u2") == LOCK_USER


@pytest.mark.timeout(60)
def test_an_expired_user_lock_is_not_injected(stores: tuple[Path, Path]) -> None:
    _, user = stores
    _seed(user, [
        _lock("u1", USER_RULE, expires="2026-10-02T00:00:00+00:00"),
    ])
    assert [b.id for b in ul.read_user_locks(now="2026-10-01T23:59:59+00:00")] == ["u1"]
    assert ul.read_user_locks(now="2026-10-02T00:00:00+00:00") == []


# --- missing store: unchanged ------------------------------------------------


@pytest.mark.timeout(60)
def test_missing_user_store_leaves_the_baseline_block_unchanged(
    stores: tuple[Path, Path],
) -> None:
    repo, user = stores
    _seed(repo, [_lock("r1", REPO_RULE), _lock("r2", "Second repo rule here.")])
    hits, block = _retrieve_baseline_with_block()
    s = MemoryStore(str(repo))
    try:
        repo_only = retrieve(s, "", manifest_reference_locks=True, user_locks=())
    finally:
        s.close()
    assert [b.id for b in hits] == [b.id for b in repo_only]
    assert "r1" in block and "r2" in block
    assert not user.exists()


@pytest.mark.timeout(60)
def test_missing_user_store_prints_nothing(
    stores: tuple[Path, Path], capsys: pytest.CaptureFixture[str],
) -> None:
    assert ul.read_user_locks() == []
    assert capsys.readouterr().err == ""


# --- unreadable store --------------------------------------------------------


@pytest.mark.timeout(60)
def test_unreadable_user_store_warns_once_and_injects_repo_locks(
    stores: tuple[Path, Path], capsys: pytest.CaptureFixture[str],
) -> None:
    repo, user = stores
    _seed(repo, [_lock("r1", REPO_RULE)])
    user.parent.mkdir(parents=True)
    user.write_bytes(b"not a database " * 20)
    assert _retrieve_ids(repo) == ["r1"]
    assert _retrieve_ids(repo, "make")[0] == "r1"
    err = capsys.readouterr().err.splitlines()
    warnings = [line for line in err if "user lock store" in line]
    assert len(warnings) == 1
    assert str(user) in warnings[0]
    assert "injecting repository locks only" in warnings[0]


@pytest.mark.timeout(60)
def test_user_store_that_is_the_repo_store_is_not_read_twice(
    stores: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo, _ = stores
    _seed(repo, [_lock("r1", REPO_RULE)])
    monkeypatch.setenv("AELFRICE_USER_DB", str(repo))
    assert ul.read_user_locks(str(repo)) == []
    assert [b.id for b in ul.read_user_locks()] == ["r1"]


# --- dedupe ------------------------------------------------------------------


@pytest.mark.timeout(60)
def test_near_duplicate_user_lock_loses_to_the_repo_copy(
    stores: tuple[Path, Path],
) -> None:
    repo, user = stores
    _seed(repo, [_lock("r1", REPO_RULE)])
    _seed(user, [_lock("u1", USER_NEAR_DUP), _lock("u2", USER_RULE)])
    assert _retrieve_ids(repo) == ["r1", "u2"]


@pytest.mark.timeout(60)
def test_same_statement_in_both_scopes_is_injected_once(
    stores: tuple[Path, Path],
) -> None:
    repo, user = stores
    _seed(repo, [_lock("same", REPO_RULE)])
    _seed(user, [_lock("same", REPO_RULE)])
    s = MemoryStore(str(repo))
    try:
        hits = retrieve(s, "")
    finally:
        s.close()
    assert [b.id for b in hits] == ["same"]
    assert not ul.is_user_scope_lock(hits[0])


def test_merge_keeps_a_user_lock_that_is_only_similar() -> None:
    repo = [_lock("r1", REPO_RULE)]
    near = _lock("u1", USER_NEAR_DUP)
    far = _lock("u2", "This repository builds with bazel and never with cmake.")
    assert [b.id for b in ul.merge_lock_sets(repo, [near, far])] == ["r1", "u2"]


# --- order -------------------------------------------------------------------


@pytest.mark.timeout(60)
def test_order_is_repo_then_user_each_newest_first_then_id(
    stores: tuple[Path, Path],
) -> None:
    repo, user = stores
    # Ids sort the opposite way to `locked_at` in both stores, so an order
    # by id alone, or by insertion, fails this test.
    _seed(repo, [
        _lock("r_a", "Old repo rule about linting.", locked_at="2026-09-01T00:00:00+00:00"),
        _lock("r_b", "New repo rule about formatting.", locked_at="2026-10-01T00:00:00+00:00"),
    ])
    # Inserted out of order; two share a timestamp so the id breaks the tie.
    _seed(user, [
        _lock("u_m", "User rule mike on commits.", locked_at="2026-10-05T00:00:00+00:00"),
        _lock("u_a", "User rule alpha on reviews.", locked_at="2026-08-01T00:00:00+00:00"),
        _lock("u_z", "User rule zulu on branches.", locked_at="2026-10-07T00:00:00+00:00"),
        _lock("u_k", "User rule kilo on tags.", locked_at="2026-10-05T00:00:00+00:00"),
    ])
    expected = ["r_b", "r_a", "u_z", "u_k", "u_m", "u_a"]
    assert sorted(expected[2:]) != expected[2:]
    assert _retrieve_ids(repo) == expected
    assert _retrieve_ids(repo) == expected


# --- budget ------------------------------------------------------------------


def _fill_repo(repo: Path) -> None:
    beliefs: list[Belief] = [_lock("r1", REPO_RULE)]
    for i in range(40):
        beliefs.append(_plain(
            f"p{i:02d}",
            f"widget calibration note {i}: the widget calibration step "
            f"runs before the widget assembly step on line {i}.",
        ))
    _seed(repo, beliefs)


@pytest.mark.timeout(60)
def test_user_locks_spend_the_shared_budget(stores: tuple[Path, Path]) -> None:
    repo, user = stores
    _fill_repo(repo)
    budget = 600
    without = _retrieve_ids(repo, "widget calibration", token_budget=budget)
    _seed(user, [_lock("u1", "Always explain the widget plan first. " * 12)])
    with_user = _retrieve_ids(repo, "widget calibration", token_budget=budget)
    assert "u1" in with_user
    n_without = len([i for i in without if i.startswith("p")])
    n_with = len([i for i in with_user if i.startswith("p")])
    assert 0 < n_with < n_without


@pytest.mark.timeout(60)
def test_user_locks_share_the_relevance_floor(stores: tuple[Path, Path]) -> None:
    """A user lock larger than the budget still leaves the floor for hits."""
    repo, user = stores
    _fill_repo(repo)
    _seed(user, [_lock("u1", "Always explain the widget plan first. " * 200)])
    ids = _retrieve_ids(repo, "widget calibration", token_budget=600)
    assert ids[:2] == ["r1", "u1"]
    assert any(i.startswith("p") for i in ids)


# --- repository-store writes skip user locks ---------------------------------


@pytest.mark.timeout(60)
def test_exposure_rows_skip_user_locks(stores: tuple[Path, Path]) -> None:
    repo, _ = stores
    _seed(repo, [_lock("r1", REPO_RULE)])
    u = _lock("u1", USER_RULE)
    setattr(u, ul.USER_SCOPE_ATTR, ul.USER_SCOPE_VALUE)
    err = io.StringIO()
    s = MemoryStore(str(repo))
    try:
        r1 = s.get_belief("r1")
        assert r1 is not None
        assert record_retrieval(s, [r1, u], stderr=err) == 1
    finally:
        s.close()
    assert err.getvalue() == ""


@pytest.mark.timeout(60)
def test_injection_events_keep_the_repo_rows_beside_a_user_lock(
    stores: tuple[Path, Path],
) -> None:
    repo, _ = stores
    _seed(repo, [_lock("r1", REPO_RULE)])
    u = _lock("u1", USER_RULE)
    setattr(u, ul.USER_SCOPE_ATTR, ul.USER_SCOPE_VALUE)
    err = io.StringIO()
    s = MemoryStore(str(repo))
    try:
        r1 = s.get_belief("r1")
        assert r1 is not None
        _record_injection_events(
            session_id="ie1681", turn_id="t1", hits=[r1, u], source="ups",
            active_consumers=[], stderr=err, store=s,
        )
        rows = s._conn.execute(  # pyright: ignore[reportPrivateUsage]
            "SELECT belief_id FROM injection_events"
        ).fetchall()
    finally:
        s.close()
    assert [r[0] for r in rows] == ["r1"]


@pytest.mark.timeout(60)
def test_deferred_feedback_queue_skips_user_locks(
    stores: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from aelfrice.deferred_feedback import ENV_ENQUEUE

    repo, user = stores
    _seed(repo, [_lock("r1", REPO_RULE)])
    _seed(user, [_lock("u1", USER_RULE)])
    monkeypatch.setenv(ENV_ENQUEUE, "1")
    s = MemoryStore(str(repo))
    try:
        assert [b.id for b in retrieve(s, "")] == ["r1", "u1"]
        rows = s._conn.execute(  # pyright: ignore[reportPrivateUsage]
            "SELECT belief_id FROM deferred_feedback_queue"
        ).fetchall()
    finally:
        s.close()
    # The foreign key would fail the whole batch, losing r1's row too.
    assert [r[0] for r in rows] == ["r1"]
    assert "enqueue failed" not in capsys.readouterr().err


# --- corpus measurements read repository locks only --------------------------


@pytest.mark.timeout(120)
def test_benchmark_scores_ignore_the_user_store(stores: tuple[Path, Path]) -> None:
    from aelfrice.benchmark import run_benchmark, seed_corpus

    _, user = stores

    def _score() -> tuple[float, float, float]:
        s = MemoryStore(":memory:")
        try:
            seed_corpus(s)
            r = run_benchmark(s, aelfrice_version="test")
        finally:
            s.close()
        return (r.hit_at_1, r.hit_at_3, r.mrr)

    before = _score()
    _seed(user, [
        _lock(f"u{i}", f"User rule number {i} about store retrieval and locks.")
        for i in range(5)
    ])
    assert _score() == before


@pytest.mark.timeout(120)
def test_wonder_gap_analysis_ignores_the_user_store(
    stores: tuple[Path, Path],
) -> None:
    from aelfrice.wonder.dispatch import analyze_gaps

    repo, user = stores
    _seed(repo, [_plain("p1", "the question tool routes decisions")])
    _seed(user, [_lock("u1", USER_RULE)])
    s = MemoryStore(str(repo))
    try:
        gaps = analyze_gaps(s, "question tool decisions")
    finally:
        s.close()
    assert [b.id for b in gaps.known_beliefs] == ["p1"]


@pytest.mark.timeout(120)
def test_multihop_benchmark_scores_ignore_the_user_store(
    stores: tuple[Path, Path],
) -> None:
    from aelfrice.benchmark import run_multihop_benchmark, seed_multihop_corpus

    _, user = stores

    def _score() -> tuple[object, object, object]:
        s = MemoryStore(":memory:")
        try:
            seed_multihop_corpus(s)
            r = run_multihop_benchmark(s, aelfrice_version="test")
        finally:
            s.close()
        return (r.multihop_l1_only, r.multihop_l1_l25, r.multihop_full)

    before = _score()
    _seed(user, [
        _lock(f"u{i}", f"User rule number {i} about store retrieval and locks.")
        for i in range(5)
    ])
    assert _score() == before


@pytest.mark.timeout(120)
def test_eval_calibration_rankings_ignore_the_user_store(
    stores: tuple[Path, Path],
) -> None:
    from aelfrice import eval_harness

    _, user = stores
    load = eval_harness.load_calibration_fixtures  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    run = eval_harness.run_calibration_on_fixtures  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    fixtures = load(eval_harness.DEFAULT_CALIBRATION_CORPUS)[:5]  # pyright: ignore[reportUnknownVariableType]
    before = run(fixtures).rankings
    _seed(user, [_lock("u1", USER_RULE)])
    after = run(fixtures).rankings
    assert after == before
    assert all("u1" not in r for r in after)


# --- dedupe thresholds at the merge site --------------------------------------

_W = (
    "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo "
    "lima mike november oscar papa quebec romeo"
).split()
_LEV_BASE = "Always run the full test suite before you open a pull request"


def _scores(a: str, b: str) -> tuple[float, float]:
    from aelfrice.bm25 import tokenize
    from aelfrice.dedup import jaccard, levenshtein_ratio

    j = jaccard(frozenset(tokenize(a)), frozenset(tokenize(b)))
    return j, levenshtein_ratio(a, b)


def _merged_ids(repo_text: str, user_text: str) -> list[str]:
    return [
        b.id for b in ul.merge_lock_sets(
            [_lock("r1", repo_text)], [_lock("u1", user_text)],
        )
    ]


def test_jaccard_exactly_at_the_floor_is_a_duplicate() -> None:
    repo_text = " ".join(_W[:18])
    user_text = " ".join(_W[:16] + ["sierra", "tango"])
    j, lev = _scores(repo_text, user_text)
    assert abs(j - 0.8) < 1e-9 and lev >= 0.85
    assert _merged_ids(repo_text, user_text) == ["r1"]


def test_jaccard_just_below_the_floor_is_kept() -> None:
    repo_text = " ".join(_W[:17])
    user_text = " ".join(_W[:15] + ["sierra", "tango"])
    j, lev = _scores(repo_text, user_text)
    assert 0.78 < j < 0.8 and lev >= 0.85
    assert _merged_ids(repo_text, user_text) == ["r1", "u1"]


def test_levenshtein_just_above_the_floor_is_a_duplicate() -> None:
    user_text = "Always a run full test suite before you open the pull request"
    j, lev = _scores(_LEV_BASE, user_text)
    assert j == 1.0 and 0.85 <= lev < 0.86
    assert _merged_ids(_LEV_BASE, user_text) == ["r1"]


def test_levenshtein_just_below_the_floor_is_kept() -> None:
    user_text = "Always you the full test suite before run a open pull request"
    j, lev = _scores(_LEV_BASE, user_text)
    assert j == 1.0 and 0.83 < lev < 0.85
    assert _merged_ids(_LEV_BASE, user_text) == ["r1", "u1"]


# --- belief_touches skip -------------------------------------------------------


@pytest.mark.timeout(60)
def test_belief_touches_skip_a_user_lock_that_shares_a_repo_id(
    stores: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same text in both stores, unlocked in the repository: one id, two rows.

    The user lock is what is injected, so no touch may be credited to the
    repository's unlocked row, which the foreign key would accept.
    """
    monkeypatch.setenv("AELFRICE_HOT_PATH_TOUCHES", "1")
    repo, user = stores
    _seed(repo, [_plain("same", USER_RULE), _plain("p1", "the question tool")])
    _seed(user, [_lock("same", USER_RULE)])
    for i in range(3):
        payload = json.dumps({
            "prompt": f"which question tool do decisions use {i}",
            "session_id": "touch1681", "cwd": str(tmp_path),
        })
        assert user_prompt_submit(
            stdin=io.StringIO(payload), stdout=io.StringIO(),
            stderr=io.StringIO(),
        ) == 0
    s = MemoryStore(str(repo))
    try:
        touched = s._conn.execute(  # pyright: ignore[reportPrivateUsage]
            "SELECT belief_id FROM belief_touches"
        ).fetchall()
    finally:
        s.close()
    ids = [r[0] for r in touched]
    # The fire wrote touches (so the path ran), none for the user lock.
    assert ids, "no belief_touches rows at all: the touch path never ran"
    assert "same" not in ids


# --- scope="user" in the rendered elements -----------------------------------


@pytest.mark.timeout(60)
def test_baseline_marks_only_the_user_lock(stores: tuple[Path, Path]) -> None:
    repo, user = stores
    _seed(repo, [_lock("r1", REPO_RULE)])
    _seed(user, [_lock("u1", USER_RULE)])
    _, block = _retrieve_baseline_with_block()
    assert f'<belief id="r1" lock="user">{REPO_RULE}</belief>' in block
    assert f'<belief id="u1" lock="user" scope="user">{USER_RULE}</belief>' in block
    assert block.count('scope="user"') == 1


@pytest.mark.timeout(60)
def test_rebuild_marks_only_the_user_lock(stores: tuple[Path, Path]) -> None:
    repo, user = stores
    _seed(repo, [_lock("r1", REPO_RULE)])
    _seed(user, [_lock("u1", USER_RULE)])
    s = MemoryStore(str(repo))
    try:
        block = rebuild_v14([RecentTurn(role="user", text="anything")], s)
    finally:
        s.close()
    lines = [
        ln.strip() for ln in block.splitlines()
        if ln.strip().startswith("<belief ")
    ]
    assert any('id="u1" locked="true" scope="user"' in ln for ln in lines)
    assert any(
        'id="r1" locked="true"' in ln and "scope=" not in ln for ln in lines
    )


def test_agent_context_block_marks_the_user_lock() -> None:
    from aelfrice.hook_agent_context import (
        _build_block,  # pyright: ignore[reportPrivateUsage]
    )

    u = _lock("u1", USER_RULE)
    setattr(u, ul.USER_SCOPE_ATTR, ul.USER_SCOPE_VALUE)
    block = _build_block([_lock("r1", REPO_RULE), u])
    assert '<belief id="u1" lock="user" scope="user">' in block
    assert '<belief id="r1" lock="user">' in block


def test_retrieval_charges_the_scope_attribute_it_renders() -> None:
    """The packer's cost of a user lock is the line the hook renders."""
    from aelfrice.hook import (
        _belief_element_line,  # pyright: ignore[reportPrivateUsage]
    )
    from aelfrice.render_cost import USER_SCOPE_ATTR_CHARS, chars_to_tokens
    from aelfrice.retrieval import (
        _belief_tokens,  # pyright: ignore[reportPrivateUsage]
    )

    # 16-character id, the width the wrapper constant assumes; content
    # length chosen so the 13 attribute characters cross a token boundary.
    content = "x" * 11
    repo_lock = _lock("0123456789abcdef", content)
    user_lock = _lock("0123456789abcdef", content)
    setattr(user_lock, ul.USER_SCOPE_ATTR, ul.USER_SCOPE_VALUE)
    for b in (repo_lock, user_lock):
        line = _belief_element_line(b)
        assert _belief_tokens(b) == chars_to_tokens(len(line) + 1)
    assert len(_belief_element_line(user_lock)) - len(
        _belief_element_line(repo_lock)
    ) == USER_SCOPE_ATTR_CHARS
    assert _belief_tokens(user_lock) > _belief_tokens(repo_lock)


# --- CLI: show, search, feedback ------------------------------------------------


def _cli(
    argv: list[str], capsys: pytest.CaptureFixture[str],
) -> tuple[int, str, str]:
    from aelfrice import cli

    out = io.StringIO()
    rc = cli.main(argv, out=out)
    return rc, out.getvalue(), capsys.readouterr().err


@pytest.mark.timeout(60)
def test_show_finds_a_user_lock_and_names_the_store(
    stores: tuple[Path, Path], capsys: pytest.CaptureFixture[str],
) -> None:
    repo, user = stores
    _seed(repo, [_lock("r1", REPO_RULE)])
    _seed(user, [_lock("u1", USER_RULE)])
    rc, out, _ = _cli(["show", "u1"], capsys)
    assert rc == 0
    assert out.splitlines()[:2] == ["belief: u1", f"store: user ({user})"]
    assert out.rstrip().endswith(USER_RULE)
    rc, out, _ = _cli(["show", "r1"], capsys)
    assert rc == 0
    assert "store:" not in out


@pytest.mark.timeout(60)
def test_show_reads_the_user_store_without_writing_it(
    stores: tuple[Path, Path], capsys: pytest.CaptureFixture[str],
) -> None:
    """A writable open would sweep the expired lock to 'none' on disk."""
    repo, user = stores
    _seed(repo, [_lock("r1", REPO_RULE)])
    _seed(user, [
        _lock("u2", "Expired rule about tabs.", expires="2026-01-01T00:00:00+00:00"),
    ])
    rc, out, _ = _cli(["show", "u2"], capsys)
    assert rc == 0
    assert "store: user" in out
    assert _lock_level_on_disk(user, "u2") == LOCK_USER


@pytest.mark.timeout(60)
def test_show_never_creates_the_user_store(
    stores: tuple[Path, Path], capsys: pytest.CaptureFixture[str],
) -> None:
    repo, user = stores
    _seed(repo, [_lock("r1", REPO_RULE)])
    rc, _, err = _cli(["show", "nope"], capsys)
    assert rc == 1
    assert "no belief with id" in err
    assert not user.exists()


@pytest.mark.timeout(60)
def test_search_tags_the_user_lock(
    stores: tuple[Path, Path], capsys: pytest.CaptureFixture[str],
) -> None:
    repo, user = stores
    _seed(repo, [_lock("r1", REPO_RULE)])
    _seed(user, [_lock("u1", USER_RULE)])
    rc, out, _ = _cli(["search", "question tool"], capsys)
    assert rc == 0
    assert f"[locked] r1: {REPO_RULE}" in out
    assert f"[locked] u1 [user]: {USER_RULE}" in out
    rc, out, _ = _cli(["search", "question tool", "--json"], capsys)
    assert rc == 0
    rows = {r["id"]: r for r in json.loads(out)}
    assert rows["u1"]["scope"] == "user"
    assert "scope" not in rows["r1"]


@pytest.mark.timeout(60)
def test_feedback_on_a_user_lock_refuses_and_writes_nothing(
    stores: tuple[Path, Path], capsys: pytest.CaptureFixture[str],
) -> None:
    repo, user = stores
    _seed(repo, [_lock("r1", REPO_RULE)])
    _seed(user, [_lock("u1", USER_RULE)])
    before = user.read_bytes()
    rc, _, err = _cli(["feedback", "u1", "used"], capsys)
    assert rc == 1
    assert "feedback doesn't apply to user-scope locks" in err
    assert user.read_bytes() == before
    rc, _, err = _cli(["feedback", "nope", "used"], capsys)
    assert rc == 1
    assert "belief not found" in err


# --- the user store is opened once per unchanged file ---------------------------


def _count_user_opens(
    monkeypatch: pytest.MonkeyPatch, user: Path,
) -> list[str]:
    opens: list[str] = []

    class _Counting(MemoryStore):
        def __init__(self, path: str, **kw: object) -> None:
            if path == str(user):
                opens.append(path)
            super().__init__(path, **kw)  # type: ignore[arg-type]

    # By dotted path: `read_user_locks` imports the name from
    # `aelfrice.store` when it runs, and the module-level `MemoryStore`
    # above stays the real class for seeding.
    monkeypatch.setattr("aelfrice.store.MemoryStore", _Counting)
    return opens


@pytest.mark.timeout(60)
def test_user_store_is_opened_once_until_it_changes(
    stores: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, user = stores
    _seed(user, [_lock("u1", USER_RULE)])
    opens = _count_user_opens(monkeypatch, user)
    assert [b.id for b in ul.read_user_locks()] == ["u1"]
    assert [b.id for b in ul.read_user_locks()] == ["u1"]
    assert len(opens) == 1
    _seed(user, [_lock("u2", "A second user rule about tabs.")])
    opens.clear()
    assert sorted(b.id for b in ul.read_user_locks()) == ["u1", "u2"]
    assert len(opens) == 1


@pytest.mark.timeout(60)
def test_first_prompt_opens_the_user_store_once(
    stores: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    repo, user = stores
    _seed(repo, [_lock("r1", REPO_RULE)])
    _seed(user, [_lock("u1", USER_RULE)])
    opens = _count_user_opens(monkeypatch, user)
    out = io.StringIO()
    payload = json.dumps({
        "prompt": "which tool do questions go through",
        "session_id": "once1681", "cwd": str(tmp_path),
    })
    assert user_prompt_submit(
        stdin=io.StringIO(payload), stdout=out, stderr=io.StringIO(),
    ) == 0
    text = out.getvalue()
    assert "<locked>" in text and 'id="u1"' in text
    assert len(opens) == 1


# --- ids shared across the two stores --------------------------------------------


def _alpha(path: Path, bid: str) -> float:
    conn = sqlite3.connect(str(path))
    try:
        row = conn.execute(
            "SELECT alpha FROM beliefs WHERE id = ?", (bid,)
        ).fetchone()
    finally:
        conn.close()
    return float(row[0])


@pytest.mark.timeout(60)
def test_show_prints_both_records_for_an_id_in_both_stores(
    stores: tuple[Path, Path], capsys: pytest.CaptureFixture[str],
) -> None:
    """Same text, same id: unlocked in the repository, locked in the user store."""
    repo, user = stores
    _seed(repo, [_plain("same", USER_RULE)])
    _seed(user, [_lock("same", USER_RULE)])
    rc, out, _ = _cli(["show", "same"], capsys)
    assert rc == 0
    store_lines = [ln for ln in out.splitlines() if ln.startswith("store: ")]
    assert store_lines == [f"store: repo ({repo})", f"store: user ({user})"]
    assert out.count("belief: same") == 2
    assert out.index("lock: none") < out.index("lock: user")


@pytest.mark.timeout(60)
def test_feedback_refuses_an_id_that_both_stores_hold(
    stores: tuple[Path, Path], capsys: pytest.CaptureFixture[str],
) -> None:
    repo, user = stores
    _seed(repo, [_plain("same", USER_RULE)])
    _seed(user, [_lock("same", USER_RULE)])
    before_user = user.read_bytes()
    rc, _, err = _cli(["feedback", "same", "used"], capsys)
    assert rc == 1
    assert "is a user-scope lock" in err
    assert "repository also has a belief with this id" in err
    assert _alpha(repo, "same") == 1.0
    assert user.read_bytes() == before_user


@pytest.mark.timeout(60)
def test_a_prefix_matching_in_both_stores_is_ambiguous(
    stores: tuple[Path, Path], capsys: pytest.CaptureFixture[str],
) -> None:
    repo, user = stores
    _seed(repo, [_plain("u1zzz", "a repository belief about widgets")])
    _seed(user, [_lock("u1abc", USER_RULE)])
    rc, out, err = _cli(["show", "u1"], capsys)
    assert rc == 1
    assert out == ""
    assert "ambiguous" in err
    assert "u1zzz (repo)" in err and "u1abc (user)" in err
    # feedback takes exact ids only, as before this change: a partial id
    # is "belief not found", whichever stores it would match in.
    rc, _, err = _cli(["feedback", "u1", "used"], capsys)
    assert rc == 1
    assert "feedback error: belief not found: u1" in err
    assert _alpha(repo, "u1zzz") == 1.0


@pytest.mark.timeout(60)
def test_a_prefix_unique_across_both_stores_resolves(
    stores: tuple[Path, Path], capsys: pytest.CaptureFixture[str],
) -> None:
    repo, user = stores
    _seed(repo, [_plain("r9zzz", "a repository belief about widgets")])
    _seed(user, [_lock("u9abc", USER_RULE)])
    rc, out, _ = _cli(["show", "u9"], capsys)
    assert rc == 0
    assert out.splitlines()[:2] == ["belief: u9abc", f"store: user ({user})"]



@pytest.mark.timeout(60)
def test_feedback_on_a_partial_id_behaves_as_before(
    stores: tuple[Path, Path], capsys: pytest.CaptureFixture[str],
) -> None:
    """Exact ids only: a unique partial id is still "belief not found"."""
    repo, user = stores
    _seed(repo, [_plain("r9zzz", "a repository belief about widgets")])
    _seed(user, [_lock("u9abc", USER_RULE)])
    before_user = user.read_bytes()
    for prefix in ("r9", "u9"):
        rc, out, err = _cli(["feedback", prefix, "used"], capsys)
        assert rc == 1
        assert out == ""
        assert err.strip() == f"feedback error: belief not found: {prefix}"
    assert _alpha(repo, "r9zzz") == 1.0
    assert user.read_bytes() == before_user
    rc, out, _ = _cli(["feedback", "r9zzz", "used"], capsys)
    assert rc == 0
    assert "applied used to r9zzz" in out
    assert _alpha(repo, "r9zzz") == 2.0


@pytest.mark.timeout(60)
def test_read_cache_keeps_a_bounded_number_of_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "unset"
    for i in range(ul._CACHE_MAX + 2):  # pyright: ignore[reportPrivateUsage]
        path = tmp_path / f"user{i}" / "memory.db"
        _seed(path, [_lock(f"u{i}", f"User rule number {i} on caching.")])
        monkeypatch.setenv("AELFRICE_USER_DB", str(path))
        assert [b.id for b in ul.read_user_locks()] == [f"u{i}"]
    cache = ul._CACHE  # pyright: ignore[reportPrivateUsage]
    assert len(cache) == ul._CACHE_MAX  # pyright: ignore[reportPrivateUsage]
    assert str(path) in cache


@pytest.mark.timeout(60)
def test_an_exact_id_in_one_store_wins_over_a_prefix_in_the_other(
    stores: tuple[Path, Path], capsys: pytest.CaptureFixture[str],
) -> None:
    repo, user = stores
    _seed(repo, [_plain("u1", "a repository belief whose id is short")])
    _seed(user, [_lock("u1abc", USER_RULE)])
    rc, out, _ = _cli(["show", "u1"], capsys)
    assert rc == 0
    assert out.splitlines()[0] == "belief: u1"
    assert "u1abc" not in out
    assert "store:" not in out


# --- sentiment feedback skips user locks ---------------------------------------


@pytest.mark.timeout(60)
def test_sentiment_skips_a_user_lock_that_shares_a_repo_id(
    stores: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two prompts: the first injects the user lock, the second praises it.

    The repository holds the same text unlocked, so the same id. Only the
    user lock was shown, so the repository row's posterior must not move;
    the plain repository hit shown beside it proves the lane ran.
    """
    from aelfrice.hook import (
        AUDIT_HOOK_USER_PROMPT_SUBMIT,
        _audit_path_for_db,  # pyright: ignore[reportPrivateUsage]
        read_hook_audit,
    )
    from aelfrice.sentiment_feedback import ENV_SENTIMENT

    monkeypatch.setenv(ENV_SENTIMENT, "1")
    repo, user = stores
    _seed(repo, [
        _plain("same", USER_RULE),
        _plain("p1", "decisions go through the question tool"),
    ])
    _seed(user, [_lock("same", USER_RULE)])
    for prompt in ("which question tool do decisions use", "perfect, thanks"):
        payload = json.dumps({
            "prompt": prompt, "session_id": "senti1681", "cwd": str(tmp_path),
        })
        assert user_prompt_submit(
            stdin=io.StringIO(payload), stdout=io.StringIO(),
            stderr=io.StringIO(),
        ) == 0
    rows = [
        r for r in read_hook_audit(_audit_path_for_db(repo))
        if r.get("hook") == AUDIT_HOOK_USER_PROMPT_SUBMIT
    ]
    first = cast("list[dict[str, object]]", rows[0]["beliefs"])
    by_id = {str(b["id"]): b for b in first}
    assert by_id["same"].get("scope") == "user"
    assert all("scope" not in b for bid, b in by_id.items() if bid != "same")
    assert _alpha(repo, "p1") > 1.0, "the sentiment lane never ran"
    assert _alpha(repo, "same") == 1.0


# --- a locked user store doesn't stall the hooks ---------------------------------


def _record_user_connect_timeouts(
    monkeypatch: pytest.MonkeyPatch, user: Path,
) -> list[object]:
    """The `timeout` each SQLite connect to the user store was opened with.

    A counting check rather than a wall-clock one: what bounds the wait on
    a locked store is the timeout the connection is opened with, and
    reading it back does not depend on machine load.
    """
    seen: list[object] = []
    real_connect = sqlite3.connect

    def _connect(database: object, *args: object, **kwargs: object) -> object:
        if str(user) in str(database):
            seen.append(kwargs.get("timeout"))
        return real_connect(database, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(sqlite3, "connect", _connect)
    return seen


def _hold_exclusive(user: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(user), isolation_level=None)
    conn.execute("PRAGMA journal_mode=DELETE")
    conn.execute("BEGIN EXCLUSIVE")
    return conn


@pytest.mark.timeout(60)
def test_a_locked_user_store_fails_fast_and_once(
    stores: tuple[Path, Path], tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    repo, user = stores
    _seed(repo, [_lock("r1", REPO_RULE)])
    _seed(user, [_lock("u1", USER_RULE)])
    holder = _hold_exclusive(user)
    try:
        timeouts = _record_user_connect_timeouts(monkeypatch, user)
        err = io.StringIO()
        out = io.StringIO()
        payload = json.dumps({
            "prompt": "which tool do questions go through",
            "session_id": "busy1681", "cwd": str(tmp_path),
        })
        assert user_prompt_submit(
            stdin=io.StringIO(payload), stdout=out, stderr=err,
        ) == 0
        ids = _retrieve_ids(repo)
    finally:
        holder.rollback()
        holder.close()
    # One attempt for the whole process, opened with the short timeout.
    # Before: three attempts, each waiting the 5 s default.
    assert timeouts == [ul.USER_STORE_BUSY_TIMEOUT_MS / 1000.0]
    assert ids == ["r1"]
    assert 'id="r1"' in out.getvalue() and 'id="u1"' not in out.getvalue()
    warnings = [ln for ln in err.getvalue().splitlines() if "user lock store" in ln]
    assert len(warnings) == 1
    assert "user lock store" not in capsys.readouterr().err


# --- figures and the rebuild read repository locks only ---------------------------


@pytest.mark.timeout(60)
def test_rebuild_takes_user_locks_like_retrieve(stores: tuple[Path, Path]) -> None:
    repo, user = stores
    _seed(repo, [_lock("r1", REPO_RULE)])
    _seed(user, [_lock("u1", USER_RULE)])
    s = MemoryStore(str(repo))
    try:
        turns = [RecentTurn(role="user", text="anything")]
        default = rebuild_v14(turns, s, rebuild_log_enabled=False)
        repo_only = rebuild_v14(
            turns, s, rebuild_log_enabled=False, user_locks=(),
        )
    finally:
        s.close()
    assert USER_RULE in default
    assert USER_RULE not in repo_only
    assert REPO_RULE in repo_only


def test_hermetic_home_hides_the_user_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    import importlib.util
    import os
    import sys

    producer = Path(__file__).resolve().parents[1] / "scripts" / "measure_block_ceiling.py"
    spec = importlib.util.spec_from_file_location("measure_block_ceiling", producer)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["measure_block_ceiling"] = mod
    spec.loader.exec_module(mod)
    real = tmp_path / "user" / "memory.db"
    _seed(real, [_lock("u1", USER_RULE)])
    monkeypatch.setenv("AELFRICE_USER_DB", str(real))
    with mod._hermetic_home() as home:  # pyright: ignore[reportPrivateUsage]
        pinned = Path(os.environ["AELFRICE_USER_DB"])
        assert pinned.is_relative_to(home)
        assert not pinned.exists()
        assert ul.read_user_locks() == []
    assert os.environ["AELFRICE_USER_DB"] == str(real)


@pytest.mark.timeout(180)
def test_a_user_store_in_the_env_does_not_move_a_published_figure(
    tmp_path: Path,
) -> None:
    import os
    import re
    import subprocess
    import sys

    producer = Path(__file__).resolve().parents[1] / "scripts" / "measure_block_ceiling.py"
    user = tmp_path / "user" / "memory.db"
    _seed(user, [_lock("u1", USER_RULE * 20)])
    env = {**os.environ, "AELFRICE_USER_DB": str(user)}
    out = subprocess.run(
        [sys.executable, str(producer), "--emit-figures"],
        capture_output=True, text=True, env=env, cwd=tmp_path, timeout=170,
    )
    assert out.returncode == 0, out.stderr[-500:]
    figures = json.loads(out.stdout.strip().splitlines()[-1])
    text = producer.read_text()
    for key in (
        "ref_lock_30026_session_start_frozen",
        "ref_lock_30026_session_start_reference",
    ):
        m = re.search(rf"measure_block_ceiling\.py#{re.escape(key)} = (\d+)", text)
        assert m, key
        assert figures[key] == int(m.group(1)), key


# --- cache signature covers the -wal; dedupe checks every repo lock ---------------


@pytest.mark.timeout(60)
def test_a_lock_still_in_the_wal_is_seen_on_the_next_read(
    stores: tuple[Path, Path],
) -> None:
    _, user = stores
    _seed(user, [_lock("u1", USER_RULE)])
    writer = MemoryStore(str(user))
    try:
        assert [b.id for b in ul.read_user_locks()] == ["u1"]
        before = user.stat()
        writer.insert_belief(_lock("u2", "A second user rule about tabs."))
        # The commit is in the -wal only: the database file is untouched.
        after = user.stat()
        assert (after.st_size, after.st_mtime_ns) == (
            before.st_size, before.st_mtime_ns,
        )
        assert sorted(b.id for b in ul.read_user_locks()) == ["u1", "u2"]
    finally:
        writer.close()


def test_dedupe_checks_every_repo_lock_not_just_the_first() -> None:
    repo = [
        _lock("r1", "Indent with four spaces in Python files."),
        _lock("r2", "Never commit generated build output."),
        _lock("r3", REPO_RULE),
    ]
    merged = ul.merge_lock_sets(repo, [_lock("u1", USER_NEAR_DUP)])
    assert [b.id for b in merged] == ["r1", "r2", "r3"]


# --- confirm and the refusal wording ----------------------------------------------


@pytest.mark.timeout(60)
def test_confirm_refuses_a_user_lock_id_even_when_the_repo_shares_it(
    stores: tuple[Path, Path], capsys: pytest.CaptureFixture[str],
) -> None:
    repo, user = stores
    _seed(repo, [_plain("same", USER_RULE)])
    _seed(user, [_lock("same", USER_RULE), _lock("u1", "Another user rule.")])
    before_user = user.read_bytes()
    rc, _, err = _cli(["confirm", "same"], capsys)
    assert rc == 1
    assert "confirm error: same is a user-scope lock" in err
    assert "repository also has a belief with this id" in err
    assert _alpha(repo, "same") == 1.0
    rc, _, err = _cli(["confirm", "u1"], capsys)
    assert rc == 1
    assert "repository also has" not in err
    assert user.read_bytes() == before_user


@pytest.mark.timeout(60)
def test_refusal_names_unlock_only_for_a_lock(
    stores: tuple[Path, Path], capsys: pytest.CaptureFixture[str],
) -> None:
    repo, user = stores
    _seed(repo, [_lock("r1", REPO_RULE)])
    _seed(user, [_lock("u1", USER_RULE), _plain("u0", "an unlocked user-store row")])
    rc, _, err = _cli(["feedback", "u0", "used"], capsys)
    assert rc == 1
    assert "u0 is a belief in the user-scope store" in err
    assert "unlock --user" not in err
    rc, _, err = _cli(["feedback", "u1", "used"], capsys)
    assert rc == 1
    assert "aelf unlock --user u1" in err


@pytest.mark.timeout(60)
@pytest.mark.parametrize("lane", ["session_start", "search_tool", "agent_context"])
def test_each_hook_warns_about_a_locked_user_store_on_its_own_stderr(
    lane: str, stores: tuple[Path, Path], tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from aelfrice import hook_agent_context, hook_search_tool

    repo, user = stores
    _seed(repo, [_lock("r1", REPO_RULE), _plain("p1", "the question tool")])
    _seed(user, [_lock("u1", USER_RULE)])
    err = io.StringIO()
    holder = _hold_exclusive(user)
    try:
        timeouts = _record_user_connect_timeouts(monkeypatch, user)
        if lane == "session_start":
            session_start(
                stdin=io.StringIO(json.dumps({"session_id": "ss-busy"})),
                stdout=io.StringIO(), stderr=err,
            )
        elif lane == "search_tool":
            hook_search_tool.main(
                stdin=io.StringIO(json.dumps({
                    "hook_event_name": "PreToolUse", "tool_name": "Grep",
                    "tool_input": {"pattern": "question tool"},
                    "cwd": str(tmp_path), "session_id": "st-busy",
                })),
                stdout=io.StringIO(), stderr=err,
            )
        else:
            hook_agent_context.main(
                stdin=io.StringIO(json.dumps({
                    "hook_event_name": "PreToolUse",
                    "tool_name": next(iter(hook_agent_context.AGENT_TOOL_NAMES)),
                    "tool_input": {"prompt": "use the question tool"},
                    "cwd": str(tmp_path), "session_id": "ac-busy",
                })),
                stdout=io.StringIO(), stderr=err,
            )
    finally:
        holder.rollback()
        holder.close()
    assert timeouts == [ul.USER_STORE_BUSY_TIMEOUT_MS / 1000.0]
    warnings = [ln for ln in err.getvalue().splitlines() if "user lock store" in ln]
    assert len(warnings) == 1, err.getvalue()
    assert "user lock store" not in capsys.readouterr().err


@pytest.mark.timeout(60)
def test_a_failed_read_is_cached_for_the_same_file(
    stores: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A locked store is tried once per process, not once per read."""
    _, user = stores
    _seed(user, [_lock("u1", USER_RULE)])
    holder = _hold_exclusive(user)
    try:
        opens = _count_user_opens(monkeypatch, user)
        err = io.StringIO()
        assert ul.read_user_locks(stderr=err) == []
        assert ul.read_user_locks(stderr=err) == []
        assert ul.read_user_locks(stderr=err) == []
    finally:
        holder.rollback()
        holder.close()
    assert len(opens) == 1
    assert err.getvalue().count("user lock store") == 1
