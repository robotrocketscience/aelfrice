"""Round 2 acceptance tests for onboard typing: the review's test gaps.

Written from the ratified onboard typing rulings and the round 1 review
fix list, not from the feature code. Each behaviour test drives the
shipped `aelf` entry point as a subprocess on temp stores, with the same
harness as `test_onboard_typing_acceptance.py` (imported, not edited).

Covered:

- `aelf migrate` keeps onboarding's mark on the edges it copies, and the
  migrated store's `aelf confirm` and `aelf resolve` skip those edges.
- `aelf resolve` skips onboarding's contradicts edges.
- The supersession lane, when the operator turns it on, skips
  onboarding's replaces edges ("Written, not used": retrieval doesn't use
  onboarding's edges until the edge study reports).
- `aelf reason` skips onboarding's edges.
- A belief locked after onboarding drops out of the candidate pairs.
- A relates-to label with no reason is skipped and counted, and the rest
  of the accept still lands.
- A pair whose end was never stored isn't recorded as labeled.
- Accept refuses, and counts, a pair that was never handed out and a
  pair with a locked end.
- Emit and accept print the same bytes on two runs from the same start.
- A second kind on a pair is stored or refused and counted, never
  dropped silently. The rulings name four kinds and say nothing about a
  pair carrying more than one.
- Store readers that feed search skip onboarding's edges
  (`iter_all_edges`, `has_edge_type`). No shipped command reaches these
  two readers with an onboarding edge today, so these two tests use the
  store API directly.

Interface assumptions, beyond the round 1 file's:

1. The accept summary counts each refused edge label in an integer
   field whose name starts with `edges_`, other than `edges_written` and
   `edges_none`. With `edges_written` and `edges_none` that accounts for
   every edge label sent.
2. Onboarding's edges carry `edges.writer = 'onboard'`, as COMMANDS.md
   documents. A row with no writer is another writer's.
3. `aelf migrate --from <db> --apply --all --yes` copies the legacy
   store's beliefs and their edges into the current store.
4. `aelf resolve` records each resolution as a feedback row whose source
   starts with `contradiction_tiebreaker:` (`aelf resolve --help`).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from tests.test_onboard_typing_acceptance import (
    EDGE_LABELS,
    KIND_TYPES,
    REASON,
    SENTENCES,
    TYPES,
    _accept,  # pyright: ignore[reportPrivateUsage]
    _aelf,  # pyright: ignore[reportPrivateUsage]
    _classify_all,  # pyright: ignore[reportPrivateUsage]
    _clone,  # pyright: ignore[reportPrivateUsage]
    _confirm,  # pyright: ignore[reportPrivateUsage]
    _db,  # pyright: ignore[reportPrivateUsage]
    _emit,  # pyright: ignore[reportPrivateUsage]
    _execute,  # pyright: ignore[reportPrivateUsage]
    _ids,  # pyright: ignore[reportPrivateUsage]
    _index_of,  # pyright: ignore[reportPrivateUsage]
    _kind_rows,  # pyright: ignore[reportPrivateUsage]
    _new_home,  # pyright: ignore[reportPrivateUsage]
    _onboard,  # pyright: ignore[reportPrivateUsage]
    _posterior,  # pyright: ignore[reportPrivateUsage]
    _propagation_rows,  # pyright: ignore[reportPrivateUsage]
    _query,  # pyright: ignore[reportPrivateUsage]
    _ref_text,  # pyright: ignore[reportPrivateUsage]
    _write_corpus,  # pyright: ignore[reportPrivateUsage]
)

_INSERT = "INSERT INTO edges (src, dst, type, weight, anchor_text) VALUES (?, ?, ?, ?, ?)"


# ---------------------------------------------------------------- helpers


def _accept_raw(
    root: Path, session_id: str, classifications: list[dict[str, Any]], edges: list[dict[str, Any]]
) -> tuple[int, str, str]:
    body = json.dumps({"classifications": classifications, "edges": edges})
    proc = _aelf(
        root,
        "onboard",
        "--accept-classifications",
        "--session-id",
        session_id,
        "--classifications-file",
        "-",
        stdin=body,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _refused(summary: dict[str, Any]) -> int:
    """Edge labels the accept refused and counted (assumption 1)."""
    return sum(
        int(v)
        for k, v in summary.items()
        if k.startswith("edges_")
        and k not in ("edges_written", "edges_none")
        and isinstance(v, int)
        and not isinstance(v, bool)
    )


def _onboard_edges(root: Path) -> list[tuple[str, str, str]]:
    rows = _query(root, "SELECT src, dst, type FROM edges WHERE writer = 'onboard'")
    return [(str(r[0]), str(r[1]), str(r[2])) for r in rows]


def _pair_texts(pair: dict[str, Any], payload: dict[str, Any], root: Path) -> frozenset[str]:
    return frozenset({_ref_text(pair["src"], payload, root), _ref_text(pair["dst"], payload, root)})


def _find_pair(payload: dict[str, Any], root: Path, a: str, b: str) -> dict[str, Any]:
    want = frozenset({SENTENCES[a], SENTENCES[b]})
    for pair in payload["pairs"]:
        if _pair_texts(pair, payload, root) == want:
            return dict(pair)
    raise AssertionError(f"pair ({a}, {b}) not handed out: {payload['pairs']}")


def _label(pair: dict[str, Any], kind: str, reason: str | None = None) -> dict[str, Any]:
    label: dict[str, Any] = {"src": pair["src"], "dst": pair["dst"], "kind": kind}
    if reason is not None:
        label["reason"] = reason
    return label


def _edges_on_texts(root: Path, a: str, b: str) -> list[tuple[str, str, str, str | None]]:
    ids = {c: i for i, c in _query(root, "SELECT id, content FROM beliefs")}
    ia, ib = ids[SENTENCES[a]], ids[SENTENCES[b]]
    rows = _query(
        root,
        "SELECT src, dst, type, writer FROM edges WHERE (src = ? AND dst = ?) OR (src = ? AND dst = ?)",
        (ia, ib, ib, ia),
    )
    return [(str(r[0]), str(r[1]), str(r[2]), r[3]) for r in rows]


def _resolve_rows(root: Path) -> tuple[list[tuple[str, str, str]], int]:
    """Edges `aelf resolve` writes (RESOLVES, and SUPERSEDES with no
    onboard mark) and its audit rows."""
    edges = _query(
        root,
        "SELECT src, dst, type FROM edges WHERE type = 'RESOLVES' "
        "OR (type = 'SUPERSEDES' AND writer IS NOT 'onboard')",
    )
    (audits,) = _query(
        root,
        "SELECT COUNT(*) FROM feedback_history WHERE source LIKE 'contradiction_tiebreaker:%'",
    )[0]
    return [(str(r[0]), str(r[1]), str(r[2])) for r in edges], int(audits)


def _resolve(root: Path) -> None:
    proc = _aelf(root, "resolve")
    assert proc.returncode == 0, f"resolve exited {proc.returncode}: {proc.stderr.strip()}"


def _plain_with_raw(tmp: Path, name: str, rows: list[tuple[str, str, str]]) -> tuple[Path, dict[str, str]]:
    """A store onboarded with no edge labels, plus raw edges by corpus key."""
    root = tmp / name
    ids = _onboard(root, [])
    _execute(root, _INSERT, [(ids[s], ids[d], t, 1.0, None) for s, d, t in rows])
    return root, ids


# ------------------------------------------------------- item 1: migrate


@pytest.mark.timeout(600)
def test_migrate_keeps_the_onboard_mark_and_its_store_skips_the_edges(tmp_path: Path) -> None:
    """Edges copied by `aelf migrate` stay marked as onboarding's, and in
    the migrated store `aelf confirm` moves no far end and `aelf resolve`
    resolves nothing through them."""
    legacy = tmp_path / "legacy"
    _onboard(legacy, list(EDGE_LABELS))
    assert len(_onboard_edges(legacy)) == len(EDGE_LABELS)

    target = _new_home(tmp_path / "target")
    proc = _aelf(target, "migrate", "--from", str(_db(legacy)), "--apply", "--all", "--yes")
    assert proc.returncode == 0, f"migrate exited {proc.returncode}: {proc.stderr.strip()}"
    ids = _ids(target)

    for src, dst, kind, _ in EDGE_LABELS:
        rows = _query(
            target,
            "SELECT type, writer FROM edges WHERE (src = ? AND dst = ?) OR (src = ? AND dst = ?)",
            (ids[src], ids[dst], ids[dst], ids[src]),
        )
        kind_rows = [r for r in rows if r[0] in KIND_TYPES[kind]]
        assert kind_rows, f"migrate dropped the {kind} edge {src} -> {dst}"
        assert all(r[1] == "onboard" for r in kind_rows), (
            f"migrate dropped the onboard mark on the {kind} edge: {kind_rows}"
        )

    resolver = _clone(target, tmp_path / "resolver")
    _resolve(resolver)
    assert _resolve_rows(resolver) == ([], 0), "resolve acted on a migrated onboarding edge"

    for src, dst, _, _ in EDGE_LABELS:
        before = _posterior(target, ids[dst])
        _confirm(target, ids[src])
        assert _posterior(target, ids[dst]) == before, f"confirm on {src} moved {dst}"
    assert _propagation_rows(target) == []


# -------------------------------------------------- m7: resolve skips


@pytest.mark.timeout(600)
def test_resolve_skips_onboard_contradictions(tmp_path: Path) -> None:
    """`aelf resolve` settles no pair that only onboarding's contradicts
    edge joins. Control: the same edge from another writer is resolved."""
    onboarded = tmp_path / "onboarded"
    ids = _onboard(onboarded, [("sqlite", "postgres", "contradicts", None)])
    assert _kind_rows(onboarded, ids, ("sqlite", "postgres"), "contradicts")
    _resolve(onboarded)
    assert _resolve_rows(onboarded) == ([], 0), "resolve acted on onboarding's contradicts edge"

    control, _ = _plain_with_raw(tmp_path, "control", [("sqlite", "postgres", "CONTRADICTS")])
    _resolve(control)
    edges, audits = _resolve_rows(control)
    assert edges and audits, "control: resolve settles no contradiction in this scenario"


# ---------------------------------------------- m8: supersession lane


@pytest.mark.timeout(600)
@pytest.mark.parametrize("treatment", ["demote", "exclude"])
def test_supersession_lane_skips_onboard_replaces_edges(tmp_path: Path, treatment: str) -> None:
    """With the supersession lane turned on, onboarding's replaces edge
    changes no `aelf search` result. Control: the same edge from another
    writer does change it.

    The lane is off by default. The test turns it on because "Written,
    not used" says retrieval doesn't use onboarding's edges until the
    edge study reports, and the build's docs say search skips them.
    """
    lane = {"AELFRICE_SUPERSESSION_DEMOTE": "1", "AELFRICE_SUPERSESSION_TREATMENT": treatment}
    queries = ["widget service", "Postgres database", "where are orders stored postgres sqlite"]

    onboarded = tmp_path / "onboarded"
    ids = _onboard(onboarded, [("sqlite", "postgres", "replaces", None)])
    rows = _kind_rows(onboarded, ids, ("sqlite", "postgres"), "replaces")
    assert rows, "onboarding wrote no replaces edge"
    with_edges = _clone(onboarded, tmp_path / "with")
    without = _clone(onboarded, tmp_path / "without")
    _execute(without, "DELETE FROM edges WHERE writer = 'onboard'", [()])

    plain = tmp_path / "plain"
    _onboard(plain, [])
    base = _clone(plain, tmp_path / "base")
    ctrl = _clone(plain, tmp_path / "ctrl")
    plain_ids = _ids(ctrl)
    _execute(ctrl, _INSERT, [(plain_ids["sqlite"], plain_ids["postgres"], rows[0][2], 1.0, None)])

    def results(root: Path) -> list[str]:
        return [_aelf(root, "search", q, "--json", extra=lane).stdout for q in queries]

    assert results(ctrl) != results(base), "control: the lane ignores a replaces edge here"
    assert results(with_edges) == results(without), (
        f"the supersession lane ({treatment}) used onboarding's replaces edge"
    )


# ------------------------------------------------------ m10: reason


@pytest.mark.timeout(600)
def test_reason_skips_onboard_edges(tmp_path: Path) -> None:
    """`aelf reason` walks no onboarding edge. Control: the same edges
    from another writer change its output."""
    queries = ["order totals billing", "widget service", "migration script deploy"]
    onboarded = tmp_path / "onboarded"
    _onboard(onboarded, list(EDGE_LABELS))
    assert len(_onboard_edges(onboarded)) == len(EDGE_LABELS)
    with_edges = _clone(onboarded, tmp_path / "with")
    without = _clone(onboarded, tmp_path / "without")
    _execute(without, "DELETE FROM edges WHERE writer = 'onboard'", [()])

    raw = [(s, d, sorted(KIND_TYPES[k])[0]) for s, d, k, _ in EDGE_LABELS]
    plain = tmp_path / "plain"
    _onboard(plain, [])
    base = _clone(plain, tmp_path / "base")
    ctrl = _clone(plain, tmp_path / "ctrl")
    ctrl_ids = _ids(ctrl)
    _execute(ctrl, _INSERT, [(ctrl_ids[s], ctrl_ids[d], t, 1.0, None) for s, d, t in raw])

    def results(root: Path) -> list[str]:
        out: list[str] = []
        for q in queries:
            proc = _aelf(root, "reason", q)
            assert proc.returncode == 0, proc.stderr
            out.append(proc.stdout)
        return out

    assert results(ctrl) != results(base), "control: reason walks no edge in this scenario"
    assert results(with_edges) == results(without), "reason walked an onboarding edge"


# -------------------------------------------- m5: locked end leaves pairs


@pytest.mark.timeout(300)
def test_belief_locked_after_onboarding_leaves_the_candidate_pairs(tmp_path: Path) -> None:
    """A stored belief that gets locked is never handed out in a pair."""
    root = tmp_path / "s"
    _onboard(root, [])
    corpus = root / "corpus"
    target = SENTENCES["postgres"]

    before = _emit(root, corpus)
    assert any(target in _pair_texts(p, before, root) for p in before["pairs"]), (
        "precondition: the belief is in a candidate pair while unlocked"
    )
    proc = _aelf(root, "lock", target)
    assert proc.returncode == 0, proc.stderr
    after = _emit(root, corpus)
    assert after["pairs"], "precondition: other pairs remain"
    assert not any(target in _pair_texts(p, after, root) for p in after["pairs"]), (
        "a locked belief was handed out in a candidate pair"
    )


# ------------------------------------- item 5, m12: relates-to reason


@pytest.mark.timeout(300)
@pytest.mark.parametrize("reason", [None, "", "   "], ids=["missing", "empty", "blank"])
def test_relates_to_without_a_reason_is_skipped_and_counted(tmp_path: Path, reason: str | None) -> None:
    """A relates-to label with no reason writes no edge and is counted.
    Every type label and every valid edge label in the same accept lands,
    and the pair is handed out again."""
    root = _new_home(tmp_path / "s")
    corpus = _write_corpus(root)
    payload = _emit(root, corpus)
    index = _index_of(payload)
    bad = _find_pair(payload, root, "rounding", "billing")
    good = _find_pair(payload, root, "runbook", "migrate")
    labels = [_label(good, "supports"), {"src": bad["src"], "dst": bad["dst"], "kind": "relates_to"}]
    if reason is not None:
        labels[1]["reason"] = reason

    code, out, err = _accept_raw(root, payload["session_id"], _classify_all(index), labels)
    assert code == 0, f"one bad label aborted the accept: {err.strip()}"
    summary = json.loads(out)
    assert summary["edges_written"] == 1
    assert _refused(summary) == 1, f"the skipped label isn't counted: {summary}"

    stored = dict(_query(root, "SELECT content, type FROM beliefs"))
    for key, want in TYPES.items():
        assert stored.get(SENTENCES[key]) == want, key
    assert [r for r in _edges_on_texts(root, "runbook", "migrate") if r[2] == "SUPPORTS"]
    assert not [r for r in _edges_on_texts(root, "rounding", "billing") if r[2] == "RELATES_TO"], (
        "a relates-to edge with no reason was stored"
    )
    again = _emit(root, corpus)
    _find_pair(again, root, "rounding", "billing")


# ------------------------------------------- item 2: unstored end


@pytest.mark.timeout(300)
def test_pair_with_an_unstored_end_is_not_recorded_as_labeled(tmp_path: Path) -> None:
    """When typing stops before one end of a pair, that pair's label
    writes no edge, is counted, and the pair is handed out again with the
    untyped sentence."""
    root = _new_home(tmp_path / "s")
    corpus = _write_corpus(root)
    payload = _emit(root, corpus)
    index = _index_of(payload)
    pair = _find_pair(payload, root, "rounding", "billing")
    typed = [k for k in SENTENCES if k != "billing"]

    summary = _accept(
        root, payload["session_id"], _classify_all(index, typed), [_label(pair, "relates_to", REASON)]
    )
    assert summary["edges_written"] == 0
    assert _refused(summary) == 1, f"the label on an unstored end isn't counted: {summary}"

    again = _emit(root, corpus)
    assert [s["text"] for s in again["sentences"]] == [SENTENCES["billing"]]
    _find_pair(again, root, "rounding", "billing")


# ----------------------------------------- item 3: refusals at accept


@pytest.mark.timeout(300)
def test_accept_refuses_a_pair_that_was_never_handed_out(tmp_path: Path) -> None:
    """A label on two sentences of the session that weren't handed out
    as a pair, or on two stored beliefs that weren't, writes no edge and
    is counted."""
    root = _new_home(tmp_path / "s")
    corpus = _write_corpus(root)
    payload = _emit(root, corpus)
    index = _index_of(payload)
    handed = {_pair_texts(p, payload, root) for p in payload["pairs"]}
    keys = list(SENTENCES)
    loose = next(
        (a, b)
        for i, a in enumerate(keys)
        for b in keys[i + 1 :]
        if frozenset({SENTENCES[a], SENTENCES[b]}) not in handed
    )
    summary = _accept(
        root,
        payload["session_id"],
        _classify_all(index),
        [{"src": index[loose[0]], "dst": index[loose[1]], "kind": "supports"}],
    )
    assert summary["edges_written"] == 0, f"accept wrote a pair it never handed out: {loose}"
    assert _refused(summary) == 1, summary
    assert _onboard_edges(root) == []

    again = _emit(root, corpus)
    handed_again = {_pair_texts(p, again, root) for p in again["pairs"]}
    ids = _ids(root)
    loose2 = next(
        (a, b)
        for i, a in enumerate(keys)
        for b in keys[i + 1 :]
        if frozenset({SENTENCES[a], SENTENCES[b]}) not in handed_again
    )
    summary2 = _accept(
        root,
        again["session_id"],
        [],
        [{"src": ids[loose2[0]], "dst": ids[loose2[1]], "kind": "contradicts"}],
    )
    assert summary2["edges_written"] == 0, f"accept wrote stored ids it never handed out: {loose2}"
    assert _refused(summary2) == 1, summary2
    assert _onboard_edges(root) == []


@pytest.mark.timeout(300)
def test_accept_refuses_a_pair_with_a_locked_end(tmp_path: Path) -> None:
    """A pair handed out while both ends were unlocked, then labeled after
    one end was locked, writes no edge and is counted."""
    root = tmp_path / "s"
    _onboard(root, [])
    corpus = root / "corpus"
    payload = _emit(root, corpus)
    pair = _find_pair(payload, root, "postgres", "sqlite")
    proc = _aelf(root, "lock", SENTENCES["postgres"])
    assert proc.returncode == 0, proc.stderr

    summary = _accept(root, payload["session_id"], [], [_label(pair, "contradicts")])
    assert summary["edges_written"] == 0, "accept wrote an onboarding edge on a locked belief"
    assert _refused(summary) == 1, summary
    assert _onboard_edges(root) == []


# ----------------------------------------------- item 4: determinism


@pytest.mark.timeout(300)
def test_emit_and_accept_print_the_same_bytes_on_two_runs(tmp_path: Path) -> None:
    """Two runs from the same empty store and corpus print identical
    `--check`, `--emit-candidates --yes`, and accept output."""
    root = _new_home(tmp_path / "s")
    corpus = _write_corpus(root)

    def run() -> list[str]:
        check = _aelf(root, "onboard", str(corpus), "--check").stdout
        emit = _aelf(root, "onboard", str(corpus), "--emit-candidates", "--yes")
        assert emit.returncode == 0, emit.stderr
        payload = json.loads(emit.stdout)
        index = _index_of(payload)
        labels = [_label(_find_pair(payload, root, "rounding", "billing"), "relates_to", REASON)]
        code, out, err = _accept_raw(root, payload["session_id"], _classify_all(index), labels)
        assert code == 0, err
        return [check, emit.stdout, out]

    first = run()
    for sub in ("db", "home", "transcripts"):
        shutil.rmtree(root / sub)
    _new_home(root)
    second = run()
    for name, a, b in zip(("check", "emit", "accept"), first, second):
        assert a == b, f"{name} output differs between two identical runs"


# ------------------------------------------ item 6: two kinds on a pair


@pytest.mark.timeout(300)
def test_second_kind_in_one_accept_is_stored_or_counted(tmp_path: Path) -> None:
    """Two kinds on one pair in one accept: each label is either stored
    as an edge or refused and counted."""
    root = _new_home(tmp_path / "s")
    corpus = _write_corpus(root)
    payload = _emit(root, corpus)
    index = _index_of(payload)
    pair = _find_pair(payload, root, "postgres", "sqlite")
    labels = [_label(pair, "contradicts"), _label(pair, "replaces"), _label(pair, "supports")]
    summary = _accept(root, payload["session_id"], _classify_all(index), labels)
    stored = [r for r in _edges_on_texts(root, "postgres", "sqlite") if r[3] == "onboard"]
    assert summary["edges_written"] == len(stored), (summary, stored)
    assert summary["edges_written"] + summary.get("edges_none", 0) + _refused(summary) == len(labels), (
        f"a label was dropped without a count: {summary}"
    )


@pytest.mark.timeout(300)
def test_second_kind_from_another_session_is_stored_or_counted(tmp_path: Path) -> None:
    """Two sessions that both handed out a pair, accepted one after the
    other with different kinds: the second label is either stored as an
    edge or refused and counted."""
    root = _new_home(tmp_path / "s")
    corpus = _write_corpus(root)
    first = _emit(root, corpus)
    second = _emit(root, corpus)
    _accept(
        root,
        first["session_id"],
        _classify_all(_index_of(first)),
        [_label(_find_pair(first, root, "postgres", "sqlite"), "contradicts")],
    )
    before = [r for r in _edges_on_texts(root, "postgres", "sqlite") if r[3] == "onboard"]
    summary = _accept(
        root,
        second["session_id"],
        _classify_all(_index_of(second)),
        [_label(_find_pair(second, root, "postgres", "sqlite"), "replaces")],
    )
    after = [r for r in _edges_on_texts(root, "postgres", "sqlite") if r[3] == "onboard"]
    written = len(after) - len(before)
    assert summary["edges_written"] == written, (summary, before, after)
    assert written + _refused(summary) == 1, f"the second kind was dropped without a count: {summary}"


# --------------------------------- m13, m14: readers that feed search


def _store_with_onboard_supports(tmp_path: Path) -> Path:
    root = tmp_path / "s"
    _onboard(root, [("runbook", "migrate", "supports", None)])
    assert _onboard_edges(root), "onboarding wrote no edge"
    return root


@pytest.mark.timeout(300)
def test_store_iter_all_edges_skips_onboard_edges(tmp_path: Path) -> None:
    """`MemoryStore.iter_all_edges`, the whole-graph reader behind the
    heat-kernel search lane, yields no onboarding edge, and still yields
    another writer's edge. Store API: no shipped command reaches this
    reader with an onboarding edge today."""
    from aelfrice.store import MemoryStore

    root = _store_with_onboard_supports(tmp_path)
    ids = _ids(root)
    _execute(root, _INSERT, [(ids["sqlite"], ids["postgres"], "CONTRADICTS", 1.0, None)])
    store = MemoryStore(str(_db(root)))
    try:
        seen = {(e.src, e.dst, e.type) for e in store.iter_all_edges()}
    finally:
        store.close()
    assert (ids["sqlite"], ids["postgres"], "CONTRADICTS") in seen
    assert (ids["runbook"], ids["migrate"], "SUPPORTS") not in seen, (
        "iter_all_edges yielded an onboarding edge"
    )


@pytest.mark.timeout(300)
def test_store_has_edge_type_skips_onboard_edges(tmp_path: Path) -> None:
    """`MemoryStore.has_edge_type`, the probe that gates search's
    per-edge-type passes, reports no type that only onboarding's edges
    carry, and reports it once another writer's edge has it. Store API:
    no shipped command reaches this probe with an onboarding edge type
    today."""
    from aelfrice.store import MemoryStore

    root = _store_with_onboard_supports(tmp_path)
    ids = _ids(root)
    store = MemoryStore(str(_db(root)))
    try:
        only_onboard = store.has_edge_type("SUPPORTS")
    finally:
        store.close()
    _execute(root, _INSERT, [(ids["billing"], ids["rounding"], "SUPPORTS", 1.0, None)])
    store = MemoryStore(str(_db(root)))
    try:
        with_other = store.has_edge_type("SUPPORTS")
    finally:
        store.close()
    assert with_other, "control: has_edge_type misses another writer's edge"
    assert not only_onboard, "has_edge_type counted an onboarding edge"
