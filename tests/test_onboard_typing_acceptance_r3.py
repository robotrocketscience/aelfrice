"""Round 3 acceptance tests for onboard typing: the round 2 review's gaps.

Written from the ratified onboard typing rulings and the round 2 review
fix list. Behaviour tests drive the shipped `aelf` entry points as
subprocesses on temp stores, with the harness of
`test_onboard_typing_acceptance.py` (imported, not edited). Where no
shipped command reaches a reader that must skip onboarding's edges, the
test calls the store API on a temp store and says so.

Covered:

- Fix item 1: a malformed edge entry is refused and counted, and the
  rest of the accept lands.
- Fix item 2: a label on a pair whose edge row another writer already
  holds is counted and recorded, so the pair isn't handed out again.
- A repeated kind on one pair is refused and counted as
  `edges_duplicate`, in one accept and across two sessions. Two
  different kinds on one pair are both stored.
- Readers that must skip onboarding's edges ("Written, not used"):
  `aelf health` (locked contradictions), the phantom trigger
  (contradiction pairs), `aelf doctor --promote-retention`, the phantom
  promotion guards, peer-scoped edge reads, `aelf store split`, and
  `aelf session-delta`.
- No file under `benchmarks/` or `scripts/` reads ANTHROPIC_API_KEY.

Interface assumptions, beyond the earlier files':

1. A refused edge label is counted in an integer `edges_*` field of the
   accept summary other than `edges_written` and `edges_none`; a
   repeated kind is counted in `edges_duplicate`.
2. `aelf store split --apply` copies the edges between the beliefs it
   copies, with their writer mark.
3. A peer store named in the file that `AELFRICE_KNOWLEDGE_DEPS` points
   to is read through `MemoryStore.edges_from_in_scope` and
   `edges_to_in_scope` with the peer's name as the scope.
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from tests.test_onboard_typing_acceptance import (
    _KEY,  # pyright: ignore[reportPrivateUsage]
    _REPO,  # pyright: ignore[reportPrivateUsage]
    SENTENCES,
    TYPES,
    _accept,  # pyright: ignore[reportPrivateUsage]
    _aelf,  # pyright: ignore[reportPrivateUsage]
    _classify_all,  # pyright: ignore[reportPrivateUsage]
    _clone,  # pyright: ignore[reportPrivateUsage]
    _db,  # pyright: ignore[reportPrivateUsage]
    _emit,  # pyright: ignore[reportPrivateUsage]
    _env,  # pyright: ignore[reportPrivateUsage]
    _execute,  # pyright: ignore[reportPrivateUsage]
    _ids,  # pyright: ignore[reportPrivateUsage]
    _index_of,  # pyright: ignore[reportPrivateUsage]
    _new_home,  # pyright: ignore[reportPrivateUsage]
    _onboard,  # pyright: ignore[reportPrivateUsage]
    _query,  # pyright: ignore[reportPrivateUsage]
    _reads_key,  # pyright: ignore[reportPrivateUsage]
    _ref_text,  # pyright: ignore[reportPrivateUsage]
    _write_corpus,  # pyright: ignore[reportPrivateUsage]
)

_INSERT = "INSERT INTO edges (src, dst, type, weight, anchor_text) VALUES (?, ?, ?, ?, ?)"
_PAIR = ("sqlite", "postgres")


# ---------------------------------------------------------------- helpers


def _accept_raw(root: Path, session_id: str, body: Any) -> subprocess.CompletedProcess[str]:
    return _aelf(
        root,
        "onboard",
        "--accept-classifications",
        "--session-id",
        session_id,
        "--classifications-file",
        "-",
        stdin=json.dumps(body),
    )


def _refused(summary: dict[str, Any]) -> int:
    return sum(
        int(v)
        for k, v in summary.items()
        if k.startswith("edges_")
        and k not in ("edges_written", "edges_none")
        and isinstance(v, int)
        and not isinstance(v, bool)
    )


def _pair_texts(pair: dict[str, Any], payload: dict[str, Any], root: Path) -> frozenset[str]:
    return frozenset({_ref_text(pair["src"], payload, root), _ref_text(pair["dst"], payload, root)})


def _find_pair(payload: dict[str, Any], root: Path, a: str, b: str) -> dict[str, Any] | None:
    want = frozenset({SENTENCES[a], SENTENCES[b]})
    for pair in payload["pairs"]:
        if _pair_texts(pair, payload, root) == want:
            return dict(pair)
    return None


def _need_pair(payload: dict[str, Any], root: Path, a: str, b: str) -> dict[str, Any]:
    pair = _find_pair(payload, root, a, b)
    assert pair is not None, f"pair ({a}, {b}) not handed out"
    return pair


def _label(pair: dict[str, Any], kind: str, reason: str | None = None) -> dict[str, Any]:
    label: dict[str, Any] = {"src": pair["src"], "dst": pair["dst"], "kind": kind}
    if reason is not None:
        label["reason"] = reason
    return label


def _edge_rows(root: Path, a: str, b: str) -> list[tuple[str, str, str, float, Any]]:
    ids = _ids(root)
    rows = _query(
        root,
        "SELECT src, dst, type, weight, writer FROM edges "
        "WHERE (src = ? AND dst = ?) OR (src = ? AND dst = ?)",
        (ids[a], ids[b], ids[b], ids[a]),
    )
    return [(str(r[0]), str(r[1]), str(r[2]), float(r[3]), r[4]) for r in rows]


def _with_and_without(tmp: Path, labels: list[tuple[str, str, str, str | None]]) -> tuple[Path, Path, dict[str, str]]:
    """Two copies of one onboarded store: with onboarding's edges, and
    with them deleted."""
    onboarded = tmp / "onboarded"
    ids = _onboard(onboarded, labels)
    assert _query(onboarded, "SELECT COUNT(*) FROM edges WHERE writer = 'onboard'")[0][0] == len(labels)
    with_edges = _clone(onboarded, tmp / "with")
    without = _clone(onboarded, tmp / "without")
    _execute(without, "DELETE FROM edges WHERE writer = 'onboard'", [()])
    return with_edges, without, ids


def _control(tmp: Path, rows: list[tuple[str, str, str]]) -> tuple[Path, Path, dict[str, str]]:
    """A store onboarded with no edge labels, and its copy with the given
    edges from another writer."""
    plain = tmp / "plain"
    _onboard(plain, [])
    base = _clone(plain, tmp / "base")
    ctrl = _clone(plain, tmp / "ctrl")
    ids = _ids(ctrl)
    _execute(ctrl, _INSERT, [(ids[s], ids[d], t, 1.0, None) for s, d, t in rows])
    return base, ctrl, ids


def _lock_all(root: Path, keys: list[str]) -> None:
    for key in keys:
        proc = _aelf(root, "lock", SENTENCES[key])
        assert proc.returncode == 0, proc.stderr


# ----------------------------------------- fix item 1: malformed entries


_MALFORMED = ["int-kind", "float-src", "int-reason", "missing-dst", "not-an-object", "null-entry"]


def _malformed(shape: str, p: dict[str, Any]) -> Any:
    if shape == "int-kind":
        return {"src": p["src"], "dst": p["dst"], "kind": 7}
    if shape == "float-src":
        return {"src": 0.5, "dst": p["dst"], "kind": "supports"}
    if shape == "int-reason":
        return {"src": p["src"], "dst": p["dst"], "kind": "relates_to", "reason": 3}
    if shape == "missing-dst":
        return {"src": p["src"], "kind": "supports"}
    if shape == "not-an-object":
        return ["supports", p["src"], p["dst"]]
    return None


@pytest.mark.timeout(300)
@pytest.mark.parametrize("shape", _MALFORMED)
def test_malformed_edge_entry_is_refused_and_the_rest_lands(tmp_path: Path, shape: str) -> None:
    """One malformed edge entry is refused and counted. Accept exits 0,
    every type label lands, the valid edge label lands, and the session
    is closed."""
    root = _new_home(tmp_path / "s")
    corpus = _write_corpus(root)
    payload = _emit(root, corpus)
    index = _index_of(payload)
    good = _need_pair(payload, root, "runbook", "migrate")
    bad_pair = _need_pair(payload, root, "rounding", "billing")
    body = {
        "classifications": _classify_all(index),
        "edges": [_label(good, "supports"), _malformed(shape, bad_pair)],
    }
    proc = _accept_raw(root, payload["session_id"], body)
    assert proc.returncode == 0, f"one malformed entry aborted the accept: {proc.stderr.strip()}"
    summary = json.loads(proc.stdout)
    assert summary["edges_written"] == 1, summary
    assert _refused(summary) == 1, f"the malformed entry isn't counted: {summary}"
    stored = dict(_query(root, "SELECT content, type FROM beliefs"))
    for key, want in TYPES.items():
        assert stored.get(SENTENCES[key]) == want, key
    assert [r for r in _edge_rows(root, "runbook", "migrate") if r[2] == "SUPPORTS" and r[4] == "onboard"]
    (state,) = _query(
        root, "SELECT state FROM onboard_sessions WHERE session_id = ?", (payload["session_id"],)
    )[0]
    assert state != "pending", "the session stayed pending"


# ------------------------------------- fix item 2: another writer's row


@pytest.mark.timeout(300)
def test_label_on_a_pair_another_writer_holds_is_recorded(tmp_path: Path) -> None:
    """When another writer already holds the edge row a label would write,
    the label is counted, the other row is untouched, and the pair isn't
    handed out again."""
    root = tmp_path / "s"
    ids = _onboard(root, [])
    corpus = root / "corpus"
    _execute(root, _INSERT, [(ids["runbook"], ids["migrate"], "SUPPORTS", 0.7, None)])
    payload = _emit(root, corpus)
    pair = _need_pair(payload, root, "runbook", "migrate")
    label = _label(pair, "supports")
    if _ref_text(pair["src"], payload, root) != SENTENCES["runbook"]:
        label = {"src": pair["dst"], "dst": pair["src"], "kind": "supports"}

    summary = _accept(root, payload["session_id"], [], [label])
    assert summary["edges_written"] == 0, summary
    assert _refused(summary) == 1, f"the label isn't counted: {summary}"
    assert _edge_rows(root, "runbook", "migrate") == [
        (ids["runbook"], ids["migrate"], "SUPPORTS", 0.7, None)
    ], "the other writer's row changed"

    again = _emit(root, corpus)
    assert _find_pair(again, root, "runbook", "migrate") is None, (
        "the pair is handed out again on every run"
    )


# ------------------------------------------------ M22: repeated kind


@pytest.mark.timeout(300)
def test_repeated_kind_in_one_accept_is_counted_as_duplicate(tmp_path: Path) -> None:
    """The same kind twice on one pair in one accept: one edge, and the
    repeat counted as `edges_duplicate`. A different kind on that pair is
    stored."""
    root = _new_home(tmp_path / "s")
    corpus = _write_corpus(root)
    payload = _emit(root, corpus)
    pair = _need_pair(payload, root, *_PAIR)
    labels = [_label(pair, "contradicts"), _label(pair, "contradicts"), _label(pair, "replaces")]
    summary = _accept(root, payload["session_id"], _classify_all(_index_of(payload)), labels)
    assert summary.get("edges_duplicate") == 1, summary
    assert summary["edges_written"] == 2, summary
    types = sorted(r[2] for r in _edge_rows(root, *_PAIR) if r[4] == "onboard")
    assert types == ["CONTRADICTS", "SUPERSEDES"], types


@pytest.mark.timeout(300)
def test_repeated_kind_from_another_session_is_counted_as_duplicate(tmp_path: Path) -> None:
    """Two sessions that both handed out a pair, each labeling it with the
    same kind: the second is counted as `edges_duplicate`."""
    root = _new_home(tmp_path / "s")
    corpus = _write_corpus(root)
    first = _emit(root, corpus)
    second = _emit(root, corpus)
    _accept(root, first["session_id"], _classify_all(_index_of(first)),
            [_label(_need_pair(first, root, *_PAIR), "contradicts")])
    summary = _accept(root, second["session_id"], _classify_all(_index_of(second)),
                      [_label(_need_pair(second, root, *_PAIR), "contradicts")])
    assert summary.get("edges_duplicate") == 1, summary
    assert summary["edges_written"] == 0, summary
    assert [r[2] for r in _edge_rows(root, *_PAIR) if r[4] == "onboard"] == ["CONTRADICTS"]


# --------------------------------- readers: locked contradictions (M10)


def _locked_contradicts_finding(root: Path) -> list[dict[str, Any]]:
    proc = _aelf(root, "health", "--json")
    report = json.loads(proc.stdout)
    return [f for f in report["audit"]["findings"] if "contradict" in str(f["check"])]


@pytest.mark.timeout(600)
def test_health_skips_onboard_contradictions_between_locks(tmp_path: Path) -> None:
    """`aelf health` reports no locked contradiction that only an
    onboarding edge joins. Control: the same edge from another writer is
    reported."""
    with_edges, without, _ = _with_and_without(tmp_path, [(*_PAIR, "contradicts", None)])
    base, ctrl, _ = _control(tmp_path, [(*_PAIR, "CONTRADICTS")])
    for root in (with_edges, without, base, ctrl):
        _lock_all(root, list(_PAIR))
    assert _locked_contradicts_finding(ctrl) != _locked_contradicts_finding(base), (
        "control: health ignores a locked contradiction"
    )
    assert _locked_contradicts_finding(with_edges) == _locked_contradicts_finding(without), (
        "health reported onboarding's contradicts edge between locked beliefs"
    )


# ------------------------------------ readers: phantom trigger (M11)


def _hook(root: Path, prompt: str) -> str:
    payload = json.dumps({
        "session_id": "s1",
        "prompt": prompt,
        "cwd": str(root),
        "transcript_path": str(root / "transcript.jsonl"),
        "hook_event_name": "UserPromptSubmit",
    })
    exe = Path(_env(root)["PATH"].split(os.pathsep)[0]) / ("aelf-hook.exe" if os.name == "nt" else "aelf-hook")
    proc = subprocess.run(
        [str(exe)], input=payload, env=_env(root, {"AELFRICE_PHANTOM_GENERATION": "1"}),
        cwd=str(root), capture_output=True, text=True, encoding="utf-8", timeout=120, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


@pytest.mark.timeout(600)
def test_phantom_trigger_skips_onboard_contradictions(tmp_path: Path) -> None:
    """With phantom generation on, a contradicts edge that onboarding
    writes mid-session raises no contradiction note on the next prompt.
    Control: the same edge from another writer raises one."""
    prompt = "Does the widget service keep orders in Postgres or in SQLite?"
    onboarded = tmp_path / "onboarded"
    _onboard(onboarded, [])
    corpus = onboarded / "corpus"
    ctrl = _clone(onboarded, tmp_path / "ctrl")

    _hook(onboarded, prompt)
    payload = _emit(onboarded, corpus)
    pair = _need_pair(payload, onboarded, *_PAIR)
    summary = _accept(onboarded, payload["session_id"], [], [_label(pair, "contradicts")])
    assert summary["edges_written"] == 1, summary
    after_onboard = _hook(onboarded, prompt)

    _hook(ctrl, prompt)
    ids = _ids(ctrl)
    _execute(ctrl, _INSERT, [(ids["sqlite"], ids["postgres"], "CONTRADICTS", 1.0, None)])
    after_raw = _hook(ctrl, prompt)

    assert "contradiction" in after_raw, "control: no contradiction note for another writer's edge"
    assert "contradiction" not in after_onboard, "the phantom trigger used onboarding's contradicts edge"


# --------------------------------- readers: retention promotion (M12)


def _make_promotable(root: Path, key: str) -> None:
    """Make one belief a corroborated snapshot: three corroborations in
    two sessions, hours apart."""
    ids = _ids(root)
    _execute(root, "UPDATE beliefs SET retention_class = 'snapshot' WHERE id = ?", [(ids[key],)])
    _execute(
        root,
        "INSERT INTO belief_corroborations "
        "(belief_id, ingested_at, source_type, session_id, source_path_hash) "
        "VALUES (?, ?, 'filesystem_ingest', ?, ?)",
        [
            (ids[key], "2026-01-01T00:00:00+00:00", "sA", "h1"),
            (ids[key], "2026-01-02T00:00:00+00:00", "sB", "h2"),
            (ids[key], "2026-01-03T00:00:00+00:00", "sB", "h3"),
        ],
    )


@pytest.mark.timeout(600)
def test_retention_promotion_skips_onboard_contradictions(tmp_path: Path) -> None:
    """`aelf doctor --promote-retention --dry-run` counts a belief that
    only an onboarding contradicts edge targets. Control: the same edge
    from another writer blocks it."""
    with_edges, without, _ = _with_and_without(tmp_path, [(*_PAIR, "contradicts", None)])
    base, ctrl, _ = _control(tmp_path, [(*_PAIR, "CONTRADICTS")])
    for root in (with_edges, without, base, ctrl):
        _make_promotable(root, "postgres")
        _make_promotable(root, "sqlite")

    def report(root: Path) -> str:
        proc = _aelf(root, "doctor", "--promote-retention", "--dry-run")
        assert proc.returncode == 0, proc.stderr
        return proc.stdout.replace(str(root), "<root>")

    assert report(ctrl) != report(base), "control: promotion ignores a contradiction here"
    assert report(with_edges) == report(without), "promotion used onboarding's contradicts edge"


# ---------------------- readers: phantom promotion guards (M12, M13)


@pytest.mark.timeout(300)
@pytest.mark.parametrize("reader", ["evidence_promotion_candidates", "restatement_events", "find_promotable_phantoms"])
def test_phantom_promotion_guards_skip_onboard_contradictions(tmp_path: Path, reader: str) -> None:
    """The phantom promotion guards treat a belief targeted only by an
    onboarding contradicts edge as uncontradicted. Store API: these
    readers run behind default-off hook features."""
    from aelfrice.store import MemoryStore

    def read(root: Path, ids: dict[str, str]) -> Any:
        store = MemoryStore(str(_db(root)))
        try:
            if reader == "evidence_promotion_candidates":
                return [b.id for b in store.evidence_promotion_candidates()]
            if reader == "find_promotable_phantoms":
                return [b.id for b in store.find_promotable_phantoms()]
            return store.restatement_events(SENTENCES["postgres"], exclude_id="none")
        finally:
            store.close()

    origin = "user_transcript" if reader == "restatement_events" else "speculative"

    def prepare(root: Path) -> dict[str, str]:
        ids = _ids(root)
        _execute(root, "UPDATE beliefs SET origin = ? WHERE id = ?", [(origin, ids["postgres"])])
        if reader == "find_promotable_phantoms":
            _make_promotable(root, "postgres")
        return ids

    with_edges, without, _ = _with_and_without(tmp_path, [(*_PAIR, "contradicts", None)])
    base, ctrl, _ = _control(tmp_path, [(*_PAIR, "CONTRADICTS")])
    results = {}
    for name, root in (("with", with_edges), ("without", without), ("base", base), ("ctrl", ctrl)):
        results[name] = read(root, prepare(root))
    assert results["base"], f"precondition: {reader} finds the belief with no edge"
    assert results["ctrl"] != results["base"], f"control: {reader} ignores a contradiction"
    assert results["with"] == results["without"], f"{reader} used onboarding's contradicts edge"


# ------------------------------------ readers: peer scope (M14, M15)


@pytest.mark.timeout(300)
@pytest.mark.parametrize("reader", ["edges_from_in_scope", "edges_to_in_scope"])
def test_peer_scoped_edge_reads_skip_onboard_edges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reader: str
) -> None:
    """Reading a federation peer's edges yields none of the peer's
    onboarding edges, and still yields another writer's. Store API: the
    peer reads sit behind BFS, which is off by default."""
    from aelfrice.store import MemoryStore

    peer = tmp_path / "peer"
    ids = _onboard(peer, [("runbook", "migrate", "supports", None)])
    _execute(peer, _INSERT, [(ids["runbook"], ids["migrate"], "CONTRADICTS", 1.0, None)])
    deps = tmp_path / "knowledge_deps.json"
    deps.write_text(json.dumps({"version": 1, "deps": [{"name": "peer", "path": str(_db(peer))}]}))
    monkeypatch.setenv("AELFRICE_KNOWLEDGE_DEPS", str(deps))

    local = _new_home(tmp_path / "local")
    store = MemoryStore(str(_db(local)))
    try:
        if reader == "edges_from_in_scope":
            edges = store.edges_from_in_scope(ids["runbook"], "peer")
        else:
            edges = store.edges_to_in_scope(ids["migrate"], "peer")
    finally:
        store.close()
    types = sorted(e.type for e in edges)
    assert "CONTRADICTS" in types, f"control: the peer read sees no edge: {types}"
    assert "SUPPORTS" not in types, f"{reader} yielded the peer's onboarding edge"


# ---------------------------------------------- store split (M17)


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "-c", "commit.gpgsign=false", *args],
        cwd=str(cwd), check=True, capture_output=True, timeout=60,
    )


@pytest.mark.timeout(600)
def test_store_split_keeps_the_onboard_mark(tmp_path: Path) -> None:
    """`aelf store split --apply` copies onboarding's edges into the
    folder's store still marked as onboarding's.

    The split refuses to run with AELFRICE_DB set, so this test's child
    environment leaves it out; the repository store then lives in the
    temp repository's git dir. HOME and the other store paths stay
    pinned to the sandbox.
    """
    root = _new_home(tmp_path / "s")
    repo = root / "repo"
    folder = repo / "proj"
    folder.mkdir(parents=True)
    (folder / ".aelfrice.toml").write_text('[store]\npath = ".aelfrice/store"\n', encoding="utf-8")
    (folder / "README.md").write_text(
        "# Widget service\n\n" + "\n\n".join(SENTENCES.values()) + "\n", encoding="utf-8"
    )
    (repo / ".gitignore").write_text(".aelfrice/\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "add the readme")

    env = _env(root)
    del env["AELFRICE_DB"]

    def run(*args: str, stdin: str | None = None) -> subprocess.CompletedProcess[str]:
        exe = Path(env["PATH"].split(os.pathsep)[0]) / ("aelf.exe" if os.name == "nt" else "aelf")
        return subprocess.run(
            [str(exe), *args], env=env, cwd=str(repo), capture_output=True, text=True,
            encoding="utf-8", input=stdin, timeout=120, check=False,
        )

    emit = run("onboard", str(folder), "--emit-candidates", "--yes")
    assert emit.returncode == 0, emit.stderr
    payload = json.loads(emit.stdout)
    index = _index_of(payload)
    body = {
        "classifications": _classify_all(index),
        "edges": [{"src": index["runbook"], "dst": index["migrate"], "kind": "supports"}],
    }
    accept = run("onboard", "--accept-classifications", "--session-id", payload["session_id"],
                 "--classifications-file", "-", stdin=json.dumps(body))
    assert accept.returncode == 0, accept.stderr
    assert json.loads(accept.stdout)["edges_written"] == 1

    split = run("store", "split", "--apply", "--path", str(repo))
    assert split.returncode == 0, split.stderr
    target = folder / ".aelfrice" / "store" / "memory.db"
    assert target.exists(), f"split wrote no folder store: {split.stdout}"
    import sqlite3

    con = sqlite3.connect(str(target))
    try:
        rows = con.execute("SELECT type, writer FROM edges WHERE type = 'SUPPORTS'").fetchall()
    finally:
        con.close()
    assert rows, "split copied no edge"
    assert all(r[1] == "onboard" for r in rows), f"split dropped the onboard mark: {rows}"


# -------------------------------------------- session delta (M19)


@pytest.mark.timeout(600)
def test_session_delta_skips_onboard_replaces_edges(tmp_path: Path) -> None:
    """`aelf session-delta` reports the same supersession counts
    (`total_active`, `total_superseded`, `churn_rate`) with or without
    onboarding's replaces edge. Control: the same edge from another
    writer changes them. `orphan_count` is left out: it counts every
    edge, and the rulings don't say whether an inventory count is a use."""
    with_edges, without, _ = _with_and_without(tmp_path, [(*_PAIR, "replaces", None)])
    base, ctrl, _ = _control(tmp_path, [(*_PAIR, "SUPERSEDES")])

    def beliefs_block(root: Path) -> Any:
        path = root / "telemetry.jsonl"
        proc = _aelf(root, "session-delta", "--id", "s1", "--telemetry-path", str(path))
        assert proc.returncode == 0, proc.stderr
        row = json.loads(path.read_text(encoding="utf-8").splitlines()[-1])
        block = row["beliefs"]
        return {k: block[k] for k in ("total_active", "total_superseded", "churn_rate")}

    assert beliefs_block(ctrl) != beliefs_block(base), "control: session-delta ignores a supersession"
    assert beliefs_block(with_edges) == beliefs_block(without), (
        "session-delta counted onboarding's replaces edge"
    )


# ------------------------------------------ API key: benchmarks, scripts


@pytest.mark.source_scan
@pytest.mark.timeout(120)
def test_no_benchmark_or_script_reads_the_api_key() -> None:
    """No file under `benchmarks/` or `scripts/` reads ANTHROPIC_API_KEY.

    Files covered: every `*.py` file under `benchmarks/` and `scripts/`,
    recursively, by the same rule as the `src/aelfrice` scan (a string
    constant outside a docstring naming the key, or an import of the
    provider SDK), and every `*.sh` file there, which counts when it names
    the key at all.
    """
    roots = [_REPO / "benchmarks", _REPO / "scripts"]
    py = sorted(p for r in roots for p in r.rglob("*.py"))
    sh = sorted(p for r in roots for p in r.rglob("*.sh"))
    assert len(py) > 10 and sh, (len(py), len(sh))
    offenders: dict[str, list[int]] = {}
    for path in py:
        hits = _reads_key(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
        if hits:
            offenders[str(path.relative_to(_REPO))] = hits
    for path in sh:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        hits = [i + 1 for i, line in enumerate(lines) if _KEY in line]
        if hits:
            offenders[str(path.relative_to(_REPO))] = hits
    assert not offenders, f"files that read {_KEY}: {offenders}"
