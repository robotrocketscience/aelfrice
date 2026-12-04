"""Stage 0 check S0-09: one store per view, the all-stores option, and the user store line.

The list file is `<HOME>/.aelfrice/stores.jsonl`
and the join marker `feature_counters.joined` beside the store.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import time
from pathlib import Path

import _s0 as s  # pyright: ignore[reportMissingImports]
import _scen as sc  # pyright: ignore[reportMissingImports]
import pytest

pytestmark = pytest.mark.timeout(900)

MARKER = "feature_counters.joined"


def _list_file(c: s.Case) -> Path:
    return c.home / ".aelfrice" / "stores.jsonl"


def _listed(c: s.Case) -> list[str]:
    return [str(r.get("path")) for r in s.jsonl(_list_file(c))]


def _pair(run: s.RunFolder, name: str) -> tuple[s.Case, s.Case]:
    """Two stores A and B under one HOME and one user store."""
    a = run.case(f"{name}_a")
    b = run.case(f"{name}_b")
    b.home = a.home
    b.user_db = a.user_db
    a.seeded()
    b.seeded()
    return a, b


@pytest.mark.stage0_case("S0-09")
def test_s0_09_default_view_and_all_stores(run: s.RunFolder) -> None:
    a, b = _pair(run, "s0_09")
    r = a.aelf("lock", "--user", "We sign every release tag.")
    s.setup_ok(r.returncode == 0, f"aelf lock --user: {r.stderr[-200:]}")
    a.expected_locks.add("We sign every release tag.")
    b.expected_locks.add("We sign every release tag.")
    for i in range(3):
        a.ups(f"{s.QUERY} {i}")
    b.ups(s.QUERY)
    with_lock = [
        x
        for x in s.delivering(s.audit_rows(a.store_dir, "user_prompt_submit"))
        if "We sign every release tag." in str(x.get("rendered_block"))
    ]
    s.setup_ok(with_lock, "the user lock reached A's rendered blocks")
    st = a.status()
    assert len(st.groups) == 1 and Path(st.groups[0].path) == a.db, [
        g.path for g in st.groups
    ]
    s.assert_count(
        st.group.cell("H01", "delivered"),
        len(s.delivering(s.audit_rows(a.store_dir, "user_prompt_submit"))),
        "A's H01 delivered",
    )
    allst = a.status("--all-stores")
    assert sorted(Path(g.path) for g in allst.groups) == sorted([a.db, b.db])
    assert allst.by_path(a.db).cell("H01", "ran") != allst.by_path(b.db).cell(
        "H01", "ran"
    )
    assert allst.user_line == f"user store: {a.user_db} | locks: 1"
    locked = a.aelf("locked", over={"AELFRICE_DB": str(a.user_db)})
    assert "We sign every release tag." in locked.stdout


@pytest.mark.stage0_case("S0-09")
def test_s0_09_list_file_joins_markers_once(run: s.RunFolder) -> None:
    a, b = _pair(run, "s0_09j")
    a.ups(s.QUERY)
    b.ups(s.QUERY)
    for c in (a, b):
        assert (c.store_dir / MARKER).exists(), f"no join marker beside {c.db}"
    for i in range(3):
        a.ups(f"{s.QUERY} {i}")
        b.ups(f"{s.QUERY} {i}")
    listed = _listed(a)
    assert sorted(listed) == sorted([str(a.db), str(b.db)]), listed


@pytest.mark.stage0_case("S0-09")
def test_s0_09_commands_only_store_not_listed(run: s.RunFolder) -> None:
    a = run.case("s0_09cmd_a").seeded()
    a.ups(s.QUERY)
    c = run.case("s0_09cmd_c")
    c.home = a.home
    c.seeded()
    deps = sc.peer_store(c)
    pe = sc.peer_env(deps)
    r = c.aelf("search", "migration check", over=pe)
    s.setup_ok("[scope:" in r.stdout, "the pinned peer answers aelf search on C")
    ids = c.belief_ids("%migration%")
    for args in (
        ["search", "migration check"],
        ["status"],
        ["lock", "We tag after tests pass."],
        ["confirm", ids[0]],
    ):
        r = c.aelf(*args)
        s.setup_ok(r.returncode == 0, f"aelf {args[0]} on C")
    c.expected_locks.add("We tag after tests pass.")
    for args in (
        ["search", "migration check"],
        ["reason", "migration check"],
        ["graph", "--seed-id", ids[0]],
        ["export-canvas", "--seed-id", ids[0]],
    ):
        r = c.aelf(*args, over=pe)
        s.setup_ok(r.returncode == 0, f"aelf {args[0]} with a peer on C")
    arch = c.dir / "arch.jsonl"
    arch.write_text(
        json.dumps({"role": "user", "text": "deploy rsync step", "session_id": "x"})
        + "\n"
    )
    for argv in (["ingest-transcript", str(arch)],):
        c.aelf(*argv)
    # One run of the ingest helper on C (K11: the logger passes
    # `--counters-helper`). The warm
    # and core-gate children start only from K03 and K04 fires, which join C.
    r = c.aelf("ingest-transcript", "--counters-helper", str(arch))
    s.setup_ok(
        r.returncode == 0 and s.counter_lines(c.store_dir, "B01", "finished"),
        f"the ingest helper ran on C and wrote its finished line: {r.stderr[-200:]}",
    )
    assert str(c.db) not in _listed(a), "a commands-only store joined the list"
    c.ups(s.QUERY)
    assert str(c.db) in _listed(a), "C's first hook run didn't join"


@pytest.mark.stage0_case("S0-09")
def test_s0_09_peer_and_user_store_stay_off_the_list(run: s.RunFolder) -> None:
    a = run.case("s0_09peer").seeded()
    r = a.aelf("lock", "--user", "We sign every release tag.")
    s.setup_ok(r.returncode == 0 and a.user_db.exists(), "a user store with a lock")
    a.expected_locks.add("We sign every release tag.")
    deps = sc.peer_store(a)
    pe = sc.peer_env(deps)
    a.ups(s.QUERY, over=pe)
    s.setup_ok(
        any(
            "We sign every release tag." in str(x.get("rendered_block"))
            for x in s.audit_rows(a.store_dir, "user_prompt_submit")
        ),
        "A's prompt fire read the user store (its lock reached the block)",
    )
    a.aelf("search", "migration check", over=pe)
    listed = _listed(a)
    peer = json.loads(deps.read_text())
    peer_paths = {
        str(p.get("path", p)) if isinstance(p, dict) else str(p)
        for p in (peer if isinstance(peer, list) else peer.get("deps", []))
    }
    assert not peer_paths & set(listed), listed
    assert str(a.user_db) not in listed
    st = a.status("--all-stores", over=pe)
    assert [Path(g.path) for g in st.groups] == [a.db]


@pytest.mark.stage0_case("S0-09")
def test_s0_09_expired_user_lock_still_counted(run: s.RunFolder) -> None:
    a = run.case("s0_09exp").seeded(lock=False)
    r = a.aelf(
        "lock",
        "--user",
        "--until",
        (dt.datetime.now(dt.UTC) + dt.timedelta(seconds=3)).isoformat(
            timespec="seconds"
        ),
        "We expire soon.",
    )
    s.setup_ok(r.returncode == 0, f"aelf lock --until: {r.stderr[-200:]}")
    deadline = time.time() + 5
    while time.time() < deadline:
        time.sleep(0.2)
    st = a.status("--all-stores")
    assert st.user_line == f"user store: {a.user_db} | locks: 1"


@pytest.mark.stage0_case("S0-09")
def test_s0_09_user_store_default_and_missing_paths(run: s.RunFolder) -> None:
    a = run.case("s0_09udef").seeded()
    a.ups(s.QUERY)
    st = a.status("--all-stores", unset=["AELFRICE_USER_DB"])
    assert st.user_line.startswith(
        f"user store: {a.home / '.aelfrice' / 'user' / 'memory.db'} | locks: "
    )
    missing = a.dir / "nouser" / "user.db"
    st = a.status("--all-stores", over={"AELFRICE_USER_DB": str(missing)})
    assert st.user_line == f"user store: {missing} | locks: 0"
    assert not missing.exists() and not missing.parent.exists()


@pytest.mark.stage0_case("S0-09")
def test_s0_09_user_store_file_unchanged_by_status(run: s.RunFolder) -> None:
    a = run.case("s0_09ubytes").seeded()
    a.aelf("lock", "--user", "We sign every release tag.")
    a.expected_locks.add("We sign every release tag.")
    a.ups(s.QUERY)
    before = a.user_db.read_bytes()
    dirs = (a.user_dir, a.db.parent)
    listing0 = {d: set(os.listdir(d)) for d in dirs}
    a.status("--all-stores")
    assert a.user_db.read_bytes() == before
    # The -shm and -wal side files of the
    # project store and the user store aren't new files.
    side = {f"{db.name}-{x}" for db in (a.user_db, a.db) for x in ("shm", "wal")}
    for d in dirs:
        new = sorted(set(os.listdir(d)) - listing0[d] - side)
        print(f"report only: new files in {d}: {new}")
    assert a.status("--all-stores").user_line.endswith("| locks: 1")


@pytest.mark.stage0_case("S0-09")
@pytest.mark.parametrize("folder_exists", [True, False])
def test_s0_09_store_missing(run: s.RunFolder, folder_exists: bool) -> None:
    a = run.case(f"s0_09miss{int(folder_exists)}").seeded()
    a.ups(s.QUERY)
    path = (
        a.dir / "empty" if folder_exists else a.dir / "gone" / "deeper"
    ) / "memory.db"
    if folder_exists:
        path.parent.mkdir()
    r = a.aelf("status", over={"AELFRICE_DB": str(path)})
    lines = r.stdout.rstrip("\n").split("\n")
    assert r.returncode == 0
    assert [ln.split(":")[0] for ln in lines[:3]] == [
        "version",
        "store",
        "store rule",
    ], lines[:4]
    rule = lines[2].split(":", 1)[1].strip()
    # #2025's line for a store that isn't there.
    no_store = f"no store exists at {path} (store rule: {rule})"
    assert lines[3:] == [no_store], lines
    assert not path.exists()
    if not folder_exists:
        assert not path.parent.exists()
    r = a.aelf("status", "--all-stores", over={"AELFRICE_DB": str(path)})
    lines = r.stdout.rstrip("\n").split("\n")
    assert (
        lines[3] == no_store
        and lines[4] == ""
        and lines[5].startswith("features: last 7 days to ")
    ), lines[:7]
    assert any(ln.startswith(f"== {s.escape(str(a.db))} ==") for ln in lines)
    assert lines[-1].startswith("user store: ")


@pytest.mark.stage0_case("S0-09")
def test_s0_09_list_cases(run: s.RunFolder) -> None:
    root = run.case("s0_09list")
    home = root.home
    stores = []
    for name in ("B", "a"):
        c = run.case(f"s0_09list_{name}")
        c.home = home
        c.store_dir = c.dir / name / "store"
        c.store_dir.mkdir(parents=True)
        c.db = c.store_dir / "memory.db"
        c.seeded(lock=False)
        c.ups(s.QUERY)
        stores.append(c)
    st = root.status("--all-stores")
    paths = [g.path for g in st.groups if g.path != str(root.db)]
    assert paths == sorted(paths, key=lambda p: p.encode()), paths
    text = st.text
    assert "\n\n==" in text and not st.features_line.endswith("\n\n")
    lf = _list_file(root)
    with lf.open("a") as fh:
        fh.write("not json\n")
        fh.write(json.dumps({"nopath": 1}) + "\n")
        fh.write(json.dumps({"path": str(stores[0].db)}) + "\n")
    st = root.status("--all-stores")
    assert "store list lines skipped: 2" in st.text
    assert [g.path for g in st.groups].count(str(stores[0].db)) == 1
    # The view continues after `store missing`, so the moved store
    # is the one that sorts first and the next group must still print.
    s.move_out(stores[0].db, root.dir / "aside")
    st = root.status("--all-stores")
    assert st.by_path(stores[0].db).missing
    after = st.by_path(stores[1].db)
    assert not after.missing and after.cell("H01", "ran") != "never fired", (
        "the group after a missing store didn't print"
    )
    assert (st.user_line or "").startswith("user store: ")
    lf.chmod(0o000)
    try:
        st = root.status("--all-stores")
        assert f"store list unreadable: {lf}" in st.text
    finally:
        lf.chmod(0o644)
    s.move_out(lf, root.dir / "aside_list")
    st = root.status("--all-stores")
    assert f"store list missing: {lf}" in st.text


@pytest.mark.stage0_case("S0-09")
def test_s0_09_switches_aside_store_still_joins(run: s.RunFolder) -> None:
    d = run.case("s0_09d").seeded()
    d.ups(s.QUERY, over={"AELFRICE_COUNTERS_K01": "0"})
    assert str(d.db) in _listed(d)
    assert (d.store_dir / MARKER).exists()


@pytest.mark.stage0_case("S0-09")
def test_s0_09_stats_alias_takes_all_stores(run: s.RunFolder) -> None:
    """`aelf stats`, the hidden alias, runs the same command as `aelf status`."""
    a, _ = _pair(run, "s0_09st")
    a.ups(s.QUERY)
    ref = a.aelf("status", "--all-stores")
    s.setup_ok(ref.returncode == 0, f"aelf status --all-stores: {ref.stderr[-400:]}")
    r = a.aelf("stats", "--all-stores")
    assert r.returncode == 0, (
        f"aelf stats --all-stores exited {r.returncode}: {r.stderr[-400:]}"
    )
    mark = "features: last 7 days to "
    s.setup_ok(mark in ref.stdout, "status --all-stores printed the feature table")
    assert mark in r.stdout, "aelf stats --all-stores printed no feature table"
    assert r.stdout[r.stdout.index(mark) :] == ref.stdout[ref.stdout.index(mark) :], (
        "aelf stats --all-stores prints other tables than aelf status --all-stores"
    )
