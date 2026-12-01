"""Stage 0: a path `aelf status` can't stat reads as not there.

On Python 3.12 and 3.13, `Path.exists`, `Path.is_dir`, and `Path.is_file`
raise OSError for a path too long for the OS or one under a folder with
mode 000; 3.14 returns False. Status takes such a path, read from a
counters line, the store list, `AELFRICE_USER_DB`, or a log beside the
store, as one that isn't there: a turn log folder reads `log missing:
<path>`, a listed store `store missing`, an archive folder as no archive,
the user store `locks: 0`, and a log beside the store `log missing:
<path>`. An absent reconcile sentinel or opt-out file it can't stat
leaves the table as a run with no fault prints it. A `core.hooksPath` or
peer config path naming a user with no home folder reads as not there,
and a working folder that was deleted or whose path can't be read still
lets status print the table and exit 0.

Each stat case names its path to the test shim's stat fault
(S0_OSERROR_PATHS): `os.stat` and `os.lstat` raise for it, and the Path
methods behave as on Python 3.12, so the case fails on every Python where
status lets the error through, whether it checks with a Path method or
with `os.path`.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import _s0 as s  # pyright: ignore[reportMissingImports]
import _scen as sc  # pyright: ignore[reportMissingImports]
import pytest

pytestmark = pytest.mark.timeout(900)

LONG = "a" * 300  # one name longer than the OS allows (255 bytes)


def _stamp() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _append(path: Path, *lines: str) -> None:
    with path.open("a", encoding="utf-8") as fh:
        for ln in lines:
            fh.write(ln + "\n")


def _h04_ran(folder: str, session: str) -> str:
    return json.dumps(
        {
            "feature": "H04",
            "event": "ran",
            "ts": _stamp(),
            "turn_log_dir": folder,
            "session": session,
        }
    )


def _fault(c: s.Case, *paths: Path) -> dict[str, str]:
    return {
        "PYTHONPATH": str(s.SHIM),
        "S0_OSERROR_PATHS": os.pathsep.join(map(str, paths)),
        "S0_CALL_LOG": str(c.dir / "stat.log"),
    }


def _reached(c: s.Case, path: Path) -> None:
    log = c.dir / "stat.log"
    calls = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    s.setup_ok(
        any(ln.split(" ", 1)[1] == str(path) for ln in calls),
        f"status checked the marked path: {calls}",
    )


@contextmanager
def _mode_000(folder: Path) -> Generator[None]:
    folder.mkdir()
    folder.chmod(0o000)
    try:
        yield
    finally:
        folder.chmod(0o755)


def _status(c: s.Case, *args: str, over: dict[str, str]) -> list[str]:
    r = c.aelf("status", *args, over=over)
    assert r.returncode == 0, (
        f"aelf status {' '.join(args)} exited {r.returncode}: {r.stderr[-2000:]}"
    )
    assert "Traceback" not in r.stderr, f"traceback on stderr: {r.stderr[-600:]}"
    return r.stdout.splitlines()


def _fired(c: s.Case) -> None:
    r = sc.stage_fire(c, "K01", 0, sid="st")
    s.setup_ok(r.returncode == 0, f"aelf-hook exits 0: {r.stderr[-400:]}")


@pytest.mark.stage0_case("S0-01")
@pytest.mark.parametrize("where", ["long", "mode000"])
def test_s0_01_turn_log_dir_status_cant_stat_reads_log_missing(
    run: s.RunFolder, where: str
) -> None:
    c = run.case(f"s0_st_turns_{where}").seeded()
    _fired(c)
    locked = c.dir / "p1_locked"
    folder = c.dir / LONG if where == "long" else locked / "turns"
    _append(c.store_dir / "feature_counters.jsonl", _h04_ran(str(folder), "s1"))
    with _mode_000(locked):
        lines = _status(c, over=_fault(c, folder))
    _reached(c, folder)
    st = s.parse_status("\n".join(lines), "", 0)
    cell = st.group.cell("H04", "delivered")
    assert cell == f"log missing: {s.escape(str(folder))}", (
        f"H04 delivered for a turn log folder status can't stat: {cell!r}"
    )


@pytest.mark.stage0_case("S0-01")
def test_s0_01_archive_status_cant_stat_reads_as_no_archive(
    run: s.RunFolder,
) -> None:
    c = run.case("s0_st_archive").seeded()
    _fired(c)
    folder = c.dir / "turns"
    folder.mkdir()
    now = _stamp()
    _append(c.store_dir / "feature_counters.jsonl", _h04_ran(str(folder), "s1"))
    _append(
        folder / "turns.jsonl",
        json.dumps({"role": "user", "session_id": "s1", "ts": now}),
    )
    ref = s.parse_status("\n".join(_status(c, over={})), "", 0)
    want = ref.group.cell("H04", "delivered")
    s.setup_ok(s.count_of(want) == 1, f"the turn log's line counts: {want!r}")
    archive = folder / "archive"
    lines = _status(c, over=_fault(c, archive))
    _reached(c, archive)
    got = s.parse_status("\n".join(lines), "", 0).group.cell("H04", "delivered")
    assert got == want, (
        f"H04 delivered with an archive status can't stat: {got!r}, "
        f"with no archive: {want!r}"
    )


@pytest.mark.stage0_case("S0-09")
def test_s0_09_listed_store_status_cant_stat_reads_store_missing(
    run: s.RunFolder,
) -> None:
    c = run.case("s0_st_listed").seeded()
    store = c.dir / LONG / "memory.db"
    listing = c.home / ".aelfrice" / "stores.jsonl"
    listing.parent.mkdir(parents=True, exist_ok=True)
    _append(listing, json.dumps({"path": str(store)}))
    lines = _status(c, "--all-stores", over=_fault(c, store))
    _reached(c, store)
    head = f"== {s.escape(str(store))} =="
    assert head in lines, f"no group for the listed store:\n{lines[:12]}"
    nxt = lines[lines.index(head) + 1]
    assert nxt == "store missing", f"the listed store's group reads {nxt!r}"


@pytest.mark.stage0_case("S0-09")
@pytest.mark.parametrize("where", ["long", "mode000"])
def test_s0_09_user_store_status_cant_stat_reads_no_locks(
    run: s.RunFolder, where: str
) -> None:
    c = run.case(f"s0_st_user_{where}").seeded()
    locked = c.dir / "p1_locked"
    user = (c.dir / LONG if where == "long" else locked) / "user.db"
    over = {**_fault(c, user), "AELFRICE_USER_DB": str(user)}
    with _mode_000(locked):
        lines = _status(c, "--all-stores", over=over)
    _reached(c, user)
    want = f"user store: {s.escape(str(user))} | locks: 0"
    assert want in lines, (
        f"no `locks: 0` user store line: {[ln for ln in lines if 'user' in ln]}"
    )


def _rows(lines: list[str]) -> list[str]:
    g = s.parse_status("\n".join(lines), "", 0).group
    return [g.rows[rid].raw for rid in g.order]


@pytest.mark.stage0_case("S0-01")
@pytest.mark.parametrize(
    ("log", "row"), [("hook_audit.jsonl", "H01"), ("feed.jsonl", "B06")]
)
def test_s0_01_log_beside_store_status_cant_stat_reads_log_missing(
    run: s.RunFolder, log: str, row: str
) -> None:
    c = run.case(f"s0_st_log_{row}").seeded()
    _fired(c)
    # B06's ran and first delivery lines make status read the feed log for
    # its delivered cell, with no zero for a missing log.
    for event in ("ran", "first_delivery"):
        line = {"feature": "B06", "event": event, "ts": _stamp()}
        _append(c.store_dir / "feature_counters.jsonl", json.dumps(line))
    path = c.store_dir / log
    s.setup_ok(path.is_file(), f"{log} exists beside the store")
    lines = _status(c, over=_fault(c, path))
    _reached(c, path)
    cell = s.parse_status("\n".join(lines), "", 0).group.cell(row, "delivered")
    want = f"log missing: {s.escape(str(path))}"
    assert cell == want, f"{row} delivered for a log status can't stat: {cell!r}"


@pytest.mark.stage0_case("S0-01")
def test_s0_01_sentinel_status_cant_stat_reads_as_absent(run: s.RunFolder) -> None:
    c = run.case("s0_st_sentinel").seeded()
    _fired(c)
    # The sentinel is absent, so reading it as absent leaves the table as is.
    path = c.store_dir / "claude-memory-reconciled"
    s.setup_ok(not path.exists(), "the reconcile sentinel is absent")
    want = _rows(_status(c, over={}))
    got = _rows(_status(c, over=_fault(c, path)))
    _reached(c, path)
    assert got == want, "the table changed with a sentinel status can't stat"


@pytest.mark.stage0_case("S0-01")
def test_s0_01_opt_out_file_status_cant_stat_reads_as_no_opt_outs(
    run: s.RunFolder,
) -> None:
    c = run.case("s0_st_optout").seeded()
    _fired(c)
    # With the CLI-entry auto-install off, which reads the same file, only
    # status's own read of it is in the run.
    s.setup_ok(c.env().get("AELFRICE_NO_AUTO_INSTALL") == "1", "auto-install is off")
    path = c.home / ".aelfrice" / "opt-out-hooks.json"
    want = _rows(_status(c, over={}))
    got = _rows(_status(c, over=_fault(c, path)))
    _reached(c, path)
    assert got == want, "the table changed with an opt-out file status can't stat"


@pytest.mark.stage0_case("S0-01")
@pytest.mark.parametrize("setting", ["hooks_path", "peer_config"])
def test_s0_01_path_under_a_missing_users_home_reads_as_not_there(
    run: s.RunFolder, setting: str
) -> None:
    c = run.case(f"s0_st_tilde_{setting}").seeded()
    repo = run.git_dir(f"s0_st_tilde_{setting}")
    c.git_init(repo)
    over: dict[str, str] = {}
    if setting == "hooks_path":
        git = ["/usr/bin/git", "-C", str(repo), "config"]
        r = c.run_cmd([*git, "core.hooksPath", "~nosuchuserzz/hooks"], cwd=repo)
        s.setup_ok(r.returncode == 0, f"git config: {r.stderr}")
    else:
        over["AELFRICE_KNOWLEDGE_DEPS"] = "~nosuchuserzz/deps.toml"
    _table(c.aelf("status", over=over, cwd=repo))


def _table(r: Any) -> None:
    assert r.returncode == 0, f"aelf status exited {r.returncode}: {r.stderr[-2000:]}"
    assert "Traceback" not in r.stderr, f"traceback on stderr: {r.stderr[-600:]}"
    s.parse_status(r.stdout, r.stderr, r.returncode).group.row("H01")


@pytest.mark.stage0_case("S0-01")
@pytest.mark.parametrize("cwd", ["deleted", "unreadable"])
def test_s0_01_working_folder_status_cant_read_still_prints(
    run: s.RunFolder, cwd: str
) -> None:
    c = run.case(f"s0_st_cwd_{cwd}").seeded()
    _fired(c)
    if cwd == "deleted":
        gone = c.dir / "gone"
        gone.mkdir()
        # The shell removes its own working folder, then runs status in it.
        script = 'rmdir "$PWD" && exec "$0" status'
        r = c.run_cmd(["/bin/sh", "-c", script, str(s.BIN / "aelf")], cwd=gone)
        s.setup_ok(not gone.exists(), "the working folder was removed")
    else:
        log = c.dir / "cwd.log"
        over = {
            "PYTHONPATH": str(s.SHIM),
            "S0_GETCWD_FAULT": "1",
            "S0_CALL_LOG": str(log),
        }
        r = c.aelf("status", over=over)
        s.setup_ok(log.exists(), "the shim's getcwd fault was reached")
    _table(r)
