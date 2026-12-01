"""Stage 0 S0-20 follow-up: a held counters lock can't stall a hook.

Every counters lock wait is
bounded at 1 second; when the wait runs out, the run skips that counter
work (line flush, join, or trim) and the hook carries on with its normal
output and exit code. The logger reads the print-mode setting only where
main a1087964a did.

The lock is held the way S0-20(f) holds it: this process takes `flock` on
the lock file and the hook fires from a thread. The hold ends when the
fired run exits or when the hold time runs out. Main's stdout and exit
code come from main's binaries (`AELF_S0_MAIN_BIN`) on a copy of the store
made just before the held fire.

Limit and hold: a 2 s limit and a 3 s hold assume an unheld run
of about 0.5 s. Each case times the tree's own unheld run on another copy
of the store (`base`); the limit is the larger of 2 s and base + 1.5 s
(the 1 s bound plus 0.5 s), and the hold lasts 1 s past the limit, so a
run that waits out the hold always lands past the limit.
"""

from __future__ import annotations

import fcntl
import importlib.util
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import _s0 as s  # pyright: ignore[reportMissingImports]
import _scen as sc  # pyright: ignore[reportMissingImports]
import pytest

pytestmark = pytest.mark.timeout(900)

LIMIT_S = 2.0
BOUND_S = 1.0
SLACK_S = 0.5
NAMED = ("K01", "K02", "K10")
"""The prompt hook, the transcript logger, and the post-commit hook."""
JOINERS = ("K05", "K06", "K08")
"""The other stages whose hook joins the store list (`join_store` sites)."""
MALFORMED_TOML = "[feature_counters\nk02 = = yes\n[print_mode\n"


def _tree_counts() -> bool:
    """True when the tree under test ships the counters (not main)."""
    return importlib.util.find_spec("aelfrice.feature_counters") is not None


def _fire(c: s.Case, stage: str, n: int, sid: str, **kw: Any) -> Any:
    over = {**sc.STAGE_ENV.get(stage, {}), **kw.pop("over", {})}
    return sc.stage_fire(c, stage, n, sid=sid, over=over, **kw)


def _timed(c: s.Case, stage: str, n: int, sid: str) -> dict[str, Any]:
    t0 = time.monotonic()
    r = _fire(c, stage, n, sid)
    return {"r": r, "elapsed": time.monotonic() - t0}


def _main_fire(c: s.Case, stage: str, n: int, sid: str) -> dict[str, Any]:
    """Main's run of the same fire, with no lock held: `r` and `elapsed`."""
    real = s.BIN
    try:
        s.BIN = s.main_bin()  # fire() and stage_fire() build argv from s.BIN
        return _timed(c, stage, n, sid)
    finally:
        s.BIN = real


def _held_fire(
    c: s.Case, stage: str, lock: Path, n: int, sid: str, hold: float
) -> dict[str, Any]:
    """Fire `stage` while this process holds `lock`, for up to `hold` s."""
    lock.parent.mkdir(parents=True, exist_ok=True)
    box: dict[str, Any] = {}

    def go() -> None:
        box.update(_timed(c, stage, n, sid))

    with lock.open("a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        t = threading.Thread(target=go, daemon=True)
        t.start()
        # Waits on the run's exit; the hold ends at `hold` either way.
        t.join(timeout=hold)
        fcntl.flock(fh, fcntl.LOCK_UN)
    t.join(timeout=s.CMD_TIMEOUT)
    s.setup_ok("r" in box, f"{stage}: the held fire finished")
    return box


def _held_vs_main(
    run: s.RunFolder, c: s.Case, stage: str, lock: Path, what: str
) -> None:
    """Copy c's store twice, time main and the tree unheld, then fire held on c."""
    m = run.case(f"{c.name}_main")
    b = run.case(f"{c.name}_base")
    s.copy_store(c, m)
    s.copy_store(c, b)
    main = _main_fire(m, stage, 1, "f0")
    base = _timed(b, stage, 1, "f0")
    s.setup_ok(
        base["r"].returncode == 0, f"{stage}: unheld run exit {base['r'].returncode}"
    )
    limit = max(LIMIT_S, base["elapsed"] + BOUND_S + SLACK_S)
    hold = limit + 1.0
    box = _held_fire(c, stage, lock, 1, "f0", hold)
    r, ref = box["r"], main["r"]
    assert box["elapsed"] < limit, (
        f"{stage}: with {what} held, the hook ran {box['elapsed']:.2f} s "
        f"(limit {limit:.2f} s, hold {hold:.2f} s, unheld {base['elapsed']:.2f} s)"
    )
    assert r.returncode == ref.returncode, (
        f"{stage}: exit {r.returncode}, main {ref.returncode}: {r.stderr}"
    )
    assert r.stdout == ref.stdout, f"{stage}: stdout differs from main's"


def _store_list_lines(c: s.Case) -> list[dict[str, Any]]:
    return s.jsonl(c.home / ".aelfrice" / "stores.jsonl")


@pytest.mark.stage0_main
@pytest.mark.stage0_case("S0-20")
@pytest.mark.parametrize("stage", NAMED)
def test_s0_20_counters_lock_hold_is_bounded(run: s.RunFolder, stage: str) -> None:
    c = run.case(f"s0_20lb_{stage.lower()}").seeded()
    # The day's trim and the join happen here, so the held fire meets the
    # counters lock only at its line flush.
    pre = _fire(c, stage, 9, "pre")
    s.setup_ok(pre.returncode == 0, f"{stage}: pre fire exit {pre.returncode}")
    lock = c.store_dir / "feature_counters.jsonl.lock"
    counts = _tree_counts()
    if counts:
        s.setup_ok(
            lock.exists() and s.counter_lines(c.store_dir),
            f"{stage}: the pre fire wrote counter lines and the lock file",
        )
    before = len(s.counter_lines(c.store_dir))
    _held_vs_main(run, c, stage, lock, "feature_counters.jsonl.lock")
    if counts:
        got = len(s.counter_lines(c.store_dir)) - before
        assert got == 0, (
            f"{stage}: the run wrote {got} counter lines after its wait ran out "
            "(a run skips the line flush when its wait runs out)"
        )


@pytest.mark.stage0_main
@pytest.mark.stage0_case("S0-20")
@pytest.mark.parametrize("stage", NAMED + JOINERS)
def test_s0_20_store_list_lock_hold_is_bounded(run: s.RunFolder, stage: str) -> None:
    c = run.case(f"s0_20sb_{stage.lower()}").seeded()
    # Main's pre fire warms the store without joining it, so the held fire
    # is the tree's first fire on this store and goes to join it.
    pre = _main_fire(c, stage, 9, "pre")["r"]
    s.setup_ok(pre.returncode == 0, f"{stage}: main pre fire exit {pre.returncode}")
    marker = c.store_dir / "feature_counters.joined"
    s.setup_ok(not marker.exists(), f"{stage}: the store isn't joined before the fire")
    lock = c.home / ".aelfrice" / "stores.jsonl.lock"
    _held_vs_main(run, c, stage, lock, "~/.aelfrice/stores.jsonl.lock")
    if _tree_counts():
        assert s.counter_lines(c.store_dir), (
            f"{stage}: the run wrote no counter lines (only the join is skipped)"
        )
        assert not _store_list_lines(c) and not marker.exists(), (
            f"{stage}: the run joined after its wait ran out "
            "(a run skips the join when its wait runs out)"
        )


def _other_pid_has(path: Path) -> bool:
    r = subprocess.run(
        ["/usr/sbin/lsof", "-t", str(path)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    return any(p.strip() and int(p) != os.getpid() for p in r.stdout.split())


@pytest.mark.stage0_case("S0-20")
@pytest.mark.parametrize("stage", ("K01", *JOINERS))
def test_s0_20_f_store_list_hold_counts_in_join_ms(
    run: s.RunFolder, stage: str
) -> None:
    """S0-20(f)'s 20 ms hold, on the store-list lock: the wait is in `join_ms`."""
    c = run.case(f"s0_20fj_{stage.lower()}").seeded()
    timing = c.dir / "timing.jsonl"
    lock = c.home / ".aelfrice" / "stores.jsonl.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    box: dict[str, Any] = {}

    def go() -> None:
        box["r"] = _fire(
            c, stage, 0, "fj", over={"AELFRICE_COUNTERS_TIMING": str(timing)}
        )

    with lock.open("a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        t = threading.Thread(target=go, daemon=True)
        t.start()
        deadline = time.monotonic() + 30
        while not _other_pid_has(lock) and t.is_alive():
            assert time.monotonic() < deadline, (
                f"{stage}: the hook never opened the lock"
            )
            time.sleep(0.01)
        reached = t.is_alive()
        time.sleep(0.02)
        fcntl.flock(fh, fcntl.LOCK_UN)
    t.join(timeout=s.CMD_TIMEOUT)
    s.setup_ok("r" in box, f"{stage}: the fired run finished")
    assert reached, f"{stage}: the hook exited without waiting on the store-list lock"
    row = s.hook_timing_row(timing, stage)
    assert float(row.get("join_ms") or 0) >= 20, f"{stage}: join_ms {row}"


@pytest.mark.stage0_main
@pytest.mark.stage0_case("S0-20")
def test_s0_20_malformed_toml_leaves_logger_stderr_empty(run: s.RunFolder) -> None:
    c = run.case("s0_20toml").seeded()
    m = run.case("s0_20tomlm")
    s.copy_store(c, m)
    for case in (c, m):
        case.write_toml(MALFORMED_TOML)
    ref = _main_fire(m, "K02", 0, "tm")["r"]
    s.setup_ok(ref.stderr == "", f"main's logger stderr is empty: {ref.stderr!r}")
    r = _fire(c, "K02", 0, "tm")
    assert "CLAUDE_CODE_ENTRYPOINT" not in c.env(), "an interactive fire"
    assert r.returncode == ref.returncode, f"exit {r.returncode}, main {ref.returncode}"
    assert r.stderr == "", f"the logger printed on an interactive fire: {r.stderr!r}"
