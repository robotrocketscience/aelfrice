"""Stage 0 check S0-17 at the counter guards: counting never changes a command.

The test shim's named faults (S0_RAISE, S0_RAISE_ONCE, S0_TAG_FAULT) reach
code the counter-module fault can't: `MemoryStore.peer_deps`, which L15's
peer check calls only to count, and the prompt hook's step-tag map or its
block-level set. With one raising, `aelf search`, `aelf reason`, `aelf
graph`, `aelf export-canvas`, and the prompt hook exit, print, and write
stderr exactly as a run with no fault does. A
search whose first command-run begin fails begins no second run.

The run handover is checked on one process that begins a hook run and
then a helper run, as the counter module's begin functions allow. No
console script begins two runs in one process, so a short driver calls
the module's own begin functions in the build's Python. The new run's
`counter_ms` leaves out the time spent finishing the previous run; the
previous run's last flush spends the previous run's lock-wait budget, so
the new run keeps its whole budget; and a previous run whose `finish`
raises doesn't stop the new run from writing its lines. That previous
run is no longer the current run even when the new run's begin then
fails, so a later counted event writes no line through it.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import _s0 as s  # pyright: ignore[reportMissingImports]
import _scen as sc  # pyright: ignore[reportMissingImports]
import pytest

pytestmark = pytest.mark.timeout(900)

Out = tuple[int, str, str]

DRIVER = r"""
import fcntl, json, os, sys, threading, time
from pathlib import Path
t0 = time.perf_counter()
from aelfrice import feature_counters as fc

mode, store = sys.argv[1], sys.argv[2]
holds = [float(x) for x in sys.argv[3:]]
lock = str(fc.counters_log_path(store)) + ".lock"


def hold(seconds):
    # flock on a second open of the lock file excludes this process's
    # own counter code; a timer thread lets go after `seconds`.
    fd = os.open(lock, os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX)

    def release():
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    threading.Timer(seconds, release).start()


out = {}
hook = fc.begin_hook_run("K03", started=t0, store_path=store)
with hook.batched():
    hook.ran("H02")
    if holds:
        hold(holds[0])
    started = time.perf_counter()
    if mode == "finish_raises":
        from aelfrice import feature_sites

        feature_sites.helper_finished(
            "HELPER_SIDECAR_WARM", "B05", Path(store), started=started, outcome=mode
        )
    else:
        helper = fc.begin_helper_run(
            fc.HELPER_SIDECAR_WARM, started=started, store_path=store
        )
        out["begin_ms"] = (time.perf_counter() - started) * 1000.0
        if len(holds) > 1:
            hold(holds[1])
        helper.finished("B05", outcome=mode)
        helper.finish()
print(json.dumps(out))
"""


def _drive(
    c: s.Case, mode: str, *holds: float, over: dict[str, str] | None = None
) -> dict[str, Any]:
    """Run the driver on c's store; its stdout as JSON."""
    r = c.run_cmd(
        [str(s.BIN / "python"), "-c", DRIVER, mode, str(c.db), *map(str, holds)],
        over=over,
    )
    s.setup_ok(r.returncode == 0, f"driver exits 0: {r.stderr[-600:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def _b05(c: s.Case, outcome: str) -> list[dict[str, Any]]:
    return [
        ln
        for ln in s.counter_lines(c.store_dir, "B05", "finished")
        if ln.get("outcome") == outcome
    ]


def _calls(log: Path) -> list[str]:
    return log.read_text(encoding="utf-8").splitlines() if log.exists() else []


@pytest.mark.stage0_case("S0-20")
def test_s0_20_new_run_counter_ms_leaves_out_the_previous_finish(
    run: s.RunFolder,
) -> None:
    c = run.case("s0_g_handover_ms").seeded()
    timing = c.dir / "timing.jsonl"
    hold_ms = 600.0
    out = _drive(
        c,
        "handover_ms",
        hold_ms / 1000.0,
        over={"AELFRICE_COUNTERS_TIMING": str(timing)},
    )
    s.setup_ok(
        out["begin_ms"] >= hold_ms * 0.8,
        f"the helper's begin waited on the held flush: {out['begin_ms']:.1f} ms",
    )
    s.setup_ok(
        len(s.counter_lines(c.store_dir, "H02", "ran")) == 1,
        "the hook run's flush wrote its H02 line once the hold ended",
    )
    rows = [r for r in s.jsonl(timing) if r.get("hook") == "sidecar_warm"]
    s.setup_ok(len(rows) == 1, f"one helper timing line: {s.jsonl(timing)}")
    ms = rows[0]["counter_ms"]
    assert ms < hold_ms / 2, (
        f"the helper run's counter_ms is {ms} ms; finishing the previous run "
        f"waited {out['begin_ms']:.1f} ms of that on a held lock"
    )


@pytest.mark.stage0_case("S0-20")
def test_s0_20_new_run_keeps_its_whole_lock_budget(run: s.RunFolder) -> None:
    c = run.case("s0_g_budget").seeded()
    # The first hold uses 0.45 s of the 1 s budget finishing the hook run.
    # The second, 0.75 s, fits only in a budget that starts whole.
    out = _drive(c, "budget", 0.45, 0.75)
    s.setup_ok(
        out["begin_ms"] >= 450 * 0.8,
        f"the helper's begin waited on the held flush: {out['begin_ms']:.1f} ms",
    )
    h02 = s.counter_lines(c.store_dir, "H02", "ran")
    assert len(h02) == 1, f"the hook run's buffered H02 line: {len(h02)} written"
    assert len(_b05(c, "budget")) == 1, (
        "the helper run's B05 line was dropped: its lock wait ran out early, "
        "so the hook run's last flush spent the helper's budget"
    )


@pytest.mark.stage0_case("S0-17")
def test_s0_17_previous_finish_raising_doesnt_stop_the_next_run(
    run: s.RunFolder,
) -> None:
    c = run.case("s0_g_finish_raises").seeded()
    log = c.dir / "calls.log"
    over = {
        "PYTHONPATH": str(s.SHIM),
        "S0_RAISE_ONCE": "aelfrice.feature_counters:CounterRun.finish",
        "S0_CALL_LOG": str(log),
    }
    _drive(c, "finish_raises", over=over)
    s.setup_ok(_calls(log), "the shim's finish fault was reached")
    assert len(_b05(c, "finish_raises")) == 1, (
        "the helper run wrote no B05 line after the hook run's finish raised"
    )


# A hook run whose finish raises, then a helper run whose begin raises
# after finishing it; then a counted event for one of the hook run's rows
# (B06), through `feature_sites.record` as shipped callers count. Mode
# `live` skips both faults and counts through the live hook run.
STALE_DRIVER = r"""
import json, sys, time
from aelfrice import feature_counters as fc, feature_sites as fs

mode, store = sys.argv[1], sys.argv[2]
fc.begin_hook_run("K03", started=time.perf_counter(), store_path=store)
out = {}
if mode == "stale":
    finish, calls = fc.CounterRun.finish, []

    def finish_once(self):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("driver fault: finish")
        return finish(self)

    def reset_fails():
        raise RuntimeError("driver fault: budget reset")

    fc.CounterRun.finish = finish_once
    reset = fc._reset_lock_budget
    fc._reset_lock_budget = reset_fails
    try:
        fc.begin_helper_run(
            fc.HELPER_SIDECAR_WARM, started=time.perf_counter(), store_path=store
        )
        out["began"] = True
    except RuntimeError:
        out["began"] = False
    fc._reset_lock_budget = reset
    out["finish_calls"] = len(calls)
out["recorded"] = fs.record("B06")
print(json.dumps(out))
"""


def _stale_drive(c: s.Case, mode: str) -> dict[str, Any]:
    r = c.run_cmd([str(s.BIN / "python"), "-c", STALE_DRIVER, mode, str(c.db)])
    s.setup_ok(r.returncode == 0, f"driver exits 0: {r.stderr[-600:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


@pytest.mark.stage0_case("S0-17")
def test_s0_17_previous_run_is_cleared_when_the_next_begin_fails(
    run: s.RunFolder,
) -> None:
    live = run.case("s0_g_stale_live").seeded()
    _stale_drive(live, "live")
    s.setup_ok(
        len(s.counter_lines(live.store_dir, "B06", "ran")) == 1,
        "a B06 event counted through the live hook run writes one line",
    )
    c = run.case("s0_g_stale").seeded()
    out = _stale_drive(c, "stale")
    s.setup_ok(
        out["began"] is False and out["finish_calls"] >= 1,
        f"the hook run's finish raised and the helper's begin failed: {out}",
    )
    b06 = s.counter_lines(c.store_dir, "B06", "ran")
    assert not b06, (
        f"{len(b06)} B06 line(s) written through the hook run after its "
        "finish raised and the next begin failed"
    )


def _arm(
    run: s.RunFolder,
    seed: s.Case,
    name: str,
    go: Callable[[s.Case, dict[str, str]], Any],
    fault: dict[str, str] | None,
) -> tuple[Out, list[str], s.Case]:
    c = run.case(name)
    s.copy_store(seed, c)
    log = c.dir / "calls.log"
    over = {"PYTHONPATH": str(s.SHIM)}
    if fault:
        over.update(fault, S0_CALL_LOG=str(log))
    r = go(c, over)
    c.wait_no_cwd_procs()
    out = (
        r.returncode,
        r.stdout.replace(str(c.dir), "<case>"),
        r.stderr.replace(str(c.dir), "<case>"),
    )
    return out, _calls(log), c


def _same_as_no_fault(
    run: s.RunFolder,
    name: str,
    go: Callable[[s.Case, dict[str, str]], Any],
    fault: dict[str, str],
    reached: Callable[[list[str]], bool],
) -> None:
    seed = run.case(f"{name}_seed").seeded()
    refs = [_arm(run, seed, f"{name}_ref{i}", go, None)[0] for i in range(2)]
    if refs[0] != refs[1]:
        pytest.fail(f"case void: {name} isn't deterministic with no fault")
    got, calls, _ = _arm(run, seed, f"{name}_fault", go, fault)
    s.setup_ok(reached(calls), f"the shim's fault was reached: {calls}")
    ref = refs[0]
    diffs: list[str] = []
    if got[0] != ref[0]:
        diffs.append(f"exit {got[0]}, no-fault exit {ref[0]}")
    if got[1] != ref[1]:
        diffs.append("stdout differs")
    if got[2] != ref[2]:
        diffs.append(f"stderr differs: {got[2][-400:]!r}")
    assert not diffs, f"{name}: {diffs}"


def _peer_command(command: str) -> Callable[[s.Case, dict[str, str]], Any]:
    def go(c: s.Case, over: dict[str, str]) -> Any:
        # A reachable peer is what makes the command call the peer check (L15).
        pe = sc.peer_env(sc.peer_store(c))
        return c.aelf(command, "migration check", over={**pe, **over})

    return go


_search = _peer_command("search")


@pytest.mark.stage0_case("S0-17")
@pytest.mark.parametrize("command", ["search", "reason", "graph", "export-canvas"])
def test_s0_17_peer_deps_fault_changes_no_peer_command_output(
    run: s.RunFolder, command: str
) -> None:
    _same_as_no_fault(
        run,
        f"s0_g_peerdeps_{command.replace('-', '_')}",
        _peer_command(command),
        {"S0_RAISE": "aelfrice.store:MemoryStore.peer_deps"},
        lambda calls: bool(calls),
    )


class _Both:
    """Two prompt-hook fires as one result: exit codes, stdouts, stderrs."""

    def __init__(self, runs: list[Any]) -> None:
        self.returncode = tuple(r.returncode for r in runs)
        self.stdout = "\n--\n".join(r.stdout for r in runs)
        self.stderr = "\n--\n".join(r.stderr for r in runs)


def _scoped_prompts(c: s.Case, over: dict[str, str]) -> _Both:
    # The session's scope-out drops the postgres note from the next block,
    # so that fire reaches the block-level set (A03) as well as the tag map.
    runs = [
        c.fire(
            "aelf-hook",
            "UserPromptSubmit",
            text,
            sid="s17g",
            prompt_id=f"s17g-{i}",
            over=over,
        )
        for i, text in enumerate(
            ("/aelf:scope-out postgres", "which database lives in postgres")
        )
    ]
    return _Both(runs)


@pytest.mark.stage0_case("S0-17")
@pytest.mark.parametrize(
    ("fault", "reach"),
    [("map", "tag map"), ("block", "block set")],
    ids=["map", "block"],
)
def test_s0_17_tag_faults_change_no_prompt_hook_output(
    run: s.RunFolder, fault: str, reach: str
) -> None:
    _same_as_no_fault(
        run,
        f"s0_g_tags_{fault}",
        _scoped_prompts,
        {"S0_TAG_FAULT": fault},
        lambda calls: reach in calls,
    )


@pytest.mark.stage0_case("S0-17")
def test_s0_17_failed_command_begin_isnt_tried_again(run: s.RunFolder) -> None:
    seed = run.case("s0_g_begin1_seed").seeded()
    ref, _, ref_case = _arm(run, seed, "s0_g_begin1_ref", _search, None)
    s.setup_ok(ref[0] == 0, f"search exits 0: {ref[2][-400:]}")
    s.setup_ok(
        s.counter_lines(ref_case.store_dir, "L15", "delivered"),
        "with no fault, search writes an L15 delivered line",
    )
    _, calls, _ = _arm(
        run,
        seed,
        "s0_g_begin1_fault",
        _search,
        {"S0_RAISE_ONCE": "aelfrice.feature_counters:begin_command_run"},
    )
    begins = [ln for ln in calls if ln.endswith(":begin_command_run")]
    assert len(begins) == 1, (
        f"search began {len(begins)} command runs after the first begin failed"
    )
