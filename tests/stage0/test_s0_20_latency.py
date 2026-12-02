"""Stage 0 check S0-20: the latency profile's structural parts.

The timed batches, J's 60 first calls, T's
projected weeks, and the first-delivery split run on the real store copies,
which this pass may not open; those parts fail here as setups that can't
run. The parts that need no real copy
run on temp stores: NOWRITE per stage, the helper timing lines, the import
part, J's marker rule, (e)'s precondition, (f), and (g).

Timing hand-off file: `AELFRICE_COUNTERS_TIMING`, one JSON line per call
with `hook`, `pid`, `ts`, `counter_ms`, `join_ms`, and `trim_ms`.
"""

from __future__ import annotations

import fcntl
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import _s0 as s  # pyright: ignore[reportMissingImports]
import _scen as sc  # pyright: ignore[reportMissingImports]
import pytest

pytestmark = pytest.mark.timeout(1500)

STAGES = [f"K{i:02d}" for i in range(1, 11)]
HELPERS = ("sidecar_warm", "core_gate_background", "ingest-transcript")
HELPER_FINISHED = {
    "sidecar_warm": "B05",
    "core_gate_background": "B02",
    "ingest-transcript": "B01",
}
COUNTER_MOD = "aelfrice.feature_counters"


def _timing(c: s.Case) -> Path:
    return c.dir / "timing.jsonl"


def _on_fire(c: s.Case, stage: str, n: int = 0, **kw: Any) -> Any:
    over = {
        **sc.STAGE_ENV.get(stage, {}),
        "AELFRICE_COUNTERS_TIMING": str(_timing(c)),
        **kw.pop("over", {}),
    }
    return sc.stage_fire(c, stage, n, over=over, **kw)


def _hook_lines(c: s.Case, stage: str, start: int) -> int:
    """Timing lines after line `start` written by the stage's hook, not its helpers."""
    rows = s.jsonl(_timing(c))[start:]
    return sum(1 for r in rows if r.get("hook") == s.STAGE_BIN[stage])


def _nowrite(c: s.Case, stage: str, before_lines: int, before_timing: int) -> list[str]:
    out = []
    lines = [
        ln
        for ln in s.counter_lines(c.store_dir)[before_lines:]
        if ln.get("feature") in s.STAGE_ROWS[stage]
    ]
    if not lines:
        out.append(f"NOWRITE {stage} counters line")
    if _hook_lines(c, stage, before_timing) != 1:
        out.append(f"NOWRITE {stage} timing line")
    return out


@pytest.mark.stage0_case("S0-20")
@pytest.mark.parametrize("stage", STAGES)
def test_s0_20_on_arm_calls_write_both_lines(run: s.RunFolder, stage: str) -> None:
    c = run.case(f"s0_20nw_{stage.lower()}").seeded()
    misses: list[str] = []
    for n in range(3):
        b0, t0 = len(s.counter_lines(c.store_dir)), len(s.jsonl(_timing(c)))
        _on_fire(c, stage, n, sid=f"nw{n}")
        misses += _nowrite(c, stage, b0, t0)
    assert not misses, misses
    for row in s.jsonl(_timing(c)):
        for key in ("hook", "pid", "ts", "counter_ms", "join_ms", "trim_ms"):
            assert key in row, f"timing line lacks {key}: {row}"


@pytest.mark.stage0_case("S0-20")
def test_s0_20_helper_timing_lines(run: s.RunFolder) -> None:
    c = run.case("s0_20help").seeded()
    c.write_claude_stub('{"labels": []}')
    timing = {"AELFRICE_COUNTERS_TIMING": str(_timing(c))}
    c.fire("aelf-session-start-hook", "SessionStart", sid="h1", over=timing)
    sid = "h2"
    sc.b02_candidate(c, sid, 0)
    c.fire(
        "aelf-stop-hook",
        "Stop",
        "done",
        sid=sid,
        over={**timing, "AELFRICE_CORE_GATE_BACKGROUND": "1", "AELF_SESSION_ID": sid},
    )
    sc.logger_turn(c, "h3", 0, over={**timing, "AELFRICE_INGEST_STOP_FLUSH_TURNS": "1"})
    c.wait_no_cwd_procs(limit=120)
    hooks = [str(r.get("hook")) for r in s.jsonl(_timing(c))]
    missing = [f"NOWRITE {h}" for h in HELPERS if h not in hooks]
    # S0-20: every K11 on-arm call also writes a counters line carrying a K11
    # feature ID: each helper's own `finished` line.
    finished = {
        str(ln.get("feature"))
        for ln in s.counter_lines(c.store_dir, event="finished")
    }
    missing += [
        f"NOWRITE {h} counters line"
        for h, row in HELPER_FINISHED.items()
        if row not in finished
    ]
    assert not missing, (missing, hooks)


def _drop_tag(kw: dict[str, Any]) -> bool:
    kw.pop("tag", None)
    return True


IMPORT_PAYLOADS = {
    "K02": lambda c, kw: c.fire(
        "aelf-transcript-logger",
        "UserPromptSubmit",
        f"turn about the deploy step{kw.pop('tag', '')}",
        sid="i2",
        **kw,
    ),
    "K05": lambda c, kw: (
        _drop_tag(kw)
        and c.fire(
            "aelf-search-tool-hook", "PreToolUse:Bash", "cat notes.txt", sid="i5", **kw
        )
    ),
    "K06": lambda c, kw: (
        _drop_tag(kw)
        and c.fire("aelf-agent-context-hook", "PreToolUse:Bash", "ls", sid="i6", **kw)
    ),
    "K07": lambda c, kw: (
        _drop_tag(kw)
        and c.fire("aelf-pre-issue-hook", "PreToolUse:Bash", "ls -la", sid="i7", **kw)
    ),
    "K08": lambda c, kw: (
        _drop_tag(kw)
        and c.fire(
            "aelf-claude-memory-mirror",
            "PostToolUse:Write",
            "x",
            sid="i8",
            payload_extra={"file_path": str(c.work / "other.md")},
            **kw,
        )
    ),
}
RAN_ROW = {"K02": "H04", "K05": "H07"}


def _imports(stderr: str) -> set[str]:
    mods = set()
    for ln in stderr.splitlines():
        if ln.startswith("import time:") and "|" in ln:
            mods.add(ln.rsplit("|", 1)[1].strip())
    return mods


@pytest.mark.stage0_main
@pytest.mark.stage0_case("S0-20")
@pytest.mark.parametrize("stage", sorted(IMPORT_PAYLOADS))
def test_s0_20_import_part(run: s.RunFolder, stage: str) -> None:
    c = run.case(f"s0_20imp_{stage.lower()}").seeded()
    real = s.BIN
    try:
        s.BIN = s.main_bin()
        # Distinct K02 text keeps the build's fire out of the logger's
        # 2-second repeat window.
        m = IMPORT_PAYLOADS[stage](
            c, {"over": {"PYTHONPROFILEIMPORTTIME": "1"}, "tag": " (main's fire)"}
        )
    finally:
        s.BIN = real
    main_mods = _imports(m.stderr)
    s.setup_ok(main_mods, f"{stage}: -X importtime printed an import list")
    s.setup_ok(
        not {"aelfrice.session_ring", "aelfrice.db_paths"} & main_mods,
        f"{stage}: main imports neither module",
    )
    b0 = len(s.counter_lines(c.store_dir))
    r = IMPORT_PAYLOADS[stage](c, {"over": {"PYTHONPROFILEIMPORTTIME": "1"}})
    got = _imports(r.stderr) & {"aelfrice.session_ring", "aelfrice.db_paths"}
    assert not got, f"{stage} imports {got}"
    if stage in RAN_ROW:
        new = [
            ln
            for ln in s.counter_lines(c.store_dir)[b0:]
            if ln.get("feature") == RAN_ROW[stage] and ln.get("event") == "ran"
        ]
        assert new, f"{stage}: no {RAN_ROW[stage]} ran line"


@pytest.mark.stage0_case("S0-20")
@pytest.mark.parametrize("stage", STAGES)
def test_s0_20_j_marker_has_join_ms(run: s.RunFolder, stage: str) -> None:
    c = run.case(f"s0_20j_{stage.lower()}").seeded()
    marker = c.store_dir / "feature_counters.joined"
    s.setup_ok(not marker.exists(), "no join marker before the first call")
    _on_fire(c, stage, 0, sid="j0")
    row = s.hook_timing_row(_timing(c), stage)
    joined = marker.exists()
    # A stage whose first calls never make the marker appear
    # has J = 0; the harness reports which stages joined.
    report = os.environ.get("AELF_S0_JOIN_REPORT")
    if report:
        with open(report, "a") as fh:
            fh.write(f"{stage} joined={joined} join_ms={row.get('join_ms')}\n")
    print(f"J: {stage} joined={joined}")
    if joined:
        assert row.get("join_ms") is not None, (
            f"{stage}: marker appeared with join_ms null"
        )


@pytest.mark.stage0_case("S0-20")
@pytest.mark.parametrize("stage", STAGES)
def test_s0_20_t_trim_call_reports_trim_ms(run: s.RunFolder, stage: str) -> None:
    c = run.case(f"s0_20t_{stage.lower()}").seeded()
    c.ups(f"{s.QUERY} old", shift_days=-8)
    s.wait_next_utc_second()
    _on_fire(c, stage, 0, sid="t0")
    row = s.hook_timing_row(_timing(c), stage)
    assert row.get("trim_ms") is not None, (
        f"{stage}: the day's first call reported no trim_ms"
    )
    assert s.utc_date_days_ago(8) not in [
        s.ts_date(x.get("ts")) for x in s.counter_lines(c.store_dir)
    ]


@pytest.mark.stage0_case("S0-20")
def test_s0_20_e_no_store_path_precondition_and_lines(run: s.RunFolder) -> None:
    c = run.case("s0_20e")
    repo = run.git_dir("s0_20e_repo")
    c.git_init(repo)
    c.onboard(cwd=repo, unset=("AELFRICE_DB",))
    r = c.aelf("status", cwd=repo, unset=("AELFRICE_DB",))
    store = next(
        (ln[7:].strip() for ln in r.stdout.splitlines() if ln.startswith("store: ")), ""
    )
    s.setup_ok(
        re.search(r"^store rule: +git\b", r.stdout, re.MULTILINE)
        and Path(store).exists(),
        f"status names the store by rule git: {store}",
    )
    misses = []
    for stage in ("K02", "K05", "K06", "K07", "K08"):
        t0 = len(s.jsonl(_timing(c)))
        _on_fire(c, stage, 0, sid=f"e{stage}", cwd=repo, unset=("AELFRICE_DB",))
        if _hook_lines(c, stage, t0) != 1:
            misses.append(f"NOWRITE {stage}")
    assert not misses, misses


def _fire_in_thread(
    c: s.Case, stage: str, over: dict[str, str]
) -> tuple[threading.Thread, dict[str, Any]]:
    box: dict[str, Any] = {}

    def go() -> None:
        box["r"] = _on_fire(c, stage, 0, sid="f0", over=over)

    t = threading.Thread(target=go, daemon=True)
    t.start()
    return t, box


def _child_has(path: Path) -> bool:
    """A child of this test, the fired hook, has `path` open.

    This test holds the file open itself, and a detached helper from an
    earlier call can have it open too; neither one's parent is this test.
    """
    r = subprocess.run(
        ["/usr/sbin/lsof", "-F", "pR", str(path)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    return f"R{os.getpid()}" in r.stdout.split()


@pytest.mark.stage0_case("S0-20")
@pytest.mark.parametrize("stage", STAGES)
def test_s0_20_f_lock_hold_counts_in_counter_ms(run: s.RunFolder, stage: str) -> None:
    c = run.case(f"s0_20f_{stage.lower()}").seeded()
    _on_fire(c, stage, 9, sid="pre")
    lock = c.store_dir / "feature_counters.jsonl.lock"
    assert lock.exists(), "the lock file exists before the hold (build output)"
    t0 = len(s.jsonl(_timing(c)))
    with lock.open("a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        t, box = _fire_in_thread(c, stage, {})
        deadline = time.monotonic() + 30
        while not _child_has(lock) and t.is_alive():
            assert time.monotonic() < deadline, (
                f"{stage}: the hook never opened the lock"
            )
            time.sleep(0.01)
        reached = t.is_alive()
        time.sleep(0.02)
        fcntl.flock(fh, fcntl.LOCK_UN)
    t.join(timeout=120)
    s.setup_ok("r" in box, "the fired run finished")
    assert reached, f"{stage}: the hook exited without waiting on the counters lock"
    row = s.hook_timing_row(_timing(c), stage, t0)
    assert float(row.get("counter_ms") or 0) >= 20, f"{stage}: counter_ms {row}"


@pytest.mark.stage0_case("S0-20")
@pytest.mark.parametrize("stage", STAGES)
def test_s0_20_g_load_delay_counts_in_counter_ms(run: s.RunFolder, stage: str) -> None:
    c = run.case(f"s0_20g_{stage.lower()}").seeded()
    r = _on_fire(c, stage, 0, sid="g0", over={"PYTHONPROFILEIMPORTTIME": "1"})
    s.setup_ok(r is not None, "fired")
    assert COUNTER_MOD in _imports(r.stderr), (
        f"{stage}: no import of {COUNTER_MOD} without the shim"
    )
    t0 = len(s.jsonl(_timing(c)))
    _on_fire(
        c,
        stage,
        1,
        sid="g1",
        over={
            "PYTHONPATH": str(s.SHIM),
            "R16_DELAY_MODULE": COUNTER_MOD,
            "R16_DELAY_MS": "20",
        },
    )
    row = s.hook_timing_row(_timing(c), stage, t0)
    assert float(row.get("counter_ms") or 0) >= 20, f"{stage}: counter_ms {row}"


REAL_COPY_PARTS = [
    "timed batches: M2 with its interval, J, T, P_off, P_on per stage per store copy",
    "first-delivery part: M2 split for K03 and K05",
    "J: 60 first calls per stage per store copy",
    # K10's T is reported with no limit.
    "T: 60 trim calls on each copy's projected week, K10's reported with no limit",
    # The census lists each copy's transcripts and
    # the main session replaces or drops a copy without them before the timing plan is locked.
    "inputs: K01 and K02 prompts from each copy's transcripts, copies without them swapped or dropped at the census",
]


@pytest.mark.stage0_harness("the real store copies")
@pytest.mark.stage0_case("S0-20")
@pytest.mark.parametrize("part", REAL_COPY_PARTS)
def test_s0_20_real_store_copy_parts(part: str) -> None:
    pytest.fail(
        f"setup can't run: {part} needs the real store copies, which this pass may not open"
    )
