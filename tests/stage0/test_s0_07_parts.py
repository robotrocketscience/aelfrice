"""Stage 0 check S0-07's named parts, and the S0-04 cases that need their own stores.

S0-07 (marker case, held and free phases, first
delivery, B05 outcome, ran-line order, B03's three cases, F02's cases) and
S0-04 (W04, P18, B04, F03, B07, and W04's switched-off cases).
Several setups are new here and were never run on main.
"""

from __future__ import annotations

import json
from pathlib import Path

import _s0 as s  # pyright: ignore[reportMissingImports]
import _scen as sc  # pyright: ignore[reportMissingImports]
import pytest

pytestmark = pytest.mark.timeout(1200)

FLUSH = {"AELFRICE_INGEST_STOP_FLUSH_TURNS": "1"}


def _transcript_rows(c: s.Case) -> int:
    return int(
        s.db_query(
            c.db, "select count(*) from ingest_log where source_kind = 'transcript'"
        )[0][0]
    )


def _ingest_lines(path: Path, n: int) -> None:
    lines = []
    for i in range(n):
        lines.append(
            json.dumps(
                {
                    "role": "user",
                    "text": f"turn {i} asks about the deploy rsync step",
                    "session_id": "arch",
                }
            )
        )
        lines.append(
            json.dumps(
                {
                    "role": "assistant",
                    "text": f"turn {i} answer about the deploy rsync step",
                    "session_id": "arch",
                }
            )
        )
    path.write_text("\n".join(lines) + "\n")


@pytest.mark.stage0_case("S0-07")
def test_s0_07_marker_case_command_ingest_writes_no_counter_line(
    run: s.RunFolder,
) -> None:
    c = run.case("s0_07mark").seeded()
    for n in range(2):
        sc.logger_turn(c, "mk1", n)
    turns = c.tx / "turns.jsonl"
    s.setup_ok(turns.exists(), "the logger wrote a turn log to ingest")
    before = _transcript_rows(c)
    r = c.aelf("ingest-transcript", str(turns))
    s.setup_ok(
        r.returncode == 0 and _transcript_rows(c) > before,
        f"aelf ingest-transcript ingested turns: {r.stderr[-200:]}",
    )
    helper_rows = ("W01", "W02", "W03", "B01")
    assert not [
        ln for ln in s.counter_lines(c.store_dir) if ln.get("feature") in helper_rows
    ], "command run wrote helper lines"
    g = c.status().group
    for rid in ("W01", "W02", "W03"):
        assert g.cell(rid, "ran") == "never fired", f"{rid} after a command-only ingest"


def _held_stubs(c: s.Case, release: Path) -> Path:
    """`claude` and `aelf` stubs that wait for `release`."""
    c.write_claude_stub('{"labels": []}', hold_file=release)
    log = c.dir / "aelf_wrapper.log"
    real = s.BIN / "aelf"
    body = (
        f'#!/bin/sh\necho "$@" >> "{log}"\n'
        f'i=0; while [ ! -e "{release}" ] && [ $i -lt 600 ]; do sleep 0.1; i=$((i+1)); done\n'
        f'exec "{real}" "$@"\n'
    )
    (c.stub / "aelf").write_text(body)
    (c.stub / "aelf").chmod(0o755)
    return log


def _helper_fires(c: s.Case, k: int) -> None:
    """k logger Stop flushes (B01) and k Stop fires with the core-gate child on (B02)."""
    for n in range(k):
        sid = f"hp{n}"
        sc.b02_candidate(c, sid, n)
        sc.logger_turn(c, sid, n, over=FLUSH)
        r = c.fire(
            "aelf-stop-hook",
            "Stop",
            f"done {n}",
            sid=sid,
            over={"AELFRICE_CORE_GATE_BACKGROUND": "1", "AELF_SESSION_ID": sid},
        )
        s.setup_ok(r.returncode == 0, "Stop with the core-gate child on exits 0")


@pytest.mark.stage0_case("S0-07")
def test_s0_07_held_phase_b01_b02_finished_zero_while_running(run: s.RunFolder) -> None:
    c = run.case("s0_07held").seeded()
    release = c.dir / "release"
    wrapper_log = _held_stubs(c, release)
    k = 2
    _helper_fires(c, k)
    held = c.status()
    s.setup_ok(
        wrapper_log.exists(),
        "the logger started its ingest helper through the held aelf wrapper",
    )
    s.setup_ok(
        (c.dir / "claude.log").exists(),
        "the core-gate child called the held claude stub",
    )
    s.setup_ok(
        not (c.store_dir / "core_gate_background.jsonl").exists(),
        "B02's record doesn't exist while held",
    )
    release.write_text("go\n")
    c.wait_no_cwd_procs(limit=120)
    s.setup_ok(
        (c.store_dir / "core_gate_background.jsonl").exists(),
        "the released child wrote its record",
    )
    g = held.group
    for rid in ("B01", "B02"):
        s.assert_count(g.cell(rid, "ran"), k, f"{rid} ran while held")
        s.assert_count(g.cell(rid, "finished"), 0, f"{rid} finished while held")
    s.assert_count(
        g.cell("B02", "delivered"),
        0,
        "B02 delivered while its record is absent",
    )


@pytest.mark.stage0_case("S0-07")
def test_s0_07_free_phase_finished_equals_ran_then_log_missing(
    run: s.RunFolder,
) -> None:
    c = run.case("s0_07free").seeded()
    c.write_claude_stub('{"labels": []}')
    k = 2
    _helper_fires(c, k)
    r = c.fire("aelf-session-start-hook", "SessionStart", sid="fw1")
    s.setup_ok(r.returncode == 0, "SessionStart with the warm child on exits 0")
    first = c.status().group
    for rid in ("B01", "B02", "B05"):
        ran, fin = (
            s.count_of(first.cell(rid, "ran")),
            s.count_of(first.cell(rid, "finished")),
        )
        assert ran is not None and fin is not None and fin <= ran, (
            f"{rid} first read: finished {fin} > ran {ran}"
        )
    c.wait_no_cwd_procs(limit=120)
    s.setup_ok(
        _transcript_rows(c) > 0
        and (c.store_dir / "core_gate_background.jsonl").exists(),
        "B01 and B02 records exist",
    )
    s.setup_ok(
        s.audit_rows(c.store_dir, "sidecar_warm"), "B05's sidecar_warm row exists"
    )
    g = c.status().group
    for rid, want in (("B01", k), ("B02", k), ("B05", 1)):
        s.assert_count(g.cell(rid, "ran"), want, f"{rid} ran")
        s.assert_count(g.cell(rid, "finished"), want, f"{rid} finished after the wait")
    s.assert_count(
        g.cell("B02", "delivered"),
        len(s.jsonl(c.store_dir / "core_gate_background.jsonl")),
        "B02 delivered",
    )
    s.assert_count(g.cell("B05", "delivered"), 1, "B05 delivered")
    aside = c.dir / "aside"
    s.move_out(c.store_dir / "core_gate_background.jsonl", aside)
    s.move_out(c.store_dir / "hook_audit.jsonl", aside)
    g = c.status().group
    assert (
        g.cell("B02", "delivered")
        == f"log missing: {c.store_dir / 'core_gate_background.jsonl'}"
    )
    assert (
        g.cell("B05", "delivered") == f"log missing: {c.store_dir / 'hook_audit.jsonl'}"
    )


@pytest.mark.stage0_case("S0-07")
def test_s0_07_failed_helper_run_writes_no_b01_finished(run: s.RunFolder) -> None:
    """A B01 helper run that fails after it starts isn't finished.

    B01's `finished` line is its delivered number, and delivered means the
    output reached the agent or the store. A helper run that fails after
    it starts delivered nothing, so it writes no `finished` line. A build that
    writes the line when the helper starts fails here.
    """
    c = run.case("s0_07fail").seeded()
    sc.logger_turn(c, "fh1", 0, over=FLUSH)
    c.wait_no_cwd_procs(limit=120)
    s.setup_ok(
        len(s.counter_lines(c.store_dir, "B01", "finished")) == 1
        and _transcript_rows(c) > 0,
        "the logger's helper ran, ingested its turns, and finished once",
    )
    rows0 = _transcript_rows(c)
    turns = c.tx / "turns.jsonl"
    s.setup_ok(turns.exists(), "the logger wrote a turn log")
    bad = c.dir / "unreadable.jsonl"
    bad.write_bytes(turns.read_bytes())
    bad.chmod(0o000)
    try:
        r = c.aelf("ingest-transcript", "--counters-helper", str(bad))
    finally:
        bad.chmod(0o600)
    s.setup_ok(
        r.returncode != 0 and "PermissionError" in r.stderr,
        f"the helper run failed reading its turns: exit {r.returncode}",
    )
    s.setup_ok(_transcript_rows(c) == rows0, "the failed run ingested nothing")
    assert len(s.counter_lines(c.store_dir, "B01", "finished")) == 1, (
        "the failed helper run wrote a B01 finished line"
    )
    g = c.status().group
    s.assert_count(g.cell("B01", "finished"), 1, "B01 finished after a failed run")
    s.assert_count(g.cell("B01", "delivered"), 1, "B01 delivered after a failed run")


@pytest.mark.stage0_case("S0-07")
def test_s0_07_b05_outcome_and_ran_line_before_helper(run: s.RunFolder) -> None:
    c = run.case("s0_07b05").seeded()
    r = c.fire("aelf-session-start-hook", "SessionStart", sid="w1")
    s.setup_ok(r.returncode == 0, "SessionStart exits 0")
    c.wait_no_cwd_procs()
    warm = s.audit_rows(c.store_dir, "sidecar_warm")
    s.setup_ok(len(warm) == 1, "one sidecar_warm row")
    fin = s.counter_lines(c.store_dir, "B05", "finished")
    assert len(fin) == 1, f"B05 finished lines: {fin}"
    assert fin[0].get("outcome") == warm[0].get("sidecar_outcome"), (
        fin[0],
        warm[0].get("sidecar_outcome"),
    )
    ran = s.counter_lines(c.store_dir, "B05", "ran")
    assert ran and s.ts_seconds(ran[0]["ts"]) <= s.ts_seconds(warm[0]["ts"]), (
        "B05 ran line after its helper's record"
    )
    g = c.status().group
    s.assert_count(g.cell("B05", "finished"), 1, "B05 finished")


# ---------------------------------------------------------------- first delivery


def _move_logs(c: s.Case, names: list[str]) -> None:
    for n in names:
        p = c.store_dir / n
        if p.exists():
            s.move_out(p, c.dir / "aside")


@pytest.mark.stage0_case("S0-07")
def test_s0_07_first_delivery_zero_before_first_write(run: s.RunFolder) -> None:
    c = run.case("s0_07fd0")
    c.onboard()
    s.setup_ok(c.db.exists(), "memory.db exists")
    for n in ("feed.jsonl", "hook_audit.jsonl", "telemetry/search_tool_hook.jsonl"):
        s.setup_ok(not (c.store_dir / n).exists(), f"{n} absent after onboard")
    nowarm = {"AELF_NO_SIDECAR_WARM": "1"}
    r = c.fire("aelf-session-start-hook", "SessionStart", sid="f1", over=nowarm)
    s.setup_ok(r.returncode == 0 and r.stdout == "", "SessionStart emits no block")
    r = c.fire(
        "aelf-search-tool-hook",
        "PreToolUse:Bash",
        "cat notes.txt",
        sid="f2",
        over=nowarm,
    )
    s.setup_ok(r.returncode == 0, "non-search Bash exits 0")
    for n in ("feed.jsonl", "hook_audit.jsonl", "telemetry/search_tool_hook.jsonl"):
        s.setup_ok(not (c.store_dir / n).exists(), f"{n} still absent")
    g = c.status().group
    for rid in ("H02", "H07", "B06"):
        assert (s.count_of(g.cell(rid, "ran")) or 0) >= 1, (
            f"{rid} ran {g.cell(rid, 'ran')!r}"
        )
        s.assert_count(
            g.cell(rid, "delivered"), 0, f"{rid} delivered before the first write"
        )
    c.aelf("confirm", c.belief_ids()[0])
    s.setup_ok((c.store_dir / "feed.jsonl").exists(), "confirm made feed.jsonl")
    s.setup_ok(
        not [
            x
            for x in s.jsonl(c.store_dir / "feed.jsonl")
            if x.get("event") == "wonder.gc"
        ],
        "no wonder.gc row",
    )
    c.fire("aelf-session-start-hook", "SessionStart", sid="f3")
    c.wait_no_cwd_procs()
    s.setup_ok(
        (c.store_dir / "hook_audit.jsonl").exists(),
        "the warm child made hook_audit.jsonl",
    )
    s.setup_ok(not s.audit_rows(c.store_dir, "session_start"), "no session_start row")
    g = c.status().group
    s.assert_count(
        g.cell("H02", "delivered"), 0, "H02 delivered with only a sidecar_warm row"
    )
    s.assert_count(g.cell("B06", "delivered"), 0, "B06 delivered with no wonder.gc row")


def _deleting_sweep(c: s.Case) -> None:
    """ingest-transcript, wonder --persist, then a sweep 2 days ahead."""
    arch = c.dir / "arch.jsonl"
    _ingest_lines(arch, 3)
    r = c.aelf("ingest-transcript", str(arch))
    s.setup_ok(r.returncode == 0, f"ingest-transcript: {r.stderr[-200:]}")
    r = c.aelf("wonder", "--persist")
    s.setup_ok(r.returncode == 0, f"wonder --persist: {r.stderr[-200:]}")
    spec = s.db_query(
        c.db,
        "select count(*) from beliefs where origin = 'speculative' and valid_to is null",
    )[0][0]
    s.setup_ok(spec >= 1, "at least one speculative belief before the sweep")
    for (bid,) in s.db_query(
        c.db,
        "select id from beliefs where valid_to is null"
        " and origin != 'speculative' and (alpha + beta) >= 4.0",
    ):
        r = c.aelf("retire", str(bid))
        s.setup_ok(r.returncode == 0, f"aelf retire: {r.stderr[-200:]}")
    r = c.fire(
        "aelf-session-start-hook",
        "SessionStart",
        sid="gc1",
        shift_days=2,
        over={"AELFRICE_WONDER_AUTOGC_TTL_DAYS": "1", "AELF_NO_SIDECAR_WARM": "1"},
    )
    s.setup_ok(r.returncode == 0, "shifted sweep exits 0")
    gc = [
        x for x in s.jsonl(c.store_dir / "feed.jsonl") if x.get("event") == "wonder.gc"
    ]
    s.setup_ok(len(gc) == 1, f"exactly one wonder.gc row, got {len(gc)}")
    left = s.db_query(
        c.db,
        "select count(*) from beliefs where origin = 'speculative' and valid_to is null",
    )[0][0]
    s.setup_ok(left == 0, "no active speculative belief after the sweep")


@pytest.mark.stage0_case("S0-07")
def test_s0_07_first_delivery_writes_then_log_missing(run: s.RunFolder) -> None:
    c = run.case("s0_07fdw").seeded()
    c.fire(
        "aelf-session-start-hook",
        "SessionStart",
        sid="w1",
        over={"AELF_NO_SIDECAR_WARM": "1"},
    )
    s.setup_ok(
        len(s.audit_rows(c.store_dir, "session_start")) == 1, "one session_start row"
    )
    c.fire("aelf-search-tool-hook", "PreToolUse:Bash", "grep -rn migration .", sid="w2")
    s.setup_ok(
        len(s.jsonl(c.store_dir / "telemetry" / "search_tool_hook.jsonl")) == 1,
        "one telemetry row",
    )
    d = run.case("s0_07fdgc")
    d.onboard()
    _deleting_sweep(d)
    assert len(s.counter_lines(c.store_dir, "H02", "first_delivery")) == 1
    assert len(s.counter_lines(c.store_dir, "H07", "first_delivery")) == 1
    assert len(s.counter_lines(d.store_dir, "B06", "first_delivery")) == 1
    assert not s.counter_lines(d.store_dir, "H02", "first_delivery"), (
        "the sweep store's sweep wrote an H02 line"
    )
    _move_logs(c, ["hook_audit.jsonl", "telemetry/search_tool_hook.jsonl"])
    _move_logs(d, ["feed.jsonl"])
    g = c.status().group
    assert (
        g.cell("H02", "delivered") == f"log missing: {c.store_dir / 'hook_audit.jsonl'}"
    )
    assert (
        g.cell("H07", "delivered")
        == f"log missing: {c.store_dir / 'telemetry' / 'search_tool_hook.jsonl'}"
    )
    # The sweep ran 2 days ahead, and status counts no record dated after the
    # current UTC day, so status reads on the sweep's clock.
    gd = d.status(shift_days=2).group
    assert gd.cell("B06", "delivered") == f"log missing: {d.store_dir / 'feed.jsonl'}"


@pytest.mark.stage0_case("S0-07")
def test_s0_07_first_delivery_line_count(run: s.RunFolder) -> None:
    a = run.case("s0_07lca").seeded()
    for i in range(2):
        a.fire(
            "aelf-session-start-hook",
            "SessionStart",
            sid=f"l{i}",
            over={"AELF_NO_SIDECAR_WARM": "1"},
        )
    n_ss = len(s.audit_rows(a.store_dir, "session_start"))
    s.setup_ok(n_ss == 2, f"2 session_start rows, got {n_ss}")
    b = run.case("s0_07lcb").seeded(lock=False)
    b.fire(
        "aelf-search-tool-hook",
        "PreToolUse:Bash",
        "grep -rn zebraquantumlattice .",
        sid="q1",
    )
    b.fire("aelf-search-tool-hook", "PreToolUse:Bash", "grep -rn migration .", sid="q2")
    b.fire("aelf-search-tool-hook", "PreToolUse:Bash", "cat notes.txt", sid="q3")
    tele = s.jsonl(b.store_dir / "telemetry" / "search_tool_hook.jsonl")
    inj = [(t.get("injected_l0") or 0) + (t.get("injected_l1") or 0) for t in tele]
    s.setup_ok(
        len(tele) == 2 and inj[0] == 0 and inj[1] >= 1,
        f"2 telemetry rows, injected {inj}",
    )
    d = run.case("s0_07lcd")
    d.onboard()
    _deleting_sweep(d)
    s.setup_ok(
        not s.audit_rows(d.store_dir, "session_start"),
        "the sweep wrote no session_start row",
    )
    assert len(s.counter_lines(a.store_dir, "H02", "first_delivery")) == n_ss
    assert len(s.counter_lines(b.store_dir, "H07", "first_delivery")) == 2
    assert len(s.counter_lines(d.store_dir, "B06", "first_delivery")) == 1
    assert not s.counter_lines(d.store_dir, "H02", "first_delivery")
    g = a.status().group
    s.assert_count(g.cell("H02", "delivered"), n_ss, "H02 delivered")


@pytest.mark.stage0_case("S0-07")
@pytest.mark.parametrize("rid", ["H02", "H07"])
def test_s0_07_first_delivery_trim_case(run: s.RunFolder, rid: str) -> None:
    c = run.case(f"s0_07trim_{rid.lower()}").seeded()
    nowarm = {"AELF_NO_SIDECAR_WARM": "1"}
    if rid == "H02":
        c.fire(
            "aelf-session-start-hook",
            "SessionStart",
            sid="t0",
            over=nowarm,
            shift_days=-7,
        )
        log = c.store_dir / "hook_audit.jsonl"
        quiet = c.store_dir / "unused"
        # The quiet fire emits no block. The lock is what makes
        # SessionStart emit one, so it is dropped after the day -7 write.
        for (bid,) in s.db_query(
            c.db, "select id from beliefs where locked_at is not null"
        ):
            r = c.aelf("unlock", str(bid))
            s.setup_ok(r.returncode == 0, f"aelf unlock: {r.stderr[-200:]}")
            r = c.aelf("retire", str(bid))
            s.setup_ok(r.returncode == 0, f"aelf retire: {r.stderr[-200:]}")
        c.expected_locks.clear()
    else:
        c.fire(
            "aelf-search-tool-hook",
            "PreToolUse:Bash",
            "grep -rn migration .",
            sid="t0",
            shift_days=-7,
        )
        log = c.store_dir / "telemetry" / "search_tool_hook.jsonl"
        quiet = c.store_dir / "unused"
    del quiet
    s.setup_ok(log.exists(), f"{log.name} written at day -7")
    s.move_out(log, c.dir / "aside")

    def quiet_fire(shift: float) -> None:
        if rid == "H02":
            c2 = c.fire(
                "aelf-session-start-hook",
                "SessionStart",
                sid=f"q{shift}",
                over=nowarm,
                shift_days=shift,
            )
            s.setup_ok(
                c2.returncode == 0 and c2.stdout == "",
                "quiet SessionStart emits no block",
            )
        else:
            c2 = c.fire(
                "aelf-search-tool-hook",
                "PreToolUse:Bash",
                "cat notes.txt",
                sid=f"q{shift}",
                shift_days=shift,
            )
            s.setup_ok(c2.returncode == 0, "non-search Bash exits 0")

    quiet_fire(-1)  # day 6 after the write
    g = c.status(shift_days=-1).group
    assert g.cell(rid, "delivered") == f"log missing: {log}", g.cell(rid, "delivered")
    quiet_fire(1)  # day 8, first run of that day, trims
    g = c.status(shift_days=1).group
    s.assert_count(g.cell(rid, "delivered"), 0, f"{rid} delivered after the trim")


@pytest.mark.stage0_case("S0-07")
def test_s0_07_first_delivery_two_write_and_no_later_fire(run: s.RunFolder) -> None:
    c = run.case("s0_07two").seeded()
    for shift in (-10, -6):
        c.fire(
            "aelf-search-tool-hook",
            "PreToolUse:Bash",
            "grep -rn migration .",
            sid=f"w{shift}",
            shift_days=shift,
        )
    log = c.store_dir / "telemetry" / "search_tool_hook.jsonl"
    s.setup_ok(log.exists(), "the Bash search log exists")
    s.move_out(log, c.dir / "aside")
    c.fire("aelf-search-tool-hook", "PreToolUse:Bash", "cat notes.txt", sid="w0")
    g = c.status().group
    assert g.cell("H07", "delivered") == f"log missing: {log}", g.cell(
        "H07", "delivered"
    )
    d = run.case("s0_07nolater").seeded()
    d.fire(
        "aelf-search-tool-hook",
        "PreToolUse:Bash",
        "grep -rn migration .",
        sid="n8",
        shift_days=-8,
    )
    dlog = d.store_dir / "telemetry" / "search_tool_hook.jsonl"
    s.setup_ok(dlog.exists(), "the shifted search wrote its log")
    s.move_out(dlog, d.dir / "aside")
    g = d.status().group
    s.assert_count(
        g.cell("H07", "delivered"),
        0,
        "H07 delivered with its only line outside the window",
    )


# ---------------------------------------------------------------- B03, F02


def _b03_fires(c: s.Case, n: int, over: dict[str, str]) -> int:
    asked = 0
    for i in range(n):
        sid = f"b3{i}"
        sc.b02_candidate(c, sid, 10 + i)
        sc.logger_turn(c, sid, 10 + i, over={"AELFRICE_INGEST_STOP_FLUSH_TURNS": "1"})
        c.wait_no_cwd_procs()  # rewrite 1: the session's ingest lands before the Stop
        r = c.fire(
            "aelf-stop-hook",
            "Stop",
            f"done {i}",
            sid=sid,
            over={
                "AELFRICE_CORE_GATE_SESSION_END": "1",
                "AELF_SESSION_ID": sid,
                **over,
            },
        )
        s.setup_ok(r.returncode == 0, "Stop exits 0")
        if "additionalContext" in r.stdout:
            asked += 1
    c.wait_no_cwd_procs()
    return asked


@pytest.mark.stage0_case("S0-07")
def test_s0_07_b03_b02_off_counts_asks_and_h03_delivered(run: s.RunFolder) -> None:
    c = run.case("s0_07b03off").seeded()
    asked = _b03_fires(c, 3, {})
    s.setup_ok(asked >= 1, f"some Stop fires asked ({asked})")
    g = c.status().group
    s.assert_count(g.cell("B03", "ran"), 3, "B03 ran")
    s.assert_count(g.cell("B03", "delivered"), asked, "B03 delivered")
    s.assert_count(
        g.cell("H03", "delivered"), asked, "H03 delivered, each Stop fire once"
    )


@pytest.mark.stage0_case("S0-07")
def test_s0_07_b03_blocked_by_b02_with_claude(run: s.RunFolder) -> None:
    c = run.case("s0_07b03blk").seeded()
    c.write_claude_stub('{"labels": []}')
    on = {"AELFRICE_CORE_GATE_BACKGROUND": "1"}
    _b03_fires(c, 2, on)
    g = c.status(over={**on, "AELFRICE_CORE_GATE_SESSION_END": "1"}).group
    assert g.cell("B03", "ran") == "blocked by B02"
    assert g.cell("B03", "delivered") == "blocked by B02"
    assert g.cell("B03", "mark") == "-"


@pytest.mark.stage0_case("S0-07")
def test_s0_07_b03_b02_on_without_claude_counts(run: s.RunFolder) -> None:
    c = run.case("s0_07b03noc").seeded()
    s.setup_ok(not (c.stub / "claude").exists(), "no claude on PATH")
    on = {"AELFRICE_CORE_GATE_BACKGROUND": "1"}
    asked = _b03_fires(c, 3, on)
    s.setup_ok(asked >= 1, f"B03 ran and asked with no claude ({asked})")
    g = c.status(over={**on, "AELFRICE_CORE_GATE_SESSION_END": "1"}).group
    s.assert_count(g.cell("B03", "ran"), 3, "B03 ran")
    s.assert_count(g.cell("B03", "delivered"), asked, "B03 delivered")


NEG = "no, that is wrong, stop doing that"


def _f02_fires(c: s.Case, over: dict[str, str] | None) -> None:
    c.ups(s.QUERY, sid="f2s", prompt_id="f2-0", over=over)
    c.ups(NEG, sid="f2s", prompt_id="f2-1", over=over)
    c.ups(f"{s.QUERY} again", sid="f2s", prompt_id="f2-2", over=over)
    c.ups(
        "no, that is still wrong, please stop", sid="f2s", prompt_id="f2-3", over=over
    )


@pytest.mark.stage0_case("S0-07")
def test_s0_07_f02_off_counts_matched_while_off(run: s.RunFolder) -> None:
    c = run.case("s0_07f02off").seeded()
    _f02_fires(c, None)
    off = [
        r
        for r in s.audit_rows(c.store_dir, "sentiment_feedback")
        if r.get("abstained") == "negative_disabled"
    ]
    s.setup_ok(len(off) >= 1, f"negative_disabled rows with F02 off: {len(off)}")
    g = c.status().group
    assert g.cell("F02", "ran") == "never fired"
    assert g.cell("F02", "delivered") == "never fired"
    s.assert_count(
        g.cell("F02", "matched while off"), len(off), "F02 matched while off"
    )


@pytest.mark.stage0_case("S0-07")
def test_s0_07_f02_on_counts_matches_and_held_back(run: s.RunFolder) -> None:
    c = run.case("s0_07f02on").seeded()
    on = {"AELFRICE_FEEDBACK_SENTIMENT_NEGATIVE": "1"}
    _f02_fires(c, on)
    neg = [
        r
        for r in s.audit_rows(c.store_dir, "sentiment_feedback")
        if r.get("sentiment") == "negative"
    ]
    s.setup_ok(neg, "negative sentiment rows with F02 on")
    g = c.status(over=on).group
    s.assert_count(g.cell("F02", "ran"), len(neg), "F02 ran")
    s.assert_count(
        g.cell("F02", "delivered"),
        sum(1 for r in neg if "abstained" not in r),
        "F02 delivered",
    )
    s.assert_count(
        g.cell("F02", "matched while off"), 0, "F02 matched while off with F02 on"
    )


@pytest.mark.stage0_case("S0-07")
def test_s0_07_f02_off_with_audit_off_never_fired(run: s.RunFolder) -> None:
    c = run.case("s0_07f02aud").seeded()
    _f02_fires(c, {"AELFRICE_HOOK_AUDIT": "0"})
    g = c.status(over={"AELFRICE_HOOK_AUDIT": "0"}).group
    assert g.cell("F02", "matched while off") == "never fired"


# ---------------------------------------------------------------- S0-04 own stores


@pytest.mark.stage0_case("S0-04")
def test_s0_04_w04_attended_and_headless(run: s.RunFolder) -> None:
    c = run.case("s0_04w04").seeded()
    c.extra_env["AELFRICE_CAPTURE_PRINT_MODE"] = "1"
    sc.logger_turn(c, "att1", 0)
    sc.logger_turn(c, "hl1", 1, over={"CLAUDE_CODE_ENTRYPOINT": "sdk-cli"})
    roles = sc.turn_roles(c.tx / "turns.jsonl")
    s.setup_ok(
        roles.get("user", 0) == 2, f"headless turn recorded with W04 on: {roles}"
    )
    g = c.status().group
    s.assert_count(
        g.cell("W04", "ran"), 4, "W04 ran: every logger run reaches the headless check"
    )
    s.assert_count(
        g.cell("W04", "delivered"),
        2,
        "W04 delivered: the headless turn's 2 recorded lines",
    )


@pytest.mark.stage0_case("S0-04")
def test_s0_04_w04_off_never_fired_then_keeps_on_counts(run: s.RunFolder) -> None:
    a = run.case("s0_04w04off").seeded()
    sc.logger_turn(a, "att1", 0)
    a.fire(
        "aelf-transcript-logger",
        "UserPromptSubmit",
        "headless turn",
        sid="hl1",
        over={"CLAUDE_CODE_ENTRYPOINT": "sdk-cli"},
    )
    g = a.status().group
    assert g.cell("W04", "ran") == "never fired"
    assert g.cell("W04", "delivered") == "never fired"
    b = run.case("s0_04w04onoff").seeded()
    sc.logger_turn(
        b,
        "hl1",
        0,
        over={"CLAUDE_CODE_ENTRYPOINT": "sdk-cli", "AELFRICE_CAPTURE_PRINT_MODE": "1"},
    )
    on = b.status(over={"AELFRICE_CAPTURE_PRINT_MODE": "1"}).group
    sc.logger_turn(b, "hl2", 1, over={"CLAUDE_CODE_ENTRYPOINT": "sdk-cli"})
    g = b.status().group
    # W04 off: status keeps the switch-on count.
    assert (g.cell("W04", "ran"), g.cell("W04", "delivered")) == (
        on.cell("W04", "ran"),
        on.cell("W04", "delivered"),
    ), "W04 with its switch off keeps its count from before"
    g = b.status(over={"AELFRICE_CAPTURE_PRINT_MODE": "1"}).group
    assert (g.cell("W04", "ran"), g.cell("W04", "delivered")) == (
        on.cell("W04", "ran"),
        on.cell("W04", "delivered"),
    )


SWITCHED_OFF = {
    "L01": {"AELFRICE_ENTITY_INDEX": "0"},
    "L02": {"AELFRICE_BM25F": "0"},
    "L05": {"AELFRICE_HRR_STRUCTURAL": "0"},
    "L08": {"AELFRICE_TEMPORAL_SPINE": "0"},
    "L11": {"AELFRICE_NO_EXPANSION_GATE": "1"},
    "P01": {"AELFRICE_TYPE_AWARE_COMPRESSION": "0"},
    "P02": {"AELFRICE_INTENTIONAL_CLUSTERING": "0"},
    "P04": {"AELFRICE_ENTITY_PERSIST_DEMOTE": "0"},
    "F01": {"AELFRICE_FEEDBACK_SENTIMENT_FROM_PROSE": "0"},
    "F05": {"AELFRICE_VALENCE_PROPAGATION": "0"},
}
TOML_OFF = {
    "L12": "[user_prompt_submit_hook]\nprompt_shape_gate_enabled = false\n",
    "L13": "[user_prompt_submit_hook]\nconversation_aware_query_enabled = false\n",
}


@pytest.mark.stage0_case("S0-04")
@pytest.mark.parametrize("rid", sorted([*SWITCHED_OFF, *TOML_OFF]))
def test_s0_04_switched_off_step_row(run: s.RunFolder, rid: str) -> None:
    def fires(c: s.Case, over: dict[str, str] | None) -> None:
        for i in range(2):
            c.ups(
                f"{s.QUERY} {i}",
                sid="so1",
                prompt_id=f"so-{i}-{over is None}",
                over=over,
            )
        c.ups(
            "thanks, that worked great",
            sid="so1",
            prompt_id=f"so-t-{over is None}",
            over=over,
        )

    env = SWITCHED_OFF.get(rid, {})
    a = run.case(f"s0_04off_{rid.lower()}").seeded()
    if rid in TOML_OFF:
        a.write_toml(TOML_OFF[rid])
    fires(a, env or None)
    g = a.status(over=env or None).group
    assert g.cell(rid, "ran") == "never fired", (
        f"{rid} switched off: {g.cell(rid, 'ran')!r}"
    )
    assert g.cell(rid, "delivered") == "never fired"
    assert s.count_of(g.cell("H01", "ran")) == 3, (
        "the scenario's other rows still count"
    )
    b = run.case(f"s0_04onoff_{rid.lower()}").seeded()
    fires(b, None)
    on = b.status().group
    if rid in TOML_OFF:
        b.write_toml(TOML_OFF[rid])
    fires(b, env or None)
    if rid in TOML_OFF:
        (b.work / ".aelfrice.toml").unlink()
    g = b.status().group
    assert (g.cell(rid, "ran"), g.cell(rid, "delivered")) == (
        on.cell(rid, "ran"),
        on.cell(rid, "delivered"),
    ), rid


@pytest.mark.stage0_case("S0-04")
@pytest.mark.parametrize(
    ("rid", "env"),
    [
        ("B05", {"AELF_NO_SIDECAR_WARM": "1"}),
        ("B06", {"AELFRICE_WONDER_AUTOGC": "0"}),
        ("B07", {"AELFRICE_SESSIONSTART_RECAP": "0"}),
    ],
)
def test_s0_04_switched_off_k03_row(
    run: s.RunFolder, rid: str, env: dict[str, str]
) -> None:
    a = run.case(f"s0_04off_{rid.lower()}").seeded()
    for _ in range(2):
        a.lock(
            "We pin the build cache key to the lockfile hash."
        ) if rid == "B07" else None
    a.fire("aelf-session-start-hook", "SessionStart", sid="k3", over=env)
    a.wait_no_cwd_procs()
    g = a.status(over=env).group
    assert g.cell(rid, "ran") == "never fired", f"{rid} off: {g.cell(rid, 'ran')!r}"
    s.assert_count(g.cell("H02", "ran"), 1, "H02 still counts")
    b = run.case(f"s0_04onoff_{rid.lower()}").seeded()
    b.fire("aelf-session-start-hook", "SessionStart", sid="k3a")
    b.wait_no_cwd_procs()
    on = b.status().group
    b.fire("aelf-session-start-hook", "SessionStart", sid="k3b", over=env)
    b.wait_no_cwd_procs()
    g = b.status().group
    assert (g.cell(rid, "ran"), g.cell(rid, "delivered")) == (
        on.cell(rid, "ran"),
        on.cell(rid, "delivered"),
    ), rid


@pytest.mark.stage0_case("S0-04")
def test_s0_04_b07_recap_delivered_with_switch_on(run: s.RunFolder) -> None:
    c = run.case("s0_04b07").seeded()
    for t in (
        "We pin the build cache key to the lockfile hash.",
        "We rotate the deploy keys every quarter.",
    ):
        c.lock(t)
    on = c.fire(
        "aelf-session-start-hook",
        "SessionStart",
        sid="r1",
        over={"AELF_NO_SIDECAR_WARM": "1"},
    )
    d = run.case("s0_04b07off").seeded()
    for t in (
        "We pin the build cache key to the lockfile hash.",
        "We rotate the deploy keys every quarter.",
    ):
        d.lock(t)
    off = d.fire(
        "aelf-session-start-hook",
        "SessionStart",
        sid="r1",
        over={"AELF_NO_SIDECAR_WARM": "1", "AELFRICE_SESSIONSTART_RECAP": "0"},
    )
    s.setup_ok(
        len(on.stdout) > len(off.stdout),
        f"the recap line shows only with the switch on ({len(on.stdout)} vs {len(off.stdout)})",
    )
    again = c.fire(
        "aelf-session-start-hook",
        "SessionStart",
        sid="r2",
        over={"AELF_NO_SIDECAR_WARM": "1"},
    )
    s.setup_ok(
        len(again.stdout) < len(on.stdout),
        "a second fire with no new write prints no recap",
    )
    g = c.status().group
    s.assert_count(g.cell("B07", "ran"), 2, "B07 ran")
    s.assert_count(g.cell("B07", "delivered"), 1, "B07 delivered")


@pytest.mark.stage0_setup_stop("S0-07 b04_auto_lock_corrections")
@pytest.mark.stage0_case("S0-04")
def test_s0_04_b04_auto_lock_corrections(run: s.RunFolder) -> None:
    c = run.case("s0_04b04").seeded()
    before = {
        r[0]
        for r in s.db_query(c.db, "select id from beliefs where locked_at is not null")
    }
    for i in range(2):
        sid = f"al{i}"
        c.fire(  # rewrite 1: a user correction in the session before its Stop
            "aelf-transcript-logger",
            "UserPromptSubmit",
            f"No, that's wrong: always run the migration check with --dry-run first ({i}).",
            sid=sid,
            prompt_id=f"{sid}-u",
            over={"AELFRICE_INGEST_STOP_FLUSH_TURNS": "1"},
        )
        c.ups(
            f"No, that's wrong: always run the migration check with --dry-run first ({i}).",
            sid=sid,
        )
        c.wait_no_cwd_procs()
        r = c.fire(
            "aelf-stop-hook",
            "Stop",
            f"done {i}",
            sid=sid,
            over={"AELF_AUTOLOCK_CORRECTIONS": "1", "AELF_SESSION_ID": sid},
        )
        s.setup_ok(r.returncode == 0, "Stop exits 0")
    rows = s.db_query(
        c.db, "select id, content from beliefs where locked_at is not null"
    )
    new = [r for r in rows if r[0] not in before]
    c.expected_locks |= {str(r[1]) for r in new}
    s.setup_ok(new, "the Stop fires auto-locked at least one belief")
    g = c.status(over={"AELF_AUTOLOCK_CORRECTIONS": "1"}).group
    s.assert_count(g.cell("B04", "ran"), 2, "B04 ran")
    s.assert_count(g.cell("B04", "delivered"), len(new), "B04 delivered: locks written")


@pytest.mark.stage0_case("S0-04")
def test_s0_04_f03_enqueue_counts_beliefs(run: s.RunFolder) -> None:
    c = run.case("s0_04f03").seeded()
    on = {"AELFRICE_IMPLICIT_FEEDBACK_ENQUEUE": "1"}
    c.ups(s.QUERY, over=on)  # the counters log's first line precedes the queue rows
    for i in range(2):
        c.ups(f"{s.QUERY} {i}", over=on)
    rows = s.db_query(
        c.db,
        "select count(*), sum(applied_at is not null) from deferred_feedback_queue",
    )[0]
    s.setup_ok(rows[0] > 0, "the queue has rows")
    g = c.status(over=on).group
    assert s.count_of(g.cell("F03", "ran")) is not None
    s.assert_count(
        g.cell("F03", "delivered"), int(rows[1] or 0), "F03 delivered: applied rows"
    )


@pytest.mark.stage0_setup_stop(
    "S0-07 p18_auto_promote_counts_promotions, p18_dropped_notice_still_counts"
)
@pytest.mark.stage0_case("S0-04")
def test_s0_04_p18_auto_promote_counts_promotions(run: s.RunFolder) -> None:
    c = run.case("s0_04p18").seeded()
    arch = c.dir / "arch.jsonl"
    _ingest_lines(arch, 4)
    c.aelf("ingest-transcript", str(arch))
    r = c.aelf("wonder", "--persist")
    s.setup_ok(r.returncode == 0, "wonder --persist")
    on = {"AELFRICE_PHANTOM_AUTO_PROMOTE": "1"}
    spec = [
        str(r[0])
        for r in s.db_query(
            c.db, "select content from beliefs where origin = 'speculative' limit 3"
        )
    ]
    for i, text in enumerate(
        spec * 3 or [f"how does the deploy rsync step work {i}" for i in range(4)]
    ):
        c.ups(
            text[:200], sid="p18", prompt_id=f"p18-{i}", over=on
        )  # rewrite 1: prompts naming the phantoms
    promos = s.db_query(
        c.db,
        "select count(*) from feedback_history where source = 'promotion:evidence'",
    )[0][0]
    s.setup_ok(
        promos > 0,
        "P18 setup: at least one promotion on main's pipeline (else delivered untested, which counts as failed)",
    )
    g = c.status(over=on).group
    s.assert_count(g.cell("P18", "delivered"), int(promos), "P18 delivered: promotions")


@pytest.mark.stage0_setup_stop(
    "S0-07 p18_auto_promote_counts_promotions, p18_dropped_notice_still_counts"
)
@pytest.mark.stage0_case("S0-04")
def test_s0_04_p18_dropped_notice_still_counts(run: s.RunFolder) -> None:
    pytest.fail(
        "setup can't run: no shipped setting found that drops P18's notice for room; counts as failed"
    )


@pytest.mark.stage0_case("S0-04")
def test_s0_04_f05_confirm_and_prompt_path(run: s.RunFolder) -> None:
    c = run.case("s0_04f05").seeded()
    arch = c.dir / "arch.jsonl"
    _ingest_lines(arch, 5)
    c.aelf("ingest-transcript", str(arch))
    srcs = s.db_query(
        c.db, "select src, count(*) from edges group by src having count(*) >= 2"
    )
    s.setup_ok(srcs, "an ingested belief with 2 or more out-edges")
    lonely = s.db_query(
        c.db,
        "select id from beliefs where valid_to is null and id not in (select src from edges) and id not in (select dst from edges) limit 1",
    )
    s.setup_ok(lonely, "a belief with no neighbours")
    wrote = runs = wrote_runs = 0

    def prop_rows() -> int:
        return int(
            s.db_query(
                c.db,
                "select count(*) from feedback_history where source like 'propagation:%'",
            )[0][0]
        )

    # Every probed source is a real confirm run; the expectation counts them all.
    for src, _n in srcs:
        p0 = prop_rows()
        c.aelf("confirm", str(src))
        runs += 1
        wrote = prop_rows() - p0
        wrote_runs += 1 if wrote > 0 else 0
        if wrote >= 2:
            break
    s.setup_ok(wrote >= 2, "a 2-neighbour confirm wrote 2 or more propagation rows")
    p0 = prop_rows()
    c.aelf("confirm", str(lonely[0][0]))
    runs += 1
    wrote_runs += 1 if prop_rows() > p0 else 0
    g = c.status().group
    s.assert_count(g.cell("F05", "ran"), runs, "F05 ran: the confirm runs made")
    s.assert_count(
        g.cell("F05", "delivered"),
        wrote_runs,
        "F05 delivered: runs that wrote propagation rows",
    )


def _strong_link_store(c: s.Case) -> None:
    """One SUPPORTS link by a direct insert, a test fixture.

    The link starts at a shown belief that isn't locked and whose
    confidence is at least 0.5; the lock renders as a
    lock, not as an exposure.
    """
    c.seeded()
    locked = {
        str(r[0])
        for r in s.db_query(c.db, "select id from beliefs where lock_level != 'none'")
    }
    ids = [b for b in c.belief_ids("%migration%") if b not in locked]
    other = [b for b in c.belief_ids() if b not in ids and b not in locked]
    s.setup_ok(ids and other, "two unlocked beliefs for the link")
    import sqlite3

    con = sqlite3.connect(str(c.db))
    try:
        cols = [r[1] for r in con.execute("pragma table_info(edges)")]
        row = {"src": ids[0], "dst": other[0], "type": "SUPPORTS", "weight": 1.0}
        use = {k: v for k, v in row.items() if k in cols}
        con.execute(
            f"insert into edges ({', '.join(use)}) values ({', '.join('?' * len(use))})",
            list(use.values()),
        )
        con.commit()
    finally:
        con.close()


def _prop_rows(c: s.Case) -> int:
    return int(
        s.db_query(
            c.db,
            "select count(*) from feedback_history where source like 'propagation:%'",
        )[0][0]
    )


def _strong_link_fires(c: s.Case) -> int:
    """3 retrieval prompts, each with a positive reply; returns the fires that propagated."""
    on = {"AELFRICE_EXPOSURE_UPDATES_POSTERIOR": "1"}
    wrote = 0
    for i in range(3):
        for pid, text in ((f"fp-{i}", f"{s.QUERY} {i}"), (f"fp-t{i}", "thanks, that worked great")):
            p0 = _prop_rows(c)
            c.ups(text, sid="fp", prompt_id=pid, over=on)
            wrote += 1 if _prop_rows(c) > p0 else 0
    return wrote


@pytest.mark.stage0_main
@pytest.mark.stage0_case("S0-04")
def test_s0_04_f05_prompt_path_with_strong_link_fixture(run: s.RunFolder) -> None:
    m = run.case("s0_04f05p_main")
    _strong_link_store(m)
    real = s.BIN
    try:
        s.BIN = s.main_bin()
        main_wrote = _strong_link_fires(m)
    finally:
        s.BIN = real
    s.setup_ok(main_wrote > 0, "main's prompt fires propagate over the fixture link")
    c = run.case("s0_04f05p")
    _strong_link_store(c)
    wrote = _strong_link_fires(c)
    s.setup_ok(wrote > 0, "the build's same fires propagate over the fixture link")
    g = c.status(over={"AELFRICE_EXPOSURE_UPDATES_POSTERIOR": "1"}).group
    s.assert_count(g.cell("F05", "ran"), 6, "F05 ran on the prompt path")
    s.assert_count(
        g.cell("F05", "delivered"),
        wrote,
        "F05 delivered on the prompt path: fires that wrote propagation rows",
    )


@pytest.mark.stage0_case("S0-04")
def test_s0_04_h01_memory_block_off_rows_not_counted_for_a01(run: s.RunFolder) -> None:
    c = run.case("s0_04a01").seeded()
    for i in range(3):
        c.ups(f"{s.QUERY} {i}")
    for i in range(2):
        c.ups(f"{s.QUERY} off {i}", over={"AELFRICE_MEMORY_BLOCK": "0"})
    rows = s.audit_rows(c.store_dir, "user_prompt_submit")
    off = [r for r in rows if not r.get("rendered_block")]
    s.setup_ok(
        len(off) == 2 and all((r.get("n_locked") or 0) > 0 for r in off),
        "block-off rows carry n_locked > 0",
    )
    g = c.status().group
    s.assert_count(
        g.cell("A01", "delivered"), 3, "A01 delivered leaves out the block-off rows"
    )
