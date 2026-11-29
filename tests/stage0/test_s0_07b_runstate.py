"""Stage 0 checks S0-07b (per-row run state) and S0-07c (source census).

ACCEPTANCE.md draft 14. Cases (c), (e), and (e F02 F03) fire main
a1087964a's hooks first. Main's hooks are the installed binaries of a
second environment named by `AELF_S0_MAIN_BIN`; with it unset, the main
half runs through this tree's binaries, which is only right when this tree
is main (the gate's own main run).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import _expect as ex  # pyright: ignore[reportMissingImports]
import _s0 as s  # pyright: ignore[reportMissingImports]
import pytest

pytestmark = pytest.mark.timeout(900)

MAIN_BIN = Path(os.environ.get("AELF_S0_MAIN_BIN", str(s.BIN)))
AUDIT = "hook_audit.jsonl"


def _main_fire(
    c: s.Case, binary: str, event: str, text: str = "x", **kw: object
) -> object:
    """A fire through main a1087964a's console script."""
    where = c.work
    body = s.payload(
        event, where, str(kw.pop("sid", "m1")), text, kw.pop("prompt_id", None)
    )  # type: ignore[arg-type]
    r = c.run_cmd([str(MAIN_BIN / binary)], stdin=body, **kw)  # type: ignore[arg-type]
    s.setup_ok(r.returncode == 0, f"main's {binary} exits 0: {r.stderr[-200:]}")
    return r


def _all_never_fired(
    g: s.Group, what: str, except_rows: set[str] = frozenset()
) -> None:  # type: ignore[assignment]
    ex.never_fired_except(g, set(except_rows), what)
    for rid in g.order:
        for col in ("ran", "delivered", "finished", "matched while off"):
            assert not g.cell(rid, col).startswith("log missing"), (
                f"{what}: {rid} {col} {g.cell(rid, col)!r}"
            )


@pytest.mark.stage0_case("S0-07b")
def test_s0_07b_a_onboard_and_lock_only(run: s.RunFolder) -> None:
    c = run.case("s0_07ba").seeded()
    s.setup_ok(
        (c.store_dir / "feed.jsonl").exists() and not (c.store_dir / AUDIT).exists(),
        "feed.jsonl only",
    )
    _all_never_fired(c.status().group, "(a)")


@pytest.mark.stage0_case("S0-07b")
def test_s0_07b_b_one_stop_fire(run: s.RunFolder) -> None:
    c = run.case("s0_07bb").seeded()
    r = c.fire("aelf-stop-hook", "Stop", "done", sid="b1")
    s.setup_ok(r.returncode == 0, "Stop exits 0")
    c.wait_no_cwd_procs()
    s.setup_ok(
        not (c.store_dir / AUDIT).exists(), "the Stop fire wrote no hook_audit.jsonl"
    )
    g = c.status().group
    s.assert_count(g.cell("H03", "ran"), 1, "H03 ran")
    s.assert_count(g.cell("H03", "delivered"), 0, "H03 delivered")
    _all_never_fired(g, "(b)", {"H03"})


@pytest.mark.stage0_case("S0-07b")
def test_s0_07b_c_store_used_before_the_build(run: s.RunFolder) -> None:
    c = run.case("s0_07bc").seeded()
    _main_fire(c, "aelf-hook", "UserPromptSubmit", s.QUERY)
    s.setup_ok((c.store_dir / AUDIT).exists(), "main's fire wrote hook_audit.jsonl")
    s.setup_ok(
        not (c.store_dir / "feature_counters.jsonl").exists(), "no counters log yet"
    )
    _all_never_fired(c.status().group, "(c)")


@pytest.mark.stage0_case("S0-07b")
def test_s0_07b_d_rotation_then_live_log_moved(run: s.RunFolder) -> None:
    c = run.case("s0_07bd").seeded()
    c.write_toml("[hook_audit]\nmax_bytes = 4000\n")
    for i in range(4):
        c.ups(f"{s.QUERY} {i}")
    rows = s.audit_rows(c.store_dir, "user_prompt_submit")
    dl = len(s.delivering(rows))
    s.setup_ok((c.store_dir / f"{AUDIT}.1").exists(), "the audit log rotated")
    g = c.status().group
    s.assert_count(g.cell("H01", "ran"), 4, "H01 ran")
    s.assert_count(
        g.cell("H01", "delivered"),
        dl,
        "H01 delivered: delivering rows in the live file and .1",
    )
    ran_rows = {rid for rid in g.order if s.count_of(g.cell(rid, "ran")) is not None}
    s.move_out(c.store_dir / AUDIT, c.dir / "aside")
    g = c.status().group
    s.assert_count(g.cell("H01", "ran"), 4, "H01 ran after the move")
    assert g.cell("H01", "delivered") == f"log missing: {c.store_dir / AUDIT}"
    for rid in g.order:
        if rid not in ran_rows and rid not in s.OOR_BOTH:
            assert g.cell(rid, "ran") == "never fired", (
                f"{rid} ran {g.cell(rid, 'ran')!r}"
            )


@pytest.mark.stage0_case("S0-07b")
def test_s0_07b_e_cutoff_from_first_run(run: s.RunFolder) -> None:
    c = run.case("s0_07be").seeded()
    for i in range(3):
        _main_fire(
            c,
            "aelf-hook",
            "UserPromptSubmit",
            f"{s.QUERY} {i}",
            sid="m1",
            prompt_id=f"m-{i}",
        )
    _main_fire(c, "aelf-session-start-hook", "SessionStart", sid="m2")
    c.wait_no_cwd_procs()
    main_rows = s.delivering(s.audit_rows(c.store_dir, "user_prompt_submit"))
    s.setup_ok(
        len(main_rows) == 3 and len(s.audit_rows(c.store_dir, "sidecar_warm")) == 1,
        "3 delivering rows and 1 sidecar_warm",
    )
    s.wait_next_utc_second()
    c.ups(f"{s.QUERY} build", sid="b1")
    c.fire("aelf-session-start-hook", "SessionStart", sid="b2")
    c.wait_no_cwd_procs()
    ran = s.counter_lines(c.store_dir, "H01", "ran")
    build_rows = s.delivering(s.audit_rows(c.store_dir, "user_prompt_submit"))[3:]
    if (
        ran
        and build_rows
        and s.ts_seconds(ran[0]["ts"]) != s.ts_seconds(build_rows[0]["ts"])
    ):
        pytest.fail(
            "case void: no build record shares its ran line's second (rerun, R8 review C27)"
        )
    g = c.status().group
    s.assert_count(g.cell("H01", "ran"), 1, "H01 ran")
    s.assert_count(
        g.cell("H01", "delivered"), 1, "H01 delivered: main's 3 rows don't count"
    )
    s.assert_count(g.cell("B05", "delivered"), 1, "B05 delivered")
    s.assert_count(g.cell("B05", "finished"), 1, "B05 finished")


@pytest.mark.stage0_case("S0-07b")
def test_s0_07b_e_f02_f03_one_cutoff(run: s.RunFolder) -> None:
    c = run.case("s0_07bef").seeded()
    on = {
        "AELFRICE_FEEDBACK_SENTIMENT_NEGATIVE": "1",
        "AELFRICE_IMPLICIT_FEEDBACK_ENQUEUE": "1",
    }
    neg = "no, that is wrong, stop doing that"
    _main_fire(
        c, "aelf-hook", "UserPromptSubmit", s.QUERY, sid="m1", prompt_id="m-0", over=on
    )
    _main_fire(
        c, "aelf-hook", "UserPromptSubmit", neg, sid="m1", prompt_id="m-1", over=on
    )
    _main_fire(c, "aelf-session-start-hook", "SessionStart", sid="m2", over=on)
    c.wait_no_cwd_procs()
    s.setup_ok(
        s.audit_rows(c.store_dir, "sentiment_feedback"),
        "main wrote a sentiment_feedback row",
    )
    g = c.status(over=on).group
    for rid in ("F02", "F03"):
        for col in ("ran", "delivered"):
            assert g.cell(rid, col) == "never fired", f"{rid} {col} after main's fires"
    s.wait_next_utc_second()
    base = int(s.db_query(c.db, "select count(*) from deferred_feedback_queue")[0][0])
    c.ups(s.QUERY, sid="b1", prompt_id="b-0", over=on)
    c.ups(neg, sid="b1", prompt_id="b-1", over=on)
    c.fire("aelf-session-start-hook", "SessionStart", sid="b2", over=on)
    c.wait_no_cwd_procs()
    added = (
        int(s.db_query(c.db, "select count(*) from deferred_feedback_queue")[0][0])
        - base
    )
    g = c.status(over=on).group
    s.assert_count(g.cell("F02", "ran"), 1, "F02 ran")
    s.assert_count(
        g.cell("F03", "ran"), added, "F03 ran: queue rows since the baseline"
    )


# ---------------------------------------------------------------- S0-07c census

SOURCES = {
    "hook_audit.jsonl": [
        "H01",
        "H02",
        "B05",
        "F01",
        "F02",
        "A01",
        "A03",
        "A04",
        "L01",
        "L02",
        "L05",
        "L08",
        "L11",
        "L12",
        "L13",
        "P01",
        "P02",
        "P04",
        "P11",
    ],
    "feed.jsonl": ["B06"],
    "telemetry/search_tool_hook.jsonl": ["H07"],
    "core_gate_background.jsonl": ["B02"],
    "cadence_shadow": ["P15"],
}


@pytest.mark.stage0_case("S0-07c")
@pytest.mark.parametrize(
    "scenario", ["prompt", "sessionstart", "stop", "logger", "bash", "agent", "grep"]
)
def test_s0_07c_source_census_on_main(run: s.RunFolder, scenario: str) -> None:
    """Census, a setup step for S0-07 run on main by design (G-main's must-fail rule not applied)."""
    from test_s0_04_07_counts import SCENARIOS  # pyright: ignore[reportMissingImports]

    fn, k = SCENARIOS[scenario]
    c = run.case(f"s0_07c_{scenario}")
    try:
        fn(c, k)
    except AssertionError as exc:
        if "SETUP" in str(exc):
            raise
    found = {src: (c.store_dir / src).exists() for src in SOURCES}
    out = os.environ.get("AELF_S0_CENSUS_OUT")
    if out:
        with open(out, "a") as fh:
            fh.write(json.dumps({"scenario": scenario, "sources": found}) + "\n")
    assert isinstance(found, dict)


@pytest.mark.stage0_case("S0-08")
@pytest.mark.parametrize(
    ("scenario", "rid", "log"),
    [
        ("prompt", "H01", "hook_audit.jsonl"),
        ("bash", "H07", "telemetry/search_tool_hook.jsonl"),
        ("sessionstart", "B05", "hook_audit.jsonl"),
        ("stop", "P15", "cadence_shadow"),
    ],
)
def test_s0_08_move_log_out_and_back(
    run: s.RunFolder, scenario: str, rid: str, log: str
) -> None:
    from test_s0_04_07_counts import SCENARIOS  # pyright: ignore[reportMissingImports]

    fn, k = SCENARIOS[scenario]
    c = run.case(f"s0_08_{scenario}")
    fn(c, k)
    path = c.store_dir / log
    s.setup_ok(path.exists(), f"{log} exists after the scenario")
    before = c.status().group.cell(rid, "delivered")
    assert s.count_of(before) is not None, f"{rid} delivered {before!r}"
    aside = s.move_out(path, c.dir / "aside")
    g = c.status().group
    assert g.cell(rid, "delivered") == f"log missing: {path}"
    aside.rename(path)
    assert c.status().group.cell(rid, "delivered") == before


@pytest.mark.stage0_case("S0-08")
def test_s0_08_f02_audit_moved_shows_never_fired(run: s.RunFolder) -> None:
    c = run.case("s0_08f02").seeded()
    on = {"AELFRICE_FEEDBACK_SENTIMENT_NEGATIVE": "1"}
    c.ups(s.QUERY, over=on)
    c.ups("no, that is wrong, stop doing that", over=on)
    g = c.status(over=on).group
    assert s.count_of(g.cell("F02", "ran")) is not None
    s.move_out(c.store_dir / AUDIT, c.dir / "aside")
    g = c.status(over=on).group
    for col in ("ran", "delivered", "matched while off"):
        assert g.cell("F02", col) == "never fired", f"F02 {col}"


@pytest.mark.stage0_case("S0-08b")
def test_s0_08b_counters_log_moved_resets_every_row(run: s.RunFolder) -> None:
    c = run.case("s0_08b").seeded()
    for i in range(3):
        c.ups(f"{s.QUERY} {i}")
    s.setup_ok(
        len(s.delivering(s.audit_rows(c.store_dir, "user_prompt_submit"))) == 3,
        "3 delivering rows",
    )
    g = c.status().group
    s.assert_count(g.cell("H01", "ran"), 3, "H01 ran")
    s.assert_count(g.cell("H01", "delivered"), 3, "H01 delivered")
    log = c.store_dir / "feature_counters.jsonl"
    aside = s.move_out(log, c.dir / "aside")
    st = c.status()
    assert st.rc == 0
    _all_never_fired(st.group, "counters log moved")
    aside.rename(log)
    g = c.status().group
    s.assert_count(g.cell("H01", "ran"), 3, "H01 ran restored")
    s.assert_count(g.cell("H01", "delivered"), 3, "H01 delivered restored")
