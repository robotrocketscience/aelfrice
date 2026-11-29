"""Stage 0 checks S0-17 (counters change no hook output) and S0-21 (retention).

ACCEPTANCE.md draft 14. The stamp file is `feature_counters.trimmed` beside
the store, holding the UTC date of the day's first hook run (DESIGN.md
section 3).
"""

from __future__ import annotations

import json

import _s0 as s  # pyright: ignore[reportMissingImports]
import _scen as sc  # pyright: ignore[reportMissingImports]
import pytest

pytestmark = pytest.mark.timeout(1500)

STAMP = "feature_counters.trimmed"
STAGES = [f"K{i:02d}" for i in range(1, 11)]


def _fire_copy(
    run: s.RunFolder, seed: s.Case, stage: str, name: str, off: bool
) -> tuple[str, str, int, s.Case]:
    c = run.case(name)
    s.copy_store(seed, c)
    env = dict(sc.STAGE_ENV.get(stage, {}))
    if off:
        env[s.STAGE_SETTING[stage][0]] = "0"
    r = sc.stage_fire(c, stage, 0, sid="s17", over=env)
    c.wait_no_cwd_procs()
    return r.stdout, r.stderr.replace(str(c.dir), "<case>"), r.returncode, c


@pytest.mark.stage0_case("S0-17")
@pytest.mark.parametrize("stage", STAGES)
def test_s0_17_counters_change_no_hook_output(run: s.RunFolder, stage: str) -> None:
    seed = run.case(f"s0_17seed_{stage.lower()}").seeded()
    arms: dict[bool, list[tuple[str, str, int, s.Case]]] = {}
    for off in (False, True):
        arms[off] = [
            _fire_copy(
                run,
                seed,
                stage,
                f"s0_17_{stage.lower()}_{'off' if off else 'on'}{i}",
                off,
            )
            for i in range(2)
        ]
        a, b = arms[off]
        if a[:3] != b[:3]:
            pytest.fail(
                f"case void: {stage} isn't deterministic on its payload ({'off' if off else 'on'} arm); pick another payload"
            )
    outs = {x[:3] for arm in arms.values() for x in arm}
    assert len(outs) == 1, f"{stage}: counters on and off give different output"
    for _, _, _, c in arms[False]:
        # DESIGN.md section 10.9: `finished` lines are K11's, written by the
        # helpers, so only the stage's own events count here (B05's warm-child
        # `finished` line isn't a K03 line).
        lines = [
            ln
            for ln in s.counter_lines(c.store_dir)
            if ln.get("feature") in s.STAGE_ROWS[stage]
            and ln.get("event") != "finished"
        ]
        assert lines, (
            f"{stage}: the counters-on fire wrote no line for {s.STAGE_ROWS[stage][:4]}"
        )


# ---------------------------------------------------------------- S0-21


def _stamp(c: s.Case) -> str:
    p = c.store_dir / STAMP
    return p.read_text().strip() if p.exists() else ""


def _dated_lines(c: s.Case) -> list[str]:
    return [s.ts_date(ln.get("ts")) for ln in s.counter_lines(c.store_dir)]


@pytest.mark.stage0_case("S0-21")
def test_s0_21_retention_and_reset(run: s.RunFolder) -> None:
    c = run.case("s0_21").seeded()
    c.fire("aelf-session-start-hook", "SessionStart", sid="r0", shift_days=-8)
    c.wait_no_cwd_procs()
    assert _stamp(c) == s.utc_date_days_ago(8)
    for shift in (-8, -6, None):
        c.ups(f"{s.QUERY} {shift}", shift_days=shift)
        want = s.utc_today() if shift is None else s.utc_date_days_ago(-shift)
        assert _stamp(c) == want, f"stamp after the {shift} fire"
    cutoff = s.utc_date_days_ago(7)
    dates = _dated_lines(c)
    assert all(d >= cutoff for d in dates), dates
    assert s.utc_date_days_ago(6) in dates and s.utc_today() in dates
    g = c.status().group
    s.assert_count(g.cell("H01", "ran"), 2, "H01 ran")
    assert g.cell("H02", "ran") == "never fired"


def _aged_store(run: s.RunFolder, name: str) -> s.Case:
    c = run.case(name).seeded()
    c.ups(f"{s.QUERY} old", shift_days=-7)
    c.ups(f"{s.QUERY} recent", shift_days=-1)
    dates = [
        s.ts_date(r.get("ts")) for r in s.audit_rows(c.store_dir, "user_prompt_submit")
    ]
    s.setup_ok(
        s.utc_date_days_ago(7) in dates and s.utc_date_days_ago(1) in dates,
        "the -7 d and -1 d fires' audit rows carry those dates",
    )
    assert s.utc_date_days_ago(7) in _dated_lines(c), (
        "the -7 d line is kept by the -1 d fire"
    )
    s.wait_next_utc_second()
    return c


@pytest.mark.stage0_case("S0-21")
@pytest.mark.parametrize("stage", STAGES)
def test_s0_21_switches_aside_trim_runs(run: s.RunFolder, stage: str) -> None:
    c = _aged_store(run, f"s0_21sw_{stage.lower()}")
    env = {**sc.STAGE_ENV.get(stage, {}), s.STAGE_SETTING[stage][0]: "0"}
    sc.stage_fire(c, stage, 1, sid="sw", over=env)
    c.wait_no_cwd_procs()
    assert _stamp(c) == s.utc_today()
    assert s.utc_date_days_ago(7) not in _dated_lines(c), (
        f"{stage} with its setting off didn't trim"
    )


@pytest.mark.stage0_case("S0-21")
def test_s0_21_same_day_no_second_trim(run: s.RunFolder) -> None:
    c = run.case("s0_21same").seeded()
    c.ups(f"{s.QUERY} 1")
    log = c.store_dir / "feature_counters.jsonl"
    before = log.read_bytes()
    assert (c.store_dir / STAMP).exists(), "no stamp after the day's first run"
    stamp = (c.store_dir / STAMP).read_bytes()
    c.ups(f"{s.QUERY} 2")
    assert log.read_bytes().startswith(before)
    assert (c.store_dir / STAMP).read_bytes() == stamp


@pytest.mark.stage0_case("S0-21")
def test_s0_21_who_trims(run: s.RunFolder) -> None:
    c = _aged_store(run, "s0_21who")
    deps = sc.peer_store(c)
    pe = sc.peer_env(deps)
    ids = c.belief_ids("%migration%")
    stamp0 = _stamp(c)
    old = s.utc_date_days_ago(7)
    calls = [
        (["search", "migration check"], None),
        (["status"], None),
        (["confirm", ids[0]], None),
        (["search", "migration check"], pe),
        (["reason", "migration check"], pe),
        (["graph", "--seed-id", ids[0]], pe),
        (["export-canvas", "--seed-id", ids[0]], pe),
    ]
    for args, over in calls:
        r = c.aelf(*args, over=over)
        s.setup_ok(r.returncode == 0, f"aelf {args[0]} exits 0")
        assert old in _dated_lines(c) and _stamp(c) == stamp0, f"aelf {args[0]} trimmed"
    arch = c.dir / "arch.jsonl"
    arch.write_text(
        json.dumps({"role": "user", "text": "deploy rsync step", "session_id": "x"})
        + "\n"
    )
    c.aelf("ingest-transcript", str(arch))
    assert old in _dated_lines(c) and _stamp(c) == stamp0, "a helper run trimmed"
    c.ups(s.QUERY)
    assert old not in _dated_lines(c) and _stamp(c) == s.utc_today()


@pytest.mark.stage0_case("S0-21")
def test_s0_21_k10_trims(run: s.RunFolder) -> None:
    c = _aged_store(run, "s0_21k10")
    sc.stage_fire(c, "K10")
    assert s.utc_date_days_ago(7) not in _dated_lines(c)
    assert _stamp(c) == s.utc_today()


@pytest.mark.stage0_case("S0-21")
def test_s0_21_concurrent_part_reported_only(run: s.RunFolder) -> None:
    pytest.fail(
        "setup not run: two processes of 1,500 or more build fires each, a reported-only part (ACCEPTANCE.md S0-21); "
        "the harness has no Popen (repo policy), so the two writers need a build-time driver"
    )
