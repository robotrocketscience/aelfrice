"""Stage 0 checks S0-10 (dates), S0-11 (the 7-day window), and S0-12 (audit off).

The clock shim (tests/stage0/shim) moves each
shifted fire's clock by `R11C_SHIFT_DAYS` days.
"""

from __future__ import annotations

import _s0 as s  # pyright: ignore[reportMissingImports]
import pytest

pytestmark = pytest.mark.timeout(1800)

DAY = 1.0
MIN = 60.0 / 86400.0


def _same_utc_day(fn):  # type: ignore[no-untyped-def]
    """Run `fn` and fail as void when the UTC date changed while it ran (S0-16's rule)."""
    d0 = s.utc_today()
    out = fn()
    if s.utc_today() != d0:
        pytest.fail("case void: the run straddled a UTC date change; rerun")
    return out


@pytest.mark.stage0_case("S0-10")
def test_s0_10_dated_cells_on_a_young_store(run: s.RunFolder) -> None:
    c = run.case("s0_10young").seeded()

    def go() -> s.Status:
        for i in range(2):
            c.ups(f"{s.QUERY} {i}")
        return c.status()

    g = _same_utc_day(go).group
    today = s.utc_today()
    s.assert_dated(g.cell("H01", "ran"), 2, "H01 ran", frm=today, to=today)
    s.assert_dated(g.cell("H01", "delivered"), 2, "H01 delivered", frm=today, to=today)


@pytest.mark.stage0_case("S0-10")
def test_s0_10_two_dates_with_the_shim(run: s.RunFolder) -> None:
    c = run.case("s0_10shim").seeded()
    for i in range(2):
        c.ups(f"{s.QUERY} old {i}", shift_days=-3 * DAY)
    c.ups(s.QUERY)
    rows = s.audit_rows(c.store_dir, "user_prompt_submit")
    old = s.utc_date_days_ago(3)
    s.setup_ok(
        s.ts_date(rows[0].get("ts")) == old,
        "the shimmed rows carry the date 3 days back",
    )
    g = c.status().group
    s.assert_dated(g.cell("H01", "ran"), 3, "H01 ran", frm=old, to=s.utc_today())
    s.assert_dated(
        g.cell("H01", "delivered"), 3, "H01 delivered", frm=old, to=s.utc_today()
    )


@pytest.mark.stage0_case("S0-10")
def test_s0_10_rotation_from_is_oldest_kept_row(run: s.RunFolder) -> None:
    c = run.case("s0_10rot").seeded()
    c.write_toml("[hook_audit]\nmax_bytes = 4000\n")
    for i in range(4):
        c.ups(f"{s.QUERY} {i}")
    rows = s.audit_rows(c.store_dir, "user_prompt_submit")
    dl = s.delivering(rows)
    s.setup_ok(
        (c.store_dir / "hook_audit.jsonl.1").exists() and dl,
        "rotated with delivering rows kept",
    )
    g = c.status().group
    s.assert_count(g.cell("H01", "ran"), 4, "H01 ran")
    s.assert_dated(
        g.cell("H01", "delivered"), len(dl), "H01 delivered", frm=s.ts_date(dl[0]["ts"])
    )


@pytest.mark.stage0_harness("up to 1,400 hook fires in one test")
@pytest.mark.stage0_case("S0-10")
def test_s0_10_ring_drops_the_shifted_records(run: s.RunFolder) -> None:
    c = run.case("s0_10ring").seeded(lock=False)
    d0 = s.utc_today()
    for i in range(200):
        r = c.fire(
            "aelf-search-tool-hook",
            "PreToolUse:Bash",
            "grep -rn migration .",
            sid=f"r{i}",
            shift_days=-3 * DAY,
        )
        s.setup_ok(r.returncode == 0, "shifted Bash search exits 0")
    ring = c.store_dir / "telemetry" / "search_tool_hook.jsonl"
    n = 0
    while True:
        rows = s.jsonl(ring)
        if len(rows) >= 1000 and all(s.ts_date(x.get("timestamp")) == d0 for x in rows):
            break
        r = c.fire(
            "aelf-search-tool-hook",
            "PreToolUse:Bash",
            "grep -rn migration .",
            sid=f"q{n}",
        )
        n += 1
        s.setup_ok(n < 1400, "the ring dropped every shifted record within 1,400 fires")
    if s.utc_today() != d0:
        pytest.fail("case void: the ring part straddled a UTC date change; rerun")
    g = c.status().group
    frm = s.cell_dates(g.cell("H07", "delivered"))
    assert frm is not None and frm[0] == d0, g.cell("H07", "delivered")


@pytest.mark.stage0_case("S0-10")
@pytest.mark.stage0_case("S0-11")
def test_s0_11_window_boundary_and_full_window_bare(run: s.RunFolder) -> None:
    c = run.case("s0_11").seeded()
    c.ups(f"{s.QUERY} real")
    c.ups(f"{s.QUERY} outside", shift_days=-(7 * DAY + MIN))
    c.ups(f"{s.QUERY} inside", shift_days=-(7 * DAY - MIN))
    lines = s.counter_lines(c.store_dir, "H01", "ran")
    rows = s.audit_rows(c.store_dir, "user_prompt_submit")
    s.setup_ok(len(rows) == 3, f"all 3 audit rows on disk, got {len(rows)}")
    if len(lines) < 3:
        pytest.fail(
            "case void: the oldest fire's counters line or audit row is gone; rerun (S0-11)"
        )
    g = c.status().group
    s.assert_bare(g.cell("H01", "ran"), 2, "H01 ran")
    s.assert_bare(g.cell("H01", "delivered"), 2, "H01 delivered")


@pytest.mark.stage0_case("S0-12")
def test_s0_12_audit_off_then_on(run: s.RunFolder) -> None:
    c = run.case("s0_12").seeded()
    for i in range(5):
        c.ups(f"{s.QUERY} {i}", over={"AELFRICE_HOOK_AUDIT": "0"} if i >= 3 else None)
    rows = s.audit_rows(c.store_dir)
    s.setup_ok(len(rows) == 3, f"hook_audit.jsonl holds 3 rows, got {len(rows)}")
    off = c.status(over={"AELFRICE_HOOK_AUDIT": "0"}).group
    s.assert_count(off.cell("H01", "ran"), 5, "H01 ran, audit off")
    assert off.cell("H01", "delivered") == "log off"
    assert off.cell("G01", "state") == "off"
    for rid in ("P10",):
        for col in ("ran", "delivered"):
            assert off.cell(rid, col) == "never fired", (
                f"{rid} {col} with the audit off"
            )
    on = c.status().group
    s.assert_count(on.cell("H01", "ran"), 5, "H01 ran, audit on")
    s.assert_dated(
        on.cell("H01", "delivered"),
        3,
        "H01 delivered",
        frm=s.ts_date(rows[0]["ts"]),
        to=s.utc_today(),
    )
    for rid in ("L11", "L12", "F01", "A03"):
        s.assert_dated(on.cell(rid, "delivered"), 0, f"{rid} delivered")
