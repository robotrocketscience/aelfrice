"""Stage 0 checks S0-01, S0-02, and S0-16: the table's text and layout.

ACCEPTANCE.md draft 14 (stage 0); exact text from DESIGN.md section 10.11.
Each test fails on main a1087964a, where `aelf status` prints no table.
"""

from __future__ import annotations

import _s0 as s  # pyright: ignore[reportMissingImports]
import pytest

pytestmark = pytest.mark.timeout(600)


@pytest.mark.stage0_case("S0-01")
def test_s0_01_one_prompt_fire_prints_head_group_and_columns(run: s.RunFolder) -> None:
    c = run.case("s0_01").seeded()
    r = c.ups()
    s.setup_ok(len(r.stdout) > 0, "the store returns beliefs (non-empty block)")
    rows = s.audit_rows(c.store_dir, "user_prompt_submit")
    s.setup_ok(
        len(rows) == 1 and len(s.delivering(rows)) == 1,
        "1 delivering user_prompt_submit row",
    )
    today = s.utc_today()
    st = c.status()
    if st.features_line != f"features: last 7 days to {today} UTC":
        pytest.fail(
            f"features line {st.features_line!r}; the fire and status may straddle a UTC date change"
        )
    assert st.head[0].startswith("version:"), st.head
    assert st.head[1] == f"store:             {c.db}" or st.head[1].startswith(
        "store:"
    ), st.head
    assert st.head[-1] == "", "one empty line before the features line"
    assert st.head.count("") == 1, "exactly one empty line in the head"
    g = st.group
    assert g.raw_header == f"== {s.escape(str(c.db))} ==", g.raw_header
    assert [x.rstrip(" ") for x in s.split_cells(g.column_line)] == list(s.COLUMNS), (
        g.column_line
    )
    for rid, row in g.rows.items():
        if rid in s.HELPER_ROWS:
            assert row["finished"] != "-", f"{rid} finished cell is '-'"
        else:
            assert row["finished"] == "-", f"{rid} finished cell {row['finished']!r}"
        if rid == "F02":
            assert row["matched while off"] != "-", "F02 matched while off is '-'"
        else:
            assert row["matched while off"] == "-", (
                f"{rid} matched while off {row['matched while off']!r}"
            )
    assert g.cell("H01", "ran") == f"1 ({today}..{today})", g.cell("H01", "ran")


def _assert_layout(g: s.Group) -> None:
    lines = [g.column_line] + [g.rows[r].raw for r in g.order]
    split = [s.split_cells(ln) for ln in lines]
    for ln, cells in zip(lines, split):
        assert len(cells) == 8, f"{len(cells)} cells in {ln!r}"
        assert ln == ln.rstrip(" "), f"trailing space in {ln!r}"
    for col in range(7):
        widths = {len(cells[col]) for cells in split}
        assert len(widths) == 1, (
            f"column {s.COLUMNS[col]!r} isn't padded to one width: {sorted(widths)}"
        )
        widest = max(len(cells[col].rstrip(" ")) for cells in split)
        assert widths == {widest}, (
            f"column {s.COLUMNS[col]!r} padded past its widest cell"
        )


@pytest.mark.stage0_case("S0-02")
def test_s0_02_one_line_per_listed_row_in_order_with_layout(run: s.RunFolder) -> None:
    c = run.case("s0_02").seeded()
    c.ups()
    g = c.status().group
    expected = s.row_list()
    assert g.order == [rid for rid, _, _ in expected], (
        "table rows differ from the committed row list"
    )
    for rid, name, _ in expected:
        assert g.cell(rid, "name") == name, f"{rid} name {g.cell(rid, 'name')!r}"
    _assert_layout(g)


@pytest.mark.stage0_case("S0-02")
def test_s0_02_escape_case_store_path_with_bar_tab_and_trailing_space(
    run: s.RunFolder,
) -> None:
    c = run.case("s0_02e")
    odd = c.dir / "st|o\tre "
    odd.mkdir()
    db = odd / "memory.db"
    env = {"AELFRICE_DB": str(db)}
    r = c.aelf("onboard", str(c.fix), over=env)
    s.setup_ok(r.returncode == 0, f"onboard into the odd path: {r.stderr}")
    c.lock(over=env)
    c.ups(over=env)
    s.setup_ok(
        (odd / "hook_audit.jsonl").exists(), "hook_audit.jsonl beside the odd store"
    )
    s.move_out(odd / "hook_audit.jsonl", c.dir / "aside")
    st = c.status(over=env)
    g = st.group
    assert g.raw_header == f"== {s.escape(str(db))} ==", g.raw_header
    assert "\\|" in g.raw_header and "\\t" in g.raw_header, g.raw_header
    want = f"log missing: {odd / 'hook_audit.jsonl'}"
    assert g.cell("H01", "delivered") == want, g.cell("H01", "delivered")
    raw = s.split_cells(g.row("H01").raw)[4].rstrip(" ")
    assert raw == s.escape(want), raw
    for rid in g.order:
        for col in ("ran", "delivered", "finished", "matched while off"):
            cell = g.cell(rid, col)
            if cell.startswith("log missing: "):
                assert s.escape(cell) in g.row(rid).raw, (
                    f"{rid} {col} path isn't escaped"
                )
    _assert_layout(g)


@pytest.mark.stage0_case("S0-16")
def test_s0_16_two_status_runs_are_byte_identical(run: s.RunFolder) -> None:
    c = run.case("s0_16").seeded()
    for i in range(3):
        c.ups(f"{s.QUERY} {i}")
    a = c.aelf("status")
    b = c.aelf("status")
    s.setup_ok(a.returncode == 0 and b.returncode == 0, "both status runs exit 0")
    if a.stdout != b.stdout:
        st_a = s.parse_status(a.stdout, a.stderr, a.returncode)
        st_b = s.parse_status(b.stdout, b.stderr, b.returncode)
        if st_a.features_line != st_b.features_line:
            pytest.fail("the two runs straddled a UTC date change; rerun")
    assert a.stdout == b.stdout, "two status runs back to back differ"
    st = s.parse_status(a.stdout, a.stderr, a.returncode)
    s.assert_count(st.group.cell("H01", "ran"), 3, "H01 ran")
