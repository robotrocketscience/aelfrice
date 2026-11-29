"""Stage 0 check S0-13: the mark column.

ACCEPTANCE.md draft 14 S0-13; mark rule in DESIGN.md section 10.11. Each
case runs on a fresh store whose fake home holds a copy of the settings
file a sealed `aelf setup` wrote (ruling 4; R9 review C42).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import _s0 as s  # pyright: ignore[reportMissingImports]
import _scen as sc  # pyright: ignore[reportMissingImports]
import pytest

pytestmark = pytest.mark.timeout(900)


@pytest.fixture
def settings_copy(run: s.RunFolder) -> Path:
    """The user settings file one sealed `aelf setup` writes."""
    c = run.case("s0_13setup")
    c.work = run.root / "git" / "s0_13setup_work"
    c.work.mkdir(parents=True, exist_ok=True)
    sc.handwritten_git(c.work)
    c.onboard()
    r = sc.sealed_setup(c)
    s.setup_ok(r.returncode == 0, f"sealed aelf setup: {r.stderr[-300:]}")
    path = c.home / ".claude" / "settings.json"
    s.setup_ok(path.exists(), "setup wrote the settings file")
    return path


def _case(run: s.RunFolder, name: str, settings: Path) -> s.Case:
    c = run.case(name).seeded()
    dest = c.home / ".claude" / "settings.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(settings, dest)
    return c


def _main_rc(c: s.Case) -> int:
    return 0  # main's `aelf status` exits 0 on every store these cases build (out_setups16 S0-12, S0-13)


@pytest.mark.stage0_case("S0-13")
def test_s0_13_registered_never_fired_h07_is_marked(
    run: s.RunFolder, settings_copy: Path
) -> None:
    c = _case(run, "s0_13a", settings_copy)
    g = c.status().group
    assert g.cell("H07", "state") == "set on, registered"
    assert g.cell("H07", "ran") == "never fired"
    assert g.cell("H07", "mark") == "suspect"


@pytest.mark.stage0_case("S0-13")
def test_s0_13_h07_after_one_bash_search_is_not_marked(
    run: s.RunFolder, settings_copy: Path
) -> None:
    c = _case(run, "s0_13b", settings_copy)
    r = c.fire(
        "aelf-search-tool-hook", "PreToolUse:Bash", "grep -rn migration .", sid="b1"
    )
    s.setup_ok(r.returncode == 0, "Bash search exits 0")
    g = c.status().group
    s.assert_count(g.cell("H07", "ran"), 1, "H07 ran")
    assert g.cell("H07", "mark") == "-"


@pytest.mark.stage0_case("S0-13")
def test_s0_13_unregistered_h07_never_fired_is_marked(
    run: s.RunFolder, settings_copy: Path
) -> None:
    c = _case(run, "s0_13c", settings_copy)
    n = sc.drop_entries(
        c.home / ".claude" / "settings.json",
        "PreToolUse",
        "aelf-search-tool-hook",
        matcher="Bash",
    )
    s.setup_ok(n >= 1, "H07's Bash entry removed")
    g = c.status().group
    assert g.cell("H07", "state") == "set on, not registered"
    assert g.cell("H07", "mark") == "suspect"


@pytest.mark.stage0_case("S0-13")
def test_s0_13_h03_runs_and_delivers_nothing_is_not_marked(
    run: s.RunFolder, settings_copy: Path
) -> None:
    c = _case(run, "s0_13d", settings_copy)
    r = c.fire("aelf-stop-hook", "Stop", "done", sid="d1")
    s.setup_ok(
        r.returncode == 0 and r.stdout == "", "the Stop fire exits 0 and prints nothing"
    )
    c.wait_no_cwd_procs()
    g = c.status().group
    s.assert_count(g.cell("H03", "ran"), 1, "H03 ran")
    s.assert_count(g.cell("H03", "delivered"), 0, "H03 delivered")
    assert g.cell("H03", "mark") == "-"


@pytest.mark.stage0_case("S0-13")
def test_s0_13_h05_set_off_not_marked(run: s.RunFolder, settings_copy: Path) -> None:
    c = _case(run, "s0_13e", settings_copy)
    g = c.status().group
    assert g.cell("H05", "state").startswith("set off")
    assert g.cell("H05", "mark") == "-"


@pytest.mark.stage0_case("S0-13")
def test_s0_13_ran_zero_h07_is_marked(run: s.RunFolder, settings_copy: Path) -> None:
    c = _case(run, "s0_13f", settings_copy)
    r = c.fire(
        "aelf-search-tool-hook",
        "PreToolUse:Bash",
        "grep -rn migration .",
        sid="f1",
        shift_days=-8,
    )
    s.setup_ok(r.returncode == 0, "shimmed Bash search exits 0")
    rows = s.jsonl(c.store_dir / "telemetry" / "search_tool_hook.jsonl")
    s.setup_ok(
        rows and s.ts_date(rows[0].get("timestamp")) == s.utc_date_days_ago(8),
        "record dated 8 days back",
    )
    g = c.status().group
    ran = g.cell("H07", "ran")
    assert s.count_of(ran) == 0, f"H07 ran {ran!r}"
    assert g.cell("H07", "mark") == "suspect"


@pytest.mark.stage0_case("S0-13")
def test_s0_13_out_of_reach_rows_never_marked(
    run: s.RunFolder, settings_copy: Path
) -> None:
    c = _case(run, "s0_13g", settings_copy)
    g = c.status().group
    for rid in s.OOR_BOTH:
        assert g.cell(rid, "mark") == "-", f"{rid} marked"
    assert g.cell("B08", "state") == "off", "B08 is read with the update check off only"


@pytest.mark.stage0_case("S0-13")
def test_s0_13_switched_off_counter_not_marked(
    run: s.RunFolder, settings_copy: Path
) -> None:
    c = _case(run, "s0_13h", settings_copy)
    c.write_toml("[feature_counters]\nk05 = false\n")
    g = c.status().group
    assert g.cell("H07", "state") == "set on, registered"
    assert g.cell("H07", "ran") == "never fired"
    assert g.cell("H07", "mark") == "-"


@pytest.mark.stage0_case("S0-13")
def test_s0_13_opted_out_h07_not_marked(run: s.RunFolder, settings_copy: Path) -> None:
    c = _case(run, "s0_13i", settings_copy)
    opt = c.home / ".aelfrice" / "opt-out-hooks.json"
    opt.parent.mkdir(parents=True, exist_ok=True)
    opt.write_text(json.dumps({"opt_out": ["search_tool_bash"]}))
    st = c.status()
    g = st.group
    assert g.cell("H07", "state").startswith("set off")
    assert g.cell("H07", "mark") == "-"
    assert st.rc == _main_rc(c)
