"""Stage 0: bad counters lines, unreadable logs, and a failed peer read.

`aelf status` treats any line it can't parse or date as a bad line: it
skips it, exits 0, and prints the table. A counters line dated past year
9999, a hook audit line nested deeper than the JSON reader can follow, and
a counters log it can't open are all bad input, never a crash. The day's
first hook run trims the counters log and drops every line it can't date.
A search whose show-conflicts step raises before anything prints writes no
L15 delivered line.
"""

from __future__ import annotations

import json
from pathlib import Path

import _s0 as s  # pyright: ignore[reportMissingImports]
import _scen as sc  # pyright: ignore[reportMissingImports]
import pytest

pytestmark = pytest.mark.timeout(900)

# 9999-12-31 23:30 at UTC-01:00 is 10000-01-01 00:30 UTC.
PAST_9999 = "9999-12-31T23:30:00-01:00"
NESTED = "[" * 200_000 + "]" * 200_000


def _log(c: s.Case) -> Path:
    return c.store_dir / "feature_counters.jsonl"


def _append(path: Path, *lines: str) -> None:
    with path.open("a", encoding="utf-8") as fh:
        for ln in lines:
            fh.write(ln + "\n")


def _status_ok(c: s.Case, what: str) -> s.Status:
    r = c.aelf("status")
    assert r.returncode == 0, f"{what}: aelf status exited {r.returncode}: {r.stderr}"
    assert "Traceback" not in r.stderr, f"{what}: traceback on stderr: {r.stderr}"
    st = s.parse_status(r.stdout, r.stderr, r.returncode)
    st.group.row("H01")
    return st


def _fired(c: s.Case) -> None:
    r = sc.stage_fire(c, "K01", 0, sid="bl")
    s.setup_ok(r.returncode == 0, f"aelf-hook exits 0: {r.stderr}")
    s.setup_ok(s.counter_lines(c.store_dir), "the fire wrote counters lines")


def _rows(st: s.Status) -> list[str]:
    return [st.group.rows[rid].raw for rid in st.group.order]


@pytest.mark.stage0_case("S0-01")
def test_s0_01_status_survives_a_line_dated_past_9999(run: s.RunFolder) -> None:
    c = run.case("s0_bl_9999").seeded()
    _fired(c)
    before = _rows(_status_ok(c, "before the bad lines"))
    # One bad line per kind of row status dates: a hook row and a helper row.
    _append(
        _log(c),
        *(
            json.dumps({"feature": f, "event": e, "ts": PAST_9999})
            for f, e in (("H01", "ran"), ("H01", "delivered"), ("B01", "ran"))
        ),
    )
    after = _rows(_status_ok(c, "counters lines dated past 9999"))
    assert after == before, "status counted a line it can't date"


@pytest.mark.stage0_case("S0-01")
def test_s0_01_status_survives_a_deeply_nested_audit_line(run: s.RunFolder) -> None:
    c = run.case("s0_bl_nest").seeded()
    _fired(c)
    audit = c.store_dir / "hook_audit.jsonl"
    s.setup_ok(audit.exists(), "the fire wrote hook_audit.jsonl")
    before = _rows(_status_ok(c, "before the nested line"))
    _append(audit, NESTED)
    after = _rows(_status_ok(c, "a nested hook_audit.jsonl line"))
    assert after == before, "status counted a line it can't parse"


@pytest.mark.stage0_case("S0-01")
def test_s0_01_status_survives_an_unreadable_counters_log(run: s.RunFolder) -> None:
    c = run.case("s0_bl_000").seeded()
    _fired(c)
    log = _log(c)
    log.chmod(0o000)
    try:
        s.setup_ok(not _readable(log), "the counters log can't be opened")
        r = c.aelf("status")
    finally:
        log.chmod(0o600)
    assert r.returncode == 0, f"aelf status exited {r.returncode}: {r.stderr}"
    assert "Traceback" not in r.stderr, f"traceback on stderr: {r.stderr}"


def _readable(path: Path) -> bool:
    try:
        with path.open("rb"):
            return True
    except OSError:
        return False


@pytest.mark.stage0_case("S0-11")
def test_s0_11_trim_drops_lines_it_cannot_date(run: s.RunFolder) -> None:
    c = run.case("s0_bl_trim").seeded()
    _fired(c)
    stamp = c.store_dir / "feature_counters.trimmed"
    s.setup_ok(stamp.exists(), "the first fire wrote the trim stamp")
    bad = [
        json.dumps({"feature": "H01", "event": "ran", "ts": "not a time"}),
        json.dumps({"feature": "H01", "event": "ran"}),
        json.dumps({"feature": "H01", "event": "ran", "ts": PAST_9999}),
        "not json at all",
    ]
    _append(_log(c), *bad)
    # The stamp names the day of the last trim; an older day makes the next
    # hook run the day's first.
    stamp.write_text(s.utc_date_days_ago(1) + "\n")
    r = sc.stage_fire(c, "K01", 1, sid="bl2")
    s.setup_ok(r.returncode == 0, f"aelf-hook exits 0: {r.stderr}")
    s.setup_ok(
        stamp.read_text().strip() == s.utc_today(), "the second fire trimmed today"
    )
    left = _log(c).read_text(encoding="utf-8").splitlines()
    kept = [ln for ln in bad if ln in left]
    assert not kept, f"the trim kept lines it can't date: {kept}"


@pytest.mark.stage0_case("S0-04")
def test_s0_04_l15_failed_show_conflicts_writes_no_delivered(
    run: s.RunFolder,
) -> None:
    c = run.case("s0_bl_l15").seeded()
    c.extra_env.update(sc.peer_env(sc.peer_store(c)))
    r = c.aelf("search", "migration check")
    s.setup_ok(
        r.returncode == 0 and "[scope:peer]" in r.stdout,
        f"a plain search shows the peer's belief: {r.stdout}",
    )
    before = s.counter_lines(c.store_dir, "L15", "delivered")
    s.setup_ok(before, "the plain search wrote an L15 delivered line")
    # The test shim makes importing value_compare raise; only the
    # show-conflicts step imports it, after the peer read and before any
    # output.
    fault = {
        "AELF_SHOW_CONFLICTS": "1",
        "PYTHONPATH": str(s.SHIM),
        "S0_FAIL_IMPORT": "aelfrice.value_compare",
    }
    r = c.aelf("search", "migration check", over=fault)
    s.setup_ok(
        r.returncode != 0
        and r.stdout == ""
        and "S0_FAIL_IMPORT: aelfrice.value_compare" in r.stderr,
        f"the show-conflicts step raised before printing (exit {r.returncode}): "
        f"{r.stdout}{r.stderr[-400:]}",
    )
    after = s.counter_lines(c.store_dir, "L15", "delivered")
    assert len(after) == len(before), (
        f"a search that printed nothing wrote {len(after) - len(before)} "
        "L15 delivered line(s)"
    )
