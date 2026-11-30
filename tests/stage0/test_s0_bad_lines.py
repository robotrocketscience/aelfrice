"""Stage 0: bad counters lines, unreadable logs, and a failed peer read.

`aelf status` treats any line it can't parse or date as a bad line: it
skips it, exits 0, and prints the table. A counters line dated past year
9999, a hook audit line nested deeper than the JSON reader can follow, and
a counters log it can't open are all bad input, never a crash. The day's
first hook run trims the counters log and drops every line it can't date.
A search whose show-conflicts step raises before anything prints writes no
L15 delivered line.

Status also takes a log line whose fields have the wrong type, a hook
audit line dated past year 9999, and a config file nested too deeply to
parse as bad input. It counts no line dated after the current UTC day,
prints every store-list path even when it can't be encoded, and under a
malformed config prints main's stderr.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import _s0 as s  # pyright: ignore[reportMissingImports]
import _scen as sc  # pyright: ignore[reportMissingImports]
import pytest

pytestmark = pytest.mark.timeout(900)

# 9999-12-31 23:30 at UTC-01:00 is 10000-01-01 00:30 UTC.
PAST_9999 = "9999-12-31T23:30:00-01:00"
NESTED = "[" * 200_000 + "]" * 200_000
DEEP_TOML = "x = " + "[" * 5_000 + "]" * 5_000 + "\n"
MALFORMED_TOML = "[feature_counters\nk02 = = yes\n[print_mode\n"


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


def _stamp(days: float = 0) -> str:
    """A UTC time `days` from now, in the counters log's own format."""
    when = dt.datetime.now(dt.UTC) + dt.timedelta(days=days)
    return when.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


@pytest.mark.stage0_case("S0-01")
def test_s0_01_status_survives_an_audit_line_dated_past_9999(run: s.RunFolder) -> None:
    c = run.case("s0_bl_aud9999").seeded()
    _fired(c)
    audit = c.store_dir / "hook_audit.jsonl"
    s.setup_ok(audit.exists(), "the fire wrote hook_audit.jsonl")
    # Status reads the audit log only once the counters log has lines.
    line = {"hook": "user_prompt_submit", "ts": PAST_9999, "rendered_block": "x"}
    audit.write_text(json.dumps(line) + "\n")
    _status_ok(c, "the only hook_audit.jsonl line is dated past 9999")


@pytest.mark.stage0_case("S0-01")
def test_s0_01_status_skips_turn_log_lines_with_wrong_types(run: s.RunFolder) -> None:
    c = run.case("s0_bl_turntype").seeded()
    _fired(c)
    turns = c.dir / "turns"
    turns.mkdir()
    now = _stamp()
    _append(
        _log(c),
        json.dumps(
            {
                "feature": "H04",
                "event": "ran",
                "ts": now,
                "turn_log_dir": str(turns),
                "session": "s1",
            }
        ),
    )
    _append(
        turns / "turns.jsonl",
        json.dumps({"role": "user", "session_id": "s1", "ts": now}),
    )
    before = _rows(_status_ok(c, "before the wrong-typed lines"))
    _append(
        turns / "turns.jsonl",
        *(
            json.dumps({"role": role, "session_id": sid, "ts": ts})
            for role, sid, ts in (
                ("user", ["s1"], now),
                ("user", {"s": "s1"}, now),
                (["user"], "s1", now),
                ("user", "s1", [now]),
            )
        ),
    )
    after = _rows(_status_ok(c, "turn log lines whose fields have the wrong type"))
    assert after == before, (
        "status counted a turn log line whose fields have the wrong type"
    )


@pytest.mark.stage0_case("S0-01")
def test_s0_01_status_treats_a_deeply_nested_config_as_malformed(
    run: s.RunFolder,
) -> None:
    c = run.case("s0_bl_deeptoml").seeded()
    _fired(c)
    c.write_toml(MALFORMED_TOML)
    ref = c.aelf("status")
    s.setup_ok(ref.returncode == 0, f"status under a malformed config: {ref.stderr}")
    c.write_toml(DEEP_TOML)
    r = c.aelf("status")
    assert r.returncode == 0, f"aelf status exited {r.returncode}: {r.stderr[-400:]}"
    assert "Traceback" not in r.stderr, f"traceback on stderr: {r.stderr[-400:]}"
    assert r.stdout == ref.stdout, (
        "status reads a deeply nested config differently from a malformed one"
    )


@pytest.mark.stage0_case("S0-01")
def test_s0_01_status_counts_no_line_dated_after_today(run: s.RunFolder) -> None:
    c = run.case("s0_bl_future").seeded()
    _fired(c)
    before = _rows(_status_ok(c, "before the future lines"))
    later = _stamp(2)
    _append(
        _log(c),
        *(
            json.dumps({"feature": f, "event": e, "ts": ts})
            for ts in (later, "9999-12-31T23:59:59Z")
            for f, e in (("H01", "ran"), ("H01", "delivered"), ("B01", "ran"))
        ),
    )
    after = _rows(_status_ok(c, "counters lines dated after today"))
    assert after == before, "status counted a line dated after the current UTC day"


@pytest.mark.stage0_case("S0-09")
def test_s0_09_all_stores_prints_a_path_it_cannot_encode(run: s.RunFolder) -> None:
    c = run.case("s0_bl_surrogate").seeded()
    _fired(c)
    stores = c.home / ".aelfrice" / "stores.jsonl"
    s.setup_ok(s.jsonl(stores), "the fire joined the store list")
    # json.dumps writes the lone surrogate as the six-character escape.
    path = str(c.dir / "o3_x\ud800y" / "memory.db")
    _append(stores, json.dumps({"path": path, "ts": _stamp()}))
    r = c.aelf("status", "--all-stores")
    assert r.returncode == 0, (
        f"aelf status --all-stores exited {r.returncode}: {r.stderr[-400:]}"
    )
    assert "Traceback" not in r.stderr, f"traceback on stderr: {r.stderr[-400:]}"
    assert "o3_x" in r.stdout, "the listed store's path isn't printed"


@pytest.mark.stage0_case("S0-01")
def test_s0_01_malformed_config_status_stderr_matches_main(run: s.RunFolder) -> None:
    c = run.case("s0_bl_cfgwarn").seeded()
    c.write_toml(MALFORMED_TOML)
    real = s.BIN
    try:
        s.BIN = s.main_bin()  # c.aelf builds argv from s.BIN
        ref = c.aelf("status")
    finally:
        s.BIN = real
    s.setup_ok(ref.returncode == 0, f"main's status exits 0: {ref.stderr}")
    r = c.aelf("status")
    assert r.returncode == 0, f"aelf status exited {r.returncode}: {r.stderr[-400:]}"
    assert r.stderr == ref.stderr, (
        f"status stderr under a malformed config differs from main's: {r.stderr!r}"
    )
