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

Every counters line status reads, for counting or for finding the turn
log, gets the same type check and the same end-of-day date filter, so an
H04 line it can't use leaves the table as if the line were absent. A turn
log folder or a store path it can't encode doesn't stop status. The hook
audit, search telemetry, and feed logs each skip a line whose fields have
the wrong type.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
from typing import Any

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


@pytest.mark.stage0_main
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


def _h04_ran(ts: str, folder: object, session: object) -> str:
    return json.dumps(
        {
            "feature": "H04",
            "event": "ran",
            "ts": ts,
            "turn_log_dir": folder,
            "session": session,
        }
    )


def _user_turn(session: str, ts: str) -> str:
    return json.dumps({"role": "user", "session_id": session, "ts": ts})


@pytest.mark.stage0_case("S0-01")
def test_s0_01_status_skips_h04_lines_it_cant_use(run: s.RunFolder) -> None:
    c = run.case("s0_bl_h04bad").seeded()
    _fired(c)
    turns = c.dir / "turns"
    other = c.dir / "turns2"
    turns.mkdir()
    other.mkdir()
    now = _stamp()
    _append(_log(c), _h04_ran(now, str(turns), "s1"))
    _append(turns / "turns.jsonl", _user_turn("s1", now))
    _append(other / "turns.jsonl", _user_turn("s1", now), _user_turn("s2", now))
    base = _log(c).read_text(encoding="utf-8")
    first = _status_ok(c, "before the H04 lines status can't use")
    s.assert_count(first.group.cell("H04", "ran"), 1, "SETUP: H04 ran")
    s.assert_count(first.group.cell("H04", "delivered"), 1, "SETUP: H04 delivered")
    before = _rows(first)
    later = _stamp(2)
    bad = {
        "a list session": _h04_ran(now, str(other), ["s2"]),
        "a list turn_log_dir": _h04_ran(now, [str(other)], "s2"),
        "dated after today, a missing folder": _h04_ran(
            later, str(c.dir / "gone"), "s1"
        ),
        "dated after today, another folder": _h04_ran(later, str(other), "s2"),
    }
    diffs: list[str] = []
    for what, line in bad.items():
        _log(c).write_text(base + line + "\n", encoding="utf-8")
        st = _status_ok(c, f"an H04 ran line with {what}")
        if _rows(st) != before:
            diffs.append(f"{what}: H04 row {st.group.row('H04').raw!r}")
    _log(c).write_text(base, encoding="utf-8")
    assert not diffs, f"status used an H04 line it should skip: {diffs}"


@pytest.mark.stage0_case("S0-01")
def test_s0_01_status_survives_a_turn_log_dir_it_cannot_encode(
    run: s.RunFolder,
) -> None:
    c = run.case("s0_bl_h04surrogate").seeded()
    _fired(c)
    # json.dumps writes the lone surrogate as the six-character escape.
    _append(_log(c), _h04_ran(_stamp(), str(c.dir / "s2_x\ud800y"), "s1"))
    st = _status_ok(c, "an H04 turn_log_dir holding a lone surrogate")
    cell = st.group.cell("H04", "delivered")
    # The surrogate prints as its backslash escape, `\ud800`.
    want = f"log missing: {s.escape(str(c.dir))}/s2_x\\ud800y"
    assert cell == want, f"H04 delivered: {cell!r}, want {want!r}"


@pytest.mark.stage0_case("S0-09")
@pytest.mark.parametrize("args", [(), ("--all-stores",)], ids=["default", "all"])
def test_s0_09_status_prints_a_store_path_it_cannot_encode(
    run: s.RunFolder, args: tuple[str, ...]
) -> None:
    c = run.case(f"s0_bl_ffpath_{len(args)}")
    # The environment carries the path's 0xff byte as is. APFS refuses a
    # folder name that isn't UTF-8, so the store is missing.
    path = c.dir / ("s3_x" + os.fsdecode(b"\xff") + "y") / "memory.db"
    # The byte decodes to the lone surrogate U+DCFF, printed as `\udcff`.
    shown = f"{c.dir}/s3_x\\udcffy/memory.db"
    if args:
        # The store list names it too, so it gets a group.
        listing = c.home / ".aelfrice" / "stores.jsonl"
        listing.parent.mkdir(parents=True, exist_ok=True)
        listing.write_text(json.dumps({"path": str(path)}) + "\n", encoding="utf-8")
    over = {"AELFRICE_DB": str(path), "LC_ALL": "en_US.UTF-8"}
    r = c.aelf("status", *args, over=over)
    assert r.returncode == 0, (
        f"aelf status {' '.join(args)} exited {r.returncode}: {r.stderr[-400:]}"
    )
    assert "Traceback" not in r.stderr, f"traceback on stderr: {r.stderr[-400:]}"
    lines = r.stdout.splitlines()
    want = f"store:             {shown}"
    assert want in lines, f"no line {want!r}:\n{r.stdout[:600]}"
    if args:
        head = f"== {s.escape(str(c.dir))}/s3_x\\udcffy/memory.db =="
        assert head in lines, f"no group header {head!r}:\n{r.stdout[:900]}"
        nxt = lines[lines.index(head) + 1]
        assert nxt == "store missing", f"the store's group reads {nxt!r}"


def _head_lines(text: str) -> list[str]:
    return [
        ln for ln in text.splitlines() if ln.startswith(("store: ", "store rule: "))
    ]


@pytest.mark.stage0_main
@pytest.mark.stage0_case("S0-09")
def test_s0_09_paths_outside_cells_print_as_main_does(run: s.RunFolder) -> None:
    """The lines main prints, `store:` and `store rule:`, print main's text.

    With a backslash and a bar in the store path, both lines match main's,
    with and without `--all-stores`. The lines stage 0 adds, the all-stores
    group header and the `user store:` line, keep the table cells' escapes.
    """
    c = run.case("s0_bl_rawpath")
    store = c.dir / "s3_a\\b|c" / "memory.db"
    user = c.dir / "s3_u\\v|w" / "user.db"
    store.parent.mkdir()
    user.parent.mkdir()
    over = {"AELFRICE_DB": str(store), "AELFRICE_USER_DB": str(user)}
    r = c.aelf("onboard", str(c.fix), over=over)
    s.setup_ok(r.returncode == 0, f"aelf onboard: {r.stderr[-400:]}")
    r = sc.stage_fire(c, "K01", 0, sid="bl", over=over)
    s.setup_ok(r.returncode == 0, f"aelf-hook exits 0: {r.stderr[-400:]}")
    listed = [
        str(x.get("path")) for x in s.jsonl(c.home / ".aelfrice" / "stores.jsonl")
    ]
    s.setup_ok(str(store) in listed, f"the fire joined the store list: {listed}")
    real = s.BIN
    try:
        s.BIN = s.main_bin()  # c.aelf builds argv from s.BIN
        ref = c.aelf("status", over=over)
    finally:
        s.BIN = real
    s.setup_ok(ref.returncode == 0, f"main's status exits 0: {ref.stderr[-400:]}")
    want = _head_lines(ref.stdout)
    s.setup_ok(
        len(want) == 2 and want[0].endswith(str(store)),
        f"main prints the store and rule lines: {want}",
    )
    diffs: list[str] = []
    for args in ((), ("--all-stores",)):
        r = c.aelf("status", *args, over=over)
        assert r.returncode == 0, (
            f"aelf status {args} exited {r.returncode}: {r.stderr}"
        )
        got = _head_lines(r.stdout)
        if got != want:
            diffs.append(f"status {' '.join(args)}: {got}, main {want}")
    lines = r.stdout.splitlines()
    if f"== {s.escape(str(store))} ==" not in lines:
        diffs.append("no group header with the store path in its cell escapes")
    head = f"user store: {s.escape(str(user))} | locks: "
    if not any(ln.startswith(head) for ln in lines):
        diffs.append("no user store line with the path in its cell escapes")
    assert not diffs, f"store and rule lines or added lines differ: {diffs}"


@pytest.mark.stage0_main
@pytest.mark.stage0_case("S0-09")
def test_s0_09_marker_rule_line_prints_as_main_does(run: s.RunFolder) -> None:
    """A `.aelfrice.toml` marker picks the store, so `store rule:` names the
    marker file; in a folder holding a backslash and a bar, the `store:`
    and `store rule:` lines match main's, with and without `--all-stores`.
    """
    c = run.case("s0_bl_marker")
    proj = c.dir / "s4_a\\b|c"
    proj.mkdir()
    marker = c.write_toml('[store]\npath = "store"\n', folder=proj)
    store = proj / "store" / "memory.db"
    kw: dict[str, Any] = {"cwd": proj, "unset": ("AELFRICE_DB",)}
    r = c.aelf("onboard", str(c.fix), **kw)
    s.setup_ok(r.returncode == 0, f"aelf onboard: {r.stderr[-400:]}")
    s.setup_ok(store.is_file(), "the marker's store was created")
    c.stores_used.add(store)
    real = s.BIN
    try:
        s.BIN = s.main_bin()  # c.aelf builds argv from s.BIN
        ref = c.aelf("status", **kw)
    finally:
        s.BIN = real
    s.setup_ok(ref.returncode == 0, f"main's status exits 0: {ref.stderr[-400:]}")
    want = _head_lines(ref.stdout)
    s.setup_ok(
        len(want) == 2
        and want[0].endswith(str(store))
        and want[1].endswith(f"({marker})"),
        f"main prints the store and marker rule lines: {want}",
    )
    diffs: list[str] = []
    for args in ((), ("--all-stores",)):
        r = c.aelf("status", *args, **kw)
        assert r.returncode == 0, (
            f"aelf status {args} exited {r.returncode}: {r.stderr[-400:]}"
        )
        got = _head_lines(r.stdout)
        if got != want:
            diffs.append(f"status {' '.join(args)}: {got}, main {want}")
    assert not diffs, f"store and rule lines differ from main's: {diffs}"


@pytest.mark.stage0_case("S0-09")
@pytest.mark.parametrize("state", ["missing", "unreadable"])
def test_s0_09_store_list_line_escapes_its_path(run: s.RunFolder, state: str) -> None:
    c = run.case(f"s0_bl_list_{state}").seeded()
    home = c.dir / "s5_h\\o|me"
    listing = home / ".aelfrice" / "stores.jsonl"
    listing.parent.mkdir(parents=True)
    if state == "unreadable":
        listing.write_bytes(b"\xff\n")  # not UTF-8
    r = c.aelf("status", "--all-stores", over={"HOME": str(home)})
    assert r.returncode == 0, f"aelf status exited {r.returncode}: {r.stderr[-400:]}"
    want = f"store list {state}: {s.escape(str(listing))}"
    got = [ln for ln in r.stdout.splitlines() if ln.startswith("store list")]
    assert got == [want], f"store list lines {got}, want [{want!r}]"


@pytest.mark.stage0_case("S0-01")
def test_s0_01_status_skips_a_wrong_typed_audit_line(run: s.RunFolder) -> None:
    c = run.case("s0_bl_audtype").seeded()
    _fired(c)
    before = _rows(_status_ok(c, "before the wrong-typed audit line"))
    # A delivering prompt-hook row but for n_beliefs, which must be an int.
    line = {
        "hook": "user_prompt_submit",
        "ts": _stamp(),
        "rendered_block": "x",
        "n_beliefs": "3",
    }
    _append(c.store_dir / "hook_audit.jsonl", json.dumps(line))
    after = _rows(_status_ok(c, "a hook audit line with a wrong-typed field"))
    assert after == before, "status counted a hook audit line with a wrong-typed field"


@pytest.mark.stage0_case("S0-01")
def test_s0_01_status_skips_a_wrong_typed_telemetry_line(run: s.RunFolder) -> None:
    c = run.case("s0_bl_teltype").seeded()
    _fired(c)
    r = sc.stage_fire(c, "K05", 0, sid="bl")
    s.setup_ok(r.returncode == 0, f"aelf-search-tool-hook exits 0: {r.stderr}")
    tel = c.store_dir / "telemetry" / "search_tool_hook.jsonl"
    tel.parent.mkdir(exist_ok=True)
    tel.touch()
    before = _rows(_status_ok(c, "before the wrong-typed telemetry line"))
    # injected_l1 must be an int; read as 0, the line would count.
    line = {"timestamp": _stamp(), "injected_l0": 1, "injected_l1": "2"}
    _append(tel, json.dumps(line))
    after = _rows(_status_ok(c, "a telemetry line with a wrong-typed field"))
    assert after == before, "status counted a telemetry line with a wrong-typed field"


@pytest.mark.stage0_case("S0-01")
def test_s0_01_status_skips_a_wrong_typed_feed_line(run: s.RunFolder) -> None:
    c = run.case("s0_bl_feedtype").seeded()
    _fired(c)
    # A B06 ran line 3 days back starts B06's count then, and an empty feed
    # log has no oldest line, so a feed line's date can move the cell's
    # <from>. The seeding lock wrote today's line to the feed log.
    _append(_log(c), json.dumps({"feature": "B06", "event": "ran", "ts": _stamp(-3)}))
    feed = c.store_dir / "feed.jsonl"
    feed.write_text("")
    first = _status_ok(c, "before the wrong-typed feed line")
    b06 = first.group.cell("B06", "delivered")
    s.setup_ok(s.cell_dates(b06) is not None, f"B06 delivered is dated: {b06!r}")
    before = _rows(first)
    _append(feed, json.dumps({"event": ["wonder.gc"], "ts": _stamp()}))
    after = _rows(_status_ok(c, "a feed line with a wrong-typed event"))
    assert after == before, (
        "status read the date of a feed line with a wrong-typed event"
    )
