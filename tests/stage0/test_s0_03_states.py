"""Stage 0 check S0-03: the State column, non-hook rows and the earlier-lines case.

ACCEPTANCE.md draft 14 S0-03; DESIGN.md sections 10.0, 10.7b, 10.11.
The sealed setup case for hook rows is in test_s0_03_sealed.py.
"""

from __future__ import annotations

import _s0 as s  # pyright: ignore[reportMissingImports]
import _scen as sc  # pyright: ignore[reportMissingImports]
import pytest
from _switches import SWITCHES, UNNAMED  # pyright: ignore[reportMissingImports]

pytestmark = pytest.mark.timeout(900)

HOOK_ROWS = {f"H{i:02d}" for i in range(1, 12)}


def _defaults() -> dict[str, str]:
    return {rid: state for rid, _, state in s.row_list()}


def _flip(state: str) -> str:
    return {"on": "off", "off": "on"}[state]


def _fresh(run: s.RunFolder, name: str) -> s.Case:
    c = run.case(name)
    c.onboard()
    s.setup_ok(
        not list(run.root.rglob(".aelfrice.toml")), "no .aelfrice.toml in the case"
    )
    return c


@pytest.mark.stage0_case("S0-03")
def test_s0_03_non_hook_rows_show_printed_default(run: s.RunFolder) -> None:
    c = _fresh(run, "s0_03")
    g = c.status().group
    for rid, state in _defaults().items():
        if rid in HOOK_ROWS:
            continue
        want = "off" if rid in ("B02", "B08") else state
        assert g.cell(rid, "state") == want, (
            f"{rid} state {g.cell(rid, 'state')!r}, want {want!r}"
        )


@pytest.mark.stage0_case("S0-03")
def test_s0_03_b02_default_on_without_the_harness_setting(run: s.RunFolder) -> None:
    c = _fresh(run, "s0_03b02")
    s.setup_ok(not (c.stub / "claude").exists(), "no claude on PATH")
    g = c.status(unset=["AELFRICE_CORE_GATE_BACKGROUND"]).group
    assert g.cell("B02", "state") == "on"


def _env_rows() -> dict[str, tuple[str, str]]:
    out: dict[str, tuple[str, str]] = {}
    for rid, (env, val, _sec, _key, _tv) in SWITCHES.items():
        if env is None or val is None:
            continue
        out[rid] = (env, "1" if rid == "B02" else val)
    return out


@pytest.mark.stage0_case("S0-03")
def test_s0_03_env_value_flips_each_non_hook_row(run: s.RunFolder) -> None:
    c = _fresh(run, "s0_03env")
    defaults = _defaults()
    base = c.status().group
    rows = _env_rows()
    g = c.status(over={env: val for env, val in rows.values()}).group
    for rid in rows:
        before = base.cell(rid, "state")
        assert before in ("on", "off"), f"{rid} default state {before!r}"
        want = "on" if rid == "B02" else _flip(defaults[rid])
        assert g.cell(rid, "state") == want, (
            f"{rid} with {rows[rid][0]}={rows[rid][1]}: {g.cell(rid, 'state')!r}"
        )


def _toml_text(pairs: dict[str, dict[str, str]]) -> str:
    out: list[str] = []
    for sec, kv in pairs.items():
        out.append(f"[{sec}]")
        out.extend(f"{k} = {v}" for k, v in kv.items())
        out.append("")
    return "\n".join(out)


def _toml_rows() -> dict[str, tuple[str, str, str]]:
    return {
        rid: (sec, key, tv)
        for rid, (_e, _v, sec, key, tv) in SWITCHES.items()
        if sec is not None and key is not None and tv is not None
    }


@pytest.mark.stage0_case("S0-03")
def test_s0_03_toml_key_flips_each_row_and_env_wins(run: s.RunFolder) -> None:
    c = _fresh(run, "s0_03toml")
    defaults = _defaults()
    rows = _toml_rows()
    pairs: dict[str, dict[str, str]] = {}
    for sec, key, tv in rows.values():
        pairs.setdefault(sec, {})[key] = tv
    pairs.setdefault("retrieval", {})["use_hrr_expand"] = "true"
    c.write_toml(_toml_text(pairs))
    g = c.status().group
    for rid in rows:
        want = "on" if rid == "B02" else _flip(defaults[rid])
        if rid == "B02":
            want = "off"  # env AELFRICE_CORE_GATE_BACKGROUND=0 from the harness wins
        assert g.cell(rid, "state") == want, (
            f"{rid} with TOML {rows[rid]}: {g.cell(rid, 'state')!r}"
        )
    assert g.cell("L06", "state") == "off", "L06 has no TOML key on the hook path"
    # Env set against TOML wins (ruling 5; DESIGN.md section 10.7b), where the
    # code gives env precedence (ACCEPTANCE.md:157).
    back: dict[str, str] = {}
    for rid, (env, _val, _sec, _key, _tv) in SWITCHES.items():
        if rid in rows and env is not None and rid != "B02" and rid not in OFF_ONLY_ENV:
            default = defaults[rid]
            back[env] = _env_value_for(rid, default)
    g2 = c.status(over=back).group
    wrong = [
        f"{rid}: env {env}={back[env]} against TOML gives {g2.cell(rid, 'state')!r}"
        for rid, (env, *_rest) in SWITCHES.items()
        if env in back and g2.cell(rid, "state") != defaults[rid]
    ]
    assert not wrong, wrong
    # Rulings "Stage 0 L01 env switch in S0-03" ("Fix the test") and "Stage 0
    # G01 and G02 env switches in S0-03" ("Apply the L01 fix"): the code reads
    # these env switches only as off switches, so env 0 is set against a
    # settings-file true and the row reads off.
    off_pairs = {sec: dict(kv) for sec, kv in pairs.items()}
    off_env: dict[str, str] = {}
    for rid in sorted(OFF_ONLY_ENV):
        env, off_val, sec, key, _tv = SWITCHES[rid]
        assert env is not None and sec is not None and key is not None
        off_pairs.setdefault(sec, {})[key] = "true"
        off_env[env] = off_val
    c.write_toml(_toml_text(off_pairs))
    g3 = c.status(over=off_env).group
    wrong3 = [
        f"{rid}: env {SWITCHES[rid][0]}=0 against TOML true gives {g3.cell(rid, 'state')!r}"
        for rid in sorted(OFF_ONLY_ENV)
        if g3.cell(rid, "state") != "off"
    ]
    assert not wrong3, wrong3


OFF_ONLY_ENV = frozenset({"L01", "G01", "G02"})
"""Rows whose env switch the code reads only as an off switch (rulings above)."""


def _env_value_for(rid: str, state: str) -> str:
    """The env value that sets a row back to its default `state`."""
    _env, flip_val, *_ = SWITCHES[rid]
    assert flip_val in ("0", "1"), rid
    del state
    return "1" if flip_val == "0" else "0"


@pytest.mark.stage0_case("S0-03")
def test_s0_03_counter_settings_c01_to_c12(run: s.RunFolder) -> None:
    c = _fresh(run, "s0_03c")
    ids = [f"C{i:02d}" for i in range(1, 13)]
    g = c.status().group
    for rid in ids:
        assert g.cell(rid, "state") == "on", rid
    envs = {SWITCHES[r][0] or "": "0" for r in ids}
    g = c.status(over=envs).group
    for rid in ids:
        assert g.cell(rid, "state") == "off", f"{rid} with env off"
    c.write_toml(
        "[feature_counters]\n" + "".join(f"{SWITCHES[r][3]} = false\n" for r in ids)
    )
    g = c.status().group
    for rid in ids:
        assert g.cell(rid, "state") == "off", f"{rid} with TOML off"
    g = c.status(over={SWITCHES[r][0] or "": "1" for r in ids}).group
    for rid in ids:
        assert g.cell(rid, "state") == "on", f"{rid}: env on against TOML off"


@pytest.mark.stage0_case("S0-03")
def test_s0_03_p09_mode_l15_peers_and_w05_flush(run: s.RunFolder) -> None:
    c = _fresh(run, "s0_03p09")
    g = c.status().group
    assert g.cell("P09", "state") == "mode lane"
    assert g.cell("L15", "state") == "off"
    assert g.cell("W05", "state") == "on"
    g = c.status(over={"AELFRICE_ORDER_POLICY": "score_desc"}).group
    assert g.cell("P09", "state") == "mode score_desc"
    c.write_toml('[retrieval]\norder_policy = "locks_last"\n')
    g = c.status().group
    assert g.cell("P09", "state") == "mode locks_last"
    deps = sc.peer_store(c)
    g = c.status(over=sc.peer_env(deps)).group
    assert g.cell("L15", "state") == "on"
    g = c.status(over={"AELFRICE_INGEST_STOP_FLUSH_TURNS": "0"}).group
    assert g.cell("W05", "state") == "off"


@pytest.mark.stage0_case("S0-03")
def test_s0_03_rows_with_unnamed_switches(run: s.RunFolder) -> None:
    """Fails by design: these rows' switch names aren't given outside src/ (R2-09)."""
    c = _fresh(run, "s0_03un")
    c.status()
    pytest.fail(f"setup can't run: no switch name for {sorted(UNNAMED)}: {UNNAMED}")


# ---------------------------------------------------------------- earlier lines

STAGES = ["K01", "K02", "K03", "K04", "K05", "K06", "K07", "K08", "K09", "K10"]


def _governed_never_fired(g: s.Group, rows: list[str], what: str) -> None:
    for rid in rows:
        cols = ["ran", "delivered"] + (["finished"] if rid in s.HELPER_ROWS else [])
        for col in cols:
            assert g.cell(rid, col) == "never fired", (
                f"{what}: {rid} {col} {g.cell(rid, col)!r}"
            )


@pytest.mark.stage0_case("S0-03")
@pytest.mark.parametrize("stage", STAGES)
def test_s0_03_earlier_lines_hidden_while_stage_setting_off(
    run: s.RunFolder, stage: str
) -> None:
    c = run.case(f"s0_03el_{stage.lower()}").seeded()
    env = sc.STAGE_ENV.get(stage, {})
    for n in range(2):
        r = sc.stage_fire(c, stage, n, over=env or None)
        s.setup_ok(
            r.returncode in (0, 2),
            f"{stage} fire exits {r.returncode}: {r.stderr[:300]}",
        )
    c.wait_no_cwd_procs()
    hook_row = sc.STAGE_ROW[stage]
    g = c.status(over=env or None).group
    s.assert_count(g.cell(hook_row, "ran"), 2, f"{hook_row} ran before the switch-off")
    lines_before = len(s.counter_lines(c.store_dir))
    env_name, key = s.STAGE_SETTING[stage]
    c.write_toml(f"[feature_counters]\n{key} = false\n")
    g = c.status(over=env or None).group
    _governed_never_fired(g, s.STAGE_ROWS[stage], f"{stage} TOML off")
    assert len(s.counter_lines(c.store_dir)) == lines_before, (
        "the earlier lines are still in the log"
    )
    (c.work / ".aelfrice.toml").unlink()
    g = c.status(over={**env, env_name: "0"}).group
    _governed_never_fired(g, s.STAGE_ROWS[stage], f"{stage} env off for status only")


@pytest.mark.stage0_case("S0-03")
def test_s0_03_earlier_lines_c11_hides_w01_to_w03_only(run: s.RunFolder) -> None:
    c = run.case("s0_03c11").seeded()
    flush = {"AELFRICE_INGEST_STOP_FLUSH_TURNS": "1"}
    for n in range(2):
        sc.logger_turn(c, "s-c11", n, over=flush)
    r = c.fire("aelf-session-start-hook", "SessionStart", sid="s-c11")
    s.setup_ok(r.returncode == 0, "SessionStart exits 0")
    c.wait_no_cwd_procs()
    rows = s.db_query(
        c.db, "select count(*) from ingest_log where source_kind = 'transcript'"
    )
    s.setup_ok(rows[0][0] > 0, "the logger's flush started the ingest helper (B01)")
    s.setup_ok(s.audit_rows(c.store_dir, "sidecar_warm"), "the warm child ran (B05)")
    g = c.status().group
    assert (s.count_of(g.cell("W01", "ran")) or 0) >= 1, g.cell("W01", "ran")
    before = {r: (g.cell(r, "ran"), g.cell(r, "finished")) for r in ("B01", "B05")}
    c.write_toml("[feature_counters]\nk11 = false\n")
    g = c.status().group
    _governed_never_fired(g, ["W01", "W02", "W03"], "C11 off")
    for rid, (ran, fin) in before.items():
        assert (g.cell(rid, "ran"), g.cell(rid, "finished")) == (ran, fin), (
            f"{rid} changed under C11"
        )


@pytest.mark.stage0_case("S0-03")
def test_s0_03_earlier_lines_c01_confirm_leaves_f05_never_fired(
    run: s.RunFolder,
) -> None:
    c = run.case("s0_03c01").seeded()
    c.write_toml("[feature_counters]\nk01 = false\n")
    ids = c.belief_ids("%migration%")
    r = c.aelf("confirm", ids[0])
    s.setup_ok(r.returncode == 0, f"aelf confirm: {r.stderr}")
    g = c.status().group
    _governed_never_fired(g, ["F05"], "C01 off, aelf confirm")
    assert not s.counter_lines(c.store_dir, "F05"), (
        "aelf confirm wrote F05 lines with C01 off"
    )


@pytest.mark.stage0_case("S0-03")
def test_s0_03_earlier_lines_c12_search_leaves_l15_never_fired(
    run: s.RunFolder,
) -> None:
    c = run.case("s0_03c12").seeded()
    deps = sc.peer_store(c)
    pe = sc.peer_env(deps)
    r = c.aelf("search", "migration check", over=pe)
    s.setup_ok("[scope:peer]" in r.stdout, "the peer search prints a peer belief")
    g = c.status(over=pe).group
    s.assert_count(g.cell("L15", "ran"), 1, "L15 ran with C12 on")
    c.write_toml("[feature_counters]\nl15 = false\n")
    r = c.aelf("search", "migration check", over=pe)
    g = c.status(over=pe).group
    _governed_never_fired(g, ["L15"], "C12 off")


@pytest.mark.stage0_case("S0-03")
def test_s0_03_c01_off_writes_no_step_labels(run: s.RunFolder) -> None:
    """With C01 off, the prompt hook's audit row carries neither step-label key.

    Ruling "Stage 0 step label names and format": `steps` and `block_steps`
    are written only with that counter on (CONTRACT.md "Step tags"). The on
    arm is the control that keeps the off arm from passing on a build that
    writes no labels at all.
    """
    on = run.case("s0_03c01on").seeded()
    on.ups(s.QUERY, sid="c1on")
    on_rows = s.audit_rows(on.store_dir, "user_prompt_submit")
    s.setup_ok(on_rows and on_rows[-1].get("beliefs"), "the on-arm fire logged beliefs")
    assert s.BLOCK_STEPS_KEY in on_rows[-1], "C01 on: no block_steps on the audit row"
    assert all(s.STEPS_KEY in b for b in on_rows[-1]["beliefs"]), (
        "C01 on: a belief record lacks steps"
    )
    off = run.case("s0_03c01off").seeded()
    off.ups(s.QUERY, sid="c1off", over={s.STAGE_SETTING["K01"][0]: "0"})
    rows = s.audit_rows(off.store_dir, "user_prompt_submit")
    s.setup_ok(rows and rows[-1].get("beliefs"), "the off-arm fire logged beliefs")
    assert s.BLOCK_STEPS_KEY not in rows[-1], "C01 off: block_steps on the audit row"
    with_steps = [b.get("id") for b in rows[-1]["beliefs"] if s.STEPS_KEY in b]
    assert not with_steps, f"C01 off: steps on belief records {with_steps}"
