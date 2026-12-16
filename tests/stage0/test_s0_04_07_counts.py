"""Stage 0 checks S0-04, S0-05, S0-06, and S0-07's seeded scenarios.

Each scenario fires the shipped binaries k times
with a known number of delivering outcomes, seeds ran and
delivered at different counts where the feature allows it, and runs again
on a fresh store with k + 2 fires. Rows a scenario doesn't fire show
`never fired`. The per-row scenario scripts are new in this
file and were never run on main.
"""

from __future__ import annotations

import re
import shutil
from collections.abc import Callable
from typing import Any

import _expect as ex  # pyright: ignore[reportMissingImports]
import _s0 as s  # pyright: ignore[reportMissingImports]
import _scen as sc  # pyright: ignore[reportMissingImports]
import pytest
from _switches import SWITCHES, UNNAMED  # pyright: ignore[reportMissingImports]

pytestmark = pytest.mark.timeout(1200)

LONG_MISS = "zebraquantum xylophone marmalade frobnication quasarwhistle"
BELIEF_ID = re.compile(r"\b[0-9a-f]{16}\b")
DEFAULT_ON_K01 = [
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
    "P09",
    "A01",
    "A02",
    "A03",
    "A04",
]


def _fb_count(c: s.Case, like: str) -> int:
    return int(
        s.db_query(
            c.db, "select count(*) from feedback_history where source like ?", (like,)
        )[0][0]
    )


def _prompt_fires(
    c: s.Case, prompts: list[tuple[str, dict[str, str]]], sid: str
) -> dict[str, int]:
    """Fire the prompts; count F05 runs and A02 effects as the script sees them."""
    f05_ran = f05_dl = typed_ok = 0
    for i, (text, env) in enumerate(prompts):
        hook0, prop0 = _fb_count(c, "hook"), _fb_count(c, "propagation:%")
        r = c.ups(text, sid=sid, prompt_id=f"{sid}-{i}", over=env or None)
        if "<aelfrice-command-executed>" in r.stdout:
            typed_ok += 1
        if _fb_count(c, "hook") > hook0:
            f05_ran += 1
        if _fb_count(c, "propagation:%") > prop0:
            f05_dl += 1
    return {"f05_ran": f05_ran, "f05_dl": f05_dl, "typed_ok": typed_ok}


def _k01_prompts(k: int) -> list[tuple[str, dict[str, str]]]:
    base: list[tuple[str, dict[str, str]]] = [
        (f"{s.QUERY} 1", {}),
        (LONG_MISS, {}),
        ("/aelf:lock We always tag releases after the test suite passes.", {}),
        ("/aelf:frobnicate now", {}),
        ("/aelf:scope-out postgres", {}),
        ("where does the database live and how do migrations run", {}),
        ("thanks, that worked great", {}),
        (f"{s.QUERY} 3", {"AELFRICE_MEMORY_BLOCK": "0"}),
    ]
    extra = [(f"{s.QUERY} extra {i}", {}) for i in range(k - len(base))]
    return base + extra


def scen_prompt(c: s.Case, k: int) -> tuple[ex.Expect, set[str]]:
    """K01 with its default-on steps (S0-04 lane, pack, A01 to A04, F01, F05)."""
    c.seeded()
    c.expected_locks.add("We always tag releases after the test suite passes.")
    prompts = _k01_prompts(k)
    got = _prompt_fires(c, prompts, "s-prompt")
    e = ex.Expect()
    rows = ex.prompt_rows(c.store_dir)
    s.setup_ok(
        len(rows) == len(prompts),
        f"{len(prompts)} user_prompt_submit rows, got {len(rows)}",
    )
    e.set("H01", ran=len(prompts), delivered=len(s.delivering(rows)))
    for rid in DEFAULT_ON_K01:
        if rid == "A02":
            e.set("A02", ran=len(rows), delivered=got["typed_ok"])
        else:
            ex.step_expect(e, c.store_dir, rid)
    sent = [r for r in s.audit_rows(c.store_dir, "sentiment_feedback")]
    pos = [
        r
        for r in sent
        if r.get("sentiment") == "positive"
        and "abstained" not in r
        and (r.get("n_beliefs") or 0) > 0
    ]
    e.set("F01", ran=len(rows), delivered=len(pos))
    e.set("F05", ran=got["f05_ran"], delivered=got["f05_dl"])
    fired = {"H01", "F01", "F05", *DEFAULT_ON_K01}
    moved = int(
        s.db_query(
            c.db,
            "select count(*) from schema_meta where key = 'confidence_moved' and value = '1'",
        )[0][0]
    )
    if moved:
        e.set(
            "L09",
            ran=sum(1 for r in rows[7:] if not ex.gate_skipped(r)),
            delivered=int(s.db_query(c.db, "select count(*) from exploration_events")[0][0]),
        )
        fired.add("L09")
    s.setup_ok(len(s.delivering(rows)) < len(prompts), "H01 delivered below ran")
    return e, fired


OFF_STEP_ROWS = [
    "L03",
    "L04",
    "L06",
    "L07",
    "L09",
    "L10",
    "L14",
    "L16",
    "L17",
    "L18",
    "P03",
    "P05",
    "P06",
    "P07",
    "P08",
    "P10",
    "P11",
    "P12",
    "P13",
    "P14",
    "P16",
    "P17",
    "F04",
]
LOOSE_DELIVERED = {"P10", "P13", "F04"}


def _on_env(rid: str) -> tuple[dict[str, str], str | None]:
    if rid in UNNAMED and rid not in ("P05", "P07", "P08", "P14"):
        pytest.fail(f"setup can't run for {rid}: {UNNAMED[rid]}")
    if rid == "L14":
        return {"AELFRICE_PROJECT_CONTEXT": "p1"}, None
    if rid == "P14":
        return {}, "[cadence]\nenabled = true\n"
    if rid in ("P16", "P17"):
        sec, key = (
            ("phantom_generation", "enabled")
            if rid == "P16"
            else ("phantom_promotion", "enabled")
        )
        return {}, f"[{sec}]\n{key} = true\n"
    if rid == "P13":
        return {}, "[user_prompt_submit_hook]\ncollapse_duplicate_hashes = true\n"
    env, val, *_ = SWITCHES[rid]
    assert env is not None and val is not None
    return {env: val}, None


ALWAYS_COUNTING = {"H01", "F01", "F05", *DEFAULT_ON_K01}
"""Rows every prompt fire counts, fired in each on_* scenario."""


def scen_step_on(rid: str) -> Callable[[s.Case, int], tuple[ex.Expect, set[str]]]:
    def run_it(c: s.Case, k: int) -> tuple[ex.Expect, set[str]]:
        env, toml = _on_env(rid)
        c.seeded()
        if toml:
            c.write_toml(toml)
        c.extra_env.update(env)
        prompts = [(f"{s.QUERY} {i}", {}) for i in range(k - 2)] + [
            (LONG_MISS, {}),
            ("ok", {}),
        ]
        _prompt_fires(c, prompts, f"s-{rid.lower()}")
        e = ex.Expect()
        rows = ex.prompt_rows(c.store_dir)
        if rid == "L09":
            n = s.db_query(c.db, "select count(*) from exploration_events")[0][0]
            e.set(
                "L09",
                ran=sum(1 for r in rows if not ex.gate_skipped(r)),
                delivered=int(n),
            )
        elif rid == "P11":
            e.set(
                "P11",
                ran=sum(1 for r in rows if not ex.gate_skipped(r)),
                delivered=sum(
                    1
                    for r in s.delivering(rows)
                    if "<category-focus>" in str(r.get("rendered_block"))
                ),
            )
        elif rid in LOOSE_DELIVERED:
            e.set(rid, ran=sum(1 for r in rows if not ex.gate_skipped(r)))
            e.loose[rid] = "delivered source format not given outside src/"
        else:
            ex.step_expect(e, c.store_dir, rid)
        fired = {rid, *ALWAYS_COUNTING}
        if rid == "F04":
            e.set(
                "L09",
                ran=sum(1 for r in rows[1:] if not ex.gate_skipped(r)),
                delivered=int(
                    s.db_query(c.db, "select count(*) from exploration_events")[0][0]
                ),
            )
            fired.add("L09")
        return e, fired

    return run_it


def _hook_scen(
    stage: str,
    fires: Callable[[s.Case, int], dict[str, dict[str, int | str]]],
    rows: set[str],
    lock: bool = True,
) -> Callable[[s.Case, int], tuple[ex.Expect, set[str]]]:
    """A hook scenario; `lock=False` where a lock would make every fire deliver."""

    def run_it(c: s.Case, k: int) -> tuple[ex.Expect, set[str]]:
        c.seeded(lock=lock)
        e = ex.Expect()
        for rid, cols in fires(c, k).items():
            e.set(rid, **{kk.replace(" ", "_"): v for kk, v in cols.items()})
        c.wait_no_cwd_procs()
        return e, rows

    run_it.__name__ = f"scen_{stage}"
    return run_it


def _session_start(c: s.Case, k: int) -> dict[str, dict[str, int | str]]:
    outs = []
    for i in range(k):
        r = c.fire("aelf-session-start-hook", "SessionStart", sid=f"ss{i}")
        s.setup_ok(r.returncode == 0, "SessionStart exits 0")
        outs.append(r.stdout)
        c.wait_no_cwd_procs()
    warm = s.audit_rows(c.store_dir, "sidecar_warm")
    return {
        "H02": {"ran": k, "delivered": len(s.audit_rows(c.store_dir, "session_start"))},
        "B05": {"ran": k, "delivered": len(warm), "finished": len(warm)},
        "B06": {
            "ran": k,
            "delivered": sum(
                1
                for r in s.jsonl(c.store_dir / "feed.jsonl")
                if r.get("event") == "wonder.gc"
            ),
        },
        "B07": {"ran": k},
    }


def _stop(c: s.Case, k: int) -> dict[str, dict[str, int | str]]:
    c.write_toml("[cadence]\nenabled = true\nshadow_mode_enabled = true\n")
    for i in range(k):
        r = c.fire("aelf-stop-hook", "Stop", f"done {i}", sid="st1")
        s.setup_ok(r.returncode == 0, "Stop exits 0")
    shadow = s.jsonl(c.store_dir / "cadence_shadow" / "st1.jsonl")
    s.setup_ok(shadow, "the shadow log has rows")
    return {
        "H03": {"ran": k, "delivered": 0},
        "P15": {"ran": k, "delivered": len(shadow)},
    }


def _logger(c: s.Case, k: int) -> dict[str, dict[str, int | str]]:
    for i in range(k):
        sc.logger_turn(c, "lg1", i)
    roles = sc.turn_roles(c.tx / "turns.jsonl")
    return {
        "H04": {"ran": 2 * k, "delivered": roles.get("user", 0)},
        "W05": {"ran": k, "delivered": 0},
    }


def _precompact(c: s.Case, k: int) -> dict[str, dict[str, int | str]]:
    for _ in range(k):
        r = c.fire("aelf-pre-compact-hook", "PreCompact")
        s.setup_ok(r.returncode == 0, "PreCompact exits 0")
    return {"H05": {"ran": k, "delivered": "out of reach: no PreCompact record"}}


def _grep(c: s.Case, k: int) -> dict[str, dict[str, int | str]]:
    dl = 0
    for i in range(k):
        text = "migration" if i % 2 == 0 else "zebraquantumlattice"
        r = c.fire("aelf-search-tool-hook", "PreToolUse:Grep", text, sid=f"g{i}")
        s.setup_ok(r.returncode == 0, "Grep fire exits 0")
        dl += 1 if BELIEF_ID.search(r.stdout) else 0
    s.setup_ok(0 < dl < k, f"some Grep fires carry a belief and some don't ({dl}/{k})")
    return {"H06": {"ran": k, "delivered": dl}}


def _bash(c: s.Case, k: int) -> dict[str, dict[str, int | str]]:
    for i in range(k):
        text = (
            "grep -rn migration ." if i % 2 == 0 else "grep -rn zebraquantumlattice ."
        )
        r = c.fire("aelf-search-tool-hook", "PreToolUse:Bash", text, sid=f"b{i}")
        s.setup_ok(r.returncode == 0, "Bash fire exits 0")
    rows = s.jsonl(c.store_dir / "telemetry" / "search_tool_hook.jsonl")
    dl = sum(
        1 for r in rows if (r.get("injected_l0") or 0) + (r.get("injected_l1") or 0) > 0
    )
    s.setup_ok(0 < dl < k, f"delivered differs from ran ({dl}/{k})")
    return {"H07": {"ran": k, "delivered": dl}}


def _guard(c: s.Case, k: int) -> dict[str, dict[str, int | str]]:
    blocked = 0
    for i in range(k):
        match = i % 2 == 0
        c.write_gh_stub(
            '[{"number": 7, "title": "probe duplicate", "state": "OPEN", "url": "https://example.invalid/7"}]'
            if match
            else "[]"
        )
        r = c.fire(
            "aelf-pre-issue-hook",
            "PreToolUse:Bash",
            'gh issue create --title "probe duplicate" --body x',
            sid=f"h8{i}",
        )
        if r.returncode == 2 and r.stderr.strip():
            blocked += 1
    s.setup_ok(
        0 < blocked < k,
        f"the guard blocked some fires and passed others ({blocked}/{k})",
    )
    return {"H08": {"ran": k, "delivered": blocked}}


def _mirror(c: s.Case, k: int) -> dict[str, dict[str, int | str]]:
    c.extra_env["AELFRICE_MIRROR_CLAUDE_MEMORY"] = "1"
    before = len(c.belief_ids())
    for i in range(k):
        r = sc.stage_fire(c, "K08", i)
        s.setup_ok(r.returncode == 0, "mirror fire exits 0")
    wrote = len(c.belief_ids()) - before
    return {"H09": {"ran": k, "delivered": wrote}}


def _agent(c: s.Case, k: int) -> dict[str, dict[str, int | str]]:
    dl = 0
    for i in range(k):
        text = (
            "look into the migration check"
            if i % 2 == 0
            else "<aelfrice-worker-context>already injected</aelfrice-worker-context> look into the migration check"
        )
        r = c.fire("aelf-agent-context-hook", "PreToolUse:Agent", text, sid=f"ag{i}")
        s.setup_ok(r.returncode == 0, "Agent fire exits 0")
        dl += 1 if ("updatedInput" in r.stdout and BELIEF_ID.search(r.stdout)) else 0
    s.setup_ok(0 < dl < k, f"some Agent fires carry a belief ({dl}/{k})")
    return {"H10": {"ran": k, "delivered": dl}}


def _commit(c: s.Case, k: int) -> dict[str, dict[str, int | str]]:
    for _ in range(k):
        r = sc.stage_fire(c, "K10")
        s.setup_ok(r.returncode == 0, "aelf-commit-ingest exits 0")
    return {"H11": {"ran": k, "delivered": "out of reach: stores nothing"}}


def _peer_commands(c: s.Case, k: int) -> dict[str, dict[str, int | str]]:
    deps = sc.peer_store(c)
    pe = sc.peer_env(deps)
    c.extra_env.update(pe)
    ids = c.belief_ids("%migration%")
    cmds = [
        ["search", "migration check"],
        ["search", "zebra quantum lattice"],
        ["reason", "migration check"],
        ["graph", "--seed-id", ids[0]],
        ["export-canvas", "migration check"],
        ["export-canvas", "--seed-id", ids[0]],
    ]
    dl = ran = 0
    for i in range(k):
        cmd = cmds[i % len(cmds)]
        r = c.aelf(*cmd)
        s.setup_ok(r.returncode == 0, f"aelf {cmd[0]} exits 0")
        dl += 1 if "[scope:peer]" in r.stdout else 0
        # Only peer reads count: a graph or export-canvas run on a local
        # seed id reads no peer. An export-canvas query picks its seeds the way
        # search does and reads the peer the same way, so ran counts search, reason, and that canvas run. Its
        # canvas shows the peer's belief under the local copy's id, so it
        # carries no peer-only belief and adds no delivered line.
        ran += 1 if cmd[0] in ("search", "reason") or cmd[1:] == ["migration check"] else 0
    return {"L15": {"ran": ran, "delivered": dl}}


SCENARIOS: dict[
    str, tuple[Callable[[s.Case, int], tuple[ex.Expect, set[str]]], int]
] = {
    "prompt": (scen_prompt, 8),
    "sessionstart": (
        _hook_scen("K03", _session_start, {"H02", "B05", "B06", "B07"}),
        2,
    ),
    "stop": (_hook_scen("K04", _stop, {"H03", "P15"}), 2),
    "logger": (_hook_scen("K02", _logger, {"H04", "W05"}), 2),
    "precompact": (_hook_scen("K09", _precompact, {"H05"}), 2),
    "grep": (_hook_scen("K05", _grep, {"H06"}, lock=False), 2),
    "bash": (_hook_scen("K05", _bash, {"H07"}, lock=False), 2),
    "guard": (_hook_scen("K07", _guard, {"H08"}), 2),
    "mirror": (_hook_scen("K08", _mirror, {"H09"}), 2),
    "agent": (_hook_scen("K06", _agent, {"H10"}), 2),
    "commit": (_hook_scen("K10", _commit, {"H11"}), 2),
    "l15": (_hook_scen("L15", _peer_commands, {"L15"}), 6),
}
for _rid in OFF_STEP_ROWS:
    SCENARIOS[f"on_{_rid.lower()}"] = (scen_step_on(_rid), 4)

CASES = [(name, k0 + d) for name, (_, k0) in SCENARIOS.items() for d in (0, 2)]
# Their switches have no documented name (_switches.UNNAMED).
SEEDED_STOP_SCENARIOS = {"on_l16", "on_l17", "on_l18", "on_p03"}
SEEDED_SETUP_STOP = pytest.mark.stage0_setup_stop(
    "S0-04 seeded_counts for L16, L17, L18, P03 (k4, k6)"
)


@pytest.mark.stage0_case("S0-07")
def test_s0_07_fresh_store_every_cell_never_fired(run: s.RunFolder) -> None:
    c = run.case("s0_07fresh").seeded()
    g = c.status().group
    ex.never_fired_except(g, set(), "fresh store")
    for rid in g.order:
        if rid != "F02":
            assert g.cell(rid, "matched while off") == "-", rid
    assert g.cell("F02", "matched while off") == "never fired"


@pytest.mark.stage0_case("S0-04")
@pytest.mark.stage0_case("S0-07")
@pytest.mark.parametrize(
    ("scenario", "k"),
    [
        pytest.param(
            n,
            k,
            id=f"{n}-k{k}",
            marks=[SEEDED_SETUP_STOP] if n in SEEDED_STOP_SCENARIOS else [],
        )
        for n, k in CASES
    ],
)
def test_s0_04_s0_07_seeded_counts(run: s.RunFolder, scenario: str, k: int) -> None:
    fn, _ = SCENARIOS[scenario]
    c = run.case(f"s0_07_{scenario}_{k}")
    expect, fired = fn(c, k)
    g = c.status().group
    ex.check(g, expect, f"{scenario} k={k}")
    ex.no_forbidden_values(g, set(expect.cells), f"{scenario} k={k}")
    for rid in expect.loose:
        n = s.count_of(g.cell(rid, "delivered"))
        assert n is not None, f"{rid} delivered {g.cell(rid, 'delivered')!r}"
    # Every row the scenario doesn't fire, the off step rows included.
    ex.never_fired_except(g, fired, f"{scenario} k={k}")


ENTITY_NOTES = s.FIXTURES / "entities.md"
TWIN_PROMPTS = [
    # T0 Dirichlet QL already ranks `scripts/deploy.sh` at #1 without L01;
    # `release.yml` (longer release-checklist note in entities.md vs shorter
    # notes.md variant) exercises L01's entity-lane boost (#1933).
    "what about release.yml",
    "tell me about the web host",
    s.QUERY,
    LONG_MISS,
]


def _twin_rows(
    run: s.RunFolder, name: str, off: dict[str, str]
) -> tuple[s.Case, list[dict[str, Any]], list[dict[str, Any]]]:
    """The same prompts on two copies of one seeded store, the step on and off.

    The step's own switch is the only
    difference, so a prompt whose audit row differs between the copies is a
    prompt where the step added, moved, or changed something. The expected count comes from that difference, not from the tags.
    """
    out: list[list[dict[str, Any]]] = []
    cases: list[s.Case] = []
    for arm, env in (("on", {}), ("off", off)):
        c = run.case(f"{name}_{arm}")
        shutil.copy(ENTITY_NOTES, c.fix / "BUILD.md")
        c.seeded()
        for i, text in enumerate(TWIN_PROMPTS):
            c.ups(text, sid="tw", prompt_id=f"tw-{i}", over=env or None)
        rows = ex.prompt_rows(c.store_dir)
        s.setup_ok(len(rows) == len(TWIN_PROMPTS), f"{arm}: one audit row per prompt")
        out.append(rows)
        cases.append(c)
    return cases[0], out[0], out[1]


def _ids(row: dict[str, Any]) -> list[Any]:
    return [b.get("id") for b in row.get("beliefs") or [] if isinstance(b, dict)]


@pytest.mark.stage0_case("S0-04")
def test_s0_04_l01_delivered_from_switch_off_twin(run: s.RunFolder) -> None:
    """L01 delivered counts the prompts where the entity lane adds or moves a belief."""
    c, on, off = _twin_rows(run, "s0_04l01", {"AELFRICE_ENTITY_INDEX": "0"})
    acted = sum(1 for a, b in zip(on, off) if a.get("rendered_block") and _ids(a) != _ids(b))
    ran = sum(1 for r in on if not ex.gate_skipped(r))
    s.setup_ok(
        0 < acted < ran,
        f"L01 adds or moves a belief on some prompts and not others ({acted}/{ran})",
    )
    g = c.status().group
    s.assert_count(g.cell("L01", "ran"), ran, "L01 ran")
    s.assert_count(g.cell("L01", "delivered"), acted, "L01 delivered")


@pytest.mark.stage0_setup_stop("S0-04 p01_delivered_from_switch_off_twin")
@pytest.mark.stage0_case("S0-04")
def test_s0_04_p01_delivered_from_switch_off_twin(run: s.RunFolder) -> None:
    """P01 delivered counts the prompts where compression changes the block."""
    c, on, off = _twin_rows(
        run, "s0_04p01", {"AELFRICE_TYPE_AWARE_COMPRESSION": "0"}
    )
    acted = sum(
        1
        for a, b in zip(on, off)
        if a.get("rendered_block") and a.get("rendered_block") != b.get("rendered_block")
    )
    ran = sum(1 for r in on if not ex.gate_skipped(r))
    s.setup_ok(
        0 < acted < ran,
        f"P01 changes the block on some prompts and not others ({acted}/{ran}); "
        "no shipped fixture found that makes it shorten a belief",
    )
    g = c.status().group
    s.assert_count(g.cell("P01", "ran"), ran, "P01 ran")
    s.assert_count(g.cell("P01", "delivered"), acted, "P01 delivered")


SCOPE_PATTERN = "postgres"
SCOPE_PROMPTS = [
    "where does the database live and how do migrations run",
    LONG_MISS,
    "which database lives in postgres",
    "quasarwhistle marmalade frobnication",
]


def _scope_arm(
    run: s.RunFolder, name: str, pattern: str
) -> tuple[s.Case, list[dict[str, Any]]]:
    """One session on a seeded store: `/aelf:scope-out <pattern>`, then SCOPE_PROMPTS."""
    c = run.case(name).seeded()
    prompts = [f"/aelf:scope-out {pattern}", *SCOPE_PROMPTS]
    for i, text in enumerate(prompts):
        # Isolate the A03 cross-turn differential oracle from #1960 seen-belief skipping.
        c.ups(text, sid="sx", prompt_id=f"sx-{i}", over={"AELFRICE_SKIP_SEEN_BELIEFS": "0"})
    rows = ex.prompt_rows(c.store_dir)
    s.setup_ok(len(rows) == len(prompts), f"{name}: one audit row per prompt")
    return c, rows


@pytest.mark.stage0_case("S0-04")
def test_s0_04_a03_delivered_from_no_match_twin(run: s.RunFolder) -> None:
    """A03 delivered counts the prompts whose block the session exclusion changed.

    Two copies of one seeded store get the same session: a typed
    `/aelf:scope-out` whose pattern matches the planted postgres note, or one
    that matches no belief, then the same prompts. The pattern is the only difference, so a
    fire whose no-match copy shows a belief the matching copy doesn't is a
    fire where the exclusion dropped a belief. The expected count
    comes from that difference, not from the build's `block_steps`.
    """
    miss = LONG_MISS.split()[0]
    c, on = _scope_arm(run, "s0_04a03_on", SCOPE_PATTERN)
    c_off, off = _scope_arm(run, "s0_04a03_off", miss)
    s.setup_ok(
        c.belief_ids(f"%{SCOPE_PATTERN}%") and not c_off.belief_ids(f"%{miss}%"),
        f"one pattern matches a belief ({SCOPE_PATTERN!r}) and one matches none",
    )
    acted = sum(
        1
        for a, b in zip(on, off)
        if a.get("rendered_block") and set(_ids(b)) - set(_ids(a))
    )
    shown = sum(1 for a in on if a.get("rendered_block"))
    s.setup_ok(
        0 < acted < shown,
        f"the exclusion drops a belief on some prompts and not others ({acted}/{shown})",
    )
    g = c.status().group
    s.assert_count(g.cell("A03", "delivered"), acted, "A03 delivered")


@pytest.mark.stage0_case("S0-07")
def test_s0_07_prompt_fires_alone_leave_l15_never_fired(run: s.RunFolder) -> None:
    c = run.case("s0_07l15p").seeded()
    deps = sc.peer_store(c)
    for i in range(2):
        c.ups(f"{s.QUERY} {i}", over=sc.peer_env(deps))
    g = c.status(over=sc.peer_env(deps)).group
    assert g.cell("L15", "ran") == "never fired"
    assert g.cell("L15", "delivered") == "never fired"


@pytest.mark.stage0_case("S0-05")
@pytest.mark.parametrize("k", [1, 5])
def test_s0_05_k_prompt_fires(run: s.RunFolder, k: int) -> None:
    c = run.case(f"s0_05_{k}").seeded()
    for i in range(k):
        r = c.ups(f"{s.QUERY} {i}")
        s.setup_ok(r.stdout, "every fire delivers a block")
    g = c.status().group
    s.assert_count(g.cell("H01", "ran"), k, "H01 ran")
    s.assert_count(g.cell("H01", "delivered"), k, "H01 delivered")


@pytest.mark.stage0_case("S0-05")
def test_s0_05_k1_and_k5_tables_differ_in_h01(run: s.RunFolder) -> None:
    cells = []
    for k in (1, 5):
        c = run.case(f"s0_05d_{k}").seeded()
        for i in range(k):
            c.ups(f"{s.QUERY} {i}")
        g = c.status().group
        cells.append((g.cell("H01", "ran"), g.cell("H01", "delivered")))
    assert cells[0][0] != cells[1][0] and cells[0][1] != cells[1][1], cells


OTHER_CALLERS: list[tuple[str, Callable[[s.Case], Any]]] = [
    (
        "k05 bash search",
        lambda c: c.fire(
            "aelf-search-tool-hook",
            "PreToolUse:Bash",
            "grep -rn migration .",
            sid="oc1",
        ),
    ),
    (
        "k05 bash search 2",
        lambda c: c.fire(
            "aelf-search-tool-hook",
            "PreToolUse:Bash",
            "grep -rn migration .",
            sid="oc2",
        ),
    ),
    (
        "k05 grep",
        lambda c: c.fire(
            "aelf-search-tool-hook", "PreToolUse:Grep", "migration", sid="oc3"
        ),
    ),
    (
        "k05 grep 2",
        lambda c: c.fire(
            "aelf-search-tool-hook", "PreToolUse:Grep", "migration", sid="oc4"
        ),
    ),
    (
        "k06 agent",
        lambda c: c.fire(
            "aelf-agent-context-hook",
            "PreToolUse:Agent",
            "look into the migration check",
            sid="oc5",
        ),
    ),
    (
        "k06 agent 2",
        lambda c: c.fire(
            "aelf-agent-context-hook",
            "PreToolUse:Agent",
            "look into the migration check",
            sid="oc6",
        ),
    ),
    (
        "k03 startup",
        lambda c: c.fire("aelf-session-start-hook", "SessionStart", sid="oc7"),
    ),
    (
        "k03 compact",
        lambda c: c.fire(
            "aelf-session-start-hook",
            "SessionStart",
            sid="oc8",
            payload_extra={"source": "compact"},
        ),
    ),
    ("k09", lambda c: c.fire("aelf-pre-compact-hook", "PreCompact", sid="oc9")),
    ("aelf search", lambda c: c.aelf("search", "migration check")),
    (
        "aelf feedback",
        lambda c: c.aelf("feedback", c.belief_ids("%migration%")[0], "used"),
    ),
    ("aelf rebuild", lambda c: c.aelf("rebuild")),
    ("aelf wonder", lambda c: c.aelf("wonder")),
    ("aelf wonder topic", lambda c: c.aelf("wonder", "--axes", "migration check")),
]
LPF_ROWS = (
    [f"L{i:02d}" for i in range(1, 19)] + [f"P{i:02d}" for i in range(1, 19)] + ["F05"]
)


@pytest.mark.stage0_case("S0-05")
def test_s0_05_other_callers_leave_l_p_f05_cells(run: s.RunFolder) -> None:
    c = run.case("s0_05oc")
    scen_prompt(c, 8)
    c.lock("We keep the staging database on the same major version as production.")
    before = c.status().group
    cells0 = {r: tuple(before.row(r).cells[3:7]) for r in LPF_ROWS}
    for what, call in OTHER_CALLERS:
        r = call(c)
        s.setup_ok(r.returncode == 0, f"{what} exits 0")
        if what not in ("k09", "aelf feedback"):
            s.setup_ok(r.stdout.strip(), f"{what} prints output")
    c.wait_no_cwd_procs()
    after = c.status().group
    for rid in LPF_ROWS:
        assert tuple(after.row(rid).cells[3:7]) == cells0[rid], (
            f"{rid} changed under another caller"
        )


@pytest.mark.stage0_case("S0-06")
def test_s0_06_memory_block_off_for_last_two_of_five(run: s.RunFolder) -> None:
    c = run.case("s0_06").seeded()
    for i in range(5):
        c.ups(f"{s.QUERY} {i}", over={"AELFRICE_MEMORY_BLOCK": "0"} if i >= 3 else None)
    rows = s.audit_rows(c.store_dir, "user_prompt_submit")
    s.setup_ok(len(rows) == 5 and len(s.delivering(rows)) == 3, "5 rows, 3 delivering")
    g = c.status().group
    s.assert_count(g.cell("H01", "ran"), 5, "H01 ran")
    s.assert_count(g.cell("H01", "delivered"), 3, "H01 delivered")
