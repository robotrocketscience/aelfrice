"""Stage 0 check S0-17 under counter faults: counting never changes a command.

The test shim's S0_FC_RAISE makes named parts of
`aelfrice.feature_counters` raise. With every counter-run method raising,
or with every run start raising, each hook stage, `confirm`, `search`, and
the ingest helper must exit with the same code and print the same stdout
and stderr as a run with no fault.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import _s0 as s  # pyright: ignore[reportMissingImports]
import _scen as sc  # pyright: ignore[reportMissingImports]
import pytest

pytestmark = pytest.mark.timeout(1500)

STAGES = [f"K{i:02d}" for i in range(1, 11)]
FAULTS = {
    "methods": ",".join(
        f"CounterRun.{m}"
        for m in (
            "span",
            "writes",
            "record",
            "ran",
            "delivered",
            "finished",
            "first_delivery",
            "batched",
            "flush",
            "join_store",
            "finish",
        )
    ),
    "begin": "begin_hook_run,begin_helper_run,begin_command_run,current_run",
}
"""Each arm's S0_FC_RAISE list: every counter-run method, or every run start."""

Out = tuple[int, str, str]


def _transcript(c: s.Case) -> Path:
    path = c.dir / "t.jsonl"
    line = {
        "type": "user",
        "message": {"role": "user", "content": "hello migration check"},
        "session_id": "s17f",
    }
    path.write_text(json.dumps(line) + "\n")
    return path


def _runner(target: str) -> Callable[[s.Case, dict[str, str]], object]:
    if target in STAGES:
        return lambda c, over: sc.stage_fire(
            c, target, 0, sid="s17f", over={**sc.STAGE_ENV.get(target, {}), **over}
        )
    if target == "confirm":
        return lambda c, over: c.aelf(
            "confirm", c.belief_ids("%migration%")[0], over=over
        )
    if target == "search":
        # A peer read is what makes search count (L15).
        return lambda c, over: c.aelf(
            "search", "migration check", over={**sc.peer_env(sc.peer_store(c)), **over}
        )
    return lambda c, over: c.aelf(
        "ingest-transcript", str(_transcript(c)), "--counters-helper", over=over
    )


def _arm(run: s.RunFolder, seed: s.Case, target: str, name: str, fault: str) -> Out:
    c = run.case(name)
    s.copy_store(seed, c)
    over = {"PYTHONPATH": str(s.SHIM)}
    if fault:
        over["S0_FC_RAISE"] = FAULTS[fault]
    r = _runner(target)(c, over)
    c.wait_no_cwd_procs()
    return (
        r.returncode,  # pyright: ignore[reportAttributeAccessIssue]
        r.stdout.replace(str(c.dir), "<case>"),  # pyright: ignore[reportAttributeAccessIssue]
        r.stderr.replace(str(c.dir), "<case>"),  # pyright: ignore[reportAttributeAccessIssue]
    )


@pytest.mark.stage0_case("S0-17")
@pytest.mark.parametrize("target", [*STAGES, "confirm", "search", "ingest"])
def test_s0_17_counter_faults_change_no_output(run: s.RunFolder, target: str) -> None:
    seed = run.case(f"s0_17fseed_{target.lower()}").seeded()
    name = f"s0_17f_{target.lower()}"
    refs = [_arm(run, seed, target, f"{name}_ref{i}", "") for i in range(2)]
    if refs[0] != refs[1]:
        pytest.fail(f"case void: {target} isn't deterministic with no fault")
    ref = refs[0]
    diffs: list[str] = []
    for fault in FAULTS:
        got = _arm(run, seed, target, f"{name}_{fault}", fault)
        if got[0] != ref[0]:
            diffs.append(f"{fault} raising: exit {got[0]}, no-fault exit {ref[0]}")
        if got[1] != ref[1]:
            diffs.append(f"{fault} raising: stdout differs")
        if got[2] != ref[2]:
            diffs.append(f"{fault} raising: stderr differs: {got[2][-400:]!r}")
    assert not diffs, f"{target}: {diffs}"
