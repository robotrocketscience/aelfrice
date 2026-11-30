"""Stage 0 check S0-04 for L15: `delivered` only after the output reached stdout.

A peer read whose output carries a peer belief writes one L15 `delivered`
line, and only once the output is out. A command whose output can't be
written (a closed pipe, buffered or not) writes none, and neither does a
`reason` run whose chain section raises as it prints.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess

import _s0 as s  # pyright: ignore[reportMissingImports]
import pytest

pytestmark = pytest.mark.timeout(900)

QUERY = "zebrafish"
PEER_NOTE = (
    "Zebrafish embryos stay transparent through the first week of growth.\n\n"
    "Zebrafish regrow damaged heart tissue within two months.\n\n"
    "Cardiac regrowth in the tank study is scored by weekly imaging.\n"
)


def _peer(c: s.Case) -> dict[str, str]:
    """A peer store of global beliefs: zebrafish notes, and one edge from a
    zebrafish note to a note the query doesn't match, so `reason` has a hop.

    The case's own store holds none of these, so any of them in the output
    is the peer's.
    """
    note = c.dir / "zfix"
    note.mkdir(exist_ok=True)
    (note / "README.md").write_text(PEER_NOTE)
    pdb = c.dir / "peer" / "memory.db"
    pdb.parent.mkdir(exist_ok=True)
    over = {"AELFRICE_DB": str(pdb)}
    r = c.aelf("onboard", str(note), over=over)
    s.setup_ok(r.returncode == 0, f"peer onboard: {r.stderr}")
    ids = c.belief_ids("%ebrafish%", db=pdb)
    other = c.belief_ids("%imaging%", db=pdb)
    s.setup_ok(ids and other, f"the peer holds the notes: {ids} {other}")
    for bid in [*ids, *other]:
        r = c.aelf("promote", bid, "--to-scope", "global", over=over)
        s.setup_ok(r.returncode == 0, f"promote to global: {r.stderr}")
    con = sqlite3.connect(str(pdb))
    try:
        con.execute(
            "insert or ignore into edges (src, dst, type, weight) values (?, ?, ?, ?)",
            (ids[0], other[0], "SUPPORTS", 1.0),
        )
        con.commit()
    finally:
        con.close()
    deps = c.work / "knowledge_deps.json"
    deps.write_text(
        json.dumps({"version": 1, "deps": [{"name": "peer", "path": str(pdb)}]}) + "\n"
    )
    c.stores_used.add(pdb)
    return {"AELFRICE_KNOWLEDGE_DEPS": str(deps)}


def _delivered(c: s.Case) -> int:
    return len(s.counter_lines(c.store_dir, "L15", "delivered"))


def _plain(c: s.Case, *args: str) -> subprocess.CompletedProcess[str]:
    """One run to a readable stdout; it must write one delivered line."""
    before = _delivered(c)
    r = c.aelf(*args)
    s.setup_ok(r.returncode == 0, f"aelf {' '.join(args)} exits 0: {r.stderr}")
    s.setup_ok(
        _delivered(c) == before + 1,
        f"aelf {' '.join(args)} to a readable stdout writes one L15 delivered line",
    )
    return r


def _to_closed_pipe(c: s.Case, args: list[str], buffered: bool) -> str:
    """Run `aelf args` with stdout a pipe whose read end is closed; its stderr."""
    rfd, wfd = os.pipe()
    os.close(rfd)
    over = {} if buffered else {"PYTHONUNBUFFERED": "1"}
    try:
        r = subprocess.run(
            [str(s.BIN / "aelf"), *args],
            stdin=subprocess.DEVNULL,
            stdout=wfd,
            stderr=subprocess.PIPE,
            text=True,
            env=c.env(over),
            cwd=str(c.work),
            timeout=s.CMD_TIMEOUT,
            check=False,
        )
    finally:
        os.close(wfd)
    return r.stderr


@pytest.mark.stage0_case("S0-04")
@pytest.mark.parametrize("buffered", [False, True], ids=["unbuffered", "buffered"])
@pytest.mark.parametrize("cmd", ["search", "graph"])
def test_s0_04_l15_closed_pipe_writes_no_delivered(
    run: s.RunFolder, cmd: str, buffered: bool
) -> None:
    c = run.case(f"s0_l15pipe_{cmd}_{'b' if buffered else 'u'}").seeded()
    c.extra_env.update(_peer(c))
    _plain(c, cmd, QUERY)
    before = _delivered(c)
    err = _to_closed_pipe(c, [cmd, QUERY], buffered)
    s.setup_ok("BrokenPipe" in err, f"the run met the closed pipe: {err[-400:]}")
    assert _delivered(c) == before, (
        f"aelf {cmd} to a closed pipe ({'buffered' if buffered else 'unbuffered'}) "
        f"wrote {_delivered(c) - before} L15 delivered line(s)"
    )


@pytest.mark.stage0_case("S0-04")
def test_s0_04_l15_reason_chain_path(run: s.RunFolder) -> None:
    c = run.case("s0_l15chain").seeded()
    c.extra_env.update(_peer(c))
    start = _delivered(c)
    r = c.aelf("reason", QUERY)
    s.setup_ok(
        r.returncode == 0 and "\nchain:\n" in r.stdout and "[scope:peer]" in r.stdout,
        f"reason prints a chain from the peer's belief: {r.stdout}{r.stderr[-400:]}",
    )
    assert _delivered(c) == start + 1, (
        f"a reason run that printed its chain wrote {_delivered(c) - start} "
        "L15 delivered line(s), not 1"
    )
    before = _delivered(c)
    # The shim's print fault raises on the `chain:` line, after the seeds
    # printed and before the chain did.
    r = c.aelf(
        "reason",
        QUERY,
        over={"PYTHONPATH": str(s.SHIM), "S0_PRINT_RAISE": "chain:"},
    )
    s.setup_ok(
        r.returncode != 0 and "seeds:" in r.stdout and "chain:" not in r.stdout,
        f"the chain section raised as it printed (exit {r.returncode}): {r.stderr[-400:]}",
    )
    assert _delivered(c) == before, (
        f"a reason run whose chain didn't print wrote {_delivered(c) - before} "
        "L15 delivered line(s)"
    )
