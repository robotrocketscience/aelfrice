"""Expected cell values for the stage 0 count checks (S0-04, S0-07).

Ran counts for K01 step rows come from the audit rows main's code writes
for the same fires (prompt-shape gate skips), as ACCEPTANCE.md S0-04 says.
Delivered counts come from the source DESIGN.md section 10 names for each
row. Step rows read each belief record's `steps` list and block rows the
audit row's `block_steps` list (RULINGS_R3.md, step label names ruling).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import _s0 as s  # pyright: ignore[reportMissingImports]

TAG_ROWS = {f"L{i:02d}" for i in range(1, 11)} - {"L07"} | {"L13", "L16", "L17", "L18"}
TAG_ROWS |= {"P02", "P03", "P04", "P05", "P06", "P07", "P08", "P11"}
BLOCK_FIELD_ROWS = {"L14", "P01", "P12", "P14", "P16", "P17", "A03"}
GATE_ALWAYS = {"A02", "A04", "L12", "P14"}  # P14: ACCEPTANCE.md:160, r19


@dataclass
class Expect:
    """Expected cells per row: {row: {column: int | str}}."""

    cells: dict[str, dict[str, int | str]] = field(default_factory=dict)
    loose: dict[str, str] = field(default_factory=dict)

    def set(self, rid: str, **cols: int | str) -> None:
        self.cells.setdefault(rid, {}).update(
            {k.replace("_", " "): v for k, v in cols.items()}
        )


def prompt_rows(store_dir: Any) -> list[dict[str, Any]]:
    return s.audit_rows(store_dir, "user_prompt_submit")


def gate_skipped(row: dict[str, Any]) -> bool:
    return bool(row.get("prompt_shape_gate_skip"))


def step_expect(
    e: Expect, store_dir: Any, rid: str, *, on_rows: list[dict[str, Any]] | None = None
) -> None:
    """A K01 step row's ran and delivered from the audit rows (S0-04)."""
    rows = on_rows if on_rows is not None else prompt_rows(store_dir)
    ran = (
        len(rows) if rid in GATE_ALWAYS else sum(1 for r in rows if not gate_skipped(r))
    )
    dl = s.delivering(rows)
    if rid in TAG_ROWS:
        delivered: int | str = sum(1 for r in dl if s.belief_steps(r, rid))
    elif rid in BLOCK_FIELD_ROWS:
        delivered = sum(1 for r in dl if s.block_steps(r, rid))
    elif rid == "L11":
        delivered = sum(1 for r in rows if r.get("expansion_gate_skipped_bfs"))
    elif rid == "L12":
        delivered = sum(1 for r in rows if gate_skipped(r))
    elif rid == "A01":
        delivered = sum(1 for r in dl if (r.get("n_locked") or 0) > 0)
    elif rid == "A04":
        delivered = sum(
            1 for r in dl if "<session-start>" in str(r.get("rendered_block"))
        )
    elif rid == "P09":
        delivered = "out of reach: a mode"
    elif rid == "L07":
        delivered = "out of reach: no eigenbasis"
    else:
        raise AssertionError(f"no delivered rule for {rid}")
    e.set(rid, ran=ran, delivered=delivered)


def check(g: s.Group, e: Expect, what: str) -> None:
    for rid, cols in e.cells.items():
        for col, want in cols.items():
            got = g.cell(rid, col)
            if isinstance(want, int):
                assert s.count_of(got) == want, (
                    f"{what}: {rid} {col} = {got!r}, script's count {want}"
                )
            else:
                assert got == want, f"{what}: {rid} {col} = {got!r}, want {want!r}"


def never_fired_except(g: s.Group, fired: set[str], what: str) -> None:
    """Rows a scenario doesn't fire show never fired (ruling 16), OOR rows aside."""
    for rid in g.order:
        if rid in fired:
            continue
        if rid in s.OOR_BOTH:
            reason = s.OOR_BOTH[rid]
            assert g.cell(rid, "ran") == f"out of reach: {reason}", (
                f"{what}: {rid} ran {g.cell(rid, 'ran')!r}"
            )
            assert g.cell(rid, "delivered") == f"out of reach: {reason}", (
                f"{what}: {rid}"
            )
            continue
        for col in ("ran", "delivered"):
            assert g.cell(rid, col) == "never fired", (
                f"{what}: unfired {rid} {col} = {g.cell(rid, col)!r}"
            )
        want_fin = "never fired" if rid in s.HELPER_ROWS else "-"
        assert g.cell(rid, "finished") == want_fin, (
            f"{what}: {rid} finished {g.cell(rid, 'finished')!r}"
        )


def no_forbidden_values(g: s.Group, rows: set[str], what: str) -> None:
    """S0-04 accepts only counts, listed out-of-reach cells, and B03's block."""
    for rid in rows:
        for col in ("ran", "delivered"):
            got = g.cell(rid, col)
            assert not got.startswith(("no counter", "log missing", "log off")), (
                f"{what}: {rid} {col} {got!r}"
            )
            assert got != "never fired", (
                f"{what}: fired row {rid} {col} shows never fired"
            )
