"""Fixtures for the stage 0 feature status acceptance tests.

`run` gives each test its own run folder under `tmp_path`, checks the
launcher refusals before the test, and after it checks the seal (no `.git`
outside the run folder's `git/` subfolder) and the locks in every temp
store the test used (gate G-locks): any lock the test didn't seed fails
the teardown. Set `AELF_S0_LOCK_REPORT` to an absolute file path to append
each test's `aelf locked` listing there.
"""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _s0  # pyright: ignore[reportMissingImports]

HERE = Path(__file__).resolve().parent
GATE_REASON = (
    "tests/stage0 runs only under the stage 0 harness: set AELF_S0_MAIN_BIN to "
    "the bin folder of an environment installed from main a1087964a (the "
    "harness run scripts set it)"
)


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "stage0_case(case_id): the ACCEPTANCE.md stage 0 check this test runs",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Skip every test in this folder unless the harness set AELF_S0_MAIN_BIN."""
    if os.environ.get("AELF_S0_MAIN_BIN"):
        return
    skip = pytest.mark.skip(reason=GATE_REASON)
    for item in items:
        if HERE in item.path.resolve().parents:
            item.add_marker(skip)


@pytest.fixture
def run(tmp_path: Path, request: pytest.FixtureRequest) -> Iterator[_s0.RunFolder]:
    folder = _s0.RunFolder(tmp_path / "run")
    folder.preflight()
    yield folder
    findings = folder.seal_findings()
    report: list[str] = [f"== {request.node.nodeid}"]
    stray: list[str] = []
    for case in folder.cases:
        lines = case.locked_report()
        report.extend(lines)
        for ln in lines:
            m = re.match(r"\s+\S+ \[.*?\]: (.*)$", ln)
            if m and m.group(1) not in case.expected_locks:
                stray.append(f"{case.name}: {m.group(1)[:60]}")
    target = os.environ.get("AELF_S0_LOCK_REPORT")
    if target and os.path.isabs(target):
        with open(target, "a", encoding="utf-8") as fh:
            fh.write(
                "\n".join(
                    report
                    + [f"  stray: {len(stray)}", f"  seal findings: {len(findings)}"]
                )
                + "\n"
            )
    assert not findings, f"G-seal: .git outside the git/ subfolder: {findings}"
    assert not stray, f"G-locks: locks the test didn't seed: {stray}"
