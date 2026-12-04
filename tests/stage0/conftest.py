"""Fixtures for the stage 0 feature status acceptance tests.

`run` gives each test its own run folder under `tmp_path`, checks the
launcher refusals before the test, and after it checks the seal (no `.git`
outside the run folder's `git/` subfolder) and the locks in every temp
store the test used: any lock the test didn't seed fails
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
    "runs main a1087964a's binaries, so only under the stage 0 harness "
    "(run_acceptance.sh), which sets AELF_S0_MAIN_BIN to the bin folder of an "
    "environment installed from main a1087964a"
)


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "stage0_case(case_id): the stage 0 check this test runs",
    )
    config.addinivalue_line(
        "markers",
        "stage0_main: the test runs main a1087964a's binaries through "
        "AELF_S0_MAIN_BIN; it skips when that is unset",
    )
    config.addinivalue_line(
        "markers",
        "stage0_harness(needs): the test needs a resource only the stage 0 "
        "harness run gives; it skips when AELF_S0_MAIN_BIN is unset",
    )
    config.addinivalue_line(
        "markers",
        "stage0_setup_stop(row): the test is a setup STAGE_REPORT.md lists as "
        "failing by design; without AELF_S0_MAIN_BIN it is a strict xfail",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Without AELF_S0_MAIN_BIN, skip the tests only the stage 0 harness can run.

    `stage0_main` tests run main's binaries and `stage0_harness` tests need a
    resource the harness run gives. `stage0_setup_stop` tests become strict
    xfails, so CI stays green on them and a fix shows as an XPASS failure;
    the harness, which sets the variable, still prints their FAIL lines.
    Every other test here runs only the build's own commands, so it runs
    wherever pytest does, CI included.
    """
    if os.environ.get("AELF_S0_MAIN_BIN"):
        return
    skip = pytest.mark.skip(reason=GATE_REASON)
    for item in items:
        if HERE not in item.path.resolve().parents:
            continue
        if item.get_closest_marker("stage0_main"):
            item.add_marker(skip)
        harness = item.get_closest_marker("stage0_harness")
        if harness is not None:
            item.add_marker(
                pytest.mark.skip(
                    reason=f"needs {harness.args[0]}, which only the stage 0 "
                    "harness run (run_acceptance.sh) gives; it sets AELF_S0_MAIN_BIN"
                )
            )
        stop = item.get_closest_marker("stage0_setup_stop")
        if stop is not None:
            item.add_marker(
                pytest.mark.xfail(
                    reason=f"#2034: STAGE_REPORT.md row {stop.args[0]}: a setup "
                    "that can't run, failing by design",
                    strict=True,
                )
            )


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
    assert not findings, f"seal: .git outside the git/ subfolder: {findings}"
    assert not stray, f"locks: locks the test didn't seed: {stray}"
