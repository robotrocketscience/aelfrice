"""Shared pytest fixtures (#319 v2.0 bench-gate harness).

The bench-gate harness consumes the v2.0 evaluation corpus from #307. Corpus
content lives in the private lab repo only; the public repo carries the
schema contract and harness scaffold. The `AELFRICE_CORPUS_ROOT` env var
points the harness at a mounted corpus. When the var is unset, or when a
specific module directory is empty, bench-gate tests skip cleanly so public
CI passes without corpus access.

See `tests/corpus/v2_0/README.md` for the schema contract.
"""
from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import NoReturn

import pytest

from tests.bench_gate.null_model import exempt_gate_modules
# #1746: pytest finds hooks by name in this module, so importing them here
# is what turns the guard on. See tests/source_scan_guard.py.
from tests.mutation_tmp import pytest_sessionfinish as pytest_sessionfinish
from tests.source_scan_guard import install as install_source_scan_guard
from tests.source_scan_guard import (
    pytest_make_collect_report as pytest_make_collect_report,
)
from tests.source_scan_guard import pytest_runtest_call as pytest_runtest_call
from tests.source_scan_guard import pytest_runtest_setup as pytest_runtest_setup
from tests.source_scan_guard import (
    pytest_runtest_teardown as pytest_runtest_teardown,
)
from tests.bench_protocol import (
    BENCH_MEASUREMENT_PROPERTY,
    BENCH_NULL_VERDICT_PROPERTY,
    BENCH_VERDICT_ACCEPT,
    BENCH_VERDICT_REJECT,
    NO_VERDICT_RECORDED,
)

install_source_scan_guard()

CORPUS_ENV_VAR = "AELFRICE_CORPUS_ROOT"

CORPUS_SCHEMA_PROPERTY = "corpus_schema"
"""`record_property` key `tests/test_corpus_schema.py` reports rows under.

The schema validator read the public corpus tree, which holds no rows,
so every one of its assertions skipped on every run for the life of the
file (#1580). The shape of that failure is that "0 rows validated" and
"every row is valid" produce the same green tail, so the count is
printed rather than left to be inferred.
"""

TIMEOUT_SCALE_ENV_VAR = "AELF_TEST_TIMEOUT_SCALE"
"""Multiplier applied to every resolved pytest-timeout budget (#1472)."""

MAX_TIMEOUT_SCALE = 1000.0
"""Upper bound on the scale, above which it is treated as malformed.

Not a policy on how patient anyone may be. `pytest.mark.timeout` is
handed the product, and a large enough one reaches `inf` or a value
`signal.setitimer` refuses, which aborts the whole session with
INTERNALERROR rather than failing one test. A typo in an environment
variable must not be able to do that.
"""

DEFAULT_TIMEOUT_SCALE = 4.0
"""Headroom for a loaded developer machine. CI pins this to 1.

Sized from the #1472 census rather than picked: the three tests that lost
the PR gate ran in 1.48 s, 0.43 s and 0.17 s unloaded against a 5 s budget,
and failed it at load ~30. A gate that a 3x slowdown defeats is measuring
the machine. 4x is one binding step past the observed spread and still
leaves a 30 s unit test terminating inside two minutes.
"""


def _timeout_scale() -> float:
    """Resolve the scale from the environment, falling back to the default.

    Never raises and never returns a non-positive value. A malformed
    setting must not decide how long the suite is allowed to run, and a
    scale of zero would disable pytest-timeout outright — which is the
    one outcome worse than a timeout that is too tight.
    """
    raw = os.environ.get(TIMEOUT_SCALE_ENV_VAR)
    if raw is None:
        return DEFAULT_TIMEOUT_SCALE
    try:
        scale = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_TIMEOUT_SCALE
    if not math.isfinite(scale) or scale <= 0 or scale > MAX_TIMEOUT_SCALE:
        return DEFAULT_TIMEOUT_SCALE
    return scale


def _resolved_timeout(item: pytest.Item, env_timeout: object) -> float | None:
    """The budget pytest-timeout would apply to `item`, before scaling.

    Mirrors `pytest_timeout._get_item_settings`: the closest `timeout`
    marker wins, and only in its absence does the ini/CLI value apply.
    That order is the whole reason this hook exists — raising the ini
    `timeout`, or passing `--timeout`, provably cannot reach the 179
    per-test markers, because the marker is consulted first.

    Returns `None` when there is nothing to scale: no marker and no ini
    value, a non-numeric marker argument, or a value of zero, which
    pytest-timeout reads as "disabled".
    """
    marker = item.get_closest_marker("timeout")
    value: object = None
    if marker is not None:
        if marker.args:
            value = marker.args[0]
        elif "timeout" in marker.kwargs:
            value = marker.kwargs["timeout"]
    if value is None:
        value = env_timeout
    try:
        resolved = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return resolved if resolved > 0 else None


def pytest_collection_modifyitems(
    config: pytest.Config,
    items: list[pytest.Item],
) -> None:
    """Scale every test's wall-clock timeout by `AELF_TEST_TIMEOUT_SCALE`.

    #1472. The global budget is sized for an idle machine, so a developer
    running the suite under real load loses tests that have no defect —
    twelve PR-gate attempts went that way, and `aelf-pr-open.sh` runs
    pytest with `-x`, so the first such loss ends the run.

    Scaling at collection is what reaches the whole population. The ini
    value governs only unmarked tests; 179 tests carry their own marker
    and a further handful carry one built from a module constant, which
    a static census misses entirely. Re-adding the marker with
    `append=False` puts it where `get_closest_marker` looks first, so it
    wins over the test's own — that is the load-bearing detail, and
    flipping it to `append=True` makes the scale silently inert for
    every marked test while still passing for unmarked ones.

    CI pins the scale to 1, per workflow. The suite there runs on a
    dedicated runner, and a 4x-looser budget would weaken hang detection
    in `ci.yml`, which carries no `timeout-minutes` backstop. `publish.yml`
    has a 30-minute job limit, far coarser than any one test's budget.

    One deliberate side effect: an item that carried no `timeout` marker
    gains one, so it starts matching `-m timeout` and stops matching
    `-m "not timeout"`. Nothing in the suite selects on that marker, and
    the alternative — leaving the ini population unscaled — would give a
    loaded machine headroom on 179 tests and none on the rest.
    """
    scale = _timeout_scale()
    if scale == 1.0:
        return
    env_timeout = getattr(config, "_env_timeout", None)
    for item in items:
        resolved = _resolved_timeout(item, env_timeout)
        if resolved is None:
            continue
        # Carry the marker's other keywords through. `pytest-timeout`
        # takes `method`, `func_only` and `disable_debugger_detection`
        # alongside the budget, and re-adding a bare
        # `pytest.mark.timeout(N)` in front of one that set them would
        # silently drop them — turning a test that needs the thread
        # method into one that does not have it. No marker in the suite
        # uses them today; that is exactly why this would go unnoticed.
        marker = item.get_closest_marker("timeout")
        kwargs = dict(marker.kwargs) if marker is not None else {}
        kwargs.pop("timeout", None)
        item.add_marker(
            pytest.mark.timeout(resolved * scale, **kwargs), append=False,
        )


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register `--run-perf`, the opt-in for the latency benchmarks.

    Four modules gate a latency assertion on a `_has_run_perf` helper
    that reads this option (`test_bm25_index.py`, `test_heat_kernel.py`,
    `test_graph_spectral.py`, `test_hrr_struct_index.py`). Until #1160
    nothing registered it: `test_bm25_index.py` carried a
    `pytest_addoption` stub, but pytest only calls that hook from
    `conftest.py` or an installed plugin, never from a plain test
    module. So `getoption` always raised, every helper fell back to
    False, and `pytest --run-perf` failed outright with
    `unrecognized arguments` (exit 4) — the tests could not be opted
    into at all, only reached by editing the guard.

    Registering here rather than re-stubbing per module keeps one
    authority for the flag. Default False, so the suite's behaviour is
    unchanged unless the flag is passed.
    """
    parser.addoption(
        "--run-perf",
        action="store_true",
        default=False,
        help=(
            "run the latency benchmarks (large synthetic stores; wall-clock "
            "assertions, so results are load-sensitive)"
        ),
    )


# The one skip reason for the whole tier, so the terminal summary below can
# recognise these skips by prefix rather than by re-deriving which tests are
# bench-gated. It names the issue that decided the tier runs lab-side, because
# the failure this guards against is a reader concluding the quality tier ran
# (#1456 AC1).
BENCH_GATE_SKIP_REASON: str = (
    f"{CORPUS_ENV_VAR} not set or not a directory; skipping bench-gate test "
    "(lab corpus absent by design — see #1420 §3; the corpus is private and "
    "this repository is public)"
)


ARCHIVE_EXTRA_NAME = "archive"

ARCHIVE_EXTRA_SKIP_REASON: str = (
    f"requires the '{ARCHIVE_EXTRA_NAME}' extra: "
    "uv sync --all-groups --all-extras (or --extra archive). cryptography is "
    "an optional dependency, and these tests cover the uninstall --archive "
    "path — see #1548"
)
"""The one skip reason for every archive-extra skip (#1548 AC2).

`pytest.importorskip("cryptography")` writes "could not import
'cryptography'", which names the import and not the thing a contributor
has to do about it. The eight uninstall-archive tests are the ones whose
absence matters most — they cover encrypting a store on the way out and
proving the plaintext artifacts are gone — and under the setup command
this repository used to document they all skipped, so a local green was
weaker than the green that gates the merge.

One shared string, for the same reason `BENCH_GATE_SKIP_REASON` is one:
the terminal summary recognises these skips by this text rather than
re-deriving which tests are archive-gated.
"""


def requires_archive_extra() -> ModuleType:
    """Skip unless the `archive` extra is installed, naming the extra.

    Returns the `cryptography` module so a caller that needs a symbol from
    it can bind one without a second import.
    """
    return pytest.importorskip("cryptography", reason=ARCHIVE_EXTRA_SKIP_REASON)


def _corpus_root() -> Path | None:
    raw = os.environ.get(CORPUS_ENV_VAR)
    if not raw:
        return None
    p = Path(raw).expanduser()
    return p if p.is_dir() else None


# A corpus module that exists but cannot be graded skips with its own
# reason, distinct from the whole-tier one above. Every such skip is
# written by `skip_corpus_module` so this stays the only shape to parse.
#
# The `why` group is open rather than an alternation of the states known
# today. It used to read `missing|empty`, which meant a module skipped
# for any third reason — an under-`MIN_ROWS` floor, the state a
# half-built module is actually in — matched nothing, printed neither
# "executed" nor "no verdict", and vanished from the tier summary
# altogether (#1581). Matching the token and looking its sentence up
# below makes an unrecognised state report as unverified instead of
# disappearing.
_MODULE_SKIP_RE = re.compile(
    r"corpus module '(?P<module>[^']+)' (?P<why>[a-z][a-z-]*) under "
)

# Skip state -> (summary sentence, does the tier still owe a verdict).
# "no verdict" and "unverified" are deliberately different words: a
# missing or empty module was never delivered, while an underfilled one
# was delivered half-built and reads as absent unless it is named.
CORPUS_SKIP_STATES: dict[str, str] = {
    "missing": "the corpus module is missing. This module's gate has no verdict.",
    "empty": "the corpus module is empty. This module's gate has no verdict.",
    "underfilled": (
        "the corpus module is underfilled — below the gate's row floor. "
        "This module is UNVERIFIED, not absent."
    ),
    "ungradeable": (
        "the corpus module holds rows the gate cannot grade. This module "
        "is UNVERIFIED, not absent."
    ),
}

_UNKNOWN_SKIP_STATE = (
    "the corpus module skipped in an unrecognised state. This module is "
    "UNVERIFIED."
)


def skip_corpus_module(
    module: str, why: str, root: Path, detail: str = ""
) -> NoReturn:
    """Skip the test with the one reason shape the tier summary parses.

    Every corpus-state skip in `tests/bench_gate/` goes through here.
    `tests/test_bench_gate_null_model_1581.py` fails on a bare
    `pytest.skip` that mentions a corpus, because a bespoke message is
    exactly how an under-floor module went unreported for the life of
    the summary.
    """
    if why not in CORPUS_SKIP_STATES:
        raise ValueError(
            f"unknown corpus skip state {why!r}; add it to CORPUS_SKIP_STATES "
            f"so the tier summary has a sentence for it"
        )
    suffix = f": {detail}" if detail else ""
    pytest.skip(f"corpus module {module!r} {why} under {root}{suffix}")


def require_min_rows(
    rows: list[dict], *, module: str, minimum: int, root: Path, detail: str = ""
) -> None:
    """Skip as `underfilled` when a module has too few rows to grade."""
    if len(rows) < minimum:
        skip_corpus_module(
            module,
            "underfilled",
            root,
            detail=f"{len(rows)} rows < {minimum} floor"
            + (f"; {detail}" if detail else ""),
        )


@dataclass(frozen=True)
class BenchTierTally:
    """How the bench-gate tier classifies one run's bench-gated reports."""

    executed: int
    """Reports that produced an ACCEPT verdict, plus exempt-module reports."""

    rejected: dict[str, str]
    """Corpus module -> why its own null model defeated the gate."""

    unverified: dict[str, str]
    """Where -> why no usable verdict came back. Not executed, not rejected."""

    measurements: list[str]
    """Every measurement line the reports attached, in report order."""


def tally_bench_reports(
    reports: Iterable[object], *, exempt_modules: frozenset[str]
) -> BenchTierTally:
    """Classify bench-gated reports into executed, rejected, and unverified.

    A scored gate is counted as executed only when it carries a
    `BENCH_NULL_VERDICT_PROPERTY` saying ACCEPT. That requirement, not
    the marker, is what makes the headline number mean something: before
    #1581 any bench-gated report incremented it, so a gate whose guard
    raised — or whose guard call was present in the file but never
    reached — was reported as evidence it never produced.

    Exempt modules have no guard to run and are counted on the marker
    alone; the registry names each exemption and the reason for it.
    """
    executed = 0
    rejected: dict[str, str] = {}
    unverified: dict[str, str] = {}
    measurements: list[str] = []
    for rep in reports:
        nodeid = str(getattr(rep, "nodeid", ""))
        stem = Path(nodeid.partition("::")[0]).stem
        verdicts: list[tuple[str, str, str]] = []
        for key, value in getattr(rep, "user_properties", ()):
            if key == BENCH_MEASUREMENT_PROPERTY:
                measurements.append(str(value))
            elif key == BENCH_NULL_VERDICT_PROPERTY:
                module, _, rest = str(value).partition("|")
                state, _, why = rest.partition("|")
                verdicts.append((module, state, why))
        if not verdicts:
            if stem in exempt_modules:
                executed += 1
            else:
                unverified[nodeid or "<unidentified test>"] = NO_VERDICT_RECORDED
            continue
        # Worst state wins: one REJECT among several verdicts on the
        # same report still means the run graded nothing trustworthy.
        for module, state, why in verdicts:
            if state == BENCH_VERDICT_REJECT:
                rejected.setdefault(module, why)
            elif state != BENCH_VERDICT_ACCEPT:
                unverified.setdefault(
                    module, why or "the shipped arm recorded no score"
                )
        if all(state == BENCH_VERDICT_ACCEPT for _, state, _ in verdicts):
            executed += 1
    return BenchTierTally(
        executed=executed,
        rejected=rejected,
        unverified=unverified,
        measurements=measurements,
    )


def _skip_reason(rep: object) -> str:
    """The reason text of a skip report, or '' if it has none."""
    longrepr = getattr(rep, "longrepr", None)
    if isinstance(longrepr, tuple) and len(longrepr) == 3:
        return str(longrepr[2])
    return ""


def _report_archive_extra_skips(terminalreporter) -> None:  # type: ignore[no-untyped-def]
    """Name the missing extra in the tail, not just in `-rs` (#1548 AC2).

    A skip caused by a missing optional dependency is invisible in
    `N passed, M skipped`, and the contributor who reads that tail as a
    pass is exactly the reader this reports to. Classification is by skip
    reason, so a test that skips inside an archive module for an
    unrelated cause is not folded in.
    """
    n = sum(
        1
        for rep in terminalreporter.stats.get("skipped", [])
        if ARCHIVE_EXTRA_SKIP_REASON in _skip_reason(rep)
    )
    if not n:
        return
    terminalreporter.write_sep("-", "optional extras")
    terminalreporter.write_line(
        f"{n} test(s) skipped for the missing '{ARCHIVE_EXTRA_NAME}' extra. "
        f"These are the uninstall --archive gates; they did NOT run. Install "
        f"it with `uv sync --all-groups --all-extras`, which is what "
        f"CONTRIBUTING.md documents and what CI installs (#1548)."
    )


def _report_corpus_schema(terminalreporter) -> None:  # type: ignore[no-untyped-def]
    """Print how many corpus rows the schema validator actually read (#1580).

    Its own section rather than a line in the bench-gate block: schema
    validation is not a bench gate, it runs whether or not a corpus is
    mounted, and folding it in would make the tier's counts read as
    covering it.

    `error` is read alongside `passed` and `failed` because a test that
    dies in setup or teardown is the run where the count is most
    missing, and it is the one outcome that never also appears under
    `passed`. Lines are deduplicated: a teardown error files a second
    report for a test whose call phase already passed, and both carry
    the same recorded properties.
    """
    seen: set[str] = set()
    for outcome in ("passed", "failed", "error"):
        for rep in terminalreporter.stats.get(outcome, []):
            for key, value in getattr(rep, "user_properties", ()):
                if key == CORPUS_SCHEMA_PROPERTY:
                    seen.add(str(value))
    if not seen:
        return
    terminalreporter.write_sep("-", "corpus schema")
    for line in sorted(seen):
        terminalreporter.write_line(f"  {line}")


def pytest_terminal_summary(terminalreporter) -> None:  # type: ignore[no-untyped-def]
    """Report the bench-gate tier per module, executed against skipped.

    #1456 AC2 got the aggregate count: without it the tier's skips are
    indistinguishable from every other skip in a `N passed, M skipped`
    tail, and a reader checking whether the quality gates ran sees a
    green run and concludes they did.

    An aggregate is not enough once a corpus exists, which is #1477 AC3.
    The corpus covers 3 of the modules scaffolded in `tests/corpus/`, so
    a lab-side run with `AELFRICE_CORPUS_ROOT` set reports a healthy
    "N passed" while most of the tier skipped for want of rows — the
    same misreading one level in. The three states are therefore
    reported separately and by name:

    * the whole tier skipped, because no corpus root is set at all;
    * a named module skipped, because it is missing or holds no rows;
    * a bench-gated test actually executed.

    Classification is by skip *reason*, not by re-deriving which tests
    carry the marker, so an unrelated skip inside a bench-gated module
    is not folded in. Executed tests are counted off the marker, which
    is the only place that signal survives to summary time.
    """
    _report_archive_extra_skips(terminalreporter)
    _report_corpus_schema(terminalreporter)

    stats = terminalreporter.stats
    tier_skips = 0
    by_module: dict[tuple[str, str], int] = {}
    for rep in stats.get("skipped", []):
        reason = _skip_reason(rep)
        # Matched on the shared reason, not on the env var name inside
        # it: the corpus-schema walk names the same variable in its own
        # skips (#1580), and counting those here would attribute them to
        # the retrieval / compression / clustering gates, which is the
        # direction that overstates how blocked the tier is.
        if BENCH_GATE_SKIP_REASON in reason:
            tier_skips += 1
            continue
        m = _MODULE_SKIP_RE.search(reason)
        if m:
            key = (m.group("module"), m.group("why"))
            by_module[key] = by_module.get(key, 0) + 1

    bench_reports = [
        rep
        for outcome in ("passed", "failed")
        for rep in stats.get(outcome, [])
        if "bench_gated" in getattr(rep, "keywords", {})
    ]
    tally = tally_bench_reports(bench_reports, exempt_modules=exempt_gate_modules())
    executed = tally.executed
    rejected = tally.rejected

    if not (tier_skips or by_module or executed or rejected or tally.unverified):
        return

    terminalreporter.write_sep("-", "bench-gate tier")
    if tier_skips:
        terminalreporter.write_line(
            f"{tier_skips} bench-gate tests skipped: lab corpus absent by "
            f"design (#1420 §3). These are the retrieval / compression / "
            f"clustering quality gates; they did NOT run. Set "
            f"{CORPUS_ENV_VAR} to a corpus root to execute them."
        )
    if executed:
        terminalreporter.write_line(
            f"{executed} bench-gate tests executed against the corpus."
        )
    if rejected:
        terminalreporter.write_line(
            f"{len(rejected)} corpus module(s) REJECTED by their own null "
            f"model (#1581). A rejected corpus counts as neither executed "
            f"nor skipped: the gate ran and produced no verdict."
        )
        for module, why in sorted(rejected.items()):
            terminalreporter.write_line(
                f"  module {module!r}: REJECTED — {why}"
            )
    if tally.unverified:
        terminalreporter.write_line(
            f"{len(tally.unverified)} bench-gate test(s) produced NO "
            f"null-model verdict (#1581) and are NOT in the executed count."
        )
        for where, why in sorted(tally.unverified.items()):
            terminalreporter.write_line(f"  {where}: UNVERIFIED — {why}")
    for (module, why), n in sorted(by_module.items()):
        sentence = CORPUS_SKIP_STATES.get(why, _UNKNOWN_SKIP_STATE)
        terminalreporter.write_line(
            f"  module {module!r}: {n} test(s) skipped — {sentence}"
        )
    for line in sorted(tally.measurements):
        terminalreporter.write_line(f"  {line}")


@pytest.fixture(scope="session")
def aelfrice_corpus_root() -> Path:
    """Resolve `AELFRICE_CORPUS_ROOT` to a directory; skip the test otherwise.

    Tests that depend on labeled corpus rows should request this fixture and
    will skip on public CI where the env var is unset.
    """
    root = _corpus_root()
    if root is None:
        pytest.skip(BENCH_GATE_SKIP_REASON)
    return root


@pytest.fixture(autouse=True)
def _skip_bench_gated_without_corpus(request: pytest.FixtureRequest) -> None:
    """Autouse guard: any test marked `bench_gated` skips when corpus is absent.

    Backstops the `aelfrice_corpus_root` fixture for marker-only tests that
    forget to request it explicitly.
    """
    if "bench_gated" not in request.keywords:
        return
    if _corpus_root() is None:
        pytest.skip(BENCH_GATE_SKIP_REASON)


def load_corpus_module(root: Path, module: str) -> list[dict]:
    """Load every `*.jsonl` row under `root/<module>/`. Skip if empty."""
    mod_dir = root / module
    if not mod_dir.is_dir():
        skip_corpus_module(module, "missing", root)
    rows: list[dict] = []
    for p in sorted(mod_dir.glob("*.jsonl")):
        with p.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
    if not rows:
        skip_corpus_module(module, "empty", root)
    return rows


# ---------------------------------------------------------------------------
# #1431 — keep the suite out of the contributor's ambient uv/XDG config.
# ---------------------------------------------------------------------------

# uv-tool detection is env-first: `UV_TOOL_DIR` wins outright, then
# `XDG_DATA_HOME` / `APPDATA` select the platform default
# (`lifecycle._uv_tool_dir`). Every test that builds a fake tools tree under
# a sandbox home is therefore only correct on a machine where none of these
# are exported — green on CI, red for any contributor who sets one, and
# `UV_TOOL_DIR` is the very override #1431 added. Measured on the #1431
# branch before this fixture: `XDG_DATA_HOME=/tmp/xdgfake pytest
# tests/test_uv_tool_layout_1431.py tests/test_upgrade_ux.py
# tests/test_auto_install.py` gave 10 failed / 65 passed against 75 passed
# with the variable unset.
#
# Cleared session-wide rather than per-module: any future consumer of uv's
# layout inherits the isolation, and a test that *wants* one of these sets
# it explicitly with its own function-scoped monkeypatch.
_AMBIENT_LAYOUT_ENV_VARS: tuple[str, ...] = (
    "UV_TOOL_DIR",
    "UV_TOOL_BIN_DIR",
    "XDG_DATA_HOME",
    "XDG_BIN_HOME",
    "APPDATA",
)


# #1634: the transcript logger skips a turn when the host's entrypoint is
# headless, so a suite run from `claude -p` or an Agent SDK app would drop
# the turns the logger tests expect. Measured on the #1634 branch before
# this: `CLAUDE_CODE_ENTRYPOINT=sdk-cli` failed 36 tests in four logger
# modules that pass with it unset. A test that wants a headless host sets
# the variable with its own function-scoped monkeypatch.
@pytest.fixture(scope="session", autouse=True)
def _clear_ambient_host_entrypoint() -> Iterator[None]:
    """Unset the host's entrypoint for the whole suite (#1634)."""
    mp = pytest.MonkeyPatch()
    try:
        mp.delenv("CLAUDE_CODE_ENTRYPOINT", raising=False)
        yield
    finally:
        mp.undo()


@pytest.fixture(scope="session", autouse=True)
def _clear_ambient_layout_env() -> Iterator[None]:
    """Unset uv/XDG layout variables for the whole suite (#1431)."""
    mp = pytest.MonkeyPatch()
    try:
        for name in _AMBIENT_LAYOUT_ENV_VARS:
            mp.delenv(name, raising=False)
        yield
    finally:
        mp.undo()


#: Git's location variables, cleared for the whole suite by
#: `_sandbox_real_home` (#1707). `tests/test_git_env_scrub_1707.py` keeps
#: its own copy of this list on purpose, so dropping a name here fails it.
GIT_LOCATION_VARS: tuple[str, ...] = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_CEILING_DIRECTORIES",
    "GIT_DISCOVERY_ACROSS_FILESYSTEM",
)

#: Git's config and template variables, cleared for the whole suite by
#: `_sandbox_real_home` (#1714). `GIT_CONFIG_SYSTEM` is also switched off by
#: `GIT_CONFIG_NOSYSTEM`; clearing it keeps a child that drops that switch
#: from reading the contributor's file. `tests/test_git_config_sandbox_1714.py`
#: keeps its own copy of this list.
GIT_CONFIG_CLEARED_VARS: tuple[str, ...] = (
    "GIT_CONFIG_SYSTEM",
    "GIT_CONFIG_COUNT",
    "GIT_CONFIG_PARAMETERS",
    "GIT_TEMPLATE_DIR",
)


# ---------------------------------------------------------------------------
# #1320 — keep the suite out of the contributor's real home directory.
# ---------------------------------------------------------------------------

# Every module-level constant below is derived from `Path.home()` at import
# time and is *written* during a plain `pytest tests` run. Pinning them here
# is the enforcement half of #1320; the source half (late-bound `= None`
# parameter defaults instead of pre-bound `Path` defaults) is what makes the
# pin reach the call sites at all.
#
# Auditing note: a pin is only load-bearing if the consumer reads the module
# attribute at call time. `tests/test_home_path_isolation_1320.py` asserts
# that property directly, so a future function that re-binds a home path as
# a parameter default fails there rather than silently escaping this fixture.
REAL_HOME: Path = Path.home()
"""The contributor's actual home, captured before `_sandbox_real_home` runs.

conftest is imported during collection; the session fixture below does not
apply until the first test sets up. So this is the last point at which the
real home is observable from inside the suite.

`tests/test_home_path_isolation_1320.py` needs it: its structural guard asks
"is this parameter default rooted under the user's home", and once the
fixture has repointed `HOME` at a sandbox, a default bound at import from
the *real* home is no longer relative to `Path.home()` — so the guard would
pass on exactly the defect it exists to catch.
"""

_HOME_PINS: list[tuple[str, str, str]] = [
    # (module, attribute, relative path under the sandbox home)
    ("aelfrice.auto_install", "AELFRICE_DOTDIR", ".aelfrice"),
    ("aelfrice.auto_install", "STAMP_PATH", ".aelfrice/installed-manifest-version"),
    ("aelfrice.auto_install", "OPT_OUT_PATH", ".aelfrice/opt-out-hooks.json"),
    ("aelfrice.setup", "USER_SETTINGS_PATH", ".claude/settings.json"),
    ("aelfrice.setup", "SLASH_COMMANDS_DIR_DEFAULT", ".claude/commands/aelf"),
    ("aelfrice.lifecycle", "CACHE_DIR", ".cache/aelfrice"),
    ("aelfrice.lifecycle", "CACHE_FILE", ".cache/aelfrice/update_check.json"),
    ("aelfrice.lifecycle", "MIGRATED_TO_UV_SENTINEL", ".aelfrice/migrated-to-uv"),
    ("aelfrice.temporal_spine", "SPINE_BACKFILLED_SENTINEL", ".aelfrice/spine-backfilled"),
    ("aelfrice.mcp_cleanup", "MCP_CLEANUP_SENTINEL", ".aelfrice/mcp-surface-removed"),
    # Read-only today, but pinned so the dotdir stays internally
    # consistent: `test_uninstall_dotdir` asserts HOOK_FAILURES_LOG is
    # addressed relative to AELFRICE_DOTDIR, and that invariant has to
    # survive the sandbox as well as the real host.
    ("aelfrice.doctor", "HOOK_FAILURES_LOG", ".aelfrice/logs/hook-failures.log"),
    ("aelfrice.doctor", "_AELFRICE_PROJECTS_DIR", ".aelfrice/projects"),
    ("aelfrice.telemetry", "DEFAULT_TELEMETRY_PATH", ".aelfrice/telemetry.jsonl"),
    ("aelfrice.transcript_logger", "LEGACY_TRANSCRIPTS_DIR", ".aelfrice/transcripts"),
]

# Sentinels whose guard is `path.exists() -> no-op`. Pinning one of these at
# a *fresh* tmp path is worse than not pinning it: the short-circuit stops
# firing and the guarded side effect (a real `uv tool install --force
# aelfrice`, a real spine backfill) runs on every call. Pre-create them.
_PRECREATED_SENTINELS: frozenset[str] = frozenset({
    "MIGRATED_TO_UV_SENTINEL",
    "SPINE_BACKFILLED_SENTINEL",
    "MCP_CLEANUP_SENTINEL",
})


#: `AELFRICE_*` settings in the environment the suite was started from,
#: read at import, before any fixture pins one. `AELFRICE_CORPUS_ROOT` is
#: kept: a contributor sets it on purpose to run the corpus-gated tests.
_AMBIENT_AELFRICE_VARS: tuple[str, ...] = tuple(sorted(
    name for name in os.environ
    if name.startswith("AELFRICE_") and name != CORPUS_ENV_VAR
))


@pytest.fixture(scope="session", autouse=True)
def _clear_ambient_aelfrice_env() -> Iterator[None]:
    """Unset the contributor's `AELFRICE_*` settings for the whole suite.

    A host that exports aelfrice knobs (for example `AELFRICE_AGENT_CONTEXT=0`,
    or `AELFRICE_TURN_DIFFERENTIAL` with `AELFRICE_RETRIEVAL_TOKEN_BUDGET`)
    otherwise reaches every hook a test calls and every subprocess it starts:
    eight `test_agent_context_hook.py` tests and
    `test_block_ceiling_hermetic_home_1716.py` failed on such a machine and
    passed on CI. `_sandbox_real_home` depends on this fixture, so the pins it
    sets (`AELFRICE_DB`, `AELFRICE_USER_DB`, ...) land after the clear.
    """
    mp = pytest.MonkeyPatch()
    try:
        for name in _AMBIENT_AELFRICE_VARS:
            mp.delenv(name, raising=False)
        yield
    finally:
        mp.undo()


@pytest.fixture(scope="session", autouse=True)
def _sandbox_real_home(
    tmp_path_factory: pytest.TempPathFactory,
    _clear_ambient_aelfrice_env: None,
) -> Iterator[Path]:
    """Redirect every written home-derived path at a session sandbox (#1320).

    Without this the suite rewrote `~/.aelfrice/opt-out-hooks.json` (losing
    the `opt_out_hosts` key), `~/.aelfrice/installed-manifest-version`,
    `~/.claude/commands/aelf/` (pruning user-authored files),
    `~/.cache/aelfrice/update_check.json`, and created
    `~/.aelfrice/spine-backfilled`, which permanently suppresses the
    one-shot spine backfill on the contributor's machine.

    `AELF_NO_UPDATE_CHECK` is set because no `setattr` can reach the update
    check: `maybe_check_for_update_async` spawns a *detached interpreter*
    that re-imports `aelfrice.lifecycle` and recomputes `CACHE_FILE` from
    the real home. The env var is the only lever that crosses that boundary.

    `AELFRICE_DB` is pinned for the same reason (#1678): a detached
    `aelf ingest-transcript` child otherwise resolves the real repo store.

    Session-scoped, so a test wanting per-test control still overrides it
    with its own function-scoped `monkeypatch` (which is restored after).
    """
    import importlib

    home = tmp_path_factory.mktemp("sandbox_home")
    mp = pytest.MonkeyPatch()
    try:
        # HOME is the only lever that crosses a process boundary, and the
        # suite is full of subprocess-driven CLI tests: a child re-imports
        # aelfrice in a fresh interpreter and recomputes every constant
        # below from the real home, where no `setattr` can follow it.
        # Setting it here (children inherit) is what actually stops the
        # `aelf setup` integration tests rewriting ~/.aelfrice.
        mp.setenv("HOME", str(home))
        if TIMEOUT_SCALE_ENV_VAR not in os.environ:
            mp.setenv(TIMEOUT_SCALE_ENV_VAR, str(DEFAULT_TIMEOUT_SCALE))
        mp.setenv("AELF_NO_UPDATE_CHECK", "1")
        # #1513, and for the same reason: the SessionStart sidecar warm
        # spawns a detached interpreter that recomputes `db_path()` for
        # itself, so no `setattr` in this process can steer it. Off by
        # default here so the ~100 tests that call `session_start()` do not
        # each fork a process that opens some other store; the #1513 tests
        # re-enable it with a function-scoped monkeypatch.
        mp.setenv("AELF_NO_SIDECAR_WARM", "1")
        # #1678, the same lever again: PreCompact and the Stop flush spawn
        # a detached `aelf ingest-transcript` that resolves its store with
        # `db_path()`. Unpinned, that falls through to the git common dir
        # of the test's cwd, which is the contributor's real
        # `<repo>/.git/aelfrice/memory.db`, so fixture beliefs landed in
        # the store that injects into real sessions. `HOME` does not cover
        # it, because the git-dir branch wins before the home fallback.
        # A test that exercises git-dir resolution deletes this with a
        # function-scoped `monkeypatch.delenv`.
        mp.setenv("AELFRICE_DB", str(home / "memory.db"))
        # #1681, the same lever for the user-scope lock store. Its default
        # is `DEFAULT_DB_DIR`, bound from the real home when `db_paths` is
        # first imported, so `HOME` alone does not move it in this process.
        mp.setenv("AELFRICE_USER_DB", str(home / "user" / "memory.db"))
        # #1707: git hooks export `GIT_DIR` and its siblings, so a suite run
        # from inside one (or any shell that sets them) points every
        # `git init` in a tmp dir, and every git-dir store lookup, at the
        # outer repository. Measured: 129 tests failed and an `aelfrice/`
        # store appeared in the outer `.git`. A test that needs one of these
        # sets it with its own function-scoped `monkeypatch`.
        for var in GIT_LOCATION_VARS:
            mp.delenv(var, raising=False)
        # #1714: `HOME` hides the contributor's `~/.gitconfig`, but other
        # variables reach git's config without it. `GIT_CONFIG_GLOBAL` and
        # `GIT_CONFIG_SYSTEM` name config files directly, `GIT_CONFIG_COUNT`
        # and `GIT_CONFIG_PARAMETERS` carry settings in the environment, and
        # `GIT_TEMPLATE_DIR` names the hooks every `git init` copies.
        # Measured on 33 git-using test files with an external
        # `core.hooksPath`: exporting `GIT_CONFIG_GLOBAL` failed 20 tests,
        # errored 6, and ran the external hooks 596 times. The global config
        # is pinned to `.gitconfig` in the sandbox home, which also stops git
        # reading `$XDG_CONFIG_HOME/git/config`; a test that sets its own
        # `HOME` no longer moves it, so such a test sets `GIT_CONFIG_GLOBAL`
        # too. A test that needs any of these sets it with its own
        # function-scoped `monkeypatch`.
        global_config = home / ".gitconfig"
        mp.setenv("GIT_CONFIG_GLOBAL", str(global_config))
        mp.setenv("GIT_CONFIG_NOSYSTEM", "1")
        for var in GIT_CONFIG_CLEARED_VARS:
            mp.delenv(var, raising=False)
        # #1698: `aelf setup` installs a git `post-commit` hook into the
        # repository of its cwd, and the suite runs from inside the
        # contributor's checkout, whose hooks directory every worktree
        # shares. Unpinned, one test run installed a hook that every sister
        # session's commits then ran. The installer tests use their own
        # temporary repositories and delete this with `monkeypatch.delenv`.
        mp.setenv("AELF_NO_GIT_HOOK_INSTALL", "1")
        # #1706, the same lever as AELFRICE_DB: the rebuilder now reads the
        # turn log where the logger writes it, from the process cwd, which is
        # the contributor's checkout. Unpinned, six tests read the real
        # `<repo>/.git/aelfrice/transcripts/turns.jsonl` into their retrieval
        # queries. A test that exercises git-dir resolution deletes this with
        # a function-scoped `monkeypatch.delenv`.
        mp.setenv("AELFRICE_TRANSCRIPTS_DIR", str(home / "transcripts"))
        for mod_name, attr, relpath in _HOME_PINS:
            target = home / relpath
            if attr in _PRECREATED_SENTINELS:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.touch()
            mp.setattr(importlib.import_module(mod_name), attr, target)
        yield home
    finally:
        mp.undo()


@pytest.fixture(autouse=True)
def _no_background_labeler(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep every test from starting a real `claude -p` run (#1741).

    The Stop hook labels core candidates by running the host's `claude`
    CLI in a detached child when it finds one on PATH, which a
    contributor's machine has. Two layers, because tests reach the hook
    two ways: in process, often with an explicit `env={}` that the env-var
    check never sees, so `find_claude` is patched to report no CLI; and
    through installed entry points in subprocesses, which a monkeypatch
    can't reach but the environment variable does. A test of the background
    path sets both back explicitly.
    """
    monkeypatch.setenv("AELFRICE_CORE_GATE_BACKGROUND", "0")
    import aelfrice.core_gate_background as background  # noqa: PLC0415

    monkeypatch.setattr(background, "find_claude", lambda: None)


@pytest.fixture(autouse=True)
def _restore_sandbox_store_pin(_sandbox_real_home: Path) -> Iterator[None]:
    """Hold the session `AELFRICE_DB` pin around every test (#1678).

    Several tests set `os.environ["AELFRICE_DB"]` directly, and some then
    `pop` it in a `finally`. A `pop` deletes the session pin outright, so
    every later test in the run resolves the git-dir store again, and a
    bare assignment repoints every later test at one test's tmp file.
    Either way the pin holds only until the first such test. Setting it
    before and after each test keeps one test's environment from reaching
    the next. The session-scoped pin in `_sandbox_real_home` still covers
    session-scoped fixtures, which run before this one.
    """
    pin = str(_sandbox_real_home / "memory.db")
    transcripts = str(_sandbox_real_home / "transcripts")  # #1706
    user_pin = str(_sandbox_real_home / "user" / "memory.db")  # #1681
    os.environ["AELFRICE_DB"] = pin
    os.environ["AELFRICE_TRANSCRIPTS_DIR"] = transcripts
    os.environ["AELFRICE_USER_DB"] = user_pin  # #1681
    # #1734: the git-common-dir cache is keyed on cwd, and tests reuse
    # cwds across repositories they create and delete.
    from aelfrice.db_paths import clear_git_common_dir_cache  # noqa: PLC0415

    clear_git_common_dir_cache()
    yield
    os.environ["AELFRICE_DB"] = pin
    os.environ["AELFRICE_TRANSCRIPTS_DIR"] = transcripts
    os.environ["AELFRICE_USER_DB"] = user_pin
