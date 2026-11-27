"""Every expected failure names its issue, and the spec page, markers, and allowlist agree.

`tests/spec_marks.py` gives two markers. `@spec("IB-NN")` ties a test to a
row of `docs/design/intended_behavior.md`; `@unmet(issue=N, reason=...)`
makes it a strict expected failure whose reason starts `#N: `. The outcome
ratchet in `ci.yml` treats a new expected failure as a violation unless
`.github/test-outcome-allowlist.txt` names it.

The rules, each checked by an AST scan of `tests/` and a read of the page
and the allowlist:

- Every `xfail(...)` in the suite has a reason that starts `#<digits>: `
  and never passes `strict=False`, and no `xfail` is used bare, without a
  reason. `tests/spec_marks.py`, which builds the reason from `unmet`'s
  arguments, is the one exemption, and its output is checked instead.
- Every `unmet(...)` passes an integer issue and a reason.
- Every `@spec` id is a row on the page, and every row whose Test column
  names a `tests/...::...` node has exactly that one test. A row whose Test
  column names anything else, such as a release script, has no pytest test.
- A row reads `known failure, #N` exactly when its test carries
  `unmet(issue=N)`, and `met` exactly when it carries none.
- Every unmet spec test has an allowlist entry, with a comment line naming
  `#N` directly above it. No allowlist entry names a spec test that has no
  `unmet`, and no entry in a spec test module names a test that is gone.
- No row id appears twice on the page.

The rules are pure functions of the sources, so each one is also run on a
small input that breaks it, which shows it can fail.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from scripts.test_outcome_record import allowlist_regex
from tests.spec_marks import unmet

pytestmark = pytest.mark.source_scan

_REPO = Path(__file__).resolve().parents[1]
_TESTS = _REPO / "tests"
_PAGE = _REPO / "docs" / "design" / "intended_behavior.md"
_ALLOWLIST = _REPO / ".github" / "test-outcome-allowlist.txt"
_EXEMPT = "tests/spec_marks.py"

_ISSUE_PREFIX = re.compile(r"#\d+: ")
_ROW_ID = re.compile(r"IB-\d\d[a-z]?")
_ROW = re.compile(rf"^\| ({_ROW_ID.pattern}) \|")
_NODE = re.compile(r"tests/\S+\.py::\S+")
# A file the scan can flag names one of these words; any other file is skipped unparsed.
_MARKER_WORD = re.compile(r"\b(?:xfail|spec|unmet)\b")


@dataclass
class SpecTest:
    row: str
    node: str  # pytest node id, `tests/x.py::Class::name`
    issue: int | None

    @property
    def outcome_id(self) -> str:
        """The outcome ratchet's id, `tests.x.Class::name`."""
        path, _, rest = self.node.partition("::")
        *cls, name = rest.split("::")
        return f"{'.'.join([path.removesuffix('.py').replace('/', '.'), *cls])}::{name}"


@dataclass
class Scan:
    problems: list[str] = field(default_factory=list)
    specs: list[SpecTest] = field(default_factory=list)


def _const_str(node: ast.expr | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr) and node.values:
        return _const_str(node.values[0])
    return None


def _kw(call: ast.Call, name: str) -> ast.expr | None:
    return next((k.value for k in call.keywords if k.arg == name), None)


def _xfail_reason(call: ast.Call) -> ast.expr | None:
    reason = _kw(call, "reason")
    # `pytest.xfail(reason)` takes the reason first; `mark.xfail(condition,
    # reason=...)` takes a condition first.
    func = call.func
    if reason is None and call.args and isinstance(func, ast.Attribute) and (
        isinstance(func.value, ast.Name) and func.value.id == "pytest"
    ):
        reason = call.args[0]
    return reason


def _callee_name(func: ast.expr) -> str | None:
    """`name` for a call to `name(...)` or `x.name(...)`."""
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _decorator_call(deco: ast.expr, name: str) -> ast.Call | None:
    if isinstance(deco, ast.Call) and _callee_name(deco.func) == name:
        return deco
    return None


def _check_xfails(rel: str, tree: ast.AST, scan: Scan) -> None:
    called = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _callee_name(node.func) == "xfail":
            called.add(id(node.func))
            where = f"{rel}:{node.lineno}"
            reason = _const_str(_xfail_reason(node))
            if reason is None or not _ISSUE_PREFIX.match(reason):
                scan.problems.append(f"{where}: xfail reason does not start '#<issue>: '")
            strict = _kw(node, "strict")
            if strict is not None and not (isinstance(strict, ast.Constant) and strict.value is True):
                scan.problems.append(f"{where}: xfail passes strict other than True")
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "xfail" and id(node) not in called:
            scan.problems.append(f"{rel}:{node.lineno}: xfail used bare, with no reason")


def _check_specs(rel: str, tree: ast.Module, scan: Scan) -> None:
    def visit(body: list[ast.stmt], cls: str | None) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                visit(node.body, f"{cls}::{node.name}" if cls else node.name)
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            where = f"{rel}:{node.lineno}"
            issue = None
            for deco in node.decorator_list:
                call = _decorator_call(deco, "unmet")
                if call is None:
                    continue
                number = _kw(call, "issue") or (call.args[0] if call.args else None)
                text = _kw(call, "reason") or (call.args[1] if len(call.args) > 1 else None)
                if not (isinstance(number, ast.Constant) and type(number.value) is int):
                    scan.problems.append(f"{where}: unmet issue is not an integer literal")
                else:
                    issue = number.value
                if not _const_str(text):
                    scan.problems.append(f"{where}: unmet has no reason")
            rows = [c for d in node.decorator_list if (c := _decorator_call(d, "spec"))]
            for call in rows:
                row = _const_str(call.args[0]) if call.args else None
                if row is None or not _ROW_ID.fullmatch(row):
                    scan.problems.append(f"{where}: spec id is not an IB-NN literal")
                    continue
                scan.specs.append(SpecTest(
                    row=row,
                    node=f"{rel}::{cls + '::' if cls else ''}{node.name}",
                    issue=issue,
                ))
            if issue is not None and not rows:
                scan.problems.append(f"{where}: unmet on a test with no spec row")

    visit(tree.body, None)


def scan_sources(sources: dict[str, str]) -> Scan:
    """Scan test sources keyed by repo-relative path."""
    scan = Scan()
    for rel, text in sorted(sources.items()):
        tree = ast.parse(text, filename=rel)
        if rel != _EXEMPT:
            _check_xfails(rel, tree, scan)
        _check_specs(rel, tree, scan)
    return scan


def page_rows(page: str) -> list[tuple[str, str, str]]:
    """Each row's (ID, Test, Status) cells, in page order."""
    rows = []
    for line in page.splitlines():
        match = _ROW.match(line)
        if match is None:
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        rows.append((match.group(1), cells[-2].strip("`").split("`")[0], cells[-1]))
    return rows


def check_page(specs: list[SpecTest], page: str) -> list[str]:
    rows: dict[str, tuple[str, str]] = {}
    problems = []
    for row, test_cell, status in page_rows(page):
        if row in rows:
            problems.append(f"{row}: the row appears twice on the page")
        rows[row] = (test_cell, status)
    by_row: dict[str, list[SpecTest]] = {}
    for test in specs:
        by_row.setdefault(test.row, []).append(test)
        if test.row not in rows:
            problems.append(f"{test.node}: spec {test.row} is not a row on the page")
    for row, (test_cell, status) in rows.items():
        tests = by_row.get(row, [])
        if not _NODE.fullmatch(test_cell):
            if tests:
                problems.append(f"{row}: a row checked outside pytest has a pytest test")
            continue
        if len(tests) != 1:
            problems.append(f"{row}: has {len(tests)} tests, not 1")
            continue
        (test,) = tests
        if test_cell != test.node:
            problems.append(f"{row}: Test column names {test_cell}, not {test.node}")
        expected = "met" if test.issue is None else f"known failure, #{test.issue}"
        if status != expected:
            problems.append(f"{row}: status '{status}' but the marker says '{expected}'")
    return problems


def check_allowlist(specs: list[SpecTest], allowlist: str) -> list[str]:
    lines = allowlist.splitlines()
    entries = {
        line.strip(): (lines[i - 1].strip() if i else "")
        for i, line in enumerate(lines)
        if line.strip() and not line.lstrip().startswith("#")
    }
    problems = []
    patterns = {entry: allowlist_regex(entry) for entry in entries}
    modules = {test.outcome_id.split("::")[0] for test in specs}
    for entry, pattern in patterns.items():
        if entry.split("::")[0] in modules and not any(
            pattern.fullmatch(test.outcome_id) for test in specs
        ):
            problems.append(f"allowlist entry {entry} names no spec test")
    for test in specs:
        if test.issue is None:
            hits = [e for e, pattern in patterns.items() if pattern.fullmatch(test.outcome_id)]
            problems.extend(f"allowlist entry {e} names met spec test {test.node}" for e in hits)
            continue
        above = entries.get(test.outcome_id)
        if above is None:
            problems.append(f"{test.node}: unmet test has no allowlist entry {test.outcome_id}")
        elif not (above.startswith("#") and re.search(rf"#{test.issue}\b", above)):
            problems.append(f"{test.outcome_id}: the line above its entry doesn't name #{test.issue}")
    return problems


def _repo_sources() -> dict[str, str]:
    return {
        str(path.relative_to(_REPO)): text
        for path in sorted(_TESTS.rglob("*.py"))
        if _MARKER_WORD.search(text := path.read_text(encoding="utf-8"))
    }


@pytest.fixture(scope="module")
def repo_scan() -> Scan:
    scan = scan_sources(_repo_sources())
    if not scan.specs:
        pytest.fail("the scan found no spec test, so every rule below would pass for free")
    return scan


@pytest.mark.timeout(60)
def test_every_xfail_and_unmet_marker_names_an_issue(repo_scan: Scan) -> None:
    assert repo_scan.problems == []


@pytest.mark.timeout(60)
def test_the_page_and_the_spec_markers_agree(repo_scan: Scan) -> None:
    assert check_page(repo_scan.specs, _PAGE.read_text(encoding="utf-8")) == []


@pytest.mark.timeout(60)
def test_every_unmet_spec_test_and_only_those_are_allowlisted(repo_scan: Scan) -> None:
    assert check_allowlist(repo_scan.specs, _ALLOWLIST.read_text(encoding="utf-8")) == []


def test_unmet_builds_a_strict_assertion_only_xfail_named_by_its_issue() -> None:
    mark = unmet(issue=7, reason="not yet").mark
    assert (mark.name, mark.kwargs) == (
        "xfail", {"strict": True, "raises": AssertionError, "reason": "#7: not yet"},
    )


# Each rule on an input that breaks it, so a rule that can't fail shows here.
_SPEC_SRC = (
    "from tests.spec_marks import spec, unmet\n"
    "@spec('IB-01')\ndef test_a(): pass\n"
    "@spec('IB-02')\n@unmet(issue=5, reason='x')\ndef test_b(): pass\n"
)
_PAGE_SRC = (
    "| ID | Behavior | Check | Test | Status |\n|---|---|---|---|---|\n"
    "| IB-01 | b | c | `tests/t.py::test_a` | met |\n"
    "| IB-02 | b | c | `tests/t.py::test_b` | known failure, #5 |\n"
    "| IB-18 | b | c | `scripts/perf_release_check.py` (release) | checked at release, #9 |\n"
)
_ALLOW_SRC = "# #5: known failure, IB-02\ntests.t::test_b\n"


def test_the_rules_pass_on_a_consistent_input() -> None:
    scan = scan_sources({"tests/t.py": _SPEC_SRC})
    assert (scan.problems, check_page(scan.specs, _PAGE_SRC),
            check_allowlist(scan.specs, _ALLOW_SRC)) == ([], [], [])


@pytest.mark.parametrize(("source", "needle"), [
    ("import pytest\n@pytest.mark.xfail(reason='known')\ndef test_x(): pass\n", "reason"),
    ("import pytest\n@pytest.mark.xfail(strict=False, reason='#1: x')\ndef test_x(): pass\n", "strict"),
    ("import pytest\n@pytest.mark.xfail\ndef test_x(): pass\n", "bare"),
    ("import pytest\ndef test_x():\n    pytest.xfail('later')\n", "reason"),
    ("import pytest\nP = pytest.param(1, marks=pytest.mark.xfail(reason=f'{1}: x'))\n", "reason"),
    ("from tests.spec_marks import spec, unmet\n@spec('IB-01')\n@unmet(issue='5', reason='x')\n"
     "def test_x(): pass\n", "integer"),
    ("from tests.spec_marks import unmet\n@unmet(issue=5, reason='x')\ndef test_x(): pass\n", "no spec"),
    ("from tests.spec_marks import spec\n@spec('row one')\ndef test_x(): pass\n", "IB-NN"),
], ids=["no-issue", "strict-false", "bare", "imperative", "fstring", "issue-type", "unmet-alone",
        "bad-id"])
def test_a_marker_that_breaks_a_rule_is_reported(source: str, needle: str) -> None:
    problems = scan_sources({"tests/t.py": source}).problems
    assert any(needle in p for p in problems), problems


@pytest.mark.parametrize(("page", "needle"), [
    (_PAGE_SRC.replace("IB-01 |", "IB-99 |"), "not a row"),
    (_PAGE_SRC.replace("`tests/t.py::test_a`", "`tests/t.py::test_gone`"), "Test column"),
    (_PAGE_SRC.replace("known failure, #5", "known failure, #6"), "marker says"),
    (_PAGE_SRC.replace("known failure, #5", "met"), "marker says"),
    (_PAGE_SRC + "| IB-03 | b | c | `tests/t.py::test_c` | met |\n", "has 0 tests"),
    (_PAGE_SRC.replace("`tests/t.py::test_a`", "`scripts/a.py`"), "checked outside pytest"),
    (_PAGE_SRC + "| IB-01 | b | c | `tests/t.py::test_a` | met |\n", "appears twice"),
], ids=["unknown-row", "wrong-test", "wrong-issue", "unmet-read-as-met", "row-without-test",
        "script-row-with-test", "duplicate-row"])
def test_a_page_that_disagrees_with_the_markers_is_reported(page: str, needle: str) -> None:
    scan = scan_sources({"tests/t.py": _SPEC_SRC})
    assert any(needle in p for p in check_page(scan.specs, page))


@pytest.mark.parametrize(("allowlist", "needle"), [
    ("", "no allowlist entry"),
    ("# known failure, IB-02\ntests.t::test_b\n", "doesn't name #5"),
    (_ALLOW_SRC + "# #1\ntests.t::test_a\n", "names met spec test"),
    (_ALLOW_SRC + "# #1\ntests.t::*\n", "names met spec test"),
    (_ALLOW_SRC + "# #5\ntests.t::test_renamed\n", "names no spec test"),
], ids=["missing", "comment-without-issue", "met-entry", "met-by-glob", "stale-entry"])
def test_an_allowlist_that_disagrees_with_the_markers_is_reported(
    allowlist: str, needle: str,
) -> None:
    scan = scan_sources({"tests/t.py": _SPEC_SRC})
    assert any(needle in p for p in check_allowlist(scan.specs, allowlist))


def test_a_spec_test_in_a_nested_class_keeps_every_class_in_its_ids() -> None:
    source = (
        "from tests.spec_marks import spec\n"
        "class TestOuter:\n    class TestInner:\n"
        "        @spec('IB-01')\n        def test_y(self): pass\n"
    )
    (test,) = scan_sources({"tests/t.py": source}).specs
    assert (test.node, test.outcome_id) == (
        "tests/t.py::TestOuter::TestInner::test_y", "tests.t.TestOuter.TestInner::test_y",
    )
