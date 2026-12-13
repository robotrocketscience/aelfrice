"""`scripts/check_quality.sh` runs every code-quality gate and fails on a finding.

The script is the one entry point for the lint, security, complexity, and
dependency gates. Each gate is a pinned tool command whose findings must
reach the check's summary line and its exit status. These tests run the
script with fake `uvx` and `uv` executables first on PATH. Each fake
records the argv it receives and prints a canned finding for the command
it recognizes, so a test fails when a gate's command leaves the script,
loses its pin, or stops reaching the summary. No test downloads a tool.

The noqa-reason rule and the ignore-file rule are the script's own code,
so their tests run it on fixture files.
"""
from __future__ import annotations

import json
import os
import subprocess
import tomllib
from pathlib import Path

import pytest

pytestmark = pytest.mark.timeout(120)

_REPO = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO / "scripts" / "check_quality.sh"
_PYPROJECT = _REPO / "pyproject.toml"

_RUFF = "uvx ruff@0.17.6 check --config pyproject.toml --output-format concise --quiet"
_LINT_SELECT = "E4,E7,E9,F,B,UP,SIM,C4,PERF,RUF"
_SIZE_SELECT = "C901,PLR0911,PLR0913,PLR0915"

# The fake keys a ruff call by its --select value, so each canned output
# reaches only the gate that selects those rules.
_FAKE_UVX = r"""#!/usr/bin/env bash
printf 'uvx %s\n' "$*" >>"$FAKE_LOG"
key=${1%@*}
if [ "$key" = ruff ]; then
    prev=""
    for word in "$@"; do
        [ "$prev" != --select ] || key="ruff.$word"
        prev=$word
    done
fi
if [ -f "$FAKE_DIR/$key.rc" ]; then
    cat "$FAKE_DIR/$key.out" 2>/dev/null
    exit "$(cat "$FAKE_DIR/$key.rc")"
fi
if [ -s "$FAKE_DIR/$key.out" ]; then
    cat "$FAKE_DIR/$key.out"
    exit 1
fi
exit 0
"""

_FAKE_UV = r"""#!/usr/bin/env bash
printf 'uv %s\n' "$*" >>"$FAKE_LOG"
[ ! -f "$FAKE_DIR/uv.rc" ] || exit "$(cat "$FAKE_DIR/uv.rc")"
prev=""
for word in "$@"; do
    [ "$prev" != --output-file ] || printf 'packaging==24.0\n' >"$word"
    prev=$word
done
exit 0
"""

_AUDIT_TABLE = (
    "Name     Version ID            Fix Versions\n"
    "-------- ------- ------------- ------------\n"
    "requests 2.19.0  PYSEC-2018-28 2.20.0\n"
    "requests 2.19.0  PYSEC-2018-28 2.20.0\n"
)
"""pip-audit 2.10.1 can print one advisory row twice; it is one finding."""


class Fake:
    """A fake tool directory, its argv log, and the env that puts it first on PATH."""

    def __init__(self, tmp_path: Path) -> None:
        self.dir = tmp_path / "fake"
        bin_dir = tmp_path / "bin"
        self.dir.mkdir()
        bin_dir.mkdir()
        for name, body in (("uvx", _FAKE_UVX), ("uv", _FAKE_UV)):
            tool = bin_dir / name
            tool.write_text(body, encoding="utf-8")
            tool.chmod(0o755)
        self.log = tmp_path / "argv.log"
        home = tmp_path / "home"
        home.mkdir()
        self.env = {
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "FAKE_DIR": str(self.dir),
            "FAKE_LOG": str(self.log),
            "HOME": str(home),
            "AELFRICE_DB": str(home / "memory.db"),
            "AELFRICE_USER_DB": str(home / "user.db"),
            "AELFRICE_TRANSCRIPTS_DIR": str(home / "transcripts"),
        }

    def output(self, key: str, text: str, rc: int | None = None) -> None:
        (self.dir / f"{key}.out").write_text(text, encoding="utf-8")
        if rc is not None:
            (self.dir / f"{key}.rc").write_text(str(rc), encoding="utf-8")

    def calls(self) -> list[str]:
        if not self.log.exists():
            return []
        return self.log.read_text(encoding="utf-8").splitlines()

    def run(self, *args: str | Path, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(_SCRIPT), *(str(a) for a in args)],
            capture_output=True,
            check=False,
            cwd=cwd,
            encoding="utf-8",
            env=self.env,
            timeout=60,
        )


@pytest.fixture
def fake(tmp_path: Path) -> Fake:
    return Fake(tmp_path)


@pytest.fixture
def module(tmp_path: Path) -> Path:
    """A clean file for --module, so the noqa scan reads no repo source."""
    path = tmp_path / "clean.py"
    path.write_text("VALUE = 1\n", encoding="utf-8")
    return path


def _summaries(stdout: str) -> list[str]:
    return [line for line in stdout.splitlines() if not line.startswith("  ")]


@pytest.mark.parametrize(
    "args",
    [[], ["nope"], ["lint", "deps"], ["--bogus", "lint"], ["--out"], ["--module", "missing.py", "lint"]],
    ids=["no-check", "unknown-check", "two-checks", "unknown-option", "option-without-value", "missing-module"],
)
def test_usage_errors_exit_2_and_run_nothing(fake: Fake, args: list[str]) -> None:
    r = fake.run(*args)
    assert r.returncode == 2, r
    assert fake.calls() == []


def test_dry_run_prints_every_pinned_command_and_runs_none(fake: Fake) -> None:
    r = fake.run("--dry-run", "all")
    assert r.returncode == 0, r
    lines = r.stdout.splitlines()
    assert lines[:2] == [
        f"{_RUFF} --select {_LINT_SELECT} --ignore RUF001,RUF002,RUF003,RUF100 src",
        f"{_RUFF} --select S --ignore S101 src",
    ]
    assert lines[2].startswith("grep -rniHE -e '#[[:space:]]*(ruff:[[:space:]]*)?noqa")
    assert lines[2].endswith(" '--include=*.py' src")
    assert lines[3:5] == [
        f"{_RUFF} --select {_SIZE_SELECT} src",
        f"{_RUFF} --preview --select PLR1702 src",
    ]
    assert lines[5] == "uvx complexipy@8.3.0 src --max-complexity-allowed 50 --failed --plain --color no"
    assert lines[6].startswith("grep -rniHE -e '#[[:space:]]*(ruff:[[:space:]]*)?noqa")
    assert lines[6].endswith(" '--include=*.py' src")
    assert lines[7].startswith("uv export --frozen --no-hashes --all-extras --no-emit-project --quiet --output-file ")
    assert lines[8].startswith("uvx pip-audit@2.10.1 --no-deps --disable-pip -r ")
    assert len(lines) == 9
    assert fake.calls() == []


def test_clean_run_passes_every_check_through_the_pinned_tools(fake: Fake, module: Path) -> None:
    r = fake.run("--module", module, "all")
    assert r.returncode == 0, r
    assert r.stdout.splitlines() == ["lint: pass", "security: pass", "complexity: pass", "deps: pass"]
    calls = [c.split(" -r ")[0].split(" --output-file ")[0] for c in fake.calls()]
    assert calls == [
        f"{_RUFF} --select {_LINT_SELECT} --ignore RUF001,RUF002,RUF003,RUF100 {module}",
        f"{_RUFF} --select S --ignore S101 {module}",
        f"{_RUFF} --select {_SIZE_SELECT} {module}",
        f"{_RUFF} --preview --select PLR1702 {module}",
        f"uvx complexipy@8.3.0 {module} --max-complexity-allowed 50 --failed --plain --color no",
        "uv export --frozen --no-hashes --all-extras --no-emit-project --quiet",
        "uvx pip-audit@2.10.1 --no-deps --disable-pip",
    ]


# One case per gate command: the fake prints one finding for that command
# only, and the finding must reach that check's summary and exit status.
_GATES = [
    pytest.param(
        "lint", f"ruff.{_LINT_SELECT}",
        "src/aelfrice/m.py:3:8: F401 [*] `os` imported but unused\n",
        "  src/aelfrice/m.py:3:8: F401 [*] `os` imported but unused",
        id="lint-ruff",
    ),
    pytest.param(
        "security", "ruff.S",
        "src/aelfrice/m.py:9:5: S603 `subprocess` call: check for execution of untrusted input\n",
        "  src/aelfrice/m.py:9:5: S603 `subprocess` call: check for execution of untrusted input",
        id="security-ruff",
    ),
    pytest.param(
        "complexity", f"ruff.{_SIZE_SELECT}",
        "src/aelfrice/m.py:4:5: C901 `f` is too complex (21 > 20)\n",
        "  src/aelfrice/m.py:4:5: C901 `f` is too complex (21 > 20)",
        id="complexity-ruff-size",
    ),
    pytest.param(
        "complexity", "ruff.PLR1702",
        "src/aelfrice/m.py:4:5: too-many-nested-blocks: Too many nested blocks (6 > 5)\n",
        "  src/aelfrice/m.py:4:5: PLR1702 Too many nested blocks (6 > 5)",
        id="complexity-ruff-nesting",
    ),
    pytest.param(
        "complexity", "complexipy",
        "src/aelfrice/m.py Store::f 51\n",
        "  src/aelfrice/m.py:Store::f: complexipy cognitive complexity 51 > 50",
        id="complexity-complexipy",
    ),
    pytest.param(
        "deps", "pip-audit", _AUDIT_TABLE,
        "  requests==2.19.0: PYSEC-2018-28 fix 2.20.0",
        id="deps-pip-audit",
    ),
]


@pytest.mark.parametrize(("check", "key", "output", "shown"), _GATES)
def test_each_gate_command_fails_its_check(
    fake: Fake, module: Path, check: str, key: str, output: str, shown: str
) -> None:
    fake.output(key, output)
    r = fake.run("--module", module, check)
    assert r.returncode == 1, r
    assert r.stdout.splitlines() == [f"{check}: fail, 1 findings", shown]


@pytest.mark.parametrize(("check", "key", "output", "shown"), _GATES)
def test_all_reports_each_gate_under_its_own_check(
    fake: Fake, module: Path, check: str, key: str, output: str, shown: str
) -> None:
    fake.output(key, output)
    r = fake.run("--module", module, "all")
    assert r.returncode == 1, r
    expected = {c: f"{c}: pass" for c in ("lint", "security", "complexity", "deps")}
    expected[check] = f"{check}: fail, 1 findings"
    assert _summaries(r.stdout) == list(expected.values())


# Every gated code gets one bare noqa and one with a reason; only the bare
# one counts. A code outside the check's set never counts.
_NOQA_CODES = [
    ("security", "S603"),
    ("security", "S110"),
    ("complexity", "C901"),
    ("complexity", "PLR0911"),
    ("complexity", "PLR0913"),
    ("complexity", "PLR0915"),
    ("complexity", "PLR1702"),
    ("complexity", "complexipy"),
]


@pytest.mark.parametrize(("check", "code"), _NOQA_CODES)
def test_bare_noqa_counts_and_a_reasoned_noqa_does_not(
    fake: Fake, tmp_path: Path, check: str, code: str
) -> None:
    path = tmp_path / "noqa_fixture.py"
    path.write_text(
        f"a = 1  # noqa: {code}\n"
        f"b = 1  # noqa: {code} the reason it stays\n"
        "c = 1  # noqa: E501\n",
        encoding="utf-8",
    )
    r = fake.run("--module", path, check)
    assert r.returncode == 1, r
    assert r.stdout.splitlines() == [
        f"{check}: fail, 1 findings",
        f"  {path}:1: bare-noqa noqa comment gives no reason",
    ]


@pytest.mark.parametrize(
    ("comment", "counts"),
    [
        ("# noqa: PLC0415, S603", True),
        ("# noqa: S603 S607", True),
        ("#noqa:S603", True),
        ("# noqa: S603,", True),
        ("# noqa: S603  # the argv is fixed", False),
        ("# noqa: PLC0415 lazy import, S603", False),
        ("# noqa: E501", False),
        ("# NOQA: S603", True),
        ("# noqa : S603", True),
        ("# ruff: noqa: S603", True),
        ("# noqa", True),
        ("# noqa because", True),
        ("# ruff: noqa", True),
    ],
)
def test_bare_noqa_shapes(fake: Fake, tmp_path: Path, comment: str, counts: bool) -> None:
    path = tmp_path / "shape.py"
    path.write_text(f"x = 1  {comment}\n", encoding="utf-8")
    r = fake.run("--module", path, "security")
    assert r.returncode == (1 if counts else 0), r
    assert _summaries(r.stdout) == ["security: fail, 1 findings" if counts else "security: pass"]


def test_blanket_noqa_counts_for_complexity_too(fake: Fake, tmp_path: Path) -> None:
    path = tmp_path / "blanket.py"
    path.write_text("x = 1  # noqa\n", encoding="utf-8")
    r = fake.run("--module", path, "complexity")
    assert r.returncode == 1, r
    assert _summaries(r.stdout) == ["complexity: fail, 1 findings"]


def test_noqa_scan_reads_a_module_without_a_py_suffix(fake: Fake, tmp_path: Path) -> None:
    path = tmp_path / "hook_entry"
    path.write_text("x = 1  # noqa: S603\n", encoding="utf-8")
    r = fake.run("--module", path, "security")
    assert r.returncode == 1, r
    assert _summaries(r.stdout) == ["security: fail, 1 findings"]


def test_more_than_twenty_findings_shows_twenty(fake: Fake, module: Path) -> None:
    fake.output("ruff.S", "".join(f"src/aelfrice/m.py:{n}:1: S110 try-except-pass\n" for n in range(1, 26)))
    r = fake.run("--module", module, "security")
    assert r.returncode == 1, r
    lines = r.stdout.splitlines()
    assert lines[0] == "security: fail, 25 findings"
    assert len(lines) == 22
    assert lines[-1] == "  ... and 5 more"


@pytest.mark.parametrize(
    ("key", "output", "rc", "check", "message"),
    [
        (f"ruff.{_LINT_SELECT}", "", 2, "lint", "lint: error, lint.ruff exited 2"),
        ("complexipy", "", 1, "complexity", "complexity: error, complexity.complexipy exited 1"),
        ("pip-audit", "", 1, "deps", "deps: error, deps.pip-audit exited 1"),
    ],
    ids=["ruff-crash", "complexipy-failed-with-no-finding", "pip-audit-failed-with-no-finding"],
)
def test_a_tool_that_did_not_run_fails_closed(
    fake: Fake, module: Path, key: str, output: str, rc: int, check: str, message: str
) -> None:
    fake.output(key, output, rc)
    r = fake.run("--module", module, check)
    assert r.returncode == 2, r
    assert message in r.stderr
    assert f"{check}: pass" not in r.stdout


def test_a_failed_lock_export_fails_deps_closed(fake: Fake) -> None:
    (fake.dir / "uv.rc").write_text("2", encoding="utf-8")
    r = fake.run("deps")
    assert r.returncode == 2, r
    assert "deps: error, deps.export exited 2" in r.stderr
    assert not any(c.startswith("uvx pip-audit") for c in fake.calls())


def test_all_exits_2_when_one_tool_did_not_run(fake: Fake, module: Path) -> None:
    fake.output(f"ruff.{_LINT_SELECT}", "", 2)
    fake.output("ruff.S", "src/aelfrice/m.py:9:5: S603 call\n")
    r = fake.run("--module", module, "all")
    assert r.returncode == 2, r
    assert _summaries(r.stdout) == ["security: fail, 1 findings", "complexity: pass", "deps: pass"]


def _ignore_file(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "pip-audit-ignore.txt"
    path.write_text(body, encoding="utf-8")
    return path


def test_ignore_entry_under_an_issue_line_reaches_pip_audit(fake: Fake, tmp_path: Path) -> None:
    ignore = _ignore_file(
        tmp_path,
        "# header comment\n\n# #123: no fixed version yet\nGHSA-aaaa-bbbb-cccc\n"
        "# #124: also unfixed\n  PYSEC-2026-1  \n",
    )
    r = fake.run("--ignore-file", ignore, "deps")
    assert r.returncode == 0, r
    audit = [c for c in fake.calls() if c.startswith("uvx pip-audit")]
    assert len(audit) == 1
    assert audit[0].endswith("--ignore-vuln GHSA-aaaa-bbbb-cccc --ignore-vuln PYSEC-2026-1")


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("GHSA-aaaa-bbbb-cccc\n", "line 1 has no '# #N: reason' line above it"),
        ("# #123: unfixed\n\nGHSA-aaaa-bbbb-cccc\n", "line 3 has no '# #N: reason' line above it"),
        ("# a comment with no issue\nGHSA-aaaa-bbbb-cccc\n", "line 2 has no '# #N: reason' line above it"),
        ("# #123:\nGHSA-aaaa-bbbb-cccc\n", "line 2 has no '# #N: reason' line above it"),
        ("# #123: unfixed\nGHSA-aaaa-bbbb-cccc reason\n", "line 2 is not one advisory id"),
    ],
    ids=["no-issue-line", "blank-line-between", "comment-without-issue", "issue-without-reason", "two-words"],
)
def test_ignore_file_refuses_an_entry_without_its_issue_line(
    fake: Fake, tmp_path: Path, body: str, message: str
) -> None:
    r = fake.run("--ignore-file", _ignore_file(tmp_path, body), "deps")
    assert r.returncode == 2, r
    assert f"deps: error, ignore file {message}" in r.stderr
    assert not any(c.startswith("uvx pip-audit") for c in fake.calls())


def test_ignore_file_is_checked_on_dry_run(fake: Fake, tmp_path: Path) -> None:
    r = fake.run("--dry-run", "--ignore-file", _ignore_file(tmp_path, "GHSA-aaaa-bbbb-cccc\n"), "deps")
    assert r.returncode == 2, r


def test_missing_ignore_file_fails_deps(fake: Fake, tmp_path: Path) -> None:
    r = fake.run("--ignore-file", tmp_path / "absent.txt", "deps")
    assert r.returncode == 2, r
    assert "ignore file" in r.stderr


@pytest.mark.parametrize("cwd", ["repo", "elsewhere"])
def test_shipped_ignore_file_parses_with_no_entries(fake: Fake, tmp_path: Path, cwd: str) -> None:
    r = fake.run("--dry-run", "deps", cwd=_REPO if cwd == "repo" else tmp_path)
    assert r.returncode == 0, r
    assert "--ignore-vuln" not in r.stdout


def test_counts_prints_json_by_check_rule_and_module(fake: Fake, tmp_path: Path) -> None:
    path = tmp_path / "noqa_fixture.py"
    path.write_text("a = 1  # noqa: S603\n", encoding="utf-8")
    fake.output(
        f"ruff.{_LINT_SELECT}",
        "src/aelfrice/b.py:1:1: F401 unused\nsrc/aelfrice/a.py:2:1: F401 unused\nsrc/aelfrice/a.py:3:1: UP037 quotes\n",
    )
    fake.output("ruff.PLR1702", "src/aelfrice/a.py:4:5: too-many-nested-blocks: Too many nested blocks (6 > 5)\n")
    fake.output("complexipy", "src/aelfrice/a.py f 51\n")
    r = fake.run("--module", path, "counts")
    assert r.returncode == 0, r
    assert json.loads(r.stdout) == {
        "lint": {
            "total": 3,
            "rules": {"F401": 2, "UP037": 1},
            "modules": {"src/aelfrice/a.py": {"F401": 1, "UP037": 1}, "src/aelfrice/b.py": {"F401": 1}},
        },
        "security": {"total": 1, "rules": {"bare-noqa": 1}, "modules": {str(path): {"bare-noqa": 1}}},
        "complexity": {
            "total": 2,
            "rules": {"PLR1702": 1, "complexipy": 1},
            "modules": {"src/aelfrice/a.py": {"PLR1702": 1, "complexipy": 1}},
        },
    }
    assert not any(c.startswith(("uv export", "uvx pip-audit")) for c in fake.calls())


def test_counts_with_no_findings_is_valid_json(fake: Fake, module: Path) -> None:
    r = fake.run("--module", module, "counts")
    assert r.returncode == 0, r
    assert json.loads(r.stdout) == {
        c: {"total": 0, "rules": {}, "modules": {}} for c in ("lint", "security", "complexity")
    }


def test_out_dir_keeps_tool_output_and_findings(fake: Fake, module: Path, tmp_path: Path) -> None:
    fake.output("ruff.S", "src/aelfrice/m.py:9:5: S603 call\n")
    out = tmp_path / "out"
    r = fake.run("--out", out, "--module", module, "security")
    assert r.returncode == 1, r
    assert (out / "security.ruff.out").read_text(encoding="utf-8") == "src/aelfrice/m.py:9:5: S603 call\n"
    assert (out / "security.findings.tsv").read_text(encoding="utf-8") == "S603\tsrc/aelfrice/m.py\t9:5\tcall\n"


def test_pyproject_holds_the_shared_ruff_settings() -> None:
    ruff = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))["tool"]["ruff"]
    assert ruff["target-version"] == "py312"
    assert ruff["src"] == ["src"]
    assert set(ruff["lint"]) == {"mccabe", "pylint"}
    assert ruff["lint"]["mccabe"] == {"max-complexity": 20}
    assert ruff["lint"]["pylint"] == {
        "max-returns": 8,
        "max-args": 7,
        "max-statements": 66,
        "max-nested-blocks": 5,
    }
