"""Required checks on `main` in `scripts/sync-repo-settings.sh`.

The script manages the required status checks in the ruleset that guards
`main`. Its dry-run reads the rules on `main`, which needs only read
access, prints each required check against the desired list, and prints
the API calls `--apply` would make. These tests run the script against
recorded API responses through a stand-in `gh` that logs every call, so
no test reaches the network. The `--apply` tests give the stand-in a
ruleset of their own: it answers the ruleset read from that file, applies
a PUT to it, and derives the rules on `main` from it the way GitHub does,
with only an active ruleset that targets `main` contributing rules. Both
recorded fixtures date from 2026-11-26; `repo_view.json` has one topic
removed.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.merge_train_fake_gh import CLI_TIMEOUT

pytestmark = [
    pytest.mark.timeout(CLI_TIMEOUT + 30),
    pytest.mark.skipif(shutil.which("jq") is None, reason="the script needs jq"),
]

_REPO = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO / "scripts" / "sync-repo-settings.sh"
_FIXTURES = _REPO / "tests" / "fixtures" / "sync_repo_settings"
_SLUG = "robotrocketscience/aelfrice"
_RULESET_ID = "15575532"
_RULESET = f"repos/{_SLUG}/rulesets/{_RULESET_ID}"
# The first two arguments of each call a dry-run makes: both are reads.
_READS = [["repo", "view"], ["api", f"repos/{_SLUG}/rules/branches/main"]]
# The rules read in full: one array per page, so it must ask for every page.
_RULES_READ = ["api", f"repos/{_SLUG}/rules/branches/main", "--paginate"]
_DESIRED = [
    "secrets-scan", "pattern-scan", "history-scan",
    "pytest (3.12)", "pytest (3.13)",
    "stage0 (3.12)", "stage0 (3.13)",
    "claims-ledger",
    "test-outcomes",
]

_FAKE_GH = r"""
import json
import os
import subprocess
import sys

args = sys.argv[1:]
folder = os.environ["FAKE_GH_DIR"]
log_path = os.environ["FAKE_GH_LOG"]
with open(log_path, encoding="utf-8") if os.path.exists(log_path) else open(os.devnull) as f:
    earlier = [json.loads(line) for line in f]
with open(log_path, "a", encoding="utf-8") as log:
    log.write(json.dumps(args) + "\n")
slug = "robotrocketscience/aelfrice"
rules_path = f"repos/{slug}/rules/branches/main"
ruleset_file = os.path.join(folder, "ruleset.json")


def answer(name):
    with open(os.path.join(folder, name), encoding="utf-8") as f:
        return f.read()


def ruleset():
    with open(ruleset_file, encoding="utf-8") as f:
        return json.load(f)


def rules_on_main():
    # GitHub returns only the rules of active rulesets that target the branch.
    state = ruleset()
    if state["enforcement"] != "active":
        return []
    if "refs/heads/main" not in state["conditions"]["ref_name"]["include"]:
        return []
    source = {"ruleset_source_type": "Repository", "ruleset_source": slug, "ruleset_id": state["id"]}
    return [{**rule, **source} for rule in state["rules"]]


key = tuple(args[:2])
if key == ("repo", "view"):
    if "--jq" in args:
        expr = args[args.index("--jq") + 1]
        out = subprocess.run(["jq", "-r", expr], input=answer("repo_view.json"),
                             capture_output=True, text=True, check=True, timeout=30)
        sys.stdout.write(out.stdout)
    else:
        sys.stdout.write(answer("repo_view.json"))
elif key == ("repo", "edit"):
    if os.environ.get("FAKE_GH_FAIL_EDIT"):
        sys.stderr.write("stand-in gh: repo edit failed\n")
        sys.exit(1)
elif key == ("api", rules_path):
    first_read = not any(call[:2] == list(key) for call in earlier)
    stale = first_read and os.environ.get("FAKE_GH_STALE_FIRST_READ")
    if os.path.exists(ruleset_file) and not stale:
        sys.stdout.write(json.dumps(rules_on_main()))
    else:
        sys.stdout.write(answer("rules_branches_main.json"))
elif key == ("api", f"repos/{slug}/rulesets/15575532") and os.path.exists(ruleset_file):
    sys.stdout.write(json.dumps(ruleset()))
elif args[:3] == ["api", "-X", "PUT"] and os.path.exists(ruleset_file):
    state = ruleset()
    state.update(json.load(sys.stdin))
    with open(ruleset_file, "w", encoding="utf-8") as f:
        json.dump(state, f)
    sys.stdout.write(json.dumps(state))
else:
    sys.stderr.write("stand-in gh: unexpected call\n")
    sys.exit(99)
"""


def _stage(tmp_path: Path, rules: list[dict[str, object]] | None = None) -> Path:
    """Copy the recorded responses into a temp dir, optionally replacing the rules."""
    answers = tmp_path / "answers"
    answers.mkdir()
    shutil.copy(_FIXTURES / "repo_view.json", answers / "repo_view.json")
    if rules is None:
        shutil.copy(_FIXTURES / "rules_branches_main.json", answers / "rules_branches_main.json")
    else:
        (answers / "rules_branches_main.json").write_text(json.dumps(rules), encoding="utf-8")
    return answers


def _run(
    tmp_path: Path,
    answers: Path,
    *args: str,
    ruleset_id: str | None = None,
    repo: str | None = None,
    extra_env: dict[str, str] | None = None,
) -> tuple[subprocess.CompletedProcess[str], list[list[str]]]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gh = bin_dir / "gh"
    gh.write_text(f"#!{sys.executable}{_FAKE_GH}", encoding="utf-8")
    gh.chmod(0o755)
    home = tmp_path / "home"
    home.mkdir()
    log = tmp_path / "gh.log"
    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        "HOME": str(home),
        "GH_TOKEN": "stand-in-token-with-no-access",
        "FAKE_GH_DIR": str(answers),
        "FAKE_GH_LOG": str(log),
    }
    if ruleset_id is not None:
        env["RULESET_ID"] = ruleset_id
    if repo is not None:
        env["REPO"] = repo
    env.update(extra_env or {})
    proc = subprocess.run(
        ["bash", str(_SCRIPT), *args],
        capture_output=True,
        check=False,
        encoding="utf-8",
        env=env,
        timeout=CLI_TIMEOUT,
    )
    lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    return proc, [json.loads(line) for line in lines]


def _assert_dry_run_reads(calls: list[list[str]]) -> None:
    assert [call[:2] for call in calls] == _READS
    assert calls[1] == _RULES_READ


def _checks_section(stdout: str) -> list[str]:
    """The lines from the required-checks header up to the dry-run notice, without color codes."""
    lines = re.sub(r"\x1b\[[0-9;]*m", "", stdout).splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("Required status checks on main"))
    end = next(i for i, line in enumerate(lines) if "Dry-run only." in line)
    return lines[start:end]


def _recorded_rules() -> list[dict[str, object]]:
    return json.loads((_FIXTURES / "rules_branches_main.json").read_text(encoding="utf-8"))


def _with_checks(entries: list[dict[str, object]]) -> list[dict[str, object]]:
    """The recorded rules with the managed ruleset's check list replaced."""
    rules = _recorded_rules()
    for rule in rules:
        if rule["type"] == "required_status_checks":
            params = rule["parameters"]
            assert isinstance(params, dict)
            params["required_status_checks"] = entries
    return rules


@pytest.mark.parametrize("flags", [(), ("--dry-run",)])
def test_dry_run_on_a_matching_ruleset_shows_no_change(tmp_path: Path, flags: tuple[str, ...]) -> None:
    proc, calls = _run(tmp_path, _stage(tmp_path, _with_checks([{"context": c} for c in _DESIRED])), *flags)
    assert proc.returncode == 0, proc
    _assert_dry_run_reads(calls)
    assert _checks_section(proc.stdout) == [
        f"Required status checks on main (ruleset {_RULESET_ID}):",
        *(f"    {name}" for name in _DESIRED),
        "API calls --apply makes for the required checks, before any other write:",
        f"  gh api {_RULESET}",
        "  (no PUT while the ruleset's list matches)",
        f"  gh api repos/{_SLUG}/rules/branches/main --paginate",
    ]


def test_dry_run_on_the_recorded_ruleset_shows_stage0_additions(tmp_path: Path) -> None:
    proc, calls = _run(tmp_path, _stage(tmp_path), "--dry-run")
    assert proc.returncode == 0, proc
    _assert_dry_run_reads(calls)
    want = json.dumps([{"context": c} for c in _DESIRED], separators=(",", ":"))
    assert _checks_section(proc.stdout) == [
        f"Required status checks on main (ruleset {_RULESET_ID}):",
        "    secrets-scan",
        "    pattern-scan",
        "    history-scan",
        "    pytest (3.12)",
        "    pytest (3.13)",
        "  + stage0 (3.12)",
        "  + stage0 (3.13)",
        "  + claims-ledger",
        "    test-outcomes",
        "API calls --apply makes for the required checks, before any other write:",
        f"  gh api {_RULESET}",
        f"  gh api -X PUT {_RULESET} --input -",
        "    body: the GET's name, target, enforcement, conditions, bypass_actors, and rules,",
        "    with the required_status_checks rule's list set to:",
        f"    {want}",
        f"  gh api {_RULESET}",
        f"  gh api repos/{_SLUG}/rules/branches/main --paginate",
    ]


def test_dry_run_prints_the_diff_and_the_exact_calls(tmp_path: Path) -> None:
    current = [c for c in _DESIRED if c != "pytest (3.13)"] + ["retired-check"]
    proc, calls = _run(tmp_path, _stage(tmp_path, _with_checks([{"context": c} for c in current])), "--dry-run")
    assert proc.returncode == 0, proc
    _assert_dry_run_reads(calls)
    want = json.dumps([{"context": c} for c in _DESIRED], separators=(",", ":"))
    assert _checks_section(proc.stdout) == [
        f"Required status checks on main (ruleset {_RULESET_ID}):",
        "    secrets-scan",
        "    pattern-scan",
        "    history-scan",
        "    pytest (3.12)",
        "  + pytest (3.13)",
        "    stage0 (3.12)",
        "    stage0 (3.13)",
        "    claims-ledger",
        "    test-outcomes",
        "  - retired-check",
        "API calls --apply makes for the required checks, before any other write:",
        f"  gh api {_RULESET}",
        f"  gh api -X PUT {_RULESET} --input -",
        "    body: the GET's name, target, enforcement, conditions, bypass_actors, and rules,",
        "    with the required_status_checks rule's list set to:",
        f"    {want}",
        f"  gh api {_RULESET}",
        f"  gh api repos/{_SLUG}/rules/branches/main --paginate",
    ]


def test_dry_run_keeps_an_existing_integration_id(tmp_path: Path) -> None:
    pinned: dict[str, object] = {"context": _DESIRED[0], "integration_id": 15368}
    current = [pinned, *({"context": c} for c in _DESIRED[1:-1])]
    proc, _ = _run(tmp_path, _stage(tmp_path, _with_checks(current)), "--dry-run")
    assert proc.returncode == 0, proc
    want = [pinned, *({"context": c} for c in _DESIRED[1:])]
    assert f"    {json.dumps(want, separators=(',', ':'))}" in proc.stdout.splitlines()


def test_dry_run_reads_only_the_rules_of_the_managed_ruleset(tmp_path: Path) -> None:
    rules = _with_checks([{"context": c} for c in _DESIRED])
    rules.append({
        "type": "required_status_checks",
        "parameters": {"required_status_checks": [{"context": "org-wide-check"}]},
        "ruleset_source_type": "Organization",
        "ruleset_source": "robotrocketscience",
        "ruleset_id": 1,
    })
    rules.append({
        "type": "required_status_checks",
        "parameters": {"required_status_checks": [{"context": "other-ruleset-check"}]},
        "ruleset_source_type": "Repository",
        "ruleset_source": _SLUG,
        "ruleset_id": 2,
    })
    proc, _ = _run(tmp_path, _stage(tmp_path, rules), "--dry-run")
    assert proc.returncode == 0, proc
    assert "org-wide-check" not in proc.stdout
    assert "other-ruleset-check" not in proc.stdout
    assert "  (no PUT while the ruleset's list matches)" in proc.stdout.splitlines()


def test_unknown_argument_exits_2_before_any_call(tmp_path: Path) -> None:
    proc, calls = _run(tmp_path, _stage(tmp_path), "--write")
    assert proc.returncode == 2, proc
    assert calls == []
    assert "--write" in proc.stderr


def test_dry_run_warns_when_the_ruleset_reports_no_checks_on_main(tmp_path: Path) -> None:
    rules = [r for r in _recorded_rules() if r["type"] != "required_status_checks"]
    proc, _ = _run(tmp_path, _stage(tmp_path, rules), "--dry-run")
    assert proc.returncode == 0, proc
    assert f"warning: no required checks from ruleset {_RULESET_ID} apply to main" in proc.stderr
    assert all(f"  + {name}" in proc.stdout.splitlines() for name in _DESIRED)


@pytest.mark.parametrize("ruleset_id", ["15575532x", "-1"])
def test_a_ruleset_id_that_is_not_a_number_exits_2_before_any_call(
    tmp_path: Path, ruleset_id: str
) -> None:
    proc, calls = _run(tmp_path, _stage(tmp_path), "--dry-run", ruleset_id=ruleset_id)
    assert proc.returncode == 2, proc
    assert calls == []
    assert "RULESET_ID" in proc.stderr


def test_another_repo_without_a_ruleset_id_exits_2_before_any_call(tmp_path: Path) -> None:
    proc, calls = _run(tmp_path, _stage(tmp_path), "--dry-run", repo="someone/fork")
    assert proc.returncode == 2, proc
    assert calls == []
    assert "RULESET_ID" in proc.stderr


def test_another_repo_with_a_ruleset_id_reads_that_repo(tmp_path: Path) -> None:
    proc, calls = _run(tmp_path, _stage(tmp_path), "--dry-run", repo="someone/fork", ruleset_id="7")
    assert proc.returncode != 2, proc
    assert calls[0][:3] == ["repo", "view", "someone/fork"]


def _ruleset(
    checks: list[str], *, enforcement: str = "active", include: tuple[str, ...] = ("refs/heads/main",)
) -> dict[str, object]:
    """A ruleset read for the managed id: the recorded rules with the given check list."""
    rules: list[dict[str, object]] = []
    for rule in _recorded_rules():
        entry = {k: v for k, v in rule.items() if not k.startswith("ruleset_")}
        if entry["type"] == "required_status_checks":
            params = entry["parameters"]
            assert isinstance(params, dict)
            entry["parameters"] = {**params, "required_status_checks": [{"context": c} for c in checks]}
        rules.append(entry)
    return {
        "id": int(_RULESET_ID),
        "name": "Default",
        "target": "branch",
        "enforcement": enforcement,
        "conditions": {"ref_name": {"include": list(include), "exclude": []}},
        "bypass_actors": [{"actor_id": 5, "actor_type": "RepositoryRole", "bypass_mode": "always"}],
        "rules": rules,
    }


def _stage_apply(tmp_path: Path, ruleset: dict[str, object]) -> Path:
    answers = _stage(tmp_path)
    (answers / "ruleset.json").write_text(json.dumps(ruleset), encoding="utf-8")
    return answers


def _checks_in(answers: Path) -> list[str]:
    state = json.loads((answers / "ruleset.json").read_text(encoding="utf-8"))
    rule = next(r for r in state["rules"] if r["type"] == "required_status_checks")
    return [c["context"] for c in rule["parameters"]["required_status_checks"]]


def _index(calls: list[list[str]], prefix: list[str]) -> int:
    return next(i for i, call in enumerate(calls) if call[: len(prefix)] == prefix)


def test_apply_writes_the_checks_before_any_other_write(tmp_path: Path) -> None:
    answers = _stage_apply(tmp_path, _ruleset(_DESIRED[:-1]))
    proc, calls = _run(tmp_path, answers, "--apply", extra_env={"FAKE_GH_FAIL_EDIT": "1"})
    assert proc.returncode != 0, proc
    assert _checks_in(answers) == _DESIRED
    assert _index(calls, ["api", "-X", "PUT"]) < _index(calls, ["repo", "edit"])


@pytest.mark.parametrize(
    "ruleset",
    [_ruleset(_DESIRED, enforcement="disabled"), _ruleset(_DESIRED, include=("refs/heads/dev",))],
    ids=["disabled", "not-on-main"],
)
def test_apply_fails_when_the_checks_are_not_enforced_on_main(
    tmp_path: Path, ruleset: dict[str, object]
) -> None:
    proc, calls = _run(tmp_path, _stage_apply(tmp_path, ruleset), "--apply")
    assert proc.returncode == 1, proc
    assert "Done." not in proc.stdout
    assert f"ruleset {_RULESET_ID}" in proc.stderr
    assert not any(call[:2] == ["repo", "edit"] for call in calls)


def test_apply_decides_from_a_fresh_read_of_the_ruleset(tmp_path: Path) -> None:
    answers = _stage_apply(tmp_path, _ruleset(_DESIRED[:-1]))
    proc, calls = _run(tmp_path, answers, "--apply", extra_env={"FAKE_GH_STALE_FIRST_READ": "1"})
    assert proc.returncode == 0, proc
    assert _checks_in(answers) == _DESIRED
    assert "Done." in proc.stdout


def test_apply_on_a_matching_ruleset_makes_no_put(tmp_path: Path) -> None:
    answers = _stage_apply(tmp_path, _ruleset(_DESIRED))
    proc, calls = _run(tmp_path, answers, "--apply")
    assert proc.returncode == 0, proc
    assert not any(call[:3] == ["api", "-X", "PUT"] for call in calls)
    assert "Done." in proc.stdout
