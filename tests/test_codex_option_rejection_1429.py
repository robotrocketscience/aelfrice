"""#1429 — `--host codex` refuses the options the codex path never reads.

`aelf setup --host codex` reads only `--force` and `--codex-skills`;
`aelf unsetup --host codex` reads only `--host`. Everything else the shared
parser accepts used to be parsed, discarded, and reported as success. The
ratified disposition is to refuse the whole inapplicable set, with no
per-option exemption, before anything on disk moves.

Isolation notes, both of which a verifier reproduced as false results:

* `_cmd_unsetup_codex` resolves `skills_dest=None` through `Path.home()`,
  not through `$CODEX_HOME`, so the omission control (which runs the real
  teardown) reaches the developer's own `~/.agents/skills` unless `HOME`
  itself is redirected. Every test here redirects `HOME`, and the omission
  control asserts the resolved directory is the sandbox one.
* `$CODEX_HOME` has to exist before setup runs, or the command exits 1 on
  the missing-home check and every case passes for the wrong reason.
"""
from __future__ import annotations

import argparse
import io
import re
from pathlib import Path

import pytest

from aelfrice.cli import (
    _CODEX_APPLICABLE_DESTS,
    _codex_option_rejection,
    _explicitly_supplied_dests,
    _option_dests,
    _subcommand_parser,
    build_parser,
    codex_inapplicable_options,
    main,
)
from aelfrice.host_codex import _bundled_codex_skills

# Measured from the parser on 2026-09-17: setup rejected 18 options and
# unsetup 14, matching the counts the issue reports. On main with
# --claude-memory-mirror and --migrate-to-uv / --lock-guard-edit, plus
# --status-message accepted on Codex (#1812), --subagent-stop (#1964)
# rejected on Codex, and --commit-ingest / --no-commit-ingest accepted
# on Codex setup/unsetup (#1907), setup rejects 19 and unsetup rejects 15.
# The sets themselves are always derived below, never hard-coded, so an
# option added to either parser is covered by the gate the moment it is
# registered; these two numbers exist so that a *silent* change in the
# population is visible in a diff.
_EXPECTED_INAPPLICABLE_COUNTS: dict[str, int] = {"setup": 19, "unsetup": 15}


def _sample_value(action: argparse.Action) -> str | None:
    """A usable value for `action`, or None when it takes none."""
    if action.nargs == 0:
        return None
    if action.choices:
        return str(sorted(action.choices)[0])
    if action.type is int:
        return "5"
    return "sample"


def _inapplicable_cases(cmd: str) -> list[tuple[str, str, str | None]]:
    """Every (cmd, option string, value) the codex path must refuse.

    Enumerated from the live parser, including the `--no-` half of each
    `BooleanOptionalAction`, which is the form a caller actually types.
    """
    parser = build_parser()
    sub = _subcommand_parser(parser, cmd)
    assert sub is not None
    rejected = set(codex_inapplicable_options(parser, cmd))
    cases: list[tuple[str, str, str | None]] = []
    for action in sub._actions:  # noqa: SLF001 — no public accessor
        if action.dest not in rejected:
            continue
        for opt in action.option_strings:
            cases.append((cmd, opt, _sample_value(action)))
    return cases


_CASES = _inapplicable_cases("setup") + _inapplicable_cases("unsetup")


@pytest.fixture()
def codex_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> "CodexEnv":
    """A sandbox home plus an existing `$CODEX_HOME`."""
    import aelfrice.auto_install as auto_install
    import aelfrice.setup as setup_mod

    home = tmp_path / "home"
    home.mkdir()
    codex = tmp_path / "codex"
    codex.mkdir()  # hazard 2: setup exits 1 against a missing codex home
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))  # Path.home() on Windows
    monkeypatch.setenv("CODEX_HOME", str(codex))
    monkeypatch.setenv("AELF_NO_UPDATE_CHECK", "1")
    monkeypatch.setattr(
        auto_install, "AELFRICE_DOTDIR", home / ".aelfrice"
    )
    monkeypatch.setattr(
        auto_install, "OPT_OUT_PATH", home / ".aelfrice" / "opt-out-hooks.json"
    )
    monkeypatch.setattr(
        setup_mod, "USER_SETTINGS_PATH", home / ".claude" / "settings.json"
    )
    return CodexEnv(home=home, codex=codex)


class CodexEnv:
    def __init__(self, home: Path, codex: Path) -> None:
        self.home = home
        self.codex = codex

    @property
    def hooks(self) -> Path:
        return self.codex / "hooks.json"

    @property
    def skills(self) -> Path:
        return self.home / ".agents" / "skills"

    def is_untouched(self) -> bool:
        return not self.hooks.exists() and not self.skills.exists()


# --- the population the gate covers ----------------------------------------


@pytest.mark.timeout(60)
def test_inapplicable_sets_come_from_the_parser() -> None:
    parser = build_parser()
    for cmd, expected in _EXPECTED_INAPPLICABLE_COUNTS.items():
        sub = _subcommand_parser(parser, cmd)
        assert sub is not None
        every = set(_option_dests(sub))
        rejected = set(codex_inapplicable_options(parser, cmd))
        # Partition, exactly: nothing is both applicable and rejected, and
        # nothing escapes the partition.
        assert rejected == every - _CODEX_APPLICABLE_DESTS[cmd]
        assert _CODEX_APPLICABLE_DESTS[cmd] <= every
        assert len(rejected) == expected, sorted(rejected)


_REPO = Path(__file__).resolve().parents[1]


def changelog_entry_text(slug: str, issue: int) -> str:
    """The text of one changelog entry, before or after a release cut.

    An entry lives at `CHANGELOG/unreleased/<slug>.md` until a release,
    and inside `CHANGELOG/v<major>.md` afterwards — `collate_changelog.py`
    folds it in and deletes the file. A guard that reads only the first
    location passes until the cut and then raises `FileNotFoundError`,
    which turns every release into a red suite for a reason that has
    nothing to do with the release. Found at the v5.0.0 cut, by exactly
    that failure.

    Returns the whole released section when the entry has been collated,
    rather than the one bullet. Callers here search it with anchored
    patterns, and narrowing it further would mean re-implementing the
    collator's own bullet splitting in a test. The issue number is what
    keeps the fallback honest: it is in the link every entry carries, so
    a section that no longer mentions this issue is a miss rather than a
    silent match on a neighbour.
    """
    unreleased = _REPO / "CHANGELOG" / "unreleased" / f"{slug}.md"
    if unreleased.is_file():
        return unreleased.read_text(encoding="utf-8")
    needle = f"/issues/{issue})"
    for collated in sorted((_REPO / "CHANGELOG").glob("v*.md")):
        text = collated.read_text(encoding="utf-8")
        if needle in text:
            return text
    raise AssertionError(
        f"the {slug} entry is in neither CHANGELOG/unreleased/{slug}.md "
        f"nor any CHANGELOG/v*.md carrying a link to issue #{issue}"
    )


_NUMBER_WORDS: dict[int, str] = {
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
}


@pytest.mark.timeout(60)
def test_changelog_count_matches_the_command_the_entry_quotes() -> None:
    """The entry's one spelled-out figure is re-derived, not trusted.

    The entry quotes a command line and then says how many of its options
    the executor never saw. `--host codex` is on that line and is the
    option that routes the call into `_cmd_setup_codex`, so it is
    applicable and must not be counted. Deriving the figure from the same
    parser the gate uses keeps the prose from drifting off the code.
    """
    text = changelog_entry_text("1429-codex-option-rejection", 1429)
    quoted = re.search(r"`(aelf setup --host codex [^`]+)`", text)
    assert quoted is not None, "the entry no longer quotes a setup command"
    argv = quoted.group(1).split()[1:]

    parser = build_parser()
    inapplicable = codex_inapplicable_options(parser, "setup")
    supplied = _explicitly_supplied_dests(argv)
    discarded = sorted(
        opt for dest, opt in inapplicable.items() if dest in supplied
    )
    # The routing option is honoured, so it is never part of the figure.
    assert "host" in supplied
    assert "host" not in inapplicable

    claimed = re.search(r"a success report for (\w+) instructions", text)
    assert claimed is not None, "the entry no longer states the figure"
    assert claimed.group(1) == _NUMBER_WORDS[len(discarded)], discarded


@pytest.mark.source_scan
@pytest.mark.timeout(60)
def test_applicable_dests_are_the_ones_the_codex_path_reads() -> None:
    """The applicable set is the executor's real read set, not a guess."""
    import inspect

    from aelfrice.cli import _cmd_setup_codex, _cmd_unsetup_codex

    setup_src = inspect.getsource(_cmd_setup_codex)
    assert 'getattr(args, "force"' in setup_src
    assert 'getattr(args, "codex_skills"' in setup_src
    assert 'getattr(args, "status_message"' in setup_src
    assert 'getattr(args, "commit_ingest"' in setup_src
    unsetup_src = inspect.getsource(_cmd_unsetup_codex)
    assert 'getattr(args, "commit_ingest"' in unsetup_src


# --- refusal ---------------------------------------------------------------


@pytest.mark.timeout(60)
@pytest.mark.parametrize(("cmd", "option", "value"), _CASES, ids=[
    f"{c}{o}" for c, o, _ in _CASES
])
def test_explicit_inapplicable_option_exits_2_before_any_mutation(
    cmd: str,
    option: str,
    value: str | None,
    codex_env: CodexEnv,
    capsys: pytest.CaptureFixture[str],
) -> None:
    argv = [cmd, "--host", "codex", option]
    if value is not None:
        argv.append(value)
    out = io.StringIO()

    rc = main(argv, out)

    assert rc == 2
    err = capsys.readouterr().err
    # The spelling named back is the one typed, not the dest's first
    # registered form: `--no-statusline` must not be reported as
    # `--statusline`.
    assert f"refusing {option}" in err or f", {option}" in err
    assert "#1429" in err
    assert codex_env.is_untouched()
    assert out.getvalue() == ""


@pytest.mark.timeout(60)
def test_equals_form_and_prefix_abbreviation_are_refused(
    codex_env: CodexEnv, capsys: pytest.CaptureFixture[str]
) -> None:
    """A literal argv scan would miss both spellings; argparse does not."""
    assert main(["setup", "--host", "codex", "--scope=user"], io.StringIO()) == 2
    assert "--scope" in capsys.readouterr().err
    assert main(["setup", "--host", "codex", "--proj", "x"], io.StringIO()) == 2
    assert "--project-root" in capsys.readouterr().err
    # An abbreviation resolves to the full option; a negative flag keeps
    # the negative spelling the caller typed.
    assert (
        main(["setup", "--host", "codex", "--no-pre-issue-guard"], io.StringIO())
        == 2
    )
    assert "refusing --no-pre-issue-guard" in capsys.readouterr().err
    assert codex_env.is_untouched()


@pytest.mark.timeout(60)
def test_several_inapplicable_options_are_all_named(
    codex_env: CodexEnv, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(
        ["setup", "--host", "codex", "--rebuilder", "--no-statusline"],
        io.StringIO(),
    )
    assert rc == 2
    err = capsys.readouterr().err
    assert "--rebuilder" in err
    assert "--no-statusline" in err
    assert codex_env.is_untouched()


# --- the controls: what must still work ------------------------------------


@pytest.mark.timeout(60)
def test_omission_control_setup_then_unsetup_exit_0(
    codex_env: CodexEnv, capsys: pytest.CaptureFixture[str]
) -> None:
    """Bare `--host codex` still installs and still tears down.

    The teardown half resolves its skills directory from `HOME`; asserting
    the reported directory is the sandbox one is what keeps this test off
    the developer's real `~/.agents/skills`.
    """
    out = io.StringIO()
    assert main(["setup", "--host", "codex"], out) == 0
    assert codex_env.hooks.is_file()
    assert (codex_env.skills / "aelf-setup" / "SKILL.md").is_file()

    out = io.StringIO()
    assert main(["unsetup", "--host", "codex"], out) == 0
    text = out.getvalue()
    assert str(codex_env.skills) in text
    assert not list(codex_env.skills.glob("aelf-*"))
    capsys.readouterr()


@pytest.mark.timeout(60)
@pytest.mark.parametrize(
    "extra",
    [
        ["--force"],
        ["--codex-skills"],
        ["--no-codex-skills"],
        ["--status-message", "aelfrice"],
        ["--commit-ingest"],
        ["--no-commit-ingest"],
    ],
)
def test_applicable_options_are_still_accepted(
    extra: list[str], codex_env: CodexEnv, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(["setup", "--host", "codex", *extra], io.StringIO())
    assert rc == 0
    assert codex_env.hooks.is_file()
    capsys.readouterr()


@pytest.mark.timeout(60)
def test_claude_host_is_not_gated() -> None:
    """The gate keys on `--host codex`; the default host keeps every flag."""
    parser = build_parser()
    args = parser.parse_args(
        ["setup", "--scope", "user", "--rebuilder", "--no-statusline"]
    )
    verdict = _codex_option_rejection(
        parser,
        "setup",
        args,
        ["setup", "--scope", "user", "--rebuilder", "--no-statusline"],
    )
    assert verdict is None


@pytest.mark.timeout(60)
@pytest.mark.parametrize(
    ("cmd", "extra"),
    [
        ("uninstall", ["--keep-db", "--keep-hook"]),
        ("doctor", ["--json"]),
    ],
)
def test_other_subcommands_are_not_gated(cmd: str, extra: list[str]) -> None:
    """`doctor` and `uninstall` accept `--host codex`; #1429 is setup-only."""
    parser = build_parser()
    argv = [cmd, "--host", "codex", *extra]
    args = parser.parse_args(argv)
    assert _codex_option_rejection(parser, cmd, args, argv) is None
    # The boundary is the applicability map, not the caller's guard: an
    # uncovered subcommand has no inapplicable options at all.
    assert codex_inapplicable_options(parser, cmd) == {}


# --- the first-party caller: the generated `$aelf-setup` skill -------------


def _rejected_option_strings() -> frozenset[str]:
    parser = build_parser()
    strings: set[str] = set()
    for cmd in _CODEX_APPLICABLE_DESTS:
        sub = _subcommand_parser(parser, cmd)
        assert sub is not None
        rejected = set(codex_inapplicable_options(parser, cmd))
        for action in sub._actions:  # noqa: SLF001 — no public accessor
            if action.dest in rejected:
                strings.update(action.option_strings)
    return frozenset(strings)


def _normalize(block: str) -> str:
    """Fold backticks and hyphens to spaces so host qualifiers compare."""
    return " ".join(re.sub(r"[`\-]", " ", block).split()).lower()


@pytest.mark.timeout(60)
def test_generated_skills_never_instruct_a_refused_option_unqualified() -> None:
    """Every mention of a refused option is marked as claude-host guidance.

    The `$aelf-setup` skill mandates `--host codex` on every invocation, so
    an unqualified "opt out with `--no-pre-issue-guard`" in its prose tells
    a codex agent to run a command this gate now refuses.
    """
    rejected = _rejected_option_strings()
    offenders: list[tuple[str, str]] = []
    for skill_name, text in sorted(_bundled_codex_skills().items()):
        for block in text.split("\n\n"):
            named = sorted(opt for opt in rejected if opt in block)
            if not named:
                continue
            if "claude host" not in _normalize(block):
                offenders.append((skill_name, ", ".join(named)))
    assert offenders == []


@pytest.mark.timeout(60)
def test_generated_setup_skill_states_the_refusal_contract() -> None:
    text = _bundled_codex_skills()["aelf-setup"]
    assert "--host codex" in text
    assert "exit 2" in text
    assert "--force" in text
    assert "--codex-skills" in text
    assert "#1429" in text


@pytest.mark.timeout(60)
def test_generated_setup_skill_names_every_option_codex_setup_accepts() -> None:
    """The skill lists what setup accepts, so an agent following it knows
    `--status-message` works on this host (#1812)."""
    text = _bundled_codex_skills()["aelf-setup"]
    sub = _subcommand_parser(build_parser(), "setup")
    assert sub is not None
    accepted = {
        opt for dest, opt in _option_dests(sub).items()
        if dest in _CODEX_APPLICABLE_DESTS["setup"] and dest != "host"
    }
    assert "--status-message" in accepted
    assert sorted(opt for opt in accepted if opt not in text) == []
