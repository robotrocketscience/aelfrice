"""`aelf setup|unsetup|doctor --host antigravity` run as the installed CLI.

Each test runs the `aelf` console script in a child process with HOME,
the stores and the transcript dir pinned under the test's temp dir, so
`~/.gemini/config` is the temp home's.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.timeout(180)

_TIMEOUT_S = 150


@pytest.fixture
def home(tmp_path: Path) -> Path:
    out = tmp_path / "home"
    (out / ".aelfrice").mkdir(parents=True)
    return out


def _env(home: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("ANTIGRAVITY_")}
    env.update(
        HOME=str(home),
        AELFRICE_DB=str(home / ".aelfrice" / "memory.db"),
        AELFRICE_USER_DB=str(home / ".aelfrice" / "user.db"),
        AELFRICE_TRANSCRIPTS_DIR=str(home / "transcripts"),
        AELF_NO_UPDATE_CHECK="1",
        AELFRICE_NO_AUTO_INSTALL="1",
    )
    return env


def _aelf(home: Path, *args: str) -> tuple[int, str]:
    done = subprocess.run(
        [str(Path(sys.executable).parent / "aelf"), *args],
        capture_output=True, env=_env(home), cwd=str(home), timeout=_TIMEOUT_S, check=False,
    )
    return done.returncode, (done.stdout + done.stderr).decode("utf-8", "replace")


def _config(home: Path) -> Path:
    return home / ".gemini" / "config"


def test_unsetup_keeps_the_lock_file(home: Path) -> None:
    """Deleting hooks.json.lock lets a writer waiting on the old file and
    one locking a new file at the same path both go ahead."""
    code, text = _aelf(home, "setup", "--host", "antigravity")
    assert code == 0, text
    code, text = _aelf(home, "unsetup", "--host", "antigravity")
    assert code == 0, text
    assert "removed the aelfrice entry" in text
    assert sorted(p.name for p in _config(home).iterdir() if p.name != "skills") == [
        "hooks.json", "hooks.json.lock",
    ]


_FOREIGN_ENTRIES: list[object] = [
    {"enabled": False},
    {"Stop": [{"type": "command", "command": "/opt/mine/stop.sh", "timeout": 5}]},
    {"PreToolUse": [{"matcher": "run_command", "hooks": [
        {"type": "command", "command": "/opt/mine/guard.sh"}]}]},
    [1, 2],
]


@pytest.mark.parametrize("entry", _FOREIGN_ENTRIES)
def test_setup_and_unsetup_leave_an_aelfrice_entry_they_did_not_write(
    home: Path, entry: object,
) -> None:
    """agy group names are the user's choice, so the name alone proves nothing."""
    _config(home).mkdir(parents=True)
    hooks = _config(home) / "hooks.json"
    original = json.dumps({"aelfrice": entry, "mine": {}}, indent=2) + "\n"
    hooks.write_text(original)
    code, text = _aelf(home, "setup", "--host", "antigravity")
    assert code == 1, text
    assert "setup doesn't write" in text
    assert hooks.read_text() == original
    code, text = _aelf(home, "unsetup", "--host", "antigravity")
    assert code == 1, text
    assert "Remove it by hand" in text
    assert hooks.read_text() == original


@pytest.mark.parametrize("original", [
    '{\n  // my hook\n  "mine": {}\n}\n',
    json.dumps({"aelfrice": {"enabled": False}}) + "\n",
])
def test_uninstall_fails_when_the_hook_teardown_fails(home: Path, original: str) -> None:
    """A hooks file unsetup can't read, or an entry it leaves, means hooks may
    still run, so uninstall must not report success."""
    _config(home).mkdir(parents=True)
    hooks = _config(home) / "hooks.json"
    hooks.write_text(original)
    code, text = _aelf(home, "uninstall", "--host", "antigravity", "--keep-db")
    assert code == 1, text
    assert "teardown did not finish" in text
    assert hooks.read_text() == original
    hooks.write_text("{}\n")
    code, text = _aelf(home, "uninstall", "--host", "antigravity", "--keep-db")
    assert code == 0, text


def test_setup_replaces_its_own_entry_and_unsetup_removes_it(
    home: Path,
) -> None:
    """The ownership check passes the entry an earlier setup wrote."""
    code, text = _aelf(home, "setup", "--host", "antigravity", "--no-commit-ingest")
    assert code == 0, text
    code, text = _aelf(home, "setup", "--host", "antigravity")
    assert code == 0, text
    assert "installed Antigravity hooks" in text
    code, text = _aelf(home, "unsetup", "--host", "antigravity")
    assert code == 0, text
    assert json.loads((_config(home) / "hooks.json").read_text()) == {}


def test_unsetup_keeps_a_non_object_aelfrice_value(home: Path) -> None:
    """Setup always writes an object; any other value is the user's, and
    unsetup says it left it."""
    _config(home).mkdir(parents=True)
    hooks = _config(home) / "hooks.json"
    original = '{"aelfrice": 5, "mine": 1}\n'
    hooks.write_text(original)
    code, text = _aelf(home, "unsetup", "--host", "antigravity")
    assert code == 1, text
    assert "Remove it by hand" in text
    assert hooks.read_text() == original


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlink")
def test_setup_writes_through_a_symlinked_hooks_file(home: Path) -> None:
    dotfile = home / "dotfiles" / "hooks.json"
    dotfile.parent.mkdir()
    dotfile.write_text('{"mine": {}}\n')
    _config(home).mkdir(parents=True)
    link = _config(home) / "hooks.json"
    link.symlink_to(dotfile)
    code, text = _aelf(home, "setup", "--host", "antigravity")
    assert code == 0, text
    assert link.is_symlink()
    assert set(json.loads(dotfile.read_text())) == {"mine", "aelfrice"}


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file mode")
def test_setup_keeps_the_hooks_file_mode(home: Path) -> None:
    _config(home).mkdir(parents=True)
    hooks = _config(home) / "hooks.json"
    hooks.write_text('{"mine": {}}\n')
    hooks.chmod(0o644)
    code, text = _aelf(home, "setup", "--host", "antigravity")
    assert code == 0, text
    assert "aelfrice" in json.loads(hooks.read_text())
    assert hooks.stat().st_mode & 0o777 == 0o644


def test_doctor_fails_a_pre_tool_matcher_without_run_command(home: Path) -> None:
    code, text = _aelf(home, "setup", "--host", "antigravity")
    assert code == 0, text
    code, text = _aelf(home, "doctor", "--host", "antigravity")
    assert code == 0, text
    hooks = _config(home) / "hooks.json"
    data = json.loads(hooks.read_text())
    data["aelfrice"]["PreToolUse"][0]["matcher"] = "read_file|invoke_subagent"
    hooks.write_text(json.dumps(data))
    code, text = _aelf(home, "doctor", "--host", "antigravity")
    assert code == 1, text
    assert "BROKEN PreToolUse: matcher 'read_file|invoke_subagent' misses run_command" in text


def test_doctor_calls_only_aelfrice_skills_stale(home: Path) -> None:
    """Setup leaves a user's own `aelf-search` alone, so rerunning it fixes nothing."""
    skills = _config(home) / "skills"
    (skills / "aelf-search").mkdir(parents=True)
    (skills / "aelf-search" / "SKILL.md").write_text("my own search skill\n")
    code, text = _aelf(home, "setup", "--host", "antigravity")
    assert code == 0, text
    with (skills / "aelf-lock" / "SKILL.md").open("a", encoding="utf-8") as fh:
        fh.write("edited\n")
    code, text = _aelf(home, "doctor", "--host", "antigravity")
    assert "stale skill aelf-lock" in text
    assert "stale skill aelf-search" not in text
    assert "skill aelf-search: not written by aelfrice" in text


def test_setup_says_when_it_raises_a_short_timeout(home: Path) -> None:
    code, text = _aelf(home, "setup", "--host", "antigravity", "--timeout", "7")
    assert code == 0, text
    assert "raised to 15 s" in text


def test_setup_names_search_web_as_unmapped(home: Path) -> None:
    code, text = _aelf(home, "setup", "--host", "antigravity")
    assert code == 0, text
    notes = [line for line in text.splitlines() if "not on antigravity:" in line]
    assert any("search_web" in line for line in notes), notes


def test_setup_on_an_unreadable_hooks_file_reports_without_a_traceback(home: Path) -> None:
    _config(home).mkdir(parents=True)
    hooks = _config(home) / "hooks.json"
    original = '{\n  // my hook\n  "mine": {}\n}\n'
    hooks.write_text(original)
    code, text = _aelf(home, "setup", "--host", "antigravity")
    assert code == 1
    assert "Traceback" not in text
    assert "cannot read" in text
    assert hooks.read_text() == original


@pytest.mark.parametrize(
    ("cmd", "extra"),
    [
        ("setup", ["--scope", "project"]),
        ("setup", ["--settings-path", "elsewhere.json"]),
        ("setup", ["--project-root", "."]),
        ("setup", ["--no-search-tool"]),
        ("setup", ["--no-sessionstart-recap"]),
        ("setup", ["--no-agent-context"]),
        ("unsetup", ["--scope", "user"]),
    ],
)
def test_options_the_antigravity_path_never_reads_are_refused(
    home: Path, cmd: str, extra: list[str]
) -> None:
    code, text = _aelf(home, cmd, "--host", "antigravity", *extra)
    assert code == 2, text
    assert f"refusing {extra[0]}" in text
    assert "Traceback" not in text
    assert not (home / ".gemini").exists()


def test_options_the_antigravity_path_reads_are_accepted(home: Path) -> None:
    code, text = _aelf(
        home, "setup", "--host", "antigravity",
        "--timeout", "20", "--no-search-tool-bash", "--no-commit-ingest",
    )
    assert code == 0, text
    entry = json.dumps(json.loads((_config(home) / "hooks.json").read_text())["aelfrice"])
    assert "--skip commit_ingest,search_tool_bash" in entry


@pytest.mark.parametrize("original", ["[1, 2]\n", '{\n  // my hook\n  "mine": {}\n}\n'])
def test_unsetup_on_an_unreadable_hooks_file_reports_without_a_traceback(
    home: Path, original: str
) -> None:
    _config(home).mkdir(parents=True)
    hooks = _config(home) / "hooks.json"
    hooks.write_text(original)
    code, text = _aelf(home, "unsetup", "--host", "antigravity")
    assert code == 1
    assert "Traceback" not in text
    assert "cannot read" in text
    assert hooks.read_text() == original
