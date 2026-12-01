"""`scripts/devtools/pinned.py` runs a command with the suite's pins.

The tests run `pinned.py` as a subprocess, the way an agent runs it, with a
caller environment each test builds: HOME is a decoy outside the root, and
the four kill switches are deleted or set to the opposite value. conftest
already sets the kill switches with `pinned`'s values, so a test that kept
conftest's environment would pass on a `pinned` that never set them.

`test_pinned_matches_conftest` reads `tests/conftest.py` and fails when
`pinned` leaves out a name conftest sets or keeps a name conftest clears, so
conftest stays the one reference for the pins.
"""
from __future__ import annotations

import ast
import fcntl
import json
import os
import pwd
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytestmark = pytest.mark.timeout(120)

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "scripts" / "devtools"))

from _lib import env as pinned_env  # noqa: E402
from _lib import paths  # noqa: E402

_PINNED = _REPO / "scripts" / "devtools" / "pinned.py"
_CONFTEST = _REPO / "tests" / "conftest.py"

KILL_SWITCHES = {
    "AELF_NO_UPDATE_CHECK": "1",
    "AELF_NO_SIDECAR_WARM": "1",
    "AELF_NO_GIT_HOOK_INSTALL": "1",
    "AELFRICE_CORE_GATE_BACKGROUND": "0",
}
OPPOSITE = {name: "0" if value == "1" else "1" for name, value in KILL_SWITCHES.items()}

_DUMP = "import json, os; print(json.dumps({'env': dict(os.environ), 'cwd': os.getcwd()}))"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    r = tmp_path / "root"
    r.mkdir()
    return Path(os.path.realpath(r))


@pytest.fixture
def caller_cwd(tmp_path: Path) -> Path:
    d = tmp_path / "caller"
    d.mkdir()
    return d


def _caller(tmp_path: Path, kill_switches: str = "unset", **extra: str) -> dict[str, str]:
    """The environment `pinned` starts from: a decoy HOME, no conftest kill switches."""
    decoy = tmp_path / "decoy_home"
    decoy.mkdir(exist_ok=True)
    env = dict(os.environ)
    env["HOME"] = str(decoy)
    for name in KILL_SWITCHES:
        env.pop(name, None)
    if kill_switches == "opposite":
        env.update(OPPOSITE)
    env.update(extra)
    return env


def _pinned(args: list[str], env: dict[str, str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(_PINNED), *args],
        env=env,
        cwd=cwd,
        capture_output=True,
        check=False,
        encoding="utf-8",
        timeout=60,
    )


def _child(root: Path, env: dict[str, str], cwd: Path, *extra: str) -> dict[str, Any]:
    """The environment and working folder the child of `pinned run` sees."""
    done = _pinned(["run", "--root", str(root), "--write", *extra, "--", sys.executable, "-c", _DUMP], env, cwd)
    assert done.returncode == 0, done.stderr
    result: dict[str, Any] = json.loads(done.stdout.strip().splitlines()[-1])
    return result


def _under(path: str, root: Path) -> bool:
    p = Path(os.path.realpath(path))
    return p == root or root in p.parents


def test_pinned_child_home_under_root(root: Path, tmp_path: Path, caller_cwd: Path) -> None:
    child = _child(root, _caller(tmp_path), caller_cwd, "--name", "n1")
    assert child["env"]["HOME"] == str(root / "n1" / "home")
    assert child["env"]["AELFRICE_DB"] == str(root / "n1" / "home" / "memory.db")
    assert child["env"]["AELFRICE_USER_DB"] == str(root / "n1" / "home" / "user" / "memory.db")
    assert child["env"]["AELFRICE_TRANSCRIPTS_DIR"] == str(root / "n1" / "home" / "transcripts")
    assert (root / "n1" / "home").is_dir()


@pytest.mark.parametrize("kill_switches", ["unset", "opposite"])
@pytest.mark.parametrize("name", sorted(KILL_SWITCHES))
def test_pinned_kill_switches_set(
    root: Path, tmp_path: Path, caller_cwd: Path, name: str, kill_switches: str
) -> None:
    caller = _caller(tmp_path, kill_switches)
    assert caller.get(name) != KILL_SWITCHES[name]
    child = _child(root, caller, caller_cwd)
    assert child["env"].get(name) == KILL_SWITCHES[name]


def test_pinned_stray_aelf_var_removed(root: Path, tmp_path: Path, caller_cwd: Path) -> None:
    stray = {"AELF_STRAY": "1", "AELFRICE_STRAY": "1", "CLAUDE_CODE_ENTRYPOINT": "cli"}
    child = _child(root, _caller(tmp_path, **stray), caller_cwd)
    for name in stray:
        assert name not in child["env"], name


def test_pinned_keep_passes_a_stray_name(root: Path, tmp_path: Path, caller_cwd: Path) -> None:
    caller = _caller(tmp_path, CLAUDE_CODE_ENTRYPOINT="cli", AELF_STRAY="1")
    child = _child(root, caller, caller_cwd, "--keep", "CLAUDE_CODE_ENTRYPOINT")
    assert child["env"]["CLAUDE_CODE_ENTRYPOINT"] == "cli"
    assert "AELF_STRAY" not in child["env"]


def _git(args: list[str], cwd: Path) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, timeout=30)


def test_pinned_git_location_vars_removed(root: Path, tmp_path: Path, caller_cwd: Path) -> None:
    outer = tmp_path / "outer"
    outer.mkdir()
    _git(["init", "-q"], outer)
    caller = _caller(tmp_path, GIT_DIR=str(outer / ".git"), GIT_WORK_TREE=str(outer))
    done = _pinned(["run", "--root", str(root), "--write", "--", "git", "rev-parse", "--absolute-git-dir"], caller, caller_cwd)
    assert str(outer) not in done.stdout
    assert done.returncode == 1, (done.stdout, done.stderr)


def test_pinned_git_config_vars_removed(root: Path, tmp_path: Path, caller_cwd: Path) -> None:
    decoys = {name: "decoy" for name in (*pinned_env.GIT_LOCATION_VARS, *pinned_env.GIT_CONFIG_CLEARED_VARS)}
    decoys.update({"GIT_CONFIG_KEY_0": "core.hooksPath", "GIT_CONFIG_VALUE_0": "/nowhere"})
    child = _child(root, _caller(tmp_path, **decoys), caller_cwd)
    for name in decoys:
        if name == "GIT_CEILING_DIRECTORIES":
            assert child["env"][name] == str(root)
        else:
            assert name not in child["env"], name
    assert child["env"]["GIT_CONFIG_GLOBAL"] == str(root / "default" / "home" / ".gitconfig")
    assert child["env"]["GIT_CONFIG_NOSYSTEM"] == "1"


_HOST_DIRS = [
    "CODEX_HOME", "CLAUDE_CONFIG_DIR", "XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME", "XDG_BIN_HOME",
]


@pytest.mark.parametrize("name", _HOST_DIRS)
def test_pinned_host_dirs_under_root(root: Path, tmp_path: Path, caller_cwd: Path, name: str) -> None:
    decoy = str(tmp_path / "decoy_dir")
    child = _child(root, _caller(tmp_path, **{name: decoy}), caller_cwd)
    assert _under(child["env"][name], root / "default" / "home"), child["env"].get(name)


@pytest.mark.parametrize("name", ["UV_TOOL_DIR", "UV_TOOL_BIN_DIR"])
def test_pinned_uv_tool_dirs_under_root(root: Path, tmp_path: Path, caller_cwd: Path, name: str) -> None:
    child = _child(root, _caller(tmp_path, **{name: str(tmp_path / "decoy_uv")}), caller_cwd)
    assert _under(child["env"][name], root), child["env"].get(name)


def test_pinned_uv_cache_kept(root: Path, tmp_path: Path, caller_cwd: Path) -> None:
    cache = str(tmp_path / "uv_cache")
    child = _child(root, _caller(tmp_path, UV_CACHE_DIR=cache), caller_cwd)
    assert child["env"]["UV_CACHE_DIR"] == cache


def test_pinned_child_cwd_under_root(root: Path, tmp_path: Path, caller_cwd: Path) -> None:
    child = _child(root, _caller(tmp_path), caller_cwd)
    assert Path(child["cwd"]) == root / "default" / "work"


def test_pinned_cwd_option_inside_root(root: Path, tmp_path: Path, caller_cwd: Path) -> None:
    (root / "tree").mkdir()
    child = _child(root, _caller(tmp_path), caller_cwd, "--cwd", str(root / "tree"))
    assert Path(child["cwd"]) == root / "tree"


def test_pinned_cwd_outside_root_refused(root: Path, tmp_path: Path, caller_cwd: Path) -> None:
    done = _pinned(["run", "--root", str(root), "--cwd", str(caller_cwd), "--write", "--", "true"], _caller(tmp_path), caller_cwd)
    assert done.returncode == 2
    assert "outside the allowed root" in done.stderr


def test_pinned_real_local_bin_dropped(root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # In process, since a patched `pwd` can't reach a child.
    fake_home = tmp_path / "realhome"
    local_bin = fake_home / ".local" / "bin"
    local_bin.mkdir(parents=True)
    stub = local_bin / "claude"
    stub.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    stub.chmod(0o755)
    monkeypatch.setattr(pwd, "getpwuid", lambda _uid: SimpleNamespace(pw_dir=str(fake_home)))  # pyright: ignore[reportUnknownLambdaType]
    caller = {"PATH": os.pathsep.join([str(local_bin), "/usr/bin", str(fake_home / ".local" / "." / "bin")])}
    built = pinned_env.build(root, "n", caller)
    assert shutil.which("claude", path=built.env["PATH"]) is None
    assert built.env["PATH"].split(os.pathsep) == [built.env["UV_TOOL_BIN_DIR"], "/usr/bin"]


def test_pinned_tree_venv_first_on_path(root: Path, tmp_path: Path) -> None:
    tree = tmp_path / "tree"
    (tree / ".venv" / "bin").mkdir(parents=True)
    built = pinned_env.build(root, "n", {"PATH": "/usr/bin"}, tree=tree)
    assert built.env["PATH"].split(os.pathsep) == [str(tree / ".venv" / "bin"), built.env["UV_TOOL_BIN_DIR"], "/usr/bin"]


@pytest.mark.parametrize("var", ["UV_TOOL_BIN_DIR", "XDG_BIN_HOME"])
def test_pinned_installed_tool_found_by_name(root: Path, tmp_path: Path, var: str) -> None:
    # A tool the child installs lands in the pinned UV_TOOL_BIN_DIR; the caller's tool bin is dropped.
    caller_bin = tmp_path / "caller_bin"
    for folder in (caller_bin, root / "n" / "home" / ".local" / "bin"):
        folder.mkdir(parents=True)
        tool = folder / "sometool"
        tool.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        tool.chmod(0o755)
    caller = {"PATH": os.pathsep.join([str(caller_bin), "/usr/bin"]), var: str(caller_bin)}
    built = pinned_env.build(root, "n", caller)
    assert shutil.which("sometool", path=built.env["PATH"]) == str(root / "n" / "home" / ".local" / "bin" / "sometool")
    assert str(caller_bin) not in built.env["PATH"].split(os.pathsep)


def test_pinned_tree_without_venv_refused(root: Path, tmp_path: Path) -> None:
    with pytest.raises(paths.UsageError):
        pinned_env.build(root, "n", {"PATH": "/usr/bin"}, tree=tmp_path)


@pytest.mark.parametrize("name", ["HOME", "AELF_NO_UPDATE_CHECK", "GIT_DIR", "GIT_CONFIG_KEY_0"])
def test_pinned_keep_refuses_pinned_name(root: Path, tmp_path: Path, caller_cwd: Path, name: str) -> None:
    done = _pinned(["env", "--root", str(root), "--keep", name], _caller(tmp_path), caller_cwd)
    assert done.returncode == 2
    assert "--keep" in done.stderr


@pytest.mark.parametrize("name", ["..", ".", "a/b", "", "-x"])
def test_pinned_bad_name_refused(root: Path, tmp_path: Path, caller_cwd: Path, name: str) -> None:
    done = _pinned(["env", "--root", str(root), f"--name={name}"], _caller(tmp_path), caller_cwd)
    assert done.returncode == 2


def test_pinned_run_without_write_starts_no_process(root: Path, tmp_path: Path, caller_cwd: Path) -> None:
    sentinel = tmp_path / "sentinel"
    code = f"open({str(sentinel)!r}, 'w').close()"
    done = _pinned(["run", "--root", str(root), "--", sys.executable, "-c", code], _caller(tmp_path), caller_cwd)
    assert done.returncode == 0, done.stderr
    assert not sentinel.exists()
    assert list(root.iterdir()) == []
    assert sys.executable in done.stdout


def test_pinned_dry_run_is_the_default(root: Path, tmp_path: Path, caller_cwd: Path) -> None:
    sentinel = tmp_path / "sentinel"
    code = f"open({str(sentinel)!r}, 'w').close()"
    done = _pinned(["run", "--root", str(root), "--dry-run", "--", sys.executable, "-c", code], _caller(tmp_path), caller_cwd)
    assert done.returncode == 0, done.stderr
    assert not sentinel.exists()


def test_pinned_child_failure_exits_1(root: Path, tmp_path: Path, caller_cwd: Path) -> None:
    done = _pinned(["run", "--root", str(root), "--write", "--", sys.executable, "-c", "raise SystemExit(3)"], _caller(tmp_path), caller_cwd)
    assert done.returncode == 1
    assert "exited 3" in done.stderr


def test_pinned_root_required(tmp_path: Path, caller_cwd: Path) -> None:
    caller = _caller(tmp_path)
    caller.pop(paths.ROOT_ENV, None)
    done = _pinned(["env"], caller, caller_cwd)
    assert done.returncode == 2


def test_pinned_root_from_environment(root: Path, tmp_path: Path, caller_cwd: Path) -> None:
    done = _pinned(["env", "--json"], _caller(tmp_path, AELF_TOOLS_ROOT=str(root)), caller_cwd)
    assert done.returncode == 0, done.stderr
    shown: dict[str, Any] = json.loads(done.stdout)
    assert shown["env"]["HOME"] == str(root / "default" / "home")
    assert "AELF_TOOLS_ROOT" not in shown["env"]
    assert "AELF_TOOLS_ROOT" not in shown["kept"]


@pytest.mark.parametrize("command", ["env", "env-json", "dry-run", "dry-run-json", "write", "write-json"])
def test_pinned_output_names_but_never_prints_caller_values(
    root: Path, tmp_path: Path, caller_cwd: Path, command: str
) -> None:
    marker = "caller-value-marker-0451"
    args = ["env", "--root", str(root)] if command.startswith("env") else ["run", "--root", str(root)]
    if command.endswith("json"):
        args.append("--json")
    if command.startswith("write"):
        args.append("--write")
    if not command.startswith("env"):
        args += ["--", "true"]
    done = _pinned(args, _caller(tmp_path, SOME_TOKEN=marker), caller_cwd)
    assert done.returncode == 0, done.stderr
    assert marker not in done.stdout
    assert marker not in done.stderr
    if command.endswith("json"):
        # A write run prints its plan on stderr, so the child's stdout stays its own.
        shown = done.stderr.splitlines()[0] if command.startswith("write") else done.stdout
        assert "SOME_TOKEN" in json.loads(shown)["kept"]


def test_pinned_write_prints_the_plan_on_stderr(root: Path, tmp_path: Path, caller_cwd: Path) -> None:
    done = _pinned(["run", "--root", str(root), "--write", "--", sys.executable, "-c", "pass"], _caller(tmp_path), caller_cwd)
    assert done.returncode == 0, done.stderr
    assert done.stdout == ""
    lines = done.stderr.splitlines()
    assert f"HOME={root / 'default' / 'home'}" in lines
    assert f"running: {shlex.join([sys.executable, '-c', 'pass'])}" in lines


@pytest.mark.parametrize("sub", ["home", "work", "home/user", "home/transcripts"])
def test_pinned_symlinked_subfolder_refused(root: Path, tmp_path: Path, caller_cwd: Path, sub: str) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    link = root / "default" / sub
    link.parent.mkdir(parents=True)
    link.symlink_to(outside, target_is_directory=True)
    done = _pinned(["run", "--root", str(root), "--write", "--", sys.executable, "-c", "pass"], _caller(tmp_path), caller_cwd)
    assert done.returncode == 2
    assert "outside the allowed root" in done.stderr
    assert list(outside.iterdir()) == []


@pytest.mark.parametrize("sub", [".gitconfig", "memory.db", ".config", ".codex", ".claude", ".local", ".cache"])
def test_pinned_symlinked_pin_refused(root: Path, tmp_path: Path, caller_cwd: Path, sub: str) -> None:
    # Each pin under the home, file or folder, symlinked out of the root.
    outside = tmp_path / "outside"
    outside.mkdir()
    link = root / "default" / "home" / sub
    link.parent.mkdir(parents=True)
    link.symlink_to(outside / "target")
    done = _pinned(["run", "--root", str(root), "--write", "--", sys.executable, "-c", "pass"], _caller(tmp_path), caller_cwd)
    assert done.returncode == 2, done.stderr
    assert "outside the allowed root" in done.stderr
    assert list(outside.iterdir()) == []


@pytest.mark.parametrize("sub", ["", "home", "home/user", "work"])
def test_pinned_make_folders_refuses_a_later_symlink(root: Path, tmp_path: Path, sub: str) -> None:
    # A symlink planted after build() checked the paths and before the folders exist.
    outside = tmp_path / "outside"
    outside.mkdir()
    built = pinned_env.build(root, "n", {"PATH": "/usr/bin"})
    link = root / "n" / sub
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(outside, target_is_directory=True)
    with pytest.raises(paths.PathRefused):
        pinned_env.make_folders(built)
    assert list(outside.iterdir()) == []


def test_pinned_write_refuses_a_name_in_use(root: Path, tmp_path: Path, caller_cwd: Path) -> None:
    # Another write run holds ROOT/NAME/pinned.lock; a second one must not share its folders.
    (root / "default").mkdir()
    sentinel = tmp_path / "sentinel"
    code = f"open({str(sentinel)!r}, 'w').close()"
    with open(root / "default" / "pinned.lock", "w", encoding="utf-8") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = _pinned(["run", "--root", str(root), "--write", "--", sys.executable, "-c", code], _caller(tmp_path), caller_cwd)
    assert done.returncode == 2, done.stderr
    assert "another pinned run" in done.stderr
    assert not sentinel.exists()
    again = _pinned(["run", "--root", str(root), "--write", "--", sys.executable, "-c", code], _caller(tmp_path), caller_cwd)
    assert again.returncode == 0, again.stderr
    assert sentinel.exists()


def test_pinned_missing_command_exits_1(root: Path, tmp_path: Path, caller_cwd: Path) -> None:
    missing = str(tmp_path / "no-such-command")
    done = _pinned(["run", "--root", str(root), "--write", "--", missing], _caller(tmp_path), caller_cwd)
    assert done.returncode == 1
    assert "could not start the command (FileNotFoundError)" in done.stderr
    assert "Traceback" not in done.stderr


def test_pinned_env_text_lists_the_pins(root: Path, tmp_path: Path, caller_cwd: Path) -> None:
    done = _pinned(["env", "--root", str(root)], _caller(tmp_path), caller_cwd)
    assert done.returncode == 0, done.stderr
    assert f"HOME={root / 'default' / 'home'}" in done.stdout.splitlines()
    assert "AELF_NO_UPDATE_CHECK=1" in done.stdout.splitlines()


# --- drift test against tests/conftest.py --------------------------------

_FIXTURES = ("_sandbox_real_home", "_no_background_labeler")
_CLEARED_TUPLES = ("GIT_LOCATION_VARS", "GIT_CONFIG_CLEARED_VARS")
# conftest clears GIT_CEILING_DIRECTORIES, and `pinned` sets it to the root.
_CLEARED_BUT_SET = frozenset({"GIT_CEILING_DIRECTORIES"})


def _setenv_calls(fixture: ast.FunctionDef) -> dict[str, str | None]:
    """Each `*.setenv("NAME", value)` in a fixture, with the value when it is a string literal."""
    found: dict[str, str | None] = {}
    for call in ast.walk(fixture):
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "setenv"):
            continue
        if not (call.args and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str)):
            continue
        value = call.args[1] if len(call.args) > 1 else None
        found[call.args[0].value] = value.value if isinstance(value, ast.Constant) and isinstance(value.value, str) else None
    return found


def _tuple_names(node: ast.expr | None, name: str) -> set[str]:
    assert isinstance(node, ast.Tuple), name
    names: set[str] = set()
    for elt in node.elts:
        assert isinstance(elt, ast.Constant) and isinstance(elt.value, str), name
        names.add(elt.value)
    return names


def _conftest_pins() -> tuple[dict[str, str | None], set[str]]:
    """Names conftest sets (with the value when it is a string literal) and clears."""
    set_names: dict[str, str | None] = {}
    cleared: set[str] = set()
    seen: set[str] = set()
    for node in ast.walk(ast.parse(_CONFTEST.read_text(encoding="utf-8"))):
        if isinstance(node, ast.FunctionDef) and node.name in _FIXTURES:
            seen.add(node.name)
            set_names.update(_setenv_calls(node))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in _CLEARED_TUPLES:
            cleared |= _tuple_names(node.value, node.target.id)
        elif (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
              and node.targets[0].id in _CLEARED_TUPLES):
            cleared |= _tuple_names(node.value, node.targets[0].id)
    assert seen == set(_FIXTURES), "conftest fixtures renamed; update this test"
    return set_names, cleared


def test_conftest_parser_finds_the_pins() -> None:
    set_names, cleared = _conftest_pins()
    assert {"HOME", "AELFRICE_DB", "AELFRICE_USER_DB", "AELFRICE_TRANSCRIPTS_DIR"} <= set(set_names)
    assert {name: set_names.get(name) for name in KILL_SWITCHES} == KILL_SWITCHES
    assert {"GIT_DIR", "GIT_CONFIG_SYSTEM", "GIT_TEMPLATE_DIR"} <= cleared


@pytest.mark.source_scan
@pytest.mark.parametrize("kill_switches", ["unset", "opposite"])
def test_pinned_matches_conftest(root: Path, tmp_path: Path, caller_cwd: Path, kill_switches: str) -> None:
    set_names, cleared = _conftest_pins()
    caller = _caller(tmp_path, kill_switches, **{name: "decoy" for name in cleared})
    done = _pinned(["env", "--root", str(root), "--json"], caller, caller_cwd)
    assert done.returncode == 0, done.stderr
    shown: dict[str, Any] = json.loads(done.stdout)
    child: dict[str, str] = shown["env"]
    kept: list[str] = shown["kept"]
    for name, literal in sorted(set_names.items()):
        assert name in child, f"conftest sets {name}; pinned leaves it unset"
        if literal is not None:
            assert child[name] == literal, f"conftest sets {name}={literal}; pinned gives {child[name]}"
    for name in sorted(cleared - _CLEARED_BUT_SET):
        assert name not in child and name not in kept, f"conftest clears {name}; pinned keeps it"
    assert child["GIT_CEILING_DIRECTORIES"] == str(root)
