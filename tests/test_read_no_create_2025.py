"""#2025: a reporting command never creates a store.

Every command that opens through `open_store_for_read()` is run against a
store path that holds no database, through the shipped `aelf` entry
point in a child process. Each run must say that no store exists at the
selected path, read that store as empty, and leave neither the file nor
its folder behind. Each exits as it would on an existing empty store: 0,
except `show` of an unknown id (1) and `graph` with no anchor (2). The path is selected two
ways: by `AELFRICE_DB`, and by a `[store]` marker in `.aelfrice.toml`
with `AELFRICE_DB` unset.

Reading the store as empty keeps the user store in reach: `locked` and
`show` still find a user lock. The writing paths are pinned beside them:
`aelf lock` and the UserPromptSubmit hook still create the store on
first write.

The child's environment is written into a launcher script rather than
inherited, so every path it can reach (`HOME`, the stores, the logs) is
an absolute path under `tmp_path`, and nothing the suite pins leaks in.
"""
from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from aelfrice.config_discovery import CONFIG_FILENAME
from aelfrice.models import BELIEF_FACTUAL, LOCK_NONE, Belief
from aelfrice.store import MemoryStore

pytestmark = [
    # Each case starts one or more interpreters that import the CLI.
    pytest.mark.timeout(240),
    pytest.mark.skipif(
        sys.platform == "win32", reason="the launcher is a bash script",
    ),
]

_SUBPROCESS_TIMEOUT_S = 90

_CLI = "import sys; from aelfrice.cli import main; sys.exit(main(sys.argv[1:]))"

# Every command routed through `open_store_for_read()`, with the
# arguments it needs to reach the open and the exit it gives on an
# existing empty store.
_READ_COMMANDS: tuple[tuple[tuple[str, ...], int], ...] = (
    (("status",), 0),
    (("locked",), 0),
    (("locked", "--json"), 0),
    (("search", "needle"), 0),
    (("search", "needle", "--json"), 0),
    (("show", "deadbeef"), 1),
    (("core",), 0),
    (("graph", "needle"), 2),
    (("stale",), 0),
    (("speculative",), 0),
    (("introspect",), 0),
)

_NO_STORE = "no store exists at"

# Routed commands that open the store on every run, for the cases that
# set the store up before the run.
_STORE_READERS = (("status",), ("search", "needle"), ("locked",))


class Sandbox:
    """One temp tree, a launcher script, and the store it selects."""

    def __init__(self, root: Path, *, marker: bool) -> None:
        self.root = root
        self.work = root / "work"
        self.home = root / "home"
        for d in (self.work, self.home, root / "xdg", root / "transcripts"):
            d.mkdir(parents=True)
        (self.home / ".gitconfig").write_text("", encoding="utf-8")
        exports = {
            "HOME": self.home,
            "USERPROFILE": self.home,
            "XDG_CONFIG_HOME": root / "xdg",
            "XDG_CACHE_HOME": root / "cache",
            "AELFRICE_USER_DB": root / "user" / "memory.db",
            "AELFRICE_TRANSCRIPTS_DIR": root / "transcripts",
            "AELFRICE_KNOWLEDGE_DEPS": root / "knowledge_deps.json",
            "AELFRICE_MCP_CONFIG": root / "mcp.json",
            "GIT_CONFIG_GLOBAL": self.home / ".gitconfig",
        }
        # The feed, hook-audit, and rebuild logs stay at their default
        # (on, beside the store), so a log write that made the store's
        # folder would fail the read cases.
        flags = {
            "AELFRICE_NO_AUTO_INSTALL": "1",
            "AELF_NO_UPDATE_CHECK": "1",
            "AELF_NO_SIDECAR_WARM": "1",
            "AELF_NO_GIT_HOOK_INSTALL": "1",
            "AELFRICE_CORE_GATE_BACKGROUND": "0",
            "GIT_CONFIG_NOSYSTEM": "1",
        }
        if marker:
            (self.work / CONFIG_FILENAME).write_text(
                '[store]\npath = "mem"\n', encoding="utf-8",
            )
            self.store = self.work / "mem" / "memory.db"
            self.rule = "marker"
        else:
            self.store = root / "store" / "memory.db"
            exports["AELFRICE_DB"] = self.store
            self.rule = "AELFRICE_DB"
        for path in exports.values():
            assert path.is_absolute(), path
        lines = ["#!/usr/bin/env bash", "set -eu"]
        lines += [f"export {k}={shlex.quote(str(v))}" for k, v in exports.items()]
        lines += [f"export {k}={shlex.quote(v)}" for k, v in flags.items()]
        lines += [
            f"cd {shlex.quote(str(self.work))}",
            f'exec {shlex.quote(sys.executable)} "$@"',
        ]
        self.launcher = root / "run.sh"
        self.launcher.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def run(self, *argv: str, stdin: str | None = None) -> subprocess.CompletedProcess[str]:
        # Only PATH is inherited; the launcher sets everything else.
        return subprocess.run(
            ["bash", str(self.launcher), *argv],
            input=stdin,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env={"PATH": os.environ.get("PATH", "")},
            timeout=_SUBPROCESS_TIMEOUT_S,
            check=False,
        )

    def aelf(self, *args: str) -> subprocess.CompletedProcess[str]:
        return self.run("-c", _CLI, *args)


@pytest.fixture(params=["env", "marker"])
def sandbox(request: pytest.FixtureRequest, tmp_path: Path) -> Sandbox:
    return Sandbox(tmp_path, marker=request.param == "marker")


def _command_id(case: tuple[tuple[str, ...], int]) -> str:
    return " ".join(case[0])


@pytest.mark.parametrize("case", _READ_COMMANDS, ids=_command_id)
def test_read_command_creates_no_store(
    sandbox: Sandbox, case: tuple[tuple[str, ...], int],
) -> None:
    argv, expected_rc = case
    assert not sandbox.store.parent.exists()
    proc = sandbox.aelf(*argv)
    assert proc.returncode == expected_rc, proc.stdout + proc.stderr
    # `show`'s exit 1 is "not found", which a traceback would also give.
    assert "Traceback" not in proc.stderr, proc.stderr
    said = proc.stdout + proc.stderr
    assert f"{_NO_STORE} {sandbox.store}" in said, said
    assert sandbox.rule in said, said
    assert not sandbox.store.exists()
    assert not sandbox.store.parent.exists(), sorted(
        p.name for p in sandbox.store.parent.iterdir()
    )


@pytest.mark.parametrize("argv", _STORE_READERS, ids=" ".join)
def test_an_empty_store_folder_gets_no_store(
    sandbox: Sandbox, argv: tuple[str, ...],
) -> None:
    """With the folder there, only the check stops the open creating a file."""
    sandbox.store.parent.mkdir(parents=True)
    proc = sandbox.aelf(*argv)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert f"{_NO_STORE} {sandbox.store}" in proc.stdout + proc.stderr
    assert list(sandbox.store.parent.iterdir()) == []


@pytest.mark.parametrize("case", _READ_COMMANDS, ids=_command_id)
def test_an_empty_store_file_reads_as_no_store(
    sandbox: Sandbox, case: tuple[tuple[str, ...], int],
) -> None:
    """A 0-byte file holds no store, and a reporting command writes none."""
    argv, expected_rc = case
    sandbox.store.parent.mkdir(parents=True)
    sandbox.store.write_bytes(b"")
    proc = sandbox.aelf(*argv)
    assert proc.returncode == expected_rc, proc.stdout + proc.stderr
    assert "Traceback" not in proc.stderr, proc.stderr
    assert f"{_NO_STORE} {sandbox.store}" in proc.stdout + proc.stderr
    assert sandbox.store.stat().st_size == 0
    assert sorted(f.name for f in sandbox.store.parent.iterdir()) == [sandbox.store.name]


def test_status_reports_the_store_and_its_rule(sandbox: Sandbox) -> None:
    proc = sandbox.aelf("status")
    assert proc.returncode == 0, proc.stderr
    lines = proc.stdout.splitlines()
    assert f"store:             {sandbox.store}" in lines, proc.stdout
    assert any(
        ln.startswith("store rule:") and sandbox.rule in ln for ln in lines
    ), proc.stdout
    # No counts: they would describe a store that is not there.
    assert not any(ln.startswith("beliefs:") for ln in lines), proc.stdout


def test_locked_json_stays_json(sandbox: Sandbox) -> None:
    proc = sandbox.aelf("locked", "--json")
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == []
    assert _NO_STORE in proc.stderr


def _user_lock(sandbox: Sandbox, text: str) -> str:
    """Lock `text` in the user store and return its id.

    `lock --user` writes its feed row beside the repository store, which
    makes that store's folder. That write path is not under test here,
    so the folder is removed before the read that follows.
    """
    lock = sandbox.aelf("lock", "--user", text)
    assert lock.returncode == 0, lock.stdout + lock.stderr
    ids = [ln.split(":", 1)[1].strip() for ln in lock.stdout.splitlines()
           if ln.startswith("locked:")]
    assert len(ids) == 1, lock.stdout
    shutil.rmtree(sandbox.store.parent, ignore_errors=True)
    return ids[0]


def test_locked_still_lists_user_locks(sandbox: Sandbox) -> None:
    _user_lock(sandbox, "user scope rule for 2025")
    proc = sandbox.aelf("locked", "--json")
    assert proc.returncode == 0, proc.stderr
    rows = json.loads(proc.stdout)
    assert [(r["scope"], r["content"]) for r in rows] == [
        ("user", "user scope rule for 2025"),
    ]
    assert _NO_STORE in proc.stderr
    assert not sandbox.store.parent.exists()


def test_show_still_finds_a_user_lock(sandbox: Sandbox) -> None:
    bid = _user_lock(sandbox, "user scope rule shown for 2025")
    proc = sandbox.aelf("show", bid)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert f"belief: {bid}" in proc.stdout.splitlines(), proc.stdout
    assert "user scope rule shown for 2025" in proc.stdout
    assert _NO_STORE in proc.stderr
    assert not sandbox.store.parent.exists()


def test_search_still_returns_a_peer_hit(sandbox: Sandbox) -> None:
    """A federated peer is read even when the repository store is missing."""
    peer = sandbox.root / "peer" / "memory.db"
    peer.parent.mkdir()
    store = MemoryStore(str(peer))
    try:
        store.insert_belief(Belief(
            id="peer2025belief", content="the cat sat on the mat",
            content_hash="peer2025belief-hash", alpha=1.0, beta=1.0,
            type=BELIEF_FACTUAL, lock_level=LOCK_NONE, locked_at=None,
            created_at="2026-11-26T00:00:00+00:00", last_retrieved_at=None,
            scope="global",
        ))
    finally:
        store.close()
    deps = {"version": 1, "deps": [{"name": "peerA", "path": str(peer)}]}
    (sandbox.root / "knowledge_deps.json").write_text(
        json.dumps(deps), encoding="utf-8",
    )
    proc = sandbox.aelf("search", "cat mat")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "[scope:peerA]" in proc.stdout, proc.stdout
    assert "peer2025belief" in proc.stdout, proc.stdout
    assert _NO_STORE in proc.stderr, proc.stderr
    assert not sandbox.store.parent.exists()


# Runs the CLI with the store changed after the presence check passes
# and before the open, the window a concurrent delete or write hits.
# argv[2] is what happens there: "file" removes the store file and its
# sidecars, "rmdir" removes its folder, and "back" removes the folder,
# then has a writer put the store back as the open rechecks for it.
_RACE = """\
import shutil, sys
from pathlib import Path
from aelfrice import cli, db_paths
from aelfrice.store import MemoryStore
store, mode = Path(sys.argv[1]), sys.argv[2]
real_identity = db_paths.store_identity
real_size = db_paths.store_file_size
checks = []
def racy_identity(selection):
    ident = real_identity(selection)
    if mode == "file":
        for suffix in ("", "-wal", "-shm"):
            Path(f"{store}{suffix}").unlink(missing_ok=True)
    else:
        shutil.rmtree(store.parent)
    return ident
def racy_size(path):
    if Path(path) == store:
        checks.append(path)
        if mode == "back" and len(checks) == 2:
            store.parent.mkdir()
            MemoryStore(str(store)).close()
    return real_size(path)
db_paths.store_identity = racy_identity
db_paths.store_file_size = racy_size
sys.exit(cli.main(sys.argv[3:]))
"""


def _race(
    sandbox: Sandbox, mode: str, argv: tuple[str, ...],
) -> subprocess.CompletedProcess[str]:
    sandbox.store.parent.mkdir(parents=True)
    MemoryStore(str(sandbox.store)).close()
    return sandbox.run("-c", _RACE, str(sandbox.store), mode, *argv)


@pytest.mark.parametrize("mode", ["file", "rmdir"])
@pytest.mark.parametrize("case", _READ_COMMANDS, ids=_command_id)
def test_a_store_deleted_before_the_open_reads_as_missing(
    sandbox: Sandbox, case: tuple[tuple[str, ...], int], mode: str,
) -> None:
    argv, expected_rc = case
    proc = _race(sandbox, mode, argv)
    assert proc.returncode == expected_rc, proc.stdout + proc.stderr
    assert "Traceback" not in proc.stderr, proc.stderr
    assert f"{_NO_STORE} {sandbox.store}" in proc.stdout + proc.stderr
    assert not sandbox.store.exists()
    if mode == "file":
        assert list(sandbox.store.parent.iterdir()) == []
    else:
        assert not sandbox.store.parent.exists()


@pytest.mark.parametrize("case", _READ_COMMANDS, ids=_command_id)
def test_a_store_put_back_before_the_recheck_is_read(
    sandbox: Sandbox, case: tuple[tuple[str, ...], int],
) -> None:
    argv, expected_rc = case
    proc = _race(sandbox, "back", argv)
    assert proc.returncode == expected_rc, proc.stdout + proc.stderr
    # `show`'s exit 1 is "not found", which the open error would also give.
    assert "Traceback" not in proc.stderr, proc.stderr
    assert "cannot open the store" not in proc.stderr, proc.stderr
    assert _NO_STORE not in proc.stdout + proc.stderr
    assert sandbox.store.is_file()


@pytest.mark.skipif(
    getattr(os, "geteuid", lambda: -1)() == 0,
    reason="root opens a file whatever its mode",
)
@pytest.mark.parametrize("argv", _STORE_READERS, ids=" ".join)
def test_an_unopenable_store_is_one_line(
    sandbox: Sandbox, argv: tuple[str, ...],
) -> None:
    sandbox.store.parent.mkdir(parents=True)
    MemoryStore(str(sandbox.store)).close()
    sandbox.store.chmod(0)
    try:
        proc = sandbox.aelf(*argv)
    finally:
        sandbox.store.chmod(0o644)
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "Traceback" not in proc.stderr, proc.stderr
    prefix = f"aelf {argv[0]}: cannot open the store at {sandbox.store}: "
    assert any(ln.startswith(prefix) for ln in proc.stderr.splitlines()), proc.stderr


def test_lock_still_creates_the_store(sandbox: Sandbox) -> None:
    proc = sandbox.aelf("lock", "repo scope rule for 2025")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert sandbox.store.is_file()
    listed = sandbox.aelf("locked", "--json")
    assert listed.returncode == 0, listed.stderr
    assert [r["content"] for r in json.loads(listed.stdout)] == [
        "repo scope rule for 2025",
    ]


def test_capture_hook_still_creates_the_store(sandbox: Sandbox) -> None:
    payload = json.dumps({
        "hook_event_name": "UserPromptSubmit",
        "prompt": "remember that the build uses uv",
        "cwd": str(sandbox.work),
        "session_id": "s-2025",
    })
    proc = sandbox.run("-m", "aelfrice.hook", stdin=payload)
    assert proc.returncode == 0, proc.stderr
    assert sandbox.store.is_file()


@pytest.mark.skipif(
    getattr(os, "geteuid", lambda: -1)() == 0,
    reason="root reads a folder whatever its mode",
)
@pytest.mark.parametrize("argv", [("status",), ("search", "needle")])
def test_an_unsearchable_store_folder_is_one_line(
    sandbox: Sandbox, argv: tuple[str, ...],
) -> None:
    """A path that can't be checked is reported, not traced back."""
    folder = sandbox.store.parent
    folder.mkdir(parents=True)
    folder.chmod(0)
    try:
        proc = sandbox.aelf(*argv)
    finally:
        folder.chmod(0o755)
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "Traceback" not in proc.stderr, proc.stderr
    assert f"cannot check for a store at {sandbox.store}" in proc.stderr, proc.stderr
    assert list(folder.iterdir()) == []
