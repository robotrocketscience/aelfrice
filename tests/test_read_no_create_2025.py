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
        self.user_store = root / "user" / "memory.db"
        exports = {
            "HOME": self.home,
            "USERPROFILE": self.home,
            "XDG_CONFIG_HOME": root / "xdg",
            "XDG_CACHE_HOME": root / "cache",
            "AELFRICE_USER_DB": self.user_store,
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
    """With the folder there, a plain open would create the file."""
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


# Runs the CLI with the store at argv[1] changed while a reporting command
# opens it. The store open is wrapped, so each change is keyed to what the
# open does, not to how often anything is called. argv[2] is the change:
#   file   the store file and its sidecars go before the writable open
#   rmdir  the store's folder goes before the writable open
#   back   the folder goes before the writable open, and a writer puts
#          the store back as soon as an open of it fails
#   flap   the writable open is refused for lack of write access, and the
#          folder goes before the read-only open
#   shrink the store is cut to 0 bytes as the writable open is refused
#          for lack of write access
_RACE = """\
import shutil, sqlite3, sys
from pathlib import Path
from aelfrice import cli, db_paths
store, mode = Path(sys.argv[1]), sys.argv[2]
real_open = db_paths.MemoryStore
def racy_open(path, *args, **kwargs):
    if Path(path) != store:
        return real_open(path, *args, **kwargs)
    read_only = kwargs.get("read_only", False)
    if not read_only:
        if mode == "file":
            for suffix in ("", "-wal", "-shm"):
                Path(f"{store}{suffix}").unlink(missing_ok=True)
        elif mode in ("rmdir", "back"):
            shutil.rmtree(store.parent)
        elif mode in ("flap", "shrink"):
            if mode == "shrink":
                for suffix in ("-wal", "-shm"):
                    Path(f"{store}{suffix}").unlink(missing_ok=True)
                store.write_bytes(b"")
            raise sqlite3.OperationalError("attempt to write a readonly database")
    elif mode == "flap":
        shutil.rmtree(store.parent)
    try:
        return real_open(path, *args, **kwargs)
    except sqlite3.DatabaseError:
        if mode == "back" and not store.exists():
            store.parent.mkdir(exist_ok=True)
            real_open(str(store)).close()
        raise
db_paths.MemoryStore = racy_open
sys.exit(cli.main(sys.argv[3:]))
"""


def _race(
    sandbox: Sandbox, mode: str, argv: tuple[str, ...], *, store: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    target = sandbox.store if store is None else store
    target.parent.mkdir(parents=True)
    MemoryStore(str(target)).close()
    return sandbox.run("-c", _RACE, str(target), mode, *argv)


@pytest.mark.parametrize("mode", ["file", "rmdir", "flap"])
@pytest.mark.parametrize("case", _READ_COMMANDS, ids=_command_id)
def test_a_store_deleted_during_the_open_reads_as_missing(
    sandbox: Sandbox, case: tuple[tuple[str, ...], int], mode: str,
) -> None:
    argv, expected_rc = case
    proc = _race(sandbox, mode, argv)
    assert proc.returncode == expected_rc, proc.stdout + proc.stderr
    assert "Traceback" not in proc.stderr, proc.stderr
    assert "cannot open the store" not in proc.stderr, proc.stderr
    assert f"{_NO_STORE} {sandbox.store}" in proc.stdout + proc.stderr
    assert not sandbox.store.exists()
    if mode == "file":
        assert list(sandbox.store.parent.iterdir()) == []
    else:
        assert not sandbox.store.parent.exists()


@pytest.mark.parametrize("case", _READ_COMMANDS, ids=_command_id)
def test_a_store_emptied_during_the_open_reads_as_no_store(
    sandbox: Sandbox, case: tuple[tuple[str, ...], int],
) -> None:
    argv, expected_rc = case
    proc = _race(sandbox, "shrink", argv)
    assert proc.returncode == expected_rc, proc.stdout + proc.stderr
    assert "Traceback" not in proc.stderr, proc.stderr
    assert f"{_NO_STORE} {sandbox.store}" in proc.stdout + proc.stderr
    assert sandbox.store.stat().st_size == 0


@pytest.mark.parametrize("case", _READ_COMMANDS, ids=_command_id)
def test_a_store_put_back_after_a_failed_open_is_read(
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


_USER_STORE_WARNING = "cannot read the user lock store"


def test_locked_reads_an_empty_user_store_as_none(sandbox: Sandbox) -> None:
    """A 0-byte user store holds no locks, and `locked` writes none into it."""
    sandbox.user_store.parent.mkdir(parents=True)
    sandbox.user_store.write_bytes(b"")
    proc = sandbox.aelf("locked", "--json")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert json.loads(proc.stdout) == []
    assert _USER_STORE_WARNING not in proc.stderr, proc.stderr
    assert sandbox.user_store.stat().st_size == 0
    assert sorted(f.name for f in sandbox.user_store.parent.iterdir()) == ["memory.db"]


@pytest.mark.parametrize("mode", ["file", "rmdir", "flap"])
def test_locked_never_recreates_a_user_store_deleted_during_the_open(
    sandbox: Sandbox, mode: str,
) -> None:
    proc = _race(sandbox, mode, ("locked", "--json"), store=sandbox.user_store)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Traceback" not in proc.stderr, proc.stderr
    assert json.loads(proc.stdout) == []
    assert _USER_STORE_WARNING not in proc.stderr, proc.stderr
    assert not sandbox.user_store.exists()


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


_NOT_A_DATABASE = b"these bytes are not an SQLite database\n"


@pytest.mark.parametrize("case", _READ_COMMANDS, ids=_command_id)
def test_a_non_database_store_file_is_one_line(
    sandbox: Sandbox, case: tuple[tuple[str, ...], int],
) -> None:
    """A file that holds no SQLite database is a store that can't be opened.

    docs/user/COMMANDS.md promises one line, `cannot open the store at
    <path>: <reason>`, and exit 1 for a store that is there but won't
    open, and the reporting command leaves the file as it found it.
    """
    argv, _ = case
    sandbox.store.parent.mkdir(parents=True)
    sandbox.store.write_bytes(_NOT_A_DATABASE)
    proc = sandbox.aelf(*argv)
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "Traceback" not in proc.stderr, proc.stderr
    lines = [ln for ln in proc.stderr.splitlines() if ln.strip()]
    assert len(lines) == 1, proc.stderr
    prefix = f"aelf {argv[0]}: cannot open the store at {sandbox.store}: "
    assert lines[0].startswith(prefix), proc.stderr
    assert sandbox.store.read_bytes() == _NOT_A_DATABASE


# Files shorter than the 16-byte SQLite header. SQLite opens a 1-byte
# file as an empty database and writes a store into it, so the check
# can't be left to the open; the 15-byte one is the header without its
# closing NUL.
_SHORT_NON_DATABASES = (b"\n", b"x", b"xy", b"SQLite format 3")


def _payload_id(payload: bytes) -> str:
    return f"{len(payload)}B-{payload[:4].hex()}"


@pytest.mark.parametrize("payload", _SHORT_NON_DATABASES, ids=_payload_id)
@pytest.mark.parametrize("case", _READ_COMMANDS, ids=_command_id)
def test_a_short_non_database_store_file_is_one_line(
    sandbox: Sandbox, case: tuple[tuple[str, ...], int], payload: bytes,
) -> None:
    """A non-empty file too short to hold a database gets the same line."""
    argv, _ = case
    sandbox.store.parent.mkdir(parents=True)
    sandbox.store.write_bytes(payload)
    proc = sandbox.aelf(*argv)
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "Traceback" not in proc.stderr, proc.stderr
    lines = [ln for ln in proc.stderr.splitlines() if ln.strip()]
    assert lines == [
        f"aelf {argv[0]}: cannot open the store at {sandbox.store}: "
        "file is not a database",
    ], proc.stderr
    assert sandbox.store.read_bytes() == payload
    assert sorted(f.name for f in sandbox.store.parent.iterdir()) == [sandbox.store.name]


_USER_STORE_READERS: tuple[tuple[tuple[str, ...], int, str, str], ...] = (
    # argv, exit, the warning's prefix, and its end after the reason.
    (("locked",), 0, "aelf locked", "; listing repository locks only."),
    (("locked", "--json"), 0, "aelf locked", "; listing repository locks only."),
    (("show", "deadbeef"), 1, "aelf", ""),
    (("core",), 0, "aelfrice", "; listing repository locks only."),
    (("search", "needle"), 0, "aelfrice", "; injecting repository locks only."),
    (("unlock", "--user", "deadbeef"), 1, "aelf unlock", "; nothing was unlocked."),
    (("delete", "--user", "deadbeef", "--yes"), 1, "aelf delete", "; nothing was deleted."),
    (("retire", "--user", "deadbeef"), 1, "aelf retire", "; nothing was retired."),
    (("restore", "--user", "deadbeef"), 1, "aelf restore", "; nothing was restored."),
)


@pytest.mark.parametrize(
    "payload", (_NOT_A_DATABASE, *_SHORT_NON_DATABASES), ids=_payload_id,
)
@pytest.mark.parametrize(
    "case", _USER_STORE_READERS, ids=lambda c: " ".join(c[0]),
)
def test_a_non_database_user_store_is_one_warning(
    sandbox: Sandbox, case: tuple[tuple[str, ...], int, str, str], payload: bytes,
) -> None:
    """Any non-empty user store file that holds no database reads the same.

    Each command prints the line it prints for a 39-byte one, exits as it
    does there, and leaves the file as it found it.
    """
    argv, expected_rc, prefix, tail = case
    sandbox.store.parent.mkdir(parents=True)
    MemoryStore(str(sandbox.store)).close()
    sandbox.user_store.parent.mkdir(parents=True)
    sandbox.user_store.write_bytes(payload)
    proc = sandbox.aelf(*argv)
    assert proc.returncode == expected_rc, proc.stdout + proc.stderr
    assert "Traceback" not in proc.stderr, proc.stderr
    warning = (
        f"{prefix}: cannot read the user lock store at {sandbox.user_store}: "
        f"file is not a database{tail}"
    )
    lines = [ln for ln in proc.stderr.splitlines() if ln.strip()]
    assert [ln for ln in lines if _USER_STORE_WARNING in ln] == [warning], proc.stderr
    assert sandbox.user_store.read_bytes() == payload
    assert sorted(f.name for f in sandbox.user_store.parent.iterdir()) == ["memory.db"]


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
