"""CLI subprocess tests for #2054 and #2082 store-open and user-store edge cases.

Every command runs as a child process inside the `Sandbox` from
`tests.test_read_no_create_2025`, with `HOME`, `USERPROFILE`, `AELFRICE_DB`,
and `AELFRICE_USER_DB` pinned inside `tmp_path`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from aelfrice.store import MemoryStore
from tests.test_read_no_create_2025 import Sandbox

pytestmark = [
    pytest.mark.timeout(240),
    pytest.mark.skipif(
        sys.platform == "win32", reason="the launcher is a bash script",
    ),
]

_NO_STORE = "no store exists at"
_USER_STORE_WARNING = "cannot read the user lock store"

# Every reporting / read-only command in #2054 and #2082 outside #2025's
# original nine: (argv, expected empty-store returncode).
_EXTRA_REPORT_COMMANDS: tuple[tuple[tuple[str, ...], int], ...] = (
    (("reason", "needle"), 0),
    (("wonder",), 0),
    (("wonder", "needle"), 0),
    (("wonder", "--gc", "--gc-dry-run"), 0),
    (("doctor",), 0),
    (("doctor", "hooks"), 0),
    (("doctor", "graph"), 0),
    (("health",), 0),
    (("health", "--json"), 0),
    (("regime",), 0),
    (("session-delta", "--id", "s-2054"), 0),
    (("sweep-feedback",), 0),
    (("audit-claude-memory",), 0),
    (("export-canvas", "needle"), 0),
    (("category", "list"), 0),
    (("category", "show", "missing-cat"), 1),
    (("review",), 0),
)

# Commands named in #2082 item 1 plus the #2054 sweep that must reject a
# 1-byte non-database file with `cannot open the store at <path>: file is
# not a database`, exit 1, and leave the file byte-identical.
_ONE_BYTE_REJECT_COMMANDS: tuple[tuple[str, ...], ...] = (
    ("reason", "needle"),
    ("wonder",),
    ("wonder", "needle"),
    ("doctor",),
    ("doctor", "hooks"),
    ("doctor", "graph"),
    ("health",),
    ("review",),
    ("audit-claude-memory",),
    ("regime",),
    ("session-delta", "--id", "s-2082"),
    ("sweep-feedback",),
    ("export-canvas", "needle"),
    ("category", "list"),
)


@pytest.fixture(params=["env", "marker"])
def sandbox(request: pytest.FixtureRequest, tmp_path: Path) -> Sandbox:
    return Sandbox(tmp_path, marker=request.param == "marker")


def _cmd_id(case: tuple[tuple[str, ...], int]) -> str:
    return " ".join(case[0])


@pytest.mark.parametrize("case", _EXTRA_REPORT_COMMANDS, ids=_cmd_id)
def test_reporting_command_creates_no_store_or_folder(
    sandbox: Sandbox, case: tuple[tuple[str, ...], int],
) -> None:
    """#2054: reporting commands outside #2025 create neither file nor folder."""
    argv, expected_rc = case
    assert not sandbox.store.parent.exists()
    proc = sandbox.aelf(*argv)
    assert proc.returncode == expected_rc, proc.stdout + proc.stderr
    assert "Traceback" not in proc.stderr, proc.stderr
    said = proc.stdout + proc.stderr
    assert f"{_NO_STORE} {sandbox.store}" in said, said
    assert sandbox.rule in said, said
    assert not sandbox.store.exists()
    assert not sandbox.store.parent.exists(), sorted(
        p.name for p in sandbox.store.parent.iterdir()
    )


def test_health_json_missing_store_emits_valid_json(sandbox: Sandbox) -> None:
    proc = sandbox.aelf("health", "--json")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["audit"]["failed"] is False
    assert f"{_NO_STORE} {sandbox.store}" in proc.stderr
    assert not sandbox.store.parent.exists()


def test_search_json_missing_store_stays_empty_array(sandbox: Sandbox) -> None:
    proc = sandbox.aelf("search", "needle", "--json")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert json.loads(proc.stdout) == []
    assert f"{_NO_STORE} {sandbox.store}" in proc.stderr
    assert not sandbox.store.parent.exists()


def test_lock_user_against_missing_repo_store_leaves_no_repo_folder(
    sandbox: Sandbox,
) -> None:
    """#2054 AC2: `lock --user` writes nothing under the repository store's folder."""
    assert not sandbox.store.parent.exists()
    proc = sandbox.aelf("lock", "--user", "user scope rule without repo folder")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert not sandbox.store.exists()
    assert not sandbox.store.parent.exists(), sorted(
        p.name for p in sandbox.store.parent.iterdir()
    )
    assert sandbox.user_store.is_file()
    user_feed = sandbox.user_store.parent / "feed.jsonl"
    assert user_feed.is_file()
    rows = [json.loads(line) for line in user_feed.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(
        r.get("event") == "belief.locked" and r.get("scope") == "user"
        for r in rows
    ), rows


def test_onboard_is_a_writer_and_creates_store_even_when_empty(
    sandbox: Sandbox,
) -> None:
    """#2054: `aelf onboard <path>` is classified as a writer and creates the store."""
    empty_dir = sandbox.root / "empty_proj"
    empty_dir.mkdir()
    proc = sandbox.aelf("onboard", str(empty_dir))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert sandbox.store.is_file()


@pytest.mark.parametrize("payload", [b"\n", b"x"], ids=["1B-nl", "1B-x"])
@pytest.mark.parametrize("argv", _ONE_BYTE_REJECT_COMMANDS, ids=" ".join)
def test_one_byte_store_is_not_overwritten(
    sandbox: Sandbox, argv: tuple[str, ...], payload: bytes,
) -> None:
    """#2082 item 1: none of the six+ commands overwrite a 1-byte store file."""
    sandbox.store.parent.mkdir(parents=True)
    sandbox.store.write_bytes(payload)
    proc = sandbox.aelf(*argv)
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "Traceback" not in proc.stderr, proc.stderr
    expected = (
        f"aelf {argv[0]}: cannot open the store at {sandbox.store}: "
        "file is not a database"
    )
    err_lines = [ln for ln in proc.stderr.splitlines() if ln.strip()]
    assert expected in err_lines, proc.stderr
    assert sandbox.store.read_bytes() == payload
    assert sorted(f.name for f in sandbox.store.parent.iterdir()) == [sandbox.store.name]


def test_review_apply_also_refuses_one_byte_store(sandbox: Sandbox) -> None:
    """Writer mode of `review` also refuses to overwrite a 1-byte store."""
    review_md = sandbox.root / "review.md"
    review_md.write_text("## aelfrice review\n", encoding="utf-8")
    sandbox.store.parent.mkdir(parents=True)
    sandbox.store.write_bytes(b"\n")
    proc = sandbox.aelf("review", "--apply", "--out", str(review_md))
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert (
        f"aelf review: cannot open the store at {sandbox.store}: "
        "file is not a database"
    ) in proc.stderr
    assert sandbox.store.read_bytes() == b"\n"


@pytest.mark.parametrize(
    ("argv", "expected_rc"),
    [
        (("locked",), 0),
        (("search", "needle"), 0),
        (("core",), 0),
        (("show", "deadbeef"), 1),
    ],
    ids=lambda x: x[0] if isinstance(x, tuple) else str(x),
)
def test_zero_byte_user_store_gives_no_migration_warning(
    sandbox: Sandbox, argv: tuple[str, ...], expected_rc: int,
) -> None:
    """#2082 item 2: `search`, `core`, and `show` treat a 0-byte user store as empty."""
    sandbox.store.parent.mkdir(parents=True)
    MemoryStore(str(sandbox.store)).close()
    sandbox.user_store.parent.mkdir(parents=True)
    sandbox.user_store.write_bytes(b"")
    proc = sandbox.aelf(*argv)
    assert proc.returncode == expected_rc, proc.stdout + proc.stderr
    assert "Traceback" not in proc.stderr, proc.stderr
    assert _USER_STORE_WARNING not in proc.stderr, proc.stderr
    assert "needs a migration" not in proc.stderr, proc.stderr
    assert sandbox.user_store.stat().st_size == 0
    assert sorted(f.name for f in sandbox.user_store.parent.iterdir()) == [sandbox.user_store.name]
