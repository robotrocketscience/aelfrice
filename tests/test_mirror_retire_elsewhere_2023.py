"""An edit to one fact file never retires a version another file holds (#2023).

Case: b.md is written, its first version is locked, and b.md is edited, so
b.md holds two active beliefs (the locked first version and its current
one). a.md, a different fact file with its own `name:`, is then written with
b.md's current body and edited. a.md's edit may retire a.md's own earlier
version only while no other file still holds it; b.md still holds it, so it
stays active. Three live copies are correct: the locked version, b.md's
current one, and a.md's current one.

Every step drives the shipped console scripts (`aelf-claude-memory-mirror`,
`aelf`) as child processes on a temp store. A driver script file pins HOME,
USERPROFILE, and the AELFRICE_* paths to absolute temp paths, so no child can
reach a real store. The assertions read the temp store with sqlite3.
"""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from aelfrice.claude_memory import encode_project_path

# Each test spawns several console scripts; the suite's base timeout is
# sized for unit tests (#1307).
pytestmark = pytest.mark.timeout(180)

_DRIVER = '''\
import os, subprocess, sys
home, db, user_db, transcripts = sys.argv[1:5]
for v in (home, db, user_db, transcripts):
    if not v or not os.path.isabs(v):
        sys.exit("refusing: non-absolute pinned path")
os.environ.update(
    HOME=home, USERPROFILE=home, AELFRICE_DB=db, AELFRICE_USER_DB=user_db,
    AELFRICE_TRANSCRIPTS_DIR=transcripts, AELFRICE_MIRROR_CLAUDE_MEMORY="1",
)
sys.exit(subprocess.run(sys.argv[5:], timeout=120).returncode)
'''

V1 = "The quokka ledger is reconciled nightly by the audit job."
V2 = "The quokka ledger is reconciled hourly by the audit job."
V3 = "The quokka ledger is reconciled weekly by the audit job."


def _frontmatter(name: str) -> str:
    return (
        f"---\nname: {name}\ndescription: ledger\n"
        "metadata:\n  type: project\n---\n\n"
    )


def _script(name: str) -> str:
    scripts_dir = Path(sys.executable).parent
    for suffix in ("", ".exe", ".cmd", ".bat"):
        candidate = scripts_dir / f"{name}{suffix}"
        if candidate.exists():
            return str(candidate)
    raise AssertionError(f"console script {name} is not installed in {scripts_dir}")


class Env:
    """A temp store, temp HOME, and project dir, driven only by subprocess."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.home = self.root / "home"
        self.db = self.root / "memory.db"
        self.cwd = self.root / "cwd"
        self.cwd.mkdir(parents=True)
        self.home.mkdir()
        self.memory = (
            self.home / ".claude" / "projects"
            / encode_project_path(str(self.cwd)) / "memory"
        )
        self.memory.mkdir(parents=True)
        self.driver = self.root / "driver.py"
        self.driver.write_text(_DRIVER, encoding="utf-8")

    def run(self, name: str, *args: str, stdin: str = "") -> subprocess.CompletedProcess[str]:
        env = {k: v for k, v in os.environ.items() if not k.startswith("AELFRICE_")}
        return subprocess.run(
            [
                sys.executable, str(self.driver), str(self.home), str(self.db),
                str(self.home / "user.db"), str(self.root / "transcripts"),
                _script(name), *args,
            ],
            input=stdin, capture_output=True, text=True, cwd=self.cwd,
            env=env, timeout=150, check=False,
        )

    def put(self, fname: str, name: str, body: str, tool: str) -> None:
        path = self.memory / fname
        path.write_text(_frontmatter(name) + body + "\n", encoding="utf-8")
        payload = {
            "tool_name": tool, "tool_input": {"file_path": str(path)},
            "tool_response": {}, "cwd": str(self.cwd),
        }
        proc = self.run("aelf-claude-memory-mirror", stdin=json.dumps(payload))
        assert proc.returncode == 0, proc.stderr
        assert "Traceback" not in proc.stderr, proc.stderr

    def live(self) -> list[str]:
        conn = sqlite3.connect(self.db)
        try:
            return sorted(
                r[0] for r in conn.execute(
                    "SELECT content FROM beliefs WHERE valid_to IS NULL",
                )
            )
        finally:
            conn.close()


@pytest.fixture
def env(tmp_path: Path) -> Env:
    return Env(tmp_path)


def test_editing_one_file_keeps_the_version_another_file_holds(env: Env) -> None:
    env.put("b.md", "Ledger b", V1, "Write")
    lock = env.run("aelf", "lock", V1)
    assert lock.returncode == 0, lock.stderr
    env.put("b.md", "Ledger b", V2, "Edit")
    assert env.live() == sorted([V1, V2])

    env.put("a.md", "Ledger a", V2, "Write")
    assert env.live() == sorted([V1, V2])

    env.put("a.md", "Ledger a", V3, "Edit")
    live = env.live()
    per_copy = {
        "locked b.md v1": live.count(V1),
        "b.md current v2": live.count(V2),
        "a.md current v3": live.count(V3),
    }
    assert per_copy == {
        "locked b.md v1": 1, "b.md current v2": 1, "a.md current v3": 1,
    }, live
    assert len(live) == 3, live

    locked = env.run("aelf", "locked")
    assert locked.returncode == 0, locked.stderr
    assert V1 in locked.stdout
    assert V2 not in locked.stdout and V3 not in locked.stdout


def test_repeat_edits_of_one_file_leave_one_live_copy(env: Env) -> None:
    body = V1
    env.put("ledger.md", "Ledger rulings", body, "Write")
    for i in range(3):
        body += f"\nThe quokka ledger also records operator {i} for each run."
        env.put("ledger.md", "Ledger rulings", body, "Edit")
    assert env.live() == [body]
