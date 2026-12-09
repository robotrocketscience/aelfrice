"""Each mirrored fact file keeps one active belief (#2023).

Every test drives the shipped console scripts (`aelf-claude-memory-mirror`,
`aelf-hook`, `aelf`) as child processes on a temp store. A driver script
file pins HOME, USERPROFILE, and the AELFRICE_* paths to absolute temp
paths, so no child can reach a real store. The assertions read the temp
store with sqlite3.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from aelfrice.claude_memory import encode_project_path

# Each test spawns several console scripts; the suite's base timeout is
# sized for unit tests (#1307).
pytestmark = pytest.mark.timeout(180)

_CAP = 1200  # hook.BELIEF_CONTENT_CHAR_CAP
_FRONTMATTER = (
    "---\nname: Ledger rulings\ndescription: ledger rulings\n"
    "metadata:\n  type: project\n---\n\n"
)
_DRIVER = '''\
import os, subprocess, sys
home, db, user_db, transcripts = sys.argv[1:5]
os.environ.update(
    HOME=home, USERPROFILE=home, AELFRICE_DB=db, AELFRICE_USER_DB=user_db,
    AELFRICE_TRANSCRIPTS_DIR=transcripts, AELFRICE_MIRROR_CLAUDE_MEMORY="1",
)
sys.exit(subprocess.run(sys.argv[5:], timeout=120).returncode)
'''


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

    def run(
        self, name: str, *args: str, stdin: str = "",
    ) -> subprocess.CompletedProcess[str]:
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

    def write_fact(self, name: str, body: str, *, tool: str = "Write") -> Path:
        path = self.memory / name
        path.write_text(_FRONTMATTER + body, encoding="utf-8")
        self.mirror(path, tool=tool)
        return path

    def mirror(self, path: Path, *, tool: str = "Edit") -> None:
        payload = {
            "tool_name": tool, "tool_input": {"file_path": str(path)},
            "tool_response": {}, "cwd": str(self.cwd),
        }
        proc = self.run("aelf-claude-memory-mirror", stdin=json.dumps(payload))
        assert proc.returncode == 0, proc.stderr
        assert "Traceback" not in proc.stderr, proc.stderr

    def sql(self, query: str) -> list[tuple[object, ...]]:
        conn = sqlite3.connect(self.db)
        try:
            with conn:
                return conn.execute(query).fetchall()
        finally:
            conn.close()

    def rows(self) -> list[tuple[str, str, str | None]]:
        return self.sql(  # type: ignore[return-value]
            "SELECT id, content, valid_to FROM beliefs ORDER BY created_at, id",
        )

    def active(self) -> list[tuple[str, str]]:
        return [(bid, c) for bid, c, vt in self.rows() if vt is None]

    def prompt(self, text: str) -> list[tuple[str, str]]:
        payload = {
            "hook_event_name": "UserPromptSubmit", "session_id": "s1",
            "cwd": str(self.cwd), "prompt": text,
        }
        proc = self.run("aelf-hook", stdin=json.dumps(payload))
        assert proc.returncode == 0, proc.stderr
        return re.findall(
            r'<belief id="([^"]+)"[^>]*>(.*?)</belief>', proc.stdout, re.S,
        )


def _ledger(n: int) -> str:
    return "".join(
        f"The quokka ledger must record entry {i} before the nightly "
        "reconcile runs and every entry keeps its own audit row.\n"
        for i in range(1, n + 1)
    )


@pytest.fixture
def env(tmp_path: Path) -> Env:
    return Env(tmp_path)


def test_appending_three_times_leaves_one_active_mirrored_belief(env: Env) -> None:
    body = _ledger(30)
    path = env.write_fact("ledger.md", body)
    for i in range(3):
        body += f"The quokka ledger also must record operator {i} for each run.\n"
        path.write_text(_FRONTMATTER + body, encoding="utf-8")
        env.mirror(path)
    rows = env.rows()
    assert len(rows) == 4
    assert env.active() == [(rows[-1][0], body.strip())]
    assert all(vt is not None for _, _, vt in rows[:-1])
    retired = {r[0] for r in rows[:-1]}
    audit = env.sql(
        "SELECT belief_id, valence, source FROM feedback_history",
    )
    assert {(bid, 0.0, "claude_memory:retire") for bid in retired} == set(audit)


def test_issue_steps_retire_the_earlier_row_and_inject_once(env: Env) -> None:
    path = env.write_fact("ledger.md", _ledger(30))
    with path.open("a", encoding="utf-8") as fh:
        fh.write("The quokka ledger also must record the reconcile operator for each run.\n")
    env.mirror(path)
    rows = env.rows()
    assert len(rows) == 2
    assert rows[0][2] is not None and rows[1][2] is None
    elements = env.prompt("what must the quokka ledger record before the nightly reconcile")
    assert [bid for bid, _ in elements] == [rows[1][0]]


def test_byte_identical_rewrite_corroborates_and_inserts_no_row(env: Env) -> None:
    path = env.write_fact("ledger.md", _ledger(3))
    env.mirror(path, tool="Write")
    rows = env.rows()
    assert len(rows) == 1 and rows[0][2] is None
    corr = env.sql("SELECT belief_id, source_type FROM belief_corroborations")
    assert corr == [(rows[0][0], "claude_memory_mirror")]
    assert env.sql("SELECT COUNT(*) FROM feedback_history") == [(0,)]


def test_reverting_an_edit_brings_the_earlier_version_back(env: Env) -> None:
    v1 = _ledger(2)
    path = env.write_fact("ledger.md", v1)
    path.write_text(_FRONTMATTER + _ledger(3), encoding="utf-8")
    env.mirror(path)
    path.write_text(_FRONTMATTER + v1, encoding="utf-8")
    env.mirror(path)
    assert [c for _, c in env.active()] == [v1.strip()]
    assert len(env.rows()) == 2


def test_two_files_with_one_body_keep_it_until_both_change(env: Env) -> None:
    shared = _ledger(2)
    f = env.write_fact("a.md", shared)
    g = env.write_fact("b.md", shared)
    assert len(env.rows()) == 1
    f.write_text(_FRONTMATTER + _ledger(3), encoding="utf-8")
    env.mirror(f)
    assert sorted(c for _, c in env.active()) == sorted(
        [shared.strip(), _ledger(3).strip()],
    )
    g.write_text(_FRONTMATTER + _ledger(4), encoding="utf-8")
    env.mirror(g)
    assert sorted(c for _, c in env.active()) == sorted(
        [_ledger(3).strip(), _ledger(4).strip()],
    )


def test_a_locked_earlier_version_stays_active(env: Env) -> None:
    v1 = "The quokka ledger is reconciled nightly."
    path = env.write_fact("ledger.md", v1)
    proc = env.run("aelf", "lock", v1)
    assert proc.returncode == 0, proc.stderr
    assert len(env.rows()) == 1
    path.write_text(_FRONTMATTER + "The quokka ledger is reconciled hourly.", encoding="utf-8")
    env.mirror(path)
    assert sorted(c for _, c in env.active()) == [
        "The quokka ledger is reconciled hourly.", v1,
    ]



def test_reconcile_sweep_retires_the_earlier_version_too(env: Env) -> None:
    path = env.memory / "ledger.md"
    path.write_text(_FRONTMATTER + _ledger(2), encoding="utf-8")
    for n in (2, 3):
        path.write_text(_FRONTMATTER + _ledger(n), encoding="utf-8")
        proc = env.run("aelf", "reconcile-claude-memory", "--force")
        assert proc.returncode == 0, proc.stderr
    rows = env.rows()
    assert len(rows) == 2
    assert env.active() == [(rows[1][0], _ledger(3).strip())]


def test_prompt_hook_emits_one_element_for_two_beliefs_sharing_the_capped_text(
    env: Env,
) -> None:
    shared = _ledger(30)
    assert len(shared) > _CAP
    env.write_fact("a.md", shared + "The quokka ledger keeps a weekly summary.\n")
    env.write_fact("b.md", shared + "The quokka ledger keeps a monthly summary.\n")
    assert len(env.active()) == 2
    elements = env.prompt("what must the quokka ledger record before the nightly reconcile")
    assert len(elements) == 1
    assert elements[0][1] == shared[:_CAP] + " […truncated]"


def _make_legacy(env: Env) -> None:
    """Drop the source anchors, as a store written before #2023 has none."""
    env.sql("DELETE FROM belief_documents")


def _legacy_versions(env: Env, name: str, bodies: list[str]) -> list[str]:
    path = env.memory / name
    for body in bodies:
        path.write_text(_FRONTMATTER + body, encoding="utf-8")
        env.mirror(path)
        _make_legacy(env)
    return [bid for bid, _, _ in env.rows()]


def test_repair_lists_then_retires_legacy_versions_only_with_apply(env: Env) -> None:
    path = env.memory / "ledger.md"
    _legacy_versions(env, "ledger.md", [_ledger(n) for n in (2, 3, 4)])
    # A mirrored belief that no current fact file accounts for: its file
    # is gone, and its first line matches no other file.
    gone = env.write_fact("gone.md", "The wombat roster is kept by hand.")
    gone.unlink()
    _make_legacy(env)
    assert len(env.active()) == 4
    ids = [bid for bid, _, _ in env.rows()]

    dry = env.run("aelf", "doctor", "--retire-mirror-versions")
    assert dry.returncode == 0, dry.stderr
    assert len(env.active()) == 4
    assert env.sql("SELECT COUNT(*) FROM belief_documents") == [(0,)]
    for bid in ids[:2]:
        assert f"would retire {bid}" in dry.stdout
    assert f"ledger.md: current {ids[2]}" in dry.stdout
    assert f"no fact file accounts for, kept: 1\n  {ids[3]}" in dry.stdout
    assert "quokka" not in dry.stdout and "wombat" not in dry.stdout

    applied = env.run("aelf", "doctor", "--retire-mirror-versions", "--apply")
    assert applied.returncode == 0, applied.stderr
    assert "retired 2 belief(s)." in applied.stdout
    assert sorted(bid for bid, _ in env.active()) == sorted([ids[2], ids[3]])
    audit = env.sql("SELECT belief_id, valence, source FROM feedback_history")
    assert set(audit) == {(bid, 0.0, "claude_memory:retire") for bid in ids[:2]}

    # The repair anchored the current version, so the next edit retires it.
    path.write_text(_FRONTMATTER + _ledger(5), encoding="utf-8")
    env.mirror(path)
    assert sorted(c for _, c in env.active()) == sorted(
        ["The wombat roster is kept by hand.", _ledger(5).strip()],
    )


def test_repair_keeps_a_locked_earlier_version(env: Env) -> None:
    v1 = "The quokka ledger rules.\nIt is reconciled nightly."
    ids = _legacy_versions(
        env, "ledger.md", [v1, "The quokka ledger rules.\nIt is reconciled hourly."],
    )
    assert env.run("aelf", "lock", v1).returncode == 0
    applied = env.run("aelf", "doctor", "--retire-mirror-versions", "--apply")
    assert applied.returncode == 0, applied.stderr
    assert f"locked, kept: 1\n  ledger.md: {ids[0]}" in applied.stdout
    assert sorted(bid for bid, _ in env.active()) == sorted(ids)


def test_repair_keeps_a_version_whose_first_line_matches_two_files(env: Env) -> None:
    head = "The quokka ledger rules.\n"
    ids = _legacy_versions(env, "a.md", [head + "Old rule."])
    env.write_fact("a.md", head + "Rule A.")
    _make_legacy(env)
    env.write_fact("b.md", head + "Rule B.")
    applied = env.run("aelf", "doctor", "--retire-mirror-versions", "--apply")
    assert applied.returncode == 0, applied.stderr
    assert f"more than one fact file, kept: 1\n  {ids[0]}" in applied.stdout
    assert ids[0] in {bid for bid, _ in env.active()}


def test_a_fact_file_body_another_source_stored_is_never_retired(env: Env) -> None:
    v1 = "The quokka ledger is reconciled nightly."
    v2 = "The quokka ledger is reconciled hourly."
    assert env.run("aelf", "lock", v1).returncode == 0
    [(foreign, _)] = env.active()
    assert env.run("aelf", "unlock", foreign).returncode == 0
    path = env.write_fact("ledger.md", v1)
    assert [bid for bid, _ in env.active()] == [foreign]
    path.write_text(_FRONTMATTER + v2, encoding="utf-8")
    env.mirror(path)
    assert sorted(c for _, c in env.active()) == [v2, v1]
    assert env.sql("SELECT COUNT(*) FROM feedback_history WHERE source = "
                   "'claude_memory:retire'") == [(0,)]


def test_repair_retires_a_shared_version_after_both_files_changed(env: Env) -> None:
    shared = _ledger(2)
    f = env.write_fact("a.md", shared)
    g = env.write_fact("b.md", shared)
    [(x, _)] = env.active()
    f.write_text(_FRONTMATTER + _ledger(3), encoding="utf-8")
    g.write_text(_FRONTMATTER + _ledger(4), encoding="utf-8")
    dry = env.run("aelf", "doctor", "--retire-mirror-versions")
    assert dry.returncode == 0, dry.stderr
    assert f"a.md, b.md: would retire {x}" in dry.stdout
    applied = env.run("aelf", "doctor", "--retire-mirror-versions", "--apply")
    assert applied.returncode == 0, applied.stderr
    assert "retired 1 belief(s)." in applied.stdout
    assert sorted(c for _, c in env.active()) == sorted(
        [_ledger(3).strip(), _ledger(4).strip()],
    )


def test_repair_keeps_the_only_version_of_a_file_it_does_not_read(env: Env) -> None:
    shared = _ledger(2)
    f = env.write_fact("a.md", shared)
    other_memory = (
        env.home / ".claude" / "projects"
        / encode_project_path(str(env.root / "other")) / "memory"
    )
    other_memory.mkdir(parents=True)
    other_b = other_memory / "b.md"
    other_b.write_text(_FRONTMATTER + shared, encoding="utf-8")
    env.mirror(other_b, tool="Write")
    [(x, _)] = env.active()
    f.write_text(_FRONTMATTER + _ledger(3), encoding="utf-8")
    applied = env.run("aelf", "doctor", "--retire-mirror-versions", "--apply")
    assert applied.returncode == 0, applied.stderr
    assert f"fact file this directory doesn't hold, kept: 1\n  a.md: {x}" in applied.stdout
    assert "retired 0 belief(s)." in applied.stdout
    assert sorted(c for _, c in env.active()) == sorted([shared.strip(), _ledger(3).strip()])


def test_repair_fails_when_the_project_has_no_memory_directory(env: Env) -> None:
    env.memory.rmdir()
    proc = env.run("aelf", "doctor", "--retire-mirror-versions")
    assert proc.returncode == 1
    assert "no claude-memory directory" in proc.stdout + proc.stderr
