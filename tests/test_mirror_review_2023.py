"""Review findings on the #2023 mirror supersede, pinned through shipped scripts.

Each test drives `aelf-claude-memory-mirror`, `aelf-hook`, and `aelf` as
child processes on a temp store, with the driver from
`test_mirror_supersede_2023` pinning HOME, USERPROFILE, and the AELFRICE_*
paths. The assertions read the temp store with sqlite3.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from aelfrice.claude_memory import encode_project_path
from tests.test_mirror_supersede_2023 import (
    _CAP,
    _FRONTMATTER,
    Env,
    _ledger,
    _make_legacy,
    _script,
)

pytestmark = pytest.mark.timeout(180)

X = "The quokka ledger is reconciled nightly by the audit job."
Y = "The quokka ledger is reconciled hourly by the audit job."

# Runs `aelf doctor --retire-mirror-versions --apply` through the shipped
# CLI entry point. At the pass's first BEGIN IMMEDIATE, before it takes the
# write lock, a concurrent agent writes the fact file and the shipped mirror
# hook ingests that write.
_RACE = '''\
import json, subprocess, sys
from pathlib import Path
import aelfrice.store as st
path, body, hook, cwd = sys.argv[1:5]
orig = st.MemoryStore.transaction
state = {"done": False}
def patched(self, *a, **k):
    if not state["done"] and k.get("immediate"):
        state["done"] = True
        Path(path).write_text(body, encoding="utf-8")
        payload = {"tool_name": "Write", "tool_input": {"file_path": path},
                   "tool_response": {}, "cwd": cwd}
        subprocess.run([hook], input=json.dumps(payload), text=True,
                       check=True, timeout=120)
    return orig(self, *a, **k)
st.MemoryStore.transaction = patched
from aelfrice.cli import main
sys.exit(main(["doctor", "--retire-mirror-versions", "--apply"]))
'''


@pytest.fixture
def env(tmp_path: Path) -> Env:
    return Env(tmp_path)


def _id_of(env: Env, content: str) -> str:
    [(bid,)] = env.sql(f"SELECT id FROM beliefs WHERE content = '{content}'")
    return str(bid)


def test_repair_restores_a_current_version_the_mirror_retired(env: Env) -> None:
    path = env.write_fact("a.md", X)
    path.write_text(_FRONTMATTER + Y, encoding="utf-8")
    env.mirror(path)
    x, y = _id_of(env, X), _id_of(env, Y)
    assert [bid for bid, _ in env.active()] == [y]
    path.write_text(_FRONTMATTER + X, encoding="utf-8")  # outside the hook

    dry = env.run("aelf", "doctor", "--retire-mirror-versions")
    assert dry.returncode == 0, dry.stderr
    assert f"a.md: current {x} (retired; --apply restores it)" in dry.stdout
    assert f"a.md: would retire {y}" in dry.stdout

    applied = env.run("aelf", "doctor", "--retire-mirror-versions", "--apply")
    assert applied.returncode == 0, applied.stderr
    assert env.active() == [(x, X)]
    assert env.sql(
        "SELECT source FROM feedback_history WHERE belief_id = "
        f"'{x}' ORDER BY id DESC LIMIT 1",
    ) == [("claude_memory:restore",)]


def test_repair_dry_run_says_a_current_version_a_person_retired_stays_retired(
    env: Env,
) -> None:
    path = env.write_fact("a.md", X)
    x = _id_of(env, X)
    assert env.run("aelf", "retire", x).returncode == 0
    path.write_text(_FRONTMATTER + X, encoding="utf-8")
    dry = env.run("aelf", "doctor", "--retire-mirror-versions")
    assert dry.returncode == 0, dry.stderr
    assert f"a.md: current {x} (retired outside the mirror; stays retired)" in dry.stdout


def test_repair_reads_fact_files_only_after_it_holds_the_write_lock(env: Env) -> None:
    path = env.write_fact("a.md", X)
    x = _id_of(env, X)
    path.write_text(_FRONTMATTER + Y, encoding="utf-8")  # outside the hook
    race = env.root / "race.py"
    race.write_text(_RACE, encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable, str(env.driver), str(env.home), str(env.db),
            str(env.home / "user.db"), str(env.root / "transcripts"),
            sys.executable, str(race), str(path), _FRONTMATTER + X,
            _script("aelf-claude-memory-mirror"), str(env.cwd),
        ],
        capture_output=True, text=True, cwd=env.cwd, timeout=150, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert path.read_text(encoding="utf-8").endswith(X)
    assert env.active() == [(x, X)]


def test_exploration_slot_never_draws_a_belief_whose_text_a_hit_renders(
    env: Env,
) -> None:
    shared = _ledger(30)
    assert len(shared) > _CAP
    env.write_fact("a.md", shared + "The quokka ledger keeps a weekly summary.\n")
    env.write_fact("b.md", shared + "The quokka ledger keeps a monthly summary.\n")
    # One query term and long enough to pay for a draw, so it ranks last
    # and is the tail the exploration slot displaces.
    env.write_fact("c.md", "The quokka mascot is painted on the office wall.\n" + "".join(
        f"Office plant number {i} is watered by the facilities team on Tuesday.\n"
        for i in range(25)
    ))
    (env.cwd / ".aelfrice.toml").write_text(
        "[retrieval]\nexploration_enabled = true\nexploration_cadence = 1\n",
        encoding="utf-8",
    )
    elements = env.prompt("what must the quokka ledger record before the nightly reconcile")
    texts = [t for _, t in elements]
    assert texts.count(shared[:_CAP] + " […truncated]") == 1
    assert len(set(texts)) == len(texts)


def test_repair_keeps_another_projects_current_belief_in_a_shared_store(
    env: Env,
) -> None:
    head = "The quokka ledger rules for this team."
    theirs_body = head + "\nOther project rule: audit on Fridays."
    other_memory = (
        env.home / ".claude" / "projects"
        / encode_project_path(str(env.root / "other")) / "memory"
    )
    other_memory.mkdir(parents=True)
    other = other_memory / "rules.md"
    other.write_text(_FRONTMATTER + theirs_body, encoding="utf-8")
    env.mirror(other, tool="Write")
    _make_legacy(env)  # written before #2023: no anchor
    theirs = _id_of(env, theirs_body)
    env.write_fact("rules.md", head + "\nThis project rule: audit on Mondays.")

    applied = env.run("aelf", "doctor", "--retire-mirror-versions", "--apply")
    assert applied.returncode == 0, applied.stderr
    assert f"would retire {theirs}" not in applied.stdout
    assert f"retired {theirs}" not in applied.stdout
    assert (
        f"fact file this directory doesn't hold, kept: 1\n  rules.md: {theirs}"
        in applied.stdout
    )
    assert theirs in {bid for bid, _ in env.active()}


@pytest.mark.parametrize(("collapse", "count"), [("false", 2), ("true", 1)])
def test_collapse_duplicate_hashes_still_decides_an_exact_repeat(
    env: Env, collapse: str, count: int,
) -> None:
    env.write_fact("a.md", X)
    proc = env.run("aelf", "lock", "--user", X)
    assert proc.returncode == 0, proc.stderr
    (env.cwd / ".aelfrice.toml").write_text(
        f"[user_prompt_submit_hook]\ncollapse_duplicate_hashes = {collapse}\n",
        encoding="utf-8",
    )
    elements = env.prompt("how often is the quokka ledger reconciled by the audit job")
    assert [t for _, t in elements].count(X) == count


def test_prompt_hook_still_drops_a_capped_repeat_with_collapse_off(env: Env) -> None:
    shared = _ledger(30)
    env.write_fact("a.md", shared + "The quokka ledger keeps a weekly summary.\n")
    env.write_fact("b.md", shared + "The quokka ledger keeps a monthly summary.\n")
    (env.cwd / ".aelfrice.toml").write_text(
        "[user_prompt_submit_hook]\ncollapse_duplicate_hashes = false\n",
        encoding="utf-8",
    )
    elements = env.prompt("what must the quokka ledger record before the nightly reconcile")
    assert len(elements) == 1
