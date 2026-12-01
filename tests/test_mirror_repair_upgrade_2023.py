"""The #2023 mirror repair on the upgrade path, through the shipped scripts.

A store written before #2023 holds a fact file's current version with no
source anchor. The repair has to claim that version, or the file's next
edit leaves two active versions. Under `--apply` the report says what the
pass did, not what a dry run would do. The driver from
`test_mirror_supersede_2023` pins HOME, USERPROFILE, and the AELFRICE_*
paths; the assertions read the temp store with sqlite3.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.test_mirror_supersede_2023 import (
    _FRONTMATTER,
    Env,
    _make_legacy,
)

pytestmark = pytest.mark.timeout(180)

X = "The quokka ledger is reconciled nightly by the audit job."
Y = "The quokka ledger is reconciled hourly by the audit job."
W = "The wombat roster is kept by hand."


@pytest.fixture
def env(tmp_path: Path) -> Env:
    return Env(tmp_path)


def _id_of(env: Env, content: str) -> str:
    [(bid,)] = env.sql(f"SELECT id FROM beliefs WHERE content = '{content}'")
    return str(bid)


def test_repair_claims_an_unanchored_current_version_so_the_next_edit_retires_it(
    env: Env,
) -> None:
    path = env.write_fact("a.md", X)
    _make_legacy(env)  # written before #2023: no anchor
    x = _id_of(env, X)

    dry = env.run("aelf", "doctor", "--retire-mirror-versions")
    assert dry.returncode == 0, dry.stderr
    assert "nothing to do." not in dry.stdout
    assert f"a.md: current {x} (not anchored; --apply anchors it)" in dry.stdout
    assert env.sql("SELECT COUNT(*) FROM belief_documents") == [(0,)]

    applied = env.run("aelf", "doctor", "--retire-mirror-versions", "--apply")
    assert applied.returncode == 0, applied.stderr
    assert f"a.md: current {x} (anchored)" in applied.stdout

    path.write_text(_FRONTMATTER + Y, encoding="utf-8")
    env.mirror(path)
    assert [c for _, c in env.active()] == [Y]


def test_repair_apply_reports_what_it_stored_and_restored(env: Env) -> None:
    path = env.write_fact("a.md", X)
    path.write_text(_FRONTMATTER + Y, encoding="utf-8")
    env.mirror(path)
    x, y = _id_of(env, X), _id_of(env, Y)
    path.write_text(_FRONTMATTER + X, encoding="utf-8")  # outside the hook
    (env.memory / "b.md").write_text(_FRONTMATTER + W, encoding="utf-8")

    applied = env.run("aelf", "doctor", "--retire-mirror-versions", "--apply")
    assert applied.returncode == 0, applied.stderr
    w = _id_of(env, W)
    assert "not stored yet" not in applied.stdout
    assert "--apply" not in applied.stdout
    assert f"a.md: current {x} (restored)" in applied.stdout
    assert f"b.md: current {w} (stored)" in applied.stdout
    assert f"a.md: retired {y}" in applied.stdout
    assert sorted(c for _, c in env.active()) == sorted([X, W])
