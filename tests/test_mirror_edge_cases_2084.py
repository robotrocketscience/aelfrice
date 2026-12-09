"""Edge-case regression tests for the claude-memory mirror's one-active-version rule (#2084).

Covers all six cases through the shipped `aelf-claude-memory-mirror` and
`aelf doctor --retire-mirror-versions` entry points against isolated temp stores.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from aelfrice.claude_memory import encode_project_path
from tests.test_mirror_supersede_2023 import (
    _FRONTMATTER,
    Env,
    _make_legacy,
    _script,
)

pytestmark = pytest.mark.timeout(180)

X = "The quokka ledger is reconciled nightly by the audit job."
Y = "The quokka ledger is reconciled hourly by the audit job."
W = "The wombat roster is kept by hand on Tuesdays."


@pytest.fixture
def env(tmp_path: Path) -> Env:
    return Env(tmp_path)


def _id_of(env: Env, content: str) -> str:
    [(bid,)] = env.sql(f"SELECT id FROM beliefs WHERE content = '{content}'")
    return str(bid)


def _other_project_memory(env: Env, name: str = "other") -> Path:
    mem = (
        env.home / ".claude" / "projects"
        / encode_project_path(str(env.root / name)) / "memory"
    )
    mem.mkdir(parents=True, exist_ok=True)
    return mem


def test_case_1_shared_version_retired_when_holder_moves_to_third_files_version(
    env: Env,
) -> None:
    """Case 1: a.md=X, b.md=X -> b.md=Y -> e.md=Y -> a.md=W retires X."""
    a = env.write_fact("a.md", X)
    b = env.write_fact("b.md", X)
    b.write_text(_FRONTMATTER + Y, encoding="utf-8")
    env.mirror(b)
    env.write_fact("e.md", Y)
    a.write_text(_FRONTMATTER + W, encoding="utf-8")
    env.mirror(a)

    assert sorted(c for _, c in env.active()) == sorted([Y, W])


def test_case_2_two_files_moving_together_retire_old_shared_version(
    env: Env,
) -> None:
    """Case 2: a.md=X, b.md=X -> b.md=Y -> a.md=Y retires X."""
    a = env.write_fact("a.md", X)
    b = env.write_fact("b.md", X)
    b.write_text(_FRONTMATTER + Y, encoding="utf-8")
    env.mirror(b)
    a.write_text(_FRONTMATTER + Y, encoding="utf-8")
    env.mirror(a)

    assert [c for _, c in env.active()] == [Y]


def test_case_3_deleted_fact_file_does_not_keep_old_version_active(
    env: Env,
) -> None:
    """Case 3: a.md=X, d.md=X -> delete d.md -> a.md=Y retires X."""
    a = env.write_fact("a.md", X)
    d = env.write_fact("d.md", X)
    d.unlink()
    a.write_text(_FRONTMATTER + Y, encoding="utf-8")
    env.mirror(a)

    assert [c for _, c in env.active()] == [Y]


def test_case_3_repair_retires_old_version_after_deleted_sibling_file(
    env: Env,
) -> None:
    """Case 3 via `doctor --retire-mirror-versions` if a.md=Y landed without hook."""
    a = env.write_fact("a.md", X)
    d = env.write_fact("d.md", X)
    d.unlink()
    x = _id_of(env, X)
    # Simulate Y stored outside the mirror or pre-fix.
    a.write_text(_FRONTMATTER + Y, encoding="utf-8")
    from aelfrice.claude_memory_reconcile import derive_memory_belief, mirror_source_uri
    from aelfrice.doc_linker_types import ANCHOR_INGEST
    from aelfrice.store import MemoryStore

    b_y = derive_memory_belief(_FRONTMATTER + Y)
    assert b_y is not None
    s = MemoryStore(str(env.db))
    try:
        s.insert_belief(b_y)
        s.link_belief_to_document(
            belief_id=b_y.id,
            doc_uri=mirror_source_uri(a),
            anchor_type=ANCHOR_INGEST,
            position_hint=None,
        )
    finally:
        s.close()

    dry = env.run("aelf", "doctor", "--retire-mirror-versions")
    assert dry.returncode == 0, dry.stderr
    assert f"a.md: would retire {x}" in dry.stdout

    applied = env.run("aelf", "doctor", "--retire-mirror-versions", "--apply")
    assert applied.returncode == 0, applied.stderr
    assert [c for _, c in env.active()] == [Y]


def test_case_4_revert_after_human_restore_and_retire_keeps_previous_version(
    env: Env,
) -> None:
    """Case 4: a.md=X -> a.md=Y -> restore X -> retire X -> a.md=X keeps Y active."""
    a = env.write_fact("a.md", X)
    x = _id_of(env, X)
    a.write_text(_FRONTMATTER + Y, encoding="utf-8")
    env.mirror(a)
    y = _id_of(env, Y)
    assert env.run("aelf", "restore", x).returncode == 0
    assert env.run("aelf", "retire", x).returncode == 0

    a.write_text(_FRONTMATTER + X, encoding="utf-8")
    env.mirror(a)

    # X stays retired (human choice), and Y stays active so a.md keeps 1 active belief.
    assert env.active() == [(y, Y)]

    # `doctor --retire-mirror-versions` agrees and keeps Y active too.
    dry = env.run("aelf", "doctor", "--retire-mirror-versions")
    assert dry.returncode == 0, dry.stderr
    assert f"a.md: current {x} (retired outside the mirror; stays retired)" in dry.stdout
    assert f"would retire {y}" not in dry.stdout
    applied = env.run("aelf", "doctor", "--retire-mirror-versions", "--apply")
    assert applied.returncode == 0, applied.stderr
    assert env.active() == [(y, Y)]


def test_case_5_pre_2023_unanchored_version_in_same_project_stays_active(
    env: Env,
) -> None:
    """Case 5 (same project): pre-#2023 b.md=X + mirrored a.md=X -> a.md=Y keeps X."""
    env.write_fact("b.md", X)
    _make_legacy(env)  # b.md's X has no anchor (pre-#2023)
    a = env.write_fact("a.md", X)  # anchored to a.md alone
    a.write_text(_FRONTMATTER + Y, encoding="utf-8")
    env.mirror(a)

    assert sorted(c for _, c in env.active()) == sorted([X, Y])


def test_case_5_pre_2023_unanchored_version_in_other_project_stays_active(
    env: Env,
) -> None:
    """Case 5 (cross-project): pre-#2023 other/b.md=X + a.md=X -> a.md=Y keeps X."""
    other_mem = _other_project_memory(env)
    other_b = other_mem / "b.md"
    other_b.write_text(_FRONTMATTER + X, encoding="utf-8")
    env.mirror(other_b, tool="Write")
    _make_legacy(env)  # pre-#2023: no anchor for other/b.md
    x = _id_of(env, X)

    a = env.write_fact("a.md", X)  # anchored to a.md alone
    a.write_text(_FRONTMATTER + Y, encoding="utf-8")
    env.mirror(a)

    assert sorted(c for _, c in env.active()) == sorted([X, Y])

    # Doctor repair also keeps X active because other/b.md still says X.
    a.write_text(_FRONTMATTER + W, encoding="utf-8")
    env.mirror(a)
    dry = env.run("aelf", "doctor", "--retire-mirror-versions")
    assert dry.returncode == 0, dry.stderr
    assert f"would retire {x}" not in dry.stdout
    applied = env.run("aelf", "doctor", "--retire-mirror-versions", "--apply")
    assert applied.returncode == 0, applied.stderr
    assert x in {bid for bid, _ in env.active()}


# Probes whether `doctor --retire-mirror-versions --apply` reads or derives
# another project's memory directory while holding `BEGIN IMMEDIATE`.
_CASE_6_PROBE = '''\
import sys
from pathlib import Path
import aelfrice.claude_memory_reconcile as cmr
import aelfrice.store as st

other_dir = Path(sys.argv[1]).resolve()
orig_tx = st.MemoryStore.transaction
orig_fact_files = cmr._fact_files
state = {"in_immediate": False, "other_reads_in_lock": [], "other_reads_outside_lock": []}

def wrapped_tx(self, *a, **k):
    ctx = orig_tx(self, *a, **k)
    if not k.get("immediate"):
        return ctx
    class _Guard:
        def __enter__(self_inner):
            res = ctx.__enter__()
            state["in_immediate"] = True
            return res
        def __exit__(self_inner, *exc):
            state["in_immediate"] = False
            return ctx.__exit__(*exc)
    return _Guard()

def wrapped_fact_files(memory_dir: Path):
    if memory_dir.resolve() == other_dir:
        bucket = "other_reads_in_lock" if state["in_immediate"] else "other_reads_outside_lock"
        state[bucket].append(str(memory_dir))
    return orig_fact_files(memory_dir)

st.MemoryStore.transaction = wrapped_tx
cmr._fact_files = wrapped_fact_files

from aelfrice.cli import main
rc = main(["doctor", "--retire-mirror-versions", "--apply"])
assert not state["other_reads_in_lock"], f"read other project inside lock: {state['other_reads_in_lock']}"
assert state["other_reads_outside_lock"], "expected other project to be read outside the lock"
sys.exit(rc)
'''


def test_case_6_repair_apply_reads_other_projects_before_taking_write_lock(
    env: Env,
) -> None:
    """Case 6: other projects' fact files are read & derived before BEGIN IMMEDIATE."""
    other_mem = _other_project_memory(env)
    other_b = other_mem / "rules.md"
    other_b.write_text(_FRONTMATTER + X, encoding="utf-8")
    env.mirror(other_b, tool="Write")
    _make_legacy(env)

    env.write_fact("local.md", Y)
    probe = env.root / "probe_case6.py"
    probe.write_text(_CASE_6_PROBE, encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable, str(env.driver), str(env.home), str(env.db),
            str(env.home / "user.db"), str(env.root / "transcripts"),
            sys.executable, str(probe), str(other_mem),
        ],
        capture_output=True, text=True, cwd=env.cwd, timeout=150, check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _id_of(env, X) in {bid for bid, _ in env.active()}
