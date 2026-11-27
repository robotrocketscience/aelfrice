"""The post-compaction rebuild block's budget, through the shipped hook (#2024).

Each test runs the installed `aelf-session-start-hook` console script with
`source == "compact"` as a child process on a throwaway store. The child's
`HOME` and every store path are pinned to absolute paths under `tmp_path`;
inherited `AELFRICE_*` variables are dropped so nothing reaches a real
store.

* `budget_used` describes the block the hook emits, after `_fit_to_room`
  cut it to the hook's output limit.
* The lock lane stays within `[rebuilder] token_budget`, and the block names
  every lock the budget left out in one line that points to `aelf locked`.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from aelfrice.models import LOCK_NONE, LOCK_USER, Belief
from aelfrice.store import MemoryStore

SESSION = "s2024"
_BUDGET_RE = re.compile(r'<retrieved-beliefs budget_used="(\d+)/(\d+)">')
_LOCKED_ID_RE = re.compile(r'^    <belief id="([^"]+)" locked="true"')


def _hook() -> Path:
    scripts = Path(sys.executable).parent
    for suffix in ("", ".exe", ".cmd", ".bat"):
        candidate = scripts / f"aelf-session-start-hook{suffix}"
        if candidate.exists():
            return candidate
    raise AssertionError(f"aelf-session-start-hook is not installed in {scripts}")


def _belief(text: str, *, locked: bool, session_id: str | None) -> Belief:
    h = hashlib.sha256(text.encode()).hexdigest()
    return Belief(
        id=h[:16], content=text, content_hash=h, alpha=9.0, beta=1.0,
        type="factual", lock_level=LOCK_USER if locked else LOCK_NONE,
        locked_at="2026-01-01T00:00:00+00:00" if locked else None,
        created_at="2026-01-01T00:00:00+00:00", last_retrieved_at=None,
        session_id=session_id,
        origin="user_stated" if locked else "agent_inferred",
        retention_class="fact",
    )


def _lock_text(i: int) -> str:
    return (f"Lock rule {i:02d}: " + "keep the quay ledger tidy " * 12)[:303]


class _Sandbox:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.home = self.root / "home"
        self.db = self.root / "memory.db"
        self.user_db = self.home / "user.db"
        self.cwd = self.root / "cwd"
        self.transcripts = self.root / "transcripts"
        for d in (self.home, self.cwd, self.transcripts):
            d.mkdir(parents=True)
        (self.transcripts / "turns.jsonl").write_text(
            "".join(
                json.dumps({
                    "role": role, "text": text, "session_id": SESSION,
                    "ts": f"2026-01-01T00:0{i}:00+00:00",
                }) + "\n"
                for i, (role, text) in enumerate((
                    ("user", "how does the ledger reconcile step write audit rows"),
                    ("assistant", "Each ledger reconcile step writes an audit row."),
                ))
            ),
            encoding="utf-8",
        )

    def seed(self, beliefs: list[Belief], *, db: Path | None = None) -> None:
        store = MemoryStore(str(db or self.db))
        try:
            with store.transaction():
                for b in beliefs:
                    store.insert_belief(b)
        finally:
            store.close()

    def locked_ids_in_render_order(self) -> list[str]:
        store = MemoryStore(str(self.db))
        try:
            return [b.id for b in store.list_locked_beliefs()]
        finally:
            store.close()

    def env(self) -> dict[str, str]:
        env = {
            k: v for k, v in os.environ.items() if not k.startswith("AELFRICE_")
        }
        env.update(
            HOME=str(self.home),
            AELFRICE_DB=str(self.db),
            AELFRICE_USER_DB=str(self.user_db),
            AELFRICE_TRANSCRIPTS_DIR=str(self.transcripts),
            AELFRICE_NO_AUTO_INSTALL="1",
        )
        return env

    def fire_compact(self) -> str:
        """The rebuild block the hook writes after its baseline."""
        payload = json.dumps({
            "hook_event_name": "SessionStart", "source": "compact",
            "session_id": SESSION, "cwd": str(self.cwd),
        })
        result = subprocess.run(
            [str(_hook())], input=payload, capture_output=True, text=True,
            cwd=str(self.cwd), env=self.env(), timeout=120, check=False,
        )
        assert result.returncode == 0, result.stderr
        start = result.stdout.find("<aelfrice-rebuild")
        assert start >= 0, f"no rebuild block in stdout: {result.stdout[-400:]}"
        return result.stdout[start:]

    def pack_summary(self) -> dict[str, int]:
        log = self.root / "rebuild_logs" / f"{SESSION}.jsonl"
        rows = [json.loads(line) for line in log.read_text().splitlines() if line]
        return rows[-1]["pack_summary"]


@pytest.fixture()
def sandbox(tmp_path: Path) -> _Sandbox:
    return _Sandbox(tmp_path)


def _seed_locks(sandbox: _Sandbox, n: int) -> None:
    sandbox.seed([
        _belief(_lock_text(i), locked=True, session_id=None) for i in range(n)
    ])


def _belief_lines(block: str) -> list[str]:
    return [line for line in block.split("\n") if line.startswith("    <belief ")]


def _kept_lock_ids(block: str) -> list[str]:
    return [
        m.group(1) for line in _belief_lines(block)
        if (m := _LOCKED_ID_RE.match(line))
    ]


def _naming_lines(block: str) -> list[str]:
    return [line for line in block.split("\n") if "aelf locked" in line]


def test_budget_used_counts_the_belief_lines_the_hook_emits(
    sandbox: _Sandbox,
) -> None:
    """The issue's store: 300 short session-scoped beliefs.

    The pack overruns and `_fit_to_room` cuts most of it, so the numerator
    written before the cut described beliefs the block no longer holds.
    """
    sandbox.seed([
        _belief(
            f"Harbor crane slot {i} moved north yesterday.",
            locked=False, session_id=SESSION,
        )
        for i in range(300)
    ])
    block = sandbox.fire_compact()
    m = _BUDGET_RE.search(block)
    assert m is not None, block[:400]
    numerator, denominator = int(m.group(1)), int(m.group(2))
    lines = _belief_lines(block)
    assert lines, "the cut left no belief to count"
    assert numerator == sum(len(line) + 1 for line in lines)
    assert numerator <= denominator


def test_the_lock_lane_stays_within_the_rebuild_budget(
    sandbox: _Sandbox,
) -> None:
    """The issue's 60-lock store: 18,180 characters of lock content.

    The default budget is 4,000 tokens, 16,000 characters. The pack keeps
    locks in render order while they fit and records the rest as dropped
    by budget.
    """
    _seed_locks(sandbox, 60)
    sandbox.fire_compact()
    summary = sandbox.pack_summary()
    assert summary["total_chars_packed"] <= 16_000
    assert summary["n_packed"] == 4000 // -(-303 // 4)  # 76 tokens a lock: 52
    assert summary["n_dropped_by_budget"] == 60 - summary["n_packed"]


def test_the_block_names_the_locks_the_budget_left_out(
    sandbox: _Sandbox,
) -> None:
    """Ten locks against a 500-token budget: six fit, four are named.

    The budget is set low so the hook's output limit, which the baseline
    above the rebuild block shares, cuts nothing from the rebuild block.
    """
    (sandbox.cwd / ".aelfrice.toml").write_text(
        "[rebuilder]\ntoken_budget = 500\n", encoding="utf-8",
    )
    _seed_locks(sandbox, 10)
    order = sandbox.locked_ids_in_render_order()
    block = sandbox.fire_compact()
    kept = _kept_lock_ids(block)
    assert kept == order[:6]  # ceil(303 / 4) = 76 tokens a lock, 6 * 76 <= 500
    named = _naming_lines(block)
    assert len(named) == 1, block
    assert "4 user lock(s)" in named[0]
    assert all(lock_id in named[0] for lock_id in order[6:])
    assert not any(lock_id in named[0] for lock_id in kept)


def test_a_later_lock_that_fits_still_packs(sandbox: _Sandbox) -> None:
    """A lock too large for what is left doesn't shut out a smaller one.

    The baseline's #1639 trim keeps every lock the room holds, in render
    order, and cuts the rest; the rebuild lock lane does the same. Budget
    100 tokens: the first lock (76) fits, the second (76) doesn't, and the
    third (8) does. `locked_at` sets the render order, newest first.
    """
    (sandbox.cwd / ".aelfrice.toml").write_text(
        "[rebuilder]\ntoken_budget = 100\n", encoding="utf-8",
    )
    first, second, third = (
        replace(b, locked_at=f"2026-01-01T0{hour}:00:00+00:00")
        for b, hour in (
            (_belief(_lock_text(0), locked=True, session_id=None), 3),
            (_belief(_lock_text(1), locked=True, session_id=None), 2),
            (_belief("Short lock: tag releases.", locked=True, session_id=None), 1),
        )
    )
    sandbox.seed([first, second, third])
    assert sandbox.locked_ids_in_render_order() == [first.id, second.id, third.id]
    block = sandbox.fire_compact()
    kept = _kept_lock_ids(block)
    assert kept == [first.id, third.id]
    named = _naming_lines(block)
    assert len(named) == 1, block
    assert "1 user lock(s)" in named[0] and second.id in named[0]


def test_an_unlocked_copy_of_a_dropped_lock_stays_out(sandbox: _Sandbox) -> None:
    """A lock the budget drops still claims its content hash (#281).

    The second lock lives in the user lock store, so the repository store
    can hold an unlocked copy with the same hash. The copy is a snapshot:
    type-aware compression charges it its first sentence, so it would fit
    where the lock didn't, and show the lock's text as an ordinary belief
    while the naming line says the lock is absent. Budget 100 tokens: the
    repository lock (76) fits, the user lock (76) doesn't. The copy shares
    no word with the turns, so the relevance floor admits it.
    """
    (sandbox.cwd / ".aelfrice.toml").write_text(
        "[rebuilder]\ntoken_budget = 100\n", encoding="utf-8",
    )
    first = replace(
        _belief(_lock_text(0), locked=True, session_id=None),
        locked_at="2026-01-01T03:00:00+00:00",
    )
    second = _belief(
        ("Rule two holds. " + "paint quay cranes blue " * 14)[:303],
        locked=True, session_id=None,
    )
    copy = replace(
        _belief(second.content, locked=False, session_id=SESSION),
        id="c0pyc0pyc0pyc0py", retention_class="snapshot",
    )
    sandbox.seed([first, copy])
    sandbox.seed([second], db=sandbox.user_db)
    block = sandbox.fire_compact()
    assert _kept_lock_ids(block) == [first.id]
    assert second.id in _naming_lines(block)[0]
    assert not any(copy.id in line for line in _belief_lines(block)), block
