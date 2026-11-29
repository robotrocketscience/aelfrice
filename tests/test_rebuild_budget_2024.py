"""The post-compaction rebuild block's budget, through the shipped hook (#2024).

Each test runs the installed `aelf-session-start-hook` console script with
`source == "compact"` as a child process on a throwaway store. The child's
`HOME` and every store path are pinned to absolute paths under `tmp_path`;
inherited `AELFRICE_*` variables are dropped so nothing reaches a real
store.

* `budget_used` describes the block the hook emits, after `_fit_to_room`
  cut it to the hook's output limit.
* The rebuild block skips every lock the baseline above it shows. The rest
  stay within `[rebuilder] token_budget`, and the block names the ones the
  budget left out in one line that points to `aelf locked`.

A lock reaches the rebuild lock lane only when the baseline left it out, and
the baseline leaves a lock out only when the hook's output limit can't hold
it. Lane tests therefore seed locks over that limit (`_GIANT`), which the
baseline names and the rebuild block renders cut to 500 characters.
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

from aelfrice.models import LOCK_NONE, LOCK_TIER_REFERENCE, LOCK_USER, Belief
from aelfrice.store import MemoryStore

SESSION = "s2024"
_BUDGET_RE = re.compile(r'<retrieved-beliefs budget_used="(\d+)/(\d+)">')
_LOCKED_ID_RE = re.compile(r'^    <belief id="([^"]+)" locked="true"')
_BASELINE_LOCK_RE = re.compile(r'<belief id="([^"]+)" lock="user"')
_GIANT = 12_000  # characters: over the hook's 9,500-character output limit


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


def _giant(
    tag: str, *, hour: int, chars: int = _GIANT, word: str = "ledger",
) -> Belief:
    """A lock too long for the output limit; a later `hour` renders first."""
    text = (f"Giant rule {tag}. " + f"{word}{tag} " * chars)[:chars]
    return replace(
        _belief(text, locked=True, session_id=None),
        locked_at=f"2026-01-01T{hour:02d}:00:00+00:00",
    )


def _tokens(b: Belief) -> int:
    return -(-len(b.content) // 4)


def _snapshot_copy(lock: Belief) -> Belief:
    """An unlocked session belief with `lock`'s text and content hash."""
    return replace(
        _belief(lock.content, locked=False, session_id=SESSION),
        id="c0pyc0pyc0pyc0py", retention_class="snapshot",
    )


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
        return self.fire_compact_blocks()[1]

    def fire_compact_blocks(self) -> tuple[str, str]:
        """The baseline and the rebuild block, as the hook writes them."""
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
        return result.stdout[:start], result.stdout[start:]

    def last_log(self) -> dict[str, object]:
        """The last rebuild log record."""
        log = self.root / "rebuild_logs" / f"{SESSION}.jsonl"
        rows = [json.loads(line) for line in log.read_text().splitlines() if line]
        return rows[-1]

    def log_reasons(self) -> dict[str, str | None]:
        """Each candidate's drop reason in the last rebuild log record."""
        return {c["belief_id"]: c["reason"] for c in self.last_log()["candidates"]}

    def budget(self, tokens: int) -> None:
        (self.cwd / ".aelfrice.toml").write_text(
            f"[rebuilder]\ntoken_budget = {tokens}\n", encoding="utf-8",
        )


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


def _baseline_shown(baseline: str) -> list[str]:
    return _BASELINE_LOCK_RE.findall(baseline)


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


def test_the_rebuild_block_skips_the_locks_the_baseline_shows(
    sandbox: _Sandbox,
) -> None:
    """Ten locks and 300 session beliefs, at the default budget.

    The baseline shows all ten locks, so the rebuild block repeats none of
    them and spends the room on session beliefs instead.
    """
    _seed_locks(sandbox, 10)
    sandbox.seed([
        _belief(
            f"Harbor crane slot {i} moved north yesterday.",
            locked=False, session_id=SESSION,
        )
        for i in range(300)
    ])
    order = sandbox.locked_ids_in_render_order()
    baseline, block = sandbox.fire_compact_blocks()
    assert _baseline_shown(baseline) == order
    assert _kept_lock_ids(block) == []
    assert not _naming_lines(block)
    session_lines = [
        line for line in _belief_lines(block) if 'locked="false"' in line
    ]
    # Ten 303-character locks rendered again would leave room for two.
    assert len(session_lines) > 10, block[:600]
    reasons = sandbox.log_reasons()
    assert all(reasons[lock_id] == "already_shown" for lock_id in order)
    summary = sandbox.last_log()["pack_summary"]
    assert summary["n_already_shown"] == 10
    assert summary["n_candidates"] == sum(
        summary[k] for k in (
            "n_packed", "n_already_shown", "n_dropped_by_floor",
            "n_dropped_by_dedup", "n_dropped_by_budget",
        )
    )


def test_a_lock_only_store_keeps_its_recent_turns(sandbox: _Sandbox) -> None:
    """Ten locks and nothing else, at the default budget.

    With every lock in the baseline the rebuild block holds no belief, and
    still carries the recent turns.
    """
    _seed_locks(sandbox, 10)
    baseline, block = sandbox.fire_compact_blocks()
    assert len(_baseline_shown(baseline)) == 10
    assert _belief_lines(block) == []
    assert "Each ledger reconcile step writes an audit row." in block


def test_the_sixty_lock_store_accounts_for_each_lock_once(
    sandbox: _Sandbox,
) -> None:
    """The issue's 60-lock store, as the hook prints it.

    The baseline fills nearly all of the shared output limit: it shows some
    locks, names some, and counts the rest. The rebuild block repeats none
    of the locks the baseline shows. This test checks that nothing regresses
    and does not tell the fixed code from main.
    """
    _seed_locks(sandbox, 60)
    baseline, block = sandbox.fire_compact_blocks()
    shown = _baseline_shown(baseline)
    named = _naming_lines(baseline)
    assert len(named) == 1, baseline[-600:]
    more = re.search(r"and (\d+) more", named[0])
    n_named = len(re.findall(r"\b[0-9a-f]{16}\b", named[0]))
    assert len(shown) + n_named + (int(more.group(1)) if more else 0) == 60
    assert [lock_id for lock_id in shown if lock_id in block] == [], block


def test_the_block_names_the_locks_the_budget_left_out(
    sandbox: _Sandbox,
) -> None:
    """Two giant locks the baseline names, against a 500-token budget.

    Neither fits, so the rebuild block keeps none, names both in render
    order, and still prints, though it holds no belief.
    """
    sandbox.budget(500)
    first, second = _giant("a", hour=2), _giant("b", hour=1)
    sandbox.seed([first, second])
    baseline, block = sandbox.fire_compact_blocks()
    assert _baseline_shown(baseline) == []
    assert _kept_lock_ids(block) == []
    assert _naming_lines(block) == [(
        f"  aelfrice: 2 user lock(s) did not fit the rebuild budget and are "
        f"not shown here: {first.id}, {second.id}. Run `aelf locked` to read "
        "every lock."
    )]
    reasons = sandbox.log_reasons()
    assert reasons[first.id] == reasons[second.id] == "budget_exceeded"


def test_the_naming_line_escapes_lock_ids(sandbox: _Sandbox) -> None:
    """A lock id with markup in it can't open an element in the block."""
    sandbox.budget(500)
    odd = replace(_giant("c", hour=1), id="lock<&>id")
    sandbox.seed([odd])
    block = sandbox.fire_compact()
    named = _naming_lines(block)
    assert len(named) == 1, block
    assert "lock&lt;&amp;&gt;id" in named[0]
    assert "<&>" not in named[0]


@pytest.mark.parametrize("word", ["ledger", "台帳"])
def test_a_lock_whose_charge_equals_the_budget_packs(
    sandbox: _Sandbox, word: str,
) -> None:
    """At `used + cost == budget` the lock packs; one token less, it's named.

    The charge counts characters, so a CJK lock costs what an ASCII lock of
    the same length does.
    """
    lock = _giant("d", hour=1, word=word)
    sandbox.seed([lock])
    sandbox.budget(_tokens(lock))
    assert _kept_lock_ids(sandbox.fire_compact()) == [lock.id]
    sandbox.budget(_tokens(lock) - 1)
    block = sandbox.fire_compact()
    assert _kept_lock_ids(block) == []
    assert lock.id in _naming_lines(block)[0]


def test_a_later_lock_that_fits_still_packs(sandbox: _Sandbox) -> None:
    """A lock too large for what is left doesn't shut out a smaller one.

    The baseline's #1639 trim keeps every lock the room holds, in render
    order, and cuts the rest; the rebuild lock lane does the same. At the
    default 4,000 tokens the first giant (5,000) doesn't fit and the second
    (3,000) does. `locked_at` sets the render order, newest first.
    """
    first = _giant("e", hour=2, chars=20_000)
    second = _giant("f", hour=1)
    sandbox.seed([first, second])
    assert sandbox.locked_ids_in_render_order() == [first.id, second.id]
    block = sandbox.fire_compact()
    assert _kept_lock_ids(block) == [second.id]
    named = _naming_lines(block)
    assert len(named) == 1, block
    assert "1 user lock(s)" in named[0] and first.id in named[0]


def test_an_unlocked_copy_of_a_dropped_lock_stays_out(sandbox: _Sandbox) -> None:
    """A lock the budget drops still claims its content hash (#281).

    The second lock lives in the user lock store, so the repository store
    can hold an unlocked copy with the same hash. The copy is a snapshot:
    type-aware compression charges it its first sentence, so it would fit
    where the lock didn't, and show the lock's text as an ordinary belief
    while the naming line says the lock is absent. The budget holds the
    repository lock and not the user lock. The copy shares no word with
    the turns, so the relevance floor admits it.
    """
    first = _giant("g", hour=3)
    second = _giant("h", hour=1, word="paint")
    copy = _snapshot_copy(second)
    sandbox.budget(_tokens(first) + 100)  # room for the copy, not the lock
    sandbox.seed([first, copy])
    sandbox.seed([second], db=sandbox.user_db)
    block = sandbox.fire_compact()
    assert _kept_lock_ids(block) == [first.id]
    assert second.id in _naming_lines(block)[0]
    assert not any(copy.id in line for line in _belief_lines(block)), block


def test_an_unlocked_copy_of_a_shown_lock_stays_out(sandbox: _Sandbox) -> None:
    """A lock the baseline shows claims its content hash too.

    Same kind of copy as above, of a lock short enough for the baseline to
    show. Skipping the lock in the rebuild block must not let its copy in.
    """
    lock = _belief(
        ("Rule two holds. " + "paint quay cranes blue " * 14)[:303],
        locked=True, session_id=None,
    )
    copy = _snapshot_copy(lock)
    sandbox.seed([copy])
    sandbox.seed([lock], db=sandbox.user_db)
    baseline, block = sandbox.fire_compact_blocks()
    assert _baseline_shown(baseline) == [lock.id]
    assert _kept_lock_ids(block) == []
    assert not any(copy.id in line for line in _belief_lines(block)), block


def test_a_reference_lock_in_the_baseline_manifest_is_skipped(
    sandbox: _Sandbox,
) -> None:
    """The baseline lists a reference-tier lock as a manifest line.

    That line carries the topic the rebuild block would render, so the
    rebuild block skips the lock as it skips one the baseline renders.
    """
    lock = replace(
        _belief(_lock_text(0), locked=True, session_id=None),
        lock_tier=LOCK_TIER_REFERENCE,
    )
    sandbox.seed([lock])
    baseline, block = sandbox.fire_compact_blocks()
    assert _baseline_shown(baseline) == []
    assert lock.id in baseline
    assert lock.id not in block
    assert sandbox.log_reasons()[lock.id] == "already_shown"
