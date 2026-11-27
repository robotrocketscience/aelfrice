"""The post-compaction rebuild block's budget, through the shipped hook (#2024).

Each test runs the installed `aelf-session-start-hook` console script with
`source == "compact"` as a child process on a throwaway store. The child's
`HOME` and every store path are pinned to absolute paths under `tmp_path`;
inherited `AELFRICE_*` variables are dropped so nothing reaches a real
store.

* `budget_used` describes the block the hook emits, after `_fit_to_room`
  cut it to the hook's output limit.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from aelfrice.models import LOCK_NONE, LOCK_USER, Belief
from aelfrice.store import MemoryStore

SESSION = "s2024"
_BUDGET_RE = re.compile(r'<retrieved-beliefs budget_used="(\d+)/(\d+)">')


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


class _Sandbox:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.home = self.root / "home"
        self.db = self.root / "memory.db"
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

    def seed(self, beliefs: list[Belief]) -> None:
        store = MemoryStore(str(self.db))
        try:
            with store.transaction():
                for b in beliefs:
                    store.insert_belief(b)
        finally:
            store.close()

    def env(self) -> dict[str, str]:
        env = {
            k: v for k, v in os.environ.items() if not k.startswith("AELFRICE_")
        }
        env.update(
            HOME=str(self.home),
            AELFRICE_DB=str(self.db),
            AELFRICE_USER_DB=str(self.home / "user.db"),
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


@pytest.fixture()
def sandbox(tmp_path: Path) -> _Sandbox:
    return _Sandbox(tmp_path)


def _belief_lines(block: str) -> list[str]:
    return [line for line in block.split("\n") if line.startswith("    <belief ")]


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
