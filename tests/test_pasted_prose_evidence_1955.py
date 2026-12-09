"""#1955 / #2135: a pasted sentence is not the user's evidence for promotion.

A sentence from a `<pasted_content>` block records no speaker on its
corroboration, adds no restatement event, and is never a reworded-support
supporter, so pasted text can't drive automatic phantom promotion (#1650).
A typed sentence does all three, as the controls show. Every store lives
under `tmp_path`, and the text is synthetic.
"""
from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from aelfrice.ingest import ingest_jsonl
from aelfrice.models import BELIEF_FACTUAL, LOCK_NONE, Belief
from aelfrice.store import MemoryStore
from aelfrice.supports_log import ENV_LOG_REWORDED_SUPPORT

pytestmark = pytest.mark.timeout(60)

SENTENCE = "The widget cache holds forty entries per region."
TARGET = (
    "Our release checklist covers the changelog. "
    "The scanner reliably detects leaked secrets in committed source code."
)
REWORDED = "The scanner detects leaked secrets in source code."


def _paste(body: str) -> str:
    return f'<pasted_content id="p9">\n{body}\n</pasted_content id="p9">'


@pytest.fixture(autouse=True)
def _pinned_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AELFRICE_DOTDIR", str(tmp_path / "dotdir"))
    monkeypatch.setenv("AELFRICE_DB", str(tmp_path / "pinned.db"))
    monkeypatch.delenv(ENV_LOG_REWORDED_SUPPORT, raising=False)
    work = tmp_path / "proc-cwd"
    work.mkdir()
    monkeypatch.chdir(work)


@pytest.fixture
def store(tmp_path: Path) -> Iterator[MemoryStore]:
    s = MemoryStore(str(tmp_path / "ev.db"))
    yield s
    s.close()


def _ingest(store: MemoryStore, tmp_path: Path, *records: tuple[str, str, str]) -> None:
    """Ingest `(session, ts, text)` user records through `ingest_jsonl`."""
    log = tmp_path / "turns.jsonl"
    log.write_text("".join(
        json.dumps({"schema_version": 1, "role": "user", "session_id": sid,
                    "ts": ts, "text": text}) + "\n"
        for sid, ts, text in records
    ), encoding="utf-8")
    ingest_jsonl(store, log)


def _belief_id(store: MemoryStore, content: str) -> str:
    row = store._conn.execute(  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
        "SELECT id FROM beliefs WHERE content = ?", (content,)).fetchone()
    assert row is not None
    return str(row[0])


@pytest.mark.parametrize(("second", "expected"), [
    (SENTENCE, [("s2", "user")]),
    (_paste(SENTENCE), []),
])
def test_a_pasted_restatement_is_not_a_user_corroboration(
    store: MemoryStore, tmp_path: Path, second: str, expected: list[tuple[str, str]],
) -> None:
    """The typed case is the control."""
    _ingest(store, tmp_path,
            ("s1", "2026-11-20T10:00:00Z", SENTENCE),
            ("s2", "2026-11-20T11:00:00Z", second))
    bid = _belief_id(store, SENTENCE)
    users = [(sid, "user") for sid, _ts in store.user_corroborations(bid)]
    assert users == expected


@pytest.mark.parametrize(("text", "events"), [(SENTENCE, 1), (_paste(SENTENCE), 0)])
def test_a_pasted_twin_adds_no_restatement_event(
    store: MemoryStore, tmp_path: Path, text: str, events: int,
) -> None:
    """A phantom with the same text counts the user's typed twin only."""
    _ingest(store, tmp_path, ("s1", "2026-11-20T10:00:00Z", text))
    assert len(store.restatement_events(SENTENCE, exclude_id="phantom")) == events


@pytest.mark.parametrize(("text", "logged"), [(REWORDED, 1), (_paste(REWORDED), 0)])
def test_a_pasted_sentence_feeds_no_reworded_support(
    store: MemoryStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    text: str, logged: int,
) -> None:
    monkeypatch.setenv(ENV_LOG_REWORDED_SUPPORT, "1")
    store.insert_belief(Belief(
        id="p1", content=TARGET, content_hash="h_p1", alpha=1.0, beta=1.0,
        type=BELIEF_FACTUAL, lock_level=LOCK_NONE, locked_at=None,
        created_at="2026-10-01T00:00:00Z", last_retrieved_at=None,
        session_id="s1", origin="agent_inferred",
    ))
    _ingest(store, tmp_path, ("s2", "2026-11-20T10:00:00Z", text))
    rows = store._conn.execute(  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
        "SELECT count(*) FROM belief_support_evidence").fetchone()[0]
    assert rows == logged
