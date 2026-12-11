"""End-to-end smoke tests for the v1.0.x ingest_turn shim."""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from aelfrice.ingest import _ingest_turn, _ingest_turn_ids, ingest_turn
from aelfrice.replay import replay_full_equality
from aelfrice.store import MemoryStore


@pytest.fixture
def store(tmp_path: Path) -> Iterator[MemoryStore]:
    s = MemoryStore(str(tmp_path / "ingest.db"))
    yield s
    s.close()


def test_ingest_turn_returns_zero_for_empty_text(store: MemoryStore) -> None:
    assert ingest_turn(store, "", source="user") == 0


def test_ingest_turn_inserts_factual_sentences(store: MemoryStore) -> None:
    text = (
        "The configuration file lives at /etc/aelfrice/conf. "
        "The default port is 8080 for the dashboard."
    )
    n = ingest_turn(store, text, source="user")
    assert n == 2
    assert store.count_beliefs() == 2


def test_ingest_turn_skips_questions(store: MemoryStore) -> None:
    text = (
        "What is the default port for the dashboard service? "
        "The answer lives in the configuration file at /etc."
    )
    n = ingest_turn(store, text, source="user")
    # Question is skipped (persist=False); statement is kept.
    assert n == 1


def test_ingest_turn_search_finds_ingested_content(store: MemoryStore) -> None:
    ingest_turn(
        store,
        "The Hubble telescope observes galactic supernovae nightly. "
        "Astronomers process the imagery using cluster computing.",
        source="user",
    )
    hits = store.search_beliefs("Hubble", limit=10)
    assert len(hits) == 1
    assert "Hubble" in hits[0].content


def test_ingest_turn_idempotent_on_same_text(store: MemoryStore) -> None:
    text = "The configuration file lives at the default location here."
    ingest_turn(store, text, source="user")
    before = store.count_beliefs()
    ingest_turn(store, text, source="user")
    after = store.count_beliefs()
    assert before == after  # INSERT OR IGNORE prevents duplicates


def test_ingest_turn_stores_and_finds_inline_code_and_urls(store: MemoryStore) -> None:
    """#1874: a search for the command or the link reaches the belief."""
    sentence = (
        "Run `zqtool --frobnicate` and read "
        "https://example.invalid/zqdocs before you tag a widget release."
    )
    _ingest_turn(store, sentence, "transcript", role="user")
    for query in ("zqtool", "frobnicate", "zqdocs"):
        hits = store.search_beliefs(query, limit=10)
        assert [h.content for h in hits] == [sentence], query


@pytest.mark.parametrize(
    ("source", "role"),
    [("session-end", "user"), ("transcript:widget", "user"), ("transcript", None)],
)
def test_only_the_user_transcript_path_keeps_spans(
    store: MemoryStore, source: str, role: str | None,
) -> None:
    """Those rows are agent_inferred, and readers of that origin can't tell them from onboard text."""
    _ingest_turn(store, "Run `zqtool --frobnicate` before the widget release.", source, role=role)
    row = store._conn.execute("SELECT content, origin FROM beliefs").fetchone()  # noqa: SLF001
    assert row[0] == "Run   before the widget release."
    assert row[1] == "agent_inferred"


def test_reingest_after_1874_adds_a_belief_next_to_the_holed_one(
    store: MemoryStore,
) -> None:
    """Id and hash read the exact sentence, so nothing dedupes old against new.

    The holed text stands in for a row a release before #1874 wrote.
    """
    holed = "Run   before you tag a widget release."
    whole = "Run `zqtool --frobnicate` before you tag a widget release."
    _ingest_turn(store, holed, "transcript", role="user")
    _ingest_turn(store, whole, "transcript", role="user")
    _ingest_turn(store, whole, "transcript", role="user")
    assert store.count_beliefs() == 2
    report = replay_full_equality(store)
    assert report.mismatched == 0
    assert report.derived_orphan == 0
    assert report.canonical_orphan == 0


def test_ingest_turn_accepts_session_id_and_source_id(store: MemoryStore) -> None:
    """session_id and source_id are accepted for adapter parity but
    not persisted at v1.0.x — calls must succeed without error."""
    n = ingest_turn(
        store,
        "A meaningful statement here that should be classified factual.",
        source="user",
        session_id="some-session-uuid",
        source_id="S0:turn:3",
    )
    assert n == 1


def test_ingest_turn_stamps_origin_agent_inferred(store: MemoryStore) -> None:
    """Ingested-via-classifier beliefs land with origin=agent_inferred,
    not the model default ORIGIN_UNKNOWN. Regression for #224."""
    ingest_turn(
        store,
        "The default port is 8080 for the dashboard service.",
        source="user",
    )
    hits = store.search_beliefs("dashboard", limit=10)
    assert len(hits) == 1
    assert hits[0].origin == "agent_inferred"


def test_ingest_turn_uses_provided_created_at(store: MemoryStore) -> None:
    ingest_turn(
        store,
        "A meaningful statement here that should be classified factual.",
        source="user",
        created_at="2026-04-27T08:00:00+00:00",
    )
    beliefs = store.search_beliefs("meaningful", limit=10)
    assert len(beliefs) == 1
    assert beliefs[0].created_at == "2026-04-27T08:00:00+00:00"


def test_create_session_returns_handle_with_id(store: MemoryStore) -> None:
    session = store.create_session(model="test", project_context="ctx")
    assert session.id  # non-empty
    assert session.completed_at is None
    assert session.model == "test"


def test_complete_session_is_no_op(store: MemoryStore) -> None:
    """Public v1.0.x complete_session is a terminator with no schema effect."""
    ingest_turn(
        store,
        "The test suite uses pytest with temporary SQLite databases.",
        source="user",
        created_at="2026-04-27T08:00:00+00:00",
    )
    hits = store.search_beliefs("pytest", limit=10)
    assert len(hits) == 1
    before = hits[0]
    session = store.create_session()
    store.complete_session(session.id)
    assert store.count_beliefs() == 1
    assert store.get_belief(before.id) == before


# --- Transcript-noise filter integration -----------------------------------


def test_ingest_turn_ids_filters_transcript_noise_and_keeps_real_sentence(
    store: MemoryStore,
) -> None:
    """A turn containing one sentence from each transcript-noise category
    plus one real sentence produces exactly one derived belief id, and the
    persisted belief's content matches the real sentence.

    Noise sentences used (one per category):
      cat 1 — shell-command shape:       'git checkout main'
      cat 2 — tool-call rendering glyph: '⏺ Bash(git status)'
      cat 3 — pseudo-XML tag:            '<worktree id="1">'
      cat 4 — single-word progress emit: 'Running.'
      cat 5 — agent ack emit:            'Standing by.'
      real  — plain factual prose

    The test uses extract_sentences indirectly through _ingest_turn_ids.
    We build the input as a block of newline-separated strings so that
    each line reaches is_transcript_noise as an independent sentence.
    """
    real_sentence = (
        "The ingest pipeline stores each classified sentence as a belief "
        "in the working memory store."
    )
    # Build a transcript turn: noise lines first, then the real sentence.
    # extract_sentences splits on sentence boundaries; using newlines
    # between the short noise lines ensures they come through as individual
    # sentences rather than being merged with the prose.
    turn_text = (
        "git checkout main\n"
        "⏺ Bash(git status)\n"
        "<worktree id='1'>\n"
        "Running.\n"
        "Standing by.\n"
        + real_sentence
    )
    ids = _ingest_turn_ids(
        store=store,
        text=turn_text,
        source="test",
        session_id="sess-675-test",
    )
    # Exactly one new belief should have been derived (the real sentence).
    assert len(ids) == 1, (
        f"Expected exactly 1 derived belief id, got {len(ids)}: {ids}"
    )
    # The persisted belief content must match the real sentence.
    belief = store.get_belief(ids[0])
    assert belief is not None, "Derived belief id has no matching belief in store."
    assert real_sentence in belief.content, (
        f"Belief content {belief.content!r} does not contain the real sentence."
    )


@pytest.mark.parametrize(
    "prompt",
    [
        "No. Releases must not skip the changelog.",
        "No! The deploy must not run on Fridays.",
        "Nope. Releases must not skip the changelog.",
    ],
)
def test_ingest_turn_preserves_bare_no_announcement_and_types_correction(
    store: MemoryStore, prompt: str,
) -> None:
    """#2066: bare 'No.' / 'No!' before a rule stays attached and types correction."""
    from aelfrice.ingest import _ingest_turn

    res = _ingest_turn(
        store,
        prompt,
        "transcript",
        session_id="sess-2066",
        created_at="2026-06-01T00:00:00Z",
        role="user",
    )
    assert len(res.inserted) == 1
    belief = store.get_belief(res.inserted[0])
    assert belief is not None
    assert belief.content == prompt
    assert belief.type == "correction"
