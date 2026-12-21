"""Regression tests for #2214: conversational noise, ack-lead ordering, XML/fence ordering, and ID-less ledger resets."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

import aelfrice.hook as hook_mod
from aelfrice.extraction import extract_sentences, sentence_forms
from aelfrice.ingest import ingest_jsonl, ingest_turn_result
from aelfrice.injection_ledger import (
    read_seen_beliefs,
    record_seen_beliefs,
    reset_seen_beliefs,
)
from aelfrice.store import MemoryStore
from aelfrice.transcript_logger import main as transcript_logger_main


def _ingest_pairs(store: MemoryStore, text: str) -> list[tuple[str, str]]:
    res = ingest_turn_result(
        store,
        text,
        "transcript",
        session_id="sess-2214",
        created_at="2026-12-20T00:00:00Z",
        role="user",
    )
    out: list[tuple[str, str]] = []
    for bid in res.inserted:
        belief = store.get_belief(bid)
        assert belief is not None
        out.append((belief.type, belief.content))
    return out


def _setup_isolated_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> Path:
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    db = tmp_path / "repo" / "memory.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("AELFRICE_DB", str(db))
    monkeypatch.setenv("AELFRICE_USER_DB", str(home / ".aelfrice" / "user" / "memory.db"))
    monkeypatch.delenv("AELFRICE_SKIP_SEEN_BELIEFS", raising=False)
    return db


# --- Bug 1: conversational prompts, status checks, and bare turn imperatives ---


@pytest.mark.parametrize(
    "prompt",
    [
        "whats the status of the task tracker",
        "what's the status of the rollout",
        "what is the status of the migration",
        "any updates on the deployment",
        "where are we on the release checklist",
        "ok im in the new plain terminal session.",
        "ok i'm in the new terminal window.",
        "i'm back now.",
        "proceed with the vm work",
        "continue with the deploy",
        "go ahead and run it",
        "ok go ahead and deploy it.",
        "please proceed with the migration",
        "good keep going",
        "go for it",
    ],
)
def test_conversational_noise_filtered_from_ingest(prompt: str) -> None:
    store = MemoryStore(":memory:")
    try:
        assert _ingest_pairs(store, prompt) == []
    finally:
        store.close()


@pytest.mark.parametrize(
    "statement",
    [
        "Release signoff requires written approval.",
        "Never force-push to main.",
        "Always run tests on archon.",
        "Use PostgreSQL for billing.",
        "Proceed only after written approval is recorded.",
        "I prefer using zsh in my terminal session.",
        "Status: all integration tests passed on main.",
    ],
)
def test_real_rules_and_facts_survive_conversational_filter(statement: str) -> None:
    store = MemoryStore(":memory:")
    try:
        pairs = _ingest_pairs(store, statement)
        assert len(pairs) == 1
        assert pairs[0][1] == statement
    finally:
        store.close()


def test_conversational_noise_filtered_in_ingest_jsonl(tmp_path: Path) -> None:
    jsonl = tmp_path / "turns.jsonl"
    jsonl.write_text(
        "\n".join(
            [
                json.dumps({"role": "user", "text": "whats the status of the task tracker", "session_id": "s1"}),
                json.dumps({"role": "user", "text": "ok im in the new plain terminal session.", "session_id": "s1"}),
                json.dumps({"role": "user", "text": "proceed with the vm work", "session_id": "s1"}),
                json.dumps({"role": "user", "text": "Release signoff requires written approval.", "session_id": "s1"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    store = MemoryStore(":memory:")
    try:
        res = ingest_jsonl(store, jsonl)
        assert res.beliefs_inserted == 1
        beliefs = [store.get_belief(bid) for bid in store.list_belief_ids()]
        assert [(b.type, b.content) for b in beliefs if b is not None] == [
            ("factual", "Release signoff requires written approval."),
        ]
    finally:
        store.close()


# --- Bug 2: adjacent acknowledgments joined before acknowledgment filtering ---


@pytest.mark.parametrize(
    "text",
    [
        "Nope.\nSounds good.",
        "Nope. Sounds good.",
        "No.\nSounds good.",
        "Nope.\nNo problem.",
        "Nope.\nReady when you are.",
        "No.\nGot it.",
    ],
)
def test_bare_correction_lead_plus_acknowledgment_produces_nothing(text: str) -> None:
    assert extract_sentences(text) == []
    store = MemoryStore(":memory:")
    try:
        assert _ingest_pairs(store, text) == []
    finally:
        store.close()


def test_bare_correction_lead_plus_rule_stays_correction() -> None:
    text = "Nope.\nRelease signoff requires written approval."
    store = MemoryStore(":memory:")
    try:
        assert _ingest_pairs(store, text) == [
            ("correction", "Nope. Release signoff requires written approval."),
        ]
    finally:
        store.close()


def test_dropped_ack_clears_pending_lead_before_following_sentence() -> None:
    text = "Nope.\nSounds good.\nRelease signoff requires written approval."
    store = MemoryStore(":memory:")
    try:
        assert _ingest_pairs(store, text) == [
            ("factual", "Release signoff requires written approval."),
        ]
    finally:
        store.close()


def test_bare_correction_lead_with_inline_code_after_dropped_ack_keeps_span_parity() -> None:
    text = "First `alpha` note.\nNope.\nSounds good.\nUse `pytest` for verification."
    forms = sentence_forms(text)
    assert [f.whole for f in forms] == [
        "First `alpha` note.",
        "Use `pytest` for verification.",
    ]
    assert [f.holed for f in forms] == [
        "First   note.",
        "Use   for verification.",
    ]


# --- Bug 3: unmatched Markdown code fence inside hook XML ---


def test_unmatched_fence_inside_belief_xml_does_not_swallow_prose() -> None:
    text = (
        "<belief>\n"
        "```text\n"
        "</belief>\n"
        "Release signoff requires written approval.\n"
        "```\n"
        "This example must be dropped.\n"
        "```\n"
    )
    store = MemoryStore(":memory:")
    try:
        assert _ingest_pairs(store, text) == [
            ("factual", "Release signoff requires written approval."),
        ]
    finally:
        store.close()


def test_paired_fenced_xml_examples_remain_ignored() -> None:
    text = (
        "```xml\n"
        "<belief>\n"
        "```\n"
        "Release signoff requires written approval.\n"
        "```xml\n"
        "</belief>\n"
        "```"
    )
    store = MemoryStore(":memory:")
    try:
        assert _ingest_pairs(store, text) == [
            ("factual", "Release signoff requires written approval."),
        ]
    finally:
        store.close()


def test_nested_hook_xml_with_unmatched_fence_drops_block_and_keeps_prose() -> None:
    text = (
        "<aelfrice-memory>\n"
        "<belief id=\"abc\">\n"
        "```python\n"
        "</belief>\n"
        "</aelfrice-memory>\n"
        "Release signoff requires written approval.\n"
        "```\n"
        "This fenced example must be dropped.\n"
        "```\n"
    )
    store = MemoryStore(":memory:")
    try:
        assert _ingest_pairs(store, text) == [
            ("factual", "Release signoff requires written approval."),
        ]
    finally:
        store.close()


def test_mid_sentence_belief_tag_mention_is_preserved() -> None:
    text = "The parser inspects <belief> tags and </belief> tags in unit tests."
    store = MemoryStore(":memory:")
    try:
        assert _ingest_pairs(store, text) == [("factual", text)]
    finally:
        store.close()


# --- Bug 4: ID-less lifecycle events must not globally wipe seen-belief sets ---


def test_pre_compact_without_session_id_preserves_other_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _setup_isolated_env(tmp_path, monkeypatch)
    record_seen_beliefs("lead", ["lead-hit"])
    record_seen_beliefs("worker", ["worker-hit"])

    payload = json.dumps(
        {
            "transcript_path": str(tmp_path / "missing.jsonl"),
            "cwd": str(tmp_path),
            "hook_event_name": "PreCompact",
        }
    )
    rc = hook_mod.pre_compact(
        stdin=io.StringIO(payload), stdout=io.StringIO(), stderr=io.StringIO(),
    )
    assert rc == 0
    assert read_seen_beliefs("lead") == frozenset({"lead-hit"})
    assert read_seen_beliefs("worker") == frozenset({"worker-hit"})


@pytest.mark.parametrize("session_id", [None, "", "   "])
def test_session_start_without_session_id_preserves_other_sessions(
    session_id: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _setup_isolated_env(tmp_path, monkeypatch)
    record_seen_beliefs("lead", ["lead-hit"])
    record_seen_beliefs("worker", ["worker-hit"])

    raw_payload: dict[str, object] = {
        "source": "startup",
        "cwd": str(tmp_path),
        "hook_event_name": "SessionStart",
    }
    if session_id is not None:
        raw_payload["session_id"] = session_id

    rc = hook_mod.session_start(
        stdin=io.StringIO(json.dumps(raw_payload)),
        stdout=io.StringIO(),
        stderr=io.StringIO(),
    )
    assert rc == 0
    assert read_seen_beliefs("lead") == frozenset({"lead-hit"})
    assert read_seen_beliefs("worker") == frozenset({"worker-hit"})


@pytest.mark.parametrize("event_name", ["PreCompact", "PostCompact"])
@pytest.mark.parametrize("session_id", [None, "", "   "])
def test_transcript_logger_compaction_without_session_id_preserves_other_sessions(
    event_name: str,
    session_id: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _setup_isolated_env(tmp_path, monkeypatch)
    record_seen_beliefs("lead", ["lead-hit"])
    record_seen_beliefs("worker", ["worker-hit"])

    raw_payload: dict[str, object] = {
        "transcript_path": str(tmp_path / "missing.jsonl"),
        "cwd": str(tmp_path),
        "hook_event_name": event_name,
    }
    if session_id is not None:
        raw_payload["session_id"] = session_id

    rc = transcript_logger_main(
        stdin=io.StringIO(json.dumps(raw_payload)),
        stdout=io.StringIO(),
        stderr=io.StringIO(),
    )
    assert rc == 0
    assert read_seen_beliefs("lead") == frozenset({"lead-hit"})
    assert read_seen_beliefs("worker") == frozenset({"worker-hit"})


def test_reset_seen_beliefs_requires_explicit_clear_all_for_global_wipe(
    tmp_path: Path,
) -> None:
    path = tmp_path / "session_seen_beliefs.json"
    record_seen_beliefs("lead", ["lead-hit"], path=path)
    record_seen_beliefs("worker", ["worker-hit"], path=path)

    assert reset_seen_beliefs(None, path=path) is True
    assert reset_seen_beliefs("", path=path) is True
    assert read_seen_beliefs("lead", path=path) == frozenset({"lead-hit"})
    assert read_seen_beliefs("worker", path=path) == frozenset({"worker-hit"})

    assert reset_seen_beliefs("lead", path=path) is True
    assert read_seen_beliefs("lead", path=path) == frozenset()
    assert read_seen_beliefs("worker", path=path) == frozenset({"worker-hit"})

    assert reset_seen_beliefs(clear_all=True, path=path) is True
    assert read_seen_beliefs("worker", path=path) == frozenset()


@pytest.mark.parametrize(
    "text",
    [
        "Proceed with deployment only after written approval.",
        "Continue with exponential backoff until the server recovers.",
        "I'm on a Linux machine with no internet.",
    ],
)
def test_durable_conditional_imperatives_and_env_facts_preserved(text: str) -> None:
    results = _ingest_pairs(MemoryStore(":memory:"), text)
    assert len(results) == 1
    assert results[0][1] == text


@pytest.mark.parametrize(
    "text",
    [
        "whats the status of config.toml",
        "im in the terminal",
    ],
)
def test_dotted_status_question_and_short_terminal_remark_filtered(text: str) -> None:
    assert _ingest_pairs(MemoryStore(":memory:"), text) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Nope.\nNo network calls", "Nope. No network calls"),
        ("Nope.\nNo force pushes", "Nope. No force pushes"),
    ],
)
def test_bare_lead_preserves_unpunctuated_prohibition(text: str, expected: str) -> None:
    results = _ingest_pairs(MemoryStore(":memory:"), text)
    assert results == [("correction", expected)]


@pytest.mark.parametrize(
    "text",
    [
        "<belief/>\nRelease signoff requires written approval.\n<belief>Example.</belief>",
        "````xml\n<belief>\n````\nRelease signoff requires written approval.\n````xml\n</belief>\n````",
        "~~~xml\n<belief>\n~~~\nRelease signoff requires written approval.\n~~~xml\n</belief>\n~~~",
        "<belief>\n<belief>Inner example.</belief>\n```text\n</belief>\nRelease signoff requires written approval.\n```\nThis example must be dropped.\n```\n",
    ],
)
def test_hook_xml_edge_cases_preserve_release_requirement(text: str) -> None:
    results = _ingest_pairs(MemoryStore(":memory:"), text)
    assert ("factual", "Release signoff requires written approval.") in results
    assert all("dropped" not in content for _, content in results)


def test_compaction_preserves_whitespace_padded_session_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _setup_isolated_env(tmp_path, monkeypatch)
    record_seen_beliefs("lead", ["lead-hit"])
    record_seen_beliefs(" lead ", ["padded-hit"])

    raw_payload: dict[str, object] = {
        "transcript_path": str(tmp_path / "missing.jsonl"),
        "cwd": str(tmp_path),
        "hook_event_name": "PreCompact",
        "session_id": " lead ",
    }
    rc = transcript_logger_main(
        stdin=io.StringIO(json.dumps(raw_payload)),
        stdout=io.StringIO(),
        stderr=io.StringIO(),
    )
    assert rc == 0
    assert read_seen_beliefs("lead") == frozenset({"lead-hit"})
    assert read_seen_beliefs(" lead ") == frozenset()
