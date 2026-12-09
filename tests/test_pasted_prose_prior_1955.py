"""#1955 / #2135: a sentence from a paste in a user turn gets the agent prior.

The host wraps a paste it collapses to a placeholder in `<pasted_content>`
tags. Ingest still stores the prose inside (#1691 drops only the output
lines), but each sentence found only in a paste is logged with
`META_PASTED`, and `derive()` gives it the deflated agent prior and
`agent_inferred` origin. What the user typed keeps the #888 user prior and
`user_transcript` origin. A short paste the host leaves untagged can't be
told from typing, so it keeps the user prior.

Every store lives under `tmp_path`, and the text is synthetic.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from aelfrice import ingest as ingest_module
from aelfrice.classification_core import get_source_adjusted_prior
from aelfrice.derivation import META_PASTED, DerivationInput, derive
from aelfrice.ingest import (
    _ingest_turn,  # pyright: ignore[reportPrivateUsage]
    _parse_jsonl_user_turn,  # pyright: ignore[reportPrivateUsage]
    _user_speech,  # pyright: ignore[reportPrivateUsage]
    _user_speech_parts,  # pyright: ignore[reportPrivateUsage]
    ingest_jsonl,
)
from aelfrice.models import (
    BELIEF_CORRECTION,
    BELIEF_FACTUAL,
    BELIEF_PREFERENCE,
    BELIEF_REQUIREMENT,
    INGEST_SOURCE_TRANSCRIPT,
    ORIGIN_AGENT_INFERRED,
    ORIGIN_USER_TRANSCRIPT,
)
from aelfrice.noise_filter import paste_fields
from aelfrice.replay import replay_full_equality
from aelfrice.store import MemoryStore

TYPED = "The widget cache holds forty entries per region."
TYPED_AFTER = "The nightly export finishes before six in the morning."
PASTED = "The gadget queue drains every ninety seconds on staging."
PASTED_TWO = "The sprocket service retries a failed write four times."
GIT_LINE = "On branch main"

USER_FACTUAL = (ORIGIN_USER_TRANSCRIPT, 3.0, 1.0)
AGENT_FACTUAL = (ORIGIN_AGENT_INFERRED, 0.6, 1.0)


def _collapsed(body: str, pid: str = "7f3a") -> str:
    """A paste as the host writes one it collapses: the id on both tags."""
    return f'<pasted_content id="{pid}">\n{body}\n</pasted_content id="{pid}">'


def _derive(
    raw_meta: dict[str, object],
    *,
    raw_text: str = TYPED,
) -> tuple[str, float, float]:
    out = derive(DerivationInput(
        raw_text=raw_text, source_kind=INGEST_SOURCE_TRANSCRIPT,
        source_path="transcript", raw_meta=raw_meta,
        ts="2026-11-20T00:00:00Z",
    ))
    assert out.belief is not None
    return out.belief.origin, round(out.belief.alpha, 6), round(out.belief.beta, 6)


def _rows(store: MemoryStore) -> dict[str, tuple[str, float, float]]:
    rows = store._conn.execute(  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
        "SELECT content, origin, alpha, beta FROM beliefs").fetchall()
    return {
        str(r[0]): (str(r[1]), round(float(r[2]), 6), round(float(r[3]), 6))
        for r in rows
    }


def _ingest(tmp_path: Path, text: str) -> dict[str, tuple[str, float, float]]:
    rec = {"schema_version": 1, "role": "user", "session_id": "s1",
           "ts": "2026-11-20T10:00:00Z", "text": text}
    log = tmp_path / "turns.jsonl"
    log.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    store = MemoryStore(str(tmp_path / "memory.db"))
    try:
        ingest_jsonl(store, log)
        return _rows(store)
    finally:
        store.close()


@pytest.mark.timeout(30)
def test_a_row_without_the_marker_keeps_the_user_prior() -> None:
    """Control for the next test: the same row, unmarked."""
    assert _derive({"role": "user"}) == USER_FACTUAL


@pytest.mark.timeout(30)
def test_a_marked_row_takes_the_agent_prior() -> None:
    assert _derive({"role": "user", META_PASTED: True}) == AGENT_FACTUAL


@pytest.mark.timeout(30)
@pytest.mark.parametrize(("sentence", "expected_type"), [
    ("The widget cache holds forty entries per region.", BELIEF_FACTUAL),
    ("All worker processes must emit structured audit logs.", BELIEF_REQUIREMENT),
    ("We always use immutable snapshots for nightly exports.", BELIEF_PREFERENCE),
    ("Actually, the billing queue retries four times, not three.", BELIEF_CORRECTION),
])
def test_pasted_marker_applies_agent_prior_scaling_across_belief_types(
    sentence: str, expected_type: str,
) -> None:
    """Each belief type gets `get_source_adjusted_prior(type, 'transcript')`."""
    user_alpha, user_beta = get_source_adjusted_prior(expected_type, "user")
    agent_alpha, agent_beta = get_source_adjusted_prior(expected_type, "transcript")
    assert agent_alpha < user_alpha
    assert _derive({"role": "user"}, raw_text=sentence) == (
        ORIGIN_USER_TRANSCRIPT, round(user_alpha, 6), round(user_beta, 6),
    )
    assert _derive({"role": "user", META_PASTED: True}, raw_text=sentence) == (
        ORIGIN_AGENT_INFERRED, round(agent_alpha, 6), round(agent_beta, 6),
    )


@pytest.mark.timeout(30)
def test_only_true_marks_a_row_pasted() -> None:
    """A non-boolean or non-True marker reads as typed."""
    assert _derive({"role": "user", META_PASTED: "yes"}) == USER_FACTUAL
    assert _derive({"role": "user", META_PASTED: 1}) == USER_FACTUAL
    assert _derive({"role": "user", META_PASTED: False}) == USER_FACTUAL


@pytest.mark.timeout(30)
def test_the_speech_is_the_typed_text_with_each_paste_put_back() -> None:
    """`_user_speech` returns what it did before the split, so `turn_sha` and
    `user_turn_key` don't move. Output lines in a paste still go (#1691)."""
    text = f"{TYPED}\n{_collapsed(GIT_LINE + chr(10) + PASTED)}\n{TYPED_AFTER}"
    assert _user_speech(text) == f"{TYPED}\n\n{PASTED}\n{TYPED_AFTER}"
    parts = _user_speech_parts(text)
    assert parts is not None
    assert parts.speech == _user_speech(text)
    assert parts.typed == f"{TYPED}\n\n{TYPED_AFTER}"
    assert parts.pasted == (f"\n{PASTED}",)


@pytest.mark.timeout(30)
def test_parse_jsonl_user_turn_carries_speech_parts() -> None:
    """`JsonlUserTurn.parts` separates typed speech from host-written pastes."""
    text = f"{TYPED}\n{_collapsed(PASTED)}\n{TYPED_AFTER}"
    raw = json.dumps({
        "schema_version": 1, "role": "user", "session_id": "s1",
        "ts": "2026-11-20T10:00:00Z", "text": text,
    })
    turn, _ = _parse_jsonl_user_turn(raw, capture_print_mode=False)
    assert turn is not None
    assert turn.parts is not None
    assert turn.parts.speech == turn.speech
    assert turn.parts.typed == f"{TYPED}\n\n{TYPED_AFTER}"
    assert turn.parts.pasted == (f"\n{PASTED}",)


@pytest.mark.timeout(60)
def test_typed_and_pasted_text_in_one_turn_get_their_own_priors(
    tmp_path: Path,
) -> None:
    """A collapsed paste with the host's tags."""
    rows = _ingest(tmp_path, f"{TYPED}\n{_collapsed(PASTED)}")
    assert rows == {TYPED: USER_FACTUAL, PASTED: AGENT_FACTUAL}


@pytest.mark.timeout(60)
def test_a_pasted_span_is_stored_and_not_classified(tmp_path: Path) -> None:
    """A pasted sentence keeps its inline code in the store, and the
    classifier reads it without the code, as for a typed one (#1874). The
    keyword inside the span would make it a requirement."""
    span = "The log line `you must restart the worker` shows up after a deploy."
    rows = _ingest(tmp_path, f"{TYPED}\n{_collapsed(span)}")
    assert rows == {TYPED: USER_FACTUAL, span: AGENT_FACTUAL}


@pytest.mark.timeout(60)
def test_an_untagged_short_paste_keeps_the_user_prior(tmp_path: Path) -> None:
    """A paste the host doesn't collapse arrives as plain text, and reads as
    typed."""
    rows = _ingest(tmp_path, f"{TYPED}\n{PASTED}")
    assert rows == {TYPED: USER_FACTUAL, PASTED: USER_FACTUAL}


@pytest.mark.timeout(60)
def test_mixed_typed_and_pasted_sentences(tmp_path: Path) -> None:
    """Typed text on both sides of two pastes, and one paste that repeats a
    sentence the user typed."""
    text = (
        f"{TYPED}\n"
        f"{_collapsed(PASTED + ' ' + TYPED, pid='a1')}\n"
        f"{TYPED_AFTER}\n"
        f"{_collapsed(PASTED_TWO, pid='b2')}"
    )
    rows = _ingest(tmp_path, text)
    assert rows == {
        TYPED: USER_FACTUAL,
        TYPED_AFTER: USER_FACTUAL,
        PASTED: AGENT_FACTUAL,
        PASTED_TWO: AGENT_FACTUAL,
    }


@pytest.mark.timeout(30)
@pytest.mark.parametrize("text", [
    f"{TYPED}\n{_collapsed(PASTED)}",
    f"{_collapsed(PASTED)}\n{TYPED}\n{_collapsed(PASTED_TWO, pid='9b')}",
    f'{TYPED} <pasted_content id="a">{PASTED} <pasted_content id="b">{PASTED_TWO}'
    f'</pasted_content id="a"> {TYPED_AFTER}',
    f'{TYPED}\n</pasted_content id="d4">\n{TYPED_AFTER}',
    f"<system-reminder>\n{_collapsed(PASTED)}\n</system-reminder>\n{TYPED}",
    f"{TYPED}\n{_collapsed(GIT_LINE)}",
    # Tag names whose letters fold to ASCII (long s, Kelvin sign, dotless i).
    f"<\u017fystem-reminder>\n{_collapsed(PASTED)}\n</system-reminder>\n{TYPED}",
    f"{TYPED}\n<tas\u212a-id>\n{_collapsed(PASTED)}\n</task-id>\n{_collapsed(PASTED_TWO)}",
    f"{TYPED}\n<task-notificat\u0131on>\n{_collapsed(PASTED)}",
    f"{TYPED}\n{_collapsed(PASTED)}\n</\u017ftatus>\n{TYPED_AFTER}",
])
def test_host_written_pastes_agree_with_the_logger_paste_count(text: str) -> None:
    """For blocks the host wrote, ingest's pasted parts and the logger's
    `paste_blocks` read one segmentation and give the same count, a nested
    opener, a paste inside a reminder, and non-ASCII tag names included."""
    parts = _user_speech_parts(text)
    assert parts is not None
    assert len(parts.pasted) == paste_fields(text)[0]


@pytest.mark.timeout(30)
@pytest.mark.parametrize(("text", "logged"), [
    (f'{TYPED}\n<pasted_content id="c3">\n{PASTED}', 1),
    (f"{TYPED}\n<pasted_content>\n{PASTED}\n</pasted_content>", 1),
    (f'{TYPED} <pasted_content id="a">{PASTED}</pasted_content id="b"> {TYPED_AFTER}', 1),
    (f"Ingest reads the `<pasted_content>` tag the host writes. {PASTED}", 1),
])
def test_only_host_written_pastes_take_the_agent_prior(text: str, logged: int) -> None:
    """The logger counts every opener as a paste, to the end of the record
    when it never closes (operator ruling). For the prior only a block whose
    opener and closer carry one id is pasted, so the two counts differ here."""
    parts = _user_speech_parts(text)
    assert parts is not None
    assert paste_fields(text)[0] == logged
    assert parts.pasted == ()


@pytest.mark.timeout(30)
def test_a_nested_opener_keeps_one_paste() -> None:
    """The text after a nested opener is more of the same paste."""
    text = (f'{TYPED} <pasted_content id="a">{PASTED} <pasted_content id="b">'
            f'{PASTED_TWO}</pasted_content id="a"> {TYPED_AFTER}')
    parts = _user_speech_parts(text)
    assert parts is not None
    assert parts.pasted == (f"{PASTED} {PASTED_TWO}",)
    assert parts.typed == f"{TYPED}  {TYPED_AFTER}"


@pytest.mark.timeout(60)
def test_an_unclosed_paste_reads_as_typed(tmp_path: Path) -> None:
    """A typed opener with no closer must not take the words after it."""
    text = f'{TYPED}\n<pasted_content id="c3">\n{PASTED}\n{PASTED_TWO}'
    rows = _ingest(tmp_path, text)
    assert rows == {
        TYPED: USER_FACTUAL,
        PASTED: USER_FACTUAL,
        PASTED_TWO: USER_FACTUAL,
    }


@pytest.mark.timeout(60)
@pytest.mark.parametrize("text", [
    f"Ingest reads the `<pasted_content>` tag the host writes. {PASTED}",
    f"Why does `</pasted_content>` show up in the log? {PASTED}",
    f"The host wraps it as `<pasted_content>` and `</pasted_content>` in the prompt. {PASTED}",
])
def test_a_typed_mention_of_the_tag_keeps_the_user_prior(
    tmp_path: Path, text: str,
) -> None:
    """A tag you type in a sentence, in backticks or not, takes no words with it."""
    rows = _ingest(tmp_path, text)
    assert rows[PASTED] == USER_FACTUAL
    assert all(v == USER_FACTUAL for v in rows.values())


@pytest.mark.timeout(60)
def test_a_stray_closing_tag_marks_nothing(tmp_path: Path) -> None:
    """A closing tag with no opener is dropped, and the text after it is typed."""
    rows = _ingest(tmp_path, f'{TYPED}\n</pasted_content id="d4">\n{TYPED_AFTER}')
    assert rows == {TYPED: USER_FACTUAL, TYPED_AFTER: USER_FACTUAL}


@pytest.mark.timeout(60)
def test_a_replaced_speech_cut_reads_every_sentence_as_typed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When `_user_speech` and the parts disagree, the parts are dropped."""
    real = ingest_module._user_speech  # pyright: ignore[reportPrivateUsage]

    def longer(text: str) -> str:
        return f"{real(text)}\n{TYPED_AFTER}"

    monkeypatch.setattr(ingest_module, "_user_speech", longer)
    rows = _ingest(tmp_path, f"{TYPED}\n{_collapsed(PASTED)}")
    assert rows == {
        TYPED: USER_FACTUAL, PASTED: USER_FACTUAL, TYPED_AFTER: USER_FACTUAL,
    }


@pytest.mark.timeout(60)
def test_a_user_turn_without_parts_reads_as_typed(tmp_path: Path) -> None:
    """A caller that passes no parts marks nothing, even on a user turn whose
    text holds a sentence that came from a paste."""
    store = MemoryStore(str(tmp_path / "memory.db"))
    try:
        _ingest_turn(store, f"{TYPED} {PASTED}", source="transcript",
                     session_id="s1", created_at="2026-11-20T10:00:00Z",
                     role="user")
        rows = _rows(store)
    finally:
        store.close()
    assert rows == {TYPED: USER_FACTUAL, PASTED: USER_FACTUAL}


@pytest.mark.timeout(60)
def test_replay_rederives_a_pasted_row_without_drift(tmp_path: Path) -> None:
    """The marker rides in the log row, so `aelf doctor --replay` gets the
    same origin and prior back."""
    rec = {"schema_version": 1, "role": "user", "session_id": "s1",
           "ts": "2026-11-20T10:00:00Z", "text": f"{TYPED}\n{_collapsed(PASTED)}"}
    log = tmp_path / "turns.jsonl"
    log.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    store = MemoryStore(str(tmp_path / "memory.db"))
    try:
        ingest_jsonl(store, log)
        assert _rows(store)[PASTED] == AGENT_FACTUAL
        assert replay_full_equality(store).has_drift is False
    finally:
        store.close()
