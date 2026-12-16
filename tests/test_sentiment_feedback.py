"""sentiment_feedback module — detection, escalator, application, config.

Unit tests only. The bench-gate accuracy test against the labeled
corpus lives at tests/bench_gate/test_sentiment.py.
"""
from __future__ import annotations

import os
from typing import Iterator, cast

import pytest

from aelfrice import sentiment_feedback as sf

from aelfrice.feedback import apply_feedback
from aelfrice.models import BELIEF_FACTUAL, LOCK_NONE, LOCK_USER, Belief
from aelfrice.sentiment_feedback import (
    AMPLIFIED_VALENCE,
    BASE_VALENCE,
    CORRECTION_FREQ_THRESHOLD,
    ENV_SENTIMENT,
    ENV_SENTIMENT_NEGATIVE,
    ESCALATED_NEGATIVE_VALENCE,
    MAX_PROMPT_CHARS,
    NEGATIVE,
    POSITIVE,
    SENTIMENT_INFERRED_SOURCE,
    SentimentSignal,
    apply_sentiment_to_pending,
    classify,
    count_relay_sentiment_audit_events,
    detect_correction_frequency,
    detect_sentiment,
    is_enabled,
    is_negative_enabled,
)
from aelfrice.store import MemoryStore


# --- Fixtures ------------------------------------------------------------


def _mk(
    bid: str,
    alpha: float = 1.0,
    beta: float = 1.0,
    *,
    lock_level: str = LOCK_NONE,
) -> Belief:
    return Belief(
        id=bid,
        content=f"belief {bid}",
        content_hash=f"h_{bid}",
        alpha=alpha,
        beta=beta,
        type=BELIEF_FACTUAL,
        lock_level=lock_level,
        locked_at="2026-04-26T00:00:00Z" if lock_level == LOCK_USER else None,
        created_at="2026-04-26T00:00:00Z",
        last_retrieved_at=None,
    )


@pytest.fixture
def store() -> MemoryStore:
    s = MemoryStore(":memory:")
    s.insert_belief(_mk("b1"))
    s.insert_belief(_mk("b2"))
    s.insert_belief(_mk("b3"))
    return s


@pytest.fixture
def clean_env() -> Iterator[None]:
    """Snapshot + restore the sentiment env vars around each test."""
    saved_negative = os.environ.pop(ENV_SENTIMENT_NEGATIVE, None)
    saved = os.environ.pop(ENV_SENTIMENT, None)
    try:
        yield
    finally:
        if saved_negative is None:
            os.environ.pop(ENV_SENTIMENT_NEGATIVE, None)
        else:
            os.environ[ENV_SENTIMENT_NEGATIVE] = saved_negative
        if saved is None:
            os.environ.pop(ENV_SENTIMENT, None)
        else:
            os.environ[ENV_SENTIMENT] = saved


# --- detect_sentiment: positive base patterns ----------------------------


def test_detect_ok_good_returns_positive() -> None:
    s = detect_sentiment("ok good")
    assert s is not None and s.sentiment == POSITIVE


def test_detect_thanks_returns_positive() -> None:
    s = detect_sentiment("thanks for the fix")
    assert s is not None and s.sentiment == POSITIVE


def test_detect_looks_good_returns_positive() -> None:
    s = detect_sentiment("looks good")
    assert s is not None and s.sentiment == POSITIVE


# --- detect_sentiment: negative base patterns ----------------------------


def test_detect_no_returns_negative() -> None:
    s = detect_sentiment("no")
    assert s is not None and s.sentiment == NEGATIVE


def test_detect_doesnt_work_returns_negative() -> None:
    s = detect_sentiment("that doesnt work")
    assert s is not None and s.sentiment == NEGATIVE


def test_detect_undo_returns_negative() -> None:
    s = detect_sentiment("undo that")
    assert s is not None and s.sentiment == NEGATIVE


# --- detect_sentiment: strong patterns elevate confidence ----------------


def test_strong_positive_uses_amplified_valence() -> None:
    s = detect_sentiment("perfect")
    assert s is not None
    assert s.sentiment == POSITIVE
    assert s.valence == AMPLIFIED_VALENCE


def test_strong_negative_uses_amplified_valence() -> None:
    s = detect_sentiment("that is wrong")
    assert s is not None
    assert s.sentiment == NEGATIVE
    assert s.valence == -AMPLIFIED_VALENCE


def test_base_positive_uses_base_valence() -> None:
    s = detect_sentiment("thanks")
    assert s is not None
    assert s.valence == BASE_VALENCE


def test_strong_pattern_higher_confidence_than_base() -> None:
    base = detect_sentiment("thanks")
    strong = detect_sentiment("perfect")
    assert base is not None and strong is not None
    assert strong.confidence > base.confidence


# --- detect_sentiment: "correct" is a verb as often as a verdict (#1372) --

# Imperatives. Every one of these is a user issuing a correction; none
# may score positive. Before #1372 each returned positive/+1.5 — the
# inverse of the signal, at the lane's largest magnitude.
_BARE_IMPERATIVES = (
    "Correct the import path in the hook.",
    "Correct that.",
    "Correct the spelling.",
    "Please correct the docstring.",
    "correct the config value",
    "Correct this before you commit.",
)

# Interjection-prefixed: an agreement followed by a corrective
# imperative. Still imperatives carrying an object. An earlier draft of
# the evaluative frame admitted the interjection as a copula subject,
# which re-scored this whole family positive/+1.5 on the `correct`
# pattern — the #1372 defect at its original magnitude.
_YES_PREFIXED_IMPERATIVE = "yes correct the path"
_INTERJECTION_IMPERATIVES = (
    _YES_PREFIXED_IMPERATIVE,
    "yep correct the import",
    "yup correct the value",
    "absolutely correct the config",
    "exactly correct the config value",
    "totally correct the spelling",
    "all correct the imports",
)

# Since #2053 removed the standalone `yes` pattern, "yes correct the path"
# now belongs in the not-positive arm alongside every other interjection
# imperative, and is also pinned individually below.
_CORRECTIVE_IMPERATIVES = _BARE_IMPERATIVES + _INTERJECTION_IMPERATIVES

# Control arm. Genuine praise must STILL score positive — otherwise the
# imperative fix is a recall regression dressed up as a correctness fix.
_GENUINE_PRAISE = (
    "That's correct.",
    "that is correct",
    "you're correct",
    "Correct.",
    "perfect",
    "looks good",
)


@pytest.mark.parametrize("prompt", _CORRECTIVE_IMPERATIVES)
def test_corrective_imperative_is_not_positive(prompt: str) -> None:
    s = detect_sentiment(prompt)
    assert s is None or s.sentiment != POSITIVE, (
        f"corrective imperative {prompt!r} scored "
        f"{s.sentiment if s else None}/{s.valence if s else 0.0}"
    )


@pytest.mark.parametrize("prompt", _GENUINE_PRAISE)
def test_genuine_praise_still_positive(prompt: str) -> None:
    s = detect_sentiment(prompt)
    assert s is not None, f"praise {prompt!r} no longer detected at all"
    assert s.sentiment == POSITIVE, f"praise {prompt!r} scored {s.sentiment}"


@pytest.mark.parametrize("prompt", _INTERJECTION_IMPERATIVES)
def test_interjection_prefix_is_not_an_evaluative_frame(prompt: str) -> None:
    """An interjection in front of `correct` does not make it a verdict.

    The strong `correct` pattern is the one that carries +1.5, so this
    asserts on the pattern name: whatever else may fire, the evaluative
    frame must not.
    """
    s = detect_sentiment(prompt)
    assert s is None or s.pattern != "correct", (
        f"{prompt!r} matched the praise frame as "
        f"{s.sentiment if s else None}/{s.valence if s else 0.0}"
    )


def test_yes_prefixed_imperative_is_neutral_after_2053() -> None:
    """#1372 + #2053: neither `correct` nor `yes` fires on "yes correct the path"."""
    assert detect_sentiment(_YES_PREFIXED_IMPERATIVE) is None


def test_framed_correct_keeps_the_strong_tier() -> None:
    """Narrowing the pattern must not silently demote framed praise."""
    s = detect_sentiment("that's correct")
    assert s is not None
    assert s.pattern == "correct"
    assert s.valence == AMPLIFIED_VALENCE


# --- detect_sentiment: precedence + length guard -------------------------


def test_strong_negative_wins_over_base_positive_in_same_prompt() -> None:
    # "thanks, thats wrong" contains both a base-positive and a strong-negative.
    s = detect_sentiment("thanks, thats wrong")
    assert s is not None
    assert s.sentiment == NEGATIVE


def test_long_prompt_returns_none() -> None:
    long_prompt = "thanks " + ("x" * (MAX_PROMPT_CHARS + 1))
    assert detect_sentiment(long_prompt) is None


def test_empty_prompt_returns_none() -> None:
    assert detect_sentiment("") is None


def test_no_match_returns_none() -> None:
    assert detect_sentiment("please continue with the next item") is None


def test_matched_text_records_substring() -> None:
    s = detect_sentiment("perfect, thanks")
    assert s is not None
    assert s.matched_text.lower() == "perfect"


def test_pattern_id_records_pattern_name() -> None:
    s = detect_sentiment("perfect")
    assert s is not None
    assert s.pattern == "perfect"


# --- classify: three-way label adapter -----------------------------------


def test_classify_positive() -> None:
    assert classify("thanks") == "positive"


def test_classify_negative() -> None:
    assert classify("no") == "negative"


def test_classify_neutral() -> None:
    assert classify("please continue with the next item") == "neutral"


def test_classify_long_prompt_neutral() -> None:
    assert classify("thanks " + ("x" * (MAX_PROMPT_CHARS + 1))) == "neutral"


# --- detect_correction_frequency -----------------------------------------


def _neg() -> SentimentSignal:
    return SentimentSignal(NEGATIVE, -BASE_VALENCE, 0.6, "no", "no")


def _pos() -> SentimentSignal:
    return SentimentSignal(POSITIVE, BASE_VALENCE, 0.6, "thanks", "thanks")


def test_correction_frequency_below_min_turns_returns_false() -> None:
    # 4 turns is below default min_turns=5 even at 100% negatives.
    assert detect_correction_frequency([_neg(), _neg(), _neg(), _neg()]) is False


def test_correction_frequency_at_threshold_fires() -> None:
    # 2 of 5 = 0.4, exactly at default threshold.
    window = [_neg(), _neg(), _pos(), _pos(), _pos()]
    assert detect_correction_frequency(window) is True


def test_correction_frequency_below_threshold_does_not_fire() -> None:
    # 1 of 5 = 0.2.
    window = [_neg(), _pos(), _pos(), _pos(), _pos()]
    assert detect_correction_frequency(window) is False


def test_correction_frequency_none_entries_count_in_denominator() -> None:
    # 2 negatives in 6 entries = 0.33 < 0.4. Two None entries do not
    # raise the rate even though they fill the window.
    window = [_neg(), _neg(), None, None, _pos(), _pos()]
    assert detect_correction_frequency(window) is False


def test_correction_frequency_threshold_override() -> None:
    window = [_neg(), _pos(), _pos(), _pos(), _pos()]  # 0.2
    assert detect_correction_frequency(window, threshold=0.1) is True


# --- apply_sentiment_to_pending ------------------------------------------


def test_apply_distributes_positive_signal_across_all_pending(
    store: MemoryStore,
) -> None:
    sig = SentimentSignal(POSITIVE, BASE_VALENCE, 0.6, "thanks", "thanks")
    results = apply_sentiment_to_pending(store, sig, ["b1", "b2", "b3"])
    assert len(results) == 3
    for bid in ("b1", "b2", "b3"):
        b = store.get_belief(bid)
        assert b is not None
        # was 1.0, + BASE_VALENCE/3 — one unit split three ways (#1372).
        assert b.alpha == pytest.approx(1.0 + BASE_VALENCE / 3)


# --- #1372 §13: one utterance is worth one unit of evidence, not N -------


@pytest.mark.parametrize(
    ("n", "n_locked"),
    # The last two are the only shapes with more than one receiver *and*
    # a lock: everywhere else the share coincides with the whole signal,
    # so they are the arms that can tell an offered share apart from it.
    [(1, 0), (2, 0), (3, 0), (2, 1), (4, 3), (3, 1), (4, 2)],
)
def test_applied_valence_sums_to_one_signal_regardless_of_pack_size(
    n: int, n_locked: int
) -> None:
    """The whole pack must absorb |signal.valence| in total.

    Before #1372 every belief took the full magnitude, so the applied
    total was N x the signal and grew with the size of the retrieval
    pack — N-1 units of evidence the user never supplied.

    The locked arms are the ones that pin the divisor. `apply_feedback`
    refuses a posterior move on a LOCK_USER belief (#1168) and writes an
    audit-only row instead, so a divisor that counts locks delivers only
    the unlocked fraction of the unit: dividing a 1.5 signal by all four
    ids of a 3-locked pack moves 0.375, i.e. 0.25 of a unit. Locked packs
    are the production shape — L0 locks are injected on every prompt —
    so the invariant has to hold here, not only on a lock-free fixture.
    """
    store = MemoryStore(":memory:")
    ids = [f"p{i}" for i in range(n)]
    locked_ids = set(ids[:n_locked])
    for bid in ids:
        store.insert_belief(
            _mk(bid, lock_level=LOCK_USER if bid in locked_ids else LOCK_NONE)
        )

    sig = SentimentSignal(NEGATIVE, -AMPLIFIED_VALENCE, 0.9, "wrong", "wrong")
    results = apply_sentiment_to_pending(store, sig, ids)

    # Every live id is still audited, locked or not.
    assert len(results) == n
    assert {r.belief_id for r in results if r.skipped_locked} == locked_ids

    # Every audit row carries the same share, locked or not: a locked id
    # is offered the share and refuses it. Asserting only the applied
    # subtotal would let a locked row log the full signal, which is what
    # `feedback_history` would then be read as saying it received.
    share = AMPLIFIED_VALENCE / ((n - n_locked) or n)
    for r in results:
        assert abs(r.valence) == pytest.approx(share), (
            f"{r.belief_id} (locked={r.skipped_locked}) logged {r.valence}, "
            f"share was {share}"
        )

    applied = sum(abs(r.valence) for r in results if r.posterior_applied)
    assert applied == pytest.approx(AMPLIFIED_VALENCE), (
        f"{n} pending ids ({n_locked} locked) absorbed {applied} "
        f"of a {AMPLIFIED_VALENCE} signal"
    )
    # And the posteriors agree with the applied valences.
    moved = sum(store.get_belief(bid).beta - 1.0 for bid in ids)  # type: ignore[union-attr]
    assert moved == pytest.approx(AMPLIFIED_VALENCE), (
        f"{n_locked} of {n} locked delivered {moved / AMPLIFIED_VALENCE} of a unit"
    )
    # The floor still holds: a locked belief's posterior does not move.
    for bid in locked_ids:
        b = store.get_belief(bid)
        assert b is not None
        assert (b.alpha, b.beta) == (1.0, 1.0)


def test_all_locked_pack_moves_nothing_and_offers_exactly_one_unit() -> None:
    """No receiver: the floor refuses every id and nothing is inflated.

    The divisor falls back to the live count here, so the offered
    magnitudes still sum to the signal rather than putting the whole
    signal on each refused id.
    """
    store = MemoryStore(":memory:")
    ids = ["q0", "q1", "q2"]
    for bid in ids:
        store.insert_belief(_mk(bid, lock_level=LOCK_USER))

    sig = SentimentSignal(NEGATIVE, -AMPLIFIED_VALENCE, 0.9, "wrong", "wrong")
    results = apply_sentiment_to_pending(store, sig, ids)

    assert len(results) == 3
    assert all(r.skipped_locked for r in results)
    assert sum(abs(r.valence) for r in results) == pytest.approx(AMPLIFIED_VALENCE)
    for bid in ids:
        b = store.get_belief(bid)
        assert b is not None
        assert (b.alpha, b.beta) == (1.0, 1.0)


def test_divisor_counts_only_live_beliefs(store: MemoryStore) -> None:
    """A since-deleted pending id must not eat part of the unit."""
    sig = SentimentSignal(POSITIVE, BASE_VALENCE, 0.6, "thanks", "thanks")
    results = apply_sentiment_to_pending(store, sig, ["b1", "ghost", "b2"])
    assert len(results) == 2
    applied = sum(abs(r.valence) for r in results)
    assert applied == pytest.approx(BASE_VALENCE)
    for bid in ("b1", "b2"):
        b = store.get_belief(bid)
        assert b is not None
        assert b.alpha == pytest.approx(1.0 + BASE_VALENCE / 2)


def test_apply_all_pending_missing_returns_empty(store: MemoryStore) -> None:
    sig = SentimentSignal(POSITIVE, BASE_VALENCE, 0.6, "thanks", "thanks")
    assert apply_sentiment_to_pending(store, sig, ["ghost1", "ghost2"]) == []


def test_apply_uses_sentiment_inferred_source(store: MemoryStore) -> None:
    sig = SentimentSignal(POSITIVE, BASE_VALENCE, 0.6, "thanks", "thanks")
    apply_sentiment_to_pending(store, sig, ["b1"])
    rows = store._conn.execute(
        "SELECT source FROM feedback_history WHERE belief_id = ?", ("b1",)
    ).fetchall()
    assert len(rows) == 1
    assert rows[0][0] == SENTIMENT_INFERRED_SOURCE


def test_apply_skips_missing_belief_silently(store: MemoryStore) -> None:
    sig = SentimentSignal(POSITIVE, BASE_VALENCE, 0.6, "thanks", "thanks")
    results = apply_sentiment_to_pending(store, sig, ["b1", "ghost", "b2"])
    assert len(results) == 2
    assert {r.belief_id for r in results} == {"b1", "b2"}


def test_apply_negative_signal_increments_beta(store: MemoryStore) -> None:
    sig = SentimentSignal(NEGATIVE, -BASE_VALENCE, 0.6, "no", "no")
    apply_sentiment_to_pending(store, sig, ["b1"])
    b = store.get_belief("b1")
    assert b is not None
    assert b.beta == 2.0


def test_apply_escalated_negative_uses_doubled_magnitude(
    store: MemoryStore,
) -> None:
    sig = SentimentSignal(NEGATIVE, -BASE_VALENCE, 0.6, "no", "no")
    apply_sentiment_to_pending(store, sig, ["b1"], escalated=True)
    b = store.get_belief("b1")
    assert b is not None
    # base beta 1.0 + ESCALATED_NEGATIVE_VALENCE
    assert b.beta == 1.0 + ESCALATED_NEGATIVE_VALENCE


def test_apply_escalated_does_not_affect_positive_signal(
    store: MemoryStore,
) -> None:
    sig = SentimentSignal(POSITIVE, BASE_VALENCE, 0.6, "thanks", "thanks")
    apply_sentiment_to_pending(store, sig, ["b1"], escalated=True)
    b = store.get_belief("b1")
    assert b is not None
    assert b.alpha == 2.0  # base, NOT escalated


def test_apply_empty_pending_returns_empty(store: MemoryStore) -> None:
    sig = SentimentSignal(POSITIVE, BASE_VALENCE, 0.6, "thanks", "thanks")
    results = apply_sentiment_to_pending(store, sig, [])
    assert results == []


# --- is_enabled: config + env --------------------------------------------


def test_positive_sentiment_is_on_by_default(clean_env: None) -> None:
    """#1647: positive fires measured 95-98% precise, so the lane runs by
    default; negative fires fell short and need their own opt-in."""
    assert is_enabled() is True
    assert is_negative_enabled() is False


def test_negative_sentiment_needs_its_own_opt_in(clean_env: None) -> None:
    assert is_negative_enabled({"feedback": {"sentiment_negative": True}}) is True
    assert is_negative_enabled({"feedback": {"sentiment_from_prose": True}}) is False
    os.environ[ENV_SENTIMENT_NEGATIVE] = "1"
    assert is_negative_enabled() is True


def test_is_enabled_off_when_config_false(clean_env: None) -> None:
    cfg = {"feedback": {"sentiment_from_prose": False}}
    assert is_enabled(cfg) is False


def test_is_enabled_on_when_config_true(clean_env: None) -> None:
    cfg = {"feedback": {"sentiment_from_prose": True}}
    assert is_enabled(cfg) is True


def test_is_enabled_env_truthy_wins(clean_env: None) -> None:
    os.environ[ENV_SENTIMENT] = "1"
    cfg = {"feedback": {"sentiment_from_prose": False}}
    assert is_enabled(cfg) is True


def test_is_enabled_env_falsy_wins(clean_env: None) -> None:
    os.environ[ENV_SENTIMENT] = "0"
    cfg = {"feedback": {"sentiment_from_prose": True}}
    assert is_enabled(cfg) is False


def test_is_enabled_env_unrecognized_falls_through_to_config(
    clean_env: None,
) -> None:
    os.environ[ENV_SENTIMENT] = "maybe"
    cfg = {"feedback": {"sentiment_from_prose": True}}
    assert is_enabled(cfg) is True


def test_is_enabled_missing_section_takes_the_default(clean_env: None) -> None:
    cfg = {"other_section": {"x": 1}}
    assert is_enabled(cfg) is True
    assert is_negative_enabled(cfg) is False


def test_a_non_bool_value_takes_the_default(clean_env: None) -> None:
    cfg = {"feedback": {"sentiment_from_prose": "no",
                        "sentiment_negative": "yes"}}
    assert is_enabled(cfg) is True
    assert is_negative_enabled(cfg) is False


# ---------------------------------------------------------------------------
# #1291 — the inferred lane does not propagate
# ---------------------------------------------------------------------------


def _propagation_chain() -> "MemoryStore":
    """A -SUPPORTS-> B, both neutral. Mirrors test_feedback_propagation."""
    from aelfrice.models import EDGE_SUPPORTS, Edge
    from aelfrice.store import MemoryStore

    store = MemoryStore(":memory:")
    for bid in ("A", "B"):
        store.insert_belief(
            Belief(
                id=bid,
                content=f"belief {bid}",
                content_hash=f"h_{bid}",
                alpha=5.0,
                beta=5.0,
                type=BELIEF_FACTUAL,
                lock_level=LOCK_NONE,
                locked_at=None,
                created_at="2026-04-26T00:00:00Z",
                last_retrieved_at=None,
            )
        )
    store.insert_edge(Edge(src="A", dst="B", type=EDGE_SUPPORTS, weight=1.0))
    return store


def test_explicit_feedback_still_propagates_on_this_fixture() -> None:
    """Control arm — without this the suppression test proves nothing.

    If the fixture had no live propagation path, the assertion below
    would pass whether or not `propagate=False` were passed.
    """
    store = _propagation_chain()
    result = apply_feedback(store, "A", valence=-1.0, source="user")
    downstream = store.get_belief("B")
    assert result.propagated, "fixture must actually propagate"
    assert downstream is not None
    assert (downstream.alpha, downstream.beta) != (5.0, 5.0)


def test_sentiment_signal_does_not_propagate() -> None:
    """One prose signal must not walk the edge graph (#1291).

    It is already credited uniformly to every belief on the prior turn,
    which is not a set of exchangeable trials about any one of them.
    Propagating it multiplies an attribution the signal never had.
    """
    store = _propagation_chain()
    signal = detect_sentiment("no that's wrong")
    assert signal is not None

    results = apply_sentiment_to_pending(
        store=store, signal=signal, pending_belief_ids=["A"],
    )

    assert len(results) == 1
    assert results[0].propagated == []
    # The directly-addressed belief still moves...
    direct = store.get_belief("A")
    assert direct is not None
    assert direct.beta > 5.0
    # ...and the neighbour is untouched.
    downstream = store.get_belief("B")
    assert downstream is not None
    assert (downstream.alpha, downstream.beta) == (5.0, 5.0)
    assert store.count_feedback_events(belief_id="B") == 0


# ---------------------------------------------------------------------------
# #1647 — the negative patterns narrowed to what measured as verdicts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prompt", [
    "then rewrite it with no project names and no paths",
    "fix it",
    "ok lets fix that first",
    "try again now",
    "what was wrong two weeks ago that's fixed now",
    "make the wrong primary problems self healing",
], ids=["no-mid-prompt", "fix-it", "fix-that", "try-again",
        "wrong-as-a-past-state", "wrong-as-an-adjective"])
def test_instructions_that_merely_contain_a_negative_word_do_not_fire(
    prompt: str,
) -> None:
    """Each shape was graded a misfire on real prompts (#1647): the word
    opens or sits inside a new instruction, not a verdict on the answer."""
    signal = detect_sentiment(prompt)
    assert signal is None or signal.sentiment != NEGATIVE, (prompt, signal)


@pytest.mark.parametrize("prompt,pattern", [
    ("no, that's not it", "no"),
    ("nope", "nope"),
    ("it's still not loading", "still"),
    ("that's wrong", "wrong"),
    ("you're wrong about the port", "wrong"),
    ("wrong file", "wrong"),
], ids=["leading-no", "nope", "still", "thats-wrong", "you-are-wrong", "leading-wrong"])
def test_verdicts_on_the_answer_still_fire(prompt: str, pattern: str) -> None:
    signal = detect_sentiment(prompt)
    assert signal is not None and signal.sentiment == NEGATIVE, (prompt, signal)
    assert signal.pattern == pattern, (prompt, signal.pattern)


@pytest.mark.parametrize("prefix", [
    "<task-notification", "<command-name", "<local-command-stdout", "<bash-stdout",
    "<system-reminder", "<user-prompt-submit-hook", "<tool-result",
    "<cross-session-message", "[SYSTEM NOTIFICATION - NOT USER INPUT]",
])
def test_every_harness_prefix_is_skipped(prefix: str) -> None:
    """One case per prefix, spelled out here rather than read from the
    module, so dropping any one of them fails a test. Each body carries
    "broken", which fires anywhere, so only the prefix check stops it.
    Leading whitespace is tolerated, as the host may prepend it."""
    assert detect_sentiment("  " + prefix + "> the build is broken") is None


@pytest.mark.parametrize("prompt", [
    "it's still hanging", "the deploy is still failing",
])
def test_still_covers_hanging_and_failing(prompt: str) -> None:
    signal = detect_sentiment(prompt)
    assert signal is not None and signal.pattern == "still", (prompt, signal)


def test_a_leading_no_after_punctuation_still_fires() -> None:
    signal = detect_sentiment("- no, not that one")
    assert signal is not None and signal.pattern == "no", signal


def test_a_harness_record_is_not_the_user_reacting() -> None:
    """The hook receives a background task's notice as a prompt; its words
    ("failed", "no") are not the user's verdict."""
    notice = ("<task-notification>\n<status>failed</status>\n"
              "<summary>the build is broken</summary>\n</task-notification>")
    # Without the gate, "broken" fires anywhere in a prompt; with it, a
    # harness record never reaches the patterns.
    assert detect_sentiment(notice) is None


_RELAY_SHAPES_WITH_SENTIMENT: list[tuple[str, str]] = [
    (
        "teammate-attrs",
        '<teammate-message teammate_id="team-lead">\n'
        "the build is broken, no that's wrong, thanks!\n</teammate-message>",
    ),
    (
        "teammate-bare",
        "<teammate-message>\nthe deploy is still failing, perfect!\n</teammate-message>",
    ),
    (
        "agent-attrs",
        '<agent-message from="worker-7">\n'
        "this is broken, undo that, looks good!\n</agent-message>",
    ),
    (
        "cross-session-attrs",
        '<cross-session-message from="uds:/tmp/s.sock" from-name="peer">\n'
        "the build is broken, thanks!\n</cross-session-message>",
    ),
    (
        "delivery-notice",
        "[Cross-session delivery notice] Your message to another session was refused "
        "— the build is broken, thanks!",
    ),
    (
        "idle-notice",
        '[Cross-session idle notice] "peer", which you asked to be notified about, '
        "is idle now",
    ),
    (
        "teammate-bom-and-whitespace",
        '\ufeff  <teammate-message teammate_id="lead">\n'
        "yes, that's correct and thanks!\n</teammate-message>",
    ),
    (
        "teammate-single-line-prefix",
        '  <teammate-message> the build is broken',
    ),
    (
        "agent-single-line-prefix",
        '  <agent-message> the build is broken',
    ),
]


@pytest.mark.parametrize(
    ("shape_name", "relay_text"),
    _RELAY_SHAPES_WITH_SENTIMENT,
    ids=[name for name, _ in _RELAY_SHAPES_WITH_SENTIMENT],
)
def test_relay_shapes_move_no_posterior(
    store: MemoryStore, shape_name: str, relay_text: str,
) -> None:
    """#1880: no relay block shape triggers sentiment detection or moves a posterior."""
    _ = shape_name
    assert detect_sentiment(relay_text) is None
    b = _mk("relay-b1", alpha=0.6, beta=1.0)
    store.insert_belief(b)
    signal = detect_sentiment(relay_text)
    if signal is not None:
        apply_sentiment_to_pending(store, signal, ["relay-b1"])
    after = store.get_belief("relay-b1")
    assert after is not None
    assert after.alpha == pytest.approx(0.6)
    assert after.beta == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("relay_block", "user_tail", "expected_sentiment"),
    [
        (
            '<teammate-message teammate_id="team-lead">\n'
            + ("background context line. " * 12)
            + "\nthe build is broken\n</teammate-message>",
            "thanks, looks good",
            POSITIVE,
        ),
        (
            '<agent-message from="worker-7">\n'
            + ("status report line. " * 12)
            + "\nperfect, thanks!\n</agent-message>",
            "no, that's wrong",
            NEGATIVE,
        ),
        (
            '<cross-session-message from="uds:/tmp/s.sock" from-name="peer">\n'
            "the build is broken\n</cross-session-message>",
            "yes, that's correct",
            POSITIVE,
        ),
        (
            "[Cross-session delivery notice] Your message to another session was "
            "held by that session",
            "no, that's wrong",
            NEGATIVE,
        ),
    ],
    ids=["teammate-long-pos", "agent-long-neg", "cross-session-pos", "delivery-notice-neg"],
)
def test_typed_reaction_after_relay_still_moves_posterior(
    store: MemoryStore,
    relay_block: str,
    user_tail: str,
    expected_sentiment: str,
) -> None:
    """#1880: stripping the leading relay leaves a typed user reaction able to move posteriors."""
    prompt = f"{relay_block}\n{user_tail}"
    signal = detect_sentiment(prompt)
    assert signal is not None
    assert signal.sentiment == expected_sentiment

    b = _mk("mixed-b1", alpha=1.0, beta=1.0)
    store.insert_belief(b)
    apply_sentiment_to_pending(store, signal, ["mixed-b1"])
    after = store.get_belief("mixed-b1")
    assert after is not None
    if expected_sentiment == POSITIVE:
        assert after.alpha > 1.0
        assert after.beta == pytest.approx(1.0)
    else:
        assert after.beta > 1.0
        assert after.alpha == pytest.approx(1.0)


def test_relay_positive_words_with_neutral_user_tail_stay_neutral() -> None:
    """Positive words inside a stripped relay block must not bleed into a neutral user tail."""
    prompt = (
        '<teammate-message teammate_id="team-lead">\n'
        "perfect, thanks, looks good!\n</teammate-message>\n"
        "check the deploy logs please"
    )
    assert detect_sentiment(prompt) is None


def test_sentiment_and_ingest_share_relay_tag_definition() -> None:
    """#1880: every relay tag name in noise_filter is skipped by detect_sentiment."""
    from aelfrice.noise_filter import RELAY_TAG_NAMES

    for tag in RELAY_TAG_NAMES:
        prompt = f"<{tag}>\nthe build is broken, thanks!\n</{tag}>"
        assert detect_sentiment(prompt) is None, tag


def test_count_relay_sentiment_audit_events_aggregates_only() -> None:
    """#1880: read-only aggregate census counter over sentiment_feedback audit rows."""
    rows: list[dict[str, object]] = [
        {
            "hook": "sentiment_feedback",
            "prompt_prefix": '<teammate-message teammate_id="lead">\nbroken',
            "n_beliefs": 2,
        },
        {
            "hook": "sentiment_feedback",
            "prompt_prefix": "[Cross-session delivery notice] Your message to another session was refused",
            "n_beliefs": 0,
            "abstained": "negative_disabled",
        },
        {
            "hook": "sentiment_feedback",
            "prompt_prefix": "thanks for fixing that",
            "n_beliefs": 1,
        },
        {
            "hook": "user_prompt_submit",
            "prompt_prefix": '<teammate-message teammate_id="lead">\nbroken',
            "n_beliefs": 3,
        },
    ]
    counts = count_relay_sentiment_audit_events(rows)
    assert counts.events == 2
    assert counts.applied_events == 1
    assert counts.belief_updates == 2


# ---------------------------------------------------------------------------
# #2053 — pruned weak positive patterns (`yes`, `yeah`, `works`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "prompt",
    [
        "yes",
        "Yes!",
        "yes, let's check the logs",
        "yeah",
        "yeah, keep going",
        "it works",
        "that works",
        "it work",
        "that work",
    ],
)
def test_pruned_weak_positive_patterns_do_not_fire_2053(prompt: str) -> None:
    """#2053: R6 measured `yes` (6.7%), `yeah` (6.7%), `works` (20.0%) precision;
    plain matches must stay neutral."""
    assert detect_sentiment(prompt) is None, prompt
    assert classify(prompt) == "neutral", prompt


@pytest.mark.parametrize(
    ("prompt", "expected_pattern", "expected_valence"),
    [
        ("ok good", "ok_good", BASE_VALENCE),
        ("perfect", "perfect", AMPLIFIED_VALENCE),
        ("great", "great", BASE_VALENCE),
        ("nice", "nice", BASE_VALENCE),
        ("thanks", "thanks", BASE_VALENCE),
        ("that's correct", "correct", AMPLIFIED_VALENCE),
        ("that's right", "right", AMPLIFIED_VALENCE),
        ("looks good", "looks_good", BASE_VALENCE),
        ("good job", "good_job", AMPLIFIED_VALENCE),
    ],
)
def test_remaining_positive_patterns_fire_2053(
    prompt: str, expected_pattern: str, expected_valence: float,
) -> None:
    """#2053: all 9 remaining high-precision positive patterns continue to fire."""
    sig = detect_sentiment(prompt)
    assert sig is not None, prompt
    assert sig.sentiment == POSITIVE
    assert sig.pattern == expected_pattern
    assert sig.valence == expected_valence


def test_positive_pattern_bank_pruned_to_nine_2053() -> None:
    """#2053: positive bank pruned from 12 to 9 (`yes`, `yeah`, `works` removed)."""
    patterns = cast(tuple[tuple[str, str], ...], getattr(sf, "_POSITIVE_PATTERNS"))
    names = {name for name, _ in patterns}
    assert len(patterns) == 9
    assert names == {
        "ok_good",
        "perfect",
        "great",
        "nice",
        "thanks",
        "correct",
        "right",
        "looks_good",
        "good_job",
    }
