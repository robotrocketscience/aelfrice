"""Tests for kind-based prompt hook compression (#2038, IB-24).

Decisions (`requirement`), preferences (`preference`), corrections
(`correction`), and user locks keep their full text in the prompt hook
pack, while looser kinds (`factual`, `speculative`) shrink to their first
sentence plus ellipsis and the belief ID so the freed budget fits more
memories up to the hook token limit.
"""
from __future__ import annotations

import io
import json
import re
from pathlib import Path

import pytest

from aelfrice.compression import (
    STRATEGY_HEADLINE,
    STRATEGY_VERBATIM,
    _estimate_tokens,
    compress_by_kind,
)
from aelfrice.hook import (
    ENV_HOOK_KIND_COMPRESSION,
    _dedup_by_rendered_text,
    _rendered_content,
    _ups_belief_line_cost,
    read_user_prompt_submit_telemetry,
    user_prompt_submit,
    user_prompt_submit_telemetry_path,
)
from aelfrice.models import (
    BELIEF_CORRECTION,
    BELIEF_FACTUAL,
    BELIEF_PREFERENCE,
    BELIEF_REQUIREMENT,
    BELIEF_SPECULATIVE,
    LOCK_NONE,
    LOCK_USER,
    Belief,
)
from aelfrice.store import MemoryStore

pytestmark = pytest.mark.timeout(30)


@pytest.fixture(autouse=True)
def _isolate_kind_compression_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv(ENV_HOOK_KIND_COMPRESSION, raising=False)
    monkeypatch.chdir(tmp_path)


def _mk(
    bid: str,
    content: str,
    *,
    belief_type: str = BELIEF_FACTUAL,
    lock_level: str = LOCK_NONE,
) -> Belief:
    return Belief(
        id=bid,
        content=content,
        content_hash=f"h_{bid}_{hash(content)}",
        alpha=1.0,
        beta=1.0,
        type=belief_type,
        lock_level=lock_level,
        locked_at="2026-05-08T00:00:00Z" if lock_level == LOCK_USER else None,
        created_at="2026-05-08T00:00:00Z",
        last_retrieved_at=None,
    )


def _seed(db_path: Path, beliefs: list[Belief]) -> None:
    store = MemoryStore(str(db_path))
    try:
        for b in beliefs:
            store.insert_belief(b)
    finally:
        store.close()


def _fire_ups(
    db_path: Path,
    prompt: str,
    *,
    cwd: Path,
    session_id: str = "s1",
    token_budget: int | None = None,
) -> str:
    payload = json.dumps(
        {
            "session_id": session_id,
            "transcript_path": "/dev/null",
            "cwd": str(cwd),
            "hook_event_name": "UserPromptSubmit",
            "prompt": prompt,
        }
    )
    sout = io.StringIO()
    serr = io.StringIO()
    rc = user_prompt_submit(
        stdin=io.StringIO(payload),
        stdout=sout,
        stderr=serr,
        token_budget=token_budget,
    )
    assert rc == 0
    assert "Traceback" not in serr.getvalue(), serr.getvalue()
    return sout.getvalue()


def _rendered_ids(output: str) -> list[str]:
    return re.findall(r'<belief\s+id="([^"]+)"', output)


# --- Unit tests for compress_by_kind ---------------------------------------


@pytest.mark.parametrize(
    "kind", [BELIEF_REQUIREMENT, BELIEF_PREFERENCE, BELIEF_CORRECTION]
)
def test_decisions_and_preferences_stay_whole(kind: str) -> None:
    content = (
        "We chose SQLite WAL mode for local persistence. "
        "It keeps concurrent hook reads non-blocking across prompts."
    )
    b = _mk("D1", content, belief_type=kind)
    cb = compress_by_kind(b, locked=False)
    assert cb.strategy == STRATEGY_VERBATIM
    assert cb.rendered == content
    assert cb.rendered_tokens == _estimate_tokens(content)


@pytest.mark.parametrize("kind", [BELIEF_FACTUAL, BELIEF_SPECULATIVE])
def test_looser_kinds_shrink_to_first_sentence_with_ellipsis(kind: str) -> None:
    first = "The billing worker retries failed charges three times."
    rest = "It also logs each retry attempt to the audit table."
    b = _mk("N1", f"{first} {rest}", belief_type=kind)
    cb = compress_by_kind(b, locked=False)
    assert cb.strategy == STRATEGY_HEADLINE
    assert cb.rendered == f"{first}…"
    assert rest not in cb.rendered
    assert cb.rendered_tokens < _estimate_tokens(b.content)


def test_locked_looser_kind_stays_whole() -> None:
    content = "First rule sentence. Second rule sentence that must stay."
    b = _mk("L1", content, belief_type=BELIEF_FACTUAL, lock_level=LOCK_USER)
    cb = compress_by_kind(b, locked=True)
    assert cb.strategy == STRATEGY_VERBATIM
    assert cb.rendered == content


def test_single_sentence_and_code_fence_stay_verbatim() -> None:
    single = _mk("S1", "Only one sentence without any trailing sentence.")
    assert compress_by_kind(single, locked=False).rendered == single.content
    assert compress_by_kind(single, locked=False).strategy == STRATEGY_VERBATIM

    fence = _mk("C1", "```python\nx = 1.0\ny = 2.0\n```")
    assert compress_by_kind(fence, locked=False).rendered == fence.content
    assert compress_by_kind(fence, locked=False).strategy == STRATEGY_VERBATIM


def test_version_decimals_and_fenced_periods_do_not_split_early() -> None:
    content = (
        "Service requires Python 3.12 and ```\nfoo. bar.\n``` runtime. "
        "Legacy workers stay on the old queue."
    )
    b = _mk("V1", content)
    cb = compress_by_kind(b, locked=False)
    assert (
        cb.rendered
        == "Service requires Python 3.12 and ```\nfoo. bar.\n``` runtime.…"
    )
    assert "Legacy workers" not in cb.rendered


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("First sentence!\nSecond sentence follows.", "First sentence!…"),
        ("Why does it retry? Because transient locks happen.", "Why does it retry?…"),
        (
            "1. Run uv sync first. 2. Then run pytest in CI.",
            "1. Run uv sync first.…",
        ),
        (
            "In review, Dr. Smith approved the migration. Next step is deploy.",
            "In review, Dr. Smith approved the migration.…",
        ),
        (
            "Use e.g. the verbose flag when debugging. Otherwise stay quiet.",
            "Use e.g. the verbose flag when debugging.…",
        ),
        (
            "No. Use uv run instead of bare python. Extra note follows.",
            "No. Use uv run instead of bare python.…",
        ),
        (
            "The billing ledger export runs on worker 1. Worker 1 rotates archives.",
            "The billing ledger export runs on worker 1.…",
        ),
        (
            "Plan:\n  1. Run uv sync first. 2. Run pytest next.",
            "Plan:\n  1. Run uv sync first.…",
        ),
        (
            "Approved by J. Smith after load testing. Next step is canary.",
            "Approved by J. Smith after load testing.…",
        ),
    ],
)
def test_sentence_boundaries_and_abbreviations(content: str, expected: str) -> None:
    cb = compress_by_kind(_mk("Q1", content), locked=False)
    assert cb.rendered == expected


# --- Prompt hook pack integration ------------------------------------------


def test_hook_pack_keeps_decision_and_preference_whole_and_fills_freed_room(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "memory.db"
    monkeypatch.setenv("AELFRICE_DB", str(db))
    monkeypatch.setenv("AELFRICE_HOOK_AUDIT", "1")

    decision = (
        "Ledger rows must stay in a single billing table. "
        "Splitting the billing table doubled join latency during reconciliation."
    )
    preference = (
        "Prefer monthly billing ledger exports over weekly ones. "
        "Weekly billing exports created too many small archive files."
    )
    long_tail = " ".join(f"padding{j}" for j in range(70))
    notes = [
        _mk(
            f"note{i:02d}",
            f"Billing worker {i} exports ledger batch {i}. "
            f"Worker {i} also archives billing shard {i} with {long_tail}.",
            belief_type=BELIEF_FACTUAL,
        )
        for i in range(12)
    ]
    _seed(
        db,
        [
            _mk("dec01", decision, belief_type=BELIEF_REQUIREMENT),
            _mk("pref01", preference, belief_type=BELIEF_PREFERENCE),
            *notes,
        ],
    )

    prompt = "How does the billing ledger worker export and archive batches?"
    budget = 600

    # Shrunk pack (default ON)
    shrunk_out = _fire_ups(
        db, prompt, cwd=tmp_path, session_id="s-shrunk", token_budget=budget
    )
    shrunk_ids = _rendered_ids(shrunk_out)

    # Unshrunk pack for comparison
    monkeypatch.setenv(ENV_HOOK_KIND_COMPRESSION, "0")
    unshrunk_out = _fire_ups(
        db, prompt, cwd=tmp_path, session_id="s-unshrunk", token_budget=budget
    )
    unshrunk_ids = _rendered_ids(unshrunk_out)

    assert decision in shrunk_out
    assert preference in shrunk_out
    assert any(
        b.content.split(". ", 1)[1] in unshrunk_out
        for b in notes
        if b.id in unshrunk_ids
    )
    for b in notes:
        if b.id in shrunk_ids:
            first, rest = b.content.split(". ", 1)
            assert f"{first}.…" in shrunk_out
            assert rest not in shrunk_out

    # Freed room fits strictly more memories than the unshrunk pack, within budget.
    assert len(shrunk_ids) > len(unshrunk_ids)

    # Verify the packed elements themselves stay within the pack token budget.
    monkeypatch.delenv(ENV_HOOK_KIND_COMPRESSION, raising=False)
    by_id = {
        "dec01": _mk("dec01", decision, belief_type=BELIEF_REQUIREMENT),
        "pref01": _mk("pref01", preference, belief_type=BELIEF_PREFERENCE),
        **{b.id: b for b in notes},
    }
    packed_cost = sum(_ups_belief_line_cost(by_id[bid]) for bid in shrunk_ids)
    assert packed_cost <= budget

    # Telemetry total_chars reflects the shrunk content actually emitted.
    tel = read_user_prompt_submit_telemetry(user_prompt_submit_telemetry_path(db))
    assert len(tel) == 2
    expected_shrunk_chars = sum(len(_rendered_content(by_id[bid])) for bid in shrunk_ids)
    assert tel[0]["total_chars"] == expected_shrunk_chars


def test_toml_kind_compression_false_disables_shrinking_from_payload_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "memory.db"
    monkeypatch.setenv("AELFRICE_DB", str(db))

    first = "Billing export runs on worker 7."
    second = "Worker 7 rotates the billing archive every nine days."
    _seed(db, [_mk("N7", f"{first} {second}", belief_type=BELIEF_FACTUAL)])

    (tmp_path / ".aelfrice.toml").write_text(
        "[user_prompt_submit_hook]\nkind_compression = false\n",
        encoding="utf-8",
    )
    out = _fire_ups(
        db, "How does the billing export worker run?", cwd=tmp_path, session_id="s-toml"
    )
    assert first in out
    assert second in out


def test_distinct_notes_sharing_first_sentence_keep_both_ids() -> None:
    shared_first = "The ledger archive rotates every night."
    a = _mk("A1", f"{shared_first} Secondary detail alpha.", belief_type=BELIEF_FACTUAL)
    b = _mk("B1", f"{shared_first} Secondary detail beta.", belief_type=BELIEF_FACTUAL)
    deduped = _dedup_by_rendered_text([a, b])
    assert [h.id for h in deduped] == ["A1", "B1"]


def test_zero_block_ceiling_bypasses_kind_compression(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    b = _mk(
        "Z1",
        "First sentence of note. Second sentence that zero ceiling must keep.",
        belief_type=BELIEF_FACTUAL,
    )
    monkeypatch.setenv("AELFRICE_HOOK_BLOCK_CEILING", "0")
    assert _rendered_content(b) == b.content


def test_unknown_belief_type_stays_verbatim() -> None:
    b = _mk(
        "U1",
        "Unknown kind first sentence. Second sentence stays intact.",
        belief_type="custom_unknown_kind",
    )
    cb = compress_by_kind(b, locked=False)
    assert cb.strategy == STRATEGY_VERBATIM
    assert cb.rendered == b.content


def test_whole_and_looser_kinds_sharing_capped_prefix_are_not_deduplicated() -> None:
    prefix = "Shared architecture overview " * 50  # > BELIEF_CONTENT_CHAR_CAP
    dec = _mk("D_long", f"{prefix}Tail A.", belief_type=BELIEF_REQUIREMENT)
    note = _mk("N_long", f"{prefix}Tail B.", belief_type=BELIEF_FACTUAL)
    deduped = _dedup_by_rendered_text([dec, note])
    assert [h.id for h in deduped] == ["D_long", "N_long"]


def test_hook_pack_keeps_correction_whole_while_shrinking_factual(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "memory.db"
    monkeypatch.setenv("AELFRICE_DB", str(db))

    corr_first = "Do not drop the billing retry lock before commit."
    corr_second = "Releasing it early lets duplicate charges slip through under load."
    fact_first = "The billing worker exports ledger shard 9 nightly."
    fact_second = "It writes the billing archive summary to disk after rotation."

    _seed(
        db,
        [
            _mk("corr01", f"{corr_first} {corr_second}", belief_type=BELIEF_CORRECTION),
            _mk("fact01", f"{fact_first} {fact_second}", belief_type=BELIEF_FACTUAL),
        ],
    )

    out = _fire_ups(
        db,
        "What should I know about the billing retry lock and billing worker shard 9?",
        cwd=tmp_path,
        session_id="s-corr",
        token_budget=800,
    )
    assert corr_first in out
    assert corr_second in out
    assert f"{fact_first}…" in out
    assert fact_second not in out
