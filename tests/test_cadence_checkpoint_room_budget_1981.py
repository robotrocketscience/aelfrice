"""Regression tests for #1981: UPS cadence checkpoint room & turn-share budgeting."""
from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path

import pytest

from aelfrice import hook
from aelfrice.context_rebuilder import (
    DEFAULT_REBUILDER_TOKEN_BUDGET,
    RecentTurn,
    rebuild_v14,
)
from aelfrice.hook import (
    HOOK_PAYLOAD_CHAR_LIMIT,
    _BELIEF_ELEMENT_RE,  # pyright: ignore[reportPrivateUsage]
    _build_rebuild_block_from_payload,  # pyright: ignore[reportPrivateUsage]
    _fit_to_room,  # pyright: ignore[reportPrivateUsage]
    _run_cadence_rebuild,  # pyright: ignore[reportPrivateUsage]
    _tokens_from_chars,  # pyright: ignore[reportPrivateUsage]
    enforce_block_ceiling,
    user_prompt_submit,
)
from aelfrice.models import (
    BELIEF_FACTUAL,
    LOCK_NONE,
    LOCK_USER,
    ORIGIN_AGENT_INFERRED,
    RETENTION_FACT,
    Belief,
)
from aelfrice.store import MemoryStore

pytestmark = pytest.mark.timeout(60)

_BUDGET_RE = re.compile(r'<retrieved-beliefs\b[^>]*\bbudget_used="(\d+)/(\d+)"')
_CUT_MARKER = "[block cut to fit the hook output limit]"
_MULTI_SPACE_GAP_RE = re.compile(r"</belief>[ \t\n]* {3,}[ \t\n]*</retrieved-beliefs>")


def _mk_belief(
    bid: str,
    content: str,
    *,
    locked: bool = False,
    session_id: str | None = None,
) -> Belief:
    h = hashlib.sha256(f"{bid}:{content}".encode("utf-8")).hexdigest()
    return Belief(
        id=bid,
        content=content,
        content_hash=h,
        alpha=1.0,
        beta=1.0,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_USER if locked else LOCK_NONE,
        locked_at="2026-01-01T00:00:00Z" if locked else None,
        created_at="2026-01-01T00:00:00Z",
        last_retrieved_at=None,
        session_id=session_id,
        origin=ORIGIN_AGENT_INFERRED,
        retention_class=RETENTION_FACT,
    )


def _setup_ups_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    beliefs: list[Belief],
    n_turns: int,
    turn_chars: int,
    session_id: str = "synthetic-session-0001",
    rebuilder_toml: str = "",
) -> tuple[Path, Path]:
    work = tmp_path / "work"
    work.mkdir(parents=True, exist_ok=True)
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    db = work / "memory.db"
    store = MemoryStore(str(db))
    try:
        for b in beliefs:
            store.insert_belief(b)
    finally:
        store.close()

    turns: list[str] = []
    for i in range(n_turns):
        role = "user" if i % 2 == 0 else "assistant"
        prefix = f"turn {i:02d} about the widget ledger "
        text = (prefix + ("x" * max(0, turn_chars - len(prefix))))[:turn_chars]
        msg_content: object = (
            text if role == "user" else [{"type": "text", "text": text}]
        )
        turns.append(
            json.dumps({
                "type": role,
                "sessionId": session_id,
                "message": {"role": role, "content": msg_content},
            })
        )
    transcript = work / "transcript.jsonl"
    transcript.write_text("\n".join(turns) + "\n", encoding="utf-8")

    toml_body = '[cadence]\nenabled = true\npolicy = "p1_every_k_turns"\nk = 5\n'
    if rebuilder_toml:
        toml_body += "\n" + rebuilder_toml
    (work / ".aelfrice.toml").write_text(toml_body, encoding="utf-8")
    (work / "session_injected_ids.json").write_text(
        json.dumps({
            "session_id": session_id,
            "ring": [],
            "ring_max": 200,
            "next_fire_idx": 5,
            "evicted_total": 0,
        }),
        encoding="utf-8",
    )

    monkeypatch.chdir(work)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("AELFRICE_DB", str(db))
    monkeypatch.setenv("AELFRICE_USER_DB", str(home / "user.db"))
    monkeypatch.setenv("AELF_NO_SIDECAR_WARM", "1")
    monkeypatch.setenv("AELFRICE_WONDER_AUTOGC", "0")
    for var in (
        "AELFRICE_CADENCE_ENABLED",
        "AELFRICE_CADENCE_POLICY",
        "AELFRICE_CADENCE_K",
        "AELFRICE_REBUILDER_TOKEN_BUDGET",
    ):
        monkeypatch.delenv(var, raising=False)
    return work, transcript


def _fire_ups_and_capture(
    work: Path,
    transcript: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    session_id: str = "synthetic-session-0001",
) -> tuple[str, list[tuple[int, int]]]:
    """Run user_prompt_submit while recording (_BELIEF_ELEMENT_RE count before/after _fit_to_room)."""
    fit_belief_counts: list[tuple[int, int]] = []
    real_fit = hook._fit_to_room  # pyright: ignore[reportPrivateUsage]

    def _spy_fit(body: str, room_chars: int, *, recompute_budget: bool = True) -> str:
        before_n = len(_BELIEF_ELEMENT_RE.findall(body))
        out = real_fit(body, room_chars, recompute_budget=recompute_budget)
        after_n = len(_BELIEF_ELEMENT_RE.findall(out))
        fit_belief_counts.append((before_n, after_n))
        return out

    monkeypatch.setattr(hook, "_fit_to_room", _spy_fit)
    payload = json.dumps({
        "session_id": session_id,
        "transcript_path": str(transcript),
        "cwd": str(work),
        "hook_event_name": "UserPromptSubmit",
        "prompt": "what is the state of the widget ledger",
    })
    sout, serr = io.StringIO(), io.StringIO()
    rc = user_prompt_submit(stdin=io.StringIO(payload), stdout=sout, stderr=serr)
    assert rc == 0
    assert "Traceback" not in serr.getvalue(), serr.getvalue()
    return sout.getvalue(), fit_belief_counts


def _extract_checkpoint_body(stdout: str) -> str:
    start = stdout.index("<cadence-checkpoint>\n") + len("<cadence-checkpoint>\n")
    end = stdout.index("\n</cadence-checkpoint>")
    return stdout[start:end]


def _assert_clean_and_exact_checkpoint(body: str) -> tuple[int, int, list[str]]:
    assert _CUT_MARKER not in body
    assert "<retrieved-beliefs " in body
    assert "</retrieved-beliefs>" in body
    assert "<continue/>" in body
    assert "</aelfrice-rebuild>" in body
    assert not any(
        line and not line.strip() for line in body.splitlines()
    ), f"whitespace-only line left in block:\n{body}"
    assert _MULTI_SPACE_GAP_RE.search(body) is None, (
        f"multi-space gap found between </belief> and </retrieved-beliefs>:\n{body}"
    )

    m = _BUDGET_RE.search(body)
    assert m is not None, f"missing budget_used in:\n{body}"
    numerator = int(m.group(1))
    denominator = int(m.group(2))
    belief_lines = [
        ln for ln in body.splitlines() if ln.lstrip().startswith("<belief ")
    ]
    expected = sum(len(ln) + 1 for ln in belief_lines)
    assert numerator == expected
    assert numerator <= denominator
    return numerator, denominator, belief_lines


def test_case_a_300_short_beliefs_packs_to_room_zero_cuts_zero_spaces(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Case A: 300 40-char session beliefs + 6 turns pack exact without _fit_to_room cutting beliefs."""
    sid = "synthetic-session-0001"
    beliefs = [
        _mk_belief(
            f"S{i:015d}",
            (f"session note {i}: maple quartz violet gravel lantern")[:40],
            session_id=sid,
        )
        for i in range(300)
    ]
    work, transcript = _setup_ups_case(
        tmp_path, monkeypatch, beliefs=beliefs, n_turns=6, turn_chars=60, session_id=sid,
    )
    out, fit_counts = _fire_ups_and_capture(work, transcript, monkeypatch, session_id=sid)
    assert len(out) <= HOOK_PAYLOAD_CHAR_LIMIT

    body = _extract_checkpoint_body(out)
    numerator, denominator, belief_lines = _assert_clean_and_exact_checkpoint(body)
    assert denominator == 5452
    assert numerator > 0
    assert len(belief_lines) > 35
    assert fit_counts, "_fit_to_room was not called"
    for before_n, after_n in fit_counts:
        assert before_n == after_n, f"_fit_to_room deleted {before_n - after_n} belief(s)"


def test_case_b_50_long_turns_drops_oldest_turns_preserves_beliefs_and_no_cut_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Case B: 50 500-char turns drop oldest turns first so <retrieved-beliefs> stays populated and closed."""
    sid = "synthetic-session-0001"
    beliefs = [
        _mk_belief(
            f"S{i:015d}",
            (f"session note {i}: maple quartz violet gravel lantern")[:40],
            session_id=sid,
        )
        for i in range(300)
    ]
    work, transcript = _setup_ups_case(
        tmp_path, monkeypatch, beliefs=beliefs, n_turns=50, turn_chars=500, session_id=sid,
    )
    out, fit_counts = _fire_ups_and_capture(work, transcript, monkeypatch, session_id=sid)
    assert len(out) <= HOOK_PAYLOAD_CHAR_LIMIT

    body = _extract_checkpoint_body(out)
    _num, _den, belief_lines = _assert_clean_and_exact_checkpoint(body)
    assert len(belief_lines) >= 1
    assert "  <recent-turns>" in body
    assert "  </recent-turns>" in body
    # Oldest turns were dropped while the newest turn survived.
    assert "turn 00 about" not in body
    assert "turn 49 about" in body
    for before_n, after_n in fit_counts:
        assert before_n == after_n


def test_case_c_60_locks_bounded_with_overflow_pointer_and_clean_budget_used(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Case C: 60 150-char locks pack within room, emit overflow pointer, and keep zero orphaned spaces."""
    sid = "synthetic-session-0001"
    beliefs = [
        _mk_belief(
            f"L{i:015d}",
            (f"locked rule {i:02d}: " + "q" * 150)[:150],
            locked=True,
        )
        for i in range(60)
    ]
    work, transcript = _setup_ups_case(
        tmp_path, monkeypatch, beliefs=beliefs, n_turns=6, turn_chars=60, session_id=sid,
    )
    out, fit_counts = _fire_ups_and_capture(work, transcript, monkeypatch, session_id=sid)
    assert len(out) <= HOOK_PAYLOAD_CHAR_LIMIT

    body = _extract_checkpoint_body(out)
    _num, denominator, belief_lines = _assert_clean_and_exact_checkpoint(body)
    assert denominator == 5452
    assert 0 < len(belief_lines) < 60
    assert "user lock(s) did not fit" in body
    assert "aelf locked" in body
    for before_n, after_n in fit_counts:
        assert before_n == after_n


def test_case_d_300_long_beliefs_packs_to_room_with_exact_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Case D: 300 400-char session beliefs pack within room with exact budget_used and zero cuts."""
    sid = "synthetic-session-0001"
    beliefs = [
        _mk_belief(
            f"D{i:015d}",
            (f"long session note {i}: " + "z" * 400)[:400],
            session_id=sid,
        )
        for i in range(300)
    ]
    work, transcript = _setup_ups_case(
        tmp_path, monkeypatch, beliefs=beliefs, n_turns=6, turn_chars=60, session_id=sid,
    )
    out, fit_counts = _fire_ups_and_capture(work, transcript, monkeypatch, session_id=sid)
    assert len(out) <= HOOK_PAYLOAD_CHAR_LIMIT

    body = _extract_checkpoint_body(out)
    _num, _den, belief_lines = _assert_clean_and_exact_checkpoint(body)
    assert len(belief_lines) >= 1
    for before_n, after_n in fit_counts:
        assert before_n == after_n


def test_fit_to_room_deletes_oldest_turns_before_beliefs_and_leaves_no_indent() -> None:
    """_fit_to_room drops <turn> elements oldest-first before any <belief>, with zero space residue."""
    turns = [
        f'    <turn role="user">turn {i:02d} {"t" * 80}</turn>'
        for i in range(5)
    ]
    beliefs = [
        f'    <belief id="B{i:015d}" locked="false" session_scoped="true">belief {i} {"b" * 40}</belief>'
        for i in range(4)
    ]
    orig_used = sum(len(ln) + 1 for ln in beliefs)
    body = "\n".join([
        "<aelfrice-rebuild>",
        "  <recent-turns>",
        *turns,
        "  </recent-turns>",
        f'  <retrieved-beliefs budget_used="{orig_used}/16000">',
        *beliefs,
        "  </retrieved-beliefs>",
        "  <continue/>",
        "</aelfrice-rebuild>",
        "",
    ])

    # Room forces 3 oldest turns to be cut while every <belief> survives.
    turns_only_cut_room = len(body) - sum(len(t) + 1 for t in turns[:3]) + 5
    trimmed_turns = _fit_to_room(body, turns_only_cut_room, recompute_budget=True)
    assert len(trimmed_turns) <= turns_only_cut_room
    assert all(f'id="B{i:015d}"' in trimmed_turns for i in range(4))
    assert "turn 00 " not in trimmed_turns
    assert "turn 01 " not in trimmed_turns
    assert "turn 02 " not in trimmed_turns
    assert "turn 04 " in trimmed_turns
    _assert_clean_and_exact_checkpoint(trimmed_turns)

    # Room tighter than all turns + beliefs: all turns (and empty wrapper) go first,
    # then trailing beliefs, leaving zero 4-space lines and exact budget_used.
    belief_cut_room = (
        len("<aelfrice-rebuild>\n")
        + len(f'  <retrieved-beliefs budget_used="{orig_used}/16000">\n')
        + sum(len(ln) + 1 for ln in beliefs[:2])
        + len("  </retrieved-beliefs>\n  <continue/>\n</aelfrice-rebuild>\n")
    )
    trimmed_beliefs = _fit_to_room(body, belief_cut_room, recompute_budget=True)
    assert len(trimmed_beliefs) <= belief_cut_room
    assert "<turn " not in trimmed_beliefs
    assert "<recent-turns>" not in trimmed_beliefs
    assert 'id="B000000000000000"' in trimmed_beliefs
    assert 'id="B000000000000001"' in trimmed_beliefs
    assert 'id="B000000000000002"' not in trimmed_beliefs
    _assert_clean_and_exact_checkpoint(trimmed_beliefs)


def test_envelope_dropper_with_indented_recap_leaves_no_orphan_spaces() -> None:
    """_BELIEF_ELEMENT_RE matching leading indent leaves the envelope dropper clean on indented recaps."""
    recap_el_locked = '    <belief id="L000000000000001" locked="true" tier="reference">topic one</belief>'
    recap_el_drop = f'    <belief id="S000000000000001" locked="false">{"r" * 400}</belief>'
    hit_el = f'<belief id="H000000000000001" lock="none">{"h" * 400}</belief>'
    envelope = "\n".join([
        "<aelfrice-memory>",
        "<cadence-resume>",
        "<aelfrice-rebuild>",
        '  <retrieved-beliefs budget_used="500/4000">',
        recap_el_locked,
        recap_el_drop,
        "  </retrieved-beliefs>",
        "  <continue/>",
        "</aelfrice-rebuild>",
        "</cadence-resume>",
        hit_el,
        "</aelfrice-memory>",
        "",
    ])
    # Ceiling drops the unlocked recap element while keeping the reference lock & prompt hit.
    outcome = enforce_block_ceiling(
        envelope,
        ceiling=_tokens_from_chars(len(envelope) - len(recap_el_drop) - 1),
    )
    assert 'id="S000000000000001"' not in outcome.body
    assert 'id="L000000000000001"' in outcome.body
    assert 'id="H000000000000001"' in outcome.body
    assert not any(
        line and not line.strip() for line in outcome.body.splitlines()
    ), f"orphan whitespace line left by envelope dropper:\n{outcome.body}"


def test_user_rebuilder_token_budget_remains_first_constraint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[rebuilder] token_budget stays the primary constraint when tighter than room_chars // 4."""
    sid = "synthetic-session-0001"
    beliefs = [
        _mk_belief(
            f"S{i:015d}",
            f"session note {i:02d}: maple quartz violet gravel lantern",
            session_id=sid,
        )
        for i in range(40)
    ]
    work, transcript = _setup_ups_case(
        tmp_path,
        monkeypatch,
        beliefs=beliefs,
        n_turns=4,
        turn_chars=60,
        session_id=sid,
        rebuilder_toml="[rebuilder]\ntoken_budget = 150\n",
    )
    out, _ = _fire_ups_and_capture(work, transcript, monkeypatch, session_id=sid)
    body = _extract_checkpoint_body(out)
    numerator, denominator, _ = _assert_clean_and_exact_checkpoint(body)
    assert denominator == 600
    assert numerator <= 600


def test_stop_side_and_post_compaction_keep_unbounded_behavior(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stop-side (_run_cadence_rebuild with room_chars=None) and post-compaction keep all turns and byte-identical rebuild_v14 output."""
    sid = "s-byte-id"
    db = tmp_path / "memory.db"
    store = MemoryStore(str(db))
    try:
        for i in range(10):
            store.insert_belief(
                _mk_belief(
                    f"S{i:015d}",
                    f"session note {i}: harbor crane slot",
                    session_id=sid,
                )
            )
    finally:
        store.close()

    tdir = tmp_path / "transcripts"
    tdir.mkdir(parents=True, exist_ok=True)
    turns = [
        {
            "role": "user" if i % 2 == 0 else "assistant",
            "text": f"turn {i:02d} " + ("q" * 450),
            "session_id": sid,
            "ts": f"2026-01-01T00:{i:02d}:00+00:00",
        }
        for i in range(50)
    ]
    (tdir / "turns.jsonl").write_text(
        "\n".join(json.dumps(t) for t in turns) + "\n",
        encoding="utf-8",
    )
    cwd = tmp_path / "cwd"
    cwd.mkdir(parents=True, exist_ok=True)
    (cwd / ".aelfrice.toml").write_text(
        '[rebuilder]\ntrigger_mode = "threshold"\n', encoding="utf-8",
    )
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("AELFRICE_DB", str(db))
    monkeypatch.setenv("AELFRICE_USER_DB", str(home / "user.db"))
    monkeypatch.setenv("AELFRICE_TRANSCRIPTS_DIR", str(tdir))
    monkeypatch.setenv("AELF_NO_SIDECAR_WARM", "1")
    monkeypatch.setenv("AELFRICE_WONDER_AUTOGC", "0")

    payload: dict[str, object] = {"session_id": sid, "cwd": str(cwd)}
    stop_body = _run_cadence_rebuild(payload, cwd)
    assert stop_body is not None
    assert "turn 00 " in stop_body
    assert "turn 49 " in stop_body

    compact_body = _build_rebuild_block_from_payload(payload)
    assert "turn 00 " in compact_body
    assert "turn 49 " in compact_body

    from aelfrice.working_state import project_working_state

    recent = [RecentTurn(role=t["role"], text=t["text"], session_id=sid) for t in turns]
    store2 = MemoryStore(str(db))
    try:
        direct_stop = rebuild_v14(
            recent,
            store2,
            token_budget=DEFAULT_REBUILDER_TOKEN_BUDGET,
            rendered_line_budget=True,
        )
        direct_compact = rebuild_v14(
            recent,
            store2,
            token_budget=DEFAULT_REBUILDER_TOKEN_BUDGET,
            rendered_line_budget=True,
            bound_locks=True,
            working_state=project_working_state(cwd, recent),
        )
    finally:
        store2.close()

    assert stop_body == direct_stop
    assert compact_body == direct_compact
