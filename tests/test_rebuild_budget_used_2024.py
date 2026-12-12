"""Tests for #2024: post-compaction rebuild budget_used accounting & lock bounds."""
from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path

import pytest

from aelfrice.context_rebuilder import (
    DEFAULT_REBUILDER_TOKEN_BUDGET,
    RecentTurn,
    rebuild_v14,
)
from aelfrice.hook import (
    CORE_OPEN_TAG,
    HOOK_PAYLOAD_CHAR_LIMIT,
    SESSION_START_CLOSE_TAG,
    SESSION_START_OPEN_TAG,
    _fit_to_room,  # pyright: ignore[reportPrivateUsage]
    _run_cadence_rebuild,  # pyright: ignore[reportPrivateUsage]
    session_start,
    user_prompt_submit,
)
from aelfrice.models import (
    BELIEF_FACTUAL,
    LOCK_NONE,
    LOCK_USER,
    ORIGIN_AGENT_INFERRED,
    RETENTION_FACT,
    RETENTION_SNAPSHOT,
    Belief,
)
from aelfrice.store import MemoryStore
from tests.core_evidence import record_core_evidence

_BUDGET_RE = re.compile(r'<retrieved-beliefs\b[^>]*\bbudget_used="(\d+)/(\d+)"')
_BELIEF_ID_RE = re.compile(r'<belief\b[^>]*\bid="([^"]+)"')


def _mk_belief(
    bid: str,
    content: str,
    *,
    alpha: float = 9.0,
    beta: float = 1.0,
    locked: bool = False,
    session_id: str | None = None,
    retention_class: str = RETENTION_FACT,
) -> Belief:
    h = hashlib.sha256(f"{bid}:{content}".encode("utf-8")).hexdigest()
    return Belief(
        id=bid,
        content=content,
        content_hash=h,
        alpha=alpha,
        beta=beta,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_USER if locked else LOCK_NONE,
        locked_at="2026-01-01T00:00:00+00:00" if locked else None,
        created_at="2026-01-01T00:00:00+00:00",
        last_retrieved_at=None,
        session_id=session_id,
        origin=ORIGIN_AGENT_INFERRED,
        retention_class=retention_class,
    )


def _write_turns_log(transcripts_dir: Path, session_id: str) -> None:
    transcripts_dir.mkdir(parents=True, exist_ok=True)
    turns = [
        {
            "role": "user",
            "text": "how does the ledger reconcile step write audit rows",
            "session_id": session_id,
            "ts": "2026-01-01T00:00:00+00:00",
        },
        {
            "role": "assistant",
            "text": "Each ledger reconcile step writes an audit row.",
            "session_id": session_id,
            "ts": "2026-01-01T00:01:00+00:00",
        },
    ]
    (transcripts_dir / "turns.jsonl").write_text(
        "\n".join(json.dumps(t) for t in turns) + "\n",
        encoding="utf-8",
    )


def _fire_compact_session_start(
    tmp_path: Path,
    db: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    session_id: str = "s1",
) -> tuple[str, str]:
    cwd = tmp_path / "cwd"
    cwd.mkdir(parents=True, exist_ok=True)
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("AELFRICE_DB", str(db))
    monkeypatch.setenv("AELFRICE_USER_DB", str(home / "user.db"))
    monkeypatch.setenv("AELF_NO_SIDECAR_WARM", "1")
    monkeypatch.setenv("AELFRICE_WONDER_AUTOGC", "0")

    payload = json.dumps({
        "hook_event_name": "SessionStart",
        "source": "compact",
        "session_id": session_id,
        "cwd": str(cwd),
    })
    sout, serr = io.StringIO(), io.StringIO()
    rc = session_start(stdin=io.StringIO(payload), stdout=sout, stderr=serr)
    assert rc == 0
    assert "Traceback" not in serr.getvalue(), serr.getvalue()
    return sout.getvalue(), serr.getvalue()


def _extract_rebuild_block(stdout: str) -> str:
    start = stdout.index("<aelfrice-rebuild>")
    end = stdout.index("</aelfrice-rebuild>") + len("</aelfrice-rebuild>")
    return stdout[start:end]


def _assert_budget_exact_and_bounded(rebuild_block: str) -> tuple[int, int]:
    match = _BUDGET_RE.search(rebuild_block)
    assert match is not None, f"missing budget_used in:\n{rebuild_block}"
    numerator = int(match.group(1))
    denominator = int(match.group(2))
    belief_lines = [
        line
        for line in rebuild_block.splitlines()
        if line.lstrip().startswith("<belief ")
    ]
    expected = sum(len(line) + 1 for line in belief_lines)
    assert numerator == expected, (
        f"budget_used numerator {numerator} != summed <belief> lines {expected}"
    )
    assert numerator <= denominator, (
        f"budget_used numerator {numerator} exceeds denominator {denominator}"
    )
    return numerator, denominator


@pytest.mark.parametrize("alpha", [9.0, 1.0], ids=["with-core", "without-core"])
def test_300_short_session_beliefs_post_compaction_budget_used_bounded_and_exact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    alpha: float,
) -> None:
    """AC1 & AC2 on the #2024 300-short-session-beliefs reproduction store."""
    db = tmp_path / "memory.db"
    store = MemoryStore(str(db))
    try:
        for i in range(300):
            text = f"Harbor crane slot {i} moved north yesterday."
            h = hashlib.sha256(text.encode()).hexdigest()
            store.insert_belief(
                Belief(
                    id=h[:16],
                    content=text,
                    content_hash=h,
                    alpha=alpha,
                    beta=1.0,
                    type=BELIEF_FACTUAL,
                    lock_level=LOCK_NONE,
                    locked_at=None,
                    created_at="2026-01-01T00:00:00+00:00",
                    last_retrieved_at=None,
                    session_id="s1",
                    origin=ORIGIN_AGENT_INFERRED,
                    retention_class=RETENTION_FACT,
                )
            )
    finally:
        store.close()

    transcripts_dir = tmp_path / "transcripts"
    _write_turns_log(transcripts_dir, "s1")
    monkeypatch.setenv("AELFRICE_TRANSCRIPTS_DIR", str(transcripts_dir))

    out, _ = _fire_compact_session_start(
        tmp_path, db, monkeypatch, session_id="s1",
    )
    assert len(out) <= HOOK_PAYLOAD_CHAR_LIMIT
    rebuild_block = _extract_rebuild_block(out)
    numerator, denominator = _assert_budget_exact_and_bounded(rebuild_block)
    assert denominator == DEFAULT_REBUILDER_TOKEN_BUDGET * 4
    assert numerator > 0

    rebuild_log = tmp_path / "rebuild_logs" / "s1.jsonl"
    assert rebuild_log.is_file()
    rec = json.loads(rebuild_log.read_text(encoding="utf-8").splitlines()[-1])
    assert rec["pack_summary"]["n_packed"] < 300
    assert rec["pack_summary"]["n_dropped_by_budget"] > 0


def test_direct_rebuild_v14_rendered_line_budget_caps_300_short_beliefs(
    tmp_path: Path,
) -> None:
    """Pack loop itself charges rendered <belief> line length, not content / 4."""
    db = tmp_path / "memory.db"
    log_path = tmp_path / "rebuild.jsonl"
    store = MemoryStore(str(db))
    try:
        for i in range(300):
            text = f"Harbor crane slot {i} moved north yesterday."
            h = hashlib.sha256(text.encode()).hexdigest()
            store.insert_belief(
                Belief(
                    id=h[:16],
                    content=text,
                    content_hash=h,
                    alpha=9.0,
                    beta=1.0,
                    type=BELIEF_FACTUAL,
                    lock_level=LOCK_NONE,
                    locked_at=None,
                    created_at="2026-01-01T00:00:00+00:00",
                    last_retrieved_at=None,
                    session_id="s1",
                    origin=ORIGIN_AGENT_INFERRED,
                    retention_class=RETENTION_FACT,
                )
            )
        turns = [
            RecentTurn(
                role="user",
                text="how does the ledger reconcile step write audit rows",
                session_id="s1",
            ),
            RecentTurn(
                role="assistant",
                text="Each ledger reconcile step writes an audit row.",
                session_id="s1",
            ),
        ]
        block = rebuild_v14(
            turns,
            store,
            token_budget=DEFAULT_REBUILDER_TOKEN_BUDGET,
            rebuild_log_path=log_path,
            rebuild_log_enabled=True,
            session_id_for_log="s1",
            rendered_line_budget=True,
            bound_locks=True,
        )
    finally:
        store.close()

    numerator, denominator = _assert_budget_exact_and_bounded(block)
    assert denominator == 16000
    assert numerator <= 16000

    record = json.loads(log_path.read_text(encoding="utf-8").splitlines()[-1])
    assert record["pack_summary"]["n_packed"] < 300
    assert record["pack_summary"]["n_dropped_by_budget"] > 0


def test_fit_to_room_recomputes_budget_used_after_cutting_elements() -> None:
    """AC2: _fit_to_room updates budget_used to match surviving <belief> lines."""
    belief_lines = [
        f'    <belief id="B{i:015d}" locked="false" session_scoped="true">note {i} value</belief>'
        for i in range(40)
    ]
    orig_used = sum(len(line) + 1 for line in belief_lines)
    body = "\n".join([
        "<aelfrice-rebuild>",
        '  <recent-turns>',
        '    <turn role="user">check budget</turn>',
        "  </recent-turns>",
        f'  <retrieved-beliefs budget_used="{orig_used}/16000">',
        *belief_lines,
        "  </retrieved-beliefs>",
        "  <continue/>",
        "</aelfrice-rebuild>",
        "",
    ])

    # Room forces ~25 trailing elements to be removed.
    room = len(body) // 2
    trimmed = _fit_to_room(body, room, recompute_budget=True)
    assert len(trimmed) <= room
    surviving = [
        ln for ln in trimmed.splitlines() if ln.lstrip().startswith("<belief ")
    ]
    assert 0 < len(surviving) < len(belief_lines)
    numerator, denominator = _assert_budget_exact_and_bounded(trimmed)
    assert denominator == 16000
    assert numerator < orig_used

    # Tighter room removes the turn section and every <belief> element; numerator must be 0.
    turns_section_chars = len(
        '  <recent-turns>\n    <turn role="user">check budget</turn>\n  </recent-turns>\n'
    )
    empty_beliefs_room = len(body) - orig_used - turns_section_chars + 20
    trimmed_empty = _fit_to_room(body, empty_beliefs_room, recompute_budget=True)
    assert len(trimmed_empty) <= empty_beliefs_room
    assert '<belief ' not in trimmed_empty
    num_empty, _ = _assert_budget_exact_and_bounded(trimmed_empty)
    assert num_empty == 0


def test_bound_locks_keeps_render_order_and_emits_overflow_pointer(
    tmp_path: Path,
) -> None:
    """Locks exceeding token_budget stay in render order up to budget + one pointer."""
    store = MemoryStore(str(tmp_path / "locks.db"))
    try:
        lock_ids: list[str] = []
        for i in range(60):
            bid = f"L{i:015d}"
            lock_ids.append(bid)
            store.insert_belief(
                _mk_belief(bid, f"lock rule {i:02d} " + "q" * 290, locked=True)
            )
        store.insert_belief(
            _mk_belief("S000000000000001", "tiny session note", session_id="s1")
        )
        turns = [RecentTurn(role="user", text="unrelated prompt", session_id="s1")]
        block = rebuild_v14(
            turns,
            store,
            token_budget=DEFAULT_REBUILDER_TOKEN_BUDGET,
            rendered_line_budget=True,
            bound_locks=True,
        )
    finally:
        store.close()

    _assert_budget_exact_and_bounded(block)
    kept_ids = _BELIEF_ID_RE.findall(block)
    assert 0 < len(kept_ids) < 60
    assert kept_ids == lock_ids[: len(kept_ids)]
    # Session-scoped hit must not jump ahead of omitted locks.
    assert "S000000000000001" not in kept_ids
    omitted_count = 60 - len(kept_ids)
    pointer_lines = [
        ln for ln in block.splitlines() if "user lock(s) did not fit" in ln
    ]
    assert len(pointer_lines) == 1
    assert f"{omitted_count} user lock(s) did not fit" in pointer_lines[0]
    assert "aelf locked" in pointer_lines[0]


def test_60_lock_store_post_compaction_shows_or_names_every_lock_and_no_repeats(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC3: 60-lock store shows/names/counts every lock in baseline and repeats none in rebuild."""
    # Arm A: 60 locks of 303 chars (baseline overflows 9,500-char payload limit).
    db_long = tmp_path / "long_locks.db"
    long_ids: list[str] = []
    store = MemoryStore(str(db_long))
    try:
        for i in range(60):
            bid = f"L{i:015d}"
            long_ids.append(bid)
            store.insert_belief(
                _mk_belief(bid, f"rule {i:02d} " + "x" * 295, locked=True)
            )
    finally:
        store.close()

    tdir = tmp_path / "transcripts"
    _write_turns_log(tdir, "s1")
    monkeypatch.setenv("AELFRICE_TRANSCRIPTS_DIR", str(tdir))

    out_long, _ = _fire_compact_session_start(
        tmp_path / "a", db_long, monkeypatch, session_id="s1",
    )
    assert len(out_long) <= HOOK_PAYLOAD_CHAR_LIMIT
    b_start = out_long.index(SESSION_START_OPEN_TAG)
    b_close = out_long.index(SESSION_START_CLOSE_TAG) + len(SESSION_START_CLOSE_TAG)
    r_start = out_long.index("<aelfrice-rebuild>") if "<aelfrice-rebuild>" in out_long else len(out_long)
    baseline_long = out_long[b_start:r_start]
    assert b_close <= r_start
    shown_long = _BELIEF_ID_RE.findall(baseline_long)
    assert shown_long
    omitted_long = [bid for bid in long_ids if bid not in shown_long]
    assert omitted_long
    assert f"{len(omitted_long)} user lock(s) did not fit" in baseline_long
    assert "aelf locked" in baseline_long
    for bid in omitted_long[:20]:
        assert bid in baseline_long
    if len(omitted_long) > 20:
        assert f"and {len(omitted_long) - 20} more" in baseline_long

    rebuild_part_long = out_long[r_start:]
    for bid in shown_long:
        assert bid not in rebuild_part_long

    # Arm B: 60 shorter locks that ALL fit in baseline, plus session-scoped hits.
    # Rebuild has remaining room and must emit session hits without repeating any shown lock.
    db_short = tmp_path / "short_locks.db"
    short_ids: list[str] = []
    store2 = MemoryStore(str(db_short))
    try:
        for i in range(60):
            bid = f"S{i:015d}"
            short_ids.append(bid)
            store2.insert_belief(
                _mk_belief(bid, f"short rule {i:02d} stays true", locked=True)
            )
        for i in range(5):
            store2.insert_belief(
                _mk_belief(
                    f"H{i:015d}",
                    f"session note {i} about crane slot",
                    alpha=1.0,
                    beta=1.0,
                    session_id="s1",
                )
            )
    finally:
        store2.close()

    out_short, _ = _fire_compact_session_start(
        tmp_path / "b", db_short, monkeypatch, session_id="s1",
    )
    assert len(out_short) <= HOOK_PAYLOAD_CHAR_LIMIT
    b2_end = out_short.index(SESSION_START_CLOSE_TAG) + len(SESSION_START_CLOSE_TAG)
    baseline_short = out_short[out_short.index(SESSION_START_OPEN_TAG) : b2_end]
    shown_short = set(_BELIEF_ID_RE.findall(baseline_short))
    assert shown_short == set(short_ids)

    rebuild_short = _extract_rebuild_block(out_short)
    rebuild_ids = set(_BELIEF_ID_RE.findall(rebuild_short))
    assert not (shown_short & rebuild_ids), (
        f"rebuild repeated baseline locks: {sorted(shown_short & rebuild_ids)}"
    )
    assert any(bid.startswith("H") for bid in rebuild_ids)
    _assert_budget_exact_and_bounded(rebuild_short)


def test_snapshot_beliefs_charged_at_rendered_line_length(tmp_path: Path) -> None:
    """Snapshot beliefs render up to 500 chars in rebuild and must not be undercharged."""
    store = MemoryStore(str(tmp_path / "snap.db"))
    try:
        for i in range(40):
            content = f"Headline {i}. " + ("detail " * 70)
            store.insert_belief(
                _mk_belief(
                    f"N{i:015d}",
                    content,
                    session_id="s1",
                    retention_class=RETENTION_SNAPSHOT,
                )
            )
        turns = [RecentTurn(role="user", text="unrelated", session_id="s1")]
        block = rebuild_v14(
            turns,
            store,
            token_budget=1000,  # 4000 chars -> ~7 beliefs of ~580 chars each
            rendered_line_budget=True,
            bound_locks=True,
        )
    finally:
        store.close()

    numerator, denominator = _assert_budget_exact_and_bounded(block)
    assert denominator == 4000
    assert numerator <= 4000


def test_post_compaction_restores_locks_then_core_then_bounded_rebuild(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#2039 / IB-25 order holds alongside #2024's bounded rebuild budget_used."""
    db = tmp_path / "combo.db"
    store = MemoryStore(str(db))
    try:
        store.insert_belief(
            _mk_belief("L000000000000001", "Always run checks before commit.", locked=True)
        )
        store.insert_belief(
            _mk_belief("C000000000000001", "Core architecture note unrelated to turns.", alpha=5.0, beta=1.0)
        )
        record_core_evidence(store, "C000000000000001")
        store.insert_belief(
            _mk_belief("S000000000000001", "Session note about audit row.", alpha=1.0, beta=1.0, session_id="s1")
        )
    finally:
        store.close()

    tdir = tmp_path / "transcripts"
    _write_turns_log(tdir, "s1")
    monkeypatch.setenv("AELFRICE_TRANSCRIPTS_DIR", str(tdir))

    out, _ = _fire_compact_session_start(tmp_path, db, monkeypatch, session_id="s1")
    assert out.index("L000000000000001") < out.index(CORE_OPEN_TAG) < out.index("C000000000000001") < out.index("<aelfrice-rebuild>")
    rebuild_block = _extract_rebuild_block(out)
    assert "L000000000000001" not in rebuild_block
    assert "S000000000000001" in rebuild_block
    _assert_budget_exact_and_bounded(rebuild_block)


def test_config_docs_describe_rebuilder_token_budget_unit_and_bounds() -> None:
    config_md = (Path(__file__).resolve().parents[1] / "docs" / "user" / "CONFIG.md").read_text(
        encoding="utf-8"
    )
    assert "### `token_budget`" in config_md
    assert "16000" in config_md
    assert "4 characters" in config_md or "4-character" in config_md
    assert "aelf locked" in config_md
    assert "cadence-checkpoint" in config_md
    assert "rendered_line_budget=True" in config_md


def _seed_short_session_beliefs(
    db: Path,
    count: int,
    *,
    alpha: float = 1.0,
    session_id: str = "s1",
) -> None:
    store = MemoryStore(str(db))
    try:
        for i in range(count):
            text = f"Harbor crane slot {i:03d} moved north yesterday."
            h = hashlib.sha256(text.encode()).hexdigest()
            store.insert_belief(
                Belief(
                    id=h[:16],
                    content=text,
                    content_hash=h,
                    alpha=alpha,
                    beta=1.0,
                    type=BELIEF_FACTUAL,
                    lock_level=LOCK_NONE,
                    locked_at=None,
                    created_at="2026-01-01T00:00:00+00:00",
                    last_retrieved_at=None,
                    session_id=session_id,
                    origin=ORIGIN_AGENT_INFERRED,
                    retention_class=RETENTION_FACT,
                )
            )
    finally:
        store.close()


def _isolate_hook_env(
    tmp_path: Path,
    db: Path,
    transcripts_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    cwd = tmp_path / "cwd"
    cwd.mkdir(parents=True, exist_ok=True)
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("AELFRICE_DB", str(db))
    monkeypatch.setenv("AELFRICE_USER_DB", str(home / "user.db"))
    monkeypatch.setenv("AELFRICE_TRANSCRIPTS_DIR", str(transcripts_dir))
    monkeypatch.setenv("AELF_NO_SIDECAR_WARM", "1")
    monkeypatch.setenv("AELFRICE_WONDER_AUTOGC", "0")
    for var in (
        "AELFRICE_CADENCE_ENABLED",
        "AELFRICE_CADENCE_POLICY",
        "AELFRICE_CADENCE_K",
        "AELFRICE_CADENCE_CTX_THRESHOLD",
        "AELFRICE_CADENCE_CTX_BYTE_WINDOW",
    ):
        monkeypatch.delenv(var, raising=False)
    return cwd


def test_cadence_checkpoint_stop_side_uses_rendered_line_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stop-side cadence rebuild packs at rendered-line currency."""
    db = tmp_path / "memory.db"
    _seed_short_session_beliefs(db, 300, alpha=9.0, session_id="s1")
    transcripts_dir = tmp_path / "transcripts"
    _write_turns_log(transcripts_dir, "s1")
    cwd = _isolate_hook_env(tmp_path, db, transcripts_dir, monkeypatch)

    body = _run_cadence_rebuild({"session_id": "s1", "cwd": str(cwd)}, cwd)
    assert body is not None
    numerator, denominator = _assert_budget_exact_and_bounded(body)
    assert denominator == DEFAULT_REBUILDER_TOKEN_BUDGET * 4
    assert numerator > 0

    rebuild_log = tmp_path / "rebuild_logs" / "s1.jsonl"
    assert rebuild_log.is_file()
    rec = json.loads(rebuild_log.read_text(encoding="utf-8").splitlines()[-1])
    assert rec["pack_summary"]["n_packed"] < 300
    assert rec["pack_summary"]["n_dropped_by_budget"] > 0


def test_run_cadence_rebuild_recomputes_budget_used_after_fit_to_room(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bounded _run_cadence_rebuild packs to room_chars and keeps budget_used exact."""
    db = tmp_path / "memory.db"
    _seed_short_session_beliefs(db, 30, alpha=1.0, session_id="s1")
    transcripts_dir = tmp_path / "transcripts"
    transcripts_dir.mkdir(parents=True, exist_ok=True)
    turns = [
        {
            "role": "user",
            "text": "turn 0: " + ("how does the ledger reconcile step write audit rows " * 4),
            "session_id": "s1",
            "ts": "2026-01-01T00:00:00+00:00",
        },
        {
            "role": "assistant",
            "text": "turn 1: " + ("each ledger reconcile step writes an audit row " * 4),
            "session_id": "s1",
            "ts": "2026-01-01T00:01:00+00:00",
        },
    ]
    (transcripts_dir / "turns.jsonl").write_text(
        "\n".join(json.dumps(t) for t in turns) + "\n",
        encoding="utf-8",
    )
    cwd = _isolate_hook_env(tmp_path, db, transcripts_dir, monkeypatch)

    body = _run_cadence_rebuild(
        {"session_id": "s1", "cwd": str(cwd)},
        cwd,
        room_chars=1200,
    )
    assert body is not None
    assert len(body) <= 1200
    numerator, denominator = _assert_budget_exact_and_bounded(body)
    assert denominator == 1200
    assert numerator > 0

    surviving = [ln for ln in body.splitlines() if ln.lstrip().startswith("<belief ")]
    rebuild_log = tmp_path / "rebuild_logs" / "s1.jsonl"
    rec = json.loads(rebuild_log.read_text(encoding="utf-8").splitlines()[-1])
    assert 0 < len(surviving) == rec["pack_summary"]["n_packed"]
    assert rec["pack_summary"]["n_dropped_by_budget"] > 0


def test_ups_cadence_checkpoint_uses_rendered_line_budget_and_recomputes_budget_used(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """UserPromptSubmit <cadence-checkpoint> packs within room_chars and keeps budget_used exact."""
    db = tmp_path / "memory.db"
    # 80 * 12 content tokens = 960 <= room // 4 (~1364), so only rendered-line
    # accounting (~80 * 32 = 2560 > 1364) drops beliefs during packing.
    _seed_short_session_beliefs(db, 80, alpha=1.0, session_id="s1")

    transcripts_dir = tmp_path / "transcripts"
    transcripts_dir.mkdir(parents=True, exist_ok=True)
    turns = [
        {
            "role": "user" if i % 2 == 0 else "assistant",
            "text": f"turn {i}: " + ("how does the ledger reconcile step write audit rows " * 5),
            "session_id": "s1",
            "ts": f"2026-01-01T00:0{i}:00+00:00",
        }
        for i in range(6)
    ]
    (transcripts_dir / "turns.jsonl").write_text(
        "\n".join(json.dumps(t) for t in turns) + "\n",
        encoding="utf-8",
    )
    cwd = _isolate_hook_env(tmp_path, db, transcripts_dir, monkeypatch)
    (cwd / ".aelfrice.toml").write_text(
        '[cadence]\nenabled = true\npolicy = "p1_every_k_turns"\nk = 5\n',
        encoding="utf-8",
    )
    (db.parent / "session_injected_ids.json").write_text(
        json.dumps({
            "session_id": "s1",
            "ring": [],
            "ring_max": 200,
            "next_fire_idx": 5,
            "evicted_total": 0,
        }),
        encoding="utf-8",
    )

    payload = json.dumps({
        "hook_event_name": "UserPromptSubmit",
        "session_id": "s1",
        "transcript_path": "/dev/null",
        "cwd": str(cwd),
        "prompt": "how does the ledger reconcile step write audit rows",
    })
    sout, serr = io.StringIO(), io.StringIO()
    rc = user_prompt_submit(stdin=io.StringIO(payload), stdout=sout, stderr=serr)
    assert rc == 0
    assert "Traceback" not in serr.getvalue(), serr.getvalue()
    out = sout.getvalue()
    assert len(out) <= HOOK_PAYLOAD_CHAR_LIMIT
    assert "<cadence-checkpoint>" in out

    ck_start = out.index("<cadence-checkpoint>")
    ck_end = out.index("</cadence-checkpoint>") + len("</cadence-checkpoint>")
    checkpoint = out[ck_start:ck_end]
    rebuild_block = _extract_rebuild_block(checkpoint)
    numerator, _denominator = _assert_budget_exact_and_bounded(rebuild_block)
    assert numerator > 0

    surviving = [
        ln for ln in rebuild_block.splitlines() if ln.lstrip().startswith("<belief ")
    ]
    rebuild_log = tmp_path / "rebuild_logs" / "s1.jsonl"
    assert rebuild_log.is_file()
    rec = json.loads(rebuild_log.read_text(encoding="utf-8").splitlines()[-1])
    assert rec["pack_summary"]["n_packed"] < 80
    assert rec["pack_summary"]["n_dropped_by_budget"] > 0
    assert 0 < len(surviving) == rec["pack_summary"]["n_packed"]
