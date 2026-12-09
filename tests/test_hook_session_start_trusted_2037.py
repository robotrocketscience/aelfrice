"""Focused tests for IB-22 (#2037): SessionStart carries locks, then trusted memories."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from aelfrice.core_gate import CLASSIFIER_VERSION
from aelfrice.injection_ledger import LEDGER_FILENAME
from aelfrice.hook import (
    AUDIT_HOOK_SESSION_START,
    SESSION_START_CLOSE_TAG,
    SESSION_START_CORE_BUDGET_ENV,
    SESSION_START_OPEN_TAG,
    _audit_path_for_db,
    _SPECULATIVE_FRAMING_SENTENCE,
    read_hook_audit,
    session_start,
)
from aelfrice.models import (
    BELIEF_FACTUAL,
    BELIEF_SPECULATIVE,
    CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
    LOCK_NONE,
    LOCK_USER,
    ORIGIN_AGENT_INFERRED,
    ORIGIN_SPECULATIVE,
    ORIGIN_USER_STATED,
    Belief,
)
from aelfrice.store import MemoryStore
from tests.core_evidence import record_core_evidence_for_store

pytestmark = pytest.mark.timeout(60)


def _mk(
    bid: str,
    content: str,
    *,
    locked: bool = False,
    alpha: float = 1.0,
    beta: float = 1.0,
    origin: str = ORIGIN_USER_STATED,
    typ: str = BELIEF_FACTUAL,
    created_at: str = "2026-08-01T09:00:00+00:00",
) -> Belief:
    return Belief(
        id=bid,
        content=content,
        content_hash=f"h_{bid}",
        alpha=alpha,
        beta=beta,
        type=typ,
        lock_level=LOCK_USER if locked else LOCK_NONE,
        locked_at="2026-08-01T09:00:00+00:00" if locked else None,
        created_at=created_at,
        last_retrieved_at=None,
        origin=origin,
    )


def _fire(
    db: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    source: str | None = "startup",
    session_id: str = "s-2037",
) -> tuple[str, str]:
    monkeypatch.setenv("AELFRICE_DB", str(db))
    monkeypatch.setenv("AELF_NO_SIDECAR_WARM", "1")
    monkeypatch.setenv("AELFRICE_WONDER_AUTOGC", "0")
    monkeypatch.setenv("AELFRICE_SESSIONSTART_RECAP", "0")
    payload_dict: dict[str, object] = {
        "hook_event_name": "SessionStart",
        "session_id": session_id,
        "cwd": str(db.parent),
    }
    if source is not None:
        payload_dict["source"] = source
    payload = json.dumps(payload_dict)
    sout, serr = io.StringIO(), io.StringIO()
    rc = session_start(stdin=io.StringIO(payload), stdout=sout, stderr=serr)
    assert rc == 0
    return sout.getvalue(), serr.getvalue()


@pytest.mark.parametrize("source", ["startup", "resume", "clear", "", None])
def test_session_start_emits_locks_then_trusted_by_posterior(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str | None,
) -> None:
    db = tmp_path / "memory.db"
    store = MemoryStore(str(db))
    try:
        store.insert_belief(_mk("L1", "locked rule alpha", locked=True))
        store.insert_belief(_mk("T_HIGH", "high confidence fact", alpha=9.0, beta=1.0))
        store.insert_belief(_mk("T_MID", "medium confidence fact", alpha=4.0, beta=1.0))
        store.insert_belief(_mk("LOW", "unconfirmed low posterior fact", alpha=1.0, beta=1.0))
        record_core_evidence_for_store(store)
    finally:
        store.close()

    out, _ = _fire(db, monkeypatch, source=source)
    assert out.startswith(SESSION_START_OPEN_TAG + "\n")
    assert SESSION_START_CLOSE_TAG in out
    assert "LOW" not in out and "unconfirmed low posterior fact" not in out
    pos_lock = out.index('id="L1"')
    pos_high = out.index('id="T_HIGH"')
    pos_mid = out.index('id="T_MID"')
    assert pos_lock < pos_high < pos_mid


def test_session_start_emits_trusted_without_locks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = tmp_path / "memory.db"
    store = MemoryStore(str(db))
    try:
        store.insert_belief(_mk("T1", "confirmed standalone rule", alpha=5.0, beta=1.0))
        record_core_evidence_for_store(store)
    finally:
        store.close()

    out, _ = _fire(db, monkeypatch, source="startup")
    assert SESSION_START_OPEN_TAG in out
    assert '<belief id="T1" lock="none">confirmed standalone rule</belief>' in out


def test_session_start_includes_corroborated_beliefs_and_honors_core_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = tmp_path / "memory.db"
    store = MemoryStore(str(db))
    try:
        store.insert_belief(_mk("L1", "locked rule", locked=True))
        store.insert_belief(_mk("CORR_OK", "corroborated across episodes", alpha=1.0, beta=1.0))
        store.record_corroboration(
            "CORR_OK",
            source_type=CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
            session_id="s-a",
            ts="2026-08-02T09:00:00+00:00",
        )
        store.record_corroboration(
            "CORR_OK",
            source_type=CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
            session_id="s-b",
            ts="2026-08-03T09:00:00+00:00",
        )
        store.insert_belief(_mk("GATED_C", "rejected by core gate", alpha=9.0, beta=1.0))
        assert CLASSIFIER_VERSION is not None
        store.put_core_gate_labels(
            {"h_GATED_C": "C"},
            classifier_version=CLASSIFIER_VERSION,
            batch_id=None,
            labeled_at="2026-08-03T10:00:00+00:00",
        )
        record_core_evidence_for_store(store)
    finally:
        store.close()

    out, _ = _fire(db, monkeypatch, source="startup")
    assert out.index('id="L1"') < out.index('id="CORR_OK"')
    assert "GATED_C" not in out


def test_session_start_budget_ceiling_and_audit_exclude_dropped_trusted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = tmp_path / "memory.db"
    store = MemoryStore(str(db))
    try:
        store.insert_belief(_mk("L1", "always kept lock", locked=True))
        for i in range(8):
            store.insert_belief(
                _mk(
                    f"T{i:02d}",
                    f"trusted belief {i} " + "x" * 900,
                    alpha=float(20 - i),
                    beta=1.0,
                )
            )
        record_core_evidence_for_store(store)
    finally:
        store.close()

    monkeypatch.setenv(SESSION_START_CORE_BUDGET_ENV, "0")
    monkeypatch.setenv("AELFRICE_HOOK_BLOCK_CEILING", "700")
    monkeypatch.setenv("AELFRICE_HOOK_AUDIT", "1")
    monkeypatch.setenv("AELFRICE_TURN_DIFFERENTIAL", "1")
    out, err = _fire(db, monkeypatch, source="startup", session_id="s-trim")
    assert "block over its limit, dropped" in err
    assert 'id="L1"' in out

    shown_trusted = [f"T{i:02d}" for i in range(8) if f'id="T{i:02d}"' in out]
    assert 0 < len(shown_trusted) < 8
    rows = [
        r for r in read_hook_audit(_audit_path_for_db(db))
        if r.get("hook") == AUDIT_HOOK_SESSION_START
    ]
    row = rows[-1]
    assert row["rendered_block"] == out
    assert row["n_locked"] == 1
    assert row["n_beliefs"] == 1 + len(shown_trusted)
    assert [b["id"] for b in row["beliefs"]] == ["L1", *shown_trusted]  # type: ignore[index]

    ledger = json.loads((tmp_path / LEDGER_FILENAME).read_text(encoding="utf-8"))
    assert ledger["rendered"] == ["L1", *shown_trusted]


def test_session_start_compact_emits_locks_then_core_section(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compaction (IB-25 / #2039) emits locks first, then core beliefs inside <core>."""
    db = tmp_path / "memory.db"
    store = MemoryStore(str(db))
    try:
        store.insert_belief(_mk("L1", "locked rule", locked=True))
        store.insert_belief(_mk("T1", "high confidence fact", alpha=9.0, beta=1.0))
        record_core_evidence_for_store(store)
    finally:
        store.close()

    out, _ = _fire(db, monkeypatch, source="compact")
    assert 'id="L1"' in out
    assert 'id="T1"' in out
    assert out.index('id="L1"') < out.index("<core>") < out.index('id="T1"')


def test_session_start_marks_speculative_trusted_belief(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = tmp_path / "memory.db"
    store = MemoryStore(str(db))
    try:
        store.insert_belief(_mk("L1", "locked rule", locked=True))
        store.insert_belief(
            _mk(
                "SPEC1",
                "high-confidence speculative conjecture",
                alpha=9.0,
                beta=1.0,
                origin=ORIGIN_SPECULATIVE,
                typ=BELIEF_SPECULATIVE,
            )
        )
        store.insert_belief(
            _mk(
                "REAL1",
                "high-confidence agent fact",
                alpha=8.0,
                beta=1.0,
                origin=ORIGIN_AGENT_INFERRED,
            )
        )
        record_core_evidence_for_store(store)
    finally:
        store.close()

    out, _ = _fire(db, monkeypatch, source="startup")
    assert 'id="SPEC1" lock="none" speculative="1"' in out
    assert _SPECULATIVE_FRAMING_SENTENCE in out
    assert out.index('id="L1"') < out.index('id="SPEC1"') < out.index('id="REAL1"')


def test_session_start_default_core_budget_packs_highest_posterior_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = tmp_path / "memory.db"
    store = MemoryStore(str(db))
    try:
        store.insert_belief(_mk("L1", "locked rule", locked=True))
        for i in range(10):
            store.insert_belief(
                _mk(
                    f"C{i:02d}",
                    f"core candidate {i} " + "y" * 900,
                    alpha=float(20 - i),
                    beta=1.0,
                )
            )
        record_core_evidence_for_store(store)
    finally:
        store.close()

    monkeypatch.delenv(SESSION_START_CORE_BUDGET_ENV, raising=False)
    out, _ = _fire(db, monkeypatch, source="startup")
    shown = [f"C{i:02d}" for i in range(10) if f'id="C{i:02d}"' in out]
    # 900+ char belief is ~245 tokens; default 1500-token core budget packs 6 of 10.
    assert shown == [f"C{i:02d}" for i in range(len(shown))]
    assert 0 < len(shown) < 10


def test_session_start_emits_locks_when_trusted_selection_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aelfrice import hook as hook_mod

    db = tmp_path / "memory.db"
    store = MemoryStore(str(db))
    try:
        store.insert_belief(_mk("L1", "locked rule survives failure", locked=True))
    finally:
        store.close()

    def boom(_locked_ids: set[str]) -> list[Belief]:
        raise RuntimeError("corroboration read failed")

    monkeypatch.setattr(hook_mod, "_retrieve_session_start_trusted_beliefs", boom)
    out, err = _fire(db, monkeypatch, source="startup")
    assert 'id="L1"' in out
    assert "locked rule survives failure" in out
    assert "session-start trusted memories failed (non-fatal): corroboration read failed" in err


def test_session_start_trusted_respects_project_context_and_locks_first_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace

    db = tmp_path / "memory.db"
    store = MemoryStore(str(db))
    try:
        store.insert_belief(_mk("L1", "locked rule comes first", locked=True))
        store.insert_belief(
            replace(
                _mk("CORE_A", "project A trusted memory", alpha=9.0, beta=1.0),
                project_context="proj-a",
            )
        )
        store.insert_belief(
            replace(
                _mk("CORE_B", "project B secret memory", alpha=10.0, beta=1.0),
                project_context="proj-b",
            )
        )
        record_core_evidence_for_store(store)
    finally:
        store.close()

    monkeypatch.setenv("AELFRICE_PROJECT_CONTEXT", "proj-a")
    monkeypatch.setenv("AELFRICE_ORDER_POLICY", "locks_last")
    out, _ = _fire(db, monkeypatch, source="startup")
    assert 'id="L1"' in out
    assert 'id="CORE_A"' in out
    assert 'id="CORE_B"' not in out
    assert out.index('id="L1"') < out.index('id="CORE_A"')


def test_session_start_trusted_respects_session_exclusions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aelfrice.hook import _session_state_path
    from aelfrice.session_exclusions import add_exclusion, exclusions_path

    db = tmp_path / "memory.db"
    store = MemoryStore(str(db))
    try:
        store.insert_belief(_mk("L1", "locked rule", locked=True))
        store.insert_belief(_mk("C_KEEP", "kept trusted memory", alpha=9.0, beta=1.0))
        store.insert_belief(_mk("C_EXCL", "excluded secret memory", alpha=10.0, beta=1.0))
        record_core_evidence_for_store(store)
    finally:
        store.close()

    monkeypatch.setenv("AELFRICE_DB", str(db))
    state_path = _session_state_path()
    assert state_path is not None
    add_exclusion(exclusions_path(state_path.parent), "s-excl", "excluded secret")
    out, _ = _fire(db, monkeypatch, source="startup", session_id="s-excl")
    assert 'id="C_KEEP"' in out
    assert 'id="C_EXCL"' not in out
