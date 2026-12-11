"""Tests for #2094 (onboard host provenance) and #2090 (check->emit plan reuse)."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import pytest

import aelfrice.classification as classification
from aelfrice.classification import (
    HostClassification,
    accept_classifications,
    check_onboard_candidates,
    onboard_typing_prompt_hash,
    start_onboard_session,
)
from aelfrice.classification_core import rule_set_hash
from aelfrice.cli import main
from aelfrice.models import BELIEF_FACTUAL, BELIEF_REQUIREMENT, ONBOARD_STATE_PENDING
from aelfrice.store import MemoryStore


@pytest.fixture(autouse=True)
def isolated_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    db_path = tmp_path / "aelf.db"
    monkeypatch.setenv("AELFRICE_DB", str(db_path))
    return db_path


def _populate_repo(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "README.md").write_text(
        "This project must use uv for dependency resolution and test runs.\n\n"
        "We prefer linear fast-forward commits onto main after CI passes.\n\n"
        "The store uses SQLite WAL mode with FTS5 indexing for belief lookup.\n",
        encoding="utf-8",
    )
    (root / "module.py").write_text(
        '"""Core onboard classification helper module for repository facts."""\n\n'
        "def compute_budget() -> int:\n"
        '    """Compute the fixed budget window for onboard batching."""\n'
        "    return 50\n",
        encoding="utf-8",
    )


def _run_cli(
    *argv: str,
    stdin: str | None = None,
    monkeypatch: pytest.MonkeyPatch | None = None,
) -> tuple[int, str]:
    if stdin is not None:
        assert monkeypatch is not None
        monkeypatch.setattr("sys.stdin", io.StringIO(stdin))
    buf = io.StringIO()
    code = main(argv=list(argv), out=buf)
    return code, buf.getvalue()


def _ingest_rows_for_content(store: MemoryStore, needle: str) -> list[dict[str, object]]:
    for bid in store.list_belief_ids():
        belief = store.get_belief(bid)
        if belief is not None and needle in belief.content:
            return store.iter_ingest_log_for_belief(bid)
    return []


def test_onboard_typing_prompt_hash_is_stable_sha256() -> None:
    digest = onboard_typing_prompt_hash()
    assert len(digest) == 64
    assert all(ch in "0123456789abcdef" for ch in digest)
    assert digest == onboard_typing_prompt_hash()


def test_accept_classifications_records_host_provenance_with_unchanged_rule_set_hash(
    tmp_path: Path,
) -> None:
    expected_rule_hash = rule_set_hash()

    repo_a = tmp_path / "repo_a"
    _populate_repo(repo_a)
    store_a = MemoryStore(tmp_path / "a.db")
    try:
        sess_a = start_onboard_session(store_a, repo_a, now="2026-12-01T00:00:00Z")
        assert len(sess_a.sentences) >= 2
        prompt_a = "Prompt variant alpha for testing host provenance."
        accept_classifications(
            store_a,
            sess_a.session_id,
            [
                HostClassification(
                    index=s.index,
                    belief_type=BELIEF_REQUIREMENT if s.index == 0 else BELIEF_FACTUAL,
                    persist=True,
                    model="model-alpha",
                    prompt=prompt_a,
                )
                for s in sess_a.sentences
            ],
            now="2026-12-01T00:01:00Z",
        )
        rows_a = _ingest_rows_for_content(store_a, sess_a.sentences[0].text)
        assert len(rows_a) == 1
        assert rows_a[0]["rule_set_hash"] == expected_rule_hash
        meta_a = rows_a[0]["raw_meta"]
        assert isinstance(meta_a, dict)
        assert meta_a["host_model"] == "model-alpha"
        assert meta_a["host_prompt_hash"] == hashlib.sha256(prompt_a.encode("utf-8")).hexdigest()
    finally:
        store_a.close()

    repo_b = tmp_path / "repo_b"
    _populate_repo(repo_b)
    store_b = MemoryStore(tmp_path / "b.db")
    try:
        sess_b = start_onboard_session(store_b, repo_b, now="2026-12-01T00:00:00Z")
        prompt_b = "Prompt variant beta for testing host provenance."
        accept_classifications(
            store_b,
            sess_b.session_id,
            [
                HostClassification(
                    index=s.index,
                    belief_type=BELIEF_REQUIREMENT if s.index == 0 else BELIEF_FACTUAL,
                    persist=True,
                    model="model-beta",
                    prompt=prompt_b,
                )
                for s in sess_b.sentences
            ],
            now="2026-12-01T00:01:00Z",
        )
        rows_b = _ingest_rows_for_content(store_b, sess_b.sentences[0].text)
        assert len(rows_b) == 1
        assert rows_b[0]["rule_set_hash"] == expected_rule_hash
        meta_b = rows_b[0]["raw_meta"]
        assert isinstance(meta_b, dict)
        assert meta_b["host_model"] == "model-beta"
        assert meta_b["host_prompt_hash"] == hashlib.sha256(prompt_b.encode("utf-8")).hexdigest()
        assert meta_a["host_model"] != meta_b["host_model"]
        assert meta_a["host_prompt_hash"] != meta_b["host_prompt_hash"]
    finally:
        store_b.close()

    # Omitting model/prompt defaults host_prompt_hash to shipped template hash.
    repo_c = tmp_path / "repo_c"
    _populate_repo(repo_c)
    store_c = MemoryStore(tmp_path / "c.db")
    try:
        sess_c = start_onboard_session(store_c, repo_c, now="2026-12-01T00:00:00Z")
        accept_classifications(
            store_c,
            sess_c.session_id,
            [
                HostClassification(index=s.index, belief_type=BELIEF_FACTUAL, persist=True)
                for s in sess_c.sentences
            ],
            now="2026-12-01T00:01:00Z",
        )
        rows_c = _ingest_rows_for_content(store_c, sess_c.sentences[0].text)
        assert len(rows_c) == 1
        assert rows_c[0]["rule_set_hash"] == expected_rule_hash
        meta_c = rows_c[0]["raw_meta"]
        assert isinstance(meta_c, dict)
        assert "host_model" not in meta_c
        assert meta_c["host_prompt_hash"] == onboard_typing_prompt_hash()
    finally:
        store_c.close()


def test_cli_accept_classifications_parses_top_level_and_entry_provenance(
    isolated_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    _populate_repo(repo)
    code, out = _run_cli("onboard", str(repo), "--emit-candidates", "--yes")
    assert code == 0
    emitted = json.loads(out)
    session_id = emitted["session_id"]
    sentences = emitted["sentences"]
    assert len(sentences) >= 2

    bad_payload = {
        "model": 123,
        "classifications": [
            {"index": s["index"], "belief_type": BELIEF_FACTUAL, "persist": True}
            for s in sentences
        ],
    }
    bad_code, _ = _run_cli(
        "onboard",
        "--accept-classifications",
        "--session-id",
        session_id,
        "--classifications-file",
        "-",
        stdin=json.dumps(bad_payload),
        monkeypatch=monkeypatch,
    )
    assert bad_code == 1
    store = MemoryStore(isolated_db)
    try:
        sess = store.get_onboard_session(session_id)
        assert sess is not None
        assert sess.state == ONBOARD_STATE_PENDING
    finally:
        store.close()

    custom_prompt = "Override prompt for index 0."
    good_payload = {
        "model": "default-host-model",
        "prompt": "Top-level batch prompt.",
        "classifications": [
            {
                "index": s["index"],
                "belief_type": BELIEF_FACTUAL,
                "persist": True,
                **(
                    {"model": "override-model", "prompt": custom_prompt}
                    if idx == 0
                    else {}
                ),
            }
            for idx, s in enumerate(sentences)
        ],
        "edges": [],
    }
    good_code, _ = _run_cli(
        "onboard",
        "--accept-classifications",
        "--session-id",
        session_id,
        "--classifications-file",
        "-",
        stdin=json.dumps(good_payload),
        monkeypatch=monkeypatch,
    )
    assert good_code == 0

    store = MemoryStore(isolated_db)
    try:
        r0 = _ingest_rows_for_content(store, sentences[0]["text"])
        r1 = _ingest_rows_for_content(store, sentences[1]["text"])
        assert len(r0) == 1 and len(r1) == 1
        m0 = r0[0]["raw_meta"]
        m1 = r1[0]["raw_meta"]
        assert isinstance(m0, dict) and isinstance(m1, dict)
        assert m0["host_model"] == "override-model"
        assert m0["host_prompt_hash"] == hashlib.sha256(custom_prompt.encode("utf-8")).hexdigest()
        assert m1["host_model"] == "default-host-model"
        assert m1["host_prompt_hash"] == hashlib.sha256(
            "Top-level batch prompt.".encode("utf-8")
        ).hexdigest()
    finally:
        store.close()


def test_check_plan_out_reused_once_by_start_onboard_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    _populate_repo(repo)
    plan_path = tmp_path / "plan.json"

    baseline_store = MemoryStore(tmp_path / "baseline.db")
    try:
        baseline = start_onboard_session(baseline_store, repo, now="2026-12-01T00:00:00Z")
    finally:
        baseline_store.close()

    scan_calls = 0
    orig_scan_pool = classification._scan_pool  # pyright: ignore[reportPrivateUsage]

    def counting_scan_pool(*args: Any, **kwargs: Any) -> Any:
        nonlocal scan_calls
        scan_calls += 1
        return orig_scan_pool(*args, **kwargs)

    monkeypatch.setattr(classification, "_scan_pool", counting_scan_pool)

    store = MemoryStore(tmp_path / "reused.db")
    try:
        check = check_onboard_candidates(store, repo, plan_out=plan_path)
        assert scan_calls == 1
        assert store.count_onboard_sessions() == 0
        assert plan_path.exists()
        assert check.n_new == len(baseline.sentences)
        assert check.n_candidate_pairs == len(baseline.pairs)

        res = start_onboard_session(
            store, repo, now="2026-12-01T00:00:00Z", plan_file=plan_path,
        )
        assert scan_calls == 1
        assert store.count_onboard_sessions() == 1
        assert res.sentences == baseline.sentences
        assert res.pairs == baseline.pairs
        assert res.n_already_present == baseline.n_already_present
        assert res.n_already_rejected == baseline.n_already_rejected
    finally:
        store.close()


def test_start_onboard_session_falls_back_on_stale_mismatch_or_corrupt_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    other_repo = tmp_path / "other_repo"
    _populate_repo(repo)
    _populate_repo(other_repo)
    plan_path = tmp_path / "plan.json"

    store = MemoryStore(tmp_path / "fallback.db")
    try:
        check_onboard_candidates(store, repo, plan_out=plan_path)

        scan_calls = 0
        orig_scan_pool = classification._scan_pool  # pyright: ignore[reportPrivateUsage]

        def counting_scan_pool(*args: Any, **kwargs: Any) -> Any:
            nonlocal scan_calls
            scan_calls += 1
            return orig_scan_pool(*args, **kwargs)

        monkeypatch.setattr(classification, "_scan_pool", counting_scan_pool)

        # Missing file falls back cleanly.
        start_onboard_session(store, repo, plan_file=tmp_path / "missing.json")
        assert scan_calls == 1

        # Corrupt JSON falls back cleanly.
        corrupt = tmp_path / "corrupt.json"
        corrupt.write_text("{not json", encoding="utf-8")
        start_onboard_session(store, repo, plan_file=corrupt)
        assert scan_calls == 2

        # Different repo_path falls back cleanly.
        start_onboard_session(store, other_repo, plan_file=plan_path)
        assert scan_calls == 3

        # Different force flag falls back cleanly.
        start_onboard_session(store, repo, force=True, plan_file=plan_path)
        assert scan_calls == 4

        # Store mutation (onboard rejection) invalidates fingerprint and rescans.
        store.insert_onboard_rejection("deadbeef00000000", "noisy text", "doc:README.md:p1", "2026-12-01T00:00:00Z")
        start_onboard_session(store, repo, plan_file=plan_path)
        assert scan_calls == 5
    finally:
        store.close()


def test_cli_check_plan_out_emit_plan_file_and_accept_roundtrip(
    isolated_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "repo"
    _populate_repo(repo)
    plan_path = tmp_path / "onboard_plan.json"

    scan_calls = 0
    orig_scan_pool = classification._scan_pool  # pyright: ignore[reportPrivateUsage]

    def counting_scan_pool(*args: Any, **kwargs: Any) -> Any:
        nonlocal scan_calls
        scan_calls += 1
        return orig_scan_pool(*args, **kwargs)

    monkeypatch.setattr(classification, "_scan_pool", counting_scan_pool)

    code_check, out_check = _run_cli(
        "onboard", str(repo), "--check", "--plan-out", str(plan_path),
    )
    assert code_check == 0
    assert "beliefs to label:" in out_check
    assert scan_calls == 1
    assert plan_path.exists()

    store = MemoryStore(isolated_db)
    try:
        assert store.count_onboard_sessions() == 0
    finally:
        store.close()

    code_emit, out_emit = _run_cli(
        "onboard", str(repo), "--emit-candidates", "--yes", "--plan-file", str(plan_path),
    )
    assert code_emit == 0
    assert scan_calls == 1

    emitted = json.loads(out_emit)
    payload = {
        "model": "cli-roundtrip-model",
        "classifications": [
            {"index": s["index"], "belief_type": BELIEF_FACTUAL, "persist": True}
            for s in emitted["sentences"]
        ],
        "edges": [],
    }
    code_acc, _ = _run_cli(
        "onboard",
        "--accept-classifications",
        "--session-id",
        emitted["session_id"],
        "--classifications-file",
        "-",
        stdin=json.dumps(payload),
        monkeypatch=monkeypatch,
    )
    assert code_acc == 0
