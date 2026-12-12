"""Regression tests for #1892 (noise filter in --emit-candidates and --check)
and #1883 (scan_repo llm_router skips already-stored candidates before classify).
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from aelfrice.classification import (
    HostClassification,
    accept_classifications,
    check_onboard_candidates,
    start_onboard_session,
)
from aelfrice.cli import main
from aelfrice.scanner import LLMRoute, SentenceCandidate, scan_repo
from aelfrice.store import MemoryStore


def _run_cli(
    db_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *argv: str,
) -> tuple[int, str]:
    monkeypatch.setenv("AELFRICE_DB", str(db_path))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    buf = io.StringIO()
    code = main(argv=list(argv), out=buf)
    return code, buf.getvalue()


def _seed_noisy_repo(root: Path) -> str:
    """Plant checklist, license, heading, exclude_phrases match, and valid prose."""
    valid_prose = (
        "The billing worker must retry each failed charge three times before alerting."
    )
    (root / ".aelfrice.toml").write_text(
        '[noise]\nexclude_phrases = ["quarantine phrase"]\n',
        encoding="utf-8",
    )
    (root / "README.md").write_text(
        "# Architecture Overview And Design Notes\n\n"
        "- [ ] Verify the migration script before deployment\n"
        "- [ ] Check the staging logs for errors\n\n"
        "Permission is hereby granted, free of charge, to any person obtaining a copy of this software.\n\n"
        f"{valid_prose}\n\n"
        "This internal note has a quarantine phrase and should stay out of the store.\n",
        encoding="utf-8",
    )
    return valid_prose


class _CountingRouter:
    """Fake LLMRouter counting every classify invocation and candidate list."""

    def __init__(self, *, persist: bool = True) -> None:
        self.calls: list[list[SentenceCandidate]] = []
        self._persist = persist

    def classify(self, candidates: list[SentenceCandidate]) -> list[LLMRoute]:
        self.calls.append(list(candidates))
        return [
            LLMRoute(
                belief_type="factual",
                origin="agent_inferred",
                persist=self._persist,
                alpha=1.4,
                beta=0.6,
            )
            for _ in candidates
        ]


@pytest.mark.timeout(60)
def test_emit_candidates_and_check_filter_noise_and_match_scan_repo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#1892: --check and --emit-candidates apply is_noise with NoiseConfig.discover
    and yield the same stored belief set as scan_repo.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    valid_prose = _seed_noisy_repo(repo)

    emit_db = tmp_path / "emit.db"
    MemoryStore(str(emit_db)).close()

    # 1. `aelf onboard <repo> --check` counts only non-noise candidates.
    rc_check, out_check = _run_cli(emit_db, monkeypatch, "onboard", str(repo), "--check")
    assert rc_check == 0
    assert "new since last onboard: 1 candidates" in out_check
    assert "beliefs to label: 1" in out_check

    # 2. `aelf onboard <repo> --emit-candidates` (preview) reports 1 candidate.
    rc_preview, out_preview = _run_cli(
        emit_db, monkeypatch, "onboard", str(repo), "--emit-candidates",
    )
    assert rc_preview == 0
    assert "beliefs to label: 1" in out_preview
    assert '"sentences"' not in out_preview

    # 3. `aelf onboard <repo> --emit-candidates --yes` emits only valid_prose.
    rc_emit, out_emit = _run_cli(
        emit_db, monkeypatch, "onboard", str(repo), "--emit-candidates", "--yes",
    )
    assert rc_emit == 0
    payload = json.loads(out_emit)
    sentences = payload["sentences"]
    assert [s["text"] for s in sentences] == [valid_prose]
    assert payload["estimate"]["beliefs"] == 1

    # 4. Accept all emitted candidates with persist=True.
    cls_file = tmp_path / "cls.json"
    cls_file.write_text(
        json.dumps([
            {"index": s["index"], "belief_type": "factual", "persist": True}
            for s in sentences
        ]),
        encoding="utf-8",
    )
    rc_accept, out_accept = _run_cli(
        emit_db,
        monkeypatch,
        "onboard",
        "--accept-classifications",
        "--session-id",
        str(payload["session_id"]),
        "--classifications-file",
        str(cls_file),
    )
    assert rc_accept == 0
    accept_summary = json.loads(out_accept)
    assert accept_summary["inserted"] == 1

    # 5. Parity check: scan_repo on a fresh store stores the exact same belief set.
    scan_store = MemoryStore(str(tmp_path / "scan.db"))
    emit_store = MemoryStore(str(emit_db))
    try:
        scan_result = scan_repo(scan_store, repo)
        assert scan_result.inserted == 1
        assert scan_result.skipped_noise == 4

        emit_contents = {
            b.content
            for bid in emit_store.list_belief_ids()
            if (b := emit_store.get_belief(bid)) is not None
        }
        scan_contents = {
            b.content
            for bid in scan_store.list_belief_ids()
            if (b := scan_store.get_belief(bid)) is not None
        }
        assert emit_contents == {valid_prose}
        assert emit_contents == scan_contents
    finally:
        emit_store.close()
        scan_store.close()


@pytest.mark.timeout(60)
def test_check_plan_reuse_preserves_noise_filter(tmp_path: Path) -> None:
    """#1892: --check --plan-out + --emit-candidates --plan-file excludes noise."""
    repo = tmp_path / "repo"
    repo.mkdir()
    valid_prose = _seed_noisy_repo(repo)
    plan_file = tmp_path / "plan.json"

    store = MemoryStore(str(tmp_path / "plan.db"))
    try:
        check = check_onboard_candidates(store, repo, plan_out=plan_file)
        assert check.n_new == 1
        assert check.n_already_present == 0

        started = start_onboard_session(store, repo, plan_file=plan_file)
        assert [s.text for s in started.sentences] == [valid_prose]

        accepted = accept_classifications(
            store,
            started.session_id,
            [HostClassification(index=0, belief_type="factual", persist=True)],
        )
        assert accepted.inserted == 1
    finally:
        store.close()


@pytest.mark.timeout(60)
def test_scan_repo_llm_router_skips_already_stored_on_rerun(tmp_path: Path) -> None:
    """#1883: scan_repo with llm_router sends 0 classify calls for already-stored beliefs."""
    repo = tmp_path / "repo"
    repo.mkdir()
    s1 = "The configuration file lives at /etc/aelfrice/conf."
    s2 = "The default port is 8080 for the dashboard."
    s3 = "Aelfrice stores beliefs in a SQLite database."
    (repo / "README.md").write_text(f"{s1}\n\n{s2}\n\n{s3}\n", encoding="utf-8")

    store = MemoryStore(str(tmp_path / "rerun.db"))
    try:
        router = _CountingRouter()
        first = scan_repo(store, repo, llm_router=router)
        assert first.inserted == 3
        assert len(router.calls) == 1
        assert [c.text for c in router.calls[0]] == [s1, s2, s3]

        second = scan_repo(store, repo, llm_router=router)
        assert second.inserted == 0
        assert second.skipped_existing == 3
        assert len(router.calls) == 1
    finally:
        store.close()


@pytest.mark.timeout(60)
def test_scan_repo_llm_router_filters_by_content_hash_and_retired_before_classify(
    tmp_path: Path,
) -> None:
    """#1883: scan_repo skips candidates already stored at another source or retired."""
    repo = tmp_path / "repo"
    repo.mkdir()
    s1 = "The configuration file lives at /etc/aelfrice/conf."
    s2 = "The retired legacy queue is no longer used anywhere."
    s3 = "The billing worker retries failed charges three times."
    (repo / "README.md").write_text(f"{s1}\n\n{s2}\n", encoding="utf-8")

    store = MemoryStore(str(tmp_path / "partial.db"))
    try:
        router = _CountingRouter()
        first = scan_repo(store, repo, llm_router=router)
        assert first.inserted == 2
        assert len(router.calls) == 1

        for bid in store.list_belief_ids():
            b = store.get_belief(bid)
            if b is not None and b.content == s2:
                store.retire_belief_with_feedback(bid, "test")

        # Duplicate s1 at a second path and add brand-new s3.
        (repo / "OTHER.md").write_text(f"{s1}\n\n{s3}\n", encoding="utf-8")
        second = scan_repo(store, repo, llm_router=router)
        assert second.inserted == 1
        assert second.skipped_existing == 3
        assert len(router.calls) == 2
        assert [c.text for c in router.calls[1]] == [s3]
    finally:
        store.close()
