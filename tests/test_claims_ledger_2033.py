"""Tests for the public claims ledger and mutant checker (#2033)."""

from __future__ import annotations

import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from aelfrice.hook import user_prompt_submit
from aelfrice.models import (
    BELIEF_FACTUAL,
    LOCK_NONE,
    LOCK_USER,
    ORIGIN_USER_STATED,
    ORIGIN_USER_TRANSCRIPT,
    Belief,
)
from aelfrice.store import MemoryStore

pytestmark = pytest.mark.timeout(60)

_REPO = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO / "scripts" / "check_claims_ledger.py"


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(_SCRIPT), *args],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def _write_mini_repo(root: Path, *, mutant_override: dict[str, str] | None = None) -> None:
    (root / "src").mkdir(parents=True)
    (root / "tests").mkdir(parents=True)
    (root / "docs" / "design").mkdir(parents=True)

    (root / "src" / "feature.py").write_text(
        "def doubled(n: int) -> int:\n    return n * 2\n",
        encoding="utf-8",
    )
    (root / "tests" / "test_feature.py").write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))\n"
        "from feature import doubled\n\n"
        "def test_doubled() -> None:\n"
        "    assert doubled(3) == 6\n",
        encoding="utf-8",
    )
    (root / "README.md").write_text(
        "aelfrice stores sentences cleanly in SQLite.\n",
        encoding="utf-8",
    )
    mutant = mutant_override or {
        "file": "src/feature.py",
        "old": "return n * 2",
        "new": "return 0",
    }
    ledger = {
        "version": 1,
        "sources": ["README.md"],
        "claims": [
            {
                "id": "mini-1",
                "source": "README.md",
                "claim": "aelfrice stores sentences cleanly in SQLite.",
                "test": "tests/test_feature.py::test_doubled",
                "mutant": mutant,
            }
        ],
        "non_claims": [],
    }
    (root / "docs" / "design" / "claims_ledger.json").write_text(
        json.dumps(ledger, indent=2),
        encoding="utf-8",
    )


def test_user_prompt_submit_injects_locks_and_ranked_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end backing test for C01: prompt hook injects locked + ranked matches."""
    db = tmp_path / "memory.db"
    store = MemoryStore(str(db))
    try:
        store.insert_belief(
            Belief(
                id="lock-01",
                content="Always verify database migrations cleanly before deploying.",
                content_hash="h-lock-01",
                alpha=9.0,
                beta=0.5,
                type=BELIEF_FACTUAL,
                lock_level=LOCK_USER,
                locked_at="2026-04-26T01:00:00Z",
                created_at="2026-04-26T01:00:00Z",
                last_retrieved_at=None,
                origin=ORIGIN_USER_STATED,
            )
        )
        store.insert_belief(
            Belief(
                id="fact-01",
                content="The widget cache key uses SHA256 prefixes for lookups.",
                content_hash="h-fact-01",
                alpha=3.0,
                beta=0.5,
                type=BELIEF_FACTUAL,
                lock_level=LOCK_NONE,
                locked_at=None,
                created_at="2026-04-26T01:01:00Z",
                last_retrieved_at=None,
                origin=ORIGIN_USER_TRANSCRIPT,
            )
        )
    finally:
        store.close()

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("AELFRICE_DB", str(db))
    monkeypatch.setenv("AELFRICE_USER_DB", str(tmp_path / "user.db"))
    monkeypatch.setenv("AELFRICE_TRANSCRIPTS_DIR", str(tmp_path / "transcripts"))
    monkeypatch.setenv("AELFRICE_HOOK_AUDIT", "0")
    payload = json.dumps({
        "hook_event_name": "UserPromptSubmit",
        "session_id": "ledger-c01",
        "prompt": "Check the widget cache key before touching lookups.",
        "cwd": str(tmp_path),
    })
    sout = io.StringIO()
    rc = user_prompt_submit(stdin=io.StringIO(payload), stdout=sout)
    out = sout.getvalue()
    assert rc == 0
    assert "<aelfrice-memory>" in out
    assert "verify database migrations cleanly" in out
    assert "widget cache key" in out
    assert out.index("verify database migrations cleanly") < out.index("widget cache key")


def test_checker_passes_on_repo() -> None:
    proc = _run("--root", str(_REPO))
    assert proc.returncode == 0, proc.stderr


def test_checker_fails_on_uncovered_claim(tmp_path: Path) -> None:
    repo = tmp_path / "uncovered"
    _write_mini_repo(repo)
    (repo / "README.md").write_text(
        "aelfrice stores sentences cleanly in SQLite.\n\n"
        "aelfrice ranks every belief by the phase of the moon.\n",
        encoding="utf-8",
    )
    proc = _run("--root", str(repo))
    assert proc.returncode == 1
    assert "uncovered claim" in proc.stderr


def test_checker_fails_on_nonexistent_test_id(tmp_path: Path) -> None:
    repo = tmp_path / "bad_test"
    _write_mini_repo(repo)
    ledger_path = repo / "docs" / "design" / "claims_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    ledger["claims"][0]["test"] = "tests/test_feature.py::test_does_not_exist"
    ledger_path.write_text(json.dumps(ledger), encoding="utf-8")

    proc = _run("--root", str(repo))
    assert proc.returncode == 1
    assert "test nodeid not found" in proc.stderr


def test_checker_fails_on_missing_mutant_snippet(tmp_path: Path) -> None:
    repo = tmp_path / "bad_mutant"
    _write_mini_repo(repo)
    ledger_path = repo / "docs" / "design" / "claims_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    ledger["claims"][0]["mutant"]["old"] = "not present in file"
    ledger_path.write_text(json.dumps(ledger), encoding="utf-8")

    proc = _run("--root", str(repo))
    assert proc.returncode == 1
    assert "matched 0 times" in proc.stderr


def test_checker_rejects_absolute_mutant_path(tmp_path: Path) -> None:
    repo = tmp_path / "abs_path"
    abs_target = str((repo / "src" / "feature.py").resolve())
    _write_mini_repo(
        repo,
        mutant_override={"file": abs_target, "old": "return n * 2", "new": "return 0"},
    )
    proc = _run("--root", str(repo))
    assert proc.returncode == 1
    assert "must be relative inside root" in proc.stderr


def test_checker_rejects_syntax_error_mutant(tmp_path: Path) -> None:
    repo = tmp_path / "syntax_err"
    _write_mini_repo(
        repo,
        mutant_override={"file": "src/feature.py", "old": "return n * 2", "new": "def (((broken"},
    )
    proc = _run("--root", str(repo), "--verify-mutants")
    assert proc.returncode == 1
    assert "INVALID mutant" in proc.stderr


def test_checker_verify_mutants_kills_and_catches_survivor(tmp_path: Path) -> None:
    killed_repo = tmp_path / "killed"
    _write_mini_repo(killed_repo)
    proc_killed = _run("--root", str(killed_repo), "--verify-mutants")
    assert proc_killed.returncode == 0, proc_killed.stderr

    survived_repo = tmp_path / "survived"
    _write_mini_repo(
        survived_repo,
        mutant_override={"file": "src/feature.py", "old": "return n * 2", "new": "return n + n"},
    )
    proc_survived = _run("--root", str(survived_repo), "--verify-mutants")
    assert proc_survived.returncode == 1
    assert "SURVIVED mutant" in proc_survived.stderr


def test_checker_rejects_appended_clause_under_exact_match(tmp_path: Path) -> None:
    repo = tmp_path / "exact_match"
    _write_mini_repo(repo)
    (repo / "README.md").write_text(
        "aelfrice stores sentences cleanly in SQLite and leaks them everywhere.\n",
        encoding="utf-8",
    )
    proc = _run("--root", str(repo))
    assert proc.returncode == 1
    assert "uncovered claim" in proc.stderr


def test_checker_auto_discovers_new_docs_and_unreleased_fragments(tmp_path: Path) -> None:
    repo_user = tmp_path / "autodiscover_user"
    _write_mini_repo(repo_user)
    (repo_user / "docs" / "user").mkdir(parents=True)
    (repo_user / "docs" / "user" / "NEW_FEATURE.md").write_text(
        "aelfrice stores magical ponies in SQLite.\n",
        encoding="utf-8",
    )
    proc_user = _run("--root", str(repo_user))
    assert proc_user.returncode == 1
    assert "docs/user/NEW_FEATURE.md" in proc_user.stderr

    repo_cl = tmp_path / "autodiscover_changelog"
    _write_mini_repo(repo_cl)
    (repo_cl / "CHANGELOG" / "unreleased").mkdir(parents=True)
    (repo_cl / "CHANGELOG" / "unreleased" / "9999-new.md").write_text(
        "aelfrice injects crystal ball predictions on every prompt.\n",
        encoding="utf-8",
    )
    proc_cl = _run("--root", str(repo_cl))
    assert proc_cl.returncode == 1
    assert "CHANGELOG/unreleased/9999-new.md" in proc_cl.stderr


def test_checker_tolerates_released_unreleased_fragments(tmp_path: Path) -> None:
    repo = tmp_path / "collated"
    _write_mini_repo(repo)
    ledger_path = repo / "docs" / "design" / "claims_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    ledger["claims"].append({
        "id": "mini-unreleased",
        "source": "CHANGELOG/unreleased/9001-released.md",
        "claim": "aelfrice keeps released changelog entries retired cleanly.",
        "test": "tests/test_feature.py::test_doubled",
        "mutant": {
            "file": "src/feature.py",
            "old": "return n * 2",
            "new": "return 0",
        },
    })
    ledger["pre_ledger_sources"] = [
        {
            "source": "CHANGELOG/unreleased/1000-old.md",
            "reason": "Pre-ledger unreleased fragment already collated.",
        }
    ]
    ledger_path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")

    proc = _run("--root", str(repo), "--verify-mutants")
    assert proc.returncode == 0, proc.stderr


def test_ci_workflow_runs_claims_ledger_with_verify_mutants() -> None:
    ci_yml = (_REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "claims-ledger:" in ci_yml
    assert "scripts/check_claims_ledger.py --root . --verify-mutants" in ci_yml


def test_feature_status_header_and_all_stores_render(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aelfrice import feature_status

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    store_dir = tmp_path / "repo" / ".aelfrice"
    store_dir.mkdir(parents=True)
    db = store_dir / "memory.db"
    MemoryStore(str(db)).close()
    aelf_dir = home / ".aelfrice"
    aelf_dir.mkdir()
    (aelf_dir / "stores.jsonl").write_text(
        json.dumps({"path": str(db), "ts": "2026-12-07T00:00:00Z"}) + "\n",
        encoding="utf-8",
    )
    out = feature_status.render_features(db, all_stores=True, start=tmp_path / "repo")
    assert "features: last 7 days to " in out
    assert f"== {db} ==" in out
    assert "user store:" in out


def _load_checker() -> Any:
    spec = importlib.util.spec_from_file_location("_check_claims_ledger", _SCRIPT)
    assert spec is not None and spec.loader is not None
    mod: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_checker_verify_mutants_executes_deleted_unreleased_fragment_claims(tmp_path: Path) -> None:
    repo = tmp_path / "deleted_unreleased_mutant"
    _write_mini_repo(repo)
    ledger_path = repo / "docs" / "design" / "claims_ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    ledger["claims"].append({
        "id": "mini-deleted-unreleased",
        "source": "CHANGELOG/unreleased/9002-deleted.md",
        "claim": "aelfrice guarantees deleted unreleased claims stay mutant verified.",
        "test": "tests/test_feature.py::test_doubled",
        "mutant": {
            "file": "src/feature.py",
            "old": "return n * 2",
            "new": "return n + n",
        },
    })
    ledger_path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")

    proc = _run("--root", str(repo), "--verify-mutants")
    assert proc.returncode == 1
    assert "mini-deleted-unreleased: SURVIVED mutant" in proc.stderr


def test_checker_extracts_promise_verbs_and_rejects_uncovered_sentence(tmp_path: Path) -> None:
    checker = _load_checker()
    sentence = "aelfrice guarantees instant recovery from a corrupted store."
    assert checker.extract_public_claims(sentence) == [sentence]

    repo = tmp_path / "uncovered_promise_verb"
    _write_mini_repo(repo)
    (repo / "README.md").write_text(
        "aelfrice stores sentences cleanly in SQLite.\n\n" + sentence + "\n",
        encoding="utf-8",
    )
    proc = _run("--root", str(repo))
    assert proc.returncode == 1
    assert "uncovered claim" in proc.stderr
    assert sentence in proc.stderr
