"""Tests for search-first default-ON and current-prompt dedup (#2135)."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

import aelfrice.hook as hook
import aelfrice.hook_search_tool as search_hook
from aelfrice.models import (
    BELIEF_FACTUAL,
    LOCK_NONE,
    LOCK_USER,
    ORIGIN_AGENT_INFERRED,
    ORIGIN_USER_STATED,
    Belief,
)
from aelfrice.session_ring import read_search_first_state
from aelfrice.store import MemoryStore


def _seed_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    db = tmp_path / ".git" / "aelfrice" / "memory.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AELFRICE_DB", str(db))
    st = MemoryStore(str(db))
    st.insert_belief(
        Belief(
            id="SF_CLAUDE_01",
            content="cobalt_router retries use exponential backoff with jitter.",
            content_hash="h_SF_CLAUDE_01",
            alpha=1.0,
            beta=1.0,
            type=BELIEF_FACTUAL,
            lock_level=LOCK_NONE,
            locked_at=None,
            created_at="2026-04-27T00:00:00Z",
            last_retrieved_at=None,
            origin=ORIGIN_AGENT_INFERRED,
        )
    )
    st.insert_belief(
        Belief(
            id="LOCK_2041_01",
            content="Never edit the billing ledger schema without a migration file.",
            content_hash="h_LOCK_2041_01",
            alpha=9.0,
            beta=0.5,
            type=BELIEF_FACTUAL,
            lock_level=LOCK_USER,
            locked_at="2026-04-27T00:00:00Z",
            created_at="2026-04-27T00:00:00Z",
            last_retrieved_at=None,
            origin=ORIGIN_USER_STATED,
        )
    )
    st.close()
    return db


def test_is_search_first_enabled_defaults_true_and_respects_env_and_toml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert search_hook.is_search_first_enabled(start=empty_dir, env={}) is True

    toml_dir = tmp_path / "proj"
    toml_dir.mkdir()
    (toml_dir / ".git").mkdir()
    (toml_dir / ".aelfrice.toml").write_text(
        "[search_tool_hook]\nsearch_first = false\n", encoding="utf-8",
    )
    assert search_hook.is_search_first_enabled(start=toml_dir, env={}) is False
    assert search_hook.is_search_first_enabled(
        start=toml_dir, env={"AELFRICE_SEARCH_FIRST": "1"},
    ) is True
    assert search_hook.is_search_first_enabled(
        start=empty_dir, env={"AELFRICE_SEARCH_FIRST": "0"},
    ) is False
    _ = monkeypatch


def test_claude_search_first_denies_once_then_allows_and_resets_on_new_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _seed_db(tmp_path, monkeypatch)

    def _run_ups(prompt: str) -> str:
        out = io.StringIO()
        assert hook.user_prompt_submit(
            stdin=io.StringIO(json.dumps({
                "session_id": "claude-sf-1",
                "prompt": prompt,
                "cwd": str(tmp_path),
            })),
            stdout=out,
            stderr=io.StringIO(),
        ) == 0
        return out.getvalue()

    def _run_pretool(
        tool_name: str, tool_input: dict[str, object],
    ) -> tuple[int, dict[str, object]]:
        out = io.StringIO()
        rc = search_hook.main(
            stdin=io.StringIO(json.dumps({
                "hook_event_name": "PreToolUse",
                "tool_name": tool_name,
                "tool_input": tool_input,
                "session_id": "claude-sf-1",
                "cwd": str(tmp_path),
            })),
            stdout=out,
            stderr=io.StringIO(),
        )
        raw = out.getvalue()
        return rc, (json.loads(raw) if raw.strip() else {})

    # Prompt 1 does not mention cobalt_router -> unseen by current prompt.
    _run_ups("Check general project layout")
    rc1, res1 = _run_pretool("Grep", {"pattern": "cobalt_router"})
    assert rc1 == 0
    hso1 = res1["hookSpecificOutput"]  # type: ignore[index]
    assert hso1["permissionDecision"] == "deny"
    assert "exponential backoff" in hso1["additionalContext"]

    # Retry within same prompt succeeds (no deny) because retry key is saved.
    rc2, res2 = _run_pretool("Grep", {"pattern": "cobalt_router"})
    assert rc2 == 0
    hso2 = res2["hookSpecificOutput"]  # type: ignore[index]
    assert "permissionDecision" not in hso2

    # #2041 prohibitive lock ALWAYS blocks (exit 2) ahead of search-first, every retry.
    rc_lock1, _ = _run_pretool(
        "Edit", {"file_path": "db/billing_ledger_schema.sql", "new_string": "x"},
    )
    assert rc_lock1 == 2
    rc_lock2, _ = _run_pretool(
        "Edit", {"file_path": "db/billing_ledger_schema.sql", "new_string": "x"},
    )
    assert rc_lock2 == 2

    # Next UserPromptSubmit resets retry keys, and records seen_ids when it emits.
    _run_ups("Tell me about cobalt_router retry behavior")
    assert read_search_first_state("claude-sf-1")["retry_keys"] == set()

    # Current-prompt dedup: cobalt_router was already shown in this prompt's UPS block,
    # so Grep("cobalt_router") does NOT issue a redundant search-first deny!
    rc3, res3 = _run_pretool("Grep", {"pattern": "cobalt_router"})
    assert rc3 == 0
    hso3 = res3["hookSpecificOutput"]  # type: ignore[index]
    assert "permissionDecision" not in hso3


def test_search_first_opt_out_stays_advisory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _seed_db(tmp_path, monkeypatch)
    monkeypatch.setenv("AELFRICE_SEARCH_FIRST", "0")
    out = io.StringIO()
    rc = search_hook.main(
        stdin=io.StringIO(json.dumps({
            "hook_event_name": "PreToolUse",
            "tool_name": "WebSearch",
            "tool_input": {"query": "cobalt_router"},
            "session_id": "claude-opt-out",
            "cwd": str(tmp_path),
        })),
        stdout=out,
        stderr=io.StringIO(),
    )
    assert rc == 0
    hso = json.loads(out.getvalue())["hookSpecificOutput"]
    assert "permissionDecision" not in hso
    assert "exponential backoff" in hso["additionalContext"]
