"""Doc-parity checks for #1968 and #1919 against docs/user/CONFIG.md.

Pins that:
- Every AELFRICE_* / AELF_* environment variable read in src/aelfrice/ appears
  in docs/user/CONFIG.md (#1919).
- Hook token budget (1500), block ceiling (6000), expansion gate, BFS edge
  weights, and previously undocumented TOML tables/keys (#1968, #1919) are
  documented and match the live code defaults.
- Even at shipped bm25_k3=0.0, conversation_aware_prompt_weight affects the
  L2.5 entity-extraction lane on the hook retrieval path (#1968 correction).
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from aelfrice.bfs_multihop import BFS_EDGE_WEIGHTS
from aelfrice.bm25 import DEFAULT_K3, BM25Index
from aelfrice.cadence import load_cadence_config
from aelfrice.dedup import load_dedup_config
from aelfrice.entity_extractor import extract_entities
from aelfrice.expansion_gate import BROAD_PROMPT_TOKEN_THRESHOLD, should_run_expansion
from aelfrice.hook import (
    DEFAULT_HOOK_TOKEN_BUDGET,
    HOOK_BLOCK_TOKEN_CEILING,
    _build_conversation_aware_query,  # pyright: ignore[reportPrivateUsage]
)
from aelfrice.hook_audit import load_hook_audit_config, load_user_prompt_submit_config
from aelfrice.models import BELIEF_FACTUAL, LOCK_NONE, Belief
from aelfrice.rebuild_log import RecentTurn, load_rebuilder_config
from aelfrice.retrieval import (
    DEFAULT_QUERY_ENTITY_CAP,
    DEFAULT_TEMPORAL_HALF_LIFE_SECONDS,
    resolve_bm25_k3,
    resolve_temporal_half_life,
    retrieve,
)
from aelfrice.store import MemoryStore

_REPO = Path(__file__).resolve().parents[1]
_SRC_PKG = _REPO / "src" / "aelfrice"
_CONFIG_MD = _REPO / "docs" / "user" / "CONFIG.md"

# AST constants matching (AELFRICE|AELF)_* that are NOT environment variables.
_NON_ENV_CONSTANTS = frozenset({
    "AELFRICE_DOTDIR",  # module attribute override in auto_install.py
})


@pytest.mark.source_scan
@pytest.mark.timeout(30)
def test_every_env_var_in_src_is_documented_in_config_md() -> None:
    config_text = _CONFIG_MD.read_text(encoding="utf-8")
    discovered: set[str] = set()
    for py_path in sorted(_SRC_PKG.rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and re.fullmatch(r"(?:AELFRICE|AELF)_[A-Z0-9_]+", node.value)
            ):
                discovered.add(node.value)
    assert len(discovered) >= 90
    missing = sorted(
        name for name in discovered - _NON_ENV_CONSTANTS if name not in config_text
    )
    assert missing == [], f"Environment variable(s) missing from CONFIG.md: {missing}"


@pytest.mark.timeout(30)
def test_hook_budget_ceiling_and_bfs_weights_match_config_md() -> None:
    config_text = _CONFIG_MD.read_text(encoding="utf-8")
    assert DEFAULT_HOOK_TOKEN_BUDGET == 1500
    assert HOOK_BLOCK_TOKEN_CEILING == 6000
    assert "DEFAULT_HOOK_TOKEN_BUDGET" in config_text
    assert "HOOK_BLOCK_TOKEN_CEILING" in config_text
    assert "AELFRICE_HOOK_BLOCK_CEILING" in config_text
    assert str(BROAD_PROMPT_TOKEN_THRESHOLD) in config_text
    for edge_type, weight in BFS_EDGE_WEIGHTS.items():
        assert edge_type in config_text, f"missing BFS edge type {edge_type}"
        assert f"{weight:.2f}" in config_text or f"{weight:.1f}" in config_text


@pytest.mark.timeout(30)
def test_undocumented_toml_keys_and_defaults_match_config_md(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    for var in (
        "AELFRICE_BM25_K3",
        "AELFRICE_TEMPORAL_HALF_LIFE_SECONDS",
        "AELFRICE_HOOK_AUDIT",
        "AELFRICE_FORCE_EXPANSION",
        "AELFRICE_NO_EXPANSION_GATE",
        "AELFRICE_CADENCE_ENABLED",
        "AELFRICE_CADENCE_POLICY",
        "AELFRICE_CADENCE_K",
    ):
        monkeypatch.delenv(var, raising=False)

    config_text = _CONFIG_MD.read_text(encoding="utf-8")
    expected_tokens = (
        "bm25_k3",
        "use_max_coverage_pack",
        "use_hrr_expand",
        "temporal_half_life_seconds",
        "expansion_gate_enabled",
        "collapse_duplicate_hashes",
        "[rebuild_log]",
        "[dedup]",
        "levenshtein_min",
        "[hook_audit]",
        "max_bytes",
        "[cadence]",
        "p3_velocity_threshold",
        "CORROBORATION_MIN_EPISODES",
    )
    for token in expected_tokens:
        assert token in config_text, f"{token!r} missing from CONFIG.md"

    assert resolve_bm25_k3(start=tmp_path) == DEFAULT_K3 == 0.0
    assert resolve_temporal_half_life(start=tmp_path) == DEFAULT_TEMPORAL_HALF_LIFE_SECONDS == 604800.0
    dedup = load_dedup_config(start=tmp_path)
    assert (dedup.jaccard_min, dedup.levenshtein_min, dedup.max_candidate_pairs) == (0.8, 0.85, 5000)
    ha = load_hook_audit_config(start=tmp_path, env={})
    assert (ha.enabled, ha.max_bytes) == (True, 10485760)
    ups = load_user_prompt_submit_config(start=tmp_path)
    assert ups.collapse_duplicate_hashes is False
    assert (ups.conversation_aware_turn_window, ups.conversation_aware_prompt_weight) == (4, 3)
    reb = load_rebuilder_config(start=tmp_path)
    assert (reb.turn_window_n, reb.token_budget, reb.rebuild_log_enabled) == (50, 4000, True)
    cad = load_cadence_config(start=tmp_path)
    assert (cad.enabled, cad.policy, cad.k) == (False, "off", 15)
    assert should_run_expansion("what is the deploy target", start=tmp_path).run_bfs is False


@pytest.mark.timeout(30)
def test_prompt_weight_changes_l25_entity_set_at_bm25_k3_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirm the #1968 comment correction: BM25F ignores repetition at k3=0,
    while L2.5 entity extraction (cap 16 without dedup) changes the hits."""
    monkeypatch.delenv("AELFRICE_BM25_K3", raising=False)
    monkeypatch.delenv("AELFRICE_ENTITY_INDEX", raising=False)

    prompt = "check src/a1.py src/a2.py src/a3.py src/a4.py"
    turns = [
        RecentTurn(role="user", text="fix src/turn_target.py cache rebuild"),
    ]
    q_w1 = _build_conversation_aware_query(prompt, turns, turn_window=4, prompt_weight=1)
    q_w8 = _build_conversation_aware_query(prompt, turns, turn_window=4, prompt_weight=8)

    ents_w1 = {e.lower for e in extract_entities(q_w1, max_entities=DEFAULT_QUERY_ENTITY_CAP)}
    ents_w8 = {e.lower for e in extract_entities(q_w8, max_entities=DEFAULT_QUERY_ENTITY_CAP)}
    assert "src/turn_target.py" in ents_w1
    assert "src/turn_target.py" not in ents_w8

    store = MemoryStore(":memory:")
    try:
        store.insert_belief(
            Belief(
                id="b_turn",
                content="src/turn_target.py holds the nightly rebuild lock",
                content_hash="h_turn",
                alpha=1.0,
                beta=1.0,
                type=BELIEF_FACTUAL,
                lock_level=LOCK_NONE,
                locked_at=None,
                created_at="2026-07-21T00:00:00Z",
                last_retrieved_at=None,
            )
        )
        idx = BM25Index.build(store, k3=0.0)
        assert idx.score(q_w1) == idx.score(q_w8)

        hits_w1 = [b.id for b in retrieve(store, q_w1, token_budget=1500, l1_limit=0)]
        hits_w8 = [b.id for b in retrieve(store, q_w8, token_budget=1500, l1_limit=0)]
        assert hits_w1 == ["b_turn"]
        assert hits_w8 == []
    finally:
        store.close()
