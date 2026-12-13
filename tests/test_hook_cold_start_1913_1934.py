"""Regression tests for #1913 and #1934: hook import closure, core SQL scan, cold-start bench."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from aelfrice.hook import _build_session_start_subblock, _select_core_candidates
from aelfrice.models import (
    BELIEF_FACTUAL,
    CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
    LOCK_NONE,
    LOCK_USER,
    Belief,
)
from aelfrice.store import MemoryStore
from tests.core_evidence import record_core_evidence

pytestmark = pytest.mark.timeout(90)


def _run_clean_python(code: str) -> str:
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


def _belief(
    bid: str,
    content: str,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
    locked: bool = False,
    valid_to: str | None = None,
) -> Belief:
    return Belief(
        id=bid,
        content=content,
        content_hash=f"h_{bid}",
        alpha=alpha,
        beta=beta,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_USER if locked else LOCK_NONE,
        locked_at="2026-08-01T00:00:00Z" if locked else None,
        created_at="2026-08-01T00:00:00Z",
        last_retrieved_at=None,
        valid_to=valid_to,
    )


def test_bm25f_off_ups_fire_imports_no_numpy_scipy_or_bm25(tmp_path: Path) -> None:
    """#1913: retrieving UserPromptSubmit with AELFRICE_BM25F=0 skips numpy/scipy/bm25."""
    db = tmp_path / "memory.db"
    store = MemoryStore(str(db))
    try:
        for i in range(5):
            store.insert_belief(
                _belief(
                    f"B_{i}",
                    f"quokka telemetry pipeline partition {i} shard record",
                )
            )
    finally:
        store.close()

    code = f"""
import io, json, os, sys
for k in [k for k in os.environ if k.startswith(("AELFRICE_", "AELF_"))]:
    del os.environ[k]
tmp = {str(tmp_path)!r}
os.environ["HOME"] = tmp
os.environ["AELFRICE_DOTDIR"] = os.path.join(tmp, ".aelfrice")
os.environ["AELFRICE_DB"] = {str(db)!r}
os.environ["AELF_NO_UPDATE_CHECK"] = "1"
os.environ["AELF_NO_SIDECAR_WARM"] = "1"
os.environ["AELFRICE_BM25F"] = "0"
os.chdir(tmp)

import aelfrice.hook as hook
out = io.StringIO()
rc = hook.user_prompt_submit(
    stdin=io.StringIO(json.dumps({{
        "hook_event_name": "UserPromptSubmit",
        "session_id": "s-1913-off",
        "cwd": tmp,
        "prompt": "how does the quokka telemetry pipeline shard its tenant records",
    }})),
    stdout=out,
    stderr=io.StringIO(),
)
assert rc == 0
assert "quokka telemetry pipeline" in out.getvalue(), out.getvalue()
banned = {{
    "numpy", "scipy", "snowballstemmer",
    "aelfrice.bm25", "aelfrice.utterance_prior",
    "aelfrice.hrr_index", "aelfrice.graph_spectral",
    "urllib.request", "http.client",
}}
loaded = sorted(
    m for m in sys.modules
    if m in banned or any(m.startswith(b + ".") for b in banned)
)
print("loaded:" + ",".join(loaded))
"""
    assert _run_clean_python(code) == "loaded:"


def test_bm25f_on_ups_fire_skips_scipy_linalg_and_unused_lanes(tmp_path: Path) -> None:
    """#1934: default BM25F=1 fire avoids graph_spectral/scipy.linalg/utterance_prior/hrr_index."""
    db = tmp_path / "memory.db"
    store = MemoryStore(str(db))
    try:
        for i in range(5):
            store.insert_belief(
                _belief(
                    f"B_{i}",
                    f"quokka telemetry pipeline partition {i} shard record",
                )
            )
    finally:
        store.close()

    code = f"""
import io, json, os, sys
for k in [k for k in os.environ if k.startswith(("AELFRICE_", "AELF_"))]:
    del os.environ[k]
tmp = {str(tmp_path)!r}
os.environ["HOME"] = tmp
os.environ["AELFRICE_DOTDIR"] = os.path.join(tmp, ".aelfrice")
os.environ["AELFRICE_DB"] = {str(db)!r}
os.environ["AELF_NO_UPDATE_CHECK"] = "1"
os.environ["AELF_NO_SIDECAR_WARM"] = "1"
os.chdir(tmp)

import aelfrice.hook as hook
out = io.StringIO()
rc = hook.user_prompt_submit(
    stdin=io.StringIO(json.dumps({{
        "hook_event_name": "UserPromptSubmit",
        "session_id": "s-1934-on",
        "cwd": tmp,
        "prompt": "how does the quokka telemetry pipeline shard its tenant records",
    }})),
    stdout=out,
    stderr=io.StringIO(),
)
assert rc == 0
assert "quokka telemetry pipeline" in out.getvalue(), out.getvalue()
banned = {{
    "scipy.sparse.linalg", "scipy.linalg",
    "aelfrice.graph_spectral", "aelfrice.utterance_prior",
    "aelfrice.hrr_index", "urllib.request", "http.client",
}}
loaded = sorted(
    m for m in sys.modules
    if m in banned or any(m.startswith(b + ".") for b in banned)
)
print("loaded:" + ",".join(loaded))
"""
    assert _run_clean_python(code) == "loaded:"


def test_bm25_lightweight_tokenization_decoupled_from_numpy_scipy() -> None:
    """#1913: tokenize/tokenize_stemmed/sidecar_anchor_weight never import numpy or scipy."""
    code = """
import sys
from aelfrice.bm25 import tokenize, tokenize_stemmed, sidecar_anchor_weight
assert tokenize("Hello_World") == ["hello_world"]
assert tokenize_stemmed("running tests") == ["run", "test"]
roots = {m.split(".")[0] for m in sys.modules}
print(",".join(sorted(roots & {"numpy", "scipy"})))
"""
    assert _run_clean_python(code) == ""


def test_utterance_prior_with_bm25f_off_imports_no_numpy_or_scipy(tmp_path: Path) -> None:
    """#1913: even with utterance_prior_weight > 0, BM25F=0 never imports numpy/scipy."""
    db = tmp_path / "memory.db"
    store = MemoryStore(str(db))
    try:
        store.insert_belief(_belief("B_1", "quokka telemetry shard record"))
    finally:
        store.close()

    code = f"""
import os, sys
for k in [k for k in os.environ if k.startswith(("AELFRICE_", "AELF_"))]:
    del os.environ[k]
tmp = {str(tmp_path)!r}
os.environ["HOME"] = tmp
os.environ["AELFRICE_DOTDIR"] = os.path.join(tmp, ".aelfrice")
os.environ["AELFRICE_DB"] = {str(db)!r}
os.environ["AELFRICE_BM25F"] = "0"
os.environ["AELFRICE_UTTERANCE_PRIOR_WEIGHT"] = "0.5"
from aelfrice.retrieval import retrieve
from aelfrice.store import MemoryStore
s = MemoryStore({str(db)!r})
hits = retrieve(s, "quokka telemetry shard", token_budget=2000)
s.close()
assert len(hits) == 1
roots = {{m.split(".")[0] for m in sys.modules}}
print(",".join(sorted(roots & {{"numpy", "scipy"}})))
"""
    assert _run_clean_python(code) == ""


def test_hrr_parser_and_triple_extractor_defer_heavy_init() -> None:
    """#1934: hrr_index parser avoids numpy; triple_extractor avoids compiling all 25 regexes."""
    code = """
import sys
from aelfrice.hrr_index import parse_structural_marker
import aelfrice.triple_extractor as te
assert parse_structural_marker("plain text query") is None
assert parse_structural_marker("SUPPORTS:b1") == ("SUPPORTS", "b1")
assert te.extract_triples("how does the quokka telemetry pipeline shard") == []
assert te._patterns_all is None
assert all(p is None for p in te._PATTERN_CACHE)
triples = te.extract_triples("Module Alpha supports Module Beta in production.")
assert len(triples) == 1
assert te._patterns_all is None
assert sum(1 for p in te._PATTERN_CACHE if p is not None) == 1
roots = {m.split(".")[0] for m in sys.modules}
print(",".join(sorted(roots & {"numpy", "scipy"})))
"""
    assert _run_clean_python(code) == ""


def test_first_prompt_core_scan_uses_single_sql_query_and_excludes_retired(
    tmp_path: Path,
) -> None:
    """#1913: core candidate selection runs one joined SQL query and drops retired rows."""
    db = tmp_path / "memory.db"
    store = MemoryStore(str(db))
    try:
        store.insert_belief(_belief("LOCKED", "user locked rule", locked=True))
        store.insert_belief(
            _belief("ACTIVE_HIGH", "active high posterior belief", alpha=6.0, beta=1.0)
        )
        record_core_evidence(store, "ACTIVE_HIGH")
        store.insert_belief(
            _belief("ACTIVE_CORR", "active corroborated belief", alpha=1.0, beta=1.0)
        )
        store.record_corroboration(
            "ACTIVE_CORR",
            source_type=CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
            session_id="s-a",
            ts="2026-08-01T00:00:00+00:00",
        )
        store.record_corroboration(
            "ACTIVE_CORR",
            source_type=CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
            session_id="s-b",
            ts="2026-08-01T02:00:00+00:00",
        )
        store.insert_belief(
            _belief(
                "RETIRED_HIGH",
                "retired high posterior belief",
                alpha=9.0,
                beta=1.0,
                valid_to="2026-08-02T00:00:00Z",
            )
        )
        record_core_evidence(store, "RETIRED_HIGH")
        for i in range(25):
            store.insert_belief(_belief(f"NOISE_{i}", f"low prior noise belief {i}"))

        statements: list[str] = []
        store._conn.set_trace_callback(statements.append)
        try:
            direct = store.list_unlocked_core_candidates()
            selected = _select_core_candidates(store, {"LOCKED"})
            subblock = _build_session_start_subblock(store, cwd=tmp_path)
        finally:
            store._conn.set_trace_callback(None)

        assert {b.id for b in direct} == {"ACTIVE_HIGH", "ACTIVE_CORR"}
        corr_by_id = {b.id: b.corroboration_count for b in direct}
        assert corr_by_id == {"ACTIVE_HIGH": 0, "ACTIVE_CORR": 2}
        assert {b.id for b in selected} == {"ACTIVE_HIGH", "ACTIVE_CORR"}
        assert "RETIRED_HIGH" not in subblock
        assert "ACTIVE_HIGH" in subblock
        assert "ACTIVE_CORR" in subblock

        # Must never fall back to SELECT id FROM beliefs / per-id get_belief().
        assert not any("SELECT id FROM beliefs" in s for s in statements)
        assert not any("WHERE b.id = ?" in s for s in statements)
        joined_queries = [
            s for s in statements if "LEFT JOIN" in s and "belief_corroborations" in s
        ]
        assert len(joined_queries) == 3  # direct + _select_core_candidates + subblock
    finally:
        store.close()


def test_cold_start_benchmark_script_smoke(tmp_path: Path) -> None:
    """#1934: reproducible cold-start latency benchmark emits telemetry and meets CI bars."""
    out_json = tmp_path / "bench.json"
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "benchmarks" / "hook_cold_start_latency.py"),
            "--beliefs",
            "250",
            "--fires",
            "2",
            "--first-prompt-fires",
            "1",
            "--output",
            str(out_json),
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(out_json.read_text(encoding="utf-8"))
    arms = {a["arm"]: a for a in data["arms"]}
    assert {"bare_python", "bm25f_on_steady", "bm25f_off_steady", "first_prompt"} <= set(arms)
    for name in ("bm25f_on_steady", "bm25f_off_steady", "first_prompt"):
        assert arms[name]["p50_ms"] > 0.0
    assert arms["bm25f_off_steady"]["p50_ms"] < 1500.0
    assert arms["bm25f_on_steady"]["p50_ms"] < 2000.0
    assert arms["first_prompt"]["p50_ms"] < 2000.0

    stages = data["stage_breakdown"]
    assert set(stages) >= {"bm25f_on_steady", "bm25f_off_steady"}
    for arm_name in ("bm25f_on_steady", "bm25f_off_steady"):
        breakdown = stages[arm_name]
        for key in ("import_hook_ms", "retrieve_ms", "outside_retrieve_ms", "total_in_proc_ms"):
            assert key in breakdown
            assert breakdown[key] > 0.0


def test_utterance_prior_explicit_zero_env_skips_import() -> None:
    """#1913: explicit 0/0.0 AELFRICE_UTTERANCE_PRIOR_WEIGHT avoids importing utterance_prior."""
    code = """
import os, sys
for val in ("0", "0.0"):
    os.environ["AELFRICE_UTTERANCE_PRIOR_WEIGHT"] = val
    from aelfrice.retrieval import _resolve_utterance_prior_weight_fast
    assert _resolve_utterance_prior_weight_fast() == 0.0
assert "aelfrice.utterance_prior" not in sys.modules
assert "numpy" not in sys.modules
assert "scipy" not in sys.modules
print("ok")
"""
    assert _run_clean_python(code) == "ok"


def test_lazy_type_hints_on_bm25_and_hrr_index() -> None:
    """#1913/#1934: typing.get_type_hints works on BM25Index & HRRStructIndex without eager numpy/scipy."""
    code = """
import sys, typing
from aelfrice.bm25 import BM25Index
from aelfrice.hrr_index import HRRStructIndex
assert "numpy" not in sys.modules
assert "scipy" not in sys.modules
bm25_hints = typing.get_type_hints(BM25Index)
hrr_hints = typing.get_type_hints(HRRStructIndex)
assert "vocabulary" in bm25_hints
assert "tf" in bm25_hints
assert "struct" in hrr_hints
assert "id_vecs" in hrr_hints
print("ok")
"""
    assert _run_clean_python(code) == "ok"


def test_select_core_candidates_fallback_for_legacy_store_adapter() -> None:
    """#1913: _select_core_candidates falls back cleanly when adapter lacks joined SQL method."""
    active = _belief("ACTIVE_HIGH", "active high posterior belief", alpha=6.0, beta=1.0)
    locked = _belief("LOCKED", "user locked rule", locked=True)
    retired = _belief(
        "RETIRED",
        "retired high posterior belief",
        alpha=9.0,
        beta=1.0,
        valid_to="2026-08-02T00:00:00Z",
    )
    records = {b.id: b for b in (active, locked, retired)}

    class _LegacyAdapter:
        def list_belief_ids(self) -> list[str]:
            return [b.id for b in records.values() if b.valid_to is None]

        def get_belief(self, bid: str) -> Belief | None:
            return records.get(bid)

        def corroboration_episodes(self) -> dict[str, int]:
            return {}

        def posterior_feedback_counts(self) -> dict[str, int]:
            return {"ACTIVE_HIGH": 5}

        def gate_core_candidates(
            self, candidates: list[Belief], episodes: dict[str, int]
        ) -> tuple[list[Belief], dict[str, object]]:
            return candidates, {}

    selected = _select_core_candidates(_LegacyAdapter(), {"LOCKED"})
    assert [b.id for b in selected] == ["ACTIVE_HIGH"]


def test_list_unlocked_core_candidates_filters_corroborations_to_active_unlocked(
    tmp_path: Path,
) -> None:
    """#1913: list_unlocked_core_candidates excludes corroborations on locked/retired beliefs."""
    db = tmp_path / "memory.db"
    store = MemoryStore(str(db))
    try:
        store.insert_belief(_belief("LOCKED", "locked belief", locked=True))
        store.insert_belief(
            _belief("RETIRED", "retired belief", valid_to="2026-08-02T00:00:00Z")
        )
        store.insert_belief(_belief("ACTIVE_ELIG", "active eligible belief"))
        for bid in ("LOCKED", "RETIRED", "ACTIVE_ELIG"):
            store.record_corroboration(
                bid,
                source_type=CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
                session_id="s-1",
                ts="2026-08-01T00:00:00+00:00",
            )
            store.record_corroboration(
                bid,
                source_type=CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
                session_id="s-2",
                ts="2026-08-01T02:00:00+00:00",
            )
        candidates = store.list_unlocked_core_candidates()
        assert [b.id for b in candidates] == ["ACTIVE_ELIG"]
        assert candidates[0].corroboration_count == 2
    finally:
        store.close()


def test_cold_start_benchmark_rejects_non_positive_fires() -> None:
    """#1934: benchmark CLI rejects --fires <= 0 and --first-prompt-fires <= 0 cleanly."""
    repo_root = Path(__file__).resolve().parents[1]
    script = str(repo_root / "benchmarks" / "hook_cold_start_latency.py")
    for flag in ("--fires", "--first-prompt-fires"):
        proc = subprocess.run(
            [sys.executable, script, flag, "0"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 2
        assert "must be > 0" in proc.stderr
