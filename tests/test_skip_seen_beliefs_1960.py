"""Tests for skipping non-locked beliefs already injected in the active session (#1960)."""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import NoReturn

import pytest

import aelfrice.hook as hook_mod
from aelfrice.bfs_multihop import expand_bfs
from aelfrice.hook_audit import (
    DEFAULT_SKIP_SEEN_BELIEFS_ENABLED,
    ENV_SKIP_SEEN_BELIEFS,
)
from aelfrice.hrr_expand import expand_seeds
from aelfrice.hrr_index import HRRStructIndex
from aelfrice.injection_ledger import (
    SEEN_BELIEFS_FILENAME,
    read_seen_beliefs,
    record_seen_beliefs,
    reset_seen_beliefs,
)
from aelfrice.models import (
    BELIEF_FACTUAL,
    EDGE_RELATES_TO,
    EDGE_TEMPORAL_NEXT,
    LOCK_NONE,
    LOCK_USER,
    Belief,
    Edge,
)
from aelfrice.retrieval import last_lane_telemetry, retrieve, retrieve_v2
from aelfrice.store import MemoryStore
from aelfrice.temporal_spine import spine_neighbors
from aelfrice.transcript_logger import main as transcript_logger_main


def _mk(
    bid: str,
    content: str,
    *,
    lock_level: str = LOCK_NONE,
    locked_at: str | None = None,
    alpha: float = 1.0,
    beta: float = 1.0,
    created_at: str = "2026-04-26T00:00:00Z",
) -> Belief:
    return Belief(
        id=bid,
        content=content,
        content_hash=f"h_{bid}",
        alpha=alpha,
        beta=beta,
        type=BELIEF_FACTUAL,
        lock_level=lock_level,
        locked_at=locked_at,
        created_at=created_at,
        last_retrieved_at=None,
    )


def _seed(db_path: Path, beliefs: list[Belief]) -> None:
    store = MemoryStore(str(db_path))
    try:
        for b in beliefs:
            store.insert_belief(b)
    finally:
        store.close()


def _ups_payload(
    prompt: str, *, session_id: str = "s1", cwd: str = "/tmp"
) -> str:
    return json.dumps(
        {
            "session_id": session_id,
            "transcript_path": "/dev/null",
            "cwd": cwd,
            "hook_event_name": "UserPromptSubmit",
            "prompt": prompt,
        }
    )


def _run_ups(
    prompt: str,
    *,
    session_id: str = "s1",
    cwd: str = "/tmp",
    token_budget: int | None = None,
) -> tuple[str, str]:
    out = io.StringIO()
    err = io.StringIO()
    rc = hook_mod.user_prompt_submit(
        stdin=io.StringIO(_ups_payload(prompt, session_id=session_id, cwd=cwd)),
        stdout=out,
        stderr=err,
        token_budget=token_budget,
    )
    assert rc == 0
    return out.getvalue(), err.getvalue()


def _setup_isolated_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path]:
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    db = tmp_path / "repo" / "memory.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("AELFRICE_DB", str(db))
    monkeypatch.setenv("AELFRICE_USER_DB", str(home / ".aelfrice" / "user" / "memory.db"))
    monkeypatch.delenv(ENV_SKIP_SEEN_BELIEFS, raising=False)
    monkeypatch.delenv("AELFRICE_MEMORY_BLOCK", raising=False)
    monkeypatch.delenv("AELFRICE_HOOK_BLOCK_CEILING", raising=False)
    monkeypatch.setenv("AELFRICE_ENTITY_INDEX", "0")
    return db, home


def test_empty_record_is_byte_identical_to_setting_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db, _ = _setup_isolated_env(tmp_path, monkeypatch)
    _seed(
        db,
        [
            _mk(
                "LOCK01",
                "Always validate deployment config before applying.",
                lock_level=LOCK_USER,
                locked_at="2026-04-26T00:00:00Z",
            ),
            _mk("HIT01", "Deployment pipeline checks staging manifest first."),
            _mk("HIT02", "Deployment pipeline archives staging logs nightly."),
        ],
    )
    prompt = "How does the deployment pipeline check staging configuration?"

    monkeypatch.setenv(ENV_SKIP_SEEN_BELIEFS, "0")
    out_off, _ = _run_ups(prompt, session_id="s-ident-off")

    monkeypatch.delenv(ENV_SKIP_SEEN_BELIEFS, raising=False)
    reset_seen_beliefs(clear_all=True)
    out_on_empty, _ = _run_ups(prompt, session_id="s-ident-on")

    assert out_on_empty == out_off
    assert "LOCK01" in out_on_empty
    assert "HIT01" in out_on_empty


def test_turn2_skips_seen_hits_refills_unseen_and_keeps_locks_every_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db, _ = _setup_isolated_env(tmp_path, monkeypatch)
    _seed(
        db,
        [
            _mk(
                "LOCK01",
                "Always freeze database schema before deployment.",
                lock_level=LOCK_USER,
                locked_at="2026-04-26T00:00:00Z",
            ),
            _mk(
                "HIT_A",
                "Zephyr deployment manifest configures primary cache shards cleanly "
                "and checks every shard signature before traffic cutover.",
                alpha=9.0,
            ),
            _mk(
                "HIT_B",
                "Zephyr deployment runner verifies backup snapshot hashes prior "
                "to switching routing tables during maintenance.",
                alpha=8.0,
            ),
            _mk(
                "HIT_C",
                "Zephyr deployment coordinator emits compact telemetry counters "
                "for rollback readiness after rolling restarts.",
                alpha=7.0,
            ),
            _mk(
                "HIT_D",
                "Zephyr deployment scheduler throttles canary pods evenly across "
                "availability zones during zero-downtime upgrades.",
                alpha=6.0,
            ),
        ],
    )
    prompt = "Explain zephyr deployment manifest cache shards and verification."

    # Small budget so only lock + 1 or 2 hits fit per turn, forcing refill on turn 2.
    out1, _ = _run_ups(prompt, session_id="s-refill", token_budget=75)
    assert "LOCK01" in out1
    first_turn_hits = [bid for bid in ("HIT_A", "HIT_B", "HIT_C", "HIT_D") if bid in out1]
    assert 1 <= len(first_turn_hits) < 4

    seen_after_1 = read_seen_beliefs("s-refill")
    assert seen_after_1 == frozenset(first_turn_hits)
    assert "LOCK01" not in seen_after_1

    out2, _ = _run_ups(prompt, session_id="s-refill", token_budget=75)
    assert "LOCK01" in out2
    for already_seen in first_turn_hits:
        assert already_seen not in out2
    second_turn_hits = [bid for bid in ("HIT_A", "HIT_B", "HIT_C", "HIT_D") if bid in out2]
    assert len(second_turn_hits) >= 1
    assert set(second_turn_hits).isdisjoint(first_turn_hits)

    # Audit log records seen_beliefs_excluded > 0 on turn 2.
    audit_path = db.parent / "hook_audit.jsonl"
    rows = [json.loads(line) for line in audit_path.read_text().splitlines() if line.strip()]
    ups_rows = [r for r in rows if r.get("hook") == "user_prompt_submit"]
    assert len(ups_rows) >= 2
    assert ups_rows[0]["seen_beliefs_excluded"] == 0
    assert ups_rows[1]["seen_beliefs_excluded"] >= len(first_turn_hits)


def test_ceiling_dropped_hit_is_not_recorded_and_appears_next_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db, _ = _setup_isolated_env(tmp_path, monkeypatch)
    pad = " ".join(["scheduler"] * 50)
    _seed(
        db,
        [
            _mk(
                "LOCK01",
                "Keep invariants strict across turns.",
                lock_level=LOCK_USER,
                locked_at="2026-04-26T00:00:00Z",
            ),
            _mk(
                "CEIL1",
                f"Quantum scheduler partitions jobs cleanly across queues for peak throughput. {pad}",
                alpha=9.0,
            ),
            _mk(
                "CEIL2",
                f"Quantum scheduler retries transient workers carefully without dropping state. {pad}",
                alpha=4.0,
            ),
        ],
    )
    prompt = "How does the quantum scheduler handle jobs across queues?"
    # Measure full block (LOCK01 + CEIL1 + CEIL2) then set ceiling strictly between
    # 1 hit and 2 hits so CEIL2 is dropped at ceiling without starving CEIL1.
    out_full, _ = _run_ups(prompt, session_id="s-measure", token_budget=600)
    assert "CEIL1" in out_full and "CEIL2" in out_full
    full_tokens = hook_mod._audit_tokens_from_block(out_full)  # type: ignore[attr-defined]
    monkeypatch.setenv("AELFRICE_HOOK_BLOCK_CEILING", str(full_tokens - 25))

    out1, _ = _run_ups(prompt, session_id="s-ceil", token_budget=600)
    assert "LOCK01" in out1
    assert "CEIL1" in out1
    assert "CEIL2" not in out1
    assert read_seen_beliefs("s-ceil") == frozenset({"CEIL1"})

    out2, _ = _run_ups(prompt, session_id="s-ceil", token_budget=600)
    assert "LOCK01" in out2
    assert "CEIL1" not in out2
    assert "CEIL2" in out2
    assert read_seen_beliefs("s-ceil") == frozenset({"CEIL1", "CEIL2"})


def test_payload_char_limit_dropped_hit_is_not_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db, _ = _setup_isolated_env(tmp_path, monkeypatch)
    long_filler = " ".join(["nebula"] * 50)
    _seed(
        db,
        [
            _mk("CHAR1", f"Nebula router primary shard configuration {long_filler}", alpha=9.0),
            _mk("CHAR2", f"Nebula router backup failover policy {long_filler}", alpha=4.0),
        ],
    )
    monkeypatch.setattr(hook_mod, "HOOK_PAYLOAD_CHAR_LIMIT", 1100)
    prompt = "Explain nebula router primary and backup configuration."

    out1, _ = _run_ups(prompt, session_id="s-char", token_budget=1500)
    assert "CHAR1" in out1
    assert "CHAR2" not in out1
    assert read_seen_beliefs("s-char") == frozenset({"CHAR1"})

    out2, _ = _run_ups(prompt, session_id="s-char", token_budget=600)
    assert "CHAR1" not in out2
    assert "CHAR2" in out2


def test_prompt_shape_gate_skip_preserves_seen_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db, _ = _setup_isolated_env(tmp_path, monkeypatch)
    _seed(db, [_mk("GATE1", "Alpha protocol requires signed checksums.")])
    record_seen_beliefs("s-gate", ["ALREADY_SEEN"])

    out, _ = _run_ups("ok", session_id="s-gate")
    assert out == ""
    assert read_seen_beliefs("s-gate") == frozenset({"ALREADY_SEEN"})


@pytest.mark.parametrize("source", ["startup", "resume", "clear", "compact"])
def test_session_start_all_sources_reset_seen_even_if_store_fails(
    source: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_isolated_env(tmp_path, monkeypatch)
    record_seen_beliefs("s-old", ["HIT_X", "HIT_Y"])
    record_seen_beliefs("s-new", ["HIT_Z"])

    def _boom(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("store unavailable")

    monkeypatch.setattr(hook_mod, "MemoryStore", _boom)

    payload = json.dumps(
        {
            "session_id": "s-new",
            "source": source,
            "cwd": str(tmp_path),
            "hook_event_name": "SessionStart",
        }
    )
    rc = hook_mod.session_start(
        stdin=io.StringIO(payload), stdout=io.StringIO(), stderr=io.StringIO()
    )
    assert rc == 0
    assert read_seen_beliefs("s-old") == frozenset({"HIT_X", "HIT_Y"})
    assert not read_seen_beliefs("s-new")


def test_pre_compact_hook_resets_seen_even_if_store_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup_isolated_env(tmp_path, monkeypatch)
    record_seen_beliefs("s-pc", ["HIT_1"])

    def _boom(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("store read error")

    monkeypatch.setattr(hook_mod, "MemoryStore", _boom)
    payload = json.dumps(
        {
            "session_id": "s-pc",
            "transcript_path": str(tmp_path / "missing.jsonl"),
            "cwd": str(tmp_path),
            "hook_event_name": "PreCompact",
        }
    )
    rc = hook_mod.pre_compact(
        stdin=io.StringIO(payload), stdout=io.StringIO(), stderr=io.StringIO()
    )
    assert rc == 0
    assert read_seen_beliefs("s-pc") == frozenset()


@pytest.mark.parametrize("event_name", ["PreCompact", "PostCompact"])
def test_transcript_logger_compaction_events_reset_seen_even_if_store_fails(
    event_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import aelfrice.db_paths as dbp_mod

    _setup_isolated_env(tmp_path, monkeypatch)
    record_seen_beliefs("s-tl", ["HIT_A", "HIT_B"])

    def _bad_db(*_a: object, **_kw: object) -> NoReturn:
        raise RuntimeError("bad store")

    monkeypatch.setattr(dbp_mod, "db_path", _bad_db)
    payload = json.dumps(
        {
            "session_id": "s-tl",
            "transcript_path": str(tmp_path / "missing.jsonl"),
            "cwd": str(tmp_path),
            "hook_event_name": event_name,
        }
    )
    rc = transcript_logger_main(
        stdin=io.StringIO(payload), stdout=io.StringIO(), stderr=io.StringIO()
    )
    assert rc == 0
    assert read_seen_beliefs("s-tl") == frozenset()


def test_session_id_change_ignores_previous_session_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db, _ = _setup_isolated_env(tmp_path, monkeypatch)
    _seed(db, [_mk("SESS1", "Helios telemetry collector emits structured metrics.")])
    prompt = "Describe helios telemetry collector metrics."

    out1, _ = _run_ups(prompt, session_id="session-alpha")
    assert "SESS1" in out1

    out2, _ = _run_ups(prompt, session_id="session-beta")
    assert "SESS1" in out2

    out3, _ = _run_ups(prompt, session_id="session-alpha")
    assert "SESS1" not in out3


@pytest.mark.parametrize(
    "raw_contents",
    [
        "{not valid json",
        json.dumps([1, 2, 3]),
        json.dumps({"session_id": "other-session", "seen": ["CORRUPT1"]}),
        json.dumps({"session_id": "s-bad", "seen": "not-a-list"}),
    ],
)
def test_corrupt_or_foreign_record_falls_back_to_empty_pack(
    raw_contents: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db, _ = _setup_isolated_env(tmp_path, monkeypatch)
    _seed(db, [_mk("CORRUPT1", "Boreal cluster validates certificates locally.")])
    prompt = "Does boreal cluster validate certificates?"

    monkeypatch.setenv(ENV_SKIP_SEEN_BELIEFS, "0")
    out_off, _ = _run_ups(prompt, session_id="s-bad")

    monkeypatch.delenv(ENV_SKIP_SEEN_BELIEFS, raising=False)
    sp = db.parent / SEEN_BELIEFS_FILENAME
    sp.write_text(raw_contents, encoding="utf-8")
    out_corrupt, _ = _run_ups(prompt, session_id="s-bad")

    assert out_corrupt == out_off
    assert "CORRUPT1" in out_corrupt


def test_config_default_toml_and_env_override_both_directions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert DEFAULT_SKIP_SEEN_BELIEFS_ENABLED is True
    proj = tmp_path / "proj"
    proj.mkdir()
    monkeypatch.delenv(ENV_SKIP_SEEN_BELIEFS, raising=False)
    assert hook_mod.is_skip_seen_beliefs_enabled(proj) is True

    (proj / ".aelfrice.toml").write_text(
        "[user_prompt_submit_hook]\nskip_seen_beliefs_enabled = false\n",
        encoding="utf-8",
    )
    assert hook_mod.is_skip_seen_beliefs_enabled(proj) is False
    # Env 1 overrides TOML false -> true
    assert hook_mod.is_skip_seen_beliefs_enabled(
        proj, env={ENV_SKIP_SEEN_BELIEFS: "1"}
    ) is True
    # Invalid env falls back to TOML
    assert hook_mod.is_skip_seen_beliefs_enabled(
        proj, env={ENV_SKIP_SEEN_BELIEFS: "maybe"}
    ) is False

    (proj / ".aelfrice.toml").write_text(
        "[user_prompt_submit_hook]\nskip_seen_beliefs_enabled = true\n",
        encoding="utf-8",
    )
    assert hook_mod.is_skip_seen_beliefs_enabled(proj) is True
    # Env 0 overrides TOML true -> false
    assert hook_mod.is_skip_seen_beliefs_enabled(
        proj, env={ENV_SKIP_SEEN_BELIEFS: "0"}
    ) is False


def test_retrieve_excludes_seen_across_l1_bm25f_fts5_l25_spine_hrr_bfs_and_large_exclude_set(
    tmp_path: Path,
) -> None:
    db = tmp_path / "lanes.db"
    store = MemoryStore(str(db))
    try:
        # 25 matching candidates so a record larger than l1_limit still terminates and refills.
        candidates = [
            _mk(
                f"C{i:02d}",
                f"Aurora nexus_token_{i} gateway orchestrates deployment pipeline module_{i}",
                alpha=20.0 - (i * 0.4),
                created_at=f"2026-04-26T00:{i:02d}:00Z",
            )
            for i in range(25)
        ]
        # Extra connected beliefs for spine, BFS, and HRR expand
        seed_b = _mk(
            "SEED_B",
            "Aurora nexus gateway anchor seed specification",
            alpha=15.0,
            created_at="2026-04-25T00:00:00Z",
        )
        seen_nbr = _mk(
            "SEEN_NBR",
            "Aurora secondary cache relay protocol",
            alpha=10.0,
            created_at="2026-04-25T00:01:00Z",
        )
        unseen_nbr = _mk(
            "UNSEEN_NBR",
            "Aurora tertiary verification quorum fallback",
            alpha=9.0,
            created_at="2026-04-25T00:02:00Z",
        )
        for b in [seed_b, seen_nbr, unseen_nbr, *candidates]:
            store.insert_belief(b)

        # Temporal spine edges: SEED_B -> SEEN_NBR -> UNSEEN_NBR
        store.insert_edge(
            Edge(
                src="SEED_B",
                dst="SEEN_NBR",
                type=EDGE_TEMPORAL_NEXT,
                weight=0.9,
            )
        )
        store.insert_edge(
            Edge(
                src="SEEN_NBR",
                dst="UNSEEN_NBR",
                type=EDGE_TEMPORAL_NEXT,
                weight=0.9,
            )
        )
        # RELATES_TO edges for BFS + BM25F anchors
        store.insert_edge(
            Edge(
                src="SEED_B",
                dst="SEEN_NBR",
                type=EDGE_RELATES_TO,
                anchor_text="aurora nexus anchor",
                weight=0.95,
            )
        )
        store.insert_edge(
            Edge(
                src="SEED_B",
                dst="UNSEEN_NBR",
                type=EDGE_RELATES_TO,
                anchor_text="aurora nexus fallback",
                weight=0.85,
            )
        )

        # 1) L2.5 entity index + L1 BM25F with large seen set (20 of 25 already seen)
        large_seen = frozenset(f"C{i:02d}" for i in range(20)) | {"SEED_B", "SEEN_NBR"}
        res_bm25f = retrieve_v2(
            store,
            "Aurora deployment pipeline orchestrates gateway nexus_token",
            budget=1500,
            l1_limit=5,
            use_entity_index=True,
            use_bm25f=True,
            exclude_ids=large_seen,
        )
        bm25f_ids = {b.id for b in res_bm25f.beliefs}
        assert bm25f_ids.isdisjoint(large_seen)
        assert len(bm25f_ids) >= 1
        assert last_lane_telemetry().seen_beliefs_excluded >= 1

        # 2) L1 FTS5 fallback (use_bm25f_anchors=False)
        res_fts = retrieve(
            store,
            "Aurora deployment pipeline",
            token_budget=1500,
            l1_limit=5,
            entity_index_enabled=False,
            use_bm25f_anchors=False,
            exclude_ids=frozenset({"C00", "C01"}),
        )
        fts_ids = {b.id for b in res_fts}
        assert "C00" not in fts_ids and "C01" not in fts_ids
        assert any(bid.startswith("C") for bid in fts_ids)

        # 3) Record larger than the entire matching pool terminates and returns empty hits.
        all_ids = frozenset({b.id for b in [seed_b, seen_nbr, unseen_nbr, *candidates]})
        res_exhausted = retrieve(
            store,
            "Aurora deployment pipeline",
            token_budget=1500,
            l1_limit=5,
            entity_index_enabled=True,
            exclude_ids=all_ids,
        )
        assert [b.id for b in res_exhausted] == []

        # 4) Temporal spine neighbor exclusion skips SEEN_NBR and keeps traversing to UNSEEN_NBR
        spine_out = spine_neighbors(
            store,
            ["SEED_B"],
            depth=2,
            node_budget=1,
            exclude_ids=frozenset({"SEEN_NBR"}),
        )
        assert [b.id for b in spine_out] == ["UNSEEN_NBR"]

        # 5) BFS multi-hop exclusion drops SEEN_NBR before nodes_per_hop slice and keeps UNSEEN_NBR
        bfs_out = expand_bfs(
            [seed_b],
            store,
            max_depth=1,
            nodes_per_hop=1,
            exclude_ids=frozenset({"SEEN_NBR"}),
        )
        assert [hop.belief.id for hop in bfs_out] == ["UNSEEN_NBR"]

        # 6) HRR expand exclusion drops SEEN_NBR and keeps UNSEEN_NBR
        idx = HRRStructIndex()
        idx.build(store)
        hrr_out = expand_seeds(
            store,
            idx,
            ["SEED_B"],
            top_k=2,
            sim_floor=0.0,
            exclude_ids=frozenset({"SEEN_NBR", *(f"C{i:02d}" for i in range(25))}),
        )
        assert all(b.id != "SEEN_NBR" for b in hrr_out)
    finally:
        store.close()


def test_seen_ledger_migrates_and_limits_recent_sessions(tmp_path: Path) -> None:
    path = tmp_path / SEEN_BELIEFS_FILENAME
    path.write_text(json.dumps({"session_id": "legacy", "seen": ["original"]}))
    assert read_seen_beliefs("legacy", path=path) == {"original"}

    for i in range(32):
        record_seen_beliefs(f"s{i}", [f"belief-{i}"], path=path)
    assert not read_seen_beliefs("legacy", path=path)
    assert read_seen_beliefs("s0", path=path) == {"belief-0"}
    assert reset_seen_beliefs("s31", path=path)
    assert not read_seen_beliefs("s31", path=path)
    assert read_seen_beliefs("s0", path=path) == {"belief-0"}


def test_seen_ledger_preserves_concurrent_updates(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    path = tmp_path / SEEN_BELIEFS_FILENAME
    start = Barrier(4)

    def record(i: int) -> None:
        start.wait(timeout=5)
        record_seen_beliefs(f"s{i % 2}", [f"belief-{i}"], path=path)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(record, range(4)))
    assert read_seen_beliefs("s0", path=path) == {"belief-0", "belief-2"}
    assert read_seen_beliefs("s1", path=path) == {"belief-1", "belief-3"}


@pytest.mark.parametrize("bm25f", [False, True])
def test_seen_refill_stops_after_substantive_matches(tmp_path: Path, bm25f: bool) -> None:
    store = MemoryStore(str(tmp_path / "memory.db"))
    try:
        for belief in (
            _mk("SEEN", "Aurora gateway deployment verifies certificates before activation."),
            _mk("GOOD", "Aurora gateway deployment rotates certificates before rollout."),
            _mk("SHORT", "Aurora gateway deployment"),
            _mk("WEAK", "The cafeteria stocks sandwiches and posts its deployment schedule."),
            *(
                _mk(f"OTHER{i}", f"Office {i} publishes an unrelated deployment notice every Monday.")
                for i in range(8)
            ),
        ):
            store.insert_belief(belief)
        result = retrieve_v2(
            store, "Aurora gateway deployment",
            budget=1500, l1_limit=3, use_entity_index=False, use_bm25f=bm25f,
            exclude_ids={"SEEN"},
        )
    finally:
        store.close()
    assert [belief.id for belief in result.beliefs] == ["GOOD"]
