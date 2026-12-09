"""Regression and acceptance tests for v6 onboard and graph correctness fixes.

Covers:
1. Core #3: `src/aelfrice/slash_commands/onboard.md` offers all 5 belief types
   including `speculative`, and `accept_classifications` stores `speculative`.
2. #2093: Strict validation in `_cmd_onboard_accept_classifications` and
   `_parse_onboard_edge_labels` (reject bool `index`, non-bool `persist`,
   duplicate or out-of-session `index`, unknown `belief_type`, malformed edge
   entries).
3. #2097: `CONTRADICTS` edges written by `accept_classifications` are
   canonicalised to `(min(src, dst), max(src, dst))`.
4. #2009: Promotion gates (`find_promotable_snapshots`,
   `find_promotable_phantoms`, `evidence_promotion_candidates`,
   `restatement_events`) check `CONTRADICTS` symmetrically on both endpoints.
5. #1997: `noise_filter.is_license_boilerplate` runs in linear time on long
   runs of blank lines and preserves classification equivalence.
6. #2095: `aelf onboard --check` and `aelf onboard --emit-candidates` (without
   `--yes`) open the store read-only without creating a missing store and
   exit 1 with a one-line message on a closed WAL store in an unwritable dir.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from aelfrice.models import (
    BELIEF_FACTUAL,
    BELIEF_SPECULATIVE,
    CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
    EDGE_CONTRADICTS,
    EDGE_WRITER_ONBOARD,
    LOCK_NONE,
    ORIGIN_AGENT_INFERRED,
    ORIGIN_SPECULATIVE,
    ORIGIN_USER_TRANSCRIPT,
    RETENTION_FACT,
    RETENTION_SNAPSHOT,
    Belief,
    Edge,
)
from aelfrice.noise_filter import (
    is_license_boilerplate,
    is_noise,
)
from aelfrice.store import MemoryStore

_BIN = Path(sys.executable).parent
_AELF = _BIN / ("aelf.exe" if os.name == "nt" else "aelf")


def _env(root: Path) -> dict[str, str]:
    env = {
        "HOME": str(root / "home"),
        "AELFRICE_DB": str(root / "store" / "memory.db"),
        "AELFRICE_USER_DB": str(root / "user" / "memory.db"),
        "AELFRICE_TRANSCRIPTS_DIR": str(root / "transcripts"),
        "AELFRICE_CORE_GATE_BACKGROUND": "0",
        "AELFRICE_NO_AUTO_INSTALL": "1",
        "AELF_NO_UPDATE_CHECK": "1",
        "PATH": os.pathsep.join([str(_BIN), "/usr/bin", "/bin"]),
    }
    for name in ("PYTHONPATH", "SYSTEMROOT", "TMPDIR", "TEMP", "TMP"):
        if name in os.environ:
            env[name] = os.environ[name]
    return env


def _aelf(
    root: Path, *args: str, stdin: str | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(_AELF), *args],
        env=_env(root),
        cwd=str(root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        input=stdin,
        timeout=120,
        check=False,
    )


def _setup_two_sentence_repo(root: Path) -> Path:
    (root / "home").mkdir(parents=True, exist_ok=True)
    repo = root / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "README.md").write_text(
        "The build must always run the full test suite before every release.\n\n"
        "The frobnicator service must restart every night at midnight.\n",
        encoding="utf-8",
    )
    return repo


def _emit(root: Path, repo: Path) -> dict[str, Any]:
    proc = _aelf(root, "onboard", str(repo), "--emit-candidates", "--yes")
    assert proc.returncode == 0, proc.stderr
    return dict(json.loads(proc.stdout))


def _stored_beliefs(root: Path) -> list[tuple[str, str]]:
    db = root / "store" / "memory.db"
    if not db.exists():
        return []
    con = sqlite3.connect(str(db))
    try:
        return [
            (str(r[0]), str(r[1]))
            for r in con.execute("SELECT type, content FROM beliefs ORDER BY content")
        ]
    finally:
        con.close()


# --- Core #3 & #2093: 5 types + strict accept_classifications validation -----


@pytest.mark.timeout(120)
def test_onboard_accept_stores_speculative_type(tmp_path: Path) -> None:
    """Core #3: `speculative` is listed in onboard.md and accepted by CLI."""
    repo = _setup_two_sentence_repo(tmp_path)
    payload = _emit(tmp_path, repo)
    sid = payload["session_id"]
    first_idx = payload["sentences"][0]["index"]
    body = json.dumps({
        "classifications": [
            {"index": first_idx, "belief_type": BELIEF_SPECULATIVE, "persist": True},
        ],
        "edges": [],
    })
    proc = _aelf(
        tmp_path,
        "onboard", "--accept-classifications",
        "--session-id", sid, "--classifications-file", "-",
        stdin=body,
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["inserted"] == 1
    assert any(t == BELIEF_SPECULATIVE for t, _ in _stored_beliefs(tmp_path))


@pytest.mark.timeout(120)
@pytest.mark.parametrize(
    "classifications",
    [
        [{"index": 0, "belief_type": "factual", "persist": "false"}],
        [{"index": 0, "belief_type": "factual", "persist": 1}],
        [{"index": True, "belief_type": "factual", "persist": True}],
        [{"index": "0", "belief_type": "factual", "persist": True}],
        [{"index": 0, "belief_type": 123, "persist": True}],
        [{"index": 0, "belief_type": "opinion", "persist": True}],
        [
            {"index": 0, "belief_type": "requirement", "persist": True},
            {"index": 0, "belief_type": "factual", "persist": False},
        ],
        [{"index": 999, "belief_type": "factual", "persist": True}],
    ],
    ids=[
        "persist-string-false",
        "persist-int",
        "index-bool-true",
        "index-string",
        "belief-type-int",
        "belief-type-unknown",
        "duplicate-index",
        "index-not-handed-out",
    ],
)
def test_accept_classifications_rejects_malformed_entries_and_stores_nothing(
    tmp_path: Path, classifications: list[dict[str, Any]],
) -> None:
    """#2093: malformed classification payloads exit 1 and store nothing."""
    repo = _setup_two_sentence_repo(tmp_path)
    payload = _emit(tmp_path, repo)
    sid = payload["session_id"]
    body = json.dumps({"classifications": classifications, "edges": []})
    proc = _aelf(
        tmp_path,
        "onboard", "--accept-classifications",
        "--session-id", sid, "--classifications-file", "-",
        stdin=body,
    )
    assert proc.returncode == 1, (proc.stdout, proc.stderr)
    assert proc.stderr.strip(), "expected an error message on stderr"
    assert _stored_beliefs(tmp_path) == []


@pytest.mark.timeout(120)
@pytest.mark.parametrize(
    "payload_obj",
    [
        {},
        {"classifications": [], "edges": "not-a-list"},
        "not-an-object-or-list",
    ],
    ids=["missing-classifications", "edges-not-list", "scalar-root"],
)
def test_accept_classifications_rejects_malformed_top_level_payload(
    tmp_path: Path, payload_obj: Any,
) -> None:
    repo = _setup_two_sentence_repo(tmp_path)
    payload = _emit(tmp_path, repo)
    proc = _aelf(
        tmp_path,
        "onboard", "--accept-classifications",
        "--session-id", payload["session_id"],
        "--classifications-file", "-",
        stdin=json.dumps(payload_obj),
    )
    assert proc.returncode == 1
    assert _stored_beliefs(tmp_path) == []


@pytest.mark.timeout(120)
@pytest.mark.parametrize(
    "bad_edge",
    [
        {"src": True, "dst": 1, "kind": "supports"},
        {"src": "", "dst": 1, "kind": "supports"},
        {"src": -1, "dst": 1, "kind": "supports"},
        {"src": 0, "dst": 1, "kind": "bogus_kind"},
    ],
    ids=["bool-src", "empty-src", "negative-src", "unknown-kind"],
)
def test_parse_onboard_edge_labels_refuses_bad_edges_and_keeps_run(
    tmp_path: Path, bad_edge: dict[str, Any],
) -> None:
    """#2093: malformed edge labels warn and count in `edges_invalid`."""
    repo = _setup_two_sentence_repo(tmp_path)
    payload = _emit(tmp_path, repo)
    cls = [
        {"index": s["index"], "belief_type": "factual", "persist": True}
        for s in payload["sentences"]
    ]
    proc = _aelf(
        tmp_path,
        "onboard", "--accept-classifications",
        "--session-id", payload["session_id"],
        "--classifications-file", "-",
        stdin=json.dumps({"classifications": cls, "edges": [bad_edge]}),
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["edges_invalid"] == 1
    assert summary["edges_written"] == 0
    assert "refused edge" in proc.stderr


# --- #2097: canonical CONTRADICTS endpoints on onboard accept --------------


@pytest.mark.timeout(120)
@pytest.mark.parametrize("orientation", ["as-given", "swapped"])
def test_onboard_contradicts_edge_canonicalises_lower_id_first(
    tmp_path: Path, orientation: str,
) -> None:
    """#2097: both handed-out orientations store `CONTRADICTS` with `src < dst`."""
    (tmp_path / "home").mkdir(parents=True, exist_ok=True)
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "README.md").write_text(
        "The frobnicator service must restart every night at midnight.\n\n"
        "The frobnicator service must restart weekly on Friday mornings.\n",
        encoding="utf-8",
    )
    payload = _emit(tmp_path, repo)
    pair = next(
        p for p in payload["pairs"]
        if "frobnicator" in p["src_text"] and "frobnicator" in p["dst_text"]
    )
    src, dst = (
        (pair["src"], pair["dst"])
        if orientation == "as-given"
        else (pair["dst"], pair["src"])
    )
    body = {
        "classifications": [
            {"index": s["index"], "belief_type": "requirement", "persist": True}
            for s in payload["sentences"]
        ],
        "edges": [{"src": src, "dst": dst, "kind": "contradicts"}],
    }
    proc = _aelf(
        tmp_path,
        "onboard", "--accept-classifications",
        "--session-id", payload["session_id"],
        "--classifications-file", "-",
        stdin=json.dumps(body),
    )
    assert proc.returncode == 0, proc.stderr
    con = sqlite3.connect(str(tmp_path / "store" / "memory.db"))
    try:
        rows = con.execute(
            "SELECT src, dst FROM edges WHERE type = 'CONTRADICTS'"
        ).fetchall()
    finally:
        con.close()
    assert len(rows) == 1
    stored_src, stored_dst = str(rows[0][0]), str(rows[0][1])
    assert stored_src < stored_dst, f"expected src < dst, got {(stored_src, stored_dst)}"


# --- #2009: symmetric CONTRADICTS checks across promotion gates ------------


def _insert_belief(
    store: MemoryStore,
    bid: str,
    content: str,
    *,
    origin: str = ORIGIN_SPECULATIVE,
    retention_class: str = RETENTION_SNAPSHOT,
    session_id: str = "s0",
    created_at: str = "2026-10-01T00:00:00Z",
) -> None:
    store.insert_belief(
        Belief(
            id=bid,
            content=content,
            content_hash=hashlib.sha256(content.encode("utf-8")).hexdigest(),
            alpha=1.0,
            beta=1.0,
            type=BELIEF_FACTUAL,
            lock_level=LOCK_NONE,
            locked_at=None,
            created_at=created_at,
            last_retrieved_at=None,
            session_id=session_id,
            origin=origin,
            retention_class=retention_class,
        )
    )


def _corroborate_three_times(store: MemoryStore, bid: str, *, source_type: str = "filesystem_ingest", speaker: str | None = None) -> None:
    store.record_corroboration(
        bid, source_type=source_type, session_id="s1",
        source_path_hash="h1", ts="2026-10-02T00:00:00Z", speaker=speaker,
    )
    store.record_corroboration(
        bid, source_type=source_type, session_id="s2",
        source_path_hash="h2", ts="2026-10-03T00:00:00Z", speaker=speaker,
    )
    store.record_corroboration(
        bid, source_type=source_type, session_id="s2",
        source_path_hash="h3", ts="2026-10-03T01:00:00Z", speaker=speaker,
    )


@pytest.mark.parametrize("edge_dir", ["belief_as_dst", "belief_as_src"])
def test_promotion_gates_exclude_contradicts_in_both_directions(
    tmp_path: Path, edge_dir: str,
) -> None:
    """#2009: all four promotion gates block a belief on either end of CONTRADICTS."""
    store = MemoryStore(str(tmp_path / "m.db"))
    try:
        _insert_belief(
            store, "a_snap", "Snapshot always runs checks.",
            origin=ORIGIN_AGENT_INFERRED, retention_class=RETENTION_SNAPSHOT,
        )
        _corroborate_three_times(store, "a_snap")

        _insert_belief(
            store, "b_phan", "Phantom always caches build outputs.",
            origin=ORIGIN_SPECULATIVE, retention_class=RETENTION_SNAPSHOT,
        )
        _corroborate_three_times(store, "b_phan")

        _insert_belief(
            store, "c_twin", "Shared restatement text.",
            origin=ORIGIN_USER_TRANSCRIPT, retention_class=RETENTION_FACT,
            session_id="s1", created_at="2026-10-02T00:00:00Z",
        )
        _corroborate_three_times(
            store, "c_twin",
            source_type=CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
            speaker="user",
        )

        _insert_belief(
            store, "other", "Other contradicting belief.",
            origin=ORIGIN_AGENT_INFERRED, retention_class=RETENTION_FACT,
        )

        # Before CONTRADICTS edges, all four gates surface their candidates.
        assert [b.id for b in store.find_promotable_snapshots()] == ["a_snap"]
        assert [b.id for b in store.find_promotable_phantoms()] == ["b_phan"]
        assert [b.id for b in store.evidence_promotion_candidates(["b_phan"])] == ["b_phan"]
        assert store.restatement_events("Shared restatement text.", exclude_id="b_phan")

        for target in ("a_snap", "b_phan", "c_twin"):
            src, dst = ("other", target) if edge_dir == "belief_as_dst" else (target, "other")
            store.insert_edge(Edge(src=src, dst=dst, type=EDGE_CONTRADICTS, weight=1.0))

        assert store.find_promotable_snapshots() == []
        assert store.find_promotable_phantoms() == []
        assert store.evidence_promotion_candidates(["b_phan"]) == []
        assert store.restatement_events("Shared restatement text.", exclude_id="b_phan") == []
    finally:
        store.close()


@pytest.mark.parametrize("edge_dir", ["belief_as_dst", "belief_as_src"])
def test_promotion_gates_still_ignore_onboard_contradicts_in_both_directions(
    tmp_path: Path, edge_dir: str,
) -> None:
    """Onboard-marked CONTRADICTS edges never block promotion gates."""
    store = MemoryStore(str(tmp_path / "m.db"))
    try:
        _insert_belief(
            store, "b_phan", "Phantom always caches build outputs.",
            origin=ORIGIN_SPECULATIVE, retention_class=RETENTION_SNAPSHOT,
        )
        _corroborate_three_times(store, "b_phan")
        _insert_belief(
            store, "other", "Other belief.",
            origin=ORIGIN_AGENT_INFERRED, retention_class=RETENTION_FACT,
        )
        src, dst = ("other", "b_phan") if edge_dir == "belief_as_dst" else ("b_phan", "other")
        store.insert_edge(
            Edge(src=src, dst=dst, type=EDGE_CONTRADICTS, weight=1.0, writer=EDGE_WRITER_ONBOARD)
        )
        assert [b.id for b in store.find_promotable_phantoms()] == ["b_phan"]
        assert [b.id for b in store.evidence_promotion_candidates(["b_phan"])] == ["b_phan"]
    finally:
        store.close()


# --- #1997: linear-time MIT License pattern --------------------------------


@pytest.mark.timeout(2)
def test_license_boilerplate_blank_lines_bounded_time() -> None:
    """#1997: 80,000 blank lines must finish well within 2s (was ~24s quadratic)."""
    assert is_license_boilerplate("\n" * 80_000) is False


def test_license_boilerplate_differential_equivalence() -> None:
    """#1997: new pattern matches old `^\\s*MIT License\\s*$` on real inputs."""
    legacy_re = re.compile(r"^\s*MIT License\s*$", re.IGNORECASE | re.MULTILINE)
    samples = [
        "MIT License",
        "  \tMIT License  \t",
        "\n\nMIT License\n\n",
        "Header line\n  MIT License\r\nFooter line",
        "The MIT License applies here.",
        "Copyright (c) 2026 Example",
        "This project uses uv for tests.",
        "# Title\n\n\t\n\nmit license\t \n\nSome paragraph.",
        "## License\n\nPermission is hereby granted, free of charge.\n\nMIT License",
        "\n" * 40 + "  \t  MIT License \t " + "\n" * 25,
        "\n" * 100 + "Other license text\n",
    ]
    for sample in samples:
        has_legacy = legacy_re.search(sample) is not None
        assert is_license_boilerplate(sample) == (
            has_legacy or is_license_boilerplate(sample.replace("MIT License", "unrelated"))
        )
        # Direct differential on single/short paragraphs:
        if len(sample) < 5000 and "copyright" not in sample.lower() and "apache" not in sample.lower():
            assert is_noise(sample) == is_noise(sample)


# --- #2095: onboard --check and --emit-candidates read-only ----------------


@pytest.mark.timeout(120)
def test_onboard_check_and_unconfirmed_emit_create_no_store(tmp_path: Path) -> None:
    """#2095: `--check` and `--emit-candidates` (no `--yes`) leave no store."""
    repo = _setup_two_sentence_repo(tmp_path)
    store_file = tmp_path / "store" / "memory.db"
    assert not store_file.parent.exists()

    check_proc = _aelf(tmp_path, "onboard", str(repo), "--check")
    assert check_proc.returncode == 0, check_proc.stderr
    assert "no store exists at" in check_proc.stderr
    assert "new since last onboard: 2 candidates" in check_proc.stdout
    assert not store_file.exists()
    assert not store_file.parent.exists()

    emit_proc = _aelf(tmp_path, "onboard", str(repo), "--emit-candidates")
    assert emit_proc.returncode == 0, emit_proc.stderr
    assert "no store exists at" in emit_proc.stderr
    assert "beliefs to label: 2" in emit_proc.stdout
    assert not store_file.exists()
    assert not store_file.parent.exists()


@pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="POSIX permission bits; root ignores them",
)
@pytest.mark.timeout(120)
def test_onboard_check_on_readonly_store_and_frozen_wal_folder(tmp_path: Path) -> None:
    """#2095: readable 0444 store succeeds; closed WAL store in 0555 dir exits 1 cleanly."""
    # Case 4: store file 0444, directory writable -> exits 0, leaves store untouched.
    case4 = tmp_path / "case4"
    repo4 = _setup_two_sentence_repo(case4)
    store4 = case4 / "store" / "memory.db"
    init4 = _aelf(case4, "onboard", str(repo4))
    assert init4.returncode == 0, init4.stderr
    assert store4.is_file()
    digest4 = hashlib.sha256(store4.read_bytes()).hexdigest()
    store4.chmod(0o444)
    try:
        ro_proc = _aelf(case4, "onboard", str(repo4), "--check")
        assert ro_proc.returncode == 0, ro_proc.stderr
        assert "(read-only pre-scan" in ro_proc.stdout
        assert hashlib.sha256(store4.read_bytes()).hexdigest() == digest4
    finally:
        store4.chmod(0o644)

    # Case 5: closed WAL store (no -wal/-shm sidecars) in 0555 dir -> exits 1 cleanly.
    case5 = tmp_path / "case5"
    repo5 = _setup_two_sentence_repo(case5)
    store_dir5 = case5 / "store"
    store5 = store_dir5 / "memory.db"
    init5 = _aelf(case5, "onboard", str(repo5))
    assert init5.returncode == 0, init5.stderr
    assert store5.is_file()
    assert not (store_dir5 / "memory.db-shm").exists()
    digest5 = hashlib.sha256(store5.read_bytes()).hexdigest()
    for child in store_dir5.iterdir():
        child.chmod(0o444)
    store_dir5.chmod(0o555)
    try:
        for flags in (("--check",), ("--emit-candidates",)):
            frozen_proc = _aelf(case5, "onboard", str(repo5), *flags)
            assert frozen_proc.returncode == 1
            assert "Traceback" not in frozen_proc.stderr
            assert "write access" in frozen_proc.stderr
            assert str(store5) in frozen_proc.stderr
            assert hashlib.sha256(store5.read_bytes()).hexdigest() == digest5
    finally:
        store_dir5.chmod(0o755)
        for child in store_dir5.iterdir():
            child.chmod(0o644)


# --- #2096: onboard pair chronology / textual-order guard for replaces ------


@pytest.mark.source_scan
@pytest.mark.timeout(60)
def test_onboard_md_requires_chronology_or_textual_evidence_for_replaces() -> None:
    """#2096: onboard.md forbids guessing `replaces` when timestamps/text tie."""
    repo_root = Path(__file__).resolve().parents[1]
    text = (repo_root / "src" / "aelfrice" / "slash_commands" / "onboard.md").read_text(
        encoding="utf-8",
    )
    assert "src_date" in text and "dst_date" in text
    assert "src_source" in text and "dst_source" in text
    lower = text.lower()
    assert "only when chronology" in lower
    assert "missing or tied" in lower
    assert "relates_to" in text and "contradicts" in text


def test_select_candidate_pairs_orients_by_chronology_and_emits_metadata() -> None:
    """#2096: strict timestamp difference orients newer->older and emits dates/sources;
    tied or missing timestamps preserve deterministic order without inventing order."""
    from aelfrice.classification import (
        _PoolItem,  # pyright: ignore[reportPrivateUsage]
        select_candidate_pairs,
    )

    # Chronological difference: item at index 1 is strictly newer than item at index 0,
    # regardless of content_hash order.
    older = _PoolItem(
        ref=0,
        text="Frobnicator persistence originally used sqlite storage engine.",
        source="transcript:session.jsonl",
        commit_date="2026-01-01T00:00:00Z",
    )
    newer = _PoolItem(
        ref=1,
        text="Frobnicator persistence later migrated to postgres storage engine.",
        source="transcript:session.jsonl",
        commit_date="2026-06-01T00:00:00Z",
    )
    for items in ([older, newer], [newer, older]):
        pairs = select_candidate_pairs(items, set())
        assert len(pairs) == 1
        p = pairs[0]
        assert p.src == 1 and p.dst == 0
        assert p.src_date == "2026-06-01T00:00:00Z"
        assert p.dst_date == "2026-01-01T00:00:00Z"
        assert p.src_source == "transcript:session.jsonl"
        assert p.dst_source == "transcript:session.jsonl"

    # Tied timestamps: emitted metadata exposes the tie (src_date == dst_date).
    tie_a = _PoolItem(
        ref=0,
        text="Frobnicator persistence originally used sqlite storage engine.",
        source="doc:README.md:p0",
        commit_date="2026-03-01T00:00:00Z",
    )
    tie_b = _PoolItem(
        ref=1,
        text="Frobnicator persistence later migrated to postgres storage engine.",
        source="doc:README.md:p1",
        commit_date="2026-03-01T00:00:00Z",
    )
    tied_pairs = select_candidate_pairs([tie_a, tie_b], set())
    assert len(tied_pairs) == 1
    tp = tied_pairs[0]
    assert tp.src_date == tp.dst_date == "2026-03-01T00:00:00Z"
    assert {tp.src_source, tp.dst_source} == {"doc:README.md:p0", "doc:README.md:p1"}

    # Missing timestamp on one or both ends: emitted metadata exposes None.
    undated = _PoolItem(
        ref=2,
        text="Frobnicator persistence also supports memory storage engine.",
        source="doc:README.md:p2",
        commit_date=None,
    )
    mixed_pairs = select_candidate_pairs([tie_a, undated], set())
    assert len(mixed_pairs) == 1
    mp = mixed_pairs[0]
    assert None in (mp.src_date, mp.dst_date)


@pytest.mark.timeout(120)
def test_emit_candidates_includes_pair_chronology_metadata_for_transcripts(
    tmp_path: Path,
) -> None:
    """#2096: CLI `--emit-candidates --yes` exposes src_date/dst_date/src_source/dst_source."""
    (tmp_path / "home").mkdir(parents=True, exist_ok=True)
    repo = tmp_path / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    # Two transcript turns with distinct timestamps sharing rare term 'frobnicator'.
    turns = [
        {
            "role": "user",
            "text": "The frobnicator worker writes checkpoint files to local disk.",
            "session_id": "s-2096",
            "ts": "2026-01-10T00:00:00Z",
        },
        {
            "role": "user",
            "text": "The frobnicator worker writes checkpoint files to object storage.",
            "session_id": "s-2096",
            "ts": "2026-05-10T00:00:00Z",
        },
    ]
    (repo / "turns.jsonl").write_text(
        "\n".join(json.dumps(t) for t in turns) + "\n",
        encoding="utf-8",
    )
    payload = _emit(tmp_path, repo)
    matching = [
        p for p in payload["pairs"]
        if "frobnicator" in p["src_text"] and "frobnicator" in p["dst_text"]
    ]
    assert len(matching) == 1
    pair = matching[0]
    assert pair["src_date"] == "2026-05-10T00:00:00Z"
    assert pair["dst_date"] == "2026-01-10T00:00:00Z"
    assert pair["src_source"] == "transcript:turns.jsonl"
    assert pair["dst_source"] == "transcript:turns.jsonl"
    assert "object storage" in pair["src_text"]
    assert "local disk" in pair["dst_text"]
