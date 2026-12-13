"""Regression tests for #1878: credential-shaped text scrubber (`aelf scrub`)."""
# pyright: reportPrivateUsage=false
from __future__ import annotations

import hashlib
import io
import json
import sqlite3
from pathlib import Path

import pytest

from aelfrice import auditor, bm25, cli, replay
from aelfrice.derivation import DerivationInput, derive
from aelfrice.models import (
    BELIEF_FACTUAL,
    EDGE_DERIVED_FROM,
    INGEST_SOURCE_TRANSCRIPT,
    LOCK_NONE,
    LOCK_USER,
    ORIGIN_USER_STATED,
    Belief,
    Edge,
)
from aelfrice.scrub import (
    SHAPE_BEARER_AUTH,
    SHAPE_CREDENTIAL_ASSIGNMENT,
    SHAPE_HIGH_ENTROPY,
    SHAPE_JWT,
    SHAPE_KNOWN_PREFIX,
    SHAPE_PRIVATE_KEY,
    SHAPE_URL_PASSWORD,
)
from aelfrice.store import MemoryStore

# Split every planted secret literal so neither the test source nor any test
# output contains a full key shape literal.
_FRAG = "Zq8vN2xL9mK4"
_BODY = "a1b2c3d4" * 5


def _planted_secrets() -> dict[str, tuple[str, str]]:
    """Return `{name: (shape, planted_text)}` built dynamically at runtime."""
    return {
        "vendor_sk": (SHAPE_KNOWN_PREFIX, "sk" + "-ant-api03-" + _FRAG + _BODY[:20]),
        "vendor_gh": (SHAPE_KNOWN_PREFIX, "gh" + "p_" + _FRAG + _BODY[:20]),
        "vendor_aws": (SHAPE_KNOWN_PREFIX, "AK" + "IA" + "Q1W2E3R4T5Y6U7I8"),
        "webhook": (
            SHAPE_KNOWN_PREFIX,
            "https://hooks." + "slack.com/services/T00000000/B00000000/" + _FRAG + "xyz",
        ),
        "private_key": (
            SHAPE_PRIVATE_KEY,
            "-----" + "BEGIN RSA PRIVATE KEY-----\n" + _FRAG + "\n-----" + "END RSA PRIVATE KEY-----",
        ),
        "jwt": (
            SHAPE_JWT,
            "ey" + "JhbGciOiJIUzI1NiJ9." + "ey" + "JzdWIiOiIxMjM0In0." + _FRAG + "sig999",
        ),
        "bearer": (SHAPE_BEARER_AUTH, "Authorization: Bearer " + _FRAG + "tokval"),
        "url_pw": (
            SHAPE_URL_PASSWORD,
            "postgres://svcbot:" + _FRAG + "pw@db.example.invalid:5432/app",
        ),
        "assignment": (SHAPE_CREDENTIAL_ASSIGNMENT, "WIDGET_API_KEY=" + _FRAG + "assign"),
    }


def _high_entropy_token() -> str:
    return "Zk3vQ9xL" + "2mN7bT5c" + "R8wY1pH6" + "dF4gJ0sA" + "3eU7iO9q"


def _make_belief(
    bid: str,
    content: str,
    *,
    lock_level: str = LOCK_NONE,
    origin: str = ORIGIN_USER_STATED,
) -> Belief:
    return Belief(
        id=bid,
        content=content,
        content_hash=hashlib.sha256(content.encode("utf-8")).hexdigest(),
        alpha=9.0 if lock_level == LOCK_USER else 3.0,
        beta=0.5 if lock_level == LOCK_USER else 1.0,
        type=BELIEF_FACTUAL,
        lock_level=lock_level,
        locked_at="2026-11-20T00:00:00Z" if lock_level == LOCK_USER else None,
        created_at="2026-11-20T00:00:00Z",
        last_retrieved_at=None,
        origin=origin,
    )


def _setup_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    repo_db = tmp_path / "repo" / ".git" / "aelfrice" / "memory.db"
    user_db = tmp_path / "home" / ".aelfrice" / "user" / "memory.db"
    repo_db.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("AELFRICE_DB", str(repo_db))
    monkeypatch.setenv("AELFRICE_USER_DB", str(user_db))
    monkeypatch.setenv("AELFRICE_NO_AUTO_INSTALL", "1")
    monkeypatch.setenv("AELF_NO_UPDATE_CHECK", "1")
    return repo_db, user_db


@pytest.mark.timeout(60)
def test_scrub_dry_run_vs_apply_and_byte_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_db, _ = _setup_env(tmp_path, monkeypatch)
    secrets = _planted_secrets()
    store_dir = repo_db.parent
    store = MemoryStore(str(repo_db))
    try:
        # 1. Beliefs holding different credential shapes + planted negatives.
        clean_inp = DerivationInput(
            raw_text="Use `a == b` and `sk-learn` for widget scoring.",
            source_kind=INGEST_SOURCE_TRANSCRIPT,
            source_path="turns.jsonl",
            raw_meta={"role": "user"},
            session_id="sess-1",
            ts="2026-11-20T01:01:00Z",
        )
        clean_b = derive(clean_inp).belief
        assert clean_b is not None
        neg_b1 = _make_belief("b-neg-000002", "Set API_KEY=${MY_API_KEY} or Authorization: Bearer <your-token>.")
        neg_b2 = _make_belief("b-neg-000003", "Digest 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef stays.")
        store.insert_belief(clean_b)
        store.insert_belief(neg_b1)
        store.insert_belief(neg_b2)

        belief_secret_ids: list[str] = []
        for idx, (name, (_, secret_text)) in enumerate(secrets.items()):
            bid = f"b-sec-{idx:06d}"
            belief_secret_ids.append(bid)
            b = _make_belief(bid, f"Secret {name}: {secret_text}")
            store.insert_belief(b)
            store._conn.execute(  # noqa: SLF001
                "INSERT OR IGNORE INTO belief_entities "
                "(belief_id, entity_lower, entity_raw, kind, span_start, span_end) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (bid, secret_text.lower(), secret_text, "token", 10, 10 + len(secret_text)),
            )

        # 2. Edge anchor_text on a surviving edge between clean beliefs.
        store.insert_edge(Edge(
            src=clean_b.id,
            dst=neg_b1.id,
            type=EDGE_DERIVED_FROM,
            weight=1.0,
            anchor_text=f"prior context with {secrets['assignment'][1]}",
        ))

        # 3. ingest_log rows: one co-derived with clean_b (must redact in place & keep replay clean),
        #    and one orphan log row with raw_meta secret.
        store.record_ingest(
            log_id="01TESTLOGROW00000000000001",
            ts="2026-11-20T01:00:00Z",
            source_kind=INGEST_SOURCE_TRANSCRIPT,
            source_path="turns.jsonl",
            raw_text=f"Clean fact. Also {secrets['vendor_gh'][1]}",
            raw_meta={
                "role": "user",
                "derived_from": {"prior_text": secrets["bearer"][1]},
            },
            derived_belief_ids=[clean_b.id],
            derived_edge_ids=[],
            session_id="sess-1",
        )
        store._conn.execute(  # noqa: SLF001
            "UPDATE ingest_log SET derived_belief_ids = '[]' WHERE id = ?",
            ("01TESTLOGROW00000000000001",),
        )
        store.record_ingest(
            log_id="01TESTLOGROW00000000000002",
            ts="2026-11-20T01:01:00Z",
            source_kind=INGEST_SOURCE_TRANSCRIPT,
            source_path="turns.jsonl",
            raw_text=clean_b.content,
            raw_meta={"role": "user"},
            derived_belief_ids=[clean_b.id],
            derived_edge_ids=[],
            session_id="sess-1",
        )
        # Co-derived log row that derived both a clean belief and a secret belief:
        co_clean = _make_belief("b-coclean-01", "Always run unit tests on archon-ts.")
        store.insert_belief(co_clean)
        store.record_ingest(
            log_id="01TESTLOGROW00000000000003",
            ts="2026-11-20T01:02:00Z",
            source_kind=INGEST_SOURCE_TRANSCRIPT,
            source_path="turns.jsonl",
            raw_text=f"{co_clean.content} Key {secrets['vendor_aws'][1]}",
            raw_meta={"role": "user"},
            derived_belief_ids=[co_clean.id, belief_secret_ids[0]],
            derived_edge_ids=[],
            session_id="sess-1",
        )

        # 4. belief_documents.doc_uri (including PK collision case when two URLs redact identically).
        store.link_belief_to_document(
            belief_id=clean_b.id,
            doc_uri=secrets["url_pw"][1],
            anchor_type="manual",
            position_hint=None,
        )
        store.link_belief_to_document(
            belief_id=clean_b.id,
            doc_uri="postgres://svcbot:" + _FRAG + "other@db.example.invalid:5432/app",
            anchor_type="manual",
            position_hint=None,
        )

        # 5. onboard_rejections & onboard_sessions.
        store._conn.execute(  # noqa: SLF001
            "INSERT INTO onboard_rejections (belief_id, text, source, rejected_at) VALUES (?, ?, ?, ?)",
            ("rej-1", f"Skip {secrets['jwt'][1]}", f"doc:{secrets['url_pw'][1]}", "2026-11-20T00:00:00Z"),
        )
        store._conn.execute(  # noqa: SLF001
            "INSERT INTO onboard_sessions (session_id, repo_path, state, candidates_json, created_at, pairs_json) "
            "VALUES (?, ?, 'pending', ?, '2026-11-20T00:00:00Z', ?)",
            (
                "onb-1",
                "/tmp/repo",
                json.dumps([{"index": 0, "text": f"Candidate {secrets['private_key'][1]}"}]),
                json.dumps([{"a": "x", "b": f"Pair {secrets['webhook'][1]}"}]),
            ),
        )
        store._conn.commit()
        # Materialize .bm25f sidecar so we verify scrub removes it.
        bm25.BM25IndexCache(store).get()
        sidecar = bm25.sidecar_path_for(store)
        assert sidecar is not None and sidecar.is_file()
    finally:
        store.close()

    # 6. Companion JSONL files beside the store.
    turns = store_dir / "transcripts" / "turns.jsonl"
    turns.parent.mkdir(parents=True, exist_ok=True)
    turns.write_text(
        json.dumps({"role": "user", "text": f"Prompt with {secrets['vendor_sk'][1]}"}) + "\n"
        + json.dumps({"role": "user", "text": "Clean prompt stays verbatim."}) + "\n",
        encoding="utf-8",
    )
    arch = store_dir / "transcripts" / "archive" / "turns-20261120.jsonl"
    arch.parent.mkdir(parents=True, exist_ok=True)
    arch.write_text(
        json.dumps({"role": "user", "text": f"Archive {secrets['jwt'][1]}"}) + "\n",
        encoding="utf-8",
    )
    feed = store_dir / "feed.jsonl"
    feed.write_text(
        json.dumps({"event": "belief.locked", "preview": secrets["assignment"][1]}) + "\n",
        encoding="utf-8",
    )
    audit = store_dir / "hook_audit.jsonl"
    audit.write_text(
        json.dumps({"hook": "user_prompt_submit", "prompt": secrets["bearer"][1]}) + "\n",
        encoding="utf-8",
    )
    outcomes = store_dir / "command_outcomes.jsonl"
    outcomes.write_text(
        json.dumps({"cmd": "lock", "text": secrets["vendor_gh"][1]}) + "\n",
        encoding="utf-8",
    )

    # 7. Existing backup beside the store (must NOT be modified, must be reported).
    backup = store_dir / "memory.db.bak-20261120"
    backup_bytes = b"simulated-backup-content"
    backup.write_bytes(backup_bytes)

    db_snapshot = repo_db.read_bytes()
    turns_snapshot = turns.read_bytes()

    # Dry-run JSON.
    dry_out = io.StringIO()
    assert cli.main(["scrub", "--json"], dry_out) == 0
    dry_payload = json.loads(dry_out.getvalue())
    assert dry_payload["dry_run"] is True
    assert dry_payload["total_matches"] > 0
    assert repo_db.read_bytes() == db_snapshot
    assert turns.read_bytes() == turns_snapshot
    # No secret value, prefix fragment, or backup edit on dry-run.
    assert _FRAG not in dry_out.getvalue()
    assert "sk-" not in dry_out.getvalue()
    assert str(backup) in dry_payload["backups_found"]

    # Dry-run text also never prints secret values/prefixes and mentions backups + rotate.
    dry_txt = io.StringIO()
    assert cli.main(["scrub"], dry_txt) == 0
    assert _FRAG not in dry_txt.getvalue()
    assert "rotate" in dry_txt.getvalue().lower()
    assert str(backup) in dry_txt.getvalue()

    # Apply JSON: must report identical counts to dry-run!
    apply_out = io.StringIO()
    assert cli.main(["scrub", "--apply", "--json"], apply_out) == 0
    apply_payload = json.loads(apply_out.getvalue())
    assert apply_payload["dry_run"] is False
    assert apply_payload["by_shape"] == dry_payload["by_shape"]
    assert apply_payload["by_target"] == dry_payload["by_target"]
    assert apply_payload["total_matches"] == dry_payload["total_matches"]
    assert apply_payload["matched_beliefs"] == dry_payload["matched_beliefs"]
    assert _FRAG not in apply_out.getvalue()

    # Verify backup untouched and no new backup created.
    assert backup.read_bytes() == backup_bytes
    assert [p for p in store_dir.glob("memory.db*bak*")] == [backup]
    assert not sidecar.exists()

    # Byte-level verification: ZERO planted secret tokens in DB, WAL, or companion JSONLs.
    raw_store_bytes = repo_db.read_bytes()
    wal = store_dir / "memory.db-wal"
    if wal.exists():
        raw_store_bytes += wal.read_bytes()
    assert _FRAG.encode("utf-8") not in raw_store_bytes
    assert b"Q1W2E3R4T5Y6U7I8" not in raw_store_bytes
    for companion in (turns, arch, feed, audit, outcomes):
        text = companion.read_text(encoding="utf-8")
        assert _FRAG not in text
        assert "[REDACTED]" in text
    assert "Clean prompt stays verbatim." in turns.read_text(encoding="utf-8")

    # Negatives survived in beliefs, and store passes auditor + replay + second scrub.
    check_store = MemoryStore(str(repo_db), read_only=True)
    try:
        assert check_store.get_belief(clean_b.id) is not None
        assert check_store.get_belief(neg_b1.id) is not None
        assert check_store.get_belief(neg_b2.id) is not None
        assert check_store.get_belief(co_clean.id) is not None
        rep = auditor.audit(check_store)
        assert not rep.failed, rep
        eq = replay.replay_full_equality(check_store)
        assert not eq.has_drift, eq
    finally:
        check_store.close()

    rescan_out = io.StringIO()
    assert cli.main(["scrub", "--json"], rescan_out) == 0
    assert json.loads(rescan_out.getvalue())["total_matches"] == 0


@pytest.mark.timeout(60)
def test_scrub_high_entropy_is_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_db, _ = _setup_env(tmp_path, monkeypatch)
    tok = _high_entropy_token()
    store = MemoryStore(str(repo_db))
    try:
        store.insert_belief(_make_belief("b-hi-01", f"Use identifier {tok} in deployment."))
    finally:
        store.close()

    default_out = io.StringIO()
    assert cli.main(["scrub", "--json"], default_out) == 0
    assert json.loads(default_out.getvalue())["total_matches"] == 0

    opt_in_out = io.StringIO()
    assert cli.main(["scrub", "--high-entropy", "--json"], opt_in_out) == 0
    payload = json.loads(opt_in_out.getvalue())
    assert payload["matched_beliefs"] == 1
    assert payload["by_shape"] == {SHAPE_HIGH_ENTROPY: 2}
    assert tok not in opt_in_out.getvalue()

    assert cli.main(["scrub", "--high-entropy", "--apply"], io.StringIO()) == 0
    assert tok.encode("utf-8") not in repo_db.read_bytes()


@pytest.mark.timeout(60)
def test_scrub_locked_belief_requires_force_and_supports_user_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    repo_db, user_db = _setup_env(tmp_path, monkeypatch)
    user_db.parent.mkdir(parents=True, exist_ok=True)
    secret = "sk" + "-proj-" + _FRAG + _BODY[:20]

    ustore = MemoryStore(str(user_db))
    try:
        ustore.insert_belief(_make_belief("b-user-lock", f"Use {secret}", lock_level=LOCK_USER))
    finally:
        ustore.close()
    assert not repo_db.exists()

    # Apply without --force refuses before mutating and never creates repo_db.
    rc = cli.main(["scrub", "--user", "--apply"], io.StringIO())
    assert rc == 1
    assert "--force" in capsys.readouterr().err
    assert not repo_db.exists()
    assert _FRAG.encode("utf-8") in user_db.read_bytes()

    # Apply with --force removes it from user store.
    assert cli.main(["scrub", "--user", "--apply", "--force"], io.StringIO()) == 0
    assert _FRAG.encode("utf-8") not in user_db.read_bytes()


@pytest.mark.timeout(60)
def test_scrub_refuses_while_another_process_holds_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    repo_db, _ = _setup_env(tmp_path, monkeypatch)
    store = MemoryStore(str(repo_db))
    try:
        store.insert_belief(_make_belief("b-busy-1", "Set MY_SECRET=" + _FRAG + "busy"))
    finally:
        store.close()

    # Hold an exclusive SQLite lock from a separate connection while running `aelf scrub`.
    holder = sqlite3.connect(str(repo_db), isolation_level=None)
    holder.execute("BEGIN EXCLUSIVE")
    try:
        assert cli.main(["scrub"], io.StringIO()) == 1
        assert "another process holds the store" in capsys.readouterr().err
        assert cli.main(["scrub", "--apply"], io.StringIO()) == 1
        assert "another process holds the store" in capsys.readouterr().err
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    # Original secret stays intact since both refused.
    assert (_FRAG + "busy").encode("utf-8") in repo_db.read_bytes()
