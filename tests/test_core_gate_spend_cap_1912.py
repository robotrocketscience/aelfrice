"""Per-session and per-day spend/run caps for background core-gate labeling (#1912)."""
from __future__ import annotations

import io
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

import aelfrice.core_gate_background as bg
import aelfrice.hook as hook
from aelfrice import cli
from aelfrice.core_gate import CLASSIFIER_VERSION
from aelfrice.doctor import core_gate_spend_status, format_core_gate_spend
from aelfrice.models import (
    BELIEF_FACTUAL,
    LOCK_NONE,
    ORIGIN_USER_TRANSCRIPT,
    Belief,
    CoreGateBatchItem,
)
from aelfrice.store import MemoryStore
from tests.core_evidence import record_core_evidence

pytestmark = pytest.mark.timeout(60)

SESSION = "widgetsession-cap"
OTHER_SESSION = "widgetsession-other"
CLAUDE = "/opt/widget/bin/claude"


@pytest.fixture
def db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "memory.db"
    monkeypatch.setenv("AELFRICE_DB", str(path))
    monkeypatch.setenv("AELFRICE_USER_DB", str(tmp_path / "user" / "memory.db"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AELF_NO_UPDATE_CHECK", "1")
    monkeypatch.setenv("AELFRICE_NO_AUTO_INSTALL", "1")
    monkeypatch.delenv(hook.CORE_GATE_SESSION_END_ENV, raising=False)
    monkeypatch.delenv(bg.BACKGROUND_ENV, raising=False)
    for var in (
        bg.MAX_SESSION_USD_ENV,
        bg.MAX_DAILY_USD_ENV,
        bg.MAX_SESSION_RUNS_ENV,
        bg.MAX_DAILY_RUNS_ENV,
    ):
        monkeypatch.delenv(var, raising=False)
    return path


@pytest.fixture
def spawned(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str, str]]:
    calls: list[tuple[str, str, str]] = []
    monkeypatch.setattr(bg, "find_claude", lambda: CLAUDE)

    def fake_spawn(batch_id: str, *, db_path: str, claude: str) -> bool:
        calls.append((batch_id, db_path, claude))
        return True

    monkeypatch.setattr(bg, "spawn", fake_spawn)
    return calls


def _belief(bid: str, session_id: str = SESSION) -> Belief:
    return Belief(
        id=bid,
        content=f"The widgetcap {bid} setting is stable.",
        content_hash=f"hash-{bid}",
        alpha=3.0,
        beta=1.0,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_NONE,
        locked_at=None,
        created_at="2026-10-01T00:00:00Z",
        last_retrieved_at=None,
        session_id=session_id,
        origin=ORIGIN_USER_TRANSCRIPT,
    )


def _seed(db: Path, beliefs: list[Belief]) -> None:
    store = MemoryStore(str(db))
    try:
        for b in beliefs:
            store.insert_belief(b)
            record_core_evidence(store, b.id)
    finally:
        store.close()


def _stop(
    tmp_path: Path,
    *,
    session_id: str = SESSION,
    env: dict[str, str] | None = None,
) -> tuple[str, str]:
    payload = {"session_id": session_id, "cwd": str(tmp_path)}
    out, err = io.StringIO(), io.StringIO()
    rc = hook.stop(
        stdin=io.StringIO(json.dumps(payload)),
        stdout=out,
        stderr=err,
        env=env if env is not None else {},
    )
    assert rc == 0
    return out.getvalue(), err.getvalue()


def _batches(db: Path) -> list[str]:
    if not db.exists():
        return []
    conn = sqlite3.connect(str(db))
    try:
        return [
            r[0]
            for r in conn.execute("SELECT batch_id FROM core_gate_batches").fetchall()
        ]
    finally:
        conn.close()


def _write_log(db: Path, entries: list[dict[str, Any] | str]) -> Path:
    log_path = db.parent / bg.LOG_FILENAME
    lines = [
        e if isinstance(e, str) else json.dumps(e)
        for e in entries
    ]
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return log_path


def _today_ts(hour: int = 12) -> str:
    now = datetime.now(UTC)
    return now.replace(hour=hour, minute=0, second=0, microsecond=0).isoformat()


# --- config & precedence ----------------------------------------------------


def test_load_spend_caps_defaults_toml_and_env_precedence(tmp_path: Path) -> None:
    """Killed by: wrong defaults, ignoring TOML keys, or env not overriding TOML."""
    err = io.StringIO()
    assert bg.load_spend_caps(env={}, start=tmp_path, stderr=err) == bg.CoreGateSpendCaps(
        max_session_usd=0.50,
        max_daily_usd=2.00,
        max_session_runs=10,
        max_daily_runs=50,
    )
    assert err.getvalue() == ""

    (tmp_path / ".aelfrice.toml").write_text(
        "[core_gate]\n"
        "max_session_usd = 0.25\n"
        "max_daily_usd = 1.5\n"
        "max_session_runs = 4\n"
        "max_daily_runs = 12\n",
        encoding="utf-8",
    )
    assert bg.load_spend_caps(env={}, start=tmp_path, stderr=err) == bg.CoreGateSpendCaps(
        max_session_usd=0.25,
        max_daily_usd=1.5,
        max_session_runs=4,
        max_daily_runs=12,
    )

    env = {
        bg.MAX_SESSION_USD_ENV: "0.75",
        bg.MAX_DAILY_USD_ENV: "3.00",
        bg.MAX_SESSION_RUNS_ENV: "7",
        bg.MAX_DAILY_RUNS_ENV: "20",
    }
    assert bg.load_spend_caps(env=env, start=tmp_path, stderr=err) == bg.CoreGateSpendCaps(
        max_session_usd=0.75,
        max_daily_usd=3.00,
        max_session_runs=7,
        max_daily_runs=20,
    )


@pytest.mark.parametrize(
    ("toml_body", "env"),
    [
        (
            "[core_gate]\nmax_session_usd = true\nmax_daily_runs = -1\n",
            {},
        ),
        (
            "[core_gate]\nmax_session_usd = nan\nmax_session_runs = 1.5\n",
            {},
        ),
        (
            "",
            {
                bg.MAX_SESSION_USD_ENV: "nan",
                bg.MAX_DAILY_USD_ENV: "-0.5",
                bg.MAX_SESSION_RUNS_ENV: "1.5",
                bg.MAX_DAILY_RUNS_ENV: "abc",
            },
        ),
    ],
)
def test_invalid_cap_values_warn_and_fall_back_to_defaults(
    tmp_path: Path, toml_body: str, env: dict[str, str],
) -> None:
    """Killed by: accepting bools, negatives, NaN, or non-ints as valid caps."""
    if toml_body:
        (tmp_path / ".aelfrice.toml").write_text(toml_body, encoding="utf-8")
    err = io.StringIO()
    caps = bg.load_spend_caps(env=env, start=tmp_path, stderr=err)
    assert caps == bg.CoreGateSpendCaps()
    assert "ignoring" in err.getvalue()


# --- hook-side cap enforcement ----------------------------------------------


def test_session_usd_cap_skips_spawn_and_leaves_candidates_unclaimed(
    db: Path, tmp_path: Path, spawned: list[tuple[str, str, str]],
) -> None:
    """Killed by: dropping check_spend_cap in _core_gate_label_in_background."""
    _seed(db, [_belief("w1")])
    # Include IEEE 754 sum 0.07 + 0.02 + 0.01 = 0.09999999999999999 >= 0.10.
    _write_log(
        db,
        [
            {"ts": _today_ts(10), "session_id": SESSION, "outcome": "accepted", "cost_usd": 0.07},
            {"ts": _today_ts(11), "session_id": SESSION, "outcome": "accepted", "cost_usd": 0.02},
            {"ts": _today_ts(12), "session_id": SESSION, "outcome": "accepted", "cost_usd": 0.01},
        ],
    )
    out, err = _stop(tmp_path, env={bg.MAX_SESSION_USD_ENV: "0.10"})
    assert out == ""
    assert spawned == []
    assert _batches(db) == []
    assert "session spend cap reached" in err

    # Another session under the daily cap can still spawn.
    _seed(db, [_belief("w2", session_id=OTHER_SESSION)])
    out2, err2 = _stop(
        tmp_path, session_id=OTHER_SESSION, env={bg.MAX_SESSION_USD_ENV: "0.10"},
    )
    assert out2 == ""
    assert err2 == ""
    assert len(spawned) == 1


def test_session_run_cap_counts_failed_runs_and_ignores_non_cli_outcomes(
    db: Path, tmp_path: Path, spawned: list[tuple[str, str, str]],
) -> None:
    """Killed by: counting only accepted/costed runs, or counting spawn_failed as a run."""
    _seed(db, [_belief("w1")])
    non_runs = [
        {"ts": _today_ts(8), "session_id": SESSION, "outcome": o}
        for o in (
            bg.OUTCOME_SPAWN_FAILED,
            bg.OUTCOME_NO_BATCH,
            bg.OUTCOME_NOT_OPEN,
            bg.OUTCOME_STALE_VERSION,
            bg.OUTCOME_STALE_BELIEF,
            bg.OUTCOME_CAP_REACHED,
            bg.OUTCOME_LOG_ERROR,
        )
    ]
    _write_log(
        db,
        [
            *non_runs,
            {"ts": _today_ts(9), "session_id": SESSION, "outcome": bg.OUTCOME_RUN_FAILED},
        ],
    )
    # Only 1 CLI run recorded; cap of 2 allows spawning.
    _, err1 = _stop(tmp_path, env={bg.MAX_SESSION_RUNS_ENV: "2"})
    assert err1 == ""
    assert len(spawned) == 1

    # Add second CLI run (also without cost_usd) -> cap of 2 now blocks.
    _seed(db, [_belief("w2")])
    _write_log(
        db,
        [
            *non_runs,
            {"ts": _today_ts(9), "session_id": SESSION, "outcome": bg.OUTCOME_RUN_FAILED},
            {"ts": _today_ts(10), "session_id": SESSION, "outcome": bg.OUTCOME_BAD_REPLY},
        ],
    )
    _, err2 = _stop(tmp_path, env={bg.MAX_SESSION_RUNS_ENV: "2"})
    assert len(spawned) == 1
    assert "session run cap reached (2 >= 2)" in err2


def test_daily_usd_and_run_caps_aggregate_across_sessions_and_roll_over_utc_day(
    db: Path, tmp_path: Path, spawned: list[tuple[str, str, str]],
) -> None:
    """Killed by: ignoring daily caps, scoping daily totals to one session, or ignoring ts date."""
    yesterday = "2020-01-01T23:59:59+00:00"
    _seed(db, [_belief("w1")])
    # Yesterday's spend does not count toward today's daily cap.
    _write_log(
        db,
        [
            {"ts": yesterday, "session_id": OTHER_SESSION, "outcome": "accepted", "cost_usd": 5.00},
            {"ts": _today_ts(9), "session_id": OTHER_SESSION, "outcome": "accepted", "cost_usd": 0.10},
        ],
    )
    _, err_ok = _stop(tmp_path, env={bg.MAX_DAILY_USD_ENV: "0.20"})
    assert err_ok == ""
    assert len(spawned) == 1

    # Another 0.10 today from a third session pushes today to 0.20 -> blocks SESSION.
    _seed(db, [_belief("w2")])
    _write_log(
        db,
        [
            {"ts": yesterday, "session_id": OTHER_SESSION, "outcome": "accepted", "cost_usd": 5.00},
            {"ts": _today_ts(9), "session_id": OTHER_SESSION, "outcome": "accepted", "cost_usd": 0.10},
            {"ts": _today_ts(10), "session_id": "s3", "outcome": "accepted", "cost_usd": 0.10},
        ],
    )
    _, err_usd = _stop(tmp_path, env={bg.MAX_DAILY_USD_ENV: "0.20"})
    assert len(spawned) == 1
    assert "daily spend cap reached" in err_usd

    # Daily run cap blocks across sessions too.
    _, err_runs = _stop(tmp_path, env={bg.MAX_DAILY_RUNS_ENV: "2"})
    assert len(spawned) == 1
    assert "daily run cap reached (2 >= 2)" in err_runs


def test_zero_cap_blocks_even_without_log_file(
    db: Path, tmp_path: Path, spawned: list[tuple[str, str, str]],
) -> None:
    """Killed by: skipping cap checks when core_gate_background.jsonl is absent."""
    _seed(db, [_belief("w1")])
    _, err = _stop(tmp_path, env={bg.MAX_SESSION_USD_ENV: "0"})
    assert spawned == []
    assert _batches(db) == []
    assert "session spend cap reached" in err


def test_legacy_log_entries_without_session_id_resolve_via_store_batches(
    db: Path, tmp_path: Path, spawned: list[tuple[str, str, str]],
) -> None:
    """Killed by: ignoring batch_id -> session_id lookup for pre-#1912 log lines."""
    _seed(db, [_belief("w1"), _belief("w2")])
    store = MemoryStore(str(db))
    try:
        old_bid = store.create_core_gate_batch(
            [CoreGateBatchItem(index=0, belief_id="w1", content_hash="hash-w1")],
            classifier_version=str(CLASSIFIER_VERSION),
            origin="session_end",
            session_id=SESSION,
            created_at="2026-10-01T00:00:00Z",
        )
    finally:
        store.close()
    _write_log(
        db,
        [{"ts": _today_ts(10), "batch_id": old_bid, "outcome": "accepted", "cost_usd": 0.50}],
    )
    _, err = _stop(tmp_path)
    assert spawned == []
    assert "session spend cap reached" in err


def test_window_rollover_resets_daily_totals_at_utc_midnight(db: Path) -> None:
    """Killed by: counting entries across UTC date boundaries in daily totals."""
    _write_log(
        db,
        [
            {"ts": "2026-10-01T23:59:59+00:00", "session_id": SESSION, "cost_usd": 0.40},
            {"ts": "2026-10-02T00:00:00+00:00", "session_id": SESSION, "cost_usd": 0.05},
        ],
    )
    summary = bg.summarize_spend(
        str(db),
        session_id=SESSION,
        now=datetime(2026, 10, 2, 1, 0, tzinfo=UTC),
    )
    assert summary.today_utc == "2026-10-02"
    assert summary.daily_usd == 0.05
    assert summary.daily_runs == 1
    assert summary.session_usd == 0.45
    assert summary.session_runs == 2


# --- corrupt / unreadable log fail-closed -----------------------------------


@pytest.mark.parametrize(
    "bad_line",
    [
        "{not-json",
        "[1, 2, 3]",
        json.dumps({"outcome": "accepted", "cost_usd": 0.04}),  # missing ts
        json.dumps({"ts": "not-a-date", "cost_usd": 0.04}),
        json.dumps({"ts": _today_ts(), "cost_usd": -0.01}),
        json.dumps({"ts": _today_ts(), "cost_usd": "free"}),
        json.dumps({"ts": _today_ts(), "cost_usd": True}),
    ],
)
def test_malformed_log_line_fails_closed(
    db: Path, tmp_path: Path, spawned: list[tuple[str, str, str]], bad_line: str,
) -> None:
    """Killed by: failing open when core_gate_background.jsonl has corrupt lines."""
    _seed(db, [_belief("w1")])
    _write_log(db, [bad_line])
    _, err = _stop(tmp_path)
    assert spawned == []
    assert _batches(db) == []
    assert "malformed record(s)" in err


def test_unreadable_log_fails_closed(
    db: Path, tmp_path: Path, spawned: list[tuple[str, str, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Killed by: treating an unreadable existing log as zero spend."""
    _seed(db, [_belief("w1")])
    log_path = _write_log(db, [])

    def deny_read(self: Path) -> bytes:
        if self == log_path:
            raise PermissionError("denied")
        return b""

    monkeypatch.setattr(Path, "read_bytes", deny_read)
    _, err = _stop(tmp_path)
    assert spawned == []
    assert _batches(db) == []
    assert "cannot read" in err


# --- child-side enforcement & log session_id --------------------------------


def test_child_label_batch_refuses_when_cap_reached_or_log_corrupt_and_logs_session_id(
    db: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Killed by: child spawning claude without checking caps, or omitting session_id."""
    _seed(db, [_belief("w1"), _belief("w2")])
    store = MemoryStore(str(db))
    try:
        bid1 = store.create_core_gate_batch(
            [CoreGateBatchItem(index=0, belief_id="w1", content_hash="hash-w1")],
            classifier_version=str(CLASSIFIER_VERSION),
            origin="session_end",
            session_id=SESSION,
            created_at="2026-10-01T00:00:00Z",
        )
        bid2 = store.create_core_gate_batch(
            [CoreGateBatchItem(index=0, belief_id="w2", content_hash="hash-w2")],
            classifier_version=str(CLASSIFIER_VERSION),
            origin="session_end",
            session_id=SESSION,
            created_at="2026-10-01T00:01:00Z",
        )
    finally:
        store.close()

    called: list[list[str]] = []

    def fake_run(argv: list[str], **_kw: Any) -> Any:
        called.append(argv)
        import subprocess

        body = json.dumps([{"index": 0, "label": "A"}])
        return subprocess.CompletedProcess(
            argv, 0, json.dumps({"type": "result", "result": body, "total_cost_usd": 0.04}), "",
        )

    monkeypatch.setattr(bg, "run_bounded", fake_run)
    # First run succeeds and records session_id without belief text.
    assert bg.main([bid1, CLAUDE]) == 0
    assert len(called) == 1
    lines = (db.parent / bg.LOG_FILENAME).read_text(encoding="utf-8").splitlines()
    rec1 = json.loads(lines[0])
    assert rec1["session_id"] == SESSION
    assert rec1["cost_usd"] == 0.04
    assert "widgetcap" not in lines[0]

    # Second run sees session spend cap reached via env -> does NOT call fake_run.
    monkeypatch.setenv(bg.MAX_SESSION_USD_ENV, "0.04")
    store2 = MemoryStore(str(db))
    try:
        rec2 = bg.label_batch(store2, bid2, claude=CLAUDE, run=fake_run, env=None)
    finally:
        store2.close()
    assert len(called) == 1
    assert rec2["outcome"] == bg.OUTCOME_CAP_REACHED
    assert rec2["reason"] == "session_usd_cap"

    # Corrupt log yields OUTCOME_LOG_ERROR.
    _write_log(db, ["{bad"])
    store3 = MemoryStore(str(db))
    try:
        rec3 = bg.label_batch(store3, bid2, claude=CLAUDE, run=fake_run, env={})
    finally:
        store3.close()
    assert len(called) == 1
    assert rec3["outcome"] == bg.OUTCOME_LOG_ERROR
    assert rec3["reason"] == "log_malformed"


# --- doctor core-gate spend output ------------------------------------------


def test_doctor_core_gate_reports_spend_and_caps(db: Path, tmp_path: Path) -> None:
    """Killed by: omitting spend/cap lines from `aelf doctor core-gate`."""
    _seed(db, [_belief("w1")])
    _write_log(
        db,
        [
            {"ts": _today_ts(9), "session_id": OTHER_SESSION, "outcome": "accepted", "cost_usd": 0.04},
            {"ts": _today_ts(10), "session_id": SESSION, "outcome": "accepted", "cost_usd": 0.08},
        ],
    )
    out = io.StringIO()
    assert cli.main(["doctor", "core-gate"], out=out) == 0
    text = out.getvalue()
    assert "background labeling today" in text
    assert "$0.12 / $2.00 (2 / 50 runs)" in text
    assert f"background labeling latest session ({SESSION}): $0.08 / $0.50 (1 / 10 runs)" in text


def test_doctor_core_gate_reports_malformed_and_unreadable_logs(
    db: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Killed by: hiding malformed-line or unreadable-log state in doctor core-gate."""
    _seed(db, [_belief("w1")])
    log_path = _write_log(
        db,
        [
            {"ts": _today_ts(9), "session_id": SESSION, "outcome": "accepted", "cost_usd": 0.04},
            "{bad-json",
        ],
    )
    out = io.StringIO()
    assert cli.main(["doctor", "core-gate"], out=out) == 0
    assert "1 malformed line(s) in core_gate_background.jsonl; spawns paused" in out.getvalue()

    def deny_read(self: Path) -> bytes:
        if self == log_path:
            raise PermissionError("no read")
        return b""

    monkeypatch.setattr(Path, "read_bytes", deny_read)
    store = MemoryStore(str(db))
    try:
        decision = core_gate_spend_status(store, env={})
    finally:
        store.close()
    rendered = "\n".join(format_core_gate_spend(decision))
    assert "background labeling spend: unavailable" in rendered
    assert "spawns paused" in rendered
