"""Compaction context restore order: locked rules first, then core beliefs (#2039)."""
from __future__ import annotations

import io
import json
import os
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from aelfrice.core_gate import (
    CLASSIFIER_VERSION,
    LABEL_NOT_A_CLAIM,
    LABEL_SELF_CONTAINED,
)
from aelfrice.hook import (
    CORE_CLOSE_TAG,
    CORE_OPEN_TAG,
    HOOK_PAYLOAD_CHAR_LIMIT,
    SESSION_START_CLOSE_TAG,
    SESSION_START_OPEN_TAG,
    _audit_path_for_db,  # pyright: ignore[reportPrivateUsage]
    read_hook_audit,
    session_start,
)
from aelfrice.injection_ledger import LEDGER_FILENAME
from aelfrice.models import (
    BELIEF_FACTUAL,
    LOCK_NONE,
    LOCK_USER,
    ORIGIN_AGENT_INFERRED,
    Belief,
)
from aelfrice.store import MemoryStore
from tests.core_evidence import record_core_evidence_for_store

pytestmark = pytest.mark.timeout(120)

_SCRIPTS_DIR = Path(sys.executable).parent
_CMD_TIMEOUT = 60


def _script(name: str) -> str:
    for suffix in ("", ".exe", ".cmd", ".bat"):
        candidate = _SCRIPTS_DIR / f"{name}{suffix}"
        if candidate.exists():
            return str(candidate)
    raise RuntimeError(f"console script {name} is not installed in {_SCRIPTS_DIR}")


def _subproc_env(tmp_path: Path) -> dict[str, str]:
    root = tmp_path / "env"
    (root / "home").mkdir(parents=True)
    env = dict(os.environ)
    env.pop("ANTHROPIC_API_KEY", None)
    env.update(
        HOME=str(root / "home"),
        AELFRICE_DB=str(root / "memory.db"),
        AELFRICE_USER_DB=str(root / "user" / "memory.db"),
        AELFRICE_TRANSCRIPTS_DIR=str(root / "transcripts"),
        AELFRICE_CORE_GATE_BACKGROUND="0",
        AELF_NO_SIDECAR_WARM="1",
        AELFRICE_WONDER_AUTOGC="0",
    )
    return env


def _run_cmd(
    env: dict[str, str],
    *argv: str,
    stdin: str | None = None,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [_script(argv[0]), *argv[1:]],
        env=env,
        input=stdin,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=_CMD_TIMEOUT,
        cwd=env["HOME"],
        check=False,
    )
    assert proc.returncode == 0, f"{argv!r} failed ({proc.returncode}): {proc.stderr}"
    return proc


def _mk(
    bid: str,
    content: str,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
    locked: bool = False,
) -> Belief:
    return Belief(
        id=bid,
        content=content,
        content_hash=f"h_{bid}",
        alpha=alpha,
        beta=beta,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_USER if locked else LOCK_NONE,
        locked_at="2026-10-01T00:00:00Z" if locked else None,
        created_at="2026-10-01T00:00:00Z",
        last_retrieved_at=None,
        origin=ORIGIN_AGENT_INFERRED,
    )


def _seed(db: Path, beliefs: list[Belief]) -> None:
    store = MemoryStore(str(db))
    try:
        for b in beliefs:
            store.insert_belief(b)
        record_core_evidence_for_store(store)
    finally:
        store.close()


def _fire_hook(
    tmp_path: Path,
    db: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    source: str | None,
    session_id: str = "s-2039",
    cwd: Path | None = None,
) -> tuple[str, str]:
    monkeypatch.setenv("AELFRICE_DB", str(db))
    monkeypatch.setenv("AELFRICE_USER_DB", str(tmp_path / "user" / "memory.db"))
    monkeypatch.setenv("AELF_NO_SIDECAR_WARM", "1")
    monkeypatch.setenv("AELFRICE_WONDER_AUTOGC", "0")
    payload: dict[str, object] = {
        "session_id": session_id,
        "transcript_path": "/dev/null",
        "cwd": str(cwd or tmp_path),
        "hook_event_name": "SessionStart",
    }
    if source is not None:
        payload["source"] = source
    sout, serr = io.StringIO(), io.StringIO()
    rc = session_start(stdin=io.StringIO(json.dumps(payload)), stdout=sout, stderr=serr)
    assert rc == 0
    assert "Traceback" not in serr.getvalue(), serr.getvalue()
    return sout.getvalue(), serr.getvalue()


def test_two_compactions_in_one_session_emit_locks_then_core_by_subprocess(
    tmp_path: Path,
) -> None:
    """Subprocess end-to-end: two compactions in one session both restore
    locked rules first, then core beliefs unrelated to the logged turns,
    followed by the rebuild block."""
    env = _subproc_env(tmp_path)
    rule = "Always run schema checks before deploying."
    _run_cmd(env, "aelf", "lock", rule)

    core = "The staging database snapshot refreshes at midnight UTC."
    weak = "Temporary scratch notes from an unrelated run."
    turns_file = tmp_path / "ingest.jsonl"
    turns_file.write_text(
        "\n".join(
            json.dumps({
                "role": role,
                "text": text,
                "session_id": "seed",
                "ts": "2026-01-01T00:00:00Z",
            })
            for role, text in (("user", core), ("assistant", weak))
        )
        + "\n",
        encoding="utf-8",
    )
    _run_cmd(env, "aelf", "ingest-transcript", str(turns_file))

    conn = sqlite3.connect(f"file:{env['AELFRICE_DB']}?mode=ro", uri=True)
    try:
        ((core_id,),) = conn.execute(
            "SELECT id FROM beliefs WHERE content = ?", (core,),
        ).fetchall()
    finally:
        conn.close()
    _run_cmd(env, "aelf", "confirm", str(core_id))
    _run_cmd(env, "aelf", "confirm", str(core_id))

    session = "sess-two-compactions"
    outputs: list[str] = []
    for batch in (
        ("Check the worker queue metrics.", "Trim stale build artifacts."),
        ("Verify release checksums after tagging.",),
    ):
        for prompt in batch:
            _run_cmd(
                env,
                "aelf-transcript-logger",
                stdin=json.dumps({
                    "hook_event_name": "UserPromptSubmit",
                    "session_id": session,
                    "prompt": prompt,
                    "cwd": env["HOME"],
                }),
            )
        out = _run_cmd(
            env,
            "aelf-session-start-hook",
            stdin=json.dumps({
                "hook_event_name": "SessionStart",
                "session_id": session,
                "source": "compact",
                "cwd": env["HOME"],
            }),
        ).stdout
        outputs.append(out)

    for out in outputs:
        assert SESSION_START_OPEN_TAG in out
        assert SESSION_START_CLOSE_TAG in out
        assert CORE_OPEN_TAG in out
        assert CORE_CLOSE_TAG in out
        assert "<aelfrice-rebuild>" in out
        rule_pos = out.index(rule)
        core_tag_pos = out.index(CORE_OPEN_TAG)
        core_pos = out.index(core)
        baseline_end = out.index(SESSION_START_CLOSE_TAG)
        rebuild_pos = out.index("<aelfrice-rebuild>")
        assert rule_pos < core_tag_pos < core_pos < baseline_end < rebuild_pos
        assert weak not in out


@pytest.mark.parametrize("source", ["startup", "resume", None])
def test_non_compact_session_start_omits_compaction_core_tag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str | None,
) -> None:
    """Non-compact SessionStart emits locks then trusted memories without compaction's <core> tag."""
    db = tmp_path / "memory.db"
    _seed(db, [
        _mk("L000000000000001", "never bypass pre-commit checks", locked=True),
        _mk("C000000000000001", "core belief for compaction only", alpha=4.0, beta=1.0),
    ])
    out, _ = _fire_hook(tmp_path, db, monkeypatch, source=source)
    assert CORE_OPEN_TAG not in out
    assert "never bypass pre-commit checks" in out
    assert "core belief for compaction only" in out
    assert out.index("never bypass pre-commit checks") < out.index("core belief for compaction only")


def test_compaction_restores_locks_then_core_without_turns_or_in_manual_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every compaction restores locks then core even when the rebuilder does not run."""
    db = tmp_path / "memory.db"
    _seed(db, [
        _mk("L000000000000001", "lock rule one", locked=True),
        _mk("C000000000000001", "core belief one", alpha=4.0, beta=1.0),
    ])
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / ".aelfrice.toml").write_text(
        '[rebuilder]\ntrigger_mode = "manual"\n', encoding="utf-8",
    )

    out_empty_turns, _ = _fire_hook(tmp_path, db, monkeypatch, source="compact")
    out_manual, _ = _fire_hook(
        tmp_path, db, monkeypatch, source="compact", cwd=proj,
    )
    for out in (out_empty_turns, out_manual):
        assert "<aelfrice-rebuild>" not in out
        assert out.index("lock rule one") < out.index(CORE_OPEN_TAG) < out.index("core belief one")


def test_compaction_without_locks_still_restores_core_beliefs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = tmp_path / "memory.db"
    _seed(db, [
        _mk("C000000000000001", "core belief without any lock", alpha=5.0, beta=1.0),
    ])
    out, _ = _fire_hook(tmp_path, db, monkeypatch, source="compact")
    assert SESSION_START_OPEN_TAG in out
    assert CORE_OPEN_TAG in out
    assert "core belief without any lock" in out


def test_compaction_ceiling_sheds_core_before_locks_and_updates_audit_and_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the ceiling binds, tail <core> entries drop first, locks stay,
    and both the epoch ledger and audit record exclude dropped core beliefs."""
    db = tmp_path / "memory.db"
    _seed(db, [
        _mk("L000000000000001", "keep locked rule " + "x" * 120, locked=True),
        _mk("C000000000000001", "top core " + "a" * 300, alpha=9.0, beta=1.0),
        _mk("C000000000000002", "mid core " + "b" * 300, alpha=6.0, beta=1.0),
        _mk("C000000000000003", "low core " + "c" * 300, alpha=4.0, beta=1.0),
    ])
    # Fit the framing header (~518 chars), lock (~182 chars), tags (~60 chars),
    # and top core entry (~366 chars) = ~1,126 chars, while pushing the second
    # core entry (~1,492 chars) over the 330-token (1,320-char) ceiling.
    monkeypatch.setenv("AELFRICE_HOOK_BLOCK_CEILING", "330")
    monkeypatch.setenv("AELFRICE_TURN_DIFFERENTIAL", "1")
    monkeypatch.setenv("AELFRICE_HOOK_AUDIT", "1")

    out, err = _fire_hook(tmp_path, db, monkeypatch, source="compact", session_id="s-ceil")
    assert "L000000000000001" in out
    assert "C000000000000001" in out
    assert "C000000000000003" not in out
    assert "dropped" in err

    shown_ids = set(re.findall(r'<belief\s+id="([^"]+)"', out))
    assert "L000000000000001" in shown_ids
    assert "C000000000000003" not in shown_ids

    ledger = json.loads((tmp_path / LEDGER_FILENAME).read_text(encoding="utf-8"))
    assert set(ledger["rendered"]) == shown_ids

    rows = read_hook_audit(_audit_path_for_db(db))
    assert len(rows) == 1
    row = rows[0]
    assert row["n_locked"] == 1
    assert row["n_beliefs"] == len(shown_ids)
    assert {b["id"] for b in row["beliefs"]} == shown_ids  # type: ignore[index,union-attr]


def test_compaction_core_respects_admission_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#1638 core admission gate applies to the compaction <core> lane."""
    if CLASSIFIER_VERSION is None:
        pytest.skip("classifier source unavailable")
    db = tmp_path / "memory.db"
    keep = _mk("C000000000000001", "admitted core claim", alpha=5.0, beta=1.0)
    drop = _mk("C000000000000002", "rejected not-a-claim", alpha=5.0, beta=1.0)
    store = MemoryStore(str(db))
    try:
        store.insert_belief(keep)
        store.insert_belief(drop)
        store.put_core_gate_labels(
            {
                keep.content_hash: LABEL_SELF_CONTAINED,
                drop.content_hash: LABEL_NOT_A_CLAIM,
            },
            classifier_version=CLASSIFIER_VERSION,
            batch_id=None,
            labeled_at="2026-10-01T00:00:00Z",
        )
        record_core_evidence_for_store(store)
    finally:
        store.close()

    out, _ = _fire_hook(tmp_path, db, monkeypatch, source="compact")
    assert "admitted core claim" in out
    assert "rejected not-a-claim" not in out


def test_compaction_payload_limit_sheds_core_before_locks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under the 9,500-char payload limit (even well below the 6,000-token
    ceiling), `<core>` entries shed tail-first while all fitting locks stay."""
    db = tmp_path / "memory.db"
    beliefs = [
        _mk(f"L{i:015d}", f"lock {i} " + "x" * 280, locked=True)
        for i in range(20)
    ] + [
        _mk(f"C{i:015d}", f"core {i} " + "y" * 350, alpha=float(20 - i), beta=1.0)
        for i in range(10)
    ]
    _seed(db, beliefs)
    monkeypatch.setenv("AELFRICE_TURN_DIFFERENTIAL", "1")
    monkeypatch.setenv("AELFRICE_HOOK_AUDIT", "1")

    out, err = _fire_hook(tmp_path, db, monkeypatch, source="compact", session_id="s-room")
    assert len(out) <= HOOK_PAYLOAD_CHAR_LIMIT
    assert "dropped" in err
    shown_ids = set(re.findall(r'<belief\s+id="([^"]+)"', out))
    for i in range(20):
        assert f"L{i:015d}" in shown_ids
    kept_cores = [
        f"C{i:015d}" for i in range(10) if f"C{i:015d}" in shown_ids
    ]
    assert len(kept_cores) > 1
    assert kept_cores == [f"C{i:015d}" for i in range(len(kept_cores))]
    assert "C000000000000009" not in shown_ids
    ledger = json.loads((tmp_path / LEDGER_FILENAME).read_text(encoding="utf-8"))
    assert set(ledger["rendered"]) == shown_ids
    rows = read_hook_audit(_audit_path_for_db(db))
    assert len(rows) == 1
    assert rows[0]["n_locked"] == 20
    assert rows[0]["n_beliefs"] == len(shown_ids)
    assert {b["id"] for b in rows[0]["beliefs"]} == shown_ids  # type: ignore[index,union-attr]


def test_compaction_rebuild_uses_remaining_room_after_locks_and_core(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`<aelfrice-baseline>` (locks then `<core>`) stays whole and `<aelfrice-rebuild>`
    trims to fit the remaining character room under HOOK_PAYLOAD_CHAR_LIMIT."""
    from aelfrice import hook

    db = tmp_path / "memory.db"
    _seed(db, [
        _mk("L000000000000001", "keep locked rule " + "l" * 200, locked=True),
        *[
            _mk(f"C{i:015d}", f"core {i} " + "c" * 350, alpha=float(10 - i), beta=1.0)
            for i in range(8)
        ],
    ])
    elements = "".join(
        f'<belief id="R{i:031d}" lock="none">{"r" * 350}</belief>\n'
        for i in range(30)
    )
    rebuild = f"<aelfrice-rebuild>\n{elements}</aelfrice-rebuild>"
    monkeypatch.setattr(hook, "_build_rebuild_block_from_payload", lambda _p: rebuild)

    out, _ = _fire_hook(tmp_path, db, monkeypatch, source="compact")
    assert len(out) <= HOOK_PAYLOAD_CHAR_LIMIT
    assert "L000000000000001" in out
    assert "C000000000000007" in out
    assert "<aelfrice-rebuild>" in out
    assert "</aelfrice-rebuild>" in out
    assert '<belief id="R0' in out
    assert out.index("L000000000000001") < out.index(CORE_OPEN_TAG) < out.index("<aelfrice-rebuild>")

