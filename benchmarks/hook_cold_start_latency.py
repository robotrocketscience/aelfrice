#!/usr/bin/env python3
"""Cold-start latency benchmark for the ``UserPromptSubmit`` hook (#1934).

Each measurement spawns a **fresh Python subprocess** running ``python -m
aelfrice.hook`` against an isolated temporary directory and a synthetic
real-sized store (default 2,500 active beliefs with a warm ``.bm25f``
sidecar) or a SQLite-backed snapshot of ``--store``. Every fire sets
``AELF_NO_UPDATE_CHECK=1`` and ``AELF_NO_SIDECAR_WARM=1`` so detached
background processes do not distort subprocess timing or write outside
the scratch directory.

Measures four subprocess arms plus a cold-subprocess stage breakdown:
- ``bare_python``: interpreter startup baseline.
- ``bm25f_on_steady``: default BM25F path after session initialization.
- ``bm25f_off_steady``: FTS5 path (``AELFRICE_BM25F=0``).
- ``first_prompt``: first prompt of a fresh session (session-start core scan).
- ``stage_breakdown``: cold subprocess split into ``import_hook_ms``,
  ``retrieve_ms``, and ``outside_retrieve_ms`` for ``bm25f_on`` and ``bm25f_off``.

Usage:

    uv run python benchmarks/hook_cold_start_latency.py
    uv run python benchmarks/hook_cold_start_latency.py --beliefs 2500 --fires 25
    uv run python benchmarks/hook_cold_start_latency.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

from aelfrice.bm25 import BM25IndexCache
from aelfrice.lifecycle import ENV_DISABLE as UPDATE_CHECK_DISABLE_ENV
from aelfrice.models import (
    BELIEF_FACTUAL,
    CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
    LOCK_NONE,
    LOCK_USER,
    Belief,
)
from aelfrice.sidecar_warm import WARM_DISABLE_ENV
from aelfrice.store import MemoryStore

DEFAULT_BELIEF_COUNT: Final[int] = 2500
DEFAULT_FIRES: Final[int] = 20
DEFAULT_FIRST_PROMPT_FIRES: Final[int] = 5
DEFAULT_FIRE_TIMEOUT_S: Final[float] = 60.0

_TOPICS: Final[tuple[str, ...]] = (
    "quokka", "telemetry", "shard", "tenant", "grafana", "marmoset",
    "scheduler", "ingest", "pipeline", "buffer", "cache", "sqlite",
    "wal", "index", "retrieval", "budget",
)

_BENCH_QUERY: Final[str] = (
    "how does the quokka telemetry pipeline shard its tenant records"
)

_STAGE_PROBE_SCRIPT: Final[str] = """
import io, json, sys, time
payload = sys.argv[1]
t0 = time.perf_counter()
import aelfrice.hook as hook
t1 = time.perf_counter()
orig_retrieve = hook._retrieve
retrieve_s = [0.0]
def _timed_retrieve(*args, **kwargs):
    s = time.perf_counter()
    try:
        return orig_retrieve(*args, **kwargs)
    finally:
        retrieve_s[0] += time.perf_counter() - s
hook._retrieve = _timed_retrieve
t2 = time.perf_counter()
rc = hook.main(stdin=io.StringIO(payload), stdout=io.StringIO(), stderr=io.StringIO())
t3 = time.perf_counter()
if rc != 0:
    raise SystemExit(rc)
print(json.dumps({
    "import_hook_ms": round((t1 - t0) * 1000.0, 2),
    "retrieve_ms": round(retrieve_s[0] * 1000.0, 2),
    "outside_retrieve_ms": round(((t3 - t2) - retrieve_s[0]) * 1000.0, 2),
    "total_in_proc_ms": round((t3 - t0) * 1000.0, 2),
}))
""".strip()


@dataclass(frozen=True)
class ArmStats:
    """Summary latency statistics in milliseconds for one benchmark arm."""

    arm: str
    fires: int
    min_ms: float
    p50_ms: float
    p95_ms: float
    max_ms: float


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    n = len(sorted_vals)
    idx = min(n - 1, max(0, math.ceil(pct * n) - 1))
    return sorted_vals[idx]


def _summarize(arm: str, samples_ms: list[float]) -> ArmStats:
    if not samples_ms:
        raise ValueError(f"{arm} requires at least one measurement sample")
    ordered = sorted(samples_ms)
    return ArmStats(
        arm=arm,
        fires=len(ordered),
        min_ms=round(ordered[0], 2),
        p50_ms=round(statistics.median(ordered), 2),
        p95_ms=round(_percentile(ordered, 0.95), 2),
        max_ms=round(ordered[-1], 2),
    )


def seed_synthetic_store(db_path: Path, belief_count: int) -> None:
    """Create a deterministic synthetic store with a warm `.bm25f` sidecar."""
    if belief_count < 0:
        raise ValueError(f"belief_count must be >= 0; got {belief_count}")
    store = MemoryStore(str(db_path), read_only=False)
    try:
        with store.transaction():
            for i in range(belief_count):
                t1 = _TOPICS[i % len(_TOPICS)]
                t2 = _TOPICS[(i * 7 + 3) % len(_TOPICS)]
                is_locked = i < 5
                store.insert_belief(
                    Belief(
                        id=f"B_{i:05d}",
                        content=(
                            f"The {t1} subsystem routes {t2} records through "
                            f"partition {i % 17} with target {10 + (i % 50)} ms."
                        ),
                        content_hash=f"h_{i:05d}",
                        alpha=5.0 if i < 20 else 1.0,
                        beta=1.0,
                        type=BELIEF_FACTUAL,
                        lock_level=LOCK_USER if is_locked else LOCK_NONE,
                        locked_at="2026-08-01T00:00:00Z" if is_locked else None,
                        created_at="2026-08-01T00:00:00Z",
                        last_retrieved_at=None,
                    )
                )
                if 5 <= i < 15:
                    store.record_corroboration(
                        f"B_{i:05d}",
                        source_type=CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
                        session_id=f"seed-a-{i}",
                        ts="2026-08-01T00:00:00+00:00",
                    )
                    store.record_corroboration(
                        f"B_{i:05d}",
                        source_type=CORROBORATION_SOURCE_TRANSCRIPT_INGEST,
                        session_id=f"seed-b-{i}",
                        ts="2026-08-01T02:00:00+00:00",
                    )
        BM25IndexCache(store).get()
    finally:
        store.close()


def _snapshot_store(store_copy_src: Path, db_path: Path) -> None:
    """Create a WAL-consistent snapshot of `store_copy_src` at `db_path`."""
    src_conn = sqlite3.connect(f"file:{store_copy_src}?mode=ro", uri=True)
    dst_conn = sqlite3.connect(str(db_path))
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()
    sidecar_src = Path(str(store_copy_src) + ".bm25f")
    if sidecar_src.is_file():
        shutil.copy2(sidecar_src, Path(str(db_path) + ".bm25f"))


def _clean_env(work_dir: Path, db_path: Path, *, bm25f: bool) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("AELFRICE_", "AELF_"))
    }
    env["HOME"] = str(work_dir)
    env["AELFRICE_DOTDIR"] = str(work_dir / ".aelfrice")
    env["AELFRICE_DB"] = str(db_path)
    env[UPDATE_CHECK_DISABLE_ENV] = "1"
    env[WARM_DISABLE_ENV] = "1"
    if not bm25f:
        env["AELFRICE_BM25F"] = "0"
    return env


def _run_python(
    args: list[str],
    *,
    input_bytes: bytes | None,
    env: dict[str, str],
    cwd: Path,
) -> subprocess.CompletedProcess[bytes]:
    # Fixed interpreter + package-internal arguments; no shell expansion.
    # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
    return subprocess.run(  # noqa: S603
        [sys.executable, *args],
        input=input_bytes,
        capture_output=True,
        env=env,
        cwd=str(cwd),
        timeout=DEFAULT_FIRE_TIMEOUT_S,
        check=False,
    )


def _measure_arm(
    arm: str,
    *,
    work_dir: Path,
    db_path: Path,
    fires: int,
    bm25f: bool,
    session_ids: list[str],
) -> ArmStats:
    if fires <= 0:
        raise ValueError(f"fires must be > 0 for {arm}; got {fires}")
    env = _clean_env(work_dir, db_path, bm25f=bm25f)
    samples: list[float] = []
    for idx in range(fires):
        sid = session_ids[idx % len(session_ids)]
        payload = json.dumps(
            {
                "hook_event_name": "UserPromptSubmit",
                "session_id": sid,
                "cwd": str(work_dir),
                "prompt": _BENCH_QUERY,
            }
        ).encode("utf-8")
        t0 = time.perf_counter()
        proc = _run_python(
            ["-m", "aelfrice.hook"],
            input_bytes=payload,
            env=env,
            cwd=work_dir,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0:
            raise RuntimeError(
                f"{arm} fire {idx} failed rc={proc.returncode}: "
                f"{proc.stderr.decode('utf-8', errors='replace')}"
            )
        samples.append(elapsed_ms)
    return _summarize(arm, samples)


def _measure_bare_python(work_dir: Path, db_path: Path, fires: int) -> ArmStats:
    if fires <= 0:
        raise ValueError(f"fires must be > 0 for bare_python; got {fires}")
    env = _clean_env(work_dir, db_path, bm25f=True)
    samples: list[float] = []
    for _ in range(fires):
        t0 = time.perf_counter()
        proc = _run_python(
            ["-c", "pass"],
            input_bytes=None,
            env=env,
            cwd=work_dir,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0:
            raise RuntimeError(f"bare python failed rc={proc.returncode}")
        samples.append(elapsed_ms)
    return _summarize("bare_python", samples)


def _measure_stage_breakdown(
    *,
    work_dir: Path,
    db_path: Path,
    bm25f: bool,
) -> dict[str, float]:
    env = _clean_env(work_dir, db_path, bm25f=bm25f)
    payload = json.dumps(
        {
            "hook_event_name": "UserPromptSubmit",
            "session_id": "bench-steady",
            "cwd": str(work_dir),
            "prompt": _BENCH_QUERY,
        }
    )
    proc = _run_python(
        ["-c", _STAGE_PROBE_SCRIPT, payload],
        input_bytes=None,
        env=env,
        cwd=work_dir,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"stage probe (bm25f={bm25f}) failed rc={proc.returncode}: "
            f"{proc.stderr.decode('utf-8', errors='replace')}"
        )
    return dict(json.loads(proc.stdout.decode("utf-8")))


def run_benchmark(
    *,
    belief_count: int = DEFAULT_BELIEF_COUNT,
    fires: int = DEFAULT_FIRES,
    first_prompt_fires: int = DEFAULT_FIRST_PROMPT_FIRES,
    store_copy_src: Path | None = None,
) -> dict[str, object]:
    """Run all cold-start arms and stage breakdowns in an isolated temp workspace."""
    if fires <= 0:
        raise ValueError(f"fires must be > 0; got {fires}")
    if first_prompt_fires <= 0:
        raise ValueError(f"first_prompt_fires must be > 0; got {first_prompt_fires}")
    if belief_count < 0:
        raise ValueError(f"belief_count must be >= 0; got {belief_count}")

    with tempfile.TemporaryDirectory(prefix="aelf-cold-bench-") as td:
        work_dir = Path(td)
        db_path = work_dir / "memory.db"
        if store_copy_src is not None:
            _snapshot_store(store_copy_src, db_path)
            s = MemoryStore(str(db_path), read_only=True)
            try:
                BM25IndexCache(s).get()
            finally:
                s.close()
        else:
            seed_synthetic_store(db_path, belief_count)

        # Warm session state once so steady-state fires measure steady-state.
        _measure_arm(
            "warmup",
            work_dir=work_dir,
            db_path=db_path,
            fires=1,
            bm25f=True,
            session_ids=["bench-steady"],
        )

        arms = [
            _measure_bare_python(work_dir, db_path, fires),
            _measure_arm(
                "bm25f_on_steady",
                work_dir=work_dir,
                db_path=db_path,
                fires=fires,
                bm25f=True,
                session_ids=["bench-steady"],
            ),
            _measure_arm(
                "bm25f_off_steady",
                work_dir=work_dir,
                db_path=db_path,
                fires=fires,
                bm25f=False,
                session_ids=["bench-steady"],
            ),
            _measure_arm(
                "first_prompt",
                work_dir=work_dir,
                db_path=db_path,
                fires=first_prompt_fires,
                bm25f=True,
                session_ids=[f"bench-first-{i}" for i in range(first_prompt_fires)],
            ),
        ]
        stage_breakdown = {
            "bm25f_on_steady": _measure_stage_breakdown(
                work_dir=work_dir, db_path=db_path, bm25f=True,
            ),
            "bm25f_off_steady": _measure_stage_breakdown(
                work_dir=work_dir, db_path=db_path, bm25f=False,
            ),
        }
        return {
            "belief_count": belief_count if store_copy_src is None else None,
            "store_copied": str(store_copy_src) if store_copy_src else None,
            "arms": [asdict(a) for a in arms],
            "stage_breakdown": stage_breakdown,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--beliefs", type=int, default=DEFAULT_BELIEF_COUNT)
    parser.add_argument("--fires", type=int, default=DEFAULT_FIRES)
    parser.add_argument(
        "--first-prompt-fires", type=int, default=DEFAULT_FIRST_PROMPT_FIRES,
    )
    parser.add_argument("--store", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.fires <= 0:
        parser.error("--fires must be > 0")
    if args.first_prompt_fires <= 0:
        parser.error("--first-prompt-fires must be > 0")
    if args.beliefs < 0:
        parser.error("--beliefs must be >= 0")

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "beliefs": args.beliefs,
                    "fires": args.fires,
                    "first_prompt_fires": args.first_prompt_fires,
                    "store": str(args.store) if args.store else None,
                },
                indent=2,
            )
        )
        return 0

    report = run_benchmark(
        belief_count=args.beliefs,
        fires=args.fires,
        first_prompt_fires=args.first_prompt_fires,
        store_copy_src=args.store,
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for arm in report["arms"]:  # type: ignore[attr-defined]
            print(
                f"{arm['arm']:<18} fires={arm['fires']:2d} "
                f"min={arm['min_ms']:6.1f}ms p50={arm['p50_ms']:6.1f}ms "
                f"p95={arm['p95_ms']:6.1f}ms max={arm['max_ms']:6.1f}ms"
            )
        print("stage_breakdown:")
        for arm_name, stages in report["stage_breakdown"].items():  # type: ignore[attr-defined]
            print(
                f"  {arm_name:<18} import_hook={stages['import_hook_ms']:5.1f}ms "
                f"retrieve={stages['retrieve_ms']:5.1f}ms "
                f"outside_retrieve={stages['outside_retrieve_ms']:5.1f}ms "
                f"total_in_proc={stages['total_in_proc_ms']:5.1f}ms"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
