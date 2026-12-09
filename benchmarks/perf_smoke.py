#!/usr/bin/env python3
"""PR speed check: cold-fire medians of the hooks and commands on synthetic stores.

Usage:

    uv run python benchmarks/perf_smoke.py --mode record --out FILE
    uv run python benchmarks/perf_smoke.py --mode check --out FILE \\
        [--recorded benchmarks/perf_recorded.json]

A cell is one target at one store size, keyed `<target>@<size>`. Each cell
is measured as the median wall time of `FIRES` cold fires: a fresh process
per fire, started from the console script with its stdin payload, on a fresh
copy of a store seeded with `SEED`. Every fire gets its own HOME, store,
user store, and transcripts directory under the work directory, so no fire
sees another fire's writes and no fire opens a real store.

`record` writes the medians to `--out`; that file, committed as
`benchmarks/perf_recorded.json`, is what `check` compares against. `check`
measures every cell, re-measures once the cells over `FACTOR` times their
recorded median, and writes its report to `--out`.

Exit codes:

- 0: every cell is at or under `FACTOR` times its recorded median, on the
  first measurement or on its re-measure.
- 1: a cell is over `FACTOR` on both measurements, or has no recorded time.
- 2: a usage or harness error: a fire exited non-zero, timed out, wrote
  nothing where its target always writes, or wrote to stderr where its target
  writes nothing, the recorded file is unreadable or
  holds a value that is not a positive number, or a file operation failed.

`--dry-run` prints the targets and cells, reads the recorded file in `check`
mode, and seeds and fires nothing.

This check catches large slowdowns on CI hardware only. The 500 ms cold hook
ceiling is checked before each release on copies of real stores, not here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

from aelfrice.core_gate_background import BACKGROUND_ENV
from aelfrice.launcher import scripts_dir, which_in
from aelfrice.lifecycle import ENV_DISABLE as UPDATE_CHECK_DISABLE_ENV
from aelfrice.sidecar_warm import WARM_DISABLE_ENV

SIZES: Final[tuple[int, ...]] = (1_000, 10_000, 25_000)
FIRES: Final[int] = 15
FACTOR: Final[float] = 2.0
SEED: Final[int] = 0
LOCK_EVERY: Final[int] = 20
"""One belief in 20 is user-locked: 5% of each store."""
SESSION_LEN: Final[int] = 50
"""Beliefs per session; each session is one TEMPORAL_NEXT chain."""
FIRE_TIMEOUT_S: Final[float] = 120.0
INGEST_TURNS: Final[int] = 50

SESSION_ID: Final[str] = "perf-sess-0000"
"""The payloads' session, seeded in every store, so the Stop hook has work."""
QUERY: Final[str] = "which cache policy does the release build use"

_SCRIPTS: Final[Path] = scripts_dir()
"""The interpreter's bin dir, where the console scripts live."""

DEFAULT_RECORDED: Final[Path] = Path(__file__).resolve().parent / "perf_recorded.json"

EXIT_OK: Final[int] = 0
EXIT_SLOW: Final[int] = 1
EXIT_ERROR: Final[int] = 2

STATUS_PASS: Final[str] = "pass"
STATUS_PASS_ON_RERUN: Final[str] = "pass on re-measure"
STATUS_SLOW: Final[str] = "slow"
STATUS_NO_RECORD: Final[str] = "no recorded time"

_EPOCH: Final[datetime] = datetime(2026, 1, 5, tzinfo=UTC)

_NOUNS: Final[tuple[str, ...]] = (
    "cache", "release", "build", "parser", "schema", "index", "worker",
    "session", "token", "query", "migration", "config", "router", "logger",
    "budget", "policy", "branch", "fixture", "runner", "manifest", "sidecar",
    "ledger", "socket", "buffer", "cursor", "snapshot", "deploy", "pipeline",
)
_VERBS: Final[tuple[str, ...]] = (
    "uses", "skips", "rebuilds", "locks", "reads", "writes", "drops",
    "retries", "caches", "validates", "rotates", "flushes", "pins", "loads",
)
_QUALIFIERS: Final[tuple[str, ...]] = (
    "on every start", "after a timeout", "before the merge", "under load",
    "when the store is cold", "only on main", "for each session",
    "behind a flag", "in the nightly job", "when the lock is held",
)
_TYPES: Final[tuple[str, ...]] = ("factual", "factual", "preference", "requirement")


class HarnessError(RuntimeError):
    """A fire or the recorded file made the run unusable; exit 2."""


def cell_key(target: str, size: int) -> str:
    return f"{target}@{size}"


# --- Rules -------------------------------------------------------------------


def median_ms(samples: Iterable[float]) -> float:
    """The cell's value: the median of its fires, rounded to 0.1 ms."""
    values = list(samples)
    if not values:
        raise ValueError("median_ms needs at least one sample")
    return round(statistics.median(values), 1)


@dataclass(frozen=True)
class CellResult:
    cell: str
    recorded: float | None
    first: float
    second: float | None
    status: str


@dataclass(frozen=True)
class Verdict:
    cells: tuple[CellResult, ...]

    @property
    def failed(self) -> tuple[CellResult, ...]:
        return tuple(
            c for c in self.cells if c.status in (STATUS_SLOW, STATUS_NO_RECORD)
        )

    @property
    def exit_code(self) -> int:
        return EXIT_SLOW if self.failed else EXIT_OK


def decide(
    recorded: Mapping[str, float],
    first: Mapping[str, float],
    second: Mapping[str, float],
) -> Verdict:
    """Judge every measured cell. Pure: no clock, no file, no process.

    A cell with no recorded time fails. A cell at or under `FACTOR` times its
    recorded median passes. A cell over it passes only when its re-measure in
    `second` is at or under `FACTOR`; with no re-measure it fails.
    """
    results: list[CellResult] = []
    for cell in sorted(first):
        ms = first[cell]
        base = recorded.get(cell)
        again = second.get(cell)
        if base is None:
            status = STATUS_NO_RECORD
        elif ms <= FACTOR * base:
            status = STATUS_PASS
        elif again is not None and again <= FACTOR * base:
            status = STATUS_PASS_ON_RERUN
        else:
            status = STATUS_SLOW
        results.append(CellResult(cell, base, ms, again, status))
    return Verdict(tuple(results))


Measure = Callable[[list[str]], dict[str, float]]


def run_check(
    recorded: Mapping[str, float], cells: list[str], measure: Measure
) -> tuple[Verdict, dict[str, float], dict[str, float]]:
    """Measure every cell, re-measure the over-limit ones once, then decide."""
    first = measure(cells)
    rerun = [c.cell for c in decide(recorded, first, {}).cells if c.status == STATUS_SLOW]
    second = measure(rerun) if rerun else {}
    return decide(recorded, first, second), first, second


def load_recorded(path: Path) -> dict[str, float]:
    """Read the recorded medians. Raise HarnessError on any malformed value."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HarnessError(f"cannot read recorded times {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise HarnessError(f"{path}: expected an object of <target>@<size> keys")
    out: dict[str, float] = {}
    for key, value in raw.items():
        ok = (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value > 0
        )
        if not ok:
            raise HarnessError(f"{path}: {key} is {value!r}, not a positive number")
        out[key] = float(value)
    return out


# --- Targets -----------------------------------------------------------------


@dataclass(frozen=True)
class Target:
    name: str
    argv: tuple[str, ...]
    """argv[0] is a console script name, resolved in the interpreter's bin dir."""
    payload: dict[str, object] | None
    expect: str | None
    """The stream the target always writes to on this store ("stdout" or
    "stderr"), so a fire that fails open and writes nothing is an error, not a
    fast time. None when the target writes nothing on success, so any stderr
    output is an error."""


def targets(fixtures: Path, cwd: Path) -> tuple[Target, ...]:
    """Six default-on hooks and the three most-run commands.

    The hooks are the ones the host fires on each session start, prompt, turn
    end, subagent dispatch, or search tool call. Hooks that fire only on rare
    tool calls (the issue guard, the memory mirror, commit ingest) and the
    Bash branch of the search tool hook are not timed.
    """
    transcript = str(fixtures / "session.jsonl")
    base: dict[str, object] = {
        "session_id": SESSION_ID,
        "transcript_path": transcript,
        "cwd": str(cwd),
    }
    prompt = {**base, "hook_event_name": "UserPromptSubmit", "prompt": QUERY}

    def hook(name: str, expect: str | None = "stdout", **fields: object) -> Target:
        return Target(name, (name,), {**base, **fields}, expect)

    return (
        hook("aelf-hook", **prompt),
        hook("aelf-session-start-hook", hook_event_name="SessionStart", source="startup"),
        hook("aelf-stop-hook", "stderr", hook_event_name="Stop", stop_hook_active=False),
        hook(
            "aelf-agent-context-hook",
            hook_event_name="PreToolUse",
            tool_name="Agent",
            tool_input={"description": "review the cache", "prompt": QUERY},
        ),
        hook(
            "aelf-search-tool-hook",
            hook_event_name="PreToolUse",
            tool_name="Grep",
            tool_input={"pattern": "cache policy"},
        ),
        hook("aelf-transcript-logger", None, **prompt),
        Target("aelf-search", ("aelf", "search", QUERY), None, "stdout"),
        Target("aelf-status", ("aelf", "status"), None, "stdout"),
        Target(
            "aelf-ingest-transcript",
            ("aelf", "ingest-transcript", str(fixtures / "turns.jsonl")),
            None,
            "stdout",
        ),
    )


# --- Synthetic stores --------------------------------------------------------


def _sentence(rng: random.Random, i: int) -> str:
    n1, n2 = rng.sample(_NOUNS, 2)
    return (
        f"The {n1} {rng.choice(_VERBS)} the {n2} {rng.choice(_QUALIFIERS)}; "
        f"see item {i}."
    )


def seed_store(path: Path, size: int) -> None:
    """Write a deterministic store of `size` beliefs through MemoryStore.

    Beliefs come in sessions of `SESSION_LEN`, each linked by the shipped
    TEMPORAL_NEXT backfill, and every `LOCK_EVERY`-th belief is user-locked.
    Refuses a path that already exists.
    """
    from aelfrice.models import INGEST_SOURCE_TRANSCRIPT, LOCK_NONE, LOCK_USER, Belief
    from aelfrice.store import MemoryStore
    from aelfrice.temporal_spine import backfill_temporal_spine

    if path.exists():
        raise HarnessError(f"refusing to seed {path}: the file already exists")
    rng = random.Random(SEED)
    # A new file only, checked above, so this write open never meets a real store.
    store = MemoryStore(str(path), read_only=False)
    try:
        with store.transaction():
            for i in range(size):
                content = _sentence(rng, i)
                created = (_EPOCH + timedelta(minutes=i)).isoformat()
                locked = i % LOCK_EVERY == 0
                bid = f"perf{i:06d}"
                sid = f"perf-sess-{i // SESSION_LEN:04d}"
                store.insert_belief(
                    Belief(
                        id=bid,
                        content=content,
                        content_hash=hashlib.sha256(content.encode()).hexdigest(),
                        alpha=1.0 + rng.randint(0, 4),
                        beta=1.0 + rng.randint(0, 2),
                        type=rng.choice(_TYPES),
                        lock_level=LOCK_USER if locked else LOCK_NONE,
                        locked_at=created if locked else None,
                        created_at=created,
                        last_retrieved_at=None,
                        session_id=sid,
                        origin="user_stated" if locked else "agent_inferred",
                    )
                )
                store.record_ingest(
                    source_kind=INGEST_SOURCE_TRANSCRIPT,
                    raw_text=content,
                    session_id=sid,
                    ts=created,
                    derived_belief_ids=[bid],
                )
        backfill_temporal_spine(store)
    finally:
        store.close()


def write_fixtures(fixtures: Path) -> None:
    """The Stop hook's session transcript and the 50-turn ingest file."""
    fixtures.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    session: list[str] = []
    turns: list[str] = []
    for t in range(INGEST_TURNS):
        ts = (_EPOCH + timedelta(seconds=t)).isoformat()
        role = "user" if t % 2 == 0 else "assistant"
        text = _sentence(rng, t)
        turns.append(json.dumps(
            {"role": role, "text": text, "session_id": "perf-ingest", "ts": ts}
        ))
        session.append(json.dumps({
            "type": role,
            "message": {"role": role, "content": text},
            "sessionId": SESSION_ID,
            "timestamp": ts,
        }))
    (fixtures / "turns.jsonl").write_text("\n".join(turns) + "\n", encoding="utf-8")
    (fixtures / "session.jsonl").write_text("\n".join(session) + "\n", encoding="utf-8")


# --- Fires -------------------------------------------------------------------


def child_env(fire_dir: Path) -> dict[str, str]:
    """The whole environment of one fire, built from nothing.

    Every store path points under `fire_dir`. The update check, the
    background core-gate labeler, and the sidecar warm child are off, since
    each would leave a detached process running into the next fire.
    """
    return {
        "PATH": os.pathsep.join([str(_SCRIPTS), os.defpath]),
        "HOME": str(fire_dir / "home"),
        "AELFRICE_DB": str(fire_dir / "memory.db"),
        "AELFRICE_USER_DB": str(fire_dir / "user.db"),
        "AELFRICE_TRANSCRIPTS_DIR": str(fire_dir / "transcripts"),
        UPDATE_CHECK_DISABLE_ENV: "1",
        WARM_DISABLE_ENV: "1",
        BACKGROUND_ENV: "0",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }


def fire(
    argv: list[str], stdin: bytes, fire_dir: Path, cwd: Path, expect: str | None = None
) -> float:
    """Run one cold process; return its wall time in ms.

    Raise HarnessError on a non-zero exit, a timeout, nothing written to the
    `expect` stream, or, with no `expect`, anything written to stderr.
    """
    env = child_env(fire_dir)
    try:
        start = time.perf_counter_ns()
        proc = subprocess.run(  # noqa: S603 - argv is the harness's own target table
            argv,
            input=stdin,
            cwd=cwd,
            env=env,
            capture_output=True,
            timeout=FIRE_TIMEOUT_S,
            check=False,
        )
        elapsed = time.perf_counter_ns() - start
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise HarnessError(f"{argv[0]}: {exc}") from exc
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace").strip()[-400:]
        raise HarnessError(f"{argv[0]} exited {proc.returncode}: {tail}")
    if expect is not None and not getattr(proc, expect).strip():
        raise HarnessError(f"{argv[0]} wrote nothing to {expect}")
    if expect is None and proc.stderr.strip():
        tail = proc.stderr.decode("utf-8", "replace").strip()[-400:]
        raise HarnessError(f"{argv[0]} wrote to stderr: {tail}")
    return elapsed / 1e6


def resolve_script(name: str) -> Path:
    """The console script's path in the interpreter's bin dir."""
    found = which_in(_SCRIPTS, name)
    if found is None:
        raise HarnessError(f"{name} not found in {_SCRIPTS}")
    return found


class Bench:
    """Seeds the stores once, then measures cells with fresh copies per fire."""

    def __init__(self, work: Path, sizes: Iterable[int], fires: int = FIRES) -> None:
        self.work = work
        self.fires = fires
        fixtures = work / "fixtures"
        self.cwd = work / "cwd"
        self.cwd.mkdir(parents=True, exist_ok=True)
        write_fixtures(fixtures)
        self.targets = {t.name: t for t in targets(fixtures, self.cwd)}
        self._calls = {
            t.name: (
                [str(resolve_script(t.argv[0])), *t.argv[1:]],
                b"" if t.payload is None else json.dumps(t.payload).encode(),
            )
            for t in self.targets.values()
        }
        self.seeds: dict[int, Path] = {}
        for size in sizes:
            seed_dir = work / f"seed-{size}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            seed_store(seed_dir / "memory.db", size)
            self.seeds[size] = seed_dir
        self._prime()
        self._n = 0

    def _prime(self) -> None:
        """Run one untimed search per store, so each fire starts with the
        sidecar files a store in use already has. Then drop everything but
        the store and its sidecars, so each fire starts with an empty HOME."""
        search = self.targets["aelf-search"]
        for seed_dir in self.seeds.values():
            self._fire_on(search, seed_dir)
            for entry in seed_dir.iterdir():
                if entry.name.startswith("memory.db"):
                    continue
                if entry.is_dir():
                    shutil.rmtree(entry)
                else:
                    entry.unlink()

    def _fire_on(self, target: Target, fire_dir: Path) -> float:
        argv, stdin = self._calls[target.name]
        for sub in ("home", "transcripts"):
            (fire_dir / sub).mkdir(exist_ok=True)
        return fire(argv, stdin, fire_dir, self.cwd, expect=target.expect)

    def cells(self) -> list[str]:
        return [cell_key(t, s) for t in self.targets for s in self.seeds]

    def measure(self, cells: list[str]) -> dict[str, float]:
        out: dict[str, float] = {}
        for cell in cells:
            name, size = cell.rsplit("@", 1)
            target, seed_dir = self.targets[name], self.seeds[int(size)]
            samples: list[float] = []
            for _ in range(self.fires):
                self._n += 1
                fire_dir = self.work / f"fire-{self._n}"
                shutil.copytree(seed_dir, fire_dir)
                try:
                    samples.append(self._fire_on(target, fire_dir))
                finally:
                    shutil.rmtree(fire_dir, ignore_errors=True)
            out[cell] = median_ms(samples)
            print(f"  {cell}: {out[cell]:.1f} ms", file=sys.stderr, flush=True)
        return out


# --- CLI ---------------------------------------------------------------------


def _report(verdict: Verdict) -> str:
    lines = [f"{'cell':<36} {'recorded':>9} {'first':>9} {'again':>9}  status"]
    for c in verdict.cells:
        rec = "-" if c.recorded is None else f"{c.recorded:.1f}"
        again = "-" if c.second is None else f"{c.second:.1f}"
        lines.append(f"{c.cell:<36} {rec:>9} {c.first:>9.1f} {again:>9}  {c.status}")
    n_failed = len(verdict.failed)
    lines.append(
        f"perf-smoke: fail, {n_failed} cells" if n_failed else "perf-smoke: pass"
    )
    return "\n".join(lines)


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _dry_run(sizes: list[int], recorded: Mapping[str, float], *, check: bool) -> int:
    placeholder = Path("<work-dir>")
    for t in targets(placeholder / "fixtures", placeholder / "cwd"):
        print(f"{t.name}: {resolve_script(t.argv[0])} {' '.join(t.argv[1:])}".rstrip())
    cells = [cell_key(t.name, s) for t in targets(placeholder, placeholder) for s in sizes]
    print(f"cells: {len(cells)}, {FIRES} fires each")
    if check:
        missing = [c for c in cells if c not in recorded]
        print(f"cells with no recorded time: {len(missing)} {' '.join(missing)}".rstrip())
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--mode", choices=("check", "record"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--recorded", type=Path, default=DEFAULT_RECORDED)
    parser.add_argument(
        "--work-dir", type=Path, default=None,
        help=(
            "keep each run's stores and fires in a new folder inside this one "
            "(default: a new temp dir, removed after)"
        ),
    )
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=list(SIZES),
        help="store sizes to measure, for local diagnosis (default: %(default)s)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="print the targets and cells, read the recorded file, seed and fire nothing",
    )
    args = parser.parse_args(argv)

    try:
        recorded = load_recorded(args.recorded) if args.mode == "check" else {}
        if args.dry_run:
            return _dry_run(args.sizes, recorded, check=args.mode == "check")
        if args.work_dir is None:
            work = Path(tempfile.mkdtemp(prefix="aelf-perf-smoke-"))
        else:
            # A new private folder per run, so the run never follows, deletes,
            # or reuses an entry it did not create, and runs never share one.
            args.work_dir.mkdir(parents=True, exist_ok=True)
            work = Path(tempfile.mkdtemp(prefix="run-", dir=args.work_dir))
            print(f"perf-smoke: work dir {work}", file=sys.stderr)
        try:
            bench = Bench(work, args.sizes)
            if args.mode == "record":
                first = bench.measure(bench.cells())
                _write_json(args.out, first)
                print(f"perf-smoke: recorded {len(first)} cells to {args.out}")
                return EXIT_OK
            verdict, first, second = run_check(recorded, bench.cells(), bench.measure)
        finally:
            if args.work_dir is None:
                shutil.rmtree(work, ignore_errors=True)
        _write_json(
            args.out,
            {
                "first": first,
                "second": second,
                "cells": [asdict(c) for c in verdict.cells],
            },
        )
    except (HarnessError, OSError, sqlite3.Error) as exc:
        print(f"perf-smoke: error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    print(_report(verdict))
    return verdict.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
