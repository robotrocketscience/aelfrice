"""The PR speed check's rules, driven with injected timings.

`benchmarks/perf_smoke.py` fails a cell whose median over its cold fires is
more than 2.0 times the recorded median on a first measurement and on its one
re-measure, and fails a cell that has no recorded time. Every test here feeds
the rules made-up numbers, so no test reads a clock or depends on how fast
the machine is. The two tests that start a process assert on its exit code
and environment only.
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from typing import ClassVar

import pytest

from benchmarks import perf_smoke as ps

CELL = "aelf-hook@1000"


def _verdict(first: float, second: float | None = None) -> ps.Verdict:
    return ps.decide(
        {CELL: 100.0}, {CELL: first}, {} if second is None else {CELL: second}
    )


def test_pass_at_1_9x() -> None:
    assert _verdict(190.0).exit_code == ps.EXIT_OK


def test_pass_at_exactly_2x() -> None:
    assert _verdict(200.0).exit_code == ps.EXIT_OK


def test_fail_at_2_1x_twice() -> None:
    verdict = _verdict(210.0, 210.0)
    assert [c.status for c in verdict.cells] == [ps.STATUS_SLOW]
    assert verdict.exit_code == ps.EXIT_SLOW


def test_pass_at_2_1x_then_1_5x() -> None:
    verdict = _verdict(210.0, 150.0)
    assert [c.status for c in verdict.cells] == [ps.STATUS_PASS_ON_RERUN]
    assert verdict.exit_code == ps.EXIT_OK


def test_fail_at_2_1x_with_no_remeasure() -> None:
    assert _verdict(210.0).exit_code == ps.EXIT_SLOW


def test_fail_on_a_missing_cell() -> None:
    verdict = ps.decide({}, {CELL: 1.0}, {})
    assert [c.status for c in verdict.cells] == [ps.STATUS_NO_RECORD]
    assert verdict.exit_code == ps.EXIT_SLOW


def test_one_bad_cell_fails_the_run() -> None:
    recorded = {"a@1": 100.0, "b@1": 100.0}
    verdict = ps.decide(recorded, {"a@1": 100.0, "b@1": 300.0}, {"b@1": 300.0})
    assert [c.cell for c in verdict.failed] == ["b@1"]
    assert verdict.exit_code == ps.EXIT_SLOW


class _FakeMeasure:
    """Returns scripted timings per call and records which cells it was asked for."""

    def __init__(self, *rounds: dict[str, float]) -> None:
        self.rounds = list(rounds)
        self.calls: list[list[str]] = []

    def __call__(self, cells: list[str]) -> dict[str, float]:
        self.calls.append(list(cells))
        timings = self.rounds[len(self.calls) - 1]
        return {c: timings[c] for c in cells}


def test_remeasures_only_the_over_limit_cells_once() -> None:
    recorded = {"fast@1": 100.0, "slow@1": 100.0}
    cells = ["fast@1", "slow@1", "new@1"]
    measure = _FakeMeasure(
        {"fast@1": 150.0, "slow@1": 210.0, "new@1": 5.0},
        {"slow@1": 150.0},
    )
    verdict, _, second = ps.run_check(recorded, cells, measure)
    assert measure.calls == [cells, ["slow@1"]]
    assert second == {"slow@1": 150.0}
    statuses = {c.cell: c.status for c in verdict.cells}
    assert statuses == {
        "fast@1": ps.STATUS_PASS,
        "slow@1": ps.STATUS_PASS_ON_RERUN,
        "new@1": ps.STATUS_NO_RECORD,
    }


def test_no_remeasure_when_every_cell_passes() -> None:
    measure = _FakeMeasure({CELL: 120.0})
    verdict, _, second = ps.run_check({CELL: 100.0}, [CELL], measure)
    assert measure.calls == [[CELL]]
    assert second == {}
    assert verdict.exit_code == ps.EXIT_OK


def test_cell_value_is_the_median() -> None:
    assert ps.median_ms([100.0, 101.0, 102.0, 103.0, 900.0]) == 102.0
    assert ps.median_ms([10.0, 20.0, 30.0, 1000.0]) == 25.0


@pytest.mark.parametrize("value", [0, -1.0, float("nan"), float("inf"), True, "12"])
def test_recorded_file_rejects_a_bad_value(tmp_path: Path, value: object) -> None:
    path = tmp_path / "rec.json"
    path.write_text(json.dumps({CELL: value}), encoding="utf-8")
    with pytest.raises(ps.HarnessError):
        ps.load_recorded(path)


def test_recorded_file_reads_positive_numbers(tmp_path: Path) -> None:
    path = tmp_path / "rec.json"
    path.write_text(json.dumps({CELL: 12, "aelf-status@1000": 3.5}), encoding="utf-8")
    assert ps.load_recorded(path) == {CELL: 12.0, "aelf-status@1000": 3.5}


def test_targets_are_the_six_hooks_and_three_commands(tmp_path: Path) -> None:
    names = [t.name for t in ps.targets(tmp_path, tmp_path)]
    assert names == [
        "aelf-hook",
        "aelf-session-start-hook",
        "aelf-stop-hook",
        "aelf-agent-context-hook",
        "aelf-search-tool-hook",
        "aelf-transcript-logger",
        "aelf-search",
        "aelf-status",
        "aelf-ingest-transcript",
    ]


def test_child_env_is_pinned_under_the_fire_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PERF_SMOKE_PARENT_ONLY", "1")
    env = ps.child_env(tmp_path)
    assert "PERF_SMOKE_PARENT_ONLY" not in env
    for key in ("HOME", "AELFRICE_DB", "AELFRICE_USER_DB", "AELFRICE_TRANSCRIPTS_DIR"):
        assert Path(env[key]).parent == tmp_path, key
    assert env["AELF_NO_UPDATE_CHECK"] == "1"
    assert env["AELF_NO_SIDECAR_WARM"] == "1"
    assert env["AELFRICE_CORE_GATE_BACKGROUND"] == "0"


@pytest.mark.timeout(60)
def test_fire_gives_the_child_the_pinned_env_and_stdin(tmp_path: Path) -> None:
    probe = (
        "import os, sys; "
        f"ok = os.environ['HOME'] == {str(tmp_path / 'home')!r} "
        "and sys.stdin.read() == 'payload'; "
        "raise SystemExit(0 if ok else 1)"
    )
    elapsed = ps.fire([sys.executable, "-c", probe], b"payload", tmp_path, tmp_path)
    assert isinstance(elapsed, float)


@pytest.mark.timeout(60)
def test_fire_raises_on_a_nonzero_exit(tmp_path: Path) -> None:
    with pytest.raises(ps.HarnessError, match="exited 3"):
        ps.fire([sys.executable, "-c", "raise SystemExit(3)"], b"", tmp_path, tmp_path)


@pytest.mark.timeout(60)
def test_fire_raises_when_the_expected_stream_is_empty(tmp_path: Path) -> None:
    quiet = [sys.executable, "-c", "pass"]
    with pytest.raises(ps.HarnessError, match="wrote nothing to stdout"):
        ps.fire(quiet, b"", tmp_path, tmp_path, expect="stdout")
    talks = [sys.executable, "-c", "import sys; sys.stderr.write('x')"]
    assert isinstance(ps.fire(talks, b"", tmp_path, tmp_path, expect="stderr"), float)


@pytest.mark.timeout(60)
def test_fire_raises_when_a_quiet_target_writes_to_stderr(tmp_path: Path) -> None:
    # The transcript logger exits 0 after printing a traceback on an internal
    # error, so stderr output is its only failure signal.
    noisy = [sys.executable, "-c", "import sys; sys.stderr.write('Traceback')"]
    with pytest.raises(ps.HarnessError, match="wrote to stderr"):
        ps.fire(noisy, b"", tmp_path, tmp_path, expect=None)


def test_every_target_but_the_logger_must_write(tmp_path: Path) -> None:
    expects = {t.name: t.expect for t in ps.targets(tmp_path, tmp_path)}
    stop = expects.pop("aelf-stop-hook")
    logger = expects.pop("aelf-transcript-logger")
    assert stop == "stderr"
    assert logger is None
    assert set(expects.values()) == {"stdout"}


def _rows(db: Path, sql: str) -> list[tuple[object, ...]]:
    conn = sqlite3.connect(db)
    try:
        return conn.execute(sql).fetchall()
    finally:
        conn.close()


def test_seeded_store_has_locks_chains_and_is_deterministic(tmp_path: Path) -> None:
    a, b = tmp_path / "a.db", tmp_path / "b.db"
    ps.seed_store(a, 200)
    ps.seed_store(b, 200)
    content = "SELECT id, content, type, lock_level FROM beliefs ORDER BY id"
    assert _rows(a, content) == _rows(b, content)
    assert _rows(a, "SELECT COUNT(*) FROM beliefs") == [(200,)]
    assert _rows(a, "SELECT COUNT(*) FROM beliefs WHERE lock_level = 'user'") == [(10,)]
    # 200 beliefs in 4 sessions of 50: one chain per session, 49 links each.
    assert _rows(a, "SELECT COUNT(*) FROM edges WHERE type = 'TEMPORAL_NEXT'") == [(196,)]


def test_seed_refuses_an_existing_file(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    db.write_bytes(b"not a synthetic store")
    with pytest.raises(ps.HarnessError, match="already exists"):
        ps.seed_store(db, 50)
    assert db.read_bytes() == b"not a synthetic store"


def test_each_fire_gets_a_fresh_store_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[Path, list[str]]] = []
    timings = iter([0.0])  # the priming fire

    def fake_fire(
        argv: list[str], stdin: bytes, fire_dir: Path, cwd: Path, expect: str | None = None
    ) -> float:
        seen.append((fire_dir, sorted(p.name for p in (fire_dir / "home").iterdir())))
        (fire_dir / "home" / "left-by-a-fire").write_text("x", encoding="utf-8")
        return next(timings)

    monkeypatch.setattr(ps, "fire", fake_fire)
    bench = ps.Bench(tmp_path / "work", [50], fires=3)
    seen.clear()
    timings = iter([10.0, 50.0, 20.0])
    assert bench.measure(["aelf-status@50"]) == {"aelf-status@50": 20.0}
    assert len(seen) == 3
    assert all(home == [] for _, home in seen)
    assert not any(d.exists() for d, _ in seen)
    seed = sorted(p.name for p in bench.seeds[50].iterdir())
    assert seed == ["memory.db"]


def test_each_fire_passes_the_target_expect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expects: list[str | None] = []

    def fake_fire(
        argv: list[str], stdin: bytes, fire_dir: Path, cwd: Path, expect: str | None = None
    ) -> float:
        expects.append(expect)
        return 1.0

    monkeypatch.setattr(ps, "fire", fake_fire)
    bench = ps.Bench(tmp_path / "work", [50], fires=1)
    expects.clear()
    bench.measure(["aelf-stop-hook@50", "aelf-transcript-logger@50", "aelf-hook@50"])
    assert expects == ["stderr", None, "stdout"]


class _FakeBench:
    timings: ClassVar[dict[str, float]] = {}
    rerun: ClassVar[dict[str, float]] = {}

    def __init__(self, work: Path, sizes: list[int]) -> None:
        self.calls = 0

    def cells(self) -> list[str]:
        return sorted(self.timings)

    def measure(self, cells: list[str]) -> dict[str, float]:
        self.calls += 1
        source = self.timings if self.calls == 1 else self.rerun
        return {c: source[c] for c in cells}


def _main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorded: object,
          first: dict[str, float], second: dict[str, float]) -> tuple[int, Path]:
    rec = tmp_path / "rec.json"
    rec.write_text(json.dumps(recorded), encoding="utf-8")
    out = tmp_path / "out.json"
    monkeypatch.setattr(_FakeBench, "timings", first)
    monkeypatch.setattr(_FakeBench, "rerun", second)
    monkeypatch.setattr(ps, "Bench", _FakeBench)
    code = ps.main([
        "--mode", "check", "--recorded", str(rec), "--out", str(out),
        "--work-dir", str(tmp_path / "work"),
    ])
    return code, out


def test_main_exits_1_when_a_cell_stays_slow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, out = _main(tmp_path, monkeypatch, {CELL: 100.0}, {CELL: 210.0}, {CELL: 210.0})
    assert code == ps.EXIT_SLOW
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["second"] == {CELL: 210.0}


def test_main_exits_0_when_the_remeasure_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, _ = _main(tmp_path, monkeypatch, {CELL: 100.0}, {CELL: 210.0}, {CELL: 150.0})
    assert code == ps.EXIT_OK


def test_main_exits_2_on_a_bad_recorded_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, _ = _main(tmp_path, monkeypatch, {CELL: 0}, {CELL: 1.0}, {})
    assert code == ps.EXIT_ERROR


def test_main_exits_2_on_a_file_error(tmp_path: Path) -> None:
    not_a_dir = tmp_path / "work"
    not_a_dir.write_text("", encoding="utf-8")
    code = ps.main([
        "--mode", "record", "--out", str(tmp_path / "out.json"),
        "--work-dir", str(not_a_dir),
    ])
    assert code == ps.EXIT_ERROR


def test_check_exits_2_when_the_report_cannot_be_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rec = tmp_path / "rec.json"
    rec.write_text(json.dumps({CELL: 100.0}), encoding="utf-8")
    not_a_dir = tmp_path / "not_a_dir"
    not_a_dir.write_text("", encoding="utf-8")
    monkeypatch.setattr(_FakeBench, "timings", {CELL: 100.0})
    monkeypatch.setattr(_FakeBench, "rerun", {})
    monkeypatch.setattr(ps, "Bench", _FakeBench)
    code = ps.main([
        "--mode", "check", "--recorded", str(rec), "--out", str(not_a_dir / "out.json"),
        "--work-dir", str(tmp_path / "work"),
    ])
    assert code == ps.EXIT_ERROR
    assert "perf-smoke: error:" in capsys.readouterr().err


def _record(work: Path, out: Path) -> int:
    return ps.main([
        "--mode", "record", "--out", str(out), "--work-dir", str(work), "--sizes", "50",
    ])


def test_a_run_leaves_the_work_dir_entries_it_found_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ps, "fire", lambda *_a, **_k: 1.0)
    work = tmp_path / "work"
    victim = tmp_path / "victim.txt"
    victim.write_text("precious", encoding="utf-8")
    (work / "fixtures").mkdir(parents=True)
    try:
        (work / "fixtures" / "turns.jsonl").symlink_to(victim)
    except OSError:
        pytest.skip("this platform cannot create a symlink")
    seed = work / "seed-50"
    seed.mkdir()
    (seed / "keep.txt").write_text("mine", encoding="utf-8")
    (seed / "memory.db").write_bytes(b"left by an interrupted run")

    assert _record(work, tmp_path / "out.json") == ps.EXIT_OK
    assert victim.read_text(encoding="utf-8") == "precious"
    assert (seed / "keep.txt").read_text(encoding="utf-8") == "mine"
    assert (seed / "memory.db").read_bytes() == b"left by an interrupted run"


def test_two_runs_on_one_work_dir_use_separate_folders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ps, "fire", lambda *_a, **_k: 1.0)
    work = tmp_path / "work"
    assert _record(work, tmp_path / "a.json") == ps.EXIT_OK
    assert _record(work, tmp_path / "b.json") == ps.EXIT_OK
    runs = [p for p in work.iterdir() if p.is_dir()]
    assert len(runs) == 2
    assert all((p / "seed-50" / "memory.db").is_file() for p in runs)


def test_dry_run_seeds_and_fires_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("dry run reached a store or a fire")

    monkeypatch.setattr(ps, "Bench", refuse)
    monkeypatch.setattr(ps, "fire", refuse)
    monkeypatch.setattr(ps, "seed_store", refuse)
    rec = tmp_path / "rec.json"
    rec.write_text(json.dumps({CELL: 100.0}), encoding="utf-8")
    out = tmp_path / "out.json"
    code = ps.main([
        "--mode", "check", "--dry-run", "--recorded", str(rec), "--out", str(out),
    ])
    assert code == ps.EXIT_OK
    assert "cells with no recorded time: 26 " in capsys.readouterr().out
    assert not out.exists()
