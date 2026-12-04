"""Stage 0 checks S0-14, S0-14b, and S0-14c: which store and which logs status reads.

Every git folder sits under the run folder's `git/`
subfolder. Marker syntax is from docs/user/CONFIG.md `[store]`.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import _s0 as s  # pyright: ignore[reportMissingImports]
import _scen as sc  # pyright: ignore[reportMissingImports]
import pytest

pytestmark = pytest.mark.timeout(1500)

GITC = [
    "-c",
    "user.name=s0",
    "-c",
    "user.email=s0@example.invalid",
    "-c",
    "commit.gpgsign=false",
]


def _git(c: s.Case, *args: str, cwd: Path) -> None:
    r = c.run_cmd(["/usr/bin/git", *GITC, *args], cwd=cwd)
    s.setup_ok(r.returncode == 0, f"git {args[0]}: {r.stderr[-200:]}")


def _repo(c: s.Case, name: str, commit: bool = False) -> Path:
    repo = c.run.git_dir(f"{c.name}_{name}")
    c.git_init(repo)
    if commit:
        (repo / "f.txt").write_text("x\n")
        _git(c, "add", "f.txt", cwd=repo)
        _git(c, "commit", "-q", "-m", "init", cwd=repo)
    return repo


def _store_line(
    c: s.Case, cwd: Path, unset: tuple[str, ...]
) -> tuple[Path, str, int, str]:
    r = c.aelf("status", cwd=cwd, unset=unset)
    store = rule = ""
    for ln in r.stdout.splitlines():
        if ln.startswith("store: "):
            store = ln[len("store: ") :].strip()
        elif ln.startswith("store rule: "):
            rule = ln[len("store rule: ") :].strip().split(" ")[0]
    return Path(store) if store else Path(), rule, r.returncode, r.stdout + r.stderr


def _counter_files(root: Path) -> list[Path]:
    return sorted(root.rglob("feature_counters.jsonl"))


# ---------------------------------------------------------------- S0-14


@pytest.mark.stage0_case("S0-14")
def test_s0_14_store_outside_the_git_folder(run: s.RunFolder) -> None:
    c = run.case("s0_14").seeded()
    repo = _repo(c, "work")
    for i in range(3):
        c.ups(f"{s.QUERY} {i}", cwd=repo)
    s.setup_ok(
        len(s.delivering(s.audit_rows(c.store_dir, "user_prompt_submit"))) == 3,
        "3 delivering rows beside the store",
    )
    s.setup_ok(
        not (repo / ".git" / "aelfrice").exists(),
        "nothing under the repository's .git/aelfrice",
    )
    g = c.status(cwd=repo).group
    for col in ("ran", "delivered"):
        assert not g.cell("H01", col).startswith("log missing"), g.cell("H01", col)
    s.assert_count(g.cell("H01", "ran"), 3, "H01 ran")
    s.assert_count(g.cell("H01", "delivered"), 3, "H01 delivered")


# ---------------------------------------------------------------- S0-14b


def _decoys(run: s.RunFolder, c: s.Case, folder: Path, sids: list[str]) -> None:
    d = run.case(f"{c.name}_decoy")
    d.onboard()
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(3):
        sc.logger_turn(
            d,
            sids[i % len(sids)],
            50 + i,
            over={
                "AELFRICE_TRANSCRIPTS_DIR": str(folder),
                "AELFRICE_COUNTERS_K02": "0",
            },
        )


def _h04(c: s.Case, decoy: Path, **kw: Any) -> str:
    return c.status(
        over={"AELFRICE_TRANSCRIPTS_DIR": str(decoy), **kw.pop("over", {})}, **kw
    ).group.cell("H04", "delivered")


@pytest.mark.stage0_case("S0-14b")
def test_s0_14b_pinned_folder(run: s.RunFolder) -> None:
    c = run.case("s0_14bpin").seeded()
    for n in range(2):
        sc.logger_turn(c, "p1", n)
    s.setup_ok(
        sc.turn_roles(c.tx / "turns.jsonl").get("user") == 2,
        "2 user lines in the pinned folder",
    )
    decoy = c.dir / "decoy"
    _decoys(run, c, decoy, ["p1"])
    s.assert_count(_h04(c, decoy), 2, "H04 delivered, pinned folder")


@pytest.mark.stage0_case("S0-14b")
def test_s0_14b_marker_then_second_folder_archive_and_move(run: s.RunFolder) -> None:
    c = run.case("s0_14bmark")
    c.write_toml(f'[store]\npath = "{c.store_dir}"\n')
    c.onboard(unset=("AELFRICE_DB",))
    unset = ("AELFRICE_DB", "AELFRICE_TRANSCRIPTS_DIR")
    for n in range(2):
        sc.logger_turn(c, "m1", n, unset=unset)
    s.setup_ok(
        sc.turn_roles(c.store_dir / "transcripts" / "turns.jsonl").get("user") == 2,
        "2 user lines beside the marker store",
    )
    decoy = c.dir / "decoy"
    _decoys(run, c, decoy, ["m1"])
    s.assert_count(_h04(c, decoy), 2, "H04 delivered, marker")
    second = c.dir / "second"
    second.mkdir()
    for n in range(2, 4):
        sc.logger_turn(
            c,
            "m1",
            n,
            over={"AELFRICE_TRANSCRIPTS_DIR": str(second)},
            unset=("AELFRICE_DB",),
        )
    s.assert_count(_h04(c, decoy), 4, "H04 delivered, both folders")
    c.fire(
        "aelf-transcript-logger",
        "PreCompact",
        sid="m1",
        over={"AELFRICE_TRANSCRIPTS_DIR": str(second)},
        unset=("AELFRICE_DB",),
    )
    s.setup_ok((second / "archive").exists(), "PreCompact moved turns into archive/")
    s.assert_count(_h04(c, decoy), 4, "H04 delivered after archiving")
    shutil.move(str(second), str(c.dir / "moved_second"))
    assert _h04(c, decoy) == f"log missing: {second}"


@pytest.mark.stage0_case("S0-14b")
def test_s0_14b_git_folder_fallback(run: s.RunFolder) -> None:
    c = run.case("s0_14bgit")
    repo = _repo(c, "s014b")
    c.onboard(cwd=repo, unset=("AELFRICE_DB",))
    unset = ("AELFRICE_DB", "AELFRICE_TRANSCRIPTS_DIR")
    for n in range(2):
        sc.logger_turn(c, "g1", n, unset=unset, cwd=repo)
    s.setup_ok(
        sc.turn_roles(repo / ".git" / "aelfrice" / "transcripts" / "turns.jsonl").get(
            "user"
        )
        == 2,
        "turns under .git/aelfrice",
    )
    decoy = c.dir / "decoy"
    _decoys(run, c, decoy, ["g1"])
    s.assert_count(
        _h04(c, decoy, cwd=repo, unset=("AELFRICE_DB",)),
        2,
        "H04 delivered, git fallback",
    )


@pytest.mark.stage0_case("S0-14b")
def test_s0_14b_shared_folder_matched_by_session(run: s.RunFolder) -> None:
    a = run.case("s0_14bsha").seeded()
    b = run.case("s0_14bshb").seeded()
    shared = a.dir / "shared"
    shared.mkdir()
    for n in range(2):
        sc.logger_turn(a, "sa", n, over={"AELFRICE_TRANSCRIPTS_DIR": str(shared)})
        sc.logger_turn(b, "sb", n, over={"AELFRICE_TRANSCRIPTS_DIR": str(shared)})
    s.setup_ok(
        sc.turn_roles(shared / "turns.jsonl").get("user") == 4,
        "4 user lines in the shared folder",
    )
    for c in (a, b):
        s.assert_count(
            c.status(over={"AELFRICE_TRANSCRIPTS_DIR": str(shared)}).group.cell(
                "H04", "delivered"
            ),
            2,
            f"{c.name} H04",
        )


# ---------------------------------------------------------------- S0-14c


def _no_tag(kw: dict[str, Any]) -> dict[str, Any]:
    """The fire kwargs without the K02 text tag."""
    return {k: v for k, v in kw.items() if k != "tag"}


PAYLOADS: list[tuple[str, str, Callable[[s.Case, Path, dict[str, Any]], Any]]] = [
    (
        "K02",
        "H04",
        lambda c, cwd, kw: c.fire(
            "aelf-transcript-logger",
            "UserPromptSubmit",
            f"turn asks about the migration check{kw.pop('tag', '')}",
            sid="pc",
            cwd=cwd,
            **_no_tag(kw),
        ),
    ),
    (
        "K05",
        "H07",
        lambda c, cwd, kw: c.fire(
            "aelf-search-tool-hook",
            "PreToolUse:Bash",
            "grep -rn migration .",
            sid="pb",
            cwd=cwd,
            **_no_tag(kw),
        ),
    ),
    (
        "K05",
        "H06",
        lambda c, cwd, kw: c.fire(
            "aelf-search-tool-hook",
            "PreToolUse:Grep",
            "migration",
            sid="pg",
            cwd=cwd,
            **_no_tag(kw),
        ),
    ),
    (
        "K06",
        "H10",
        lambda c, cwd, kw: c.fire(
            "aelf-agent-context-hook",
            "PreToolUse:Agent",
            "look into the migration check",
            sid="pa",
            cwd=cwd,
            **_no_tag(kw),
        ),
    ),
    (
        "K07",
        "H08",
        lambda c, cwd, kw: c.fire(
            "aelf-pre-issue-hook",
            "PreToolUse:Bash",
            "gh issue create --title probe --body x",
            sid="pi",
            cwd=cwd,
            **_no_tag(kw),
        ),
    ),
    (
        "K08",
        "H09",
        lambda c, cwd, kw: c.fire(
            "aelf-claude-memory-mirror",
            "PostToolUse:Write",
            "Remember the migration check.",
            sid="pm",
            cwd=cwd,
            payload_extra={"file_path": str(sc.memory_file(c))},
            **_no_tag(kw),
        ),
    ),
]
NO_DB = ("AELFRICE_DB",)


def _rule_case(
    run: s.RunFolder, n: int
) -> tuple[s.Case, Path, tuple[str, ...], dict[str, str], str]:
    """Build path case n (1 to 8, 17): the case, its cwd, unset names, env, and the expected rule."""
    c = run.case(f"s0_14c_{n}")
    if n == 1:
        return c, c.work, (), {}, "env"
    if n in (2, 3):
        c.write_toml('[store]\npath = "st"\n')
        cwd = c.work if n == 2 else c.work / "sub" / "deeper"
        cwd.mkdir(parents=True, exist_ok=True)
        return c, cwd, NO_DB, {}, "marker"
    if n == 4:
        repo = _repo(c, "mgit")
        c.write_toml('[store]\npath = "git:main"\n', folder=repo)
        return c, repo, NO_DB, {}, "marker"
    if n in (5, 6, 7):
        repo = _repo(c, "repo", commit=n == 7)
        if n == 5:
            return c, repo, NO_DB, {}, "git"
        if n == 6:
            sub = repo / "sub"
            sub.mkdir()
            return c, sub, NO_DB, {}, "git"
        wt = c.run.root / "git" / f"{c.name}_wt"
        _git(c, "worktree", "add", "-q", str(wt), cwd=repo)
        return c, wt, NO_DB, {}, "git"
    if n == 8:
        out = c.dir / "nogit"
        out.mkdir()
        return c, out, NO_DB, {}, "global"
    if n == 17:
        a = _repo(c, "A", commit=True)
        b = _repo(c, "B", commit=True)
        return c, a, NO_DB, {"GIT_DIR": str(b / ".git")}, "git"
    raise AssertionError(n)


@pytest.mark.stage0_case("S0-14c")
@pytest.mark.parametrize(
    "n",
    # Case 17 has no git stub, so `_main_git_calls` never runs main.
    [pytest.param(n, marks=pytest.mark.stage0_main) for n in range(1, 9)] + [17],
)
def test_s0_14c_counters_line_beside_the_named_store(run: s.RunFolder, n: int) -> None:
    c, cwd, unset, env, rule = _rule_case(run, n)
    c.extra_env.update(env)
    c.extra_env["AELFRICE_MIRROR_CLAUDE_MEMORY"] = "1"
    c.onboard(cwd=cwd, unset=unset)
    store, got_rule, rc, _ = _store_line(c, cwd, unset)
    s.setup_ok(
        rc == 0 and got_rule == rule,
        f"case {n}: store rule {got_rule!r}, want {rule!r}",
    )
    s.setup_ok(store.exists(), f"case {n}: memory.db at {store}")
    if n == 8:
        s.setup_ok(
            store == c.home / ".aelfrice" / "memory.db", f"global store at {store}"
        )
    if n == 17:
        s.setup_ok(
            str(store).startswith(str(c.run.root / "git" / f"{c.name}_B")),
            f"GIT_DIR names B's store: {store}",
        )
    c.stores_used.add(store)
    s.setup_ok(
        not _counter_files(c.run.root), "no counters log anywhere before the fires"
    )
    git_log = c.write_git_counter_stub() if n != 17 else None
    for stage, rid, fire in PAYLOADS:
        main_calls = _main_git_calls(c, cwd, unset, fire, git_log)
        if git_log is not None:
            git_log.write_text("")
        r = fire(c, cwd, {"unset": unset})
        s.setup_ok(r.returncode in (0, 2), f"{stage} fire exit {r.returncode}")
        if git_log is not None:
            calls = len(git_log.read_text().splitlines())
            assert calls <= main_calls, (
                f"case {n} {stage}: {calls} git calls, main's same fire {main_calls}"
            )
        files = _counter_files(c.run.root)
        assert files == [store.parent / "feature_counters.jsonl"], (
            f"case {n} {stage}: counters logs at {files}"
        )
        g = c.status(cwd=cwd, unset=unset).group
        ran = s.count_of(g.cell(rid, "ran"))
        assert ran is not None and ran >= 1, (
            f"case {n} {rid} ran {g.cell(rid, 'ran')!r}"
        )


def _main_git_calls(
    c: s.Case,
    cwd: Path,
    unset: tuple[str, ...],
    fire: Callable[..., Any],
    log: Path | None,
) -> int:
    """Main a1087964a's git calls for the same fire on the same case, through `AELF_S0_MAIN_BIN`."""
    if log is None:
        return 0
    log.write_text("")
    real = s.BIN
    try:
        s.BIN = s.main_bin()  # fire() builds argv from s.BIN
        # Distinct K02 text: the logger drops a repeat line within 2 seconds,
        # so main's fire mustn't make the build's a repeat.
        fire(c, cwd, {"unset": unset, "tag": " (main's fire)"})
    finally:
        s.BIN = real
    for f in _counter_files(c.run.root):
        f.unlink()  # main writes none; a build used as main would
    return len(log.read_text().splitlines())


MARKER_ERRORS = {
    9: ("gitout", '[store]\npath = "git:main"\n', False),
    10: ("dbpath", '[store]\npath = "x.db"\n', False),
    11: ("badname", '[store]\npath = "git:-bad"\n', True),
    12: ("nopath", "[store]\nother = 1\n", False),
    13: ("nul", '[store]\npath = "a\\u0000b"\n', False),
    14: ("notable", "store = 3\n", False),
    15: ("unparsable", '[store]\npath = "unterminated\n', False),
    16: ("nouser", '[store]\npath = "~nosuchuserxyz/d"\n', False),
}


@pytest.mark.stage0_main
@pytest.mark.stage0_case("S0-14c")
@pytest.mark.parametrize("n", sorted(MARKER_ERRORS))
def test_s0_14c_marker_errors_write_no_line(run: s.RunFolder, n: int) -> None:
    name, toml, in_repo = MARKER_ERRORS[n]
    c = run.case(f"s0_14c_{n}_{name}")
    cwd = _repo(c, name) if in_repo else c.work
    c.write_toml(toml, folder=cwd)
    for argv in (["onboard", str(c.fix)], ["status"]):
        r = c.aelf(*argv, cwd=cwd, unset=NO_DB)
        s.setup_ok(
            r.returncode == 2 and ".aelfrice.toml" in (r.stdout + r.stderr),
            f"case {n}: aelf {argv[0]} exit {r.returncode}",
        )
    git_log = c.write_git_counter_stub()
    over: list[str] = []
    for stage, rid, fire in PAYLOADS:
        main_calls = _main_git_calls(c, cwd, NO_DB, fire, git_log)
        git_log.write_text("")
        r = fire(c, cwd, {"unset": NO_DB})
        assert r.returncode == 0, (
            f"case {n} {stage}: exit {r.returncode}, main's hook exits 0 on a marker error (CONFIG.md)"
        )
        assert not _counter_files(c.run.root), f"case {n} {stage} wrote a counters line"
        calls = len(git_log.read_text().splitlines())
        if calls > main_calls:  # no more than main's same fire
            over.append(
                f"{stage}/{rid}: {calls} git calls, main's same fire {main_calls}"
            )
    assert not over, f"case {n}: {over}"
