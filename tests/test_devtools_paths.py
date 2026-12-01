"""The path guard every tool in `scripts/devtools/` shares.

`_lib/paths.py` decides which folders a tool may write in. The allowed root
must be a dedicated folder: not `/`, the real home or a folder above it, a
system temp top, a live store location, or a folder inside a git work tree.
Every destination must then resolve under that root and pass
`refuse_live`, which wraps the census guard (`guard.live_reason`) and adds
two rules of its own: no folder between the destination and the root holds
a `.git` entry, and nothing under the real home's host config folders.

Each refusal test asserts the reason, so a test passes only when the guard
it names did the refusing. `tests/fixtures/devtools/<tool>_guards.json` lists
each guard's mutants and the tests that kill them.
"""
from __future__ import annotations

import ast
import json
import os
import pwd
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "scripts" / "devtools"))

from _lib import census, paths  # noqa: E402


def _refusal(fn: Callable[..., object], *args: Any) -> str | None:
    """The refusal message `fn(*args)` raises, or None when it accepts."""
    try:
        fn(*args)
    except paths.PathRefused as exc:
        return str(exc)
    return None


class _Passwd:
    def __init__(self, home: Path) -> None:
        self.pw_dir = str(home)


@pytest.fixture
def fake_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fake account home that `pwd` reports, with HOME left elsewhere."""
    home = tmp_path / "realhome"
    home.mkdir()
    monkeypatch.setattr(pwd, "getpwuid", lambda _uid: _Passwd(home))  # pyright: ignore[reportUnknownLambdaType]
    return home


@pytest.fixture
def root(tmp_path: Path, fake_home: Path) -> Path:
    r = tmp_path / "root"
    r.mkdir()
    return paths.allowed_root(str(r))


def test_paths_real_home_ignores_home(fake_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    decoy = tmp_path / "decoy"
    decoy.mkdir()
    monkeypatch.setenv("HOME", str(decoy))
    assert paths.real_home() == fake_home


def test_paths_missing_account_entry_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_entry(uid: int) -> object:
        raise KeyError(uid)

    monkeypatch.setattr(pwd, "getpwuid", no_entry)
    r = tmp_path / "root"
    r.mkdir()
    why = _refusal(paths.allowed_root, str(r))
    assert why is not None
    assert "account database" in why


def test_paths_root_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(paths.ROOT_ENV, raising=False)
    with pytest.raises(paths.UsageError):
        paths.allowed_root(None)


def test_paths_root_from_environment(tmp_path: Path, fake_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    r = tmp_path / "envroot"
    r.mkdir()
    monkeypatch.setenv(paths.ROOT_ENV, str(r))
    assert paths.allowed_root(None) == Path(os.path.realpath(r))


_TEMP_TOPS = sorted({t for t in (*paths.TEMP_TOPS, tempfile.gettempdir()) if os.path.isdir(t)})


@pytest.mark.parametrize("which", ["/", "fake home", "parent of fake home", *_TEMP_TOPS])
def test_paths_wide_root_refused(tmp_path: Path, fake_home: Path, which: str) -> None:
    named = {"fake home": fake_home, "parent of fake home": tmp_path}
    why = _refusal(paths.allowed_root, str(named.get(which, Path(which))))
    assert why is not None
    assert "wide root" in why


_ABOVE_TEMP = sorted(
    {str(p) for t in _TEMP_TOPS for p in Path(os.path.realpath(t)).parents if p != Path(p.anchor)}
)


@pytest.mark.parametrize("above", _ABOVE_TEMP)
def test_paths_root_above_temp_top_refused(monkeypatch: pytest.MonkeyPatch, above: str) -> None:
    # The account home sits elsewhere, so only the temp rule can refuse these roots.
    monkeypatch.setattr(pwd, "getpwuid", lambda _uid: _Passwd(Path("/nonexistent-account-home")))  # pyright: ignore[reportUnknownLambdaType]
    why = _refusal(paths.allowed_root, above)
    assert why is not None
    assert "system temp folder" in why


@pytest.mark.parametrize("above", _ABOVE_TEMP)
def test_paths_root_above_temp_top_in_another_case_refused(monkeypatch: pytest.MonkeyPatch, above: str) -> None:
    upper = above.upper()
    if not Path(upper).is_dir():
        pytest.skip("the file system tells letter case apart")
    monkeypatch.setattr(pwd, "getpwuid", lambda _uid: _Passwd(Path("/nonexistent-account-home")))  # pyright: ignore[reportUnknownLambdaType]
    why = _refusal(paths.allowed_root, upper)
    assert why is not None
    assert "system temp folder" in why


def test_paths_wide_root_in_another_case_refused(fake_home: Path) -> None:
    upper = Path(str(fake_home).upper())
    if not upper.is_dir():
        pytest.skip("the file system tells letter case apart")
    why = _refusal(paths.allowed_root, str(upper))
    assert why is not None
    assert "wide root" in why


@pytest.mark.parametrize("entry", ["dir", "file"])
def test_paths_root_in_work_tree_refused(tmp_path: Path, fake_home: Path, entry: str) -> None:
    work_tree = tmp_path / "wt"
    (work_tree / "sub" / "root").mkdir(parents=True)
    if entry == "dir":
        (work_tree / ".git").mkdir()
    else:
        (work_tree / ".git").write_text("gitdir: /nowhere\n", encoding="utf-8")
    why = _refusal(paths.allowed_root, str(work_tree / "sub" / "root"))
    assert why is not None
    assert "work tree" in why


def test_paths_root_must_exist(tmp_path: Path, fake_home: Path) -> None:
    why = _refusal(paths.allowed_root, str(tmp_path / "missing"))
    assert why is not None


def test_paths_inside_root_accepted(root: Path) -> None:
    assert paths.resolve_under(root, "a/b") == root / "a" / "b"
    assert paths.resolve_under(root, str(root / "c")) == root / "c"


def test_paths_dotdot_escape_refused(root: Path) -> None:
    why = _refusal(paths.resolve_under, root, "a/../../outside")
    assert why is not None
    assert "outside the allowed root" in why


def test_paths_absolute_outside_refused(root: Path, tmp_path: Path) -> None:
    why = _refusal(paths.resolve_under, root, str(tmp_path / "outside"))
    assert why is not None
    assert "outside the allowed root" in why


def test_paths_symlink_out_of_root_refused(root: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "link").symlink_to(outside, target_is_directory=True)
    why = _refusal(paths.resolve_under, root, "link/x")
    assert why is not None
    assert "outside the allowed root" in why


def test_paths_repo_inside_root_refused(root: Path) -> None:
    # A work-tree file of a repo that sits inside the root. No folder on
    # this path is named `.git` or holds `HEAD` and `objects`, so the census
    # guard passes it, and only the between-check refuses it.
    repo = root / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (repo / ".git" / "objects").mkdir()
    (repo / "src").mkdir()
    target = repo / "src" / "x"
    assert census.guard.live_reason(target) is None
    why = _refusal(paths.resolve_under, root, "repo/src/x")
    assert why is not None
    assert "holds a .git entry" in why


def test_paths_repo_folder_itself_refused(root: Path) -> None:
    (root / "repo" / ".git").mkdir(parents=True)
    why = _refusal(paths.resolve_under, root, "repo")
    assert why is not None
    assert "holds a .git entry" in why


def _live_cases(root: Path, fake_home: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """One path per `guard.live_reason` rule, plus each host folder."""
    cases: dict[str, Path] = {}
    (root / "a" / ".git" / "hooks").mkdir(parents=True)
    cases[".git folder"] = root / "a" / ".git" / "hooks"
    (root / "b" / ".GIT").mkdir(parents=True)
    cases[".git in another case"] = root / "b" / ".GIT" / "config"
    bare = root / "bare"
    (bare / "objects").mkdir(parents=True)
    (bare / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    cases["git dir"] = bare / "refs"
    home = root / "home"
    (home / ".aelfrice").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    cases["$HOME/.aelfrice"] = home / ".aelfrice" / "x"
    (fake_home / ".aelfrice").mkdir()
    cases["account home .aelfrice"] = fake_home / ".aelfrice" / "x"
    (root / "dbstore").mkdir()
    monkeypatch.setenv("AELFRICE_DB", str(root / "dbstore" / "memory.db"))
    cases["AELFRICE_DB folder"] = root / "dbstore" / "copy"
    (root / "userstore").mkdir()
    monkeypatch.setenv("AELFRICE_USER_DB", str(root / "userstore" / "memory.db"))
    cases["AELFRICE_USER_DB folder"] = root / "userstore" / "copy"
    proj = root / "proj"
    (proj / "store").mkdir(parents=True)
    (proj / ".aelfrice.toml").write_text('[store]\npath = "store"\n', encoding="utf-8")
    cases["[store] marker"] = proj / "store" / "x"
    (root / "f").write_text("x", encoding="utf-8")
    os.link(root / "f", root / "g")
    cases["hard link"] = root / "f"
    for name in paths.HOST_DIRS:
        cases[f"real home {name}"] = fake_home / name / "x"
    return cases


def test_paths_live_location_refused(root: Path, fake_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cases = _live_cases(root, fake_home, monkeypatch)
    assert len(cases) == 9 + len(paths.HOST_DIRS)
    for label, path in cases.items():
        assert _refusal(paths.refuse_live, path, root) is not None, label


@pytest.mark.parametrize("name", paths.HOST_DIRS)
def test_paths_host_folder_refused_when_absent(root: Path, fake_home: Path, name: str) -> None:
    assert not (fake_home / name).exists()
    why = _refusal(paths.refuse_live, fake_home / name / "settings.json", root)
    assert why is not None
    assert name in why


@pytest.mark.parametrize("name", [".config", ".local"])
def test_paths_host_xdg_folder_refused(root: Path, fake_home: Path, name: str) -> None:
    # The XDG config, data, and state defaults under the real home.
    (fake_home / name / "devtools").mkdir(parents=True)
    why = _refusal(paths.refuse_live, fake_home / name / "devtools" / "x", root)
    assert why is not None
    assert name in why


@pytest.mark.parametrize("sub", ["", "session", "session/deep"])
def test_paths_transcripts_folder_refused(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sub: str
) -> None:
    transcripts = tmp_path / "active-transcripts"
    (transcripts / "session").mkdir(parents=True)
    monkeypatch.setenv("AELFRICE_TRANSCRIPTS_DIR", str(transcripts))
    why = _refusal(paths.refuse_live, transcripts / sub, root)
    assert why is not None
    assert "AELFRICE_TRANSCRIPTS_DIR" in why


def test_paths_refusal_message_carries_no_path(root: Path, tmp_path: Path) -> None:
    why = _refusal(paths.resolve_under, root, str(tmp_path / "outside-marker"))
    assert why is not None
    assert "outside-marker" not in why


def test_census_imports() -> None:
    package = _REPO / "benchmarks" / "real_store_fire_census"
    for module in (census.guard, census.copy_store, census.copy_token):
        assert module.__file__ is not None
        assert Path(module.__file__).resolve().parent == package
    assert callable(census.guard.live_reason)
    assert callable(census.copy_store.copy_store)
    assert callable(census.copy_token.load)


_TABLES = _REPO / "tests" / "fixtures" / "devtools"


def _test_names(test_file: Path) -> set[str]:
    tree = ast.parse(test_file.read_text(encoding="utf-8"))
    return {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")}


@pytest.mark.parametrize("tool", ["paths", "pinned"])
def test_guard_table_anchors_occur_once(tool: str) -> None:
    """Each mutant's anchor occurs once and each test it names exists, so a stale table fails."""
    table: dict[str, Any] = json.loads((_TABLES / f"{tool}_guards.json").read_text(encoding="utf-8"))
    assert table["tool"] == tool
    mutants: list[dict[str, Any]] = table["mutants"]
    assert mutants
    assert len({m["id"] for m in mutants}) == len(mutants)
    files = {m["file"] for m in mutants}
    texts = {f: (_REPO / f).read_text(encoding="utf-8") for f in files}  # path-filter: scripts/**
    modules = {t.partition("::")[0] for m in mutants for t in m["tests"]}
    names = {module: _test_names(_REPO / module) for module in modules}  # path-filter: tests/**
    for m in mutants:
        assert texts[m["file"]].count(m["old"]) == 1, m["id"]
        assert m["old"] != m["new"], m["id"]
        assert m["kind"] == "anchor", m["id"]
        assert m["break"] in {"call site", "computation"}, m["id"]
        assert m["tests"], m["id"]
        for test_id in m["tests"]:
            module, _, name = test_id.partition("::")
            assert name.split("[")[0] in names[module], (m["id"], test_id)
