"""Tests for #2087: git lookup timeout must never silently open the global store."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from aelfrice import db_paths, transcript_logger
from aelfrice.config_discovery import CONFIG_FILENAME


def _git_init(path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(path)], check=True, timeout=30)


def _commit_seed(repo: Path) -> None:
    (repo / "README").write_text("seed\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, timeout=30)
    subprocess.run(
        [
            "git",
            "-c",
            "user.email=t@t",
            "-c",
            "user.name=t",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-q",
            "-m",
            "seed",
        ],
        cwd=repo,
        check=True,
        timeout=30,
    )


@pytest.fixture()
def repo_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("AELFRICE_DB", raising=False)
    monkeypatch.delenv("AELFRICE_TRANSCRIPTS_DIR", raising=False)
    for var in db_paths._GIT_DISCOVERY_ENV:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(db_paths, "DEFAULT_DB_DIR", home / ".aelfrice")
    monkeypatch.setattr(
        transcript_logger,
        "LEGACY_TRANSCRIPTS_DIR",
        home / ".aelfrice" / "transcripts",
    )
    db_paths.clear_git_common_dir_cache()

    repo = tmp_path / "repo"
    repo.mkdir()
    _git_init(repo)
    return repo, home


@pytest.mark.timeout(60)
def test_timeout_inside_repo_never_falls_back_to_global_store(
    repo_env: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo, home = repo_env
    monkeypatch.chdir(repo)

    def timeout_run(*_args: object, **_kwargs: object) -> object:
        raise subprocess.TimeoutExpired(["git", "rev-parse"], 5)

    monkeypatch.setattr(db_paths.subprocess, "run", timeout_run)

    expected_git = (repo / ".git").resolve()
    expected_db = expected_git / "aelfrice" / "memory.db"
    global_db = home / ".aelfrice" / "memory.db"

    sel = db_paths.resolve_store()
    assert sel.rule == db_paths.STORE_RULE_GIT
    assert sel.path == expected_db
    assert sel.path != global_db
    assert db_paths.db_path() == expected_db
    assert transcript_logger.transcripts_dir() == expected_git / "aelfrice" / "transcripts"
    assert db_paths.repository_store_path(repo) == expected_db
    assert db_paths.repo_identity() == db_paths._identity_from_git_common_dir(expected_git)


@pytest.mark.timeout(60)
def test_timeout_inside_worktree_resolves_common_dir_and_git_marker(
    repo_env: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo, home = repo_env
    _commit_seed(repo)
    wt = tmp_path / "wt-feature"
    subprocess.run(
        ["git", "worktree", "add", "-q", "-b", "feature", str(wt)],
        cwd=repo,
        check=True,
        timeout=30,
    )
    monkeypatch.chdir(wt)

    def timeout_run(*_args: object, **_kwargs: object) -> object:
        raise subprocess.TimeoutExpired(["git", "rev-parse"], 5)

    monkeypatch.setattr(db_paths.subprocess, "run", timeout_run)

    expected_git = (repo / ".git").resolve()
    sel = db_paths.resolve_store()
    assert sel.rule == db_paths.STORE_RULE_GIT
    assert sel.path == expected_git / "aelfrice" / "memory.db"
    assert sel.path != home / ".aelfrice" / "memory.db"

    # A git:<name> store marker also succeeds rather than claiming "not in a repo".
    (wt / CONFIG_FILENAME).write_text('[store]\npath = "git:team"\n', encoding="utf-8")
    marked = db_paths.resolve_store()
    assert marked.rule == db_paths.STORE_RULE_MARKER
    assert marked.path == expected_git / "aelfrice" / "stores" / "team" / "memory.db"


@pytest.mark.timeout(60)
def test_timeout_with_git_discovery_env_raises_instead_of_global_fallback(
    repo_env: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo, _ = repo_env
    monkeypatch.setenv("GIT_DIR", str(repo / ".git"))
    monkeypatch.chdir(repo)

    def timeout_run(*_args: object, **_kwargs: object) -> object:
        raise subprocess.TimeoutExpired(["git", "rev-parse"], 5)

    monkeypatch.setattr(db_paths.subprocess, "run", timeout_run)

    with pytest.raises(db_paths.GitLookupTimeoutError, match="timed out"):
        db_paths.resolve_store()
    with pytest.raises(db_paths.GitLookupTimeoutError, match="timed out"):
        db_paths.db_path()


def test_git_lookup_timeout_scales_with_test_timeout_scale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_timeouts: list[object] = []

    def capture_run(*_args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen_timeouts.append(kwargs.get("timeout"))
        return subprocess.CompletedProcess(["git"], 128, "", "not a git repository (or any")

    monkeypatch.setattr(db_paths.subprocess, "run", capture_run)

    monkeypatch.delenv("AELF_TEST_TIMEOUT_SCALE", raising=False)
    assert db_paths._git_lookup_timeout() == db_paths.GIT_LOOKUP_TIMEOUT_SECONDS

    monkeypatch.setenv("AELF_TEST_TIMEOUT_SCALE", "4")
    assert db_paths._git_lookup_timeout() == db_paths.GIT_LOOKUP_TIMEOUT_SECONDS * 4

    db_paths._lookup_git_common_dir()
    db_paths.git_folder_state()
    assert seen_timeouts == [
        db_paths.GIT_LOOKUP_TIMEOUT_SECONDS * 4,
        db_paths.GIT_LOOKUP_TIMEOUT_SECONDS * 4,
    ]
