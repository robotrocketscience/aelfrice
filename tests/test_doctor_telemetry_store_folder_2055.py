"""#2055: `aelf doctor` reads hook telemetry beside the store in use.

The UserPromptSubmit hook and the search-tool hook write their telemetry
next to the store they resolve, `<store folder>/telemetry/`. Doctor used
to look under the project's git folder instead, so with `AELFRICE_DB` or
a `[store]` marker pointing outside the repository it reported
`no fires recorded` for a store that had them.

Every command here is a shipped entry point run as a subprocess from a
git work folder, with HOME, AELFRICE_DB (or a marker), AELFRICE_USER_DB
and AELFRICE_TRANSCRIPTS_DIR under `tmp_path` and the store outside the
work folder.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from aelfrice.config_discovery import CONFIG_FILENAME
from aelfrice.doctor import diagnose

pytestmark = pytest.mark.timeout(240)

BIN = Path(sys.executable).parent
_PROMPT = "how does the deploy script copy the build folder with rsync"
_UPS_FIRES = 3
_SEARCH_FIRES = 2


def _bin(name: str) -> str:
    path = BIN / name
    if not path.exists() and not path.with_suffix(".exe").exists():
        pytest.fail(f"{name} is not installed beside {sys.executable}")
    return str(path)


def _run(
    cmd: list[str], env: dict[str, str], cwd: Path, payload: str | None = None,
) -> str:
    proc = subprocess.run(
        cmd, input=payload, capture_output=True, text=True,
        encoding="utf-8", errors="replace", env=env, cwd=cwd,
        check=False, timeout=120,
    )
    assert proc.returncode in (0, 1), proc.stderr
    return proc.stdout


def _section(report: str, header: str) -> list[str]:
    lines = report.splitlines()
    start = lines.index(header)
    body: list[str] = []
    for line in lines[start + 1:]:
        if not line.strip():
            break
        body.append(line.strip())
    return body


def _fired_case(
    tmp_path: Path, *, marker: bool,
) -> tuple[dict[str, str], Path, Path]:
    """Seed a store outside a git work folder and fire both hooks there.

    The store is chosen by `AELFRICE_DB`, or with `marker` by a `[store]`
    marker in the work folder and no `AELFRICE_DB`. Returns the env, the
    work folder, and the telemetry folder the hooks wrote to.
    """
    work = tmp_path / "work"
    work.mkdir()
    store = tmp_path / "store" / "memory.db"
    env = {k: v for k, v in os.environ.items() if k != "AELFRICE_DB"}
    env.update({
        "HOME": str(tmp_path / "home"),
        "USERPROFILE": str(tmp_path / "home"),
        "AELFRICE_USER_DB": str(tmp_path / "user" / "memory.db"),
        "AELFRICE_TRANSCRIPTS_DIR": str(tmp_path / "transcripts"),
        "AELF_NO_UPDATE_CHECK": "1",
        "AELFRICE_NO_AUTO_INSTALL": "1",
        "AELF_NO_GIT_HOOK_INSTALL": "1",
        "PATH": f"{BIN}{os.pathsep}{os.environ.get('PATH', '')}",
    })
    if marker:
        (work / CONFIG_FILENAME).write_text(
            f'[store]\npath = "{store.parent.as_posix()}"\n', encoding="utf-8",
        )
    else:
        env["AELFRICE_DB"] = str(store)
    subprocess.run(
        ["git", "init", "-q"], cwd=work, env=env, check=True,
        capture_output=True, timeout=30,
    )
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "README.md").write_text(
        "# Notes\n\nThe deploy script uses rsync to copy the build folder.\n",
        encoding="utf-8",
    )
    _run([_bin("aelf"), "onboard", str(notes)], env, work)
    _run([_bin("aelf"), "lock", "always run the migrations before deploy"],
         env, work)
    for i in range(_UPS_FIRES):
        _run([_bin("aelf-hook")], env, work, json.dumps({
            "session_id": "s2055", "cwd": str(work),
            "hook_event_name": "UserPromptSubmit", "prompt": _PROMPT,
            "prompt_id": f"p{i}",
        }))
    for _ in range(_SEARCH_FIRES):
        _run([_bin("aelf-search-tool-hook")], env, work, json.dumps({
            "session_id": "s2055", "cwd": str(work),
            "hook_event_name": "PreToolUse", "tool_name": "Bash",
            "tool_input": {"command": "grep -rn rsync deploy"},
        }))
    tel = store.parent / "telemetry"
    # The hooks wrote beside the store; a pass is not vacuous.
    ups_rows = (tel / "user_prompt_submit.jsonl").read_text("utf-8")
    search_rows = (tel / "search_tool_hook.jsonl").read_text("utf-8")
    assert len(ups_rows.splitlines()) == _UPS_FIRES
    assert len(search_rows.splitlines()) == _SEARCH_FIRES
    return env, work, tel


def _assert_both_sections(report: str, tel: Path) -> None:
    ups = _section(report, "user_prompt_submit_hook telemetry:")
    assert ups[0] == f"file: {tel / 'user_prompt_submit.jsonl'}", report
    assert f"fires: {_UPS_FIRES}" in ups, report
    search = _section(report, "search_tool_hook telemetry:")
    assert search[0] == f"file: {tel / 'search_tool_hook.jsonl'}", report
    assert f"fires: {_SEARCH_FIRES}" in search, report


@pytest.fixture
def env_db_case(tmp_path: Path) -> tuple[str, Path]:
    env, work, tel = _fired_case(tmp_path, marker=False)
    return _run([_bin("aelf"), "doctor"], env, work), tel


def test_doctor_reads_user_prompt_submit_telemetry_beside_the_store(
    env_db_case: tuple[str, Path],
) -> None:
    report, tel = env_db_case
    body = _section(report, "user_prompt_submit_hook telemetry:")
    assert body[0] == f"file: {tel / 'user_prompt_submit.jsonl'}", report
    assert f"fires: {_UPS_FIRES}" in body, report


def test_doctor_reads_search_tool_telemetry_beside_the_store(
    env_db_case: tuple[str, Path],
) -> None:
    report, tel = env_db_case
    body = _section(report, "search_tool_hook telemetry:")
    assert body[0] == f"file: {tel / 'search_tool_hook.jsonl'}", report
    assert f"fires: {_SEARCH_FIRES}" in body, report


def test_doctor_reads_telemetry_beside_a_marker_store(tmp_path: Path) -> None:
    env, work, tel = _fired_case(tmp_path, marker=True)
    _assert_both_sections(_run([_bin("aelf"), "doctor"], env, work), tel)


def test_doctor_project_root_reads_that_projects_store(tmp_path: Path) -> None:
    """`--project-root` from another folder reads the telemetry beside the
    store a hook fired in that project writes to."""
    env, work, tel = _fired_case(tmp_path, marker=True)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    report = _run(
        [_bin("aelf"), "doctor", "--project-root", str(work)], env, elsewhere,
    )
    _assert_both_sections(report, tel)


def test_an_in_memory_store_has_no_telemetry_sections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An in-memory store has no folder, so doctor reads no telemetry file,
    even from inside a git repository."""
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(
        ["git", "init", "-q"], cwd=repo, check=True, capture_output=True,
        timeout=30,
    )
    monkeypatch.setenv("AELFRICE_DB", ":memory:")
    report = diagnose(
        user_settings=tmp_path / "no-user.json",
        project_root=repo,
        hook_failures_log=tmp_path / "none.log",
        aelfrice_projects_dir=tmp_path / "none",
        store_path=":memory:",
    )
    assert report.search_tool_telemetry_path is None
    assert report.user_prompt_submit_telemetry_path is None


def test_project_root_anchors_a_relative_env_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A relative `AELFRICE_DB` names a store under the folder a hook runs
    in, so `--project-root` from another folder reads the telemetry under
    the project folder, not under doctor's own cwd."""
    work = tmp_path / "work"
    tel = work / "rel" / "telemetry"
    tel.mkdir(parents=True)
    (tel / "user_prompt_submit.jsonl").write_text(
        json.dumps({"total_chars": 10, "n_returned": 1,
                    "n_unique_content_hashes": 1}) + "\n",
        encoding="utf-8",
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("AELFRICE_DB", "rel/memory.db")
    report = diagnose(
        user_settings=tmp_path / "no-user.json",
        project_root=work,
        hook_failures_log=tmp_path / "none.log",
        aelfrice_projects_dir=tmp_path / "none",
        store_path="rel/memory.db",
    )
    assert report.user_prompt_submit_telemetry_path == (
        tel / "user_prompt_submit.jsonl"
    )
    assert report.user_prompt_submit_telemetry is not None
    assert report.user_prompt_submit_telemetry.fire_count == 1


@pytest.mark.parametrize(("name", "row"), [
    ("search_tool_hook.jsonl", {"latency_ms": [], "injected_l0": 1}),
    ("user_prompt_submit.jsonl", {"total_chars": [], "n_returned": 1}),
])
@pytest.mark.parametrize("unreadable", [False, True])
def test_unusable_telemetry_is_reported_not_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    name: str, row: dict[str, object], unreadable: bool,
) -> None:
    """A telemetry file doctor cannot read, or a row whose number field
    holds a list, marks that section corrupt; doctor still returns a
    report."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    store = tmp_path / "store" / "memory.db"
    path = store.parent / "telemetry" / name
    if unreadable:
        path.mkdir(parents=True)
    else:
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    report = diagnose(
        user_settings=tmp_path / "no-user.json",
        hook_failures_log=tmp_path / "none.log",
        aelfrice_projects_dir=tmp_path / "none",
        store_path=str(store),
    )
    if name.startswith("search"):
        assert report.search_tool_telemetry_corrupt
    else:
        assert report.user_prompt_submit_telemetry_corrupt
