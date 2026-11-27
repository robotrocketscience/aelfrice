"""#2055: `aelf doctor` reads hook telemetry beside the store in use.

The UserPromptSubmit hook and the search-tool hook write their telemetry
next to the store they resolve, `<store folder>/telemetry/`. Doctor used
to look under the project's git folder instead, so with `AELFRICE_DB`
pointing outside the repository it reported `no fires recorded` for a
store that had them.

Every command here is a shipped entry point run as a subprocess from a
git work folder, with HOME, AELFRICE_DB, AELFRICE_USER_DB and
AELFRICE_TRANSCRIPTS_DIR under `tmp_path` and the store outside the work
folder.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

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


@pytest.fixture
def doctor_report(tmp_path: Path) -> tuple[str, Path]:
    work = tmp_path / "work"
    work.mkdir()
    store = tmp_path / "store" / "memory.db"
    env = dict(os.environ)
    env.update({
        "HOME": str(tmp_path / "home"),
        "USERPROFILE": str(tmp_path / "home"),
        "AELFRICE_DB": str(store),
        "AELFRICE_USER_DB": str(tmp_path / "user" / "memory.db"),
        "AELFRICE_TRANSCRIPTS_DIR": str(tmp_path / "transcripts"),
        "AELF_NO_UPDATE_CHECK": "1",
        "AELFRICE_NO_AUTO_INSTALL": "1",
        "AELF_NO_GIT_HOOK_INSTALL": "1",
        "PATH": f"{BIN}{os.pathsep}{os.environ.get('PATH', '')}",
    })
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
    return _run([_bin("aelf"), "doctor"], env, work), tel


def test_doctor_reads_user_prompt_submit_telemetry_beside_the_store(
    doctor_report: tuple[str, Path],
) -> None:
    report, tel = doctor_report
    body = _section(report, "user_prompt_submit_hook telemetry:")
    assert body[0] == f"file: {tel / 'user_prompt_submit.jsonl'}", report
    assert f"fires: {_UPS_FIRES}" in body, report


def test_doctor_reads_search_tool_telemetry_beside_the_store(
    doctor_report: tuple[str, Path],
) -> None:
    report, tel = doctor_report
    body = _section(report, "search_tool_hook telemetry:")
    assert body[0] == f"file: {tel / 'search_tool_hook.jsonl'}", report
    assert f"fires: {_SEARCH_FIRES}" in body, report
