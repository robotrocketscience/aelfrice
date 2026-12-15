"""Stage 0 check S0-03, sealed setup case: hook rows' State text.

S0-03's sealed setup case: setup runs in a sealed fake home.
`aelf setup` runs with HOME,
CODEX_HOME, UV_TOOL_DIR, and UV_TOOL_BIN_DIR inside the case, ~/.local/bin
off PATH, and a `uv` stub first on PATH that must see only
`tool install --force aelfrice`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import _s0 as s  # pyright: ignore[reportMissingImports]
import _scen as sc  # pyright: ignore[reportMissingImports]
import pytest

pytestmark = pytest.mark.timeout(900)

HOOKS = [f"H{i:02d}" for i in range(1, 12)]
CODEX_ON = ["H01", "H02", "H03", "H04", "H07", "H08", "H11"]
CLAUDE_ONLY = ["H06", "H09", "H10", "H05"]
ANTIGRAVITY_ON = ["H01", "H02", "H03", "H04", "H06", "H07", "H10"]
ANTIGRAVITY_CLAUDE_ONLY_OFF = ["H05", "H09"]
ANTIGRAVITY_NOT_REG = ["H08", "H11"]


def _sealed_case(run: s.RunFolder, name: str, *, git: bool = True) -> s.Case:
    c = run.case(name)
    if git:
        c.work = run.root / "git" / f"{name}_work"
        c.work.mkdir(parents=True, exist_ok=True)
        sc.handwritten_git(c.work)
    else:
        c.work = c.dir / "nogit_work"
        c.work.mkdir(parents=True, exist_ok=True)
    (c.home / ".codex").mkdir(parents=True, exist_ok=True)
    c.onboard()
    return c


def _setup(c: s.Case, *args: str) -> None:
    r = sc.sealed_setup(c, *args)
    s.setup_ok(
        r.returncode == 0,
        f"aelf setup {' '.join(args)} exited {r.returncode}: {r.stderr[-400:]}",
    )


def _states(c: s.Case, **kw: Any) -> dict[str, str]:
    g = c.status(**kw).group
    return {h: g.cell(h, "state") for h in HOOKS}


def _settings(c: s.Case) -> Path:
    return c.home / ".claude" / "settings.json"


@pytest.mark.stage0_case("S0-03")
def test_s0_03_sealed_setup_then_unsetup(run: s.RunFolder) -> None:
    c = _sealed_case(run, "s0_03seal")
    _setup(c)
    s.setup_ok(_settings(c).exists(), "setup wrote the user settings file")
    s.setup_ok(
        (c.work / ".git" / "hooks" / "post-commit").exists(),
        "setup wrote the post-commit hook (H11)",
    )
    defaults = {rid: st for rid, _, st in s.row_list()}
    states = _states(c)
    for h in HOOKS:
        assert states[h] == defaults[h], (
            f"{h} after aelf setup: {states[h]!r}, want {defaults[h]!r}"
        )
    r = c.aelf("unsetup")
    s.setup_ok(r.returncode == 0, f"aelf unsetup: {r.stderr[-300:]}")
    after = _states(c)
    for h in HOOKS:
        half = defaults[h].split(", ")[0]
        assert after[h] == f"{half}, not registered", f"{h} after unsetup: {after[h]!r}"


@pytest.mark.stage0_case("S0-03")
def test_s0_03_sealed_setup_project_scope(run: s.RunFolder) -> None:
    c = _sealed_case(run, "s0_03proj")
    _setup(c, "--scope", "project")
    s.setup_ok(
        (c.work / ".claude" / "settings.json").exists(), "project settings file written"
    )
    defaults = {rid: st for rid, _, st in s.row_list()}
    states = _states(c)
    for h in HOOKS:
        assert states[h] == defaults[h], f"{h} after project-scope setup: {states[h]!r}"


@pytest.mark.stage0_case("S0-03")
def test_s0_03_sealed_setup_codex_host(run: s.RunFolder) -> None:
    c = _sealed_case(run, "s0_03codex")
    _setup(c, "--host", "codex")
    hooks_json = c.home / ".codex" / "hooks.json"
    s.setup_ok(hooks_json.exists(), "codex hooks.json written")
    opt = json.loads((c.home / ".aelfrice" / "opt-out-hooks.json").read_text())
    s.setup_ok(
        "claude" in opt.get("opt_out_hosts", []), f"claude in opt_out_hosts: {opt}"
    )
    states = _states(c)
    for h in CODEX_ON:
        assert states[h] == "set on, registered", (
            f"{h} after codex setup: {states[h]!r}"
        )
    for h in CLAUDE_ONLY:
        assert states[h] == "set off, not registered", (
            f"{h} after codex setup: {states[h]!r}"
        )
    r = c.aelf("unsetup", "--host", "codex")
    s.setup_ok(r.returncode == 0, f"unsetup --host codex: {r.stderr[-300:]}")
    after = _states(c)
    for h in CODEX_ON:
        assert after[h].endswith("not registered"), (
            f"{h} after codex unsetup: {after[h]!r}"
        )


@pytest.mark.stage0_case("S0-03")
def test_s0_03_sealed_setup_antigravity_host(run: s.RunFolder) -> None:
    c = _sealed_case(run, "s0_03ag")
    (c.home / ".gemini" / "config").mkdir(parents=True, exist_ok=True)
    _setup(c, "--host", "antigravity")
    hooks_json = c.home / ".gemini" / "config" / "hooks.json"
    s.setup_ok(hooks_json.exists(), "antigravity hooks.json written")
    skill_md = c.home / ".gemini" / "config" / "skills" / "aelf-status" / "SKILL.md"
    s.setup_ok(skill_md.exists(), "antigravity aelf-status SKILL.md written")
    opt = json.loads((c.home / ".aelfrice" / "opt-out-hooks.json").read_text())
    s.setup_ok(
        "claude" in opt.get("opt_out_hosts", []), f"claude in opt_out_hosts: {opt}"
    )
    states = _states(c)
    for h in ANTIGRAVITY_ON:
        assert states[h] == "set on, registered", (
            f"{h} after antigravity setup: {states[h]!r}"
        )
    for h in ANTIGRAVITY_CLAUDE_ONLY_OFF:
        assert states[h] == "set off, not registered", (
            f"{h} after antigravity setup: {states[h]!r}"
        )
    for h in ANTIGRAVITY_NOT_REG:
        assert states[h].endswith("not registered"), (
            f"{h} after antigravity setup: {states[h]!r}"
        )
    r = c.aelf("unsetup", "--host", "antigravity")
    s.setup_ok(r.returncode == 0, f"unsetup --host antigravity: {r.stderr[-300:]}")
    after = _states(c)
    for h in ANTIGRAVITY_ON:
        assert after[h].endswith("not registered"), (
            f"{h} after antigravity unsetup: {after[h]!r}"
        )


@pytest.mark.stage0_case("S0-03")
def test_s0_03_sealed_opt_out_file_cases(run: s.RunFolder) -> None:
    c = _sealed_case(run, "s0_03opt")
    _setup(c, "--no-search-tool")
    opt_path = c.home / ".aelfrice" / "opt-out-hooks.json"
    opt = json.loads(opt_path.read_text())
    s.setup_ok(
        opt.get("opt_out") == ["search_tool"],
        f"opt-out file after --no-search-tool: {opt}",
    )
    assert _states(c)["H06"] == "set off, not registered"
    opt["opt_out"] = ["search_tool", "agent_context"]
    opt_path.write_text(json.dumps(opt))
    st = _states(c, over={"AELFRICE_AGENT_CONTEXT": "1"})
    assert st["H10"].startswith("set off"), (
        f"H10 listed in opt_out with env on: {st['H10']!r}"
    )
    opt_path.write_text("{not json")
    st = _states(c)
    assert st["H06"] == "set on, not registered", (
        f"malformed opt-out file lists nothing: {st['H06']!r}"
    )
    assert st["H10"] == "set on, registered", st["H10"]


@pytest.mark.stage0_case("S0-03")
def test_s0_03_sealed_partly_removed_logger_and_h10_switch(run: s.RunFolder) -> None:
    c = _sealed_case(run, "s0_03part")
    _setup(c)
    path = _settings(c)
    saved = path.read_text()
    s.setup_ok(
        sc.drop_entries(path, "PreCompact", "aelf-transcript-logger") == 1,
        "one H04 entry removed",
    )
    assert _states(c)["H04"] == "set on, not registered"
    path.write_text(saved)
    assert _states(c)["H04"] == "set on, registered"
    assert (
        _states(c, over={"AELFRICE_AGENT_CONTEXT": "0"})["H10"] == "set off, registered"
    )
    s.setup_ok(
        sc.drop_entries(path, "PreToolUse", "aelf-agent-context-hook") >= 1,
        "H10 entry removed",
    )
    assert _states(c)["H10"] == "set on, not registered"


@pytest.mark.stage0_case("S0-03")
def test_s0_03_sealed_hook_env_and_toml_flips(run: s.RunFolder) -> None:
    c = _sealed_case(run, "s0_03hflip")
    _setup(c)
    assert (
        _states(c, over={"AELFRICE_MEMORY_BLOCK": "0"})["H01"] == "set off, registered"
    )
    assert (
        _states(c, over={"AELFRICE_NO_PRE_ISSUE_GUARD": "1"})["H08"]
        == "set off, registered"
    )
    assert (
        _states(c, over={"AELFRICE_MIRROR_CLAUDE_MEMORY": "1"})["H09"]
        == "set on, registered"
    )
    c.write_toml(
        "[memory_block]\nenabled = false\n\n[memory]\nmirror_claude_memory = true\n"
    )
    st = _states(c)
    assert st["H01"] == "set off, registered", st["H01"]
    assert st["H09"] == "set on, registered", st["H09"]
    st = _states(
        c, over={"AELFRICE_MEMORY_BLOCK": "1", "AELFRICE_MIRROR_CLAUDE_MEMORY": "0"}
    )
    assert st["H01"] == "set on, registered", "env on against TOML off"
    assert st["H09"] == "set off, registered", "env off against TOML on"


@pytest.mark.stage0_case("S0-03")
def test_s0_03_sealed_setup_outside_git_h11_not_registered(run: s.RunFolder) -> None:
    c = _sealed_case(run, "s0_03nogit", git=False)
    _setup(c)
    s.setup_ok(not (c.work / ".git").exists(), "no .git in the working folder")
    assert _states(c)["H11"] == "set on, not registered"
