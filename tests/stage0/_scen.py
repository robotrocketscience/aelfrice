"""Scenario builders shared by the stage 0 checks (shipped commands only)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import _s0 as s  # pyright: ignore[reportMissingImports]

ZERO_HASH = "0" * 40


def stage_fire(c: s.Case, stage: str, n: int = 0, **kw: Any) -> Any:
    """One fire of a counter stage's hook binary on its S0-17 payload."""
    sid = kw.pop("sid", f"s-{stage.lower()}")
    if stage == "K01":
        return c.fire("aelf-hook", "UserPromptSubmit", f"{s.QUERY} {n}", sid=sid, **kw)
    if stage == "K02":
        return c.fire(
            "aelf-transcript-logger",
            "UserPromptSubmit",
            f"turn {n} asks about the migration check",
            sid=sid,
            prompt_id=f"{sid}-u{n}",
            **kw,
        )
    if stage == "K03":
        return c.fire("aelf-session-start-hook", "SessionStart", sid=sid, **kw)
    if stage == "K04":
        return c.fire("aelf-stop-hook", "Stop", f"done {n}", sid=sid, **kw)
    if stage == "K05":
        return c.fire(
            "aelf-search-tool-hook",
            "PreToolUse:Bash",
            "grep -rn migration .",
            sid=f"{sid}-{n}",
            **kw,
        )
    if stage == "K06":
        return c.fire(
            "aelf-agent-context-hook",
            "PreToolUse:Agent",
            "look into the migration check",
            sid=sid,
            **kw,
        )
    if stage == "K07":
        return c.fire(
            "aelf-pre-issue-hook",
            "PreToolUse:Bash",
            "gh issue create --title probe --body x",
            sid=sid,
            **kw,
        )
    if stage == "K08":
        mem = memory_file(c)
        return c.fire(
            "aelf-claude-memory-mirror",
            "PostToolUse:Write",
            f"Remember the migration check note {n}.",
            sid=sid,
            payload_extra={"file_path": str(mem)},
            **kw,
        )
    if stage == "K09":
        return c.fire("aelf-pre-compact-hook", "PreCompact", sid=sid, **kw)
    if stage == "K10":
        repo = kw.pop("cwd", None) or commit_repo(c)
        return c.run_cmd(
            [str(s.BIN / "aelf-commit-ingest"), "--git-hook", ZERO_HASH], cwd=repo, **kw
        )
    raise AssertionError(stage)


STAGE_ROW = {
    "K01": "H01",
    "K02": "H04",
    "K03": "H02",
    "K04": "H03",
    "K05": "H07",
    "K06": "H10",
    "K07": "H08",
    "K08": "H09",
    "K09": "H05",
    "K10": "H11",
}
STAGE_ENV = {"K08": {"AELFRICE_MIRROR_CLAUDE_MEMORY": "1"}}


def memory_file(c: s.Case) -> Path:
    d = c.home / ".claude" / "projects" / "p1" / "memory"
    d.mkdir(parents=True, exist_ok=True)
    f = d / "note.md"
    f.write_text("Remember the migration check note.\n")
    return f


def commit_repo(c: s.Case) -> Path:
    repo = c.run.root / "git" / f"{c.name}_repo"
    if not (repo / ".git").exists():
        repo.mkdir(parents=True, exist_ok=True)
        c.git_init(repo)
    return repo


def handwritten_git(folder: Path) -> None:
    """The `.git` layout S0-03's sealed case writes without a `git` command."""
    g = folder / ".git"
    for sub in ("objects", "refs/heads", "hooks"):
        (g / sub).mkdir(parents=True, exist_ok=True)
    (g / "HEAD").write_text("ref: refs/heads/main\n")


def logger_turn(c: s.Case, sid: str, n: int, **kw: Any) -> None:
    """One turn through the shipped transcript logger: a user and an assistant line."""
    a = c.fire(
        "aelf-transcript-logger",
        "UserPromptSubmit",
        f"turn {n} asks about the migration check in {sid}",
        sid=sid,
        prompt_id=f"{sid}-u{n}",
        **kw,
    )
    b = c.fire(
        "aelf-transcript-logger",
        "Stop",
        f"turn {n} answer about the migration check in {sid}",
        sid=sid,
        prompt_id=f"{sid}-a{n}",
        **kw,
    )
    s.setup_ok(
        a.returncode == 0 and b.returncode == 0,
        f"logger exits 0 ({a.returncode}, {b.returncode})",
    )


def turn_roles(path: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in s.jsonl(path):
        role = str(r.get("role"))
        out[role] = out.get(role, 0) + 1
    return out


def peer_store(c: s.Case) -> Path:
    """A peer store holding one global belief, named in a knowledge_deps.json."""
    peer = c.dir / "peer"
    peer.mkdir(exist_ok=True)
    pdb = peer / "memory.db"
    r = c.aelf("onboard", str(c.fix), over={"AELFRICE_DB": str(pdb)})
    s.setup_ok(r.returncode == 0, f"peer onboard: {r.stderr}")
    ids = c.belief_ids("%migration%", db=pdb)
    s.setup_ok(ids, "the peer holds a migration belief")
    r = c.aelf(
        "promote", ids[0], "--to-scope", "global", over={"AELFRICE_DB": str(pdb)}
    )
    s.setup_ok(r.returncode == 0, f"promote to global: {r.stderr}")
    deps = c.work / "knowledge_deps.json"
    deps.write_text(
        json.dumps({"version": 1, "deps": [{"name": "peer", "path": str(pdb)}]}) + "\n"
    )
    c.stores_used.add(pdb)
    return deps


def peer_env(deps: Path) -> dict[str, str]:
    return {"AELFRICE_KNOWLEDGE_DEPS": str(deps)}


def b02_candidate(c: s.Case, sid: str, n: int) -> str:
    """Onboard one fresh note under the Stop session and confirm it (S0-07 B02)."""
    note = c.dir / f"b02note{n}"
    note.mkdir(exist_ok=True)
    (note / "README.md").write_text(
        f"We pin the build cache key {n} to the lockfile hash for every release.\n"
    )
    before = set(c.belief_ids())
    r = c.aelf("onboard", str(note), over={"AELF_SESSION_ID": sid})
    s.setup_ok(r.returncode == 0, f"onboard candidate note: {r.stderr}")
    new = [b for b in c.belief_ids() if b not in before]
    s.setup_ok(new, "the candidate note made a belief")
    # ACCEPTANCE.md:163 (r19): `aelf onboard` doesn't take AELF_SESSION_ID, so the
    # harness sets the new belief's session to the Stop session in the temp store.
    con = sqlite3.connect(str(c.db))
    try:
        con.execute("update beliefs set session_id = ? where id = ?", (sid, new[0]))
        con.commit()
    finally:
        con.close()
    for _ in range(3):
        r = c.aelf("confirm", new[0])
        s.setup_ok(r.returncode == 0, f"confirm candidate: {r.stderr}")
    return new[0]


def sealed_setup(c: s.Case, *args: str, cwd: Path | None = None) -> Any:
    """`aelf setup` in the sealed fake home with a `uv` stub (ruling 4)."""
    log = c.write_uv_stub()
    r = c.aelf("setup", *args, cwd=cwd)
    calls = log.read_text().splitlines() if log.exists() else []
    s.setup_ok(
        all(ln == "tool install --force aelfrice" for ln in calls),
        f"uv stub calls: {calls}",
    )
    return r


def settings_entries(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def drop_entries(
    path: Path, event: str, needle: str, matcher: str | None = None
) -> int:
    """Remove hook entries for `event` whose command holds `needle`."""
    data = json.loads(path.read_text())
    groups: list[dict[str, Any]] = data.get("hooks", {}).get(event, [])
    removed = 0
    keep: list[dict[str, Any]] = []
    for grp in groups:
        if matcher is not None and grp.get("matcher") != matcher:
            keep.append(grp)
            continue
        hooks = [
            h for h in grp.get("hooks", []) if needle not in str(h.get("command", ""))
        ]
        removed += len(grp.get("hooks", [])) - len(hooks)
        if hooks:
            keep.append({**grp, "hooks": hooks})
    data["hooks"][event] = keep
    path.write_text(json.dumps(data, indent=2))
    return removed
