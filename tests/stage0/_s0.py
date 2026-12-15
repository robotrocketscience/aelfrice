"""Shared harness for the stage 0 feature status acceptance tests.

Every command here runs a shipped entry
point (the `aelf` CLI or a hook console script from `[project.scripts]`)
as a subprocess, on a temp store under the test's `tmp_path`.

Each subprocess gets an environment built from nothing: HOME, the store
paths, the transcripts folder, TMPDIR, CODEX_HOME, CLAUDE_CONFIG_DIR, the
uv tool folders, and the XDG folders all sit inside the case folder. No
GIT_* variable and no PYTHONPATH is passed, except PYTHONPATH for the
fires that load the test shim. HOME is never unset.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: lsof's path: /usr/sbin on macOS, /usr/bin on Ubuntu, so look it up.
LSOF = shutil.which("lsof") or "/usr/sbin/lsof"

HERE = Path(__file__).resolve().parent
BIN = Path(sys.executable).parent
SHIM = HERE / "shim"
FIXTURES = HERE / "fixtures"
NOTES = FIXTURES / "notes.md"
ROW_LIST = FIXTURES / "row_list.tsv"
LOCK_TEXT = "Always run the migration check before a schema change."
QUERY = "how do we run the migration check"
MISS = "zebra quantum lattice"
CMD_TIMEOUT = 120.0

COLUMNS = (
    "id",
    "name",
    "state",
    "ran",
    "delivered",
    "finished",
    "matched while off",
    "mark",
)
HEADER_LINE = (
    "id | name | state | ran | delivered | finished | matched while off | mark"
)
HELPER_ROWS = ("B01", "B02", "B05")
OOR_BOTH: dict[str, str] = {
    "B08": "network call",
    "G01": "a log",
    "G02": "a log",
    "G03": "a log",
}
OOR_BOTH.update({f"C{i:02d}": "a setting" for i in range(1, 13)})
OOR_DELIVERED = {
    "H05": "no PreCompact record",
    "H11": "stores nothing",
    "L07": "no eigenbasis",
    "P09": "a mode",
}

STAGE_BIN = {
    "K01": "aelf-hook",
    "K02": "aelf-transcript-logger",
    "K03": "aelf-session-start-hook",
    "K04": "aelf-stop-hook",
    "K05": "aelf-search-tool-hook",
    "K06": "aelf-agent-context-hook",
    "K07": "aelf-pre-issue-hook",
    "K08": "aelf-claude-memory-mirror",
    "K09": "aelf-pre-compact-hook",
    "K10": "aelf-commit-ingest",
}
STAGE_SETTING = {
    f"K{i:02d}": (f"AELFRICE_COUNTERS_K{i:02d}", f"k{i:02d}") for i in range(1, 12)
}
STAGE_SETTING["L15"] = ("AELFRICE_COUNTERS_L15", "l15")
K01_ROWS = (
    ["H01"]
    + [f"L{i:02d}" for i in range(1, 15)]
    + ["L16", "L17", "L18"]
    + [f"P{i:02d}" for i in range(1, 15)]
    + ["P16", "P17", "P18", "A01", "A02", "A03", "A04", "F01", "F04", "F05"]
)
STAGE_ROWS = {
    "K01": K01_ROWS,
    "K02": ["H04", "W04", "W05", "B01"],
    "K03": ["H02", "B05", "B06", "B07"],
    "K04": ["H03", "P15", "B02", "B03", "B04"],
    "K05": ["H06", "H07"],
    "K06": ["H10"],
    "K07": ["H08"],
    "K08": ["H09"],
    "K09": ["H05"],
    "K10": ["H11"],
    "K11": ["W01", "W02", "W03"],
}
DATE = r"\d{4}-\d{2}-\d{2}"
_COUNT = re.compile(rf"(\d+)(?: \(({DATE})\.\.({DATE})\))?")


def row_list() -> list[tuple[str, str, str]]:
    out: list[tuple[str, str, str]] = []
    for line in ROW_LIST.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            rid, name, state = line.split("\t")
            out.append((rid, name, state))
    return out


def utc_today() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%d")


def utc_date_days_ago(days: float) -> str:
    return (dt.datetime.now(dt.UTC) - dt.timedelta(days=days)).strftime("%Y-%m-%d")


def pick_tz() -> str:
    """A zone whose local date differs from the UTC date now."""
    return "Etc/GMT+12" if dt.datetime.now(dt.UTC).hour < 12 else "Pacific/Kiritimati"


# ---------------------------------------------------------------- cells


def count_of(cell: str) -> int | None:
    if isinstance(cell, AnyStr):
        return AnyInt(0)
    m = _COUNT.fullmatch(cell)
    return int(m.group(1)) if m else None


def cell_dates(cell: str) -> tuple[str, str] | None:
    if isinstance(cell, AnyStr):
        return (AnyStr(""), AnyStr(""))
    m = _COUNT.fullmatch(cell)
    if not m or m.group(2) is None:
        return None
    return (m.group(2), m.group(3))


def is_bare(cell: str) -> bool:
    if isinstance(cell, AnyStr):
        return True
    return re.fullmatch(r"\d+", cell) is not None


def assert_count(cell: str, n: int, what: str) -> None:
    got = count_of(cell)
    assert got == n, f"{what}: expected count {n}, got cell {cell!r}"


def assert_dated(
    cell: str, n: int, what: str, frm: str | None = None, to: str | None = None
) -> None:
    assert_count(cell, n, what)
    d = cell_dates(cell)
    assert d is not None, f"{what}: expected a dated cell, got {cell!r}"
    if frm is not None:
        assert d[0] == frm, f"{what}: expected <from> {frm}, got {cell!r}"
    if to is not None:
        assert d[1] == to, f"{what}: expected <to> {to}, got {cell!r}"


def assert_bare(cell: str, n: int, what: str) -> None:
    if isinstance(cell, AnyStr):
        return
    assert cell == str(n), f"{what}: expected bare {n}, got {cell!r}"


# ---------------------------------------------------------------- setup probe

PROBE = os.environ.get("AELF_S0_SETUP_PROBE") == "1"
"""Setup-probe mode, for running the setups on main only.

With `AELF_S0_SETUP_PROBE=1` in the pytest process, a status output with no
table parses to a stand-in whose cells compare equal to anything, so a test
runs on through its setup steps. Only `SETUP:` failures mean anything in
that mode. It is never set in a gate run.
"""


class AnyStr(str):
    __hash__ = str.__hash__

    def __eq__(self, other: object) -> bool:
        return True

    def __ne__(self, other: object) -> bool:
        return False

    def startswith(self, *a: Any, **k: Any) -> bool:  # type: ignore[override]
        return True

    def endswith(self, *a: Any, **k: Any) -> bool:  # type: ignore[override]
        return True

    def __contains__(self, other: object) -> bool:  # type: ignore[override]
        return True


class AnyInt(int):
    __hash__ = int.__hash__

    def __eq__(self, other: object) -> bool:
        return True

    def __ne__(self, other: object) -> bool:
        return False

    def __lt__(self, other: object) -> bool:
        return True

    def __le__(self, other: object) -> bool:
        return True

    def __gt__(self, other: object) -> bool:
        return True

    def __ge__(self, other: object) -> bool:
        return True


class AnyList(list[Any]):
    def __eq__(self, other: object) -> bool:
        return True

    def __ne__(self, other: object) -> bool:
        return False

    def __getitem__(self, i: Any) -> Any:  # type: ignore[override]
        return AnyStr("")

    def count(self, x: Any) -> int:  # type: ignore[override]
        return AnyInt(1)


def _probe_status(text: str, stderr: str, rc: int) -> Status:
    g = Group(path=AnyStr(""), raw_header=AnyStr(""))
    g.column_line = AnyStr("")
    g.order = AnyList()
    g.missing = True
    g.row = lambda rid: Row(raw=AnyStr(""), cells=AnyList())  # type: ignore[method-assign]
    g.cell = lambda rid, col: AnyStr("")  # type: ignore[method-assign]
    st = Status(text, stderr, rc, AnyList(), AnyStr(""), [g], AnyStr(""), AnyList())
    st.by_path = lambda path: g  # type: ignore[method-assign]
    return st


# ---------------------------------------------------------------- status parse


def split_cells(line: str) -> list[str]:
    """Split a table line on ` | ` that isn't escaped."""
    cells: list[str] = []
    cur: list[str] = []
    i = 0
    while i < len(line):
        ch = line[i]
        if ch == "\\" and i + 1 < len(line):
            cur.append(line[i : i + 2])
            i += 2
            continue
        if line.startswith(" | ", i):
            cells.append("".join(cur))
            cur = []
            i += 3
            continue
        cur.append(ch)
        i += 1
    cells.append("".join(cur))
    return cells


def escape(text: str) -> str:
    out = text.replace("\\", "\\\\").replace("|", "\\|").replace("\t", "\\t")
    out = out.replace("\n", "\\n").replace("\r", "\\r")
    if out.startswith(" "):
        out = "\\x20" + out[1:]
    if out.endswith(" "):
        out = out[:-1] + "\\x20"
    return out


def unescape(text: str) -> str:
    out: list[str] = []
    i = 0
    table = {"\\": "\\", "|": "|", "t": "\t", "n": "\n", "r": "\r"}
    while i < len(text):
        if text[i] == "\\" and i + 1 < len(text):
            if text.startswith("x20", i + 1):
                out.append(" ")
                i += 4
                continue
            nxt = text[i + 1]
            if nxt in table:
                out.append(table[nxt])
                i += 2
                continue
        out.append(text[i])
        i += 1
    return "".join(out)


@dataclass
class Row:
    raw: str
    cells: list[str]

    def __getitem__(self, col: str) -> str:
        return self.cells[COLUMNS.index(col)]

    @property
    def id(self) -> str:
        return self.cells[0]


@dataclass
class Group:
    path: str
    raw_header: str
    missing: bool = False
    column_line: str = ""
    rows: dict[str, Row] = field(default_factory=dict)
    order: list[str] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)

    def row(self, rid: str) -> Row:
        assert rid in self.rows, f"row {rid} missing from group {self.path!r}"
        return self.rows[rid]

    def cell(self, rid: str, col: str) -> str:
        return self.row(rid)[col]


@dataclass
class Status:
    text: str
    stderr: str
    rc: int
    head: list[str]
    features_line: str
    groups: list[Group]
    user_line: str | None
    extra: list[str]

    @property
    def group(self) -> Group:
        assert self.groups, f"no store group in status output:\n{self.text}"
        return self.groups[0]

    def by_path(self, path: str | Path) -> Group:
        for g in self.groups:
            if g.path == str(path):
                return g
        raise AssertionError(
            f"no group for {path}; groups: {[g.path for g in self.groups]}"
        )


def parse_status(text: str, stderr: str, rc: int) -> Status:
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    idx = next(
        (i for i, ln in enumerate(lines) if ln.startswith("features: last 7 days to ")),
        None,
    )
    if idx is None and PROBE:
        return _probe_status(text, stderr, rc)
    assert idx is not None, (
        f"no feature table in `aelf status` output (exit {rc}):\n{text}\n{stderr}"
    )
    head = lines[:idx]
    groups: list[Group] = []
    user_line: str | None = None
    extra: list[str] = []
    cur: Group | None = None
    for ln in lines[idx + 1 :]:
        m = re.fullmatch(r"== (.*) ==", ln)
        if m:
            cur = Group(path=unescape(m.group(1)), raw_header=ln)
            groups.append(cur)
            continue
        if ln.startswith("user store: "):
            user_line = ln
            cur = None
            continue
        if ln == "":
            cur = None
            extra.append(ln)
            continue
        if cur is None:
            extra.append(ln)
            continue
        cur.lines.append(ln)
        if ln == "store missing" and not cur.column_line:
            cur.missing = True
            continue
        if not cur.column_line:
            cur.column_line = ln
            continue
        raw = split_cells(ln)
        cells = [unescape(c.rstrip(" ")) for c in raw]
        row = Row(raw=ln, cells=cells)
        cur.rows[cells[0]] = row
        cur.order.append(cells[0])
    return Status(text, stderr, rc, head, lines[idx], groups, user_line, extra)


# ---------------------------------------------------------------- payloads


def payload(
    event: str,
    cwd: Path,
    sid: str,
    text: str,
    prompt_id: str | None = None,
    **extra: Any,
) -> str:
    pid = prompt_id or f"p-{sid}-{sum(map(ord, text))}"
    p: dict[str, Any] = {
        "session_id": sid,
        "hook_event_name": event,
        "cwd": str(cwd),
        "transcript_path": str(cwd / "t.jsonl"),
        "prompt_id": pid,
    }
    if event == "UserPromptSubmit":
        p["prompt"] = text
    elif event == "Stop":
        p["stop_hook_active"] = False
        p["last_assistant_message"] = text
    elif event == "SessionStart":
        p["source"] = extra.pop("source", "startup")
    elif event in ("PreCompact", "PostCompact"):
        p["trigger"] = "auto"
    elif event == "PreToolUse:Bash":
        p.update(
            hook_event_name="PreToolUse", tool_name="Bash", tool_input={"command": text}
        )
    elif event == "PreToolUse:Grep":
        p.update(
            hook_event_name="PreToolUse",
            tool_name="Grep",
            tool_input={"pattern": text, "path": str(cwd)},
        )
    elif event == "PreToolUse:Agent":
        p.update(
            hook_event_name="PreToolUse",
            tool_name="Agent",
            tool_input={"prompt": text, "description": "probe"},
        )
    elif event == "PreToolUse:Write":
        target = extra.pop("file_path", str(cwd / "notes.txt"))
        p.update(
            hook_event_name="PreToolUse",
            tool_name="Write",
            tool_input={"file_path": target, "content": text},
        )
    elif event == "PostToolUse:Write":
        target = extra.pop("file_path", str(cwd / "notes.txt"))
        p.update(
            hook_event_name="PostToolUse",
            tool_name="Write",
            tool_input={"file_path": target, "content": text},
            tool_response={"filePath": target, "success": True},
        )
    p.update(extra)
    return json.dumps(p)


# ---------------------------------------------------------------- jsonl readers


def jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def hook_timing_row(path: Path, stage: str, start: int = 0) -> dict[str, Any]:
    """The one timing line the stage's hook run wrote after line `start`.

    Detached helpers (sidecar_warm and the others) write their own lines to
    the same file, with `join_ms` and `trim_ms` always null, and a helper's
    line can land after the hook's, so the last line isn't always the hook's.
    A missing hook line fails the test.
    """
    name = STAGE_BIN[stage]
    rows = [r for r in jsonl(path)[start:] if r.get("hook") == name]
    assert len(rows) == 1, f"{stage}: {len(rows)} {name} timing lines, want 1: {rows}"
    return rows[0]


def audit_rows(
    store_dir: Path, hook: str | None = None, *, with_rotated: bool = True
) -> list[dict[str, Any]]:
    rows = jsonl(store_dir / "hook_audit.jsonl")
    if with_rotated:
        rows = jsonl(store_dir / "hook_audit.jsonl.1") + rows
    return [r for r in rows if hook is None or r.get("hook") == hook]


def delivering(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in rows if r.get("rendered_block")]


def counter_lines(
    store_dir: Path, feature: str | None = None, event: str | None = None
) -> list[dict[str, Any]]:
    rows = jsonl(store_dir / "feature_counters.jsonl")
    return [
        r
        for r in rows
        if (feature is None or r.get("feature") == feature)
        and (event is None or r.get("event") == event)
    ]


def ts_date(value: Any) -> str:
    """UTC date of a `ts` or `timestamp` value (ISO text or epoch seconds)."""
    if isinstance(value, (int, float)):
        return dt.datetime.fromtimestamp(float(value), dt.UTC).strftime("%Y-%m-%d")
    text = str(value)
    try:
        parsed = dt.datetime.fromisoformat(text)
    except ValueError:
        return text[:10]
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.UTC)
    return parsed.astimezone(dt.UTC).strftime("%Y-%m-%d")


def ts_seconds(value: Any) -> int:
    if isinstance(value, (int, float)):
        return int(value)
    parsed = dt.datetime.fromisoformat(str(value))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.UTC)
    return int(parsed.timestamp())


STEPS_KEY = "steps"
BLOCK_STEPS_KEY = "block_steps"
"""Step-label keys, as the build writes them.

`steps` sits on each record of a `user_prompt_submit` row's `beliefs` list and
`block_steps` on the row; both are sorted lists of row ID strings, written
only with C01 on.
"""


def main_bin() -> Path:
    """Main a1087964a's console-script folder, from `AELF_S0_MAIN_BIN`."""
    value = os.environ.get("AELF_S0_MAIN_BIN", "")
    if not value:
        raise AssertionError(
            "AELF_S0_MAIN_BIN is unset: set it to the bin folder of an environment "
            "installed from main a1087964a, as in "
            "`AELF_S0_MAIN_BIN=<main venv>/bin uv run pytest tests/stage0`; "
            "the main half of this check must not run through the build's binaries; "
            "a test that reaches this needs @pytest.mark.stage0_main, which skips it "
            "when AELF_S0_MAIN_BIN is unset"
        )
    return Path(value)


def belief_steps(row: dict[str, Any], tag: str) -> bool:
    """True when a belief record of the audit row lists `tag` in its `steps`."""
    return any(
        tag in (b.get(STEPS_KEY) or [])
        for b in row.get("beliefs") or []
        if isinstance(b, dict)
    )


def block_steps(row: dict[str, Any], tag: str) -> bool:
    """True when the audit row's `block_steps` lists `tag`."""
    return tag in (row.get(BLOCK_STEPS_KEY) or [])


def carries_tag(obj: Any, tag: str) -> bool:
    """True when the audit row `obj` carries `tag` in `steps` or `block_steps`."""
    if isinstance(obj, dict):
        return belief_steps(obj, tag) or block_steps(obj, tag)
    return False


def tagged_rows(store_dir: Path, tag: str) -> int:
    rows = delivering(audit_rows(store_dir, "user_prompt_submit"))
    return sum(
        1
        for r in rows
        if carries_tag({k: v for k, v in r.items() if k != "rendered_block"}, tag)
    )


def db_query(db: Path, sql: str, args: Sequence[Any] = ()) -> list[tuple[Any, ...]]:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        return list(con.execute(sql, args))
    finally:
        con.close()


# ---------------------------------------------------------------- run folder


class RunFolder:
    """One run folder: the test's tmp_path. Cases live under it."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.cases: list[Case] = []
        (self.root / "git").mkdir(parents=True, exist_ok=True)

    def case(self, name: str) -> Case:
        c = Case(self, name)
        self.cases.append(c)
        return c

    def git_dir(self, name: str) -> Path:
        d = self.root / "git" / name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def preflight(self) -> None:
        """The run folder's launch refusals, as asserts."""
        r = subprocess.run(
            ["/usr/bin/git", "-C", str(self.root), "rev-parse", "--git-dir"],
            capture_output=True,
            text=True,
            env={"PATH": "/usr/bin:/bin", "HOME": str(self.root)},
            timeout=30,
            check=False,
        )
        assert r.returncode != 0, f"run folder {self.root} is inside a git repository"
        p = self.root
        while True:
            assert not (p / ".aelfrice.toml").exists(), (
                f".aelfrice.toml above the run folder at {p}"
            )
            if p.parent == p:
                break
            p = p.parent

    def seal_findings(self) -> list[str]:
        out: list[str] = []
        gitroot = self.root / "git"
        for dirpath, dirnames, filenames in os.walk(self.root):
            here = Path(dirpath)
            if (".git" in dirnames or ".git" in filenames) and gitroot not in (
                here,
                *here.parents,
            ):
                out.append(str(here / ".git"))
            if here == gitroot:
                dirnames[:] = []
        return out


class Case:
    """One case: a fake home, a store folder, a work folder, and stubs."""

    def __init__(self, run: RunFolder, name: str) -> None:
        assert re.fullmatch(r"[A-Za-z0-9_.-]+", name), name
        self.run = run
        self.name = name
        self.dir = run.root / name
        self.home = self.dir / "home"
        self.store_dir = self.dir / "store"
        self.user_dir = self.dir / "user"
        self.tx = self.dir / "tx"
        self.work = self.dir / "work"
        self.tmp = self.dir / "tmp"
        self.stub = self.dir / "stub"
        self.fix = self.dir / "fix"
        for d in (
            self.home,
            self.store_dir,
            self.user_dir,
            self.tx,
            self.work,
            self.tmp,
            self.stub,
            self.fix,
        ):
            d.mkdir(parents=True, exist_ok=True)
        self.db = self.store_dir / "memory.db"
        self.user_db = self.user_dir / "user.db"
        self.extra_env: dict[str, str] = {}
        self.expected_locks: set[str] = set()
        self.stores_used: set[Path] = {self.db}
        self.tz = pick_tz()
        self.write_gh_stub("[]")
        shutil.copy(NOTES, self.fix / "README.md")

    # -- stubs
    def write_gh_stub(self, reply: str) -> None:
        log = self.dir / "gh.log"
        body = f'#!/bin/sh\necho "$@" >> "{log}"\ncat <<\'EOF\'\n{reply}\nEOF\n'
        path = self.stub / "gh"
        path.write_text(body)
        path.chmod(0o755)

    def write_claude_stub(
        self, reply: str = '{"labels": []}', hold_file: Path | None = None
    ) -> None:
        log = self.dir / "claude.log"
        wait = ""
        if hold_file is not None:
            wait = f'i=0; while [ ! -e "{hold_file}" ] && [ $i -lt 600 ]; do sleep 0.1; i=$((i+1)); done\n'
        body = f'#!/bin/sh\necho "$@" >> "{log}"\ncat > /dev/null\n{wait}cat <<\'EOF\'\n{reply}\nEOF\n'
        path = self.stub / "claude"
        path.write_text(body)
        path.chmod(0o755)

    def write_git_counter_stub(self) -> Path:
        """A `git` stub first on PATH that logs each call, then runs the real git."""
        log = self.dir / "git_calls.log"
        path = self.stub / "git"
        path.write_text(f'#!/bin/sh\necho "$@" >> "{log}"\nexec /usr/bin/git "$@"\n')
        path.chmod(0o755)
        return log

    def write_uv_stub(self) -> Path:
        log = self.dir / "uv.log"
        path = self.stub / "uv"
        path.write_text(f'#!/bin/sh\necho "$@" >> "{log}"\nexit 0\n')
        path.chmod(0o755)
        return log

    # -- env
    def env(
        self,
        over: Mapping[str, str] | None = None,
        unset: Iterable[str] = (),
        shift_days: float | None = None,
    ) -> dict[str, str]:
        e: dict[str, str] = {
            "HOME": str(self.home),
            "AELFRICE_DB": str(self.db),
            "AELFRICE_USER_DB": str(self.user_db),
            "AELFRICE_TRANSCRIPTS_DIR": str(self.tx),
            "CODEX_HOME": str(self.home / ".codex"),
            "CLAUDE_CONFIG_DIR": str(self.home / ".claude"),
            "ANTIGRAVITY_HOME": str(self.home / ".gemini" / "config"),
            "UV_TOOL_DIR": str(self.dir / "uvtool"),
            "UV_TOOL_BIN_DIR": str(self.dir / "uvbin"),
            "XDG_DATA_HOME": str(self.dir / "xdg" / "data"),
            "XDG_CACHE_HOME": str(self.dir / "xdg" / "cache"),
            "XDG_CONFIG_HOME": str(self.dir / "xdg" / "config"),
            "TMPDIR": str(self.tmp),
            "PATH": f"{self.stub}:{BIN}:/usr/bin:/bin:/usr/sbin:/sbin",
            "PYTHONDONTWRITEBYTECODE": "1",
            "AELF_NO_UPDATE_CHECK": "1",
            "AELFRICE_NO_AUTO_INSTALL": "1",
            "AELFRICE_CORE_GATE_BACKGROUND": "0",
            "TZ": self.tz,
            "LANG": "en_US.UTF-8",
        }
        e.update(self.extra_env)
        if over:
            e.update(over)
        if shift_days is not None:
            e["PYTHONPATH"] = str(SHIM)
            e["R11C_SHIFT_DAYS"] = repr(float(shift_days))
        for name in unset:
            assert name != "HOME", "the harness never unsets HOME"
            e.pop(name, None)
        assert e["HOME"].startswith(str(self.run.root)), (
            "HOME must sit in the run folder"
        )
        for k in (
            "AELFRICE_DB",
            "AELFRICE_USER_DB",
            "AELFRICE_TRANSCRIPTS_DIR",
            "TMPDIR",
            "CODEX_HOME",
            "ANTIGRAVITY_HOME",
        ):
            if k in e:
                assert os.path.isabs(e[k]) and e[k].startswith(str(self.run.root)), (
                    f"{k}={e[k]}"
                )
        return e

    # -- running
    def run_cmd(
        self,
        argv: Sequence[str],
        *,
        stdin: str | None = None,
        over: Mapping[str, str] | None = None,
        unset: Iterable[str] = (),
        cwd: Path | None = None,
        shift_days: float | None = None,
        timeout: float = CMD_TIMEOUT,
    ) -> subprocess.CompletedProcess[str]:
        env = self.env(over, unset, shift_days)
        if "AELFRICE_DB" in env:
            self.stores_used.add(Path(env["AELFRICE_DB"]))
        return subprocess.run(
            list(argv),
            input=stdin if stdin is not None else "",
            capture_output=True,
            text=True,
            env=env,
            cwd=str(cwd or self.work),
            timeout=timeout,
            check=False,
        )

    def aelf(self, *args: str, **kw: Any) -> subprocess.CompletedProcess[str]:
        return self.run_cmd([str(BIN / "aelf"), *args], **kw)

    def fire(
        self,
        binary: str,
        event: str,
        text: str = "x",
        *,
        sid: str = "s1",
        prompt_id: str | None = None,
        payload_extra: Mapping[str, Any] | None = None,
        args: Sequence[str] = (),
        cwd: Path | None = None,
        **kw: Any,
    ) -> subprocess.CompletedProcess[str]:
        where = cwd or self.work
        body = payload(event, where, sid, text, prompt_id, **dict(payload_extra or {}))
        return self.run_cmd([str(BIN / binary), *args], stdin=body, cwd=where, **kw)

    def ups(self, text: str = QUERY, **kw: Any) -> subprocess.CompletedProcess[str]:
        r = self.fire("aelf-hook", "UserPromptSubmit", text, **kw)
        assert r.returncode == 0, f"SETUP: aelf-hook exited {r.returncode}: {r.stderr}"
        return r

    def status(self, *args: str, expect_rc: int | None = 0, **kw: Any) -> Status:
        r = self.aelf("status", *args, **kw)
        if expect_rc is not None:
            assert r.returncode == expect_rc, (
                f"aelf status exited {r.returncode}: {r.stderr}"
            )
        return parse_status(r.stdout, r.stderr, r.returncode)

    # -- store building
    def onboard(self, **kw: Any) -> None:
        r = self.aelf("onboard", str(self.fix), **kw)
        assert r.returncode == 0, (
            f"SETUP: aelf onboard exited {r.returncode}: {r.stderr}"
        )

    def lock(self, text: str = LOCK_TEXT, *extra: str, **kw: Any) -> None:
        r = self.aelf("lock", text, *extra, **kw)
        assert r.returncode == 0, f"SETUP: aelf lock exited {r.returncode}: {r.stderr}"
        self.expected_locks.add(text)

    def seeded(self, lock: bool = True) -> Case:
        self.onboard()
        if lock:
            self.lock()
        return self

    def belief_ids(self, like: str = "%", db: Path | None = None) -> list[str]:
        rows = db_query(
            db or self.db,
            "select id from beliefs where valid_to is null and content like ? order by id",
            (like,),
        )
        return [str(r[0]) for r in rows]

    def write_toml(self, text: str, folder: Path | None = None) -> Path:
        path = (folder or self.work) / ".aelfrice.toml"
        path.write_text(text)
        return path

    def wait_no_cwd_procs(self, limit: float = 90.0) -> None:
        """Wait until lsof lists no process whose working folder is in the run folder."""
        deadline = time.monotonic() + limit
        root = str(self.run.root)
        while True:
            r = subprocess.run(
                [LSOF, "-a", "-d", "cwd"],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if not any(root in ln for ln in r.stdout.splitlines()):
                return
            assert time.monotonic() < deadline, (
                "processes still in the run folder after the wait"
            )
            time.sleep(0.2)

    def git_init(self, path: Path) -> None:
        r = self.run_cmd(["/usr/bin/git", "init", "-q", str(path)], cwd=path)
        assert r.returncode == 0, f"SETUP: git init: {r.stderr}"

    def locked_report(self) -> list[str]:
        """`aelf locked` output lines for each store this case used."""
        out: list[str] = []
        for db in sorted(self.stores_used):
            if not db.exists():
                continue
            r = self.aelf("locked", over={"AELFRICE_DB": str(db)})
            out.append(f"{db}: exit {r.returncode}")
            out.extend(f"  {ln}" for ln in r.stdout.splitlines() if ln.strip())
        return out


def setup_ok(cond: object, msg: str) -> None:
    """A precondition of the case's setup; its failure isn't a build failure."""
    assert cond, f"SETUP: {msg}"


def wait_next_utc_second() -> None:
    s = int(time.time())
    deadline = time.monotonic() + 5
    while int(time.time()) == s:
        assert time.monotonic() < deadline
        time.sleep(0.02)


def move_out(path: Path, aside: Path) -> Path:
    aside.mkdir(parents=True, exist_ok=True)
    dest = aside / path.name
    shutil.move(str(path), str(dest))
    assert not path.exists()
    return dest


def copy_store(src: Case, dst: Case) -> None:
    shutil.rmtree(dst.store_dir)
    shutil.copytree(src.store_dir, dst.store_dir)
    dst.expected_locks |= src.expected_locks
