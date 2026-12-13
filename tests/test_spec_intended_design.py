"""One test per row of `docs/design/intended_behavior.md`.

Each test carries `@spec("IB-NN")`, the row it checks. A row the shipped
code doesn't meet yet also carries `@unmet(issue=N, reason=...)`, a strict
expected failure that names the open issue (`tests/spec_marks.py`).

Every test drives the shipped console scripts by subprocess, with
`HOME`, `AELFRICE_DB`, `AELFRICE_USER_DB`, and `AELFRICE_TRANSCRIPTS_DIR`
under `tmp_path`, and builds its state only through aelfrice's own
commands on temp data. A test reads the store it built only to observe
the result, through a read-only connection. A setup step that fails raises
`SetupError`, so a broken test fails the run instead of passing as an
expected failure; only the final assertion of an unmet test is the known
failure. A part of an unmet row that the shipped code already meets is
checked with `_held`, which raises `HeldPartBroke`, so a regression in that
part fails the run too.
"""
from __future__ import annotations

import ast
import hashlib
import itertools
import json
import os
import random
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from tests.spec_marks import spec, unmet

_REPO = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = Path(sys.executable).parent
# One command's ceiling. A test's own `timeout` marker bounds the whole test.
_CMD_TIMEOUT = 60

_DOC_SENTENCES = (
    "This project must use uv for environment management.",
    "We always prefer atomic commits over batched commits.",
    "The retrieval layer ranks beliefs with BM25 before any rerank.",
)
_CODE_SENTENCE = "Parse the retry policy from the service configuration file."
_COMMITS = (
    "feat: add the retry policy parser for the billing worker",
    "fix: stop the billing worker from retrying a refunded charge",
)
# Two user turns that ingest links with one edge.
_LINKED_TURNS = [
        ("user", "The billing worker retries a failed charge three times."),
        ("user", "The ledger stays in one table to keep the joins cheap."),
]


class SetupError(RuntimeError):
    """A setup step failed, so the test can't observe the behavior."""


class HeldPartBroke(RuntimeError):
    """A part of an unmet row that the shipped code already meets stopped holding."""


def _held(ok: bool, what: str) -> None:
    if not ok:
        raise HeldPartBroke(what)


def _script(name: str) -> str:
    """The installed console script, as the wheel ships it."""
    for suffix in ("", ".exe", ".cmd", ".bat"):
        candidate = _SCRIPTS_DIR / f"{name}{suffix}"
        if candidate.exists():
            return str(candidate)
    raise SetupError(f"console script {name} is not installed in {_SCRIPTS_DIR}")


def _store(tmp_path: Path, name: str = "store") -> dict[str, str]:
    """An environment whose home, stores, and turn log sit under `tmp_path`."""
    root = tmp_path / name
    (root / "home").mkdir(parents=True)
    env = dict(os.environ)
    env.pop("ANTHROPIC_API_KEY", None)
    env.update(
        HOME=str(root / "home"),
        AELFRICE_DB=str(root / "memory.db"),
        AELFRICE_USER_DB=str(root / "user" / "memory.db"),
        AELFRICE_TRANSCRIPTS_DIR=str(root / "transcripts"),
        AELFRICE_CORE_GATE_BACKGROUND="0",
    )
    return env


def _run(
    env: dict[str, str], *argv: str, stdin: str | None = None, cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run one console script; `cwd` defaults to the store's home."""
    return subprocess.run(
        [_script(argv[0]), *argv[1:]],
        env=env,
        input=stdin,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=_CMD_TIMEOUT,
        cwd=cwd or env["HOME"],
        check=False,
    )


def _ok(proc: subprocess.CompletedProcess[str]) -> subprocess.CompletedProcess[str]:
    if proc.returncode != 0:
        raise SetupError(
            f"{proc.args!r} exited {proc.returncode}: {proc.stderr.strip()[-600:]}"
        )
    return proc


def _rows(
    env: dict[str, str], sql: str, params: tuple[object, ...] = (),
) -> list[tuple[object, ...]]:
    """Read the store the test built, read-only."""
    conn = sqlite3.connect(f"file:{env['AELFRICE_DB']}?mode=ro", uri=True)
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def _git(repo: Path, *args: str, date: str = "2020-01-01T00:00:00Z") -> None:
    env = dict(os.environ)
    env.update(GIT_AUTHOR_DATE=date, GIT_COMMITTER_DATE=date)
    proc = subprocess.run(
        ["git", "-c", "user.name=spec", "-c", "user.email=spec@example.invalid",
         "-c", "commit.gpgsign=false", *args],
        cwd=repo, env=env, capture_output=True, text=True, timeout=_CMD_TIMEOUT,
        check=False,
    )
    if proc.returncode != 0:
        raise SetupError(f"git {args!r} exited {proc.returncode}: {proc.stderr}")


def _docs_folder(root: Path) -> Path:
    """A folder with one doc and one module, and no git history."""
    root.mkdir(parents=True)
    (root / "README.md").write_text("\n\n".join(_DOC_SENTENCES) + "\n", encoding="utf-8")
    (root / "policy.py").write_text(
        f'"""{_CODE_SENTENCE}"""\n\n\ndef load() -> int:\n    return 1\n',
        encoding="utf-8",
    )
    return root


def _corpus_repo(root: Path) -> Path:
    """A git repo with one doc, one module, and two commits."""
    _docs_folder(root)
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", _COMMITS[0])
    with (root / "policy.py").open("a", encoding="utf-8") as fh:
        fh.write("\n\ndef refunded() -> bool:\n    return False\n")
    _git(root, "commit", "-q", "-am", _COMMITS[1], date="2020-02-01T00:00:00Z")
    return root


def _emit(env: dict[str, str], path: Path) -> dict[str, object]:
    """Hand out the work, as `/aelf:onboard` does after the user confirms."""
    out = _ok(_run(env, "aelf", "onboard", str(path), "--emit-candidates", "--yes")).stdout
    try:
        return json.loads(out)
    except json.JSONDecodeError as exc:
        raise SetupError(f"--emit-candidates --yes printed no JSON: {out[:300]!r}") from exc


def _sentences(emitted: dict[str, object]) -> list[dict[str, object]]:
    sentences = emitted.get("sentences")
    if not isinstance(sentences, list):
        raise SetupError(f"--emit-candidates printed no sentence list: {emitted!r}")
    return sentences


def _accept(env: dict[str, str], session_id: str, labels: list[dict[str, object]]) -> None:
    _ok(_run(
        env, "aelf", "onboard", "--accept-classifications",
        "--session-id", session_id, "--classifications-file", "-",
        stdin=json.dumps(labels),
    ))


def _write_turns(path: Path, turns: list[tuple[str, str]], session: str = "s1") -> Path:
    """A turn log in the transcript logger's line format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps({"role": role, "text": text, "session_id": session,
                    "ts": f"2026-01-01T00:00:{i:02d}Z"})
        for i, (role, text) in enumerate(turns)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _beliefs(env: dict[str, str]) -> dict[str, str]:
    """Each stored belief's content, mapped to its type."""
    return {str(c): str(t) for c, t in _rows(env, "SELECT content, type FROM beliefs")}


def _search(env: dict[str, str], query: str) -> str:
    return _ok(_run(env, "aelf", "search", "--json", query)).stdout


def _posterior(env: dict[str, str], belief_id: str) -> float:
    ((alpha, beta),) = _rows(env, "SELECT alpha, beta FROM beliefs WHERE id = ?", (belief_id,))
    return float(alpha) / (float(alpha) + float(beta))  # type: ignore[arg-type]


def _lock(env: dict[str, str], text: str) -> str:
    """Lock `text` through `aelf lock` and return the belief id."""
    out = _ok(_run(env, "aelf", "lock", text)).stdout
    match = re.search(r"locked: ([0-9a-f]+)", out)
    if match is None:
        raise SetupError(f"aelf lock printed no id: {out!r}")
    return match.group(1)


def _prompt(env: dict[str, str], session: str, prompt: str) -> str:
    """Fire the prompt hook once and return what it injects."""
    return _ok(_run(env, "aelf-hook", stdin=json.dumps({
        "hook_event_name": "UserPromptSubmit", "session_id": session,
        "prompt": prompt, "cwd": env["HOME"],
    }))).stdout


def _log_prompt(env: dict[str, str], session: str, prompt: str, **extra: str) -> None:
    """Log one user turn through the transcript logger."""
    _ok(_run(env, "aelf-transcript-logger", stdin=json.dumps({
        "hook_event_name": "UserPromptSubmit", "session_id": session,
        "prompt": prompt, "cwd": env["HOME"], **extra,
    })))


def _session_start(env: dict[str, str], session: str, source: str = "compact") -> str:
    """What the session-start hook injects; `compact` is the start after a compaction."""
    return _ok(_run(env, "aelf-session-start-hook", stdin=json.dumps({
        "hook_event_name": "SessionStart", "session_id": session,
        "source": source, "cwd": env["HOME"],
    }))).stdout


def _stop(env: dict[str, str], session: str) -> None:
    _ok(_run(env, "aelf-stop-hook", stdin=json.dumps({
        "hook_event_name": "Stop", "session_id": session, "cwd": env["HOME"],
    })))


def _ingest(
    env: dict[str, str], path: Path, turns: list[tuple[str, str]], session: str = "s1",
) -> None:
    """Write a turn log and ingest it through `aelf ingest-transcript`."""
    _ok(_run(env, "aelf", "ingest-transcript", str(_write_turns(path, turns, session))))


def _py(script: Path, *args: str) -> int:
    """Run a repo script with this interpreter and return its exit code."""
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True, text=True, timeout=_CMD_TIMEOUT, check=False,
    ).returncode


def _onboard_typed(env: dict[str, str], folder: Path, types: dict[str, str]) -> dict[str, str]:
    """Onboard `folder` through the host handshake, typing each candidate by its text.

    Returns each stored belief's content mapped to its id.
    """
    emitted = _emit(env, folder)
    sentences = _sentences(emitted)
    missing = set(types) - {s["text"] for s in sentences}
    if missing:
        raise SetupError(f"onboarding emitted no candidate for {sorted(missing)}")
    _accept(env, str(emitted["session_id"]), [
        {"index": s["index"], "belief_type": types[s["text"]], "persist": True}
        for s in sentences if s["text"] in types
    ])
    return {str(c): str(i) for c, i in _rows(env, "SELECT content, id FROM beliefs")}


def _doc(root: Path, *paragraphs: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "notes.md").write_text("\n\n".join(paragraphs) + "\n", encoding="utf-8")
    return root


# A `sitecustomize` the child interpreter imports at startup: every socket
# connect and name lookup is recorded and refused.
_SOCKET_GUARD = '''\
import os, socket
_LOG = os.environ["AELF_SPEC_SOCKET_LOG"]
def _refuse(*args, **kwargs):
    with open(_LOG, "a", encoding="utf-8") as fh:
        fh.write(repr(args[1:2]) + "\\n")
    raise OSError("network refused by the spec test")
socket.socket.connect = _refuse
socket.socket.connect_ex = _refuse
socket.getaddrinfo = _refuse
with open(_LOG + ".loaded", "w", encoding="utf-8") as fh:
    fh.write("1")
'''


def _guard_sockets(env: dict[str, str], root: Path) -> Path:
    guard = root / "socket_guard"
    guard.mkdir(parents=True, exist_ok=True)
    (guard / "sitecustomize.py").write_text(_SOCKET_GUARD, encoding="utf-8")
    log = root / "sockets.log"
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(guard), env.get("PYTHONPATH")]))
    env["AELF_SPEC_SOCKET_LOG"] = str(log)
    return log


# ---------------------------------------------------------------- met rows


@spec("IB-01")
@pytest.mark.timeout(120)
def test_onboarding_types_beliefs_through_the_host_handshake_without_an_api_key(
    tmp_path: Path,
) -> None:
    env = _store(tmp_path)
    emitted = _emit(env, _corpus_repo(tmp_path / "repo"))
    sentences = _sentences(emitted)
    if len(sentences) < 2:
        raise SetupError(f"the corpus gave {len(sentences)} candidates")
    labels = {
        s["text"]: ("preference" if i % 2 else "requirement")
        for i, s in enumerate(sentences)
    }
    _accept(env, str(emitted["session_id"]), [
        {"index": s["index"], "belief_type": labels[s["text"]], "persist": True}
        for s in sentences
    ])
    assert _beliefs(env) == labels


@spec("IB-04a")
@pytest.mark.timeout(120)
def test_onboarding_reads_docs_and_code(tmp_path: Path) -> None:
    env = _store(tmp_path)
    _ok(_run(env, "aelf", "onboard", str(_corpus_repo(tmp_path / "repo"))))
    stored = _beliefs(env)
    assert {*_DOC_SENTENCES, _CODE_SENTENCE} <= stored.keys()


@spec("IB-04b")
@pytest.mark.timeout(120)
def test_onboarding_reads_git_history(tmp_path: Path) -> None:
    env = _store(tmp_path)
    _ok(_run(env, "aelf", "onboard", str(_corpus_repo(tmp_path / "repo"))))
    assert set(_COMMITS) <= _beliefs(env).keys()


@spec("IB-04c")
@pytest.mark.timeout(120)
def test_onboarding_reads_past_transcripts_in_the_folder(tmp_path: Path) -> None:
    env = _store(tmp_path)
    repo = _corpus_repo(tmp_path / "repo")
    said = "The billing worker must retry each failed charge three times."
    _write_turns(repo / "sessions" / "turns.jsonl", [("user", said)])
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "docs: keep the first session's transcript")
    _ok(_run(env, "aelf", "onboard", str(repo)))
    assert said in _beliefs(env)


@spec("IB-04d")
@pytest.mark.timeout(120)
def test_onboarding_reads_any_folder_it_is_given(tmp_path: Path) -> None:
    env = _store(tmp_path)
    folder = _docs_folder(tmp_path / "notes" / "handbook")
    _ok(_run(env, "aelf", "onboard", str(folder)))
    assert {*_DOC_SENTENCES, _CODE_SENTENCE} <= _beliefs(env).keys()


@spec("IB-05a")
@pytest.mark.timeout(120)
def test_onboarding_shows_the_usage_estimate_before_any_subagent_runs(
    tmp_path: Path,
) -> None:
    """The shipped `/aelf:onboard` command shows the `--check` estimate and
    waits for confirmation before the step that emits the work, which comes
    before the first step that starts a subagent. `--emit-candidates`
    without `--yes` prints the estimate and hands out nothing, and with
    `--yes` it prints what the estimate is computed from: each sentence's
    text and source."""
    command = (_REPO / "src" / "aelfrice" / "slash_commands" / "onboard.md").read_text(
        encoding="utf-8",
    )
    starts = [
        (m.start(), m.group(1))
        for m in re.finditer(r"^(\d+)\. ", command, flags=re.MULTILINE)
    ]

    def step_of(text: str) -> int:
        """The number of the step whose body first holds `text`."""
        at = command.find(text)
        if at < 0 or not starts or at < starts[0][0]:
            raise SetupError(f"onboard.md has no step holding {text!r}")
        return int([n for start, n in starts if start <= at][-1])

    estimate = step_of("**Show the estimate and ask for confirmation.**")
    check = step_of("--check")
    emit = step_of("--emit-candidates --yes")
    dispatch = step_of("start a subagent")
    env = _store(tmp_path)
    repo = _corpus_repo(tmp_path / "repo")
    unconfirmed = _ok(_run(env, "aelf", "onboard", str(repo), "--emit-candidates")).stdout
    sentences = _sentences(_emit(env, repo))
    assert (
        estimate == check < emit < dispatch,
        "estimated subagent calls:" in unconfirmed and '"sentences"' not in unconfirmed,
        bool(sentences) and all({"text", "source"} <= s.keys() for s in sentences),
    ) == (True, True, True)


@spec("IB-05b")
@pytest.mark.timeout(120)
def test_a_rerun_of_onboarding_sends_no_labeled_candidate_again(tmp_path: Path) -> None:
    env = _store(tmp_path)
    repo = _corpus_repo(tmp_path / "repo")
    first = _emit(env, repo)
    sentences = _sentences(first)
    if len(sentences) < 4:
        raise SetupError(f"the corpus gave {len(sentences)} candidates")
    half = sentences[: len(sentences) // 2]
    _accept(env, str(first["session_id"]), [
        {"index": s["index"], "belief_type": "factual", "persist": True} for s in half
    ])
    second = _sentences(_emit(env, repo))
    assert sorted(s["text"] for s in second) == sorted(
        s["text"] for s in sentences[len(half):]
    )


@spec("IB-06")
@pytest.mark.timeout(120)
def test_a_new_source_gets_a_deterministic_type_at_ingest_with_no_network(
    tmp_path: Path,
) -> None:
    turns = [
        ("user", "We always run the formatter before each commit."),
        ("user", "The deploy script must check the migration state first."),
        ("user", "Prefer small pull requests over large ones."),
    ]
    log = tmp_path / "turns.jsonl"
    _write_turns(log, turns)
    typed = []
    logs = []
    for name in ("first", "second"):
        env = _store(tmp_path, name)
        logs.append(_guard_sockets(env, tmp_path / name))
        _ok(_run(env, "aelf", "ingest-transcript", str(log)))
        typed.append(_beliefs(env))
    if not all(Path(f"{sockets}.loaded").exists() for sockets in logs):
        raise SetupError("the socket guard did not load in each child")
    assert (
        typed[0] == typed[1],
        typed[0].get(turns[1][1]),
        typed[0].get(turns[2][1]),
        any(sockets.exists() for sockets in logs),
    ) == (True, "requirement", "preference", False)


_RANKING_MODULES = ("retrieval.py", "edge_rerank.py")


def _callee(func: ast.expr) -> str:
    if isinstance(func, ast.Name):
        return func.id
    return func.attr if isinstance(func, ast.Attribute) else ""


def _type_reads(source: str) -> tuple[list[int], list[int]]:
    """Lines that read a `type` field, split into edge reads and all others.

    An edge read is `x.type` where `x` is a loop name over a call to an
    `edges...` method, directly or through a name assigned from one. Names
    are matched module-wide, not per scope. Any other `.type`, `["type"]`,
    `getattr(..., "type")`, or SQL text that selects `type` counts as other.
    """
    tree = ast.parse(source)

    def edge_call(node: ast.expr) -> bool:
        return isinstance(node, ast.Call) and "edge" in _callee(node.func)

    edge_lists = {
        target.id
        for node in ast.walk(tree) if isinstance(node, ast.Assign) and edge_call(node.value)
        for target in node.targets if isinstance(target, ast.Name)
    }
    edge_names = {
        node.target.id
        for node in ast.walk(tree)
        if isinstance(node, (ast.For, ast.comprehension)) and isinstance(node.target, ast.Name)
        and (edge_call(node.iter) or (isinstance(node.iter, ast.Name) and node.iter.id in edge_lists))
    }
    edge: list[int] = []
    other: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "type":
            on_edge = isinstance(node.value, ast.Name) and node.value.id in edge_names
            (edge if on_edge else other).append(node.lineno)
        elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and (
            node.slice.value == "type"
        ):
            other.append(node.lineno)
        elif isinstance(node, ast.Call) and _callee(node.func) == "getattr" and len(node.args) > 1 and (
            isinstance(node.args[1], ast.Constant) and node.args[1].value == "type"
        ):
            other.append(node.lineno)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and re.search(
            r"(?is)\bselect\b.*\btype\b", node.value,
        ):
            other.append(node.lineno)
    return edge, other


@spec("IB-08")
@pytest.mark.source_scan
@pytest.mark.timeout(60)
def test_ranking_never_reads_a_belief_type() -> None:
    """A type may set a belief's starting confidence, but no ranking module
    reads the type itself; an edge's type is a different field."""
    edge: dict[str, list[int]] = {}
    other: dict[str, list[int]] = {}
    for name in _RANKING_MODULES:
        source = (_REPO / "src" / "aelfrice" / name).read_text(encoding="utf-8")
        edge[name], other[name] = _type_reads(source)
    if not any(edge.values()):
        raise SetupError("the scan found no edge type read, so it may not see `.type` at all")
    assert other == {name: [] for name in _RANKING_MODULES}


@spec("IB-10")
@pytest.mark.timeout(120)
def test_onboarding_and_ingest_write_no_model_scored_relatedness_edges(
    tmp_path: Path,
) -> None:
    env = _store(tmp_path)
    _ok(_run(env, "aelf", "onboard", str(_corpus_repo(tmp_path / "repo"))))
    _ingest(env, tmp_path / "t.jsonl", _LINKED_TURNS)
    edges = dict(_rows(env, "SELECT type, COUNT(*) FROM edges GROUP BY type"))
    if not edges:
        raise SetupError("ingest wrote no edges at all, so the zero below says nothing")
    assert edges.get("RELATES_TO", 0) == 0


@spec("IB-11")
@pytest.mark.timeout(120)
def test_transcript_ingest_links_user_turns_with_temporal_next(tmp_path: Path) -> None:
    shapes = {
        "users": ["user", "user", "user"],
        "with_reply": ["user", "assistant", "user"],
    }
    texts = [
        "We always run the formatter before each commit.",
        "The formatter config lives in the repository root.",
        "The deploy script must check the migration state first.",
    ]
    counts = []
    for name, roles in shapes.items():
        env = _store(tmp_path, name)
        _ingest(env, tmp_path / f"{name}.jsonl", list(zip(roles, texts)))
        counts.append(_rows(env, "SELECT COUNT(*) FROM edges WHERE type = 'TEMPORAL_NEXT'")[0][0])
    assert counts == [2, 1]


@spec("IB-19")
@pytest.mark.timeout(120)
def test_the_rebuilder_runs_by_default_after_compaction_and_the_docs_say_so(
    tmp_path: Path,
) -> None:
    env = _store(tmp_path)
    _lock(env, "Run the formatter before each commit.")
    session = "spec-rebuild"
    for prompt in (
        "We always run the formatter before each commit.",
        "The deploy script must check the migration state first.",
        "Prefer small pull requests over large ones.",
    ):
        _log_prompt(env, session, prompt)
    out = _session_start(env, session)
    install = (_REPO / "docs" / "user" / "INSTALL.md").read_text(encoding="utf-8")
    (row,) = [line for line in install.splitlines() if line.startswith("| rebuilder |")]
    default_cell = row.split("|")[3].strip()
    assert ("<aelfrice-rebuild>" in out, default_cell.startswith("**on**")) == (True, True)


@spec("IB-20")
@pytest.mark.timeout(120)
def test_wonder_with_no_topic_lists_related_beliefs(tmp_path: Path) -> None:
    env = _store(tmp_path)
    _ingest(env, tmp_path / "t.jsonl", _LINKED_TURNS)
    out = _ok(_run(env, "aelf", "wonder")).stdout
    assert ("related belief(s)" in out, "consolidation" in out) == (True, False)


@spec("IB-21")
@pytest.mark.timeout(120)
def test_praise_spreads_along_edges_as_criticism_does(tmp_path: Path) -> None:
    """`aelf feedback <src> used` raises the linked neighbor's posterior mean,
    and `harmful` lowers it, on a fresh store with one edge per signal."""
    moved = {}
    for signal in ("used", "harmful"):
        env = _store(tmp_path, signal)
        _ingest(env, tmp_path / "t.jsonl", _LINKED_TURNS)
        pairs = {(str(s), str(d)) for s, d in _rows(env, "SELECT src, dst FROM edges")}
        if len(pairs) != 1:
            raise SetupError(f"expected one linked pair, got {pairs}")
        ((src, dst),) = pairs
        before = _posterior(env, dst)
        _ok(_run(env, "aelf", "feedback", src, signal))
        moved[signal] = _posterior(env, dst) - before
    assert (moved["used"] > 0, moved["harmful"] < 0) == (True, True)


_RELEASE_HEADING = re.compile(r"^## \[([^\]]+)\] - \d{4}-\d\d-\d\d")
_LINK_LINE = re.compile(r"^\[[^\]]+\]: \S+$")


def _released_sections(text: str) -> dict[str, str]:
    """Each dated release section of a changelog, by version, newest first.

    A section runs from its heading to the next `## ` heading. The compare-link
    lines at the end of the file are left out, since each release adds one.
    """
    lines = text.splitlines(keepends=True)
    while lines and (not lines[-1].strip() or _LINK_LINE.match(lines[-1])):
        lines.pop()
    sections: dict[str, list[str]] = {}
    version = None
    for line in lines:
        if line.startswith("## "):
            match = _RELEASE_HEADING.match(line)
            version = match.group(1) if match else None
            if version is not None:
                sections[version] = []
        if version is not None:
            sections[version].append(line)
    return {v: "".join(body) for v, body in sections.items()}


@spec("IB-23")
@pytest.mark.timeout(30)
def test_released_changelog_text_stays_byte_identical() -> None:
    recorded = dict(
        reversed(line.split(maxsplit=1))
        for line in (_REPO / "CHANGELOG" / "RELEASED.sha256").read_text(
            encoding="utf-8",
        ).splitlines()
        if line.strip()
    )
    actual: dict[str, str] = {}
    for major in range(6):
        rel = f"CHANGELOG/v{major}.md"
        text = (_REPO / rel).read_text(encoding="utf-8")  # path-filter: CHANGELOG/v0.md CHANGELOG/v1.md CHANGELOG/v2.md CHANGELOG/v3.md CHANGELOG/v4.md CHANGELOG/v5.md
        pairs = [
            (f"{rel}#{version}", hashlib.sha256(section.encode("utf-8")).hexdigest())
            for version, section in _released_sections(text).items()
        ]
        # Releases newer than every recorded one aren't frozen yet.
        actual.update(itertools.dropwhile(lambda pair: pair[0] not in recorded, pairs))
    assert actual == recorded


@spec("IB-30")
@pytest.mark.timeout(180)
def test_deterministic_code_gives_byte_identical_output_on_two_runs(
    tmp_path: Path,
) -> None:
    corpus = _doc(
        tmp_path / "corpus",
        "The retrieval layer ranks beliefs with BM25 before any rerank.",
        "The retrieval cache must be rebuilt after a schema migration.",
        "Retrieval results are capped by the token budget of the hook.",
        "Locks always outrank ordinary beliefs in retrieval output.",
        "The schema migration step must finish before retrieval starts.",
        "A schema migration never drops a locked belief.",
    )
    runs = []
    for name in ("a", "b"):
        env = _store(tmp_path, name)
        onboard = _ok(_run(env, "aelf", "onboard", str(corpus), cwd=tmp_path)).stdout
        searches = [
            _search(env, query)
            for query in ("retrieval", "schema migration")
            for _ in range(2)
        ]
        runs.append((onboard, *searches))
    if any(len(json.loads(out)) < 3 for out in runs[0][1:]):
        raise SetupError(f"a query got fewer than 3 hits: {runs[0][1:]}")
    assert (runs[0] == runs[1], len(set(runs[0][1:3])), len(set(runs[0][3:5]))) == (True, 1, 1)


@spec("IB-02")
@pytest.mark.source_scan
@pytest.mark.timeout(120)
def test_the_api_key_classifier_routes_are_gone(tmp_path: Path) -> None:
    env = _store(tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()
    onboard = _run(env, "aelf", "onboard", str(empty), "--llm-classify=false").returncode
    orphans = _run(env, "aelf", "doctor", "--classify-orphans", "--dry-run").returncode
    package = _REPO / "src" / "aelfrice"
    key_reads = sorted(
        f"{path.relative_to(package)}:{node.lineno}"
        for path in sorted(package.rglob("*.py"))
        if "ANTHROPIC_API_KEY" in (text := path.read_text(encoding="utf-8"))
        for node in ast.walk(ast.parse(text))
        if isinstance(node, ast.Constant) and node.value == "ANTHROPIC_API_KEY"
    )
    assert (onboard, orphans, key_reads) == (2, 2, [])


# -------------------------------------------------------------- unmet rows


@spec("IB-07")
@pytest.mark.timeout(120)
def test_a_backfill_relabels_a_random_batch_and_never_a_locked_belief(
    tmp_path: Path,
) -> None:
    env = _store(tmp_path)
    _ok(_run(env, "aelf", "onboard", str(_corpus_repo(tmp_path / "repo"))))
    locked = _lock(env, "Run the formatter before each commit.")
    unlocked = {str(i) for (i,) in _rows(env, "SELECT id FROM beliefs WHERE lock_level = 'none'")}
    proc = _run(env, "aelf", "backfill", "--emit-candidates", "--batch", "100")
    batch = {str(c["id"]) for c in json.loads(proc.stdout)} if proc.returncode == 0 else set()
    assert (proc.returncode, locked in batch, batch == unlocked) == (0, False, True)


@spec("IB-13")
@pytest.mark.timeout(120)
def test_a_store_upgrade_works_on_a_copy_and_swaps_only_after_confirmation(
    tmp_path: Path,
) -> None:
    env = _store(tmp_path)
    _lock(env, "Run the formatter before each commit.")
    db = Path(env["AELFRICE_DB"])
    before = db.read_bytes()
    declined = _run(env, "aelf", "migrate", "--upgrade", stdin="n\n")
    unchanged = db.read_bytes() == before
    accepted = _run(env, "aelf", "migrate", "--upgrade", stdin="y\n")
    reported = all(
        "before" in p.stdout.lower() and "after" in p.stdout.lower()
        for p in (declined, accepted)
    )
    assert (declined.returncode, unchanged, accepted.returncode, reported) == (0, True, 0, True)


@spec("IB-14")
@pytest.mark.timeout(120)
def test_every_public_claim_links_to_a_test_that_passes(tmp_path: Path) -> None:
    checker = _REPO / "scripts" / "check_claims_ledger.py"
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    (fixture / "docs" / "design").mkdir(parents=True)
    (fixture / "README.md").write_text(
        "aelfrice ranks every belief by the phase of the moon.\n", encoding="utf-8",
    )
    (fixture / "docs" / "design" / "claims_ledger.json").write_text(
        '{"version": 1, "sources": ["README.md"], "claims": [], "non_claims": []}\n',
        encoding="utf-8",
    )
    assert (_py(checker, "--root", str(_REPO)), _py(checker, "--root", str(fixture)) != 0) == (
        0, True,
    )


@spec("IB-15")
@pytest.mark.timeout(120)
def test_status_shows_each_feature_state_and_its_fires_over_seven_days(
    tmp_path: Path,
) -> None:
    env = _store(tmp_path)
    _lock(env, "Run the formatter before each commit.")
    for _ in range(2):
        _prompt(env, "spec-status", "Should I run the formatter before this commit?")
    out = _ok(_run(env, "aelf", "status")).stdout
    lines = [ln for ln in out.splitlines() if re.search(r"(?i)retrieval|userpromptsubmit", ln)]
    assert any(re.search(r"\bon\b", ln) and re.search(r"\b2\b", ln) for ln in lines)


@spec("IB-16")
@pytest.mark.timeout(60)
def test_pr_bodies_and_changelog_entries_state_the_fixed_lines(tmp_path: Path) -> None:
    template = (_REPO / ".github" / "pull_request_template.md").read_text(
        encoding="utf-8",
    ).lower()
    lines = ("on by default", "hook path", "measured on", "precision")
    checker = _REPO / "scripts" / "check_changelog_fixed_lines.py"
    bare = tmp_path / "bare.md"
    bare.write_text("- The prompt hook keeps decisions whole.\n", encoding="utf-8")
    full = tmp_path / "full.md"
    full.write_text(
        "- The prompt hook keeps decisions whole.\n"
        "  On by default: yes. Hook path: UserPromptSubmit. "
        "Measured on: two synthetic stores. Precision: not a labeling feature.\n",
        encoding="utf-8",
    )
    assert (
        all(line in template for line in lines), _py(checker, str(bare)) != 0, _py(checker, str(full)),
    ) == (True, True, 0)


@spec("IB-17")
@pytest.mark.timeout(120)
def test_the_turn_logger_keeps_a_turn_whose_prompt_id_differs(tmp_path: Path) -> None:
    counts = []
    for name, ids in (("same", ("p-1", "p-1")), ("differ", ("p-1", "p-2"))):
        env = _store(tmp_path, name)
        for prompt_id in ids:
            _log_prompt(env, "spec-dup", "Run the formatter before each commit.",
                        prompt_id=prompt_id)
        log = Path(env["AELFRICE_TRANSCRIPTS_DIR"]) / "turns.jsonl"
        if not log.is_file():
            raise SetupError(f"the logger wrote no turn log at {log}")
        rows = [json.loads(ln) for ln in log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        counts.append(sum(row.get("role") == "user" for row in rows))
    assert counts == [1, 2]


@spec("IB-22")
@pytest.mark.timeout(180)
def test_session_start_carries_locked_rules_then_the_most_trusted_memories(
    tmp_path: Path,
) -> None:
    env = _store(tmp_path)
    rule = "Run the formatter before each commit."
    _lock(env, rule)
    trusted = (
        "The billing worker retries a failed charge three times.",
        "The ledger stays in one table to keep the joins cheap.",
    )
    _ingest(env, tmp_path / "t.jsonl", [("user", t) for t in trusted])
    for content, belief_id in _rows(env, "SELECT content, id FROM beliefs WHERE lock_level = 'none'"):
        if content in trusted:
            for _ in range(4):
                _ok(_run(env, "aelf", "confirm", str(belief_id)))
    out = _session_start(env, "spec-start", source="startup")
    after = [out.find(t) for t in trusted if t in out]
    assert out.find(rule) >= 0 and bool(after) and min(after) > out.find(rule)


@spec("IB-24")
@pytest.mark.timeout(120)
def test_the_pack_keeps_decisions_whole_and_shrinks_looser_kinds(tmp_path: Path) -> None:
    env = _store(tmp_path)
    decision = ("We decided to keep the billing ledger in one table. "
                "Splitting the billing ledger doubled the join cost in review.")
    preference = ("We prefer to page the billing ledger by month. "
                  "Paging the billing ledger by week made the reports too long.")
    notes = [
        (f"The billing ledger export runs on worker {n}. "
         f"Worker {n} also rotates the billing ledger archive every {n + 2} days.")
        for n in range(1, 5)
    ]
    ids = _onboard_typed(env, _doc(tmp_path / "corpus", decision, preference, *notes), {
        decision: "requirement", preference: "preference",
        **dict.fromkeys(notes, "factual"),
    })
    out = _prompt(env, "spec-pack", "How is the billing ledger stored and exported?")
    first, rest = zip(*(note.split(". ", 1) for note in notes))
    _held(
        decision in out and preference in out
        and all(f in out for f in first) and all(ids[n] in out for n in notes),
        "the pack lost a whole decision or preference, a note's first sentence, or its id",
    )
    assert not any(r in out for r in rest)


@spec("IB-25")
@pytest.mark.timeout(180)
def test_every_compaction_restores_locked_rules_then_core_beliefs(tmp_path: Path) -> None:
    env = _store(tmp_path)
    rule = "Run the formatter before each commit."
    _lock(env, rule)
    core = "The office plants are watered every Friday morning."
    _ingest(env, tmp_path / "t.jsonl", [("user", core)])
    ((core_id,),) = _rows(env, "SELECT id FROM beliefs WHERE content = ?", (core,))
    _ok(_run(env, "aelf", "confirm", str(core_id)))
    _ok(_run(env, "aelf", "confirm", str(core_id)))
    listed = _ok(_run(env, "aelf", "core", "--json", "--no-locked")).stdout
    if str(core_id) not in listed:
        raise SetupError(f"{core_id} is not a core belief: {listed}")
    session = "spec-compact"
    blocks = []
    for prompts in (
        ("The deploy script must check the migration state first.",
         "Prefer small pull requests over large ones."),
        ("The release notes go out after the tag is pushed.",),
    ):
        for prompt in prompts:
            _log_prompt(env, session, prompt)
        blocks.append(_session_start(env, session))
    assert all(0 <= b.find(rule) < b.find(core) for b in blocks)


@spec("IB-26")
@pytest.mark.timeout(240)
def test_memories_that_stop_helping_fade_and_locked_rules_never_do(tmp_path: Path) -> None:
    env = _store(tmp_path)
    kept = "The deploy pipeline cache is cleared nightly by cron."
    faded = "The deploy pipeline cache is cleared nightly by systemd."
    ids = _onboard_typed(env, _doc(tmp_path / "corpus", kept, faded), {
        kept: "factual", faded: "factual",
    })
    rule = "Deploy pipeline cache changes need a second reviewer."
    _lock(env, rule)
    query = "deploy pipeline cache cleared nightly"

    def ranking() -> list[str]:
        return [hit["content"] for hit in json.loads(_search(env, query))]

    # Session one: both memories are retrieved and help, the second one
    # three times to the first one's once, so it starts above the first.
    _prompt(env, "spec-one", query)
    for belief_id in (ids[kept], ids[faded], ids[faded], ids[faded]):
        _ok(_run(env, "aelf", "feedback", belief_id, "used"))
    before = ranking()
    if not {kept, faded, rule} <= set(before) or before.index(faded) > before.index(kept):
        raise SetupError(f"the fading memory doesn't start above the other: {before}")
    # Session two: both are retrieved three times; only the first one helps,
    # once, so on use counts alone the second one still leads, 3 to 2.
    # #1960 would skip repeated non-locked hits within one session before _stop counts them.
    s2_env = {**env, "AELFRICE_SKIP_SEEN_BELIEFS": "0"}
    seen = [_prompt(s2_env, "spec-two", query) for _ in range(3)]
    if not all(faded in out and kept in out for out in seen):
        raise SetupError("session two didn't retrieve both memories")
    _ok(_run(env, "aelf", "feedback", ids[kept], "used"))
    _stop(s2_env, "spec-two")
    after = ranking()
    _held(after.index(rule) == before.index(rule), "the locked rule changed rank")
    assert after.index(faded) > after.index(kept)


@spec("IB-27")
@pytest.mark.timeout(300)
def test_lock_overflow_keeps_the_closest_rules_a_hook_can_block_and_nothing_autolocks(
    tmp_path: Path,
) -> None:
    env = _store(tmp_path)
    dotdir = Path(env["HOME"]) / ".aelfrice"
    dotdir.mkdir(parents=True, exist_ok=True)
    for sentinel in ("migrated-to-uv", "spine-backfilled", "mcp-surface-removed"):
        (dotdir / sentinel).write_text("", encoding="utf-8")
    env["AELF_NO_GIT_HOOK_INSTALL"] = "1"
    settings_path = Path(env["HOME"]) / ".claude" / "settings.json"
    _ok(_run(env, "aelf", "setup", "--settings-path", str(settings_path), "--no-statusline"))
    pre_tool_use = json.loads(settings_path.read_text(encoding="utf-8"))["hooks"]["PreToolUse"]
    edit_guard_installed = any(
        entry.get("matcher") == "Write|Edit|MultiEdit|NotebookEdit"
        and any(
            "aelf-search-tool-hook" in str(hook.get("command", ""))
            for hook in entry.get("hooks", [])
        )
        for entry in pre_tool_use
    )
    near = "Never edit the billing ledger schema without a migration file."
    _lock(env, near)
    words = sorted(
        f"{a}{b}" for a in ("tor", "vel", "mar", "sun", "kel", "dra", "pim", "lox")
        for b in ("ant", "ost", "una", "ika", "ell", "omb", "ode", "ard")
    )
    filler = [" ".join(random.Random(i).choices(words, k=120)) + "." for i in range(10)]
    for text in filler:
        _lock(env, text)
    pack = _prompt(env, "spec-overflow", "I need to edit the billing ledger schema today.")
    if all(text in pack for text in filler):
        raise SetupError("every lock fit, so the pack never overflowed")
    _held(near in pack, "lock overflow dropped the rule that matches the prompt")
    action = _run(env, "aelf-search-tool-hook", stdin=json.dumps({
        "hook_event_name": "PreToolUse", "session_id": "spec-overflow", "cwd": env["HOME"],
        "tool_name": "Bash",
        "tool_input": {"command": "sed -i 's/amount/total/' db/billing_ledger_schema.sql"},
    }))
    edit_action = _run(env, "aelf-search-tool-hook", stdin=json.dumps({
        "hook_event_name": "PreToolUse", "session_id": "spec-overflow", "cwd": env["HOME"],
        "tool_name": "Edit",
        "tool_input": {
            "file_path": "db/billing_ledger_schema.sql",
            "old_string": "amount",
            "new_string": "total",
        },
    }))
    write_action = _run(env, "aelf-search-tool-hook", stdin=json.dumps({
        "hook_event_name": "PreToolUse", "session_id": "spec-overflow", "cwd": env["HOME"],
        "tool_name": "Write",
        "tool_input": {
            "file_path": "db/billing_ledger_schema.sql",
            "content": "CREATE TABLE billing_ledger (id INT);",
        },
    }))
    blocked = (
        action.returncode == 2
        and edit_action.returncode == 2
        and write_action.returncode == 2
    )
    auto = _store(tmp_path, "autolock")
    auto["AELF_AUTOLOCK_CORRECTIONS"] = "1"
    correction = "No, that's wrong: we use uv for every install, never pip."
    _ingest(auto, tmp_path / "c.jsonl", [("user", correction)], session="spec-auto")
    _log_prompt(auto, "spec-auto", correction)
    _stop(auto, "spec-auto")
    auto_locks = _rows(auto, "SELECT COUNT(*) FROM beliefs WHERE lock_level = 'user'")[0][0]
    assert (edit_guard_installed, blocked, auto_locks) == (True, True, 0)


@spec("IB-28")
@pytest.mark.timeout(180)
def test_unseen_memories_are_tried_only_after_confidence_moves(tmp_path: Path) -> None:
    env = _store(tmp_path)
    matching = [
        "The billing worker retries a failed charge three times.",
        "The billing worker waits ten minutes between retries.",
    ]
    unseen = "The office plants are watered every Friday morning."
    ids = _onboard_typed(env, _doc(tmp_path / "corpus", *matching, unseen), {
        **dict.fromkeys(matching, "factual"), unseen: "factual",
    })
    prompt = "How does the billing worker retry a charge?"
    still = [_prompt(env, f"spec-explore-{i}", prompt) for i in range(2)]
    if not any(matching[0] in out for out in still):
        raise SetupError("the prompt retrieved none of the matching memories")
    _ok(_run(env, "aelf", "feedback", ids[matching[0]], "used"))
    moved = _prompt(env, "spec-explore-after", prompt)
    assert (any(unseen in out for out in still), unseen in moved) == (False, True)


@spec("IB-29")
@pytest.mark.timeout(120)
def test_a_lock_trigger_fires_on_its_prompt_words_and_prints_once(tmp_path: Path) -> None:
    env = _store(tmp_path)
    rule = "Run the smoke suite before you deploy."
    made = _run(env, "aelf", "lock", "--trigger", "word:deploy", rule).returncode
    with_word = _prompt(env, "spec-trigger-1", "Deploy the release now, then deploy it to staging.")
    without = _prompt(env, "spec-trigger-2", "What does the billing worker do on Fridays?")
    assert (made, with_word.count(rule), without.count(rule)) == (0, 1, 0)
