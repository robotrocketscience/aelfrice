"""Acceptance tests for onboard typing of beliefs and edges.

Written from the ratified acceptance criteria for onboard typing, before
the build. Each behaviour test drives the shipped `aelf` entry point as a
subprocess on a temp store and a temp corpus, never a real store. The
host's labeling subagents are played by the test: it hands the CLI the
labels the shipped `/aelf:onboard` flow would hand it, through the same
`--emit-candidates` and `--accept-classifications` steps that
`slash_commands/onboard.md` describes, extended with edge labels.

Criteria covered:

- Fires: an onboard run writes typed beliefs and at least one edge of
  each ruled kind (supports, contradicts, replaces, relates-to), and
  relates-to stores its reason.
- No API key: onboarding succeeds with ANTHROPIC_API_KEY unset, the two
  API-key routes (`aelf onboard --llm-classify`, `aelf doctor
  --classify-orphans`) are gone, and no code path reads the key.
- Usage: before any labeling the flow prints the count of beliefs and
  candidate pairs and an estimate of subagent calls, edge labeling
  included; nothing is handed out for labeling without confirmation; an
  interrupted run resumes without relabeling what it already labeled.
- Written, not used: onboarding's edges, all four kinds, stay out of the
  default clustering and out of the confidence nudge.
- Locked beliefs are never relabeled.

Interface assumptions, where the shipped interface can't yet express the
spec (the smallest interface that would):

1. Edge labels ride in the accept step. `--classifications-file` takes a
   JSON object `{"classifications": [...], "edges": [...]}`. Each edge
   label is `{"src": <ref>, "dst": <ref>, "kind": <kind>, "reason":
   <str>}`, where `<ref>` is a sentence `index` from the session or the
   id of a belief already in the store, `<kind>` is one of `supports`,
   `contradicts`, `replaces`, `relates_to`, or `none` (labeled, no
   relation), and `reason` is required for `relates_to` only.
2. Stored edge types: supports -> SUPPORTS, contradicts -> CONTRADICTS,
   replaces -> SUPERSEDES (a new REPLACES type is also accepted),
   relates_to -> RELATES_TO with the reason in `edges.anchor_text`.
   Onboarding's edges live in the `edges` table. A replaces edge points
   from the replacing belief to the replaced one, and a supports edge
   from the supporting belief to the supported one.
3. `--emit-candidates` hands out work only with `--yes`, the operator's
   confirmation. Without it, it prints the estimate, opens no onboard
   session, and prints no candidate text.
4. `--check` and `--emit-candidates` print three estimate lines:
   `beliefs to label: <N>`, `candidate pairs: <M>`, and
   `estimated subagent calls: <K> (belief typing <T>, edge labeling
   <E>)`. With `--yes` the JSON payload also carries `pairs` (a list of
   `{"src": <ref>, "dst": <ref>}`) and `estimate` (`beliefs`,
   `candidate_pairs`, `subagent_calls`, `belief_typing_calls`,
   `edge_labeling_calls`).
5. Resume is a re-run of the same steps: a later `--emit-candidates` on
   the same corpus leaves out every sentence and every pair already
   labeled, including pairs labeled `none`.
6. An edge row that some other writer puts in `edges` (here, a raw SQL
   insert into a store onboarded with no edge labels) is not one of
   onboarding's edges, and the default readers still use it. The guard
   tests use such rows as the control that shows the scenario is
   sensitive to an edge.
"""
from __future__ import annotations

import ast
import json
import os
import re
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

_REPO = Path(__file__).resolve().parents[1]
_SRC = _REPO / "src" / "aelfrice"
_ONBOARD_MD = _SRC / "slash_commands" / "onboard.md"
_BIN = Path(sys.executable).parent
_AELF = _BIN / ("aelf.exe" if os.name == "nt" else "aelf")
_KEY = "ANTHROPIC_API_KEY"
# The provider SDK package: the key name's first word, lower-cased.
_SDK = _KEY.split("_", 1)[0].lower()
_SUBPROCESS_TIMEOUT = 120
_QUERY = "widget service"

SENTENCES: dict[str, str] = {
    "postgres": "The widget service stores every order in the Postgres database.",
    "migrate": (
        "Deploys of the widget service must run the migration script "
        "before the web tier restarts."
    ),
    "prs": "The team prefers short pull requests that change one module at a time.",
    "rounding": "Order totals are rounded to two decimal places before they are written.",
    "sqlite": "Actually, the widget service now stores orders in SQLite, not Postgres.",
    "billing": "The billing module reads order totals from the widget service every hour.",
    "runbook": (
        "The deploy runbook lists the migration script as the first step "
        "of every release."
    ),
}

TYPES: dict[str, str] = {
    "postgres": "factual",
    "migrate": "requirement",
    "prs": "preference",
    "rounding": "factual",
    "sqlite": "correction",
    "billing": "factual",
    "runbook": "factual",
}

KIND_TYPES: dict[str, frozenset[str]] = {
    "supports": frozenset({"SUPPORTS"}),
    "contradicts": frozenset({"CONTRADICTS"}),
    "replaces": frozenset({"SUPERSEDES", "REPLACES"}),
    "relates_to": frozenset({"RELATES_TO"}),
}

KINDS = tuple(KIND_TYPES)

_DIRECTED = frozenset({"supports", "replaces"})

REASON = "both describe how order totals are handled"

# (src key, dst key, kind, reason) for the fires test.
EDGE_LABELS: tuple[tuple[str, str, str, str | None], ...] = (
    ("runbook", "migrate", "supports", None),
    ("sqlite", "postgres", "contradicts", None),
    ("sqlite", "postgres", "replaces", None),
    ("billing", "rounding", "relates_to", REASON),
)

# The pair the guard tests label. A weight-1.0 edge between these two
# beliefs reorders the default `aelf search` result for _QUERY only
# while clustering is on (checked by each guard test's control).
GUARD_PAIR = ("sqlite", "postgres")

# Edge types the docs give a non-zero valence, so a control edge of
# that type must move its far end on feedback
# (docs/concepts/ARCHITECTURE.md, edge valence table).
_PROPAGATING_TYPES = frozenset({"SUPPORTS", "CONTRADICTS", "RELATES_TO"})

_ESTIMATE_RE = {
    "beliefs": re.compile(r"beliefs to label:\s*(\d+)", re.IGNORECASE),
    "candidate_pairs": re.compile(r"candidate pairs:\s*(\d+)", re.IGNORECASE),
    "calls": re.compile(
        r"estimated subagent calls:\s*(\d+)\s*\(\s*belief typing\s*(\d+)\s*,"
        r"\s*edge labeling\s*(\d+)\s*\)",
        re.IGNORECASE,
    ),
}


# ---------------------------------------------------------------- harness


def _new_home(root: Path) -> Path:
    """Make a sandbox: home, store dir, transcripts dir, corpus dir."""
    for sub in ("home", "db", "transcripts", "corpus"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def _env(root: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    """A child environment built from nothing, store paths pinned to root.

    ANTHROPIC_API_KEY is absent because nothing copies it in. PATH holds
    only this interpreter's scripts dir and the system dirs, so no
    installed `aelf` and no host `claude` CLI is reachable.
    """
    env = {
        "HOME": str(root / "home"),
        "AELFRICE_DB": str(root / "db" / "memory.db"),
        "AELFRICE_USER_DB": str(root / "db" / "user.db"),
        "AELFRICE_TRANSCRIPTS_DIR": str(root / "transcripts"),
        "AELFRICE_CORE_GATE_BACKGROUND": "0",
        "PATH": os.pathsep.join([str(_BIN), "/usr/bin", "/bin"]),
    }
    for name in ("SYSTEMROOT", "TMPDIR", "TEMP", "TMP"):
        if name in os.environ:
            env[name] = os.environ[name]
    env.update(extra or {})
    return env


def _aelf(
    root: Path,
    *args: str,
    stdin: str | None = None,
    extra: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(_AELF), *args],
        env=_env(root, extra),
        cwd=str(root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        input=stdin,
        timeout=_SUBPROCESS_TIMEOUT,
        check=False,
    )


def _write_corpus(root: Path) -> Path:
    corpus = root / "corpus"
    body = "# Widget service\n\n" + "\n\n".join(SENTENCES.values()) + "\n"
    (corpus / "README.md").write_text(body, encoding="utf-8")
    return corpus


def _db(root: Path) -> Path:
    return root / "db" / "memory.db"


def _query(root: Path, sql: str, params: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
    con = sqlite3.connect(str(_db(root)))
    try:
        return list(con.execute(sql, params).fetchall())
    finally:
        con.close()


def _execute(root: Path, sql: str, rows: list[tuple[Any, ...]]) -> None:
    con = sqlite3.connect(str(_db(root)))
    try:
        con.executemany(sql, rows)
        con.commit()
    finally:
        con.close()


def _clone(src_root: Path, dst_root: Path) -> Path:
    """A fresh sandbox holding a copy of src_root's project store."""
    _new_home(dst_root)
    src = sqlite3.connect(str(_db(src_root)))
    dst = sqlite3.connect(str(_db(dst_root)))
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()
    return dst_root


def _emit(
    root: Path, corpus: Path, *, force: bool = False
) -> dict[str, Any]:
    args = ["onboard", str(corpus), "--emit-candidates", "--yes"]
    if force:
        args.append("--force")
    proc = _aelf(root, *args)
    assert proc.returncode == 0, (
        f"emit-candidates exited {proc.returncode}: {proc.stderr.strip()}"
    )
    payload: dict[str, Any] = json.loads(proc.stdout)
    assert isinstance(payload, dict)
    return payload


def _index_of(payload: dict[str, Any]) -> dict[str, int]:
    """Map each corpus key to its sentence index in an emit payload."""
    by_text = {s["text"]: s["index"] for s in payload["sentences"]}
    missing = [k for k, t in SENTENCES.items() if t not in by_text]
    assert not missing, f"corpus sentences not emitted: {missing}"
    return {k: by_text[t] for k, t in SENTENCES.items()}


def _accept(
    root: Path,
    session_id: str,
    classifications: list[dict[str, Any]],
    edges: list[dict[str, Any]],
) -> dict[str, Any]:
    body = json.dumps({"classifications": classifications, "edges": edges})
    proc = _aelf(
        root,
        "onboard",
        "--accept-classifications",
        "--session-id",
        session_id,
        "--classifications-file",
        "-",
        stdin=body,
    )
    assert proc.returncode == 0, (
        f"accept-classifications exited {proc.returncode}: {proc.stderr.strip()}"
    )
    summary: dict[str, Any] = json.loads(proc.stdout)
    assert isinstance(summary, dict)
    return summary


def _edge_label(
    src: Any, dst: Any, kind: str, reason: str | None = None
) -> dict[str, Any]:
    label: dict[str, Any] = {"src": src, "dst": dst, "kind": kind}
    if reason is not None:
        label["reason"] = reason
    return label


def _classify_all(index: dict[str, int], keys: list[str] | None = None) -> list[dict[str, Any]]:
    chosen = list(SENTENCES) if keys is None else keys
    return [
        {"index": index[k], "belief_type": TYPES[k], "persist": True}
        for k in chosen
    ]


def _onboard(
    root: Path, edges: list[tuple[str, str, str, str | None]]
) -> dict[str, str]:
    """Onboard the corpus with every sentence typed and the given edge
    labels. Returns corpus key -> belief id."""
    _new_home(root)
    corpus = _write_corpus(root)
    payload = _emit(root, corpus)
    index = _index_of(payload)
    labels = [_edge_label(index[s], index[d], k, r) for s, d, k, r in edges]
    _accept(root, payload["session_id"], _classify_all(index), labels)
    return _ids(root)


def _ids(root: Path) -> dict[str, str]:
    by_text = {c: i for i, c in _query(root, "SELECT id, content FROM beliefs")}
    missing = [k for k, t in SENTENCES.items() if t not in by_text]
    assert not missing, f"corpus sentences not stored as beliefs: {missing}"
    return {k: by_text[t] for k, t in SENTENCES.items()}


def _edges_between(root: Path, a: str, b: str) -> list[tuple[str, str, str, float, str | None]]:
    rows = _query(
        root,
        "SELECT src, dst, type, weight, anchor_text FROM edges "
        "WHERE (src = ? AND dst = ?) OR (src = ? AND dst = ?)",
        (a, b, b, a),
    )
    return [(r[0], r[1], r[2], r[3], r[4]) for r in rows]


def _kind_rows(
    root: Path, ids: dict[str, str], pair: tuple[str, str], kind: str
) -> list[tuple[str, str, str, float, str | None]]:
    rows = _edges_between(root, ids[pair[0]], ids[pair[1]])
    return [r for r in rows if r[2] in KIND_TYPES[kind]]


def _search(root: Path, extra: dict[str, str] | None = None) -> list[str]:
    proc = _aelf(root, "search", _QUERY, "--json", extra=extra)
    assert proc.returncode == 0, f"search exited {proc.returncode}: {proc.stderr.strip()}"
    return [str(hit["content"]) for hit in json.loads(proc.stdout)]


def _posterior(root: Path, belief_id: str) -> tuple[float, float]:
    rows = _query(root, "SELECT alpha, beta FROM beliefs WHERE id = ?", (belief_id,))
    assert rows, belief_id
    return (float(rows[0][0]), float(rows[0][1]))


def _confirm(root: Path, belief_id: str) -> None:
    proc = _aelf(root, "confirm", belief_id)
    assert proc.returncode == 0, f"confirm exited {proc.returncode}: {proc.stderr.strip()}"


def _propagation_rows(root: Path) -> list[tuple[str, str]]:
    rows = _query(
        root,
        "SELECT belief_id, source FROM feedback_history WHERE source LIKE 'propagation:%'",
    )
    return [(str(r[0]), str(r[1])) for r in rows]


def _parse_estimate(text: str) -> dict[str, int]:
    found: dict[str, int] = {}
    m = _ESTIMATE_RE["beliefs"].search(text)
    assert m, f"no 'beliefs to label: N' line in:\n{text}"
    found["beliefs"] = int(m.group(1))
    m = _ESTIMATE_RE["candidate_pairs"].search(text)
    assert m, f"no 'candidate pairs: M' line in:\n{text}"
    found["candidate_pairs"] = int(m.group(1))
    m = _ESTIMATE_RE["calls"].search(text)
    assert m, (
        "no 'estimated subagent calls: K (belief typing T, edge labeling E)' "
        f"line in:\n{text}"
    )
    found["subagent_calls"] = int(m.group(1))
    found["belief_typing_calls"] = int(m.group(2))
    found["edge_labeling_calls"] = int(m.group(3))
    return found


def _ref_text(ref: Any, payload: dict[str, Any], root: Path) -> str:
    """Resolve a pair end (sentence index or belief id) to its text."""
    if isinstance(ref, int):
        for s in payload["sentences"]:
            if s["index"] == ref:
                return str(s["text"])
        raise AssertionError(f"pair end {ref} names no sentence in the payload")
    rows = _query(root, "SELECT content FROM beliefs WHERE id = ?", (str(ref),))
    assert rows, f"pair end {ref!r} names no sentence index and no belief"
    return str(rows[0][0])


def _pair_keys(payload: dict[str, Any], root: Path) -> set[frozenset[str]]:
    return {
        frozenset({_ref_text(p["src"], payload, root), _ref_text(p["dst"], payload, root)})
        for p in payload["pairs"]
    }


# ------------------------------------------------------------- (a) fires


@pytest.mark.timeout(300)
def test_onboard_writes_typed_beliefs_and_an_edge_of_each_kind(tmp_path: Path) -> None:
    """Typed beliefs plus at least one edge of each of the four kinds.

    Fails when the edge-writing call is removed: the edges table then
    holds no row for the labeled pairs.
    """
    root = tmp_path / "s"
    ids = _onboard(root, list(EDGE_LABELS))

    stored = dict(_query(root, "SELECT id, type FROM beliefs"))
    for key, want in TYPES.items():
        assert stored[ids[key]] == want, (key, stored[ids[key]], want)

    for src, dst, kind, reason in EDGE_LABELS:
        rows = _kind_rows(root, ids, (src, dst), kind)
        assert rows, f"no {kind} edge between {src} and {dst}"
        if kind in _DIRECTED:
            assert any(r[0] == ids[src] and r[1] == ids[dst] for r in rows), (
                f"{kind} edge doesn't point {src} -> {dst}: {rows}"
            )
        if reason is not None:
            assert any(r[4] and reason in r[4] for r in rows), (
                f"{kind} edge doesn't store its reason: {rows}"
            )


# ---------------------------------------------------------- (b) no API key


@pytest.mark.timeout(300)
@pytest.mark.parametrize("path", ["shell", "host"])
def test_onboard_succeeds_with_the_api_key_unset(tmp_path: Path, path: str) -> None:
    """Both onboarding paths run with ANTHROPIC_API_KEY absent.

    `shell` is `aelf onboard <path>` from a plain shell; `host` is the
    `/aelf:onboard` emit and accept steps with host-supplied labels.
    """
    root = _new_home(tmp_path / "s")
    assert _KEY not in _env(root)
    corpus = _write_corpus(root)
    if path == "shell":
        proc = _aelf(root, "onboard", str(corpus))
        assert proc.returncode == 0, proc.stderr
        (count,) = _query(root, "SELECT COUNT(*) FROM beliefs")[0]
        assert count > 0
    else:
        _onboard(root, [])


@pytest.mark.timeout(120)
@pytest.mark.parametrize(
    "argv",
    [
        ["onboard", "{corpus}", "--llm-classify"],
        ["onboard", "{corpus}", "--llm-classify=true"],
        ["onboard", "{corpus}", "--llm-classify=false"],
        ["doctor", "--classify-orphans"],
        ["doctor", "--classify-orphans", "--dry-run"],
    ],
    ids=[
        "llm-classify",
        "llm-classify-true",
        "llm-classify-false",
        "classify-orphans",
        "classify-orphans-dry-run",
    ],
)
def test_api_key_routes_are_gone(tmp_path: Path, argv: list[str]) -> None:
    """The two API-key classifier routes no longer parse."""
    root = _new_home(tmp_path / "s")
    corpus = _write_corpus(root)
    args = [a.replace("{corpus}", str(corpus)) for a in argv]
    proc = _aelf(root, *args)
    assert proc.returncode == 2, (proc.returncode, proc.stdout, proc.stderr)
    assert "unrecognized arguments" in proc.stderr, proc.stderr
    flag = argv[2] if argv[0] == "onboard" else argv[1]
    flag = flag.split("=")[0]
    helptext = _aelf(root, argv[0], "--help").stdout
    assert flag not in helptext, f"{flag} still in `aelf {argv[0]} --help`"


def _reads_key(tree: ast.Module) -> list[int]:
    """Lines where a module names the key outside a docstring, or imports
    the provider SDK (which reads the key from the environment itself)."""
    docstrings: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                docstrings.add(id(body[0].value))
    hits: list[int] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and _KEY in node.value
            and id(node) not in docstrings
        ):
            hits.append(node.lineno)
        elif isinstance(node, ast.Import) and any(
            a.name == _SDK or a.name.startswith(_SDK + ".") for a in node.names
        ):
            hits.append(node.lineno)
        elif isinstance(node, ast.ImportFrom) and node.module and (
            node.module == _SDK or node.module.startswith(_SDK + ".")
        ):
            hits.append(node.lineno)
    return hits


@pytest.mark.source_scan
@pytest.mark.timeout(120)
def test_no_code_path_reads_the_api_key() -> None:
    """No shipped Python file reads ANTHROPIC_API_KEY.

    Files covered: every `*.py` file under `src/aelfrice/`, recursively
    (the package, its hook entry points, and every subpackage). Slash
    command texts aren't scanned for the key; the next test checks that
    they name no removed route. A file counts as reading the key when a
    string constant outside a docstring contains the key's name (an
    `os.environ` lookup, an `os.getenv` call, a constant later passed to
    one, or a message telling the user to set it), or when it imports the
    provider SDK package (`_SDK`), whose client reads the key from the
    environment on its own. A docstring that mentions the key doesn't
    count.
    """
    files = sorted(_SRC.rglob("*.py"))
    assert len(files) > 50, f"scan found only {len(files)} files under {_SRC}"
    offenders: dict[str, list[int]] = {}
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        hits = _reads_key(tree)
        if hits:
            offenders[str(path.relative_to(_REPO))] = hits
    assert not offenders, f"files that read {_KEY}: {offenders}"


@pytest.mark.source_scan
@pytest.mark.timeout(60)
def test_slash_command_names_no_removed_route() -> None:
    """`/aelf:onboard` no longer sends the shell path through `--llm-classify`."""
    text = _ONBOARD_MD.read_text(encoding="utf-8")
    assert "--llm-classify" not in text
    assert "--classify-orphans" not in text


# --------------------------------------------------------------- (c) usage


@pytest.mark.timeout(300)
def test_check_prints_counts_and_estimate_with_edge_labeling(tmp_path: Path) -> None:
    """`--check` prints the belief count, candidate pair count, and an
    estimate of subagent calls with edge labeling in it, and writes
    nothing."""
    root = _new_home(tmp_path / "s")
    corpus = _write_corpus(root)
    proc = _aelf(root, "onboard", str(corpus), "--check")
    assert proc.returncode == 0, proc.stderr
    est = _parse_estimate(proc.stdout)
    assert est["beliefs"] == len(SENTENCES)
    assert est["candidate_pairs"] >= 1
    assert est["belief_typing_calls"] >= 1
    assert est["edge_labeling_calls"] >= 1
    assert est["subagent_calls"] == est["belief_typing_calls"] + est["edge_labeling_calls"]
    assert _query(root, "SELECT COUNT(*) FROM beliefs")[0][0] == 0
    assert _query(root, "SELECT COUNT(*) FROM onboard_sessions")[0][0] == 0


@pytest.mark.timeout(300)
def test_nothing_is_handed_out_for_labeling_without_confirmation(tmp_path: Path) -> None:
    """Without `--yes`, `--emit-candidates` prints the estimate and hands
    out no work. With it, the payload matches the estimate `--check`
    printed."""
    root = _new_home(tmp_path / "s")
    corpus = _write_corpus(root)
    check = _parse_estimate(_aelf(root, "onboard", str(corpus), "--check").stdout)

    proc = _aelf(root, "onboard", str(corpus), "--emit-candidates")
    shown = proc.stdout + proc.stderr
    assert _parse_estimate(shown) == check
    leaked = [k for k, t in SENTENCES.items() if t in shown]
    assert not leaked, f"candidate text handed out without confirmation: {leaked}"
    assert _query(root, "SELECT COUNT(*) FROM onboard_sessions")[0][0] == 0
    assert _query(root, "SELECT COUNT(*) FROM beliefs")[0][0] == 0

    payload = _emit(root, corpus)
    assert len(payload["sentences"]) == check["beliefs"]
    assert len(payload["pairs"]) == check["candidate_pairs"]
    assert payload["estimate"] == check


@pytest.mark.source_scan
@pytest.mark.timeout(60)
def test_slash_command_confirms_before_it_hands_out_work() -> None:
    """`/aelf:onboard` shows the estimate (`--check`) first, asks for
    confirmation, and only then emits with `--yes`."""
    text = _ONBOARD_MD.read_text(encoding="utf-8")
    first_check = text.find("--check")
    first_emit = text.find("--emit-candidates")
    assert 0 <= first_check < first_emit, "estimate must come before emit"
    assert "confirm" in text[first_check:first_emit].lower()
    for line in text.splitlines():
        if "aelf onboard" in line and "--emit-candidates" in line:
            assert "--yes" in line, line
    assert "edge" in text[first_check:first_emit].lower(), (
        "the estimate step must cover edge labeling"
    )


@pytest.mark.timeout(300)
def test_interrupted_run_resumes_without_relabeling(tmp_path: Path) -> None:
    """A run cut off after part of the typing, then after part of the
    edge labeling, hands out only what is still unlabeled."""
    root = _new_home(tmp_path / "s")
    corpus = _write_corpus(root)

    first = _emit(root, corpus)
    index = _index_of(first)
    typed_first = ["postgres", "prs", "rounding"]
    _accept(root, first["session_id"], _classify_all(index, typed_first), [])

    second = _emit(root, corpus)
    rest = [k for k in SENTENCES if k not in typed_first]
    assert sorted(s["text"] for s in second["sentences"]) == sorted(
        SENTENCES[k] for k in rest
    ), "resume re-handed out sentences already typed"
    assert second["pairs"], "the resumed run has no pairs to label"
    index2 = {s["text"]: s["index"] for s in second["sentences"]}
    labeled = second["pairs"][:2]
    edge_labels = [_edge_label(labeled[0]["src"], labeled[0]["dst"], "supports")]
    if len(labeled) > 1:
        edge_labels.append(_edge_label(labeled[1]["src"], labeled[1]["dst"], "none"))
    labeled_keys = {
        frozenset({_ref_text(p["src"], second, root), _ref_text(p["dst"], second, root)})
        for p in labeled
    }
    _accept(
        root,
        second["session_id"],
        [
            {"index": index2[SENTENCES[k]], "belief_type": TYPES[k], "persist": True}
            for k in rest
        ],
        edge_labels,
    )

    third = _emit(root, corpus)
    assert third["sentences"] == []
    assert not (_pair_keys(third, root) & labeled_keys), (
        "resume re-handed out pairs already labeled"
    )
    assert third["estimate"]["belief_typing_calls"] == 0

    stored = dict(_query(root, "SELECT content, type FROM beliefs"))
    for key in SENTENCES:
        assert stored[SENTENCES[key]] == TYPES[key], key


# ------------------------------------------------ (d) written, not used


@pytest.mark.timeout(600)
@pytest.mark.parametrize("kind", KINDS)
def test_onboard_edges_stay_out_of_default_clustering(tmp_path: Path, kind: str) -> None:
    """Onboarding's edges change no default `aelf search` result.

    Removing them from the store leaves the result as it was. This is
    stricter than clustering alone: any default use of the edge, its
    weight, or its stored reason fails it,
    per the "Written, not used" ruling. Control: in
    a store onboarded with no edge labels, the same edge rows written by
    another writer at weight 1.0 do change the result, and only while
    clustering is on, so the scenario reaches the clustering step.
    """
    onboarded = tmp_path / "onboarded"
    src_key, dst_key = GUARD_PAIR
    ids = _onboard(onboarded, [(src_key, dst_key, kind, REASON if kind == "relates_to" else None)])
    rows = _kind_rows(onboarded, ids, GUARD_PAIR, kind)
    assert rows, f"onboarding wrote no {kind} edge between {src_key} and {dst_key}"

    with_edges = _clone(onboarded, tmp_path / "with")
    without = _clone(onboarded, tmp_path / "without")
    _execute(
        without,
        "DELETE FROM edges WHERE src = ? AND dst = ? AND type = ?",
        [(r[0], r[1], r[2]) for r in rows],
    )

    plain = tmp_path / "plain"
    plain_ids = _onboard(plain, [])
    by_id = {v: k for k, v in ids.items()}
    # No anchor text on the control: it shows clustering sensitivity only.
    control_rows = [
        (plain_ids[by_id[r[0]]], plain_ids[by_id[r[1]]], r[2], 1.0, None) for r in rows
    ]
    base = _clone(plain, tmp_path / "base")
    base_off = _clone(plain, tmp_path / "base_off")
    ctrl = _clone(plain, tmp_path / "ctrl")
    ctrl_off = _clone(plain, tmp_path / "ctrl_off")
    insert = "INSERT INTO edges (src, dst, type, weight, anchor_text) VALUES (?, ?, ?, ?, ?)"
    _execute(ctrl, insert, control_rows)
    _execute(ctrl_off, insert, control_rows)
    off = {"AELFRICE_INTENTIONAL_CLUSTERING": "0"}
    assert _search(ctrl) != _search(base), "control: an edge doesn't reach clustering here"
    assert _search(ctrl_off, off) == _search(base_off, off), (
        "control: the edge acts through something other than clustering"
    )

    assert _search(with_edges) == _search(without), (
        f"onboarding's {kind} edge changed the default search result"
    )


@pytest.mark.timeout(600)
@pytest.mark.parametrize("kind", KINDS)
def test_onboard_edges_stay_out_of_the_confidence_nudge(tmp_path: Path, kind: str) -> None:
    """Feedback on one end of an onboarding edge moves nothing at the other.

    `aelf confirm` on both ends writes no `propagation:` feedback row and
    leaves the far end's posterior unchanged. Control: the same edge rows
    written by another writer at weight 1.0 do propagate, for each edge
    type the docs give a non-zero valence (SUPERSEDES has valence 0, so a
    replaces edge stored as SUPERSEDES has no control).
    """
    onboarded = tmp_path / "onboarded"
    src_key, dst_key = GUARD_PAIR
    ids = _onboard(onboarded, [(src_key, dst_key, kind, REASON if kind == "relates_to" else None)])
    rows = _kind_rows(onboarded, ids, GUARD_PAIR, kind)
    assert rows, f"onboarding wrote no {kind} edge between {src_key} and {dst_key}"

    a, b = ids[src_key], ids[dst_key]
    before_b = _posterior(onboarded, b)
    _confirm(onboarded, a)
    assert _posterior(onboarded, b) == before_b
    before_a = _posterior(onboarded, a)
    _confirm(onboarded, b)
    assert _posterior(onboarded, a) == before_a
    assert _propagation_rows(onboarded) == [], (
        f"onboarding's {kind} edge carried a confidence nudge"
    )

    if not any(r[2] in _PROPAGATING_TYPES for r in rows):
        return
    plain = tmp_path / "plain"
    plain_ids = _onboard(plain, [])
    by_id = {v: k for k, v in ids.items()}
    _execute(
        plain,
        "INSERT INTO edges (src, dst, type, weight, anchor_text) VALUES (?, ?, ?, ?, ?)",
        [(plain_ids[by_id[r[0]]], plain_ids[by_id[r[1]]], r[2], 1.0, r[4]) for r in rows],
    )
    _confirm(plain, plain_ids[src_key])
    _confirm(plain, plain_ids[dst_key])
    assert _propagation_rows(plain), "control: the edge carries no nudge in this scenario"


# ------------------------------------------------------------ (e) locks


@pytest.mark.timeout(300)
def test_locked_beliefs_are_never_relabeled(tmp_path: Path) -> None:
    """A belief locked before onboarding, and one locked after it, keep
    their type, lock, and origin through onboarding and a forced
    re-onboard, and neither is handed out for labeling."""
    root = _new_home(tmp_path / "s")
    corpus = _write_corpus(root)
    proc = _aelf(root, "lock", SENTENCES["postgres"])
    assert proc.returncode == 0, proc.stderr

    def locked() -> dict[str, tuple[str, str, str]]:
        return {
            str(r[0]): (str(r[1]), str(r[2]), str(r[3]))
            for r in _query(
                root,
                "SELECT content, type, lock_level, origin FROM beliefs WHERE lock_level = 'user'",
            )
        }

    first = _emit(root, corpus)
    handed = {s["text"] for s in first["sentences"]}
    assert SENTENCES["postgres"] not in handed
    _accept(
        root,
        first["session_id"],
        [
            {"index": s["index"], "belief_type": "factual", "persist": True}
            for s in first["sentences"]
        ],
        [],
    )
    proc = _aelf(root, "lock", SENTENCES["billing"])
    assert proc.returncode == 0, proc.stderr
    before = locked()
    assert set(before) == {SENTENCES["postgres"], SENTENCES["billing"]}

    again = _emit(root, corpus, force=True)
    handed = {s["text"] for s in again["sentences"]}
    assert not handed & set(before), "a locked belief was handed out for relabeling"
    _accept(
        root,
        again["session_id"],
        [
            {"index": s["index"], "belief_type": "preference", "persist": True}
            for s in again["sentences"]
        ],
        [],
    )
    assert locked() == before
