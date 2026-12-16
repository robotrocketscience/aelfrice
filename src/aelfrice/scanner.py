"""Project scanner for onboarding.

Three extractors only in v1.0 (pre-commit `MVP_SCOPE.md`):
  - filesystem walk over docs (.md / .rst / .txt / .adoc)
  - basic git log (last N commits)
  - simple AST over .py files (top-level docstrings, class/function names)

Each extractor returns a list of `SentenceCandidate(text, source)`. The
`scan_repo` orchestrator combines them, classifies each candidate via
`classification.classify_sentence`, and inserts the persistable results
as Beliefs into a MemoryStore.

The other five extractors from the previous codebase (HRR-related,
doc-cross-reference, citation, sentence-decomposition, structural) are
explicitly deferred to a later release. v1.0 ships only the three
above.
"""
from __future__ import annotations

import ast
import hashlib
import os
import re
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

from aelfrice.classification_core import INGEST_CLASSIFIER_VERSION, rule_set_hash
from aelfrice.derivation import belief_id, content_hash
from aelfrice.derivation_worker import run_worker
from aelfrice.extraction import CODE_FENCE_RE as CODE_FENCE_RE, strip_code_fences
from aelfrice.inedible import is_inedible
from aelfrice.ingest import ingest_jsonl_with_counts, iter_jsonl_user_turns
from aelfrice.models import (
    CORROBORATION_SOURCE_FILESYSTEM_INGEST,
    INGEST_SOURCE_FILESYSTEM,
)
from aelfrice.noise_filter import NoiseConfig, is_noise
from aelfrice.sentence_partition import partition_sentences
from aelfrice.store import MemoryStore

# Optional routing path. `LLMRouter` is a Protocol the scanner depends
# on; no shipped caller passes one since the API-key classifier was
# removed, so `scan_repo` runs the regex path. Tests pass a mock.
from typing import Protocol

# Directories the scanner never descends into. Standard "build artefact"
# locations, version-control internals, and coding-agent host config
# (.claude holds settings plus full repo copies under worktrees/ —
# scanning it inflates candidates ~27x and pollutes provenance, #954).
_SKIP_DIRS: Final[frozenset[str]] = frozenset({
    ".venv",
    "venv",
    "__pycache__",
    ".git",
    ".claude",
    "node_modules",
    ".egg-info",
    "target",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "dist",
    "build",
    ".tox",
    "vendor",
    ".next",
    ".nuxt",
})

# Documentation file extensions handled by the filesystem extractor.
_DOC_EXTENSIONS: Final[frozenset[str]] = frozenset({
    ".md",
    ".rst",
    ".txt",
    ".adoc",
})

_TRANSCRIPT_EXTENSION: Final[str] = ".jsonl"

# Minimum paragraph length (in chars) to treat as a belief candidate.
# Stops trivial one-liners from polluting the store.
_MIN_PARAGRAPH_CHARS: Final[int] = 24

# Maximum paragraph length (in chars); a longer paragraph is dropped
# (#1616). A data file with no blank lines is one "paragraph", and one
# such file produced a 54 MB candidate that went whole into a classifier
# prompt. 4,000 sits just above the measured p99 of real doc paragraphs
# (3,541), so it drops about 1% of candidates and keeps a candidate
# near 1k tokens.
_MAX_PARAGRAPH_CHARS: Final[int] = 4_000


@dataclass
class SentenceCandidate:
    """A unit of text extracted from a project file, awaiting classification.

    Fields:
    - text: paragraph-shaped string, stripped of surrounding whitespace
    - source: stable identifier for the origin (e.g. `doc:README.md`,
      `git:commit:abcdef`, `ast:src/foo.py:bar`); read by the
      classifier and stored on the Belief for provenance
    - commit_date: ISO-8601 author date of the most recent commit that
      touched the source file (or, for `git:commit:*` candidates, the
      commit's own date). `None` for files outside any git work-tree
      and for files with no commit history (newly added, untracked).
      v1.1.0 git-recency feature: when set, scan_repo uses this as
      `belief.created_at`. The posterior decay this was written to feed
      was never wired and was deleted in #1369, so the date now serves
      the temporal lanes and the age reports that read `created_at`.
    """

    text: str
    source: str
    commit_date: str | None = None


class LLMRouter(Protocol):
    """Minimal interface scanner needs from an LLM-classify driver.

    No shipped caller passes one; tests pass a mock.

    Contract: `classify` returns one route per candidate in input
    order. The router is responsible for batching, telemetry, and
    regex fallback on transient failure. Auth failures, SDK mismatches,
    and token-cap aborts are signalled to the caller by raising. Scanner
    does not catch them so the cli wrapper can map to exit codes.
    """

    def classify(
        self,
        candidates: "list[SentenceCandidate]",
    ) -> "list[LLMRoute]":
        ...


@dataclass
class LLMRoute:
    """Per-candidate output of the router.

    `belief_type`, `origin`, `persist`, `alpha`, `beta` are the
    fields scanner needs to write a Belief. `audit_source` (when set)
    is written to feedback_history for fallback insertions.
    """

    belief_type: str
    origin: str
    persist: bool
    alpha: float
    beta: float
    audit_source: str | None = None


def _derive_scan_session_id(root: Path, timestamp: str) -> str:
    """Synthetic session_id for filesystem scans.

    Stable across two scans of the same tree at the same timestamp; the
    timestamp differs per invocation so each scan run gets its own id.
    A 16-hex sha256 prefix, the shape of the other derived session ids,
    so downstream consumers can treat all session_id values uniformly.
    """
    raw = f"scan:{root}:{timestamp}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _prepare_scan_candidates(
    store: MemoryStore,
    candidates: list[SentenceCandidate],
    cfg: NoiseConfig,
    llm_router: LLMRouter | None,
) -> tuple[list[SentenceCandidate], list[LLMRoute] | None, int, int]:
    """Filter noise, dedup against existing keys if routing, and run `llm_router`."""
    skipped_noise = 0
    skipped_existing = 0
    filtered: list[SentenceCandidate] = []
    for candidate in candidates:
        if is_noise(candidate.text, cfg):
            skipped_noise += 1
            continue
        filtered.append(candidate)

    to_classify: list[SentenceCandidate] = filtered
    if llm_router is not None:
        # #1883: drop candidates whose deterministic id or content_hash is
        # already stored (including retired tombstones) before invoking the
        # router so re-scans never re-classify already-stored content.
        candidate_ids = [belief_id(c.text, c.source) for c in filtered]
        candidate_hashes = [content_hash(c.text) for c in filtered]
        existing_ids, existing_hashes = store.existing_belief_keys(
            candidate_ids, candidate_hashes,
        )
        remaining: list[SentenceCandidate] = []
        for candidate, cand_id, cand_hash in zip(
            filtered, candidate_ids, candidate_hashes, strict=True,
        ):
            if cand_id in existing_ids or cand_hash in existing_hashes:
                skipped_existing += 1
                continue
            remaining.append(candidate)
        to_classify = remaining

    routes: list[LLMRoute] | None = None
    if llm_router is not None and to_classify:
        routes = llm_router.classify(to_classify)
        if len(routes) != len(to_classify):
            # The router contract requires one-route-per-candidate
            # in input order. A length mismatch is a programming
            # error, not a user-visible state.
            raise RuntimeError(
                f"llm_router.classify returned {len(routes)} routes for "
                f"{len(to_classify)} candidates"
            )
    return to_classify, routes, skipped_noise, skipped_existing


def _record_scan_ingest_rows(
    store: MemoryStore,
    to_classify: list[SentenceCandidate],
    routes: list[LLMRoute] | None,
    sid: str,
    timestamp: str,
) -> tuple[list[str], int]:
    """Record one ingest_log row per persistable candidate."""
    log_ids: list[str] = []
    skipped_non_persisting = 0
    for idx, candidate in enumerate(to_classify):
        created_at = candidate.commit_date or timestamp
        raw_meta: dict[str, Any] = {
            "call_site": CORROBORATION_SOURCE_FILESYSTEM_INGEST,
        }
        if routes is not None:
            route = routes[idx]
            if not route.persist:
                # persist=False is consumed before any state change —
                # no log row, no worker work. Counted for visibility.
                skipped_non_persisting += 1
                continue
            overrides: dict[str, Any] = {
                "belief_type": route.belief_type,
                "origin": route.origin,
                "alpha": route.alpha,
                "beta": route.beta,
            }
            if route.audit_source is not None:
                overrides["audit_source"] = route.audit_source
            raw_meta["route_overrides"] = overrides
        log_id = store.record_ingest(
            source_kind=INGEST_SOURCE_FILESYSTEM,
            source_path=candidate.source,
            raw_text=candidate.text,
            session_id=sid,
            ts=created_at,
            raw_meta=raw_meta,
            classifier_version=INGEST_CLASSIFIER_VERSION,
            rule_set_hash=rule_set_hash(),
        )
        log_ids.append(log_id)
    return log_ids, skipped_non_persisting


def _count_scan_worker_outcomes(
    store: MemoryStore,
    log_ids: list[str],
    ids_before: set[str],
) -> tuple[int, int, int]:
    """Run the derivation worker and tally inserted/existing/non-persisting counts."""
    inserted = 0
    skipped_existing = 0
    skipped_non_persisting = 0
    if not log_ids:
        return inserted, skipped_existing, skipped_non_persisting
    run_worker(store)
    seen_new: set[str] = set()
    for log_id in log_ids:
        entry = store.get_ingest_log_entry(log_id)
        if entry is None:
            continue
        ids = entry.get("derived_belief_ids")
        if not isinstance(ids, list) or not ids:
            skipped_non_persisting += 1
            continue
        for bid in ids:
            if not isinstance(bid, str):
                continue
            if bid in ids_before:
                skipped_existing += 1
            elif bid not in seen_new:
                seen_new.add(bid)
                inserted += 1
            else:
                # Same belief id already counted in this scan
                # (two log rows hashed to the same id).
                skipped_existing += 1
    return inserted, skipped_existing, skipped_non_persisting


def scan_repo(
    store: MemoryStore,
    root: Path,
    now: str | None = None,
    *,
    noise_config: NoiseConfig | None = None,
    llm_router: LLMRouter | None = None,
    session_id: str | None = None,
) -> ScanResult:
    """Run all three extractors on `root`, classify each candidate, and
    insert persistable results as Beliefs in the store, then ingest
    discovered `*.jsonl` session transcripts (#2030).

    Idempotent: a belief id is `sha256(source\\x00text)[:16]`, so
    re-scanning the same tree produces no duplicates. Existing beliefs
    are detected via `MemoryStore.insert_or_corroborate()`'s content-hash
    lookup (`get_belief_by_content_hash`) and left as they are, with no
    corroboration row: re-reading a file is not a re-assertion (#1615).

    Non-persistable candidates (classifier returned `persist=False` —
    empty paragraphs, question-form sentences) are counted in
    `skipped_non_persisting` for visibility but never reach the store.
    Noise candidates (markdown headings, checklist blocks, three-word
    fragments, license boilerplate, plus any extra patterns from
    `.aelfrice.toml`) are counted in `skipped_noise` and never reach
    the classifier.

    `noise_config` controls the noise filter. `None` (default)
    discovers `.aelfrice.toml` by walking up from `root`; pass an
    explicit `NoiseConfig` to override discovery (tests, library use).

    Filesystem, git-log, and AST candidates form no edges here. Discovered
    `*.jsonl` transcript files in `root` are ingested through
    `ingest_jsonl_with_counts`, which creates `DERIVED_FROM` and
    `TEMPORAL_NEXT` edges between consecutive user turns per session.

    Returns a ScanResult summarizing what happened. Pure-stdlib
    orchestration: no third-party deps, deterministic for any stable
    input tree + clock supplied via `now`.
    """
    timestamp = now if now is not None else _utc_now_iso()
    sid = session_id if session_id is not None else _derive_scan_session_id(
        root, timestamp,
    )
    cfg: NoiseConfig = (
        noise_config
        if noise_config is not None
        else NoiseConfig.discover(root)
    )

    # v1.1.0 git-recency: one git invocation produces a map of
    # {relative-path: most-recent-author-date}. Extractors enrich each
    # SentenceCandidate with the matching commit_date so the eventual
    # belief gets `created_at = commit_date` instead of wall-clock now.
    # Files outside git, untracked files, and the entire fallback when
    # git is unavailable all yield commit_date=None and the wall-clock
    # path applies as before.
    recency = _build_file_recency_map(root)

    candidates: list[SentenceCandidate] = []
    candidates.extend(extract_filesystem(root, recency=recency))
    candidates.extend(extract_git_log(root))
    candidates.extend(extract_ast(root, recency=recency))

    inserted = 0
    skipped_existing = 0
    skipped_non_persisting = 0
    skipped_noise = 0

    # Both paths defer belief materialization to
    # `derivation_worker.run_worker` (#264 part 2 for regex; #265 PR-B
    # for the LLM-classify path). Each persistable candidate appends one
    # unstamped row to `ingest_log`; one worker invocation at end-of-scan
    # stamps every row, dedup-or-corroborates against `beliefs`, and
    # writes edges. Snapshot the canonical id set up front so we can
    # back-fill scanner accounting from log entries after the worker
    # runs (preserves the public ScanResult contract).
    #
    # The LLM-vs-regex distinction lives in `raw_meta["route_overrides"]`:
    # when present, the worker post-splices the router's
    # type/origin/alpha/beta onto derive()'s output and emits the
    # audit_source feedback row on insert. When absent, the worker runs
    # the deterministic classifier and writes no audit row.
    ids_before: set[str] = set(store.list_belief_ids())
    log_ids: list[str] = []

    # Two-pass when an llm_router is supplied: first collect the
    # noise-filtered candidates, then route them all through the
    # batched LLM call. Single-pass when no router (default OFF):
    # the regex path delegates to the derivation worker after the loop.
    to_classify, routes, skipped_noise, skipped_existing = _prepare_scan_candidates(
        store, candidates, cfg, llm_router,
    )
    log_ids, skipped_non_persisting = _record_scan_ingest_rows(
        store, to_classify, routes, sid, timestamp,
    )

    # End-of-batch worker invocation. Idempotent: scans every unstamped
    # row in the store, including any orphaned by a crashed prior scan.
    # Ours are the rows we just appended; the worker derives, dedups,
    # and stamps each with `derived_belief_ids`. Calling once per scan
    # rather than per candidate keeps the cost O(unstamped) instead of
    # O(unstamped × candidates).
    w_inserted, w_existing, w_non_persisting = _count_scan_worker_outcomes(
        store, log_ids, ids_before,
    )
    inserted += w_inserted
    skipped_existing += w_existing
    skipped_non_persisting += w_non_persisting

    total_candidates = len(candidates)
    for transcript_path in _iter_transcript_files(root):
        try:
            tr_result, tr_existing, tr_non_persisting, tr_seen = (
                ingest_jsonl_with_counts(
                    store,
                    transcript_path,
                    inedible_root=root,
                    encoding_errors="replace",
                )
            )
        except OSError:
            continue
        inserted += tr_result.beliefs_inserted
        skipped_existing += tr_existing
        skipped_non_persisting += tr_non_persisting
        total_candidates += tr_seen

    return ScanResult(
        inserted=inserted,
        skipped_existing=skipped_existing,
        skipped_non_persisting=skipped_non_persisting,
        total_candidates=total_candidates,
        skipped_noise=skipped_noise,
    )


def _iter_files(
    root: Path,
    extensions: frozenset[str],
    *,
    lowercase_suffix: bool = True,
) -> list[Path]:
    """Return files under root matching `extensions` in deterministic sorted order.

    Skips _SKIP_DIRS at every level and INEDIBLE entries. Symlinks are not
    followed (avoids infinite loops and lets users opt out of scanning
    shared volumes by symlinking them in).
    """
    out: list[Path] = []
    if not root.exists() or not root.is_dir():
        return out

    # Manual recursion so we can prune SKIP_DIRS deterministically.
    stack: list[Path] = [root]
    while stack:
        current = stack.pop()
        try:
            entries = sorted(current.iterdir(), key=lambda p: p.name)
        except (PermissionError, OSError):
            continue
        for entry in entries:
            if entry.is_symlink():
                continue
            if entry.is_dir():
                if entry.name in _SKIP_DIRS:
                    continue
                if is_inedible(entry):
                    continue
                stack.append(entry)
                continue
            suffix = entry.suffix.lower() if lowercase_suffix else entry.suffix
            if suffix in extensions:
                if is_inedible(entry):
                    continue
                out.append(entry)
    out.sort()
    return out


def _iter_doc_files(root: Path) -> list[Path]:
    """Return the doc files under root in deterministic sorted order."""
    return _iter_files(root, _DOC_EXTENSIONS)


def _iter_transcript_files(root: Path) -> list[Path]:
    """Return past session transcript files (.jsonl) under root in sorted order."""
    return _iter_files(root, frozenset({_TRANSCRIPT_EXTENSION}))


# GFM pipe-table delimiter cell (`---`, `:---`, `---:`, `:---:`) and
# ATX heading guard so headings containing `|` are never read as headers.
_TABLE_SEP_CELL_RE: Final[re.Pattern[str]] = re.compile(r"^[ \t]*:?-{1,}:?[ \t]*$")
_ATX_HEADING_RE: Final[re.Pattern[str]] = re.compile(r"^[ \t]*#{1,6}[ \t]+\S")


def _is_table_separator(line: str) -> bool:
    """Return True if `line` is a GFM markdown pipe-table delimiter row."""
    stripped = line.rstrip("\r\n").strip(" \t")
    if "|" not in stripped:
        return False
    inner = stripped[1:] if stripped.startswith("|") else stripped
    if inner.endswith("|"):
        inner = inner[:-1]
    cells = inner.split("|")
    if len(cells) < 2 and not (stripped.startswith("|") and stripped.endswith("|")):
        return False
    return all(_TABLE_SEP_CELL_RE.match(cell) is not None for cell in cells)


def _is_pipe_table_line(line: str, *, require_leading_pipe: bool = False) -> bool:
    """Return True if `line` can participate as a header or body row of a pipe table."""
    body = line.rstrip("\r\n")
    stripped = body.strip(" \t")
    if not stripped or "|" not in stripped:
        return False
    if require_leading_pipe:
        return stripped.startswith("|")
    if _ATX_HEADING_RE.match(body) is not None:
        return False
    return not stripped.startswith(("```", ">"))


def _strip_markdown_tables(text: str) -> str:
    """Remove markdown pipe-table blocks while preserving surrounding prose.

    Matches a pipe-containing header line immediately followed by a GFM
    delimiter row (`|---|---|`, `|:---|---:|`, `--- | ---`, etc.) and any
    contiguous pipe rows. Replaced with a blank line so prose directly
    above and below a table stays separated into distinct paragraphs.
    """
    lines = text.splitlines(keepends=True)
    n = len(lines)
    out: list[str] = []
    i = 0
    while i < n:
        if i + 1 < n and _is_pipe_table_line(lines[i]) and _is_table_separator(lines[i + 1]):
            sep_stripped = lines[i + 1].rstrip("\r\n").strip(" \t")
            header_stripped = lines[i].rstrip("\r\n").strip(" \t")
            outer_piped = sep_stripped.startswith("|") or header_stripped.startswith("|")
            j = i + 2
            while j < n and _is_pipe_table_line(lines[j], require_leading_pipe=outer_piped):
                j += 1
            out.append("\n")
            i = j
            continue
        out.append(lines[i])
        i += 1
    return "".join(out)


def _split_paragraphs(text: str) -> list[str]:
    """Split a document into paragraph-shaped units.

    Paragraph boundary: one or more blank lines. Leading/trailing
    whitespace stripped per paragraph. Paragraphs shorter than
    _MIN_PARAGRAPH_CHARS dropped (markdown headings, list bullets, code
    fence markers, etc.).

    Fenced code regions are removed first (#1371 §10), using the same
    `extraction.CODE_FENCE_RE` the transcript path uses, so one document
    ingested through onboard and through `extract_sentences` yields the
    same beliefs. Before this, `is_noise`'s four categories had no fence
    rule and a fenced block over `_MIN_PARAGRAPH_CHARS` was stored
    verbatim as a belief on the onboard path only.

    Markdown pipe-table blocks are removed next (#1942 Amendment T):
    a header row followed by a GFM delimiter row (`|---|---|`,
    `|:---|---:|`, etc.) and any contiguous pipe rows are replaced with
    a blank line before splitting, so table blocks are not emitted as
    oversized `factual` candidates while prose above and below tables
    stays intact as separate paragraphs.

    Stripping precedes the split, matching `extract_sentences`' ordering:
    a fence sitting between blank lines collapses to whitespace and its
    paragraph drops on length, while a fence inline in a prose paragraph
    leaves the prose intact. An *unterminated* fence matches nothing and
    is left alone — also matching the transcript path, so the two agree
    on the malformed case rather than only the well-formed one.
    """
    cleaned = _strip_markdown_tables(strip_code_fences(text, " "))
    raw_paragraphs = [p.strip() for p in cleaned.split("\n\n")]
    return [p for p in raw_paragraphs if len(p) >= _MIN_PARAGRAPH_CHARS]


_GIT_LOG_DEFAULT_LIMIT: Final[int] = 100
_GIT_LOG_TIMEOUT_SECONDS: Final[float] = 5.0
_ALLOWED_GIT_SUBCOMMANDS: Final[frozenset[str]] = frozenset({
    "diff-tree",
    "ls-tree",
    "log",
})

_PY_EXTENSION: Final[str] = ".py"


@dataclass
class ScanResult:
    """Aggregate outcome of a scan_repo run.

    Fields:
    - inserted: count of new beliefs added to the store
    - skipped_existing: count of candidates whose deterministic id was
      already present (re-scan idempotence)
    - skipped_non_persisting: count of candidates the classifier
      flagged persist=False (questions, empty paragraphs)
    - total_candidates: sum across all extractors before filtering
    - skipped_noise: count of candidates dropped by the v1.0.1
      noise_filter before classification (markdown headings,
      checklist blocks, three-word fragments, license boilerplate)
    """

    inserted: int
    skipped_existing: int
    skipped_non_persisting: int
    total_candidates: int
    skipped_noise: int = 0


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_date_to_utc(iso: str) -> str:
    """Rewrite a git `%aI` author date in the stored UTC form (#1611).

    git keeps the author's local offset (`...T10:00:00-08:00`), and
    `created_at` is ordered as text, so a store that mixes offsets with
    the `Z` rows every other writer produces sorts out of real order.
    A value that does not parse as an aware datetime is returned as is:
    this function only changes the form of a date, never which line is
    taken as one.
    """
    try:
        parsed = datetime.fromisoformat(iso)
    except ValueError:
        return iso
    if parsed.tzinfo is None:
        return iso
    return parsed.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _run_git(root: Path, args: Sequence[str]) -> bytes | None:
    """Run an allowlisted read-only git subcommand against `root`."""
    if not args or args[0] not in _ALLOWED_GIT_SUBCOMMANDS:
        return None
    git_bin = shutil.which("git")
    if git_bin is None:
        return None
    try:
        res = subprocess.run(  # noqa: S603 git binary resolved via shutil.which; allowlisted list argv, no shell
            [git_bin, "-C", str(root), *args],
            capture_output=True,
            timeout=_GIT_LOG_TIMEOUT_SECONDS,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if res.returncode != 0:
        return None
    return res.stdout


def _git_diff_tree_paths(
    root: Path, parent_sha: str, commit_sha: str,
) -> set[str] | None:
    """Paths differing between `parent_sha` and `commit_sha`, or None on error."""
    if (
        not parent_sha
        or not commit_sha
        or parent_sha.startswith("-")
        or commit_sha.startswith("-")
    ):
        return None
    stdout = _run_git(
        root,
        (
            "diff-tree",
            "-r",
            "--no-renames",
            "--name-only",
            "-z",
            parent_sha,
            commit_sha,
        ),
    )
    if stdout is None:
        return None
    return {os.fsdecode(tok) for tok in stdout.split(b"\x00") if tok}


def _git_tracked_paths(root: Path) -> set[str] | None:
    """Return tracked HEAD paths via `git ls-tree`, or None if unavailable."""
    if not root.exists() or not root.is_dir() or not (root / ".git").exists():
        return None
    ls_stdout = _run_git(root, ("ls-tree", "-r", "--name-only", "-z", "HEAD"))
    if ls_stdout is None:
        return None
    tracked = {os.fsdecode(tok) for tok in ls_stdout.split(b"\x00") if tok}
    return tracked or None


def _parse_git_log_commits(
    log_stdout: bytes,
) -> list[tuple[str, list[str], str, set[str]]] | None:
    """Parse null-delimited `git log` output into `(sha, parents, date_utc, changed)`."""
    commits: list[tuple[str, list[str], str, set[str]]] = []
    at_header = False
    for token in log_stdout.split(b"\x00"):
        if not token:
            at_header = True
            continue
        if at_header:
            at_header = False
            header, _, first_path = token.partition(b"\n")
            parts = header.decode("ascii", errors="replace").split("\x01")
            if len(parts) != 3:
                return None
            sha, parents_str, raw_date = parts
            changed: set[str] = set()
            if first_path:
                changed.add(os.fsdecode(first_path))
            commits.append((sha, parents_str.split(), _git_date_to_utc(raw_date), changed))
            continue
        if commits:
            commits[-1][3].add(os.fsdecode(token))
    return commits or None


def _route_path_to_parent(
    root: Path,
    sha: str,
    parents: list[str],
    p: str,
    other_diffs: list[set[str] | None],
    pending: set[str],
    active: dict[str, set[str]],
) -> tuple[bool, bool]:
    """Route `p` to the first TREESAME non-first parent; returns `(routed, ok)`."""
    for idx in range(1, len(parents)):
        od = other_diffs[idx - 1]
        if od is None:
            od = _git_diff_tree_paths(root, parents[idx], sha)
            if od is None:
                return False, False
            other_diffs[idx - 1] = od
        if p not in od:
            pending.discard(p)
            active.setdefault(parents[idx], set()).add(p)
            return True, True
    return False, True


def _apply_single_parent_commit(
    parent_sha: str,
    date_utc: str,
    changed: set[str],
    pending: set[str],
    active: dict[str, set[str]],
    out: dict[str, str],
) -> None:
    """Assign `date_utc` to paths modified in a single-parent commit and forward the rest."""
    matched = pending & changed
    for p in matched:
        out[p] = date_utc
    pending.difference_update(matched)
    if pending:
        if parent_sha in active:
            active[parent_sha].update(pending)
        else:
            active[parent_sha] = pending


def _walk_commits_for_recency(
    root: Path,
    tracked: set[str],
    commits: list[tuple[str, list[str], str, set[str]]],
) -> dict[str, str]:
    """Walk topo-ordered commits with TREESAME merge routing."""
    out: dict[str, str] = {}
    active: dict[str, set[str]] = {commits[0][0]: set(tracked)}

    for sha, parents, date_utc, changed in commits:
        pending = active.pop(sha, None)
        if not pending:
            continue
        if not parents:
            for p in pending & changed:
                out[p] = date_utc
        elif len(parents) == 1:
            _apply_single_parent_commit(
                parents[0], date_utc, changed, pending, active, out,
            )
        else:
            diff_0 = _git_diff_tree_paths(root, parents[0], sha)
            if diff_0 is None:
                return {}
            changed_vs_p0 = pending & diff_0
            if changed_vs_p0:
                other_diffs: list[set[str] | None] = [None] * (len(parents) - 1)
                for p in list(changed_vs_p0):
                    routed, ok = _route_path_to_parent(
                        root, sha, parents, p, other_diffs, pending, active,
                    )
                    if not ok:
                        return {}
                    if not routed:
                        out[p] = date_utc
                        pending.discard(p)
            if pending:
                p0 = parents[0]
                if p0 in active:
                    active[p0].update(pending)
                else:
                    active[p0] = pending
        if len(out) == len(tracked):
            break
    return out


def _build_file_recency_map(root: Path) -> dict[str, str]:
    """Return `{relative-path: most-recent-author-date-iso}` for every
    file in `HEAD`.

    Walks `git ls-tree -r --name-only -z HEAD` once and `git log
    --topo-order --no-renames --name-only -z` once, using lazy
    `git diff-tree` per parent on merge commits actually reached by
    tracked paths so a side-branch edit that a merge discarded is
    pruned by TREESAME parent routing (#1612, #2044).

    Pure stdlib subprocess. Fail-soft to `{}` when `root` is missing, not
    a git work-tree, has no commits, or git fails/times out.
    """
    tracked = _git_tracked_paths(root)
    if tracked is None:
        return {}
    log_stdout = _run_git(
        root,
        (
            "log",
            "--topo-order",
            "--no-renames",
            "--name-only",
            "-z",
            "--pretty=format:%x00%H%x01%P%x01%aI",
        ),
    )
    if log_stdout is None:
        return {}
    commits = _parse_git_log_commits(log_stdout)
    if commits is None:
        return {}
    return _walk_commits_for_recency(root, tracked, commits)


def extract_git_log(
    root: Path,
    limit: int = _GIT_LOG_DEFAULT_LIMIT,
) -> list[SentenceCandidate]:
    """Read recent commit subjects via `git log` and emit one candidate
    per commit.

    Returns the empty list when:
    - `root` is not a directory
    - `root` has no `.git` (not a git repo)
    - `git` binary is missing
    - the subprocess errors or times out (5s budget)
    - the repo has no commits

    Source format: `git:commit:<short-hash>`.

    Output order matches `git log` default (most recent first), capped
    at `limit`. Pure stdlib (subprocess); no third-party git library.
    """
    if not root.exists() or not root.is_dir():
        return []
    if not (root / ".git").exists():
        return []
    if isinstance(limit, bool) or limit < 0:
        return []
    raw_stdout = _run_git(
        root,
        ("log", "--format=%H%x09%aI%x09%s", "-n", str(limit)),
    )
    if raw_stdout is None:
        return []

    candidates: list[SentenceCandidate] = []
    for line in raw_stdout.decode("utf-8", errors="replace").splitlines():
        parts = line.split("\t", 2)
        if len(parts) != 3:
            continue
        sha, iso_date, subject = parts
        subject = subject.strip()
        if not subject:
            continue
        candidates.append(
            SentenceCandidate(
                text=subject,
                source=f"git:commit:{sha[:7]}",
                commit_date=_git_date_to_utc(iso_date) if iso_date else None,
            )
        )
    return candidates


def _iter_py_files(root: Path) -> list[Path]:
    """Return .py files under root in deterministic sorted order.

    Honors the same _SKIP_DIRS exclusions as the doc walk.
    """
    return _iter_files(root, frozenset({_PY_EXTENSION}), lowercase_suffix=False)


def _extract_from_module(
    tree: ast.Module, rel: str
) -> list[SentenceCandidate]:
    """One pass over the module: collect module docstring + top-level
    function and class docstrings.

    No-docstring symbols are skipped (not enough signal). Nested
    functions and methods are skipped (top-level only) — per the
    v1.0 'simple AST' contract.
    """
    out: list[SentenceCandidate] = []

    module_doc = ast.get_docstring(tree)
    if module_doc:
        out.append(
            SentenceCandidate(
                text=module_doc.strip(),
                source=f"ast:{rel}:module",
            )
        )

    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            doc = ast.get_docstring(node)
            if doc:
                out.append(
                    SentenceCandidate(
                        text=doc.strip(),
                        source=f"ast:{rel}:func:{node.name}",
                    )
                )
        elif isinstance(node, ast.AsyncFunctionDef):
            doc = ast.get_docstring(node)
            if doc:
                out.append(
                    SentenceCandidate(
                        text=doc.strip(),
                        source=f"ast:{rel}:func:{node.name}",
                    )
                )
        elif isinstance(node, ast.ClassDef):
            doc = ast.get_docstring(node)
            if doc:
                out.append(
                    SentenceCandidate(
                        text=doc.strip(),
                        source=f"ast:{rel}:class:{node.name}",
                    )
                )
    return out


def extract_ast(
    root: Path,
    *,
    recency: dict[str, str] | None = None,
) -> list[SentenceCandidate]:
    """Walk .py files under root and extract docstrings as candidates.

    Three sources only — module docstrings, top-level function
    docstrings, top-level class docstrings — per the v1.0 'simple AST'
    contract. Nested functions and methods are skipped intentionally;
    the next release can expand if usage justifies it.

    Files that fail to parse are skipped silently (returns the
    candidates from the rest of the tree). Pure stdlib (`ast` module),
    deterministic for any stable input tree.

    Source formats:
      `ast:<rel-path>:module`
      `ast:<rel-path>:func:<name>`
      `ast:<rel-path>:class:<name>`

    `recency` maps relative-path -> ISO-8601 author date of the most
    recent commit that touched the file. When provided and the file
    has an entry, every candidate from that file is tagged with the
    matching `commit_date` so scan_repo writes it as `belief.created_at`.
    """
    rec = recency or {}
    candidates: list[SentenceCandidate] = []
    for path in _iter_py_files(root):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except (PermissionError, OSError):
            continue
        try:
            tree = ast.parse(text, filename=str(path))
        except SyntaxError:
            continue
        rel = path.relative_to(root).as_posix()
        commit_date = rec.get(rel)
        for c in _extract_from_module(tree, rel):
            if commit_date is not None:
                c.commit_date = commit_date
            candidates.append(c)
    return candidates


def extract_filesystem(
    root: Path,
    *,
    recency: dict[str, str] | None = None,
) -> list[SentenceCandidate]:
    """Walk `root` and emit one candidate per doc paragraph.

    Pure-stdlib, deterministic for any stable input tree. Handles
    missing/non-directory roots gracefully (returns empty list).
    Source string format: `doc:<relative_path>:p<paragraph-index>`.

    `recency` maps relative-path -> ISO-8601 author date of the most
    recent commit that touched the file. When provided and the file
    has an entry, every candidate from that file is tagged with the
    matching `commit_date` so scan_repo writes it as `belief.created_at`.
    """
    rec = recency or {}
    candidates: list[SentenceCandidate] = []
    if not root.exists() or not root.is_dir():
        return candidates

    for path in _iter_doc_files(root):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except (PermissionError, OSError):
            continue
        rel = path.relative_to(root).as_posix()
        commit_date = rec.get(rel)
        for idx, para in enumerate(_split_paragraphs(text)):
            # Dropped after numbering, not in _split_paragraphs: the index
            # is part of the source and so of the belief id, and filtering
            # first would renumber every later paragraph in the file.
            if len(para) > _MAX_PARAGRAPH_CHARS:
                continue
            candidates.append(
                SentenceCandidate(
                    text=para,
                    source=f"doc:{rel}:p{idx}",
                    commit_date=commit_date,
                )
            )
    return candidates


def _transcript_date_to_utc(raw_ts: str | None) -> str | None:
    """Normalize a valid ISO-8601 transcript timestamp to UTC, or None."""
    if not raw_ts:
        return None
    text = raw_ts.strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return text
    return parsed.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def extract_transcripts(
    root: Path,
    *,
    recency: dict[str, str] | None = None,
) -> list[SentenceCandidate]:
    """Walk ``.jsonl`` transcript files under ``root`` and emit sentence candidates.

    Strictly read-only (zero store writes). Uses ``_iter_transcript_files``
    (honoring ``_SKIP_DIRS``, symlinks, and ``INEDIBLE`` exclusions) and the
    JSONL transcript turn/sentence parser (``iter_jsonl_user_turns`` +
    ``partition_sentences``). Assistant, harness, sidechain, meta, compaction,
    print-mode, and non-transcript lines are skipped.

    Source format: ``transcript:<relative_path>``.
    """
    rec = recency or {}
    candidates: list[SentenceCandidate] = []
    if not root.exists() or not root.is_dir():
        return candidates

    seen_texts: set[str] = set()
    for path in _iter_transcript_files(root):
        rel = path.relative_to(root).as_posix()
        source = f"transcript:{rel}"
        file_date = rec.get(rel)
        try:
            for turn in iter_jsonl_user_turns(
                path,
                inedible_root=root,
                encoding_errors="replace",
            ):
                commit_date = _transcript_date_to_utc(turn.ts) or file_date
                sentences, _ = partition_sentences(turn.speech, keep_spans=True)
                for sentence in sentences:
                    if len(sentence) > _MAX_PARAGRAPH_CHARS:
                        continue
                    if sentence in seen_texts:
                        continue
                    seen_texts.add(sentence)
                    candidates.append(
                        SentenceCandidate(
                            text=sentence,
                            source=source,
                            commit_date=commit_date,
                        )
                    )
        except (PermissionError, OSError):
            continue
    return candidates
