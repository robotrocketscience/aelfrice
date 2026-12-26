"""Command-line interface for aelfrice persistent memory.

This module defines every `aelf` subcommand. The full, current command
list lives in `aelf --help` and `docs/user/COMMANDS.md`; the inventory
is too large (and changes too often) to duplicate here.

DB path resolves from AELFRICE_DB environment variable when set,
otherwise from the nearest `.aelfrice.toml` `[store]` table (#1796),
otherwise from <git-common-dir>/aelfrice/memory.db when cwd is inside
a git work-tree, otherwise from ~/.aelfrice/memory.db. The git-common-dir
branch makes worktrees of one repo share a single DB; .git/ is not
git-tracked, so the brain graph never crosses the git boundary. Callers
can run `main(argv=...)` in-process for tests; the `aelf` entry point in
pyproject.toml maps to `main()`.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import random
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Final, Mapping, Sequence, TypeGuard, cast

from aelfrice.config_discovery import discover_config, safe_home
from aelfrice.doc_linker import ANCHOR_MANUAL, link_belief_to_document
from aelfrice.auditor import (
    CORPUS_MIN_DEFAULT as AUDIT_CORPUS_MIN_DEFAULT,
    SEVERITY_FAIL as AUDIT_SEVERITY_FAIL,
    SEVERITY_WARN as AUDIT_SEVERITY_WARN,
    audit,
)
from aelfrice.feedback import apply_feedback
from aelfrice.migrate import (
    ConcurrentStoreWriteError,
    MigrateReport,
    UpgradeReport,
    default_legacy_db_path,
    migrate as _migrate_action,
    upgrade_store as _upgrade_store_action,
)
from aelfrice.health import (
    REGIME_INSUFFICIENT_DATA,
    assess_health,
    compute_features,
    regime_description,
)
from aelfrice.hosts import (
    ANTIGRAVITY_HOST,
    CLAUDE_HOST,
    CODEX_HOST,
    DEFAULT_HOST,
    SUPPORTED_HOSTS,
    host_of,
)
from aelfrice.models import (
    BELIEF_SCOPE_USER,
    CORE_MIN_POSTERIOR_FEEDBACK_EVENTS,
    CORROBORATION_MIN_EPISODES,
    CORROBORATION_SOURCE_CLI_REMEMBER,
    EDGE_CONTRADICTS,
    EDGE_RESOLVES,
    EDGE_SUPERSEDES,
    EDGE_SUPPORTS,
    INGEST_SOURCE_CLI_REMEMBER,
    LOCK_NONE,
    LOCK_USER,
    ORIGIN_AGENT_INFERRED,
    ORIGIN_SPECULATIVE,
    ORIGIN_USER_STATED,
    ORIGIN_EVIDENCE_PROMOTED,
    ORIGIN_USER_VALIDATED,
    CORE_GATE_ORIGIN_DOCTOR,
    Belief,
    LockTriggerProposal,
    Phantom,
)
from aelfrice.bfs_multihop import expand_bfs
from aelfrice.reason import (
    ConsequencePath,
    Impasse,
    Verdict,
    classify as _reason_classify,
    derive_paths as _reason_derive_paths,
    dispatch_policy as _reason_dispatch_policy,
    suggested_updates as _reason_suggested_updates,
)
from aelfrice import wonder_consolidation
from aelfrice import __version__ as _AELFRICE_VERSION
from aelfrice import auto_install as _auto_install
from aelfrice.auto_install import auto_install_at_cli_entry
from aelfrice.stream_encoding import ensure_utf8_stdin, ensure_utf8_streams
from aelfrice.benchmark import run_benchmark, seed_corpus
from aelfrice.classification import (
    HostClassification,
    HostEdgeLabel,
    OnboardEstimate,
    accept_classifications,
    check_onboard_candidates,
    start_onboard_session,
)
from aelfrice.classification_core import INGEST_CLASSIFIER_VERSION, rule_set_hash
from aelfrice.derivation import DerivationInput, derive
from aelfrice.derivation_worker import run_worker
from aelfrice.doctor import (
    DORMANT_IDLE_DAYS_DEFAULT,
    CoreGateEmitBatch as _CoreGateEmitBatch,
    CoreGateRerunRefused as _CoreGateRerunRefused,
    DormantDB,
    HookPruneResult,
    _check_dormant_dbs,
    core_gate_coverage as _core_gate_coverage,
    core_gate_spend_status as _core_gate_spend_status,
    diagnose,
    emit_core_gate_batches as _emit_core_gate_batches,
    format_core_gate_coverage as _format_core_gate_coverage,
    format_core_gate_spend as _format_core_gate_spend,
    format_filesystem_corroboration_report as _format_fs_corroboration_report,
    format_orphan_feedback_report as _format_orphan_feedback_report,
    format_promotion_report as _format_promotion_report,
    format_report,
    format_utc_created_at_report as _format_utc_created_at_report,
    gc_filesystem_corroboration as _gc_filesystem_corroboration,
    gc_orphan_feedback as _gc_orphan_feedback,
    promote_retention as _promote_retention,
    prune_broken_aelf_hooks,
    repair_utc_created_at as _repair_utc_created_at,
    rerun_core_gate_batch as _rerun_core_gate_batch,
)
from aelfrice.lifecycle import (
    PACKAGE_NAME as _PKG,
    artifact_paths as _lifecycle_artifact_paths,
    check_for_update,
    dispose_dotdir as _dotdir_dispose,
    dotdir_plan as _dotdir_plan,
    clear_cache as _clear_update_cache,
    format_update_banner as _format_update_banner,
    is_disabled as _update_check_disabled,
    detect_reachable_installs,
    MigrationResult,
    maybe_check_for_update_async,
    maybe_migrate_to_uv,
    read_cache as _read_update_cache,
    uninstall as _lifecycle_uninstall,
    upgrade_advice,
    UvToolBinDir,
)
from aelfrice.project_warm import (
    DEFAULT_DEBOUNCE_SECONDS as _PROJECT_WARM_DEBOUNCE,
    warm_path as _warm_path,
)
from aelfrice.retrieval import DEFAULT_TOKEN_BUDGET, retrieve
from aelfrice.scanner import scan_repo
from aelfrice.session_resolution import resolve_session_id
from aelfrice.session_ring import FileLockTimeout
from aelfrice.setup import (
    AGENT_CONTEXT_SCRIPT_NAME,
    CLAUDE_MEMORY_MIRROR_SCRIPT_NAME,
    clean_dangling_shims,
    commit_ingest_git_hook_path,
    COMMIT_INGEST_SCRIPT_NAME,
    default_settings_path,
    detect_default_scope,
    install_agent_context_hook,
    install_claude_memory_mirror_hook,
    git_hook_command_line,
    install_commit_ingest_git_hook,
    install_lock_guard_edit_hook,
    install_pre_compact_hook,
    install_pre_issue_guard_hook,
    install_search_tool_bash_hook,
    install_search_tool_hook,
    install_session_start_hook,
    install_slash_commands,
    install_statusline,
    install_stop_hook,
    install_subagent_stop_hook,
    install_transcript_ingest_hooks,
    install_user_prompt_submit_hook,
    LOCK_GUARD_EDIT_SCRIPT_NAME,
    PRE_ISSUE_GUARD_SCRIPT_NAME,
    preflight_commit_ingest_git_hook_install,
    preflight_commit_ingest_git_hook_uninstall,
    resolve_agent_context_command,
    resolve_claude_memory_mirror_command,
    resolve_commit_ingest_command,
    resolve_hook_command,
    resolve_lock_guard_edit_command,
    resolve_pre_compact_hook_command,
    resolve_pre_issue_guard_command,
    resolve_search_tool_bash_command,
    resolve_search_tool_command,
    resolve_session_start_hook_command,
    resolve_stop_hook_command,
    resolve_subagent_stop_hook_command,
    resolve_transcript_logger_command,
    SEARCH_TOOL_BASH_SCRIPT_NAME,
    SEARCH_TOOL_SCRIPT_NAME,
    SESSION_START_HOOK_SCRIPT_NAME,
    settings_transaction,
    SettingsChangedDuringTransaction,
    SettingsScope,
    stale_onboard_slash_files,
    STOP_HOOK_SCRIPT_NAME,
    SUBAGENT_STOP_SCRIPT_NAME,
    TRANSCRIPT_LOGGER_SCRIPT_NAME,
    uninstall_agent_context_hook,
    uninstall_claude_memory_mirror_hook,
    uninstall_commit_ingest_git_hook,
    uninstall_commit_ingest_hook,
    uninstall_lock_guard_edit_hook,
    uninstall_pre_compact_hook,
    uninstall_pre_issue_guard_hook,
    uninstall_search_tool_bash_hook,
    uninstall_search_tool_hook,
    uninstall_session_start_hook,
    uninstall_slash_commands,
    uninstall_statusline,
    uninstall_stop_hook,
    uninstall_subagent_stop_hook,
    uninstall_transcript_ingest_hooks,
    uninstall_user_prompt_submit_hook,
    validate_settings_file,
)
from aelfrice.db_paths import (
    DEFAULT_DB_FILENAME,
    GIT_STATE_OUTSIDE,
    GIT_STATE_UNKNOWN,
    GIT_STATE_WORK_TREE,
    STORE_RULE_MARKER,
    GitLookupTimeoutError,
    StoreMarkerError,
    StoreNotFound,
    _ensure_parent_dir,
    _git_common_dir,
    _open_store,
    db_path,
    git_folder_state,
    open_store_for_read,
    open_user_store,
    open_user_store_if_present,
    resolve_store,
    store_identity,
    user_db_path,
)
from aelfrice.store import MemoryStore, ReadOnlyStoreUnavailable, read_only_uri

# Declarations only: resolved lazily via `__getattr__` (#1930).
DEFAULT_DB_DIR: Path
_CLAUDE_PROJECTS_DIR: Path


def _claude_projects_dir() -> Path:
    override = globals().get("_CLAUDE_PROJECTS_DIR")
    if isinstance(override, Path):
        return override
    return safe_home() / ".claude" / "projects"


def __getattr__(name: str) -> Any:
    if name == "DEFAULT_DB_DIR":
        from aelfrice import db_paths as _db_paths  # noqa: PLC0415

        return _db_paths.DEFAULT_DB_DIR
    if name == "_CLAUDE_PROJECTS_DIR":
        return _claude_projects_dir()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

if TYPE_CHECKING:
    # Types only. Counter code imports `aelfrice.feature_counters` where it
    # writes a line, so a command that writes none never loads it.
    from aelfrice.bfs_multihop import ScoredHop
    from aelfrice.feature_counters import CounterRun
    from aelfrice.federation import PeerDep

# #1314: how far ahead `aelf doctor` warns about a closing lock window,
# and how many it names before collapsing to a count. Seven days is the
# shortest window the surface encourages, so a user who locks for a week
# sees the warning from the moment they set it.
LOCK_EXPIRY_WARN_DAYS: Final[int] = 7
LOCK_EXPIRY_WARN_MAX_LISTED: Final[int] = 5

DEFAULT_HOOK_COMMAND: Final[str] = "aelf-hook"
DEFAULT_PRE_COMPACT_HOOK_COMMAND: Final[str] = "aelf-pre-compact-hook"
_FEEDBACK_VALENCES: Final[dict[str, float]] = {"used": 1.0, "harmful": -1.0}
_VALID_SCOPES: Final[tuple[SettingsScope, ...]] = ("user", "project")


def _feed_log_event(
    event: str,
    belief_id: str | None,
    args: argparse.Namespace | None = None,
    *,
    db_dir: Path | None = None,
    **extra: object,
) -> None:
    """Append a row to the belief-write feed log (#931).

    Pulls a snippet from the args namespace when present (covers
    lock / wonder etc that have a `text` or `content` attribute).
    All errors swallowed by `feed_log.append`; this wrapper exists
    only to keep the call sites terse.
    """
    from aelfrice import feed_log
    payload: dict[str, object] = dict(extra)
    if belief_id is not None:
        payload["id"] = belief_id
    if args is not None and "snippet" not in payload:
        for attr in ("statement", "text", "content", "message"):
            val = getattr(args, attr, None)
            if isinstance(val, str) and val:
                payload["snippet"] = val[:120]
                break
    feed_log.append(event, db_dir=db_dir, **payload)


def _debug_log(message: str, *args: object) -> None:
    """Emit a debug diagnostic without importing `logging` on the hot path."""
    import logging  # noqa: PLC0415

    try:
        logging.getLogger(__name__).debug(message, *args)
    except (OSError, ValueError):
        return


def _git_first_commit_age_days() -> int | None:
    """Days since cwd's first git commit, or None when unknown.

    Used by the corpus-volume warning in `aelf health` (issue #116) so
    a brand-new project does not get nagged for an empty store. Falls
    back to None when not in a repo, when git is missing, or when the
    repo has zero commits yet.
    """
    from aelfrice import launcher  # noqa: PLC0415

    git_path = launcher.which_on_path("git")
    if git_path is None:
        return None
    try:
        result = subprocess.run(  # noqa: S603 -- git_path resolved via PATH; fixed literal args
            [
                str(git_path), "log", "--reverse", "--format=%aI",
                "--max-parents=0",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=5,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    line = result.stdout.splitlines()[0] if result.stdout else ""
    line = line.strip()
    if not line:
        return None
    try:
        first = datetime.fromisoformat(line)
    except ValueError:
        return None
    now = datetime.now(first.tzinfo) if first.tzinfo else datetime.now()
    delta = now - first
    return max(0, delta.days)


def _latest_turn_ts() -> str | None:
    """Newest `ts` in the canonical `turns.jsonl`, or None.

    Feeds the auditor's #1011 ingest-gap check, which compares the newest
    logged turn against the newest conversation-derived belief. The
    auditor stays pure-store, so the CLI owns this filesystem read. The
    log lives beside the store at
    `<git-common-dir>/aelfrice/transcripts/turns.jsonl`. Reads the raw
    last line (not the noise-filtered tail) so a filtered newest turn
    cannot hide a real gap. Fail-soft: any error returns None.
    """
    try:
        log_path = db_path().parent / "transcripts" / "turns.jsonl"
        if not log_path.exists():
            return None
        last = ""
        with log_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    last = line
        if not last:
            return None
        obj = json.loads(last)
        ts = obj.get("ts") if isinstance(obj, dict) else None
        return ts if isinstance(ts, str) and ts else None
    except (OSError, ValueError):
        return None


def _utc_now_iso(now: datetime | None = None) -> str:
    """The stored timestamp form, at whole-second resolution.

    `now` lets a caller that has ALREADY read the clock stamp from that
    same instant instead of taking a second read (#1443). `aelf lock`
    needs it because it must resolve the window before the store is
    opened but stamps `locked_at` after, and a second read makes the
    persisted anchor the resolved anchor plus store-open latency.
    """
    moment = datetime.now(timezone.utc) if now is None else now
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _resolve_corpus_min() -> int:
    """Read AELFRICE_CORPUS_MIN env var, fall back to auditor default.

    Negative or non-integer values silently fall through to the default
    so a typo can never make health crash; wrong values just mean the
    warning fires at the wrong threshold.
    """
    raw = os.environ.get("AELFRICE_CORPUS_MIN")
    if raw is None:
        return AUDIT_CORPUS_MIN_DEFAULT
    try:
        n = int(raw)
    except ValueError:
        return AUDIT_CORPUS_MIN_DEFAULT
    if n < 0:
        return AUDIT_CORPUS_MIN_DEFAULT
    return n


# --- Command handlers ----------------------------------------------------


def _onboard_folder_refusal(path: str) -> str | None:
    """Why `path` can't be resolved to an absolute folder, or None (#1798).

    A relative path needs the current folder's path, which the system
    can't give for a removed folder or, on macOS, from inside or below a
    folder you can't search. `aelf onboard` then refuses to run, as
    `aelf store split` does, so no onboard session records a relative
    folder.
    """
    try:
        os.path.realpath(path)
    except FileNotFoundError:
        return "the current folder no longer exists"
    except OSError:
        return "cannot list or search the current folder"
    return None


def _format_onboard_estimate(est: OnboardEstimate) -> str:
    """The three estimate lines `--check` and `--emit-candidates` print."""
    return (
        f"beliefs to label: {est.beliefs}\n"
        f"candidate pairs: {est.candidate_pairs}\n"
        f"estimated subagent calls: {est.subagent_calls} "
        f"(belief typing {est.belief_typing_calls}, "
        f"edge labeling {est.edge_labeling_calls})"
    )


def _cmd_onboard_emit_candidates(args: argparse.Namespace, out: object) -> int:
    """Run the scanner+filter pipeline, persist a PENDING onboard session,
    and print a JSON payload the host can hand to its labeling subagents:
    the sentences to type and the candidate pairs to label.

    Hands out work only with `--yes`, the operator's confirmation.
    Without it, prints the estimate and opens no session. No network
    call. Pure local IO.
    """
    if not args.path:
        print(
            "aelf onboard --emit-candidates: <path> is required.",
            file=sys.stderr,
        )
        return 2
    refusal = _onboard_folder_refusal(args.path)
    if refusal is not None:
        print(f"aelf onboard: {refusal}", file=sys.stderr)
        return 2
    repo_path = Path(args.path)
    force = bool(getattr(args, "force", False))
    raw_plan_out = getattr(args, "plan_out", None)
    plan_out = Path(raw_plan_out) if raw_plan_out else None
    if not getattr(args, "yes", False):
        store = _open_store_for_report("onboard")
        try:
            check = check_onboard_candidates(
                store, repo_path, force=force, plan_out=plan_out,
            )
        finally:
            store.close()
        print(
            f"{_format_onboard_estimate(check.estimate)}\n"
            "nothing handed out: confirm, then re-run with --yes to emit "
            "the work",
            file=out,  # type: ignore[arg-type]
        )
        return 0
    raw_plan_file = getattr(args, "plan_file", None)
    plan_file = Path(raw_plan_file) if raw_plan_file else None
    store = _open_store()
    if plan_file is not None:
        try:
            result = start_onboard_session(
                store, repo_path, force=force, plan_file=plan_file,
            )
        finally:
            store.close()
        payload = {
            "session_id": result.session_id,
            "n_already_present": result.n_already_present,
            "n_already_rejected": result.n_already_rejected,
            "estimate": result.estimate.as_dict(),
            "sentences": [
                {"index": s.index, "text": s.text, "source": s.source}
                for s in result.sentences
            ],
            "pairs": [dataclasses.asdict(p) for p in result.pairs],
        }
        print(json.dumps(payload), file=out)  # type: ignore[arg-type]
        return 0
    try:
        result = start_onboard_session(store, repo_path, force=force)
    finally:
        store.close()
    payload = {
        "session_id": result.session_id,
        "n_already_present": result.n_already_present,
        "n_already_rejected": result.n_already_rejected,
        "estimate": result.estimate.as_dict(),
        "sentences": [
            {"index": s.index, "text": s.text, "source": s.source}
            for s in result.sentences
        ],
        "pairs": [dataclasses.asdict(p) for p in result.pairs],
    }
    print(json.dumps(payload), file=out)  # type: ignore[arg-type]
    return 0


def _is_pair_end(x: object) -> TypeGuard[int | str]:
    """A sentence index (non-negative int, not a bool) or a non-empty belief id."""
    if isinstance(x, bool):
        return False
    if isinstance(x, int):
        return x >= 0
    if isinstance(x, str):
        return bool(x.strip())
    return False


def _parse_onboard_edge_labels(raw: list[Any]) -> tuple[list[HostEdgeLabel], int]:
    """Edge labels from the accept payload, and the count of malformed
    entries, each refused with a warning so the rest of the run is kept.
    A pair end is a sentence index (int) or a belief id (str)."""
    from aelfrice.classification import ONBOARD_EDGE_KINDS

    labels: list[HostEdgeLabel] = []
    malformed = 0
    for d in raw:
        if not isinstance(d, dict):
            print(
                f"aelf onboard --accept-classifications: refused edge {d}: "
                "expected {src, dst, kind, reason} with src and dst a "
                "sentence index or a belief id",
                file=sys.stderr,
            )
            malformed += 1
            continue
        entry = cast(dict[str, Any], d)
        src, dst = entry.get("src"), entry.get("dst")
        kind, reason = entry.get("kind"), entry.get("reason")
        if not (
            _is_pair_end(src) and _is_pair_end(dst)
            and isinstance(kind, str)
            and kind in ONBOARD_EDGE_KINDS
            and (reason is None or isinstance(reason, str))
        ):
            print(
                f"aelf onboard --accept-classifications: refused edge {d}: "
                "expected {src, dst, kind, reason} with src and dst a "
                "sentence index or a belief id",
                file=sys.stderr,
            )
            malformed += 1
            continue
        labels.append(HostEdgeLabel(src=src, dst=dst, kind=kind, reason=reason))
    return labels, malformed


def _parse_one_onboard_classification(
    entry_raw: object,
    seen_indices: set[int],
    default_model: str | None,
    default_prompt: str | None,
) -> HostClassification | None:
    """Validate and parse a single classification dict, returning None on error."""
    prefix = "aelf onboard --accept-classifications"
    if not isinstance(entry_raw, dict):
        print(
            f"{prefix}: array entries must be objects with index/belief_type/persist keys.",
            file=sys.stderr,
        )
        return None
    entry = cast(dict[str, Any], entry_raw)
    try:
        raw_index = entry["index"]
        raw_type = entry["belief_type"]
        raw_persist = entry["persist"]
    except KeyError as exc:
        print(f"{prefix}: bad entry {entry_raw}: {exc}", file=sys.stderr)
        return None
    raw_model = entry.get("model", default_model)
    raw_prompt = entry.get("prompt", default_prompt)
    err: str | None = None
    if isinstance(raw_index, bool) or not isinstance(raw_index, int) or raw_index < 0:
        err = f"index must be a non-negative integer, got {raw_index!r}"
    elif not isinstance(raw_type, str):
        err = f"belief_type must be a string, got {raw_type!r}"
    elif not isinstance(raw_persist, bool):
        err = f"persist must be a boolean, got {raw_persist!r}"
    elif raw_index in seen_indices:
        err = f"duplicate index {raw_index}"
    elif raw_model is not None and not isinstance(raw_model, str):
        err = f"model must be a string or null, got {raw_model!r}"
    elif raw_prompt is not None and not isinstance(raw_prompt, str):
        err = f"prompt must be a string or null, got {raw_prompt!r}"
    if err is not None:
        print(f"{prefix}: bad entry {entry_raw}: {err}", file=sys.stderr)
        return None
    seen_indices.add(raw_index)
    return HostClassification(
        index=raw_index,
        belief_type=cast(str, raw_type),
        persist=cast(bool, raw_persist),
        model=cast("str | None", raw_model),
        prompt=cast("str | None", raw_prompt),
    )


def _parse_onboard_classifications_payload(
    data: object,
) -> tuple[list[HostClassification], list[Any]] | None:
    """Validate the top-level JSON payload for --accept-classifications."""
    prefix = "aelf onboard --accept-classifications"
    raw_edges: Any = []
    default_model: str | None = None
    default_prompt: str | None = None
    if isinstance(data, dict):
        data_obj = cast(dict[str, Any], data)
        raw_edges = data_obj.get("edges", [])
        raw_default_model = data_obj.get("model")
        raw_default_prompt = data_obj.get("prompt")
        if raw_default_model is not None and not isinstance(raw_default_model, str):
            print(
                f"{prefix}: 'model' must be a string or null, got {raw_default_model!r}",
                file=sys.stderr,
            )
            return None
        if raw_default_prompt is not None and not isinstance(raw_default_prompt, str):
            print(
                f"{prefix}: 'prompt' must be a string or null, got {raw_default_prompt!r}",
                file=sys.stderr,
            )
            return None
        default_model = raw_default_model
        default_prompt = raw_default_prompt
        data = data_obj.get("classifications")
    if not isinstance(data, list) or not isinstance(raw_edges, list):
        print(
            f"{prefix}: expected a JSON object "
            '{"classifications": [...], "edges": [...]} or a JSON array '
            "of {index, belief_type, persist} objects.",
            file=sys.stderr,
        )
        return None
    classifications: list[HostClassification] = []
    seen_indices: set[int] = set()
    for item in cast(list[Any], data):
        parsed = _parse_one_onboard_classification(
            item, seen_indices, default_model, default_prompt,
        )
        if parsed is None:
            return None
        classifications.append(parsed)
    return classifications, cast(list[Any], raw_edges)


def _cmd_onboard_accept_classifications(
    args: argparse.Namespace, out: object
) -> int:
    """Apply host-supplied classifications and edge labels to a pending
    onboard session. Reads `{"classifications": [{index, belief_type,
    persist}, ...], "edges": [{src, dst, kind, reason}, ...]}` JSON, or
    the older bare classifications array, from a file or stdin (`-`),
    calls accept_classifications, prints a JSON summary. No network call.
    """
    session_id = getattr(args, "session_id", None)
    if not session_id:
        print(
            "aelf onboard --accept-classifications: --session-id is required.",
            file=sys.stderr,
        )
        return 2
    src = getattr(args, "classifications_file", None)
    if not src:
        print(
            "aelf onboard --accept-classifications: "
            "--classifications-file is required (use '-' for stdin).",
            file=sys.stderr,
        )
        return 2
    try:
        if src == "-":
            # The branch below already pins utf-8; this one used the
            # process locale, so the same JSON parsed one way from a path
            # and another way through a pipe (#1426). `main()` now pins
            # stdin itself, which fixes this read where it is rather than
            # bypassing the text layer the rest of the CLI shares.
            raw = sys.stdin.read()
        else:
            raw = Path(src).read_text(encoding="utf-8")
    except UnicodeDecodeError:
        print(
            f"aelf onboard --accept-classifications: {src} is not valid UTF-8.",
            file=sys.stderr,
        )
        return 1
    except OSError as exc:
        print(
            f"aelf onboard --accept-classifications: cannot read {src}: {exc}",
            file=sys.stderr,
        )
        return 1
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        print(
            f"aelf onboard --accept-classifications: invalid JSON in {src}: {exc}",
            file=sys.stderr,
        )
        return 1
    parsed = _parse_onboard_classifications_payload(data)
    if parsed is None:
        return 1
    classifications, raw_edges = parsed
    # After the classifications check, so no edge warning precedes an exit 1.
    edges, malformed_edges = _parse_onboard_edge_labels(raw_edges)
    store = _open_store()
    try:
        try:
            result = accept_classifications(
                store, session_id, classifications, edges=edges,
            )
            result = dataclasses.replace(
                result, edges_invalid=result.edges_invalid + malformed_edges,
            )
        except ValueError as exc:
            print(
                f"aelf onboard --accept-classifications: {exc}",
                file=sys.stderr,
            )
            return 1
    finally:
        store.close()
    print(
        json.dumps(dataclasses.asdict(result)),
        file=out,  # type: ignore[arg-type]
    )
    if result.inserted:
        _feed_log_event(
            "belief.ingested",
            None,
            None,
            source="onboard",
            session_id=result.session_id,
            count=result.inserted,
        )
    return 0


def _cmd_onboard_check(args: argparse.Namespace, out: object) -> int:
    """Read-only pre-scan: print n_already_present / n_new and the
    labeling estimate, and exit.

    Runs the extractor + present-check pipeline against the store without
    writing an onboard_sessions row or inserting beliefs. Lets the user
    see what a re-onboard would do before paying the classification
    cost (#761). No LLM gates, no network, no consent prompt.
    """
    if not args.path:
        print(
            "aelf onboard --check: <path> is required.",
            file=sys.stderr,
        )
        return 2
    refusal = _onboard_folder_refusal(args.path)
    if refusal is not None:
        print(f"aelf onboard: {refusal}", file=sys.stderr)
        return 2
    repo_path = Path(args.path)
    force = bool(getattr(args, "force", False))
    store = _open_store_for_report("onboard")
    raw_plan_out = getattr(args, "plan_out", None)
    plan_out = Path(raw_plan_out) if raw_plan_out else None
    try:
        result = check_onboard_candidates(
            store, repo_path, force=force, plan_out=plan_out,
        )
    finally:
        store.close()
    total = (
        result.n_already_present + result.n_already_rejected + result.n_new
    )
    pct_present = (
        (result.n_already_present * 100) // total if total > 0 else 0
    )
    force_note = " (--force: ledger bypassed)" if force else ""
    print(
        f"path: {result.repo_path}\n"
        f"already present: {result.n_already_present} candidates "
        f"({pct_present}% of {total})\n"
        f"already rejected: {result.n_already_rejected} candidates"
        f"{force_note}\n"
        f"new since last onboard: {result.n_new} candidates\n"
        f"{_format_onboard_estimate(result.estimate)}\n"
        f"(read-only pre-scan; no beliefs inserted, no session persisted)",
        file=out,  # type: ignore[arg-type]
    )
    return 0


def _cmd_onboard(args: argparse.Namespace, out: object) -> int:
    # --check: read-only pre-scan, bypasses every other onboard path.
    # Runs before --emit-candidates / --accept-classifications because
    # it makes no store writes and short-circuits cleanly (#761).
    if getattr(args, "check", False):
        return _cmd_onboard_check(args, out)
    # --emit-candidates / --accept-classifications: low-level entry
    # points used by the /aelf:onboard slash command to drive the
    # polymorphic onboard handshake, with host subagents doing the
    # labeling (no API key, no network from this CLI).
    if getattr(args, "emit_candidates", False):
        return _cmd_onboard_emit_candidates(args, out)
    if getattr(args, "accept_classifications", False):
        return _cmd_onboard_accept_classifications(args, out)

    if not args.path:
        print(
            "aelf onboard: <path> is required (unless using "
            "--accept-classifications). See `aelf onboard --help`.",
            file=sys.stderr,
        )
        return 2
    refusal = _onboard_folder_refusal(args.path)
    if refusal is not None:
        print(f"aelf onboard: {refusal}", file=sys.stderr)
        return 2
    return _run_regex_onboard(args, out)


def _run_regex_onboard(args: argparse.Namespace, out: object) -> int:
    """`aelf onboard <path>` from a plain shell: the regex classifier.

    No network and no API key. Host subagent typing runs only through
    the `/aelf:onboard` emit and accept steps.
    """
    store = _open_store()
    try:
        result = scan_repo(store, Path(args.path))
    finally:
        store.close()
    print(
        f"onboarded {args.path}: "
        f"{result.inserted} added, "
        f"{result.skipped_existing} skipped (already present), "
        f"{result.skipped_non_persisting} skipped (non-persisting), "
        f"{result.total_candidates} candidates seen",
        file=out,  # type: ignore[arg-type]
    )
    return 0


def _read_backfill_json(src: str, flag: str) -> Any:
    """Read and parse JSON from a path or stdin ('-') for `aelf backfill`."""
    try:
        raw = sys.stdin.read() if src == "-" else Path(src).read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{flag}: {src} is not valid UTF-8") from exc
    except OSError as exc:
        raise ValueError(f"{flag}: cannot read {src}: {exc}") from exc
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{flag}: invalid JSON in {src}: {exc}") from exc


def _parse_backfill_label_entries(raw: object, flag: str) -> list[Any]:
    """Parse a JSON list of `{id, belief_type}` entries."""
    from aelfrice.backfill import BackfillLabel

    if not isinstance(raw, list):
        raise ValueError(f"{flag}: expected a JSON array of {{id, belief_type}} objects")
    labels: list[BackfillLabel] = []
    for item in cast(list[Any], raw):
        if not isinstance(item, dict):
            raise ValueError(f"{flag}: each label entry must be an object")
        entry = cast(dict[str, Any], item)
        bid = entry.get("id")
        btype = entry.get("belief_type")
        if not isinstance(bid, str) or not bid or not isinstance(btype, str):
            raise ValueError(f"{flag}: bad label entry {entry}: expected id and belief_type")
        labels.append(BackfillLabel(id=bid, belief_type=btype))
    return labels


@dataclasses.dataclass(frozen=True)
class _BackfillOptions:
    batch: int
    emit_candidates: bool
    emit_disagreements: bool
    accept_labels: bool
    labels_file: str | None
    second_labels_file: str | None
    seed: int | None
    as_json: bool


def _validate_backfill_options(opts: _BackfillOptions) -> int | None:
    """Validate CLI flag combinations for `aelf backfill`, returning exit code or None."""
    if opts.batch < 1:
        print("aelf backfill: --batch must be at least 1.", file=sys.stderr)
        return 2
    if sum((opts.emit_candidates, opts.emit_disagreements, opts.accept_labels)) > 1:
        print(
            "aelf backfill: --emit-candidates, --emit-disagreements, and "
            "--accept-labels are mutually exclusive.",
            file=sys.stderr,
        )
        return 2
    if opts.emit_candidates and (
        opts.labels_file is not None or opts.second_labels_file is not None
    ):
        print(
            "aelf backfill: --emit-candidates cannot be combined with "
            "--labels-file or --second-labels-file.",
            file=sys.stderr,
        )
        return 2
    if opts.labels_file == "-" and opts.second_labels_file == "-":
        print(
            "aelf backfill: cannot read both --labels-file and "
            "--second-labels-file from stdin.",
            file=sys.stderr,
        )
        return 2
    if opts.accept_labels and opts.labels_file is None:
        print("aelf backfill: --accept-labels requires --labels-file.", file=sys.stderr)
        return 2
    if opts.second_labels_file is not None and opts.labels_file is None:
        print(
            "aelf backfill: --second-labels-file requires --labels-file.",
            file=sys.stderr,
        )
        return 2
    return None


def _load_backfill_labels(
    labels_file: str, second_labels_file: str | None,
) -> tuple[list[Any], list[Any] | None]:
    """Read and parse first-pass and optional second-pass backfill label files."""
    first_labels: list[Any]
    second_labels: list[Any] | None = None
    payload = _read_backfill_json(labels_file, "--labels-file")
    if isinstance(payload, dict):
        obj = cast(dict[str, Any], payload)
        raw_first = obj.get("labels")
        if raw_first is None:
            raise ValueError("--labels-file: object payload must include 'labels'")
        first_labels = _parse_backfill_label_entries(raw_first, "--labels-file")
        if "second_labels" in obj and obj["second_labels"] is not None:
            second_labels = _parse_backfill_label_entries(
                obj["second_labels"], "--labels-file",
            )
    else:
        first_labels = _parse_backfill_label_entries(payload, "--labels-file")
    if second_labels_file is not None:
        sec_payload = _read_backfill_json(
            second_labels_file, "--second-labels-file",
        )
        if isinstance(sec_payload, dict):
            sec_obj = cast(dict[str, Any], sec_payload)
            sec_raw = sec_obj.get("second_labels", sec_obj.get("labels"))
            second_labels = _parse_backfill_label_entries(
                sec_raw, "--second-labels-file",
            )
        else:
            second_labels = _parse_backfill_label_entries(
                sec_payload, "--second-labels-file",
            )
    return first_labels, second_labels


def _emit_backfill_result(
    result: Any, *, as_json: bool, accept_labels: bool, out: Any,
) -> None:
    """Print the backfill result as JSON or a human-readable summary."""
    if as_json or accept_labels:
        print(json.dumps(dataclasses.asdict(result)), file=out)
        return
    print(
        f"backfill: checked {result.batch_size} belief(s) "
        f"({result.agreed} agreed, {result.relabeled} relabeled, "
        f"{result.pending_second_label} pending second label, "
        f"{result.escalated} escalated to user, "
        f"{result.skipped_locked} locked skipped)",
        file=out,
    )
    for d in result.disagreements:
        print(f"  disagreement {d.id}: {d.old_type} -> {d.new_type}", file=out)
    for esc in result.escalations:
        print(
            f"  escalated {esc.id}: stored={esc.old_type}, "
            f"first={esc.first_type}, second={esc.second_type}",
            file=out,
        )


def _cmd_backfill(args: argparse.Namespace, out: object) -> int:
    """`aelf backfill` -- relabel random batches of unlocked beliefs (#2031)."""
    from aelfrice.backfill import (
        BACKFILL_DEFAULT_BATCH,
        apply_backfill_labels,
        find_disagreements,
        run_backfill,
        select_backfill_batch,
    )

    w = cast("Any", out)
    opts = _BackfillOptions(
        batch=int(getattr(args, "batch", BACKFILL_DEFAULT_BATCH)),
        emit_candidates=bool(getattr(args, "emit_candidates", False)),
        emit_disagreements=bool(getattr(args, "emit_disagreements", False)),
        accept_labels=bool(getattr(args, "accept_labels", False)),
        labels_file=cast("str | None", getattr(args, "labels_file", None)),
        second_labels_file=cast(
            "str | None", getattr(args, "second_labels_file", None),
        ),
        seed=cast("int | None", getattr(args, "seed", None)),
        as_json=bool(getattr(args, "json", False)),
    )
    bad = _validate_backfill_options(opts)
    if bad is not None:
        return bad

    rng = random.Random(opts.seed) if opts.seed is not None else None  # noqa: S311 -- deterministic seeded PRNG for backfill sampling, non-cryptographic

    if opts.emit_candidates:
        store = _open_store_for_report("backfill")
        try:
            candidates = select_backfill_batch(
                store, batch_size=opts.batch, rng=rng,
            )
        finally:
            store.close()
        print(json.dumps([dataclasses.asdict(c) for c in candidates]), file=w)
        return 0

    first_labels: list[Any] | None = None
    second_labels: list[Any] | None = None
    if opts.labels_file is not None:
        try:
            first_labels, second_labels = _load_backfill_labels(
                opts.labels_file, opts.second_labels_file,
            )
        except ValueError as exc:
            print(f"aelf backfill: {exc}", file=sys.stderr)
            return 1

    if opts.emit_disagreements:
        store = _open_store_for_report("backfill")
        try:
            if first_labels is not None:
                disagreements, _, _, _, _ = find_disagreements(store, first_labels)
            else:
                disagreements = list(
                    run_backfill(
                        store, batch_size=opts.batch, rng=rng, dry_run=True,
                    ).disagreements
                )
        except ValueError as exc:
            print(f"aelf backfill: {exc}", file=sys.stderr)
            return 1
        finally:
            store.close()
        print(json.dumps([dataclasses.asdict(d) for d in disagreements]), file=w)
        return 0

    will_write = opts.accept_labels
    store = _open_store() if will_write else _open_store_for_report("backfill")
    try:
        try:
            if first_labels is not None:
                result = apply_backfill_labels(
                    store, first_labels, second_labels, dry_run=not will_write,
                )
            else:
                result = run_backfill(
                    store, batch_size=opts.batch, rng=rng, dry_run=not will_write,
                )
        except ValueError as exc:
            print(f"aelf backfill: {exc}", file=sys.stderr)
            return 1
    finally:
        store.close()

    if will_write and result.relabeled_ids:
        by_id = {d.id: d for d in result.disagreements}
        for bid in result.relabeled_ids:
            d = by_id.get(bid)
            if d is not None:
                _feed_log_event(
                    "belief.relabeled",
                    bid,
                    None,
                    old_type=d.old_type,
                    new_type=d.new_type,
                )

    _emit_backfill_result(
        result, as_json=opts.as_json, accept_labels=opts.accept_labels, out=w,
    )
    return 0


def _open_store_for_report(cmd: str) -> MemoryStore:
    """`open_store_for_read()`, or an empty store when none exists (#2025).

    A missing repository store is reported on stderr, with its path and
    the rule that chose it, and is read as empty. Nothing is created, the
    command still reads the user store and federated peers, and its
    output and exit code are those of an existing empty store.
    """
    try:
        return open_store_for_read()
    except StoreNotFound as exc:
        print(f"aelf {cmd}: {exc}; reading it as empty", file=sys.stderr)
        return MemoryStore(":memory:")


def _counted_store_path(store: MemoryStore) -> Path | None:
    """The store file a command's counter lines go beside, or None.

    An in-memory store has no folder, so it gets no counter lines.
    """
    if store.db_path == ":memory:":
        return None
    return Path(store.db_path)


class _PeerReadLines:
    """L15's counters-log lines for one peer-reading command.

    `aelf search`, `aelf reason`, `aelf graph`, and `aelf export-canvas`
    write one `ran` line when the command queried a federation peer and
    one `delivered` line when its output carried a peer belief, under the
    C12 setting. A peer counts as queried when a peer read ran while at
    least one peer in `knowledge_deps.json` was reachable. The `ran` line
    is written when the store closes; the `delivered` line only after the
    command's output has printed, so output that raises writes none.

    `aelfrice.feature_counters` is imported only when a line is due, so a
    command that reads no peer never loads it.
    """

    def __init__(self, command: str) -> None:
        self.command = command
        self.store_path: Path | None = None
        self.queried = False
        self.delivered = False
        self._run: CounterRun | None = None
        self._begun = False

    def note_query(self, store: MemoryStore) -> None:
        """Record a peer read. Call it while `store` is open."""
        if self.queried:
            return
        try:
            # Read only for counting, so an error here is dropped and the
            # command behaves as it would with no counters. `peer_deps`
            # is annotated as a bare `list`.
            deps = cast("list[PeerDep]", store.peer_deps())  # pyright: ignore[reportUnknownMemberType]
            if not any(dep.reachable for dep in deps):
                return
            self.queried = True
            self.store_path = _counted_store_path(store)
        except Exception:  # noqa: BLE001 - counting never changes the command
            return

    def write(self) -> None:
        """Write the `ran` line, at most once. Call it when the store closes."""
        self._record("ran")

    def write_delivered(self, out: object) -> None:
        """Write the `delivered` line, at most once, when the output carried
        a peer belief. Call it after the output has printed to `out`.

        Flushes `out` first; when the flush raises, as on a closed pipe,
        the output never arrived, so no `delivered` line is written. The
        error is left for the interpreter's own flush at exit, as on main.
        """
        if not self.delivered:
            return
        flush = getattr(out, "flush", None)
        if flush is not None:
            try:
                flush()
            except Exception:  # noqa: BLE001 - counting never changes the command
                return
        self._record("delivered")

    def _record(self, event: str) -> None:
        if not self.queried or self.store_path is None:
            return
        try:
            if not self._begun:
                # Begin at most once: a begin that failed, for example on
                # the lock wait, isn't tried again for `delivered`.
                self._begun = True
                from aelfrice import feature_counters

                self._run = feature_counters.begin_command_run(
                    self.command, store_path=self.store_path,
                )
            if self._run is None:
                return
            self._run.record("L15", event, once=True)
            self._run.flush()
        except Exception:  # noqa: BLE001 - counting never changes the command
            return


def _load_search_conflict_context(
    store: MemoryStore,
) -> tuple[list[Any], set[str]]:
    """Pre-extract locked-set slots and user-lock ids for conflict annotations."""
    from aelfrice.derivation import decision_text
    from aelfrice.user_locks import FALLBACK_LIST, is_user_scope_lock, l0_lock_set
    from aelfrice.value_compare import extract_values

    # #1681: the lock set the hits are injected beside, so the user locks too,
    # read-only, minus any a repository lock near-duplicates.
    locked_beliefs = l0_lock_set(store, fallback=FALLBACK_LIST)
    locked_pairs = [
        (b, extract_values(decision_text(b.id, b.content)))
        for b in locked_beliefs
    ]
    user_lock_ids = {b.id for b in locked_beliefs if is_user_scope_lock(b)}
    return locked_pairs, user_lock_ids


def _build_search_json_rows(
    hits: Sequence[Any],
    peer_hits: Sequence[tuple[Any, str, float]],
    locked_pairs: list[Any],
    user_lock_ids: set[str],
    show_conflicts: bool,
) -> list[dict[str, Any]]:
    """Format local and peer search hits as JSON-serializable dicts."""
    from aelfrice.user_locks import is_user_scope_lock

    rows: list[dict[str, Any]] = []
    if show_conflicts:
        from aelfrice.contradiction import _slot_conflict_preextracted
    for h in hits:
        row: dict[str, Any] = {
            "id": h.id, "content": h.content, "locked": h.lock_level == LOCK_USER,
        }
        # #1681: a lock read from the user store says so, as the
        # `aelf locked --json` rows do. Repository rows are unchanged.
        if is_user_scope_lock(h):
            row["scope"] = "user"
        if show_conflicts:
            conflict_id = _slot_conflict_preextracted(h, locked_pairs)
            if conflict_id is not None:
                row["slot_conflict_with"] = conflict_id
                # #1681: the conflicting lock is in the user store.
                if conflict_id in user_lock_ids:
                    row["slot_conflict_scope"] = "user"
        rows.append(row)
    for belief, peer_name, _score in peer_hits:
        row = {"id": belief.id, "content": belief.content, "scope": peer_name}
        if show_conflicts:
            conflict_id = _slot_conflict_preextracted(belief, locked_pairs)
            if conflict_id is not None:
                row["slot_conflict_with"] = conflict_id
                if conflict_id in user_lock_ids:
                    row["slot_conflict_scope"] = "user"
        rows.append(row)
    return rows


def _print_search_text(
    hits: Sequence[Any],
    peer_hits: Sequence[tuple[Any, str, float]],
    n_beliefs: int,
    locked_pairs: list[Any],
    show_conflicts: bool,
    out: object,
) -> None:
    """Print local and peer search hits in human-readable text format."""
    if not hits and not peer_hits:
        if n_beliefs == 0:
            print(
                "no results — store is empty. Run `aelf onboard <path>` "
                "to populate the belief graph.",
                file=out,  # type: ignore[arg-type]
            )
        else:
            print(
                f"no results (store has {n_beliefs} belief(s); your query "
                f"is not in the indexed graph)",
                file=out,  # type: ignore[arg-type]
            )
        return
    from aelfrice.user_locks import is_user_scope_lock

    if show_conflicts:
        from aelfrice.contradiction import _slot_conflict_preextracted
    for h in hits:
        prefix = "[locked]" if h.lock_level == LOCK_USER else "        "
        conflict_marker = (
            "[!] "
            if show_conflicts and _slot_conflict_preextracted(h, locked_pairs) is not None
            else ""
        )
        # #1681: tag a user-store lock after its id, as `aelf locked` does.
        tag = " [user]" if is_user_scope_lock(h) else ""
        print(f"{prefix} {conflict_marker}{h.id}{tag}: {h.content}", file=out)  # type: ignore[arg-type]
    for belief, peer_name, _score in peer_hits:
        conflict_marker = (
            "[!] "
            if show_conflicts
            and _slot_conflict_preextracted(belief, locked_pairs) is not None
            else ""
        )
        print(
            f"[scope:{peer_name}] {conflict_marker}{belief.id}: {belief.content}",
            file=out,  # type: ignore[arg-type]
        )


def _cmd_search(args: argparse.Namespace, out: object) -> int:
    show_conflicts = os.environ.get("AELF_SHOW_CONFLICTS", "0") == "1"
    peer_lines = _PeerReadLines("search")
    store = _open_store_for_report("search")
    locked_pairs: list[Any] = []
    user_lock_ids: set[str] = set()
    try:
        hits = retrieve(store, args.query, token_budget=args.budget)
        # #655 read-only federation overlay: surface peer FTS5 hits
        # alongside local results. Peer hits are display-only and tagged
        # with their origin scope name; mutations on these ids are
        # rejected by the API surface (ForeignBeliefError). Empty when
        # no knowledge_deps.json or no reachable peers.
        peer_hits = store.search_peer_beliefs(args.query, limit=args.budget)
        peer_lines.note_query(store)
        # Every peer hit is printed below, in the text and JSON forms.
        peer_lines.delivered = bool(peer_hits)
        if not hits and not peer_hits and not getattr(args, "json", False):
            n_beliefs = store.count_beliefs()
        else:
            n_beliefs = -1  # not consulted on the success path
        if show_conflicts:
            locked_pairs, user_lock_ids = _load_search_conflict_context(store)
    finally:
        store.close()
        peer_lines.write()
    if getattr(args, "json", False):
        import json as _json
        rows = []
        rows.extend(
            _build_search_json_rows(
                hits, peer_hits, locked_pairs, user_lock_ids, show_conflicts,
            )
        )
        print(_json.dumps(rows, indent=2), file=out)  # type: ignore[arg-type]
        peer_lines.write_delivered(out)
        return 0
    _print_search_text(
        hits, peer_hits, n_beliefs, locked_pairs, show_conflicts, out,
    )
    if hits or peer_hits:
        peer_lines.write_delivered(out)
    return 0


def _seeds_with_scopes(
    store: MemoryStore,
    query: str,
    k: int,
) -> tuple[list, dict[str, str | None]]:
    """Return (seeds, scopes) for the reason walk's query path.

    Unions local search_beliefs + peer search_peer_beliefs results.
    Local seeds get scope=None; peer seeds get scope=<peer name>.

    Deduplication: first-seen wins. Local hits seed the dedup set, so a
    belief id present locally suppresses any peer copy (scope=None
    preserved). For ids that appear only on peers, the first peer in
    `search_peer_beliefs` iteration order wins; subsequent peer rows for
    the same id are dropped. This guarantees deterministic output even
    when multiple peers expose the same `scope='global'` belief id, or
    when a peer is wired more than once in the deps file.
    """
    local_hits = store.search_beliefs(query, limit=k)
    seen_ids: set[str] = {b.id for b in local_hits}

    peer_hits = store.search_peer_beliefs(query, limit=k)

    seeds: list = list(local_hits)
    scopes: dict[str, str | None] = {b.id: None for b in local_hits}

    for belief, peer_name, _score in peer_hits:
        if belief.id not in seen_ids:
            seeds.append(belief)
            scopes[belief.id] = peer_name
            seen_ids.add(belief.id)

    return seeds, scopes


def _carries_peer_belief(
    seed_scopes: dict[str, str | None], hops: Sequence[ScoredHop],
) -> bool:
    """Whether a walk's seeds or hops include a belief a peer owns."""
    return any(v is not None for v in seed_scopes.values()) or any(
        h.owning_scope is not None for h in hops
    )


def _cmd_reason(args: argparse.Namespace, out: object) -> int:
    """Surface a reasoning chain over the belief graph for a query.

    Seeds: explicit `--seed-id` (repeatable) wins; otherwise top-k
    `search_beliefs` BM25 hits over `args.query` unioned with peer
    FTS5 hits via `_seeds_with_scopes`. Walks `expand_bfs` from those
    seeds with terminal-tight defaults and prints either an indented
    hop tree (default) or JSON when `--json`.

    Read-only: never writes to the store.
    """
    peer_lines = _PeerReadLines("reason")
    store = _open_store_for_report("reason")
    try:
        seeds: list = []
        seed_scopes: dict[str, str | None] = {}
        if args.seed_id:
            for sid in args.seed_id:
                b = store.get_belief(sid)
                if b is None:
                    # Fall through to peer stores before giving up (#713).
                    owner = store.find_foreign_owner(sid)
                    peer_lines.note_query(store)
                    if owner is not None:
                        b = store.get_belief_in_scope(sid, owner)
                    if b is None:
                        print(
                            f"aelf reason: seed-id not found: {sid}",
                            file=out,  # type: ignore[arg-type]
                        )
                        return 2
                    seed_scopes[sid] = owner
                seeds.append(b)
        else:
            seeds, seed_scopes = _seeds_with_scopes(store, args.query, args.k)
            peer_lines.note_query(store)
        if not seeds:
            print(
                "aelf reason: no seeds (empty store, or query didn't "
                "match any indexed belief). Try --seed-id <id> to "
                "force a starting point.",
                file=out,  # type: ignore[arg-type]
            )
            return 0
        # Pass seed_scopes only when at least one seed has a non-None scope;
        # otherwise preserve byte-identical pre-#690 output for local-only
        # stores (seed_scopes=None, not an empty dict with all-None values).
        scopes_arg: dict[str, str | None] | None = (
            seed_scopes if any(v is not None for v in seed_scopes.values()) else None
        )
        hops = expand_bfs(
            seeds,
            store,
            max_depth=args.depth,
            nodes_per_hop=args.fanout,
            total_budget=args.budget,
            seed_scopes=scopes_arg,
        )
        paths = _reason_derive_paths(seeds, hops)
        verdict, impasses = _reason_classify(seeds, hops, store, paths=paths)
        # Both output forms print every seed and hop with its scope.
        peer_lines.delivered = _carries_peer_belief(seed_scopes, hops)
    finally:
        store.close()
        peer_lines.write()

    if args.json:
        import json
        dispatch_items = _reason_dispatch_policy(verdict, impasses)
        update_rows = _reason_suggested_updates(verdict, impasses, hops)
        payload = {
            "query": args.query,
            "seeds": [
                {
                    "id": b.id,
                    "content": b.content,
                    "owning_scope": seed_scopes.get(b.id),
                }
                for b in seeds
            ],
            "hops": [
                {
                    "id": h.belief.id,
                    "content": h.belief.content,
                    "score": h.score,
                    "depth": h.depth,
                    "path": h.path,
                    "owning_scope": h.owning_scope,
                }
                for h in hops
            ],
            "paths": [
                {
                    "belief_ids": list(p.belief_ids),
                    "edge_kinds": list(p.edge_kinds),
                    "compound_confidence": p.compound_confidence,
                    "weakest_link_belief_id": p.weakest_link_belief_id,
                    "fork_from": p.fork_from,
                }
                for p in paths
            ],
            "verdict": verdict.value,
            "impasses": [
                {
                    "kind": imp.kind.value,
                    "belief_ids": list(imp.belief_ids),
                    "note": imp.note,
                }
                for imp in impasses
            ],
            "dispatch": [
                {
                    "role": item.role.value,
                    "belief_ids": list(item.belief_ids),
                    "note": item.note,
                }
                for item in dispatch_items
            ],
            "suggested_updates": [
                {
                    "belief_id": row.belief_id,
                    "direction": row.direction,
                    "note": row.note,
                    "owning_scope": row.owning_scope,
                }
                for row in update_rows
            ],
        }
        print(json.dumps(payload, indent=2), file=out)  # type: ignore[arg-type]
        peer_lines.write_delivered(out)
        return 0

    print(f"query: {args.query}", file=out)  # type: ignore[arg-type]
    print("seeds:", file=out)  # type: ignore[arg-type]
    for b in seeds:
        scope = seed_scopes.get(b.id)
        scope_tag = f"[scope:{scope}] " if scope else ""
        print(
            f"  {scope_tag}{b.id}: {b.content}",
            file=out,  # type: ignore[arg-type]
        )
    if not hops:
        print("(no expansions — seeds have no outbound edges within budget)", file=out)  # type: ignore[arg-type]
        _emit_reason_footer(verdict, impasses, paths, out)
        peer_lines.write_delivered(out)
        return 0
    print("chain:", file=out)  # type: ignore[arg-type]
    for h in hops:
        indent = "  " * h.depth
        path_str = " -> ".join(h.path) if h.path else ""
        scope_tag = f"[scope:{h.owning_scope}] " if h.owning_scope else ""
        print(
            f"{indent}[{h.score:.3f}] {scope_tag}{h.belief.id}: {h.belief.content}",
            file=out,  # type: ignore[arg-type]
        )
        if path_str:
            print(f"{indent}  via {path_str}", file=out)  # type: ignore[arg-type]
    _emit_reason_footer(verdict, impasses, paths, out)
    peer_lines.write_delivered(out)
    return 0


def _emit_reason_footer(
    verdict: Verdict,
    impasses: list[Impasse],
    paths: list[ConsequencePath],
    out: object,
) -> None:
    """Print the verdict + impasses + forks block at the tail of `aelf reason`.

    Three sections: a ``verdict:`` line, the impasses block (either
    ``(none)`` or one indented row per impasse), and a ``forks:``
    summary that calls out CONTRADICTS-forked paths with their
    parent-path terminal id and the forked path's compound confidence.
    Format is grep-friendly so downstream tooling (e.g. R3 dispatch
    policy) can pick the verdict out of stdout.
    """
    print(f"verdict: {verdict.value}", file=out)  # type: ignore[arg-type]
    if not impasses:
        print("impasses: (none)", file=out)  # type: ignore[arg-type]
    else:
        print("impasses:", file=out)  # type: ignore[arg-type]
        for imp in impasses:
            ids_str = ",".join(imp.belief_ids)
            print(
                f"  {imp.kind.value} [{ids_str}]: {imp.note}",
                file=out,  # type: ignore[arg-type]
            )
    forks = [p for p in paths if p.fork_from is not None]
    if not forks:
        print("forks: (none)", file=out)  # type: ignore[arg-type]
        return
    print("forks:", file=out)  # type: ignore[arg-type]
    for p in forks:
        print(
            (
                f"  {p.fork_from} -> {p.belief_ids[-1]} "
                f"[compound={p.compound_confidence:.3f}, "
                f"weakest={p.weakest_link_belief_id}]"
            ),
            file=out,  # type: ignore[arg-type]
        )


# Edge-type → suggested-action heuristic for `aelf wonder`. The path
# the candidate was reached by hints at what relationship the user
# might want to materialize. This is a *suggestion* surface only; no
# edges are written by `aelf wonder` itself (#389 amendment 9 — store-
# write integration deferred to v2.x #229 lane).
_WONDER_ACTION_BY_EDGE: dict[str, str] = {
    EDGE_SUPERSEDES: "supersede",
    EDGE_CONTRADICTS: "contradict",
    EDGE_SUPPORTS: "merge",
}


def _suggested_action_for(path: list[str]) -> str:
    """Map a BFS edge-type path to a one-word suggested action.

    Picks the highest-priority edge type seen on the path, with
    fall-through to "relate" when none match. Priority order matches
    `_WONDER_ACTION_BY_EDGE` insertion order.
    """
    for edge_type in path:
        if edge_type in _WONDER_ACTION_BY_EDGE:
            return _WONDER_ACTION_BY_EDGE[edge_type]
    return "relate"


def _wonder_pick_seed(store: MemoryStore) -> object | None:
    """Return the non-locked belief with the most non-RESOLVES out-edges.

    Ties broken by `belief.id` ascending. Returns None when the store
    has no non-locked beliefs (an empty store, or one where every
    belief is locked).

    Determinism is required so two runs against the same store
    produce the same wonder output. We count outbound edges only
    (matches BFS expansion direction).

    `RESOLVES` edges are not counted (#1658). `aelf resolve` writes one
    beside each `SUPERSEDES` edge, so counting it would favor every
    contradiction winner as the seed. BFS does not walk the edge either.
    """
    best_id: str | None = None
    best_degree = -1
    for bid in store.list_belief_ids():
        b = store.get_belief(bid)
        if b is None or b.lock_level == LOCK_USER:
            continue
        degree = sum(
            1 for e in store.edges_from(bid) if e.type != EDGE_RESOLVES
        )
        if degree > best_degree or (
            degree == best_degree
            and best_id is not None
            and bid < best_id
        ):
            best_degree = degree
            best_id = bid
    if best_id is None:
        return None
    return store.get_belief(best_id)


_WONDER_AGENT_SHORTHAND_RE = re.compile(
    r"\b(?:(quick|deep)\s+)?(\d+)-agent(?:\s+wonder)?\b",
    re.IGNORECASE,
)


def _parse_wonder_query_shorthand(query: str) -> tuple[str, int | None]:
    """Strip agent-count shorthand from a wonder query (#645).

    Recognises ``N-agent`` with an optional ``quick``/``deep`` qualifier
    in front (and an optional trailing literal "wonder"). Returns the
    cleaned query and the parsed agent count, or ``(query, None)`` if
    no shorthand is present.

    Examples — input → (cleaned, count):
      "quick 2-agent wonder about X"   → ("about X",              2)
      "deep 6-agent wonder on Y"       → ("on Y",                 6)
      "3-agent gap on Z"               → ("gap on Z",             3)
      "no shorthand here"              → ("no shorthand here", None)

    The agent count is not clamped here; callers may apply their own
    bounds (e.g. ``wonder.max_agents`` from settings).
    """
    m = _WONDER_AGENT_SHORTHAND_RE.search(query)
    if not m:
        return query, None
    count = int(m.group(2))
    cleaned = (query[: m.start()] + query[m.end():]).strip()
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned, count


def _cmd_export_canvas(args: argparse.Namespace, out: object) -> int:
    """Emit a JSON Canvas 1.0 document from seeds + BFS expansion (#763).

    Same seed-selection rules as ``_cmd_reason``: ``--seed-id``
    (repeatable) bypasses BM25 seed selection; otherwise top-k BM25
    hits via ``_seeds_with_scopes``. Expansion uses ``expand_bfs``
    with the user-supplied depth/budget/fanout. Result is serialised
    to ``--out`` (default stdout) as deterministic JSON.

    Read-only: never writes to the store.
    """
    from aelfrice.canvas_export import export_canvas  # local import
    import json as _json

    peer_lines = _PeerReadLines("export-canvas")
    store = _open_store_for_report("export-canvas")
    try:
        seeds: list = []
        seed_scopes: dict[str, str | None] = {}
        if args.seed_id:
            for sid in args.seed_id:
                b = store.get_belief(sid)
                if b is None:
                    owner = store.find_foreign_owner(sid)
                    peer_lines.note_query(store)
                    if owner is not None:
                        b = store.get_belief_in_scope(sid, owner)
                    if b is None:
                        print(
                            f"aelf export-canvas: seed-id not found: {sid}",
                            file=out,  # type: ignore[arg-type]
                        )
                        return 2
                    seed_scopes[sid] = owner
                seeds.append(b)
        else:
            seeds, seed_scopes = _seeds_with_scopes(store, args.query, args.k)
            peer_lines.note_query(store)
        if not seeds:
            print(
                "aelf export-canvas: no seeds (empty store, or query "
                "didn't match any indexed belief). Try --seed-id <id> "
                "to force a starting point.",
                file=out,  # type: ignore[arg-type]
            )
            return 0
        scopes_arg: dict[str, str | None] | None = (
            seed_scopes if any(v is not None for v in seed_scopes.values()) else None
        )
        hops = expand_bfs(
            seeds,
            store,
            max_depth=args.depth,
            nodes_per_hop=args.fanout,
            total_budget=args.budget,
            seed_scopes=scopes_arg,
        )
        payload = export_canvas(seeds, hops, store)
        # The canvas holds a node for every seed and hop.
        peer_lines.delivered = _carries_peer_belief(seed_scopes, hops)
    finally:
        store.close()
        peer_lines.write()

    text = _json.dumps(payload, indent=2, sort_keys=False) + "\n"
    if args.out and args.out != "-":
        from pathlib import Path as _Path
        _Path(args.out).write_text(text, encoding="utf-8")
        print(
            f"aelf export-canvas: wrote {args.out} "
            f"({len(payload['nodes'])} nodes, {len(payload['edges'])} edges)",
            file=out,  # type: ignore[arg-type]
        )
    else:
        print(text, end="", file=out)  # type: ignore[arg-type]
    peer_lines.write_delivered(out)
    return 0


def _resolve_graph_seeds(
    store: MemoryStore,
    args: argparse.Namespace,
    peer_lines: _PeerReadLines,
    out: object,
) -> tuple[list[Any], dict[str, str | None]] | None:
    """Resolve explicit `--seed-id` or positional anchor into `(seeds, seed_scopes)`."""
    seeds: list[Any] = []
    seed_scopes: dict[str, str | None] = {}
    if args.seed_id:
        for sid in args.seed_id:
            b = store.get_belief(sid)
            if b is None:
                owner = store.find_foreign_owner(sid)
                peer_lines.note_query(store)
                if owner is not None:
                    b = store.get_belief_in_scope(sid, owner)
                if b is None:
                    print(
                        f"aelf graph: seed-id not found: {sid}",
                        file=out,  # type: ignore[arg-type]
                    )
                    return None
                seed_scopes[sid] = owner
            seeds.append(b)
        return seeds, seed_scopes
    if args.anchor:
        # Try literal id first; fall back to BM25 top-1.
        b = store.get_belief(args.anchor)
        if b is not None:
            seeds.append(b)
            seed_scopes[b.id] = None
            return seeds, seed_scopes
        owner = store.find_foreign_owner(args.anchor)
        peer_lines.note_query(store)
        if owner is not None:
            b = store.get_belief_in_scope(args.anchor, owner)
            if b is not None:
                seeds.append(b)
                seed_scopes[b.id] = owner
                return seeds, seed_scopes
        seeds, seed_scopes = _seeds_with_scopes(store, args.anchor, k=1)
        peer_lines.note_query(store)
    return seeds, seed_scopes


def _parse_graph_edge_types(
    raw: str | None, out: object,
) -> tuple[bool, frozenset[str] | None]:
    """Validate comma-separated edge types against canonical EDGE_TYPES."""
    from aelfrice.models import EDGE_TYPES

    if not raw:
        return True, None
    requested = [t.strip() for t in raw.split(",") if t.strip()]
    unknown = [t for t in requested if t not in EDGE_TYPES]
    if unknown:
        print(
            "aelf graph: unknown edge type(s): "
            f"{', '.join(unknown)}. Allowed: "
            f"{', '.join(sorted(EDGE_TYPES))}.",
            file=out,  # type: ignore[arg-type]
        )
        return False, None
    return True, frozenset(requested)


def _emit_graph_output(
    text: str, args: argparse.Namespace, out: object,
) -> None:
    """Write graph output to `--out` path (with node/edge count) or stdout."""
    import json as _json
    from pathlib import Path as _Path

    if not args.out or args.out == "-":
        print(text, end="", file=out)  # type: ignore[arg-type]
        return
    _Path(args.out).write_text(text, encoding="utf-8")
    if args.format == "dot":
        node_lines = sum(
            1 for ln in text.splitlines() if " [label=" in ln and "->" not in ln
        )
        edge_lines = sum(1 for ln in text.splitlines() if " -> " in ln)
    else:
        payload = _json.loads(text)
        node_lines = len(payload.get("nodes", []))
        edge_lines = len(payload.get("edges", []))
    print(
        f"aelf graph: wrote {args.out} "
        f"({node_lines} nodes, {edge_lines} edges)",
        file=out,  # type: ignore[arg-type]
    )


def _cmd_graph(args: argparse.Namespace, out: object) -> int:
    """Emit a query-anchored DOT or JSON view of the belief graph (#629).

    Anchors: `--seed-id` (repeatable) wins when supplied; otherwise the
    positional `anchor` is tried as a literal belief id, falling back to
    a top-1 BM25 hit so users can pass a keyword instead of memorising
    ids. Walks `expand_bfs` with the supplied hops/budget/fanout, then
    serialises via `graph_export.export_dot` or `export_graph_json`.

    Read-only: never writes to the store, and since #1416 it opens
    through `open_store_for_read()`, so a store the caller cannot write
    is read through a `mode=ro` fallback instead of dying in the open.
    On that fallback no migration and no expired-lock sweep have run, so
    the walk sees the `edges` rows as they stand.
    """
    from aelfrice.graph_export import export_dot, export_graph_json
    import json as _json

    peer_lines = _PeerReadLines("graph")
    store = _open_store_for_report("graph")
    try:
        resolved = _resolve_graph_seeds(store, args, peer_lines, out)
        if resolved is None:
            return 2
        seeds, seed_scopes = resolved
        if not seeds:
            print(
                "aelf graph: no anchor (belief id not found, "
                "BM25 returned no hits). Pass --seed-id <id> "
                "or a query that matches an indexed belief.",
                file=out,  # type: ignore[arg-type]
            )
            return 2

        ok_edges, edge_types_filter = _parse_graph_edge_types(args.edge_types, out)
        if not ok_edges:
            return 2

        scopes_arg: dict[str, str | None] | None = (
            seed_scopes if any(v is not None for v in seed_scopes.values()) else None
        )
        hops = expand_bfs(
            seeds,
            store,
            max_depth=args.hops,
            nodes_per_hop=args.fanout,
            total_budget=args.budget,
            seed_scopes=scopes_arg,
        )

        preview_chars = args.preview_chars
        if args.format == "dot":
            text = export_dot(
                seeds, hops, store,
                edge_types_filter=edge_types_filter,
                preview_chars=preview_chars,
            )
        else:  # json — validated by argparse choices below
            payload = export_graph_json(
                seeds, hops, store,
                edge_types_filter=edge_types_filter,
                preview_chars=preview_chars,
            )
            text = _json.dumps(payload, indent=2, sort_keys=False) + "\n"
        # Both formats hold a node for every seed and hop.
        peer_lines.delivered = _carries_peer_belief(seed_scopes, hops)
    finally:
        store.close()
        peer_lines.write()

    _emit_graph_output(text, args, out)
    peer_lines.write_delivered(out)
    return 0


def _cmd_export_obsidian(args: argparse.Namespace, out: object) -> int:
    """Export the belief graph to an Obsidian vault (#630).

    One Markdown note per belief written under ``<vault>/aelfrice/``;
    the subdirectory is wiped and rewritten on each run (ratified Q2).
    Typed edges land in YAML front-matter for Dataview; wikilinks land
    in the body for graph view. Read-only against the store.
    """
    from aelfrice.obsidian_export import (
        DEFAULT_MAX_NOTES,
        EDGE_TYPE_DISCLAIMER,
        HARD_MAX_NOTES,
        PERF_DISCLAIMER,
        select_beliefs,
        write_vault,
    )

    requested = args.max_notes if args.max_notes is not None else DEFAULT_MAX_NOTES
    if requested > HARD_MAX_NOTES and not args.force:
        print(
            f"aelf export-obsidian: --max-notes {requested} exceeds the "
            f"hard ceiling ({HARD_MAX_NOTES}). Re-run with --force to "
            f"override. Reminder: Obsidian's graph view chokes past a "
            f"few thousand nodes — see --help for the perf disclaimer.",
            file=out,  # type: ignore[arg-type]
        )
        return 2

    vault = Path(args.vault).expanduser().resolve()
    if not vault.exists() or not vault.is_dir():
        print(
            f"aelf export-obsidian: vault path does not exist or is not "
            f"a directory: {vault}",
            file=out,  # type: ignore[arg-type]
        )
        return 2

    store = _open_store()
    try:
        beliefs = select_beliefs(
            store,
            scope=args.scope,
            query=args.query,
            max_notes=requested,
            neighborhood_hops=args.neighborhood_hops,
            k_seeds=args.k,
        )
        if not beliefs:
            print(
                "aelf export-obsidian: no beliefs in scope (empty store, "
                "or query matched nothing). Nothing written.",
                file=out,  # type: ignore[arg-type]
            )
            return 0
        result = write_vault(beliefs, store, vault)
    finally:
        store.close()

    print(
        f"aelf export-obsidian: wrote {result.notes_written} notes to "
        f"{result.vault_dir}",
        file=out,  # type: ignore[arg-type]
    )
    print("", file=out)  # type: ignore[arg-type]
    print(f"NOTE: {PERF_DISCLAIMER}", file=out)  # type: ignore[arg-type]
    print("", file=out)  # type: ignore[arg-type]
    print(f"NOTE: {EDGE_TYPE_DISCLAIMER}", file=out)  # type: ignore[arg-type]
    return 0


def _cmd_wonder_axes(args: argparse.Namespace, out: object) -> int:
    """Emit dispatch-payload JSON for `aelf wonder QUERY` (#645) or
    the legacy alias `aelf wonder --axes QUERY` (#551).

    Always JSON on stdout; exit 0
    on success.

    The query may carry agent-count shorthand ("quick 2-agent",
    "deep 6-agent", or a bare "N-agent"). When present and the caller
    did not pass an explicit ``--axes-agents``, the parsed count
    overrides the default. The shorthand is stripped from the query
    before dispatch so it does not pollute the gap-analysis query
    text.

    The computed values are also packed into a
    :class:`aelfrice.wonder.result.WonderResult` (#656); the
    dataclass is exposed via the ``_wonder_result`` attribute of
    the namespace when the caller sets ``_capture_result=True``
    (tests only; normal CLI path emits the dispatch-payload JSON).
    """
    import json as _json
    from aelfrice.wonder.dispatch import build_dispatch_payload
    from aelfrice.wonder.result import WonderResult, axes_coverage

    query, shorthand_count = _parse_wonder_query_shorthand(args.axes)
    # #645: shorthand wins only when the caller didn't override the
    # default explicitly. argparse's default for --axes-agents is 4;
    # when getattr(args, "axes_agents", None) != 4 we treat the value
    # as caller-supplied. This heuristic is good enough for the
    # ergonomic case; explicit overrides remain available.
    explicit_agents = getattr(args, "axes_agents", 4) != 4
    if shorthand_count is not None and not explicit_agents:
        agent_count = shorthand_count
    else:
        agent_count = getattr(args, "axes_agents", 4)

    store = _open_store_for_report("wonder")
    try:
        payload = build_dispatch_payload(
            store, query,
            budget=args.axes_budget,
            depth=args.axes_depth,
            agent_count=agent_count,
        )
    finally:
        store.close()

    ga = payload.gap_analysis
    axes_dicts = [a.to_dict() for a in payload.research_axes]
    phantoms_created: int = getattr(args, "_phantoms_created", 0)
    result = WonderResult(
        mode="axes",
        coverage=axes_coverage(phantoms_created, len(axes_dicts)),
        known_beliefs=[b.id for b in ga.known_beliefs],
        gaps=list(ga.gaps),
        research_axes=axes_dicts,
        anchor_speculative_ids=list(payload.speculative_anchor_ids),
        phantoms_created=phantoms_created,
        candidates=[],
    )
    if getattr(args, "_capture_result", False):
        args._wonder_result = result  # type: ignore[union-attr]

    print(_json.dumps(payload.to_dict(), indent=2), file=out)  # type: ignore[arg-type]
    return 0


def _cmd_wonder_gc(args: argparse.Namespace, out: object) -> int:
    """Run wonder GC: soft-delete stale speculative beliefs (#549).

    Wraps :func:`aelfrice.wonder.lifecycle.wonder_gc`. Candidate beliefs
    must be ``type='speculative'``, still active (``valid_to IS NULL``),
    older than ``--gc-ttl-days`` days, and have unchanged Bayesian priors,
    no ``feedback_history`` row other than the retrieval hook's
    exposure-only rows (#1171), so a phantom you brought back with
    ``aelf restore`` is kept, no ``RESOLVES`` edges, and no user lock: a
    locked belief is never collected (#1658). A candidate that
    #1650 evidence promotion could promote and that has a support it
    counts is kept (#1658), and ``scanned`` doesn't count it.

    ``--dry-run`` reports candidates without mutating the store.
    Prints ``scanned=N deleted=N surviving=N`` on success.
    """
    from aelfrice.wonder.lifecycle import wonder_gc

    store = (
        _open_store_for_report("wonder")
        if args.gc_dry_run
        else _open_store()
    )
    try:
        result = wonder_gc(
            store,
            ttl_days=args.gc_ttl_days,
            dry_run=args.gc_dry_run,
        )
    finally:
        store.close()

    action = "would delete" if args.gc_dry_run else "deleted"
    print(
        f"wonder gc: scanned={result.scanned} {action}={result.deleted} "
        f"surviving={result.surviving}",
        file=out,  # type: ignore[arg-type]
    )
    return 0


def _cmd_wonder_persist_docs(args: argparse.Namespace, out: object) -> int:
    """Ingest subagent research documents from a JSONL file (#552).

    Skill-layer integration entry point. After the host agent has
    collected one document per axis from a `/aelf:wonder --axes`
    dispatch, it writes them to a JSONL file with rows
    ``{axis_name, content, anchor_ids}`` and invokes this subcommand
    to convert + persist.

    Prints ``inserted=N skipped=N edges_created=N`` on success;
    mirrors the ``--persist`` summary so log-scraping is uniform.
    """
    from pathlib import Path

    from aelfrice.wonder.lifecycle import wonder_ingest
    from aelfrice.wonder.skill_integration import (
        documents_to_phantoms,
        load_documents_jsonl,
    )

    path = Path(args.persist_docs)
    if not path.exists():
        print(
            f"aelf wonder: --persist-docs file not found: {path}",
            file=out,  # type: ignore[arg-type]
        )
        return 2

    try:
        documents, anchor_ids = load_documents_jsonl(path)
    except ValueError as e:
        print(f"aelf wonder: {e}", file=out)  # type: ignore[arg-type]
        return 2

    if not documents:
        print(
            "aelf wonder: --persist-docs file contains no documents; nothing to ingest",
            file=out,  # type: ignore[arg-type]
        )
        return 0

    phantoms = documents_to_phantoms(documents, anchor_ids)

    store = _open_store()
    try:
        result = wonder_ingest(store, phantoms)
    finally:
        store.close()

    print(
        f"wonder persist-docs: inserted={result.inserted} "
        f"skipped={result.skipped} edges_created={result.edges_created}",
        file=out,  # type: ignore[arg-type]
    )
    if result.inserted:
        _feed_log_event(
            "belief.ingested",
            None,
            None,
            source="wonder.persist-docs",
            count=result.inserted,
            edges_created=result.edges_created,
        )
    return 0


def _validate_wonder_flags(
    args: argparse.Namespace, persist: bool, persist_docs: object, out: object,
) -> int | None:
    """Validate mutually exclusive `aelf wonder` flag combinations."""
    if persist_docs and (
        persist
        or getattr(args, "axes", None)
        or getattr(args, "emit_phantoms", False)
    ):
        print(
            "aelf wonder: --persist-docs cannot be combined with "
            "--persist / --axes / --emit-phantoms",
            file=out,  # type: ignore[arg-type]
        )
        return 2
    if persist and getattr(args, "axes", None):
        print(
            "aelf wonder: --persist cannot be combined with --axes / QUERY",
            file=out,  # type: ignore[arg-type]
        )
        return 2
    if persist and getattr(args, "emit_phantoms", False):
        print(
            "aelf wonder: --persist cannot be combined with --emit-phantoms",
            file=out,  # type: ignore[arg-type]
        )
        return 2
    return None


def _emit_wonder_output(
    args: argparse.Namespace,
    seed_b: object,
    candidates: list[tuple[Any, ...]],
    phantoms: list[Phantom],
    out: object,
) -> int:
    """Print `aelf wonder` graph-walk candidates in phantom, JSON, or text mode."""
    from aelfrice.wonder.result import WonderResult

    if args.emit_phantoms:
        import json as _json
        payload = [
            {
                "constituent_belief_ids": list(p.constituent_belief_ids),
                "generator": p.generator,
                "content": p.content,
                "score": p.score,
            }
            for p in phantoms
        ]
        print(_json.dumps(payload, indent=2), file=out)  # type: ignore[arg-type]
        return 0

    candidate_rows = [
        {
            "candidate_id": h.belief.id,
            "score": combined,
            "relatedness": relatedness,
            "suggested_action": action,
            "path": list(h.path),
        }
        for combined, h, action, relatedness in candidates
    ]
    result = WonderResult(
        mode="graph_walk",
        coverage=0.0,
        known_beliefs=[seed_b.id],  # type: ignore[union-attr]
        gaps=[],
        research_axes=[],
        anchor_speculative_ids=[],
        phantoms_created=0,
        candidates=candidate_rows,
    )
    if args.json:
        import dataclasses as _dataclasses
        import json as _json
        print(
            _json.dumps(_dataclasses.asdict(result), indent=2),
            file=out,  # type: ignore[arg-type]
        )
        return 0

    print(f"seed: {result.known_beliefs[0]}: {seed_b.content}", file=out)  # type: ignore[arg-type,union-attr]
    if not candidates:
        print("(no candidates — seed has no outbound edges)", file=out)  # type: ignore[arg-type]
        return 0
    print(f"top {len(candidates)} related belief(s):", file=out)  # type: ignore[arg-type]
    for combined, h, action, _relatedness in candidates:
        print(
            f"  [{combined:.3f}] ({action}) {h.belief.id}: {h.belief.content}",
            file=out,  # type: ignore[arg-type]
        )
    return 0


def _cmd_wonder(args: argparse.Namespace, out: object) -> int:
    """List beliefs related to a seed and (optionally) emit phantoms.

    Default behavior (#389 amendment 9): produces phantom-belief
    *candidates* in-memory and prints the top-N as ranked rows. When
    ``--persist`` is set, candidates are also written to the store via
    ``wonder_ingest`` and the insert summary is printed.

    ``--emit-phantoms`` prints candidates as Phantom JSON for offline
    review; mutually exclusive with ``--persist``.

    `aelf wonder QUERY` (#645) and `--axes QUERY` (#551, retained as an
    alias) bypass the seed/BFS path and emit the gap-analysis + research-
    axes JSON for research-agent dispatch. Mutually exclusive with
    ``--persist``. If both forms are passed, ``--axes`` wins.

    ``--persist-docs FILE`` (#552) reads subagent research documents
    from a JSONL file and persists them via ``wonder_ingest``. Used by
    the ``/aelf:wonder --axes`` skill-layer orchestration; mutually
    exclusive with ``--persist``, ``--axes``, and ``--emit-phantoms``.

    The graph-walk path packs its computed values into a
    :class:`aelfrice.wonder.result.WonderResult` (#656); ``--json``
    emits ``dataclasses.asdict(result)``.  Human-readable stdout is
    unchanged.
    """
    if getattr(args, "gc", False):
        return _cmd_wonder_gc(args, out)

    # #645: a positional QUERY routes to axes mode by default. The
    # legacy --axes flag is retained as an explicit alias and takes
    # precedence if both forms are passed.
    query = getattr(args, "query", None)
    if query is not None and getattr(args, "axes", None) is None:
        args.axes = query

    persist = getattr(args, "persist", False)
    persist_docs = getattr(args, "persist_docs", None)
    bad = _validate_wonder_flags(args, persist, persist_docs, out)
    if bad is not None:
        return bad

    if persist_docs:
        return _cmd_wonder_persist_docs(args, out)

    if getattr(args, "axes", None):
        return _cmd_wonder_axes(args, out)

    store = _open_store() if persist else _open_store_for_report("wonder")
    try:
        seed_b: object | None
        if args.seed:
            seed_b = store.get_belief(args.seed)
            if seed_b is None:
                print(
                    f"aelf wonder: seed not found: {args.seed}",
                    file=out,  # type: ignore[arg-type]
                )
                return 2
        else:
            seed_b = _wonder_pick_seed(store)
        if seed_b is None:
            print(
                "aelf wonder: no eligible seeds (empty store or all "
                "beliefs are locked). Use --seed <id> to force one.",
                file=out,  # type: ignore[arg-type]
            )
            return 0
        hops = expand_bfs([seed_b], store, max_depth=2, total_budget=args.top * 2)
    finally:
        store.close()

    candidates: list[tuple[Any, ...]] = []
    for h in hops:
        relatedness = wonder_consolidation.score(seed_b, h.belief)
        # Combine BFS path-score with token-overlap relatedness.
        # Multiplicative so both signals must be non-trivial for a
        # candidate to rank high.
        combined = h.score * (0.5 + 0.5 * relatedness)
        action = _suggested_action_for(h.path)
        candidates.append((combined, h, action, relatedness))
    candidates.sort(key=lambda r: (-r[0], r[1].belief.id))
    candidates = candidates[: args.top]

    phantoms = [
        Phantom(
            constituent_belief_ids=(seed_b.id, h.belief.id),  # type: ignore[union-attr]
            generator="bfs+wonder_consolidation",
            content=f"{seed_b.content} ⟷ {h.belief.content}",  # type: ignore[union-attr]
            score=combined,
        )
        for combined, h, _, _ in candidates
    ]

    if persist:
        from aelfrice.wonder.lifecycle import wonder_ingest
        ingest_store = _open_store()
        try:
            ingest_result = wonder_ingest(ingest_store, phantoms)
        finally:
            ingest_store.close()
        print(
            f"wonder persist: inserted={ingest_result.inserted} "
            f"skipped={ingest_result.skipped} "
            f"edges_created={ingest_result.edges_created}",
            file=out,  # type: ignore[arg-type]
        )
        return 0

    return _emit_wonder_output(args, seed_b, candidates, phantoms, out)


def _cmd_rebuild(args: argparse.Namespace, out: object) -> int:
    """Manual rebuild — same code path as the PreCompact hook.

    Reads recent turns from the canonical aelfrice transcript log if
    present, otherwise from a the upstream auto-memory tool internal transcript path
    given by --transcript. Prints the rebuild block to stdout. Useful
    for inspecting what the PreCompact hook would emit without
    triggering the actual hook.

    v1.4: now drives the same `rebuild_v14()` codepath the
    PreCompact hook uses (L0 + session-scoped + L2.5/L1 via
    `retrieve()`). Defaults follow `[rebuilder]` in `.aelfrice.toml`
    when present; CLI flags override.
    """
    from aelfrice.context_rebuilder import (
        find_aelfrice_log,
        load_rebuilder_config,
        read_recent_turns_claude_transcript,
        read_recent_turns_latest_session,
        rebuild_v14,
    )

    config = load_rebuilder_config()
    n = args.n if args.n is not None else config.turn_window_n
    budget = (
        args.budget if args.budget is not None else config.token_budget
    )

    transcript_arg: str | None = args.transcript
    if transcript_arg:
        recent = read_recent_turns_claude_transcript(
            Path(transcript_arg), n=n
        )
    else:
        # The log is shared by every session of the repository; with no
        # hook payload, read the most recent session's turns (#1744).
        log_path = find_aelfrice_log()
        if log_path.exists():
            recent = read_recent_turns_latest_session(log_path, n=n)
        else:
            recent = []

    from aelfrice.working_state import (  # noqa: PLC0415
        WorkingState,
        project_working_state,
    )

    try:
        working_state = project_working_state(Path.cwd(), recent)
    except Exception:  # noqa: BLE001 -- fail-soft matching hook contract
        working_state = WorkingState()

    store = _open_store()
    try:
        block = rebuild_v14(
            recent, store, token_budget=budget, working_state=working_state,
        )
    finally:
        store.close()
    print(block, file=out, end="")  # type: ignore[arg-type]
    return 0


# #1681: `aelf lock` flags that have no meaning in the user-scope store.
# `--doc` anchors a document path that belongs to one repository, and a
# category is defined per store by `aelf category`, which writes only the
# repository store, so `--category` could never find one there.
_USER_SCOPE_REJECTED_LOCK_FLAGS: Final[tuple[tuple[str, str, str], ...]] = (
    (
        "doc_uri", "--doc",
        "a document anchor belongs to one repository, and the user store "
        "is shared by all of them",
    ),
    (
        "category", "--category",
        "categories exist only in the repository store",
    ),
)


def _user_store_is_repo_store() -> bool:
    """Whether `AELFRICE_USER_DB` and the repository store name one file.

    A user lock written into the repository store would be listed twice
    and unlocked from the wrong scope, so the user-scope commands refuse
    this configuration instead of guessing (#1681).
    """
    user_p = user_db_path()
    repo_p = db_path()
    if ":memory:" in (str(user_p), str(repo_p)):
        return False
    try:
        # Same inode: catches a hardlink, and a case variant of the
        # repository path on a case-insensitive filesystem, neither of
        # which `resolve()` canonicalizes.
        return os.path.samefile(user_p, repo_p)
    except OSError:
        pass
    # A file is missing, so they can only match by path. `lock --user`
    # checks again once it has created the user store, because two
    # missing paths that differ only in case still name one file on a
    # case-insensitive filesystem.
    try:
        return user_p.resolve() == repo_p.resolve()
    except (OSError, RuntimeError):
        # A symlink loop: RuntimeError before Python 3.13, OSError after.
        # Not the repository store; opening it fails and is reported.
        return False


def _user_scope_conflict_message(command: str) -> str:
    return (
        f"aelf {command}: --user refused: AELFRICE_USER_DB names the "
        f"repository store ({db_path()}). Point it at a separate file."
    )


def _open_lock_store(user_scope: bool) -> MemoryStore | None:
    """The store a lock write goes to: the user store or the repo store.

    None when the user store can't be opened or created, after one
    stderr line (`_open_user_store_or_report`).
    """
    return _open_user_store_or_report("lock") if user_scope else _open_store()


#: How many ids a cross-scope message names before it counts the rest
#: (#1947), as the same-store near-duplicate warning does.
_OTHER_SCOPE_IDS_SHOWN: Final[int] = 3


def _join_serial(items: Sequence[str]) -> str:
    """`a`, `a and b`, or `a, b, and c`."""
    if len(items) <= 2:
        return " and ".join(items)
    return ", ".join(items[:-1]) + ", and " + items[-1]


def _capped_list(items: Sequence[str]) -> str:
    """The first `_OTHER_SCOPE_IDS_SHOWN` items, then `(+N more)`."""
    shown = _join_serial(items[:_OTHER_SCOPE_IDS_SHOWN])
    rest = len(items) - _OTHER_SCOPE_IDS_SHOWN
    return f"{shown} (+{rest} more)" if rest > 0 else shown


def _other_scope_lock_pairs(other_is_user: bool) -> list[tuple[str, str]]:
    """`(id, content)` of the unexpired locks in the other scope's store (#1947).

    Read with a percent-encoded `mode=ro` URI
    (`doctor._read_active_lock_pairs`), so the store is never created,
    migrated, or swept. [] when the store is absent, or when the user
    store is the repository store, which has one set of locks. Raises
    `sqlite3.Error` or `OSError` when the store can't be read.
    """
    from aelfrice.db_paths import store_file_present
    from aelfrice.doctor import _read_active_lock_pairs

    if _user_store_is_repo_store():
        return []
    path = user_db_path() if other_is_user else db_path()
    if str(path) == ":memory:" or not store_file_present(path):
        return []
    return _read_active_lock_pairs(
        str(path),
        datetime.now(timezone.utc).isoformat(),
        match_repo_db_path=str(db_path()) if other_is_user else None,
    )


def _warn_other_scope_copies(
    lock_id: str,
    content: str,
    *,
    user_scope: bool,
    out: object,
    lock_project: str | None = None,
) -> None:
    """Warn when the other scope holds this lock or a near-duplicate (#1947).

    One statement locked in both scopes is injected once: the L0 merge
    injects the repository copy in place of the user copy. Only the new
    lock is checked, against each lock in the other scope: by id, and by
    the merge's near-duplicate test in its direction, a user lock's text
    against the repository locks. That test also matches the same text
    under another id: identical text scores 1.0 on both signals. The
    warning goes to `out`, names at most `_OTHER_SCOPE_IDS_SHOWN` ids,
    and gives the commands that remove the other copies. A store that
    can't be read gets one stderr line and never fails the lock.
    """
    import sqlite3

    from aelfrice.dedup import near_duplicate_locks_among
    from aelfrice.lock_project import project_matches

    if user_scope and lock_project and not project_matches(
        lock_project, repo_db_path=str(db_path()),
    ):
        return

    label = "repository store" if user_scope else "user lock store"
    try:
        pairs = _other_scope_lock_pairs(other_is_user=not user_scope)
    except (sqlite3.Error, OSError) as exc:
        print(
            f"aelf lock: could not check the other scope for a copy of this "
            f"lock: the {label} could not be read: {exc}.",
            file=sys.stderr,
        )
        return
    if user_scope:
        dup_ids = {
            p.belief_a_id for p in near_duplicate_locks_among(pairs, content)
        }
        others = [rid for rid, _ in pairs if rid == lock_id or rid in dup_ids]
        cmds = [f"`aelf unlock {rid}`" for rid in others]
    else:
        mine = [(lock_id, content)]
        others = [
            uid for uid, ucontent in pairs
            if uid == lock_id or near_duplicate_locks_among(mine, ucontent)
        ]
        cmds = [f"`aelf unlock --user {uid}`" for uid in others]
    if not others:
        return
    copy, them = ("that copy", "it") if len(others) == 1 else ("those copies", "them")
    if user_scope:
        msg = (
            f"  warning: this repository also locks this statement "
            f"({_capped_list(others)}) and injects {copy} in place of the "
            f"user lock. To drop {them}, run {_capped_list(cmds)}."
        )
    else:
        msg = (
            f"  warning: the user store also locks this statement "
            f"({_capped_list(others)}). This repository injects its own "
            f"copy in place of {copy}. To drop {them}, run "
            f"{_capped_list(cmds)}."
        )
    print(msg, file=out)  # type: ignore[arg-type]


# `lock --promote-user` flags the copy can't honour (#1681): the copy
# carries the repository lock's tier and window, and the user store has
# no document anchors or categories.
_PROMOTE_USER_REJECTED_LOCK_FLAGS: Final[tuple[tuple[str, str, str], ...]] = (
    *_USER_SCOPE_REJECTED_LOCK_FLAGS,
    (
        "lock_tier", "--reference/--frozen",
        "the copy keeps the repository lock's tier",
    ),
    (
        "lock_for", "--for",
        "the copy keeps the repository lock's expiry",
    ),
    (
        "lock_until", "--until",
        "the copy keeps the repository lock's expiry",
    ),
    (
        "triggers", "--trigger",
        "the copy keeps the repository lock's trigger",
    ),
    (
        "clear_trigger", "--clear-trigger",
        "the copy keeps the repository lock's trigger",
    ),
    (
        "propose_triggers", "--propose-trigger",
        "cannot propose a trigger during --promote-user",
    ),
    (
        "approve_trigger", "--approve-trigger",
        "cannot approve a trigger during --promote-user",
    ),
    (
        "reject_trigger", "--reject-trigger",
        "cannot reject a trigger during --promote-user",
    ),
    (
        "list_proposals", "--proposals",
        "cannot list proposals during --promote-user",
    ),
    (
        "suggest_triggers", "--suggest-triggers",
        "cannot suggest triggers during --promote-user",
    ),
    (
        "lock_projects", "--project",
        "cannot set a project filter during --promote-user",
    ),
    (
        "clear_project", "--clear-project",
        "cannot clear a project filter during --promote-user",
    ),
)


def _active_user_lock_pairs(locks: list[Belief]) -> list[tuple[str, str]]:
    """`(id, content)` of the locks in `locks` that are unexpired now.

    A read-only handle skips the open-time expiry sweep, so a lapsed
    lock can still read `lock_level = 'user'`; the window is checked here.
    """
    now = datetime.now(timezone.utc).isoformat()
    return [
        (b.id, b.content) for b in locks
        if b.lock_level == LOCK_USER
        and (b.lock_expires_at is None or b.lock_expires_at > now)
    ]


def _promote_duplicate(
    user_pairs: list[tuple[str, str]], repo_lock: Belief,
) -> str | None:
    """Why the user store already holds `repo_lock`, or None (#1681).

    A user lock with the same id, or one the L0 merge would treat as a
    near-duplicate of it. The merge's direction: a user lock's text
    against the repository lock, so "near-duplicate" means here what it
    means there.
    """
    from aelfrice.dedup import near_duplicate_locks_among

    if any(uid == repo_lock.id for uid, _ in user_pairs):
        return "has a lock with the same id"
    dups = [
        uid for uid, ucontent in user_pairs
        if near_duplicate_locks_among([(repo_lock.id, repo_lock.content)], ucontent)
    ]
    if dups:
        return f"has a near-duplicate lock: {', '.join(dups)}"
    return None


def _read_user_lock_pairs() -> list[tuple[str, str]]:
    """`(id, content)` of the user store's active, unexpired locks.

    [] when the store doesn't exist; never creates it. Raises what the
    read-only open or the read raises, so the caller can refuse rather
    than add a second copy it couldn't check for.
    """
    from aelfrice.user_locks import open_user_store_for_read

    ustore = open_user_store_for_read()
    if ustore is None:
        return []
    try:
        locks = ustore.list_locked_beliefs()
    finally:
        ustore.close()
    return _active_user_lock_pairs(locks)


class _PromoteWriteError(Exception):
    """The promoted copy could not be written; the transaction rolled back."""


class _PromoteDuplicate(Exception):
    """The user store already holds the lock; nothing was written."""


def _open_user_store_or_report(command: str) -> MemoryStore | None:
    """`open_user_store()`, or None after one stderr line (#1681).

    Creating the store's directory or opening the file can fail (a
    read-only home, a path that is a file). That is reported as one
    line and an exit of 1, not a traceback.
    """
    import sqlite3

    try:
        return open_user_store()
    except (OSError, sqlite3.Error) as exc:
        print(
            f"aelf {command}: cannot open the user lock store at "
            f"{user_db_path()}: {exc}",
            file=sys.stderr,
        )
        return None


def _record_lock_ingest(
    store: MemoryStore, text: str, session_id: str | None, ts: str,
) -> str:
    """The `ingest_log` row an `aelf lock` writes, for the worker to derive.

    Shared by `_cmd_lock` and `_write_promoted_copy` (#1681), so both stamp
    the same source, call site, classifier version, and rule-set digest.
    """
    return store.record_ingest(
        source_kind=INGEST_SOURCE_CLI_REMEMBER,
        raw_text=text,
        session_id=session_id,
        ts=ts,
        raw_meta={"call_site": CORROBORATION_SOURCE_CLI_REMEMBER},
        classifier_version=INGEST_CLASSIFIER_VERSION,
        rule_set_hash=rule_set_hash(),
    )


def _write_promoted_copy(
    store: MemoryStore,
    repo_lock: Belief,
    *,
    session_id: str | None,
    now: str,
) -> tuple[str, str]:
    """Write a promoted lock into the user store in ONE transaction (#1681).

    The ingest row, the derived belief, and the lock with its tier and
    expiry commit together or not at all. `_cmd_lock` commits those in
    several steps, so a failure between them would leave a permanent,
    default-tier user lock, which every repository injects, and a retry
    would then find it and add nothing. Returns `(belief_id, kind)`,
    where `kind` is the `belief.locked` feed kind. Raises
    `_PromoteWriteError` or `sqlite3.Error`, after the rollback.

    The duplicate test runs again inside the transaction, which holds
    the write lock (`BEGIN IMMEDIATE`), so two promotes running at once
    can't both add a near-duplicate; the second raises `_PromoteDuplicate`.
    """
    content = repo_lock.content
    derived = derive(DerivationInput(
        raw_text=content,
        source_kind=INGEST_SOURCE_CLI_REMEMBER,
        ts=now,
        session_id=session_id,
    ))
    if derived.belief is None:
        raise _PromoteWriteError("derivation produced no belief")
    lock_bid = derived.belief.id
    with store.transaction(immediate=True):
        why = _promote_duplicate(
            _active_user_lock_pairs(store.list_locked_beliefs()), repo_lock,
        )
        if why is not None:
            raise _PromoteDuplicate(why)
        pre_existing = store.get_belief(lock_bid, include_retired=True) is not None
        ids_before: set[str] = set(store.list_belief_ids())
        log_id = _record_lock_ingest(store, content, session_id, now)
        run_worker(store)
        entry = store.get_ingest_log_entry(log_id)
        derived_ids = entry.get("derived_belief_ids") if entry is not None else None
        if not isinstance(derived_ids, list) or not derived_ids:
            raise _PromoteWriteError("derivation produced no belief")
        actual_id = str(cast("list[object]", derived_ids)[0])
        row = store.get_belief(actual_id, include_retired=True)
        if row is None:
            raise _PromoteWriteError(f"{actual_id} was not written")
        if row.lock_level != LOCK_USER:
            row.locked_at = now
        row.lock_level = LOCK_USER
        if row.origin != ORIGIN_USER_VALIDATED:
            row.origin = ORIGIN_USER_STATED
        row.scope = BELIEF_SCOPE_USER
        row.lock_tier = repo_lock.lock_tier
        row.lock_expires_at = repo_lock.lock_expires_at
        row.lock_trigger = repo_lock.lock_trigger
        store.update_belief(row)
        # The predicate `aelf locked` lists by: never report a lock that
        # did not happen (#1620).
        verified = store.get_belief(actual_id)
        if verified is None or verified.lock_level != LOCK_USER:
            raise _PromoteWriteError(f"{actual_id} is not locked")
    if pre_existing and actual_id == lock_bid:
        kind = "upgrade"
    elif actual_id in ids_before:
        kind = "corroborated"
    else:
        kind = "new"
    return actual_id, kind


def _create_store_file_exclusively(path: Path) -> tuple[int, int] | None:
    """Create an empty file at `path` if nothing is there; its (dev, inode).

    None when a file is already there. `O_EXCL` makes the check and the
    creation one step, so a file this returns an identity for is one this
    process created, never one another process made a moment earlier.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return None
    try:
        st = os.fstat(fd)
    finally:
        os.close(fd)
    return (st.st_dev, st.st_ino)


def _remove_store_if_still_ours_and_empty(
    path: Path, ident: tuple[int, int],
) -> None:
    """Remove a store a failed promote created, but never one holding data.

    The file is removed, with its `-wal` and `-shm`, only when it is still
    the file this process created (same device and inode) and it holds no
    belief and no ingest row. Otherwise, or when either check can't be
    made, it is left in place and one stderr line says a user store now
    exists, so another writer's lock is never deleted.
    """
    import sqlite3

    reason = ""
    try:
        st = os.stat(path)
        if (st.st_dev, st.st_ino) != ident:
            reason = "it is no longer the file this command created"
        else:
            conn = sqlite3.connect(read_only_uri(str(path)), uri=True)
            try:
                beliefs = conn.execute("SELECT COUNT(*) FROM beliefs").fetchone()[0]
                ingests = conn.execute("SELECT COUNT(*) FROM ingest_log").fetchone()[0]
            finally:
                conn.close()
            if beliefs or ingests:
                reason = "another writer has stored data in it"
    except (OSError, sqlite3.Error) as exc:
        reason = f"it could not be checked ({exc})"
    if reason:
        print(
            f"aelf lock --promote-user: a user lock store now exists at "
            f"{path}; it was left in place because {reason}.",
            file=sys.stderr,
        )
        return
    for f in (path, Path(f"{path}-wal"), Path(f"{path}-shm")):
        f.unlink(missing_ok=True)


def _promote_in_place(
    repo_lock: Belief,
    *,
    session_id: str | None,
    now: str,
    recheck_same_file: bool = False,
) -> tuple[str, str]:
    """Write the promoted copy into the user store at its path (#1681).

    When no store is there, this call creates the file itself with
    `O_EXCL` before opening it, so it knows the file is its own. If the
    write then fails, the file is removed only when it is still that
    file and holds no belief and no ingest row
    (`_remove_store_if_still_ours_and_empty`); otherwise it stays, and
    stderr says a user store now exists. A store another process creates
    first is never this call's to remove. `recheck_same_file` re-runs the
    user-store-is-repo-store guard on a store that appeared after the
    first check.
    """
    path = user_db_path()
    ident = (
        None if str(path) == ":memory:"
        else _create_store_file_exclusively(path)
    )
    ustore = open_user_store()
    done = False
    try:
        if recheck_same_file and _user_store_is_repo_store():
            raise _PromoteWriteError(
                f"AELFRICE_USER_DB names the repository store ({db_path()})"
            )
        result = _write_promoted_copy(
            ustore, repo_lock, session_id=session_id, now=now,
        )
        done = True
        return result
    finally:
        ustore.close()
        if ident is not None and not done:
            _remove_store_if_still_ours_and_empty(path, ident)


def _promote_into_user_store(
    repo_lock: Belief, *, session_id: str | None, now: str,
) -> tuple[str, str]:
    """Write the promoted copy, creating the user store only on success.

    An existing user store is written in place (`_promote_in_place`).
    When there is none, the copy is written to a fresh store beside the
    target path, closed, and hard-linked into place, so a failed copy
    leaves no user store file. If the link finds a store already there
    (`FileExistsError`), another process created it meanwhile: the copy
    is written into that store after the same-file guard runs again. Any
    other link failure, such as a filesystem without hard links, also
    falls back to the in-place write, which removes the store it created
    if the write fails. The parent directory is created either way, and
    a process killed mid-copy can leave its temporary file there.
    Raises what `_write_promoted_copy` raises, and `OSError`.
    """
    from aelfrice.db_paths import store_file_present

    path = user_db_path()
    if str(path) == ":memory:" or store_file_present(path):
        return _promote_in_place(repo_lock, session_id=session_id, now=now)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.promote-{os.getpid()}.tmp")
    sidecars = [tmp, Path(f"{tmp}-wal"), Path(f"{tmp}-shm")]
    for f in sidecars:
        f.unlink(missing_ok=True)
    try:
        tstore = MemoryStore(
            str(tmp),
            project_context_default="",
            default_scope=BELIEF_SCOPE_USER,
        )
        try:
            result = _write_promoted_copy(
                tstore, repo_lock, session_id=session_id, now=now,
            )
        finally:
            tstore.close()
        try:
            os.link(tmp, path)
        except FileExistsError:
            # Another process created the store meanwhile.
            return _promote_in_place(
                repo_lock, session_id=session_id, now=now,
                recheck_same_file=True,
            )
        except OSError:
            # No hard links here: write in place, removing the store again
            # if that write fails.
            return _promote_in_place(repo_lock, session_id=session_id, now=now)
        return result
    finally:
        for f in sidecars:
            f.unlink(missing_ok=True)


def _cmd_lock_promote_user(args: argparse.Namespace, out: object) -> int:
    """`aelf lock --promote-user <id>`: copy a repository lock to the user store.

    #1681, operator ruling Q4: a copy. The repository lock is left as it
    is, and nothing merges automatically. The id is exact, as `unlock`
    and `feedback` take it. The copy is derived and ingested as
    `aelf lock --user "<text>"` would derive it, and carries the
    repository lock's tier and expiry. Row, tier, and expiry are written
    in one transaction on the user store (`_write_promoted_copy`), so a
    failure partway leaves nothing behind and a retry starts clean. The
    `belief.locked` feed event, tagged `"scope": "user"` and
    `"promoted_from": <id>`, and the output are written only after that
    commit. A user store that didn't exist is created only when the copy
    succeeds (`_promote_into_user_store`).

    Refused, with nothing opened for writing: a flag the copy can't
    honour, a user store that is the repository store, an id that isn't
    an active, unexpired repository lock, and an unreadable user store.
    A user lock with the same id, or one the L0 merge would treat as a
    near-duplicate, means the statement is already in user scope: that is
    said, nothing is written, and the exit is 0.
    """
    import sqlite3

    for attr, flag, why in _PROMOTE_USER_REJECTED_LOCK_FLAGS:
        if getattr(args, attr, None):
            print(
                f"aelf lock: {flag} cannot be used with --promote-user: {why}.",
                file=sys.stderr,
            )
            return 1
    if _user_store_is_repo_store():
        print(_user_scope_conflict_message("lock --promote-user"), file=sys.stderr)
        return 1
    belief_id: str = args.statement
    # The ordinary open, as `aelf lock` uses, not `open_store_for_read()`:
    # the read-only routing is pinned to the commands #1416 audited one at
    # a time. The open's expiry sweep also means a lapsed lock reads as
    # unlocked here; the window check below covers a handle that skipped it.
    store = _open_store()
    try:
        b = store.get_belief(belief_id)
    finally:
        store.close()
    if b is None:
        print(
            f"aelf lock --promote-user: no belief with id {belief_id!r} in "
            f"the repository store ({db_path()}). Pass the full id, as "
            "`aelf locked` prints it.",
            file=sys.stderr,
        )
        return 1
    now_iso = datetime.now(timezone.utc).isoformat()
    if b.lock_level != LOCK_USER or (
        b.lock_expires_at is not None and b.lock_expires_at <= now_iso
    ):
        print(
            f"aelf lock --promote-user: {belief_id} is not a repository "
            "lock; only a locked belief can be promoted. Run `aelf locked` "
            "to list the locks.",
            file=sys.stderr,
        )
        return 1
    try:
        user_pairs = _read_user_lock_pairs()
    except (sqlite3.Error, OSError, ReadOnlyStoreUnavailable) as exc:
        print(
            f"aelf lock --promote-user: cannot read the user lock store at "
            f"{user_db_path()}: {exc}; nothing was copied.",
            file=sys.stderr,
        )
        return 1
    why = _promote_duplicate(user_pairs, b)
    promoted: tuple[str, str] | None = None
    if why is None:
        now = _utc_now_iso(datetime.now(timezone.utc).replace(microsecond=0))
        sid = resolve_session_id(
            getattr(args, "session_id", None),
            surface_name="aelf lock",
        )
        try:
            promoted = _promote_into_user_store(
                b, session_id=sid, now=now,
            )
        except _PromoteDuplicate as dup:
            # Another promote added it after the read above.
            why = str(dup)
        except (sqlite3.Error, OSError, _PromoteWriteError) as exc:
            print(
                f"aelf lock --promote-user: the copy failed: {exc}; nothing "
                "was written to the user store.",
                file=sys.stderr,
            )
            return 1
    if promoted is None:
        print(
            f"not promoted: the user store ({user_db_path()}) already "
            f"{why}. Nothing was added.",
            file=out,  # type: ignore[arg-type]
        )
        return 0
    actual_id, kind = promoted
    # After the commit, never before: a feed event names a lock that exists.
    _feed_log_event(
        "belief.locked", actual_id, None,
        kind=kind, scope="user", promoted_from=belief_id,
        snippet=b.content[:120],
    )
    print(
        f"promoted repository lock {belief_id} to the user store",
        file=out,  # type: ignore[arg-type]
    )
    print(f"locked: {actual_id}", file=out)  # type: ignore[arg-type]
    print(f"  scope: user ({user_db_path()})", file=out)  # type: ignore[arg-type]
    print(f"  tier: {b.lock_tier}", file=out)  # type: ignore[arg-type]
    print(
        "  window: permanent (no expiry)" if b.lock_expires_at is None
        else f"  window: expires {b.lock_expires_at}",
        file=out,  # type: ignore[arg-type]
    )
    print(
        f"  the repository lock {belief_id} is unchanged; while it is "
        f"locked, this repository injects it in place of the user copy. "
        f"To drop it, run `aelf unlock {belief_id}`.",
        file=out,  # type: ignore[arg-type]
    )
    return 0


def _list_trigger_proposals_cmd(
    *, user_scope: bool, out: object,
) -> int:
    """List pending lock-trigger proposals (#2043, IB-29)."""
    import sqlite3

    from aelfrice.lock_triggers import format_trigger

    if user_scope:
        if _user_store_is_repo_store():
            print(_user_scope_conflict_message("lock"), file=sys.stderr)
            return 1
        try:
            user_store = open_user_store_if_present()
        except (sqlite3.Error, OSError, ReadOnlyStoreUnavailable) as exc:
            print(
                f"aelf lock --proposals: cannot read the user lock store at "
                f"{user_db_path()}: {exc}",
                file=sys.stderr,
            )
            return 1
        if user_store is None:
            print("no pending trigger proposals", file=out)  # type: ignore[arg-type]
            return 0
        store = user_store
    else:
        store = _open_store_for_report("lock")
    try:
        proposals = store.list_trigger_proposals()
    finally:
        store.close()
    if not proposals:
        print("no pending trigger proposals", file=out)  # type: ignore[arg-type]
        return 0
    for prop in proposals:
        rendered = format_trigger(prop.trigger_json) or prop.trigger_json
        target = f" belief={prop.belief_id}" if prop.belief_id else ""
        msg = f"{prop.id}{target} [{rendered}]: {prop.statement}"
        print(msg, file=out)  # type: ignore[arg-type]
    return 0


def _open_suggest_triggers_store(
    *, user_scope: bool, out: object,
) -> tuple[MemoryStore | None, int]:
    """Open the target store for `--suggest-triggers` without creating an empty DB."""
    import sqlite3

    from aelfrice.db_paths import check_database_header, store_file_size

    label = "the user lock store" if user_scope else "store"
    path = user_db_path() if user_scope else db_path()
    try:
        if user_scope:
            if _user_store_is_repo_store():
                print(_user_scope_conflict_message("lock"), file=sys.stderr)
                return None, 1
            # `open_user_store_if_present()` opens an existing store `mode=rw`
            # with `create=False`, so a deleted file is never recreated.
            user_store = open_user_store_if_present()
            if user_store is None:
                print("no unconditional locks to suggest triggers for", file=out)  # type: ignore[arg-type]
                return None, 0
            return user_store, 0
        if str(path) == ":memory:":
            return _open_store(), 0
        if not store_file_size(path):
            print("no unconditional locks to suggest triggers for", file=out)  # type: ignore[arg-type]
            return None, 0
        check_database_header(path)
        return MemoryStore(str(path), create=False), 0
    except (sqlite3.Error, OSError, ReadOnlyStoreUnavailable) as exc:
        print(
            f"aelf lock --suggest-triggers: cannot open {label} at {path}: {exc}",
            file=sys.stderr,
        )
        return None, 1


def _suggest_triggers_cmd(
    *, user_scope: bool, out: object,
) -> int:
    """Scan active unconditional locks and propose triggers awaiting user approval."""
    import sqlite3

    from aelfrice.lock_triggers import format_trigger, suggest_lock_trigger

    store, rc = _open_suggest_triggers_store(user_scope=user_scope, out=out)
    if store is None:
        return rc
    created = []
    skipped_existing = 0
    scope_flag = " --user" if user_scope else ""
    try:
        unconditional = [
            b for b in store.list_locked_beliefs()
            if not getattr(b, "lock_trigger", None)
        ]
        for b in unconditional:
            trig = suggest_lock_trigger(b.content)
            if trig is None:
                continue
            trig_json = trig.to_json()
            if trig_json is None:
                continue
            prop = store.create_trigger_proposal_if_new(
                statement=b.content,
                trigger_json=trig_json,
                belief_id=b.id,
                proposed_by="cli",
            )
            if prop is None:
                skipped_existing += 1
            else:
                created.append(prop)
        pending_total = store.count_pending_trigger_proposals()
    except (sqlite3.Error, OSError) as exc:
        print(
            f"aelf lock --suggest-triggers: failed to write trigger proposals: {exc}",
            file=sys.stderr,
        )
        return 1
    finally:
        store.close()
    if not created:
        if pending_total > 0:
            print(
                f"no new trigger proposals ({pending_total} already pending — "
                f"run `aelf lock{scope_flag} --proposals`)",
                file=out,  # type: ignore[arg-type]
            )
        elif skipped_existing > 0:
            print(
                "no new trigger proposals (all candidates were already proposed or dismissed)",
                file=out,  # type: ignore[arg-type]
            )
        else:
            print("no trigger suggestions found for current unconditional locks", file=out)  # type: ignore[arg-type]
        return 0
    for prop in created:
        rendered = format_trigger(prop.trigger_json) or prop.trigger_json
        target = f" belief={prop.belief_id}" if prop.belief_id else ""
        print(f"proposed: {prop.id}{target} [{rendered}]: {prop.statement}", file=out)  # type: ignore[arg-type]
    print(
        f"created {len(created)} pending trigger proposal(s); approve with "
        f"`aelf lock{scope_flag} --approve-trigger <id>` or dismiss with "
        f"`aelf lock{scope_flag} --reject-trigger <id>`.",
        file=out,  # type: ignore[arg-type]
    )
    return 0


def _resolve_proposal_target(
    store: MemoryStore, target: str, verb: str,
) -> tuple["LockTriggerProposal | None", int]:
    """Find a unique pending trigger proposal for ``target``."""
    matches = store.find_pending_trigger_proposals(target)
    if not matches:
        print(
            f"aelf lock --{verb}: no pending trigger proposal matching "
            f"{target!r}. Run `aelf lock --proposals` to list them.",
            file=sys.stderr,
        )
        return None, 1
    exact_id = [p for p in matches if p.id == target]
    if exact_id:
        return exact_id[0], 0
    # Ambiguous id prefix across distinct targets/statements.
    prefix_matches = [p for p in matches if p.id.startswith(target)]
    if len(prefix_matches) > 1:
        print(
            f"aelf lock --{verb}: ambiguous proposal id prefix {target!r}: "
            f"{len(prefix_matches)} pending proposals start with it",
            file=sys.stderr,
        )
        return None, 1
    # Multiple proposals for the same belief_id or exact statement -> latest.
    return matches[0], 0


_PROPOSAL_NON_LOCK_REJECTED_FLAGS: Final[tuple[tuple[str, str], ...]] = (
    ("lock_tier", "--reference/--frozen"),
    ("lock_for", "--for"),
    ("lock_until", "--until"),
    ("doc_uri", "--doc"),
    ("category", "--category"),
)


@dataclasses.dataclass(frozen=True)
class _LockRequest:
    user_scope: bool
    raw_statement: str
    parsed_project_json: str | None
    clear_project: bool
    parsed_trigger_json: str | None
    clear_trigger: bool
    proposed_trigger_json: str | None
    approve_trigger: bool
    reject_trigger: bool
    now_dt: datetime
    window_given: bool
    expires_at: str | None


def _parse_lock_triggers_or_error(raw: object) -> tuple[bool, str | None]:
    """Parse `--trigger` / `--propose-trigger` list, printing errors to stderr."""
    from aelfrice.lock_triggers import LockTriggerError, parse_trigger_specs

    if not isinstance(raw, list):
        return True, None
    specs = [str(s) for s in cast("list[object]", raw)]
    try:
        return True, parse_trigger_specs(specs).to_json()
    except LockTriggerError as exc:
        print(f"aelf lock: {exc}", file=sys.stderr)
        return False, None


def _validate_lock_scope_flags(
    args: argparse.Namespace,
    user_scope: bool,
    lock_projects_raw: object,
    clear_project: bool,
) -> bool:
    """Validate `--user`, `--project`, and `--clear-project` combinations."""
    if not user_scope:
        if lock_projects_raw is not None:
            print("aelf lock: --project requires --user (#1959).", file=sys.stderr)
            return False
        if clear_project:
            print(
                "aelf lock: --clear-project requires --user (#1959).",
                file=sys.stderr,
            )
            return False
        return True
    for attr, flag, why in _USER_SCOPE_REJECTED_LOCK_FLAGS:
        if getattr(args, attr, None):
            print(
                f"aelf lock: {flag} cannot be used with --user: {why}.",
                file=sys.stderr,
            )
            return False
    if _user_store_is_repo_store():
        print(_user_scope_conflict_message("lock"), file=sys.stderr)
        return False
    return True


def _parse_lock_request(
    args: argparse.Namespace, raw_statement: str,
) -> _LockRequest | int:
    """Validate flags, specs, and expiry window for `aelf lock` before opening the store."""
    from aelfrice.lock_expiry import LockExpiryError, parse_for, parse_until
    from aelfrice.lock_project import LockProjectFilterError, parse_project_filters

    user_scope = bool(getattr(args, "user_scope", False))
    propose_specs_raw: object = getattr(args, "propose_triggers", None)
    reject_trigger = bool(getattr(args, "reject_trigger", False))
    if propose_specs_raw is not None or reject_trigger:
        verb = "--propose-trigger" if propose_specs_raw is not None else "--reject-trigger"
        for attr, flag in _PROPOSAL_NON_LOCK_REJECTED_FLAGS:
            if getattr(args, attr, None):
                print(
                    f"aelf lock: {flag} cannot be used with {verb}.",
                    file=sys.stderr,
                )
                return 1

    # #1681: refuse a flag the user scope cannot honour BEFORE anything is
    # resolved or opened, so a rejected command writes nothing.
    lock_projects_raw: object = getattr(args, "lock_projects", None)
    clear_project = bool(getattr(args, "clear_project", False))
    if not _validate_lock_scope_flags(
        args, user_scope, lock_projects_raw, clear_project,
    ):
        return 1

    parsed_project_json: str | None = None
    if isinstance(lock_projects_raw, list):
        proj_specs = [str(s) for s in cast("list[object]", lock_projects_raw)]
        try:
            parsed_project_json = parse_project_filters(proj_specs).to_json()
        except LockProjectFilterError as exc:
            print(f"aelf lock: {exc}", file=sys.stderr)
            return 1

    # #2043 (IB-29): parse and validate trigger specs BEFORE opening the store.
    ok_trig, parsed_trigger_json = _parse_lock_triggers_or_error(
        getattr(args, "triggers", None),
    )
    if not ok_trig:
        return 1
    ok_prop, proposed_trigger_json = _parse_lock_triggers_or_error(propose_specs_raw)
    if not ok_prop:
        return 1

    # #1443: ONE read of the clock, shared by the window resolution here
    # and by the `locked_at` stamped below, so that
    # `lock_expires_at == parse_for(spec, now=locked_at)` holds exactly.
    lock_for_obj: object = getattr(args, "lock_for", None)
    lock_until_obj: object = getattr(args, "lock_until", None)
    lock_for = lock_for_obj if isinstance(lock_for_obj, str) else None
    lock_until = lock_until_obj if isinstance(lock_until_obj, str) else None
    window_given = lock_for is not None or lock_until is not None
    read_at = datetime.now(timezone.utc)
    now_dt = read_at.replace(microsecond=0)
    expires_at: str | None = None
    if window_given:
        try:
            expires_at = (
                parse_for(lock_for, now=now_dt)
                if lock_for is not None
                else parse_until(lock_until, now=read_at)
            )
        except LockExpiryError as exc:
            print(f"aelf lock: {exc}", file=sys.stderr)
            return 1

    return _LockRequest(
        user_scope=user_scope,
        raw_statement=raw_statement,
        parsed_project_json=parsed_project_json,
        clear_project=clear_project,
        parsed_trigger_json=parsed_trigger_json,
        clear_trigger=bool(getattr(args, "clear_trigger", False)),
        proposed_trigger_json=proposed_trigger_json,
        approve_trigger=bool(getattr(args, "approve_trigger", False)),
        reject_trigger=reject_trigger,
        now_dt=now_dt,
        window_given=window_given,
        expires_at=expires_at,
    )


def _handle_lock_proposal_only_action(
    store: MemoryStore,
    req: _LockRequest,
    sid: str | None,
    now: str,
    out: object,
) -> int | None:
    """Handle `--propose-trigger` or `--reject-trigger` without creating a lock."""
    from aelfrice.lock_triggers import format_trigger
    from aelfrice.models import TRIGGER_PROPOSAL_REJECTED

    if req.proposed_trigger_json is not None:
        existing = store.get_belief(req.raw_statement)
        if existing is None:
            import hashlib as _hashlib

            existing = store.get_belief_by_content_hash(
                _hashlib.sha256(req.raw_statement.encode("utf-8")).hexdigest()
            )
        prop_statement = existing.content if existing is not None else req.raw_statement
        prop_belief_id = existing.id if existing is not None else None
        prop = store.create_trigger_proposal(
            statement=prop_statement,
            trigger_json=req.proposed_trigger_json,
            belief_id=prop_belief_id,
            proposed_by="agent",
            session_id=sid,
            created_at=now,
        )
        print(f"proposed trigger: {prop.id}", file=out)  # type: ignore[arg-type]
        if prop.belief_id is not None:
            print(f"  belief: {prop.belief_id}", file=out)  # type: ignore[arg-type]
        print(f"  statement: {prop.statement}", file=out)  # type: ignore[arg-type]
        print(f"  trigger: {format_trigger(prop.trigger_json)}", file=out)  # type: ignore[arg-type]
        print(
            f"  status: pending user approval (run `aelf lock --approve-trigger {prop.id}`)",
            file=out,  # type: ignore[arg-type]
        )
        return 0
    if req.reject_trigger:
        prop, rc = _resolve_proposal_target(store, req.raw_statement, "reject-trigger")
        if prop is None:
            return rc
        store.resolve_trigger_proposal(
            prop.id, status=TRIGGER_PROPOSAL_REJECTED, resolved_at=now,
        )
        print(f"rejected trigger proposal: {prop.id}", file=out)  # type: ignore[arg-type]
        return 0
    return None


def _promote_and_lock_resolved(
    store: MemoryStore,
    actual_id: str,
    statement_to_lock: str,
    now: str,
    user_scope: bool,
) -> tuple[Belief | None, list[str]]:
    """Promote phantom lock matches, upgrade `actual_id` to user lock, and verify."""
    from aelfrice.promotion import (
        SOURCE_PROMOTE_PHANTOM_LOCK_MATCH,
        find_phantom_lock_matches,
        promote,
    )

    messages: list[str] = []
    promoted_ids: list[str] = []
    for phantom_id in find_phantom_lock_matches(store, statement_to_lock):
        promote(
            store, phantom_id,
            source_label=SOURCE_PROMOTE_PHANTOM_LOCK_MATCH,
            now=now,
        )
        promoted_ids.append(str(phantom_id))
        messages.append(f"promoted phantom: {phantom_id}")

    resolved = store.get_belief(actual_id, include_retired=True)
    if resolved is not None and (
        resolved.lock_level != LOCK_USER
        or (user_scope and resolved.scope != BELIEF_SCOPE_USER)
    ):
        if resolved.lock_level != LOCK_USER:
            resolved.lock_level = LOCK_USER
            resolved.locked_at = now
            # Do not overwrite a promotion (ORIGIN_USER_VALIDATED > ORIGIN_USER_STATED).
            if resolved.origin != ORIGIN_USER_VALIDATED:
                resolved.origin = ORIGIN_USER_STATED
        if user_scope:
            resolved.scope = BELIEF_SCOPE_USER
        store.update_belief(resolved)

    # #1620: never report a lock that did not happen, checked against
    # the same predicate `aelf locked` uses (`valid_to IS NULL`).
    verified = store.get_belief(actual_id)
    if verified is None or verified.lock_level != LOCK_USER:
        print(f"aelf lock: FAILED — {actual_id} is not locked.", file=sys.stderr)
        if promoted_ids:
            print(
                f"  {len(promoted_ids)} phantom(s) were promoted: "
                f"{', '.join(promoted_ids)}",
                file=sys.stderr,
            )
        print(
            "  Nothing was added to the locked set. Confirm with "
            "`aelf locked` — this statement is NOT in it.",
            file=sys.stderr,
        )
        return None, messages
    return verified, messages


def _apply_lock_metadata_in_txn(
    store: MemoryStore,
    actual_id: str,
    req: _LockRequest,
    parsed_trigger_json: str | None,
    desired_tier: str | None,
) -> tuple[list[str], str | None]:
    """Update lock tier, expiry window, trigger, and project filter inside the txn."""
    from aelfrice.lock_project import format_project_filter
    from aelfrice.lock_triggers import format_trigger

    messages: list[str] = []
    meta_belief = store.get_belief(actual_id, include_retired=True)
    effective_lock_project: str | None = (
        getattr(meta_belief, "lock_project", None)
        if meta_belief is not None
        else None
    )
    if meta_belief is None:
        return messages, effective_lock_project

    meta_dirty = False
    if desired_tier is not None and meta_belief.lock_tier != desired_tier:
        meta_belief.lock_tier = desired_tier
        meta_dirty = True
        messages.append(f"  tier: {desired_tier}")
    if req.window_given:
        if meta_belief.lock_expires_at != req.expires_at:
            meta_belief.lock_expires_at = req.expires_at
            meta_dirty = True
        messages.append(
            "  window: permanent (no expiry)"
            if req.expires_at is None
            else f"  window: expires {req.expires_at}"
        )
    elif meta_belief.lock_expires_at is not None and not req.approve_trigger:
        meta_belief.lock_expires_at = None
        meta_dirty = True
        messages.append(
            "  window: expiry cleared — this lock is now permanent "
            "(re-lock with --for to time-box it again)"
        )
    if parsed_trigger_json is not None or req.clear_trigger:
        new_trigger = None if req.clear_trigger else parsed_trigger_json
        if meta_belief.lock_trigger != new_trigger:
            meta_belief.lock_trigger = new_trigger
            meta_dirty = True
        messages.append(
            "  trigger: cleared (always active)"
            if new_trigger is None
            else f"  trigger: {format_trigger(new_trigger)}"
        )
    if req.parsed_project_json is not None or req.clear_project:
        new_project = None if req.clear_project else req.parsed_project_json
        if meta_belief.lock_project != new_project:
            meta_belief.lock_project = new_project
            meta_dirty = True
        effective_lock_project = new_project
        messages.append(
            "  project: cleared (global)"
            if new_project is None
            else f"  project: {format_project_filter(new_project)}"
        )
    elif req.user_scope and effective_lock_project:
        messages.append(
            f"  project: {format_project_filter(effective_lock_project)}"
        )
    if meta_dirty:
        store.update_belief(meta_belief)
    if req.user_scope:
        where_note = (
            "matching repositories" if effective_lock_project
            else "every repository"
        )
        messages.append(
            f"  note: user locks are injected in {where_note}; where "
            "a repository lock says nearly the same thing, the "
            "repository copy is injected instead (#1681)."
        )
    return messages, effective_lock_project


@dataclasses.dataclass(frozen=True)
class _PostLockOutcome:
    actual_id: str
    statement_to_lock: str
    verified_content: str
    user_scope: bool
    feed_kind: str
    effective_lock_project: str | None


def _emit_post_lock_actions(
    store: MemoryStore,
    args: argparse.Namespace,
    outcome: _PostLockOutcome,
    out: object,
) -> None:
    """Log feed event, warn on near-duplicate/cross-scope locks, link doc & categories."""
    feed_scope: dict[str, object] = {"scope": "user"} if outcome.user_scope else {}
    feed_db_dir: Path | None = None
    if outcome.user_scope:
        from aelfrice import feed_log

        if not feed_log.feed_path().parent.is_dir():
            feed_db_dir = user_db_path().parent
    _feed_log_event(
        "belief.locked",
        outcome.actual_id,
        args,
        db_dir=feed_db_dir,
        kind=outcome.feed_kind,
        **feed_scope,
    )

    from aelfrice.dedup import find_near_duplicate_locks
    near_dups = find_near_duplicate_locks(
        store, outcome.statement_to_lock, exclude_id=outcome.actual_id,
    )
    if near_dups:
        shown = ", ".join(p.belief_a_id for p in near_dups[:3])
        more = f" (+{len(near_dups) - 3} more)" if len(near_dups) > 3 else ""
        fix = (
            "`aelf unlock --user`" if outcome.user_scope
            else "`aelf unlock`/`aelf delete`"
        )
        print(  # type: ignore[arg-type]
            f"  warning: near-duplicate of {len(near_dups)} existing "
            f"lock(s): {shown}{more} — consider {fix} "
            f"the redundant one(s) to bound lock injection "
            f"(#1016).",
            file=out,
        )
    _warn_other_scope_copies(
        outcome.actual_id,
        outcome.verified_content,
        user_scope=outcome.user_scope,
        out=out,
        lock_project=outcome.effective_lock_project,
    )

    doc_uri = getattr(args, "doc_uri", None)
    if doc_uri:
        link_belief_to_document(
            store, outcome.actual_id, doc_uri, anchor_type=ANCHOR_MANUAL,
        )

    cat_names: list[str] = getattr(args, "category", None) or []
    for cat_name in cat_names:
        try:
            store.assign_belief_to_category(outcome.actual_id, cat_name)
            print(f"  category: {cat_name}", file=out)  # type: ignore[arg-type]
        except ValueError as exc:
            print(f"  category: skipped {cat_name!r} ({exc})", file=out)  # type: ignore[arg-type]


def _lock_entry_dispatch(args: argparse.Namespace, out: object) -> str | int:
    """Handle early lock sub-modes (--proposals, missing statement, --promote-user)."""
    user_scope = bool(getattr(args, "user_scope", False))
    if bool(getattr(args, "list_proposals", False)):
        for attr, flag in _PROPOSAL_NON_LOCK_REJECTED_FLAGS:
            if getattr(args, attr, None):
                print(
                    f"aelf lock: {flag} cannot be used with --proposals.",
                    file=sys.stderr,
                )
                return 1
        return _list_trigger_proposals_cmd(user_scope=user_scope, out=out)

    if bool(getattr(args, "suggest_triggers", False)):
        if getattr(args, "statement", None):
            print(
                "aelf lock: --suggest-triggers does not take a statement.",
                file=sys.stderr,
            )
            return 1
        for attr, flag in (
            *_PROPOSAL_NON_LOCK_REJECTED_FLAGS,
            ("lock_projects", "--project"),
            ("clear_project", "--clear-project"),
            ("promote_user", "--promote-user"),
        ):
            if getattr(args, attr, None):
                print(
                    f"aelf lock: {flag} cannot be used with --suggest-triggers.",
                    file=sys.stderr,
                )
                return 1
        return _suggest_triggers_cmd(user_scope=user_scope, out=out)

    raw_statement: object = getattr(args, "statement", None)
    if not isinstance(raw_statement, str) or not raw_statement:
        print(
            "aelf lock: statement (or id with --promote-user, "
            "--approve-trigger, or --reject-trigger) is required.",
            file=sys.stderr,
        )
        return 2

    if getattr(args, "promote_user", False):
        return _cmd_lock_promote_user(args, out)
    return raw_statement


def _lock_outcome_messages(
    actual_id: str,
    lock_bid: str,
    pre_existing_at_lock_id: bool,
    ids_before: set[str],
    user_scope: bool,
) -> tuple[list[str], str]:
    """Format the primary lock status lines and feed kind."""
    messages: list[str] = []
    if pre_existing_at_lock_id and actual_id == lock_bid:
        messages.append(f"upgraded existing belief to lock: {actual_id}")
        feed_kind = "upgrade"
    elif actual_id in ids_before:
        messages.append(f"locked: {actual_id} (corroborated existing)")
        feed_kind = "corroborated"
    else:
        messages.append(f"locked: {actual_id}")
        feed_kind = "new"
    if user_scope:
        messages.append(f"  scope: user ({user_db_path()})")
    return messages, feed_kind


def _approve_existing_lock_suggestion(
    store: MemoryStore,
    approved_proposal: Any,
    req: _LockRequest,
    args: argparse.Namespace,
    now: str,
    out: object,
) -> int:
    """Atomically apply an auto-suggested trigger to an existing active lock."""
    from aelfrice.models import TRIGGER_PROPOSAL_APPROVED

    class _Abort(Exception):
        pass

    messages_out: list[str] = []
    try:
        with store.transaction(immediate=True):
            target = store.get_belief(approved_proposal.belief_id)
            if target is None or target.lock_level != LOCK_USER:
                print(
                    f"aelf lock --approve-trigger: belief "
                    f"{approved_proposal.belief_id} is no longer locked.",
                    file=sys.stderr,
                )
                raise _Abort
            actual_id = target.id
            messages_out.append(f"updated lock trigger: {actual_id}")
            if req.user_scope:
                messages_out.append(f"  scope: user ({user_db_path()})")
            meta_msgs, _ = _apply_lock_metadata_in_txn(
                store,
                actual_id,
                req,
                approved_proposal.trigger_json,
                getattr(args, "lock_tier", None),
            )
            messages_out.extend(meta_msgs)
            resolved = store.resolve_trigger_proposal(
                approved_proposal.id,
                status=TRIGGER_PROPOSAL_APPROVED,
                resolved_at=now,
                belief_id=actual_id,
            )
            if not resolved:
                print(
                    f"aelf lock --approve-trigger: proposal "
                    f"{approved_proposal.id} is no longer pending.",
                    file=sys.stderr,
                )
                raise _Abort
            messages_out.append(f"  approved proposal: {approved_proposal.id}")
    except _Abort:
        return 1
    for msg in messages_out:
        print(msg, file=out)  # type: ignore[arg-type]
    return 0


def _resolve_lock_request(args: argparse.Namespace, out: object) -> _LockRequest | int:
    """Dispatch early lock modes and parse/validate the remaining lock request."""
    entry_res = _lock_entry_dispatch(args, out)
    if isinstance(entry_res, int):
        return entry_res
    return _parse_lock_request(args, entry_res)


def _cmd_lock(args: argparse.Namespace, out: object) -> int:
    from aelfrice.models import TRIGGER_PROPOSAL_APPROVED

    parsed_req = _resolve_lock_request(args, out)
    if isinstance(parsed_req, int):
        return parsed_req
    req = parsed_req

    store = _open_lock_store(req.user_scope)
    if store is None:
        return 1
    if req.user_scope and _user_store_is_repo_store():
        store.close()
        print(_user_scope_conflict_message("lock"), file=sys.stderr)
        return 1
    try:
        now = _utc_now_iso(req.now_dt)
        sid = resolve_session_id(
            getattr(args, "session_id", None),
            surface_name="aelf lock",
        )
        prop_rc = _handle_lock_proposal_only_action(store, req, sid, now, out)
        if prop_rc is not None:
            return prop_rc

        approved_proposal: Any = None
        statement_to_lock: str = req.raw_statement
        parsed_trigger_json = req.parsed_trigger_json
        if req.approve_trigger:
            approved_proposal, rc = _resolve_proposal_target(
                store, req.raw_statement, "approve-trigger",
            )
            if approved_proposal is None:
                return rc
            if (
                approved_proposal.belief_id is not None
                and approved_proposal.proposed_by in ("cli", "stop_hook")
            ):
                return _approve_existing_lock_suggestion(
                    store, approved_proposal, req, args, now, out,
                )
            statement_to_lock = approved_proposal.statement
            parsed_trigger_json = approved_proposal.trigger_json

        derived = derive(DerivationInput(
            raw_text=statement_to_lock,
            source_kind=INGEST_SOURCE_CLI_REMEMBER,
            ts=now,
            session_id=sid,
        ))
        assert derived.belief is not None
        lock_bid = derived.belief.id

        class _LockTxnAbort(Exception):
            pass

        messages_out: list[str] = []
        actual_id: str = lock_bid
        verified: Belief | None = None
        feed_kind = "new"
        effective_lock_project: str | None = None
        try:
            with store.transaction(immediate=True):
                pre_existing_at_lock_id = (
                    store.get_belief(lock_bid, include_retired=True) is not None
                )
                ids_before: set[str] = set(store.list_belief_ids())
                log_id = _record_lock_ingest(store, statement_to_lock, sid, now)
                run_worker(store)
                entry = store.get_ingest_log_entry(log_id)
                derived_ids = (
                    entry.get("derived_belief_ids") if entry is not None else None
                )
                if not isinstance(derived_ids, list) or not derived_ids:
                    print("aelf lock: derivation produced no belief", file=out)  # type: ignore[arg-type]
                    raise _LockTxnAbort
                actual_id = str(derived_ids[0])
                verified, promo_msgs = _promote_and_lock_resolved(
                    store, actual_id, statement_to_lock, now, req.user_scope,
                )
                messages_out.extend(promo_msgs)
                if verified is None:
                    raise _LockTxnAbort

                outcome_msgs, feed_kind = _lock_outcome_messages(
                    actual_id, lock_bid, pre_existing_at_lock_id,
                    ids_before, req.user_scope,
                )
                messages_out.extend(outcome_msgs)

                meta_msgs, effective_lock_project = _apply_lock_metadata_in_txn(
                    store,
                    actual_id,
                    req,
                    parsed_trigger_json,
                    getattr(args, "lock_tier", None),
                )
                messages_out.extend(meta_msgs)

                if approved_proposal is not None:
                    resolved = store.resolve_trigger_proposal(
                        approved_proposal.id,
                        status=TRIGGER_PROPOSAL_APPROVED,
                        resolved_at=now,
                        belief_id=actual_id,
                    )
                    if not resolved:
                        print(
                            f"aelf lock --approve-trigger: proposal "
                            f"{approved_proposal.id} is no longer pending.",
                            file=sys.stderr,
                        )
                        raise _LockTxnAbort
                    messages_out.append(f"  approved proposal: {approved_proposal.id}")
        except _LockTxnAbort:
            return 1

        for msg in messages_out:
            print(msg, file=out)  # type: ignore[arg-type]
        _emit_post_lock_actions(
            store,
            args,
            _PostLockOutcome(
                actual_id=actual_id,
                statement_to_lock=statement_to_lock,
                verified_content=verified.content,
                user_scope=req.user_scope,
                feed_kind=feed_kind,
                effective_lock_project=effective_lock_project,
            ),
            out,
        )
    finally:
        store.close()
    return 0


def _list_user_locks() -> list[Belief]:
    """Locks in the user-scope store, or [] when it was never written.

    Never creates the store (#1681). Treated as absent when
    `AELFRICE_USER_DB` names the repository store, so one file's locks
    are not listed twice. A user store that cannot be opened or read
    prints one warning and lists nothing, so the repository locks are
    still listed.
    """
    import sqlite3

    if _user_store_is_repo_store():
        return []
    try:
        store = open_user_store_if_present()
        if store is None:
            return []
        try:
            return store.list_locked_beliefs()
        finally:
            store.close()
    except (sqlite3.Error, OSError, ReadOnlyStoreUnavailable) as exc:
        print(
            f"aelf locked: cannot read the user lock store at "
            f"{user_db_path()}: {exc}; listing repository locks only.",
            file=sys.stderr,
        )
        return []


def _report_pending_trigger_proposals(
    *, user_only: bool, repo_pending: int,
) -> None:
    """Emit concise stderr reminders when lock-trigger proposals await approval."""
    if not user_only and repo_pending > 0:
        print(
            f"note: {repo_pending} pending lock trigger proposal(s) — "
            "run `aelf lock --proposals` to review.",
            file=sys.stderr,
        )
    if _user_store_is_repo_store():
        return
    try:
        user_store = open_user_store_if_present()
    except Exception:
        return
    if user_store is None:
        return
    try:
        user_pending = user_store.count_pending_trigger_proposals()
    except Exception:
        user_pending = 0
    finally:
        user_store.close()
    if user_pending > 0:
        print(
            f"note: {user_pending} pending user lock trigger proposal(s) — "
            "run `aelf lock --user --proposals` to review.",
            file=sys.stderr,
        )


def _cmd_locked(args: argparse.Namespace, out: object) -> int:
    from aelfrice.lock_expiry import format_remaining
    from aelfrice.lock_project import (
        LockProjectFilter as _LockProjectFilter,
        format_project_filter,
        project_matches,
    )

    user_only = bool(getattr(args, "user_scope", False))
    repo_pending = 0
    if user_only:
        locked: list[Belief] = []
    else:
        store = _open_store_for_report("locked")
        try:
            locked = store.list_locked_beliefs()
            repo_pending = store.count_pending_trigger_proposals()
        finally:
            store.close()
    # #1681: both scopes, repository locks first, then user locks, each
    # in the store's own order (`locked_at` DESC, then id). The order is
    # fixed so two runs over the same stores print the same listing.
    scoped: list[tuple[str, Belief]] = [("repo", b) for b in locked]
    user_locked = _list_user_locks()
    scoped += [("user", b) for b in user_locked]
    # #1947: one statement locked in both scopes, by id or by identical
    # text (a lock that corroborated an ingested belief keeps that belief's
    # id). The L0 merge drops both kinds of user copy, so this repository
    # injects the repository copy and unlocking either copy alone leaves
    # the statement locked. Identical text is one dict lookup per lock;
    # the merge's near-duplicate test over every pair is left to
    # `aelf doctor`, which lists those.
    repo_db = str(db_path()) if locked else None
    matching_user = [
        u for u in user_locked
        if repo_db is not None and project_matches(
            getattr(u, "lock_project", None), repo_db_path=repo_db,
        )
    ]
    user_ids = {u.id for u in matching_user}
    user_by_text: dict[str, list[str]] = {}
    for u in matching_user:
        user_by_text.setdefault(u.content, []).append(u.id)
    both_pairs: list[tuple[str, str]] = []
    for r in locked:
        same = ([r.id] if r.id in user_ids else []) + user_by_text.get(
            r.content, [],
        )
        both_pairs += [(r.id, uid) for uid in dict.fromkeys(same)]
    in_both = {("repo", rid) for rid, _ in both_pairs} | {
        ("user", uid) for _, uid in both_pairs
    }
    if getattr(args, "json", False):
        import json as _json
        from aelfrice.lock_triggers import LockTrigger as _LockTrigger

        def _trigger_dict(raw: object) -> dict[str, list[str]] | None:
            parsed = _LockTrigger.from_json(raw if isinstance(raw, str) else None)
            if parsed is None:
                return None
            return {
                "keywords": list(parsed.keywords),
                "actions": list(parsed.actions),
            }

        def _project_list(raw: object) -> list[str] | None:
            parsed = _LockProjectFilter.from_json(
                raw if isinstance(raw, str) else None,
            )
            return list(parsed.patterns) if parsed is not None else None

        rows: list[dict[str, object]] = [
            {
                "id": b.id,
                "scope": scope,
                "content": b.content,
                "lock_tier": getattr(b, "lock_tier", "frozen"),
                "locked_at": b.locked_at,
                "lock_expires_at": getattr(b, "lock_expires_at", None),
                "lock_trigger": _trigger_dict(b.lock_trigger),
                "lock_project": _project_list(getattr(b, "lock_project", None)),
                "in_both_scopes": (scope, b.id) in in_both,
            }
            for scope, b in scoped
        ]
        print(_json.dumps(rows, indent=2), file=out)  # type: ignore[arg-type]
        return 0
    if not scoped:
        print("no locked beliefs", file=out)  # type: ignore[arg-type]
        _report_pending_trigger_proposals(
            user_only=user_only, repo_pending=repo_pending,
        )
        return 0
    from aelfrice.lock_triggers import format_trigger

    now = datetime.now(timezone.utc)
    for scope, b in scoped:
        # #1016-B: annotate the bounded 'reference' tier; 'frozen' (the
        # default, always-verbatim tier) is left unmarked to keep the
        # common-case listing clean.
        marker = (
            " [reference]"
            if getattr(b, "lock_tier", "frozen") == "reference"
            else ""
        )
        # #1314: the remaining-window column. Always present, so the
        # windows are scannable down the listing rather than hiding among
        # variable-length content. `expired` is not a value it can take —
        # the open-time sweep has already flipped anything due, so every
        # belief in this listing is still inside its window.
        window = format_remaining(
            getattr(b, "lock_expires_at", None), now=now,
        )
        # #1681: a user lock is tagged; a repository lock prints as it
        # always has, so existing readers of this listing see no change.
        tag = " [user]" if scope == "user" else ""
        if (scope, b.id) in in_both:
            tag += " [also locked in the other scope]"
        proj_text = format_project_filter(getattr(b, "lock_project", None))
        proj_tag = f" [project: {proj_text}]" if proj_text else ""
        trig_text = format_trigger(getattr(b, "lock_trigger", None))
        trig_tag = f" [trigger: {trig_text}]" if trig_text else ""
        print(f"{b.id}{tag}{marker}{proj_tag}{trig_tag} [{window}]: {b.content}", file=out)  # type: ignore[arg-type]
    for rid, uid in both_pairs:
        which = (
            f"{rid} is locked in both scopes" if rid == uid
            else f"the repository lock {rid} and the user lock {uid} are one "
            f"statement"
        )
        print(
            f"note: {which}, and this repository injects the repository "
            f"copy. To drop the lock, run `aelf unlock {rid}` and "
            f"`aelf unlock --user {uid}`.",
            file=sys.stderr,
        )
    _report_pending_trigger_proposals(
        user_only=user_only, repo_pending=repo_pending,
    )
    return 0


def _category_lock_choices() -> frozenset[str]:
    """The valid `--lock` values for `aelf category add`, sourced from the
    category module so the CLI and the module never drift."""
    from aelfrice.category import DEFAULT_LOCK_VALUES

    return DEFAULT_LOCK_VALUES


def _trigger_from_args(args: argparse.Namespace) -> "Any":
    """Build a `CategoryTrigger` from the repeatable --keyword/--tool-glob/
    --file-glob flags shared by `category add` and `category set-trigger`."""
    from aelfrice.category import CategoryTrigger

    return CategoryTrigger(
        keywords=tuple(cast("list[str] | None", args.keyword) or ()),
        tool_globs=tuple(cast("list[str] | None", args.tool_glob) or ()),
        file_globs=tuple(cast("list[str] | None", args.file_glob) or ()),
    )


def _category_init(store: MemoryStore, _args: argparse.Namespace, w: Any) -> int:
    from aelfrice import category as catmod

    for seed in catmod.SEED_CATEGORIES:
        if store.get_category(seed.name) is not None:
            print(f"category: {seed.name} (exists, skipped)", file=w)
            continue
        store.upsert_category(
            name=seed.name,
            always_on=seed.always_on,
            trigger_json=seed.trigger.to_json(),
            default_lock=seed.default_lock,
        )
        flag = "always-on" if seed.always_on else "keyword"
        print(f"category: {seed.name} ({flag})", file=w)
    print(
        "seeded starter categories (existing ones left untouched). "
        "Enable injection with AELFRICE_BELIEF_CATEGORIES=1 or "
        "[belief_categories] enabled=true in .aelfrice.toml.",
        file=w,
    )
    return 0


def _category_list(store: MemoryStore, _args: argparse.Namespace, w: Any) -> int:
    cats = store.list_categories()
    if not cats:
        print(
            "(no categories — run `aelf category init` to seed the "
            "starter set)",
            file=w,
        )
        return 0
    for cat in cats:
        if cat.always_on:
            trig_desc = "always-on"
        else:
            kw = ", ".join(cat.trigger.keywords) or "(no keywords)"
            trig_desc = f"keywords: {kw}"
        n = len(store.get_beliefs_for_category(cat.name))
        print(
            f"{cat.name}\t[{trig_desc}]\tlock={cat.default_lock}\t"
            f"members={n}",
            file=w,
        )
    return 0


def _category_show(store: MemoryStore, args: argparse.Namespace, w: Any) -> int:
    cat = store.get_category(cast("str", args.name))
    if cat is None:
        print(f"aelf category: no such category: {args.name}", file=w)
        return 1
    print(f"name: {cat.name}", file=w)
    print(f"always_on: {cat.always_on}", file=w)
    print(f"default_lock: {cat.default_lock}", file=w)
    print(f"keywords: {', '.join(cat.trigger.keywords) or '(none)'}", file=w)
    print(
        f"tool_globs: {', '.join(cat.trigger.tool_globs) or '(none)'}",
        file=w,
    )
    print(
        f"file_globs: {', '.join(cat.trigger.file_globs) or '(none)'}",
        file=w,
    )
    members = store.get_beliefs_for_category(cat.name)
    print(f"members: {len(members)}", file=w)
    for belief in members:
        snippet = belief.content[:70].replace("\n", " ")
        print(f"  {belief.id}  {snippet}", file=w)
    return 0


def _category_set_trigger(
    store: MemoryStore, args: argparse.Namespace, w: Any,
) -> int:
    name = cast("str", args.name)
    # Base the outcome on the UPDATE's row count, not a separate
    # pre-check — that avoids a TOCTOU where the category is
    # deleted between the existence check and the write.
    if store.set_category_trigger(name, _trigger_from_args(args).to_json()):
        print(f"category: {name} trigger updated", file=w)
        return 0
    print(f"aelf category: no such category: {name}", file=w)
    return 1


def _category_assign(store: MemoryStore, args: argparse.Namespace, w: Any) -> int:
    bid = cast("str", args.belief_id)
    name = cast("str", args.name)
    try:
        store.assign_belief_to_category(bid, name)
    except ValueError as exc:
        print(f"aelf category: {exc}", file=w)
        return 1
    print(f"assigned {bid} -> {name}", file=w)
    return 0


def _category_unassign(
    store: MemoryStore, args: argparse.Namespace, w: Any,
) -> int:
    bid = cast("str", args.belief_id)
    name = cast("str", args.name)
    if store.unassign_belief_from_category(bid, name):
        print(f"unassigned {bid} -> {name}", file=w)
        return 0
    print(f"aelf category: not a member: {bid} -> {name}", file=w)
    return 1


def _category_delete(store: MemoryStore, args: argparse.Namespace, w: Any) -> int:
    name = cast("str", args.name)
    if store.delete_category(name):
        print(f"deleted category: {name}", file=w)
        return 0
    print(f"aelf category: no such category: {name}", file=w)
    return 1


_CATEGORY_HANDLERS: Final[
    Mapping[str, Callable[[MemoryStore, argparse.Namespace, Any], int]]
] = {
    "init": _category_init,
    "list": _category_list,
    "show": _category_show,
    "set-trigger": _category_set_trigger,
    "assign": _category_assign,
    "unassign": _category_unassign,
    "delete": _category_delete,
}


def _cmd_category(args: argparse.Namespace, out: object) -> int:
    """`aelf category <action>` — manage keyword-triggered belief
    categories (#1126). Dispatches on `args.action`.

    All writes are user-driven; there is no auto-classification. The
    injection lane that consumes these categories is default-off (see
    `aelfrice.category.is_enabled`).
    """
    from aelfrice import category as catmod

    # The handler contract passes `out: object`; cast once to a text sink
    # so the per-print `# type: ignore` noise the legacy handlers carry is
    # unnecessary in this newly-authored function.
    w = cast("Any", out)
    action: str = cast("str", args.action)
    store = (
        _open_store_for_report("category")
        if action in {"list", "show"}
        else _open_store()
    )
    try:
        if action == "add":
            try:
                name = catmod.normalize_name(cast("str", args.name))
                lock = catmod.normalize_default_lock(
                    cast("str | None", args.default_lock)
                )
            except ValueError as exc:
                print(f"aelf category: {exc}", file=w)
                return 1
            trig = _trigger_from_args(args)
            cat = store.upsert_category(
                name=name,
                always_on=bool(args.always_on),
                trigger_json=trig.to_json(),
                default_lock=lock,
            )
            print(f"category: {cat.name}", file=w)
            return 0

        handler = _CATEGORY_HANDLERS.get(action)
        if handler is not None:
            return handler(store, args, w)

        print(f"aelf category: unknown action {action!r}", file=w)
        return 2
    finally:
        store.close()


def _accept_core_gate_in_store(
    store: MemoryStore,
    batch_id: str,
    reply: str,
    classifier_version: str,
    prefix: str,
) -> tuple[Any, dict[int, str], dict[str, tuple[int, int]], set[str]] | None:
    """Validate batch state, parse reply labels, accept batch, and collect run counts."""
    from aelfrice import core_gate
    from aelfrice.store import CoreGateAcceptRefused

    batch = store.get_core_gate_batch(batch_id)
    if batch is None:
        print(f"{prefix}: no core-gate batch {batch_id}.", file=sys.stderr)
        return None
    if batch.accepted_at is not None:
        print(
            f"{prefix}: batch {batch_id} was already accepted at "
            f"{batch.accepted_at}.",
            file=sys.stderr,
        )
        return None
    if batch.classifier_version != classifier_version:
        print(
            f"{prefix}: batch {batch_id} was emitted under "
            f"{batch.classifier_version}, not the current "
            f"{classifier_version}; emit a new batch.",
            file=sys.stderr,
        )
        return None
    try:
        labels = core_gate.parse_labels(
            reply, {item.index for item in batch.items},
        )
    except ValueError as exc:
        print(f"{prefix}: reply refused, nothing written: {exc}", file=sys.stderr)
        return None
    try:
        store.accept_core_gate_batch(
            batch_id,
            labels,
            classifier_version=classifier_version,
            accepted_at=datetime.now(timezone.utc).isoformat(),
        )
    except CoreGateAcceptRefused as exc:
        print(f"{prefix}: {exc}.", file=sys.stderr)
        return None
    run_counts = store.core_gate_run_label_counts(batch_id)
    subset_reruns = store.core_gate_subset_reruns(batch_id)
    return batch, labels, run_counts, subset_reruns


def _report_core_gate_self_check(
    batch_id: str,
    batch_origin: str,
    run_counts: dict[str, tuple[int, int]],
    subset_reruns: set[str],
) -> None:
    """Emit the doctor-run C-share outlier self-check notices on stderr."""
    from aelfrice import core_gate

    if batch_origin != CORE_GATE_ORIGIN_DOCTOR:
        return
    if batch_id in subset_reruns:
        print(
            f"core-gate: self-check skipped: batch {batch_id} re-ran part of "
            "a batch, and a partial re-run is neither checked nor compared.",
            file=sys.stderr,
        )
        return
    shares = {
        bid: c / n for bid, (c, n) in run_counts.items()
        if n > 0 and bid not in subset_reruns
    }
    if len(shares) < core_gate.SELF_CHECK_MIN_BATCHES:
        print(
            f"core-gate: self-check skipped: the emit run of batch "
            f"{batch_id} has {len(shares)} accepted "
            f"{'batch' if len(shares) == 1 else 'batches'}, and the check "
            f"needs at least {core_gate.SELF_CHECK_MIN_BATCHES}. With fewer, "
            "one failed batch can flag the healthy ones too.",
            file=sys.stderr,
        )
        return
    for flagged, share, median in core_gate.c_share_outliers(shares):
        print(
            f"core-gate: self-check: batch {flagged} labeled {share:.2f} "
            f"of its snippets C, against a median of {median:.2f} over "
            f"the other {len(shares) - 1} accepted batches of its emit "
            f"run. A gap over {core_gate.SELF_CHECK_MAX_C_SHARE_GAP} can "
            f"mean the classifier run failed; to re-run it, run "
            f"`aelf doctor core-gate --rerun {flagged}`.",
            file=sys.stderr,
        )


def _cmd_core_gate(args: argparse.Namespace, out: object) -> int:
    """`aelf core-gate accept <batch-id>` (#1638).

    Reads the host model's reply to a core-gate batch prompt from stdin,
    checks it against the batch with `core_gate.parse_labels`, and caches
    the labels under the batch's content hashes. The command refuses an
    unknown batch, a batch already accepted, a batch emitted under another
    classifier version, and any reply that does not label every snippet
    exactly once. A refusal exits 1 and writes nothing: the checks that
    touch the store run again inside the accept transaction.

    After a doctor batch is accepted, the spec's self-check compares the
    share of C labels across the accepted batches of its emit run
    (`core_gate.c_share_outliers`) and names each outlier on stderr. It
    never changes the exit code.
    """
    from aelfrice import core_gate

    w = cast("Any", out)
    batch_id: str = cast("str", args.batch_id)
    prefix = "aelf core-gate accept"
    # Before stdin is read, so an interactive run refuses at once rather
    # than waiting for EOF first (#1719).
    classifier_version = core_gate.CLASSIFIER_VERSION
    if classifier_version is None:
        print(f"{prefix}: {core_gate.CLASSIFIER_UNAVAILABLE}.", file=sys.stderr)
        return 1
    try:
        reply = sys.stdin.read()
    except UnicodeDecodeError:
        print(f"{prefix}: stdin is not valid UTF-8.", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"{prefix}: cannot read stdin: {exc}", file=sys.stderr)
        return 1
    store = _open_store()
    try:
        accepted = _accept_core_gate_in_store(
            store, batch_id, reply, classifier_version, prefix,
        )
        if accepted is None:
            return 1
        batch, labels, run_counts, subset_reruns = accepted
    finally:
        store.close()
    counts = {name: 0 for name in ("A", "B", "C")}
    for label in labels.values():
        counts[label] += 1
    print(
        f"core-gate: accepted batch {batch_id}: {len(labels)} labels "
        f"(A {counts['A']}, B {counts['B']}, C {counts['C']})",
        file=w,
    )
    _report_core_gate_self_check(batch_id, batch.origin, run_counts, subset_reruns)
    return 0


def _cmd_context(args: argparse.Namespace, out: object) -> int:
    """#1081: best-effort recover a belief's source-turn context.

    Read-only. Unions two substrates (turns.jsonl content-join +
    DERIVED_FROM anchor_text) and reports honestly when neither matched.
    Exit 1 only when the belief id does not resolve.
    """
    from aelfrice.belief_context import recover_context

    belief_id: str = args.belief_id
    store = _open_store()
    try:
        result = recover_context(store, belief_id)
    finally:
        store.close()

    if result is None:
        print(f"belief not found: {belief_id}", file=out)  # type: ignore[arg-type]
        return 1

    print(f"belief {result.belief_id}: {result.content}", file=out)  # type: ignore[arg-type]
    print("", file=out)  # type: ignore[arg-type]

    if result.turn_matches:
        extra = result.turn_match_total - len(result.turn_matches)
        suffix = f" (+{extra} more)" if extra > 0 else ""
        print(f"source turn(s){suffix}:", file=out)  # type: ignore[arg-type]
        for text in result.turn_matches:
            print(f"    {text.strip()}", file=out)  # type: ignore[arg-type]
        print("", file=out)  # type: ignore[arg-type]

    if result.anchor_contexts:
        extra = result.anchor_context_total - len(result.anchor_contexts)
        suffix = f" (+{extra} more)" if extra > 0 else ""
        print(f"adjacent context (DERIVED_FROM anchors){suffix}:", file=out)  # type: ignore[arg-type]
        for anchor, _linked in result.anchor_contexts:
            print(f"    {anchor.strip()}", file=out)  # type: ignore[arg-type]
        print("", file=out)  # type: ignore[arg-type]

    if not result.recovered:
        reason = (
            "belief has no session id — likely onboard/scanner origin"
            if not result.has_session
            else "session turns rotated away, or content is not a verbatim "
            "turn substring"
        )
        print(
            f"no source context recoverable ({reason}).",
            file=out,  # type: ignore[arg-type]
        )
    return 0


#: How many candidate ids `aelf show` lists when a prefix is ambiguous.
#: The store is asked for one more than this, so the message can say
#: "more than N" honestly instead of implying the list is the whole set.
_SHOW_AMBIGUITY_LIST: Final[int] = 10


def _find_in_user_store(prefix: str, *, limit: int) -> list[Belief]:
    """Beliefs in the user-scope store whose id starts with `prefix` (#1681).

    [] when the store doesn't exist, which this never creates, or when it
    can't be read, which prints one line to stderr. The database file is
    opened read-only and never written, though SQLite can create its
    `-wal` and `-shm` files beside it.
    """
    import sqlite3

    from aelfrice.user_locks import open_user_store_for_read

    try:
        ustore = open_user_store_for_read()
        if ustore is None:
            return []
        try:
            return ustore.find_beliefs_by_id_prefix(prefix, limit=limit)
        finally:
            ustore.close()
    except (sqlite3.Error, OSError, ReadOnlyStoreUnavailable) as exc:
        print(
            f"aelf: cannot read the user lock store at {user_db_path()}: "
            f"{exc}",
            file=sys.stderr,
        )
        return []


def _resolve_id_across_stores(
    repo_store: MemoryStore, prefix: str, *, limit: int,
) -> list[tuple[str, Belief]]:
    """`(store, belief)` rows an id or id prefix names, in both stores (#1681).

    The repository store comes first, then the user-scope store, which is
    opened read-only and only if it exists. An exact id wins outright
    across both stores, as it does within one: when either store has a
    row whose id equals `prefix`, only exact rows come back, and the same
    statement locked in both scopes gives one row per store. Otherwise
    every row in either store whose id starts with `prefix` comes back, at
    most `limit` per store, so a caller counts candidates over both and
    never resolves a prefix that two stores share.
    """
    rows: list[tuple[str, Belief]] = [
        ("repo", b)
        for b in repo_store.find_beliefs_by_id_prefix(prefix, limit=limit)
    ]
    rows += [("user", b) for b in _find_in_user_store(prefix, limit=limit)]
    exact = [(where, b) for where, b in rows if b.id == prefix]
    return exact if exact else rows


def _store_label(where: str) -> str:
    return f"user ({user_db_path()})" if where == "user" else f"repo ({db_path()})"


def _cmd_show(args: argparse.Namespace, out: object) -> int:
    """Read one belief back by id (#1553).

    Every injected `<belief>` element carries an id, and nothing until
    now turned that id back into the belief's full text: `search` is
    FTS5 over *content*, so an id matches on whatever it happens to
    tokenize into; `graph` is anchored by id but returns neighbours;
    `locked`, `core` and `speculative` are tier listings.

    Addressing, not search. An exact id resolves to itself; a partial id
    resolves only when exactly one belief starts with it, and otherwise
    names the candidates and exits non-zero. It never picks one.

    Retired beliefs are reachable and labelled `status: retired`, because
    the id in an injected block from a week ago may name one.

    The contract is observational — the command changes no belief —
    and the store opens through `open_store_for_read()` (#1416), so a
    store the caller cannot write is still readable. That is all the
    routing buys: the helper attempts the ordinary writable open first
    and falls back to `mode=ro` only on a permission failure, so against
    a writable store this command still pays DDL, migrations, the
    scope-id mint and the expired-lock sweep to print one row. Removing
    that cost is filed as its own issue, over every read-only verb
    rather than this one command.

    #1681: the user-scope lock store is searched too, read-only. Candidates
    are counted across both stores, so a prefix that two stores share is
    ambiguous; an exact id found in both prints both records.
    """
    belief_id: str = args.belief_id
    store = _open_store_for_report("show")
    try:
        # #1681: both stores. An injected user lock lives in the user
        # store, and the same text can also be a repository row with the
        # same id, so neither store is consulted only as a fallback.
        scoped = _resolve_id_across_stores(
            store, belief_id, limit=_SHOW_AMBIGUITY_LIST + 1,
        )
    finally:
        store.close()
    # A `store:` line appears once the user store takes part, on every
    # record; a repository-only answer prints as it always has.
    label_stores = any(where == "user" for where, _ in scoped)
    exact = bool(scoped) and all(b.id == belief_id for _, b in scoped)
    matches = [b for _, b in scoped]

    if not matches:
        print(
            f"aelf show: no belief with id {belief_id!r}", file=sys.stderr,
        )
        return 1
    if len(matches) > 1 and not exact:
        listed = scoped[:_SHOW_AMBIGUITY_LIST]
        count = (
            f"more than {_SHOW_AMBIGUITY_LIST}"
            if len(matches) > _SHOW_AMBIGUITY_LIST
            else str(len(matches))
        )
        print(
            f"aelf show: ambiguous id {belief_id!r}: "
            f"{count} beliefs start with it",
            file=sys.stderr,
        )
        for where, candidate in listed:
            suffix = f" ({where})" if label_stores else ""
            print(f"  {candidate.id}{suffix}", file=sys.stderr)
        print(
            "aelf show: pass more of the id; this command never guesses.",
            file=sys.stderr,
        )
        return 1

    # One record, or one exact record per store (repository first), each
    # separated by a blank line and labelled with its store.
    for i, (where, b) in enumerate(scoped):
        if i:
            print("", file=out)  # type: ignore[arg-type]
        _print_show_record(b, where if label_stores else None, out)
    return 0


def _print_show_record(b: Belief, where: str | None, out: object) -> None:
    """One `aelf show` field block; `where` adds the `store:` line."""
    from aelfrice.scoring import posterior_mean

    print(f"belief: {b.id}", file=out)  # type: ignore[arg-type]
    if where is not None:
        print(f"store: {_store_label(where)}", file=out)  # type: ignore[arg-type]
    print(
        f"status: {'retired' if b.valid_to else 'active'}",
        file=out,  # type: ignore[arg-type]
    )
    print(f"origin: {b.origin}", file=out)  # type: ignore[arg-type]
    print(f"lock: {b.lock_level}", file=out)  # type: ignore[arg-type]
    raw_trigger = getattr(b, "lock_trigger", None)
    if raw_trigger:
        from aelfrice.lock_triggers import format_trigger

        trig_text = format_trigger(raw_trigger)
        if trig_text:
            print(f"trigger: {trig_text}", file=out)  # type: ignore[arg-type]
    raw_project = getattr(b, "lock_project", None)
    if raw_project:
        from aelfrice.lock_project import format_project_filter

        proj_text = format_project_filter(raw_project)
        if proj_text:
            print(f"project: {proj_text}", file=out)  # type: ignore[arg-type]
    print(f"retention: {b.retention_class}", file=out)  # type: ignore[arg-type]
    print(
        f"posterior: {posterior_mean(b.alpha, b.beta):.3f} "
        f"(alpha={b.alpha:g}, beta={b.beta:g})",
        file=out,  # type: ignore[arg-type]
    )
    print(f"created: {b.created_at}", file=out)  # type: ignore[arg-type]
    print(
        f"valid-to: {b.valid_to if b.valid_to else '(none)'}",
        file=out,  # type: ignore[arg-type]
    )
    print(f"scope: {b.scope}", file=out)  # type: ignore[arg-type]
    # Content last, and unindented: it is the one field that can be long
    # or multi-line, so anything printed after it would be ambiguous to
    # read and to parse. Verbatim — `show` exists to undo a truncation.
    print("content:", file=out)  # type: ignore[arg-type]
    print(b.content, file=out)  # type: ignore[arg-type]


def _cmd_stale(args: argparse.Namespace, out: object) -> int:
    """List active beliefs that look stale by age + activity recency (#933, #2058).

    Deterministic threshold-based listing. Conditions:
      * valid_to IS NULL (active beliefs only),
      * created_at is more than --older-than days ago, AND
      * both last_retrieved_at and last_confirmed_at are NULL or more
        than --cold-for days ago (so a ``keep`` verdict from
        ``aelf review --apply`` resets the cold clock).

    No decay model, no relevance score — the user sets the thresholds
    and the SQL returns exactly the rows that match. Per #605, the
    consuming agent (or user) decides what to do with the list.

    Opens through `open_store_for_read()` since #1416. On the read-only
    fallback no expired-lock sweep has run (#1314), so `--locked-only`
    still lists a belief past its `lock_expires_at` there — the same
    staleness `aelf locked` carries on that path.
    """
    from datetime import datetime, timedelta, timezone as _tz

    older_than_days = int(args.older_than)
    cold_for_days = int(args.cold_for)
    locked_only = bool(args.locked_only)
    limit = int(args.limit)
    use_json = bool(args.json)

    now = datetime.now(_tz.utc)
    older_cutoff = (now - timedelta(days=older_than_days)).isoformat()
    cold_cutoff = (now - timedelta(days=cold_for_days)).isoformat()

    sql_parts = [
        "SELECT id, lock_level, content, created_at, last_retrieved_at, last_confirmed_at",
        "FROM beliefs",
        "WHERE valid_to IS NULL",
        "  AND created_at < ?",
        "  AND (last_retrieved_at IS NULL OR last_retrieved_at < ?)",
        "  AND (last_confirmed_at IS NULL OR last_confirmed_at < ?)",
    ]
    params: list[object] = [older_cutoff, cold_cutoff, cold_cutoff]
    if locked_only:
        sql_parts.append("AND lock_level != 'none'")
    # Sort: never-retrieved-or-confirmed (cold infinity) first, then oldest
    # activity (latest of last_retrieved_at / last_confirmed_at), then oldest creation.
    sql_parts.append(
        "ORDER BY (COALESCE(last_retrieved_at, last_confirmed_at) IS NULL) DESC, "
        "MAX(COALESCE(last_retrieved_at, ''), COALESCE(last_confirmed_at, '')) ASC, "
        "created_at ASC"
    )
    sql_parts.append("LIMIT ?")
    params.append(limit)
    sql = " ".join(sql_parts)

    store = _open_store_for_report("stale")
    try:
        rows = list(store._conn.execute(sql, params).fetchall())
    finally:
        store.close()

    def _parse_ts(ts: str | None) -> datetime | None:
        if ts is None:
            return None
        # The store writes `Z`-suffixed ISO strings; fromisoformat on
        # Python <3.11 doesn't accept that, so normalise.
        normalised = ts.rstrip()
        if normalised.endswith("Z"):
            normalised = normalised[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(normalised)
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=_tz.utc)
        return dt

    def _days_since(ts: str | None) -> int | None:
        dt = _parse_ts(ts)
        return None if dt is None else (now - dt).days

    def _cold_days_for_row(row: object) -> int | None:
        dts = [
            dt
            for dt in (
                _parse_ts(row["last_retrieved_at"]),  # type: ignore[index]
                _parse_ts(row["last_confirmed_at"]),  # type: ignore[index]
            )
            if dt is not None
        ]
        if not dts:
            return None
        return (now - max(dts)).days

    if use_json:
        import json as _json
        for r in rows:
            payload = {
                "id": r["id"],
                "age_days": _days_since(r["created_at"]),
                "cold_days": _cold_days_for_row(r),
                "locked": r["lock_level"] != "none",
                "snippet": (r["content"] or "")[:120],
            }
            print(_json.dumps(payload), file=out)  # type: ignore[arg-type]
        return 0

    if not rows:
        print("no stale beliefs", file=out)  # type: ignore[arg-type]
        return 0
    print(  # type: ignore[arg-type]
        f"{'ID':10} {'AGE':>5} {'COLD':>5}  {'LOCKED':6}  SNIPPET",
        file=out,
    )
    for r in rows:
        age = _days_since(r["created_at"])
        age_str = f"{age}d" if age is not None else "?"
        cold = _cold_days_for_row(r)
        cold_str = "∞" if cold is None else f"{cold}d"
        locked_mark = "✓" if r["lock_level"] != "none" else "✗"
        snippet = (r["content"] or "")[:70].replace("\n", " ")
        print(  # type: ignore[arg-type]
            f"{r['id'][:10]:10} {age_str:>5} {cold_str:>5}  {locked_mark:6}  {snippet}",
            file=out,
        )
    return 0


def _filter_feed_rows_since(
    rows: list[dict[str, object]], since: str, out: object,
) -> list[dict[str, object]] | None:
    """Filter feed rows to those at or after `now - parse_since(since)`."""
    from datetime import datetime, timezone as _tz

    from aelfrice.hook_tail import parse_since

    try:
        delta = parse_since(since)
    except ValueError as e:
        print(str(e), file=out)  # type: ignore[arg-type]
        return None
    cutoff = datetime.now(_tz.utc) - delta
    kept: list[dict[str, object]] = []
    for row in rows:
        ts = str(row.get("ts", "")).rstrip()
        if ts.endswith("Z"):
            ts = ts[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(ts)
        except ValueError:
            continue
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=_tz.utc)
        if dt >= cutoff:
            kept.append(row)
    return kept


def _format_feed_row_line(
    row: dict[str, object], *, indent: str = "",
) -> str:
    """Format one feed row into a human-readable line."""
    ts = str(row.get("ts", ""))[:19]  # YYYY-MM-DDTHH:MM:SS
    event = str(row.get("event", "?"))
    bid = row.get("id") or row.get("belief_id") or ""
    snippet = (str(row.get("snippet") or ""))[:60].replace("\n", " ")
    extras = [
        f"{k}={v}"
        for k, v in row.items()
        if k not in {"ts", "event", "id", "belief_id", "snippet"}
    ]
    extra = (" " + " ".join(extras)) if extras else ""
    return f"{indent}{ts}  {event:24}  {str(bid)[:12]:12}  {snippet}{extra}"


def _emit_grouped_feed(
    rows: list[dict[str, object]],
    group_by: str,
    as_json: bool,
    out: object,
) -> int:
    """Group feed rows by agent or session and print JSON or text output."""
    field_key = "agent_type" if group_by == "agent" else "session_id"
    empty_label = "(no agent)" if group_by == "agent" else "(no session)"
    buckets: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        raw_key = str(row.get(field_key) or "")
        buckets.setdefault(raw_key, []).append(row)
    ordered_keys = sorted(buckets, key=lambda k: (k == "", k))
    if as_json:
        import json as _json
        payload = {
            "group_by": group_by,
            "groups": [
                {
                    "key": raw_key,
                    "label": raw_key or empty_label,
                    "count": len(buckets[raw_key]),
                    "rows": buckets[raw_key],
                }
                for raw_key in ordered_keys
            ],
        }
        print(_json.dumps(payload, ensure_ascii=False), file=out)  # type: ignore[arg-type]
        return 0
    if not rows:
        print("no feed entries", file=out)  # type: ignore[arg-type]
        return 0
    for raw_key in ordered_keys:
        label = raw_key or empty_label
        group_rows = buckets[raw_key]
        print(f"[{label}] ({len(group_rows)})", file=out)  # type: ignore[arg-type]
        for row in group_rows:
            print(_format_feed_row_line(row, indent="  "), file=out)  # type: ignore[arg-type]
    return 0


def _cmd_feed(args: argparse.Namespace, out: object) -> int:
    """Read the belief-write event log (#931).

    Mirrors `aelf tail`'s ergonomics: `--since 5m` / `--since 2h` /
    `--since 1d` for relative-duration filtering, `--limit N` for the
    last N rows, `--json` for passthrough.
    """
    from aelfrice import feed_log

    p = feed_log.feed_path()
    rows = feed_log.read_rows(p)

    if args.since:
        filtered = _filter_feed_rows_since(rows, args.since, out)
        if filtered is None:
            return 2
        rows = filtered

    agent_filter = getattr(args, "agent_type", None)
    if agent_filter:
        rows = [
            row for row in rows
            if str(row.get("agent_type") or "") == agent_filter
        ]

    if args.limit and args.limit > 0:
        rows = rows[-args.limit:]

    group_by = getattr(args, "by", None)
    if group_by in ("agent", "session"):
        return _emit_grouped_feed(rows, group_by, bool(args.json), out)

    if args.json:
        import json as _json
        for row in rows:
            print(_json.dumps(row, ensure_ascii=False), file=out)  # type: ignore[arg-type]
        return 0

    if not rows:
        print("no feed entries", file=out)  # type: ignore[arg-type]
        return 0
    for row in rows:
        print(_format_feed_row_line(row), file=out)  # type: ignore[arg-type]
    return 0


_REVIEW_DEFAULT_PATH = ".aelfrice/review.md"


def _cmd_review(args: argparse.Namespace, out: object) -> int:
    """Generate or apply the weekly review checkbox file (#936).

    --generate (default): write .aelfrice/review.md (or --out PATH)
      with up to 10 oldest-unconfirmed beliefs.
    --apply: parse verdicts from --out PATH (default .aelfrice/review.md),
      apply them, print a human report (or --json for machine-readable
      output — apply-only; ignored on --generate).
    """
    import json as _json

    from aelfrice.review import (
        AmbiguousRowError,
        MalformedRowError,
        apply_decisions,
        parse_review_file,
        render_review_file,
        select_candidates,
    )

    now = _utc_now_iso()

    if args.apply:
        # --- Apply mode ---
        path = Path(args.out)
        if not path.exists():
            print(
                f"review: file not found: {path}",
                file=sys.stderr,
            )
            return 1
        text = path.read_text(encoding="utf-8")
        try:
            decisions = parse_review_file(text)
        except AmbiguousRowError as exc:
            print(f"review: ambiguous row — {exc}", file=sys.stderr)
            return 1
        except MalformedRowError as exc:
            print(f"review: malformed row — {exc}", file=sys.stderr)
            return 1
        store = _open_store()
        try:
            report = apply_decisions(store, decisions, now=now)
        finally:
            store.close()
        if args.json:
            import dataclasses
            print(
                _json.dumps(dataclasses.asdict(report)),
                file=out,  # type: ignore[arg-type]
            )
        else:
            print(
                f"review applied: "
                f"{len(report.kept)} kept, "
                f"{len(report.removed)} removed, "
                f"{len(report.locked)} locked, "
                f"{len(report.skipped)} skipped",
                file=out,  # type: ignore[arg-type]
            )
            for err in report.errors:
                print(f"  warning: {err}", file=out)  # type: ignore[arg-type]
        return 0

    # --- Generate mode ---
    store = _open_store_for_report("review")
    try:
        now_dt = datetime.now(timezone.utc)
        candidates = select_candidates(store)
    finally:
        store.close()
    content = render_review_file(candidates, now=now_dt)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(content, encoding="utf-8")
    print(
        f"review: wrote {len(candidates)} candidate(s) to {out_path}",
        file=out,  # type: ignore[arg-type]
    )
    return 0


def _cmd_speculative(args: argparse.Namespace, out: object) -> int:
    """List non-user-locked (L1) beliefs, sorted by alpha descending.

    Complementary read-only lens to `aelf locked`. Shows every active
    belief that has not been user-asserted (lock_level = 'none'), grouped
    by origin tag. Use ``--origin TAG`` to restrict to a single origin;
    use ``--json`` for machine-readable JSONL output.
    """
    store = _open_store_for_report("speculative")
    try:
        origin_filter: str | None = getattr(args, "origin", None) or None
        limit: int | None = getattr(args, "limit", None)
        beliefs = store.list_speculative_beliefs(
            origin_filter=origin_filter,
            limit=limit,
        )
    finally:
        store.close()

    if not beliefs:
        print("no speculative beliefs", file=out)  # type: ignore[arg-type]
        return 0

    if getattr(args, "json", False):
        for b in beliefs:
            row = {
                "id": b.id,
                "origin": b.origin,
                "alpha": float(b.alpha),
                "beta": float(b.beta),
                "created_at": b.created_at,
                "snippet": b.content[:120],
            }
            print(json.dumps(row), file=out)  # type: ignore[arg-type]
        return 0

    for b in beliefs:
        print(
            f"{b.id} [{b.origin}] α={b.alpha:.1f}/β={b.beta:.1f}: {b.content}",
            file=out,  # type: ignore[arg-type]
        )
    return 0


def _cmd_scope_out(args: argparse.Namespace, out: object) -> int:
    """Manage the active session's retrieval-exclusion list (#856).

    Reads the active session_id from session_first_prompt.json (written
    by the UserPromptSubmit hook on the first prompt of a session) and
    operates on session_exclusions.json in the same dir. The hook reads
    that file on every fire and drops beliefs whose content contains
    any listed substring (case-insensitive).
    """
    from aelfrice.session_exclusions import (
        add_exclusion,
        clear_exclusions,
        exclusions_path,
        load_exclusions,
        read_current_session_id,
    )

    db = db_path()
    if str(db) == ":memory:":
        print(
            "scope-out unavailable: in-memory store has no session "
            "state directory",
            file=sys.stderr,
        )
        return 1
    state_dir = db.parent
    sid = read_current_session_id(state_dir)
    if sid is None:
        print(
            "scope-out unavailable: no active session "
            f"(session_first_prompt.json missing under {state_dir}). "
            "The memory hook writes this file on the first prompt of "
            "each session.",
            file=sys.stderr,
        )
        return 1
    path = exclusions_path(state_dir)

    if args.clear:
        clear_exclusions(path, sid)
        print("scope-out: cleared", file=out)  # type: ignore[arg-type]
        return 0
    if args.list_:
        patterns = load_exclusions(path, sid)
        if not patterns:
            print("scope-out: no active exclusions", file=out)  # type: ignore[arg-type]
            return 0
        for p in patterns:
            print(p, file=out)  # type: ignore[arg-type]
        return 0
    pattern = (args.pattern or "").strip()
    if not pattern:
        print(
            "scope-out: pattern required (or use --list / --clear)",
            file=sys.stderr,
        )
        return 1
    updated = add_exclusion(path, sid, pattern)
    print(
        f"scope-out: {len(updated)} active exclusion(s) "
        f"(added {pattern!r})",
        file=out,  # type: ignore[arg-type]
    )
    return 0


def _cmd_audit_claude_memory(args: argparse.Namespace, out: object) -> int:
    """Cross-store dedup audit between aelfrice and the claude-memory file (#935).

    Reads ``~/.claude/projects/<encoded-project>/memory/MEMORY.md``,
    parses its bullets into slot tuples, and compares them against the
    locked aelfrice beliefs from the current store.  Emits a report in
    four buckets:

    - **duplicates** — same slot key and value in both stores
    - **contradictions** — same slot key, different value
    - **aelfrice-only** — locked belief with no matching claude-memory slot
    - **claude-memory-only** — bullet with no matching aelfrice slot

    Default output is human-readable text.  Pass ``--json`` for a single
    JSON object containing the four lists.  Never writes to either store.
    """
    from aelfrice.claude_memory import (
        compare_slots,
        derive_memory_dir,
        parse_memory_bullets,
        slot_row_from_belief,
        slot_row_from_bullet,
    )

    # Resolve the project path (default: cwd).
    project_path: str = getattr(args, "project", None) or os.getcwd()
    memory_dir = derive_memory_dir(project_path)
    memory_md = memory_dir / "MEMORY.md"

    # Parse the claude-memory index file.
    if memory_md.exists():
        raw = memory_md.read_text(encoding="utf-8", errors="replace")
        bullets = parse_memory_bullets(raw, source_path=str(memory_md))
    else:
        bullets = []

    claude_rows = [
        r for b in bullets
        if (r := slot_row_from_bullet(b)) is not None
    ]

    # Collect locked aelfrice beliefs and extract slots.
    store = _open_store_for_report("audit-claude-memory")
    try:
        locked = store.list_locked_beliefs()
        db = db_path()
    finally:
        store.close()

    aelfrice_rows = [
        r for b in locked
        if (r := slot_row_from_belief(b.id, b.content, str(db))) is not None
    ]

    result = compare_slots(aelfrice_rows, claude_rows)

    if getattr(args, "json", False):
        def _row_dict(row: object) -> dict[str, object]:
            from aelfrice.claude_memory import SlotRow as _SlotRow
            assert isinstance(row, _SlotRow)
            return {
                "slot_subject": row.slot_subject,
                "slot_predicate": row.slot_predicate,
                "slot_value": row.slot_value,
                "raw_text": row.raw_text,
                "source": row.source,
                "source_path": row.source_path,
            }

        payload: dict[str, object] = {
            "project_path": project_path,
            "memory_md": str(memory_md),
            "memory_md_found": memory_md.exists(),
            "duplicates": [
                {"aelfrice": _row_dict(a), "claude": _row_dict(c)}
                for a, c in result.duplicates
            ],
            "contradictions": [
                {"aelfrice": _row_dict(a), "claude": _row_dict(c)}
                for a, c in result.contradictions
            ],
            "aelfrice_only": [_row_dict(r) for r in result.aelfrice_only],
            "claude_only": [_row_dict(r) for r in result.claude_only],
        }
        print(json.dumps(payload, indent=2), file=out)  # type: ignore[arg-type]
        return 0

    # Text output.
    def _hdr(label: str, count: int) -> None:
        print(f"\n{label} ({count})", file=out)  # type: ignore[arg-type]
        print("-" * 40, file=out)  # type: ignore[arg-type]

    print(
        f"audit-claude-memory: project={project_path}",
        file=out,  # type: ignore[arg-type]
    )
    if not memory_md.exists():
        print(
            f"  note: MEMORY.md not found at {memory_md}",
            file=out,  # type: ignore[arg-type]
        )

    _hdr("Potential duplicates (same slot, same value)", len(result.duplicates))
    for arow, crow in result.duplicates:
        print(
            f"  [{arow.slot_subject} {arow.slot_predicate}] "
            f"aelf={arow.source!r} claude={crow.source!r} "
            f"value={arow.slot_value!r}",
            file=out,  # type: ignore[arg-type]
        )

    _hdr("Potential contradictions (same slot, different value)", len(result.contradictions))
    for arow, crow in result.contradictions:
        print(
            f"  [{arow.slot_subject} {arow.slot_predicate}] "
            f"aelf={arow.slot_value!r} vs claude={crow.slot_value!r}",
            file=out,  # type: ignore[arg-type]
        )

    _hdr("aelfrice-only (not in claude-memory)", len(result.aelfrice_only))
    for r in result.aelfrice_only:
        print(
            f"  [{r.slot_subject} {r.slot_predicate}] {r.slot_value!r} "
            f"(belief {r.source})",
            file=out,  # type: ignore[arg-type]
        )

    _hdr("claude-memory-only (not in aelfrice)", len(result.claude_only))
    for r in result.claude_only:
        print(
            f"  [{r.slot_subject} {r.slot_predicate}] {r.slot_value!r} "
            f"(bullet {r.source!r})",
            file=out,  # type: ignore[arg-type]
        )

    return 0


def _apply_scope_change(
    store: object,
    belief_id: str,
    to_scope: str,
    out: object,
) -> int:
    """Flip a belief's scope field and write a zero-valence audit row.

    Called by _cmd_promote and _cmd_demote when --to-scope is given.
    Validates the target scope, rejects foreign ids via
    assert_local_ownership, and writes a 'scope:<old>-><new>' audit row
    to feedback_history so the change is reconstructible.

    Returns 0 on success, 1 on error.  Does NOT touch origin or lock.
    """
    from datetime import datetime, timezone

    from aelfrice.federation import ForeignBeliefError
    from aelfrice.models import validate_belief_scope

    try:
        validate_belief_scope(to_scope)
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 1

    _store = store  # type: ignore[assignment]
    try:
        _store.assert_local_ownership(belief_id)  # type: ignore[union-attr]
    except ForeignBeliefError as e:
        print(f"scope change rejected: {e}", file=sys.stderr)
        return 1

    belief = _store.get_belief(belief_id)  # type: ignore[union-attr]
    if belief is None:
        print(f"belief not found: {belief_id}", file=sys.stderr)
        return 1

    old_scope = belief.scope
    if old_scope == to_scope:
        print(
            f"scope unchanged: {belief_id} (already {to_scope})",
            file=out,  # type: ignore[arg-type]
        )
        return 0

    belief.scope = to_scope
    _store.update_belief(belief)  # type: ignore[union-attr]

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    _store.insert_feedback_event(  # type: ignore[union-attr]
        belief_id=belief_id,
        valence=0.0,
        source=f"scope:{old_scope}->{to_scope}",
        created_at=ts,
    )
    print(
        f"scope updated: {belief_id} ({old_scope} -> {to_scope})",
        file=out,  # type: ignore[arg-type]
    )
    return 0


def _cmd_reconcile_claude_memory(args: argparse.Namespace, out: object) -> int:
    """Manually run the #1089 claude-memory reconcile sweep for a project.

    Without ``--force`` this is the same sentinel-gated, opt-out-respecting
    call ``aelf setup`` makes, so re-running is a no-op once the project has
    reconciled. With ``--force`` it runs the sweep directly (ignoring the
    sentinel and opt-out) and refreshes the sentinel — the manual escape
    hatch for re-ingesting after bulk out-of-session memory edits.
    """
    from aelfrice.claude_memory import derive_memory_dir, reconcile_sentinel_path
    from aelfrice.claude_memory_reconcile import (
        maybe_reconcile_claude_memory,
        reconcile_claude_memory,
    )

    project_path: str = getattr(args, "project", None) or os.getcwd()
    sentinel = reconcile_sentinel_path(db_path())
    store = _open_store()
    try:
        if getattr(args, "force", False):
            result = reconcile_claude_memory(
                store, derive_memory_dir(project_path)
            )
            try:
                sentinel.parent.mkdir(parents=True, exist_ok=True)
                sentinel.write_text(
                    f"reconciled (forced): {result.reason}\n",
                    encoding="utf-8",
                )
            except OSError:
                pass  # idempotent; a missing sentinel only costs a re-run
        else:
            result = maybe_reconcile_claude_memory(
                store, project_path=project_path, sentinel_path=sentinel,
            )
    finally:
        store.close()

    print(
        f"reconcile-claude-memory: {result.reason}",
        file=out,  # type: ignore[arg-type]
    )
    return 0


def _cmd_demote(args: argparse.Namespace, out: object) -> int:
    store = _open_store()
    try:
        # --to-scope: flip scope (orthogonal to tier demotion)
        to_scope: str | None = getattr(args, "to_scope", None)
        if to_scope is not None:
            rc = _apply_scope_change(store, args.belief_id, to_scope, out)
            return rc

        belief = store.get_belief(args.belief_id)
        if belief is None:
            print(f"belief not found: {args.belief_id}", file=sys.stderr)
            return 1
        # One tier per call: lock first, then user_validated.
        if belief.lock_level == LOCK_USER:
            from aelfrice.promotion import unlock
            unlock(store, args.belief_id)
            print(f"demoted: {args.belief_id}", file=out)  # type: ignore[arg-type]
            return 0
        if belief.origin == ORIGIN_USER_VALIDATED:
            from aelfrice.promotion import devalidate
            devalidate(store, args.belief_id)
            print(f"devalidated: {args.belief_id}", file=out)  # type: ignore[arg-type]
            return 0
        if belief.origin == ORIGIN_EVIDENCE_PROMOTED:
            # #1650: undo an automatic promotion back to a phantom.
            from aelfrice.promotion import revert_evidence_promotion
            revert_evidence_promotion(store, args.belief_id)
            print(f"reverted to speculative: {args.belief_id}", file=out)  # type: ignore[arg-type]
            return 0
        print(f"belief is not locked: {args.belief_id}", file=out)  # type: ignore[arg-type]
    finally:
        store.close()
    return 0


def _cmd_validate(args: argparse.Namespace, out: object) -> int:
    """Promote agent_inferred -> user_validated. v1.2.0."""
    from aelfrice.promotion import promote

    to_scope: str | None = getattr(args, "to_scope", None)

    store = _open_store()
    try:
        # --to-scope: orthogonal scope flip. Runs independently of origin flip.
        if to_scope is not None:
            rc = _apply_scope_change(store, args.belief_id, to_scope, out)
            if rc != 0:
                return rc

        # Origin flip: promote agent_inferred -> user_validated.
        # When --to-scope is the only action and the belief is already
        # user_validated, the idempotent already-validated path returns 0
        # without writing a redundant audit row — that is correct behaviour.
        try:
            result = promote(
                store, args.belief_id,
                source_label=f"promotion:{args.source}"
                if args.source != "user_validated"
                else "promotion:user_validated",
            )
        except ValueError as e:
            print(str(e), file=sys.stderr)
            return 1
        if result.already_validated:
            # Don't print "already validated" when --to-scope drove the call
            # and origin was already at the validated tier.
            if to_scope is None:
                print(f"already validated: {args.belief_id}", file=out)  # type: ignore[arg-type]
            return 0
        print(
            f"validated: {args.belief_id} "
            f"(origin: {result.prior_origin} -> {result.new_origin})",
            file=out,  # type: ignore[arg-type]
        )
        _feed_log_event(
            "wonder.promoted",
            args.belief_id,
            None,
            from_origin=result.prior_origin,
            to_origin=result.new_origin,
        )
    finally:
        store.close()
    return 0


def _user_store_belief(
    belief_id: str, *, include_retired: bool = False,
) -> Belief | None:
    """`belief_id` as the user store holds it, for a `--user` hint.

    Opens the store read-only, so it never creates the store and never
    writes it: a writable open sweeps expired locks (#1946). None when
    the store is absent, when it is the repository store, when it cannot
    be read, or when it has no such belief. The hint is advice, so a
    broken user store never turns a repository command into a failure.
    """
    import sqlite3

    from aelfrice.user_locks import open_user_store_for_read

    if _user_store_is_repo_store():
        return None
    try:
        store = open_user_store_for_read()
        if store is None:
            return None
        try:
            return store.get_belief(belief_id, include_retired=include_retired)
        finally:
            store.close()
    except (sqlite3.Error, OSError, ReadOnlyStoreUnavailable):
        return None


def _repo_store_belief(belief_id: str) -> Belief | None:
    """`belief_id` as the repository store holds it, retired or not (#1946).

    For the hint a `--user` command prints when only the repository store
    has the id. Opens the store read-only and never creates it; None when
    it is absent or can't be read, so the hint never turns the command
    into a different failure.
    """
    import sqlite3

    from aelfrice.db_paths import store_file_present

    path = db_path()
    try:
        if str(path) == ":memory:" or not store_file_present(path):
            return None
        store = MemoryStore(str(path), read_only=True)
        try:
            return store.get_belief(belief_id, include_retired=True)
        finally:
            store.close()
    except (sqlite3.Error, OSError, ReadOnlyStoreUnavailable):
        return None


def _user_scope_hint(args: argparse.Namespace, command: str) -> str | None:
    """A pointer to the other store's form when only it has the id (#1946).

    Without `--user`, names `<command> --user` when the user store has
    the id; with it, names the plain form when the repository store does.
    Retired beliefs count. Reads the other store read-only; never
    creates it.
    """
    if getattr(args, "user_scope", False):
        if _repo_store_belief(args.belief_id) is None:
            return None
        return (
            f"  {args.belief_id} is in this repository's store; run "
            f"`aelf {command} {args.belief_id}`."
        )
    if _user_store_belief(args.belief_id, include_retired=True) is None:
        return None
    return (
        f"  {args.belief_id} is in the user store; run "
        f"`aelf {command} --user {args.belief_id}`."
    )


def _open_scoped_store(
    args: argparse.Namespace, command: str, done: str,
) -> MemoryStore | None:
    """The store a `--user`-aware command acts on (#1681, #1946).

    Without `--user`, the repository store. With it, the user lock
    store, which this never creates. None, after one stderr line, when
    `--user` names the repository store or the user store is missing or
    unreadable. `done` is the past participle for "nothing was <done>".
    """
    import sqlite3

    if not getattr(args, "user_scope", False):
        return _open_store()
    if _user_store_is_repo_store():
        print(_user_scope_conflict_message(command), file=sys.stderr)
        return None
    try:
        user_store = open_user_store_if_present()
    except (sqlite3.Error, OSError, ReadOnlyStoreUnavailable) as exc:
        print(
            f"aelf {command}: cannot read the user lock store at "
            f"{user_db_path()}: {exc}; nothing was {done}.",
            file=sys.stderr,
        )
        return None
    if user_store is None:
        print(
            f"aelf {command}: no user lock store at {user_db_path()}; "
            f"nothing was {done}.",
            file=sys.stderr,
        )
        return None
    return user_store


def _other_scope_lock_ids(
    belief_id: str, content: str | None, *, other_is_user: bool,
) -> list[str]:
    """Ids of the other scope's locks that the L0 merge pairs with `belief_id` (#1947).

    Matched by id and, when `content` is known, by the merge's
    near-duplicate test in its direction: a user lock's text against the
    repository locks. [] when the other store is absent or can't be read:
    the answer only feeds advice, so a broken store never turns an unlock
    into a failure.
    """
    import sqlite3

    from aelfrice.dedup import near_duplicate_locks_among

    try:
        pairs = _other_scope_lock_pairs(other_is_user)
    except (sqlite3.Error, OSError):
        return []
    if content is None:
        return [oid for oid, _ in pairs if oid == belief_id]
    if other_is_user:
        mine = [(belief_id, content)]
        return [
            oid for oid, ocontent in pairs
            if oid == belief_id or near_duplicate_locks_among(mine, ocontent)
        ]
    dup_ids = {
        d.belief_a_id for d in near_duplicate_locks_among(pairs, content)
    }
    return [oid for oid, _ in pairs if oid == belief_id or oid in dup_ids]


def _other_scope_unlock_hint(
    ids: Sequence[str], *, other_is_user: bool, unlocked: bool,
) -> str:
    """The stderr line `aelf unlock` prints when the other scope still locks it."""
    flag = " --user" if other_is_user else ""
    where = "user store" if other_is_user else "repository store"
    shown = _capped_list(list(ids))
    cmds = _capped_list([f"`aelf unlock{flag} {i}`" for i in ids])
    if not unlocked:
        return f"  the {where} locks this statement ({shown}); run {cmds}."
    copy, them = ("that copy", "it") if len(ids) == 1 else ("those copies", "them")
    now = " now" if other_is_user else ""
    return (
        f"  the {where} still locks this statement ({shown}), and this "
        f"repository{now} injects {copy}. To drop {them} too, run {cmds}."
    )


def _cmd_unlock(args: argparse.Namespace, out: object) -> int:
    """Drop a user-lock without touching origin. Inverse of `aelf lock`.

    #1681: `--user` selects the user-scope store. Without it, only the
    repository store is touched. The selector is a flag rather than an
    id lookup across both stores because a lock's id is derived from its
    text, so the same statement locked in both scopes has one id in
    each: a lookup could not tell which one to drop.
    """
    from aelfrice.promotion import unlock

    store = _open_scoped_store(args, "unlock", "unlocked")
    if store is None:
        # #1947: `--user` reached no user store, but the repository may
        # lock this id; say so after the line `_open_scoped_store` printed.
        if getattr(args, "user_scope", False):
            repo_ids = _other_scope_lock_ids(
                args.belief_id, None, other_is_user=False,
            )
            if repo_ids:
                print(
                    _other_scope_unlock_hint(
                        repo_ids, other_is_user=False, unlocked=False,
                    ),
                    file=sys.stderr,
                )
        return 1
    try:
        bid: str = args.belief_id
        user_scope = bool(getattr(args, "user_scope", False))
        # #1947: the other scope may lock the same statement, under this id
        # or, when one copy corroborated an ingested belief, another. Said
        # on stderr, so stdout keeps its one line.
        before = store.get_belief(bid)
        content = before.content if before is not None else None
        other_is_user = not user_scope

        def other_ids() -> list[str]:
            return _other_scope_lock_ids(
                bid, content, other_is_user=other_is_user,
            )

        try:
            result = unlock(store, bid)
        except ValueError as e:
            print(str(e), file=sys.stderr)
            ids = other_ids()
            if ids:
                print(
                    _other_scope_unlock_hint(
                        ids, other_is_user=other_is_user, unlocked=False,
                    ),
                    file=sys.stderr,
                )
            return 1
        if result.already_unlocked:
            print(f"already unlocked: {bid}", file=out)  # type: ignore[arg-type]
            ids = other_ids()
            if ids:
                print(
                    _other_scope_unlock_hint(
                        ids, other_is_user=other_is_user, unlocked=False,
                    ),
                    file=sys.stderr,
                )
            return 0
        print(f"unlocked: {bid}", file=out)  # type: ignore[arg-type]
        ids = other_ids()
        if ids:
            print(
                _other_scope_unlock_hint(
                    ids, other_is_user=other_is_user, unlocked=True,
                ),
                file=sys.stderr,
            )
    finally:
        store.close()
    return 0


def _cmd_delete(args: argparse.Namespace, out: object) -> int:
    """Hard-delete one belief from the store. Writes an audit row first (#440).

    #1946: the prompt names the belief by id, origin and creation date
    only, never by its text, so a deleted secret is not written to the
    terminal. `--user` selects the user lock store, as for `unlock`.
    """
    from aelfrice.federation import ForeignBeliefError
    from aelfrice.models import LOCK_USER

    store = _open_scoped_store(args, "delete", "deleted")
    if store is None:
        return 1
    try:
        # #655 read-only federation: foreign ids must not be deleted
        # through the local DB. Check before the local `get_belief`
        # so the surfaced error names the owning scope rather than
        # the generic "not found".
        try:
            store.assert_local_ownership(args.belief_id)
        except ForeignBeliefError as e:
            print(f"delete error: {e}", file=sys.stderr)
            return 1
        # include_retired (#1210): `delete` is the hard-delete sibling of
        # `retire`, so a tombstone is exactly the thing it must be able to
        # address. Taking the default would make an already-retired belief
        # undeletable — a leak, not a safety property.
        belief = store.get_belief(args.belief_id, include_retired=True)
        if belief is None:
            print(f"belief not found: {args.belief_id}", file=sys.stderr)
            hint = _user_scope_hint(args, "delete")
            if hint is not None:
                print(hint, file=sys.stderr)
            return 1

        if belief.lock_level == LOCK_USER and not args.force:
            print(
                "belief is locked (lock_level=user); use --force to delete anyway",
                file=sys.stderr,
            )
            return 1

        if not args.yes:
            print(
                f"about to delete belief {args.belief_id} "
                f"(origin {belief.origin}, created {belief.created_at[:10]})",
                file=sys.stderr,
            )
            try:
                answer = input(
                    "type the first 8 characters of the id to confirm: "
                )
            except EOFError:
                print(
                    "aborted: no confirmation was read; pass --yes to "
                    "delete without the prompt",
                    file=sys.stderr,
                )
                return 1
            if answer != args.belief_id[:8]:
                print("aborted: confirmation did not match", file=sys.stderr)
                return 1

        source = "user_deleted_force" if args.force else "user_deleted"
        store.insert_feedback_event(
            belief_id=args.belief_id,
            valence=-1.0,
            source=source,
            created_at=_utc_now_iso(),
        )
        store.delete_belief(args.belief_id)
        print(f"deleted: {args.belief_id}", file=out)  # type: ignore[arg-type]
    finally:
        store.close()
    return 0


def _cmd_scrub(args: argparse.Namespace, out: object) -> int:
    """Find and remove credential-shaped text from a store (#1878)."""
    import sqlite3
    from dataclasses import asdict

    from aelfrice.scrub import (
        LockedBeliefsRequireForceError,
        StoreBusyError,
        scrub_store,
    )

    if getattr(args, "user_scope", False):
        if _user_store_is_repo_store():
            print(_user_scope_conflict_message("scrub"), file=sys.stderr)
            return 1
        target_path = user_db_path()
    else:
        target_path = db_path()

    try:
        report = scrub_store(
            target_path,
            apply=bool(getattr(args, "apply", False)),
            include_high_entropy=bool(getattr(args, "high_entropy", False)),
            force=bool(getattr(args, "force", False)),
        )
    except (LockedBeliefsRequireForceError, StoreBusyError) as exc:
        print(f"aelf scrub: {exc}", file=sys.stderr)
        return 1
    except (sqlite3.Error, OSError) as exc:
        print(f"aelf scrub: {exc}", file=sys.stderr)
        return 1

    if getattr(args, "json", False):
        print(json.dumps(asdict(report), indent=2), file=out)  # type: ignore[arg-type]
        return 0

    mode = "dry-run" if report.dry_run else "applied"
    print(f"scrub ({mode}): {report.store_path}", file=out)  # type: ignore[arg-type]
    if not report.store_exists and report.total_matches == 0:
        print("no store exists at this path; nothing to scrub", file=out)  # type: ignore[arg-type]
    elif report.total_matches == 0:
        print("no credential-shaped text found", file=out)  # type: ignore[arg-type]
    else:
        belief_detail = (
            f" ({report.matched_beliefs} belief(s), {report.locked_beliefs} locked)"
            if report.matched_beliefs
            else ""
        )
        print(
            f"matches: {report.total_matches} total{belief_detail}",
            file=out,  # type: ignore[arg-type]
        )
        print("by shape:", file=out)  # type: ignore[arg-type]
        for shape, count in report.by_shape.items():
            print(f"  {shape}: {count}", file=out)  # type: ignore[arg-type]
        print("by target:", file=out)  # type: ignore[arg-type]
        for target, count in report.by_target.items():
            print(f"  {target}: {count}", file=out)  # type: ignore[arg-type]
        if report.dry_run and report.locked_beliefs > 0:
            print(
                f"note: {report.locked_beliefs} matching belief(s) are locked "
                "(lock_level=user); --apply requires --force to delete them",
                file=out,  # type: ignore[arg-type]
            )
        if report.dry_run:
            print(
                "dry-run only; re-run with --apply to remove matched text",
                file=out,  # type: ignore[arg-type]
            )
    if report.backups_found:
        print(
            "existing backups beside the store (not touched by scrub):",
            file=out,  # type: ignore[arg-type]
        )
        for bak in report.backups_found:
            print(f"  {bak}", file=out)  # type: ignore[arg-type]
        print(
            "note: backups may still contain removed secrets; inspect, "
            "re-scrub a copy, or securely delete them separately.",
            file=out,  # type: ignore[arg-type]
        )
    if report.total_matches > 0 or report.backups_found:
        print(
            "note: removing text from the store does not revoke exposed "
            "credentials — rotate any exposed credentials at their provider first.",
            file=out,  # type: ignore[arg-type]
        )
    return 0


def _cmd_retire(args: argparse.Namespace, out: object) -> int:
    """Soft-delete (retire) a belief — reversible via `aelf restore` (#1081).

    The gentle sibling of `aelf delete`: instead of the hard-delete cascade,
    this sets `valid_to` so the belief drops out of retrieval/search while
    its evidence trail (edges, entities, corroborations) is preserved.
    `aelf restore` clears `valid_to` to bring it back.
    """
    from aelfrice.federation import ForeignBeliefError
    from aelfrice.models import LOCK_USER

    store = _open_scoped_store(args, "retire", "retired")
    if store is None:
        return 1
    try:
        try:
            store.assert_local_ownership(args.belief_id)
        except ForeignBeliefError as e:
            print(f"retire error: {e}", file=sys.stderr)
            return 1
        # include_retired (#1210): the `already retired` branch below reads
        # `belief.valid_to`, so it is only reachable if retired rows are
        # visible here. Taking the default would report `belief not found`
        # for a belief that plainly exists.
        belief = store.get_belief(args.belief_id, include_retired=True)
        if belief is None:
            print(f"belief not found: {args.belief_id}", file=sys.stderr)
            hint = _user_scope_hint(args, "retire")
            if hint is not None:
                print(hint, file=sys.stderr)
            return 1
        if belief.valid_to is not None:
            print(f"already retired: {args.belief_id}", file=out)  # type: ignore[arg-type]
            return 0
        if belief.lock_level == LOCK_USER and not args.force:
            print(
                "belief is locked (lock_level=user); use --force to retire anyway",
                file=sys.stderr,
            )
            return 1
        source = "user_retired_force" if args.force else "user_retired"
        store.retire_belief_with_feedback(
            args.belief_id,
            source,
            ts=_utc_now_iso(),
            valence=-1.0,
        )
        undo = (
            "aelf restore --user" if getattr(args, "user_scope", False)
            else "aelf restore"
        )
        print(
            f"retired: {args.belief_id} "
            f"(reversible; run `{undo} {args.belief_id}` to undo)",
            file=out,  # type: ignore[arg-type]
        )
    finally:
        store.close()
    return 0


def _cmd_restore(args: argparse.Namespace, out: object) -> int:
    """Restore a soft-deleted (retired) belief to active, the inverse of `aelf retire`.

    `--user` selects the user lock store, as for `retire --user` (#1946).
    """
    from aelfrice.federation import ForeignBeliefError
    from aelfrice.models import FEEDBACK_SOURCE_LOCK_RETIRE

    store = _open_scoped_store(args, "restore", "restored")
    if store is None:
        return 1
    try:
        try:
            store.assert_local_ownership(args.belief_id)
        except ForeignBeliefError as e:
            print(f"restore error: {e}", file=sys.stderr)
            return 1
        restored = store.restore_belief(args.belief_id)
        if not restored:
            print(
                f"not restorable: {args.belief_id} "
                "(already active, or unknown id)",
                file=sys.stderr,
            )
            if store.get_belief(args.belief_id, include_retired=True) is None:
                hint = _user_scope_hint(args, "restore")
                if hint is not None:
                    print(hint, file=sys.stderr)
            return 1
        # #1945: retiring a locked belief ends its lock, so it comes back
        # unlocked. Read the latest audit row before writing this one.
        latest = store.list_feedback_events(belief_id=args.belief_id, limit=1)
        was_locked = bool(latest) and latest[0].source == FEEDBACK_SOURCE_LOCK_RETIRE
        store.insert_feedback_event(
            belief_id=args.belief_id,
            valence=1.0,
            source="user_restored",
            created_at=_utc_now_iso(),
        )
        print(f"restored: {args.belief_id}", file=out)  # type: ignore[arg-type]
        if was_locked:
            # #1946: a user-store belief re-locks with `--user`; plain
            # `aelf lock` would lock its text in the repository store.
            lock_cmd = (
                "aelf lock --user" if getattr(args, "user_scope", False)
                else "aelf lock"
            )
            print(
                f"hint: {args.belief_id} was locked when it was retired and "
                f"is now unlocked; to lock it again, run `{lock_cmd}` with its "
                f"text (`aelf show {args.belief_id}` prints it)",
                file=sys.stderr,
            )
    finally:
        store.close()
    return 0


def _introspect_snippet(content: str, width: int = 72) -> str:
    """Flatten to one line and truncate for the text view."""
    flat = " ".join(content.split())
    return flat if len(flat) <= width else flat[: width - 1] + "…"


def _emit_introspect_text(report: object, out: object) -> None:
    from aelfrice.introspect import IntrospectReport

    assert isinstance(report, IntrospectReport)
    if report.total == 0:
        print("introspect: no active beliefs match", file=out)  # type: ignore[arg-type]
        return
    scope = {
        "session": "session",
        "project": "project",
        "agent": "agent",
    }.get(report.group_by, report.group_by)
    print(
        f"introspect: {report.total} active belief(s) across "
        f"{len(report.groups)} {scope}(s) — {report.noise_total} flagged noise",
        file=out,  # type: ignore[arg-type]
    )
    for g in report.groups:
        print(
            f"\n{g.label}  [{g.count} belief(s), {g.noise_count} noise]",
            file=out,  # type: ignore[arg-type]
        )
        for b in g.beliefs:
            flags = ""
            if b.lock_level != LOCK_NONE:
                flags += " LOCK"
            if b.noise:
                flags += " NOISE"
            print(
                f"  {b.id}  μ={b.posterior_mean:.2f} n={b.evidence:g} "
                f"recur={b.recurrence} {b.grounding:<9} {b.status:<8}"
                f"{flags}  {_introspect_snippet(b.content)}",
                file=out,  # type: ignore[arg-type]
            )
    print(
        "\nlegend: μ=posterior mean, n=α+β evidence, recur=times re-asserted "
        "(recurrence, NOT truth), grounding=durable/ephemeral/neutral, "
        "status=floated vs decided (RESOLVES edges), NOISE=stranded capture.",
        file=out,  # type: ignore[arg-type]
    )
    print(
        "curate: aelf retire <id> (reversible) · aelf lock <id> · aelf resolve",
        file=out,  # type: ignore[arg-type]
    )


def _introspect_report_to_json(report: object) -> dict:
    return {
        "group_by": report.group_by,  # type: ignore[attr-defined]
        "total": report.total,  # type: ignore[attr-defined]
        "noise_total": report.noise_total,  # type: ignore[attr-defined]
        "groups": [
            {
                "key": g.key,
                "label": g.label,
                "count": g.count,
                "noise_count": g.noise_count,
                "beliefs": [
                    {
                        "id": b.id,
                        "content": b.content,
                        "posterior_mean": round(b.posterior_mean, 3),
                        "evidence": b.evidence,
                        "recurrence": b.recurrence,
                        "grounding": b.grounding,
                        "status": b.status,
                        "noise": b.noise,
                        "lock_level": b.lock_level,
                        "lock_tier": b.lock_tier,
                        "origin": b.origin,
                        "agent_type": b.agent_type,
                    }
                    for b in g.beliefs
                ],
            }
            for g in report.groups  # type: ignore[attr-defined]
        ],
    }


def _cmd_introspect(args: argparse.Namespace, out: object) -> int:
    """Read-only honest-signal view over stored beliefs, grouped + de-noised (#1081).

    Opens through `open_store_for_read()` since #1416: `build_report`
    projects beliefs and their entities and writes nothing, so a store
    the caller cannot write is still reportable.
    """
    from aelfrice.introspect import build_report

    limit = None if args.limit == 0 else args.limit
    store = _open_store_for_report("introspect")
    try:
        report = build_report(
            store,
            group_by=args.by,
            session=args.session,
            project=args.project,
            agent_type=getattr(args, "agent_type", None),
            only_noise=args.only_noise,
            limit=limit,
        )
    finally:
        store.close()

    if args.json:
        print(json.dumps(_introspect_report_to_json(report), indent=2), file=out)  # type: ignore[arg-type]
    else:
        _emit_introspect_text(report, out)
    return 0


def _refuse_user_store_id(
    command: str, belief_id: str, store: MemoryStore,
) -> bool:
    """Refuse a posterior write aimed at a user-store id (#1681); True if so.

    Exact ids only. `feedback` and `confirm` never write the user store.
    An id that names a user-store row is refused, with one exception
    (operator ruling 2026-10-19): when `store`, the repository store, has
    a LOCK with the same id, that lock is what this repository injects
    (the L0 merge drops a user lock that shares a repository lock's id),
    so the write goes to the repository row, a note says so on stderr,
    and this returns False. When the repository row isn't a lock, the
    injected copy was the user lock, and crediting the repository row
    would credit a belief the caller didn't name, so it is refused.
    A refusal prints one line to stderr naming the shared repository row
    when there is one, and the `unlock --user` command only for a lock.
    """
    user_rows = [
        b for b in _find_in_user_store(belief_id, limit=2) if b.id == belief_id
    ]
    if not user_rows:
        return False
    repo_row = store.get_belief(belief_id)
    if repo_row is not None and repo_row.lock_level == LOCK_USER:
        print(
            f"{command}: {belief_id} is a lock in both this repository and "
            "the user-scope store; this repository injects its own copy, so "
            f"{command} applies to it. The user-scope store is unchanged.",
            file=sys.stderr,
        )
        return False
    is_lock = user_rows[0].lock_level == LOCK_USER
    what, applies_to = (
        ("a user-scope lock", "user-scope locks") if is_lock
        else ("a belief in the user-scope store", "the user-scope store")
    )
    msg = (
        f"{command} error: {belief_id} is {what}; {command} doesn't apply "
        f"to {applies_to}, and neither store's database is changed."
    )
    if repo_row is not None:
        msg += (
            " The repository also has a belief with this id; it was left "
            "unchanged too."
        )
    if is_lock:
        msg += f" To change the user lock, run `aelf unlock --user {belief_id}`."
    print(msg, file=sys.stderr)
    return True


def _begin_confirm_counter_run(store: MemoryStore) -> CounterRun | None:
    """Start `aelf confirm`'s counter run beside `store`, or return None.

    The run governs F05's lines by C01. An in-memory store gets no run,
    and an error from counter code gives no run.
    """
    store_path = _counted_store_path(store)
    if store_path is None:
        return None
    try:
        from aelfrice import feature_counters

        return feature_counters.begin_command_run("confirm", store_path=store_path)
    except Exception:  # noqa: BLE001 - counting never changes the command
        return None


def _cmd_confirm(args: argparse.Namespace, out: object) -> int:
    """Explicit user affirmation of a belief. Bumps Beta-Bernoulli alpha by 1.0.

    `respect_lock=False` is load-bearing and not a default: confirm is the one
    feedback surface exempt from the #1168 lock floor, because
    docs/user/COMMANDS.md defines it as explicit user affirmation, "distinct
    from ... implicit retrieval feedback". Dropping it would leave confirm
    reporting success on a locked belief whose posterior never moved.
    `tests/test_cli_confirm.py::test_confirm_moves_a_locked_beliefs_posterior`
    is the guard.
    """
    from aelfrice.feedback import apply_feedback

    note = getattr(args, "note", "") or ""
    store = _open_store()
    # #1681: the same refusal `feedback` makes, for the same reason.
    if _refuse_user_store_id("confirm", args.belief_id, store):
        store.close()
        return 1
    # F05's ran and delivered lines: the propagation step in `feedback.py`
    # writes them through `feature_counters.current_run()`, so the run
    # starts before the feedback is applied.
    counter_run = _begin_confirm_counter_run(store)
    try:
        # ForeignBeliefError subclasses ValueError, so one clause covers both
        # the unknown-belief and foreign-belief rejections.
        result = apply_feedback(
            store=store,
            belief_id=args.belief_id,
            valence=1.0,
            source=args.source,
            respect_lock=False,
        )
    except ValueError as exc:
        print(f"confirm error: {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()
        if counter_run is not None:
            try:
                counter_run.flush()
            except Exception as exc:  # noqa: BLE001 - counting never changes the command
                _debug_log("confirm counter flush failed: %s", exc)

    prior_alpha: float = result.prior_alpha
    new_alpha: float = result.new_alpha
    new_beta: float = result.new_beta
    posterior_mean = new_alpha / (new_alpha + new_beta)
    msg = (
        f"confirmed {args.belief_id}: "
        f"alpha {prior_alpha:.3f}->{new_alpha:.3f}, "
        f"mean {posterior_mean:.3f}"
    )
    if note:
        msg += f" [{note}]"
    print(msg, file=out)  # type: ignore[arg-type]
    _feed_log_event(
        "feedback.applied",
        args.belief_id,
        None,
        kind="confirm",
        source=args.source,
        prior_alpha=prior_alpha,
        new_alpha=new_alpha,
    )
    return 0


_CORE_MIN_CORROBORATION: int = 2
_CORE_MIN_POSTERIOR: float = 2.0 / 3.0
_CORE_MIN_ALPHA_BETA: int = 4
_CORE_MIN_FEEDBACK_EVENTS: int = CORE_MIN_POSTERIOR_FEEDBACK_EVENTS


def _corroboration_signal(
    b: object, args: argparse.Namespace, episodes: int,
) -> bool:
    """The corroboration arm, in one place for the gate and its labels.

    Counts only at `CORROBORATION_MIN_EPISODES` or more (#1635): sightings
    within an hour of each other are one burst, not N re-assertions.
    """
    corr: int = b.corroboration_count  # type: ignore[attr-defined]
    min_corr: int = args.min_corroboration
    if corr < min_corr:
        return False
    return episodes >= CORROBORATION_MIN_EPISODES


def _posterior_signal(
    b: object, args: argparse.Namespace, feedback_events: int,
) -> bool:
    """The posterior arm, in one place for the gate and its labels.

    `feedback_events` is the belief's entry in
    `MemoryStore.posterior_feedback_counts` (0 when absent). The arm
    needs `args.min_feedback_events` of them: ingest stamps type priors
    such as Beta(3, 1) that already clear the mean and mass thresholds,
    so mass alone is not evidence (`CORE_MIN_POSTERIOR_FEEDBACK_EVENTS`).
    """
    min_events: int = args.min_feedback_events
    min_mass: int = args.min_alpha_beta
    min_mean: float = args.min_posterior
    if feedback_events < min_events:
        return False
    alpha: float = b.alpha  # type: ignore[attr-defined]
    beta: float = b.beta  # type: ignore[attr-defined]
    ab = alpha + beta
    if ab > 0 and ab >= min_mass and (alpha / ab) >= min_mean:
        return True
    return False


def _qualifies_core(
    b: object, args: argparse.Namespace, episodes: int, feedback_events: int,
) -> bool:
    """Return True if belief b meets any non-lock core signal."""
    if _corroboration_signal(b, args, episodes):
        return True
    return _posterior_signal(b, args, feedback_events)


def default_core_rule(b: object, episodes: int, feedback_events: int) -> bool:
    """The unlocked `aelf core` rule at its default thresholds."""
    return _qualifies_core(b, _DEFAULT_CORE_ARGS, episodes, feedback_events)


_DEFAULT_CORE_ARGS: Final[argparse.Namespace] = argparse.Namespace(
    min_corroboration=_CORE_MIN_CORROBORATION,
    min_posterior=_CORE_MIN_POSTERIOR,
    min_alpha_beta=_CORE_MIN_ALPHA_BETA,
    min_feedback_events=_CORE_MIN_FEEDBACK_EVENTS,
)


def _emit_core(
    locked: list[object],
    candidates: list[object],
    args: argparse.Namespace,
    out: object,
    episodes: dict[str, int] | None = None,
    gate_labels: dict[str, str] | None = None,
    feedback_counts: dict[str, int] | None = None,
) -> None:
    from aelfrice.user_locks import is_user_scope_lock

    # #1635: the labels use the same corroboration rule as the gate, so a
    # burst is never shown as corroboration evidence.
    ep: dict[str, int] = episodes or {}
    # #1638: core-gate labels by content hash, looked up for the unlocked
    # candidates only (`beliefs.content_hash` is UNIQUE, so no locked row
    # can match one). The JSON row carries `core_gate_label` only when the
    # belief has a label, so output on a store with no labels is unchanged.
    gl: dict[str, str] = gate_labels or {}
    fc: dict[str, int] = feedback_counts or {}
    seen: set[str] = {b.id for b in locked}  # type: ignore[attr-defined]
    unlocked = [b for b in candidates if b.id not in seen]  # type: ignore[attr-defined]

    def _posterior(b: object) -> float:
        a: float = b.alpha  # type: ignore[attr-defined]
        bb: float = b.beta  # type: ignore[attr-defined]
        ab = a + bb
        return a / ab if ab > 0 else 0.0

    unlocked.sort(key=lambda b: (-_posterior(b), b.id))  # type: ignore[attr-defined]
    results = list(locked) + unlocked

    if args.limit is not None:
        results = results[: args.limit]

    if not results:
        print("no core beliefs", file=out)  # type: ignore[arg-type]
        return

    if args.json:
        rows = []
        for b in results:
            signals: list[str] = []
            if b.lock_level != LOCK_NONE:  # type: ignore[attr-defined]
                signals.append("lock")
            if _corroboration_signal(b, args, ep.get(b.id, 0)):  # type: ignore[attr-defined]
                signals.append("corroboration")
            alpha: float = b.alpha  # type: ignore[attr-defined]
            beta: float = b.beta  # type: ignore[attr-defined]
            ab = alpha + beta
            if _posterior_signal(b, args, fc.get(b.id, 0)):  # type: ignore[attr-defined]
                signals.append("posterior")
            row: dict[str, object] = {
                "id": b.id,  # type: ignore[attr-defined]
                "content": b.content,  # type: ignore[attr-defined]
                "lock_level": b.lock_level,  # type: ignore[attr-defined]
                "alpha": alpha,
                "beta": beta,
                "posterior_mean": round(alpha / ab, 3) if ab else 0.0,
                "corroboration_count": b.corroboration_count,  # type: ignore[attr-defined]
                "signals": sorted(set(signals)),
            }
            # #1681: no label for a user lock. The labels are keyed by the
            # repository store's content hashes, so a lookup would show the
            # label of a repository belief that only shares its text.
            label = (
                None if is_user_scope_lock(b)
                else gl.get(b.content_hash)  # type: ignore[attr-defined]
            )
            if label is not None:
                row["core_gate_label"] = label
            # #1681: as `aelf locked --json` and `aelf search --json` do.
            if is_user_scope_lock(b):
                row["scope"] = "user"
            rows.append(row)
        print(json.dumps(rows, indent=2), file=out)  # type: ignore[arg-type]
        return

    for b in results:
        alpha = b.alpha  # type: ignore[attr-defined]
        beta = b.beta  # type: ignore[attr-defined]
        corr = b.corroboration_count  # type: ignore[attr-defined]
        ab = alpha + beta
        parts: list[str] = []
        if b.lock_level != LOCK_NONE:  # type: ignore[attr-defined]
            parts.append("LOCK")
        if _corroboration_signal(b, args, ep.get(b.id, 0)):  # type: ignore[attr-defined]
            parts.append(f"CORR={corr}")
        if _posterior_signal(b, args, fc.get(b.id, 0)):  # type: ignore[attr-defined]
            parts.append(f"α={alpha:.1f}")
            parts.append(f"β={beta:.1f}")
            parts.append(f"μ={alpha / ab:.3f}")
        tag = f" [{','.join(parts)}]" if parts else ""
        # #1681: tag a user-store lock after its id, as `aelf locked` does.
        scope_tag = " [user]" if is_user_scope_lock(b) else ""
        print(f"{b.id}{scope_tag}{tag}: {b.content}", file=out)  # type: ignore[arg-type, attr-defined]


def _cmd_core(args: argparse.Namespace, out: object) -> int:
    """Surface load-bearing beliefs: locked ∪ corroborated ∪ high-posterior.

    Spec: docs/design/feature-aelf-core.md. No new store method — composition over
    list_locked_beliefs(), list_belief_ids(), and get_belief().

    Opens through `open_store_for_read()` since #1416. All three reads,
    so a store the caller cannot write is still listable; on the
    read-only fallback no expired-lock sweep has run (#1314), so the
    locked arm carries the same staleness `aelf locked` does there.
    """
    from aelfrice.user_locks import FALLBACK_LIST, l0_lock_set

    store = _open_store_for_report("core")
    try:
        # #1681: the user locks too, read-only and never created, after
        # the repository's, minus any a repository lock near-duplicates:
        # the L0 set the hooks inject.
        locked: list[object] = (
            [] if args.no_locked
            else list(l0_lock_set(store, fallback=FALLBACK_LIST))
        )
        candidates: list[object] = []
        # #1635: read once; the gate and the labels both use it, and the
        # labels cover the locked beliefs too.
        episodes = store.corroboration_episodes()
        feedback_counts = store.posterior_feedback_counts()
        gate_labels: dict[str, str] = {}
        if not args.locked_only:
            qualifying: list[Belief] = []
            for bid in store.list_belief_ids():
                b = store.get_belief(bid)
                if b is None or b.lock_level != LOCK_NONE:
                    continue
                if _qualifies_core(
                    b, args, episodes.get(b.id, 0),
                    feedback_counts.get(b.id, 0),
                ):
                    qualifying.append(b)
            # #1638: the content gate on the two non-lock arms, one label
            # lookup for the whole selection. Unlabeled beliefs pass.
            admitted, gate_labels = store.gate_core_candidates(
                qualifying, episodes,
            )
            candidates.extend(admitted)
    finally:
        store.close()
    _emit_core(
        locked, candidates, args, out, episodes, gate_labels, feedback_counts,
    )
    return 0


def _cmd_promote(args: argparse.Namespace, out: object) -> int:
    """Promote agent_inferred -> user_validated. Alias of `aelf validate`."""
    return _cmd_validate(args, out)


def _cmd_resolve(args: argparse.Namespace, out: object) -> int:
    """Resolve all unresolved CONTRADICTS threads via the v1.0.1 tie-breaker."""
    _ = args
    from aelfrice.contradiction import (
        auto_resolve_all_contradictions,
        find_unresolved_contradictions,
    )

    store = _open_store()
    try:
        unresolved = find_unresolved_contradictions(store)
        if not unresolved:
            print("no unresolved contradictions", file=out)  # type: ignore[arg-type]
            return 0
        results = auto_resolve_all_contradictions(store)
    finally:
        store.close()
    for r in results:
        if r.refused_reason is not None:
            print(
                f"refused: {r.winner_id} {r.loser_id} ({r.refused_reason})",
                file=out,  # type: ignore[arg-type]
            )
        else:
            print(
                f"resolved: {r.winner_id} supersedes {r.loser_id} "
                f"({r.rule_fired})",
                file=out,  # type: ignore[arg-type]
            )
    skipped = len(unresolved) - len(results)
    if skipped > 0:
        print(
            f"skipped {skipped} pair(s) with missing endpoints",
            file=out,  # type: ignore[arg-type]
        )
    return 0


def _cmd_feedback(args: argparse.Namespace, out: object) -> int:
    valence = _FEEDBACK_VALENCES.get(args.signal)
    if valence is None:
        print(f"signal must be 'used' or 'harmful', got: {args.signal}",
              file=sys.stderr)
        return 1
    store = _open_store()
    # #1681: exact ids only, as before. See `_refuse_user_store_id`.
    if _refuse_user_store_id("feedback", args.belief_id, store):
        store.close()
        return 1
    try:
        result = apply_feedback(
            store=store,
            belief_id=args.belief_id,
            valence=valence,
            source=args.source,
        )
    except ValueError as exc:
        print(f"feedback error: {exc}", file=sys.stderr)
        store.close()
        return 1
    finally:
        # store.close is fine to call twice; redundant in error path.
        try:
            store.close()
        except Exception as exc:  # noqa: BLE001 - defensive close in finally
            _debug_log("feedback store close failed: %s", exc)
    if result.skipped_locked:
        # #1168 lock floor. Recorded, not applied — say so plainly rather
        # than printing an "alpha 9.000->9.000" no-op the user has to
        # decode. Exit 0: the event was accepted and audited.
        print(
            f"recorded {args.signal} for {args.belief_id} but did not move "
            "it: the belief carries a user lock, and a lock is ground "
            "truth that passive feedback does not change. To change it, "
            f"run `aelf unlock {args.belief_id}` first (or `aelf delete` / "
            "`aelf demote`), then re-lock the corrected statement.",
            file=out,  # type: ignore[arg-type]
        )
    else:
        print(
            f"applied {args.signal} to {args.belief_id}: "
            f"alpha {result.prior_alpha:.3f}->{result.new_alpha:.3f}, "
            f"beta {result.prior_beta:.3f}->{result.new_beta:.3f}",
            file=out,  # type: ignore[arg-type]
        )
    if result.propagated:
        print(
            f"propagated to {len(result.propagated)} connected belief(s) "
            "via edge valence",
            file=out,  # type: ignore[arg-type]
        )
    _feed_log_event(
        # #1168: a suppressed event must not log as applied — `aelf feed`
        # would otherwise report a posterior move that never happened.
        "feedback.locked_not_applied" if result.skipped_locked
        else "feedback.applied",
        args.belief_id,
        None,
        kind="feedback",
        signal=args.signal,
        source=args.source,
        prior_alpha=result.prior_alpha,
        new_alpha=result.new_alpha,
        posterior_applied=result.posterior_applied,
    )
    return 0


def _cmd_stats(args: argparse.Namespace, out: object) -> int:
    from aelfrice import __version__ as _aelf_version  # noqa: PLC0415
    from aelfrice.feature_status import printable_path, render_features

    all_stores = bool(getattr(args, "all_stores", False))
    # #1834: resolve once, so the store and rule lines name the store
    # the counts and the HRR line come from.
    selection = resolve_store()
    # #1796: which store this is, and the rule that chose it. As main
    # prints them, except a character UTF-8 can't encode, so a path from an
    # undecodable byte prints instead of crashing.
    header = (
        f"version:           {_aelf_version}",
        f"store:             {printable_path(str(selection.path))}",
        f"store rule:        {printable_path(selection.describe())}",
    )
    try:
        store = open_store_for_read(selection)
    except StoreNotFound as exc:
        # #2025: no counts, which would read as those of a store that is
        # not there. Nothing is opened or created. The default view ends
        # here; the all-stores view goes on with the listed stores and the
        # user store's line.
        print("\n".join((*header, printable_path(str(exc)))), file=out)  # type: ignore[arg-type]
        if all_stores:
            missing_view: str = render_features(selection.path, all_stores=True)
            print(missing_view, end="", file=out)  # type: ignore[arg-type]
        return 0
    try:
        n_beliefs = store.count_beliefs()
        n_threads = store.count_edges()
        n_locked = store.count_locked()
        n_history = store.count_feedback_events()
        phantoms = store.count_phantom_lifecycle()
    finally:
        store.close()
    print("\n".join(header), file=out)  # type: ignore[arg-type]
    print(f"beliefs:           {n_beliefs}", file=out)  # type: ignore[arg-type]
    # v1.1.0 user-facing rename: "edges" -> "threads". Internal schema
    # keeps `edges`.
    print(f"threads:           {n_threads}", file=out)  # type: ignore[arg-type]
    print(f"locked:            {n_locked}", file=out)  # type: ignore[arg-type]
    print(f"feedback events:   {n_history}", file=out)  # type: ignore[arg-type]
    # #980: phantom (speculative) lifecycle visibility. `latest` is the
    # ISO timestamp of the most recent live phantom; show the date only.
    ph_latest = phantoms.latest[:10] if phantoms.latest else "—"
    print(  # type: ignore[arg-type]
        f"phantoms:          {phantoms.active} active · "
        f"{phantoms.promoted} promoted · {phantoms.retired} retired "
        f"(latest: {ph_latest})",
        file=out,
    )
    print(_format_hrr_persist_status_line(selection.path), file=out)  # type: ignore[arg-type]
    features: str = render_features(selection.path, all_stores=all_stores)
    print(features, end="", file=out)  # type: ignore[arg-type]
    return 0


def _format_hrr_persist_status_line(store_path: Path) -> str:
    """Return the ``hrr.persist_state`` summary line for ``aelf status`` (#696).

    `store_path` is the store `aelf status` already resolved, rather
    than a fresh `db_path()`, so the line reports the same store (#1834).
    """
    from aelfrice.hrr_index import (  # noqa: PLC0415
        HRRStructIndexCache,
        last_build_seconds as _last_build_seconds,
    )
    from aelfrice.retrieval import is_hrr_persist_enabled  # noqa: PLC0415
    from aelfrice.store import MemoryStore as _MemoryStore  # noqa: PLC0415
    try:
        _store = _MemoryStore(":memory:")
        try:
            cache = HRRStructIndexCache(
                store=_store,
                dim=512,
                store_path=str(store_path),
                persist_enabled=is_hrr_persist_enabled(),
            )
            state = cache.resolve_persist_state()
        finally:
            _store.close()
    except Exception:  # noqa: BLE001
        return "hrr.persist_state: unknown (probe error)"
    enabled = bool(state.get("enabled", False))
    if enabled:
        on_disk = int(state.get("on_disk_bytes", 0))  # type: ignore[arg-type]
        lbs = _last_build_seconds()
        suffix = f", last build {lbs:.3f}s" if lbs is not None else ""
        return f"hrr.persist_state:  on {on_disk} bytes{suffix}"
    else:
        reason = state.get("reason") or "disabled"
        return f"hrr.persist_state:  off ({reason})"


# Academic-suite targets that are scaffolded but not yet runnable at v1.0.0.
# Each entry maps target name -> phase that activates it.
# See benchmarks/README.md for status detail.
_BENCH_INERT_TARGETS: Final[dict[str, str]] = {
    "mab": "v1.2.0 (P2 — triple extraction port)",
    "locomo": "v1.2.0 (P2 — ingest pipeline port)",
    "longmemeval": "v1.2.0 (P2 — ingest pipeline port)",
    "structmemeval": "v1.2.0 (P2 — ingest pipeline port)",
    "amabench": "v1.2.0 (P2 — ingest pipeline port)",
    # `all` is no longer inert — it dispatches via benchmarks.run.main_all().
}


def _cmd_gate(args: argparse.Namespace, out: object) -> int:
    """Aggregate open `gate:*` issues into a single screenful (#475).

    `aelf gate list` (default verb) prints sections for `gate:ratify`,
    `gate:prereq`, `gate:bench` (label `bench-gated`), `gate:license` —
    one line per issue with ask-count + age for ratify, plain `#N title`
    for the rest. `--json` emits the same structure as machine-readable
    JSON for scripting.

    Repo is auto-detected from cwd's git remote, the same model the rest
    of the gh-driven tooling uses (aelf-claim.sh, aelf-scan.sh).
    """
    from aelfrice import gate_list as _gl
    verb = (getattr(args, "gate_verb", None) or "list").lower()
    if verb != "list":
        print(
            f"aelf gate: unknown verb {verb!r}. Known: list.",
            file=out,  # type: ignore[arg-type]
        )
        return 2
    try:
        report = _gl.collect()
    except _gl.GhError as e:
        print(f"aelf gate list: {e}", file=out)  # type: ignore[arg-type]
        return 1
    if getattr(args, "gate_json", False):
        print(_gl.format_json(report), end="", file=out)  # type: ignore[arg-type]
    else:
        print(_gl.format_text(report), end="", file=out)  # type: ignore[arg-type]
    return 0


def _cmd_bench(args: argparse.Namespace, out: object) -> int:
    """Run a benchmark target.

    Default (no target / 'synthetic'): the v0.9.0-rc synthetic harness —
    seed an in-memory store with a 16-belief corpus and score retrieval.
    Fully reproducible across runs (latency varies).

    `all`: dispatches to benchmarks.run.main_all() — the v2.0
    reproducibility harness ratified 2026-05-06 (#437). Subprocess each
    adapter at the canonical headline cut (full per the override),
    merge into one schema-v2 JSON. Requires --out PATH.

    Academic-suite single-name targets (mab, locomo, longmemeval,
    structmemeval, amabench) are still scaffolded but inert at this
    cut; invoke them directly with `python -m benchmarks.<name>_adapter`
    until they get a sub-subcommand wrapper.

    Stdlib-only utilities exposed today:
      verify-clean PATH        contamination gate over a retrieval JSON
      longmemeval-score PREDS GT  scoring without aelfrice imports
    """
    import json
    target = (args.target or "synthetic").lower()

    if target == "all":
        import sys as _sys
        from pathlib import Path as _Path
        if not getattr(args, "bench_out", None):
            print("aelf bench all: --out PATH is required.", file=out)  # type: ignore[arg-type]
            return 2
        # `benchmarks/` is the top-level academic-suite directory; per
        # pyproject.toml it is dev-only and not packaged in the wheel.
        # The harness is therefore reachable only from a source
        # checkout. Detect cwd, push onto sys.path, then import.
        cwd = _Path.cwd()
        if not (cwd / "benchmarks" / "run.py").exists():
            print(
                "aelf bench all: must be run from an aelfrice source "
                "checkout (cwd has no benchmarks/run.py).\n"
                "  git clone https://github.com/robotrocketscience/aelfrice && "
                "cd aelfrice && uv sync && aelf bench all --out PATH",
                file=out,  # type: ignore[arg-type]
            )
            return 2
        if str(cwd) not in _sys.path:
            _sys.path.insert(0, str(cwd))
        from benchmarks import run as _bench_run
        adapters_filter: tuple[str, ...] | None = None
        if getattr(args, "bench_adapters", None):
            adapters_filter = tuple(
                a.strip() for a in args.bench_adapters.split(",") if a.strip()
            )
        return _bench_run.main_all(
            out_path=_Path(args.bench_out),
            canonical=bool(getattr(args, "bench_canonical", False)),
            adapters=adapters_filter,
            smoke=bool(getattr(args, "bench_smoke", False)),
        )

    if target == "synthetic":
        db = ":memory:" if args.db is None else str(Path(args.db))
        store = MemoryStore(db)
        try:
            seed_corpus(store)
            report = run_benchmark(
                store, aelfrice_version=_AELFRICE_VERSION, top_k=args.top_k
            )
        finally:
            store.close()
        print(json.dumps(report.to_dict(), indent=2), file=out)  # type: ignore[arg-type]
        return 0

    _DEV_TARGETS_MOVED: dict[str, str] = {
        "verify-clean": "python -m benchmarks.verify_clean",
        "longmemeval-score": "python -m benchmarks.longmemeval_score",
        "posterior-residual": "python -m benchmarks.posterior_ranking",
    }
    if target in _DEV_TARGETS_MOVED:
        print(
            f"aelf bench {target} has moved. Run "
            f"`{_DEV_TARGETS_MOVED[target]} ...` from a source checkout.",
            file=out,  # type: ignore[arg-type]
        )
        return 2

    if target in _BENCH_INERT_TARGETS:
        phase = _BENCH_INERT_TARGETS[target]
        print(
            f"aelf bench {target}: scaffolded but not runnable at "
            f"aelfrice {_AELFRICE_VERSION}.\n"
            f"Activates in {phase}.\n"
            f"See benchmarks/README.md for the full activation roadmap.",
            file=out,  # type: ignore[arg-type]
        )
        return 2

    print(
        f"aelf bench: unknown target {target!r}.\n"
        f"Known targets: synthetic (default), "
        f"{', '.join(sorted(_BENCH_INERT_TARGETS))}.\n"
        f"Dev-only benchmarks moved to "
        f"`python -m benchmarks.<name>`: "
        f"{', '.join(sorted(_DEV_TARGETS_MOVED))}.",
        file=out,  # type: ignore[arg-type]
    )
    return 2


def _cmd_eval(args: argparse.Namespace, out: object) -> int:
    """Run the relevance-calibration harness (#365 R4 Phase B).

    Reuses ``aelfrice.eval_harness`` to score a synthetic corpus of
    ``(query, known_belief, noise_beliefs)`` fixtures and report
    P@K / ROC-AUC / Spearman ρ. Default corpus is the public synthetic
    fixture at ``benchmarks/posterior_ranking/fixtures/default.jsonl``,
    present only in a repo checkout (not packaged in the wheel — wheel
    installs must pass ``--corpus PATH``); ``--corpus PATH`` points at
    any JSONL with the same row schema.

    Determinism contract (#365 ship gate): same ``(corpus, --k, --seed)``
    -> bytes-identical output across reruns.

    Output formats:
      default   human-readable text block (same shape as
                ``audit_rebuild_log.py --calibrate-corpus``)
      --json    one JSON object per run with the report fields
                (machine-readable; intended for the R5 CI surface).

    Exit codes:
      0  report printed
      1  corpus missing or empty
      2  usage error (--k <= 0)
    """
    import json as _json

    from aelfrice import eval_harness  # noqa: PLC0415

    if args.eval_k <= 0:
        print("aelf eval: --k must be positive", file=out)  # type: ignore[arg-type]
        return 2

    corpus_path: Path = args.eval_corpus or eval_harness.DEFAULT_CALIBRATION_CORPUS
    if not corpus_path.is_file():
        print(
            f"aelf eval: calibration corpus not found: {corpus_path}",
            file=out,  # type: ignore[arg-type]
        )
        return 1

    fixtures = eval_harness.load_calibration_fixtures(corpus_path)
    if not fixtures:
        print(
            f"aelf eval: corpus is empty: {corpus_path}",
            file=out,  # type: ignore[arg-type]
        )
        return 1

    report = eval_harness.run_calibration_on_fixtures(
        fixtures, k=args.eval_k, seed=args.eval_seed,
    )

    if args.eval_json:
        payload = {
            "corpus": str(corpus_path),
            "seed": args.eval_seed,
            "k": report.k,
            "n_queries": report.n_queries,
            "n_truncated_queries": report.n_truncated_queries,
            "n_observations": report.n_observations,
            "p_at_k": report.p_at_k,
            "roc_auc": report.roc_auc,
            "spearman_rho": report.spearman_rho,
        }
        print(
            _json.dumps(payload, sort_keys=True, separators=(",", ":")),
            file=out,  # type: ignore[arg-type]
        )
    else:
        text = eval_harness.format_calibration_report(
            report, corpus_path=corpus_path, seed=args.eval_seed,
        )
        # ``format_calibration_report`` already terminates with "\n";
        # use ``end=""`` to avoid a double-newline trailing the block.
        print(text, file=out, end="")  # type: ignore[arg-type]
    return 0


def _cmd_label(args: argparse.Namespace, out: object) -> int:
    """Thin shim: dispatch to label_cli.cmd_label (#859)."""
    from aelfrice.label_cli import cmd_label
    return cmd_label(args, out)


def _effective_scope(args: argparse.Namespace) -> SettingsScope:
    """Return the explicit `--scope` if given, else auto-detect."""
    scope = getattr(args, "scope", None)
    if scope == "user" or scope == "project":
        return scope
    project_root_arg = getattr(args, "project_root", None)
    project_root = (
        Path(project_root_arg) if project_root_arg is not None else None
    )
    return detect_default_scope(cwd=project_root)


def _resolve_settings_path(args: argparse.Namespace) -> Path:
    settings_path = getattr(args, "settings_path", None)
    if settings_path is not None:
        return Path(settings_path)
    project_root_arg = getattr(args, "project_root", None)
    project_root = (
        Path(project_root_arg) if project_root_arg is not None else None
    )
    return default_settings_path(_effective_scope(args), project_root=project_root)


def _cmd_project_warm(args: argparse.Namespace, out: object) -> int:
    """Hook entry-point: pre-load the project's SQLite + OS page cache.

    Called by the CwdChanged hook (HOME repo) on every cd. Silent
    no-op for unknown paths, denied paths, and the debounce window —
    we never block, never error, and never write to stdout. The hook
    fires fan-out across many cd events and any noise on stdout would
    leak into the upstream tool's session log.
    """
    del out  # silent path
    debounce = args.debounce if args.debounce is not None else _PROJECT_WARM_DEBOUNCE
    try:
        _warm_path(Path(args.path), debounce_seconds=debounce)
    except Exception:  # noqa: BLE001
        # The hook fan-out semantics demand "never propagate". A
        # broken warm should never block the user's prompt.
        return 0
    return 0


def _maybe_reconcile_claude_memory_at_setup() -> None:
    """#1089 one-shot claude-memory reconcile, run from ``aelf setup``.

    Sentinel-gated per project inside ``maybe_reconcile_claude_memory`` —
    the first run is the "consent event": it is announced on stderr and
    flips the #985 write-through mirror on for this project (unless
    explicitly opted out via env/TOML). Best-effort so a store-less/fresh
    host never breaks setup. Module-level (not inlined in ``_cmd_setup``)
    so ordering-focused setup tests can neutralise it with one mock.

    Gated on the project actually having a claude-memory directory: consent
    is deferred until there is memory to sync, so a fresh host that has not
    adopted the auto-memory tool is untouched (and no sentinel is written).
    A later `aelf setup` or `aelf reconcile-claude-memory` grants consent
    once the directory exists; the doctor row nudges toward it.
    """
    try:
        from aelfrice.claude_memory import (
            derive_memory_dir,
            reconcile_sentinel_path,
        )
        from aelfrice.claude_memory_reconcile import (
            maybe_reconcile_claude_memory,
        )

        if not derive_memory_dir(os.getcwd()).is_dir():
            return  # no memory to reconcile yet — defer consent

        store = _open_store()
        try:
            cm_rec = maybe_reconcile_claude_memory(
                store,
                project_path=os.getcwd(),
                sentinel_path=reconcile_sentinel_path(db_path()),
            )
        finally:
            store.close()
        if cm_rec.ran:
            print(
                f"aelfrice: claude-memory — {cm_rec.reason}; the "
                "write-through mirror is now ON for this project (disable "
                "with AELFRICE_MIRROR_CLAUDE_MEMORY=0 or [memory] "
                "mirror_claude_memory=false).",
                file=sys.stderr,
            )
    except Exception as exc:  # noqa: BLE001 — reconcile must never break setup
        print(
            f"aelfrice: claude-memory reconcile skipped — {exc}",
            file=sys.stderr,
        )


def _install_commit_ingest_git_hook_only(scope: SettingsScope, out: object) -> None:
    """Install commit ingest as this repository's git `post-commit` hook (#1698, #1907)."""
    if os.environ.get("AELF_NO_GIT_HOOK_INSTALL") == "1":
        # The test suite runs inside a real checkout whose hooks directory
        # every worktree shares; it sets this so setup can't write there.
        print(
            "commit-ingest git hook not installed (AELF_NO_GIT_HOOK_INSTALL=1)",
            file=out,  # type: ignore[arg-type]
        )
        return
    command = resolve_commit_ingest_command(scope)
    gh = install_commit_ingest_git_hook(Path.cwd(), command=command)
    messages = {
        "installed": f"installed the commit-ingest git hook in {gh.path}",
        "already_present": f"commit-ingest git hook already installed in {gh.path}",
        "not_a_repo": (
            "commit ingest not installed: this directory is not in a git "
            "repository. Run `aelf setup` inside a repository to install "
            "it."
        ),
        "foreign_hook": (
            f"commit ingest not installed: aelfrice edits {gh.path} only when "
            "it is an executable, LF-only sh or bash script it can restore "
            "exactly. To add commit ingest yourself, put these lines in it:\n"
            + git_hook_command_line(command)
        ),
        "shared_hooks_dir": (
            "commit ingest not installed: core.hooksPath is set outside this "
            f"repository's own config, so {gh.path} would run for other "
            "repositories too. Set core.hooksPath in this repository's "
            "config, or add the hook yourself."
        ),
        "tracked_hooks_dir": (
            f"commit ingest not installed: {gh.path} is inside the work tree, "
            "so the hook, with this machine's paths, would be committed."
        ),
    }
    print(messages[gh.status], file=out)  # type: ignore[arg-type]


def _setup_commit_ingest_git_hook(
    scope: SettingsScope, settings_path: Path, out: object,
) -> None:
    """Install commit ingest as this repository's git `post-commit` hook,
    and drop the PostToolUse entry it replaces (#1698).

    The old entry is removed from both the user and the project settings
    file, not just this run's scope: one left in the other scope would
    keep firing beside the git hook under a different session key.
    """
    settings_paths = {settings_path, default_settings_path("user"),
                      default_settings_path("project")}
    for sp in sorted(settings_paths):
        old = uninstall_commit_ingest_hook(
            sp, command_basename=COMMIT_INGEST_SCRIPT_NAME,
        )
        if old.removed:
            print(
                f"removed the old commit-ingest PostToolUse entry from {old.path}",
                file=out,  # type: ignore[arg-type]
            )
    _install_commit_ingest_git_hook_only(scope, out)


def _unsetup_commit_ingest_git_hook(out: object) -> bool:
    """Remove this repository's commit-ingest block (#1698). Returns
    whether one was removed. Skipped under AELF_NO_GIT_HOOK_INSTALL=1,
    like the install."""
    if os.environ.get("AELF_NO_GIT_HOOK_INSTALL") == "1":
        return False
    gh = uninstall_commit_ingest_git_hook(Path.cwd())
    if gh.status != "removed":
        return False
    print(
        f"removed the commit-ingest block from {gh.path}",
        file=out,  # type: ignore[arg-type]
    )
    return True


def _claude_settings_would_change(
    args: argparse.Namespace, path: Path,
) -> bool:
    """Whether `aelf setup` for the claude host would write the settings
    file at `path` (#1812).

    It runs every settings edit setup makes in a `settings_dry_run`, which
    writes nothing. In place of the commit-ingest git hook it runs only
    the removal of the old commit-ingest entry from `path`, the one part
    of that step that edits this file. It resolves the hook programs as
    they are on `PATH` now, or, inside `programs_installed_in`, as a uv
    migration would leave them (`_claude_settings_change_after_install`).
    """
    import io

    from aelfrice.setup import settings_dry_run

    scope = _effective_scope(args)
    raw_cmd = getattr(args, "command", None)
    command = raw_cmd if raw_cmd is not None else resolve_hook_command(scope)
    with settings_dry_run(path) as txn:
        _reconcile_claude_settings(
            args, path, scope, command, _setup_timeouts(args), io.StringIO(),
            lambda: uninstall_commit_ingest_hook(
                path, command_basename=COMMIT_INGEST_SCRIPT_NAME,
            ),
        )
    return txn.dirty


def _iter_settings_command_strings(hooks: dict[object, object]) -> list[str]:
    """Extract non-empty command strings from Claude settings.json `hooks`."""
    commands: list[str] = []
    for entries in hooks.values():
        if not isinstance(entries, list):
            continue
        for entry in cast(list[object], entries):
            if not isinstance(entry, dict):
                continue
            inner = cast(dict[str, object], entry).get("hooks")
            if not isinstance(inner, list):
                continue
            for hook in cast(list[object], inner):
                if not isinstance(hook, dict):
                    continue
                hook_dict = cast(dict[str, object], hook)
                if hook_dict.get("type") != "command":
                    continue
                cmd = hook_dict.get("command")
                if isinstance(cmd, str) and cmd.strip():
                    commands.append(cmd.strip())
    return commands


def _hook_basename_and_program(stripped: str) -> tuple[str, str] | None:
    """Resolve `(basename, formatted_program)` for an `aelf-*` hook command."""
    from aelfrice import launcher

    keys = launcher.command_program_keys(stripped)
    if not keys:
        return None
    try:
        tokens = launcher.command_tokens(stripped)
    except ValueError:
        return None
    if not tokens:
        return None
    if launcher.is_unquoted_spaced_command(stripped):
        resolved = launcher.existing_program_path(stripped)
        prog = str(resolved) if resolved is not None else tokens[0]
    else:
        prog = launcher.quote_command_path(tokens[0])
    return keys[-1], prog


def _settings_programs_by_basename(path: Path) -> dict[str, str]:
    """Map each `aelf-*` hook basename in `path` to the command program
    string currently stored there (#1957)."""
    from aelfrice.setup import read_settings

    if not path.is_file():
        return {}
    try:
        data = read_settings(path)
    except (OSError, ValueError):
        return {}
    hooks = data.get("hooks")
    if not isinstance(hooks, dict):
        return {}
    programs: dict[str, str] = {}
    for stripped in _iter_settings_command_strings(cast(dict[object, object], hooks)):
        parsed = _hook_basename_and_program(stripped)
        if parsed is None:
            continue
        base, prog = parsed
        programs.setdefault(base, prog)
    return programs


def _claude_settings_change_after_install(
    args: argparse.Namespace, path: Path, programs_folder: Path,
) -> tuple[bool, dict[str, tuple[str, str]]]:
    """Whether `aelf setup` would write the settings file at `path` once
    a uv migration has installed the hook programs in `programs_folder`,
    and each hook command in `path` that install changes, as its command
    in the file now and after (#1812). It writes nothing."""
    from aelfrice.setup import programs_installed_in

    existing_programs = _settings_programs_by_basename(path)
    with programs_installed_in(programs_folder) as prediction:
        dirty = _claude_settings_would_change(args, path)
    moved: dict[str, tuple[str, str]] = {}
    for script_name, (_resolved_old, new) in prediction.moved.items():
        in_file = existing_programs.get(script_name)
        if in_file is not None and in_file != new:
            moved[script_name] = (in_file, new)
    return dirty, moved


class _UvMigrationSkipped(Exception):
    """`aelf setup` skips a pending uv migration and stops, writing
    nothing, and exits 0 with `notice` (#1812): the selected scope's
    settings folder can't be written, uv can't say where the migration
    would put the hook programs, and the settings need no other change.
    The migration runs on a later setup."""

    def __init__(self, notice: str) -> None:
        super().__init__(notice)
        self.notice = notice


def _uv_migration_programs_folder(
    args: argparse.Namespace | None = None,
) -> UvToolBinDir | None:
    """Where a uv migration that `aelf setup` would run now installs the
    hook programs, or None when no migration is pending
    (`lifecycle.pending_uv_migration`) (#1812).

    The answer's `path` is None when setup can't tell, and its `reason`
    says why: `uv tool dir --bin` failed, timed out, couldn't start, or
    printed something other than one absolute path
    (`lifecycle.uv_tool_bin_dir`), or the platform is Windows, where
    setup doesn't predict a `PATH` search. Setup then skips the migration
    (`_UvMigrationSkipped`). Raises `SetupInputError` when the migration
    marker can't be checked.
    """
    from aelfrice import lifecycle
    from aelfrice.setup import SetupInputError, unreadable_cause

    cache = getattr(args, "_uv_bin_dir_cache", None) if args is not None else None
    if isinstance(cache, dict) and "answer" in cache:
        return cast("UvToolBinDir | None", cache["answer"])

    try:
        uv_bin = lifecycle.pending_uv_migration()
    except OSError as exc:
        marker = Path(
            exc.filename if exc.filename is not None
            else lifecycle.MIGRATED_TO_UV_SENTINEL,
        )
        raise SetupInputError(unreadable_cause(marker, exc)) from exc
    if uv_bin is None:
        answer: UvToolBinDir | None = None
    elif not _setup_predicts_path_search():
        answer = lifecycle.UvToolBinDir(
            None, "setup doesn't predict a program search on Windows",
        )
    else:
        answer = lifecycle.uv_tool_bin_dir(uv_bin)
    if isinstance(cache, dict):
        cache["answer"] = answer
    return answer


def _setup_predicts_path_search() -> bool:
    """Whether setup predicts the `PATH` search a uv migration changes:
    not on Windows, where a program's file name takes a `PATHEXT` suffix
    (#1812)."""
    return sys.platform != "win32"


def _check_claude_settings_folder(
    args: argparse.Namespace, settings_path: Path,
) -> str | None:
    """Raise `SetupInputError` when `aelf setup` can't write
    `settings_path` in its folder, and return a skip notice when a
    pending uv migration can't be placed in a read-only folder (#1812).

    A missing folder or a folder we can write in is checked with
    `check_can_write_in`. In a folder we can't write in:
    - If `--migrate-to-uv` was passed (#1910), predict where a pending
      uv migration puts the hook programs and refuse when it would move
      a command (`settings_path` would change), or skip with a notice if
      `uv` cannot tell and settings need no other change.
    - Otherwise, refuse only when setup would change `settings_path`.
    """
    from aelfrice.setup import SetupInputError, check_can_write_in

    folder = settings_path.parent
    if not os.path.isdir(folder) or os.access(folder, os.W_OK | os.X_OK):
        check_can_write_in(folder)
        return None
    answer = (
        _uv_migration_programs_folder(args)
        if bool(getattr(args, "migrate_to_uv", False))
        else None
    )
    if answer is None or answer.path is None:
        if _claude_settings_would_change(args, settings_path):
            check_can_write_in(folder)
        if answer is None:
            return None
        return (
            f"aelf setup: skipped the uv migration (`uv tool install --force "
            f"aelfrice`), because {folder} can't be written to (Permission "
            "denied) and setup can't tell where the migration would put the "
            f"hook programs: {answer.reason}. The settings need no other "
            "change, so nothing was written. Setup runs the migration on a "
            "later run, once uv answers or the folder can be written to"
        )
    programs_folder = answer.path
    dirty, moved = _claude_settings_change_after_install(
        args, settings_path, programs_folder,
    )
    if not dirty:
        return None
    if not moved:
        check_can_write_in(folder)
        return None
    other_changes = _claude_settings_would_change(args, settings_path)
    also = (
        f" (in addition to other edits setup would make to {settings_path})"
        if other_changes
        else ""
    )
    old, new = next(iter(moved.values()))
    others = len(moved) - 1
    tail = (
        "" if others == 0
        else f", and {others} other hook command"
        f"{'' if others == 1 else 's'} the same way"
    )
    raise SetupInputError(
        f"{folder} can't be written to (Permission denied), and the uv "
        "migration setup runs first (`uv tool install --force aelfrice`) "
        f"would install the hook programs in {programs_folder}, so setup "
        f"would change {settings_path}{also}: {old} to {new}{tail}",
        "Fix its permissions, and run setup again",
    )


def _settings_change_after_migration(
    args: argparse.Namespace, migration: MigrationResult | None,
) -> str | None:
    """The refusal `aelf setup` prints when, after the uv migration it
    just ran, it would change settings in a folder you can't write in, or
    None (#1812).

    The preflight predicts where the migration puts the hook programs,
    and in a folder you can't write in it starts the migration only when
    uv said where (`_check_claude_settings_folder`). The prediction
    assumes the install succeeds and puts the programs there, so setup
    runs its settings edits again after a migration it started, and
    refuses there, before it writes the settings, when they would now
    change them: the install failed, or uv wrote the programs somewhere
    other than the folder `uv tool dir --bin` named. By then the
    migration has run. Setup clears the Claude auto-install opt-out only
    after this check passes, so a refusal here leaves it as it was.
    """
    if migration is None or not migration.attempted:
        return None
    path = _resolve_settings_path(args)
    folder = path.parent
    if not os.path.isdir(folder) or os.access(folder, os.W_OK | os.X_OK):
        return None
    if not _claude_settings_would_change(args, path):
        return None
    when = (
        "after the uv migration it just ran"
        if migration.succeeded
        else "after the failed uv migration"
    )
    return (
        f"setup failed: aelf setup: {folder} can't be written to (Permission denied), "
        f"and with the hook programs on PATH {when}, setup would change "
        f"{path}; the settings weren't changed. Fix its permissions, and run "
        "setup again"
    )


def _setup_claude_preflight(args: argparse.Namespace) -> None:
    """Read the files `aelf setup` for the claude host edits before it
    writes anything, and raise `SetupInputError` for one it can't use
    (#1812): the settings file and the folder it is written in, the
    slash-commands folder, and the opt-out ledger it clears the claude
    host from and records each `--no-X` flag in
    (`_sync_setup_opt_outs_and_stamp`). Raises `_UvMigrationSkipped`,
    after those checks pass, when setup skips a pending uv migration and
    writes nothing (`_check_claude_settings_folder`)."""
    from aelfrice.auto_install import check_opt_out_ledger
    from aelfrice.setup import (
        check_settings_for_setup,
        check_slash_commands_dest,
    )

    settings_path = _resolve_settings_path(args)
    check_settings_for_setup(settings_path)
    skipped = _check_claude_settings_folder(args, settings_path)
    slash_dest = getattr(args, "slash_commands_dir", None)
    check_slash_commands_dest(Path(slash_dest) if slash_dest else None)
    wants = {
        hook_name: bool(getattr(args, flag, True))
        for flag, hook_name in _SETUP_FLAG_TO_HOOK_NAME.items()
    }
    check_opt_out_ledger(
        removing=CLAUDE_HOST,
        add_hooks=[name for name, on in wants.items() if not on],
        remove_hooks=[name for name, on in wants.items() if on],
    )
    # After every check, so a file setup can't use is still refused.
    if skipped is not None:
        raise _UvMigrationSkipped(skipped)


def _setup_codex_preflight(
    args: argparse.Namespace, skills_dest: Path | None,
) -> bool:
    """Read the files `aelf setup --host codex` reads besides hooks.json
    before it writes anything, and raise `SetupInputError` for one it
    can't use (#1812). Returns whether the Claude settings wire aelfrice
    hooks, which decides whether setup writes the Claude opt-out.

    `install_codex_hooks` reads hooks.json and refuses before it writes,
    so the checks here cover the rest: the skills folder, unless
    `--no-codex-skills`, the Claude settings, and the opt-out ledger when
    setup would write it.
    """
    from aelfrice.auto_install import check_opt_out_ledger
    from aelfrice.host_codex import (
        check_codex_skills_dest,
        claude_host_has_aelfrice_hooks,
    )
    from aelfrice.setup import USER_SETTINGS_PATH

    if skills_dest is not None and getattr(args, "codex_skills", True):
        check_codex_skills_dest(skills_dest)
    claude_wired = claude_host_has_aelfrice_hooks(USER_SETTINGS_PATH)
    if not claude_wired:
        check_opt_out_ledger(adding=CLAUDE_HOST)
    return claude_wired


def _setup_input_refusal(args: argparse.Namespace) -> str | None:
    """The refusal `aelf setup` prints for a file it reads and can't use,
    or None (#1812). `main` calls this ahead of the update check, as it
    calls `_setup_home_refusal`, and each host's executor reads the same
    files again before its first write. A skipped uv migration
    (`_UvMigrationSkipped`) passes through to the caller, which exits 0."""
    from aelfrice.host_codex import CodexHomeError, resolve_agents_skills_dir
    from aelfrice.setup import SetupInputError

    host = host_of(args)
    try:
        if host == CODEX_HOST:
            skills_dest: Path | None = None
            if getattr(args, "codex_skills", True):
                try:
                    skills_dest = resolve_agents_skills_dir()
                except CodexHomeError:
                    # The executor refuses with its own message.
                    return None
            _setup_codex_preflight(args, skills_dest)
        elif host == CLAUDE_HOST:
            _setup_claude_preflight(args)
        else:
            return None
    except SetupInputError as exc:
        if host == CODEX_HOST:
            return f"setup --host codex: {exc}"
        return f"setup failed: aelf setup: {exc}"
    return None


def _cmd_setup(args: argparse.Namespace, out: object) -> int:
    """Install the hooks, reporting a contended or foreign-written
    settings.json instead of failing with a traceback (#1161)."""
    try:
        return _cmd_setup_locked(args, out)
    except FileLockTimeout as exc:
        print(
            f"setup aborted: another aelfrice process is writing "
            f"settings.json ({exc}). Nothing was changed; re-run "
            f"`aelf setup`.",
            file=out,  # type: ignore[arg-type]
        )
        return 1
    except SettingsChangedDuringTransaction as exc:
        print(f"setup aborted: {exc}", file=out)  # type: ignore[arg-type]
        return 1
    except (
        json.JSONDecodeError,
        UnicodeError,
        ValueError,
        OSError,
        RecursionError,
    ) as exc:
        print(f"setup failed: {exc}", file=sys.stderr)
        return 1


def _cmd_setup_locked(args: argparse.Namespace, out: object) -> int:
    return _host_command(_SETUP_BY_HOST, "setup", args)(args, out)


_CLAUDE_SETUP_HOOK_EVENTS: Final[tuple[str, ...]] = (
    "UserPromptSubmit",
    "SessionStart",
    "Stop",
    "SubagentStop",
    "PreToolUse",
    "PostToolUse",
    "PreCompact",
    "PostCompact",
)


def _preflight_dotdir(dotdir: Path) -> None:
    if dotdir.is_symlink() and not dotdir.exists():
        raise ValueError(f"aelfrice state directory is a broken symlink: {dotdir}")
    if dotdir.exists() and not dotdir.is_dir():
        raise NotADirectoryError(
            f"aelfrice state directory is not a directory: {dotdir}"
        )


def _setup_timeouts(args: argparse.Namespace) -> Callable[[str], int | None]:
    """The timeout `aelf setup` gives each installer's entries (#1161): an
    explicit `--timeout`, or the wall-clock bound its manifest row
    declares, so `aelf setup` and the auto-install merge agree on the
    budget."""
    from aelfrice.auto_install import manifest_timeouts_by_installer

    manifest_timeouts = manifest_timeouts_by_installer()

    def timeout_for(installer: str) -> int | None:
        raw_timeout = getattr(args, "timeout", None)
        if raw_timeout is not None:
            return cast(int, raw_timeout)
        return manifest_timeouts.get(installer)

    return timeout_for


def _print_claude_prune_summary(prune: Any, out: object) -> None:
    """Print removed stale and collapsed duplicate hook summaries."""
    if prune.total_removed:
        events = ", ".join(
            f"{event}={count}"
            for event, count in sorted(prune.removed_per_event.items())
        )
        print(
            f"pruned {prune.total_removed} stale aelf-* hook entr"
            f"{'y' if prune.total_removed == 1 else 'ies'} "
            f"({events}) from {prune.settings_path}",
            file=out,  # type: ignore[arg-type]
        )
    if prune.total_duplicates_removed:
        # #1161: `aelf setup` repairs duplicates here, before reconciling
        # installs, so the install pass sees a single entry per hook and
        # its "already installed" report is truthful.
        dupe_events = ", ".join(
            f"{event}={count}"
            for event, count in sorted(prune.duplicates_per_event.items())
        )
        print(
            f"collapsed {prune.total_duplicates_removed} duplicate "
            f"aelf-* hook entr"
            f"{'y' if prune.total_duplicates_removed == 1 else 'ies'} "
            f"({dupe_events}) from {prune.settings_path}",
            file=out,  # type: ignore[arg-type]
        )


def _reconcile_claude_core_hooks(
    args: argparse.Namespace,
    path: Path,
    scope: SettingsScope,
    timeout_for: Callable[[str], int | None],
    out: object,
) -> None:
    """Install transcript-ingest, SessionStart, Stop, statusline, and PreCompact hooks."""
    status_message = getattr(args, "status_message", None)
    if getattr(args, "transcript_ingest", True):
        ti_command = resolve_transcript_logger_command(scope)
        ti_result = install_transcript_ingest_hooks(
            path, command=ti_command, timeout=timeout_for("transcript_ingest"),
        )
        if ti_result.installed:
            print(
                f"installed transcript-ingest hooks "
                f"({', '.join(ti_result.installed)}) in {ti_result.path} "
                f"(command={ti_command!r})",
                file=out,  # type: ignore[arg-type]
            )
        if ti_result.already:
            print(
                f"transcript-ingest hooks already installed for "
                f"({', '.join(ti_result.already)}) in {ti_result.path}",
                file=out,  # type: ignore[arg-type]
            )
    if getattr(args, "session_start", True):
        ss_command = resolve_session_start_hook_command(scope)
        ss_result = install_session_start_hook(
            path, command=ss_command, timeout=timeout_for("session_start"),
            status_message=status_message,
        )
        verb = "SessionStart hook already installed in" if ss_result.already_present else "installed SessionStart hook in"
        print(f"{verb} {ss_result.path} (command={ss_command!r})", file=out)  # type: ignore[arg-type]
    if getattr(args, "stop_hook", True):
        st_command = resolve_stop_hook_command(scope)
        st_result = install_stop_hook(
            path, command=st_command, timeout=timeout_for("stop"),
            status_message=status_message,
        )
        verb = "Stop hook already installed in" if st_result.already_present else "installed Stop hook in"
        print(f"{verb} {st_result.path} (command={st_command!r})", file=out)  # type: ignore[arg-type]
    if not bool(getattr(args, "no_statusline", False)):
        sl = install_statusline(path)
        if sl.mode == "installed":
            print(
                f"installed statusline in {sl.path} (command='aelf statusline')",
                file=out,  # type: ignore[arg-type]
            )
        elif sl.mode == "composed":
            print(
                f"composed statusline into existing command in {sl.path}",
                file=out,  # type: ignore[arg-type]
            )
        elif sl.mode == "skipped":
            print(
                f"statusline NOT installed in {sl.path}: existing "
                f"statusLine looks complex (shell metacharacters). "
                f"To enable update notifications append "
                f"' ; aelf statusline 2>/dev/null' to your existing "
                f"statusLine command manually.",
                file=out,  # type: ignore[arg-type]
            )
    if getattr(args, "rebuilder", False):
        pc_command = resolve_pre_compact_hook_command(scope)
        pc_result = install_pre_compact_hook(
            path,
            command=pc_command,
            timeout=getattr(args, "timeout", None),
            status_message=status_message,
        )
        verb = "PreCompact hook already installed in" if pc_result.already_present else "installed PreCompact hook in"
        print(f"{verb} {pc_result.path} (command={pc_command!r})", file=out)  # type: ignore[arg-type]


def _reconcile_claude_guard_and_capture_hooks(
    args: argparse.Namespace,
    path: Path,
    scope: SettingsScope,
    timeout_for: Callable[[str], int | None],
    out: object,
) -> None:
    """Install PreToolUse, PostToolUse, and SubagentStop hooks enabled on `args`."""
    specs: tuple[
        tuple[str, str, Callable[[SettingsScope], str], Callable[..., Any], str, str, str],
        ...,
    ] = (
        (
            "search_tool",
            "search_tool",
            lambda s: resolve_search_tool_command(s),
            lambda p, **kw: install_search_tool_hook(p, **kw),
            "search-tool hook",
            "search-tool PreToolUse hook",
            "",
        ),
        (
            "search_tool_bash",
            "search_tool_bash",
            lambda s: resolve_search_tool_bash_command(s),
            lambda p, **kw: install_search_tool_bash_hook(p, **kw),
            "search-tool-bash hook",
            "search-tool-bash PreToolUse:Bash hook",
            "",
        ),
        (
            "lock_guard_edit",
            "lock_guard_edit",
            lambda s: resolve_lock_guard_edit_command(s),
            lambda p, **kw: install_lock_guard_edit_hook(p, **kw),
            "lock-guard-edit hook",
            "lock-guard-edit PreToolUse:Write|Edit|MultiEdit|NotebookEdit hook",
            "",
        ),
        (
            "pre_issue_guard",
            "pre_issue_guard",
            lambda s: resolve_pre_issue_guard_command(s),
            lambda p, **kw: install_pre_issue_guard_hook(p, **kw),
            "pre-issue-guard hook",
            "pre-issue-guard PreToolUse:Bash hook",
            "",
        ),
        (
            "claude_memory_mirror",
            "claude_memory_mirror",
            lambda s: resolve_claude_memory_mirror_command(s),
            lambda p, **kw: install_claude_memory_mirror_hook(p, **kw),
            "claude-memory-mirror hook",
            "claude-memory-mirror PostToolUse hook",
            "; inert until AELFRICE_MIRROR_CLAUDE_MEMORY or [memory] mirror_claude_memory is set",
        ),
        (
            "agent_context",
            "agent_context",
            lambda s: resolve_agent_context_command(s),
            lambda p, **kw: install_agent_context_hook(p, **kw),
            "agent-context hook",
            "agent-context PreToolUse:Agent hook",
            "",
        ),
        (
            "subagent_stop",
            "subagent_stop",
            lambda s: resolve_subagent_stop_hook_command(s),
            lambda p, **kw: install_subagent_stop_hook(p, **kw),
            "subagent-stop hook",
            "subagent-stop SubagentStop hook",
            "",
        ),
    )
    for attr, tkey, resolve_fn, install_fn, already_lbl, install_lbl, suffix in specs:
        if not getattr(args, attr, True):
            continue
        cmd = resolve_fn(scope)
        res = install_fn(path, command=cmd, timeout=timeout_for(tkey))
        if res.already_present:
            print(
                f"{already_lbl} already installed in {res.path} (command={cmd!r})",
                file=out,  # type: ignore[arg-type]
            )
        else:
            print(
                f"installed {install_lbl} in {res.path} (command={cmd!r}){suffix}",
                file=out,  # type: ignore[arg-type]
            )


def _reconcile_claude_settings(
    args: argparse.Namespace,
    path: Path,
    scope: SettingsScope,
    command: str,
    timeout_for: Callable[[str], int | None],
    out: object,
    commit_ingest_step: Callable[[], object],
) -> None:
    """Every settings edit `aelf setup` for the claude host makes, in the
    open settings transaction for `path`, with a line on `out` for each.
    `commit_ingest_step` runs where commit ingest is set up."""
    status_message = getattr(args, "status_message", None)
    prune = prune_broken_aelf_hooks(path)
    _print_claude_prune_summary(prune, out)
    result = install_user_prompt_submit_hook(
        path,
        command=command,
        timeout=timeout_for("user_prompt_submit"),
        status_message=status_message,
    )
    if result.already_present:
        print(
            f"hook already installed in {result.path} "
            f"(command={command!r})",
            file=out,  # type: ignore[arg-type]
        )
    else:
        print(
            f"installed UserPromptSubmit hook in {result.path} "
            f"(command={command!r})",
            file=out,  # type: ignore[arg-type]
        )
    _reconcile_claude_core_hooks(args, path, scope, timeout_for, out)
    if getattr(args, "commit_ingest", True):
        commit_ingest_step()
    _reconcile_claude_guard_and_capture_hooks(args, path, scope, timeout_for, out)


def _format_uv_migration_notice(migration: MigrationResult | None) -> str | None:
    """Return a status notice string for a uv migration, or None when silent."""
    if migration is None:
        return None
    if (
        not migration.attempted
        and migration.reason == "already migrated (sentinel exists)"
    ):
        return None
    if migration.reason == "already on uv tool":
        return None
    verb = (
        "migrated"
        if migration.succeeded
        else "migration failed"
        if migration.attempted
        else "migration skipped"
    )
    return f"aelfrice: {verb}: {migration.reason}"


def _run_setup_best_effort_housekeeping() -> None:
    """Run non-fatal MCP cleanup and temporal-spine auto-backfill during setup."""
    try:
        from aelfrice.mcp_cleanup import maybe_clean_up_mcp

        mcp_cleanup = maybe_clean_up_mcp()
        if mcp_cleanup.ran:
            for note in mcp_cleanup.notes:
                print(f"aelfrice: mcp cleanup — {note}", file=sys.stderr)
    except Exception as exc:  # noqa: BLE001 — cleanup must never break setup
        print(f"aelfrice: mcp cleanup skipped — {exc}", file=sys.stderr)
    try:
        from aelfrice.temporal_spine import maybe_backfill_temporal_spine

        _spine_store = _open_store()
        try:
            cached_bf = getattr(_spine_store, "_spine_backfill_result", None)
            if cached_bf is not None and getattr(cached_bf, "ran", False):
                spine_reason = str(getattr(cached_bf, "reason", ""))
                spine_ran = True
            else:
                spine_bf = maybe_backfill_temporal_spine(_spine_store)
                spine_ran = spine_bf.ran
                spine_reason = spine_bf.reason
        finally:
            _spine_store.close()
        if spine_ran:
            print(f"aelfrice: temporal spine — {spine_reason}", file=sys.stderr)
    except Exception as exc:  # noqa: BLE001 — auto-backfill must never break setup
        print(f"aelfrice: temporal spine backfill skipped — {exc}", file=sys.stderr)


def _finish_claude_setup(args: argparse.Namespace, out: object) -> None:
    """Install slash commands, sync opt-outs/stamp, and print next-step guidance."""
    slash_dest = getattr(args, "slash_commands_dir", None)
    slash_dest_path = Path(slash_dest) if slash_dest else None
    sc_result = install_slash_commands(slash_dest_path)
    if sc_result.written:
        print(
            f"installed {len(sc_result.written)} slash command(s) in "
            f"{sc_result.dest_dir}: {', '.join(sc_result.written)}",
            file=out,  # type: ignore[arg-type]
        )
    if sc_result.pruned:
        print(
            f"removed {len(sc_result.pruned)} stale slash command(s) from "
            f"{sc_result.dest_dir}: {', '.join(sc_result.pruned)}",
            file=out,  # type: ignore[arg-type]
        )
    if not sc_result.written and not sc_result.pruned:
        print(
            f"slash commands already up to date in {sc_result.dest_dir}",
            file=out,  # type: ignore[arg-type]
        )
    if not getattr(args, "sessionstart_recap", True):
        print(
            f"SessionStart recap disabled (saved in {_auto_install.OPT_OUT_PATH}; "
            "re-run `aelf setup` or `aelf setup --sessionstart-recap` to re-enable).",
            file=out,  # type: ignore[arg-type]
        )
    _sync_setup_opt_outs_and_stamp(args)
    project_root = getattr(args, "project_root", None)
    _print_setup_next_step(
        out,
        _ONBOARD_IN_AGENT,
        start=Path(project_root) if project_root else None,
    )
    _print_setup_jsonl_history_hint(out)


def _cmd_setup_claude(args: argparse.Namespace, out: object) -> int:
    """`aelf setup` for the claude host: settings.json and slash commands."""
    from aelfrice.setup import SetupInputError

    # #1812: read every file setup edits before the first write.
    try:
        _setup_claude_preflight(args)
    except SetupInputError as exc:
        print(_doctor_text(f"setup failed: aelf setup: {exc}"), file=sys.stderr)
        return 1
    except _UvMigrationSkipped as exc:
        print(_doctor_text(exc.notice), file=sys.stderr)
        return 0

    # #1915 / #1935: validate dotdir, broken symlink on settings.json,
    # other-scope settings, and git hook writability before mutating
    # ~/.aelfrice markers, creating settings.json.lock, or running migrations.
    _preflight_dotdir(_auto_install.AELFRICE_DOTDIR)
    scope = _effective_scope(args)
    path = _resolve_settings_path(args)
    validate_settings_file(
        path, check_events=_CLAUDE_SETUP_HOOK_EVENTS, check_writable=False,
    )
    if getattr(args, "commit_ingest", True):
        other_paths = {
            default_settings_path("user"),
            default_settings_path("project"),
        }
        for sp in sorted(other_paths):
            if sp != path:
                validate_settings_file(sp, check_events=("PostToolUse",))
        if os.environ.get("AELF_NO_GIT_HOOK_INSTALL") != "1":
            git_err = preflight_commit_ingest_git_hook_install(
                Path.cwd(), command=resolve_commit_ingest_command(scope),
            )
            if git_err is not None:
                raise OSError(git_err)

    migration: MigrationResult | None = None
    if bool(getattr(args, "migrate_to_uv", False)):
        migration = maybe_migrate_to_uv()
    migration_notice = _format_uv_migration_notice(migration)
    # #1812: the preflight read the hook programs before the migration.
    refusal = _settings_change_after_migration(args, migration)
    if refusal is not None:
        if migration_notice is not None:
            print(migration_notice, file=sys.stderr)
        print(_doctor_text(refusal), file=sys.stderr)
        return 1
    from aelfrice.auto_install import remove_host_opt_out

    if remove_host_opt_out(CLAUDE_HOST):
        print(
            "cleared claude host auto-install opt-out (#1053)",
            file=out,  # type: ignore[arg-type]
        )
    if migration_notice is not None:
        print(migration_notice, file=sys.stderr)
    _run_setup_best_effort_housekeeping()
    _maybe_reconcile_claude_memory_at_setup()
    scope = _effective_scope(args)
    path = _resolve_settings_path(args)
    command = args.command if args.command is not None else resolve_hook_command(scope)
    cleanup = clean_dangling_shims()
    for removed_path in cleanup.removed:
        print(
            f"cleaned dangling shim: {removed_path}",
            file=out,  # type: ignore[arg-type]
        )
    with settings_transaction(path):
        _reconcile_claude_settings(
            args, path, scope, command, _setup_timeouts(args), out,
            lambda: _setup_commit_ingest_git_hook(scope, path, out),
        )
    _finish_claude_setup(args, out)
    return 0


# Map argparse dest -> opt-out ledger entry name in `opt-out-hooks.json`.
# Most entries match a manifest hook `name`; `sessionstart_recap` is an
# in-hook feature toggle read by `hook._recap_enabled` (#1891). A `False`
# value on the arg means the user passed --no-X, so the corresponding
# entry is opted out (and stays opted out across upgrades, per #623).
_SETUP_FLAG_TO_HOOK_NAME: Final[dict[str, str]] = {
    "transcript_ingest": "transcript_ingest",
    "commit_ingest": "commit_ingest",
    "session_start": "session_start",
    "sessionstart_recap": "sessionstart_recap",
    "stop_hook": "stop_lock_prompt",
    "search_tool": "search_tool",
    "search_tool_bash": "search_tool_bash",
    "lock_guard_edit": "lock_guard_edit",
    "pre_issue_guard": "pre_issue_guard",
    "claude_memory_mirror": "claude_memory_mirror",
    "agent_context": "agent_context",
    "subagent_stop": "subagent_stop",
}


def _sync_setup_opt_outs_and_stamp(args: argparse.Namespace) -> None:
    """Reflect --no-X flags into the opt-out file; bump auto-install stamp.

    Called at the end of `_cmd_setup`. For each --no-* default-on flag
    the user passed, record the opt-out so a later bare `pipx upgrade
    aelfrice` + first `aelf <cmd>` does NOT silently re-add the hook.
    Conversely, when the user re-runs `aelf setup` without --no-X for
    a hook they previously disabled, the opt-out is rescinded.

    The version stamp is bumped to the installed version unconditionally
    here — `aelf setup` is the explicit-opt-in entry point, so after it
    runs successfully the next `aelf <cmd>` should fast-path with no
    further work.
    """
    for flag, hook_name in _SETUP_FLAG_TO_HOOK_NAME.items():
        wants = bool(getattr(args, flag, True))
        if wants:
            _auto_install.remove_opt_out(hook_name, _auto_install.OPT_OUT_PATH)
        else:
            _auto_install.add_opt_out(hook_name, _auto_install.OPT_OUT_PATH)
    try:
        _auto_install.write_stamp(_auto_install.STAMP_PATH, _AELFRICE_VERSION)
    except OSError:
        # Stamp write failure is non-fatal — auto-install will retry on
        # the next `aelf <cmd>` invocation.
        pass


# How `_print_setup_next_step` names the onboard command on each host
# (#1859). The agent commands classify with the agent's model. The terminal
# command uses the regex classifier unless the direct-API classifier is
# configured, so it is named only where Codex has no `$aelf-onboard` skill.
_ONBOARD_IN_AGENT: Final[str] = "`/aelf:onboard .` in your agent"
_ONBOARD_IN_CODEX: Final[str] = "`$aelf-onboard .` in Codex"
_ONBOARD_IN_ANTIGRAVITY: Final[str] = "`aelf-onboard .` in Antigravity"
_ONBOARD_IN_TERMINAL: Final[str] = "`aelf onboard .`"


def _belief_count_without_writing(path: Path) -> int:
    """How many beliefs the store at `path` holds, leaving it unchanged.

    The handle is `read_only=True` rather than `open_store_for_read()`,
    whose writable first attempt migrates the store and sweeps expired
    locks. Codex setup opens no other store, and `AELFRICE_DB` can name
    a file aelfrice doesn't own. A store too old to read raises.

    Only a missing file counts as empty, and it isn't created, because
    Codex setup has never made one. A parent that is a file raises
    `NotADirectoryError`, since `aelf onboard` can't create that store.
    """
    try:
        os.stat(path)
    except FileNotFoundError:
        return 0
    store = MemoryStore(str(path), read_only=True)
    try:
        return store.count_beliefs()
    finally:
        store.close()


def _print_setup_next_step(
    out: object, onboard: str, *, start: Path | None = None,
) -> None:
    """One-line next-step hint when the active store is empty.

    Closes the loop on issue #116: after `aelf setup` succeeds in a
    fresh project the user otherwise gets no signal that the belief
    graph is empty and that hooks have nothing to retrieve. `onboard`
    names the command for the host just set up (#1859). `start` is the
    folder `--project-root` named, when it names one, and the hint
    describes that folder instead of the current one.

    A folder with no git work tree has no project to onboard, so the
    hint sends the user to one first. A `[store]` marker gives a folder
    its own store without git, so that folder counts as a project. Skips
    the hint when the store already has beliefs, when reading the store
    fails, and when git gives no answer about the folder, because
    anything that breaks should never derail setup itself and a real
    repository must not be told it isn't one.
    """
    try:
        selection = resolve_store(start)
        n = _belief_count_without_writing(selection.path)
    except Exception:  # pragma: no cover - defensive
        return
    if n != 0:
        return
    state = (
        GIT_STATE_WORK_TREE
        if selection.rule == STORE_RULE_MARKER
        else git_folder_state(start)
    )
    if state == GIT_STATE_UNKNOWN:
        return
    if state == GIT_STATE_WORK_TREE:
        print(
            "next step: this project's belief store is empty. "
            f"Run {onboard} to populate it.",
            file=out,  # type: ignore[arg-type]
        )
        return
    where = "repository" if state == GIT_STATE_OUTSIDE else "work tree"
    print(
        f"next step: this folder isn't in a git {where}. "
        f"Open a project first, then run {onboard}.",
        file=out,  # type: ignore[arg-type]
    )


def _print_setup_jsonl_history_hint(out: object) -> None:
    """One-line hint when historical the upstream auto-memory tool JSONLs exist on disk.

    Issue #115: a fresh aelf setup gives no signal that the user
    already has hundreds of session logs sitting unindexed at
    `~/.claude/projects/`. Surface the count + the batch-ingest
    invocation so they can choose to backfill.

    Quietly does nothing when the directory is missing or empty.
    Capped at counting up to 1000 files to keep setup fast.
    """
    projects_dir = _claude_projects_dir()
    if not projects_dir.is_dir():
        return
    count = 0
    for _ in projects_dir.glob("**/*.jsonl"):
        count += 1
        if count >= 1000:
            break
    if count == 0:
        return
    suffix = "+" if count >= 1000 else ""
    print(
        f"hint: {projects_dir} has {count}{suffix} historical "
        f"session JSONL(s). To ingest them retroactively: "
        f"`aelf ingest-transcript --batch {projects_dir}` "
        f"(see docs/user/INSTALL.md § Batch ingest of historical sessions "
        f"for the privacy trade-off).",
        file=out,  # type: ignore[arg-type]
    )


def _claude_host_has_any_hooks() -> bool:
    """True iff Claude user or project settings wire any aelfrice hook (#1907)."""
    from aelfrice.host_codex import claude_host_has_aelfrice_hooks
    from aelfrice.setup import USER_SETTINGS_PATH, SetupInputError

    paths = {USER_SETTINGS_PATH, default_settings_path("project")}
    for sp in sorted(paths):
        try:
            if claude_host_has_aelfrice_hooks(sp):
                return True
        except (SetupInputError, OSError):
            continue
    return False


def _cmd_setup_codex(
    args: argparse.Namespace,
    out: object,
    *,
    hooks_path: Path | None = None,
    skills_dest: Path | None = None,
) -> int:
    """`aelf setup --host codex`: write $CODEX_HOME/hooks.json (#1052).

    ``hooks_path`` / ``skills_dest`` override the real-HOME defaults so
    the CLI path is testable (#1136).
    """
    from aelfrice.host_codex import (
        CodexHomeError,
        codex_hooks_path,
        install_codex_hooks,
        resolve_agents_skills_dir,
    )

    try:
        target = (
            hooks_path if hooks_path is not None
            else codex_hooks_path(for_setup=True)
        )
    except CodexHomeError as exc:
        print(_doctor_text(f"setup --host codex: {exc}"), file=sys.stderr)
        return 1
    if skills_dest is None and getattr(args, "codex_skills", True):
        # #1812: a home with no skills folder Codex reads is refused
        # before anything is written.
        try:
            skills_dest = resolve_agents_skills_dir()
        except CodexHomeError as exc:
            print(
                _doctor_text(
                    f"setup --host codex: {exc}; nothing was written. Set "
                    "HOME to an absolute path, or pass --no-codex-skills",
                ),
                file=sys.stderr,
            )
            return 1
    from aelfrice.setup import SetupInputError

    # #1812: every other file setup reads, before hooks.json is written.
    try:
        claude_wired = _setup_codex_preflight(args, skills_dest)
    except SetupInputError as exc:
        print(_doctor_text(f"setup --host codex: {exc}"), file=sys.stderr)
        return 1
    want_commit_ingest = bool(getattr(args, "commit_ingest", True))
    if (
        want_commit_ingest
        and os.environ.get("AELF_NO_GIT_HOOK_INSTALL") != "1"
    ):
        git_err = preflight_commit_ingest_git_hook_install(
            Path.cwd(), command=resolve_commit_ingest_command("user"),
        )
        if git_err is not None:
            print(_doctor_text(f"setup --host codex: {git_err}"), file=sys.stderr)
            return 1
    result = install_codex_hooks(
        target,
        scope="user",
        force=bool(getattr(args, "force", False)),
        status_message=getattr(args, "status_message", None),
    )
    if result.error:
        print(_doctor_text(f"setup --host codex: {result.error}"), file=sys.stderr)
        return 1
    verb = "wrote" if result.changed else "already current:"
    print(
        _doctor_text(
            f"{verb} {result.path} "
            f"(events: {', '.join(result.installed_events)})",
        ),
        file=out,  # type: ignore[arg-type]
    )
    for line in result.guidance:
        print(_doctor_text(f"  next: {line}"), file=out)  # type: ignore[arg-type]
    if want_commit_ingest:
        _install_commit_ingest_git_hook_only("user", out)

    # Codex skills: the `$aelf-*` port of the `/aelf:*` slash commands.
    if getattr(args, "codex_skills", True):
        from aelfrice.host_codex import install_codex_skills

        try:
            sk = install_codex_skills(skills_dest)
        except (OSError, SetupInputError) as exc:
            # hooks.json is already written; fail the skills half with a
            # clear message instead of a raw traceback (#1136).
            print(
                _doctor_text(
                    f"setup --host codex: hooks written, but the skills "
                    f"install failed: {exc}",
                ),
                file=sys.stderr,
            )
            return 1
        if sk.written:
            print(
                _doctor_text(
                    f"installed {len(sk.written)} Codex skill(s) in "
                    f"{sk.dest_dir}: invoke as ${', $'.join(sk.written)}",
                ),
                file=out,  # type: ignore[arg-type]
            )
        if sk.pruned:
            print(
                _doctor_text(
                    f"removed {len(sk.pruned)} stale Codex skill(s) from "
                    f"{sk.dest_dir}: {', '.join(sk.pruned)}",
                ),
                file=out,  # type: ignore[arg-type]
            )
        if sk.skipped:
            print(
                _doctor_text(
                    f"skipped {len(sk.skipped)} skill name(s) already taken "
                    f"by non-aelfrice skills in {sk.dest_dir} (not "
                    f"overwritten): {', '.join(sk.skipped)}",
                ),
                file=out,  # type: ignore[arg-type]
            )
        for msg in sk.failed:
            print(_doctor_text(f"[warn] codex skill: {msg}"), file=out)  # type: ignore[arg-type]
        if not (sk.written or sk.pruned or sk.skipped or sk.failed):
            print(
                _doctor_text(
                    f"Codex skills already up to date in {sk.dest_dir}",
                ),
                file=out,  # type: ignore[arg-type]
            )
    # #1053: Codex-only user (no aelfrice hooks on the Claude host) ->
    # persist the claude auto-install opt-out so `aelf` invocations from
    # Codex hooks stop rewriting ~/.claude/settings.json. Dual-host
    # users (Claude hooks present) keep auto-install untouched.
    from aelfrice.auto_install import add_host_opt_out, read_host_opt_outs

    if claude_wired:
        print(
            "  note: Claude-host aelfrice hooks detected; leaving "
            "Claude auto-install enabled (dual-host).",
            file=out,  # type: ignore[arg-type]
        )
    elif CLAUDE_HOST not in read_host_opt_outs():
        try:
            add_host_opt_out(CLAUDE_HOST)
        except OSError as exc:
            # #1812: the preflight checked that setup can create or write
            # in this folder, so this reports a change after that check,
            # or a failure no check foresees, such as a full disk.
            print(
                _doctor_text(
                    "setup --host codex: hooks written, but the Claude "
                    f"auto-install opt-out couldn't be written: {exc}",
                ),
                file=sys.stderr,
            )
            return 1
        print(
            "  note: opted the claude host out of auto-install "
            "(#1053) — aelf will no longer rewrite "
            "~/.claude/settings.json at CLI entry. Undo with "
            "`aelf setup` (default claude host).",
            file=out,  # type: ignore[arg-type]
        )
    from aelfrice.host_codex import onboard_skill_installed

    _print_setup_next_step(
        out,
        _ONBOARD_IN_CODEX
        if onboard_skill_installed(skills_dest)
        else _ONBOARD_IN_TERMINAL,
    )
    return 0


def _cmd_unsetup_codex(
    args: argparse.Namespace,
    out: object,
    *,
    hooks_path: Path | None = None,
    skills_dest: Path | None = None,
) -> int:
    """`aelf unsetup --host codex`: remove aelfrice hooks.json entries.

    ``hooks_path`` / ``skills_dest`` override the real-HOME defaults so
    the CLI path is testable (#1136).
    """
    from aelfrice.host_codex import (
        CodexHomeError,
        codex_hooks_path,
        remove_codex_hooks,
    )

    want_commit_ingest = bool(getattr(args, "commit_ingest", True))
    keep_for_claude = want_commit_ingest and _claude_host_has_any_hooks()
    if (
        want_commit_ingest
        and not keep_for_claude
        and os.environ.get("AELF_NO_GIT_HOOK_INSTALL") != "1"
    ):
        git_err = preflight_commit_ingest_git_hook_uninstall(Path.cwd())
        if git_err is not None:
            print(_doctor_text(f"unsetup --host codex: {git_err}"), file=sys.stderr)
            return 1
    try:
        target = hooks_path if hooks_path is not None else codex_hooks_path()
    except CodexHomeError as exc:
        print(_doctor_text(f"unsetup --host codex: {exc}"), file=sys.stderr)
        return 1
    result = remove_codex_hooks(target)
    if result.error:
        print(_doctor_text(f"unsetup --host codex: {result.error}"), file=sys.stderr)
        return 1
    if result.changed:
        print(
            _doctor_text(
                f"removed aelfrice entries from {result.path} "
                f"(events: {', '.join(result.installed_events)})",
            ),
            file=out,  # type: ignore[arg-type]
        )
    else:
        print(
            _doctor_text(
                f"no aelfrice entries in {result.path}",
            ),
            file=out,  # type: ignore[arg-type]
        )
    if keep_for_claude:
        if os.environ.get("AELF_NO_GIT_HOOK_INSTALL") != "1":
            kept_path = commit_ingest_git_hook_path(Path.cwd())
            if kept_path is not None:
                print(
                    _doctor_text(
                        f"kept the commit-ingest block in {kept_path} "
                        "(Claude host still has aelfrice hooks installed)"
                    ),
                    file=out,  # type: ignore[arg-type]
                )
    elif want_commit_ingest:
        _unsetup_commit_ingest_git_hook(out)

    from aelfrice.host_codex import remove_codex_skills

    try:
        sk = remove_codex_skills(skills_dest)
    except CodexHomeError as exc:
        # #1812: Codex reads no user skills folder, so unsetup touches none.
        print(
            _doctor_text(f"no aelfrice Codex skills to remove: {exc}"),
            file=out,  # type: ignore[arg-type]
        )
        return 0
    except OSError as exc:
        print(
            _doctor_text(
                f"unsetup --host codex: skills removal failed: {exc}",
            ),
            file=sys.stderr,
        )
        return 1
    if sk.pruned:
        print(
            _doctor_text(
                f"removed {len(sk.pruned)} Codex skill(s) from {sk.dest_dir}: "
                f"{', '.join(sk.pruned)}",
            ),
            file=out,  # type: ignore[arg-type]
        )
    else:
        print(
            _doctor_text(
                f"no aelfrice Codex skills in {sk.dest_dir}",
            ),
            file=out,  # type: ignore[arg-type]
        )
    for msg in sk.failed:
        print(_doctor_text(f"[warn] codex skill: {msg}"), file=out)  # type: ignore[arg-type]
    return 0


def _doctor_text(text: str) -> str:
    """`text` with each character a UTF-8 stream can't encode written as a
    backslash escape. On Linux a path can hold a byte that isn't UTF-8,
    which `os.fsdecode` reads as a lone surrogate, so doctor prints each line
    through this to run on a strict UTF-8 stdout or stderr (#1812)."""
    return text.encode("utf-8", "backslashreplace").decode("utf-8")


def _cmd_doctor_codex(
    args: argparse.Namespace,
    out: object,
    *,
    codex_dir: Path | None = None,
    skills_dest: Path | None = None,
) -> int:
    """`aelf doctor --host codex`: scan the Codex host (#1052).

    Exit contract, stable for CI (#1430). **Exit 1** on a `$CODEX_HOME`
    that doesn't exist, isn't a directory, or can't be read (#1427), on a
    `hooks.json` that is present but unparseable or isn't UTF-8, on a
    `hooks.json` that holds `NaN`, `Infinity`, or `-Infinity`, on a
    `hooks.json` or a config.toml `[hooks]` table that Codex rejects
    whole, or a config.toml that isn't UTF-8 or that Codex's TOML parser rejects for its nesting
    or for a number out of range (#1812), or on wiring that is installed and broken: a hook command not
    present on disk, a partially installed hook set, a SessionStart group
    under the matcher an earlier release wrote, an event whose fire on a
    plain `codex` launch starts a command setup writes more than once,
    counting only handlers you have approved (#1812), the Codex ``hooks`` feature disabled while our handlers are
    installed, an installed ``$aelf-*`` skill that does not match what this
    build generates, or an ``aelf`` that does not resolve on ``PATH``
    (#1413).
    **Exit 0** when the wiring is simply absent — a machine that
    never ran ``aelf setup --host codex`` is a normal machine — and when
    zero ``[hooks.state]`` approvals are recorded, since approval keying is
    positional upstream and a zero count cannot distinguish "unapproved"
    from "keyed differently".

    ``codex_dir`` / ``skills_dest`` override the real-HOME defaults for
    tests (#1136).
    """
    from aelfrice.host_codex import CodexHomeError, doctor_codex

    _ = args
    try:
        report = doctor_codex(codex_dir)
    except CodexHomeError as exc:
        print(_doctor_text(f"doctor --host codex: {exc}"), file=sys.stderr)
        return 1
    ok = "ok" if report.hooks_file_valid else "-"
    print(
        _doctor_text(f"[i] codex home: {report.codex_dir}"),
        file=out,  # type: ignore[arg-type]
    )
    # #1812: doctor doesn't say a file it can't look up is there or not.
    present = (
        "unknown" if report.hooks_file_unknown is not None
        else report.hooks_file_present
    )
    print(
        f"[{ok}] codex hooks.json: present={present} "
        f"valid={report.hooks_file_valid} "
        f"aelfrice_handlers={report.owned_handler_count}",
        file=out,  # type: ignore[arg-type]
    )
    flag = (
        "unknown" if report.feature_flag_on is None
        else ("on" if report.feature_flag_on else "off")
    )
    # #1486: the count is host-wide. `[hooks.state]` keys are positional
    # digests with no path back to a command, so an approval cannot be
    # attributed to aelfrice; printing a bare number invited reading it as
    # ours. Filtering would need a key→command mapping the Codex source
    # marks for replacement, so the scope is named instead of guessed.
    print(
        f"[i] codex `hooks` feature: {flag}; approved [hooks.state] "
        f"entries: {report.approved_state_count} "
        f"(all hooks on this host, not only aelfrice)",
        file=out,  # type: ignore[arg-type]
    )
    from aelfrice.host_codex import (
        count_installed_codex_skills,
        orphaned_codex_skills,
        resolve_agents_skills_dir,
    )

    try:
        skills_dir: Path | None = (
            skills_dest if skills_dest is not None
            else resolve_agents_skills_dir()
        )
    except CodexHomeError as exc:
        # #1812: Codex reads no user skills folder, so doctor reads none.
        skills_dir = None
        print(
            _doctor_text(f"[i] codex skills ($aelf-*): none read: {exc}"),
            file=out,  # type: ignore[arg-type]
        )
    n_skills = (
        count_installed_codex_skills(skills_dir)
        if skills_dir is not None else 0
    )
    # #1486: the count globs `aelf-*`, so it includes skills for commands
    # this build no longer ships — which the bundle-driven integrity scan
    # cannot see. Reporting the orphan count on the same line is what makes
    # the two numbers reconcilable. Computed unconditionally because this
    # line describes the directory rather than judging it; the FAIL below
    # is the part gated on wiring.
    orphaned = (
        orphaned_codex_skills(skills_dir) if skills_dir is not None else []
    )
    if skills_dir is not None:
        print(
            _doctor_text(
                f"[i] codex skills ($aelf-*): {n_skills} installed "
                f"({len(orphaned)} orphaned) in {skills_dir}",
            ),
            file=out,  # type: ignore[arg-type]
        )
    for warning in report.warnings:
        print(
            _doctor_text(f"[warn] {warning}"),
            file=out,  # type: ignore[arg-type]
        )

    # #1430: a green exit on broken-but-parseable wiring is a false green.
    # Absent wiring stays exit 0 per the ruling on that issue — never having
    # run `aelf setup --host codex` is a normal machine. Wiring that is
    # installed and tampered with is not.
    from aelfrice.host_codex import modified_codex_skills

    faults = report.tampering()
    # Gated on wiring being installed, exactly as every hook-side fault is.
    # Without the gate a machine with no Codex wiring at all — but with
    # skills left behind, or skills that a release has since edited, since
    # `aelf upgrade` does not reinstall them — exits 1 with a tampering
    # message, which contradicts the "absent wiring stays 0" ruling.
    modified = (
        modified_codex_skills(skills_dir)
        if report.owned_handler_count and skills_dir is not None else []
    )
    if modified:
        faults.append(
            "installed $aelf-* skill(s) do not match what this build "
            "generates (edited, or left stale by an upgrade): "
            + ", ".join(modified)
            + " — re-run `aelf setup --host codex`",
        )
    # Same gate, same reason: an orphan on a machine with no Codex wiring is
    # a leftover, not a fault. With wiring installed it is a live surface —
    # the model can still invoke a slash command this build dropped.
    if orphaned and report.owned_handler_count:
        faults.append(
            "installed $aelf-* skill(s) are no longer part of this build "
            "(renamed or removed): "
            + ", ".join(orphaned)
            + " — re-run `aelf setup --host codex`",
        )
    # #1413: `uv tool install aelfrice` is the one supported channel, and it
    # puts `aelf` in a bin directory. Wiring installed while that name does
    # not resolve means the directory is off PATH, so nothing on the machine
    # can run `aelf` by name — and doctor is the only place that says so.
    #
    # Careful about what this does *not* claim, because the two surfaces
    # now differ. Since the rest of #1413 landed, the generated `$aelf-*`
    # skills DO invoke `aelf` by name, so they break the instant the name
    # stops resolving. Hook handlers do not: `aelf setup --host codex`
    # pins each one to an absolute `aelf-*` path whenever it can resolve
    # one. So the fault may name the skills and must not claim the
    # handlers resolve by name. It reports the PATH state itself, which
    # is what the operator ruling of 2026-08-12 specified.
    #
    # Same wiring gate as every fault above, and for the same reason: a
    # source checkout or a CI run with no `uv tool` install has no Codex
    # wiring and stays exit 0.
    from aelfrice import launcher

    if report.owned_handler_count and launcher.which_on_path("aelf") is None:
        faults.append(
            "Codex wiring is installed but `aelf` is not on PATH — the "
            "supported `uv tool install aelfrice` puts `aelf` in a bin "
            "directory this PATH does not reach, so no documented "
            "`aelf ...` command runs by name on this machine; install the "
            "CLI with `uv tool install aelfrice`, then put its bin "
            "directory on PATH with `uv tool update-shell`",
        )
    for fault in faults:
        print(_doctor_text(f"[FAIL] {fault}"), file=out)  # type: ignore[arg-type]

    if report.hooks_file_present and not report.hooks_file_valid:
        return 1
    # #1812: a `[hooks]` table Codex rejects whole loads no hook, the same
    # state as a hooks.json that doesn't parse.
    if report.config_hooks_rejected is not None:
        return 1
    # #1812: the same for a config.toml that isn't UTF-8 or that Codex's
    # TOML parser rejects whole for its nesting or a number out of range.
    if report.config_rejected is not None:
        return 1
    return 1 if faults else 0


def _cmd_setup_antigravity(
    args: argparse.Namespace,
    out: object,
    *,
    hooks_path: Path | None = None,
    skills_dest: Path | None = None,
    cli_settings_path: Path | None = None,
) -> int:
    """`aelf setup --host antigravity`: write `$ANTIGRAVITY_HOME/hooks.json` and skills."""
    from aelfrice.host_antigravity import (
        ANTIGRAVITY_STATUSLINE_COMMAND,
        ANTIGRAVITY_STATUSLINE_SUFFIX,
        AntigravityHomeError,
        antigravity_cli_settings_path,
        antigravity_hooks_path,
        install_antigravity_hooks,
        install_antigravity_skills,
        onboard_antigravity_skill_installed,
        resolve_antigravity_skills_dir,
    )

    try:
        target = hooks_path if hooks_path is not None else antigravity_hooks_path()
    except AntigravityHomeError as exc:
        print(f"setup --host antigravity: {exc}", file=sys.stderr)
        return 1
    result = install_antigravity_hooks(
        target,
        scope="user",
        force=bool(getattr(args, "force", False)),
    )
    if result.error:
        print(f"setup --host antigravity: {result.error}", file=sys.stderr)
        return 1
    verb = "wrote" if result.changed else "already current:"
    print(
        f"{verb} {result.path} "
        f"(events: {', '.join(result.installed_events)})",
        file=out,  # type: ignore[arg-type]
    )
    for line in result.guidance:
        print(f"  next: {line}", file=out)  # type: ignore[arg-type]

    skills_target = (
        skills_dest
        if skills_dest is not None
        else resolve_antigravity_skills_dir(target.parent)
    )
    try:
        sk = install_antigravity_skills(skills_target)
    except OSError as exc:
        print(
            f"setup --host antigravity: hooks written, but the skills "
            f"install failed: {exc}",
            file=sys.stderr,
        )
        return 1
    if sk.written:
        print(
            f"installed {len(sk.written)} Antigravity skill(s) in "
            f"{sk.dest_dir}: {', '.join(sk.written)}",
            file=out,  # type: ignore[arg-type]
        )
    if sk.pruned:
        print(
            f"removed {len(sk.pruned)} stale Antigravity skill(s) from "
            f"{sk.dest_dir}: {', '.join(sk.pruned)}",
            file=out,  # type: ignore[arg-type]
        )
    if sk.skipped:
        print(
            f"skipped {len(sk.skipped)} skill name(s) already taken "
            f"by non-aelfrice skills in {sk.dest_dir} (not "
            f"overwritten): {', '.join(sk.skipped)}",
            file=out,  # type: ignore[arg-type]
        )
    for msg in sk.failed:
        print(f"[warn] antigravity skill: {msg}", file=out)  # type: ignore[arg-type]
    if not (sk.written or sk.pruned or sk.skipped or sk.failed):
        print(
            f"Antigravity skills already up to date in {sk.dest_dir}",
            file=out,  # type: ignore[arg-type]
        )

    from aelfrice.auto_install import add_host_opt_out, read_host_opt_outs
    from aelfrice.host_antigravity import claude_host_has_aelfrice_hooks
    from aelfrice.setup import USER_SETTINGS_PATH

    if claude_host_has_aelfrice_hooks(USER_SETTINGS_PATH):
        print(
            "  note: Claude-host aelfrice hooks detected; leaving "
            "Claude auto-install enabled (dual-host).",
            file=out,  # type: ignore[arg-type]
        )
    elif CLAUDE_HOST not in read_host_opt_outs():
        add_host_opt_out(CLAUDE_HOST)
        print(
            "  note: opted the claude host out of auto-install "
            "(#1053) — aelf will no longer rewrite "
            "~/.claude/settings.json at CLI entry. Undo with "
            "`aelf setup` (default claude host).",
            file=out,  # type: ignore[arg-type]
        )
    if not getattr(args, "no_statusline", False):
        ag_settings = (
            cli_settings_path
            if cli_settings_path is not None
            else antigravity_cli_settings_path()
        )
        if (
            cli_settings_path is not None
            or ag_settings.exists()
            or ag_settings.parent.is_dir()
        ):
            sl = install_statusline(
                ag_settings,
                statusline_command=ANTIGRAVITY_STATUSLINE_COMMAND,
                statusline_suffix=ANTIGRAVITY_STATUSLINE_SUFFIX,
                extra_fields={"enabled": True},
            )
            if sl.mode == "installed":
                print(
                    f"installed statusline in {sl.path} "
                    f"(command={ANTIGRAVITY_STATUSLINE_COMMAND!r})",
                    file=out,  # type: ignore[arg-type]
                )
            elif sl.mode == "composed":
                print(
                    f"composed statusline into existing command in {sl.path}",
                    file=out,  # type: ignore[arg-type]
                )
            elif sl.mode == "already":
                pass  # silent: already wired
            elif sl.mode == "skipped":
                print(
                    f"statusline NOT installed in {sl.path}: existing "
                    f"statusLine looks complex (shell metacharacters). "
                    f"To enable update notifications append "
                    f"'{ANTIGRAVITY_STATUSLINE_SUFFIX}' to your existing "
                    f"statusLine command manually.",
                    file=out,  # type: ignore[arg-type]
                )
    _print_setup_next_step(
        out,
        _ONBOARD_IN_ANTIGRAVITY
        if onboard_antigravity_skill_installed(skills_target)
        else _ONBOARD_IN_TERMINAL,
    )
    return 0


def _cmd_unsetup_antigravity(
    args: argparse.Namespace,
    out: object,
    *,
    hooks_path: Path | None = None,
    skills_dest: Path | None = None,
    cli_settings_path: Path | None = None,
) -> int:
    """`aelf unsetup --host antigravity`: remove aelfrice hooks.json & skills."""
    from aelfrice.host_antigravity import (
        ANTIGRAVITY_STATUSLINE_COMMAND,
        ANTIGRAVITY_STATUSLINE_SUFFIX,
        AntigravityHomeError,
        antigravity_cli_settings_path,
        antigravity_hooks_path,
        remove_antigravity_hooks,
        remove_antigravity_skills,
        resolve_antigravity_skills_dir,
    )

    _ = args
    try:
        target = hooks_path if hooks_path is not None else antigravity_hooks_path()
    except AntigravityHomeError as exc:
        print(f"unsetup --host antigravity: {exc}", file=sys.stderr)
        return 1
    result = remove_antigravity_hooks(target)
    if result.error:
        print(f"unsetup --host antigravity: {result.error}", file=sys.stderr)
        return 1
    if result.changed:
        print(
            f"removed aelfrice entries from {result.path} "
            f"(events: {', '.join(result.installed_events)})",
            file=out,  # type: ignore[arg-type]
        )
    else:
        print(
            f"no aelfrice entries in {result.path}",
            file=out,  # type: ignore[arg-type]
        )

    skills_target = (
        skills_dest
        if skills_dest is not None
        else resolve_antigravity_skills_dir(target.parent)
    )
    try:
        sk = remove_antigravity_skills(skills_target)
    except OSError as exc:
        print(
            f"unsetup --host antigravity: skills removal failed: {exc}",
            file=sys.stderr,
        )
        return 1
    if sk.pruned:
        print(
            f"removed {len(sk.pruned)} Antigravity skill(s) from "
            f"{sk.dest_dir}: {', '.join(sk.pruned)}",
            file=out,  # type: ignore[arg-type]
        )
    else:
        print(
            f"no aelfrice Antigravity skills in {sk.dest_dir}",
            file=out,  # type: ignore[arg-type]
        )
    for msg in sk.failed:
        print(f"[warn] antigravity skill: {msg}", file=out)  # type: ignore[arg-type]
    ag_settings = (
        cli_settings_path
        if cli_settings_path is not None
        else antigravity_cli_settings_path()
    )
    sl = uninstall_statusline(
        ag_settings,
        statusline_command=ANTIGRAVITY_STATUSLINE_COMMAND,
        statusline_suffix=ANTIGRAVITY_STATUSLINE_SUFFIX,
    )
    if sl.mode == "removed":
        print(
            f"removed statusline from {sl.path}",
            file=out,  # type: ignore[arg-type]
        )
    elif sl.mode == "unwrapped":
        print(
            f"restored prior statusline command in {sl.path}",
            file=out,  # type: ignore[arg-type]
        )
    return 0


def _cmd_doctor_antigravity(
    args: argparse.Namespace,
    out: object,
    *,
    antigravity_dir: Path | None = None,
    skills_dest: Path | None = None,
) -> int:
    """`aelf doctor --host antigravity`: scan the Antigravity host."""
    from aelfrice import launcher
    from aelfrice.host_antigravity import (
        AntigravityHomeError,
        count_installed_antigravity_skills,
        doctor_antigravity,
        modified_antigravity_skills,
        orphaned_antigravity_skills,
        resolve_antigravity_skills_dir,
    )

    _ = args
    try:
        report = doctor_antigravity(antigravity_dir)
    except AntigravityHomeError as exc:
        print(f"doctor --host antigravity: {exc}", file=sys.stderr)
        return 1
    ok = "ok" if report.hooks_file_valid else "-"
    print(
        f"[i] antigravity home: {report.antigravity_dir}",
        file=out,  # type: ignore[arg-type]
    )
    print(
        f"[{ok}] antigravity hooks.json: present={report.hooks_file_present} "
        f"valid={report.hooks_file_valid} "
        f"aelfrice_handlers={report.owned_handler_count}",
        file=out,  # type: ignore[arg-type]
    )
    skills_dir = (
        skills_dest
        if skills_dest is not None
        else resolve_antigravity_skills_dir(report.antigravity_dir)
    )
    n_skills = count_installed_antigravity_skills(skills_dir)
    orphaned = orphaned_antigravity_skills(skills_dir)
    print(
        f"[i] antigravity skills (aelf-*): {n_skills} installed "
        f"({len(orphaned)} orphaned) in {skills_dir}",
        file=out,  # type: ignore[arg-type]
    )
    for warning in report.warnings:
        print(f"[warn] {warning}", file=out)  # type: ignore[arg-type]

    faults = report.tampering()
    modified = (
        modified_antigravity_skills(skills_dir)
        if report.owned_handler_count else []
    )
    if modified:
        faults.append(
            "installed aelf-* skill(s) do not match what this build "
            "generates (edited, or left stale by an upgrade): "
            + ", ".join(modified)
            + " — re-run `aelf setup --host antigravity`",
        )
    if orphaned and report.owned_handler_count:
        faults.append(
            "installed aelf-* skill(s) are no longer part of this build "
            "(renamed or removed): "
            + ", ".join(orphaned)
            + " — re-run `aelf setup --host antigravity`",
        )
    if report.owned_handler_count and launcher.which_on_path("aelf") is None:
        faults.append(
            "Antigravity wiring is installed but `aelf` is not on PATH — "
            "install the CLI with `uv tool install aelfrice`, then put its "
            "bin directory on PATH with `uv tool update-shell`",
        )
    for fault in faults:
        print(f"[FAIL] {fault}", file=out)  # type: ignore[arg-type]

    if report.hooks_file_present and not report.hooks_file_valid:
        return 1
    return 1 if faults else 0


def _cmd_unsetup(args: argparse.Namespace, out: object) -> int:
    """Remove the hooks, reporting lock contention rather than raising
    (#1161). Mirrors `_cmd_setup`."""
    try:
        return _cmd_unsetup_locked(args, out)
    except FileLockTimeout as exc:
        print(
            f"unsetup aborted: another aelfrice process is writing "
            f"settings.json ({exc}). Nothing was changed; re-run "
            f"`aelf unsetup`.",
            file=out,  # type: ignore[arg-type]
        )
        return 1
    except SettingsChangedDuringTransaction as exc:
        print(f"unsetup aborted: {exc}", file=out)  # type: ignore[arg-type]
        return 1
    except (
        json.JSONDecodeError,
        UnicodeError,
        ValueError,
        OSError,
        RecursionError,
    ) as exc:
        print(f"unsetup failed: {exc}", file=sys.stderr)
        return 1


def _cmd_unsetup_locked(args: argparse.Namespace, out: object) -> int:
    return _host_command(_UNSETUP_BY_HOST, "unsetup", args)(args, out)


def _unsetup_claude_commit_ingest(
    path: Path, codex_wired: bool, out: object,
) -> None:
    """Remove Claude commit-ingest settings hook and git hook block when not shared."""
    ci_result = uninstall_commit_ingest_hook(
        path, command_basename=COMMIT_INGEST_SCRIPT_NAME,
    )
    if ci_result.removed:
        print(
            f"removed {ci_result.removed} commit-ingest entr"
            f"{'y' if ci_result.removed == 1 else 'ies'} from {ci_result.path}",
            file=out,  # type: ignore[arg-type]
        )
    if codex_wired:
        kept_path = (
            commit_ingest_git_hook_path(Path.cwd())
            if os.environ.get("AELF_NO_GIT_HOOK_INSTALL") != "1"
            else None
        )
        if kept_path is not None:
            print(
                f"kept the commit-ingest block in {kept_path} "
                "(Codex host still has aelfrice hooks installed)",
                file=out,  # type: ignore[arg-type]
            )
        elif not ci_result.removed:
            print("no commit-ingest hook to remove", file=out)  # type: ignore[arg-type]
    else:
        removed_block = _unsetup_commit_ingest_git_hook(out)
        if not removed_block and not ci_result.removed:
            print("no commit-ingest hook to remove", file=out)  # type: ignore[arg-type]


def _run_unsetup_hook_specs(
    args: argparse.Namespace,
    specs: tuple[tuple[str, bool, Callable[[], Any], str], ...],
    out: object,
) -> None:
    """Remove enabled named Claude hooks in exact output order."""
    for attr, default, uninstall_fn, label in specs:
        if not getattr(args, attr, default):
            continue
        res = uninstall_fn()
        if res.removed == 0:
            print(f"no {label} hook in {res.path}", file=out)  # type: ignore[arg-type]
        else:
            print(
                f"removed {res.removed} {label} entr"
                f"{'y' if res.removed == 1 else 'ies'} from {res.path}",
                file=out,  # type: ignore[arg-type]
            )


def _unsetup_claude_core_phase(
    args: argparse.Namespace, path: Path, out: object,
) -> None:
    """Remove SessionStart, Stop, transcript-ingest, rebuilder, and statusline hooks."""
    _run_unsetup_hook_specs(
        args,
        (
            (
                "session_start",
                True,
                lambda: uninstall_session_start_hook(
                    path, command_basename=SESSION_START_HOOK_SCRIPT_NAME,
                ),
                "SessionStart",
            ),
            (
                "stop_hook",
                True,
                lambda: uninstall_stop_hook(
                    path, command_basename=STOP_HOOK_SCRIPT_NAME,
                ),
                "Stop",
            ),
        ),
        out,
    )
    if getattr(args, "transcript_ingest", True):
        ti_result = uninstall_transcript_ingest_hooks(
            path, command_basename=TRANSCRIPT_LOGGER_SCRIPT_NAME,
        )
        if not ti_result.removed:
            print(
                f"no transcript-ingest hooks in {ti_result.path}",
                file=out,  # type: ignore[arg-type]
            )
        else:
            for event, n in ti_result.removed.items():
                print(
                    f"removed {n} {event} entr"
                    f"{'y' if n == 1 else 'ies'} from {ti_result.path}",
                    file=out,  # type: ignore[arg-type]
                )
    _run_unsetup_hook_specs(
        args,
        (
            (
                "rebuilder",
                False,
                lambda: uninstall_pre_compact_hook(
                    path, command_basename="aelf-pre-compact-hook",
                ),
                "rebuilder PreCompact",
            ),
        ),
        out,
    )
    sl = uninstall_statusline(path)
    if sl.mode == "removed":
        print(f"removed statusline from {sl.path}", file=out)  # type: ignore[arg-type]
    elif sl.mode == "unwrapped":
        print(
            f"restored prior statusline command in {sl.path}",
            file=out,  # type: ignore[arg-type]
        )


def _unsetup_claude_tail_hooks(
    args: argparse.Namespace, path: Path, out: object,
) -> None:
    """Remove post-commit-ingest named Claude hooks in the active settings transaction."""
    specs: tuple[
        tuple[str, bool, Callable[[], Any], str],
        ...,
    ] = (
        (
            "claude_memory_mirror",
            True,
            lambda: uninstall_claude_memory_mirror_hook(
                path, command_basename=CLAUDE_MEMORY_MIRROR_SCRIPT_NAME,
            ),
            "claude-memory-mirror",
        ),
        (
            "search_tool",
            True,
            lambda: uninstall_search_tool_hook(
                path, command_basename=SEARCH_TOOL_SCRIPT_NAME,
            ),
            "search-tool",
        ),
        (
            "search_tool_bash",
            True,
            lambda: uninstall_search_tool_bash_hook(
                path, command_basename=SEARCH_TOOL_BASH_SCRIPT_NAME,
            ),
            "search-tool-bash",
        ),
        (
            "lock_guard_edit",
            True,
            lambda: uninstall_lock_guard_edit_hook(
                path, command_basename=LOCK_GUARD_EDIT_SCRIPT_NAME,
            ),
            "lock-guard-edit",
        ),
        (
            "pre_issue_guard",
            True,
            lambda: uninstall_pre_issue_guard_hook(
                path, command_basename=PRE_ISSUE_GUARD_SCRIPT_NAME,
            ),
            "pre-issue-guard",
        ),
        (
            "agent_context",
            True,
            lambda: uninstall_agent_context_hook(
                path, command_basename=AGENT_CONTEXT_SCRIPT_NAME,
            ),
            "agent-context",
        ),
        (
            "subagent_stop",
            True,
            lambda: uninstall_subagent_stop_hook(
                path, command_basename=SUBAGENT_STOP_SCRIPT_NAME,
            ),
            "subagent-stop",
        ),
    )
    _run_unsetup_hook_specs(args, specs, out)


def _cmd_unsetup_claude(args: argparse.Namespace, out: object) -> int:
    """`aelf unsetup` for the claude host: settings.json and slash commands."""
    from aelfrice.host_codex import codex_host_has_aelfrice_hooks

    path = _resolve_settings_path(args)
    validate_settings_file(
        path, check_events=_CLAUDE_SETUP_HOOK_EVENTS, check_writable=path.exists(),
    )
    codex_wired = codex_host_has_aelfrice_hooks()
    if (
        getattr(args, "commit_ingest", True)
        and not codex_wired
        and os.environ.get("AELF_NO_GIT_HOOK_INSTALL") != "1"
    ):
        git_err = preflight_commit_ingest_git_hook_uninstall(Path.cwd())
        if git_err is not None:
            raise OSError(git_err)
    with settings_transaction(path):
        if args.command is None:
            result = uninstall_user_prompt_submit_hook(
                path, command_basename=DEFAULT_HOOK_COMMAND
            )
            match_label = f"basename={DEFAULT_HOOK_COMMAND!r}"
        else:
            result = uninstall_user_prompt_submit_hook(path, command=args.command)
            match_label = f"command={args.command!r}"
        if result.removed == 0:
            print(
                f"no matching hook in {result.path} ({match_label})",
                file=out,  # type: ignore[arg-type]
            )
        else:
            print(
                f"removed {result.removed} hook entr"
                f"{'y' if result.removed == 1 else 'ies'} from {result.path} "
                f"({match_label})",
                file=out,  # type: ignore[arg-type]
            )
        _unsetup_claude_core_phase(args, path, out)
        if getattr(args, "commit_ingest", True):
            _unsetup_claude_commit_ingest(path, codex_wired, out)
        _unsetup_claude_tail_hooks(args, path, out)
    slash_dest = getattr(args, "slash_commands_dir", None)
    slash_dest_path = Path(slash_dest) if slash_dest else None
    usc_result = uninstall_slash_commands(slash_dest_path)
    if usc_result.pruned:
        print(
            f"removed {len(usc_result.pruned)} slash command(s) from "
            f"{usc_result.dest_dir}: {', '.join(usc_result.pruned)}",
            file=out,  # type: ignore[arg-type]
        )
    return 0


_HostCommand = Callable[[argparse.Namespace, object], int]

# #1812: the per-host executors. A host is added by naming it in
# `aelfrice.hosts` and giving it an entry in each table; the guard test
# fails while a supported host has none.
_SETUP_BY_HOST: Final[Mapping[str, _HostCommand]] = {
    CLAUDE_HOST: _cmd_setup_claude,
    CODEX_HOST: _cmd_setup_codex,
    ANTIGRAVITY_HOST: _cmd_setup_antigravity,
}
_UNSETUP_BY_HOST: Final[Mapping[str, _HostCommand]] = {
    CLAUDE_HOST: _cmd_unsetup_claude,
    CODEX_HOST: _cmd_unsetup_codex,
    ANTIGRAVITY_HOST: _cmd_unsetup_antigravity,
}
# Doctor differs: the claude host runs the full `_cmd_doctor`, whose
# brain-graph checks are host-independent. A host listed here replaces
# that run with a scan of its own wiring.
_DOCTOR_BY_HOST: Final[Mapping[str, _HostCommand]] = {
    CODEX_HOST: _cmd_doctor_codex,
    ANTIGRAVITY_HOST: _cmd_doctor_antigravity,
}


def _host_command(
    table: Mapping[str, _HostCommand], cmd: str, args: argparse.Namespace,
) -> _HostCommand:
    """The executor `table` holds for the host `args` names.

    The `--host` choices are `SUPPORTED_HOSTS`, so argparse rejects an
    unknown host before this runs. A hand-built namespace naming one fails
    here rather than falling through to another host's executor.
    """
    host = host_of(args)
    handler = table.get(host)
    if handler is None:
        raise ValueError(f"aelf {cmd}: no executor for host {host!r}")
    return handler


def _read_password(args: argparse.Namespace) -> str | None:
    """Read the archive password.

    Order of precedence:
      1. --password-stdin: read first line of stdin (no trailing newline,
         no shell history exposure).
      2. Interactive: getpass twice, must match.
    Never accepts password on argv (would leak via ps/proc/cmdline).
    """
    if args.password_stdin:
        # Stays on the text layer. `main()` has already pinned stdin to
        # strict UTF-8 (#1426), which is what makes this read correct; the
        # confirmation `input()` two statements up the caller has already
        # drawn from this same wrapper, so reading `.buffer` here would
        # find an empty pipe.
        #
        # Strict matters: `lifecycle` derives the scrypt key from
        # `password.encode("utf-8")`, so a password mangled on the way in
        # encrypts against a key that cannot be reproduced from a UTF-8
        # host. Refusing is the only safe failure — the alternative is an
        # archive that writes fine today and never opens again.
        try:
            line = sys.stdin.readline()
        except UnicodeDecodeError:
            print(
                "aelf: the password on stdin is not valid UTF-8. "
                "Re-send it as UTF-8 bytes; a locale-decoded password "
                "would derive a key this archive could not be opened with.",
                file=sys.stderr,
            )
            return None
        return line.rstrip("\n\r")
    import getpass

    pw1 = getpass.getpass("archive password: ")
    pw2 = getpass.getpass("confirm password: ")
    if pw1 != pw2:
        return None
    return pw1


# --- Uninstall artifact reporting (#1173) -------------------------------
#
# The pre-#1173 purge gate printed one path and one size, because it only
# deleted one file. It now deletes the whole artifact set, so the gate has
# to enumerate that set: the confirmation is only meaningful if the user
# can see what they are confirming.

_SIZE_UNITS: Final[tuple[str, ...]] = ("bytes", "KiB", "MiB", "GiB", "TiB")


def _format_size(n: int) -> str:
    """Human-readable byte count. Integral bytes, one decimal above."""
    if n < 1024:
        return f"{n:,} bytes"
    size = float(n)
    for unit in _SIZE_UNITS[1:]:
        size /= 1024.0
        if size < 1024.0 or unit == _SIZE_UNITS[-1]:
            return f"{size:,.1f} {unit}"
    return f"{n:,} bytes"  # pragma: no cover - loop always returns


def _artifact_size(path: Path) -> int:
    """Total bytes at `path`, recursing into directories. 0 if unreadable.

    Symlinks report the link's own size, via `lstat`, and are never
    walked -- `_remove_artifact` unlinks the link rather than the target,
    so following it here would bill the manifest for bytes the purge does
    not free. Unreadable paths count as 0 rather than raising: a size is
    for display, and a stat failure must not abort the disposition.
    """
    try:
        if path.is_symlink():
            return path.lstat().st_size
        if path.is_dir():
            return sum(
                p.lstat().st_size for p in path.rglob("*")
                if p.is_file() and not p.is_symlink()
            )
        return path.stat().st_size
    except OSError:
        return 0


def _artifact_total_bytes(paths: Sequence[Path]) -> int:
    return sum(_artifact_size(p) for p in paths)


def _print_artifact_manifest(paths: Sequence[Path], out: object) -> None:
    """List each artifact with its size, one per line, indented."""
    for path in paths:
        suffix = "/" if path.is_dir() else ""
        print(
            f"  {path}{suffix} ({_format_size(_artifact_size(path))})",
            file=out,  # type: ignore[arg-type]
        )


def _warn_orphaned_artifacts(
    orphaned: Sequence[Path], target_db: Path, out: object,
) -> None:
    """Name artifacts left behind because the store dir is not ours.

    Reached when `$AELFRICE_DB` points somewhere other than a directory
    the package created, so generically-named siblings cannot be
    attributed to aelfrice with enough confidence to delete them. Silence
    here would be the #1173 bug again, one level down.
    """
    if not orphaned:
        return
    print(
        f"\nnote: {target_db.parent} is not an aelfrice store directory, "
        f"so {len(orphaned)} artifact"
        f"{'' if len(orphaned) == 1 else 's'} with generic name"
        f"{'' if len(orphaned) == 1 else 's'} will NOT be touched. "
        "Remove by hand if they are aelfrice's:",
        file=out,  # type: ignore[arg-type]
    )
    _print_artifact_manifest(orphaned, out)


def _report_unremoved_artifacts(result: object, out: object) -> None:
    """Warn when an artifact resisted deletion (permissions, held handle).

    `uninstall` swallows OSError per-artifact so one failure cannot abort
    the rest of the disposition; this is what makes that non-silent.
    """
    orphaned = getattr(result, "orphaned", ())
    if orphaned:
        print(
            f"note: {len(orphaned)} artifact"
            f"{'' if len(orphaned) == 1 else 's'} outside the store "
            "directory left in place (listed above).",
            file=out,  # type: ignore[arg-type]
        )


def _disclose_dotdir_removals(
    *, include_data: bool, skip: tuple[Path, ...], out: object,
) -> None:
    """List the `~/.aelfrice/` paths a destructive mode is about to remove.

    The gates must name everything before the prompt, not only the store
    artifacts — deleting a path the manifest never mentioned is the #1173
    defect one directory over.
    """
    planned, _preserved, _unknown = _dotdir_plan(
        _auto_install.AELFRICE_DOTDIR, include_data=include_data, skip=skip,
    )
    if not planned:
        return
    # `include_data` is False under `--keep-db`, where `dotdir_plan` moves
    # the capture logs to `preserved`. Naming them here anyway would have
    # the gate promise a deletion that is not going to happen — the
    # inverse of the #1173 defect, and just as bad for a disclosure whose
    # whole job is to be exact.
    kinds = "install state and capture logs" if include_data else "install state"
    print(
        f"\n{len(planned)} path{'' if len(planned) == 1 else 's'} in "
        f"{_auto_install.AELFRICE_DOTDIR} will also be deleted "
        f"({kinds}):",
        file=out,  # type: ignore[arg-type]
    )
    _print_artifact_manifest(planned, out)


def _dispose_dotdir(
    *, include_data: bool, skip: tuple[Path, ...], out: object,
) -> None:
    """Remove aelfrice's own artifacts from `~/.aelfrice/` (#1186).

    Covers the install-state sentinels in every mode — the manifest-version
    stamp (`maybe_install_manifest` short-circuits on an equal version, so
    leaving it makes a same-version reinstall a no-op), the uv-migration
    sentinel, and, load-bearing, the LLM consent sentinel: it outlived the
    uninstall, so a reinstall read the surviving grant as current and never
    re-prompted. `include_data` additionally takes the capture logs, and is
    False under `--keep-db`.

    What is *not* touched matters as much: `projects/` holds every other
    project's belief corpus, `shared/` holds federation peers, and
    `config.json` / `opt-out-hooks.json` are user decisions. Anything
    unrecognised is reported rather than deleted — this directory can hold
    files the package never wrote.
    """
    result = _dotdir_dispose(
        _auto_install.AELFRICE_DOTDIR, include_data=include_data, skip=skip,
    )
    for path in result.removed:
        # Neutral verb: `removed` covers both categories. `result.removed`
        # carries the capture logs too under `--purge`/`--archive`, and
        # this module's own vocabulary keeps data distinct from install
        # state — labelling every path "install state" contradicts it.
        print(
            f"removed {path}",
            file=out,  # type: ignore[arg-type]
        )
    for path in result.failed:
        print(f"warning: could not remove {path}", file=sys.stderr)
    if result.unrecognised:
        print(
            f"\nnote: {len(result.unrecognised)} path"
            f"{'' if len(result.unrecognised) == 1 else 's'} in "
            f"{_auto_install.AELFRICE_DOTDIR} "
            "were not written by aelfrice and are left in place:",
            file=out,  # type: ignore[arg-type]
        )
        _print_artifact_manifest(result.unrecognised, out)


def _confirm_uninstall_purge(
    args: argparse.Namespace,
    target_db: Path,
    store_artifacts: list[Path],
    out: object,
) -> int | None:
    """Disclose purge manifest and collect redundant interactive confirmations."""
    planned, orphaned = _lifecycle_artifact_paths(target_db)
    if planned:
        print(
            f"--purge will permanently delete {len(planned)} "
            f"artifact{'' if len(planned) == 1 else 's'} "
            f"({_format_size(_artifact_total_bytes(planned))}):",
            file=out,  # type: ignore[arg-type]
        )
        _print_artifact_manifest(planned, out)
    else:
        print(
            f"--purge target {target_db} does not exist; nothing to delete.",
            file=out,  # type: ignore[arg-type]
        )
    _warn_orphaned_artifacts(orphaned, target_db, out)
    _disclose_dotdir_removals(include_data=True, skip=store_artifacts, out=out)
    if not args.yes:
        try:
            ack = input("type 'PURGE' to confirm: ")
        except EOFError:
            ack = ""
        if ack != "PURGE":
            print("aborted (no 'PURGE' confirmation).", file=out)  # type: ignore[arg-type]
            return 1
        try:
            final = input("Last chance. Cannot be undone. Continue? [y/N]: ")
        except EOFError:
            final = ""
        if final.strip().lower() not in {"y", "yes"}:
            print("aborted.", file=out)  # type: ignore[arg-type]
            return 1
    return None


def _prepare_uninstall_archive(
    args: argparse.Namespace,
    target_db: Path,
    store_artifacts: list[Path],
    out: object,
) -> tuple[Path, str] | int:
    """Disclose archive deletions and collect the encryption password."""
    archive_path = Path(args.archive)
    planned, orphaned = _lifecycle_artifact_paths(
        target_db, exclude=archive_path.resolve(),
    )
    extras = [p for p in planned if p != target_db]
    if extras:
        print(
            f"{target_db.name} will be encrypted to {archive_path}.\n"
            f"{len(extras)} further artifact"
            f"{'' if len(extras) == 1 else 's'} "
            f"({_format_size(_artifact_total_bytes(extras))}) hold "
            "content derived from it and will be DELETED, not "
            "encrypted:",
            file=out,  # type: ignore[arg-type]
        )
        _print_artifact_manifest(extras, out)
    dotdir_planned, _dp, _du = _dotdir_plan(
        _auto_install.AELFRICE_DOTDIR,
        include_data=True,
        skip=store_artifacts,
    )
    _disclose_dotdir_removals(include_data=True, skip=store_artifacts, out=out)
    if (extras or dotdir_planned) and not args.yes:
        try:
            ack = input("continue? [y/N]: ")
        except EOFError:
            ack = ""
        if ack.strip().lower() not in {"y", "yes"}:
            print("aborted.", file=out)  # type: ignore[arg-type]
            return 1
    _warn_orphaned_artifacts(orphaned, target_db, out)
    password = _read_password(args)
    if not password:
        print("aborted: empty or non-matching password.", file=sys.stderr)
        return 1
    return archive_path, password


def _print_uninstall_disposition_result(
    result: Any, target_db: Path, out: object,
) -> None:
    """Print the data-disposition summary after `_lifecycle_uninstall`."""
    if result.mode == "kept":
        print(f"DB preserved at {target_db}.", file=out)  # type: ignore[arg-type]
    elif result.mode == "purged":
        print(
            f"deleted {len(result.removed)} artifact"
            f"{'' if len(result.removed) == 1 else 's'} under "
            f"{target_db.parent}.",
            file=out,  # type: ignore[arg-type]
        )
    elif result.mode == "archived":
        print(
            f"DB encrypted to {result.archive_path}, original deleted.",
            file=out,  # type: ignore[arg-type]
        )
        extras = len(result.removed) - 1 if result.removed else 0
        if extras > 0:
            print(
                f"deleted {extras} further artifact"
                f"{'' if extras == 1 else 's'} (not included in the archive).",
                file=out,  # type: ignore[arg-type]
            )
        print(
            "(decrypt later via aelfrice.lifecycle.decrypt_archive(path, pw))",
            file=out,  # type: ignore[arg-type]
        )
    _report_unremoved_artifacts(result, out)


def _unsetup_claude_uninstall_targets(
    args: argparse.Namespace, out: object,
) -> tuple[list[Path], list[Path], int]:
    """Run `_cmd_unsetup` across every Claude settings scope discovered."""
    cleaned: list[Path] = []
    failed_targets: list[Path] = []
    unsetup_code = 0
    for target in _uninstall_settings_targets(args):
        unsetup_args = argparse.Namespace(
            scope=None,
            project_root=None,
            settings_path=str(target),
            command=None,
            cmd="unsetup",
            func=_cmd_unsetup,
            host=host_of(args),
            rebuilder=True,
        )
        rc = _cmd_unsetup(unsetup_args, out)
        if rc == 0:
            cleaned.append(target)
            try:
                target.with_name(target.name + ".lock").unlink(missing_ok=True)
            except OSError:
                pass
        else:
            failed_targets.append(target)
            if unsetup_code == 0:
                unsetup_code = rc
    return cleaned, failed_targets, unsetup_code


def _cmd_uninstall(args: argparse.Namespace, out: object) -> int:
    """Tear down aelfrice's local footprint with redundant data gates.

    Mutually exclusive --keep-db / --purge / --archive PATH.
    --purge gates:
      1. Must be passed explicitly (default is none -> error w/ help).
      2. Print the affected DB path + size.
      3. Require user to type 'PURGE' verbatim (or --yes to skip).
      4. Final [y/N] confirmation (or --yes to skip).
    Default: also runs `aelf unsetup` for every settings.json scope
    that has hooks (user, and project when it exists and differs)
    so the hook + statusline are removed in one go (--keep-hook opts
    out).
    """
    chosen = sum(
        [bool(args.keep_db), bool(args.purge), args.archive is not None]
    )
    if chosen == 0:
        print(
            "error: pick one of --keep-db, --purge, --archive PATH "
            "(see 'aelf uninstall --help')",
            file=sys.stderr,
        )
        return 2
    if chosen > 1:
        print(
            "error: --keep-db, --purge, and --archive are mutually exclusive",
            file=sys.stderr,
        )
        return 2

    target_db = db_path()
    _store_owned, _store_orphaned = _lifecycle_artifact_paths(target_db)
    store_artifacts = _store_owned + _store_orphaned

    if args.purge:
        purge_abort = _confirm_uninstall_purge(args, target_db, store_artifacts, out)
        if purge_abort is not None:
            return purge_abort

    password: str | None = None
    archive_path: Path | None = None
    if args.archive is not None:
        prep = _prepare_uninstall_archive(args, target_db, store_artifacts, out)
        if isinstance(prep, int):
            return prep
        archive_path, password = prep

    try:
        result = _lifecycle_uninstall(
            target_db,
            keep_db=args.keep_db,
            purge=args.purge,
            archive_path=archive_path,
            archive_password=password,
        )
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    _print_uninstall_disposition_result(result, target_db, out)
    _clear_update_cache()
    _dispose_dotdir(
        include_data=not args.keep_db, skip=store_artifacts, out=out,
    )

    cleaned: list[Path] = []
    failed_targets: list[Path] = []
    unsetup_code = 0
    host = host_of(args)
    if not args.keep_hook:
        if host != CLAUDE_HOST:
            rc = _cmd_unsetup(
                argparse.Namespace(
                    scope=None,
                    project_root=None,
                    settings_path=None,
                    command=None,
                    cmd="unsetup",
                    func=_cmd_unsetup,
                    host=host,
                    rebuilder=True,
                ),
                out,
            )
            if rc != 0:
                unsetup_code = rc
        else:
            cleaned, failed_targets, unsetup_code = _unsetup_claude_uninstall_targets(
                args, out,
            )

        if host == CLAUDE_HOST:
            _write_uninstall_opt_out(out)

    _print_uninstall_remaining(
        cleaned,
        keep_hook=bool(args.keep_hook),
        host=host,
        out=out,
        hook_cleanup_failed=unsetup_code != 0,
        failed_targets=failed_targets,
    )
    return unsetup_code


def _uninstall_settings_targets(args: argparse.Namespace) -> list[Path]:
    """Every settings.json `uninstall` should clean.

    An explicit `--settings-path` is honoured exactly and never widened:
    the user named a file, and quietly editing a second one is not what
    they asked for.

    Otherwise the user scope **unconditionally**, plus the project scope
    when it exists and is a different file.

    User scope is not filtered on existence, and that asymmetry is
    deliberate. `_cmd_unsetup` does more than edit settings.json — it also
    removes the statusline snippet — so skipping the call when the file
    happens to be absent would silently skip that cleanup too. It is also
    the pre-#1332 behaviour, and this change is meant to *widen* the
    teardown, not narrow it on a path that used to work.

    The project scope is filtered, because inventing a settings.json in
    whatever directory the user happened to run from is not teardown.

    Dedup matters and is not theoretical: a project rooted at HOME
    resolves both scopes to one file, and unsetting it twice prints "no
    matching hook" on the second pass, which reads to a user as the
    teardown having failed.
    """
    if args.settings_path is not None:
        return [Path(args.settings_path)]
    from aelfrice.setup import default_settings_path

    project_root = (
        Path(args.project_root) if getattr(args, "project_root", None) else None
    )
    user_path = default_settings_path("user")
    targets = [user_path]
    project_path = default_settings_path("project", project_root=project_root)
    try:
        distinct = project_path.resolve() != user_path.resolve()
    except OSError:  # pragma: no cover - unreadable parent
        distinct = project_path != user_path
    if distinct and project_path.is_file():
        targets.append(project_path)
    return targets


def _write_uninstall_opt_out(out: object) -> None:
    """Persist the auto-install opt-out so the teardown survives (#1332).

    Best-effort and never raises: failing to write the marker leaves the
    reinstall bug in place, which is bad, but raising here would abort an
    uninstall that has already deleted data, which is worse.
    """
    from aelfrice.auto_install import add_host_opt_out, read_host_opt_outs

    try:
        if CLAUDE_HOST not in read_host_opt_outs():
            add_host_opt_out(CLAUDE_HOST)
        print(
            "opted this host out of auto-install — `aelf` will no longer "
            "reinstall hooks at CLI entry (undo with `aelf setup`).",
            file=out,  # type: ignore[arg-type]
        )
    except OSError as exc:
        print(
            f"[warn] could not write the auto-install opt-out ({exc}); a "
            f"later `aelf` command may reinstall the hooks. Set "
            f"AELFRICE_NO_AUTO_INSTALL=1 or re-run `aelf uninstall`.",
            file=out,  # type: ignore[arg-type]
        )


def _print_uninstall_remaining(
    cleaned: list[Path],
    *,
    keep_hook: bool,
    host: str = DEFAULT_HOST,
    out: object,
    hook_cleanup_failed: bool = False,
    failed_targets: list[Path] | None = None,
) -> None:
    """Say what is still on the machine (#1332 AC3).

    A user who followed this command's own output previously had no way to
    learn that the package is still installed and that hooks could come
    back. Name the files actually written and the one command left.
    """
    if keep_hook:
        print(
            "\n--keep-hook: settings.json was not touched, so the hooks "
            "are still installed and still firing.",
            file=out,  # type: ignore[arg-type]
        )
    elif cleaned:
        listed = ", ".join(str(p) for p in cleaned)
        # "ran on", not "cleaned from": the user path is always attempted
        # even when absent, and claiming a cleanup that found nothing
        # would be the same kind of overclaim this issue is about.
        print(f"\nhook cleanup ran on: {listed}", file=out)  # type: ignore[arg-type]
        if hook_cleanup_failed:
            failed_listed = ", ".join(str(p) for p in (failed_targets or ()))
            detail = f": {failed_listed}" if failed_listed else ""
            print(
                f"hook cleanup failed on{detail}",
                file=out,  # type: ignore[arg-type]
            )
    elif hook_cleanup_failed and host != CLAUDE_HOST:
        print(
            f"\nhook cleanup failed on the {host} host; see errors above.",
            file=out,  # type: ignore[arg-type]
        )
    elif hook_cleanup_failed:
        failed_listed = ", ".join(str(p) for p in (failed_targets or ()))
        detail = f": {failed_listed}" if failed_listed else ""
        print(
            f"\nhook cleanup failed on{detail}; see errors above.",
            file=out,  # type: ignore[arg-type]
        )
    elif host != CLAUDE_HOST:
        # Reachable, and the only way to reach it: a non-claude teardown
        # edits no settings.json at all, so `cleaned` is empty by
        # construction rather than by nothing having been found. Saying
        # "no settings.json was found" here would be the overclaim in the
        # other direction -- none was looked for.
        print(
            f"\nhook cleanup ran on the {host} host; no Claude "
            "settings.json was touched (re-run without `--host` to "
            "clean the Claude host too).",
            file=out,  # type: ignore[arg-type]
        )
    else:  # pragma: no cover - `cleaned` always holds the user path
        print(
            "\nno settings.json with aelfrice hooks was found to clean.",
            file=out,  # type: ignore[arg-type]
        )
    print(
        f"the {_PKG} package itself is still installed. "
        f"Finish removing it with: uv tool uninstall {_PKG}",
        file=out,  # type: ignore[arg-type]
    )


def _cmd_statusline(args: argparse.Namespace, out: object) -> int:
    """Print a statusline prefix snippet ('' when no update pending).

    Composes with any existing statusline command via shell:
    'original-cmd ; aelf statusline 2>/dev/null'. Reads the cache only,
    never networks. End-of-line is intentionally absent so the snippet
    sits inline with whatever else is on the bar.
    """
    from aelfrice.statusline import render

    snippet = render(host=host_of(args))
    if snippet:
        # Use write rather than print so we don't append a newline that
        # would force a line break in the host's statusline.
        out.write(snippet)  # type: ignore[attr-defined]
    return 0


_UPGRADE_CONTEXT_NOTE: dict[str, str] = {
    "uv_tool": "installed via uv tool — use uv to upgrade",
    # #730: every non-uv install (pipx/venv/system) is routed to a
    # migration command. The note tells the user this isn't an in-place
    # upgrade — they're switching install channels.
    "non_uv": (
        "aelfrice is supported via `uv tool` only (#730); the `run:` "
        "line below migrates this install to uv"
    ),
}


_INSTALL_SITE_LABEL: dict[str, str] = {
    "uv_tool": "uv tool",
    "pipx": "pipx",
    "user_local_bin": "user-local",
}


def _format_multi_install_warning(
    sites: list, active_context: str
) -> list[str]:
    """Format a multi-install warning block, or return [] if not warranted.

    `sites` is the output of `lifecycle.detect_reachable_installs()`.
    Warning fires only when more than one distinct site is detected.
    """
    if len(sites) < 2:
        return []
    lines = ["warning: multiple aelfrice installs detected:"]
    for site in sites:
        marker = " (on PATH)" if site.on_path else ""
        label = _INSTALL_SITE_LABEL.get(site.kind, site.kind)
        lines.append(f"  - {label}: {site.path}{marker}")
    lines.append(
        f"upgrading the active install ({active_context}) will not change "
        "`which aelf` if a different install is on PATH."
    )
    lines.append("remove the stale install before upgrading.")
    return lines


def _cmd_upgrade_deprecated_alias(
    args: argparse.Namespace, out: object
) -> int:
    """Deprecated `aelf upgrade` alias — emit warning then delegate.

    The subcommand was renamed to `aelf upgrade-cmd` at #427 to read
    advisory rather than imperative. The bare `upgrade` form keeps
    working for one minor so existing scripts don't break; this
    handler prepends a one-line stderr deprecation notice before
    invoking the canonical handler.
    """
    print(
        "warning: `aelf upgrade` was renamed to `aelf upgrade-cmd` (#427); "
        "the bare alias will be removed in a future release.",
        file=sys.stderr,
    )
    return _cmd_upgrade(args, out)


def _cmd_upgrade(args: argparse.Namespace, out: object) -> int:
    """Print the right upgrade command for this install context.

    Does NOT shell out to pip itself: replacing the running package
    mid-process is unreliable on Windows and can leave the user with a
    broken interpreter. We tell the user the exact line; they run it.

    --check: previously suppressed the install-context note and the
    `run:` line. As of #522 both forms emit identical output when an
    update is available — the `/aelf:upgrade` slash file (#513)
    parses the `run:` line, so the two forms must agree. Both the
    no-flags form and `--check` print the version banner, the verify
    block, the install-context note, and `run: <command>`. The exit
    code is unchanged: 0 either way.
    """
    advice = upgrade_advice()
    if not advice.uv_available:
        print(
            "aelf upgrade-cmd: no runnable `uv` executable found on PATH or "
            "in standard install directories; install uv first "
            "(https://docs.astral.sh/uv/).",
            file=sys.stderr,
        )
        return 1
    multi_warning = _format_multi_install_warning(
        detect_reachable_installs(), advice.context
    )
    for line in multi_warning:
        print(line, file=out)  # type: ignore[arg-type]
    for _host, slash_path, fix_cmd in stale_onboard_slash_files():
        print(
            f"warning: stale /aelf:onboard file at {slash_path} uses removed "
            f"pre-v6 flags (--llm-classify or --emit-candidates without --yes); "
            f"refresh it with `{fix_cmd}`.",
            file=out,  # type: ignore[arg-type]
        )
    # Force a fresh sync check unless explicitly disabled. This is the
    # one CLI surface where the user has explicitly asked about updates,
    # so we ignore the cache TTL.
    if _update_check_disabled():
        status = _read_update_cache()
    else:
        status = check_for_update()
        if status.installed == "" and status.latest == "":
            # Network failed: fall back to whatever is cached.
            status = _read_update_cache()
    if status.update_available:
        print(
            f"aelfrice {status.latest} available "
            f"(installed: {status.installed or _AELFRICE_VERSION})",
            file=out,  # type: ignore[arg-type]
        )
        if status.sha256:
            print(
                f"verify: sha256:{status.sha256}",
                file=out,  # type: ignore[arg-type]
            )
            print(
                f"        https://pypi.org/project/{_PKG}/{status.latest}/",
                file=out,  # type: ignore[arg-type]
            )
        # #522: emit the install-context note + `run:` line under both
        # forms so the /aelf:upgrade slash file (#513) can parse `run:`
        # whichever form it called. The pre-#522 `--check` short-circuit
        # broke the slash on pre-2.0.1 CLIs that had the new bundle.
        note = _UPGRADE_CONTEXT_NOTE.get(advice.context, "")
        if note:
            print(
                f"({note})",
                file=out,  # type: ignore[arg-type]
            )
        print(
            f"run: {advice.command}",
            file=out,  # type: ignore[arg-type]
        )
        return 0
    # No update or unknown -- be explicit.
    if status.latest and not status.update_available:
        print(
            f"aelfrice is up to date "
            f"(installed: {status.installed or _AELFRICE_VERSION}, "
            f"latest: {status.latest})",
            file=out,  # type: ignore[arg-type]
        )
        # The cache says we're current; clear any stale "available"
        # marker that might still be sitting around from before this
        # check.
        _clear_update_cache()
    else:
        print(
            f"aelfrice {_AELFRICE_VERSION} (no update info available)",
            file=out,  # type: ignore[arg-type]
        )
    return 0


def _emit_health_json(
    report: Any,
    features: Any,
    peer_snapshot: list[dict[str, Any]],
    peer_config_error: str | None,
    scope_counts: dict[str, int],
    core_gate: Any,
    out: object,
) -> int:
    """Serialize `aelf health --json` report payload."""
    findings_list = [
        {
            "check": f.check,
            "severity": f.severity,
            "count": f.count,
            "detail": f.detail,
        }
        for f in report.findings
    ]
    payload = {
        "audit": {
            "findings": findings_list,
            "metrics": dict(report.metrics),
            "failed": report.failed,
        },
        "features": {
            "edges_by_type": features.edges_by_type,
        },
        "federation": {
            "peers": peer_snapshot,
            "config_error": peer_config_error,
            "beliefs_by_scope": scope_counts,
        },
        "core_gate": core_gate.as_dict(),
    }
    print(json.dumps(payload), file=out)  # type: ignore[arg-type]
    return 1 if report.failed else 0


def _print_health_text(
    report: Any,
    features: Any,
    peer_snapshot: list[dict[str, Any]],
    peer_config_error: str | None,
    core_gate: Any,
    out: object,
) -> int:
    """Render human-readable `aelf health` / `aelf doctor graph` output."""
    print("audit:", file=out)  # type: ignore[arg-type]
    for f in report.findings:
        if f.severity == AUDIT_SEVERITY_FAIL:
            marker = "FAIL"
        elif f.severity == AUDIT_SEVERITY_WARN:
            marker = "warn"
        else:
            marker = "ok"
        print(f"  [{marker:4s}] {f.check:24s} {f.detail}", file=out)  # type: ignore[arg-type]
    print("", file=out)  # type: ignore[arg-type]
    print("metrics:", file=out)  # type: ignore[arg-type]
    for key, value in report.metrics.items():
        display = f"{value:.3f}" if isinstance(value, float) else str(value)
        print(f"  {key:24s} {display}", file=out)  # type: ignore[arg-type]
    print("", file=out)  # type: ignore[arg-type]
    print("edges by type:", file=out)  # type: ignore[arg-type]
    if not any(features.edges_by_type.values()):
        print("  no edges yet", file=out)  # type: ignore[arg-type]
    else:
        for edge_type, count in sorted(
            features.edges_by_type.items(), key=lambda kv: (-kv[1], kv[0]),
        ):
            print(f"  {edge_type:24s} {count}", file=out)  # type: ignore[arg-type]
    print("", file=out)  # type: ignore[arg-type]
    n_spine = features.edges_by_type.get("TEMPORAL_NEXT", 0)
    if n_spine:
        print(
            f"temporal spine: present ({n_spine} TEMPORAL_NEXT edges)",
            file=out,  # type: ignore[arg-type]
        )
    else:
        print(
            "temporal spine: absent (run `aelf spine backfill` to build)",
            file=out,  # type: ignore[arg-type]
        )
    print("", file=out)  # type: ignore[arg-type]
    print("\n".join(_format_core_gate_coverage(core_gate)), file=out)  # type: ignore[arg-type]
    print("", file=out)  # type: ignore[arg-type]
    from aelfrice.claude_memory import (  # noqa: PLC0415
        is_mirror_enabled,
        reconcile_sentinel_path,
    )

    _cm_reconciled = reconcile_sentinel_path(db_path()).exists()
    print(
        "claude-memory mirror: "
        + ("ON" if is_mirror_enabled() else "off")
        + (
            " (reconciled)"
            if _cm_reconciled
            else " (not yet reconciled — run `aelf reconcile-claude-memory`)"
        ),
        file=out,  # type: ignore[arg-type]
    )
    print("", file=out)  # type: ignore[arg-type]
    sentiment_state, sentiment_count = _sentiment_from_prose_state()
    if sentiment_state == "enabled":
        print(
            f"sentiment-from-prose feedback: enabled ({sentiment_count} matches)",
            file=out,  # type: ignore[arg-type]
        )
    else:
        print("sentiment-from-prose feedback: disabled", file=out)  # type: ignore[arg-type]
    print("", file=out)  # type: ignore[arg-type]
    print("federation peers:", file=out)  # type: ignore[arg-type]
    if peer_config_error is not None:
        print(
            f"  [warn] knowledge_deps.json: {peer_config_error}",
            file=out,  # type: ignore[arg-type]
        )
    if not peer_snapshot:
        print("  (none configured)", file=out)  # type: ignore[arg-type]
    else:
        for entry in peer_snapshot:
            status = "ok" if entry["reachable"] else "missing"
            scope_marker = (
                f" scope_id={entry['scope_id'][:8]}…"
                if entry["scope_id"]
                else ""
            )
            print(
                f"  [{status:7s}] {entry['name']:16s} {entry['path']}{scope_marker}",
                file=out,  # type: ignore[arg-type]
            )
    print("", file=out)  # type: ignore[arg-type]
    print("run `aelf regime` for the v1.0 regime classifier.", file=out)  # type: ignore[arg-type]
    return 1 if report.failed else 0


def _cmd_health(args: argparse.Namespace, out: object) -> int:
    """Run the v1.1.0 structural auditor and print findings + metrics.

    Exits 1 if any audit check fails (orphan threads, FTS5 sync, locked
    contradictions). Informational metrics never affect exit status.
    The v1.0 regime classifier moved to `aelf regime`.

    The corpus-volume check (added in #116) warns when an established
    project has too few beliefs but is informational — it does not
    affect the exit code.

    --json: emit a single JSON object with keys "audit" and "features".
    "features.edges_by_type" carries the per-edge-type count dict.
    Exit code unchanged: 1 on auditor failure, 0 otherwise.

    Both forms report the core admission gate's label coverage (#1638):
    the "core admission gate" block, and the "core_gate" key. It's
    informational and never changes the exit code.
    """
    use_json = getattr(args, "json", False)
    corpus_min = _resolve_corpus_min()
    project_age = _git_first_commit_age_days()
    latest_turn_ts = _latest_turn_ts()
    peer_config_error: str | None = None
    try:
        from aelfrice.federation import load_peer_deps as _load_peer_deps
        _load_peer_deps()
    except ValueError as e:
        peer_config_error = str(e)
    store = _open_store_for_report(getattr(args, "cmd", None) or "health")
    try:
        report = audit(
            store,
            corpus_min=corpus_min,
            project_age_days=project_age,
            latest_turn_ts=latest_turn_ts,
        )
        features = compute_features(store)
        peer_snapshot = store.peer_health()
        scope_counts = store.count_beliefs_by_scope()
        core_gate = _core_gate_coverage(store, default_core_rule)
    finally:
        store.close()

    if use_json:
        return _emit_health_json(
            report, features, peer_snapshot, peer_config_error,
            scope_counts, core_gate, out,
        )
    return _print_health_text(
        report, features, peer_snapshot, peer_config_error, core_gate, out,
    )


def _sentiment_from_prose_state() -> tuple[str, int]:
    """Resolve enabled/disabled status for #193 sentiment-from-prose
    feedback plus a count of `feedback_history` rows attributed to it.

    Failures (missing config, missing DB, decode errors) degrade to
    ("disabled", 0) without raising — keeps `aelf health` informational
    and never causes it to exit non-zero on a config issue.
    """
    from aelfrice.sentiment_feedback import (
        SENTIMENT_INFERRED_SOURCE,
        is_enabled,
    )
    config_dict = _load_aelfrice_config_dict(Path.cwd())
    enabled = is_enabled(config_dict)
    if not enabled:
        return ("disabled", 0)
    try:
        store = open_store_for_read()
    except Exception:  # noqa: BLE001
        return ("enabled", 0)
    try:
        row = store._conn.execute(
            "SELECT COUNT(*) FROM feedback_history WHERE source = ?",
            (SENTIMENT_INFERRED_SOURCE,),
        ).fetchone()
        count = int(row[0]) if row is not None else 0
    except Exception:  # noqa: BLE001
        count = 0
    finally:
        store.close()
    return ("enabled", count)


def _load_aelfrice_config_dict(root: Path) -> dict[str, Any] | None:
    """Walk up from `root` for `.aelfrice.toml`; return the parsed dict
    or None on miss / parse failure.
    """
    import tomllib

    # #1304: the walk lives in `config_discovery`, so it is memoized
    # inside a `config_discovery_scope`. A private loop here is
    # invisible to that memo and costs a full cwd-to-root walk.
    start = root.resolve() if root.exists() else root
    cfg_path = discover_config(start if start.is_dir() else start.parent)
    if cfg_path is None:
        return None
    try:
        raw = cfg_path.read_bytes()
        parsed: Any = tomllib.loads(
            raw.decode("utf-8", errors="replace")
        )
    except (OSError, tomllib.TOMLDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _cmd_spine(args: argparse.Namespace, out: object) -> int:
    """`aelf spine {backfill,clear,verify}` — the TEMPORAL_NEXT spine (#1064).

    `backfill` builds per-session chains over the existing store — the
    migration path (re-ingesting everything is not) that the default-ON
    flip release auto-runs once. Idempotent per `(src, dst, TEMPORAL_NEXT)`
    triple; `--dry-run` counts what a real run would write without
    touching the store.

    `clear` deletes the spine's own TEMPORAL_NEXT edges — the
    reversibility path for an auto-backfill (beliefs untouched).
    Deterministic backfill means a later re-backfill rebuilds the
    identical spine (G5 byte-identity). Scoped to the writer's rows, not
    to the type: prose-derived TEMPORAL_NEXT edges have the opposite
    direction convention and the backfill cannot rebuild them (#1379).

    `verify` recomputes the spine from the log and reports the gap
    (#1283); it writes nothing and is delegated to `_cmd_spine_verify`
    before the store is opened, because that path opens read-only.

    Exits 0 always — an empty store, a fully-chained store, and an
    already-clear store are all no-ops, not errors.
    """
    from aelfrice.temporal_spine import (
        backfill_temporal_spine,
        clear_temporal_spine,
    )

    action = getattr(args, "action", "backfill")
    if action == "verify":
        return _cmd_spine_verify(out)
    store = _open_store()
    try:
        if action == "clear":
            removed = clear_temporal_spine(store)
            print(
                f"temporal spine clear: deleted {removed} "
                f"TEMPORAL_NEXT edge(s)",
                file=out,  # type: ignore[arg-type]
            )
            return 0
        dry = bool(getattr(args, "dry_run", False))
        report = backfill_temporal_spine(store, dry_run=dry)
    finally:
        store.close()
    verb = "would write" if dry else "wrote"
    print(
        f"temporal spine backfill: {verb} {report.n_edges_written} "
        f"TEMPORAL_NEXT edge(s) across {report.n_sessions} session(s) "
        f"({report.n_beliefs_in_sessions} session-tagged beliefs, "
        f"{report.n_edges_existing} already present)",
        file=out,  # type: ignore[arg-type]
    )
    return 0


def _cmd_spine_verify(out: object) -> int:
    """`aelf spine verify` — recompute the spine and report the gap (#1283).

    Read-only, and opened read-only: this is a diagnostic, and a bare
    `MemoryStore` open runs migrations and the #1314 lock sweep (#1328).

    **It reports a gap, not drift, and says so.** The shipped writer
    orders by `(created_at, rowid)` while the recompute keys on
    `(created_at, ingest_log ULID)`, so until the writer is moved onto
    the same durable key a non-zero divergence is the expected state.
    Exit is 0 regardless — a gap the contract predicts is not a failure,
    and making it one would turn every CI run red on a known number.

    The three buckets are reported separately because only one is a
    defect anyone can fix. A single percentage would let the
    unreconstructible bucket mask a real key disagreement.
    """
    from aelfrice.spine_recompute import spine_divergence

    # Opening read-only means SQLite will not create the file, so a store
    # that does not exist yet raises rather than materialising an empty
    # one. Every sibling `spine` action reaches it through `_open_store()`
    # and never sees this. Say so in one line instead of a traceback: a
    # store that was never built is the expected state of a fresh repo,
    # not a diagnostic failure, and the exit stays 0 with the rest.
    target = db_path()
    if not target.exists():
        print(
            f"no store at {target} — nothing to verify",
            file=cast("Any", out),
        )
        return 0
    store = MemoryStore(str(target), read_only=True)
    try:
        report = spine_divergence(store)
    finally:
        store.close()
    w = cast("Any", out)
    print(f"shipped TEMPORAL_NEXT : {report.n_shipped:,}", file=w)
    print(f"recomputed            : {report.n_recomputed:,}", file=w)
    print(f"recomputed-only       : {report.n_recomputed_only:,}", file=w)
    # The share is over the fan-in-1 eligible subset, so its numerator is
    # `n_eligible_reproduced`. Printing `n_reproduced` beside it instead
    # gives a line that does not divide: on the development store that read
    # `39,335 (94.86% of the 40,892 fan-in-1 eligible)`, and 39,335/40,892
    # is 96.19%. Both counts are worth having, so both are printed, each
    # against the denominator it belongs to.
    # `reproduced_share` is None when nothing was eligible. That is a real
    # state on a non-empty store -- every successor carrying fan-in > 1 --
    # and it must print as "not applicable" rather than as a percentage,
    # because the alternative is a fidelity number nothing was measured for.
    share = report.reproduced_share
    if share is None:
        detail = "n/a — no fan-in-1 eligible edges to compare"
    else:
        detail = (
            f"{100 * share:.2f}% of the "
            f"{report.n_eligible_shipped:,} fan-in-1 eligible"
        )
    print(
        f"reproduced (eligible) : {report.n_eligible_reproduced:,} ({detail})",
        file=w,
    )
    print(
        f"reproduced (all)      : {report.n_reproduced:,} "
        f"of {report.n_shipped:,} shipped",
        file=w,
    )
    print(
        f"fan-in > 1 successors : {report.n_fan_in_successors:,} "
        "(excluded from the share denominator; expected non-increasing)",
        file=w,
    )
    print("--- misses, by cause ---", file=w)
    print(
        f"  no-log endpoint     : {report.missing_touching_no_log:,} "
        "(unreconstructible — the ordering was never durable)",
        file=w,
    )
    print(
        f"  fan-in > 1          : {report.missing_fan_in:,} "
        "(edges dropped by those successors; a chain reproduces one "
        "predecessor each, so a fan-in-n successor loses n-1 edges when "
        "the recompute picks one of its shipped predecessors and all n "
        "when it picks neither — which is why this can exceed the "
        "successor count from fan-in 2 up, not only above 2)",
        file=w,
    )
    print(
        f"  other               : {report.missing_other:,} "
        "(where a key disagreement lands — but not only that: the "
        "fan-in exclusion is one-sided, so two shipped edges sharing a "
        "predecessor are an equally guaranteed miss and fall here too)",
        file=w,
    )
    print(
        "note: the writer still orders by (created_at, rowid); this is a "
        "gap against the ratified key, not drift.",
        file=w,
    )
    return 0


def _remove_mcp_config(out: object) -> int:
    """Delete the stale aelfrice `mcpServers` entries the host still carries.

    The opt-in half of #1422's cleanup. `aelf setup` only *reports* these,
    because aelfrice never wrote the registration and the file usually holds
    the user's other servers; this is the verb that says "yes, edit it".
    Every write is preceded by a timestamped backup, and anything that does
    not parse as strict JSON is reported and left alone.

    Exits non-zero when a config could not be read: the user asked for an
    edit and one input was never inspected, so "nothing to remove" would be
    a claim this run did not establish.
    """
    from aelfrice.mcp_cleanup import (
        find_registrations,
        remove_registration,
        scan_was_incomplete,
    )

    registrations, notes = find_registrations()
    for note in notes:
        print(note, file=out)  # type: ignore[arg-type]
    incomplete = scan_was_incomplete(notes)
    if not registrations:
        if incomplete:
            print(  # type: ignore[arg-type]
                "could not read every config listed above; "
                "no registration found in the ones that were readable",
                file=out,
            )
            return 1
        print("no aelfrice MCP registration found", file=out)  # type: ignore[arg-type]
        return 0
    failed = False
    for registration in registrations:
        changed, message = remove_registration(registration)
        print(message, file=out)  # type: ignore[arg-type]
        failed = failed or not changed
    return 1 if (failed or incomplete) else 0


def _cmd_migrate(args: argparse.Namespace, out: object) -> int:
    """Copy beliefs from the legacy global DB into the active project's DB.

    Dry-run by default; `--apply` writes. `--all` skips the project-mention
    filter. `--from` overrides the source path. Reads source via SQLite
    `mode=ro` URI so accidental writes are rejected at the DB layer.
    Exits 0 on success or no-op, 1 when source DB is missing or refuses
    to open.
    """
    if getattr(args, "remove_mcp_config", False) and getattr(args, "upgrade", False):
        print(
            "aelf migrate: --upgrade cannot be combined with --remove-mcp-config",
            file=sys.stderr,
        )
        return 2
    if getattr(args, "remove_mcp_config", False):
        return _remove_mcp_config(out)
    if getattr(args, "upgrade", False):
        return _cmd_migrate_upgrade(args, out)
    legacy = (
        Path(args.from_path) if args.from_path
        else default_legacy_db_path()
    )
    target = db_path()
    project_root = Path.cwd()

    if not legacy.exists():
        print(
            f"legacy DB not found at {legacy} — nothing to migrate",
            file=sys.stderr,
        )
        return 1
    if legacy.resolve() == target.resolve():
        print(
            f"legacy and target are the same DB ({legacy}) — refusing to migrate",
            file=sys.stderr,
        )
        return 1

    try:
        report = _migrate_action(
            legacy_path=legacy,
            target_path=target,
            project_root=project_root,
            apply=args.apply,
            copy_all=args.copy_all,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"migrate failed: {exc}", file=sys.stderr)
        return 1

    _print_migrate_report(report, out=out)
    return 0


def _print_migrate_report(report: MigrateReport, out: object) -> None:
    c = report.counts
    mode = "applied" if report.applied else "dry-run"
    print(f"migrate ({mode}):", file=out)  # type: ignore[arg-type]
    print(f"  source:  {report.legacy_path}", file=out)  # type: ignore[arg-type]
    print(f"  target:  {report.target_path}", file=out)  # type: ignore[arg-type]
    print(f"  legacy beliefs:           {c.legacy_beliefs}", file=out)  # type: ignore[arg-type]
    print(f"  legacy edges:             {c.legacy_edges}", file=out)  # type: ignore[arg-type]
    print(f"  matched (project-filter): {c.matched_beliefs}", file=out)  # type: ignore[arg-type]
    if report.applied:
        verb = "inserted"
    else:
        verb = "would insert"
    print(f"  {verb} beliefs:        {c.inserted_beliefs}", file=out)  # type: ignore[arg-type]
    print(f"  skipped existing:         {c.skipped_existing_beliefs}", file=out)  # type: ignore[arg-type]
    print(f"  {verb} edges:           {c.inserted_edges}", file=out)  # type: ignore[arg-type]
    print(f"  skipped orphan edges:     {c.skipped_orphan_edges}", file=out)  # type: ignore[arg-type]
    copy_verb = "copied" if report.applied else "would copy"
    print(f"  {copy_verb} corroborations: {c.copied_corroborations}", file=out)  # type: ignore[arg-type]
    print(f"  skipped unknown corroborations: {c.skipped_unknown_corroborations}", file=out)  # type: ignore[arg-type]
    print(f"  normalized unknown values: {c.normalized_unknown_values}", file=out)  # type: ignore[arg-type]
    if not report.applied:
        print("", file=out)  # type: ignore[arg-type]
        print(
            "re-run with --apply to actually copy "
            "(add --all to skip the project-mention filter).",
            file=out,  # type: ignore[arg-type]
        )


def _cmd_migrate_upgrade(args: argparse.Namespace, out: object) -> int:
    """Upgrade the active store on a copy and swap it in only after confirmation."""
    import sqlite3

    if args.from_path is not None or args.apply or args.copy_all:
        print(
            "aelf migrate: --upgrade cannot be combined with --from, --apply, or --all",
            file=sys.stderr,
        )
        return 2

    selection = resolve_store()
    target = selection.path
    if str(target) == ":memory:":
        print(
            "aelf migrate --upgrade: cannot upgrade an in-memory store",
            file=sys.stderr,
        )
        return 1

    project_ctx = store_identity(selection, create=False)
    aborted_eof = False

    def _confirm(report: UpgradeReport) -> bool:
        nonlocal aborted_eof
        _print_upgrade_report(report, out=out)
        if args.yes:
            return True
        prompt = f"Swap upgraded copy into {report.store_path}? [y/N]: "
        print(prompt, end="", flush=True, file=out)  # type: ignore[arg-type]
        try:
            answer = input().strip().lower()
        except EOFError:
            aborted_eof = True
            return False
        return answer in ("y", "yes")

    try:
        report = _upgrade_store_action(
            target,
            project_context_default=project_ctx,
            confirm=_confirm,
            yes=args.yes,
        )
    except FileNotFoundError:
        print(
            f"aelf migrate --upgrade: no store exists at {target}",
            file=sys.stderr,
        )
        return 1
    except (
        ConcurrentStoreWriteError,
        sqlite3.DatabaseError,
        OSError,
        ValueError,
    ) as exc:
        print(f"aelf migrate --upgrade failed: {exc}", file=sys.stderr)
        return 1

    if report.failed_migrations:
        _print_upgrade_report(report, out=out)
        for name, err in sorted(report.failed_migrations.items()):
            print(
                f"aelf migrate --upgrade: migration {name} failed: {err}",
                file=sys.stderr,
            )
        return 1

    if aborted_eof:
        print(
            "aborted: no confirmation was read; pass --yes to swap without prompting.",
            file=sys.stderr,
        )
        return 1

    if report.swapped:
        print(f"upgraded store swapped into {report.store_path}.", file=out)  # type: ignore[arg-type]
    else:
        print("upgrade cancelled; store unchanged.", file=out)  # type: ignore[arg-type]
    return 0


def _print_upgrade_report(report: UpgradeReport, out: object) -> None:
    b = report.before
    a = report.after
    print("migrate (--upgrade):", file=out)  # type: ignore[arg-type]
    print(f"  store: {report.store_path}", file=out)  # type: ignore[arg-type]
    for label, snap in (("Before", b), ("After", a)):
        print(f"  {label}:", file=out)  # type: ignore[arg-type]
        print(
            f"    beliefs:        {snap.beliefs} "
            f"(active: {snap.active_beliefs}, retired: {snap.retired_beliefs}, "
            f"locked: {snap.locked_beliefs})",
            file=out,  # type: ignore[arg-type]
        )
        print(f"    edges:          {snap.edges}", file=out)  # type: ignore[arg-type]
        print(f"    corroborations: {snap.corroborations}", file=out)  # type: ignore[arg-type]
        print(f"    tables:         {snap.tables}", file=out)  # type: ignore[arg-type]
        print(f"    belief columns: {snap.belief_columns}", file=out)  # type: ignore[arg-type]
        print(f"    schema markers: {snap.schema_markers}", file=out)  # type: ignore[arg-type]
        print(f"    size bytes:     {snap.size_bytes}", file=out)  # type: ignore[arg-type]
    deltas = [
        (name, getattr(a, attr) - getattr(b, attr))
        for name, attr in (
            ("beliefs", "beliefs"),
            ("active beliefs", "active_beliefs"),
            ("retired beliefs", "retired_beliefs"),
            ("locked beliefs", "locked_beliefs"),
            ("edges", "edges"),
            ("corroborations", "corroborations"),
            ("tables", "tables"),
            ("belief columns", "belief_columns"),
            ("schema markers", "schema_markers"),
            ("size bytes", "size_bytes"),
        )
        if getattr(a, attr) != getattr(b, attr)
    ]
    if deltas:
        summary = ", ".join(f"{name}: {delta:+d}" for name, delta in deltas)
        print(f"  Changes: {summary}", file=out)  # type: ignore[arg-type]
    else:
        print("  Changes: none (schema and counts unchanged)", file=out)  # type: ignore[arg-type]


def _cmd_store(args: argparse.Namespace, out: object) -> int:
    """`aelf store split [--apply] [--json] [--path DIR]` (#1796).

    Copies each belief with a file source under a `[store]` marker folder
    from the repository store into that folder's store. A dry run unless
    `--apply`. Exits 0 on success, 1 when a target store can't be read
    or its copy failed, or the repository store can't be read, and 2
    when the command refuses to run: `--apply` with `AELFRICE_DB` set, a
    `--path` that is no folder, a folder outside a git work tree, no
    repository store, a folder of the work tree it can't list or search,
    or a broken marker anywhere in the work tree (`StoreMarkerError`,
    caught here so every error from this command has one prefix).
    """
    from aelfrice.store_split import (  # noqa: PLC0415
        SplitError,
        SplitRefused,
        format_report,
        split_store,
    )

    # `split_store` reads the current folder's path itself, so a folder
    # that is gone or that it can't search gets its one-line refusal.
    start = Path(args.path or os.curdir)
    if not args.apply and os.environ.get("AELFRICE_DB"):
        print(
            "aelf store split: AELFRICE_DB is set and hides every [store] "
            "marker, so this dry run finds no marker store",
            file=sys.stderr,
        )
    try:
        report = split_store(start, apply=bool(args.apply))
    except (SplitRefused, StoreMarkerError) as exc:
        print(f"aelf store split: {exc}", file=sys.stderr)
        return 2
    except SplitError as exc:
        print(f"aelf store split: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report.to_json(), indent=2), file=out)  # type: ignore[arg-type]
    else:
        print(format_report(report), file=out)  # type: ignore[arg-type]
    return 1 if report.failed else 0


def _begin_ingest_helper_run(store: MemoryStore) -> CounterRun | None:
    """Start the ingest helper's K11 counter run beside `store`.

    Only a run whose argv carries the hidden `--counters-helper` flag,
    which the transcript logger passes, calls this, so a manual
    `aelf ingest-transcript` writes no counter line. The timer starts
    before the counter module's first import in this process. An
    in-memory store gets no run, and an error from counter code gives no
    run.
    """
    store_path = _counted_store_path(store)
    if store_path is None:
        return None
    started = time.perf_counter()
    try:
        from aelfrice import feature_counters

        return feature_counters.begin_helper_run(
            feature_counters.HELPER_INGEST, started=started, store_path=store_path,
        )
    except Exception:  # noqa: BLE001 - counting never changes the command
        return None


def _cmd_ingest_transcript(args: argparse.Namespace, out: object) -> int:
    """Ingest one or many JSONL turn-logs into the active project's DB.

    Three call shapes:
      - `aelf ingest-transcript PATH` — single-file ingest. Used by
        the transcript-logger PreCompact hook (detached spawn on
        rotation) and by manual recovery / replay.
      - `aelf ingest-transcript --batch DIR` — recurse into DIR for
        every `*.jsonl` and ingest each. Handles the v1.2.0
        transcript-logger format AND the the upstream auto-memory tool internal
        session-log format under `~/.claude/projects/` (issue #115).
      - `aelf ingest-transcript --batch DIR --since YYYY-MM-DD` —
        same, but skip files whose mtime is older than the cutoff.

    Returns 0 on success or empty input. Returns 1 only when the
    explicit single-file `path` does not exist or `--batch` resolves
    to a non-existent directory.
    """
    from aelfrice.ingest import ingest_jsonl, ingest_jsonl_dir

    if args.batch:
        return _cmd_ingest_transcript_batch(args, out, ingest_jsonl_dir)
    if not args.path:
        print(
            "ingest-transcript: provide PATH or --batch DIR",
            file=sys.stderr,
        )
        return 1
    path = Path(args.path)
    if not path.is_file():
        print(f"ingest-transcript: {path} not found", file=sys.stderr)
        return 1
    store = _open_store()
    helper_run = (
        _begin_ingest_helper_run(store)
        if getattr(args, "counters_helper", False) else None
    )
    try:
        result = ingest_jsonl(store, path, source_label=args.source_label)
    finally:
        store.close()
    if helper_run is not None:
        # B01's finished line follows the ingest's own `ingest_log` record.
        try:
            helper_run.finished("B01")
            helper_run.finish()
        except Exception as exc:  # noqa: BLE001 - counting never changes the command
            _debug_log("ingest helper counter flush failed: %s", exc)
    print(
        f"ingest-transcript: {path.name} "
        f"lines={result.lines_read} "
        f"turns={result.turns_ingested} "
        f"beliefs={result.beliefs_inserted} "
        f"edges={result.edges_inserted} "
        f"skipped={result.skipped_lines}",
        file=out,  # type: ignore[arg-type]
    )
    return 0


def _cmd_ingest_transcript_batch(
    args: argparse.Namespace, out: object, ingest_dir,
) -> int:
    """Helper: handle the `--batch DIR [--since DATE]` path.

    Split out so the single-file path stays simple. The `since` parse
    is intentionally lenient — accepts `YYYY-MM-DD` and full ISO
    timestamps; anything else is rejected up-front.
    """
    directory = Path(args.batch)
    if not directory.is_dir():
        print(
            f"ingest-transcript: --batch directory {directory} not found",
            file=sys.stderr,
        )
        return 1
    cutoff: datetime | None = None
    if args.since:
        try:
            cutoff = datetime.fromisoformat(args.since)
        except ValueError:
            print(
                f"ingest-transcript: --since must be ISO date or "
                f"timestamp; got {args.since!r}",
                file=sys.stderr,
            )
            return 1
    store = _open_store()
    try:
        result = ingest_dir(
            store, directory,
            since=cutoff, source_label=args.source_label,
        )
    finally:
        store.close()
    print(
        f"ingest-transcript --batch {directory}: "
        f"files_walked={result.files_walked} "
        f"files_ingested={result.files_ingested} "
        f"files_skipped_age={result.files_skipped_age} "
        f"lines={result.lines_read} "
        f"turns={result.turns_ingested} "
        f"beliefs={result.beliefs_inserted} "
        f"edges={result.edges_inserted} "
        f"skipped={result.skipped_lines}",
        file=out,  # type: ignore[arg-type]
    )
    return 0


def _cmd_regime(args: argparse.Namespace, out: object) -> int:
    """Print the v1.0 regime classifier output (supersede / ignore / mixed).

    Preserved as a separate command in v1.1.0 after `aelf health` was
    rewritten as the structural auditor. The classifier is informational
    — it never affects exit status.
    """
    _ = args
    store = _open_store_for_report("regime")
    try:
        report = assess_health(store)
    finally:
        store.close()
    print(f"brain mode:                  {report.regime}", file=out)  # type: ignore[arg-type]
    if report.regime != REGIME_INSUFFICIENT_DATA:
        print(
            f"classification confidence:   {report.classification_confidence:.2f}",
            file=out,  # type: ignore[arg-type]
        )
    print("", file=out)  # type: ignore[arg-type]
    print(regime_description(report.regime), file=out)  # type: ignore[arg-type]
    if report.regime != REGIME_INSUFFICIENT_DATA:
        f = report.features
        print("", file=out)  # type: ignore[arg-type]
        print(f"beliefs:                {f.n_beliefs}", file=out)  # type: ignore[arg-type]
        print(f"mean confidence:        {f.confidence_mean:.3f}", file=out)  # type: ignore[arg-type]
        print(f"mean evidence (a+b):    {f.mass_mean:.2f}", file=out)  # type: ignore[arg-type]
        print(f"locks per 1000 beliefs: {f.lock_per_1000:.2f}", file=out)  # type: ignore[arg-type]
        print(f"edges per belief:       {f.edge_per_belief:.2f}", file=out)  # type: ignore[arg-type]
    return 0


def _print_replay_report(
    report: object,
    out: object,
) -> None:
    """Print a human-readable summary of a FullEqualityReport.

    Format (stable — tests pin specific lines):

        replay full-equality report
        ---------------------------
        log rows considered:       <n>
        excluded (legacy_unknown): <n>
        excluded (deleted):        <n>
        matched:                   <n>
        mismatched:                <n>
        derived_orphan:            <n>
        canonical_orphan:          <n>
        legacy_origin_backfill:    <n>
        feedback_derived_edges:    <n>   (informational)
        mutable_divergence:        <n>   (informational)
        edge_set_divergence:       <n>

    When `mutable_divergence` is non-zero a per-field breakdown follows,
    one indented `<field>: <n>` line per diverging field. These are the
    fields outside the strict shape-equality contract (#1167) — mutated
    legitimately after ingest, so a non-zero count is expected on a live
    store and never means drift.

    `edge_set_divergence` carries no `(informational)` suffix because it
    is the one counter here that DOES mean drift (#1354): the edge set is
    re-derivable from the log row, so a disagreement is a derivation
    regression rather than a legitimate post-ingest rewrite.

    If drift > 0, a "drift examples" section follows with one sub-block
    per non-empty bucket.
    """
    from aelfrice.replay import MUTABLE_FIELDS, FullEqualityReport
    assert isinstance(report, FullEqualityReport)
    lines = [
        "replay full-equality report",
        "---------------------------",
        f"log rows considered:       {report.total_log_rows}",
        f"excluded (legacy_unknown): {report.excluded_legacy_unknown}",
        f"excluded (deleted):        {report.excluded_purged}",
        f"matched:                   {report.matched}",
        f"mismatched:                {report.mismatched}",
        f"derived_orphan:            {report.derived_orphan}",
        f"canonical_orphan:          {report.canonical_orphan}",
        f"legacy_origin_backfill:    {report.legacy_origin_backfill}",
        f"feedback_derived_edges:    {report.feedback_derived_edges}"
        "   (informational)",
        f"mutable_divergence:        {report.mutable_divergence}"
        "   (informational)",
        f"edge_set_divergence:       {report.edge_set_divergence}",
    ]
    for name in MUTABLE_FIELDS:
        count = report.mutable_field_counts.get(name, 0)
        if count:
            lines.append(f"  {name}: {count}")
    for line in lines:
        print(line, file=out)  # type: ignore[arg-type]

    if report.has_drift:
        print("", file=out)  # type: ignore[arg-type]
        print("drift examples:", file=out)  # type: ignore[arg-type]
        for bucket, examples in report.drift_examples.items():
            if not examples:
                continue
            print(f"  [{bucket}]", file=out)  # type: ignore[arg-type]
            for ex in examples:
                print(f"    {ex}", file=out)  # type: ignore[arg-type]


def _dispatch_doctor_pass(args: argparse.Namespace, out: object) -> int | None:
    """Dispatch single-pass `aelf doctor` flags, returning exit code or None."""
    pass_dispatch: tuple[tuple[str, Callable[[argparse.Namespace, object], int]], ...] = (
        ("repair_edges", _cmd_doctor_repair_edges),
        ("repair_utc_created_at", lambda a, o: _cmd_doctor_repair_utc_created_at(a, o)),
        ("retire_scheduled_prompts", lambda a, o: _cmd_doctor_retire_scheduled_prompts(a, o)),
        ("retire_relay_rows", lambda a, o: _cmd_doctor_relay_rows(a, o, restore=False)),
        ("restore_relay_rows", lambda a, o: _cmd_doctor_relay_rows(a, o, restore=True)),
        ("retire_mirror_versions", lambda a, o: _cmd_doctor_retire_mirror_versions(a, o)),
        ("clean_commit_triples", lambda a, o: _cmd_doctor_clean_commit_triples(a, o)),
        ("restore_commit_triples", lambda a, o: _cmd_doctor_restore_commit_triples(a, o)),
        ("purge_commit_triples", lambda a, o: _cmd_doctor_purge_commit_triples(a, o)),
        ("gc_orphan_feedback", lambda a, o: _cmd_doctor_gc_orphan_feedback(a, o)),
        ("gc_filesystem_corroboration", lambda a, o: _cmd_doctor_gc_filesystem_corroboration(a, o)),
        ("promote_retention", lambda a, o: _cmd_doctor_promote_retention(a, o)),
        ("replay", lambda a, o: _cmd_doctor_replay(a, o)),
        ("dedup", lambda a, o: _cmd_doctor_dedup(a, o)),
        ("consolidate", lambda a, o: _cmd_doctor_consolidate(a, o)),
        ("relationships", lambda a, o: _cmd_doctor_relationships(a, o)),
        ("detect_stale", lambda a, o: _cmd_doctor_detect_stale(a, o)),
        ("derive_pending", lambda a, o: _cmd_doctor_derive_pending(a, o)),
        ("prune_dormant", lambda a, o: _cmd_doctor_prune_dormant(a, o)),
        ("prune_noise", lambda a, o: _cmd_doctor_prune_noise(a, o)),
        ("backfill_ingest", lambda a, o: _cmd_doctor_backfill_ingest(a, o)),
        ("meta_beliefs", lambda a, o: _cmd_doctor_meta_beliefs(a, o)),
        ("hot_path", lambda a, o: _cmd_doctor_hot_path(a, o)),
    )
    for attr, handler in pass_dispatch:
        if getattr(args, attr, False):
            return handler(args, out)
    return None


def _cmd_doctor(args: argparse.Namespace, out: object) -> int:
    """Diagnose hooks + brain-graph health.

    `args.scope`:
      - `hooks`  → settings.json hook validation only.
      - `graph`  → structural audit only (orphan threads, FTS5 sync,
                   locked contradictions).
      - `core-gate` → core admission gate label coverage, or with
                   `--emit` the backlog drain (#1638); see
                   `_cmd_doctor_core_gate`.
      - None     → run hooks and graph (default).

    `--replay` routes to the v2.x full-equality probe (#262); it
    bypasses the hooks/graph checks and exits after printing the report.
    Exit 0 if ``mismatched + derived_orphan + edge_set_divergence == 0``
    (or <= ``--max-drift`` when that flag is set); exit 1 otherwise. The
    sum is the drift-triggering set of `FullEqualityReport.has_drift`;
    the informational counters are excluded from both.

    Exit 1 if any structural failure fires in either subcheck;
    informational warnings never trip exit. The v1.2 deprecated alias
    `aelf health` routes here with scope='graph' implicitly via
    `_cmd_health`.
    """
    host_doctor = _DOCTOR_BY_HOST.get(host_of(args))
    if host_doctor is not None:
        return host_doctor(args, out)
    if getattr(args, "scope", None) == "core-gate":
        return _cmd_doctor_core_gate(args, out)
    if (
        getattr(args, "emit", False)
        or getattr(args, "core_gate_rerun", None) is not None
        or getattr(args, "core_gate_limit", None) is not None
        or getattr(args, "core_gate_out", None) is not None
    ):
        print(
            "doctor: --emit, --rerun, --limit, and --out apply only to "
            "`aelf doctor core-gate`.",
            file=sys.stderr,
        )
        return 2
    passes = [
        flag for flag, dest in (
            ("--gc-orphan-feedback", "gc_orphan_feedback"),
            ("--gc-filesystem-corroboration", "gc_filesystem_corroboration"),
            ("--repair-edges", "repair_edges"),
            ("--repair-utc-created-at", "repair_utc_created_at"),
            ("--retire-scheduled-prompts", "retire_scheduled_prompts"),
            ("--retire-relay-rows", "retire_relay_rows"),
            ("--restore-relay-rows", "restore_relay_rows"),
            ("--retire-mirror-versions", "retire_mirror_versions"),
            ("--clean-commit-triples", "clean_commit_triples"),
            ("--restore-commit-triples", "restore_commit_triples"),
            ("--purge-commit-triples", "purge_commit_triples"),
        )
        if getattr(args, dest, False)
    ]
    if len(passes) > 1:
        print(
            f"doctor: {' and '.join(passes)} are separate passes; "
            "run them one at a time.",
            file=sys.stderr,
        )
        return 2
    pass_rc = _dispatch_doctor_pass(args, out)
    if pass_rc is not None:
        return pass_rc
    scope = getattr(args, "scope", None)
    exit_code = 0
    if scope in (None, "hooks"):
        project_root = Path(args.project_root) if args.project_root else None
        user_settings = (
            Path(args.user_settings) if args.user_settings else None
        )
        hook_failures_log = (
            Path(args.hook_failures_log) if args.hook_failures_log else None
        )
        known_subs = _known_cli_subcommands()
        report = diagnose(
            user_settings=user_settings,
            project_root=project_root,
            hook_failures_log=hook_failures_log,
            known_cli_subcommands=known_subs,
            hrr_store_path=str(db_path()),
            store_path=str(db_path()),
            user_store_path=str(user_db_path()),
        )
        print(format_report(report), file=out)  # type: ignore[arg-type]
        _print_doctor_store_check(out)
        if report.aelf_broken:
            exit_code = 1
        if getattr(args, "fix", False):
            _cmd_doctor_fix_hooks(args, report, out)
    if scope in (None, "graph"):
        if scope is None:
            print("", file=out)  # type: ignore[arg-type]
        graph_exit = _cmd_health(args, out)
        if graph_exit != 0:
            exit_code = graph_exit
    return exit_code


def _cmd_doctor_fix_hooks(
    args: argparse.Namespace, report: object, out: object,
) -> None:
    """Apply `prune_broken_aelf_hooks` to every settings.json doctor scanned.

    Called from `_cmd_doctor` when `--fix` is set. Reads the list of
    scopes/paths off the already-built `DoctorReport` so the prune
    decision matches what doctor just reported. `args.dry_run` flips
    the prune into report-only mode.

    Custom hooks (non-`aelf-` basename) are never touched by the
    prune helper itself — this wrapper only handles I/O.
    """
    from typing import cast

    dry_run = bool(getattr(args, "dry_run", False))
    scopes_scanned = cast(
        list[tuple[str, Path]],
        getattr(report, "scopes_scanned", []),
    )
    if not scopes_scanned:
        return
    print("", file=out)  # type: ignore[arg-type]
    any_removed = False
    for _scope, path in scopes_scanned:
        # #1161: hold the settings lock for this scope's prune. A dry run
        # writes nothing, so it needs no lock and must not be blocked by
        # a sibling holding one.
        try:
            if dry_run:
                prune = prune_broken_aelf_hooks(path, dry_run=True)
            else:
                with settings_transaction(path):
                    prune = prune_broken_aelf_hooks(path, dry_run=False)
        except (FileLockTimeout, SettingsChangedDuringTransaction) as exc:
            print(
                f"--fix: skipped {path} ({exc})",
                file=out,  # type: ignore[arg-type]
            )
            continue
        verb = "would prune" if dry_run else "pruned"
        if prune.total_removed:
            any_removed = True
            events = ", ".join(
                f"{event}={count}"
                for event, count in sorted(prune.removed_per_event.items())
            )
            noun = "entry" if prune.total_removed == 1 else "entries"
            print(
                f"--fix: {verb} {prune.total_removed} stale aelf-* hook "
                f"{noun} ({events}) from {path}",
                file=out,  # type: ignore[arg-type]
            )
        # #1161: reported separately from the stale-path prune — a
        # collapsed entry resolved fine, it was just installed twice.
        if prune.total_duplicates_removed:
            any_removed = True
            dupe_events = ", ".join(
                f"{event}={count}"
                for event, count in sorted(prune.duplicates_per_event.items())
            )
            dupe_noun = (
                "entry" if prune.total_duplicates_removed == 1 else "entries"
            )
            dupe_verb = "would collapse" if dry_run else "collapsed"
            print(
                f"--fix: {dupe_verb} {prune.total_duplicates_removed} "
                f"duplicate aelf-* hook {dupe_noun} ({dupe_events}) "
                f"from {path}",
                file=out,  # type: ignore[arg-type]
            )
    if not any_removed:
        print(
            "--fix: no stale or duplicate aelf-* hook entries to prune",
            file=out,  # type: ignore[arg-type]
        )


def _cmd_doctor_hot_path(args: argparse.Namespace, out: object) -> int:
    """Surface ``belief_touches`` per-session inventory (#816 v1).

    Read-only diagnostic. Lists every session_id that has at least one
    touch row, with its row count and most-recent fire_idx. Useful for
    operators inspecting whether the touch-state substrate is
    accumulating data ahead of the H3 consumer flip (R7c-gated).

    Always exits 0; v1 is observational. The future consumer flip will
    add a gate path here that compares writes against expected
    cardinality.
    """
    store = _open_store()
    try:
        sessions = store.list_touch_sessions()
    finally:
        store.close()
    if not sessions:
        print(
            "aelf doctor --hot-path: belief_touches is empty.",
            file=out,  # type: ignore[arg-type]
        )
        return 0
    print(
        f"aelf doctor --hot-path: {len(sessions)} session(s) with touch state.",
        file=out,  # type: ignore[arg-type]
    )
    print(
        f"{'session_id':<48}  {'rows':>8}  {'max_fire_idx':>14}",
        file=out,  # type: ignore[arg-type]
    )
    for sid, n, max_fire in sessions:
        print(
            f"{sid:<48}  {n:>8d}  {max_fire:>14d}",
            file=out,  # type: ignore[arg-type]
        )
    return 0


def _cmd_doctor_meta_beliefs(args: argparse.Namespace, out: object) -> int:
    """Surface installed meta-belief state (#755 substrate diagnostic).

    Lists every row in ``meta_beliefs`` with its config + decayed
    surfaced value + per-signal-class sub-posterior breakdown. Text
    mode emits a human-readable table; ``--json`` emits a stable
    object so downstream tooling (eval-harness gates, dashboards) can
    parse without screen-scraping. Always exits 0; this is a diagnostic
    surface, not a gate.
    """
    import json as _json
    import time as _time
    from aelfrice.meta_beliefs import decay_state

    store = _open_store()
    try:
        states = store.list_meta_beliefs()
    finally:
        store.close()
    now_ts = int(_time.time())
    rows = [decay_state(s, now_ts=now_ts) for s in states]
    if getattr(args, "json_output", False):
        payload = {
            "now_ts": now_ts,
            "count": len(rows),
            "meta_beliefs": [
                {
                    "key": s.key,
                    "value": s.value,
                    "static_default": s.static_default,
                    "half_life_seconds": s.half_life_seconds,
                    "last_updated_ts": s.last_updated_ts,
                    "signal_weights": dict(sorted(s.signal_weights.items())),
                    "posteriors": [
                        {
                            "signal_class": p.signal_class,
                            "alpha": p.alpha,
                            "beta": p.beta,
                            "last_updated_ts": p.last_updated_ts,
                        }
                        for p in sorted(
                            s.posteriors.values(),
                            key=lambda p: p.signal_class,
                        )
                    ],
                }
                for s in rows
            ],
        }
        print(_json.dumps(payload, indent=2, sort_keys=False), file=out)  # type: ignore[arg-type]
        return 0
    if not rows:
        print("aelf doctor --meta-beliefs: no meta-beliefs installed.",
              file=out)  # type: ignore[arg-type]
        return 0
    print(f"aelf doctor --meta-beliefs: {len(rows)} installed (now_ts={now_ts})",
          file=out)  # type: ignore[arg-type]
    for s in rows:
        print(
            f"\n  {s.key}\n"
            f"    value           = {s.value:.6f}\n"
            f"    static_default  = {s.static_default}\n"
            f"    half_life       = {s.half_life_seconds}s\n"
            f"    last_updated_ts = {s.last_updated_ts}",
            file=out,  # type: ignore[arg-type]
        )
        if not s.posteriors:
            print("    posteriors      = (none — cold start)",
                  file=out)  # type: ignore[arg-type]
            continue
        print("    posteriors:", file=out)  # type: ignore[arg-type]
        for cls in sorted(s.posteriors.keys()):
            p = s.posteriors[cls]
            weight = s.signal_weights.get(cls, 0.0)
            print(
                f"      [{cls}] alpha={p.alpha:.4f} beta={p.beta:.4f} "
                f"weight={weight} ts={p.last_updated_ts}",
                file=out,  # type: ignore[arg-type]
            )
    return 0


def _cmd_doctor_dedup(args: argparse.Namespace, out: object) -> int:
    """Run the v2.0 dedup audit (#197 R1).

    Walks the store, finds near-duplicate belief pairs with Jaccard >=
    `--dedup-jaccard` AND Levenshtein ratio >= `--dedup-levenshtein`,
    and prints a clustered report. Read-only: no edges are inserted,
    no beliefs are mutated. The write-path SUPERSEDES hook is the
    bench-gated R2 deferred behind the corpus benchmark.

    Exit 0 on success regardless of cluster count — clusters are
    diagnostic, not failure conditions. Exit 1 only on store-open
    errors.
    """
    from aelfrice.dedup import (
        DedupConfig,
        dedup_audit,
        format_audit_report,
        load_dedup_config,
    )

    config = load_dedup_config()
    j_override = getattr(args, "dedup_jaccard", None)
    l_override = getattr(args, "dedup_levenshtein", None)
    mp_override = getattr(args, "dedup_max_pairs", None)
    config = DedupConfig(
        jaccard_min=(
            float(j_override) if j_override is not None else config.jaccard_min
        ),
        levenshtein_min=(
            float(l_override)
            if l_override is not None
            else config.levenshtein_min
        ),
        max_candidate_pairs=(
            int(mp_override)
            if mp_override is not None
            else config.max_candidate_pairs
        ),
    )

    # getattr matches the sibling --dedup-* arg reads above and guards
    # hand-built Namespaces in direct-call tests; store_true already
    # yields a bool, so no bool() wrapper is needed.
    locked_only = getattr(args, "dedup_locks", False)
    store = _open_store()
    try:
        report = dedup_audit(
            store,
            jaccard_min=config.jaccard_min,
            levenshtein_min=config.levenshtein_min,
            max_candidate_pairs=config.max_candidate_pairs,
            locked_only=locked_only,
        )
    except ValueError as exc:
        print(f"aelf doctor dedup: {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()
    if locked_only:
        print("(scanned user-locked beliefs only — #1016-C)", file=out)  # type: ignore[arg-type]

    print(format_audit_report(report), file=out)  # type: ignore[arg-type]
    return 0


def _cmd_doctor_consolidate(args: argparse.Namespace, out: object) -> int:
    """Run the audit-only consolidation report (#1312, #1176 proposal 4).

    Clusters near-duplicate active beliefs at the shipped dedup
    thresholds, picks each component's medoid, and reports how many
    beliefs a contraction would retire. Read-only: no edges are
    inserted, no beliefs are retired, no log rows are written.

    Contraction itself is deliberately not built — the operator funded
    the report and not the write path, because the measured reach is
    ~2% of the store.

    Exit 0 regardless of cluster count: clusters are diagnostic, not
    failure conditions. Exit 1 only on malformed thresholds.
    """
    from aelfrice.consolidate import (
        DEFAULT_MAX_CANDIDATE_PAIRS,
        consolidation_audit,
        format_consolidation_report,
    )
    from aelfrice.dedup import load_dedup_config

    config = load_dedup_config()
    j_override = getattr(args, "consolidate_jaccard", None)
    l_override = getattr(args, "consolidate_levenshtein", None)
    df_override = getattr(args, "consolidate_max_pairs", None)

    store = _open_store()
    try:
        report = consolidation_audit(
            store,
            jaccard_min=(
                float(j_override)
                if j_override is not None
                else config.jaccard_min
            ),
            levenshtein_min=(
                float(l_override)
                if l_override is not None
                else config.levenshtein_min
            ),
            max_candidate_pairs=(
                int(df_override)
                if df_override is not None
                else DEFAULT_MAX_CANDIDATE_PAIRS
            ),
        )
    except ValueError as exc:
        print(f"aelf doctor consolidate: {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()

    print(format_consolidation_report(report), file=out)  # type: ignore[arg-type]
    return 0


def _cmd_doctor_relationships(args: argparse.Namespace, out: object) -> int:
    """Run the v2.0 semantic-relationship audit (#201).

    Walks the store, classifies near-pair relationships
    (``contradicts`` / ``refines``) by modality + quantifier signal
    divergence, and prints a report. Read-only: no edges are inserted,
    no beliefs are mutated. The write-path ``CONTRADICTS`` hook remains
    the bench-gated R2 deferred behind the corpus benchmark.
    POTENTIALLY_STALE edges are written via ``--detect-stale`` (#387).

    Exit 0 on success regardless of pair count — pairs are diagnostic,
    not failure conditions. Exit 1 only on store-open errors.
    """
    from aelfrice.relationship_detector import (
        RelationshipDetectorConfig,
        format_audit_report,
        load_relationship_detector_config,
        relationships_audit,
    )

    config = load_relationship_detector_config()
    j_override = getattr(args, "relationships_jaccard", None)
    c_override = getattr(args, "relationships_confidence", None)
    mp_override = getattr(args, "relationships_max_pairs", None)
    config = RelationshipDetectorConfig(
        jaccard_min=(
            float(j_override) if j_override is not None else config.jaccard_min
        ),
        residual_overlap_min=config.residual_overlap_min,
        confidence_min=(
            float(c_override)
            if c_override is not None
            else config.confidence_min
        ),
        max_candidate_pairs=(
            int(mp_override)
            if mp_override is not None
            else config.max_candidate_pairs
        ),
    )

    store = _open_store()
    try:
        report = relationships_audit(
            store,
            jaccard_min=config.jaccard_min,
            residual_overlap_min=config.residual_overlap_min,
            confidence_min=config.confidence_min,
            max_candidate_pairs=config.max_candidate_pairs,
        )
    except ValueError as exc:
        print(f"aelf doctor relationships: {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()

    print(
        format_audit_report(report, confidence_min=config.confidence_min),
        file=out,  # type: ignore[arg-type]
    )
    return 0


def _cmd_doctor_detect_stale(args: argparse.Namespace, out: object) -> int:
    """Emit POTENTIALLY_STALE edges for sub-confidence contradicting pairs (#387).

    Runs ``write_potentially_stale_edges`` against the open store, which:

    1. Calls ``relationships_audit`` to find all contradicting pairs.
    2. Filters to sub-confidence pairs (score < ``confidence_min``).
    3. For each such pair emits one POTENTIALLY_STALE edge from the newer
       belief to the older one (newer = greater ``created_at``, tie-break
       on lex ``id``).
    4. Skips pairs whose edge already exists (idempotent).

    Reuses ``--relationships-jaccard`` / ``--relationships-confidence`` /
    ``--relationships-max-pairs`` overrides — semantics are shared with
    ``--relationships``.

    Exit 0 on success. Exit 1 only on store-open or threshold errors.
    """
    from aelfrice.relationship_detector import (
        RelationshipDetectorConfig,
        format_write_report,
        load_relationship_detector_config,
        write_potentially_stale_edges,
    )

    config = load_relationship_detector_config()
    j_override = getattr(args, "relationships_jaccard", None)
    c_override = getattr(args, "relationships_confidence", None)
    mp_override = getattr(args, "relationships_max_pairs", None)
    config = RelationshipDetectorConfig(
        jaccard_min=(
            float(j_override) if j_override is not None else config.jaccard_min
        ),
        residual_overlap_min=config.residual_overlap_min,
        confidence_min=(
            float(c_override)
            if c_override is not None
            else config.confidence_min
        ),
        max_candidate_pairs=(
            int(mp_override)
            if mp_override is not None
            else config.max_candidate_pairs
        ),
    )

    store = _open_store()
    try:
        write_report = write_potentially_stale_edges(
            store,
            jaccard_min=config.jaccard_min,
            residual_overlap_min=config.residual_overlap_min,
            confidence_min=config.confidence_min,
            max_candidate_pairs=config.max_candidate_pairs,
        )
    except ValueError as exc:
        print(f"aelf doctor --detect-stale: {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()

    print(format_write_report(write_report), file=out)  # type: ignore[arg-type]
    return 0


def _cmd_doctor_derive_pending(
    args: argparse.Namespace,  # noqa: ARG001
    out: object,
) -> int:
    """Run the derivation worker over every unstamped ingest_log row (#264).

    Manual escape hatch for the recover-by-replay crash semantics from
    `docs/design/historical/v2_derivation_worker.md`. If a worker died between batches and
    left log rows with `derived_belief_ids IS NULL`, this sweep walks
    them, derives, and stamps each.

    Exit 0 on success regardless of how many rows were swept (zero is
    the steady-state expectation, not an error). Exit 1 only on store
    open / worker exception.
    """
    store = _open_store()
    try:
        before = len(store.list_unstamped_ingest_log())
        report = run_worker(store)
        after = len(store.list_unstamped_ingest_log())
    except Exception as exc:  # pragma: no cover - surface and bail
        print(f"aelf doctor --derive-pending: {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()
    print(
        "derive-pending sweep\n"
        "--------------------\n"
        f"unstamped before:    {before}\n"
        f"rows scanned:        {report.rows_scanned}\n"
        f"beliefs inserted:    {report.beliefs_inserted}\n"
        f"beliefs corroborated:{report.beliefs_corroborated}\n"
        f"rows stamped:        {report.rows_stamped}\n"
        f"persist=False skips: {report.rows_skipped_no_belief}\n"
        f"unstamped after:     {after}",
        file=out,  # type: ignore[arg-type]
    )
    return 0


def _cmd_doctor_replay(args: argparse.Namespace, out: object) -> int:
    """Run the v2.x full-equality replay probe (#262).

    Called from `_cmd_doctor` when ``--replay`` is set.  Opens the
    store, runs `replay_full_equality`, prints the report, and returns
    0 or 1 based on drift counts and the ``--max-drift`` threshold.
    """
    from aelfrice.replay import replay_full_equality

    max_drift: int | None = getattr(args, "max_drift", None)
    _de_raw = getattr(args, "drift_examples", None)
    drift_examples: int = 10 if _de_raw is None else int(_de_raw)
    replay_scope: str = getattr(args, "replay_scope", "all") or "all"

    store = _open_store_for_report("doctor")
    try:
        report = replay_full_equality(
            store,
            max_drift=max_drift,
            drift_examples=drift_examples,
            scope=replay_scope,  # type: ignore[arg-type]
        )
    finally:
        store.close()

    _print_replay_report(report, out)

    # Must match `FullEqualityReport.has_drift`. #1354 promoted the edge
    # set into that property; leaving it out here would print the drift
    # block and still exit 0, so every automated consumer — the nightly
    # soak, CI, anything reading the status code rather than the text —
    # would report all-clear on a derivation regression.
    drift_total = (
        report.mismatched + report.derived_orphan + report.edge_set_divergence
    )
    threshold = max(0, max_drift) if max_drift is not None else 0
    return 0 if drift_total <= threshold else 1


def _cmd_doctor_gc_orphan_feedback(
    args: argparse.Namespace, out: object
) -> int:
    """Garbage-collect `feedback_history` rows whose belief_id no
    longer resolves in `beliefs` (issue #223).

    Default is dry-run (count only). With `--apply`, deletes the
    orphan rows. Bypasses the hooks/graph checks; never touches
    LLMs.
    """
    apply = bool(getattr(args, "apply", False))
    store = _open_store()
    try:
        report = _gc_orphan_feedback(store, dry_run=not apply)
    finally:
        store.close()
    print(_format_orphan_feedback_report(report), file=out)  # type: ignore[arg-type]
    return 0


def _cmd_doctor_repair_edges(
    args: argparse.Namespace, out: object,
) -> int:
    """Repair schema-violating edges and delete undeclared edge types (#2026).

    Default is dry-run (read-only). With `--apply`, executes all repairs in one
    `BEGIN IMMEDIATE` transaction. Supports `--json`. Bypasses the hooks/graph
    checks.
    """
    import sqlite3
    from dataclasses import asdict

    from aelfrice.doctor import (
        format_edge_repair_report,
        repair_edge_declarations,
    )

    apply = bool(getattr(args, "apply", False))
    path = db_path()
    if not path.exists():
        print(
            f"aelf doctor --repair-edges: store not found: {path}",
            file=sys.stderr,
        )
        return 1
    try:
        report = repair_edge_declarations(str(path), apply=apply)
    except sqlite3.Error as exc:
        print(
            f"aelf doctor --repair-edges: database error: {exc}",
            file=sys.stderr,
        )
        return 1
    if getattr(args, "json_output", False):
        print(
            json.dumps(asdict(report), indent=2, sort_keys=True),
            file=out,  # type: ignore[arg-type]
        )
    else:
        print(
            format_edge_repair_report(report),
            file=out,  # type: ignore[arg-type]
        )
    return 0


def _cmd_doctor_repair_utc_created_at(
    args: argparse.Namespace, out: object
) -> int:
    """Rewrite offset-form `created_at` values as UTC and re-chain the
    affected spine sessions (issue #1660).

    Default is dry-run: it reports the rows, the sessions, and the spine
    edges the re-chain would change. With `--apply`, it writes them.
    Bypasses the hooks/graph checks.
    """
    apply = bool(getattr(args, "apply", False))
    store = _open_store()
    try:
        report = _repair_utc_created_at(store, dry_run=not apply)
    finally:
        store.close()
    print(_format_utc_created_at_report(report), file=out)  # type: ignore[arg-type]
    return 0


def _cmd_doctor_retire_scheduled_prompts(
    args: argparse.Namespace, out: object
) -> int:
    """Retire beliefs derived only from scheduled prompts (issue #1780).

    Reads the host session files given as paths, or the `*.jsonl` files
    under a directory. Default is dry-run: it lists the beliefs. With
    `--apply`, it retires them. Locked beliefs are never retired.
    Bypasses the hooks/graph checks.
    """
    from aelfrice.scheduled_prompts import (  # noqa: PLC0415
        format_scheduled_prompt_report,
        retire_scheduled_prompt_beliefs,
    )

    paths = [Path(p) for p in args.retire_scheduled_prompts]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        print(
            "doctor --retire-scheduled-prompts: no such file or directory: "
            + ", ".join(missing),
            file=sys.stderr,
        )
        return 2
    apply = bool(getattr(args, "apply", False))
    store = _open_store()
    try:
        report = retire_scheduled_prompt_beliefs(
            store, paths, dry_run=not apply,
        )
    finally:
        store.close()
    print(format_scheduled_prompt_report(report), file=out)  # type: ignore[arg-type]
    return 0


def _cmd_doctor_relay_rows(
    args: argparse.Namespace, out: object, *, restore: bool,
) -> int:
    """Retire, or restore, beliefs stored from relay text as typed (#1877).

    Default is dry-run: it counts the relay rows by shape and lists the
    belief ids. With `--apply`, `--retire-relay-rows` retires them and
    `--restore-relay-rows` restores the ones it retired. Locked beliefs are
    never retired. Prints no belief text. Bypasses the hooks/graph checks.
    """
    from aelfrice.relay_rows import (  # noqa: PLC0415
        format_relay_restore_report,
        format_relay_rows_report,
        restore_relay_rows,
        retire_relay_rows,
    )

    apply = bool(getattr(args, "apply", False))
    store = _open_store()
    try:
        path = str(store.db_path)
        if restore:
            report = restore_relay_rows(store, dry_run=not apply)
            text = format_relay_restore_report(report, path)
        else:
            report = retire_relay_rows(store, dry_run=not apply)
            text = format_relay_rows_report(report, path)
    finally:
        store.close()
    print(text, file=out)  # type: ignore[arg-type]
    return 0


def _cmd_doctor_clean_commit_triples(
    args: argparse.Namespace, out: object,
) -> int:
    """Delete commit-triple edges and unprotected stub beliefs (#2051)."""
    from typing import IO, cast  # noqa: PLC0415

    from aelfrice.commit_triple_cleanup import clean_commit_triples  # noqa: PLC0415

    apply = bool(getattr(args, "apply", False))
    store = _open_store() if apply else _open_store_for_report("doctor")
    try:
        report = clean_commit_triples(
            store, dry_run=not apply, out=cast("IO[str]", out),
        )
    finally:
        store.close()
    if apply:
        if report.deleted_edges or report.deleted_stubs:
            print(
                f"deleted {report.deleted_edges} edge(s) and "
                f"{report.deleted_stubs} stub belief(s) "
                "(--restore-commit-triples --apply undoes; "
                "--purge-commit-triples --apply drops undo).",
                file=out,  # type: ignore[arg-type]
            )
        else:
            print("nothing to do.", file=out)  # type: ignore[arg-type]
    else:
        if report.edges_to_delete or report.stubs_to_delete:
            print(
                "dry-run; re-run with --apply to delete these rows.",
                file=out,  # type: ignore[arg-type]
            )
        else:
            print("nothing to do.", file=out)  # type: ignore[arg-type]
    return 0


def _cmd_doctor_restore_commit_triples(
    args: argparse.Namespace, out: object,
) -> int:
    """Undo commit-triple cleanup byte-for-byte (#2051)."""
    from typing import IO, cast  # noqa: PLC0415

    from aelfrice.commit_triple_cleanup import restore_commit_triples  # noqa: PLC0415
    from aelfrice.store import CommitTripleRestoreConflictError  # noqa: PLC0415

    apply = bool(getattr(args, "apply", False))
    store = _open_store() if apply else _open_store_for_report("doctor")
    try:
        report = restore_commit_triples(
            store, dry_run=not apply, out=cast("IO[str]", out),
        )
    except CommitTripleRestoreConflictError as exc:
        print(f"error: {exc}", file=out)  # type: ignore[arg-type]
        return 1
    finally:
        store.close()
    if apply:
        if report.restored_edges or report.restored_beliefs:
            print(
                f"restored {report.restored_edges} edge(s) and "
                f"{report.restored_beliefs} stub belief(s).",
                file=out,  # type: ignore[arg-type]
            )
        else:
            print("nothing to restore.", file=out)  # type: ignore[arg-type]
    else:
        if report.undo_edges or report.undo_beliefs:
            print(
                "dry-run; re-run with --apply to restore these rows.",
                file=out,  # type: ignore[arg-type]
            )
        else:
            print("nothing to restore.", file=out)  # type: ignore[arg-type]
    return 0


def _cmd_doctor_purge_commit_triples(
    args: argparse.Namespace, out: object,
) -> int:
    """Permanently purge the commit-triple cleanup undo snapshot (#2051)."""
    from typing import IO, cast  # noqa: PLC0415

    from aelfrice.commit_triple_cleanup import purge_commit_triples  # noqa: PLC0415

    apply = bool(getattr(args, "apply", False))
    store = _open_store() if apply else _open_store_for_report("doctor")
    try:
        report = purge_commit_triples(
            store, dry_run=not apply, out=cast("IO[str]", out),
        )
    finally:
        store.close()
    if apply:
        if report.purged_edges or report.purged_beliefs:
            print(
                f"purged undo snapshot ({report.purged_edges} edge(s), "
                f"{report.purged_beliefs} stub belief(s)).",
                file=out,  # type: ignore[arg-type]
            )
        else:
            print("nothing to purge.", file=out)  # type: ignore[arg-type]
    else:
        if report.undo_edges or report.undo_beliefs:
            print(
                "dry-run; re-run with --apply to purge the undo snapshot.",
                file=out,  # type: ignore[arg-type]
            )
        else:
            print("nothing to purge.", file=out)  # type: ignore[arg-type]
    return 0


def _cmd_doctor_retire_mirror_versions(
    args: argparse.Namespace, out: object,
) -> int:
    """Retire earlier versions of this project's memory fact files (#2023).

    Reads the claude-memory dir for the current directory's project.
    Default is dry-run: it lists each file's current belief and the
    earlier versions it would retire. With `--apply`, it stores and
    anchors each current version and retires the earlier ones. Locked
    beliefs are never retired. Prints no belief text. Bypasses the
    hooks/graph checks.
    """
    from aelfrice.claude_memory import derive_memory_dir  # noqa: PLC0415
    from aelfrice.claude_memory_reconcile import (  # noqa: PLC0415
        format_mirror_version_report,
        retire_mirror_versions,
    )

    apply = bool(getattr(args, "apply", False))
    memory_dir = derive_memory_dir(os.getcwd())
    if not memory_dir.is_dir():
        print(
            "no claude-memory directory for this project: run from the "
            "project root, where the host keeps its memory files.",
            file=out,  # type: ignore[arg-type]
        )
        return 1
    store = _open_store() if apply else _open_store_for_report("doctor")
    try:
        report = retire_mirror_versions(store, memory_dir, dry_run=not apply)
    finally:
        store.close()
    print(format_mirror_version_report(report), file=out)  # type: ignore[arg-type]
    return 0


def _cmd_doctor_core_gate_emit(
    limit: int | None, out_dir_arg: str | None, use_json: bool, w: Any,
) -> int:
    """Emit core-gate classifier batches for unlabeled core candidates."""
    if limit is not None and limit < 1:
        print("doctor core-gate: --limit must be at least 1.", file=sys.stderr)
        return 2
    from aelfrice.core_gate import (  # noqa: PLC0415
        CLASSIFIER_UNAVAILABLE,
        CLASSIFIER_VERSION,
    )

    if CLASSIFIER_VERSION is None:
        print(f"doctor core-gate: {CLASSIFIER_UNAVAILABLE}.", file=sys.stderr)
        return 1
    ok, out_dir = _make_core_gate_out_dir(out_dir_arg)
    if not ok:
        return 1
    store = _open_store()
    try:
        report = _emit_core_gate_batches(
            store, default_core_rule, limit=limit,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
    finally:
        store.close()
    paths = _write_core_gate_prompts(report.batches, out_dir)
    if paths is None:
        return 1
    if use_json:
        print(json.dumps({
            "classifier_version": report.classifier_version,
            "backlog": report.backlog,
            "left": report.left,
            "batches": [
                _core_gate_batch_json(b, paths) for b in report.batches
            ],
        }), file=w)
        return 0
    print(
        f"core-gate backlog: {report.backlog} unlabeled core candidates "
        f"under {report.classifier_version}.",
        file=w,
    )
    if not report.batches:
        print("nothing to emit.", file=w)
        return 0
    n_reused = sum(1 for b in report.batches if b.reused)
    print(
        f"batches: {len(report.batches)} ({len(report.batches) - n_reused} "
        f"new, {n_reused} printed again from an earlier emit).",
        file=w,
    )
    if report.left:
        from aelfrice.core_gate import SELF_CHECK_MIN_BATCHES  # noqa: PLC0415

        print(
            f"not batched here: {report.left} candidates (--limit). Each "
            "emit is its own run for the self-check, which needs at least "
            f"{SELF_CHECK_MIN_BATCHES} accepted batches in a run; to keep "
            f"the self-check, use a --limit of at least "
            f"{SELF_CHECK_MIN_BATCHES} and accept all batches of one emit "
            "before emitting again.",
            file=w,
        )
    _print_core_gate_batches(report.batches, paths, w)
    return 0


def _cmd_doctor_core_gate(args: argparse.Namespace, out: object) -> int:
    """`aelf doctor core-gate [--emit [--limit N] [--out DIR]] [--json]` (#1638).

    Without `--emit`, prints how many unlocked core candidates have a core
    admission gate label under the current classifier version. It writes
    no batch or label. It opens the store as the other doctor passes do,
    not through `open_store_for_read()`, which is reserved for the
    commands the #1416 ruling names.

    With `--emit`, batches the backlog (`doctor.emit_core_gate_batches`)
    and prints, for each batch, its id, the full classifier prompt (or the
    file under `--out` that holds it), and the `aelf core-gate accept`
    command that takes the model's reply. The batch rows are the only
    writes. A batch from an earlier emit that isn't accepted yet is
    printed again instead of batching its beliefs twice.

    With `--rerun <batch-id>`, re-runs one accepted doctor or session-end
    batch (`doctor.rerun_core_gate_batch`) and prints the fresh batch the
    same way. Exits 1 when the re-run is refused, and 2 when `--rerun` is
    combined with `--emit` or `--limit`.
    """
    w = cast("Any", out)
    emit = bool(getattr(args, "emit", False))
    limit: int | None = getattr(args, "core_gate_limit", None)
    out_dir_arg: str | None = getattr(args, "core_gate_out", None)
    use_json = bool(getattr(args, "json_output", False))
    rerun: str | None = getattr(args, "core_gate_rerun", None)
    if rerun is not None:
        if emit or limit is not None:
            print(
                "doctor core-gate: --rerun can't be combined with --emit "
                "or --limit.",
                file=sys.stderr,
            )
            return 2
        return _cmd_doctor_core_gate_rerun(rerun, out_dir_arg, use_json, w)
    if not emit:
        if limit is not None or out_dir_arg is not None:
            print(
                "doctor core-gate: --limit applies only with --emit, and "
                "--out only with --emit or --rerun.",
                file=sys.stderr,
            )
            return 2
        store = _open_store()
        try:
            coverage = _core_gate_coverage(store, default_core_rule)
            spend = _core_gate_spend_status(store) if not use_json else None
        finally:
            store.close()
        if use_json:
            print(json.dumps(coverage.as_dict()), file=w)
        else:
            lines = _format_core_gate_coverage(coverage)
            if spend is not None:
                lines.extend(_format_core_gate_spend(spend))
            print("\n".join(lines), file=w)
        return 0
    return _cmd_doctor_core_gate_emit(limit, out_dir_arg, use_json, w)


def _make_core_gate_out_dir(out_dir_arg: str | None) -> tuple[bool, Path | None]:
    """Create `--out DIR` if given. Returns (ok, dir); not ok after an
    error printed on stderr."""
    if out_dir_arg is None:
        return True, None
    out_dir = Path(out_dir_arg)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"doctor core-gate: cannot create {out_dir}: {exc}", file=sys.stderr)
        return False, None
    return True, out_dir


def _cmd_doctor_core_gate_rerun(
    batch_id: str, out_dir_arg: str | None, use_json: bool, w: Any,
) -> int:
    """`aelf doctor core-gate --rerun <batch-id> [--out DIR] [--json]` (#1638)."""
    from aelfrice.core_gate import (  # noqa: PLC0415
        CLASSIFIER_UNAVAILABLE,
        CLASSIFIER_VERSION,
    )

    # Before `--out` is created, so a refusal writes nothing (#1719).
    if CLASSIFIER_VERSION is None:
        print(f"doctor core-gate: {CLASSIFIER_UNAVAILABLE}.", file=sys.stderr)
        return 1
    ok, out_dir = _make_core_gate_out_dir(out_dir_arg)
    if not ok:
        return 1
    store = _open_store()
    try:
        report = _rerun_core_gate_batch(
            store, default_core_rule, batch_id,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
    except _CoreGateRerunRefused as exc:
        print(
            f"doctor core-gate: re-run refused, nothing written: {exc}.",
            file=sys.stderr,
        )
        return 1
    finally:
        store.close()
    batches = [report.batch] if report.batch is not None else []
    paths = _write_core_gate_prompts(batches, out_dir)
    if paths is None:
        return 1
    if use_json:
        print(json.dumps({
            "classifier_version": report.classifier_version,
            "rerun_of": report.rerun_of,
            "labels_dropped": report.labels_dropped,
            "kept": report.kept,
            "reopened": report.reopened,
            "new_run": report.new_run,
            "batches": [_core_gate_batch_json(b, paths) for b in batches],
        }), file=w)
        return 0
    print(
        f"core-gate re-run of batch {report.rerun_of}: dropped "
        f"{report.labels_dropped} labels; {report.kept} of its beliefs are "
        "still in core and unchanged.",
        file=w,
    )
    if report.batch is None:
        print("nothing to emit.", file=w)
        return 0
    print(
        "Until this batch is accepted, these beliefs have no label and "
        "follow today's core rule, including the ones labeled C before.",
        file=w,
    )
    if report.new_run:
        from aelfrice.core_gate import SELF_CHECK_MIN_BATCHES  # noqa: PLC0415

        print(
            "The re-run batch was a session-end batch, so a new doctor "
            "batch holds the beliefs still in core. It starts an emit run "
            "of its own, and the self-check, which needs at least "
            f"{SELF_CHECK_MIN_BATCHES} accepted batches in a run, doesn't "
            "cover it.",
            file=w,
        )
    elif report.reopened:
        print(
            "The batch is reopened under its own id. It stays in the "
            "original emit run, so the self-check compares it with the "
            "same batches.",
            file=w,
        )
    else:
        print(
            "A new batch holds the beliefs still in core. It holds fewer "
            "beliefs than the batch it re-runs, so the self-check leaves "
            "it out.",
            file=w,
        )
    _print_core_gate_batches(batches, paths, w)
    return 0


def _write_core_gate_prompts(
    batches: "list[_CoreGateEmitBatch]", out_dir: Path | None,
) -> dict[str, Path] | None:
    """Write each batch's prompt to `out_dir/core-gate-<id>.txt` (#1638).

    Returns the paths by batch id, `{}` when `out_dir` is None, or None
    after reporting a write error on stderr.
    """
    paths: dict[str, Path] = {}
    if out_dir is None:
        return paths
    for batch in batches:
        path = out_dir / f"core-gate-{batch.batch_id}.txt"
        try:
            path.write_text(batch.prompt, encoding="utf-8")
        except OSError as exc:
            print(
                f"doctor core-gate: cannot write {path}: {exc}. The "
                "batches are recorded; run `aelf doctor core-gate --emit` "
                "to print them again.",
                file=sys.stderr,
            )
            return None
        paths[batch.batch_id] = path
    return paths


def _core_gate_batch_json(
    b: "_CoreGateEmitBatch", paths: dict[str, Path],
) -> dict[str, object]:
    """One printed core-gate batch as a JSON object (#1638)."""
    return {
        "batch_id": b.batch_id,
        "size": b.size,
        "created_at": b.created_at,
        "reused": b.reused,
        "accept_command": f"aelf core-gate accept {b.batch_id}",
        **(
            {"prompt_file": str(paths[b.batch_id])}
            if b.batch_id in paths else {"prompt": b.prompt}
        ),
    }


def _print_core_gate_batches(
    batches: "list[_CoreGateEmitBatch]", paths: dict[str, Path], w: Any,
) -> None:
    """Print the instructions, then each batch's id, prompt (or prompt
    file), and accept command (#1638)."""
    print(
        "For each batch, run the prompt on your host's smallest model, then "
        "pipe the model's reply, unchanged, to the accept command.",
        file=w,
    )
    for k, batch in enumerate(batches, start=1):
        origin = (
            f"from the emit at {batch.created_at}, not accepted yet"
            if batch.reused else "new"
        )
        print("", file=w)
        print(
            f"batch {k} of {len(batches)}: {batch.batch_id} "
            f"({batch.size} snippets, {origin})",
            file=w,
        )
        if batch.batch_id in paths:
            print(f"prompt: {paths[batch.batch_id]}", file=w)
        else:
            print("----- prompt -----", file=w)
            print(batch.prompt, end="", file=w)
            print("----- end of prompt -----", file=w)
        print(f"accept: aelf core-gate accept {batch.batch_id}", file=w)


def _cmd_doctor_gc_filesystem_corroboration(
    args: argparse.Namespace, out: object
) -> int:
    """Remove corroboration rows that filesystem ingest wrote before
    #1615 stopped it (issue #1669).

    Default is dry-run: it reports the rows and the beliefs that would
    leave `aelf core`. With `--apply`, it deletes the rows. Bypasses the
    hooks/graph checks.
    """
    from aelfrice.core_gate import (  # noqa: PLC0415
        CLASSIFIER_UNAVAILABLE,
        CLASSIFIER_VERSION,
    )

    # Before the store is opened, because opening one writes (#1719). The
    # library call checks again for callers other than this command.
    if CLASSIFIER_VERSION is None:
        print(
            f"doctor --gc-filesystem-corroboration: {CLASSIFIER_UNAVAILABLE}.",
            file=sys.stderr,
        )
        return 1
    apply = bool(getattr(args, "apply", False))
    store = _open_store()
    try:
        report = _gc_filesystem_corroboration(
            store, qualifies=default_core_rule, dry_run=not apply,
        )
    finally:
        store.close()
    print(_format_fs_corroboration_report(report), file=out)  # type: ignore[arg-type]
    return 0


def _cmd_doctor_promote_retention(
    args: argparse.Namespace, out: object
) -> int:
    """Promote snapshot beliefs to ``fact`` once corroborated enough
    (issue #290 phase-3).

    A snapshot is promoted when corroborated >= 3 times across >= 2
    distinct sessions with no CONTRADICTS edge. See
    docs/design/historical/belief_retention_class.md §4.

    Opt-in by design. Use
    --dry-run to count candidates without mutating; --max N to cap
    promotions per run. Bypasses the hooks/graph checks.
    """
    dry_run = bool(getattr(args, "dry_run", False))
    max_n_raw = getattr(args, "max", None)
    max_n: int | None = int(max_n_raw) if max_n_raw is not None else None

    store = _open_store()
    try:
        report = _promote_retention(store, dry_run=dry_run, max_n=max_n)
    finally:
        store.close()
    print(_format_promotion_report(report), file=out)  # type: ignore[arg-type]
    return 0


def _cmd_doctor_prune_noise(
    args: argparse.Namespace, out: object
) -> int:
    """Soft-delete active beliefs the current ingest filters would reject.

    #1029 backfill GC. The forward filters (`is_transcript_noise` and the
    classifier's `persist` gate) were tightened over #1025/#1027/#785 etc.,
    but only block *new* ingestion — historical noise (harness tags, shell/
    ack scaffolding, conversational questions) lingers in the store. This
    pass re-applies those filters to existing beliefs and soft-deletes the
    matches.

    #1081 adds `is_stranded_capture_noise`: orphan section headers
    ("Recommendation:") and shell-output echoes ("$ …"). These are handled
    on the ingest path by the sub-floor detector (which can demote an
    inline header to edge anchor_text), so they never entered
    `is_transcript_noise`; but a *stored* belief with that shape is a
    stranded standalone row, so the GC treats it as noise here.

    Safety scoping: only `agent_inferred`, non-locked, currently-active
    beliefs are eligible — user-sourced and locked beliefs are never
    touched even if they superficially match. Soft-delete sets `valid_to`
    (reversible; the row, edges, and corroboration evidence are preserved),
    so this is index/recall hygiene, not destruction.

    Dry-run by default (count + sample). `--apply` performs the
    soft-delete; `--max N` caps the number removed per run. Bypasses the
    hooks/graph checks.

    #2019: each retired belief gets one `feedback_history` row at valence
    0.0 under `FEEDBACK_SOURCE_PRUNE_NOISE_RETIRE`, in the same
    transaction as its retirement. The dry run writes nothing.
    """
    from aelfrice.classification_core import classify_sentence
    from aelfrice.derivation import decision_text
    from aelfrice.models import FEEDBACK_SOURCE_PRUNE_NOISE_RETIRE
    from aelfrice.noise_filter import (
        is_stranded_capture_noise,
        is_transcript_noise,
    )

    apply = bool(getattr(args, "apply", False))
    max_n_raw = getattr(args, "max", None)
    max_n: int | None = int(max_n_raw) if max_n_raw is not None else None

    def _is_noise_now(content: str) -> bool:
        if is_transcript_noise(content) or is_stranded_capture_noise(content):
            return True
        return not classify_sentence(content, ORIGIN_AGENT_INFERRED).persist

    store = _open_store()
    try:
        candidates = [
            b
            for b in store.list_active_beliefs()
            if b.origin == ORIGIN_AGENT_INFERRED
            and b.lock_level == LOCK_NONE
            and _is_noise_now(decision_text(b.id, b.content))
        ]
        total = len(candidates)
        selected = candidates[:max_n] if max_n is not None else candidates
        capped_note = (
            f" (capped to {len(selected)} via --max)"
            if max_n is not None and total > len(selected)
            else ""
        )
        print(
            f"prune-noise: {total} active agent_inferred non-locked "
            f"belief(s) match the current ingest filters{capped_note}.",
            file=out,  # type: ignore[arg-type]
        )
        for b in selected[:15]:
            print(f"  [{b.content.strip()[:72]}]", file=out)  # type: ignore[arg-type]
        if total > 15:
            print(f"  … and {total - 15} more.", file=out)  # type: ignore[arg-type]

        if not apply:
            print(
                "dry-run: re-run with --apply to soft-delete "
                "(reversible — sets valid_to).",
                file=out,  # type: ignore[arg-type]
            )
            return 0

        # #2019: one transaction per belief, holding the retirement and
        # its feedback row, so a failure leaves neither.
        pruned = 0
        for b in selected:
            if store.retire_belief_with_feedback(
                b.id, FEEDBACK_SOURCE_PRUNE_NOISE_RETIRE,
            ):
                pruned += 1
        print(
            f"soft-deleted {pruned} belief(s). Reversible via valid_to; "
            f"run `aelf doctor graph` to confirm store health.",
            file=out,  # type: ignore[arg-type]
        )
        return 0
    finally:
        store.close()


def _cmd_doctor_backfill_ingest(args: argparse.Namespace, out: object) -> int:
    """Backfill the canonical `turns.jsonl` into beliefs (#1011).

    The companion action to the `ingest_gap` audit check (#1034): when
    turns were logged but never ingested (a session that ended without
    compaction before the #1011 Stop-cadence flush existed, or env-
    disabled flushing), fold the backlog in now. Idempotent — `ingest_jsonl`
    dedupes per `(source_label, sentence)`, and we use the same default
    `transcript` label the Stop/PreCompact flush uses, so re-running
    captures only statements not already in the store. The live
    `turns.jsonl` is not rotated; the rebuilder/UPS recent-turns window is
    untouched.
    """
    from aelfrice.ingest import ingest_jsonl

    _ = args
    turns_path = db_path().parent / "transcripts" / "turns.jsonl"
    if not turns_path.is_file():
        print(
            f"backfill-ingest: no transcript log at {turns_path}",
            file=out,  # type: ignore[arg-type]
        )
        return 0
    store = _open_store()
    try:
        result = ingest_jsonl(store, turns_path, source_label="transcript")
    finally:
        store.close()
    print(
        f"backfill-ingest: read {result.lines_read} line(s), "
        f"ingested {result.turns_ingested} turn(s) -> "
        f"{result.beliefs_inserted} new belief(s), "
        f"{result.edges_inserted} new edge(s) "
        f"({result.skipped_lines} skipped). Idempotent; re-run is a no-op.",
        file=out,  # type: ignore[arg-type]
    )
    return 0


def _cmd_doctor_prune_dormant(
    args: argparse.Namespace, out: object
) -> int:
    """Identify per-project DBs idle for >= --idle-days (default 30)
    and optionally delete them after explicit per-DB confirmation (#594).

    Default action is dry-run: scan + list. With ``--apply``, the
    user is prompted ``[y/N]`` per DB; only ``y``/``Y`` deletes the
    file. Anything else preserves the DB and proceeds to the next
    one. Bypasses the hooks/graph checks; never opens the canonical
    store.

    Honours ``--idle-days N`` (override default), ``--projects-dir``
    (override scan root, primarily for tests).
    """
    idle_days_raw = getattr(args, "idle_days", None)
    idle_days = (
        int(idle_days_raw) if idle_days_raw is not None
        else DORMANT_IDLE_DAYS_DEFAULT
    )
    if idle_days < 0:
        print(
            f"aelf doctor --prune-dormant: --idle-days must be >= 0 (got {idle_days})",
            file=sys.stderr,
        )
        return 2

    projects_dir_raw = getattr(args, "projects_dir", None)
    projects_dir = Path(projects_dir_raw) if projects_dir_raw else None

    apply = bool(getattr(args, "apply", False))

    dormant = _check_dormant_dbs(
        projects_dir=projects_dir, idle_days=idle_days,
    )
    if not dormant:
        print(
            f"no per-project DBs idle for >= {idle_days} days.",
            file=out,  # type: ignore[arg-type]
        )
        return 0

    total_bytes = sum(d.size_bytes for d in dormant)
    total_beliefs = sum(d.row_count for d in dormant)
    print(
        f"found {len(dormant)} dormant per-project DB(s) "
        f"(idle >= {idle_days}d, {total_beliefs:,} beliefs, "
        f"{total_bytes / 1024:.1f} KiB total):",
        file=out,  # type: ignore[arg-type]
    )
    for entry in dormant:
        print(_format_dormant_entry(entry), file=out)  # type: ignore[arg-type]

    if not apply:
        print(
            "",
            file=out,  # type: ignore[arg-type]
        )
        print(
            "dry-run only. re-run with `--apply` to be prompted [y/N] per DB.",
            file=out,  # type: ignore[arg-type]
        )
        return 0

    deleted = 0
    skipped = 0
    for entry in dormant:
        prompt = f"delete {entry.path}? [y/N] "
        try:
            answer = input(prompt).strip().lower()
        except EOFError:
            answer = ""
        if answer in ("y", "yes"):
            try:
                entry.path.unlink()
                deleted += 1
                print(f"  deleted {entry.path}", file=out)  # type: ignore[arg-type]
            except OSError as exc:
                print(
                    f"  ERROR deleting {entry.path}: {exc}",
                    file=sys.stderr,
                )
                skipped += 1
        else:
            skipped += 1
            print(f"  kept {entry.path}", file=out)  # type: ignore[arg-type]

    print("", file=out)  # type: ignore[arg-type]
    print(
        f"prune complete: {deleted} deleted, {skipped} kept.",
        file=out,  # type: ignore[arg-type]
    )
    return 0


def _format_dormant_entry(entry: DormantDB) -> str:
    """One-line summary of a dormant DB for the prune listing."""
    return (
        f"  {entry.path} "
        f"({entry.row_count:,} beliefs, "
        f"{entry.size_bytes / 1024:.1f} KiB, "
        f"idle {entry.idle_days}d)"
    )


def _print_doctor_store_check(out: object) -> None:
    """Surface the 'is this store populated?' check (issue #116).

    Doctor's settings linter says nothing about the actual belief
    graph, so the user can have all-green hooks and zero beliefs and
    not know it. Printed even on a clean settings run; never affects
    exit status (broken settings are the only exit-1 trigger).

    The store is resolved once, so the count, the path and the rule
    describe the same store even if a marker changes mid-check (#1843).
    """
    try:
        selection = resolve_store()
        store = open_store_for_read(selection)
    except StoreNotFound as exc:
        print("", file=out)  # type: ignore[arg-type]
        print(f"store: {exc}", file=out)  # type: ignore[arg-type]
        print(
            f"store rule: {selection.describe()}",
            file=out,  # type: ignore[arg-type]
        )
        _print_doctor_session_ring(out)
        return
    except ReadOnlyStoreUnavailable:
        raise
    except Exception:  # pragma: no cover - defensive
        return
    try:
        n = store.count_beliefs()
        # #1314: read the expiry state on the same handle. Opening the
        # store is what ran the sweep, so `expiring` is post-sweep by
        # construction and never lists something already gone.
        horizon = datetime.now(timezone.utc) + timedelta(
            days=LOCK_EXPIRY_WARN_DAYS,
        )
        expiring = store.list_expiring_locks(before=horizon.isoformat())
        last_sweep = store.last_lock_sweep()
    finally:
        try:
            store.close()
        except Exception as exc:  # pragma: no cover - defensive
            _debug_log("status store close failed: %s", exc)
    print("", file=out)  # type: ignore[arg-type]
    if n == 0:
        print(
            "store: 0 beliefs (empty — run `aelf onboard <path>` to "
            "populate, or check whether retrieval/ingest hooks are "
            "actually firing)",
            file=out,  # type: ignore[arg-type]
        )
    else:
        print(
            f"store: {n} belief(s) at {selection.path}",
            file=out,  # type: ignore[arg-type]
        )
    # #1796: the rule that chose the store, and the marker file if one did.
    print(
        f"store rule: {selection.describe()}",
        file=out,  # type: ignore[arg-type]
    )
    _print_doctor_lock_expiry(expiring, last_sweep, out)
    _print_doctor_session_ring(out)


def _print_doctor_lock_expiry(
    expiring: "list[Any]",
    last_sweep: "tuple[str, int] | None",
    out: object,
) -> None:
    """Report locks about to expire, and the last sweep that fired.

    The failure mode of time-boxed locks (#1314) is a lock silently
    vanishing at the moment it mattered — the user asked for seven days,
    got seven days, and has no idea day eight arrived. Both halves
    matter and neither substitutes for the other: the forward warning is
    the chance to extend before it goes, and the backward count is the
    only place an expiry that already happened is visible at all.

    Informational. Never affects exit status: a lock reaching the end of
    a window the user chose is the mechanism working.
    """
    from aelfrice.lock_expiry import format_remaining

    now = datetime.now(timezone.utc)
    if expiring:
        print(  # type: ignore[arg-type]
            f"locks: {len(expiring)} expiring within "
            f"{LOCK_EXPIRY_WARN_DAYS} days "
            f"(`aelf lock \"<text>\" --for <window>` to extend)",
            file=out,
        )
        for b in expiring[:LOCK_EXPIRY_WARN_MAX_LISTED]:
            remaining = format_remaining(b.lock_expires_at, now=now)
            preview = b.content if len(b.content) <= 60 else b.content[:57] + "..."
            print(f"  {b.id} [{remaining}]: {preview}", file=out)  # type: ignore[arg-type]
        if len(expiring) > LOCK_EXPIRY_WARN_MAX_LISTED:
            more = len(expiring) - LOCK_EXPIRY_WARN_MAX_LISTED
            print(f"  (+{more} more — `aelf locked`)", file=out)  # type: ignore[arg-type]
    if last_sweep is not None:
        at, count = last_sweep
        print(  # type: ignore[arg-type]
            f"locks: {count} expired and unlocked at {at} "
            "(still stored, and searchable — only the unconditional "
            "injection stopped)",
            file=out,
        )


def _print_doctor_session_ring(out: object) -> None:
    """Surface the #740 injection-dedup ring state (one line).

    Reports current ring size, cap, and lifetime eviction count.
    Silent when the sentinel file is absent (no session has fired
    UPS yet on this repo). Never affects exit status.
    """
    try:
        from aelfrice.session_ring import read_ring_file  # noqa: PLC0415

        data = read_ring_file()
    except Exception:  # pragma: no cover - defensive
        return
    if not data:
        return
    ring = data.get("ring") if isinstance(data.get("ring"), list) else []
    ring_max = data.get("ring_max")
    evicted = data.get("evicted_total")
    print(
        f"injection ring: {len(ring)}/{ring_max} ids "
        f"(evicted {evicted} this session)",
        file=out,  # type: ignore[arg-type]
    )


def _cmd_sweep_feedback(args: argparse.Namespace, out: object) -> int:
    """Audit the deferred-feedback queue (#191, audit-only since #1162).

    Reports how many rows would have received `+epsilon` under the
    pre-#1162 sweeper and what that would have totalled, and mutates
    nothing — no alpha, no feedback_history, no queue status. Because
    it consumes nothing the numbers are repeatable rather than
    draining to zero on the first run.

    `--gc` is the one destructive action here and it is never implicit:
    it deletes the banked `status='enqueued'` rows the audit just
    reported on — exactly those, so the report cannot describe less
    than the deletion — and prints the count. Rows past `--limit` are
    left alone and called out separately.

    Exits 0 unless `--strict` is passed and an exception escapes.
    Without `--strict`, errors are logged to stderr and the command
    exits 0 so the subcommand is safe to wire into cron.
    """
    from aelfrice.deferred_feedback import (
        resolve_epsilon,
        resolve_grace_seconds,
        sweep_deferred_feedback,
    )

    grace = (
        int(args.grace_seconds)
        if args.grace_seconds is not None
        else resolve_grace_seconds()
    )
    eps = (
        float(args.epsilon)
        if args.epsilon is not None
        else resolve_epsilon()
    )
    limit = int(args.limit) if args.limit is not None else 10_000

    store = (
        _open_store()
        if getattr(args, "gc", False)
        else _open_store_for_report("sweep-feedback")
    )
    purged: int | None = None
    try:
        result = sweep_deferred_feedback(
            store,
            grace_seconds=grace,
            epsilon=eps,
            limit=limit,
        )
        # After the audit, and scoped to exactly the rows it classified.
        # Deleting every enqueued row instead would give the destructive
        # verb wider scope than the report justifying it: on a six-figure
        # queue the audit describes the first `limit` rows and the purge
        # would remove all of them.
        if getattr(args, "gc", False):
            purged = store.purge_enqueued_deferred_feedback(
                result.audited_row_ids
            )
    except Exception as exc:  # noqa: BLE001 - cron-safe by default
        print(f"aelf sweep-feedback: {exc}", file=sys.stderr)
        if getattr(args, "strict", False):
            return 1
        return 0
    finally:
        try:
            store.close()
        except Exception as exc:  # pragma: no cover
            _debug_log("sweep-feedback store close failed: %s", exc)

    print(
        f"sweep-feedback (audit-only, no alpha changed): "
        f"would_apply={result.would_apply} "
        f"would_cancel={result.would_cancel} "
        f"would_skip_no_belief={result.would_skip_no_belief} "
        f"would_skip_locked={result.would_skip_locked} "
        f"would_skip_foreign={result.would_skip_foreign} "
        f"pending_in_grace={result.pending_unmet_grace} "
        f"pending_beyond_limit={result.pending_beyond_limit} "
        f"alpha_withheld={result.alpha_withheld:.4f} "
        f"epsilon={result.epsilon_used} "
        f"grace_seconds={result.grace_seconds_used}",
        file=out,  # type: ignore[arg-type]
    )
    if purged is not None:
        print(
            f"sweep-feedback: --gc deleted {purged} banked enqueued row(s)",
            file=out,  # type: ignore[arg-type]
        )
    if result.pending_beyond_limit:
        print(
            f"sweep-feedback: {result.pending_beyond_limit} eligible row(s) "
            f"past --limit ({limit}) were neither reported on above nor "
            "collected; re-run, or raise --limit to widen both together",
            file=out,  # type: ignore[arg-type]
        )
    return 0


def _cmd_clamp_ghosts(args: argparse.Namespace, out: object) -> int:
    """Clamp α on belief rows with α inflation and no audit trail.

    Dry-run by default; pass ``--apply`` to mutate. See
    ``aelfrice/clamp_ghosts.py`` for the structural definition of a
    ghost-α row and the reversibility scheme.
    """
    from aelfrice.clamp_ghosts import clamp_ghost_alphas

    store = _open_store()
    try:
        try:
            result = clamp_ghost_alphas(
                store,
                threshold_alpha=float(args.threshold),
                target_alpha=float(args.target),
                dry_run=not bool(args.apply),
                limit=(int(args.limit) if args.limit is not None else None),
                created_before=args.created_before,
            )
        except ValueError as exc:
            print(f"aelf clamp-ghosts: {exc}", file=sys.stderr)
            return 2
    finally:
        try:
            store.close()
        except Exception as exc:  # pragma: no cover
            _debug_log("clamp-ghosts store close failed: %s", exc)

    print(
        f"clamp-ghosts: matched={result.matched} clamped={result.clamped} "
        f"skipped={result.skipped} dry_run={result.dry_run} "
        f"threshold={result.threshold_alpha} target={result.target_alpha}",
        file=out,  # type: ignore[arg-type]
    )
    if result.sample:
        print("\ntop matches:", file=out)  # type: ignore[arg-type]
        for s in result.sample:
            print(
                f"  α={s['prior_alpha']:6.2f}  {s['id']}  {s['preview']!r}",
                file=out,  # type: ignore[arg-type]
            )
    if result.dry_run and result.matched > 0:
        print(
            "\nrun with --apply to actually clamp.",
            file=out,  # type: ignore[arg-type]
        )
    return 0


def _cmd_session_delta(args: argparse.Namespace, out: object) -> int:
    """Compute per-session telemetry and append one v=1 row.

    Called by the SessionEnd hook. Exits 0 on every code path — a hook
    failure must never surface to the user as a broken shell session.
    A missing or empty --id is a warning-only no-op (stderr, exit 0).
    """
    from aelfrice.telemetry import DEFAULT_TELEMETRY_PATH, emit_session_delta
    from pathlib import Path as _Path

    session_id: str = args.session_id or ""
    telemetry_path: _Path | None = (
        _Path(args.telemetry_path) if args.telemetry_path else DEFAULT_TELEMETRY_PATH
    )
    if not session_id:
        emit_session_delta(session_id, store=None, path=telemetry_path)
        return 0
    store = _open_store_for_report("session-delta")
    try:
        emit_session_delta(session_id, store=store, path=telemetry_path)
    finally:
        store.close()
    return 0


def _cmd_tail(args: argparse.Namespace, out: object) -> int:
    """Live-tail the per-turn hook audit log (#321).

    Reads `<git-common-dir>/aelfrice/hook_audit.jsonl` (the per-turn
    record store written by UserPromptSubmit and SessionStart on every
    fire that produces an injection block) and emits a pretty-printed
    stream. By default follows for new records; `--no-follow` reads the
    current contents once and exits.
    """
    from aelfrice.hook_tail import parse_filter, parse_since, tail_audit

    filters: list[tuple[str, str]] = []
    raw_filters: list[str] | None = getattr(args, "filter", None)
    if raw_filters:
        for spec in raw_filters:
            try:
                filters.append(parse_filter(spec))
            except ValueError as exc:
                print(f"aelf tail: {exc}", file=sys.stderr)
                return 2
    since = None
    raw_since: str | None = getattr(args, "since", None)
    if raw_since:
        try:
            since = parse_since(raw_since)
        except ValueError as exc:
            print(f"aelf tail: {exc}", file=sys.stderr)
            return 2
    follow = not bool(getattr(args, "no_follow", False))
    include_blob = not bool(getattr(args, "no_blob", False))
    return tail_audit(
        filters=filters,
        since=since,
        include_blob=include_blob,
        follow=follow,
        out=out,  # type: ignore[arg-type]
    )


def _cmd_scan_derivation(args: argparse.Namespace, out: object) -> int:
    """N-gram Jaccard similarity gate against a reference document (#681).

    Reads each PATH (or stdin when '-' is given), computes N-gram
    Jaccard similarity against the reference file, and prints a
    one-line result per input.

    Exit codes:
      0  all inputs are below the threshold (clean)
      1  at least one input exceeded the threshold (matched)
      2  the reference file is unreadable

    Designed to drop into a git pre-commit / pre-push hook.
    """
    from pathlib import Path as _Path

    from aelfrice.noise_filter import similarity_to_reference

    reference_raw: str | None = getattr(args, "reference", None)
    threshold: float = float(getattr(args, "threshold", 0.6))
    n: int = int(getattr(args, "n", 3))
    paths: list[str] = list(getattr(args, "paths", []) or [])

    if not reference_raw:
        print("aelf scan-derivation: --reference is required", file=sys.stderr)
        return 2
    reference = _Path(reference_raw)
    if not reference.is_file():
        print(
            f"aelf scan-derivation: reference not found or unreadable: {reference}",
            file=sys.stderr,
        )
        return 2

    # Pre-check that we can read the reference (exit 2 on failure).
    try:
        reference.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        print(
            f"aelf scan-derivation: cannot read reference {reference}: {exc}",
            file=sys.stderr,
        )
        return 2

    any_matched = False

    def _check_text(label: str, text: str) -> None:
        nonlocal any_matched
        over, score, excerpt = similarity_to_reference(
            text, reference, n=n, threshold=threshold
        )
        if over:
            any_matched = True
            snippet = excerpt or text[:120]
            print(
                f"MATCH [{score:.3f}] {label}: {snippet!r}",
                file=out,  # type: ignore[arg-type]
            )
        else:
            print(
                f"clean [{score:.3f}] {label}",
                file=out,  # type: ignore[arg-type]
            )

    if not paths:
        # No paths: read stdin as a single blob.
        text = sys.stdin.read()
        _check_text("<stdin>", text)
    else:
        for p in paths:
            if p == "-":
                text = sys.stdin.read()
                _check_text("<stdin>", text)
            else:
                try:
                    text = _Path(p).read_text(encoding="utf-8", errors="replace")
                except OSError as exc:
                    print(
                        f"aelf scan-derivation: cannot read {p}: {exc}",
                        file=sys.stderr,
                    )
                    any_matched = True  # treat unreadable inputs as failures
                    continue
                _check_text(p, text)

    return 1 if any_matched else 0


def _cmd_cadence_score(args: argparse.Namespace, out: object) -> int:
    """Score the cadence shadow log (#875).

    Reads ``<project>/.git/aelfrice/cadence_shadow/*.jsonl`` and emits
    aggregate per-policy fire-rate + 2x2 P1 vs P2 agreement matrix.
    Defaults to a human-readable report; ``--json`` emits a single
    JSON object on stdout. ``--session`` filters to one session_id.
    ``--project`` overrides the project root (default: cwd).

    Exit codes:
      0  report emitted (even on zero rows)
      2  project path is not a directory
    """
    from pathlib import Path as _Path

    from aelfrice.cadence_score import (
        compute_summary,
        format_report,
        iter_shadow_rows,
        resolve_shadow_dir,
    )

    project_raw: str | None = getattr(args, "project", None)
    project = _Path(project_raw) if project_raw else _Path.cwd()
    if not project.is_dir():
        print(
            f"aelf cadence-score: project path not a directory: {project}",
            file=sys.stderr,
        )
        return 2

    shadow_dir = resolve_shadow_dir(project)
    session_filter: str | None = getattr(args, "session", None) or None
    rows = iter_shadow_rows(shadow_dir)
    summary = compute_summary(rows, session_filter=session_filter)
    as_json = bool(getattr(args, "json", False))
    report = format_report(summary, as_json=as_json)
    print(report, end="", file=out)  # type: ignore[arg-type]
    return 0


def _known_cli_subcommands() -> frozenset[str]:
    """Snapshot of the subcommands the running `aelf` parser knows.

    Re-introspecting the parser keeps doctor honest as new
    subcommands land — the source of truth is `build_parser()`,
    not a hardcoded list. Issue #115 acceptance: a slash file
    naming a subcommand the parser doesn't know is the "stale
    slash file" we want to flag.
    """
    parser = build_parser()
    out: set[str] = set()
    for action in parser._actions:  # pyright: ignore[reportPrivateUsage]
        if isinstance(action, argparse._SubParsersAction):  # pyright: ignore[reportPrivateUsage]
            out.update(action.choices.keys())
    return frozenset(out)


# --- Dispatcher ---------------------------------------------------------


class _SuppressSubparsersFormatter(argparse.HelpFormatter):
    """Hide subparsers registered with help=argparse.SUPPRESS from --help.

    argparse's stock HelpFormatter ignores SUPPRESS on subparser
    pseudo-actions, so they leak through as `==SUPPRESS==` literals. We
    filter them out at format time.
    """

    def _format_action(self, action: argparse.Action) -> str:
        if isinstance(action, argparse._SubParsersAction):  # pyright: ignore[reportPrivateUsage]
            kept = [
                ca for ca in action._choices_actions  # pyright: ignore[reportPrivateUsage]
                if ca.help is not argparse.SUPPRESS
            ]
            action._choices_actions = kept  # pyright: ignore[reportPrivateUsage]
        return super()._format_action(action)


def build_parser(*, show_advanced: bool = False) -> argparse.ArgumentParser:
    """Build the top-level argument parser.

    Parameters
    ----------
    show_advanced:
        When *True* the parser uses the plain :class:`argparse.HelpFormatter`
        so every subcommand (including those registered with
        ``help=argparse.SUPPRESS``) appears in ``--help`` output.  This is
        the behaviour triggered by ``aelf --advanced [--help]``.
        When *False* (the default) :class:`_SuppressSubparsersFormatter` hides
        the suppressed subcommands from ``--help``.
    """
    formatter = (
        argparse.HelpFormatter if show_advanced else _SuppressSubparsersFormatter
    )
    parser = argparse.ArgumentParser(
        prog="aelf",
        description=(
            "Persistent memory for AI agents. Set up once, stays out of "
            "your way. The subcommands below are the everyday surface; "
            "advanced verbs (diagnostics, archive/uninstall, hook entry-"
            "points) are hidden from --help. See docs/user/COMMANDS.md for the "
            "complete reference."
        ),
        formatter_class=formatter,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"aelf {_AELFRICE_VERSION}",
        help="print the installed aelfrice version and exit",
    )
    sub = parser.add_subparsers(
        dest="cmd",
        required=True,
        metavar="<command>",
    )
    _register_onboard_and_backfill_parsers(sub)
    _register_retrieval_parsers(sub)
    _register_wonder_and_rebuild_parsers(sub)
    _register_lock_parsers(sub)
    _register_category_and_core_gate_parsers(sub)
    _register_feed_and_curation_parsers(sub)
    _register_core_and_inspection_parsers(sub)
    _register_mutation_parsers(sub)
    _register_store_maintenance_parsers(sub)
    _register_doctor_parser(sub)
    _register_feedback_maintenance_parsers(sub)
    _register_setup_parser(sub)
    _register_teardown_and_upgrade_parsers(sub)
    _register_eval_parsers(sub)
    _register_export_and_telemetry_parsers(sub)
    return parser


def _register_onboard_and_backfill_parsers(sub: Any) -> None:
    p_onboard = sub.add_parser(
        "onboard",
        help="scan a project and ingest beliefs",
        epilog=(
            "Power users: tune the onboard noise filter via "
            ".aelfrice.toml at the project root. Disable categories, "
            "override the fragment threshold, or add project-specific "
            "exclude_words / exclude_phrases. See docs/user/CONFIG.md for "
            "the schema and worked examples."
        ),
    )
    p_onboard.add_argument(
        "path",
        nargs="?",
        default=None,
        help=(
            "path to a project directory. Required for the default flow "
            "and for --emit-candidates; omitted for --accept-classifications."
        ),
    )
    p_onboard.add_argument(
        "--emit-candidates",
        dest="emit_candidates",
        action="store_true",
        help=(
            "with --yes: extract candidates, persist a PENDING onboard "
            "session, and print {session_id, n_already_present, estimate, "
            "sentences[], pairs[]} as JSON to stdout. Without --yes: print "
            "the labeling estimate and hand out nothing. No network. Used "
            "by /aelf:onboard."
        ),
    )
    p_onboard.add_argument(
        "--check",
        dest="check",
        action="store_true",
        help=(
            "read-only pre-scan: report how many candidates would be "
            "filtered as already-present vs handed to the classifier, "
            "then exit without inserting any beliefs or persisting a "
            "session, with the labeling estimate (beliefs to type, "
            "candidate pairs, subagent calls). No network. Use to decide "
            "whether re-onboard is worth the subagent calls (#761)."
        ),
    )
    p_onboard.add_argument(
        "--accept-classifications",
        dest="accept_classifications",
        action="store_true",
        help=(
            "apply host-supplied classifications to a pending onboard "
            "session. Requires --session-id and --classifications-file. "
            "No network. Used by /aelf:onboard."
        ),
    )
    p_onboard.add_argument(
        "--session-id",
        dest="session_id",
        default=None,
        help="session id returned by --emit-candidates",
    )
    p_onboard.add_argument(
        "--classifications-file",
        dest="classifications_file",
        default=None,
        help=(
            "JSON file with {\"classifications\": [{index, belief_type, "
            "persist}, ...], \"edges\": [{src, dst, kind, reason}, ...]} "
            "(a bare classifications array also works). Use '-' to read "
            "from stdin."
        ),
    )
    p_onboard.add_argument(
        "--yes",
        dest="yes",
        action="store_true",
        help=(
            "with --emit-candidates: confirm the estimate and hand out the "
            "labeling work"
        ),
    )
    p_onboard.add_argument(
        "--force",
        dest="force",
        action="store_true",
        help=(
            "bypass the rejection ledger: re-emit candidates the host "
            "previously classified persist=False so a fresh classification "
            "pass can re-roll them. Has no effect on candidates already "
            "stored as beliefs — those stay filtered. Apply on the "
            "--emit-candidates or --check entry; default is ledger-on (#801)."
        ),
    )
    p_onboard.add_argument(
        "--plan-out",
        dest="plan_out",
        default=None,
        help=(
            "with --check (or --emit-candidates without --yes): write the "
            "computed candidate/pair snapshot JSON to this file while leaving "
            "the store read-only, so --emit-candidates --yes --plan-file "
            "can reuse it without re-scanning (#2090)."
        ),
    )
    p_onboard.add_argument(
        "--plan-file",
        dest="plan_file",
        default=None,
        help=(
            "with --emit-candidates --yes: reuse a plan JSON previously "
            "written by --plan-out instead of re-running the repo scan "
            "when repo_path, --force, and store state still match (#2090)."
        ),
    )
    p_onboard.set_defaults(func=_cmd_onboard)

    # Hidden (#2031, IB-07): random-batch relabeling over unlocked beliefs
    # with second-label verification on disagreements.
    p_backfill = sub.add_parser(
        "backfill",
        help=argparse.SUPPRESS,
        description=(
            "Pick a random batch of active unlocked beliefs, relabel each, "
            "and route disagreements to a second labeler. Locked beliefs are "
            "never relabeled."
        ),
    )
    p_backfill.add_argument(
        "--emit-candidates",
        dest="emit_candidates",
        action="store_true",
        help="emit a random batch of unlocked active beliefs as JSON",
    )
    p_backfill.add_argument(
        "--emit-disagreements",
        dest="emit_disagreements",
        action="store_true",
        help="emit disagreements between stored and new labels as JSON",
    )
    p_backfill.add_argument(
        "--accept-labels",
        dest="accept_labels",
        action="store_true",
        help="apply first-pass and second-pass labels to unlocked beliefs",
    )
    p_backfill.add_argument(
        "--batch",
        type=int,
        default=50,
        help="maximum number of beliefs in the random batch (default 50)",
    )
    p_backfill.add_argument(
        "--seed",
        type=int,
        default=None,
        help="optional RNG seed for batch sampling",
    )
    p_backfill.add_argument(
        "--labels-file",
        dest="labels_file",
        default=None,
        help="JSON file (or '-' for stdin) with first-pass labels",
    )
    p_backfill.add_argument(
        "--second-labels-file",
        dest="second_labels_file",
        default=None,
        help="JSON file (or '-' for stdin) with second-pass labels for disagreements",
    )
    p_backfill.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="emit backfill summary as JSON",
    )
    p_backfill.set_defaults(func=_cmd_backfill)


def _register_retrieval_parsers(sub: Any) -> None:
    p_search = sub.add_parser("search", help="L0 locked + L2.5 entity-index + L1 FTS5 retrieval")
    p_search.add_argument("query", help="keyword query")
    p_search.add_argument(
        "--budget", type=int, default=DEFAULT_TOKEN_BUDGET,
        help="output token budget (default %(default)s)",
    )
    p_search.add_argument(
        "--json", action="store_true", default=False,
        help="emit results as a JSON array",
    )
    p_search.set_defaults(func=_cmd_search)

    p_reason = sub.add_parser(
        "reason",
        help="surface a reasoning chain over the belief graph (#389)",
    )
    p_reason.add_argument("query", help="keyword query for seed selection")
    p_reason.add_argument(
        "--seed-id", action="append", default=[], dest="seed_id",
        help="explicit seed belief id (repeatable; bypasses BM25 seed selection)",
    )
    p_reason.add_argument(
        "--k", type=int, default=3,
        help="BM25 seed fanout when --seed-id not given (default 3)",
    )
    p_reason.add_argument(
        "--depth", type=int, default=2,
        help="max BFS hop depth (default 2)",
    )
    p_reason.add_argument(
        "--budget", type=int, default=10,
        help="total expansion-node budget (default 10)",
    )
    p_reason.add_argument(
        "--fanout", type=int, default=8,
        help="max edges expanded per frontier entry (default 8)",
    )
    p_reason.add_argument(
        "--json", action="store_true",
        help="emit machine-readable JSON instead of indented hop tree",
    )
    p_reason.set_defaults(func=_cmd_reason)

    # `aelf graph` — query-anchored DOT / JSON viewer (#629). Sibling
    # to `aelf reason` (walks the same BFS) but emits a renderable
    # subgraph instead of a textual chain. `--format html` deliberately
    # not implemented — the ratified scope is dot + json only; HTML
    # rendering belongs in a separate proposal with its own gate.
    p_graph = sub.add_parser(
        "graph",
        help=(
            "emit a query-anchored subgraph (DOT or JSON) around a "
            "belief, expanded N hops via BFS"
        ),
        description=(
            "Emit a query-anchored subgraph (DOT or JSON) around a "
            "belief, expanded N hops via BFS.\n"
            "\n"
            "Edge encoding (#629 ratification): color-code only, no "
            "text labels on edges. Color legend:\n"
            "  SUPPORTS          darkgreen\n"
            "  CONTRADICTS       firebrick\n"
            "  CITES             royalblue\n"
            "  RELATES_TO        gray50\n"
            "  DERIVED_FROM      purple\n"
            "  TEMPORAL_NEXT     darkorange\n"
            "  SUPERSEDES        black\n"
            "  RESOLVES          darkviolet\n"
            "  POTENTIALLY_STALE gray70\n"
            "\n"
            "Node encoding: locked => cyan; posterior mean >= 0.75 "
            "=> darkgreen; posterior mean < 0.25 => firebrick; "
            "mid bucket emits no color attribute. Locked nodes also "
            "get penwidth=2 so they pop in B/W contexts."
        ),
    )
    p_graph.add_argument(
        "anchor", nargs="?", default="",
        help=(
            "anchor belief id (or keyword that matches one belief via "
            "BM25); omit when using --seed-id"
        ),
    )
    p_graph.add_argument(
        "--seed-id", action="append", default=[], dest="seed_id",
        help=(
            "explicit anchor belief id (repeatable; overrides the "
            "positional anchor)"
        ),
    )
    p_graph.add_argument(
        "--hops", type=int, default=2,
        help="max BFS hop depth (default 2)",
    )
    p_graph.add_argument(
        "--budget", type=int, default=32,
        help="total BFS expansion-node budget (default 32)",
    )
    p_graph.add_argument(
        "--fanout", type=int, default=8,
        help="max edges expanded per frontier entry (default 8)",
    )
    p_graph.add_argument(
        "--edge-types", default=None, dest="edge_types",
        help=(
            "comma-separated edge-type filter (e.g. "
            "CITES,RELATES_TO,SUPPORTS); applied at the display "
            "layer — edges of other types are dropped, surfaced nodes "
            "remain visible"
        ),
    )
    p_graph.add_argument(
        "--format", choices=("dot", "json"), default="dot",
        help=(
            "output format: 'dot' (Graphviz, pipe to dot -Tsvg; "
            "default) or 'json' (renderer-agnostic {nodes,edges})"
        ),
    )
    p_graph.add_argument(
        "--preview-chars", type=int, default=80, dest="preview_chars",
        help=(
            "max chars of belief content shown as node label "
            "(default 80; 0 emits empty labels)"
        ),
    )
    p_graph.add_argument(
        "--out", default="-",
        help="output path (default '-' for stdout)",
    )
    p_graph.set_defaults(func=_cmd_graph)


def _register_wonder_and_rebuild_parsers(sub: Any) -> None:
    p_wonder = sub.add_parser(
        "wonder",
        help="list related beliefs / phantom beliefs (#389)",
        description=(
            "Modes (#645):\n"
            "  no-arg: beliefs related to a seed, from a BFS "
            "expansion around it. Merges nothing.\n"
            "  QUERY (positional) — axes-spawn-ingest research flow "
            "(gap analysis + research axes JSON for skill-layer dispatch).\n"
            "  --gc — soft-delete stale speculative beliefs.\n"
            "  --emit-phantoms — graph-walk candidates serialised as "
            "Phantom JSON for offline review.\n"
            "  --persist — graph-walk candidates persisted to the store "
            "via wonder_ingest.\n"
            "  --axes QUERY — deprecated alias for the positional QUERY."
        ),
    )
    p_wonder.add_argument(
        "query", nargs="?", default=None,
        help=(
            "research query (#645): when provided, runs the axes-spawn-"
            "ingest flow instead of graph-walk. Equivalent to --axes "
            "QUERY but ergonomic. With no query, graph-walk runs."
        ),
    )
    p_wonder.add_argument(
        "--seed", default=None,
        help=(
            "explicit seed belief id (default: the non-locked belief with"
            " the most outgoing edges, not counting RESOLVES)"
        ),
    )
    p_wonder.add_argument(
        "--top", type=int, default=10,
        help="number of related beliefs to list (default 10)",
    )
    p_wonder.add_argument(
        "--emit-phantoms", action="store_true", dest="emit_phantoms",
        help=(
            "emit candidates as Phantom JSON objects to stdout "
            "(integration with store deferred to v2.x #229 lane)"
        ),
    )
    p_wonder.add_argument(
        "--json", action="store_true",
        help="emit machine-readable JSON instead of human-readable rows",
    )
    p_wonder.add_argument(
        "--axes", metavar="QUERY", default=None,
        help=(
            "axes mode (#551): emit gap analysis + research axes JSON "
            "for research-agent dispatch. Skips graph-walk; consumed by "
            "the skill layer to fan out parallel research agents."
        ),
    )
    p_wonder.add_argument(
        "--axes-budget", type=int, default=24, dest="axes_budget",
        help="--axes mode: max candidates pulled from retrieve() (default 24)",
    )
    p_wonder.add_argument(
        "--axes-depth", type=int, default=2, dest="axes_depth",
        help="--axes mode: BFS expansion depth, 0 disables BFS (default 2)",
    )
    p_wonder.add_argument(
        "--axes-agents", type=int, default=4, dest="axes_agents",
        help="--axes mode: agent_count hint for the skill layer (default 4)",
    )
    p_wonder.add_argument(
        "--persist", action="store_true", dest="persist",
        help=(
            "after building phantom candidates, persist them to the store "
            "via wonder_ingest and print the insert summary "
            "(inserted/skipped/edges_created). "
            "Mutually exclusive with --emit-phantoms and --axes."
        ),
    )
    p_wonder.add_argument(
        "--persist-docs", metavar="FILE", default=None, dest="persist_docs",
        help=(
            "skill-layer integration (#552): read subagent research "
            "documents from a JSONL FILE (one row per axis: "
            "{axis_name, content, anchor_ids}), convert to Phantoms, "
            "and persist via wonder_ingest. Used by the "
            "/aelf:wonder --axes flow after the host has collected "
            "subagent responses. Skips graph-walk; ignores --seed / "
            "--top. Mutually exclusive with --persist, --emit-phantoms, "
            "--axes."
        ),
    )
    # gc mode (#549): soft-delete stale speculative beliefs. Promoted from
    # a nested sub-subcommand to a flag in #645 so a positional QUERY can
    # be added to `aelf wonder` without colliding with `wonder gc`.
    p_wonder.add_argument(
        "--gc", action="store_true", dest="gc",
        help=(
            "soft-delete stale speculative beliefs (wonder GC). "
            "Use --gc-dry-run to preview candidates; --gc-ttl-days to "
            "override the 14-day age threshold. Each retired phantom gets "
            "one feedback_history row of valence 0 under wonder_gc:retire "
            "(#2019)."
        ),
    )
    p_wonder.add_argument(
        "--gc-dry-run", action="store_true", dest="gc_dry_run",
        help="--gc mode: report candidates without mutating the store",
    )
    p_wonder.add_argument(
        "--gc-ttl-days", type=int, default=14, dest="gc_ttl_days",
        help="--gc mode: age threshold in days for GC candidates (default 14)",
    )
    p_wonder.set_defaults(func=_cmd_wonder)

    # v1.4 (#141): user-facing manual trigger for the context
    # rebuilder. Promoted from hidden to visible because manual mode
    # is now the default `trigger_mode` at v1.4.0; the slash command
    # `/aelf:rebuild` and direct `aelf rebuild` are how users fire it.
    p_rebuild = sub.add_parser(
        "rebuild",
        help="manually fire the context rebuilder (manual trigger)",
    )
    p_rebuild.add_argument(
        "--transcript", default=None,
        help=(
            "path to a host session transcript JSONL to read recent turns "
            "from. Default: the most recent session's turns in aelfrice's "
            "turn log, which every session of the repository shares."
        ),
    )
    p_rebuild.add_argument(
        "--n", type=int, default=None,
        help=(
            "number of recent turns to seed the query (default: "
            "[rebuilder].turn_window_n in .aelfrice.toml, "
            "or 50 when unset)"
        ),
    )
    p_rebuild.add_argument(
        "--budget", type=int, default=None,
        help=(
            "token budget for the rebuild block (default: "
            "[rebuilder].token_budget in .aelfrice.toml, "
            "or 4000 when unset)"
        ),
    )
    p_rebuild.set_defaults(func=_cmd_rebuild)


def _register_lock_parsers(sub: Any) -> None:
    p_lock = sub.add_parser("lock", help="insert (or upgrade) a user-locked belief")
    p_lock.add_argument(
        "statement",
        nargs="?",
        default=None,
        help=(
            "belief text to lock as ground truth; with --promote-user, "
            "the id of the repository lock to copy; with "
            "--approve-trigger or --reject-trigger, the proposal id, "
            "belief id, or statement"
        ),
    )
    p_lock.add_argument(
        "--id", dest="session_id", default=None,
        help=(
            "session_id to stamp on the locked belief and ingest_log row. "
            "Defaults to $AELF_SESSION_ID; warns to stderr and writes NULL "
            "if neither is set (#192)."
        ),
    )
    p_lock.add_argument(
        "--doc", dest="doc_uri", default=None,
        help=(
            "optional doc URI to anchor on this belief (#435). Stored as "
            "anchor_type='manual' on belief_documents; opaque to the "
            "linker beyond non-empty (file:// or https:// recommended)."
        ),
    )
    lock_tier_group = p_lock.add_mutually_exclusive_group()
    lock_tier_group.add_argument(
        "--reference", dest="lock_tier", action="store_const",
        const="reference", default=None,
        help=(
            "lock at the bounded 'reference' tier (#1016-B): surfaced as a "
            "one-line manifest with full text read on demand, so lock "
            "injection stays bounded. New locks default to 'frozen' "
            "(always injected verbatim). On an existing lock, demotes it."
        ),
    )
    lock_tier_group.add_argument(
        "--frozen", dest="lock_tier", action="store_const",
        const="frozen",
        help=(
            "lock at the 'frozen' tier (always injected verbatim) — the "
            "default for new locks. Use to promote an existing 'reference' "
            "lock back to frozen."
        ),
    )
    p_lock.add_argument(
        "--category", dest="category", action="append", default=None,
        metavar="NAME",
        help=(
            "assign this locked belief to belief-category NAME (#1126). "
            "Repeatable. The category must already exist (`aelf category "
            "add`/`init`); a missing category is reported and skipped."
        ),
    )
    lock_window_group = p_lock.add_mutually_exclusive_group()
    lock_window_group.add_argument(
        "--for", dest="lock_for", default=None, metavar="WINDOW",
        help=(
            "time-box this lock (#1314): <N><unit> where unit is d, w, mo "
            "or y — or 'forever' for the permanent lock. Resolved to an "
            "absolute UTC instant at write time. When the window closes, "
            "the lock stops being injected unconditionally and the belief "
            "re-enters ordinary ranked retrieval. Re-locking the same text "
            "with --for refreshes the window; re-locking without it makes "
            "the lock permanent again."
        ),
    )
    lock_window_group.add_argument(
        "--until", dest="lock_until", default=None, metavar="WHEN",
        help=(
            "time-box this lock to an explicit end (#1314): YYYY-MM-DD "
            "(midnight UTC) or a full ISO-8601 timestamp. A value in the "
            "past is rejected rather than accepted and swept away."
        ),
    )
    p_lock.add_argument(
        "--user", dest="user_scope", action="store_true", default=False,
        help=(
            "write the lock to the user-scope store that every repository "
            "shares (#1681): ~/.aelfrice/user/memory.db, or "
            "$AELFRICE_USER_DB. Without it, the lock goes to this "
            "repository's store. Cannot be combined with --doc or "
            "--category. User locks are injected in every repository."
        ),
    )
    p_lock.add_argument(
        "--promote-user", dest="promote_user", action="store_true",
        default=False,
        help=(
            "copy the repository lock whose exact id is given in place of "
            "the statement into the user-scope store (#1681). The "
            "repository lock is left as it is, and the copy keeps its "
            "tier and expiry. Nothing is added when the user store "
            "already has the same id or a near-duplicate. Cannot be "
            "combined with --doc, --category, --reference, --frozen, "
            "--for, --until, or trigger flags."
        ),
    )
    lock_project_group = p_lock.add_mutually_exclusive_group()
    lock_project_group.add_argument(
        "--project", dest="lock_projects", action="append", default=None,
        metavar="FILTER",
        help=(
            "restrict a --user lock to matching projects (#1959): a repository "
            "name (e.g. 'aelfrice') or a path prefix (e.g. '~/work'). "
            "Repeatable; requires --user."
        ),
    )
    lock_project_group.add_argument(
        "--clear-project", dest="clear_project", action="store_true",
        default=False,
        help=(
            "clear any project filter on a --user lock so it applies globally "
            "again (#1959)."
        ),
    )
    lock_trigger_group = p_lock.add_mutually_exclusive_group()
    lock_trigger_group.add_argument(
        "--trigger", dest="triggers", action="append", default=None,
        metavar="SPEC",
        help=(
            "attach an activation trigger (#2043, IB-29): 'word:<phrase>' "
            "for prompt words, 'action:<pattern>' for a PreToolUse action, "
            "or 'next-action' for any next action. Repeatable."
        ),
    )
    lock_trigger_group.add_argument(
        "--clear-trigger", dest="clear_trigger", action="store_true",
        default=False,
        help=(
            "clear any trigger on this lock so it is always injected (#2043)."
        ),
    )
    lock_trigger_group.add_argument(
        "--propose-trigger", dest="propose_triggers", action="append",
        default=None, metavar="SPEC",
        help=(
            "propose a trigger for user approval without writing or "
            "activating a lock (#2043, IB-29). Repeatable."
        ),
    )
    lock_trigger_group.add_argument(
        "--approve-trigger", dest="approve_trigger", action="store_true",
        default=False,
        help=(
            "approve a pending trigger proposal by proposal id, belief id, "
            "or statement and write the triggered lock (#2043, IB-29)."
        ),
    )
    lock_trigger_group.add_argument(
        "--reject-trigger", dest="reject_trigger", action="store_true",
        default=False,
        help=(
            "reject a pending trigger proposal by proposal id, belief id, "
            "or statement (#2043, IB-29)."
        ),
    )
    lock_trigger_group.add_argument(
        "--proposals", dest="list_proposals", action="store_true",
        default=False,
        help="list pending trigger proposals (#2043, IB-29).",
    )
    lock_trigger_group.add_argument(
        "--suggest-triggers", dest="suggest_triggers", action="store_true",
        default=False,
        help=(
            "scan unconditional locks and propose candidate triggers for "
            "user approval without activating them (#2043, Feature 40)."
        ),
    )
    p_lock.set_defaults(func=_cmd_lock)

    p_locked = sub.add_parser("locked", help="list locked beliefs")
    p_locked.add_argument(
        "--user", dest="user_scope", action="store_true", default=False,
        help="list only user-scope locks (#1959)",
    )
    p_locked.add_argument(
        "--json", action="store_true", default=False,
        help=(
            "emit a JSON array; each row carries a `scope` field, "
            "`repo` or `user` (#1681)"
        ),
    )
    p_locked.set_defaults(func=_cmd_locked)


def _register_category_and_core_gate_parsers(sub: Any) -> None:
    # #1126 belief categories: keyword-triggered rule grouping. Visible
    # top-level verb with nested actions. The injection lane that consumes
    # these is default-off (AELFRICE_BELIEF_CATEGORIES / TOML).
    p_category = sub.add_parser(
        "category",
        help="manage keyword-triggered belief categories (#1126)",
    )
    cat_sub = p_category.add_subparsers(dest="action", required=True)
    cat_sub.add_parser(
        "init", help="create the 5 starter categories (idempotent)"
    )
    p_cat_add = cat_sub.add_parser("add", help="create/update a category")
    p_cat_add.add_argument("name", help="category name (e.g. git-workflow)")
    p_cat_add.add_argument(
        "--always-on", dest="always_on", action="store_true",
        help="inject this category's members on every turn (not keyword-gated)",
    )
    p_cat_add.add_argument(
        "--keyword", action="append", default=None, metavar="PHRASE",
        help="trigger phrase (repeatable); matched case-insensitively on word boundaries",
    )
    p_cat_add.add_argument(
        "--tool-glob", dest="tool_glob", action="append", default=None,
        metavar="GLOB", help="tool-command glob, e.g. 'git push*' (repeatable; stored)",
    )
    p_cat_add.add_argument(
        "--file-glob", dest="file_glob", action="append", default=None,
        metavar="GLOB", help="touched-path glob, e.g. 'tests/**' (repeatable; stored)",
    )
    p_cat_add.add_argument(
        "--lock", dest="default_lock", default=None,
        choices=sorted(_category_lock_choices()),
        help="advisory lock hint for members (none|locked|advisory)",
    )
    cat_sub.add_parser("list", help="list categories with their triggers")
    p_cat_show = cat_sub.add_parser("show", help="show one category + members")
    p_cat_show.add_argument("name")
    p_cat_settrig = cat_sub.add_parser(
        "set-trigger", help="replace a category's trigger config"
    )
    p_cat_settrig.add_argument("name")
    p_cat_settrig.add_argument(
        "--keyword", action="append", default=None, metavar="PHRASE",
    )
    p_cat_settrig.add_argument(
        "--tool-glob", dest="tool_glob", action="append", default=None,
        metavar="GLOB",
    )
    p_cat_settrig.add_argument(
        "--file-glob", dest="file_glob", action="append", default=None,
        metavar="GLOB",
    )
    p_cat_assign = cat_sub.add_parser(
        "assign", help="add a belief to a category"
    )
    p_cat_assign.add_argument("belief_id")
    p_cat_assign.add_argument("name")
    p_cat_unassign = cat_sub.add_parser(
        "unassign", help="remove a belief from a category"
    )
    p_cat_unassign.add_argument("belief_id")
    p_cat_unassign.add_argument("name")
    p_cat_delete = cat_sub.add_parser(
        "delete", help="delete a category (cascades membership)"
    )
    p_cat_delete.add_argument("name")
    p_category.set_defaults(func=_cmd_category)

    # #1638 core admission gate: the host runs the classifier and hands
    # the reply back through this verb. Hidden — a handshake entry point
    # the session-end continuation and `aelf doctor` name in their
    # instructions, not a workflow verb a user types.
    p_core_gate = sub.add_parser(
        "core-gate",
        help=argparse.SUPPRESS,
        description=(
            "Accept the host model's labels for a core admission gate "
            "batch (#1638)."
        ),
    )
    core_gate_sub = p_core_gate.add_subparsers(dest="action", required=True)
    p_core_gate_accept = core_gate_sub.add_parser(
        "accept",
        help="cache the labels in a classifier reply read from stdin",
        description=(
            "Read the classifier's reply, a JSON array of "
            '{"index": int, "label": "A" | "B" | "C"}, from stdin and '
            "cache one label per snippet in the batch. Exits 1 and writes "
            "nothing if the batch is unknown, already accepted, or stale, "
            "or if the reply does not label every snippet exactly once."
        ),
    )
    p_core_gate_accept.add_argument(
        "batch_id", help="the batch id printed with the classifier prompt",
    )
    p_core_gate.set_defaults(func=_cmd_core_gate)


def _register_feed_and_curation_parsers(sub: Any) -> None:
    # v3.5 (#933) — surface beliefs by age + retrieval recency.
    # Pure threshold-based listing over existing created_at +
    # last_retrieved_at; no decay model, no relevance score.
    p_stale = sub.add_parser(
        "stale",
        help=(
            "list beliefs by age + retrieval recency "
            "(--older-than DAYS, --cold-for DAYS)"
        ),
    )
    p_stale.add_argument(
        "--older-than", type=int, default=30,
        help="created_at is more than N days ago (default 30)",
    )
    p_stale.add_argument(
        "--cold-for", type=int, default=14,
        help=(
            "last_retrieved_at and last_confirmed_at are NULL or more "
            "than N days ago (default 14)"
        ),
    )
    p_stale.add_argument(
        "--locked-only", action="store_true",
        help="restrict to user-locked beliefs only",
    )
    p_stale.add_argument(
        "--json", action="store_true",
        help="emit one JSON object per line",
    )
    p_stale.add_argument(
        "--limit", type=int, default=20,
        help="cap rows (default 20)",
    )
    p_stale.set_defaults(func=_cmd_stale)

    # v3.5 (#931) — per-project JSONL belief-write event log reader.
    # Mirrors `aelf tail` ergonomics. Writer is in aelfrice.feed_log;
    # 5 write paths emit one row each on lock/onboard/wonder-promote/
    # feedback. AELFRICE_FEED_LOG=0 disables.
    p_feed = sub.add_parser(
        "feed",
        help="read the belief-write event log (.aelfrice/feed.jsonl)",
    )
    p_feed.add_argument(
        "--since", default=None,
        help="filter to rows within the last duration (e.g. 5m / 2h / 1d)",
    )
    p_feed.add_argument(
        "--limit", type=int, default=0,
        help="show only the last N rows (0 = all; default 0)",
    )
    p_feed.add_argument(
        "--json", action="store_true",
        help="emit raw JSONL rows verbatim",
    )
    p_feed.add_argument(
        "--by", choices=("agent", "session"), default=None,
        help="group feed rows by agent or session",
    )
    p_feed.add_argument(
        "--agent-type", default=None, dest="agent_type", metavar="TYPE",
        help="restrict to feed rows matching one subagent agent_type",
    )
    p_feed.set_defaults(func=_cmd_feed)

    # v3.5 (#936) — weekly review workflow. Generate a checkbox file with
    # the oldest-unconfirmed beliefs and apply verdicts from it.
    p_review = sub.add_parser(
        "review",
        help="generate or apply a weekly belief-review checkpoint",
    )
    p_review_mode = p_review.add_mutually_exclusive_group()
    p_review_mode.add_argument(
        "--generate",
        action="store_true",
        default=False,
        help=(
            "write the review file (default when no other flag is set). "
            "Up to 10 oldest-unconfirmed beliefs are written as checkboxes."
        ),
    )
    p_review_mode.add_argument(
        "--apply",
        action="store_true",
        default=False,
        help=(
            "read the review file, parse verdicts, and apply them. "
            "Rejects any row with more than one checked box (fail-closed)."
        ),
    )
    p_review.add_argument(
        "--out",
        default=_REVIEW_DEFAULT_PATH,
        metavar="PATH",
        help=(
            f"path to the review file "
            f"(default: {_REVIEW_DEFAULT_PATH}). "
            f"Used as output path for --generate and input path for --apply."
        ),
    )
    p_review.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="--apply only: emit ApplyReport as JSON instead of human prose",
    )
    p_review.set_defaults(func=_cmd_review)

    # (#937) — read-only L1 (non-user-locked) belief listing. Complementary
    # to `locked`; shows agent-inferred / wonder-generated / ingested beliefs.
    def _positive_int(s: str) -> int:
        n = int(s)
        if n <= 0:
            raise argparse.ArgumentTypeError(
                f"--limit must be a positive integer (got {n!r}); SQLite "
                "treats negative LIMIT as uncapped, which would surface "
                "the entire L1 tier."
            )
        return n

    p_speculative = sub.add_parser(
        "speculative",
        help="list non-user-locked (L1) beliefs sorted by alpha descending",
    )
    p_speculative.add_argument(
        "--origin",
        default=None,
        metavar="TAG",
        help=(
            "restrict to beliefs with this exact origin tag "
            "(e.g. 'agent_inferred', 'speculative', 'unknown')"
        ),
    )
    p_speculative.add_argument(
        "--limit",
        type=_positive_int,
        default=20,
        metavar="N",
        help="maximum number of rows to return (default: 20)",
    )
    p_speculative.add_argument(
        "--json",
        action="store_true",
        dest="json",
        help="emit one JSON object per line (JSONL)",
    )
    p_speculative.set_defaults(func=_cmd_speculative)

    # v3.x (#856) — session-scoped retrieval exclusion list. Reads/writes
    # session_exclusions.json keyed by the hook-written session_first_prompt.json;
    # the hook consults it on every fire and drops matching beliefs from
    # injection. Auto-clears when the session_id changes.
    p_scope_out = sub.add_parser(
        "scope-out",
        help=(
            "suppress beliefs matching a pattern from this session's "
            "memory retrieval (#856)"
        ),
    )
    p_scope_out.add_argument(
        "pattern", nargs="?", default=None,
        help=(
            "case-insensitive literal substring; any belief whose "
            "content contains this string is filtered out of hook "
            "injection for the rest of the active session"
        ),
    )
    p_scope_out.add_argument(
        "--list", dest="list_", action="store_true",
        help="show active exclusion patterns",
    )
    p_scope_out.add_argument(
        "--clear", action="store_true",
        help="empty the exclusion list for the active session",
    )
    p_scope_out.set_defaults(func=_cmd_scope_out)

    # (#935) — cross-store dedup audit between aelfrice locked beliefs and
    # the claude-memory MEMORY.md index. Pure read-only report; never writes
    # to either store.
    p_audit_cm = sub.add_parser(
        "audit-claude-memory",
        help=(
            "compare locked aelfrice beliefs against the claude-memory "
            "MEMORY.md index and report duplicates, contradictions, and "
            "store-exclusive entries (#935)"
        ),
    )
    p_audit_cm.add_argument(
        "--project",
        default=None,
        metavar="PATH",
        help=(
            "absolute path to the project directory whose claude-memory "
            "store to audit (default: current working directory). The "
            "MEMORY.md path is derived from this using the same encoding "
            "the upstream tool applies."
        ),
    )
    p_audit_cm.add_argument(
        "--json",
        action="store_true",
        dest="json",
        help="emit a single JSON object instead of human-readable text",
    )
    p_audit_cm.set_defaults(func=_cmd_audit_claude_memory)

    # #1089: manual re-run of the one-shot claude-memory reconcile sweep.
    p_reconcile_cm = sub.add_parser(
        "reconcile-claude-memory",
        help=(
            "ingest the project's claude-memory fact files into the belief "
            "graph (the #1089 full-set sweep; normally runs once per project "
            "at `aelf setup`). Idempotent — a re-run corroborates, not "
            "duplicates"
        ),
    )
    p_reconcile_cm.add_argument(
        "--project",
        default=None,
        metavar="PATH",
        help=(
            "absolute path to the project directory whose claude-memory "
            "store to reconcile (default: current working directory). The "
            "memory dir is derived from this using the same encoding the "
            "upstream tool applies."
        ),
    )
    p_reconcile_cm.add_argument(
        "--force",
        action="store_true",
        help=(
            "re-run past the per-project sentinel (which normally makes the "
            "sweep fire only once). Also honours an explicit opt-out only "
            "when --force is absent"
        ),
    )
    p_reconcile_cm.set_defaults(func=_cmd_reconcile_claude_memory)


def _register_core_and_inspection_parsers(sub: Any) -> None:
    # Read-only lens: load-bearing beliefs (locked ∪ corroborated ∪ high-posterior).
    p_core = sub.add_parser(
        "core",
        help="surface load-bearing beliefs: locked ∪ corroborated ∪ high-posterior",
    )
    p_core.add_argument(
        "--json", action="store_true", dest="json",
        help="emit JSON list instead of text",
    )
    p_core.add_argument(
        "--limit", type=int, default=None, metavar="N",
        help="cap result count after filtering/sort",
    )
    p_core.add_argument(
        "--min-corroboration", type=int, default=_CORE_MIN_CORROBORATION,
        metavar="N",
        help="corroboration_count threshold (default 2; lower to widen "
             "lens). The arm also needs two episodes an hour apart "
             "(#1635), so no threshold admits a belief seen only once",
    )
    p_core.add_argument(
        "--min-posterior", type=float, default=_CORE_MIN_POSTERIOR,
        metavar="FLOAT",
        help="posterior-mean threshold (default 2/3; lower to widen "
             "lens — 0.0 admits any belief that passes --min-alpha-beta)",
    )
    p_core.add_argument(
        "--min-alpha-beta", type=int, default=_CORE_MIN_ALPHA_BETA,
        metavar="N",
        help="α+β co-gate for posterior signal (default 4)",
    )
    p_core.add_argument(
        "--min-feedback-events", type=int, default=_CORE_MIN_FEEDBACK_EVENTS,
        metavar="N",
        help="posterior-moving feedback events the posterior signal needs "
             "(default 2). Ingest priors such as Beta(3,1) clear the "
             "posterior and α+β thresholds on their own, so a belief "
             "with no feedback is not high-posterior",
    )
    _core_excl = p_core.add_mutually_exclusive_group()
    _core_excl.add_argument(
        "--locked-only", action="store_true",
        help="return only the locked subset",
    )
    _core_excl.add_argument(
        "--no-locked", action="store_true",
        help="suppress locked beliefs (surface corroboration/posterior only)",
    )
    p_core.set_defaults(func=_cmd_core)

    # Read-only lens: honest-signal introspection over stored beliefs (#1081).
    # Groups active beliefs by session/project and surfaces posterior μ,
    # recurrence, grounding, floated-vs-decided status, and stranded-capture
    # noise together — the "analyse the beliefs it extracted" view. Curation
    # stays in retire/lock/resolve (footer points at them).
    p_introspect = sub.add_parser(
        "introspect",
        help="honest-signal view over stored beliefs, grouped by session/project/agent and de-noised",
    )
    p_introspect.add_argument(
        "--by", choices=("session", "project", "agent"), default="session",
        help="grouping key (default: session)",
    )
    p_introspect.add_argument(
        "--session", default=None, metavar="ID",
        help="restrict to one ingest session id",
    )
    p_introspect.add_argument(
        "--project", default=None, metavar="CTX",
        help="restrict to one project_context",
    )
    p_introspect.add_argument(
        "--agent-type", default=None, dest="agent_type", metavar="TYPE",
        help="restrict to one subagent agent_type",
    )
    p_introspect.add_argument(
        "--only-noise", action="store_true", dest="only_noise",
        help="show only stranded-capture-flagged beliefs (the retire shortlist)",
    )
    p_introspect.add_argument(
        "--limit", type=int, default=100, metavar="N",
        help="cap belief count after filtering, newest first (default 100; 0 = no cap)",
    )
    p_introspect.add_argument(
        "--json", action="store_true", dest="json",
        help="emit JSON instead of the grouped text view",
    )
    p_introspect.set_defaults(func=_cmd_introspect)

    # Hidden: belief lifecycle inverse of `lock` / `validate`. Power-user.
    p_demote = sub.add_parser(
        "demote",
        help=argparse.SUPPRESS,
    )
    p_demote.add_argument("belief_id", help="id of the belief to demote")
    p_demote.add_argument(
        "--to-scope",
        default=None,
        dest="to_scope",
        metavar="SCOPE",
        help=(
            "flip the belief's visibility scope to SCOPE "
            "('project', 'global', or 'shared:<name>'). "
            "Orthogonal to tier demotion — when supplied, only the scope "
            "is changed. Writes a zero-valence audit row tagged "
            "'scope:<old>-><new>' to feedback_history. "
            "Rejected for foreign belief ids."
        ),
    )
    p_demote.set_defaults(func=_cmd_demote)

    # Hidden: weaker than `aelf lock`; rarely needed at the CLI surface.
    p_validate = sub.add_parser(
        "validate",
        help=argparse.SUPPRESS,
    )
    p_validate.add_argument(
        "belief_id", help="id of the belief to validate",
    )
    p_validate.add_argument(
        "--source", default="user_validated",
        help=(
            "audit-row source suffix; written as 'promotion:<source>' "
            "in feedback_history. Defaults to 'user_validated'."
        ),
    )
    p_validate.set_defaults(func=_cmd_validate)

    # #1081 context-loss guard: best-effort recover a belief's source-turn
    # context. Hidden — a diagnostic/recovery lens, not a workflow verb.
    p_context = sub.add_parser(
        "context",
        help=argparse.SUPPRESS,
    )
    p_context.add_argument(
        "belief_id",
        help="id of the belief whose source-turn context to recover",
    )
    p_context.set_defaults(func=_cmd_context)

    # #1553: read one belief back by id. Visible — an injected `<belief>`
    # element carries an id and nothing else turned that id into the
    # belief's full text, so this is a workflow verb, not a diagnostic.
    p_show = sub.add_parser(
        "show",
        help="print one belief by id, or by an unambiguous id prefix",
    )
    p_show.add_argument(
        "belief_id",
        help=(
            "id of the belief to print; a prefix is accepted only when "
            "exactly one belief starts with it"
        ),
    )
    p_show.set_defaults(func=_cmd_show)

    # Explicit unlock — clears user-lock, writes lock:unlock audit row.
    p_unlock = sub.add_parser(
        "unlock",
        help="drop a user-lock on a belief (writes audit row)",
    )
    p_unlock.add_argument("belief_id", help="id of the belief to unlock")
    p_unlock.add_argument(
        "--user", dest="user_scope", action="store_true", default=False,
        help=(
            "unlock in the user-scope store instead of this repository's "
            "store (#1681)"
        ),
    )
    p_unlock.set_defaults(func=_cmd_unlock)


def _register_mutation_parsers(sub: Any) -> None:
    # Hard-delete: remove a belief and all its edges. Confirmation prompt by
    # default; --yes to bypass. --force allows deletion of locked beliefs.
    p_delete = sub.add_parser(
        "delete",
        help="hard-delete a belief from the store (writes audit row before cascade)",
    )
    p_delete.add_argument("belief_id", help="id of the belief to delete")
    p_delete.add_argument(
        "--yes",
        action="store_true",
        help="skip the interactive confirmation prompt",
    )
    p_delete.add_argument(
        "--force",
        action="store_true",
        help="allow deletion of beliefs with lock_level=user",
    )
    p_delete.add_argument(
        "--user", dest="user_scope", action="store_true", default=False,
        help=(
            "delete from the user-scope store instead of this "
            "repository's store (#1681, #1946)"
        ),
    )
    p_delete.set_defaults(func=_cmd_delete)

    # Credential scrubber (#1878): find and remove credential-shaped text.
    p_scrub = sub.add_parser(
        "scrub",
        help="find and remove credential-shaped text from a store (dry-run by default)",
    )
    p_scrub.add_argument(
        "--apply",
        action="store_true",
        default=False,
        help="remove/redact matched credential shapes (default: dry-run)",
    )
    p_scrub.add_argument(
        "--high-entropy",
        dest="high_entropy",
        action="store_true",
        default=False,
        help="also match high-entropy random-looking tokens (>= 32 chars, >= 4.5 bits/char)",
    )
    p_scrub.add_argument(
        "--user",
        dest="user_scope",
        action="store_true",
        default=False,
        help="scrub the user-scope store instead of this repository's store",
    )
    p_scrub.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="allow deletion of matching beliefs with lock_level=user",
    )
    p_scrub.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="emit JSON counts only (never matched values, prefixes, or lengths)",
    )
    p_scrub.set_defaults(func=_cmd_scrub)

    # Soft-delete (retire) — the reversible sibling of `delete`. Sets
    # valid_to so the belief drops out of retrieval/search but its
    # evidence trail survives; `aelf restore` brings it back (#1081).
    p_retire = sub.add_parser(
        "retire",
        help="soft-delete a belief (reversible via `aelf restore`; keeps its evidence trail)",
    )
    p_retire.add_argument("belief_id", help="id of the belief to retire")
    p_retire.add_argument(
        "--force",
        action="store_true",
        help="allow retiring beliefs with lock_level=user",
    )
    p_retire.add_argument(
        "--user", dest="user_scope", action="store_true", default=False,
        help=(
            "retire in the user-scope store instead of this "
            "repository's store (#1681, #1946)"
        ),
    )
    p_retire.set_defaults(func=_cmd_retire)

    # Restore — clear valid_to on a retired/soft-deleted belief (#1081).
    p_restore = sub.add_parser(
        "restore",
        help="restore a retired (soft-deleted) belief to active — inverse of `aelf retire`",
    )
    p_restore.add_argument("belief_id", help="id of the belief to restore")
    p_restore.add_argument(
        "--user", dest="user_scope", action="store_true", default=False,
        help=(
            "restore in the user-scope store instead of this "
            "repository's store (#1946)"
        ),
    )
    p_restore.set_defaults(func=_cmd_restore)

    # Explicit user affirmation — bumps Beta-Bernoulli alpha without freezing.
    p_confirm = sub.add_parser(
        "confirm",
        help="affirm a belief: bumps posterior toward truth without locking it",
    )
    p_confirm.add_argument("belief_id", help="id of the belief to affirm")
    p_confirm.add_argument(
        "--source",
        default="user_confirmed",
        help=(
            "source label written to feedback_history. "
            "Defaults to 'user_confirmed'. A confirmation under a label "
            "aelfrice writes on its own (hook, retrieval_driven_feedback, "
            "sentiment_inferred, clamp_ghosts, or one that starts with "
            "propagation:, session_fade_reverted:, or restatement:) doesn't "
            "keep the belief from doctor --retire-scheduled-prompts."
        ),
    )
    p_confirm.add_argument(
        "--note",
        default="",
        help="optional free-text annotation (printed on success, not persisted)",
    )
    p_confirm.set_defaults(func=_cmd_confirm)

    # promote: user-facing alias of validate. Same handler, same flags.
    p_promote = sub.add_parser(
        "promote",
        help="promote an agent_inferred belief to user_validated (alias of validate)",
    )
    p_promote.add_argument(
        "belief_id", help="id of the belief to promote",
    )
    p_promote.add_argument(
        "--source", default="user_validated",
        help=(
            "audit-row source suffix; written as 'promotion:<source>' "
            "in feedback_history. Defaults to 'user_validated'."
        ),
    )
    p_promote.add_argument(
        "--to-scope",
        default=None,
        dest="to_scope",
        metavar="SCOPE",
        help=(
            "flip the belief's visibility scope to SCOPE "
            "('project', 'global', or 'shared:<name>'). "
            "Orthogonal to origin promotion — when supplied alongside "
            "an agent_inferred belief, both the origin flip and scope "
            "flip occur. Against an already-validated belief, only the "
            "scope is changed. Writes a zero-valence audit row tagged "
            "'scope:<old>-><new>' to feedback_history. "
            "Rejected for foreign belief ids."
        ),
    )
    p_promote.set_defaults(func=_cmd_promote)

    # Hidden: contradiction-resolution maintenance verb. `aelf doctor` flags
    # when a run is needed; users rarely invoke it directly.
    p_resolve = sub.add_parser(
        "resolve",
        help=argparse.SUPPRESS,
        epilog=(
            "Picks a winner per precedence (user_stated > user_corrected "
            "> document_recent; ties broken by recency, then id) and "
            "creates a SUPERSEDES thread and a RESOLVES edge from winner "
            "to loser. Each "
            "resolution writes an audit row to feedback_history with "
            "source='contradiction_tiebreaker:<rule>'. Idempotent — "
            "already-resolved pairs are skipped."
        ),
    )
    p_resolve.set_defaults(func=_cmd_resolve)

    # Hidden: agents emit feedback automatically via the hook path. Manual
    # invocation is rare.
    p_feedback = sub.add_parser("feedback", help=argparse.SUPPRESS)
    p_feedback.add_argument("belief_id", help="id of the belief")
    p_feedback.add_argument("signal", choices=["used", "harmful"],
                             help="feedback signal sign")
    p_feedback.add_argument("--source", default="user",
                             help="audit source label (default 'user')")
    p_feedback.set_defaults(func=_cmd_feedback)


def _register_store_maintenance_parsers(sub: Any) -> None:
    # `aelf status` — one-screen "what's in this store" snapshot.
    # Renamed from `aelf stats` at v1.3 per CLI_SURFACE_AUDIT.md;
    # `stats` stays as a hidden alias for one minor.
    p_status = sub.add_parser(
        "status",
        help="summary of belief / lock / history counts",
    )
    # Deprecated alias of `status`. Hidden from --help; deleted at v1.4.
    # It takes the same arguments, so both names run the same command.
    p_stats = sub.add_parser("stats", help=argparse.SUPPRESS)
    for p_view in (p_status, p_stats):
        p_view.add_argument(
            "--all-stores",
            action="store_true",
            default=False,
            help=(
                "show the feature table for every store in the store list, "
                "then the user store's path and lock count"
            ),
        )
        p_view.set_defaults(func=_cmd_stats)

    # Deprecated alias of `doctor graph`. Hidden from --help; deleted at v1.4.
    p_health = sub.add_parser("health", help=argparse.SUPPRESS)
    p_health.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="emit JSON: {audit: {...}, features: {edges_by_type: {...}}}",
    )
    p_health.set_defaults(func=_cmd_health)

    # Hidden: research output, not a daily verb.
    p_regime = sub.add_parser("regime", help=argparse.SUPPRESS)
    p_regime.set_defaults(func=_cmd_regime)

    p_migrate = sub.add_parser(
        "migrate",
        help="copy beliefs from a legacy per-project DB into the current one",
    )
    p_migrate.add_argument(
        "--from", dest="from_path", default=None,
        help="legacy DB path (default: ~/.aelfrice/memory.db)",
    )
    p_migrate.add_argument(
        "--apply", action="store_true",
        help="actually copy beliefs (default: dry-run)",
    )
    p_migrate.add_argument(
        "--all", dest="copy_all", action="store_true",
        help="skip the project-mention filter and copy every legacy belief",
    )
    p_migrate.add_argument(
        "--yes", action="store_true",
        help="skip the confirmation prompt under --apply or --upgrade",
    )
    p_migrate.add_argument(
        "--upgrade", action="store_true",
        help=(
            "upgrade the active store on a copy, print a before-and-after "
            "report, and swap it in after confirmation"
        ),
    )
    p_migrate.add_argument(
        "--remove-mcp-config", dest="remove_mcp_config", action="store_true",
        help=(
            "remove the stale aelfrice entry from your host's MCP config "
            "(#1422); writes a timestamped backup first"
        ),
    )
    p_migrate.set_defaults(func=_cmd_migrate)

    # Hidden (#1796): a one-shot copy for a repository that adopts
    # `[store]` markers after its beliefs were ingested. A migration
    # surface, like `migrate`, not a workflow verb.
    p_store = sub.add_parser(
        "store",
        help=argparse.SUPPRESS,
        description="Work with the per-folder stores that [store] markers select.",
    )
    store_sub = p_store.add_subparsers(dest="action", required=True)
    p_store_split = store_sub.add_parser(
        "split",
        help="copy file-sourced beliefs into their folders' marker stores",
        description=(
            "Copy each belief whose source file is under a [store] marker "
            "folder from the repository store into that folder's store. The "
            "repository store is never written. A dry run unless --apply."
        ),
    )
    p_store_split.add_argument(
        "--apply", action="store_true",
        help="write the copies (default: dry run)",
    )
    p_store_split.add_argument(
        "--json", action="store_true",
        help="print the report as JSON",
    )
    p_store_split.add_argument(
        "--path", default=None, metavar="DIR",
        help="a folder in the work tree to split (default: the current folder)",
    )
    p_store.set_defaults(func=_cmd_store)

    # Hidden: one-shot migration utility for stores that predate the
    # #1064 temporal-spine writer (the default-ON flip release invokes
    # it; manual runs are power-user only). No slash command — it's a
    # migration surface, not a workflow verb.
    p_spine = sub.add_parser("spine", help=argparse.SUPPRESS)
    p_spine.add_argument(
        "action", choices=["backfill", "clear", "verify"],
        help="backfill: build per-session TEMPORAL_NEXT chains over the "
             "existing store; clear: delete the spine's own TEMPORAL_NEXT "
             "edges (reverses an auto-backfill; beliefs untouched); verify: "
             "recompute the spine from the log and report the divergence "
             "by bucket (read-only)",
    )
    p_spine.add_argument(
        "--dry-run", action="store_true",
        help="backfill only: count what it would write without writing",
    )
    p_spine.set_defaults(func=_cmd_spine)

    # Hidden: spawned by the transcript-logger hook on rotation. Manual
    # invocation is for batch backfill of historical JSONL — power-user only.
    p_ingest_transcript = sub.add_parser(
        "ingest-transcript",
        help=argparse.SUPPRESS,
    )
    p_ingest_transcript.add_argument(
        "path", nargs="?", default=None,
        help=(
            "path to one turns.jsonl file (typically under "
            ".git/aelfrice/transcripts/archive/). Mutually exclusive "
            "with --batch."
        ),
    )
    p_ingest_transcript.add_argument(
        "--batch", default=None,
        help=(
            "ingest every *.jsonl under DIR (recursive). Handles both "
            "transcript-logger turns.jsonl and the upstream auto-memory tool session "
            "JSONLs at ~/.claude/projects/. Mutually exclusive with PATH."
        ),
    )
    p_ingest_transcript.add_argument(
        "--since", default=None,
        help=(
            "with --batch, skip files whose mtime is older than this "
            "cutoff. Accepts YYYY-MM-DD or full ISO timestamp."
        ),
    )
    p_ingest_transcript.add_argument(
        "--source-label", default="transcript",
        help="source label written on every belief (default: 'transcript')",
    )
    # Hidden: `feature_counters.HELPER_FLAG`, which the transcript logger
    # passes its ingest helper. Only a single-file run with it writes the
    # helper's counter lines (B01 finished, W01 to W03) and timing line.
    p_ingest_transcript.add_argument(
        "--counters-helper",
        action="store_true",
        default=False,
        help=argparse.SUPPRESS,
    )
    p_ingest_transcript.set_defaults(func=_cmd_ingest_transcript)


def _register_doctor_parser(sub: Any) -> None:
    p_doctor = sub.add_parser(
        "doctor",
        help=(
            "diagnose hooks + brain-graph health. With no subcommand "
            "runs both checks. Exits 1 on any structural failure."
        ),
    )
    p_doctor.add_argument(
        "--host", choices=SUPPORTED_HOSTS, default=DEFAULT_HOST,
        help=(
            "host to diagnose. 'codex' scans $CODEX_HOME/hooks.json "
            "(else ~/.codex) and skills; 'antigravity' scans "
            "$ANTIGRAVITY_HOME/hooks.json (else ~/.gemini/config) and skills. "
            "Brain-graph checks are host-independent and are skipped in "
            "non-claude host modes."
        ),
    )
    p_doctor.add_argument(
        "scope", nargs="?", choices=("hooks", "graph", "core-gate"),
        default=None,
        help=(
            "limit doctor to one check. 'hooks' validates settings.json "
            "hook commands resolve; 'graph' runs the structural auditor "
            "(orphan threads, FTS5 sync, locked contradictions). "
            "'core-gate' reports core admission gate label coverage, and "
            "with --emit batches the unlabeled core candidates for the "
            "classifier (#1638). Omit to run hooks and graph."
        ),
    )
    p_doctor.add_argument(
        "--emit",
        action="store_true",
        default=False,
        help=(
            "with core-gate: record classifier batches of the unlabeled "
            "core candidates and print each batch's id, prompt, and "
            "`aelf core-gate accept` command. A batch from an earlier "
            "emit that isn't accepted yet is printed again, not "
            "duplicated (#1638)."
        ),
    )
    p_doctor.add_argument(
        "--rerun",
        dest="core_gate_rerun",
        default=None,
        metavar="BATCH_ID",
        help=(
            "with core-gate: drop the labels an accepted batch still "
            "owns and print one fresh batch for its beliefs that are "
            "still in core and unchanged: in the same emit run for a "
            "doctor batch the accept self-check flagged, or in a new run "
            "of its own for a session-end batch (#1638)."
        ),
    )
    p_doctor.add_argument(
        "--limit",
        dest="core_gate_limit",
        type=int,
        default=None,
        metavar="N",
        help=(
            "with core-gate --emit: print at most N batches, the "
            "earlier open ones first. Default: no cap."
        ),
    )
    p_doctor.add_argument(
        "--out",
        dest="core_gate_out",
        default=None,
        metavar="DIR",
        help=(
            "with core-gate --emit or --rerun: write each batch's prompt to "
            "DIR/core-gate-<batch-id>.txt instead of printing it."
        ),
    )
    p_doctor.add_argument(
        "--user-settings", default=None,
        help="override user settings.json path (default: ~/.claude/settings.json)",
    )
    p_doctor.add_argument(
        "--project-root", default=None,
        help="override project root for project-scope check (default: cwd)",
    )
    p_doctor.add_argument(
        "--hook-failures-log", default=None,
        help=(
            "override the hook-failures log path doctor tails "
            "(default: ~/.aelfrice/logs/hook-failures.log)"
        ),
    )
    p_doctor.add_argument(
        "--dry-run",
        dest="dry_run",
        action="store_true",
        default=False,
        help=(
            "with --promote-retention: count promotable snapshots "
            "without writing."
        ),
    )
    p_doctor.add_argument(
        "--max",
        dest="max",
        type=int,
        default=None,
        metavar="N",
        help=(
            "with --promote-retention: cap the number of beliefs "
            "promoted per run."
        ),
    )
    p_doctor.add_argument(
        "--promote-retention",
        dest="promote_retention",
        action="store_true",
        default=False,
        help=(
            "promote snapshot beliefs to 'fact' once corroborated >= 3 "
            "times across >= 2 distinct sessions with no inbound "
            "CONTRADICTS edge (issue #290 phase-3). Bypasses the "
            "hooks/graph checks. Combine with --dry-run to count "
            "candidates without writing."
        ),
    )
    p_doctor.add_argument(
        "--gc-orphan-feedback",
        dest="gc_orphan_feedback",
        action="store_true",
        default=False,
        help=(
            "find feedback_history rows whose belief_id no longer "
            "resolves in beliefs (issue #223 residue from pre-#283 "
            "re-ingest) and report the count. Bypasses the "
            "hooks/graph checks. Combine with --apply to delete the "
            "orphan rows; default is dry-run."
        ),
    )
    p_doctor.add_argument(
        "--gc-filesystem-corroboration",
        dest="gc_filesystem_corroboration",
        action="store_true",
        default=False,
        help=(
            "find the corroboration rows that onboard and repository "
            "scans wrote before #1615, and report how many beliefs would "
            "leave `aelf core` without them (issue #1669). Bypasses the "
            "hooks/graph checks. Combine with --apply to delete the rows; "
            "default is dry-run."
        ),
    )
    p_doctor.add_argument(
        "--repair-edges",
        dest="repair_edges",
        action="store_true",
        default=False,
        help=(
            "repair edge-level schema violations flagged by edge-declaration "
            "checks (undeclared legacy edge types such as IMPLEMENTS, TESTS, "
            "or pre-migration POTENTIALLY_STALE; self-loops; non-canonical "
            "CONTRADICTS order; reverse pairs; directed cycles; and "
            "multi-outgoing functional edges) and report any remaining "
            "endpoint belief-type violations (#2026). Dry-run by default "
            "(read-only); combine with --apply to commit atomically, and add "
            "--json for JSON output. Bypasses the hooks/graph checks."
        ),
    )
    p_doctor.add_argument(
        "--repair-utc-created-at",
        dest="repair_utc_created_at",
        action="store_true",
        default=False,
        help=(
            "find beliefs and ingest_log rows whose timestamp carries a "
            "non-UTC offset (stored by onboard before #1611), and report "
            "them and the spine edges a re-chain would change (issue "
            "#1660). Bypasses the hooks/graph checks, and holds the store's "
            "write lock while it runs. Combine with --apply to rewrite them "
            "as UTC; default is dry-run."
        ),
    )
    p_doctor.add_argument(
        "--retire-scheduled-prompts",
        dest="retire_scheduled_prompts",
        nargs="+",
        default=None,
        metavar="PATH",
        help=(
            "read host session files (a directory is searched for *.jsonl), "
            "and list the beliefs that only scheduled or meta prompts "
            "produced (issue #1780). A belief that a typed prompt also "
            "produced is kept, as is a locked, promoted, confirmed or "
            "restored belief, one kept in aelf review, and one another "
            "source corroborated. Feedback under a source aelfrice writes "
            "on its own keeps nothing, even from aelf confirm --source: "
            "hook, retrieval_driven_feedback, sentiment_inferred, "
            "clamp_ghosts, or one that starts with propagation:, "
            "session_fade_reverted:, or restatement:. Bypasses the "
            "hooks/graph checks. Combine with --apply to retire them, with "
            "one feedback_history row of valence 0 under "
            "scheduled_prompt:retire per belief (#2019); "
            "aelf restore <id> brings one back. Default is dry-run."
        ),
    )
    p_doctor.add_argument(
        "--retire-relay-rows",
        dest="retire_relay_rows",
        action="store_true",
        default=False,
        help=(
            "list the beliefs stored from relay text, such as another "
            "session's message, as the user's typed words before #1875 "
            "(issue #1877), with counts by shape and no belief text. A relay "
            "tag counts only with the attributes the host writes. A belief "
            "that a row outside relay text also produced is kept, as is a "
            "locked, promoted, confirmed or restored belief, one kept in aelf "
            "review, and one another source corroborated. Bypasses the "
            "hooks/graph checks. Combine with --apply to retire them; "
            "--restore-relay-rows undoes the pass. Default is dry-run."
        ),
    )
    p_doctor.add_argument(
        "--restore-relay-rows",
        dest="restore_relay_rows",
        action="store_true",
        default=False,
        help=(
            "list the beliefs --retire-relay-rows retired that nothing has "
            "retired again since (issue #1877). Bypasses the hooks/graph checks. Combine "
            "with --apply to restore them, as aelf restore does. Default is "
            "dry-run."
        ),
    )
    p_doctor.add_argument(
        "--retire-mirror-versions",
        dest="retire_mirror_versions",
        action="store_true",
        default=False,
        help=(
            "list the earlier versions of this project's claude-memory fact "
            "files that are still active beliefs (issue #2023), with file "
            "names and belief ids and no belief text. A belief stored before "
            "#2023 counts as a file's version when the mirror stored it and "
            "its first line matches exactly one fact file's current first "
            "line. A locked belief is kept. Bypasses the hooks/graph checks. "
            "Combine with --apply to store, or restore, each file's current "
            "version and retire the earlier ones, with one feedback_history row of "
            "valence 0 under claude_memory:retire per belief; aelf restore "
            "<id> brings one back. Default is dry-run."
        ),
    )
    p_doctor.add_argument(
        "--clean-commit-triples",
        dest="clean_commit_triples",
        action="store_true",
        default=False,
        help=(
            "delete every stored edge that commit-triple ingest wrote and "
            "every stub belief that only commit-triple ingest made, keeping "
            "locked or corroborated stubs (issue #2051). Prints each count "
            "before writing and saves an undo snapshot until "
            "--purge-commit-triples --apply. Default is dry-run."
        ),
    )
    p_doctor.add_argument(
        "--restore-commit-triples",
        dest="restore_commit_triples",
        action="store_true",
        default=False,
        help=(
            "restore every row deleted by --clean-commit-triples --apply "
            "byte-for-byte from the undo snapshot (issue #2051). Default is "
            "dry-run."
        ),
    )
    p_doctor.add_argument(
        "--purge-commit-triples",
        dest="purge_commit_triples",
        action="store_true",
        default=False,
        help=(
            "permanently drop the --clean-commit-triples undo snapshot "
            "(issue #2051). Default is dry-run."
        ),
    )
    p_doctor.add_argument(
        "--apply",
        dest="apply",
        action="store_true",
        default=False,
        help=(
            "with --gc-orphan-feedback, --gc-filesystem-corroboration, "
            "--repair-edges, --repair-utc-created-at, --retire-scheduled-prompts, "
            "--retire-relay-rows, --restore-relay-rows, "
            "--retire-mirror-versions, --clean-commit-triples, "
            "--restore-commit-triples, --purge-commit-triples, "
            "--prune-noise, or --prune-dormant: "
            "actually make the change "
            "(default: dry-run)."
        ),
    )
    p_doctor.add_argument(
        "--replay",
        dest="replay",
        action="store_true",
        default=False,
        help=(
            "run the v2.x full-equality replay probe (#262): re-derive "
            "every non-legacy ingest_log row and compare to canonical "
            "beliefs. Exits 0 when mismatched + derived_orphan + "
            "edge_set_divergence == 0 (or <= --max-drift N). Bypasses "
            "the hooks/graph checks."
        ),
    )
    p_doctor.add_argument(
        "--derive-pending",
        dest="derive_pending",
        action="store_true",
        default=False,
        help=(
            "v2.x #264 manual sweep: invoke the derivation worker over "
            "every unstamped ingest_log row (recover-by-replay escape "
            "hatch when a prior batch crashed mid-stamp). Idempotent; "
            "zero unstamped rows is the steady state. Bypasses the "
            "hooks/graph checks."
        ),
    )
    p_doctor.add_argument(
        "--prune-dormant",
        dest="prune_dormant",
        action="store_true",
        default=False,
        help=(
            "list per-project DBs under ~/.aelfrice/projects/*/memory.db "
            "that have been idle for >= --idle-days (default 30). "
            "Combine with --apply to be prompted [y/N] per DB and "
            "delete on 'y'. Bypasses the hooks/graph checks; never "
            "opens the canonical store. Issue #594."
        ),
    )
    p_doctor.add_argument(
        "--prune-noise",
        dest="prune_noise",
        action="store_true",
        default=False,
        help=(
            "soft-delete active agent_inferred, non-locked beliefs that "
            "the current ingest filters would now reject (harness tags, "
            "shell/ack scaffolding, conversational questions). Reversible "
            "(sets valid_to; row + evidence preserved). Dry-run by "
            "default; combine with --apply to soft-delete, and --max N to "
            "cap. Never touches locked or user-sourced beliefs. #1029. "
            "--apply writes one feedback_history row of valence 0 under "
            "prune_noise:retire per retired belief (#2019)."
        ),
    )
    p_doctor.add_argument(
        "--backfill-ingest",
        dest="backfill_ingest",
        action="store_true",
        default=False,
        help=(
            "fold the canonical turns.jsonl into beliefs now — the fix for "
            "the ingest_gap warning (logged-but-not-ingested turns from "
            "sessions that ended without compaction). Idempotent (dedupes "
            "per source+sentence); does not rotate the live log. #1011."
        ),
    )
    p_doctor.add_argument(
        "--idle-days",
        dest="idle_days",
        type=int,
        default=None,
        metavar="N",
        help=(
            "with --prune-dormant: idle threshold in days (default: 30). "
            "Files with mtime older than now - N days qualify."
        ),
    )
    p_doctor.add_argument(
        "--projects-dir",
        dest="projects_dir",
        default=None,
        metavar="PATH",
        help=(
            "with --prune-dormant: override the per-project DB scan "
            "root (default: ~/.aelfrice/projects). Primarily for tests."
        ),
    )
    p_doctor.add_argument(
        "--max-drift",
        dest="max_drift",
        type=int,
        default=None,
        metavar="N",
        help=(
            "with --replay: exit 0 when mismatched + derived_orphan + "
            "edge_set_divergence <= N instead of requiring exactly 0."
        ),
    )
    p_doctor.add_argument(
        "--drift-examples",
        dest="drift_examples",
        type=int,
        default=10,
        metavar="N",
        help=(
            "with --replay: maximum representative cases to capture per "
            "drift bucket (default: 10)."
        ),
    )
    p_doctor.add_argument(
        "--replay-scope",
        dest="replay_scope",
        choices=("all", "since-v2"),
        default="all",
        help=(
            "with --replay: 'all' (default) walks every non-legacy "
            "ingest_log row; 'since-v2' is equivalent post-#263 migration "
            "(exists for forward compatibility)."
        ),
    )
    p_doctor.add_argument(
        "--dedup",
        dest="dedup",
        action="store_true",
        default=False,
        help=(
            "find near-duplicate beliefs (Jaccard + Levenshtein gate) "
            "and print clustered candidates (#197). Read-only: no edges "
            "are inserted. Bypasses the hooks/graph checks. Tune via "
            "--dedup-jaccard / --dedup-levenshtein / --dedup-max-pairs "
            "or [dedup] in .aelfrice.toml."
        ),
    )
    p_doctor.add_argument(
        "--consolidate",
        dest="consolidate",
        action="store_true",
        default=False,
        help=(
            "cluster near-duplicate beliefs and report what a "
            "contraction would retire (#1312). Read-only: no edges are "
            "inserted and no belief is retired. Bypasses the "
            "hooks/graph checks. Runs silently for tens of seconds on a "
            "large store: the Levenshtein confirmation dominates and is "
            "a function of near-duplicate density rather than of belief "
            "count, so a store with many long near-duplicates is far "
            "slower than its belief count suggests. The medoid phase is "
            "bounded by MEDOID_SAMPLE_CAP. Tune via --consolidate-jaccard "
            "/ --consolidate-levenshtein / --consolidate-max-pairs."
        ),
    )
    p_doctor.add_argument(
        "--consolidate-jaccard",
        dest="consolidate_jaccard",
        type=float,
        default=None,
        metavar="F",
        help=(
            "with --consolidate: override the Jaccard threshold "
            "(0.0-1.0). Default: [dedup] jaccard_min in .aelfrice.toml "
            "> 0.8."
        ),
    )
    p_doctor.add_argument(
        "--consolidate-levenshtein",
        dest="consolidate_levenshtein",
        type=float,
        default=None,
        metavar="F",
        help=(
            "with --consolidate: override the Levenshtein-ratio "
            "threshold (0.0-1.0). Default: [dedup] levenshtein_min in "
            ".aelfrice.toml > 0.85."
        ),
    )
    p_doctor.add_argument(
        "--consolidate-max-pairs",
        dest="consolidate_max_pairs",
        type=int,
        default=None,
        metavar="N",
        help=(
            "with --consolidate: stop after N candidate pairs have been "
            "attempted (default 2000000; attempts, not distinct pairs, so "
            "the bound holds on a bucket that keeps re-proposing the same "
            "pair). Reaching the budget is reported, never silent — every "
            "count then reads as a floor."
        ),
    )
    p_doctor.add_argument(
        "--dedup-jaccard",
        dest="dedup_jaccard",
        type=float,
        default=None,
        metavar="F",
        help=(
            "with --dedup: override the Jaccard prefilter threshold "
            "(0.0-1.0). Default: [dedup] jaccard_min in .aelfrice.toml > "
            "0.8."
        ),
    )
    p_doctor.add_argument(
        "--dedup-levenshtein",
        dest="dedup_levenshtein",
        type=float,
        default=None,
        metavar="F",
        help=(
            "with --dedup: override the Levenshtein-ratio confirmation "
            "threshold (0.0-1.0). Default: [dedup] levenshtein_min in "
            ".aelfrice.toml > 0.85."
        ),
    )
    p_doctor.add_argument(
        "--dedup-max-pairs",
        dest="dedup_max_pairs",
        type=int,
        default=None,
        metavar="N",
        help=(
            "with --dedup: cap reported duplicate pairs after Jaccard "
            "prefilter; deterministic truncation by (id_a, id_b). "
            "Default: [dedup] max_candidate_pairs in .aelfrice.toml > 5000."
        ),
    )
    p_doctor.add_argument(
        "--dedup-locks",
        dest="dedup_locks",
        action="store_true",
        default=False,
        help=(
            "with --dedup: scan only user-locked beliefs (#1016-C lock "
            "hygiene) — the never-trimmed, budget-critical set where "
            "near-duplicate locks accumulate. Default: scan all beliefs."
        ),
    )
    p_doctor.add_argument(
        "--relationships",
        dest="relationships",
        action="store_true",
        default=False,
        help=(
            "classify near-pair belief relationships "
            "(contradicts/refines) by modality + quantifier signals "
            "(#201). Read-only: no edges are inserted. Bypasses the "
            "hooks/graph checks. Tune via --relationships-jaccard / "
            "--relationships-confidence / --relationships-max-pairs "
            "or [relationship_detector] in .aelfrice.toml."
        ),
    )
    p_doctor.add_argument(
        "--relationships-jaccard",
        dest="relationships_jaccard",
        type=float,
        default=None,
        metavar="F",
        help=(
            "with --relationships: minimum Jaccard token overlap "
            "(0.0-1.0) for the candidate-pair prefilter (shared with "
            "dedup). Default: [relationship_detector] jaccard_min in "
            ".aelfrice.toml > 0.4."
        ),
    )
    p_doctor.add_argument(
        "--relationships-confidence",
        dest="relationships_confidence",
        type=float,
        default=None,
        metavar="F",
        help=(
            "with --relationships: score floor at which a "
            "`contradicts` verdict is reported as auto-emit eligible "
            "(for the deferred write-path hook). Sub-confidence pairs "
            "still surface in the audit. Default: "
            "[relationship_detector] confidence_min in .aelfrice.toml "
            "> 0.5."
        ),
    )
    p_doctor.add_argument(
        "--relationships-max-pairs",
        dest="relationships_max_pairs",
        type=int,
        default=None,
        metavar="N",
        help=(
            "with --relationships: cap reported pairs after Jaccard "
            "prefilter; deterministic truncation by (id_a, id_b). "
            "Default: [relationship_detector] max_candidate_pairs in "
            ".aelfrice.toml > 5000."
        ),
    )
    p_doctor.add_argument(
        "--detect-stale",
        dest="detect_stale",
        action="store_true",
        default=False,
        help=(
            "scan for sub-confidence contradicting pairs and emit "
            "POTENTIALLY_STALE edges (#387). Direction: newer belief → "
            "older belief. Idempotent. Stdlib only. Bypasses the "
            "hooks/graph checks. Tunes share with --relationships."
        ),
    )
    p_doctor.add_argument(
        "--meta-beliefs",
        dest="meta_beliefs",
        action="store_true",
        default=False,
        help=(
            "report installed meta-belief state (#755): per-key static "
            "default, half-life, surfaced value, and per-signal-class "
            "sub-posteriors. Bypasses the hooks/graph checks. Read-only. "
            "Add --json for machine-readable output."
        ),
    )
    p_doctor.add_argument(
        "--hot-path",
        dest="hot_path",
        action="store_true",
        default=False,
        help=(
            "report `belief_touches` per-session inventory (#816): "
            "session_id, row count, max fire_idx. Bypasses the "
            "hooks/graph checks. Read-only; v1 is observational."
        ),
    )
    p_doctor.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        default=False,
        help=(
            "with --meta-beliefs, core-gate, or --repair-edges: emit JSON "
            "instead of human-readable output. No effect on other doctor "
            "sub-modes today."
        ),
    )
    p_doctor.add_argument(
        "--fix",
        dest="fix",
        action="store_true",
        default=False,
        help=(
            "with hooks scope: remove `aelf-*` hook entries whose program "
            "no longer resolves (#781). Custom shell hooks (non-`aelf-` "
            "basenames) are never touched. Combine with --dry-run to "
            "print what would be pruned without rewriting settings.json."
        ),
    )
    p_doctor.set_defaults(func=_cmd_doctor)


def _register_feedback_maintenance_parsers(sub: Any) -> None:
    p_sweep_feedback = sub.add_parser(
        "sweep-feedback",
        help=(
            "audit the deferred retrieval-exposure feedback queue (#191): "
            "report what the pre-#1162 sweeper would have applied. Changes "
            "no belief; pass --gc to drop the banked rows"
        ),
    )
    p_sweep_feedback.add_argument(
        "--grace-seconds", type=int, default=None,
        help=(
            "override grace window in seconds. Default: "
            "AELFRICE_IMPLICIT_FEEDBACK_GRACE_SECONDS env > "
            "[implicit_feedback] grace_window_seconds in .aelfrice.toml > "
            "1800"
        ),
    )
    p_sweep_feedback.add_argument(
        "--epsilon", type=float, default=None,
        help=(
            "override per-row alpha increment. Default: "
            "AELFRICE_IMPLICIT_FEEDBACK_EPSILON env > "
            "[implicit_feedback] epsilon in .aelfrice.toml > 0.05"
        ),
    )
    p_sweep_feedback.add_argument(
        "--limit", type=int, default=None,
        help="max queue rows to process per invocation (default 10000)",
    )
    p_sweep_feedback.add_argument(
        "--strict", action="store_true",
        help="exit non-zero on any exception (default: log + exit 0 for cron)",
    )
    p_sweep_feedback.add_argument(
        "--gc", action="store_true",
        help=(
            "delete the banked status='enqueued' rows this run reported "
            "on (#1162). The audit-only sweeper cannot act on these, so "
            "they are a record rather than pending work. Scoped to the "
            "audited rows, so --limit bounds the deletion and the report "
            "together; leaves 'applied' and 'cancelled' rows — the trail "
            "of sweeps that did run — alone. Idempotent"
        ),
    )
    p_sweep_feedback.set_defaults(func=_cmd_sweep_feedback)

    # Hidden: one-shot maintenance for pre-migration ghost-α rows
    # (rows whose alpha was inflated by a code path that no longer
    # exists, leaving no audit trail in feedback_history or
    # belief_corroborations). See aelfrice/clamp_ghosts.py.
    p_clamp_ghosts = sub.add_parser("clamp-ghosts", help=argparse.SUPPRESS)
    p_clamp_ghosts.add_argument(
        "--threshold", type=float, default=4.0,
        help="α floor above which a row is a ghost candidate (default: 4.0)",
    )
    p_clamp_ghosts.add_argument(
        "--target", type=float, default=4.0,
        help="α value to clamp matching rows down to (default: 4.0)",
    )
    p_clamp_ghosts.add_argument(
        "--apply", action="store_true",
        help="actually clamp (default: dry-run)",
    )
    p_clamp_ghosts.add_argument(
        "--limit", type=int, default=None,
        help="cap rows processed in one call (default: no cap)",
    )
    p_clamp_ghosts.add_argument(
        "--created-before", type=str, default=None,
        help=(
            "only consider rows with created_at strictly before this "
            "ISO-8601 timestamp (default: no cutoff)"
        ),
    )
    p_clamp_ghosts.set_defaults(func=_cmd_clamp_ghosts)


def _register_setup_parser(sub: Any) -> None:
    p_setup = sub.add_parser(
        "setup",
        help="install the UserPromptSubmit hook in the upstream auto-memory tool settings.json",
    )
    _add_hook_scope_args(p_setup)
    p_setup.add_argument(
        "--host", choices=SUPPORTED_HOSTS, default=DEFAULT_HOST,
        help=(
            "host to install hooks for. 'claude' (default) targets "
            "settings.json; 'codex' writes the portable aelfrice hook "
            "subset into $CODEX_HOME/hooks.json (else ~/.codex) and prints "
            "trust-approval guidance (#1052); 'antigravity' installs the "
            "aelfrice named hook into $ANTIGRAVITY_HOME/hooks.json (else "
            "~/.gemini/config) and skills under <antigravity_home>/skills/."
        ),
    )
    p_setup.add_argument(
        "--force", action="store_true",
        help=(
            "with --host codex or --host antigravity: replace an existing "
            "hooks.json that is unparseable instead of refusing. No effect "
            "on the claude host path."
        ),
    )
    p_setup.add_argument(
        "--codex-skills", dest="codex_skills",
        action=argparse.BooleanOptionalAction, default=True,
        help=(
            "with --host codex: also install the `$aelf-*` agent skills "
            "(the Codex port of the /aelf:* slash commands) into "
            "~/.agents/skills/. Default: ON. Pass --no-codex-skills to "
            "install hooks only. No effect on the claude host path."
        ),
    )
    p_setup.add_argument(
        "--command", default=None,
        help=(
            "hook command the upstream auto-memory tool will spawn. Default: auto-resolved "
            "absolute path to aelf-hook (project venv for project scope, "
            "$PATH for user scope)."
        ),
    )
    p_setup.add_argument(
        "--timeout", type=int, default=None,
        help=(
            "override the per-hook execution timeout, in seconds, for "
            "every installed entry (default: each hook's manifest-declared "
            "budget)"
        ),
    )
    p_setup.add_argument(
        "--status-message", default=None,
        help=(
            "status message the host shows while the hook runs; on the "
            "codex host it is written as the handler's statusMessage field"
        ),
    )
    p_setup.add_argument(
        "--no-statusline", action="store_true",
        help="skip the auto-install of the update-notifier statusline snippet",
    )
    p_setup.add_argument(
        "--transcript-ingest", dest="transcript_ingest",
        action=argparse.BooleanOptionalAction, default=True,
        help=(
            "wire the four transcript-logger hooks "
            "(UserPromptSubmit, Stop, PreCompact, PostCompact) so live "
            "conversation turns are captured to the per-project transcripts "
            "log and ingested at compaction boundaries. Default: ON. "
            "Pass --no-transcript-ingest to skip."
        ),
    )
    p_setup.add_argument(
        "--rebuilder", action="store_true",
        help=(
            "ALSO install the PreCompact bookkeeping entry for the "
            "context rebuilder's trigger mode. The rebuild block ships "
            "by default after compaction, on the SessionStart hook. "
            "Idempotent; coexists with all other hooks. "
            "Augment-mode only at v1.4.0; suppress mode is parked "
            "for v2.x."
        ),
    )
    p_setup.add_argument(
        "--commit-ingest", dest="commit_ingest",
        action=argparse.BooleanOptionalAction, default=True,
        help=(
            "install this repository's git post-commit hook (#1698). It "
            "runs in the background after each commit and stores nothing. "
            "Replaces the older PostToolUse:Bash entry. Default: ON. "
            "Pass --no-commit-ingest to skip."
        ),
    )
    p_setup.add_argument(
        "--claude-memory-mirror", dest="claude_memory_mirror",
        action=argparse.BooleanOptionalAction, default=True,
        help=(
            "wire the PostToolUse:Write|Edit|MultiEdit hook that mirrors the upstream auto-memory tool "
            "memory writes into the belief graph (#985). The hook is "
            "installed ON by default but stays INERT until you opt in via "
            "AELFRICE_MIRROR_CLAUDE_MEMORY=1 or [memory] "
            "mirror_claude_memory in .aelfrice.toml. "
            "Pass --no-claude-memory-mirror to skip installing it."
        ),
    )
    p_setup.add_argument(
        "--session-start", dest="session_start",
        action=argparse.BooleanOptionalAction, default=True,
        help=(
            "wire the SessionStart hook so each new host session "
            "opens with L0 locked beliefs already injected. "
            "Coexists with the UserPromptSubmit and transcript-ingest hooks. "
            "Default: ON. Pass --no-session-start to skip."
        ),
    )
    p_setup.add_argument(
        "--stop-hook", dest="stop_hook",
        action=argparse.BooleanOptionalAction, default=True,
        help=(
            "wire the Stop hook so each session-end prompts to lock the "
            "correction-class beliefs (see #582) and directive beliefs "
            "(see #1315) created in this session. Coexists with the "
            "transcript-ingest Stop entry. Default: ON. Pass "
            "--no-stop-hook to skip."
        ),
    )
    p_setup.add_argument(
        "--sessionstart-recap", dest="sessionstart_recap",
        action=argparse.BooleanOptionalAction, default=True,
        help=(
            "enable the SessionStart belief-write recap: if K belief writes "
            "occurred since the last session and K >= threshold (default 3), "
            "inject one `aelfrice: N beliefs written since last session` line "
            "into context. Default: ON. Pass --no-sessionstart-recap to "
            "disable (persisted in ~/.aelfrice/opt-out-hooks.json; "
            "AELFRICE_SESSIONSTART_RECAP=0 also disables per-shell). "
            "Threshold configurable via AELFRICE_SESSIONSTART_RECAP_THRESHOLD."
        ),
    )
    p_setup.add_argument(
        "--search-tool", dest="search_tool",
        action=argparse.BooleanOptionalAction, default=True,
        help=(
            "wire the PreToolUse:Grep|Glob|WebSearch|WebFetch hook so the "
            "agent's own local and web search "
            "queries first run against the per-project belief store and the "
            "results are injected as additionalContext, which the agent "
            "reads beside the tool's result and uses for its next step "
            "(#1646). Default: ON. Pass --no-search-tool to "
            "skip. See docs/design/search_tool_hook.md."
        ),
    )
    p_setup.add_argument(
        "--search-tool-bash", dest="search_tool_bash",
        action=argparse.BooleanOptionalAction, default=True,
        help=(
            "wire the PreToolUse:Bash hook so shell search commands "
            "(grep, rg, find, fd, ack) run against the per-project belief "
            "store before firing. Independent of --search-tool; either, "
            "both, or neither may be installed. Default: ON. Pass "
            "--no-search-tool-bash to skip. See "
            "docs/design/search_tool_hook.md § Bash extension."
        ),
    )
    p_setup.add_argument(
        "--lock-guard-edit", dest="lock_guard_edit",
        action=argparse.BooleanOptionalAction, default=True,
        help=(
            "wire the PreToolUse:Write|Edit|MultiEdit|NotebookEdit lock guard "
            "so file-edit calls targeting a prohibitive user lock are blocked "
            "before execution (#2041). Default: ON. Pass --no-lock-guard-edit "
            "to skip."
        ),
    )
    p_setup.add_argument(
        "--pre-issue-guard", dest="pre_issue_guard",
        action=argparse.BooleanOptionalAction, default=True,
        help=(
            "wire the PreToolUse:Bash duplicate-detection guard so that "
            "gh issue create calls are checked against open and closed "
            "issues and recent commits before filing. Blocks on Jaccard "
            "overlap >= 0.5 and prints the top candidates. Default: ON. "
            "Pass --no-pre-issue-guard to skip. Override per-call with "
            "ALLOW_DUP_ISSUE=1 or disable globally with "
            "AELFRICE_NO_PRE_ISSUE_GUARD=1."
        ),
    )
    p_setup.add_argument(
        "--agent-context", dest="agent_context",
        action=argparse.BooleanOptionalAction, default=True,
        help=(
            "wire the PreToolUse:Agent hook so dispatched subagent prompts "
            "carry the L0 locked beliefs (injected via updatedInput); auto "
            "mode and nested agent calls pass unchanged. Default: ON. Pass "
            "--no-agent-context to skip. Disable at runtime with "
            "AELFRICE_AGENT_CONTEXT=0."
        ),
    )
    p_setup.add_argument(
        "--subagent-stop", dest="subagent_stop",
        action=argparse.BooleanOptionalAction, default=True,
        help=(
            "wire the SubagentStop hook so dispatched subagent final reports "
            "are captured as agent_inferred beliefs tagged with agent_type "
            "and parent session_id (#1964). Default: ON. Pass "
            "--no-subagent-stop to skip. Disable at runtime with "
            "AELFRICE_CAPTURE_SUBAGENT_REPORTS=0."
        ),
    )
    p_setup.add_argument(
        "--migrate-to-uv", dest="migrate_to_uv",
        action="store_true", default=False,
        help=(
            "explicitly migrate a non-uv (pip/pipx/venv) aelfrice install to "
            "`uv tool install --force aelfrice` before writing hooks. Default: "
            "OFF (#1910)."
        ),
    )
    p_setup.set_defaults(func=_cmd_setup)


def _register_teardown_and_upgrade_parsers(sub: Any) -> None:
    # Hidden: install lifecycle, surfaced by docs not by --help.
    p_uninstall = sub.add_parser(
        "uninstall",
        help=argparse.SUPPRESS,
    )
    p_uninstall.add_argument(
        "--keep-db", action="store_true",
        help="leave ~/.aelfrice/memory.db untouched (safe default for review)",
    )
    p_uninstall.add_argument(
        "--purge", action="store_true",
        help=(
            "PERMANENTLY DELETE the brain-graph DB. Requires typing "
            "'PURGE' followed by [y] unless --yes is passed."
        ),
    )
    p_uninstall.add_argument(
        "--archive", default=None,
        help=(
            "encrypt the DB to this path with a password, then delete "
            "the original (requires: uv tool install \"aelfrice[archive]\")"
        ),
    )
    p_uninstall.add_argument(
        "--password-stdin", action="store_true",
        help="read archive password from stdin (no interactive prompt)",
    )
    p_uninstall.add_argument(
        "--yes", action="store_true",
        help=(
            "skip confirmation prompts (still requires --purge to be "
            "passed explicitly -- never auto-purges)"
        ),
    )
    p_uninstall.add_argument(
        "--keep-hook", action="store_true",
        help="do not run unsetup; leave the the upstream auto-memory tool hook in place",
    )
    p_uninstall.add_argument(
        "--settings-path", default=None,
        help=(
            "explicit settings.json for the unsetup half; without it "
            "every scope with hooks is cleaned"
        ),
    )
    p_uninstall.add_argument(
        "--host", choices=SUPPORTED_HOSTS, default=DEFAULT_HOST,
        help=(
            "host whose hook wiring the unsetup half removes. 'codex' "
            "removes the aelfrice entries from $CODEX_HOME/hooks.json "
            "(else ~/.codex) and the $aelf-* agent skills (#1136); "
            "'antigravity' removes the aelfrice hook and skills from "
            "$ANTIGRAVITY_HOME (else ~/.gemini/config); data disposition "
            "(--keep-db / --purge / --archive) is host-independent."
        ),
    )
    p_uninstall.set_defaults(func=_cmd_uninstall)

    # Hidden: statusline command target in settings.json. Not a verb humans invoke.
    p_statusline = sub.add_parser("statusline", help=argparse.SUPPRESS)
    p_statusline.add_argument(
        "--host",
        choices=SUPPORTED_HOSTS,
        default=DEFAULT_HOST,
        help="target agent host for upgrade command formatting",
    )
    p_statusline.set_defaults(func=_cmd_statusline)

    # Hidden: the orange statusline banner already prompts users when an
    # update is pending — direct CLI invocation is auxiliary.
    #
    # Renamed `upgrade` -> `upgrade-cmd` at #427 to read advisory (the
    # subcommand prints the upgrade command; it does NOT execute the
    # upgrade itself, since replacing the running package is unreliable).
    # `upgrade` stays as a deprecated alias for one minor — wired as a
    # second parser whose `func` prepends a stderr deprecation notice
    # before delegating to the canonical handler.
    p_upgrade = sub.add_parser(
        "upgrade-cmd",
        help=argparse.SUPPRESS,
    )
    p_upgrade.add_argument(
        "--check", action="store_true",
        help="only report status, do not print the upgrade command line",
    )
    p_upgrade.set_defaults(func=_cmd_upgrade)
    # Deprecated alias. Identical args; func wraps with a stderr notice.
    p_upgrade_alias = sub.add_parser(
        "upgrade",
        help=argparse.SUPPRESS,
    )
    p_upgrade_alias.add_argument(
        "--check", action="store_true",
        help="only report status, do not print the upgrade command line",
    )
    p_upgrade_alias.set_defaults(func=_cmd_upgrade_deprecated_alias)

    # Hidden: scriptable counterpart to setup. Humans use `aelf uninstall`.
    p_unsetup = sub.add_parser("unsetup", help=argparse.SUPPRESS)
    _add_hook_scope_args(p_unsetup)
    p_unsetup.add_argument(
        "--host", choices=SUPPORTED_HOSTS, default=DEFAULT_HOST,
        help=(
            "host to remove hooks from. 'codex' removes aelfrice-owned "
            "entries from $CODEX_HOME/hooks.json (#1052); 'antigravity' "
            "removes the aelfrice named hook and skills from "
            "$ANTIGRAVITY_HOME (else ~/.gemini/config)."
        ),
    )
    p_unsetup.add_argument(
        "--command", default=None,
        help=(
            "exact hook command string to remove. Default: remove every "
            f"entry whose command basename is {DEFAULT_HOOK_COMMAND!r} "
            "(matches both bare-name and absolute-path installs)."
        ),
    )
    p_unsetup.add_argument(
        "--transcript-ingest", dest="transcript_ingest",
        action=argparse.BooleanOptionalAction, default=True,
        help=(
            "remove the four transcript-logger entries "
            "(UserPromptSubmit, Stop, PreCompact, PostCompact). "
            "Default: ON. Pass --no-transcript-ingest to leave them in place."
        ),
    )
    p_unsetup.add_argument(
        "--rebuilder", action="store_true",
        help="also remove the rebuilder PreCompact hook entry.",
    )
    p_unsetup.add_argument(
        "--commit-ingest", dest="commit_ingest",
        action=argparse.BooleanOptionalAction, default=True,
        help=(
            "remove this repository's commit-ingest git hook block and any "
            "older PostToolUse:Bash commit-ingest entry. "
            "Default: ON. Pass --no-commit-ingest to leave them in place."
        ),
    )
    p_unsetup.add_argument(
        "--claude-memory-mirror", dest="claude_memory_mirror",
        action=argparse.BooleanOptionalAction, default=True,
        help=(
            "remove the PostToolUse claude-memory-mirror entry (#985). "
            "Default: ON. Pass --no-claude-memory-mirror to leave it in place."
        ),
    )
    p_unsetup.add_argument(
        "--session-start", dest="session_start",
        action=argparse.BooleanOptionalAction, default=True,
        help=(
            "remove the SessionStart hook entry. Default: ON. "
            "Pass --no-session-start to leave it in place."
        ),
    )
    p_unsetup.add_argument(
        "--stop-hook", dest="stop_hook",
        action=argparse.BooleanOptionalAction, default=True,
        help=(
            "remove the Stop hook entry (#582). Default: ON. "
            "Pass --no-stop-hook to leave it in place."
        ),
    )
    p_unsetup.add_argument(
        "--search-tool", dest="search_tool",
        action=argparse.BooleanOptionalAction, default=True,
        help=(
            "remove the PreToolUse:Grep|Glob|WebSearch|WebFetch search-tool "
            "hook entry. "
            "Default: ON. Pass --no-search-tool to leave it in place."
        ),
    )
    p_unsetup.add_argument(
        "--search-tool-bash", dest="search_tool_bash",
        action=argparse.BooleanOptionalAction, default=True,
        help=(
            "remove the PreToolUse:Bash search-tool-bash hook entry. "
            "Default: ON. Pass --no-search-tool-bash to leave it in place."
        ),
    )
    p_unsetup.add_argument(
        "--lock-guard-edit", dest="lock_guard_edit",
        action=argparse.BooleanOptionalAction, default=True,
        help=(
            "remove the PreToolUse:Write|Edit|MultiEdit|NotebookEdit "
            "lock-guard-edit hook entry. Default: ON. Pass "
            "--no-lock-guard-edit to leave it in place."
        ),
    )
    p_unsetup.add_argument(
        "--pre-issue-guard", dest="pre_issue_guard",
        action=argparse.BooleanOptionalAction, default=True,
        help=(
            "remove the PreToolUse:Bash pre-issue-guard hook entry. "
            "Default: ON. Pass --no-pre-issue-guard to leave it in place."
        ),
    )
    p_unsetup.add_argument(
        "--agent-context", dest="agent_context",
        action=argparse.BooleanOptionalAction, default=True,
        help=(
            "remove the PreToolUse:Agent agent-context hook entry. "
            "Default: ON. Pass --no-agent-context to leave it in place."
        ),
    )
    p_unsetup.add_argument(
        "--subagent-stop", dest="subagent_stop",
        action=argparse.BooleanOptionalAction, default=True,
        help=(
            "remove the SubagentStop subagent-stop hook entry. "
            "Default: ON. Pass --no-subagent-stop to leave it in place."
        ),
    )
    p_unsetup.set_defaults(func=_cmd_unsetup)


def _register_eval_parsers(sub: Any) -> None:
    # Hidden: CI regression target. Humans run via `python -m aelfrice.benchmark`
    # if needed.
    p_gate = sub.add_parser("gate", help=argparse.SUPPRESS)
    p_gate.add_argument(
        "gate_verb", nargs="?", default="list",
        help="verb: list (default). Future: ratify (read/write API).",
    )
    p_gate.add_argument(
        "--json", dest="gate_json", action="store_true",
        help="emit machine-readable JSON instead of plain text",
    )
    p_gate.set_defaults(func=_cmd_gate)

    p_bench = sub.add_parser("bench", help=argparse.SUPPRESS)
    p_bench.add_argument(
        "target", nargs="?", default=None,
        help=(
            "benchmark target: synthetic (default), verify-clean, "
            "longmemeval-score, mab, locomo, longmemeval, structmemeval, "
            "amabench, all. See benchmarks/README.md."
        ),
    )
    p_bench.add_argument(
        "--db", default=None,
        help=(
            "(synthetic only) path to an empty SQLite file to seed. "
            "Default: in-memory store (fully reproducible across runs)."
        ),
    )
    p_bench.add_argument(
        "--top-k", type=int, default=5,
        help="(synthetic only) retrieval depth for hit@k (default 5)",
    )
    # posterior-residual flags (Slice 1 of #151 eval harness).
    p_bench.add_argument(
        "--fixtures", dest="pr_fixtures", default=None, metavar="PATH",
        help=(
            "(posterior-residual) path to a JSONL fixture file. "
            "Default: benchmarks/posterior_ranking/fixtures/default.jsonl"
        ),
    )
    p_bench.add_argument(
        "--seeds", dest="pr_seeds", type=int, default=None, metavar="N",
        help="(posterior-residual) number of random seeds for multi-seed MRR run (default 5)",
    )
    p_bench.add_argument(
        "--mrr-threshold", dest="pr_mrr_threshold", type=float, default=None,
        metavar="F",
        help="(posterior-residual) MRR uplift pass threshold (default 0.05)",
    )
    p_bench.add_argument(
        "--ece-threshold", dest="pr_ece_threshold", type=float, default=None,
        metavar="F",
        help="(posterior-residual) ECE pass threshold (default 0.10)",
    )
    p_bench.add_argument(
        "--json", dest="pr_json", action="store_true",
        help="(posterior-residual) emit machine-readable JSON instead of human-readable text",
    )
    # `aelf bench all` flags — reproducibility harness (#437).
    p_bench.add_argument(
        "--out", dest="bench_out", default=None, metavar="PATH",
        help="(target=all) merged JSON report path. Required for target=all.",
    )
    p_bench.add_argument(
        "--canonical", dest="bench_canonical", action="store_true",
        help=(
            "(target=all) assert run matches CANONICAL_INVOCATIONS and "
            "write to v2.0.0.json. Mismatched cut → refused."
        ),
    )
    p_bench.add_argument(
        "--adapters", dest="bench_adapters", default=None, metavar="CSV",
        help="(target=all) comma-separated filter (mab,locomo,...).",
    )
    p_bench.add_argument(
        "--smoke", dest="bench_smoke", action="store_true",
        help="(target=all) run SMOKE_INVOCATIONS instead of canonical.",
    )
    p_bench.set_defaults(func=_cmd_bench)

    # `aelf eval` — relevance-calibration harness (#365 R4 Phase B).
    # Operator-facing alias of `audit_rebuild_log.py --calibrate-corpus`.
    p_eval = sub.add_parser(
        "eval",
        help=(
            "run relevance-calibration harness (P@K / ROC-AUC / "
            "Spearman ρ) on a synthetic corpus"
        ),
    )
    p_eval.add_argument(
        "--corpus", dest="eval_corpus", default=None, type=Path,
        metavar="PATH",
        help=(
            "JSONL corpus with (query, known_belief_content, "
            "noise_belief_contents) rows. Default: the repo-checkout "
            "synthetic corpus (not in the wheel; required for wheel "
            "installs)."
        ),
    )
    p_eval.add_argument(
        "--k", dest="eval_k", type=int, default=10,
        help="K for P@K (default 10).",
    )
    p_eval.add_argument(
        "--seed", dest="eval_seed", type=int, default=0,
        help="deterministic seed for noise-belief shuffle (default 0).",
    )
    p_eval.add_argument(
        "--json", dest="eval_json", action="store_true",
        help="emit machine-readable JSON instead of text block.",
    )
    p_eval.set_defaults(func=_cmd_eval)

    # Hidden: `aelf label` — interactive corpus-row labelling driver
    # (#859, enabler for #819's operator-time hand-labelling). Consumes
    # a stub-row JSONL (id, query, beliefs[]) and emits schema-valid
    # output rows with gold_top_k + labeller_note. Hidden because it's
    # an operator/dev tooling surface, not a workflow verb.
    p_label = sub.add_parser("label", help=argparse.SUPPRESS)
    p_label.add_argument(
        "module",
        help="corpus module name (e.g. rerank_relevance). Used in the startup log line; not written into output rows (module grouping is by output path).",
    )
    p_label.add_argument(
        "--input", dest="input", required=True,
        help="stub-row JSONL with id, query, beliefs[]",
    )
    p_label.add_argument(
        "--output", dest="output", required=True,
        help="destination JSONL; append-only, created if missing",
    )
    p_label.add_argument(
        "--resume", dest="resume", action="store_true",
        help="skip stub ids already present in --output",
    )
    p_label.add_argument(
        "--k", dest="k", type=int, default=10,
        help="default k for rows that omit it (default 10)",
    )
    p_label.add_argument(
        "--no-ordering", dest="no_ordering", action="store_true",
        help="never prompt for gold_ordering",
    )
    p_label.set_defaults(func=_cmd_label)


def _register_export_and_telemetry_parsers(sub: Any) -> None:
    # Hidden: invoked by the CwdChanged hook (HOME repo). Pre-loads the
    # active project's SQLite + OS page caches so the next aelf call
    # pays only the second-hit cost. Silent no-op for unknown / denied
    # paths, debounced to 60s per project. Issue #137.
    p_project_warm = sub.add_parser("project-warm", help=argparse.SUPPRESS)
    p_project_warm.add_argument(
        "path", help="path to warm; resolved to a project root by aelfrice",
    )
    p_project_warm.add_argument(
        "--debounce", type=int, default=None,
        help=(
            "override the debounce window in seconds "
            f"(default {_PROJECT_WARM_DEBOUNCE})"
        ),
    )
    p_project_warm.set_defaults(func=_cmd_project_warm)

    # Hidden: advanced telemetry verb. Invoked by the SessionEnd hook in the
    # HOME repo. Computes per-session deltas from the active store and appends
    # one v=1 row to ~/.aelfrice/telemetry.jsonl. Silent on missing session_id
    # (logs to stderr, exits 0). Issue #140.
    p_session_delta = sub.add_parser("session-delta", help=argparse.SUPPRESS)
    p_session_delta.add_argument(
        "--id", dest="session_id", default=None,
        help="the upstream auto-memory tool session id to compute telemetry for",
    )
    p_session_delta.add_argument(
        "--telemetry-path", dest="telemetry_path", default=None,
        help=(
            "path to the telemetry JSONL file "
            "(default: ~/.aelfrice/telemetry.jsonl)"
        ),
    )
    p_session_delta.set_defaults(func=_cmd_session_delta)

    p_export_canvas = sub.add_parser("export-canvas", help=argparse.SUPPRESS)
    p_export_canvas.add_argument(
        "query", nargs="?", default="",
        help="keyword query for seed selection (omit when using --seed-id)",
    )
    p_export_canvas.add_argument(
        "--seed-id", action="append", default=[], dest="seed_id",
        help="explicit seed belief id (repeatable; bypasses BM25 seed selection)",
    )
    p_export_canvas.add_argument(
        "--k", type=int, default=3,
        help="BM25 seed fanout when --seed-id not given (default 3)",
    )
    p_export_canvas.add_argument(
        "--depth", type=int, default=2,
        help="max BFS hop depth (default 2)",
    )
    p_export_canvas.add_argument(
        "--budget", type=int, default=32,
        help="total expansion-node budget (default 32)",
    )
    p_export_canvas.add_argument(
        "--fanout", type=int, default=8,
        help="max edges expanded per frontier entry (default 8)",
    )
    p_export_canvas.add_argument(
        "--out", default="-",
        help="output path (default '-' for stdout)",
    )
    p_export_canvas.set_defaults(func=_cmd_export_canvas)

    # #630 — Obsidian vault exporter. Two disclaimers MUST appear in the
    # help text verbatim (proposal acceptance criterion):
    #   1. Obsidian's graph view doesn't scale.
    #   2. Obsidian's graph is untyped.
    # The disclaimer strings live in aelfrice.obsidian_export so the
    # README, CLI help, and end-of-run NOTE lines all read from the
    # same source and can't drift.
    from aelfrice.obsidian_export import (
        DEFAULT_MAX_NOTES as _OBS_DEFAULT_MAX,
        EDGE_TYPE_DISCLAIMER as _OBS_EDGE_DISC,
        HARD_MAX_NOTES as _OBS_HARD_MAX,
        PERF_DISCLAIMER as _OBS_PERF_DISC,
    )
    p_export_obsidian = sub.add_parser(
        "export-obsidian",
        help="export the belief graph to an Obsidian vault as Markdown notes",
        description=(
            "Export the belief graph to an Obsidian vault as Markdown "
            "notes with typed-edge YAML front-matter.\n\n"
            f"PERFORMANCE DISCLAIMER: {_OBS_PERF_DISC}\n\n"
            f"EDGE-TYPE DISCLAIMER: {_OBS_EDGE_DISC}"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_export_obsidian.add_argument(
        "vault",
        help="path to the Obsidian vault root (the 'aelfrice/' subdir is "
             "wiped and rewritten on each run)",
    )
    p_export_obsidian.add_argument(
        "--scope", choices=("all", "recent", "query"), default="all",
        help="selection mode (default: all)",
    )
    p_export_obsidian.add_argument(
        "--query", default=None,
        help="BM25 seed query (required when --scope query)",
    )
    p_export_obsidian.add_argument(
        "--neighborhood-hops", type=int, default=1, dest="neighborhood_hops",
        help="BFS expansion depth from BM25 seeds (--scope query; default 1)",
    )
    p_export_obsidian.add_argument(
        "--k", type=int, default=8,
        help="BM25 seed fanout for --scope query (default 8)",
    )
    p_export_obsidian.add_argument(
        "--max-notes", type=int, default=None, dest="max_notes",
        help=(
            f"cap on notes written (default {_OBS_DEFAULT_MAX}; "
            f"hard ceiling {_OBS_HARD_MAX}; pass --force to exceed)"
        ),
    )
    p_export_obsidian.add_argument(
        "--force", action="store_true",
        help=(
            f"required to exceed the {_OBS_HARD_MAX}-note hard ceiling; "
            "exists to prevent accidentally dumping a 50k-belief store "
            "into a vault Obsidian can't render"
        ),
    )
    p_export_obsidian.set_defaults(func=_cmd_export_obsidian)

    p_tail = sub.add_parser(
        "tail",
        help="live-tail the per-turn hook injection audit log",
    )
    p_tail.add_argument(
        "--filter", action="append", default=None, metavar="key=value",
        help=(
            "filter records: hook=user_prompt_submit | "
            "hook=session_start | lane=L0 | lane=L1. Repeatable; all "
            "filters must match (AND)."
        ),
    )
    p_tail.add_argument(
        "--since", default=None, metavar="DUR",
        help=(
            "backfill records from the last DUR (e.g. 30s, 5m, 2h, 1d) "
            "before tailing live"
        ),
    )
    p_tail.add_argument(
        "--no-blob", dest="no_blob", action="store_true",
        help="suppress per-belief snippet bodies (just header + ids)",
    )
    p_tail.add_argument(
        "--no-follow", dest="no_follow", action="store_true",
        help="dump current audit contents once and exit (no live tail)",
    )
    p_tail.set_defaults(func=_cmd_tail)

    p_scan_deriv = sub.add_parser(
        "scan-derivation",
        help=(
            "N-gram Jaccard similarity gate against a reference document. "
            "Exits 0=clean, 1=matched, 2=reference unreadable."
        ),
    )
    p_scan_deriv.add_argument(
        "--reference",
        default=None,
        metavar="PATH",
        help="path to the reference document to compare against (required)",
    )
    p_scan_deriv.add_argument(
        "--threshold",
        type=float,
        default=0.6,
        metavar="FLOAT",
        help="Jaccard similarity threshold above which an input is flagged (default: 0.6)",
    )
    p_scan_deriv.add_argument(
        "--n",
        type=int,
        default=3,
        metavar="INT",
        help="N-gram width in words (default: 3)",
    )
    p_scan_deriv.add_argument(
        "paths",
        nargs="*",
        metavar="PATH",
        help=(
            "files to check; pass '-' to read stdin. "
            "If omitted, reads stdin as a single input."
        ),
    )
    p_scan_deriv.set_defaults(func=_cmd_scan_derivation)

    # #875: cadence shadow-evaluation scoring. Hidden — research / R&D
    # tooling for #749 campaign, not a daily workflow verb.
    p_cadence_score = sub.add_parser("cadence-score", help=argparse.SUPPRESS)
    p_cadence_score.add_argument(
        "--project",
        default=None,
        metavar="PATH",
        help="project root (default: current directory)",
    )
    p_cadence_score.add_argument(
        "--session",
        default=None,
        metavar="SESSION_ID",
        help="filter to one session_id (default: aggregate all sessions)",
    )
    p_cadence_score.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="emit a single JSON object instead of the human-readable report",
    )
    p_cadence_score.set_defaults(func=_cmd_cadence_score)


def _add_hook_scope_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--scope", choices=list(_VALID_SCOPES), default=None,
        help=(
            "settings.json scope. Default: auto -- 'project' if cwd has a "
            ".venv matching the active interpreter, else 'user'."
        ),
    )
    parser.add_argument(
        "--project-root", default=None,
        help="project root for --scope project (default: current directory)",
    )
    parser.add_argument(
        "--settings-path", default=None,
        help=(
            "explicit settings.json path; overrides --scope and "
            "--project-root when set"
        ),
    )


_UPDATE_CHECK_SKIP_CMDS: Final[frozenset[str]] = frozenset(
    {"upgrade-cmd", "upgrade", "uninstall", "statusline"}
)

# #1429: the options the Codex host path actually reads. `aelf setup
# --host codex` consults only `--host`, `--force`, `--codex-skills`, and
# `--status-message` (written as each handler's Codex `statusMessage`
# field since #1812); `aelf unsetup --host codex` consults only `--host`. Every other option
# the shared parser accepts is a Claude-host option that the Codex
# executor drops on the floor, so an explicitly supplied one is refused
# (exit 2) before anything on disk moves, rather than accepted and
# discarded behind exit 0. Ratified 2026-08-12: refuse the whole
# inapplicable set, with no per-option exemption — an accepted option that
# does nothing is a false green even when the outcome happens to coincide
# with what the caller wanted. Making these options take effect on the
# Codex host is separate work, and stays gated on a Codex host.
_CODEX_APPLICABLE_DESTS: Final[dict[str, frozenset[str]]] = {
    "setup": frozenset({
        "host", "force", "codex_skills", "status_message", "commit_ingest",
    }),
    "unsetup": frozenset({"host", "commit_ingest"}),
}

_ANTIGRAVITY_APPLICABLE_DESTS: Final[dict[str, frozenset[str]]] = {
    "setup": frozenset({"host", "force", "no_statusline"}),
    "unsetup": frozenset({"host"}),
}

_HOST_APPLICABLE_DESTS: Final[dict[str, dict[str, frozenset[str]]]] = {
    CODEX_HOST: _CODEX_APPLICABLE_DESTS,
    ANTIGRAVITY_HOST: _ANTIGRAVITY_APPLICABLE_DESTS,
}


def _subparser_map(
    action: argparse.Action,
) -> dict[str, argparse.ArgumentParser]:
    """The name -> parser map of a subparsers action; empty for any other.

    Duck-typed on `choices` rather than on `argparse._SubParsersAction`,
    which is private: a value-constrained option (`--host`, `--scope`)
    carries a sequence there, and only the subparsers action a mapping to
    parsers.
    """
    raw: object = getattr(action, "choices", None)
    if not isinstance(raw, dict):
        return {}
    entries = cast("dict[object, object]", raw)
    return {
        str(name): sub
        for name, sub in entries.items()
        if isinstance(sub, argparse.ArgumentParser)
    }


def _iter_parser_actions(
    parser: argparse.ArgumentParser,
) -> list[argparse.Action]:
    """Every action of `parser`, including those of its subparsers.

    argparse exposes no public accessor for the action list, hence
    `_actions`.
    """
    found: list[argparse.Action] = []
    for action in parser._actions:  # noqa: SLF001 — no public accessor
        found.append(action)
        for child in _subparser_map(action).values():
            found.extend(_iter_parser_actions(child))
    return found


def _subcommand_parser(
    parser: argparse.ArgumentParser, cmd: str
) -> argparse.ArgumentParser | None:
    """The subparser registered for `cmd`, or None if there is none."""
    for action in parser._actions:  # noqa: SLF001 — no public accessor
        sub = _subparser_map(action).get(cmd)
        if sub is not None:
            return sub
    return None


def _option_dests(parser: argparse.ArgumentParser) -> dict[str, str]:
    """Map dest -> first option string for every real option of `parser`.

    `--help` is excluded: it prints and exits before dispatch, so it is
    neither applicable nor inapplicable to a host.
    """
    dests: dict[str, str] = {}
    for action in parser._actions:  # noqa: SLF001 — no public accessor
        if not action.option_strings:
            continue
        if action.dest in ("help", argparse.SUPPRESS):
            continue
        dests.setdefault(action.dest, action.option_strings[0])
    return dests


def codex_inapplicable_options(
    parser: argparse.ArgumentParser, cmd: str
) -> dict[str, str]:
    """Map dest -> option string for the options `cmd`'s Codex path ignores.

    Derived from the live parser rather than a hand-kept list, so an option
    added to `setup` or `unsetup` later falls under the #1429 gate the
    moment it is registered instead of silently escaping it.

    A subcommand the gate does not cover has no inapplicable options, not
    every option: only `setup` and `unsetup` have a Codex path that
    discards a read set, so returning the whole option list for, say,
    `doctor` would be a claim this function cannot make.
    """
    if cmd not in _CODEX_APPLICABLE_DESTS:
        return {}
    sub = _subcommand_parser(parser, cmd)
    if sub is None:
        return {}
    applicable = _CODEX_APPLICABLE_DESTS[cmd]
    return {
        dest: opt
        for dest, opt in _option_dests(sub).items()
        if dest not in applicable
    }


def _explicitly_supplied_dests(argv: Sequence[str]) -> frozenset[str]:
    """The dests `argv` sets, ignoring every *action* default.

    Re-parses `argv` with a throwaway parser whose action defaults are all
    `argparse.SUPPRESS`, so no option reaches the namespace unless the
    caller supplied it. argparse does the matching, which means an
    `--opt=value` form or an unambiguous prefix abbreviation counts exactly
    as it counted in the real parse — a literal scan of `argv` would miss
    both.

    `SUPPRESS` does not reach `set_defaults`, so the result is not only
    what the caller typed: `_explicitly_supplied_dests(["setup", "--host",
    "codex"])` returns `cmd`, `func` and `host`. Neither `cmd` nor `func`
    is an option dest, so neither can match an entry in
    `codex_inapplicable_options` and produce a false refusal — the bare
    `--host codex` omission control is what pins that. A caller comparing
    this set against anything other than an option dest has to exclude
    them itself.
    """
    probe = build_parser()
    for action in _iter_parser_actions(probe):
        action.default = argparse.SUPPRESS
    return frozenset(vars(probe.parse_args(list(argv))))


def _typed_spelling(
    action: argparse.Action, argv: Sequence[str], fallback: str
) -> str:
    """The option string the caller actually typed for `action`.

    `_option_dests` keys each dest to its first registered spelling, which
    for an `argparse.BooleanOptionalAction` is the positive one. A caller
    who typed `--no-statusline` would otherwise be told the command
    refuses `--statusline`, an option they never wrote. argparse has
    already accepted `argv` by the time this runs, so an abbreviation here
    is one argparse itself resolved.
    """
    tokens = [tok.split("=", 1)[0] for tok in argv]
    for token in tokens:
        if token in action.option_strings:
            return token
    for token in tokens:
        if not token.startswith("--"):
            continue
        matches = [
            opt for opt in action.option_strings if opt.startswith(token)
        ]
        if len(matches) == 1:
            return matches[0]
    return fallback


def _setup_home_refusal() -> str | None:
    """The refusal `aelf setup` prints for a `$HOME` it won't write under,
    or None (#1812).

    For every host, setup writes under your home folder: the Claude
    settings and slash commands, files under `~/.aelfrice` such as the
    Claude auto-install opt-out, and the Codex skills. Python reads that
    folder from `$HOME`, so an empty value puts those files under `/`, and
    a relative one, such as one that starts with `~`, puts them under the
    folder you run setup in. Setup refuses both, whatever `$CODEX_HOME`
    holds. An unset `$HOME` isn't refused here: Python then reads the
    password database, as Codex does. On Windows, Python reads the home
    folder from `USERPROFILE`, so nothing is refused there.
    """
    if os.name == "nt":  # pragma: no cover - Windows
        return None
    home = os.environ.get("HOME")
    if home is None or home.startswith("/"):
        return None
    what = (
        "$HOME is empty"
        if home == ""
        else f"$HOME is {home!r}, which isn't an absolute path"
    )
    return (
        f"setup failed: aelf setup: {what}. Setup writes under your home folder, so set "
        "HOME to an absolute path and run setup again; nothing was written"
    )


def _codex_option_rejection(
    parser: argparse.ArgumentParser,
    cmd: str | None,
    args: argparse.Namespace,
    argv: Sequence[str],
) -> str | None:
    """The #1429 refusal text for `argv`, or None if there is nothing to
    refuse. Pure: it reads the parser and the argv, and changes no state.
    """
    host = host_of(args)
    applicable_by_cmd = _HOST_APPLICABLE_DESTS.get(host)
    if applicable_by_cmd is None or cmd not in applicable_by_cmd:
        return None
    applicable = applicable_by_cmd[cmd]
    sub = _subcommand_parser(parser, cmd)
    if sub is None:
        return None
    inapplicable = {
        dest: opt
        for dest, opt in _option_dests(sub).items()
        if dest not in applicable
    }
    supplied = _explicitly_supplied_dests(argv)
    actions = {a.dest: a for a in sub._actions if a.option_strings}  # noqa: SLF001
    offenders = sorted(
        _typed_spelling(actions[dest], argv, opt) if dest in actions else opt
        for dest, opt in inapplicable.items()
        if dest in supplied
    )
    if not offenders:
        return None
    every: list[str] = list(_option_dests(sub).values())
    refused = set(inapplicable.values())
    accepted = sorted(opt for opt in every if opt not in refused)
    return (
        f"{cmd} --host {host}: refusing {', '.join(offenders)} — the {host} "
        f"host path never reads these options, so accepting them would "
        f"discard them silently (#1429). Nothing was changed. "
        f"`aelf {cmd} --host {host}` accepts only {', '.join(accepted)}; "
        f"re-run without the rest."
    )


# Commands that already mutate or tear down settings.json themselves.
# Running auto-install before them would either be a wasted no-op
# (setup re-writes the same entries) or actively wrong (uninstall is
# about to remove them). Doctor explicitly inspects on-disk state and
# should see what is there, not what auto-install would write.
_AUTO_INSTALL_SKIP_CMDS: Final[frozenset[str]] = frozenset(
    {"setup", "unsetup", "uninstall", "doctor"}
)


def _maybe_emit_update_banner(cmd: str | None) -> None:
    """Print a one-line orange notice on stderr if an update is pending.

    Skipped for commands that already speak about updates themselves
    (`aelf upgrade`, `aelf uninstall`, `aelf statusline`) so we do not
    double-print or stomp on machine-readable output.
    """
    if cmd in _UPDATE_CHECK_SKIP_CMDS:
        return
    if _update_check_disabled():
        return
    status = _read_update_cache()
    if not status.update_available:
        return
    print(
        f"\x1b[38;5;208m{_format_update_banner(status.latest)}\x1b[0m",
        file=sys.stderr,
    )


def main(argv: Sequence[str] | None = None, out: object = None) -> int:
    """CLI entry point. Returns process exit code.

    `argv` lets tests pass synthetic args; defaults to sys.argv[1:].
    `out` lets tests capture stdout; defaults to sys.stdout.

    Two things happen for free on every invocation:
      1. A TTL-gated background update check is fired (detached
         subprocess, never blocks).
      2. After the command runs, if the cache says an update is
         available, an orange banner is printed to stderr.

    Both are skipped if AELF_NO_UPDATE_CHECK is set, and the banner
    is skipped for commands that already handle update messaging
    themselves (upgrade / uninstall / statusline).

    ``--advanced`` flag
    -------------------
    ``aelf --advanced`` (or ``aelf --help --advanced``) prints the full help
    output including subcommands that are hidden from the default ``--help``
    view (those registered with ``help=argparse.SUPPRESS``).  ``--advanced``
    is a *help-modifier* flag: it is consumed before argparse sees the rest of
    the argv, and always results in help being printed then a clean exit (0).
    """
    ensure_utf8_streams()
    # Pinned here, at entry, because `TextIOWrapper.reconfigure` refuses
    # to change the encoding once anything has read from the stream.
    ensure_utf8_stdin()
    if out is None:
        out = sys.stdout

    # Pre-scan argv for --advanced *before* building the parser.  We consume
    # the flag here rather than registering it with argparse so that it can
    # coexist naturally with --help / -h without argparse complaining about
    # conflicting actions.
    effective_argv: list[str] = list(argv) if argv is not None else sys.argv[1:]
    show_advanced = "--advanced" in effective_argv
    if show_advanced:
        adv_parser = build_parser(show_advanced=True)
        # Print full help to *out* (not stdout) so tests can capture it.
        adv_parser.print_help(file=out)  # type: ignore[arg-type]
        print("", file=out)  # type: ignore[arg-type]
        return 0

    parser = build_parser()
    args = parser.parse_args(effective_argv)
    cmd = getattr(args, "cmd", None)
    # #1429: an option the codex host path never reads must fail here —
    # ahead of the auto-installer, the update check, and every executor —
    # so the refusal is provably before any filesystem mutation.
    codex_rejection = _codex_option_rejection(parser, cmd, args, effective_argv)
    if codex_rejection is not None:
        print(codex_rejection, file=sys.stderr)
        return 2
    if cmd == "setup":
        # #1812: ahead of the update check and every host's executor, so
        # setup writes nothing under a home folder it refuses.
        # #1957: share one uv tool dir probe across preflight and executor.
        args._uv_bin_dir_cache = {}  # noqa: SLF001
        home_refusal = _setup_home_refusal()
        if home_refusal is not None:
            print(_doctor_text(home_refusal), file=sys.stderr)
            return 1
        try:
            input_refusal = _setup_input_refusal(args)
        except _UvMigrationSkipped as exc:
            # Ahead of the auto-installer and the update check too, so
            # the skipped run writes nothing.
            print(_doctor_text(exc.notice), file=sys.stderr)
            return 0
        if input_refusal is not None:
            print(_doctor_text(input_refusal), file=sys.stderr)
            return 1
    if cmd not in _AUTO_INSTALL_SKIP_CMDS:
        # Idempotent post-upgrade hook installer (#623). Gated on a
        # version stamp at ~/.aelfrice/installed-manifest-version, so
        # the happy path on subsequent invocations is a single stat +
        # short file read. Honors AELFRICE_NO_AUTO_INSTALL=1. Never
        # raises — failure is logged to stderr and the command runs
        # regardless.
        auto_install_at_cli_entry(installed_version=_AELFRICE_VERSION)
    if not _update_check_disabled() and cmd not in _UPDATE_CHECK_SKIP_CMDS:
        # Fire-and-forget: cache TTL gates duplicate work, never blocks.
        maybe_check_for_update_async()
    try:
        code = int(args.func(args, out))
    except ReadOnlyStoreUnavailable as exc:
        # #1416: a read command pointed at a store that cannot be opened
        # even `mode=ro`. One actionable line, not a traceback.
        print(f"aelf {cmd}: {exc}", file=sys.stderr)
        code = 1
    except StoreMarkerError as exc:
        # #1796: a `[store]` marker that names no usable store. Falling
        # back would write this folder's beliefs to the shared store.
        print(f"aelf {cmd}: {exc}", file=sys.stderr)
        code = 2
    except GitLookupTimeoutError as exc:
        # #2087: git rev-parse timed out and could not safely resolve repo.
        print(f"aelf {cmd}: {exc}", file=sys.stderr)
        code = 1
    finally:
        if hasattr(args, "_uv_bin_dir_cache"):
            delattr(args, "_uv_bin_dir_cache")
    # Emitted on the failure path too: a store this binary cannot open is
    # one of the likelier moments for "a newer aelfrice is available" to
    # be the actionable next step, and suppressing the banner exactly
    # there is an asymmetry nothing else in this function has.
    _maybe_emit_update_banner(cmd)
    return code
