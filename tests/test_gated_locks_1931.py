"""Tests for issue #1931: Phase 0 gated lock delivery on prompt 2+."""
from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from aelfrice.category import DEFAULT_LOCK_NONE, CategoryTrigger
from aelfrice.hook import (
    ENV_GATED_LOCKS,
    is_gated_locks_enabled,
    session_start,
    user_prompt_submit,
)
from aelfrice.hook_audit import UserPromptSubmitConfig, load_user_prompt_submit_config
from aelfrice.lock_triggers import prompt_override_scope
from aelfrice.models import (
    BELIEF_FACTUAL,
    LOCK_NONE,
    LOCK_USER,
    ORIGIN_USER_STATED,
    Belief,
)
from aelfrice.retrieval import last_lane_telemetry, retrieve, retrieve_v2
from aelfrice.store import MemoryStore
from aelfrice.user_locks import USER_SCOPE_ATTR, USER_SCOPE_VALUE

pytestmark = pytest.mark.timeout(180)

_SCRIPTS_DIR = Path(sys.executable).parent
_CMD_TIMEOUT = 60


def _script(name: str) -> str:
    for suffix in ("", ".exe", ".cmd", ".bat"):
        candidate = _SCRIPTS_DIR / f"{name}{suffix}"
        if candidate.exists():
            return str(candidate)
    raise AssertionError(f"console script {name} missing in {_SCRIPTS_DIR}")


def _mk_belief(
    bid: str,
    content: str,
    *,
    locked: bool = False,
    belief_type: str = BELIEF_FACTUAL,
    lock_trigger: str | None = None,
    user_scope: bool = False,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> Belief:
    b = Belief(
        id=bid,
        content=content,
        content_hash=hashlib.sha1(content.encode("utf-8")).hexdigest(),
        alpha=alpha,
        beta=beta,
        type=belief_type,
        lock_level=LOCK_USER if locked else LOCK_NONE,
        locked_at="2026-12-01T00:00:00Z" if locked else None,
        created_at="2026-12-01T00:00:00Z",
        last_retrieved_at=None,
        origin=ORIGIN_USER_STATED,
        lock_trigger=lock_trigger,
    )
    if user_scope:
        setattr(b, USER_SCOPE_ATTR, USER_SCOPE_VALUE)
    return b


def _env(tmp_path: Path, name: str = "store") -> dict[str, str]:
    root = tmp_path / name
    (root / "home").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    for k in [k for k in env if k.startswith(("AELFRICE_", "AELF_"))]:
        del env[k]
    env.pop("ANTHROPIC_API_KEY", None)
    env.update(
        HOME=str(root / "home"),
        AELFRICE_DB=str(root / "memory.db"),
        AELFRICE_USER_DB=str(root / "user" / "memory.db"),
        AELFRICE_TRANSCRIPTS_DIR=str(root / "transcripts"),
        AELFRICE_CORE_GATE_BACKGROUND="0",
        AELF_NO_UPDATE_CHECK="1",
    )
    return env


def _run(
    env: dict[str, str], *argv: str, stdin: str | None = None, cwd: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [_script(argv[0]), *argv[1:]],
        env=env,
        input=stdin,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=_CMD_TIMEOUT,
        cwd=str(cwd) if cwd is not None else env["HOME"],
        check=False,
    )


def _ups(
    env: dict[str, str],
    session_id: str,
    prompt: str,
    *,
    transcript_path: Path | None = None,
) -> str:
    payload: dict[str, object] = {
        "hook_event_name": "UserPromptSubmit",
        "session_id": session_id,
        "prompt": prompt,
        "cwd": env["HOME"],
    }
    if transcript_path is not None:
        payload["transcript_path"] = str(transcript_path)
    proc = _run(env, "aelf-hook", stdin=json.dumps(payload))
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def _ss(env: dict[str, str], session_id: str, *, source: str = "startup") -> str:
    proc = _run(
        env,
        "aelf-session-start-hook",
        stdin=json.dumps({
            "hook_event_name": "SessionStart",
            "session_id": session_id,
            "source": source,
            "cwd": env["HOME"],
        }),
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def test_gated_locks_config_default_off_and_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(ENV_GATED_LOCKS, raising=False)
    empty = tmp_path / "empty"
    empty.mkdir()
    assert UserPromptSubmitConfig().gated_locks is False
    assert is_gated_locks_enabled(start=empty) is False

    toml_path = empty / ".aelfrice.toml"
    toml_path.write_text(
        "[user_prompt_submit_hook]\ngated_locks = true\n", encoding="utf-8",
    )
    assert load_user_prompt_submit_config(start=empty).gated_locks is True
    assert is_gated_locks_enabled(start=empty) is True

    monkeypatch.setenv(ENV_GATED_LOCKS, "0")
    assert is_gated_locks_enabled(start=empty) is False

    monkeypatch.setenv(ENV_GATED_LOCKS, "1")
    toml_path.write_text(
        "[user_prompt_submit_hook]\ngated_locks = false\n", encoding="utf-8",
    )
    assert is_gated_locks_enabled(start=empty) is True

    toml_path.write_text(
        '[user_prompt_submit_hook]\ngated_locks = "yes"\n', encoding="utf-8",
    )
    monkeypatch.delenv(ENV_GATED_LOCKS, raising=False)
    err = io.StringIO()
    assert load_user_prompt_submit_config(start=empty, stderr=err).gated_locks is False
    assert "gated_locks" in err.getvalue()


def test_keyword_matcher_small_store_and_rare_stem_df_threshold(tmp_path: Path) -> None:
    small = MemoryStore(str(tmp_path / "small.db"))
    try:
        small.insert_belief(_mk_belief("L1", "Always validate database migrations first", locked=True))
        small.insert_belief(_mk_belief("F1", "Use sqlite for local storage"))
        res_match = retrieve_v2(
            small,
            "Validating migration script before release",
            gate_locks=True,
            trigger_prompt="Validating migration script before release",
        )
        assert "L1" in res_match.locked_ids
        assert [b.id for b in res_match.beliefs if b.id == "L1"] == ["L1"]

        res_miss = retrieve_v2(
            small,
            "Reviewing CSS button styling rules",
            gate_locks=True,
            trigger_prompt="Reviewing CSS button styling rules",
        )
        assert "L1" not in res_miss.locked_ids
        assert "L1" not in [b.id for b in res_miss.beliefs]
    finally:
        small.close()

    # N = 20 active beliefs -> max_df = floor(0.10 * 20) = 2.
    # "quokka" appears in 4/20 (20% > 10%) so it does NOT count as a rare stem;
    # "cobalt" and "turbine" appear in 1/20 (5% <= 10%) so both count.
    large = MemoryStore(str(tmp_path / "large.db"))
    try:
        large.insert_belief(
            _mk_belief("L_RARE", "Inspect quokka cobalt turbine gauges", locked=True),
        )
        for i in range(3):
            large.insert_belief(_mk_belief(f"Q{i}", f"quokka telemetry sample {i}"))
        for i in range(16):
            large.insert_belief(_mk_belief(f"F{i}", f"generic background note {i}"))
        # 1 common ("quokka", df=4 > 2) + 1 rare ("cobalt", df=1 <= 2) => NOT pinned!
        res_one_rare = retrieve_v2(
            large,
            "Check the quokka cobalt reading now",
            gate_locks=True,
            trigger_prompt="Check the quokka cobalt reading now",
        )
        assert "L_RARE" not in res_one_rare.locked_ids
        # Competed in L1 as an ordinary candidate and matched there:
        assert "L_RARE" in [b.id for b in res_one_rare.beliefs]
        assert last_lane_telemetry().locked == 0

        # 2 rare stems ("cobalt" and "turbine") => pinned in L0!
        res_two_rare = retrieve_v2(
            large,
            "Check the cobalt turbine reading now",
            gate_locks=True,
            trigger_prompt="Check the cobalt turbine reading now",
        )
        assert "L_RARE" in res_two_rare.locked_ids
        assert res_two_rare.beliefs[0].id == "L_RARE"
        assert last_lane_telemetry().locked == 1

        # Stems < 3 chars ("go", "db") must not count toward the 2-stem bar.
        large.insert_belief(_mk_belief("L_SHORT", "go db cobalt", locked=True))
        res_short = retrieve_v2(
            large,
            "go db cobalt check",
            gate_locks=True,
            trigger_prompt="go db cobalt check",
        )
        assert "L_SHORT" not in res_short.locked_ids
    finally:
        large.close()


def test_category_matcher_respects_enabled_flag_and_ignores_always_on(
    tmp_path: Path,
) -> None:
    store = MemoryStore(str(tmp_path / "cat.db"))
    try:
        b_kw = _mk_belief("L_KW", "Keep changelog entries short", locked=True)
        b_ao = _mk_belief("L_AO", "Always preserve copyright headers", locked=True)
        store.insert_belief(b_kw)
        store.insert_belief(b_ao)
        store.upsert_category(
            name="release-docs",
            always_on=False,
            trigger_json=CategoryTrigger(keywords=("changelog",)).to_json(),
            default_lock=DEFAULT_LOCK_NONE,
        )
        store.upsert_category(
            name="repo-rules",
            always_on=True,
            trigger_json=CategoryTrigger(keywords=("copyright",)).to_json(),
            default_lock=DEFAULT_LOCK_NONE,
        )
        store.assign_belief_to_category(b_kw.id, "release-docs")
        store.assign_belief_to_category(b_ao.id, "repo-rules")

        prompt = "Update the changelog for v6 release"
        # Categories disabled => category matcher does not pin L_KW.
        res_off = retrieve_v2(
            store,
            prompt,
            gate_locks=True,
            trigger_prompt=prompt,
            category_config={"belief_categories": {"enabled": False}},
        )
        assert "L_KW" not in res_off.locked_ids

        # Categories enabled => keyword_hit pins L_KW; always_on does NOT pin L_AO.
        res_on = retrieve_v2(
            store,
            prompt,
            gate_locks=True,
            trigger_prompt=prompt,
            category_config={"belief_categories": {"enabled": True}},
        )
        assert "L_KW" in res_on.locked_ids
        assert "L_AO" not in res_on.locked_ids
        assert "L_AO" not in [b.id for b in res_on.beliefs]
    finally:
        store.close()


def test_triggered_2043_locks_stay_governed_by_explicit_trigger(tmp_path: Path) -> None:
    store = MemoryStore(str(tmp_path / "trig.db"))
    try:
        trig_missed = _mk_belief(
            "L_TRIG",
            "Verify staging migration checksums before cutover",
            locked=True,
            lock_trigger='{"actions":[],"keywords":["deploy"]}',
        )
        store.insert_belief(trig_missed)
        store.upsert_category(
            name="migrations",
            always_on=False,
            trigger_json=CategoryTrigger(keywords=("migration",)).to_json(),
            default_lock=DEFAULT_LOCK_NONE,
        )
        store.assign_belief_to_category(trig_missed.id, "migrations")

        # Prompt shares 3 rare stems ("staging", "migration", "checksums") and
        # matches category keyword "migration", yet misses "deploy" trigger!
        prompt = "Verify staging migration checksums right now"
        res_miss = retrieve_v2(
            store,
            prompt,
            gate_locks=True,
            trigger_prompt=prompt,
            category_config={"belief_categories": {"enabled": True}},
        )
        assert "L_TRIG" not in res_miss.locked_ids
        assert "L_TRIG" not in [b.id for b in res_miss.beliefs]

        # When the #2043 trigger fires, it is pinned.
        fire_prompt = "Deploy to production now"
        res_fire = retrieve_v2(
            store,
            fire_prompt,
            gate_locks=True,
            trigger_prompt=fire_prompt,
        )
        assert "L_TRIG" in res_fire.locked_ids
        assert "L_TRIG" in [b.id for b in res_fire.beliefs]
    finally:
        store.close()


def test_unpinned_locks_free_budget_and_user_locks_compete_in_l1(tmp_path: Path) -> None:
    store = MemoryStore(str(tmp_path / "budget.db"))
    try:
        # Repo lock with 0 overlap to query -> unpinned, frees budget.
        pad = " ".join(["zebrafish"] * 25)
        repo_lock = _mk_belief("L_REPO", f"Never touch legacy {pad}", locked=True)
        store.insert_belief(repo_lock)
        # User-scope lock with 1 matching term -> unpinned, enters L1 via score_lock_relevance.
        user_match = _mk_belief(
            "L_USER_ONE",
            "Use pytest on remote workers",
            locked=True,
            user_scope=True,
        )
        # User-scope lock with >= 2 rare stems for the pinning test (0 overlap
        # with the pytest-only query below).
        user_pinned = _mk_belief(
            "L_USER_PIN",
            "Always inspect release benchmarks carefully",
            locked=True,
            user_scope=True,
        )
        # Non-locked relevant belief that would be crowded out without gating.
        rel = _mk_belief(
            "F_REL",
            "Pytest remote worker fixtures use offline wheels",
            locked=False,
        )
        store.insert_belief(rel)

        # Prompt matches "pytest" (1 stem on L_USER_ONE) and not "benchmarks"/"zebrafish".
        prompt = "How should we invoke pytest today?"
        with prompt_override_scope(prompt):
            ungated = retrieve_v2(
                store, prompt, budget=120, user_locks=[user_match, user_pinned], gate_locks=False,
            )
            gated = retrieve_v2(
                store, prompt, budget=120, user_locks=[user_match, user_pinned], gate_locks=True,
            )
        assert set(ungated.locked_ids) == {"L_REPO", "L_USER_ONE", "L_USER_PIN"}
        assert gated.locked_ids == []
        gated_ids = [b.id for b in gated.beliefs]
        assert "L_USER_ONE" in gated_ids
        assert "F_REL" in gated_ids
        assert "L_REPO" not in gated_ids
        assert "L_USER_PIN" not in gated_ids

        # When prompt shares >= 2 stems with L_USER_PIN and only 1 with L_USER_ONE,
        # L_USER_PIN is pinned in locked_ids while L_USER_ONE competes via L1.
        pin_prompt = "Inspect release benchmarks for pytest"
        gated_pin = retrieve_v2(
            store,
            pin_prompt,
            budget=200,
            user_locks=[user_match, user_pinned],
            gate_locks=True,
            trigger_prompt=pin_prompt,
        )
        assert gated_pin.locked_ids == ["L_USER_PIN"]
        assert "L_USER_ONE" in [b.id for b in gated_pin.beliefs]
        assert last_lane_telemetry().locked == 1
    finally:
        store.close()


def test_user_prompt_submit_prompt1_vs_prompt2_and_other_callers_unchanged(
    tmp_path: Path,
) -> None:
    env = _env(tmp_path, "e2e")
    env[ENV_GATED_LOCKS] = "1"
    # Enable belief_categories with an always_on category to also test
    # _apply_category_boost doesn't pull unpinned locks into extras.
    Path(env["HOME"], ".aelfrice.toml").write_text(
        "[belief_categories]\nenabled = true\n", encoding="utf-8",
    )

    store = MemoryStore(env["AELFRICE_DB"])
    try:
        unrelated_lock = _mk_belief(
            "L_UNREL", "Never bypass code signing on releases", locked=True,
        )
        matched_lock = _mk_belief(
            "L_MATCH", "Always inspect postgres indexes before adding joins", locked=True,
        )
        ao_lock = _mk_belief(
            "L_AO_HOOK", "Keep commit subjects imperative", locked=True,
        )
        hit = _mk_belief(
            "F_SQL", "SQLite queries run faster with covering indexes", locked=False,
        )
        store.insert_belief(unrelated_lock)
        store.insert_belief(matched_lock)
        store.insert_belief(ao_lock)
        store.insert_belief(hit)
        store.upsert_category(
            name="always",
            always_on=True,
            trigger_json=CategoryTrigger().to_json(),
            default_lock=DEFAULT_LOCK_NONE,
        )
        store.assign_belief_to_category(ao_lock.id, "always")
    finally:
        store.close()

    # SessionStart (startup and compact) still emits all unconditional locks.
    ss_startup = _ss(env, "sess-1", source="startup")
    assert unrelated_lock.content in ss_startup
    assert matched_lock.content in ss_startup
    assert ao_lock.content in ss_startup

    ss_compact = _ss(env, "sess-1", source="compact")
    assert unrelated_lock.content in ss_compact
    assert matched_lock.content in ss_compact

    # Prompt 1 (<session-start> sub-block): still emits all unconditional locks.
    # Avoid matching `hit` ("SQLite ... covering indexes") on prompt 1 so #1960
    # skip-seen does not suppress `hit` on prompt 2 under shipped defaults.
    out_p1 = _ups(env, "sess-1", "Check server latency telemetry please")
    assert "<session-start>" in out_p1
    assert unrelated_lock.content in out_p1
    assert matched_lock.content in out_p1

    # Prompt 2 with transcript containing L_UNREL words: raw prompt only governs
    # keyword matching, so L_UNREL and L_AO_HOOK are NOT sent; F_SQL IS sent.
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text(
        json.dumps({"role": "user", "content": "bypass code signing on releases"}) + "\n",
        encoding="utf-8",
    )
    out_p2 = _ups(
        env,
        "sess-1",
        "Check sqlite covering indexes performance",
        transcript_path=transcript,
    )
    assert "<session-start>" not in out_p2
    assert unrelated_lock.content not in out_p2
    assert ao_lock.content not in out_p2
    assert hit.content in out_p2

    # Prompt 3 matching >= 2 stems of L_MATCH re-sends L_MATCH verbatim.
    out_p3 = _ups(env, "sess-1", "Should we inspect postgres indexes now?")
    assert matched_lock.content in out_p3
    assert unrelated_lock.content not in out_p3

    # Non-UserPromptSubmit callers remain unaffected even with AELFRICE_GATED_LOCKS=1:
    # 1. retrieve() default gate_locks=False (used by aelf search / PreToolUse / rebuild_v14)
    old_db = os.environ.get("AELFRICE_DB")
    old_flag = os.environ.get(ENV_GATED_LOCKS)
    try:
        os.environ["AELFRICE_DB"] = env["AELFRICE_DB"]
        os.environ[ENV_GATED_LOCKS] = "1"
        s_check = MemoryStore(env["AELFRICE_DB"])
        try:
            direct = retrieve(s_check, "Check sqlite query performance")
            direct_ids = {b.id for b in direct}
            assert {"L_UNREL", "L_MATCH", "L_AO_HOOK"}.issubset(direct_ids)
        finally:
            s_check.close()
    finally:
        if old_db is None:
            os.environ.pop("AELFRICE_DB", None)
        else:
            os.environ["AELFRICE_DB"] = old_db
        if old_flag is None:
            os.environ.pop(ENV_GATED_LOCKS, None)
        else:
            os.environ[ENV_GATED_LOCKS] = old_flag

    # 2. Subagent PreToolUse (aelf-agent-context-hook) still emits all locks.
    agent_proc = _run(
        env,
        "aelf-agent-context-hook",
        stdin=json.dumps({
            "hook_event_name": "PreToolUse",
            "session_id": "sess-1",
            "tool_name": "Agent",
            "tool_input": {"prompt": "Check sqlite query performance"},
            "cwd": env["HOME"],
        }),
    )
    assert agent_proc.returncode == 0, agent_proc.stderr
    assert unrelated_lock.content in agent_proc.stdout
    assert matched_lock.content in agent_proc.stdout

    # Flag OFF preserves sending all unconditional locks on prompt 2+.
    env_off = dict(env)
    env_off[ENV_GATED_LOCKS] = "0"
    _ups(env_off, "sess-off", "Initial prompt for off-flag check")
    out_off_p2 = _ups(env_off, "sess-off", "Check sqlite covering indexes performance")
    assert unrelated_lock.content in out_off_p2
    assert matched_lock.content in out_off_p2


def test_user_lock_share_still_caps_lane_matched_user_locks(tmp_path: Path) -> None:
    env = _env(tmp_path, "share")
    env[ENV_GATED_LOCKS] = "1"
    env["AELFRICE_USER_LOCK_SHARE"] = "0.05"
    env["AELFRICE_RETRIEVAL_TOKEN_BUDGET"] = "2500"

    repo = MemoryStore(env["AELFRICE_DB"])
    repo_pad = "calibration step details " * 25
    for i in range(16):
        repo.insert_belief(
            _mk_belief(f"F{i:02d}", f"Alpha pipeline note {i} {repo_pad}end", locked=False)
        )
    repo.close()

    Path(env["AELFRICE_USER_DB"]).parent.mkdir(parents=True, exist_ok=True)
    ustore = MemoryStore(env["AELFRICE_USER_DB"])
    ustore.insert_belief(
        _mk_belief(
            "U_LONG",
            "Alpha " + ("userrule " * 140) + "end",
            locked=True,
        )
    )
    ustore.close()

    # Prompt 1 initializes session; prompt 2 matches 1 word ("alpha") so U_LONG
    # enters via L1 score_lock_relevance, and with repo hits filling the room
    # user_lock_share=0.05 cuts U_LONG without shedding repo hits.
    _ups(env, "sess-share", "Start session for user lock share check")
    out_p2 = _ups(env, "sess-share", "Inspect alpha pipeline details please")
    assert "U_LONG" in out_p2  # listed in cut-lock overflow line
    assert ("userrule " * 20) not in out_p2  # full content cut by user_lock_share
    assert "Alpha pipeline note" in out_p2


def test_kind_compression_keeps_lane_matched_lock_verbatim(tmp_path: Path) -> None:
    env = _env(tmp_path, "kind")
    env[ENV_GATED_LOCKS] = "1"
    store = MemoryStore(env["AELFRICE_DB"])
    lock_text = "Never drop database tables without a backup. Second sentence stays verbatim too."
    note_text = "Factual database table sizing note. Second sentence should be compressed away."
    store.insert_belief(_mk_belief("L_TWO", lock_text, locked=True))
    store.insert_belief(_mk_belief("F_TWO", note_text, locked=False))
    store.close()

    _ups(env, "sess-kind", "Start session for kind compression test")
    # Shares only 1 rare stem (for "tables") < 2, so L_TWO enters via L1 lane, not pinned.
    out_p2 = _ups(env, "sess-kind", "Check tables structure in storage")
    assert lock_text in out_p2
    assert "Second sentence should be compressed away" not in out_p2


def test_inprocess_user_prompt_submit_gates_locks_on_prompt_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "inproc.db"
    user_db = tmp_path / "user.db"
    monkeypatch.setenv("AELFRICE_DB", str(db_path))
    monkeypatch.setenv("AELFRICE_USER_DB", str(user_db))
    monkeypatch.setenv(ENV_GATED_LOCKS, "1")
    monkeypatch.setenv("AELFRICE_CORE_GATE_BACKGROUND", "0")
    monkeypatch.setenv("AELF_NO_UPDATE_CHECK", "1")
    monkeypatch.chdir(tmp_path)

    store = MemoryStore(str(db_path))
    store.insert_belief(_mk_belief("L1", "Never force push main branch", locked=True))
    store.insert_belief(_mk_belief("F1", "Widgets render inside canvas panels", locked=False))
    store.close()

    out1, out2 = io.StringIO(), io.StringIO()
    err1, err2 = io.StringIO(), io.StringIO()
    ss_out = io.StringIO()
    assert session_start(
        stdin=io.StringIO(json.dumps({"session_id": "s-inproc", "cwd": str(tmp_path)})),
        stdout=ss_out,
        stderr=io.StringIO(),
    ) == 0
    assert "Never force push main branch" in ss_out.getvalue()

    assert user_prompt_submit(
        stdin=io.StringIO(json.dumps({
            "session_id": "s-inproc",
            "prompt": "Initialize session prompt one",
            "cwd": str(tmp_path),
        })),
        stdout=out1,
        stderr=err1,
    ) == 0
    assert "Never force push main branch" in out1.getvalue()

    assert user_prompt_submit(
        stdin=io.StringIO(json.dumps({
            "session_id": "s-inproc",
            "prompt": "How do widgets render inside canvas panels?",
            "cwd": str(tmp_path),
        })),
        stdout=out2,
        stderr=err2,
    ) == 0
    assert "Never force push main branch" not in out2.getvalue()
    assert "Widgets render inside canvas panels" in out2.getvalue()
