"""#1551: the bounds are wired into every block the hooks emit.

`test_hook_injection_ceiling.py` drives the pure functions. Deleting the
call that applies either of them left that whole module green, and the
suite with it, because nothing there went through a hook. These tests
drive the hooks and assert on captured stdout.

Three emit sites carry the same envelope and all three are exercised:

* `user_prompt_submit`'s retrieval branch;
* its `elif gate_skip:` branch, reached when the #674 prompt-shape gate
  refuses BM25 on a session's first prompt — a first prompt under 12
  characters, an acknowledgement. On shipped defaults that is routine,
  and it was unbounded: 17,201 estimated tokens from 300 user locks of
  159 characters — `"lockword "` plus the 150 of padding `_seed` is asked
  for — against a 6,000-token ceiling, with nothing on stderr. Re-derive
  with `uv run python scripts/measure_block_ceiling.py --gate-skip`,
  which seeds the same fixture and disables the ceiling;
  <!-- derived: scripts/measure_block_ceiling.py#gate_skip_tokens_300_locks_150 = 17201 -->
* `session_start`, likewise unbounded.

The drop policy under test: **both bounds stop at `lock="user"` until
the locks alone overflow.** Every lock survives the per-belief cap and the
token ceiling's shed order. Since #1639 the whole fire's stdout is also
bounded, at 9,500 characters, and when the locks alone do not fit that
bound the trailing ones are cut whole and named in the block's final line
with a pointer to `aelf locked`. Before #1639 such a block was emitted over
the ceiling with a note on stderr, which the host then cut to a
2,000-character preview (https://code.claude.com/docs/en/hooks.md). The
fixtures #1639 resized keep their locks inside the bound on purpose, so the
trim under test falls on the lane each test is about, and they check each
lock by its rendered element rather than its id -- the overflow line names
a cut lock's id too. The 60-lock fixtures left unchanged overflow the bound
and exercise the cut-and-name path as well as the lane they test.

Fixture sizes are literals, sized by `scripts/measure_block_ceiling.py`
against the shipped ceiling rather than derived from it. Nothing here
reads `AELFRICE_HOOK_BLOCK_CEILING`; it is deleted from the environment
so an exported value cannot change a result.
"""
from __future__ import annotations

import io
import json
import re
from pathlib import Path

import pytest

from aelfrice.hook import (
    AUDIT_HOOK_SESSION_START,
    AUDIT_HOOK_USER_PROMPT_SUBMIT,
    CLOSE_TAG,
    OPEN_TAG,
    SESSION_START_CLOSE_TAG,
    SESSION_START_OPEN_TAG,
    _audit_path_for_db,
    _audit_tokens_from_block,
    _cap_belief_content,
    user_prompt_submit_telemetry_path,
    read_hook_audit,
    read_user_prompt_submit_telemetry,
    session_start,
    user_prompt_submit,
)
from aelfrice.models import BELIEF_FACTUAL, LOCK_NONE, LOCK_USER, Belief
from aelfrice.rebuild_log import _rebuild_log_dir_for_db
from aelfrice.session_ring import read_ring_state
from aelfrice.store import MemoryStore
from tests.core_evidence import record_core_evidence_for_store

_CEILING_ENV = "AELFRICE_HOOK_BLOCK_CEILING"

# The shipped ceiling, as a literal. A fixture derived from
# `HOOK_BLOCK_TOKEN_CEILING` would follow the constant if someone raised
# it and prove nothing; `test_shipped_constants_are_pinned` guards the
# value itself.
_CEILING = 6000

_WORD = "banana"
_PROMPT = f"tell me everything about the {_WORD} please"
# Under `_MIN_PROMPT_LEN` (12), so `_should_skip_bm25` returns
# ("trivial:short") and the hook takes the `elif gate_skip:` emit path.
_GATED_PROMPT = "ok"


@pytest.fixture(autouse=True)
def _pin_ceiling_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(_CEILING_ENV, raising=False)


def _mk(
    bid: str,
    content: str,
    *,
    locked: bool = False,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> Belief:
    return Belief(
        id=bid,
        content=content,
        content_hash=f"h_{bid}",
        alpha=alpha,
        beta=beta,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_USER if locked else LOCK_NONE,
        locked_at="2026-04-26T00:00:00Z" if locked else None,
        created_at="2026-04-26T00:00:00Z",
        last_retrieved_at=None,
    )


def _seed(
    db: Path,
    *,
    n_locks: int = 0,
    lock_chars: int = 150,
    n_core: int = 0,
    core_chars: int = 200,
    core_matches_prompt: bool = False,
    n_hits: int = 0,
    hit_chars: int = 400,
    n_long: int = 0,
    long_chars: int = 5_000,
    n_long_locks: int = 0,
    long_lock_chars: int = 5_000,
) -> tuple[list[str], list[str], list[str]]:
    """Seed a store and return `(lock_ids, core_ids, hit_ids)`.

    A `<core>` belief is one that qualifies on posterior: alpha 4, beta 1
    is mu 0.8 over alpha+beta 5, clearing `_CORE_MIN_POSTERIOR` (2/3) and
    `_CORE_MIN_ALPHA_BETA` (4). Core beliefs are not locked, so they are
    what the ceiling is allowed to drop.

    `core_matches_prompt` puts `_WORD` in the core content, so the same
    belief is both a `<core>` entry and a BM25 hit for `_PROMPT`. That is
    the shape #1547's dedupe collapses: the `<core>` entry renders
    verbatim and the hit renders as a `seen` pointer to it, in one
    envelope.

    `n_long` adds unlocked retrieval hits of `long_chars` characters,
    appended to `hit_ids`. They exist so a fixture can put a belief over
    `BELIEF_CONTENT_CHAR_CAP` into the emitted set: below the cap
    `_cap_belief_content` is the identity, and a fixture on which it is
    the identity cannot tell a call site that applies it from one that
    does not.

    `n_long_locks` is the other half of that, and it is a separate knob
    for a separate mutant. `_cap_belief_content` takes a `locked=`
    exemption, and a store whose locks are all short cannot tell a caller
    that passes it from one that does not — every lock is returned
    unchanged either way. These locks are over the cap, so the exemption
    is load-bearing on them.
    """
    lock_ids: list[str] = []
    core_ids: list[str] = []
    hit_ids: list[str] = []
    store = MemoryStore(str(db))
    try:
        for i in range(n_locks):
            bid = f"L{i:031d}"
            store.insert_belief(
                _mk(bid, "lockword " + "q" * lock_chars, locked=True)
            )
            lock_ids.append(bid)
        for i in range(n_core):
            bid = f"C{i:031d}"
            store.insert_belief(
                _mk(
                    bid,
                    (f"{_WORD} core fact " if core_matches_prompt
                     else "coreword ") + "w" * core_chars,
                    alpha=4.0,
                    beta=1.0,
                )
            )
            core_ids.append(bid)
        for i in range(n_hits):
            bid = f"H{i:031d}"
            # #2023: a distinct prefix per hit, as the hook drops a hit
            # whose rendered text repeats an earlier one.
            store.insert_belief(
                _mk(bid, f"{i:03d} {_WORD} fact " + "z" * hit_chars)
            )
            hit_ids.append(bid)
        for i in range(n_long):
            bid = f"B{i:031d}"
            # Term-dense, not padded with filler. BM25 penalises document
            # length, so a long belief carrying the query term once ranks
            # below every short one and is the first thing the ceiling
            # drops — which takes it straight back out of the emitted set
            # the caller seeded it to reach.
            unit = f"{_WORD} fact "
            store.insert_belief(
                _mk(bid, (unit * (long_chars // len(unit) + 1))[:long_chars])
            )
            hit_ids.append(bid)
        for i in range(n_long_locks):
            bid = f"K{i:031d}"
            store.insert_belief(
                _mk(bid, "lockword " + "p" * long_lock_chars, locked=True)
            )
            lock_ids.append(bid)
        record_core_evidence_for_store(store)
    finally:
        store.close()
    return lock_ids, core_ids, hit_ids


def _fire_ups(
    tmp_path: Path,
    db: Path,
    monkeypatch: pytest.MonkeyPatch,
    prompt: str = _PROMPT,
    session_id: str = "s1",
) -> tuple[str, str]:
    monkeypatch.setenv("AELFRICE_DB", str(db))
    sout, serr = io.StringIO(), io.StringIO()
    payload = json.dumps(
        {
            "session_id": session_id,
            "transcript_path": "/dev/null",
            "cwd": str(tmp_path),
            "hook_event_name": "UserPromptSubmit",
            "prompt": prompt,
        }
    )
    rc = user_prompt_submit(
        stdin=io.StringIO(payload), stdout=sout, stderr=serr
    )
    assert rc == 0
    # The hook fails soft, so an exception anywhere inside it becomes a
    # stderr trace and rc 0 — indistinguishable from a small block.
    assert "Traceback" not in serr.getvalue(), serr.getvalue()
    return sout.getvalue(), serr.getvalue()


def _packed_ids(db: Path, session_id: str) -> set[str]:
    """Ids of the hits the retrieval branch packed, before the ceiling ran.

    `_emit_user_prompt_submit_rebuild_log` is handed the same `hits` list the
    ceiling then filters into `emitted_hits`, and records every member as a
    `packed` candidate. So this set is exactly what a sum over `hits` charges,
    read off a surface that is not the one under test.
    """
    path = _rebuild_log_dir_for_db(db) / f"{session_id}.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(records) == 1, records
    return {
        c["belief_id"] for c in records[0]["candidates"]
        if c["decision"] == "packed"
    }


def _fire_session_start(
    tmp_path: Path,
    db: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[str, str]:
    monkeypatch.setenv("AELFRICE_DB", str(db))
    sout, serr = io.StringIO(), io.StringIO()
    payload = json.dumps(
        {
            "session_id": "s-start",
            "transcript_path": "/dev/null",
            "cwd": str(tmp_path),
            "hook_event_name": "SessionStart",
        }
    )
    rc = session_start(stdin=io.StringIO(payload), stdout=sout, stderr=serr)
    assert rc == 0
    assert "Traceback" not in serr.getvalue(), serr.getvalue()
    return sout.getvalue(), serr.getvalue()


def _only_audit_row(db: Path, hook: str) -> dict[str, object]:
    """The single audit row this fire wrote for `hook`."""
    rows = [
        r for r in read_hook_audit(_audit_path_for_db(db))
        if r.get("hook") == hook
    ]
    assert len(rows) == 1, [r.get("hook") for r in rows]
    return rows[0]


def _assert_audit_row_is_the_emitted_block(
    db: Path, hook: str, out: str
) -> None:
    """The eighth accounting surface: `rendered_block` and `tokens`.

    Seven surfaces charge the emitted set — `beliefs[]`, `n_beliefs`,
    `injection_events`, the session ring, `belief_touches`, the #1382
    ledger, the `feedback_history` exposure row and `total_chars`. The
    audit record's own two fields were not among them, and both are read
    downstream: `hook_tail._render_record` prints `tokens` in the header
    line directly above the `beliefs[]` list, and
    `benchmarks/order_policy_movable_bound.py` and
    `benchmarks/two_tier_render_bound.py` both replay `rendered_block` as
    the block the model saw. Each emit site keeps
    the trimmed body only by assigning `_write_memory_block`'s outcome
    back over `body`, and `rendered_block=body` is that assignment's
    ONLY consumer at all three sites — so deleting it moved nothing
    except this record, and left the whole suite byte-identical while
    the row stored the pre-trim block and derived `tokens` from it.
    That is verbatim the over-report #1551 is filed on: the audit
    records the overrun.

    The pair is asserted rather than the token count alone, because
    `tokens` is `len(block) // 4` rounded up and a 1-3 character
    difference does not move it.
    """
    row = _only_audit_row(db, hook)
    assert row["rendered_block"] == out
    assert row["tokens"] == _audit_tokens_from_block(out)


# ---------------------------------------------------------------------------
# user_prompt_submit — the retrieval branch
# ---------------------------------------------------------------------------


def test_ups_ceiling_sheds_core_before_the_prompts_own_hits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ceiling sheds prompt-independent content first.

    `<locked>`, `<core>` and `<recent-work>` are emitted above the
    per-turn hits, so a dropper that pops the body's tail takes the hits
    the prompt selected and keeps the `<core>` pool the prompt had no part
    in choosing — `<core>` is ranked by corroboration and posterior, and
    neither consults the prompt.

    10 locks, not the 50 this fixture used before #1639: 50 locks of 150
    characters no longer fit the 9,500-character payload bound, so the
    trim would cut locks rather than exercise the lane order under test.
    Measured by firing this fixture through `user_prompt_submit` on the
    #1639 branch: untrimmed (`AELFRICE_HOOK_BLOCK_CEILING=0`) the block
    carries 7/20 hits and 20/20 core; bounded, 7/20 hits and 5/20 core,
    every lock kept.

    The control arm is the same store with `AELFRICE_HOOK_BLOCK_CEILING=0`,
    so what a hit lane of this store looks like untrimmed is measured
    rather than transcribed, and the shipped arm is compared against it.
    The three assertions are one expression, so no half can go dead: the
    trim must have run, the hit lane must be untouched by it, and the
    `<core>` lane must be where the bytes came from. A tail-first dropper
    fails the second, a dropper that fires on nothing fails the first.
    """
    cap_dir = tmp_path / "ceiling"
    ctl_dir = tmp_path / "control"
    cap_dir.mkdir()
    ctl_dir.mkdir()
    # 7 hits (~3,300 chars) + 10 locks (~1,900 chars) fit well inside the
    # 9,500-char payload bound at the 2,400-token hook budget, so adding 20
    # `<core>` beliefs (~5,200 chars) forces the dropper to shed `<core>`
    # without exhausting `<core>` and spilling into the prompt's own hits.
    _, core_ids, hit_ids = _seed(
        cap_dir / "ceiling.db",
        n_locks=10, lock_chars=150,
        n_core=20, core_chars=200,
        n_hits=7, hit_chars=400,
    )
    # A second store with identical contents in its own dir so both arms
    # share the same session_id (keeping #2042 exploration deterministic)
    # while writing separate session-start state and exposure rows.
    _seed(
        ctl_dir / "control.db",
        n_locks=10, lock_chars=150,
        n_core=20, core_chars=200,
        n_hits=7, hit_chars=400,
    )

    monkeypatch.setenv(_CEILING_ENV, "0")
    control, control_err = _fire_ups(
        ctl_dir, ctl_dir / "control.db", monkeypatch, session_id="s-same"
    )
    assert control_err == "", control_err
    monkeypatch.delenv(_CEILING_ENV, raising=False)
    out, err = _fire_ups(
        cap_dir, cap_dir / "ceiling.db", monkeypatch, session_id="s-same"
    )

    dropped = re.search(r"dropped (\d+) belief element", err)
    control_hits = [b for b in hit_ids if b in control]
    control_core = [b for b in core_ids if b in control]
    assert control_hits and control_core, control[:2_000]
    assert {
        "trim_ran": bool(dropped) and int(dropped.group(1)) > 0,
        "hits": [b for b in hit_ids if b in out],
        "core_shed": len([b for b in core_ids if b in out]) < len(control_core),
    } == {
        "trim_ran": True,
        "hits": control_hits,
        "core_shed": True,
    }, (err, len(out), len(control))


def test_ups_retrieval_branch_trims_to_the_ceiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "memory.db"
    # 20 locks, not 60: since #1639 the payload bound is 9,500 characters
    # and 60 locks of 150 no longer fit it, so this fixture would test the
    # lock cut rather than the hit trim. 20 fit and leave the hits over.
    lock_ids, _, hit_ids = _seed(
        db, n_locks=20, lock_chars=150, n_hits=20, hit_chars=400
    )
    out, err = _fire_ups(tmp_path, db, monkeypatch)

    # Under #1639 the payload bound (2,375 tokens of room) is tighter than
    # the token ceiling, so `<= _CEILING` holds untrimmed and proves
    # nothing. What must hold here is that the locks fit and none is cut.
    assert "user lock(s) did not fit" not in out
    assert len(out) <= 9_500
    assert "dropped" in err
    # Framing intact and no element half-removed.
    assert OPEN_TAG in out and CLOSE_TAG in out
    assert out.count("<belief ") == out.count("</belief>")
    # Every lock survived; some retrieval hits did not.
    # The rendered element, not the id: since #1639 the overflow line
    # names every lock it cut, so a bare id match would count a cut lock
    # as present and hide a dropper that cuts locks before hits.
    assert [b for b in lock_ids if f'<belief id="{b}"' not in out] == []
    assert any(b not in out for b in hit_ids)


def test_ups_notes_a_malformed_ceiling_on_the_hooks_own_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The malformed-value note has to reach the operator's stderr.

    `resolve_block_ceiling` writes it only when handed a stream, and
    `_write_memory_block` is the one caller that holds one. Dropping the
    `stderr=` argument there leaves the rest of this file and all of
    `test_hook_injection_ceiling.py` green — the ceiling still falls back
    to the default, so the trim still runs — while the note the fallback
    exists to raise goes nowhere a user looks. A typo that silently
    removed the only bound on the injected block is the failure
    `resolve_block_ceiling` was written to prevent, and `-1` used to do
    exactly that.

    The store is over its limit too, so one fire proves the fallback
    took effect and not merely that a string was printed.
    """
    monkeypatch.setenv(_CEILING_ENV, "-1")
    db = tmp_path / "memory.db"
    # 20 locks: see test_ups_retrieval_branch_trims_to_the_ceiling (#1639).
    lock_ids, _, hit_ids = _seed(
        db, n_locks=20, lock_chars=150, n_hits=20, hit_chars=400
    )
    out, err = _fire_ups(tmp_path, db, monkeypatch)

    assert f"{_CEILING_ENV}='-1' is negative" in err
    assert f"using the default ceiling of {_CEILING} tokens" in err
    assert "only 0 disables it" in err
    # The fallback applied: the block is bounded by the default, not left
    # unbounded by a negative limit.
    # Under #1639 the payload bound (2,375 tokens of room) is tighter than
    # the token ceiling, so `<= _CEILING` holds untrimmed and proves
    # nothing. What must hold here is that the locks fit and none is cut.
    assert "user lock(s) did not fit" not in out
    assert "dropped" in err
    # The rendered element, not the id: since #1639 the overflow line
    # names every lock it cut, so a bare id match would count a cut lock
    # as present and hide a dropper that cuts locks before hits.
    assert [b for b in lock_ids if f'<belief id="{b}"' not in out] == []
    assert any(b not in out for b in hit_ids)


def test_ups_retrieval_branch_leaves_a_fitting_block_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other half of the mutation: a small store must be untouched."""
    db = tmp_path / "memory.db"
    lock_ids, _, _ = _seed(db, n_locks=3, lock_chars=150, n_hits=2)
    out, err = _fire_ups(tmp_path, db, monkeypatch)
    assert err == ""
    # The rendered element, not the id: since #1639 the overflow line
    # names every lock it cut, so a bare id match would count a cut lock
    # as present and hide a dropper that cuts locks before hits.
    assert [b for b in lock_ids if f'<belief id="{b}"' not in out] == []


def test_ups_audit_record_omits_the_beliefs_the_ceiling_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dropped belief must not collect exposure evidence.

    `aelf tail` prints `beliefs[]` as what was injected, and the #779
    Layer-3 sweeper resolves an `injection_events` row against the next
    assistant turn — so a belief credited here but deleted before the
    write is scored `referenced=0` by construction.
    """
    db = tmp_path / "memory.db"
    monkeypatch.setenv("AELFRICE_HOOK_AUDIT", "1")
    _seed(db, n_locks=60, lock_chars=150, n_hits=20, hit_chars=400)
    out, err = _fire_ups(tmp_path, db, monkeypatch)
    assert "dropped" in err

    rows = read_hook_audit(_audit_path_for_db(db))
    ups = [
        r for r in rows
        if r.get("hook") == AUDIT_HOOK_USER_PROMPT_SUBMIT
    ]
    assert len(ups) == 1
    audited = {
        b["id"] for b in ups[0]["beliefs"]  # type: ignore[index,union-attr]
    }
    assert audited, ups[0]
    assert all(bid in out for bid in audited)
    assert ups[0]["n_beliefs"] == len(audited)


def test_ups_audit_row_records_the_block_the_retrieval_branch_emitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`rendered_block` and `tokens` are the emitted block, not the packed one.

    The sibling above pins `beliefs[]` and `n_beliefs` to the emitted
    set. These two fields sat in the same record describing the packed
    one, so `aelf tail` printed a token count over a block the reader
    could not find beside the belief list under it. Measured on this
    fixture with the assignment removed: 25,129 characters and 6,283
    tokens recorded against 23,689 and 5,923 emitted.
    """
    db = tmp_path / "memory.db"
    monkeypatch.setenv("AELFRICE_HOOK_AUDIT", "1")
    _seed(db, n_locks=60, lock_chars=150, n_hits=20, hit_chars=400)
    out, err = _fire_ups(tmp_path, db, monkeypatch)
    # Non-vacuity: without a trim the packed and emitted blocks are the
    # same string and the assertion holds on either arm.
    assert "dropped" in err, err
    _assert_audit_row_is_the_emitted_block(
        db, AUDIT_HOOK_USER_PROMPT_SUBMIT, out
    )


def test_ups_never_emits_a_seen_pointer_to_a_dropped_element(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A trim must not leave a manifest pointer without its referent.

    `lock_manifest.seen_manifest_line`'s docstring is the contract: the entry
    exists because "the full text is already in this context window,
    above". On a session's first prompt #1547's dedupe puts both halves in
    one envelope — the belief renders verbatim in `<core>` and as a `seen`
    pointer among the per-turn hits — and a `<core>` element carries no
    `lock="user"`, so the ceiling was free to delete it and leave the
    pointer behind. Measured on the shipped 6,000-token ceiling before the
    fix: 57 `seen` ids against 55 elements, 2 of them dangling.

    The assertion is a whole-body invariant rather than a check on the two
    ids that happened to dangle, because the defect is the class and any
    future dropper reintroduces it the same way.
    """
    db = tmp_path / "memory.db"
    _seed(
        db,
        n_locks=55,
        lock_chars=200,
        n_core=40,
        core_chars=2_000,
        core_matches_prompt=True,
    )
    out, err = _fire_ups(tmp_path, db, monkeypatch)

    # The trim must have run, and the dedupe must have emitted pointers:
    # without both, the invariant below holds vacuously.
    assert "dropped" in err, err
    seen_ids = re.findall(r'^  seen (\S+): "', out, re.MULTILINE)
    assert seen_ids, out[:2_000]
    element_ids = set(re.findall(r'<belief id="([^"]+)"', out))
    assert [bid for bid in seen_ids if bid not in element_ids] == []


def test_ups_exposure_writes_omit_the_beliefs_the_ceiling_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The three exposure writes the audit test above does not reach.

    The session ring's contract is "already shipped this session", and
    the next `PreToolUse` search-tool or Bash fire dedups against it — so an
    id entered without being shipped suppresses a belief the model never
    saw, which is a silent drop rather than a deduplication. A
    `belief_touches` row is the same claim in the sidecar table, and it
    outlives the session. An `injection_events` row is the sharpest of
    the three: the #779 Layer-3 sweeper resolves it against the *next*
    assistant turn, so a row for a belief that was deleted before the
    write scores `referenced=0` by construction and feeds that verdict
    into the meta-belief substrate. Measured with
    `hits=emitted_hits` reverted to `hits` on this fixture: 66 rows
    against 63 rendered `<belief>` elements, 3 credited but absent.

    All three are asserted as whole-set invariants against the emitted
    block: every id either side of the ceiling appears in what was
    written, so any future dropper is covered too. The dropped count is
    read off stderr first, because on a fixture the ceiling leaves alone
    every invariant holds vacuously.
    """
    db = tmp_path / "memory.db"
    session_id = "s-ring"
    monkeypatch.setenv("AELFRICE_HOT_PATH_TOUCHES", "1")
    _seed(db, n_locks=60, lock_chars=150, n_hits=20, hit_chars=400)
    out, err = _fire_ups(tmp_path, db, monkeypatch, session_id=session_id)
    dropped = re.search(r"dropped (\d+) belief element", err)
    assert dropped is not None, err
    assert int(dropped.group(1)) > 0, err

    ring_ids = [
        e["id"] for e in read_ring_state(session_id).get("ring", [])
    ]
    store = MemoryStore(str(db))
    try:
        # `current_fire_idx=0, window_k=1` puts the threshold at -1, so
        # the window covers every row this session has: the assertion is
        # about the whole table, not a recency slice of it.
        touched = store.read_touch_set_in_window(
            session_id, current_fire_idx=0, window_k=1
        )
        injected = [
            str(r[0]) for r in store._conn.execute(  # noqa: SLF001
                "SELECT belief_id FROM injection_events WHERE session_id = ? "
                "ORDER BY id", (session_id,)).fetchall()
        ]
    finally:
        store.close()
    assert ring_ids and touched and injected, (
        len(ring_ids), len(touched), len(injected)
    )

    # One assertion over all three sets, so no one of them can go dead
    # while another reports the failure.
    assert {
        "ring": [bid for bid in ring_ids if bid not in out],
        "belief_touches": [bid for bid in sorted(touched) if bid not in out],
        "injection_events": [bid for bid in injected if bid not in out],
    } == {"ring": [], "belief_touches": [], "injection_events": []}


def test_ups_exposure_rows_leave_a_dropped_belief_unexplored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fourth exposure writer, and the one whose damage does not expire.

    A `source='hook'` `feedback_history` row is this codebase's exposure
    record (`models.EXPOSURE_ONLY_FEEDBACK_SOURCES`), and
    `store.exploration_pool` (#1176) selects beliefs that have no such row —
    "never been shown". So a row written for a belief the ceiling deleted does
    not merely miscount one turn: that belief can never again be drawn as
    unexplored, and #1279's slot exists precisely because a belief with no
    exposure can never earn its way into a pack. #1359 wrote the argument at
    this call site for the suppression switch; the ceiling is the same
    argument one step later.

    Measured when this fixture held 60 locks, before #1639 (a historical
    figure, not re-derived at the current size), with the write left inside
    `_retrieve`: one fire on shipped defaults dropped 3 elements, all 3
    collected a row and a `last_retrieved_at` stamp, and the pool went
    20 -> 14 with 3 of the 6 departures never rendered. With the write at
    the emit boundary it was 63 rows, 0 unrendered, and the pool went
    20 -> 17. The fixture now holds 20 locks: 60 of 150 characters no
    longer fit the #1639 payload bound, and the cut would fall on locks
    rather than on the hits whose exposure this test is about.

    `record_retrieval` moves whole rather than in pieces, so #1373's
    invariant survives: it resolves one timestamp and writes the audit row
    and the `last_retrieved_at` mirror inside one `store.transaction()`, and
    a call either happens for a fire or does not.

    Two non-vacuity guards, because they answer different mutants. The
    non-empty `exposed` / `stamped` sets are what a deleted
    `record_retrieval` call fails; `pool_after < pool_before` alone does not,
    because `_record_injection_events` evicts from the same pool. And
    `pool_after < pool_before` is what a pool query that has gone inert
    fails.
    """
    db = tmp_path / "memory.db"
    monkeypatch.setenv("AELFRICE_HOOK_AUDIT", "1")
    _seed(db, n_locks=20, lock_chars=150, n_hits=20, hit_chars=400)
    store = MemoryStore(str(db))
    try:
        pool_before = set(store.exploration_pool(_PROMPT))
    finally:
        store.close()
    assert pool_before, "the pool query returned nothing to explore"

    out, err = _fire_ups(tmp_path, db, monkeypatch)
    assert "dropped" in err, err
    rendered = set(re.findall(r'<belief id="([^"]+)"', out))
    dropped = _packed_ids(db, "s1") - rendered
    assert dropped, sorted(rendered)[:4]

    store = MemoryStore(str(db))
    try:
        exposed = {
            str(row["belief_id"]) for row in store._conn.execute(
                "SELECT belief_id FROM feedback_history WHERE source = 'hook'"
            )
        }
        stamped = {
            str(row["id"]) for row in store._conn.execute(
                "SELECT id FROM beliefs WHERE last_retrieved_at IS NOT NULL"
            )
        }
        pool_after = set(store.exploration_pool(_PROMPT))
    finally:
        store.close()

    assert exposed and stamped, (len(exposed), len(stamped))
    assert pool_after < pool_before, (len(pool_before), len(pool_after))
    # One assertion over all three, so no one of them can go dead while
    # another reports the failure.
    assert {
        "feedback_history": sorted(exposed - rendered),
        "last_retrieved_at": sorted(stamped - rendered),
        "evicted from the pool": sorted((pool_before - pool_after) - rendered),
    } == {
        "feedback_history": [],
        "last_retrieved_at": [],
        "evicted from the pool": [],
    }
    # And the beliefs the ceiling deleted are still drawable as never-shown.
    assert dropped <= pool_after


def test_the_exploration_ledger_is_pre_ceiling_and_the_exposure_tables_are_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fifth accounting writer, and the one that stays upstream.

    `_substitute_exploration_slots` appends the drawn belief to the tail of
    `hits` and writes `exploration_events` there, before the block is
    assembled. The ceiling sheds the per-turn lane tail-first, so the drawn
    belief is the first per-turn element it deletes: the ledger can record a
    draw the model never saw. That is the documented behaviour rather than a
    miss — the row is the replay record of a pack decision (`fire_idx`, the
    seed, the pool, the draw, the displacement), and a ledger that skipped
    the fires whose draw was dropped would be missing exactly the fires an
    operator re-deriving a seed goes looking for.

    So this pins the pair that makes a coverage figure correct anyway: the
    ledger names the draw, and `injection_events` — which #1551 moved to the
    emit boundary — does not. `docs/user/CONFIG.md` specifies coverage as the
    join of the two, and the join is right precisely because the two tables
    disagree here.

    Non-vacuity: the fixture must actually fire the slot, actually draw, and
    actually have the ceiling delete the draw. Each is asserted before the
    claim, because every one of them silently empties it.
    """
    db = tmp_path / "memory.db"
    session_id = "s-explore"
    monkeypatch.setenv("AELFRICE_EXPLORATION", "1")
    monkeypatch.setenv("AELFRICE_EXPLORATION_CADENCE", "1")
    monkeypatch.setenv("AELFRICE_EXPLORATION_SLOTS", "1")
    _seed(db, n_locks=60, lock_chars=150, n_hits=20, hit_chars=400)
    out, err = _fire_ups(tmp_path, db, monkeypatch, session_id=session_id)
    assert "dropped" in err, err
    rendered = set(re.findall(r'<belief id="([^"]+)"', out))

    store = MemoryStore(str(db))
    try:
        ledger = [
            (json.loads(row["drawn_ids"]), json.loads(row["displaced_ids"]))
            for row in store._conn.execute(
                "SELECT drawn_ids, displaced_ids FROM exploration_events"
            )
        ]
        injected = {
            str(r[0]) for r in store._conn.execute(  # noqa: SLF001
                "SELECT belief_id FROM injection_events WHERE session_id = ?",
                (session_id,)).fetchall()
        }
    finally:
        store.close()

    assert len(ledger) == 1, ledger
    drawn, displaced = ledger[0]
    assert drawn and displaced, ledger
    # The case under test: the ceiling deleted the belief that was drawn.
    unshown = [bid for bid in drawn if bid not in rendered]
    assert unshown == drawn, (drawn, sorted(rendered)[:4])
    # The ledger credits it; the emit-boundary writer does not. A coverage
    # count over the join of the two therefore excludes it.
    assert injected, "no injection_events rows to join against"
    assert [bid for bid in unshown if bid in injected] == []
    assert [bid for bid in injected if bid not in rendered] == []


def test_ups_ceiling_with_2042_exploration_enabled_and_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#2135: #2042 exploration + ceiling trim keeps core drop accounting honest.

    Posterior feedback rows in `feedback_history` flip
    `MemoryStore.has_confidence_moved()` to True and auto-enable #2042
    exploration without `AELFRICE_EXPLORATION=1`. Isolating each arm's
    store directory keeps `session_first_prompt.json` independent even when
    both arms share the same `session_id`; sharing that state file across
    two stores in one directory caused the second arm to drop
    `<session-start>` silently.

    Covers both arms (exploration disabled via `AELFRICE_EXPLORATION=0` vs
    enabled via `has_confidence_moved()`): the ceiling must keep shedding
    `<core>` before the prompt's own hits, keep every lock, report the exact
    dropped `<core>` count on stderr, and keep the audit row and exposure
    tables aligned with the emitted block.
    """
    monkeypatch.delenv("AELFRICE_EXPLORATION", raising=False)
    monkeypatch.setenv("AELFRICE_HOOK_AUDIT", "1")
    shared_session = "s-2042-ceiling"

    def _seed_arm(name: str, *, with_feedback: bool) -> tuple[Path, Path, list[str], list[str], list[str]]:
        arm_dir = tmp_path / name
        arm_dir.mkdir()
        db = arm_dir / "memory.db"
        # 55 short hits (1 char padding -> ~85 chars rendered): L1 caps at
        # DEFAULT_L1_LIMIT=50 (~4,250 chars), leaving 5 hits in the #2042
        # exploration pool while 10 locks + 50 hits (~6,150 chars) stays under
        # the 9,500-char payload bound so `<core>` elements absorb the trim.
        locks, cores, hits = _seed(
            db,
            n_locks=10, lock_chars=150,
            n_core=20, core_chars=200,
            n_hits=55, hit_chars=1,
        )
        if with_feedback:
            st = MemoryStore(str(db))
            try:
                st.insert_feedback_event(
                    hits[0], 1.0, "user", "2026-04-26T00:00:00Z",
                )
            finally:
                st.close()
        return arm_dir, db, locks, cores, hits

    ctl_dir, ctl_db, _, ctl_cores, _ = _seed_arm("control", with_feedback=True)
    off_dir, off_db, off_locks, off_cores, off_hits = _seed_arm(
        "explore_off", with_feedback=True,
    )
    on_dir, on_db, on_locks, on_cores, on_hits = _seed_arm(
        "explore_on", with_feedback=True,
    )

    # Untrimmed control with #2042 active.
    monkeypatch.setenv(_CEILING_ENV, "0")
    ctl_out, ctl_err = _fire_ups(
        ctl_dir, ctl_db, monkeypatch, session_id=shared_session,
    )
    assert ctl_err == "", ctl_err
    monkeypatch.delenv(_CEILING_ENV, raising=False)

    # Trimmed arm with exploration explicitly disabled.
    monkeypatch.setenv("AELFRICE_EXPLORATION", "0")
    off_out, off_err = _fire_ups(
        off_dir, off_db, monkeypatch, session_id=shared_session,
    )
    monkeypatch.delenv("AELFRICE_EXPLORATION", raising=False)

    # Trimmed arm with #2042 exploration auto-enabled via feedback_history.
    on_out, on_err = _fire_ups(
        on_dir, on_db, monkeypatch, session_id=shared_session,
    )

    ctl_core_count = sum(1 for b in ctl_cores if f'<belief id="{b}"' in ctl_out)
    assert ctl_core_count == len(ctl_cores)

    for label, db, out, err, locks, cores, hits, expect_explore in (
        ("off", off_db, off_out, off_err, off_locks, off_cores, off_hits, False),
        ("on", on_db, on_out, on_err, on_locks, on_cores, on_hits, True),
    ):
        assert len(out) <= 9_500, (label, len(out))
        assert [b for b in locks if f'<belief id="{b}"' not in out] == []
        emitted_cores = [b for b in cores if f'<belief id="{b}"' in out]
        dropped_cores = len(cores) - len(emitted_cores)
        assert dropped_cores > 0, (label, err)
        m = re.search(r"dropped (\d+) belief element", err)
        assert m is not None and int(m.group(1)) == dropped_cores, (
            label, err, dropped_cores,
        )
        emitted_hits = [b for b in hits if f'<belief id="{b}"' in out]
        assert len(emitted_hits) > 0, label
        _assert_audit_row_is_the_emitted_block(
            db, AUDIT_HOOK_USER_PROMPT_SUBMIT, out,
        )
        st = MemoryStore(str(db))
        try:
            assert st.has_confidence_moved() is True
            exp_rows = st._conn.execute(  # noqa: SLF001
                "SELECT drawn_ids, displaced_ids FROM exploration_events"
            ).fetchall()
            if expect_explore:
                assert len(exp_rows) == 1, label
                drawn = json.loads(exp_rows[0]["drawn_ids"])
                assert drawn and drawn[0] in emitted_hits, (drawn, emitted_hits)
            else:
                assert exp_rows == [], label
            inj_ids = {
                str(r[0]) for r in st._conn.execute(  # noqa: SLF001
                    "SELECT belief_id FROM injection_events WHERE session_id = ?",
                    (shared_session,),
                ).fetchall()
            }
            rendered_ids = set(re.findall(r'<belief id="([^"]+)"', out))
            assert inj_ids <= rendered_ids, (inj_ids - rendered_ids)
        finally:
            st.close()


def test_2042_exploration_skips_already_rendered_core_and_prices_seen_hits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#2135: #2042 must neither draw an already-rendered `<core>` belief nor
    over-credit a `seen` hit when displacing from the tail.

    1. When `exploration_pool` is empty and `#2042` falls back to
       `unseen_exploration_pool`, `<core>` beliefs already rendered in
       `<session-start>` must not be drawn as "unseen" — doing so displaced a
       prompt-matched hit just to emit a `seen` pointer (or get trimmed).
    2. When `core_matches_prompt=True`, hits already rendered in `<core>` render
       as `seen` manifest lines (~10 tokens) rather than full `<belief>`
       elements (~65 tokens); pricing them at manifest cost prevents
       exploration from growing the block and forcing extra `<core>` drops.
    """
    monkeypatch.delenv("AELFRICE_EXPLORATION", raising=False)
    monkeypatch.setenv("AELFRICE_EXPLORATION_CADENCE", "1")

    # Arm 1: unseen non-core belief exists outside the query; `<core>` beliefs
    # also exist in `unseen_exploration_pool`. Exploration must draw the
    # truly unseen non-core belief and keep every prompt-matched hit intact
    # or replace one with that unseen belief — never draw a `<core>` id.
    arm1 = tmp_path / "arm1"
    arm1.mkdir()
    db1 = arm1 / "memory.db"
    _, core1, hit1 = _seed(
        db1, n_locks=10, lock_chars=150, n_core=20, core_chars=200, n_hits=5, hit_chars=400,
    )
    st1 = MemoryStore(str(db1))
    try:
        st1.insert_feedback_event(hit1[0], 1.0, "user", "2026-04-26T00:00:00Z")
    finally:
        st1.close()

    out1, err1 = _fire_ups(arm1, db1, monkeypatch, session_id="s-arm1")
    assert "dropped" in err1, err1
    # All 5 prompt-matched hits survive because no non-core unseen belief exists
    # and `<core>` beliefs are already rendered in `<session-start>`.
    assert [b for b in hit1 if f'<belief id="{b}"' in out1] == hit1
    st1 = MemoryStore(str(db1))
    try:
        assert st1._conn.execute("SELECT COUNT(*) FROM exploration_events").fetchone()[0] == 0
    finally:
        st1.close()

    # Arm 2: `core_matches_prompt=True` with `#2042` enabled vs disabled.
    # Displacing `seen` `<core>` hits must not grow the block and force extra
    # `<core>` drops compared to exploration disabled. Pin the retrieval budget
    # to 1500 so a saturated pack (~6,000 chars) still leaves room inside the
    # 9,500-char payload limit for ~11 `<core>` elements to survive the trim.
    monkeypatch.setenv("AELFRICE_RETRIEVAL_TOKEN_BUDGET", "1500")
    core_counts: dict[str, int] = {}
    for label, explore_env in (("off", "0"), ("on", None)):
        arm2 = tmp_path / f"arm2_{label}"
        arm2.mkdir()
        db2 = arm2 / "memory.db"
        _, core2, hit2 = _seed(
            db2,
            n_locks=10, lock_chars=150,
            n_core=20, core_chars=200,
            core_matches_prompt=True,
            n_hits=20, hit_chars=400,
        )
        st2 = MemoryStore(str(db2))
        try:
            st2.insert_feedback_event(hit2[0], 1.0, "user", "2026-04-26T00:00:00Z")
        finally:
            st2.close()
        if explore_env is not None:
            monkeypatch.setenv("AELFRICE_EXPLORATION", explore_env)
        else:
            monkeypatch.delenv("AELFRICE_EXPLORATION", raising=False)
        out2, err2 = _fire_ups(arm2, db2, monkeypatch, session_id="s-arm2")
        assert "dropped" in err2, (label, err2)
        emitted_core2 = [b for b in core2 if f'<belief id="{b}"' in out2]
        m = re.search(r"dropped (\d+) belief element", err2)
        assert m is not None and int(m.group(1)) == len(core2) - len(emitted_core2)
        core_counts[label] = len(emitted_core2)
    monkeypatch.delenv("AELFRICE_EXPLORATION", raising=False)
    assert core_counts["on"] >= core_counts["off"], core_counts


def test_ups_seen_pointer_on_turn_two_names_a_belief_turn_one_rendered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1382's ledger must not record what the ceiling deleted.

    `test_ups_never_emits_a_seen_pointer_to_a_dropped_element` covers the
    dangling pointer *within* one envelope. This is the cross-turn form,
    and it is worse: the ledger says "this text is in the context
    window", and a dropped belief written there emits a `seen` pointer to
    text the model was never shown on every later turn of the session,
    not just the next one.

    Measured on the 80-lock / 20-core store below with
    `AELFRICE_TURN_DIFFERENTIAL=1`, never-shown `seen` ids per turn are
    0/0/0/0 on the shipped routing and 0/2/2/2 when the ledger is fed
    `hits` instead of `emitted_hits` — the same two `<core>` ids, for the
    rest of the session.
    """
    monkeypatch.setenv("AELFRICE_TURN_DIFFERENTIAL", "1")
    # The ledger is the subject, not the payload bound: under the #1639
    # bound this store's turn two sheds its earlier-turn pointers to fit,
    # which would leave nothing here to check.
    from aelfrice import hook as hook_mod

    monkeypatch.setattr(hook_mod, "HOOK_PAYLOAD_CHAR_LIMIT", 10**6)
    db = tmp_path / "memory.db"
    session_id = "s-ledger"
    _seed(
        db,
        n_locks=80,
        lock_chars=200,
        n_core=20,
        core_chars=2_000,
        core_matches_prompt=True,
    )
    first, err = _fire_ups(
        tmp_path, db, monkeypatch, session_id=session_id
    )
    assert "dropped" in err, err
    rendered_on_turn_one = set(re.findall(r'<belief id="([^"]+)"', first))
    assert rendered_on_turn_one, first[:2_000]

    second, _ = _fire_ups(
        tmp_path,
        db,
        monkeypatch,
        prompt=f"turn two: tell me more about the {_WORD} please",
        session_id=session_id,
    )
    # Turn 1 rendered the session-start sub-block; turn 2 does not, so
    # every pointer below comes from the ledger rather than from #1547's
    # in-envelope dedupe.
    assert "<locked>" in first
    assert "<locked>" not in second
    seen_ids = re.findall(r'^  seen (\S+): "', second, re.MULTILINE)
    assert seen_ids, second[:2_000]
    assert [
        bid for bid in seen_ids if bid not in rendered_on_turn_one
    ] == []


def test_ups_total_chars_stays_in_one_unit_across_the_ceiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B6: the telemetry field must not change units at the boundary.

    `total_chars` is belief-content characters as injected, and `aelf
    doctor` renders it as "injection size p50/p95: N chars". An earlier
    revision of this change overwrote it with `len(body)` — whole
    rendered-block bytes, framing and manifest lines included — but only
    on fires the ceiling trimmed, so the percentiles mixed two units and
    switched between them exactly at the over-ceiling boundary, which is
    where the tail of the distribution is.

    The assertion is distinguishing on purpose: it names the value the
    field must hold AND the value it must not, because the two are within
    an order of magnitude of each other and an `> 0` check passes on both.

    The sum is `len(_cap_belief_content(h.content, locked=...))`, which
    has two halves, and the fixture has to keep both alive.

    One long hit keeps the **cap** alive. Without it every seeded belief
    is under `BELIEF_CONTENT_CHAR_CAP` (1,200) — locks of 159 characters,
    hits of 412 — `_cap_belief_content` returns its input on every row and
    `expected` is the same figure whether the sum applies the cap or not.

    One long **lock** keeps the `locked=` exemption alive, and it is a
    distinct mutant: on a store of 159-character locks the exemption
    changes nothing either, because a short lock is returned unchanged
    with or without it. Dropping `locked=` from the sum used to leave the
    whole suite green while under-reporting this fixture's 5,009-character
    lock by 3,796 characters.

    The two `assert expected != ...` lines below pin that the fixture
    keeps both properties, so neither half of the expression can go dead
    without a failure.

    The `<core>` beliefs are what the ceiling actually sheds: it drops the
    prompt-independent lane first, which is what leaves the long hit in
    the emitted set for the cap to bite on. Without them the trim came out
    of the hit lane and took the long hit with it, and `expected` went
    back to equalling `uncapped`.
    """
    db = tmp_path / "memory.db"
    monkeypatch.setenv("AELFRICE_HOOK_AUDIT", "1")
    # 5 short locks, not 40 (#1639): the 5,009-character lock has to fit
    # the 9,500-character payload bound alongside them, or the bound cuts
    # it and the `locked=` exemption has nothing left to bite on.
    _seed(
        db, n_locks=5, lock_chars=150, n_hits=20, hit_chars=400,
        n_core=10, core_chars=2_000,
        n_long=1, long_chars=5_000,
        n_long_locks=1, long_lock_chars=5_000,
    )
    out, err = _fire_ups(tmp_path, db, monkeypatch)
    assert "dropped" in err

    tel = read_user_prompt_submit_telemetry(user_prompt_submit_telemetry_path(db))
    assert len(tel) == 1
    total_chars = tel[0]["total_chars"]

    # The emitted set, taken from the audit record, costed from the store.
    ups = [
        r for r in read_hook_audit(_audit_path_for_db(db))
        if r.get("hook") == AUDIT_HOOK_USER_PROMPT_SUBMIT
    ]
    emitted = ups[0]["beliefs"]  # type: ignore[index]
    store = MemoryStore(str(db))
    try:
        expected = 0
        uncapped = 0
        capped_everywhere = 0
        for row in emitted:  # type: ignore[union-attr]
            b = store.get_belief(row["id"])
            assert b is not None
            expected += len(
                _cap_belief_content(b.content, locked=bool(row["locked"]))
            )
            uncapped += len(b.content)
            capped_everywhere += len(_cap_belief_content(b.content))
    finally:
        store.close()

    # The cap bites on the emitted set, so `expected` distinguishes a sum
    # that applies it from one that sums raw content.
    assert expected != uncapped, (expected, uncapped)
    # And the `locked=` exemption bites, so `expected` also distinguishes
    # the shipped sum from one that caps every row including the locks.
    assert expected != capped_everywhere, (expected, capped_everywhere)
    assert total_chars == expected, (total_chars, expected)
    assert total_chars != len(out), "recorded rendered-block bytes, not content"


def test_ups_total_chars_sums_the_beliefs_the_ceiling_left_in_the_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The telemetry field must charge the emitted set, not the retrieved one.

    `test_ups_total_chars_stays_in_one_unit_across_the_ceiling` cannot see
    this. Its store carries `<core>` beliefs, and the lane order sheds those
    first — `<core>` is built by `_retrieve_session_start_block`, a separate
    retrieval, so none of its ids is in `hits`. `dropped_ids` therefore
    intersects `hits` in nothing, `emitted_hits` is `hits`, and reverting
    `for h in emitted_hits` to `for h in hits` leaves the whole suite
    green: no test in it names the difference. A survival is a zero, not
    a total — the suite's own size moves under every rebase, and a
    published total goes stale without the claim it carries changing.

    This fixture seeds no `<core>`, so the trim comes out of the hit lane and
    the two lists differ. Measured on it before #1639, against the 6,000-token
    ceiling alone: 66 beliefs packed, 3 hit elements dropped, and the field
    read 10,776 characters against the 12,012 a sum over `hits` charged -- an
    11.5% overstatement. Under the #1639 payload bound the same fixture also
    cuts locks and drops every hit, so the two lists differ by more; the
    assertions below are derived from the store and hold either way. `aelf doctor`
    prints it as "injection size p50/p95: N chars", so the overstatement is
    what an operator reads.
    The overstatement lands only on the over-ceiling fires, which are the tail
    of that distribution.

    The assertions are derived from the store rather than written as literals,
    so a ranking change moves them together. Two guards keep the fixture from
    going vacuous if it ever stops dropping a hit: `emitted_ids <
    retrieved_ids` and `emitted_sum != retrieved_sum`. A third assertion,
    `total_chars != retrieved_sum`, stood here until it was read carefully —
    it follows from the two lines above it, so no mutation of the hook could
    ever be the reason it failed.
    """
    db = tmp_path / "memory.db"
    session_id = "s-chars"
    monkeypatch.setenv("AELFRICE_HOOK_AUDIT", "1")
    _seed(db, n_locks=60, lock_chars=150, n_hits=20, hit_chars=400)
    out, err = _fire_ups(tmp_path, db, monkeypatch, session_id=session_id)
    assert "dropped" in err, err

    tel = read_user_prompt_submit_telemetry(user_prompt_submit_telemetry_path(db))
    assert len(tel) == 1
    total_chars = tel[0]["total_chars"]

    ups = [
        r for r in read_hook_audit(_audit_path_for_db(db))
        if r.get("hook") == AUDIT_HOOK_USER_PROMPT_SUBMIT
    ]
    assert len(ups) == 1
    emitted = ups[0]["beliefs"]  # type: ignore[index]
    emitted_ids = {row["id"] for row in emitted}  # type: ignore[union-attr]
    retrieved_ids = _packed_ids(db, session_id)
    # The trim took hit-lane elements: without that the two sums are equal
    # and every assertion below passes on both.
    assert emitted_ids < retrieved_ids, (len(emitted_ids), len(retrieved_ids))

    store = MemoryStore(str(db))
    try:
        def _charged(bid: str) -> int:
            b = store.get_belief(bid)
            assert b is not None
            return len(
                _cap_belief_content(b.content, locked=b.lock_level == LOCK_USER)
            )

        emitted_sum = sum(_charged(bid) for bid in emitted_ids)
        retrieved_sum = sum(_charged(bid) for bid in retrieved_ids)
    finally:
        store.close()

    assert emitted_sum != retrieved_sum, (emitted_sum, retrieved_sum)
    assert total_chars == emitted_sum, (total_chars, emitted_sum)
    # Every id the sum charged is in the block the reader can see.
    assert all(bid in out for bid in emitted_ids)


def test_ups_caps_one_oversized_belief_instead_of_dropping_the_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The per-belief cap, on the lane it was added for.

    The belief this seeds is 35,012 characters. `retrieval._belief_tokens`
    charges 8,766 tokens for it and `DEFAULT_HOOK_TOKEN_BUDGET` is 1,500,
    so before `_ups_belief_line_cost` the packer rejected it and the fire
    emitted an **empty block** — the cap never ran. Charging the
    1,280-character line this lane actually renders admits it at 321
    tokens, capped. Both figures are this belief: the id width is part of
    the element, so a pair quoted from two fixtures does not subtract.
    """
    db = tmp_path / "memory.db"
    _, _, hit_ids = _seed(db, n_hits=1, hit_chars=35_000)
    out, err = _fire_ups(tmp_path, db, monkeypatch)
    assert err == ""
    assert hit_ids[0] in out
    assert "[…truncated]" in out
    assert len(out) < 4_000, len(out)


def test_ups_does_not_cap_a_user_locked_belief(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lock is exempt from `BELIEF_CONTENT_CHAR_CAP`: shown whole or not at all.

    Until #1639 this seeded a 35,000-character lock and required it in the
    block whole, over every bound, under #379's "never dropped". #1639
    reverses that wording by operator ruling (2026-09-29): the host inlines
    at most 10,000 characters of hook output and shows the model a
    2,000-character preview of anything longer
    (https://code.claude.com/docs/en/hooks.md), so a lock emitted over the
    bound was not delivered either. What survives is the half of the
    property that was about the *cap*: a lock is never truncated. This arm
    is a 5,009-character lock -- over the 1,200-character cap, inside the
    9,500-character payload bound -- and it must arrive whole, unmarked, and
    unnamed by the overflow line.
    `test_ups_names_a_lock_too_large_for_the_payload_bound` is the other half.
    """
    db = tmp_path / "memory.db"
    body = "lockword " + "q" * 5_000
    assert len(body) > 1_200, "must exceed BELIEF_CONTENT_CHAR_CAP"
    store = MemoryStore(str(db))
    try:
        store.insert_belief(_mk("L" + "0" * 31, body, locked=True))
    finally:
        store.close()
    out, err = _fire_ups(tmp_path, db, monkeypatch)
    assert "[…truncated]" not in out
    assert "q" * 5_000 in out
    assert "did not fit" not in out and "did not fit" not in err


def test_ups_names_a_lock_too_large_for_the_payload_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1639: a lock that cannot fit is named, never truncated mid-content.

    Reverses #379's "a lock is emitted whole, however long it is", which
    this module pinned before #1639 with the same 35,000-character lock.
    Four properties, each a distinct failure: the payload fits the bound;
    no fragment of the lock's content is in the block (a truncated lock
    reads as a shorter ground truth, worse than a missing one); the final
    line names it and points to `aelf locked`; stderr counts it.
    """
    db = tmp_path / "memory.db"
    bid = "L" + "0" * 31
    body = "lockword " + "q" * 35_000
    store = MemoryStore(str(db))
    try:
        store.insert_belief(_mk(bid, body, locked=True))
    finally:
        store.close()
    out, err = _fire_ups(tmp_path, db, monkeypatch)
    assert len(out) <= 9_500, len(out)
    assert "q" * 200 not in out
    assert "[…truncated]" not in out
    last = out.rstrip("\n").splitlines()[-1]
    assert last.startswith("aelfrice: 1 user lock(s) did not fit"), last
    assert bid in last and "aelf locked" in last
    assert "1 user lock(s) did not fit" in err


def test_ups_does_not_cap_a_user_locked_belief_on_a_later_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lock cap-exemption at the site that renders turns 2 and on.

    Turn 1 emits the lock inside the session-start `<locked>` sub-block,
    which has its own render. Every turn after that emits it through
    `_belief_element_line`, and only a second fire in the same session
    reaches that code with a locked belief — so
    `test_ups_does_not_cap_a_user_locked_belief` above, which fires once,
    leaves it uncovered. Dropping `locked=` from that call site truncated
    a 5,000-character lock on turn 2 while `pytest tests -k hook` stayed
    green — the mutant survived every hook test there was.

    The turn-2 assertions are distinguishing on purpose: the block must
    contain the whole content AND no truncation marker. Either alone
    passes on a mutant — the marker is absent from a block that dropped
    the belief entirely, and a prefix check passes on a truncated one.
    """
    db = tmp_path / "memory.db"
    content = "lockword " + "q" * 5_000
    assert len(content) > 1_200, "must exceed BELIEF_CONTENT_CHAR_CAP"
    store = MemoryStore(str(db))
    try:
        store.insert_belief(_mk("L" + "0" * 31, content, locked=True))
    finally:
        store.close()

    first, _ = _fire_ups(
        tmp_path, db, monkeypatch, prompt=_PROMPT, session_id="s-two-turn"
    )
    # Turn 1 goes through the `<locked>` sub-block, which is a different
    # render. Asserted so a change that removed the sub-block would not
    # quietly leave this test measuring turn 1 twice.
    assert "<locked>" in first

    second, err = _fire_ups(
        tmp_path,
        db,
        monkeypatch,
        prompt="second turn: tell me about the lockword please",
        session_id="s-two-turn",
    )
    assert "<locked>" not in second
    assert "[…truncated]" not in second
    assert content in second
    assert err == ""


# ---------------------------------------------------------------------------
# user_prompt_submit — the gate-skip branch
# ---------------------------------------------------------------------------


def test_gate_skip_branch_trims_to_the_ceiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "memory.db"
    # 20 locks, not 100 (#1639): 100 locks of 150 characters no longer fit
    # the 9,500-character payload bound, and the cut would fall on locks
    # rather than on the `<core>` lane this test is about.
    lock_ids, core_ids, _ = _seed(
        db, n_locks=20, lock_chars=150, n_core=30, core_chars=200
    )
    out, err = _fire_ups(tmp_path, db, monkeypatch, prompt=_GATED_PROMPT)

    # Under #1639 the payload bound (2,375 tokens of room) is tighter than
    # the token ceiling, so `<= _CEILING` holds untrimmed and proves
    # nothing. What must hold here is that the locks fit and none is cut.
    assert "user lock(s) did not fit" not in out
    assert len(out) <= 9_500
    assert "dropped" in err
    assert OPEN_TAG in out and CLOSE_TAG in out
    assert out.count("<belief ") == out.count("</belief>")
    # The rendered element, not the id: since #1639 the overflow line
    # names every lock it cut, so a bare id match would count a cut lock
    # as present and hide a dropper that cuts locks before hits.
    assert [b for b in lock_ids if f'<belief id="{b}"' not in out] == []
    assert any(b not in out for b in core_ids)


def test_gate_skip_audit_row_records_the_block_it_emitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same pair on the branch where the over-report is largest.

    This branch carries no `beliefs[]` — it writes `n_beliefs=0` and an
    empty list, because retrieval never ran — so `rendered_block` and
    `tokens` are the only description of it the audit log holds, and
    nothing else in the record could contradict a stale one. Measured on
    this fixture with the assignment removed: 29,204 characters and
    7,301 tokens recorded against 23,984 and 5,996 emitted, a 21.8%
    over-report.
    """
    db = tmp_path / "memory.db"
    monkeypatch.setenv("AELFRICE_HOOK_AUDIT", "1")
    _seed(db, n_locks=100, lock_chars=150, n_core=30, core_chars=200)
    out, err = _fire_ups(tmp_path, db, monkeypatch, prompt=_GATED_PROMPT)
    assert "dropped" in err, err
    _assert_audit_row_is_the_emitted_block(
        db, AUDIT_HOOK_USER_PROMPT_SUBMIT, out
    )


def test_gate_skip_branch_leaves_a_fitting_block_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "memory.db"
    lock_ids, _, _ = _seed(db, n_locks=3, lock_chars=150)
    out, err = _fire_ups(tmp_path, db, monkeypatch, prompt=_GATED_PROMPT)
    assert err == ""
    # The rendered element, not the id: since #1639 the overflow line
    # names every lock it cut, so a bare id match would count a cut lock
    # as present and hide a dropper that cuts locks before hits.
    assert [b for b in lock_ids if f'<belief id="{b}"' not in out] == []


def test_core_section_caps_an_oversized_belief(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S1: `<core>` is one of the two lanes the fix names as the cause.

    It is the lane an unbounded belief reaches without being locked — the
    section is selected by corroboration and posterior, neither of which
    is a length — and the cap was not applied at its render site.
    """
    db = tmp_path / "memory.db"
    store = MemoryStore(str(db))
    try:
        store.insert_belief(
            _mk("C" + "0" * 31, "coreword " + "w" * 35_000, alpha=4.0, beta=1.0)
        )
        record_core_evidence_for_store(store)
    finally:
        store.close()
    out, err = _fire_ups(tmp_path, db, monkeypatch, prompt=_GATED_PROMPT)
    assert "<core>" in out
    assert "[…truncated]" in out
    assert len(out) < 4_000, len(out)
    assert err == ""


def test_gate_skip_branch_names_the_locks_that_do_not_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1639: 130 locks that cannot fit are cut whole and named, not emitted over.

    Until #1639 this test was `..._keeps_every_lock_and_reports_the_overrun`
    and required all 130 locks in a block over every bound, under #379's
    "never dropped". #1639 reverses that by operator ruling (2026-09-29),
    and with it #1560 option A's "no payload bound": the host shows the
    model only a 2,000-character preview of hook output over 10,000
    characters (https://code.claude.com/docs/en/hooks.md), so a block
    emitted over the bound delivered roughly its first dozen locks and
    silently lost the rest. Now the locks that fit are emitted whole, the
    rest are cut from the tail of the render order, and one final line
    names them and points to `aelf locked`.

    What #379's exemption guarded against still cannot happen: a cut lock
    is named, so it is never silently lost, and its `seen` pointer goes
    with it (the element-count equality below).
    """
    db = tmp_path / "memory.db"
    lock_ids, _, _ = _seed(db, n_locks=130, lock_chars=200)
    out, err = _fire_ups(tmp_path, db, monkeypatch, prompt=_GATED_PROMPT)

    assert len(out) <= 9_500, len(out)
    shown = [b for b in lock_ids if f'<belief id="{b}"' in out]
    omitted = [b for b in lock_ids if b not in shown]
    assert shown and omitted, (len(shown), len(omitted))
    # Cut from the tail of the render order, whole elements only.
    assert shown == lock_ids[: len(shown)]
    assert out.count("<belief ") == out.count("</belief>")
    last = out.rstrip("\n").splitlines()[-1]
    assert last.startswith(f"aelfrice: {len(omitted)} user lock(s) did not fit")
    assert "aelf locked" in last
    assert all(b in last for b in omitted[:20])
    assert f"and {len(omitted) - 20} more" in last
    assert f"{len(omitted)} user lock(s) did not fit" in err
    assert "still over the" not in err


# ---------------------------------------------------------------------------
# session_start
# ---------------------------------------------------------------------------


def test_session_start_names_the_locks_that_do_not_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The third emit site, under the #1639 payload bound.

    Its block comes from `retrieve(store, "", ...)`, which fires the L0
    lane only, so every element is a lock and the `dropped_ids` arm stays
    unreachable here. Until #1639 this test was
    `..._keeps_every_lock_and_reports_the_overrun`: the honest outcome for
    a baseline #379 forbade trimming was a note on stderr and a block over
    every bound. #1639 reverses that (operator ruling 2026-09-29): the
    host inlines at most 10,000 characters and previews 2,000 of anything
    longer (https://code.claude.com/docs/en/hooks.md), so the overrun lost
    locks silently. The locks that fit are emitted whole; the rest are cut
    from the tail and named.
    """
    db = tmp_path / "memory.db"
    lock_ids, _, _ = _seed(db, n_locks=130, lock_chars=200)
    out, err = _fire_session_start(tmp_path, db, monkeypatch)

    assert SESSION_START_OPEN_TAG in out
    assert SESSION_START_CLOSE_TAG in out
    assert len(out) <= 9_500, len(out)
    shown = [b for b in lock_ids if f'<belief id="{b}"' in out]
    omitted = [b for b in lock_ids if b not in shown]
    assert shown and omitted, (len(shown), len(omitted))
    # Cut from the tail of the render order, whole elements only.
    assert shown == lock_ids[: len(shown)]
    assert out.count("<belief ") == out.count("</belief>")
    last = out.rstrip("\n").splitlines()[-1]
    assert last.startswith(f"aelfrice: {len(omitted)} user lock(s) did not fit")
    assert "aelf locked" in last
    assert all(b in last for b in omitted[:20])
    assert f"and {len(omitted) - 20} more" in last
    assert f"{len(omitted)} user lock(s) did not fit" in err
    assert "still over the" not in err


def test_session_start_audit_row_records_the_block_it_emitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same pair at the third site, falsifiable here since #1639.

    Until #1639 no fixture could red this one: the baseline is L0 only,
    every element carries `lock="user"`, and the trim declined to touch a
    lock, so `outcome.body is body` on every input. The #1639 payload
    bound cuts locks that do not fit, so on this 130-lock store the
    emitted block is shorter than the assembled one and the removal of
    `body = ss_outcome.body` now reds here: the audit row would store the
    pre-cut block.

    It also still reds when this site's `rendered_block=body` stops naming
    the stream at all. What it pins is
    that the
    `<aelfrice-baseline>` envelope is the entire stdout of a non-compact
    SessionStart, the post-compaction rebuild block that
    `source == "compact"` appends after it being the one thing that
    would break the equality. And a lane that ever gains a droppable
    element — a `<core>` section in the baseline, a non-lock tier —
    inherits a failing test rather than a silent over-report.
    """
    db = tmp_path / "memory.db"
    monkeypatch.setenv("AELFRICE_HOOK_AUDIT", "1")
    _seed(db, n_locks=130, lock_chars=200)
    out, err = _fire_session_start(tmp_path, db, monkeypatch)
    # The bound cut locks, so the pre-cut body differs from the emitted one:
    # the state in which a stale `rendered_block` would be caught.
    assert "user lock(s) did not fit" in err, err
    _assert_audit_row_is_the_emitted_block(db, AUDIT_HOOK_SESSION_START, out)


def test_session_start_leaves_a_fitting_baseline_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "memory.db"
    lock_ids, _, _ = _seed(db, n_locks=3, lock_chars=150)
    out, err = _fire_session_start(tmp_path, db, monkeypatch)
    assert err == ""
    # The rendered element, not the id: since #1639 the overflow line
    # names every lock it cut, so a bare id match would count a cut lock
    # as present and hide a dropper that cuts locks before hits.
    assert [b for b in lock_ids if f'<belief id="{b}"' not in out] == []
