#!/usr/bin/env python3
"""#1551 — at how many user locks does the injection ceiling start trimming?

`HOOK_BLOCK_TOKEN_CEILING`'s docstring used to say it was "set well above
the sum of the per-lane budgets so it does not fire on a healthy store".
That was not measured and is not true: the first prompt of a session puts
the `<locked>` sub-block and the per-turn hits in one envelope, and 66
ordinary locks of 150 characters are enough, or 58 of 200. This script is
how those numbers are produced, so they can be re-derived rather than taken
on trust when either constant moves. This docstring published 68 while the
script's own default run printed 66, which is what the constant's docstring
and the CHANGELOG entry both said; `--emit-figures` lets CI re-run the sweep
so the pair cannot drift again.
<!-- derived: scripts/measure_block_ceiling.py#first_trim_locks_150 = 66 -->
<!-- derived: scripts/measure_block_ceiling.py#first_trim_locks_200 = 58 -->

It drives the real `user_prompt_submit` hook against a temporary store of
N identical user locks, walking N upwards until the ceiling first reports
a trim or an overrun, and prints the crossing point per lock length.

`--lanes` answers the second question: **which lane does the ceiling shed
first?** It fires one mixed store — user locks, `<core>` beliefs whose
content does not mention the prompt, and retrieval hits that do — with the
ceiling off and with it on, and prints how many of each survived. That is
the pair `_ceiling_drop_order` quotes, and the reason the drop order is by
lane rather than by position in the body.

`--gate-skip` answers the third: **how big was the branch that had no
bound?** It fires the `elif gate_skip:` path — the one a first prompt under
12 characters reaches — on a 300-lock store with the ceiling disabled, and
prints the untrimmed size. That is the 17,201 the CHANGELOG entry, both
`hook.py` sites and the wiring test publish. `--lock-chars` and the
`_lock` fixture both name the *padding*: `chars=150` is a 159-character
lock, and reading it as the content length is worth 675 tokens here
(16,526 for a lock of exactly 150 characters).
<!-- derived: scripts/measure_block_ceiling.py#gate_skip_tokens_300_locks_150 = 17201 -->

`--reference-tier` answers the fourth: **does demoting a long lock to the
bounded reference tier shrink the block?** It fires the four writes against
one 30,026-character lock, once per tier. Estimated tokens emitted, frozen
against reference:

* first prompt, gate-skip branch, 7700 frozen against 273 reference;
  <!-- derived: scripts/measure_block_ceiling.py#ref_lock_30026_gate_skip_first_frozen = 7700 -->
  <!-- derived: scripts/measure_block_ceiling.py#ref_lock_30026_gate_skip_first_reference = 273 -->
* first prompt, retrieval branch, 7796 frozen against 273 reference, the
  reference arm carrying one `ref` pointer and no copy of the text;
  <!-- derived: scripts/measure_block_ceiling.py#ref_lock_30026_retrieval_first_frozen = 7796 -->
  <!-- derived: scripts/measure_block_ceiling.py#ref_lock_30026_retrieval_first_reference = 273 -->
* turn two, retrieval branch, 7683 frozen against 256 reference;
  <!-- derived: scripts/measure_block_ceiling.py#ref_lock_30026_turn_two_frozen = 7683 -->
  <!-- derived: scripts/measure_block_ceiling.py#ref_lock_30026_turn_two_reference = 256 -->
* `session_start`, 7660 frozen against 233 reference.
  <!-- derived: scripts/measure_block_ceiling.py#ref_lock_30026_session_start_frozen = 7660 -->
  <!-- derived: scripts/measure_block_ceiling.py#ref_lock_30026_session_start_reference = 233 -->

So the answer is yes on every write. It was no on a session's first prompt
until #1558 gave the `<locked>` loop of `_build_session_start_subblock` the
`is_reference_lock` branch `_split_belief_lines` had: this table read 7700
and 7796 at *both* tiers on the two first-prompt writes, and the retrieval
arm carried the full text plus a `ref` pointer to it. That is why
`_write_memory_block`'s overrun note prescribes the remedy again. An
earlier revision of this table published 7,784 / 244 / 221 on the three
writes that carried a manifest line then, from a fixture nothing recorded.
Every manifest-bearing figure is a function of the lock's *content*, not
only its length, because `lock_manifest_line` embeds `_lock_topic` of it;
the fixture is a module constant here for that reason.

`--exploration` answers the fifth: **does the #1279 slot change the block
the ceiling emits?** It fires one 60-lock / 20-core / 12-hit store twice,
with the slot on and off, and compares the bytes. At the shipped ceiling
they are identical at 5923 estimated tokens — the drawn belief is appended
to the tail of the pack and the per-turn lane is shed tail-first, so the
draw is the first element deleted, and 0 of the drawn ids are in the
emitted block — while `exploration_events`, written before the ceiling
runs, still records one draw and one displacement.
<!-- derived: scripts/measure_block_ceiling.py#exploration_slot_block_tokens = 5923 -->
<!-- derived: scripts/measure_block_ceiling.py#exploration_slot_drawn_emitted = 0 -->

`--cadence` answers the sixth: **how big is the whole payload, when the
ceiling bounds only one block of it?** #1560's ruling is that the
UserPromptSubmit payload is bounded per block and that no bound spans the
blocks, so the sum is a figure worth having rather than a bound worth
adding. It fires the `CADENCE_LOCKS` / `CADENCE_CORE` / `CADENCE_HITS`
store below with every writer live and reports each writer's share, in
estimated tokens:

* the whole payload on stdout, 10349;
  <!-- derived: scripts/measure_block_ceiling.py#cadence_fire_payload_tokens = 10349 -->
* `<cadence-checkpoint>`, 4236, against the rebuilder's budget of 4000.
  The second bound is **soft**, and this arm measures that rather than
  citing #1546 for it: on the same fire the lane's own `budget_used`
  attribute reports 15798 characters packed against a budget of 16000,
  which stays near the limit after moving to rendered-line packing (#2024);
  <!-- derived: scripts/measure_block_ceiling.py#cadence_fire_checkpoint_tokens = 4236 -->
  <!-- derived: scripts/measure_block_ceiling.py#cadence_fire_rebuilder_budget = 4000 -->
  <!-- derived: scripts/measure_block_ceiling.py#cadence_fire_rebuild_budget_used_chars = 15798 -->
  <!-- derived: scripts/measure_block_ceiling.py#cadence_fire_rebuild_budget_chars = 16000 -->
* the `<aelfrice-memory>` envelope as `_write_memory_block` wrote it,
  5898, inside its ceiling of 6000 after the trim;
  <!-- derived: scripts/measure_block_ceiling.py#cadence_fire_memory_tokens = 5898 -->
  <!-- derived: scripts/measure_block_ceiling.py#cadence_fire_block_ceiling = 6000 -->
* `<aelfrice-phantom-opportunity>`, 99, and
  `<aelfrice-phantom-promotion-opportunity>`, 116 — the two writers with
  no token budget of any kind.
  <!-- derived: scripts/measure_block_ceiling.py#cadence_fire_phantom_opportunity_tokens = 99 -->
  <!-- derived: scripts/measure_block_ceiling.py#cadence_fire_phantom_promotion_tokens = 116 -->

The four writers are enumerated from `user_prompt_submit` itself, not
from the two with budgets: the cadence write, the memory envelope
(through `_write_memory_block`, whose two call sites are the mutually
exclusive retrieval and `elif gate_skip:` branches, so at most one of
them fires), and the two phantom notes. Every lane is default-off and
this arm enables each explicitly; the figure describes a configured
store, never a stock install.

**The `--cadence` figures exclude the `<cadence-resume>` recap**, and the
arm refuses to print them if that stops being true. The recap is read
from a cache a *prior* session's Stop-side cadence fire wrote, and this
arm's work directory is fresh, so `_maybe_read_cadence_resume` returns
empty and nothing is prepended to the sub-block. The recap is charged to
the same `<aelfrice-memory>` envelope when it is present — it simply is
not present here, which is why it needs an arm of its own.

`--resume-drop` is that arm, and answers the seventh question: **what
does the ceiling's dropper do to the #871 recap, and what does the
envelope lose to it?** It fires one Stop-side P1 cadence checkpoint to
write a genuine resume cache, then fires three independently seeded
`RESUME_LOCKS` / `RESUME_CORE` / `RESUME_HITS` stores: the recap
untrimmed, the recap at the shipped ceiling, and the same prompt at the
same ceiling with no recap. It is the producer #1564 was ruled on, so the
two pairs below are its before and after.

* the recap's own `<belief>` elements, 60 untrimmed against 0 after the
  trim. Since #1564 the recap is a lane of its own ahead of `<core>` and
  sheds whole, wrapper included, rather than being trimmed to a fragment.
  Every lock this fixture seeds is frozen tier and `<locked>` renders it
  uncapped in the same envelope, so #1570's exemption — which keeps a lock
  only when the cut would be its last render — keeps nothing here;
  <!-- derived: scripts/measure_block_ceiling.py#resume_recap_elements_untrimmed = 60 -->
  <!-- derived: scripts/measure_block_ceiling.py#resume_recap_elements_trimmed = 0 -->
* prompt-matched beliefs reaching the model, 10 without the recap and 10
  with it, of 20 seeded. Both an element and a `seen` pointer count as
  reaching it, so #1547's dedupe is not read as a loss. Before #1564 this
  pair read 6 against 0 (at the pre-#1995 1500-token budget): the recap sat
  at the head of the per-turn hits bucket, so the hits shed first, and the
  recap's ids also collapsed the surviving hits to `seen` pointers the trim
  then deleted.
  <!-- derived: scripts/measure_block_ceiling.py#resume_hits_without_recap = 10 -->
  <!-- derived: scripts/measure_block_ceiling.py#resume_hits_with_recap = 10 -->

The three arms get a store each rather than sharing one, because a fire
writes `last_retrieved_at` on every belief it renders and so reorders the
next fire's retrieval; on a shared store part of the reported difference
would be the arms' order rather than the recap.

`transcript_path` is `/dev/null` on the three fires under test, and that
is load-bearing: with a real window the rebuild lane re-queries and the
per-turn hit lane comes back empty, and a fixture with no hits cannot
show a hit being displaced. The Stop-side fire that writes the cache is
the one that gets the window.

Usage:
    uv run python scripts/measure_block_ceiling.py
    uv run python scripts/measure_block_ceiling.py --lock-chars 150 200 700
    uv run python scripts/measure_block_ceiling.py --max-locks 400 --json
    uv run python scripts/measure_block_ceiling.py --lanes
    uv run python scripts/measure_block_ceiling.py --gate-skip
    uv run python scripts/measure_block_ceiling.py --reference-tier
    uv run python scripts/measure_block_ceiling.py --exploration
    uv run python scripts/measure_block_ceiling.py --cadence
    uv run python scripts/measure_block_ceiling.py --resume-drop
    uv run python scripts/measure_block_ceiling.py --dry-run
    uv run python scripts/measure_block_ceiling.py --emit-figures

`--emit-figures` is the protocol `scripts/check_derived_figures.py` speaks: a
JSON object of key -> value on stdout and nothing else, so CI re-runs this
sweep and hard-fails when a published crossing no longer matches it.

Exits non-zero if no crossing is found below `--max-locks`, which means
either the ceiling moved or the fixture stopped growing the block. Under
`--lanes` it exits non-zero if the ceiling dropped nothing, which would
make the comparison vacuous; under `--reference-tier` if the two tiers
agree on **any one** write, naming the writes they agree on, because every
write is bounded by the tier now and a single equal column is a
regression; under `--exploration` if the slot never fired or the
ceiling dropped nothing; and under `--cadence` if any one of the four
writers was absent (the total would be a sum over fewer lanes than it
names), if the memory envelope overran its own ceiling, or if the
payload did not exceed it, or if the cadence block carried no
`budget_used` attribute to read the soft bound off, or if the fire
carried a `<cadence-resume>` recap the figures are published as
excluding; and under `--resume-drop` if the untrimmed or the control arm's recap is
not the one it was supposed to have, if the Stop-side fire wrote no
cache, if the untrimmed recap carries no `<belief>` element for the
dropper to act on, if the ceiling dropped nothing, or if the control arm
reached no prompt-matched belief — a comparison from nothing to nothing
would print as a figure while saying nothing. The trimmed arm's recap is
deliberately not a precondition: since #1564 the ceiling sheds it whole,
so requiring the wrapper there would refuse to print the result.

`--payload` answers the #1639 question: **does the whole stdout fit the
host's inline limit?** It fires the `--cadence` store and a 300-lock store
twice each, with `HOOK_PAYLOAD_CHAR_LIMIT` lifted and in force, and prints
each total in characters. It exits non-zero if a lifted fire already fits
(the bound would be doing no work), if a bounded fire exceeds the limit, if
the bounded cadence fire lost its checkpoint, or if the bounded lock fire
cut locks without the line that names them. Every other arm runs under
`_payload_bound_lifted`, so it measures the per-block machinery it names
rather than the payload bound, which is tighter on every fixture here.

The `--reference-tier` guard is per write rather than over the set on
purpose. An "equal on every write" guard passes as long as one write
differs, and until #1558 one did: turn two and `session_start` bounded
while both first-prompt writes read the same figure at either tier. The
guard that was meant to catch that defect was satisfied by it.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import contextlib  # noqa: E402
from collections.abc import Iterator  # noqa: E402

import aelfrice.hook as _hook  # noqa: E402
# Bound once at import, as the `from` form would: the lifted-limit run
# below patches `_hook.HOOK_PAYLOAD_CHAR_LIMIT`, and these names must
# keep the shipped value through it.
HOOK_BLOCK_TOKEN_CEILING = _hook.HOOK_BLOCK_TOKEN_CEILING
HOOK_PAYLOAD_CHAR_LIMIT = _hook.HOOK_PAYLOAD_CHAR_LIMIT
_audit_tokens_from_block = _hook._audit_tokens_from_block
session_start = _hook.session_start
user_prompt_submit = _hook.user_prompt_submit
from aelfrice.models import (  # noqa: E402
    BELIEF_FACTUAL,
    BELIEF_SPECULATIVE,
    CORE_MIN_POSTERIOR_FEEDBACK_EVENTS,
    LOCK_NONE,
    LOCK_TIER_FROZEN,
    LOCK_TIER_REFERENCE,
    LOCK_USER,
    ORIGIN_SPECULATIVE,
    RETENTION_SNAPSHOT,
    Belief,
)
from aelfrice.rebuild_log import (  # noqa: E402
    DEFAULT_REBUILDER_TOKEN_BUDGET,
)
from aelfrice.sentiment_feedback import (  # noqa: E402
    SENTIMENT_INFERRED_SOURCE,
)
from aelfrice.store import MemoryStore  # noqa: E402

# Long enough to clear the #674 prompt-shape gate, so the fire takes the
# retrieval branch rather than the gate-skip one.
PROMPT = "tell me everything about the locked material please"

# Large enough that no fixture here reaches it.
_LIFTED_LIMIT = 10**9


@contextlib.contextmanager
def _scratch(prefix: str) -> Iterator[Path]:
    """A fresh folder in the system temp folder, removed on exit (#1847).

    Every fire below seeds its own store in one of these, and a test run
    fires hundreds, so a folder left behind builds up there.
    """
    with tempfile.TemporaryDirectory(prefix=prefix) as tmp:
        yield Path(tmp)


@contextlib.contextmanager
def _payload_bound_lifted() -> Iterator[None]:
    """Run a fire with the #1639 payload bound lifted and every other bound on.

    Every arm below except `--payload` measures the per-block machinery --
    `HOOK_BLOCK_TOKEN_CEILING`, the shed order, the reference tier, the
    rebuilder's soft budget -- and publishes figures a released CHANGELOG
    cites. Since #1639, `HOOK_PAYLOAD_CHAR_LIMIT` bounds the whole payload
    and is tighter than that ceiling on every fixture here, so with it in
    force these arms would measure the payload bound instead of what they
    name. Lifting it isolates the machinery they describe, which still runs
    inside the payload bound. `--payload` measures the bound itself.

    The module global covers the sites that read it at call time. The
    `room_chars` default of `_write_memory_block` was bound when the module
    was imported, so the function is wrapped as well.
    """
    original_limit = _hook.HOOK_PAYLOAD_CHAR_LIMIT
    original_write = _hook._write_memory_block

    def lifted_write(body, *, stdout, stderr, room_chars=_LIFTED_LIMIT, **kw):
        # #1944: pass the user-scope ids and any later keyword through.
        return original_write(
            body, stdout=stdout, stderr=stderr, room_chars=room_chars, **kw,
        )

    _hook.HOOK_PAYLOAD_CHAR_LIMIT = _LIFTED_LIMIT
    _hook._write_memory_block = lifted_write
    try:
        yield
    finally:
        _hook.HOOK_PAYLOAD_CHAR_LIMIT = original_limit
        _hook._write_memory_block = original_write

# Under `hook._MIN_PROMPT_LEN` (12), so `_should_skip_bm25` refuses BM25 and
# the fire takes the `elif gate_skip:` emit path instead of the retrieval one.
GATED_PROMPT = "ok"

# The term the `--lanes` prompt is built around. Only the hit lane carries
# it, so a surviving-element count separates prompt-matched content from
# prompt-independent content by construction.
LANE_WORD = "banana"
LANE_PROMPT = f"tell me everything about the {LANE_WORD} please"

_ELEMENT_ID_RE = re.compile(r'<belief id="([^"]+)"')
# The manifest form of the same belief. `hook._SEEN_MANIFEST_RE` is the
# authority on the shape; this is the id-only reader the arms below need,
# and it is kept identical to that pattern's prefix on purpose.
_SEEN_ID_RE = re.compile(r'^  seen (.+?): ".*"$', re.MULTILINE)


def _belief(
    bid: str, content: str, *, locked: bool = False, alpha: float = 1.0,
) -> Belief:
    return Belief(
        id=bid,
        content=content,
        content_hash=f"h_{bid}",
        alpha=alpha,
        beta=1.0,
        type=BELIEF_FACTUAL,
        lock_level=LOCK_USER if locked else LOCK_NONE,
        locked_at="2026-04-26T00:00:00Z" if locked else None,
        created_at="2026-04-26T00:00:00Z",
        last_retrieved_at=None,
    )


def _lock(index: int, chars: int) -> Belief:
    return _belief(
        f"L{index:031d}", "lockword " + "q" * chars, locked=True,
    )


def _insert(store: MemoryStore, b: Belief) -> None:
    """Insert `b`. An unlocked belief seeded above the flat prior also gets
    the feedback rows the core posterior arm counts
    (`CORE_MIN_POSTERIOR_FEEDBACK_EVENTS`), so it renders in `<core>` as
    its alpha says it should; alpha and beta are left as seeded."""
    store.insert_belief(b)
    if b.lock_level != LOCK_NONE or b.alpha <= 1.0:
        return
    for _ in range(CORE_MIN_POSTERIOR_FEEDBACK_EVENTS):
        store.insert_feedback_event(
            b.id, 1.0, SENTIMENT_INFERRED_SOURCE, b.created_at,
        )


def fire(n_locks: int, chars: int) -> tuple[int, str]:
    """Run one hook fire against a store of `n_locks` locks of `chars`."""
    with _scratch("aelf-ceiling-") as work:
        db = work / "memory.db"
        store = MemoryStore(str(db))
        try:
            for i in range(n_locks):
                _insert(store, _lock(i, chars))
        finally:
            store.close()
        os.environ["AELFRICE_DB"] = str(db)
        sout, serr = io.StringIO(), io.StringIO()
        payload = json.dumps(
            {
                "session_id": f"measure-{chars}-{n_locks}",
                "transcript_path": "/dev/null",
                "cwd": str(work),
                "hook_event_name": "UserPromptSubmit",
                "prompt": PROMPT,
            }
        )
        rc = user_prompt_submit(stdin=io.StringIO(payload), stdout=sout, stderr=serr)
        if rc != 0:
            raise SystemExit(f"hook returned {rc}")
        return _audit_tokens_from_block(sout.getvalue()), serr.getvalue()


def gate_skip_tokens(n_locks: int, chars: int) -> int:
    """Size of the untrimmed gate-skip block, in estimated tokens.

    The figure `hook._write_memory_block`, the `elif gate_skip:` branch, the
    CHANGELOG entry and `test_hook_injection_ceiling_wiring.py` all publish
    for "the branch that was unbounded". The ceiling is disabled for the
    fire, because the shipped code now bounds this branch and the published
    number is what it emits without that bound — the locks are exempt from
    the drop, so on a lock-only store the two differ only in the stderr note.

    `chars` is the padding, not the content length: `_lock` prepends
    `"lockword "`, so `chars=150` is a 159-character lock. The distinction is
    worth 675 tokens at 300 locks (17,201 against 16,526), which is the size
    of the confusion this key exists to prevent.
    """
    with _scratch("aelf-gateskip-") as work:
        db = work / "memory.db"
        store = MemoryStore(str(db))
        try:
            for i in range(n_locks):
                _insert(store, _lock(i, chars))
        finally:
            store.close()
        os.environ["AELFRICE_DB"] = str(db)
        previous = os.environ.get("AELFRICE_HOOK_BLOCK_CEILING")
        os.environ["AELFRICE_HOOK_BLOCK_CEILING"] = "0"
        try:
            sout, serr = io.StringIO(), io.StringIO()
            payload = json.dumps(
                {
                    "session_id": f"gateskip-{chars}-{n_locks}",
                    "transcript_path": "/dev/null",
                    "cwd": str(work),
                    "hook_event_name": "UserPromptSubmit",
                    "prompt": GATED_PROMPT,
                }
            )
            rc = user_prompt_submit(
                stdin=io.StringIO(payload), stdout=sout, stderr=serr
            )
            if rc != 0:
                raise SystemExit(f"hook returned {rc}")
            return _audit_tokens_from_block(sout.getvalue())
        finally:
            # Restore, so a later crossing sweep in the same process is not
            # measured against a disabled ceiling.
            if previous is None:
                os.environ.pop("AELFRICE_HOOK_BLOCK_CEILING", None)
            else:
                os.environ["AELFRICE_HOOK_BLOCK_CEILING"] = previous


def fire_lanes(ceiling: int | None) -> dict[str, object]:
    """One mixed-store fire; return how much of each lane survived.

    The store holds `n_locks` user locks, `n_core` corroborated beliefs
    that do NOT carry `LANE_WORD`, and `n_hits` unlocked beliefs that do.
    So the `<core>` section is prompt-independent and the per-turn hits
    are exactly the prompt-matched lane, and counting survivors of each in
    the emitted block says which one the ceiling shed.

    `ceiling=None` uses the shipped default; an integer is exported as
    `AELFRICE_HOOK_BLOCK_CEILING`, where `0` disables the trim entirely
    and gives the untrimmed control arm.
    """
    n_locks, n_core, n_hits = 50, 20, 20
    with _scratch("aelf-lanes-") as work:
        db = work / "memory.db"
        core_ids: list[str] = []
        hit_ids: list[str] = []
        store = MemoryStore(str(db))
        try:
            for i in range(n_locks):
                _insert(store, _lock(i, 150))
            for i in range(n_core):
                bid = f"C{i:031d}"
                _insert(store, 
                    _belief(
                        bid, "coreword unrelated material " + "w" * 200, alpha=4.0,
                    )
                )
                core_ids.append(bid)
            for i in range(n_hits):
                bid = f"H{i:031d}"
                # #2023: a distinct prefix per hit at the same length, as the
                # hook drops a hit whose rendered text repeats an earlier one.
                _insert(store, 
                    _belief(bid, f"{i:03d} {LANE_WORD} fact " + "z" * 396)
                )
                hit_ids.append(bid)
        finally:
            store.close()
        os.environ["AELFRICE_DB"] = str(db)
        if ceiling is None:
            os.environ.pop("AELFRICE_HOOK_BLOCK_CEILING", None)
        else:
            os.environ["AELFRICE_HOOK_BLOCK_CEILING"] = str(ceiling)
        sout, serr = io.StringIO(), io.StringIO()
        payload = json.dumps(
            {
                "session_id": f"lanes-{ceiling}",
                "transcript_path": "/dev/null",
                "cwd": str(work),
                "hook_event_name": "UserPromptSubmit",
                "prompt": LANE_PROMPT,
            }
        )
        rc = user_prompt_submit(stdin=io.StringIO(payload), stdout=sout, stderr=serr)
        if rc != 0:
            raise SystemExit(f"hook returned {rc}")
        out, err = sout.getvalue(), serr.getvalue()
        rendered = set(_ELEMENT_ID_RE.findall(out))
        dropped = re.search(r"dropped (\d+) belief element", err)
        return {
            "ceiling": ceiling if ceiling is not None else HOOK_BLOCK_TOKEN_CEILING,
            "tokens": _audit_tokens_from_block(out),
            "hits": sum(1 for b in hit_ids if b in rendered),
            "n_hits": n_hits,
            "core": sum(1 for b in core_ids if b in rendered),
            "n_core": n_core,
            "dropped": int(dropped.group(1)) if dropped else 0,
        }


REF_LOCK_CHARS = 30_026
REF_LOCK_CONTENT = "lockword " + "q" * (REF_LOCK_CHARS - len("lockword "))
REF_LOCK_ID = "L" + "0" * 31
# A second prompt of the same session. Any prompt over `_MIN_PROMPT_LEN`
# does; it is spelled out so the turn-two arm is reproducible.
REF_TURN_TWO_PROMPT = "turn two: tell me more about the locked material"
REF_WRITES = (
    "gate_skip_first", "retrieval_first", "turn_two", "session_start",
)


@contextlib.contextmanager
def _reference_lock_store(tier: str) -> Iterator[tuple[Path, Path]]:
    """A store holding exactly one 30,026-character lock at `tier`, in a
    folder removed on exit."""
    with _scratch("aelf-reflock-") as work:
        db = work / "memory.db"
        store = MemoryStore(str(db))
        try:
            _insert(store, 
                Belief(
                    id=REF_LOCK_ID,
                    content=REF_LOCK_CONTENT,
                    content_hash="h_reflock",
                    alpha=1.0,
                    beta=1.0,
                    type=BELIEF_FACTUAL,
                    lock_level=LOCK_USER,
                    lock_tier=tier,
                    locked_at="2026-04-26T00:00:00Z",
                    created_at="2026-04-26T00:00:00Z",
                    last_retrieved_at=None,
                )
            )
        finally:
            store.close()
        yield work, db


def _fire_for_reference(
    work: Path, db: Path, *, prompt: str | None, session_id: str,
) -> str:
    """One hook fire against `db` with the ceiling disabled.

    `prompt=None` fires `session_start` instead of `user_prompt_submit`.
    The ceiling is off for the same reason `gate_skip_tokens` turns it
    off: what is being measured is what the render path produces, and a
    lock-only store is exempt from the drop anyway, so the two arms
    would differ only in the stderr note.
    """
    os.environ["AELFRICE_DB"] = str(db)
    previous = os.environ.get("AELFRICE_HOOK_BLOCK_CEILING")
    os.environ["AELFRICE_HOOK_BLOCK_CEILING"] = "0"
    try:
        sout, serr = io.StringIO(), io.StringIO()
        payload: dict[str, object] = {
            "session_id": session_id,
            "transcript_path": "/dev/null",
            "cwd": str(work),
        }
        if prompt is None:
            payload["hook_event_name"] = "SessionStart"
            rc = session_start(
                stdin=io.StringIO(json.dumps(payload)),
                stdout=sout,
                stderr=serr,
            )
        else:
            payload["hook_event_name"] = "UserPromptSubmit"
            payload["prompt"] = prompt
            rc = user_prompt_submit(
                stdin=io.StringIO(json.dumps(payload)),
                stdout=sout,
                stderr=serr,
            )
        if rc != 0:
            raise SystemExit(f"hook returned {rc}")
        return sout.getvalue()
    finally:
        if previous is None:
            os.environ.pop("AELFRICE_HOOK_BLOCK_CEILING", None)
        else:
            os.environ["AELFRICE_HOOK_BLOCK_CEILING"] = previous


def reference_tier_table() -> dict[str, dict[str, int]]:
    """Both tiers, with the vacuity guard the figures depend on.

    Equal columns mean the reference tier is inert on that write, and the
    figures would still be publishable — a run that had lost the bound
    would emit a table, not an error. The guard is here rather than in the
    CLI arm so `--emit-figures` inherits it.

    **Per write, not over the set.** Until #1558 the two first-prompt
    writes were equal at both tiers while turn two and `session_start`
    differed, so an "equal on every write" guard was satisfied by the
    defect it was meant to catch. Every write now bounds, so a single
    equal column is a regression rather than a scope.
    """
    rows = {
        tier: reference_tier(tier)
        for tier in (LOCK_TIER_FROZEN, LOCK_TIER_REFERENCE)
    }
    inert = [
        w
        for w in REF_WRITES
        if rows[LOCK_TIER_FROZEN][w] == rows[LOCK_TIER_REFERENCE][w]
    ]
    if inert:
        raise SystemExit(
            "the two lock tiers agree on "
            f"{', '.join(inert)}: the reference tier is inert there and the "
            "table would be vacuous"
        )
    return rows


def reference_tier(tier: str) -> dict[str, int]:
    """Estimated tokens of each write, for one lock demoted to `tier`.

    What #1558 closed, measured: `_build_session_start_subblock`'s
    `<locked>` loop rendered every lock verbatim with no
    `is_reference_lock` branch, unlike `_split_belief_lines`, which
    diverts a reference lock to `retrieval.lock_manifest_line`. Those are
    the only two lanes that ever render a lock — `<core>`'s renderer,
    `_core_belief_line`, has no such branch either, but the
    `core_candidates` loop above it skips every id in
    `store.list_locked_beliefs()`, so `<core>` is covered by exclusion and
    is handed no lock of either tier. So the bounded tier was honoured
    everywhere except the envelope that embeds the session-start
    sub-block — which is a session's first prompt, and a first prompt is
    when a lock-only store overruns. That loop diverts too now, and the
    two first-prompt writes moved from equal columns to an order of
    magnitude apart. Running this for both tiers is what makes the pair a
    measurement rather than an assertion.

    **The fixture is the figure.** These numbers are a function of the
    lock's content, not just its length: on the reference arm the block
    carries `lock_manifest_line`, whose topic is `_lock_topic` of that
    content, capped at 80 characters. An earlier revision of this table
    published 7,784 / 244 / 221 on the three manifest-bearing writes —
    48 characters, 12 estimated tokens, below what the fixture above
    produces — from a store nothing recorded. That is why the fixture is
    a module constant and the table has a producer.
    """
    out: dict[str, int] = {}
    with _reference_lock_store(tier) as (work, db):
        out["gate_skip_first"] = _audit_tokens_from_block(
            _fire_for_reference(
                work, db, prompt=GATED_PROMPT, session_id=f"gs-{tier}",
            )
        )
    with _reference_lock_store(tier) as (work, db):
        out["retrieval_first"] = _audit_tokens_from_block(
            _fire_for_reference(
                work, db, prompt=PROMPT, session_id=f"r1-{tier}",
            )
        )
        # Same store and same session id, so the second fire is turn two
        # and the `<session-start>` sub-block is gone from the envelope.
        out["turn_two"] = _audit_tokens_from_block(
            _fire_for_reference(
                work, db, prompt=REF_TURN_TWO_PROMPT, session_id=f"r1-{tier}",
            )
        )
    with _reference_lock_store(tier) as (work, db):
        out["session_start"] = _audit_tokens_from_block(
            _fire_for_reference(work, db, prompt=None, session_id=f"ss-{tier}")
        )
    return out


def exploration_slot() -> dict[str, object]:
    """Does the #1279 slot change the block the ceiling emits?

    The drawn belief is appended to the tail of the pack and the ceiling
    sheds the per-turn lane tail-first, so on an over-ceiling block the
    draw is the first element deleted: the `exploration_events` row —
    written upstream, before the ceiling runs — can name a belief the
    model never saw. This fires one store twice, with the slot on and
    off, and compares the emitted bytes.

    Returns the emitted token count, whether the two blocks are
    byte-identical, and how many of the ledger's drawn and displaced ids
    reached the block.

    **The vacuity guard is in here, not in the caller.** A run in which
    the slot never fired, or in which the ceiling dropped nothing,
    satisfies `drawn_emitted == 0` and reports the same token count as
    the shipped fixture — so a `--emit-figures` run that had lost the
    slot would publish figures identical to a run that had it. Guarding
    only the `--exploration` CLI arm left exactly that hole: running
    both arms with the slot off passed the derived-figures gate.
    """
    n_locks, n_core, n_hits = 60, 20, 12
    slot_env = (
        "AELFRICE_EXPLORATION",
        "AELFRICE_EXPLORATION_CADENCE",
        "AELFRICE_EXPLORATION_SLOTS",
    )

    @contextlib.contextmanager
    def build() -> Iterator[tuple[Path, Path]]:
        with _scratch("aelf-explore-") as work:
            db = work / "memory.db"
            store = MemoryStore(str(db))
            try:
                for i in range(n_locks):
                    _insert(store, _lock(i, 150))
                for i in range(n_core):
                    _insert(store, 
                        _belief(
                            f"C{i:031d}",
                            "coreword unrelated material " + "w" * 200,
                            alpha=4.0,
                        )
                    )
                for i in range(n_hits):
                    _insert(store, 
                        _belief(f"H{i:031d}", f"{i:03d} {LANE_WORD} fact " + "z" * 396)
                    )
            finally:
                store.close()
            yield work, db

    def run(work: Path, db: Path, *, slot_on: bool) -> tuple[str, str]:
        os.environ["AELFRICE_DB"] = str(db)
        os.environ.pop("AELFRICE_HOOK_BLOCK_CEILING", None)
        for name in slot_env:
            os.environ.pop(name, None)
        if slot_on:
            for name in slot_env:
                os.environ[name] = "1"
        sout, serr = io.StringIO(), io.StringIO()
        payload = json.dumps(
            {
                "session_id": "explore",
                "transcript_path": "/dev/null",
                "cwd": str(work),
                "hook_event_name": "UserPromptSubmit",
                "prompt": LANE_PROMPT,
            }
        )
        rc = user_prompt_submit(
            stdin=io.StringIO(payload), stdout=sout, stderr=serr
        )
        for name in slot_env:
            os.environ.pop(name, None)
        if rc != 0:
            raise SystemExit(f"hook returned {rc}")
        return sout.getvalue(), serr.getvalue()

    with build() as (work_off, db_off):
        off, _ = run(work_off, db_off, slot_on=False)
    with build() as (work_on, db_on):
        on, err_on = run(work_on, db_on, slot_on=True)
        store = MemoryStore(str(db_on))
        try:
            rows = [
                (json.loads(r["drawn_ids"]), json.loads(r["displaced_ids"]))
                for r in store._conn.execute(
                    "SELECT drawn_ids, displaced_ids FROM exploration_events"
                )
            ]
        finally:
            store.close()

    rendered = set(_ELEMENT_ID_RE.findall(on))
    drawn = [bid for row in rows for bid in row[0]]
    displaced = [bid for row in rows for bid in row[1]]
    dropped_match = re.search(r"dropped (\d+) belief element", err_on)
    n_dropped = int(dropped_match.group(1)) if dropped_match else 0
    if not rows:
        raise SystemExit(
            "exploration slot did not fire: the comparison would be vacuous"
        )
    if not n_dropped:
        raise SystemExit(
            "the ceiling dropped nothing: the comparison would be vacuous"
        )
    return {
        "tokens": _audit_tokens_from_block(on),
        "identical": on == off,
        "sha256": hashlib.sha256(on.encode()).hexdigest(),
        "ledger_rows": len(rows),
        "drawn": len(drawn),
        "drawn_emitted": sum(1 for b in drawn if b in rendered),
        "displaced": len(displaced),
        "displaced_emitted": sum(1 for b in displaced if b in rendered),
        "dropped": n_dropped,
    }


CADENCE_K = 5
# The store the payload is measured against. Named rather than typed at
# the loops, so the `--dry-run` line and any prose about the fixture read
# the same numbers the fire seeds.
CADENCE_LOCKS = 60
CADENCE_CORE = 20
CADENCE_HITS = 20
CADENCE_SESSION = "cadence-payload"
CADENCE_TURNS = 6
# Novel entities the store has never seen, so the #980 new-entity signal
# fires deterministically. CamelCase, a path and a version are `named`
# entity kinds; `detect_novel_entities` skips loose noun phrases.
CADENCE_PROMPT = (
    f"tell me everything about the {LANE_WORD} please, and about "
    "ZorbaxQuux, /srv/zorbax/quux.txt and v9.9.9"
)
CADENCE_PHANTOM_ID = "P" + "0" * 31
# The rebuild lane's own report of what it packed against what it was
# given, in characters, as `<retrieved-beliefs budget_used="N/M">`. #1546
# records that this can read N > M; reading it off the fire is what makes
# "the second bound is soft" a measurement rather than a citation.
CADENCE_BUDGET_USED_RE = re.compile(r'budget_used="(\d+)/(\d+)"')
# The #871 recap's own tags. Named up here because `cadence_payload`
# asserts their *absence* — its figures are published as excluding the
# recap — and `resume_drop` below asserts their presence.
RESUME_OPEN = "<cadence-resume"
RESUME_CLOSE = "</cadence-resume>"
CADENCE_BLOCKS = (
    ("cadence_checkpoint", "<cadence-checkpoint>", "</cadence-checkpoint>"),
    ("memory", "<aelfrice-memory>", "</aelfrice-memory>"),
    (
        "phantom_opportunity",
        "<aelfrice-phantom-opportunity>",
        "</aelfrice-phantom-opportunity>",
    ),
    (
        "phantom_promotion",
        "<aelfrice-phantom-promotion-opportunity>",
        "</aelfrice-phantom-promotion-opportunity>",
    ),
)


def _cadence_store(work: Path) -> Path:
    """A store that fills every lane of the cadence fire.

    Locks, `<core>` beliefs and `LANE_WORD` hits size the
    `<aelfrice-memory>` envelope past its ceiling, so the hard bound is
    measured acting rather than idle. The speculative belief with three
    corroborations across three sessions is what
    `store.find_promotable_phantoms` selects, which is the only way to
    reach the fourth writer.
    """
    db = work / "memory.db"
    store = MemoryStore(str(db))
    try:
        for i in range(CADENCE_LOCKS):
            _insert(store, _lock(i, 150))
        for i in range(CADENCE_CORE):
            _insert(store, 
                _belief(
                    f"C{i:031d}",
                    f"{i:03d} coreword unrelated material " + "w" * 196,
                    alpha=4.0,
                )
            )
        for i in range(CADENCE_HITS):
            _insert(store, 
                _belief(f"H{i:031d}", f"{i:03d} {LANE_WORD} fact " + "z" * 396)
            )
        _insert(store, 
            Belief(
                id=CADENCE_PHANTOM_ID,
                content=f"a speculative claim about the {LANE_WORD} cellar",
                content_hash="h_phantom",
                alpha=0.3,
                beta=1.0,
                type=BELIEF_SPECULATIVE,
                origin=ORIGIN_SPECULATIVE,
                lock_level=LOCK_NONE,
                locked_at=None,
                created_at="2026-01-01T00:00:00Z",
                last_retrieved_at=None,
                retention_class=RETENTION_SNAPSHOT,
            )
        )
        # #1635: a day apart. Rows written in one moment are one burst, and
        # the promotion selectors now need two episodes an hour apart.
        for day, session in enumerate(("s1", "s2", "s3"), start=1):
            store.record_corroboration(
                CADENCE_PHANTOM_ID,
                source_type="filesystem_ingest",
                session_id=session,
                ts=f"2026-01-{day:02d}T00:00:00+00:00",
            )
    finally:
        store.close()
    return db


def _cadence_transcript(work: Path, session: str) -> Path:
    """A host-format transcript, so the real rebuilder has a window.

    `_read_recent_for_pre_compact` prefers the canonical
    `turns.jsonl` and falls back to `payload.transcript_path`; the work
    directory is not a git checkout, so the fallback is what this file
    feeds. Nothing here is stubbed: the `<cadence-checkpoint>` body is
    whatever `rebuild_v14` packs against the store above, which is the
    point — a canned body would measure the fixture, not the lane.
    """
    path = work / "transcript.jsonl"
    lines: list[str] = []
    for i in range(CADENCE_TURNS):
        lines.append(json.dumps({
            "type": "user",
            "sessionId": session,
            "message": {
                "role": "user",
                "content": f"what do we know about the {LANE_WORD} store {i}",
            },
        }))
        lines.append(json.dumps({
            "type": "assistant",
            "sessionId": session,
            "message": {
                "role": "assistant",
                "content": [{
                    "type": "text",
                    "text": (
                        f"the {LANE_WORD} store holds coreword unrelated "
                        f"material {i}"
                    ),
                }],
            },
        }))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def cadence_payload() -> dict[str, object]:
    """One cadence-enabled fire: the whole payload, and each writer's share.

    `HOOK_BLOCK_TOKEN_CEILING` bounds the `<aelfrice-memory>` envelope.
    It is not the only thing `user_prompt_submit` writes to stdout, and
    #1560's question is what the fire's *total* reaches when every writer
    is live. All four are enumerated from the source rather than assumed:
    the `<cadence-checkpoint>` write, the memory envelope through
    `_write_memory_block` (whose two call sites are the mutually
    exclusive retrieval and `elif gate_skip:` branches, so at most one
    fires), and the two phantom notes.

    Each of the three lanes this arm enables is default-off, so the
    figure describes a configured store and never a stock install; of the
    three, `[cadence] enabled` gates by far the largest block.

    The guards below refuse a vacuous run. A fire missing any writer
    would still print a total — a smaller one, with nothing saying a lane
    was absent; a memory envelope over its own ceiling would make "each
    block is within its own bound" false while the sum it feeds stayed
    publishable; and a payload that fits inside the ceiling is not the
    arithmetic this arm exists to report.
    """
    out = _cadence_fire()
    return _cadence_rows(out)


def _cadence_fire() -> str:
    """Seed the cadence store, fire UPS once, and return its stdout."""
    with _scratch("aelf-cadence-") as work:
        db = _cadence_store(work)
        transcript = _cadence_transcript(work, CADENCE_SESSION)
        (work / ".aelfrice.toml").write_text(
            "[cadence]\n"
            "enabled = true\n"
            'policy = "p1_every_k_turns"\n'
            f"k = {CADENCE_K}\n"
            "[phantom_generation]\n"
            "enabled = true\n"
            "[phantom_promotion]\n"
            "enabled = true\n"
            # Core evidence rows flip has_confidence_moved() (#2042); keep
            # exploration off here so cadence_payload measures the four named
            # writers without changing the published #1560 figures.
            "[retrieval]\n"
            "exploration_enabled = false\n",
            encoding="utf-8",
        )
        # The session ring UPS-side cadence reads its `fire_idx` from. `k`
        # divides it, so `should_fire` says yes on this fire.
        (db.parent / "session_injected_ids.json").write_text(
            json.dumps({
                "session_id": CADENCE_SESSION,
                "ring": [],
                "ring_max": 200,
                "next_fire_idx": CADENCE_K,
                "evicted_total": 0,
            }),
            encoding="utf-8",
        )
        os.environ["AELFRICE_DB"] = str(db)
        os.environ.pop("AELFRICE_HOOK_BLOCK_CEILING", None)
        sout, serr = io.StringIO(), io.StringIO()
        payload = json.dumps({
            "session_id": CADENCE_SESSION,
            "transcript_path": str(transcript),
            "cwd": str(work),
            "hook_event_name": "UserPromptSubmit",
            "prompt": CADENCE_PROMPT,
        })
        rc = user_prompt_submit(stdin=io.StringIO(payload), stdout=sout, stderr=serr)
        if rc != 0:
            raise SystemExit(f"hook returned {rc}")
        return sout.getvalue()


def _cadence_rows(out: str) -> dict[str, object]:
    """The per-writer figures of one cadence fire's stdout, guarded."""
    missing = [
        name for name, open_tag, close_tag in CADENCE_BLOCKS
        if open_tag not in out or close_tag not in out
    ]
    if missing:
        raise SystemExit(
            f"the fire wrote no {', '.join(missing)} block: the payload total "
            "would be a sum over fewer writers than it claims"
        )
    rows: dict[str, object] = {}
    memory_body_tokens = 0
    for name, open_tag, close_tag in CADENCE_BLOCKS:
        if name == "memory":
            # The envelope as `_write_memory_block` wrote it, which is
            # what its bound bounded: `enforce_block_ceiling` is applied
            # to the body, and the body carries `MEMORY_BLOCK_HINT` after
            # the closing tag. The tag span alone under-reports it.
            start = out.index(open_tag)
            end = out.index("<aelfrice-phantom-opportunity>")
        else:
            start = out.index(open_tag)
            end = out.index(close_tag) + len(close_tag)
        tokens = _audit_tokens_from_block(out[start:end])
        rows[f"{name}_tokens"] = tokens
        if name == "memory":
            memory_body_tokens = tokens
    used = CADENCE_BUDGET_USED_RE.search(
        out[: out.index("</cadence-checkpoint>")]
    )
    if used is None:
        raise SystemExit(
            "the cadence block carries no budget_used attribute: the "
            "measured evidence that its bound is soft would be missing "
            "while the rest of the table still published"
        )
    rows["rebuild_budget_used_chars"] = int(used.group(1))
    rows["rebuild_budget_chars"] = int(used.group(2))
    payload_tokens = _audit_tokens_from_block(out)
    rows["payload_tokens"] = payload_tokens
    rows["ceiling"] = HOOK_BLOCK_TOKEN_CEILING
    rows["rebuilder_budget"] = DEFAULT_REBUILDER_TOKEN_BUDGET
    if memory_body_tokens > HOOK_BLOCK_TOKEN_CEILING:
        raise SystemExit(
            f"the memory envelope emitted {memory_body_tokens} tokens against "
            f"a {HOOK_BLOCK_TOKEN_CEILING}-token ceiling: its own bound did "
            "not hold, so the per-block contract is not what this fire shows"
        )
    if payload_tokens <= HOOK_BLOCK_TOKEN_CEILING:
        raise SystemExit(
            "the payload fits inside the block ceiling: this fire does not "
            "show a payload exceeding it and the figure would be vacuous"
        )
    if RESUME_OPEN in out:
        raise SystemExit(
            "this fire carried a <cadence-resume> recap: the figures above "
            "are published as excluding it, so a recap in the fixture would "
            "make that statement false while the sum still printed"
        )
    return rows


# --- #1639: the payload bound itself -------------------------------------
#
# Every other arm runs under `_payload_bound_lifted`. This one does not: it
# fires the same two fixtures with the bound lifted and in force, and
# reports the whole stdout in characters -- the unit the host counts.
PAYLOAD_LOCKS = 300
PAYLOAD_LOCK_CHARS = 150
_LOCK_RE = re.compile(r'<belief id="([^"]+)" lock="user"')


def _locks_fire(n_locks: int, chars: int) -> str:
    """One retrieval-branch UPS fire on a store of `n_locks` user locks."""
    with _scratch("aelf-payload-") as work:
        db = work / "memory.db"
        store = MemoryStore(str(db))
        try:
            for i in range(n_locks):
                _insert(store, _lock(i, chars))
        finally:
            store.close()
        os.environ["AELFRICE_DB"] = str(db)
        os.environ.pop("AELFRICE_HOOK_BLOCK_CEILING", None)
        sout, serr = io.StringIO(), io.StringIO()
        payload = json.dumps({
            "session_id": "payload", "transcript_path": "/dev/null",
            "cwd": str(work), "hook_event_name": "UserPromptSubmit",
            "prompt": PROMPT,
        })
        if user_prompt_submit(stdin=io.StringIO(payload), stdout=sout, stderr=serr):
            raise SystemExit("hook returned non-zero")
        return sout.getvalue()


def payload_bound() -> dict[str, object]:
    """Whole-payload characters with the #1639 bound lifted and in force.

    Refuses a vacuous run: a lifted fire that already fits the limit shows
    no work done by the bound; a bounded fire over it is the defect the
    bound exists to prevent; a bounded cadence fire without its checkpoint
    means the lane was skipped rather than packed; and a bounded lock fire
    that names no omitted lock means the overflow line did not fire.
    """
    with _payload_bound_lifted():
        cadence_lifted = _cadence_fire()
        locks_lifted = _locks_fire(PAYLOAD_LOCKS, PAYLOAD_LOCK_CHARS)
    cadence_bounded = _cadence_fire()
    locks_bounded = _locks_fire(PAYLOAD_LOCKS, PAYLOAD_LOCK_CHARS)
    for name, out in (("cadence", cadence_lifted), ("locks", locks_lifted)):
        if len(out) <= HOOK_PAYLOAD_CHAR_LIMIT:
            raise SystemExit(
                f"the lifted {name} fire fits the payload limit: the bound "
                "does no work on this fixture and the figure would be vacuous"
            )
    for name, out in (("cadence", cadence_bounded), ("locks", locks_bounded)):
        if len(out) > HOOK_PAYLOAD_CHAR_LIMIT:
            raise SystemExit(
                f"the bounded {name} fire wrote {len(out)} characters "
                f"against a {HOOK_PAYLOAD_CHAR_LIMIT}-character limit"
            )
    if "</cadence-checkpoint>" not in cadence_bounded:
        raise SystemExit(
            "the bounded cadence fire carried no checkpoint: it was skipped, "
            "not packed to the room left"
        )
    shown = len(_LOCK_RE.findall(locks_bounded))
    if "user lock(s) did not fit" not in locks_bounded:
        raise SystemExit(
            "the bounded lock fire cut locks without the line that names them"
        )
    return {
        "limit_chars": HOOK_PAYLOAD_CHAR_LIMIT,
        "cadence_chars_lifted": len(cadence_lifted),
        "cadence_chars_bounded": len(cadence_bounded),
        "locks_chars_lifted": len(locks_lifted),
        "locks_chars_bounded": len(locks_bounded),
        "locks_shown_bounded": shown,
        "locks_omitted_bounded": PAYLOAD_LOCKS - shown,
    }


# --- #1560 round two: what the ceiling does to the #871 recap -------------
#
# The same three-lane store as `--lanes`, fired twice at the shipped
# ceiling: once with a `<cadence-resume>` recap in the envelope and once
# without. Counting prompt-matched beliefs on each arm is what separates
# "the recap is charged to this envelope" from "the recap costs the
# prompt its own hits".
RESUME_LOCKS = 40
RESUME_CORE = 20
RESUME_HITS = 20
RESUME_PREV_SESSION = "resume-prev"
RESUME_K = 5


def _resume_store(work: Path) -> Path:
    """Locks, prompt-independent `<core>` rows, and prompt-matched hits.

    Identical in shape to the `--lanes` fixture, so the two arms are
    comparable: only `LANE_WORD` rows are selected by the prompt, which
    is what makes "a prompt-matched belief reached the model" countable.
    """
    db = work / "memory.db"
    store = MemoryStore(str(db))
    try:
        for i in range(RESUME_LOCKS):
            _insert(store, _lock(i, 150))
        for i in range(RESUME_CORE):
            _insert(store, 
                _belief(
                    f"C{i:031d}",
                    "coreword unrelated material " + "w" * 200,
                    alpha=4.0,
                )
            )
        for i in range(RESUME_HITS):
            _insert(store, 
                _belief(f"H{i:031d}", f"{i:03d} {LANE_WORD} fact " + "z" * 396)
            )
    finally:
        store.close()
    return db


def _write_resume_cache(work: Path, db: Path) -> str:
    """Fire the real Stop-side cadence and return the cache it wrote.

    Nothing is stubbed. The recap the UPS hook later injects is whatever
    `_rebuild_and_format` packed on a genuine P1 fire, so its `<belief>`
    elements carry the attribute spelling the rebuilder actually emits —
    which is the half of this measurement a canned body would decide
    rather than observe.
    """
    _maybe_fire_cadence_checkpoint = _hook._maybe_fire_cadence_checkpoint

    (work / ".aelfrice.toml").write_text(
        "[cadence]\n"
        "enabled = true\n"
        'policy = "p1_every_k_turns"\n'
        f"k = {RESUME_K}\n",
        encoding="utf-8",
    )
    (db.parent / "session_injected_ids.json").write_text(
        json.dumps({
            "session_id": RESUME_PREV_SESSION,
            "ring": [],
            "ring_max": 200,
            "next_fire_idx": RESUME_K,
            "evicted_total": 0,
        }),
        encoding="utf-8",
    )
    transcript = _cadence_transcript(work, RESUME_PREV_SESSION)
    # The cache path is derived from `db_path()`, so the Stop-side fire
    # writes it beside this store rather than beside whatever store a
    # previous arm in the same process left exported.
    os.environ["AELFRICE_DB"] = str(db)
    serr = io.StringIO()
    _maybe_fire_cadence_checkpoint(
        {
            "session_id": RESUME_PREV_SESSION,
            "transcript_path": str(transcript),
            "cwd": str(work),
            "hook_event_name": "Stop",
        },
        RESUME_PREV_SESSION,
        serr,
    )
    cache = db.parent / "cadence_resume_cache.json"
    if not cache.exists():
        raise SystemExit(
            "the Stop-side cadence fire wrote no resume cache, so the arm "
            f"has no recap to measure: {serr.getvalue().strip()!r}"
        )
    return cache.read_text(encoding="utf-8")


def _resume_fire(work: Path, db: Path, session: str) -> tuple[str, str]:
    """One first-prompt UPS fire at the shipped ceiling.

    `transcript_path` is `/dev/null` deliberately: a real window here
    re-queries the rebuild lane and empties the per-turn hit lane, and a
    fixture with no hits cannot show a hit being displaced. The recap the
    arm injects came from the Stop-side fire above, which had the window.
    """
    os.environ["AELFRICE_DB"] = str(db)
    os.environ.pop("AELFRICE_HOOK_BLOCK_CEILING", None)
    sout, serr = io.StringIO(), io.StringIO()
    payload = json.dumps({
        "session_id": session,
        "transcript_path": "/dev/null",
        "cwd": str(work),
        "hook_event_name": "UserPromptSubmit",
        "prompt": LANE_PROMPT,
    })
    rc = user_prompt_submit(stdin=io.StringIO(payload), stdout=sout, stderr=serr)
    if rc != 0:
        raise SystemExit(f"hook returned {rc}")
    return sout.getvalue(), serr.getvalue()


def _reached(out: str) -> set[str]:
    """Ids of prompt-matched beliefs the model can read in this payload.

    An element and a `seen` pointer both count: the pointer's contract is
    that the text is elsewhere in this window, so a belief that kept
    either form was not lost. Counting elements alone would read #1547's
    dedupe as a loss.
    """
    ids = set(_ELEMENT_ID_RE.findall(out))
    ids |= set(_SEEN_ID_RE.findall(out))
    return {i for i in ids if i.startswith("H")}


def resume_drop() -> dict[str, object]:
    """What the ceiling's dropper does to a `<cadence-resume>` recap.

    Three arms, each a freshly seeded store of its own: the recap
    untrimmed, the recap at the shipped ceiling, and the same prompt at
    the same ceiling with no recap at all. The first pair makes the
    recap's element count before and after the trim a difference rather
    than an assertion; the third is the control that says what the prompt
    reaches when the recap is not there to displace it.

    **A store per arm, not one store fired three times.** A fire writes
    `last_retrieved_at` on every belief it renders, which reorders the
    next fire's retrieval — so shared-store arms would differ by their
    position in the sequence as well as by the variable under test, and
    the reported difference would be part artefact.

    The recap is prepended to the session-start sub-block, so it sits
    *outside* `<core>` and `<recent-work>`. Until #1564 that put its
    elements in the per-turn hits bucket, at its head, so the hits shed
    first; the recap is a lane of its own ahead of `<core>` now and sheds
    whole. It is also rendered by the context rebuilder, which spells a
    lock `locked="true"`; #1570 taught the dropper to read that, but the
    exemption it feeds keeps only a lock the cut would be the last render
    of. Every lock in this fixture is frozen tier, so `<locked>` renders
    each of them uncapped in the same envelope and no element of the recap
    is exempt — the wrapper goes with them, and these figures are
    unchanged across #1570. A store holding a #1558 reference lock is the
    case that differs, and `tests/test_recap_lock_spelling_1570.py` covers
    it rather than this arm.
    """
    with _scratch("aelf-resume-cache-") as producer:
        cached = _write_resume_cache(producer, _resume_store(producer))

    def arm(name: str, *, recap: bool, ceiling: int | None) -> tuple[str, str]:
        with _scratch(f"aelf-resume-{name}-") as work:
            db = _resume_store(work)
            # Cadence off for the fires under test: the recap is read from
            # the cache on a first prompt regardless, and leaving the
            # UPS-side checkpoint enabled would add a second block this arm
            # is not about.
            (work / ".aelfrice.toml").write_text(
                "[cadence]\nenabled = false\n", encoding="utf-8",
            )
            if recap:
                (db.parent / "cadence_resume_cache.json").write_text(
                    cached, encoding="utf-8",
                )
            if ceiling is None:
                return _resume_fire(work, db, f"resume-{name}")
            return _resume_fire_with_ceiling(work, db, f"resume-{name}", ceiling)

    untrimmed, _ = arm("untrimmed", recap=True, ceiling=0)
    trimmed, trimmed_err = arm("trimmed", recap=True, ceiling=None)
    control, _ = arm("control", recap=False, ceiling=None)

    # The trimmed arm is deliberately absent from this check. Whether its
    # recap survives is the #1564 figure below, not a precondition: the
    # ceiling now sheds the recap whole, so requiring the wrapper here
    # would refuse to print the very result the arm exists to report. That
    # the arm *had* a recap to shed is what the untrimmed arm shows -- same
    # store shape, same cache, the trim the only difference.
    for label, out, want in (
        ("untrimmed", untrimmed, True),
        ("control", control, False),
    ):
        if (RESUME_OPEN in out) is not want:
            raise SystemExit(
                f"the {label} arm "
                f"{'lost' if want else 'grew'} its <cadence-resume> recap: "
                "the arms differ by something other than the recap and the "
                "comparison would not be about it"
            )
    if "dropped" not in trimmed_err:
        raise SystemExit(
            "the ceiling dropped nothing on the recap arm: the figures "
            "would describe a trim that never ran"
        )
    recap_untrimmed = _count_recap_elements(untrimmed)
    recap_trimmed = _count_recap_elements(trimmed)
    if recap_untrimmed == 0:
        raise SystemExit(
            "the untrimmed recap carries no <belief> element, so there is "
            "nothing for the dropper to shed and the arm is vacuous"
        )
    if not _reached(control):
        raise SystemExit(
            "the control arm reached no prompt-matched belief, so the pair "
            "of counts would be a fall from nothing to nothing and would "
            "say nothing about what the recap displaces"
        )
    return {
        "recap_elements_untrimmed": recap_untrimmed,
        "recap_elements_trimmed": recap_trimmed,
        "recap_wrapper_survives": RESUME_CLOSE in trimmed,
        "hits_without_recap": len(_reached(control)),
        "hits_with_recap": len(_reached(trimmed)),
        "n_hits": RESUME_HITS,
        "ceiling": HOOK_BLOCK_TOKEN_CEILING,
        "tokens_untrimmed": _audit_tokens_from_block(untrimmed),
        "tokens_trimmed": _audit_tokens_from_block(trimmed),
    }


def _resume_fire_with_ceiling(
    work: Path, db: Path, session: str, ceiling: int,
) -> tuple[str, str]:
    """`_resume_fire` with the ceiling overridden; `0` disables the trim."""
    previous = os.environ.get("AELFRICE_HOOK_BLOCK_CEILING")
    os.environ["AELFRICE_HOOK_BLOCK_CEILING"] = str(ceiling)
    try:
        os.environ["AELFRICE_DB"] = str(db)
        sout, serr = io.StringIO(), io.StringIO()
        payload = json.dumps({
            "session_id": session,
            "transcript_path": "/dev/null",
            "cwd": str(work),
            "hook_event_name": "UserPromptSubmit",
            "prompt": LANE_PROMPT,
        })
        rc = user_prompt_submit(
            stdin=io.StringIO(payload), stdout=sout, stderr=serr,
        )
        if rc != 0:
            raise SystemExit(f"hook returned {rc}")
        return sout.getvalue(), serr.getvalue()
    finally:
        if previous is None:
            os.environ.pop("AELFRICE_HOOK_BLOCK_CEILING", None)
        else:
            os.environ["AELFRICE_HOOK_BLOCK_CEILING"] = previous


def _count_recap_elements(out: str) -> int:
    """`<belief>` elements between the recap's own tags, or 0 when absent."""
    if RESUME_OPEN not in out or RESUME_CLOSE not in out:
        return 0
    start = out.index(RESUME_OPEN)
    end = out.index(RESUME_CLOSE)
    return len(_ELEMENT_ID_RE.findall(out[start:end]))


def crossing(chars: int, max_locks: int, step: int) -> dict[str, object]:
    """First lock count at which the ceiling reports a trim or an overrun."""
    for n in range(step, max_locks + 1, step):
        tokens, err = fire(n, chars)
        if "ceiling" in err:
            return {"lock_chars": chars, "locks": n, "tokens": tokens}
    return {"lock_chars": chars, "locks": None, "tokens": None}


@contextlib.contextmanager
def _hermetic_home() -> Iterator[Path]:
    """Point ``HOME`` (and ``USERPROFILE``) at a fresh empty directory (#1716).

    ``AELFRICE_USER_DB`` is pointed at a missing file in that directory as
    well (#1681), so no user lock store reaches a figure, and
    ``AELF_NO_SIDECAR_WARM`` is set (#1847).

    The hook reads per-user state: a ``~/.aelfrice.toml`` makes SessionStart
    add the #1652 ignored-config line, which put about 40 tokens on the
    ``session_start`` figures on one machine and none on CI. Measuring under
    an empty home makes every figure the same wherever the producer runs.
    Restored on exit, so a caller in the same process keeps its own home,
    and the directory is removed.
    """
    saved = {
        k: os.environ.get(k)
        for k in (
            "HOME", "USERPROFILE", "AELFRICE_USER_DB", "AELF_NO_SIDECAR_WARM",
            "AELFRICE_DIRICHLET_QL",
        )
    }
    with _scratch("aelf-ceiling-home-") as home:
        os.environ["HOME"] = str(home)
        os.environ["USERPROFILE"] = str(home)
        # #1681: the user lock store is per-user state too, and an exported
        # `AELFRICE_USER_DB` would put its locks in every figure. Point it at
        # a path inside the empty home that no one creates.
        os.environ["AELFRICE_USER_DB"] = str(home / "no-user-store" / "memory.db")
        # #1847: `session_start` spawns a detached sidecar warm that opens the
        # fire's store after the fire returns and writes its BM25 sidecar
        # beside it. No figure reads it, and each fire's folder is removed
        # when the fire returns.
        os.environ["AELF_NO_SIDECAR_WARM"] = "1"
        # #1933: pin pre-#1933 BM25F ranking for historical #1551/#1560/#1639
        # block-ceiling figures.
        os.environ["AELFRICE_DIRICHLET_QL"] = "0"
        try:
            yield home
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--lock-chars", type=int, nargs="+", default=[150, 200],
        help="lock content lengths to sweep (default: 150 200)",
    )
    ap.add_argument("--max-locks", type=int, default=300)
    ap.add_argument(
        "--step", type=int, default=1,
        help="lock-count increment; 1 gives the exact crossing",
    )
    ap.add_argument("--json", action="store_true")
    ap.add_argument(
        "--lanes", action="store_true",
        help="report which lane the ceiling sheds, trimmed vs untrimmed",
    )
    ap.add_argument(
        "--gate-skip", action="store_true",
        help="print the untrimmed gate-skip block size at 300 locks",
    )
    ap.add_argument(
        "--reference-tier", action="store_true",
        help="print each write's size for one 30,026-character lock, "
             "frozen tier against reference tier",
    )
    ap.add_argument(
        "--exploration", action="store_true",
        help="compare the emitted block with the #1279 slot on and off",
    )
    ap.add_argument(
        "--cadence", action="store_true",
        help="print the whole UserPromptSubmit payload of one "
             "cadence-enabled fire, and each writer's share of it",
    )
    ap.add_argument(
        "--resume-drop", action="store_true",
        help="print what the ceiling's dropper does to a <cadence-resume> "
             "recap, and what the same prompt reaches without one",
    )
    ap.add_argument(
        "--payload", action="store_true",
        help="print the whole stdout of a cadence fire and a 300-lock fire, "
             "in characters, with the #1639 payload bound lifted and in force",
    )
    ap.add_argument(
        "--dry-run", action="store_true",
        help="print what would be swept and exit 0 without firing the hook",
    )
    ap.add_argument(
        "--emit-figures", action="store_true",
        help="print the published crossings as JSON for "
             "scripts/check_derived_figures.py",
    )
    args = ap.parse_args(argv)
    with _hermetic_home():
        return _run(args)


def _run(args: argparse.Namespace) -> int:
    if args.payload and not args.dry_run:
        row = payload_bound()
        if args.json:
            print(json.dumps(row, indent=2))
        else:
            print(
                f"whole stdout against a {row['limit_chars']}-character limit"
            )
            print(
                f"  cadence fire  {row['cadence_chars_lifted']:>7} lifted -> "
                f"{row['cadence_chars_bounded']:>5} bounded"
            )
            print(
                f"  300-lock fire {row['locks_chars_lifted']:>7} lifted -> "
                f"{row['locks_chars_bounded']:>5} bounded, "
                f"{row['locks_shown_bounded']} locks shown and "
                f"{row['locks_omitted_bounded']} named"
            )
        # Vacuity is refused inside `payload_bound`.
        return 0

    if args.emit_figures:
        # Measured before the lifted arms below, with the bound in force.
        payload = payload_bound()
        with _payload_bound_lifted():
            figures = _legacy_figures(args)
        for key, value in payload.items():
            figures[f"payload_{key}"] = value
        print(json.dumps(figures))
        return 0

    with _payload_bound_lifted():
        return _legacy_main(args)


def _legacy_figures(args: argparse.Namespace) -> dict[str, object]:
    """Every pre-#1639 figure, measured with the payload bound lifted."""
    # The two lengths the docstring, `HOOK_BLOCK_TOKEN_CEILING` and the
    # CHANGELOG entry all publish. Fixed here rather than read off
    # `--lock-chars`, because the key names are what the markers cite:
    # a sweep the caller re-pointed would emit keys nothing published.
    figures: dict[str, object] = {
        f"first_trim_locks_{chars}": crossing(
            chars, args.max_locks, args.step,
        )["locks"]
        for chars in (150, 200)
    }
    figures["gate_skip_tokens_300_locks_150"] = gate_skip_tokens(300, 150)
    for tier, writes in reference_tier_table().items():
        for write, tokens in writes.items():
            figures[f"ref_lock_30026_{write}_{tier}"] = tokens
    slot = exploration_slot()
    figures["exploration_slot_block_tokens"] = slot["tokens"]
    figures["exploration_slot_drawn_emitted"] = slot["drawn_emitted"]
    # #1560. Keyed by what each figure describes, not by the dict the
    # producer returns, because the marker cites the key: a rename
    # inside `cadence_payload` must not silently orphan a marker.
    cadence = cadence_payload()
    figures["cadence_fire_payload_tokens"] = cadence["payload_tokens"]
    figures["cadence_fire_checkpoint_tokens"] = (
        cadence["cadence_checkpoint_tokens"]
    )
    figures["cadence_fire_memory_tokens"] = cadence["memory_tokens"]
    figures["cadence_fire_phantom_opportunity_tokens"] = (
        cadence["phantom_opportunity_tokens"]
    )
    figures["cadence_fire_phantom_promotion_tokens"] = (
        cadence["phantom_promotion_tokens"]
    )
    # The two bounds the figures above are read against. Emitted so
    # prose that cites either number is re-derived with the rest of
    # the table instead of being a literal nothing checks: a block
    # size means nothing without the bound it is compared to.
    figures["cadence_fire_block_ceiling"] = cadence["ceiling"]
    figures["cadence_fire_rebuilder_budget"] = cadence["rebuilder_budget"]
    figures["cadence_fire_rebuild_budget_used_chars"] = (
        cadence["rebuild_budget_used_chars"]
    )
    figures["cadence_fire_rebuild_budget_chars"] = (
        cadence["rebuild_budget_chars"]
    )
    # #1560 round two. The recap's charge to the envelope, and what
    # the envelope loses to it. Both counts are published, so a
    # change in either reddens rather than quietly restating the
    # sentence the docstring used to get wrong.
    resume = resume_drop()
    figures["resume_recap_elements_untrimmed"] = (
        resume["recap_elements_untrimmed"]
    )
    figures["resume_recap_elements_trimmed"] = (
        resume["recap_elements_trimmed"]
    )
    figures["resume_hits_without_recap"] = resume["hits_without_recap"]
    figures["resume_hits_with_recap"] = resume["hits_with_recap"]
    return figures


def _legacy_main(args: argparse.Namespace) -> int:
    """The per-arm entry points, run under `_payload_bound_lifted`."""
    if args.dry_run:
        if args.payload:
            print(
                f"would fire the --cadence store and a {PAYLOAD_LOCKS}-lock "
                "store twice each, with the #1639 payload bound lifted and "
                f"at {HOOK_PAYLOAD_CHAR_LIMIT} characters"
            )
            return 0
        if args.resume_drop:
            print(
                f"would fire one {RESUME_LOCKS}-lock / {RESUME_CORE}-core "
                f"/ {RESUME_HITS}-hit store three times — recap untrimmed, "
                f"recap at {HOOK_BLOCK_TOKEN_CEILING} tokens, and no recap "
                "at the same ceiling — after one Stop-side P1 cadence fire "
                "to write the resume cache"
            )
            return 0
        if args.cadence:
            print(
                f"would fire one {CADENCE_LOCKS}-lock / {CADENCE_CORE}-core "
                f"/ {CADENCE_HITS}-hit store with cadence, phantom "
                "generation and phantom promotion all enabled, and report "
                "the whole payload against a "
                f"{HOOK_BLOCK_TOKEN_CEILING}-token block ceiling"
            )
            return 0
        if args.reference_tier:
            print(
                "would fire four writes against a one-lock store of "
                f"{REF_LOCK_CHARS} characters, once per lock tier, with the "
                "ceiling disabled"
            )
            return 0
        if args.exploration:
            print(
                "would fire one 60-lock / 20-core / 12-hit store twice at "
                f"{HOOK_BLOCK_TOKEN_CEILING} tokens, with the #1279 "
                "exploration slot on and off"
            )
            return 0
        if args.gate_skip:
            print(
                "would fire one 300-lock store of 159-character locks at the "
                "gate-skip branch with the ceiling disabled"
            )
            return 0
        if args.lanes:
            print(
                "would fire one 50-lock / 20-core / 20-hit store twice, with "
                f"the trim off and at {HOOK_BLOCK_TOKEN_CEILING} tokens"
            )
            return 0
        print(
            f"would sweep lock counts {args.step}..{args.max_locks} "
            f"step {args.step} for lock lengths {args.lock_chars}, against "
            f"a ceiling of {HOOK_BLOCK_TOKEN_CEILING} tokens"
        )
        return 0

    if args.resume_drop:
        row = resume_drop()
        if args.json:
            print(json.dumps(row, indent=2))
        else:
            print(
                f"one first prompt carrying a <cadence-resume> recap, "
                f"against a {row['ceiling']}-token block ceiling"
            )
            print(
                f"  recap <belief> elements  "
                f"{row['recap_elements_untrimmed']:>4} untrimmed -> "
                f"{row['recap_elements_trimmed']:>4} at the ceiling"
            )
            print(
                f"  recap wrapper survives   "
                f"{str(row['recap_wrapper_survives']):>4}"
            )
            print(
                f"  prompt-matched beliefs   "
                f"{row['hits_without_recap']:>4} without the recap -> "
                f"{row['hits_with_recap']:>4} with it "
                f"(of {row['n_hits']} seeded)"
            )
            print(
                f"  envelope tokens          "
                f"{row['tokens_untrimmed']:>4} untrimmed -> "
                f"{row['tokens_trimmed']:>4} at the ceiling"
            )
        # Vacuity is refused inside `resume_drop`.
        return 0

    if args.cadence:
        row = cadence_payload()
        if args.json:
            print(json.dumps(row, indent=2))
        else:
            print(
                f"one cadence-enabled fire: {row['payload_tokens']} estimated "
                f"tokens on stdout, against a {row['ceiling']}-token block "
                "ceiling"
            )
            print(
                f"  <cadence-checkpoint>  "
                f"{row['cadence_checkpoint_tokens']:>6}  "
                f"(rebuilder budget {row['rebuilder_budget']}, soft: the "
                f"lane reports budget_used="
                f"\"{row['rebuild_budget_used_chars']}/"
                f"{row['rebuild_budget_chars']}\" characters)"
            )
            print(
                f"  <aelfrice-memory>     {row['memory_tokens']:>6}  "
                f"(block ceiling {row['ceiling']}, hard except for the "
                "#379 lock exemption)"
            )
            print(
                "  phantom opportunity   "
                f"{row['phantom_opportunity_tokens']:>6}  (no token budget)"
            )
            print(
                "  phantom promotion     "
                f"{row['phantom_promotion_tokens']:>6}  (no token budget)"
            )
        # Vacuity is refused inside `cadence_payload`.
        return 0

    if args.reference_tier:
        rows = reference_tier_table()
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            print(
                f"one {REF_LOCK_CHARS}-character user lock, estimated tokens "
                "emitted per write"
            )
            print(f"  {'write':<18}{'frozen':>10}{'reference':>12}")
            for write in REF_WRITES:
                print(
                    f"  {write:<18}{rows[LOCK_TIER_FROZEN][write]:>10}"
                    f"{rows[LOCK_TIER_REFERENCE][write]:>12}"
                )
        # Vacuity is refused inside `reference_tier_table`.
        return 0

    if args.exploration:
        slot = exploration_slot()
        if args.json:
            print(json.dumps(slot, indent=2))
        else:
            print(
                f"  block: {slot['tokens']} tokens, identical with the slot "
                f"on and off: {slot['identical']}"
            )
            print(f"  sha256: {slot['sha256']}")
            print(
                f"  ledger: {slot['ledger_rows']} row(s), "
                f"{slot['drawn']} drawn ({slot['drawn_emitted']} emitted), "
                f"{slot['displaced']} displaced "
                f"({slot['displaced_emitted']} emitted)"
            )
            print(f"  ceiling dropped: {slot['dropped']} element(s)")
        # Vacuity is refused inside `exploration_slot`, so reaching here
        # means the slot fired and the ceiling acted.
        return 0

    if args.gate_skip:
        tokens = gate_skip_tokens(300, 150)
        if args.json:
            print(json.dumps({"gate_skip_tokens_300_locks_150": tokens}))
        else:
            print(
                f"gate-skip branch, untrimmed: {tokens} estimated tokens from "
                f"300 locks of 159 characters (\"lockword \" + 150 padding), "
                f"against a {HOOK_BLOCK_TOKEN_CEILING}-token ceiling"
            )
        return 0

    if args.lanes:
        rows = [fire_lanes(0), fire_lanes(None)]
        if args.json:
            print(json.dumps({"lanes": rows}, indent=2))
        else:
            for row in rows:
                label = "off" if row["ceiling"] == 0 else str(row["ceiling"])
                print(
                    f"  ceiling {label:>5}: {row['hits']}/{row['n_hits']} hits, "
                    f"{row['core']}/{row['n_core']} core, "
                    f"{row['tokens']} tokens, dropped {row['dropped']}"
                )
        # A run in which nothing was dropped compares two identical arms.
        return 0 if rows[1]["dropped"] else 1

    results = [
        crossing(chars, args.max_locks, args.step) for chars in args.lock_chars
    ]
    if args.json:
        print(json.dumps(
            {"ceiling_tokens": HOOK_BLOCK_TOKEN_CEILING, "crossings": results},
            indent=2,
        ))
    else:
        print(f"ceiling: {HOOK_BLOCK_TOKEN_CEILING} estimated tokens")
        for row in results:
            if row["locks"] is None:
                print(
                    f"  {row['lock_chars']:>4}-char locks: no crossing below "
                    f"{args.max_locks} locks"
                )
            else:
                print(
                    f"  {row['lock_chars']:>4}-char locks: trims from "
                    f"{row['locks']} locks ({row['tokens']} tokens emitted)"
                )
    return 0 if all(r["locks"] is not None for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
