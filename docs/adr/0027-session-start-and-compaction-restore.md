# 0027 — Session start and compaction restore

- **Status:** Accepted
- **Date:** 2026-11-25
- **Deciders:** @robotrocketscience

## Context

A new session starts with no working memory, and so does a session the host just compacted. The `SessionStart` hook is the one channel that reaches both: the host fires it at startup and again with `source` set to `compact` after a compaction (#1031). A lock the user typed that failed to apply was invisible after the turn that reported it (#1622).

## Decision

Session start carries the locked rules, then the most-trusted memories, and every compaction restores context in a fixed order.

- At session start, the hook sends the locked rules first, then the most-trusted memories overall.
- At session start, the hook adds one line for any typed lock request that failed and is still not applied.
- After every compaction, the hook restores context: the locked rules first, then core beliefs, then recent turns, session memories, and search hits in the room left.
- The context rebuilder runs by default after compaction. Setting `[rebuilder] trigger_mode = "manual"` turns it off.
- Unlocked trusted memories stay in the session start block only while they clear their gain bar (ADR [0006](0006-defaults-change-only-with-evidence.md)).

## Alternatives considered

- **Locked rules only at session start:** rejected. A new session then has no memory past the rules until the first prompt retrieves some.
- **Restore only on the compactions that seem to need it:** rejected. Every compaction drops context, so the restore runs every time.
- **Rebuilder off until the user opts in:** rejected. The default user would lose context at every compaction.
- **Find failed lock requests in the belief-write log:** rejected. The hook records each typed lock's outcome where it runs the command, and the detector reads that record (#1622).

## Consequences

- **Positive:** context survives compaction, and a failed lock request stays visible.
- **Negative:** the session start block grows, and its output shares the 9,500-character bound of ADR [0025](0025-per-prompt-memory-block-one-bound-no-repeats-an-off-switch.md).
- **Neutral:** which locks session start sends follows ADR [0022](0022-lock-delivery-relevance-on-overflow-blocking-and-triggers.md).
- **Built:** the default rebuild after compaction. `DEFAULT_TRIGGER_MODE` is `threshold` (`src/aelfrice/rebuild_log.py:249`), and `session_start` writes the rebuild block when `source` is `compact` (`src/aelfrice/hook.py:7149-7167`). On a temp store with logged turns, `aelf-session-start-hook` with `source` set to `compact` writes the block, and writes none with `trigger_mode = "manual"`. The failed-lock line is built too (#1622, PR #1689; `build_lock_gap_notice`, printed at `src/aelfrice/hook.py:7187-7189`).
- **Not built:** trusted memories at session start (#2037). On a temp store with one lock and five high-confidence beliefs, `aelf-session-start-hook` writes the lock only. The restore order (#2039): on main, the post-compaction output is the lock block, then a rebuild block of recent turns and retrieved beliefs, with no core section. That rebuild block can report a `budget_used` over its budget (#2024).
