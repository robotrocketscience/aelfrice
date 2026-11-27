# 0025 — Per-prompt memory block: one bound, no repeats, an off switch

- **Status:** Accepted
- **Date:** 2026-11-21
- **Deciders:** @robotrocketscience

## Context

The host inlines at most 10,000 characters of a hook's output. Past that, the model sees a 2,000-character preview and a file path, so a long block can lose the locks at its end (#1639). Each block in a hook fire had its own bound, but nothing bounded the sum (#1560).

The `UserPromptSubmit` hook also builds its block without asking what the session already received. A belief that an earlier prompt injected is injected again while the context window still holds it, which spends budget that unseen beliefs could use (#1382, #1960).

Some users want the memory to keep running without a block in every prompt (#1359).

## Decision

One character bound covers a hook fire's output, a belief already injected in this session isn't injected again, and one setting turns off the per-prompt block.

- The bound is 9,500 characters of stdout per hook fire, counted with `len()`. Every per-block bound still holds inside it. When the block must shrink, it sheds the resumed recap first, then `<core>`, then `<recent-work>`, then the prompt's own hits. User locks are never shed to make room for other content. When the locks alone don't fit, the locks past the room are cut whole and named in a closing line that points to `aelf locked`.
- The per-prompt budget is 2,400 tokens. The prompt-shape gate stays on.
- A belief already injected verbatim in this session's context isn't injected verbatim again. Whether that is on by default is set by evidence, as for any default (ADR [0006](0006-defaults-change-only-with-evidence.md)).
- `AELFRICE_MEMORY_BLOCK=0`, or `[memory_block] enabled = false`, silences only the per-prompt `<aelfrice-memory>` block. Retrieval, feedback, the audit log, and the `SessionStart` block keep running.
- Budget constants change only with evidence that answers get better (ADR [0006](0006-defaults-change-only-with-evidence.md)).

## Alternatives considered

- **Per-block bounds only:** rejected. A set of per-block bounds can't guarantee a sum under the host's limit, and the host's limit applies to the whole stdout (#1639 reopened #1560 for this one bound).
- **A new shed order for the payload bound:** rejected. The existing order already sheds content the prompt didn't select before content it did.
- **Drop a lock silently when locks alone overflow:** rejected. A lock is never lost without the block saying so.
- **Collapse the block in the host's UI:** rejected. The host owns rendering, and a hook writes plain stdout with no collapse state (#1359).

## Consequences

- **Positive:** every fire's output fits the host's inline limit, and a user can turn the per-prompt block off without turning memory off.
- **Negative:** a long session sees fewer repeats of useful beliefs, and a lock-heavy store can show only some of its locks in full on one prompt.
- **Neutral:** which locks stay when locks overflow follows ADR [0022](0022-lock-delivery-relevance-on-overflow-blocking-and-triggers.md).
- **Built:** the bound and the overflow line (`src/aelfrice/hook_payload.py:23`, `lock_overflow_line` in the same file), the shed order (`_ceiling_drop_order`, `src/aelfrice/hook.py:778-862`), the gate (`src/aelfrice/hook.py:1987`, applied at `:3408`), and the off switch (`ENV_MEMORY_BLOCK` and `memory_block_enabled`, `src/aelfrice/hook_audit.py:614-701`, read at `src/aelfrice/hook.py:3393`). On a temp store with 300 locks of 150 characters, `aelf-hook` writes under 9,500 characters and names the cut locks. With `AELFRICE_MEMORY_BLOCK=0`, `aelf-hook` writes no `<aelfrice-memory>` block, and `aelf-session-start-hook` still writes the lock.
- **Not built:** the hook's budget is 1,500 tokens on main (`DEFAULT_HOOK_TOKEN_BUDGET`, `src/aelfrice/hook.py:269`); #1546 tracks the change to 2,400. A repeat becomes a one-line `seen` reference only with `AELFRICE_TURN_DIFFERENTIAL=1`, and the default is off (`src/aelfrice/injection_ledger.py:93-122`); on a temp store, the second identical prompt in one session renders every hit in full again. #1960 tracks skipping beliefs the session already received and refilling the freed room. Its default stays off until a new measurement confirms how often beliefs repeat. The cadence checkpoint, off by default, packs past its room and reports a stale `budget_used` (#1981).
