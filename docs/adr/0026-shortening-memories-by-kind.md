# 0026 — Shortening memories by kind

- **Status:** Accepted
- **Date:** 2026-11-25
- **Deciders:** @robotrocketscience

## Context

Type-aware compression (#434) was meant to spend fewer tokens on short-lived beliefs so more beliefs fit in a fixed budget. Its flag turned on by default in #769. On the hook path, the flag changes only what the packer charges for a belief. The hook still renders each belief's full text, so the compressed text never reaches the agent, and the default was set without a test of what the hook emits.

The shipped strategy shrinks by retention class (`fact`, `snapshot`, `transient`). Retention class says how long a belief stays true. It doesn't say whether the agent needs the whole text.

## Decision

Compression runs on the hook path behind a flag, and it shrinks memories by kind.

- Decisions and preferences stay whole.
- Looser kinds shrink to their first sentence plus the belief id.
- The room freed fills with more memories, up to a size limit. Room past that limit stays empty. The limit's value goes in `docs/user/CONFIG.md` when #2038 builds it.
- The flag turns on by default only when the gain clears its bar, as ADR [0006](0006-defaults-change-only-with-evidence.md) requires, and the hook stays under the 500 ms rule of ADR [0007](0007-cold-hook-calls-stay-under-500-ms-at-p95.md).
- The build starts after kind labels are graded, because the rule is only as good as the labels.

## Alternatives considered

- **Keep the retention-class strategy:** rejected. It shrinks by lifetime, not by what the agent needs whole.
- **Leave the hook path as it is and decide later:** rejected. A compressed text the hook never emits can't be measured on what the agent receives.
- **Use the freed room to make the block smaller:** rejected as the main purpose. More memories come first; the block shrinks only past the set size.

## Consequences

- **Positive:** more memories fit in each prompt's budget.
- **Negative:** a wrong kind label shrinks a belief that needed its full text.
- **Neutral:** the retention-class strategy is replaced.
- **Not built:** #2038 builds it. On main, `use_type_aware_compression` defaults on (`resolve_use_type_aware_compression`, `src/aelfrice/retrieval.py:2833-2861`) and shrinks by retention class. It changes only what the packer charges for a belief, the hook's pack included (`src/aelfrice/retrieval.py:4505-4537`, `src/aelfrice/context_rebuilder.py:750-767`), and fills a `compressed_beliefs` field that no shipped caller reads (`src/aelfrice/retrieval.py:642`, `:5160-5165`). The hook renders each belief's full content (`_belief_element_line`, `src/aelfrice/hook.py:4936-4965`).
