# 0012 — Belief type stays out of ranking

- **Status:** Accepted
- **Date:** 2026-11-22
- **Deciders:** @robotrocketscience

## Context

Every belief carries a type label, such as factual, preference, requirement, or correction. The labels come from a regex classifier or a small model, and their accuracy is unsettled. No test has shown that ranking by type improves what reaches the agent, while a wrong label in the ranking would reorder results for no gain.

## Decision

Search ranking reads no belief type.

- Type-aware ranking is designed only if a later test shows that type matters for store admission.
- Outside ranking, type still selects candidates for the Stop-hook lock prompt, and the labeling pass that sets type also decides whether a belief is stored at all. Each of these uses is queued for its own test.

## Alternatives considered

- **Weight ranking by type.** Rejected: no test supports it, and labeling errors would reach the ranking.

## Consequences

- **Positive:** a labeling error can't reorder search results directly.
- **Negative:** type labels have few readers, so their accuracy is hard to judge by use.
- **Neutral:** the prior a belief is born with depends on its type, and the ranking's posterior term reads that prior, so type still reaches ranking at one remove until #1596 settles that term. A later ADR records any change to this decision.
