# 0017 — Unproven relations live in a log

- **Status:** Accepted
- **Date:** 2026-11-23
- **Deciders:** @robotrocketscience

## Context

Some relations between beliefs come from rules or models whose precision nobody has measured. A relation stored as an edge changes retrieval through multi-hop search, the graph's clustering and spectral terms, and feedback that spreads along edges. A wrong relation applied that way changes what reaches the agent without any test behind it.

## Decision

A relation without a passing precision test is recorded, not applied.

- Relatedness: retrieval ignores a relatedness relation that a model scores until a pre-registered test passes.
- CITES: CITES comes from a deterministic rule that matches a belief id named in another belief's text. It's recorded in a log only.
- POTENTIALLY_STALE: the stale marker moves out of the edge table into the log. Every reader that used the edge reads the log instead, so the stale demotion keeps its effect.
- Reworded support: a match between a user's sentence and an older belief it restates in other words is recorded in a log only. Applying it waits for its precision gate and a further decision, and feedback doesn't spread along it.
- Order: graph edges come from deterministic writers first. A model pass is measured after them.

## Alternatives considered

- **Apply each relation and measure it afterward.** Rejected: an untested relation would change retrieval for every user while it's measured.

## Consequences

- **Positive:** no untested relation changes what reaches the agent.
- **Negative:** a logged relation does nothing until a test promotes it.
- **Neutral:** onboarding writes model-labeled RELATES_TO, SUPPORTS, CONTRADICTS, and SUPERSEDES edges (PR #2064). They sit in the edge table, not a log, and carry `edges.writer = "onboard"`, which the default readers skip, so they're recorded and not applied. Reworded-support matches are log-only (#1650). No CITES writer exists yet. POTENTIALLY_STALE is still stored as an edge, and stored CITES edges still carry weight in multi-hop search, clustering, the graph Laplacian, and feedback valence. The CITES rule and the move of both types to the log are not built; tracked by #2027.
