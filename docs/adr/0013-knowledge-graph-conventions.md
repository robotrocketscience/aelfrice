# 0013 — Knowledge graph conventions

- **Status:** Accepted
- **Date:** 2026-11-23
- **Deciders:** @robotrocketscience

## Context

The belief graph grew one edge type at a time. Several types carry overlapping meanings, one decision can be stored as two edges, and no type states which beliefs it may join or how. Without a stated meaning for each type, no check can tell a valid edge from a wrong one, and a labeler has no fixed set of answers to choose from.

## Decision

Each node and each edge has exactly one type, and each fact has one home.

- One home: every other place that shows a fact derives it from that home at read time.
- Inverses: an inverse relation, such as "superseded by", is computed at read time and never stored.
- Declarations: each edge type declares the node types allowed at each end and its characteristics (symmetric, asymmetric, irreflexive, functional, acyclic). Each characteristic becomes a deterministic check.
- Symmetric types: a symmetric edge is stored once, with the lower id at the source end.
- Side tables: entities, sources, and turns stay in their own tables, and their relations to beliefs are derived by join. No edge points at them.
- Order of work: the type schema is written before any model labels edges.
- Weights: per-type numbers, such as search, feedback, and graph weights, belong to each reader. The schema defines meaning only.

## Alternatives considered

- **Free-form edge types.** Rejected: with no declared meaning, no check is possible.
- **Store inverses as their own edges.** Rejected: two copies of one fact can disagree.

## Consequences

- **Positive:** once the declarations exist, `aelf doctor` can report each edge that breaks its type's rules.
- **Negative:** merges and removals of overlapping edge types follow from this decision, each in its own ADR. Renaming the turn-adjacency and phantom-constituent types is a separate later decision.
- **Neutral:** some of this holds today: entities, sources, and turns are side tables, no inverse type exists, each reader keeps its own weight table, and the contradiction detector stores CONTRADICTS with the lower id first. No edge type declares its endpoints or characteristics yet, and `aelf doctor` checks neither. The declarations and checks are not built; tracked by #2026. Onboarding already has host agents label edges (PR #2064), before the type schema exists, so the order of work above isn't kept for writing. Each such edge carries `edges.writer = "onboard"`, and the default readers skip it, so none changes retrieval before the schema.
