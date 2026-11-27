# 0004 — Record standing product rulings as ADRs

- **Status:** Accepted
- **Date:** 2026-11-27
- **Deciders:** @robotrocketscience

## Context

Maintainer reviews make product decisions, and the records of those decisions live outside the repository. The planned intended-behavior spec page (`docs/design/intended_behavior.md`) cites a test and an issue for each behavior, but nothing in the repository says why a behavior is intended. [ADR 0001](0001-record-architecture-decisions.md) adopted ADRs with no tooling, so nothing checks that a decision has an ADR or that a superseded ADR is still cited.

## Decision

Every ruling that sets how the shipped package behaves gets an ADR before or with the first PR that implements it.

- A ruling qualifies when it sets stored data, retrieval and ranking, hook output, defaults, the CLI contract and exit codes, capture and trust, locks, stores, hosts, or user-facing dependency floors, and it meets this folder's README test.
- Procedure, CI, release order, and triage don't qualify.
- A value change, such as a budget number, updates `docs/user/CONFIG.md`. It also needs a new ADR when an ADR's decision states the value, as ADR 0007 states its 500 ms ceiling.
- A ruling that is decided but not built gets an Accepted ADR whose Consequences section names the issue that builds it.
- A ruling that describes shipped behavior is recorded now. If a later test changes the behavior, a new ADR supersedes the old one.
- The README index marks an ADR that a later ADR amends or supersedes. The older file stays unedited.
- Every row of the spec page names its ADR, and a CI check fails a row with no Accepted ADR.

This amends ADR 0001's "no tooling" clause for that one check.

## Alternatives considered

- **Keep decisions in issues only.** Rejected: issues close and scatter, and nothing ties a spec row to the reason behind it.
- **A published ADR site generator.** Rejected for the reason ADR 0001 gives: a build step for little gain at this volume.

## Consequences

- **Positive:** each spec row traces to the reason behind it, and a reversed decision shows in the index.
- **Negative:** a ruling can't reach a spec row without an ADR commit first.
- **Neutral:** ADR 0001 is amended by this record, not edited, and its index line says so. Not built: the spec page isn't in the repository yet, and no test or script reads `docs/adr/`. #2049 adds the check.
