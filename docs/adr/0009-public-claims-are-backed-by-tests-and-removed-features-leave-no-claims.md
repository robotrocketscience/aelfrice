# 0009 — Public claims are backed by tests, and removed features leave no claims

- **Status:** Accepted
- **Date:** 2026-11-25
- **Deciders:** @robotrocketscience

## Context

Claims in the README and the docs outlived the code that backed them. #2015 collected docs and help text that describe behavior the code doesn't have. Nothing ties a claim to a test, so a claim can stay after its behavior is removed.

## Decision

Every current claim links to a passing test that runs the shipped path and fails with the claim's wiring removed. Current claims are those in the README, the docs, the project's write-up page, and unreleased changelog entries (`CHANGELOG/unreleased/`).

- ADRs in `docs/adr/` are records of decisions, not current claims. A Not built note in an ADR describes main on the day the ADR is written, and a later change shows in a new ADR or the README index.
- A claim made before the claims ledger exists stays until its feature is re-tested (ADR 0006). A claim shown false against the code is fixed now.
- Removal is an allowed outcome for a feature. Its code goes, every current claim about it goes, and existing stores still open and work.
- Released changelog entries stay byte-identical. A wrong released entry gets a correction note in the next release's changelog.
- Every PR body and changelog entry states whether the change is on by default, whether the hook path reaches it, and what it was measured on. A labeling feature also states its measured precision.
- User-facing names match what a command prints.

## Alternatives considered

- **A docs-only correction release.** Rejected for now: sentences shown false against the code are fixed as they are found, and unproven claims wait for their feature's re-test.

## Consequences

- **Positive:** a claim can't drift from the code without a failing test.
- **Negative:** every docs PR that adds a claim carries a test and a ledger line.
- **Neutral:** released history and ADRs stay as written. Not built: the claims ledger and its checker (#2033), and the fixed lines in the PR template and changelog fragments (#2035).
