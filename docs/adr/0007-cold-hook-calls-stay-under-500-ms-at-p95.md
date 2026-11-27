# 0007 — Cold hook calls stay under 500 ms at p95

- **Status:** Accepted
- **Date:** 2026-11-21
- **Deciders:** @robotrocketscience

## Context

Hooks run before each prompt reaches the agent, so their latency is the user's latency. The host starts a new process for each hook fire, so the cold call is the one users wait on.

## Decision

The first hook call in a fresh process stays under 500 ms at p95.

- A hook stage may add up to 5 ms at p95 without a measured gain. This allowance covers latency only: a feature still needs ADR 0006's evidence to ship on by default.
- Past 5 ms, a stage earns its time with a measured gain and a before-and-after profile on the same stores and prompts, and the profile shows no avoidable cost.

## Alternatives considered

- **A no-regression ceiling, where each change may not slow the hook.** Rejected in favor of a fixed ceiling, so a stage that pays for itself can ship.

## Consequences

- **Positive:** every stage has a fixed budget to fit.
- **Negative:** the 5 ms allowance has no total cap, so several small stages can add up. A p95 depends on the machine and the store size, so each measurement records both.
- **Neutral:** the strict check runs before each release, and PRs run a looser speed check. Not built: no test times the cold hook call, and neither check exists. `tests/test_hook_import_cost_1351.py` keeps the numeric stack out of the hook's import, which bounds one part of the cost but doesn't time it. #1934 tracks the measurement.
