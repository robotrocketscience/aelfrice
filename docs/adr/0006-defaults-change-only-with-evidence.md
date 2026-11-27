# 0006 — Defaults change only with evidence

- **Status:** Accepted
- **Date:** 2026-11-27
- **Deciders:** @robotrocketscience

## Context

Several features shipped on by default that never changed hook output, or changed it without helping. Flags that are off by default and that nothing measures pile up as dead code.

## Decision

A feature works only when it changes output on the shipped hook path and a measured gain shows that it helps. Each feature's gain bar comes before its measurement.

Two rules govern new flags, and both stand:

- A phase of the 5.x architecture rollout ships behind a flag, off by default, until that phase's hypotheses hold.
- Any other new flag that is off by default lands only once a graded set exists to measure it.

Model-labeling features are judged by whether retrieval improves, not by a fixed precision floor.

Shipped defaults and claims stay as they are until their feature is re-tested. A sentence shown false against the code is fixed now.

## Alternatives considered

- **On by default with an opt-out.** Rejected: unmeasured behavior reaches every user.

## Consequences

- **Positive:** a default carries evidence, and a flag that nothing measures doesn't land.
- **Negative:** features wait on grading, and features outside the phased rollout wait on a graded set.
- **Neutral:** features already on by default stay on under the shipped-defaults clause until their re-test. These include temporal links (`src/aelfrice/temporal_spine.py:112-146`), the rebuild after compaction (`DEFAULT_TRIGGER_MODE` at `src/aelfrice/rebuild_log.py:249`), and background core-gate labeling (`src/aelfrice/core_gate_background.py:213-237`, #1741).
