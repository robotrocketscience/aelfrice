# 0010 — A status command shows each feature's state and use

- **Status:** Accepted
- **Date:** 2026-11-21
- **Deciders:** @robotrocketscience

## Context

Users can't tell which features are on or whether a feature ever fires. `aelf status` prints the version, the store and the rule that chose it, and counts of beliefs, threads, locks, feedback events, and phantoms. One feature has a state line, `hrr.persist_state` (`src/aelfrice/cli.py:5209`), and no feature shows a fire count.

## Decision

`aelf status` shows each feature's on or off state and its fire count over the last 7 days.

## Alternatives considered

- **Fire counts over the last N sessions.** Rejected in favor of a fixed 7-day window.

## Consequences

- **Positive:** a feature that never fires is visible to the user.
- **Negative:** every feature records its fires.
- **Neutral:** `aelf doctor` may show the same table. Not built: `aelf status` prints no feature table on main. #2034 builds it.
