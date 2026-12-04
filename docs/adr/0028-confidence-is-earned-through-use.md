# 0028 — Confidence is earned through use

- **Status:** Accepted
- **Date:** 2026-11-25
- **Deciders:** @robotrocketscience

## Context

Each belief carries a Beta posterior, its confidence. The posterior is set when the belief is born and almost never moves afterward, so ranking can't learn which beliefs help (#1942, #1954). The one signal of whether the agent used a belief looks for the belief's text in the reply. That match almost never fires, and it doesn't feed the posterior (#1232, #1236). The posterior rank term therefore ranks birth priors, not evidence (#1596).

## Decision

Confidence is earned through use, and it's a core part of the design.

- The outcome signal is the belief ids the agent reports using. It's measured on real sessions before anything ranks on it.
- Praise and criticism both spread along edges to related beliefs.
- Memories that stop helping fade over sessions. Only locked rules never fade.
- Retrieval tries memories the agent hasn't seen only after confidence can move.
- The posterior rank term stays in ranking until confidence moves, and it's tested then. The earlier plan to delete it at a set release is dropped.
- Feedback read from a positive prompt applies by default. Feedback read from a negative prompt stays opt-in.

## Alternatives considered

- **Delete the posterior rank term now:** rejected. The tests that called it neutral ran on posteriors that never moved, so they can't say what the term does once confidence moves.
- **Keep confidence fixed at birth:** rejected. Ranking can't improve with use.
- **Infer use by matching belief text in the reply:** rejected. The match almost never fires (#1232).
- **Fade every unused belief, locks included:** rejected. A locked rule is the user's ground truth.

## Consequences

- **Positive:** ranking can improve as beliefs prove useful or useless.
- **Negative:** fading needs a reliable use record first, so it waits on the outcome signal.
- **Neutral:** each part ships behind its own flag and turns on by default only past its bar (ADR [0006](0006-defaults-change-only-with-evidence.md)).
- **Built:** the posterior rank term stays (`DEFAULT_POSTERIOR_WEIGHT`, `src/aelfrice/scoring.py:52`). Positive prompt feedback is on by default and negative is opt-in (`is_enabled` and `is_negative_enabled`, `src/aelfrice/sentiment_feedback.py:490-515`). Explicit feedback spreads along edges with either sign (`src/aelfrice/feedback.py:254-290`, `MemoryStore.propagate_valence` at `src/aelfrice/store.py:8287`): on a temp store with one `SUPPORTS` edge, `aelf feedback <id> used` on the source raises the neighbor's posterior, and `aelf feedback <id> harmful` lowers it. Trying unseen memories after confidence moves (#2042): `is_exploration_enabled` (`src/aelfrice/retrieval.py`) stays off while confidence is unchanged and enables automatically once `MemoryStore.has_confidence_moved()` holds, trying an unseen belief on the first turn after confidence moves and falling back to `MemoryStore.unseen_exploration_pool()` when no topic match remains in the unseen pool.
- **Not built:** agent-reported use (#1236). Praise spreading on every feedback path (#2036): on main, only the explicit path above spreads, and feedback read from a prompt moves only the beliefs on the prior turn, with neither sign spreading (`src/aelfrice/sentiment_feedback.py:463-470`). Fading (#2040); `src/aelfrice/scoring.py:3-13` states that nothing moves a stored posterior with age.
