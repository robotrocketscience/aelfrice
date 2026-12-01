# 0022 — Lock delivery: relevance on overflow, blocking, and triggers

- **Status:** Accepted
- **Date:** 2026-11-25
- **Deciders:** @robotrocketscience

## Context

Locked beliefs are the always-injected pool (#379). They render first in each memory block, and every session start sends them again. When the locks don't fit the hook payload bound, at session start or on a prompt, the hook cuts them in render order (#1639), so a general rule can stay while the rule that matches the prompt drops.

Locks only advise. No hook blocks an action because a lock forbids it, so the agent can act against a rule it was shown. A rule that matters only at certain moments either rides every prompt as a lock or sits in a keyword-triggered belief category (#1126), which keeps its own tables apart from locks.

## Decision

Locks are delivered by relevance when they overflow, can block an action, and can carry a trigger.

- When the locks overflow the payload bound, the locks closest to the prompt stay, and a general rule can drop.
- A before-action hook can block an action that a lock forbids. Wrong blocks are counted separately from correct ones when the feature is measured.
- A lock can carry a trigger on the agent's next action, on words in the prompt, or on both. The agent proposes a trigger, and the user approves it before it's written.
- A rule prints at most once in one output.
- Each session start sends the lock set again, within the payload bound.

## Alternatives considered

- **Never drop a lock:** rejected. Past the payload bound the host truncates the block, and that can drop locks anyway (#1639).
- **Cut overflow in render order:** the shipped behavior, rejected. It keeps or drops a rule by its position, not by whether it applies to the prompt.
- **Advisory locks only:** rejected. The agent can still take an action that a lock forbids.
- **Categories as their own tables, apart from locks:** rejected. A trigger is part of a lock, so a triggered rule has one home.

## Consequences

- **Positive:** the rule that matches the task is present when it applies, and a forbidden action can be stopped.
- **Negative:** blocking works only on hosts whose before-action hook can deny a tool call. A wrong block stops the agent, so blocks carry their own error count.
- **Neutral:** belief categories become lock triggers. Category members that aren't locked have no trigger under this decision, and this ADR doesn't settle them. Session start runs before any prompt, so the relevance rule can't rank locks there, and this ADR doesn't settle which locks stay when the session-start set overflows.
- **Not built:** on main, locks overflow in render order, no hook blocks an action for a lock, and no lock carries a trigger. #2041 builds the overflow rule and blocking. #2043 builds triggers and the once-per-output rule. Session start already sends the lock set again, cut in render order past the payload bound.
