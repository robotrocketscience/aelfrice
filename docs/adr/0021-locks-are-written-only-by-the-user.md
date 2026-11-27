# 0021 — Locks are written only by the user

- **Status:** Accepted
- **Date:** 2026-11-25
- **Deciders:** @robotrocketscience

## Context

The hooks render memory in two trust tiers. Locked beliefs reach the agent as the user's standing instructions, and every other belief reaches it as retrieved data to verify (`_FRAMING_HEADER` in `hook.py`). A wrong lock is therefore an instruction the user never gave.

Two shipped paths sit next to the lock write. The Stop hook lists the session's correction-class beliefs and the beliefs the directive detector flags (#1315), offers an `aelf lock` command for each one it shows, and writes nothing. The opt-in `AELF_AUTOLOCK_CORRECTIONS` variable makes the same hook lock the correction-class subset itself and set its origin to `user_stated` (#2022). #1966 asked for a rule the user repeats to lock automatically after some number of repeats.

## Decision

Only the user writes a lock. Locked beliefs are the user's instructions, and every other belief is data.

- Nothing locks a belief automatically.
- A detector may propose a lock, including one for a rule the user repeats. The lock is written only after the user confirms it.
- The directive detector is never wired into the lock write path. It picks candidates for the proposal list only.

## Alternatives considered

- **Auto-lock after a number of repeats:** rejected. A repeat count shows the user said something more than once, not that the user wants it as a standing instruction, and a wrong lock is followed as one.
- **Keep the opt-in auto-lock of corrections:** rejected for the same reason. It also marks beliefs `user_stated` that the user never stated (#2022).

## Consequences

- **Positive:** every lock has a user decision behind it. A detector's false positive costs one declined suggestion, not a standing instruction.
- **Negative:** a rule the user repeats waits for the user to confirm it before it becomes a lock. `aelf lock` can't tell whether the user or the agent ran it, so the rule also depends on the agent not running it unasked.
- **Neutral:** the Stop hook's proposal list is the confirmation step, and it already writes nothing unless the opt-in variable is set.
- **Not built:** the opt-in `AELF_AUTOLOCK_CORRECTIONS` path still writes locks. #2022 and #2041 remove it, along with the Stop hook line and the `aelf setup --stop-hook` help text that suggest turning it on. A proposal for a repeated rule is tracked in #1966. `docs/concepts/PHILOSOPHY.md` and `docs/user/PRIVACY.md` describe the opt-in path and change when it's removed.
