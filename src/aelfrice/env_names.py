"""Environment-variable names shared across modules that must not import
each other.

This module exists to hold one end of a dependency, not to be a home for
every env-var name in the product. Most names belong in the module that
reads them; a name lands here only when two modules need it and importing
one from the other would form a cycle.

Nothing here may import from `aelfrice` — that is the whole property. A
module with no outgoing edges cannot be part of a cycle, so anything it
holds is safe for any module to import at any scope.

#1626: `hook` gained a function-local `import cli`, because a typed
`/aelf:` command has to run through the CLI. `cli` already had a
function-local `from aelfrice.hook import ENV_SESSIONSTART_RECAP`, used
only to interpolate the name into a help string. Together those two
edges closed a cycle. Both imports were lazy, so nothing broke at
interpreter start, but a cycle that is only survivable because every
edge is deferred is a cycle waiting for the first module-scope import to
turn it into an ImportError. Moving the constant here deletes the
`cli -> hook` edge outright instead of documenting around it.
"""

from __future__ import annotations

from typing import Final

ENV_SESSIONSTART_RECAP: Final[str] = "AELFRICE_SESSIONSTART_RECAP"
"""Set to '0' to suppress the SessionStart belief-write recap line."""

# Stage 0: `aelf status` (`feature_status`) reads the four switches below to
# fill its State column. Importing them from `hook` or `hook_agent_context`
# closed `cli -> feature_status -> hook -> cli`, so they live here and those
# modules still bind them.

AUTOLOCK_ENV_VAR: Final[str] = "AELF_AUTOLOCK_CORRECTIONS"
"""When set to a truthy value (1/true/yes/on, case-insensitive), the Stop
hook auto-locks every session-scoped correction candidate it finds and
logs each lock to stderr instead of printing the prompt. Default off:
locking is meaning-bearing and should not happen silently."""

CORE_GATE_SESSION_END_ENV: Final[str] = "AELFRICE_CORE_GATE_SESSION_END"
"""Override for the session-end classifier batch, which is off by default
(#1740). `0`/`false`/`no`/`off`
turns it off and `1`/`true`/`yes`/`on` turns it on, overriding the TOML
key in both directions; any other value falls through to the key."""

ENV_WONDER_AUTOGC: Final[str] = "AELFRICE_WONDER_AUTOGC"
"""Set to 0/false/no/off to stop the once-per-SessionStart wonder GC."""

ENV_AGENT_CONTEXT: Final[str] = "AELFRICE_AGENT_CONTEXT"
"""Kill switch for the subagent context hook: set to 0/false/no/off to
disable injection entirely (byte-identical passthrough). Unset or any
other value = enabled."""

ENV_CAPTURE_SUBAGENT_REPORTS: Final[str] = "AELFRICE_CAPTURE_SUBAGENT_REPORTS"
"""Kill switch for SubagentStop / subagent report capture (#1964): set to
0/false/no/off to disable capture. Unset or any other value = enabled."""
