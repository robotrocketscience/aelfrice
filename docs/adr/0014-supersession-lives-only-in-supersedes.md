# 0014 — Supersession lives only in SUPERSEDES

- **Status:** Accepted
- **Date:** 2026-11-23
- **Deciders:** @robotrocketscience

## Context

When `aelf resolve` settles a contradiction, it stores the decision twice: a SUPERSEDES edge and a RESOLVES edge from the winner to the loser (#1658). Readers then ask different questions. Some read RESOLVES, others read a direct SUPERSEDES edge, and none follows a chain of replacements to decide which belief is current. Retiring a belief sets a retire time, which is a third channel that could carry the same fact.

## Decision

One belief replaces another only through a SUPERSEDES edge.

- Currency: whether a belief is current is computed at read time from the SUPERSEDES edges that reach it. Supersession never sets the retire time.
- Merge: RESOLVES merges into SUPERSEDES. Every reader of RESOLVES, the phantom GC exemption included, reads SUPERSEDES instead.
- Locks: only a live locked belief can supersede a locked one, so a locked belief stays current against any unlocked one. A lock also wins a tie between two beliefs of the same precedence class.
- Refusals: `aelf resolve` refuses a pair whose loser is locked and whose winner isn't, and a pair whose edge would close a SUPERSEDES cycle. A refused pair gets no edge, and the command prints a refusal line for it.
- Doctor: new `aelf doctor` counts for supersession print and never change the exit code.

## Alternatives considered

- **Keep RESOLVES beside SUPERSEDES.** Rejected: two edges for one decision let readers disagree.
- **Mark a superseded belief with the retire time.** Rejected: a retired belief and a replaced belief are different facts, and one column can't tell them apart.

## Consequences

- **Positive:** one place answers whether a belief is current.
- **Negative:** stored RESOLVES rows have to be removed from existing stores. SUPERSEDES rows that commit-triple ingest stored count toward currency until they are deleted (#2051).
- **Neutral:** retirement keeps its own channel, the retire time plus a reason row. Built today: supersession writes no retire time, and a lock places a belief in the top precedence class. The read-time currency check, the lock tie-break against a same-class belief, the refusal line, the doctor counts, and the RESOLVES merge are not built; tracked by #2050.
