# 0015 — Trust lives in origin

- **Status:** Accepted
- **Date:** 2026-11-23
- **Deciders:** @robotrocketscience

## Context

A belief records who asserted it in its origin, and what kind of statement it is in its type. Two store writers set a user origin from the `correction` type (#2013), and contradiction precedence read a `correction` of unknown origin as a user correction (#2011). A type label that a regex or a model assigns could then raise a belief to the trust of something the user said.

## Decision

Who asserted a belief lives only in its origin.

- Type never stands in for origin, in any writer or reader.
- The `correction` type marks text that announces a correction. It names no target and implies no replacement; replacement lives in SUPERSEDES ([0014](0014-supersession-lives-only-in-supersedes.md)).

## Alternatives considered

- **Infer origin from type when origin is unknown.** Rejected: it gives a labeler's guess the trust of a user statement.

## Consequences

- **Positive:** a type label can't raise a belief's trust.
- **Negative:** rows whose origin an older release set from their type keep that origin. A stored user-correction origin keeps its meaning and its precedence class.
- **Neutral:** the two writers and the precedence reader are removed (#2011, #2013). One path remains: the opt-in `AELF_AUTOLOCK_CORRECTIONS` Stop-hook path selects beliefs by the `correction` type and sets a user origin on each one it locks. Removing that path is not built; tracked by #2022.
