# 0016 — Commits store no beliefs or edges

- **Status:** Accepted
- **Date:** 2026-11-23
- **Deciders:** @robotrocketscience

## Context

The commit hook read each commit message, stored the phrases around relation words as beliefs, and linked them with code-relation edges such as IMPLEMENTS and TESTS (#2010). The stored beliefs were sentence fragments, and the edges joined fragments that no user had asserted.

## Decision

Commit ingest writes no beliefs and no edges.

- Schema: IMPLEMENTS and TESTS leave the edge schema.
- Stored rows: the edges commit-triple ingest stored are deleted, along with the beliefs only that ingest made. A belief that is kept, because it's locked or another source also asserts it, loses its triple edges and stays.
- Hook: `aelf setup` still installs the post-commit hook. It runs and stores nothing until a later design gives it a job.

## Alternatives considered

- **Keep commit ingest and filter its fragments.** Rejected: the relation-word pattern can't tell a claim from a phrase, so a filter would still store fragments.

## Consequences

- **Positive:** commits add no fragment beliefs and no unasserted edges.
- **Negative:** commits give no signal until a later design gives the hook a job.
- **Neutral:** the hook's install rules (PR #1720) stand. Built: the hook stores nothing (#2014). Removing IMPLEMENTS and TESTS from the schema and deleting the stored triple rows are not built; tracked by #2051.
