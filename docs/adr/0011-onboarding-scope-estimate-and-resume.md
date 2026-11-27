# 0011 — Onboarding scope, estimate, and resume

- **Status:** Accepted
- **Date:** 2026-11-21
- **Deciders:** @robotrocketscience

## Context

Onboarding is the one point where host agents label a whole corpus. Each label costs the user's subscription usage, so the user needs to see the cost before it's spent, and an interrupted run must not pay for the same labels twice. Labeling every later ingest with a model would cost usage on every prompt and make ingest results differ from run to run.

## Decision

`/aelf:onboard` labels a corpus with host agents once, shows the cost first, and resumes where it stopped. Later sources get deterministic labels.

- Scope: onboarding reads docs, code, git history, past transcripts, and any folder the user names.
- Estimate: it counts the items to label and shows a usage estimate before any agent runs.
- Resume: a re-run offers only items the store doesn't hold yet, so nothing is labeled twice.
- Later sources: a source added after onboarding gets its belief type from the deterministic classifier at ingest. Host agents type beliefs again only when the user re-runs onboarding.
- Backfill: a backfill command relabels random batches of existing beliefs. When a new label disagrees with the stored one, a second independent agent labels the item; if the two still disagree, the item goes to the user. Locked beliefs are never relabeled.
- Corroboration: filesystem ingest never corroborates an existing belief. Reading a file again isn't a new assertion.
- Size: a paragraph over 4,000 characters is dropped after paragraphs are numbered, so the ids of later paragraphs don't change.
- Retired content: a paragraph whose belief is retired isn't offered for labeling again.

## Alternatives considered

- **Model labels on every ingest.** Rejected: it spends usage on every prompt and makes ingest non-deterministic.
- **Label without an estimate.** Rejected: the user can't decide whether a run is worth its cost.

## Consequences

- **Positive:** the user sees the cost before any agent runs, and an interrupted run loses no labels.
- **Negative:** reading past transcripts is not built; tracked by #2030. The backfill command is not built; tracked by #2031. `aelf doctor --classify-orphans` can still type beliefs outside onboarding through an API key; its removal is tracked by #2029.
- **Neutral:** the rest is built: reading docs, code, git history, and a named folder, the estimate, resume, and the corroboration (#1615), size (#1616), and retired-content (#1673) rules. Labeling edges at onboarding was reopened as a separate question and isn't part of this decision.
