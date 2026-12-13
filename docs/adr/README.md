# Architecture Decision Records

Each architecture decision record (ADR) documents one technical decision: the context, the choice you made, the alternatives you considered, and the consequences. ADRs are append-only. If a later decision supersedes an ADR, add a new ADR that links back to the one it replaces instead of editing the original.

## Index

- [0001 — Record architecture decisions](0001-record-architecture-decisions.md) (amended by [0004](0004-record-standing-product-rulings-as-adrs.md))
- [0002 — Two-repo physical separation for public/private boundary](0002-two-repo-physical-separation.md)
- [0003 — `project_context` holds repo identity](0003-project-context-repo-identity-convention.md) (amended by [0024](0024-store-selection-by-folder-marker.md))
- [0004 — Record standing product rulings as ADRs](0004-record-standing-product-rulings-as-adrs.md)
- [0005 — Runtime methods are deterministic](0005-runtime-methods-are-deterministic.md)
- [0006 — Defaults change only with evidence](0006-defaults-change-only-with-evidence.md)
- [0007 — Cold hook calls stay under 500 ms at p95](0007-cold-hook-calls-stay-under-500-ms-at-p95.md)
- [0008 — Model labeling runs through the host, never an API key](0008-model-labeling-runs-through-the-host-never-an-api-key.md)
- [0009 — Public claims are backed by tests, and removed features leave no claims](0009-public-claims-are-backed-by-tests-and-removed-features-leave-no-claims.md)
- [0010 — A status command shows each feature's state and use](0010-a-status-command-shows-each-features-state-and-use.md)
- [0011 — Onboarding scope, estimate, and resume](0011-onboarding-scope-estimate-and-resume.md)
- [0012 — Belief type stays out of ranking](0012-belief-type-stays-out-of-ranking.md)
- [0013 — Knowledge graph conventions](0013-knowledge-graph-conventions.md)
- [0014 — Supersession lives only in SUPERSEDES](0014-supersession-lives-only-in-supersedes.md)
- [0015 — Trust lives in origin](0015-trust-lives-in-origin.md)
- [0016 — Commits store no beliefs or edges](0016-commits-store-no-beliefs-or-edges.md)
- [0017 — Unproven relations live in a log](0017-unproven-relations-live-in-a-log.md)
- [0018 — The re-test upgrade runs on a copy](0018-the-re-test-upgrade-runs-on-a-copy.md)
- [0019 — Temporal links stay on, and repairs never guess](0019-temporal-links-stay-on-and-repairs-never-guess.md)
- [0020 — Retirement is reversible and audited](0020-retirement-is-reversible-and-audited.md)
- [0021 — Locks are written only by the user](0021-locks-are-written-only-by-the-user.md)
- [0022 — Lock delivery: relevance on overflow, blocking, and triggers](0022-lock-delivery-relevance-on-overflow-blocking-and-triggers.md)
- [0023 — User-scope locks](0023-user-scope-locks.md)
- [0024 — Store selection by folder marker](0024-store-selection-by-folder-marker.md) (amends [0003](0003-project-context-repo-identity-convention.md))
- [0025 — Per-prompt memory block: one bound, no repeats, an off switch](0025-per-prompt-memory-block-one-bound-no-repeats-an-off-switch.md)
- [0026 — Shortening memories by kind](0026-shortening-memories-by-kind.md)
- [0027 — Session start and compaction restore](0027-session-start-and-compaction-restore.md)
- [0028 — Confidence is earned through use](0028-confidence-is-earned-through-use.md)
- [0029 — Turn logger deduplicates by host prompt id](0029-turn-logger-dedupes-by-prompt-id.md)

## Format

ADRs follow a lightweight Nygard-style template. See [the ADR template](template.md). Numbering is monotonic. File names use the pattern `NNNN-kebab-case-title.md`.

## When to write one

Write an ADR when the decision:

- Affects how code is structured across multiple modules.
- Constrains future work, for example by picking a dependency, a storage format, or an API contract.
- Was non-obvious, that is, you considered alternatives and would forget the reasoning in six months.

Don't write an ADR for routine bugfixes, dependency bumps, or local refactors.
