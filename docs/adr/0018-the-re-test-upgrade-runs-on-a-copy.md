# 0018 — The re-test upgrade runs on a copy

- **Status:** Accepted
- **Date:** 2026-11-27
- **Deciders:** @robotrocketscience

## Context

Parts of the store design are being re-tested. Moving an existing store onto the re-tested design rewrites much of it at once, and a store holds a user's whole memory. `aelf migrate` copies beliefs from a legacy store only. It has no path that upgrades the current store on a copy, reports what changes, and waits for confirmation (#2032). One whole-store rewrite already ships: `aelf doctor` moves a pre-v1.x per-project store to a `.pre-v1x.bak` backup and rebuilds it under the current schema, with no prompt (#593, `src/aelfrice/doctor.py:2203-2241`, `src/aelfrice/migrate.py:502-560`).

Smaller schema changes already run when a store opens. The store runs its one-shot passes at open (`src/aelfrice/store.py:1875-1930`). Each pass checks a completion marker in `schema_meta` and does nothing once the marker is set, as the `project_context` backfill does (`src/aelfrice/store.py:2458-2490`). A pass that raises is recorded under a `migration_failed:<name>` key and retried on the next open, so the store still opens (`src/aelfrice/store.py:2195-2278`).

Repairs of data already in stores are a third case. #1611 made the scanner write git dates as UTC for new rows. #1660 then rewrote the offset-form dates that stores already held, and it had to choose between an automatic migration and an explicit command.

## Decision

The upgrade onto the re-tested design runs on a copy of the store, prints a before-and-after report, and swaps the copy in only after the user confirms. If the user declines, the store stays unchanged.

This decision covers that one upgrade. Small automatic migrations keep running when a store opens, each gated by its `schema_meta` marker, and the pre-v1.x rebuild from #593 stays as it is.

A repair of data already in stores ships first as an explicit `aelf doctor` command that reports counts before it writes. It becomes an automatic migration only after it has run on existing stores. `aelf doctor --repair-utc-created-at` (#1660) follows this rule: by default it reports the rows, the sessions, and the spine edges it would change, and it writes them only with `--apply` (`src/aelfrice/cli.py:8742-8759`).

## Alternatives considered

- **Run the upgrade as an automatic migration when the store opens.** Rejected: most of the store would be rewritten before the user sees what changes.
- **Route every migration through the confirmed upgrade.** Rejected: small schema changes would then wait on a user command, where today they apply without user action.
- **Ship a repair as an automatic migration from the start.** Rejected: the explicit command shows the counts on existing stores before anything is written.

## Consequences

- **Positive:** the large upgrade never rewrites a store without a report and the user's confirmation.
- **Negative:** users run one extra command, and answer its prompt, to move onto the re-tested design.
- **Neutral:** everyday schema changes keep applying at open without user action. The UTC repair from #1660 is still an explicit command and hasn't become an automatic migration. Not built: no command upgrades a store on a copy; #2032 builds it.
