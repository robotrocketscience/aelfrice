# 0020 — Retirement is reversible and audited

- **Status:** Accepted
- **Date:** 2026-11-25
- **Deciders:** @robotrocketscience

## Context

Retiring a belief sets its `valid_to`, which drops it from retrieval and search and keeps its edges and evidence. `aelf restore` clears `valid_to` again (`src/aelfrice/store.py:3880-3983`).

Before #2019, three retire paths wrote no `feedback_history` row, so nothing recorded when or why a belief left retrieval. Before #1215, re-asserting retired text was swallowed: a corroboration row landed on the retired row, nothing became visible, and `aelf lock` on a retired statement printed success while `aelf locked` stayed empty.

## Decision

Every new retirement records its reason, and every retirement can be undone.

- Every path that retires an active belief writes one `feedback_history` row naming that path. `aelf retire` (`src/aelfrice/cli.py:4322-4329`), `aelf review` removals (`src/aelfrice/review.py:277-285`), and relay-row retirement (`src/aelfrice/relay_rows.py:433-436`) write their own rows. Wonder collection, scheduled-prompt retirement, and `aelf doctor --prune-noise` write theirs through `MemoryStore.retire_belief_with_feedback`, in the same transaction as the retirement (`src/aelfrice/store.py:3911-3944`; #2019, PR #2021). `aelf retire` writes its row at valence -1.0, and the automatic paths write theirs at 0.0 (`src/aelfrice/models.py:369-373`).
- The rule covers new retirements only. A belief retired before it keeps no reason. `aelf migrate` copies a belief that is already retired in the source store as retired and writes no row (`src/aelfrice/migrate.py:380-386`), since the reason belongs to the source store.
- `aelf lock` is the only shipped path that revives retired text. Re-asserting retired text through `aelf lock` brings the belief back at the posterior it had when it was retired, writes one `reassert:revive` row, and prints no revive notice (`src/aelfrice/store.py:5417-5432`; #1215, PR #1216). Only `aelf lock` writes the ingest source that counts as a person asserting (`src/aelfrice/models.py:334-337`, `src/aelfrice/cli.py:1996-2009`). `aelf restore` and `aelf doctor --restore-relay-rows` bring a belief back by id, not by text.
- Background capture leaves retired text retired and records nothing. That covers transcript, commit, file, wonder, memory-file mirror, and migration ingest.
- `aelf restore` writes a `user_restored` row (`src/aelfrice/cli.py:4372-4377`), and wonder collection spares any phantom with a feedback row other than a retrieval exposure (`src/aelfrice/store.py:4103-4109`), so a restored phantom isn't collected again.
- Wonder collection never retires a user-locked belief (`src/aelfrice/store.py:4099`), and it keeps a phantom that evidence promotion could still promote (`src/aelfrice/wonder/lifecycle.py:263-268`; #1658).

## Alternatives considered

- **Let any re-assertion revive retired text.** Rejected: a transcript or commit scan that finds the text again isn't the user asking for it back, and reviving on it would undo the user's curation.
- **Insert a fresh row beside the retired one.** Rejected: `content_hash` is unique (#219), so the retired row still owns the text.
- **Revive with a reset posterior and print a notice.** The first ruling on #1215 chose this. PR #1216 replaced it: the belief comes back where it left, and the `reassert:revive` row keeps the revival from being silent.

## Consequences

- **Positive:** every new retirement can be explained and undone.
- **Negative:** retirements from before #2019 stay unexplained. `aelf retire` and `aelf review` commit the row and the retirement separately, so a failure between the two commits leaves one without the other; a tracking issue is drafted and cited once filed.
- **Neutral:** supersession isn't retirement and writes no `valid_to`; ADR 0014 records where it lives.
