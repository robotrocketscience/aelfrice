# 0029 — Turn logger deduplicates by host prompt id

- **Status:** Accepted
- **Date:** 2026-12-13
- **Deciders:** @robotrocketscience

## Context

Duplicated hook registrations can fire the same `UserPromptSubmit` or `Stop` payload twice (#968). An earlier guard compared only `(session_id, role, text)` against the last record in `turns.jsonl` within 2 seconds. That heuristic dropped distinct user prompts that happened to repeat the previous text within 2 seconds, and missed duplicate hook fires when another session wrote or rotated the log between copies (#2000).

## Decision

The turn logger deduplicates primarily by the host's per-prompt key and keeps distinct prompt ids separate.

- When a payload carries a validated host `prompt_id`, that id is stored as `turn_id` (`src/aelfrice/transcript_logger.py:628-643`). A candidate is dropped as a duplicate when `(turn_id, role)` already appears in the tail of `turns.jsonl` or, when the live log holds no turn lines yet, in the tail of the newest archive (`src/aelfrice/transcript_logger.py:536-552`).
- Two turns carrying different validated host `prompt_id` values are never treated as duplicates, even when session, role, and text match within 2 seconds (`src/aelfrice/transcript_logger.py:374-414`).
- When no valid host `prompt_id` is present, consecutive turns matching `(session_id, role, text)` within `DUP_WINDOW_SECONDS = 2.0` (`src/aelfrice/transcript_logger.py:130`) are dropped as duplicates.
- Duplicate detection remains fail-soft under the non-blocking logger contract.

## Alternatives considered

- **Deduplicate solely by `(session_id, role, text)` within 2 seconds:** rejected. It drops legitimate repeated prompts with different host `prompt_id` values and misses copies separated by concurrent sessions or log rotation.
- **Remove duplicate filtering:** rejected. Duplicated hook registrations write repeated turns into `turns.jsonl` and inflate context-rebuilder inputs.

## Consequences

- **Positive:** concurrent sessions and log rotation no longer hide duplicate hook deliveries, and distinct prompts with identical text within 2 seconds are preserved when `prompt_id` differs.
- **Negative:** hosts that omit `prompt_id` still collapse identical consecutive turns within 2 seconds.
- **Neutral:** implemented in `_has_matching_prompt_id_turn`, `_distinct_prompt_ids`, `_is_consecutive_duplicate`, and `_append_unless_duplicate` (`src/aelfrice/transcript_logger.py:353-565`) and pinned by `IB-17` (`tests/test_spec_intended_design.py::test_the_turn_logger_keeps_a_turn_whose_prompt_id_differs`).
