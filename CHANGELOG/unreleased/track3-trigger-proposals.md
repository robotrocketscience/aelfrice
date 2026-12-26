### Added

- **Automatic lock-trigger suggestions and proposal surfacing ([#2043](https://github.com/robotrocketscience/aelfrice/issues/2043)).** Adds deterministic lock-trigger suggestion (`suggest_lock_trigger`), `aelf lock --suggest-triggers`, pending proposal reminders in `aelf locked`, and propose-only Stop-hook trigger suggestions behind `[stop_hook] suggest_lock_triggers`. The deterministic extractor inspects unconditional locks for concrete file paths/globs, git/CLI commands, and workflow domain keywords while leaving general rules unconditional. Store proposal writes deduplicate pending items, never re-propose rejected triggers, and use full 26-character monotonic ULID proposal IDs to prevent same-millisecond collisions. Proposals remain strictly propose-only and never activate until approved.
  - On by default: yes for Stop-hook suggestions (propose-only, stderr only); manual on-demand via the CLI flag.
  - Hook path: `Stop` hook only (non-blocking stderr reminder, never writes stdout, never modifies locks).
  - Measured on: targeted unit, store, CLI, and Stop-hook test suite (`tests/test_lock_trigger_proposals.py`).
  - Precision: deterministic rule-based extractor (zero LLM calls, zero embeddings, strictly propose-only).
