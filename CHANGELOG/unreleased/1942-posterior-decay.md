### Added

- **Opt-in read-time L1 posterior decay ([#1942](https://github.com/robotrocketscience/aelfrice/issues/1942)).** Added `scoring.decayed_posterior` and retrieval plumbing (`AELFRICE_POSTERIOR_DECAY_HALF_LIFE_DAYS` / `[retrieval] posterior_decay_half_life_days`) to decay inactive unlocked L1 beliefs exponentially at retrieval time toward the Jeffreys `(0.5, 0.5)` prior, anchored to the latest of `created_at`, `last_confirmed_at`, and earned feedback in `feedback_history` (excluding passive `hook` exposure, `last_retrieved_at`, and `session_fade:*` rows). Stored `(alpha, beta)` values in SQLite are never mutated and locked beliefs are exempt.
  - On by default: no (default `0.0` off; set `30.0` days to opt in pending a dedicated retrieval-quality gate).
  - Hook path: `retrieve()` / `retrieve_v2()` / `retrieve_with_tiers()` L1 scoring via `_l1_hits()` when enabled (`UserPromptSubmit` and `aelf search`).
  - Measured on: offline counterfactual sweep across 19 lab stores and 36 local stores (`#1942` R7) plus 114 targeted and regression tests; SQLite `EXPLAIN QUERY PLAN` confirms `idx_feedback_belief` index use.
  - Precision: not a classifier (deterministic mathematical decay; no precision metric applies).
