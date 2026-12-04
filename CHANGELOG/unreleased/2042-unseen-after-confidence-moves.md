### Changed

- **Try unseen memories automatically only after confidence moves ([#2042](https://github.com/robotrocketscience/aelfrice/issues/2042)).** `MemoryStore.bump_posterior` now records a `confidence_moved` marker in `schema_meta` on any non-zero posterior change, and `MemoryStore.has_confidence_moved` checks that marker (with a read-only `feedback_history` fallback excluding exposure-only, locked, and lifecycle-audit rows, cached per store instance once true). `retrieval.is_exploration_enabled` enables the exploration slot when no explicit environment, kwarg, or `.aelfrice.toml` override is set and the store's confidence has moved. On the very first exploration claim after confidence moves (`fire_idx == 1`, when cadence is positive), `hook._substitute_exploration_slots` fires immediately and falls back to `MemoryStore.unseen_exploration_pool` when no topic-matching unseen belief remains. `BM25Index.score` also drops high-document-frequency grammatical filler words (`df >= N/2`) on queries with content tokens, while keeping negation, modals, and pronouns intact, so an unrelated memory sharing only `"the"` or `"a"` is not retrieved before confidence moves.

  - On by default: yes, once confidence has moved on evidence; remains off while confidence is unchanged.
  - Hook path: UserPromptSubmit (`hook._substitute_exploration_slots`).
  - Measured on: `tests/test_spec_intended_design.py::test_unseen_memories_are_tried_only_after_confidence_moves` and `tests/test_unseen_after_confidence_moves_2042.py`.
  - Precision: not a labeling feature.
