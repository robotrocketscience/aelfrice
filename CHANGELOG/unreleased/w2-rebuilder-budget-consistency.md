### Fixed

- **Cadence-checkpoint rebuilds now share the post-compaction rendered-line budget currency and recompute `budget_used` after trimming.** On the cadence-checkpoint path, `aelfrice.hook._run_cadence_rebuild` now uses `rendered_line_budget=True` in `_rebuild_and_format` and `recompute_budget=True` in `_fit_to_room`, so both `SessionStart` (`source == "compact"`) and `UserPromptSubmit` cadence-checkpoint rebuilds pack beliefs at rendered belief line length and report exact post-trim `budget_used` values; `docs/user/CONFIG.md` documents the shared budget currency, and the misplaced docstring of `_BELIEF_ELEMENT_RE` in `src/aelfrice/hook.py` sits directly beneath its definition.

  - On by default: yes, for the rebuilder currency when cadence is enabled (cadence itself remains off by default).
  - Reached from the hook path: yes, via `aelfrice.hook._run_cadence_rebuild` on `UserPromptSubmit` cadence-checkpoint and `Stop`.
  - Measured on: synthetic 30- to 300-belief temporary stores in `tests/test_rebuild_budget_used_2024.py`, verifying `budget_used` numerator <= denominator and exact equality with surviving `<belief>` line lengths after `_fit_to_room`.
  - Precision: not a labeling feature.

  With rendered-line budgeting and post-trim recomputation live on cadence rebuilds, the `scripts/measure_block_ceiling.py` derived markers move here from the historical `5.0.0` release notes (`CHANGELOG/v5.md#5.0.0`, whose visible release prose stays unchanged): the `--cadence` fire now emits 10349 payload tokens with 4236 checkpoint tokens and 15798 rebuild characters used (`15798/16000`), and `--resume-drop` carries 60 untrimmed recap `<belief>` elements.
  <!-- derived: scripts/measure_block_ceiling.py#cadence_fire_rebuild_budget_used_chars = 15798 -->
  <!-- derived: scripts/measure_block_ceiling.py#cadence_fire_checkpoint_tokens = 4236 -->
  <!-- derived: scripts/measure_block_ceiling.py#resume_recap_elements_untrimmed = 60 -->
  <!-- derived: scripts/measure_block_ceiling.py#cadence_fire_payload_tokens = 10349 -->
