### Fixed

- **The post-compaction rebuild block bounds its pack and lock lanes and recounts `budget_used` after trimming ([#2024](https://github.com/robotrocketscience/aelfrice/issues/2024)).** On `SessionStart` with `source == "compact"`, the context rebuilder packs each belief at its full rendered element line length instead of content length divided by four, bounds overflowing user locks in render order with a pointer line to `aelf locked`, omits locks already shown in the session-start baseline, and recomputes `budget_used` after `_fit_to_room` trims trailing elements. The configuration guide `docs/user/CONFIG.md` documents the `[rebuilder] token_budget` unit and bounds.

  - On by default: yes. Applies automatically on every post-compaction `SessionStart` (`source == "compact"`) fire.
  - Reached from the hook path: yes, via `aelfrice.hook._build_rebuild_block_from_payload`, `aelfrice.context_rebuilder.rebuild_v14`, and `aelfrice.hook._fit_to_room`.
  - Measured on: synthetic 300-short-belief and 60-lock temporary stores in `tests/test_rebuild_budget_used_2024.py`, verifying `budget_used` numerator <= denominator, exact equality with emitted `<belief>` line lengths after cuts, and zero repeated locks from `<aelfrice-baseline>`.
  - Precision: not a labeling feature.
