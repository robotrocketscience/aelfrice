### Added

- **Add `aelf backfill` for random-batch belief relabeling with second-label verification ([#2031](https://github.com/robotrocketscience/aelfrice/issues/2031)).** `aelf backfill` selects a random batch of active, unlocked, non-speculative beliefs (`lock_level = 'none'`, `valid_to IS NULL`, and `type != 'speculative'`), relabels each item (with `--emit-candidates` for external labeling or the local rule classifier), emits any disagreements between the stored type and first-pass label via `--emit-disagreements` so a caller can obtain a second independent label (`--second-labels-file`), applies the new type under `--accept-labels` only when both passes agree, and reports unresolved conflicts for user review. Locked beliefs and speculative beliefs are never emitted or relabeled.

  - On by default: no (explicit `aelf backfill` CLI command only).
  - Hook path: none (not called from any hook).
  - Measured on: synthetic temporary stores in unit and subprocess tests.
  - Precision: not measured (delegates first-pass and second-pass labeling to the caller or the existing rule classifier).
