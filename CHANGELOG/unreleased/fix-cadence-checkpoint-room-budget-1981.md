### Fixed

- **The UPS cadence checkpoint packs within its rendered-character room, drops oldest turns first, and leaves zero trailing indent or stale `budget_used` ([#1981](https://github.com/robotrocketscience/aelfrice/issues/1981)).** On `UserPromptSubmit` cadence checkpoint fires, the context rebuilder caps recent turns to a fixed share of `room_chars` by dropping oldest turns first, enforces the remaining character room (with bounded locks and `[rebuilder] token_budget` first) so `_fit_to_room` deletes zero beliefs unnecessarily, strips leading indent when `_BELIEF_ELEMENT_RE` or `_fit_to_room` deletes elements, deletes turn elements oldest-first before any belief in `_fit_to_room`, and recomputes `budget_used` after any cut.

  - On by default: no (`[cadence] enabled` defaults off); when cadence is enabled, applies automatically on every `UserPromptSubmit` cadence checkpoint fire.
  - Reached from the hook path: yes, via `aelfrice.hook._run_cadence_rebuild`, `aelfrice.context_rebuilder.rebuild_v14`, and `aelfrice.hook._fit_to_room`.
  - Measured on: synthetic Cases A-D stores (300 short beliefs, 50 long turns, 60 locks, and 300 long beliefs) in `tests/test_cadence_checkpoint_room_budget_1981.py`, verifying zero belief cuts by `_fit_to_room`, zero whitespace-only lines, closed retrieved-beliefs on Case B, and exact `budget_used`.
  - Precision: not a labeling feature.
