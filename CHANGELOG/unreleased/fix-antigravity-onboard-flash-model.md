### Fixed

- **Pin `Model="flash"` instead of `flash_lite` for Antigravity `aelf-onboard` subagents.** The Antigravity skill generator now adds an adapter note telling `invoke_subagent` to pass `Model="flash"` (and not `flash_lite`) whenever a skill references `low-cost model`.

  - On by default: yes.
  - Reached from the hook path: no.
  - Measured on: `tests/test_host_antigravity.py::test_antigravity_onboard_skill_pins_flash_model` on `archon-ts`.
  - Precision: not a labeling feature; deterministic adapter instruction emission.
