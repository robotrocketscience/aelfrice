### Fixed

- **Quote spaced hook command paths during setup and flag unquoted ones in doctor ([#1908](https://github.com/robotrocketscience/aelfrice/issues/1908)).**

  Aelfrice `setup` writes shell-quoted hook command paths for installs containing spaces on Claude, Codex, and Antigravity hosts while leaving unspaced paths unchanged, replaces legacy unquoted handlers on re-run without duplication, and exits nonzero in `aelf doctor` across all three hosts when an existing hook command has unquoted spaces ([#1908](https://github.com/robotrocketscience/aelfrice/issues/1908)).

  - On by default: yes.
  - Reached from the hook path: no (`setup` / `doctor` CLI surfaces).
  - Measured on: `tests/test_setup_spaced_path_quoting_1908.py` plus spaced-ownership, launcher, setup-resolution, Codex, Antigravity, and claims-ledger suites on `archon-ts`.
  - Precision: not a labeling feature.
