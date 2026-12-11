### Fixed

- **Fix `--no-claude-memory-mirror` opt-out persistence, malformed `settings.json` refusal, and uninstall residue ([#1915](https://github.com/robotrocketscience/aelfrice/issues/1915)).**

  Aelfrice `setup` persists `--no-claude-memory-mirror` in `opt-out-hooks.json` across auto-install upgrades, rejects malformed or array-shaped `settings.json` with a single-line error before creating lock files or dotdir state, and preserves `settings.json` permissions; `aelf uninstall` prunes empty hook arrays and removes `settings.json.lock` ([#1915](https://github.com/robotrocketscience/aelfrice/issues/1915)).

  - On by default: yes.
  - Reached from the hook path: no (`setup` / `uninstall` CLI surfaces).
  - Measured on: `tests/test_setup_optout_malformed_uninstall_1915.py` plus existing setup, uninstall, auto-install, host characterization, and claims-ledger suites on `archon-ts`.
  - Precision: not a labeling feature.
