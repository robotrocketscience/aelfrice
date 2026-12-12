### Fixed

- **Codex parity nits: setup/unsetup preflights, case-insensitive uv prediction, and diagnostics ([#1957](https://github.com/robotrocketscience/aelfrice/issues/1957)).**

  Aelfrice `setup` handles >255-byte hook command path components in `prune_broken_aelf_hooks` without crashing on `OSError`, refuses `hooks.json` files holding lone UTF-16 surrogates or Codex-rejected nesting depths (128-256 levels) unless `--force` is passed, skips lone-surrogate ledger refusals when it writes no ledger, matches `PATH` directories and predicted program names case-insensitively on case-insensitive filesystems, caches `uv tool dir --bin` across preflight and execution, and clarifies pre-migration, dangling link-chain, failed-migration, `unsetup`, and opt-out ordering diagnostics.

  - On by default: yes.
  - Reached from the hook path: no (`setup`, `unsetup`, and `doctor` CLI surfaces).
  - Measured on: `tests/test_codex_parity_nits_1957.py`, `tests/test_codex_doctor_launch_1812.py`, and `scripts/check_claims_ledger.py` on `archon-ts`.
  - Precision: not a labeling feature.
