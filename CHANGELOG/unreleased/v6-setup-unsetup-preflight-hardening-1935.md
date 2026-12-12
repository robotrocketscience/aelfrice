### Fixed

- **Validate setup and unsetup preconditions and Codex hook files before mutating state ([#1935](https://github.com/robotrocketscience/aelfrice/issues/1935)).**

  Aelfrice setup validates cross-scope settings files, lone UTF-16 surrogates, git `post-commit` writability, and `.aelfrice` dotdir symlinks before mutating state, while `aelf unsetup` validates git `post-commit` writability before removing hooks and Codex `hooks.json` transactions refuse non-regular files without blocking or creating `hooks.json.lock` residue ([#1935](https://github.com/robotrocketscience/aelfrice/issues/1935)).

  - On by default: yes.
  - Reached from the hook path: no (`setup` / `unsetup` CLI and Codex hook transaction surfaces).
  - Measured on: `tests/test_setup_unsetup_preflight_hardening_1935.py`, setup/unsetup/Codex transaction suites, and `scripts/check_claims_ledger.py` on `archon-ts`.
  - Precision: not a labeling feature.
