### Added

- **Codex hook signals, context limits, fork-aware matcher, duplicate detection, and setup pre-checks ([#1812](https://github.com/robotrocketscience/aelfrice/issues/1812)).**

  Aelfrice `setup --host codex` writes `"additionalContextLimit": 9500` on context-returning handlers (`SessionStart`, `UserPromptSubmit` retrieval, and `PreToolUse` search-tool), updates the `SessionStart` matcher to `startup|resume|clear|compact|fork`, appends `--host codex` to the `SessionStart` command, and accepts `--status-message TEXT` for the `statusMessage` handler field. Aelfrice `SessionStart` on the `codex` host emits a `systemMessage` injection summary when `[hook] summary_line` or `AELFRICE_HOOK_SUMMARY_LINE=1` is enabled (off by default). Aelfrice `doctor --host codex` detects approved duplicate runs of setup's commands across `hooks.json` and `config.toml` `[hooks]`, stale `SessionStart` matchers missing `fork`, and parser-rejected `hooks.json`/`config.toml` files, and both `setup` halves validate UTF-8, JSON nesting depth (256 levels), lone surrogates, symlink/HOME preconditions, and opt-out ledger writability before mutating state (and predict `uv tool dir --bin` changes when `--migrate-to-uv` is passed).

  - On by default: yes for `additionalContextLimit`, `fork` matcher, doctor duplicate/parser checks, and setup pre-checks; opt-in for `[hook] summary_line` (`false` by default) and `--status-message`.
  - Reached from the hook path: yes (`session_start(..., host="codex")` checks `hook_summary.is_summary_line_enabled` locally with no network I/O).
  - Measured on: `tests/test_codex_hook_signals_1812.py`, `tests/test_codex_doctor_launch_1812.py`, `tests/test_codex_doctor_limits_1812.py`, and `scripts/check_claims_ledger.py` on `archon-ts`.
  - Precision: not a labeling feature.
