### Added

- **Host-parity upgrade banners (`⬆ aelfrice X.Y.Z — run ...`) for Antigravity and Codex.** Aelfrice `lifecycle.format_update_banner` returns host-specific upgrade banner text (`/aelf-upgrade` for antigravity, `$aelf-upgrade` for codex, `/aelf:upgrade` for claude). Aelfrice `setup --host antigravity` installs or composes `aelf statusline --host antigravity` into `ANTIGRAVITY_CLI_SETTINGS` when present (respecting `--no-statusline`), and unsetup removes or unwraps it cleanly. Aelfrice `SessionStart` hook emits cached host-formatted update banners for Antigravity (`injectSteps` `metadata.user_markdown`) and Codex (`systemMessage` JSON) with zero network I/O.

  - On by default: yes (`SessionStart` notice on both hosts, plus CLI `statusLine` integration on `aelf setup --host antigravity` unless `--no-statusline` is passed).
  - Reached from the hook path: yes (`session_start` reads `lifecycle.read_cache()` locally and emits host-formatted notices).
  - Measured on: `tests/test_upgrade_banner_host_parity.py` plus existing statusline, upgrade UX, Antigravity, Codex, no-network-on-retrieval, and option-rejection suites on `archon-ts`.
  - Precision: not a labeling feature.
