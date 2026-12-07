### Fixed

- **Wire the `PreToolUse` prohibitive user-lock guard for file-edit tools (`Write|Edit|MultiEdit|NotebookEdit`) ([#2041](https://github.com/robotrocketscience/aelfrice/issues/2041)).** `aelf setup` installs a `PreToolUse` entry on `LOCK_GUARD_EDIT_MATCHER` (`Write|Edit|MultiEdit|NotebookEdit`) invoking `aelf-search-tool-hook` alongside `SEARCH_TOOL_MATCHER` and `SEARCH_TOOL_BASH_MATCHER`, while `aelf unsetup` and `uninstall_lock_guard_edit_hook` remove it cleanly without disturbing sibling matchers. When `aelf-search-tool-hook` (`hook_search_tool.main`) receives a `PreToolUse` call for `Edit`, `Write`, `MultiEdit`, or `NotebookEdit` targeting a file covered by an active prohibitive user lock, `aelfrice` runs `hook_payload.check_lock_violation` before search dispatch, prints the violated lock to stderr, and exits with code `2` without injecting search context.

  - On by default: yes (`lock_guard_edit` is `default_on` in `hook_manifest.json` and wired by `aelf setup`; opt out with `--no-lock-guard-edit`).
  - Hook path: `PreToolUse` (`Write|Edit|MultiEdit|NotebookEdit` -> `aelf-search-tool-hook`).
  - Measured on: synthetic stores and settings files in `tests/test_spec_intended_design.py::test_lock_overflow_keeps_the_closest_rules_a_hook_can_block_and_nothing_autolocks` and `tests/test_aelf_setup_lock_guard_edit.py`.
  - Precision: 0 false blocks on unrelated file targets in `tests/test_aelf_setup_lock_guard_edit.py`; live-session false-positive rate on real transcripts was not measured.
