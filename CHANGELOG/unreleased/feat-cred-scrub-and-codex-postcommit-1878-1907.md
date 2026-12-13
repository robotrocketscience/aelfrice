### Added

- **Add store credential scrubber and Codex git `post-commit` ingest ([#1878](https://github.com/robotrocketscience/aelfrice/issues/1878), [#1907](https://github.com/robotrocketscience/aelfrice/issues/1907)).**

  Aelf scrub scans a store and its companion JSONL logs by fixed credential shapes (plus opt-in high-entropy tokens), prints only counts by shape and target, refuses when another process holds the store, and on --apply deletes matched beliefs and redacts remaining rows and logs before rebuilding FTS5 and vacuuming (#1878). Aelf setup --host codex installs the per-repository git post-commit block and strips any legacy PostToolUse aelf-commit-ingest entry from hooks.json while unsetup keeps a shared post-commit block until the other host unsets and doctor --host codex flags leftover PostToolUse commit-ingest handlers as stale (#1907).

  - On by default: `scrub` is explicit dry-run by default (`--apply` to mutate); Codex git `post-commit` wiring is enabled by default in `setup --host codex` (`--no-commit-ingest` to opt out).
  - Reached from the hook path: no (`scrub` is CLI-only; git `post-commit` triggers commit ingest outside agent hooks).
  - Measured on: `tests/test_scrub_1878.py`, `tests/test_codex_post_commit_1907.py`, Codex host test suites, and `scripts/check_claims_ledger.py` on `archon-ts`.
  - Precision: fixed-shape rules (not a classifier); verified against planted credential shapes and planted negatives.
