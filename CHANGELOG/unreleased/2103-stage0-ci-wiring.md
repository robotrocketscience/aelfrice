### Internal

- **Wire the `stage0` acceptance suite into `test-outcomes`, repository ruleset settings, and nightly coverage ([#2103](https://github.com/robotrocketscience/aelfrice/issues/2103)).** Updated `.github/workflows/ci.yml` and `scripts/test_outcome_record.py` so `test-outcomes` waits on `stage0`, downloads `stage0-junit-*-<sha>` alongside `junit-*-<sha>`, merges both JUnit reports per Python leg (`3.12`, `3.13`), and passes when `stage0` is skipped by path filter while failing on lost reports; bumped the `ci.yml` `stage0` job timeout from 30 to 45 minutes. Added `"stage0 (3.12)"` and `"stage0 (3.13)"` to `DESIRED_REQUIRED_CHECKS` in `scripts/sync-repo-settings.sh`, and added report-only `stage0` (`stage0-3.14` on `ubuntu-24.04` with `lsof`) and `stage0-macos` (`stage0-macos-3.13` on `macos-15`) jobs to `.github/workflows/nightly-canary.yml` wired into `triage`, `publish`, and `report`.

  - On by default: yes (CI workflow, ruleset sync script, and nightly canary configuration; no runtime hook change).
  - Reached from the hook path: no.
  - Measured on: CI, outcome-ratchet, ruleset-sync, nightly-canary, and merge-train workflow contract tests in `tests/`.
  - Precision: not a labeling feature.
