### Internal

- **Require fixed summary lines in the pull request template and check them on changelog fragments ([#2035](https://github.com/robotrocketscience/aelfrice/issues/2035)).** Added the four fixed lines to `.github/pull_request_template.md` and added `scripts/check_changelog_fixed_lines.py` so changelog entries can be verified for `On by default`, `Hook path`, `Measured on`, and `Precision`.

  - On by default: yes (template and checker script; no runtime change).
  - Reached from the hook path: no.
  - Measured on: fixture fragments in `tests/test_spec_intended_design.py` and `tests/test_changelog_fixed_lines_2035.py`.
  - Precision: not a labeling feature.
