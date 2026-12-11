### Fixed

- **Fix doctor manifest fallback, per-row event+matcher validation, and shell command resolution ([#1989](https://github.com/robotrocketscience/aelfrice/issues/1989), [#1988](https://github.com/robotrocketscience/aelfrice/issues/1988), [#1914](https://github.com/robotrocketscience/aelfrice/issues/1914)).**

  Aelfrice `doctor` emits warnings for unreadable hook manifests and opt-out files independently while matching fallback basenames to default-on manifest hooks without default-off entries ([#1989](https://github.com/robotrocketscience/aelfrice/issues/1989)). Aelfrice `doctor` checks each default-on manifest row by its event and matcher so missing shared-program entries like `search_tool_bash` are named individually ([#1988](https://github.com/robotrocketscience/aelfrice/issues/1988)). Aelfrice `doctor` expands tilde, environment variables, and leading assignments in hook commands and exits zero when only non-aelfrice hooks are broken ([#1914](https://github.com/robotrocketscience/aelfrice/issues/1914)).

  - On by default: yes.
  - Reached from the hook path: no (`doctor` diagnostic surface).
  - Measured on: `tests/test_doctor_manifest_matchers_and_shell_1989_1988_1914.py` plus existing doctor, hook-convergence, claims-ledger, and derived-figures suites on `archon-ts`.
  - Precision: not a labeling feature.
