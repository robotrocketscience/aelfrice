### Internal

- **Extend the AST origin-from-type source scan to catch cross-function helper flows ([#2022](https://github.com/robotrocketscience/aelfrice/issues/2022)).** Strengthened `tests/test_origin_not_from_type.py` so `_origin_from_type_sites` tracks belief-type-checking helpers, origin-writing helpers, tainted locals, and type-guarded control flow across functions in a module (such as filtering candidates with `_belief_is_correction_class` before passing them to `_autolock_candidates`). Also updated stale comments after [#2041](https://github.com/robotrocketscience/aelfrice/issues/2041) removed `AELF_AUTOLOCK_CORRECTIONS=1` from `hook.py`, and added regression tests for the cross-function patterns.

  - On by default: yes (test-suite source scan; no runtime change).
  - Reached from the hook path: no.
  - Measured on: all Python source files under `src/aelfrice/` and synthetic cross-function AST fixtures in `tests/test_origin_not_from_type.py`.
  - Precision: not a labeling feature; 0 false positives across `src/aelfrice/**/*.py`.
