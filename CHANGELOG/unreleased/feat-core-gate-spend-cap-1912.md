### Added

- **Cap background core-gate labeling spend and runs per session and per UTC day ([#1912](https://github.com/robotrocketscience/aelfrice/issues/1912)).**

  Before recording a session-end background batch or invoking `claude -p`, `aelfrice` reads `core_gate_background.jsonl` and skips spawning when `max_session_usd` (`0.50`), `max_daily_usd` (`2.00`), `max_session_runs` (`10`), or `max_daily_runs` (`50`) is reached or when the existing log is unreadable or malformed, leaving candidates unclaimed and logging a diagnostic to `stderr`.

  `aelf doctor core-gate` prints today's UTC spend and run totals, the latest session's spend and run totals, configured caps, and any malformed-line or unreadable-log warning.

  - On by default: yes (enforced with default caps whenever background core-gate labeling runs).
  - Reached from the hook path: yes (`aelfrice.hook._core_gate_label_in_background` and `aelfrice.core_gate_background._label_batch` -> `check_spend_cap`, plus `aelfrice.cli._cmd_doctor_core_gate` -> `doctor.core_gate_spend_status`).
  - Measured on: `tests/test_core_gate_spend_cap_1912.py` on `archon-ts`.
  - Precision: deterministic JSONL log summation and UTC date comparison (not a classifier).
