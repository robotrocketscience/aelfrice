### Added

- **`aelf onboard <path>` reads past session transcripts in the scanned folder ([#2030](https://github.com/robotrocketscience/aelfrice/issues/2030)).** Onboarding via `aelf onboard <path>` now discovers `*.jsonl` transcript files under `<path>` (honoring the scanner's excluded directories, symlink skips, and `INEDIBLE` exclusions) and ingests them with the transcript pipeline, matching `aelf ingest-transcript`: user turns become `user_transcript` beliefs with `source_kind = "transcript"` and `source_path = "transcript"`, `DERIVED_FROM` and `TEMPORAL_NEXT` edges link consecutive user turns within a session, and assistant turns are skipped.

  - On by default: yes. `aelf onboard <path>` and `scan_repo()` discover and ingest `*.jsonl` transcripts in the target directory by default.
  - Hook path: no. Reached only from `aelf onboard <path>` / `scan_repo()`.
  - Measured on: synthetic temporary repositories with aelfrice `turns.jsonl` and host session JSONL files via `@spec("IB-04c")` and `tests/test_onboard_transcripts_2030.py`.
  - Precision: not a labeling feature; reuses the existing deterministic transcript ingest classifier (`aelf ingest-transcript`).
