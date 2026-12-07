### Fixed

- **`/aelf:onboard` (`--check` and `--emit-candidates`) includes past session transcripts in the candidate pool.** `aelf onboard PATH --check` and `aelf onboard PATH --emit-candidates` previously read only docs, git commits, and Python AST docstrings, reporting zero new candidates on a folder containing only `.jsonl` transcripts. `scanner.extract_transcripts(root)` now walks `.jsonl` transcripts read-only via `_iter_transcript_files`, `ingest.iter_jsonl_user_turns`, and `sentence_partition.partition_sentences` to emit `transcript:RELPATH` candidates with UTC timestamps and deduplicated sentences while skipping non-transcript JSONL, assistant turns, and excluded paths, and `classification._scan_pool` includes those candidates so `--check`, `--emit-candidates`, and `--accept-classifications` handle transcript-only folders without writing to the store during pre-scan.

  - On by default: yes. `aelf onboard --check` and `aelf onboard --emit-candidates` include eligible `.jsonl` transcripts in `_scan_pool` by default.
  - Hook path: no. Reached only from `aelf onboard --check`, `--emit-candidates`, and `/aelf:onboard`.
  - Measured on: synthetic transcript-only and mixed JSONL directories in `tests/test_onboard_transcript_pool.py` covering `--check`, `--emit-candidates`, `--accept-classifications`, read-only pre-scan invariants, and `replay_full_equality`.
  - Precision: not a labeling feature; reuses the deterministic JSONL user-turn parser (`_parse_jsonl_user_turn`) and `partition_sentences` while leaving typing and persistence decisions to the host subagent.
