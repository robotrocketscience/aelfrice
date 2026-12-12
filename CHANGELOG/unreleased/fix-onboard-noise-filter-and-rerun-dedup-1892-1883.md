### Fixed

- **Filter noise in onboard handshake and dedup `scan_repo(llm_router=...)` re-runs ([#1892](https://github.com/robotrocketscience/aelfrice/issues/1892), [#1883](https://github.com/robotrocketscience/aelfrice/issues/1883)).**

  Aelfrice applies `is_noise` with `NoiseConfig.discover` inside `_scan_pool` so `aelf onboard --check` and `--emit-candidates` drop filtered noise and match `scan_repo` ([#1892](https://github.com/robotrocketscience/aelfrice/issues/1892)), and skips already-stored candidates by id and `content_hash` before calling `llm_router.classify` inside `scan_repo` while CLI `--llm-classify` remains removed per PR #2064 ([#1883](https://github.com/robotrocketscience/aelfrice/issues/1883)).

  - On by default: yes.
  - Hook path: none.
  - Measured on: `tests/test_onboard_noise_filter_and_rerun_dedup_1892_1883.py`, onboard and scanner suites, and `scripts/check_claims_ledger.py` on `archon-ts`.
  - Precision: not a labeling feature.
