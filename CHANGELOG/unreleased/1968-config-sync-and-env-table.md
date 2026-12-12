### Documentation

- **Reconcile `CONFIG.md` with implementation behavior, undocumented TOML tables/keys, and environment variables ([#1968](https://github.com/robotrocketscience/aelfrice/issues/1968), [#1919](https://github.com/robotrocketscience/aelfrice/issues/1919)).**

  Updated `docs/user/CONFIG.md` and three stale source docstrings/comments (`src/aelfrice/retrieval.py`, `src/aelfrice/relationship_detector.py`, `src/aelfrice/clustering.py`) to match shipped behavior: documented `[retrieval] bm25_k3`, `expansion_gate_enabled`, `use_max_coverage_pack`, `use_hrr_expand` (including `retrieve()` overriding TOML), `temporal_half_life_seconds`, `use_gamma_posterior_temperature`, `use_zeta_posterior_rerank`, `user_lock_share`, `[rebuild_log]`, `[dedup]`, `[hook_audit]`, `[user_prompt_submit_hook]`, `[cadence]`, hook budget/ceiling (`DEFAULT_HOOK_TOKEN_BUDGET = 1500`, `HOOK_BLOCK_TOKEN_CEILING = 6000`, `AELFRICE_HOOK_BLOCK_CEILING`), all `BFS_EDGE_WEIGHTS`, and every environment variable read in `src/aelfrice/`; corrected `[rebuilder] threshold_fraction`, `hrr_persist` production reach, `[noise]` paragraph floor and onboard scope, `use_entity_persist_demote`, `use_bm25f_anchors`, `use_type_aware_compression`, placeholder notice wording, phantom `max_fires_per_session` entry counting and `CORROBORATION_MIN_EPISODES`, `aelf rebuild` flags, and `conversation_aware_prompt_weight` behavior on L2.5 (`DEFAULT_QUERY_ENTITY_CAP = 16`) vs L1 (`bm25_k3 = 0.0`). Added `tests/test_config_docs_sync_1968_1919.py` and registered the new retrieval boolean keys in `scripts/check_doc_defaults.py`.

  - On by default: not applicable (documentation and doc-parity test sync only).
  - Reached from the hook path: not applicable (no runtime behavior change).
  - Measured on: `scripts/check_doc_defaults.py`, `scripts/check_claims_ledger.py --verify-mutants`, and doc-parity/config/env/defaults pytest suites on `archon-ts`.
  - Precision: not a labeling feature.
