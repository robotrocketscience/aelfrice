### Performance

- **Stop writing unused version-vector tables and gate `belief_touches` writes ([#1917](https://github.com/robotrocketscience/aelfrice/issues/1917)).** Aelfrice `MemoryStore` now skips per-write `belief_versions`, `edge_versions`, and `log_versions` updates and their two open-time backfills (`_maybe_backfill_version_vectors`, `_maybe_backfill_log_version_vectors`) by default while keeping the tables, indexes, `local_scope_id`, and `get_*_version_vector` getters intact for schema/migration backward compatibility. Opt back in via `AELFRICE_VERSION_VECTORS=1`, `[federation] version_vectors = true` in `.aelfrice.toml`, or `MemoryStore(..., version_vectors=True)`. `UserPromptSubmit` also gates `belief_touches` writes (`hook._record_touches`) behind `hot_path.is_hot_path_touches_enabled()` (default off; opt in via `AELFRICE_HOT_PATH_TOUCHES=1` or `[hot_path] record_touches = true`), matching the shipped state where no retrieval consumer reads `belief_touches` (#848).

  Skipping the two open-time version-vector backfill checks removes four `SELECT` statements from every settled store's writable open, and skipping `_bump_belief_version` during `sweep_expired_locks` removes one DML statement and one mutated row from the expired-lock sweep. At the repo-store layout, a settled store's writable open now issues 93 statements instead of 97: 28 `SELECT` instead of 32, a migration check of 25 instead of 29, and 87 statements that a read-only handle avoids instead of 91. Outside the repo-store layout, the open issues 92 instead of 96, and on a store with one expired lock, 100 instead of 105 (8 sweep statements instead of 9, 5 DML statements instead of 6, and 5 rows mutated instead of 6). The [#2003](https://github.com/robotrocketscience/aelfrice/issues/2003) temporal-spine entry and the [#1561](https://github.com/robotrocketscience/aelfrice/issues/1561) store-open entry keep the counts measured at those changes, and the markers that bound the changed counts to `benchmarks/store_open_cost.py` move here, re-derived.
  <!-- derived: benchmarks/store_open_cost.py#statements = 93 -->
  <!-- derived: benchmarks/store_open_cost.py#no_repo_identity_statements = 92 -->
  <!-- derived: benchmarks/store_open_cost.py#expired_lock_statements = 100 -->
  <!-- derived: benchmarks/store_open_cost.py#selects = 28 -->
  <!-- derived: benchmarks/store_open_cost.py#migration_check_statements = 25 -->
  <!-- derived: benchmarks/store_open_cost.py#avoidable_statements = 87 -->
  <!-- derived: benchmarks/store_open_cost.py#expired_lock_sweep_statements = 8 -->
  <!-- derived: benchmarks/store_open_cost.py#expired_lock_dml_statements = 5 -->
  <!-- derived: benchmarks/store_open_cost.py#expired_lock_rows_mutated = 5 -->

  - On by default: yes (version-vector writes/backfills and `belief_touches` writes are off by default; opt in via `[federation] version_vectors` / `AELFRICE_VERSION_VECTORS` and `[hot_path] record_touches` / `AELFRICE_HOT_PATH_TOUCHES`).
  - Reached from the hook path: yes (`MemoryStore.__init__` and belief/edge/log writes skip version-vector work on every hook store open/write; `UserPromptSubmit` skips `belief_touches` writes unless opted in).
  - Measured on: `benchmarks/store_open_cost.py`, `tests/test_version_vectors.py`, `tests/test_hot_path_touch_state.py`, `tests/test_ingest_log.py`, `tests/test_legacy_migration.py`, `tests/test_store_open_cost_1561.py`, `scripts/check_doc_defaults.py`, `scripts/check_derived_figures.py`, and `scripts/check_claims_ledger.py` on `archon-ts`.
  - Precision: not a labeling feature; deterministic boolean config/env gates.
