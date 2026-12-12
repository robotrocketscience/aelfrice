### Fixed

- **Scrub deleted belief text from neighbor logs, edge anchors, FTS5 tables, free pages, and BM25F sidecars ([#1984](https://github.com/robotrocketscience/aelfrice/issues/1984), [#1961](https://github.com/robotrocketscience/aelfrice/issues/1961)).**

  A hard delete in aelfrice removes deleted text from neighbor `derived_from.prior_text` log rows, `derived_edge_ids`, and edge `anchor_text` while preserving remaining live beliefs, invalidates the `memory.db.bm25f` sidecar, runs a one-time pre-#1946 scrub migration on writable open without touching #219 dedup rows, and enables `secure_delete`, FTS5 rebuild, `VACUUM`, and WAL truncation so zero deleted bytes remain in the store file ([#1984](https://github.com/robotrocketscience/aelfrice/issues/1984), [#1961](https://github.com/robotrocketscience/aelfrice/issues/1961)).

  The one-time pass's marker check adds two `SELECT` statements to every store open. At the repo-store layout, a settled store's writable open now issues 95 statements instead of 93: 30 `SELECT` instead of 28, a migration check of 27 instead of 25, and 89 statements that a read-only handle avoids instead of 87. Outside the repo-store layout, the open issues 94 instead of 92, and on a store with one expired lock, 103 instead of 101. The [#1945](https://github.com/robotrocketscience/aelfrice/issues/1945) retired-lock entry, the [#1650](https://github.com/robotrocketscience/aelfrice/issues/1650) `belief_support_evidence` entry, and the [#1561](https://github.com/robotrocketscience/aelfrice/issues/1561) store-open entry keep the counts measured at those changes, and the markers that bound the total, no-repo, expired-lock, `SELECT`, migration-check, and avoidable counts to `benchmarks/store_open_cost.py` move here, re-derived.
  <!-- derived: benchmarks/store_open_cost.py#statements = 95 -->
  <!-- derived: benchmarks/store_open_cost.py#no_repo_identity_statements = 94 -->
  <!-- derived: benchmarks/store_open_cost.py#expired_lock_statements = 103 -->
  <!-- derived: benchmarks/store_open_cost.py#selects = 30 -->
  <!-- derived: benchmarks/store_open_cost.py#migration_check_statements = 27 -->
  <!-- derived: benchmarks/store_open_cost.py#avoidable_statements = 89 -->

  - On by default: yes.
  - Reached from the hook path: no (`aelf delete` and writable-open one-time migration only).
  - Measured on: `tests/test_delete_scrub_copies_and_fts_1984_1961.py`, 20,000-belief `archon-ts` latency and migration benchmark, and `scripts/check_claims_ledger.py`.
  - Precision: not a labeling feature.
