### Fixed

- **Backfill the temporal spine per store via `schema_meta`, preserve cleared spines across opens, and fix the latency benchmark's budget saturation ([#2003](https://github.com/robotrocketscience/aelfrice/issues/2003), [#2028](https://github.com/robotrocketscience/aelfrice/issues/2028)).**

  The one-shot temporal-spine backfill gates per store via `temporal_spine_backfill_complete` in `schema_meta` on writable `MemoryStore` open and `aelf setup` instead of a host sentinel, `clear_temporal_spine` (`aelf spine clear`) sets that marker so cleared spines are not rebuilt on subsequent opens ([#2003](https://github.com/robotrocketscience/aelfrice/issues/2003)), `README.md` and `docs/design/feature-temporal-spine.md` drop the host-sentinel and every-conversation claims ([#2003](https://github.com/robotrocketscience/aelfrice/issues/2003)), and `benchmarks/temporal_spine_latency.py` scopes its corpus and queries per session so the lane packs nonzero survivors at budget 1500 and fails `LaneFireProbe.fired` when `survivors_total` is zero ([#2028](https://github.com/robotrocketscience/aelfrice/issues/2028)).

  The per-store marker check adds two `SELECT` statements to every settled store's writable open. At the repo-store layout, a settled store's writable open now issues 97 statements instead of 95: 32 `SELECT` instead of 30, a migration check of 29 instead of 27, and 91 statements that a read-only handle avoids instead of 89. Outside the repo-store layout, the open issues 96 instead of 94, and on a store with one expired lock, 105 instead of 103. The [#1984](https://github.com/robotrocketscience/aelfrice/issues/1984)/[#1961](https://github.com/robotrocketscience/aelfrice/issues/1961) delete-scrub entry, the [#1945](https://github.com/robotrocketscience/aelfrice/issues/1945) retired-lock entry, the [#1650](https://github.com/robotrocketscience/aelfrice/issues/1650) `belief_support_evidence` entry, and the [#1561](https://github.com/robotrocketscience/aelfrice/issues/1561) store-open entry keep the counts measured at those changes, and the markers that bound the total, no-repo, expired-lock, `SELECT`, migration-check, and avoidable counts to `benchmarks/store_open_cost.py` move here, re-derived.
  <!-- derived: benchmarks/store_open_cost.py#statements = 97 -->
  <!-- derived: benchmarks/store_open_cost.py#no_repo_identity_statements = 96 -->
  <!-- derived: benchmarks/store_open_cost.py#expired_lock_statements = 105 -->
  <!-- derived: benchmarks/store_open_cost.py#selects = 32 -->
  <!-- derived: benchmarks/store_open_cost.py#migration_check_statements = 29 -->
  <!-- derived: benchmarks/store_open_cost.py#avoidable_statements = 91 -->

  - On by default: yes.
  - Reached from the hook path: yes, via writable `MemoryStore` open (first-open backfill only; subsequent opens short-circuit on the `schema_meta` marker).
  - Measured on: `tests/test_temporal_spine.py`, `tests/test_temporal_spine_latency.py`, `tests/test_store_open_cost_1561.py`, `benchmarks/temporal_spine_latency.py`, `benchmarks/store_open_cost.py`, and `scripts/check_claims_ledger.py`.
  - Precision: not a labeling feature.
