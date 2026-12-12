### Fixed

- **Wire HRR structural index persistence into production retrieval and status probes ([#1893](https://github.com/robotrocketscience/aelfrice/issues/1893)).**

  Aelfrice retrieval wires a store-scoped `HRRStructIndexCache` through `make_hrr_struct_cache` on non-`:memory:` stores so `aelf search`, the `UserPromptSubmit` hook, `retrieve()`, and `retrieve_v2()` persist and warm-load `.hrr_struct_index/` across processes, bumps `struct_generation` only on structural belief and edge topology mutations so non-structural writes preserve the disk cache, skips persistence writes on read-only handles, and honors `[retrieval] hrr_persist` in `aelf status` and `aelf doctor` ([#1893](https://github.com/robotrocketscience/aelfrice/issues/1893)).

  - On by default: yes.
  - Reached from the hook path: yes (`retrieve()`, `retrieve_v2()`, `aelf search`, and `UserPromptSubmit` hook).
  - Measured on: `tests/test_hrr_struct_persist_wiring_1893.py`, `tests/test_hrr_struct_index.py`, `tests/test_retrieve_v2_hrr_structural.py`, and `scripts/check_claims_ledger.py` on `archon-ts`.
  - Precision: not a labeling feature.
