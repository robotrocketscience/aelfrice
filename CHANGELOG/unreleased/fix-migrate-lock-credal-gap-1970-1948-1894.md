### Fixed

- **Serialize concurrent migrations, preserve lock provenance and user scope, prune exposure rows on hard delete, and count untested beliefs accurately in `credal_gap` ([#1970](https://github.com/robotrocketscience/aelfrice/issues/1970), [#1948](https://github.com/robotrocketscience/aelfrice/issues/1948), [#1894](https://github.com/robotrocketscience/aelfrice/issues/1894)).**

  Aelfrice `migrate --apply` serializes each belief's existence check and insert inside `BEGIN IMMEDIATE` and preserves matching `ingest_log` provenance ([#1970](https://github.com/robotrocketscience/aelfrice/issues/1970), [#1948](https://github.com/robotrocketscience/aelfrice/issues/1948)), while user-store writes record `scope = 'user'`, `aelf delete` prunes `source = 'hook'` exposure rows while keeping audit rows ([#1948](https://github.com/robotrocketscience/aelfrice/issues/1948)), and `aelf doctor graph` counts `credal_gap` from missing `feedback_history` rows instead of a fixed 3.5 mass threshold ([#1894](https://github.com/robotrocketscience/aelfrice/issues/1894)).

  - On by default: yes.
  - Reached from the hook path: no (`migrate`, `lock --user`, `delete`, and `doctor graph` CLI/store paths).
  - Measured on: `tests/test_migrate_concurrency_and_provenance_1970_1948.py`, `tests/test_auditor.py`, and `scripts/check_claims_ledger.py` on `archon-ts`.
  - Precision: not a labeling feature.
