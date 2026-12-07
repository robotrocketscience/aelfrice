### Internal

- **Harden the public claims ledger checker and require `claims-ledger` on `main`.** Updated `scripts/check_claims_ledger.py` so the checker runs mutants for deleted `CHANGELOG/unreleased/*.md` claims under `--verify-mutants` unless `retired` is true. The checker also adds 24 behavioral promise verbs (`guarantees`, `ensures`, `preserves`, `maintains`, `avoids`, `denies`, `refuses`, `allows`, `permits`, `rejects`, `protects`, `excludes`, `includes`, `computes`, `rebuilds`, `recounts`, `bounds`, `omits`, `matches`, `replays`, `imports`, `exports`, `purges`, `recovers`) to `_VERB` so it extracts uncovered promise claims. Added `"claims-ledger"` to `DESIRED_REQUIRED_CHECKS` in `scripts/sync-repo-settings.sh` and tightened `IB-14` in `docs/design/intended_behavior.md` to name the checked in-repo public docs (`README.md`, `docs/user`, `docs/concepts`, `CHANGELOG/unreleased`).

  - On by default: yes (`scripts/check_claims_ledger.py` runs in CI and `claims-ledger` is listed in `DESIRED_REQUIRED_CHECKS`; no runtime hook change).
  - Reached from the hook path: no.
  - Measured on: structural check across all repository claims (`check_claims_ledger.py --root .`) plus new regression tests in `tests/test_claims_ledger_2033.py`.
  - Precision: not a labeling feature.
