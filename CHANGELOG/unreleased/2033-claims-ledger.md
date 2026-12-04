### Internal

- **Add a mutant-verified public claims ledger and checker ([#2033](https://github.com/robotrocketscience/aelfrice/issues/2033)).** Aelfrice checks `docs/design/claims_ledger.json` via `scripts/check_claims_ledger.py` so every claim extracted from active documentation (`README.md`, `docs/user/QUICKSTART.md`, and post-ledger `docs/` or `CHANGELOG/unreleased/` files) links to an existing test and a wiring-removal mutant verified via `--verify-mutants`. Added unit tests in `tests/test_claims_ledger_2033.py`, wired `claims-ledger` into CI, and promoted IB-14 to `met` (pre-ledger docs grandfathered per ADR 0009).

  - On by default: yes (`scripts/check_claims_ledger.py` runs in the repository suite; no runtime hook change).
  - Reached from the hook path: no.
  - Measured on: all 52 tracked ledger claims (`--verify-mutants` completed in 52.6s on Archon) against `README.md`, `docs/user/QUICKSTART.md`, and `CHANGELOG/unreleased/2033-claims-ledger.md`.
  - Precision: not a labeling feature.
