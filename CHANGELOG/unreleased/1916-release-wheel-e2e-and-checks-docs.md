### CI

- **Verify the built release wheel with E2E tests in publish and sync required-check docs ([#1916](https://github.com/robotrocketscience/aelfrice/issues/1916)).**

  `.github/workflows/publish.yml` now creates a fresh Python 3.13 virtual environment after `uv build`, installs the built wheel from `dist/*.whl`, and runs `tests/e2e/` with `AELFRICE_E2E_BIN` pointing at that installed binary before provenance attestation and PyPI upload, while `docs/concepts/RELEASING.md` and `CONTRIBUTING.md` now match the nine required status checks enforced on `main` ([#1916](https://github.com/robotrocketscience/aelfrice/issues/1916)).

  - On by default: yes (runs on every `vX.Y.Z` release tag in `.github/workflows/publish.yml`).
  - Reached from the hook path: no (release workflow and contributor/release documentation only).
  - Measured on: `tests/test_release_preflight.py`, workflow supply-chain/timeout/path-filter suites, `scripts/check_claims_ledger.py`, and wheel-installed `tests/e2e/` verification on `archon-ts`.
  - Precision: not a labeling feature.
