# 0005 — Runtime methods are deterministic

- **Status:** Accepted
- **Date:** 2026-11-21
- **Deciders:** @robotrocketscience

## Context

Retrieval feeds an agent's context on every prompt. Output that changes between runs on the same store can't be tested by exact comparison, and a user can't reproduce what the agent saw. The relatedness gate in #605 already chose deterministic methods over embeddings.

## Decision

Runtime code gives byte-identical output for the same input and the same store state. Where output depends on time, such as recency decay, the current time counts as an input.

- No vector embeddings. The runtime dependencies are `numpy`, `scipy`, and `snowballstemmer` (`pyproject.toml:45-60`).
- Learned constants come from offline fits, ship as fixed values, and change only in a release.
- Detector thresholds that decide the edge set live in a versioned manifest (`src/aelfrice/detector_thresholds.py`, `DETECTOR_THRESHOLDS_VERSION`) that pins each scalar as a literal and each collection as a digest. `tests/test_detector_thresholds_manifest_1355.py` compares each pin against the live constant (#1355).
- HRR vectors are allowed because they come from fixed seeds, not a model. `src/aelfrice/hrr_index.py:210-230` seeds `np.random.default_rng` from the store path, so the path counts as part of the store state.

## Alternatives considered

- **Embedding retrieval.** Rejected: output depends on a model and its version.
- **Constants tuned online from use, on by default.** Rejected: behavior drifts between runs of the same release, and no test can pin it.

## Consequences

- **Positive:** every runtime behavior can be tested by exact comparison.
- **Negative:** similarity is limited to lexical and structural methods.
- **Neutral:** small-model labeling happens outside the runtime path (ADR 0008), and runtime code reads the stored labels. The meta-belief layer (#756, #757, #759) breaks this rule: when its environment flags are set, it adapts the temporal half-life, the BM25F anchor weight, and the BFS depth budget from use. The half-life and depth budget learn from measured retrieval latency (`src/aelfrice/retrieval.py:5116`, `:5141`). Each flag is off by default (`src/aelfrice/retrieval.py:2060-2075`, `:2104`, `:2148`), and this ADR gives none of them a path to on by default.
