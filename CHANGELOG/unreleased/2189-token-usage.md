### Fixed

- **Reduce repeated Antigravity context injection ([#2189](https://github.com/robotrocketscience/aelfrice/issues/2189)).** Suppress repeated background invocations even when their invocation counter restarts, and skip retrieval for system envelopes regardless of case. Route hook stores and ledgers through the workspace and keep seen IDs isolated by session. Refill seen-ID gaps only with relevant, substantive matches.

  The prompt hook uses a default retrieval budget of 1,500 tokens.

  - On by default: yes.
  - Reached from the hook path: yes (Antigravity lifecycle and prompt retrieval).
  - Measured on: isolated workspace stores and replayed hook payloads.
  - Precision: deterministic routing, filtering, and token budgeting.
