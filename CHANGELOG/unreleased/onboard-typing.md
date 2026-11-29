### Changed

- **`/aelf:onboard` types beliefs and labels candidate pairs with the host's subagents, and the API-key classifier is removed.** `aelf onboard --check` and `aelf onboard --emit-candidates` now print the number of beliefs to label, the number of candidate pairs, and the estimated subagent calls, split into belief typing and edge labeling. `--emit-candidates` hands out work only with the new `--yes` flag, and `/aelf:onboard` shows the estimate and waits for your confirmation before it passes that flag. The emitted JSON adds `estimate` and `pairs`. A pair is two statements from the same file or commit that share a rare term; [COMMANDS.md](https://github.com/robotrocketscience/aelfrice/blob/main/docs/user/COMMANDS.md#candidate-pairs) states the rule and its caps. `--accept-classifications` reads `{"classifications": [...], "edges": [{src, dst, kind, reason}]}` and still reads the older bare array. It writes `supports` as SUPPORTS, `contradicts` as CONTRADICTS, `replaces` as SUPERSEDES, and `relates_to` as RELATES_TO with the reason as anchor text; `none` writes no edge. A re-run leaves out every sentence already typed and every pair already labeled, `none` included, and locked beliefs are never handed out. Accept refuses and counts a label with an unknown kind, a `relates_to` with no reason, a pair the session did not hand out, a second label of one kind, or a locked end, and keeps the rest of the run. The session id comes from the work handed out and the store's session count, so two runs from the same store and corpus print the same output. Onboarding marks each edge it writes in a new `edges.writer` column, and search, clustering, contradiction handling, and the confidence nudge skip marked edges, so these edges are stored but not used yet.

  Removed: `aelf onboard --llm-classify`, `--dry-run`, and `--revoke-consent`; `aelf doctor --classify-orphans`; the `[onboard-llm]` extra; and the `[onboard.llm]` table in `.aelfrice.toml`, which is now ignored. No aelfrice code reads `ANTHROPIC_API_KEY`. `aelf onboard` from a shell classifies with the regex classifier and makes no network call.

  The `onboard_pair_labels` table adds one statement to every store open. At the repo-store layout, a settled store's writable open now issues 91 statements instead of 90: 60 `CREATE ... IF NOT EXISTS` instead of 59, and a DDL battery of 62 instead of 61. Outside the repo-store layout, the open issues 90 instead of 89, and on a store with one expired lock, 99 instead of 98. A read-only open issues 6 statements instead of 5, because it checks whether `edges` has the `writer` column.
  <!-- derived: benchmarks/store_open_cost.py#statements = 91 -->
  <!-- derived: benchmarks/store_open_cost.py#creates = 60 -->
  <!-- derived: benchmarks/store_open_cost.py#ddl_statements = 62 -->
  <!-- derived: benchmarks/store_open_cost.py#no_repo_identity_statements = 90 -->
  <!-- derived: benchmarks/store_open_cost.py#expired_lock_statements = 99 -->
  <!-- derived: benchmarks/store_open_cost.py#readonly_statements = 6 -->

  - To upgrade, you don't need to do anything. The `edges.writer` column is added on the next store open. If your scripts pass `--llm-classify`, drop the flag; if they call `--emit-candidates`, add `--yes`.
  - On by default: yes, for `/aelf:onboard`.
  - Reached from the hook path: no. Only `aelf onboard` and `/aelf:onboard` run it.
