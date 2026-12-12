### Fixed

- **Wire live post-compact `<working-state>` projection, full-OR L1 floor rescoring for >3-token queries, and path-specific `belief_cost_fn` accounting ([#1889](https://github.com/robotrocketscience/aelfrice/issues/1889), [#1890](https://github.com/robotrocketscience/aelfrice/issues/1890), [#1547](https://github.com/robotrocketscience/aelfrice/issues/1547)).**

  The context rebuilder now receives `project_working_state(cwd, recent)` on both `SessionStart` (`source == "compact"`, behind trigger-mode gating) and `aelf rebuild` and records `working_state_built` in `rebuild_log` ([#1889](https://github.com/robotrocketscience/aelfrice/issues/1889)), rescores L1 candidates missed by the rarest-3 FTS5 lookup via `MemoryStore.score_beliefs_fts5_for_ids` while leaving off-FTS5 candidates at unit BM25 ([#1890](https://github.com/robotrocketscience/aelfrice/issues/1890)), and aligns `belief_cost_fn` across `context_rebuilder.rebuild_v14` (including `session_scoped="true"`), `wonder.dispatch.analyze_gaps` (`_belief_summary_cost`), and `hook_agent_context.agent_context_belief_cost` with each path's emitted tokens ([#1547](https://github.com/robotrocketscience/aelfrice/issues/1547)).

  - On by default: yes.
  - Reached from the hook path: yes (`aelfrice.hook.session_start`, `aelfrice.context_rebuilder.rebuild_v14`, and `aelfrice.hook_agent_context`).
  - Measured on: `tests/test_relevance_floor.py` and `tests/test_rebuilder_working_state_and_cost_1889_1547.py`.
  - Precision: not a labeling feature.
