# Configuration: `.aelfrice.toml`

Most users never need this file. The defaults are tuned, and `uv tool install aelfrice && aelf onboard .` gives you correct behavior without it.

This document is the reference for power users. Reach for it when your project has a documentation idiom, or a naming convention, that the default filter handles incorrectly.

## What it does

`.aelfrice.toml` is a single optional TOML file at the root of your project, or in any ancestor directory. It opens up the power-user surfaces below.

- `[noise]` — the belief filter that runs on `scan_repo` (`aelf onboard <path>` without `--emit-candidates`). Paragraphs shorter than `_MIN_PARAGRAPH_CHARS` (24 characters) are dropped during paragraph splitting before `[noise]` runs. The `/aelf:onboard` handshake (`aelf onboard --emit-candidates`, calling `start_onboard_session`) and `--check` skip `[noise]`.
- `[retrieval]` (v1.3+) — the tier toggles and ranking controls that apply at retrieval time:
  - `entity_index_enabled` — the L2.5 tier.
  - `bfs_enabled` — the L3 tier, gated by `expansion_gate_enabled` (default on), which skips BFS on broad prompts unless bypassed via `expansion_gate_enabled = false`, `AELFRICE_NO_EXPANSION_GATE=1`, or `AELFRICE_FORCE_EXPANSION=1`.
  - `posterior_weight` — partial Bayesian-weighted L1 ranking. On a real store this ranks by belief type and source rather than by observed confidence; see [`posterior_weight`](#posterior_weight).
  - `posterior_decay_half_life_days` — opt-in read-time Jeffreys `(0.5, 0.5)` exponential posterior decay half-life in days for unlocked L1 beliefs (default `0.0` off; set `30.0` to enable; [#1942](https://github.com/robotrocketscience/aelfrice/issues/1942)).
  - `l1_limit` and `token_budget` — the #1045 keys for wide retrieval. `l1_limit` caps the Best Matching 25 (BM25) candidate set, and `token_budget` caps the tokens. The defaults are 50 and 2400. Raise both together for multi-hop recall. **`token_budget` reaches only a caller that passes no budget of its own.** The resolver's precedence is environment variable, then explicit argument, then TOML, then the default, so any caller that passes a budget explicitly shadows this key. Two shipped callers that do: the `UserPromptSubmit` hook, which passes `DEFAULT_HOOK_TOKEN_BUDGET = 1500` and caps the assembled `<aelfrice-memory>` envelope at `HOOK_BLOCK_TOKEN_CEILING = 6000` (overridable via `AELFRICE_HOOK_BLOCK_CEILING`, with `0` disabling trimming; overall hook stdout is also bounded at `HOOK_PAYLOAD_CHAR_LIMIT = 9500` characters), and `aelf search`, whose `--budget` has a default of 2400 and is therefore always passed. To move the hook's retrieval budget, set `AELFRICE_RETRIEVAL_TOKEN_BUDGET`, which outranks the explicit argument. The `SessionStart` hook passes no retrieval budget since [#1546](https://github.com/robotrocketscience/aelfrice/issues/1546), so this key does reach it — and changes nothing on non-compact starts, because that block is all locks and locks are never trimmed (on compaction, `source == "compact"` also appends `<core>` beliefs capped by `AELFRICE_SESSION_START_CORE_BUDGET`, default `1500`). Note that [#1526](https://github.com/robotrocketscience/aelfrice/issues/1526) did not change this number but did change what it buys: a belief now costs the whole rendered line rather than its content, so a value you wrote before that change admits fewer beliefs than it used to.
  - `use_bm25f_anchors` — the BM25F path with incoming-edge anchor text, since v1.7.
  - `bm25_k3` — query-term-frequency saturation for BM25F (default `0.0`; `AELFRICE_BM25_K3` overrides). At `0.0`, repeated terms in the query get weight `1.0`.
  - `bm25f_per_field` and `bm25_b_anchor` — the #1180 two-field BM25F scorer. It normalizes the content and the anchor text separately instead of concatenating them. The default is off, pending its bench.
  - `use_heat_kernel` — the authority-scoring lane. The default is **off** again since #1162: the lane needs an eigenbasis, no production caller builds one, and a default-on flag therefore advertised a lane that can't fire. `LaneTelemetry.heat_used` now reports at runtime whether the lane fired.
  - `use_hrr_structural` — the structural-query lane that uses a holographic reduced representation (HRR). The default is on since v2.1, and the #1107 Phase-5 cutover put the lane on the production `retrieve()` path. The lane is marker-routed, so on a query without a marker it falls through and does nothing.
  - `use_hrr_expand` — additive single-hop HRR vocabulary-bridge expansion after L1 (default `false`, #981). `retrieve()` passes `use_hrr_expand=False` above the TOML tier, so the TOML key reaches `retrieve_v2()` directly while the hook and CLI `retrieve()` path honors only `AELFRICE_HRR_EXPAND=1`.
  - `hrr_persist` — on-disk persistence of the HRR structural index (default `true`, #698, wired into production retrieval in #1893). On-disk stores write `<store_dir>/.hrr_struct_index/struct.npy` and `meta.npz` on the first structural query (or `use_hrr_expand` query) and warm-load via `mmap_mode='r'` in subsequent processes. Non-structural mutations (`bump_posterior`, `clear_lock`, `soft_delete_belief`, etc.) preserve the persisted index; structural mutations (`insert_belief`, `delete_belief`, `insert_edge`, `delete_edge`, etc.) bump `struct_generation` and invalidate it. `aelf status` and `aelf doctor` honor `AELFRICE_HRR_PERSIST`, `[retrieval] hrr_persist`, and ephemeral-path checks.
  - `use_type_aware_compression` — per-belief retention-class compression into `RetrievalResult.compressed_beliefs` (default `true` since #769). Nothing outside `retrieval.py` reads `compressed_beliefs` (the hooks supply `belief_cost_fn`, and `context_rebuilder` renders full content). Prompt-hook shortening uses `[user_prompt_submit_hook] kind_compression` instead.
  - `use_intentional_clustering` — co-location of related beliefs. The default is on since v3.0, and the #1107 Phase-4 cutover put the lane on the production `retrieve()` path.
  - `use_max_coverage_pack` — budgeted max-coverage L1 pack selector (default `false`; `AELFRICE_MAX_COVERAGE_PACK` overrides). Takes precedence over `use_intentional_clustering` when enabled.
  - `expansion_gate_enabled` — adaptive BFS expansion gate (default `true`, #741). Short-circuits BFS (`bfs_enabled`) on broad queries (over 80 tokens, no structural markers, or question-form prefix) while keeping L0, L1, and L2.5 on. `AELFRICE_FORCE_EXPANSION=1` and `AELFRICE_NO_EXPANSION_GATE=1` bypass the gate.
  - `temporal_half_life_seconds` — temporal-decay half-life in seconds (default `604800.0`, 7 days; `AELFRICE_TEMPORAL_HALF_LIFE_SECONDS` overrides).
  - `use_gamma_posterior_temperature` — the default is off (`AELFRICE_USE_GAMMA_POSTERIOR_TEMPERATURE` overrides).
  - `use_zeta_posterior_rerank` — the default is off (`AELFRICE_USE_ZETA_POSTERIOR_RERANK` overrides). This flag is mutually exclusive with the γ flag, and `retrieve()` raises `ValueError` when you turn both on.
  - `use_temporal_spine` and `temporal_spine_budget` — the #1064 lane for chronological adjacency. The defaults are **on** and 32 since v4.0, and the #1107 cutover put the lane on the production `retrieve()` path. The lane works together with `[ingest] write_temporal_spine`.
  - `use_entity_persist_demote` — the #1096 rerank modifier for entity-persistence demotion in L1, also called the organic sink. The default is **on** since v4.0, and the #1107 cutover put the lane on the production `retrieve()` path.
  - `use_origin_tiebreak` — the #1089 tie-break on origin priority inside one tier. The default is off. **This key has no TOML tier, and the kwarg tier is unreachable from `retrieve()`. The environment variable does reach it.** See its section below.
  - `use_supersession_demote`, `supersession_treatment`, and `supersession_demote_factor` — the #1187 supersession lane. The lane demotes or excludes the beliefs that a `SUPERSEDES` edge retires. The defaults are off, `demote`, and 0.5, pending the three-arm bench.
  - `user_lock_share` — fraction of the prompt hook's output room and retrieval token budget user-scope locks may claim (default `0.35`, #1944; `AELFRICE_USER_LOCK_SHARE` overrides).

  aelfrice also recognizes two placeholder flags: `use_signed_laplacian` and `use_posterior_ranking`. Setting either one to `true` prints a one-shot notice to stderr (not a Python deprecation warning), and neither lane has shipped yet.
- `[rebuilder]` (v1.4+) — the context rebuilder's keys: `turn_window_n` (default 50), `token_budget` (default 4000, in 4-character estimated tokens, i.e. 16,000 characters), `trigger_mode` (`manual`|`threshold`|`dynamic`, default `threshold`), `threshold_fraction` (default 0.6 — parsed and validated for tuning reference only; no code reads it because the host's own `PreCompact` firing is the gate), and `query_strategy` (v1.7+, default `legacy-bm25`). `stack-r1-r3` was the `query_strategy` default from v3.0 until #1501. `[rebuild_floor]` (v1.7+) sets the token-budget floors for the session-scoped belief lane and the L1 belief lane, through the keys `[rebuild_floor] session` and `[rebuild_floor] l1`. Note that the `aelf rebuild` CLI command reads `turn_window_n` and `token_budget` from `[rebuilder]` but calls `rebuild_v14()` without `query_strategy` or `[rebuild_floor]`, so those keys affect hook rebuilds (`PreCompact`, `SessionStart` `source == "compact"`, and cadence checkpoints) and not `aelf rebuild`. `[rebuild_log]` holds `enabled` (default `true`; `AELFRICE_REBUILD_LOG=0` disables per-turn `rebuild_logs/` writes).
- `[onboard.llm]` is no longer read. It gated the API-key onboard classifier, which is removed; a file that still has the table works, and the table does nothing.
- `[cadence]`, `[implicit_feedback]`, `[dedup]`, and `[hook_audit]` — four more recognized tables. They hold the `Stop`-hook checkpoint cadence, the deferred feedback for retrieval exposure, near-duplicate thresholds, and the per-turn hook audit log. The checkpoint cadence periodically fires the context rebuilder and is off by default. Their module docstrings (`src/aelfrice/cadence.py`, `src/aelfrice/deferred_feedback.py`, `src/aelfrice/dedup.py`, `src/aelfrice/hook_audit.py`) and the sections below document them.
- `[feedback]` (v3.0+) — the feedback-lane keys. `sentiment_from_prose` (default `true` since #1647) connects the sentiment-feedback detector to `UserPromptSubmit` (#606); with it on, praise raises confidence. `sentiment_negative` (default `false`) lets complaints lower it too. `sentiment_spread` (default `false`) shares the same 1-unit sentiment signal across direct 1-hop outbound neighbors. `restatement_boost` (default `false`) raises confidence once per new session when you restate an existing memory.
- `[belief_categories]` (v4.x+) — the belief categories that a keyword triggers. `enabled` (default `false`) connects the category-injection lane to `UserPromptSubmit` (#1126). Manage the categories with `aelf category`.
- `AELFRICE_TURN_DIFFERENTIAL` (v4.x+, #1382) — an environment variable with no TOML key. **The default is off.** To turn it on, export `AELFRICE_TURN_DIFFERENTIAL=1`. Once it is on, and once a belief has gone into this session's context **verbatim**, a later turn writes a one-line `seen <id>: "<topic>"` reference in the locks manifest instead of repeating the block. The text is already above in the same window, so the reference points at it.

  Each SessionStart opens a new epoch and clears the record, because a new context window, or a compacted one, no longer holds the earlier text. The PreCompact hook also opens a new epoch, **but that hook is opt-in** (`aelf setup --rebuilder`) and a default install doesn't have it, so on a default install SessionStart is the only reset. A boundary that carries no session identifier deletes the record instead, because aelfrice cannot resolve which epoch it belongs to.

  Two configurations remove that last reset, and you must not turn this feature on under either one: `aelf setup --no-session-start`, and a host that compacts the context without starting a new session. In both cases the record survives, and a belief in it stays a one-line reference for the rest of the session.

  **The default is off for two reasons, and both are measurements.**

  First, the feature can make the block **larger**. A `seen` entry opens the `<aelfrice-locks-manifest>` wrapper on a block that had none, and that wrapper costs approximately 237 characters, once per block. A block with one belief therefore has to hold more than approximately 310 characters of content before the change saves anything, and the recorded content distribution has a median of 86 characters. A small block of short beliefs grows; a large block, or a block of long beliefs, shrinks a lot.

  Second, the earlier argument for defaulting to on was that the mechanism can only add text, never hide it. That argument was wrong: the epoch didn't reset when SessionStart wrote an empty block, so a belief could stay a one-line reference for the rest of a session. The fault is fixed, but the argument that supported the default went with it.

- `AELFRICE_WONDER_AUTOGC` (#980, default-on since #1658) — an environment variable with no TOML key. **The default is on.** Once per session, the SessionStart hook soft-deletes stale phantoms: speculative beliefs at least 14 days old that nothing has endorsed. It keeps a phantom that evidence promotion (#1650) could promote and that you have supported in a way promotion counts, such as a complete restatement you typed in another session. A phantom with a `CONTRADICTS` edge, which promotion never promotes, is collected after its TTL whatever support it has. A question can be kept by a corroboration you spoke on it, but typing the question again doesn't count as a restatement, so a question you only restate is collected after its TTL. GC never collects a phantom you locked. To turn it off, export `AELFRICE_WONDER_AUTOGC=0` (`false`, `no`, and `off` work too); any other value, or none, leaves it on. `AELFRICE_WONDER_AUTOGC_TTL_DAYS=<days>` changes the age threshold (default 14, minimum 1). A sweep that deletes anything writes a `wonder.gc` row to the feed log and a one-line notice to stderr. Each phantom it retires also gets one `feedback_history` row of valence 0 under `wonder_gc:retire` (#2019), which the `aelf status` feedback count includes. To bring a phantom back, run `aelf restore <id>`.
- `[memory_block]` (v4.x+, #1359) — the switch that turns off the injected `<aelfrice-memory>` block. The key is `enabled` (default `true`). To stop `UserPromptSubmit` writing the block into your prompt, set the key to `false` or export `AELFRICE_MEMORY_BLOCK=0`. The environment variable overrides the TOML key in both directions, so `AELFRICE_MEMORY_BLOCK=1` re-enables the block for a project that disabled it. The switch stops the whole `<aelfrice-memory>` envelope, and two sub-blocks stop with it:
  - the session-start sub-block of the first prompt (`<locked>`, `<core>`, `<recent-work>` — #578);
  - the `<cadence-resume>` "pick up where you left off" block (#871).

  aelfrice writes the in-session `<cadence-checkpoint>` block (#870) outside the envelope, so the switch does **not** suppress it. The session ring's `next_fire_idx` counter also advances on a suppressed fire, and that advance is what keeps the checkpoint block alive under the `p1_every_k_turns` and `p3_velocity` policies: each policy's firing predicate reads that counter, the counter counts *fires*, and a suppressed fire is still a fire. aelfrice withholds only the per-fire list of injected ids in the ring.

  These parts keep running:
  - retrieval;
  - the correction lane and the relevance lane;
  - `hook_audit.jsonl`. It still records what retrieval returned, with `tokens: 0`, because aelfrice injected nothing.
  - the UserPromptSubmit (UPS) hook's telemetry JSONL. It still gets one row per fire, with `n_returned` / `n_l0` / `n_l1` intact and `total_chars: 0`. There is no `suppressed` field, so read the two values together.
  - the per-turn `rebuild_logs/<session-id>.jsonl` row, which records what retrieval scored on the fire. Don't confuse this row with the `aelf rebuild` CLI command listed below.
  - `session_injected_ids.json` and its `.session-ring.lock`. aelfrice creates both files even on a suppressed fire, carrying `ring: []` and a live `next_fire_idx`.
  - `aelf rebuild`;
  - the SessionStart `<aelfrice-baseline>` block.

  Two other notes sit outside the envelope, like `<cadence-checkpoint>`, so the switch does **not** suppress them either: `<aelfrice-phantom-opportunity>` (#980) and `<aelfrice-phantom-promotion-opportunity>` (#1132 Q2). Both are default-off, and they reach your prompt only when you opt in with `[phantom_generation] enabled = true` / `[phantom_promotion] enabled = true`, or with their `AELFRICE_PHANTOM_GENERATION` / `AELFRICE_PHANTOM_PROMOTION` environment variables.

  A suppressed fire deliberately records no evidence of exposure, because the model never saw those beliefs. It writes none of these records:
  - an `injection_events` row;
  - a `belief_touches` row (when `[hot_path] record_touches` is enabled);
  - a ring entry for an injected id;
  - an `exploration_events` row. aelfrice skips the #1279 slot outright, including its counter, rather than drawing a belief into a pack that nobody reads.
  - a `feedback_history` row with `source='hook'`.

  The last record matters most. `store.exploration_pool` (#1176) reads that exposure record to find the beliefs aelfrice has *never shown*, so a write on a suppressed fire would drop a belief out of that pool permanently, without aelfrice ever having shown it.

  **This switch does not reach two records of retrieval exposure, and both exclusions are deliberate.** Under the opt-in key `[implicit_feedback] enqueue_on_retrieve = true`, `retrieve()` still enqueues one `deferred_feedback_queue` row per hit, because that write sits inside retrieval and retrieval keeps running. The row is inert today, since `sweep_deferred_feedback` has been audit-only and writes nothing since #1162, but it is still a record that retrieval returned a belief. The PreToolUse hook's agent-context lane also writes its own `source='hook'` rows for the locks that *it* injects; that lane emits a separate envelope, which this switch does not control.

  **The `source='hook'` row and the belief's `last_retrieved_at` stamp share one transaction, and aelfrice suppresses them together. With the block off permanently, `aelf stale --cold-for` and every other consumer of recency therefore read those beliefs as never retrieved.** That is the intended trade: splitting the pair would make the store assert an exposure that it also denies. The consequence is that `--cold-for` measures "cold since you turned the block off", not "cold".

  `aelf review` is the consumer of recency that proposes a *destructive* action. `store.list_review_candidates` orders `last_retrieved_at` NULLS FIRST, so a belief with a suppressed stamp sorts to the top of the weekly keep/remove/lock checkpoint. `review._cold_days` finds both `last_retrieved_at` and `last_confirmed_at` NULL, falls back to the age since creation, and prints the belief at its maximum coldness.

  A 70-day-old belief that retrieval returned yesterday under a suppressed block reads `70d cold`, not `1d cold`. With the block off permanently, the checkpoint therefore opens with exactly the beliefs that retrieval still finds, and the remove box is one keystroke away. Confirm each entry before you tick it, or leave the block on.

  Flipping the switch *in the middle of a session* has one more consequence. `is_session_first_prompt` runs before aelfrice resolves the switch, so a suppressed fire consumes the session's first-prompt slot. That is deliberate, because `aelf scope-out` resolves against the `session_id` key of the same file. Flipping back to on part-way through a session therefore does not restore the #578 session-start sub-block for that session; start a new session to get it.
- `[core_gate]` (#1638) — how the core admission gate labels the session's new core candidates. `background` (default `true`, #1741) labels them in a detached run of your `claude` CLI on its smallest model, with nothing added to your conversation; set it to `false`, or export `AELFRICE_CORE_GATE_BACKGROUND=0`, to turn it off. `max_session_usd` (default `0.50`), `max_daily_usd` (default `2.00`), `max_session_runs` (default `10`), and `max_daily_runs` (default `50`) cap background labeling spend and runs per session and per UTC day from `core_gate_background.jsonl` (#1912). `session_end` (default `false`, #1740) lets the Stop hook ask the agent to label the session's new core candidates once they're ingested, at most once per transcript ingest. Each batch adds a turn to your conversation. To turn the batch on, set it to `true` or export `AELFRICE_CORE_GATE_SESSION_END=1`. See [`[core_gate]`](#core_gate-1638) below.
- `[store]` (#1796): the store for the folder that holds the file. `path` names a directory or `git:<name>`. Without it, every folder in a git repository shares the repository's store. See [`[store]`](#store-1796) below.
- `[user_prompt_submit_hook]` (v3.0+) — the UPS hook's keys. `collapse_duplicate_hashes` (default `false`) collapses exact duplicate belief contents before formatting. `prompt_shape_gate_enabled` (default `true`) controls the short-circuits for a trivial prompt and for a system envelope, which run before BM25 retrieval (#674). `conversation_aware_query_enabled` (default `true`, v3.x #909) folds a small window of recent dialog turns into the retrieval query, so a follow-up that uses a paraphrase, a pronoun, or a numeric reference still surfaces the thread that carries the answer. Two keys tune this behavior: `conversation_aware_turn_window` (default `4`) and `conversation_aware_prompt_weight` (integer `1`–`8`, default `3`). At the shipped `bm25_k3 = 0.0`, L1 BM25F ignores query term repetition (raising `bm25_k3` or `AELFRICE_BM25_K3` activates L1 TF weighting), **but** on the hook path `conversation_aware_prompt_weight` still changes the retrieved set by changing how many slots of L2.5's 16-entity cap (`DEFAULT_QUERY_ENTITY_CAP = 16`, extracted without deduplication in pattern-bank order) are filled by repeated prompt entities before recent-turn and lower-priority entities are reached (and when `bfs_enabled = true`, by pushing token count past the 80-token expansion gate). `kind_compression` (default `true`, #2038) keeps decisions, preferences, and corrections whole (up to the 1,200-char unlocked belief cap; user locks are uncapped) while shrinking looser kinds (`factual`, `speculative`) to their first sentence and belief ID so more memories fit within the hook's 1,500-token pack limit (`DEFAULT_HOOK_TOKEN_BUDGET`).

This file doesn't affect locks, apart from `[store]` choosing the store they live in, and it doesn't configure the mathematics of the Bayesian update. It DOES configure hook behavior, through `[user_prompt_submit_hook]`, `[feedback]`, `[cadence]`, `[hook_audit]`, and `[core_gate]`.

`scan_repo` walks up from the scan root looking for `.aelfrice.toml`, and the first file it finds is the one that applies. Every other reader — the hooks, retrieval, the noise filter, and `aelf onboard` — uses the same walk.

**The walk stops at the project (#1582).** Going up from the starting directory, aelfrice stops at the first of these:

1. Your home directory. Aelfrice stops before it looks there, so `~/.aelfrice.toml` is never read.
2. A directory that holds `.aelfrice.toml`. That file is the one that applies.
3. A directory that holds `.git`, which is the root of your git work tree. Configuration at the work-tree root counts, because rule 2 is checked first; configuration above the work-tree root doesn't. `.git` is a file rather than a directory in a linked work tree and in a submodule, and both count as roots. So a submodule or a linked work tree nested inside a larger repository stops at its own root and doesn't inherit the outer repository's `.aelfrice.toml`. Give it its own file.
4. The filesystem root.

Rule 1 bounds the directories above your starting point, not the machine. It fires when your home directory is one of them, which is the case for every project you keep under your home directory. If you start somewhere outside your home directory — `/opt/eng/proj/sub`, say — your home directory is never on the way up, rule 1 can't fire, and outside a git work tree rule 4 is the only remaining stop. The walk then crosses every intermediate directory to the filesystem root, so it can read a `.aelfrice.toml` that sits above the level your home directory is at. It still never reads your own `~/.aelfrice.toml`. `AELFRICE_DB` doesn't move the walk either — it names the store to open, not the project the configuration belongs to.

There is no global configuration and no per-user configuration: every file aelfrice reads is an ancestor of the directory you're working in, and never your own `~/.aelfrice.toml`. If you keep one today, aelfrice no longer reads it. Copy the keys you want into the `.aelfrice.toml` at the root of each project. For most keys that's the only remedy, because only some keys have a matching `AELFRICE_*` environment variable. The `[retrieval]`, `[cadence]`, and `[implicit_feedback]` keys have one, and it outranks the file. `[noise]`, `[dedup]`, and `[rebuilder]` read no environment variable at all, and `[hook_audit]`, `[relationship_detector]`, and `[user_prompt_submit_hook]` have only on/off switches — `AELFRICE_HOOK_AUDIT`, `AELFRICE_AUTO_RELATIONSHIPS`, and `AELFRICE_SKIP_SEEN_BELIEFS` — which can't carry `max_bytes`, a budget, or a threshold. Before this change, a project checked out under your home directory inherited your home-level settings and the same project checked out under `/tmp` didn't, so two copies of one repository resolved different configuration and neither file recorded why.

**Aelfrice flags an ignored `~/.aelfrice.toml` (#1652).** If `~/.aelfrice.toml` exists and the project you're working in has no `.aelfrice.toml` of its own, the SessionStart hook adds one line to the agent's context when a session starts, naming the file and the fix, so the agent can tell you. It doesn't repeat after a compaction. Run `aelf doctor` to see it yourself: doctor shows the same thing as a warning, and the warning doesn't change its exit code. Once the project has its own file, both go quiet.

**A linked work tree reads only its own root.** A work tree you create with `git worktree add` has a `.git` file at its root, so rule 3 stops the walk there. It doesn't read the main checkout's `.aelfrice.toml`, even when the work tree sits inside the main checkout. To give a work tree the same settings, put a `.aelfrice.toml` at its root: copy the main checkout's file or link to it.

If the file doesn't exist, the noise filter uses the defaults, which is the recommended state.

## Schema

```toml
# .aelfrice.toml
[noise]
# Turn off any of: headings | checklists | fragments | license
disable = []

# Drop paragraphs with fewer than this many whitespace tokens.
# Default 4. Set to 0 to disable the fragment check entirely.
min_words = 4

# Drop paragraphs containing any of these whole words.
# Word-bounded, case-insensitive. "jso" does NOT match "json".
exclude_words = []

# Drop paragraphs containing any of these substrings.
# Literal substring match, case-insensitive.
exclude_phrases = []

[retrieval]
# v1.3+. Default-on at v1.3.0. Enables the L2.5 entity-index tier
# between L0 locked beliefs and L1 FTS5 BM25. Set to false to
# disable (alongside the AELFRICE_ENTITY_INDEX=0 env-var off-switch).
entity_index_enabled = true

# v1.3+. Default-OFF at v1.3.0. Enables the L3 BFS multi-hop graph
# traversal layered on top of L0+L2.5+L1. Set to true to opt in
# (alongside the AELFRICE_BFS=1 env-var on-switch). Bounded by
# max_depth=2, nodes_per_hop=16, total_budget_nodes=32, and a
# 0.10 path-score floor; shares the unified token budget.
bfs_enabled = false

# v1.3+. Default 0.5. Posterior-weighted ranking on the L1 BM25
# tier: score = log(-bm25) + posterior_weight * log(posterior_mean).
# Set to 0.0 to reproduce v1.0.x BM25-only ordering byte-for-byte.
# AELFRICE_POSTERIOR_WEIGHT env var overrides; explicit kwargs on
# retrieve() / retrieve_v2() override TOML in turn. Locked beliefs
# (L0) bypass scoring entirely.
# Note: on a real store the posterior is usually still the prior the
# ingest classifier assigned, so raising this makes ranking more
# type-aware rather than more confidence-aware. It also responds as a
# staircase, not a dial. Read the posterior_weight section first.
posterior_weight = 0.5

# #1045. Wide-retrieval knobs — the multi-hop RECALL lever. `l1_limit`
# is the BM25 candidate cap (default 50); `token_budget` is the retrieval
# token budget (default 2400). Raising l1_limit recovers multi-session /
# temporal answers a 50-candidate slice misses (LongMemEval-S 58.8% ->
# 68.6% at l1_limit=200 / token_budget=8000), but ONLY when the budget is
# raised too — candidates cap at l1_limit BEFORE the budget trim, so
# budget alone is inert. Both default to the latency-sensitive hot-path
# values; raising them widens retrieval (more recall, more tokens, more
# latency), best for retrieval-heavy / large-context callers rather than
# the per-prompt injection hook. AELFRICE_L1_LIMIT and
# AELFRICE_RETRIEVAL_TOKEN_BUDGET env vars override; explicit kwargs on
# retrieve() / retrieve_v2() override TOML in turn.
#
# #1526: an explicit kwarg outranks TOML, so this key reaches only a
# caller that passes no budget of its own. The UserPromptSubmit hook
# passes `DEFAULT_HOOK_TOKEN_BUDGET = 1500` (and caps the assembled block
# at `HOOK_BLOCK_TOKEN_CEILING = 6000` / `AELFRICE_HOOK_BLOCK_CEILING`,
# inside the 9,500-char `HOOK_PAYLOAD_CHAR_LIMIT`) and `aelf search`
# passes `--budget` (default 2400), so neither is moved by this key; use
# AELFRICE_RETRIEVAL_TOKEN_BUDGET for those. The SessionStart hook passes
# none since #1546, so the key reaches that lane -- and cannot change it,
# because the block is all locks and locks are never trimmed. #1526 also
# changed what a token buys here -- a belief costs its whole rendered line
# now -- without changing this number.
#
# Measured characterization (LongMemEval oracle, 364 questions across dev
# + held-out confirmation; per-turn gold labels; deterministic reruns):
#   - The knobs are a PAIR. l1_limit=200 + token_budget=8000 lifts
#     whole-set recall by +8.6pp (dev) / +9.5pp (held-out) over the
#     defaults. l1_limit alone at the default budget is nearly inert
#     (~+1pp): the extra candidates are trimmed before they can matter.
#   - Recovery plateaus at l1_limit=200; 400 adds ~nothing for 40% more
#     packed tokens.
#   - Top-rank ordering is UNAFFECTED (MRR / recall@1 identical to three
#     decimals in every measured cell): widening only adds beliefs deep
#     in the packed set. Consumers that read the whole retrieval block
#     benefit; consumers that act on the top few results will see no
#     change.
#   - Cost at 200/8000: ~4-5.7x injected tokens vs defaults. This is why
#     the defaults stay put and wide retrieval is opt-in.
l1_limit = 50
token_budget = 2400

# v1.7+. Default `true` since v1.7.0 (#154 bench gate). Enables the
# BM25F sparse-matvec L1 path that augments belief content with
# incoming-edge anchor text (#142) under Porter-stemmed FTS5 indexing.
# Set to false to fall back to the v1.5/v1.6 FTS5-BM25 path.
# AELFRICE_BM25F=0 env var overrides.
use_bm25f_anchors = true

# #1166. Default `0.0`. BM25F query-term-frequency saturation constant
# `(k3 + 1) * qf / (k3 + qf)`. At 0.0, repeated query terms get weight 1.0.
# AELFRICE_BM25_K3 env var overrides.
bm25_k3 = 0.0

# #1180. Default `false`. Scores content and anchor text as two BM25F
# fields, each normalised by its own length and `avgdl`, instead of
# concatenating the anchor text into the belief's document. With it
# off, a belief's own content terms are length-penalised in proportion
# to how much text its citers wrote: on a synthetic corpus where the
# anchor text never mentions the query term, the cited belief scores
# 0.27x an otherwise identical uncited one. With it on, that case is
# exactly 1.00x, and anchor text only ever helps.
#
# Off by default because it replaces the scoring functional form
# rather than re-parameterising it — no constants make on and off
# agree once an anchor stream exists, so the flip is bench-gated.
# `anchor_weight` becomes a field weight rather than a replication
# count; its shipped value of 3 was tuned as the latter.
# AELFRICE_BM25F_PER_FIELD=1 env var overrides.
bm25f_per_field = false

# #1180. Default `0.75` (the content stream's `b`). Length-
# normalisation strength for the anchor field; consulted only when
# `bm25f_per_field` is on. `0.0` disables anchor length normalisation
# so the contribution tracks raw citation volume rather than term
# density — exposed for ablation, not recommended.
# AELFRICE_BM25_B_ANCHOR env var overrides.
bm25_b_anchor = 0.75

# Default `false` again since #1162. #154 flipped it on after the
# #437 gate cleared at 11/11, but the heat-kernel lane (#150) also
# needs a built eigenbasis and nothing in the shipped pipeline
# constructs one — so the flag advertised a lane that could not
# fire. Setting it `true` is still the opt-in, and still requires
# passing an `eigenbasis_cache` for anything to happen.
# AELFRICE_HEAT_KERNEL=1 env var overrides.
use_heat_kernel = false

# Default `true` since the #154 composition tracker flipped the
# default after the #437 reproducibility-harness gate cleared at
# 11/11. Enables the HRR structural-query lane (#152). Set to
# `false` for parity with the pre-flip ranking.
# AELFRICE_HRR_STRUCTURAL=0 env var overrides.
use_hrr_structural = true

# v3.0+ (#698, wired into production retrieval in #1893). Persists the HRR
# structural index to `<store_dir>/.hrr_struct_index/` (`struct.npy` + `meta.npz`)
# on non-ephemeral on-disk stores and warm-loads via mmap across processes.
# AELFRICE_HRR_PERSIST=0/1 overrides (also overrides ephemeral-path auto-disable
# under `/tmp/`, `/var/tmp/`, `/dev/shm/`, `/run/`).
hrr_persist = true

# v2.1+ (#434), default `true` since #769 (A2 + A4 bench gates
# cleared on the lab-side compression_a* corpora). Type-aware
# compression: populates RetrievalResult.compressed_beliefs with
# per-belief renderings keyed by retention_class (snapshot →
# headline, transient → stub, fact + locked → verbatim). Nothing outside
# `retrieval.py` reads `compressed_beliefs`; hooks supply `belief_cost_fn`,
# and `context_rebuilder` renders full belief content.
# AELFRICE_TYPE_AWARE_COMPRESSION=0 reverts.
use_type_aware_compression = true

# #741. Default `true`. Short-circuits `bfs_enabled` on broad queries
# (> 80 tokens, no structural markers, or question-form prefix).
# AELFRICE_FORCE_EXPANSION=1 and AELFRICE_NO_EXPANSION_GATE=1 override.
expansion_gate_enabled = true

# #1176 proposal 2. Default `false`. Budgeted max-coverage L1 pack
# selector; takes precedence over `use_intentional_clustering` when on.
# AELFRICE_MAX_COVERAGE_PACK=1 env var overrides.
use_max_coverage_pack = false

# #981. Default `false`. Additive single-hop HRR vocabulary-bridge
# expansion after L1. `retrieve()` passes `use_hrr_expand=False` above
# TOML, so this key reaches `retrieve_v2()` directly while the hook and
# CLI `retrieve()` path honors only `AELFRICE_HRR_EXPAND=1`.
use_hrr_expand = false

# v2.1+ (#473). Default `604800.0` (7 days in seconds). Temporal-decay
# half-life. AELFRICE_TEMPORAL_HALF_LIFE_SECONDS env var overrides.
temporal_half_life_seconds = 604800.0

# v3.x (#796 / #817). Default `false` for both; mutually exclusive.
# AELFRICE_USE_GAMMA_POSTERIOR_TEMPERATURE and
# AELFRICE_USE_ZETA_POSTERIOR_RERANK override.
use_gamma_posterior_temperature = false
use_zeta_posterior_rerank = false

# #1944. Default `0.35`. Maximum share of prompt-hook output room and
# retrieval token budget user-scope locks may claim.
# AELFRICE_USER_LOCK_SHARE env var overrides.
user_lock_share = 0.35

# v3.0+ (#436). Default `true` since the multi-store production sweep
# cleared 60/60 PASS at p99 0.328 ms (~15-30x margin under the 5 ms A4
# latency budget). Live on the production retrieve() path since the #1107
# Phase-4 cutover. Co-locates related beliefs in the packed retrieval
# output so multi-fact queries surface a coherent neighborhood. Set to
# `false` for v2.0.x parity. AELFRICE_INTENTIONAL_CLUSTERING=0 env
# var overrides.
use_intentional_clustering = true

# v4.0.0+ (#1064). When true, the
# temporal-spine lane traverses TEMPORAL_NEXT chronological chains from
# the top-5 packed L1 seeds (both directions, depth 1) and appends the
# neighbours after the L1 candidates. aelfrice claims no retrieval gain
# for this lane (#2003). It stays on. Benchmark coverage figures aren't
# evidence of a gain on a real store.
# Default `true` since the v4.0 lane flip (#1064, #1107 Phase 2) — live
# on the production retrieve() hook path. No-op on stores with zero
# TEMPORAL_NEXT edges (run `aelf spine backfill` to build the spine on an
# existing store; the [ingest] write_temporal_spine writer keeps it
# growing). Opt out with `AELFRICE_TEMPORAL_SPINE=0` or this key = false.
use_temporal_spine = true

# v4.0.0+ (#1064). Node budget for the temporal-spine lane traversal
# (default 32). The budget caps how many chronological neighbors one
# call returns. No measurement on a real store shows a gain from a
# higher budget.
# AELFRICE_TEMPORAL_SPINE_BUDGET env var overrides.
temporal_spine_budget = 32

# Placeholder flags reserved by #154 — recognised so callers can
# write forward-compat config, but their lanes have not yet
# shipped. Setting either to true prints a one-shot notice to stderr
# via warn_placeholder_flags() (not a Python deprecation warning) and
# is otherwise a no-op.
# use_signed_laplacian = false
# use_posterior_ranking = false

[ingest]
# v4.0.0+ (#1064). Default `true` since the writer flip. Every belief
# insert chains to its session predecessor with a TEMPORAL_NEXT edge
# (src = successor, weight 0.8), building the per-session temporal spine.
# The retrieval lane (use_temporal_spine above) is also default-on since
# the #1107 Phase-2 cutover; the two flags resolve independently. One edge
# per belief, O(1) per insert; explicit opt-out
# is byte-identical. AELFRICE_TEMPORAL_SPINE_WRITE env var overrides.
write_temporal_spine = true

# #1634. Default `false`: a headless host session (entrypoint sdk-cli,
# sdk-ts, or sdk-py, or a `codex exec` turn) is not captured, because its
# prompt is scripted rather than typed by a user. Set to true if you drive
# aelfrice through the host's SDK on purpose. AELFRICE_CAPTURE_PRINT_MODE
# env var overrides.
capture_print_mode = false

# #1650. Default `false`. When true, transcript ingest logs each sentence
# you type that rewords a non-user belief from another session, as an
# unapplied SUPPORTS match. It only logs: no edge, no confidence change.
# AELFRICE_LOG_REWORDED_SUPPORT env var overrides.
log_reworded_support = false

[relationship_detector]
# #988 / #1299. Deterministic contradiction detector. `auto_detect` is
# default-OFF: when false, ingest writes no CONTRADICTS edges and the
# section only affects `aelf doctor --relationships`, a read-only audit,
# and `aelf doctor --detect-stale`, which writes POTENTIALLY_STALE
# edges. AELFRICE_AUTO_RELATIONSHIPS env var overrides `auto_detect`;
# the three thresholds have no env override.
auto_detect = false
# Minimum token Jaccard for a belief pair to enter the classifier.
# Default 0.4. Unrelated to `dedup`'s 0.8 — different module, different
# consumer.
jaccard_min = 0.4
# Minimum verdict score for a `contradicts` pair to be auto-emitted as
# an edge. Default 0.5. Sub-confidence pairs are the POTENTIALLY_STALE
# writer's domain.
confidence_min = 0.5
# Cap on candidate pairs scored per audit run. Default 5000.
max_candidate_pairs = 5000

[hook]
# #1326 / #1177 proposal 18. Group the injected per-turn block into
# trust-tier sections (<user-locked> / <observed> / <inferred>) and emit
# each belief's origin, evidence count and posterior. Default-OFF: with
# it off the block is byte-identical to the pre-#1326 output, including
# the validated framing header. AELFRICE_PROVENANCE_RENDER overrides.
provenance_render = false
# #1812. Codex host only. Show one line in the Codex UI after the
# SessionStart hook runs, such as "aelfrice: 37 beliefs injected
# (37 locked)". Default-OFF: with it off, the hook's stdout is unchanged.
# AELFRICE_HOOK_SUMMARY_LINE overrides.
summary_line = false
# #1236. Default `false`. Opt-in capture of agent-reported `AELF-USED:`
# belief IDs. When enabled, injected blocks ask the model to end its reply
# with `AELF-USED: <ids|none>`, which is user-visible because Stop runs
# post-stream. Capture-only: records telemetry in `used_memory_reports`
# without updating legacy `injection_events.referenced` or modifying
# belief posteriors (`alpha`/`beta`). While active, Stop also suppresses
# `fade_unused_session_beliefs` (#2040) unless `AELFRICE_SESSION_FADE`
# is explicitly set to `1`/`true`/`yes`/`on` in the environment. Override via
# `AELFRICE_USED_MEMORY_CAPTURE=1`.
used_memory_capture = false

[rebuilder]
# v1.4+. Number of recent turns scanned by `aelf rebuild` and the
# rebuilder helpers (default 50).
turn_window_n = 50
# v1.4+. Budget for `<retrieved-beliefs>` in estimated 4-character tokens
# (default 4000 = 16000 characters). On post-compaction SessionStart,
# bounds the full rendered `<belief>` lines (element wrapper, capped
# content, and newline) after excluding locks already shown in
# `<aelfrice-baseline>`.
token_budget = 4000
# v1.4+. One of "manual", "threshold" (default), or "dynamic" (parked).
trigger_mode = "threshold"
# v1.4+. Parsed and validated in (0.0, 1.0] (default 0.6), but no code
# reads it; the host's own PreCompact firing is the gate.
threshold_fraction = 0.6
# v1.7+ / #291. Selects the query-rewriting stack used by the hook
# context rebuilder (`aelf rebuild` ignores this and uses "legacy-bm25").
# Default `"legacy-bm25"`: the raw query is passed through.
# `"stack-r1-r3"` runs entity expansion + per-store IDF clipping via
# aelfrice.query_understanding. It was the default from v3.0 (#718)
# and was reverted under #1501 — see that entry below before selecting it.
query_strategy = "legacy-bm25"

[rebuild_log]
# #288. Default `true`. Writes per-turn diagnostic rows to
# `rebuild_logs/<session-id>.jsonl` (capped at 5 MiB per session file).
# AELFRICE_REBUILD_LOG=0 env var overrides.
enabled = true

[dedup]
# Near-duplicate detection thresholds (`src/aelfrice/dedup.py`).
# Distinct from `[relationship_detector]` thresholds; no env overrides.
jaccard_min = 0.8
levenshtein_min = 0.85
max_candidate_pairs = 5000

[hook_audit]
# #280 / #1528. Per-turn hook audit log (`hook_audit.jsonl`).
# AELFRICE_HOOK_AUDIT=0 overrides `enabled`; `max_bytes` has no env override.
enabled = true
max_bytes = 10485760

[cadence]
# #749 / #875 / #876. Stop-hook checkpoint cadence (default off).
# AELFRICE_CADENCE_* env vars override each key.
enabled = false
policy = "off"
k = 15
ctx_threshold = 0.5
ctx_byte_window = 600000
shadow_mode_enabled = false
p3_velocity_threshold = 3000
p3_substantive_window = 10
p3_substantive_threshold = 0.6

[rebuild_floor]
# v1.7+ (#289 / #364). Token-budget composite-score floors applied
# during context rebuilding. Malformed values (wrong type, negative)
# fall back to the default with a stderr trace; the rebuild never
# raises on a bad floor value.
#
# Minimum composite score for a session-scoped (L2) belief to be
# packed into the rebuilt block. 0.0 = no floor (pack everything).
# Default 0.10.
session = 0.10

# Minimum composite score for an L1 / L2.5 belief to be packed.
# 0.0 = no floor. Default 0.40.
l1 = 0.40

[feedback]
# v3.0+ (#606). Default `true` since #1647. The UserPromptSubmit hook
# runs the regex sentiment detector against each prompt and applies
# positive feedback to the prior turn's retrieved beliefs (single-
# session window). Fail-soft: any internal error returns 0 and never
# surfaces into the UPS hook contract. `false` turns the whole lane
# off. AELFRICE_FEEDBACK_SENTIMENT_FROM_PROSE=0|1 overrides. See
# docs/design/v3_sentiment_feedback_hook.md.
sentiment_from_prose = true
# #1647. Default `false`. When true, complaints ("that's wrong") also
# apply, as negative feedback. Held out of the default because negative
# matches measured 62-74% precise on held-out prompts, and the bar was
# 70% on both graders. A negative match with this off still lands in the
# hook audit, marked `negative_disabled`, with the live, unlocked beliefs
# it would have demoted listed as `target_ids` (#1677).
# AELFRICE_FEEDBACK_SENTIMENT_NEGATIVE=1 overrides.
sentiment_negative = false
# Opt-in, default `false`. When true, restating an existing active, unlocked
# memory in a new session raises its confidence (+0.5) once per new session.
# AELFRICE_FEEDBACK_RESTATEMENT_BOOST=1 overrides.
restatement_boost = false
# Opt-in, default `false`. When true, sentiment feedback splits its 1-unit
# budget across shown unlocked beliefs and their direct 1-hop outbound
# non-onboard neighbors (never 2+ hops).
# AELFRICE_FEEDBACK_SENTIMENT_SPREAD=1 overrides.
sentiment_spread = false

[belief_categories]
# v4.x+ (#1126). Default `false`, opt-in. When true, the
# UserPromptSubmit hook reranks the retrieval output so a fired
# category's rules lead the block (with a <category-focus> label), for
# every category that is always-on or has a keyword phrase in the
# prompt. Reranks rather than injecting a second block (a separate block
# double-injects what retrieval already returns — see the #1126 R&D).
# Advisory only — it never blocks a tool call. Deterministic (case-
# insensitive word-boundary literal-phrase matching, no embeddings),
# fail-soft. AELFRICE_BELIEF_CATEGORIES=1 env var overrides. Manage
# categories with `aelf category`. See docs/design/belief_categories.md.
enabled = false

[memory_block]
# v4.x+ (#1359). Default `true`. Set to false to stop the
# UserPromptSubmit hook writing the <aelfrice-memory> block into your
# prompt. The whole envelope goes, including the first-prompt
# session-start sub-block (#578) and <cadence-resume> (#871); the
# in-session <cadence-checkpoint> block (#870) is written outside it
# and is not suppressed, and neither are the two default-off phantom
# notes (#980, #1132 Q2). Retrieval, the correction and relevance
# lanes, hook_audit.jsonl, the UPS telemetry JSONL (total_chars 0,
# n_returned intact), the per-turn rebuild_logs/<session-id>.jsonl
# row, `aelf rebuild` and the SessionStart <aelfrice-baseline> block
# all keep working, and the session ring's next_fire_idx keeps
# advancing so the cadence policies that read it (off by default)
# still fire when enabled; a
# suppressed fire records no injection_events / belief_touches (when enabled) /
# injected-id ring entry / exploration_events row and no
# source='hook' feedback_history row, since the model never saw
# those beliefs. That last one also suppresses the belief's
# last_retrieved_at stamp, which shares its transaction, so
# `aelf stale --cold-for` reads those beliefs as never retrieved
# and `aelf review` sorts them to the top of the weekly
# keep/remove/lock checkpoint.
# The AELFRICE_MEMORY_BLOCK env
# var overrides this key in both directions (=0/false/no/off forces
# off, =1/true/yes/on forces on); any other value falls through to
# this key. Every emitted <aelfrice-memory> block carries a one-line
# pointer to `aelf tail` and to this switch.
enabled = true

[core_gate]
# #1741. Default `true`. Label the session's new core candidates in a
# detached `claude -p` on its smallest model run, with nothing added to your
# conversation. Needs `claude` on PATH; capped at $0.10 per run. The
# AELFRICE_CORE_GATE_BACKGROUND env var overrides this key in both
# directions.
background = true
# #1912. Per-session and per-UTC-day caps on background labeling spend (USD)
# and run count, read from core_gate_background.jsonl before each spawn.
# Overridden by AELFRICE_CORE_GATE_MAX_SESSION_USD,
# AELFRICE_CORE_GATE_MAX_DAILY_USD, AELFRICE_CORE_GATE_MAX_SESSION_RUNS,
# and AELFRICE_CORE_GATE_MAX_DAILY_RUNS.
max_session_usd = 0.50
max_daily_usd = 2.00
max_session_runs = 10
max_daily_runs = 50
# #1638, #1740. Default `false`. When true and a Stop finds core candidates that this
# session created and that have no content label and no open batch, the
# Stop hook records one classifier batch and continues the conversation
# once, so the agent labels them and runs `aelf core-gate accept`. That
# happens at most once per transcript ingest, usually the turn after it
# lands. Off by default because each batch adds a turn to your
# conversation; unlabeled beliefs then keep today's core rule. The
# AELFRICE_CORE_GATE_SESSION_END env var overrides this key in both
# directions (=0/false/no/off forces off, =1/true/yes/on forces on); any
# other value falls through to this key.
session_end = false

[user_prompt_submit_hook]
# Default `false`. Collapses exact duplicate belief contents (by SHA-1
# hash) before formatting the prompt-hook block.
collapse_duplicate_hashes = false
# v3.0+ (#674). Default `true`. Short-circuits BM25 retrieval on two
# prompt shapes: system-envelope echoes (prompts that start with a
# <task-notification> / <system-*> / <tool-result> tag) and trivial
# acks (stripped length < 12, <= 2 words after punctuation strip,
# or a normalized match against a fixed 16-entry ack set: "yes",
# "ok", "continue", "keep going", etc.). When the gate fires,
# hits = [] and the hook-audit row records the reason
# (prompt_shape_gate_skip="trivial:ack:yes",
# "system-tag:<task-notification>", etc.). The session-start
# sub-block is preserved unaffected. Set to false to disable.
prompt_shape_gate_enabled = true
# v3.x (#909). Default `true`. Conditions the per-prompt retrieval query on
# a small window of recent dialog turns, so paraphrase / pronoun /
# numeric-reference follow-ups still surface the load-bearing thread
# (the topic vocabulary the prompt lacks lives in the conversation
# history). The current prompt is repeated `conversation_aware_prompt_weight`
# times and the last `conversation_aware_turn_window` turns are appended once.
# Fail-soft: any error reading turns falls back to the prompt-only query.
# Set enabled to false for v3.2-and-earlier prompt-only behaviour.
conversation_aware_query_enabled = true
# Number of trailing turns folded into the query (default 4). Kept small
# on purpose: a large window re-buries the thread on topic-drift.
conversation_aware_turn_window = 4
# Prompt repeat count (integer in [1, 8], default 3). At the shipped
# `bm25_k3 = 0.0`, L1 BM25F ignores repetition (set `[retrieval] bm25_k3`
# or `AELFRICE_BM25_K3` > 0 for L1 TF weighting), **but** on the hook path
# repeating the prompt still changes L2.5 entity extraction (which scans
# without deduplicating and stops at `DEFAULT_QUERY_ENTITY_CAP = 16`), so
# higher weights fill more of the 16-entity cap with prompt entities and
# push out recent-turn and lower-priority entities.
conversation_aware_prompt_weight = 3
# #2038. Default `true`. Keeps decisions (`requirement`), preferences
# (`preference`), corrections (`correction`, up to the 1,200-char unlocked
# belief cap), and user locks (uncapped) whole while shrinking looser kinds
# (`factual`, `speculative`) to their first sentence plus belief ID so freed
# room fills with more memories up to `DEFAULT_HOOK_TOKEN_BUDGET` (1,500
# tokens; room past that limit stays empty). Override via
# `AELFRICE_HOOK_KIND_COMPRESSION=0` or set `false` here to restore verbatim
# rendering for all kinds.
kind_compression = true
# #1960. Default `true`. Skips non-locked beliefs already injected in
# the current session's `UserPromptSubmit` hook and refills the pack
# with relevant, substantive unseen matches.
# Override via `AELFRICE_SKIP_SEEN_BELIEFS=0` or set `false` here.
skip_seen_beliefs_enabled = true
# #1931 (Phase 0). Default `false`. When true, `UserPromptSubmit` sends all
# unconditional locks on prompt 1 (`<session-start>`), and on prompt 2+
# pins an unconditional lock only when the raw prompt shares >= 2 rare stems
# (or matches an enabled category keyword trigger); unmatched unconditional
# locks compete in retrieval lanes. Override via `AELFRICE_GATED_LOCKS=1`.
gated_locks = false

[federation]
# #1917. Default `false`. Writes per-row version vectors to
# `belief_versions`, `edge_versions`, and `log_versions` and runs the
# open-time backfills when enabled. Federation reconcile has not shipped,
# so no reader consumes these tables by default.
# AELFRICE_VERSION_VECTORS=1 overrides.
version_vectors = false

[hot_path]
# #1917. Default `false`. Records per-(belief, session) `belief_touches`
# rows on UserPromptSubmit injection. No retrieval consumer is wired
# in v1 (#848), so writes are opt-in for future consumers or diagnostics
# (`aelf doctor --hot-path`). AELFRICE_HOT_PATH_TOUCHES=1 overrides.
record_touches = false
```

aelfrice ignores unknown keys and unknown tables. The file is forward-compatible.

## Keys

`[noise]` runs only in `scan_repo` (`aelf onboard <path>` without `--emit-candidates`); `/aelf:onboard` (`aelf onboard --emit-candidates`, calling `start_onboard_session`) and `--check` skip it. Paragraphs shorter than `_MIN_PARAGRAPH_CHARS` (`24` characters) are dropped during paragraph splitting before `[noise]` runs.

### `disable`

| Token | Disables | Effect |
|---|---|---|
| `headings` | The "every line is a markdown heading" filter | Pure heading blocks pass through |
| `checklists` | The "every line is `- [ ]`" filter | Task-list items become belief candidates |
| `fragments` | The `min_words` short-paragraph filter | Short labels like `DRAFT` pass to the classifier |
| `license` | The seven-signature license-preamble filter | LICENSE.md text becomes belief candidates |

A disabled category is silent: `ScanResult.skipped_noise` counts nothing from it, and the other categories still fire. aelfrice ignores an unrecognized token without reporting it.

### `min_words`

Integer, default `4`. aelfrice drops any paragraph with fewer than this many whitespace-separated words, after `_split_paragraphs` has already dropped every paragraph shorter than `_MIN_PARAGRAPH_CHARS` (`24` characters).

| Setting | Use when |
|---|---|
| `4` (default) | Most projects. |
| `3` or lower | You want to admit terse candidates of 24+ characters with 1–3 whitespace tokens (such as long identifiers, paths, or compound terms). Paragraphs shorter than 24 characters (like `"prefer composition"` at 18 chars or `"no global state"` at 15 chars) are dropped before `min_words` runs. |
| `0` | Nothing should be dropped for word count (the 24-character paragraph floor still applies). |

aelfrice rejects a non-integer value, writes a warning to stderr, and applies the default.

### `exclude_words`

A list of whole-word matches, matched with respect for word boundaries. `"jso"` matches the standalone token, but not `json` or `jsonify`. Use this key for initials, codenames, and status keywords.

### `exclude_phrases`

A list of literal substring matches. The match is case-insensitive, but otherwise verbatim. Use this key for templated header lines such as `Last updated:` and `Generated by`, and for inline status flags such as `TODO:` and `FIXME`.

There is a trade-off against `exclude_words`: a phrase match is a literal substring with no word boundaries, so `["foo"]` in this key drops a paragraph that contains `foobar`.

## Worked examples

```toml
# Filter a contributor's initials without breaking `json` mentions
[noise]
exclude_words = ["jso"]
```

```toml
# Let terse 24+-character candidates (e.g., long symbol names or paths) through
[noise]
min_words = 2
```

```toml
# Filter templated boilerplate the default doesn't catch
[noise]
exclude_phrases = ["Last updated:", "Generated by tool-x", "DO NOT EDIT"]
```

```toml
# License-heavy project (a legal-tech tool, an OSS-compliance app)
[noise]
disable = ["license"]
```

## `[retrieval]` (v1.3+)

### `entity_index_enabled`

Boolean, default `true` at v1.3.0. Toggles the L2.5 entity-index retrieval tier.

When you enable the tier:
- `retrieve()` extracts entities from the query. The entity kinds are file paths, identifiers, branch names, version strings, URLs, error codes, and noun phrases.
- `retrieve()` looks up those entities in the `belief_entities` SQL table.
- `retrieve()` returns the matched beliefs above the L1 BM25 results, ranked by the count of entity overlaps.
- The default token budget rises from 2,000 to 2,400, making room for the L2.5 sub-budget of 400 tokens. The L1 sub-budget of 2,000 tokens doesn't change.

When you disable the tier (TOML `false`, or `AELFRICE_ENTITY_INDEX=0`, or an explicit `entity_index_enabled=False` kwarg on `retrieve()`):
- L2.5 does not fire. Post-v1.2 lanes inside L1 and after L1 (such as `use_bm25f_anchors`, `use_entity_persist_demote`, `use_intentional_clustering`, `use_temporal_spine`, `use_type_aware_compression`, and `use_hrr_structural`) still run unless disabled separately, so disabling L2.5 alone no longer reproduces v1.2 output.
- The default token budget returns to 2,000, unless the caller passed an explicit budget.

Precedence (the first decisive tier applies): environment variable `AELFRICE_ENTITY_INDEX=0` > explicit Python kwarg > TOML > default `true`.

aelfrice always populates the index on write, whatever this flag holds; disabling the flag changes only the reads. When you enable it again, the index is already up to date and needs no backfill pass.

### `posterior_weight`

Float ≥ 0, default `0.5` at v1.3.0. This key combines the L1 BM25 score with the Beta-Bernoulli posterior mean, log-additively:

```
score = log(-bm25_raw) + posterior_weight * log(posterior_mean(α, β))
```

`-bm25_raw` flips the signed score of SQLite full-text search version 5 (FTS5) to a positive number: in SQLite, a negative score of smaller magnitude is the better score, so aelfrice negates it before taking `log`. `posterior_mean(α, β) = α / (α+β)` reuses the existing scoring helper, which uses the Jeffreys prior and reads `0.5` for an unobserved belief.

Behavior at the boundaries:

- **`0.0`** — the score becomes `log(-bm25_raw)`, an ordering byte-identical to the v1.0.x `ORDER BY bm25(beliefs_fts)` ordering. Use this value for diff tooling and bisection.
- **`0.5`** (default) — the optimum on the synthetic graph from the v1.3 calibration. The posterior moves the rank without overwhelming BM25.
- **`> 1.0`** — the posterior counts for more, so a belief with a higher posterior can surface on a weaker keyword match. Read both the staircase section and "What the posterior actually holds" below before choosing a value here: past a point that depends on your store, raising the weight stops changing the ranking at all, and measurement on a real store put that point lower than you might expect.

#### What the posterior actually holds

**On a real store, this term ranks beliefs by type and source rather than by observed confidence.** Read this before you tune the weight, because the key's name suggests otherwise.

aelfrice sets a belief's `(α, β)` at ingest from its type and its source. About 95% of beliefs on a measured 26-store population still sit on exactly that value, so for most of your store the blend term is a fixed function of `(type, source)`. To reproduce the figure on your own stores, run `benchmarks/posterior_prior_grid_sweep.py`; the [#1592](https://github.com/robotrocketscience/aelfrice/issues/1592) analysis records the method.

These paths move a posterior:

| path | direction | default |
|---|---|---|
| `aelf confirm <id>` | up | on. Exempt from the lock floor, so it moves a locked belief too |
| `aelf feedback <id> used\|harmful` | up or down | on. Takes the lock floor, so `aelf unlock` first to correct a locked belief |
| propagation of either to related beliefs | up or down | on; set `AELFRICE_VALENCE_PROPAGATION=0` to disable |
| sentiment read from your prose | up (praise); down (complaints) | **up: on** since #1647. **down: off**; enable with `AELFRICE_FEEDBACK_SENTIMENT_NEGATIVE` or `[feedback] sentiment_negative` |
| `aelf clamp-ghosts --apply` | down | manual sweep; lowers α on beliefs that have no feedback and no corroborations |
| opening a store with duplicate content | either | automatic. Deduplication merges beliefs that share a content hash and **sums** their `(α, β)`, so a merged belief's mean shifts toward whichever duplicate carried more mass |

Retrieval exposure used to add `+0.1` per surfacing. The [#1086 exposure change](https://github.com/robotrocketscience/aelfrice/issues/1086) made it audit-only in July 2026, after measuring that it promoted junk above real knowledge, so a belief that you retrieve constantly gains nothing by design.

Two consequences for tuning:

- Raising the weight makes retrieval more *type-aware*, not more confidence-aware. Within a source tier it promotes requirements and corrections over preferences and facts, and within a type it promotes user-stated content over agent-inferred content. It does not order the two axes together: an agent-inferred requirement (0.783) outranks a user-stated fact (0.750).
- The clustering onto a few posterior values described below follows from this. It is not a quirk of your corpus, and it is why the freeze point sits low.

To give the term real evidence, act on beliefs: `aelf confirm <id>` and `aelf feedback <id> used|harmful` are the signals that move a posterior. `aelf feedback` and `aelf clamp-ghosts` do not appear in `aelf --help`; the [command reference](COMMANDS.md) documents both.

**This key responds as a staircase, not as a dial.** Do not tune it as a continuous knob ([#1584](https://github.com/robotrocketscience/aelfrice/issues/1584)). Two candidates' scores differ by an expression affine in `posterior_weight`, so a pair with **different** posteriors swaps at most once, at one crossing weight. Between two adjacent crossings nothing reorders, and every value in that interval retrieves an identical ranking. Moving the weight a little therefore either changes nothing or moves a rank outright, depending on where the nearest crossing falls rather than on the size of the step.

Two qualifications, because each has a case where the plain statement is wrong:

- **A pair with equal posteriors never crosses, at any weight.** The blend term is then the same constant for both candidates, so BM25 decides their order forever. This is not a corner case: on a real store, beliefs cluster hard onto a few posterior values, so most candidate pairs are BM25-decided no matter how high you set the weight.
- **"At most once" describes the score expression, not necessarily `retrieve()`.** With `use_intentional_clustering` on — the default — the ranking is produced by a greedy diversity fill over scored candidates rather than by sorting them, and a pack step can in principle move a pair back. Measured on a real store across 40 queries and 121 weights from 0 to 12, no pair crossed twice and no ranking reverted, so the staircase held in practice there; treat single-crossing as a property of the scorer and verify it if you depend on it.

So the failure mode at a high weight is that **the ranking stops responding**, not that it becomes the posterior order: candidates with tied posteriors stay in BM25 order, and only the pairs whose posteriors differ have finished moving. Relatedly, equal metrics between two weights are not evidence the rerank did nothing — aggregates are pooled statistics, and two runs whose rank moves cancel across the corpus report identical numbers while retrieving different rankings.

Where the freeze point falls is a property of your store, not a fixed number, and it is governed mainly by how many **distinct** posterior values your beliefs carry rather than by how many candidates a query returns. A store whose beliefs sit on a handful of posterior values freezes at a low weight however wide you retrieve. The measurements — band edges on the bundled 7-fixture corpus, and a freeze-weight distribution over a real store — are recorded in [#1584](https://github.com/robotrocketscience/aelfrice/issues/1584). Neither is a production constant for your store.

The two alternative rerankers differ here. `use_zeta_posterior_rerank` passes the posterior through a sigmoid, so at a fixed `scale` its contribution is bounded to `[-α·scale/2, +α·scale/2]` and no posterior, however extreme, leverages a belief without limit — but the bound itself grows with `scale`, so a large enough `scale` still reaches a two-level ordering. `use_gamma_posterior_temperature` reparameterises the weight as `1/T` and saturates identically to this key as `T` approaches zero, since `(1/T)·log(p)` is unbounded.

Locked beliefs (L0) bypass scoring completely. The weight reranks only the L1 BM25 candidate set; it leaves the L2.5 entity-index hits and the L3 breadth-first search (BFS) expansions alone.

A negative value clamps to `0.0`. A non-numeric value in an environment variable traces to stderr and falls through.

Precedence (the first decisive tier applies): environment variable `AELFRICE_POSTERIOR_WEIGHT=<float>` > explicit Python kwarg `posterior_weight=<float>` on `retrieve()` / `retrieve_v2()` > TOML `[retrieval] posterior_weight` > default `0.5`.

### `use_entity_persist_demote`

Boolean, default `true` in `retrieve_v2` since v4.0 ([#1096](https://github.com/robotrocketscience/aelfrice/issues/1096)), and off before that. The default flipped once the G2 mixed-corpus eval [#1103] cleared the no-regression gate. The **entity-persistence demotion lane** is a deterministic *organic sink* for the #1086 junk-percolation problem, in which junk ranks up rather than down. aelfrice applies the lane as a log-additive rerank modifier inside **L1** (`_l1_hits`); it does **not** run on L2.5 (`_l25_hits`), L0, or L3.

**Scope:** the lane is default-ON on the production `retrieve()` path since the #1107 Phase-3 cutover, because the shim passes the flag in the resolver-driven form. The live `UserPromptSubmit` hook and `context_rebuilder` therefore both run the demotion, which is what carries the #1086 junk-percolation fix to real hosts rather than only to the consumers of `retrieve_v2`.

For each L1 candidate that carries a durable (`file_path`, `error_code`, non-numeric `identifier`) or transient (`version`, `branch`, bare-number `identifier`) entity, the lane reads a grounding score `S1 = durable / (durable + transient + 1)` from the `belief_entities` index, in one batched query over the L1 candidate set. It then applies the penalty `min(0, log(S1 + ε))` (with `ε = 1e-3`). Because `S1 = d / (d + t + 1)` is strictly less than 1, every belief with durable entities receives a negative penalty (for example `S1 = 0.5` -> `-0.6911` for a single file path) until `S1 + ε >= 1`, whereas candidates with no entities or only grounding-neutral `noun_phrase` or `url` entities are absent from the map and receive `0.0`. Within L1, ephemeral coordination tokens (bare PR/issue numbers, version tags, branch tags) are demoted hardest, while a belief naming a file path still incurs a small negative penalty relative to otherwise-equal entity-free prose.

Measurement on a hand-labeled set of 118 beliefs gave this separation: mean S1 was 0.56 for durable beliefs and 0.06 for ephemeral ones, and the ranking area under the curve (AUC) for durable above ephemeral rose from 0.48 to 0.87.

The sink is **content-referential, not temporal**. Measurement showed that a decay sink keyed on time or recency is empirically inert for this workload, because the junk is *hot* rather than stale. The organic sink is therefore this lane, not cold hibernation. The lane is deterministic per #605, because it is an entity-index join and uses no embeddings. Its output is byte-identical when you leave the flag unset.

Precedence (the first decisive tier applies): environment variable `AELFRICE_ENTITY_PERSIST_DEMOTE=1`/`0` > explicit Python kwarg `use_entity_persist_demote=<bool>` on `retrieve_v2()` > TOML `[retrieval] use_entity_persist_demote` > default `true`. The production `retrieve()` shim takes no per-call kwarg, so on that path you opt out with the environment variable or the TOML key to get the pre-flip ranking.

### `use_supersession_demote`

Boolean, default `false` ([#1187](https://github.com/robotrocketscience/aelfrice/issues/1187)). This key enables the **supersession lane**. A `SUPERSEDES` edge points *at* a belief, and that belief is the claim you retired; the lane pushes it down the ranking, or drops it from the candidate set.

Without this lane, retrieval has no concept of supersession. Consider this sequence: you correct "deploy target is heroku" to "fly.io", contradiction resolution records the supersession, and the next prompt still injects the heroku belief **ahead of** the fly.io belief. One narrow path writes the edge. `aelf resolve` writes it only for a pair that a `CONTRADICTS` edge already joins, and the detector that writes those at ingest is off by default (`[relationship_detector] auto_detect`). Earlier releases also wrote it from "X supersedes Y" in a commit message, and a store keeps those edges. Since the #1005 revert, the auto-relationship detector writes CONTRADICTS edges and nothing else, so when you turn this lane on, it acts only on the edges `aelf resolve` wrote and the ones earlier commit hooks stored.

Two arms, selected by `supersession_treatment`:

| Value | Behavior |
|---|---|
| `demote` (default) | Adds `log(supersession_demote_factor)` to the candidate's rerank score. |
| `exclude` | Drops the superseded belief from the candidate set entirely, before aelfrice computes the heat-kernel seeds. |

`demote` is the default because it is the recoverable arm. A `SUPERSEDES` edge that an earlier commit hook stored can come from prose that only *looks* like a supersession, and a wrong exclusion then hides a belief with no ranking signal left to make it visible again. Exclusion is the stronger reading of "the user retired this claim". **A three-arm bench gates the choice of default**, across demote, exclusion, and control. Unlike the #1170 BFS-direction fix, this lane changes the output of `retrieve()` on the default path, so both arms ship behind the flag and neither is presumed.

`supersession_demote_factor` (float, default `0.5`) keeps its multiplicative meaning in the log domain: the penalty is `log(factor)`. aelfrice clamps the factor to `(0, 1]`, so a value above 1 cannot promote a retired belief, and `0` gives a finite penalty rather than `-inf`. The penalty is **additive**, not `score * factor`. The composite rerank score is a log-domain quantity and routinely negative, so multiplying it by `0.5` would *raise* the score and promote the very belief the lane is demoting.

Calibration note if you run the bench: at `factor = 0.5` the penalty is `-0.69`. That is the same order of magnitude as the default-ON entity-persistence penalty, and much weaker than that penalty's `log(ε)` floor of `-6.9`. The two penalties compose additively and can cancel each other, so sweep the factor rather than testing `0.5` alone.

The lane runs one batched query per retrieval: `SELECT DISTINCT dst … WHERE type = 'SUPERSEDES'` over the candidate set. With the flag off, aelfrice skips that query completely. The lane is deterministic per #605, because it is an edge join that reads no clock and no embeddings.

Precedence for all three keys (the first decisive tier applies): the environment variables > the explicit Python kwarg on `retrieve_v2()` > the TOML keys > the defaults. The environment variables are `AELFRICE_SUPERSESSION_DEMOTE=1`/`0`, `AELFRICE_SUPERSESSION_TREATMENT=demote|exclude`, and `AELFRICE_SUPERSESSION_FACTOR=<float>`. The TOML keys are `[retrieval] use_supersession_demote` / `supersession_treatment` / `supersession_demote_factor`, with defaults `false` / `demote` / `0.5`. An unrecognized treatment traces to stderr and falls through to the default, and a non-numeric factor does the same. Neither one raises.

### `order_policy`

String, default `lane` (v4.3+, [#1274](https://github.com/robotrocketscience/aelfrice/issues/1274)). This key selects the order in which aelfrice **renders the retrieved beliefs into the injected block**. It belongs to the render layer, not to retrieval: it permutes the hits that `retrieve()` already returned, and it changes neither which beliefs are selected nor how many tokens they cost.

Without this key, a belief's position in the block is a side effect of lane concatenation (`locked + l25 + l1 + hrr + spine + bfs`). Nobody chose that order as a policy, which makes it untestable. Named policies turn the question into a configuration change.

| Value | Behavior |
|---|---|
| `lane` (default) | Identity permutation — the block is byte-identical to pre-#1274 output. |
| `locks_last` | Non-locked hits first, the user-locked tier last. |
| `score_desc` | The user-locked tier first, then the non-locked hits in descending rerank-score order. **This key cannot reach that policy today.** See below. |

Every policy is a **stable and total** permutation, with ties broken on the hit's original index. The rendered order is therefore a pure function of the hits, the policy, and the scores, and a replay reproduces it exactly. No policy adds a hit, and none drops one.

`score_desc` needs the L1 rerank scores, and `Belief` doesn't carry them. When the caller supplies no scores, the policy falls back to `lane` **and traces to stderr**. It never silently substitutes a proxy such as the posterior, because a silent downgrade of an explicit setting is the failure [#1271](https://github.com/robotrocketscience/aelfrice/issues/1271) documents. Rerank scores are log-domain and negative, so an unscored hit sorts *last* rather than first.

**No shipped call site supplies those scores**, so "not supplied" means "always" today. `AELFRICE_ORDER_POLICY=score_desc` renders the `lane` permutation and emits the stderr trace on every hook fire. The hook-audit row records the policy that *applied*, so it reads `lane`: the key reports the arm that ran, not an arm that didn't. To reach `score_desc`, call `retrieval.order_for_injection(hits, "score_desc", scores=...)` directly; that call is the only route to `score_desc`. Until the scores reach the render boundary, an ordering A/B has **two** arms, `lane` and `locks_last`, not three.

The hook-audit row records the policy that produced a block, in the field `order_policy`, so an ordering A/B can attribute a block to its arm from the audit alone.

Two cautions apply if you measure this key, both from the #1274 pre-flight over 341 real `user_prompt_submit` blocks.

- **A policy that relocates the locks is not attention-neutral.** Position 1 holds a user lock in 100% of the live blocks, and a median of 50 locks comes before the first non-locked belief. Score any arm that moves the locked tier on lock-following, not on answer accuracy alone.
- **The benchmark harness has no lock tier.** `benchmarks/longmemeval_adapter.py` retrieves with `include_locked=False`, and every bench adapter ingests at `LOCK_NONE`. `lane`, `locks_last`, and `score_desc` are therefore the *same permutation* in that harness, so a null from it shows an inert instrument, not a null result.

Precedence (the first decisive tier applies): environment variable `AELFRICE_ORDER_POLICY=lane|locks_last|score_desc` > explicit argument > TOML `[retrieval] order_policy` > default `lane`. An unrecognized value traces to stderr and falls through to the default; it does not raise.

### `use_origin_tiebreak`

Boolean, default `false` (v4.0+, [#1089](https://github.com/robotrocketscience/aelfrice/issues/1089)). This key enables the **origin-priority tie-break**: when two ranked candidates tie on relevance, the *origin* with the higher trust takes the higher rank. For example, when two such candidates tie, a belief curated from a `user` or `feedback` fact file outranks a belief captured automatically from a chat transcript.

This is a **tie-break** inside one tier, never a primary rerank term. The origin key sits *between* the relevance score and the id tie-break, so relevance always dominates and the behavior stays byte-identical when the flag is off. The tie-break applies in both ranked tiers: the L1 FTS rerank and the L2.5 entity-index overlap. It is deliberately *not* an origin *rerank lane*; #1013 refuted that lane on LoCoMo, because the failure there was a BM25 recall limit, and a rerank cannot fix a recall limit. The tie-break is deterministic per #605.

Precedence (the first decisive tier applies): environment variable `AELFRICE_ORIGIN_TIEBREAK=1` > explicit Python kwarg `use_origin_tiebreak=<bool>` > default `false`. **There is no TOML tier.** Unlike every sibling resolver, `is_origin_tiebreak_enabled` does not read `.aelfrice.toml`, so aelfrice accepts a `[retrieval] use_origin_tiebreak` key in silence and that key has no effect.

**The environment variable reaches `retrieve()`. The kwarg does not.** Unlike the four graduated lanes, the production shim does not spell the origin tie-break in the resolver-driven form: `retrieve()` passes the literal `use_origin_tiebreak=False` rather than `None`, and that literal does **not** disable the environment tier. `retrieve()` is the #1107 thin adapter over `retrieve_v2()`, and `retrieve_v2()` resolves the flag with `is_origin_tiebreak_enabled(use_origin_tiebreak)`, a resolver that checks the environment *first*. `AELFRICE_ORIGIN_TIEBREAK=1` therefore overrides the literal `False`, exactly as it does for `use_fan_effect`. The measurement below runs end to end on a store of two beliefs whose contents tie, so the tie-break is the only thing that can decide the order:

```
AELFRICE_ORIGIN_TIEBREAK unset  ->  retrieve() order: aaa1,zzz9   (id ASC)
AELFRICE_ORIGIN_TIEBREAK=1      ->  retrieve() order: zzz9,aaa1   (origin priority)
```

The literal `False` costs the **kwarg** tier. `retrieve()` exposes no `use_origin_tiebreak` parameter, so a caller has nothing to pass through, the same shape as `use_fan_effect`. Use the environment variable on that path. The lane is still the one staged rerank that v4.0 did not graduate; graduating it is a separate operator call, and so is flipping the default to ON. A corpus with a single provenance, such as LoCoMo, shares one origin tier, so the tie-break is always inert there.

BM25F-only L1 shipped default-on at v1.7.0 (see `use_bm25f_anchors`). The heat-kernel lane and the HRR-structural lane shipped default-on at v2.1.0, after the #154 composition-tracker bench gate cleared 11/11 against the #437 reproducibility-harness corpus (see `use_heat_kernel` and `use_hrr_structural` below). #1162 returned `use_heat_kernel` to default-off, and left the HRR-structural lane alone. For the v1.3 contract and the analysis of the rejected alternatives, see [`docs/design/bayesian_ranking.md`](../design/bayesian_ranking.md).

### `use_dirichlet_ql_rerank`

Boolean, default `true` ([#1933](https://github.com/robotrocketscience/aelfrice/issues/1933)). Reranks the BM25F top-200 L1 candidates by Dirichlet-smoothed query likelihood (`mu = 25.0`, `log1p`-saturated term frequencies) using stored collection term counts (`cf`, `total_tokens`, `vocab_size`) and per-document `log1p` lengths persisted in the `.bm25f` sidecar. Precedence: `AELFRICE_DIRICHLET_QL` env var > explicit `use_dirichlet_ql_rerank` kwarg > `[retrieval] use_dirichlet_ql_rerank` in `.aelfrice.toml` > `true`.

### `posterior_decay_half_life_days`

Float, default `0.0` (off; `30.0` recommended when opting in, [#1942](https://github.com/robotrocketscience/aelfrice/issues/1942)). When positive, applies read-time exponential half-life decay toward the Jeffreys `(0.5, 0.5)` prior when scoring unlocked L1 beliefs during retrieval. Stored `(α, β)` values in SQLite are never modified, and locked beliefs are exempt. Age is measured from the latest of `created_at`, `last_confirmed_at`, and non-exposure `feedback_history.created_at` (passive retrieval exposure `last_retrieved_at` does not reset the decay clock). Values `<= 0` disable decay; non-finite values fall through to the next precedence layer. Precedence: `AELFRICE_POSTERIOR_DECAY_HALF_LIFE_DAYS` env var > explicit `posterior_decay_half_life_days` kwarg > `[retrieval] posterior_decay_half_life_days` in `.aelfrice.toml` > `0.0`.

### `use_fan_effect`

Boolean, default `false` (v4.x+, [#1176](https://github.com/robotrocketscience/aelfrice/issues/1176)). This key ranks the **L2.5 entity tier** by the fan-weighted activation of Adaptive Control of Thought—Rational (ACT-R). Without the key, that tier ranks by a raw count of entity overlaps.

The shipped lane orders by `COUNT(DISTINCT entity_lower)`, which prices every matched entity the same. A real corpus doesn't behave that way: on a store of 44,584 beliefs, `tmp` appears in 1,480 beliefs and `and` appears in 1,026, while 86% of the entities appear in exactly one belief. A match on a token that occurs everywhere in the corpus therefore earns the same rank as a match on a unique symbol, on the one tier that holds unconditional precedence for the budget.

With the flag on, a belief scores `A_i = Σ_j ln((N + 1) / (fan_j + 1))` over the query entities it carries, where `fan_j` counts the *active* beliefs carrying entity `j` and `N` is the count of active beliefs. Written as a log ratio, this score is algebraically the inverse document frequency (IDF), so it reuses a calibration the system already has. Every term is non-negative, so an extra match can never demote a belief. **When all the fans are equal, the ordering degenerates exactly to the overlap count it replaces.**

The returned tuples keep their shape: the second element is still the overlap count, and the row **count** is `min(pool, limit)` either way. The **order** differs, and under truncation a different order means a different returned **set**. At a top-*k*, at a token budget, or at any `[:n]`, *which* beliefs you get depends on whether this lane ran. The [#1434](https://github.com/robotrocketscience/aelfrice/issues/1434) fixture verified this element for element: the counts were identical at every limit, the sets disagreed from limit 1 through 6, and they converged at 7. If you truncate, treat the selected set as dependent on the lane ([#1462](https://github.com/robotrocketscience/aelfrice/issues/1462)).

The lane needs no new table and no migration. It counts the fan inline over the query's own keys, and takes the logarithm in Python, because SQL `LN()` requires `SQLITE_ENABLE_MATH_FUNCTIONS` and the support matrix doesn't guarantee that option. The cost is at parity with the lane it replaces: 0.039 ms at p50 against 0.045 ms. Parity holds because `store_generation()` memoizes the count of active beliefs; recomputing that count for each query costs 1.315 ms, which dominates everything else. The lane is deterministic per #605: the activation sum iterates the entities in sorted key order, so two beliefs carrying the same entity set land on bit-identical activations.

Precedence (the first decisive tier applies): environment variable `AELFRICE_FAN_EFFECT=1`/`0` > explicit Python kwarg `use_fan_effect=<bool>` > default `false`. There is no TOML tier yet; one should arrive with any flip of the default. **The kwarg tier exists on `retrieve_v2()` and `retrieve_with_tiers()` only. `retrieve()` takes no `use_fan_effect` argument.** On the production entry point, the environment variable is therefore the only control. **The default stays off until the A/B runs.** The kill gate cleared, and the cost is lower than that of the lane this one replaces, but whether the reorder ranks *better* is a separate measurement. Flipping the default is an operator call.

### `exploration_enabled` / `exploration_cadence` / `exploration_slots`

One boolean and two integers, defaults `false` (until confidence moves, [#2042](https://github.com/robotrocketscience/aelfrice/issues/2042)) / `20` / `1` (v4.x+, [#1279](https://github.com/robotrocketscience/aelfrice/issues/1279), [#1294](https://github.com/robotrocketscience/aelfrice/issues/1294), [#1176](https://github.com/robotrocketscience/aelfrice/issues/1176) proposal 5). These keys give a **never-injected** belief a slot in the injected block on the first eligible turn after confidence moves and then on every *n*-th turn.

**The cadence counts the turns globally, across all sessions** ([#1294](https://github.com/robotrocketscience/aelfrice/issues/1294)). `fire_idx` is a monotonic counter at store level, held in `schema_meta`, so `exploration_cadence = 20` means one turn in twenty and the realised rate doesn't depend on how you segment your sessions. The value was **3** in #1279, when the counter counted per session: the index came from the session ring, which holds exactly one session, so it restarted constantly. A cadence of 20 then reached a firing turn on **8 of 956** turns for all time, and since the regime break of 2026-06-30, on **0 of 259** turns. The lane would have been enabled and would never have run.

> **Regime break for `exploration_events`.** The rows aelfrice wrote before #1294 drew `fire_idx` from the per-session sequence; the rows after #1294 draw it from the global sequence. The form of the seed derivation doesn't change: it is blake2b over `(scope_id, fire_idx, query)`. The two series are not comparable, and you **must not pool them**. #1016-B partitions the injection-pack series the same way. The rows describe themselves: an index from before #1294 restarts from a low value repeatedly, and an index from after #1294 never decreases.

The slot targets a loop the ranker cannot leave on its own: a belief that starts underranked is never retrieved, so it never earns evidence, so it stays underranked. That loop covers most of the store. On a live store of 44,586 beliefs, **37,489 active unlocked beliefs (84.1%) carry neither a `feedback_history` row nor an `injection_events` row**. Only **1,352 beliefs (3.0%) have ever been injected**.

On a firing turn the slot does three things:

1. It claims the next `fire_idx` at store level. The claim is a read-modify-write inside an immediate transaction, so two sister sessions sharing the store cannot receive the same index.
2. It draws from `MemoryStore.exploration_pool`, falling back to `MemoryStore.unseen_exploration_pool` when confidence has moved and no topic match remains unseen, with a seed derived from `(session, fire_idx, query)`.
3. It appends one `exploration_events` row, recording the seed, the candidate list, the drawn ids, **and the displaced ids**.

A single row therefore answers the question "why was this belief in my context?", and the counterfactual pack is reconstructable.

Three properties are contractual rather than incidental:

- **The slot substitutes, it never appends, and it accounts in tokens rather than slots.** A drawn belief can be longer than the hit it replaces, so a one-for-one swap would still grow the block. Instead, the slot frees at least as many tokens from the lowest-ranked non-locked tail as it spends, and when that tail cannot fund the draw it **skips the draw rather than growing the block**. A slot that grew the block would be a budget increase under a different name, and it would confound the coverage measurement the slot exists to produce.
- **The slot never displaces a user lock.** aelfrice injects L0 unconditionally, the pool already excludes the locks, and the displacement scan skips them. A pack holding only locks therefore produces no action rather than an eviction.
- **aelfrice records the exposure, and only the exposure that happened.** The substitution runs before the injection ledger, so an explored belief that reaches the model is recorded as injected like any other hit. A substitution without a record would leave the loop as closed as it was. One asymmetry to know about when you count: the `exploration_events` row is written when the draw is made, while the `injection_events` and `feedback_history` rows are written after the block ceiling has run. The drawn belief sits at the tail of the pack and the ceiling sheds the per-turn tail first, so on a block that overruns, the ledger can name a draw the model never saw. Measured at the shipped ceiling on a 60-lock / 20-core / 12-hit store (`scripts/measure_block_ceiling.py --exploration`), the emitted block was identical with the slot on and off at 5923 estimated tokens while the ledger still recorded one draw and one displacement, 0 of which reached the model. The row is kept deliberately: it is the replay record of the draw, and `derive_seed` is only auditable if every firing turn leaves one.
  <!-- derived: scripts/measure_block_ceiling.py#exploration_slot_block_tokens = 5923 -->
  <!-- derived: scripts/measure_block_ceiling.py#exploration_slot_drawn_emitted = 0 -->

The path is fail-soft end to end: any error in it, such as a pool query that raises, leaves the pack exactly as retrieval produced it. The path is deterministic per #605, since the same `(session, fire_idx, query, pool)` draws the same belief, and that is what makes the ledger replayable.

Precedence (the first decisive tier applies): environment variable `AELFRICE_EXPLORATION` / `AELFRICE_EXPLORATION_CADENCE` / `AELFRICE_EXPLORATION_SLOTS` > explicit Python kwarg > `[retrieval] exploration_enabled` / `exploration_cadence` / `exploration_slots` in `.aelfrice.toml` > store confidence movement (`MemoryStore.has_confidence_moved()` for `exploration_enabled`) > the defaults above. A cadence of `0` or less disables exploration; it does not raise.

**While confidence is unchanged, the default stays off; once confidence moves on evidence, the slot activates automatically unless explicitly disabled.** This slot is *not* a ranking change, and you must not run an A/B on it as one. Its outcome is the **coverage of the never-injected pool over time**, which you can count from `exploration_events` and `injection_events` without a judge and without a gold set. Count the join, not `drawn_ids` on its own: a draw the block ceiling deleted has a ledger row and no `injection_events` row, so `drawn_ids` alone over-counts coverage. The draw is deliberately **uniform**, because the A-Res weighting the original specification keyed on `scoring.uncertainty_score` is invalid: that function is the Beta *differential* entropy, which is `<= 0` on `[0, 1]`, so the reservoir key divides by zero. After either natural repair of the sign, that weighting is indistinguishable from a uniform draw at a total-variation distance of 0.0586.

### `utterance_prior_weight`

Float, default `0.0` (v4.x+, [#1174](https://github.com/robotrocketscience/aelfrice/issues/1174)). This key sets the weight of the **document prior for utterance against knowledge** in the L1 rerank. The prior is a term that doesn't depend on the query, and it demotes a belief that looks like *something someone said* rather than *something that is true*.

The prior is a naive-Bayes log-odds over two classes, which aelfrice reads directly from `ingest_log`: the transcript rows form one class, and the filesystem and git rows form the other. It therefore uses no hand labels and no embeddings. It targets a measured failure: the store ingests its own query log, so the nearest lexical neighbor of a query is frequently an earlier query.

The penalty is **log-additive, and aelfrice clamps it at 0**, so knowledge-shaped content stays neutral and the lane never promotes it. The rerank score is a log-domain quantity and routinely negative, so an unclamped term would reorder the documents the lane has no opinion about. `score()` returns a *mean* over the document's known stems rather than a sum, so the term doesn't scale with document length, which the per-field normalization of BM25F already handles. The lane is deterministic per #605, because the mean sums the stems in sorted order.

At `0.0` the lane short-circuits and **nothing reads the ingest log**, so the behavior is byte-identical to running without the flag. A malformed value falls through to `0.0`, and so does a negative value; neither inverts the lane. aelfrice builds the prior once per store and caches it.

Precedence (the first decisive tier applies): environment variable `AELFRICE_UTTERANCE_PRIOR_WEIGHT=<float>` > explicit Python kwarg > default `0.0`. There is no TOML tier yet. As with `use_fan_effect`, the kwarg tier exists on `retrieve_v2()` and `retrieve_with_tiers()` only: `retrieve()` exposes no `utterance_prior_weight` parameter and honors the environment variable alone, and passing that parameter to `retrieve()` raises `TypeError`.

**The default stays off until the W-sweep runs.** Proving that a non-zero weight ranks *better* needs a relevance gold set, and the store's observed-utility signal cannot supply one, because it holds 5 positives across 16,355 resolved `injection_events`. Score the sweep below the locked block: aelfrice injects the L0 locks ahead of the ranked candidates and never trims them, so a top-k metric measures the lock tier and stays constant in this weight.

### `bfs_enabled`

Boolean, default `false` at v1.3.0. This key toggles the L3 retrieval tier, a multi-hop BFS traversal of the graph.

When you enable the tier:
- If the adaptive expansion gate is also on (`expansion_gate_enabled = true`, the default), `retrieve_with_tiers()` runs BFS only when `should_run_expansion(query).run_bfs` is true (narrow queries with structural markers such as `#NNN`, `src/...` paths, `snake_case`/`camelCase` identifiers, or edge-type tokens, and `<= 80` whitespace tokens without a question-form prefix). Broad free-text queries skip L3 unless you set `expansion_gate_enabled = false`, `AELFRICE_NO_EXPANSION_GATE=1`, or `AELFRICE_FORCE_EXPANSION=1`.
- After aelfrice packs L0, L2.5, and L1, `retrieve()` walks the outbound edges from those seeds (except `SUPERSEDES`, which is traversed in reverse so a hit on a superseded belief surfaces its replacement).
- Each visited belief scores `product(BFS_EDGE_WEIGHTS[edge.type])` along its path.
- Four bounds apply: `max_depth=2`, `nodes_per_hop=16`, `total_budget_nodes=32`, and `min_path_score=0.10`.
- The edge-type weights (`BFS_EDGE_WEIGHTS` in `src/aelfrice/bfs_multihop.py`) move the frontier toward the decisional edges: SUPERSEDES 0.90, CONTRADICTS 0.85, DERIVED_FROM 0.70, IMPLEMENTS 0.65, SUPPORTS 0.60, TESTS 0.55, CITES 0.40, RELATES_TO 0.30, TEMPORAL_NEXT 0.25, POTENTIALLY_STALE 0.0 (marker edge skipped during traversal; demotion happens in `aelfrice.edge_rerank`).
- The BFS expansions append to the same packed output, consuming the same `token_budget` as the earlier tiers, in order of descending score.
- `RetrievalResult.bfs_chains` exposes the edge-type path that reached each L3 expansion.

When you disable the tier (the v1.3.0 default):
- L3 does not fire, and the output is byte-identical to the L0+L2.5+L1 baseline.

Precedence (the first decisive tier applies): environment variable `AELFRICE_BFS=1`/`0` > explicit Python kwarg > TOML > default `false`.

The flag ships default-OFF at v1.3.0, because nobody has calibrated the default edge weights from the literature against the v1.2 corpus. A v1.3.x patch might tune those weights again, and the default flips to on only once a benchmark confirms an uplift. For the full specification, including the limitation on temporal coherence, see [the BFS multi-hop design note](../design/bfs_multihop.md).

### `expansion_gate_enabled`

Boolean; defaults to `true` (#741). Enables the deterministic adaptive expansion gate (`aelfrice.expansion_gate.should_run_expansion`) that decides whether L3 BFS (`bfs_enabled`) runs for a query. L0, L1, L2.5, and HRR-structural routing are unaffected.

The gate skips BFS (`run_bfs = False`, `LaneTelemetry.expansion_gate_skipped_bfs = True`) when any of three broad-query heuristics fires:
- **Length:** whitespace token count exceeds `BROAD_PROMPT_TOKEN_THRESHOLD` (`80`).
- **No structural markers:** query lacks `#NNN` issue refs, `src/`/`tests/`/`docs/`/`benchmarks/`/`scripts/` file paths, `snake_case` or `camelCase` identifiers, and edge-type names (`TEMPORAL_NEXT`, `DERIVED_FROM`, `CONTRADICTS`, `IMPLEMENTS`, `RELATES_TO`, `SUPERSEDES`, `RESOLVES`, `SUPPORTS`, `CITES`, `TESTS`).
- **Question-form prefix:** query starts with `what`, `why`, `how`, `which`, `who`, `tell me`, or `explain`.

Precedence (the first decisive tier applies): `AELFRICE_FORCE_EXPANSION=1` (always runs expansion) > `AELFRICE_NO_EXPANSION_GATE=1` (disables the gate) > TOML `[retrieval] expansion_gate_enabled = false` > heuristics (default `true`). Note that when `bfs_enabled` is off (the default), the gate has nothing to short-circuit.

### `use_bm25f_anchors`

Boolean, default `true` since v1.7.0 (#154 bench gate). This key enables the BM25F sparse-matvec L1 path, which adds anchor text to the belief content (#142) under Porter-stemmed FTS5 indexing.

When you enable the path (the v1.7.0+ default):
- L1 retrieval uses the BM25F implementation in `retrieval.py` (`BM25Index.build`), which indexes each belief's content together with incoming-edge `anchor_text` from `store.iter_incoming_anchor_text()` (the `anchor_text` column of edges targeting the belief in `edges`). Rows in `belief_entities`, source paths, and identifier captures do **not** enter the BM25F anchor stream.
- `LaneTelemetry.bm25f_used = True` for the call.
- The composition-tracker bench (#154) measured an uplift of **+0.6650 in normalized discounted cumulative gain at k (NDCG@k)** against the baseline with all the flags off. That bench ran on the lab fixture `tests/corpus/v2_0/retrieve_uplift/v0_1.jsonl`, which holds 30 rows in 6 categories.

When you disable the path:
- L1 falls back to the FTS5-BM25 path of v1.5 and v1.6, and `LaneTelemetry.bm25f_used = False`.

Precedence (the first decisive tier applies): environment variable `AELFRICE_BM25F=0`/`1` > explicit Python kwarg `use_bm25f_anchors=<bool>` > TOML `[retrieval] use_bm25f_anchors` > default `true`.

The BM25F path keeps its index in a sidecar file next to the database. At `SessionStart`, the hook starts a separate background process that builds the sidecar (#1513) and returns without waiting for it. The build runs alongside the time you spend typing, so it is a head start on the first prompt of the session rather than a step that finishes before it. When the build finishes first, your first prompt reads the sidecar instead of rebuilding the index, which is where the audit log showed the cost.

Three cases give up that head start, and they are not the same case:

- **A write to the store lands in between, or the background process fails.** The background build is finished or gone by the time your prompt arrives, so the prompt rebuilds the index on its own, exactly as it does without this feature.
- **You submit a prompt before the background build finishes.** Nothing coordinates the two: there is no build lock, no in-flight marker, and no check for a build already running. Your prompt starts its own full rebuild while the background build is still going, so two processes build the same index at the same time and contend for CPU and for the same SQLite database. Your prompt is therefore slower in this case than it is with the feature off, not merely no faster. How much slower is **not measured** — treat the magnitude as unknown.
- **The background process never starts.** Setting `AELF_NO_SIDECAR_WARM=1` stops it, and then every first prompt rebuilds the index as it does today. Set this if your sessions typically begin with an immediate prompt, since that is the case above.

Each background build records what it did in `hook_audit.jsonl` under the hook name `sidecar_warm`, so you can check whether the warm is running at all. That row obeys the hook-audit setting: if you set `AELFRICE_HOOK_AUDIT=0`, or `enabled = false` under `[hook_audit]`, the background process writes no row.

### `bm25_k3`

Float >= `0.0`, default `0.0` (#1166). Sets the Robertson–Walker query-term-frequency saturation constant `k3` on `BM25Index.score()`: each matched query term contributes `idf * (k3 + 1) * qf / (k3 + qf)`. At the default `0.0`, every repeated query term gets multiplier `1.0`, so repeating terms in the query (for example via `[user_prompt_submit_hook] conversation_aware_prompt_weight`) has no effect on L1 BM25F scores. Raising `bm25_k3` activates query-term-frequency weighting on the BM25F lane. Negative values clamp to `0.0`.

Precedence (the first decisive tier applies): environment variable `AELFRICE_BM25_K3=<float>` > explicit Python kwarg > TOML `[retrieval] bm25_k3` > default `0.0`.

### `use_heat_kernel`

Boolean, default `false` since #1162. This key enables the heat-kernel authority-scoring lane (#150).

#154 flipped this default to `true` at v2.1.0, once the #437 reproducibility-harness gate cleared 11/11, and it stayed at `true` for two minor versions. The lane is guarded on a `GraphEigenbasisCache` that is not stale, as well as on this flag, and nothing in the shipped pipeline constructs such a cache: `retrieve()` accepts a cache and defaults it to `None`, and only the tests pass one. The flag therefore advertised an active lane that could not fire. The flip back is inert rather than a ranking change, because every call already took the path with the heat kernel off.

A value of `true` is still the opt-in, and the lane is still connected, but the flag on its own does nothing. You must also pass an `eigenbasis_cache`. For whether the branch actually rewrote an ordering, read `LaneTelemetry.heat_used`; the flag cannot answer that question.

Precedence (the first decisive tier applies): environment variable `AELFRICE_HEAT_KERNEL=0`/`1` > explicit Python kwarg > TOML `[retrieval] use_heat_kernel` > default `false`.

### `use_hrr_structural`

Boolean, default `true` since the #154 composition tracker flipped the default, after the #437 reproducibility-harness gate cleared at 11/11. This key enables the HRR structural-query lane (#152). `retrieve_v2` connects the lane as a parallel routing branch, and per the specification that branch does not blend the lane with the textual lane. The lane is **live on the production `retrieve()` path** since the #1107 Phase-5 cutover. Before that cutover the resolver defaulted the lane to ON on `retrieve_v2`, which left it inert on the live hook path, because that path called the legacy `retrieve()`.

The lane is marker-routed. On a query without a marker, which is the shape of a free-text hook prompt, the lane falls through as a byte-identical no-op, so the graduation reaches only the callers that issue `<KIND>:<target_id>` queries. When the key is on, `retrieve_v2` parses the query for a structural marker before any other rewrite runs and before any lane fans out:

```
query string -> parse_structural_marker
              hit:  HRRStructIndex.probe(kind, target_id) -> RetrievalResult
              miss: textual lane (BM25F + heat-kernel + BFS)
```

A marker is a leading uppercase edge-type token, followed by `:` and a non-empty target belief id. The recognized kinds match `aelfrice.models.EDGE_TYPES`, and the current set is `SUPPORTS`, `CITES`, `CONTRADICTS`, `SUPERSEDES`, `RELATES_TO`, `DERIVED_FROM`, `IMPLEMENTS`, `TEMPORAL_NEXT`, `TESTS`, `RESOLVES`. Treat that constant as the source of truth. The match is case-sensitive, so `contradicts:b/abc` does not match and falls through to the textual lane on the literal string. aelfrice preserves whitespace inside the target, and strips leading and trailing whitespace on the query.

Examples:

| Query | Routes to | Returns |
|---|---|---|
| `CONTRADICTS:b/abc` | Structural lane | Beliefs whose outgoing edge of kind `CONTRADICTS` targets `b/abc`, ranked by HRR probe score |
| `SUPPORTS:b/xyz` | Structural lane | Beliefs that `SUPPORTS` `b/xyz` |
| `contradicts everything` | Textual lane | BM25 over the literal string |
| `CONTRADICTS: ` (empty target) | Textual lane; the regex rejects the marker | BM25 over the literal string |
| `CONTRADICTS:nonexistent_id` | Textual lane; the marker parses, but the probe finds no edges | BM25 over the literal string |

On a hit in the structural lane, the locked beliefs pin to the head of the result when `include_locked=True`, bypassing the budget as the existing public-API contract requires. aelfrice then appends the HRR-ranked beliefs in order of descending score until the token budget is exhausted, removing from the HRR tail any belief already in the locked set.

A long-running consumer can pass an explicit `hrr_struct_index_cache: HRRStructIndexCache | None` to pin a custom `dim` or `seed`. When `None` is passed, `retrieve()` and `retrieve_v2()` use a store-scoped `HRRStructIndexCache` constructed via `make_hrr_struct_cache(store, store_path=...)` (staying in memory for `:memory:` stores, and persisting to `.hrr_struct_index/` for non-ephemeral on-disk stores). The cache subscribes to the store's structural invalidation registry and stamps `struct_generation`, so structural belief/edge mutations drop the index while non-structural writes preserve it.

Precedence (the first decisive tier applies): environment variable `AELFRICE_HRR_STRUCTURAL=0`/`1` > explicit Python kwarg `use_hrr_structural=<bool>` > TOML `[retrieval] use_hrr_structural` > default `true`. The flip landed when the #437 reproducibility-harness reached 11/11 (see #154). For parity with the v2.0.x ranking, set the flag to `false`.

### `hrr_persist`

Boolean, default `true` (v3.0+, #698; wired into production retrieval in #1893). This key controls `is_hrr_persist_enabled()`, which is wired into `aelfrice.retrieval.make_hrr_struct_cache(...)`. When `HRRStructIndexCache` is constructed with both a `store_path` and `persist_enabled=True` (and the store is writable), it writes the built `(N, dim)` matrix to `<store_dir>/.hrr_struct_index/struct.npy` on the first build, along with the metadata blob `meta.npz` (stamped with `struct_generation` and `scope_id`), and on later cold starts reads the matrix with `np.load(..., mmap_mode='r')` (turning a ~38 s rebuild at N=50k into a ~1 s warm load per `docs/design/feature-hrr-integration.md`, written atomically via temp file + `os.replace`).

**Production reach:** `retrieve()` and `retrieve_v2()` (and therefore `aelf search` and the `UserPromptSubmit` hook) construct a store-scoped `HRRStructIndexCache` via `make_hrr_struct_cache(store, store_path=store.db_path)` whenever `store.db_path != ":memory:"` and either the structural-marker lane or `use_hrr_expand` fires with no explicit cache passed. Read-only store handles (`store.read_only=True`) warm-load an existing `.hrr_struct_index/` without writing to disk. Non-structural mutations (`bump_posterior`, `clear_lock`, `soft_delete_belief`, etc.) do not bump `struct_generation` or delete the persisted blob; structural mutations (`insert_belief`, `delete_belief`, `insert_edge`, `delete_edge`, etc.) bump `struct_generation` and invalidate both the in-memory and on-disk index so cross-process readers rebuild cleanly. Both `aelf doctor` (`_diagnose_hrr_persist`) and `aelf status` (`_format_hrr_persist_status_line`) pass `persist_enabled=is_hrr_persist_enabled(...)`, so they honor `AELFRICE_HRR_PERSIST`, `[retrieval] hrr_persist`, and the ephemeral-path check below.

**Automatic disable on an ephemeral path** (#695). When the store root resolves under `/tmp/`, `/var/tmp/`, `/dev/shm/`, or `/run/`, the cache treats persistence as `false` and logs this line once per process:

```
aelfrice: HRR persistence disabled on ephemeral path <path>; set AELFRICE_HRR_PERSIST=1 to force.
```

To override the automatic disable, set `AELFRICE_HRR_PERSIST=1`. The TOML key cannot override it, because the TOML file lives at the store root and that root is the path the cache checks, so the environment variable is the only override.

Precedence in `make_hrr_struct_cache` / `HRRStructIndexCache` (the first decisive tier applies): environment variable `AELFRICE_HRR_PERSIST` > explicit `persist_enabled=<bool>` on `HRRStructIndexCache(...)` > TOML `[retrieval] hrr_persist` (only when resolved via `is_hrr_persist_enabled()` / `make_hrr_struct_cache()`) > default `true`. For `AELFRICE_HRR_PERSIST`, a truthy `"1"`/`"true"`/`"yes"`/`"on"` forces persistence on, and a falsy `"0"`/`"false"`/`"no"`/`"off"` disables it. A non-boolean TOML value traces to stderr and falls through to the default.

**When to disable.** The opt-out exists for two cases. The first is a deployment with limited disk space: the blob on disk is 8·N·dim bytes, so at the default dim=512 it is ~41 MB at N=10k and ~200 MB at N=50k, and with the dim=2048 option it is ~800 MB at N=50k. Federation over several stores raises the total further. The second case is a read-only filesystem. You can read the cache's env/path state in `aelf doctor` (`hrr.persist_enabled`) and `aelf status` (`hrr.persist_state`).

### `use_type_aware_compression`

Boolean, default `true` since #769 (v2.1+, #434). This key populates `RetrievalResult.compressed_beliefs` with one rendering per belief, and `belief.retention_class` selects the rendering:

| Retention class | Locked | Unlocked | Notes |
|---|---|---|---|
| `fact` | verbatim | verbatim | Stable codebase state. |
| `snapshot` | verbatim | **headline** | First sentence (split outside ``` fences) + `…`. |
| `transient` | verbatim | **stub** | `[stub: belief={id} class=transient]` marker; full text via `store.get_belief(id)`. |
| `unknown` | verbatim | verbatim | Migration safety. |

The compression is pure and deterministic: it reads no store, no clock, no environment variable, and no random source. The `compressed_beliefs` field is parallel to `beliefs`, with the same length and order. For the raw belief, read `.beliefs[i]`; for the compressed rendering, read `.compressed_beliefs[i].rendered`.

**Current production reach:** nothing outside `src/aelfrice/retrieval.py` reads `RetrievalResult.compressed_beliefs`, so no hook or CLI command emits a stub or headline from this key. The `UserPromptSubmit` and `PreToolUse` hooks pass their own `belief_cost_fn`, which overrides compressed costing inside `retrieve_with_tiers()`, and `context_rebuilder.py` charges compressed cost only on standalone `rebuild_v14()` when enabled while rendering each belief's full content. Prompt-hook shortening is instead governed by `[user_prompt_submit_hook] kind_compression` (#2038).

The key is enabled by default, and `compressed_beliefs` is then parallel to `beliefs`, with the same length and order. For v2.x parity on `retrieve_v2()`, set the environment variable or the TOML key to `false`; `compressed_beliefs` is then empty, and the pack accounts in the raw `_belief_tokens` (unless a caller supplies `belief_cost_fn`).

Precedence (the first decisive tier applies): environment variable `AELFRICE_TYPE_AWARE_COMPRESSION=0`/`1` > explicit Python kwarg `use_type_aware_compression=<bool>` > TOML `[retrieval] use_type_aware_compression` > default `true`. The default flipped to on in #769, after the A2 and A4 bench gates (`docs/design/feature-type-aware-compression.md` §"Bench-gate / ship-or-defer policy") cleared on the lab-side `compression_a*` corpora. This key composes with `use_intentional_clustering` since #878.

### `use_max_coverage_pack`

Boolean, default `false` (#1176 proposal 2). Replaces `use_intentional_clustering` with budgeted maximum coverage over query terms when packing L1 hits; takes precedence over `use_intentional_clustering` when both are true.

Precedence (the first decisive tier applies): `AELFRICE_MAX_COVERAGE_PACK=1`/`0` > explicit Python kwarg > TOML `[retrieval] use_max_coverage_pack` > default `false`.

### `use_hrr_expand`

Boolean, default `false` (#981). Enables additive single-hop HRR vocabulary-bridge expansion from packed L1 seeds before BFS.

Precedence (the first decisive tier applies): `AELFRICE_HRR_EXPAND=1`/`0` > explicit Python kwarg > TOML `[retrieval] use_hrr_expand` > default `false`. Note that `retrieve()` passes `use_hrr_expand=False` above the TOML tier, so on the hook and CLI `retrieve()` path only `AELFRICE_HRR_EXPAND=1` reaches the lane; `[retrieval] use_hrr_expand = true` reaches `retrieve_v2()` directly.

### `temporal_half_life_seconds`

Float > `0.0`, default `604800.0` (7 days, #473). Sets the temporal-decay half-life (`2 ** (-age_seconds / half_life)`) in seconds. Non-positive or non-numeric values fall through to the next tier.

Precedence (the first decisive tier applies): `AELFRICE_TEMPORAL_HALF_LIFE_SECONDS=<float>` > explicit Python kwarg > TOML `[retrieval] temporal_half_life_seconds` > default `604800.0`.

### `use_gamma_posterior_temperature`

Boolean, default `false` (#796). Replaces the default log-additive `partial_bayesian_score` L1 reranker with `gamma_posterior_score` (`T = 1.0`). Mutually exclusive with `use_zeta_posterior_rerank` (`retrieve()` raises `ValueError` if both resolve true).

Precedence (the first decisive tier applies): `AELFRICE_USE_GAMMA_POSTERIOR_TEMPERATURE=1`/`0` > explicit Python kwarg > TOML `[retrieval] use_gamma_posterior_temperature` > default `false`.

### `use_zeta_posterior_rerank`

Boolean, default `false` (#817 / #800). Replaces the default L1 reranker with the sigmoid-bounded `zeta_posterior_score`. Mutually exclusive with `use_gamma_posterior_temperature`.

Precedence (the first decisive tier applies): `AELFRICE_USE_ZETA_POSTERIOR_RERANK=1`/`0` > explicit Python kwarg > TOML `[retrieval] use_zeta_posterior_rerank` > default `false`.

### `use_temporal_spine` / `temporal_spine_budget`

v4.0.0+ (#1064). Defaults `true` and `32`. These two keys control the
temporal-spine retrieval lane, an additive source of candidates after
L1. The lane traverses the chronological `TEMPORAL_NEXT` chains from the
top-5 packed L1 seeds, in both directions, at depth 1, and appends the
neighbors without displacing L1 before the packing. The mechanism
complements lexical matching: a gold belief that shares no salient term
with the question becomes reachable through its chronological adjacency
to a belief that does match.

A no-op guard applies, so a store with zero `TEMPORAL_NEXT` edges gets
byte-identical output at ~zero cost. Precedence: the
`AELFRICE_TEMPORAL_SPINE` / `AELFRICE_TEMPORAL_SPINE_BUDGET` environment
variables → the explicit kwarg → TOML → the default. The default is
**ON** since the #1107 Phase-2 cutover, so the lane is live on the
production `retrieve()` hook path, not only on `retrieve_v2`. That
cutover followed every pre-registered gate in
[the temporal-spine feature design note](../design/feature-temporal-spine.md).
To opt out, set `AELFRICE_TEMPORAL_SPINE=0` or `[retrieval]
use_temporal_spine = false`.

### Placeholder flags

#154 reserves `use_signed_laplacian` and `use_posterior_ranking`, and neither one's lane has shipped. `warn_placeholder_flags()` recognizes both, so writing either in `.aelfrice.toml` raises no error. Setting either to `true` prints one notice to stderr (not a Python deprecation warning) and does nothing else. Source of truth: `PLACEHOLDER_FLAGS` in `src/aelfrice/retrieval.py`.

## `[ingest]` (v4.0.0+)

### `write_temporal_spine`

Default `true` since the writer flip of v4.0 (#1064). To opt out, set
`AELFRICE_TEMPORAL_SPINE_WRITE=0` or this key to `false`. Every belief
insert links that belief to the previous belief in the same session with
a `TEMPORAL_NEXT` edge, in `created_at` order, with insertion order
breaking a tie. Those edges form the per-session temporal spine that the
`use_temporal_spine` retrieval lane traverses. That lane is default-on
since the #1107 Phase-2 cutover, so a fresh install writes the spine and
reads it end to end.

The writer adds one edge per belief, at O(1) per insert, and the write
is idempotent. The opt-out path is byte-identical to the path today. For
an existing store that predates the writer, `aelf spine backfill` builds
the chains; it is idempotent and supports `--dry-run`. `aelf doctor`
reports whether the spine is present, along with the edge count. The
`AELFRICE_TEMPORAL_SPINE_WRITE` environment variable overrides this key.

### `capture_print_mode`

Default `false` (#1634). aelfrice does not capture a headless host session:
one started with `claude -p`, or by an app built on the Agent SDK. Its
prompts are scripted, often by an evaluation harness that runs the same
prompt in many sessions, so storing them as user text would count one
scripted run as many independent sessions of corroboration.

aelfrice recognizes a headless session by the entrypoint the host records
for it. The headless entrypoints are `sdk-cli`, `sdk-ts`, and `sdk-py`.
Interactive entrypoints, such as `cli`, `claude-vscode`, `remote`, and
`claude-desktop`, are captured as before.

- `ingest_jsonl` (and so `aelf ingest-transcript`) skips a session-log
  record whose `entrypoint` is headless, and counts it as a skipped line.
  A log from a host that writes no `entrypoint` is ingested as before.
- The transcript logger records neither the prompt nor the reply when the
  hook's `CLAUDE_CODE_ENTRYPOINT` is headless, or when `codex exec` started
  the Codex turn. The logger does not use
  `CLAUDE_CODE_SESSION_ATTENDED`, because the host also sets it to `0` for
  background, daemon, and teammate sessions.

The entrypoint is the host's label. A process started inside a host
session can inherit that session's label. On a non-interactive start
(`-p` or `--print`, for example, or output that is not a terminal), the
host turns an inherited `cli` into `sdk-cli`, but keeps an IDE, desktop,
or `sdk-*` label. So `claude -p` run from a terminal session is skipped,
but `claude -p` run inside an IDE or desktop session can keep that
session's label and be captured. An interactive session started from an SDK process can keep
`sdk-*` and be skipped. If your setup does either, set the override that
matches what you want.

Codex runs hooks with the environment it was started in, so a `codex exec`
run started from an interactive Claude session carries that session's
`cli` label. If you start Codex, or any other host, from a script or a
manager session, set `CLAUDE_CODE_ENTRYPOINT=sdk-cli` in the environment
you start it with. This works on a host that passes its environment to its
hooks, as Codex does.

Without that label, the transcript logger reads the Codex session's rollout
file, at the payload's `transcript_path`, when a prompt arrives. Codex
0.173.0 and later record how each turn started: the turn's `task_started`
record carries a `turn_trigger`, which is `exec` for a turn that `codex
exec` or `codex exec resume` submits and `user` for one you type. The logger
skips the prompt when its own turn says `exec`, and skips the reply only
when it skipped that turn's prompt. Because the turn decides, resuming an
exec session in the terminal is captured as before. The logger reads only
an absolute path to a regular file whose first line names the hook's
session, and only the last 1 MiB of it.

The logger captures the turn when it finds no such record: on Codex before
0.173.0, for a run with no rollout file, such as `codex exec --ephemeral`,
and if Codex has not yet written the turn's start when the prompt arrives.
The entrypoint label covers those cases.

This covers those two capture paths only. The memory-mirror hook doesn't
check the entrypoint, and the commit-ingest git hook stores nothing.

If you drive aelfrice through the host's SDK on purpose, set this key to
`true`, or set `AELFRICE_CAPTURE_PRINT_MODE=1`. The environment variable
overrides this key. The transcript logger reads this key from the
session's working directory; `aelf ingest-transcript` reads it from the
directory you run the command in. A value that is not `true` or `false`,
or an `.aelfrice.toml` that does not parse, reads as the default, so a
headless session is skipped. Bytes that are not valid UTF-8 are replaced
before the file is parsed. Only an unexpected error, such as a failed import, makes the
logger record the turn instead.

### `log_reworded_support`

Default `false` (#1650). When you turn it on, transcript ingest
(`ingest_jsonl`, which `aelf ingest-transcript` and the transcript hooks
use) checks each sentence you typed against the beliefs it might
restate in other words, and logs every match. It only logs. It writes no
`SUPPORTS` edge, changes no belief's confidence, and records no feedback.
The log exists so the matcher's precision can be measured before any
match is applied.

A match is logged when all of these hold:

- The sentence's `ingest_log` row is a transcript row with the role
  `user`. Assistant turns and turns with any other role are never checked.
- The sentence has a session. The matched belief was not created in that
  session, because restating something in the same conversation is not
  new evidence.
- The matched belief was created before you typed the sentence, by the
  turn's own timestamp. A sentence typed before a belief existed can't
  confirm it, so ingesting an old transcript logs nothing for newer
  beliefs.
- The matched belief is not one of yours: its origin is not
  `user_stated`, `user_corrected`, `user_validated`, or `user_transcript`.
- The reworded-restatement matcher (`aelfrice.reworded_restatement`)
  finds one sentence of the belief that your sentence restates.

aelfrice checks at most 20 candidate beliefs per sentence: those that
contain every content word of your sentence, ranked by BM25. The search
reads each belief as stored, so a belief whose words are written in
fullwidth letters or split by an invisible character, such as a soft
hyphen or zero-width space, is not checked. Each match
becomes one row in the `belief_support_evidence` table, with the matched
sentence's index and text, your sentence's session and `ingest_log` id,
and `applied` set to 0. When the log is on, `aelf doctor` shows how many
rows it holds.

The check runs after each turn is saved. If it fails, aelfrice prints one
line to stderr and keeps the turn; ingest never fails or rolls back
because of it. Its cost depends on how many beliefs hold every word of
your sentence. The cap of 20 bounds how many beliefs are matched, but the
search still ranks every belief that holds the words. On synthetic
stores of 10,000 beliefs:

| Store | Check alone, median (p99) | Whole user turn, median: off, on |
|---|---|---|
| Mostly rare words (the benchmark default) | 0.7 ms (1.6 ms) | 0.8 ms, 1.6 ms |
| 30 common words, 4-word sentences | 4.5 ms (6.3 ms) | 0.7 ms, 5.5 ms |

With the log off, ingest resolves the setting once per run and adds no
per-turn work. To measure your own setup, run `uv run python
benchmarks/supports_log_latency.py`; add `--vocabulary 30 --uniform
--turn-words 4` for the second row.

To turn it on, set this key to `true`, or set
`AELFRICE_LOG_REWORDED_SUPPORT=1`. The environment variable overrides
this key in both directions. A value that is not `true` or `false`, or an
`.aelfrice.toml` that does not parse, reads as the default.

### `log_user_reworded_support`

Boolean, default `false` (#1966). When enabled, user-origin transcript ingest checks each new user sentence against earlier user-origin correction/requirement/preference rules and logs paraphrase/rewording support into `belief_support_evidence` (`kind = "user_rule_paraphrase"`, `applied = 0`, log-only under ADR 0017). Set to `true` or set `AELFRICE_LOG_USER_REWORDED_SUPPORT=1` to enable. The environment variable overrides this key in both directions.

## `[relationship_detector]` (v4.x+)

The deterministic contradiction detector (#201 / #988). Two consumers read
this section, and they are **not** equivalent, so this document gives the
reach of each key. The consumers are:

* the **ingest write path**. It runs on every ingested turn and inserts
  `CONTRADICTS` edges. `auto_detect` gates it completely.
* the **audit commands**. `aelf doctor --relationships` prints a read-only
  report, and `aelf doctor --detect-stale` writes `POTENTIALLY_STALE` edges.
  Both run on demand, and both ignore `auto_detect`.

| Key | Type | Default | Ingest write path | `aelf doctor` audits |
|---|---|---|---|---|
| `auto_detect` | bool | `false` | **honored** — the on/off switch | Not read; the flag gates ingest only |
| `jaccard_min` | float `[0.0, 1.0]` | `0.4` | **honored** (since [#1299](https://github.com/robotrocketscience/aelfrice/issues/1299); ignored without warning before that) | **honored**; `--relationships-jaccard` overrides it |
| `confidence_min` | float `[0.0, 1.0]` | `0.5` | **honored** (since #1299; ignored without warning before that) | **honored**; `--relationships-confidence` overrides it |
| `max_candidate_pairs` | int `>= 1` | `5000` | **honored** (since #1299; ignored without warning before that) | **honored**; `--relationships-max-pairs` overrides it |
| `residual_overlap_min` | — | `0.4` | **No TOML key** — nothing parses it | **No TOML key** |
| `max_edges_per_belief` | — | `8` | **No TOML key** by design (the Exp-48 write gate takes a caller kwarg only) | Not applicable; the audits never write `CONTRADICTS` |

The section therefore still doesn't mean exactly one thing for every key. The
last two rows are module constants with no configuration surface. #1299
changed one thing: the three keys that *do* parse now reach the path that
mutates the graph, where before #1299 they reached only the read-only audit.

`auto_detect` resolves in this order: environment variable > TOML > the
default of off. `AELFRICE_AUTO_RELATIONSHIPS` (`1`/`true`/`yes`/`on` against
`0`/`false`/`no`/`off`) overrides the file. The three thresholds have no
environment override.

The default of off is important, because a fresh install writes no semantic
edges. Once you turn `auto_detect` on, every ingested turn runs an
incremental contradiction audit over the beliefs that turn inserted. A value
of the wrong type falls back to the default and writes a trace to stderr; it
never raises.

## `[hook]`

### `used_memory_capture`

Boolean, default `false` (`AELFRICE_USED_MEMORY_CAPTURE=1` overrides).

Opt-in capture-only instrumentation for agent-reported used belief IDs (#1236, Core #5 Q1/Q2). When `true`:

- `UserPromptSubmit` (`<aelfrice-memory>`) and `SessionStart` (`<aelfrice-baseline>`) blocks include a concise instruction asking the model to end its reply with `AELF-USED: <comma-separated ids>` (or `AELF-USED: none`). Subagent PreToolUse blocks (`<aelfrice-worker-context>`) do not carry this instruction.
- Because the `Stop` hook runs after the assistant response has streamed, the trailing `AELF-USED:` line is user-visible while this flag is enabled. `AELF-USED:` lines are filtered out of belief ingestion.
- On `Stop`, aelfrice extracts the trailing `AELF-USED:` line from `last_assistant_message` or the host transcript and logs turn compliance metrics (`marker_present`, `reported_ids_json`, `shown_ids_json`, `fabricated_ids_json`, and `all_injected_reported`) to `used_memory_reports`. It leaves legacy `injection_events.referenced` and belief posteriors (`alpha`/`beta`) untouched.

`AELFRICE_USED_MEMORY_CAPTURE` (`1`/`true`/`yes`/`on` vs `0`/`false`/`no`/`off`) overrides the TOML setting.

## `[hook] provenance_render` (v4.x+)

This key adds trust-tier grouping and evidence attributes to each turn's
injected block (#1326, decomposed from #1177 proposal 18).

With the key off, every belief renders as `<belief id="…" lock="user|none">`,
plus the `speculative="1"` marker from #1171. With the key on, aelfrice groups
the block:

| Section | Membership | What the framing tells the model |
|---|---|---|
| `<user-locked>` | `lock_level == 'user'`, whatever the origin | Standing instructions; verify factual claims against the project first |
| `<observed>` | `user_stated`, `user_corrected`, `user_validated`, `user_transcript`, `document_recent` | Recorded from what the user said, or from what the repo contains; weigh by `n` and `mu` |
| `<inferred>` | `agent_inferred`, `agent_remembered`, `speculative`, `unknown` | The system's own hypotheses; check them, and never treat them as fact |

A non-locked line gains four attributes: `origin`, `n` (= `alpha + beta`),
`mu` (the posterior, to 3 decimal places), and `seen` (the corroboration
count). Every value is already on the belief object at render time, so this
key adds no query. A measurement on a live pack found all four attributes
populated on 74 of 74 retrieved hits.

`n` is the attribute that matters. `mu = 0.6 at n = 2` is byte-identical to
`mu = 0.6 at
n = 200` at every scoring site. The spread is not academic: one live
pack carried 25 distinct `n` values, from 1.6 to 363.2, across 74 hits. A
ranker has to collapse that spread, but a model that sees the number can
weigh it against the question you asked.

Membership is a **total** function of `lock_level` and `origin`, and every
`models.ORIGIN_*` constant has a classification. An unrecognized origin falls
back to `<inferred>` rather than being dropped. That direction is deliberate:
nobody classified such an origin, so nobody established its trustworthiness.
A test enumerates the constants from `models`, so a new origin without a
classification fails the suite.

The default of off is important. The framing header is validated wording
(rule-compliance 0/3 → 5/5), and this key, when on, changes every belief line.
`AELFRICE_PROVENANCE_RENDER` (`1`/`true`/`yes`/`on` against `0`/`false`/`no`/
`off`) overrides the file. A value of the wrong type, or a malformed value,
degrades to off and writes a trace to stderr. Neither one raises.

## `[hook] summary_line` (unreleased)

This key shows a one-line summary in the Codex UI each time the SessionStart
hook runs (#1812). It has no effect on the `claude` host, whose status line
already shows that aelfrice is running.

Codex adds the plain text that a hook prints to the model's context, and it
doesn't show that text to you. With this key on, the SessionStart hook prints
JSON instead. The `hookSpecificOutput.additionalContext` field carries the same
text the model got before, and the `systemMessage` field carries one line,
which Codex shows as a warning:

```text
aelfrice: 37 beliefs injected (37 locked)
```

The first number counts the distinct beliefs the hook gave the model, and the
second counts how many of them you locked. On a fresh session those are the
beliefs in the baseline block, the ones the hook's audit row records. After
Codex compacts the context, the hook also writes a rebuild block, and the line
counts its beliefs too. A belief that both blocks show counts once. When the
store has nothing to inject, the line reads `aelfrice: ran, nothing injected`.

When the hook fails, for example because it can't read the store, the line
names the error type instead, such as `aelfrice: hook failed (DatabaseError)`,
and the traceback goes to the hook's stderr. When the hook fails after it
wrote beliefs, the line keeps their count and adds the failure:
`aelfrice: 2 beliefs injected (2 locked); hook failed (RuntimeError)`.

The hook knows it runs under Codex from the `--host codex` argument that
`aelf setup --host codex` adds to the SessionStart command. A `hooks.json`
written by an earlier release has no such argument, so run
`aelf setup --host codex` again, then approve the changed entries with
`/hooks` in a Codex session.

The default of off is important: with the key off, the hook's stdout is byte
for byte what it was before this key existed. `AELFRICE_HOOK_SUMMARY_LINE`
(`1`/`true`/`yes`/`on` against `0`/`false`/`no`/`off`) overrides the file.
A Codex handler has no field for environment variables
([Codex hooks](https://developers.openai.com/codex/hooks)), so the variable
takes effect only when it's in the environment Codex starts the hook with. The
hook looks for this file from the session's working directory up. A value of
the wrong type counts as off, and the hook never fails on it.

## `[feedback]`

### `restatement_boost`

Boolean, default `false` (`AELFRICE_FEEDBACK_RESTATEMENT_BOOST=1` overrides).

When `true`, restating an existing active, unlocked memory in a new session raises its confidence by `+0.5` once per new session. Only user-originated restatements qualify: explicit remember commands (`aelf remember`, `aelf lock`, or MCP remember) and user transcript turns. Assistant turns, commit scans, filesystem scans, wonder ingests, mirror re-ingests, same-session repeats, and retired-belief revivals never trigger a boost. Each boost writes an earned `feedback_history` row with `source = "restatement:<session_id>"`.

Precedence (the first decisive tier applies): environment variable `AELFRICE_FEEDBACK_RESTATEMENT_BOOST` (`1`/`true`/`yes`/`on` or `0`/`false`/`no`/`off`) > TOML `[feedback] restatement_boost` > default `false`.

### `sentiment_spread`

Boolean, default `false` (`AELFRICE_FEEDBACK_SENTIMENT_SPREAD=1` overrides).

When `true`, prose sentiment feedback from `UserPromptSubmit` shares its single 1-unit budget (`abs(valence)`) across the prior turn's unlocked shown memories and their direct 1-hop outbound non-onboard neighbors (`writer IS NOT 'onboard'`). Each neighbor accumulates the signed net weight `EDGE_VALENCE[edge.type] * (alpha / (alpha + beta))` across qualifying outbound edges, clamped to `[-1.0, 1.0]`, skipping net weights with magnitude below `0.05` (including opposite-sign cancellations), locked or retired neighbors, and beliefs already in the shown pack. `CONTRADICTS` edges invert the sign of the applied delta. Total absolute applied evidence across direct receivers and 1-hop neighbors remains capped at `abs(valence)`, and spread never walks past 1 hop. Applies to praise by default and to complaints when `sentiment_negative` is also `true`.

Precedence (the first decisive tier applies): environment variable `AELFRICE_FEEDBACK_SENTIMENT_SPREAD` (`1`/`true`/`yes`/`on` or `0`/`false`/`no`/`off`) > TOML `[feedback] sentiment_spread` > default `false`.

## `[implicit_feedback]` (v1.6.0+)

This table controls the feedback from retrieval exposure. The queue records
which beliefs a `retrieve()` call surfaced, and `aelf sweep-feedback` reports
on that queue. **Since
[#1162](https://github.com/robotrocketscience/aelfrice/issues/1162)
the sweep is audit-only and writes nothing.** No `alpha` value moves,
aelfrice writes no `feedback_history` row, and no queue status changes.
`epsilon` and `grace_window_seconds` therefore shape only what the audit
*reports*; neither can alter a posterior. Turning implicit exposure back into
real feedback is a separate proposal, and these keys cannot do it.

All three keys resolve in this order: **environment variable > explicit
kwarg > TOML > default**. The **environment** and **TOML** tiers are
fail-soft: each discards a value it cannot use, and the next tier decides.
Exactly one case reports itself. A malformed **environment variable** for
`epsilon` or `grace_window_seconds` prints an
`aelfrice implicit_feedback: ignoring …` trace to stderr before it falls
through. Every other rejection at those two tiers is silent, including a TOML
value of the wrong type for any of the three keys.

`[implicit_feedback]
epsilon = "0.1"` (quoted, therefore a string) resolves to `0.05` with no
message at all, and `AELFRICE_IMPLICIT_FEEDBACK_ENQUEUE=enabled` resolves to
`false`. Check the resolved state, and don't read the absence of a warning
as acceptance.

The **explicit kwarg** tier is the exception: it is strict rather than
fail-soft, and it never falls through. A value that doesn't match the
declared type raises `TypeError` at the call site instead of deferring to
TOML. `grace_window_seconds` takes an `int`, `epsilon` takes a `float` or an
`int`, and `enqueue_on_retrieve` takes a `bool`. The two numeric keys reject
`bool`, as their TOML tiers already do; without that rejection,
`resolve_epsilon(True)` would be an exploration rate of 100%, and
`resolve_grace_seconds(True)` would be a window of one second. Pass a value
that already has the correct type: the tier also rejects a string that parses,
such as `resolve_grace_seconds("900")`.

The type check runs **before** the environment tier, so it holds even when an
environment variable would have decided the value. Only the check moves
earlier; the environment tier still has the higher precedence, and a
correctly typed kwarg still loses to it. A check inside the kwarg branch would
make the same bad call raise on a machine where the variable is unset, and
pass in silence on a machine where it is set.

The split is deliberate. The environment and TOML tiers carry the
configuration you write, and a typo there must not stop a session, so those
tiers discard the value and continue. The kwarg comes from the calling code,
where a discard would hide the caller's bug behind whatever the next tier
returned.

### `enqueue_on_retrieve`

Boolean, default `false` since
[#1162](https://github.com/robotrocketscience/aelfrice/issues/1162). The key
has existed since `v1.6.0+` (#191/#256), and its default was `true` through
v4.2. When the key is true, every `retrieve()` call
writes one queue row per surfaced belief.

The default was `true` on this reasoning: the queue is additive, and nothing
reads a row until the sweeper runs. That held only because the sweeper is a
manual command that nothing schedules, which is a fact about deployment
rather than a property of the design, so real stores collected six-figure row
counts. The key was also a second route to the posterior bump, default-on and
carrying no flag, and
[#1086](https://github.com/robotrocketscience/aelfrice/issues/1086) had
already turned that bump off when it decided that retrieval exposure is
deliberately not evidence.

Leave the key off unless you are measuring exposure specifically. The
environment variable `AELFRICE_IMPLICIT_FEEDBACK_ENQUEUE` accepts
`1`/`true`/`yes`/`on` and `0`/`false`/`no`/`off`, and **only** those values.
It discards anything else without a warning, including a near-miss such as
`enabled` or `y`, and the next tier then decides. `…ENQUEUE=enabled`
therefore resolves to `false`, not to `true`.

### `epsilon`

Float, default `0.05`. The **pre-#1162** sweeper would have added this
increment to `alpha` for each row. The audit reports
`alpha_withheld = would_apply *
epsilon`, so this key scales a reported total and nothing else. A negative
value clamps to `0.0`. The environment variable is
`AELFRICE_IMPLICIT_FEEDBACK_EPSILON`, and the CLI option is
`aelf sweep-feedback --epsilon`.

### `grace_window_seconds`

Integer, default `1800` (30 min). A queue row becomes eligible only when
`enqueued_at + grace_window_seconds <= now`, so a wider window moves rows out
of the eligible count and into `pending_in_grace`. This key sets the
*eligibility* only. The cancellation check that follows spans
`[enqueued_at, now]`, the whole life of the row rather than only the grace
window, so an explicit correction arriving long after the window still counts
as a signal that would have cancelled the row. The environment variable is
`AELFRICE_IMPLICIT_FEEDBACK_GRACE_SECONDS`, and the CLI option is
`aelf sweep-feedback --grace-seconds`.

### Draining a queue of collected rows

A store that ran with the old default carries rows the audit-only sweeper
cannot act on. `aelf sweep-feedback --gc` deletes the `status='enqueued'` rows
**that the same run reported on**, so `--limit` bounds the report and the
deletion together. The command leaves the rows past that limit alone and
reports them separately, and it never touches a row that is already
`applied` or `cancelled`, since those rows are the record of the sweeps that
did run.

## `[rebuilder]` and `[rebuild_floor]` (v1.7+)

A malformed value in either section falls back to the field's default and writes an `aelfrice rebuilder: ignoring …` trace to stderr. A malformed value is one of the wrong type, out of range, or an unrecognized strategy string. The rebuild never raises on a bad configuration value.

### `turn_window_n` / `trigger_mode` / `threshold_fraction`

- `turn_window_n`: positive integer, default `50`. Number of recent turns scanned by `aelf rebuild` and the rebuilder helpers.
- `trigger_mode`: string, one of `"manual"`, `"threshold"` (default), or `"dynamic"` (parked; raises in the hook path).
- `threshold_fraction`: float in `(0.0, 1.0]`, default `0.6`. Parsed and stored on `RebuilderConfig.threshold_fraction` as a calibration reference only; **no code reads this field** because the host's own `PreCompact` firing is the trigger gate.

### `token_budget`

Positive integer, default `4000` (v1.4+, updated #2024). Measured in estimated tokens of **4 characters each**, so the default `4000` corresponds to `16000` characters — the denominator `M` in `<retrieved-beliefs budget_used="N/M">`.

On both the post-compaction `SessionStart` (`source == "compact"`) rebuild path and the cadence-checkpoint path (`UserPromptSubmit` `<cadence-checkpoint>` and Stop-side cache):
- `token_budget` bounds the `<belief>` elements inside `<retrieved-beliefs>`, charging each belief at its full rendered `<belief>` line length (the XML element attributes, normalized content capped at 500/503 characters, closing tag, and trailing newline) rather than raw belief text alone.
- On `SessionStart` (`source == "compact"`), locks already emitted in `<aelfrice-baseline>` above the rebuild block are excluded from `<retrieved-beliefs>` so they are not repeated, and when any remaining locks alone exceed `token_budget`, the rebuilder keeps locks in render order up to the budget and emits one overflow pointer line pointing to `aelf locked`.
- Both `<aelfrice-rebuild>` (post-compaction `SessionStart`) and `<cadence-checkpoint>` (`UserPromptSubmit`) share the hook's 9,500-character stdout limit (`HOOK_PAYLOAD_CHAR_LIMIT`) with `<aelfrice-baseline>` / `<aelfrice-memory>` (on `UserPromptSubmit`, `token_budget` is additionally capped to the remaining room divided by 4). After trailing `<belief>` elements are cut to fit the remaining room, `budget_used="N/M"` is recomputed so `N` equals the summed length (newlines included) of the `<belief>` lines that remain.

Standalone `rebuild_v14()` defaults to the legacy content-length pack currency unless `rendered_line_budget=True` is passed.

### `query_strategy`

String, one of `"legacy-bm25"` or `"stack-r1-r3"`, defaulting to `"legacy-bm25"`. The default was `"stack-r1-r3"` from v3.0 (#718, PR #719) until #1501 reverted it.

| Value | Effect |
|---|---|
| `"stack-r1-r3"` (default v3.0 → #1501) | Runs the R1+R3 query-understanding stack: entity expansion, then per-store IDF clipping. See `aelfrice.query_understanding` for the contract of the rewriter. The stack raised recall only while the FTS5 MATCH was conjunctive. #1177 made that MATCH disjunctive, so the clip now deletes query terms and widens nothing. Measurement across that one commit, on the same 30-row labeled corpus: legacy-bm25 0.3006 → 0.9553, stack-r1-r3 0.5858 → 0.8229, uplift +0.2851 → −0.1324. On one store of 16,454 beliefs, the clip dropped 1,284 of the 1,859 terms that reached it over 200 in-domain queries. Those two measurements are the whole evidence base. Nobody has measured the behavior on a store of a different size or a different shape. |
| `"legacy-bm25"` (default) | Byte-identical to the v1.4 raw-BM25 path: the query reaches `retrieve()` unchanged. |

An unrecognized value traces to stderr and falls back to `"legacy-bm25"`.

**Scope:** `aelf rebuild` reads `[rebuilder] turn_window_n` and `token_budget`, then calls `rebuild_v14(recent, store, token_budget=budget)` directly, so `aelf rebuild` **ignores** `query_strategy` and always uses `"legacy-bm25"`. Only the hook rebuild paths (`PreCompact`, `SessionStart` `source == "compact"`, and cadence checkpoints) forward `query_strategy`.

### `[rebuild_floor] session`

Float ≥ 0, default `0.10` (v1.7+, #289 / #364). This key sets the minimum composite score for a session-scoped (L2) belief to enter the rebuilt block on the hook rebuild paths. The rebuilder skips a belief scoring below this floor and writes a `below_floor_session:…` reason tag in the rebuild log. To disable the floor and pack every session-scoped candidate, set the key to `0.0`.

### `[rebuild_floor] l1`

Float ≥ 0, default `0.40` (v1.7+, #289 / #364). This key sets the minimum composite score for an L1 / L2.5 belief to enter the block on the hook rebuild paths. The rebuilder skips a belief below this floor and writes a `below_floor_l1:…` reason tag. To pack every L1 / L2.5 candidate whatever its score, set the key to `0.0`.

`aelf rebuild` calls `rebuild_v14()` without `floor_session` or `floor_l1`, so it uses the function defaults `0.0` / `0.0` and ignores `[rebuild_floor]`.

The rebuilder rejects negative and non-numeric values, applies the default, and traces the rejection to stderr.

## `[rebuild_log]`

Controls the per-turn diagnostic log written to `rebuild_logs/<session-id>.jsonl` beside the store (#288, capped at 5 MiB per session file).

### `enabled`

Boolean; defaults to `true`. Set to `false` or export `AELFRICE_REBUILD_LOG=0` to disable `rebuild_logs/` writes. Precedence: `AELFRICE_REBUILD_LOG=0` > TOML `[rebuild_log] enabled` > `true`.

## `[phantom_generation]` (v3.6+)

Opt-in notes that flag a phantom-generation opportunity (#980). On every `UserPromptSubmit` turn, aelfrice determines deterministically whether the turn is a *phantom-generation opportunity*, and on such a turn it appends a short `<aelfrice-phantom-opportunity>` note to the injected context suggesting `/aelf:wonder`. Under the #605 determinism boundary, aelfrice only **flags** the opportunity: the LLM synthesis stays an action of the host agent, on the existing `/aelf:wonder` path, and aelfrice never dispatches an LLM. The default is off, and the lane is inert until you enable it.

One flag and one per-session budget cover three signals, which aelfrice combines with OR. The note's `reason` field names the signal that fired.
- **gap** — the prompt retrieved zero stored beliefs.
- **new_entity** — a *named* entity resolves to zero stored beliefs. A named entity is an identifier, a file path, a URL, an error code, a version, or a branch; a loose noun phrase is not.
- **contradiction** — a CONTRADICTS pair appeared after the per-session snapshot. The detector polls and then takes a set difference. This signal is inert unless the #988 semantic-edge substrate is also enabled to write the edges.

### `enabled`

Boolean, default `false`. This key is the top-level opt-in. Precedence (the first decisive tier applies): environment variable `AELFRICE_PHANTOM_GENERATION=1`/`0` (aelfrice normalizes the truthy and falsy values) > explicit Python kwarg > TOML `[phantom_generation] enabled` > default `false`. The resolver has the same shape as the `bfs_enabled` resolver, and a fresh install is unaffected.

### `max_fires_per_session`

Integer ≥ 1, default `3`. This key caps the **entries** emitted inside `<aelfrice-phantom-opportunity>` notes for each session (the counter increments once per entry, not once per note block, so one note carrying three entries consumes the whole default budget of `3`). All three signals share the cap, and the `session_ring` state tracks it. Each signal also removes its own duplicates, which stops the same opportunity from appearing twice inside one session; the deduplication key is the normalized prompt topic for gap, the entity string for new_entity, and the sorted pair of belief ids for contradiction. This key is TOML-only, with no environment override, matching the precedent of the cadence configuration.

### `auto_dispatch`

Boolean, default `false`. With `false` (the default) the note is passive: it states the opportunity, and you or the agent then decide what to do. With `true` the note instructs the agent to run the `/aelf:wonder` dispatch on the listed topics. This key is TOML-only.

aelfrice skips the trigger on a turn that the prompt-shape gate stopped (#674). The trigger is fail-soft end to end: any error produces no note, and no error breaks the hook. For the full specification, see [the phantom-opportunity trigger design note](../design/phantom_trigger_generation.md).

## `[phantom_promotion]` (v4.x+)

Opt-in, trigger-driven detection of a **promotion opportunity** for a phantom (#1132). This table is the promotion-side mirror of `[phantom_generation]`. On each `UserPromptSubmit` turn, aelfrice checks deterministically whether a phantom (`origin='speculative'`) has collected enough cross-session corroboration to be worth confirming, and when one has, it appends a short `<aelfrice-phantom-promotion-opportunity>` note naming the candidates and their `aelf validate <id>` / `aelf lock` surface. Promoting an origin stays exactly where the ratified #229 rule put it: it is an explicit act by you. A corroboration count is a **non-trigger** for that write, and the `enabled` lane decides only *when to prompt* you. It never promotes a phantom on its own. The default is off, and the lane is inert until you enable it. The separate [`auto_promote`](#auto_promote) switch, also off by default, is the one path that promotes a phantom without you, under a stricter rule (#1650).

The detector answers a finding of the #1125 census, which found that phantoms are essentially never promoted, with 0 promotions across seven real stores. The cause is not a broken promotion path; it is that nothing surfaces a corroborated phantom for the explicit act #229 requires.

### `enabled`

Boolean, default `false`. This key is the top-level opt-in. Precedence (the first decisive tier applies): environment variable `AELFRICE_PHANTOM_PROMOTION=1`/`0` (aelfrice normalizes the truthy and falsy values) > explicit Python kwarg > TOML `[phantom_promotion] enabled` > default `false`. The resolver has the same shape as the `[phantom_generation]` resolver, and a fresh install is unaffected.

### `max_fires_per_session`

Integer ≥ 1, default `3`. This key caps the **entries** emitted inside `<aelfrice-phantom-promotion-opportunity>` notes for each session (incremented once per entry, not once per note block), and the `session_ring` state tracks the cap independently of the `[phantom_generation]` budget. Per-candidate deduplication, keyed on the phantom's belief id, stops the same candidate from appearing twice inside one session. This key is TOML-only, with no environment override.

### `min_corroborations` / `min_sessions`

Integers ≥ 1, defaults `3` / `2`. aelfrice surfaces a phantom only when four conditions hold together: the phantom has at least `min_corroborations` corroborations; those corroborations come from at least `min_sessions` distinct sessions, excluding the NULL sessions; they span at least `CORROBORATION_MIN_EPISODES` (`2`) distinct episodes separated by a gap of at least `3,600` seconds; and the phantom has no CONTRADICTS edge. These thresholds have the same shape as those in the retention-promotion rule (`belief_retention_class.md` §4). To surface fewer candidates at a higher confidence, raise the two keys. Both are TOML-only.

aelfrice skips the trigger on a turn that the prompt-shape gate stopped. The trigger is fail-soft end to end: any error produces no note, and no error breaks the hook. For the full specification, see [the phantom-generation sources design note](../design/phantom_generation_sources.md) §6 (issue #1132).

### `auto_promote`

Boolean, default `false`. When it's on, each `UserPromptSubmit` turn promotes up to five phantoms to `origin=evidence_promoted` and adds an `<aelfrice-phantom-auto-promoted>` notice that names each one and the undo command, `aelf demote <id>`. Precedence (the first decisive tier applies): environment variable `AELFRICE_PHANTOM_AUTO_PROMOTE=1`/`0` > TOML `[phantom_promotion] auto_promote` > default `false`. It's independent of `enabled`.

A phantom is promoted only when all of these hold (#1650, [the SUPPORTS writer spec](../design/feature-supports-writer.md)):

- It has at least `min_corroborations` complete restatements that came from turns you typed. aelfrice stores what you type one sentence at a time, and a phantom is usually a paragraph, so the phantom is split into the sentences ingest would store as yours. A session holds a complete restatement when you typed every one of those sentences there; a session yields as many as its least-restated sentence. A sentence counts as typed when it's stored as your own belief (`user_transcript`, with the same exact text; a case difference makes a different sentence), or when a corroboration with a recorded speaker of `user` lands on any belief with that text. A belief with that text that has negative feedback or a CONTRADICTS edge supplies nothing. Nothing else counts: not the model's own text, not wonder's creation row, and not a corroboration with no recorded speaker.
- Those supports come from at least `min_sessions` distinct sessions, each was recorded after the phantom was created, and none comes from the session that created it.
- The phantom is live and unlocked, has no CONTRADICTS edge, and has no negative feedback.
- You haven't undone an automatic promotion of it before. `aelf demote` is a veto, so the rule never promotes that phantom again.
- Nothing in the phantom's text lies outside those sentences except whitespace and these ASCII structure marks: `- * # . , ; : ( ) [ ] ' " ` | _`. Promotion keeps the whole text, so a phantom that also holds a question, a command, a tag, a heading, a symbol such as ❌ or ≠, or any other text ingest wouldn't store as yours is never promoted automatically.

`evidence_promoted` ranks with `user_transcript` in retrieval and in contradiction precedence, below `user_validated`, because no person validated it. If a notice doesn't fit in the hook's remaining room, aelfrice drops the notice but keeps the promotion, which its audit row records.

## `[belief_categories]` (v4.x+)

Opt-in belief categories that a keyword triggers (#1126). A *category* groups beliefs, such as repo-rules, git-workflow, and prose-and-docs, and binds them to an activation trigger. A category fires when it is always-on, or when one of its keyword phrases appears in the prompt. When the lane is enabled and a category fires, the `UserPromptSubmit` hook does three things: it **reranks the retrieval output**, so that category's member rules lead the `<aelfrice-memory>` block; it adds a one-line `<category-focus>` note in front, naming the categories that fired; and it surfaces a bounded set of members that retrieval missed. This lane is the conditional complement to a static `CLAUDE.md` / `AGENTS.md`, because it brings the right rule at the right moment.

The lane **reranks the output rather than injecting a second block**. The #1126 research found that a separate block injects a second copy of what retrieval (L0 + BM25) already returns, and that the category members are almost always already in the tail of the retrieval output. The value is therefore prioritizing and labeling the one block, not adding content.

The lane is **advisory, not enforcement**: it never blocks a tool call. Under the enforcement history (#199) and the #605 determinism boundary, the matching uses the standard library only: it is case-insensitive, respects word boundaries, matches a literal phrase, and uses no embeddings and no model call. The hook is fail-soft, so any error leaves the hits unchanged and returns exit 0. Because the lane reorders existing hits, a locked member is still injected exactly once, with its L0 ground-truth framing; the lane only lifts it to the top.

### `enabled`

Boolean, default `false`. This key is the top-level opt-in. Precedence (the first decisive tier applies): environment variable `AELFRICE_BELIEF_CATEGORIES=1`/`0` (aelfrice normalizes the truthy and falsy values) > TOML `[belief_categories] enabled` > default `false`. A fresh install is unaffected until you enable the lane.

Manage the categories and their membership with the `aelf category` CLI (`init`/`add`/`list`/`show`/`set-trigger`/`assign`/`unassign`/`delete`), or with `aelf lock "<rule>" --category <name>`. `aelf category init` creates a starter set of 5 categories: repo-rules, git-workflow, secrets-and-safety, prose-and-docs, and testing. You drive every category assignment; there is no automatic classification. For the full specification, see [the belief-categories design note](../design/belief_categories.md).

## `[memory]` (v3.7.0+)

This table controls the claude-memory mirror (#985), a one-way `PostToolUse:Write|Edit|MultiEdit` hook. It ingests the host's claude-memory fact-file writes into the belief graph, so the two stores don't drift. `aelf setup` installs the hook, and the hook is default-on. Since v4.0 (#1089) a consent gates the mirror, rather than a flag: the mirror runs when an explicit configuration value enables it, and also when the per-project consent sentinel exists. The one-shot claude-memory reconcile writes that sentinel at the first `aelf setup` for a project that already has a claude-memory directory, so on such a project the mirror is in effect without any flag. On a project with no claude-memory directory at setup, the mirror stays off until a later `aelf setup` or `aelf reconcile-claude-memory` records consent. Each fact file keeps one active belief: an edit that changes the body retires the file's earlier version ([#2023](https://github.com/robotrocketscience/aelfrice/issues/2023)). A store written before #2023 keeps its earlier versions active until you run `aelf doctor --retire-mirror-versions --apply` once in each project.

When the resolved value is off, the hook returns after three cheap checks — the tool name, the shape of the path, and the flag — and never imports the store. aelfrice is never authoritative over the memory files, and the mirror never locks a belief, because L0 stays reserved for an explicit `aelf lock`.

### `mirror_claude_memory`

Boolean. Precedence (the first decisive tier applies): environment variable `AELFRICE_MIRROR_CLAUDE_MEMORY` > explicit caller kwarg > TOML `[memory] mirror_claude_memory` > the #1089 per-project consent sentinel > default `false`. aelfrice normalizes the truthy and falsy values of that environment variable, and a present sentinel means `true`. **Opt-out:** the environment and TOML tiers outrank the sentinel, so an explicit `AELFRICE_MIRROR_CLAUDE_MEMORY=0` or `mirror_claude_memory = false` disables the mirror even after a consent. The sentinel lives beside the belief store, so an uninstall or a rebuild removes it with the store, and a fresh store asks for consent again at its next `aelf setup`. When the mirror is enabled, a `metadata.type` of `user` or `feedback` ingests as `origin=user_validated` with an undeflated prior, while a `metadata.type` of `project` or `reference`, or an absent `metadata.type`, ingests as `origin=agent_inferred` with a deflated prior. The belief ids come from the content, so a byte-identical rewrite corroborates a belief rather than duplicating it.

## `[core_gate]` (#1638)

This table controls how the core admission gate gets labels for the session's new core candidates. For the gate itself, see [the core admission gate spec](../feature-core-admission-gate.md).

On each Stop, the Stop hook looks for the session's core candidates: active, unlocked beliefs that the session created, that meet the core rule, that have no label under the current classifier version, and that no open batch already holds. When it finds some, it uses the first of these that applies:

1. **Background labeling** (`background`, on by default, #1741): when the `claude` CLI is on your `PATH`, the hook records a batch of the newest 50 and starts a detached process that labels them. Nothing is added to your conversation, and the Stop isn't slowed down.
2. **The session-end turn** (`session_end`, off by default, #1740): the hook asks your agent to label the batch in an extra turn.

With neither, unlabeled beliefs keep today's core rule, so nothing leaves core. To label them later, run `aelf doctor core-gate --emit`.

### `background`

Boolean, default `true` (#1741). Precedence (the first decisive tier applies): environment variable `AELFRICE_CORE_GATE_BACKGROUND` > TOML `[core_gate] background` > default `true`. `0`, `false`, `no`, and `off` turn it off, and `1`, `true`, `yes`, and `on` turn it on; any other value falls through to the TOML key.

The detached process runs `claude -p` on its smallest model with your `claude` login. aelfrice passes it only what a CLI needs to start: `PATH`, your home folder, user, and shell, the locale and time zone, the temporary folder, the terminal, and `CLAUDE_CONFIG_DIR`. So nothing else you export reaches the run: no API key or token, because in `-p` mode a set key always wins over the login and would be billed, and no cloud credential, provider switch, endpoint, proxy, or model override. Locale variables pass by name, so `LC_ALL` does and `LC_SECRET_TOKEN` doesn't. `NODE_EXTRA_CA_CERTS` and `SSL_CERT_FILE` don't pass, so if your network needs a custom certificate authority, background runs can't reach the model. It also loads none of your user, project, or local `claude` settings, so an `apiKeyHelper`, a key in a settings `env` block, or any other variable that block sets doesn't reach the run. The variables that identify the `claude` session the hook ran in, such as its session ID, effort, and messaging channel, don't pass either, so the run is a separate session. When the hook's session ran from a terminal, the run is labeled the headless `sdk-cli`; a desktop or IDE label is kept, because `claude` also uses it to choose how to sign in. If your only login is an API key or another environment variable, or you reach the model only through a proxy or a cloud provider set in your environment or settings, every background run fails with nothing spent, and each failed batch stays open until you run `aelf doctor core-gate --emit`; set `background = false` to stop the runs. The run has no tools, no MCP servers, no skills, no CLAUDE.md or auto memory, and no hooks. Managed settings that your organization deploys still apply, including their hooks and credentials. Each run is capped at $0.10 with `--max-budget-usd`; a 50-belief batch measured about $0.04, or about $0.0008 per belief. The belief text in the batch goes to the model, as it does when your agent labels a batch.

The process writes one line per run to `core_gate_background.jsonl` beside the store, with the batch ID, the session ID, the outcome, the time taken, and the cost, but no belief text. Before each spawn (and before running `claude -p` in the child), aelfrice sums prior spend and runs from that log and skips spawning if any per-session or per-UTC-day cap is reached, or if the existing log is unreadable or contains malformed lines (#1912). A run that fails or is skipped by a cap leaves its batch open or its candidates unclaimed; `aelf doctor core-gate` reports spend so far and configured caps, and `aelf doctor core-gate --emit` batches unlabeled beliefs again. If the process can't be started at all or is skipped by a cap, the Stop hook also writes one line to stderr.

The setting that turns hooks off reaches `claude` as a file (#1761): each run writes `{"disableAllHooks": true}`, and nothing else, to a new `aelfrice-core-gate-*.json` file in your temporary folder, readable only by you on macOS and Linux, and removes it when the run returns, times out, or fails to start. A run times out after five minutes. On macOS and Linux, aelfrice then ends the process group it started `claude` in, which holds a wrapper script's children too. It also ends that group when the run exits, so a `claude` that a wrapper started in the background doesn't outlive it, and when the background process gets SIGTERM, SIGHUP, SIGINT, SIGQUIT, or another signal whose default would end it. SIGKILL, SIGSTOP, and a fault signal such as SIGSEGV or SIGABRT leave the run going, and so does a child that starts its own group. On Windows, aelfrice ends `claude` and every process it started with `taskkill /T`, so the `node` process behind an npm `claude.cmd` doesn't keep running, and it stops waiting for the run at most 20 seconds later. A process that is killed before then leaves that file behind.

Background labeling doesn't run in a headless session (#1634), on the Codex host, or when `claude` isn't on your `PATH`. Since #1761 it also runs on Windows, with `claude` from the native installer or from npm, and the process starts in a console that has no window. On Windows, aelfrice looks for `claude` only in the folders on your `PATH`, and not in the current folder, which Windows otherwise searches first, unless that folder is on your `PATH`. It tries each extension in `PATHEXT` in order and uses the first one it finds in any `PATH` folder. A `claude` in the current folder never runs, but it hides the `PATH` `claude` with the same extension. aelfrice then uses a `PATH` `claude` with a later extension, which can differ from the one your shell runs. If there is none, background labeling doesn't run. The variable and the key apply from the next Stop.

The reply goes through the same strict check as `aelf core-gate accept`, which since #1741 also accepts a reply wrapped in one Markdown code fence. That changed the classifier version, so labels made under 5.1.x no longer apply: those beliefs count as unlabeled, and a belief that was labeled C returns to core. Background labeling labels only each session's new beliefs, so to label the older ones again, run `aelf doctor core-gate --emit`.

### `max_session_usd`

Non-negative finite number, default `0.50` (#1912). Precedence: environment variable `AELFRICE_CORE_GATE_MAX_SESSION_USD` > TOML `[core_gate] max_session_usd` > default `0.50`. Caps cumulative background labeling spend (`cost_usd`) for a single session; `0` blocks all background spawns.

### `max_daily_usd`

Non-negative finite number, default `2.00` (#1912). Precedence: environment variable `AELFRICE_CORE_GATE_MAX_DAILY_USD` > TOML `[core_gate] max_daily_usd` > default `2.00`. Caps cumulative background labeling spend (`cost_usd`) for the current UTC calendar day across all sessions; `0` blocks all background spawns.

### `max_session_runs`

Non-negative integer, default `10` (#1912). Precedence: environment variable `AELFRICE_CORE_GATE_MAX_SESSION_RUNS` > TOML `[core_gate] max_session_runs` > default `10`. Caps the number of background `claude -p` runs for a single session; `0` blocks all background spawns.

### `max_daily_runs`

Non-negative integer, default `50` (#1912). Precedence: environment variable `AELFRICE_CORE_GATE_MAX_DAILY_RUNS` > TOML `[core_gate] max_daily_runs` > default `50`. Caps the number of background `claude -p` runs for the current UTC calendar day across all sessions; `0` blocks all background spawns.

### `session_end`

Boolean, default `false` (#1740). Precedence (the first decisive tier applies): environment variable `AELFRICE_CORE_GATE_SESSION_END` > TOML `[core_gate] session_end` > default `false`. `0`, `false`, `no`, and `off` turn the batch off, and `1`, `true`, `yes`, and `on` turn it on; any other value falls through to the TOML key. With the batch off, unlabeled beliefs keep today's core rule, so nothing leaves core. To label them later, run `aelf doctor core-gate --emit`.

The session-end turn is off by default because it adds a turn to your conversation (#1740), and background labeling takes precedence over it. On a Stop, the transcript logger starts an ingest of the session's turns in the background once 12 turn lines have built up since the last one, by default (`AELFRICE_INGEST_STOP_FLUSH_TURNS`). When the session-end turn applies and the hook finds candidates, it records one batch of the newest ones that fit, up to 50 beliefs and 9,500 characters, and asks the host to continue the conversation once. The agent gets the classifier prompt and the `aelf core-gate accept <batch-id>` command that takes its reply; on this path, aelfrice itself calls no model. A Stop with no new candidates runs one query and writes nothing, so the batch fires at most once per ingest. The host runs a Stop's hooks in parallel, so the ingest usually lands after that Stop's hook has looked, and the batch fires a turn later. A session's last ingest can land after its last Stop; `aelf doctor core-gate --emit` batches those beliefs, and any in a batch nobody answered.

The hook doesn't ask while the host reports that a Stop hook is already continuing the conversation (`stop_hook_active`), in a headless session (#1634), or on the Codex host, which doesn't document the output field the hook uses.

Both the variable and the key apply from the next Stop.

## `[feature_counters]` (#2034)

This table switches the counter lines that hooks, background helpers, and some commands append to `feature_counters.jsonl` in the store's folder. `aelf status` reads those lines for its feature table. Each key is a boolean, default `true`, and switches one counter stage:

| Key | Environment variable | Lines it switches |
|---|---|---|
| `k01` | `AELFRICE_COUNTERS_K01` | `aelf-hook`, the UserPromptSubmit hook, and the valence lines of `aelf confirm` |
| `k02` | `AELFRICE_COUNTERS_K02` | `aelf-transcript-logger` |
| `k03` | `AELFRICE_COUNTERS_K03` | `aelf-session-start-hook` |
| `k04` | `AELFRICE_COUNTERS_K04` | `aelf-stop-hook` |
| `k05` | `AELFRICE_COUNTERS_K05` | `aelf-search-tool-hook` |
| `k06` | `AELFRICE_COUNTERS_K06` | `aelf-agent-context-hook` |
| `k07` | `AELFRICE_COUNTERS_K07` | `aelf-pre-issue-hook` |
| `k08` | `AELFRICE_COUNTERS_K08` | `aelf-claude-memory-mirror` |
| `k09` | `AELFRICE_COUNTERS_K09` | `aelf-pre-compact-hook` |
| `k10` | `AELFRICE_COUNTERS_K10` | `aelf-commit-ingest` |
| `k11` | `AELFRICE_COUNTERS_K11` | the store-writer lines of the background ingest helper |
| `l15` | `AELFRICE_COUNTERS_L15` | the peer-read lines of `search`, `reason`, `graph`, and `export-canvas` |

```toml
[feature_counters]
k05 = false
```

Precedence (the first decisive tier applies): the environment variable > the TOML key > default `true`. `1`, `true`, `yes`, and `on` turn a stage on, and `0`, `false`, `no`, and `off` turn it off, with case and spaces ignored; any other value falls through to the TOML key. A TOML value that isn't a boolean falls through to the default.

With a stage off, its rows write no counter lines, and `aelf status` shows `never fired` for them. A hook still adds its store to the store list and runs the day's first trim whatever these settings say. Each setting also has its own row in the feature table, `C01` to `C12`.

## `[federation]` (#1917)

Controls optional forward-compatibility metadata for multi-writer federation (#204, #1917).

### `version_vectors`

Boolean, default `false`. When `false` (the default since #1917), `MemoryStore` keeps the `belief_versions`, `edge_versions`, and `log_versions` tables and their read getters (`get_belief_version_vector`, `get_edge_version_vector`, `get_log_version_vector`) intact for backward compatibility, but stops writing version-vector rows on every belief, edge, and `ingest_log` write and skips the open-time backfills (`_maybe_backfill_version_vectors`, `_maybe_backfill_log_version_vectors`). Set `[federation] version_vectors = true` or export `AELFRICE_VERSION_VECTORS=1` (`1`/`true`/`yes`/`on` vs `0`/`false`/`no`/`off`) to opt in. Precedence: `AELFRICE_VERSION_VECTORS` > explicit `MemoryStore(..., version_vectors=...)` argument > `[federation] version_vectors` > `false`.

## `[hot_path]` (#816 / #1917)

Controls per-(belief, session) hot-path touch tracking in `UserPromptSubmit` (`src/aelfrice/hot_path.py`, #816, #1917).

### `record_touches`

Boolean, default `false`. When `false` (the default since #1917), `UserPromptSubmit` skips writing `belief_touches` rows because no retrieval consumer has shipped (#848). Enable with `[hot_path] record_touches = true` or `AELFRICE_HOT_PATH_TOUCHES=1` (`1`/`true`/`yes`/`on` vs `0`/`false`/`no`/`off`) when running diagnostics such as `aelf doctor --hot-path` or testing a touch consumer. Precedence: `AELFRICE_HOT_PATH_TOUCHES` > explicit caller argument > `[hot_path] record_touches` > `false`.

## `[store]` (#1796)

This table gives a folder its own store. Use it when one git repository holds several projects that shouldn't share beliefs, locks, or feedback, such as `monorepo/project-a/` and `monorepo/project-b/`. Without it, every folder in a repository uses the repository's one store.

```toml
# monorepo/project-a/.aelfrice.toml
[store]
path = ".aelfrice/store"
```

The nearest `.aelfrice.toml` at or above your working directory that holds a `[store]` table applies. Inside a git work tree, aelfrice passes over a nearer `.aelfrice.toml` without a `[store]` table, or one it can't read or parse, and keeps looking up to the work-tree root. That differs from every other table, where the nearest file hides the files above it: a config you add to a subfolder for another setting can't move that subfolder's beliefs out of its folder's store. A file above the git work-tree root or in your home directory is never read. Outside a git work tree, only the nearest `.aelfrice.toml` counts. Nested markers don't merge: a marker in `project-a/inner/` applies to that folder and everything below it, and the `project-a/` marker applies to the rest of `project-a/`.

The store is chosen by the first of these rules that applies:

1. `env`: `AELFRICE_DB`, if that variable is set.
2. `marker`: the nearest `[store]` table.
3. `git`: `<git-common-dir>/aelfrice/memory.db`, inside a git work tree.
4. `global`: `~/.aelfrice/memory.db`.

`aelf status` prints the store and the rule that chose it, and `aelf doctor` prints the rule. When the rule is `marker`, both name the `.aelfrice.toml` file.

### `path`

String, required. A `[store]` table without a non-empty `path` is an error. The value takes one of these forms:

| Form | Example | Store |
|---|---|---|
| Relative path | `".aelfrice/store"` | Resolved from the folder that holds the `.aelfrice.toml`. Each worktree of the repository has its own copy of that folder, so each worktree gets its own store. |
| Absolute path | `"/data/stores/project-a"` | That path. Every worktree uses the same store. |
| Home path | `"~/stores/project-a"` | That path under your home directory. Every worktree uses the same store. |
| `git:<name>` | `"git:project-a"` | `<git-common-dir>/aelfrice/stores/<name>/memory.db`. Every worktree uses the same store, and git doesn't track it. |

The value names a directory, and the store is `memory.db` inside it, so `".aelfrice/store"` is `.aelfrice/store/memory.db`. A value that ends in `.db` is an error: each store owns its directory, because the `identity` file and the turn log beside a store are kept per directory, and two stores in one directory would share them. aelfrice reads only the text of the value, so the answer doesn't change once the directory exists. A relative or absolute store inside your work tree is a file git can see; add it to `.gitignore` if you don't want to commit it.

The `<name>` in `git:<name>` starts with a letter or a digit and holds only letters, digits, `.`, `_`, and `-`. The `git:` form needs a git repository.

**A marker that names no usable store is an error, and aelfrice doesn't fall back to another store.** That covers a missing or empty `path`, a `path` that ends in `.db`, a `path` that holds a NUL character, a `~user` path whose home directory can't be found, a `[store]` that isn't a table, a bad `git:` name, `git:` outside a repository, and a `.aelfrice.toml` that declares a `store` table in any spelling but fails to parse. A file saved with a UTF-8 byte order mark fails to parse, and the error says so. `aelf` commands print the file and the problem and exit with status 2. Hooks write nothing and don't block your agent; the git commit hook stores nothing in any case. A `.aelfrice.toml` that fails to parse and declares no `store` table selects no store, as before this table existed. aelfrice reads a file it can't parse line by line and errs toward the error, so a line that looks like a `store` table counts even when it sits inside a string.

**Each marker store has its own identity.** aelfrice stamps the rows it writes with the store's repository identity, which is what `AELFRICE_PROJECT_CONTEXT` filters on. A marker store's identity comes from the folder that holds the `.aelfrice.toml`: the folder name, then a digest of its absolute path, such as `project-a-1a2b3c4d`. A `git:<name>` store's identity comes from the repository and the name instead, such as `monorepo-project-a-1a2b3c4d`, so every worktree stamps the same value. A marker whose `path` names a repository's store, this one or another, the global store, or the user lock store keeps that store's own identity. The first `aelf` command that writes the store records the identity in an `identity` file beside it, and every later open reads that file. Hooks don't record it, so a store that only hooks have written has no `identity` file yet. Once the file exists, the identity goes with the store directory when you copy or move it, so rows written before and after the copy carry the same project context.

The transcript log for a marker store, `transcripts/turns.jsonl`, sits beside that store, and so do the hook audit log and the other files aelfrice keeps beside a store.

**Commits write to no store.** The git post-commit hook that `aelf setup` installs runs after each commit and stores nothing, so a `[store]` table doesn't affect it.

`aelf uninstall` deletes a marker store's `memory.db`. It reports the files beside it as orphaned rather than deleting them, because only a directory named `aelfrice` or `.aelfrice` is recognized as aelfrice's own.

### Split an existing store

When you add a `[store]` marker to a folder of a repository that already has beliefs, the beliefs ingested from that folder's files stay in the repository store. `aelf store split` copies them into the folder's store:

```bash
aelf store split           # dry run: report what it would copy
aelf store split --apply   # copy
```

The command works on the git work tree that holds the current folder, or the folder you pass with `--path DIR`. It's a dry run unless you pass `--apply`. For each marker store, the report gives the number of beliefs and other rows it copies, or would copy, and the number of beliefs it skips, by reason. It also counts the beliefs that no marker store receives. `--json` prints the same report as JSON.

The command copies and doesn't move. It opens the repository store read-only and never writes its database file, so a belief it copies stays in the repository store too. SQLite can still create the `-wal` and `-shm` files beside the database when it opens it. The source is always the repository store, `<git-common-dir>/aelfrice/memory.db`, whatever store the current folder uses.

A belief is copied only when it has a file source: a paragraph of a document or a Python docstring that onboarding read. Beliefs from transcripts, commits, locks, and the other sources stay where they are. aelfrice stores no path for a belief, so the command reads the file from the belief's ingest records and its document anchors, and reads the folder those paths are relative to from the onboard session that ingested it. The command then takes the deepest real folder of that file inside the work tree, stopping at a missing folder, a symlink, or a nested repository, and copies the belief when that folder's store is a marker store other than the repository store. The report counts a belief that it can't place under one of these reasons:

| Reason in `--json` | Reason in the text report | Meaning |
|---|---|---|
| `no_file_source` | no file source | The belief has no document or docstring source. |
| `no_root` | no root | The belief's ingest records don't name one onboard folder. Only an onboard run through `--emit-candidates` records the folder, as `/aelf:onboard` does unless it falls back to the regex classifier. `aelf onboard <path>` run without `--emit-candidates` records none. A relative folder whose files aren't in the work tree, or are also under a marker folder, counts here too, as the paragraph after this table describes. |
| `outside_work_tree` | outside the work tree | The onboard folder isn't inside this work tree, such as an absolute folder in another worktree, live or removed. A folder inside a linked worktree or a nested repository counts as outside, even when that worktree sits inside this one. |
| `missing_root` | missing root | The onboard folder is inside this work tree, and it or a folder above it is gone. `git worktree remove` deletes a worktree's folder and its `.git` entry, so the command can't tell a removed worktree from a deleted folder, and it copies neither. A gone folder outside this work tree counts as `outside_work_tree`. A relative onboard folder resolves against this work tree instead, as the paragraph after this table describes. |
| `several_stores` | several stores | The belief's files are in folders with different stores. |
| `source_store` | stays in the repository store | The folder's store is the repository store, so the belief stays there. In a dry run with `AELFRICE_DB` set, every belief the command can place counts here. |

An onboard run records its `<path>` resolved to an absolute folder ([#1798](https://github.com/robotrocketscience/aelfrice/issues/1798)). A session recorded before that change can hold a relative `<path>`, such as `.`, as typed, with no record of the folder the run started from. The command resolves a relative onboard folder against the root of the work tree, and uses it only when at least 90% of the distinct files that the session's ingest records name exist as files under it. The command also resolves the relative folder against each marker folder in the work tree, which is a folder whose project config file holds a `[store]` table. If the session's files also reach 90% under a folder resolved this way, other than the one resolved against the work-tree root, the run could have started in either place, and the command doesn't guess. For example, when `pkg/` holds a marker and the work-tree root has the same `README.md` and `docs/index.md` as `pkg/`, a session that `aelf onboard .` ran from `pkg/` names no root, and its beliefs count as `no_root`. A run from the work-tree root also reads `pkg/README.md` and `pkg/docs/index.md`, which aren't under `pkg/pkg/`, so only half of its files are present under `pkg/`, and the command places its beliefs from the work-tree root. A folder without a marker isn't checked, so a session that ran from such a folder and whose files the work-tree root repeats is placed from the work-tree root. Because the folder the run started from isn't recorded, a belief that an earlier `aelf onboard .` ingested in another worktree, live or removed, is copied into this work tree's marker store when its files are present here. A relative folder that resolves outside the work tree, such as `..`, counts as `outside_work_tree`. An absolute onboard folder is used as recorded. The command compares an onboard folder to the work tree by file identity, so a folder recorded in a different letter case on a case-insensitive filesystem, such as the macOS default, still matches. The part of it below the work tree, and the folders in each file path from the ingest records, are spelled as the folders on disk list them, so `A/` and `a/` name one store, even when a folder was renamed in letter case only between two ingests.

A copy keeps the belief's id. A project-scope copy gets the target store's identity in its `project_context`, and a `global` or `shared:` copy keeps an empty `project_context`, as any store writes those rows, so it stays visible under every context. It brings the belief's document anchors, feedback history, and corroborations with it. An edge, an onboard pair label, or a support-evidence row comes along when both of its beliefs land in the target store, either as copies or because the target already holds them. The command doesn't copy injection events, belief touches, the deferred-feedback queue, sessions, or ingest records, so the copied beliefs have no ingest history in the target store.

For each target store, the command skips these beliefs and counts them by reason:

| Reason in `--json` | Reason in the text report | Meaning |
|---|---|---|
| `already_present` | already present | The target store already holds a belief with the same id or the same content. |
| `locked` | locked | You locked the belief. A lock keeps an empty `project_context` so it applies under every context, and a copy would restamp it. Lock the statement again from inside the folder. |
| `retired` | retired | The belief is retired. A copy would make it searchable again. |
| `superseded` | superseded | Another belief supersedes it, and none of its superseding beliefs lands in the target store, so the copy would lose that state. |

Each target store's copy runs in one transaction, so a failure leaves that store's rows as they were. A second `--apply` copies nothing, because every belief is already present. `--apply` refuses to run while `AELFRICE_DB` is set, because that variable hides every marker. A dry run with it set prints a warning and reads no marker, so it finds no marker store, doesn't report a broken marker, and doesn't check relative onboard folders against marker folders. A folder in the work tree that you can't list or search, such as a container's data folder, stops the command with exit status 2 before it writes anything, in a dry run and with `--apply` alike. The error names the folder, also when you pass that folder or one below it as `--path`, or run the command from inside it or from a folder below it. git can take longer than its 5-second timeout to find the work tree from a folder you can search but not list. If it does, the error names the folder the command starts from as one it can't list or search; when you can list that folder, the error says that git timed out. On macOS, a run from inside a folder that you can't search, with no `--path` or a relative one, can't learn that folder's path, so the error says `the current folder` instead. The command can't check such a folder for a marker or a `.git` entry, so it can't tell which store the files below it belong to. Give yourself read and search permission on the folder, or move it out of the work tree, and run the command again.

The command exits with one of these statuses:

| Status | Meaning |
|---|---|
| 0 | Every target store was read, and with `--apply`, copied. |
| 1 | A target store can't be read or its copy failed, and the report marks that target as failed. Or the repository store can't be read, and the command prints that error instead of a report. |
| 2 | The command refuses to run and writes nothing: the `--path` folder doesn't exist or isn't a folder, the current folder was removed and you gave no `--path` or a relative one, the folder isn't in a git work tree, the work tree has no repository store, a marker anywhere in the work tree is broken, a folder in the work tree can't be listed or searched, or `--apply` runs while `AELFRICE_DB` is set. |

## User lock store: `AELFRICE_USER_DB`

A user-scope lock, written with `aelf lock --user`, lives in a store that every repository and every worktree shares ([#1681](https://github.com/robotrocketscience/aelfrice/issues/1681)). By default that store is `~/.aelfrice/user/memory.db`. To put it somewhere else, set `AELFRICE_USER_DB` to the file path.

`AELFRICE_DB` doesn't move the user store. It names only the repository store, so pinning one project's store leaves the shared store where it is. No `.aelfrice.toml` key sets the user store's path.

If `AELFRICE_USER_DB` and the repository store name the same file, `aelf lock --user` and `aelf unlock --user` refuse to run, and `aelf locked` lists that file's locks once, as repository locks.

An injected user lock carries `scope="user"` on its `<belief>` element, for example `<belief id="…" lock="user" scope="user">`, and a repository lock's element is unchanged. The attribute counts against the token budget like the rest of the element. The hooks open the user store read-only, next to the repository store, and never create it. They never write its database file, though SQLite can create the `-wal` and `-shm` files beside it. If another process holds the user store under a lock, the hooks wait at most 150 ms, then inject the repository locks only and print one warning. If the user store is missing, the hooks inject the repository locks only. If the user store exists but can't be opened or read, the hooks print one warning to stderr and inject the repository locks only.

### User-lock share: `user_lock_share`

User locks reach every repository, so they get a share of each prompt instead of all of it ([#1944](https://github.com/robotrocketscience/aelfrice/issues/1944)). Together, they may claim at most `user_lock_share` of the prompt hook's output room and of the retrieval token budget. The default is `0.35`. A user lock past the share appears only in room that the repository's locks and the retrieval hits leave empty, so it never pushes either one out. The block's last line gives the ids of up to 20 locks that it can't show and counts the rest, as it does for any lock that doesn't fit. A share of `1` restores the earlier behavior, where only the output limit bounds user locks. A share of `0` gives user locks only the room that nothing else uses.

To change the share, set `[retrieval] user_lock_share` in `.aelfrice.toml`, or set `AELFRICE_USER_LOCK_SHARE`, which takes precedence. The prompt hook reads the file from the folder the session runs in, as it does for its other settings. The value is a number from 0 to 1. If the value is outside that range or isn't a number, aelfrice prints one warning and uses the next setting. When the user store holds more locks than the share can show, `aelf doctor` prints a warning with the counts. `AELFRICE_HOOK_BLOCK_CEILING=0` turns off the prompt hook's trimming, so the share no longer bounds user locks in the block; retrieval still charges them only up to the share.

## When changes apply

An edit to a `[noise]` key applies on the next `aelf onboard` run, and an edit to `[retrieval] entity_index_enabled` applies on the next `retrieve()` call. An edit never re-filters the beliefs already in the store: the configuration controls ingestion and retrieval, not retention.

To remove existing noise, drop the store and onboard again. The two commands below lose your locks, the beliefs you inserted manually, and the feedback history.

```bash
rm "$(python -c 'from aelfrice.cli import db_path; print(db_path())')"
aelf onboard /path/to/project
```

For a less destructive cleanup, query the store with `sqlite3` and `DELETE` the rows that match.

## What this file does not do

- The `[noise]` table does not affect retrieval. The noise filter runs at onboard time only; the `[retrieval]`, `[rebuilder]`, and `[user_prompt_submit_hook]` tables above control the behavior at retrieval time.
- This file does not affect `aelf lock` or `aelf:lock`. A belief you assert manually bypasses the noise filter.
- This file does not redefine the four built-in categories. You can disable a category, but you cannot change what it matches. Use `exclude_words` or `exclude_phrases` for your own rules.
- This file does not load values from `pyproject.toml`, from environment variables, or from CLI flags.

## Resilience

The file can be malformed, unreadable, or hold values of the wrong type. In each of those cases the filter degrades to the defaults in silence and the onboard does not fail. Every failure traces to stderr.

| Failure | Behavior |
|---|---|
| Malformed TOML | Defaults load, and `malformed TOML in <path>` goes to stderr |
| Wrong-typed field | That field takes its default, and `ignoring [noise] <field>` goes to stderr |
| Non-string entry in a list field | That entry is skipped, and the list still loads |
| Unknown field | Ignored without warning, for forward compatibility |
| Missing file | Defaults load, with no warning |

## See also

- [The `onboard` command reference](COMMANDS.md) — the CLI surface.
- [The modules section of the architecture overview](../concepts/ARCHITECTURE.md) — where `noise_filter.py` sits.
- [Onboarding scope in the limitations list](LIMITATIONS.md) — what is still to come for onboard behavior.

## Pre-issue-create guard (`aelf-pre-issue-hook`, v3.5.0+)

A `PreToolUse:Bash` hook that fires when the agent is about to run `gh issue create`. The
hook checks the proposed title against the open and closed issues, through
`gh issue list --state all`, and against the recent commit messages, through
`git log --grep`. It blocks the call with exit 2 when the Jaccard token
overlap between a candidate and the title is >= 0.5.

**Default:** on. `aelf setup` and the auto-install manifest install the hook automatically.

**Opt-out per call:** there is no inline bypass for a single call. An `ALLOW_DUP_ISSUE=1` prefix on the `gh` command never reaches the hook, because the guard reads the environment variable from the environment of the *host process*, and its command parser strips the leading `KEY=VAL` assignments before it matches. To bypass the guard once:

1. Set `ALLOW_DUP_ISSUE=1` in the host's environment, for example by launching the host with that variable set.
2. Run the command.
3. Unset the variable.

**Opt-out globally (persists across upgrades):**

```bash
AELFRICE_NO_PRE_ISSUE_GUARD=1   # set in shell profile to disable entirely
aelf setup --no-pre-issue-guard  # persist opt-out (~/.aelfrice/opt-out-hooks.json) so upgrades skip it;
                                 # does NOT remove an already-installed settings.json entry — use
                                 # `aelf unsetup` (removes all aelfrice hook entries) for that
```

The guard is deterministic: it uses no embeddings and makes no LLM calls. The
tokenization strips the conventional-commit prefix, such as `feat(scope):` or `fix:`, then
lowercases the text, splits it on runs of non-alphanumeric characters, and
drops a small set of stop words before scoring.

## `[search_tool_hook]`

### `search_first`

Boolean, default `true` (#2135). When enabled, the first `PreToolUse` search-tool or shell-search call in a prompt that finds unshown matching beliefs denies that call once while attaching the matches as `additionalContext` (or `reason` on Antigravity), and remembers the `(tool_name, query)` retry key plus current-prompt shown belief IDs until the next user prompt so the retry succeeds (while prohibitive user locks always continue to block on every retry). Precedence: environment variable `AELFRICE_SEARCH_FIRST` (`1`/`true`/`yes`/`on` vs `0`/`false`/`no`/`off`) > `[search_tool_hook] search_first` in `.aelfrice.toml` > `true`.

### `reinject_locks`

Boolean, default `true` (#1966). When enabled, `PreToolUse` on file-editing tools (`Edit`, `Write`, `MultiEdit`, `NotebookEdit`, and Antigravity edit tools) and non-search shell commands (`Bash` / `run_command`) reinjects top BM25-relevant unconditional L0 user locks within `reinject_lock_token_cap` alongside matching `lock_trigger` locks. Precedence: `AELFRICE_REINJECT_LOCKS` > `[search_tool_hook] reinject_locks` > `true`.

### `reinject_lock_token_cap`

Integer (`>= 0`), default `300` (#1966). Token cap applied to unconditional L0 locks reinjected on file-editing tools and non-search `Bash` calls when `[search_tool_hook] reinject_locks` is enabled. Precedence: `AELFRICE_REINJECT_LOCK_TOKEN_CAP` > `[search_tool_hook] reinject_lock_token_cap` > `300`.

### `lock_guard`

String (`"block"`, `"warn"`, or `"off"`), default `"block"` (#2041). Controls pre-action prohibitive user-lock enforcement on `PreToolUse` across Claude, Codex, and Antigravity: `"block"` denies a matching tool call (exit 2 / Antigravity `decision: "deny"`), `"warn"` emits an `<aelfrice-lock-warning>` context block and stderr notice without blocking, and `"off"` skips pre-action violation checks entirely. Triggered locks (`lock_trigger`) are only checked when their action trigger matches the tool call. Precedence: `AELFRICE_LOCK_GUARD` (`block`/`1`/`true`/`on`, `warn`, `off`/`0`/`false`) > `[search_tool_hook] lock_guard` > `"block"`.

## `[hooks]`

### `capture_subagent_reports`

Boolean, default `true` (#1964). Captures dispatched subagents' final reports on Claude `SubagentStop` and Antigravity `PostToolUse` (`invoke_subagent`) as `agent_inferred` beliefs tagged with `agent_type`, after stripping injected `<aelfrice-worker-context>`/`<belief>`/`<aelfrice-locks-manifest>` markup and sentences matching active L0 locks. Precedence: `AELFRICE_CAPTURE_SUBAGENT_REPORTS` > `[hooks] capture_subagent_reports` > `true`.

## `[stop_hook]`

### `repeat_lock_proposal`

Boolean, default `true` (#1966). When enabled, the `Stop` hook proposes locking repeated earlier-session user-origin directives/corrections that have appeared in at least 2 distinct user sessions, naming the session count in the prompt. Precedence: `AELFRICE_REPEAT_LOCK_PROPOSAL` > `[stop_hook] repeat_lock_proposal` > `true`.

### `suggest_lock_triggers`

Boolean, default `true` (#2043). When enabled and the repository holds at least 5 unconditional user locks (or at least 2,000 characters of unconditional locks), the `Stop` hook deterministically proposes candidate `word:`/`action:` triggers for up to 2 locks per turn in `lock_trigger_proposals` and prints a concise stderr reminder. Proposals are never auto-applied, and rejected or already-pending suggestions are never re-proposed. Precedence: `AELFRICE_SUGGEST_LOCK_TRIGGERS` > `[stop_hook] suggest_lock_triggers` > `true`.

## `[dedup]`

Thresholds for near-duplicate belief detection (`src/aelfrice/dedup.py`). Distinct from `[relationship_detector]` (`jaccard_min = 0.4`, `max_candidate_pairs = 5000`); `[dedup]` has no environment overrides. Malformed or out-of-range values fall back to defaults with a stderr trace.

| Key | Type | Default | Range |
|---|---|---|---|
| `jaccard_min` | float | `0.8` | `[0.0, 1.0]` |
| `levenshtein_min` | float | `0.85` | `[0.0, 1.0]` |
| `max_candidate_pairs` | int | `5000` | `>= 1` |

## `[hook_audit]`

Controls the per-turn hook audit log (`hook_audit.jsonl` beside the store, #280 / #1528; `src/aelfrice/hook_audit.py`).

### `enabled`

Boolean; defaults to `true`. `AELFRICE_HOOK_AUDIT=0` disables all hook-audit writes and overrides `.aelfrice.toml`; any other value falls through to `[hook_audit] enabled`.

### `max_bytes`

Integer `>= 1`, default `10485760` (10 MiB). Size threshold before single-slot rollover (`hook_audit.jsonl` -> `hook_audit.jsonl.1`). Has no environment override.

## `[user_prompt_submit_hook]`

Controls the `UserPromptSubmit` hook (`src/aelfrice/hook.py`, loader in `src/aelfrice/hook_audit.py`). The hook calls `retrieve()` with `DEFAULT_HOOK_TOKEN_BUDGET = 2400` (overriding `[retrieval] token_budget`; set `AELFRICE_RETRIEVAL_TOKEN_BUDGET` to move it) and enforces `HOOK_BLOCK_TOKEN_CEILING = 6000` on the assembled `<aelfrice-memory>` envelope inside the `9,500`-character stdout bound `HOOK_PAYLOAD_CHAR_LIMIT`. Override the ceiling with `AELFRICE_HOOK_BLOCK_CEILING` (`0` disables envelope trimming).

| Key | Type | Default | Description |
|---|---|---|---|
| `collapse_duplicate_hashes` | bool | `false` | Collapse exact duplicate belief contents (by SHA-1 hash) before formatting. |
| `prompt_shape_gate_enabled` | bool | `true` | Skip BM25 retrieval on trivial acks (`<= 2` words / length `< 12` / fixed ack list) and system envelopes such as `<task-notification>`, `<system-reminder>`, `<SYSTEM_MESSAGE>`, and `<tool-result>`, regardless of case (#674). |
| `conversation_aware_query_enabled` | bool | `true` | Compose the retrieval query from the live prompt plus recent turns (#909). |
| `conversation_aware_turn_window` | int (`>= 0`) | `4` | Trailing turns appended once to the composed query. |
| `conversation_aware_prompt_weight` | int (`1`–`8`) | `3` | Number of times the current prompt is repeated in the composed query. |
| `kind_compression` | bool | `true` | Keep `requirement`, `preference`, `correction` (up to the 1,200-char unlocked belief cap), and user locks verbatim while shrinking looser kinds (`factual`, `speculative`) to first sentence + ID (#2038; `AELFRICE_HOOK_KIND_COMPRESSION=0` disables). |
| `skip_seen_beliefs_enabled` | bool | `true` | Skip non-locked beliefs already injected earlier in the active session and refill with relevant, substantive unseen matches (#1960; `AELFRICE_SKIP_SEEN_BELIEFS=0` disables). |
| `gated_locks` | bool | `false` | On prompt 2+ of a session, pin only prompt-matched unconditional locks and let unmatched ones compete in retrieval lanes (#1931; `AELFRICE_GATED_LOCKS=1` enables). |

### `skip_seen_beliefs_enabled`

Boolean, default `true` (#1960). Excludes non-locked beliefs previously injected by `UserPromptSubmit` in the same session. The store keeps seen IDs for up to 32 sessions in `session_seen_beliefs.json` beside `memory.db`. `SessionStart`, `PreCompact`, and `PostCompact` clear the calling session. Relevant, substantive unseen matches can fill the space within the prompt token budget. Locks (`L0`) are never recorded or excluded, and ceiling/payload-trimmed beliefs are not marked seen. Precedence: `AELFRICE_SKIP_SEEN_BELIEFS` (`1`/`true`/`yes`/`on` vs `0`/`false`/`no`/`off`) > `[user_prompt_submit_hook] skip_seen_beliefs_enabled` in `.aelfrice.toml` > `true`.

### `gated_locks`

Boolean, default `false` (#1931, Phase 0). When enabled, `UserPromptSubmit` sends all unconditional locks on the session's first prompt (`<session-start>`) while `SessionStart` (`<aelfrice-baseline>`) sends them at startup and compaction; on subsequent prompts (`prompt 2+`), an unconditional lock is pinned only when it shares at least two rare stems (at least 3 characters, document frequency at most 10% of active repository beliefs when `N` is at least 10) with the raw prompt or belongs to an enabled category whose keyword trigger matches (`Category.always_on` alone does not pin), while unmatched unconditional locks compete in retrieval lanes (user-scope locks via `score_lock_relevance` in L1, governed by `[retrieval] user_lock_share`). `#2043` triggered locks remain governed by their explicit `lock_trigger`, and `SessionStart`, `PreToolUse`, `SubagentStart`, `rebuild_v14`, and `aelf search` are unchanged. Precedence: `AELFRICE_GATED_LOCKS` (`1`/`true`/`yes`/`on` vs `0`/`false`/`no`/`off`) > `[user_prompt_submit_hook] gated_locks` in `.aelfrice.toml` > `false`.

**How `conversation_aware_prompt_weight` works on the hook path:** At the shipped default `[retrieval] bm25_k3 = 0.0`, `BM25Index.score()` weights every matched term by `(k3 + 1) * qf / (k3 + qf) = 1.0`, so repeating the prompt has no effect on L1 BM25F scores unless `[retrieval] bm25_k3` (or `AELFRICE_BM25_K3`) is raised above `0.0`. **Even at `bm25_k3 = 0.0`, changing `conversation_aware_prompt_weight` still changes the injected belief set on the `UserPromptSubmit` hook path:** `extract_entities(query, max_entities=16)` in L2.5 (`_l25_hits`) scans the composed query without deduplicating in pattern-bank order (`file_path`, `url`, `error_code`, `version`, `branch`, `identifier`, `noun_phrase`) and stops at `DEFAULT_QUERY_ENTITY_CAP = 16`. Repeating the prompt fills more of that 16-entity cap with repeated prompt entities, pushing out recent-turn entities and lower-priority entity kinds. When `bfs_enabled = true` and `expansion_gate_enabled = true`, repeating the prompt can also push the query past `BROAD_PROMPT_TOKEN_THRESHOLD = 80`.

## `[cadence]`

Controls the opt-in `Stop`-hook checkpoint cadence (`src/aelfrice/cadence.py`, #749 / #875 / #876). Every key has a matching `AELFRICE_CADENCE_*` environment variable that overrides `.aelfrice.toml`.

| Key | Env override | Type | Default | Description |
|---|---|---|---|---|
| `enabled` | `AELFRICE_CADENCE_ENABLED` | bool | `false` | Master switch for Stop-hook cadence checkpoints. |
| `policy` | `AELFRICE_CADENCE_POLICY` | str | `"off"` | One of `"off"`, `"p1_every_k_turns"`, `"p2_ctx_threshold"`, `"p3_velocity"`, `"p3_substantive"`. |
| `k` | `AELFRICE_CADENCE_K` | int (`>= 1`) | `15` | Turn interval for `p1_every_k_turns`. |
| `ctx_threshold` | `AELFRICE_CADENCE_CTX_THRESHOLD` | float `(0.0, 1.0]` | `0.50` | Context-window fraction threshold for `p2_ctx_threshold`. |
| `ctx_byte_window` | `AELFRICE_CADENCE_CTX_BYTE_WINDOW` | int (`>= 1`) | `600000` | Assumed context window size in bytes for `p2_ctx_threshold`. |
| `shadow_mode_enabled` | `AELFRICE_CADENCE_SHADOW_MODE_ENABLED` | bool | `false` | Log `would_fire_*` decisions for all policies to `.git/aelfrice/cadence_shadow/`. |
| `p3_velocity_threshold` | `AELFRICE_CADENCE_P3_VELOCITY_THRESHOLD` | int (`>= 1`) | `3000` | Bytes-per-turn floor for `p3_velocity`. |
| `p3_substantive_window` | `AELFRICE_CADENCE_P3_SUBSTANTIVE_WINDOW` | int (`>= 1`) | `10` | Trailing turn window for `p3_substantive`. |
| `p3_substantive_threshold` | `AELFRICE_CADENCE_P3_SUBSTANTIVE_THRESHOLD` | float `(0.0, 1.0]` | `0.6` | Substantive-turn ratio floor in `(0.0, 1.0]` for `p3_substantive`. |

## Environment variables

Every `AELFRICE_*`, `AELF_*`, and related environment variable read by `src/aelfrice/` is listed below (`AELFRICE_DOTDIR` in `src/aelfrice/auto_install.py` is a module attribute override for tests rather than an environment variable). When a variable backs a `.aelfrice.toml` key, the environment variable takes precedence.

### Store, paths, session, and install

| Variable | Default | Effect |
|---|---|---|
| `AELFRICE_DB` | resolved by marker/git/global | Override repository SQLite DB path (`memory.db`). |
| `AELFRICE_USER_DB` | `~/.aelfrice/user/memory.db` | Override user-scope lock store path (#1681). |
| `AELFRICE_KNOWLEDGE_DEPS` | `<git-toplevel>/knowledge_deps.json` | Override path to read-only federation `knowledge_deps.json`. |
| `AELFRICE_VERSION_VECTORS` | `false` | Overrides `[federation] version_vectors` to enable version-vector writes and open-time backfills (#1917). |
| `AELFRICE_TRANSCRIPTS_DIR` | beside store / `.git/aelfrice/transcripts/` | Override directory holding `turns.jsonl` transcript logs. |
| `AELFRICE_PROJECT_CONTEXT` | unset (no filter) | Scope `UserPromptSubmit` retrieval to matching `project_context` rows (#858). |
| `AELF_SESSION_ID` | unset (`NULL` + stderr warning) | Fallback `session_id` stamped on ingested rows and locks when omitted. |
| `AELFRICE_NO_AUTO_INSTALL` | unset (`off`) | Set `1`/truthy to bypass automatic hook manifest installation (`auto_install`). |
| `AELF_NO_GIT_HOOK_INSTALL` | unset (`off`) | Set `1` to skip installing/removing the `post-commit` commit-ingest git hook during `aelf setup`/`unsetup`. |
| `AELFRICE_MCP_CONFIG` | `~/.claude.json`, `~/.mcp.json`, `./.mcp.json` | Override host MCP JSON path inspected during legacy MCP cleanup. |
| `AELF_NO_UPDATE_CHECK` | unset (`off`) | Set truthy (`1`/`true`/`yes`/`on`) to disable background PyPI update checks and upgrade banners. |
| `AELF_TEST_TIMEOUT_SCALE` | `1.0` | Positive float scaling `git rev-parse` discovery timeout (test setting). |

### Retrieval and ranking

| Variable | Default | Effect |
|---|---|---|
| `AELFRICE_ENTITY_INDEX` | `true` | `0`/falsy disables L2.5 (`[retrieval] entity_index_enabled`). |
| `AELFRICE_BFS` | `false` | Overrides `[retrieval] bfs_enabled`. |
| `AELFRICE_FORCE_EXPANSION` | `false` | `1`/truthy forces BFS expansion regardless of expansion gate heuristics or TOML. |
| `AELFRICE_NO_EXPANSION_GATE` | `false` | `1`/truthy disables the expansion gate (`[retrieval] expansion_gate_enabled`). |
| `AELFRICE_POSTERIOR_WEIGHT` | `0.5` | Overrides `[retrieval] posterior_weight`. |
| `AELFRICE_POSTERIOR_DECAY_HALF_LIFE_DAYS` | `0.0` | Overrides `[retrieval] posterior_decay_half_life_days` (`30.0` enables 30-day read-time decay). |
| `AELFRICE_L1_LIMIT` | `50` | Overrides `[retrieval] l1_limit`. |
| `AELFRICE_RETRIEVAL_TOKEN_BUDGET` | `2400` (`1500` in UPS hook) | Overrides `[retrieval] token_budget` and explicit caller budgets. |
| `AELFRICE_BM25F` | `true` | Overrides `[retrieval] use_bm25f_anchors`. |
| `AELFRICE_DIRICHLET_QL` | `true` | Overrides `[retrieval] use_dirichlet_ql_rerank` (T0 `mu=25.0`, `log1p` QL rerank over BM25 top-200). |
| `AELFRICE_BM25_K3` | `0.0` | Overrides `[retrieval] bm25_k3`. |
| `AELFRICE_BM25F_PER_FIELD` | `false` | Overrides `[retrieval] bm25f_per_field`. |
| `AELFRICE_BM25_B_ANCHOR` | `0.75` | Overrides `[retrieval] bm25_b_anchor`. |
| `AELFRICE_HEAT_KERNEL` | `false` | Overrides `[retrieval] use_heat_kernel` (still requires an explicit `eigenbasis_cache`). |
| `AELFRICE_HRR_STRUCTURAL` | `true` | Overrides `[retrieval] use_hrr_structural`. |
| `AELFRICE_HRR_EXPAND` | `false` | Overrides `[retrieval] use_hrr_expand` (only path reaching `retrieve()`). |
| `AELFRICE_HRR_PERSIST` | `true` | Overrides `[retrieval] hrr_persist` and ephemeral-path auto-disable in `HRRStructIndexCache`. |
| `AELFRICE_TYPE_AWARE_COMPRESSION` | `true` | Overrides `[retrieval] use_type_aware_compression`. |
| `AELFRICE_INTENTIONAL_CLUSTERING` | `true` | Overrides `[retrieval] use_intentional_clustering`. |
| `AELFRICE_MAX_COVERAGE_PACK` | `false` | Overrides `[retrieval] use_max_coverage_pack`. |
| `AELFRICE_TEMPORAL_SPINE` | `true` | Overrides `[retrieval] use_temporal_spine`. |
| `AELFRICE_TEMPORAL_SPINE_BUDGET` | `32` | Overrides `[retrieval] temporal_spine_budget`. |
| `AELFRICE_TEMPORAL_HALF_LIFE_SECONDS` | `604800.0` | Overrides `[retrieval] temporal_half_life_seconds`. |
| `AELFRICE_USE_GAMMA_POSTERIOR_TEMPERATURE` | `false` | Overrides `[retrieval] use_gamma_posterior_temperature`. |
| `AELFRICE_USE_ZETA_POSTERIOR_RERANK` | `false` | Overrides `[retrieval] use_zeta_posterior_rerank`. |
| `AELFRICE_ENTITY_PERSIST_DEMOTE` | `true` | Overrides `[retrieval] use_entity_persist_demote`. |
| `AELFRICE_SUPERSESSION_DEMOTE` | `false` | Overrides `[retrieval] use_supersession_demote`. |
| `AELFRICE_SUPERSESSION_TREATMENT` | `"demote"` | Overrides `[retrieval] supersession_treatment` (`"demote"` or `"exclude"`). |
| `AELFRICE_SUPERSESSION_FACTOR` | `0.5` | Overrides `[retrieval] supersession_demote_factor`. |
| `AELFRICE_ORIGIN_TIEBREAK` | `false` | Enables origin-priority tie-break (env-only on `retrieve()`). |
| `AELFRICE_FAN_EFFECT` | `false` | Enables ACT-R fan-weighted L2.5 ranking (env-only on `retrieve()`). |
| `AELFRICE_UTTERANCE_PRIOR_WEIGHT` | `0.0` | Sets utterance-vs-knowledge log-odds penalty weight (env-only on `retrieve()`). |
| `AELFRICE_ORDER_POLICY` | `"lane"` | Overrides `[retrieval] order_policy` (`"lane"`, `"locks_last"`, `"score_desc"`). |
| `AELFRICE_EXPLORATION` | `false` (until confidence moves) | Overrides `[retrieval] exploration_enabled`. |
| `AELFRICE_EXPLORATION_CADENCE` | `20` | Overrides `[retrieval] exploration_cadence`. |
| `AELFRICE_EXPLORATION_SLOTS` | `1` | Overrides `[retrieval] exploration_slots`. |
| `AELFRICE_USER_LOCK_SHARE` | `0.35` | Overrides `[retrieval] user_lock_share`. |
| `AELFRICE_META_BELIEF_HALF_LIFE` | `false` | Truthy/`enabled` reads `temporal_half_life_seconds` meta-belief from store. |
| `AELFRICE_META_BELIEF_BM25F_ANCHOR_WEIGHT` | `false` | Truthy/`enabled` reads BM25F `anchor_weight` meta-belief from store. |
| `AELFRICE_META_BELIEF_BFS_DEPTH_BUDGET` | `false` | Truthy/`enabled` reads BFS `max_depth` meta-belief from store. |

### Hooks, ingest, feedback, and diagnostics

| Variable | Default | Effect |
|---|---|---|
| `AELFRICE_MEMORY_BLOCK` | `true` | Overrides `[memory_block] enabled`. |
| `AELFRICE_HOOK_BLOCK_CEILING` | `6000` | Token ceiling on assembled `<aelfrice-memory>` envelope (`0` disables trimming). |
| `AELFRICE_SESSION_START_CORE_BUDGET` | `1500` | Token budget for `<core>` beliefs appended on `SessionStart` (`source == "compact"`). |
| `AELFRICE_HOOK_KIND_COMPRESSION` | `true` | Overrides `[user_prompt_submit_hook] kind_compression`. |
| `AELFRICE_SKIP_SEEN_BELIEFS` | `true` | Overrides `[user_prompt_submit_hook] skip_seen_beliefs_enabled`. |
| `AELFRICE_GATED_LOCKS` | `false` | Overrides `[user_prompt_submit_hook] gated_locks`. |
| `AELFRICE_PROVENANCE_RENDER` | `false` | Overrides `[hook] provenance_render`. |
| `AELFRICE_HOOK_SUMMARY_LINE` | `false` | Overrides `[hook] summary_line` (Codex SessionStart UI summary). |
| `AELFRICE_USED_MEMORY_CAPTURE` | `false` | Overrides `[hook] used_memory_capture` (capture-only `AELF-USED:` reporting). |
| `AELFRICE_TURN_DIFFERENTIAL` | `false` | `1`/truthy replaces already-shown locks with `seen` manifest lines. |
| `AELFRICE_INJECTION_RING_MAX` | `200` | Positive int overriding rolling injected-ID dedup ring size. |
| `AELFRICE_BELIEF_CATEGORIES` | `false` | Overrides `[belief_categories] enabled`. |
| `AELFRICE_HOT_PATH_TOUCHES` | `false` | Overrides `[hot_path] record_touches` to write `belief_touches` on `UserPromptSubmit` (#1917). |
| `AELFRICE_SEARCH_FIRST` | `true` | Overrides `[search_tool_hook] search_first`. |
| `AELFRICE_REINJECT_LOCKS` | `true` | Overrides `[search_tool_hook] reinject_locks` (`#1966`). |
| `AELFRICE_REINJECT_LOCK_TOKEN_CAP` | `300` | Overrides `[search_tool_hook] reinject_lock_token_cap` (`#1966`). |
| `AELFRICE_LOCK_GUARD` | `"block"` | Overrides `[search_tool_hook] lock_guard` (`"block"`, `"warn"`, or `"off"`). |
| `AELFRICE_AGENT_CONTEXT` | `true` | `0`/`false`/`no`/`off` disables the subagent PreToolUse context hook. |
| `AELFRICE_CAPTURE_SUBAGENT_REPORTS` | `true` | Overrides `[hooks] capture_subagent_reports` (`#1964`). |
| `AELFRICE_NO_PRE_ISSUE_GUARD` | `false` | `1` disables `aelf-pre-issue-hook` on `gh issue create`. |
| `ALLOW_DUP_ISSUE` | unset | Set `1` in the host environment to bypass `aelf-pre-issue-hook` once. |
| `AELFRICE_PHANTOM_GENERATION` | `false` | Overrides `[phantom_generation] enabled`. |
| `AELFRICE_PHANTOM_PROMOTION` | `false` | Overrides `[phantom_promotion] enabled`. |
| `AELFRICE_PHANTOM_AUTO_PROMOTE` | `false` | Overrides `[phantom_promotion] auto_promote`. |
| `AELFRICE_WONDER_AUTOGC` | `true` | `0`/`false`/`no`/`off` disables once-per-SessionStart phantom auto-GC. |
| `AELFRICE_WONDER_AUTOGC_TTL_DAYS` | `14` | Integer `>= 1` setting age threshold in days for phantom auto-GC. |
| `AELFRICE_SESSIONSTART_RECAP` | `true` | `0` suppresses the SessionStart belief-write recap line. |
| `AELFRICE_SESSIONSTART_RECAP_THRESHOLD` | `3` | Positive int minimum belief-write count to emit the SessionStart recap line. |
| `AELF_NO_SIDECAR_WARM` | `false` | Truthy suppresses background BM25F sidecar warm process at `SessionStart`. |
| `AELFRICE_CORE_GATE_BACKGROUND` | `true` | Overrides `[core_gate] background`. |
| `AELFRICE_CORE_GATE_MAX_SESSION_USD` | `0.50` | Overrides `[core_gate] max_session_usd` (`#1912`). |
| `AELFRICE_CORE_GATE_MAX_DAILY_USD` | `2.00` | Overrides `[core_gate] max_daily_usd` (`#1912`). |
| `AELFRICE_CORE_GATE_MAX_SESSION_RUNS` | `10` | Overrides `[core_gate] max_session_runs` (`#1912`). |
| `AELFRICE_CORE_GATE_MAX_DAILY_RUNS` | `50` | Overrides `[core_gate] max_daily_runs` (`#1912`). |
| `AELFRICE_CORE_GATE_SESSION_END` | `false` | Overrides `[core_gate] session_end`. |
| `AELF_AUTOLOCK_CORRECTIONS` | `false` | Truthy auto-locks Stop-hook correction candidates instead of prompting. |
| `AELFRICE_INGEST_STOP_FLUSH_TURNS` | `12` | New turn lines before Stop spawns background `aelf ingest-transcript` (`0` disables). |
| `AELFRICE_CAPTURE_PRINT_MODE` | `false` | Overrides `[ingest] capture_print_mode`. |
| `AELFRICE_TEMPORAL_SPINE_WRITE` | `true` | Overrides `[ingest] write_temporal_spine`. |
| `AELFRICE_LOG_REWORDED_SUPPORT` | `false` | Overrides `[ingest] log_reworded_support`. |
| `AELFRICE_LOG_USER_REWORDED_SUPPORT` | `false` | Overrides `[ingest] log_user_reworded_support` (`#1966`). |
| `AELFRICE_REPEAT_LOCK_PROPOSAL` | `true` | Overrides `[stop_hook] repeat_lock_proposal` (`#1966`). |
| `AELFRICE_SUGGEST_LOCK_TRIGGERS` | `true` | Overrides `[stop_hook] suggest_lock_triggers` (`#2043`). |
| `AELFRICE_AUTO_RELATIONSHIPS` | `false` | Overrides `[relationship_detector] auto_detect`. |
| `AELFRICE_MIRROR_CLAUDE_MEMORY` | `true` | Overrides `[memory] mirror_claude_memory`. |
| `AELFRICE_WRITE_LOG_AUTHORITATIVE` | `false` | Truthy gates direct `insert_belief()` calls outside the derivation worker. |
| `AELFRICE_FEEDBACK_SENTIMENT_FROM_PROSE` | `true` | Overrides `[feedback] sentiment_from_prose`. |
| `AELFRICE_FEEDBACK_SENTIMENT_NEGATIVE` | `false` | Overrides `[feedback] sentiment_negative`. |
| `AELFRICE_FEEDBACK_RESTATEMENT_BOOST` | `false` | Overrides `[feedback] restatement_boost`. |
| `AELFRICE_FEEDBACK_SENTIMENT_SPREAD` | `false` | Overrides `[feedback] sentiment_spread`. |
| `AELFRICE_VALENCE_PROPAGATION` | `true` | `0` disables valence propagation across related beliefs. |
| `AELFRICE_SESSION_FADE` | `true` | `0`/`false`/`no`/`off` disables per-session negative fade on unused retrieved beliefs. When `[hook] used_memory_capture` / `AELFRICE_USED_MEMORY_CAPTURE` is enabled, Stop skips session fade unless `AELFRICE_SESSION_FADE` is explicitly set to `1`/`true`/`yes`/`on`. |
| `AELFRICE_EXPOSURE_UPDATES_POSTERIOR` | `false` | `1` restores pre-#1086 `+0.1` posterior bump on retrieval exposure. |
| `AELFRICE_IMPLICIT_FEEDBACK_ENQUEUE` | `false` | Overrides `[implicit_feedback] enqueue_on_retrieve`. |
| `AELFRICE_IMPLICIT_FEEDBACK_EPSILON` | `0.05` | Overrides `[implicit_feedback] epsilon`. |
| `AELFRICE_IMPLICIT_FEEDBACK_GRACE_SECONDS` | `1800` | Overrides `[implicit_feedback] grace_window_seconds`. |
| `AELFRICE_CADENCE_ENABLED` | `false` | Overrides `[cadence] enabled`. |
| `AELFRICE_CADENCE_POLICY` | `"off"` | Overrides `[cadence] policy`. |
| `AELFRICE_CADENCE_K` | `15` | Overrides `[cadence] k`. |
| `AELFRICE_CADENCE_CTX_THRESHOLD` | `0.50` | Overrides `[cadence] ctx_threshold`. |
| `AELFRICE_CADENCE_CTX_BYTE_WINDOW` | `600000` | Overrides `[cadence] ctx_byte_window`. |
| `AELFRICE_CADENCE_SHADOW_MODE_ENABLED` | `false` | Overrides `[cadence] shadow_mode_enabled`. |
| `AELFRICE_CADENCE_P3_VELOCITY_THRESHOLD` | `3000` | Overrides `[cadence] p3_velocity_threshold`. |
| `AELFRICE_CADENCE_P3_SUBSTANTIVE_WINDOW` | `10` | Overrides `[cadence] p3_substantive_window`. |
| `AELFRICE_CADENCE_P3_SUBSTANTIVE_THRESHOLD` | `0.6` | Overrides `[cadence] p3_substantive_threshold`. |
| `AELFRICE_HOOK_AUDIT` | `true` | `0` disables `[hook_audit] enabled`. |
| `AELFRICE_REBUILD_LOG` | `true` | `0` disables `[rebuild_log] enabled`. |
| `AELFRICE_FEED_LOG` | `true` | `0` suppresses `feed.jsonl` writes. |
| `AELFRICE_COUNTERS_K01`..`AELFRICE_COUNTERS_K11`, `AELFRICE_COUNTERS_L15` | `true` | Overrides `[feature_counters] k01`..`k11` and `l15`. |
| `AELFRICE_COUNTERS_TIMING` | unset | Absolute path for counter timing hand-off file (test setting). |
| `AELFRICE_CORPUS_MIN` | `50` | Minimum corpus size before `aelf doctor` warns about a small corpus. |
| `AELF_SHOW_CONFLICTS` | `"0"` | `"1"` shows slot conflicts in `aelf search`. |
| `AELF_STATUSLINE_COUNTS` | `true` | `"0"` suppresses `L0=N L1=N [?=M]` count badges in `aelf statusline`. |
