### Changed

- **Raise the `UserPromptSubmit` hook per-prompt token budget from 1,500 to 2,400 ([#1995](https://github.com/robotrocketscience/aelfrice/issues/1995)).**

  The prompt hook now uses `DEFAULT_HOOK_TOKEN_BUDGET = 2400` (up from `1500`, matching `retrieval.DEFAULT_TOKEN_BUDGET`), while `DEFAULT_SESSION_START_CORE_TOKEN_BUDGET` stays unchanged at `1500` and `HOOK_BLOCK_TOKEN_CEILING` stays `6000`. Set `AELFRICE_RETRIEVAL_TOKEN_BUDGET=1500` in the environment to keep the previous per-prompt budget (`[retrieval] token_budget` in `.aelfrice.toml` continues not to override the prompt hook's explicit kwarg).

  In the CONFIG defaults wave 1 replay across 1,177 real prompts from copies of 8 real stores (two independent graders from different model families; grade-2 kappa `132868/202123 = 0.657`, above the `0.60` reliability bar; 800-token arm killed after dropping `0.83` relevant beliefs per prompt, 95% CI `0.64` to `1.04`):
  - Prompts whose injected set changes: `73.2%`
  - Relevant beliefs gained per changed prompt (G): `0.70` (95% CI `0.52` to `0.89`)
  - Prompts gaining at least one relevant belief: `43%`
  - Relevant beliefs per 1,000 added tokens: `1.16` (95% CI `0.87` to `1.47`)
  - Mean injected tokens per prompt: `1,567` to `2,014` (`+446`)
  - Paired hook latency, p50: `+1.65 ms`

  - On by default: yes (`DEFAULT_HOOK_TOKEN_BUDGET = 2400` in `aelfrice.hook.user_prompt_submit`; set `AELFRICE_RETRIEVAL_TOKEN_BUDGET=1500` to keep 1,500).
  - Reached from the hook path: yes (`aelfrice.hook.user_prompt_submit` -> `DEFAULT_HOOK_TOKEN_BUDGET = 2400` -> `search_for_prompt(..., token_budget=...)`, overridden by `AELFRICE_RETRIEVAL_TOKEN_BUDGET`).
  - Measured on: CONFIG defaults wave 1 (1,177 real prompts across 8 stores) plus `tests/test_hook_user_prompt_submit.py::test_hook_default_budget_is_2400_and_session_start_core_stays_1500`, `tests/test_hook_user_prompt_submit.py::test_hook_retrieval_token_budget_env_overrides_2400_default`, and `tests/test_config_docs_sync_1968_1919.py::test_hook_budget_ceiling_and_bfs_weights_match_config_md` on `archon-ts`.
  - Precision: deterministic integer budget constant and environment-variable override (`DEFAULT_HOOK_TOKEN_BUDGET = 2400`, `AELFRICE_RETRIEVAL_TOKEN_BUDGET`; not a classifier).
