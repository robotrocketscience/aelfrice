# 0008 — Model labeling runs through the host, never an API key

- **Status:** Accepted
- **Date:** 2026-11-21
- **Deciders:** @robotrocketscience

## Context

The classifier routes `aelf onboard --llm-classify` and `aelf doctor --classify-orphans` ask the user for a separate, paid API key, though every user already runs an agent host with a subscription. Onboarding through `/aelf:onboard` already labels beliefs with the host's own agents and needs no key.

## Decision

All small-model labeling runs through the host's own agents or CLI, on the user's subscription.

- The package drops `aelf onboard --llm-classify`, its `[onboard.llm] enabled` setting in `.aelfrice.toml`, and `aelf doctor --classify-orphans`, and no module reads an API key.
- Background labeling runs as a detached `claude -p` child (`runner_argv` at `src/aelfrice/core_gate_background.py:298-323`). The child runs the smallest model alias, with no tools (`--tools ""`), hooks off through a per-run settings file, and a per-run cost cap (`--max-budget-usd`, `RUNNER_BUDGET_USD` at line 86).
- The child's environment is an allowlist of the parent's (`runner_env`, line 326), so no API-key variable reaches it and the run always uses the CLI's login.
- Background labeling runs only where the `claude` CLI is on `PATH` (`find_claude`), and the Stop hook skips it on the Codex host (`src/aelfrice/hook.py:8046`).
- The requested model tier is a request to the host, not a guarantee.

## Alternatives considered

- **Keep the API-key route as a fallback.** Rejected: it keeps key handling and a second bill for a path the host already covers.

## Consequences

- **Positive:** no key handling and no second bill.
- **Negative:** a host with no CLI child, or a user whose only login is an API-key variable, gets no background labels.
- **Neutral:** the `[onboard-llm]` extra and its SDK pin go with the removed routes. Background labeling runs on Windows since PR #1833; #1761 stays open for one run on a real Windows host. Not built: both options still parse on main, the two routes read the key at `src/aelfrice/cli.py:918` and `src/aelfrice/cli.py:9038`, and the classifier's gate reads it at `src/aelfrice/llm_classifier.py:754-755`. #2029 removes them.
