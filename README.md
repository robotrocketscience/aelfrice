<p align="center"><img src="docs/assets/01-hero-kulili.png" width="100%" alt="A figure of shimmering cloud rising from a dark sea, weaving threads of light into a constellation of beliefs"></p>

# aelfrice

[![PyPI](https://img.shields.io/pypi/v/aelfrice.svg)](https://pypi.org/project/aelfrice/)
[![Python](https://img.shields.io/pypi/pyversions/aelfrice.svg)](https://pypi.org/project/aelfrice/)
[![License](https://img.shields.io/pypi/l/aelfrice.svg)](LICENSE)
[![CI](https://github.com/robotrocketscience/aelfrice/actions/workflows/ci.yml/badge.svg)](https://github.com/robotrocketscience/aelfrice/actions/workflows/ci.yml)
<!-- bench-canonical-badge:start -->
[![Reproducibility](https://img.shields.io/badge/reproducibility-partial%20%286%2F11%20adapters%29-yellow)](docs/design/v2_reproducibility_harness.md)
<!-- bench-canonical-badge:end -->

**aelfrice gives an AI coding agent a local memory: before the model reads each prompt, a hook adds your locked beliefs and the best-ranked matches to it.** An agent forgets your corrections between sessions, so you repeat them. A belief is one statement that aelfrice has stored.

- aelfrice stores sentences from your prompts as beliefs. `/aelf:onboard` adds your docs, docstrings, recent commit subjects, and past session transcripts. The git hook that `aelf setup` installs runs after each commit and stores nothing.
- Nothing locks a belief automatically: a belief becomes ground truth only when you lock it with `/aelf:lock` (or approve a proposed trigger with `aelf lock --approve-trigger`).
- Retrieval uses an entity index and BM25 over local SQLite and needs no account, telemetry, embeddings, or LLM.

By default, aelfrice checks PyPI for updates and runs your `claude` CLI in the background to label new core beliefs, and `/aelf:onboard` classifies with your agent's model. See the [privacy document](docs/user/PRIVACY.md).

## Beliefs

Each belief records its source, type, and Bayesian confidence score. Every 12 logged lines (about six prompts and replies), aelfrice stores each sentence of your prompts as a fact, correction, preference, or requirement, with code blocks removed. A sentence keeps its inline code and URLs, so you can search for a command or a link, but they don't affect whether aelfrice stores the sentence or which type it gets. It skips noise, hedged ideas such as "maybe we could", sentences that end in a question mark, sentences under 10 characters once their inline code and URLs are removed, and the model's replies. So a search can't find ``Use `widget.py`!``. A URL with a query string or an `@`, inline code with an `=` or a credential word such as `token:` or `bearer`, and either one with a known key shape or a long random string, stay removed. That isn't a general secret scanner: see the [privacy document](docs/user/PRIVACY.md#secrets-in-your-prompts), and use `aelf scrub` to scan or redact credential-shaped text already in a store.

`/aelf:confirm` and `aelf feedback` change a belief's confidence, as does praise such as "perfect" for an answer it informed. Complaints such as "that's wrong" count only with [negative sentiment feedback](docs/user/CONFIG.md) on.

At non-compaction session starts, `aelf-session-start-hook` emits locked rules followed by the most-trusted unlocked memories. On each prompt, the prompt hook keeps decisions (`requirement`), preferences (`preference`), and locked rules whole and shrinks looser kinds (`factual`, `correction`, `speculative`) to their first sentence plus the belief ID so more memories fit in the prompt budget. Unlocked beliefs retrieved during a session without direct positive use feedback fade on Stop (`aelf-stop-hook` drops their score once per session unless reverted by feedback), while locked rules never fade. Once confidence moves on evidence, the prompt hook enables an unseen-memory exploration slot automatically.

Locks can carry `--trigger` conditions (`word:phrase`, `action:pattern`, or `next-action`), fire only when matched, print at most once per hook output, and wait for `aelf lock --approve-trigger` before agent proposals (`--propose-trigger`) take effect. When locks exceed the hook character limit, `UserPromptSubmit` and `PreToolUse` rank overflowing locks by relevance so rules closest to the prompt stay. Before mutating or executing tool calls, `PreToolUse` (`aelf-search-tool-hook`) checks active prohibitive user locks and blocks violations across `Bash`, `Edit`, `Write`, `MultiEdit`, `NotebookEdit`, and Antigravity file/shell tools.

By default, `UserPromptSubmit` excludes non-locked beliefs already injected earlier in the same session and refills freed budget slots across retrieval lanes (`[user_prompt_submit_hook] skip_seen_beliefs_enabled = true`, `AELFRICE_SKIP_SEEN_BELIEFS=0` disables), while user-scope locks (`aelf lock --user`) accept `--project` filters matching repository names, linked worktrees, or path prefixes. On edit calls and non-search shell commands, `PreToolUse` reinjects top BM25-relevant unconditional locks within a 300-token cap; on `Stop`, aelfrice proposes locking repeated earlier-session user rules; and `aelf-subagent-stop-hook` captures dispatched subagent final reports on Claude `SubagentStop` and Antigravity `PostToolUse` (`invoke_subagent`) as `agent_inferred` beliefs. Two opt-in diagnostics are off by default: `[user_prompt_submit_hook] gated_locks = true` (`AELFRICE_GATED_LOCKS=1`) gates unconditional locks on prompt 2+ by rare Porter stems or active categories, and `[hook] used_memory_capture = true` (`AELFRICE_USED_MEMORY_CAPTURE=1`) logs agent-reported `AELF-USED:` IDs in `used_memory_reports` without changing belief confidence.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/how-it-works-dark.png">
    <img src="docs/assets/how-it-works-light.png" width="100%" alt="How aelfrice works. At session start the context window holds the host's system prompt and tool definitions, CLAUDE.md, and an aelfrice-baseline block of your locked rules. On each turn, three paths run: the prompt hook, and a search hook that fires whenever the model searches, query the store (locks always, the entity index, and BM25), ranks locks first, then entity matches, then BM25 hits weighted by confidence, and adds an aelfrice-memory block to what the model reads; a typed /aelf:lock writes a locked belief that is injected at every session start and every prompt; and after each reply the Stop hook logs the turn, and every 12 logged lines your sentences are ingested as beliefs, each linked to the one before by a TEMPORAL_NEXT edge. The ranking follows each prompt: two example prompts return different orders. All three paths read or write one local SQLite belief graph.">
  </picture>
</p>

## Installation

aelfrice supports the `claude` CLI fully and Antigravity via `--host antigravity`. Codex support works via `--host codex` with `"additionalContextLimit": 9500` on context handlers, `SessionStart` hooks on `startup|resume|clear|compact|fork`, and per-repository git `post-commit` ingest; two Codex differences remain:

- Codex keeps hook output over about 2,500 tokens in a file and gives the model only a preview, so a large memory block can reach the model cut short.
- Codex shows no persistent terminal status bar when aelfrice runs (though `SessionStart` emits upgrade banners and opt-in `[hook] summary_line = true` or `--status-message` notices via `systemMessage`).

Running `aelf setup --host antigravity` writes the named `aelfrice` hook into `$ANTIGRAVITY_HOME/hooks.json` (or `~/.gemini/config/hooks.json`) while preserving unrelated named hooks, installs Antigravity skills, emits `injectSteps` envelopes for `SessionStart` and `PreInvocation`, and blocks prohibited `PreToolUse` calls with a `deny` decision. Gemini CLI isn't supported.

You install aelfrice once on each machine, then onboard each project.

### Install on your machine

Run these commands in a terminal, from any folder:

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. Install aelfrice:

   ```bash
   uv tool install aelfrice
   ```

   If uv warns that a folder isn't on your `PATH`, run `uv tool update-shell`, then open a new terminal.

3. Connect aelfrice to your agent:

   ```bash
   aelf setup
   ```

   This adds the hooks and `/aelf:` commands for every project on the machine. On a `uv tool` install for Claude, the first `aelf` command (other than `setup`, `unsetup`, `uninstall`, or `doctor`) also merges the default hooks at user scope automatically unless `AELFRICE_NO_AUTO_INSTALL=1` is set. On Antigravity, run `aelf setup --host antigravity` instead (using `/aelf-*` skills and `aelf statusline --host antigravity`, unless `--no-statusline`); on Codex, run `aelf setup --host codex`, then trust the hooks with `/hooks`. Codex uses `$aelf-*` in place of `/aelf:`.

To have your agent run these steps, paste this prompt into it, then exit and start a new session:

```text
Install aelfrice from github.com/robotrocketscience/aelfrice for all my projects, following its README, and verify the install with aelf doctor.
```

### Onboard a project

1. Start your agent in the project's folder. If the agent was already open before setup, exit it first so that it loads the new commands.

   ```bash
   cd ~/projects/my-app
   claude
   ```

2. In the agent, scan the project. The `.` means the current folder.

   ```text
   /aelf:onboard .
   ```

   On Codex, run `$aelf-onboard .` instead; on Antigravity, run `/aelf-onboard .` (which pins `flash` rather than `flash_lite`). The command asks which model to use and shows what each costs, then shows the estimated time before it starts. Choose the low-cost model, which is the default and the one the command recommends. The scan uses your agent's existing plan and needs no API key. To scan without a model, add `--no-subagents`.

3. Lock your first belief:

   ```text
   /aelf:lock never push directly to main
   ```

aelfrice then runs without further commands. To check the install, run `/aelf:doctor` (`aelf doctor --host antigravity` on Antigravity, `aelf doctor --host codex` on Codex). The [installation guide](docs/user/INSTALL.md) covers every option.

Each git repository keeps its own store, in its `.git` folder. Folders outside git share one store at `~/.aelfrice/memory.db`. On Claude and Codex, `aelf setup` adds a git `post-commit` hook only to the repository you run it in (`--no-commit-ingest` opts out), and the commit hook stores nothing. Antigravity doesn't get this hook.

<p align="center"><img src="docs/assets/retrieval-lanes.png" width="88%" alt="An illustrative schematic of the retrieval lanes of aelfrice over a belief graph: locked beliefs pinned at the query, keyword seeds from full-text search spreading outward, an optional typed-edge graph walk, and a structural lane for marker queries."></p>

## Commands

| Command | Does | Use when |
|---|---|---|
| `/aelf:lock <text>` | Locks a belief as ground truth for every prompt (`aelf lock` also supports `--trigger` and `--propose-trigger` / `--approve-trigger`). | Must always hold. |
| `/aelf:search <query>` | Lists matches, locks first. A hook also runs it on the agent's Grep, Glob, WebSearch, WebFetch, and Bash `grep` or `rg` calls and appends the results. | Checking a topic. |
| `/aelf:locked` | Lists locked beliefs. | Reviewing locks. |
| `/aelf:onboard <path>` | Scans a project and stores what it learns. | New project. |
| `/aelf:status` | Shows the store in use, the rule that chose it, counts of beliefs, threads, locks, feedback, and phantoms, and a 7-day per-store feature table. | Health check. |
| `/aelf:doctor` | Checks hooks and store; exits nonzero on failure. Also validates edges against declared endpoint and graph invariants. | After setup, or no injection. |
| `/aelf:unlock <id>` | Removes a belief's lock. | Lock no longer applies. |
| `/aelf:confirm <id>` | Raises a belief's confidence without locking it. | Proved right, but not a rule to lock. |
| `/aelf:review` | Writes a keep, remove, or lock checklist, then applies your verdicts. | Weekly cleanup. |
| `/aelf:retire <id>` | Hides a belief from retrieval until `/aelf:restore`. | Wrong or outdated. |
| `/aelf:wonder <topic>` | Stores research on a topic as speculative beliefs. | The store has a gap. |
| `/aelf:reason <query>` | Walks the graph and reports a verdict and suggested updates. | A structured answer. |

<details>
<summary>More commands</summary>

| Command | Does | Use when |
|---|---|---|
| `/aelf:setup` | Installs the hooks into your agent. | Install, or broken hooks. |
| `/aelf:show <id>` | Prints one belief in full with its origin and confidence. | Inspecting one belief. |
| `/aelf:core` | Lists locked, recurring, and high-confidence beliefs. | Seeing what the store relies on. |
| `/aelf:feed` | Shows the belief-write log. | Auditing recent writes. |
| `/aelf:tail` | Streams hook injections per prompt and session start. | Checking injections. |
| `/aelf:stale` | Lists old beliefs not retrieved recently. | Pruning. |
| `/aelf:restore <id>` | Brings back a retired belief. | Mistaken retire. |
| `/aelf:delete <id>` | Deletes a belief permanently. | Retire is not enough. |
| `/aelf:promote <id>` | Marks an agent-inferred belief as user-validated. | The agent got it right. |
| `/aelf:speculative` | Lists unlocked beliefs, most-supported first. | Auditing unlocked beliefs. |
| `/aelf:scope-out <text>` | Hides matching beliefs for this session. | Off-task this session. |
| `/aelf:category` | Binds belief groups to trigger keywords; injection is off by default. | Task-specific beliefs. |
| `/aelf:graph <id>` | Emits the graph around a belief as DOT or JSON. | Visualizing links. |
| `/aelf:introspect` | Shows beliefs by session or project, with confidence and grounding. | Judging captures. |
| `/aelf:rebuild` | Prints the context block the rebuilder would restore. | Debugging context after compaction. |
| `/aelf:audit-claude-memory` | Compares locked beliefs with your agent's `MEMORY.md` index. | Keeping both consistent. |
| `/aelf:eval` | Runs the relevance-calibration harness on a `--corpus`. | Measuring retrieval quality. |
| `/aelf:upgrade` | Upgrades to the latest release. | A new version is out. |
| `/aelf:uninstall` | Removes the hooks and keeps, deletes, or archives the store. `uv tool uninstall aelfrice` removes the package. | Removing aelfrice. |

</details>

The [command reference](docs/user/COMMANDS.md) lists the terminal form of each command, such as `aelf lock "..."`.

### Terminal maintenance commands

| Command | Does | Use when |
|---|---|---|
| `aelf backfill` | Applies two-pass relabeling to a random batch of active, unlocked, non-speculative beliefs. | Updating stored belief types. |
| `aelf migrate --upgrade` | Upgrades the active store on a sibling copy, prints a before-and-after report, and swaps it in only after confirmation. | Upgrading the store schema. |
| `aelf resolve` | Resolves contradicting pairs with `SUPERSEDES` and `RESOLVES` edges. | Settling conflicts. |
| `aelf scrub` | Dry-run scans a store and companion JSONL logs for credential shapes; `--apply` deletes matches, redacts logs, and vacuums. | Scrubbing credentials from stores. |
| `aelf doctor --clean-commit-triples` | Deletes legacy commit-triple edges and unprotected stub beliefs (undoable with `--restore-commit-triples`). | Cleaning pre-v6 commit triples. |

## Belief types and edges

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/belief-graph-dark.png">
    <img src="docs/assets/belief-graph-light.png" width="100%" alt="An illustrative belief graph of eight beliefs, colored by type. A locked factual belief, never push directly to main, has no edges: a lock is injected whether or not anything links to it. A requirement, the release checks must include pyright, is DERIVED_FROM a factual belief, the publish script runs the release checks. A factual belief from a commit, publish.sh runs pytest and pyright, SUPPORTS the requirement and IMPLEMENTS the publish-script belief. A correction, do not deploy staging from main and use the release branch, is TEMPORAL_NEXT after the publish-script belief and SUPERSEDES an older factual belief, staging deploys from main. A preference, I prefer small atomic commits, is TEMPORAL_NEXT after the correction. A speculative belief, drawn as a hollow outline, cache the wheel build between releases, RELATES_TO the publish-script belief.">
  </picture>
</p>

Every belief has one type. A rule-based classifier types transcript text; `/aelf:onboard` uses your agent's model by default. Text from `/aelf:lock` is `factual`. Locking does not change a belief's type.

| Type | Holds | Assigned when |
|---|---|---|
| `factual` | A statement about the project or world. | No other rule matches. |
| `correction` | A fix to something said earlier. | The correction detector matches it. A sentence that also states a rule is a correction only when it announces one, with a word such as "actually" or "instead", a reference such as "we agreed", or a leading "No,". |
| `requirement` | A rule that has to hold. | Contains "must", "required", or similar, and the correction rule above doesn't apply. |
| `preference` | How you like things done. | Contains "I prefer", "always use", or similar. |
| `speculative` | A phantom: a guess that isn't trusted yet. | `/aelf:wonder` writes it (or `/aelf:onboard` when marked by a subagent). |

Edges link a source belief to a target belief. Today, only `TEMPORAL_NEXT` and `DERIVED_FROM` are written automatically during transcript ingest (for newly inserted beliefs; turns that only corroborate existing beliefs do not add new `TEMPORAL_NEXT` links, and existing stores without a per-store backfill marker are backfilled once on first writable open). Earlier releases also stored edges from relation phrases in commit messages, such as "X supersedes Y". The commit hook no longer stores anything, but a store from an earlier release keeps the beliefs and edges that hook wrote, and retrieval still reads them.

| Edge | Meaning | Written by | Default |
|---|---|---|---|
| `TEMPORAL_NEXT` | Stored right after the target in the same session. | Transcript ingest, for each new belief. | Yes |
| `DERIVED_FROM` | Follows from the target: the previous turn, or an earlier clause in the same turn. | Transcript ingest. | Yes |
| `RELATES_TO` | Same topic as the target. | `/aelf:wonder`, and `/aelf:onboard` (marked `writer = "onboard"`, ignored by default readers until enabled). | When run |
| `SUPPORTS` | Evidence for the target. | `/aelf:onboard` (marked `writer = "onboard"`, ignored by default readers until enabled). | When run |
| `CITES` | Mentions the target. | Ingest records candidate rows in `edge_log` (`applied = 0`, log-only; not written as a graph edge). | Log-only on ingest |
| `CONTRADICTS` | Conflicts with the target. | Ingest relationship detector; `/aelf:onboard` also writes it marked `writer = "onboard"` (ignored by default readers until enabled). | Off unless `[relationship_detector] auto_detect = true` |
| `SUPERSEDES` | Replaces the target. | `aelf resolve` (keeps each contradicting pair's winner), and `/aelf:onboard` (marked `writer = "onboard"`, ignored by default readers until enabled). | When run |
| `POTENTIALLY_STALE` | Flags an older target as possibly stale. | `/aelf:doctor --detect-stale` (recorded in `edge_log`, outside `edges`). | When run |
| `RESOLVES` | A contradicting pair's winner resolves the loser. | `aelf resolve`, beside each `SUPERSEDES` edge ([issue #1658](https://github.com/robotrocketscience/aelfrice/issues/1658)). | When run |

`IMPLEMENTS` and `TESTS` edges were removed in v6.0.0; legacy stores containing them still read cleanly, and `aelf doctor --clean-commit-triples` removes those legacy commit-triple rows.

<p align="center"><img src="docs/assets/02-eterne-hrr.png" width="88%" alt="A pen-and-ink figure holding a sword, with ranks of armored figures branching above and behind him like a tree"></p>

## Documentation

- [Quickstart](docs/user/QUICKSTART.md)
- [Architecture](docs/concepts/ARCHITECTURE.md)
- [Configuration](docs/user/CONFIG.md)
- [Philosophy](docs/concepts/PHILOSOPHY.md)
- [Comparison](docs/concepts/COMPARISON.md)
- [Privacy](docs/user/PRIVACY.md)
- [Limitations](docs/user/LIMITATIONS.md)
- [Changelog](CHANGELOG.md)
- [Contributing](CONTRIBUTING.md)

[MIT license](LICENSE)
