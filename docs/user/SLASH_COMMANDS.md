# Slash commands

`src/aelfrice/slash_commands/` holds thirty-one markdown files. Each file is a thin wrapper over the command-line interface (CLI): `/aelf:foo` invokes `aelf foo` against the active project's database. After you run `aelf setup`, the files appear as `/aelf:*` in the host.

The set tracks the release history: the v1.2.0 CLI consolidation, the v1.4.0 `rebuild` promotion, the v2.0 reasoning surfaces, the v2.x `eval` calibration surface, the v3.3.0 `/aelf:graph` visualization (#629) and `/aelf:scope-out` session-scoped retrieval exclusion (#856), the v3.5 belief-hygiene additions (`/aelf:feed`, `/aelf:stale`, `/aelf:review`, `/aelf:speculative`, `/aelf:audit-claude-memory`), the v4.0 belief-curation additions (`/aelf:introspect`, `/aelf:retire`, `/aelf:restore`, #1081), the v4.x `/aelf:category` keyword-triggered categories (#1126), and the v4.x `/aelf:show` belief-by-id lookup (#1553).

The slash files cover the everyday user-facing surface, plus a few operator workflows where one keystroke matters (`/aelf:uninstall`, `/aelf:upgrade`). The hidden subcommands without a slash command are `backfill`, `bench`, `cadence-score`, `clamp-ghosts`, `context`, `core-gate`, `demote`, `export-canvas`, `feedback`, `gate`, `health`, `ingest-transcript`, `label`, `project-warm`, `regime`, `resolve`, `session-delta`, `spine`, `stats`, `statusline`, `store`, `unsetup`, `upgrade-cmd`, and `validate`. Those subcommands and the per-hook entry points stay callable from the CLI for scripting and backward compatibility, and neither group appears as a slash command.

The visible CLI verbs `export-obsidian`, `migrate`, `reconcile-claude-memory`, `scan-derivation`, `scrub`, and `sweep-feedback` are also CLI-only. They are operator and scripting flows, not a per-turn agent surface.

`aelf setup` installs all the slash-command files into `~/.claude/commands/aelf/`, and it prunes any stale file that a rename left behind, such as `stats.md` after the v1.2.0 rename to `status.md`. To keep the set current after an upgrade, run `aelf setup` again. Nothing else is needed.

Each file calls `aelf` by name, so the host's shell finds it through your `PATH`. The files don't call `uv run aelf`, because `uv run` initializes and locks a cache before aelfrice starts, so a read-only cache stops the command. It also resolves the project in the current directory: under a `pyproject.toml` it creates `.venv` and `uv.lock`, it stops when uv can't resolve the project, and a different aelfrice in the project's environment shadows your `uv tool` install even when that environment isn't active ([#1413](https://github.com/robotrocketscience/aelfrice/issues/1413), [#1857](https://github.com/robotrocketscience/aelfrice/issues/1857)). An environment you activate still comes first on your `PATH`, so its `aelf` runs instead of your `uv tool` install.

If `aelf` isn't on your `PATH`, a slash command stops with a command-not-found error. After `uv tool install`, run `uv tool update-shell`, open a new terminal, and restart any running agent, because a running agent keeps the `PATH` it started with. With only a source checkout, `uv tool update-shell` doesn't help: activate the checkout's `.venv` before you start the agent, or install the tool. In a source checkout, a slash command runs the `aelf` on your `PATH`, which is the checkout's code only when its `.venv` is active. To run the checkout's code otherwise, run `uv run aelf` in a shell.

`/aelf:setup` picks its scope from the `aelf` it runs. From a project whose environment holds aelfrice, `uv run aelf setup` wrote the project's `.claude/settings.json`. `/aelf:setup` now writes `~/.claude/settings.json` unless that environment is active. If you ran the wrapped form in such a project and now run `/aelf:setup`, both files hold `aelf-hook` under different paths. `aelf setup` and `aelf doctor` compare hook entries within one file, so neither reports this, and each `aelf-hook` run injects your locked beliefs. Whether your host runs both entries isn't verified. To keep only the user file, run `aelf unsetup --scope project` from the project, then run `aelf setup`, because `aelf unsetup` also removes the slash commands.

## Reference

| Slash | Argument hint |
|---|---|
| `/aelf:onboard` | the path to the project directory |
| `/aelf:search` | a keyword query |
| `/aelf:show` | a belief id, or a prefix of one that exactly one belief starts with. Prints that belief: the content in full, and the origin, lock level, retention class, posterior, timestamps, and scope. It addresses the row by id rather than searching the content, so an ambiguous prefix names the candidates and exits 1 instead of guessing. A retired belief is reachable, and prints `status: retired`. The command changes no belief, and it reads a store you can't write — see [the command reference](COMMANDS.md) for what the store open does pay. v4.x+ ([#1553](https://github.com/robotrocketscience/aelfrice/issues/1553)). |
| `/aelf:lock` | the statement to lock. Precede it with `--user` to write a user-scope lock that every repository shares ([#1681](https://github.com/robotrocketscience/aelfrice/issues/1681)); no other flag is accepted. To copy a repository lock into the user store, run `aelf lock --promote-user <id>` in a shell. |
| `/aelf:unlock` | a belief id, optionally preceded by `--user` for a user-scope lock. Drops the lock without changing the origin tier. |
| `/aelf:locked` | (none) |
| `/aelf:confirm` | a belief id. Bumps the posterior without freezing the belief. |
| `/aelf:promote` | a belief id. Promotes `agent_inferred` to `user_validated`. From v3.0 it accepts `--to-scope SCOPE`, which flips the federation visibility in the same call (#689). |
| `/aelf:delete` | a belief id. A locked belief requires `--force`, `--yes` skips the prompt, and `--user` deletes from the user store. |
| `/aelf:core` | optional `--json` and `--locked-only`. Surfaces the load-bearing beliefs. |
| `/aelf:status` | (none). Prints the output of `aelf status` as is: the store path and the rule that chose it, then the belief, thread, lock, feedback, and phantom counts. Renamed from `stats` at v1.2.0. |
| `/aelf:doctor` | optional `[hooks\|graph]`, `--user-settings`, and `--project-root` |
| `/aelf:tail` | optional `--filter`, `--since`, and `--no-follow`. Live-tails the hook-injection audit log. |
| `/aelf:setup` | optional `--scope`, `--command`, `--transcript-ingest`, and others |
| `/aelf:upgrade` | (none). Performs the upgrade itself: it detects the install context, then runs `uv tool upgrade aelfrice` in Bash. For a legacy pipx or pip install, it runs the uninstall-and-migrate-to-uv command instead, per #730. Bash is a separate process, so there's no mid-process interpreter replacement. It then runs `aelf setup` to refresh the slash-command bundle, and clears the stale update-banner cache. The advisory `aelf upgrade-cmd` CLI verb still exists for scripted use. |
| `/aelf:uninstall` | one of `--keep-db`, `--archive`, or `--purge` |
| `/aelf:rebuild` | optional `--n N`, `--budget T`, and `--transcript PATH`. Fires the context rebuilder manually. v1.4.0+ |
| `/aelf:reason` | keyword query — since v2.0+ (#389) it walks the belief graph from BM25-seeded starting points; at v3.0+ ([#645](https://github.com/robotrocketscience/aelfrice/issues/645) R3, [#690](https://github.com/robotrocketscience/aelfrice/issues/690), [#713](https://github.com/robotrocketscience/aelfrice/issues/713)) it expands into a three-step orchestrator: (1) run `aelf reason --json` and print the chain; (2) fan out one Task subagent per `payload.dispatch[i]` with a role-tagged prompt (Verifier / Gap-filler / Fork-resolver derived from VERDICT + ImpasseKind); (3) print a `SUGGESTED UPDATES` section that maps `payload.suggested_updates[*]` to `aelf feedback` close-the-loop directions. Peer hops in foreign scopes are annotated `[scope:<name>]`. |
| `/aelf:wonder` | two modes (v3.0+, [#542](https://github.com/robotrocketscience/aelfrice/issues/542) / [#552](https://github.com/robotrocketscience/aelfrice/issues/552)). **No-argument mode, or `--seed`**, lists the beliefs related to a seed belief from the v2.0 graph walk (`--top N`, `--emit-phantoms`) and merges nothing. **The positional `QUERY`**, or the deprecated `--axes QUERY` alias, runs `aelf wonder "QUERY"`. The host agent then fans out one research task per axis, with the axis name, the search hints, and the gap context. It collects each task's research document into a JSONL file of `{axis_name, content, anchor_ids}` rows, then hands the file to `aelf wonder --persist-docs FILE`, which materializes one phantom per axis through `wonder_ingest`. The command recognizes the agent-count shorthand `quick N-agent` / `deep N-agent`. The phantom-store integration shipped at v3.0; before v3, the slash command only emitted candidates. |
| `/aelf:eval` | optional `--corpus PATH`, `--k N`, `--seed N`, and `--json`. Runs the relevance-calibration harness (P@K / ROC-AUC / Spearman ρ) ratified at #365. |
| `/aelf:graph` | the positional `belief-id-or-keyword`, which is an anchor that Best Matching 25 (BM25) can resolve. Omit it when you use `--seed-id`. The other arguments are the repeatable `--seed-id ID`, `--hops N` (default 2), `--format dot\|json`, and `--preview-chars N` (default 80). Emits a subgraph with color-coded edges for all 11 edge types; the legend is in `aelf graph --help`. Nodes are shaded by lock status and posterior bucket: locked cyan, high-posterior green, low-posterior red. v3.3+ ([#629](https://github.com/robotrocketscience/aelfrice/issues/629)). |
| `/aelf:scope-out` | `pattern` (positional), or `--list`, or `--clear`. Suppresses the beliefs whose content contains a case-insensitive substring. The suppression covers this session's hook retrieval, and clears itself when a new session starts. For federation visibility, use `aelf promote` or `aelf demote --to-scope` instead. v3.3+ ([#856](https://github.com/robotrocketscience/aelfrice/issues/856)). |
| `/aelf:feed` | optional `--limit N`, `--since DUR` (5m / 2h / 1d), and `--json`. Reads the belief-write event log at `<git-common-dir>/aelfrice/feed.jsonl`, which holds lock, onboard, wonder-promote, and feedback rows. v3.5+. |
| `/aelf:stale` | `--older-than DAYS` and `--cold-for DAYS`. Lists the beliefs that meet both conditions: `created_at` is older than N days, and `last_retrieved_at` is NULL or older than M days. There's no decay model — the thresholds are plain windows (defaults: 30 days old, 14 days cold). v3.5+. |
| `/aelf:review` | a single invocation runs the full cycle. First, `aelf review --generate` writes `.aelfrice/review.md` with up to 10 oldest-unconfirmed beliefs as a checkbox file. The slash command then pauses while you edit the verdicts. After you confirm, it runs `aelf review --apply` in the same flow, applying the keep, remove, and lock decisions. v3.5+ ([#936](https://github.com/robotrocketscience/aelfrice/issues/936)). |
| `/aelf:speculative` | optional `--origin TAG`, `--limit N`, and `--json`. Lists the non-user-locked (L1) beliefs sorted by α descending — the agent-inferred, ingested, and wonder-generated layer. v3.5+ ([#937](https://github.com/robotrocketscience/aelfrice/issues/937)). |
| `/aelf:audit-claude-memory` | optional `--project PATH` and `--json`. Runs a read-only cross-store deduplication audit between the locked aelfrice beliefs and the host's `~/.claude/projects/.../memory/MEMORY.md`, reporting potential duplicates, contradictions, and store-exclusive entries. v3.5+ ([#935](https://github.com/robotrocketscience/aelfrice/issues/935)). |
| `/aelf:introspect` | optional `--by session\|project`, `--session ID`, `--project CTX`, `--only-noise`, `--limit N`, and `--json`. A read-only honest-signal view over the active beliefs, grouped by session or by project. It surfaces the posterior μ, the recurrence, the grounding, the floated-versus-decided status, and the stranded-capture noise together. `--only-noise` is the retire shortlist. v4.0+ ([#1081](https://github.com/robotrocketscience/aelfrice/issues/1081)). |
| `/aelf:retire` | a belief id. A locked belief requires `--force`, and `--user` retires a belief in the user store. A reversible soft-delete: it drops the belief from retrieval and from search, but preserves the evidence trail. To undo it, run `/aelf:restore`. v4.0+ ([#1081](https://github.com/robotrocketscience/aelfrice/issues/1081)). |
| `/aelf:restore` | a belief id, and `--user` for a belief in the user store. The inverse of `/aelf:retire`: it clears `valid_to` and re-indexes the belief for search. On an already-active or unknown id, it's a no-op. v4.0+ ([#1081](https://github.com/robotrocketscience/aelfrice/issues/1081)). |
| `/aelf:category` | a sub-action passthrough: `init` / `add <name> [--always-on] [--keyword …] [--tool-glob …] [--file-glob …] [--lock …]` / `list` / `show <name>` / `set-trigger <name> …` / `assign <belief_id> <name>` / `unassign …` / `delete <name>`. The actions manage keyword-triggered belief categories. The `UserPromptSubmit` injection lane is default-off; enable it with `AELFRICE_BELIEF_CATEGORIES=1` or with `[belief_categories] enabled=true`. The lane is advisory and never blocks a tool call. v4.x+ ([#1126](https://github.com/robotrocketscience/aelfrice/issues/1126)). |

The behavior matches the CLI exactly — see [the command reference](COMMANDS.md). The v1.1.0 user-facing rename of `edges` to `threads` doesn't surface here, and the program name remains `aelf`.

## Pick a surface

| Caller | Use |
|---|---|
| You, in Claude Code | `/aelf:*` slash command |
| You, in Codex CLI | `$aelf-*` agent skill — see [Codex host](#codex-host-aelf--skills) |
| Shell or script | `aelf` CLI — see [the command reference](COMMANDS.md) |
| Tests / embedded | the library functions in `aelfrice.*` directly |

To remove the slash commands, run `aelf unsetup`. In one pass, it strips the hooks from `settings.json` and deletes the bundled files under `~/.claude/commands/aelf/`.

## Codex host: `$aelf-*` skills

Codex CLI has no `/aelf:*` slash namespace. Its equivalent of a slash command is an agent skill: a directory that holds a `SKILL.md` file, which carries a `name` and `description` frontmatter pair followed by the instructions. Codex discovers a skill from the user scope `~/.agents/skills/`. You invoke a skill explicitly as `$<name>`, and Codex also triggers a skill implicitly when a task matches the description. The Codex custom prompts under `~/.codex/prompts` are the closer 1:1 match to a slash file, but upstream deprecated those prompts in favor of skills, so aelfrice targets skills.

`aelf setup --host codex` installs the hook set into the Codex home's `hooks.json` (`$CODEX_HOME`, else `~/.codex`; #1052/#1427), and it also installs the `$aelf-*` skills into `~/.agents/skills/`. To install the hooks only, pass `--no-codex-skills`.

The skills are not a second copy. The installer generates each skill on install from the same `src/aelfrice/slash_commands/*.md` bundle that the default-host installer ships, so `/aelf:search` and `$aelf-search` never drift. The transform renames `aelf:foo` to `aelf-foo`, because a colon is invalid in a skill name and in a directory name; it reduces the frontmatter to the required `name` and `description`; and it prepends a short adapter preamble. That preamble defines `$ARGUMENTS`, because Codex has no positional-substitution engine, and it maps the `Task` fan-out tool onto the equivalent Codex mechanism. `Task` is the only tool name the adapter maps. The transform carries the `<objective>` and `<process>` body through with one edit: it rewrites `uv run aelf …` to a bare `aelf …`, which now changes only the sentence in `/aelf:upgrade` that warns against substituting `uv run aelf upgrade`. No absolute path is baked in: the generated skill resolves `aelf` through your shell's `PATH`, so it stays valid on another machine and on either shim family.

The four host-management skills are `$aelf-setup`, `$aelf-doctor`, `$aelf-uninstall`, and `$aelf-upgrade`. Each one carries an additional `<host-adapter>` note that steers every `aelf setup`, `aelf doctor`, `aelf unsetup`, and `aelf uninstall` invocation to its `--host codex` form. The transform also rewrites the description of `$aelf-setup` to name the codex-host artifacts: the Codex home's `hooks.json` (`$CODEX_HOME`, else `~/.codex`) and the `$aelf-*` skills. The bare commands would target another host's configuration (#1136), and `aelf uninstall` accepts `--host codex` for the same reason. The data disposition is host-independent, but the unsetup half then removes the codex hooks and skills.

The install is idempotent and prunes orphans. The installer writes an `AELFRICE-CODEX-SKILL` marker into every generated `SKILL.md`, and that marker gates both the replace path and the pruning: the installer replaces or removes only a marker-carrying `aelf-*` directory. It therefore never touches a hand-authored `aelf-*` skill, even when that skill's name collides with a bundled skill; it skips the skill, reports it, and never overwrites it. It leaves the other skills that share `~/.agents/skills/` alone too. When a removal is only partial (for example, a stray extra file keeps a skill directory non-empty), the installer prints a `[warn]` line instead of ignoring the case silently, and it never deletes recursively. `aelf doctor --host codex` reports the installed skill count, and `aelf unsetup --host codex` removes the marker-carrying skills and the hooks in one pass. Doctor also fails, with a `[FAIL]` line and exit 1, when the Codex wiring is installed but `aelf` doesn't resolve on your `PATH`. The supported `uv tool install aelfrice` puts `aelf` in a bin directory, so a name that doesn't resolve means that directory is off your `PATH` and no documented `aelf …` command runs by name. Fix it with `uv tool update-shell`. Since [#1413](https://github.com/robotrocketscience/aelfrice/issues/1413) the generated skills invoke `aelf` by name, so a skill does break the moment `aelf` leaves your `PATH` — which is what this check is for. Hook handlers are unaffected: `aelf setup --host codex` pins each one to an absolute path whenever it can resolve one. When no wiring is installed, doctor stays silent about `PATH` and exits 0 ([#1413](https://github.com/robotrocketscience/aelfrice/issues/1413)).

Two caveats are specific to the Codex host:

1. Codex runs a hook only after a per-hook trust approval, and only with the `hooks` feature on. That feature is stable and on by default — `codex features list` reports it as `stable true` on Codex 0.145 — so you only need to act when `config.toml` sets `[features].hooks = false`. With the hooks installed, `aelf doctor --host codex` treats that setting as a fault: it prints a `[warn]` line explaining it, a `[FAIL]` line, and exits 1. The `codex_hooks` flag that Codex 0.11x–0.12x used is retired; doctor still honors it when `config.toml` carries it. See the `next:` guidance that `aelf setup --host codex` prints. A skill needs no such approval.
2. Codex governs shell execution through its own sandbox policy and approval policy, rather than through a per-command `allowed-tools` allowlist. For that reason, the first `aelf …` that a skill issues might prompt for approval.

## `/aelf:upgrade` orchestrator flow

The `upgrade` slash file is the only `/aelf:*` command that doesn't pass straight through to a single CLI verb. It orchestrates four steps in sequence. The upgrade itself runs in a Bash subprocess, separate from the running `aelf` interpreter, so there's no mid-process interpreter replacement.

```mermaid
sequenceDiagram
    actor User
    participant SlashHost as Slash host
    participant Slash as /aelf:upgrade
    participant CLI as aelf CLI
    participant Bash

    User->>SlashHost: invoke /aelf:upgrade
    SlashHost->>Slash: load upgrade slash script

    Note over Slash: Step 1 — detect install context
    Slash->>CLI: aelf upgrade-cmd
    CLI-->>Slash: prints "run: <command>" or "up to date"
    Slash->>Slash: parse printed line
    Slash->>User: if up-to-date, print message and stop

    Note over Slash,Bash: Step 2 — execute upgrade via Bash
    Slash->>Bash: run <command> in subprocess
    Bash-->>User: stream stdout/stderr
    Bash-->>Slash: exit code
    Slash->>User: if non-zero, print captured output and stop

    Note over Slash,CLI: Step 3 — refresh slash bundle
    Slash->>CLI: aelf setup
    CLI-->>User: deploy/prune /aelf:* bundle

    Note over Slash,CLI: Step 4 — clear upgrade banner cache
    Slash->>CLI: aelf upgrade-cmd
    CLI-->>User: refresh cache so banner disappears
```

## `detect_reachable_installs()` — running-venv suppression

The function exposes every `aelf` install on the user's `PATH`, and it suppresses the venv that hosts the running interpreter. Without that suppression, `uv run` produces a "multiple installs detected" warning. That warning is spurious when only one persistent install is on the user's shell `PATH`.

```mermaid
flowchart TD
    A[detect_reachable_installs] --> B[init empty sites list]
    B --> C[compute uv_root]
    C --> D[compute pipx_root]
    D --> E[resolve all `aelf` on PATH → path_aelf_resolved]
    E --> F[_running_interpreter_aelf]

    F --> G{base_prefix != sys.prefix?}
    G -->|no| H[return None]
    G -->|yes| I[candidate = sys.prefix/bin/aelf]
    I --> J{candidate exists?}
    J -->|no| H
    J -->|yes| K[candidate.resolve]
    K -->|error| H
    K -->|ok| L[return resolved Path]

    H --> M[running_aelf = None]
    L --> M[running_aelf = resolved Path]

    M --> N[if uv_root: append InstallSite kind=uv_tool]
    N --> O[if pipx_root: append InstallSite kind=pipx]
    O --> P[iterate exe in path_aelf_resolved]

    P --> Q{exe under uv_root or pipx_root?}
    Q -->|yes| P
    Q -->|no| R{running_aelf is set AND exe == running_aelf?}
    R -->|yes| P
    R -->|no| S[append InstallSite kind=user_local_bin path=exe]
    S --> P

    P -->|done| T[return sites]
```

The source is `src/aelfrice/lifecycle.py`. Sourcery generated the diagrams for PR #513.
