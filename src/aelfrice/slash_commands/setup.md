---
name: aelf:setup
description: Install the aelfrice hooks (UserPromptSubmit, Stop, PreToolUse, PostToolUse, PreCompact, PostCompact, SessionStart) in the host's settings.json and the statusline snippet.
allowed-tools:
  - Bash
---
<objective>
Wire aelfrice into the host so that every user prompt is augmented
with the most relevant locked beliefs and FTS5 hits from the local
memory store, and so that session activity flows back into the belief
graph without manual `aelf` invocations. By default `setup` installs
the full default-on hook bundle, not just one entry:

- `UserPromptSubmit` — the retrieval-injection hook (`aelf-hook`).
- `UserPromptSubmit` / `Stop` / `PreCompact` / `PostCompact` —
  transcript-ingest (`aelf-transcript-logger`).
- git `post-commit`, per repository: `aelf-commit-ingest`, which runs and stores nothing (#1698).
- `SessionStart` — session-warm + `<recent-work>` block (#887).
- `Stop` — stop-hook cadence dispatch (#749 / #871 / #876).
- `PreToolUse:Grep|Glob|WebSearch|WebFetch` — `aelf-search-tool-hook`
  (#134, default-on since v3.0.1 #738; the web tools joined in #1626).
- `PreToolUse:Bash` — the same `aelf-search-tool-hook` script with a Bash matcher (dispatches internally on tool_name; same wave).
- `PreToolUse:Bash` — pre-issue duplicate guard (`aelf-pre-issue-hook`): blocks `gh issue create` on Jaccard ≥ 0.5 overlap with existing issues/commits.
- `PreCompact`: bookkeeping for the context rebuilder's trigger mode. Opt-in,
  not part of the default bundle. The rebuild block itself ships after
  compaction on the default `SessionStart` hook.

The install also writes the statusline snippet and the bundled slash
bundle under `~/.claude/commands/aelf/`.

On the `claude` host, each default-on lane is opt-out through its own
`--no-<lane>` flag — `--no-pre-issue-guard`, `--no-statusline`, and the
rest. `--rebuilder` adds the opt-in `PreCompact` bookkeeping entry. Run
`aelf setup --help` for the full claude-host flag list.

On the `codex` host, `aelf setup --host codex` accepts only `--force`,
`--codex-skills` / `--no-codex-skills`, `--status-message TEXT`, which
writes TEXT as the Codex `statusMessage` of the retrieval, SessionStart,
and stop handlers (#1812), and `--commit-ingest` / `--no-commit-ingest`,
which controls the per-repository git `post-commit` commit-ingest hook
block (#1907). It reads none of the other claude-host flags above, so it
refuses any of them with exit 2 and changes nothing (#1429). `aelf unsetup
--host codex` accepts only `--host` and `--commit-ingest` /
`--no-commit-ingest`. Pass no other options to either command on this
host.
</objective>

<process>
Run: `aelf setup`

On the `claude` host, the install scope is auto-detected by default:
`project` (writing `<root>/.claude/settings.json`) if the current
directory has a `.venv` matching the active interpreter, else `user`
(`~/.claude/settings.json`). Each recorded command is the absolute path
of the corresponding script entry-point (project venv for project scope,
`$PATH` resolution for user scope). To force a scope, pass `--scope user`
or `--scope project`; to write to an explicit location, pass
`--settings-path PATH`. These are claude-host flags: the `codex` host
refuses them (see the objective above). The command is idempotent:
running it twice results in exactly one matching entry per lane.

Display the output verbatim. Do not add commentary.
</process>
