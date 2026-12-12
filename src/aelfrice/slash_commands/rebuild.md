---
name: aelf:rebuild
description: Manually fire the context rebuilder. Prints the rebuild block (locked + session-scoped + L2.5/L1 hits) for the most recent session's turns in aelfrice's turn log.
argument-hint: (optional) `--n N` recent turns, `--budget T` token budget, `--transcript PATH` Claude Code session JSONL.
allowed-tools:
  - Bash
---
<objective>
Manually trigger the v1.4 context rebuilder. Same rebuild path as the
SessionStart hook on compaction (`source == "compact"`) in
`trigger_mode = "threshold"`, but explicit and unconditional — useful
for inspecting what the post-compaction hook emits, for the eval harness,
and for users running `trigger_mode = "manual"` (manual was only the
v1.4.0 default — the ship default has been `threshold` since v3.1.0,
#746) who want to fire the rebuild on demand.
</objective>

<process>
Run: `aelf rebuild $ARGUMENTS`
Display the output verbatim. Do not add commentary.
</process>
