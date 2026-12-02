# Search-tool hook

**Status:** shipped; **default-on as of v3.0.1** (#738). Both the
`PreToolUse:Grep|Glob|WebSearch|WebFetch` surface and the
`PreToolUse:Bash` (grep/rg/find/fd/ack) extension wire automatically via
`aelf setup`. Opt out per-hook
with `aelf setup --no-search-tool` / `--no-search-tool-bash` (opt-out
persists via `~/.aelfrice/opt-out-hooks.json`). Historical design
discussion below pre-dates the flip; treat the "default-OFF" / "gated
on telemetry" notes as the original v1.5.0 framing rather than current
state.

**Note (2026-10-03):** [#1626](https://github.com/robotrocketscience/aelfrice/issues/1626)
widened the matcher from `Grep|Glob` to `Grep|Glob|WebSearch|WebFetch`.
The hook reads `pattern` for Grep and Glob, `query` for WebSearch, and
`prompt` for WebFetch. The rest of this page describes the v1.2.x and
v1.5.0 design as it shipped, when the matcher was `Grep|Glob`, and
isn't rewritten. The shipped matcher is `SEARCH_TOOL_MATCHER` in
`src/aelfrice/search_tool_names.py`.

**Dependencies:** stdlib only. Consumes the v1.0 retrieval pipeline
([`aelfrice.retrieval.retrieve`](../../src/aelfrice/retrieval.py)) and
the v1.1.0 per-project DB resolution
([`aelfrice.cli.db_path`](../../src/aelfrice/cli.py)).
**Risk:** medium. Hook fires on every Grep/Glob tool call, so the
latency budget must be tight enough that the user does not perceive
the hook as making search "feel slow."

## Summary

A Claude Code `PreToolUse` hook that fires before a `Grep` or `Glob`
tool call, lifts the agent's search query out of the tool input,
runs the same query against the per-project belief store, and emits
the results back as `additionalContext`. The hook runs before the
tool, but the host shows `additionalContext` next to the tool's
result ([hooks reference](https://code.claude.com/docs/en/hooks)), so
the agent reads memory's answer beside the search's own output, after
it has already chosen the tool and its query (#1646). If memory
already has the answer, the agent can stop searching or refine its
next search; if not, the tool's result fills the gap.

```
the agent chooses Grep "directive-gate" in the project
        ↓
  PreToolUse hook fires (tool_name in {Grep, Glob})
        ↓
  extract query tokens from tool_input.pattern
        ↓
  retrieve(store, query, token_budget=...) → beliefs
        ↓
  emit additionalContext = "<aelfrice-search query=...>{results}</aelfrice-search>"
        ↓
  Grep runs
        ↓
  the agent reads the Grep result with the aelfrice context beside it,
  and decides its next step: search again, refine, or stop
```

## Motivation

Every retrieval-shaped tool call is an opportunity to surface
already-stored context. Without this hook, the only retrieval
trigger today is `UserPromptSubmit` — which fires once per user
turn, against the user's natural-language prompt. That is a
different and complementary surface from the agent's *own*
retrieval intent.

When Claude reaches for `Grep` in the middle of a multi-tool turn,
the search query is a precise, agent-formulated probe. Two payoffs:

1. **Stop-or-pivot.** If the project's belief store already
   contains the answer (a prior decision, a locked correction, a
   relevant past finding), the agent sees it beside the Grep's
   result. The Grep has already run (#1646), but the agent can stop
   searching there, or use the result for follow-up rather than
   discovery.
2. **Fill-the-gap.** When the store has nothing relevant, the
   hook surfaces "no matching beliefs" explicitly, distinguishing
   *consulted-and-empty* from *not-consulted*. This signals that
   the Grep result is the new substrate to learn from, and removes
   the ambiguity the agent currently faces ("did the memory check
   not happen, or was there no match?").

This hook is the inverse of the v1.2.0 commit-ingest hook. That one
*wrote* the graph after the agent acted, until it stopped writing in #2010. This one *reads* the graph
at the moment the agent acts. Together they close the loop: information
generated during normal session activity becomes context for the
next session's tool-decision points.

## Design

### Hook registration

A new entry point `aelfrice.hook_search_tool:main`, registered as
a Claude Code `PreToolUse` hook with matcher `Grep|Glob`. The hook
configuration matches on tool calls and emits a JSON object with
`hookSpecificOutput.additionalContext` to inject results.

Configuration lives under the user's `~/.claude/settings.json`. The
hook is wired by default at v3.0.1+ (`aelf setup` with no flags
installs both this hook and the Bash extension). Pass
`aelf setup --no-search-tool` to skip and persist the opt-out.

### Hook contract (PreToolUse)

stdin (one JSON object):

```json
{
  "hook_event_name": "PreToolUse",
  "tool_name": "Grep" | "Glob",
  "tool_input": { "pattern": "...", ... },
  "cwd": "...",
  "session_id": "..."
}
```

stdout (one JSON object on success; empty on no-op skip):

```json
{
  "hookSpecificOutput": {
    "hookEventName": "PreToolUse",
    "additionalContext": "<aelfrice-search query=\"...\">...</aelfrice-search>"
  }
}
```

Exit code: always 0. The hook is non-blocking. Any failure path
(empty query, store missing, retrieval exception) returns silently
without an `additionalContext` block.

### Query extraction

Both `Grep` and `Glob` tool inputs use the field `tool_input.pattern`.
Patterns range from raw regexes (`r"^\\s*git\\s+commit\\b"`) to
glob expressions (`"src/**/*.py"`) to plain phrases
(`"directive-gate"`). The hook extracts alphanumeric word tokens
of length ≥ 3 from the pattern and joins the first 5 with FTS5
`OR` to form a search query:

```
pattern = "experiments/*/HYPOTHESES.md"
tokens  = ["experiments", "HYPOTHESES"]   (3+ chars, alphanumeric)
query   = "experiments OR HYPOTHESES"
```

```
pattern = "src/aelfrice/hook_*.py"
tokens  = ["src", "aelfrice", "hook"]
query   = "src OR aelfrice OR hook"
```

Empty token sets (e.g., a pure-character glob like `"**/*.rs"`)
produce no query and the hook returns silently. The 5-token cap
prevents pathological queries from blowing FTS5 budget. The 3-char
minimum filters single-letter regex anchors and short noise.

### Budget framing

The hook calls `retrieve(store, query,
token_budget=INJECTED_TOKEN_BUDGET, l1_limit=INJECTED_L1_LIMIT)`. The
token budget is a quarter of the `retrieval.DEFAULT_TOKEN_BUDGET` the
CLI uses — 600 against 2400 — to keep the injection light. This is
auxiliary context, not the user's turn-level retrieval. The L1 limit is
lower for the same reason.

Since [#1526](https://github.com/robotrocketscience/aelfrice/issues/1526)
the call also passes `belief_cost_fn=_belief_line_cost`, because this
lane emits `[L0] <id-prefix>: <content>` truncated to
`PER_LINE_CHAR_CAP`, not the `<belief …>` element the other injection
lanes render. The budget number did not move; what a belief costs
against it did. So this budget is not comparable belief-for-belief with
`hook.DEFAULT_HOOK_TOKEN_BUDGET`, which is spent on a different line
shape.

The output block uses an XML-shaped envelope keyed on the *query
that was run*, so multiple search-tool injections in the same
turn can be distinguished:

```
<aelfrice-search query="...">{l0+l1 results, one per line}</aelfrice-search>
```

When `retrieve()` returns the L0-only set (empty query) or zero
results, the hook emits an explicit "no matching beliefs in store"
sentinel so the agent learns *the check ran*. Empty stdout would be
ambiguous with hook-skipped (e.g., empty-query path).

### Latency budget

The hook runs synchronously before every Grep and Glob. User-facing
latency matters even more than commit-ingest — search tools are
tight loops, and an unbudgeted hook would feel like the search
itself slowed down. Budget: **median ≤ 50 ms, p95 ≤ 200 ms** on a
populated store (~10k beliefs) for a 5-token query.

Tactics:

1. **Lazy import** of `aelfrice.retrieval` and `aelfrice.store`.
   Cold-start a Python interpreter dominates on most systems.
2. **Skip work on empty token sets.** Pure-glob patterns and
   single-character regexes exit immediately.
3. **Cap token count and per-token length.** First 5 tokens, ≥ 3
   chars each. Bounds FTS5 query complexity.
4. **Reduced retrieval budget.** `INJECTED_TOKEN_BUDGET` = 600,
   `INJECTED_L1_LIMIT` = 10 — well below the user-facing defaults of
   2400 and 50.
5. **Read-only access.** No write paths — the hook only reads the
   FTS5 index and the locked-beliefs table.

A regression test verifies the budget on a fixture store with
representative volume.

### What gets emitted

- Always: an `additionalContext` block keyed by the extracted query.
- On match: one line per belief in `<aelfrice-search>...</aelfrice-search>`,
  format `[L0|L1] {id-prefix}: {content}` truncated to 200 chars
  per line.
- On no-match: a single sentinel line explaining "no matching
  beliefs in store; the tool result will fill the gap."

What does NOT get emitted:

- The full Grep/Glob result (the tool runs after the hook; its
  output is the agent's responsibility).
- Beliefs above the per-line truncation cap.
- Confidence scores (these are L0 locks + L1 BM25; ranking is
  preserved by ordering, not by numeric annotation).

### Failure modes

- **Empty token set.** Hook exits with no `additionalContext`. Tool
  runs as if the hook were absent.
- **Store missing or locked.** Hook returns silently with one log
  line. Tool runs unaffected.
- **`retrieve()` raises.** Caught at the entry-point boundary;
  traceback printed to stderr; hook returns 0. Tool runs unaffected.
- **JSON encode error on output.** Should not happen — payload is
  small, ASCII-safe with `\u`-escaping. Caught at boundary.

The principle, mirroring commit-ingest: the hook may NEVER cause a
`Grep` or `Glob` to feel broken. Worst case is "no aelfrice context
this call," same as if the hook were uninstalled.

### Opt-in surface

`aelf setup --search-tool` writes the hook configuration. Default
on fresh install: opt-in (consistency with v1.2.0 hook surface).

`aelf setup --no-search-tool` removes it.

## Acceptance criteria

1. The hook fires on `Grep` and `Glob` tool calls and does NOT fire
   on other tool calls (`Read`, `Bash`, `Edit`, etc.).
2. A pattern containing extractable tokens produces an
   `additionalContext` block with the query and at least the L0
   locked beliefs.
3. A pattern with no extractable tokens (pure glob like
   `"**/*.rs"`, single-letter regex like `"\\b"`) is a no-op; the
   hook emits no `additionalContext`.
4. Re-running the hook with the same payload produces the same
   `additionalContext` block (deterministic given store state).
5. With an empty store: hook emits the "no matching beliefs"
   sentinel rather than empty stdout.
6. Median latency on a 10k-belief store, 5-token query ≤ 50 ms;
   p95 ≤ 200 ms. Verified by a regression test.
7. Store-missing / locked / `retrieve()`-raises conditions exit
   silently with a single stderr line; the tool call itself is not
   affected.
8. `aelf setup --search-tool` writes the hook config and
   `aelf setup --no-search-tool` removes it. Idempotent in both
   directions.

## Test plan

- `tests/test_search_tool_hook.py` covering criteria 1–5 + 7–8.
- `tests/regression/test_search_tool_latency.py` for criterion 6.
  Uses `time.perf_counter`, runs N=20, asserts median + p95 against
  a fixture store with 10k beliefs.
- All deterministic. Tests use `:memory:` store with synthetic
  beliefs; the regression test uses a temp on-disk store.
- Wall-clock budget: < 2 s per test (the regression test is the
  longest at ~1 s for N=20 retrievals).

## Out of scope

- LLM-augmented query expansion. v1.2.x ships the mechanical
  token-OR-join only. Smarter query rewriting (synonyms, entity
  extraction) is a v1.3+ candidate (entity-index lands in v1.3.0).
- Read tool / WebFetch / WebSearch matching. v1.2.x ships
  `Grep|Glob` only — those are the two tools whose `tool_input`
  cleanly maps to a search query. Other matchers can be added once
  the hook surface is validated in production.
- Hook-side caching. ~~The retrieval layer's existing `RetrievalCache`
  is opt-in for callers; the hook does not maintain its own.
  Repeated identical queries within a session would benefit from
  cache reuse, but cache lifetime across hook invocations is non-
  trivial and is deferred until production data shows a hit rate
  worth pursuing.~~
  **Moot as of [#1418](https://github.com/robotrocketscience/aelfrice/issues/1418)**
  — `RetrievalCache` was deleted as a zero-caller LRU, so there is no
  longer an opt-in cache for the hook to decline. Nothing about the hook
  changed: it always called the free `retrieve()`.
- Confidence threshold filtering. v1.2.x emits all matched beliefs
  (subject to `l1_limit=10`); a min-confidence floor is a v1.3+
  candidate once the format is validated.

## What unblocks when this lands

This is the first retrieval-shaped hook on the agent's *own* tool
intent. Together with the v1.0.1 `UserPromptSubmit` retrieval hook
(which fires on user turns), it covers the two natural retrieval
trigger points: user-initiated and agent-initiated. Future
retrieval improvements (BM25F augmentation, HRR, entity-index)
benefit from both surfaces.

It also closes a CS-class observability gap: when the agent runs
`Grep "X"` and the project's belief store *does* contain a relevant
prior decision about X, the absence of that context in the agent's
view today is exactly the kind of "memory said something but it
didn't reach the action path" failure the case-studies series
documents (see CS-028 for the strongest version of this problem).
The hook closes the gap on the agent-search code path.

## Open questions

- Should `aelf setup --search-tool` be the default on install at
  v1.2.x, or stay opt-in like v1.2.0's commit-ingest? Recommendation:
  opt-in at v1.2.x; flip to default-on at v1.3.0 once a representative
  corpus shows the latency budget holds in the wild.
- Should the matcher set extend to `Read` (file path → search the
  store for beliefs about that file)? The `tool_input.file_path`
  surface differs enough that v1.2.x keeps `Grep|Glob` only and
  defers the Read variant. Worth reserving the design space.
- Token-budget tuning: 600 was picked against a 1500-token
  user-prompt budget and a 2400-token CLI default, not measured.
  [#1526](https://github.com/robotrocketscience/aelfrice/issues/1526)
  corrected what a belief costs against it but deliberately left the
  number alone; re-tuning it needs a retrieval-quality gate, and is
  carried in that issue's follow-up.

---

## Bash extension (v1.5.0, #155)

**Status:** shipped (v1.5.0, #155); default-on as of v3.0.1 (#738) per the banner at the top of this document. Historical spec below.
**Dependencies:** v1.2.x search-tool hook (this document § Design).
Reuses the `aelfrice.hook_search_tool` entry point, the
`retrieve()` plumbing it already calls, and the v1.5.0 BM25F lane
(opt-in via `bm25f_enabled`; #148).
**Risk:** medium. Bash hooks fire many times per turn; a poorly
budgeted matcher would make the agent feel slow without the user
ever invoking a search tool directly.

### Decision summary

The v1.2.x hook ships matcher `Grep|Glob` only (this doc §
Design). The carryover question from the 2026-04-27 design
discussion was whether to extend to `Bash` for shell commands
that carry the same search intent (`grep`, `rg`, `find`, `fd`).
A second carryover (issue-comment, 2026-04-28) extends the same
allowlist surface to **git history search** (`git log --grep`,
`git log -S` / `-G`, `git log -- <path>`, `git grep`,
`git blame`, `git show <rev>:<path>`): same retrieval intent,
same allowlist discipline, same telemetry surface — folded into
this section rather than split into a sibling spec.

**Decision: extend to a narrow allowlist of search-shaped Bash
commands (filesystem + git history) behind a separate opt-in
flag.** Default-OFF at v1.5.0; default-on flip is gated on
telemetry showing the latency and injection-noise budgets hold
(§ AC3 below).

### Allowlist

The matcher fires only when `tool_name == "Bash"` AND the parsed
command matches one of:

| command | maps to | query field |
| --- | --- | --- |
| `grep` / `egrep` / `fgrep` | Grep | first non-flag positional after the pattern recogniser |
| `rg` / `ripgrep` | Grep | first non-flag positional after the pattern recogniser |
| `ack` | Grep | first non-flag positional after the pattern recogniser |
| `find` | Glob | argument to `-name` / `-iname` if present, else skip |
| `fd` / `fdfind` | Glob | first non-flag positional after the pattern recogniser |
| `git log --grep=<pat>` | Grep | value of `--grep` |
| `git log -S<str>` / `-G<re>` | Grep | string / regex argument to `-S` / `-G` (pickaxe) |
| `git log -- <path>...` | Glob | path tokens after the `--` separator |
| `git grep <pat> [<rev>]` | Grep | first non-flag positional after `git grep` |
| `git blame <path>` | Glob | path argument |
| `git show <rev>:<path>` | Glob | path component of the `<rev>:<path>` argument |

`ls <path>` is **explicitly excluded.** The "what's here" reflex
fires too frequently and the path token rarely carries belief-
worthy intent. Reconsider after telemetry on the v1.5.0 surface.

`cd`, `cat`, `head`, `tail`, `wc`, `sort`, `uniq`, and any pipe
to such are **excluded.** They are state changes, output
manipulation, or aggregation — none carry retrieval intent.

Bare `git log` (no `--grep` / `-S` / `-G` / path), `git diff`,
and `git status` are **excluded.** History scroll, comparison,
and state — no query token. The git allowlist is intentionally
narrower than `git`'s subcommand surface; reconsider after
v1.5.x telemetry.

Anything not in the allowlist silent-skips. There is no
fall-through to "match all Bash."

### Per-command parsing

Each allowlisted command is its own micro-parser. The parser:

1. Tokenises `tool_input.command` on whitespace (no shell
   evaluation; the hook never executes the command).
2. Skips the leading prefix (e.g., `cd foo &&`, `nohup`, env
   assignments like `RUST_LOG=trace rg ...`) until the first
   token matches an allowlisted command name (or its absolute /
   relative path basename — `/usr/bin/grep` matches `grep`).
3. Walks remaining tokens; flag tokens (leading `-`) and their
   parameter values (where the flag takes one) are skipped per a
   per-command flag-value table.
4. Returns the first remaining positional as the query, or `None`
   if no positional remains.

For `find`, the rule is stricter: the parser ONLY emits a query
when an `-name` or `-iname` argument is present. `find . -type f`
contributes no signal and is silent-skipped.

The `git` family is a two-token prefix (`git <subcommand>`) and
each subcommand parser is its own entry; `git` alone never
matches. Per-subcommand rules:

- `git log`: emit a query only if (a) `--grep=<pat>` is present
  (extract `<pat>`), (b) `-S<str>` or `-G<re>` is present
  (extract the trailing argument; supports both joined `-Sfoo`
  and split `-S foo` forms), or (c) a `--` separator is followed
  by one or more path tokens (extract the joined path tokens as
  the query, capped at the first 5 to bound FTS5 cost). If none
  of (a-c) match, silent-skip.
- `git grep <pat> [<rev>]`: extract the first non-flag positional
  after `git grep` as the query. A trailing `<rev>` token is
  ignored (still a query of `<pat>` only).
- `git blame <path> [...]`: extract the first non-flag positional
  as the query. Ignore `-L`, `-w`, etc.
- `git show <arg>`: emit a query only when `<arg>` matches
  `<rev>:<path>` (the `:` separator is required); extract the
  path segment. Bare `git show <rev>` or `git show <rev> <path>`
  silent-skips — too ambiguous for a deterministic parser.

A command longer than `BASH_COMMAND_LENGTH_CAP` (4,096 characters)
skips before any split. A chain joined by `&&` or `;` yields the
query of its first command that parses: `git diff x && grep -n foo f`
lifts `foo`, and so does `echo ready | cat; grep foo f`, because the
first command doesn't parse and the second does. Within the command
that parses, a pipeline whose later stages are all output filters
(`head`, `tail`, `wc`, `sort`, `uniq`, `cut`) parses, with the query
taken from the first stage: `grep foo src/ | head -3` lifts `foo`
(#1812). A filter stage with `sort -o`/`--output` or `tail
-f`/`-F`/`--follow`/`--retry` isn't a filter, and the command with
it doesn't parse. The command is split at `&&`, `;` and `|` outside
quotes and backslash escapes; a command that still holds one of
those inside quotes (`grep "x | head f"`) is skipped. `git grep`
takes the value of its first pattern option as the query, in any of
git's forms (`-e foo`, `-efoo`, `-ie foo`, `--regexp foo`,
`--regexp=foo`), and otherwise its first positional; value-taking
short options read their value attached or from the next token
(`-A3`, `-iA 3`). Tokens after `--` are paths, so `git grep foo --
-e bar` lifts `foo` and `git grep -- foo` skips. A pattern file
(`-f FILE`, `-fFILE`, `--file`, `--file=FILE`) or an abbreviated
`--regexp` or `--file` skips. `||`, `|&`, `&`,
`;;`, an open quote, an unquoted `#` that starts a word (a comment,
so `echo ready # ; grep foo f` skips), an unquoted `(`, `)`, `<`,
`>` or backtick (spaced or not, so `(cd x && grep foo f)` and `grep
foo f 2>/dev/null` skip), command substitutions, here-docs, and
shell control flow (`for`, `while`, `if`) anywhere in the command
abort the parser: returning `None` on any unrecognised structural
token. The parser is intentionally narrow; failure to parse must
silent-skip, never fire on a wrong query.

The flag-value table per command lives in
`aelfrice.hook_search_tool` as a module-level `Final` mapping;
each entry is a tuple `(takes_arg: bool, ...)`. The table is
unit-tested per-command (§ Test plan).

### Per-turn fire cap

The Bash matcher introduces a fire cap of **3 fires per session
turn** to prevent pipeline storms (e.g., a `for` loop that runs
`rg` ten times). Once the cap is reached the matcher silent-skips
for the rest of the turn.

The 3-cap is conservative; can be raised after telemetry. The
cap does NOT apply to the existing `Grep|Glob` matcher (which
fires once per direct tool call and rarely loops).

**Where the count lives (#1522).** In the session ring
(`session_ring.py`), under a `bash` map keyed by `session_id`:
`{turn_id, fires, fires_turn_id, seq}` per session. Two earlier
shapes are both wrong and both shipped or nearly shipped:

- *A module-level counter* — the shape v1.5.0 shipped and the
  defect #1522 reports. `aelf-search-tool-hook` is registered as
  a `"type": "command"` hook, so the host spawns one OS process
  per fire; the counter was empty at the start of every one of
  them and the cap could never be reached in any deployed
  configuration.
- *A plain field on the ring record* — the ring is one record per
  repo checkout, keyed by a single `session_id`, and a write from
  a different session replaces it wholesale (§ #740). Every git
  worktree of a repo shares one ring file, so a single fire from
  a concurrent session would zero the count and hand the first
  session an unbounded budget.

Hence the per-session map, which survives the record reset, and
which is bounded to `BASH_STATE_MAX_SESSIONS` entries
(least-recently-touched evicted first) so one file serving a
machine's worth of sessions cannot grow without limit.

Both writes that maintain the map — the turn stamp and the fire
count — go through a mutator that touches the `bash` key alone
and writes every other key back as it was read, rather than the
one the injection writes use, which reshapes the record for its
caller. The stamp runs on every prompt in every session sharing
the checkout, so through the reshaping mutator it would discard a
co-tenant's dedup ring, `next_fire_idx` and P3 cadence state each
time — data loss strictly worse than the dead cap it replaces.

`UserPromptSubmit` stamps the turn boundary — it is the only
hook the host guarantees fires exactly once per turn — by bumping
that session's `turn_id`. A reader reports 0 fires as soon as
`fires_turn_id` and `turn_id` disagree, so the per-turn reset is
a consequence of the comparison rather than a second write that a
crash between the two could skip.

Every failure of that substrate (ring absent, malformed,
unwritable, no record yet, no `session_id` in the payload)
degrades to **no cap**, never to "cap reached": a hook that
suppressed retrieval because it could not read a file would be a
worse defect than the unbounded firing the cap bounds. Two
consequences worth stating: a payload with no `session_id` is
uncapped, and the read is lock-free, so Bash calls dispatched in
parallel can each see the same count and the cap is exceedable by
that parallel width. Both are bounded overshoots in the
fail-soft direction.

The turn, not the cap, is the part that has aged. `UserPromptSubmit`
fires once, when the user submits a prompt, and not again for any
nested work the assistant does inside that turn. A long turn that
fans its work out into several tool-heavy helpers therefore spends
the whole budget inside the first of them. That is "per turn" as
specified, but a turn is far longer now than when the cap was
written.

### Token budget

Bash matches are auxiliary signals — lower confidence than a
direct `Grep` / `Glob` invocation, where the agent has already
formulated the query as the tool input. Bash extraction is one
parse hop further from the agent's intent, so the budget shrinks
correspondingly:

| matcher | `token_budget` | `l1_limit` |
| --- | --- | --- |
| `Grep|Glob` (v1.2.x) | 600 | 10 |
| `Bash` allowlist (v1.5.0) | **300** | **5** |

Half the v1.2.x figures. Both are spent through the same
`_belief_line_cost` since
[#1526](https://github.com/robotrocketscience/aelfrice/issues/1526).
Tunable per `[search_tool_hook]
bash_token_budget` / `bash_l1_limit` keys in `.aelfrice.toml`
once production data lands.

### BM25F interaction (v1.5.0 #148)

The hook continues to call `retrieve()`. When the project has
opted into BM25F via `[retrieval] bm25f_enabled = true` (or the
`AELFRICE_BM25F` env), the Bash-matcher fires use the same lane
— no separate plumb-through. Default-off at v1.5.0 so the
combined surface is conservative until telemetry validates both
levers.

### Hook payload extension

The Bash-matcher path keys its emitted `additionalContext` block
by the parsed query AND the original command (truncated to 80
chars), so the agent can tell which Bash invocation triggered
the injection:

```
<aelfrice-search query="..." source="bash:rg" cmd="rg -t py foo src/">
  ...results...
</aelfrice-search>
```

The `Grep|Glob` matcher emits no `source` attribute (preserving
v1.2.x output for unchanged callers).

### Telemetry

The default-on flip is gated on two metrics, captured by the
hook to a ring buffer beside the store in use, at
`<store folder>/telemetry/search_tool_hook.jsonl`
(append-only, capped at 1000 entries, oldest evicted). For the
default repository store, that is
`<project>/.git/aelfrice/telemetry/search_tool_hook.jsonl`:

1. **Latency p95.** Per-fire wall-clock from hook entry to
   stdout flush. Budget: same 50 ms median / 200 ms p95 contract
   as the v1.2.x matcher.
2. **Injection-noise rate.** Fraction of Bash-matcher fires
   that produced no L0 hits AND no L1 hits at confidence ≥ a
   documented floor. Budget: ≤ 30 % at the default-on flip
   threshold. Higher means the matcher is dragging the agent's
   context window with low-signal injections.

The telemetry surface lands as a small `aelfrice.telemetry`
module addition; reuse the existing per-project DB locator
(`aelfrice.cli.db_path`) so the file lives next to the brain
graph and inherits its gitignore boundary.

`aelf doctor` gains a `search_tool_hook telemetry` section that
prints the rolling p50 / p95 latency and the noise rate. Doctor
finds the file beside the store in use with the function the hook
writes through, `hook_search_tool.telemetry_path_for_db` (#2055).

### Failure modes

Same contract as the v1.2.x hook: any failure path
(unrecognised command, parser error, fire-cap reached, store
missing, retrieval exception) returns silently with no
`additionalContext`. The Bash tool runs unaffected. The
principle is unchanged: **the hook may NEVER cause a Bash
command to feel broken.**

### Opt-in surface

`aelf setup --search-tool-bash` writes the Bash matcher
configuration. Default on fresh install: opt-in at v1.5.0,
mirroring the v1.2.x `--search-tool` rollout.

`aelf setup --no-search-tool-bash` removes it. Independent of
`--search-tool` (the v1.2.x Grep|Glob path) so a user can run
either, both, or neither.

### Acceptance criteria

1. The Bash matcher fires only on allowlisted commands and
   silent-skips on every other Bash invocation. Verified by a
   parser-level unit test per command in the allowlist plus a
   property test that randomly generated non-allowlisted
   commands never fire.
2. Per-command query extraction is exact for the documented
   shape (e.g., `grep -r foo src/` → `"foo"`,
   `git log --grep=foo` → `"foo"`,
   `git log -Sfoo` → `"foo"`,
   `git log -- src/x.py` → `"src/x.py"`,
   `git grep foo HEAD~3` → `"foo"`,
   `git blame src/x.py` → `"src/x.py"`,
   `git show abc123:src/x.py` → `"src/x.py"`).
   Each command has ≥ 5 unit tests in
   `tests/test_search_tool_hook_bash.py` covering: bare
   invocation (or skip-on-bare for `git log`/`git show`), with
   flags, with flag values, with pipelines (must skip), with
   command substitution (must skip).
3. Default-on flip is gated on telemetry showing latency p95
   ≤ 200 ms AND injection-noise rate ≤ 30 % over a documented
   sample size (≥ 200 fires from a representative corpus).
   Until both clear, default stays OFF.
4. Allowlist is narrow: no fall-through to "match all Bash". A
   regression test asserts that an unmodified `bash -c 'something'`
   payload never produces an `additionalContext` block, and that
   bare `git log` / `git diff` / `git status` invocations
   silent-skip.
5. Per-turn fire cap (3) holds: a payload that triggers four
   allowlisted fires within one `session_id` produces three
   `additionalContext` blocks and one silent skip.
6. Hook output for the Bash matcher carries `source="bash:<cmd>"`
   and the truncated `cmd` attribute. For the git family the
   `<cmd>` value is the joined two-token subcommand
   (`bash:git-log`, `bash:git-grep`, `bash:git-blame`,
   `bash:git-show`) so per-source telemetry distinguishes
   subcommands. Hook output for the v1.2.x Grep|Glob matcher is
   unchanged (no `source` attribute).
7. `aelf setup --search-tool-bash` writes the hook config and
   `aelf setup --no-search-tool-bash` removes it. Idempotent in
   both directions, independent of the v1.2.x flag.
8. `aelf doctor` surfaces the rolling latency and noise-rate
   telemetry summary. Empty / missing telemetry file prints
   "no fires recorded" rather than raising.

### Test plan

- `tests/test_search_tool_hook_bash.py`: per-command parser
  unit tests (criteria 1–2, 4–5).
- `tests/test_search_tool_hook_bash_integration.py`: end-to-end
  hook invocation against a `:memory:` store, asserting the
  emitted block shape and the `source` attribute (criterion 6).
- `tests/test_aelf_setup_search_tool_bash.py`: idempotent
  install + uninstall (criterion 7).
- `tests/test_aelf_doctor_telemetry.py`: doctor surface
  (criterion 8).
- `tests/regression/test_search_tool_bash_latency.py`: per-fire
  p95 budget on a 10k-belief store. Reuses the v1.2.x latency
  fixture conventions.

All deterministic, in-memory store, < 200 ms each except the
latency regression. Wall-clock cap matches the existing test
suite policy.

### Out of scope

- Detecting search intent in arbitrary shell pipelines (`grep
  foo file | sed ... | head`). The parser is allowlist-only;
  pipelines abort. Reconsider after the v1.5.x telemetry
  pass.
- LLM-augmented query rewriting on the parsed query. The Bash
  matcher reuses the same mechanical token-OR-join the v1.2.x
  hook uses; smarter expansion lands jointly with v2.0 HRR.
- Writing belief observations from Bash hook fires. The hook
  is read-only, same contract as v1.2.x.
- Cross-tool deduplication. A turn that fires the v1.2.x
  matcher AND the Bash matcher emits two blocks; the agent
  reads both. Dedup is a v1.6.x candidate after telemetry on
  the actual collision rate.

### What unblocks when this lands

The Bash matcher closes the v1.2.x gap where the agent reaches
for `rg` or `find` instead of `Grep` / `Glob` (e.g., when an
agent has been trained on shell habits, or when the user's
prompt style steers toward bash commands). With both matchers
running, the agent's search-shaped tool intent is covered
regardless of which surface it picks.

This is also the v1.5.x prerequisite for the v1.6+ proposal to
consolidate the hooks on a single intent-extraction layer (one
hook, multiple tool-name → query-field maps), which only makes
sense once the per-command-per-tool surface has been validated
in production.

### Open questions deferred to implementation

- Should the per-turn fire cap be configurable, or is 3 a
  permanent invariant? Lean toward configurable
  (`bash_fire_cap_per_turn` in `.aelfrice.toml`) so users can
  tighten or loosen without a code change.
- Do we ship the telemetry file at v1.5.0 or wait for v1.5.x?
  Recommendation: ship at v1.5.0. The default-on flip is the
  whole point of the gate, and it can't happen without
  telemetry data flowing.
- Should `aelf setup --search-tool` imply `--search-tool-bash`?
  Recommendation: no at v1.5.0. Keep the surfaces independent
  until production data shows they should rise/fall together.
