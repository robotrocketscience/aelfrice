# claude-memory write-through mirror

**Status:** shipped (#985); **default-on post-consent** since #1089. Hook
installed by `aelf setup` (`--no-claude-memory-mirror` to skip). The first
`aelf setup` for a project that has a claude-memory dir runs a one-shot
reconcile (the consent event) and turns the mirror on; opt out with
`AELFRICE_MIRROR_CLAUDE_MEMORY=0` or `[memory] mirror_claude_memory=false`.
**Dependencies:** stdlib only (`tomllib`, `re`) for the parser; the reconcile
sweep (`claude_memory_reconcile.py`) additionally uses the derivation/store
path. Reuses
[`claude_memory.py`](../../src/aelfrice/claude_memory.py) (already the
parser for `/aelf:audit-claude-memory`) and the `insert_or_corroborate`
idempotency path.
**Risk:** low. One-way mirror; never authoritative over the memory files;
PostToolUse hook returns silently on every failure path.

## Summary

The upstream auto-memory tool ships on by default, writing one-fact
markdown files into `~/.claude/projects/<encoded>/memory/` plus a
`MEMORY.md` index. Without a write-through the belief graph and the
claude-memory store **drift**: a fact written to memory is not in
the graph unless separately `aelf lock`'d by hand.
`/aelf:audit-claude-memory` can *detect* the divergence after the fact;
this hook keeps the two in sync at write time.

```
Write/Edit a file under …/.claude/projects/<x>/memory/<name>.md
        ↓
  PostToolUse hook fires (matcher = Write|Edit|MultiEdit)
        ↓  is_memory_fact_path(path)?      (cheap reject; skips MEMORY.md)
        ↓  is_mirror_enabled()?            (opt-in flag; default OFF)
        ↓  parse_memory_file(disk text)    (frontmatter + body)
        ↓  derive() + insert_or_corroborate
  belief lands in the per-project brain.db
```

It is a **one-way mirror** (claude-memory → aelfrice graph). aelfrice
never writes back to the memory files.

## Enablement (default-on **post-consent**, #1089)

Resolved by `claude_memory.is_mirror_enabled()`, precedence first-wins:

1. `AELFRICE_MIRROR_CLAUDE_MEMORY` env var (truthy/falsy normalised).
2. Explicit kwarg from the caller.
3. `[memory] mirror_claude_memory` in `.aelfrice.toml`.
4. **Consent sentinel present → True** (#1089).
5. Default **False**.

Originally the mirror was purely opt-in (#985). #1089 makes it **default-on
after a one-time consent event**, keeping the explicit env/TOML opt-out as the
override. The consent event is the first-project reconcile (below): once it
writes the per-project sentinel, `is_mirror_enabled()` returns `True` for that
project without a flag flip. An explicit env/TOML value still wins first, so a
user who sets `AELFRICE_MIRROR_CLAUDE_MEMORY=0` stays off regardless.

The hook *entry* installs by default (unchanged); for any non-memory
`Write`/`Edit` it returns after a single path-shape check and never consults
the flag or imports the store.

## Full-set reconcile + the consent event (#1089)

The write-event mirror only sees in-session writes, so pre-existing fact files
and any write the hook missed never reached the graph.
`claude_memory_reconcile.reconcile_claude_memory(store, memory_dir)` closes
that hole: it sweeps `<memory_dir>/*.md` (skipping `MEMORY.md`) through the
same `ingest_memory_text` the hook uses, so the sweep and the hook share one
frontmatter → origin/prior mapping. Idempotent — a re-run corroborates, not
duplicates.

`maybe_reconcile_claude_memory` wraps it in the G4 temporal-spine one-shot
pattern (#1064): sentinel-gated per project, safe to call from every
`aelf setup`, deferring (without writing the sentinel) when the mirror is
explicitly opted out. `aelf setup` calls it **only when the project already
has a claude-memory dir** — consent is deferred until there is memory to sync,
so a fresh host that hasn't adopted the auto-memory tool is untouched. The
sentinel lives *beside the belief store* (`db_path().parent`) so it is
per-project by construction and is removed with the store on
uninstall/rebuild (a fresh store then re-consents).

Surfaces: `aelf setup` announces the consent event on stderr; `aelf doctor`
shows a `claude-memory mirror: ON/off (reconciled?)` row; and
`aelf reconcile-claude-memory [--project] [--force]` re-runs the sweep
manually (e.g. after bulk out-of-session memory edits — `--force` runs past
the sentinel).

Ranking curated claude-memory above conversational capture (#1089 axis 2) is a
separate follow-up; this layer is ingestion + enablement only.

## Frontmatter → belief mapping (ratified 2026-06-23, #985)

A memory file's `metadata.type` selects the belief origin:

| `metadata.type`        | origin           | prior      | lock |
|------------------------|------------------|------------|------|
| `user`, `feedback`     | `user_validated` | undeflated | none |
| `project`, `reference` | `agent_inferred` | deflated   | none |
| absent / unrecognised  | `agent_inferred` | deflated   | none |

The belief **content** is the file body (frontmatter stripped). The mirror
**never locks**: `lock_level=user` (L0) stays reserved for an explicit
`aelf lock`. Auto-locking from a mirror would conflate the upstream tool's
taxonomy with aelfrice's ground-truth-freeze semantics and could flood L0.

### Why `user`/`feedback` ride a `route_overrides` decision

The per-type origin decision depends on the file's frontmatter, which the
hook reads from `raw_meta`. The replay-equality harness (`replay.py`) nulls
`raw_meta` before re-deriving, so any origin logic that reads `raw_meta`
inside the deterministic `derive()` path would drift under replay. Instead:

- `project`/`reference`/absent → no override → `derive()`'s deterministic
  classifier path → `agent_inferred`. Fully replay-stable; this is what the
  `claude_memory_v0_1.jsonl` replay-soak corpus exercises.
- `user`/`feedback` → the hook freezes a `RouteOverrides`
  (`origin=user_validated`, undeflated prior) and passes it on the
  `DerivationInput` field. This is the #265 "host computed a decision
  `derive()` can't reconstruct; freeze it" mechanism, which `replay.py`
  already round-trips.

So `derive()` carries **no** `claude_memory`-specific branch.

## Idempotency

The belief id is content-derived (`_belief_id(body, "claude_memory")`),
keyed on the source kind rather than the file path. A byte-identical
re-write therefore resolves to the same id and `content_hash`, and
`insert_or_corroborate` records a corroboration instead of inserting a
duplicate.

An **edit** that changes the body mints a new belief and retires the file's
earlier version ([#2023](https://github.com/robotrocketscience/aelfrice/issues/2023)).
Before #2023 nothing retired it, and every version of an appended file stayed
active. The prompt hook caps each unlocked belief at 1,200 characters, so
versions that shared their opening text rendered as the same element under
several ids.

- **Source identity.** Each ingest anchors the belief to its fact file in
  `belief_documents`, under the URI `claude-memory:<hash>`. The hash covers the
  project directory name and the file name, so the hook's path and the sweep's
  path give one file the same URI, and the anchor holds no local path. When
  another source already stored the body's exact text, such as a typed prompt,
  the ingest corroborates that belief and doesn't anchor it, so no later edit of
  the file retires it.
- **Retire.** The ingest then retires each other active belief anchored to the
  file, with the soft-delete `aelf retire` uses, so the evidence trail stays.
  Each retired belief gets one `feedback_history` row of valence 0 under
  `claude_memory:retire`. `aelf restore <id>` brings one back. A version
  ingested before #2023 has no anchor, so neither the mirror nor
  `aelf reconcile-claude-memory` retires it; the repair below does.
- **Kept.** A locked belief stays active. So does a belief that is still the
  current version of another existing fact file with the same body (in the
  same project or in another project's memory directory), checked from the
  existing fact files on disk rather than from anchors alone ([#2084](https://github.com/robotrocketscience/aelfrice/issues/2084)).
  Reading the existing files on disk ensures deleted files or files that moved
  together do not keep an old shared version active, and keeps a version that
  another file stored before #2023 without an anchor.
- **Revert.** When a file goes back to a version the mirror retired, the ingest
  restores that version and writes a valence 0 row under
  `claude_memory:restore`. A version that you or another pass retired stays
  retired, and the file's newest previous active version stays active so the
  file does not end with zero active beliefs.
- **Repair.** A store written before #2023 has no anchors.
  `aelf doctor --retire-mirror-versions` lists each fact file's current belief
  and its earlier versions, and `--apply` anchors the current version and
  retires the earlier ones. A belief without an anchor counts as a file's
  version when the mirror minted it and its first line matches exactly one fact
  file's current first line. A mirrored belief that matches no file, or more
  than one, is listed and kept, and so is a belief that is still the current
  version of a fact file outside the directory the pass reads, another
  project's fact file included (whether anchored or stored before #2023 without
  an anchor), as one store can hold several projects' beliefs. A current
  version the mirror retired is restored, and one you or another pass retired
  stays retired (keeping its newest previous active version); the dry run marks
  both. A current version stored before #2023 without an anchor is marked too,
  and `--apply` anchors it, so the file's next edit retires it. `--apply` reads
  and derives the other projects' fact files before taking the write lock, then
  reads this directory's fact files inside the lock and retires exactly the
  candidates the dry run lists.

The prompt hook also drops a belief whose capped text repeats the text of a
higher-ranked hit, so two beliefs that differ only past the cap emit one
element. This runs whatever `collapse_duplicate_hashes` is set to. Two hits
with the same stored text are left to that option, so with it off, its
default, an exact repeat still emits twice, as before #2023. The exploration
slot skips a drawn belief that would render as a hit's element.

`SUPERSEDES` edges are still out of scope.

## Relationship to `/aelf:audit-claude-memory`

With the mirror enabled, the audit becomes a reconciliation/repair tool for
*pre-existing* drift (memory written before the mirror was turned on) rather
than the only bridge. The audit's "store-exclusive" class shrinks to exactly
that pre-mirror backlog.

## Privacy boundary

The hook reads files under `~/.claude/` at runtime and writes them into the
local per-project `brain.db`. Nothing crosses a network boundary. No memory
content is committed to the repository: the test fixtures and the
replay-soak corpus are **synthetic** (fabricated facts), per the locked
`~/.claude`-content-never-to-a-public-remote rule.

## Ranking curated memory above conversational capture (#1089 axis 2)

Ingesting a memory fact (axis 1, above) is only half of "prefer curated
memory." A curated `user`/`feedback` fact should also **outrank** a belief
auto-captured from a chat transcript when both match a query. The mapping
already gives them distinguishable provenance: curated `user`/`feedback`
memory lands at `origin=user_validated`, while conversational capture lands
at `origin=user_transcript`.

The lever is a deterministic **origin-priority tie-break** in retrieval
(`AELFRICE_ORIGIN_TIEBREAK` / `use_origin_tiebreak`, default-off). When two
candidates tie on relevance, the higher-priority origin sorts first — the
ladder mirrors `contradiction.precedence_class`
(`user_stated > user_corrected > user_validated > user_transcript >
document_recent > agent_inferred`), so `user_validated` beats
`user_transcript`. It is applied in both ranked tiers — the L1 FTS rerank
and the L2.5 entity-index overlap — as a pure within-tier tie-break: it
sits *below* the relevance score, so relevance always dominates and the
flag-off ordering is byte-identical.

This is deliberately **not** an origin *rerank lane*: that was built and
refuted on LoCoMo in #1013, because the failure mode there was a BM25
*recall* limit (the trusted belief never became a candidate), which no
reranker can fix. A tie-break only reorders candidates that already
surfaced, so it cannot help — nor hurt — recall. On a single-provenance
corpus (all-conversational, like LoCoMo) every candidate shares an origin
tier and the tie-break is inert; its effect requires mixed provenance. The
default-ON flip is gated on a LoCoMo no-regression run and is a separate
operator call.

### Not covered here (follow-ups)

- **Prior-boost.** Giving all claude-memory beliefs an undeflated ingest
  prior (so `project`/`reference` memory is not deflated to the
  `agent_inferred` prior) is an ingest-time lever, separate from this
  retrieval-time tie-break.
- **`project`/`reference` provenance.** Those tiers currently share
  `origin=agent_inferred` with scanner/transcript agent capture, so the
  tie-break cannot yet distinguish them; giving them a distinct origin is a
  provenance-semantics change left to a follow-up.
