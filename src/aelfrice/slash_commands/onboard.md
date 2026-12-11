---
name: aelf:onboard
description: Scan a project directory and ingest beliefs into aelfrice memory.
argument-hint: Path to the project directory (e.g. . or ~/projects/myapp). Append --no-subagents to force the regex classifier.
allowed-tools:
  - Bash
  - Task
---
<objective>
Onboard a project into aelfrice with host subagents doing the labeling:
they type each new belief and label the edge kind of each candidate
pair. No API key and no separate billing: the subagents run on the
user's existing session. Falls back to the regex classifier on
`--no-subagents` or when the host's Task tool is unavailable.
</objective>

<process>
1. Parse `$ARGUMENTS`. If it contains `--no-subagents`, run
   `aelf onboard "<path>"` (deterministic regex path, no labeling, no
   edges) and display the output verbatim. Stop. Otherwise extract
   `<path>` (everything that isn't `--no-subagents`).

2. **Show the estimate and ask for confirmation.** Create a temp path
   `PLAN_FILE=$(mktemp)` and run the read-only pre-scan:
   `aelf onboard "<path>" --check --plan-out "$PLAN_FILE"`
   Print the output verbatim. It ends with three estimate lines:
   `beliefs to label: <N>`, `candidate pairs: <M>`, and
   `estimated subagent calls: <K> (belief typing <T>, edge labeling <E>)`.
   Belief typing is one call per batch of up to 50 sentences. Edge
   labeling is one call per batch of up to 25 candidate pairs.
   If `N` and `M` are both 0, remove `"$PLAN_FILE"` and stop: there is
   nothing to label.

   Ask the user, through the host's question mechanism, to confirm the
   run at that estimate. Dispatch nothing until the user confirms. If
   the user declines, or nobody answers, remove `"$PLAN_FILE"` and stop
   with no session opened.

3. **Emit the work.** Only after the user confirms, run:
   `aelf onboard "<path>" --emit-candidates --yes --plan-file "$PLAN_FILE"`
   and remove `"$PLAN_FILE"`. Parse the JSON. Capture `session_id`, `n_already_present`,
   `sentences` (a list of `{index, text, source}`), and `pairs` (a list
   of `{src, dst, src_text, dst_text, src_source, dst_source, src_date, dst_date}`). A pair end is a sentence
   `index` (a number) or the id of a belief already in the store (a
   string). Without `--yes` the command prints the estimate and hands
   out nothing.

4. **Type the beliefs.** Split `sentences` into batches of at most 50.
   For each batch, start a subagent on the host's low-cost model with
   this prompt, `<BATCH_JSON>` replaced by the JSON-encoded batch:
   ```
   You are classifying candidate sentences extracted from a code repo
   into beliefs for a memory system. For each sentence, decide:

   1. `belief_type`, one of:
      - "factual": a statement of fact about the repo or project
      - "preference": a stated preference or convention
      - "requirement": a "must" or "should" or hard rule
      - "correction": a fix-up of a prior fact ("not X, actually Y")
      - "speculative": a tentative hypothesis, open question, or unverified conjecture
   2. `persist`: true if this sentence should be stored as a belief,
      false if it is too noisy, generic, or off-topic to keep.

   Respond with ONLY a JSON array, no prose, no markdown fences:
   [{"index": <int>, "belief_type": "<one of the five>", "persist": <bool>}, ...]

   Include one entry per input sentence, preserving the original
   `index` value. Do not invent indices.

   Sentences:
   <BATCH_JSON>
   ```

5. **Label the pairs.** Split `pairs` into batches of at most 25. For
   each batch, start a subagent on the same model with this prompt,
   `<PAIRS_JSON>` replaced by the JSON-encoded batch:
   ```
   You are labeling how two statements from the same code repo relate.
   For each pair, pick one `kind`:
   - "supports": src gives evidence for, or backs up, dst
   - "contradicts": src and dst cannot both be true
   - "replaces": src is the newer statement and replaces dst. Choose
     "replaces" ONLY when chronology (`src_date` vs `dst_date` when both
     are non-null and differ) or explicit textual evidence (e.g. "now
     uses X instead of Y", "supersedes", "deprecated in favor of", or
     explicit version/date progression) establishes which statement is
     newer. When timestamps are missing or tied and the text does not
     establish order, do NOT guess "replaces" — use "contradicts" if
     they cannot both be true, or "relates_to" (with a short `reason`)
     otherwise.
   - "relates_to": they are about the same thing in another way; give
     a short `reason` that says how
   - "none": they are not related

   Respond with ONLY a JSON array, no prose, no markdown fences:
   [{"src": <src as given>, "dst": <dst as given>, "kind": "<kind>", "reason": "<only for relates_to>"}, ...]

   Include one entry per input pair and copy the `src` and `dst` values
   exactly. If "supports" or (with established chronological or textual
   order) "replaces" runs from dst to src, swap the two values in your
   entry.

   Pairs:
   <PAIRS_JSON>
   ```

   For either step: parse the returned JSON array. If parsing fails,
   retry once with a "respond with JSON only, no prose" reminder. If it
   still fails, drop that batch. Its sentences count as
   `skipped_unclassified`, and its pairs come back unlabeled on the next
   run.

6. **Apply.** Concatenate the typing arrays into `classifications` and
   the pair arrays into `edges`, then pipe
   `{"classifications": [...], "edges": [...]}` into:
   `aelf onboard --accept-classifications --session-id <id> --classifications-file -`
   The CLI prints a JSON summary with `inserted`,
   `skipped_non_persisting`, `skipped_existing`, `skipped_unclassified`,
   `edges_written`, `edges_none`, and the refused-label counts
   `edges_skipped`, `edges_invalid`, `edges_not_handed_out`,
   `edges_duplicate`, and `edges_locked`. A refused label never stops
   the run; the CLI warns on stderr for each entry it could not read.

   If the command exits 1, it stored nothing and the session stays
   pending. Show its stderr line to the user and stop. A bad session id
   or a malformed `classifications` array causes it; re-run
   `/aelf:onboard` to start a fresh session.

7. **Display.** Print one line, for example:
   `onboarded <path>: <inserted> added, <skipped_non_persisting>
   skipped (filtered out), <skipped_existing> skipped (already
   present), <skipped_unclassified> skipped (unclassified),
   <edges_written> edges written, <edges_none> pairs unrelated,
   <refused> labels refused`, where `<refused>` is the sum of the five
   refused-label counts.

If the subagent tool is unavailable in this host, fall back to step 1's
regex path with a one-line notice: `aelf: subagent tool unavailable;
falling back to regex classifier.`
</process>

<notes>
- Zero direct calls to the model provider's HTTP API. Labeling runs on
  host subagents drawing from the user's existing session.
- Resuming: if a run stops partway, run `/aelf:onboard` again. The next
  emit leaves out every sentence already typed and every pair already
  labeled, `none` included.
- Locked beliefs are never handed out for typing or pair labeling.
- Onboarding's edges are written but not used: search, clustering, and
  the confidence nudge skip them until the edge study reports.
- `--no-subagents` is the deterministic fallback: same as
  `aelf onboard <path>` from a plain shell.
</notes>
