# 0019 — Temporal links stay on, and repairs never guess

- **Status:** Accepted
- **Date:** 2026-11-27
- **Deciders:** @robotrocketscience

## Context

Transcript ingest links each new belief to the belief before it in the same session with a `TEMPORAL_NEXT` edge, and a retrieval lane follows those links (#1064). The writer and the lane are both on by default (`src/aelfrice/temporal_spine.py:112-146`, `src/aelfrice/retrieval.py:2600-2632`), and the live write runs in transcript ingest (`src/aelfrice/ingest.py:395-407`). No real-store measurement shows a gain from them (#2003).

Several commands repair these links: `aelf spine backfill` builds them over history, `aelf doctor --repair-utc-created-at` re-chains the sessions whose dates it rewrites (#1660), and `aelf migrate` copies beliefs from another store into one that may already hold their links. A repair that orders beliefs by a guess writes links that live capture never wrote. In #1379, a clear followed by a backfill rebuilt prose-derived `TEMPORAL_NEXT` rows in reverse.

#1283 ruled that edges derive from the ingest log: the `TEMPORAL_NEXT` set must be reproducible from `ingest_log`, ordered by `created_at` with the log row's ULID as the tie-break. The live writer breaks ties on the implicit `rowid` instead (`src/aelfrice/store.py:7872-7904`), and `VACUUM` can renumber `rowid`. `aelf spine verify` recomputes the links from the log and reports the gap without writing (`src/aelfrice/spine_recompute.py:1-15`, `src/aelfrice/cli.py:7595`). For beliefs with no log row it uses a fixed placement so that its report is deterministic, and it states that this placement doesn't recover their real order (`src/aelfrice/spine_recompute.py:38-51`).

## Decision

`TEMPORAL_NEXT` links stay on as shipped, with no gain claimed. They're the only edge type the spine writes.

- Spine links derive from the ingest log, ordered by `created_at` with the log's ULID as the tie-break.
- The backfill runs outside the prompt. No hook that answers a prompt waits on it.
- A link that live capture wrote stays. The backfill, the UTC repair, and `aelf migrate` delete a spine link only when they can prove that live capture didn't write it.
- When a repair can't prove which turn inserted a belief, it leaves that belief unlinked. A missing link is allowed, and a guessed one isn't. The placement that `aelf spine verify` uses for beliefs with no log row is for its report only and never writes a link.
- Repairs leave alone the `TEMPORAL_NEXT` rows that the triple extractor derives from prose (#1379).

## Alternatives considered

- **Turn the links off until a gain is measured.** Rejected: the lane's cost fits within the hook's budget for a stage with no measured gain (#2003).
- **Rebuild every link from a recomputed order during a repair.** Rejected: a recomputed order can disagree with what live capture wrote, so a rebuild would delete correct links and write guessed ones.

## Consequences

- **Positive:** repairs never invent an order.
- **Negative:** some older beliefs stay unlinked.
- **Neutral:** no further test of the temporal links runs. Built: the writer, the lane, the backfill's place outside the prompt (it runs from `aelf setup` and `aelf spine backfill`, `src/aelfrice/cli.py:5444-5460` and `src/aelfrice/cli.py:7581`), and the prose-row scope (`src/aelfrice/temporal_spine.py:335-368`). Not built: the backfill links every session from `(created_at, rowid)` order (`src/aelfrice/store.py:7906-7922`), the UTC repair deletes spine links that don't match that order (`src/aelfrice/temporal_spine.py:371-414`), `aelf migrate` runs no spine cleanup, and the docs still present benchmark coverage as a spine gain. #2003 builds the repair rules and rewords the docs. The live writer's log tie-break has no tracking issue yet; one is drafted and cited once filed.
