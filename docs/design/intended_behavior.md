# Intended behavior

This page lists the product behaviors aelfrice is meant to have, the check that
shows each one holds, the test that runs the check, and whether the shipped code
meets it today.

Each row has one test in `tests/test_spec_intended_design.py`, marked
`@spec("<row id>")`. The test drives the shipped `aelf` command or hook binary as
a subprocess, on stores under a temporary directory, and builds its state only
through aelfrice's own commands.

A row reads `met` when its test passes on the shipped code. A row reads
`known failure, #N` when the shipped code doesn't meet it yet and issue #N tracks
the work. That row's test carries `@unmet(issue=N, ...)`, which makes it a strict
expected failure:

- While the behavior is missing, the test fails on its own assertion, the run
  reports it as an expected failure, and CI stays green.
- When a change makes the behavior hold, the test passes, strict mode fails the
  run, and that change removes the marker, removes the test's entry from
  `.github/test-outcome-allowlist.txt`, and sets the row to `met`.
- If the test fails for any other reason, such as a missing command or a setup
  step that failed, the run fails, because the marker accepts only an
  `AssertionError`.

`tests/test_xfail_issue_policy.py` keeps this page, the markers, and the
allowlist in step: every row has exactly one test, every test names a row, a
known failure names the same issue as its marker, and every expected failure in
the suite names an issue. Row IDs stay stable. IB-03, IB-09, and IB-12 are
retired and aren't reused.

| ID | Behavior | Acceptance check | Test | Status |
|---|---|---|---|---|
| IB-01 | Onboarding types beliefs through the host's subagents, with no API key. | With no API key set, `aelf onboard --emit-candidates` and then `--accept-classifications` store every candidate with the type the host gave it. | `tests/test_spec_intended_design.py::test_onboarding_types_beliefs_through_the_host_handshake_without_an_api_key` | met |
| IB-02 | The API-key classifier routes are gone. | `aelf onboard <folder> --llm-classify=false` and `aelf doctor --classify-orphans --dry-run` exit 2 as unknown options, and no module under `src/` names the API key variable. | `tests/test_spec_intended_design.py::test_the_api_key_classifier_routes_are_gone` | known failure, #2029 |
| IB-04a | `aelf onboard <path>` reads docs and code. | Onboarding a git repo stores a sentence from its README and a module docstring. | `tests/test_spec_intended_design.py::test_onboarding_reads_docs_and_code` | met |
| IB-04b | `aelf onboard <path>` reads git history. | Onboarding a git repo stores the subject of each of its two commits. | `tests/test_spec_intended_design.py::test_onboarding_reads_git_history` | met |
| IB-04c | `aelf onboard <path>` reads past transcripts in that folder. | Onboarding a git repo that holds a turn log stores a sentence the user typed in it. | `tests/test_spec_intended_design.py::test_onboarding_reads_past_transcripts_in_the_folder` | known failure, #2030 |
| IB-04d | `aelf onboard <path>` reads any folder it's given. | Onboarding a nested folder that isn't a git repo stores its doc and docstring sentences. | `tests/test_spec_intended_design.py::test_onboarding_reads_any_folder_it_is_given` | met |
| IB-05a | Onboarding shows a usage estimate before any subagent runs. | The shipped `/aelf:onboard` command shows the `aelf onboard --check` estimate and waits for confirmation before the step that emits the work, which comes before the first step that starts a subagent. `--emit-candidates` without `--yes` prints the estimate and hands out nothing, and with `--yes` prints the text and source of each candidate that the estimate is computed from. | `tests/test_spec_intended_design.py::test_onboarding_shows_the_usage_estimate_before_any_subagent_runs` | met |
| IB-05b | A re-run of onboarding sends no already-labeled candidate to the model again, so an interrupted run resumes. | After half the candidates are labeled, a second `--emit-candidates` lists only the unlabeled half. | `tests/test_spec_intended_design.py::test_a_rerun_of_onboarding_sends_no_labeled_candidate_again` | met |
| IB-06 | A source added after onboarding gets a deterministic type at ingest, with no network and no API key. | `aelf ingest-transcript` with no API key and every socket refused gives the same types in two fresh stores, and opens no socket. | `tests/test_spec_intended_design.py::test_a_new_source_gets_a_deterministic_type_at_ingest_with_no_network` | met |
| IB-07 | A backfill command relabels a random batch, sends disagreements to a second label, and never relabels a locked belief. | On a store with one lock, the backfill batch holds every unlocked belief and not the lock. | `tests/test_spec_intended_design.py::test_a_backfill_relabels_a_random_batch_and_never_a_locked_belief` | known failure, #2031 |
| IB-08 | Search ranking doesn't read a belief's type. A type may set a belief's starting confidence. | No ranking module (`retrieval.py`, `edge_rerank.py`) reads a belief's type field; the only `type` read there is an edge's type. | `tests/test_spec_intended_design.py::test_ranking_never_reads_a_belief_type` | met |
| IB-10 | Onboarding and ingest write no model-scored relatedness edges. | Onboarding a repo and ingesting a turn log write edges, and none of them is `RELATES_TO`. | `tests/test_spec_intended_design.py::test_onboarding_and_ingest_write_no_model_scored_relatedness_edges` | met |
| IB-11 | Transcript ingest links user turns with `TEMPORAL_NEXT` edges by default. | Three user turns give two `TEMPORAL_NEXT` edges; user, assistant, user gives one. | `tests/test_spec_intended_design.py::test_transcript_ingest_links_user_turns_with_temporal_next` | met |
| IB-13 | A store upgrade works on a copy, prints a before-and-after report, and swaps the copy in only after confirmation. | Answering `n` leaves the store file unchanged, answering `y` exits 0, and both print the report. | `tests/test_spec_intended_design.py::test_a_store_upgrade_works_on_a_copy_and_swaps_only_after_confirmation` | known failure, #2032 |
| IB-14 | Every claim in the README, the docs, the unreleased changelog, and the write-up page links to a test that passes; a claim whose test still passes with its wiring removed counts as failing. | The claims checker passes on the repository and fails on a claim with no ledger line. | `tests/test_spec_intended_design.py::test_every_public_claim_links_to_a_test_that_passes` | known failure, #2033 |
| IB-15 | `aelf status` shows each feature's on or off state and its fire count over the last 7 days. | After two prompt-hook fires, `aelf status` shows the retrieval hook as on with 2 fires. | `tests/test_spec_intended_design.py::test_status_shows_each_feature_state_and_its_fires_over_seven_days` | known failure, #2034 |
| IB-16 | Every PR body and changelog entry states whether the change is on by default, whether the hook path reaches it, what it was measured on, and, for a labeling feature, its precision. | The PR template carries the four lines, and the fragment check fails a fragment without them and passes one with them. | `tests/test_spec_intended_design.py::test_pr_bodies_and_changelog_entries_state_the_fixed_lines` | known failure, #2035 |
| IB-17 | The turn logger drops a line only when the session and text match the previous line within 2 seconds, and never when the host's prompt ID differs. | Two copies of one prompt with the same prompt ID log one user line; with different prompt IDs, two. | `tests/test_spec_intended_design.py::test_the_turn_logger_keeps_a_turn_whose_prompt_id_differs` | known failure, #2000 |
| IB-18 | Cold hook calls stay under 500 ms at p95 on copies of real stores. | The release check times each default-on hook from a cold process. | `scripts/perf_release_check.py` (a release check, not a pytest test) | checked at release, #1934 |
| IB-19 | The context rebuilder runs by default after compaction, and the docs say so. | After three logged turns, `aelf-session-start-hook` with `source: "compact"` emits an `<aelfrice-rebuild>` block, and the `rebuilder` row of the hook table in `docs/user/INSTALL.md` reads **on** for the block. | `tests/test_spec_intended_design.py::test_the_rebuilder_runs_by_default_after_compaction_and_the_docs_say_so` | met |
| IB-20 | The no-topic `aelf wonder` header says related beliefs, not consolidation. | `aelf wonder` with no topic, on a store with one linked pair, prints `related belief(s)` and no `consolidation`. | `tests/test_spec_intended_design.py::test_wonder_with_no_topic_lists_related_beliefs` | met |
| IB-21 | Praise spreads along edges, as criticism does. | On a store with one linked pair, `aelf feedback <src> used` raises the neighbor's posterior mean, and `harmful` lowers it. | `tests/test_spec_intended_design.py::test_praise_spreads_along_edges_as_criticism_does` | met |
| IB-22 | Session start carries the locked rules, then the most-trusted memories. | On a store with one lock and two confirmed beliefs, `aelf-session-start-hook` emits the lock and then a confirmed belief. | `tests/test_spec_intended_design.py::test_session_start_carries_locked_rules_then_the_most_trusted_memories` | known failure, #2037 |
| IB-23 | Released changelog text stays byte-identical; corrections go in the next release's notes. | Each dated release section of `CHANGELOG/v0.md` to `v5.md` matches its hash in `CHANGELOG/RELEASED.sha256`, and every section older than a recorded one has a hash. A release newer than every recorded one passes until its hash is added. | `tests/test_spec_intended_design.py::test_released_changelog_text_stays_byte_identical` | met |
| IB-24 | Decisions and preferences stay whole; looser kinds shrink to their first sentence plus the belief ID; the room freed fills with more memories, up to a set size. | The prompt hook's pack holds a decision and a preference in full, and each two-sentence note as its first sentence and ID only. | `tests/test_spec_intended_design.py::test_the_pack_keeps_decisions_whole_and_shrinks_looser_kinds` | known failure, #2038 |
| IB-25 | Every compaction restores context, locked rules first, then core beliefs. | On each of two compactions in one session, the session-start hook emits the lock and then a core belief that the logged turns don't mention. | `tests/test_spec_intended_design.py::test_every_compaction_restores_locked_rules_then_core_beliefs` | known failure, #2039 |
| IB-26 | Memories that stop helping fade; only locked rules never fade. | Over two sessions, a belief that helped in the first and was retrieved but unused in the second drops below one that kept helping, and the lock keeps its place. | `tests/test_spec_intended_design.py::test_memories_that_stop_helping_fade_and_locked_rules_never_do` | known failure, #2040 |
| IB-27 | Lock overflow keeps the rules closest to the prompt, a before-action hook can block, and nothing locks a belief automatically. | With more locks than fit, the prompt hook keeps the one that matches the prompt; a tool call that breaks a lock is blocked; with the auto-lock setting on, a correction adds no lock. | `tests/test_spec_intended_design.py::test_lock_overflow_keeps_the_closest_rules_a_hook_can_block_and_nothing_autolocks` | known failure, #2041 |
| IB-28 | Unseen memories are tried only after confidence moves. | The prompt hook shows no unrelated belief while confidence is unchanged, and shows one after a feedback event. | `tests/test_spec_intended_design.py::test_unseen_memories_are_tried_only_after_confidence_moves` | known failure, #2042 |
| IB-29 | A lock can carry a trigger on the next action or on prompt words, proposed by the agent and approved by the user, and a rule prints once per output. | A lock with a prompt-word trigger prints once on a prompt that holds the word twice, and not on a prompt without it. | `tests/test_spec_intended_design.py::test_a_lock_trigger_fires_on_its_prompt_words_and_prints_once` | known failure, #2043 |
| IB-30 | Deterministic code gives byte-identical output on two runs. | Onboarding one folder into two fresh stores prints the same output, and `aelf search --json` on two queries, run twice on each store, prints the same bytes. | `tests/test_spec_intended_design.py::test_deterministic_code_gives_byte_identical_output_on_two_runs` | met |
