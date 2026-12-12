# Contributing

Thanks for your interest in contributing. aelfrice has one author, and the bar
for a change is this: is the system better afterward, in a way that tests can
defend?

## Status

For the current line, read [the changelog](CHANGELOG.md), which gives the
latest release. For the landing record, read
[the roadmap](docs/concepts/ROADMAP.md). Issues are welcome, and the author
evaluates each pull request (PR) case by case. The bar is that the
change moves the system measurably forward and justifies itself with a test.

The best categories of PR are:

- A bug fix with a regression test that fails before the fix and passes after
  it.
- A documentation fix: a typo, a broken link, or a claim that is stale against
  the current code.
- A change that closes one of the [known
  limitations](docs/user/LIMITATIONS.md). Open an issue first and agree on the
  approach.

These changes are hard to land without agreement in advance:

- A new CLI subcommand.
- A change to the schema.
- A change that adds a hard dependency.
- Bringing back an earlier research-line feature. A benchmark or an experiment
  must show the impact first.

## How to file a useful issue

Write a one-line title in lowercase, with no period at the end.

```
search: locked-belief order is unstable when budget is exhausted
```

Include these items in the body:

- **What happened.** The exact CLI invocation and the exact output.
- **What you expected.** One line.
- **Environment.** The operating system, the Python version
  (`python --version`), the aelfrice version, and, if it's relevant, the host
  agent.
- **A minimal reproduction.** A directory where `aelf onboard <here>`
  reproduces the problem, or the smallest sequence of CLI calls that causes it.

Do not include your real `memory.db` file. That file is at
`<repo>/.git/aelfrice/memory.db`, or at `~/.aelfrice/memory.db` for a directory
that isn't a git repository, and it contains your private beliefs. Reproduce
the problem on a scratch database (`AELFRICE_DB=/tmp/scratch.db`) and share the
scratch database instead.

## Triage labels

The issue tracker uses a small vocabulary of labels. The in-repo
`aelf gate list` aggregator (`src/aelfrice/gate_list.py`) reads `gate:ratify` /
`gate:prereq` / `bench-gated` / `gate:license` through `gh`. Operator-side scan
tooling reads the remaining labels, and this repository doesn't ship that scan
tooling. The scan tooling determines whether an open issue is ready for a claim,
or whether to hide the issue from the active queue. When an issue is not
immediately actionable, apply one or more of these labels as you file it:

- **`gate:operator`** — an operator decision or operator-side data must
  arrive before the issue can move. For example, a tracker that opens once
  enough telemetry has accumulated to baseline against (#749, #488).
- **`gate:prereq`** — blocked on another tracked work item, such as a
  sub-task, an upstream dependency, or a framework that must land first.
- **`gate:lab-corpus`** — blocked on lab-side corpus delivery. The
  public-tree work cannot exercise its acceptance criteria until the corpus
  is committed.
- **`gate:ratify`** — the issue needs ratification of a design decision
  before implementation begins.
- **`gate:umbrella`** — an umbrella issue that coordinates sub-issues. It
  has no implementation surface of its own, and it closes when its children
  close.
- **`bench-gated`** — the implementation has shipped, and the only
  outstanding work is a benchmark run. The result of the run decides whether
  to flip a default, ship a tuning change, or revert (#769, #697, #491).
- **`attn:decisions-needed`** — the operator must adjudicate something
  before the issue can move. This label differs from `gate:operator` in that
  the operator has all the information but hasn't yet made the choice.

An issue that carries one of these labels appears in the scanner inventory
output, but the scan tooling excludes it from the "next actionable" list.
Applying the right label as you file the issue keeps every fresh scan from
re-evaluating it.

## Where to look for work

The [roadmap](docs/concepts/ROADMAP.md) carries the version-by-version landing
record and the current active line. The [list of known
limitations](docs/user/LIMITATIONS.md) lists the gaps against current HEAD. The
issue tracker is the canonical source of the work in flight.

The contributions with the largest effect tend to land in three places:

- **Bench gates.** Several `bench-gated` issues wait on benchmark runs, and
  each run decides whether to flip a default or to revert (see
  `gh issue list --label bench-gated`).
- **Triage drift.** Some issues carry the `Blocked` label even though their
  blockers have since closed. Surface the status flip instead of an
  implementation.
- **Stale-documentation fixes.** Fix any place where the documentation makes
  a false statement about the code at current HEAD. A documentation audit lives
  in [the audits directory](docs/audits/), and the latest pass lists what is
  outstanding.

## What the project will not do

- Vector embeddings or approximate nearest-neighbor (ANN) search in retrieval.
  Both would require a hard dependency on a vector library, and such a
  dependency defeats the local-stdlib design.
- Cloud sync, accounts, or any data path that is not local.
- A web user interface.
- Integration with chat platforms.

## Development setup

```bash
git clone https://github.com/robotrocketscience/aelfrice.git
cd aelfrice
uv sync --all-groups --all-extras
uv run pytest tests/ -x -q
uv run python scripts/check_pyright_baseline.py
```

**Sync the extras, not only the groups.** `--all-groups` installs the
dependency groups, and `archive` is an *extra* (`pyproject.toml`,
`[project.optional-dependencies]`), so `--all-groups` alone leaves
`cryptography` uninstalled. Two things then go quietly wrong, and both make
your local green weaker than the green that gates the merge:

- Eight uninstall-archive tests skip. They cover the one path where a bug
  destroys data a user asked to keep, and `pytest -rs` names the extra in the
  skip reason (#1548).
- `pyright` cannot resolve `cryptography.fernet` or `cryptography.hazmat` in
  `src/aelfrice/lifecycle.py`, and the cascade of unknown types adds 23
  phantom errors to that file — 31 with the extra, 54 without — so
  `scripts/check_pyright_baseline.py` fails on a correctly set-up machine.
  `.github/workflows/pyright-ratchet.yml` runs `uv sync --frozen
  --all-extras`, which is why CI never sees this.

`tests/test_documented_setup_1548.py` fails if this block stops installing
what the workflows install.

Conventions:

- Use a conventional-commit prefix: `feat:`, `fix:`, `perf:`, `refactor:`, `test:`, `docs:`, `build:`, `ci:`, `style:`, `revert:`, `exp:`, `chore:`, `release:`, `gate:`, `audit:`.
- Make atomic commits. Each commit moves the tree from one tested green state to the next.
- Every change of behavior needs a test.
- **`pyright --strict` does not pass, and no file may get worse.** `pyright src/` reports 973 errors over 75 files under `uv sync --all-groups --all-extras`. Read the live figures from `pyright_baseline.json` rather than from this sentence, which goes stale every time the ratchet turns. `scripts/check_pyright_baseline.py` holds a per-file baseline, and the `pyright-ratchet` workflow fails a pull request that raises any file's count. Drive a file down and regenerate the baseline with `--update`, then commit the lower numbers with the fix. The project deliberately avoids a repo-wide total, because a total lets a fix in one module pay for a regression in another. `tests/` is not gated: `pyproject.toml` includes it, and the count over both trees — `uv run pyright`, with no path argument — is several times the `src/` one. That figure is recorded nowhere, because it moves with every test edit, which is also why freezing it today would put every test edit in conflict with the ratchet.

### Your local test budgets are 4 times the CI budgets

The suite multiplies every wall-clock timeout at collection by
`AELF_TEST_TIMEOUT_SCALE`, and that variable defaults to **4** on your machine.
Every workflow that runs pytest pins the variable to **1** (#1472). A loaded
laptop was failing tests that had no defect, and `aelf-pr-open.sh` runs pytest
with `-x`, so the first such failure ended the run.

As a result, **a timing failure that you cannot reproduce locally
is expected**, because CI runs the same test on a quarter of your budget. To
reproduce CI exactly, run this command:

```bash
AELF_TEST_TIMEOUT_SCALE=1 uv run pytest tests/ -x -q
```

A malformed value falls back to the default and raises no error. Malformed
means non-numeric, zero, negative, or absurdly large. Zero is the value that
matters, because `pytest-timeout` reads a timeout of 0 as *disabled*. A scale
of zero that multiplied through would remove every budget in the suite without
a message, and every test would still pass.

### The bench-gate tier does not run here

A green `pytest tests/` run on this repository does **not** mean the quality
gates passed. It means the run skipped them.

The quality gates for retrieval, compression, and clustering are in
`tests/bench_gate/`. These tests carry the `bench_gated` marker, and they skip
unless `AELFRICE_CORPUS_ROOT` points at a labeled evaluation corpus. That
corpus is private, and this repository is public, so the whole tier skips on
every public CI run. The run prints a `bench-gate tier` summary line with the
number of skips, so nobody can mistake the skips for passes.

**This disposition is deliberate (#1420 §3), not an oversight.** The project
considered the self-hosted-runner alternative and rejected it. `ci.yml` is
`on: pull_request` and runs `uv run pytest tests/`, so a fork PR executes its
own test files on whatever host runs them. A self-hosted runner on a public
repository is arbitrary code execution by any fork author.

The mitigations are all real: a one-shot non-privileged container, network
isolation, no repository secrets, and an approving label gate on fork PRs.
Together they still amount to a standing security commitment, and the purpose
of that commitment is to move one quality signal earlier. At the size of this
repository, the commitment is not worth it.

**The tier runs at the release cut, and nowhere else** (#1477, operator
ruling 2026-08-11). Step 7 of `docs/concepts/RELEASING.md` makes
`scripts/run_bench_gate.sh` a mandatory step, and the output of that step goes
into the release PR. There is no cron job and no lab-side CI job. The private
repository has no CI at all, so "runs lab-side" was never true of anything.

A job built in the private repository today would exercise a minority of the
tier, because the corpus covers only some of the scaffolded modules. The
release cut is the moment when the project consumes the verdicts, and a
checklist step that blocks the cut is the one schedule that cannot stop
without notice.

Read the summary block of the tier, not the pass count. The block separates
five states:

- Tests that **executed** against the corpus. A test counts here only when it
  recorded a null-model verdict of `ACCEPT` (#1581).
- Corpus modules **rejected by their own null model** (#1581). The gate ran
  and produced no verdict, because the corpus cannot separate the shipped
  implementation from a model that cannot represent what the gate measures.
- Tests that ran against the corpus but recorded **no null-model verdict**,
  listed by test ID. A test lands here when it calls no guard, when its guard
  call never executed, or when its shipped arm raised before it scored.
- Tests that skipped because a named corpus **module** is missing, empty,
  underfilled, or ungradeable. The last two report as `UNVERIFIED`: a
  half-built module is not an absent one.
- The whole tier skipped for want of a corpus root.

Only the first state is a verdict. A run that reports "N passed" while most
modules skipped is the normal case today, and the block states which tests are
in which state.

Every gate declares its family and its null model in `GATE_DECLARATIONS` in
`tests/bench_gate/null_model.py`, and runs that null model on the same rows in
the same test. See `tests/corpus/v2_0/README.md` for the families, the two
structural pre-filters, and what to do when you add a module.

If you change retrieval ranking, compression, or clustering behavior, say so
in the PR body. Expect the quality evidence to come from a corpus-bearing run
rather than from a green CI run.

### A test that starts to skip fails `test-outcomes`

The `test-outcomes` job in `ci.yml` compares the outcome of every test in your
pull request with the last green run on `main` (#1786). The merge train waits
for its check-run and refuses a head where the job fails.

The job fails when a test does one of these things:

- Moves from any other outcome to skipped, xfailed, or never executed.
- Arrives new as skipped or xfailed.

The job also fails when a leg left no JUnit report, unless the `pytest` job
marks the run as docs-only: its `full_suite` output is `false` and its result is
`success`. A docs-only pull request writes no report and passes.

The job passes in these cases:

- A new test never executes. The latency tests behind `--run-perf` and the
  bench-gate tests skip on every CI leg by design. This pass does not hold when
  the same test function lost a test with another outcome, since that test may
  be the one that moved behind the gate.
- A test is renamed. Within one test function, the job reads new test IDs as
  renames of removed ones when both groups hold the same outcomes the same
  number of times, so a pytest upgrade that renames parameter IDs passes. Any
  other mix pairs nothing, and a new skip in that function fails. A passing
  test renamed into a skip or into never executed fails unless another test in
  that function goes the other way at the same time: the outcomes then match,
  and the job cannot see the swap.
- A test is removed. The job counts removals and never fails on them, by
  operator ruling. So a passing test removed in the same change as an unrelated
  new never-executed test passes too, and the review has to catch that. A
  function renamed behind the perf or bench gate, or moved to another class or
  module, reads as a removal plus an unrelated new test and passes, as the
  removals ruling allows.
- A test fails, errors, or passes while marked xfail. The `pytest` legs fail
  on those.

If a test is meant to skip on the CI legs, such as a Windows-only test on the
Linux runners, add its ID to `.github/test-outcome-allowlist.txt` with a `#`
line above it that says why. A skip reason counts only when it is exactly one of
the perf or bench-gate reasons, which make a test never executed. Any other
reason reads as skipped, so a `skipif` marker alone does not exempt the test.
Copy the ID from the job's step summary; the file header describes the `*`
wildcard.

When the job fails, read its first annotation, which says what failed and counts
any violations on each leg. The step summary names the first 50 tests of each
list on each leg, and the `test-outcome-record-<sha>` artifact holds every
test's outcome on both legs.
If the job finds no baseline, it warns and passes: JUnit artifacts expire after
30 days, and a docs-only pull request uploads none. If the lookup itself fails,
for example on a GitHub API error, the job fails and its first annotation says
why, so rerun the job. A docs-only run has no report to compare, so it warns on
a failed lookup and passes. A dispatched run finds its base from the merge base of
`main` and the tested commit and runs the same diff, so dispatching a head that
regresses fails too. The docstring of `scripts/test_outcome_record.py` has the
full rules.

### The nightly canary

The `nightly-canary` workflow runs the full suite on `main` every night at 02:17
UTC (#1786). You can also dispatch it from `main`. A dispatch from any other
branch tests nothing.

The workflow runs these jobs:

- `suite` runs the `pytest` job's command on the canary legs, Python 3.12 and
  3.13, and on a report-only leg, Python 3.14. It then reruns each leg's failures
  once. A test that passes on the rerun is flaky. A test
  that fails again is confirmed. It also runs the producer check, which the
  `pytest` job leaves to the `derived-figures` job.
- `suite-macos` runs the same steps on a second report-only leg, `macos-3.13`:
  Python 3.13 on `macos-15`. macOS runs only in this workflow, so no pull request
  runs it.
- `stage0` runs the `tests/stage0` acceptance suite on a report-only leg,
  `stage0-3.14` (Python 3.14 on `ubuntu-24.04`), installing `lsof` and rerunning
  failures once.
- `stage0-macos` runs the same `tests/stage0` steps on a report-only macOS leg,
  `stage0-macos-3.13`: Python 3.13 on `macos-15`.
- `triage` reruns the confirmed failures on the last green commit, under the
  Python of the leg that failed them. A test that also fails there is
  environment drift. For the other tests, `triage` bisects the pull requests
  merged since that commit.
- `publish` writes the night to the `test-results` branch. The first run creates
  the branch.
- `report` opens, updates, and closes the night's issues. It runs even when an
  earlier job failed, and it runs no test.

A red canary leg fails the `suite` job, and an `incomplete` night fails the `publish`
job after it writes the night, so the Actions tab shows both as a failed run. A
report-only job that passes its own cap makes the run read `cancelled`, even with
green canary legs. The later jobs still run, and the night's verdict in `index.jsonl`
still tells you whether the night was red. If you cancel a run by hand while the
macOS job queues, `triage` doesn't run, so the canary legs that finished get no
record that night.

The canary opens issues with the `nightly-regression` label, and creates the
label if it's missing. A test already in an open issue gets no new issue, and a
mass failure opens one issue, which lists the night's event keys and names no
culprit. An open issue stays quiet unless its tests change.
The canary then edits the test list and adds one comment. Re-running a run adds
nothing, and re-running a run older than the newest one on `test-results` changes
no issue. The `stale` workflow skips this label, so a regression that still fails
doesn't close for being quiet.

The canary closes an issue when every test in it passes in the full run on both
canary legs. It comments `recovered at <sha7> (<run url>)` first. A test that
only passes on the rerun doesn't count, and neither does a night that left no
result for the test. If you remove, rename, or skip a test, close its issue
yourself, because the canary never sees that test pass. An issue with too many
tests to track each one names no culprit, takes in later nights' failures, and
closes only on a night when no test goes red on either leg.

You can edit an issue the canary opened, but keep the
`<!-- nightly-canary-event v1 key=<key> -->` and `<!-- nightly-canary-tests [...] -->`
lines. The canary reads its state from them. An issue with no event line is no
longer the canary's, so the next night opens a new one.

To read the newest night, run these commands:

```bash
git fetch origin test-results
git show origin/test-results:index.jsonl | tail -n 1
```

The `test-results` branch holds these files:

- `index.jsonl` has one line for each run: the run, the date, the commit, the
  verdict, each leg's `status`, the flaky tests on each leg, and the event keys.
- `last-green.json` names the newest green commit. It moves only on a green
  night.
- `runs/<date>-<run_id>-a<attempt>/record.json` holds the outcome of every test
  on each leg.
- `runs/<date>-<run_id>-a<attempt>/triage.json` holds the events, the tests left
  to bisect, and each bisect's log.

A night's verdict is `green` when both canary legs reported and no test is confirmed,
`incomplete` when a canary leg left no usable report, and `red` otherwise. A flaky test
doesn't change the verdict.

The `3.14` and `stage0-3.14` legs track a Python version that aelfrice doesn't
support yet. The `macos-3.13` and `stage0-macos-3.13` legs report on macOS and
aren't a supported-tier promise. Each leg has
the `extra` role in the record, so a red, broken, or missing report-only leg
doesn't change the verdict or fail the run. A report-only leg opens no issue, gets
no drift check or bisect, and never moves the `canary` entry in `last-green.json`.

An operator decides whether to promote a report-only leg after 14 green nights, and nothing
promotes it automatically. To read each leg's current streak, in nights, run this command:

```bash
git show origin/test-results:index.jsonl | python3 -c '
import json, sys
nights = {"3.14": set(), "macos-3.13": set(), "stage0-3.14": set(), "stage0-macos-3.13": set()}
for line in sys.stdin:
    run = json.loads(line)
    for leg in nights:
        nights[leg] = nights[leg] | {run["date"]} if run["status"].get(leg) == "green" else set()
for leg in nights:
    print(leg, len(nights[leg]))
'
```

The command reads each run's `status` for each leg, and any status other than
`green` starts that leg's count again. Two green runs on one date count as one night. A
night with no line in the index neither counts nor starts the count again, so check
the dates for gaps before you rely on the count.

Each event key says what the canary found:

- `pr-<N>`: the bisect points at pull request N.
- `commit-<sha12>`: the bisect points at a commit that no pull request merged.
- `range-<good12>-<bad12>`: the bisect narrowed the break to this range and named
  no commit. The event's `reasons` map says why for each test.
- `drift-<sha12>`: the tests also fail on the last green commit, so the
  environment may have changed.
- `collection-error-<sha12>`: pytest could not import a test module or a
  `conftest.py`.
- `no-baseline-<sha12>`: tests failed, and there is no green night to compare
  with.
- `canary-broken`: a leg is missing or produced no usable result, the night left
  no record at all, or the triage step left no `triage.json` on a night that
  wasn't green.

A bisect names the commit where a test started to fail, which may not be the
cause. The docstring of `scripts/nightly_bisect.py` lists what the checks can't
detect, and the docstring of `scripts/nightly_canary.py` has the full rules. Each
leg's reports stay for 30 days in the `nightly-<leg>-<sha>-a<attempt>` artifact,
and the night's working files in the `nightly-triage-<sha>` artifact.

### Changelog entries — one file per entry

**Add a file under `CHANGELOG/unreleased/`. Do not edit the
`[Unreleased]` block of `CHANGELOG/v5.md`.**

```
CHANGELOG/unreleased/<issue>-<slug>.md
```

```markdown
### Fixed

- **One-line title ([#1475](https://github.com/robotrocketscience/aelfrice/issues/1475)).** Body prose.
```

Put exactly one `### <Category>` heading and exactly one top-level `- `
bullet in each file. The category is one of `Added`, `Changed`,
`Deprecated`, `Removed`, `Fixed`, `Security`, `Performance`,
`Documentation`, `Build`, `CI`, `Dependencies`, `Internal`, `Reverted`,
`Notes`. This set is the `CATEGORIES` list in
`scripts/collate_changelog.py`, and it is exactly the set that the committed
changelogs already use. Collation preserves indented continuation
paragraphs under the bullet verbatim. `scripts/collate_changelog.py`
refuses a file that breaks either rule, and it does not guess.

The directory is flat, and it holds nothing else. A different suffix
(`.txt`, `.markdown`, an uppercase `.MD`) is an error, and so is an
extensionless file or a subdirectory. The error names the path.
Collation, `scripts/check_changelog_dupes.py`, and `release-docs-check`
all report this error. All three refuse the file, and none of them skips
it. A file that collation does not collect is a file that the release
omits without any message.

The reason (#1475): entries are single lines of 2,000-4,500 characters.
Thirteen of fourteen open PRs were inserting them into the same
eight-line region, and every merge then forced a hand resolution on every
remaining PR. That resolution works on two 4 KB lines. A line has no
granularity inside it, so the resolution can drop an entry and leave no
trace in the diff. Two branches that add files at distinct paths never
conflict.

**Transition.** The `[Unreleased]` block is still valid. Collation emits
the block first and the files second, so a PR that already edits that block
does not need a rebase onto this convention before a merge. Write new
entries as files.

**At release time**, `scripts/collate_changelog.py` folds the block and
the files into the dated section of `CHANGELOG/v<major>.md`. It then
empties the directory; for the full release sequence, read
[the release procedure](docs/concepts/RELEASING.md).
`release-docs-check` fails a release PR that leaves the block or the
directory undrained. `scripts/check_changelog_dupes.py` compares the
entry files against each other and against the block, so it still
catches two PRs that restate the same fix in two files.

### Documentation style

The documentation follows the [Google developer documentation style
guide](https://developers.google.com/style). Apply these rules when you write
or change a documentation file:

- Address the reader as "you", and write in the present tense.
- Write in the active voice, and name the actor.
- Use the imperative for an instruction, and state the condition before it:
  "To rebuild the index, run `aelf doctor`."
- Write one idea in each sentence, and keep sentences short.
- Use sentence case for every heading.
- Use no idiom and no metaphor. The audience is global.
- Use one term for one concept, and use the term that the code uses.
- Spell out an acronym at its first use in the file.
- Use serial commas, US spelling, and link text that names its destination.
- Check anything you are unsure of against the [word
  list](https://developers.google.com/style/word-list).

Two rules protect the meaning, and they matter more than the rules above:

- **Keep the modal verbs.** `should`, `may`, `can`, `would`, and `tends to`
  are not idiom. A hedge states how certain the author is, so it is a fact. Do
  not delete a hedge to shorten a sentence, and do not promote `should` to
  `must`.
- **Keep the connective that carries the argument.** A short sentence is
  worth less than a correct one. When you split `X, because Y` into two
  sentences, the reason disappears, and the paragraph states two unrelated
  facts. A two-clause causal sentence is better than that.

`scripts/check_doc_preservation.py` verifies a rewrite of a documentation
file. It checks that the rewrite lost no number, no link, no code block, no
inline code span, no table row, and no section. It also checks that the
rewrite broke no in-document link. The check is one-directional: an addition
is allowed, and the script reports it as a note.

The script cannot check the two rules above. It compares tokens, so a rewrite
that turns `should` into `must` keeps every token. A person must read the
change.

### Commit-message prefix enforcement

`scripts/check-commit-msg.py` validates every commit subject. The subject must
start with an allowed conventional-commit prefix (`feat:`, `fix:`, and the
others, with an optional scope and an optional `!`). After you clone the
repository, install the local hook one time:

```bash
sh scripts/setup-hooks.sh
```

This command sets `core.hooksPath = .githooks`, and the `commit-msg` hook then
runs automatically. Do not use `--no-verify`.

**CI also enforces the prefixes.** The `commit-msg-prefix` job in
`.github/workflows/staging-gate.yml` checks every commit in the PR range.
If any commit has an invalid prefix, the job fails. The `Merge ` and
`Revert ` subjects that git generates are exempt.

### Pre-push branch-freshness check

`.githooks/pre-push` stops a push when the merge-base of the branch with
`origin/main` is older than the freshness threshold. The default threshold
is 4 hours. The hook catches the drift pattern of parallel sessions: a
feature branch stays unmerged long enough that PRs land against a stale
baseline. The same `scripts/setup-hooks.sh` step above wires the hook in.

You can configure the threshold in two ways:

- `AELF_PRE_PUSH_FRESHNESS_HOURS=24 git push ...` — one shot for a single invocation.
- `git config aelfrice.prepushFreshnessHours 24` — the repo-local default.

To bypass the check for a one-off emergency push, run this command:

```bash
ALLOW_STALE_BRANCH_PUSH=1 git push ...
```

The override emits a warning to stderr, so the transcript shows the
divergence. The hook always allows a push to `main` itself, and it always
allows a branch deletion.

### PR body requirements

The `pr-body-issue-link` CI job warns when a PR body contains no GitHub
auto-close keyword, for example `Closes #N`, `Fixes #N`, or `Resolves #N`.
The job never blocks the PR. The warning is advisory, and it helps keep the
traceability between an issue and a PR intact.

Your PR can legitimately have no associated issue, for example a dependency
bump, a release commit, or a refactor with no issue filed. In that case, add
the opt-out marker anywhere in the PR body:

```html
<!-- no-issue -->
```

The marker stops the warning, and it requires no fake issue link.

### Merging — the `ready-to-merge` label

`main` accepts only a fast-forward (FF) push, and `main` also requires a
signature. To get a PR onto `main`, follow these steps:

1. Open the PR. Let CI run.
2. When CI is green, and when you or a reviewer are satisfied, add the
   `ready-to-merge` label to the PR.

The `merge-train` workflow (`.github/workflows/merge-train.yml`)
serializes the merges, picking up the labeled PRs one at a time. For each PR,
it verifies that the branch is a fast-forward on current `main` and that all
commits are signed, waits for the gating checks to complete, and then makes an
FF push to `main`. The concurrency of the workflow is 1, so no two merges race.

"Gating" is wider than the nine contexts that branch protection marks
*required*. `scripts/merge_train_gate.py` blocks on any failing check-run
that is not advisory. The script also has a presence floor: the set of checks
that must have *reported at all*, not merely not-failed. That floor is the
required set plus every check that a `pull_request` workflow with no `paths:`
filter emits (#1458).

A head that never ran `migration-policy-check`, `typos`, or `bench-smoke`
therefore does not merge, even though none of those three is required.
Path-filtered workflows stay outside the floor by design. A docs-only PR
never runs `e2e` or `CodeQL`, and a floor on those two would block such a PR
forever.

If the bot rejects the push, it removes the label and posts a comment that
explains why. The most common cause is "branch is not fast-forward", because
another PR merged while yours was queued. To recover:

1. Rebase locally with `git rebase github/main`.
2. Force-push the branch.
3. Add the label again.

The bot has no signing key, so it cannot rebase on your behalf. For the
original rationale for no auto-rebase (#341), read
`.github/workflows/flag-stale-open-prs.yml`. Authors rebase, and the bot only
FFs.

After a successful FF the bot dispatches the post-merge workflows itself
(#1423), and it has no alternative. It makes the FF push with
`secrets.GITHUB_TOKEN`, and GitHub raises no workflow runs from events made
with that token. `on: push: branches: [main]` therefore stopped firing on the
day when the `merge-train` workflow became the merge mechanism.

`release-drafter` and `flag-stale-open-prs` have no other trigger, so they
stopped running at all. `workflow_dispatch` is one of the two documented
exceptions to that guard.

`scripts/push_trigger_workflows.py` derives the dispatch list from the
workflow files, so the train picks up a new `push: [main]` workflow
without an edit to the train. A new workflow does need its own
`workflow_dispatch:` trigger to be dispatchable. Without that trigger,
`gh workflow run` returns a 422 error, and
`tests/test_merge_train_dispatch.py` fails if a `push: [main]` workflow does
not have one.

A dispatch failure only warns. It never fails a merge that has already
landed. If `main` outruns any of those workflows by more than 14 days,
`.github/workflows/push-trigger-heartbeat.yml` opens an issue.

The PR-size soft-cap (`.github/workflows/pr-size-soft-cap.yml`) posts an
advisory comment on a PR over 200 lines of code or 3 files. A smaller PR is
less likely to lose the FF race. Apply `size:override` for a legitimate large
diff, such as a refactor, a removal, or generated code.

Both workflows shipped as part of #602.

### Dependency updates from Dependabot

`.github/dependabot.yml` asks Dependabot for weekly updates in two
ecosystems: the actions the workflows run (`github-actions`) and the Python
dependencies in `pyproject.toml` and `uv.lock` (`uv`). Minor and patch bumps
arrive grouped, one PR per ecosystem. A major bump arrives as its own PR.
Every PR title and commit subject starts with `build(deps):`, or with
`build(deps-dev):` when every package the PR bumps is in the `dev` group of
`pyproject.toml`. The `pr-title-prefix` and `commit-msg-prefix` checks accept
both, so they pass without an edit.

A Dependabot PR reaches `main` the same way as every other PR: through the
merge train, after a person reads the diff and adds `ready-to-merge`. Nothing
merges it on its own. The Dependabot configuration has no auto-merge rule,
and no workflow calls `gh pr merge --auto`. Don't enable auto-merge on a
Dependabot PR, even if the repository settings allow it. On these PRs, expect
the following:

- `pattern-scan` skips when the actor is `dependabot[bot]`. The other
  staging-gate jobs run. `history-scan` reads `SCAN_RULES_B64` from the
  Dependabot secret store, which holds a copy of the Actions secret. If that
  copy is missing, `history-scan` fails rather than scanning nothing.
- `pr-body-issue-link` warns, because the body has no issue link. The job
  never blocks.
- Dependabot signs its commits with GitHub's key, so the signature check in
  the train passes. The train has no author check of its own. The
  `history-scan` job runs `scripts/check_commit_identity.py`, which accepts
  `dependabot[bot]` and its noreply address, and the train waits for
  `history-scan` with the other required checks.

For an action bump, Dependabot rewrites the commit sha on the `uses:` line
and the version comment beside it. It finds the current version from the
tags that point at the sha. Keep the comment anyway: it tells a reviewer which
release a sha names, and `tests/test_workflow_supply_chain_1786.py` fails on
any `uses:` line that names a tag instead of a sha or has no `# vX.Y.Z`
comment. The same test holds the `uvx` tool versions in the workflows to an
exact pin, keeps the `zizmor` check blocking at high severity, and allows
`harden-runner` only in jobs that hold a write token or read a secret. The
`zizmor` check runs on every PR, since zizmor also reads files outside
`.github/workflows/`, such as `.github/dependabot.yml`, any `action.yml`, and
its own `zizmor.yml`. That puts `zizmor` in the presence floor, so the merge
train waits for it.

### When a check never reports — how to re-run it by hand

Occasionally a required check never appears on a PR. The causes are:

- GitHub throttles webhook delivery during an incident.
- Somebody deletes a run before a re-run can start.
- An `on:` block stops matching.

The PR is then not mergeable. A push does not repair the PR either, because
the push is exactly the event that GitHub does not deliver.

`ci.yml` and `staging-gate.yml` accept `workflow_dispatch`. Between them
these two workflows carry all nine required contexts: `pytest (3.12)`,
`pytest (3.13)`, `stage0 (3.12)`, `stage0 (3.13)`, `claims-ledger`,
`test-outcomes`, `secrets-scan`, `pattern-scan`, and `history-scan` (see
`DESIRED_REQUIRED_CHECKS` in `scripts/sync-repo-settings.sh`). A
dispatch goes over the REST API rather than the webhook path, so a dispatch
still works when delivery is degraded:

```sh
gh workflow run ci.yml          --repo robotrocketscience/aelfrice --ref <your-branch>
gh workflow run staging-gate.yml --repo robotrocketscience/aelfrice --ref <your-branch>
gh run list --repo robotrocketscience/aelfrice --workflow ci.yml --limit 3
```

Three properties are worth your attention. The third one is a caveat, not a
feature.

- **A dispatch cannot report against a commit it did not test.** These
  workflows deliberately have no `ref` *input*. The check-runs of a run
  attach to the head SHA of the ref of the dispatch, while branch protection
  and `merge-train` both evaluate the checks on the head SHA of the PR. For the
  same reason, `actions/checkout` in these two workflows must likewise never
  pin a `ref:`. A test enforces both rules.
- **A dispatched `ci.yml` always runs the full suite.** The
  `dorny/paths-filter` short-circuit is `pull_request`-only. A dispatch has
  no diff base, and a job that skips must never report a pass that looks like
  a run (#1160).

  For a related reason, no job in either workflow may be guarded to
  `pull_request` only. A guarded job still emits a check-run with the
  conclusion `skipped` and a *later* `started_at`.
  `merge_train_gate.latest_per_name` keeps the newest row per name, and
  `skipped` is not a failing conclusion, so such a row would overwrite an
  earlier real `failure` and clear a red gate. The two jobs that genuinely
  cannot run outside a pull request live in `pr-metadata.yml`, which has no
  `workflow_dispatch`.
- **⚠️ A dispatch of these two does *not* mean the PR is safe to label.**
  The two workflows produce the nine *required* contexts. The presence floor
  of `merge-train` (`missing`, #1435, #1458) is the required set plus
  `merge_train_gate.FLOOR_NAMES`, the check-runs of every workflow that runs
  on every PR head. The train waits for a floor row that has not reported
  and fails the run when its wait ends. An *absence test* evaluates every
  other gating check, and an absent check satisfies that test. A head that
  carries every floor row therefore evaluates as green while a path-filtered
  check never ran. Before you label the PR, list what is actually on the head
  SHA:

  ```sh
  gh api repos/robotrocketscience/aelfrice/commits/<head-sha>/check-runs \
      --jq '[.check_runs[] | {n: .name, c: .conclusion}]'
  ```

  Compare the output against the *check-run* names. A check-run name is a job
  name and not a workflow name. The two differ for most of these workflows,
  so a list of workflow names would never match anything:

  | Workflow | Check-run name(s) |
  | --- | --- |
  | `migration-policy-check.yml` | `migration-policy-check` |
  | `typos.yml` | `typos` |
  | `bench-smoke.yml` | `bench-smoke` |
  | `deadcode.yml` | `deptry`, `vulture` |
  | `e2e.yml` | `e2e (pipx)`, `e2e (uv-tool)`, `e2e (venv-pip)` |
  | `codeql.yml` | `analyze (actions)`, `analyze (python)` |
  | `eval-calibration.yml` | `calibration` |
  | `windows-smoke.yml` | `smoke` |
  | `zizmor.yml` | `zizmor` |
  | `ci.yml` | `pytest (3.12)`, `pytest (3.13)`, `stage0 (3.12)`, `stage0 (3.13)`, `derived-figures (3.12)`, `derived-figures (3.13)`, `posterior-writers`, `claims-ledger`, `test-outcomes` |
  | `staging-gate.yml` | `secrets-scan`, `pattern-scan`, `history-scan`, `commit-msg-prefix`, `release-docs-check` |
  | `pr-metadata.yml` | `pr-title-prefix`, `pr-body-issue-link` |
  | `pr-size-soft-cap.yml` | `size-check` |
  | `label-docs.yml` | `label` |
  | `replay-soak-gate.yml` | `consecutive-green` |
  | `e2e.yml` | also `surface-failure` |
  | `auto-add-to-board.yml` | `add-to-board` |
  | `merge-train.yml` | `merge` |

  **After a dispatch-only recovery, check the `pr-title-prefix` and
  `pr-body-issue-link` rows first.** They live in `pr-metadata.yml`, which
  deliberately has no `workflow_dispatch`. They are therefore exactly the
  gating checks a dispatch cannot produce. Both are floor rows, so if they
  are missing, the train waits for them and then fails the run, however
  green the dispatched rows look.

  Not all of them belong on every head, so an absent row is not automatically
  a problem. `windows-smoke.yml`, `eval-calibration.yml`, and `e2e.yml`
  carry workflow-level `paths:` filters, and `deadcode.yml` and `codeql.yml`
  carry `paths-ignore:`. Those check-runs are legitimately
  missing on a head that touches none of their paths.

  `smoke`, for instance, only appears when the PR touches `src/**`,
  `tests/test_windows_portability_1329.py`, `pyproject.toml`, or its own
  workflow file. Read the `on:` block before you conclude that a row should
  have been there. Expect one extra name: code scanning posts its own
  `CodeQL` check-run from the `github-advanced-security` app alongside the
  two `analyze (…)` jobs.

  The work to widen the presence floor to cover the whole gating set is
  tracked separately. This section is the interim instruction, not the fix.

Shipped as part of #1436.

## Code of Conduct

Read [the code of conduct](CODE_OF_CONDUCT.md). The short version: be
respectful, focus on the work, and do not harass anybody.

## Security

Read [the security policy](SECURITY.md). The project treats a privacy bug as a
security bug.
