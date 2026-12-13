# Privacy and Security

This page lists verifiable properties of the codebase, not marketing claims. You can confirm every one of them by reading the source.

<p align="center"><img src="../assets/08-setr.png" width="60%" alt="A single figure split down its midline — a blue-robed teacher on the left, a red-black dragon on the right — flanked by a spiral glass tower and a basalt column"></p>

## Local storage and retrieval

The store, retrieval, scoring, scanner, and feedback paths all run locally against SQLite. These files contain no network code: `store.py`, `retrieval.py`, `scoring.py`, `feedback.py`, `scanner.py`, and `cli.py`. To confirm that, run this command:

```bash
grep -rE "requests|httpx|urllib|aiohttp|socket\.|http\." src/aelfrice/
```

**That grep is necessary but not sufficient. Here is what it misses.** It matches in-process HTTP calls and socket calls only. It cannot match a network call that the code makes by starting another program: `subprocess.run(["gh", ...])` contains none of those tokens. Two shipped hooks do exactly that: the pre-issue duplicate guard and background core-gate labeling, both described below. To cover that class as well, run a second command:

```bash
grep -rE "subprocess|Popen|os\.system" src/aelfrice/
```

Then read the argv of each hit. `git` is local; `gh`, `claude`, and `uv tool install` are not.


Four exceptions are on by default:

- **The update notifier** (`lifecycle.py`) makes one GET request to `https://pypi.org/pypi/aelfrice/json` to check for new releases, gated by a time-to-live (TTL). When the cached result is older than the TTL, an `aelf` command or a hook starts a detached Python process that makes the request, so the command doesn't wait for it. It transmits nothing; it only reads. To disable the notifier, run `export AELF_NO_UPDATE_CHECK=1`.
- **The pre-issue duplicate guard** (`pre_issue_create_hook.py`, installed by default since v3.4.0) runs `gh issue list --search <tokens>` before a `gh issue create` tool call, and warns you about duplicates. **This guard does transmit data:** the tokens come from the issue title you typed. It fires only on `gh issue create`, never on ordinary retrieval, on ingest, or on any other command. To disable the guard, run `export AELFRICE_NO_PRE_ISSUE_GUARD=1`. To bypass a single call, set `ALLOW_DUP_ISSUE=1`. To never install the guard, run `aelf setup --no-pre-issue-guard`.
- **Background core-gate labeling** (`core_gate_background.py`, on by default since #1741) runs your `claude` CLI as `claude -p` on its smallest model in a detached process when the Stop hook finds new core candidates. **This path does transmit data:** the stored text of up to 50 beliefs that the session created, inside the classifier prompt, to the model behind your `claude` login, which is the same provider your conversation already goes to. aelfrice passes the run only what a CLI needs to start: `PATH`, your home folder, user, and shell, the locale and time zone, the temporary folder, the terminal, and `CLAUDE_CONFIG_DIR`. No key, token, cloud credential, provider switch, endpoint, proxy, or model override you exported reaches it. It also loads none of your user, project, or local `claude` settings for the run, so an `apiKeyHelper` or a key in a settings `env` block isn't used either. Managed settings that your organization deploys still apply, including any credentials they set. It runs only when `claude` is on your `PATH`, and never in a headless session or on the Codex host. Since #1761 it also runs on Windows. To disable it, set `AELFRICE_CORE_GATE_BACKGROUND=0` or `[core_gate] background = false`.
- **The one-shot uv-tool migration** (`lifecycle.py`) runs only when you pass `--migrate-to-uv` to `aelf setup` (off by default, #1910), when this machine has no uv-tool install of aelfrice and `uv` is on your `PATH`. `aelf setup --host codex` doesn't run it. It runs `uv tool install --force aelfrice`, which requests aelfrice and its dependencies from your package index and downloads any of their files that uv's cache lacks. It transmits nothing beyond those package requests. It also installs every aelfrice command, `aelf` and the hook programs, into uv's tool bin folder (`~/.local/bin` by default), replacing any copies there, and on success it writes `~/.aelfrice/migrated-to-uv`. After that, `aelf setup --migrate-to-uv` skips the migration while either that file or the uv-tool install exists, so it runs again only when both are gone, for example after `aelf uninstall` and `uv tool uninstall aelfrice`. If aelfrice can't write the file, setup does not report the migration as a success and names the unwritable sentinel path. It is opt-in via `--migrate-to-uv`.

## No telemetry

aelfrice doesn't report back to any server. **The shipped package contains no network telemetry:** no conditional import for telemetry, no commented-out endpoint, and no environment-variable switch that turns telemetry on. A local-only writer of session statistics does exist (`aelf session-delta`, [`src/aelfrice/telemetry.py`](../../src/aelfrice/telemetry.py)), and it stays inert until you wire a SessionEnd hook yourself. It appends counts to `~/.aelfrice/telemetry.jsonl` and makes no network calls. To confirm that, read `pyproject.toml`: the base install adds only `numpy`, `scipy`, and `snowballstemmer`, and those three packages do the local retrieval math and contain no network code. The `[archive]` and `[benchmarks]` extras are opt-in; `pip install aelfrice` on its own installs neither.

## Onboard-time outbound call

aelfrice runs LLM-quality labeling once per project, at onboard time. Retrieval and storage stay local. Two default-on paths still send content during routine use: the pre-issue duplicate guard sends words from an issue title you type, and background core-gate labeling sends the session's new core candidates. The uv-tool migration in `aelf setup` runs only when you opt in with `--migrate-to-uv`, and sends only package requests. The table at the end of this section lists every outbound path and its default.

**Onboarding makes zero direct calls from the aelfrice CLI.** When you run `/aelf:onboard <path>` from a host that can start subagents, the slash command body in [`src/aelfrice/slash_commands/onboard.md`](../../src/aelfrice/slash_commands/onboard.md) shows you an estimate of the subagent calls first and waits for your confirmation. It then has the host's own subagents type the candidate sentences and label the candidate pairs, on the cheapest model in the host's stack. The host already has whatever credentials and billing it needs, and aelfrice needs no API key. Your data already goes to your host LLM, so aelfrice reuses that stack to label once.

`aelf onboard <path>` from a plain shell runs the regex classifier and makes no network call. The API-key classifier routes, `aelf onboard --llm-classify` and `aelf doctor --classify-orphans`, are removed, along with the `[onboard-llm]` extra. No aelfrice code reads `ANTHROPIC_API_KEY`.

**What the host's subagents see:** the candidate sentences and paragraphs that the onboard scanner already extracts, with their `source` strings (for example `doc:README.md:p3`), and for each candidate pair the two statements' texts. Those candidates are markdown paragraphs, git commit subjects, and Python docstrings. A pair end can be a belief that an earlier onboard of the same corpus already stored.

**What onboarding never hands out:**

- file contents beyond the extracted candidate,
- working directory paths,
- hostnames,
- usernames,
- machine ids,
- git remotes,
- the git config,
- the git author email,
- anything in a file that matches the `INEDIBLE` marker,
- anything in a `_SKIP_DIRS` directory,
- locked beliefs.

The opt-out surface is the same surface that already governs the local ingest.

**Telemetry remains zero.** aelfrice sends no report about its own LLM usage. On the host-driven path, the aelfrice CLI makes zero direct outbound calls, because the host LLM handles its own network I/O under its own credentials.

**The shipped aelfrice package has six outbound-capable paths. Three of these paths run by default.** This page counts paths, not calls, because one path can issue several batched requests in one run.

| Path | Default | Transmits |
|---|---|---|
| Update notifier — a TTL-gated GET to `https://pypi.org/pypi/aelfrice/json`. To disable it, set `AELF_NO_UPDATE_CHECK=1`. | **on** | nothing; the notifier only reads |
| Pre-issue duplicate guard — `gh issue list --search <tokens>` before `gh issue create`. To disable it, set `AELFRICE_NO_PRE_ISSUE_GUARD=1`. To bypass it once, set `ALLOW_DUP_ISSUE=1`. To never install it, run `aelf setup --no-pre-issue-guard`. | **on** since v3.4.0 | **yes** — the tokens come from the issue title you typed |
| Background core-gate labeling — `claude -p` on its smallest model in a detached process (`core_gate_background.py`). To disable it, set `AELFRICE_CORE_GATE_BACKGROUND=0` or `[core_gate] background = false`. | **on** since #1741, and on Windows since #1761, when `claude` is on `PATH` | **yes** — the text of the session's new core candidates, to the model behind your `claude` login |
| One-shot uv-tool migration in `aelf setup --migrate-to-uv`, not in `aelf setup --host codex`: `uv tool install --force aelfrice` (`lifecycle.py`). It installs every aelfrice command into uv's tool bin folder (`~/.local/bin` by default) and writes `~/.aelfrice/migrated-to-uv` on success. | off; requires `--migrate-to-uv`, when this machine has no uv-tool install of aelfrice, `~/.aelfrice/migrated-to-uv` doesn't exist, and `uv` is on `PATH` | nothing beyond package requests for aelfrice and its dependencies |
| `aelf gate list` — `gh issue list` and `gh issue view` against the repo aelfrice detects from your git remote (`gate_list.py`) | off; an explicit command, hidden from `--help` | repo identity and label filters; no belief content |
| `aelf upgrade`: an in-process GET to `https://pypi.org/pypi/aelfrice/json` (`lifecycle.py`). With `AELF_NO_UPDATE_CHECK=1`, it reads the cached result instead. It prints the upgrade command and installs nothing. | off; an explicit command | nothing; the command only reads |

Of the three default-on paths, the notifier transmits nothing; the pre-issue guard and background labeling do transmit. An audit is most likely to miss those two, because each reaches the network by running another program rather than through a socket. See the note on the verification grep above.

Four rows are of that kind: the pre-issue guard, background labeling, the uv-tool migration, and `aelf gate list`. Each of them runs a program other than aelfrice, and that program makes the call. The update notifier also starts a process, a detached copy of your Python interpreter, but the GET in that process is aelfrice's own code in `lifecycle.py`, which the in-process grep finds. Those four rows are why the count in this section has been wrong before: the in-process grep can't see a program a path runs. To find every row, run both greps. When you add an outbound path, add its row here, then check which of the two greps would have found that path.

**Confirm at the source:**

```bash
# no aelfrice code imports the model vendor's SDK
grep -rn "import anthropic\|from anthropic" src/aelfrice/

# no aelfrice code reads the API key outside a docstring
grep -rn "ANTHROPIC_API_KEY" src/aelfrice/
```

## No accounts

aelfrice has no sign-in, no API key, and no sync server. Everything lives in one local SQLite file, so to make a backup, copy that file. aelfrice ships no mechanism to sync or distribute the memory contents between users or machines. **v3.0 ships read-only cross-project federation** (#650 / #655 / #688): a project can declare peer DB paths in a local `knowledge_deps.json`, and it then surfaces the `global` and `shared:<name>` beliefs of those peers in full-text search version 5 (FTS5) and breadth-first search (BFS). This operation uses the local filesystem only. It makes no network call, and it sends no telemetry. The local DB is the sole writer for its own rows, and a mutation against a foreign belief ID raises `ForeignBeliefError` at the API surface. See [Sharing, sync, or distributed-write federation in the limitations list](LIMITATIONS.md#sharing-sync-or-distributed-write-federation).

## Per-project isolation

Each project gets its own DB at `<repo>/.git/aelfrice/memory.db`. The beliefs of project A do not leak into project B, because the two projects live in different `.git/` directories. Those beliefs reach project B only if you declare peer DBs explicitly in `knowledge_deps.json`, which is the v3.0 read-only federation described in the "No accounts" section above. The worktrees of one repo share one DB through `--git-common-dir`, by design.

git does not track `.git/`. The brain graph never crosses the git boundary.

Resolution order:

1. `$AELFRICE_DB`, if that variable is set. This value is an override, and aelfrice honors `:memory:`.
2. The store that the nearest `[store]` table in an `.aelfrice.toml` names ([#1796](https://github.com/robotrocketscience/aelfrice/issues/1796)). Use it to keep the folders of one repository apart: each folder with its own table gets its own store. A `git:<name>` store stays under `.git/`. A store at a path inside the work tree doesn't, so add that path to `.gitignore`.
3. `<git-common-dir>/aelfrice/memory.db` inside any git work-tree.
4. `~/.aelfrice/memory.db` outside git. This is the legacy fallback.

## You control all writes

- aelfrice inserts the new beliefs from `onboard` and from the ingest hooks unlocked. Only an explicit `aelf lock` or `/aelf:lock` marks a belief permanent. Nothing locks a belief automatically.
- The lock prior is `(α, β) = (9.0, 0.5)`, which is durable. Passive feedback doesn't move a lock; aelfrice audits the event and holds the posterior ([#1168](https://github.com/robotrocketscience/aelfrice/issues/1168)). `aelf confirm` is an explicit affirmation, and it is exempt from that rule. The same behavior holds at v3.x, because [#814](https://github.com/robotrocketscience/aelfrice/issues/814) removed the v2.x auto-demote. To change a lock, run `aelf unlock`, `aelf delete`, or `aelf demote`.
- `aelf demote` removes a lock immediately. The belief itself remains, and you can also delete that belief through the store API.
- Every Bayesian update writes one `feedback_history` audit row. The explicit signals write that row through `apply_feedback`. The manual sweep of deferred retrieval exposure writes that row through its own atomic update and insert. Automatic retrieval *exposure* is audit-only by default since #1086: it writes a `feedback_history` row for the recurrence record, but it doesn't move the posterior, as [the limitations list](LIMITATIONS.md) describes. You can query the provenance in both cases.

## Inbound prose inspection: `sentiment_from_prose` (v2.0 module, v3.0 hook wire-up, on by default since #1647)

The module with the regex sentiment detector shipped at v2.0, and v3.0 #606 wired it into the prompt hook. Since #1647 it runs by default: aelfrice runs each user prompt that the host hook surfaces through a regex bank of 23 patterns ([`src/aelfrice/sentiment_feedback.py`](../../src/aelfrice/sentiment_feedback.py)), takes the first pattern that matches, and applies at most one pattern per prompt. For that pattern, it writes one `feedback_history` row for each belief retrieved in the previous turn.

**On by default since #1647, for praise only.** A positive match raises the confidence of the previous turn's beliefs. A negative match is recorded in the hook audit but moves nothing unless you set `[feedback] sentiment_negative = true` or `AELFRICE_FEEDBACK_SENTIMENT_NEGATIVE=1`. To turn the whole lane off, set `[feedback] sentiment_from_prose = false` or `AELFRICE_FEEDBACK_SENTIMENT_FROM_PROSE=0`.

This is an *inbound* surface for prose inspection. aelfrice already received the prompt through the host hook to do the retrieval. What is new is the regex matching and the implicit Bayesian updates, not a new data access.

**What aelfrice reads:** every user prompt that the hook receives, capped at 200 characters. A longer prompt skips the detection, on the assumption that the prompt carries task content and not a feedback signal.

**What aelfrice stores:** one `feedback_history` row for each updated belief. Each row records only `(belief_id, valence, source="sentiment_inferred", created_at)`, so the store holds no pattern id, no matched substring, and no prompt text. aelfrice writes three other items to the local hook-audit log `hook_audit.jsonl`: the matched pattern id, the matched substring, and the prompt prefix. The prompt prefix is the first 200 characters. In practice the prefix is the whole prompt, because this lane fires only on prompts of 200 characters or fewer. The log `hook_audit.jsonl` sits beside `memory.db`, and it is on by default. To disable the log, set `AELFRICE_HOOK_AUDIT=0` or `[hook_audit] enabled = false`. That log never leaves the machine.

**What leaves the machine:** nothing. The lane uses the regexes of the standard library, makes no outbound call, and holds the same determinism contract as the rest of the runtime: the same prompt produces the same matches and the same updates.

**`aelf health` surfaces the state.** When the feature is on, `aelf health` prints `sentiment-from-prose feedback: enabled (<N> matches)`. When the feature is off, `aelf health` prints `disabled`. That way you can see the effect of the feature quickly.

To turn the feature off, set `[feedback] sentiment_from_prose = false`. The feedback rows that aelfrice already applied remain in `feedback_history` as audit history. To delete those rows, you need direct access to the store.

## What aelfrice does not control

The cloud LLM that receives your prompt sees everything that aelfrice injects. That property is inherent in the use of a cloud LLM. aelfrice applies these mitigations:

- **A token budget for each query.** The default is 1,500 tokens for the UserPromptSubmit hook and 2,400 tokens for the library retrieval API. The budget trims the query-relevant lanes, so aelfrice never injects the full memory. It doesn't trim your locks: aelfrice injects every locked belief, by design ([#379](https://github.com/robotrocketscience/aelfrice/issues/379)).
  <!-- derived: benchmarks/published_constants.py#hook_token_budget = 1,500 -->
  <!-- derived: benchmarks/published_constants.py#retrieval_token_budget = 2,400 -->
- **No token budget on the SessionStart L0 block, and none to set.** The baseline block that opens each session carries no retrieval token budget. On non-compact starts it retrieves on an empty query, so only your locks reach it, and locks are never trimmed; your lock count is what bounds it ([#1546](https://github.com/robotrocketscience/aelfrice/issues/1546)). After compaction (`source == "compact"`), it also appends `<core>` beliefs capped by `AELFRICE_SESSION_START_CORE_BUDGET` (default 1,500 tokens) and the 9,500-character hook output limit ([#2039](https://github.com/robotrocketscience/aelfrice/issues/2039)). Run `aelf locked` to see what each session opens with.
- **The L0/L1 ordering** surfaces the locks and the matches that are relevant to your query, not a dump of the memory.
- **The per-project isolation** keeps the context of one project out of another project. That context crosses only if you declare peer DBs explicitly in `knowledge_deps.json`.

If a fact must never leave your machine, don't store it.

## Secrets in your prompts

aelfrice has no general secret scanner. A secret you type in plain text is stored as you typed it, and later sessions can retrieve and inject it. For example, `The widget API key is zqk-1234.` becomes a belief.

When aelfrice stores a sentence from a prompt, it keeps inline code and URLs in the sentence. It removes fenced code blocks, and it removes each whole span in these shapes:

- A URL with a query string or an `@` anywhere, such as `https://example.invalid/export?token=zqk-1234` or `https://bot:zqk-1234@example.invalid/widget.tar`.
- Inline code that holds an `=`, a `?` with text right after it, a `:` and later an `@`, or the word `bearer`, such as `` `ZQ_API_KEY=zqk-1234` ``, `` `example.invalid/x?zqk-1234` ``, `` `postgres://bot:zqk-1234@db.invalid/w` ``, or `` `Bearer zqk-1234` ``.
- Inline code with `key`, `token`, `secret`, `password`, `passwd`, `pwd`, `cookie`, `credential`, or a word starting with `auth`, followed by a colon or a value, such as `` `X-Api-Key: zqk-1234` `` or `` `tool --token zqk-1234` ``.
- Inline code or a URL that holds a known credential shape: a key prefix used by a model vendor (`sk-`, `AIza`), a code host (`ghp_`, `gho_`, `ghs_`, `ghr_`, `ghu_`, `github_pat_`, `glpat-`), a cloud access key (`AKIA`, `ASIA`), payments (`sk_live_`, `rk_live_`), a package registry (`npm_`, `pypi-`), or a model hub (`hf_`), a chat token (`xox` and a letter, or a numeric bot id, a colon, and a token), any URL under `hooks.slack.com` or a Discord webhook URL, in any letter case, a JSON Web Token (JWT), or a `BEGIN ... PRIVATE KEY` header in any letter case.
- Inline code or a URL that holds a run of at least 32 letters, digits, or `+=_-` with at least 4.5 bits of entropy per character, which reads as random.
- Inline code right after `=`, `?`, or `&`, such as ``https://example.invalid/x?k=`zqk-1234` ``.
- Any span longer than 256 characters.
- Every span in a sentence longer than 1,024 characters with its spans.

This rule can remove text that isn't a secret, such as `` `a == b` `` or `` `monkey patch` ``. Earlier releases removed every span, so that text is stored as it was before.

This rule is a fixed list of shapes, and it misses a secret in any other shape. aelfrice stores all of these:

- A token in a URL's path, including one ahead of an encoded query or a closing question mark: `https://hooks.example.invalid/services/T0/B0/zqk-1234`, `https://example.invalid/a%3Fk=zqk-1234`, or `https://example.invalid/zqk-1234?`.
- A token in a URL's fragment: `https://example.invalid/cb#access_token=zqk-1234`. Inside inline code, the `=` removes this one, but `` `https://example.invalid/cb#zqk-1234` `` stays.
- A URL outside inline code with an uppercase or non-HTTP scheme, which earlier releases stored too: `HTTPS://bot:zqk-1234@example.invalid/a` or `postgres://bot:zqk-1234@db.invalid/w`.
- Text between double backticks, which reads as two empty spans around plain text, as it did in earlier releases: ``` ``ZQ_KEY=zqk-1234`` ```.
- Inline code with another shape: a `curl -u` command with a user and a password, `` `session zqk-1234` ``, `` `KEY＝zqk-1234` `` with a full-width equals sign, or `` `zqk-1234` `` alone.
- A token with no known prefix that's short or low in entropy, such as a hexadecimal token, which tops out at 4.0 bits per character.
- A known key or a private key header in plain text, outside inline code and URLs, which earlier releases stored too.
- A known key prefix in another letter case, such as `GHP_`, `sk-` right after a letter, `sk-` or `pypi-` with no digit in the key, or a key that holds an underscore where the vendor's keys don't.
- A URL that markdown emphasis builds from a split scheme, query string included, which earlier releases stored too: `**https**://example.invalid/b?token=zqk-1234`. The emphasis pass runs after the URL rule, so the rule never sees it as a URL.

Only a prompt that the default transcript path ingests keeps its spans. A transcript that you ingest with `--source-label` stores each sentence without inline code or URLs, as earlier releases did.

A kept span in a short clause between two stored sentences also goes into the edge between them, so a search for that span returns both sentences. Every shape above stays out of that text too.

Inline code and URLs that aelfrice keeps are part of the belief. You can search for them, retrieval can inject them, and the outbound paths on this page send them with the rest of the belief's content.

The rule covers sentences from your prompts and nothing else. The commit hook stores nothing now. A store from an earlier release can hold beliefs and edges that its commit hook stored from commit messages without the rule, and each such edge keeps about 80 characters of the message as written. The transcript log, `turns.jsonl`, holds each prompt as you typed it, and an edge between two turns of a session keeps the start of the earlier prompt as you typed it.

To remove a stored secret, run `aelf delete <id>`, or `aelf delete --user <id>` for a user lock. The confirmation prompt shows the id, the origin, and the creation date, never the text ([#1946](https://github.com/robotrocketscience/aelfrice/issues/1946)). The delete removes the belief and clears the text of its own ingest log rows, each row once no belief that row derived exists. A cleared row keeps the text's sha256 and the time the text was cleared. A row that also derived a belief that still exists keeps its text. When no remaining belief still contains the text (including as part of a longer belief), the delete also removes copies from neighbor log rows (`derived_from.prior_text`, dropping the deleted edge from `derived_edge_ids`) and from edge `anchor_text`, invalidates the `memory.db.bm25f` search sidecar ([#1984](https://github.com/robotrocketscience/aelfrice/issues/1984)), enables `PRAGMA secure_delete = ON`, rebuilds the FTS5 index, vacuums freed pages, and checkpoints the WAL so no copy stays in the store file bytes ([#1961](https://github.com/robotrocketscience/aelfrice/issues/1961)). On writable open, a one-time pass clears log rows left by deletes made before #1946 and scrubs their copies the same way, while leaving rows whose ids were merged away by #219 content-hash deduplication intact. `aelf retire` keeps the text, so that `aelf restore` can bring the belief back; for a user lock, `aelf retire --user` and `aelf restore --user` do the same in the user store.

A delete changes only the store file (and invalidates its `.bm25f` sidecar) in place. A backup or other copy of the store file made before the delete keeps the text, and so does any terminal or transcript that showed it. These logs keep it too, and a delete doesn't touch them:

- `turns.jsonl` holds each prompt as you typed it.
- `feed.jsonl` holds the first 120 characters of each lock.
- `hook_audit.jsonl` holds each block the hooks injected, in full, so it holds a lock's text from every prompt that injected it.
- `command_outcomes.jsonl` holds the first 500 characters of each typed `/aelf:lock`.

These logs sit next to the repository store that wrote them. For a user lock, they sit next to each repository store that locked or injected it, not in the user store's folder.

Inside the store, a delete keeps the text only when a remaining active or retired belief still holds or contains it (a shared log row that also derived a remaining belief, or text contained in a remaining belief, including as part of a longer belief). When no remaining belief contains the text, no copy stays in `ingest_log`, `edges.anchor_text`, `beliefs_fts_data`, `memory.db.bm25f`, or freed store pages.

To find and remove credential-shaped text across a store and its companion logs without reading the store by eye, run `aelf scrub` (or `aelf scrub --user` for the user lock store) ([#1878](https://github.com/robotrocketscience/aelfrice/issues/1878)):

- **Rotate exposed credentials first.** Removing text from your local store never revokes a leaked key or token at its provider.
- **Fixed shape set:** `known_prefix` (vendor key prefixes and Slack/Discord webhook URLs), `private_key` (`BEGIN ... PRIVATE KEY` headers/blocks), `jwt` (JWT-shaped tokens), `bearer_auth` (`Bearer` and `Authorization:` values), `url_password` (URLs carrying `user:password@`), and `credential_assignment` (plain-text credential assignments and `--token`/`--password` flags, skipping placeholders). High-entropy random-looking tokens (`>= 32` chars, `>= 4.5` bits/char) are opt-in via `--high-entropy`.
- **Dry-run by default:** prints only counts by shape and target/column (`--json` emits the same counts), never any matched value, prefix, or length.
- **Apply (`--apply`):** refuses (`busy_timeout=0`, `BEGIN EXCLUSIVE`) while another process holds the store, requires `--force` when any matched belief has `lock_level=user`, hard-deletes matched beliefs, redacts remaining matches in place across `ingest_log` (stamping `purged_at` so `aelf doctor --replay` stays clean), `edges.anchor_text`, `belief_documents.doc_uri`, `onboard_rejections`, `onboard_sessions`, and companion JSONLs (`transcripts/turns.jsonl`, `transcripts/archive/*.jsonl`, `feed.jsonl`, `hook_audit.jsonl`, `command_outcomes.jsonl`), rebuilds FTS5, unlinks `.bm25f`, and runs `VACUUM` and WAL truncation under `PRAGMA secure_delete = ON`. Creates no backup of its own, and lists any existing backups beside the store so you can inspect or delete them separately.

## Batch ingest of historical sessions

`aelf ingest-transcript --batch ~/.claude/projects/` pulls existing Claude Code session JSONL files into the local belief graph. Those files might contain pasted secrets, customer data, or anything else you typed in chat, and the v1.2 ingest path has no scrubber for personally identifiable information (PII). Review them before you backfill. If older logs predate your secret-handling discipline, use `--since` to scope the run to recent sessions.

## Per-file opt-out: `INEDIBLE` marker (v1.3+)

Every aelfrice ingest path unconditionally skips a file whose basename contains the literal string `INEDIBLE`. The match is case-sensitive, in all capitals, and at any position in the basename. The ingest paths are:

- the filesystem walk and the abstract syntax tree (AST) walk of `aelf onboard`,
- `aelf ingest-transcript`, in the single-file invocation,
- the recursive scan of `aelf ingest-transcript --batch DIR`.

These names match: `INEDIBLE.md`, `INEDIBLE_secrets.txt`, `notes_INEDIBLE.txt`, and `partINEDIBLEpart.py`. These names do not: `inedible.md` and `Inedible.md`. The case sensitivity is intentional: the marker should be unmistakable in a directory listing.

The basenames of the directories count too, on every ingest path. aelfrice excludes a directory named `INEDIBLE/` or `INEDIBLE_drafts/`, together with everything below it. `aelf onboard` prunes such a directory during its filesystem walk and its AST walk. The `aelf ingest-transcript` paths, both single-file and `--batch`, check the basename of the file **and** the names of its ancestor directories through `is_inedible_path` (#958). aelfrice therefore never ingests a transcript JSONL file inside a directory with an INEDIBLE name, whatever the name of the file itself.

The check reads the basename, not the content. When `is_inedible(path)` returns True, aelfrice doesn't open the file, read it, or hash it. That check runs before any classification, tokenization, or noise filter, and before aelfrice reads any file content.

For the mechanism, see [`src/aelfrice/inedible.py`](../../src/aelfrice/inedible.py). This predicate is the only opt-out that aelfrice respects deterministically on every ingest path. To reproduce the result, run `python3 -c "from aelfrice.inedible import is_inedible; print(is_inedible('your/path.md'))"`.

## Reproducible from source

All `onboard` beliefs come from files you already have: your code, your documentation, and your git history. After `rm <resolved-db-path>`, a new run of `aelf onboard .` is deterministic up to the classifier. The state of the world is your codebase, not the memory.

## SQLite only

aelfrice uses no external database, no vector DB, and no cloud storage. It uses write-ahead log (WAL) journaling for crash safety. You can rebuild the onboard-derived beliefs entirely from your source files and your lock list. The beliefs ingested from transcripts and from commits rebuild only from their original session JSONL files and from the git history.

## Reporting

See [the security policy](../../SECURITY.md). aelfrice treats a privacy issue as a security issue.
