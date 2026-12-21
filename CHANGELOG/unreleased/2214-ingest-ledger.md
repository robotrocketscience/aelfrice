### Fixed

- **Filter conversational transcript noise, fix hook-XML and code-fence ordering, and guard ID-less seen-belief resets ([#2214](https://github.com/robotrocketscience/aelfrice/issues/2214)).** Drop short conversational status questions, session-navigation remarks, and bare turn-control imperatives from transcript ingest while preserving durable project rules, directives, and architectural facts. Evaluate acknowledgment noise before joining a bare correction lead (`Nope.`, `No.`) onto the following sentence so adjacent acknowledgments such as `Nope.\nSounds good.` produce no belief while `Nope.\nRelease signoff requires written approval.` still stores a correction. Strip closed hook-injected XML blocks that open outside paired Markdown code fences before code-fence removal so an unmatched fence inside `<belief>...</belief>` cannot swallow subsequent user prose while paired fenced XML examples stay ignored. Ignore missing or blank `session_id` values on `SessionStart`, `PreCompact`, and `PostCompact` seen-belief resets instead of wiping other active sessions' seen sets; global clearing now requires `reset_seen_beliefs(clear_all=True)`.

  - On by default: yes.
  - Reached from the hook path: yes (transcript ingest, `SessionStart`, `PreCompact`, and `PostCompact` hooks).
  - Measured on: `tests/test_ingest_ledger_2214.py` and existing ingest, extraction, noise-filter, and seen-belief test suites.
  - Precision: deterministic regex, linear-time XML/fence scanning, and session-scoped ledger guards (not a classifier).
