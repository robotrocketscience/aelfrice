"""Verify the slash-command markdown files match the CLI surface.

These files ship inside the aelfrice package so `setup.py` (v0.7.0) can
copy them into `~/.claude/commands/aelf/`. The tests check structural
properties — frontmatter, required fields, and that each command's
shell action references the matching CLI subcommand.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

# The CLI's user-facing surface -- must match cli.py's subparsers exactly.
# Lifecycle commands (upgrade/uninstall/statusline) added in v1.0.1.
# `resolve` joins at v1.0.1 alongside the contradiction tie-breaker.
# `status` (alias for health), `regime` (preserved v1.0 classifier),
# and `migrate` (legacy-DB import) join at v1.1.0.
# `rebuild` (context rebuilder MVP) joins at v1.1.0 alpha.
# v1.3 user-facing surface — must match cli.py's non-SUPPRESS subparsers.
# Hidden subparsers (rebuild, statusline, bench, regime, migrate, unsetup,
# health, stats) keep working but ship no slash file.
EXPECTED_COMMANDS = (
    "onboard",
    "search",
    "lock",
    "locked",
    "unlock",
    "promote",
    "status",
    "doctor",
    "setup",
    # Slash command name is `upgrade` (imperative — does the upgrade
    # via Bash orchestration). The CLI verb stays `upgrade-cmd`
    # (advisory: prints the install-aware command line); see
    # HIDDEN_SUBCOMMANDS. The slash file invokes `aelf upgrade-cmd`
    # (no flags — the no-flag form has emitted `run:` on every
    # released CLI; `--check` short-circuited it on ≤2.0.1, see #530),
    # then runs the printed command, then `aelf setup`.
    "upgrade",
    "uninstall",
    "rebuild",
    "tail",
    # v2.0 / Track B (#389) — graph-walk surfaces.
    "reason",
    "wonder",
    # v2.0 (#441) — explicit affirmation, sibling of unlock.
    "confirm",
    # v2.0 (#440) — hard-delete escape hatch with confirmation prompt.
    # Registered here so test_no_extra_files_in_slash_commands_dir and
    # test_slash_commands_match_visible_cli_subcommands both enforce the
    # slash file exists and matches the CLI surface.
    "delete",
    # v4.0 (#1081) — reversible soft-delete curation pair. `retire` sets
    # valid_to (belief drops out of retrieval/search, evidence trail
    # preserved); `restore` clears it. The low-friction curation verbs the
    # introspection tool points users at.
    "retire",
    "restore",
    # v4.0 (#1081) — read-only honest-signal introspection view. Groups
    # active beliefs by session/project and surfaces posterior μ, recurrence,
    # grounding, floated-vs-decided status, and stranded-capture noise
    # together. Curation stays in retire/lock/resolve.
    "introspect",
    # v2.0 (#439) — load-bearing belief lens (locked ∪ corroborated ∪ high-posterior).
    "core",
    # v2.0 (#365 R4) — operator-facing relevance-calibration harness
    # (P@K / ROC-AUC / Spearman ρ).
    "eval",
    # v3.1 (#629) — query-anchored DOT/JSON viewer. Sibling to
    # `aelf reason` (walks the same BFS surface, different output).
    # Shipped visible so the disclaimer in the v3.1 Obsidian vault
    # export (#630, sibling) can point users at `aelf graph` as the
    # graph-view escape hatch.
    "graph",
    # v3.x (#856) — session-scoped retrieval exclusion list. Lets the
    # user tell the memory hook to stop re-injecting beliefs that
    # match a substring for the rest of the active session.
    "scope-out",
    # v3.5 (#933) — surface beliefs by age + retrieval recency.
    # Deterministic threshold-based listing over existing
    # created_at + last_retrieved_at; no decay model.
    "stale",
    # v3.5 (#931) — read the per-project belief-write event log.
    # Writer is aelfrice.feed_log; 5 write paths emit one JSONL row
    # each on lock/onboard/wonder-promote/feedback events.
    "feed",
    # v3.5 (#936) — weekly belief-review checkpoint. Generates a
    # checkbox file of the oldest-unconfirmed beliefs and applies
    # verdicts (keep/remove/lock) from it.
    "review",
    # (#935) — cross-store dedup audit between locked aelfrice beliefs and
    # the claude-memory MEMORY.md index. Pure read-only report.
    "audit-claude-memory",
    # (#937) — read-only L1 (non-user-locked) belief listing. Complement
    # of `locked`; shows agent-inferred / ingested / wonder-generated
    # beliefs sorted by alpha descending.
    "speculative",
    # v4 (#1126) — keyword-triggered belief categories. Group beliefs
    # (repo-rules / git-workflow / prose-and-docs / …) and bind each to an
    # activation trigger; the default-off UserPromptSubmit lane surfaces a
    # fired category's members. Nested actions (init/add/list/show/
    # set-trigger/assign/unassign/delete) live under the visible verb.
    "category",
    # (#1553) — read one belief back by id. Every injected `<belief>`
    # element carries an id and nothing turned that id into the belief's
    # full text: `search` is FTS5 over content, `graph` returns
    # neighbours, and `locked` / `core` / `speculative` are tier
    # listings. Visible per the operator's ruling — a workflow verb, not
    # a diagnostic. Distinct from the nested `category show`.
    "show",
)


def _slash_dir() -> Path:
    """Locate src/aelfrice/slash_commands without importing aelfrice."""
    import aelfrice
    return Path(aelfrice.__file__).parent / "slash_commands"


@pytest.mark.parametrize("cmd", EXPECTED_COMMANDS)
def test_slash_command_file_exists(cmd: str) -> None:
    path = _slash_dir() / f"{cmd}.md"
    assert path.exists(), f"missing slash command: {path}"


@pytest.mark.parametrize("cmd", EXPECTED_COMMANDS)
def test_slash_command_file_nonempty(cmd: str) -> None:
    path = _slash_dir() / f"{cmd}.md"
    assert path.stat().st_size > 0


@pytest.mark.parametrize("cmd", EXPECTED_COMMANDS)
def test_slash_command_has_frontmatter(cmd: str) -> None:
    text = (_slash_dir() / f"{cmd}.md").read_text()
    assert text.startswith("---\n"), f"{cmd}.md missing opening frontmatter delimiter"
    assert "\n---\n" in text[4:], f"{cmd}.md missing closing frontmatter delimiter"


@pytest.mark.parametrize("cmd", EXPECTED_COMMANDS)
def test_slash_command_name_matches_filename(cmd: str) -> None:
    text = (_slash_dir() / f"{cmd}.md").read_text()
    m = re.search(r"^name:\s*(\S+)", text, re.MULTILINE)
    assert m is not None, f"{cmd}.md missing name: line"
    assert m.group(1) == f"aelf:{cmd}", f"{cmd}.md name mismatch: {m.group(1)}"


@pytest.mark.parametrize("cmd", EXPECTED_COMMANDS)
def test_slash_command_has_description(cmd: str) -> None:
    text = (_slash_dir() / f"{cmd}.md").read_text()
    m = re.search(r"^description:\s*(.+)$", text, re.MULTILINE)
    assert m is not None, f"{cmd}.md missing description: line"
    assert len(m.group(1).strip()) >= 20, f"{cmd}.md description too short"


# Slash files that invoke a *different* CLI verb than their name (or
# orchestrate multiple CLI calls) are exempt from the strict
# slash-name == cli-verb check. Each entry must justify why.
_INVOKE_EXEMPT: dict[str, str] = {
    # Imperative orchestrator: calls `aelf upgrade-cmd` (no flags), runs
    # the printed install-aware upgrade command via Bash (separate
    # process, no mid-process replacement), then `aelf setup` to
    # refresh slash-command bundle, then `aelf upgrade-cmd` to clear
    # the stale update-banner cache. No single `aelf upgrade`.
    "upgrade": "imperative orchestrator over upgrade-cmd + setup",
}


@pytest.mark.parametrize("cmd", EXPECTED_COMMANDS)
def test_slash_command_invokes_matching_cli(cmd: str) -> None:
    if cmd in _INVOKE_EXEMPT:
        pytest.skip(f"{cmd} is exempt: {_INVOKE_EXEMPT[cmd]}")
    text = (_slash_dir() / f"{cmd}.md").read_text()
    assert f"aelf {cmd}" in text, f"{cmd}.md does not invoke `aelf {cmd}`"


#: `uv run aelf`, spelled any way a command could spell it: flags on either
#: side of `run`, `uv tool run`, `uvx`, and `-m aelfrice`. `[^`]` crosses a
#: line break so a wrapped invocation can't escape, and stops at the end of
#: an inline code span so prose near a separate command doesn't match.
_UV_WRAPPED_AELF = re.compile(r"\buv(?:x\b|\b[^`]*?\brun\b)[^`]*?\baelf(?:rice)?\b")

#: upgrade.md names the wrapper as something an agent must not substitute
#: for the printed upgrade command. That sentence warns; it doesn't call.
_UPGRADE_WARNING = "Do not substitute\n`uv run aelf upgrade` or"


def _uv_wrapped_calls(filename: str, text: str) -> list[str]:
    """Every `uv run aelf` form in one slash file, past the upgrade warning."""
    if filename == "upgrade.md":
        assert text.count(_UPGRADE_WARNING) == 1, (
            "upgrade.md's warning changed; re-read this guard's exemption"
        )
        text = text.replace(_UPGRADE_WARNING, "")
    return [m.group(0) for m in _UV_WRAPPED_AELF.finditer(text)]


def test_no_bundled_slash_command_calls_aelf_through_uv_run() -> None:
    """#1857: `uv run` writes to, and can fail on, the user's project.

    Under a `pyproject.toml` it creates `.venv` and `uv.lock`, and stops
    at uv's resolver error when the project can't resolve. A read-only uv
    cache stops it too, and a different aelfrice in the project's
    environment shadows the `uv tool` install.
    """
    files = sorted(_slash_dir().glob("*.md"))
    assert len(files) == len(EXPECTED_COMMANDS), (
        "the guard must scan the whole bundle, or the assertion below is vacuous"
    )
    offenders = {
        p.name: hits
        for p in files
        if (hits := _uv_wrapped_calls(p.name, p.read_text(encoding="utf-8")))
    }
    assert offenders == {}, f"slash commands call aelf through uv: {offenders}"


@pytest.mark.parametrize(
    "line",
    [
        "Run: `uv run aelf status`",
        "  uv run aelf wonder \"$ARGUMENTS\"",
        "`uv run --quiet aelf status`",
        "`uv run --with foo aelf status`",
        "`uv run --quiet --with \"aelfrice[archive]\" aelf status`",
        "`uv run --project \"$CLAUDE_PROJECT_DIR\" aelf status`",
        "`uv run --directory \"$CLAUDE_PROJECT_DIR\" aelf status`",
        "`uv run -m aelfrice.cli status`",
        "`uv run python -m aelfrice.cli status`",
        "`uv --quiet run aelf status`",
        "`uv --project . run aelf status`",
        "`uv --quiet run -m aelfrice.cli status`",
        "`uv --no-config run --project \"$CLAUDE_PROJECT_DIR\" aelf status`",
        "`uv --quiet run --directory \"$CLAUDE_PROJECT_DIR\" aelf status`",
        "`uv tool run aelf status`",
        "`uv tool run --from aelfrice aelf status`",
        "`uv --quiet tool run --from \"aelfrice[archive]\" --python 3.12 aelf status`",
        "`uvx aelf status`",
        "`uvx --from aelfrice aelf status`",
        "`uv run\naelf status`",
        "`uv --quiet run\naelf status`",
        "`uv --quiet\nrun aelf status`",
        "`uv\nrun aelf status`",
    ],
)
def test_uv_run_guard_catches_a_wrapped_call(line: str) -> None:
    assert _uv_wrapped_calls("search.md", line), line


@pytest.mark.parametrize(
    "line",
    [
        "Run: `aelf status`",
        "`uv tool install aelfrice`",
        "`uv tool upgrade aelfrice`",
        "- `uv tool upgrade aelfrice` (uv-managed install)\n`aelf setup`",
        "(installed via uv tool, use uv to upgrade) `aelf upgrade-cmd`",
        "Don't `uv run` this. Run `aelf status`.",
    ],
)
def test_uv_run_guard_passes_a_direct_call(line: str) -> None:
    assert _uv_wrapped_calls("search.md", line) == [], line


def test_uv_run_guard_exempts_only_the_upgrade_warning() -> None:
    assert _uv_wrapped_calls("search.md", _UPGRADE_WARNING), (
        "the exemption must not apply outside upgrade.md"
    )
    assert not _uv_wrapped_calls("upgrade.md", _UPGRADE_WARNING)
    assert _uv_wrapped_calls(
        "upgrade.md", f"{_UPGRADE_WARNING}\nRun `uv run aelf setup`."
    ), "a real call in upgrade.md must not hide behind the warning"


def test_no_extra_files_in_slash_commands_dir() -> None:
    """Catches typos like `loocked.md` and accidental .md.bak files."""
    files = sorted(p.name for p in _slash_dir().iterdir() if p.is_file())
    expected = sorted(f"{c}.md" for c in EXPECTED_COMMANDS)
    assert files == expected


def test_upgrade_slash_uses_no_flag_upgrade_cmd() -> None:
    """`/aelf:upgrade` step 1 must use the no-flag form of `aelf
    upgrade-cmd`, not `--check`.

    Issue #530 / lesson from #522: pre-#522 CLIs (≤2.0.1) short-circuit
    the `run:` line under `--check`. The slash file ships *with* the
    CLI, so a v2.0.1 user's installed slash uses whatever form the v2.0.1
    bundle had — and v2.0.1 shipped the slash that called `--check` and
    the CLI that suppressed `run:` under `--check` together. To prevent
    a recurrence (and to keep the slash robust against any future
    flag-gated regression), step 1 must use the form that has emitted
    `run:` on every released CLI: `aelf upgrade-cmd` with no flags.
    """
    text = (_slash_dir() / "upgrade.md").read_text()
    assert "aelf upgrade-cmd --check" not in text, (
        "/aelf:upgrade must not depend on `--check` for the `run:` line "
        "(see #530); use the no-flag form instead."
    )
    assert "aelf upgrade-cmd" in text, (
        "/aelf:upgrade step 1 must invoke `aelf upgrade-cmd`."
    )


def test_upgrade_slash_keeps_step_2_imperative() -> None:
    """`/aelf:upgrade` must keep step 2 as a hard execution step.

    Issue #611: agents were stopping after step 1 — printing the
    detection output and never running the `run:` command. The slash
    body's job is to keep step 2 explicit enough that an agent reading
    it cannot reasonably stop early. Lock in two markers:

    - the word `verbatim` appears in step 2 (signals "don't substitute
      a guess of what to run").
    - the body anticipates the parenthetical advisory by name (the
      `installed via uv tool` form, post-#730) and tells the agent it
      is not a substitute for executing the `run:` line.

    If a future edit softens either, this test fires. The point of the
    test is to keep the imperative load-bearing under copy edits.
    """
    text = (_slash_dir() / "upgrade.md").read_text()
    assert "verbatim" in text, (
        "/aelf:upgrade step 2 must instruct the agent to run the `run:` "
        "command verbatim (see #611 — guess-substitution failure mode)."
    )
    assert "installed via uv tool" in text, (
        "/aelf:upgrade must call out the parenthetical advisory by name "
        "so the agent does not treat it as a substitute for step 2 "
        "(see #611 — stop-after-step-1 failure mode; #730 collapses the "
        "advisory wording to uv-tool only)."
    )


# Subparsers intentionally shipped without a slash-command file (most,
# but not all, are also hidden from --help). Aliases live one
# minor and are deleted at v1.4 (`health`, `stats`); the rest stay
# callable indefinitely as scripting / hook entry points.
HIDDEN_SUBCOMMANDS = frozenset({
    "statusline", "bench", "regime", "migrate", "unsetup",
    # #1081 context-loss guard — best-effort source-turn recovery lens.
    # Hidden: a diagnostic/recovery surface, not a workflow verb.
    "context",
    # `spine` is the #1064 temporal-spine backfill (one-shot migration
    # utility; the default-ON flip release invokes it). No slash
    # command — it's a migration surface, not a workflow verb.
    "spine",
    "health", "stats", "project-warm", "session-delta",
    "demote", "validate", "resolve", "feedback", "ingest-transcript",
    "sweep-feedback",
    # v2.1 (#475) — operator-side gate aggregator. CLI ships hidden;
    # slash command shape (`/aelf:gate-list` vs `/aelf:gate`) is a
    # separate ship.
    "gate",
    # `upgrade-cmd` is the advisory CLI verb (prints the
    # install-aware upgrade command). The imperative slash command
    # `/aelf:upgrade` calls it. CLI verb has no slash file of its own.
    "upgrade-cmd",
    # `scan-derivation` is a discretion-gate CLI (#681): N-gram Jaccard
    # similarity against a reference document, intended for git
    # pre-commit / pre-push hook wiring. No slash command — it's a
    # reviewer/automation surface, not a workflow verb.
    "scan-derivation",
    # `clamp-ghosts` is a one-shot maintenance CLI for pre-migration
    # ghost-α rows (α inflated by a removed code path; no audit trail).
    # No slash command — it's an operator-only cleanup, not a workflow
    # verb. See aelfrice/clamp_ghosts.py.
    "clamp-ghosts",
    # `export-canvas` is the JSON Canvas 1.0 exporter probe for the
    # Obsidian-mapping research (#763). No slash command — it's a
    # research artifact emitter, not a workflow verb. May graduate
    # to EXPECTED_COMMANDS if/when the vault-exporter sibling lands.
    "export-canvas",
    # `export-obsidian` is the Obsidian vault exporter (#630) — the
    # vault-exporter sibling referenced in the export-canvas note. Kept
    # hidden in v1 to match export-canvas; graduation to a slash command
    # is a separate ship once the surface settles. Disclaimers (perf +
    # edge-type) live in --help and the end-of-run NOTE lines so users
    # see them either way.
    "export-obsidian",
    # `label` is the interactive corpus-row labelling driver (#859,
    # enabler for #819). No slash command — it's a dev/operator
    # tooling surface for building bench-gate corpora, not a workflow
    # verb.
    "label",
    # `cadence-score` (#875) reports the cadence shadow-evaluation
    # agreement matrix + per-policy fire-rate over the on-disk
    # shadow log. Hidden — research / R&D tooling for the #749
    # campaign, not a daily workflow verb. May graduate to a slash
    # command if the surface stabilises.
    "cadence-score",
    # `reconcile-claude-memory` (#1089) manually runs the one-shot
    # claude-memory full-set reconcile sweep (normally fired once per
    # project at `aelf setup`). Hidden — a migration/maintenance surface
    # (sibling of `spine`), not a daily workflow verb.
    "reconcile-claude-memory",
    # `core-gate` (#1638) accepts the host model's labels for a core
    # admission gate batch. Hidden — a handshake entry point that the
    # batch instructions name, not a workflow verb.
    "core-gate",
    # `store split` (#1796) copies file-sourced beliefs into the stores
    # that `[store]` markers select. Hidden: a one-shot migration
    # surface, like `migrate`, not a workflow verb.
    "store",
    # `backfill` (#2031, IB-07) relabels random batches of unlocked
    # beliefs with second-label verification. Hidden: a maintenance and
    # relabeling surface, like `core-gate` and `spine`, not a daily verb.
    "backfill",
    # `scrub` (#1878) audits and redacts/purges credential-shaped text
    # from the SQLite store and companion logs. Hidden: a store-hygiene
    # maintenance CLI command, like `migrate`/`store`/`backfill`, not a
    # daily slash-command verb.
    "scrub",
})


def test_slash_commands_match_visible_cli_subcommands() -> None:
    """The CLI's full subparser set must equal EXPECTED ∪ HIDDEN, and the
    slash directory must equal EXPECTED. Catches drift in either
    direction."""
    from aelfrice.cli import build_parser
    parser = build_parser()
    sub_actions = [a for a in parser._subparsers._actions  # type: ignore[union-attr]
                    if a.__class__.__name__ == "_SubParsersAction"]
    assert sub_actions, "cli has no subparsers"
    cli_names = set(sub_actions[0].choices.keys())  # type: ignore[attr-defined]
    expected_total = set(EXPECTED_COMMANDS) | HIDDEN_SUBCOMMANDS
    assert cli_names == expected_total, (
        f"cli subcommands {sorted(cli_names)} != "
        f"EXPECTED ∪ HIDDEN {sorted(expected_total)}"
    )


def test_onboard_slash_command_offers_all_five_belief_types() -> None:
    """Core #3: onboard.md lists all 5 BELIEF_TYPES including speculative."""
    from aelfrice.models import BELIEF_TYPES

    text = (_slash_dir() / "onboard.md").read_text(encoding="utf-8")
    assert "one of the five" in text
    assert "one of the four" not in text
    for btype in sorted(BELIEF_TYPES):
        assert f'"{btype}"' in text, f"onboard.md missing belief_type {btype!r}"
