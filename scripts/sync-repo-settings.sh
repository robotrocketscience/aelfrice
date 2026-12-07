#!/usr/bin/env bash
#
# sync-repo-settings.sh — apply the canonical GitHub repo settings for aelfrice.
#
# Usage:
#   scripts/sync-repo-settings.sh             # dry-run: print the diff and API calls
#   scripts/sync-repo-settings.sh --dry-run   # the same
#   scripts/sync-repo-settings.sh --apply     # actually write the settings
#
# Idempotent. Re-running with --apply is a no-op when state already matches.
#
# Surface: the About blurb, topics, the four "feature toggles" under
# Settings -> General -> Features (Wiki, Issues, Projects, Discussions), and
# the required status checks in the ruleset that guards main. It does NOT
# touch the ruleset's other rules or its bypass list, secrets, codeowners,
# webhooks, deploy keys, or any irreversible permission. The dry-run needs
# read access only. --apply needs an admin token to write the ruleset.
#
# Desired state is the source of truth — adjust the variables below and re-run.

set -euo pipefail

REPO="${REPO:-robotrocketscience/aelfrice}"

# ---- Desired state ---------------------------------------------------------
DESIRED_DESCRIPTION="Bayesian memory that learns from feedback for LLM agents"
DESIRED_HOMEPAGE="https://pypi.org/project/aelfrice/"
DESIRED_WIKI="false"          # in-repo docs/ is the single source of truth
DESIRED_ISSUES="true"         # primary feedback channel
DESIRED_PROJECTS="false"      # not used; ROADMAP.md is the planning surface
DESIRED_DISCUSSIONS="true"    # Q&A forum for users
# Topics shown on the repo landing page. Order matters for display.
DESIRED_TOPICS=(
  agent-memory ai-agents anthropic bayesian bayesian-inference
  claude-code fts5 llm memory python retrieval
  semantic-memory sqlite
)
# Required status checks on main, in ruleset "Default". Append a name only
# after its throwaway-branch proof. The default id belongs to the default
# REPO, so a REPO override needs its own RULESET_ID.
if [ "$REPO" != "robotrocketscience/aelfrice" ] && [ -z "${RULESET_ID:-}" ]; then
  echo "RULESET_ID must be set when REPO is $REPO" >&2
  exit 2
fi
RULESET_ID="${RULESET_ID:-15575532}"
DESIRED_REQUIRED_CHECKS=(
  secrets-scan pattern-scan history-scan "pytest (3.12)" "pytest (3.13)" "stage0 (3.12)" "stage0 (3.13)" "claims-ledger" test-outcomes
)
# ----------------------------------------------------------------------------

APPLY=0
case "$#:${1:-}" in
  0: | 1:--dry-run) ;;
  1:--apply) APPLY=1 ;;
  *) echo "usage: $0 [--dry-run | --apply], got: $*" >&2; exit 2 ;;
esac
case "$RULESET_ID" in
  *[!0-9]*) echo "RULESET_ID must be a number, got: $RULESET_ID" >&2; exit 2 ;;
esac

bold() { printf '\033[1m%s\033[0m\n' "$1"; }
diff_line() {
  local label="$1" current="$2" desired="$3"
  if [ "$current" = "$desired" ]; then
    printf '  %-22s %s\n' "$label" "$desired"
  else
    printf '  %-22s %s -> %s\n' "$label" "$current" "$desired"
  fi
}

bold "Reading current state for $REPO..."
current=$(gh repo view "$REPO" --json description,homepageUrl,hasWikiEnabled,hasIssuesEnabled,hasProjectsEnabled,hasDiscussionsEnabled,repositoryTopics)

cur_desc=$(jq -r '.description // ""'             <<<"$current")
cur_home=$(jq -r '.homepageUrl // ""'             <<<"$current")
cur_wiki=$(jq -r '.hasWikiEnabled'                <<<"$current")
cur_iss=$(jq -r  '.hasIssuesEnabled'              <<<"$current")
cur_proj=$(jq -r '.hasProjectsEnabled'            <<<"$current")
cur_disc=$(jq -r '.hasDiscussionsEnabled'         <<<"$current")
cur_topics=$(jq -r '.repositoryTopics | map(.name) | sort | join(",")' <<<"$current")
desired_topics=$(printf '%s\n' "${DESIRED_TOPICS[@]}" | sort | paste -sd, -)

bold "\nDesired vs current:"
diff_line "description"  "$cur_desc"  "$DESIRED_DESCRIPTION"
diff_line "homepage"     "$cur_home"  "$DESIRED_HOMEPAGE"
diff_line "wiki"         "$cur_wiki"  "$DESIRED_WIKI"
diff_line "issues"       "$cur_iss"   "$DESIRED_ISSUES"
diff_line "projects"     "$cur_proj"  "$DESIRED_PROJECTS"
diff_line "discussions"  "$cur_disc"  "$DESIRED_DISCUSSIONS"
diff_line "topics"       "$cur_topics" "$desired_topics"

# The rules on main need only read access, so the dry-run reads those.
# Each entry names the ruleset it comes from.
desired_names=$(printf '%s\n' "${DESIRED_REQUIRED_CHECKS[@]}" | jq -Rn '[inputs]')
# want_checks ENTRIES: the desired list as ruleset entries. A name that
# stays keeps its current entry, and with it any integration_id.
want_checks() {
  jq -c --argjson names "$desired_names" \
    '. as $cur | $names | map(. as $n | first(($cur[] | select(.context == $n)), {context: $n}))' <<<"$1"
}
# matches_desired ENTRIES: true when the entries name exactly the desired checks.
matches_desired() {
  jq --argjson names "$desired_names" 'map(.context) | sort == ($names | sort)' <<<"$1"
}
# checks_on_main: the required checks from ruleset RULESET_ID that apply
# to main. GitHub lists only the rules of active rulesets that target the
# branch. --paginate prints one array per page; jq -s joins them.
rules_path="repos/$REPO/rules/branches/main"
checks_on_main() {
  gh api "$rules_path" --paginate | jq -cs --argjson id "$RULESET_ID" \
    '[.[][] | select(.type == "required_status_checks" and .ruleset_id == $id) | .parameters.required_status_checks[]]'
}
cur_checks=$(checks_on_main)
checks_match=$(matches_desired "$cur_checks")
if [ "$cur_checks" = "[]" ]; then
  echo "warning: no required checks from ruleset $RULESET_ID apply to main. It may be" >&2
  echo "  disabled or in evaluate mode, or have no required_status_checks rule." >&2
fi
ruleset_path="repos/$REPO/rulesets/$RULESET_ID"

echo ""
bold "Required status checks on main (ruleset $RULESET_ID):"
jq -rn --argjson cur "$cur_checks" --argjson names "$desired_names" '
  ($cur | map(.context)) as $c
  | ($names[] | (if IN($c[]) then "    " else "  + " end) + .),
    ($c[] | select(IN($names[]) | not) | "  - " + .)'
echo "API calls --apply makes for the required checks, before any other write:"
echo "  gh api $ruleset_path"
if [ "$checks_match" = true ]; then
  echo "  (no PUT while the ruleset's list matches)"
else
  echo "  gh api -X PUT $ruleset_path --input -"
  echo "    body: the GET's name, target, enforcement, conditions, bypass_actors, and rules,"
  echo "    with the required_status_checks rule's list set to:"
  echo "    $(want_checks "$cur_checks")"
  echo "  gh api $ruleset_path"
fi
echo "  gh api $rules_path --paginate"

if [ "$APPLY" -ne 1 ]; then
  bold "\nDry-run only. Re-run with --apply to write."
  exit 0
fi

bold "\nApplying..."

# Required checks first, so a failed write further down never leaves them
# stale. Read the ruleset before any write, so a token that can't write it
# stops the run here. A token without admin rights gets no bypass_actors,
# and a PUT built from that response would drop the bypass list. The
# write decision comes from this read, the one the PUT body is built
# from, not from the rules read above.
checks_rule='[.rules[] | select(.type == "required_status_checks")]'
checks_list="$checks_rule | .[0].parameters.required_status_checks"
ruleset=$(gh api "$ruleset_path")
if ! jq -e '.bypass_actors | type == "array"' >/dev/null <<<"$ruleset"; then
  echo "error: ruleset $RULESET_ID came back without bypass_actors." >&2
  echo "  --apply needs an admin token to write it." >&2
  exit 1
fi
if ! jq -e "$checks_rule | length == 1" >/dev/null <<<"$ruleset"; then
  echo "error: ruleset $RULESET_ID has no required_status_checks rule, or more than one." >&2
  echo "  This script only edits an existing rule; add it in the web UI first." >&2
  exit 1
fi
ruleset_checks=$(jq -c "$checks_list" <<<"$ruleset")

# PUT the ruleset read above with only the check list changed, then read
# it back and compare.
if [ "$(matches_desired "$ruleset_checks")" != true ]; then
  jq --argjson want "$(want_checks "$ruleset_checks")" \
    '{name, target, enforcement, conditions, bypass_actors,
      rules: (.rules | map(if .type == "required_status_checks"
        then .parameters.required_status_checks = $want else . end))}' <<<"$ruleset" \
    | gh api -X PUT "$ruleset_path" --input - >/dev/null
  after=$(gh api "$ruleset_path")
  after_checks=$(jq -c "$checks_list" <<<"$after")
  if [ "$(matches_desired "$after_checks")" != true ] \
    || ! jq -en --argjson a "$ruleset" --argjson b "$after" \
      '($a.bypass_actors | sort) == ($b.bypass_actors | sort)' >/dev/null; then
    echo "error: ruleset $RULESET_ID after the PUT has required checks $after_checks" >&2
    echo "  or a changed bypass_actors. Read it with: gh api $ruleset_path" >&2
    exit 1
  fi
fi

# The list in the ruleset counts only when main enforces it. This script
# never changes the ruleset's enforcement or its target branches.
main_checks=$(checks_on_main)
if [ "$(matches_desired "$main_checks")" != true ]; then
  echo "error: the rules on main carry required checks $main_checks from ruleset $RULESET_ID." >&2
  echo "  Its enforcement is $(jq -r .enforcement <<<"$ruleset") and it targets" >&2
  echo "  $(jq -c .conditions.ref_name.include <<<"$ruleset"); it must be active on main." >&2
  exit 1
fi

# About blurb + homepage + features in one call.
gh repo edit "$REPO" \
  --description "$DESIRED_DESCRIPTION" \
  --homepage "$DESIRED_HOMEPAGE" \
  --enable-wiki="$DESIRED_WIKI" \
  --enable-issues="$DESIRED_ISSUES" \
  --enable-projects="$DESIRED_PROJECTS" \
  --enable-discussions="$DESIRED_DISCUSSIONS" >/dev/null

# Topics: gh repo edit --add-topic doesn't remove unlisted ones, so reset.
# Read the live list, remove what's not in desired, add what's missing.
live_topics_csv=$(gh repo view "$REPO" --json repositoryTopics --jq '.repositoryTopics | map(.name) | join(",")')
to_remove=$(comm -23 <(printf '%s\n' "$live_topics_csv" | tr ',' '\n' | sort -u) <(printf '%s\n' "${DESIRED_TOPICS[@]}" | sort -u))
to_add=$(comm -13 <(printf '%s\n' "$live_topics_csv" | tr ',' '\n' | sort -u) <(printf '%s\n' "${DESIRED_TOPICS[@]}" | sort -u))

if [ -n "$to_remove" ]; then
  while IFS= read -r t; do
    [ -z "$t" ] && continue
    gh repo edit "$REPO" --remove-topic "$t" >/dev/null
  done <<<"$to_remove"
fi
if [ -n "$to_add" ]; then
  while IFS= read -r t; do
    [ -z "$t" ] && continue
    gh repo edit "$REPO" --add-topic "$t" >/dev/null
  done <<<"$to_add"
fi

bold "Done."
echo ""
echo "Things this script does NOT touch (do them in the GitHub web UI):"
echo "  - Social preview image (Settings -> General -> Social preview)."
echo "    Suggested source: a 1280x640 crop of an image in docs/assets/."
echo "  - Pinned issues (repo home -> Customize your pins)."
