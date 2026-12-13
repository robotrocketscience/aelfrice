#!/usr/bin/env bash
# Run the code-quality gates on src/: language usage, security, complexity,
# and dependency advisories. Each tool is pinned to one version and runs
# through uvx, so a run gives the same findings on any machine.
#
# Usage: scripts/check_quality.sh [OPTIONS] CHECK
#   CHECK is one of:
#     lint        ruff language-usage rules.
#     security    ruff S rules, plus each `# noqa:` for an S code that
#                 gives no reason.
#     complexity  ruff C901 and the function-size rules, ruff PLR1702 (a
#                 preview rule, run alone), complexipy cognitive
#                 complexity, plus each `# noqa:` for those codes that
#                 gives no reason.
#     deps        pip-audit on the locked dependencies, skipping the
#                 advisory ids in the ignore file.
#     all         lint, security, complexity, and deps in turn.
#     counts      the lint, security, and complexity findings as JSON on
#                 stdout, by check, rule, and module, for the burn-down.
#   OPTIONS:
#     --dry-run           print the commands CHECK runs, and run none.
#     --out DIR           also write each tool's full output, and the
#                         findings of each check, to files in DIR.
#     --module PATH       check one file instead of src/ (lint, security,
#                         and complexity only).
#     --ignore-file PATH  read advisory ids from PATH instead of
#                         .github/pip-audit-ignore.txt.
#
# Each check prints one summary line, `<check>: pass` or
# `<check>: fail, N findings`, then at most 20 of its findings.
#
# A `# noqa:` comment counts as a fix only when text that is not a rule
# code follows the codes, as in `# noqa: S603 the argv is a fixed list`.
# A blanket `# noqa` or `# ruff: noqa`, which names no code, never does.
# Each id in the ignore file needs a `# #N: reason` line directly above
# it, where N is the open issue that tracks the advisory.
#
# Exit status: 0 no findings, 1 at least one finding, 2 a usage error, a
# bad ignore file, or a tool that did not run.
set -euo pipefail

RUFF=(uvx ruff@0.17.6 check --config pyproject.toml --output-format concise --quiet)
COMPLEXIPY=(uvx complexipy@8.3.0)
PIP_AUDIT=(uvx pip-audit@2.10.1)
LINT_SELECT=E4,E7,E9,F,B,UP,SIM,C4,PERF,RUF
# RUF001-RUF003: the scoring code writes Greek letters and math signs in
# docstrings and comments on purpose. RUF100: the `# noqa` comments for
# rules outside the gates record deliberate lazy imports and broad
# excepts, and `--fix` would delete them. The security gate ignores S101:
# asserts are kept for assertion density, and the package never runs
# under `python -O`.
LINT_IGNORE=RUF001,RUF002,RUF003,RUF100
SIZE_SELECT=C901,PLR0911,PLR0913,PLR0915
COGNITIVE_LIMIT=50
SECURITY_NOQA='S[0-9]+'
COMPLEXITY_NOQA="${SIZE_SELECT//,/|}|PLR1702|complexipy"
SHOWN=20

usage() {
    sed -n '/^# Usage:/,/^# Exit status/p' "$0" | sed '$d; s/^# \{0,1\}//' >&2
    exit 2
}

dry_run=0
out_dir=""
module=""
ignore_file=""
check=""
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) dry_run=1; shift ;;
        --out) [ $# -ge 2 ] || usage; out_dir="$2"; shift 2 ;;
        --module) [ $# -ge 2 ] || usage; module="$2"; shift 2 ;;
        --ignore-file) [ $# -ge 2 ] || usage; ignore_file="$2"; shift 2 ;;
        -*) usage ;;
        *) [ -z "$check" ] || usage; check="$1"; shift ;;
    esac
done
case "$check" in
    lint|security|complexity|deps|all|counts) ;;
    *) usage ;;
esac

# Paths given on the command line are read from the caller's directory;
# every tool then runs from the repository root.
absolute() {
    case "$1" in
        /*) printf '%s\n' "$1" ;;
        *) printf '%s/%s\n' "$PWD" "$1" ;;
    esac
}
target=src
if [ -n "$module" ]; then
    [ -f "$module" ] || { echo "check_quality: --module $module is not a file" >&2; exit 2; }
    target=$(absolute "$module")
fi
[ -z "$ignore_file" ] || ignore_file=$(absolute "$ignore_file")
if [ -n "$out_dir" ]; then
    out_dir=$(absolute "$out_dir")
    mkdir -p "$out_dir"
fi
cd "$(dirname "$0")/.."
[ -n "$ignore_file" ] || ignore_file=.github/pip-audit-ignore.txt

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# Normalized findings, one per line, tab-separated: rule, path, place
# (line:col, a function name, or empty), message.
normalize_ruff() {
    awk 'match($0, /^[^:]+:[0-9]+:[0-9]+: /) {
        split(substr($0, 1, RLENGTH - 2), p, ":")
        rest = substr($0, RLENGTH + 1)
        rule = rest; sub(/ .*/, "", rule); sub(/:$/, "", rule)
        # Under --preview, ruff 0.17.6 prints PLR1702 by its name.
        if (rule == "too-many-nested-blocks") rule = "PLR1702"
        msg = rest; sub(/^[^ ]+ ?/, "", msg)
        printf "%s\t%s\t%s:%s\t%s\n", rule, p[1], p[2], p[3], msg
        next
    }
    NF { printf "unparsed\t-\t\t%s\n", $0 }'
}

normalize_complexipy() {
    awk -v limit="$COGNITIVE_LIMIT" 'NF == 3 && $3 ~ /^[0-9]+$/ {
        printf "complexipy\t%s\t%s\tcognitive complexity %s > %s\n", $1, $2, $3, limit
        next
    }
    NF { printf "unparsed\t-\t\t%s\n", $0 }'
}

# pip-audit's columns table: a `Name Version ID Fix Versions` header, a
# dashed rule, then one row per advisory until a blank line. pip-audit
# 2.10.1 can print the same row twice; each counts once.
normalize_pip_audit() {
    awk '/^Name +Version +ID/ { head = 1; next }
    head && /^-+ / { rows = 1; head = 0; next }
    rows && !NF { rows = 0; next }
    rows && !seen[$0]++ { printf "%s\t%s==%s\t\tfix %s\n", $3, $1, $2, ($4 == "" ? "none" : $4) }'
}

normalize_grep() {
    awk '{
        split($0, p, ":")
        printf "bare-noqa\t%s\t%s\tnoqa comment gives no reason\n", p[1], p[2]
    }'
}

# show CMD...: print CMD one line, single-quoting each word a shell would split.
show() {
    local word line=""
    for word in "$@"; do
        case "$word" in
            *[!A-Za-z0-9_./=@,:+-]*) word="'${word//\'/\'\\\'\'}'" ;;
        esac
        line="$line${line:+ }$word"
    done
    printf '%s\n' "$line"
}

# run_tool NAME NORMALIZER CMD...: run CMD, append its normalized findings
# to $findings. A tool that exits 0 or 1 ran; 1 with no finding parsed, or
# any other status, means it did not, and the check cannot be trusted.
# NORMALIZER `-` marks a step with no findings, so any non-zero exit fails it.
run_tool() {
    local name=$1 normalizer=$2
    shift 2
    if [ "$dry_run" = 1 ]; then
        show "$@"
        return 0
    fi
    local rc=0 before after
    "$@" >"$tmp/$name.out" 2>"$tmp/$name.err" || rc=$?
    if [ -n "$out_dir" ]; then
        cp "$tmp/$name.out" "$out_dir/$name.out"
        cp "$tmp/$name.err" "$out_dir/$name.err"
    fi
    before=$(wc -l <"$findings")
    if [ "$normalizer" != - ]; then
        "$normalizer" <"$tmp/$name.out" >>"$findings"
    fi
    after=$(wc -l <"$findings")
    if [ "$rc" -gt 1 ] || { [ "$rc" = 1 ] && [ "$before" = "$after" ]; }; then
        echo "$current: error, $name exited $rc" >&2
        tail -n 5 "$tmp/$name.err" >&2
        return 2
    fi
}

# bare_noqa CODES: each line or file `noqa` comment in $target, in any
# case, that names a code matching CODES and has nothing after its codes,
# and each blanket `noqa` comment, which names no code and silences all.
bare_noqa() {
    local code='([A-Za-z]+[0-9]+|complexipy)'
    local lead='#[[:space:]]*(ruff:[[:space:]]*)?noqa'
    local listed="${lead}[[:space:]]*:[[:space:]]*(${code}[[:space:],]+)*($1)([[:space:],]+${code})*[[:space:],]*\$"
    local blanket="${lead}[[:space:]]*(\$|[^:[:space:]])"
    local cmd=(grep -rniHE -e "$listed" -e "$blanket")
    # --include filters named files too, so it applies only to a directory.
    [ ! -d "$target" ] || cmd+=(--include='*.py')
    cmd+=("$target")
    if [ "$dry_run" = 1 ]; then
        show "${cmd[@]}"
        return 0
    fi
    local rc=0
    "${cmd[@]}" >"$tmp/$current.noqa.out" 2>"$tmp/$current.noqa.err" || rc=$?
    if [ "$rc" -gt 1 ]; then
        echo "$current: error, grep exited $rc" >&2
        return 2
    fi
    [ -z "$out_dir" ] || cp "$tmp/$current.noqa.out" "$out_dir/$current.noqa.out"
    normalize_grep <"$tmp/$current.noqa.out" >>"$findings"
}

collect_lint() {
    run_tool lint.ruff normalize_ruff "${RUFF[@]}" --select "$LINT_SELECT" --ignore "$LINT_IGNORE" "$target"
}

collect_security() {
    run_tool security.ruff normalize_ruff "${RUFF[@]}" --select S --ignore S101 "$target" &&
        bare_noqa "$SECURITY_NOQA"
}

collect_complexity() {
    run_tool complexity.ruff normalize_ruff "${RUFF[@]}" --select "$SIZE_SELECT" "$target" &&
        run_tool complexity.ruff-preview normalize_ruff "${RUFF[@]}" --preview --select PLR1702 "$target" &&
        run_tool complexity.complexipy normalize_complexipy "${COMPLEXIPY[@]}" "$target" \
            --max-complexity-allowed "$COGNITIVE_LIMIT" --failed --plain --color no &&
        bare_noqa "$COMPLEXITY_NOQA"
}

# The ignore file: blank lines and `#` comments, and one advisory id per
# line, each directly below a `# #N: reason` line.
ignore_args=()
read_ignore_file() {
    if [ ! -f "$ignore_file" ]; then
        echo "deps: error, ignore file $ignore_file is missing" >&2
        return 2
    fi
    local line entry prev="" n=0
    while IFS= read -r line || [ -n "$line" ]; do
        n=$((n + 1))
        entry=${line#"${line%%[![:space:]]*}"}
        entry=${entry%"${entry##*[![:space:]]}"}
        case "$entry" in
            '' | '#'*) ;;
            *)
                if ! [[ $entry =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
                    echo "deps: error, ignore file line $n is not one advisory id" >&2
                    return 2
                fi
                if ! [[ $prev =~ ^#[[:space:]]+#[0-9]+:[[:space:]]*[^[:space:]] ]]; then
                    echo "deps: error, ignore file line $n has no '# #N: reason' line above it" >&2
                    return 2
                fi
                ignore_args+=(--ignore-vuln "$entry")
                ;;
        esac
        prev=$entry
    done <"$ignore_file"
}

collect_deps() {
    read_ignore_file || return 2
    local req="$tmp/requirements.txt"
    run_tool deps.export - uv export --frozen --no-hashes --all-extras --no-emit-project \
        --quiet --output-file "$req" &&
        run_tool deps.pip-audit normalize_pip_audit "${PIP_AUDIT[@]}" --no-deps --disable-pip \
            -r "$req" ${ignore_args[@]+"${ignore_args[@]}"}
}

# collect CHECK: fill $tmp/CHECK.tsv with that check's findings.
collect() {
    current=$1
    findings="$tmp/$1.tsv"
    : >"$findings"
    "collect_$1" || return 2
    [ "$dry_run" = 1 ] || [ -z "$out_dir" ] || cp "$findings" "$out_dir/$1.findings.tsv"
}

report() {
    local n
    [ "$dry_run" = 1 ] && return 0
    n=$(wc -l <"$findings" | tr -d ' ')
    if [ "$n" = 0 ]; then
        echo "$current: pass"
        return 0
    fi
    echo "$current: fail, $n findings"
    head -n "$SHOWN" "$findings" | awk -F'\t' '{
        place = ($3 == "" ? "" : ":" $3)
        printf "  %s%s: %s %s\n", $2, place, $1, $4
    }'
    [ "$n" -le "$SHOWN" ] || echo "  ... and $((n - SHOWN)) more"
    return 1
}

run_check() {
    collect "$1" || return 2
    report
}

# counts: per check, the total, the count per rule, and the count per rule
# in each module, with keys sorted so two runs print the same bytes.
counts() {
    local c sep=""
    for c in lint security complexity; do
        collect "$c" || return 2
    done
    [ "$dry_run" = 0 ] || return 0
    printf '{\n'
    for c in lint security complexity; do
        printf '%s  "%s": {\n' "$sep" "$c"
        printf '    "total": %d,\n' "$(wc -l <"$tmp/$c.tsv")"
        printf '    "rules": {'
        cut -f1 "$tmp/$c.tsv" | LC_ALL=C sort | uniq -c |
            awk '{ printf "%s\"%s\": %d", (NR > 1 ? ", " : ""), $2, $1 }'
        printf '},\n    "modules": {'
        cut -f1,2 "$tmp/$c.tsv" | awk -F'\t' '{ print $2 "\t" $1 }' | LC_ALL=C sort | uniq -c |
            awk '{
                if ($2 != path) {
                    printf "%s\n      \"%s\": {", (path == "" ? "" : "},"), $2
                    path = $2; first = 1
                }
                printf "%s\"%s\": %d", (first ? "" : ", "), $3, $1
                first = 0
            }
            END { if (path != "") printf "}\n    " }'
        printf '}\n  }'
        sep=$',\n'
    done
    printf '\n}\n'
}

case "$check" in
    counts)
        counts
        ;;
    all)
        status=0
        for c in lint security complexity deps; do
            rc=0
            run_check "$c" || rc=$?
            [ "$rc" -le "$status" ] || status=$rc
        done
        exit "$status"
        ;;
    *)
        run_check "$check"
        ;;
esac
