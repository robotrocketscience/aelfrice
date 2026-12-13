#!/usr/bin/env python3
"""Check intended-behavior ADR links, ADR index consistency, and ADR hygiene (#2049).

Usage:
    uv run python scripts/check_adr_links.py
    uv run python scripts/check_adr_links.py --dry-run
    uv run python scripts/check_adr_links.py --root <repo-root>

Exit codes:
    0  all checks pass (or --dry-run)
    1  one or more ADR link, index, numbering, or discretion checks failed
"""
from __future__ import annotations

import argparse
import importlib.util
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC_PAGE = REPO_ROOT / "docs" / "design" / "intended_behavior.md"
ADR_REL_PARTS: tuple[str, ...] = ("docs", "adr")
DISCRETION_HOOK = REPO_ROOT / "scripts" / "install-discretion-hook.sh"
_PERSONAL_PATHS_SCRIPT = Path(__file__).resolve().parent / "check_no_personal_paths.py"

# ADRs 0001-0003 predate ADR 0004 and are append-only; ADR 0002 names the
# private workspace repository by design. Never add another file here.
DISCRETION_SKIP_FILES: frozenset[str] = frozenset({
    "0001-record-architecture-decisions.md",
    "0002-two-repo-physical-separation.md",
    "0003-project-context-repo-identity-convention.md",
})

_SPEC_ROW_ID = re.compile(r"^IB-\d\d[a-z]?$")
_ADR_FILENAME = re.compile(r"^(\d{4})-(.+)\.md$")
_H1_HEADING = re.compile(r"^#\s+(\d{4})\b")
_STATUS_LINE = re.compile(r"^-\s+\*\*Status:\*\*\s*(.+?)\s*$", re.MULTILINE)
_VALID_STATUS = re.compile(
    r"^(?:Accepted|Proposed|Superseded\s+by\s+`?\[(\d{4})\]\(([^)\s]+)\)`?)$"
)
_MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
_LABEL_NUM = re.compile(r"\b\d{4}\b")
_INDEX_ENTRY = re.compile(r"^-\s+\[(\d{4})\b[^\]]*\]\(([^)\s]+)\)(.*)$")
_SUPERSEDED_BY = re.compile(
    r"\(\s*superseded\s+by\s+(\[[^\]]+\]\([^)\s]+\)|[^()]+)\)",
    re.IGNORECASE,
)
_BANNED_VAR_RE = {
    name: re.compile(rf"^{name}='([^']+)'\s*$", re.MULTILINE)
    for name in ("BANNED_VOCAB", "BANNED_PHRASES")
}


def default_adr_dir() -> Path:
    """Return the repository ADR directory path."""
    return REPO_ROOT.joinpath(*ADR_REL_PARTS)


@dataclass(frozen=True)
class IndexEntry:
    number: int
    filename: str
    line_no: int
    raw_line: str
    superseded_by: str | None
    superseded_target: str | None


def _load_personal_path_scanner() -> Any:
    spec = importlib.util.spec_from_file_location(
        "_check_no_personal_paths", _PERSONAL_PATHS_SCRIPT
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {_PERSONAL_PATHS_SCRIPT}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_discretion_patterns(hook_path: Path) -> tuple[re.Pattern[str], re.Pattern[str]]:
    """Read BANNED_VOCAB and BANNED_PHRASES directly from install-discretion-hook.sh."""
    text = hook_path.read_text(encoding="utf-8")
    compiled: dict[str, re.Pattern[str]] = {}
    for name, pat in _BANNED_VAR_RE.items():
        match = pat.search(text)
        if match is None:
            raise ValueError(f"{hook_path}: could not find {name}='...' definition")
        compiled[name] = re.compile(match.group(1), re.IGNORECASE)
    return compiled["BANNED_VOCAB"], compiled["BANNED_PHRASES"]


def _extract_metadata_block(text: str) -> str:
    """Return the ADR header and metadata block before the first `## ` section."""
    lines: list[str] = []
    for line in text.splitlines():
        if line.startswith("## "):
            break
        lines.append(line)
    return "\n".join(lines)


def _parse_index(readme_path: Path) -> tuple[dict[str, list[IndexEntry]], list[str]]:
    """Parse `## Index` entries from `docs/adr/README.md`."""
    errors: list[str] = []
    if not readme_path.is_file():
        return {}, [f"missing ADR index file: {readme_path}"]

    lines = readme_path.read_text(encoding="utf-8").splitlines()
    in_index = False
    entries_by_file: dict[str, list[IndexEntry]] = {}
    for line_no, raw in enumerate(lines, 1):
        stripped = raw.strip()
        if stripped == "## Index":
            in_index = True
            continue
        if in_index and stripped.startswith("## "):
            break
        if not in_index or not stripped.startswith("- "):
            continue
        match = _INDEX_ENTRY.match(stripped)
        if match is None:
            errors.append(f"docs/adr/README.md:{line_no}: malformed index line: {stripped}")
            continue
        num = int(match.group(1))
        target = match.group(2)
        tail = match.group(3)
        target_match = _ADR_FILENAME.match(target)
        if target_match is None:
            errors.append(
                f"docs/adr/README.md:{line_no}: index target {target!r} is not NNNN-*.md"
            )
            continue
        if int(target_match.group(1)) != num:
            errors.append(
                f"docs/adr/README.md:{line_no}: index label {num:04d} does not match file {target}"
            )
        sup_match = _SUPERSEDED_BY.search(tail)
        sup_text = sup_match.group(1).strip() if sup_match else None
        sup_target: str | None = None
        if sup_text is not None:
            link_match = _MARKDOWN_LINK.fullmatch(sup_text)
            if link_match is None:
                errors.append(
                    f"docs/adr/README.md:{line_no}: superseded-by annotation {sup_text!r} "
                    "must link [NNNN](NNNN-title.md)"
                )
            else:
                sup_label, sup_file = link_match.groups()
                sup_file_match = _ADR_FILENAME.match(sup_file)
                sup_label_nums = _LABEL_NUM.findall(sup_label)
                if sup_file_match is None:
                    errors.append(
                        f"docs/adr/README.md:{line_no}: superseded-by target {sup_file!r} "
                        "is not NNNN-*.md"
                    )
                elif len(sup_label_nums) != 1 or int(sup_label_nums[0]) != int(sup_file_match.group(1)):
                    errors.append(
                        f"docs/adr/README.md:{line_no}: superseded-by label {sup_label!r} "
                        f"does not match file {sup_file}"
                    )
                else:
                    sup_target = sup_file
        entry = IndexEntry(
            number=num,
            filename=target,
            line_no=line_no,
            raw_line=stripped,
            superseded_by=sup_text,
            superseded_target=sup_target,
        )
        entries_by_file.setdefault(target, []).append(entry)
    if not in_index:
        errors.append(f"{readme_path}: missing `## Index` section")
    return entries_by_file, errors


def _parse_spec_rows(spec_page: Path) -> tuple[list[tuple[int, str, str]], list[str]]:
    """Return `(line_no, row_id, adr_cell)` for each IB-* row in `intended_behavior.md`."""
    if not spec_page.is_file():
        return [], [f"missing spec page: {spec_page}"]

    rows: list[tuple[int, str, str]] = []
    errors: list[str] = []
    adr_col: int | None = None
    for line_no, raw in enumerate(spec_page.read_text(encoding="utf-8").splitlines(), 1):
        stripped = raw.strip()
        if not (stripped.startswith("|") and stripped.endswith("|")):
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if cells and cells[0] == "ID":
            if "ADR" not in cells:
                errors.append(f"{spec_page}:{line_no}: spec table header has no `ADR` column")
                return [], errors
            adr_col = cells.index("ADR")
            continue
        if not cells or not _SPEC_ROW_ID.match(cells[0]):
            continue
        if adr_col is None:
            errors.append(f"{spec_page}:{line_no}: row {cells[0]} appears before header")
            continue
        adr_cell = cells[adr_col] if adr_col < len(cells) else ""
        rows.append((line_no, cells[0], adr_cell))

    if not rows and not errors:
        errors.append(f"{spec_page}: found no IB-* rows in spec table")
    return rows, errors


def _check_adr_files_and_index(
    adr_dir: Path,
    entries_by_file: dict[str, list[IndexEntry]],
) -> tuple[dict[str, Path], dict[str, str], list[str]]:
    """Check ADR numbering, headings, metadata statuses, and 1-to-1 README index entries."""
    errors: list[str] = []
    if not adr_dir.is_dir():
        return {}, {}, [f"missing ADR directory: {adr_dir}"]

    adr_files = sorted(
        p for p in adr_dir.iterdir()
        if p.is_file() and p.suffix == ".md" and p.name not in {"README.md", "template.md"}
    )
    by_name: dict[str, Path] = {}
    status_by_name: dict[str, str] = {}
    num_counts: Counter[int] = Counter()
    files_by_num: dict[int, list[str]] = {}

    for path in adr_files:
        fname_match = _ADR_FILENAME.match(path.name)
        if fname_match is None:
            errors.append(f"docs/adr/{path.name}: ADR filename must match NNNN-kebab-title.md")
            continue
        file_num = int(fname_match.group(1))
        by_name[path.name] = path
        num_counts[file_num] += 1
        files_by_num.setdefault(file_num, []).append(path.name)

        text = path.read_text(encoding="utf-8")
        h1_line = next((ln for ln in text.splitlines() if ln.startswith("# ")), "")
        h1_match = _H1_HEADING.match(h1_line)
        if h1_match is None:
            errors.append(f"docs/adr/{path.name}: missing `# NNNN ...` heading")
        elif int(h1_match.group(1)) != file_num:
            errors.append(
                f"docs/adr/{path.name}: heading number {h1_match.group(1)} "
                f"does not match filename number {file_num:04d}"
            )

        metadata = _extract_metadata_block(text)
        status_matches = _STATUS_LINE.findall(metadata)
        if not status_matches:
            errors.append(f"docs/adr/{path.name}: missing `- **Status:** ...` in metadata header")
            status_by_name[path.name] = ""
        elif len(status_matches) > 1:
            errors.append(f"docs/adr/{path.name}: multiple `- **Status:** ...` lines in metadata header")
            status_by_name[path.name] = ""
        else:
            status_val = status_matches[0].strip()
            valid_match = _VALID_STATUS.match(status_val)
            if valid_match is None:
                errors.append(
                    f"docs/adr/{path.name}: invalid Status {status_val!r}; "
                    "expected Accepted, Proposed, or Superseded by [NNNN](NNNN-title.md)"
                )
            elif valid_match.group(1) is not None:
                sup_num, sup_file = valid_match.group(1), valid_match.group(2)
                sup_file_match = _ADR_FILENAME.match(sup_file)
                if sup_file_match is None or int(sup_file_match.group(1)) != int(sup_num):
                    errors.append(
                        f"docs/adr/{path.name}: Status supersession {status_val!r} "
                        "has mismatched or malformed target"
                    )
            status_by_name[path.name] = status_val

    for num, names in sorted(files_by_num.items()):
        if len(names) > 1:
            errors.append(f"duplicate ADR number {num:04d}: {', '.join(names)}")

    if files_by_num:
        expected = set(range(1, max(files_by_num) + 1))
        missing_nums = sorted(expected - set(files_by_num))
        if missing_nums:
            missing_fmt = ", ".join(f"{n:04d}" for n in missing_nums)
            errors.append(f"gap in ADR numbering; missing: {missing_fmt}")

    for name in sorted(by_name):
        entries = entries_by_file.get(name, [])
        if len(entries) == 0:
            errors.append(f"docs/adr/{name}: missing from docs/adr/README.md index")
        elif len(entries) > 1:
            lines = ", ".join(str(e.line_no) for e in entries)
            errors.append(
                f"docs/adr/{name}: appears {len(entries)} times in docs/adr/README.md (lines {lines})"
            )

    for target, entries in sorted(entries_by_file.items()):
        if target not in by_name:
            lines = ", ".join(str(e.line_no) for e in entries)
            errors.append(
                f"docs/adr/README.md:{lines}: index entry points to missing file docs/adr/{target}"
            )
        for entry in entries:
            if entry.superseded_target is not None:
                if entry.superseded_target == entry.filename:
                    errors.append(
                        f"docs/adr/README.md:{entry.line_no}: ADR {entry.filename} cannot supersede itself"
                    )
                elif entry.superseded_target not in by_name:
                    errors.append(
                        f"docs/adr/README.md:{entry.line_no}: superseded-by target "
                        f"docs/adr/{entry.superseded_target} does not exist"
                    )

    return by_name, status_by_name, errors


def _check_spec_adr_links(
    spec_page: Path,
    adr_dir: Path,
    rows: list[tuple[int, str, str]],
    by_name: dict[str, Path],
    status_by_name: dict[str, str],
    entries_by_file: dict[str, list[IndexEntry]],
) -> list[str]:
    errors: list[str] = []
    adr_dir_resolved = adr_dir.resolve()
    spec_parent = spec_page.parent.resolve()

    for line_no, row_id, adr_cell in rows:
        if not adr_cell.strip():
            errors.append(f"{row_id} (line {line_no}): empty ADR cell")
            continue
        links = _MARKDOWN_LINK.findall(adr_cell)
        if not links:
            errors.append(f"{row_id} (line {line_no}): ADR cell has no markdown link: {adr_cell!r}")
            continue
        for label, target in links:
            resolved = (spec_parent / target).resolve()
            if resolved.parent != adr_dir_resolved or not resolved.is_file():
                errors.append(
                    f"{row_id} (line {line_no}): ADR link {target!r} does not resolve to a file in docs/adr/"
                )
                continue
            fname = resolved.name
            if fname not in by_name:
                errors.append(
                    f"{row_id} (line {line_no}): ADR link {target!r} is not a valid NNNN-*.md ADR"
                )
                continue
            target_num = int(fname[:4])
            label_nums = _LABEL_NUM.findall(label)
            if len(label_nums) != 1 or int(label_nums[0]) != target_num:
                errors.append(
                    f"{row_id} (line {line_no}): ADR link label {label!r} does not match target filename {fname}"
                )
            status = status_by_name.get(fname, "")
            if status != "Accepted":
                errors.append(
                    f"{row_id} (line {line_no}): linked ADR {fname} has Status {status!r}, expected 'Accepted'"
                )
            entries = entries_by_file.get(fname, [])
            if not entries:
                errors.append(
                    f"{row_id} (line {line_no}): linked ADR {fname} has no line in docs/adr/README.md"
                )
                continue
            for entry in entries:
                if entry.superseded_by is not None:
                    errors.append(
                        f"{row_id} (line {line_no}): linked ADR {fname} is superseded by {entry.superseded_by}"
                    )
    return errors


def _check_adr_discretion(
    by_name: dict[str, Path],
    hook_path: Path,
    skip_files: frozenset[str] | None = None,
) -> list[str]:
    effective_skip = DISCRETION_SKIP_FILES if skip_files is None else skip_files
    errors: list[str] = []
    vocab_re, phrases_re = load_discretion_patterns(hook_path)
    personal_paths = _load_personal_path_scanner()

    for name, path in sorted(by_name.items()):
        if name in effective_skip:
            continue
        text = path.read_text(encoding="utf-8")
        for line_no, line in enumerate(text.splitlines(), 1):
            v_match = vocab_re.search(line)
            if v_match:
                errors.append(
                    f"docs/adr/{name}:{line_no}: banned vocab {v_match.group(0)!r}"
                )
            p_match = phrases_re.search(line)
            if p_match:
                errors.append(
                    f"docs/adr/{name}:{line_no}: banned phrase {p_match.group(0)!r}"
                )
        for _p, line_no, matched, _excerpt in personal_paths.scan_text(f"docs/adr/{name}", text):
            errors.append(
                f"docs/adr/{name}:{line_no}: personal home path {matched!r}"
            )
    return errors


def check_adr_links(
    spec_page: Path,
    adr_dir: Path,
    discretion_hook: Path,
    skip_files: frozenset[str] | None = None,
) -> list[str]:
    """Run all ADR link, index, numbering, and discretion checks; return error messages."""
    readme_path = adr_dir / "README.md"
    entries_by_file, index_errors = _parse_index(readme_path)
    rows, spec_errors = _parse_spec_rows(spec_page)
    by_name, status_by_name, file_errors = _check_adr_files_and_index(
        adr_dir, entries_by_file
    )
    link_errors = _check_spec_adr_links(
        spec_page, adr_dir, rows, by_name, status_by_name, entries_by_file
    )
    discretion_errors = _check_adr_discretion(by_name, discretion_hook, skip_files=skip_files)
    return [*index_errors, *spec_errors, *file_errors, *link_errors, *discretion_errors]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="Repository root path")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List the targets that would be checked and exit 0",
    )
    args = parser.parse_args(argv)

    root = args.root.resolve()
    spec_page = SPEC_PAGE if root == REPO_ROOT.resolve() else root / "docs" / "design" / "intended_behavior.md"
    adr_dir = default_adr_dir() if root == REPO_ROOT.resolve() else root / "docs" / "adr"
    discretion_hook = (
        DISCRETION_HOOK
        if root == REPO_ROOT.resolve()
        else root / "scripts" / "install-discretion-hook.sh"
    )

    if args.dry_run:
        adr_files = sorted(
            p.name for p in adr_dir.glob("[0-9]*.md")
        ) if adr_dir.is_dir() else []
        rows, _ = _parse_spec_rows(spec_page)
        print(f"Would check spec page: {spec_page} ({len(rows)} IB-* rows)")
        print(f"Would check ADR index: {adr_dir / 'README.md'}")
        print(f"Would check ADR files: {adr_dir} ({len(adr_files)} files; skip {len(DISCRETION_SKIP_FILES)} pre-0004 ADRs)")
        print(f"Would read discretion lists from: {discretion_hook}")
        return 0

    errors = check_adr_links(
        spec_page=spec_page,
        adr_dir=adr_dir,
        discretion_hook=discretion_hook,
    )
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
