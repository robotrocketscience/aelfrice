#!/usr/bin/env python3
"""Verify changelog fragments state the four fixed summary lines (#2035).

Usage:
    python3 scripts/check_changelog_fixed_lines.py <file-or-dir> [<file-or-dir> ...]

Exit codes:
    0  every checked fragment states all four fixed lines with a value
    1  one or more fragments are missing a fixed line or its value
    2  usage error or missing path
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_FENCED_CODE = re.compile(r"```.*?```|~~~.*?~~~", re.DOTALL)

REQUIRED_LABEL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("On by default", re.compile(r"\bon[ \t]+by[ \t]+default[ \t]*:", re.IGNORECASE)),
    (
        "Hook path",
        re.compile(
            r"\b(?:reached[ \t]+from[ \t]+the[ \t]+)?hook[ \t]+path[ \t]*:",
            re.IGNORECASE,
        ),
    ),
    ("Measured on", re.compile(r"\bmeasured[ \t]+on[ \t]*:", re.IGNORECASE)),
    (
        "Precision",
        re.compile(r"\bprecision(?:[ \t]*\([^)\r\n]*\))?[ \t]*:", re.IGNORECASE),
    ),
)


def missing_fixed_line_labels(text: str) -> list[str]:
    """Return the fixed-line labels absent in *text* (ignoring values)."""
    return [label for label, pattern in REQUIRED_LABEL_PATTERNS if not pattern.search(text)]


def _has_value_for_field(cleaned: str, label_pat: re.Pattern[str]) -> bool:
    for match in label_pat.finditer(cleaned):
        line_end = cleaned.find("\n", match.end())
        if line_end == -1:
            line_end = len(cleaned)
        rest = cleaned[match.end() : line_end]
        earliest = len(rest)
        for _, other_pat in REQUIRED_LABEL_PATTERNS:
            other = other_pat.search(rest)
            if other is not None and other.start() < earliest:
                earliest = other.start()
        if rest[:earliest].strip():
            return True
    return False


def missing_fixed_lines(text: str) -> list[str]:
    """Return the fixed-line labels absent or empty in *text*."""
    cleaned = _FENCED_CODE.sub("", _HTML_COMMENT.sub("", text))
    return [label for label, pattern in REQUIRED_LABEL_PATTERNS if not _has_value_for_field(cleaned, pattern)]


def _expand_targets(paths: list[str]) -> list[Path]:
    targets: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if not path.exists():
            raise FileNotFoundError(raw)
        if path.is_dir():
            for child in sorted(path.iterdir()):
                if child.is_file() and child.suffix == ".md" and child.name != "README.md":
                    targets.append(child)
        elif path.is_file():
            targets.append(path)
        else:
            raise FileNotFoundError(raw)
    return targets


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify changelog fragments state the four fixed summary lines.",
    )
    parser.add_argument("paths", nargs="+", metavar="PATH")
    args = parser.parse_args(argv)

    try:
        targets = _expand_targets(args.paths)
    except FileNotFoundError as exc:
        print(f"check_changelog_fixed_lines: missing path: {exc}", file=sys.stderr)
        return 2

    if not targets:
        print("check_changelog_fixed_lines: no markdown files found", file=sys.stderr)
        return 2

    failures: list[tuple[Path, list[str]]] = []
    for path in targets:
        text = path.read_text(encoding="utf-8")
        missing = missing_fixed_lines(text)
        if missing:
            failures.append((path, missing))

    for path, missing in failures:
        print(
            f"{path}: missing fixed line(s): {', '.join(missing)}",
            file=sys.stderr,
        )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
