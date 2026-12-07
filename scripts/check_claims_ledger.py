#!/usr/bin/env python3
"""Verify every public behavioral claim maps to a passing, mutant-killed test (#2033).

Usage:
    python3 scripts/check_claims_ledger.py --root <dir> [--ledger <path>] [--verify-mutants] [--only <id>]

Exit codes:
    0  every extracted public claim is covered, all referenced tests/mutants exist
       (and with --verify-mutants, all tests pass cleanly and fail with rc=1 under their mutants)
    1  uncovered claim, invalid ledger entry, missing test/mutant, invalid mutant, or surviving mutant
    2  usage or filesystem error
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_FENCED_CODE = re.compile(r"```.*?```", re.DOTALL)
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_HTML_TAG = re.compile(r"<[^>]+>")
_MARKDOWN_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]+\)")
_CODE_SPAN = re.compile(r"`([^`]+)`")
_SUBJECT = re.compile(
    r"(?:\baelfrice\b|\baelf\b|/aelf:[a-z0-9_-]+|\bretrieval\b"
    r"|\bthe prompt hook\b|\bthe git hook\b|\bthe commit hook\b"
    r"|\bthe rebuilder\b|\bthe context rebuilder\b|\bthe turn logger\b"
    r"|\bgit repository\b|\bfolders?\b|\blocking\b|\bthe scan\b"
    r"|\bthe checker\b|\bthe ledger\b"
    r"|\ba belief\b|\beach belief\b|\bevery belief\b)",
    re.IGNORECASE,
)
_VERB = re.compile(
    r"\b(?:gives|stores|ranks|injects|adds|runs|checks|shows|links|uses|skips|"
    r"keeps|removes|locks|writes|reads|supports|classifies|installs|restores|"
    r"fades|blocks|fires|takes|returns|prints|emits|exits|requires|needs|counts|"
    r"records|compares|deletes|retires|brings|hides|binds|walks|upgrades|"
    r"lists|streams|marks|raises|shares|tracks|enforces|validates|prevents|"
    r"drops|clears|produces|applies|sorts|triggers|promotes|confirms|scopes|"
    r"persists|prunes|repairs|surfaces|scans|merges|expands|resolves|detects|"
    r"migrates|archives|copies|swaps|displays|guarantees|ensures|preserves|"
    r"maintains|avoids|denies|refuses|allows|permits|rejects|protects|excludes|"
    r"includes|computes|rebuilds|recounts|bounds|omits|matches|replays|imports|"
    r"exports|purges|recovers)\b",
    re.IGNORECASE,
)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _normalize_markdown_to_plain(text: str) -> str:
    cleaned = _FENCED_CODE.sub("\n", text)
    cleaned = _HTML_COMMENT.sub(" ", cleaned)

    lines: list[str] = []
    for raw_line in cleaned.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            lines.append("")
            continue
        if stripped.startswith("#"):
            lines.append("")
            continue
        if stripped.startswith("[![") or stripped.startswith("<p ") or stripped.startswith("</p>"):
            lines.append("")
            continue
        if re.fullmatch(r"\|[\s:|-]+\|", stripped):
            lines.append("")
            continue
        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [
                _normalize(_CODE_SPAN.sub(r"\1", _MARKDOWN_LINK.sub(r"\1", c)))
                for c in stripped.strip("|").split("|")
            ]
            joined = " ".join(c for c in cells if c)
            lines.append("")
            lines.append(joined)
            lines.append("")
            continue
        if stripped.startswith("<") and stripped.endswith(">"):
            lines.append("")
            continue
        stripped = _HTML_TAG.sub(" ", stripped)
        stripped = _MARKDOWN_LINK.sub(r"\1", stripped)
        stripped = _CODE_SPAN.sub(r"\1", stripped)
        stripped = re.sub(r"^[-*+]\s+", "", stripped)
        stripped = re.sub(r"^\d+\.\s+", "", stripped)
        stripped = stripped.replace("**", "")
        lines.append(stripped)

    return "\n".join(lines)


def extract_public_claims(text: str) -> list[str]:
    """Extract normalized public behavioral claim sentences from Markdown *text*."""
    plain = _normalize_markdown_to_plain(text)
    blocks = re.split(r"\n\s*\n+", plain)
    claims: list[str] = []
    for block in blocks:
        norm = _normalize(block)
        if not norm:
            continue
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9/`])", norm)
        for sent in sentences:
            s = _normalize(sent)
            if len(s) < 12:
                continue
            if _SUBJECT.search(s) and _VERB.search(s):
                claims.append(s)
    return claims


def _parse_nodeid(nodeid: str) -> tuple[str, list[str]]:
    parts = nodeid.split("::")
    if len(parts) < 2 or not parts[0] or any(not p for p in parts[1:]):
        raise ValueError(f"invalid pytest nodeid: {nodeid!r}")
    return parts[0], parts[1:]


def _test_symbol_exists(test_file: Path, symbols: list[str]) -> bool:
    if not test_file.is_file():
        return False
    try:
        tree = ast.parse(test_file.read_text(encoding="utf-8"), filename=str(test_file))
    except SyntaxError:
        return False

    scope: list[ast.stmt] = tree.body
    for idx, raw_name in enumerate(symbols):
        is_last = idx == len(symbols) - 1
        name = raw_name.split("[", 1)[0] if is_last else raw_name
        found_node: ast.AST | None = None
        for stmt in scope:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and stmt.name == name:
                found_node = stmt
                break
        if found_node is None:
            return False
        if is_last:
            return isinstance(found_node, (ast.FunctionDef, ast.AsyncFunctionDef))
        if not isinstance(found_node, ast.ClassDef):
            return False
        scope = found_node.body
    return False


def _resolve_relative_path(root: Path, rel: str) -> Path | None:
    if not isinstance(rel, str) or not rel:
        return None
    p = Path(rel)
    if p.is_absolute():
        return None
    resolved = (root / p).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError:
        return None
    return resolved


def _is_unreleased_fragment(rel: str) -> bool:
    return rel.startswith("CHANGELOG/unreleased/") and rel != "CHANGELOG/unreleased/README.md"


def _is_retired_unreleased(root: Path, rel: str) -> bool:
    if not _is_unreleased_fragment(rel):
        return False
    target = _resolve_relative_path(root, rel)
    return target is not None and not target.is_file()


def _discover_public_sources(
    root: Path,
    pre_ledger: set[str],
    explicit_sources: list[str],
) -> list[str]:
    discovered: set[str] = set()
    if (root / "README.md").is_file():
        discovered.add("README.md")
    for subdir in ("docs/user", "docs/concepts", "CHANGELOG/unreleased"):
        folder = root / subdir
        if not folder.is_dir():
            continue
        pattern_iter = folder.rglob("*.md") if subdir != "CHANGELOG/unreleased" else folder.glob("*.md")
        for md in sorted(pattern_iter):
            if md.name == "README.md":
                continue
            discovered.add(md.relative_to(root).as_posix())
    for rel in explicit_sources:
        discovered.add(rel)
    discovered -= pre_ledger
    return sorted(discovered)


def _validate_structure(root: Path, ledger_path: Path) -> tuple[list[str], dict]:
    errors: list[str] = []
    if not ledger_path.is_file():
        return [f"missing claims ledger: {ledger_path}"], {}

    try:
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"invalid JSON in {ledger_path}: {exc}"], {}

    if not isinstance(ledger, dict):
        return [f"claims ledger must be a JSON object: {ledger_path}"], {}

    entries = ledger.get("claims")
    non_claims = ledger.get("non_claims", [])
    pre_ledger_sources = ledger.get("pre_ledger_sources", [])
    explicit_sources = ledger.get("sources")
    if (
        not isinstance(entries, list)
        or not isinstance(non_claims, list)
        or not isinstance(pre_ledger_sources, list)
    ):
        return [
            "claims ledger must define list fields 'claims', 'non_claims', and optional 'pre_ledger_sources'"
        ], {}
    if explicit_sources is None:
        explicit_sources = []
    elif not isinstance(explicit_sources, list) or not all(
        isinstance(s, str) and s for s in explicit_sources
    ):
        return ["claims ledger 'sources' must be a list of relative file paths"], {}

    pre_ledger_set: set[str] = set()
    for idx, item in enumerate(pre_ledger_sources):
        if not isinstance(item, dict):
            errors.append(f"pre_ledger_sources[{idx}] must be an object")
            continue
        rel = item.get("source")
        reason = item.get("reason")
        if not isinstance(rel, str) or not rel:
            errors.append(f"pre_ledger_sources[{idx}]: missing 'source'")
            continue
        if not isinstance(reason, str) or not reason.strip():
            errors.append(f"pre_ledger_sources[{idx}]: missing 'reason'")
        src = _resolve_relative_path(root, rel)
        if src is None:
            errors.append(f"pre_ledger_sources[{idx}]: invalid or non-relative path: {rel!r}")
            continue
        if not src.is_file() and not _is_unreleased_fragment(rel):
            errors.append(f"pre_ledger_sources[{idx}]: missing file: {rel}")
        pre_ledger_set.add(rel)

    sources = _discover_public_sources(root, pre_ledger_set, explicit_sources)

    source_texts: dict[str, str] = {}
    for rel in sources:
        src = _resolve_relative_path(root, rel)
        if src is None:
            errors.append(f"invalid or non-relative source path: {rel!r}")
            continue
        if not src.is_file():
            errors.append(f"missing source file: {rel}")
            continue
        source_texts[rel] = src.read_text(encoding="utf-8")

    norm_source_claims: dict[str, list[str]] = {
        rel: extract_public_claims(txt) for rel, txt in source_texts.items()
    }
    extracted_sets: dict[str, set[str]] = {
        rel: set(sents) for rel, sents in norm_source_claims.items()
    }
    norm_plain_by_source: dict[str, str] = {
        rel: _normalize(_normalize_markdown_to_plain(txt)) for rel, txt in source_texts.items()
    }

    covered_claims_by_source: dict[str, list[str]] = {rel: [] for rel in source_texts}
    covered_non_claims_by_source: dict[str, list[str]] = {rel: [] for rel in source_texts}

    seen_ids: set[str] = set()
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            errors.append(f"claims[{idx}] must be an object")
            continue
        cid = entry.get("id")
        source = entry.get("source")
        claim_text = entry.get("claim")
        test_id = entry.get("test")
        mutant = entry.get("mutant")

        if not isinstance(cid, str) or not cid:
            errors.append(f"claims[{idx}] missing non-empty 'id'")
            continue
        if cid in seen_ids:
            errors.append(f"duplicate claim id: {cid}")
        seen_ids.add(cid)

        if not isinstance(source, str):
            errors.append(f"{cid}: unknown or unlisted source {source!r}")
        elif _is_retired_unreleased(root, source):
            pass
        elif source not in source_texts:
            errors.append(f"{cid}: unknown or unlisted source {source!r}")
        elif not isinstance(claim_text, str) or len(_normalize(claim_text)) < 12:
            errors.append(f"{cid}: 'claim' must be at least 12 characters")
        else:
            norm_claim = _normalize(claim_text)
            if norm_claim not in norm_plain_by_source[source] and claim_text not in source_texts[source]:
                errors.append(f"{cid}: claim text not found in {source}: {claim_text!r}")
            elif norm_claim not in extracted_sets[source]:
                errors.append(
                    f"{cid}: claim text does not match an extracted claim sentence in {source}: {claim_text!r}"
                )
            else:
                covered_claims_by_source[source].append(norm_claim)

        if not isinstance(test_id, str) or not test_id:
            errors.append(f"{cid}: missing 'test' nodeid")
        else:
            try:
                rel_test, sym_parts = _parse_nodeid(test_id)
            except ValueError as exc:
                errors.append(f"{cid}: {exc}")
            else:
                test_path = _resolve_relative_path(root, rel_test)
                if test_path is None:
                    errors.append(f"{cid}: test path must be relative inside root: {rel_test!r}")
                elif not _test_symbol_exists(test_path, sym_parts):
                    errors.append(f"{cid}: test nodeid not found in repo: {test_id}")

        if not isinstance(mutant, dict):
            errors.append(f"{cid}: missing 'mutant' object")
        else:
            mfile = mutant.get("file")
            mold = mutant.get("old")
            mnew = mutant.get("new")
            if not isinstance(mfile, str) or not mfile:
                errors.append(f"{cid}: mutant missing 'file'")
            elif not isinstance(mold, str) or not mold:
                errors.append(f"{cid}: mutant missing 'old'")
            elif not isinstance(mnew, str):
                errors.append(f"{cid}: mutant missing 'new'")
            elif mold == mnew:
                errors.append(f"{cid}: mutant 'old' and 'new' are identical")
            else:
                target = _resolve_relative_path(root, mfile)
                if target is None:
                    errors.append(f"{cid}: mutant file must be relative inside root: {mfile!r}")
                elif mfile.startswith("tests/") or mfile == "docs/design/claims_ledger.json":
                    errors.append(f"{cid}: mutant cannot target tests or ledger: {mfile!r}")
                elif not target.is_file():
                    errors.append(f"{cid}: mutant file does not exist: {mfile}")
                else:
                    content = target.read_text(encoding="utf-8")
                    hits = content.count(mold)
                    if hits != 1:
                        errors.append(
                            f"{cid}: mutant 'old' snippet matched {hits} times in {mfile} (expected 1)"
                        )

    for idx, item in enumerate(non_claims):
        if not isinstance(item, dict):
            errors.append(f"non_claims[{idx}] must be an object")
            continue
        source = item.get("source")
        text = item.get("text")
        reason = item.get("reason")
        if not isinstance(source, str):
            errors.append(f"non_claims[{idx}]: unknown or unlisted source {source!r}")
            continue
        if _is_retired_unreleased(root, source):
            continue
        if source not in source_texts:
            errors.append(f"non_claims[{idx}]: unknown or unlisted source {source!r}")
            continue
        if not isinstance(text, str) or len(_normalize(text)) < 12:
            errors.append(f"non_claims[{idx}]: 'text' must be at least 12 characters")
            continue
        if not isinstance(reason, str) or not reason.strip():
            errors.append(f"non_claims[{idx}]: missing 'reason'")
        norm_text = _normalize(text)
        if norm_text not in norm_plain_by_source[source] and text not in source_texts[source]:
            errors.append(f"non_claims[{idx}]: text not found in {source}: {text!r}")
        else:
            covered_non_claims_by_source[source].append(norm_text)

    for rel, extracted in norm_source_claims.items():
        cov_set = set(covered_claims_by_source.get(rel, []))
        non_cov_set = set(covered_non_claims_by_source.get(rel, []))
        for sent in extracted:
            if sent in cov_set or sent in non_cov_set:
                continue
            errors.append(f"uncovered claim in {rel}: {sent}")

    return errors, ledger


def _pytest_cmd() -> list[str]:
    return [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]


def _verify_mutants(root: Path, ledger: dict, only_ids: set[str] | None) -> list[str]:
    errors: list[str] = []
    claims = ledger.get("claims", [])
    active_claims = [
        c for c in claims if c.get("retired") is not True
    ]
    selected = [c for c in active_claims if not only_ids or c.get("id") in only_ids]
    if only_ids and not selected:
        return [f"no claims matched --only {sorted(only_ids)}"]
    if not selected:
        return []

    ignore = shutil.ignore_patterns(
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "mutants",
        "build",
        "dist",
    )
    with tempfile.TemporaryDirectory(prefix="claims-mutant-") as tmpdir:
        copy_root = Path(tmpdir) / "repo"
        shutil.copytree(root, copy_root, ignore=ignore)
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, [str(copy_root / "src"), env.get("PYTHONPATH")])
        )
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        unique_tests = list(dict.fromkeys(entry["test"] for entry in selected))
        try:
            # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
            base = subprocess.run(
                [*_pytest_cmd(), *unique_tests],
                cwd=copy_root,
                env=env,
                capture_output=True,
                text=True,
                timeout=240,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return ["baseline suite timed out after 240s"]
        if base.returncode != 0:
            return [
                f"baseline suite failed (rc={base.returncode}):\n{base.stdout}\n{base.stderr}"
            ]

        for entry in selected:
            cid = entry["id"]
            test_id = entry["test"]
            mutant = entry["mutant"]
            target = copy_root / mutant["file"]
            original = target.read_text(encoding="utf-8")

            mutated = original.replace(mutant["old"], mutant["new"], 1)
            target.write_text(mutated, encoding="utf-8")
            try:
                # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
                mut_res = subprocess.run(
                    [*_pytest_cmd(), test_id],
                    cwd=copy_root,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                errors.append(
                    f"{cid}: TIMED OUT mutant in {mutant['file']} ({test_id} exceeded 120s)"
                )
                continue
            finally:
                target.write_text(original, encoding="utf-8")

            if mut_res.returncode == 0:
                errors.append(
                    f"{cid}: SURVIVED mutant in {mutant['file']} ({test_id} still passed)"
                )
            elif mut_res.returncode != 1:
                errors.append(
                    f"{cid}: INVALID mutant in {mutant['file']} "
                    f"(pytest exited {mut_res.returncode}, expected test failure rc=1):\n"
                    f"{mut_res.stdout}\n{mut_res.stderr}"
                )

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify public claims link to existing tests whose mutants kill the test.",
    )
    parser.add_argument("--root", type=Path, required=True, help="Repository root to check.")
    parser.add_argument(
        "--ledger",
        type=Path,
        default=None,
        help="Optional ledger JSON path (default: <root>/docs/design/claims_ledger.json).",
    )
    parser.add_argument(
        "--verify-mutants",
        action="store_true",
        help="Run baseline and mutated pytest runs in a temporary copy of --root.",
    )
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        help="Limit --verify-mutants to specific claim IDs (repeatable).",
    )
    args = parser.parse_args(argv)

    root = args.root.resolve()
    if not root.is_dir():
        print(f"check_claims_ledger: root does not exist: {args.root}", file=sys.stderr)
        return 2

    ledger_path = args.ledger.resolve() if args.ledger else (root / "docs" / "design" / "claims_ledger.json")
    errors, ledger = _validate_structure(root, ledger_path)
    if errors:
        for err in errors:
            print(f"check_claims_ledger: {err}", file=sys.stderr)
        return 1

    if args.verify_mutants:
        only_ids = set(args.only) if args.only else None
        mut_errors = _verify_mutants(root, ledger, only_ids)
        if mut_errors:
            for err in mut_errors:
                print(f"check_claims_ledger: {err}", file=sys.stderr)
            return 1

    print(
        f"check_claims_ledger: OK ({len(ledger.get('claims', []))} claims verified"
        + (", including mutants)" if args.verify_mutants else ")")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
