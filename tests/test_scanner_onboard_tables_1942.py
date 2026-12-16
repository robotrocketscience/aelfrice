"""#1942 Amendment T: strip markdown pipe tables during onboard doc scanning.

`extract_filesystem` / `_split_paragraphs` strips markdown pipe-table blocks
(header + GFM delimiter row + contiguous pipe rows) while preserving prose
paragraphs above and below tables, inline pipes in prose, and code fences
containing `|`.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from aelfrice.classification import check_onboard_candidates, start_onboard_session
from aelfrice.scanner import (
    _split_paragraphs,  # pyright: ignore[reportPrivateUsage]
    extract_filesystem,
    scan_repo,
)
from aelfrice.store import MemoryStore


def test_pipe_table_between_prose_paragraphs_is_stripped() -> None:
    prose_above = "The retrieval pipeline uses BM25 over an FTS5 virtual table."
    prose_below = "Feedback events update the Beta-Bernoulli posterior on each belief."
    doc = (
        f"{prose_above}\n\n"
        "| Command | Description | Scope |\n"
        "|---|---|---|\n"
        "| `/aelf:lock` | Locks a belief as ground truth. | Global |\n"
        "| `/aelf:search` | Searches active beliefs by keyword. | Store |\n"
        "| `/aelf:status` | Reports store counts and selection rule. | Store |\n\n"
        f"{prose_below}\n"
    )
    assert _split_paragraphs(doc) == [prose_above, prose_below]


def test_aligned_multi_row_pipe_table_is_stripped() -> None:
    prose_above = "Latency percentiles are measured across warm store queries."
    prose_below = "Cold-start latency remains bounded by SQLite page cache warmup."
    doc = (
        f"{prose_above}\n\n"
        "| Metric | P50 | P95 | Unit |\n"
        "|:-------|----:|:---:|------|\n"
        "| search |  12 |  28 | ms   |\n"
        "| inject |   8 |  19 | ms   |\n"
        "| status |   4 |   9 | ms   |\n\n"
        f"{prose_below}\n"
    )
    assert _split_paragraphs(doc) == [prose_above, prose_below]


def test_header_and_separator_only_and_single_column_tables_are_stripped() -> None:
    prose = "Configuration keys are validated before opening the store connection."
    doc = (
        f"{prose}\n\n"
        "| EmptyColA | EmptyColB |\n"
        "| :--- | ---: |\n\n"
        "| SingleCol |\n"
        "| --- |\n"
        "| row one |\n"
        "| row two |\n"
    )
    assert _split_paragraphs(doc) == [prose]


def test_no_outer_pipes_gfm_table_is_stripped() -> None:
    prose_above = "Each edge type controls how belief links propagate during walks."
    prose_below = "Default readers ignore onboard-authored edges until explicitly enabled."
    doc = (
        f"{prose_above}\n\n"
        "Edge | Meaning | Writer\n"
        "--- | ---: | :---\n"
        "RELATES_TO | Same topic | onboard\n"
        "SUPPORTS | Evidence link | onboard\n\n"
        f"{prose_below}\n"
    )
    assert _split_paragraphs(doc) == [prose_above, prose_below]


def test_indented_pipe_table_is_stripped() -> None:
    prose_above = "Nested documentation sections may indent tables under list items."
    prose_below = "Both indented and unindented tables should be excluded from candidates."
    doc = (
        f"{prose_above}\n\n"
        "   | Flag | Default |\n"
        "   | --- | --- |\n"
        "   | dry_run | false |\n\n"
        f"{prose_below}\n"
    )
    assert _split_paragraphs(doc) == [prose_above, prose_below]


def test_prose_immediately_adjacent_to_table_without_blank_lines_survives() -> None:
    prose_above = "The parameters below control retry backoff in the worker."
    prose_below = "Values above sixty seconds are clamped to the configured ceiling."
    doc = (
        f"{prose_above}\n"
        "| Parameter | Default |\n"
        "| --- | --- |\n"
        "| base_delay | 2s |\n"
        "| max_delay | 60s |\n"
        f"{prose_below}\n"
    )
    assert _split_paragraphs(doc) == [prose_above, prose_below]


def test_prose_with_pipe_immediately_after_outer_piped_table_survives() -> None:
    prose_below = "Session hooks fire on startup|resume|clear|compact|fork events."
    doc = (
        "| Hook | Trigger |\n"
        "|---|---|\n"
        "| SessionStart | startup |\n"
        f"{prose_below}\n"
    )
    assert _split_paragraphs(doc) == [prose_below]


def test_prose_containing_pipes_without_table_separator_survives() -> None:
    p1 = "Codex support handles startup|resume|clear|compact|fork session hooks."
    p2 = "Use `| col | col |` syntax in markdown docs; bitwise `a | b` stays prose."
    p3 = "Choose mode A | mode B before running the migration.\n---"
    doc = f"{p1}\n\n{p2}\n\n{p3}\n"
    assert _split_paragraphs(doc) == [p1, p2, p3]


def test_atx_heading_with_pipe_does_not_eat_adjacent_lines() -> None:
    prose = "The ingestion pipeline tracks provenance across all filesystem extractors."
    doc = (
        "## Phase 1 | Ingestion Overview\n"
        "| Col1 | Col2 |\n"
        "| --- | --- |\n"
        "| val1 | val2 |\n\n"
        f"{prose}\n"
    )
    assert _split_paragraphs(doc) == ["## Phase 1 | Ingestion Overview", prose]

    heading_then_sep = (
        "## Phase 1 | Ingestion Overview\n"
        "| --- | --- |\n\n"
        f"{prose}\n"
    )
    paragraphs = _split_paragraphs(heading_then_sep)
    assert any(p.startswith("## Phase 1 | Ingestion Overview") for p in paragraphs)
    assert prose in paragraphs


def test_code_fence_containing_pipes_inside_prose_is_not_corrupted() -> None:
    doc = (
        "Run the pipeline verification command:\n"
        "```bash\n"
        "cat results.log | grep PASS | wc -l\n"
        "| col1 | col2 |\n"
        "| --- | --- |\n"
        "```\n"
        "and confirm every stage exits zero before tagging a release."
    )
    paragraphs = _split_paragraphs(doc)
    assert len(paragraphs) == 1
    assert "Run the pipeline verification command:" in paragraphs[0]
    assert "confirm every stage exits zero" in paragraphs[0]
    assert "grep PASS" not in paragraphs[0]
    assert "| col1 |" not in paragraphs[0]


def test_code_fence_with_table_adjacent_to_real_table_and_prose() -> None:
    prose_above = "Fenced markdown examples must not break nearby table stripping."
    prose_below = "Real prose after both the code block and the table stays intact."
    doc = (
        f"{prose_above}\n\n"
        "```markdown\n"
        "| Inside | Fence |\n"
        "| --- | --- |\n"
        "| secret | value |\n"
        "```\n"
        "| Outside | Table |\n"
        "| :--- | ---: |\n"
        "| row1 | 100 |\n"
        "| row2 | 200 |\n\n"
        f"{prose_below}\n"
    )
    assert _split_paragraphs(doc) == [prose_above, prose_below]


def test_extract_filesystem_scan_repo_and_onboard_skip_pipe_tables(
    tmp_path: Path,
) -> None:
    prose_above = (
        "The memory store persists beliefs in SQLite with WAL mode enabled."
    )
    prose_below = (
        "Locked beliefs are always injected before keyword-matched L1 beliefs."
    )
    prose_with_fence = (
        "Inspect the command pipeline before running:\n"
        "```sh\n"
        "aelf status | head -n 20\n"
        "```\n"
        "and confirm the active store path matches the repository."
    )
    (tmp_path / "README.md").write_text(
        f"# Architecture Notes\n\n"
        f"{prose_above}\n\n"
        "| Layer | Purpose | Persistence |\n"
        "|:------|:--------|------------:|\n"
        "| L0    | Ground-truth locked rules | Permanent |\n"
        "| L1    | Extracted factual claims  | Decaying  |\n"
        "| L2.5  | Entity index matches      | Derived   |\n\n"
        f"{prose_with_fence}\n\n"
        f"{prose_below}\n",
        encoding="utf-8",
    )

    candidates = extract_filesystem(tmp_path)
    texts = [c.text for c in candidates]
    assert len(texts) == 3
    assert prose_above in texts
    assert prose_below in texts
    assert any("Inspect the command pipeline" in t for t in texts)
    assert not any("| Layer |" in t or "| L0" in t or "|:------" in t for t in texts)

    store = MemoryStore(":memory:")
    try:
        check = check_onboard_candidates(store, tmp_path)
        assert check.n_new == 3
        session = start_onboard_session(
            store, tmp_path, now="2099-01-01T00:00:00Z",
        )
        session_texts = [s.text for s in session.sentences]
        assert session_texts == texts

        scan_store = MemoryStore(":memory:")
        try:
            result = scan_repo(scan_store, tmp_path, now="2099-01-01T00:00:00Z")
            assert result.inserted >= 2
            stored = [
                b.content
                for bid in scan_store.list_belief_ids()
                if (b := scan_store.get_belief(bid)) is not None
            ]
            assert prose_above in stored
            assert prose_below in stored
            assert not any("| Layer |" in c or "| L0" in c for c in stored)
        finally:
            scan_store.close()
    finally:
        store.close()


@pytest.mark.timeout(5)
def test_strip_tables_linear_time_on_large_table_and_pipes() -> None:
    prose = "Real prose paragraph that must survive even after a huge table."
    rows = "\n".join(f"| col_{i} | val_{i} |" for i in range(20_000))
    doc = f"| H1 | H2 |\n| --- | --- |\n{rows}\n\n{prose}\n"
    assert _split_paragraphs(doc) == [prose]
