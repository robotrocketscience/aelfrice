"""Linear-time guarantees for sentence extraction and fence stripping (#1987, #1994)."""
from __future__ import annotations

import pytest

from aelfrice.extraction import CODE_FENCE_RE, sentence_forms, strip_code_fences


@pytest.mark.timeout(5)
def test_unclosed_code_fences_linear_time_1994() -> None:
    text = ("```x\n" * 80_000) + "A genuine rule statement survives cleanly."
    forms = sentence_forms(text)
    assert any("genuine rule statement" in form.holed for form in forms)


@pytest.mark.timeout(5)
def test_blank_line_runs_linear_time_1987() -> None:
    assert sentence_forms("\n" * 300_000) == []
    # Horizontal/non-newline table matching keeps blank lines intact so a bare
    # "No." before a table does not join onto the paragraph after the table.
    sample = "No.\n\n| col1 | col2 |\n\nAlways run tests before merging."
    assert [form.holed for form in sentence_forms(sample)] == [
        "Always run tests before merging."
    ]


def test_table_row_pattern_does_not_span_blank_lines_1987() -> None:
    text = (
        "First real requirement must survive before pipes.\n\n"
        "| col1 | `code_span` |\n\n"
        "Second real requirement must survive after pipes.\n"
    )
    assert [form.holed for form in sentence_forms(text)] == [
        "First real requirement must survive before pipes.",
        "Second real requirement must survive after pipes.",
    ]


def test_strip_code_fences_matches_code_fence_regex_differential() -> None:
    samples = [
        "",
        "Plain paragraph with no fences at all.",
        "```python\nx = 1\n```\nAfter closed block.",
        "   ```sh\necho hi\n   ```   \nIndented up to three spaces.",
        "    ```py\nx = 2\n    ```\nFour-space indent stays prose.",
        "```md\n```python\nnested info string stays body\n```\nClosing after info string.",
        "```py\r\nx = 1\r\n```\r\nCRLF fence block.",
        "```\n```\nEmpty block.",
        "First prose.\n```py\nunclosed tail without closer",
        "```py\na = 1\n```\nMiddle prose.\n```js\nb = 2\n```\nEnd prose.",
        "Prose mentioning ``` in the middle.\n```py\nbody\n```\nTail.",
        "| h1 | h2 |\n| --- | --- |\n| a | b |\n\nValid rule follows table.",
    ]
    for sample in samples:
        assert strip_code_fences(sample, " ") == CODE_FENCE_RE.sub(" ", sample)
