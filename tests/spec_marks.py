"""Markers that tie a test to a row of `docs/design/intended_behavior.md`.

`@spec("IB-NN")` names the row a test checks. A row the shipped code does
not meet yet also carries `@unmet(issue=N, reason="...")`: a strict
expected failure whose reason starts with the open issue's number. The test
stays green while the behavior is missing, fails the run once the behavior
lands, and the fixing PR removes the marker and the allowlist entry.

`raises=AssertionError` makes the expected failure narrow. Only the test's
own assertion counts as the known failure; an import error, a missing
console script, or a failed setup step fails the run instead of hiding
behind the marker. `tests/test_xfail_issue_policy.py` checks how both
markers are used.
"""
from __future__ import annotations

import pytest


def spec(row_id: str) -> pytest.MarkDecorator:
    """Mark a test as the check for one row of the intended-behavior page."""
    return pytest.mark.spec(row_id)


def unmet(issue: int, reason: str) -> pytest.MarkDecorator:
    """Mark a spec test as a strict expected failure tracked by `issue`."""
    return pytest.mark.xfail(
        strict=True, raises=AssertionError, reason=f"#{issue}: {reason}",
    )
