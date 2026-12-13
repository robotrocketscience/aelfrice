"""Unit + replay tests for `scripts/issue_creation_audit.py`."""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "issue_creation_audit.py"
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "issue_creation_audit"


def _load_module():
    spec = importlib.util.spec_from_file_location("issue_creation_audit", SCRIPT_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


audit = _load_module()


def test_extract_module_path():
    body = "Adds `src/aelfrice/foo_bar.py` and wires it."
    out = audit.extract(body)
    assert ("module_path", "src/aelfrice/foo_bar.py") in out


def test_extract_class_name():
    body = "## Acceptance\n- `class FooBar` exposing `rewrite()`."
    out = audit.extract(body)
    assert ("class_name", "FooBar") in out


def test_extract_file_path_test_and_doc():
    body = "Tests at tests/test_foo.py and spec at docs/foo.md."
    kinds = {kv for kv in audit.extract(body)}
    assert ("file_path", "tests/test_foo.py") in kinds
    assert ("file_path", "docs/foo.md") in kinds


def test_extract_api_symbol():
    body = "Exposes `Foo.bar(` for callers."
    out = audit.extract(body)
    assert ("api_symbol", "Foo.bar") in out


def test_extract_dedup():
    body = "src/aelfrice/x.py and again src/aelfrice/x.py and `class Foo` and `class Foo`."
    out = audit.extract(body)
    assert sum(1 for k, _ in out if k == "module_path") == 1
    assert sum(1 for k, _ in out if k == "class_name") == 1


def test_extract_strips_refs_section():
    body = (
        "## Acceptance\n\n"
        "- New module `src/aelfrice/foo.py`.\n\n"
        "## Refs\n\n"
        "- Parent: see `src/aelfrice/parent_module.py`\n"
    )
    out = audit.extract(body)
    paths = {v for k, v in out if k == "module_path"}
    assert "src/aelfrice/foo.py" in paths
    assert "src/aelfrice/parent_module.py" not in paths


def test_extract_strips_out_of_scope_section():
    body = (
        "## Acceptance\n\n- `class Foo`.\n\n"
        "## Out of scope\n\n- Existing `class Bar` is not touched here.\n"
    )
    out = {v for k, v in audit.extract(body) if k == "class_name"}
    assert "Foo" in out
    assert "Bar" not in out


def test_extract_ignores_lowercase_class_name():
    body = "uses `class foo`"
    out = audit.extract(body)
    assert not any(k == "class_name" for k, _ in out)


def test_hit_hash_stable_across_order():
    a = audit.hit_hash(["a", "b", "c"])
    b = audit.hit_hash(["c", "a", "b"])
    assert a == b


def test_render_includes_marker_and_hash():
    out = audit.render(["x"])
    assert audit.COMMENT_MARKER_PREFIX in out
    assert "hits:" in out
    assert "audit-ack" in out


def test_render_bullets_match_hits():
    out = audit.render(["alpha", "beta"])
    assert "  - alpha" in out
    assert "  - beta" in out


@pytest.mark.timeout(30)
def test_main_emits_nothing_on_clean_body(tmp_path: Path):
    body = tmp_path / "body.md"
    body.write_text("Plain prose with no module paths or class names.\n")
    result = subprocess.run(
        ["python3", str(SCRIPT_PATH), "--body-file", str(body), "--main-ref", "HEAD"],
        capture_output=True, text=True, cwd=REPO_ROOT, check=False,
            timeout=30,
)
    assert result.returncode == 0
    assert result.stdout == ""


def _resolve_main_ref() -> str:
    for ref in ("origin/main", "github/main", "main"):
        r = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", ref],
            capture_output=True, text=True, cwd=REPO_ROOT, check=False,
            timeout=30,
        )
        if r.returncode == 0:
            return ref
    return "HEAD"


def _git_in(repo: Path, *args: str) -> None:
    subprocess.run(
        [
            "git",
            "-c", "user.name=Test",
            "-c", "user.email=test@example.com",
            "-c", "commit.gpgsign=false",
            *args,
        ],
        capture_output=True,
        text=True,
        cwd=repo,
        check=True,
        timeout=30,
    )


@pytest.mark.timeout(30)
def test_replay_issue_521_surfaces_known_artifacts(tmp_path: Path):
    """Regression: the audit script must surface the known #433 artifacts when re-run against #521's body."""
    fixture = FIXTURES / "issue_521_body.md"
    assert fixture.is_file(), f"missing fixture {fixture}"

    # Build a self-contained git tree matching #433's shipped surface so the
    # frozen verbatim fixture replays on every checkout without depending on
    # origin/main or removed modules.
    repo = tmp_path / "repo"
    (repo / "src" / "aelfrice").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "docs").mkdir()
    (repo / "src" / "aelfrice" / "vocab_bridge.py").write_text(
        "class VocabBridge:\n    def rewrite(self, query, store):\n        return query\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_vocab_bridge.py").write_text(
        "def test_vocab_bridge():\n    assert True\n",
        encoding="utf-8",
    )
    (repo / "docs" / "feature-hrr-vocab-bridge.md").write_text(
        "# HRR Vocabulary Bridge\n",
        encoding="utf-8",
    )
    _git_in(repo, "init")
    _git_in(repo, "add", ".")
    _git_in(repo, "commit", "-m", "feat: add vocab_bridge substrate (#433)")

    result = subprocess.run(
        ["python3", str(SCRIPT_PATH), "--body-file", str(fixture), "--main-ref", "HEAD"],
        capture_output=True, text=True, cwd=repo, check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "src/aelfrice/vocab_bridge.py" in out
    assert "VocabBridge" in out
    assert "tests/test_vocab_bridge.py" in out
    assert "docs/feature-hrr-vocab-bridge.md" in out


@pytest.mark.timeout(30)
def test_surfaces_shipped_artifacts_against_head(tmp_path: Path):
    """Live-repo check: the audit script surfaces modules and classes shipped on HEAD."""
    body = tmp_path / "body.md"
    body.write_text(
        "Adds `src/aelfrice/store.py` with `class MemoryStore` and `tests/test_issue_creation_audit.py`.\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        ["python3", str(SCRIPT_PATH), "--body-file", str(body), "--main-ref", "HEAD"],
        capture_output=True, text=True, cwd=REPO_ROOT, check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "src/aelfrice/store.py" in out
    assert "MemoryStore" in out
    assert "tests/test_issue_creation_audit.py" in out


@pytest.mark.timeout(30)
def test_no_false_positive_on_unrelated_module(tmp_path: Path):
    body = tmp_path / "body.md"
    body.write_text("Adds `src/aelfrice/this_module_will_not_ever_exist_zzz_123.py`.\n")
    main_ref = _resolve_main_ref()
    result = subprocess.run(
        ["python3", str(SCRIPT_PATH), "--body-file", str(body), "--main-ref", main_ref],
        capture_output=True, text=True, cwd=REPO_ROOT, check=False,
            timeout=30,
)
    assert result.returncode == 0
    assert result.stdout == ""
