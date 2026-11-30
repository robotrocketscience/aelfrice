"""Round 4: "Nope" followed by a space announces; "Nope" inside a word doesn't.

Review round 2 ruled that a leading "Nope" counts as a correction
announcement when a space, a punctuation mark other than a hyphen, or
the end of the sentence follows it. Round 3 pinned "Nope," and
"Nope-free"; this file pins the two forms it left open:

- "Nope the build must not fail." types `correction`: a space after
  "Nope" counts.
- "Nopefree code must not ship, it is required." stays `requirement`:
  "Nope" running into a word doesn't count.

Both sentences carry a requirement keyword and fire two correction
detector signals (imperative and negation), so the announcement alone
decides between `correction` and `requirement`.

Same shipped paths as the earlier rounds: `aelf onboard` on a temp
folder, then `aelf export-obsidian` to read each stored type back.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

# #1307: every test here spawns `aelf` through the module fixture, so
# each carries its own budget.
pytestmark = pytest.mark.timeout(300)

_BIN = Path(sys.executable).parent
_EXE = ".exe" if os.name == "nt" else ""
_AELF = _BIN / f"aelf{_EXE}"
_SUBPROCESS_TIMEOUT = 120

_ONBOARD_ORIGIN = "agent_inferred"

NOPE_SPACE = "Nope the build must not fail."
NOPE_IN_WORD = "Nopefree code must not ship, it is required."


# ---------------------------------------------------------------- harness


def _new_sandbox(root: Path) -> Path:
    for sub in ("home", "db", "transcripts", "corpus", "vault"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def _env(root: Path) -> dict[str, str]:
    """A child environment built from nothing, store paths pinned to root.

    No API key is copied in, and PATH holds only this interpreter's
    scripts dir and the system dirs, so no installed `aelf` and no host
    CLI is reachable and onboarding types through the fixed rules.
    """
    env = {
        "HOME": str(root / "home"),
        "AELFRICE_DB": str(root / "db" / "memory.db"),
        "AELFRICE_USER_DB": str(root / "db" / "user.db"),
        "AELFRICE_TRANSCRIPTS_DIR": str(root / "transcripts"),
        "AELFRICE_CORE_GATE_BACKGROUND": "0",
        "PATH": os.pathsep.join([str(_BIN), "/usr/bin", "/bin"]),
    }
    for name in ("SYSTEMROOT", "TMPDIR", "TEMP", "TMP"):
        if name in os.environ:
            env[name] = os.environ[name]
    return env


def _run(
    root: Path, exe: Path, *args: str, stdin: str | None = None
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [str(exe), *args],
        env=_env(root),
        cwd=str(root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        input=stdin,
        timeout=_SUBPROCESS_TIMEOUT,
        check=False,
    )
    assert proc.returncode == 0, (
        f"{exe.name} {' '.join(args)} exited {proc.returncode}: "
        f"{proc.stderr.strip()}"
    )
    return proc


def _onboard(root: Path, sentences: tuple[str, ...]) -> None:
    corpus = root / "corpus"
    body = "# Build notes\n\n" + "\n\n".join(sentences) + "\n"
    (corpus / "README.md").write_text(body, encoding="utf-8")
    _run(root, _AELF, "onboard", str(corpus))


def _parse_note(text: str) -> tuple[dict[str, str], str]:
    """Split an exported note into front-matter scalars and its content."""
    assert text.startswith("---\n"), "note has no front matter"
    head, _, body = text[4:].partition("\n---\n")
    fields: dict[str, str] = {}
    for line in head.splitlines():
        key, sep, value = line.partition(": ")
        if sep and not line.startswith(" "):
            fields[key] = value.strip().strip('"')
    content = body.lstrip("\n").split("\n\n## Provenance", 1)[0]
    return fields, content


def _stored(root: Path) -> list[tuple[str, str, str]]:
    """(origin, type, content) per belief, read back through export-obsidian."""
    vault = root / "vault"
    _run(root, _AELF, "export-obsidian", str(vault), "--scope", "all")
    rows: list[tuple[str, str, str]] = []
    for note in sorted((vault / "aelfrice").glob("*.md")):
        fields, content = _parse_note(note.read_text(encoding="utf-8"))
        rows.append((fields.get("origin", ""), fields.get("type", ""), content))
    return sorted(rows)


def _type_of(rows: list[tuple[str, str, str]], origin: str, content: str) -> str:
    found = [t for o, t, c in rows if o == origin and c == content]
    assert len(found) == 1, (
        f"expected one {origin} belief with content {content!r}, "
        f"found {len(found)}; stored: {rows}"
    )
    return found[0]


@pytest.fixture(scope="module")
def stored(tmp_path_factory: pytest.TempPathFactory) -> list[tuple[str, str, str]]:
    root = _new_sandbox(tmp_path_factory.mktemp("typing_correction_r4"))
    _onboard(root, (NOPE_SPACE, NOPE_IN_WORD))
    return _stored(root)


# ------------------------------------------------------------------ tests


def test_onboard_nope_then_space_announces_correction(
    stored: list[tuple[str, str, str]],
) -> None:
    assert _type_of(stored, _ONBOARD_ORIGIN, NOPE_SPACE) == "correction"


def test_onboard_nope_inside_a_word_stays_requirement(
    stored: list[tuple[str, str, str]],
) -> None:
    assert _type_of(stored, _ONBOARD_ORIGIN, NOPE_IN_WORD) == "requirement"
