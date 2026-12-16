"""A sentence that corrects and states a rule is typed `correction`.

Ruled 2026-11-29 ("Correction (recommended)"): when one new sentence both
corrects an earlier statement and states a rule, the fixed typing rules
give it the type `correction`, not `requirement`. A sentence that only
states a rule stays `requirement`, a sentence that only corrects stays
`correction`, and typing is byte-identical across two runs on the same
input.

Every test drives the shipped entry points as subprocesses on a temp
store, never a real one:

- onboarding: `aelf onboard <folder>` on a temp folder, with no API key
  and no host CLI on PATH, so it types through the fixed rules;
- transcript ingest: each prompt goes through `aelf-transcript-logger` as
  a `UserPromptSubmit` hook payload, then `aelf ingest-transcript
  <turns.jsonl>` runs, the command the logger spawns;
- read-back: `aelf export-obsidian <vault> --scope all`, which writes each
  belief's stored type into its note's front matter.

"Corrects" means the shipped correction detector flags the sentence, and
"states a rule" means it carries a requirement keyword such as "must" or
"requires". Each correct-plus-rule sentence below does both.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

# #1307: every test here spawns `aelf`, directly or through the module
# fixture, so each carries its own budget.
pytestmark = pytest.mark.timeout(300)

_BIN = Path(sys.executable).parent
_EXE = ".exe" if os.name == "nt" else ""
_AELF = _BIN / f"aelf{_EXE}"
_LOGGER = _BIN / f"aelf-transcript-logger{_EXE}"
_SUBPROCESS_TIMEOUT = 120

_ONBOARD_ORIGIN = "agent_inferred"
_TRANSCRIPT_ORIGIN = "user_transcript"

# Correct-plus-rule sentences, by phrasing.
ONBOARD_CORRECT_RULE: dict[str, str] = {
    "actually": (
        "Actually, the deploy script must run from the tools directory, "
        "not the repo root."
    ),
    "actually_requires": (
        "Actually, the release step requires a signed tag, not a plain one."
    ),
    "no_comma": "No, the config file must be the one in the repo root.",
    "instead": (
        "Instead, every upload must go to the staging bucket, not the "
        "public one."
    ),
}

TRANSCRIPT_CORRECT_RULE: dict[str, str] = {
    "no_actually": (
        "No, actually the deploy script must run from the repo root after all."
    ),
    "no_comma": (
        "No, the nightly job must write its logs to the archive volume, "
        "as we agreed."
    ),
    "instead": (
        "The nightly job must write its logs to the archive volume instead, "
        "not the root disk."
    ),
}

ONBOARD_RULE_ONLY: dict[str, str] = {
    "must": "The deploy script must run from the tools directory.",
    "mandatory": "A signed tag is mandatory for every release.",
}

TRANSCRIPT_RULE_ONLY: dict[str, str] = {
    "must": "Uploads must go to the staging bucket first.",
    "required_to": "Release builds are required to use the pinned compiler.",
}

ONBOARD_CORRECTION_ONLY: dict[str, str] = {
    "actually": (
        "Actually, the staging database is called stage-db-3, not stage-db-2."
    ),
    "instead": "Instead, the logs go to the archive volume, as we decided.",
}

TRANSCRIPT_CORRECTION_ONLY: dict[str, str] = {
    "no_actually": "No, actually the staging database is called stage-db-3.",
    "instead": (
        "Instead, the nightly job writes to the archive volume, as we agreed."
    ),
}

ONBOARD_SENTENCES: tuple[str, ...] = (
    *ONBOARD_CORRECT_RULE.values(),
    *ONBOARD_RULE_ONLY.values(),
    *ONBOARD_CORRECTION_ONLY.values(),
)
TRANSCRIPT_PROMPTS: tuple[str, ...] = (
    *TRANSCRIPT_CORRECT_RULE.values(),
    *TRANSCRIPT_RULE_ONLY.values(),
    *TRANSCRIPT_CORRECTION_ONLY.values(),
)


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
    body = "# Deploy notes\n\n" + "\n\n".join(sentences) + "\n"
    (corpus / "README.md").write_text(body, encoding="utf-8")
    _run(root, _AELF, "onboard", str(corpus))


def _log_and_ingest(root: Path, prompts: tuple[str, ...]) -> None:
    for prompt in prompts:
        payload = {
            "hook_event_name": "UserPromptSubmit",
            "prompt": prompt,
            "session_id": "typing-correction-session",
            "cwd": str(root),
        }
        _run(root, _LOGGER, stdin=json.dumps(payload))
    turns = root / "transcripts" / "turns.jsonl"
    assert turns.is_file(), "the transcript logger wrote no turns.jsonl"
    _run(root, _AELF, "ingest-transcript", str(turns))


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


def _build(root: Path) -> list[tuple[str, str, str]]:
    _new_sandbox(root)
    _onboard(root, ONBOARD_SENTENCES)
    _log_and_ingest(root, TRANSCRIPT_PROMPTS)
    return _stored(root)


@pytest.fixture(scope="module")
def stored(tmp_path_factory: pytest.TempPathFactory) -> list[tuple[str, str, str]]:
    return _build(tmp_path_factory.mktemp("typing_correction"))


# ------------------------------------------------------------------ tests


@pytest.mark.parametrize("phrasing", sorted(ONBOARD_CORRECT_RULE))
def test_onboard_correct_plus_rule_is_correction(
    stored: list[tuple[str, str, str]], phrasing: str
) -> None:
    sentence = ONBOARD_CORRECT_RULE[phrasing]
    assert _type_of(stored, _ONBOARD_ORIGIN, sentence) == "correction"


@pytest.mark.parametrize("phrasing", sorted(TRANSCRIPT_CORRECT_RULE))
def test_transcript_correct_plus_rule_is_correction(
    stored: list[tuple[str, str, str]], phrasing: str
) -> None:
    sentence = TRANSCRIPT_CORRECT_RULE[phrasing]
    assert _type_of(stored, _TRANSCRIPT_ORIGIN, sentence) == "correction"


@pytest.mark.parametrize("phrasing", sorted(ONBOARD_RULE_ONLY))
def test_onboard_rule_only_stays_requirement(
    stored: list[tuple[str, str, str]], phrasing: str
) -> None:
    sentence = ONBOARD_RULE_ONLY[phrasing]
    assert _type_of(stored, _ONBOARD_ORIGIN, sentence) == "requirement"


@pytest.mark.parametrize("phrasing", sorted(TRANSCRIPT_RULE_ONLY))
def test_transcript_rule_only_stays_requirement(
    stored: list[tuple[str, str, str]], phrasing: str
) -> None:
    sentence = TRANSCRIPT_RULE_ONLY[phrasing]
    assert _type_of(stored, _TRANSCRIPT_ORIGIN, sentence) == "requirement"


@pytest.mark.parametrize("phrasing", sorted(ONBOARD_CORRECTION_ONLY))
def test_onboard_correction_only_stays_correction(
    stored: list[tuple[str, str, str]], phrasing: str
) -> None:
    sentence = ONBOARD_CORRECTION_ONLY[phrasing]
    assert _type_of(stored, _ONBOARD_ORIGIN, sentence) == "correction"


@pytest.mark.parametrize("phrasing", sorted(TRANSCRIPT_CORRECTION_ONLY))
def test_transcript_correction_only_stays_correction(
    stored: list[tuple[str, str, str]], phrasing: str
) -> None:
    sentence = TRANSCRIPT_CORRECTION_ONLY[phrasing]
    assert _type_of(stored, _TRANSCRIPT_ORIGIN, sentence) == "correction"


def test_typing_is_byte_identical_across_two_fresh_stores(
    tmp_path: Path,
) -> None:
    first = _build(tmp_path / "first")
    second = _build(tmp_path / "second")
    expected = len(ONBOARD_SENTENCES) + len(TRANSCRIPT_PROMPTS)
    assert len(first) == expected, f"first store holds {len(first)} beliefs"

    def listing(rows: list[tuple[str, str, str]]) -> bytes:
        return "".join(f"{o}\t{t}\t{c}\n" for o, t, c in rows).encode("utf-8")

    assert listing(first) == listing(second)
