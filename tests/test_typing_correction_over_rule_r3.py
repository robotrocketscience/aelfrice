"""Round 3: the leading "No" / "Nope" announcement, pinned.

Review round 2 of the correction-over-rule fix ruled how a leading "No"
or "Nope" announces a correction:

- A leading "No" counts only when a punctuation mark (comma, period,
  exclamation mark, semicolon, colon) follows it. "No secrets ..." is a
  rule that starts with the word, not an announcement.
- "Nope" counts only when a space, a punctuation mark other than a
  hyphen, or the end of the sentence follows it. "Nope-free" doesn't
  count.

A rule sentence the detector flags is typed `correction` only when it
carries an announcement, and stays `requirement` otherwise. Every
sentence below carries a requirement keyword (must, required).

Same shipped paths as the earlier rounds: `aelf onboard` on a temp
folder, `aelf-transcript-logger` plus `aelf ingest-transcript` on a temp
store, and `aelf export-obsidian` to read each stored type back. The two
paths get different sentences, because a transcript sentence whose
content matches an onboarded belief is stored as that belief.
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

# Rules that open with "No" or "Nope" but announce nothing.
ONBOARD_UNANNOUNCED: dict[str, str] = {
    "no_secrets": "No secrets go in logs, so redaction is mandatory.",
    "no_secrets_flagged": (
        "No secrets may be logged; redaction must not be skipped."
    ),
    "nope_free": "Nope-free code must not ship, it is required.",
}

TRANSCRIPT_UNANNOUNCED: dict[str, str] = {
    "no_tokens": "No tokens go in commits, so a scan is mandatory.",
    "no_tokens_flagged": (
        "No tokens may be committed; the scan must not be skipped."
    ),
    "nope_free": "Nope-free names must not ship, it is required.",
}

# Rules announced by a leading "No" plus punctuation, or "Nope".
ONBOARD_ANNOUNCED: dict[str, str] = {
    "no_period": "No. You must not push to main.",
    "no_bang": "No! The build must not fail.",
    "nope_comma": "Nope, the build must not fail.",
}

# Transcript ingest preserves bare "No." and "No!" onto the following rule
# (#2066), matching the onboarding path's classification.
TRANSCRIPT_ANNOUNCED: dict[str, str] = {
    "no_period": "No. Releases must not skip the changelog.",
    "no_bang": "No! The deploy must not run on Fridays.",
    "no_semicolon": "No; the job must not run twice.",
    "no_colon": "No: the cache must not be shared.",
    "nope_comma": "Nope, the hook must not block the prompt.",
}

ONBOARD_SENTENCES: tuple[str, ...] = (
    *ONBOARD_UNANNOUNCED.values(),
    *ONBOARD_ANNOUNCED.values(),
)
TRANSCRIPT_PROMPTS: tuple[str, ...] = (
    *TRANSCRIPT_UNANNOUNCED.values(),
    *TRANSCRIPT_ANNOUNCED.values(),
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
    body = "# Build notes\n\n" + "\n\n".join(sentences) + "\n"
    (corpus / "README.md").write_text(body, encoding="utf-8")
    _run(root, _AELF, "onboard", str(corpus))


def _log_and_ingest(root: Path, prompts: tuple[str, ...]) -> None:
    for prompt in prompts:
        payload = {
            "hook_event_name": "UserPromptSubmit",
            "prompt": prompt,
            "session_id": "typing-correction-r3-session",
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


@pytest.fixture(scope="module")
def stored(tmp_path_factory: pytest.TempPathFactory) -> list[tuple[str, str, str]]:
    root = _new_sandbox(tmp_path_factory.mktemp("typing_correction_r3"))
    _onboard(root, ONBOARD_SENTENCES)
    _log_and_ingest(root, TRANSCRIPT_PROMPTS)
    return _stored(root)


# ------------------------------------------------------------------ tests


@pytest.mark.parametrize("case", sorted(ONBOARD_UNANNOUNCED))
def test_onboard_unannounced_no_rule_stays_requirement(
    stored: list[tuple[str, str, str]], case: str
) -> None:
    sentence = ONBOARD_UNANNOUNCED[case]
    assert _type_of(stored, _ONBOARD_ORIGIN, sentence) == "requirement"


@pytest.mark.parametrize("case", sorted(TRANSCRIPT_UNANNOUNCED))
def test_transcript_unannounced_no_rule_stays_requirement(
    stored: list[tuple[str, str, str]], case: str
) -> None:
    sentence = TRANSCRIPT_UNANNOUNCED[case]
    assert _type_of(stored, _TRANSCRIPT_ORIGIN, sentence) == "requirement"


@pytest.mark.parametrize("case", sorted(ONBOARD_ANNOUNCED))
def test_onboard_leading_no_announced_rule_is_correction(
    stored: list[tuple[str, str, str]], case: str
) -> None:
    sentence = ONBOARD_ANNOUNCED[case]
    assert _type_of(stored, _ONBOARD_ORIGIN, sentence) == "correction"


@pytest.mark.parametrize("case", sorted(TRANSCRIPT_ANNOUNCED))
def test_transcript_leading_no_announced_rule_is_correction(
    stored: list[tuple[str, str, str]], case: str
) -> None:
    sentence = TRANSCRIPT_ANNOUNCED[case]
    assert _type_of(stored, _TRANSCRIPT_ORIGIN, sentence) == "correction"
