"""Round 2: a negated rule stays `requirement` unless it announces a correction.

Review round 1 of the correction-over-rule fix found that running the
correction check first retypes plain negated rules, such as "The build
must not fail.", as `correction`: the detector counts "must not" as an
imperative signal and "not" as negation, which meets its two-signal
threshold. The narrowed rule: `correction` wins over `requirement` only
when the detector fires and the sentence announces a correction, through
a correction anchor (supersedes, no longer, the previous, instead,
actually), a prior-reference term, or a leading "No," or "Nope". A
requirement anchor (must not, cannot, fails if), negation, or
always/never is no announcement.

Same shipped paths as `test_typing_correction_over_rule.py`: `aelf
onboard` on a temp folder, `aelf-transcript-logger` plus `aelf
ingest-transcript` on a temp store, and `aelf export-obsidian` to read
each stored type back.

Each negated rule below carries a requirement keyword (must, mandatory,
required), so the shipped rules type it `requirement` before the
reorder. "You cannot push to main." and "The job fails if the cache is
cold." carry none and are typed `factual` there, so the negated rules
that use "cannot" and "fails if" here add a requirement keyword.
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

# Negated rules with no announcement, by the anchor they use.
ONBOARD_NEGATED_RULE: dict[str, str] = {
    "must_not": "The build must not fail.",
    "cannot": (
        "Reviews are mandatory: you cannot push to main if a check has "
        "not passed."
    ),
    "never": "Never commit the env file; it must stay local.",
}

TRANSCRIPT_NEGATED_RULE: dict[str, str] = {
    "must_not": "Secrets must not be logged.",
    "fails_if": (
        "The job fails if the cache is not warmed, so warming is mandatory."
    ),
}

# Negated rules that announce a correction, by the announcement. The two
# paths get different sentences: a transcript sentence whose content
# matches an onboarded belief is stored as that belief.
ONBOARD_ANNOUNCED_NEGATED_RULE: dict[str, str] = {
    "actually": (
        "Actually, the build must not fail on warnings, not just errors."
    ),
    "leading_no": "No, secrets must not be logged at all.",
    "prior_ref": "As we agreed, the build must not fail on warnings.",
}

TRANSCRIPT_ANNOUNCED_NEGATED_RULE: dict[str, str] = {
    "actually": (
        "Actually, secrets must not be logged, not even in debug builds."
    ),
    "leading_no": "No, the deploy must not run on Fridays.",
    "prior_ref": "As we agreed, the hook must not block the prompt.",
}

# Fixed corpus for the flip check: user-source requirement sentences on
# which the detector fires only the imperative and negation signals.
FLIP_CORPUS: tuple[str, ...] = (
    "Tests must not touch the network.",
    "The hook must not block the prompt.",
    "Agents must not commit to the default branch.",
    "The migration must not drop columns.",
    "Readers must not write to the store.",
    "The logger must not raise on bad input.",
    "CI must not cache secrets between runs.",
    "Builds must not depend on the wall clock.",
    "The parser must not read past the buffer.",
    "Releases must not skip the changelog.",
)

ONBOARD_SENTENCES: tuple[str, ...] = (
    *ONBOARD_NEGATED_RULE.values(),
    *ONBOARD_ANNOUNCED_NEGATED_RULE.values(),
)
TRANSCRIPT_PROMPTS: tuple[str, ...] = (
    *TRANSCRIPT_NEGATED_RULE.values(),
    *TRANSCRIPT_ANNOUNCED_NEGATED_RULE.values(),
    *FLIP_CORPUS,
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
            "session_id": "typing-correction-r2-session",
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
    root = _new_sandbox(tmp_path_factory.mktemp("typing_correction_r2"))
    _onboard(root, ONBOARD_SENTENCES)
    _log_and_ingest(root, TRANSCRIPT_PROMPTS)
    return _stored(root)


# ------------------------------------------------------------------ tests


@pytest.mark.parametrize("anchor", sorted(ONBOARD_NEGATED_RULE))
def test_onboard_negated_rule_stays_requirement(
    stored: list[tuple[str, str, str]], anchor: str
) -> None:
    sentence = ONBOARD_NEGATED_RULE[anchor]
    assert _type_of(stored, _ONBOARD_ORIGIN, sentence) == "requirement"


@pytest.mark.parametrize("anchor", sorted(TRANSCRIPT_NEGATED_RULE))
def test_transcript_negated_rule_stays_requirement(
    stored: list[tuple[str, str, str]], anchor: str
) -> None:
    sentence = TRANSCRIPT_NEGATED_RULE[anchor]
    assert _type_of(stored, _TRANSCRIPT_ORIGIN, sentence) == "requirement"


@pytest.mark.parametrize("announcement", sorted(ONBOARD_ANNOUNCED_NEGATED_RULE))
def test_onboard_announced_negated_rule_is_correction(
    stored: list[tuple[str, str, str]], announcement: str
) -> None:
    sentence = ONBOARD_ANNOUNCED_NEGATED_RULE[announcement]
    assert _type_of(stored, _ONBOARD_ORIGIN, sentence) == "correction"


@pytest.mark.parametrize(
    "announcement", sorted(TRANSCRIPT_ANNOUNCED_NEGATED_RULE)
)
def test_transcript_announced_negated_rule_is_correction(
    stored: list[tuple[str, str, str]], announcement: str
) -> None:
    sentence = TRANSCRIPT_ANNOUNCED_NEGATED_RULE[announcement]
    assert _type_of(stored, _TRANSCRIPT_ORIGIN, sentence) == "correction"


def test_flip_corpus_has_only_imperative_and_negation_signals() -> None:
    """The corpus fits the flip check's premise, so the check isn't vacuous."""
    from aelfrice.correction import detect_correction

    for sentence in FLIP_CORPUS:
        result = detect_correction(sentence)
        assert result.is_correction, sentence
        assert sorted(result.signals) == ["imperative", "negation"], (
            sentence,
            result.signals,
        )


def test_no_imperative_plus_negation_requirement_flips(
    stored: list[tuple[str, str, str]],
) -> None:
    flipped = {
        sentence: kind
        for sentence in FLIP_CORPUS
        if (kind := _type_of(stored, _TRANSCRIPT_ORIGIN, sentence))
        != "requirement"
    }
    assert not flipped, f"requirement sentences retyped: {flipped}"
