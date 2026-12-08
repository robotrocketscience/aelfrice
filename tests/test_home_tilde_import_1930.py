"""Tests for #1930: lazy home resolution when $HOME starts with ~."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest


_MODULES_WITH_HOME_PATHS = (
    "aelfrice",
    "aelfrice.auto_install",
    "aelfrice.cli",
    "aelfrice.db_paths",
    "aelfrice.doctor",
    "aelfrice.host_codex",
    "aelfrice.lifecycle",
    "aelfrice.mcp_cleanup",
    "aelfrice.pre_issue_create_hook",
    "aelfrice.setup",
    "aelfrice.telemetry",
    "aelfrice.temporal_spine",
    "aelfrice.transcript_logger",
)


def _clean_env(home_value: str) -> dict[str, str]:
    env = {
        k: v for k, v in os.environ.items()
        if k not in ("AELFRICE_DB", "AELFRICE_USER_DB", "AELFRICE_TRANSCRIPTS_DIR", "CODEX_HOME")
    }
    env["HOME"] = home_value
    env["USERPROFILE"] = home_value
    env["AELF_NO_UPDATE_CHECK"] = "1"
    env["AELFRICE_NO_AUTO_INSTALL"] = "1"
    return env


@pytest.mark.timeout(60)
@pytest.mark.parametrize("home_value", ["~/sandbox", "~"])
def test_importing_modules_never_crashes_when_home_starts_with_tilde(
    tmp_path: Path, home_value: str,
) -> None:
    """None of the CLI/hook modules calls Path.home() eagerly at import (#1930)."""
    imports = "; ".join(f"import {mod}" for mod in _MODULES_WITH_HOME_PATHS)
    proc = subprocess.run(
        [sys.executable, "-c", imports],
        cwd=tmp_path,
        env=_clean_env(home_value),
        capture_output=True,
        text=True,
        timeout=50,
    )
    assert proc.returncode == 0, (
        f"import failed with HOME={home_value!r}:\n"
        f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
    )


@pytest.mark.timeout(60)
@pytest.mark.parametrize("home_value", ["~/sandbox", "~"])
def test_store_and_transcript_paths_defined_when_home_starts_with_tilde(
    tmp_path: Path, home_value: str,
) -> None:
    """Outside git with HOME=~..., store and transcript paths resolve cleanly."""
    script = (
        "import json\n"
        "from aelfrice import db_paths, transcript_logger\n"
        "sel = db_paths.resolve_store()\n"
        "print(json.dumps({\n"
        "  'rule': sel.rule,\n"
        "  'db_path': str(sel.path),\n"
        "  'default_db_dir': str(db_paths.DEFAULT_DB_DIR),\n"
        "  'user_db_path': str(db_paths.user_db_path()),\n"
        "  'transcripts_dir': str(transcript_logger.transcripts_dir()),\n"
        "  'legacy_transcripts': str(transcript_logger.LEGACY_TRANSCRIPTS_DIR),\n"
        "}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=_clean_env(home_value),
        capture_output=True,
        text=True,
        timeout=50,
    )
    assert proc.returncode == 0, proc.stderr
    import json

    data = json.loads(proc.stdout)
    assert data["rule"] == "global"
    assert data["default_db_dir"] == os.path.join(home_value, ".aelfrice")
    assert data["db_path"] == os.path.join(home_value, ".aelfrice", "memory.db")
    assert data["user_db_path"] == os.path.join(
        home_value, ".aelfrice", "user", "memory.db",
    )
    assert data["legacy_transcripts"] == os.path.join(
        home_value, ".aelfrice", "transcripts",
    )
    assert data["transcripts_dir"] == data["legacy_transcripts"]


@pytest.mark.timeout(60)
@pytest.mark.parametrize("home_value", ["~/sandbox", "~"])
def test_doctor_codex_runs_without_crashing_when_home_starts_with_tilde(
    tmp_path: Path, home_value: str,
) -> None:
    """`aelf doctor --host codex` runs cleanly even when HOME starts with ~."""
    codex_dir = tmp_path / "codex"
    codex_dir.mkdir()
    env = _clean_env(home_value)
    env["CODEX_HOME"] = str(codex_dir)
    proc = subprocess.run(
        [sys.executable, "-m", "aelfrice.cli", "doctor", "--host", "codex"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=50,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.mark.timeout(60)
def test_doctor_codex_fallback_home_when_home_is_tilde(tmp_path: Path) -> None:
    """Even with CODEX_HOME unset and HOME='~', resolve_codex_home does not crash."""
    script = (
        "from aelfrice.cli import main\n"
        "rc = main(['doctor', '--host', 'codex'])\n"
        "print('RC=' + str(rc))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=_clean_env("~"),
        capture_output=True,
        text=True,
        timeout=50,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "RC=0" in proc.stdout


def test_lazy_module_attributes_support_backward_compat_and_monkeypatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Backward-compatible module names remain readable and monkeypatchable."""
    from aelfrice import cli, db_paths, transcript_logger

    monkeypatch.delenv("AELFRICE_USER_DB", raising=False)
    custom_db_dir = tmp_path / "custom_db"
    custom_tx_dir = tmp_path / "custom_tx"
    monkeypatch.setattr(db_paths, "DEFAULT_DB_DIR", custom_db_dir)
    monkeypatch.setattr(transcript_logger, "LEGACY_TRANSCRIPTS_DIR", custom_tx_dir)

    assert cli.DEFAULT_DB_DIR == custom_db_dir
    assert db_paths.DEFAULT_DB_DIR == custom_db_dir
    assert db_paths.user_db_path() == custom_db_dir / "user" / "memory.db"
    assert transcript_logger.LEGACY_TRANSCRIPTS_DIR == custom_tx_dir
