"""Import the census copy helper and live-store guard from `benchmarks/`.

The tools wrap these modules rather than copy them, so the byte copy and the
live-store checks exist once. The three modules import only the standard
library and each other.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.real_store_fire_census import copy_store, copy_token, guard  # noqa: E402

__all__ = ["REPO_ROOT", "copy_store", "copy_token", "guard"]
