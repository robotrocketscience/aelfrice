"""The `aelf-commit-ingest` hook. It runs, exits 0, and stores nothing.

`aelf setup` installs this command as each repository's git `post-commit`
hook (#1698). The block that setup writes resolves the commit, skips a
commit that a rebase replays, and starts `aelf-commit-ingest --git-hook
<hash>` in the background. An older setup ran the same command as
an agent-host `PostToolUse:Bash` hook, which reads a JSON payload on stdin.

The command used to store the relation phrases in each commit message as
beliefs and edges. It no longer opens a store, on either entry point. The
hook stays installed and keeps its command line, so a later design can
give it a job without a reinstall.

Its one write is H11's `ran` line in the counters log, under the K10
setting. Each run looks up the store path with the resolver the other
hooks use, opens no store, and hands the path to
`feature_counters.begin_hook_run`, which writes the line beside that
path, runs the day's first trim, and never joins the store list. A run
whose store folder doesn't exist writes nothing.

Both entry points return 0, so a commit never fails because of this hook.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import IO, Final

from aelfrice.stream_encoding import ensure_utf8_streams, read_payload_text

GIT_HOOK_FLAG: Final[str] = "--git-hook"
"""The argument the git `post-commit` block passes before the commit hash."""


def _store_path() -> Path | None:
    """The store path for this run's counter line, with no store opened.

    `db_paths.db_path` from the working folder, the lookup the other
    hooks use. A `[store]` marker error, a folder that can't be read, or
    an in-memory store gives no path.
    """
    from aelfrice.db_paths import StoreMarkerError, db_path

    try:
        path = db_path()
    except (StoreMarkerError, OSError):
        return None
    if str(path) == ":memory:":
        return None
    return path


def _count_run(started: float) -> None:
    """Write H11's ran line beside the store (stage K10).

    `started` is read before this process first imports the counter
    module, so the store lookup and the import count in `counter_ms`.
    With no store path there is nothing to write beside, so the run
    stops before the counter module loads. Any error from counter code
    is dropped, so counting never changes the hook's exit code.
    """
    try:
        store_path = _store_path()
        if store_path is None:
            return
        from aelfrice import feature_counters

        run = feature_counters.begin_hook_run(
            "K10", started=started, store_path=store_path,
        )
        run.ran("H11")
        run.finish()
    except Exception:  # noqa: BLE001 - counting never changes the hook
        return


def main(
    *,
    stdin: IO[str] | None = None,
    stderr: IO[str] | None = None,
    argv: list[str] | None = None,
) -> int:
    """Hook entry point. Returns 0. Writes only H11's counters line.

    With `--git-hook`, git's `post-commit` block started it. Otherwise a
    host started it with a `PostToolUse` payload on stdin, which is read
    and dropped, so the host's write to the pipe completes.
    """
    started = time.perf_counter()
    args = sys.argv[1:] if argv is None else argv
    if GIT_HOOK_FLAG in args:
        _count_run(started)
        return 0
    sin = stdin if stdin is not None else sys.stdin
    serr = stderr if stderr is not None else sys.stderr
    ensure_utf8_streams((serr,))
    try:
        read_payload_text(sin, serr)
    except (OSError, ValueError):
        # An OSError from the read, or a ValueError from a stream that
        # is already closed, is dropped: the payload's text is never
        # used, and the hook returns 0 on every path.
        pass
    _count_run(started)
    return 0


if __name__ == "__main__":
    sys.exit(main())
