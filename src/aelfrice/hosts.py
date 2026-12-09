"""The agent hosts aelfrice installs into, and the default one (#1812).

`aelf setup`, `unsetup`, `uninstall`, and `doctor` take `--host`, and the
code behind them branches on its value. Before #1812 each parser spelled
the choices and the default itself, and each branch compared against a
string literal, so adding a host meant finding every copy. This module
holds the one copy. A host is added by naming it here and giving each
per-host table in the CLI and the hooks an entry for it.

A leaf module on purpose: it imports only `typing`, so the hook entry
points can read it without loading the installer or the store.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import IO, Final, cast

CLAUDE_HOST: Final[str] = "claude"
CODEX_HOST: Final[str] = "codex"
ANTIGRAVITY_HOST: Final[str] = "antigravity"

DEFAULT_HOST: Final[str] = CLAUDE_HOST
"""The host every `--host` option defaults to. Changing it changes what a
bare `aelf setup` installs, so it stays `claude`."""

SUPPORTED_HOSTS: Final[tuple[str, ...]] = (
    CLAUDE_HOST,
    CODEX_HOST,
    ANTIGRAVITY_HOST,
)
"""Every value `--host` accepts, in the order help text lists them."""


def resolve_hook_host(
    argv: Sequence[str] | None = None,
    *,
    stdin: IO[str] | None = None,
    host: str | None = None,
) -> str:
    """Resolve ``--host`` from an explicit override, *argv*, or ``sys.argv[1:]``."""
    if host is not None:
        if host not in SUPPORTED_HOSTS:
            raise SystemExit(2)
        return host
    import sys  # noqa: PLC0415

    raw_argv = (
        list(argv)
        if argv is not None
        else (sys.argv[1:] if stdin is None else [])
    )
    if not raw_argv:
        return DEFAULT_HOST
    import argparse  # noqa: PLC0415

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--host", choices=SUPPORTED_HOSTS, default=DEFAULT_HOST)
    if argv is None:
        ns, _ = parser.parse_known_args(raw_argv)
    else:
        ns = parser.parse_args(raw_argv)
    return cast(str, ns.host)


def host_of(args: object) -> str:
    """The host an argparse namespace names, or the default when it has none.

    Internal callers build namespaces by hand, and some omit `host`; those
    have always meant the default host.
    """
    return cast(str, getattr(args, "host", DEFAULT_HOST))
