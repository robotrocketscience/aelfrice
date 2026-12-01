"""Command table, exit codes, and output shared by the tools.

Exit 0 on success, 1 when a check fails or an error occurs, and 2 when the
command line is wrong or a path is refused. argparse already exits 2 on a
bad command line; `UsageError` gives a handler the same exit.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import TextIO

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_USAGE = 2

Handler = Callable[[argparse.Namespace], int]


class UsageError(Exception):
    """A wrong command line or a refused path. The message names no path."""


def add_command(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],  # pyright: ignore[reportPrivateUsage]
    name: str,
    handler: Handler,
    help_text: str,
) -> argparse.ArgumentParser:
    """Add one command to the table, with `--json`."""
    parser = commands.add_parser(name, help=help_text, description=help_text)
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    parser.set_defaults(handler=handler)
    return parser


def run(parser: argparse.ArgumentParser, argv: Sequence[str] | None = None) -> int:
    """Parse argv, run the chosen command, and map `UsageError` to exit 2."""
    args = parser.parse_args(argv)
    handler: Handler = args.handler
    try:
        return handler(args)
    except UsageError as exc:
        print(f"{parser.prog}: {exc}", file=sys.stderr)
        return EXIT_USAGE


def emit(data: Mapping[str, object], as_json: bool, text: str, *, file: TextIO | None = None) -> None:
    """Print `data` as JSON, or `text` when JSON was not asked for, to `file` (stdout by default)."""
    print(json.dumps(data, sort_keys=True) if as_json else text, file=file or sys.stdout)
