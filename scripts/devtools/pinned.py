#!/usr/bin/env python3
"""Run a command with the test suite's environment pins.

`pinned env` prints the pinned environment. `pinned run ... -- CMD` prints
the environment and the command, and with `--write` runs CMD with HOME, the
aelfrice store variables, the uv install targets, the host config folders,
and git's config all under `ROOT/NAME/home`, the kill switches set, and the
working folder under the root. `_lib/env.py` lists every pin. A write run
holds `ROOT/NAME/pinned.lock` while CMD runs, so a second write run with the
same name exits 2 instead of sharing the folders.

Usage:
    pinned.py env --root DIR [--name N] [--tree TREE] [--keep VAR]... [--json]
    pinned.py run --root DIR [--name N] [--tree TREE] [--cwd PATH] [--keep VAR]...
                  [--write | --dry-run] [--json] -- CMD...

Output shows the pinned values and PATH, and only the names of the
variables passed through from the caller, so no caller secret is printed. A
write run prints it on stderr, so stdout carries only the child's output.

Exit 0 on success, 1 when the child exits non-zero or can't start, 2 on a
wrong command line, a refused path, or a Python older than 3.12.
"""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

if sys.version_info < (3, 12):  # noqa: UP036 (the shebang can find an older python3)
    print("pinned: needs Python 3.12 or newer; run it with the repo's .venv/bin/python", file=sys.stderr)
    sys.exit(2)

from _lib import cli, env, paths  # noqa: E402


def _build(args: argparse.Namespace) -> env.Pinned:
    root = paths.allowed_root(args.root)
    tree = Path(os.path.realpath(args.tree)) if args.tree else None
    return env.build(root, args.name, os.environ, tree=tree, cwd=args.cwd, keep=args.keep)


def _text(pinned: env.Pinned) -> str:
    lines = [f"{k}={pinned.env[k]}" for k in sorted(pinned.pins)]
    lines += [f"PATH={pinned.env['PATH']}", f"cwd={pinned.cwd}"]
    return "\n".join(lines)


def _env(args: argparse.Namespace) -> int:
    pinned = _build(args)
    cli.emit(env.report(pinned), args.json, _text(pinned))
    return cli.EXIT_OK


def _run(args: argparse.Namespace) -> int:
    command: list[str] = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        raise cli.UsageError("run needs a command after --")
    pinned = _build(args)
    if not args.write:
        cli.emit(
            {**env.report(pinned), "command": command, "write": False},
            args.json,
            f"{_text(pinned)}\nwould run: {shlex.join(command)}",
        )
        return cli.EXIT_OK
    cli.emit(
        {**env.report(pinned), "command": command, "write": True},
        args.json,
        f"{_text(pinned)}\nrunning: {shlex.join(command)}",
        file=sys.stderr,
    )
    try:
        env.make_folders(pinned)
        held = env.lock(pinned)
        try:
            code = subprocess.run(command, env=pinned.env, cwd=pinned.cwd, check=False).returncode
        finally:
            os.close(held)
    except OSError as exc:
        print(f"pinned: could not start the command ({type(exc).__name__})", file=sys.stderr)
        return cli.EXIT_FAIL
    print(f"pinned: child exited {code}", file=sys.stderr)
    return cli.EXIT_OK if code == 0 else cli.EXIT_FAIL


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", help=f"allowed root (default: ${paths.ROOT_ENV})")
    parser.add_argument("--name", default=env.DEFAULT_NAME, help="subfolder of the root for this run")
    parser.add_argument("--tree", help="source tree whose .venv/bin goes first on PATH")
    parser.add_argument("--keep", action="append", default=[], metavar="VAR",
                        help="pass a stripped AELF*, AELFRICE_*, or CLAUDE_CODE_* variable through")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pinned", description="Run a command with the test suite's environment pins.")
    commands = parser.add_subparsers(required=True, metavar="COMMAND")
    env_command = cli.add_command(commands, "env", _env, "print the pinned environment")
    _common(env_command)
    env_command.set_defaults(cwd=None)
    run = cli.add_command(commands, "run", _run, "run a command with the pinned environment")
    _common(run)
    run.add_argument("--cwd", help="working folder for the child, under the root")
    mode = run.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="run the command")
    mode.add_argument("--dry-run", action="store_true", help="print what would run (the default)")
    run.add_argument("command", nargs=argparse.REMAINDER, help="-- CMD...")
    return cli.run(parser, argv)


if __name__ == "__main__":
    sys.exit(main())
