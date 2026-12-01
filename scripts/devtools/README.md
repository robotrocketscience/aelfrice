# Developer tools

Tested command-line tools for jobs otherwise scripted by hand. Run each tool by its absolute path. `--help` lists its commands, and nothing changes without `--write`. The tools run on macOS and Linux only: the path guard reads the account database for the real home, and `pinned.py` uses the POSIX `.venv/bin` layout and `flock`.
[`pinned.py`](pinned.py) runs a command with the test suite's environment pins, and `_lib/paths.py` holds the path guard that every tool shares.
