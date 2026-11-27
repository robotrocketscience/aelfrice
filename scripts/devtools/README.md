# Developer tools

Tested command-line tools for jobs otherwise scripted by hand. Run each tool by its absolute path. `--help` lists its commands, and nothing changes without `--write`.
[`pinned.py`](pinned.py) runs a command with the test suite's environment pins, and `_lib/paths.py` holds the path guard that every tool shares.
