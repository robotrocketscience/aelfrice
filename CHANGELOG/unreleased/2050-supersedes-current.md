### Fixed

- **Compute current beliefs from `SUPERSEDES` and guard cycles ([#2050](https://github.com/robotrocketscience/aelfrice/issues/2050)).** A belief is current when it is live (`valid_to` unset) and no other live belief reaches it by a `SUPERSEDES` path of length one or more; a locked belief counts as reached only by a live locked belief, and a path from a belief back to itself does not supersede it. The `aelf resolve` command breaks same-class ties by lock before recency (`_by_lock`), prints `refused: A B (reason)` and exits `0` without writing edges or audit rows when a loser is locked or a cycle would close, and skips multi-hop `SUPERSEDES` paths in both finders. In addition, `aelfrice` refuses `SUPERSEDES` edges that close a cycle in `insert_edge` and returns `False`. Finally, `aelf doctor` prints a `supersession` section with cycle, multi-superseded-by-current, and unlocked-reaches-locked counts without changing its exit code.

  - On by default: yes (runs automatically on every resolve, edge insert, wonder dispatch, and doctor check).
  - Reached from the hook path: no.
  - Measured on: synthetic unit and CLI stores in `tests/test_supersedes_current_2050.py`; no latency benchmark run.
  - Precision: not a classification feature.
