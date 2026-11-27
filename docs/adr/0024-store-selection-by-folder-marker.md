# 0024 — Store selection by folder marker

- **Status:** Accepted
- **Date:** 2026-10-22
- **Deciders:** @robotrocketscience

## Context

[ADR 0003](0003-project-context-repo-identity-convention.md) keys a store on the git common directory: every worktree of one repository shares one store and one identity. One repository can hold projects that need separate memory (#1796).

## Decision

A `[store]` table in `.aelfrice.toml` gives a folder its own store. This amends ADR 0003 for folders that carry the table.

- `path` names the directory that holds `memory.db`. A value that ends in `.db` is an error, so each store owns its folder.
- A relative `path` resolves inside each worktree, so each worktree gets its own store. `path = "git:<name>"` puts the store at `<git-common-dir>/aelfrice/stores/<name>/memory.db`, shared by every worktree of the repository.
- Resolution order: `AELFRICE_DB`, then the nearest `[store]` marker, then the git repository store, then the global store.
- The marker search walks up from the working directory, stops at the git work-tree root, and never reads the home directory. Inside a work tree, a nearer `.aelfrice.toml` that has no `[store]` table is passed over. Outside a work tree, only the nearest `.aelfrice.toml` counts.
- A relative-path store takes its identity from the marker folder. A `git:<name>` store takes its identity from the git common directory and the name, so every worktree computes the same value.
- `aelf status` and `aelf doctor` print the rule that chose the store.
- Hooks resolve the store from the process working directory, not from the working directory in the host payload (#1630).
- `aelf store split` copies the beliefs whose source file sits under a marker folder into that folder's store. It's a dry run unless you pass `--apply`, and it skips locked and retired beliefs.

## Alternatives considered

- **One store per repository only:** the ADR 0003 convention. Rejected for repositories that hold separate projects.
- **Nearest `.aelfrice.toml` of any kind wins:** rejected. An unrelated config in a subfolder would send a marked folder's beliefs to the shared store.
- **Resolve hooks from the payload working directory:** rejected. The two haven't diverged in practice, and moving only some consumers to the payload one split a turn across two stores (#1630).
- **A `path` that names a `.db` file:** rejected. Two stores in one folder would share an identity file and a turn log.

## Consequences

- **Positive:** folders in one repository can keep separate memory, and the status commands say which rule chose the store.
- **Negative:** one repository can hold several store identities, which ADR 0003 assumed it couldn't.
- **Neutral:** ADR 0003 stays unedited. The README index records the amendment.
- **Known gap:** `aelf status` and `aelf locked` create a store file where none exists, including at a missing marker path. #2025 tracks the fix.
