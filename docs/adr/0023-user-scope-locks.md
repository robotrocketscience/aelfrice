# 0023 — User-scope locks

- **Status:** Accepted
- **Date:** 2026-11-20
- **Deciders:** @robotrocketscience

## Context

Each repository has its own store, so a lock lives in one repository's store. Some rules describe how the user works in every repository, and a rule locked in one repository is absent from every other (#1681).

## Decision

User-scope locks live in one user store that every repository reads.

- `aelf lock --user` is opt-in. It writes the lock to the user store, which has the same schema as a repository store. `AELFRICE_USER_DB` names that store, and `AELFRICE_DB` doesn't move it.
- Hooks open the user store read-only and only when it exists, so a read never creates it.
- User locks join the repository's locked set and take a capped share of the lock budget. Where a user lock nearly duplicates a repository lock, the repository lock wins.
- `aelf lock --promote-user <id>` copies a repository lock to the user store. It runs only from the CLI. On a duplicate it prints that nothing was added and exits 0.
- Each injected user lock carries a `scope="user"` attribute.
- A user store that exists but can't be read prints one warning, and the hook injects the repository locks alone.
- The benchmark, the eval harness, and wonder's gap analysis read repository locks only, so their results don't depend on the machine's user store.
- Text locked in both scopes gets a warning. No command moves a lock from one scope to the other.

## Alternatives considered

- **Lock each global rule in every repository:** rejected. Each new repository starts without the rule (#1681).
- **Move a lock between scopes:** rejected. Promotion copies the lock, and the repository lock stays until the user unlocks it.

## Consequences

- **Positive:** a rule about how the user works applies in every repository without copying.
- **Negative:** user locks compete with repository locks for one lock budget, and the same text can be locked in both scopes.
- **Neutral:** `aelf unlock`, `aelf delete`, `aelf retire`, and `aelf restore` take `--user` to act on the user store.
- **Not built:** the capped budget share is tracked in #1944 (PR #1971), and the both-scopes warning in #1947 (PR #1979). On main, user locks count against the same lock budget as repository locks with no cap of their own.
