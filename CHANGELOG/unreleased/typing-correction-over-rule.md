### Fixed

- **A sentence that corrects something and also states a rule is typed `correction`.** The fixed typing rules checked for a requirement keyword such as "must" or "requires" before they ran the correction detector, so a sentence such as "Actually, the deploy script must run from the tools directory, not the repo root." was typed `requirement`. The correction detector now runs first, so that sentence is typed `correction`. A sentence that only states a rule is still `requirement`, and a sentence that only corrects is still `correction`. The correction detector's thresholds don't change. The ingest classifier version moves from 1.0.0 to 1.1.0, so new ingest log rows show which rules typed them. This release doesn't retype beliefs that are already in a store.

  - To upgrade, you don't need to do anything.
  - On by default: yes. The rules type every sentence from transcript ingest, and every sentence that `aelf onboard` types from a shell. `/aelf:onboard` types with the host's subagents instead.
  - Reached from the hook path: yes. The transcript logger hook starts `aelf ingest-transcript`, which types each sentence through these rules.
