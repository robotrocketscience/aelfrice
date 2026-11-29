### Fixed

- **The post-compaction rebuild block no longer repeats the locks the session-start block shows ([#2024](https://github.com/robotrocketscience/aelfrice/issues/2024)).** The session-start block shows, names, or counts every lock, and the rebuild block repeats none of the locks it shows. The block keeps the recent turns only while the session-start block leaves room for them. The `UserPromptSubmit` checkpoint's rebuild log rows gain `n_already_shown`, and `aelf rebuild` is unchanged.
