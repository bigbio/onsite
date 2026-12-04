# CLI flags, not environment variables

No environment variable may alter localization scores, thresholds, or runtime behaviour.
Every user-facing setting is a typed CLI flag with a documented default and parse-time
validation so runs are reproducible from the command line alone.

- `std::env::var`, `std::env::var_os`, and `std::env::vars` are forbidden in live code
  (`crates/*/src`) and gated by `crates/onsite-cli/tests/structure.rs`.
- `std::env::args` is permitted only at CLI startup (`crates/onsite-cli/src/main.rs`) to
  normalize legacy single-dash flags (`-in`, `-id`, `-out`) before `clap` parsing.
