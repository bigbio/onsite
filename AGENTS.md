# Onsite agent instructions

## Code comments

- Do not add short single-line `//` comments to live Rust code (`crates/*/src`).
- Doc comments (`///`, `//!`) are fine, for example to document public APIs, physical constants,
  or scientific citations (`[cite:key]`).
- Put design decisions and their rationale in commit messages and pull request descriptions,
  not in inline code comments.

## Rules by task

Read the page that matches the task before starting it.

| Page | Use when |
|---|---|
| [`docs/dev/bug-prevention.md`](docs/dev/bug-prevention.md) | editing any Rust code, fixing a bug, adding a flag |
| [`docs/dev/clean-logs.md`](docs/dev/clean-logs.md) | adding or changing stderr output, warnings, errors |
| [`docs/dev/performance.md`](docs/dev/performance.md) | touching a hot path or a structure that scales with spectra or PSMs |
| [`docs/dev/scientific-citations.md`](docs/dev/scientific-citations.md) | writing docs or doc comments that credit prior work |
| [`docs/dev/parameters-and-constants.md`](docs/dev/parameters-and-constants.md) | adding a flag, threshold, default, or physical constant |
| [`docs/dev/cli-flags-not-env-vars.md`](docs/dev/cli-flags-not-env-vars.md) | adding a setting or switch, or code that reads `std::env` |
| [`docs/dev/mass-spec-correctness.md`](docs/dev/mass-spec-correctness.md) | masses, tolerances, modifications, theoretical spectra, decoys, readers |
| [`docs/dev/structure-checks.md`](docs/dev/structure-checks.md) | a structure test fails or a module is added or split |

## Enforcement

These rules are checked by tests, not only by review: `crates/onsite-cli/tests/structure.rs`
checks that every page above exists and is listed here, and fails the build when a rule is
broken. See [`CONTRIBUTING.md`](CONTRIBUTING.md) for how to work with them and
[`ARCHITECTURE.md`](ARCHITECTURE.md) for the crate map and data flow.
