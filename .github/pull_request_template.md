## What and why

<!-- What the change does and the reason for it. -->

## Results changed?

- [ ] No: localizations, scores, FLR curves, and output files are unchanged.
- [ ] Yes: describe the change below with datasets, parameters, and before/after numbers.

## Checklist

### Rust workspace & bindings

- [ ] `cargo fmt --all -- --check` passes (workspace and `crates/onsite-py`).
- [ ] `cargo clippy --locked --workspace --all-targets -- -D warnings` passes.
- [ ] `cargo test --release --workspace --locked` passes (including `structure` and `parity` tests).
- [ ] `ONSITE_TEST_DATA=data pytest crates/onsite-py/tests` passes if bindings or core/io changed.
- [ ] No `.unwrap()` / `.expect()`, print macros, or `std::env::var` reads in live code.
- [ ] New algorithms carry verified citations in `docs/citations.yaml`.
- [ ] No site identifiers (local user paths or hostnames) in committed files.
- [ ] `ARCHITECTURE.md` and `AGENTS.md` updated if crates or dev docs changed.

### Python package

- [ ] `pytest` passes for Python `onsite` changes.
- [ ] Code formatting / lint checks pass for modified Python modules.
