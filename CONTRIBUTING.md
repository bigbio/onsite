# Contributing to onsite (Rust workspace)

## Build and test

```bash
cargo build --release --workspace
cargo test --release --workspace
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo fmt --all -- --check
```

To build the optional native Python extension (`onsite_rs`, `abi3-py39`):

```bash
cd crates/onsite-py
maturin develop --release
pytest tests/
```

## Rules

The rules for contributors, human or agent, are in [`AGENTS.md`](AGENTS.md), which lists one
page per kind of task under [`docs/dev/`](docs/dev/). Read the page that matches your change
before starting. Structure tests in `crates/onsite-cli/tests/structure.rs` enforce these rules
automatically in CI; each check is described in
[`docs/dev/structure-checks.md`](docs/dev/structure-checks.md). The crate map and data flow
are in [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Pull requests

- Keep each pull request focused on a single coherent change.
- Any change to scoring, localization, FLR, speed, or peak memory needs before/after evidence
  on a reference dataset in the pull request description.
- Design decisions and their rationale belong in the commit message and pull request
  description, not in inline `//` code comments.

## Citations

Credit prior work as described in
[`docs/dev/scientific-citations.md`](docs/dev/scientific-citations.md) using keys registered
in `docs/citations.yaml`.
