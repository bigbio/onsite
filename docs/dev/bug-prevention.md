# Bug prevention

## Before writing code

1. Find the existing behaviour first: inspect all callers, formats (`idParquet`, `idXML`,
   `mzIdentML`), and algorithms (`ascore`, `phosphors`, `lucxor`, `all`, `decoy-flr`).
2. For a bug fix, write a failing regression test first whose name states the invariant in
   plain words.

## While writing code

- No `.unwrap()` or `.expect()` in live code (`crates/*/src`). Return a typed error naming the
  file, scan, or flag, or use `let ... else` / `match`.
- No silent fallbacks on malformed input. Reject invalid parameters up front and reject
  truncated or corrupted files cleanly.
- Floats: always sort with `f64::total_cmp`, never `partial_cmp().unwrap()`. Guard against
  `NaN`, `Inf`, empty spectra, zero intensities, and `ln(0)`.
- Integer widths: scan numbers, charges, and indices from files are untrusted. Use checked or
  saturating arithmetic and cap unbounded allocations.
- Determinism: results must not depend on thread count, `HashMap` iteration order, or rayon
  scheduling. Sort deterministically and preserve input order when writing.

## Before committing

```bash
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --release --workspace
```
