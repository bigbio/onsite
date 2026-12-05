# Parameters and constants

Every non-test constant in `onsite` is explicitly typed, documented with `///`, and scoped as
narrowly as possible:

- **Physical constants** (monoisotopic masses, proton, water, neutral-loss masses) live once
  in `crates/onsite-core/src/chemistry.rs` with unit suffixes where applicable and their source
  (CODATA / OpenMS / Unimod) in their `///` doc comment.
- **Format constants** (PSI-MS / Unimod accessions, column names, metadata hint keys) live
  beside the reader/writer that uses them.
- **Algorithm constants** (window sizes, maximum depth, bandwidth multipliers) are named
  `const`s grouped at the top of the algorithm module with unit suffixes (`_MZ`, `_DA`, `_PPM`,
  `_BYTES`).
- **Parameters** (tolerances, fragment method, thread counts, FLR thresholds) are typed CLI
  flags with defaults declared once in `clap` / `Default` and validated at startup.
- Never use `static mut` or mutable global state to pass parameters.
