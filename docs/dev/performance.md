# Performance: speed, memory, resources

Speed has priority, never at the cost of numerical accuracy or determinism. See
`ARCHITECTURE.md` ("Documented differences from Python `onsite`") for the exact parity
guarantees and intentional differences guarded by `crates/onsite-cli/tests/parity.rs`.

## Measure first

Always benchmark `--release` builds (fat LTO, `codegen-units = 1`) and record wall time,
pure compute (`score_time`), throughput (PSMs/s), and peak RSS (`/usr/bin/time -l` on macOS
or `/usr/bin/time -v` on Linux).

## Speed

- Avoid allocations in per-spectrum and per-isoform inner loops; reuse buffers and pass slices.
- Parallelize at the PSM or spectrum level with `rayon`; avoid nested `par_iter` inside
  per-PSM scoring closures.
- Prefer contiguous sorted `Vec` + `partition_point` binary search over `HashMap` in hot loops.

## Memory and resources

- Decode mzML binary arrays only for the requested MS level (`Some(2)` by default) and bound
  zlib decompression (64 MiB cap per array).
- Honor `--threads` strictly; never spawn threads beyond the configured rayon pool.
- Write temporary replacement files atomically in the destination directory and remove them
  on completion or error.
- Perform zero network access at runtime.
