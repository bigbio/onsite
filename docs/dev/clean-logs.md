# Clean logs

`onsite` writes diagnostic logs to stderr, localization outputs to files, and the `decoy-flr`
summary table to stdout (so `--quiet` still prints the report for pipelines).

## System

- All stderr output goes through the `log` facade (`log::info!`, `log::warn!`, `log::debug!`,
  `log::error!`).
- `crates/onsite-cli/src/logging.rs` installs one locked stderr logger.
- `println!`, `eprintln!`, `print!`, `eprint!`, and `dbg!` are forbidden in live code
  (`crates/*/src`) and rejected by `crates/onsite-cli/tests/structure.rs`.
- `--quiet` (`-q`) restricts output to warnings and errors; `--verbose` (`-v`) enables debug
  lines.

## Format

Every line carries elapsed seconds, level, stage target, and message:

```text
[    0.1s] INFO  input: loaded 6764 spectra in 0.102 s
[    0.2s] INFO  summary: AScore complete: total=152 processed=152 ...
[    0.2s] ERROR onsite: --fragment-mass-tolerance must be finite and > 0
```

- Never log inside per-spectrum or per-PSM loops; aggregate counters and log once per stage.
- Errors name the offending flag or path and exit non-zero without dumping Rust `Debug` traces.
