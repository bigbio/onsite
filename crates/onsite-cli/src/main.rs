//! Command-line entrypoint for `onsite` PTM site localization.
//!
//! Exposes `ascore`, `phosphors`, `lucxor`, `all`, and `decoy-flr` subcommands with
//! typed CLI validation, drop-in compatibility with legacy `-in`/`-id`/`-out` flags, and
//! a single structured stderr logger controlled by `--quiet` and `--verbose`.

mod commands;
mod logging;

use std::process::ExitCode;

use clap::{Parser, Subcommand, ValueEnum};

use commands::{AllArgs, CommonArgs, DecoyFlrArgs, LucxorArgs};

#[derive(Parser, Debug)]
#[command(
    name = "onsite",
    version,
    about = "Fast pure-Rust PTM site localization (AScore, PhosphoRS, LucXor/LuciPHOr2, decoy-AA FLR)"
)]
struct Cli {
    /// Suppress info logs; emit only warnings and errors.
    #[arg(long = "quiet", short = 'q', global = true, default_value_t = false)]
    quiet: bool,
    /// Enable debug-level diagnostic logging.
    #[arg(long = "verbose", short = 'v', global = true, default_value_t = false)]
    verbose: bool,
    /// Legacy alias for `--verbose` kept for compatibility with Python `onsite`.
    #[arg(long = "debug", global = true, default_value_t = false, hide = true)]
    debug: bool,
    #[command(subcommand)]
    command: Commands,
}

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TolUnit {
    #[value(name = "Da", alias = "da")]
    Da,
    #[value(name = "ppm", alias = "PPM")]
    Ppm,
}

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FragMethodArg {
    #[value(name = "CID", alias = "cid")]
    Cid,
    #[value(name = "HCD", alias = "hcd")]
    Hcd,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Phosphorylation site localization using AScore [cite:beausoleil2006_ascore].
    Ascore(CommonArgs),
    /// Phosphorylation site localization using PhosphoRS [cite:taus2011_phosphors].
    Phosphors(CommonArgs),
    /// Modification site localization with FLR using LucXor / LuciPHOr2 [cite:fermin2013_luciphor] [cite:fermin2015_luciphor2].
    Lucxor(LucxorArgs),
    /// Run AScore, PhosphoRS, and LucXor in memory (single mzML load) and merge results.
    All(AllArgs),
    /// Compute unified pAla decoy-amino-acid global FLR across AScore, PhosphoRS, and LucXor [cite:ramsbottom2022_ptm_flr].
    #[command(name = "decoy-flr")]
    DecoyFlr(DecoyFlrArgs),
}

/// Rewrite legacy single-dash multi-character flags (`-in`, `-id`, `-out`) to GNU long flags
/// for compatibility with existing CLI scripts.
fn normalize_legacy_args() -> Vec<String> {
    let mut past_sep = false;
    std::env::args()
        .map(|a| {
            if past_sep {
                return a;
            }
            if a == "--" {
                past_sep = true;
                return a;
            }
            if a == "-in" {
                "--in-file".to_string()
            } else if let Some(rest) = a.strip_prefix("-in=") {
                format!("--in-file={rest}")
            } else if a == "-id" {
                "--id-file".to_string()
            } else if let Some(rest) = a.strip_prefix("-id=") {
                format!("--id-file={rest}")
            } else if a == "-out" {
                "--out-file".to_string()
            } else if let Some(rest) = a.strip_prefix("-out=") {
                format!("--out-file={rest}")
            } else {
                a
            }
        })
        .collect()
}

fn dispatch(command: Commands) -> Result<(), Box<dyn std::error::Error>> {
    match command {
        Commands::Ascore(args) => commands::run_ascore(args),
        Commands::Phosphors(args) => commands::run_phosphors(args),
        Commands::Lucxor(args) => commands::run_lucxor(args),
        Commands::All(args) => commands::run_all(args),
        Commands::DecoyFlr(args) => commands::run_decoy_flr(args),
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse_from(normalize_legacy_args());
    logging::init(logging::level_from_flags(
        cli.quiet,
        cli.verbose || cli.debug,
    ));
    match dispatch(cli.command) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            log::error!(target: "onsite", "{err}");
            ExitCode::FAILURE
        }
    }
}
