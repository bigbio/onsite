//! Command-line entrypoint for `onsite` PTM site localization.
//!
//! Exposes `ascore`, `phosphors`, `lucxor`, `all`, and `decoy-flr` subcommands with
//! typed CLI validation, drop-in compatibility with legacy `-in`/`-id`/`-out` flags, and
//! a single structured stderr logger controlled by `--quiet` and `--verbose`.

mod commands;
mod logging;

use std::path::PathBuf;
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
    Ascore {
        #[arg(short = 'i', long = "in-file", alias = "in")]
        in_file: PathBuf,
        #[arg(short = 'd', long = "id-file", alias = "id")]
        id_file: PathBuf,
        #[arg(short = 'o', long = "out-file", alias = "out")]
        out_file: PathBuf,
        #[arg(long = "fragment-mass-tolerance", default_value_t = 0.05)]
        fragment_mass_tolerance: f64,
        #[arg(long = "fragment-mass-unit", value_enum, default_value_t = TolUnit::Da)]
        fragment_mass_unit: TolUnit,
        #[arg(long = "threads", default_value_t = 1)]
        threads: usize,
        #[arg(long = "add-decoys", default_value_t = false)]
        add_decoys: bool,
        #[arg(long = "compute-all-scores", default_value_t = false)]
        compute_all_scores: bool,
    },
    /// Phosphorylation site localization using PhosphoRS [cite:taus2011_phosphors].
    Phosphors {
        #[arg(short = 'i', long = "in-file", alias = "in")]
        in_file: PathBuf,
        #[arg(short = 'd', long = "id-file", alias = "id")]
        id_file: PathBuf,
        #[arg(short = 'o', long = "out-file", alias = "out")]
        out_file: PathBuf,
        #[arg(long = "fragment-mass-tolerance", default_value_t = 0.05)]
        fragment_mass_tolerance: f64,
        #[arg(long = "fragment-mass-unit", value_enum, default_value_t = TolUnit::Da)]
        fragment_mass_unit: TolUnit,
        #[arg(long = "threads", default_value_t = 1)]
        threads: usize,
        #[arg(long = "add-decoys", default_value_t = false)]
        add_decoys: bool,
        #[arg(long = "compute-all-scores", default_value_t = false)]
        compute_all_scores: bool,
    },
    /// Modification site localization with FLR using LucXor / LuciPHOr2 [cite:fermin2013_luciphor] [cite:fermin2015_luciphor2].
    Lucxor {
        #[arg(short = 'i', long = "input-spectrum", alias = "in-file", alias = "in")]
        input_spectrum: PathBuf,
        #[arg(short = 'd', long = "input-id", alias = "id-file", alias = "id")]
        input_id: PathBuf,
        #[arg(short = 'o', long = "output", alias = "out-file", alias = "out")]
        output: PathBuf,
        #[arg(long = "fragment-method", value_enum, default_value_t = FragMethodArg::Cid)]
        fragment_method: FragMethodArg,
        #[arg(long = "fragment-mass-tolerance", default_value_t = 0.5)]
        fragment_mass_tolerance: f64,
        #[arg(long = "fragment-mass-unit", value_enum, default_value_t = TolUnit::Da)]
        fragment_mass_unit: TolUnit,
        #[arg(long = "min-mz", default_value_t = 150.0)]
        min_mz: f64,
        #[arg(long = "target-modifications")]
        target_modifications: Vec<String>,
        #[arg(long = "neutral-losses")]
        neutral_losses: Vec<String>,
        #[arg(long = "decoy-mass", default_value_t = 79.966331)]
        decoy_mass: f64,
        #[arg(long = "max-charge-state", default_value_t = 5)]
        max_charge_state: i32,
        #[arg(long = "max-peptide-length", default_value_t = 40)]
        max_peptide_length: usize,
        #[arg(long = "max-num-perm", default_value_t = 16384)]
        max_num_perm: usize,
        #[arg(long = "modeling-score-threshold")]
        modeling_score_threshold: Option<f64>,
        #[arg(long = "scoring-threshold", default_value_t = 0.0)]
        scoring_threshold: f64,
        #[arg(long = "min-num-psms-model", default_value_t = 50)]
        min_num_psms_model: usize,
        #[arg(long = "threads", default_value_t = 1)]
        threads: usize,
        #[arg(long = "seed", default_value_t = 42)]
        seed: u64,
        #[arg(long = "disable-split-by-charge", default_value_t = false)]
        disable_split_by_charge: bool,
        #[arg(long = "add-decoys", default_value_t = false)]
        add_decoys: bool,
        #[arg(long = "compute-all-scores", default_value_t = false)]
        compute_all_scores: bool,
    },
    /// Run AScore, PhosphoRS, and LucXor in memory (single mzML load) and merge results.
    All {
        #[arg(short = 'i', long = "in-file", alias = "in")]
        in_file: PathBuf,
        #[arg(short = 'd', long = "id-file", alias = "id")]
        id_file: PathBuf,
        #[arg(short = 'o', long = "out-file", alias = "out")]
        out_file: PathBuf,
        #[arg(long = "fragment-mass-tolerance", default_value_t = 0.05)]
        fragment_mass_tolerance: f64,
        #[arg(long = "fragment-mass-unit", value_enum, default_value_t = TolUnit::Da)]
        fragment_mass_unit: TolUnit,
        #[arg(long = "fragment-method", value_enum, default_value_t = FragMethodArg::Cid)]
        fragment_method: FragMethodArg,
        #[arg(long = "threads", default_value_t = 1)]
        threads: usize,
        #[arg(long = "add-decoys", default_value_t = false)]
        add_decoys: bool,
        #[arg(long = "modeling-score-threshold")]
        modeling_score_threshold: Option<f64>,
        #[arg(long = "min-num-psms-model", default_value_t = 50)]
        min_num_psms_model: usize,
        #[arg(long = "seed", default_value_t = 42)]
        seed: u64,
    },
    /// Compute unified pAla decoy-amino-acid global FLR across AScore, PhosphoRS, and LucXor [cite:ramsbottom2022_ptm_flr].
    #[command(name = "decoy-flr")]
    DecoyFlr {
        #[arg(long = "ascore")]
        ascore: Option<PathBuf>,
        #[arg(long = "phosphors")]
        phosphors: Option<PathBuf>,
        #[arg(long = "lucxor")]
        lucxor: Option<PathBuf>,
        #[arg(
            long = "q-value-threshold",
            default_value_t = 0.01,
            allow_hyphen_values = true
        )]
        q_value_threshold: f64,
        #[arg(long = "flr-threshold", default_value_t = 0.05)]
        flr_threshold: f64,
        #[arg(long = "no-collapse", default_value_t = false)]
        no_collapse: bool,
        #[arg(long = "out-prefix")]
        out_prefix: Option<String>,
    },
}

/// Rewrite legacy single-dash multi-character flags (`-in`, `-id`, `-out`) to GNU long flags
/// so existing Python `onsite` invocations work unchanged.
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
        Commands::Ascore {
            in_file,
            id_file,
            out_file,
            fragment_mass_tolerance,
            fragment_mass_unit,
            threads,
            add_decoys,
            compute_all_scores,
        } => commands::run_ascore(CommonArgs {
            in_file,
            id_file,
            out_file,
            fragment_mass_tolerance,
            fragment_mass_unit,
            threads,
            add_decoys,
            compute_all_scores,
        }),
        Commands::Phosphors {
            in_file,
            id_file,
            out_file,
            fragment_mass_tolerance,
            fragment_mass_unit,
            threads,
            add_decoys,
            compute_all_scores,
        } => commands::run_phosphors(CommonArgs {
            in_file,
            id_file,
            out_file,
            fragment_mass_tolerance,
            fragment_mass_unit,
            threads,
            add_decoys,
            compute_all_scores,
        }),
        Commands::Lucxor {
            input_spectrum,
            input_id,
            output,
            fragment_method,
            fragment_mass_tolerance,
            fragment_mass_unit,
            min_mz,
            target_modifications,
            neutral_losses,
            decoy_mass,
            max_charge_state,
            max_peptide_length,
            max_num_perm,
            modeling_score_threshold,
            scoring_threshold,
            min_num_psms_model,
            threads,
            seed,
            disable_split_by_charge,
            add_decoys,
            compute_all_scores,
        } => commands::run_lucxor(LucxorArgs {
            input_spectrum,
            input_id,
            output,
            fragment_method,
            fragment_mass_tolerance,
            fragment_mass_unit,
            min_mz,
            target_modifications,
            neutral_losses,
            decoy_mass,
            max_charge_state,
            max_peptide_length,
            max_num_perm,
            modeling_score_threshold,
            scoring_threshold,
            min_num_psms_model,
            threads,
            seed,
            disable_split_by_charge,
            add_decoys,
            compute_all_scores,
        }),
        Commands::All {
            in_file,
            id_file,
            out_file,
            fragment_mass_tolerance,
            fragment_mass_unit,
            fragment_method,
            threads,
            add_decoys,
            modeling_score_threshold,
            min_num_psms_model,
            seed,
        } => commands::run_all(AllArgs {
            in_file,
            id_file,
            out_file,
            fragment_mass_tolerance,
            fragment_mass_unit,
            fragment_method,
            threads,
            add_decoys,
            modeling_score_threshold,
            min_num_psms_model,
            seed,
        }),
        Commands::DecoyFlr {
            ascore,
            phosphors,
            lucxor,
            q_value_threshold,
            flr_threshold,
            no_collapse,
            out_prefix,
        } => commands::run_decoy_flr(DecoyFlrArgs {
            ascore,
            phosphors,
            lucxor,
            q_value_threshold,
            flr_threshold,
            no_collapse,
            out_prefix,
        }),
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse_from(normalize_legacy_args());
    logging::init(logging::level_from_flags(cli.quiet, cli.verbose));
    match dispatch(cli.command) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            log::error!(target: "onsite", "{err}");
            ExitCode::FAILURE
        }
    }
}
