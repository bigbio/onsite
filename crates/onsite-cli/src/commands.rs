//! Subcommand implementations for the `onsite` CLI.
//!
//! Each handler validates flags up front, loads spectra and identifications, invokes the
//! corresponding `onsite-core` batch pipeline, writes results in the requested format, and
//! logs stage timings and summaries through the `log` facade.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use onsite_core::ascore::{run_ascore_batch, run_ascore_batch_in_place, AScoreConfig};
use onsite_core::decoy_flr::{compute_decoy_flr, format_curve_csv, sites_at_flr, LocalizationTool};
use onsite_core::lucxor::config::{FragmentMethod, LucXorConfig};
use onsite_core::lucxor::{run_lucxor_batch, run_lucxor_batch_in_place};
use onsite_core::merge::merge_algorithm_results;
use onsite_core::phosphors::{run_phosphors_batch, run_phosphors_batch_in_place, PhosphoRSConfig};
use onsite_core::psm::PsmRecord;
use onsite_io::{
    detect_output_format, read_identifications, write_identifications, IdDataset, SpectrumStore,
};

use crate::{FragMethodArg, TolUnit};

const MAX_THREADS: usize = 256;
const DEFAULT_MIN_PSMS_MODEL: usize = 50;
const DEFAULT_SEED: u64 = 42;
const MAX_CHARGE_STATE_LIMIT: i32 = 50;

use clap::Args;

#[derive(Args, Debug)]
pub(crate) struct CommonArgs {
    #[arg(short = 'i', long = "in-file", alias = "in")]
    pub in_file: PathBuf,
    #[arg(short = 'd', long = "id-file", alias = "id")]
    pub id_file: PathBuf,
    #[arg(short = 'o', long = "out-file", alias = "out")]
    pub out_file: PathBuf,
    #[arg(long = "fragment-mass-tolerance", default_value_t = 0.05)]
    pub fragment_mass_tolerance: f64,
    #[arg(long = "fragment-mass-unit", value_enum, default_value_t = TolUnit::Da)]
    pub fragment_mass_unit: TolUnit,
    #[arg(long = "threads", default_value_t = 1)]
    pub threads: usize,
    #[arg(long = "add-decoys", default_value_t = false)]
    pub add_decoys: bool,
    #[arg(long = "compute-all-scores", default_value_t = false)]
    pub compute_all_scores: bool,
}

#[derive(Args, Debug)]
pub(crate) struct LucxorArgs {
    #[arg(short = 'i', long = "input-spectrum", alias = "in-file", alias = "in")]
    pub input_spectrum: PathBuf,
    #[arg(short = 'd', long = "input-id", alias = "id-file", alias = "id")]
    pub input_id: PathBuf,
    #[arg(short = 'o', long = "output", alias = "out-file", alias = "out")]
    pub output: PathBuf,
    #[arg(long = "fragment-method", value_enum, default_value_t = FragMethodArg::Cid)]
    pub fragment_method: FragMethodArg,
    #[arg(long = "fragment-mass-tolerance", default_value_t = 0.5)]
    pub fragment_mass_tolerance: f64,
    #[arg(long = "fragment-mass-unit", value_enum, default_value_t = TolUnit::Da)]
    pub fragment_mass_unit: TolUnit,
    #[arg(long = "min-mz", default_value_t = 150.0)]
    pub min_mz: f64,
    #[arg(long = "target-modifications")]
    pub target_modifications: Vec<String>,
    #[arg(long = "neutral-losses")]
    pub neutral_losses: Vec<String>,
    /// Legacy Python option accepted for compatibility; decoy neutral losses default to H3PO4.
    #[arg(long = "decoy-neutral-losses", hide = true)]
    pub decoy_neutral_losses: Vec<String>,
    #[arg(long = "decoy-mass", default_value_t = 79.966331)]
    pub decoy_mass: f64,
    #[arg(long = "max-charge-state", default_value_t = 5)]
    pub max_charge_state: i32,
    #[arg(long = "max-peptide-length", default_value_t = 40)]
    pub max_peptide_length: usize,
    /// Maximum permutations per peptide (`0` = unlimited, matching Python `onsite`).
    #[arg(long = "max-num-perm", default_value_t = 0)]
    pub max_num_perm: usize,
    #[arg(long = "modeling-score-threshold")]
    pub modeling_score_threshold: Option<f64>,
    #[arg(long = "scoring-threshold", default_value_t = 0.0)]
    pub scoring_threshold: f64,
    #[arg(long = "min-num-psms-model", default_value_t = 50)]
    pub min_num_psms_model: usize,
    #[arg(long = "threads", default_value_t = 1)]
    pub threads: usize,
    #[arg(long = "seed", default_value_t = 42)]
    pub seed: u64,
    #[arg(long = "disable-split-by-charge", default_value_t = false)]
    pub disable_split_by_charge: bool,
    #[arg(long = "add-decoys", default_value_t = false)]
    pub add_decoys: bool,
    #[arg(long = "compute-all-scores", default_value_t = false)]
    pub compute_all_scores: bool,
    /// Deprecated Python compatibility flag (ignored; scans are matched by spectrum reference).
    #[arg(long = "rt-tolerance", hide = true)]
    pub rt_tolerance: Option<f64>,
    /// Deprecated Python compatibility flag (ignored; logs are written to stderr).
    #[arg(long = "log-file", hide = true)]
    pub log_file: Option<PathBuf>,
}

#[derive(Args, Debug)]
pub(crate) struct AllArgs {
    #[arg(short = 'i', long = "in-file", alias = "in")]
    pub in_file: PathBuf,
    #[arg(short = 'd', long = "id-file", alias = "id")]
    pub id_file: PathBuf,
    #[arg(short = 'o', long = "out-file", alias = "out")]
    pub out_file: PathBuf,
    #[arg(long = "fragment-mass-tolerance", default_value_t = 0.05)]
    pub fragment_mass_tolerance: f64,
    #[arg(long = "fragment-mass-unit", value_enum, default_value_t = TolUnit::Da)]
    pub fragment_mass_unit: TolUnit,
    #[arg(long = "fragment-method", value_enum, default_value_t = FragMethodArg::Cid)]
    pub fragment_method: FragMethodArg,
    #[arg(long = "threads", default_value_t = 1)]
    pub threads: usize,
    #[arg(long = "add-decoys", default_value_t = false)]
    pub add_decoys: bool,
    #[arg(long = "modeling-score-threshold")]
    pub modeling_score_threshold: Option<f64>,
    #[arg(long = "min-num-psms-model", default_value_t = 50)]
    pub min_num_psms_model: usize,
    #[arg(long = "max-peptide-length", default_value_t = 40)]
    pub max_peptide_length: usize,
    /// Maximum permutations per peptide for LucXor (`0` = unlimited, matching Python `onsite`).
    #[arg(long = "max-num-perm", default_value_t = 0)]
    pub max_num_perm: usize,
    #[arg(long = "seed", default_value_t = 42)]
    pub seed: u64,
}

#[derive(Args, Debug)]
pub(crate) struct DecoyFlrArgs {
    #[arg(long = "ascore")]
    pub ascore: Option<PathBuf>,
    #[arg(long = "phosphors")]
    pub phosphors: Option<PathBuf>,
    #[arg(long = "lucxor")]
    pub lucxor: Option<PathBuf>,
    #[arg(
        long = "q-value-threshold",
        default_value_t = 0.01,
        allow_hyphen_values = true
    )]
    pub q_value_threshold: f64,
    #[arg(long = "flr-threshold", default_value_t = 0.05)]
    pub flr_threshold: f64,
    #[arg(long = "no-collapse", default_value_t = false)]
    pub no_collapse: bool,
    #[arg(long = "out-prefix")]
    pub out_prefix: Option<String>,
}

fn configure_threads(threads: usize) -> usize {
    let n = if threads == 0 {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
    } else {
        threads.min(MAX_THREADS)
    };
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build_global();
    n
}

fn validate_positive_finite(name: &str, v: f64) -> Result<(), Box<dyn std::error::Error>> {
    if !v.is_finite() || v <= 0.0 {
        return Err(format!("--{name} must be finite and > 0 (got {v})").into());
    }
    Ok(())
}

fn check_batch_errors(
    algo: &str,
    errors: usize,
    id_file: &Path,
    out_dir: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    if errors > 0 {
        return Err(format!(
            "{algo} encountered {errors} error(s) while scoring {}; partial output retained at {}",
            id_file.display(),
            out_dir.display()
        )
        .into());
    }
    Ok(())
}

fn load_inputs(
    in_file: &Path,
    id_file: &Path,
) -> Result<(SpectrumStore, IdDataset), Box<dyn std::error::Error>> {
    let t_spec = Instant::now();
    log::info!(target: "input", "loading spectra from {}", in_file.display());
    let store = SpectrumStore::from_mzml(in_file, Some(2))?;
    log::info!(
        target: "input",
        "loaded {} spectra in {:.3} s",
        store.len(),
        t_spec.elapsed().as_secs_f64()
    );

    let t_id = Instant::now();
    let dataset = read_identifications(id_file)?;
    log::info!(
        target: "input",
        "loaded {} PSMs ({}) from {} in {:.3} s",
        dataset.psms.len(),
        dataset.format.as_str(),
        dataset.source_path.display(),
        t_id.elapsed().as_secs_f64()
    );
    Ok((store, dataset))
}

fn default_lucxor_for_all(
    fragment_mass_tolerance: f64,
    fragment_mass_unit: TolUnit,
    fragment_method: FragMethodArg,
    add_decoys: bool,
    modeling_score_threshold: Option<f64>,
    min_num_psms_model: usize,
    seed: u64,
) -> LucXorConfig {
    let mut target_mods = vec![
        "Phospho (S)".to_string(),
        "Phospho (T)".to_string(),
        "Phospho (Y)".to_string(),
    ];
    if add_decoys {
        target_mods.push("PhosphoDecoy (A)".to_string());
    }
    LucXorConfig {
        fragment_method: match fragment_method {
            FragMethodArg::Cid => FragmentMethod::Cid,
            FragMethodArg::Hcd => FragmentMethod::Hcd,
        },
        fragment_mass_tolerance,
        fragment_mass_unit_ppm: fragment_mass_unit == TolUnit::Ppm,
        target_modifications: target_mods,
        modeling_score_threshold,
        min_num_psms_model,
        seed,
        ..Default::default()
    }
}

pub(crate) fn run_ascore(args: CommonArgs) -> Result<(), Box<dyn std::error::Error>> {
    validate_positive_finite("fragment-mass-tolerance", args.fragment_mass_tolerance)?;
    detect_output_format(&args.out_file)?;
    if args.compute_all_scores {
        let lcfg = default_lucxor_for_all(
            args.fragment_mass_tolerance,
            args.fragment_mass_unit,
            FragMethodArg::Cid,
            args.add_decoys,
            None,
            DEFAULT_MIN_PSMS_MODEL,
            DEFAULT_SEED,
        );
        return run_all_pipeline(&args, lcfg);
    }

    let t0 = Instant::now();
    let n_threads = configure_threads(args.threads);
    log::debug!(target: "run", "AScore with {n_threads} thread(s)");
    let (store, mut dataset) = load_inputs(&args.in_file, &args.id_file)?;

    let cfg = AScoreConfig {
        fragment_mass_tolerance: args.fragment_mass_tolerance,
        fragment_tolerance_ppm: args.fragment_mass_unit == TolUnit::Ppm,
        add_decoys: args.add_decoys,
        ..Default::default()
    };

    let t_run = Instant::now();
    let stats = run_ascore_batch_in_place(
        &mut dataset.psms,
        |psm| store.find_spectrum(&psm.spectrum_reference, psm.scan),
        &cfg,
    );
    let score_secs = t_run.elapsed().as_secs_f64();
    drop(store);

    let updated = std::mem::take(&mut dataset.psms);
    let out_dir = write_identifications(&args.out_file, &dataset, &updated)?;
    log::info!(
        target: "summary",
        "AScore complete: total={} processed={} phospho={} relocated={} errors={} score_time={:.3}s total_time={:.3}s -> {}",
        stats.total,
        stats.processed,
        stats.phospho,
        stats.relocated,
        stats.errors,
        score_secs,
        t0.elapsed().as_secs_f64(),
        out_dir.display(),
    );
    check_batch_errors("AScore", stats.errors, &args.id_file, &out_dir)
}

pub(crate) fn run_phosphors(args: CommonArgs) -> Result<(), Box<dyn std::error::Error>> {
    validate_positive_finite("fragment-mass-tolerance", args.fragment_mass_tolerance)?;
    detect_output_format(&args.out_file)?;
    if args.compute_all_scores {
        let lcfg = default_lucxor_for_all(
            args.fragment_mass_tolerance,
            args.fragment_mass_unit,
            FragMethodArg::Cid,
            args.add_decoys,
            None,
            DEFAULT_MIN_PSMS_MODEL,
            DEFAULT_SEED,
        );
        return run_all_pipeline(&args, lcfg);
    }

    let t0 = Instant::now();
    let n_threads = configure_threads(args.threads);
    log::debug!(target: "run", "PhosphoRS with {n_threads} thread(s)");
    let (store, mut dataset) = load_inputs(&args.in_file, &args.id_file)?;

    let cfg = PhosphoRSConfig {
        fragment_tolerance: args.fragment_mass_tolerance,
        fragment_method_ppm: args.fragment_mass_unit == TolUnit::Ppm,
        add_decoys: args.add_decoys,
        ..Default::default()
    };

    let t_run = Instant::now();
    let stats = run_phosphors_batch_in_place(
        &mut dataset.psms,
        |psm| store.find_spectrum(&psm.spectrum_reference, psm.scan),
        &cfg,
    );
    let score_secs = t_run.elapsed().as_secs_f64();
    drop(store);

    let updated = std::mem::take(&mut dataset.psms);
    let out_dir = write_identifications(&args.out_file, &dataset, &updated)?;
    log::info!(
        target: "summary",
        "PhosphoRS complete: total={} processed={} phospho={} relocated={} errors={} score_time={:.3}s total_time={:.3}s -> {}",
        stats.total,
        stats.processed,
        stats.phospho,
        stats.relocated,
        stats.errors,
        score_secs,
        t0.elapsed().as_secs_f64(),
        out_dir.display(),
    );
    check_batch_errors("PhosphoRS", stats.errors, &args.id_file, &out_dir)
}

pub(crate) fn run_lucxor(args: LucxorArgs) -> Result<(), Box<dyn std::error::Error>> {
    validate_positive_finite("fragment-mass-tolerance", args.fragment_mass_tolerance)?;
    if !args.min_mz.is_finite() || args.min_mz < 0.0 {
        return Err(format!("--min-mz must be finite and >= 0 (got {})", args.min_mz).into());
    }
    if !args.decoy_mass.is_finite() {
        return Err(format!("--decoy-mass must be finite (got {})", args.decoy_mass).into());
    }
    if !(1..=MAX_CHARGE_STATE_LIMIT).contains(&args.max_charge_state) {
        return Err(format!(
            "--max-charge-state must be in 1..={MAX_CHARGE_STATE_LIMIT} (got {})",
            args.max_charge_state
        )
        .into());
    }
    if args.min_num_psms_model < 2 {
        return Err(format!(
            "--min-num-psms-model must be >= 2 (got {})",
            args.min_num_psms_model
        )
        .into());
    }
    if let Some(rt_tol) = args.rt_tolerance {
        log::warn!(
            target: "cli",
            "--rt-tolerance ({rt_tol}) is deprecated and ignored; spectra are matched by spectrum reference/scan"
        );
    }
    if let Some(ref log_path) = args.log_file {
        log::warn!(
            target: "cli",
            "--log-file ({}) is deprecated and ignored; logs are emitted to stderr",
            log_path.display()
        );
    }
    detect_output_format(&args.output)?;

    let mut parsed_targets: Vec<String> = if args.target_modifications.is_empty() {
        vec![
            "Phospho (S)".to_string(),
            "Phospho (T)".to_string(),
            "Phospho (Y)".to_string(),
        ]
    } else {
        args.target_modifications
            .iter()
            .flat_map(|s| s.split(',').map(|x| x.trim().to_string()))
            .filter(|s| !s.is_empty())
            .collect()
    };
    let decoys = args.add_decoys || parsed_targets.iter().any(|m| m.contains("PhosphoDecoy"));
    if args.add_decoys && !parsed_targets.iter().any(|m| m.contains("PhosphoDecoy")) {
        parsed_targets.push("PhosphoDecoy (A)".to_string());
    }

    let parsed_nl = if args.neutral_losses.is_empty() {
        vec!["sty -H3PO4 -97.97690".to_string()]
    } else {
        args.neutral_losses
    };
    let parsed_decoy_nl = if args.decoy_neutral_losses.is_empty() {
        vec!["X -H3PO4 -97.97690".to_string()]
    } else {
        if args.decoy_neutral_losses != ["X -H3PO4 -97.97690"] {
            log::warn!(
                target: "cli",
                "--decoy-neutral-losses custom values are accepted for compatibility; standard H3PO4 decoy neutral losses are applied"
            );
        }
        args.decoy_neutral_losses
    };

    let cfg = LucXorConfig {
        fragment_method: match args.fragment_method {
            FragMethodArg::Cid => FragmentMethod::Cid,
            FragMethodArg::Hcd => FragmentMethod::Hcd,
        },
        fragment_mass_tolerance: args.fragment_mass_tolerance,
        fragment_mass_unit_ppm: args.fragment_mass_unit == TolUnit::Ppm,
        min_mz: args.min_mz,
        target_modifications: parsed_targets,
        neutral_losses: parsed_nl,
        decoy_neutral_losses: parsed_decoy_nl,
        decoy_mass: args.decoy_mass,
        max_charge_state: args.max_charge_state,
        max_peptide_length: args.max_peptide_length,
        max_num_perm: args.max_num_perm,
        modeling_score_threshold: args.modeling_score_threshold,
        scoring_threshold: args.scoring_threshold,
        min_num_psms_model: args.min_num_psms_model,
        seed: args.seed,
        disable_split_by_charge: args.disable_split_by_charge,
        ..Default::default()
    };

    if args.compute_all_scores {
        let common = CommonArgs {
            in_file: args.input_spectrum,
            id_file: args.input_id,
            out_file: args.output,
            fragment_mass_tolerance: args.fragment_mass_tolerance,
            fragment_mass_unit: args.fragment_mass_unit,
            threads: args.threads,
            add_decoys: decoys,
            compute_all_scores: true,
        };
        return run_all_pipeline(&common, cfg);
    }

    let t0 = Instant::now();
    let n_threads = configure_threads(args.threads);
    log::debug!(target: "run", "LucXor with {n_threads} thread(s)");
    let (store, mut dataset) = load_inputs(&args.input_spectrum, &args.input_id)?;

    let t_run = Instant::now();
    let stats = run_lucxor_batch_in_place(
        &mut dataset.psms,
        |psm| store.find_spectrum(&psm.spectrum_reference, psm.scan),
        &cfg,
    )
    .map_err(std::io::Error::other)?;
    let score_secs = t_run.elapsed().as_secs_f64();
    drop(store);

    let updated = std::mem::take(&mut dataset.psms);
    let out_dir = write_identifications(&args.output, &dataset, &updated)?;
    log::info!(
        target: "summary",
        "LucXor complete: total={} phospho={} train={} flr_real={} flr_decoy={} relocated={} errors={} score_time={:.3}s total_time={:.3}s -> {}",
        stats.total,
        stats.phospho,
        stats.training_psms,
        stats.flr_real_count,
        stats.flr_decoy_count,
        stats.relocated,
        stats.errors,
        score_secs,
        t0.elapsed().as_secs_f64(),
        out_dir.display(),
    );
    check_batch_errors("LucXor", stats.errors, &args.input_id, &out_dir)
}

pub(crate) fn run_all(args: AllArgs) -> Result<(), Box<dyn std::error::Error>> {
    if args.min_num_psms_model < 2 {
        return Err(format!(
            "--min-num-psms-model must be >= 2 (got {})",
            args.min_num_psms_model
        )
        .into());
    }
    let mut lcfg = default_lucxor_for_all(
        args.fragment_mass_tolerance,
        args.fragment_mass_unit,
        args.fragment_method,
        args.add_decoys,
        args.modeling_score_threshold,
        args.min_num_psms_model,
        args.seed,
    );
    lcfg.max_peptide_length = args.max_peptide_length;
    lcfg.max_num_perm = args.max_num_perm;
    let common = CommonArgs {
        in_file: args.in_file,
        id_file: args.id_file,
        out_file: args.out_file,
        fragment_mass_tolerance: args.fragment_mass_tolerance,
        fragment_mass_unit: args.fragment_mass_unit,
        threads: args.threads,
        add_decoys: args.add_decoys,
        compute_all_scores: true,
    };
    run_all_pipeline(&common, lcfg)
}

fn run_all_pipeline(
    args: &CommonArgs,
    lucxor_cfg: LucXorConfig,
) -> Result<(), Box<dyn std::error::Error>> {
    validate_positive_finite("fragment-mass-tolerance", args.fragment_mass_tolerance)?;
    detect_output_format(&args.out_file)?;
    let t0 = Instant::now();
    let n_threads = configure_threads(args.threads);
    log::debug!(target: "run", "all-algorithms pipeline with {n_threads} thread(s)");
    let (store, dataset) = load_inputs(&args.in_file, &args.id_file)?;
    let is_ppm = args.fragment_mass_unit == TolUnit::Ppm;

    let t_a = Instant::now();
    let ascore_cfg = AScoreConfig {
        fragment_mass_tolerance: args.fragment_mass_tolerance,
        fragment_tolerance_ppm: is_ppm,
        add_decoys: args.add_decoys,
        ..Default::default()
    };
    let (ascore_psms, a_stats) = run_ascore_batch(
        &dataset.psms,
        |psm| store.find_spectrum(&psm.spectrum_reference, psm.scan),
        &ascore_cfg,
    );
    log::info!(
        target: "score",
        "AScore: phospho={} relocated={} in {:.3} s",
        a_stats.phospho,
        a_stats.relocated,
        t_a.elapsed().as_secs_f64()
    );

    let t_p = Instant::now();
    let phosphors_cfg = PhosphoRSConfig {
        fragment_tolerance: args.fragment_mass_tolerance,
        fragment_method_ppm: is_ppm,
        add_decoys: args.add_decoys,
        ..Default::default()
    };
    let (phosphors_psms, p_stats) = run_phosphors_batch(
        &dataset.psms,
        |psm| store.find_spectrum(&psm.spectrum_reference, psm.scan),
        &phosphors_cfg,
    );
    log::info!(
        target: "score",
        "PhosphoRS: phospho={} relocated={} in {:.3} s",
        p_stats.phospho,
        p_stats.relocated,
        t_p.elapsed().as_secs_f64()
    );

    let t_l = Instant::now();
    let (lucxor_psms, l_stats) = run_lucxor_batch(
        &dataset.psms,
        |psm| store.find_spectrum(&psm.spectrum_reference, psm.scan),
        &lucxor_cfg,
    )
    .map_err(std::io::Error::other)?;
    log::info!(
        target: "score",
        "LucXor: phospho={} train={} flr=({}/{}) relocated={} in {:.3} s",
        l_stats.phospho,
        l_stats.training_psms,
        l_stats.flr_real_count,
        l_stats.flr_decoy_count,
        l_stats.relocated,
        t_l.elapsed().as_secs_f64()
    );

    drop(store);
    let (merged, m_stats) =
        merge_algorithm_results(&dataset.psms, &ascore_psms, &phosphors_psms, &lucxor_psms);
    drop(ascore_psms);
    drop(phosphors_psms);
    drop(lucxor_psms);
    let out_dir = write_identifications(&args.out_file, &dataset, &merged)?;
    log::info!(
        target: "summary",
        "All complete: merged={} relocated={} seq_mismatch={} errors=(ascore:{},phosphors:{},lucxor:{}) total_time={:.3}s -> {}",
        m_stats.merged,
        m_stats.relocated,
        m_stats.seq_mismatch,
        a_stats.errors,
        p_stats.errors,
        l_stats.errors,
        t0.elapsed().as_secs_f64(),
        out_dir.display(),
    );
    let total_errors = a_stats.errors + p_stats.errors + l_stats.errors;
    if total_errors > 0 {
        return Err(format!(
            "All-algorithms pipeline encountered {total_errors} error(s) (AScore={}, PhosphoRS={}, LucXor={}) while scoring {}; partial output retained at {}",
            a_stats.errors,
            p_stats.errors,
            l_stats.errors,
            args.id_file.display(),
            out_dir.display()
        )
        .into());
    }
    Ok(())
}

pub(crate) fn run_decoy_flr(args: DecoyFlrArgs) -> Result<(), Box<dyn std::error::Error>> {
    if args.q_value_threshold.is_nan() {
        return Err("--q-value-threshold must not be NaN".into());
    }
    if !args.flr_threshold.is_finite() || args.flr_threshold <= 0.0 || args.flr_threshold > 1.0 {
        return Err(format!(
            "--flr-threshold must be in (0.0, 1.0] (got {})",
            args.flr_threshold
        )
        .into());
    }

    let mut loaded: Vec<(LocalizationTool, Vec<PsmRecord>)> = Vec::new();
    if let Some(p) = args.ascore {
        loaded.push((LocalizationTool::Ascore, read_identifications(&p)?.psms));
    }
    if let Some(p) = args.phosphors {
        loaded.push((LocalizationTool::Phosphors, read_identifications(&p)?.psms));
    }
    if let Some(p) = args.lucxor {
        loaded.push((LocalizationTool::Lucxor, read_identifications(&p)?.psms));
    }
    if loaded.is_empty() {
        return Err("provide at least one of --ascore / --phosphors / --lucxor".into());
    }

    let refs: Vec<(LocalizationTool, &[PsmRecord])> =
        loaded.iter().map(|(t, v)| (*t, v.as_slice())).collect();
    let q_thr = if args.q_value_threshold < 0.0 {
        None
    } else {
        Some(args.q_value_threshold)
    };
    let results = compute_decoy_flr(&refs, q_thr, !args.no_collapse);
    let isect = results.values().next().map_or(0, |r| r.n_in_intersection);

    let q_desc = match q_thr {
        Some(q) => format!("q-value < {q}"),
        None => "no q-value filter".to_string(),
    };
    let mut report = String::new();
    use std::fmt::Write as _;
    let _ = writeln!(
        report,
        "Shared PSM set ({q_desc}, ident-decoys removed): {isect} PSMs | Global FLR threshold: {:.0}%",
        args.flr_threshold * 100.0
    );
    let _ = writeln!(
        report,
        "{:<10} {:>7} {:>10} {:>9} {:>9} {:>6} {:>10} {:>8} {:>7}",
        "tool",
        "in",
        "after_fdr",
        "in_isect",
        "analyzed",
        "Tc/Xc",
        "sites@FLR",
        "targets",
        "decoys"
    );
    for (tool, res) in &results {
        let (total, target, decoy) = sites_at_flr(&res.curve, args.flr_threshold);
        let ratio = if res.x_c > 0 {
            (res.t_c as f64) / (res.x_c as f64)
        } else {
            f64::NAN
        };
        let _ = writeln!(
            report,
            "{:<10} {:>7} {:>10} {:>9} {:>9} {:>6.2} {:>10} {:>8} {:>7}",
            tool.as_str(),
            res.n_psms_in,
            res.n_after_ident_filter,
            res.n_in_intersection,
            res.n_analyzed_psms,
            ratio,
            total,
            target,
            decoy,
        );
        if let Some(ref prefix) = args.out_prefix {
            let path = PathBuf::from(format!("{prefix}_{}_flr.csv", tool.as_str()));
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            fs::write(&path, format_curve_csv(res))?;
            log::info!(target: "output", "wrote FLR curve to {}", path.display());
        }
    }
    use std::io::Write as _;
    let mut stdout = std::io::stdout().lock();
    stdout.write_all(report.as_bytes())?;
    stdout.flush()?;
    Ok(())
}
