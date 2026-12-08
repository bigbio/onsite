//! `onsite localize`: site localization of any PTM-table modification, written as QPX
//! `modification_candidates` (QPX PSM input) or as per-PSM site probability metavalues.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use clap::{Args, ValueEnum};

use onsite_core::localize::{
    run_localize_batch, LocalizeConfig, LocalizeRunStats, PsmLocalization,
};
use onsite_core::psm::{format_py_site_dict, MetaValue, ModificationCandidate};
use onsite_core::ptm::{parse_unimod_accession, PtmRule, PtmTable};
use onsite_io::{
    detect_output_format, is_qpx_psm_path, merge_candidates, read_identifications, read_qpx_psms,
    write_identifications, write_qpx_with_candidates, SpectrumStore,
};

use crate::TolUnit;

/// Prefix of the per-PSM metavalues written for non-QPX outputs.
const META_PREFIX: &str = "Localize_";

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ActivationArg {
    #[value(name = "HCD", alias = "hcd")]
    Hcd,
    #[value(name = "CID", alias = "cid")]
    Cid,
    #[value(name = "ETD", alias = "etd")]
    Etd,
    #[value(name = "EThcD", alias = "ethcd")]
    Ethcd,
}

impl ActivationArg {
    fn as_str(self) -> &'static str {
        match self {
            ActivationArg::Hcd => "HCD",
            ActivationArg::Cid => "CID",
            ActivationArg::Etd => "ETD",
            ActivationArg::Ethcd => "EThcD",
        }
    }
}

#[derive(Args, Debug)]
pub(crate) struct LocalizeArgs {
    #[arg(short = 'i', long = "in-file", alias = "in")]
    pub in_file: PathBuf,
    #[arg(short = 'd', long = "id-file", alias = "id")]
    pub id_file: PathBuf,
    #[arg(short = 'o', long = "out-file", alias = "out")]
    pub out_file: PathBuf,
    /// Modifications to localize, as Unimod accessions of the PTM table (e.g. UNIMOD:1).
    #[arg(long = "ptm", required = true, num_args = 1.., value_delimiter = ',')]
    pub ptm: Vec<String>,
    /// PTM table replacing the embedded one (same columns as `data/ptms.tsv`).
    #[arg(long = "ptm-table")]
    pub ptm_table: Option<PathBuf>,
    /// Activation of the spectra; modifications the table marks labile under it are refused.
    #[arg(long = "activation", value_enum, default_value_t = ActivationArg::Hcd)]
    pub activation: ActivationArg,
    #[arg(long = "fragment-mass-tolerance", default_value_t = 0.05)]
    pub fragment_mass_tolerance: f64,
    #[arg(
        long = "fragment-mass-unit",
        alias = "fragment-error-units",
        value_enum,
        default_value_t = TolUnit::Da
    )]
    pub fragment_mass_unit: TolUnit,
    #[arg(long = "threads", default_value_t = 1)]
    pub threads: usize,
    /// Add the decoy residue of each rule as a candidate site (for the decoy FLR).
    #[arg(long = "add-decoys", default_value_t = false)]
    pub add_decoys: bool,
    #[arg(long = "add-neutral-losses", default_value_t = false)]
    pub add_neutral_losses: bool,
    /// Skip peptides with more isoforms than this (0 = no limit).
    #[arg(long = "max-num-perm", default_value_t = 0)]
    pub max_num_perm: usize,
}

fn resolve_rules(args: &LocalizeArgs) -> Result<Vec<&'static PtmRule>, Box<dyn std::error::Error>> {
    let table: &'static PtmTable = match &args.ptm_table {
        Some(path) => {
            let text = fs::read_to_string(path)
                .map_err(|e| format!("--ptm-table {}: {e}", path.display()))?;
            PtmTable::parse(&text)
                .map_err(|e| format!("--ptm-table {}: {e}", path.display()))?
                .leak()
        }
        None => PtmTable::embedded()?,
    };
    let mut rules: Vec<&'static PtmRule> = Vec::new();
    for raw in &args.ptm {
        let unimod = parse_unimod_accession(raw)
            .ok_or_else(|| format!("--ptm '{raw}' is not a Unimod accession"))?;
        let rule = table
            .get(unimod)
            .ok_or_else(|| format!("--ptm UNIMOD:{unimod} is not in the PTM table"))?;
        if rule.is_labile_under(args.activation.as_str()) {
            return Err(format!(
                "--ptm UNIMOD:{unimod} ({}) is lost before backbone cleavage under {}; its site probabilities would not be meaningful",
                rule.name,
                args.activation.as_str()
            )
            .into());
        }
        if !rules.iter().any(|r| r.unimod == unimod) {
            rules.push(rule);
        }
    }
    Ok(rules)
}

fn site_prob_metas(loc: &PsmLocalization, rules: &[&'static PtmRule]) -> Vec<MetaValue> {
    let mut metas = Vec::new();
    for rule in rules {
        let key = format!("{META_PREFIX}{}_site_probs", rule.name);
        let probs: BTreeMap<usize, f64> = loc
            .results
            .iter()
            .filter(|(u, _)| *u == rule.unimod)
            .flat_map(|(_, r)| {
                r.sites
                    .iter()
                    .zip(r.probabilities.iter())
                    .map(|(&s, &p)| (s + 1, p * 100.0))
            })
            .collect();
        metas.push(MetaValue::string(key, format_py_site_dict(&probs)));
    }
    metas
}

fn log_summary(stats: &LocalizeRunStats, score_secs: f64, total_secs: f64, out: &str) {
    let per_k = if stats.with_target > 0 {
        1000.0 * score_secs / stats.with_target as f64
    } else {
        0.0
    };
    log::info!(
        target: "summary",
        "localize complete: total={} with_target={} ambiguous={} unambiguous={} unscored={} missing_spectrum={} parse_errors={} best_decoy={} relocated={} score_time={score_secs:.3}s per_1000_psms={per_k:.3}s total_time={total_secs:.3}s -> {out}",
        stats.total,
        stats.with_target,
        stats.ambiguous,
        stats.unambiguous,
        stats.unscored,
        stats.missing_spectrum,
        stats.parse_errors,
        stats.best_decoy,
        stats.relocated,
    );
    if stats.missing_spectrum > 0 || stats.parse_errors > 0 {
        log::warn!(
            target: "summary",
            "{} PSM(s) had no spectrum in the mzML and {} could not be parsed; they carry no candidates",
            stats.missing_spectrum,
            stats.parse_errors
        );
    }
}

pub(crate) fn run_localize(args: LocalizeArgs) -> Result<(), Box<dyn std::error::Error>> {
    let tol = args.fragment_mass_tolerance;
    if !tol.is_finite() || tol <= 0.0 {
        return Err(format!("--fragment-mass-tolerance must be finite and > 0 (got {tol})").into());
    }
    let rules = resolve_rules(&args)?;
    let qpx_in = is_qpx_psm_path(&args.id_file);
    if qpx_in && !is_qpx_psm_path(&args.out_file) {
        return Err(format!(
            "-out {} must be a QPX PSM table (*.psm.parquet) when -id is one",
            args.out_file.display()
        )
        .into());
    }
    if !qpx_in {
        detect_output_format(&args.out_file)?;
    }
    let config = LocalizeConfig {
        fragment_tolerance: tol,
        fragment_method_ppm: args.fragment_mass_unit == TolUnit::Ppm,
        add_decoys: args.add_decoys,
        add_neutral_losses: args.add_neutral_losses,
        max_permutations: args.max_num_perm,
    };
    let t0 = Instant::now();
    crate::commands::configure_threads(args.threads);
    log::info!(target: "input", "loading spectra from {}", args.in_file.display());
    let store = SpectrumStore::from_mzml(&args.in_file, Some(2))?;
    log::info!(target: "input", "loaded {} spectra", store.len());

    if qpx_in {
        let table = read_qpx_psms(&args.id_file)?;
        log::info!(target: "input", "loaded {} PSMs from {}", table.psms.len(), args.id_file.display());
        let t_run = Instant::now();
        let (locs, stats) = run_localize_batch(
            &table.psms,
            |p| store.find_spectrum(&p.spectrum_reference, p.scan),
            &rules,
            &config,
        );
        let score_secs = t_run.elapsed().as_secs_f64();
        let replaced: HashSet<String> = rules
            .iter()
            .flat_map(|r| {
                [
                    r.accession.to_ascii_uppercase(),
                    r.decoy_name().to_ascii_uppercase(),
                ]
            })
            .collect();
        let rows: Vec<Vec<ModificationCandidate>> = table
            .candidates
            .iter()
            .zip(locs.iter())
            .map(|(old, loc)| {
                if loc.results.is_empty() {
                    old.clone()
                } else {
                    merge_candidates(old, &loc.candidates, &replaced)
                }
            })
            .collect();
        let out = write_qpx_with_candidates(&table, &rows, &args.out_file)?;
        log_summary(
            &stats,
            score_secs,
            t0.elapsed().as_secs_f64(),
            &out.display().to_string(),
        );
        return Ok(());
    }

    let mut dataset = read_identifications(&args.id_file)?;
    log::info!(target: "input", "loaded {} PSMs from {}", dataset.psms.len(), args.id_file.display());
    let t_run = Instant::now();
    let (locs, stats) = run_localize_batch(
        &dataset.psms,
        |p| store.find_spectrum(&p.spectrum_reference, p.scan),
        &rules,
        &config,
    );
    let score_secs = t_run.elapsed().as_secs_f64();
    let managed: Vec<String> = rules
        .iter()
        .map(|r| format!("{META_PREFIX}{}_site_probs", r.name))
        .collect();
    let managed_refs: Vec<&str> = managed.iter().map(String::as_str).collect();
    let mut psms = std::mem::take(&mut dataset.psms);
    for (psm, loc) in psms.iter_mut().zip(locs.iter()) {
        psm.replace_managed_metas(&managed_refs, site_prob_metas(loc, &rules));
    }
    let out = write_identifications(&args.out_file, &dataset, &psms)?;
    log_summary(
        &stats,
        score_secs,
        t0.elapsed().as_secs_f64(),
        &out.display().to_string(),
    );
    Ok(())
}
