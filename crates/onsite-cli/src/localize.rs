//! `onsite localize`: site localization of any PTM-table modification, written as QPX
//! `modification_candidates` (QPX PSM input) or as per-PSM site probability metavalues.
//! With `--score lucxor` the LucXor delta score, FLRs and site scores are added.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Args, ValueEnum};

use onsite_core::localize::{
    add_lucxor_scores, run_localize_batch, LocalizeConfig, LocalizeRunStats, LucXorLocalization,
    PsmLocalization,
};
use onsite_core::lucxor::config::{FragmentMethod, LucXorConfig};
use onsite_core::lucxor::ptmbatch::{run_lucxor_ptm_batch, PtmRuns};
use onsite_core::lucxor::LucXorRunStats;
use onsite_core::psm::{format_py_site_dict, MetaValue, ModificationCandidate, PsmRecord};
use onsite_core::ptm::{parse_unimod_accession, PtmRule, PtmTable};
use onsite_core::spectrum::Spectrum;
use onsite_io::{
    detect_output_format, is_qpx_psm_path, merge_candidates, read_identifications, read_qpx_psms,
    run_stem, write_identifications, write_qpx_with_candidates, QpxPsmTable, SpectrumStore,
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

#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScoreArg {
    /// PhosphoRS-style isoform probabilities and site deltas.
    #[value(name = "phosphors")]
    Phosphors,
    /// The above plus LucXor delta score, local and global FLR, and site scores per candidate.
    #[value(name = "lucxor")]
    Lucxor,
}

#[derive(Args, Debug)]
pub(crate) struct LocalizeArgs {
    /// Spectra (mzML), one file per run; several files need a QPX PSM table with the rows of
    /// all of them. With `--score lucxor`, a run whose class has too few decoy PSMs for its own
    /// FLR takes the FLR fitted on the class over all the runs given.
    #[arg(short = 'i', long = "in-file", alias = "in", required = true, num_args = 1.., value_delimiter = ',')]
    pub in_file: Vec<PathBuf>,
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
    /// Activation of the spectra (HCD or CID; ETD and EThcD are refused); modifications the
    /// table marks labile under it are refused.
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
    /// Skip peptides with more isoforms than this (0 = the 1,000,000 safety cap).
    #[arg(long = "max-num-perm", default_value_t = 0)]
    pub max_num_perm: usize,
    /// Site scoring written to the output.
    #[arg(long = "score", value_enum, default_value_t = ScoreArg::Phosphors)]
    pub score: ScoreArg,
    /// `--score lucxor`: PSMs of a class needed per charge state to fit its model; charge
    /// states with fewer use the model of the nearest charge, and a class where none reaches
    /// the minimum is fitted on all its PSMs together (skipped when these are fewer too).
    #[arg(
        long = "min-psms-model",
        alias = "min-num-psms-model",
        default_value_t = 50
    )]
    pub min_psms_model: usize,
    /// `--score lucxor`: score a PSM must pass to train the model (default from the score type).
    #[arg(long = "modeling-score-threshold")]
    pub modeling_score_threshold: Option<f64>,
    /// `--score lucxor`: fragment ions at or below this m/z are not scored or used for training.
    #[arg(long = "min-mz", default_value_t = 100.0)]
    pub min_mz: f64,
    /// `--score lucxor`: fit one model on the PSMs of all charge states instead of one per
    /// charge state. Without it a pooled model is also fitted when no charge state has
    /// `--min-psms-model` training PSMs of its own.
    #[arg(long = "disable-split-by-charge", default_value_t = false)]
    pub disable_split_by_charge: bool,
}

/// The fragmentation of `activation`. ETD and EThcD are refused: localize scores b/y ions only.
fn fragment_method(activation: ActivationArg) -> Result<FragmentMethod, String> {
    match activation {
        ActivationArg::Hcd => Ok(FragmentMethod::Hcd),
        ActivationArg::Cid => Ok(FragmentMethod::Cid),
        ActivationArg::Etd | ActivationArg::Ethcd => Err(format!(
            "localize scores b/y fragments of CID or HCD spectra; --activation {} is not supported",
            activation.as_str()
        )),
    }
}

fn lucxor_config(args: &LocalizeArgs) -> Result<LucXorConfig, Box<dyn std::error::Error>> {
    let fragment_method = fragment_method(args.activation)?;
    if args.min_psms_model < 2 {
        return Err(format!(
            "--min-psms-model must be >= 2 (got {})",
            args.min_psms_model
        )
        .into());
    }
    if !args.min_mz.is_finite() || args.min_mz < 0.0 {
        return Err(format!("--min-mz must be finite and >= 0 (got {})", args.min_mz).into());
    }
    if let Some(t) = args.modeling_score_threshold.filter(|t| !t.is_finite()) {
        return Err(format!("--modeling-score-threshold must be finite (got {t})").into());
    }
    Ok(LucXorConfig {
        fragment_method,
        fragment_mass_tolerance: args.fragment_mass_tolerance,
        fragment_mass_unit_ppm: args.fragment_mass_unit == TolUnit::Ppm,
        min_mz: args.min_mz,
        max_num_perm: args.max_num_perm,
        modeling_score_threshold: args.modeling_score_threshold,
        min_num_psms_model: args.min_psms_model,
        disable_split_by_charge: args.disable_split_by_charge,
        pool_when_no_charge_model: true,
        ..Default::default()
    })
}

/// LucXor results per PSM, or empty lists when `--score lucxor` is not given.
fn run_lucxor<'a, F>(
    psms: &[PsmRecord],
    lookup: F,
    rules: &[&'static PtmRule],
    args: &LocalizeArgs,
    config: Option<&LucXorConfig>,
) -> Result<Vec<Vec<LucXorLocalization>>, Box<dyn std::error::Error>>
where
    F: Fn(&PsmRecord) -> Option<&'a Spectrum> + Sync,
{
    let Some(config) = config else {
        return Ok(vec![Vec::new(); psms.len()]);
    };
    let activation = args.activation.as_str();
    let (out, stats) = run_lucxor_ptm_batch(psms, lookup, rules, activation, config)?;
    log_lucxor_summary(&stats);
    Ok(out)
}

fn log_lucxor_summary(stats: &LucXorRunStats) {
    let skipped: Vec<String> = stats
        .skipped_classes
        .iter()
        .map(|u| format!("UNIMOD:{u}"))
        .collect();
    log::info!(
        target: "summary",
        "lucxor scoring: with_target={} training_psms={} flr_real={} flr_decoy={} decoy_permutations={} relocated={} label_swapped={} unresolved_mods={} skipped_classes=[{}]",
        stats.phospho,
        stats.training_psms,
        stats.flr_real_count,
        stats.flr_decoy_count,
        stats.decoy_permutations,
        stats.relocated,
        stats.label_swapped,
        stats.unresolved_mods,
        skipped.join(",")
    );
}

/// Per-PSM LucXor metavalues for non-QPX outputs.
fn lucxor_meta_keys(rule: &PtmRule) -> [String; 4] {
    ["delta", "local_flr", "global_flr", "site_scores"]
        .map(|k| format!("{META_PREFIX}{}_lucxor_{k}", rule.name))
}

fn lucxor_metas(lucxor: &[LucXorLocalization], rules: &[&'static PtmRule]) -> Vec<MetaValue> {
    let mut metas = Vec::new();
    for rule in rules {
        let Some(lx) = lucxor.iter().find(|l| l.unimod == rule.unimod) else {
            continue;
        };
        let [delta, local, global, sites] = lucxor_meta_keys(rule);
        metas.push(MetaValue::double(delta, lx.delta));
        metas.push(MetaValue::double(local, lx.local_flr));
        metas.push(MetaValue::double(global, lx.global_flr));
        metas.push(MetaValue::string(
            sites,
            format_py_site_dict(&lx.site_scores),
        ));
    }
    metas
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
        "localize complete: total={} with_target={} ambiguous={} unambiguous={} unscored={} missing_spectrum={} parse_errors={} best_decoy={} relocated={} label_swapped={} score_time={score_secs:.3}s per_1000_psms={per_k:.3}s total_time={total_secs:.3}s -> {out}",
        stats.total,
        stats.with_target,
        stats.ambiguous,
        stats.unambiguous,
        stats.unscored,
        stats.missing_spectrum,
        stats.parse_errors,
        stats.best_decoy,
        stats.relocated,
        stats.label_swapped,
    );
    if stats.too_many_isoforms > 0 {
        log::warn!(
            target: "summary",
            "{} localization(s) skipped: more isoforms than --max-num-perm (or the 1,000,000 cap when it is 0); they carry no candidates",
            stats.too_many_isoforms
        );
    }
    if stats.missing_spectrum > 0 || stats.parse_errors > 0 {
        log::warn!(
            target: "summary",
            "{} PSM(s) had no spectrum in the mzML and {} could not be parsed; they carry no candidates",
            stats.missing_spectrum,
            stats.parse_errors
        );
    }
}

/// Errors after the output is written when some PSMs had no spectrum or could not be parsed,
/// so the run exits non-zero as the phospho commands do on scoring errors.
fn check_unscored(
    stats: &LocalizeRunStats,
    id_file: &Path,
    out: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    if stats.missing_spectrum > 0 || stats.parse_errors > 0 {
        return Err(format!(
            "{} PSM(s) of {} had no spectrum and {} could not be parsed; partial output retained at {}",
            stats.missing_spectrum,
            id_file.display(),
            stats.parse_errors,
            out.display()
        )
        .into());
    }
    Ok(())
}

/// Indices of the target PSMs of `psms`; decoy PSMs (`is_decoy`) are passed through unchanged.
/// Errors when every PSM is a decoy.
fn target_rows(psms: &[PsmRecord], id_file: &Path) -> Result<Vec<usize>, String> {
    let rows: Vec<usize> = (0..psms.len()).filter(|&i| !psms[i].is_decoy).collect();
    if rows.is_empty() && !psms.is_empty() {
        return Err(format!(
            "{}: every PSM is a decoy; nothing to localize",
            id_file.display()
        ));
    }
    let decoys = psms.len() - rows.len();
    if decoys > 0 {
        log::info!(target: "input", "{decoys} decoy PSM(s) passed through unchanged");
    }
    Ok(rows)
}

/// Rows of `table` whose `run_file_name` is the run of `mzml` ([`run_stem`]). Errors when none
/// is; logs how many rows of other runs are passed through.
fn rows_of_run(table: &QpxPsmTable, mzml: &Path, id_file: &Path) -> Result<Vec<usize>, String> {
    let run = run_stem(&mzml.to_string_lossy());
    let of_run: Vec<usize> = table
        .psms
        .iter()
        .enumerate()
        .filter(|(_, p)| run_stem(&p.reference_file_name) == run)
        .map(|(i, _)| i)
        .collect();
    if of_run.is_empty() {
        return Err(format!(
            "{}: no PSM row has run_file_name '{run}' (the run of {}); give the mzML of a run in the table",
            id_file.display(),
            mzml.display()
        ));
    }
    let folder = |name: &str| {
        name.rsplit_once(['/', '\\'])
            .map_or("", |(f, _)| f)
            .to_string()
    };
    let folders: BTreeSet<String> = of_run
        .iter()
        .map(|&i| folder(&table.psms[i].reference_file_name))
        .collect();
    if folders.len() > 1 {
        let names: BTreeSet<&str> = of_run
            .iter()
            .map(|&i| table.psms[i].reference_file_name.as_str())
            .collect();
        return Err(format!(
            "{}: run_file_name values from different folders match the run '{run}' of {}: {}; \
             split the table by run or give the files unique names",
            id_file.display(),
            mzml.display(),
            names.into_iter().collect::<Vec<_>>().join(", ")
        ));
    }
    let rows: Vec<usize> = of_run
        .iter()
        .copied()
        .filter(|&i| !table.psms[i].is_decoy)
        .collect();
    let decoys = of_run.len() - rows.len();
    if rows.is_empty() {
        return Err(format!(
            "{}: every PSM row of run '{run}' is a decoy (is_decoy = true); nothing to localize",
            id_file.display()
        ));
    }
    if decoys > 0 {
        log::info!(
            target: "input",
            "{decoys} decoy PSM row(s) of run '{run}' passed through unchanged"
        );
    }
    let others = table.psms.len() - of_run.len();
    if others > 0 {
        log::info!(
            target: "input",
            "{others} PSM row(s) of other runs passed through unchanged; {} row(s) of run '{run}' localized",
            rows.len()
        );
    }
    Ok(rows)
}

/// Upper-case keys of the candidates `rule` replaces: accession, name and decoy name.
fn rule_keys(rule: &PtmRule) -> [String; 3] {
    [
        rule.accession.to_ascii_uppercase(),
        rule.name.to_ascii_uppercase(),
        rule.decoy_name().to_ascii_uppercase(),
    ]
}

/// Candidates per row: on a row where some classes were localized, the existing candidates of
/// those classes are replaced by the new ones; every other row and candidate is kept.
fn merged_rows(
    old: &[Vec<ModificationCandidate>],
    locs: &[PsmLocalization],
    rules: &[&'static PtmRule],
) -> Vec<Vec<ModificationCandidate>> {
    old.iter()
        .zip(locs.iter())
        .map(|(old, loc)| {
            if loc.results.is_empty() {
                return old.clone();
            }
            let replaced: HashSet<String> = rules
                .iter()
                .filter(|r| loc.results.iter().any(|(u, _)| *u == r.unimod))
                .flat_map(|r| rule_keys(r))
                .collect();
            merge_candidates(old, &loc.candidates, &replaced)
        })
        .collect()
}

fn run_localize_qpx(
    args: &LocalizeArgs,
    rules: &[&'static PtmRule],
    config: &LocalizeConfig,
    lucxor: Option<&LucXorConfig>,
    t0: Instant,
) -> Result<(), Box<dyn std::error::Error>> {
    let table = read_qpx_psms(&args.id_file)?;
    log::info!(target: "input", "loaded {} PSMs from {}", table.psms.len(), args.id_file.display());
    if table.null_elements_skipped > 0 {
        log::warn!(
            target: "input",
            "{} null element(s) in modification_candidates lists were skipped and are not written back",
            table.null_elements_skipped
        );
    }
    check_distinct_runs(&args.in_file)?;
    let activation = args.activation.as_str();
    let mut pool = lucxor.map(|c| PtmRuns::new(rules, activation, c));
    let mut run_rows: Vec<Vec<usize>> = Vec::new();
    let mut run_locs: Vec<Vec<PsmLocalization>> = Vec::new();
    let mut stats = LocalizeRunStats::default();
    let mut score_secs = 0.0;
    for mzml in &args.in_file {
        let selected = rows_of_run(&table, mzml, &args.id_file)?;
        log::info!(target: "input", "loading spectra from {}", mzml.display());
        let store = SpectrumStore::from_mzml(mzml, Some(2))?;
        log::info!(target: "input", "loaded {} spectra", store.len());
        let psms: Vec<PsmRecord> = selected.iter().map(|&i| table.psms[i].clone()).collect();
        let t_run = Instant::now();
        let (sub_locs, run_stats) = run_localize_batch(
            &psms,
            |p| store.find_spectrum(&p.spectrum_reference, p.scan),
            rules,
            config,
        );
        if let Some(pool) = pool.as_mut() {
            pool.add_run(&psms, |p| {
                store.find_spectrum(&p.spectrum_reference, p.scan)
            })?;
        }
        score_secs += t_run.elapsed().as_secs_f64();
        stats.add(&run_stats);
        run_rows.push(selected);
        run_locs.push(sub_locs);
    }
    let t_fit = Instant::now();
    if let Some(pool) = pool {
        let mut total = LucXorRunStats::default();
        for (sub_locs, (lucxor_locs, run_stats)) in run_locs.iter_mut().zip(pool.finish()) {
            for (loc, lx) in sub_locs.iter_mut().zip(lucxor_locs.iter()) {
                add_lucxor_scores(&mut loc.candidates, lx, rules);
            }
            total.add(&run_stats);
        }
        log_lucxor_summary(&total);
    }
    score_secs += t_fit.elapsed().as_secs_f64();
    let mut locs = vec![PsmLocalization::default(); table.psms.len()];
    for (selected, sub_locs) in run_rows.iter().zip(run_locs) {
        for (&i, loc) in selected.iter().zip(sub_locs) {
            locs[i] = loc;
        }
    }
    let rows = merged_rows(&table.candidates, &locs, rules);
    let out = write_qpx_with_candidates(&table, &rows, &args.out_file)?;
    log_summary(
        &stats,
        score_secs,
        t0.elapsed().as_secs_f64(),
        &out.display().to_string(),
    );
    check_unscored(&stats, &args.id_file, &out)
}

/// Refuses spectra files that are the same run ([`run_stem`]).
fn check_distinct_runs(mzmls: &[PathBuf]) -> Result<(), String> {
    let mut seen = BTreeSet::new();
    for mzml in mzmls {
        let run = run_stem(&mzml.to_string_lossy());
        if !seen.insert(run.clone()) {
            return Err(format!("--in-file lists the run '{run}' more than once"));
        }
    }
    Ok(())
}

pub(crate) fn run_localize(args: LocalizeArgs) -> Result<(), Box<dyn std::error::Error>> {
    let tol = args.fragment_mass_tolerance;
    if !tol.is_finite() || tol <= 0.0 {
        return Err(format!("--fragment-mass-tolerance must be finite and > 0 (got {tol})").into());
    }
    fragment_method(args.activation)?;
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
    let lucxor = match args.score {
        ScoreArg::Phosphors => None,
        ScoreArg::Lucxor => Some(lucxor_config(&args)?),
    };
    let config = LocalizeConfig {
        fragment_tolerance: tol,
        fragment_method_ppm: args.fragment_mass_unit == TolUnit::Ppm,
        add_decoys: args.add_decoys,
        add_neutral_losses: args.add_neutral_losses,
        max_permutations: args.max_num_perm,
    };
    let t0 = Instant::now();
    crate::commands::configure_threads(args.threads);
    if qpx_in {
        return run_localize_qpx(&args, &rules, &config, lucxor.as_ref(), t0);
    }
    if args.in_file.len() > 1 {
        return Err(
            "several --in-file spectra files need a QPX PSM table (*.psm.parquet) with their rows"
                .into(),
        );
    }
    log::info!(target: "input", "loading spectra from {}", args.in_file[0].display());
    let store = SpectrumStore::from_mzml(&args.in_file[0], Some(2))?;
    log::info!(target: "input", "loaded {} spectra", store.len());

    let mut dataset = read_identifications(&args.id_file)?;
    log::info!(target: "input", "loaded {} PSMs from {}", dataset.psms.len(), args.id_file.display());
    let selected = target_rows(&dataset.psms, &args.id_file)?;
    let targets: Cow<[PsmRecord]> = if selected.len() == dataset.psms.len() {
        Cow::Borrowed(&dataset.psms)
    } else {
        Cow::Owned(selected.iter().map(|&i| dataset.psms[i].clone()).collect())
    };
    let t_run = Instant::now();
    let (locs, stats) = run_localize_batch(
        &targets,
        |p| store.find_spectrum(&p.spectrum_reference, p.scan),
        &rules,
        &config,
    );
    let lucxor_locs = run_lucxor(
        &targets,
        |p| store.find_spectrum(&p.spectrum_reference, p.scan),
        &rules,
        &args,
        lucxor.as_ref(),
    )?;
    drop(targets);
    let score_secs = t_run.elapsed().as_secs_f64();
    let mut managed: Vec<String> = rules
        .iter()
        .map(|r| format!("{META_PREFIX}{}_site_probs", r.name))
        .collect();
    if lucxor.is_some() {
        managed.extend(rules.iter().flat_map(|r| lucxor_meta_keys(r)));
    }
    let managed_refs: Vec<&str> = managed.iter().map(String::as_str).collect();
    let mut psms = std::mem::take(&mut dataset.psms);
    for ((&i, loc), lx) in selected.iter().zip(locs.iter()).zip(lucxor_locs.iter()) {
        let mut metas = site_prob_metas(loc, &rules);
        metas.extend(lucxor_metas(lx, &rules));
        psms[i].replace_managed_metas(&managed_refs, metas);
    }
    let out = write_identifications(&args.out_file, &dataset, &psms)?;
    log_summary(
        &stats,
        score_secs,
        t0.elapsed().as_secs_f64(),
        &out.display().to_string(),
    );
    check_unscored(&stats, &args.id_file, &out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use onsite_core::localize::SiteResult;

    fn cand(pos: i32, name: &str, accession: Option<&str>, group: i32) -> ModificationCandidate {
        ModificationCandidate {
            position: pos,
            amino_acid: Some("K".to_string()),
            name: name.to_string(),
            accession: accession.map(str::to_string),
            mass_delta: None,
            probability: Some(0.5),
            assigned: false,
            alternative_group: Some(group),
            scores: Vec::new(),
        }
    }

    fn result() -> SiteResult {
        SiteResult {
            sites: vec![1, 4],
            decoy: vec![false, false],
            probabilities: vec![0.9, 0.1],
            deltas: vec![None, None],
            best_sites: vec![1],
            num_mods: 1,
            ambiguous: true,
            diagnostic_ions: 0,
        }
    }

    #[test]
    fn only_the_classes_scored_on_a_row_replace_its_candidates() {
        let table = PtmTable::embedded().unwrap();
        let rules = [table.get(1).unwrap(), table.get(121).unwrap()];
        let gg = cand(3, "GG", Some("UNIMOD:121"), 1);
        let old = vec![
            vec![gg.clone(), cand(2, "Acetyl", None, 2)],
            vec![gg.clone()],
        ];
        let new = vec![
            cand(2, "Acetyl", Some("UNIMOD:1"), 1),
            cand(5, "Acetyl", Some("UNIMOD:1"), 1),
        ];
        let locs = vec![
            PsmLocalization {
                candidates: new.clone(),
                results: vec![(1, result())],
            },
            PsmLocalization::default(),
        ];
        let rows = merged_rows(&old, &locs, &rules);
        assert_eq!(rows[0].len(), 3, "{:?}", rows[0]);
        assert_eq!(rows[0][0], gg);
        assert_eq!(rows[0][1].accession.as_deref(), Some("UNIMOD:1"));
        assert_eq!(rows[0][1].alternative_group, Some(2));
        assert_eq!(rows[0][2].position, 5);
        assert_eq!(rows[1], old[1]);
    }
}
