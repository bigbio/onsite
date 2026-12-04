//! LucXor (LuciPHOr2) two-stage PTM site localization with CID/HCD models and FLR estimation
//! [cite:fermin2013_luciphor] [cite:fermin2015_luciphor2].
//!
//! Matches `onsite/lucxor/` (`cli.py`, `models.py`, `psm.py`, `peptide.py`, `flr.py`).

pub mod config;
pub mod flr;
pub mod models;
pub mod spectrum;

use std::collections::{BTreeMap, HashMap, HashSet};

use rayon::prelude::*;

use crate::chemistry::{
    residue_internal_mass, Modification, PeptideSequence, PHOSPHO_MASS, PROTON_MASS, WATER_MASS,
};
use crate::lucxor::config::{LucXorConfig, OXIDATION_MASS};
use crate::lucxor::flr::FlrCalculator;
use crate::lucxor::models::{ChargeModel, LucXorModel, TrainingSample};
use crate::lucxor::spectrum::{LucXorSpectrum, MatchScratch};
use crate::psm::{format_py_site_dict, MetaValue, PsmRecord};
use crate::spectrum::Spectrum;
use crate::stats::{binomial_coeff_u64, for_each_combination};

const LUCXOR_MANAGED_METAS: &[&str] = &[
    "search_engine_sequence",
    "Luciphor_pep_score",
    "Luciphor_global_flr",
    "Luciphor_local_flr",
    "Luciphor_site_scores",
];

#[derive(Debug, Clone, Default)]
pub struct LucXorRunStats {
    pub total: usize,
    pub phospho: usize,
    pub training_psms: usize,
    pub flr_real_count: usize,
    pub flr_decoy_count: usize,
    pub relocated: usize,
    pub errors: usize,
}

#[derive(Debug, Clone)]
struct PreparedPsm {
    seq: PeptideSequence,
    orig_openms: String,
    charge: i32,
    input_score: f64,
    spec_idx: Option<usize>,
    num_pps: usize,
    num_rps: usize,
    is_unambiguous: bool,
    has_phospho: bool,
}

#[derive(Debug, Clone)]
struct Round1Outcome {
    delta_score_r1: f64,
    is_decoy_r1: bool,
    has_real_perms: bool,
    best_sites: Vec<usize>,
    pep_score: f64,
    delta_score_r2: f64,
    site_scores: BTreeMap<usize, f64>,
}

/// Detect score type, direction, and per-PSM normalized score matching `lucxor/cli.py:348-437`.
fn normalize_input_scores(psms: &[PsmRecord]) -> (String, bool, Vec<f64>) {
    let has_pep = psms
        .iter()
        .any(|p| p.posterior_error_probability.is_finite());

    let (score_type, mut higher_better) = if has_pep {
        ("Posterior Error Probability".to_string(), true)
    } else if let Some(first) = psms.first() {
        let st = if first.score_type.is_empty() {
            "score".to_string()
        } else {
            first.score_type.clone()
        };
        (st, first.higher_score_better)
    } else {
        ("score".to_string(), true)
    };

    let st_lower = score_type.to_ascii_lowercase();
    let is_prob = [
        "posterior error probability",
        "pep",
        "q-value",
        "qvalue",
        "ms:1001493",
        "ms:1001491",
    ]
    .iter()
    .any(|k| st_lower.contains(k));

    if is_prob {
        higher_better = true;
    }

    let scores: Vec<f64> = psms
        .iter()
        .map(|p| {
            let raw = if has_pep {
                if p.posterior_error_probability.is_finite() {
                    p.posterior_error_probability
                } else {
                    let row_st = p.score_type.to_ascii_lowercase();
                    let row_is_pep = row_st.is_empty()
                        || row_st.contains("posterior error")
                        || row_st == "pep"
                        || row_st.contains("percolator:pep")
                        || row_st.contains("ms-gf:pep")
                        || row_st.contains("ms:1001493")
                        || row_st.contains("ms:1002056");
                    p.additional_scores
                        .iter()
                        .find(|a| a.score_name == score_type)
                        .map(|a| a.score_value)
                        .unwrap_or(if row_is_pep { p.score } else { f64::NAN })
                }
            } else {
                p.additional_scores
                    .iter()
                    .find(|a| a.score_name == score_type)
                    .map(|a| a.score_value)
                    .unwrap_or(p.score)
            };
            if is_prob && (0.0..=1.0).contains(&raw) {
                1.0 - raw
            } else {
                raw
            }
        })
        .collect();

    (score_type, higher_better, scores)
}

fn resolve_modeling_threshold(config: &LucXorConfig, score_type: &str, all_scores: &[f64]) -> f64 {
    if let Some(explicit) = config.modeling_score_threshold {
        return explicit;
    }
    let st_lower = score_type.to_ascii_lowercase();
    let is_prob = [
        "posterior error probability",
        "pep",
        "q-value",
        "qvalue",
        "ms:1001493",
        "ms:1001491",
    ]
    .iter()
    .any(|k| st_lower.contains(k));
    if is_prob {
        return 0.95;
    }
    let is_evalue = [
        "evalue",
        "e-value",
        "expect",
        "specevalue",
        "ms:1002052",
        "ms:1002257",
    ]
    .iter()
    .any(|k| st_lower.contains(k));
    if is_evalue {
        return 0.01;
    }
    let is_raw = ["rawscore", "ms:1002049", "xcorr", "comet:xcorr"]
        .iter()
        .any(|k| st_lower.contains(k));
    if is_raw {
        let mut valid: Vec<f64> = all_scores
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .collect();
        if valid.is_empty() {
            return 0.0;
        }
        valid.sort_by(|a, b| a.total_cmp(b));
        let n = valid.len();
        return if n % 2 == 1 {
            valid[n / 2]
        } else {
            0.5 * (valid[n / 2 - 1] + valid[n / 2])
        };
    }
    0.95
}

enum PrepareOutcome {
    Ready(Box<PreparedPsm>),
    Error,
}

fn prepare_lucxor_inputs<'a, F>(
    psms: &[PsmRecord],
    norm_scores: &[f64],
    target_aas: &HashSet<u8>,
    lookup_spectrum: F,
) -> (Vec<PrepareOutcome>, Vec<LucXorSpectrum>)
where
    F: Fn(&PsmRecord) -> Option<&'a Spectrum> + Sync,
{
    let mut prepared_raw: Vec<(PrepareOutcome, Option<&'a Spectrum>)> = psms
        .par_iter()
        .enumerate()
        .map(|(idx, psm)| {
            let seq = match PeptideSequence::parse(&psm.peptidoform) {
                Ok(s) => s,
                Err(err) => {
                    log::warn!(
                        target: "lucxor",
                        "failed to parse peptidoform '{}': {err}",
                        psm.peptidoform
                    );
                    return (PrepareOutcome::Error, None);
                }
            };
            if let Err(err) = seq.validate_modifications() {
                log::warn!(
                    target: "lucxor",
                    "skipping PSM '{}' with unresolved modification: {err}",
                    psm.peptidoform
                );
                return (PrepareOutcome::Error, None);
            }
            let orig_openms = seq.to_openms_string();
            let Some(spec_raw) = lookup_spectrum(psm) else {
                return (PrepareOutcome::Error, None);
            };

            let num_pps = seq
                .residues
                .iter()
                .filter(|&&aa| target_aas.contains(&aa.to_ascii_uppercase()))
                .count();
            let num_rps = seq.count_mod("Phospho") + seq.count_mod("PhosphoDecoy");
            let has_phospho = num_rps > 0;
            let is_unambiguous = num_pps == num_rps;

            (
                PrepareOutcome::Ready(Box::new(PreparedPsm {
                    seq,
                    orig_openms,
                    charge: psm.precursor_charge,
                    input_score: norm_scores[idx],
                    spec_idx: None,
                    num_pps,
                    num_rps,
                    is_unambiguous,
                    has_phospho,
                })),
                if has_phospho { Some(spec_raw) } else { None },
            )
        })
        .collect();

    let mut unique_specs: Vec<&'a Spectrum> = Vec::new();
    let mut ptr_to_idx: HashMap<usize, usize> = HashMap::new();
    for (outcome, spec_opt) in &mut prepared_raw {
        if let (PrepareOutcome::Ready(p), Some(spec)) = (outcome, *spec_opt) {
            let ptr_key = (spec as *const Spectrum) as usize;
            let sidx = *ptr_to_idx.entry(ptr_key).or_insert_with(|| {
                let id = unique_specs.len();
                unique_specs.push(spec);
                id
            });
            p.spec_idx = Some(sidx);
        }
    }
    drop(ptr_to_idx);

    let lucxor_specs: Vec<LucXorSpectrum> = unique_specs
        .par_iter()
        .map(|spec| LucXorSpectrum::from_spectrum(spec))
        .collect();
    let prepared: Vec<PrepareOutcome> = prepared_raw.into_iter().map(|(o, _)| o).collect();
    (prepared, lucxor_specs)
}

fn apply_lucxor_output_in_place(
    psm: &mut PsmRecord,
    outcome: &PrepareOutcome,
    r1_opt: Option<&Round1Outcome>,
    flr_calc: &FlrCalculator,
) -> (bool, bool) {
    let prep = match outcome {
        PrepareOutcome::Ready(p) => p,
        PrepareOutcome::Error => return (false, true),
    };

    let Some(r1) = r1_opt.filter(|_| prep.has_phospho) else {
        let metas = vec![
            MetaValue::string("search_engine_sequence", prep.orig_openms.clone()),
            MetaValue::double("Luciphor_pep_score", 0.0),
            MetaValue::double("Luciphor_global_flr", 1.0),
            MetaValue::double("Luciphor_local_flr", 1.0),
            MetaValue::string("Luciphor_site_scores", "{}"),
        ];
        psm.score = 0.0;
        psm.score_type = "Luciphor_delta_score".to_string();
        psm.higher_score_better = true;
        psm.replace_managed_metas(LUCXOR_MANAGED_METAS, metas);
        return (false, false);
    };

    let best_seq = build_localized_sequence(prep, r1);
    let pep_score = r1.pep_score;
    let delta_score = r1.delta_score_r2;

    let (global_flr, local_flr) = if delta_score > flr_calc.min_delta_score {
        flr_calc.find_closest_flr(delta_score)
    } else {
        (1.0, 1.0)
    };

    let orig_canonical = prep.seq.to_proforma_unimod().to_ascii_uppercase();
    let new_pf = best_seq.to_proforma_unimod().to_ascii_uppercase();
    let relocated = orig_canonical != new_pf;

    let metas = vec![
        MetaValue::string("search_engine_sequence", prep.orig_openms.clone()),
        MetaValue::double("Luciphor_pep_score", pep_score),
        MetaValue::double("Luciphor_global_flr", global_flr),
        MetaValue::double("Luciphor_local_flr", local_flr),
        MetaValue::string("Luciphor_site_scores", format_py_site_dict(&r1.site_scores)),
    ];

    psm.peptidoform = new_pf;
    psm.score = delta_score;
    psm.score_type = "Luciphor_delta_score".to_string();
    psm.higher_score_better = true;
    psm.replace_managed_metas(LUCXOR_MANAGED_METAS, metas);
    (relocated, false)
}

/// Run the full two-stage LucXor pipeline over all PSMs in parallel, mutating `psms` in place.
pub fn run_lucxor_batch_in_place<'a, F>(
    psms: &mut [PsmRecord],
    lookup_spectrum: F,
    config: &LucXorConfig,
) -> Result<LucXorRunStats, String>
where
    F: Fn(&PsmRecord) -> Option<&'a Spectrum> + Sync,
{
    if !config.fragment_mass_tolerance.is_finite() || config.fragment_mass_tolerance <= 0.0 {
        return Err("fragment_mass_tolerance must be finite and > 0".to_string());
    }
    let target_aas = config.target_amino_acids();
    let nl_masses = config.parsed_neutral_loss_masses();
    let (score_type, higher_better, norm_scores) = normalize_input_scores(psms);
    let model_thresh = resolve_modeling_threshold(config, &score_type, &norm_scores);

    let (prepared, lucxor_specs) =
        prepare_lucxor_inputs(psms, &norm_scores, &target_aas, lookup_spectrum);

    let mut phospho_count = 0usize;
    let mut train_indices: Vec<usize> = Vec::new();
    for (idx, outcome) in prepared.iter().enumerate() {
        let PrepareOutcome::Ready(p) = outcome else {
            continue;
        };
        if p.num_pps > 0 && p.num_rps > 0 {
            phospho_count += 1;
            let passes = if higher_better {
                p.input_score >= model_thresh
            } else {
                p.input_score <= model_thresh
            };
            if passes {
                train_indices.push(idx);
            }
        }
    }

    let training_samples: Vec<TrainingSample<'_>> = train_indices
        .iter()
        .filter_map(|&idx| match &prepared[idx] {
            PrepareOutcome::Ready(p) => p.spec_idx.map(|sidx| TrainingSample {
                sequence: &p.seq,
                charge: p.charge,
                spectrum: &lucxor_specs[sidx],
            }),
            PrepareOutcome::Error => None,
        })
        .collect();

    let model = LucXorModel::build(&training_samples, config)?;
    let training_psms = training_samples.len();
    drop(training_samples);

    let r1_outcomes: Vec<Option<Round1Outcome>> = prepared
        .par_iter()
        .map(|outcome| {
            let PrepareOutcome::Ready(p) = outcome else {
                return None;
            };
            let sidx = p.spec_idx?;
            let lspec = &lucxor_specs[sidx];
            if !p.has_phospho || lspec.is_empty() {
                return None;
            }
            if config.scoring_threshold.is_finite() && config.scoring_threshold > 0.0 {
                let passes_scoring = if higher_better {
                    p.input_score.is_finite() && p.input_score >= config.scoring_threshold
                } else {
                    p.input_score.is_finite() && p.input_score <= config.scoring_threshold
                };
                if !passes_scoring {
                    return None;
                }
            }
            let charge_model = model.get_charge_model(p.charge)?;
            Some(score_psm_round1(
                p,
                lspec,
                charge_model,
                config,
                &target_aas,
                &nl_masses,
            ))
        })
        .collect();

    drop(lucxor_specs);

    let mut flr_calc = FlrCalculator::new(config.min_delta_score);
    for out in r1_outcomes.iter().flatten() {
        if out.delta_score_r1.is_finite() && out.delta_score_r1 > flr_calc.min_delta_score {
            flr_calc.add_psm(out.delta_score_r1, out.is_decoy_r1);
        }
    }
    let flr_real_count = flr_calc.real_scores.len();
    let flr_decoy_count = flr_calc.decoy_scores.len();
    flr_calc.fit();

    let mut stats = LucXorRunStats {
        total: psms.len(),
        phospho: phospho_count,
        training_psms,
        flr_real_count,
        flr_decoy_count,
        relocated: 0,
        errors: 0,
    };

    let flags: Vec<(bool, bool)> = psms
        .par_iter_mut()
        .enumerate()
        .map(|(idx, psm)| {
            apply_lucxor_output_in_place(psm, &prepared[idx], r1_outcomes[idx].as_ref(), &flr_calc)
        })
        .collect();

    for (relocated, is_err) in flags {
        if is_err {
            stats.errors += 1;
        }
        if relocated {
            stats.relocated += 1;
        }
    }

    Ok(stats)
}

/// Run the full two-stage LucXor pipeline over all PSMs in parallel.
pub fn run_lucxor_batch<'a, F>(
    psms: &[PsmRecord],
    lookup_spectrum: F,
    config: &LucXorConfig,
) -> Result<(Vec<PsmRecord>, LucXorRunStats), String>
where
    F: Fn(&PsmRecord) -> Option<&'a Spectrum> + Sync,
{
    let mut updated = psms.to_vec();
    let stats = run_lucxor_batch_in_place(&mut updated, lookup_spectrum, config)?;
    Ok((updated, stats))
}

struct Round1ScoringContext<'a> {
    n: usize,
    max_z: i32,
    cumsum: Vec<f64>,
    total_unmod_mass: f64,
    ox_prefix: Vec<usize>,
    target_prefix: Vec<usize>,
    total_targets: usize,
    spec: &'a LucXorSpectrum,
    charge_model: &'a ChargeModel,
    config: &'a LucXorConfig,
    nl_masses: &'a [f64],
}

struct Round1Scratch {
    mod_prefix: Vec<usize>,
    theo_mz: Vec<f64>,
    ion_types: Vec<u8>,
    match_scratch: MatchScratch,
}

impl Round1Scratch {
    fn new(n: usize, max_z: i32) -> Self {
        let cap = n
            .saturating_mul(2)
            .saturating_mul(max_z.max(1) as usize)
            .min(16_384);
        Self {
            mod_prefix: vec![0usize; n + 1],
            theo_mz: Vec::with_capacity(cap),
            ion_types: Vec::with_capacity(cap),
            match_scratch: MatchScratch::new(),
        }
    }
}

#[inline]
fn update_top2(top1: &mut f64, top2: &mut f64, count: &mut usize, score: f64) {
    if *count == 0 {
        *top1 = score;
    } else if score.total_cmp(top1).is_gt() {
        *top2 = *top1;
        *top1 = score;
    } else if *count == 1 || score.total_cmp(top2).is_gt() {
        *top2 = score;
    }
    *count += 1;
}

fn score_combo(
    ctx: &Round1ScoringContext<'_>,
    scratch: &mut Round1Scratch,
    sites: &[usize],
    is_decoy: bool,
) -> f64 {
    let n = ctx.n;
    let tol = if is_decoy {
        ctx.config.fragment_mass_tolerance * 2.0
    } else {
        ctx.config.fragment_mass_tolerance
    };

    scratch.mod_prefix.fill(0);
    for &p in sites {
        if p < n {
            scratch.mod_prefix[p + 1] += 1;
        }
    }
    for i in 1..=n {
        scratch.mod_prefix[i] += scratch.mod_prefix[i - 1];
    }
    let total_mods = scratch.mod_prefix[n];

    scratch.theo_mz.clear();
    scratch.ion_types.clear();

    let mod_mass = if is_decoy {
        ctx.config.decoy_mass
    } else {
        PHOSPHO_MASS
    };
    let min_mz = ctx.config.min_mz;
    for z in 1..ctx.max_z {
        let zf = z as f64;
        for i in 2..n {
            let b_mods = scratch.mod_prefix[i] as f64;
            let b_ox = ctx.ox_prefix[i] as f64;
            let b_mass =
                ctx.cumsum[i] + b_mods * mod_mass + b_ox * OXIDATION_MASS + PROTON_MASS * zf;
            let b_mz = b_mass / zf;
            if b_mz > min_mz {
                scratch.theo_mz.push(b_mz);
                scratch.ion_types.push(b'b');
                if ctx.target_prefix[i] > 0 {
                    for &nl in ctx.nl_masses {
                        let nl_mz = (b_mass + nl) / zf;
                        if nl_mz > min_mz {
                            scratch.theo_mz.push(nl_mz);
                            scratch.ion_types.push(b'b');
                        }
                    }
                }
            }
        }
        for i in 1..(n - 1) {
            let y_mods = (total_mods - scratch.mod_prefix[i]) as f64;
            let y_ox = (ctx.ox_prefix[n] - ctx.ox_prefix[i]) as f64;
            let y_mass = (ctx.total_unmod_mass - ctx.cumsum[i])
                + y_mods * mod_mass
                + y_ox * OXIDATION_MASS
                + WATER_MASS
                + PROTON_MASS * zf;
            let y_mz = y_mass / zf;
            if y_mz > min_mz {
                scratch.theo_mz.push(y_mz);
                scratch.ion_types.push(b'y');
                if (ctx.total_targets - ctx.target_prefix[i]) > 0 {
                    for &nl in ctx.nl_masses {
                        let nl_mz = (y_mass + nl) / zf;
                        if nl_mz > min_mz {
                            scratch.theo_mz.push(nl_mz);
                            scratch.ion_types.push(b'y');
                        }
                    }
                }
            }
        }
    }

    if scratch.theo_mz.is_empty() {
        return 0.0;
    }

    ctx.spec.match_ions_with_scratch(
        &scratch.theo_mz,
        &scratch.ion_types,
        tol,
        ctx.config.fragment_mass_unit_ppm,
        &mut scratch.match_scratch,
    );
    scratch.match_scratch.touched.sort_unstable();

    let mut total = 0.0f64;
    for &peak_idx in &scratch.match_scratch.touched {
        let itype = scratch.match_scratch.best_ion_type[peak_idx];
        let mass_diff = scratch.match_scratch.best_mass_diff[peak_idx];
        let norm_i = ctx.spec.norm_intensity[peak_idx];
        let int_m = ctx.charge_model.log_density_int(itype, norm_i);
        let int_u = ctx.charge_model.log_density_int(b'n', norm_i);
        let dist_m = ctx.charge_model.log_density_dist(mass_diff);

        let mut int_score = int_m - int_u;
        let mut dist_score = dist_m;
        if !int_score.is_finite() {
            int_score = 0.0;
        }
        if !dist_score.is_finite() {
            dist_score = 0.0;
        }
        total += (int_score + dist_score).max(0.0);
    }
    total
}

fn empty_round1_outcome() -> Round1Outcome {
    Round1Outcome {
        delta_score_r1: 0.0,
        is_decoy_r1: false,
        has_real_perms: false,
        best_sites: Vec::new(),
        pep_score: 0.0,
        delta_score_r2: 0.0,
        site_scores: BTreeMap::new(),
    }
}

fn score_psm_round1(
    prep: &PreparedPsm,
    spec: &LucXorSpectrum,
    charge_model: &ChargeModel,
    config: &LucXorConfig,
    target_aas: &HashSet<u8>,
    nl_masses: &[f64],
) -> Round1Outcome {
    let n = prep.seq.len();
    let num_mods = prep.num_rps;
    let max_z = prep.charge.min(config.max_charge_state.max(2));
    if n < 2 || num_mods == 0 || prep.charge < 2 || max_z < 2 {
        return empty_round1_outcome();
    }

    let mut cumsum = vec![0.0f64; n + 1];
    for (i, &aa) in prep.seq.residues.iter().enumerate() {
        cumsum[i + 1] = cumsum[i] + residue_internal_mass(aa).unwrap_or(0.0);
    }
    let total_unmod_mass = cumsum[n];

    let mut ox_prefix = vec![0usize; n + 1];
    for i in 0..n {
        let is_non_target = prep.seq.residue_mods[i]
            .iter()
            .any(|m| !m.is_info_only() && !m.is_target_phospho(true));
        ox_prefix[i + 1] = ox_prefix[i] + usize::from(is_non_target);
    }

    let mut target_prefix = vec![0usize; n + 1];
    let mut real_sites = Vec::new();
    let mut decoy_sites = Vec::new();
    for (i, &aa) in prep.seq.residues.iter().enumerate() {
        let is_t = target_aas.contains(&aa.to_ascii_uppercase());
        target_prefix[i + 1] = target_prefix[i] + usize::from(is_t);
        if is_t {
            real_sites.push(i);
        } else {
            decoy_sites.push(i);
        }
    }
    let total_targets = target_prefix[n];

    const UNBOUNDED_SAFETY_CAP: u64 = 1_000_000;
    let perm_limit = if config.max_num_perm == 0 {
        UNBOUNDED_SAFETY_CAP
    } else {
        config.max_num_perm as u64
    };
    let real_total = binomial_coeff_u64(real_sites.len(), num_mods);
    if real_total == 0 {
        return empty_round1_outcome();
    }
    if real_total > perm_limit {
        log::warn!(
            target: "lucxor",
            "skipping peptide '{}' ({} real sites, {} mods): exceeds max_num_perm={}",
            prep.seq.unmodified_string(),
            real_sites.len(),
            num_mods,
            config.max_num_perm
        );
        return empty_round1_outcome();
    }

    let ctx = Round1ScoringContext {
        n,
        max_z,
        cumsum,
        total_unmod_mass,
        ox_prefix,
        target_prefix,
        total_targets,
        spec,
        charge_model,
        config,
        nl_masses,
    };
    let mut scratch = Round1Scratch::new(n, max_z);

    let mut all_top1 = 0.0f64;
    let mut all_top2 = 0.0f64;
    let mut all_count = 0usize;
    let mut real_top1 = 0.0f64;
    let mut real_top2 = 0.0f64;
    let mut real_count = 0usize;
    let mut best_real_strict = f64::NEG_INFINITY;
    let mut best_sites: Vec<usize> = Vec::with_capacity(num_mods);
    let mut best_with: Vec<Option<f64>> = vec![None; real_sites.len()];
    let mut best_without: Vec<Option<f64>> = vec![None; real_sites.len()];

    for_each_combination(&real_sites, num_mods, |sites| {
        let s = score_combo(&ctx, &mut scratch, sites, false);
        update_top2(&mut all_top1, &mut all_top2, &mut all_count, s);
        update_top2(&mut real_top1, &mut real_top2, &mut real_count, s);
        if real_count == 1 || s > best_real_strict {
            best_real_strict = s;
            best_sites.clear();
            best_sites.extend_from_slice(sites);
        }
        let mut ci = 0usize;
        for (j, &site_pos) in real_sites.iter().enumerate() {
            if ci < sites.len() && sites[ci] == site_pos {
                best_with[j] = Some(best_with[j].map_or(s, |cur| cur.max(s)));
                ci += 1;
            } else {
                best_without[j] = Some(best_without[j].map_or(s, |cur| cur.max(s)));
            }
        }
    });

    if !prep.is_unambiguous && decoy_sites.len() >= num_mods {
        let decoy_total = binomial_coeff_u64(decoy_sites.len(), num_mods);
        if decoy_total <= perm_limit {
            for_each_combination(&decoy_sites, num_mods, |sites| {
                let s = score_combo(&ctx, &mut scratch, sites, true);
                update_top2(&mut all_top1, &mut all_top2, &mut all_count, s);
            });
        } else if config.max_num_perm > 0 {
            log::warn!(
                target: "lucxor",
                "subsampling decoy permutations for '{}' to max_num_perm={}",
                prep.seq.unmodified_string(),
                config.max_num_perm
            );
            let mut rng = crate::lucxor::config::SimpleRng::new(
                config.seed ^ (n as u64).wrapping_mul(0x9e37_79b9),
            );
            let mut seen: HashSet<Vec<usize>> =
                HashSet::with_capacity(config.max_num_perm.min(4096));
            let max_attempts = config.max_num_perm.saturating_mul(4).min(100_000);
            for _ in 0..max_attempts {
                if seen.len() >= config.max_num_perm {
                    break;
                }
                let mut idx = rng.sample_indices(decoy_sites.len(), num_mods);
                idx.sort_unstable();
                let combo: Vec<usize> = idx.into_iter().map(|i| decoy_sites[i]).collect();
                if seen.insert(combo.clone()) {
                    let s = score_combo(&ctx, &mut scratch, &combo, true);
                    update_top2(&mut all_top1, &mut all_top2, &mut all_count, s);
                }
            }
        }
    }

    let delta_score_r1 = if prep.is_unambiguous || all_count <= 1 {
        all_top1
    } else {
        all_top1 - all_top2
    };
    let best_is_real = prep.is_unambiguous || round_6(real_top1) == round_6(all_top1);
    let delta_score_r2 = if prep.is_unambiguous || real_count <= 1 {
        real_top1
    } else {
        real_top1 - real_top2
    };

    let mut site_scores = BTreeMap::new();
    for (j, &site_pos) in real_sites.iter().enumerate() {
        if let Some(bw) = best_with[j] {
            let val = match best_without[j] {
                None => bw,
                Some(bwo) => bw - bwo,
            };
            site_scores.insert(site_pos + 1, val);
        }
    }

    Round1Outcome {
        delta_score_r1,
        is_decoy_r1: !best_is_real,
        has_real_perms: real_count > 0,
        best_sites,
        pep_score: real_top1,
        delta_score_r2,
        site_scores,
    }
}

fn build_localized_sequence(prep: &PreparedPsm, r1: &Round1Outcome) -> PeptideSequence {
    if !r1.has_real_perms {
        return prep.seq.clone();
    }
    let mut localized = prep.seq.without_target_phospho(true);
    for &pos in &r1.best_sites {
        let aa = localized.residues[pos].to_ascii_uppercase();
        localized.add_residue_mod(
            pos,
            if aa == b'A' {
                Modification::phospho_decoy()
            } else {
                Modification::phospho()
            },
        );
    }
    localized
}

#[inline]
fn round_6(v: f64) -> f64 {
    (v * 1_000_000.0).round() / 1_000_000.0
}
