//! LucXor (LuciPHOr2) two-stage PTM site localization with CID/HCD models and FLR estimation
//! [cite:fermin2013_luciphor] [cite:fermin2015_luciphor2].
//!
//! Matches `onsite/lucxor/` (`cli.py`, `models.py`, `psm.py`, `peptide.py`, `flr.py`).

pub mod config;
pub mod flr;
pub mod models;
pub mod spectrum;

use std::collections::{BTreeMap, HashSet};

use rayon::prelude::*;

use crate::chemistry::{
    residue_internal_mass, Modification, PeptideSequence, PHOSPHO_MASS, PROTON_MASS, WATER_MASS,
};
use crate::lucxor::config::{LucXorConfig, OXIDATION_MASS};
use crate::lucxor::flr::FlrCalculator;
use crate::lucxor::models::{ChargeModel, LucXorModel, TrainingSample};
use crate::lucxor::spectrum::LucXorSpectrum;
use crate::psm::{format_py_site_dict, MetaValue, PsmRecord};
use crate::spectrum::Spectrum;
use crate::stats::combinations_bounded;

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
    spectrum: LucXorSpectrum,
    num_pps: usize,
    num_rps: usize,
    is_unambiguous: bool,
    has_phospho: bool,
}

#[derive(Debug, Clone)]
struct Round1Outcome {
    /// `(sites_0based, score)` for every real permutation.
    real_perms: Vec<(Vec<usize>, f64)>,
    delta_score_r1: f64,
    is_decoy_r1: bool,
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

/// Run the full two-stage LucXor pipeline over all PSMs in parallel.
pub fn run_lucxor_batch<'a, F>(
    psms: &[PsmRecord],
    lookup_spectrum: F,
    config: &LucXorConfig,
) -> Result<(Vec<PsmRecord>, LucXorRunStats), String>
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

    let prepared: Vec<PrepareOutcome> = psms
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
                    return PrepareOutcome::Error;
                }
            };
            if let Err(err) = seq.validate_modifications() {
                log::warn!(
                    target: "lucxor",
                    "skipping PSM '{}' with unresolved modification: {err}",
                    psm.peptidoform
                );
                return PrepareOutcome::Error;
            }
            let orig_openms = seq.to_openms_string();
            let Some(spec_raw) = lookup_spectrum(psm) else {
                return PrepareOutcome::Error;
            };
            let lspec = LucXorSpectrum::from_spectrum(spec_raw);

            let num_pps = seq
                .residues
                .iter()
                .filter(|&&aa| target_aas.contains(&aa.to_ascii_uppercase()))
                .count();
            let num_rps = seq.count_mod("Phospho") + seq.count_mod("PhosphoDecoy");
            let has_phospho = num_rps > 0;
            let is_unambiguous = num_pps == num_rps;

            PrepareOutcome::Ready(Box::new(PreparedPsm {
                seq,
                orig_openms,
                charge: psm.precursor_charge,
                input_score: norm_scores[idx],
                spectrum: lspec,
                num_pps,
                num_rps,
                is_unambiguous,
                has_phospho,
            }))
        })
        .collect();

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
            PrepareOutcome::Ready(p) => Some(TrainingSample {
                sequence: &p.seq,
                charge: p.charge,
                spectrum: &p.spectrum,
            }),
            PrepareOutcome::Error => None,
        })
        .collect();

    let model = LucXorModel::build(&training_samples, config)?;

    let r1_outcomes: Vec<Option<Round1Outcome>> = prepared
        .par_iter()
        .map(|outcome| {
            let PrepareOutcome::Ready(p) = outcome else {
                return None;
            };
            if !p.has_phospho || p.spectrum.is_empty() {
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
                charge_model,
                config,
                &target_aas,
                &nl_masses,
            ))
        })
        .collect();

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
        training_psms: training_samples.len(),
        flr_real_count,
        flr_decoy_count,
        relocated: 0,
        errors: 0,
    };

    let updated: Vec<(PsmRecord, bool, bool)> = psms
        .par_iter()
        .enumerate()
        .map(|(idx, psm)| {
            let mut out = psm.clone();
            let prep = match &prepared[idx] {
                PrepareOutcome::Ready(p) => p,
                PrepareOutcome::Error => return (out, false, true),
            };

            if !prep.has_phospho {
                let metas = vec![
                    MetaValue::string("search_engine_sequence", prep.orig_openms.clone()),
                    MetaValue::double("Luciphor_pep_score", 0.0),
                    MetaValue::double("Luciphor_global_flr", 1.0),
                    MetaValue::double("Luciphor_local_flr", 1.0),
                    MetaValue::string("Luciphor_site_scores", "{}"),
                ];
                out.score = 0.0;
                out.score_type = "Luciphor_delta_score".to_string();
                out.higher_score_better = true;
                out.replace_managed_metas(LUCXOR_MANAGED_METAS, metas);
                return (out, false, false);
            }

            let Some(r1) = r1_outcomes[idx].as_ref() else {
                let metas = vec![
                    MetaValue::string("search_engine_sequence", prep.orig_openms.clone()),
                    MetaValue::double("Luciphor_pep_score", 0.0),
                    MetaValue::double("Luciphor_global_flr", 1.0),
                    MetaValue::double("Luciphor_local_flr", 1.0),
                    MetaValue::string("Luciphor_site_scores", "{}"),
                ];
                out.score = 0.0;
                out.score_type = "Luciphor_delta_score".to_string();
                out.higher_score_better = true;
                out.replace_managed_metas(LUCXOR_MANAGED_METAS, metas);
                return (out, false, false);
            };

            let (best_seq, pep_score, delta_score, site_scores) =
                finalize_round2(prep, &r1.real_perms);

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
                MetaValue::string("Luciphor_site_scores", format_py_site_dict(&site_scores)),
            ];

            out.peptidoform = new_pf;
            out.score = delta_score;
            out.score_type = "Luciphor_delta_score".to_string();
            out.higher_score_better = true;
            out.replace_managed_metas(LUCXOR_MANAGED_METAS, metas);

            (out, relocated, false)
        })
        .collect();

    let mut out_psms = Vec::with_capacity(updated.len());
    for (rec, relocated, is_err) in updated {
        if is_err {
            stats.errors += 1;
        }
        if relocated {
            stats.relocated += 1;
        }
        out_psms.push(rec);
    }

    Ok((out_psms, stats))
}

fn generate_round1_combos(
    prep: &PreparedPsm,
    real_sites: &[usize],
    decoy_sites: &[usize],
    config: &LucXorConfig,
) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let n = prep.seq.len();
    let num_mods = prep.num_rps;
    let perm_limit = if config.max_num_perm == 0 {
        usize::MAX
    } else {
        config.max_num_perm
    };
    let real_combos = match combinations_bounded(real_sites, num_mods, perm_limit) {
        Some(c) => c,
        None => {
            log::warn!(
                target: "lucxor",
                "skipping peptide '{}' ({} real sites, {} mods): exceeds max_num_perm={}",
                prep.seq.unmodified_string(),
                real_sites.len(),
                num_mods,
                config.max_num_perm
            );
            Vec::new()
        }
    };
    let decoy_combos = if !prep.is_unambiguous {
        match combinations_bounded(decoy_sites, num_mods, perm_limit) {
            Some(c) => c,
            None if config.max_num_perm > 0 && decoy_sites.len() >= num_mods => {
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
                let mut sampled = Vec::with_capacity(config.max_num_perm.min(4096));
                let max_attempts = config.max_num_perm.saturating_mul(4).min(100_000);
                for _ in 0..max_attempts {
                    if sampled.len() >= config.max_num_perm {
                        break;
                    }
                    let mut idx = rng.sample_indices(decoy_sites.len(), num_mods);
                    idx.sort_unstable();
                    let combo: Vec<usize> = idx.into_iter().map(|i| decoy_sites[i]).collect();
                    if seen.insert(combo.clone()) {
                        sampled.push(combo);
                    }
                }
                sampled
            }
            None => Vec::new(),
        }
    } else {
        Vec::new()
    };
    (real_combos, decoy_combos)
}

fn score_psm_round1(
    prep: &PreparedPsm,
    charge_model: &ChargeModel,
    config: &LucXorConfig,
    target_aas: &HashSet<u8>,
    nl_masses: &[f64],
) -> Round1Outcome {
    let n = prep.seq.len();
    let num_mods = prep.num_rps;
    if n < 2 || num_mods == 0 || prep.charge < 2 {
        return Round1Outcome {
            real_perms: Vec::new(),
            delta_score_r1: 0.0,
            is_decoy_r1: false,
        };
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
    for (i, &aa) in prep.seq.residues.iter().enumerate() {
        let is_t = target_aas.contains(&aa.to_ascii_uppercase());
        target_prefix[i + 1] = target_prefix[i] + usize::from(is_t);
    }
    let total_targets = target_prefix[n];

    let mut real_sites = Vec::new();
    let mut decoy_sites = Vec::new();
    for (i, &aa) in prep.seq.residues.iter().enumerate() {
        if target_aas.contains(&aa.to_ascii_uppercase()) {
            real_sites.push(i);
        } else {
            decoy_sites.push(i);
        }
    }

    let max_z = prep.charge.min(config.max_charge_state.max(2));
    if max_z < 2 {
        return Round1Outcome {
            real_perms: Vec::new(),
            delta_score_r1: 0.0,
            is_decoy_r1: false,
        };
    }

    let (real_combos, decoy_combos) =
        generate_round1_combos(prep, &real_sites, &decoy_sites, config);

    let score_combo = |sites: &[usize], is_decoy: bool| -> f64 {
        let tol = if is_decoy {
            config.fragment_mass_tolerance * 2.0
        } else {
            config.fragment_mass_tolerance
        };

        let mut mod_prefix = vec![0usize; n + 1];
        for &p in sites {
            if p < n {
                for slot in &mut mod_prefix[p + 1..] {
                    *slot += 1;
                }
            }
        }
        let total_mods = mod_prefix[n];

        let mut theo_mz = Vec::with_capacity(
            n.saturating_mul(2)
                .saturating_mul(max_z as usize)
                .min(16_384),
        );
        let mut ion_types = Vec::with_capacity(
            n.saturating_mul(2)
                .saturating_mul(max_z as usize)
                .min(16_384),
        );

        let mod_mass = if is_decoy {
            config.decoy_mass
        } else {
            PHOSPHO_MASS
        };
        for z in 1..max_z {
            let zf = z as f64;
            for i in 2..n {
                let b_mods = mod_prefix[i] as f64;
                let b_ox = ox_prefix[i] as f64;
                let b_mass =
                    cumsum[i] + b_mods * mod_mass + b_ox * OXIDATION_MASS + PROTON_MASS * zf;
                let b_mz = b_mass / zf;
                if b_mz > config.min_mz {
                    theo_mz.push(b_mz);
                    ion_types.push(b'b');
                    if target_prefix[i] > 0 {
                        for &nl in nl_masses {
                            let nl_mz = (b_mass + nl) / zf;
                            if nl_mz > config.min_mz {
                                theo_mz.push(nl_mz);
                                ion_types.push(b'b');
                            }
                        }
                    }
                }
            }
            for i in 1..(n - 1) {
                let y_mods = (total_mods - mod_prefix[i]) as f64;
                let y_ox = (ox_prefix[n] - ox_prefix[i]) as f64;
                let y_mass = (total_unmod_mass - cumsum[i])
                    + y_mods * mod_mass
                    + y_ox * OXIDATION_MASS
                    + WATER_MASS
                    + PROTON_MASS * zf;
                let y_mz = y_mass / zf;
                if y_mz > config.min_mz {
                    theo_mz.push(y_mz);
                    ion_types.push(b'y');
                    if (total_targets - target_prefix[i]) > 0 {
                        for &nl in nl_masses {
                            let nl_mz = (y_mass + nl) / zf;
                            if nl_mz > config.min_mz {
                                theo_mz.push(nl_mz);
                                ion_types.push(b'y');
                            }
                        }
                    }
                }
            }
        }

        if theo_mz.is_empty() {
            return 0.0;
        }

        let matched =
            prep.spectrum
                .match_ions(&theo_mz, &ion_types, tol, config.fragment_mass_unit_ppm);

        let mut total = 0.0f64;
        for (orig_idx, itype, mass_diff) in matched {
            let norm_i = prep.spectrum.norm_intensity[orig_idx];
            let int_m = charge_model.log_density_int(itype, norm_i);
            let int_u = charge_model.log_density_int(b'n', norm_i);
            let dist_m = charge_model.log_density_dist(mass_diff);

            let mut int_score = int_m - int_u;
            let mut dist_score = dist_m;
            if !int_score.is_finite() {
                int_score = 0.0;
            }
            if !dist_score.is_finite() {
                dist_score = 0.0;
            }
            let ps = (int_score + dist_score).max(0.0);
            total += ps;
        }
        total
    };

    let real_perms: Vec<(Vec<usize>, f64)> = real_combos
        .into_iter()
        .map(|sites| {
            let s = score_combo(&sites, false);
            (sites, s)
        })
        .collect();
    let decoy_perms: Vec<(Vec<usize>, f64)> = decoy_combos
        .into_iter()
        .map(|sites| {
            let s = score_combo(&sites, true);
            (sites, s)
        })
        .collect();

    if real_perms.is_empty() {
        return Round1Outcome {
            real_perms,
            delta_score_r1: 0.0,
            is_decoy_r1: false,
        };
    }

    let mut all_scores: Vec<f64> = real_perms.iter().map(|x| x.1).collect();
    if !prep.is_unambiguous {
        all_scores.extend(decoy_perms.iter().map(|x| x.1));
    }
    all_scores.sort_by(|a, b| b.total_cmp(a));

    let top_score = all_scores[0];
    let delta_score_r1 = if prep.is_unambiguous || all_scores.len() == 1 {
        top_score
    } else {
        top_score - all_scores[1]
    };

    let top_rounded = round_6(top_score);
    let best_is_real =
        prep.is_unambiguous || real_perms.iter().any(|(_, s)| round_6(*s) == top_rounded);
    let is_decoy_r1 = !best_is_real;

    Round1Outcome {
        real_perms,
        delta_score_r1,
        is_decoy_r1,
    }
}

fn finalize_round2(
    prep: &PreparedPsm,
    real_perms: &[(Vec<usize>, f64)],
) -> (PeptideSequence, f64, f64, BTreeMap<usize, f64>) {
    if real_perms.is_empty() {
        return (prep.seq.clone(), 0.0, 0.0, BTreeMap::new());
    }

    let mut scores: Vec<f64> = real_perms.iter().map(|x| x.1).collect();
    scores.sort_by(|a, b| b.total_cmp(a));

    let pep_score = scores[0];
    let delta_score = if prep.is_unambiguous || scores.len() == 1 {
        pep_score
    } else {
        pep_score - scores[1]
    };

    let mut best_idx = 0usize;
    for i in 1..real_perms.len() {
        if real_perms[i].1 > real_perms[best_idx].1 {
            best_idx = i;
        }
    }
    let best_sites = &real_perms[best_idx].0;

    let mut localized = prep.seq.without_target_phospho(true);
    for &pos in best_sites {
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

    let mut all_sites: HashSet<usize> = HashSet::new();
    for (sites, _) in real_perms {
        for &s in sites {
            all_sites.insert(s);
        }
    }
    let mut site_scores = BTreeMap::new();
    for s in all_sites {
        let mut best_with: Option<f64> = None;
        let mut best_without: Option<f64> = None;
        for (sites, sc) in real_perms {
            if sites.contains(&s) {
                best_with = Some(best_with.map_or(*sc, |cur| cur.max(*sc)));
            } else {
                best_without = Some(best_without.map_or(*sc, |cur| cur.max(*sc)));
            }
        }
        if let Some(bw) = best_with {
            let val = match best_without {
                None => bw,
                Some(bwo) => bw - bwo,
            };
            site_scores.insert(s + 1, val);
        }
    }

    (localized, pep_score, delta_score, site_scores)
}

#[inline]
fn round_6(v: f64) -> f64 {
    (v * 1_000_000.0).round() / 1_000_000.0
}
