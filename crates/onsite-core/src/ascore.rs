//! AScore phosphorylation site localization algorithm [cite:beausoleil2006_ascore].
//!
//! Matches `onsite/ascore/ascore.py` and `onsite/ascore/cli.py` for exact numerical
//! and metadata parity, accelerated with pure-Rust spectrum generation and `rayon`.

use std::collections::BTreeMap;

use rayon::prelude::*;

use crate::chemistry::{Modification, PeptideSequence};
use crate::psm::{format_py_site_dict, MetaValue, PsmRecord};
use crate::spectrum::{Peak, PreparedBackbone, Spectrum};
use crate::stats::{binomial_p_ge, combinations_bounded};

#[derive(Debug, Clone)]
pub struct AScoreConfig {
    pub fragment_mass_tolerance: f64,
    pub fragment_tolerance_ppm: bool,
    pub max_peptide_length: usize,
    pub max_permutations: usize,
    pub add_decoys: bool,
    pub unambiguous_score: f64,
}

impl Default for AScoreConfig {
    fn default() -> Self {
        Self {
            fragment_mass_tolerance: 0.05,
            fragment_tolerance_ppm: false,
            max_peptide_length: 40,
            max_permutations: 16384,
            add_decoys: false,
            unambiguous_score: 1000.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct AScoreResult {
    pub localized_sequence: PeptideSequence,
    /// Best (minimum across sites) AScore, or `-1.0` when unscored.
    pub best_ascore: f64,
    /// Weighted peptide score of top permutation (or `1000.0` if unambiguous, `-1.0` if unscored).
    pub pep_score: f64,
    /// Ordered per-site AScores corresponding to `AScore_1`, `AScore_2`, ...
    pub ordered_site_ascores: Vec<f64>,
    /// 0-based residue position -> AScore.
    pub site_scores_0based: BTreeMap<usize, f64>,
    /// ProForma string with `[Phospho|score=0.xxxx]` annotations, if scored.
    pub proforma: Option<String>,
    /// Number of regular `(Phospho)` on the localized sequence.
    pub regular_phospho_count: usize,
    /// Number of `(PhosphoDecoy)` on the localized sequence.
    pub phospho_decoy_count: usize,
    /// True if localization was computed (including unambiguous single-isoform cases).
    pub scored: bool,
}

#[inline]
fn is_phospho_site(aa: u8) -> bool {
    matches!(aa.to_ascii_uppercase(), b'S' | b'T' | b'Y')
}

#[inline]
fn is_phospho_decoy_site(aa: u8) -> bool {
    aa.eq_ignore_ascii_case(&b'A')
}

pub struct AScore {
    pub config: AScoreConfig,
}

impl AScore {
    pub fn new(config: AScoreConfig) -> Self {
        Self { config }
    }

    /// Compute AScore localization for a single peptide sequence against an MS2 spectrum.
    ///
    /// Peptides exceeding `config.max_peptide_length` (default 40, when non-zero) are returned
    /// unscored (`scored = false`, `best_ascore = -1.0`, no `AScore_N` entries) rather than
    /// fabricating padded `1000.0` confidence scores.
    pub fn compute(&self, seq: &PeptideSequence, real_spectrum: &Spectrum) -> AScoreResult {
        let regular_in = seq.count_mod("Phospho");
        let decoy_in = seq.count_mod("PhosphoDecoy");
        let unscored = || AScoreResult {
            localized_sequence: seq.clone(),
            best_ascore: -1.0,
            pep_score: -1.0,
            ordered_site_ascores: Vec::new(),
            site_scores_0based: BTreeMap::new(),
            proforma: None,
            regular_phospho_count: regular_in,
            phospho_decoy_count: decoy_in,
            scored: false,
        };

        if real_spectrum.is_empty() {
            return unscored();
        }
        if !self.config.add_decoys && decoy_in > 0 {
            return unscored();
        }
        if !self.config.fragment_mass_tolerance.is_finite()
            || self.config.fragment_mass_tolerance <= 0.0
        {
            return unscored();
        }
        if self.config.max_peptide_length > 0 && seq.len() > self.config.max_peptide_length {
            return unscored();
        }

        if !self.config.unambiguous_score.is_finite() {
            return unscored();
        }

        let mut sorted_peaks: Vec<Peak> = real_spectrum
            .peaks
            .iter()
            .copied()
            .filter(|p| {
                p.mz.is_finite() && p.intensity.is_finite() && p.mz >= 0.0 && p.intensity >= 0.0
            })
            .collect();
        if sorted_peaks.is_empty() {
            return unscored();
        }

        let n_events = if self.config.add_decoys {
            regular_in + decoy_in
        } else {
            regular_in
        };

        let seq_without_phospho = if self.config.add_decoys {
            seq.without_mods(&["Phospho", "PhosphoDecoy"])
        } else {
            seq.without_mods(&["Phospho"])
        };

        let sites = self.get_sites(&seq_without_phospho);
        if n_events == 0 || sites.is_empty() || sites.len() < n_events {
            return unscored();
        }

        if sites.len() == n_events {
            let mut localized_seq = seq_without_phospho;
            let mut site_scores = BTreeMap::new();
            let mut ordered = Vec::with_capacity(sites.len());
            for &s in &sites {
                let aa = localized_seq.residues[s];
                let mod_item = if is_phospho_site(aa) {
                    Modification::phospho()
                } else {
                    Modification::phospho_decoy()
                };
                localized_seq.add_residue_mod(s, mod_item);
                site_scores.insert(s, self.config.unambiguous_score);
                ordered.push(self.config.unambiguous_score);
            }
            let proforma = self.generate_proforma(&localized_seq, &site_scores);
            let reg_cnt = localized_seq.count_mod("Phospho");
            let dec_cnt = localized_seq.count_mod("PhosphoDecoy");
            return AScoreResult {
                localized_sequence: localized_seq,
                best_ascore: self.config.unambiguous_score,
                pep_score: self.config.unambiguous_score,
                ordered_site_ascores: ordered,
                site_scores_0based: site_scores,
                proforma: Some(proforma),
                regular_phospho_count: reg_cnt,
                phospho_decoy_count: dec_cnt,
                scored: true,
            };
        }

        let permutations =
            match combinations_bounded(&sites, n_events, self.config.max_permutations) {
                Some(p) if !p.is_empty() => p,
                _ => return unscored(),
            };

        let Ok(backbone) =
            PreparedBackbone::from_peptidoform(&seq_without_phospho, self.config.add_decoys)
        else {
            return unscored();
        };

        sorted_peaks.sort_by(|a, b| a.mz.total_cmp(&b.mz));
        let max_mz = sorted_peaks.last().map(|p| p.mz).unwrap_or(0.0);

        let windows_depth_mz = peak_picking_depth_arrays(&sorted_peaks);
        let depth_peaks: [Vec<f64>; 10] = std::array::from_fn(|d| {
            let mut merged = Vec::with_capacity(windows_depth_mz.len() * (d + 1));
            for win in &windows_depth_mz {
                merged.extend_from_slice(&win[d]);
            }
            merged.sort_by(|a, b| a.total_cmp(b));
            merged
        });
        let base_p = self.compute_base_probability(max_mz);

        let mut mz_buf = Vec::with_capacity(seq_without_phospho.len().saturating_mul(2));
        let mut peptide_site_scores: Vec<[f64; 10]> = Vec::with_capacity(permutations.len());
        for perm in &permutations {
            backbone.fill_ascore_mz(perm, &mut mz_buf);
            let n_total = mz_buf.len();
            let mut scores = [0.0f64; 10];
            for (d_idx, exp_mz) in depth_peaks.iter().enumerate() {
                let n_matched = self.count_matched_mz(&mz_buf, exp_mz);
                let p = ((d_idx + 1) as f64) * base_p;
                let cum = binomial_p_ge(n_total, n_matched, p);
                let cum_safe = if cum <= 0.0 { 1e-300 } else { cum };
                scores[d_idx] = (-10.0 * cum_safe.log10()).abs();
            }
            peptide_site_scores.push(scores);
        }

        let mut ranking: Vec<(f64, usize)> = peptide_site_scores
            .iter()
            .enumerate()
            .map(|(i, s)| (weighted_peptide_score(s), i))
            .collect();
        ranking.sort_by(|a, b| a.0.total_cmp(&b.0));

        if ranking.len() < 2 {
            return unscored();
        }

        let (peptide1_score, best_idx) = ranking[ranking.len() - 1];
        let (peptide2_score, _) = ranking[ranking.len() - 2];
        let mut localized_seq = seq_without_phospho;
        for &pos in &permutations[best_idx] {
            let aa = localized_seq.residues[pos];
            if is_phospho_site(aa) {
                localized_seq.add_residue_mod(pos, Modification::phospho());
            } else if self.config.add_decoys && is_phospho_decoy_site(aa) {
                localized_seq.add_residue_mod(pos, Modification::phospho_decoy());
            }
        }

        let site_candidates =
            determine_highest_scoring_permutations(&peptide_site_scores, &permutations, &ranking);

        let mut ordered_ascores = Vec::with_capacity(site_candidates.len());
        let mut site2score = BTreeMap::new();
        let mut mz_buf1 = Vec::with_capacity(localized_seq.len().saturating_mul(2));
        let mut mz_buf2 = Vec::with_capacity(localized_seq.len().saturating_mul(2));

        for cand in &site_candidates {
            let ascore = if peptide1_score == peptide2_score {
                0.0
            } else {
                backbone.fill_ascore_mz(&permutations[cand.seq_1], &mut mz_buf1);
                backbone.fill_ascore_mz(&permutations[cand.seq_2], &mut mz_buf2);
                let diff_first = self.spectrum_difference(&mz_buf1, &mz_buf2);
                let diff_second = self.spectrum_difference(&mz_buf2, &mz_buf1);
                if diff_first.is_empty() || diff_second.is_empty() {
                    0.0
                } else {
                    let n1 = diff_first.len();
                    let n2 = diff_second.len();
                    let p = (cand.peak_depth as f64) * base_p;
                    let d_idx = cand.peak_depth - 1;

                    let matched1 = self.count_matched_mz(&diff_first, &depth_peaks[d_idx]);
                    let matched2 = self.count_matched_mz(&diff_second, &depth_peaks[d_idx]);
                    let mut p_first = binomial_p_ge(n1, matched1, p);
                    let mut p_second = binomial_p_ge(n2, matched2, p);
                    if p_first <= 0.0 {
                        p_first = 1e-100;
                    }
                    if p_second <= 0.0 {
                        p_second = 1e-100;
                    }
                    let s1 = (-10.0 * p_first.log10()).abs();
                    let s2 = (-10.0 * p_second.log10()).abs();
                    s1 - s2
                }
            };

            ordered_ascores.push(ascore);
            site2score.insert(cand.first_site, ascore);
        }

        let proforma = self.generate_proforma(&localized_seq, &site2score);
        let reg_cnt = localized_seq.count_mod("Phospho");
        let dec_cnt = localized_seq.count_mod("PhosphoDecoy");

        while ordered_ascores.len() < reg_cnt {
            ordered_ascores.push(self.config.unambiguous_score);
        }
        let cli_best = ordered_ascores
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let final_best = if cli_best.is_finite() { cli_best } else { -1.0 };

        AScoreResult {
            localized_sequence: localized_seq,
            best_ascore: final_best,
            pep_score: peptide1_score,
            ordered_site_ascores: ordered_ascores,
            site_scores_0based: site2score,
            proforma: Some(proforma),
            regular_phospho_count: reg_cnt,
            phospho_decoy_count: dec_cnt,
            scored: true,
        }
    }

    fn get_sites(&self, seq: &PeptideSequence) -> Vec<usize> {
        let mut sites = Vec::new();
        for (i, &aa) in seq.residues.iter().enumerate() {
            if seq.has_non_info_mod_at(i) {
                continue;
            }
            if is_phospho_site(aa) || (self.config.add_decoys && is_phospho_decoy_site(aa)) {
                sites.push(i);
            }
        }
        sites
    }

    fn compute_base_probability(&self, max_mz: f64) -> f64 {
        let mut p = 2.0 * self.config.fragment_mass_tolerance / 100.0;
        if self.config.fragment_tolerance_ppm {
            p *= max_mz * 1e-6;
        }
        p
    }

    fn compare_mz(&self, mz1: f64, mz2: f64) -> i8 {
        let mut tol = self.config.fragment_mass_tolerance;
        if self.config.fragment_tolerance_ppm {
            tol = tol * ((mz1 + mz2) / 2.0) / 1.0e6;
        }
        let err = mz1 - mz2;
        if err < -tol {
            -1
        } else if err > tol {
            1
        } else {
            0
        }
    }

    fn spectrum_difference(&self, spec1: &[f64], spec2: &[f64]) -> Vec<f64> {
        let mut res = Vec::with_capacity(spec1.len());
        let (mut i, mut j) = (0usize, 0usize);
        while i < spec1.len() && j < spec2.len() {
            let mz1 = spec1[i];
            let mz2 = spec2[j];
            match self.compare_mz(mz1, mz2) {
                -1 => {
                    res.push(mz1);
                    i += 1;
                }
                1 => {
                    j += 1;
                }
                _ => {
                    j += 1;
                    while j < spec2.len() && self.compare_mz(mz1, spec2[j]) == 0 {
                        j += 1;
                    }
                    i += 1;
                    while i < spec1.len() && self.compare_mz(spec1[i], mz2) == 0 {
                        i += 1;
                    }
                }
            }
        }
        while i < spec1.len() {
            res.push(spec1[i]);
            i += 1;
        }
        res
    }

    fn count_matched_mz(&self, th_mz: &[f64], window_mz: &[f64]) -> usize {
        let mut matched = 0usize;
        let (mut ti, mut wi) = (0usize, 0usize);
        let ppm = self.config.fragment_tolerance_ppm;
        let base_tol = self.config.fragment_mass_tolerance;
        while ti < th_mz.len() && wi < window_mz.len() {
            let t = th_mz[ti];
            let w = window_mz[wi];
            let tol = if ppm {
                base_tol * ((t + w) / 2.0) / 1.0e6
            } else {
                base_tol
            };
            if (t - w).abs() <= tol {
                matched += 1;
                ti += 1;
                wi += 1;
            } else if t < w {
                ti += 1;
            } else {
                wi += 1;
            }
        }
        matched
    }

    fn generate_proforma(&self, seq: &PeptideSequence, ascores: &BTreeMap<usize, f64>) -> String {
        let mut result = String::with_capacity(seq.len() * 3 + 16);
        if !seq.nterm_mods.is_empty() {
            for nt in &seq.nterm_mods {
                result.push('[');
                result.push_str(nt.canonical_name());
                result.push(']');
            }
            result.push('-');
        }
        for (i, &aa) in seq.residues.iter().enumerate() {
            result.push(aa as char);
            let mods_here = seq.residue_mods.get(i).map(|v| v.as_slice()).unwrap_or(&[]);
            if let Some(&ascore) = ascores.get(&i) {
                let prob = (1.0 - 10.0f64.powf(-ascore / 10.0)).clamp(0.0, 1.0);
                let mut wrote_scored = false;
                for m in mods_here {
                    if m.is_target_phospho(self.config.add_decoys) {
                        let label = if m.is_phospho_decoy() {
                            "PhosphoDecoy"
                        } else {
                            "Phospho"
                        };
                        result.push_str(&format!("[{label}|score={prob:.4}]"));
                        wrote_scored = true;
                    } else {
                        result.push('[');
                        result.push_str(m.canonical_name());
                        result.push(']');
                    }
                }
                if !wrote_scored {
                    let mod_name = if is_phospho_site(aa) {
                        Some("Phospho")
                    } else if self.config.add_decoys && is_phospho_decoy_site(aa) {
                        Some("PhosphoDecoy")
                    } else {
                        None
                    };
                    if let Some(label) = mod_name {
                        result.push_str(&format!("[{label}|score={prob:.4}]"));
                    }
                }
            } else {
                for m in mods_here {
                    result.push('[');
                    result.push_str(m.canonical_name());
                    result.push(']');
                }
            }
        }
        if !seq.cterm_mods.is_empty() {
            result.push('-');
            for ct in &seq.cterm_mods {
                result.push('[');
                result.push_str(ct.canonical_name());
                result.push(']');
            }
        }
        result
    }
}

struct SiteCandidate {
    first_site: usize,
    seq_1: usize,
    seq_2: usize,
    peak_depth: usize,
}

fn determine_highest_scoring_permutations(
    peptide_site_scores: &[[f64; 10]],
    permutations: &[Vec<usize>],
    ranking: &[(f64, usize)],
) -> Vec<SiteCandidate> {
    let mut out = Vec::new();
    if ranking.len() <= 1 {
        return out;
    }
    let best_idx = ranking[ranking.len() - 1].1;
    let best_sites = &permutations[best_idx];

    for i in 0..best_sites.len() {
        let mut rank_index = (ranking.len() as isize) - 2;
        let mut not_found = true;

        while not_found && rank_index >= 0 {
            let cur_perm = &permutations[ranking[rank_index as usize].1];
            for (j, site) in best_sites.iter().enumerate() {
                if j == i {
                    if cur_perm.contains(site) {
                        not_found = true;
                        break;
                    } else {
                        not_found = false;
                    }
                } else if !cur_perm.contains(site) {
                    not_found = true;
                    break;
                } else {
                    not_found = false;
                }
            }
            if not_found {
                rank_index -= 1;
            }
        }

        if rank_index >= 0 {
            let seq_2 = ranking[rank_index as usize].1;
            let mut max_diff = 0.0f64;
            let mut peak_depth = 1usize;
            for depth in 1..=10 {
                let diff = peptide_site_scores[best_idx][depth - 1]
                    - peptide_site_scores[seq_2][depth - 1];
                if diff > max_diff {
                    max_diff = diff;
                    peak_depth = depth;
                }
            }
            out.push(SiteCandidate {
                first_site: best_sites[i],
                seq_1: best_idx,
                seq_2,
                peak_depth,
            });
        }
    }
    out
}

fn weighted_peptide_score(s: &[f64; 10]) -> f64 {
    (s[0] * 0.5
        + s[1] * 0.75
        + s[2]
        + s[3]
        + s[4]
        + s[5]
        + s[6] * 0.75
        + s[7] * 0.5
        + s[8] * 0.25
        + s[9] * 0.25)
        / 7.0
}

/// Partition m/z-sorted spectrum into 100 Da windows, keep top-10 by intensity descending,
/// and precompute sorted m/z slices for depths 1..=10.
fn peak_picking_depth_arrays(sorted_peaks: &[Peak]) -> Vec<[Vec<f64>; 10]> {
    if sorted_peaks.is_empty() {
        return Vec::new();
    }
    let lower = (sorted_peaks[0].mz / 100.0).floor() * 100.0;
    if !lower.is_finite() {
        return Vec::new();
    }

    let mut out = Vec::new();
    let mut it = 0usize;

    while it < sorted_peaks.len() {
        let cur_mz = sorted_peaks[it].mz;
        let k = ((cur_mz - lower) / 100.0).ceil().max(1.0);
        let mut win_upper = lower + k * 100.0;
        if !win_upper.is_finite() || win_upper < cur_mz {
            win_upper = cur_mz;
        }
        let start = it;
        while it < sorted_peaks.len() && sorted_peaks[it].mz <= win_upper {
            it += 1;
        }
        if it == start {
            it += 1;
        }
        let mut win: Vec<Peak> = sorted_peaks[start..it].to_vec();
        win.sort_by(|a, b| b.intensity.total_cmp(&a.intensity));
        win.truncate(10);

        let depth_arr: [Vec<f64>; 10] = std::array::from_fn(|d| {
            let take_n = (d + 1).min(win.len());
            let mut mzs: Vec<f64> = win[..take_n].iter().map(|p| p.mz).collect();
            mzs.sort_by(|a, b| a.total_cmp(b));
            mzs
        });
        out.push(depth_arr);
    }

    out
}

const ASCORE_MANAGED_METAS: &[&str] = &[
    "search_engine_sequence",
    "regular_phospho_count",
    "phospho_decoy_count",
    "AScore_pep_score",
    "AScore_site_scores",
    "ProForma",
    "AScore_",
];

#[derive(Debug, Clone, Default)]
pub struct AScoreRunStats {
    pub total: usize,
    pub processed: usize,
    pub phospho: usize,
    pub relocated: usize,
    pub errors: usize,
}

/// Run AScore in parallel, mutating `psms` in place to avoid cloning large `PsmRecord` batches.
pub fn run_ascore_batch_in_place<'a, F>(
    psms: &mut [PsmRecord],
    lookup_spectrum: F,
    config: &AScoreConfig,
) -> AScoreRunStats
where
    F: Fn(&PsmRecord) -> Option<&'a Spectrum> + Sync,
{
    let scorer = AScore::new(config.clone());

    let flags: Vec<(bool, bool, bool)> = psms
        .par_iter_mut()
        .map(|psm| {
            let seq = match PeptideSequence::parse(&psm.peptidoform) {
                Ok(s) => s,
                Err(err) => {
                    log::warn!(
                        target: "ascore",
                        "failed to parse peptidoform '{}': {err}",
                        psm.peptidoform
                    );
                    return (false, false, true);
                }
            };
            if let Err(err) = seq.validate_modifications() {
                log::warn!(
                    target: "ascore",
                    "skipping PSM '{}' with unresolved modification: {err}",
                    psm.peptidoform
                );
                return (false, false, true);
            }
            let orig_openms = seq.to_openms_string();

            let has_phospho = seq.count_mod("Phospho") > 0 || seq.count_mod("PhosphoDecoy") > 0;
            if !has_phospho {
                let metas = vec![
                    MetaValue::string("search_engine_sequence", orig_openms),
                    MetaValue::int("regular_phospho_count", 0),
                    MetaValue::int("phospho_decoy_count", 0),
                    MetaValue::double("AScore_pep_score", -1.0),
                ];
                psm.replace_managed_metas(ASCORE_MANAGED_METAS, metas);
                psm.score = -1.0;
                psm.score_type = "PhosphoScore".to_string();
                psm.higher_score_better = true;
                return (false, false, false);
            }

            let Some(spec) = lookup_spectrum(psm) else {
                return (false, false, true);
            };

            let res = scorer.compute(&seq, spec);
            let orig_canonical = seq.to_proforma_unimod();
            let new_pf = res.localized_sequence.to_proforma_unimod();
            let relocated = orig_canonical != new_pf;

            let mut metas = vec![
                MetaValue::string("search_engine_sequence", orig_openms),
                MetaValue::int("regular_phospho_count", res.regular_phospho_count as i64),
                MetaValue::int("phospho_decoy_count", res.phospho_decoy_count as i64),
                MetaValue::double("AScore_pep_score", res.pep_score),
            ];
            for (i, &sc) in res.ordered_site_ascores.iter().enumerate() {
                metas.push(MetaValue::double(format!("AScore_{}", i + 1), sc));
            }
            if let Some(ref pf_str) = res.proforma {
                metas.push(MetaValue::string("ProForma", pf_str.clone()));
            }
            if !res.site_scores_0based.is_empty() {
                let one_based: BTreeMap<usize, f64> = res
                    .site_scores_0based
                    .iter()
                    .map(|(&k, &v)| (k + 1, v))
                    .collect();
                metas.push(MetaValue::string(
                    "AScore_site_scores",
                    format_py_site_dict(&one_based),
                ));
            }

            psm.peptidoform = new_pf;
            psm.score = res.best_ascore;
            psm.score_type = "PhosphoScore".to_string();
            psm.higher_score_better = true;
            psm.replace_managed_metas(ASCORE_MANAGED_METAS, metas);

            (res.regular_phospho_count > 0, relocated, false)
        })
        .collect();

    let mut stats = AScoreRunStats {
        total: psms.len(),
        ..Default::default()
    };
    for (is_phospho, relocated, is_err) in flags {
        if is_err {
            stats.errors += 1;
        } else {
            stats.processed += 1;
            if is_phospho {
                stats.phospho += 1;
            }
            if relocated {
                stats.relocated += 1;
            }
        }
    }
    stats
}

/// Run AScore in parallel over a slice of PSMs given a spectrum lookup closure.
pub fn run_ascore_batch<'a, F>(
    psms: &[PsmRecord],
    lookup_spectrum: F,
    config: &AScoreConfig,
) -> (Vec<PsmRecord>, AScoreRunStats)
where
    F: Fn(&PsmRecord) -> Option<&'a Spectrum> + Sync,
{
    let mut updated = psms.to_vec();
    let stats = run_ascore_batch_in_place(&mut updated, lookup_spectrum, config);
    (updated, stats)
}
