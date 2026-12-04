//! AScore phosphorylation site localization algorithm [cite:beausoleil2006_ascore].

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
    pub best_ascore: f64,
    pub pep_score: f64,
    pub ordered_site_ascores: Vec<f64>,
    pub site_scores_0based: BTreeMap<usize, f64>,
    pub proforma: Option<String>,
    pub regular_phospho_count: usize,
    pub phospho_decoy_count: usize,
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

fn apply_phospho_sites(seq: &mut PeptideSequence, sites: &[usize], add_decoys: bool) {
    for &pos in sites {
        let aa = seq.residues[pos];
        if is_phospho_site(aa) {
            seq.add_residue_mod(pos, Modification::phospho());
        } else if add_decoys && is_phospho_decoy_site(aa) {
            seq.add_residue_mod(pos, Modification::phospho_decoy());
        }
    }
}

pub struct AScore {
    pub config: AScoreConfig,
}

impl AScore {
    pub fn new(config: AScoreConfig) -> Self {
        Self { config }
    }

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

        if real_spectrum.is_empty()
            || (!self.config.add_decoys && decoy_in > 0)
            || !self.config.fragment_mass_tolerance.is_finite()
            || self.config.fragment_mass_tolerance <= 0.0
            || (self.config.max_peptide_length > 0 && seq.len() > self.config.max_peptide_length)
            || !self.config.unambiguous_score.is_finite()
        {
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
        let seq_without_phospho = seq.without_target_phospho(self.config.add_decoys);
        let sites = self.get_sites(&seq_without_phospho);
        if n_events == 0 || sites.len() < n_events {
            return unscored();
        }

        if sites.len() == n_events {
            let mut localized_seq = seq_without_phospho;
            apply_phospho_sites(&mut localized_seq, &sites, self.config.add_decoys);
            let site_scores: BTreeMap<usize, f64> = sites
                .iter()
                .map(|&s| (s, self.config.unambiguous_score))
                .collect();
            let proforma = self.generate_proforma(&localized_seq, &site_scores);
            return AScoreResult {
                regular_phospho_count: localized_seq.count_mod("Phospho"),
                phospho_decoy_count: localized_seq.count_mod("PhosphoDecoy"),
                localized_sequence: localized_seq,
                best_ascore: self.config.unambiguous_score,
                pep_score: self.config.unambiguous_score,
                ordered_site_ascores: vec![self.config.unambiguous_score; sites.len()],
                site_scores_0based: site_scores,
                proforma: Some(proforma),
                scored: true,
            };
        }

        let Some(permutations) =
            combinations_bounded(&sites, n_events, self.config.max_permutations)
                .filter(|p| p.len() >= 2)
        else {
            return unscored();
        };
        let Ok(backbone) =
            PreparedBackbone::from_peptidoform(&seq_without_phospho, self.config.add_decoys)
        else {
            return unscored();
        };

        sorted_peaks.sort_by(|a, b| a.mz.total_cmp(&b.mz));
        let max_mz = sorted_peaks.last().map(|p| p.mz).unwrap_or(0.0);
        let depth_peaks = build_depth_peaks(&sorted_peaks);
        let base_p = self.compute_base_probability(max_mz);

        let mut mz_buf = Vec::with_capacity(seq_without_phospho.len().saturating_mul(2));
        let peptide_site_scores: Vec<[f64; 10]> = permutations
            .iter()
            .map(|perm| {
                backbone.fill_ascore_mz(perm, &mut mz_buf);
                let n_total = mz_buf.len();
                std::array::from_fn(|d_idx| {
                    let n_matched = self.count_matched_mz(&mz_buf, &depth_peaks[d_idx]);
                    let cum = binomial_p_ge(n_total, n_matched, ((d_idx + 1) as f64) * base_p);
                    (-10.0 * cum.max(1e-300).log10()).abs()
                })
            })
            .collect();

        let mut ranking: Vec<(f64, usize)> = peptide_site_scores
            .iter()
            .enumerate()
            .map(|(i, s)| (weighted_peptide_score(s), i))
            .collect();
        ranking.sort_by(|a, b| a.0.total_cmp(&b.0));

        let (peptide1_score, best_idx) = ranking[ranking.len() - 1];
        let (peptide2_score, _) = ranking[ranking.len() - 2];
        let mut localized_seq = seq_without_phospho;
        apply_phospho_sites(
            &mut localized_seq,
            &permutations[best_idx],
            self.config.add_decoys,
        );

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
                let diff1 = self.spectrum_difference(&mz_buf1, &mz_buf2);
                let diff2 = self.spectrum_difference(&mz_buf2, &mz_buf1);
                if diff1.is_empty() || diff2.is_empty() {
                    0.0
                } else {
                    let p = (cand.peak_depth as f64) * base_p;
                    let exp = &depth_peaks[cand.peak_depth - 1];
                    let p1 = binomial_p_ge(diff1.len(), self.count_matched_mz(&diff1, exp), p)
                        .max(1e-100);
                    let p2 = binomial_p_ge(diff2.len(), self.count_matched_mz(&diff2, exp), p)
                        .max(1e-100);
                    (-10.0 * p1.log10()).abs() - (-10.0 * p2.log10()).abs()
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

        AScoreResult {
            localized_sequence: localized_seq,
            best_ascore: if cli_best.is_finite() { cli_best } else { -1.0 },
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
        seq.residues
            .iter()
            .enumerate()
            .filter_map(|(i, &aa)| {
                (!seq.has_non_info_mod_at(i)
                    && (is_phospho_site(aa)
                        || (self.config.add_decoys && is_phospho_decoy_site(aa))))
                .then_some(i)
            })
            .collect()
    }

    fn compute_base_probability(&self, max_mz: f64) -> f64 {
        let p = 2.0 * self.config.fragment_mass_tolerance / 100.0;
        if self.config.fragment_tolerance_ppm {
            p * max_mz * 1e-6
        } else {
            p
        }
    }

    fn compare_mz(&self, mz1: f64, mz2: f64) -> i8 {
        let tol = if self.config.fragment_tolerance_ppm {
            self.config.fragment_mass_tolerance * ((mz1 + mz2) / 2.0) / 1.0e6
        } else {
            self.config.fragment_mass_tolerance
        };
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
            let (mz1, mz2) = (spec1[i], spec2[j]);
            match self.compare_mz(mz1, mz2) {
                -1 => {
                    res.push(mz1);
                    i += 1;
                }
                1 => j += 1,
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
        res.extend_from_slice(&spec1[i..]);
        res
    }

    fn count_matched_mz(&self, th_mz: &[f64], window_mz: &[f64]) -> usize {
        let mut matched = 0usize;
        let (mut ti, mut wi) = (0usize, 0usize);
        let (ppm, base_tol) = (
            self.config.fragment_tolerance_ppm,
            self.config.fragment_mass_tolerance,
        );
        while ti < th_mz.len() && wi < window_mz.len() {
            let (t, w) = (th_mz[ti], window_mz[wi]);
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
        let mut out = String::with_capacity(seq.len() * 3 + 16);
        if !seq.nterm_mods.is_empty() {
            for nt in &seq.nterm_mods {
                out.push_str(&format!("[{}]", nt.canonical_name()));
            }
            out.push('-');
        }
        for (i, &aa) in seq.residues.iter().enumerate() {
            out.push(aa as char);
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
                        out.push_str(&format!("[{label}|score={prob:.4}]"));
                        wrote_scored = true;
                    } else {
                        out.push_str(&format!("[{}]", m.canonical_name()));
                    }
                }
                if !wrote_scored {
                    let label = if is_phospho_site(aa) {
                        Some("Phospho")
                    } else if self.config.add_decoys && is_phospho_decoy_site(aa) {
                        Some("PhosphoDecoy")
                    } else {
                        None
                    };
                    if let Some(l) = label {
                        out.push_str(&format!("[{l}|score={prob:.4}]"));
                    }
                }
            } else {
                for m in mods_here {
                    out.push_str(&format!("[{}]", m.canonical_name()));
                }
            }
        }
        if !seq.cterm_mods.is_empty() {
            out.push('-');
            for ct in &seq.cterm_mods {
                out.push_str(&format!("[{}]", ct.canonical_name()));
            }
        }
        out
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

    for (i, &first_site) in best_sites.iter().enumerate() {
        let partner = ranking[..ranking.len() - 1]
            .iter()
            .rev()
            .find(|&&(_, idx)| {
                let cur = &permutations[idx];
                best_sites
                    .iter()
                    .enumerate()
                    .all(|(j, s)| (j != i) == cur.contains(s))
            });
        if let Some(&(_, seq_2)) = partner {
            let (mut max_diff, mut peak_depth) = (0.0f64, 1usize);
            for depth in 1..=10 {
                let diff = peptide_site_scores[best_idx][depth - 1]
                    - peptide_site_scores[seq_2][depth - 1];
                if diff > max_diff {
                    max_diff = diff;
                    peak_depth = depth;
                }
            }
            out.push(SiteCandidate {
                first_site,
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

fn build_depth_peaks(sorted_peaks: &[Peak]) -> [Vec<f64>; 10] {
    let mut depth_peaks: [Vec<f64>; 10] = std::array::from_fn(|_| Vec::new());
    if sorted_peaks.is_empty() {
        return depth_peaks;
    }
    let lower = (sorted_peaks[0].mz / 100.0).floor() * 100.0;
    if !lower.is_finite() {
        return depth_peaks;
    }

    let mut it = 0usize;
    let mut win = Vec::with_capacity(64);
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
        win.clear();
        win.extend_from_slice(&sorted_peaks[start..it]);
        win.sort_by(|a, b| b.intensity.total_cmp(&a.intensity));
        win.truncate(10);
        for (d, peaks_d) in depth_peaks.iter_mut().enumerate() {
            peaks_d.extend(win.iter().take(d + 1).map(|p| p.mz));
        }
    }
    for peaks_d in &mut depth_peaks {
        peaks_d.sort_by(|a, b| a.total_cmp(b));
    }
    depth_peaks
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
