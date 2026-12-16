//! Site localization for any modification of the PTM table ([`crate::ptm`]).
//!
//! Isoforms are scored with the PhosphoRS binomial model [cite:taus2011_phosphors]; the
//! probability of a site is the share of `1 / P` mass of the isoforms that place the
//! modification there. With `add_decoys`, the rule's decoy residue joins the candidate sites
//! so that a global FLR can be estimated from decoy-best PSMs [cite:ramsbottom2022_ptm_flr].
//! Results are written as QPX modification candidates ([`ModificationCandidate`]).
//!
//! The LucXor model [cite:fermin2013_luciphor] can score the same classes
//! ([`crate::lucxor::ptmbatch`]); its results ([`LucXorLocalization`]) are added to the
//! candidates with [`add_lucxor_scores`].

use std::collections::BTreeMap;

use rayon::prelude::*;

use crate::chemistry::PeptideSequence;
use crate::phosphors::{score_isomer_space, PhosphoRSConfig};
use crate::psm::{AdditionalScore, ModificationCandidate, PsmRecord};
use crate::ptm::{label_swap, PtmRule};
use crate::spectrum::{PreparedBackbone, Spectrum};
use crate::stats::binomial_coeff_u64;

/// Candidate score: best `-10 log10 P` of an isoform with the site minus the best without it.
pub const SITE_DELTA_SCORE: &str = "onsite_site_delta";
/// Candidate score: number of the rule's diagnostic ions found in the spectrum.
pub const DIAGNOSTIC_SCORE: &str = "onsite_diagnostic_ions";
/// Candidate score: LucXor delta score of the PSM (best minus second-best target placement).
pub const LUCXOR_DELTA_SCORE: &str = "onsite_lucxor_delta";
/// Candidate score: LucXor local false localization rate of the PSM.
pub const LUCXOR_LOCAL_FLR_SCORE: &str = "onsite_lucxor_local_flr";
/// Candidate score: LucXor global false localization rate of the PSM.
pub const LUCXOR_GLOBAL_FLR_SCORE: &str = "onsite_lucxor_global_flr";
/// Candidate score: LucXor score of the best placement with the site minus the best without it.
pub const LUCXOR_SITE_SCORE: &str = "onsite_lucxor_site_score";
/// Isoform limit applied when `max_permutations` is 0 (no user limit), the same as LucXor's.
pub const ISOFORM_SAFETY_CAP: u64 = 1_000_000;

#[derive(Debug, Clone)]
pub struct LocalizeConfig {
    pub fragment_tolerance: f64,
    pub fragment_method_ppm: bool,
    pub add_decoys: bool,
    pub add_neutral_losses: bool,
    pub max_permutations: usize,
}

impl Default for LocalizeConfig {
    fn default() -> Self {
        let p = PhosphoRSConfig::default();
        Self {
            fragment_tolerance: p.fragment_tolerance,
            fragment_method_ppm: p.fragment_method_ppm,
            add_decoys: false,
            add_neutral_losses: p.add_neutral_losses,
            max_permutations: p.max_permutations,
        }
    }
}

impl LocalizeConfig {
    fn scorer(&self) -> PhosphoRSConfig {
        PhosphoRSConfig {
            fragment_tolerance: self.fragment_tolerance,
            fragment_method_ppm: self.fragment_method_ppm,
            add_precursor_peak: false,
            add_neutral_losses: self.add_neutral_losses,
            add_decoys: self.add_decoys,
            enable_peak_depth_optimization: true,
            max_permutations: self.max_permutations,
        }
    }
}

/// Localization of one modification type on one PSM.
#[derive(Debug, Clone, PartialEq)]
pub struct SiteResult {
    /// 0-based candidate positions, ascending.
    pub sites: Vec<usize>,
    /// True where the candidate is the decoy residue.
    pub decoy: Vec<bool>,
    /// Marginal site probabilities in [0, 1].
    pub probabilities: Vec<f64>,
    pub deltas: Vec<Option<f64>>,
    /// Sites of the best isoform.
    pub best_sites: Vec<usize>,
    /// Number of modifications of this type on the peptide.
    pub num_mods: usize,
    /// More candidate sites than modifications.
    pub ambiguous: bool,
    pub diagnostic_ions: usize,
}

impl SiteResult {
    pub fn best_is_decoy(&self) -> bool {
        self.best_sites.iter().any(|s| {
            self.sites
                .iter()
                .position(|x| x == s)
                .is_some_and(|i| self.decoy[i])
        })
    }
}

/// Number of `rule` modifications the peptidoform places on its target residues.
pub fn count_target_events(seq: &PeptideSequence, rule: &PtmRule) -> usize {
    seq.residues
        .iter()
        .zip(seq.residue_mods.iter())
        .filter(|(aa, mods)| rule.is_target_residue(**aa) && mods.iter().any(|m| rule.matches(m)))
        .count()
}

fn without_rule(seq: &PeptideSequence, rule: &PtmRule) -> PeptideSequence {
    let mut base = seq.clone();
    for (aa, mods) in base.residues.iter().zip(base.residue_mods.iter_mut()) {
        if rule.is_target_residue(*aa) {
            mods.retain(|m| !rule.matches(m));
        }
    }
    base
}

fn count_diagnostic_ions(spectrum: &Spectrum, rule: &PtmRule, config: &LocalizeConfig) -> usize {
    rule.diagnostic_mz
        .iter()
        .filter(|&&mz| {
            let tol = if config.fragment_method_ppm {
                mz * config.fragment_tolerance * 1e-6
            } else {
                config.fragment_tolerance
            };
            spectrum
                .peaks
                .iter()
                .any(|p| p.intensity > 0.0 && (p.mz - mz).abs() <= tol)
        })
        .count()
}

/// Why [`localize`] gave no result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Unscored {
    /// More isoforms than `max_permutations` (or [`ISOFORM_SAFETY_CAP`] when it is 0).
    TooManyIsoforms,
    Other,
}

/// Localize the `rule` modifications of `seq` on `spectrum`. `None` when the peptide carries no
/// such modification, has fewer candidate sites than modifications, has more isoforms than
/// `max_permutations` ([`ISOFORM_SAFETY_CAP`] when it is 0), or cannot be scored.
///
/// When a target residue of `rule` carries an isobaric label ([`crate::ptm::LABEL_UNIMODS`]) the
/// PSM is scored in label-swap mode ([`label_swap`]): the candidates are the target residues
/// that carry the modification or the label, and an isoform that moves the modification gives
/// the label to the residue it leaves.
pub fn localize(
    seq: &PeptideSequence,
    spectrum: &Spectrum,
    rule: &'static PtmRule,
    config: &LocalizeConfig,
) -> Option<SiteResult> {
    localize_checked(seq, spectrum, rule, config)
        .ok()
        .map(|(result, _)| result)
}

/// [`localize`] with the reason when there is no result, and whether the PSM was scored in
/// label-swap mode.
fn localize_checked(
    seq: &PeptideSequence,
    spectrum: &Spectrum,
    rule: &'static PtmRule,
    config: &LocalizeConfig,
) -> Result<(SiteResult, bool), Unscored> {
    if !config.fragment_tolerance.is_finite()
        || config.fragment_tolerance <= 0.0
        || spectrum.is_empty()
    {
        return Err(Unscored::Other);
    }
    let num_mods = count_target_events(seq, rule);
    if num_mods == 0 {
        return Err(Unscored::Other);
    }
    let plain = without_rule(seq, rule);
    let swap = label_swap(seq, &plain, |aa| rule.is_target_residue(aa));
    let base = swap.as_ref().map_or(&plain, |s| &s.base);
    let label_mass = swap.as_ref().map_or(0.0, |s| s.label_mass);
    let potential_sites: Vec<usize> = base
        .residues
        .iter()
        .enumerate()
        .filter_map(|(i, &aa)| {
            let is_target = rule.is_target_residue(aa);
            if !is_target && !(config.add_decoys && rule.is_decoy_residue(aa)) {
                return None;
            }
            if let (true, Some(s)) = (is_target, &swap) {
                return s.sites.contains(&i).then_some(i);
            }
            (!base.has_non_info_mod_at(i)).then_some(i)
        })
        .collect();
    if potential_sites.len() < num_mods {
        return Err(Unscored::Other);
    }
    let decoy: Vec<bool> = potential_sites
        .iter()
        .map(|&i| !rule.is_target_residue(base.residues[i]))
        .collect();
    let diagnostic_ions = count_diagnostic_ions(spectrum, rule, config);

    if potential_sites.len() == num_mods {
        let result = SiteResult {
            probabilities: vec![1.0; num_mods],
            deltas: vec![None; num_mods],
            best_sites: potential_sites.clone(),
            sites: potential_sites,
            decoy,
            num_mods,
            ambiguous: false,
            diagnostic_ions,
        };
        return Ok((result, swap.is_some()));
    }

    let n_combos = binomial_coeff_u64(potential_sites.len(), num_mods);
    if n_combos == 0 {
        return Err(Unscored::Other);
    }
    let limit = match config.max_permutations {
        0 => ISOFORM_SAFETY_CAP,
        n => n as u64,
    };
    if n_combos > limit {
        return Err(Unscored::TooManyIsoforms);
    }
    let backbone = PreparedBackbone::from_rule_with_label(
        base,
        rule,
        config.add_decoys,
        label_mass,
    )
    .map_err(|_| Unscored::Other)?;
    let accum = score_isomer_space(
        &backbone,
        &potential_sites,
        num_mods,
        n_combos,
        spectrum,
        &config.scorer(),
        false,
    )
    .ok_or(Unscored::Other)?;
    if accum.scored_count == 0 {
        return Err(Unscored::Other);
    }
    let probabilities = accum
        .site_log_sum
        .iter()
        .map(|&l| {
            if l > f64::NEG_INFINITY {
                (l - accum.log_total).exp().clamp(0.0, 1.0)
            } else {
                0.0
            }
        })
        .collect();
    let deltas = accum
        .best_pep_with
        .iter()
        .zip(accum.best_pep_without.iter())
        .map(|(with, without)| with.map(|bw| without.map_or(bw, |bwo| bw - bwo)))
        .collect();
    let result = SiteResult {
        sites: potential_sites,
        decoy,
        probabilities,
        deltas,
        best_sites: accum.best_sites,
        num_mods,
        ambiguous: true,
        diagnostic_ions,
    };
    Ok((result, swap.is_some()))
}

/// QPX candidates for one localization result. `assigned` follows the input peptidoform; one
/// modification forms one alternative group (`group`), several are left ungrouped with their
/// marginal probabilities. Decoy candidates are written only when `include_decoys`.
pub fn site_candidates(
    seq: &PeptideSequence,
    rule: &PtmRule,
    res: &SiteResult,
    group: i32,
    include_decoys: bool,
) -> Vec<ModificationCandidate> {
    let mut out = Vec::with_capacity(res.sites.len());
    for (slot, &site) in res.sites.iter().enumerate() {
        let is_decoy = res.decoy[slot];
        if is_decoy && !include_decoys {
            continue;
        }
        let assigned = !is_decoy
            && seq
                .residue_mods
                .get(site)
                .is_some_and(|mods| mods.iter().any(|m| rule.matches(m)));
        let mut scores = Vec::with_capacity(2);
        if let Some(d) = res.deltas[slot] {
            scores.push(AdditionalScore {
                score_name: SITE_DELTA_SCORE.to_string(),
                score_value: d,
                higher_better: Some(true),
            });
        }
        scores.push(AdditionalScore {
            score_name: DIAGNOSTIC_SCORE.to_string(),
            score_value: res.diagnostic_ions as f64,
            higher_better: Some(true),
        });
        out.push(ModificationCandidate {
            position: (site + 1) as i32,
            amino_acid: seq.residues.get(site).map(|&aa| (aa as char).to_string()),
            name: if is_decoy {
                rule.decoy_name()
            } else {
                rule.name.clone()
            },
            accession: (!is_decoy).then(|| rule.accession.clone()),
            mass_delta: Some(rule.mass()),
            probability: Some(res.probabilities[slot]),
            assigned,
            alternative_group: (res.num_mods == 1).then_some(group),
            scores,
        });
    }
    out
}

/// LucXor localization of one modification class on one PSM with more candidate sites than
/// modifications.
#[derive(Debug, Clone, PartialEq)]
pub struct LucXorLocalization {
    pub unimod: u32,
    /// 1-based positions of the best placement, ascending.
    pub best_positions: Vec<usize>,
    pub delta: f64,
    pub local_flr: f64,
    pub global_flr: f64,
    /// Score per 1-based candidate position.
    pub site_scores: BTreeMap<usize, f64>,
}

fn lucxor_score(name: &str, value: f64, higher_better: bool) -> AdditionalScore {
    AdditionalScore {
        score_name: name.to_string(),
        score_value: value,
        higher_better: Some(higher_better),
    }
}

/// Adds the LucXor scores of `lucxor` to the target candidates of the same class (matched by
/// Unimod accession): the PSM delta score and FLRs on each, the site score where LucXor has
/// one for the candidate position.
pub fn add_lucxor_scores(
    candidates: &mut [ModificationCandidate],
    lucxor: &[LucXorLocalization],
    rules: &[&'static PtmRule],
) {
    for lx in lucxor {
        let Some(rule) = rules.iter().find(|r| r.unimod == lx.unimod) else {
            continue;
        };
        for c in candidates.iter_mut().filter(|c| {
            c.accession
                .as_deref()
                .is_some_and(|a| a.eq_ignore_ascii_case(&rule.accession))
        }) {
            c.scores.extend([
                lucxor_score(LUCXOR_DELTA_SCORE, lx.delta, true),
                lucxor_score(LUCXOR_LOCAL_FLR_SCORE, lx.local_flr, false),
                lucxor_score(LUCXOR_GLOBAL_FLR_SCORE, lx.global_flr, false),
            ]);
            let site = usize::try_from(c.position).ok();
            if let Some(&v) = site.and_then(|p| lx.site_scores.get(&p)) {
                c.scores.push(lucxor_score(LUCXOR_SITE_SCORE, v, true));
            }
        }
    }
}

/// Localization of all requested modification types on one PSM.
#[derive(Debug, Clone, Default)]
pub struct PsmLocalization {
    pub candidates: Vec<ModificationCandidate>,
    pub results: Vec<(u32, SiteResult)>,
}

#[derive(Debug, Clone, Default)]
pub struct LocalizeRunStats {
    pub total: usize,
    pub with_target: usize,
    pub ambiguous: usize,
    pub unambiguous: usize,
    pub unscored: usize,
    pub missing_spectrum: usize,
    pub parse_errors: usize,
    pub best_decoy: usize,
    pub relocated: usize,
    /// Localizations skipped for having more isoforms than the limit (also in `unscored`).
    pub too_many_isoforms: usize,
    /// Localizations scored in label-swap mode (also in `ambiguous` or `unambiguous`).
    pub label_swapped: usize,
}

impl LocalizeRunStats {
    /// Adds the counts of another run.
    pub fn add(&mut self, other: &LocalizeRunStats) {
        self.total += other.total;
        self.with_target += other.with_target;
        self.ambiguous += other.ambiguous;
        self.unambiguous += other.unambiguous;
        self.unscored += other.unscored;
        self.missing_spectrum += other.missing_spectrum;
        self.parse_errors += other.parse_errors;
        self.best_decoy += other.best_decoy;
        self.relocated += other.relocated;
        self.too_many_isoforms += other.too_many_isoforms;
        self.label_swapped += other.label_swapped;
    }
}

#[derive(Default)]
struct Tally {
    with_target: bool,
    ambiguous: usize,
    unambiguous: usize,
    unscored: usize,
    too_many_isoforms: usize,
    label_swapped: usize,
    missing_spectrum: bool,
    parse_error: bool,
    best_decoy: usize,
    relocated: usize,
}

fn localize_one<'a, F>(
    psm: &PsmRecord,
    lookup: &F,
    rules: &[&'static PtmRule],
    config: &LocalizeConfig,
) -> (PsmLocalization, Tally)
where
    F: Fn(&PsmRecord) -> Option<&'a Spectrum> + Sync,
{
    let mut out = PsmLocalization::default();
    let mut t = Tally::default();
    let seq = match PeptideSequence::parse(&psm.peptidoform) {
        Ok(s) if s.validate_modifications().is_ok() => s,
        _ => {
            t.parse_error = true;
            return (out, t);
        }
    };
    let active: Vec<&'static PtmRule> = rules
        .iter()
        .copied()
        .filter(|r| count_target_events(&seq, r) > 0)
        .collect();
    if active.is_empty() {
        return (out, t);
    }
    t.with_target = true;
    let Some(spectrum) = lookup(psm) else {
        t.missing_spectrum = true;
        return (out, t);
    };
    let mut group = 1i32;
    for rule in active {
        let res = match localize_checked(&seq, spectrum, rule, config) {
            Ok((res, swapped)) => {
                t.label_swapped += usize::from(swapped);
                res
            }
            Err(reason) => {
                t.unscored += 1;
                t.too_many_isoforms += usize::from(reason == Unscored::TooManyIsoforms);
                continue;
            }
        };
        if res.ambiguous {
            t.ambiguous += 1;
        } else {
            t.unambiguous += 1;
        }
        if res.best_is_decoy() {
            t.best_decoy += 1;
        }
        let assigned: Vec<usize> = res
            .sites
            .iter()
            .copied()
            .filter(|&s| seq.residue_mods[s].iter().any(|m| rule.matches(m)))
            .collect();
        if assigned != res.best_sites {
            t.relocated += 1;
        }
        out.candidates
            .extend(site_candidates(&seq, rule, &res, group, config.add_decoys));
        if res.num_mods == 1 {
            group += 1;
        }
        out.results.push((rule.unimod, res));
    }
    (out, t)
}

/// Localize every rule on every PSM in parallel; results keep the input order.
pub fn run_localize_batch<'a, F>(
    psms: &[PsmRecord],
    lookup: F,
    rules: &[&'static PtmRule],
    config: &LocalizeConfig,
) -> (Vec<PsmLocalization>, LocalizeRunStats)
where
    F: Fn(&PsmRecord) -> Option<&'a Spectrum> + Sync,
{
    let per_psm: Vec<(PsmLocalization, Tally)> = psms
        .par_iter()
        .map(|psm| localize_one(psm, &lookup, rules, config))
        .collect();
    let mut stats = LocalizeRunStats {
        total: psms.len(),
        ..Default::default()
    };
    let mut out = Vec::with_capacity(per_psm.len());
    for (loc, t) in per_psm {
        stats.with_target += usize::from(t.with_target);
        stats.ambiguous += t.ambiguous;
        stats.unambiguous += t.unambiguous;
        stats.unscored += t.unscored;
        stats.too_many_isoforms += t.too_many_isoforms;
        stats.label_swapped += t.label_swapped;
        stats.missing_spectrum += usize::from(t.missing_spectrum);
        stats.parse_errors += usize::from(t.parse_error);
        stats.best_decoy += t.best_decoy;
        stats.relocated += t.relocated;
        out.push(loc);
    }
    (out, stats)
}
