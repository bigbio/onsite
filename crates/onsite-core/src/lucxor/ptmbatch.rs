//! LucXor scoring of PTM-table classes for `localize` [cite:fermin2013_luciphor]: per class,
//! the PSMs that carry the class on a target residue are selected, the model is fitted on
//! those that pass the modelling threshold (per charge), every placement and the decoy
//! placements of the class's decoy residues are scored, and the FLR is fitted on the ambiguous
//! PSMs [cite:ramsbottom2022_ptm_flr]. The global FLR is made non-increasing in the delta score
//! (a PSM never gets a higher global FLR than one with a lower delta score); the local FLR is
//! the LucXor estimate as computed, and it is not monotone in the delta score. A class with too
//! few PSMs to fit the model, or without any finite PEP or score to choose training PSMs, is
//! skipped. Only PSMs with a finite score train the model. Unknown modification names are
//! logged once per run.

use rayon::prelude::*;

use crate::chemistry::PeptideSequence;
use crate::localize::{count_target_events, LucXorLocalization};
use crate::lucxor::config::LucXorConfig;
use crate::lucxor::target::LucXorTarget;
use crate::lucxor::{
    report_unresolved, score_target_batch, unresolved_counts, BatchError, LucXorRunStats,
    PrepareOutcome, ScoredBatch,
};
use crate::psm::PsmRecord;
use crate::ptm::PtmRule;
use crate::spectrum::Spectrum;

/// LucXor localization of every class of `rules` on `psms` (spectra of `activation`). Returns,
/// in input order, the [`LucXorLocalization`]s of each PSM (one per class scored on it, none
/// for PSMs with a single candidate placement) and the run statistics summed over classes.
/// Classes whose model cannot be fitted are listed in `skipped_classes`.
pub fn run_lucxor_ptm_batch<'a, F>(
    psms: &[PsmRecord],
    lookup_spectrum: F,
    rules: &[&'static PtmRule],
    activation: &str,
    config: &LucXorConfig,
) -> Result<(Vec<Vec<LucXorLocalization>>, LucXorRunStats), String>
where
    F: Fn(&PsmRecord) -> Option<&'a Spectrum> + Sync,
{
    let parsed: Vec<Option<PeptideSequence>> = psms
        .par_iter()
        .map(|p| PeptideSequence::parse(&p.peptidoform).ok())
        .collect();
    let mut out: Vec<Vec<LucXorLocalization>> = vec![Vec::new(); psms.len()];
    let mut stats = LucXorRunStats {
        total: psms.len(),
        ..Default::default()
    };
    let mut unresolved: Vec<Vec<String>> = vec![Vec::new(); psms.len()];
    for &rule in rules {
        let members: Vec<usize> = parsed
            .iter()
            .enumerate()
            .filter(|(_, seq)| {
                seq.as_ref()
                    .is_some_and(|s| count_target_events(s, rule) > 0)
            })
            .map(|(i, _)| i)
            .collect();
        if members.is_empty() {
            continue;
        }
        let class_psms: Vec<PsmRecord> = members.iter().map(|&i| psms[i].clone()).collect();
        if !class_psms
            .iter()
            .any(|p| p.posterior_error_probability.is_finite() || p.score.is_finite())
        {
            log::warn!(
                target: "lucxor",
                "UNIMOD:{} ({}) skipped: no usable PEP or score on its {} PSM(s) to choose training PSMs; its candidates carry no LucXor scores",
                rule.unimod,
                rule.name,
                class_psms.len()
            );
            stats.skipped_classes.push(rule.unimod);
            continue;
        }
        let target = LucXorTarget::from_rule(rule, activation);
        let mut scored = match score_target_batch(&class_psms, &lookup_spectrum, &target, config) {
            Ok(scored) => scored,
            Err(BatchError::Config(msg)) => return Err(msg),
            Err(BatchError::Model(msg)) => {
                log::warn!(
                    target: "lucxor",
                    "UNIMOD:{} ({}) skipped: {msg}; its candidates carry no LucXor scores",
                    rule.unimod,
                    rule.name
                );
                stats.skipped_classes.push(rule.unimod);
                continue;
            }
        };
        if scored.flr_calc.mapping.is_empty() {
            log::warn!(
                target: "lucxor",
                "UNIMOD:{} ({}): FLR not estimated ({} real and {} decoy PSMs above the minimum delta score, at least 2 of each needed); FLRs are 1",
                rule.unimod,
                rule.name,
                scored.stats.flr_real_count,
                scored.stats.flr_decoy_count
            );
        }
        make_global_monotone(&mut scored.flr_calc.mapping);
        add_class_stats(&mut stats, &scored.stats);
        for (k, &i) in members.iter().enumerate() {
            for name in &scored.unresolved[k] {
                if !unresolved[i].contains(name) {
                    unresolved[i].push(name.clone());
                }
            }
            if let Some(lx) = class_localization(&scored, k, rule) {
                if is_relocated(&scored, k, &lx, rule) {
                    stats.relocated += 1;
                }
                out[i].push(lx);
            } else if matches!(scored.prepared[k], PrepareOutcome::Error) {
                stats.errors += 1;
            }
        }
    }
    stats.unresolved_mods = unresolved.iter().filter(|n| !n.is_empty()).count();
    report_unresolved(&mut stats, unresolved_counts(unresolved.iter()));
    Ok((out, stats))
}

/// Running minimum of the global FLR over a mapping `(delta, global, local)` sorted by
/// ascending delta score. The local FLR is left as estimated.
fn make_global_monotone(mapping: &mut [(f64, f64, f64)]) {
    let mut global = f64::INFINITY;
    for entry in mapping.iter_mut() {
        global = global.min(entry.1);
        entry.1 = global;
    }
}

fn add_class_stats(total: &mut LucXorRunStats, class: &LucXorRunStats) {
    total.phospho += class.phospho;
    total.training_psms += class.training_psms;
    total.flr_real_count += class.flr_real_count;
    total.flr_decoy_count += class.flr_decoy_count;
    total.decoy_permutations += class.decoy_permutations;
}

/// The LucXor result of member `k`: `None` when the PSM has a single candidate placement or
/// was not scored.
fn class_localization(
    scored: &ScoredBatch,
    k: usize,
    rule: &'static PtmRule,
) -> Option<LucXorLocalization> {
    let PrepareOutcome::Ready(prep) = &scored.prepared[k] else {
        return None;
    };
    if prep.is_unambiguous {
        return None;
    }
    let r1 = scored.r1_outcomes[k].as_ref()?;
    if !r1.has_real_perms {
        return None;
    }
    let delta = r1.delta_score_r2;
    let (global_flr, local_flr) = if delta > scored.flr_calc.min_delta_score {
        scored.flr_calc.find_closest_flr(delta)
    } else {
        (1.0, 1.0)
    };
    let mut best_positions: Vec<usize> = r1.best_sites.iter().map(|&s| s + 1).collect();
    best_positions.sort_unstable();
    Some(LucXorLocalization {
        unimod: rule.unimod,
        best_positions,
        delta,
        local_flr,
        global_flr,
        site_scores: r1.site_scores.clone(),
    })
}

fn is_relocated(
    scored: &ScoredBatch,
    k: usize,
    lx: &LucXorLocalization,
    rule: &'static PtmRule,
) -> bool {
    let PrepareOutcome::Ready(prep) = &scored.prepared[k] else {
        return false;
    };
    let reported: Vec<usize> = prep
        .seq
        .residues
        .iter()
        .zip(prep.seq.residue_mods.iter())
        .enumerate()
        .filter(|(_, (aa, mods))| {
            rule.is_target_residue(**aa) && mods.iter().any(|m| rule.matches(m))
        })
        .map(|(i, _)| i + 1)
        .collect();
    reported != lx.best_positions
}

#[cfg(test)]
mod tests {
    use super::make_global_monotone;
    use crate::lucxor::flr::FlrCalculator;

    #[test]
    fn only_the_global_flr_is_made_monotone() {
        let mut fitted = FlrCalculator::new(0.1);
        for i in 0..200 {
            let x = i as f64;
            fitted.add_psm(0.5 + (x * 0.37) % 20.0, false);
            if i % 4 == 0 {
                fitted.add_psm(0.3 + (x * 0.53) % 6.0, true);
            }
        }
        fitted.fit();
        assert!(!fitted.mapping.is_empty());
        let mut monotone = fitted.clone();
        make_global_monotone(&mut monotone.mapping);
        let mut previous = f64::INFINITY;
        for i in 0..=400 {
            let delta = 0.11 + i as f64 * 0.05;
            let (global, local) = monotone.find_closest_flr(delta);
            let (raw_global, raw_local) = fitted.find_closest_flr(delta);
            assert_eq!(local.to_bits(), raw_local.to_bits(), "delta {delta}");
            assert!(global <= raw_global, "delta {delta}");
            assert!(global <= previous, "delta {delta}");
            previous = global;
        }
    }
}
