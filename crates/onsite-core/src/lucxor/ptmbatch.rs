//! LucXor scoring of PTM-table classes for `localize` [cite:fermin2013_luciphor]: per class,
//! the PSMs that carry the class on a target residue are selected, the model is fitted on
//! those that pass the modelling threshold (per charge), every placement and the decoy
//! placements of the class's decoy residues are scored, and the FLR is fitted on the ambiguous
//! PSMs [cite:ramsbottom2022_ptm_flr]. The global FLR is made non-increasing in the delta score
//! (a PSM never gets a higher global FLR than one with a lower delta score); the local FLR is
//! the LucXor estimate as computed, and it is not monotone in the delta score. A class with too
//! few PSMs to fit the model, or without any finite PEP or score to choose training PSMs, is
//! skipped. Only PSMs with a finite score train the model. Unknown modification names are
//! logged once per run. With several runs ([`PtmRuns`]) a run whose class has too few real or
//! decoy PSMs to fit its own FLR takes the FLR fitted on the class over all runs.

use rayon::prelude::*;

use crate::chemistry::PeptideSequence;
use crate::localize::{count_target_events, LucXorLocalization};
use crate::lucxor::config::LucXorConfig;
use crate::lucxor::flr::FlrCalculator;
use crate::lucxor::target::LucXorTarget;
use crate::lucxor::{
    report_unresolved, score_target_batch, unresolved_counts, BatchError, LucXorRunStats,
    PrepareOutcome, ScoredBatch,
};
use crate::psm::PsmRecord;
use crate::ptm::PtmRule;
use crate::spectrum::Spectrum;

/// The LucXor scores of one run: per class, the PSMs that carry it and their scored batch.
struct ScoredRun {
    total: usize,
    classes: Vec<ScoredClass>,
    skipped: Vec<u32>,
    unresolved: Vec<Vec<String>>,
}

struct ScoredClass {
    rule: &'static PtmRule,
    members: Vec<usize>,
    scored: ScoredBatch,
}

/// LucXor scoring of the classes of `rules` over one or more runs. Each run is scored with its
/// own model; the FLR of a class is fitted on the PSMs of the run itself, and a run whose class
/// has too few PSMs for that (fewer than 2 real or 2 decoy placements above the minimum delta
/// score) takes the FLR fitted on the PSMs of the class over all runs. With one run, the FLR is
/// the run's own.
pub struct PtmRuns<'c> {
    rules: &'c [&'static PtmRule],
    activation: &'c str,
    config: &'c LucXorConfig,
    runs: Vec<ScoredRun>,
}

impl<'c> PtmRuns<'c> {
    pub fn new(
        rules: &'c [&'static PtmRule],
        activation: &'c str,
        config: &'c LucXorConfig,
    ) -> Self {
        Self {
            rules,
            activation,
            config,
            runs: Vec::new(),
        }
    }

    /// Scores every class on `psms`, the PSMs of one run (spectra of `lookup_spectrum`). The
    /// spectra are not needed after this call.
    pub fn add_run<'a, F>(&mut self, psms: &[PsmRecord], lookup_spectrum: F) -> Result<(), String>
    where
        F: Fn(&PsmRecord) -> Option<&'a Spectrum> + Sync,
    {
        let parsed: Vec<Option<PeptideSequence>> = psms
            .par_iter()
            .map(|p| PeptideSequence::parse(&p.peptidoform).ok())
            .collect();
        let mut run = ScoredRun {
            total: psms.len(),
            classes: Vec::new(),
            skipped: Vec::new(),
            unresolved: vec![Vec::new(); psms.len()],
        };
        for &rule in self.rules {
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
                run.skipped.push(rule.unimod);
                continue;
            }
            let target = LucXorTarget::from_rule(rule, self.activation);
            let scored =
                match score_target_batch(&class_psms, &lookup_spectrum, &target, self.config) {
                    Ok(scored) => scored,
                    Err(BatchError::Config(msg)) => return Err(msg),
                    Err(BatchError::Model(msg)) => {
                        log::warn!(
                            target: "lucxor",
                            "UNIMOD:{} ({}) skipped: {msg}; its candidates carry no LucXor scores",
                            rule.unimod,
                            rule.name
                        );
                        run.skipped.push(rule.unimod);
                        continue;
                    }
                };
            for (k, &i) in members.iter().enumerate() {
                for name in &scored.unresolved[k] {
                    if !run.unresolved[i].contains(name) {
                        run.unresolved[i].push(name.clone());
                    }
                }
            }
            run.classes.push(ScoredClass {
                rule,
                members,
                scored,
            });
        }
        self.runs.push(run);
        Ok(())
    }

    /// Fits the FLRs and returns, per run in the order given to [`PtmRuns::add_run`], the
    /// [`LucXorLocalization`]s of each PSM (one per class scored on it, none for PSMs with a
    /// single candidate placement) and the run statistics summed over classes. Classes whose
    /// model cannot be fitted are listed in `skipped_classes`.
    pub fn finish(mut self) -> Vec<(Vec<Vec<LucXorLocalization>>, LucXorRunStats)> {
        for &rule in self.rules {
            self.fit_class(rule);
        }
        self.runs.into_iter().map(finish_run).collect()
    }

    /// Fits the FLR of every run's `rule` batch; runs that cannot fit their own take the fit
    /// over the PSMs of all runs.
    fn fit_class(&mut self, rule: &'static PtmRule) {
        let mut batches: Vec<&mut FlrCalculator> = Vec::new();
        for run in self.runs.iter_mut() {
            if let Some(class) = run
                .classes
                .iter_mut()
                .find(|c| c.rule.unimod == rule.unimod)
            {
                batches.push(&mut class.scored.flr_calc);
            }
        }
        for calc in batches.iter_mut() {
            calc.fit();
        }
        let starved: Vec<usize> = (0..batches.len())
            .filter(|&i| batches[i].mapping.is_empty())
            .collect();
        if starved.is_empty() || batches.len() < 2 {
            return;
        }
        let mut pooled = FlrCalculator::new(self.config.min_delta_score);
        for calc in batches.iter() {
            pooled.absorb(calc);
        }
        pooled.fit();
        log::info!(
            target: "lucxor",
            "UNIMOD:{} ({}): FLR pooled over {} runs ({} real and {} decoy PSMs) for the {} run(s) with too few of their own",
            rule.unimod,
            rule.name,
            batches.len(),
            pooled.real_scores.len(),
            pooled.decoy_scores.len(),
            starved.len()
        );
        for i in starved {
            batches[i].mapping = pooled.mapping.clone();
        }
    }
}

/// LucXor localization of every class of `rules` on `psms`, the PSMs of one run (spectra of
/// `activation`): [`PtmRuns`] with a single run.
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
    let mut runs = PtmRuns::new(rules, activation, config);
    runs.add_run(psms, lookup_spectrum)?;
    Ok(runs.finish().remove(0))
}

fn finish_run(run: ScoredRun) -> (Vec<Vec<LucXorLocalization>>, LucXorRunStats) {
    let mut out: Vec<Vec<LucXorLocalization>> = vec![Vec::new(); run.total];
    let mut stats = LucXorRunStats {
        total: run.total,
        skipped_classes: run.skipped,
        ..Default::default()
    };
    for ScoredClass {
        rule,
        members,
        mut scored,
    } in run.classes
    {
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
    stats.unresolved_mods = run.unresolved.iter().filter(|n| !n.is_empty()).count();
    report_unresolved(&mut stats, unresolved_counts(run.unresolved.iter()));
    (out, stats)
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
    total.label_swapped += class.label_swapped;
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
