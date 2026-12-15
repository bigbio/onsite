//! The ion PEP model of IPF: the PEP of a site-determining ion by its intensity tier in one
//! spectrum, or by its co-elution with its DIA peak group, learned from the run.

use super::evidence::{IonMatch, IpfEvidence, Tier, TIERS};

/// The PEP of a site-determining ion ([`IonMatch`]).
#[derive(Debug, Clone, PartialEq)]
pub struct IonPepModel {
    /// The PEP of a matched single-spectrum ion by intensity tier, non-decreasing in the tier.
    pub matched: [f64; TIERS as usize],
    /// The PEP of an ion without a peak.
    pub unmatched: f64,
    /// The PEP of a matched peak-group ion by its co-elution: `(upper co-elution, PEP)` steps
    /// in increasing co-elution order, empty without peak-group evidence.
    pub coelution: Vec<(f32, f64)>,
}

impl IonPepModel {
    /// [`Self::fit_labelled`] with each PSM's own placement as the label.
    pub fn fit<'a, M: 'a>(evidence: impl IntoIterator<Item = &'a IpfEvidence<M>>) -> Self {
        Self::fit_labelled(evidence.into_iter().map(|e| (e, e.observed)))
    }

    /// Fits the ion PEP of single-spectrum ions by intensity tier and of peak-group ions by
    /// co-elution, from site ions labelled by whether they belong to the placement `label`.
    /// The co-elution PEP is an isotonic (pool adjacent violators) fit of how often an ion is
    /// the label's at each co-elution, so it needs no bins and falls as co-elution rises.
    pub fn fit_labelled<'a, M: 'a>(
        evidence: impl IntoIterator<Item = (&'a IpfEvidence<M>, u32)>,
    ) -> Self {
        let bins = TIERS as usize + 1;
        let bin = |t: Option<Tier>| t.map_or(bins - 1, |x| x.get() as usize);
        let (mut own, mut other) = (vec![1.0f64; bins], vec![1.0f64; bins]);
        let mut by_coelution: Vec<(f32, bool)> = Vec::new();
        for (e, label) in evidence {
            for ion in &e.ions {
                let is_own = ion.forms.contains(label);
                match ion.coelution {
                    Some(c) => by_coelution.push((c, is_own)),
                    None if is_own => own[bin(ion.tier)] += 1.0,
                    None => other[bin(ion.tier)] += 1.0,
                }
            }
        }
        let n_coel_own = by_coelution.iter().filter(|c| c.1).count() as f64;
        let n_coel_other = by_coelution.len() as f64 - n_coel_own;
        let (so, sx): (f64, f64) = (
            own.iter().sum::<f64>() + n_coel_own,
            other.iter().sum::<f64>() + n_coel_other,
        );
        let pep_of_lr = |lr: f64| (1.0 / (1.0 + lr)).clamp(1e-6, 1.0 - 1e-6);
        let pep = |k: usize| pep_of_lr((own[k] / so) / (other[k] / sx));
        let mut matched = [0.0; TIERS as usize];
        for (k, m) in matched.iter_mut().enumerate() {
            *m = pep(k);
        }
        for k in 1..matched.len() {
            matched[k] = matched[k].max(matched[k - 1]);
        }
        by_coelution.sort_by(|a, b| a.0.total_cmp(&b.0));
        let coelution = isotonic_steps(&by_coelution)
            .into_iter()
            .map(|(c, f)| {
                let f = f.clamp(1e-4, 1.0 - 1e-4);
                (c, pep_of_lr(f / (1.0 - f) * sx / so))
            })
            .collect();
        IonPepModel {
            matched,
            unmatched: pep(bins - 1),
            coelution,
        }
    }

    /// The PEP of `ion`.
    pub fn ion_pep(&self, ion: &IonMatch) -> f64 {
        match (ion.coelution, self.coelution.last()) {
            (Some(c), Some(&(_, top))) => {
                let k = self.coelution.partition_point(|s| s.0 < c);
                self.coelution.get(k).map_or(top, |s| s.1)
            }
            _ => ion
                .tier
                .map_or(self.unmatched, |t| self.matched[t.get() as usize]),
        }
    }
}

/// The non-decreasing least-squares fit of the labels of `points` (sorted by value) as steps
/// `(largest value of the step, fitted share of true labels)`. Points with equal values are
/// pooled first, so the fit does not depend on their order.
pub(crate) fn isotonic_steps(points: &[(f32, bool)]) -> Vec<(f32, f64)> {
    let mut pooled: Vec<(f32, f64, f64)> = Vec::new();
    for &(c, y) in points {
        let y = if y { 1.0 } else { 0.0 };
        match pooled.last_mut() {
            Some(last) if last.0 == c => {
                last.1 += y;
                last.2 += 1.0;
            }
            _ => pooled.push((c, y, 1.0)),
        }
    }
    let mut steps: Vec<(f32, f64, f64)> = Vec::new();
    for (c, sum, n) in pooled {
        steps.push((c, sum / n, n));
        while let [.., (_, m0, n0), (c1, m1, n1)] = steps[..] {
            if m0 < m1 {
                break;
            }
            steps.pop();
            let k = steps.len() - 1;
            steps[k] = (c1, (m0 * n0 + m1 * n1) / (n0 + n1), n0 + n1);
        }
    }
    steps.into_iter().map(|(c, m, _)| (c, m)).collect()
}

#[cfg(test)]
mod tests {
    use super::isotonic_steps;

    #[test]
    fn isotonic_steps_pool_violators_and_ties() {
        assert_eq!(
            isotonic_steps(&[(0.1, true), (0.2, false), (0.3, true)]).len(),
            2
        );
        let tied = isotonic_steps(&[(0.2, true), (0.9, false), (0.9, true)]);
        assert_eq!(
            tied,
            isotonic_steps(&[(0.2, true), (0.9, true), (0.9, false)])
        );
        assert_eq!(tied, vec![(0.9, 2.0 / 3.0)]);
    }
}
