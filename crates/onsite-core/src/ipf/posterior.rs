//! The IPF posterior of a PSM's placements (PyProphet `apply_bm`) and the model-based q-value
//! of a PEP (PyProphet `compute_model_fdr`) [cite:rosenberger2017_ipf].

use super::evidence::IpfEvidence;
use super::model::IonPepModel;

/// The weight of the search score in the placement prior ([`placement_prior`]): placement `i`
/// gets `exp(w * score_i)`, normalised. Fitted in andes on half the peptides of three
/// synthetic-phosphopeptide benchmarks of known site; each picked the same value.
pub const SEARCH_SCORE_WEIGHT: f64 = 0.237;

/// The localization call of one PSM.
#[derive(Debug, Clone, PartialEq)]
pub struct Localization {
    /// Index of the most probable placement.
    pub best: u32,
    /// The posterior of each placement (the PSM being wrong takes the rest).
    pub forms: Vec<f64>,
    /// The PEP of the call: 1 minus the best placement's posterior.
    pub pep: f64,
    /// The best placement's probability given the PSM is right.
    pub best_prob: f64,
}

/// The prior share of each placement of `e`: a softmax of the placements' search scores with
/// weight [`SEARCH_SCORE_WEIGHT`], uniform without finite scores for every placement.
pub fn placement_prior<M>(e: &IpfEvidence<M>) -> Vec<f64> {
    let n = e.forms.len();
    if e.form_scores.len() != n || e.form_scores.iter().any(|s| !s.is_finite()) {
        return vec![1.0 / n as f64; n];
    }
    let m = e
        .form_scores
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max) as f64;
    let ex: Vec<f64> = e
        .form_scores
        .iter()
        .map(|&s| (SEARCH_SCORE_WEIGHT * (s as f64 - m)).exp())
        .collect();
    let sum: f64 = ex.iter().sum();
    ex.into_iter().map(|x| x / sum).collect()
}

/// Localizes a PSM with PEP `psm_pep` from its evidence `e` and the ion PEP `model`. Ties in
/// posterior go to the placement with the earlier sites.
pub fn localize<M>(psm_pep: f64, e: &IpfEvidence<M>, model: &IonPepModel) -> Localization {
    let post = log_posterior(
        psm_pep,
        &placement_prior(e),
        e.ions.iter().map(|ion| (model.ion_pep(ion), ion)),
        |ion, h| ion.forms.contains(h),
        0.0,
    );
    let best = (0..post.forms.len())
        .max_by(|&a, &b| {
            post.forms[a]
                .total_cmp(&post.forms[b])
                .then_with(|| e.forms[b].cmp(&e.forms[a]))
        })
        .unwrap_or(0);
    let total: f64 = post.forms.iter().sum();
    Localization {
        best: best as u32,
        pep: 1.0 - post.forms[best],
        best_prob: if total > 0.0 {
            post.forms[best] / total
        } else {
            0.0
        },
        forms: post.forms,
    }
}

/// The posterior of `e`'s placements from its ion evidence alone: a uniform prior and a PSM
/// PEP of 0.
pub fn evidence_posterior<M>(e: &IpfEvidence<M>, model: &IonPepModel) -> Posterior {
    let n = e.forms.len();
    log_posterior(
        0.0,
        &vec![1.0 / n as f64; n],
        e.ions.iter().map(|ion| (model.ion_pep(ion), ion)),
        |ion, h| ion.forms.contains(h),
        0.0,
    )
}

/// One piece of evidence: its PEP and the placements it supports.
#[derive(Debug, Clone)]
pub struct Evidence {
    /// PEP of the evidence.
    pub pep: f64,
    /// Indices of the placements that have it.
    pub forms: Vec<u32>,
}

/// The posterior of each placement and of the PSM being wrong (`h0`).
#[derive(Debug, Clone, PartialEq)]
pub struct Posterior {
    /// The posterior of each placement.
    pub forms: Vec<f64>,
    /// The posterior of the PSM being wrong.
    pub h0: f64,
}

/// The posterior of `n_forms` placements under a uniform prior, as PyProphet `apply_bm`: prior
/// `h0 = psm_pep`, placement `(1 - psm_pep) / n_forms`; each piece of evidence multiplies the
/// placements that have it by `1 - pep` and the others, `h0` included, by `pep`, clipped to
/// `[epsilon, 1 - epsilon]` when `epsilon > 0`.
pub fn posterior(psm_pep: f64, n_forms: usize, evidence: &[Evidence], epsilon: f64) -> Posterior {
    assert!(n_forms > 0, "a PSM has at least its own peptidoform");
    log_posterior(
        psm_pep,
        &vec![1.0 / n_forms as f64; n_forms],
        evidence.iter().map(|e| (e.pep, e)),
        |e, h| e.forms.contains(&h),
        epsilon,
    )
}

fn log_posterior<T>(
    psm_pep: f64,
    prior: &[f64],
    evidence: impl Iterator<Item = (f64, T)>,
    maps: impl Fn(&T, u32) -> bool,
    epsilon: f64,
) -> Posterior {
    let n_forms = prior.len();
    assert!(n_forms > 0, "a PSM has at least its own peptidoform");
    let clip = |e: f64| {
        if epsilon > 0.0 {
            e.clamp(epsilon, 1.0 - epsilon)
        } else {
            e
        }
    };
    let ln = |x: f64| if x > 0.0 { x.ln() } else { f64::NEG_INFINITY };
    let psm_pep = psm_pep.clamp(0.0, 1.0);
    let mut l: Vec<f64> = prior.iter().map(|p| ln((1.0 - psm_pep) * p)).collect();
    l.push(ln(psm_pep));
    for (pep, item) in evidence {
        let (for_, against) = (ln(clip(1.0 - pep)), ln(clip(pep)));
        for (h, lh) in l[..n_forms].iter_mut().enumerate() {
            *lh += if maps(&item, h as u32) { for_ } else { against };
        }
        l[n_forms] += against;
    }
    let mx = l.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !mx.is_finite() {
        return Posterior {
            forms: vec![0.0; n_forms],
            h0: 0.0,
        };
    }
    for x in &mut l {
        *x = (*x - mx).exp();
    }
    let z: f64 = l.iter().sum();
    let h0 = l[n_forms] / z;
    l.truncate(n_forms);
    for x in &mut l {
        *x /= z;
    }
    Posterior { forms: l, h0 }
}

/// The q-value of each of `peps` as PyProphet `compute_model_fdr`: the mean PEP of every PEP
/// at most as large, ties sharing one value.
pub fn model_fdr(peps: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..peps.len()).collect();
    order.sort_by(|&a, &b| peps[a].total_cmp(&peps[b]));
    let mut cum = Vec::with_capacity(peps.len());
    let mut s = 0.0;
    for &i in &order {
        s += peps[i];
        cum.push(s);
    }
    let mut q = vec![0.0; peps.len()];
    let mut start = 0;
    while start < order.len() {
        let mut end = start;
        while end + 1 < order.len() && peps[order[end + 1]] == peps[order[start]] {
            end += 1;
        }
        let v = cum[end] / (end + 1) as f64;
        for &i in &order[start..=end] {
            q[i] = v;
        }
        start = end + 1;
    }
    q
}
