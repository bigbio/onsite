//! IPF evidence of one PSM: its site-determining ions matched in its spectrum, by intensity
//! tier, or over its DIA peak group, by co-elution with the ions every placement shares.

use super::ions::{by_ions, site_ions};
use super::placements::modified_sites;
use super::{IpfMasses, Placements};

/// Intensity tiers of a spectrum's peaks ([`peak_tiers`]): tier 0 holds the most intense
/// quarter.
pub const TIERS: u8 = 4;

/// An intensity tier below [`TIERS`]: 0 holds the most intense peaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Tier(u8);

impl Tier {
    /// Tier `t`, `None` when `t` is not below [`TIERS`].
    pub fn new(t: u8) -> Option<Self> {
        (t < TIERS).then_some(Tier(t))
    }

    /// The tier as a number below [`TIERS`].
    pub fn get(self) -> u8 {
        self.0
    }
}

impl std::fmt::Display for Tier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

/// The fewest scans [`peak_group_evidence`] correlates traces over: a Pearson correlation of
/// fewer points does not measure co-elution.
pub const MIN_PEAK_GROUP_SCANS: usize = 3;

/// A set of placement indices.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FormSet(Box<[u64]>);

impl FormSet {
    /// The set of `idx` among `n_forms` placements.
    pub fn from_indices(n_forms: usize, idx: &[u32]) -> Self {
        let mut w = vec![0u64; n_forms.div_ceil(64)];
        for &i in idx {
            w[i as usize / 64] |= 1 << (i % 64);
        }
        FormSet(w.into_boxed_slice())
    }

    /// Whether placement `i` is in the set.
    pub fn contains(&self, i: u32) -> bool {
        self.0
            .get(i as usize / 64)
            .is_some_and(|w| w & (1 << (i % 64)) != 0)
    }
}

/// One site-determining ion of a PSM and what was observed of it.
#[derive(Debug, Clone, PartialEq)]
pub struct IonMatch {
    /// The placements that have the ion.
    pub forms: FormSet,
    /// Intensity tier of the ion's peak in the PSM's spectrum, `None` without a peak or for
    /// peak-group evidence.
    pub tier: Option<Tier>,
    /// Co-elution of the ion's trace with its peak group (Pearson correlation), `None` for
    /// single-scan evidence or an ion without a peak at the peak group's centre.
    pub coelution: Option<f32>,
    /// The ion's highest trace value next to the peak group's centre over the profile's,
    /// `None` for single-scan evidence.
    pub height: Option<f32>,
}

impl IonMatch {
    /// Whether the ion has a peak: an intensity tier, or a peak at the peak group's centre.
    pub fn matched(&self) -> bool {
        self.tier.is_some() || self.coelution.is_some()
    }
}

/// The IPF evidence of one PSM. `M` is how the caller names a modification: an index into
/// its [`super::IpfMod`] table, or its own type after [`IpfEvidence::map_mods`].
#[derive(Debug, Clone)]
pub struct IpfEvidence<M> {
    /// The zero-based sites of each placement's movable modifications.
    pub forms: Vec<Vec<u16>>,
    /// The modification at each site of `forms`.
    pub mods: Vec<Vec<M>>,
    /// Index of the PSM's own placement.
    pub observed: u32,
    /// Whether the placements were limited to [`super::MAX_PLACEMENTS`].
    pub truncated: bool,
    /// The site-determining ions.
    pub ions: Vec<IonMatch>,
    /// The search score of each placement, empty without one ([`super::placement_prior`]).
    pub form_scores: Vec<f32>,
}

impl<M> Default for IpfEvidence<M> {
    fn default() -> Self {
        IpfEvidence {
            forms: Vec::new(),
            mods: Vec::new(),
            observed: 0,
            truncated: false,
            ions: Vec::new(),
            form_scores: Vec::new(),
        }
    }
}

impl<M> IpfEvidence<M> {
    /// The same evidence with each modification `m` replaced by `f(m)`.
    pub fn map_mods<N>(self, mut f: impl FnMut(M) -> N) -> IpfEvidence<N> {
        IpfEvidence {
            forms: self.forms,
            mods: self
                .mods
                .into_iter()
                .map(|ms| ms.into_iter().map(&mut f).collect())
                .collect(),
            observed: self.observed,
            truncated: self.truncated,
            ions: self.ions,
            form_scores: self.form_scores,
        }
    }
}

/// The intensity tier of each of `peaks` (m/z, intensity): its intensity rank in [`TIERS`]
/// equal parts, 0 for the most intense.
pub fn peak_tiers(peaks: &[(f64, f32)]) -> Vec<Tier> {
    let mut order: Vec<usize> = (0..peaks.len()).collect();
    order.sort_by(|&a, &b| peaks[b].1.total_cmp(&peaks[a].1));
    let mut tier = vec![Tier(0); peaks.len()];
    let n = peaks.len().max(1);
    for (rank, &i) in order.iter().enumerate() {
        tier[i] = Tier(((rank * TIERS as usize) / n) as u8);
    }
    tier
}

/// The best tier of the peaks with positive intensity within `tol` of `mz`.
fn match_tier(peaks: &[(f64, f32)], tiers: &[Tier], mz: f64, tol: f64) -> Option<Tier> {
    let i = peaks.partition_point(|p| p.0 < mz - tol);
    peaks[i..]
        .iter()
        .zip(tiers.get(i..)?)
        .take_while(|(p, _)| p.0 <= mz + tol)
        .filter(|(p, _)| p.1 > 0.0)
        .map(|(_, &t)| t)
        .min()
}

fn evidence(
    placements: &Placements,
    masses: &IpfMasses<'_>,
    ions: Vec<IonMatch>,
) -> IpfEvidence<u32> {
    let forms = &placements.forms;
    IpfEvidence {
        form_scores: Vec::new(),
        forms: forms
            .iter()
            .map(|p| {
                modified_sites(p, masses)
                    .into_iter()
                    .map(|i| i as u16)
                    .collect()
            })
            .collect(),
        mods: forms
            .iter()
            .map(|p| {
                modified_sites(p, masses)
                    .into_iter()
                    .filter_map(|i| p.residues[i].modification)
                    .collect()
            })
            .collect(),
        observed: placements.observed,
        truncated: placements.truncated,
        ions,
    }
}

/// The evidence of a PSM with `placements` in its centroided spectrum `peaks` (m/z ascending)
/// with intensity `tiers` ([`peak_tiers`], one per peak): each site-determining ion takes the
/// best tier of the peaks with positive intensity within `tol_da(mz)`. `None` with fewer than
/// two placements. `form_scores` is left empty for the caller to fill.
pub fn psm_evidence(
    peaks: &[(f64, f32)],
    tiers: &[Tier],
    placements: &Placements,
    masses: &IpfMasses<'_>,
    precursor_charge: u8,
    tol_da: impl Fn(f64) -> f64 + Copy,
) -> Option<IpfEvidence<u32>> {
    let forms = &placements.forms;
    if forms.len() < 2 {
        return None;
    }
    let ions = site_ions(forms, masses, precursor_charge, tol_da)
        .iter()
        .map(|ion| IonMatch {
            forms: FormSet::from_indices(forms.len(), &ion.forms),
            tier: match_tier(peaks, tiers, ion.mz, tol_da(ion.mz)),
            coelution: None,
            height: None,
        })
        .collect();
    Some(evidence(placements, masses, ions))
}

/// The highest peak of `peaks` within `tol` of `mz`, 0 without one.
fn peak_height(peaks: &[(f64, f32)], mz: f64, tol: f64) -> f64 {
    let i = peaks.partition_point(|p| p.0 < mz - tol);
    peaks[i..]
        .iter()
        .take_while(|p| p.0 <= mz + tol)
        .fold(0.0, |m, p| f64::max(m, p.1 as f64))
}

fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        sab += (x - ma) * (y - mb);
        saa += (x - ma) * (x - ma);
        sbb += (y - mb) * (y - mb);
    }
    if saa <= 0.0 || sbb <= 0.0 {
        0.0
    } else {
        sab / (saa * sbb).sqrt()
    }
}

/// [`psm_evidence`] over a DIA peak group instead of one spectrum.
///
/// `scans` are the peaks of the MS2 scans of the PSM's isolation window around its own scan,
/// in retention-time order, with the PSM's scan at `centre`. The peak group's profile is the
/// summed trace of the input peptidoform's fragment ions that every placement shares (a
/// trace holds an ion's highest peak within tolerance in each scan). A site ion without a peak
/// in the PSM's scan or its two neighbours is unmatched; a matched ion's `coelution` is the
/// Pearson correlation of its trace with the profile, which the ion PEP model maps to a PEP
/// ([`super::IonPepModel::fit_labelled`]). `None` as for [`psm_evidence`], or with fewer than
/// [`MIN_PEAK_GROUP_SCANS`] scans.
pub fn peak_group_evidence(
    scans: &[&[(f64, f32)]],
    centre: usize,
    placements: &Placements,
    masses: &IpfMasses<'_>,
    precursor_charge: u8,
    tol_da: impl Fn(f64) -> f64 + Copy,
) -> Option<IpfEvidence<u32>> {
    if scans.len() < MIN_PEAK_GROUP_SCANS || centre >= scans.len() {
        return None;
    }
    let forms = &placements.forms;
    if forms.len() < 2 {
        return None;
    }
    let site = site_ions(forms, masses, precursor_charge, tol_da);
    let mut shared: Vec<f64> = Vec::new();
    by_ions(&placements.input, masses, precursor_charge, |mz, _, _| {
        if !site
            .iter()
            .any(|s| (s.mz - mz).abs() <= tol_da(s.mz) + tol_da(mz))
        {
            shared.push(mz);
        }
    });
    let trace = |mz: f64| -> Vec<f64> {
        scans
            .iter()
            .map(|peaks| peak_height(peaks, mz, tol_da(mz)))
            .collect()
    };
    let mut profile = vec![0.0f64; scans.len()];
    for &mz in &shared {
        for (p, h) in profile.iter_mut().zip(trace(mz)) {
            *p += h;
        }
    }
    let near = centre.saturating_sub(1)..(centre + 2).min(scans.len());
    let top = |t: &[f64]| t[near.clone()].iter().copied().fold(0.0, f64::max);
    let profile_top = top(&profile);
    let ions = site
        .iter()
        .map(|ion| {
            let t = trace(ion.mz);
            let coelution = t[near.clone()]
                .iter()
                .any(|&h| h > 0.0)
                .then(|| pearson(&t, &profile) as f32);
            IonMatch {
                forms: FormSet::from_indices(forms.len(), &ion.forms),
                tier: None,
                coelution,
                height: (profile_top > 0.0).then(|| (top(&t) / profile_top) as f32),
            }
        })
        .collect();
    Some(evidence(placements, masses, ions))
}
