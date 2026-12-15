//! The placements of a peptidoform's movable modifications: every way to put each one on a
//! free residue that it, or a declared modification of the same name and mass, may occupy.

use std::collections::HashSet;

use super::{IpfMasses, IpfPeptide, IpfResidue};

/// The most placements enumerated for one peptidoform. Past it, [`Placements::new`] keeps the
/// placements nearest the input's.
pub const MAX_PLACEMENTS: usize = 1024;

/// The placements of one peptidoform: the IPF hypotheses of a PSM.
#[derive(Debug, Clone, PartialEq)]
pub struct Placements {
    /// The peptidoform the placements were enumerated from.
    pub input: IpfPeptide,
    /// Every placement, the input among them.
    pub forms: Vec<IpfPeptide>,
    /// Index of the input in `forms`.
    pub observed: u32,
    /// Whether more than [`MAX_PLACEMENTS`] placements exist. `forms` then holds every
    /// placement whose summed residue distance from the input's sites is within the largest
    /// bound that fits [`MAX_PLACEMENTS`].
    pub truncated: bool,
}

impl Placements {
    /// The placements of `peptide`'s movable modifications on its free residues (residues
    /// without a modification once the movable ones are lifted). `site_mod(m, i)` is the
    /// modification that puts modification `m` on residue `i`: `m` itself, a declared
    /// modification of the same name and mass that residue `i` accepts, or `None` when `i`
    /// takes neither. Placements are distinct by (residue, modification mass); two that swap
    /// different modifications between the same residues stay apart.
    pub fn new(
        peptide: &IpfPeptide,
        masses: &IpfMasses<'_>,
        site_mod: impl Fn(u32, usize) -> Option<u32>,
    ) -> Self {
        let (forms, truncated) = enumerate(peptide, masses, site_mod);
        let observed = forms
            .iter()
            .position(|p| same_form(p, peptide, masses))
            .unwrap_or(0) as u32;
        Placements {
            input: peptide.clone(),
            forms,
            observed,
            truncated,
        }
    }
}

fn enumerate(
    peptide: &IpfPeptide,
    masses: &IpfMasses<'_>,
    site_mod: impl Fn(u32, usize) -> Option<u32>,
) -> (Vec<IpfPeptide>, bool) {
    let n = peptide.residues.len();
    let movable: Vec<u32> = peptide
        .residues
        .iter()
        .filter_map(|a| a.modification.filter(|&m| masses.movable(Some(m))))
        .collect();
    if movable.is_empty() {
        return (vec![peptide.clone()], false);
    }
    let base: Vec<IpfResidue> = peptide
        .residues
        .iter()
        .map(|a| {
            let mut a = *a;
            if masses.movable(a.modification) {
                a.modification = None;
            }
            a
        })
        .collect();
    let free: Vec<usize> = (0..n).filter(|&i| base[i].modification.is_none()).collect();
    let sites: Vec<Vec<(usize, u32)>> = movable
        .iter()
        .map(|&m| {
            free.iter()
                .filter_map(|&i| site_mod(m, i).map(|d| (i, d)))
                .collect()
        })
        .collect();
    let same_as_prev: Vec<bool> = (0..sites.len())
        .map(|k| k > 0 && sites[k] == sites[k - 1])
        .collect();
    let mut run_after = vec![0usize; sites.len()];
    for k in (0..sites.len().saturating_sub(1)).rev() {
        if same_as_prev[k + 1] {
            run_after[k] = run_after[k + 1] + 1;
        }
    }
    let input_sites: Vec<usize> = (0..n)
        .filter(|&i| masses.movable(peptide.residues[i].modification))
        .collect();
    let run = |max_displacement: usize| {
        let mut e = Enum {
            sites: &sites,
            same_as_prev: &same_as_prev,
            run_after: &run_after,
            base: &base,
            masses,
            input_sites: &input_sites,
            max_displacement,
            chosen: movable.iter().map(|&m| (usize::MAX, m)).collect(),
            seen: HashSet::new(),
            out: Vec::new(),
            truncated: false,
        };
        e.rec(0, 0);
        (e.out, e.truncated)
    };
    let (mut out, truncated) = run(usize::MAX);
    if truncated {
        let widest = n * movable.len();
        out = Vec::new();
        for d in 0..=widest {
            let (o, cut) = run(d);
            if cut {
                break;
            }
            out = o;
        }
    }
    if !out.iter().any(|p| same_form(p, peptide, masses)) {
        out.push(peptide.clone());
    }
    (out, truncated)
}

struct Enum<'a> {
    sites: &'a [Vec<(usize, u32)>],
    same_as_prev: &'a [bool],
    /// How many of the following modifications are identical to each one, in a row.
    run_after: &'a [usize],
    base: &'a [IpfResidue],
    masses: &'a IpfMasses<'a>,
    input_sites: &'a [usize],
    max_displacement: usize,
    chosen: Vec<(usize, u32)>,
    seen: HashSet<Vec<(usize, u64)>>,
    out: Vec<IpfPeptide>,
    truncated: bool,
}

impl Enum<'_> {
    fn rec(&mut self, k: usize, displacement: usize) {
        if self.truncated {
            return;
        }
        if k == self.sites.len() {
            let mut key: Vec<(usize, u64)> = self
                .chosen
                .iter()
                .map(|&(s, m)| (s, self.masses.modification(m).mass_delta.to_bits()))
                .collect();
            key.sort_unstable();
            if self.seen.insert(key) {
                if self.out.len() >= MAX_PLACEMENTS {
                    self.truncated = true;
                    return;
                }
                let mut residues = self.base.to_vec();
                for &(s, m) in &self.chosen {
                    residues[s].modification = Some(m);
                }
                self.out.push(IpfPeptide { residues });
            }
            return;
        }
        for (j, &(s, m)) in self.sites[k].iter().enumerate() {
            if self.chosen[..k].iter().any(|c| c.0 == s)
                || (self.same_as_prev[k] && s < self.chosen[k - 1].0)
            {
                continue;
            }
            if self.run_after[k] > 0 {
                let left = self.sites[k][j + 1..]
                    .iter()
                    .filter(|t| !self.chosen[..k].iter().any(|c| c.0 == t.0))
                    .count();
                if left < self.run_after[k] {
                    break;
                }
            }
            let d = displacement + s.abs_diff(self.input_sites[k]);
            if d > self.max_displacement {
                continue;
            }
            self.chosen[k] = (s, m);
            self.rec(k + 1, d);
        }
        self.chosen[k].0 = usize::MAX;
    }
}

/// Whether `a` and `b` are the same peptidoform: the same residues with modifications of the
/// same mass on the same residues.
pub fn same_form(a: &IpfPeptide, b: &IpfPeptide, masses: &IpfMasses<'_>) -> bool {
    let mass = |k: Option<u32>| k.map(|k| masses.modification(k).mass_delta.to_bits());
    a.residues.len() == b.residues.len()
        && a.residues
            .iter()
            .zip(&b.residues)
            .all(|(x, y)| x.residue == y.residue && mass(x.modification) == mass(y.modification))
}

/// The zero-based residues of `p` that hold a movable modification.
pub fn modified_sites(p: &IpfPeptide, masses: &IpfMasses<'_>) -> Vec<usize> {
    p.residues
        .iter()
        .enumerate()
        .filter(|(_, a)| masses.movable(a.modification))
        .map(|(i, _)| i)
        .collect()
}
