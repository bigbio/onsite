//! Fragment ions of a peptidoform and the site-determining ions of a set of placements: the
//! ions that not every placement has.

use super::{IpfMasses, IpfPeptide};

/// A site-determining fragment ion and the placements that have it.
#[derive(Debug, Clone, PartialEq)]
pub struct SiteIon {
    /// m/z of the ion.
    pub mz: f64,
    /// Ion series, `b'b'` or `b'y'`.
    pub kind: u8,
    /// Residues the fragment holds, counted from its own terminus.
    pub number: u16,
    /// Indices of the placements that have an ion within tolerance of `mz`.
    pub forms: Vec<u32>,
}

/// Calls `emit(mz, kind, number)` for every b and y ion of `p`: charge 1, also charge 2 for a
/// precursor of charge 3 or more, each also with every neutral loss of the variable
/// modifications the fragment holds.
pub fn by_ions(
    p: &IpfPeptide,
    masses: &IpfMasses<'_>,
    precursor_charge: u8,
    mut emit: impl FnMut(f64, u8, u16),
) {
    let n = p.residues.len();
    if n < 2 {
        return;
    }
    let losses_at = |i: usize| -> &[f64] {
        p.residues[i]
            .modification
            .map(|k| masses.modification(k))
            .filter(|m| !m.fixed)
            .map_or(&[][..], |m| &m.neutral_losses[..])
    };
    fn add(set: &mut Vec<f64>, losses: &[f64]) {
        for &l in losses {
            if !set.iter().any(|x| (x - l).abs() < 1e-6) {
                set.push(l);
            }
        }
    }
    let mut y_losses: Vec<Vec<f64>> = vec![Vec::new(); n];
    for i in (0..n - 1).rev() {
        let mut s = y_losses[i + 1].clone();
        add(&mut s, losses_at(i + 1));
        y_losses[i] = s;
    }
    let proton = masses.proton_da;
    let mut emit_all = |m: f64, kind: u8, num: u16, losses: &[f64]| {
        for shift in std::iter::once(0.0).chain(losses.iter().map(|l| -l)) {
            emit(m + shift, kind, num);
            if precursor_charge >= 3 {
                emit((m + shift + proton) / 2.0, kind, num);
            }
        }
    };
    let residue_mass = |i: usize| {
        let a = &p.residues[i];
        a.mass + masses.mass_delta(a.modification)
    };
    let total: f64 = (0..n).map(residue_mass).sum();
    let mut prefix = 0.0;
    let mut b_losses: Vec<f64> = Vec::new();
    for (i, y_loss) in y_losses.iter().take(n - 1).enumerate() {
        prefix += residue_mass(i);
        add(&mut b_losses, losses_at(i));
        emit_all(prefix + proton, b'b', (i + 1) as u16, &b_losses);
        emit_all(
            total - prefix + masses.water_da + proton,
            b'y',
            (n - i - 1) as u16,
            y_loss,
        );
    }
}

/// The site-determining ions of `forms`: their b and y ions ([`by_ions`]) grouped from the
/// lowest m/z, each group at its lowest ion and holding the ions within `tol_da(mz)` above it,
/// without the ions every placement has. A group's `forms` are the placements with an ion
/// within tolerance of its m/z on either side, so an ion near two groups counts for both.
pub fn site_ions(
    forms: &[IpfPeptide],
    masses: &IpfMasses<'_>,
    precursor_charge: u8,
    tol_da: impl Fn(f64) -> f64,
) -> Vec<SiteIon> {
    let mut all: Vec<(f64, u8, u16, u32)> = Vec::new();
    for (f, p) in forms.iter().enumerate() {
        by_ions(p, masses, precursor_charge, |mz, k, num| {
            all.push((mz, k, num, f as u32))
        });
    }
    all.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out: Vec<SiteIon> = Vec::new();
    for &(mz, kind, number, _) in &all {
        if out.last().is_none_or(|last| mz - last.mz > tol_da(mz)) {
            out.push(SiteIon {
                mz,
                kind,
                number,
                forms: Vec::new(),
            });
        }
    }
    for ion in &mut out {
        let low = ion.mz - tol_da(ion.mz);
        let start = all.partition_point(|a| a.0 < low);
        for &(_, _, _, f) in all[start..]
            .iter()
            .take_while(|a| a.0 - ion.mz <= tol_da(a.0))
        {
            if !ion.forms.contains(&f) {
                ion.forms.push(f);
            }
        }
    }
    let n = forms.len();
    out.retain(|ion| ion.forms.len() < n);
    out
}
