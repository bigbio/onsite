//! Spectrum types and OpenMS-compatible theoretical b/y fragment ion generator.

use std::collections::HashSet;

use crate::chemistry::{
    residue_internal_mass, residue_neutral_losses, ChemistryError, PeptideSequence, PROTON_MASS,
    WATER_MASS,
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Peak {
    pub mz: f64,
    pub intensity: f64,
}

#[derive(Debug, Clone)]
pub struct Spectrum {
    pub native_id: String,
    pub scan: Option<i32>,
    pub ms_level: u8,
    pub rt: f64,
    pub precursor_mz: Option<f64>,
    pub precursor_charge: Option<i32>,
    pub peaks: Vec<Peak>,
}

impl Spectrum {
    pub fn sort_by_mz(&mut self) {
        self.peaks.sort_by(|a, b| a.mz.total_cmp(&b.mz));
    }

    pub fn is_sorted_by_mz(&self) -> bool {
        self.peaks.windows(2).all(|w| w[0].mz <= w[1].mz)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.peaks.is_empty()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.peaks.len()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IonSeries {
    B,
    Y,
}

#[derive(Debug, Clone)]
pub struct TheoreticalIon {
    pub mz: f64,
    pub name: String,
    pub series: IonSeries,
    pub ordinal: usize,
    pub charge: i32,
    pub loss_formula: Option<String>,
    pub loss_mass: f64,
}

#[derive(Debug, Clone)]
pub struct TheoSpecConfig {
    pub add_b_ions: bool,
    pub add_y_ions: bool,
    pub add_first_prefix_ion: bool,
    pub add_losses: bool,
    pub min_charge: i32,
    pub max_charge: i32,
}

impl Default for TheoSpecConfig {
    fn default() -> Self {
        Self {
            add_b_ions: true,
            add_y_ions: true,
            add_first_prefix_ion: true,
            add_losses: false,
            min_charge: 1,
            max_charge: 1,
        }
    }
}

fn format_ion_name(series: IonSeries, ordinal: usize, loss: Option<&str>, charge: i32) -> String {
    let prefix = match series {
        IonSeries::B => 'b',
        IonSeries::Y => 'y',
    };
    let mut s = String::with_capacity(16);
    s.push(prefix);
    s.push_str(&ordinal.to_string());
    if let Some(l) = loss {
        s.push('-');
        s.push_str(l);
    }
    for _ in 0..charge.max(0) {
        s.push('+');
    }
    s
}

/// Generate theoretical fragment ions matching OpenMS `TheoreticalSpectrumGenerator`.
///
/// Exact rules matched to OpenMS:
/// - `b_k` for `k = start_b .. len - 1` (`start_b = 1` if `add_first_prefix_ion` else `2`)
/// - `y_k` for `k = 1 .. len - 1`
/// - Neutral losses (`add_losses = true`): unique loss formulas accumulated across residues
///   in the fragment; if a residue has a modification with its own neutral losses, OpenMS
///   emits the modification's losses instead of the unmodified residue's losses.
/// - Output is sorted ascending by `mz` (ties broken by `name`).
pub fn generate_theoretical_spectrum(
    seq: &PeptideSequence,
    cfg: &TheoSpecConfig,
) -> Result<Vec<TheoreticalIon>, ChemistryError> {
    let len = seq.len();
    const MAX_FRAGMENT_CHARGE: i32 = 50;
    let eff_max_charge = cfg.max_charge.min(MAX_FRAGMENT_CHARGE);
    if len < 2 || eff_max_charge < cfg.min_charge || cfg.min_charge < 1 {
        return Ok(Vec::new());
    }

    if seq.residue_mods.len() != len {
        return Err(ChemistryError::InvalidSyntax(format!(
            "residue_mods length ({}) does not match residues length ({len})",
            seq.residue_mods.len()
        )));
    }

    let mut res_masses = Vec::with_capacity(len);
    let mut res_losses: Vec<Vec<(&str, f64)>> = if cfg.add_losses {
        Vec::with_capacity(len)
    } else {
        Vec::new()
    };

    for (idx, &aa) in seq.residues.iter().enumerate() {
        let mut m = residue_internal_mass(aa).ok_or(ChemistryError::UnknownResidue(aa as char))?;
        let mut has_real_mod = false;
        let mut losses_here: Vec<(&str, f64)> = Vec::new();
        for mod_item in seq.residue_mods[idx]
            .iter()
            .chain(seq.global_mods_for_residue(aa))
        {
            if mod_item.is_info_only() {
                continue;
            }
            has_real_mod = true;
            m += mod_item.mono_mass_for(Some(aa as char)).ok_or_else(|| {
                ChemistryError::UnknownModification(mod_item.canonical_name().to_string())
            })?;
            if cfg.add_losses {
                for l in mod_item.neutral_losses(Some(aa as char)) {
                    losses_here.push((l.formula.as_str(), l.mass));
                }
            }
        }
        if cfg.add_losses {
            if !has_real_mod {
                for &(f, lm) in residue_neutral_losses(aa) {
                    losses_here.push((f, lm));
                }
            }
            res_losses.push(losses_here);
        }
        res_masses.push(m);
    }

    let mut nterm_mass = 0.0f64;
    for m in seq.nterm_mods.iter().chain(seq.global_nterm_mods()) {
        if m.is_info_only() {
            continue;
        }
        nterm_mass += m
            .mono_mass_for(None)
            .ok_or_else(|| ChemistryError::UnknownModification(m.canonical_name().to_string()))?;
    }
    let mut cterm_mass = 0.0f64;
    for m in seq.cterm_mods.iter().chain(seq.global_cterm_mods()) {
        if m.is_info_only() {
            continue;
        }
        cterm_mass += m
            .mono_mass_for(None)
            .ok_or_else(|| ChemistryError::UnknownModification(m.canonical_name().to_string()))?;
    }

    let n_charges = (eff_max_charge - cfg.min_charge + 1) as usize;
    let est_cap = len
        .saturating_mul(2)
        .saturating_mul(n_charges)
        .saturating_mul(if cfg.add_losses { 4 } else { 1 })
        .min(65_536);
    let mut ions = Vec::with_capacity(est_cap);

    if cfg.add_b_ions {
        let start_b = if cfg.add_first_prefix_ion { 1 } else { 2 };
        let mut prefix_mass = nterm_mass;
        let mut seen_losses: HashSet<&str> = HashSet::new();
        let mut active_losses: Vec<(&str, f64)> = Vec::new();

        for k in 1..len {
            prefix_mass += res_masses[k - 1];
            if cfg.add_losses {
                for &(f, lm) in &res_losses[k - 1] {
                    if seen_losses.insert(f) {
                        active_losses.push((f, lm));
                    }
                }
            }
            if k < start_b {
                continue;
            }
            for z in cfg.min_charge..=eff_max_charge {
                let zf = z as f64;
                let mz = (prefix_mass + zf * PROTON_MASS) / zf;
                if mz > 0.0 {
                    ions.push(TheoreticalIon {
                        mz,
                        name: format_ion_name(IonSeries::B, k, None, z),
                        series: IonSeries::B,
                        ordinal: k,
                        charge: z,
                        loss_formula: None,
                        loss_mass: 0.0,
                    });
                }
                if cfg.add_losses {
                    for &(f, lm) in &active_losses {
                        let loss_mz = (prefix_mass - lm + zf * PROTON_MASS) / zf;
                        if loss_mz > 0.0 {
                            ions.push(TheoreticalIon {
                                mz: loss_mz,
                                name: format_ion_name(IonSeries::B, k, Some(f), z),
                                series: IonSeries::B,
                                ordinal: k,
                                charge: z,
                                loss_formula: Some(f.to_string()),
                                loss_mass: lm,
                            });
                        }
                    }
                }
            }
        }
    }

    if cfg.add_y_ions {
        let mut suffix_mass = WATER_MASS + cterm_mass;
        let mut seen_losses: HashSet<&str> = HashSet::new();
        let mut active_losses: Vec<(&str, f64)> = Vec::new();

        for k in 1..len {
            let idx = len - k;
            suffix_mass += res_masses[idx];
            if cfg.add_losses {
                for &(f, lm) in &res_losses[idx] {
                    if seen_losses.insert(f) {
                        active_losses.push((f, lm));
                    }
                }
            }
            for z in cfg.min_charge..=eff_max_charge {
                let zf = z as f64;
                let mz = (suffix_mass + zf * PROTON_MASS) / zf;
                if mz > 0.0 {
                    ions.push(TheoreticalIon {
                        mz,
                        name: format_ion_name(IonSeries::Y, k, None, z),
                        series: IonSeries::Y,
                        ordinal: k,
                        charge: z,
                        loss_formula: None,
                        loss_mass: 0.0,
                    });
                }
                if cfg.add_losses {
                    for &(f, lm) in &active_losses {
                        let loss_mz = (suffix_mass - lm + zf * PROTON_MASS) / zf;
                        if loss_mz > 0.0 {
                            ions.push(TheoreticalIon {
                                mz: loss_mz,
                                name: format_ion_name(IonSeries::Y, k, Some(f), z),
                                series: IonSeries::Y,
                                ordinal: k,
                                charge: z,
                                loss_formula: Some(f.to_string()),
                                loss_mass: lm,
                            });
                        }
                    }
                }
            }
        }
    }

    ions.sort_by(|a, b| a.mz.total_cmp(&b.mz).then_with(|| a.name.cmp(&b.name)));

    Ok(ions)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_openms_exact_parity_no_losses() {
        let seq = PeptideSequence::from_openms("(Acetyl)ESKS(Phospho)SPRPTAEK").unwrap();
        let ions = generate_theoretical_spectrum(
            &seq,
            &TheoSpecConfig {
                add_b_ions: true,
                add_y_ions: true,
                add_first_prefix_ion: true,
                add_losses: false,
                min_charge: 1,
                max_charge: 2,
            },
        )
        .unwrap();
        assert_eq!(ions.len(), 44);
        assert_eq!(ions[0].name, "y1++");
        assert!((ions[0].mz - 74.060041).abs() < 1e-5, "got {}", ions[0].mz);
        assert_eq!(ions[1].name, "b1++");
        assert!((ions[1].mz - 86.533856).abs() < 1e-5, "got {}", ions[1].mz);
        assert_eq!(ions[4].name, "y1+");
        assert!((ions[4].mz - 147.112805).abs() < 1e-5);
        assert_eq!(ions[5].name, "b1+");
        assert!((ions[5].mz - 172.060436).abs() < 1e-5);
    }

    #[test]
    fn test_openms_exact_parity_with_losses() {
        let seq = PeptideSequence::from_openms("(Acetyl)ESKS(Phospho)SPRPTAEK").unwrap();
        let ions = generate_theoretical_spectrum(
            &seq,
            &TheoSpecConfig {
                add_b_ions: true,
                add_y_ions: true,
                add_first_prefix_ion: true,
                add_losses: true,
                min_charge: 1,
                max_charge: 2,
            },
        )
        .unwrap();
        assert_eq!(ions.len(), 192);
        let b4_loss = ions.iter().find(|i| i.name == "b4-H3O4P1++").unwrap();
        assert!((b4_loss.mz - 228.608084).abs() < 1e-5, "got {}", b4_loss.mz);
        let y6_loss = ions.iter().find(|i| i.name == "y6-C1H2N1O1+").unwrap();
        assert!((y6_loss.mz - 657.380429).abs() < 1e-5, "got {}", y6_loss.mz);
    }

    #[test]
    fn test_openms_exact_parity_ox_phospho_ty() {
        let seq = PeptideSequence::from_openms("AM(Oxidation)SY(Phospho)T(Phospho)K").unwrap();
        let ions = generate_theoretical_spectrum(
            &seq,
            &TheoSpecConfig {
                add_b_ions: true,
                add_y_ions: true,
                add_first_prefix_ion: true,
                add_losses: true,
                min_charge: 1,
                max_charge: 1,
            },
        )
        .unwrap();
        assert_eq!(ions.len(), 30);
        // y2 = T(Phospho)K: T has Phospho (H3O4P1 loss), so no H2O1 loss on y2!
        assert!(ions.iter().any(|i| i.name == "y2-H3O4P1+"));
        assert!(ions.iter().any(|i| i.name == "y2-H3N1+"));
        assert!(!ions.iter().any(|i| i.name == "y2-H2O1+"));
    }
}
