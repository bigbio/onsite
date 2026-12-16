//! Spectrum types and OpenMS-compatible theoretical b/y fragment ion generator.

use crate::chemistry::{
    residue_internal_mass, residue_neutral_losses, ChemistryError, ModDb, Modification,
    NeutralLoss, PeptideSequence, PHOSPHO_MASS, PROTON_MASS, WATER_MASS,
};
use crate::ptm::PtmRule;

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
    let prefix = if series == IonSeries::B { 'b' } else { 'y' };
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

struct LossSet {
    stack: [(&'static str, f64); 16],
    len: usize,
    overflow: Vec<(&'static str, f64)>,
}

impl LossSet {
    fn new() -> Self {
        Self {
            stack: [("", 0.0); 16],
            len: 0,
            overflow: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.len = 0;
        self.overflow.clear();
    }

    #[inline]
    fn insert(&mut self, formula: &'static str, mass: f64) {
        if self.stack[..self.len].iter().any(|&(ef, _)| ef == formula) {
            return;
        }
        if self.len < self.stack.len() {
            self.stack[self.len] = (formula, mass);
            self.len += 1;
        } else if !self.overflow.iter().any(|&(ef, _)| ef == formula) {
            self.overflow.push((formula, mass));
        }
    }

    fn iter(&self) -> impl Iterator<Item = (&'static str, f64)> + '_ {
        self.stack[..self.len]
            .iter()
            .chain(self.overflow.iter())
            .copied()
    }
}

type ResidueMassLosses = (Vec<f64>, Vec<(&'static str, f64)>, Vec<usize>);

fn collect_residue_masses_and_losses(
    seq: &PeptideSequence,
    add_losses: bool,
) -> Result<ResidueMassLosses, ChemistryError> {
    let len = seq.len();
    if seq.residue_mods.len() != len {
        return Err(ChemistryError::InvalidSyntax(format!(
            "residue_mods length ({}) does not match residues length ({len})",
            seq.residue_mods.len()
        )));
    }
    let mut masses = Vec::with_capacity(len);
    let mut flat_losses = Vec::with_capacity(if add_losses { len * 2 } else { 0 });
    let mut loss_ends = Vec::with_capacity(if add_losses { len } else { 0 });
    for (idx, &aa) in seq.residues.iter().enumerate() {
        let mut m = residue_internal_mass(aa).ok_or(ChemistryError::UnknownResidue(aa as char))?;
        let mut has_real_mod = false;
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
            if add_losses {
                for l in mod_item.neutral_losses(Some(aa as char)) {
                    flat_losses.push((l.formula.as_str(), l.mass));
                }
            }
        }
        if add_losses {
            if !has_real_mod {
                flat_losses.extend_from_slice(residue_neutral_losses(aa));
            }
            loss_ends.push(flat_losses.len());
        }
        masses.push(m);
    }
    Ok((masses, flat_losses, loss_ends))
}

fn terminal_mass<'a>(mods: impl Iterator<Item = &'a Modification>) -> Result<f64, ChemistryError> {
    let mut total = 0.0f64;
    for m in mods {
        if !m.is_info_only() {
            total += m.mono_mass_for(None).ok_or_else(|| {
                ChemistryError::UnknownModification(m.canonical_name().to_string())
            })?;
        }
    }
    Ok(total)
}

#[allow(clippy::too_many_arguments)]
fn emit_theoretical_series(
    series: IonSeries,
    len: usize,
    start_k: usize,
    init_mass: f64,
    masses: &[f64],
    flat_losses: &[(&'static str, f64)],
    loss_ends: &[usize],
    cfg: &TheoSpecConfig,
    eff_max_charge: i32,
    ions: &mut Vec<TheoreticalIon>,
) {
    let mut acc = init_mass;
    let mut active = LossSet::new();
    for k in 1..len {
        let idx = if series == IonSeries::B {
            k - 1
        } else {
            len - k
        };
        acc += masses[idx];
        if cfg.add_losses {
            let start = if idx == 0 { 0 } else { loss_ends[idx - 1] };
            for &(f, lm) in &flat_losses[start..loss_ends[idx]] {
                active.insert(f, lm);
            }
        }
        if k < start_k {
            continue;
        }
        for z in cfg.min_charge..=eff_max_charge {
            let zf = z as f64;
            let mz = (acc + zf * PROTON_MASS) / zf;
            if mz > 0.0 {
                ions.push(TheoreticalIon {
                    mz,
                    name: format_ion_name(series, k, None, z),
                    series,
                    ordinal: k,
                    charge: z,
                    loss_formula: None,
                    loss_mass: 0.0,
                });
            }
            if cfg.add_losses {
                for (f, lm) in active.iter() {
                    let loss_mz = (acc - lm + zf * PROTON_MASS) / zf;
                    if loss_mz > 0.0 {
                        ions.push(TheoreticalIon {
                            mz: loss_mz,
                            name: format_ion_name(series, k, Some(f), z),
                            series,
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

pub fn generate_theoretical_spectrum(
    seq: &PeptideSequence,
    cfg: &TheoSpecConfig,
) -> Result<Vec<TheoreticalIon>, ChemistryError> {
    let len = seq.len();
    let eff_max_charge = cfg.max_charge.min(50);
    if len < 2 || eff_max_charge < cfg.min_charge || cfg.min_charge < 1 {
        return Ok(Vec::new());
    }
    let (masses, flat_losses, loss_ends) = collect_residue_masses_and_losses(seq, cfg.add_losses)?;
    let nterm_mass = terminal_mass(seq.nterm_mods.iter().chain(seq.global_nterm_mods()))?;
    let cterm_mass = terminal_mass(seq.cterm_mods.iter().chain(seq.global_cterm_mods()))?;

    let n_charges = (eff_max_charge - cfg.min_charge + 1) as usize;
    let cap = len
        .saturating_mul(2 * n_charges * if cfg.add_losses { 4 } else { 1 })
        .min(65_536);
    let mut ions = Vec::with_capacity(cap);

    if cfg.add_b_ions {
        let start_b = if cfg.add_first_prefix_ion { 1 } else { 2 };
        emit_theoretical_series(
            IonSeries::B,
            len,
            start_b,
            nterm_mass,
            &masses,
            &flat_losses,
            &loss_ends,
            cfg,
            eff_max_charge,
            &mut ions,
        );
    }
    if cfg.add_y_ions {
        emit_theoretical_series(
            IonSeries::Y,
            len,
            1,
            WATER_MASS + cterm_mass,
            &masses,
            &flat_losses,
            &loss_ends,
            cfg,
            eff_max_charge,
            &mut ions,
        );
    }
    ions.sort_by(|a, b| a.mz.total_cmp(&b.mz).then_with(|| a.name.cmp(&b.name)));
    Ok(ions)
}

#[inline]
fn with_site_mask<R>(len: usize, sites: &[usize], f: impl FnOnce(&[bool]) -> R) -> R {
    if len <= 64 {
        let mut buf = [false; 64];
        for &s in sites {
            if s < len {
                buf[s] = true;
            }
        }
        f(&buf[..len])
    } else {
        let mut buf = vec![false; len];
        for &s in sites {
            if s < len {
                buf[s] = true;
            }
        }
        f(&buf)
    }
}

/// Precomputed per-residue masses and neutral losses for fast zero-alloc permutation scoring.
///
/// `phospho_masses` and `phospho_losses` hold, per residue, the mass shift and neutral losses
/// the target modification adds when an isoform places it there; `site_loss_filter_mass` is the
/// neutral loss (the whole modification) that PhosphoRS-style fragment lists leave out.
#[derive(Debug, Clone)]
pub struct PreparedBackbone {
    pub residues: Vec<u8>,
    pub base_res_masses: Vec<f64>,
    pub base_res_losses: Vec<Vec<(&'static str, f64)>>,
    pub phospho_masses: Vec<f64>,
    pub phospho_losses: Vec<&'static [NeutralLoss]>,
    pub site_loss_filter_mass: f64,
    pub nterm_mass: f64,
    pub cterm_mass: f64,
}

impl PreparedBackbone {
    pub fn from_peptidoform(
        base_no_phospho: &PeptideSequence,
        add_decoys: bool,
    ) -> Result<Self, ChemistryError> {
        let (base_res_masses, flat_losses, loss_ends) =
            collect_residue_masses_and_losses(base_no_phospho, true)?;
        let len = base_no_phospho.len();
        let db = ModDb::global();
        let mut base_res_losses = Vec::with_capacity(len);
        let mut phospho_masses = Vec::with_capacity(len);
        let mut phospho_losses = Vec::with_capacity(len);

        for (idx, &aa) in base_no_phospho.residues.iter().enumerate() {
            let start = if idx == 0 { 0 } else { loss_ends[idx - 1] };
            base_res_losses.push(flat_losses[start..loss_ends[idx]].to_vec());
            let key = if add_decoys && aa.eq_ignore_ascii_case(&b'A') {
                "UNIMOD:99913"
            } else {
                "UNIMOD:21"
            };
            phospho_masses.push(
                db.lookup(key, Some(aa as char))
                    .map(|e| e.diff_mono)
                    .unwrap_or(PHOSPHO_MASS),
            );
            phospho_losses.push(db.neutral_losses(key, Some(aa as char)));
        }

        let nterm_mass = terminal_mass(
            base_no_phospho
                .nterm_mods
                .iter()
                .chain(base_no_phospho.global_nterm_mods()),
        )?;
        let cterm_mass = terminal_mass(
            base_no_phospho
                .cterm_mods
                .iter()
                .chain(base_no_phospho.global_cterm_mods()),
        )?;

        Ok(Self {
            residues: base_no_phospho.residues.clone(),
            base_res_masses,
            base_res_losses,
            phospho_masses,
            phospho_losses,
            site_loss_filter_mass: PHOSPHO_MASS,
            nterm_mass,
            cterm_mass,
        })
    }

    /// Backbone whose candidate residues carry the mass and losses of `rule` (and of its decoy
    /// residue when `add_decoys`); terminal modifications of `base` stay in the b/y masses.
    pub fn from_rule(
        base: &PeptideSequence,
        rule: &'static PtmRule,
        add_decoys: bool,
    ) -> Result<Self, ChemistryError> {
        Self::from_rule_with_label(base, rule, add_decoys, 0.0)
    }

    /// [`Self::from_rule`] for a label-swap PSM ([`crate::ptm::label_swap`]): `base` carries the
    /// label on every candidate residue, so placing the modification adds its mass minus
    /// `label_mass`, on target and decoy residues alike. The neutral losses of the modification
    /// are unchanged.
    pub fn from_rule_with_label(
        base: &PeptideSequence,
        rule: &'static PtmRule,
        add_decoys: bool,
        label_mass: f64,
    ) -> Result<Self, ChemistryError> {
        let (base_res_masses, flat_losses, loss_ends) =
            collect_residue_masses_and_losses(base, true)?;
        let len = base.len();
        let mut base_res_losses = Vec::with_capacity(len);
        let mut site_masses = Vec::with_capacity(len);
        let mut site_losses: Vec<&'static [NeutralLoss]> = Vec::with_capacity(len);
        for (idx, &aa) in base.residues.iter().enumerate() {
            let start = if idx == 0 { 0 } else { loss_ends[idx - 1] };
            base_res_losses.push(flat_losses[start..loss_ends[idx]].to_vec());
            let site = match rule.target_site(aa) {
                Some(chem) => Some(chem),
                None if add_decoys => rule.decoy_site(aa),
                None => None,
            };
            match site {
                Some(chem) => {
                    site_masses.push(chem.mass - label_mass);
                    site_losses.push(chem.losses.as_slice());
                }
                None => {
                    site_masses.push(0.0);
                    site_losses.push(&[]);
                }
            }
        }
        let nterm_mass = terminal_mass(base.nterm_mods.iter().chain(base.global_nterm_mods()))?;
        let cterm_mass = terminal_mass(base.cterm_mods.iter().chain(base.global_cterm_mods()))?;
        Ok(Self {
            residues: base.residues.clone(),
            base_res_masses,
            base_res_losses,
            phospho_masses: site_masses,
            phospho_losses: site_losses,
            site_loss_filter_mass: rule.mass(),
            nterm_mass,
            cterm_mass,
        })
    }

    pub fn fill_ascore_mz(&self, phospho_sites: &[usize], out: &mut Vec<f64>) {
        out.clear();
        let len = self.residues.len();
        if len < 2 {
            return;
        }
        out.reserve((len - 1) * 2);
        with_site_mask(len, phospho_sites, |mask| {
            let mut prefix = self.nterm_mass;
            let mut suffix = WATER_MASS + self.cterm_mass;
            for k in 1..len {
                let bi = k - 1;
                prefix += self.base_res_masses[bi]
                    + if mask[bi] {
                        self.phospho_masses[bi]
                    } else {
                        0.0
                    };
                let b_mz = prefix + PROTON_MASS;
                if b_mz > 0.0 {
                    out.push(b_mz);
                }
                let yi = len - k;
                suffix += self.base_res_masses[yi]
                    + if mask[yi] {
                        self.phospho_masses[yi]
                    } else {
                        0.0
                    };
                let y_mz = suffix + PROTON_MASS;
                if y_mz > 0.0 {
                    out.push(y_mz);
                }
            }
        });
        out.sort_by(|a, b| a.total_cmp(b));
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_phosphors_series(
        &self,
        is_b: bool,
        mask: &[bool],
        max_z: i32,
        add_neutral_losses: bool,
        loss_filter_tol_da: f64,
        losses: &mut LossSet,
        out: &mut Vec<f64>,
    ) {
        let len = self.residues.len();
        losses.clear();
        let mut acc = if is_b {
            self.nterm_mass
        } else {
            WATER_MASS + self.cterm_mass
        };
        for k in 1..len {
            let idx = if is_b { k - 1 } else { len - k };
            acc += self.base_res_masses[idx];
            if mask[idx] {
                acc += self.phospho_masses[idx];
                if add_neutral_losses {
                    for l in self.phospho_losses[idx] {
                        losses.insert(l.formula.as_str(), l.mass);
                    }
                }
            } else if add_neutral_losses {
                for &(f, lm) in &self.base_res_losses[idx] {
                    losses.insert(f, lm);
                }
            }
            if is_b && k < 2 {
                continue;
            }
            let z_cap = max_z.min(k as i32);
            for z in 1..=z_cap {
                let zf = z as f64;
                let mz = (acc + zf * PROTON_MASS) / zf;
                if mz > 0.0 {
                    out.push(mz);
                }
                if add_neutral_losses {
                    for (_, lm) in losses.iter() {
                        if lm > 0.0 && (lm - self.site_loss_filter_mass).abs() <= loss_filter_tol_da
                        {
                            continue;
                        }
                        let loss_mz = (acc - lm + zf * PROTON_MASS) / zf;
                        if loss_mz > 0.0 {
                            out.push(loss_mz);
                        }
                    }
                }
            }
        }
    }

    pub fn fill_phosphors_mz(
        &self,
        phospho_sites: &[usize],
        precursor_charge: i32,
        add_neutral_losses: bool,
        loss_filter_tol_da: f64,
        out: &mut Vec<f64>,
    ) {
        out.clear();
        let len = self.residues.len();
        let max_z = precursor_charge.saturating_sub(1).clamp(1, 20);
        if len < 2 || max_z < 1 {
            return;
        }
        with_site_mask(len, phospho_sites, |mask| {
            let mut losses = LossSet::new();
            self.emit_phosphors_series(
                true,
                mask,
                max_z,
                add_neutral_losses,
                loss_filter_tol_da,
                &mut losses,
                out,
            );
            self.emit_phosphors_series(
                false,
                mask,
                max_z,
                add_neutral_losses,
                loss_filter_tol_da,
                &mut losses,
                out,
            );
        });
        out.sort_by(|a, b| a.total_cmp(b));
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_training_series(
    is_b: bool,
    start_mass: f64,
    masses: &[f64],
    flat_losses: &[(&'static str, f64)],
    loss_ends: &[usize],
    eff_max_charge: i32,
    min_mz: f64,
    active: &mut LossSet,
    out: &mut Vec<f64>,
) {
    let len = masses.len();
    active.clear();
    let mut acc = start_mass;
    for k in 1..len {
        let idx = if is_b { k - 1 } else { len - k };
        acc += masses[idx];
        let start = if idx == 0 { 0 } else { loss_ends[idx - 1] };
        for &(f, lm) in &flat_losses[start..loss_ends[idx]] {
            active.insert(f, lm);
        }
        for z in 1..=eff_max_charge {
            let zf = z as f64;
            let mz = (acc + zf * PROTON_MASS) / zf;
            if mz > min_mz {
                out.push(mz);
            }
            for (_, lm) in active.iter() {
                let loss_mz = (acc - lm + zf * PROTON_MASS) / zf;
                if loss_mz > min_mz {
                    out.push(loss_mz);
                }
            }
        }
    }
}

/// Fragment ions of the LucXor model training. With `terminal_mods` the b ions carry the
/// N-terminal modifications and the y ions the C-terminal ones; without it terminal
/// modifications are ignored.
pub fn fill_lucxor_training_ions(
    seq: &PeptideSequence,
    max_charge: i32,
    min_mz: f64,
    terminal_mods: bool,
    theo_mz: &mut Vec<f64>,
    ion_types: &mut Vec<u8>,
) -> Result<(), ChemistryError> {
    theo_mz.clear();
    ion_types.clear();
    let len = seq.len();
    let eff_max_charge = max_charge.min(50);
    if len < 2 || eff_max_charge < 1 {
        return Ok(());
    }
    let (masses, flat_losses, loss_ends) = collect_residue_masses_and_losses(seq, true)?;
    let (nterm_mass, cterm_mass) = if terminal_mods {
        (
            terminal_mass(seq.nterm_mods.iter().chain(seq.global_nterm_mods()))?,
            terminal_mass(seq.cterm_mods.iter().chain(seq.global_cterm_mods()))?,
        )
    } else {
        (0.0, 0.0)
    };
    let mut active = LossSet::new();

    emit_training_series(
        false,
        WATER_MASS + cterm_mass,
        &masses,
        &flat_losses,
        &loss_ends,
        eff_max_charge,
        min_mz,
        &mut active,
        theo_mz,
    );
    let y_count = theo_mz.len();
    theo_mz[..y_count].sort_by(|a, b| a.total_cmp(b));

    emit_training_series(
        true,
        nterm_mass,
        &masses,
        &flat_losses,
        &loss_ends,
        eff_max_charge,
        min_mz,
        &mut active,
        theo_mz,
    );
    theo_mz[y_count..].sort_by(|a, b| a.total_cmp(b));

    ion_types.resize(y_count, b'y');
    ion_types.resize(theo_mz.len(), b'b');
    Ok(())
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

    #[test]
    fn training_ions_carry_terminal_modifications_on_request() {
        let plain = PeptideSequence::parse("PEPTIDEK").unwrap();
        let labeled = PeptideSequence::parse("[+229.162932]-PEPTIDEK-[+0.984016]").unwrap();
        let ions = |seq: &PeptideSequence, terminal_mods: bool| {
            let mut theo_mz = Vec::new();
            let mut ion_types = Vec::new();
            fill_lucxor_training_ions(seq, 1, 0.0, terminal_mods, &mut theo_mz, &mut ion_types)
                .unwrap();
            (theo_mz, ion_types)
        };
        let (plain_mz, plain_types) = ions(&plain, true);
        let (ignored_mz, _) = ions(&labeled, false);
        assert_eq!(ignored_mz, plain_mz);

        let (shifted_mz, shifted_types) = ions(&labeled, true);
        assert_eq!(shifted_types, plain_types);
        assert_eq!(shifted_mz.len(), plain_mz.len());
        for ((&got, &base), &kind) in shifted_mz.iter().zip(&plain_mz).zip(&plain_types) {
            let shift = if kind == b'b' { 229.162932 } else { 0.984016 };
            assert!(
                (got - base - shift).abs() < 1e-9,
                "{kind}: got {got}, expected {}",
                base + shift
            );
        }
    }

    #[test]
    fn test_fast_ion_generators_match_reference_spectrum() {
        let seq =
            PeptideSequence::from_openms("(Acetyl)AM(Oxidation)SY(Phospho)T(Phospho)K").unwrap();
        let mut theo_mz = Vec::new();
        let mut ion_types = Vec::new();
        fill_lucxor_training_ions(&seq, 2, 150.0, false, &mut theo_mz, &mut ion_types).unwrap();

        let ref_ions = generate_theoretical_spectrum(
            &seq.without_terminal_mods(),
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
        let mut ref_y: Vec<f64> = ref_ions
            .iter()
            .filter(|i| i.series == IonSeries::Y && i.mz > 150.0)
            .map(|i| i.mz)
            .collect();
        let mut ref_b: Vec<f64> = ref_ions
            .iter()
            .filter(|i| i.series == IonSeries::B && i.mz > 150.0)
            .map(|i| i.mz)
            .collect();
        ref_y.sort_by(|a, b| a.total_cmp(b));
        ref_b.sort_by(|a, b| a.total_cmp(b));
        let mut expected_mz = ref_y.clone();
        expected_mz.extend_from_slice(&ref_b);
        assert_eq!(theo_mz.len(), expected_mz.len());
        for (&got, &exp) in theo_mz.iter().zip(expected_mz.iter()) {
            assert!((got - exp).abs() < 1e-12, "got {got}, expected {exp}");
        }
        assert!(ion_types[..ref_y.len()].iter().all(|&t| t == b'y'));
        assert!(ion_types[ref_y.len()..].iter().all(|&t| t == b'b'));

        let base = seq.without_terminal_mods().without_target_phospho(false);
        let bb = PreparedBackbone::from_peptidoform(&base, false).unwrap();
        let mut fast_ascore = Vec::new();
        bb.fill_ascore_mz(&[3, 4], &mut fast_ascore);
        let ref_ascore = generate_theoretical_spectrum(
            &seq.without_terminal_mods(),
            &TheoSpecConfig {
                add_b_ions: true,
                add_y_ions: true,
                add_first_prefix_ion: true,
                add_losses: false,
                min_charge: 1,
                max_charge: 1,
            },
        )
        .unwrap();
        assert_eq!(fast_ascore.len(), ref_ascore.len());
        for (&got, exp) in fast_ascore.iter().zip(ref_ascore.iter()) {
            assert!(
                (got - exp.mz).abs() < 1e-12,
                "got {got}, expected {}",
                exp.mz
            );
        }

        let mut fast_prs = Vec::new();
        bb.fill_phosphors_mz(&[3, 4], 3, true, 0.01, &mut fast_prs);
        let ref_prs_all = generate_theoretical_spectrum(
            &seq.without_terminal_mods(),
            &TheoSpecConfig {
                add_b_ions: true,
                add_y_ions: true,
                add_first_prefix_ion: false,
                add_losses: true,
                min_charge: 1,
                max_charge: 2,
            },
        )
        .unwrap();
        let ref_prs: Vec<f64> = ref_prs_all
            .iter()
            .filter(|i| {
                i.charge <= i.ordinal as i32
                    && (i.loss_formula.is_none() || (i.loss_mass - PHOSPHO_MASS).abs() > 0.01)
            })
            .map(|i| i.mz)
            .collect();
        assert_eq!(fast_prs.len(), ref_prs.len());
        for (&got, &exp) in fast_prs.iter().zip(ref_prs.iter()) {
            assert!((got - exp).abs() < 1e-12, "got {got}, expected {exp}");
        }
    }
}
