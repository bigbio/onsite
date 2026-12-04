//! Spectrum types and OpenMS-compatible theoretical b/y fragment ion generator.

use std::collections::HashSet;

use crate::chemistry::{
    residue_internal_mass, residue_neutral_losses, ChemistryError, ModDb, NeutralLoss,
    PeptideSequence, PHOSPHO_MASS, PROTON_MASS, WATER_MASS,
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

#[inline]
fn push_unique_loss(
    stack: &mut [(&'static str, f64); 16],
    stack_len: &mut usize,
    overflow: &mut Vec<(&'static str, f64)>,
    formula: &'static str,
    mass: f64,
) {
    if stack[..*stack_len].iter().any(|&(ef, _)| ef == formula) {
        return;
    }
    if *stack_len < stack.len() {
        stack[*stack_len] = (formula, mass);
        *stack_len += 1;
    } else if !overflow.iter().any(|&(ef, _)| ef == formula) {
        overflow.push((formula, mass));
    }
}

/// Precomputed per-residue masses and neutral losses for a base peptidoform (with target
/// phosphorylation stripped), allowing zero-allocation theoretical m/z generation across
/// all site permutations in AScore and PhosphoRS with exact bit-level parity.
#[derive(Debug, Clone)]
pub struct PreparedBackbone {
    pub residues: Vec<u8>,
    pub base_res_masses: Vec<f64>,
    pub base_res_losses: Vec<Vec<(&'static str, f64)>>,
    pub phospho_masses: Vec<f64>,
    pub phospho_losses: Vec<&'static [NeutralLoss]>,
    pub nterm_mass: f64,
    pub cterm_mass: f64,
}

impl PreparedBackbone {
    /// Precompute backbone masses and neutral losses once per peptide.
    pub fn from_peptidoform(
        base_no_phospho: &PeptideSequence,
        add_decoys: bool,
    ) -> Result<Self, ChemistryError> {
        let len = base_no_phospho.len();
        if base_no_phospho.residue_mods.len() != len {
            return Err(ChemistryError::InvalidSyntax(format!(
                "residue_mods length ({}) does not match residues length ({len})",
                base_no_phospho.residue_mods.len()
            )));
        }

        let db = ModDb::global();
        let mut base_res_masses = Vec::with_capacity(len);
        let mut base_res_losses = Vec::with_capacity(len);
        let mut phospho_masses = Vec::with_capacity(len);
        let mut phospho_losses = Vec::with_capacity(len);

        for (idx, &aa) in base_no_phospho.residues.iter().enumerate() {
            let mut m =
                residue_internal_mass(aa).ok_or(ChemistryError::UnknownResidue(aa as char))?;
            let mut has_real_mod = false;
            let mut losses_here: Vec<(&'static str, f64)> = Vec::new();
            for mod_item in base_no_phospho.residue_mods[idx]
                .iter()
                .chain(base_no_phospho.global_mods_for_residue(aa))
            {
                if mod_item.is_info_only() {
                    continue;
                }
                has_real_mod = true;
                m += mod_item.mono_mass_for(Some(aa as char)).ok_or_else(|| {
                    ChemistryError::UnknownModification(mod_item.canonical_name().to_string())
                })?;
                for l in mod_item.neutral_losses(Some(aa as char)) {
                    losses_here.push((l.formula.as_str(), l.mass));
                }
            }
            if !has_real_mod {
                for &(f, lm) in residue_neutral_losses(aa) {
                    losses_here.push((f, lm));
                }
            }
            base_res_masses.push(m);
            base_res_losses.push(losses_here);

            let is_decoy_aa = add_decoys && aa.eq_ignore_ascii_case(&b'A');
            let key = if is_decoy_aa {
                "UNIMOD:99913"
            } else {
                "UNIMOD:21"
            };
            let pm = db
                .lookup(key, Some(aa as char))
                .map(|e| e.diff_mono)
                .unwrap_or(PHOSPHO_MASS);
            let pl = db.neutral_losses(key, Some(aa as char));
            phospho_masses.push(pm);
            phospho_losses.push(pl);
        }

        let mut nterm_mass = 0.0f64;
        for m in base_no_phospho
            .nterm_mods
            .iter()
            .chain(base_no_phospho.global_nterm_mods())
        {
            if m.is_info_only() {
                continue;
            }
            nterm_mass += m.mono_mass_for(None).ok_or_else(|| {
                ChemistryError::UnknownModification(m.canonical_name().to_string())
            })?;
        }
        let mut cterm_mass = 0.0f64;
        for m in base_no_phospho
            .cterm_mods
            .iter()
            .chain(base_no_phospho.global_cterm_mods())
        {
            if m.is_info_only() {
                continue;
            }
            cterm_mass += m.mono_mass_for(None).ok_or_else(|| {
                ChemistryError::UnknownModification(m.canonical_name().to_string())
            })?;
        }

        Ok(Self {
            residues: base_no_phospho.residues.clone(),
            base_res_masses,
            base_res_losses,
            phospho_masses,
            phospho_losses,
            nterm_mass,
            cterm_mass,
        })
    }

    /// Fill `out` with sorted charge-1 b/y theoretical m/z values (matching AScore's
    /// `add_first_prefix_ion = true, add_losses = false, z = 1`) for `phospho_sites`.
    pub fn fill_ascore_mz(&self, phospho_sites: &[usize], out: &mut Vec<f64>) {
        out.clear();
        let len = self.residues.len();
        if len < 2 {
            return;
        }
        out.reserve((len - 1) * 2);

        let mut is_p = [false; 64];
        let mut is_p_overflow: Vec<bool> = Vec::new();
        let mask: &[bool] = if len <= 64 {
            for &s in phospho_sites {
                if s < len {
                    is_p[s] = true;
                }
            }
            &is_p[..len]
        } else {
            is_p_overflow.resize(len, false);
            for &s in phospho_sites {
                if s < len {
                    is_p_overflow[s] = true;
                }
            }
            &is_p_overflow
        };

        let mut prefix_mass = self.nterm_mass;
        for k in 1..len {
            let idx = k - 1;
            prefix_mass += self.base_res_masses[idx];
            if mask[idx] {
                prefix_mass += self.phospho_masses[idx];
            }
            let mz = prefix_mass + PROTON_MASS;
            if mz > 0.0 {
                out.push(mz);
            }
        }

        let mut suffix_mass = WATER_MASS + self.cterm_mass;
        for k in 1..len {
            let idx = len - k;
            suffix_mass += self.base_res_masses[idx];
            if mask[idx] {
                suffix_mass += self.phospho_masses[idx];
            }
            let mz = suffix_mass + PROTON_MASS;
            if mz > 0.0 {
                out.push(mz);
            }
        }

        out.sort_by(|a, b| a.total_cmp(b));
    }

    /// Fill `out` with sorted charge-validated, loss-filtered b/y theoretical m/z values
    /// matching `phosphors.rs::theo_mz_charge_valid` with zero heap allocations.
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

        let mut is_p = [false; 64];
        let mut is_p_overflow: Vec<bool> = Vec::new();
        let mask: &[bool] = if len <= 64 {
            for &s in phospho_sites {
                if s < len {
                    is_p[s] = true;
                }
            }
            &is_p[..len]
        } else {
            is_p_overflow.resize(len, false);
            for &s in phospho_sites {
                if s < len {
                    is_p_overflow[s] = true;
                }
            }
            &is_p_overflow
        };

        let mut loss_stack: [(&'static str, f64); 16] = [("", 0.0); 16];
        let mut loss_len = 0usize;
        let mut loss_overflow: Vec<(&'static str, f64)> = Vec::new();

        let mut prefix_mass = self.nterm_mass;
        for k in 1..len {
            let idx = k - 1;
            prefix_mass += self.base_res_masses[idx];
            if mask[idx] {
                prefix_mass += self.phospho_masses[idx];
                if add_neutral_losses {
                    for l in self.phospho_losses[idx] {
                        push_unique_loss(
                            &mut loss_stack,
                            &mut loss_len,
                            &mut loss_overflow,
                            l.formula.as_str(),
                            l.mass,
                        );
                    }
                }
            } else if add_neutral_losses {
                for &(f, lm) in &self.base_res_losses[idx] {
                    push_unique_loss(&mut loss_stack, &mut loss_len, &mut loss_overflow, f, lm);
                }
            }
            if k < 2 {
                continue;
            }
            let z_cap = max_z.min(k as i32);
            for z in 1..=z_cap {
                let zf = z as f64;
                let mz = (prefix_mass + zf * PROTON_MASS) / zf;
                if mz > 0.0 {
                    out.push(mz);
                }
                if add_neutral_losses {
                    for &(_, lm) in loss_stack[..loss_len].iter().chain(loss_overflow.iter()) {
                        if lm > 0.0 && (lm - PHOSPHO_MASS).abs() <= loss_filter_tol_da {
                            continue;
                        }
                        let loss_mz = (prefix_mass - lm + zf * PROTON_MASS) / zf;
                        if loss_mz > 0.0 {
                            out.push(loss_mz);
                        }
                    }
                }
            }
        }

        loss_len = 0;
        loss_overflow.clear();
        let mut suffix_mass = WATER_MASS + self.cterm_mass;
        for k in 1..len {
            let idx = len - k;
            suffix_mass += self.base_res_masses[idx];
            if mask[idx] {
                suffix_mass += self.phospho_masses[idx];
                if add_neutral_losses {
                    for l in self.phospho_losses[idx] {
                        push_unique_loss(
                            &mut loss_stack,
                            &mut loss_len,
                            &mut loss_overflow,
                            l.formula.as_str(),
                            l.mass,
                        );
                    }
                }
            } else if add_neutral_losses {
                for &(f, lm) in &self.base_res_losses[idx] {
                    push_unique_loss(&mut loss_stack, &mut loss_len, &mut loss_overflow, f, lm);
                }
            }
            let z_cap = max_z.min(k as i32);
            for z in 1..=z_cap {
                let zf = z as f64;
                let mz = (suffix_mass + zf * PROTON_MASS) / zf;
                if mz > 0.0 {
                    out.push(mz);
                }
                if add_neutral_losses {
                    for &(_, lm) in loss_stack[..loss_len].iter().chain(loss_overflow.iter()) {
                        if lm > 0.0 && (lm - PHOSPHO_MASS).abs() <= loss_filter_tol_da {
                            continue;
                        }
                        let loss_mz = (suffix_mass - lm + zf * PROTON_MASS) / zf;
                        if loss_mz > 0.0 {
                            out.push(loss_mz);
                        }
                    }
                }
            }
        }

        out.sort_by(|a, b| a.total_cmp(b));
    }
}

/// Emit LucXor training theoretical fragment ions (y-series then b-series, each sorted by ascending
/// m/z, ignoring terminal modifications, with neutral losses and charges `1..=max_charge`) directly
/// into `theo_mz` and `ion_types` with zero `String` or `HashMap` allocations.
pub fn fill_lucxor_training_ions(
    seq: &PeptideSequence,
    max_charge: i32,
    min_mz: f64,
    theo_mz: &mut Vec<f64>,
    ion_types: &mut Vec<u8>,
) -> Result<(), ChemistryError> {
    theo_mz.clear();
    ion_types.clear();

    let len = seq.len();
    const MAX_FRAGMENT_CHARGE: i32 = 50;
    let eff_max_charge = max_charge.min(MAX_FRAGMENT_CHARGE);
    if len < 2 || eff_max_charge < 1 {
        return Ok(());
    }
    if seq.residue_mods.len() != len {
        return Err(ChemistryError::InvalidSyntax(format!(
            "residue_mods length ({}) does not match residues length ({len})",
            seq.residue_mods.len()
        )));
    }

    let mut res_masses = Vec::with_capacity(len);
    let mut flat_losses: Vec<(&'static str, f64)> = Vec::with_capacity(len * 2);
    let mut loss_ends: Vec<usize> = Vec::with_capacity(len);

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
            for l in mod_item.neutral_losses(Some(aa as char)) {
                flat_losses.push((l.formula.as_str(), l.mass));
            }
        }
        if !has_real_mod {
            for &(f, lm) in residue_neutral_losses(aa) {
                flat_losses.push((f, lm));
            }
        }
        loss_ends.push(flat_losses.len());
        res_masses.push(m);
    }

    let mut active_stack: [(&'static str, f64); 16] = [("", 0.0); 16];
    let mut active_overflow: Vec<(&'static str, f64)> = Vec::new();

    let mut suffix_mass = WATER_MASS;
    let mut active_len = 0usize;
    for k in 1..len {
        let idx = len - k;
        suffix_mass += res_masses[idx];
        let start = if idx == 0 { 0 } else { loss_ends[idx - 1] };
        let end = loss_ends[idx];
        for &(f, lm) in &flat_losses[start..end] {
            push_unique_loss(
                &mut active_stack,
                &mut active_len,
                &mut active_overflow,
                f,
                lm,
            );
        }
        for z in 1..=eff_max_charge {
            let zf = z as f64;
            let mz = (suffix_mass + zf * PROTON_MASS) / zf;
            if mz > min_mz {
                theo_mz.push(mz);
            }
            for &(_, lm) in &active_stack[..active_len] {
                let loss_mz = (suffix_mass - lm + zf * PROTON_MASS) / zf;
                if loss_mz > min_mz {
                    theo_mz.push(loss_mz);
                }
            }
            for &(_, lm) in &active_overflow {
                let loss_mz = (suffix_mass - lm + zf * PROTON_MASS) / zf;
                if loss_mz > min_mz {
                    theo_mz.push(loss_mz);
                }
            }
        }
    }
    let y_count = theo_mz.len();
    theo_mz[..y_count].sort_by(|a, b| a.total_cmp(b));

    let mut prefix_mass = 0.0f64;
    active_len = 0;
    active_overflow.clear();
    for k in 1..len {
        let idx = k - 1;
        prefix_mass += res_masses[idx];
        let start = if idx == 0 { 0 } else { loss_ends[idx - 1] };
        let end = loss_ends[idx];
        for &(f, lm) in &flat_losses[start..end] {
            push_unique_loss(
                &mut active_stack,
                &mut active_len,
                &mut active_overflow,
                f,
                lm,
            );
        }
        for z in 1..=eff_max_charge {
            let zf = z as f64;
            let mz = (prefix_mass + zf * PROTON_MASS) / zf;
            if mz > min_mz {
                theo_mz.push(mz);
            }
            for &(_, lm) in &active_stack[..active_len] {
                let loss_mz = (prefix_mass - lm + zf * PROTON_MASS) / zf;
                if loss_mz > min_mz {
                    theo_mz.push(loss_mz);
                }
            }
            for &(_, lm) in &active_overflow {
                let loss_mz = (prefix_mass - lm + zf * PROTON_MASS) / zf;
                if loss_mz > min_mz {
                    theo_mz.push(loss_mz);
                }
            }
        }
    }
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
    fn test_fast_ion_generators_match_reference_spectrum() {
        let seq =
            PeptideSequence::from_openms("(Acetyl)AM(Oxidation)SY(Phospho)T(Phospho)K").unwrap();
        let mut theo_mz = Vec::new();
        let mut ion_types = Vec::new();
        fill_lucxor_training_ions(&seq, 2, 150.0, &mut theo_mz, &mut ion_types).unwrap();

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
