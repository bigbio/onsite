//! PSI ProForma 2.0-native internal representation (`Peptidoform`) [cite:leduc2022_proforma].

mod format;
mod parse;

pub(crate) use parse::numeric_mass_tolerance;

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};

use crate::chemistry::{
    psi_mod_to_unimod, residue_internal_mass, ChemistryError, ModDb, NeutralLoss, PHOSPHO_MASS,
    PROTON_MASS, WATER_MASS,
};
use crate::psm::{ModPosition, ModificationEntry};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CvNamespace {
    Unimod,
    PsiMod,
    Resid,
    XlMod,
    Gno,
}

impl CvNamespace {
    pub const fn prefix(self) -> &'static str {
        match self {
            Self::Unimod => "UNIMOD",
            Self::PsiMod => "MOD",
            Self::Resid => "RESID",
            Self::XlMod => "XLMOD",
            Self::Gno => "GNO",
        }
    }

    pub fn from_prefix(raw: &str) -> Option<Self> {
        match raw.to_ascii_uppercase().as_str() {
            "UNIMOD" | "U" => Some(Self::Unimod),
            "MOD" | "M" => Some(Self::PsiMod),
            "RESID" | "R" => Some(Self::Resid),
            "XLMOD" | "X" => Some(Self::XlMod),
            "GNO" | "G" => Some(Self::Gno),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LocalizationTag {
    pub group: String,
    pub score: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ModKind {
    Cv {
        cv: CvNamespace,
        accession: Cow<'static, str>,
        name: Option<Cow<'static, str>>,
    },
    Named {
        name: Cow<'static, str>,
        accession: Option<Cow<'static, str>>,
    },
    MassDelta {
        mass: f64,
        raw: String,
        resolved_accession: Option<Cow<'static, str>>,
        resolved_name: Option<Cow<'static, str>>,
    },
    Formula {
        formula: String,
        mass: f64,
    },
    Glycan {
        composition: String,
    },
    Info {
        text: String,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Modification {
    pub kind: ModKind,
    pub mono_mass: Option<f64>,
    pub localization: Option<LocalizationTag>,
}

impl Modification {
    pub fn phospho() -> Self {
        Self {
            kind: ModKind::Cv {
                cv: CvNamespace::Unimod,
                accession: Cow::Borrowed("UNIMOD:21"),
                name: Some(Cow::Borrowed("Phospho")),
            },
            mono_mass: Some(PHOSPHO_MASS),
            localization: None,
        }
    }

    pub fn phospho_decoy() -> Self {
        Self {
            kind: ModKind::Cv {
                cv: CvNamespace::Unimod,
                accession: Cow::Borrowed("UNIMOD:99913"),
                name: Some(Cow::Borrowed("PhosphoDecoy")),
            },
            mono_mass: Some(PHOSPHO_MASS),
            localization: None,
        }
    }

    pub fn from_tag(tag: &str, origin: Option<char>) -> Result<Self, ChemistryError> {
        parse::parse_mod_tag(tag, origin)
    }

    pub fn is_info_only(&self) -> bool {
        matches!(self.kind, ModKind::Info { .. })
    }

    fn matches_unimod_or_name(&self, unimod: &str, expected_name: &str) -> bool {
        if self
            .unimod_accession()
            .is_some_and(|a| a.eq_ignore_ascii_case(unimod))
        {
            return true;
        }
        match &self.kind {
            ModKind::Cv { name, .. } => name
                .as_deref()
                .is_some_and(|n| n.eq_ignore_ascii_case(expected_name)),
            ModKind::Named { name, .. } => name.eq_ignore_ascii_case(expected_name),
            ModKind::MassDelta { resolved_name, .. } => resolved_name
                .as_deref()
                .is_some_and(|n| n.eq_ignore_ascii_case(expected_name)),
            ModKind::Formula { .. } | ModKind::Glycan { .. } | ModKind::Info { .. } => false,
        }
    }

    pub fn is_phospho(&self) -> bool {
        self.matches_unimod_or_name("UNIMOD:21", "Phospho")
    }

    pub fn is_phospho_decoy(&self) -> bool {
        self.matches_unimod_or_name("UNIMOD:99913", "PhosphoDecoy")
    }

    pub fn is_target_phospho(&self, include_decoys: bool) -> bool {
        self.is_phospho() || (include_decoys && self.is_phospho_decoy())
    }

    pub fn unimod_accession(&self) -> Option<&str> {
        match &self.kind {
            ModKind::Cv { cv, accession, .. } => match cv {
                CvNamespace::Unimod => Some(accession.as_ref()),
                CvNamespace::PsiMod => psi_mod_to_unimod(accession),
                _ => None,
            },
            ModKind::Named { accession, .. } => accession.as_deref(),
            ModKind::MassDelta {
                resolved_accession, ..
            } => resolved_accession.as_deref(),
            ModKind::Formula { .. } | ModKind::Glycan { .. } | ModKind::Info { .. } => None,
        }
    }

    pub fn accession(&self) -> Option<&str> {
        match &self.kind {
            ModKind::Cv { accession, .. } => Some(accession.as_ref()),
            ModKind::Named { accession, .. } => accession.as_deref(),
            ModKind::MassDelta {
                resolved_accession, ..
            } => resolved_accession.as_deref(),
            ModKind::Formula { .. } | ModKind::Glycan { .. } | ModKind::Info { .. } => None,
        }
    }

    pub fn canonical_name(&self) -> &str {
        match &self.kind {
            ModKind::Cv {
                name, accession, ..
            } => name.as_deref().unwrap_or(accession.as_ref()),
            ModKind::Named { name, .. } => name.as_ref(),
            ModKind::MassDelta {
                resolved_name, raw, ..
            } => resolved_name.as_deref().unwrap_or(raw.as_str()),
            ModKind::Formula { formula, .. } => formula.as_str(),
            ModKind::Glycan { composition } => composition.as_str(),
            ModKind::Info { text } => text.as_str(),
        }
    }

    pub fn matches_name(&self, name: &str) -> bool {
        match name {
            "Phospho" => self.is_phospho(),
            "PhosphoDecoy" => self.is_phospho_decoy(),
            _ => {
                self.canonical_name() == name
                    || self.accession() == Some(name)
                    || self.unimod_accession() == Some(name)
            }
        }
    }

    pub(crate) fn moddb_lookup_key(&self) -> Option<&str> {
        if let Some(u) = self.unimod_accession() {
            return Some(u);
        }
        match &self.kind {
            ModKind::Cv {
                name, accession, ..
            } => Some(name.as_deref().unwrap_or(accession.as_ref())),
            ModKind::Named { name, .. } => Some(name.as_ref()),
            ModKind::MassDelta { resolved_name, .. } => resolved_name.as_deref(),
            ModKind::Formula { .. } | ModKind::Glycan { .. } | ModKind::Info { .. } => None,
        }
    }

    pub fn mono_mass_for(&self, origin: Option<char>) -> Option<f64> {
        match &self.kind {
            ModKind::Info { .. } => Some(0.0),
            ModKind::Formula { mass, .. } => Some(*mass),
            ModKind::MassDelta {
                mass,
                resolved_accession,
                resolved_name,
                ..
            } => resolved_accession
                .as_deref()
                .or(resolved_name.as_deref())
                .and_then(|key| ModDb::global().lookup(key, origin))
                .map(|e| e.diff_mono)
                .or(Some(*mass)),
            ModKind::Glycan { .. } => self.mono_mass,
            ModKind::Cv { .. } | ModKind::Named { .. } => self
                .moddb_lookup_key()
                .and_then(|key| ModDb::global().lookup(key, origin))
                .map(|e| e.diff_mono)
                .or(self.mono_mass),
        }
    }

    pub fn neutral_losses(&self, origin: Option<char>) -> &'static [NeutralLoss] {
        self.moddb_lookup_key()
            .map_or(&[], |key| ModDb::global().neutral_losses(key, origin))
    }

    pub fn to_proforma_tag(&self) -> String {
        format::format_mod_proforma(self)
    }

    pub fn to_proforma_unimod_tag(&self) -> String {
        format::format_mod_proforma_unimod(self)
    }

    pub fn to_openms_tag(&self) -> String {
        format::format_mod_openms(self)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GlobalModTarget {
    Residues(Vec<u8>),
    NTerm(Option<u8>),
    CTerm(Option<u8>),
    Isotope(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct GlobalMod {
    pub modification: Option<Modification>,
    pub target: GlobalModTarget,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Peptidoform {
    pub residues: Vec<u8>,
    pub nterm_mods: Vec<Modification>,
    pub cterm_mods: Vec<Modification>,
    pub residue_mods: Vec<Vec<Modification>>,
    pub unlocalized_mods: Vec<Modification>,
    pub labile_mods: Vec<Modification>,
    pub global_mods: Vec<GlobalMod>,
    pub charge: Option<i32>,
}

pub type PeptideSequence = Peptidoform;

impl Peptidoform {
    pub fn parse(input: &str) -> Result<Self, ChemistryError> {
        parse::parse_any(input)
    }

    pub fn from_proforma(input: &str) -> Result<Self, ChemistryError> {
        parse::parse_proforma(input)
    }

    pub fn from_openms(input: &str) -> Result<Self, ChemistryError> {
        parse::parse_openms(input)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.residues.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.residues.is_empty()
    }

    pub fn unmodified_string(&self) -> String {
        String::from_utf8(self.residues.clone()).unwrap_or_default()
    }

    pub fn to_proforma(&self) -> String {
        format::format_peptidoform_proforma(self, false)
    }

    pub fn to_proforma_unimod(&self) -> String {
        format::format_peptidoform_proforma(self, true)
    }

    pub fn to_proforma_with_scores(
        &self,
        site_scores_0based: &BTreeMap<usize, f64>,
        group_prefix: &str,
    ) -> String {
        format::format_peptidoform_with_scores(self, site_scores_0based, group_prefix)
    }

    pub fn to_openms_string(&self) -> String {
        format::format_peptidoform_openms(self)
    }

    pub fn add_residue_mod(&mut self, idx: usize, modification: Modification) {
        if let Some(slot) = self.residue_mods.get_mut(idx) {
            slot.push(modification);
        }
    }

    pub fn has_non_info_mod_at(&self, idx: usize) -> bool {
        self.residue_mods
            .get(idx)
            .is_some_and(|v| v.iter().any(|m| !m.is_info_only()))
            || self
                .residues
                .get(idx)
                .is_some_and(|&aa| self.global_mods_for_residue(aa).any(|m| !m.is_info_only()))
    }

    pub fn global_mods_for_residue(&self, aa: u8) -> impl Iterator<Item = &Modification> {
        let upper = aa.to_ascii_uppercase();
        self.global_mods
            .iter()
            .filter_map(move |g| match &g.target {
                GlobalModTarget::Residues(list) if list.contains(&upper) => g.modification.as_ref(),
                _ => None,
            })
    }

    pub fn global_nterm_mods(&self) -> impl Iterator<Item = &Modification> {
        let first = self.residues.first().map(|b| b.to_ascii_uppercase());
        self.global_mods
            .iter()
            .filter_map(move |g| match &g.target {
                GlobalModTarget::NTerm(None) => g.modification.as_ref(),
                GlobalModTarget::NTerm(Some(aa)) if first == Some(*aa) => g.modification.as_ref(),
                _ => None,
            })
    }

    pub fn global_cterm_mods(&self) -> impl Iterator<Item = &Modification> {
        let last = self.residues.last().map(|b| b.to_ascii_uppercase());
        self.global_mods
            .iter()
            .filter_map(move |g| match &g.target {
                GlobalModTarget::CTerm(None) => g.modification.as_ref(),
                GlobalModTarget::CTerm(Some(aa)) if last == Some(*aa) => g.modification.as_ref(),
                _ => None,
            })
    }

    fn check_mod_slots(&self) -> Result<(), ChemistryError> {
        if self.residue_mods.len() != self.residues.len() {
            return Err(ChemistryError::InvalidSyntax(format!(
                "residue_mods length ({}) does not match residues length ({})",
                self.residue_mods.len(),
                self.residues.len()
            )));
        }
        Ok(())
    }

    pub fn mono_weight_full(&self, charge: i32) -> Result<f64, ChemistryError> {
        self.check_mod_slots()?;
        let mut mass = WATER_MASS + (charge as f64) * PROTON_MASS;
        for m in self
            .nterm_mods
            .iter()
            .chain(self.global_nterm_mods())
            .chain(self.cterm_mods.iter())
            .chain(self.global_cterm_mods())
            .chain(self.unlocalized_mods.iter())
            .chain(self.labile_mods.iter())
        {
            mass += m.mono_mass_for(None).ok_or_else(|| {
                ChemistryError::UnknownModification(m.canonical_name().to_string())
            })?;
        }
        for (idx, &aa) in self.residues.iter().enumerate() {
            mass += residue_internal_mass(aa).ok_or(ChemistryError::UnknownResidue(aa as char))?;
            for m in self.residue_mods[idx]
                .iter()
                .chain(self.global_mods_for_residue(aa))
            {
                mass += m.mono_mass_for(Some(aa as char)).ok_or_else(|| {
                    ChemistryError::UnknownModification(m.canonical_name().to_string())
                })?;
            }
        }
        Ok(mass)
    }

    pub fn precursor_mz(&self, charge: i32) -> Result<f64, ChemistryError> {
        if charge <= 0 {
            return Err(ChemistryError::InvalidSyntax(format!(
                "invalid charge {charge}"
            )));
        }
        Ok(self.mono_weight_full(charge)? / (charge as f64))
    }

    pub fn validate_modifications(&self) -> Result<(), ChemistryError> {
        self.check_mod_slots()?;
        let check = |m: &Modification, origin: Option<char>| -> Result<(), ChemistryError> {
            if m.mono_mass_for(origin).is_none() {
                return Err(ChemistryError::UnknownModification(
                    m.canonical_name().to_string(),
                ));
            }
            Ok(())
        };
        for m in self
            .nterm_mods
            .iter()
            .chain(self.cterm_mods.iter())
            .chain(self.unlocalized_mods.iter())
            .chain(self.labile_mods.iter())
        {
            check(m, None)?;
        }
        for g in &self.global_mods {
            if let Some(ref m) = g.modification {
                let origin = match &g.target {
                    GlobalModTarget::Residues(r) if r.len() == 1 => Some(r[0] as char),
                    _ => None,
                };
                check(m, origin)?;
            }
        }
        for (i, mods) in self.residue_mods.iter().enumerate() {
            let origin = Some(self.residues[i] as char);
            for m in mods {
                check(m, origin)?;
            }
        }
        Ok(())
    }

    pub fn count_mod(&self, name: &str) -> usize {
        self.residue_mods
            .iter()
            .flat_map(|slot| slot.iter())
            .filter(|m| m.matches_name(name))
            .count()
    }

    pub fn count_phospho(&self) -> usize {
        self.count_mod("Phospho")
    }

    pub fn count_phospho_decoy(&self) -> usize {
        self.count_mod("PhosphoDecoy")
    }

    pub(crate) fn without_matching(&self, pred: impl Fn(&Modification) -> bool) -> Self {
        self.without_matching_at(|_, m| pred(m))
    }

    /// `self` without the residue modifications for which `pred(residue, modification)` holds.
    pub(crate) fn without_matching_at(&self, pred: impl Fn(u8, &Modification) -> bool) -> Self {
        let mut cloned = self.clone();
        let mut removed_groups: Vec<String> = Vec::new();
        for (&aa, slot) in cloned.residues.iter().zip(cloned.residue_mods.iter_mut()) {
            slot.retain(|m| {
                if pred(aa, m) {
                    if let Some(ref loc) = m.localization {
                        if !removed_groups.contains(&loc.group) {
                            removed_groups.push(loc.group.clone());
                        }
                    }
                    false
                } else {
                    true
                }
            });
        }
        if !removed_groups.is_empty() {
            for slot in &mut cloned.residue_mods {
                slot.retain(|m| {
                    !(matches!(&m.kind, ModKind::Info { text } if text.starts_with('#'))
                        && m.localization
                            .as_ref()
                            .is_some_and(|loc| removed_groups.contains(&loc.group)))
                });
            }
        }
        cloned
    }

    pub fn without_mods(&self, names: &[&str]) -> Self {
        self.without_matching(|m| names.iter().any(|&target| m.matches_name(target)))
    }

    pub fn without_target_phospho(&self, include_decoys: bool) -> Self {
        self.without_matching(|m| m.is_target_phospho(include_decoys))
    }

    pub fn without_terminal_mods(&self) -> Self {
        let mut cloned = self.clone();
        cloned.nterm_mods.clear();
        cloned.cterm_mods.clear();
        cloned
    }

    pub fn to_idparquet_modifications(
        &self,
        site_scores: Option<&HashMap<usize, f64>>,
    ) -> Vec<ModificationEntry> {
        let db = ModDb::global();
        let mut entries = Vec::new();
        let mod_key = |m: &Modification| -> Option<(String, String)> {
            if m.is_info_only() {
                return None;
            }
            if let Some(acc) = m.unimod_accession() {
                let name = acc
                    .strip_prefix("UNIMOD:")
                    .and_then(|n| n.parse::<u32>().ok())
                    .and_then(|u| db.unimod_to_openms_name(u))
                    .unwrap_or_else(|| m.canonical_name())
                    .to_string();
                return Some((acc.to_string(), name));
            }
            if let Some(acc) = m.accession() {
                return Some((acc.to_string(), m.canonical_name().to_string()));
            }
            match &m.kind {
                ModKind::MassDelta { raw, .. } => Some((raw.clone(), raw.clone())),
                ModKind::Formula { formula, .. } => {
                    let tag = format!("Formula:{formula}");
                    Some((tag.clone(), tag))
                }
                ModKind::Glycan { composition } => {
                    let tag = format!("Glycan:{composition}");
                    Some((tag.clone(), tag))
                }
                ModKind::Named { name, .. } => Some((String::new(), name.to_string())),
                ModKind::Cv { .. } | ModKind::Info { .. } => None,
            }
        };

        for m in self.nterm_mods.iter().chain(self.global_nterm_mods()) {
            if let Some((accession, name)) = mod_key(m) {
                entries.push(ModificationEntry {
                    name,
                    accession,
                    positions: vec![ModPosition {
                        position: "N-term.0".to_string(),
                        scores: None,
                    }],
                });
            }
        }

        let mut order: Vec<(String, String)> = Vec::new();
        let mut grouped: HashMap<(String, String), Vec<ModPosition>> = HashMap::new();
        let mut push_pos = |key: (String, String), position: String, scores: Option<f64>| {
            if !grouped.contains_key(&key) {
                order.push(key.clone());
            }
            grouped
                .entry(key)
                .or_default()
                .push(ModPosition { position, scores });
        };

        for (idx, slot) in self
            .residue_mods
            .iter()
            .take(self.residues.len())
            .enumerate()
        {
            let aa = self.residues[idx];
            let pos1 = idx + 1;
            let score = site_scores.and_then(|map| map.get(&pos1).copied());
            for m in slot.iter().chain(self.global_mods_for_residue(aa)) {
                if let Some(key) = mod_key(m) {
                    push_pos(key, format!("{}.{pos1}", aa as char), score);
                }
            }
        }
        let pos_cterm = self.residues.len() + 1;
        for m in self.cterm_mods.iter().chain(self.global_cterm_mods()) {
            if let Some(key) = mod_key(m) {
                push_pos(key, format!("C-term.{pos_cterm}"), None);
            }
        }
        for m in &self.unlocalized_mods {
            if let Some(key) = mod_key(m) {
                push_pos(key, "Unknown.0".to_string(), None);
            }
        }
        for key in order {
            let positions = grouped.remove(&key).unwrap_or_default();
            entries.push(ModificationEntry {
                name: key.1,
                accession: key.0,
                positions,
            });
        }
        entries
    }
}
