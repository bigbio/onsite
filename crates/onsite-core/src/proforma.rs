//! PSI ProForma 2.0-native internal representation for modified peptides (`Peptidoform`)
//! [cite:leduc2022_proforma].
//!
//! Replaces OpenMS-string-backed sequence storage with typed controlled-vocabulary,
//! mass-delta, chemical-formula, glycan, and informational modifications, supporting
//! multiple modifications per site, unlocalized (`[Mod]?`), labile (`{Mod}`), global
//! (`<[Mod]@C>` / `<15N>`), localization tags (`#group(score)`), and charge suffixes (`/2`).

mod format;
mod parse;

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};

use crate::chemistry::{
    psi_mod_to_unimod, residue_internal_mass, ChemistryError, ModDb, NeutralLoss, PHOSPHO_MASS,
    PROTON_MASS, WATER_MASS,
};
use crate::psm::{ModPosition, ModificationEntry};

/// Controlled vocabulary namespaces defined by PSI ProForma 2.0 [cite:leduc2022_proforma].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CvNamespace {
    Unimod,
    PsiMod,
    Resid,
    XlMod,
    Gno,
}

impl CvNamespace {
    /// Canonical uppercase CV prefix as written in ProForma 2.0 accessions.
    pub const fn prefix(self) -> &'static str {
        match self {
            Self::Unimod => "UNIMOD",
            Self::PsiMod => "MOD",
            Self::Resid => "RESID",
            Self::XlMod => "XLMOD",
            Self::Gno => "GNO",
        }
    }

    /// Parse a full or single-letter ProForma 2.0 CV prefix (case-insensitive).
    pub fn from_prefix(raw: &str) -> Option<Self> {
        if raw.eq_ignore_ascii_case("UNIMOD") || raw.eq_ignore_ascii_case("U") {
            Some(Self::Unimod)
        } else if raw.eq_ignore_ascii_case("MOD") || raw.eq_ignore_ascii_case("M") {
            Some(Self::PsiMod)
        } else if raw.eq_ignore_ascii_case("RESID") || raw.eq_ignore_ascii_case("R") {
            Some(Self::Resid)
        } else if raw.eq_ignore_ascii_case("XLMOD") || raw.eq_ignore_ascii_case("X") {
            Some(Self::XlMod)
        } else if raw.eq_ignore_ascii_case("GNO") || raw.eq_ignore_ascii_case("G") {
            Some(Self::Gno)
        } else {
            None
        }
    }
}

/// Optional ProForma 2.0 localization ambiguity group and confidence score (e.g. `#g1(0.95)`).
#[derive(Debug, Clone, PartialEq)]
pub struct LocalizationTag {
    pub group: String,
    pub score: Option<f64>,
}

/// Typed modification payload following PSI ProForma 2.0 [cite:leduc2022_proforma].
#[derive(Debug, Clone, PartialEq)]
pub enum ModKind {
    /// Controlled-vocabulary accession (`UNIMOD:21`, `MOD:00046`, `RESID:...`, `XLMOD:...`, `GNO:...`).
    Cv {
        cv: CvNamespace,
        accession: Cow<'static, str>,
        name: Option<Cow<'static, str>>,
    },
    /// Named modification without an explicit CV prefix (`[Phospho]`, `[Oxidation]`, or OpenMS `(Acetyl)`).
    Named {
        name: Cow<'static, str>,
        accession: Option<Cow<'static, str>>,
    },
    /// Numeric monoisotopic mass delta (`[+79.966331]`, `[-17.0265]`, `[Obs:+79.97]`, or OpenMS absolute residue mass).
    MassDelta {
        mass: f64,
        raw: String,
        resolved_accession: Option<Cow<'static, str>>,
        resolved_name: Option<Cow<'static, str>>,
    },
    /// Chemical formula modification (`[Formula:H3PO4]`, `[Formula:C2H2O]`).
    Formula { formula: String, mass: f64 },
    /// Glycan composition modification (`[Glycan:HexNAc2Hex3]`).
    Glycan { composition: String },
    /// Zero-mass informational tag (`[INFO:...]`) or standalone localization anchor (`[#g1(0.05)]`).
    Info { text: String },
}

/// One modification instance attached to a residue, terminus, or sequence-level slot.
#[derive(Debug, Clone, PartialEq)]
pub struct Modification {
    pub kind: ModKind,
    pub mono_mass: Option<f64>,
    pub localization: Option<LocalizationTag>,
}

impl Modification {
    /// Zero-allocation canonical phosphorylation modification (`UNIMOD:21` / `Phospho`).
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

    /// Zero-allocation decoy phosphorylation modification (`UNIMOD:99913` / `PhosphoDecoy`).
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

    /// Parse a single modification tag (without outer `[` / `]` or `(` / `)`).
    pub fn from_tag(tag: &str, origin: Option<char>) -> Result<Self, ChemistryError> {
        parse::parse_mod_tag(tag, origin)
    }

    /// True if this modification is informational only (zero mass shift, does not occupy a PTM site).
    pub fn is_info_only(&self) -> bool {
        matches!(self.kind, ModKind::Info { .. })
    }

    /// True if this modification represents phosphorylation (`UNIMOD:21`, PSI-MOD phospho, or `"Phospho"`).
    pub fn is_phospho(&self) -> bool {
        match &self.kind {
            ModKind::Cv {
                cv,
                accession,
                name,
            } => {
                if *cv == CvNamespace::Unimod && accession.eq_ignore_ascii_case("UNIMOD:21") {
                    return true;
                }
                if *cv == CvNamespace::PsiMod && psi_mod_to_unimod(accession) == Some("UNIMOD:21") {
                    return true;
                }
                name.as_deref()
                    .is_some_and(|n| n.eq_ignore_ascii_case("Phospho"))
            }
            ModKind::Named { name, accession } => {
                accession
                    .as_deref()
                    .is_some_and(|a| a.eq_ignore_ascii_case("UNIMOD:21"))
                    || name.eq_ignore_ascii_case("Phospho")
            }
            ModKind::MassDelta {
                resolved_accession,
                resolved_name,
                ..
            } => {
                resolved_accession
                    .as_deref()
                    .is_some_and(|a| a.eq_ignore_ascii_case("UNIMOD:21"))
                    || resolved_name
                        .as_deref()
                        .is_some_and(|n| n.eq_ignore_ascii_case("Phospho"))
            }
            ModKind::Formula { .. } | ModKind::Glycan { .. } | ModKind::Info { .. } => false,
        }
    }

    /// True if this modification represents decoy phosphorylation (`UNIMOD:99913` / `"PhosphoDecoy"`).
    pub fn is_phospho_decoy(&self) -> bool {
        match &self.kind {
            ModKind::Cv {
                cv,
                accession,
                name,
            } => {
                (*cv == CvNamespace::Unimod && accession.eq_ignore_ascii_case("UNIMOD:99913"))
                    || name
                        .as_deref()
                        .is_some_and(|n| n.eq_ignore_ascii_case("PhosphoDecoy"))
            }
            ModKind::Named { name, accession } => {
                accession
                    .as_deref()
                    .is_some_and(|a| a.eq_ignore_ascii_case("UNIMOD:99913"))
                    || name.eq_ignore_ascii_case("PhosphoDecoy")
            }
            ModKind::MassDelta {
                resolved_accession,
                resolved_name,
                ..
            } => {
                resolved_accession
                    .as_deref()
                    .is_some_and(|a| a.eq_ignore_ascii_case("UNIMOD:99913"))
                    || resolved_name
                        .as_deref()
                        .is_some_and(|n| n.eq_ignore_ascii_case("PhosphoDecoy"))
            }
            ModKind::Formula { .. } | ModKind::Glycan { .. } | ModKind::Info { .. } => false,
        }
    }

    /// True if this modification is a localizable phosphorylation (optionally including `PhosphoDecoy`).
    pub fn is_target_phospho(&self, include_decoys: bool) -> bool {
        self.is_phospho() || (include_decoys && self.is_phospho_decoy())
    }

    /// Return the resolved UniMod accession (`UNIMOD:N`) if known (including PSI-MOD equivalence).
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

    /// Return the primary CV accession (e.g. `UNIMOD:21`, `MOD:00046`, `RESID:...`) if present.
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

    /// Canonical OpenMS/UniMod short name when resolved, or a stable display label otherwise.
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

    /// True if this modification matches a logical modification name or accession.
    pub fn matches_name(&self, name: &str) -> bool {
        if name == "Phospho" {
            return self.is_phospho();
        }
        if name == "PhosphoDecoy" {
            return self.is_phospho_decoy();
        }
        if self.canonical_name() == name {
            return true;
        }
        if self.accession() == Some(name) || self.unimod_accession() == Some(name) {
            return true;
        }
        false
    }

    /// Lookup key for `ModDb` queries (prefers UniMod accession when available).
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

    /// Resolve monoisotopic mass delta in Da for this modification on an optional origin residue.
    pub fn mono_mass_for(&self, origin: Option<char>) -> Option<f64> {
        match &self.kind {
            ModKind::Info { .. } => Some(0.0),
            ModKind::Formula { mass, .. } => Some(*mass),
            ModKind::MassDelta {
                mass,
                resolved_accession,
                resolved_name,
                ..
            } => {
                if let Some(key) = resolved_accession.as_deref().or(resolved_name.as_deref()) {
                    if let Some(entry) = ModDb::global().lookup(key, origin) {
                        return Some(entry.diff_mono);
                    }
                }
                Some(*mass)
            }
            ModKind::Glycan { .. } => self.mono_mass,
            ModKind::Cv { .. } | ModKind::Named { .. } => {
                if let Some(key) = self.moddb_lookup_key() {
                    if let Some(entry) = ModDb::global().lookup(key, origin) {
                        return Some(entry.diff_mono);
                    }
                }
                self.mono_mass
            }
        }
    }

    /// Neutral losses for this modification on an optional origin residue.
    pub fn neutral_losses(&self, origin: Option<char>) -> &'static [NeutralLoss] {
        if let Some(key) = self.moddb_lookup_key() {
            ModDb::global().neutral_losses(key, origin)
        } else {
            &[]
        }
    }

    /// Format as a ProForma 2.0 tag body (without surrounding `[` and `]`).
    pub fn to_proforma_tag(&self) -> String {
        format::format_mod_proforma(self)
    }

    /// Format as a canonical QPX/idParquet ProForma UNIMOD tag body (preferring `UNIMOD:N`).
    pub fn to_proforma_unimod_tag(&self) -> String {
        format::format_mod_proforma_unimod(self)
    }

    /// Format as an OpenMS modification label (without surrounding `(` and `)`).
    pub fn to_openms_tag(&self) -> String {
        format::format_mod_openms(self)
    }
}

/// Target specification for ProForma 2.0 global/fixed modifications (`<[Mod]@C,M>` or `<15N>`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GlobalModTarget {
    /// Applies to any residue matching one of the uppercase IUPAC letters (e.g. `@C`, `@M,W`).
    Residues(Vec<u8>),
    /// Applies to the N-terminus, optionally restricted to a starting residue (`@N-term` or `@N-term:Q`).
    NTerm(Option<u8>),
    /// Applies to the C-terminus, optionally restricted to a trailing residue (`@C-term` or `@C-term:K`).
    CTerm(Option<u8>),
    /// Whole-peptide isotope label (e.g. `<15N>`, `<13C>`, `<D>`).
    Isotope(String),
}

/// One ProForma 2.0 global/fixed modification rule or isotope label.
#[derive(Debug, Clone, PartialEq)]
pub struct GlobalMod {
    pub modification: Option<Modification>,
    pub target: GlobalModTarget,
}

/// ProForma 2.0-native internal representation of a modified peptide sequence
/// [cite:leduc2022_proforma].
#[derive(Debug, Clone, PartialEq)]
pub struct Peptidoform {
    /// Uppercase IUPAC amino acid residues (`A`..`Z`).
    pub residues: Vec<u8>,
    /// N-terminal modifications (`[Mod1][Mod2]-SEQ`).
    pub nterm_mods: Vec<Modification>,
    /// C-terminal modifications (`SEQ-[Mod1][Mod2]`).
    pub cterm_mods: Vec<Modification>,
    /// Per-residue modifications (`residue_mods.len() == residues.len()`), allowing multiple mods per site.
    pub residue_mods: Vec<Vec<Modification>>,
    /// Unlocalized modifications of unknown position (`[Mod]?SEQ`, maps 1:1 to `idParquet` `Unknown.0`).
    pub unlocalized_mods: Vec<Modification>,
    /// Labile modifications dissociating before backbone fragmentation (`{Mod}SEQ`).
    pub labile_mods: Vec<Modification>,
    /// Global/fixed modifications (`<[Mod]@C>SEQ`) and isotope labels (`<15N>SEQ`).
    pub global_mods: Vec<GlobalMod>,
    /// Optional precursor charge suffix (`SEQ/2` or `SEQ/+2`).
    pub charge: Option<i32>,
}

/// Backwards-compatible alias pointing to the ProForma-native [`Peptidoform`].
pub type PeptideSequence = Peptidoform;

impl Peptidoform {
    /// Parse either ProForma 2.0 (`[UNIMOD:21]`, `{Glycan:...}`, `<[Mod]@C>`, `[Mod]?`, `/2`)
    /// or OpenMS (`(Acetyl)ESKS(Phospho)SPRPTAEK`) peptide notation.
    pub fn parse(input: &str) -> Result<Self, ChemistryError> {
        parse::parse_any(input)
    }

    /// Parse a PSI ProForma 2.0 peptidoform directly without rewriting through OpenMS syntax.
    pub fn from_proforma(input: &str) -> Result<Self, ChemistryError> {
        parse::parse_proforma(input)
    }

    /// Parse an OpenMS sequence string (e.g. `(Acetyl)ESKS(Phospho)SPRPTAEK`, `.(Acetyl)PEPTIDE.(Amidated)`).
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

    /// Unmodified amino acid sequence string.
    pub fn unmodified_string(&self) -> String {
        String::from_utf8(self.residues.clone()).unwrap_or_default()
    }

    /// Format as faithful PSI ProForma 2.0 notation.
    pub fn to_proforma(&self) -> String {
        format::format_peptidoform_proforma(self, false)
    }

    /// Format as canonical ProForma UNIMOD notation (`[UNIMOD:1]-ESKS[UNIMOD:21]SPRPTAEK`)
    /// for QPX/`idParquet` interoperability while preserving unlocalized/labile/global/non-UniMod tags.
    pub fn to_proforma_unimod(&self) -> String {
        format::format_peptidoform_proforma(self, true)
    }

    /// Format as ProForma 2.0 with `#group(score)` localization annotations on scored sites.
    pub fn to_proforma_with_scores(
        &self,
        site_scores_0based: &BTreeMap<usize, f64>,
        group_prefix: &str,
    ) -> String {
        format::format_peptidoform_with_scores(self, site_scores_0based, group_prefix)
    }

    /// Format as OpenMS `AASequence.toString()` (e.g. `(Acetyl)ESKS(Phospho)SPRPTAEK`).
    pub fn to_openms_string(&self) -> String {
        format::format_peptidoform_openms(self)
    }

    /// Append a modification to residue `idx` (0-based).
    pub fn add_residue_mod(&mut self, idx: usize, modification: Modification) {
        if let Some(slot) = self.residue_mods.get_mut(idx) {
            slot.push(modification);
        }
    }

    /// True if residue `idx` carries at least one non-informational modification
    /// (including matching global/fixed modifications).
    pub fn has_non_info_mod_at(&self, idx: usize) -> bool {
        if self
            .residue_mods
            .get(idx)
            .is_some_and(|v| v.iter().any(|m| !m.is_info_only()))
        {
            return true;
        }
        let Some(&aa) = self.residues.get(idx) else {
            return false;
        };
        self.global_mods_for_residue(aa).any(|m| !m.is_info_only())
    }

    /// Iterate over global/fixed modifications targeting residue `aa`.
    pub fn global_mods_for_residue(&self, aa: u8) -> impl Iterator<Item = &Modification> {
        let upper = aa.to_ascii_uppercase();
        self.global_mods
            .iter()
            .filter_map(move |g| match &g.target {
                GlobalModTarget::Residues(list) if list.contains(&upper) => g.modification.as_ref(),
                _ => None,
            })
    }

    /// Iterate over global/fixed modifications targeting the N-terminus.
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

    /// Iterate over global/fixed modifications targeting the C-terminus.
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

    /// Monoisotopic full neutral mass plus `charge` protons (matches OpenMS `getMonoWeight(Full, charge)`).
    ///
    /// Includes all residue, terminal, global/fixed, unlocalized, and labile modifications.
    pub fn mono_weight_full(&self, charge: i32) -> Result<f64, ChemistryError> {
        if self.residue_mods.len() != self.residues.len() {
            return Err(ChemistryError::InvalidSyntax(format!(
                "residue_mods length ({}) does not match residues length ({})",
                self.residue_mods.len(),
                self.residues.len()
            )));
        }
        let mut mass = WATER_MASS + (charge as f64) * PROTON_MASS;
        for m in self.nterm_mods.iter().chain(self.global_nterm_mods()) {
            mass += m.mono_mass_for(None).ok_or_else(|| {
                ChemistryError::UnknownModification(m.canonical_name().to_string())
            })?;
        }
        for m in self.cterm_mods.iter().chain(self.global_cterm_mods()) {
            mass += m.mono_mass_for(None).ok_or_else(|| {
                ChemistryError::UnknownModification(m.canonical_name().to_string())
            })?;
        }
        for m in self.unlocalized_mods.iter().chain(self.labile_mods.iter()) {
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

    /// Precursor m/z at the specified positive `charge` state.
    pub fn precursor_mz(&self, charge: i32) -> Result<f64, ChemistryError> {
        if charge <= 0 {
            return Err(ChemistryError::InvalidSyntax(format!(
                "invalid charge {charge}"
            )));
        }
        Ok(self.mono_weight_full(charge)? / (charge as f64))
    }

    /// Validate that every modification on this peptidoform resolves to a finite monoisotopic mass.
    pub fn validate_modifications(&self) -> Result<(), ChemistryError> {
        if self.residue_mods.len() != self.residues.len() {
            return Err(ChemistryError::InvalidSyntax(format!(
                "residue_mods length ({}) does not match residues length ({})",
                self.residue_mods.len(),
                self.residues.len()
            )));
        }
        for m in self
            .nterm_mods
            .iter()
            .chain(self.cterm_mods.iter())
            .chain(self.unlocalized_mods.iter())
            .chain(self.labile_mods.iter())
        {
            if m.mono_mass_for(None).is_none() {
                return Err(ChemistryError::UnknownModification(
                    m.canonical_name().to_string(),
                ));
            }
        }
        for g in &self.global_mods {
            if let Some(ref m) = g.modification {
                let origin = match &g.target {
                    GlobalModTarget::Residues(r) if r.len() == 1 => Some(r[0] as char),
                    _ => None,
                };
                if m.mono_mass_for(origin).is_none() {
                    return Err(ChemistryError::UnknownModification(
                        m.canonical_name().to_string(),
                    ));
                }
            }
        }
        for (i, mods) in self.residue_mods.iter().enumerate() {
            let origin = Some(self.residues[i] as char);
            for m in mods {
                if m.mono_mass_for(origin).is_none() {
                    return Err(ChemistryError::UnknownModification(
                        m.canonical_name().to_string(),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Count occurrences of a modification across residue positions (e.g. `"Phospho"`, `"PhosphoDecoy"`).
    pub fn count_mod(&self, name: &str) -> usize {
        self.residue_mods
            .iter()
            .flat_map(|slot| slot.iter())
            .filter(|m| m.matches_name(name))
            .count()
    }

    /// Count phosphorylation events (`UNIMOD:21` / PSI-MOD phospho) across residue positions.
    pub fn count_phospho(&self) -> usize {
        self.residue_mods
            .iter()
            .flat_map(|slot| slot.iter())
            .filter(|m| m.is_phospho())
            .count()
    }

    /// Count decoy phosphorylation events (`UNIMOD:99913` / `PhosphoDecoy`) across residue positions.
    pub fn count_phospho_decoy(&self) -> usize {
        self.residue_mods
            .iter()
            .flat_map(|slot| slot.iter())
            .filter(|m| m.is_phospho_decoy())
            .count()
    }

    /// Return a copy with matching modifications removed from residue slots while preserving
    /// co-occurring modifications on the same residue as well as terminal/unlocalized/labile/global mods.
    /// Any ProForma `#group` localization anchor belonging to a removed modification is also dropped.
    pub fn without_mods(&self, names: &[&str]) -> Self {
        let mut cloned = self.clone();
        let mut removed_groups: Vec<String> = Vec::new();
        for slot in &mut cloned.residue_mods {
            slot.retain(|m| {
                let remove = names.iter().any(|&target| m.matches_name(target));
                if remove {
                    if let Some(ref loc) = m.localization {
                        if !removed_groups.contains(&loc.group) {
                            removed_groups.push(loc.group.clone());
                        }
                    }
                }
                !remove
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

    /// Return a copy with target phosphorylation removed from residue slots, also clearing any
    /// ProForma `#group` localization anchors associated with removed phosphorylation groups.
    pub fn without_target_phospho(&self, include_decoys: bool) -> Self {
        let mut cloned = self.clone();
        let mut removed_groups: Vec<String> = Vec::new();
        for slot in &mut cloned.residue_mods {
            slot.retain(|m| {
                let remove = m.is_target_phospho(include_decoys);
                if remove {
                    if let Some(ref loc) = m.localization {
                        if !removed_groups.contains(&loc.group) {
                            removed_groups.push(loc.group.clone());
                        }
                    }
                }
                !remove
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

    /// Return a copy with N-terminal and C-terminal modifications cleared.
    pub fn without_terminal_mods(&self) -> Self {
        let mut cloned = self.clone();
        cloned.nterm_mods.clear();
        cloned.cterm_mods.clear();
        cloned
    }

    /// Build the `modifications` nested column structure for `idParquet`, preserving
    /// UniMod/PSI-MOD/other CV accessions, chemical formulas, mass deltas, multi-mod sites,
    /// and unlocalized (`[Mod]?` -> `Unknown.0`) modifications.
    pub fn to_idparquet_modifications(
        &self,
        site_scores: Option<&HashMap<usize, f64>>,
    ) -> Vec<ModificationEntry> {
        let db = ModDb::global();
        let mut entries = Vec::new();

        let mod_key_and_name = |m: &Modification| -> Option<(String, String)> {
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
            if let Some((acc, name)) = mod_key_and_name(m) {
                entries.push(ModificationEntry {
                    name,
                    accession: acc,
                    positions: vec![ModPosition {
                        position: "N-term.0".to_string(),
                        scores: None,
                    }],
                });
            }
        }

        let mut order: Vec<(String, String)> = Vec::new();
        let mut grouped: HashMap<(String, String), Vec<ModPosition>> = HashMap::new();
        for (idx, slot) in self
            .residue_mods
            .iter()
            .take(self.residues.len())
            .enumerate()
        {
            let aa_byte = self.residues[idx];
            for m in slot.iter().chain(self.global_mods_for_residue(aa_byte)) {
                if let Some(key) = mod_key_and_name(m) {
                    if !grouped.contains_key(&key) {
                        order.push(key.clone());
                    }
                    let pos_1based = idx + 1;
                    let aa = aa_byte as char;
                    let score = site_scores.and_then(|map| map.get(&pos_1based).copied());
                    grouped.entry(key).or_default().push(ModPosition {
                        position: format!("{aa}.{pos_1based}"),
                        scores: score,
                    });
                }
            }
        }

        for m in self.cterm_mods.iter().chain(self.global_cterm_mods()) {
            if let Some(key) = mod_key_and_name(m) {
                if !grouped.contains_key(&key) {
                    order.push(key.clone());
                }
                let pos_cterm = self.residues.len() + 1;
                grouped.entry(key).or_default().push(ModPosition {
                    position: format!("C-term.{pos_cterm}"),
                    scores: None,
                });
            }
        }

        for m in &self.unlocalized_mods {
            if let Some(key) = mod_key_and_name(m) {
                if !grouped.contains_key(&key) {
                    order.push(key.clone());
                }
                grouped.entry(key).or_default().push(ModPosition {
                    position: "Unknown.0".to_string(),
                    scores: None,
                });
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
