//! The modification LucXor localizes [cite:fermin2013_luciphor]: target and decoy residues,
//! mass shifts, and the neutral losses added to fragments that contain a target residue.
//!
//! [`LucXorTarget::phospho`] reproduces the phosphorylation setup of LuciPHOr2
//! [cite:fermin2015_luciphor2] from a [`LucXorConfig`]; [`LucXorTarget::from_rule`] builds a
//! target from a row of the PTM table (`ptm.rs`).

use std::collections::HashSet;

use crate::chemistry::{Modification, PeptideSequence, PHOSPHO_MASS};
use crate::lucxor::config::LucXorConfig;
use crate::ptm::PtmRule;

pub use crate::ptm::DecoyPolicy;

#[derive(Debug, Clone, Copy)]
enum TargetKind {
    Phospho,
    Rule(&'static PtmRule),
}

/// A modification class localized by LucXor.
///
/// `neutral_losses` and `decoy_neutral_losses` are signed mass offsets (Da, negative for a loss)
/// added to b/y fragments that contain a target residue, in real and decoy permutations.
#[derive(Debug, Clone)]
pub struct LucXorTarget {
    pub name: String,
    pub decoy_name: String,
    pub mass: f64,
    pub decoy_mass: f64,
    pub target_residues: HashSet<u8>,
    pub decoy: DecoyPolicy,
    pub neutral_losses: Vec<f64>,
    pub decoy_neutral_losses: Vec<f64>,
    kind: TargetKind,
}

impl LucXorTarget {
    /// Phosphorylation with the target residues, decoy mass and neutral losses of `config`;
    /// every residue that is not a target residue is a decoy site. Decoy permutations get the
    /// same neutral losses as real ones.
    pub fn phospho(config: &LucXorConfig) -> Self {
        let neutral_losses = config.parsed_neutral_loss_masses();
        Self {
            name: "Phospho".to_string(),
            decoy_name: "PhosphoDecoy".to_string(),
            mass: PHOSPHO_MASS,
            decoy_mass: config.decoy_mass,
            target_residues: config.target_amino_acids(),
            decoy: DecoyPolicy::NonTarget,
            decoy_neutral_losses: neutral_losses.clone(),
            neutral_losses,
            kind: TargetKind::Phospho,
        }
    }

    /// The modification of a PTM-table row. The neutral losses of its sites are added only when
    /// the modification is labile under `activation`; otherwise the target has no neutral losses.
    /// `onsite localize` refuses classes that are labile under the given activation, so the
    /// targets it scores never carry neutral losses (phospho included: the H3PO4 loss of
    /// [`Self::phospho`] is not applied to the PTM-table phospho class).
    pub fn from_rule(rule: &'static PtmRule, activation: &str) -> Self {
        let labile = rule.is_labile_under(activation);
        let mut neutral_losses: Vec<f64> = Vec::new();
        let mut seen: Vec<&str> = Vec::new();
        if labile {
            for loss in rule.sites.iter().flat_map(|s| s.losses.iter()) {
                if !seen.contains(&loss.formula.as_str()) {
                    seen.push(loss.formula.as_str());
                    neutral_losses.push(-loss.mass);
                }
            }
        }
        let decoy_neutral_losses = match rule.sites.first() {
            Some(site) if labile => site.losses.iter().map(|l| -l.mass).collect(),
            _ => Vec::new(),
        };
        Self {
            name: rule.name.clone(),
            decoy_name: rule.decoy_name(),
            mass: rule.mass(),
            decoy_mass: rule.mass(),
            target_residues: rule.sites.iter().map(|s| s.residue).collect(),
            decoy: rule.decoy.clone(),
            neutral_losses,
            decoy_neutral_losses,
            kind: TargetKind::Rule(rule),
        }
    }

    /// True when `m` is this modification or its decoy form.
    pub fn matches(&self, m: &Modification) -> bool {
        match self.kind {
            TargetKind::Phospho => m.is_target_phospho(true),
            TargetKind::Rule(rule) => {
                rule.matches(m)
                    || (!m.is_info_only()
                        && m.canonical_name().eq_ignore_ascii_case(&self.decoy_name))
            }
        }
    }

    /// Number of residue modifications of this class in `seq`. The phospho target counts the
    /// target and decoy forms on any residue; a PTM-table target counts only the modifications
    /// on its target residues, as [`crate::localize::count_target_events`] does.
    pub fn count_events(&self, seq: &PeptideSequence) -> usize {
        seq.residues
            .iter()
            .zip(seq.residue_mods.iter())
            .map(|(&aa, slot)| slot.iter().filter(|m| self.is_movable(aa, m)).count())
            .sum()
    }

    /// `seq` with the modifications counted by [`Self::count_events`] removed; other
    /// modifications, including this class on a residue that is not a target, stay.
    pub fn without_target(&self, seq: &PeptideSequence) -> PeptideSequence {
        seq.without_matching_at(|aa, m| self.is_movable(aa, m))
    }

    fn is_movable(&self, aa: u8, m: &Modification) -> bool {
        self.matches(m)
            && match self.kind {
                TargetKind::Phospho => true,
                TargetKind::Rule(_) => self.is_target_residue(aa),
            }
    }

    pub fn is_target_residue(&self, aa: u8) -> bool {
        self.target_residues.contains(&aa.to_ascii_uppercase())
    }

    pub fn is_decoy_residue(&self, aa: u8) -> bool {
        let u = aa.to_ascii_uppercase();
        !self.target_residues.contains(&u)
            && match &self.decoy {
                DecoyPolicy::NonTarget => true,
                DecoyPolicy::Residues(list) => list.contains(&u),
            }
    }

    /// True for PTM-table targets: candidate sites exclude residues that carry another
    /// modification, and the b/y masses use the exact masses of the other modifications,
    /// terminal ones included. The phospho target places sites on every target residue and
    /// counts each other residue modification as one oxidation.
    pub(crate) fn uses_exact_other_mods(&self) -> bool {
        matches!(self.kind, TargetKind::Rule(_))
    }

    /// True for PTM-table targets: the y1 ion is scored with the other y ions. The phospho
    /// target omits it, as LuciPHOr2 does.
    pub(crate) fn scores_first_y_ion(&self) -> bool {
        matches!(self.kind, TargetKind::Rule(_))
    }

    /// True for PTM-table targets: PSMs with a single candidate placement do not enter the FLR
    /// estimate. The phospho target keeps them, as LuciPHOr2 does.
    pub(crate) fn flr_on_ambiguous_only(&self) -> bool {
        matches!(self.kind, TargetKind::Rule(_))
    }

    /// True for PTM-table targets: the decoy-to-real ratio of the FLR is scaled by the number of
    /// wrong real placements per decoy placement. The phospho target keeps the plain ratio, as
    /// LuciPHOr2 does.
    pub(crate) fn scales_decoy_ratio(&self) -> bool {
        matches!(self.kind, TargetKind::Rule(_))
    }

    /// The modification placed on residue `aa` of a localized peptidoform.
    pub(crate) fn site_modification(&self, aa: u8) -> Modification {
        match self.kind {
            TargetKind::Phospho => {
                if aa.eq_ignore_ascii_case(&b'A') {
                    Modification::phospho_decoy()
                } else {
                    Modification::phospho()
                }
            }
            TargetKind::Rule(rule) => rule.modification(),
        }
    }
}
