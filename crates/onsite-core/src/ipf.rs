//! Inference of peptidoforms (IPF): localization of a PSM's variable modifications by the
//! hierarchical Bayesian model of OpenSWATH/PyProphet IPF [cite:rosenberger2017_ipf].
//!
//! The hypotheses of one PSM are every placement of its movable modifications on the residues
//! each may occupy ([`Placements`]) plus "the PSM is wrong". The fragment ions that not every
//! placement has ([`site_ions`]), matched in one spectrum ([`psm_evidence`]) or over a DIA peak
//! group ([`peak_group_evidence`]), are evidence whose PEP is learned from the run
//! ([`IonPepModel`]). [`localize`] combines that evidence with the PSM's PEP and a search-score
//! prior ([`placement_prior`]); [`pool_peak_groups`] gives the scans of one DIA peak group one
//! call; [`model_fdr`] turns call PEPs into q-values as PyProphet does.
//!
//! The input is plain data ([`IpfPeptide`], [`IpfMod`], [`IpfMasses`]), so a search engine
//! passes its own residue, modification, proton and water masses and gets the same fragment
//! masses it searched with. andes calls this module for `--localize ipf`.

mod evidence;
mod groups;
mod ions;
mod model;
mod placements;
mod posterior;

pub use evidence::{
    peak_group_evidence, peak_tiers, psm_evidence, FormSet, IonMatch, IpfEvidence, Tier,
    MIN_PEAK_GROUP_SCANS, TIERS,
};
pub use groups::{pool_peak_groups, GroupCall, GroupMember};
pub use ions::{by_ions, site_ions, SiteIon};
pub use model::IonPepModel;
pub use placements::{modified_sites, same_form, Placements, MAX_PLACEMENTS};
pub use posterior::{
    evidence_posterior, localize, model_fdr, placement_prior, posterior, Evidence, Localization,
    Posterior, SEARCH_SCORE_WEIGHT,
};

/// A modification of the caller's table, referenced by its index from [`IpfResidue`].
#[derive(Debug, Clone, PartialEq)]
pub struct IpfMod {
    /// Monoisotopic mass shift in Da.
    pub mass_delta: f64,
    /// Neutral losses in Da that a fragment holding the modification may show (not generated
    /// for a fixed modification).
    pub neutral_losses: Vec<f64>,
    /// Whether the modification is fixed.
    pub fixed: bool,
    /// Whether IPF may move the modification to another residue: a variable modification that
    /// may sit anywhere in the peptide and is not tied to an annotated site.
    pub movable: bool,
}

/// One residue of an [`IpfPeptide`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IpfResidue {
    /// One-letter residue code.
    pub residue: u8,
    /// Residue mass in Da, without its modification.
    pub mass: f64,
    /// Index of the residue's modification in [`IpfMasses::modifications`].
    pub modification: Option<u32>,
}

/// A peptidoform: its residues in order, each with at most one modification.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct IpfPeptide {
    /// The residues, N- to C-terminus.
    pub residues: Vec<IpfResidue>,
}

/// The masses fragment ions are built from: the caller's modification table and the proton
/// and water masses.
#[derive(Debug, Clone, Copy)]
pub struct IpfMasses<'a> {
    /// The modifications that [`IpfResidue::modification`] indexes.
    pub modifications: &'a [IpfMod],
    /// Proton mass in Da.
    pub proton_da: f64,
    /// Water mass in Da.
    pub water_da: f64,
}

impl<'a> IpfMasses<'a> {
    /// `modifications` with onsite's proton and water masses ([`crate::chemistry`]).
    pub fn new(modifications: &'a [IpfMod]) -> Self {
        IpfMasses {
            modifications,
            proton_da: crate::chemistry::PROTON_MASS,
            water_da: crate::chemistry::WATER_MASS,
        }
    }

    fn modification(&self, k: u32) -> &'a IpfMod {
        &self.modifications[k as usize]
    }

    fn movable(&self, k: Option<u32>) -> bool {
        k.is_some_and(|k| self.modification(k).movable)
    }

    fn mass_delta(&self, k: Option<u32>) -> f64 {
        k.map_or(0.0, |k| self.modification(k).mass_delta)
    }
}
