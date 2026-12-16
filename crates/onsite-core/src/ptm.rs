//! Data-driven table of localizable modifications, keyed by Unimod accession.
//!
//! Each row of `data/ptms.tsv` names a Unimod modification, the residues it is localized on,
//! the decoy residues used for the decoy-amino-acid FLR [cite:ramsbottom2022_ptm_flr]
//! [cite:camacho2023_ptm_evidence], the activation types under which the modification is lost
//! before backbone cleavage, extra neutral losses, and diagnostic ions. Masses and neutral losses
//! of each site come from the embedded Unimod/OpenMS database (`ModDb`); extra losses and
//! diagnostic ions are elemental formulas whose masses are computed with `formula_mono_mass`.
//! Diagnostic ions recorded here: acetyl-lysine immonium ions [cite:trelle2008_acetyllysine],
//! HexNAc oxonium ions [cite:halim2014_oxonium]; the citrulline isocyanic acid loss
//! [cite:hao2009_citrulline] comes from the Unimod entry.

use std::borrow::Cow;
use std::sync::OnceLock;

use thiserror::Error;

use crate::chemistry::{
    formula_mono_mass, ModDb, ModEntry, NeutralLoss, PeptideSequence, PROTON_MASS,
};
use crate::proforma::{numeric_mass_tolerance, CvNamespace, ModKind, Modification};

/// The bundled PTM table (`data/ptms.tsv`), used when no `--ptm-table` is given.
const EMBEDDED_TABLE: &str = include_str!("../data/ptms.tsv");

/// Column names of the PTM table, in order.
pub const PTM_TABLE_COLUMNS: [&str; 6] = [
    "unimod",
    "residues",
    "decoy",
    "labile",
    "losses",
    "diagnostic",
];

/// Activation names accepted in the `labile` column (compared case-insensitively).
pub const ACTIVATIONS: [&str; 4] = ["HCD", "CID", "ETD", "EThcD"];

/// [`EMBEDDED_TABLE`] parsed once on first use; the error text is kept so every caller sees it.
static EMBEDDED: OnceLock<Result<PtmTable, String>> = OnceLock::new();

#[derive(Debug, Error)]
pub enum PtmTableError {
    #[error("PTM table line {line}: {msg}")]
    Invalid { line: usize, msg: String },
    #[error("embedded PTM table is invalid: {0}")]
    Embedded(String),
}

/// Mass shift and neutral losses a modification adds to one residue.
#[derive(Debug, Clone)]
pub struct SiteChemistry {
    pub residue: u8,
    pub mass: f64,
    pub losses: Vec<NeutralLoss>,
}

/// Residues that count as decoy sites of a modification.
///
/// The `decoy` column of the PTM table holds either residue letters (`A`, `AG`), parsed as
/// [`DecoyPolicy::Residues`], or `*`, parsed as [`DecoyPolicy::NonTarget`]: every residue that
/// is not a target residue is a decoy site, as in LucXor [cite:fermin2013_luciphor].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecoyPolicy {
    NonTarget,
    Residues(Vec<u8>),
}

/// One localizable modification: target residues, decoy residues, lability, diagnostic ions.
/// A decoy site carries the mass and losses of the first target residue.
#[derive(Debug, Clone)]
pub struct PtmRule {
    pub unimod: u32,
    pub accession: String,
    pub name: String,
    pub sites: Vec<SiteChemistry>,
    pub decoy: DecoyPolicy,
    pub labile_under: Vec<String>,
    pub diagnostic_formulas: Vec<String>,
    pub diagnostic_mz: Vec<f64>,
    /// Masses of the other rules of the table that share a target residue with this one. A mass
    /// delta that is as close to one of them as to this rule names neither (see [`Self::matches`]).
    pub neighbour_masses: Vec<f64>,
}

impl PtmRule {
    pub fn target_site(&self, aa: u8) -> Option<&SiteChemistry> {
        let u = aa.to_ascii_uppercase();
        self.sites.iter().find(|s| s.residue == u)
    }

    pub fn decoy_site(&self, aa: u8) -> Option<&SiteChemistry> {
        if self.is_decoy_residue(aa) {
            self.sites.first()
        } else {
            None
        }
    }

    pub fn is_target_residue(&self, aa: u8) -> bool {
        self.target_site(aa).is_some()
    }

    pub fn is_decoy_residue(&self, aa: u8) -> bool {
        let u = aa.to_ascii_uppercase();
        !self.is_target_residue(u)
            && match &self.decoy {
                DecoyPolicy::NonTarget => true,
                DecoyPolicy::Residues(list) => list.contains(&u),
            }
    }

    /// Mass shift of the modification on its first target residue (Da).
    pub fn mass(&self) -> f64 {
        self.sites.first().map_or(0.0, |s| s.mass)
    }

    pub fn is_labile_under(&self, activation: &str) -> bool {
        self.labile_under
            .iter()
            .any(|a| a.eq_ignore_ascii_case(activation))
    }

    pub fn decoy_name(&self) -> String {
        format!("{}Decoy", self.name)
    }

    /// The modification as a Unimod CV term, for building isoforms.
    pub fn modification(&self) -> Modification {
        Modification {
            kind: ModKind::Cv {
                cv: CvNamespace::Unimod,
                accession: Cow::Owned(self.accession.clone()),
                name: Some(Cow::Owned(self.name.clone())),
            },
            mono_mass: Some(self.mass()),
            localization: None,
        }
    }

    /// True when `m` is this modification: same Unimod accession or name, or, for a mass delta,
    /// the same mass within the precision the delta is written with. A mass delta resolves to the
    /// first Unimod entry of that mass, so `K[+72.021129]` names Carboxyethyl and still matches the
    /// lactyl rule (same composition). A mass delta that also lies within that precision of another
    /// rule on a shared residue matches neither rule: `K[+42.0]` could be acetyl or trimethyl.
    pub fn matches(&self, m: &Modification) -> bool {
        if m.is_info_only() {
            return false;
        }
        if let ModKind::MassDelta { mass, raw, .. } = &m.kind {
            let tol = numeric_mass_tolerance(raw);
            if (mass - self.mass()).abs() <= tol {
                return !self
                    .neighbour_masses
                    .iter()
                    .any(|other| (mass - other).abs() <= tol);
            }
        }
        if let Some(acc) = m.unimod_accession() {
            return acc.eq_ignore_ascii_case(&self.accession);
        }
        m.canonical_name().eq_ignore_ascii_case(&self.name)
    }
}

/// Parsed PTM table.
#[derive(Debug, Clone)]
pub struct PtmTable {
    rules: Vec<PtmRule>,
}

impl PtmTable {
    /// The table compiled into the library (`data/ptms.tsv`).
    pub fn embedded() -> Result<&'static PtmTable, PtmTableError> {
        EMBEDDED
            .get_or_init(|| PtmTable::parse(EMBEDDED_TABLE).map_err(|e| e.to_string()))
            .as_ref()
            .map_err(|e| PtmTableError::Embedded(e.clone()))
    }

    /// Keep a table for the whole process so that rules can be borrowed as `'static`.
    pub fn leak(self) -> &'static PtmTable {
        Box::leak(Box::new(self))
    }

    pub fn rules(&self) -> &[PtmRule] {
        &self.rules
    }

    pub fn get(&self, unimod: u32) -> Option<&PtmRule> {
        self.rules.iter().find(|r| r.unimod == unimod)
    }

    /// Parse a tab-separated table with the header [`PTM_TABLE_COLUMNS`].
    pub fn parse(text: &str) -> Result<Self, PtmTableError> {
        let mut lines = text
            .lines()
            .enumerate()
            .filter(|(_, l)| !l.trim().is_empty());
        let Some((_, header)) = lines.next() else {
            return Err(PtmTableError::Invalid {
                line: 1,
                msg: "empty table".to_string(),
            });
        };
        let cols: Vec<&str> = header.split('\t').map(str::trim).collect();
        if cols != PTM_TABLE_COLUMNS {
            return Err(PtmTableError::Invalid {
                line: 1,
                msg: format!("header must be {}", PTM_TABLE_COLUMNS.join("\\t")),
            });
        }
        let mut rules: Vec<PtmRule> = Vec::new();
        for (idx, line) in lines {
            let line_no = idx + 1;
            let rule =
                parse_row(line).map_err(|msg| PtmTableError::Invalid { line: line_no, msg })?;
            if rules.iter().any(|r| r.unimod == rule.unimod) {
                return Err(PtmTableError::Invalid {
                    line: line_no,
                    msg: format!("duplicate row for UNIMOD:{}", rule.unimod),
                });
            }
            rules.push(rule);
        }
        let neighbours: Vec<Vec<f64>> = rules
            .iter()
            .map(|r| {
                rules
                    .iter()
                    .filter(|o| {
                        o.unimod != r.unimod
                            && o.sites.iter().any(|s| r.is_target_residue(s.residue))
                    })
                    .map(PtmRule::mass)
                    .collect()
            })
            .collect();
        for (rule, masses) in rules.iter_mut().zip(neighbours) {
            rule.neighbour_masses = masses;
        }
        Ok(Self { rules })
    }
}

/// Parse `UNIMOD:21`, `unimod:21` or `21` into a Unimod number.
pub fn parse_unimod_accession(raw: &str) -> Option<u32> {
    let t = raw.trim();
    let num = t
        .strip_prefix("UNIMOD:")
        .or_else(|| t.strip_prefix("unimod:"))
        .or_else(|| t.strip_prefix("UniMod:"))
        .unwrap_or(t);
    num.parse::<u32>().ok()
}

fn split_list(field: &str) -> impl Iterator<Item = &str> {
    field.split(',').map(str::trim).filter(|s| !s.is_empty())
}

fn parse_residue(c: char) -> Result<u8, String> {
    if c.is_ascii_uppercase() && crate::chemistry::residue_internal_mass(c as u8).is_some() {
        Ok(c as u8)
    } else {
        Err(format!("'{c}' is not a standard residue"))
    }
}

/// The Unimod entry of `unimod` on the side chain of `residue` (not terminus-specific).
fn side_chain_entry(db: &ModDb, unimod: u32, residue: char) -> Option<&ModEntry> {
    db.entries()
        .iter()
        .find(|e| e.unimod_num == Some(unimod) && e.origin == residue && e.term_spec == 0)
}

fn parse_row(line: &str) -> Result<PtmRule, String> {
    let f: Vec<&str> = line.split('\t').map(str::trim).collect();
    if f.len() != PTM_TABLE_COLUMNS.len() {
        return Err(format!(
            "expected {} columns, found {}",
            PTM_TABLE_COLUMNS.len(),
            f.len()
        ));
    }
    let unimod: u32 = f[0]
        .parse()
        .map_err(|_| format!("unimod '{}' is not a number", f[0]))?;
    let accession = format!("UNIMOD:{unimod}");
    let db = ModDb::global();

    let mut extra: Vec<(u8, NeutralLoss)> = Vec::new();
    for item in split_list(f[4]) {
        let (res, formula) = item
            .split_once(':')
            .ok_or_else(|| format!("loss '{item}' must be RESIDUE:FORMULA"))?;
        let mass = formula_mono_mass(formula)
            .filter(|m| *m > 0.0)
            .ok_or_else(|| format!("loss formula '{formula}' is invalid"))?;
        let res_byte = match res {
            "*" => b'*',
            r if r.len() == 1 => parse_residue(r.chars().next().unwrap_or('?'))?,
            r => return Err(format!("loss residue '{r}' must be one letter or '*'")),
        };
        if res_byte != b'*' && !f[1].as_bytes().contains(&res_byte) {
            return Err(format!(
                "loss residue {res} is not a target residue ({})",
                f[1]
            ));
        }
        extra.push((
            res_byte,
            NeutralLoss {
                formula: formula.to_string(),
                mass,
            },
        ));
    }

    let mut sites: Vec<SiteChemistry> = Vec::new();
    let mut name = String::new();
    for c in f[1].chars() {
        let aa = parse_residue(c)?;
        let entry = side_chain_entry(db, unimod, c)
            .ok_or_else(|| format!("{accession} has no Unimod side-chain entry on residue {c}"))?;
        if name.is_empty() {
            name = db
                .unimod_to_openms_name(unimod)
                .unwrap_or(entry.short_name.as_str())
                .to_string();
        }
        let mut losses = entry.losses.clone();
        for (res, loss) in &extra {
            if (*res == b'*' || *res == aa) && !losses.iter().any(|l| l.formula == loss.formula) {
                losses.push(loss.clone());
            }
        }
        if sites.iter().any(|s| s.residue == aa) {
            return Err(format!("residue {c} listed twice"));
        }
        sites.push(SiteChemistry {
            residue: aa,
            mass: entry.diff_mono,
            losses,
        });
    }
    let Some(first) = sites.first() else {
        return Err("no target residues".to_string());
    };
    if sites.iter().any(|s| (s.mass - first.mass).abs() > 1e-9) {
        return Err(format!(
            "{accession} has different masses on its target residues"
        ));
    }

    let decoy = parse_decoy(f[2], &sites, db, unimod, &accession)?;

    let mut labile_under: Vec<String> = Vec::new();
    for activation in split_list(f[3]) {
        if !ACTIVATIONS
            .iter()
            .any(|a| a.eq_ignore_ascii_case(activation))
        {
            return Err(format!(
                "labile activation '{activation}' is not one of {}",
                ACTIVATIONS.join(", ")
            ));
        }
        labile_under.push(activation.to_ascii_uppercase());
    }

    let mut diagnostic_formulas = Vec::new();
    let mut diagnostic_mz = Vec::new();
    for formula in split_list(f[5]) {
        let m = formula_mono_mass(formula)
            .filter(|m| *m > 0.0)
            .ok_or_else(|| format!("diagnostic formula '{formula}' is invalid"))?;
        diagnostic_formulas.push(formula.to_string());
        diagnostic_mz.push(m + PROTON_MASS);
    }

    Ok(PtmRule {
        unimod,
        accession,
        name,
        decoy,
        sites,
        labile_under,
        diagnostic_formulas,
        diagnostic_mz,
        neighbour_masses: Vec::new(),
    })
}

/// Parse the `decoy` column: `*`, or one or more residues that are neither target residues nor
/// Unimod sites of the modification.
fn parse_decoy(
    field: &str,
    sites: &[SiteChemistry],
    db: &ModDb,
    unimod: u32,
    accession: &str,
) -> Result<DecoyPolicy, String> {
    if field == "*" {
        return Ok(DecoyPolicy::NonTarget);
    }
    if field.is_empty() {
        return Err("decoy must list residues or be '*'".to_string());
    }
    if field.contains('*') {
        return Err(format!("decoy '{field}' mixes '*' with residues"));
    }
    let mut residues: Vec<u8> = Vec::with_capacity(field.len());
    for dc in field.chars() {
        let decoy_res = parse_residue(dc)?;
        if sites.iter().any(|s| s.residue == decoy_res) {
            return Err(format!("decoy residue {dc} is also a target residue"));
        }
        if side_chain_entry(db, unimod, dc).is_some() {
            return Err(format!(
                "decoy residue {dc} is a Unimod site of {accession}, so it can be a real site"
            ));
        }
        if residues.contains(&decoy_res) {
            return Err(format!("decoy residue {dc} listed twice"));
        }
        residues.push(decoy_res);
    }
    Ok(DecoyPolicy::Residues(residues))
}

/// Unimod accessions of the amine-reactive isobaric labels: TMTpro (2016), TMT6plex (737),
/// iTRAQ4plex (214) and iTRAQ8plex (730). Every free lysine of labelled data carries one, so a
/// label sits wherever a lysine-targeted modification does not (see [`label_swap`]).
pub const LABEL_UNIMODS: [u32; 4] = [2016, 737, 214, 730];

/// True when `m` is one of the labels of [`LABEL_UNIMODS`], by Unimod accession or name.
pub fn is_label(m: &Modification) -> bool {
    if m.is_info_only() {
        return false;
    }
    m.moddb_lookup_key()
        .and_then(|key| ModDb::global().lookup(key, None))
        .and_then(|entry| entry.unimod_num)
        .is_some_and(|num| LABEL_UNIMODS.contains(&num))
}

/// A PSM scored in label-swap mode for one rule.
///
/// In labelled data the target modification does not add to a free residue: it takes the place
/// of the label, so an isoform with the target on a different lysine has the label on the first
/// one. `base` is the peptide with the target removed and the label on every candidate residue;
/// placing the target on a candidate adds `target mass - label_mass` to the fragments that
/// contain it. `sites` are the 0-based target residues that carry the target or the label, in
/// ascending order. A target residue with neither (an under-labelled bare lysine) is not a
/// candidate: moving the target there would relocate a label rather than swap it.
#[derive(Debug, Clone)]
pub struct LabelSwap {
    pub base: PeptideSequence,
    pub sites: Vec<usize>,
    pub label_mass: f64,
}

/// The label-swap view of `seq` for a rule whose target residues are those of
/// `is_target_residue`, where `base` is `seq` without the rule's modification. `None` unless a
/// target residue that no other modification occupies carries a label (the PSM is then scored
/// as an unlabelled one) or the label mass is unknown.
pub fn label_swap(
    seq: &PeptideSequence,
    base: &PeptideSequence,
    is_target_residue: impl Fn(u8) -> bool,
) -> Option<LabelSwap> {
    let non_info = |s: &PeptideSequence, i: usize| {
        s.residue_mods[i]
            .iter()
            .filter(|m| !m.is_info_only())
            .count()
    };
    let mut sites: Vec<usize> = Vec::new();
    let mut label: Option<(Modification, f64)> = None;
    for (i, &aa) in base.residues.iter().enumerate() {
        if !is_target_residue(aa) {
            continue;
        }
        let carried = base.residue_mods[i].iter().find(|m| is_label(m));
        let moved = non_info(seq, i) > non_info(base, i);
        if carried.is_none() && !moved {
            continue;
        }
        let others = base.residue_mods[i]
            .iter()
            .filter(|m| !m.is_info_only() && !is_label(m))
            .count()
            + base
                .global_mods_for_residue(aa)
                .filter(|m| !m.is_info_only())
                .count();
        if others > 0 {
            continue;
        }
        if label.is_none() {
            if let Some(m) = carried {
                label = Some((m.clone(), m.mono_mass_for(Some(aa as char))?));
            }
        }
        sites.push(i);
    }
    let (label_mod, label_mass) = label?;
    let mut swapped = base.clone();
    for &i in &sites {
        if !swapped.residue_mods[i].iter().any(is_label) {
            swapped.add_residue_mod(i, label_mod.clone());
        }
    }
    Some(LabelSwap {
        base: swapped,
        sites,
        label_mass,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proforma::Peptidoform;

    #[test]
    fn a_mass_delta_matches_the_rule_of_its_mass() {
        let table = PtmTable::embedded().map_err(|e| e.to_string()).unwrap();
        let lactyl = table.get(2114).unwrap();
        let succinyl = table.get(64).unwrap();
        let pf = Peptidoform::parse("AGK[+72.021129]PEPTIDEK").unwrap();
        let m = &pf.residue_mods[2][0];
        assert!(lactyl.matches(m), "{:?}", m.unimod_accession());
        assert!(!succinyl.matches(m));
        let coarse = Peptidoform::parse("AGK[+72.02]PEPTIDEK").unwrap();
        assert!(lactyl.matches(&coarse.residue_mods[2][0]));
        let other = Peptidoform::parse("AGK[+72.1]PEPTIDEK").unwrap();
        assert!(!lactyl.matches(&other.residue_mods[2][0]));
    }

    #[test]
    fn a_mass_delta_close_to_two_rules_on_one_residue_matches_neither() {
        let table = PtmTable::embedded().map_err(|e| e.to_string()).unwrap();
        let acetyl = table.get(1).unwrap();
        let trimethyl = table.get(37).unwrap();
        for raw in ["42", "42.0"] {
            let pf = Peptidoform::parse(&format!("AGK[+{raw}]PEPTIDEK")).unwrap();
            let m = &pf.residue_mods[2][0];
            assert!(!acetyl.matches(m), "+{raw}");
            assert!(!trimethyl.matches(m), "+{raw}");
        }
        let acetyl_delta = Peptidoform::parse("AGK[+42.01]PEPTIDEK").unwrap();
        assert!(acetyl.matches(&acetyl_delta.residue_mods[2][0]));
        assert!(!trimethyl.matches(&acetyl_delta.residue_mods[2][0]));
        let trimethyl_delta = Peptidoform::parse("AGK[+42.05]PEPTIDEK").unwrap();
        assert!(trimethyl.matches(&trimethyl_delta.residue_mods[2][0]));
        assert!(!acetyl.matches(&trimethyl_delta.residue_mods[2][0]));
        let named = Peptidoform::parse("AGK[UNIMOD:1]PEPTIDEK").unwrap();
        assert!(acetyl.matches(&named.residue_mods[2][0]));
    }

    #[test]
    fn embedded_table_parses_and_decoys_are_never_targets() {
        let table = PtmTable::embedded().map_err(|e| e.to_string()).unwrap();
        assert!(table.rules().len() >= 8);
        for r in table.rules() {
            let DecoyPolicy::Residues(decoys) = &r.decoy else {
                panic!("{}: embedded decoys list residues", r.name);
            };
            assert!(
                decoys.iter().all(|&d| !r.is_target_residue(d)),
                "{}",
                r.name
            );
            assert!(!r.sites.is_empty());
        }
    }

    #[test]
    fn masses_come_from_unimod_entries() {
        let table = PtmTable::embedded().unwrap();
        let acetyl = table.get(1).unwrap();
        assert_eq!(acetyl.name, "Acetyl");
        assert!((acetyl.mass() - 42.010565).abs() < 1e-9);
        let phospho = table.get(21).unwrap();
        assert!((phospho.decoy_site(b'A').unwrap().mass - 79.966331).abs() < 1e-9);
        assert_eq!(phospho.decoy, DecoyPolicy::Residues(vec![b'A']));
        assert!(phospho.decoy_site(b'G').is_none());
    }

    #[test]
    fn succinyl_and_lactyl_lysine_rows_carry_their_unimod_masses() {
        let table = PtmTable::embedded().unwrap();
        for (unimod, name, formula, mass) in [
            (64, "Succinyl", "C4H4O3", 100.016044),
            (2114, "Lactylation", "C3H4O2", 72.021129),
        ] {
            let rule = table.get(unimod).unwrap();
            assert_eq!(rule.name, name);
            assert!((rule.mass() - mass).abs() < 1e-9, "{name}: {}", rule.mass());
            assert!((rule.mass() - formula_mono_mass(formula).unwrap()).abs() < 1e-6);
            assert_eq!(rule.sites.len(), 1);
            assert!(rule.is_target_residue(b'K'));
            assert_eq!(rule.decoy, DecoyPolicy::Residues(vec![b'A']));
            assert!(!rule.is_labile_under("HCD"));
        }
    }

    #[test]
    fn diagnostic_ions_are_protonated_formula_masses() {
        let table = PtmTable::embedded().unwrap();
        let acetyl = table.get(1).unwrap();
        assert!((acetyl.diagnostic_mz[0] - 126.0913).abs() < 5e-4);
        assert!((acetyl.diagnostic_mz[1] - 143.1179).abs() < 5e-4);
        let hexnac = table.get(43).unwrap();
        assert!((hexnac.diagnostic_mz[0] - 204.0867).abs() < 5e-4);
        assert!(hexnac.is_labile_under("hcd"));
        assert!(!hexnac.is_labile_under("ETD"));
    }

    #[test]
    fn a_decoy_that_unimod_lists_as_a_site_is_rejected() {
        let text = "unimod\tresidues\tdecoy\tlabile\tlosses\tdiagnostic\n1\tK\tS\t\t\t\n";
        let err = PtmTable::parse(text).unwrap_err().to_string();
        assert!(err.contains("can be a real site"), "{err}");
    }

    #[test]
    fn malformed_rows_are_rejected_with_the_line_number() {
        let bad_header = "unimod\tresidues\n1\tK\n";
        assert!(PtmTable::parse(bad_header).is_err());
        let unknown_site = "unimod\tresidues\tdecoy\tlabile\tlosses\tdiagnostic\n21\tW\tA\t\t\t\n";
        let err = PtmTable::parse(unknown_site).unwrap_err().to_string();
        assert!(err.contains("line 2"), "{err}");
        let dup =
            "unimod\tresidues\tdecoy\tlabile\tlosses\tdiagnostic\n1\tK\tA\t\t\t\n1\tK\tA\t\t\t\n";
        assert!(PtmTable::parse(dup).is_err());
    }

    #[test]
    fn extra_losses_attach_to_their_residue_only() {
        let text = "unimod\tresidues\tdecoy\tlabile\tlosses\tdiagnostic\n34\tKR\tA\t\tR:C1H5N1\t\n";
        let t = PtmTable::parse(text).unwrap();
        let r = t.get(34).unwrap();
        assert!(r
            .target_site(b'R')
            .unwrap()
            .losses
            .iter()
            .any(|l| l.formula == "C1H5N1"));
        assert!(!r
            .target_site(b'K')
            .unwrap()
            .losses
            .iter()
            .any(|l| l.formula == "C1H5N1"));
    }

    #[test]
    fn unimod_accessions_parse_in_all_spellings() {
        assert_eq!(parse_unimod_accession("UNIMOD:121"), Some(121));
        assert_eq!(parse_unimod_accession("unimod:1"), Some(1));
        assert_eq!(parse_unimod_accession("34"), Some(34));
        assert_eq!(parse_unimod_accession("Acetyl"), None);
    }

    #[test]
    fn unknown_activations_in_the_labile_column_are_rejected() {
        let text = "unimod\tresidues\tdecoy\tlabile\tlosses\tdiagnostic\n43\tST\tA\tHCD,HDC\t\t\n";
        let err = PtmTable::parse(text).unwrap_err().to_string();
        assert!(err.contains("HDC"), "{err}");
        let ok = "unimod\tresidues\tdecoy\tlabile\tlosses\tdiagnostic\n43\tST\tA\thcd,CID,ETD,EThcD\t\t\n";
        let rule = PtmTable::parse(ok).unwrap().get(43).unwrap().clone();
        assert!(rule.is_labile_under("EThcD") && rule.is_labile_under("hcd"));
    }

    #[test]
    fn a_loss_on_a_residue_that_is_not_a_target_is_rejected() {
        let text = "unimod\tresidues\tdecoy\tlabile\tlosses\tdiagnostic\n34\tK\tA\t\tR:C1H5N1\t\n";
        let err = PtmTable::parse(text).unwrap_err().to_string();
        assert!(err.contains("loss residue R"), "{err}");
    }
}
