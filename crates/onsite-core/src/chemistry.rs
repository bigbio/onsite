//! Amino acid masses, OpenMS/UniMod modification database, and peptide sequence parsing.
//!
//! All monoisotopic masses and modification mappings are matched to OpenMS's
//! `ResidueDB` and `ModificationsDB` so theoretical spectra and ProForma/OpenMS
//! conversions achieve exact numerical parity with `bigbio/onsite` without any
//! runtime C++/PyOpenMS dependency.

use std::collections::HashMap;
use std::sync::OnceLock;
use thiserror::Error;

pub use crate::proforma::{
    CvNamespace, GlobalMod, GlobalModTarget, LocalizationTag, ModKind, Modification,
    PeptideSequence, Peptidoform,
};

/// Monoisotopic proton mass in Da (CODATA / OpenMS `Constants::PROTON_MASS_U`).
pub const PROTON_MASS: f64 = 1.007276466771;
/// Monoisotopic H2O mass in Da (OpenMS `EmpiricalFormula("H2O")`).
pub const WATER_MASS: f64 = 18.0105650638;
/// Monoisotopic NH3 mass in Da (OpenMS `EmpiricalFormula("NH3")`).
pub const NH3_MASS: f64 = 17.0265490957;
/// Monoisotopic H3PO4 neutral-loss mass in Da (OpenMS `EmpiricalFormula("H3PO4")`).
pub const H3PO4_MASS: f64 = 97.9768965857;
/// Monoisotopic HPO3 neutral-loss mass in Da (OpenMS `EmpiricalFormula("HPO3")`).
pub const HPO3_MASS: f64 = 79.9663315219;
/// Monoisotopic Phospho (UNIMOD:21) delta mass in Da.
pub const PHOSPHO_MASS: f64 = 79.966331;
/// Monoisotopic Oxidation (UNIMOD:35) delta mass in Da.
pub const OXIDATION_MASS: f64 = 15.994915;
/// Monoisotopic CH2N2 neutral-loss mass in Da.
pub const C1H2N2_MASS: f64 = 42.0217980638;
/// Monoisotopic CH2NO neutral-loss mass in Da.
pub const C1H2N1O1_MASS: f64 = 44.0136390638;

#[derive(Debug, Error)]
pub enum ChemistryError {
    #[error("empty peptide sequence")]
    EmptySequence,
    #[error("invalid peptide syntax: {0}")]
    InvalidSyntax(String),
    #[error("unknown amino acid residue: '{0}'")]
    UnknownResidue(char),
    #[error("unknown modification: '{0}'")]
    UnknownModification(String),
}

const RESIDUE_MASSES: [Option<f64>; 26] = [
    Some(71.0371141595),
    None,
    Some(103.0091848895),
    Some(115.0269441595),
    Some(129.0425942233),
    Some(147.0684142871),
    Some(57.0214640957),
    Some(137.0589122233),
    Some(113.0840643509),
    None,
    Some(128.0949633828),
    Some(113.0840643509),
    Some(131.0404850171),
    Some(114.0429281914),
    Some(237.1477276061),
    Some(97.0527642233),
    Some(128.0585782552),
    Some(156.1011113828),
    Some(87.0320291595),
    Some(101.0476792233),
    Some(150.9536354595),
    Some(99.0684142871),
    Some(186.0793133190),
    None,
    Some(163.0633292871),
    None,
];

/// Monoisotopic internal residue mass matching OpenMS `Residue::Internal`.
#[inline]
pub fn residue_internal_mass(aa: u8) -> Option<f64> {
    let idx = aa.to_ascii_uppercase().checked_sub(b'A')? as usize;
    *RESIDUE_MASSES.get(idx)?
}

/// Unmodified residue neutral losses matching OpenMS `Residue::getLossFormulas()`.
pub fn residue_neutral_losses(aa: u8) -> &'static [(&'static str, f64)] {
    match aa.to_ascii_uppercase() {
        b'D' | b'E' | b'S' | b'T' => &[("H2O1", WATER_MASS)],
        b'K' | b'N' | b'Q' => &[("H3N1", NH3_MASS)],
        b'R' => &[
            ("H3N1", NH3_MASS),
            ("C1H2N2", C1H2N2_MASS),
            ("C1H2N1O1", C1H2N1O1_MASS),
        ],
        _ => &[],
    }
}

#[derive(Debug, Clone)]
pub struct NeutralLoss {
    pub formula: String,
    pub mass: f64,
}

#[derive(Debug, Clone)]
pub struct ModEntry {
    pub short_name: String,
    pub id: String,
    pub full_name: String,
    pub unimod_num: Option<u32>,
    pub origin: char,
    pub term_spec: u8,
    pub diff_mono: f64,
    pub losses: Vec<NeutralLoss>,
}

/// Embedded OpenMS/UniMod modification database.
pub struct ModDb {
    entries: Vec<ModEntry>,
    /// "21" -> "Phospho"
    unimod_to_short: HashMap<u32, String>,
    /// "Phospho" / "Phosphorylation" -> "UNIMOD:21"
    name_to_unimod: HashMap<String, String>,
    /// (lowercase_name, origin_upper) -> index into entries
    by_name_origin: HashMap<(String, char), usize>,
    /// lowercase_name -> first index into entries
    by_name: HashMap<String, usize>,
    /// (unimod_num, origin_upper) -> index into entries
    by_unimod_origin: HashMap<(u32, char), usize>,
    /// unimod_num -> first index into entries
    by_unimod: HashMap<u32, usize>,
}

const RAW_MOD_TABLE: &str = include_str!("../data/unimod_openms.tsv");
static MOD_DB: OnceLock<ModDb> = OnceLock::new();

impl ModDb {
    pub fn global() -> &'static ModDb {
        MOD_DB.get_or_init(ModDb::load_embedded)
    }

    fn load_embedded() -> Self {
        let mut entries = Vec::with_capacity(3700);
        let mut unimod_to_short: HashMap<u32, String> = HashMap::new();
        let mut name_to_unimod: HashMap<String, String> = HashMap::new();
        let mut by_name_origin: HashMap<(String, char), usize> = HashMap::new();
        let mut by_name: HashMap<String, usize> = HashMap::new();
        let mut by_unimod_origin: HashMap<(u32, char), usize> = HashMap::new();
        let mut by_unimod: HashMap<u32, usize> = HashMap::new();

        for line in RAW_MOD_TABLE.lines() {
            if line.is_empty() {
                continue;
            }
            let mut cols = line.split('\t');
            let short_name = cols.next().unwrap_or("").to_string();
            let id = cols.next().unwrap_or("").to_string();
            let full_name = cols.next().unwrap_or("").to_string();
            let unimod_str = cols.next().unwrap_or("");
            let origin_str = cols.next().unwrap_or("X");
            let term_spec: u8 = cols.next().unwrap_or("0").parse().unwrap_or(0);
            let diff_mono: f64 = cols.next().unwrap_or("0").parse().unwrap_or(0.0);
            let losses_str = cols.next().unwrap_or("");

            let unimod_num: Option<u32> = unimod_str.parse().ok();
            let origin = origin_str
                .chars()
                .next()
                .map(|c| c.to_ascii_uppercase())
                .unwrap_or('X');

            let mut losses = Vec::new();
            if !losses_str.is_empty() {
                for item in losses_str.split(',') {
                    if let Some((f, m)) = item.split_once('=') {
                        if let Ok(mass) = m.parse::<f64>() {
                            losses.push(NeutralLoss {
                                formula: f.to_string(),
                                mass,
                            });
                        }
                    }
                }
            }

            let idx = entries.len();
            if let Some(u) = unimod_num {
                let u_tag = format!("UNIMOD:{u}");
                for n in [&short_name, &id, &full_name] {
                    if !n.is_empty() {
                        name_to_unimod
                            .entry(n.clone())
                            .or_insert_with(|| u_tag.clone());
                    }
                }
                if !short_name.is_empty() {
                    unimod_to_short
                        .entry(u)
                        .or_insert_with(|| short_name.clone());
                }
                by_unimod_origin.entry((u, origin)).or_insert(idx);
                by_unimod.entry(u).or_insert(idx);
            }

            for n in [&short_name, &id, &full_name] {
                if !n.is_empty() {
                    let lc = n.to_ascii_lowercase();
                    by_name_origin.entry((lc.clone(), origin)).or_insert(idx);
                    by_name.entry(lc).or_insert(idx);
                }
            }

            entries.push(ModEntry {
                short_name,
                id,
                full_name,
                unimod_num,
                origin,
                term_spec,
                diff_mono,
                losses,
            });
        }

        for aa in "ACDEFGHIKLMNPQRSTVWY".chars() {
            let key = ("phosphodecoy".to_string(), aa);
            if !by_name_origin.contains_key(&key) {
                let idx = entries.len();
                let entry = ModEntry {
                    short_name: "PhosphoDecoy".to_string(),
                    id: format!("PhosphoDecoy ({aa})"),
                    full_name: "Phosphorylation Decoy".to_string(),
                    unimod_num: Some(99913),
                    origin: aa,
                    term_spec: 0,
                    diff_mono: PHOSPHO_MASS,
                    losses: vec![NeutralLoss {
                        formula: "H3O4P1".to_string(),
                        mass: H3PO4_MASS,
                    }],
                };
                by_name_origin.insert(key, idx);
                by_name_origin.insert((entry.id.to_ascii_lowercase(), aa), idx);
                by_name.entry(entry.id.to_ascii_lowercase()).or_insert(idx);
                by_unimod_origin.insert((99913, aa), idx);
                entries.push(entry);
            }
        }

        ModDb {
            entries,
            unimod_to_short,
            name_to_unimod,
            by_name_origin,
            by_name,
            by_unimod_origin,
            by_unimod,
        }
    }

    pub fn unimod_to_openms_name(&self, unimod_num: u32) -> Option<&str> {
        self.unimod_to_short.get(&unimod_num).map(|s| s.as_str())
    }

    pub fn openms_name_to_unimod(&self, name: &str) -> Option<&str> {
        if let Some(u) = self.name_to_unimod.get(name) {
            return Some(u.as_str());
        }
        if let Some((base, _)) = name.split_once(" (") {
            if let Some(u) = self.name_to_unimod.get(base) {
                return Some(u.as_str());
            }
        }
        None
    }

    /// Look up a modification by name or `UNIMOD:N` accession, optionally preferring a specific origin residue.
    pub fn lookup(&self, name_or_acc: &str, origin: Option<char>) -> Option<&ModEntry> {
        let trimmed = name_or_acc.trim();
        let origin_upper = origin.map(|c| c.to_ascii_uppercase());

        if let Some(rest) = trimmed
            .strip_prefix("UNIMOD:")
            .or_else(|| trimmed.strip_prefix("UniMod:"))
            .or_else(|| trimmed.strip_prefix("unimod:"))
        {
            if let Ok(u) = rest.parse::<u32>() {
                if let Some(orig) = origin_upper {
                    if let Some(&idx) = self.by_unimod_origin.get(&(u, orig)) {
                        return Some(&self.entries[idx]);
                    }
                    if let Some(&idx) = self.by_unimod_origin.get(&(u, 'X')) {
                        return Some(&self.entries[idx]);
                    }
                }
                if let Some(&idx) = self.by_unimod.get(&u) {
                    return Some(&self.entries[idx]);
                }
            }
        }

        let lc = trimmed.to_ascii_lowercase();
        if let Some(orig) = origin_upper {
            if let Some(&idx) = self.by_name_origin.get(&(lc.clone(), orig)) {
                return Some(&self.entries[idx]);
            }
            if let Some((base, _)) = lc.split_once(" (") {
                if let Some(&idx) = self.by_name_origin.get(&(base.to_string(), orig)) {
                    return Some(&self.entries[idx]);
                }
            }
            if let Some(&idx) = self.by_name_origin.get(&(lc.clone(), 'X')) {
                return Some(&self.entries[idx]);
            }
        }
        if let Some(&idx) = self.by_name.get(&lc) {
            return Some(&self.entries[idx]);
        }
        if let Some((base, _)) = lc.split_once(" (") {
            if let Some(&idx) = self.by_name.get(base) {
                return Some(&self.entries[idx]);
            }
        }
        None
    }

    /// Resolve monoisotopic delta mass for a modification name, UNIMOD tag, or signed float (`+79.9663`).
    pub fn diff_mono_mass(&self, name_or_acc: &str, origin: Option<char>) -> Option<f64> {
        let trimmed = name_or_acc.trim();
        if trimmed.starts_with('+') || trimmed.starts_with('-') {
            if let Ok(val) = trimmed.parse::<f64>() {
                if val.is_finite() {
                    return Some(val);
                }
            }
            return None;
        }
        self.lookup(trimmed, origin).map(|e| e.diff_mono)
    }

    /// Neutral losses for a modification on a given residue.
    pub fn neutral_losses(&self, name_or_acc: &str, origin: Option<char>) -> &[NeutralLoss] {
        self.lookup(name_or_acc, origin)
            .map(|e| e.losses.as_slice())
            .unwrap_or(&[])
    }

    /// Resolve a modification by monoisotopic mass delta and optional target residue
    /// (used as a fallback when parsing mzIdentML `<Modification monoisotopicMassDelta="...">`
    /// without a UNIMOD cvParam).
    pub fn lookup_by_mass_delta(
        &self,
        delta: f64,
        origin: Option<char>,
        tol_da: f64,
    ) -> Option<&ModEntry> {
        let orig = origin.map(|c| c.to_ascii_uppercase());
        const PREFERRED_UNIMOD: &[u32] = &[21, 35, 4, 1, 7, 27, 28, 34, 36, 5, 121, 737, 2016];
        for &u in PREFERRED_UNIMOD {
            if let Some(o) = orig {
                if let Some(&idx) = self.by_unimod_origin.get(&(u, o)) {
                    let e = &self.entries[idx];
                    if (e.diff_mono - delta).abs() <= tol_da {
                        return Some(e);
                    }
                }
            }
            if let Some(&idx) = self.by_unimod.get(&u) {
                let e = &self.entries[idx];
                if (e.diff_mono - delta).abs() <= tol_da
                    && (orig.is_none() || e.origin == 'X' || Some(e.origin) == orig)
                {
                    return Some(e);
                }
            }
        }
        let mut best: Option<(f64, usize)> = None;
        for (idx, e) in self.entries.iter().enumerate() {
            if let Some(o) = orig {
                if e.origin != o && e.origin != 'X' {
                    continue;
                }
            }
            let diff = (e.diff_mono - delta).abs();
            if diff <= tol_da && best.is_none_or(|(bd, _)| diff < bd) {
                best = Some((diff, idx));
            }
        }
        best.map(|(_, idx)| &self.entries[idx])
    }
}

/// Monoisotopic atomic mass in Da (IUPAC / OpenMS `ElementDB`) for standard elements and isotopes.
pub fn element_mono_mass(symbol: &str, isotope: Option<u16>) -> Option<f64> {
    match (isotope, symbol) {
        (None | Some(1), "H") => Some(1.00782503207),
        (Some(2), "H") | (None, "D") => Some(2.0141017778),
        (Some(3), "H") | (None, "T") => Some(3.0160492777),
        (None | Some(12), "C") => Some(12.0),
        (Some(13), "C") => Some(13.0033548378),
        (Some(14), "C") => Some(14.003241989),
        (None | Some(14), "N") => Some(14.0030740048),
        (Some(15), "N") => Some(15.0001088982),
        (None | Some(16), "O") => Some(15.99491461956),
        (Some(17), "O") => Some(16.99913170),
        (Some(18), "O") => Some(17.9991610),
        (None | Some(31), "P") => Some(30.97376163),
        (None | Some(32), "S") => Some(31.97207100),
        (Some(33), "S") => Some(32.97145876),
        (Some(34), "S") => Some(33.96786690),
        (None | Some(19), "F") => Some(18.99840322),
        (None | Some(35), "Cl") => Some(34.96885268),
        (Some(37), "Cl") => Some(36.96590260),
        (None | Some(79), "Br") => Some(78.9183371),
        (Some(81), "Br") => Some(80.9162906),
        (None | Some(127), "I") => Some(126.904473),
        (None | Some(80), "Se") => Some(79.9165213),
        (None | Some(7), "Li") => Some(7.01600455),
        (None | Some(23), "Na") => Some(22.9897692809),
        (None | Some(39), "K") => Some(38.96370668),
        (None | Some(24), "Mg") => Some(23.985041700),
        (None | Some(40), "Ca") => Some(39.96259098),
        (None | Some(56), "Fe") => Some(55.9349375),
        (None | Some(63), "Cu") => Some(62.9295975),
        (None | Some(64), "Zn") => Some(63.9291422),
        (None | Some(11), "B") => Some(11.0093054),
        (None | Some(28), "Si") => Some(27.9769265325),
        _ => None,
    }
}

/// Parse a PSI ProForma 2.0 chemical formula (e.g. `H3PO4`, `C2H2O`, `[13C2]H2O`, `C-2H-3`, `Zn1:z+2`)
/// into its monoisotopic mass delta in Da [cite:leduc2022_proforma].
pub fn formula_mono_mass(raw: &str) -> Option<f64> {
    let formula_part = match raw.trim().split_once(":z") {
        Some((head, _)) => head.trim(),
        None => raw.trim(),
    };
    if formula_part.is_empty() {
        return None;
    }
    let bytes = formula_part.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut total = 0.0f64;
    let mut terms = 0usize;

    while i < n {
        while i < n && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= n {
            break;
        }
        let (iso, sym_bytes, count) = if bytes[i] == b'[' {
            i += 1;
            let iso_start = i;
            while i < n && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i == iso_start {
                return None;
            }
            let iso: u16 = std::str::from_utf8(&bytes[iso_start..i])
                .ok()?
                .parse()
                .ok()?;
            let sym_start = i;
            if i >= n || !bytes[i].is_ascii_uppercase() {
                return None;
            }
            i += 1;
            while i < n && bytes[i].is_ascii_lowercase() {
                i += 1;
            }
            let sym = &bytes[sym_start..i];
            let cnt = parse_formula_count(bytes, &mut i)?;
            if i >= n || bytes[i] != b']' {
                return None;
            }
            i += 1;
            let outer_cnt = parse_formula_count(bytes, &mut i)?;
            (Some(iso), sym, cnt.checked_mul(outer_cnt)?)
        } else {
            if !bytes[i].is_ascii_uppercase() {
                return None;
            }
            let sym_start = i;
            i += 1;
            while i < n && bytes[i].is_ascii_lowercase() {
                i += 1;
            }
            let sym = &bytes[sym_start..i];
            let cnt = parse_formula_count(bytes, &mut i)?;
            (None, sym, cnt)
        };

        let sym_str = std::str::from_utf8(sym_bytes).ok()?;
        let atom_mass = element_mono_mass(sym_str, iso)?;
        total += atom_mass * (count as f64);
        terms += 1;
    }
    (terms > 0 && total.is_finite()).then_some(total)
}

fn parse_formula_count(bytes: &[u8], i: &mut usize) -> Option<i32> {
    while *i < bytes.len() && bytes[*i].is_ascii_whitespace() {
        *i += 1;
    }
    let start = *i;
    if *i < bytes.len() && (bytes[*i] == b'-' || bytes[*i] == b'+') {
        *i += 1;
    }
    let digit_start = *i;
    while *i < bytes.len() && bytes[*i].is_ascii_digit() {
        *i += 1;
    }
    if *i == digit_start {
        if *i != start {
            return None;
        }
        return Some(1);
    }
    let s = std::str::from_utf8(&bytes[start..*i]).ok()?;
    let val: i32 = s.parse().ok()?;
    (val != 0).then_some(val)
}

/// Compute monoisotopic mass in Da for common ProForma 2.0 monosaccharide glycan compositions
/// (e.g. `HexNAc2Hex3`, `Hex(5)HexNAc(2)`), returning `None` if an unrecognized unit is present.
pub fn glycan_mono_mass(raw: &str) -> Option<f64> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    const UNITS: &[(&str, f64)] = &[
        ("HexNAc", 203.079372533),
        ("HexN", 161.068807845),
        ("HexA", 176.032087988),
        ("Hex", 162.0528234315),
        ("NeuAc", 291.095416527),
        ("NeuGc", 307.090331147),
        ("dHex", 146.057908809),
        ("Fuc", 146.057908809),
        ("Pent", 132.042258745),
        ("Kdn", 250.068867426),
        ("Phospho", 79.966330521),
        ("Sulph", 79.956814859),
        ("P", 79.966330521),
        ("S", 79.956814859),
    ];
    let mut rest = s;
    let mut total = 0.0f64;
    let mut terms = 0usize;
    while !rest.is_empty() {
        rest = rest.trim_start();
        if rest.is_empty() {
            break;
        }
        let &(unit, mass) = UNITS.iter().find(|&&(u, _)| rest.starts_with(u))?;
        rest = &rest[unit.len()..];
        let count: i32 = if let Some(after_open) = rest.strip_prefix('(') {
            let close = after_open.find(')')?;
            let cnt_str = after_open[..close].trim();
            rest = &after_open[close + 1..];
            cnt_str.parse().ok()?
        } else {
            let d_end = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
            if d_end == 0 {
                1
            } else {
                let cnt: i32 = rest[..d_end].parse().ok()?;
                rest = &rest[d_end..];
                cnt
            }
        };
        if count <= 0 {
            return None;
        }
        total += mass * (count as f64);
        terms += 1;
    }
    (terms > 0 && total.is_finite()).then_some(total)
}

/// Map core PSI-MOD accessions (`MOD:NNNNN`) to their equivalent UniMod accession.
pub fn psi_mod_to_unimod(acc: &str) -> Option<&'static str> {
    match acc.trim().to_ascii_uppercase().as_str() {
        "MOD:00046" | "MOD:00047" | "MOD:00048" | "MOD:00696" => Some("UNIMOD:21"),
        "MOD:00394" | "MOD:00408" => Some("UNIMOD:1"),
        "MOD:00397" | "MOD:01060" => Some("UNIMOD:4"),
        "MOD:00425" | "MOD:00719" => Some("UNIMOD:35"),
        "MOD:00400" | "MOD:00684" | "MOD:00685" => Some("UNIMOD:7"),
        "MOD:00674" => Some("UNIMOD:2"),
        "MOD:00040" => Some("UNIMOD:28"),
        "MOD:00420" => Some("UNIMOD:27"),
        "MOD:00417" => Some("UNIMOD:5"),
        "MOD:00083" | "MOD:00599" => Some("UNIMOD:34"),
        "MOD:00084" => Some("UNIMOD:36"),
        "MOD:00085" => Some("UNIMOD:37"),
        "MOD:00110" => Some("UNIMOD:385"),
        "MOD:00492" => Some("UNIMOD:121"),
        "MOD:01499" => Some("UNIMOD:737"),
        _ => None,
    }
}

/// Convert a ProForma peptidoform (e.g. `[UNIMOD:1]-ESKS[UNIMOD:21]SPRPTAEK`)
/// into OpenMS notation (e.g. `(Acetyl)ESKS(Phospho)SPRPTAEK`), matching
/// `onsite.idparquet.unimod_to_pyopenms_notation`.
pub fn unimod_to_openms_notation(peptidoform: &str) -> String {
    if let Ok(pf) = Peptidoform::parse(peptidoform) {
        return pf.to_openms_string();
    }
    peptidoform.to_string()
}

/// Convert an OpenMS sequence string (e.g. `(Acetyl)ESKS(Phospho)SPRPTAEK`)
/// into ProForma UNIMOD notation (e.g. `[UNIMOD:1]-ESKS[UNIMOD:21]SPRPTAEK`), matching
/// `onsite.idparquet.pyopenms_to_unimod_notation`.
pub fn openms_to_unimod_notation(seq_str: &str) -> String {
    if let Ok(pf) = Peptidoform::from_openms(seq_str) {
        return pf.to_proforma_unimod();
    }
    if let Ok(pf) = Peptidoform::parse(seq_str) {
        return pf.to_proforma_unimod();
    }
    seq_str.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_unimod_openms_roundtrip() {
        let pf = "[UNIMOD:1]-EY[UNIMOD:21]RLKQVS[UNIMOD:21]TAK";
        let oms = unimod_to_openms_notation(pf);
        assert_eq!(oms, "(Acetyl)EY(Phospho)RLKQVS(Phospho)TAK");
        let back = openms_to_unimod_notation(&oms);
        assert_eq!(back, pf);

        let seq = Peptidoform::parse(pf).unwrap();
        assert_eq!(seq.unmodified_string(), "EYRLKQVSTAK");
        assert_eq!(seq.nterm_mods.len(), 1);
        assert_eq!(seq.nterm_mods[0].canonical_name(), "Acetyl");
        assert!(seq.residue_mods[1][0].is_phospho());
        assert!(seq.residue_mods[7][0].is_phospho());
        assert_eq!(seq.to_openms_string(), oms);
        assert_eq!(seq.to_proforma_unimod(), pf);

        let mz = seq.precursor_mz(2).unwrap();
        assert!((mz - 762.846593567721).abs() < 1e-4, "got {mz}");
    }

    #[test]
    fn test_phospho_decoy_mapping() {
        let seq = Peptidoform::from_openms("ESKA(PhosphoDecoy)SPR").unwrap();
        assert_eq!(seq.to_proforma_unimod(), "ESKA[UNIMOD:99913]SPR");
        let db = ModDb::global();
        let m = db.diff_mono_mass("PhosphoDecoy", Some('A')).unwrap();
        assert!((m - 79.966331).abs() < 1e-6);
    }

    #[test]
    fn test_idparquet_modifications_format() {
        let seq = Peptidoform::parse("[UNIMOD:1]-ESKS[UNIMOD:21]SPRPTAEK").unwrap();
        let mut scores = HashMap::new();
        scores.insert(4usize, 42.5);
        let mods = seq.to_idparquet_modifications(Some(&scores));
        assert_eq!(mods.len(), 2);
        assert_eq!(mods[0].accession, "UNIMOD:1");
        assert_eq!(mods[0].name, "Acetyl");
        assert_eq!(mods[0].positions[0].position, "N-term.0");
        assert_eq!(mods[1].accession, "UNIMOD:21");
        assert_eq!(mods[1].name, "Phospho");
        assert_eq!(mods[1].positions[0].position, "S.4");
        assert_eq!(mods[1].positions[0].scores, Some(42.5));
    }
}
