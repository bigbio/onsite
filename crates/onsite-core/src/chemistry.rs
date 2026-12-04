//! Amino acid masses, OpenMS/UniMod modification database, and peptide sequence parsing.
//!
//! All monoisotopic masses and modification mappings are matched to OpenMS's
//! `ResidueDB` and `ModificationsDB` so theoretical spectra and ProForma/OpenMS
//! conversions achieve exact numerical parity with `bigbio/onsite` without any
//! runtime C++/PyOpenMS dependency.

use std::collections::HashMap;
use std::sync::OnceLock;
use thiserror::Error;

use crate::psm::{ModPosition, ModificationEntry};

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
    pub origin: char, // 'A'..'Z' or 'X' (anywhere)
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

/// Convert a ProForma UNIMOD peptidoform (e.g. `[UNIMOD:1]-ESKS[UNIMOD:21]SPRPTAEK`)
/// into OpenMS notation (e.g. `(Acetyl)ESKS(Phospho)SPRPTAEK`), matching
/// `onsite.idparquet.unimod_to_pyopenms_notation`.
pub fn unimod_to_openms_notation(peptidoform: &str) -> String {
    let db = ModDb::global();
    let mut s = peptidoform.to_string();

    if let Some(rest) = s.strip_prefix("[UNIMOD:") {
        if let Some(end) = rest.find("]-") {
            let num_str = &rest[..end];
            if let Ok(u) = num_str.parse::<u32>() {
                let fallback = format!("UNIMOD:{num_str}");
                let name = db.unimod_to_openms_name(u).unwrap_or(&fallback);
                s = format!("({name}){}", &rest[end + 2..]);
            }
        }
    }

    if let Some(idx) = s.rfind("-[UNIMOD:") {
        if s.ends_with(']') {
            let num_str = &s[idx + 9..s.len() - 1];
            if let Ok(u) = num_str.parse::<u32>() {
                let fallback = format!("UNIMOD:{num_str}");
                let name = db.unimod_to_openms_name(u).unwrap_or(&fallback);
                s = format!("{}.({name})", &s[..idx]);
            }
        }
    }

    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if i + 9 < bytes.len()
            && bytes[i].is_ascii_uppercase()
            && bytes[i + 1..].starts_with(b"[UNIMOD:")
        {
            if let Some(rel_end) = s[i + 9..].find(']') {
                let num_str = &s[i + 9..i + 9 + rel_end];
                if let Ok(u) = num_str.parse::<u32>() {
                    let fallback = format!("UNIMOD:{num_str}");
                    let name = db.unimod_to_openms_name(u).unwrap_or(&fallback);
                    out.push(bytes[i] as char);
                    out.push('(');
                    out.push_str(name);
                    out.push(')');
                    i = i + 9 + rel_end + 1;
                    continue;
                }
            }
        }
        let Some(ch) = s[i..].chars().next() else {
            break;
        };
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Find the byte index of the closing `)` matching the opening `(` at `open_byte_idx`.
fn find_matching_paren_byte(s: &str, open_byte_idx: usize) -> Option<usize> {
    let mut depth = 0usize;
    for (rel, ch) in s[open_byte_idx..].char_indices() {
        if ch == '(' {
            depth += 1;
        } else if ch == ')' {
            depth -= 1;
            if depth == 0 {
                return Some(open_byte_idx + rel);
            }
        }
    }
    None
}

/// Convert an OpenMS sequence string (e.g. `(Acetyl)ESKS(Phospho)SPRPTAEK`)
/// into ProForma UNIMOD notation (e.g. `[UNIMOD:1]-ESKS[UNIMOD:21]SPRPTAEK`), matching
/// `onsite.idparquet.pyopenms_to_unimod_notation`.
pub fn openms_to_unimod_notation(seq_str: &str) -> String {
    let db = ModDb::global();
    let map_name = |name: &str| -> String {
        db.openms_name_to_unimod(name)
            .map(|s| s.to_string())
            .unwrap_or_else(|| name.to_string())
    };

    let mut s = seq_str.to_string();

    if s.starts_with(".(") {
        if let Some(close) = find_matching_paren_byte(&s, 1) {
            let name = &s[2..close];
            s = format!("[{}]-{}", map_name(name), &s[close + 1..]);
        }
    } else if s.starts_with('(') {
        if let Some(close) = find_matching_paren_byte(&s, 0) {
            let after = &s[close + 1..];
            if after
                .as_bytes()
                .first()
                .is_some_and(|b| b.is_ascii_uppercase())
            {
                let name = &s[1..close];
                s = format!("[{}]-{after}", map_name(name));
            }
        }
    }

    let mut cterm_suffix = String::new();
    if let Some(pos) = s.rfind(".(") {
        if pos > 0 && find_matching_paren_byte(&s, pos + 1) == Some(s.len() - 1) {
            let name = &s[pos + 2..s.len() - 1];
            cterm_suffix = format!("-[{}]", map_name(name));
            s.truncate(pos);
        }
    }

    let mut out = String::with_capacity(s.len() + 16);
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_ascii_uppercase() && i + 1 < chars.len() && chars[i + 1] == '(' {
            let mut depth = 0usize;
            let mut j = i + 1;
            let mut close = None;
            while j < chars.len() {
                if chars[j] == '(' {
                    depth += 1;
                } else if chars[j] == ')' {
                    depth -= 1;
                    if depth == 0 {
                        close = Some(j);
                        break;
                    }
                }
                j += 1;
            }
            if let Some(end) = close {
                let name: String = chars[i + 2..end].iter().collect();
                out.push(chars[i]);
                out.push('[');
                out.push_str(&map_name(&name));
                out.push(']');
                i = end + 1;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out.push_str(&cterm_suffix);
    out
}

/// Structured representation of a modified peptide sequence (analogous to OpenMS `AASequence`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PeptideSequence {
    pub residues: Vec<u8>,
    pub nterm_mod: Option<String>,
    pub cterm_mod: Option<String>,
    pub residue_mods: Vec<Option<String>>,
}

impl PeptideSequence {
    /// Parse either ProForma `[UNIMOD:21]` or OpenMS `(Phospho)` peptide string.
    pub fn parse(input: &str) -> Result<Self, ChemistryError> {
        let trimmed = input.trim();
        if trimmed.is_empty() {
            return Err(ChemistryError::EmptySequence);
        }
        if trimmed.contains('[') {
            Self::from_proforma(trimmed)
        } else {
            Self::from_openms(trimmed)
        }
    }

    /// Parse a ProForma peptidoform (with `[UNIMOD:id]` or `[Name]` tags).
    pub fn from_proforma(input: &str) -> Result<Self, ChemistryError> {
        let openms = unimod_to_openms_notation(input);
        if !openms.contains('[') {
            return Self::from_openms(&openms);
        }
        let mut s = openms;
        if let Some(rest) = s.strip_prefix('[') {
            if let Some(end) = rest.find("]-") {
                let tag = &rest[..end];
                s = format!("({tag}){}", &rest[end + 2..]);
            }
        }
        if let Some(idx) = s.rfind("-[") {
            if s.ends_with(']') {
                let tag = &s[idx + 2..s.len() - 1];
                s = format!("{}.({tag})", &s[..idx]);
            }
        }
        let s = s.replace('[', "(").replace(']', ")");
        Self::from_openms(&s)
    }

    /// Parse an OpenMS sequence string (e.g., `(Acetyl)ESKS(Phospho)SPRPTAEK`, `.(Acetyl)PEPTIDE`).
    pub fn from_openms(input: &str) -> Result<Self, ChemistryError> {
        let s = input.trim();
        if s.is_empty() {
            return Err(ChemistryError::EmptySequence);
        }

        let chars: Vec<char> = s.chars().collect();
        let n = chars.len();
        let mut i = 0;
        let mut nterm_mod: Option<String> = None;
        let mut cterm_mod: Option<String> = None;
        let mut residues: Vec<u8> = Vec::with_capacity(n);
        let mut residue_mods: Vec<Option<String>> = Vec::with_capacity(n);

        if i < n && chars[i] == '.' {
            i += 1;
        }
        if i < n && chars[i] == '(' {
            let (tag, next) = parse_paren_tag(&chars, i)?;
            nterm_mod = Some(canonical_mod_short_name(&tag, None));
            i = next;
            if i < n && chars[i] == '-' {
                i += 1;
            }
        }

        while i < n {
            let c = chars[i];
            if c == '.' {
                i += 1;
                if i < n && chars[i] == '(' {
                    let (tag, next) = parse_paren_tag(&chars, i)?;
                    if next != n {
                        return Err(ChemistryError::InvalidSyntax(format!(
                            "C-terminal modification must appear at end of '{input}'"
                        )));
                    }
                    cterm_mod = Some(canonical_mod_short_name(&tag, None));
                    i = next;
                } else {
                    return Err(ChemistryError::InvalidSyntax(format!(
                        "unexpected '.' at pos {} in '{input}'",
                        i - 1
                    )));
                }
                continue;
            }
            if c == '-' && i + 1 < n && chars[i + 1] == '(' {
                let (tag, next) = parse_paren_tag(&chars, i + 1)?;
                if next != n {
                    return Err(ChemistryError::InvalidSyntax(format!(
                        "C-terminal modification must appear at end of '{input}'"
                    )));
                }
                cterm_mod = Some(canonical_mod_short_name(&tag, None));
                i = next;
                continue;
            }
            if c.is_ascii_alphabetic() {
                let aa = c.to_ascii_uppercase() as u8;
                residues.push(aa);
                i += 1;
                if i < n && chars[i] == '(' {
                    let (tag, next) = parse_paren_tag(&chars, i)?;
                    residue_mods.push(Some(canonical_mod_short_name(&tag, Some(aa as char))));
                    i = next;
                } else {
                    residue_mods.push(None);
                }
            } else {
                return Err(ChemistryError::InvalidSyntax(format!(
                    "unexpected char '{c}' at pos {i} in '{input}'"
                )));
            }
        }

        if residues.is_empty() {
            return Err(ChemistryError::EmptySequence);
        }

        Ok(PeptideSequence {
            residues,
            nterm_mod,
            cterm_mod,
            residue_mods,
        })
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

    /// Format as OpenMS `AASequence.toString()` (e.g. `(Acetyl)ESKS(Phospho)SPRPTAEK`).
    pub fn to_openms_string(&self) -> String {
        let mut out = String::with_capacity(self.residues.len() * 2);
        if let Some(ref m) = self.nterm_mod {
            out.push('(');
            out.push_str(m);
            out.push(')');
        }
        for (idx, &aa) in self.residues.iter().enumerate() {
            out.push(aa as char);
            if let Some(m) = self.residue_mods.get(idx).and_then(|o| o.as_deref()) {
                out.push('(');
                out.push_str(m);
                out.push(')');
            }
        }
        if let Some(ref m) = self.cterm_mod {
            out.push_str(".(");
            out.push_str(m);
            out.push(')');
        }
        out
    }

    /// Format as ProForma UNIMOD string (e.g. `[UNIMOD:1]-ESKS[UNIMOD:21]SPRPTAEK`).
    pub fn to_proforma_unimod(&self) -> String {
        let db = ModDb::global();
        let map_tag = |m: &str| -> String {
            db.openms_name_to_unimod(m)
                .map(|s| s.to_string())
                .unwrap_or_else(|| m.to_string())
        };
        let mut out = String::with_capacity(self.residues.len() * 2 + 16);
        if let Some(ref m) = self.nterm_mod {
            out.push('[');
            out.push_str(&map_tag(m));
            out.push_str("]-");
        }
        for (idx, &aa) in self.residues.iter().enumerate() {
            out.push(aa as char);
            if let Some(m) = self.residue_mods.get(idx).and_then(|o| o.as_deref()) {
                out.push('[');
                out.push_str(&map_tag(m));
                out.push(']');
            }
        }
        if let Some(ref m) = self.cterm_mod {
            out.push_str("-[");
            out.push_str(&map_tag(m));
            out.push(']');
        }
        out
    }

    /// Monoisotopic full neutral mass plus `charge` protons (matches OpenMS `getMonoWeight(Full, charge)`).
    pub fn mono_weight_full(&self, charge: i32) -> Result<f64, ChemistryError> {
        if self.residue_mods.len() != self.residues.len() {
            return Err(ChemistryError::InvalidSyntax(format!(
                "residue_mods length ({}) does not match residues length ({})",
                self.residue_mods.len(),
                self.residues.len()
            )));
        }
        let db = ModDb::global();
        let mut mass = WATER_MASS + (charge as f64) * PROTON_MASS;
        if let Some(ref m) = self.nterm_mod {
            mass += db
                .diff_mono_mass(m, None)
                .ok_or_else(|| ChemistryError::UnknownModification(m.clone()))?;
        }
        if let Some(ref m) = self.cterm_mod {
            mass += db
                .diff_mono_mass(m, None)
                .ok_or_else(|| ChemistryError::UnknownModification(m.clone()))?;
        }
        for (idx, &aa) in self.residues.iter().enumerate() {
            mass += residue_internal_mass(aa).ok_or(ChemistryError::UnknownResidue(aa as char))?;
            if let Some(ref m) = self.residue_mods[idx] {
                mass += db
                    .diff_mono_mass(m, Some(aa as char))
                    .ok_or_else(|| ChemistryError::UnknownModification(m.clone()))?;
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

    /// Validate that every modification on this sequence resolves to a known mass.
    pub fn validate_modifications(&self) -> Result<(), ChemistryError> {
        if self.residue_mods.len() != self.residues.len() {
            return Err(ChemistryError::InvalidSyntax(format!(
                "residue_mods length ({}) does not match residues length ({})",
                self.residue_mods.len(),
                self.residues.len()
            )));
        }
        let db = ModDb::global();
        if let Some(ref m) = self.nterm_mod {
            if db.diff_mono_mass(m, None).is_none() {
                return Err(ChemistryError::UnknownModification(m.clone()));
            }
        }
        if let Some(ref m) = self.cterm_mod {
            if db.diff_mono_mass(m, None).is_none() {
                return Err(ChemistryError::UnknownModification(m.clone()));
            }
        }
        for (i, mopt) in self.residue_mods.iter().enumerate() {
            if let Some(ref m) = mopt {
                if db
                    .diff_mono_mass(m, Some(self.residues[i] as char))
                    .is_none()
                {
                    return Err(ChemistryError::UnknownModification(m.clone()));
                }
            }
        }
        Ok(())
    }

    /// Count occurrences of a modification name (exact base match, e.g., `"Phospho"`).
    pub fn count_mod(&self, name: &str) -> usize {
        self.residue_mods
            .iter()
            .filter(|m| m.as_deref() == Some(name))
            .count()
    }

    /// Return a copy with all occurrences of `names` removed from residue modifications.
    pub fn without_mods(&self, names: &[&str]) -> Self {
        let mut cloned = self.clone();
        for slot in &mut cloned.residue_mods {
            if let Some(ref m) = slot {
                if names.iter().any(|&target| m == target) {
                    *slot = None;
                }
            }
        }
        cloned
    }

    /// Build the `modifications` nested column structure for idParquet, matching
    /// `onsite.idparquet.peptidoform_to_modifications`.
    /// `site_scores` keys are **1-based** residue indices (matching idparquet.py).
    pub fn to_idparquet_modifications(
        &self,
        site_scores: Option<&HashMap<usize, f64>>,
    ) -> Vec<ModificationEntry> {
        let db = ModDb::global();
        let mut entries = Vec::new();

        if let Some(ref m) = self.nterm_mod {
            if let Some(acc) = db.openms_name_to_unimod(m) {
                let name = acc
                    .strip_prefix("UNIMOD:")
                    .and_then(|n| n.parse::<u32>().ok())
                    .and_then(|u| db.unimod_to_openms_name(u))
                    .unwrap_or(acc)
                    .to_string();
                entries.push(ModificationEntry {
                    name,
                    accession: acc.to_string(),
                    positions: vec![ModPosition {
                        position: "N-term.0".to_string(),
                        scores: None,
                    }],
                });
            }
        }

        let mut order: Vec<String> = Vec::new();
        let mut grouped: HashMap<String, Vec<ModPosition>> = HashMap::new();
        for (idx, m_opt) in self
            .residue_mods
            .iter()
            .take(self.residues.len())
            .enumerate()
        {
            if let Some(ref m) = m_opt {
                if let Some(acc) = db.openms_name_to_unimod(m) {
                    let acc_str = acc.to_string();
                    if !grouped.contains_key(&acc_str) {
                        order.push(acc_str.clone());
                    }
                    let pos_1based = idx + 1;
                    let aa = self.residues[idx] as char;
                    let score = site_scores.and_then(|map| map.get(&pos_1based).copied());
                    grouped.entry(acc_str).or_default().push(ModPosition {
                        position: format!("{aa}.{pos_1based}"),
                        scores: score,
                    });
                }
            }
        }

        if let Some(ref m) = self.cterm_mod {
            if let Some(acc) = db.openms_name_to_unimod(m) {
                let acc_str = acc.to_string();
                if !grouped.contains_key(&acc_str) {
                    order.push(acc_str.clone());
                }
                let pos_cterm = self.residues.len() + 1;
                grouped.entry(acc_str).or_default().push(ModPosition {
                    position: format!("C-term.{pos_cterm}"),
                    scores: None,
                });
            }
        }

        for acc in order {
            let name = acc
                .strip_prefix("UNIMOD:")
                .and_then(|n| n.parse::<u32>().ok())
                .and_then(|u| db.unimod_to_openms_name(u))
                .unwrap_or(&acc)
                .to_string();
            let positions = grouped.remove(&acc).unwrap_or_default();
            entries.push(ModificationEntry {
                name,
                accession: acc,
                positions,
            });
        }

        entries
    }
}

fn parse_paren_tag(chars: &[char], open_idx: usize) -> Result<(String, usize), ChemistryError> {
    let mut depth = 0usize;
    let mut j = open_idx;
    while j < chars.len() {
        if chars[j] == '(' {
            depth += 1;
        } else if chars[j] == ')' {
            depth -= 1;
            if depth == 0 {
                let tag: String = chars[open_idx + 1..j].iter().collect();
                return Ok((tag, j + 1));
            }
        }
        j += 1;
    }
    Err(ChemistryError::InvalidSyntax(
        "unclosed '(' in modification tag".to_string(),
    ))
}

fn numeric_mass_tolerance(raw: &str) -> f64 {
    let decimals = raw
        .split_once('.')
        .map(|(_, frac)| {
            frac.bytes()
                .take_while(|b| b.is_ascii_digit())
                .count()
                .min(6)
        })
        .unwrap_or(0);
    (10f64.powi(-(decimals as i32)) * 1.5).clamp(1e-4, 0.05)
}

fn canonical_mod_short_name(tag: &str, origin: Option<char>) -> String {
    let trimmed = tag.trim();
    if let Some((base, _)) = trimmed.split_once(" (") {
        if base == "Phospho" || base == "PhosphoDecoy" {
            return base.to_string();
        }
    }
    if trimmed == "PhosphoDecoy" || trimmed == "Phospho" {
        return trimmed.to_string();
    }
    let db = ModDb::global();
    if let Some(entry) = db.lookup(trimmed, origin) {
        if !entry.short_name.is_empty() {
            return entry.short_name.clone();
        }
    }
    if trimmed.starts_with('+') || trimmed.starts_with('-') {
        if let Ok(delta) = trimmed.parse::<f64>() {
            if delta.is_finite() {
                let tol = numeric_mass_tolerance(trimmed);
                if let Some(entry) = db.lookup_by_mass_delta(delta, origin, tol) {
                    if !entry.short_name.is_empty() && entry.unimod_num != Some(99913) {
                        return entry.short_name.clone();
                    }
                }
            }
        }
    } else if trimmed.contains('.') {
        if let (Some(aa), Ok(abs_mass)) = (origin, trimmed.parse::<f64>()) {
            if abs_mass.is_finite() {
                if let Some(res_mass) = residue_internal_mass(aa as u8) {
                    let delta = abs_mass - res_mass;
                    let tol = numeric_mass_tolerance(trimmed);
                    if let Some(entry) = db.lookup_by_mass_delta(delta, origin, tol) {
                        if !entry.short_name.is_empty() && entry.unimod_num != Some(99913) {
                            return entry.short_name.clone();
                        }
                    }
                }
            }
        }
    }
    trimmed.to_string()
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

        let seq = PeptideSequence::parse(pf).unwrap();
        assert_eq!(seq.unmodified_string(), "EYRLKQVSTAK");
        assert_eq!(seq.nterm_mod.as_deref(), Some("Acetyl"));
        assert_eq!(seq.residue_mods[1].as_deref(), Some("Phospho"));
        assert_eq!(seq.residue_mods[7].as_deref(), Some("Phospho"));
        assert_eq!(seq.to_openms_string(), oms);
        assert_eq!(seq.to_proforma_unimod(), pf);

        // Matches rep1 psms.parquet calculated_mz = 762.846593567721
        let mz = seq.precursor_mz(2).unwrap();
        assert!((mz - 762.846593567721).abs() < 1e-4, "got {mz}");
    }

    #[test]
    fn test_phospho_decoy_mapping() {
        let seq = PeptideSequence::from_openms("ESKA(PhosphoDecoy)SPR").unwrap();
        assert_eq!(seq.to_proforma_unimod(), "ESKA[UNIMOD:99913]SPR");
        let db = ModDb::global();
        let m = db.diff_mono_mass("PhosphoDecoy", Some('A')).unwrap();
        assert!((m - 79.966331).abs() < 1e-6);
    }

    #[test]
    fn test_idparquet_modifications_format() {
        let seq = PeptideSequence::parse("[UNIMOD:1]-ESKS[UNIMOD:21]SPRPTAEK").unwrap();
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
