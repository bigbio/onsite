//! I/O-agnostic PSM and metadata types shared across all localization algorithms.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetaValue {
    pub name: String,
    pub value: String,
    pub value_type: String,
}

impl MetaValue {
    pub fn string(name: impl Into<String>, value: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            value: value.into(),
            value_type: "string".to_string(),
        }
    }

    pub fn double(name: impl Into<String>, value: f64) -> Self {
        Self {
            name: name.into(),
            value: format_py_float(value),
            value_type: "double".to_string(),
        }
    }

    pub fn int(name: impl Into<String>, value: i64) -> Self {
        Self {
            name: name.into(),
            value: value.to_string(),
            value_type: "string".to_string(),
        }
    }
}

pub fn format_py_float(v: f64) -> String {
    if v.is_nan() {
        return "nan".to_string();
    }
    if v.is_infinite() {
        return if v.is_sign_positive() { "inf" } else { "-inf" }.to_string();
    }
    let abs = v.abs();
    if abs != 0.0 && !(1e-4..1e16).contains(&abs) {
        let sci = format!("{v:e}");
        if let Some((mant, exp_str)) = sci.split_once('e') {
            if let Ok(exp) = exp_str.parse::<i32>() {
                let sign = if exp < 0 { '-' } else { '+' };
                return format!("{mant}e{sign}{:02}", exp.unsigned_abs());
            }
        }
    }
    let s = format!("{v}");
    if !s.contains('.') && !s.contains('e') && !s.contains('E') {
        format!("{s}.0")
    } else {
        s
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModPosition {
    pub position: String,
    pub scores: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModificationEntry {
    pub name: String,
    pub accession: String,
    pub positions: Vec<ModPosition>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdditionalScore {
    pub score_name: String,
    pub score_value: f64,
    pub higher_better: Option<bool>,
}

/// One competing interpretation of a modification at one position, with the fields of the QPX
/// `modification_candidates` struct: `position` is 1-based for residues (0 N-term, length + 1
/// C-term), `probability` is P(modification at this position | identification), `assigned` is
/// true where the peptidoform places it, and candidates sharing `alternative_group` exclude
/// each other.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModificationCandidate {
    pub position: i32,
    pub amino_acid: Option<String>,
    pub name: String,
    pub accession: Option<String>,
    pub mass_delta: Option<f64>,
    pub probability: Option<f64>,
    pub assigned: bool,
    pub alternative_group: Option<i32>,
    pub scores: Vec<AdditionalScore>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProteinEvidence {
    pub accession: String,
    pub aa_before: String,
    pub aa_after: String,
    pub start: i32,
    pub end: i32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProteinRecord {
    pub accession: String,
    pub score: f64,
    pub rank: i32,
    pub sequence: String,
    pub description: String,
    pub is_decoy: bool,
    pub run_identifier: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PsmRecord {
    pub row_index: usize,
    pub sequence: String,
    pub peptidoform: String,
    pub modifications: Vec<ModificationEntry>,
    pub precursor_charge: i32,
    pub posterior_error_probability: f64,
    pub is_decoy: bool,
    pub calculated_mz: f64,
    pub observed_mz: f64,
    pub reference_file_name: String,
    pub scan: i32,
    pub rt: f64,
    pub spectrum_reference: String,
    pub score: f64,
    pub score_type: String,
    pub higher_score_better: bool,
    pub hit_index: i32,
    #[serde(default)]
    pub search_rank: Option<i32>,
    pub peptide_identification_index: i32,
    pub psm_metavalues: Vec<MetaValue>,
    pub spectrum_metavalues: Vec<MetaValue>,
    pub run_identifier: String,
    pub additional_scores: Vec<AdditionalScore>,
    #[serde(default)]
    pub protein_accessions: Vec<ProteinEvidence>,
}

impl PsmRecord {
    pub fn get_meta(&self, name: &str) -> Option<&str> {
        self.psm_metavalues
            .iter()
            .rev()
            .find(|m| m.name == name)
            .map(|m| m.value.as_str())
    }

    pub fn replace_managed_metas(&mut self, managed: &[&str], new_metas: Vec<MetaValue>) {
        self.psm_metavalues.retain(|m| {
            !managed.iter().any(|&p| {
                if p.ends_with('_') {
                    m.name.starts_with(p)
                } else {
                    m.name == p
                }
            })
        });
        self.psm_metavalues.extend(new_metas);
    }
}

pub fn format_py_site_dict(map: &std::collections::BTreeMap<usize, f64>) -> String {
    let mut s = String::from("{");
    for (i, (k, v)) in map.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&k.to_string());
        s.push_str(": ");
        s.push_str(&format_py_float(*v));
    }
    s.push('}');
    s
}

pub fn parse_py_site_dict(raw: &str) -> Option<std::collections::HashMap<usize, f64>> {
    let trimmed = raw.trim();
    let inner = trimmed.strip_prefix('{')?.strip_suffix('}')?.trim();
    let mut map = std::collections::HashMap::new();
    if inner.is_empty() {
        return Some(map);
    }
    for pair in inner.split(',') {
        if pair.trim().is_empty() {
            continue;
        }
        let (k_str, v_str) = pair.split_once(':')?;
        let k = k_str
            .trim()
            .trim_matches(|c| c == '\'' || c == '"')
            .parse::<usize>()
            .ok()?;
        let v = v_str.trim().parse::<f64>().ok()?;
        if !v.is_finite() {
            return None;
        }
        map.insert(k, v);
    }
    Some(map)
}
