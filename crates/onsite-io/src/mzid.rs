//! Pure-Rust PSI `mzIdentML` (1.1 / 1.2) reader and writer without PyOpenMS.
//!
//! Implements PSI-mzIdentML target/decoy shared-peptide semantics, custom score-type
//! round-trip hints, neutral-loss CV filtering, terminal modification specificity rules,
//! and XML 1.0 control-character and non-finite float sanitization.

mod read;
mod write;

pub use read::read_mzid;
pub use write::write_mzid;

use quick_xml::events::BytesStart;
use thiserror::Error;

pub(crate) const META_SCORE_TYPE_HINT: &str = "onsite:score_type";
pub(crate) const META_HSB_HINT: &str = "onsite:higher_score_better";

#[derive(Debug, Error)]
pub enum MzidError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("XML parse error: {0}")]
    Xml(#[from] quick_xml::Error),
    #[error("invalid or truncated mzIdentML: {0}")]
    InvalidMzid(String),
    #[error("UTF-8 decode error: {0}")]
    Utf8(#[from] std::str::Utf8Error),
}

pub(crate) fn attr_str(e: &BytesStart<'_>, name: &[u8]) -> Option<String> {
    for attr in e.attributes().flatten() {
        if attr.key.as_ref().as_bytes() == name {
            if let Ok(v) = attr.normalized_value(quick_xml::XmlVersion::Explicit1_0) {
                return Some(v.into_owned());
            }
        }
    }
    None
}

pub(crate) fn parse_bool(s: &str, default: bool) -> bool {
    match s.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" => true,
        "false" | "0" | "no" => false,
        _ => default,
    }
}

pub(crate) fn map_mzid_userparam_type(unit_or_type: Option<&str>) -> &'static str {
    match unit_or_type
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "xsd:double" | "xsd:float" | "double" | "float" => "double",
        "xsd:integer" | "xsd:int" | "xsd:long" | "int" | "integer" => "int",
        _ => "string",
    }
}

pub(crate) fn to_mzid_xsd_type(vtype: &str) -> &'static str {
    match vtype.trim().to_ascii_lowercase().as_str() {
        "double" | "float" => "xsd:double",
        "int" | "integer" => "xsd:integer",
        _ => "xsd:string",
    }
}

/// Map known PSI-MS PSM score CV accessions to `(canonical_name, higher_is_better, priority, is_pep)`.
/// Lower priority number wins as the primary PSM score.
pub(crate) fn classify_score_cv(accession: &str) -> Option<(&'static str, bool, u8, bool)> {
    match accession {
        "MS:1001493" => Some(("Posterior Error Probability", false, 1, true)),
        "MS:1002056" => Some(("MS-GF:PEP", false, 3, true)),
        "MS:1001491" => Some(("percolator:Q value", false, 2, false)),
        "MS:1002354" => Some(("PSM-level q-value", false, 2, false)),
        "MS:1002052" => Some(("SpecEValue", false, 2, false)),
        "MS:1002053" => Some(("EValue", false, 3, false)),
        "MS:1002257" => Some(("Comet:expectation value", false, 2, false)),
        "MS:1001172" => Some(("Mascot:expectation value", false, 2, false)),
        "MS:1001330" => Some(("X!Tandem:expect", false, 2, false)),
        "MS:1001492" => Some(("percolator:score", true, 3, false)),
        "MS:1001171" => Some(("Mascot:score", true, 3, false)),
        "MS:1001331" => Some(("X!Tandem:hyperscore", true, 3, false)),
        "MS:1002049" => Some(("MS-GF:RawScore", true, 4, false)),
        "MS:1001155" => Some(("SEQUEST:xcorr", true, 4, false)),
        "MS:1002252" => Some(("COMET:xcorr", true, 4, false)),
        "MS:1001143" => Some(("PSM-level search engine specific statistic", true, 5, false)),
        _ => None,
    }
}

pub(crate) fn score_type_to_cv(score_type: &str) -> (&'static str, &'static str) {
    let lc = score_type.trim().to_ascii_lowercase();
    if lc.contains("posterior error probability") || lc == "percolator:pep" || lc == "pep" {
        ("MS:1001493", "percolator:PEP")
    } else if lc == "ms-gf:pep" || lc == "msgf:pep" {
        ("MS:1002056", "MS-GF:PEP")
    } else if lc.contains("percolator") && lc.contains("q") {
        ("MS:1001491", "percolator:Q value")
    } else if lc.contains("q-value") || lc.contains("q_value") || lc == "qvalue" {
        ("MS:1002354", "PSM-level q-value")
    } else if lc.contains("specevalue") {
        ("MS:1002052", "MS-GF:SpecEValue")
    } else if lc.contains("evalue") || lc.contains("e-value") {
        ("MS:1002053", "MS-GF:EValue")
    } else if lc.contains("comet") && lc.contains("expect") {
        ("MS:1002257", "Comet:expectation value")
    } else if lc.contains("sequest") && lc.contains("xcorr") {
        ("MS:1001155", "SEQUEST:xcorr")
    } else if lc.contains("xcorr") {
        ("MS:1002252", "Comet:xcorr")
    } else if lc.contains("mascot") && lc.contains("expect") {
        ("MS:1001172", "Mascot:expectation value")
    } else if lc.contains("mascot") {
        ("MS:1001171", "Mascot:score")
    } else if lc.contains("tandem") && lc.contains("expect") {
        ("MS:1001330", "X!Tandem:expect")
    } else if lc.contains("hyperscore") {
        ("MS:1001331", "X!Tandem:hyperscore")
    } else if lc.contains("rawscore") {
        ("MS:1002049", "MS-GF:RawScore")
    } else if lc.contains("percolator") && lc.contains("score") {
        ("MS:1001492", "percolator:score")
    } else {
        ("MS:1001143", "PSM-level search engine specific statistic")
    }
}

pub(crate) fn parse_rt_seconds(value: &str, unit_acc: &str, unit_name: &str) -> Option<f64> {
    let mut rt = value.parse::<f64>().ok()?;
    if !rt.is_finite() {
        return None;
    }
    let unit_lc = unit_name.to_ascii_lowercase();
    if unit_acc == "UO:0000031" || unit_lc.contains("minute") {
        rt *= 60.0;
    } else if unit_acc == "UO:0000028" || unit_lc.contains("millisecond") {
        rt /= 1000.0;
    } else if unit_acc == "UO:0000032" || unit_lc.contains("hour") {
        rt *= 3600.0;
    }
    Some(rt)
}
