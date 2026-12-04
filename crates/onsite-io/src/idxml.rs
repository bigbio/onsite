//! Pure-Rust OpenMS `idXML` (v1.5) reader and writer without PyOpenMS.
//!
//! Supports multi-run `PH_*` scoping, decoy `ProteinHit` preservation, `*List` UserParam
//! round-tripping, and XML 1.0 control-character and non-finite float sanitization.

mod read;
mod write;

pub use read::read_idxml;
pub use write::write_idxml;

use quick_xml::escape::escape;
use quick_xml::events::BytesStart;
use thiserror::Error;

use crate::mzml::extract_scan_number;

#[derive(Debug, Error)]
pub enum IdXmlError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("XML parse error: {0}")]
    Xml(#[from] quick_xml::Error),
    #[error("invalid or truncated idXML: {0}")]
    InvalidIdXml(String),
    #[error("UTF-8 decode error: {0}")]
    Utf8(#[from] std::str::Utf8Error),
}

/// Strip XML 1.0 illegal control characters and escape XML entities for safe emission.
pub(crate) fn clean_xml_escape(s: &str) -> String {
    let cleaned: String = s
        .chars()
        .filter(|&c| {
            let cp = c as u32;
            cp == 0x09 || cp == 0x0A || cp == 0x0D || (cp >= 0x20 && cp != 0xFFFE && cp != 0xFFFF)
        })
        .collect();
    escape(&cleaned).into_owned()
}

/// Replace non-finite floats with `0.0` before XML serialization.
pub(crate) fn sanitize_xml_float(v: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

/// Replace non-finite float strings with `"0.0"` before XML serialization.
pub(crate) fn sanitize_float_str(s: &str) -> String {
    match s.trim().parse::<f64>() {
        Ok(v) if v.is_finite() => s.trim().to_string(),
        _ => "0.0".to_string(),
    }
}

/// Extract scan number from spectrum reference, defaulting to `-1` when absent.
pub(crate) fn extract_scan_strict(spec_ref: &str) -> i32 {
    extract_scan_number(spec_ref).unwrap_or(-1)
}

pub(crate) fn attr_str(e: &BytesStart<'_>, name: &[u8]) -> Option<String> {
    for attr in e.attributes().flatten() {
        if attr.key.as_ref() == name {
            if let Ok(v) = attr.unescape_value() {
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

pub(crate) fn map_idxml_param_type(t: &str) -> &'static str {
    match t.trim().to_ascii_lowercase().as_str() {
        "float" | "double" => "double",
        "int" | "integer" => "int",
        "intlist" => "intList",
        "floatlist" => "floatList",
        "stringlist" => "stringList",
        _ => "string",
    }
}

pub(crate) fn to_idxml_param_type(t: &str) -> &'static str {
    match t.trim().to_ascii_lowercase().as_str() {
        "float" | "double" => "float",
        "int" | "integer" => "int",
        "intlist" => "intList",
        "floatlist" => "floatList",
        "stringlist" => "stringList",
        _ => "string",
    }
}

pub(crate) fn sanitize_flank_token(s: &str) -> String {
    let t = s.trim();
    if t.is_empty() {
        return "X".to_string();
    }
    let ch = t.chars().find(|c| !c.is_whitespace()).unwrap_or('X');
    ch.to_string()
}
