//! Pure-Rust OpenMS `idXML` (v1.5) reader and writer without PyOpenMS.
//!
//! Supports multi-run `PH_*` scoping, decoy `ProteinHit` preservation, `*List` UserParam
//! round-tripping, and XML 1.0 control-character and non-finite float sanitization.

mod read;
mod write;

pub use read::read_idxml;
pub use write::write_idxml;

use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use quick_xml::escape::escape;
use quick_xml::events::BytesStart;
use thiserror::Error;

use crate::mzml::extract_scan_number;

static XML_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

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

/// Create a unique sibling temporary file in the target directory for atomic XML replacement.
pub(crate) fn create_xml_temp_file(dest: &Path) -> Result<(PathBuf, File), std::io::Error> {
    let parent = match dest.parent() {
        Some(p) if !p.as_os_str().is_empty() => {
            fs::create_dir_all(p)?;
            p
        }
        _ => Path::new("."),
    };
    let stem = dest
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("output.xml");
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = XML_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = parent.join(format!(".{stem}.tmp.{pid}.{seq}"));
        match OpenOptions::new().write(true).create_new(true).open(&tmp) {
            Ok(f) => return Ok((tmp, f)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        format!("could not create temporary file for {}", dest.display()),
    ))
}

/// Strip XML 1.0 illegal control characters, escape XML metacharacters, and encode tabs/newlines
/// as numeric character references so XML 1.0 attribute normalization preserves whitespace verbatim.
pub(crate) fn clean_xml_escape(s: &str) -> String {
    let cleaned: String = s
        .chars()
        .filter(|&c| {
            let cp = c as u32;
            cp == 0x09 || cp == 0x0A || cp == 0x0D || (cp >= 0x20 && cp != 0xFFFE && cp != 0xFFFF)
        })
        .collect();
    let escaped = escape(&cleaned);
    let mut out = String::with_capacity(escaped.len());
    for ch in escaped.chars() {
        match ch {
            '\t' => out.push_str("&#9;"),
            '\n' => out.push_str("&#10;"),
            '\r' => out.push_str("&#13;"),
            _ => out.push(ch),
        }
    }
    out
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
