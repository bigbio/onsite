//! Fast pure-Rust streaming mzML reader with parallel binary array decoding and SpectrumLookup.
//!
//! Hardened against adversarial inputs:
//! - Supports `<referenceableParamGroup>` / `<referenceableParamGroupRef>`
//! - Handles line-wrapped base64 `<binary>` streams
//! - Rejects unsupported MS-Numpress / integer encodings instead of returning silent garbage
//! - Enforces a bounded zlib decompression ceiling to prevent zip-bomb OOMs
//! - Rejects truncated or non-mzML files and filters non-finite peaks
//! - Prevents MS1 spectra from shadowing MS2 spectra on shared scan numbers

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use base64::Engine;
use flate2::read::ZlibDecoder;
use onsite_core::spectrum::{Peak, Spectrum};
use quick_xml::events::{BytesStart, Event};
use quick_xml::Reader;
use rayon::prelude::*;
use thiserror::Error;

/// Maximum decompressed size permitted for a single binary array (64 MiB = 8M f64 peaks).
const MAX_ARRAY_BYTES: u64 = 64 * 1024 * 1024;
/// Number of spectra buffered before dispatching a parallel base64+zlib decode batch.
const DECODE_BATCH_SIZE: usize = 512;

#[derive(Debug, Error)]
pub enum MzmlError {
    #[error("I/O error reading mzML: {0}")]
    Io(#[from] std::io::Error),
    #[error("XML parse error: {0}")]
    Xml(#[from] quick_xml::Error),
    #[error("invalid or truncated mzML: {0}")]
    InvalidMzml(String),
    #[error("base64 decode error: {0}")]
    Base64(#[from] base64::DecodeError),
    #[error("unsupported binary encoding: {0}")]
    UnsupportedEncoding(String),
    #[error("decompressed binary array exceeds safety limit ({0} bytes)")]
    ArrayTooLarge(u64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArrayKind {
    Unknown,
    Mz,
    Intensity,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FloatPrecision {
    F32,
    F64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Compression {
    None,
    Zlib,
}

#[derive(Debug, Clone)]
struct CvParamEntry {
    accession: String,
    value: String,
    unit_acc: String,
    unit_name: String,
}

struct RawBinaryArray {
    kind: ArrayKind,
    precision: FloatPrecision,
    compression: Compression,
    unsupported_encoding: Option<String>,
    b64: Vec<u8>,
}

struct RawSpectrum {
    native_id: String,
    ms_level: u8,
    rt_seconds: f64,
    precursor_mz: Option<f64>,
    precursor_charge: Option<i32>,
    mz_array: Option<RawBinaryArray>,
    int_array: Option<RawBinaryArray>,
    unsupported_encoding: Option<String>,
}

/// Indexed collection of spectra loaded from an mzML file.
#[derive(Debug, Clone)]
pub struct SpectrumStore {
    spectra: Vec<Spectrum>,
    by_scan: HashMap<i32, usize>,
    by_native_id: HashMap<String, usize>,
}

fn parse_cv_param(e: &BytesStart<'_>) -> CvParamEntry {
    let mut accession = String::new();
    let mut value = String::new();
    let mut unit_acc = String::new();
    let mut unit_name = String::new();

    for attr in e.attributes().flatten() {
        let Ok(v) = attr.normalized_value(quick_xml::XmlVersion::Explicit1_0) else {
            continue;
        };
        match attr.key.as_ref() {
            "accession" => accession = v.into_owned(),
            "value" => value = v.into_owned(),
            "unitAccession" => unit_acc = v.into_owned(),
            "unitName" => unit_name = v.into_owned(),
            _ => {}
        }
    }
    CvParamEntry {
        accession,
        value,
        unit_acc,
        unit_name,
    }
}

fn attr_unescaped(e: &BytesStart<'_>, name: &[u8]) -> Option<String> {
    for attr in e.attributes().flatten() {
        if attr.key.as_ref().as_bytes() == name {
            if let Ok(v) = attr.normalized_value(quick_xml::XmlVersion::Explicit1_0) {
                return Some(v.into_owned());
            }
        }
    }
    None
}

impl SpectrumStore {
    /// Load an mzML file. If `ms_level_filter` is `Some(2)`, only MS2 spectra are decoded
    /// and retained in the store (streaming in bounded batches to cap peak RSS).
    pub fn from_mzml<P: AsRef<Path>>(
        path: P,
        ms_level_filter: Option<u8>,
    ) -> Result<Self, MzmlError> {
        let spectra = read_and_decode_mzml_spectra(path.as_ref(), ms_level_filter)?;
        Ok(index_spectra(spectra, ms_level_filter))
    }

    pub fn spectra(&self) -> &[Spectrum] {
        &self.spectra
    }

    pub fn len(&self) -> usize {
        self.spectra.len()
    }

    pub fn is_empty(&self) -> bool {
        self.spectra.is_empty()
    }

    pub fn find_by_scan(&self, scan: i32) -> Option<&Spectrum> {
        self.by_scan.get(&scan).map(|&idx| &self.spectra[idx])
    }

    pub fn find_by_native_id(&self, native_id: &str) -> Option<&Spectrum> {
        self.by_native_id
            .get(native_id)
            .map(|&idx| &self.spectra[idx])
    }

    /// Resolve a spectrum by exact `spectrum_reference`, then `scan` number, then
    /// parsing `scan=`/`spectrum=`/`index=` from `spectrum_reference`.
    pub fn find_spectrum(&self, spectrum_ref: &str, scan: i32) -> Option<&Spectrum> {
        if !spectrum_ref.is_empty() {
            if let Some(s) = self.find_by_native_id(spectrum_ref) {
                return Some(s);
            }
        }
        if scan >= 0 {
            if let Some(s) = self.find_by_scan(scan) {
                return Some(s);
            }
        }
        if let Some(sc) = extract_scan_number(spectrum_ref) {
            if let Some(s) = self.find_by_scan(sc) {
                return Some(s);
            }
        }
        None
    }
}

fn apply_cv_param(
    cv: &CvParamEntry,
    spec: Option<&mut RawSpectrum>,
    bin: Option<&mut RawBinaryArray>,
    in_binary_array: bool,
    in_selected_ion: bool,
) {
    if in_binary_array {
        if let Some(b) = bin {
            match cv.accession.as_str() {
                "MS:1000514" => b.kind = ArrayKind::Mz,
                "MS:1000515" => b.kind = ArrayKind::Intensity,
                "MS:1000521" => b.precision = FloatPrecision::F32,
                "MS:1000523" => b.precision = FloatPrecision::F64,
                "MS:1000574" => b.compression = Compression::Zlib,
                "MS:1000576" => b.compression = Compression::None,
                "MS:1002312" | "MS:1002313" | "MS:1002314" | "MS:1002746" | "MS:1002747"
                | "MS:1002748" | "MS:1003088" | "MS:1003089" | "MS:1003090" | "MS:1003780"
                | "MS:1003781" | "MS:1003782" | "MS:1003783" | "MS:1003784" | "MS:1003785"
                | "MS:1003786" | "MS:1003787" | "MS:1003788" | "MS:1003789" | "MS:1000519"
                | "MS:1000520" | "MS:1000522" => {
                    b.unsupported_encoding = Some(cv.accession.clone());
                }
                _ => {}
            }
        }
        return;
    }

    if let Some(s) = spec {
        match cv.accession.as_str() {
            "MS:1000511" => {
                if let Ok(lvl) = cv.value.parse::<u8>() {
                    s.ms_level = lvl;
                }
            }
            "MS:1000016" => {
                if let Ok(rt) = cv.value.parse::<f64>() {
                    if rt.is_finite() {
                        let unit_lc = cv.unit_name.to_ascii_lowercase();
                        s.rt_seconds = if cv.unit_acc == "UO:0000031" || unit_lc.contains("minute")
                        {
                            rt * 60.0
                        } else if cv.unit_acc == "UO:0000028" || unit_lc.contains("millisecond") {
                            rt / 1000.0
                        } else if cv.unit_acc == "UO:0000032" || unit_lc.contains("hour") {
                            rt * 3600.0
                        } else {
                            rt
                        };
                    }
                }
            }
            "MS:1000744" if in_selected_ion && s.precursor_mz.is_none() => {
                if let Ok(mz) = cv.value.parse::<f64>() {
                    if mz.is_finite() && mz > 0.0 {
                        s.precursor_mz = Some(mz);
                    }
                }
            }
            "MS:1000041" if in_selected_ion && s.precursor_charge.is_none() => {
                if let Ok(z) = cv.value.parse::<i32>() {
                    if z > 0 {
                        s.precursor_charge = Some(z);
                    }
                }
            }
            _ => {}
        }
    }
}

fn decode_binary_bytes(arr: &RawBinaryArray) -> Result<Vec<u8>, MzmlError> {
    if let Some(ref enc) = arr.unsupported_encoding {
        return Err(MzmlError::UnsupportedEncoding(enc.clone()));
    }
    let raw_bytes = base64::engine::general_purpose::STANDARD.decode(&arr.b64)?;
    match arr.compression {
        Compression::None => {
            if raw_bytes.len() as u64 > MAX_ARRAY_BYTES {
                return Err(MzmlError::ArrayTooLarge(MAX_ARRAY_BYTES));
            }
            Ok(raw_bytes)
        }
        Compression::Zlib => {
            let dec = ZlibDecoder::new(raw_bytes.as_slice());
            let mut limited = dec.take(MAX_ARRAY_BYTES + 1);
            let mut out = Vec::with_capacity(raw_bytes.len().saturating_mul(2).min(1024 * 1024));
            limited.read_to_end(&mut out)?;
            if out.len() as u64 > MAX_ARRAY_BYTES {
                return Err(MzmlError::ArrayTooLarge(MAX_ARRAY_BYTES));
            }
            Ok(out)
        }
    }
}

fn byte_array_len(bytes: &[u8], precision: FloatPrecision) -> Result<usize, MzmlError> {
    match precision {
        FloatPrecision::F64 => {
            if !bytes.len().is_multiple_of(8) {
                return Err(MzmlError::InvalidMzml(format!(
                    "truncated 64-bit binary array ({} bytes)",
                    bytes.len()
                )));
            }
            Ok(bytes.len() / 8)
        }
        FloatPrecision::F32 => {
            if !bytes.len().is_multiple_of(4) {
                return Err(MzmlError::InvalidMzml(format!(
                    "truncated 32-bit binary array ({} bytes)",
                    bytes.len()
                )));
            }
            Ok(bytes.len() / 4)
        }
    }
}

#[inline]
fn read_float_at(bytes: &[u8], idx: usize, precision: FloatPrecision) -> f64 {
    match precision {
        FloatPrecision::F64 => {
            let o = idx * 8;
            f64::from_le_bytes([
                bytes[o],
                bytes[o + 1],
                bytes[o + 2],
                bytes[o + 3],
                bytes[o + 4],
                bytes[o + 5],
                bytes[o + 6],
                bytes[o + 7],
            ])
        }
        FloatPrecision::F32 => {
            let o = idx * 4;
            f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]) as f64
        }
    }
}

fn flush_decode_batch(
    batch: &mut Vec<RawSpectrum>,
    ms_level_filter: Option<u8>,
    out: &mut Vec<Spectrum>,
) -> Result<(), MzmlError> {
    if batch.is_empty() {
        return Ok(());
    }
    let work = std::mem::replace(batch, Vec::with_capacity(DECODE_BATCH_SIZE));
    let decoded: Result<Vec<Spectrum>, MzmlError> = work
        .into_par_iter()
        .map(|raw| decode_raw_spectrum(raw, ms_level_filter))
        .collect();
    out.extend(decoded?);
    Ok(())
}

fn read_and_decode_mzml_spectra(
    path: &Path,
    ms_level_filter: Option<u8>,
) -> Result<Vec<Spectrum>, MzmlError> {
    let file = File::open(path)?;
    let mut reader = Reader::from_reader(BufReader::with_capacity(256 * 1024, file));
    reader.config_mut().trim_text(true);

    let mut buf = Vec::with_capacity(64 * 1024);
    let mut raw_batch: Vec<RawSpectrum> = Vec::with_capacity(DECODE_BATCH_SIZE);
    let mut decoded_spectra: Vec<Spectrum> = Vec::with_capacity(4096);
    let mut param_groups: HashMap<String, Vec<CvParamEntry>> = HashMap::new();

    let mut saw_root = false;
    let mut saw_root_close = false;
    let mut open_depth: usize = 0;
    let mut cur_param_group: Option<(String, Vec<CvParamEntry>)> = None;
    let mut in_spectrum = false;
    let mut in_binary_array = false;
    let mut in_binary = false;
    let mut in_selected_ion = false;
    let mut cur_spec: Option<RawSpectrum> = None;
    let mut cur_bin: Option<RawBinaryArray> = None;

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(ref e)) => {
                open_depth += 1;
                match e.local_name().as_ref() {
                    "mzML" | "indexedmzML" => saw_root = true,
                    "referenceableParamGroup" => {
                        if let Some(id) = attr_unescaped(e, b"id") {
                            cur_param_group = Some((id, Vec::new()));
                        }
                    }
                    "spectrum" => {
                        in_spectrum = true;
                        let native_id = attr_unescaped(e, b"id").unwrap_or_default();
                        cur_spec = Some(RawSpectrum {
                            native_id,
                            ms_level: 0,
                            rt_seconds: 0.0,
                            precursor_mz: None,
                            precursor_charge: None,
                            mz_array: None,
                            int_array: None,
                            unsupported_encoding: None,
                        });
                    }
                    "selectedIon" if in_spectrum => in_selected_ion = true,
                    "binaryDataArray" if in_spectrum => {
                        in_binary_array = true;
                        cur_bin = Some(RawBinaryArray {
                            kind: ArrayKind::Unknown,
                            precision: FloatPrecision::F64,
                            compression: Compression::None,
                            unsupported_encoding: None,
                            b64: Vec::new(),
                        });
                    }
                    "binary" if in_binary_array => in_binary = true,
                    "cvParam" => handle_cv_param_element(
                        e,
                        &mut cur_param_group,
                        in_spectrum,
                        cur_spec.as_mut(),
                        cur_bin.as_mut(),
                        in_binary_array,
                        in_selected_ion,
                    ),
                    "referenceableParamGroupRef" if in_spectrum => handle_param_group_ref(
                        e,
                        &param_groups,
                        cur_spec.as_mut(),
                        cur_bin.as_mut(),
                        in_binary_array,
                        in_selected_ion,
                    ),
                    _ => {}
                }
            }
            Ok(Event::Empty(ref e)) => match e.local_name().as_ref() {
                "mzML" | "indexedmzML" => {
                    saw_root = true;
                    saw_root_close = true;
                }
                "cvParam" => handle_cv_param_element(
                    e,
                    &mut cur_param_group,
                    in_spectrum,
                    cur_spec.as_mut(),
                    cur_bin.as_mut(),
                    in_binary_array,
                    in_selected_ion,
                ),
                "referenceableParamGroupRef" if in_spectrum => handle_param_group_ref(
                    e,
                    &param_groups,
                    cur_spec.as_mut(),
                    cur_bin.as_mut(),
                    in_binary_array,
                    in_selected_ion,
                ),
                _ => {}
            },
            Ok(Event::Text(e)) if in_binary => {
                append_binary_payload(
                    e.as_ref().as_bytes(),
                    cur_spec.as_ref(),
                    cur_bin.as_mut(),
                    ms_level_filter,
                );
            }
            Ok(Event::CData(e)) if in_binary => {
                append_binary_payload(
                    e.as_ref().as_bytes(),
                    cur_spec.as_ref(),
                    cur_bin.as_mut(),
                    ms_level_filter,
                );
            }
            Ok(Event::End(ref e)) => {
                open_depth = open_depth.saturating_sub(1);
                match e.local_name().as_ref() {
                    "mzML" | "indexedmzML" => {
                        if open_depth == 0 {
                            saw_root_close = true;
                        }
                    }
                    "referenceableParamGroup" => {
                        if let Some((id, list)) = cur_param_group.take() {
                            param_groups.insert(id, list);
                        }
                    }
                    "binary" => in_binary = false,
                    "binaryDataArray" => {
                        in_binary_array = false;
                        if let (Some(spec), Some(bin)) = (cur_spec.as_mut(), cur_bin.take()) {
                            if matches!(bin.kind, ArrayKind::Mz | ArrayKind::Intensity) {
                                if let Some(ref enc) = bin.unsupported_encoding {
                                    if spec.unsupported_encoding.is_none() {
                                        spec.unsupported_encoding = Some(enc.clone());
                                    }
                                }
                            }
                            match bin.kind {
                                ArrayKind::Mz => spec.mz_array = Some(bin),
                                ArrayKind::Intensity => spec.int_array = Some(bin),
                                ArrayKind::Unknown => {}
                            }
                        }
                    }
                    "selectedIon" => in_selected_ion = false,
                    "spectrum" => {
                        in_spectrum = false;
                        in_binary_array = false;
                        in_binary = false;
                        in_selected_ion = false;
                        if let Some(spec) = cur_spec.take() {
                            let keep = ms_level_filter
                                .map(|lvl| spec.ms_level == lvl)
                                .unwrap_or(true);
                            if keep {
                                raw_batch.push(spec);
                                if raw_batch.len() >= DECODE_BATCH_SIZE {
                                    flush_decode_batch(
                                        &mut raw_batch,
                                        ms_level_filter,
                                        &mut decoded_spectra,
                                    )?;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            Ok(Event::Eof) => break,
            Err(e) => return Err(MzmlError::Xml(e)),
            _ => {}
        }
        buf.clear();
    }

    if !saw_root {
        return Err(MzmlError::InvalidMzml(
            "missing <mzML> or <indexedmzML> root element".to_string(),
        ));
    }
    if !saw_root_close
        || open_depth != 0
        || cur_spec.is_some()
        || cur_bin.is_some()
        || cur_param_group.is_some()
    {
        return Err(MzmlError::InvalidMzml(
            "unexpected EOF inside unclosed XML element".to_string(),
        ));
    }
    flush_decode_batch(&mut raw_batch, ms_level_filter, &mut decoded_spectra)?;
    Ok(decoded_spectra)
}

fn append_binary_payload(
    bytes: &[u8],
    cur_spec: Option<&RawSpectrum>,
    cur_bin: Option<&mut RawBinaryArray>,
    ms_level_filter: Option<u8>,
) {
    if let Some(spec) = cur_spec {
        let want_decode = ms_level_filter
            .map(|lvl| spec.ms_level == lvl)
            .unwrap_or(true);
        if want_decode {
            if let Some(bin) = cur_bin {
                if matches!(bin.kind, ArrayKind::Mz | ArrayKind::Intensity) {
                    if !bytes.iter().any(|b| b.is_ascii_whitespace()) {
                        bin.b64.extend_from_slice(bytes);
                    } else {
                        bin.b64.reserve(bytes.len());
                        for &b in bytes {
                            if !b.is_ascii_whitespace() {
                                bin.b64.push(b);
                            }
                        }
                    }
                }
            }
        }
    }
}

fn apply_cv_param_zero_alloc(
    e: &BytesStart<'_>,
    spec: Option<&mut RawSpectrum>,
    bin: Option<&mut RawBinaryArray>,
    in_binary_array: bool,
    in_selected_ion: bool,
) {
    let mut acc_val: Option<std::borrow::Cow<'_, str>> = None;
    let mut val_str: Option<std::borrow::Cow<'_, str>> = None;
    let mut unit_acc: Option<std::borrow::Cow<'_, str>> = None;
    let mut unit_name: Option<std::borrow::Cow<'_, str>> = None;

    for attr in e.attributes().flatten() {
        match attr.key.as_ref() {
            "accession" => acc_val = Some(attr.value),
            "value" => val_str = Some(attr.value),
            "unitAccession" => unit_acc = Some(attr.value),
            "unitName" => unit_name = Some(attr.value),
            _ => {}
        }
    }
    let Some(acc_cow) = acc_val else {
        return;
    };
    let acc = acc_cow.as_ref();

    if in_binary_array {
        if let Some(b) = bin {
            match acc {
                "MS:1000514" => b.kind = ArrayKind::Mz,
                "MS:1000515" => b.kind = ArrayKind::Intensity,
                "MS:1000521" => b.precision = FloatPrecision::F32,
                "MS:1000523" => b.precision = FloatPrecision::F64,
                "MS:1000574" => b.compression = Compression::Zlib,
                "MS:1000576" => b.compression = Compression::None,
                "MS:1002312" | "MS:1002313" | "MS:1002314" | "MS:1002746" | "MS:1002747"
                | "MS:1002748" | "MS:1003088" | "MS:1003089" | "MS:1003090" | "MS:1003780"
                | "MS:1003781" | "MS:1003782" | "MS:1003783" | "MS:1003784" | "MS:1003785"
                | "MS:1003786" | "MS:1003787" | "MS:1003788" | "MS:1003789" | "MS:1000519"
                | "MS:1000520" | "MS:1000522" => {
                    b.unsupported_encoding = Some(acc.to_string());
                }
                _ => {}
            }
        }
        return;
    }

    if let Some(s) = spec {
        match acc {
            "MS:1000511" => {
                if let Some(vs) = val_str.as_deref() {
                    if let Ok(lvl) = vs.parse::<u8>() {
                        s.ms_level = lvl;
                    }
                }
            }
            "MS:1000016" => {
                if let Some(vs) = val_str.as_deref() {
                    if let Ok(rt) = vs.parse::<f64>() {
                        if rt.is_finite() {
                            let ua = unit_acc.as_deref().unwrap_or("");
                            let un = unit_name.as_deref().unwrap_or("");
                            s.rt_seconds = if ua == "UO:0000031"
                                || un.eq_ignore_ascii_case("minute")
                                || un.to_ascii_lowercase().contains("minute")
                            {
                                rt * 60.0
                            } else if ua == "UO:0000028"
                                || un.to_ascii_lowercase().contains("millisecond")
                            {
                                rt / 1000.0
                            } else if ua == "UO:0000032" || un.to_ascii_lowercase().contains("hour")
                            {
                                rt * 3600.0
                            } else {
                                rt
                            };
                        }
                    }
                }
            }
            "MS:1000744" if in_selected_ion && s.precursor_mz.is_none() => {
                if let Some(vs) = val_str.as_deref() {
                    if let Ok(mz) = vs.parse::<f64>() {
                        if mz.is_finite() && mz > 0.0 {
                            s.precursor_mz = Some(mz);
                        }
                    }
                }
            }
            "MS:1000041" if in_selected_ion && s.precursor_charge.is_none() => {
                if let Some(vs) = val_str.as_deref() {
                    if let Ok(z) = vs.parse::<i32>() {
                        if z > 0 {
                            s.precursor_charge = Some(z);
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

fn handle_cv_param_element(
    e: &BytesStart<'_>,
    cur_param_group: &mut Option<(String, Vec<CvParamEntry>)>,
    in_spectrum: bool,
    cur_spec: Option<&mut RawSpectrum>,
    cur_bin: Option<&mut RawBinaryArray>,
    in_binary_array: bool,
    in_selected_ion: bool,
) {
    if let Some((_, ref mut list)) = cur_param_group.as_mut() {
        list.push(parse_cv_param(e));
    } else if in_spectrum {
        apply_cv_param_zero_alloc(e, cur_spec, cur_bin, in_binary_array, in_selected_ion);
    }
}

fn handle_param_group_ref(
    e: &BytesStart<'_>,
    param_groups: &HashMap<String, Vec<CvParamEntry>>,
    mut cur_spec: Option<&mut RawSpectrum>,
    mut cur_bin: Option<&mut RawBinaryArray>,
    in_binary_array: bool,
    in_selected_ion: bool,
) {
    if let Some(r) = attr_unescaped(e, b"ref") {
        if let Some(params) = param_groups.get(&r) {
            for cv in params {
                apply_cv_param(
                    cv,
                    cur_spec.as_deref_mut(),
                    cur_bin.as_deref_mut(),
                    in_binary_array,
                    in_selected_ion,
                );
            }
        }
    }
}

fn decode_raw_spectrum(
    raw: RawSpectrum,
    ms_level_filter: Option<u8>,
) -> Result<Spectrum, MzmlError> {
    let want_decode = ms_level_filter
        .map(|lvl| raw.ms_level == lvl)
        .unwrap_or(true);
    let peaks = if want_decode {
        if let Some(enc) = raw.unsupported_encoding {
            return Err(MzmlError::UnsupportedEncoding(enc));
        }
        let (mz_bytes, mz_prec) = match raw.mz_array {
            Some(ref arr) if !arr.b64.is_empty() => (decode_binary_bytes(arr)?, arr.precision),
            _ => (Vec::new(), FloatPrecision::F64),
        };
        let (int_bytes, int_prec) = match raw.int_array {
            Some(ref arr) if !arr.b64.is_empty() => (decode_binary_bytes(arr)?, arr.precision),
            _ => (Vec::new(), FloatPrecision::F64),
        };
        let mz_len = byte_array_len(&mz_bytes, mz_prec)?;
        let int_len = byte_array_len(&int_bytes, int_prec)?;
        if mz_len != int_len {
            return Err(MzmlError::InvalidMzml(format!(
                "spectrum '{}' has mismatched m/z ({mz_len}) and intensity ({int_len}) array lengths",
                raw.native_id,
            )));
        }
        let mut peaks = Vec::with_capacity(mz_len);
        for i in 0..mz_len {
            let mz = read_float_at(&mz_bytes, i, mz_prec);
            let intensity = read_float_at(&int_bytes, i, int_prec);
            if mz.is_finite() && intensity.is_finite() && mz >= 0.0 && intensity >= 0.0 {
                peaks.push(Peak { mz, intensity });
            }
        }
        peaks
    } else {
        Vec::new()
    };

    let scan = extract_scan_number(&raw.native_id);
    Ok(Spectrum {
        native_id: raw.native_id,
        scan,
        ms_level: raw.ms_level,
        rt: raw.rt_seconds,
        precursor_mz: raw.precursor_mz,
        precursor_charge: raw.precursor_charge,
        peaks,
    })
}

fn index_spectra(spectra: Vec<Spectrum>, ms_level_filter: Option<u8>) -> SpectrumStore {
    let mut by_scan = HashMap::with_capacity(spectra.len());
    let mut by_native_id = HashMap::with_capacity(spectra.len());
    for (idx, s) in spectra.iter().enumerate() {
        let level_matches = ms_level_filter.map(|lvl| s.ms_level == lvl).unwrap_or(true);
        if let Some(sc) = s.scan {
            if level_matches {
                by_scan.entry(sc).or_insert(idx);
            }
        }
        if !s.native_id.is_empty() {
            if level_matches {
                by_native_id.insert(s.native_id.clone(), idx);
            } else {
                by_native_id.entry(s.native_id.clone()).or_insert(idx);
            }
        }
    }
    SpectrumStore {
        spectra,
        by_scan,
        by_native_id,
    }
}

/// Extract scan number from mzML nativeID requiring a word boundary before `scan=`
/// (matching OpenMS `SpectrumLookup` / Python `id_io.py`; `index=` and `spectrum=` are
/// kept in their own nativeID space rather than colliding with 1-based scan numbers).
pub fn extract_scan_number(native_id: &str) -> Option<i32> {
    let key = "scan=";
    let mut search_from = 0;
    while let Some(rel) = native_id[search_from..].find(key) {
        let pos = search_from + rel;
        let boundary_ok = pos == 0
            || (!native_id.as_bytes()[pos - 1].is_ascii_alphanumeric()
                && native_id.as_bytes()[pos - 1] != b'_');
        if boundary_ok {
            let rest = &native_id[pos + key.len()..];
            let end = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
            if let Ok(v) = rest[..end].parse::<i32>() {
                return Some(v);
            }
        }
        search_from = pos + key.len();
    }
    None
}
