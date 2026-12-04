//! Unified identification I/O format detection and dispatch (`idParquet`, `idXML`, `mzIdentML`).

use std::path::{Path, PathBuf};

use onsite_core::psm::{ProteinRecord, PsmRecord};
use thiserror::Error;

use crate::idparquet::{
    read_idparquet, write_idparquet_from_scratch, write_idparquet_updated_with_fallback,
    IdParquetDataset, IdParquetError,
};
use crate::idxml::{read_idxml, write_idxml, IdXmlError};
use crate::mzid::{read_mzid, write_mzid, MzidError};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdFormat {
    IdParquet,
    IdXml,
    MzIdentMl,
}

impl IdFormat {
    pub fn as_str(&self) -> &'static str {
        match self {
            IdFormat::IdParquet => "idparquet",
            IdFormat::IdXml => "idxml",
            IdFormat::MzIdentMl => "mzid",
        }
    }
}

#[derive(Debug, Error)]
pub enum IdIoError {
    #[error("cannot detect identification format for '{0}'; expected directory/.idparquet, .idxml, or .mzid/.mzidentml")]
    UnknownFormat(String),
    #[error("idParquet error: {0}")]
    IdParquet(#[from] IdParquetError),
    #[error("idXML error: {0}")]
    IdXml(#[from] IdXmlError),
    #[error("mzIdentML error: {0}")]
    Mzid(#[from] MzidError),
}

/// Detect identification format for an existing or explicit path (matching `onsite.id_io.detect_format`).
pub fn detect_format<P: AsRef<Path>>(path: P) -> Result<IdFormat, IdIoError> {
    let p = path.as_ref();
    let s = p.to_string_lossy();
    let trimmed = s.trim_end_matches(['/', '\\']);
    let lower = trimmed.to_ascii_lowercase();
    if p.is_dir() || lower.ends_with(".idparquet") {
        return Ok(IdFormat::IdParquet);
    }
    if lower.ends_with(".mzid") || lower.ends_with(".mzidentml") {
        return Ok(IdFormat::MzIdentMl);
    }
    if lower.ends_with(".idxml") {
        return Ok(IdFormat::IdXml);
    }
    let alt = PathBuf::from(format!("{trimmed}.idparquet"));
    if alt.is_dir() {
        return Ok(IdFormat::IdParquet);
    }
    Err(IdIoError::UnknownFormat(p.display().to_string()))
}

/// Detect output format: same as `detect_format`, except extensionless paths default to `IdParquet`
/// (matching `onsite.id_io.save_identifications`). Rejects existing non-`.idparquet` directories
/// that do not contain `psms.parquet` (e.g. `-o /tmp` or `-o .`).
pub fn detect_output_format<P: AsRef<Path>>(path: P) -> Result<IdFormat, IdIoError> {
    let p = path.as_ref();
    let s = p.to_string_lossy();
    let trimmed = s.trim_end_matches(['/', '\\']);
    let lower = trimmed.to_ascii_lowercase();
    if p.is_dir() && !lower.ends_with(".idparquet") && !p.join("psms.parquet").is_file() {
        return Err(IdIoError::UnknownFormat(format!(
            "{} (existing directory is not an .idparquet dataset)",
            p.display()
        )));
    }
    if lower.ends_with(".idparquet") || (p.is_dir() && p.join("psms.parquet").is_file()) {
        return Ok(IdFormat::IdParquet);
    }
    if lower.ends_with(".mzid") || lower.ends_with(".mzidentml") {
        return Ok(IdFormat::MzIdentMl);
    }
    if lower.ends_with(".idxml") {
        return Ok(IdFormat::IdXml);
    }
    if Path::new(trimmed).extension().is_none() {
        return Ok(IdFormat::IdParquet);
    }
    Err(IdIoError::UnknownFormat(p.display().to_string()))
}

/// Unified in-memory dataset loaded from `idParquet`, `idXML`, or `mzIdentML`.
#[derive(Debug, Clone)]
pub struct IdDataset {
    pub format: IdFormat,
    pub source_path: PathBuf,
    pub psms: Vec<PsmRecord>,
    pub proteins: Vec<ProteinRecord>,
    pub source_idparquet: Option<IdParquetDataset>,
}

/// Load identifications automatically dispatching on format (`idParquet`, `idXML`, `mzIdentML`).
pub fn read_identifications<P: AsRef<Path>>(path: P) -> Result<IdDataset, IdIoError> {
    let fmt = detect_format(&path)?;
    match fmt {
        IdFormat::IdParquet => {
            let mut ds = read_idparquet(&path)?;
            let psms = std::mem::take(&mut ds.psms);
            let proteins = std::mem::take(&mut ds.proteins);
            Ok(IdDataset {
                format: IdFormat::IdParquet,
                source_path: ds.source_dir.clone(),
                psms,
                proteins,
                source_idparquet: Some(ds),
            })
        }
        IdFormat::IdXml => {
            let (psms, proteins) = read_idxml(&path)?;
            Ok(IdDataset {
                format: IdFormat::IdXml,
                source_path: path.as_ref().to_path_buf(),
                psms,
                proteins,
                source_idparquet: None,
            })
        }
        IdFormat::MzIdentMl => {
            let (psms, proteins) = read_mzid(&path)?;
            Ok(IdDataset {
                format: IdFormat::MzIdentMl,
                source_path: path.as_ref().to_path_buf(),
                psms,
                proteins,
                source_idparquet: None,
            })
        }
    }
}

/// Save updated PSMs dispatching on output path extension (`idParquet`, `idXML`, `mzIdentML`).
///
/// When both input and output are `idParquet`, preserves the exact source Arrow schema and
/// companion parquet files. Otherwise converts cleanly across formats.
pub fn write_identifications<P: AsRef<Path>>(
    out_path: P,
    dataset: &IdDataset,
    updated_psms: &[PsmRecord],
) -> Result<PathBuf, IdIoError> {
    let out_fmt = detect_output_format(&out_path)?;
    match out_fmt {
        IdFormat::IdParquet => {
            if let Some(ref src) = dataset.source_idparquet {
                Ok(write_idparquet_updated_with_fallback(
                    &out_path,
                    src,
                    &dataset.psms,
                    updated_psms,
                )?)
            } else {
                Ok(write_idparquet_from_scratch(
                    &out_path,
                    updated_psms,
                    &dataset.proteins,
                )?)
            }
        }
        IdFormat::IdXml => {
            write_idxml(&out_path, updated_psms, &dataset.proteins)?;
            Ok(out_path.as_ref().to_path_buf())
        }
        IdFormat::MzIdentMl => {
            write_mzid(&out_path, updated_psms, &dataset.proteins)?;
            Ok(out_path.as_ref().to_path_buf())
        }
    }
}
