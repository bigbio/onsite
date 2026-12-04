//! Native Arrow/Parquet reader and writer for OpenMS/QPX `idParquet` directories.
//!
//! Preserves the exact Arrow schema, metadata, and untouched columns of the input
//! `psms.parquet` (matching `onsite/idparquet.py`), updating `peptidoform`,
//! `psm_metavalues`, and `modifications` in-place while supporting `Utf8`/`LargeUtf8`/
//! `Utf8View`, `List`/`LargeList`, `Int32`/`Int64`, `Float32`/`Float64`, reordered
//! struct fields, extra QPX struct columns, and safe atomic in-place updates.

mod codec;
mod read;
mod write;

pub use read::read_idparquet;
pub(crate) use write::write_idparquet_updated_with_fallback;
pub use write::{write_idparquet_from_scratch, write_idparquet_updated};

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use onsite_core::psm::{ProteinRecord, PsmRecord};
use parquet::arrow::ArrowWriter;
use parquet::file::properties::WriterProperties;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum IdParquetError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Parquet error: {0}")]
    Parquet(#[from] parquet::errors::ParquetError),
    #[error("Arrow error: {0}")]
    Arrow(#[from] arrow::error::ArrowError),
    #[error("psms.parquet not found in {0}")]
    MissingPsms(String),
    #[error("missing required column '{0}' in psms.parquet")]
    MissingColumn(String),
    #[error("unsupported Arrow schema for column '{0}': {1}")]
    UnsupportedSchema(String, String),
}

pub(crate) const COMPANION_FILES: [&str; 3] = [
    "proteins.parquet",
    "search_params.parquet",
    "protein_groups.parquet",
];

#[derive(Debug, Clone)]
pub struct IdParquetDataset {
    pub source_dir: PathBuf,
    pub schema: SchemaRef,
    pub batch: RecordBatch,
    pub psms: Vec<PsmRecord>,
    pub proteins: Vec<ProteinRecord>,
    pub(crate) companion_snapshots: HashMap<String, Vec<u8>>,
    pub(crate) psms_fingerprint: Option<(u64, Option<std::time::SystemTime>)>,
}

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

pub(crate) fn create_unique_tmp_file(
    dir: &Path,
    stem: &str,
) -> Result<(PathBuf, File), std::io::Error> {
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = dir.join(format!("{stem}.tmp.{pid}.{seq}"));
        match OpenOptions::new().write(true).create_new(true).open(&tmp) {
            Ok(f) => return Ok((tmp, f)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        format!("could not create unique temporary file for {stem}"),
    ))
}

pub(crate) fn write_parquet_staged(
    dir: &Path,
    stem: &str,
    schema: SchemaRef,
    batch: &RecordBatch,
) -> Result<PathBuf, IdParquetError> {
    let (tmp_path, out_file) = create_unique_tmp_file(dir, stem)?;
    let write_res: Result<(), IdParquetError> = (|| {
        let props = WriterProperties::builder().build();
        let mut writer = ArrowWriter::try_new(out_file, schema, Some(props))?;
        writer.write(batch)?;
        writer.close()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(tmp_path)
}

pub(crate) fn normalize_idparquet_out_dir<P: AsRef<Path>>(out_path: P) -> PathBuf {
    let p = out_path.as_ref();
    if p.is_dir() && p.join("psms.parquet").is_file() {
        return p.to_path_buf();
    }
    let raw = p.to_string_lossy();
    let trimmed = raw.trim_end_matches(['/', '\\']);
    if trimmed.to_ascii_lowercase().ends_with(".idparquet") {
        PathBuf::from(trimmed)
    } else {
        PathBuf::from(format!("{trimmed}.idparquet"))
    }
}

pub(crate) fn same_path(a: &Path, b: &Path) -> bool {
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => a == b,
    }
}

/// Resolve an `.idparquet` directory path and its `psms.parquet` file path.
pub fn resolve_idparquet_path<P: AsRef<Path>>(
    path: P,
) -> Result<(PathBuf, PathBuf), IdParquetError> {
    let p = path.as_ref().to_path_buf();
    let psms = p.join("psms.parquet");
    if p.is_dir() && psms.is_file() {
        return Ok((p, psms));
    }
    let alt = PathBuf::from(format!(
        "{}.idparquet",
        p.to_string_lossy().trim_end_matches(['/', '\\'])
    ));
    let alt_psms = alt.join("psms.parquet");
    if alt.is_dir() && alt_psms.is_file() {
        return Ok((alt, alt_psms));
    }
    Err(IdParquetError::MissingPsms(p.display().to_string()))
}
