//! QPX PSM table (`*.psm.parquet`) reader and `modification_candidates` writer.
//!
//! The writer copies every column, the schema and its metadata from the source table and
//! replaces only `modification_candidates`, using the source field type when the column exists
//! and the QPX layout otherwise.

use std::collections::HashSet;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int32Array, LargeListArray, ListArray,
    StringArray, StructArray,
};
use arrow::buffer::{NullBuffer, OffsetBuffer};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Field, FieldRef, Fields, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use onsite_core::psm::{AdditionalScore, ModificationCandidate, PsmRecord};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use thiserror::Error;

use crate::idparquet::codec::{bool_at_any, f64_at_any, i32_at_any, str_at_any};
use crate::idparquet::create_unique_tmp_file;

/// QPX column holding competing modification interpretations.
pub const CANDIDATES_COLUMN: &str = "modification_candidates";
/// File name suffix of a QPX PSM table.
pub const QPX_PSM_SUFFIX: &str = ".psm.parquet";

#[derive(Debug, Error)]
pub enum QpxError {
    #[error("I/O error on {path}: {source}")]
    Io {
        path: String,
        source: std::io::Error,
    },
    #[error("Parquet error: {0}")]
    Parquet(#[from] parquet::errors::ParquetError),
    #[error("Arrow error: {0}")]
    Arrow(#[from] arrow::error::ArrowError),
    #[error("{path}: missing required column '{column}'")]
    MissingColumn { path: String, column: String },
    #[error("unsupported type for column '{0}': {1}")]
    UnsupportedSchema(String, String),
    #[error("column '{0}' ({1}) is not a QPX candidate field; onsite cannot fill it")]
    UnknownField(String, String),
    #[error(
        "column '{0}' is non-nullable in the source schema, but a candidate has no value for it"
    )]
    MissingValue(String),
    #[error("{path}: column '{column}' row {row}: '{value}' is not a scan number")]
    InvalidScan {
        path: String,
        column: String,
        row: usize,
        value: String,
    },
    #[error("{0} candidate rows given for {1} PSM rows")]
    RowCount(usize, usize),
}

/// A QPX PSM table held in memory: source batches, the PSMs onsite scores, and any existing
/// `modification_candidates` per row. `candidates_null` is true for rows whose source list is
/// null (or when the column is absent), so that an empty list and a null are written back as
/// they were read.
#[derive(Debug, Clone)]
pub struct QpxPsmTable {
    pub source_path: PathBuf,
    pub schema: SchemaRef,
    pub batches: Vec<RecordBatch>,
    pub psms: Vec<PsmRecord>,
    pub candidates: Vec<Vec<ModificationCandidate>>,
    pub candidates_null: Vec<bool>,
    /// Null elements inside `modification_candidates` (or a candidate's `scores`) lists, which
    /// are skipped when reading and therefore not written back.
    pub null_elements_skipped: usize,
}

/// Extensions of spectrum files stripped by [`run_stem`] (compared in lower case).
const RUN_EXTENSIONS: [&str; 8] = ["mzml", "mzxml", "mzdata", "mgf", "ms2", "raw", "wiff", "d"];

/// Run name used to match a QPX `run_file_name` with a spectrum file: the last path component
/// (separated by a slash or a backslash), without a trailing `.gz` and one spectrum-file
/// extension ([`RUN_EXTENSIONS`]), in lower case.
pub fn run_stem(name: &str) -> String {
    let base = name
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(name)
        .to_ascii_lowercase();
    let base = base.strip_suffix(".gz").unwrap_or(&base);
    match base.rsplit_once('.') {
        Some((stem, ext)) if !stem.is_empty() && RUN_EXTENSIONS.contains(&ext) => stem.to_string(),
        _ => base.to_string(),
    }
}

/// True for a path named like a QPX PSM table (`<name>.psm.parquet`).
pub fn is_qpx_psm_path<P: AsRef<Path>>(path: P) -> bool {
    path.as_ref()
        .to_string_lossy()
        .to_ascii_lowercase()
        .ends_with(QPX_PSM_SUFFIX)
}

fn io_err(path: &Path, source: std::io::Error) -> QpxError {
    QpxError::Io {
        path: path.display().to_string(),
        source,
    }
}

fn is_scan_scalar(dt: &DataType) -> bool {
    dt.is_integer()
        || matches!(
            dt,
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
        )
}

/// Scan column types the reader accepts: integers, strings, or lists of either.
fn check_scan_type(dt: &DataType) -> Result<(), QpxError> {
    let ok = match dt {
        DataType::List(item) | DataType::LargeList(item) => is_scan_scalar(item.data_type()),
        other => is_scan_scalar(other),
    };
    if ok {
        Ok(())
    } else {
        Err(QpxError::UnsupportedSchema(
            "scan".to_string(),
            dt.to_string(),
        ))
    }
}

/// Scan number of a string value: the whole string, or the `scan=` token of a native id.
fn parse_scan_text(text: &str) -> Option<i32> {
    let t = text.trim();
    t.parse().ok().or_else(|| {
        t.split_whitespace()
            .find_map(|tok| tok.strip_prefix("scan="))
            .and_then(|v| v.parse().ok())
    })
}

/// Scan number of element `i` of `arr`; `-1` when null, an error when a string is not a number.
fn scan_value(arr: &ArrayRef, i: usize) -> Result<i32, String> {
    if arr.is_null(i) {
        return Ok(-1);
    }
    if arr.data_type().is_integer() {
        return Ok(i32_at_any(Some(arr), i, -1));
    }
    let text = str_at_any(Some(arr), i);
    parse_scan_text(&text).ok_or(text)
}

fn first_scan(col: Option<&ArrayRef>, row: usize) -> Result<i32, String> {
    let Some(arr) = col else {
        return Ok(-1);
    };
    if arr.is_null(row) {
        return Ok(-1);
    }
    let values = if let Some(list) = arr.as_any().downcast_ref::<ListArray>() {
        list.value(row)
    } else if let Some(list) = arr.as_any().downcast_ref::<LargeListArray>() {
        list.value(row)
    } else {
        return scan_value(arr, row);
    };
    if values.is_empty() {
        return Ok(-1);
    }
    scan_value(&values, 0)
}

/// One PSM of a QPX row. The PEP is also the PSM score (NaN when null), so that a row
/// without a PEP never passes a modelling threshold.
fn read_psm_row(batch: &RecordBatch, row: usize, row_index: usize, scan: i32) -> PsmRecord {
    let c = |name: &str| batch.column_by_name(name);
    let sequence = str_at_any(c("sequence"), row);
    let pf = str_at_any(c("peptidoform"), row);
    let pep = f64_at_any(c("posterior_error_probability"), row, f64::NAN);
    PsmRecord {
        row_index,
        peptidoform: if pf.is_empty() { sequence.clone() } else { pf },
        sequence,
        modifications: Vec::new(),
        precursor_charge: i32_at_any(c("charge"), row, 0),
        posterior_error_probability: pep,
        is_decoy: bool_at_any(c("is_decoy"), row, false),
        calculated_mz: f64_at_any(c("calculated_mz"), row, f64::NAN),
        observed_mz: f64_at_any(c("observed_mz"), row, f64::NAN),
        reference_file_name: str_at_any(c("run_file_name"), row),
        scan,
        rt: f64_at_any(c("rt"), row, f64::NAN),
        spectrum_reference: String::new(),
        score: pep,
        score_type: "Posterior Error Probability".to_string(),
        higher_score_better: false,
        hit_index: 0,
        search_rank: None,
        peptide_identification_index: row_index as i32,
        psm_metavalues: Vec::new(),
        spectrum_metavalues: Vec::new(),
        run_identifier: String::new(),
        additional_scores: Vec::new(),
        protein_accessions: Vec::new(),
    }
}

fn opt_str(arr: Option<&ArrayRef>, row: usize) -> Option<String> {
    let a = arr?;
    (!a.is_null(row)).then(|| str_at_any(Some(a), row))
}

fn opt_i32(arr: Option<&ArrayRef>, row: usize) -> Option<i32> {
    let a = arr?;
    (!a.is_null(row)).then(|| i32_at_any(Some(a), row, 0))
}

fn opt_f64(arr: Option<&ArrayRef>, row: usize) -> Option<f64> {
    let a = arr?;
    (!a.is_null(row)).then(|| f64_at_any(Some(a), row, f64::NAN))
}

fn read_scores(arr: Option<&ArrayRef>, row: usize, skipped: &mut usize) -> Vec<AdditionalScore> {
    let Some(list) = arr.and_then(|a| a.as_any().downcast_ref::<ListArray>()) else {
        return Vec::new();
    };
    if list.is_null(row) {
        return Vec::new();
    }
    let values = list.value(row);
    let Some(st) = values.as_any().downcast_ref::<StructArray>() else {
        return Vec::new();
    };
    *skipped += st.null_count();
    (0..st.len())
        .filter(|&i| !st.is_null(i))
        .map(|i| AdditionalScore {
            score_name: str_at_any(st.column_by_name("score_name"), i),
            score_value: f64_at_any(st.column_by_name("score_value"), i, f64::NAN),
            higher_better: st
                .column_by_name("higher_better")
                .filter(|a| !a.is_null(i))
                .map(|a| bool_at_any(Some(a), i, true)),
        })
        .collect()
}

/// Candidates of one row; null list elements are skipped and counted in `skipped`.
fn read_candidates_row(
    col: Option<&ArrayRef>,
    row: usize,
    skipped: &mut usize,
) -> Vec<ModificationCandidate> {
    let Some(list) = col.and_then(|a| a.as_any().downcast_ref::<ListArray>()) else {
        return Vec::new();
    };
    if list.is_null(row) {
        return Vec::new();
    }
    let values = list.value(row);
    let Some(st) = values.as_any().downcast_ref::<StructArray>() else {
        return Vec::new();
    };
    let c = |n: &str| st.column_by_name(n);
    *skipped += st.null_count();
    let mut out = Vec::with_capacity(st.len());
    for i in (0..st.len()).filter(|&i| !st.is_null(i)) {
        out.push(ModificationCandidate {
            position: i32_at_any(c("position"), i, 0),
            amino_acid: opt_str(c("amino_acid"), i),
            name: str_at_any(c("name"), i),
            accession: opt_str(c("accession"), i),
            mass_delta: opt_f64(c("mass_delta"), i),
            probability: opt_f64(c("probability"), i),
            assigned: bool_at_any(c("assigned"), i, false),
            alternative_group: opt_i32(c("alternative_group"), i),
            scores: read_scores(c("scores"), i, skipped),
        });
    }
    out
}

/// `modification_candidates` must be a `List<Struct>` whose `scores` field, when present, is a
/// `List<Struct>` as well; other layouts (for example `LargeList`) are refused.
fn check_candidates_type(dt: &DataType) -> Result<(), QpxError> {
    let (_, fields) = list_item(dt, CANDIDATES_COLUMN)?;
    if let Some(scores) = fields.iter().find(|f| f.name() == "scores") {
        list_item(scores.data_type(), &format!("{CANDIDATES_COLUMN}.scores"))?;
    }
    Ok(())
}

/// Read a QPX PSM table: PSM fields used for localization and existing candidates per row.
pub fn read_qpx_psms<P: AsRef<Path>>(path: P) -> Result<QpxPsmTable, QpxError> {
    let path = path.as_ref();
    let file = File::open(path).map_err(|e| io_err(path, e))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let schema = builder.schema().clone();
    for required in ["peptidoform", "charge", "run_file_name", "scan"] {
        if schema.field_with_name(required).is_err() {
            return Err(QpxError::MissingColumn {
                path: path.display().to_string(),
                column: required.to_string(),
            });
        }
    }
    if let Ok(field) = schema.field_with_name("scan") {
        check_scan_type(field.data_type())?;
    }
    if let Ok(field) = schema.field_with_name(CANDIDATES_COLUMN) {
        check_candidates_type(field.data_type())?;
    }
    let batches: Vec<RecordBatch> = builder.build()?.collect::<Result<Vec<_>, _>>()?;
    let n_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    let mut psms = Vec::with_capacity(n_rows);
    let mut candidates = Vec::with_capacity(n_rows);
    let mut candidates_null = Vec::with_capacity(n_rows);
    let mut null_elements_skipped = 0usize;
    for batch in &batches {
        let cand_col = batch.column_by_name(CANDIDATES_COLUMN);
        for row in 0..batch.num_rows() {
            let scan = first_scan(batch.column_by_name("scan"), row).map_err(|value| {
                QpxError::InvalidScan {
                    path: path.display().to_string(),
                    column: "scan".to_string(),
                    row: psms.len(),
                    value,
                }
            })?;
            psms.push(read_psm_row(batch, row, psms.len(), scan));
            candidates.push(read_candidates_row(
                cand_col,
                row,
                &mut null_elements_skipped,
            ));
            candidates_null.push(cand_col.is_none_or(|c| c.is_null(row)));
        }
    }
    Ok(QpxPsmTable {
        source_path: path.to_path_buf(),
        schema,
        batches,
        psms,
        candidates,
        candidates_null,
        null_elements_skipped,
    })
}

/// `modification_candidates` field in the QPX layout.
pub fn default_candidates_field() -> Field {
    let score = DataType::Struct(Fields::from(vec![
        Field::new("score_name", DataType::Utf8, false),
        Field::new("score_value", DataType::Float64, false),
        Field::new("higher_better", DataType::Boolean, true),
    ]));
    let item = DataType::Struct(Fields::from(vec![
        Field::new("position", DataType::Int32, false),
        Field::new("amino_acid", DataType::Utf8, true),
        Field::new("name", DataType::Utf8, false),
        Field::new("accession", DataType::Utf8, true),
        Field::new("mass_delta", DataType::Float64, true),
        Field::new("probability", DataType::Float64, true),
        Field::new("assigned", DataType::Boolean, false),
        Field::new("alternative_group", DataType::Int32, true),
        Field::new(
            "scores",
            DataType::List(Arc::new(Field::new("element", score, true))),
            true,
        ),
    ]));
    Field::new(
        CANDIDATES_COLUMN,
        DataType::List(Arc::new(Field::new("element", item, true))),
        true,
    )
}

fn list_item(dt: &DataType, column: &str) -> Result<(FieldRef, Fields), QpxError> {
    if let DataType::List(item) = dt {
        if let DataType::Struct(fields) = item.data_type() {
            return Ok((item.clone(), fields.clone()));
        }
    }
    Err(QpxError::UnsupportedSchema(
        column.to_string(),
        format!("{dt}; expected a List of Struct"),
    ))
}

fn offsets(lengths: impl Iterator<Item = usize>) -> OffsetBuffer<i32> {
    OffsetBuffer::from_lengths(lengths)
}

fn conform(arr: ArrayRef, field: &Field) -> Result<ArrayRef, QpxError> {
    if arr.data_type() == field.data_type() {
        Ok(arr)
    } else {
        Ok(cast(&arr, field.data_type())?)
    }
}

fn build_scores(field: &Field, flat: &[&ModificationCandidate]) -> Result<ArrayRef, QpxError> {
    let (item, sfields) = list_item(field.data_type(), "scores")?;
    let all: Vec<&AdditionalScore> = flat.iter().flat_map(|c| c.scores.iter()).collect();
    let mut cols: Vec<ArrayRef> = Vec::with_capacity(sfields.len());
    for f in sfields.iter() {
        let arr: ArrayRef = match f.name().as_str() {
            "score_name" => Arc::new(StringArray::from_iter_values(
                all.iter().map(|s| s.score_name.as_str()),
            )),
            "score_value" => Arc::new(Float64Array::from_iter_values(
                all.iter().map(|s| s.score_value),
            )),
            "higher_better" => Arc::new(BooleanArray::from(
                all.iter().map(|s| s.higher_better).collect::<Vec<_>>(),
            )),
            other => {
                return Err(QpxError::UnknownField(
                    format!("{CANDIDATES_COLUMN}.scores.{other}"),
                    f.data_type().to_string(),
                ))
            }
        };
        check_filled(&arr, f, &format!("{CANDIDATES_COLUMN}.scores"))?;
        cols.push(conform(arr, f)?);
    }
    let values = StructArray::try_new(sfields, cols, None)?;
    let list = ListArray::try_new(
        item,
        offsets(flat.iter().map(|c| c.scores.len())),
        Arc::new(values),
        None,
    )?;
    Ok(Arc::new(list))
}

/// Error when `field` is non-nullable and `arr` holds a null.
fn check_filled(arr: &ArrayRef, field: &Field, parent: &str) -> Result<(), QpxError> {
    if !field.is_nullable() && arr.null_count() > 0 {
        return Err(QpxError::MissingValue(format!("{parent}.{}", field.name())));
    }
    Ok(())
}

/// Arrow array for `rows` in the type of `field`. A row without candidates is null when its
/// entry in `null_rows` is true and `field` is nullable, and an empty list otherwise.
pub fn build_candidates_array(
    field: &Field,
    rows: &[Vec<ModificationCandidate>],
    null_rows: &[bool],
) -> Result<ArrayRef, QpxError> {
    if null_rows.len() != rows.len() {
        return Err(QpxError::RowCount(null_rows.len(), rows.len()));
    }
    let (item, cfields) = list_item(field.data_type(), CANDIDATES_COLUMN)?;
    let flat: Vec<&ModificationCandidate> = rows.iter().flat_map(|r| r.iter()).collect();
    let mut cols: Vec<ArrayRef> = Vec::with_capacity(cfields.len());
    for f in cfields.iter() {
        let arr: ArrayRef = match f.name().as_str() {
            "position" => Arc::new(Int32Array::from_iter_values(
                flat.iter().map(|c| c.position),
            )),
            "amino_acid" => Arc::new(StringArray::from(
                flat.iter()
                    .map(|c| c.amino_acid.as_deref())
                    .collect::<Vec<_>>(),
            )),
            "name" => Arc::new(StringArray::from_iter_values(
                flat.iter().map(|c| c.name.as_str()),
            )),
            "accession" => Arc::new(StringArray::from(
                flat.iter()
                    .map(|c| c.accession.as_deref())
                    .collect::<Vec<_>>(),
            )),
            "mass_delta" => Arc::new(Float64Array::from(
                flat.iter().map(|c| c.mass_delta).collect::<Vec<_>>(),
            )),
            "probability" => Arc::new(Float64Array::from(
                flat.iter().map(|c| c.probability).collect::<Vec<_>>(),
            )),
            "assigned" => Arc::new(BooleanArray::from(
                flat.iter().map(|c| c.assigned).collect::<Vec<_>>(),
            )),
            "alternative_group" => Arc::new(Int32Array::from(
                flat.iter().map(|c| c.alternative_group).collect::<Vec<_>>(),
            )),
            "scores" => build_scores(f, &flat)?,
            other => {
                return Err(QpxError::UnknownField(
                    format!("{CANDIDATES_COLUMN}.{other}"),
                    f.data_type().to_string(),
                ))
            }
        };
        check_filled(&arr, f, CANDIDATES_COLUMN)?;
        cols.push(conform(arr, f)?);
    }
    let values = StructArray::try_new(cfields, cols, None)?;
    let nulls = field.is_nullable().then(|| {
        NullBuffer::from(
            rows.iter()
                .zip(null_rows)
                .map(|(r, &null)| !(null && r.is_empty()))
                .collect::<Vec<bool>>(),
        )
    });
    let list = ListArray::try_new(
        item,
        offsets(rows.iter().map(|r| r.len())),
        Arc::new(values),
        nulls,
    )?;
    Ok(Arc::new(list))
}

/// Replace the candidates of the modifications in `localized` by `new`, keep all other existing
/// candidates, and renumber the new groups after the highest existing group of the row.
/// `localized` holds upper-case keys: Unimod accessions, and the names and decoy names of the
/// modifications. An existing candidate is replaced when its accession is a key, or when it has
/// no accession and its name is a key.
pub fn merge_candidates(
    existing: &[ModificationCandidate],
    new: &[ModificationCandidate],
    localized: &HashSet<String>,
) -> Vec<ModificationCandidate> {
    let mut out: Vec<ModificationCandidate> = existing
        .iter()
        .filter(|c| {
            let key = c.accession.as_deref().unwrap_or(&c.name);
            !localized.contains(&key.to_ascii_uppercase())
        })
        .cloned()
        .collect();
    let offset = out
        .iter()
        .filter_map(|c| c.alternative_group)
        .max()
        .unwrap_or(0);
    out.extend(new.iter().cloned().map(|mut c| {
        c.alternative_group = c.alternative_group.map(|g| g + offset);
        c
    }));
    out
}

/// Write a copy of `table` with `modification_candidates` set to `rows` (one entry per PSM).
pub fn write_qpx_with_candidates<P: AsRef<Path>>(
    table: &QpxPsmTable,
    rows: &[Vec<ModificationCandidate>],
    out: P,
) -> Result<PathBuf, QpxError> {
    let out = out.as_ref();
    if rows.len() != table.psms.len() || table.candidates_null.len() != table.psms.len() {
        return Err(QpxError::RowCount(rows.len(), table.psms.len()));
    }
    let (field, idx) = match table.schema.index_of(CANDIDATES_COLUMN) {
        Ok(i) => (table.schema.field(i).clone(), Some(i)),
        Err(_) => (default_candidates_field(), None),
    };
    let mut fields: Vec<FieldRef> = table.schema.fields().iter().cloned().collect();
    match idx {
        Some(i) => fields[i] = Arc::new(field.clone()),
        None => fields.push(Arc::new(field.clone())),
    }
    let schema: SchemaRef = Arc::new(Schema::new_with_metadata(
        fields,
        table.schema.metadata().clone(),
    ));
    let dir = match out.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    };
    let stem = out
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "qpx".to_string());
    let (tmp, file) = create_unique_tmp_file(&dir, &stem).map_err(|e| io_err(&dir, e))?;
    let written: Result<(), QpxError> = (|| {
        let props = WriterProperties::builder()
            .set_compression(Compression::ZSTD(ZstdLevel::default()))
            .build();
        let mut writer = ArrowWriter::try_new(file, schema.clone(), Some(props))?;
        let mut start = 0usize;
        for batch in &table.batches {
            let n = batch.num_rows();
            let arr = build_candidates_array(
                &field,
                &rows[start..start + n],
                &table.candidates_null[start..start + n],
            )?;
            let mut cols: Vec<ArrayRef> = batch.columns().to_vec();
            match idx {
                Some(i) => cols[i] = arr,
                None => cols.push(arr),
            }
            writer.write(&RecordBatch::try_new(schema.clone(), cols)?)?;
            start += n;
        }
        writer.close()?;
        Ok(())
    })();
    if let Err(err) = written {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    if let Err(e) = fs::rename(&tmp, out) {
        let _ = fs::remove_file(&tmp);
        return Err(io_err(out, e));
    }
    Ok(out.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cand(pos: i32, p: f64, assigned: bool, group: Option<i32>) -> ModificationCandidate {
        ModificationCandidate {
            position: pos,
            amino_acid: Some("K".to_string()),
            name: "Acetyl".to_string(),
            accession: Some("UNIMOD:1".to_string()),
            mass_delta: Some(42.010565),
            probability: Some(p),
            assigned,
            alternative_group: group,
            scores: vec![AdditionalScore {
                score_name: "onsite_site_delta".to_string(),
                score_value: 12.5,
                higher_better: Some(true),
            }],
        }
    }

    #[test]
    fn merge_keeps_other_modifications_and_shifts_groups() {
        let mut other = cand(3, 0.9, true, Some(1));
        other.name = "Phospho".to_string();
        other.accession = Some("UNIMOD:21".to_string());
        let stale = cand(2, 0.5, true, Some(2));
        let new = vec![cand(2, 0.8, true, Some(1)), cand(9, 0.2, false, Some(1))];
        let localized: HashSet<String> = ["UNIMOD:1".to_string(), "ACETYLDECOY".to_string()].into();
        let merged = merge_candidates(&[other.clone(), stale], &new, &localized);
        assert_eq!(merged.len(), 3);
        assert_eq!(merged[0], other);
        assert_eq!(merged[1].alternative_group, Some(2));
        assert_eq!(merged[2].alternative_group, Some(2));
    }

    #[test]
    fn empty_candidate_rows_are_null() {
        let field = default_candidates_field();
        let rows = vec![vec![cand(2, 1.0, true, Some(1))], Vec::new()];
        let arr = build_candidates_array(&field, &rows, &[true, true]).unwrap();
        assert_eq!(arr.len(), 2);
        assert!(!arr.is_null(0));
        assert!(arr.is_null(1));
    }

    #[test]
    fn run_stems_ignore_case_folders_and_extensions() {
        assert_eq!(run_stem("/data/Run_A.mzML"), "run_a");
        assert_eq!(run_stem("run_a"), "run_a");
        assert_eq!(run_stem("C:\\raw\\RUN_A.raw"), "run_a");
        assert_eq!(run_stem("run_a.mzML.gz"), "run_a");
        assert_eq!(run_stem("run.a.mzML"), "run.a");
        assert_ne!(run_stem("run_b.mzML"), run_stem("run_a"));
    }
}
