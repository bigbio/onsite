//! Native Arrow/Parquet reader and writer for OpenMS/QPX `idParquet` directories.
//!
//! Preserves the exact Arrow schema, metadata, and untouched columns of the input
//! `psms.parquet` (matching `onsite/idparquet.py`), updating `peptidoform`,
//! `psm_metavalues`, and `modifications` in-place while supporting `Utf8`/`LargeUtf8`/
//! `Utf8View`, `List`/`LargeList`, `Int32`/`Int64`, `Float32`/`Float64`, reordered
//! struct fields, extra QPX struct columns, and safe atomic in-place updates.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{
    new_null_array, Array, ArrayRef, BooleanArray, BooleanBuilder, Float32Array, Float32Builder,
    Float64Array, Float64Builder, Int16Array, Int32Array, Int32Builder, Int64Array, Int8Array,
    LargeListArray, LargeStringArray, ListArray, ListBuilder, StringArray, StringBuilder,
    StringViewArray, StructArray, UInt32Array, UInt64Array,
};
use arrow::buffer::OffsetBuffer;
use arrow::compute::{cast, concat_batches};
use arrow::datatypes::{DataType, Field, Fields, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use onsite_core::chemistry::PeptideSequence;
use onsite_core::psm::{
    parse_py_site_dict, AdditionalScore, MetaValue, ModPosition, ModificationEntry,
    ProteinEvidence, ProteinRecord, PsmRecord,
};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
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

fn normalize_idparquet_out_dir<P: AsRef<Path>>(out_path: P) -> PathBuf {
    let raw = out_path.as_ref().to_string_lossy();
    let trimmed = raw.trim_end_matches(['/', '\\']);
    if trimmed.to_ascii_lowercase().ends_with(".idparquet") {
        PathBuf::from(trimmed)
    } else {
        PathBuf::from(format!("{trimmed}.idparquet"))
    }
}

fn same_path(a: &Path, b: &Path) -> bool {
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

#[derive(Debug, Clone)]
pub struct IdParquetDataset {
    pub source_dir: PathBuf,
    pub schema: SchemaRef,
    pub batch: RecordBatch,
    pub psms: Vec<PsmRecord>,
    pub proteins: Vec<ProteinRecord>,
}

/// Load all PSMs from an `idParquet` directory while retaining the full source Arrow batch.
pub fn read_idparquet<P: AsRef<Path>>(path: P) -> Result<IdParquetDataset, IdParquetError> {
    let (dir, psms_path) = resolve_idparquet_path(path)?;
    let file = File::open(&psms_path)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let schema = builder.schema().clone();
    let reader = builder.build()?;
    let batches: Vec<RecordBatch> = reader.collect::<Result<Vec<_>, _>>()?;
    let mut iter = batches.into_iter();
    let batch = match (iter.next(), iter.next()) {
        (None, _) => RecordBatch::new_empty(schema.clone()),
        (Some(only), None) => only,
        (Some(first), Some(second)) => {
            let mut all = vec![first, second];
            all.extend(iter);
            concat_batches(&schema, &all)?
        }
    };

    let n_rows = batch.num_rows();
    if n_rows > 0
        && batch.column_by_name("peptidoform").is_none()
        && batch.column_by_name("sequence").is_none()
    {
        return Err(IdParquetError::MissingColumn("peptidoform".to_string()));
    }

    let mut psms = Vec::with_capacity(n_rows);

    let seq_col = batch.column_by_name("sequence");
    let pf_col = batch.column_by_name("peptidoform");
    let charge_col = batch.column_by_name("precursor_charge");
    let pep_col = batch.column_by_name("posterior_error_probability");
    let decoy_col = batch.column_by_name("is_decoy");
    let calc_mz_col = batch.column_by_name("calculated_mz");
    let obs_mz_col = batch.column_by_name("observed_mz");
    let ref_file_col = batch.column_by_name("reference_file_name");
    let scan_col = batch.column_by_name("scan");
    let rt_col = batch.column_by_name("rt");
    let spec_ref_col = batch.column_by_name("spectrum_reference");
    let score_col = batch.column_by_name("score");
    let score_type_col = batch.column_by_name("score_type");
    let higher_col = batch.column_by_name("higher_score_better");
    let hit_idx_col = batch.column_by_name("hit_index");
    let pep_idx_col = batch.column_by_name("peptide_identification_index");
    let run_id_col = batch.column_by_name("run_identifier");

    let psm_mv_col = batch.column_by_name("psm_metavalues");
    let spec_mv_col = batch.column_by_name("spectrum_metavalues");
    let add_scores_col = batch.column_by_name("additional_scores");
    let mods_col = batch.column_by_name("modifications");
    let prot_acc_col = batch.column_by_name("protein_accessions");

    for row in 0..n_rows {
        let psm_metavalues = psm_mv_col
            .map(|c| extract_metavalues(c, row))
            .unwrap_or_default();
        let spectrum_metavalues = spec_mv_col
            .map(|c| extract_metavalues(c, row))
            .unwrap_or_default();
        let additional_scores = add_scores_col
            .map(|c| extract_additional_scores(c, row))
            .unwrap_or_default();
        let modifications = mods_col
            .map(|c| extract_modifications(c, row))
            .unwrap_or_default();
        let protein_accessions = prot_acc_col
            .map(|c| extract_protein_accessions(c, row))
            .unwrap_or_default();

        let sequence = str_at_any(seq_col, row);
        let peptidoform = {
            let pf = str_at_any(pf_col, row);
            if pf.is_empty() {
                sequence.clone()
            } else {
                pf
            }
        };

        psms.push(PsmRecord {
            row_index: row,
            sequence,
            peptidoform,
            modifications,
            precursor_charge: i32_at_any(charge_col, row, 0),
            posterior_error_probability: f64_at_any(pep_col, row, f64::NAN),
            is_decoy: bool_at_any(decoy_col, row, false),
            calculated_mz: f64_at_any(calc_mz_col, row, f64::NAN),
            observed_mz: f64_at_any(obs_mz_col, row, f64::NAN),
            reference_file_name: str_at_any(ref_file_col, row),
            scan: i32_at_any(scan_col, row, -1),
            rt: f64_at_any(rt_col, row, f64::NAN),
            spectrum_reference: str_at_any(spec_ref_col, row),
            score: f64_at_any(score_col, row, 0.0),
            score_type: str_at_any(score_type_col, row),
            higher_score_better: bool_at_any(higher_col, row, true),
            hit_index: i32_at_any(hit_idx_col, row, 0),
            peptide_identification_index: i32_at_any(pep_idx_col, row, row as i32),
            psm_metavalues,
            spectrum_metavalues,
            run_identifier: str_at_any(run_id_col, row),
            additional_scores,
            protein_accessions,
        });
    }

    let prot_path = dir.join("proteins.parquet");
    let proteins = if prot_path.is_file() {
        read_proteins_parquet(&prot_path)?
    } else {
        Vec::new()
    };

    Ok(IdParquetDataset {
        source_dir: dir,
        schema,
        batch,
        psms,
        proteins,
    })
}

fn read_proteins_parquet(path: &Path) -> Result<Vec<ProteinRecord>, IdParquetError> {
    let file = File::open(path)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let schema = builder.schema().clone();
    let reader = builder.build()?;
    let batches: Vec<RecordBatch> = reader.collect::<Result<Vec<_>, _>>()?;
    let mut iter = batches.into_iter();
    let batch = match (iter.next(), iter.next()) {
        (None, _) => return Ok(Vec::new()),
        (Some(only), None) => only,
        (Some(first), Some(second)) => {
            let mut all = vec![first, second];
            all.extend(iter);
            concat_batches(&schema, &all)?
        }
    };
    let acc_col = batch.column_by_name("accession");
    let score_col = batch.column_by_name("score");
    let rank_col = batch.column_by_name("rank");
    let seq_col = batch.column_by_name("sequence");
    let desc_col = batch.column_by_name("description");
    let decoy_col = batch.column_by_name("is_decoy");
    let run_col = batch.column_by_name("run_identifier");

    let mut out = Vec::with_capacity(batch.num_rows());
    for i in 0..batch.num_rows() {
        let acc = str_at_any(acc_col, i);
        if acc.is_empty() {
            continue;
        }
        out.push(ProteinRecord {
            accession: acc,
            score: f64_at_any(score_col, i, 0.0),
            rank: i32_at_any(rank_col, i, 0),
            sequence: str_at_any(seq_col, i),
            description: str_at_any(desc_col, i),
            is_decoy: bool_at_any(decoy_col, i, false),
            run_identifier: str_at_any(run_col, i),
        });
    }
    Ok(out)
}

fn select_site_scores(psm: &PsmRecord) -> Option<HashMap<usize, f64>> {
    let st = psm.score_type.to_ascii_lowercase();
    let ordered_keys: [&str; 3] = if st.contains("luciphor") || st.contains("combined") {
        [
            "Luciphor_site_scores",
            "AScore_site_scores",
            "PhosphoRS_site_delta",
        ]
    } else if st.contains("phospho") {
        [
            "PhosphoRS_site_delta",
            "AScore_site_scores",
            "Luciphor_site_scores",
        ]
    } else {
        [
            "AScore_site_scores",
            "Luciphor_site_scores",
            "PhosphoRS_site_delta",
        ]
    };
    for key in ordered_keys {
        if let Some(raw) = psm.get_meta(key) {
            if let Some(d) = parse_py_site_dict(raw) {
                return Some(d);
            }
        }
    }
    None
}

/// Write an updated `idParquet` directory preserving the source schema and companion parquet files.
///
/// Updates `peptidoform`, `psm_metavalues`, and `modifications` (populated from `peptidoform`
/// and site-score metavalues, matching `onsite/idparquet.py::_save_psms_parquet`).
/// Safe for in-place updates (`out_path == dataset.source_dir`) using atomic temp-file rename.
pub fn write_idparquet_updated<P: AsRef<Path>>(
    out_path: P,
    dataset: &IdParquetDataset,
    updated_psms: &[PsmRecord],
) -> Result<PathBuf, IdParquetError> {
    let out_dir = normalize_idparquet_out_dir(out_path);
    fs::create_dir_all(&out_dir)?;

    for companion in [
        "proteins.parquet",
        "search_params.parquet",
        "protein_groups.parquet",
    ] {
        let src = dataset.source_dir.join(companion);
        let dst = out_dir.join(companion);
        if src.is_file() && !same_path(&src, &dst) {
            fs::copy(&src, &dst)?;
        }
    }

    let n_rows = dataset.batch.num_rows();
    let mut by_row: Vec<Option<&PsmRecord>> = vec![None; n_rows];
    for psm in updated_psms {
        if psm.row_index < n_rows {
            by_row[psm.row_index] = Some(psm);
        }
    }

    let fallback_empty = PsmRecord {
        row_index: 0,
        sequence: String::new(),
        peptidoform: String::new(),
        modifications: Vec::new(),
        precursor_charge: 0,
        posterior_error_probability: f64::NAN,
        is_decoy: false,
        calculated_mz: f64::NAN,
        observed_mz: f64::NAN,
        reference_file_name: String::new(),
        scan: -1,
        rt: f64::NAN,
        spectrum_reference: String::new(),
        score: 0.0,
        score_type: String::new(),
        higher_score_better: true,
        hit_index: 0,
        peptide_identification_index: 0,
        psm_metavalues: Vec::new(),
        spectrum_metavalues: Vec::new(),
        run_identifier: String::new(),
        additional_scores: Vec::new(),
        protein_accessions: Vec::new(),
    };

    let ordered: Vec<&PsmRecord> = (0..n_rows)
        .map(|i| {
            by_row[i]
                .or_else(|| dataset.psms.get(i))
                .unwrap_or(&fallback_empty)
        })
        .collect();

    let schema = dataset.schema.clone();
    let mut new_columns: Vec<ArrayRef> = dataset.batch.columns().to_vec();

    if let Ok(idx) = schema.index_of("peptidoform") {
        let arr: ArrayRef = Arc::new(
            ordered
                .iter()
                .map(|p| Some(p.peptidoform.as_str()))
                .collect::<StringArray>(),
        );
        let target_dt = schema.field(idx).data_type();
        new_columns[idx] = if arr.data_type() == target_dt {
            arr
        } else {
            cast(&arr, target_dt)?
        };
    }

    if let Ok(idx) = schema.index_of("psm_metavalues") {
        let field = schema.field(idx);
        let arr = build_metavalues_array(field, &ordered)?;
        new_columns[idx] = arr;
    }

    if let Ok(idx) = schema.index_of("modifications") {
        let field = schema.field(idx);
        let mods_per_row: Vec<Vec<ModificationEntry>> = ordered
            .iter()
            .map(|p| {
                let ss = select_site_scores(p);
                match PeptideSequence::parse(&p.peptidoform) {
                    Ok(seq) => seq.to_idparquet_modifications(ss.as_ref()),
                    Err(_) => p.modifications.clone(),
                }
            })
            .collect();
        let arr = build_modifications_array(field, &mods_per_row)?;
        new_columns[idx] = arr;
    }

    let out_batch = RecordBatch::try_new(schema.clone(), new_columns)?;
    let final_path = out_dir.join("psms.parquet");
    let tmp_path = out_dir.join(format!("psms.parquet.tmp.{}", std::process::id()));
    {
        let out_file = File::create(&tmp_path)?;
        let props = WriterProperties::builder().build();
        let mut writer = ArrowWriter::try_new(out_file, schema, Some(props))?;
        writer.write(&out_batch)?;
        writer.close()?;
    }
    fs::rename(&tmp_path, &final_path)?;

    Ok(out_dir)
}

/// Write a complete `idParquet` directory from scratch (without requiring a source
/// `idParquet` directory), matching the exact 29-column QPX/OpenMS `psms.parquet` schema
/// and writing companion `proteins.parquet`, `search_params.parquet`, and `protein_groups.parquet`.
pub fn write_idparquet_from_scratch<P: AsRef<Path>>(
    out_path: P,
    psms: &[PsmRecord],
    proteins: &[ProteinRecord],
) -> Result<PathBuf, IdParquetError> {
    let out_dir = normalize_idparquet_out_dir(out_path);
    fs::create_dir_all(&out_dir)?;

    let (mod_ef, _, _, _) = default_mod_fields();
    let mv_sf = Fields::from(vec![
        Field::new("name", DataType::Utf8, true),
        Field::new("value", DataType::Utf8, true),
        Field::new("value_type", DataType::Utf8, true),
    ]);
    let mv_ef = Arc::new(Field::new("element", DataType::Struct(mv_sf.clone()), true));
    let add_sf = Fields::from(vec![
        Field::new("score_name", DataType::Utf8, true),
        Field::new("score_value", DataType::Float64, true),
        Field::new("higher_better", DataType::Boolean, true),
    ]);
    let add_ef = Arc::new(Field::new(
        "element",
        DataType::Struct(add_sf.clone()),
        true,
    ));
    let pa_sf = Fields::from(vec![
        Field::new("accession", DataType::Utf8, false),
        Field::new("aa_before", DataType::Utf8, true),
        Field::new("aa_after", DataType::Utf8, true),
        Field::new("start", DataType::Int32, true),
        Field::new("end", DataType::Int32, true),
    ]);
    let pa_ef = Arc::new(Field::new("element", DataType::Struct(pa_sf.clone()), true));
    let f32_ef = Arc::new(Field::new("element", DataType::Float32, true));
    let i32_ef = Arc::new(Field::new("element", DataType::Int32, true));
    let str_ef = Arc::new(Field::new("element", DataType::Utf8, true));

    let mod_field = Field::new("modifications", DataType::List(mod_ef), true);
    let psm_mv_field = Field::new("psm_metavalues", DataType::List(mv_ef.clone()), true);
    let spec_mv_field = Field::new("spectrum_metavalues", DataType::List(mv_ef), true);

    let schema = Arc::new(Schema::new(vec![
        Field::new("sequence", DataType::Utf8, true),
        Field::new("peptidoform", DataType::Utf8, true),
        mod_field.clone(),
        Field::new("precursor_charge", DataType::Int32, true),
        Field::new("posterior_error_probability", DataType::Float64, true),
        Field::new("is_decoy", DataType::Boolean, true),
        Field::new("calculated_mz", DataType::Float64, true),
        Field::new("observed_mz", DataType::Float64, true),
        Field::new("additional_scores", DataType::List(add_ef.clone()), true),
        Field::new("protein_accessions", DataType::List(pa_ef.clone()), true),
        Field::new("predicted_rt", DataType::Float64, true),
        Field::new("reference_file_name", DataType::Utf8, true),
        Field::new("cv_params", DataType::Utf8, true),
        Field::new("scan", DataType::Int32, true),
        Field::new("rt", DataType::Float64, true),
        Field::new("ion_mobility", DataType::Float64, true),
        Field::new("spectrum_reference", DataType::Utf8, true),
        Field::new("score", DataType::Float64, true),
        Field::new("score_type", DataType::Utf8, true),
        Field::new("higher_score_better", DataType::Boolean, true),
        Field::new("hit_index", DataType::Int32, true),
        Field::new("peptide_identification_index", DataType::Int32, true),
        psm_mv_field.clone(),
        spec_mv_field.clone(),
        Field::new("run_identifier", DataType::Utf8, true),
        Field::new("mz_array", DataType::List(f32_ef.clone()), true),
        Field::new("intensity_array", DataType::List(f32_ef), true),
        Field::new("charge_array", DataType::List(i32_ef), true),
        Field::new("ion_type_array", DataType::List(str_ef), true),
    ]));

    let refs: Vec<&PsmRecord> = psms.iter().collect();

    let seq_arr: StringArray = psms.iter().map(|p| Some(p.sequence.as_str())).collect();
    let pf_arr: StringArray = psms.iter().map(|p| Some(p.peptidoform.as_str())).collect();

    let mods_per_row: Vec<Vec<ModificationEntry>> = psms
        .iter()
        .map(|p| {
            let ss = select_site_scores(p);
            match PeptideSequence::parse(&p.peptidoform) {
                Ok(seq) => seq.to_idparquet_modifications(ss.as_ref()),
                Err(_) => p.modifications.clone(),
            }
        })
        .collect();
    let mods_arr = build_modifications_array(&mod_field, &mods_per_row)?;

    let charge_arr: Int32Array = psms.iter().map(|p| Some(p.precursor_charge)).collect();
    let pep_arr: Float64Array = psms
        .iter()
        .map(|p| Some(p.posterior_error_probability))
        .collect();
    let decoy_arr: BooleanArray = psms.iter().map(|p| Some(p.is_decoy)).collect();
    let calc_mz_arr: Float64Array = psms.iter().map(|p| Some(p.calculated_mz)).collect();
    let obs_mz_arr: Float64Array = psms.iter().map(|p| Some(p.observed_mz)).collect();

    let add_arr = build_additional_scores_array(add_ef, add_sf, &refs)?;
    let pa_arr = build_protein_accessions_array(pa_ef, pa_sf, &refs)?;

    let pred_rt_arr: Float64Array = psms.iter().map(|_| Option::<f64>::None).collect();
    let ref_file_arr: StringArray = psms
        .iter()
        .map(|p| Some(p.reference_file_name.as_str()))
        .collect();
    let cv_arr: StringArray = psms.iter().map(|_| Option::<&str>::None).collect();
    let scan_arr: Int32Array = psms.iter().map(|p| Some(p.scan)).collect();
    let rt_arr: Float64Array = psms.iter().map(|p| Some(p.rt)).collect();
    let im_arr: Float64Array = psms.iter().map(|_| Option::<f64>::None).collect();
    let spec_ref_arr: StringArray = psms
        .iter()
        .map(|p| Some(p.spectrum_reference.as_str()))
        .collect();
    let score_arr: Float64Array = psms.iter().map(|p| Some(p.score)).collect();
    let score_type_arr: StringArray = psms.iter().map(|p| Some(p.score_type.as_str())).collect();
    let hsb_arr: BooleanArray = psms.iter().map(|p| Some(p.higher_score_better)).collect();
    let hit_idx_arr: Int32Array = psms.iter().map(|p| Some(p.hit_index)).collect();
    let pid_idx_arr: Int32Array = psms
        .iter()
        .map(|p| Some(p.peptide_identification_index))
        .collect();

    let psm_mv_arr = build_metavalues_array(&psm_mv_field, &refs)?;
    let spec_mv_arr = build_spec_metavalues_array(&spec_mv_field, &refs)?;
    let run_id_arr: StringArray = psms
        .iter()
        .map(|p| {
            if p.run_identifier.is_empty() {
                None
            } else {
                Some(p.run_identifier.as_str())
            }
        })
        .collect();

    let mz_arr = build_null_f32_list(psms.len());
    let int_arr = build_null_f32_list(psms.len());
    let chg_arr = build_null_i32_list(psms.len());
    let ion_arr = build_null_str_list(psms.len());

    let columns: Vec<ArrayRef> = vec![
        Arc::new(seq_arr),
        Arc::new(pf_arr),
        mods_arr,
        Arc::new(charge_arr),
        Arc::new(pep_arr),
        Arc::new(decoy_arr),
        Arc::new(calc_mz_arr),
        Arc::new(obs_mz_arr),
        add_arr,
        pa_arr,
        Arc::new(pred_rt_arr),
        Arc::new(ref_file_arr),
        Arc::new(cv_arr),
        Arc::new(scan_arr),
        Arc::new(rt_arr),
        Arc::new(im_arr),
        Arc::new(spec_ref_arr),
        Arc::new(score_arr),
        Arc::new(score_type_arr),
        Arc::new(hsb_arr),
        Arc::new(hit_idx_arr),
        Arc::new(pid_idx_arr),
        psm_mv_arr,
        spec_mv_arr,
        Arc::new(run_id_arr),
        mz_arr,
        int_arr,
        chg_arr,
        ion_arr,
    ];

    let out_batch = RecordBatch::try_new(schema.clone(), columns)?;
    let final_path = out_dir.join("psms.parquet");
    let tmp_path = out_dir.join(format!("psms.parquet.tmp.{}", std::process::id()));
    {
        let out_file = File::create(&tmp_path)?;
        let props = WriterProperties::builder().build();
        let mut writer = ArrowWriter::try_new(out_file, schema, Some(props))?;
        writer.write(&out_batch)?;
        writer.close()?;
    }
    fs::rename(&tmp_path, &final_path)?;

    write_proteins_parquet(&out_dir.join("proteins.parquet"), proteins, psms)?;
    write_minimal_search_params(&out_dir.join("search_params.parquet"), psms)?;
    write_minimal_protein_groups(&out_dir.join("protein_groups.parquet"))?;

    Ok(out_dir)
}

fn write_proteins_parquet(
    path: &Path,
    proteins: &[ProteinRecord],
    psms: &[PsmRecord],
) -> Result<(), IdParquetError> {
    let mut seen = HashSet::new();
    let mut rows: Vec<ProteinRecord> = Vec::new();
    for p in proteins {
        if !p.accession.is_empty() && seen.insert(p.accession.clone()) {
            rows.push(p.clone());
        }
    }
    for psm in psms {
        for ev in &psm.protein_accessions {
            if !ev.accession.is_empty() && seen.insert(ev.accession.clone()) {
                rows.push(ProteinRecord {
                    accession: ev.accession.clone(),
                    score: 0.0,
                    rank: 0,
                    sequence: String::new(),
                    description: String::new(),
                    is_decoy: psm.is_decoy,
                    run_identifier: psm.run_identifier.clone(),
                });
            }
        }
    }

    let schema = Arc::new(Schema::new(vec![
        Field::new("accession", DataType::Utf8, false),
        Field::new("score", DataType::Float64, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("sequence", DataType::Utf8, true),
        Field::new("description", DataType::Utf8, true),
        Field::new("is_decoy", DataType::Boolean, true),
        Field::new("run_identifier", DataType::Utf8, false),
    ]));

    let acc: StringArray = rows.iter().map(|r| Some(r.accession.as_str())).collect();
    let score: Float64Array = rows.iter().map(|r| Some(r.score)).collect();
    let rank: Int32Array = rows.iter().map(|r| Some(r.rank)).collect();
    let seq: StringArray = rows.iter().map(|r| Some(r.sequence.as_str())).collect();
    let desc: StringArray = rows.iter().map(|r| Some(r.description.as_str())).collect();
    let decoy: BooleanArray = rows.iter().map(|r| Some(r.is_decoy)).collect();
    let run: StringArray = rows
        .iter()
        .map(|r| Some(r.run_identifier.as_str()))
        .collect();

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(acc),
            Arc::new(score),
            Arc::new(rank),
            Arc::new(seq),
            Arc::new(desc),
            Arc::new(decoy),
            Arc::new(run),
        ],
    )?;
    let file = File::create(path)?;
    let mut writer = ArrowWriter::try_new(file, schema, None)?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(())
}

fn write_minimal_search_params(path: &Path, psms: &[PsmRecord]) -> Result<(), IdParquetError> {
    let str_ef = Arc::new(Field::new("element", DataType::Utf8, true));
    let schema = Arc::new(Schema::new(vec![
        Field::new("run_identifier", DataType::Utf8, false),
        Field::new("search_engine", DataType::Utf8, false),
        Field::new("search_engine_version", DataType::Utf8, true),
        Field::new("score_type", DataType::Utf8, false),
        Field::new("higher_score_better", DataType::Boolean, false),
        Field::new("significance_threshold", DataType::Float64, true),
        Field::new("db", DataType::Utf8, true),
        Field::new("charges", DataType::Utf8, true),
        Field::new("mass_type", DataType::Utf8, false),
        Field::new("digestion_enzyme", DataType::Utf8, true),
        Field::new("missed_cleavages", DataType::Int32, false),
        Field::new(
            "variable_modifications",
            DataType::List(str_ef.clone()),
            false,
        ),
        Field::new("fixed_modifications", DataType::List(str_ef), false),
    ]));

    let batch =
        if let Some(first) = psms.first() {
            let mut vmod_b = ListBuilder::new(StringBuilder::new())
                .with_field(Arc::new(Field::new("element", DataType::Utf8, true)));
            vmod_b.append(true);
            let mut fmod_b = ListBuilder::new(StringBuilder::new())
                .with_field(Arc::new(Field::new("element", DataType::Utf8, true)));
            fmod_b.append(true);
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(StringArray::from(vec![first.run_identifier.as_str()])),
                    Arc::new(StringArray::from(vec![""])),
                    Arc::new(StringArray::from(vec![""])),
                    Arc::new(StringArray::from(vec![first.score_type.as_str()])),
                    Arc::new(BooleanArray::from(vec![first.higher_score_better])),
                    Arc::new(Float64Array::from(vec![0.0])),
                    Arc::new(StringArray::from(vec![""])),
                    Arc::new(StringArray::from(vec![""])),
                    Arc::new(StringArray::from(vec!["MONOISOTOPIC"])),
                    Arc::new(StringArray::from(vec![""])),
                    Arc::new(Int32Array::from(vec![0])),
                    Arc::new(vmod_b.finish()),
                    Arc::new(fmod_b.finish()),
                ],
            )?
        } else {
            RecordBatch::new_empty(schema.clone())
        };
    let file = File::create(path)?;
    let mut writer = ArrowWriter::try_new(file, schema, None)?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(())
}

fn write_minimal_protein_groups(path: &Path) -> Result<(), IdParquetError> {
    let str_ef = Arc::new(Field::new("element", DataType::Utf8, true));
    let schema = Arc::new(Schema::new(vec![
        Field::new("group_type", DataType::Utf8, false),
        Field::new("probability", DataType::Float64, false),
        Field::new("accessions", DataType::List(str_ef), false),
        Field::new("run_identifier", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::new_empty(schema.clone());
    let file = File::create(path)?;
    let mut writer = ArrowWriter::try_new(file, schema, None)?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(())
}

fn str_at_any(col: Option<&ArrayRef>, row: usize) -> String {
    let Some(arr) = col else {
        return String::new();
    };
    if arr.is_null(row) {
        return String::new();
    }
    if let Some(a) = arr.as_any().downcast_ref::<StringArray>() {
        return a.value(row).to_string();
    }
    if let Some(a) = arr.as_any().downcast_ref::<LargeStringArray>() {
        return a.value(row).to_string();
    }
    if let Some(a) = arr.as_any().downcast_ref::<StringViewArray>() {
        return a.value(row).to_string();
    }
    String::new()
}

fn i32_at_any(col: Option<&ArrayRef>, row: usize, default: i32) -> i32 {
    let Some(arr) = col else {
        return default;
    };
    if arr.is_null(row) {
        return default;
    }
    if let Some(a) = arr.as_any().downcast_ref::<Int32Array>() {
        return a.value(row);
    }
    if let Some(a) = arr.as_any().downcast_ref::<Int64Array>() {
        return a.value(row).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
    }
    if let Some(a) = arr.as_any().downcast_ref::<Int16Array>() {
        return a.value(row) as i32;
    }
    if let Some(a) = arr.as_any().downcast_ref::<Int8Array>() {
        return a.value(row) as i32;
    }
    if let Some(a) = arr.as_any().downcast_ref::<UInt32Array>() {
        return a.value(row).min(i32::MAX as u32) as i32;
    }
    if let Some(a) = arr.as_any().downcast_ref::<UInt64Array>() {
        return a.value(row).min(i32::MAX as u64) as i32;
    }
    default
}

fn f64_at_any(col: Option<&ArrayRef>, row: usize, default: f64) -> f64 {
    let Some(arr) = col else {
        return default;
    };
    if arr.is_null(row) {
        return default;
    }
    if let Some(a) = arr.as_any().downcast_ref::<Float64Array>() {
        return a.value(row);
    }
    if let Some(a) = arr.as_any().downcast_ref::<Float32Array>() {
        return a.value(row) as f64;
    }
    if let Some(a) = arr.as_any().downcast_ref::<Int32Array>() {
        return a.value(row) as f64;
    }
    if let Some(a) = arr.as_any().downcast_ref::<Int64Array>() {
        return a.value(row) as f64;
    }
    default
}

fn opt_f64_at_any(col: Option<&ArrayRef>, row: usize) -> Option<f64> {
    let arr = col?;
    if arr.is_null(row) {
        return None;
    }
    if let Some(a) = arr.as_any().downcast_ref::<Float64Array>() {
        return Some(a.value(row));
    }
    if let Some(a) = arr.as_any().downcast_ref::<Float32Array>() {
        return Some(a.value(row) as f64);
    }
    None
}

fn bool_at_any(col: Option<&ArrayRef>, row: usize, default: bool) -> bool {
    let Some(arr) = col else {
        return default;
    };
    if arr.is_null(row) {
        return default;
    }
    arr.as_any()
        .downcast_ref::<BooleanArray>()
        .map(|a| a.value(row))
        .unwrap_or(default)
}

fn list_value_at(arr: &ArrayRef, row: usize) -> Option<ArrayRef> {
    if arr.is_null(row) {
        return None;
    }
    if let Some(la) = arr.as_any().downcast_ref::<ListArray>() {
        return Some(la.value(row));
    }
    if let Some(la) = arr.as_any().downcast_ref::<LargeListArray>() {
        return Some(la.value(row));
    }
    None
}

fn extract_metavalues(list: &ArrayRef, row: usize) -> Vec<MetaValue> {
    let Some(val) = list_value_at(list, row) else {
        return Vec::new();
    };
    let Some(st) = val.as_any().downcast_ref::<StructArray>() else {
        return Vec::new();
    };
    let names = st.column_by_name("name");
    let values = st.column_by_name("value");
    let types = st.column_by_name("value_type");

    let mut out = Vec::with_capacity(st.len());
    for i in 0..st.len() {
        if st.is_null(i) {
            continue;
        }
        out.push(MetaValue {
            name: str_at_any(names, i),
            value: str_at_any(values, i),
            value_type: str_at_any(types, i),
        });
    }
    out
}

fn extract_additional_scores(list: &ArrayRef, row: usize) -> Vec<AdditionalScore> {
    let Some(val) = list_value_at(list, row) else {
        return Vec::new();
    };
    let Some(st) = val.as_any().downcast_ref::<StructArray>() else {
        return Vec::new();
    };
    let names = st.column_by_name("score_name");
    let values = st.column_by_name("score_value");
    let higher = st
        .column_by_name("higher_better")
        .and_then(|c| c.as_any().downcast_ref::<BooleanArray>());

    let mut out = Vec::with_capacity(st.len());
    for i in 0..st.len() {
        if st.is_null(i) {
            continue;
        }
        let hb = higher.and_then(|c| if c.is_null(i) { None } else { Some(c.value(i)) });
        out.push(AdditionalScore {
            score_name: str_at_any(names, i),
            score_value: f64_at_any(values, i, f64::NAN),
            higher_better: hb,
        });
    }
    out
}

fn extract_modifications(list: &ArrayRef, row: usize) -> Vec<ModificationEntry> {
    let Some(val) = list_value_at(list, row) else {
        return Vec::new();
    };
    let Some(st) = val.as_any().downcast_ref::<StructArray>() else {
        return Vec::new();
    };
    let names = st.column_by_name("name");
    let accs = st.column_by_name("accession");
    let pos_lists = st.column_by_name("positions");

    let mut out = Vec::with_capacity(st.len());
    for i in 0..st.len() {
        if st.is_null(i) {
            continue;
        }
        let mut positions = Vec::new();
        if let Some(pl) = pos_lists {
            if let Some(pv) = list_value_at(pl, i) {
                if let Some(pst) = pv.as_any().downcast_ref::<StructArray>() {
                    let pcol = pst.column_by_name("position");
                    let scol = pst.column_by_name("scores");
                    for j in 0..pst.len() {
                        if pst.is_null(j) {
                            continue;
                        }
                        positions.push(ModPosition {
                            position: str_at_any(pcol, j),
                            scores: opt_f64_at_any(scol, j),
                        });
                    }
                }
            }
        }
        out.push(ModificationEntry {
            name: str_at_any(names, i),
            accession: str_at_any(accs, i),
            positions,
        });
    }
    out
}

fn extract_protein_accessions(list: &ArrayRef, row: usize) -> Vec<ProteinEvidence> {
    let Some(val) = list_value_at(list, row) else {
        return Vec::new();
    };
    let Some(st) = val.as_any().downcast_ref::<StructArray>() else {
        return Vec::new();
    };
    let accs = st.column_by_name("accession");
    let before = st.column_by_name("aa_before");
    let after = st.column_by_name("aa_after");
    let starts = st.column_by_name("start");
    let ends = st.column_by_name("end");

    let mut out = Vec::with_capacity(st.len());
    for i in 0..st.len() {
        if st.is_null(i) {
            continue;
        }
        let acc = str_at_any(accs, i);
        if acc.is_empty() {
            continue;
        }
        out.push(ProteinEvidence {
            accession: acc,
            aa_before: str_at_any(before, i),
            aa_after: str_at_any(after, i),
            start: i32_at_any(starts, i, -1),
            end: i32_at_any(ends, i, -1),
        });
    }
    out
}

fn wrap_list_array(
    is_large: bool,
    elem_field: Arc<Field>,
    lengths: &[usize],
    values: ArrayRef,
) -> Result<ArrayRef, IdParquetError> {
    if is_large {
        let offsets = OffsetBuffer::<i64>::from_lengths(lengths.iter().copied());
        Ok(Arc::new(LargeListArray::try_new(
            elem_field, offsets, values, None,
        )?))
    } else {
        let offsets = OffsetBuffer::<i32>::from_lengths(lengths.iter().copied());
        Ok(Arc::new(ListArray::try_new(
            elem_field, offsets, values, None,
        )?))
    }
}

fn cast_if_needed(arr: ArrayRef, target: &DataType) -> Result<ArrayRef, IdParquetError> {
    if arr.data_type() == target {
        Ok(arr)
    } else {
        Ok(cast(&arr, target)?)
    }
}

fn unwrap_list_struct(
    col_name: &str,
    dt: &DataType,
) -> Result<(bool, Arc<Field>, Fields), IdParquetError> {
    let (is_large, ef) = match dt {
        DataType::List(ef) => (false, ef.clone()),
        DataType::LargeList(ef) => (true, ef.clone()),
        other => {
            return Err(IdParquetError::UnsupportedSchema(
                col_name.to_string(),
                format!("expected List/LargeList, got {other:?}"),
            ));
        }
    };
    let sf = match ef.data_type() {
        DataType::Struct(sf) => sf.clone(),
        other => {
            return Err(IdParquetError::UnsupportedSchema(
                col_name.to_string(),
                format!("expected List<Struct>, got {other:?}"),
            ));
        }
    };
    Ok((is_large, ef, sf))
}

fn build_metavalues_from_slices(
    target_field: &Field,
    slices: &[&[MetaValue]],
) -> Result<ArrayRef, IdParquetError> {
    let (is_large, elem_field, struct_fields) =
        unwrap_list_struct(target_field.name(), target_field.data_type())?;

    let mut lengths = Vec::with_capacity(slices.len());
    let total: usize = slices.iter().map(|s| s.len()).sum();
    let mut names = Vec::with_capacity(total);
    let mut values = Vec::with_capacity(total);
    let mut types = Vec::with_capacity(total);

    for slice in slices {
        lengths.push(slice.len());
        for mv in *slice {
            names.push(Some(mv.name.as_str()));
            values.push(Some(mv.value.as_str()));
            types.push(Some(mv.value_type.as_str()));
        }
    }

    let mut children: Vec<ArrayRef> = Vec::with_capacity(struct_fields.len());
    for f in struct_fields.iter() {
        let child = match f.name().as_str() {
            "name" => cast_if_needed(Arc::new(StringArray::from(names.clone())), f.data_type())?,
            "value" => cast_if_needed(Arc::new(StringArray::from(values.clone())), f.data_type())?,
            "value_type" => {
                cast_if_needed(Arc::new(StringArray::from(types.clone())), f.data_type())?
            }
            _ => new_null_array(f.data_type(), total),
        };
        children.push(child);
    }

    let struct_arr = StructArray::try_new(struct_fields, children, None)?;
    wrap_list_array(is_large, elem_field, &lengths, Arc::new(struct_arr))
}

fn build_metavalues_array(
    target_field: &Field,
    ordered: &[&PsmRecord],
) -> Result<ArrayRef, IdParquetError> {
    let slices: Vec<&[MetaValue]> = ordered
        .iter()
        .map(|p| p.psm_metavalues.as_slice())
        .collect();
    build_metavalues_from_slices(target_field, &slices)
}

fn build_spec_metavalues_array(
    target_field: &Field,
    ordered: &[&PsmRecord],
) -> Result<ArrayRef, IdParquetError> {
    let slices: Vec<&[MetaValue]> = ordered
        .iter()
        .map(|p| p.spectrum_metavalues.as_slice())
        .collect();
    build_metavalues_from_slices(target_field, &slices)
}

fn build_modifications_array(
    target_field: &Field,
    mods_per_row: &[Vec<ModificationEntry>],
) -> Result<ArrayRef, IdParquetError> {
    let (outer_large, outer_ef, mod_sf) =
        unwrap_list_struct(target_field.name(), target_field.data_type())?;

    let mut outer_lengths = Vec::with_capacity(mods_per_row.len());
    let total_mods: usize = mods_per_row.iter().map(|v| v.len()).sum();
    let mut mod_names = Vec::with_capacity(total_mods);
    let mut mod_accs = Vec::with_capacity(total_mods);
    let mut pos_lengths = Vec::with_capacity(total_mods);
    let mut pos_strs = Vec::with_capacity(total_mods);
    let mut pos_scores = Vec::with_capacity(total_mods);

    for mods in mods_per_row {
        outer_lengths.push(mods.len());
        for m in mods {
            mod_names.push(Some(m.name.as_str()));
            mod_accs.push(Some(m.accession.as_str()));
            pos_lengths.push(m.positions.len());
            for pos in &m.positions {
                pos_strs.push(Some(pos.position.as_str()));
                pos_scores.push(pos.scores);
            }
        }
    }
    let total_pos = pos_strs.len();

    let mut mod_children: Vec<ArrayRef> = Vec::with_capacity(mod_sf.len());
    for f in mod_sf.iter() {
        let child = match f.name().as_str() {
            "name" => cast_if_needed(
                Arc::new(StringArray::from(mod_names.clone())),
                f.data_type(),
            )?,
            "accession" => {
                cast_if_needed(Arc::new(StringArray::from(mod_accs.clone())), f.data_type())?
            }
            "positions" => {
                let (pos_large, pos_ef, pos_sf) = unwrap_list_struct("positions", f.data_type())?;
                let mut pos_children: Vec<ArrayRef> = Vec::with_capacity(pos_sf.len());
                for pf in pos_sf.iter() {
                    let pc = match pf.name().as_str() {
                        "position" => cast_if_needed(
                            Arc::new(StringArray::from(pos_strs.clone())),
                            pf.data_type(),
                        )?,
                        "scores" => cast_if_needed(
                            Arc::new(Float64Array::from(pos_scores.clone())),
                            pf.data_type(),
                        )?,
                        _ => new_null_array(pf.data_type(), total_pos),
                    };
                    pos_children.push(pc);
                }
                let pos_struct = StructArray::try_new(pos_sf, pos_children, None)?;
                wrap_list_array(pos_large, pos_ef, &pos_lengths, Arc::new(pos_struct))?
            }
            _ => new_null_array(f.data_type(), total_mods),
        };
        mod_children.push(child);
    }

    let mod_struct = StructArray::try_new(mod_sf, mod_children, None)?;
    wrap_list_array(outer_large, outer_ef, &outer_lengths, Arc::new(mod_struct))
}

fn build_additional_scores_array(
    elem_field: Arc<Field>,
    struct_fields: Fields,
    ordered: &[&PsmRecord],
) -> Result<ArrayRef, IdParquetError> {
    let mut lengths = Vec::with_capacity(ordered.len());
    let mut names = StringBuilder::new();
    let mut values = Float64Builder::new();
    let mut higher = BooleanBuilder::new();
    for psm in ordered {
        lengths.push(psm.additional_scores.len());
        for sc in &psm.additional_scores {
            names.append_value(&sc.score_name);
            values.append_value(sc.score_value);
            match sc.higher_better {
                Some(b) => higher.append_value(b),
                None => higher.append_null(),
            }
        }
    }
    let st = StructArray::try_new(
        struct_fields,
        vec![
            Arc::new(names.finish()),
            Arc::new(values.finish()),
            Arc::new(higher.finish()),
        ],
        None,
    )?;
    wrap_list_array(false, elem_field, &lengths, Arc::new(st))
}

fn build_protein_accessions_array(
    elem_field: Arc<Field>,
    struct_fields: Fields,
    ordered: &[&PsmRecord],
) -> Result<ArrayRef, IdParquetError> {
    let mut lengths = Vec::with_capacity(ordered.len());
    let mut accs = StringBuilder::new();
    let mut before = StringBuilder::new();
    let mut after = StringBuilder::new();
    let mut starts = Int32Builder::new();
    let mut ends = Int32Builder::new();
    for psm in ordered {
        lengths.push(psm.protein_accessions.len());
        for ev in &psm.protein_accessions {
            accs.append_value(&ev.accession);
            before.append_value(&ev.aa_before);
            after.append_value(&ev.aa_after);
            starts.append_value(ev.start);
            ends.append_value(ev.end);
        }
    }
    let st = StructArray::try_new(
        struct_fields,
        vec![
            Arc::new(accs.finish()),
            Arc::new(before.finish()),
            Arc::new(after.finish()),
            Arc::new(starts.finish()),
            Arc::new(ends.finish()),
        ],
        None,
    )?;
    wrap_list_array(false, elem_field, &lengths, Arc::new(st))
}

fn build_null_f32_list(n: usize) -> ArrayRef {
    let ef = Arc::new(Field::new("element", DataType::Float32, true));
    let mut lb = ListBuilder::new(Float32Builder::new()).with_field(ef);
    for _ in 0..n {
        lb.append_null();
    }
    Arc::new(lb.finish())
}

fn build_null_i32_list(n: usize) -> ArrayRef {
    let ef = Arc::new(Field::new("element", DataType::Int32, true));
    let mut lb = ListBuilder::new(Int32Builder::new()).with_field(ef);
    for _ in 0..n {
        lb.append_null();
    }
    Arc::new(lb.finish())
}

fn build_null_str_list(n: usize) -> ArrayRef {
    let ef = Arc::new(Field::new("element", DataType::Utf8, true));
    let mut lb = ListBuilder::new(StringBuilder::new()).with_field(ef);
    for _ in 0..n {
        lb.append_null();
    }
    Arc::new(lb.finish())
}

fn default_mod_fields() -> (Arc<Field>, Fields, Arc<Field>, Fields) {
    let psf = Fields::from(vec![
        Field::new("position", DataType::Utf8, true),
        Field::new("scores", DataType::Float64, true),
    ]);
    let pef = Arc::new(Field::new("element", DataType::Struct(psf.clone()), true));
    let sf = Fields::from(vec![
        Field::new("name", DataType::Utf8, true),
        Field::new("accession", DataType::Utf8, true),
        Field::new("positions", DataType::List(pef.clone()), true),
    ]);
    let ef = Arc::new(Field::new("element", DataType::Struct(sf.clone()), true));
    (ef, sf, pef, psf)
}
