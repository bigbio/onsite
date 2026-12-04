//! Arrow/Parquet reader for `idParquet` (`psms.parquet` and `proteins.parquet`).

use std::collections::HashMap;
use std::fs::File;
use std::io::{ErrorKind, Read, Seek, SeekFrom};
use std::path::Path;

use arrow::array::ArrayRef;
use arrow::compute::concat_batches;
use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use onsite_core::psm::{ProteinRecord, PsmRecord};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rayon::prelude::*;

use crate::idparquet::codec::{
    bool_at_any, extract_additional_scores, extract_metavalues, extract_modifications,
    extract_protein_accessions, f64_at_any, i32_at_any, str_at_any,
};
use crate::idparquet::{resolve_idparquet_path, IdParquetDataset, IdParquetError, COMPANION_FILES};

fn read_concatenated_from_file(file: File) -> Result<(SchemaRef, RecordBatch), IdParquetError> {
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
    Ok((schema, batch))
}

struct PsmColumns<'a> {
    seq: Option<&'a ArrayRef>,
    pf: Option<&'a ArrayRef>,
    charge: Option<&'a ArrayRef>,
    pep: Option<&'a ArrayRef>,
    decoy: Option<&'a ArrayRef>,
    calc_mz: Option<&'a ArrayRef>,
    obs_mz: Option<&'a ArrayRef>,
    ref_file: Option<&'a ArrayRef>,
    scan: Option<&'a ArrayRef>,
    rt: Option<&'a ArrayRef>,
    spec_ref: Option<&'a ArrayRef>,
    score: Option<&'a ArrayRef>,
    score_type: Option<&'a ArrayRef>,
    higher: Option<&'a ArrayRef>,
    hit_idx: Option<&'a ArrayRef>,
    pep_idx: Option<&'a ArrayRef>,
    run_id: Option<&'a ArrayRef>,
    psm_mv: Option<&'a ArrayRef>,
    spec_mv: Option<&'a ArrayRef>,
    add_scores: Option<&'a ArrayRef>,
    mods: Option<&'a ArrayRef>,
    prot_acc: Option<&'a ArrayRef>,
}

impl<'a> PsmColumns<'a> {
    fn from_batch(batch: &'a RecordBatch) -> Self {
        Self {
            seq: batch.column_by_name("sequence"),
            pf: batch.column_by_name("peptidoform"),
            charge: batch.column_by_name("precursor_charge"),
            pep: batch.column_by_name("posterior_error_probability"),
            decoy: batch.column_by_name("is_decoy"),
            calc_mz: batch.column_by_name("calculated_mz"),
            obs_mz: batch.column_by_name("observed_mz"),
            ref_file: batch.column_by_name("reference_file_name"),
            scan: batch.column_by_name("scan"),
            rt: batch.column_by_name("rt"),
            spec_ref: batch.column_by_name("spectrum_reference"),
            score: batch.column_by_name("score"),
            score_type: batch.column_by_name("score_type"),
            higher: batch.column_by_name("higher_score_better"),
            hit_idx: batch.column_by_name("hit_index"),
            pep_idx: batch.column_by_name("peptide_identification_index"),
            run_id: batch.column_by_name("run_identifier"),
            psm_mv: batch.column_by_name("psm_metavalues"),
            spec_mv: batch.column_by_name("spectrum_metavalues"),
            add_scores: batch.column_by_name("additional_scores"),
            mods: batch.column_by_name("modifications"),
            prot_acc: batch.column_by_name("protein_accessions"),
        }
    }

    fn extract_row(&self, row: usize) -> PsmRecord {
        let sequence = str_at_any(self.seq, row);
        let pf = str_at_any(self.pf, row);
        let peptidoform = if pf.is_empty() { sequence.clone() } else { pf };
        let mut psm_metavalues = self
            .psm_mv
            .map(|c| extract_metavalues(c, row))
            .unwrap_or_default();
        let mut search_rank: Option<i32> = None;
        psm_metavalues.retain(|mv| {
            if mv.name == "onsite:search_rank" {
                if let Ok(r) = mv.value.trim().parse::<i32>() {
                    if r > 0 {
                        search_rank = Some(r);
                    }
                }
                return false;
            }
            true
        });
        PsmRecord {
            row_index: row,
            sequence,
            peptidoform,
            modifications: self
                .mods
                .map(|c| extract_modifications(c, row))
                .unwrap_or_default(),
            precursor_charge: i32_at_any(self.charge, row, 0),
            posterior_error_probability: f64_at_any(self.pep, row, f64::NAN),
            is_decoy: bool_at_any(self.decoy, row, false),
            calculated_mz: f64_at_any(self.calc_mz, row, f64::NAN),
            observed_mz: f64_at_any(self.obs_mz, row, f64::NAN),
            reference_file_name: str_at_any(self.ref_file, row),
            scan: i32_at_any(self.scan, row, -1),
            rt: f64_at_any(self.rt, row, f64::NAN),
            spectrum_reference: str_at_any(self.spec_ref, row),
            score: f64_at_any(self.score, row, 0.0),
            score_type: str_at_any(self.score_type, row),
            higher_score_better: bool_at_any(self.higher, row, true),
            hit_index: i32_at_any(self.hit_idx, row, 0),
            search_rank,
            peptide_identification_index: i32_at_any(self.pep_idx, row, row as i32),
            psm_metavalues,
            spectrum_metavalues: self
                .spec_mv
                .map(|c| extract_metavalues(c, row))
                .unwrap_or_default(),
            run_identifier: str_at_any(self.run_id, row),
            additional_scores: self
                .add_scores
                .map(|c| extract_additional_scores(c, row))
                .unwrap_or_default(),
            protein_accessions: self
                .prot_acc
                .map(|c| extract_protein_accessions(c, row))
                .unwrap_or_default(),
        }
    }
}

/// Load all PSMs from an `idParquet` directory while retaining the full source Arrow batch.
pub fn read_idparquet<P: AsRef<Path>>(path: P) -> Result<IdParquetDataset, IdParquetError> {
    let (dir, psms_path) = resolve_idparquet_path(path)?;
    let psms_file = File::open(&psms_path)?;
    let psms_fingerprint = psms_file
        .metadata()
        .ok()
        .map(|m| (m.len(), m.modified().ok()));
    let (schema, batch) = read_concatenated_from_file(psms_file)?;

    let n_rows = batch.num_rows();
    if n_rows > 0
        && batch.column_by_name("peptidoform").is_none()
        && batch.column_by_name("sequence").is_none()
    {
        return Err(IdParquetError::MissingColumn("peptidoform".to_string()));
    }

    let cols = PsmColumns::from_batch(&batch);
    let psms: Vec<PsmRecord> = if n_rows >= 2048 {
        (0..n_rows)
            .into_par_iter()
            .map(|row| cols.extract_row(row))
            .collect()
    } else {
        (0..n_rows).map(|row| cols.extract_row(row)).collect()
    };

    let mut companion_snapshots: HashMap<String, Vec<u8>> = HashMap::new();
    let mut proteins = Vec::new();
    for companion in COMPANION_FILES {
        let comp_path = dir.join(companion);
        let mut file = match File::open(&comp_path) {
            Ok(f) => f,
            Err(e) if e.kind() == ErrorKind::NotFound => continue,
            Err(e) => return Err(e.into()),
        };
        let mut raw = Vec::new();
        file.read_to_end(&mut raw)?;
        companion_snapshots.insert(companion.to_string(), raw);
        if companion == "proteins.parquet" {
            file.seek(SeekFrom::Start(0))?;
            proteins = read_proteins_from_file(file)?;
        }
    }

    Ok(IdParquetDataset {
        source_dir: dir,
        schema,
        batch,
        psms,
        proteins,
        companion_snapshots,
        psms_fingerprint,
    })
}

fn read_proteins_from_file(file: File) -> Result<Vec<ProteinRecord>, IdParquetError> {
    let (_schema, batch) = read_concatenated_from_file(file)?;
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
