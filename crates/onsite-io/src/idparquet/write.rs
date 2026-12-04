//! Staged Arrow/Parquet writer for updated and from-scratch `idParquet` directories.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{
    ArrayRef, BooleanArray, Float64Array, Int32Array, ListBuilder, StringArray, StringBuilder,
};
use arrow::datatypes::{DataType, Field, Fields, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use onsite_core::chemistry::{ModDb, PeptideSequence};
use onsite_core::psm::{
    parse_py_site_dict, MetaValue, ModificationEntry, ProteinRecord, PsmRecord,
};

use crate::idparquet::codec::{
    build_additional_scores_array, build_metavalues_array, build_modifications_array,
    build_null_f32_list, build_null_i32_list, build_null_str_list, build_protein_accessions_array,
    build_spec_metavalues_array, cast_if_needed, default_mod_fields,
};
use crate::idparquet::{
    create_unique_tmp_file, normalize_idparquet_out_dir, same_path, write_parquet_staged,
    IdParquetDataset, IdParquetError, COMPANION_FILES,
};

fn select_site_scores(psm: &PsmRecord) -> Option<HashMap<usize, f64>> {
    let st = psm.score_type.to_ascii_lowercase();
    let ordered_keys: [&str; 3] = if st.contains("luciphor") || st.contains("combined") {
        [
            "Luciphor_site_scores",
            "AScore_site_scores",
            "PhosphoRS_site_delta",
        ]
    } else if st == "phosphoscore" || st.contains("ascore") {
        [
            "AScore_site_scores",
            "PhosphoRS_site_delta",
            "Luciphor_site_scores",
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

fn empty_psm_fallback() -> PsmRecord {
    PsmRecord {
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
        search_rank: None,
        peptide_identification_index: 0,
        psm_metavalues: Vec::new(),
        spectrum_metavalues: Vec::new(),
        run_identifier: String::new(),
        additional_scores: Vec::new(),
        protein_accessions: Vec::new(),
    }
}

fn cleanup_staged(staged: &[(PathBuf, PathBuf)]) {
    for (tmp, _) in staged {
        let _ = fs::remove_file(tmp);
    }
}

fn merge_regenerated_mods(
    psm: &PsmRecord,
    regenerated: Vec<ModificationEntry>,
) -> Vec<ModificationEntry> {
    if psm.modifications.is_empty() {
        return regenerated;
    }
    if regenerated.is_empty() && !psm.sequence.is_empty() && psm.peptidoform == psm.sequence {
        return psm.modifications.clone();
    }
    let db = ModDb::global();
    let mut covered_positions: HashSet<String> = HashSet::new();
    let mut covered_unknown_accs: HashSet<String> = HashSet::new();
    for entry in &regenerated {
        for pos in &entry.positions {
            if pos.position.eq_ignore_ascii_case("Unknown.0") {
                covered_unknown_accs.insert(entry.accession.clone());
            } else {
                covered_positions.insert(pos.position.clone());
            }
        }
    }
    let mut merged = regenerated;
    for orig in &psm.modifications {
        let is_managed_mod = orig.accession.eq_ignore_ascii_case("UNIMOD:21")
            || orig.accession.eq_ignore_ascii_case("UNIMOD:99913")
            || orig.name.eq_ignore_ascii_case("Phospho")
            || orig.name.eq_ignore_ascii_case("PhosphoDecoy")
            || db.lookup(&orig.accession, None).is_some()
            || db.lookup(&orig.name, None).is_some();
        let preserved_positions: Vec<_> = orig
            .positions
            .iter()
            .filter(|p| {
                if p.position.eq_ignore_ascii_case("Unknown.0") {
                    !covered_unknown_accs.contains(&orig.accession)
                } else {
                    !is_managed_mod && !covered_positions.contains(&p.position)
                }
            })
            .cloned()
            .collect();
        if !preserved_positions.is_empty() {
            merged.push(ModificationEntry {
                name: orig.name.clone(),
                accession: orig.accession.clone(),
                positions: preserved_positions,
            });
        }
    }
    merged
}

fn enrich_search_rank_metavalues(psms: &[&PsmRecord]) -> Vec<PsmRecord> {
    psms.iter()
        .map(|p| {
            let mut cloned = (*p).clone();
            if let Some(r) = cloned.search_rank {
                if r > 0
                    && !cloned
                        .psm_metavalues
                        .iter()
                        .any(|m| m.name == "onsite:search_rank")
                {
                    cloned.psm_metavalues.push(MetaValue {
                        name: "onsite:search_rank".to_string(),
                        value: r.to_string(),
                        value_type: "int".to_string(),
                    });
                }
            }
            cloned
        })
        .collect()
}

fn verify_inplace_source_generation(
    dataset: &IdParquetDataset,
    out_dir: &Path,
) -> Result<(), IdParquetError> {
    if let Some((orig_len, orig_mtime)) = dataset.psms_fingerprint {
        let cur_meta = fs::metadata(out_dir.join("psms.parquet"))?;
        let cur_mtime = cur_meta.modified().ok();
        if cur_meta.len() != orig_len || (orig_mtime.is_some() && cur_mtime != orig_mtime) {
            return Err(std::io::Error::other(format!(
                "source idParquet '{}' changed on disk since it was read; aborting in-place update",
                out_dir.display()
            ))
            .into());
        }
    }
    for companion in COMPANION_FILES {
        let path = out_dir.join(companion);
        match dataset.companion_snapshots.get(companion) {
            Some(raw) => {
                let meta = fs::metadata(&path).map_err(|_| {
                    std::io::Error::other(format!(
                        "source companion '{}' removed on disk since read; aborting in-place update",
                        path.display()
                    ))
                })?;
                if meta.len() != raw.len() as u64 {
                    return Err(std::io::Error::other(format!(
                        "source companion '{}' changed on disk since read; aborting in-place update",
                        path.display()
                    ))
                    .into());
                }
            }
            None => {
                if path.exists() {
                    return Err(std::io::Error::other(format!(
                        "unexpected companion '{}' appeared since read; aborting in-place update",
                        path.display()
                    ))
                    .into());
                }
            }
        }
    }
    Ok(())
}

fn commit_staged(
    out_dir: &Path,
    staged: &[(PathBuf, PathBuf)],
    removals: &[PathBuf],
) -> Result<(), IdParquetError> {
    if staged.len() == 1 && removals.is_empty() {
        let (tmp, dst) = &staged[0];
        if let Err(e) = fs::rename(tmp, dst) {
            let _ = fs::remove_file(tmp);
            return Err(e.into());
        }
        return Ok(());
    }
    let mut backups: Vec<(PathBuf, Option<PathBuf>)> =
        Vec::with_capacity(staged.len() + removals.len());
    for (tmp, dst) in staged {
        let backup = match backup_existing(out_dir, dst) {
            Ok(b) => b,
            Err(e) => {
                rollback_staged(&backups, staged);
                return Err(e);
            }
        };
        if let Err(e) = fs::rename(tmp, dst) {
            if let Some(ref bak) = backup {
                let _ = fs::rename(bak, dst);
            }
            rollback_staged(&backups, staged);
            return Err(e.into());
        }
        backups.push((dst.clone(), backup));
    }
    for rm_dst in removals {
        if !rm_dst.exists() {
            continue;
        }
        let backup = match backup_existing(out_dir, rm_dst) {
            Ok(b) => b,
            Err(e) => {
                rollback_staged(&backups, staged);
                return Err(e);
            }
        };
        backups.push((rm_dst.clone(), backup));
    }
    for (_, bak_opt) in backups {
        if let Some(bak) = bak_opt {
            let _ = fs::remove_file(bak);
        }
    }
    Ok(())
}

fn backup_existing(out_dir: &Path, dst: &Path) -> Result<Option<PathBuf>, IdParquetError> {
    let meta = match fs::symlink_metadata(dst) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    if meta.is_dir() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("cannot replace directory {}", dst.display()),
        )
        .into());
    }
    let stem = dst
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "file".to_string());
    let (bak, _f) = create_unique_tmp_file(out_dir, &format!("{stem}.bak"))?;
    let _ = fs::remove_file(&bak);
    fs::rename(dst, &bak)?;
    Ok(Some(bak))
}

fn rollback_staged(backups: &[(PathBuf, Option<PathBuf>)], staged: &[(PathBuf, PathBuf)]) {
    for (dst, bak_opt) in backups.iter().rev() {
        let _ = fs::remove_file(dst);
        if let Some(bak) = bak_opt {
            let _ = fs::rename(bak, dst);
        }
    }
    cleanup_staged(staged);
}

fn default_metavalues_field(name: &str) -> Field {
    let mv_sf = Fields::from(vec![
        Field::new("name", DataType::Utf8, true),
        Field::new("value", DataType::Utf8, true),
        Field::new("value_type", DataType::Utf8, true),
    ]);
    let mv_ef = Arc::new(Field::new("element", DataType::Struct(mv_sf), true));
    Field::new(name, DataType::List(mv_ef), true)
}

fn build_updated_batch(
    dataset: &IdParquetDataset,
    updated_psms: &[PsmRecord],
) -> Result<(SchemaRef, RecordBatch), IdParquetError> {
    let schema = dataset.schema.clone();
    let n_rows = dataset.batch.num_rows();
    let mut by_row: Vec<Option<&PsmRecord>> = vec![None; n_rows];
    for psm in updated_psms {
        if psm.row_index < n_rows {
            by_row[psm.row_index] = Some(psm);
        }
    }
    let fallback = empty_psm_fallback();
    let ordered: Vec<&PsmRecord> = (0..n_rows)
        .map(|i| {
            by_row[i]
                .or_else(|| dataset.psms.get(i))
                .unwrap_or(&fallback)
        })
        .collect();

    let mut out_fields: Vec<Arc<Field>> = schema.fields().iter().cloned().collect();
    let mut new_columns: Vec<ArrayRef> = dataset.batch.columns().to_vec();

    let pf_arr: ArrayRef = Arc::new(
        ordered
            .iter()
            .map(|p| Some(p.peptidoform.as_str()))
            .collect::<StringArray>(),
    );
    if let Ok(pf_idx) = schema.index_of("peptidoform") {
        new_columns[pf_idx] = cast_if_needed(pf_arr, schema.field(pf_idx).data_type())?;
    } else {
        out_fields.push(Arc::new(Field::new("peptidoform", DataType::Utf8, true)));
        new_columns.push(pf_arr);
    }

    let enriched = enrich_search_rank_metavalues(&ordered);
    let enriched_refs: Vec<&PsmRecord> = enriched.iter().collect();
    if let Ok(mv_idx) = schema.index_of("psm_metavalues") {
        new_columns[mv_idx] = build_metavalues_array(
            schema.field(mv_idx),
            &enriched_refs,
            Some(dataset.batch.column(mv_idx)),
        )?;
    } else {
        let field = default_metavalues_field("psm_metavalues");
        let arr = build_metavalues_array(&field, &enriched_refs, None)?;
        out_fields.push(Arc::new(field));
        new_columns.push(arr);
    }

    let mods_per_row: Vec<Vec<ModificationEntry>> = ordered
        .iter()
        .enumerate()
        .map(|(row_i, p)| {
            if by_row[row_i].is_none() {
                return p.modifications.clone();
            }
            let ss = select_site_scores(p);
            match PeptideSequence::parse(&p.peptidoform) {
                Ok(seq) => merge_regenerated_mods(p, seq.to_idparquet_modifications(ss.as_ref())),
                Err(_) => p.modifications.clone(),
            }
        })
        .collect();
    if let Ok(mods_idx) = schema.index_of("modifications") {
        new_columns[mods_idx] = build_modifications_array(
            schema.field(mods_idx),
            &mods_per_row,
            Some(dataset.batch.column(mods_idx)),
        )?;
    } else {
        let (mod_ef, _, _, _) = default_mod_fields();
        let field = Field::new("modifications", DataType::List(mod_ef), true);
        let arr = build_modifications_array(&field, &mods_per_row, None)?;
        out_fields.push(Arc::new(field));
        new_columns.push(arr);
    }

    let out_schema = Arc::new(Schema::new_with_metadata(
        out_fields,
        schema.metadata().clone(),
    ));
    let batch = RecordBatch::try_new(out_schema.clone(), new_columns)?;
    Ok((out_schema, batch))
}

fn stage_snapshot_companions(
    snapshots: &HashMap<String, Vec<u8>>,
    out_dir: &Path,
    staged: &mut Vec<(PathBuf, PathBuf)>,
) -> Result<(), IdParquetError> {
    for companion in COMPANION_FILES {
        let Some(raw) = snapshots.get(companion) else {
            continue;
        };
        let dst = out_dir.join(companion);
        let (tmp, mut file) = match create_unique_tmp_file(out_dir, companion) {
            Ok(v) => v,
            Err(e) => {
                cleanup_staged(staged);
                return Err(e.into());
            }
        };
        if let Err(e) = file.write_all(raw).and_then(|()| file.flush()) {
            let _ = fs::remove_file(&tmp);
            cleanup_staged(staged);
            return Err(e.into());
        }
        staged.push((tmp, dst));
    }
    Ok(())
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
    let (out_schema, out_batch) = build_updated_batch(dataset, updated_psms)?;
    fs::create_dir_all(&out_dir)?;

    let in_place = same_path(&dataset.source_dir, &out_dir);
    if in_place {
        verify_inplace_source_generation(dataset, &out_dir)?;
    }
    let mut staged = vec![(
        write_parquet_staged(&out_dir, "psms.parquet", out_schema, &out_batch)?,
        out_dir.join("psms.parquet"),
    )];
    let mut removals: Vec<PathBuf> = Vec::new();
    if !in_place {
        stage_snapshot_companions(&dataset.companion_snapshots, &out_dir, &mut staged)?;
        for companion in COMPANION_FILES {
            if !dataset.companion_snapshots.contains_key(companion) {
                removals.push(out_dir.join(companion));
            }
        }
    }
    commit_staged(&out_dir, &staged, &removals)?;
    Ok(out_dir)
}

struct ScratchSchemaParts {
    schema: SchemaRef,
    mod_field: Field,
    psm_mv_field: Field,
    spec_mv_field: Field,
    add_ef: Arc<Field>,
    add_sf: Fields,
    pa_ef: Arc<Field>,
    pa_sf: Fields,
}

fn build_scratch_schema() -> ScratchSchemaParts {
    let (mod_ef, _, _, _) = default_mod_fields();
    let mv_sf = Fields::from(vec![
        Field::new("name", DataType::Utf8, true),
        Field::new("value", DataType::Utf8, true),
        Field::new("value_type", DataType::Utf8, true),
    ]);
    let mv_ef = Arc::new(Field::new("element", DataType::Struct(mv_sf), true));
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

    ScratchSchemaParts {
        schema,
        mod_field,
        psm_mv_field,
        spec_mv_field,
        add_ef,
        add_sf,
        pa_ef,
        pa_sf,
    }
}

fn build_scratch_batch(
    parts: &ScratchSchemaParts,
    psms: &[PsmRecord],
) -> Result<RecordBatch, IdParquetError> {
    let raw_refs: Vec<&PsmRecord> = psms.iter().collect();
    let enriched_psms = enrich_search_rank_metavalues(&raw_refs);
    let refs: Vec<&PsmRecord> = enriched_psms.iter().collect();
    let mods_per_row: Vec<Vec<ModificationEntry>> = psms
        .iter()
        .map(|p| {
            let ss = select_site_scores(p);
            match PeptideSequence::parse(&p.peptidoform) {
                Ok(seq) => merge_regenerated_mods(p, seq.to_idparquet_modifications(ss.as_ref())),
                Err(_) => p.modifications.clone(),
            }
        })
        .collect();
    let columns: Vec<ArrayRef> = vec![
        Arc::new(
            psms.iter()
                .map(|p| Some(p.sequence.as_str()))
                .collect::<StringArray>(),
        ),
        Arc::new(
            psms.iter()
                .map(|p| Some(p.peptidoform.as_str()))
                .collect::<StringArray>(),
        ),
        build_modifications_array(&parts.mod_field, &mods_per_row, None)?,
        Arc::new(
            psms.iter()
                .map(|p| Some(p.precursor_charge))
                .collect::<Int32Array>(),
        ),
        Arc::new(
            psms.iter()
                .map(|p| Some(p.posterior_error_probability))
                .collect::<Float64Array>(),
        ),
        Arc::new(
            psms.iter()
                .map(|p| Some(p.is_decoy))
                .collect::<BooleanArray>(),
        ),
        Arc::new(
            psms.iter()
                .map(|p| Some(p.calculated_mz))
                .collect::<Float64Array>(),
        ),
        Arc::new(
            psms.iter()
                .map(|p| Some(p.observed_mz))
                .collect::<Float64Array>(),
        ),
        build_additional_scores_array(parts.add_ef.clone(), parts.add_sf.clone(), &refs)?,
        build_protein_accessions_array(parts.pa_ef.clone(), parts.pa_sf.clone(), &refs)?,
        Arc::new(
            psms.iter()
                .map(|_| Option::<f64>::None)
                .collect::<Float64Array>(),
        ),
        Arc::new(
            psms.iter()
                .map(|p| Some(p.reference_file_name.as_str()))
                .collect::<StringArray>(),
        ),
        Arc::new(
            psms.iter()
                .map(|_| Option::<&str>::None)
                .collect::<StringArray>(),
        ),
        Arc::new(psms.iter().map(|p| Some(p.scan)).collect::<Int32Array>()),
        Arc::new(psms.iter().map(|p| Some(p.rt)).collect::<Float64Array>()),
        Arc::new(
            psms.iter()
                .map(|_| Option::<f64>::None)
                .collect::<Float64Array>(),
        ),
        Arc::new(
            psms.iter()
                .map(|p| Some(p.spectrum_reference.as_str()))
                .collect::<StringArray>(),
        ),
        Arc::new(psms.iter().map(|p| Some(p.score)).collect::<Float64Array>()),
        Arc::new(
            psms.iter()
                .map(|p| Some(p.score_type.as_str()))
                .collect::<StringArray>(),
        ),
        Arc::new(
            psms.iter()
                .map(|p| Some(p.higher_score_better))
                .collect::<BooleanArray>(),
        ),
        Arc::new(
            psms.iter()
                .map(|p| Some(p.hit_index))
                .collect::<Int32Array>(),
        ),
        Arc::new(
            psms.iter()
                .map(|p| Some(p.peptide_identification_index))
                .collect::<Int32Array>(),
        ),
        build_metavalues_array(&parts.psm_mv_field, &refs, None)?,
        build_spec_metavalues_array(&parts.spec_mv_field, &refs)?,
        Arc::new(
            psms.iter()
                .map(|p| (!p.run_identifier.is_empty()).then_some(p.run_identifier.as_str()))
                .collect::<StringArray>(),
        ),
        build_null_f32_list(psms.len()),
        build_null_f32_list(psms.len()),
        build_null_i32_list(psms.len()),
        build_null_str_list(psms.len()),
    ];
    Ok(RecordBatch::try_new(parts.schema.clone(), columns)?)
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

    let parts = build_scratch_schema();
    let out_batch = build_scratch_batch(&parts, psms)?;

    let mut staged = Vec::with_capacity(4);
    staged.push((
        write_parquet_staged(&out_dir, "psms.parquet", parts.schema, &out_batch)?,
        out_dir.join("psms.parquet"),
    ));
    let companions: [(&str, Result<PathBuf, IdParquetError>); 3] = [
        (
            "proteins.parquet",
            stage_proteins_parquet(&out_dir, proteins, psms),
        ),
        (
            "search_params.parquet",
            stage_minimal_search_params(&out_dir, psms),
        ),
        (
            "protein_groups.parquet",
            stage_minimal_protein_groups(&out_dir),
        ),
    ];
    for (name, res) in companions {
        match res {
            Ok(tmp) => staged.push((tmp, out_dir.join(name))),
            Err(e) => {
                cleanup_staged(&staged);
                return Err(e);
            }
        }
    }

    commit_staged(&out_dir, &staged, &[])?;
    Ok(out_dir)
}

fn collect_unique_proteins(proteins: &[ProteinRecord], psms: &[PsmRecord]) -> Vec<ProteinRecord> {
    let mut seen: HashSet<(String, String)> = HashSet::new();
    let mut rows: Vec<ProteinRecord> = Vec::new();
    for p in proteins {
        if !p.accession.is_empty() && seen.insert((p.run_identifier.clone(), p.accession.clone())) {
            rows.push(p.clone());
        }
    }
    for psm in psms {
        for ev in &psm.protein_accessions {
            if !ev.accession.is_empty()
                && seen.insert((psm.run_identifier.clone(), ev.accession.clone()))
            {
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
    rows
}

fn stage_proteins_parquet(
    out_dir: &Path,
    proteins: &[ProteinRecord],
    psms: &[PsmRecord],
) -> Result<PathBuf, IdParquetError> {
    let rows = collect_unique_proteins(proteins, psms);
    let schema = Arc::new(Schema::new(vec![
        Field::new("accession", DataType::Utf8, false),
        Field::new("score", DataType::Float64, false),
        Field::new("rank", DataType::Int32, false),
        Field::new("sequence", DataType::Utf8, true),
        Field::new("description", DataType::Utf8, true),
        Field::new("is_decoy", DataType::Boolean, true),
        Field::new("run_identifier", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(
                rows.iter()
                    .map(|r| Some(r.accession.as_str()))
                    .collect::<StringArray>(),
            ),
            Arc::new(rows.iter().map(|r| Some(r.score)).collect::<Float64Array>()),
            Arc::new(rows.iter().map(|r| Some(r.rank)).collect::<Int32Array>()),
            Arc::new(
                rows.iter()
                    .map(|r| Some(r.sequence.as_str()))
                    .collect::<StringArray>(),
            ),
            Arc::new(
                rows.iter()
                    .map(|r| Some(r.description.as_str()))
                    .collect::<StringArray>(),
            ),
            Arc::new(
                rows.iter()
                    .map(|r| Some(r.is_decoy))
                    .collect::<BooleanArray>(),
            ),
            Arc::new(
                rows.iter()
                    .map(|r| Some(r.run_identifier.as_str()))
                    .collect::<StringArray>(),
            ),
        ],
    )?;
    write_parquet_staged(out_dir, "proteins.parquet", schema, &batch)
}

fn stage_minimal_search_params(
    out_dir: &Path,
    psms: &[PsmRecord],
) -> Result<PathBuf, IdParquetError> {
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
    write_parquet_staged(out_dir, "search_params.parquet", schema, &batch)
}

fn stage_minimal_protein_groups(out_dir: &Path) -> Result<PathBuf, IdParquetError> {
    let str_ef = Arc::new(Field::new("element", DataType::Utf8, true));
    let schema = Arc::new(Schema::new(vec![
        Field::new("group_type", DataType::Utf8, false),
        Field::new("probability", DataType::Float64, false),
        Field::new("accessions", DataType::List(str_ef), false),
        Field::new("run_identifier", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::new_empty(schema.clone());
    write_parquet_staged(out_dir, "protein_groups.parquet", schema, &batch)
}
