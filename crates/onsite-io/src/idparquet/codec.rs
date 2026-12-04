//! Arrow column reading and construction helpers for `idParquet`.

use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::Arc;

use arrow::array::{
    new_null_array, Array, ArrayRef, BooleanArray, BooleanBuilder, Float32Array, Float32Builder,
    Float64Array, Float64Builder, Int16Array, Int32Array, Int32Builder, Int64Array, Int8Array,
    LargeListArray, LargeStringArray, ListArray, ListBuilder, StringArray, StringBuilder,
    StringViewArray, StructArray, UInt32Array, UInt64Array,
};
use arrow::buffer::OffsetBuffer;
use arrow::compute::{cast, take};
use arrow::datatypes::{DataType, Field, Fields};
use onsite_core::psm::{
    AdditionalScore, MetaValue, ModPosition, ModificationEntry, ProteinEvidence, PsmRecord,
};

use crate::idparquet::IdParquetError;

pub(crate) fn str_at_any(col: Option<&ArrayRef>, row: usize) -> String {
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

pub(crate) fn i32_at_any(col: Option<&ArrayRef>, row: usize, default: i32) -> i32 {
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

pub(crate) fn f64_at_any(col: Option<&ArrayRef>, row: usize, default: f64) -> f64 {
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

pub(crate) fn opt_f64_at_any(col: Option<&ArrayRef>, row: usize) -> Option<f64> {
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

pub(crate) fn bool_at_any(col: Option<&ArrayRef>, row: usize, default: bool) -> bool {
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

fn list_struct_range(arr: &ArrayRef, row: usize) -> Option<(&StructArray, usize, usize)> {
    if arr.is_null(row) {
        return None;
    }
    if let Some(la) = arr.as_any().downcast_ref::<ListArray>() {
        let offsets = la.value_offsets();
        let start = offsets[row] as usize;
        let end = offsets[row + 1] as usize;
        let st = la.values().as_any().downcast_ref::<StructArray>()?;
        return Some((st, start, end));
    }
    if let Some(la) = arr.as_any().downcast_ref::<LargeListArray>() {
        let offsets = la.value_offsets();
        let start = offsets[row] as usize;
        let end = offsets[row + 1] as usize;
        let st = la.values().as_any().downcast_ref::<StructArray>()?;
        return Some((st, start, end));
    }
    None
}

pub(crate) fn extract_metavalues(list: &ArrayRef, row: usize) -> Vec<MetaValue> {
    let Some((st, start, end)) = list_struct_range(list, row) else {
        return Vec::new();
    };
    let names = st.column_by_name("name");
    let values = st.column_by_name("value");
    let types = st.column_by_name("value_type");

    let mut out = Vec::with_capacity(end.saturating_sub(start));
    for i in start..end {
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

pub(crate) fn extract_additional_scores(list: &ArrayRef, row: usize) -> Vec<AdditionalScore> {
    let Some((st, start, end)) = list_struct_range(list, row) else {
        return Vec::new();
    };
    let names = st.column_by_name("score_name");
    let values = st.column_by_name("score_value");
    let higher = st
        .column_by_name("higher_better")
        .and_then(|c| c.as_any().downcast_ref::<BooleanArray>());

    let mut out = Vec::with_capacity(end.saturating_sub(start));
    for i in start..end {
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

fn extract_mod_positions(pos_lists: Option<&ArrayRef>, row: usize) -> Vec<ModPosition> {
    let Some(pl) = pos_lists else {
        return Vec::new();
    };
    let Some((pst, start, end)) = list_struct_range(pl, row) else {
        return Vec::new();
    };
    let pcol = pst.column_by_name("position");
    let scol = pst.column_by_name("scores");
    let mut positions = Vec::with_capacity(end.saturating_sub(start));
    for j in start..end {
        if pst.is_null(j) {
            continue;
        }
        positions.push(ModPosition {
            position: str_at_any(pcol, j),
            scores: opt_f64_at_any(scol, j),
        });
    }
    positions
}

pub(crate) fn extract_modifications(list: &ArrayRef, row: usize) -> Vec<ModificationEntry> {
    let Some((st, start, end)) = list_struct_range(list, row) else {
        return Vec::new();
    };
    let names = st.column_by_name("name");
    let accs = st.column_by_name("accession");
    let pos_lists = st.column_by_name("positions");

    let mut out = Vec::with_capacity(end.saturating_sub(start));
    for i in start..end {
        if st.is_null(i) {
            continue;
        }
        out.push(ModificationEntry {
            name: str_at_any(names, i),
            accession: str_at_any(accs, i),
            positions: extract_mod_positions(pos_lists, i),
        });
    }
    out
}

pub(crate) fn extract_protein_accessions(list: &ArrayRef, row: usize) -> Vec<ProteinEvidence> {
    let Some((st, start, end)) = list_struct_range(list, row) else {
        return Vec::new();
    };
    let accs = st.column_by_name("accession");
    let before = st.column_by_name("aa_before");
    let after = st.column_by_name("aa_after");
    let starts = st.column_by_name("start");
    let ends = st.column_by_name("end");

    let mut out = Vec::with_capacity(end.saturating_sub(start));
    for i in start..end {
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

pub(crate) fn cast_if_needed(arr: ArrayRef, target: &DataType) -> Result<ArrayRef, IdParquetError> {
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

fn flatten_list_struct(arr: &ArrayRef) -> Option<(Vec<(usize, usize)>, &StructArray)> {
    if let Some(la) = arr.as_any().downcast_ref::<ListArray>() {
        let st = la.values().as_any().downcast_ref::<StructArray>()?;
        let offsets = la.value_offsets();
        let ranges = (0..la.len())
            .map(|row| {
                if la.is_null(row) {
                    (0, 0)
                } else {
                    (offsets[row] as usize, offsets[row + 1] as usize)
                }
            })
            .collect();
        return Some((ranges, st));
    }
    if let Some(la) = arr.as_any().downcast_ref::<LargeListArray>() {
        let st = la.values().as_any().downcast_ref::<StructArray>()?;
        let offsets = la.value_offsets();
        let ranges = (0..la.len())
            .map(|row| {
                if la.is_null(row) {
                    (0, 0)
                } else {
                    (offsets[row] as usize, offsets[row + 1] as usize)
                }
            })
            .collect();
        return Some((ranges, st));
    }
    None
}

fn extension_null_array(
    parent_col: &str,
    field: &Field,
    len: usize,
) -> Result<ArrayRef, IdParquetError> {
    if !field.is_nullable() {
        return Err(IdParquetError::UnsupportedSchema(
            parent_col.to_string(),
            format!(
                "cannot populate required non-nullable extension field '{}'",
                field.name()
            ),
        ));
    }
    Ok(new_null_array(field.data_type(), len))
}

fn take_extension_field(
    parent_col: &str,
    field: &Field,
    src_struct: Option<&StructArray>,
    indices: Option<&UInt32Array>,
    len: usize,
) -> Result<ArrayRef, IdParquetError> {
    if let (Some(st), Some(idx_arr)) = (src_struct, indices) {
        if let Some(src_col) = st.column_by_name(field.name()) {
            if !field.is_nullable() && idx_arr.null_count() > 0 {
                return Err(IdParquetError::UnsupportedSchema(
                    parent_col.to_string(),
                    format!(
                        "cannot populate required non-nullable extension field '{}' for new entries",
                        field.name()
                    ),
                ));
            }
            let taken = take(src_col.as_ref(), idx_arr, None)?;
            return cast_if_needed(taken, field.data_type());
        }
    }
    extension_null_array(parent_col, field, len)
}

fn match_metavalue_source_indices(
    slices: &[&[MetaValue]],
    row_ranges: &[(usize, usize)],
    src_st: &StructArray,
) -> UInt32Array {
    let src_names = src_st.column_by_name("name");
    let src_vals = src_st.column_by_name("value");
    let src_types = src_st.column_by_name("value_type");
    let total: usize = slices.iter().map(|s| s.len()).sum();
    let mut indices: Vec<Option<u32>> = Vec::with_capacity(total);

    for (row_i, slice) in slices.iter().enumerate() {
        let (start, end) = row_ranges.get(row_i).copied().unwrap_or((0, 0));
        let mut src_entries: Vec<(usize, String, String, String)> = Vec::new();
        for idx in start..end {
            if !src_st.is_null(idx) {
                src_entries.push((
                    idx,
                    str_at_any(src_names, idx),
                    str_at_any(src_vals, idx),
                    str_at_any(src_types, idx),
                ));
            }
        }
        let mut used = vec![false; src_entries.len()];
        for mv in *slice {
            let found = src_entries
                .iter()
                .enumerate()
                .position(|(k, (_, n, v, t))| {
                    !used[k] && n == &mv.name && v == &mv.value && t == &mv.value_type
                });
            if let Some(k) = found {
                used[k] = true;
                indices.push(Some(src_entries[k].0 as u32));
            } else {
                indices.push(None);
            }
        }
    }
    UInt32Array::from(indices)
}

fn build_metavalues_from_slices(
    target_field: &Field,
    slices: &[&[MetaValue]],
    source_col: Option<&ArrayRef>,
) -> Result<ArrayRef, IdParquetError> {
    let (is_large, elem_field, struct_fields) =
        unwrap_list_struct(target_field.name(), target_field.data_type())?;

    let lengths: Vec<usize> = slices.iter().map(|s| s.len()).collect();
    let total: usize = lengths.iter().sum();

    let has_ext = struct_fields
        .iter()
        .any(|f| !matches!(f.name().as_str(), "name" | "value" | "value_type"));
    let src_flat = if has_ext {
        source_col.and_then(flatten_list_struct)
    } else {
        None
    };
    let take_idx = src_flat
        .as_ref()
        .map(|(ranges, st)| match_metavalue_source_indices(slices, ranges, st));

    let mut children: Vec<ArrayRef> = Vec::with_capacity(struct_fields.len());
    for f in struct_fields.iter() {
        let child = match f.name().as_str() {
            "name" => cast_if_needed(
                Arc::new(StringArray::from_iter_values(
                    slices
                        .iter()
                        .flat_map(|s| s.iter().map(|mv| mv.name.as_str())),
                )),
                f.data_type(),
            )?,
            "value" => cast_if_needed(
                Arc::new(StringArray::from_iter_values(
                    slices
                        .iter()
                        .flat_map(|s| s.iter().map(|mv| mv.value.as_str())),
                )),
                f.data_type(),
            )?,
            "value_type" => cast_if_needed(
                Arc::new(StringArray::from_iter_values(
                    slices
                        .iter()
                        .flat_map(|s| s.iter().map(|mv| mv.value_type.as_str())),
                )),
                f.data_type(),
            )?,
            _ => take_extension_field(
                target_field.name(),
                f,
                src_flat.as_ref().map(|(_, st)| *st),
                take_idx.as_ref(),
                total,
            )?,
        };
        children.push(child);
    }

    let struct_arr = StructArray::try_new(struct_fields, children, None)?;
    wrap_list_array(is_large, elem_field, &lengths, Arc::new(struct_arr))
}

pub(crate) fn build_metavalues_array_with_rank(
    target_field: &Field,
    ordered: &[&PsmRecord],
    source_col: Option<&ArrayRef>,
) -> Result<ArrayRef, IdParquetError> {
    let owned: Vec<Cow<'_, [MetaValue]>> = ordered
        .iter()
        .map(|p| {
            if let Some(r) = p.search_rank {
                if r > 0
                    && !p
                        .psm_metavalues
                        .iter()
                        .any(|m| m.name == "onsite:search_rank")
                {
                    let mut v = Vec::with_capacity(p.psm_metavalues.len() + 1);
                    v.extend_from_slice(&p.psm_metavalues);
                    v.push(MetaValue {
                        name: "onsite:search_rank".to_string(),
                        value: r.to_string(),
                        value_type: "int".to_string(),
                    });
                    return Cow::Owned(v);
                }
            }
            Cow::Borrowed(p.psm_metavalues.as_slice())
        })
        .collect();
    let slices: Vec<&[MetaValue]> = owned.iter().map(|c| c.as_ref()).collect();
    build_metavalues_from_slices(target_field, &slices, source_col)
}

pub(crate) fn build_spec_metavalues_array(
    target_field: &Field,
    ordered: &[&PsmRecord],
) -> Result<ArrayRef, IdParquetError> {
    let slices: Vec<&[MetaValue]> = ordered
        .iter()
        .map(|p| p.spectrum_metavalues.as_slice())
        .collect();
    build_metavalues_from_slices(target_field, &slices, None)
}

fn match_modification_source_indices(
    mods_per_row: &[Vec<ModificationEntry>],
    row_ranges: &[(usize, usize)],
    src_mod_st: &StructArray,
    src_pos_flat: Option<&(Vec<(usize, usize)>, &StructArray)>,
) -> (UInt32Array, UInt32Array) {
    let src_names = src_mod_st.column_by_name("name");
    let src_accs = src_mod_st.column_by_name("accession");
    let total_mods: usize = mods_per_row.iter().map(|v| v.len()).sum();
    let mut mod_indices: Vec<Option<u32>> = Vec::with_capacity(total_mods);
    let mut pos_indices: Vec<Option<u32>> = Vec::new();

    for (row_i, mods) in mods_per_row.iter().enumerate() {
        let (start, end) = row_ranges.get(row_i).copied().unwrap_or((0, 0));
        let mut src_mods: Vec<(usize, String, String)> = Vec::new();
        for idx in start..end {
            if !src_mod_st.is_null(idx) {
                src_mods.push((idx, str_at_any(src_accs, idx), str_at_any(src_names, idx)));
            }
        }
        let mut used_pos_global: HashSet<usize> = HashSet::new();
        for m in mods {
            let mut candidate_mods: Vec<usize> = src_mods
                .iter()
                .filter(|(_, acc, name)| acc == &m.accession && name == &m.name)
                .map(|(idx, _, _)| *idx)
                .collect();
            if candidate_mods.is_empty() {
                candidate_mods = src_mods
                    .iter()
                    .filter(|(_, acc, name)| {
                        (!m.accession.is_empty() && acc == &m.accession)
                            || (!m.name.is_empty() && name == &m.name)
                    })
                    .map(|(idx, _, _)| *idx)
                    .collect();
            }

            let mut matched_mod_owners: Vec<usize> = Vec::new();
            for pos in &m.positions {
                let mut found_pi: Option<(usize, usize)> = None;
                if let Some((pos_ranges, pos_st)) = src_pos_flat {
                    let pcol = pos_st.column_by_name("position");
                    'search: for &mi in &candidate_mods {
                        let (ps, pe) = pos_ranges.get(mi).copied().unwrap_or((0, 0));
                        for pi in ps..pe {
                            if !pos_st.is_null(pi)
                                && !used_pos_global.contains(&pi)
                                && str_at_any(pcol, pi) == pos.position
                            {
                                found_pi = Some((mi, pi));
                                break 'search;
                            }
                        }
                    }
                }
                if let Some((owner_mi, pi)) = found_pi {
                    used_pos_global.insert(pi);
                    matched_mod_owners.push(owner_mi);
                    pos_indices.push(Some(pi as u32));
                } else {
                    pos_indices.push(None);
                }
            }

            let chosen_mod = if candidate_mods.len() == 1 {
                Some(candidate_mods[0] as u32)
            } else if matched_mod_owners.len() == m.positions.len() {
                matched_mod_owners.first().and_then(|&first_owner| {
                    matched_mod_owners
                        .iter()
                        .all(|&o| o == first_owner)
                        .then_some(first_owner as u32)
                })
            } else {
                None
            };
            mod_indices.push(chosen_mod);
        }
    }
    (
        UInt32Array::from(mod_indices),
        UInt32Array::from(pos_indices),
    )
}

fn build_positions_array(
    field: &Field,
    mods_per_row: &[Vec<ModificationEntry>],
    pos_lengths: &[usize],
    total_pos: usize,
    src_pos_st: Option<&StructArray>,
    pos_take_idx: Option<&UInt32Array>,
) -> Result<ArrayRef, IdParquetError> {
    let (pos_large, pos_ef, pos_sf) = unwrap_list_struct("positions", field.data_type())?;
    let mut pos_children: Vec<ArrayRef> = Vec::with_capacity(pos_sf.len());
    for pf in pos_sf.iter() {
        let pc = match pf.name().as_str() {
            "position" => cast_if_needed(
                Arc::new(StringArray::from_iter_values(mods_per_row.iter().flat_map(
                    |ms| {
                        ms.iter()
                            .flat_map(|m| m.positions.iter().map(|p| p.position.as_str()))
                    },
                ))),
                pf.data_type(),
            )?,
            "scores" => cast_if_needed(
                Arc::new(Float64Array::from_iter(mods_per_row.iter().flat_map(
                    |ms| ms.iter().flat_map(|m| m.positions.iter().map(|p| p.scores)),
                ))),
                pf.data_type(),
            )?,
            _ => take_extension_field("positions", pf, src_pos_st, pos_take_idx, total_pos)?,
        };
        pos_children.push(pc);
    }
    let pos_struct = StructArray::try_new(pos_sf, pos_children, None)?;
    wrap_list_array(pos_large, pos_ef, pos_lengths, Arc::new(pos_struct))
}

pub(crate) fn build_modifications_array(
    target_field: &Field,
    mods_per_row: &[Vec<ModificationEntry>],
    source_col: Option<&ArrayRef>,
) -> Result<ArrayRef, IdParquetError> {
    let (outer_large, outer_ef, mod_sf) =
        unwrap_list_struct(target_field.name(), target_field.data_type())?;

    let mut outer_lengths = Vec::with_capacity(mods_per_row.len());
    let total_mods: usize = mods_per_row.iter().map(|v| v.len()).sum();
    let mut pos_lengths = Vec::with_capacity(total_mods);
    let mut total_pos = 0usize;

    for mods in mods_per_row {
        outer_lengths.push(mods.len());
        for m in mods {
            pos_lengths.push(m.positions.len());
            total_pos += m.positions.len();
        }
    }

    let has_mod_ext = mod_sf
        .iter()
        .any(|f| !matches!(f.name().as_str(), "name" | "accession" | "positions"));
    let has_pos_ext = mod_sf
        .iter()
        .find(|f| f.name() == "positions")
        .and_then(|f| unwrap_list_struct("positions", f.data_type()).ok())
        .is_some_and(|(_, _, psf)| {
            psf.iter()
                .any(|pf| !matches!(pf.name().as_str(), "position" | "scores"))
        });

    let src_mod_flat = if has_mod_ext || has_pos_ext {
        source_col.and_then(flatten_list_struct)
    } else {
        None
    };
    let src_pos_flat = src_mod_flat
        .as_ref()
        .and_then(|(_, st)| st.column_by_name("positions"))
        .and_then(flatten_list_struct);
    let take_indices = src_mod_flat.as_ref().map(|(ranges, st)| {
        match_modification_source_indices(mods_per_row, ranges, st, src_pos_flat.as_ref())
    });

    let mut mod_children: Vec<ArrayRef> = Vec::with_capacity(mod_sf.len());
    for f in mod_sf.iter() {
        let child = match f.name().as_str() {
            "name" => cast_if_needed(
                Arc::new(StringArray::from_iter_values(
                    mods_per_row
                        .iter()
                        .flat_map(|ms| ms.iter().map(|m| m.name.as_str())),
                )),
                f.data_type(),
            )?,
            "accession" => cast_if_needed(
                Arc::new(StringArray::from_iter_values(
                    mods_per_row
                        .iter()
                        .flat_map(|ms| ms.iter().map(|m| m.accession.as_str())),
                )),
                f.data_type(),
            )?,
            "positions" => build_positions_array(
                f,
                mods_per_row,
                &pos_lengths,
                total_pos,
                src_pos_flat.as_ref().map(|(_, st)| *st),
                take_indices.as_ref().map(|(_, pi)| pi),
            )?,
            _ => take_extension_field(
                target_field.name(),
                f,
                src_mod_flat.as_ref().map(|(_, st)| *st),
                take_indices.as_ref().map(|(mi, _)| mi),
                total_mods,
            )?,
        };
        mod_children.push(child);
    }

    let mod_struct = StructArray::try_new(mod_sf, mod_children, None)?;
    wrap_list_array(outer_large, outer_ef, &outer_lengths, Arc::new(mod_struct))
}

pub(crate) fn build_additional_scores_array(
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

pub(crate) fn build_protein_accessions_array(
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

pub(crate) fn build_null_f32_list(n: usize) -> ArrayRef {
    let ef = Arc::new(Field::new("element", DataType::Float32, true));
    let mut lb = ListBuilder::new(Float32Builder::new()).with_field(ef);
    for _ in 0..n {
        lb.append_null();
    }
    Arc::new(lb.finish())
}

pub(crate) fn build_null_i32_list(n: usize) -> ArrayRef {
    let ef = Arc::new(Field::new("element", DataType::Int32, true));
    let mut lb = ListBuilder::new(Int32Builder::new()).with_field(ef);
    for _ in 0..n {
        lb.append_null();
    }
    Arc::new(lb.finish())
}

pub(crate) fn build_null_str_list(n: usize) -> ArrayRef {
    let ef = Arc::new(Field::new("element", DataType::Utf8, true));
    let mut lb = ListBuilder::new(StringBuilder::new()).with_field(ef);
    for _ in 0..n {
        lb.append_null();
    }
    Arc::new(lb.finish())
}

pub(crate) fn default_mod_fields() -> (Arc<Field>, Fields, Arc<Field>, Fields) {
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
