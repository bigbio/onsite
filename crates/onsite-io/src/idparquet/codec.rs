//! Arrow column reading and construction helpers for `idParquet`.

use std::sync::Arc;

use arrow::array::{
    new_null_array, Array, ArrayRef, BooleanArray, BooleanBuilder, Float32Array, Float32Builder,
    Float64Array, Float64Builder, Int16Array, Int32Array, Int32Builder, Int64Array, Int8Array,
    LargeListArray, LargeStringArray, ListArray, ListBuilder, StringArray, StringBuilder,
    StringViewArray, StructArray, UInt32Array, UInt64Array,
};
use arrow::buffer::OffsetBuffer;
use arrow::compute::cast;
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

pub(crate) fn extract_metavalues(list: &ArrayRef, row: usize) -> Vec<MetaValue> {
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

pub(crate) fn extract_additional_scores(list: &ArrayRef, row: usize) -> Vec<AdditionalScore> {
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

fn extract_mod_positions(pos_lists: Option<&ArrayRef>, row: usize) -> Vec<ModPosition> {
    let mut positions = Vec::new();
    let Some(pl) = pos_lists else {
        return positions;
    };
    let Some(pv) = list_value_at(pl, row) else {
        return positions;
    };
    let Some(pst) = pv.as_any().downcast_ref::<StructArray>() else {
        return positions;
    };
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
    positions
}

pub(crate) fn extract_modifications(list: &ArrayRef, row: usize) -> Vec<ModificationEntry> {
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
        out.push(ModificationEntry {
            name: str_at_any(names, i),
            accession: str_at_any(accs, i),
            positions: extract_mod_positions(pos_lists, i),
        });
    }
    out
}

pub(crate) fn extract_protein_accessions(list: &ArrayRef, row: usize) -> Vec<ProteinEvidence> {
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
            _ => extension_null_array(target_field.name(), f, total)?,
        };
        children.push(child);
    }

    let struct_arr = StructArray::try_new(struct_fields, children, None)?;
    wrap_list_array(is_large, elem_field, &lengths, Arc::new(struct_arr))
}

pub(crate) fn build_metavalues_array(
    target_field: &Field,
    ordered: &[&PsmRecord],
) -> Result<ArrayRef, IdParquetError> {
    let slices: Vec<&[MetaValue]> = ordered
        .iter()
        .map(|p| p.psm_metavalues.as_slice())
        .collect();
    build_metavalues_from_slices(target_field, &slices)
}

pub(crate) fn build_spec_metavalues_array(
    target_field: &Field,
    ordered: &[&PsmRecord],
) -> Result<ArrayRef, IdParquetError> {
    let slices: Vec<&[MetaValue]> = ordered
        .iter()
        .map(|p| p.spectrum_metavalues.as_slice())
        .collect();
    build_metavalues_from_slices(target_field, &slices)
}

fn build_positions_array(
    field: &Field,
    pos_lengths: &[usize],
    pos_strs: &[Option<&str>],
    pos_scores: &[Option<f64>],
) -> Result<ArrayRef, IdParquetError> {
    let (pos_large, pos_ef, pos_sf) = unwrap_list_struct("positions", field.data_type())?;
    let total_pos = pos_strs.len();
    let mut pos_children: Vec<ArrayRef> = Vec::with_capacity(pos_sf.len());
    for pf in pos_sf.iter() {
        let pc = match pf.name().as_str() {
            "position" => cast_if_needed(
                Arc::new(StringArray::from(pos_strs.to_vec())),
                pf.data_type(),
            )?,
            "scores" => cast_if_needed(
                Arc::new(Float64Array::from(pos_scores.to_vec())),
                pf.data_type(),
            )?,
            _ => extension_null_array("positions", pf, total_pos)?,
        };
        pos_children.push(pc);
    }
    let pos_struct = StructArray::try_new(pos_sf, pos_children, None)?;
    wrap_list_array(pos_large, pos_ef, pos_lengths, Arc::new(pos_struct))
}

pub(crate) fn build_modifications_array(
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
            "positions" => build_positions_array(f, &pos_lengths, &pos_strs, &pos_scores)?,
            _ => extension_null_array(target_field.name(), f, total_mods)?,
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
