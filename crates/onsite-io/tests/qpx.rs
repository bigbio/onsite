use std::collections::HashMap;
use std::fs::File;
use std::path::PathBuf;
use std::sync::Arc;

use arrow::array::{
    new_empty_array, new_null_array, Array, ArrayRef, Float32Array, Float64Array, Int16Array,
    Int32Array, LargeListArray, ListArray, StringArray, StructArray, UInt16Array, UInt8Array,
};
use arrow::buffer::{NullBuffer, OffsetBuffer};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use onsite_core::psm::{AdditionalScore, ModificationCandidate};
use onsite_io::qpx::{build_candidates_array, default_candidates_field};
use onsite_io::{read_qpx_psms, write_qpx_with_candidates};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("onsite_qpx_test_{}_{}", name, std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_source(path: &PathBuf) {
    let scan_item = Arc::new(Field::new("element", DataType::Int32, true));
    let cand = default_candidates_field();
    let schema = Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("sequence", DataType::Utf8, false),
            Field::new("peptidoform", DataType::Utf8, false),
            Field::new("charge", DataType::Int16, false),
            Field::new("calculated_mz", DataType::Float32, true),
            Field::new("run_file_name", DataType::Utf8, false),
            Field::new("scan", DataType::List(scan_item.clone()), false),
            cand.clone(),
        ],
        HashMap::from([("qpx_version".to_string(), "1.3".to_string())]),
    ));
    let scans = ListArray::try_new(
        scan_item,
        OffsetBuffer::from_lengths([1usize, 1, 1]),
        Arc::new(Int32Array::from(vec![101, 102, 103])),
        None,
    )
    .unwrap();
    let cols: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(vec!["AKPEPTIDEKR", "PEPTIDER", "SKYK"])),
        Arc::new(StringArray::from(vec![
            "AK[UNIMOD:1]PEPTIDEKR",
            "PEPTIDER",
            "S[UNIMOD:21]KYK",
        ])),
        Arc::new(Int16Array::from(vec![2, 2, 1])),
        Arc::new(Float32Array::from(vec![Some(700.5f32), None, Some(600.25)])),
        Arc::new(StringArray::from(vec!["run_a", "run_a", "run_b"])),
        Arc::new(scans),
        new_null_array(cand.data_type(), 3),
    ];
    let batch = RecordBatch::try_new(schema.clone(), cols).unwrap();
    let mut w = ArrowWriter::try_new(File::create(path).unwrap(), schema, None).unwrap();
    w.write(&batch).unwrap();
    w.close().unwrap();
}

fn acetyl(pos: i32, p: f64, assigned: bool) -> ModificationCandidate {
    ModificationCandidate {
        position: pos,
        amino_acid: Some("K".to_string()),
        name: "Acetyl".to_string(),
        accession: Some("UNIMOD:1".to_string()),
        mass_delta: Some(42.010565),
        probability: Some(p),
        assigned,
        alternative_group: Some(1),
        scores: vec![AdditionalScore {
            score_name: "onsite_site_delta".to_string(),
            score_value: 23.5,
            higher_better: Some(true),
        }],
    }
}

#[test]
fn qpx_candidates_round_trip_and_other_columns_are_unchanged() {
    let dir = temp_dir("round_trip");
    let src = dir.join("x.psm.parquet");
    let out = dir.join("y.psm.parquet");
    write_source(&src);

    let table = read_qpx_psms(&src).unwrap();
    assert_eq!(table.psms.len(), 3);
    assert_eq!(table.psms[0].scan, 101);
    assert_eq!(table.psms[0].precursor_charge, 2);
    assert_eq!(table.psms[2].reference_file_name, "run_b");
    assert!(table.candidates.iter().all(|c| c.is_empty()));

    let mut decoy = acetyl(1, 0.01, false);
    decoy.name = "AcetylDecoy".to_string();
    decoy.accession = None;
    decoy.amino_acid = Some("A".to_string());
    decoy.scores.clear();
    let rows = vec![
        vec![acetyl(2, 0.97, true), acetyl(10, 0.02, false), decoy],
        Vec::new(),
        Vec::new(),
    ];
    write_qpx_with_candidates(&table, &rows, &out).unwrap();

    let back = read_qpx_psms(&out).unwrap();
    assert_eq!(back.candidates, rows);
    assert_eq!(back.schema.fields(), table.schema.fields());
    assert_eq!(
        back.schema
            .metadata()
            .get("qpx_version")
            .map(String::as_str),
        Some("1.3")
    );

    let read = |p: &PathBuf| {
        ParquetRecordBatchReaderBuilder::try_new(File::open(p).unwrap())
            .unwrap()
            .build()
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
    };
    let (a, b) = (read(&src), read(&out));
    for name in [
        "sequence",
        "peptidoform",
        "charge",
        "calculated_mz",
        "run_file_name",
        "scan",
    ] {
        assert_eq!(
            a.column_by_name(name).unwrap().to_data(),
            b.column_by_name(name).unwrap().to_data(),
            "{name}"
        );
    }
    assert!(b
        .column_by_name("modification_candidates")
        .unwrap()
        .is_null(1));
}

#[test]
fn a_table_without_the_candidates_column_gets_the_qpx_layout() {
    let dir = temp_dir("no_column");
    let src = dir.join("n.psm.parquet");
    let scan_item = Arc::new(Field::new("element", DataType::Int32, true));
    let schema = Arc::new(Schema::new(vec![
        Field::new("peptidoform", DataType::Utf8, false),
        Field::new("charge", DataType::Int16, false),
        Field::new("run_file_name", DataType::Utf8, false),
        Field::new("scan", DataType::List(scan_item.clone()), false),
    ]));
    let scans = ListArray::try_new(
        scan_item,
        OffsetBuffer::from_lengths([1usize]),
        Arc::new(Int32Array::from(vec![7])),
        None,
    )
    .unwrap();
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(StringArray::from(vec!["AK[UNIMOD:1]K"])),
            Arc::new(Int16Array::from(vec![2])),
            Arc::new(StringArray::from(vec!["r"])),
            Arc::new(scans),
        ],
    )
    .unwrap();
    let mut w = ArrowWriter::try_new(File::create(&src).unwrap(), schema, None).unwrap();
    w.write(&batch).unwrap();
    w.close().unwrap();

    let table = read_qpx_psms(&src).unwrap();
    let out = dir.join("m.psm.parquet");
    let rows = vec![vec![acetyl(2, 0.6, true), acetyl(3, 0.4, false)]];
    write_qpx_with_candidates(&table, &rows, &out).unwrap();
    let back = read_qpx_psms(&out).unwrap();
    assert_eq!(back.candidates, rows);
    assert_eq!(
        back.schema
            .field_with_name("modification_candidates")
            .unwrap(),
        &default_candidates_field()
    );
}

#[test]
fn a_table_missing_required_columns_is_rejected() {
    let dir = temp_dir("missing");
    let src = dir.join("bad.psm.parquet");
    let schema = Arc::new(Schema::new(vec![Field::new(
        "peptidoform",
        DataType::Utf8,
        false,
    )]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(StringArray::from(vec!["PEPTIDE"]))],
    )
    .unwrap();
    let mut w = ArrowWriter::try_new(File::create(&src).unwrap(), schema, None).unwrap();
    w.write(&batch).unwrap();
    w.close().unwrap();
    let err = read_qpx_psms(&src).unwrap_err().to_string();
    assert!(err.contains("charge"), "{err}");
}

fn write_batch(path: &PathBuf, schema: Arc<Schema>, cols: Vec<ArrayRef>) {
    let batch = RecordBatch::try_new(schema.clone(), cols).unwrap();
    let mut w = ArrowWriter::try_new(File::create(path).unwrap(), schema, None).unwrap();
    w.write(&batch).unwrap();
    w.close().unwrap();
}

/// A two-row table (`AK[UNIMOD:1]K`, scans 7 and 8) whose `scan` column is `scan`.
fn write_with_scan(path: &PathBuf, scan_field: Field, scan: ArrayRef) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("peptidoform", DataType::Utf8, false),
        Field::new("charge", DataType::Int16, false),
        Field::new("run_file_name", DataType::Utf8, false),
        scan_field,
    ]));
    write_batch(
        path,
        schema,
        vec![
            Arc::new(StringArray::from(vec!["AK[UNIMOD:1]K", "AK[UNIMOD:1]K"])),
            Arc::new(Int16Array::from(vec![2, 2])),
            Arc::new(StringArray::from(vec!["r", "r"])),
            scan,
        ],
    );
}

#[test]
fn string_and_large_list_scans_are_parsed() {
    let dir = temp_dir("scan_types");
    let src = dir.join("s.psm.parquet");
    write_with_scan(
        &src,
        Field::new("scan", DataType::Utf8, false),
        Arc::new(StringArray::from(vec![
            "7",
            "controllerType=0 controllerNumber=1 scan=8",
        ])),
    );
    let table = read_qpx_psms(&src).unwrap();
    assert_eq!(table.psms[0].scan, 7);
    assert_eq!(table.psms[1].scan, 8);

    let item = Arc::new(Field::new("element", DataType::Int32, true));
    let large = LargeListArray::try_new(
        item.clone(),
        OffsetBuffer::from_lengths([1usize, 1]),
        Arc::new(Int32Array::from(vec![7, 8])),
        None,
    )
    .unwrap();
    write_with_scan(
        &src,
        Field::new("scan", DataType::LargeList(item), false),
        Arc::new(large),
    );
    let table = read_qpx_psms(&src).unwrap();
    assert_eq!(table.psms[0].scan, 7);
    assert_eq!(table.psms[1].scan, 8);
}

#[test]
fn unreadable_scans_are_rejected() {
    let dir = temp_dir("scan_bad");
    let src = dir.join("b.psm.parquet");
    write_with_scan(
        &src,
        Field::new("scan", DataType::Utf8, false),
        Arc::new(StringArray::from(vec!["7", "first"])),
    );
    let err = read_qpx_psms(&src).unwrap_err().to_string();
    assert!(err.contains("scan") && err.contains("first"), "{err}");

    write_with_scan(
        &src,
        Field::new("scan", DataType::Float64, false),
        Arc::new(Float64Array::from(vec![7.0, 8.0])),
    );
    let err = read_qpx_psms(&src).unwrap_err().to_string();
    assert!(err.contains("scan"), "{err}");
}

#[test]
fn a_null_pep_gives_a_nan_score() {
    let dir = temp_dir("null_pep");
    let src = dir.join("p.psm.parquet");
    let item = Arc::new(Field::new("element", DataType::Int32, true));
    let schema = Arc::new(Schema::new(vec![
        Field::new("peptidoform", DataType::Utf8, false),
        Field::new("charge", DataType::Int16, false),
        Field::new("run_file_name", DataType::Utf8, false),
        Field::new("scan", DataType::List(item.clone()), false),
        Field::new("posterior_error_probability", DataType::Float64, true),
    ]));
    let scans = ListArray::try_new(
        item,
        OffsetBuffer::from_lengths([1usize, 1]),
        Arc::new(Int32Array::from(vec![7, 8])),
        None,
    )
    .unwrap();
    write_batch(
        &src,
        schema,
        vec![
            Arc::new(StringArray::from(vec!["AK[UNIMOD:1]K", "AK[UNIMOD:1]K"])),
            Arc::new(Int16Array::from(vec![2, 2])),
            Arc::new(StringArray::from(vec!["r", "r"])),
            Arc::new(scans),
            Arc::new(Float64Array::from(vec![Some(0.01), None])),
        ],
    );
    let table = read_qpx_psms(&src).unwrap();
    assert_eq!(table.psms[0].posterior_error_probability, 0.01);
    assert_eq!(table.psms[0].score, 0.01);
    assert!(table.psms[1].posterior_error_probability.is_nan());
    assert!(table.psms[1].score.is_nan());
}

/// A two-row table whose `modification_candidates` column is `field` holding `values`.
fn write_with_candidates(path: &PathBuf, field: Field, values: ArrayRef) {
    let item = Arc::new(Field::new("element", DataType::Int32, true));
    let scans = ListArray::try_new(
        item.clone(),
        OffsetBuffer::from_lengths([1usize, 1]),
        Arc::new(Int32Array::from(vec![7, 8])),
        None,
    )
    .unwrap();
    let schema = Arc::new(Schema::new(vec![
        Field::new("peptidoform", DataType::Utf8, false),
        Field::new("charge", DataType::Int16, false),
        Field::new("run_file_name", DataType::Utf8, false),
        Field::new("scan", DataType::List(item), false),
        field,
    ]));
    write_batch(
        path,
        schema,
        vec![
            Arc::new(StringArray::from(vec!["AK[UNIMOD:1]K", "PEPTIDEK"])),
            Arc::new(Int16Array::from(vec![2, 2])),
            Arc::new(StringArray::from(vec!["r", "r"])),
            Arc::new(scans),
            values,
        ],
    );
}

/// Two empty candidate lists in the type of `field`, the second null when `second_null`.
fn empty_lists(field: &Field, second_null: bool) -> ArrayRef {
    let DataType::List(item) = field.data_type() else {
        panic!("list field");
    };
    let nulls = second_null.then(|| NullBuffer::from(vec![true, false]));
    Arc::new(
        ListArray::try_new(
            item.clone(),
            OffsetBuffer::from_lengths([0usize, 0]),
            new_empty_array(item.data_type()),
            nulls,
        )
        .unwrap(),
    )
}

#[test]
fn empty_candidate_lists_stay_empty_and_nulls_stay_null() {
    let dir = temp_dir("empty_lists");
    let src = dir.join("e.psm.parquet");
    let out = dir.join("f.psm.parquet");
    let field = default_candidates_field();
    write_with_candidates(&src, field.clone(), empty_lists(&field, true));
    let table = read_qpx_psms(&src).unwrap();
    write_qpx_with_candidates(&table, &[Vec::new(), Vec::new()], &out).unwrap();
    let batch = ParquetRecordBatchReaderBuilder::try_new(File::open(&out).unwrap())
        .unwrap()
        .build()
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
    let col = batch.column_by_name("modification_candidates").unwrap();
    assert!(
        !col.is_null(0),
        "an empty source list must stay an empty list"
    );
    assert!(col.is_null(1), "a null source row must stay null");
}

#[test]
fn a_non_nullable_candidates_column_is_written_without_nulls() {
    let dir = temp_dir("non_nullable");
    let src = dir.join("g.psm.parquet");
    let out = dir.join("h.psm.parquet");
    let field = default_candidates_field().with_nullable(false);
    write_with_candidates(&src, field.clone(), empty_lists(&field, false));
    let table = read_qpx_psms(&src).unwrap();
    let rows = vec![vec![acetyl(2, 0.6, true)], Vec::new()];
    write_qpx_with_candidates(&table, &rows, &out).unwrap();
    let back = read_qpx_psms(&out).unwrap();
    assert_eq!(back.candidates, rows);
}

#[test]
fn a_non_nullable_subfield_without_a_value_is_named() {
    let dir = temp_dir("non_nullable_sub");
    let src = dir.join("i.psm.parquet");
    let out = dir.join("j.psm.parquet");
    let DataType::List(item) = default_candidates_field().data_type().clone() else {
        panic!("list field");
    };
    let DataType::Struct(fields) = item.data_type().clone() else {
        panic!("struct item");
    };
    let fields: Vec<Field> = fields
        .iter()
        .map(|f| {
            let f = f.as_ref().clone();
            if f.name() == "accession" {
                f.with_nullable(false)
            } else {
                f
            }
        })
        .collect();
    let item = Field::new("element", DataType::Struct(fields.into()), true);
    let field = Field::new(
        "modification_candidates",
        DataType::List(Arc::new(item)),
        true,
    );
    write_with_candidates(&src, field.clone(), empty_lists(&field, true));
    let table = read_qpx_psms(&src).unwrap();
    let mut decoy = acetyl(1, 0.1, false);
    decoy.accession = None;
    let err = write_qpx_with_candidates(&table, &[vec![decoy], Vec::new()], &out)
        .unwrap_err()
        .to_string();
    assert!(err.contains("modification_candidates.accession"), "{err}");
    assert!(!out.exists());
}

#[test]
fn an_unknown_candidate_subfield_is_named() {
    let dir = temp_dir("unknown_sub");
    let src = dir.join("k.psm.parquet");
    let out = dir.join("l.psm.parquet");
    let DataType::List(item) = default_candidates_field().data_type().clone() else {
        panic!("list field");
    };
    let DataType::Struct(fields) = item.data_type().clone() else {
        panic!("struct item");
    };
    let mut fields: Vec<Field> = fields.iter().map(|f| f.as_ref().clone()).collect();
    fields.push(Field::new("note", DataType::Utf8, true));
    let item = Field::new("element", DataType::Struct(fields.into()), true);
    let field = Field::new(
        "modification_candidates",
        DataType::List(Arc::new(item)),
        true,
    );
    write_with_candidates(&src, field.clone(), empty_lists(&field, true));
    let table = read_qpx_psms(&src).unwrap();
    let err = write_qpx_with_candidates(&table, &[vec![acetyl(2, 0.6, true)], Vec::new()], &out)
        .unwrap_err()
        .to_string();
    assert!(err.contains("modification_candidates.note"), "{err}");
    assert!(err.contains("not a QPX candidate field"), "{err}");
}

#[test]
fn a_failed_rename_leaves_no_temporary_file() {
    let dir = temp_dir("rename_fails");
    let src = dir.join("m.psm.parquet");
    write_source(&src);
    let table = read_qpx_psms(&src).unwrap();
    let out = dir.join("taken.psm.parquet");
    std::fs::create_dir_all(out.join("inside")).unwrap();
    let rows = vec![Vec::new(), Vec::new(), Vec::new()];
    assert!(write_qpx_with_candidates(&table, &rows, &out).is_err());
    let leftovers: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.contains(".tmp."))
        .collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");
    assert!(out.join("inside").is_dir());
}

#[test]
fn unsigned_scan_and_charge_columns_are_read() {
    let dir = temp_dir("unsigned");
    let src = dir.join("u.psm.parquet");
    let schema = Arc::new(Schema::new(vec![
        Field::new("peptidoform", DataType::Utf8, false),
        Field::new("charge", DataType::UInt8, false),
        Field::new("run_file_name", DataType::Utf8, false),
        Field::new("scan", DataType::UInt16, false),
    ]));
    write_batch(
        &src,
        schema,
        vec![
            Arc::new(StringArray::from(vec!["AK[UNIMOD:1]K", "AK[UNIMOD:1]K"])),
            Arc::new(UInt8Array::from(vec![2u8, 3])),
            Arc::new(StringArray::from(vec!["r", "r"])),
            Arc::new(UInt16Array::from(vec![7u16, 65_000])),
        ],
    );
    let table = read_qpx_psms(&src).unwrap();
    assert_eq!(table.psms[0].precursor_charge, 2);
    assert_eq!(table.psms[1].precursor_charge, 3);
    assert_eq!(table.psms[0].scan, 7);
    assert_eq!(table.psms[1].scan, 65_000);
}

/// `default_candidates_field` with the outer list, or the `scores` list, as `LargeList`.
fn large_list_candidates_field(outer: bool) -> Field {
    let DataType::List(item) = default_candidates_field().data_type().clone() else {
        panic!("list field");
    };
    let DataType::Struct(fields) = item.data_type().clone() else {
        panic!("struct item");
    };
    let fields: Vec<Field> = fields
        .iter()
        .map(|f| match (f.name().as_str(), f.data_type()) {
            ("scores", DataType::List(s)) if !outer => {
                Field::new("scores", DataType::LargeList(s.clone()), true)
            }
            _ => f.as_ref().clone(),
        })
        .collect();
    let item = Arc::new(Field::new("element", DataType::Struct(fields.into()), true));
    let dt = if outer {
        DataType::LargeList(item)
    } else {
        DataType::List(item)
    };
    Field::new("modification_candidates", dt, true)
}

#[test]
fn large_list_candidates_are_refused_when_read() {
    let dir = temp_dir("large_list_candidates");
    let src = dir.join("l.psm.parquet");
    for outer in [true, false] {
        let field = large_list_candidates_field(outer);
        write_with_candidates(&src, field.clone(), new_null_array(field.data_type(), 2));
        let err = read_qpx_psms(&src).unwrap_err().to_string();
        assert!(
            err.contains("modification_candidates") && err.contains("LargeList"),
            "{err}"
        );
        assert!(err.contains("expected a List of Struct"), "{err}");
        if !outer {
            assert!(err.contains("modification_candidates.scores"), "{err}");
        }
    }
}

#[test]
fn null_candidate_elements_are_skipped_and_counted() {
    let dir = temp_dir("null_elements");
    let src = dir.join("n.psm.parquet");
    let field = default_candidates_field();
    let mut with_null_score = acetyl(2, 0.97, true);
    with_null_score.scores.push(AdditionalScore {
        score_name: "x".to_string(),
        score_value: 1.0,
        higher_better: None,
    });
    let rows = vec![
        vec![
            with_null_score,
            acetyl(10, 0.02, false),
            acetyl(3, 0.01, false),
        ],
        Vec::new(),
    ];
    let full = build_candidates_array(&field, &rows, &[false, false]).unwrap();
    let list = full.as_any().downcast_ref::<ListArray>().unwrap();
    let DataType::List(item) = field.data_type() else {
        panic!("list field");
    };
    let st = list
        .values()
        .as_any()
        .downcast_ref::<StructArray>()
        .unwrap();
    // The second score of the first candidate is null.
    let scores_col = st.column_by_name("scores").unwrap();
    let scores = scores_col.as_any().downcast_ref::<ListArray>().unwrap();
    let DataType::List(score_item) = scores.data_type() else {
        panic!("scores list");
    };
    let score_st = scores
        .values()
        .as_any()
        .downcast_ref::<StructArray>()
        .unwrap();
    let mut score_valid = vec![true; score_st.len()];
    score_valid[1] = false;
    let score_st = StructArray::try_new(
        score_st.fields().clone(),
        score_st.columns().to_vec(),
        Some(NullBuffer::from(score_valid)),
    )
    .unwrap();
    let scores = ListArray::try_new(
        score_item.clone(),
        scores.offsets().clone(),
        Arc::new(score_st),
        scores.nulls().cloned(),
    )
    .unwrap();
    let mut columns = st.columns().to_vec();
    let at = st
        .fields()
        .iter()
        .position(|f| f.name() == "scores")
        .unwrap();
    columns[at] = Arc::new(scores);
    // The second candidate of the first row is null.
    let st = StructArray::try_new(
        st.fields().clone(),
        columns,
        Some(NullBuffer::from(vec![true, false, true])),
    )
    .unwrap();
    let values =
        ListArray::try_new(item.clone(), list.offsets().clone(), Arc::new(st), None).unwrap();
    write_with_candidates(&src, field, Arc::new(values));

    let table = read_qpx_psms(&src).unwrap();
    assert_eq!(table.null_elements_skipped, 2);
    assert_eq!(table.candidates[0].len(), 2);
    assert_eq!(table.candidates[0][0].position, 2);
    assert_eq!(table.candidates[0][0].scores, acetyl(2, 0.97, true).scores);
    assert_eq!(table.candidates[0][1].position, 3);
    assert!(table.candidates[1].is_empty());
}
