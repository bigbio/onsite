use std::collections::HashMap;
use std::fs::File;
use std::path::PathBuf;
use std::sync::Arc;

use arrow::array::{
    new_null_array, Array, ArrayRef, Float32Array, Int16Array, Int32Array, ListArray, StringArray,
};
use arrow::buffer::OffsetBuffer;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use onsite_core::psm::{AdditionalScore, ModificationCandidate};
use onsite_io::qpx::default_candidates_field;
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
