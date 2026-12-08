//! `onsite localize --score`: the default output is pinned by `fixtures/localizedefault.tsv`
//! (bundled rep1 pair turned into a QPX PSM table, phospho class), and `--score lucxor` adds
//! the LucXor scores to the candidates of ambiguous PSMs and changes nothing else.

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Array, Int16Array, Int32Array, ListArray, StringArray};
use arrow::buffer::OffsetBuffer;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use onsite_core::psm::ModificationCandidate;
use onsite_io::{read_identifications, read_qpx_psms};
use parquet::arrow::ArrowWriter;

const LUCXOR_SCORES: [&str; 4] = [
    "onsite_lucxor_delta",
    "onsite_lucxor_local_flr",
    "onsite_lucxor_global_flr",
    "onsite_lucxor_site_score",
];

/// Removes the scratch directory when dropped, also when an assertion panics.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("onsite_localizescore_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        TempDir(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("data")
}

const STEM: &str = "SF_200217_pPeptideLibrary_pool1_HCDnlETcaD_OT_rep1";

fn scan_of(reference: &str, scan: i32) -> i32 {
    if scan > 0 {
        return scan;
    }
    reference
        .split_whitespace()
        .find_map(|t| t.strip_prefix("scan="))
        .and_then(|s| s.parse().ok())
        .unwrap_or(-1)
}

/// The rep1 idParquet as a QPX PSM table (peptidoform, charge, run, scan, PEP).
fn write_qpx(path: &Path) {
    let ds = read_identifications(data_dir().join(format!("{STEM}_comet_perc.idparquet"))).unwrap();
    let psms = &ds.psms;
    let scan_item = Arc::new(Field::new("element", DataType::Int32, true));
    let schema = Arc::new(Schema::new(vec![
        Field::new("peptidoform", DataType::Utf8, false),
        Field::new("charge", DataType::Int16, false),
        Field::new("run_file_name", DataType::Utf8, false),
        Field::new("scan", DataType::List(scan_item.clone()), false),
        Field::new("posterior_error_probability", DataType::Float64, true),
    ]));
    let scans = ListArray::try_new(
        scan_item,
        OffsetBuffer::from_lengths(vec![1usize; psms.len()]),
        Arc::new(Int32Array::from(
            psms.iter()
                .map(|p| scan_of(&p.spectrum_reference, p.scan))
                .collect::<Vec<_>>(),
        )),
        None,
    )
    .unwrap();
    let cols: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(
            psms.iter()
                .map(|p| p.peptidoform.clone())
                .collect::<Vec<_>>(),
        )),
        Arc::new(Int16Array::from(
            psms.iter()
                .map(|p| p.precursor_charge as i16)
                .collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(vec![STEM; psms.len()])),
        Arc::new(scans),
        Arc::new(Float64Array::from(
            psms.iter().map(|p| p.score).collect::<Vec<_>>(),
        )),
    ];
    let batch = RecordBatch::try_new(schema.clone(), cols).unwrap();
    let mut w = ArrowWriter::try_new(File::create(path).unwrap(), schema, None).unwrap();
    w.write(&batch).unwrap();
    w.close().unwrap();
}

/// Runs `onsite localize --ptm UNIMOD:21` on the rep1 QPX table with `extra` arguments and
/// returns the candidates of every row.
fn localize(tag: &str, extra: &[&str]) -> Vec<(String, Vec<ModificationCandidate>)> {
    let dir = TempDir::new(tag);
    let src = dir.0.join("in.psm.parquet");
    let out = dir.0.join("out.psm.parquet");
    write_qpx(&src);
    let mzml = data_dir().join(format!("{STEM}.mzML"));
    let res = Command::new(env!("CARGO_BIN_EXE_onsite"))
        .args([
            "localize",
            "-i",
            mzml.to_str().unwrap(),
            "-d",
            src.to_str().unwrap(),
            "-o",
            out.to_str().unwrap(),
            "--ptm",
            "UNIMOD:21",
            "--threads",
            "1",
        ])
        .args(extra)
        .output()
        .expect("failed to execute onsite binary");
    assert!(
        res.status.success(),
        "localize failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let table = read_qpx_psms(&out).unwrap();
    table
        .psms
        .iter()
        .map(|p| p.peptidoform.clone())
        .zip(table.candidates)
        .collect()
}

fn to_tsv(rows: &[(String, Vec<ModificationCandidate>)]) -> String {
    let mut tsv = String::from("row\tpeptidoform\tcandidates\n");
    for (i, (pf, cands)) in rows.iter().enumerate() {
        let cells: Vec<String> = cands
            .iter()
            .map(|c| {
                let scores: Vec<String> = c
                    .scores
                    .iter()
                    .map(|s| format!("{}={}", s.score_name, s.score_value))
                    .collect();
                format!(
                    "{}|{}|{}|{}|{:?}|{:?}|{}|{:?}|{}",
                    c.position,
                    c.amino_acid.as_deref().unwrap_or(""),
                    c.name,
                    c.accession.as_deref().unwrap_or(""),
                    c.mass_delta,
                    c.probability,
                    c.assigned,
                    c.alternative_group,
                    scores.join(",")
                )
            })
            .collect();
        tsv.push_str(&format!("{i}\t{pf}\t{}\n", cells.join(";")));
    }
    tsv
}

fn assert_matches_fixture(actual: &str, fixture: &str) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(fixture);
    let expected = fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read fixture {}: {e}", path.display()));
    if actual == expected {
        return;
    }
    let mut got = actual.lines();
    let mut want = expected.lines();
    let mut line = 1usize;
    loop {
        match (got.next(), want.next()) {
            (Some(g), Some(w)) if g == w => line += 1,
            (None, None) => panic!(
                "output differs from {} only in line endings",
                path.display()
            ),
            (g, w) => panic!(
                "output differs from {} at line {line}\n  expected: {}\n  actual:   {}",
                path.display(),
                w.unwrap_or("<end of fixture>"),
                g.unwrap_or("<end of output>")
            ),
        }
    }
}

#[test]
fn default_output_unchanged() {
    let tsv = to_tsv(&localize("default", &[]));
    assert_matches_fixture(&tsv, "localizedefault.tsv");
    let explicit = to_tsv(&localize("phosphors", &["--score", "phosphors"]));
    assert_eq!(explicit, tsv);
}

#[test]
fn lucxor_adds_scores() {
    let lucxor = localize(
        "lucxor",
        &[
            "--score",
            "lucxor",
            "--min-psms-model",
            "10",
            "--modeling-score-threshold",
            "0.5",
        ],
    );
    let mut ambiguous = 0usize;
    let mut scored = 0usize;
    for (pf, cands) in &lucxor {
        let is_ambiguous = cands
            .iter()
            .any(|c| c.scores.iter().any(|s| s.score_name == "onsite_site_delta"));
        let with_lucxor: Vec<&ModificationCandidate> = cands
            .iter()
            .filter(|c| {
                c.scores
                    .iter()
                    .any(|s| s.score_name.starts_with("onsite_lucxor"))
            })
            .collect();
        if !is_ambiguous {
            assert!(with_lucxor.is_empty(), "unambiguous {pf}: {with_lucxor:?}");
            continue;
        }
        ambiguous += 1;
        if with_lucxor.is_empty() {
            continue;
        }
        scored += 1;
        for c in cands {
            for name in LUCXOR_SCORES {
                assert!(
                    c.scores.iter().any(|s| s.score_name == name),
                    "{pf}: {name} missing on {c:?}"
                );
            }
        }
    }
    assert!(ambiguous > 0);
    assert!(
        2 * scored > ambiguous,
        "{scored} of {ambiguous} ambiguous PSMs scored"
    );

    let stripped: Vec<(String, Vec<ModificationCandidate>)> = lucxor
        .into_iter()
        .map(|(pf, mut cands)| {
            for c in &mut cands {
                c.scores
                    .retain(|s| !s.score_name.starts_with("onsite_lucxor"));
            }
            (pf, cands)
        })
        .collect();
    assert_eq!(to_tsv(&stripped), to_tsv(&localize("plain", &[])));
}
