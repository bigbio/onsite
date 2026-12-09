//! `onsite localize --score`: the default output is pinned by `fixtures/localizedefault.tsv`
//! (bundled rep1 pair turned into a QPX PSM table, phospho class), and `--score lucxor` adds
//! the LucXor scores to the candidates of ambiguous PSMs and changes nothing else.

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use arrow::array::{
    ArrayRef, BooleanArray, Float64Array, Int16Array, Int32Array, ListArray, StringArray,
};
use arrow::buffer::OffsetBuffer;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use onsite_core::psm::ModificationCandidate;
use onsite_io::{read_identifications, read_qpx_psms, write_identifications};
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

/// Two output lines are the same when every field is equal, or both are numbers that differ by
/// less than 1e-9 relative: summation order of the floating point sums differs in the last
/// digits between CPU architectures.
fn same_up_to_rounding(got: &str, want: &str) -> bool {
    let split = |s: &str| -> Vec<String> {
        s.split(['|', ';', ',', '=', '\t'])
            .map(str::to_string)
            .collect()
    };
    let (g, w) = (split(got), split(want));
    if g.len() != w.len() {
        return false;
    }
    g.iter().zip(&w).all(|(a, b)| {
        if a == b {
            return true;
        }
        let number = |s: &str| {
            s.trim_start_matches("Some(")
                .trim_end_matches(')')
                .parse::<f64>()
                .ok()
        };
        match (number(a), number(b)) {
            (Some(x), Some(y)) => (x - y).abs() <= 1e-9 * x.abs().max(y.abs()),
            _ => false,
        }
    })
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
            (Some(g), Some(w)) if g == w || same_up_to_rounding(g, w) => line += 1,
            // `lines` drops a trailing `\r`, so a fixture checked out with CRLF line endings
            // matches as long as every line does.
            (None, None) => return,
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

/// One QPX row: peptidoform, charge, run, scan, PEP (`None` = null) and decoy flag.
struct Row {
    peptidoform: String,
    charge: i16,
    run: String,
    scan: i32,
    pep: Option<f64>,
    decoy: bool,
}

/// The rep1 PSMs as rows of run `STEM` with their idParquet score as PEP.
fn rep1_rows() -> Vec<Row> {
    let ds = read_identifications(data_dir().join(format!("{STEM}_comet_perc.idparquet"))).unwrap();
    ds.psms
        .iter()
        .map(|p| Row {
            peptidoform: p.peptidoform.clone(),
            charge: p.precursor_charge as i16,
            run: STEM.to_string(),
            scan: scan_of(&p.spectrum_reference, p.scan),
            pep: Some(p.score),
            decoy: false,
        })
        .collect()
}

/// Writes `rows` as a QPX PSM table, with a PEP column only when `with_pep`.
fn write_rows(path: &Path, rows: &[Row], with_pep: bool) {
    let scan_item = Arc::new(Field::new("element", DataType::Int32, true));
    let mut fields = vec![
        Field::new("peptidoform", DataType::Utf8, false),
        Field::new("charge", DataType::Int16, false),
        Field::new("run_file_name", DataType::Utf8, false),
        Field::new("scan", DataType::List(scan_item.clone()), false),
        Field::new("is_decoy", DataType::Boolean, false),
    ];
    let scans = ListArray::try_new(
        scan_item,
        OffsetBuffer::from_lengths(vec![1usize; rows.len()]),
        Arc::new(Int32Array::from(
            rows.iter().map(|r| r.scan).collect::<Vec<_>>(),
        )),
        None,
    )
    .unwrap();
    let mut cols: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(
            rows.iter()
                .map(|r| r.peptidoform.as_str())
                .collect::<Vec<_>>(),
        )),
        Arc::new(Int16Array::from(
            rows.iter().map(|r| r.charge).collect::<Vec<_>>(),
        )),
        Arc::new(StringArray::from(
            rows.iter().map(|r| r.run.as_str()).collect::<Vec<_>>(),
        )),
        Arc::new(scans),
        Arc::new(BooleanArray::from(
            rows.iter().map(|r| r.decoy).collect::<Vec<_>>(),
        )),
    ];
    if with_pep {
        fields.push(Field::new(
            "posterior_error_probability",
            DataType::Float64,
            true,
        ));
        cols.push(Arc::new(Float64Array::from(
            rows.iter().map(|r| r.pep).collect::<Vec<_>>(),
        )));
    }
    let schema = Arc::new(Schema::new(fields));
    let batch = RecordBatch::try_new(schema.clone(), cols).unwrap();
    let mut w = ArrowWriter::try_new(File::create(path).unwrap(), schema, None).unwrap();
    w.write(&batch).unwrap();
    w.close().unwrap();
}

/// Runs `onsite localize --ptm UNIMOD:21` on `rows` with `extra` arguments; returns whether it
/// succeeded, its stderr, and the candidates of every output row (empty on failure).
fn localize_rows(
    tag: &str,
    rows: &[Row],
    with_pep: bool,
    extra: &[&str],
) -> (bool, String, Vec<(String, Vec<ModificationCandidate>)>) {
    let dir = TempDir::new(tag);
    let src = dir.0.join("in.psm.parquet");
    let out = dir.0.join("out.psm.parquet");
    write_rows(&src, rows, with_pep);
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
    let stderr = String::from_utf8_lossy(&res.stderr).into_owned();
    if !res.status.success() {
        return (false, stderr, Vec::new());
    }
    let table = read_qpx_psms(&out).unwrap();
    let cands = table
        .psms
        .iter()
        .map(|p| p.peptidoform.clone())
        .zip(table.candidates)
        .collect();
    (true, stderr, cands)
}

/// `training_psms=<n>` of the LucXor summary line.
fn training_psms(stderr: &str) -> usize {
    stderr
        .split_whitespace()
        .find_map(|t| t.strip_prefix("training_psms="))
        .and_then(|n| n.parse().ok())
        .unwrap_or_else(|| panic!("no LucXor summary in:\n{stderr}"))
}

const LUCXOR_ARGS: [&str; 6] = [
    "--score",
    "lucxor",
    "--min-psms-model",
    "10",
    "--modeling-score-threshold",
    "0.5",
];

#[test]
fn rows_of_other_runs_pass_through_unchanged() {
    let mut rows = rep1_rows();
    let n = rows.len();
    let other: Vec<Row> = rep1_rows()
        .into_iter()
        .map(|mut r| {
            r.run = "other_run".to_string();
            r
        })
        .collect();
    rows.extend(other);
    let (ok, stderr, out) = localize_rows("tworuns", &rows, true, &[]);
    assert!(ok, "{stderr}");
    assert_eq!(out.len(), 2 * n);
    assert_eq!(to_tsv(&out[..n]), to_tsv(&localize("onerun", &[])));
    assert!(
        out[n..].iter().all(|(_, c)| c.is_empty()),
        "rows of another run were localized"
    );
    assert!(stderr.contains(&format!("{n} PSM row(s)")), "{stderr}");
}

#[test]
fn a_table_without_rows_of_the_mzml_run_is_refused() {
    let rows: Vec<Row> = rep1_rows()
        .into_iter()
        .map(|mut r| {
            r.run = "other_run".to_string();
            r
        })
        .collect();
    let (ok, stderr, _) = localize_rows("norun", &rows, true, &[]);
    assert!(!ok, "a table of another run must be refused");
    assert!(stderr.contains("run_file_name"), "{stderr}");
}

#[test]
fn decoy_rows_are_not_localized_and_pass_through_unchanged() {
    let mut rows = rep1_rows();
    for (i, r) in rows.iter_mut().enumerate() {
        r.decoy = i % 3 == 0;
    }
    let decoys = rows.iter().filter(|r| r.decoy).count();
    let (ok, stderr, out) = localize_rows("decoys", &rows, true, &[]);
    assert!(ok, "{stderr}");
    let (ok_all, stderr_all, all) = localize_rows("nodecoys", &rep1_rows(), true, &[]);
    assert!(ok_all, "{stderr_all}");
    assert_eq!(out.len(), all.len());
    for (i, r) in rows.iter().enumerate() {
        if r.decoy {
            assert!(out[i].1.is_empty(), "decoy row {i} was localized");
        } else {
            assert_eq!(out[i], all[i], "target row {i} changed");
        }
    }
    assert!(
        stderr.contains(&format!("{decoys} decoy PSM row(s)")),
        "{stderr}"
    );

    let (ok, stderr, _) = localize_rows("decoyslx", &rows, true, &LUCXOR_ARGS);
    let (ok_all, stderr_all, _) = localize_rows("nodecoyslx", &rep1_rows(), true, &LUCXOR_ARGS);
    assert!(ok && ok_all, "{stderr}\n{stderr_all}");
    assert!(
        training_psms(&stderr) < training_psms(&stderr_all),
        "decoy rows must not train the model"
    );
}

#[test]
fn a_run_name_from_two_folders_is_refused() {
    let rows: Vec<Row> = rep1_rows()
        .into_iter()
        .enumerate()
        .map(|(i, mut r)| {
            let folder = if i % 2 == 0 { "batch1" } else { "batch2" };
            r.run = format!("{folder}/{STEM}.raw");
            r
        })
        .collect();
    let (ok, stderr, _) = localize_rows("twofolders", &rows, true, &[]);
    assert!(!ok, "a run name from two folders must be refused");
    assert!(
        stderr.contains("different folders") && stderr.contains("batch2"),
        "{stderr}"
    );

    let rows: Vec<Row> = rep1_rows()
        .into_iter()
        .map(|mut r| {
            r.run = format!("batch1/{STEM}.raw");
            r
        })
        .collect();
    let (ok, stderr, _) = localize_rows("onefolder", &rows, true, &[]);
    assert!(ok, "{stderr}");
}

#[test]
fn etd_and_ethcd_are_refused() {
    for activation in ["ETD", "EThcD"] {
        let (ok, stderr, _) =
            localize_rows("etd", &rep1_rows(), true, &["--activation", activation]);
        assert!(!ok, "--activation {activation} must be refused");
        assert!(stderr.contains(activation), "{stderr}");
    }
}

#[test]
fn rows_with_a_null_pep_do_not_train_the_model() {
    let mut nulls = rep1_rows();
    let mut failing = rep1_rows();
    for (i, (a, b)) in nulls.iter_mut().zip(failing.iter_mut()).enumerate() {
        if i % 4 == 0 {
            a.pep = None;
            b.pep = Some(0.9);
        }
    }
    let (ok_a, err_a, _) = localize_rows("nullpep", &nulls, true, &LUCXOR_ARGS);
    let (ok_b, err_b, _) = localize_rows("highpep", &failing, true, &LUCXOR_ARGS);
    assert!(ok_a && ok_b, "{err_a}\n{err_b}");
    let trained = training_psms(&err_b);
    assert!(trained > 0, "{err_b}");
    assert_eq!(training_psms(&err_a), trained, "{err_a}");
}

#[test]
fn a_table_without_pep_reports_it() {
    let (ok, stderr, out) = localize_rows("nopep", &rep1_rows(), false, &LUCXOR_ARGS);
    assert!(ok, "{stderr}");
    assert!(stderr.contains("no usable PEP"), "{stderr}");
    assert!(out.iter().all(|(_, c)| c.iter().all(|c| c
        .scores
        .iter()
        .all(|s| !s.score_name.starts_with("onsite_lucxor")))));
}

fn lucxor_scored(rows: &[(String, Vec<ModificationCandidate>)]) -> usize {
    rows.iter()
        .filter(|(_, cands)| {
            cands.iter().any(|c| {
                c.scores
                    .iter()
                    .any(|s| s.score_name == "onsite_lucxor_delta")
            })
        })
        .count()
}

#[test]
fn a_pooled_model_is_fitted_when_no_charge_state_has_enough_psms() {
    let (ok, stderr, _) = localize_rows("splitall", &rep1_rows(), true, &LUCXOR_ARGS);
    assert!(ok, "{stderr}");
    let trained = training_psms(&stderr).to_string();
    let split_args = [
        "--score",
        "lucxor",
        "--min-psms-model",
        trained.as_str(),
        "--modeling-score-threshold",
        "0.5",
    ];
    let (ok, stderr, split) = localize_rows("splitmin", &rep1_rows(), true, &split_args);
    assert!(ok, "{stderr}");
    assert_eq!(training_psms(&stderr).to_string(), trained, "{stderr}");
    let mut pooled_args = split_args.to_vec();
    pooled_args.push("--disable-split-by-charge");
    let (ok, stderr, pooled) = localize_rows("splitoff", &rep1_rows(), true, &pooled_args);
    assert!(ok, "{stderr}");
    assert!(lucxor_scored(&split) > 0, "{stderr}");
    assert_eq!(to_tsv(&split), to_tsv(&pooled));
}

#[test]
fn min_mz_must_be_finite_and_not_negative() {
    for bad in ["--min-mz=-1", "--min-mz=NaN", "--min-mz=inf"] {
        let (ok, stderr, _) =
            localize_rows("minmz", &rep1_rows(), true, &["--score", "lucxor", bad]);
        assert!(!ok, "{bad} was accepted");
        assert!(
            stderr.contains("--min-mz must be finite and >= 0"),
            "{stderr}"
        );
    }
}

const STEM2: &str = "SF_200217_pPeptideLibrary_pool1_HCDnlETcaD_OT_rep2";

/// The rep2 PSMs as rows of run `STEM2` with their idParquet score as PEP.
fn rep2_rows() -> Vec<Row> {
    let ds =
        read_identifications(data_dir().join(format!("{STEM2}_comet_perc.idparquet"))).unwrap();
    ds.psms
        .iter()
        .map(|p| Row {
            peptidoform: p.peptidoform.clone(),
            charge: p.precursor_charge as i16,
            run: STEM2.to_string(),
            scan: scan_of(&p.spectrum_reference, p.scan),
            pep: Some(p.score),
            decoy: false,
        })
        .collect()
}

/// Runs `onsite localize --ptm UNIMOD:21` on the QPX table `rows` with the spectra of `stems`
/// (all given to one `--in-file`); returns whether it succeeded, its stderr and the candidates
/// of every output row.
fn localize_runs(
    tag: &str,
    rows: &[Row],
    stems: &[&str],
    extra: &[&str],
) -> (bool, String, Vec<(String, Vec<ModificationCandidate>)>) {
    let dir = TempDir::new(tag);
    let src = dir.0.join("in.psm.parquet");
    let out = dir.0.join("out.psm.parquet");
    write_rows(&src, rows, true);
    let mzmls: Vec<String> = stems
        .iter()
        .map(|s| data_dir().join(format!("{s}.mzML")).display().to_string())
        .collect();
    let res = Command::new(env!("CARGO_BIN_EXE_onsite"))
        .args(["localize", "-i"])
        .args(&mzmls)
        .args([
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
    let stderr = String::from_utf8_lossy(&res.stderr).into_owned();
    if !res.status.success() {
        return (false, stderr, Vec::new());
    }
    let table = read_qpx_psms(&out).unwrap();
    let cands = table
        .psms
        .iter()
        .map(|p| p.peptidoform.clone())
        .zip(table.candidates)
        .collect();
    (true, stderr, cands)
}

#[test]
fn several_runs_in_one_call_are_localized_like_separate_calls() {
    let mut rows = rep1_rows();
    let n = rows.len();
    rows.extend(rep2_rows());
    let (ok, stderr, both) = localize_runs("multirun", &rows, &[STEM, STEM2], &[]);
    assert!(ok, "{stderr}");
    assert_eq!(both.len(), rows.len());
    let (ok, stderr, first) = localize_runs("run1", &rows, &[STEM], &[]);
    assert!(ok, "{stderr}");
    let (ok, stderr, second) = localize_runs("run2", &rows, &[STEM2], &[]);
    assert!(ok, "{stderr}");
    assert_eq!(to_tsv(&both[..n]), to_tsv(&first[..n]));
    assert_eq!(to_tsv(&both[n..]), to_tsv(&second[n..]));
    assert!(both.iter().any(|(_, c)| !c.is_empty()));
    assert!(first[n..].iter().all(|(_, c)| c.is_empty()));

    let (ok, stderr, scored) = localize_runs("multirun_lx", &rows, &[STEM, STEM2], &LUCXOR_ARGS);
    assert!(ok, "{stderr}");
    assert_eq!(scored.len(), rows.len());
    assert!(
        scored.iter().any(|(_, c)| c.iter().any(|c| c
            .scores
            .iter()
            .any(|s| s.score_name == "onsite_lucxor_global_flr"))),
        "no LucXor scores in the two-run output"
    );
}

#[test]
fn the_same_run_given_twice_is_refused() {
    let (ok, stderr, _) = localize_runs("dup", &rep1_rows(), &[STEM, STEM], &[]);
    assert!(!ok);
    assert!(stderr.contains("more than once"), "{stderr}");
}

#[test]
fn several_runs_need_a_qpx_table() {
    let dir = TempDir::new("idparquet_runs");
    let out = dir.0.join("out.idparquet");
    let res = Command::new(env!("CARGO_BIN_EXE_onsite"))
        .args(["localize", "-i"])
        .args([
            data_dir().join(format!("{STEM}.mzML")),
            data_dir().join(format!("{STEM2}.mzML")),
        ])
        .args(["-d"])
        .arg(data_dir().join(format!("{STEM}_comet_perc.idparquet")))
        .args(["-o"])
        .arg(&out)
        .args(["--ptm", "UNIMOD:21"])
        .output()
        .expect("failed to execute onsite binary");
    assert!(!res.status.success());
    let stderr = String::from_utf8_lossy(&res.stderr);
    assert!(stderr.contains("QPX PSM table"), "{stderr}");
}

/// Runs `onsite localize --ptm UNIMOD:21` on `src` and writes `out`; returns success and stderr.
fn localize_file(src: &Path, out: &Path) -> (bool, String) {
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
        .output()
        .expect("failed to execute onsite binary");
    (
        res.status.success(),
        String::from_utf8_lossy(&res.stderr).into_owned(),
    )
}

#[test]
fn idxml_decoy_psms_are_not_localized() {
    let dir = TempDir::new("idxmldecoys");
    let src = dir.0.join("in.idXML");
    let out = dir.0.join("out.idXML");
    let mut ds =
        read_identifications(data_dir().join(format!("{STEM}_comet_perc.idparquet"))).unwrap();
    for (i, p) in ds.psms.iter_mut().enumerate() {
        p.is_decoy = i % 3 == 0;
    }
    ds.source_idparquet = None;
    let psms = ds.psms.clone();
    write_identifications(&src, &ds, &psms).unwrap();
    let (ok, stderr) = localize_file(&src, &out);
    assert!(ok, "{stderr}");
    let got = read_identifications(&out).unwrap();
    assert_eq!(got.psms.len(), psms.len());
    let key = "Localize_Phospho_site_probs";
    let mut targets_localized = 0;
    for p in &got.psms {
        if p.is_decoy {
            assert!(
                p.get_meta(key).is_none(),
                "decoy PSM {} was localized",
                p.peptidoform
            );
        } else if p.get_meta(key).is_some() {
            targets_localized += 1;
        }
    }
    assert!(targets_localized > 0, "{stderr}");
    let decoys = psms.iter().filter(|p| p.is_decoy).count();
    assert!(
        stderr.contains(&format!("{decoys} decoy PSM(s) passed through unchanged")),
        "{stderr}"
    );
}

#[test]
fn a_psm_without_spectrum_fails_after_writing() {
    let mut rows = rep1_rows();
    let phospho = rows
        .iter()
        .position(|r| r.peptidoform.contains("UNIMOD:21") || r.peptidoform.contains("Phospho"))
        .expect("a phospho PSM in rep1");
    rows[phospho].scan = 9_999_999;
    let dir = TempDir::new("nospectrum");
    let src = dir.0.join("in.psm.parquet");
    let out = dir.0.join("out.psm.parquet");
    write_rows(&src, &rows, true);
    let (ok, stderr) = localize_file(&src, &out);
    assert!(!ok, "a PSM without spectrum must fail the run: {stderr}");
    assert!(stderr.contains("1 PSM(s)"), "{stderr}");
    assert!(stderr.contains("had no spectrum"), "{stderr}");
    assert!(out.exists(), "partial output must be written");
}
