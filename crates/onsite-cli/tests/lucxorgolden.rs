//! Characterization tests: pin the phospho LucXor output on the bundled `data/` pairs
//! (seed 42, one thread) byte for byte. `onsite lucxor` is compared against
//! `fixtures/lucxorgolden.tsv`; the merged `onsite all` output (which carries
//! `Luciphor_delta_score` and `Luciphor_sequence`) against `fixtures/lucxormergegolden.tsv`.
//! `onsite lucxor` with HCD, a 20 ppm fragment tolerance and four threads is compared, rows
//! sorted, against `fixtures/lucxorhcdgolden.tsv`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use onsite_io::read_identifications;

const CORE: [&str; 5] = [
    "rep",
    "spectrum_reference",
    "peptidoform",
    "score_type",
    "score",
];
const LUCXOR_METAS: [&str; 4] = [
    "Luciphor_local_flr",
    "Luciphor_global_flr",
    "Luciphor_pep_score",
    "Luciphor_site_scores",
];
const MERGE_METAS: [&str; 6] = [
    "Luciphor_sequence",
    "Luciphor_delta_score",
    "Luciphor_local_flr",
    "Luciphor_global_flr",
    "Luciphor_pep_score",
    "Luciphor_site_scores",
];

/// Removes the scratch directory when dropped, also when an assertion panics.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("onsite_lucxorgolden_{tag}_{}", std::process::id()));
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

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."))
}

/// Parameters of the CID golden runs: 0.5 Da fragment tolerance, one thread.
const CID_ONE_THREAD: [&str; 8] = [
    "--fragment-method",
    "CID",
    "--fragment-mass-tolerance",
    "0.5",
    "--fragment-mass-unit",
    "Da",
    "--threads",
    "1",
];

/// Parameters of the HCD golden run: 20 ppm fragment tolerance, four threads.
const HCD_FOUR_THREADS: [&str; 8] = [
    "--fragment-method",
    "HCD",
    "--fragment-mass-tolerance",
    "20",
    "--fragment-mass-unit",
    "ppm",
    "--threads",
    "4",
];

/// Runs `onsite <subcommand>` on rep1 and rep2 with `params` and the shared modelling
/// parameters (seed 42), and returns a TSV of the core PSM fields plus the requested
/// metavalues, one row per PSM in output order.
fn golden_tsv(tag: &str, subcommand: &str, metas: &[&str], params: &[&str]) -> String {
    let data = repo_root().join("data");
    let dir = TempDir::new(tag);

    let mut tsv = CORE
        .iter()
        .chain(metas.iter())
        .copied()
        .collect::<Vec<_>>()
        .join("\t");
    tsv.push('\n');
    for rep in ["rep1", "rep2"] {
        let stem = format!("SF_200217_pPeptideLibrary_pool1_HCDnlETcaD_OT_{rep}");
        let mzml = data.join(format!("{stem}.mzML"));
        let idpq = data.join(format!("{stem}_comet_perc.idparquet"));
        let out = dir.0.join(format!("{rep}_{subcommand}.idparquet"));
        let res = Command::new(env!("CARGO_BIN_EXE_onsite"))
            .args([
                subcommand,
                "-i",
                mzml.to_str().unwrap(),
                "-d",
                idpq.to_str().unwrap(),
                "-o",
                out.to_str().unwrap(),
            ])
            .args(params)
            .args([
                "--min-num-psms-model",
                "10",
                "--modeling-score-threshold",
                "0.5",
                "--seed",
                "42",
            ])
            .output()
            .expect("failed to execute onsite binary");
        assert!(
            res.status.success(),
            "{subcommand} {rep} failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );
        let ds = read_identifications(&out).expect("read output idparquet");
        for psm in &ds.psms {
            let score = psm.score.to_string();
            let mut fields = vec![
                rep,
                psm.spectrum_reference.as_str(),
                psm.peptidoform.as_str(),
                psm.score_type.as_str(),
                score.as_str(),
            ];
            for key in metas {
                fields.push(psm.get_meta(key).unwrap_or(""));
            }
            tsv.push_str(&fields.join("\t"));
            tsv.push('\n');
        }
    }
    tsv
}

/// Two output lines are the same when every field is equal, or both are numbers that differ by
/// less than 1e-9 relative. The floating point sums and logarithms differ in the last digits
/// between operating systems and CPU architectures, so the comparison is exact only on Linux,
/// where the fixtures were produced.
fn same_up_to_rounding(got: &str, want: &str) -> bool {
    if cfg!(target_os = "linux") {
        return false;
    }
    let split = |s: &str| -> Vec<String> {
        s.split(['|', ';', ',', '=', '\t', ':', '{', '}', ' '])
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
        match (a.parse::<f64>(), b.parse::<f64>()) {
            (Ok(x), Ok(y)) => (x - y).abs() <= 1e-9 * x.abs().max(y.abs()),
            _ => false,
        }
    })
}

/// Compares `actual` against the fixture line by line, ignoring line endings, and panics with
/// the first differing line.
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
fn lucxor_phospho_output_is_stable() {
    let tsv = golden_tsv("lucxor", "lucxor", &LUCXOR_METAS, &CID_ONE_THREAD);
    assert_matches_fixture(&tsv, "lucxorgolden.tsv");
}

#[test]
fn lucxor_all_merge_output_is_stable() {
    let tsv = golden_tsv("all", "all", &MERGE_METAS, &CID_ONE_THREAD);
    assert_matches_fixture(&tsv, "lucxormergegolden.tsv");
}

/// HCD with a ppm tolerance on four threads. Data rows are sorted (header first) before the
/// comparison, so the pin does not depend on the order in which threads finish.
#[test]
fn lucxor_hcd_four_threads_output_is_stable() {
    let tsv = golden_tsv("lucxorhcd", "lucxor", &LUCXOR_METAS, &HCD_FOUR_THREADS);
    let mut lines = tsv.lines();
    let header = lines.next().unwrap_or("");
    let mut rows: Vec<&str> = lines.collect();
    rows.sort_unstable();
    let mut sorted = String::with_capacity(tsv.len());
    sorted.push_str(header);
    sorted.push('\n');
    for row in rows {
        sorted.push_str(row);
        sorted.push('\n');
    }
    assert_matches_fixture(&sorted, "lucxorhcdgolden.tsv");
}
