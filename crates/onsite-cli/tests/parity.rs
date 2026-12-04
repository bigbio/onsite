//! End-to-end numerical parity tests against committed Python `onsite` baselines on `data/`
//! (`rep1` and `rep2`) plus CLI contract checks (`decoy-flr` stdout and legacy Python flags).

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use onsite_core::psm::parse_py_site_dict;
use onsite_io::read_identifications;
use serde_json::Value;

static NEXT_TMP: AtomicU64 = AtomicU64::new(0);

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."))
}

fn temp_dir(tag: &str) -> PathBuf {
    let n = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("onsite_parity_{tag}_{}_{}", std::process::id(), n));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn load_baselines() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("python_parity_baselines.json");
    let raw = fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read baseline fixture {}: {e}", path.display()));
    serde_json::from_str(&raw).expect("valid parity baseline JSON")
}

fn run_cli(args: &[&str]) -> std::process::Output {
    let bin = env!("CARGO_BIN_EXE_onsite");
    Command::new(bin)
        .args(args)
        .output()
        .expect("failed to execute onsite binary")
}

struct CompareSpec<'a> {
    run_name: &'a str,
    pep_key: &'a str,
    site_key: &'a str,
    site_tol: f64,
    pep_tol: Option<f64>,
    allow_py35_deam_skip: bool,
}

fn compare_run(spec: &CompareSpec<'_>, baseline_rows: &[Value], out_path: &Path) {
    let run_name = spec.run_name;
    let pep_key = spec.pep_key;
    let site_key = spec.site_key;
    let site_tol = spec.site_tol;
    let pep_tol = spec.pep_tol;
    let allow_py35_deam_skip = spec.allow_py35_deam_skip;
    let ds = read_identifications(out_path).expect("read Rust output idparquet");
    assert_eq!(
        ds.psms.len(),
        baseline_rows.len(),
        "{run_name}: PSM row count mismatch"
    );

    let mut pf_diffs = 0usize;
    let mut max_site_diff = 0.0f64;
    let mut max_pep_diff = 0.0f64;

    for (idx, (psm, expected)) in ds.psms.iter().zip(baseline_rows.iter()).enumerate() {
        let exp_pf = expected["peptidoform"].as_str().unwrap();
        let exp_pep = expected["pep_score"].as_f64();
        let rust_pep = psm.get_meta(pep_key).and_then(|s| s.parse::<f64>().ok());

        if allow_py35_deam_skip
            && exp_pep.is_some_and(|v| (v + 1.0).abs() < 1e-9)
            && rust_pep.is_some_and(|v| v >= 0.0)
        {
            continue;
        }

        if psm.peptidoform != exp_pf {
            pf_diffs += 1;
        }

        if let (Some(tol), Some(ep), Some(rp)) = (pep_tol, exp_pep, rust_pep) {
            let d = (ep - rp).abs();
            max_pep_diff = max_pep_diff.max(d);
            assert!(
                d <= tol,
                "{run_name} row {idx}: {pep_key} diff {d:.6} > {tol} (py={ep}, rs={rp})"
            );
        }

        let exp_sites: HashMap<usize, f64> = expected["site_scores"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.parse::<usize>().unwrap(), v.as_f64().unwrap()))
            .collect();
        let rust_sites = psm
            .get_meta(site_key)
            .and_then(parse_py_site_dict)
            .unwrap_or_default();
        assert_eq!(
            rust_sites.len(),
            exp_sites.len(),
            "{run_name} row {idx}: site count mismatch (py={exp_sites:?}, rs={rust_sites:?})"
        );
        for (site, exp_val) in &exp_sites {
            let rs_val = rust_sites
                .get(site)
                .unwrap_or_else(|| panic!("{run_name} row {idx}: missing site {site}"));
            let d = (exp_val - rs_val).abs();
            max_site_diff = max_site_diff.max(d);
            assert!(
                d <= site_tol,
                "{run_name} row {idx} site {site}: diff {d:.3e} > {site_tol:.3e} (py={exp_val}, rs={rs_val})"
            );
        }
    }

    assert_eq!(
        pf_diffs, 0,
        "{run_name}: expected 0 peptidoform mismatches (max_site_diff={max_site_diff:.3e}, max_pep_diff={max_pep_diff:.4})"
    );
}

#[test]
fn test_python_parity_rep1_and_rep2() {
    let root = repo_root();
    let data = root.join("data");
    let baselines = load_baselines();
    let runs = baselines["runs"].as_object().unwrap();
    let dir = temp_dir("rep12");

    for rep in ["rep1", "rep2"] {
        let mzml = data.join(format!(
            "SF_200217_pPeptideLibrary_pool1_HCDnlETcaD_OT_{rep}.mzML"
        ));
        let idpq = data.join(format!(
            "SF_200217_pPeptideLibrary_pool1_HCDnlETcaD_OT_{rep}_comet_perc.idparquet"
        ));
        let mzml_s = mzml.to_str().unwrap();
        let idpq_s = idpq.to_str().unwrap();

        let out_a = dir.join(format!("{rep}_ascore.idparquet"));
        let res_a = run_cli(&[
            "ascore",
            "-i",
            mzml_s,
            "-d",
            idpq_s,
            "-o",
            out_a.to_str().unwrap(),
            "--fragment-mass-tolerance",
            "0.05",
            "--fragment-mass-unit",
            "Da",
            "--threads",
            "2",
        ]);
        assert!(
            res_a.status.success(),
            "ascore {rep} failed: {}",
            String::from_utf8_lossy(&res_a.stderr)
        );
        compare_run(
            &CompareSpec {
                run_name: &format!("{rep}_ascore"),
                pep_key: "AScore_pep_score",
                site_key: "AScore_site_scores",
                site_tol: 1e-11,
                pep_tol: Some(1e-11),
                allow_py35_deam_skip: false,
            },
            runs[&format!("{rep}_ascore")].as_array().unwrap(),
            &out_a,
        );

        let out_p = dir.join(format!("{rep}_phosphors.idparquet"));
        let res_p = run_cli(&[
            "phosphors",
            "-i",
            mzml_s,
            "-d",
            idpq_s,
            "-o",
            out_p.to_str().unwrap(),
            "--fragment-mass-tolerance",
            "0.05",
            "--fragment-mass-unit",
            "Da",
            "--threads",
            "2",
        ]);
        assert!(
            res_p.status.success(),
            "phosphors {rep} failed: {}",
            String::from_utf8_lossy(&res_p.stderr)
        );
        compare_run(
            &CompareSpec {
                run_name: &format!("{rep}_phosphors"),
                pep_key: "PhosphoRS_pep_score",
                site_key: "PhosphoRS_site_probs",
                site_tol: 0.05,
                pep_tol: None,
                allow_py35_deam_skip: true,
            },
            runs[&format!("{rep}_phosphors")].as_array().unwrap(),
            &out_p,
        );

        let out_l = dir.join(format!("{rep}_lucxor.idparquet"));
        let res_l = run_cli(&[
            "lucxor",
            "-i",
            mzml_s,
            "-d",
            idpq_s,
            "-o",
            out_l.to_str().unwrap(),
            "--fragment-method",
            "CID",
            "--fragment-mass-tolerance",
            "0.5",
            "--fragment-mass-unit",
            "Da",
            "--min-num-psms-model",
            "10",
            "--modeling-score-threshold",
            "0.5",
            "--threads",
            "2",
        ]);
        assert!(
            res_l.status.success(),
            "lucxor {rep} failed: {}",
            String::from_utf8_lossy(&res_l.stderr)
        );
        compare_run(
            &CompareSpec {
                run_name: &format!("{rep}_lucxor_cid"),
                pep_key: "Luciphor_pep_score",
                site_key: "Luciphor_site_scores",
                site_tol: 0.025,
                pep_tol: Some(0.04),
                allow_py35_deam_skip: false,
            },
            runs[&format!("{rep}_lucxor_cid")].as_array().unwrap(),
            &out_l,
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_cli_decoy_flr_stdout_and_legacy_python_flags() {
    let root = repo_root();
    let data = root.join("data");
    let dir = temp_dir("cli_contract");

    let mzml = data.join("SF_200217_pPeptideLibrary_pool1_HCDnlETcaD_OT_rep1.mzML");
    let idpq = data.join("SF_200217_pPeptideLibrary_pool1_HCDnlETcaD_OT_rep1_comet_perc.idparquet");
    let mzml_s = mzml.to_str().unwrap();
    let idpq_s = idpq.to_str().unwrap();

    // 1. Legacy --debug, -in/-id/-out, --decoy-neutral-losses, --rt-tolerance, --log-file accepted.
    let out_a = dir.join("a_dec.idparquet");
    let res_a = run_cli(&[
        "ascore",
        "--debug",
        "-in",
        mzml_s,
        "-id",
        idpq_s,
        "-out",
        out_a.to_str().unwrap(),
        "--add-decoys",
    ]);
    assert!(
        res_a.status.success(),
        "ascore --debug failed: {}",
        String::from_utf8_lossy(&res_a.stderr)
    );

    let out_l = dir.join("l_dec.idparquet");
    let log_dummy = dir.join("unused.log");
    let res_l = run_cli(&[
        "lucxor",
        "--debug",
        "-in",
        mzml_s,
        "-id",
        idpq_s,
        "-out",
        out_l.to_str().unwrap(),
        "--add-decoys",
        "--min-num-psms-model",
        "10",
        "--modeling-score-threshold",
        "0.5",
        "--decoy-neutral-losses",
        "X -H3PO4 -97.97690",
        "--rt-tolerance",
        "10.0",
        "--log-file",
        log_dummy.to_str().unwrap(),
    ]);
    assert!(
        res_l.status.success(),
        "lucxor legacy flags failed: {}",
        String::from_utf8_lossy(&res_l.stderr)
    );

    // 2. onsite all accepts --max-peptide-length and --max-num-perm 0.
    let out_all = dir.join("all.idparquet");
    let res_all = run_cli(&[
        "all",
        "-i",
        mzml_s,
        "-d",
        idpq_s,
        "-o",
        out_all.to_str().unwrap(),
        "--min-num-psms-model",
        "10",
        "--modeling-score-threshold",
        "0.5",
        "--max-peptide-length",
        "40",
        "--max-num-perm",
        "0",
    ]);
    assert!(
        res_all.status.success(),
        "onsite all failed: {}",
        String::from_utf8_lossy(&res_all.stderr)
    );

    // 3. decoy-flr --quiet prints the formatted report table to stdout with formatted threshold.
    let res_flr = run_cli(&[
        "decoy-flr",
        "--quiet",
        "--ascore",
        out_a.to_str().unwrap(),
        "--lucxor",
        out_l.to_str().unwrap(),
        "--q-value-threshold",
        "0.01",
    ]);
    assert!(
        res_flr.status.success(),
        "decoy-flr failed: {}",
        String::from_utf8_lossy(&res_flr.stderr)
    );
    let stdout = String::from_utf8_lossy(&res_flr.stdout);
    assert!(
        stdout.contains("q-value < 0.01"),
        "expected formatted q-value threshold on stdout, got:\n{stdout}"
    );
    assert!(
        !stdout.contains("Some("),
        "must not print Rust Debug Option on stdout:\n{stdout}"
    );
    assert!(
        stdout.contains("ascore") && stdout.contains("lucxor"),
        "expected tool rows on stdout:\n{stdout}"
    );

    let _ = fs::remove_dir_all(&dir);
}
