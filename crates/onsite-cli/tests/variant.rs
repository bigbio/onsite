use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/variant")
        .join(name)
}

fn run_variant(mzml: &str, expected: &str) {
    let dir = std::env::temp_dir().join(format!(
        "onsite-variant-{}-{}",
        std::process::id(),
        mzml.replace('.', "_")
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let out = dir.join("out.tsv");
    let status = Command::new(env!("CARGO_BIN_EXE_onsite"))
        .args([
            "variant",
            "-i",
            fixture(mzml).to_str().unwrap(),
            "-d",
            fixture("psms.csv").to_str().unwrap(),
            "-o",
            out.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success());
    let actual = fs::read(&out).unwrap();
    let expected = fs::read(fixture(expected)).unwrap();
    let normalize = |bytes: Vec<u8>| {
        String::from_utf8_lossy(&bytes)
            .replace("\r\n", "\n")
            .into_bytes()
    };
    assert_eq!(
        normalize(actual),
        normalize(expected),
        "variant output differs for {mzml}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn variant_matches_spectrumai_on_zlib_mzml() {
    run_variant("mini.mzML", "expected.tsv");
}

#[test]
fn variant_matches_spectrumai_on_numpress_mzml() {
    run_variant("mini_numpress_linear.mzML", "expected.tsv");
    run_variant("mini_numpress_slof.mzML", "expected_slof.tsv");
}
