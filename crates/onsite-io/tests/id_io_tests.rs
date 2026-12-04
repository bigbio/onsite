//! Round-trip and cross-format tests for `idParquet`, `idXML`, and `mzIdentML`.

use std::fs;
use std::path::PathBuf;

use onsite_core::chemistry::PeptideSequence;
use onsite_core::psm::{MetaValue, ProteinEvidence, ProteinRecord, PsmRecord};
use onsite_io::{
    detect_format, detect_output_format, read_identifications, write_identifications, IdDataset,
    IdFormat,
};

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("onsite_io_test_{}_{}", name, std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn sample_dataset() -> IdDataset {
    let p1 = PeptideSequence::parse("ESKS[UNIMOD:21]SPRPTAEK").unwrap();
    let p2 = PeptideSequence::parse("[UNIMOD:1]-EY[UNIMOD:21]RLKQVST[UNIMOD:21]AK").unwrap();
    let p3 = PeptideSequence::parse("ESKA[UNIMOD:99913]SPRPTAEK").unwrap();

    let psms = vec![
        PsmRecord {
            row_index: 0,
            sequence: p1.unmodified_string(),
            peptidoform: p1.to_proforma_unimod(),
            modifications: p1.to_idparquet_modifications(None),
            precursor_charge: 2,
            posterior_error_probability: 0.012,
            is_decoy: false,
            calculated_mz: p1.precursor_mz(2).unwrap(),
            observed_mz: p1.precursor_mz(2).unwrap() + 0.0005,
            reference_file_name: "sample.mzML".to_string(),
            scan: 1910,
            rt: 657.9,
            spectrum_reference: "controllerType=0 controllerNumber=1 scan=1910".to_string(),
            score: 0.012,
            score_type: "Posterior Error Probability".to_string(),
            higher_score_better: false,
            hit_index: 0,
            search_rank: None,
            peptide_identification_index: 0,
            psm_metavalues: vec![
                MetaValue::double("AScore_pep_score", 115.632),
                MetaValue::double("AScore_1", 23.98),
                MetaValue {
                    name: "isotope_error".to_string(),
                    value: "0".to_string(),
                    value_type: "int".to_string(),
                },
                MetaValue::string("AScore_site_scores", "{4: 23.98}"),
            ],
            spectrum_metavalues: Vec::new(),
            run_identifier: "run1".to_string(),
            additional_scores: Vec::new(),
            protein_accessions: vec![
                ProteinEvidence {
                    accession: "P12345".to_string(),
                    aa_before: "K".to_string(),
                    aa_after: "R".to_string(),
                    start: 10,
                    end: 21,
                },
                ProteinEvidence {
                    accession: "P67890".to_string(),
                    aa_before: "[".to_string(),
                    aa_after: "]".to_string(),
                    start: 0,
                    end: 11,
                },
            ],
        },
        PsmRecord {
            row_index: 1,
            sequence: p2.unmodified_string(),
            peptidoform: p2.to_proforma_unimod(),
            modifications: p2.to_idparquet_modifications(None),
            precursor_charge: 2,
            posterior_error_probability: 0.381,
            is_decoy: true,
            calculated_mz: p2.precursor_mz(2).unwrap(),
            observed_mz: p2.precursor_mz(2).unwrap() + 0.5,
            reference_file_name: "sample.mzML".to_string(),
            scan: 1939,
            rt: 664.1,
            spectrum_reference: "controllerType=0 controllerNumber=1 scan=1939".to_string(),
            score: 0.381,
            score_type: "Posterior Error Probability".to_string(),
            higher_score_better: false,
            hit_index: 0,
            search_rank: None,
            peptide_identification_index: 1,
            psm_metavalues: vec![MetaValue::double("AScore_pep_score", 10.96)],
            spectrum_metavalues: Vec::new(),
            run_identifier: "run1".to_string(),
            additional_scores: Vec::new(),
            protein_accessions: vec![ProteinEvidence {
                accession: "DECOY_P99999".to_string(),
                aa_before: "R".to_string(),
                aa_after: "I".to_string(),
                start: 234,
                end: 244,
            }],
        },
        PsmRecord {
            row_index: 2,
            sequence: p3.unmodified_string(),
            peptidoform: p3.to_proforma_unimod(),
            modifications: p3.to_idparquet_modifications(None),
            precursor_charge: 2,
            posterior_error_probability: 0.0,
            is_decoy: false,
            calculated_mz: p3.precursor_mz(2).unwrap(),
            observed_mz: p3.precursor_mz(2).unwrap(),
            reference_file_name: "sample.mzML".to_string(),
            scan: 2001,
            rt: 700.0,
            spectrum_reference: "controllerType=0 controllerNumber=1 scan=2001".to_string(),
            score: 0.0,
            score_type: "Posterior Error Probability".to_string(),
            higher_score_better: false,
            hit_index: 0,
            search_rank: None,
            peptide_identification_index: 2,
            psm_metavalues: vec![
                MetaValue {
                    name: "num_matched_peptides".to_string(),
                    value: "42".to_string(),
                    value_type: "int".to_string(),
                },
                MetaValue::string("regular_phospho_count", "0"),
                MetaValue::string("phospho_decoy_count", "1"),
            ],
            spectrum_metavalues: Vec::new(),
            run_identifier: "run1".to_string(),
            additional_scores: Vec::new(),
            protein_accessions: Vec::new(),
        },
    ];

    let proteins = vec![
        ProteinRecord {
            accession: "P12345".to_string(),
            score: 0.0,
            rank: 0,
            sequence: String::new(),
            description: "Kinase A".to_string(),
            is_decoy: false,
            run_identifier: "run1".to_string(),
        },
        ProteinRecord {
            accession: "P67890".to_string(),
            score: 0.0,
            rank: 0,
            sequence: String::new(),
            description: "Kinase B".to_string(),
            is_decoy: false,
            run_identifier: "run1".to_string(),
        },
        ProteinRecord {
            accession: "DECOY_P99999".to_string(),
            score: 0.0,
            rank: 0,
            sequence: String::new(),
            description: "Decoy".to_string(),
            is_decoy: true,
            run_identifier: "run1".to_string(),
        },
    ];

    IdDataset {
        format: IdFormat::IdParquet,
        source_path: PathBuf::from("synthetic"),
        psms,
        proteins,
        source_idparquet: None,
    }
}

#[test]
fn test_format_detection() {
    let dir = temp_dir("format_detection");
    assert_eq!(
        detect_format(dir.join("foo.idparquet")).unwrap(),
        IdFormat::IdParquet
    );
    assert_eq!(
        detect_format(dir.join("foo.idXML")).unwrap(),
        IdFormat::IdXml
    );
    assert_eq!(
        detect_format(dir.join("foo.idxml")).unwrap(),
        IdFormat::IdXml
    );
    assert_eq!(
        detect_format(dir.join("foo.mzid")).unwrap(),
        IdFormat::MzIdentMl
    );
    assert_eq!(
        detect_format(dir.join("foo.mzIdentML")).unwrap(),
        IdFormat::MzIdentMl
    );
    assert!(detect_format(dir.join("foo.txt")).is_err());
    assert_eq!(
        detect_output_format(dir.join("results_dir")).unwrap(),
        IdFormat::IdParquet
    );
    assert!(detect_output_format(dir.join("results.csv")).is_err());

    // Unsupported output extensions must stay rejected even when a sibling .idparquet exists.
    let sibling = dir.join("results.csv.idparquet");
    fs::create_dir_all(&sibling).unwrap();
    fs::write(sibling.join("psms.parquet"), b"").unwrap();
    assert!(detect_output_format(dir.join("results.csv")).is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_idxml_roundtrip_and_cross_format_to_idparquet() {
    let dir = temp_dir("idxml");
    let ds = sample_dataset();
    let idxml_path = dir.join("out.idXML");
    write_identifications(&idxml_path, &ds, &ds.psms).unwrap();

    let loaded = read_identifications(&idxml_path).unwrap();
    assert_eq!(loaded.format, IdFormat::IdXml);
    assert_eq!(loaded.psms.len(), 3);

    assert_eq!(loaded.psms[0].peptidoform, "ESKS[UNIMOD:21]SPRPTAEK");
    assert_eq!(loaded.psms[0].scan, 1910);
    assert!(!loaded.psms[0].is_decoy);
    assert!((loaded.psms[0].score - 0.012).abs() < 1e-12);
    assert_eq!(loaded.psms[0].protein_accessions.len(), 2);
    assert_eq!(loaded.psms[0].protein_accessions[0].accession, "P12345");
    assert_eq!(loaded.psms[0].protein_accessions[0].start, 10);
    assert_eq!(loaded.psms[0].protein_accessions[1].accession, "P67890");
    assert_eq!(loaded.psms[0].get_meta("AScore_1"), Some("23.98"));
    let iso_mv = loaded.psms[0]
        .psm_metavalues
        .iter()
        .find(|m| m.name == "isotope_error")
        .unwrap();
    assert_eq!(iso_mv.value_type, "int");

    assert_eq!(
        loaded.psms[1].peptidoform,
        "[UNIMOD:1]-EY[UNIMOD:21]RLKQVST[UNIMOD:21]AK"
    );
    assert!(loaded.psms[1].is_decoy);
    assert_eq!(loaded.psms[1].scan, 1939);

    assert_eq!(loaded.psms[2].peptidoform, "ESKA[UNIMOD:99913]SPRPTAEK");
    assert_eq!(loaded.psms[2].score, 0.0);

    // Cross-format conversion: idXML -> idParquet (from scratch) -> read back
    let pq_path = dir.join("converted");
    let written = write_identifications(&pq_path, &loaded, &loaded.psms).unwrap();
    assert!(written.join("psms.parquet").is_file());
    assert!(written.join("proteins.parquet").is_file());

    let pq_loaded = read_identifications(&written).unwrap();
    assert_eq!(pq_loaded.format, IdFormat::IdParquet);
    assert_eq!(pq_loaded.psms.len(), 3);
    assert_eq!(pq_loaded.psms[0].peptidoform, "ESKS[UNIMOD:21]SPRPTAEK");
    assert_eq!(pq_loaded.psms[0].protein_accessions.len(), 2);
    assert!(pq_loaded.psms[1].is_decoy);
    assert_eq!(pq_loaded.psms[2].peptidoform, "ESKA[UNIMOD:99913]SPRPTAEK");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_mzid_roundtrip_including_phosphodecoy_and_zero_score() {
    let dir = temp_dir("mzid");
    let ds = sample_dataset();
    let mzid_path = dir.join("out.mzid");
    write_identifications(&mzid_path, &ds, &ds.psms).unwrap();

    // Ensure UNIMOD:99913 is NOT emitted raw in mzid (OpenMS CV validation requirement)
    let raw_xml = fs::read_to_string(&mzid_path).unwrap();
    assert!(!raw_xml.contains("UNIMOD:99913"));

    let loaded = read_identifications(&mzid_path).unwrap();
    assert_eq!(loaded.format, IdFormat::MzIdentMl);
    assert_eq!(loaded.psms.len(), 3);

    assert_eq!(loaded.psms[0].peptidoform, "ESKS[UNIMOD:21]SPRPTAEK");
    assert_eq!(loaded.psms[0].scan, 1910);
    assert!(!loaded.psms[0].is_decoy);
    assert!((loaded.psms[0].score - 0.012).abs() < 1e-12);
    assert!((loaded.psms[0].rt - 657.9).abs() < 1e-6);
    assert_eq!(loaded.psms[0].protein_accessions.len(), 2);
    assert_eq!(loaded.psms[0].protein_accessions[0].accession, "P12345");
    assert_eq!(loaded.psms[0].protein_accessions[0].start, 10);
    assert_eq!(loaded.psms[0].get_meta("AScore_1"), Some("23.98"));

    assert_eq!(
        loaded.psms[1].peptidoform,
        "[UNIMOD:1]-EY[UNIMOD:21]RLKQVST[UNIMOD:21]AK"
    );
    assert!(loaded.psms[1].is_decoy);

    // PhosphoDecoy survives mzid round-trip AND score 0.0 is NOT overwritten by num_matched_peptides=42
    assert_eq!(loaded.psms[2].peptidoform, "ESKA[UNIMOD:99913]SPRPTAEK");
    assert_eq!(loaded.psms[2].score, 0.0);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_proforma_v2_io_interop_unlocalized_global_formula_and_custom_delta() {
    let dir = temp_dir("proforma_v2_io");
    let mut ds = sample_dataset();
    ds.psms[0].peptidoform = "[UNIMOD:21]?ESKSSPR".to_string();
    ds.psms[0].sequence = "ESKSSPR".to_string();
    ds.psms[0].modifications = Vec::new();
    ds.psms[1].peptidoform = "<[UNIMOD:4]@C>AS[UNIMOD:21]CPTK".to_string();
    ds.psms[1].sequence = "ASCPTK".to_string();
    ds.psms[1].modifications = Vec::new();
    ds.psms[2].peptidoform = "[Formula:C2H2O]-ESKS[MOD:00046]Y[+15.123456]K".to_string();
    ds.psms[2].sequence = "ESKSYK".to_string();
    ds.psms[2].modifications = Vec::new();

    // 1. idParquet preserves unlocalized Unknown.0, expands global fixed mod on C.3, and emits Formula + custom mass delta.
    let pq_dir = dir.join("pf2.idparquet");
    write_identifications(&pq_dir, &ds, &ds.psms).unwrap();
    let pq_back = read_identifications(&pq_dir).unwrap();
    assert!(pq_back.psms[0].modifications.iter().any(
        |m| m.accession == "UNIMOD:21" && m.positions.iter().any(|p| p.position == "Unknown.0")
    ));
    assert!(pq_back.psms[1]
        .modifications
        .iter()
        .any(|m| m.accession == "UNIMOD:4" && m.positions.iter().any(|p| p.position == "C.3")));
    assert!(pq_back.psms[2]
        .modifications
        .iter()
        .any(|m| m.accession == "+15.123456" && m.positions.iter().any(|p| p.position == "Y.5")));

    // 2. mzIdentML writes unlocalized UNIMOD:21, global UNIMOD:4 on C, and exact mass deltas for Formula:C2H2O and +15.123456.
    let mzid_path = dir.join("pf2.mzid");
    write_identifications(&mzid_path, &ds, &ds.psms).unwrap();
    let mzid_xml = fs::read_to_string(&mzid_path).unwrap();
    assert!(mzid_xml.contains("monoisotopicMassDelta=\"42.010565\""));
    assert!(mzid_xml.contains("monoisotopicMassDelta=\"15.123456\""));
    assert!(mzid_xml.contains("UNIMOD:4"));
    let mzid_back = read_identifications(&mzid_path).unwrap();
    assert!(mzid_back.psms[0].modifications.iter().any(
        |m| m.accession == "UNIMOD:21" && m.positions.iter().any(|p| p.position == "Unknown.0")
    ));
    assert_eq!(mzid_back.psms[1].peptidoform, "AS[UNIMOD:21]C[UNIMOD:4]PTK");

    // 3. idXML expands <[UNIMOD:4]@C> inline to OpenMS notation so it round-trips as AS[UNIMOD:21]C[UNIMOD:4]PTK.
    let idxml_path = dir.join("pf2.idXML");
    write_identifications(&idxml_path, &ds, &ds.psms).unwrap();
    let idxml_back = read_identifications(&idxml_path).unwrap();
    assert_eq!(
        idxml_back.psms[1].peptidoform,
        "AS[UNIMOD:21]C[UNIMOD:4]PTK"
    );

    let _ = fs::remove_dir_all(&dir);
}
