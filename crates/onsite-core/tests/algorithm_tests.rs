use std::collections::HashMap;

use onsite_core::ascore::{run_ascore_batch, AScore, AScoreConfig};
use onsite_core::chemistry::PeptideSequence;
use onsite_core::decoy_flr::{compute_decoy_flr, sites_at_flr, LocalizationTool};
use onsite_core::lucxor::flr::FlrCalculator;
use onsite_core::merge::merge_algorithm_results;
use onsite_core::phosphors::{compute_phosphors, run_phosphors_batch, PhosphoRSConfig};
use onsite_core::psm::{MetaValue, PsmRecord};
use onsite_core::spectrum::{generate_theoretical_spectrum, Peak, Spectrum, TheoSpecConfig};

fn make_synthetic_spectrum(seq_str: &str, charge: i32) -> Spectrum {
    let seq = PeptideSequence::parse(seq_str).unwrap();
    let ions = generate_theoretical_spectrum(
        &seq,
        &TheoSpecConfig {
            add_b_ions: true,
            add_y_ions: true,
            add_first_prefix_ion: true,
            add_losses: false,
            min_charge: 1,
            max_charge: (charge - 1).max(1),
        },
    )
    .unwrap();
    let mut peaks: Vec<Peak> = ions
        .into_iter()
        .map(|ion| Peak {
            mz: ion.mz,
            intensity: 10_000.0,
        })
        .collect();
    // Add background noise peaks across windows
    for k in 0..40 {
        peaks.push(Peak {
            mz: 200.5 + (k as f64) * 23.7,
            intensity: 150.0,
        });
    }
    peaks.sort_by(|a, b| a.mz.partial_cmp(&b.mz).unwrap());
    Spectrum {
        native_id: "scan=1".to_string(),
        scan: Some(1),
        ms_level: 2,
        rt: 100.0,
        precursor_mz: Some(seq.precursor_mz(charge).unwrap()),
        precursor_charge: Some(charge),
        peaks,
    }
}

fn make_psm(row_index: usize, pf: &str, charge: i32) -> PsmRecord {
    let seq = PeptideSequence::parse(pf).unwrap();
    PsmRecord {
        row_index,
        sequence: seq.unmodified_string(),
        peptidoform: pf.to_string(),
        modifications: Vec::new(),
        precursor_charge: charge,
        posterior_error_probability: 0.001,
        is_decoy: false,
        calculated_mz: seq.precursor_mz(charge).unwrap(),
        observed_mz: seq.precursor_mz(charge).unwrap(),
        reference_file_name: "test.mzML".to_string(),
        scan: 1,
        rt: 100.0,
        spectrum_reference: "scan=1".to_string(),
        score: 0.001,
        score_type: "Posterior Error Probability".to_string(),
        higher_score_better: false,
        hit_index: 0,
        peptide_identification_index: row_index as i32,
        psm_metavalues: vec![MetaValue::string("percolator_q_value", "0.001")],
        spectrum_metavalues: Vec::new(),
        run_identifier: "run1".to_string(),
        additional_scores: Vec::new(),
        protein_accessions: Vec::new(),
    }
}

#[test]
fn test_ascore_localizes_true_site_over_wrong_initial_assignment() {
    // True phosphorylation is on S6; search engine initially placed it on S2.
    let spec = make_synthetic_spectrum(
        "AS[UNIMOD:21]PEPTIDESK"
            .replace("S[UNIMOD:21]PEPTIDES", "SPEPTIDES[UNIMOD:21]")
            .as_str(),
        2,
    );
    let wrong_seq = PeptideSequence::parse("AS[UNIMOD:21]PEPTIDESK").unwrap();
    let scorer = AScore::new(AScoreConfig::default());
    let res = scorer.compute(&wrong_seq, &spec);
    assert!(res.scored);
    assert_eq!(
        res.localized_sequence.to_proforma_unimod(),
        "ASPEPTIDES[UNIMOD:21]K"
    );
    assert!(
        res.best_ascore > 20.0,
        "expected high AScore, got {}",
        res.best_ascore
    );
}

#[test]
fn test_ascore_unambiguous_single_site() {
    let spec = make_synthetic_spectrum("PEPAIDES[UNIMOD:21]K", 2);
    let seq = PeptideSequence::parse("PEPAIDES[UNIMOD:21]K").unwrap();
    let scorer = AScore::new(AScoreConfig::default());
    let res = scorer.compute(&seq, &spec);
    assert!(res.scored);
    assert_eq!(res.best_ascore, 1000.0);
    assert_eq!(res.pep_score, 1000.0);
}

#[test]
fn test_phosphors_localizes_true_site() {
    let spec = make_synthetic_spectrum("ASPEPTIDES[UNIMOD:21]K", 2);
    let wrong_seq = PeptideSequence::parse("AS[UNIMOD:21]PEPTIDESK").unwrap();
    let res = compute_phosphors(&wrong_seq, &spec, &PhosphoRSConfig::default()).unwrap();
    assert_eq!(
        res.best_sequence.to_proforma_unimod(),
        "ASPEPTIDES[UNIMOD:21]K"
    );
    assert!(*res.site_probs_0based.get(&9).unwrap() > 99.0);
    assert!(*res.site_deltas_1based.get(&10).unwrap() > 10.0);
}

#[test]
fn test_flr_calculator_monotonic_decreasing() {
    let mut calc = FlrCalculator::new(0.1);
    for i in 1..=50 {
        calc.add_psm(i as f64 * 1.5, false);
    }
    for i in 1..=6 {
        calc.add_psm(i as f64 * 0.8, true);
    }
    calc.fit();
    assert!(!calc.mapping.is_empty());
    let (g_lo, l_lo) = calc.find_closest_flr(2.0);
    let (g_hi, l_hi) = calc.find_closest_flr(60.0);
    assert!(
        g_hi <= g_lo + 1e-12,
        "global FLR should decrease: {g_lo} -> {g_hi}"
    );
    assert!(
        l_hi <= l_lo + 1e-12,
        "local FLR should decrease: {l_lo} -> {l_hi}"
    );
    assert!(g_hi < 0.05);
}

#[test]
fn test_merge_and_decoy_flr_end_to_end() {
    let spec = make_synthetic_spectrum("ASPEPTIDES[UNIMOD:21]K", 2);
    let psm = make_psm(0, "AS[UNIMOD:21]PEPTIDESK", 2);
    let psms = vec![psm];
    let mut map = HashMap::new();
    map.insert(1i32, spec);

    let (a_out, _) = run_ascore_batch(
        &psms,
        |p| map.get(&p.scan),
        &AScoreConfig {
            add_decoys: true,
            ..Default::default()
        },
    );
    let (p_out, _) = run_phosphors_batch(
        &psms,
        |p| map.get(&p.scan),
        &PhosphoRSConfig {
            add_decoys: true,
            ..Default::default()
        },
    );

    let (merged, m_stats) = merge_algorithm_results(&psms, &a_out, &p_out, &a_out);
    assert_eq!(m_stats.merged, 1);
    assert_eq!(merged[0].score_type, "onsite_combined_score");
    assert!(merged[0].get_meta("AScore_sequence").is_some());
    assert!(merged[0].get_meta("PhosphoRS_sequence").is_some());
    assert!(merged[0].get_meta("Luciphor_sequence").is_some());

    let flr = compute_decoy_flr(
        &[
            (LocalizationTool::Ascore, a_out.as_slice()),
            (LocalizationTool::Phosphors, p_out.as_slice()),
        ],
        Some(0.01),
        true,
    );
    let (tot_a, tgt_a, dec_a) = sites_at_flr(&flr[&LocalizationTool::Ascore].curve, 0.05);
    assert_eq!((tot_a, tgt_a, dec_a), (1, 1, 0));
}
