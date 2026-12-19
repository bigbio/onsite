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
        search_rank: None,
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
    use onsite_core::lucxor::config::LucXorConfig;
    use onsite_core::lucxor::run_lucxor_batch;

    let mut spec1 = make_synthetic_spectrum("ASPEPTIDES[UNIMOD:21]K", 2);
    spec1.peaks.push(Peak {
        mz: 155.0,
        intensity: 15.0,
    });
    spec1.peaks.push(Peak {
        mz: 175.0,
        intensity: 20.0,
    });
    let mut spec2 = make_synthetic_spectrum("ESKS[UNIMOD:21]PRPTAEK", 2);
    spec2.peaks.push(Peak {
        mz: 165.0,
        intensity: 18.0,
    });
    spec2.peaks.push(Peak {
        mz: 185.0,
        intensity: 22.0,
    });
    let psm1 = make_psm(0, "AS[UNIMOD:21]PEPTIDESK", 2);
    let mut psm2 = make_psm(1, "ES[UNIMOD:21]KSPRPTAEK", 2);
    psm2.scan = 2;
    psm2.spectrum_reference = "scan=2".to_string();
    let psms = vec![psm1, psm2];
    let mut map = HashMap::new();
    map.insert(1i32, spec1);
    map.insert(2i32, spec2);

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
    let (l_out, l_stats) = run_lucxor_batch(
        &psms,
        |p| map.get(&p.scan),
        &LucXorConfig {
            min_num_psms_model: 2,
            modeling_score_threshold: Some(0.0),
            ..Default::default()
        },
    )
    .expect("lucxor batch should train and score");
    assert_eq!(l_stats.training_psms, 2);

    let (merged, m_stats) = merge_algorithm_results(&psms, &a_out, &p_out, &l_out);
    assert_eq!(m_stats.merged, 2);
    assert_eq!(merged[0].score_type, "onsite_combined_score");
    assert!(merged[0].get_meta("AScore_sequence").is_some());
    assert!(merged[0].get_meta("PhosphoRS_sequence").is_some());
    assert!(merged[0].get_meta("Luciphor_sequence").is_some());
    assert_eq!(
        merged[0].get_meta("Luciphor_site_scores"),
        l_out[0].get_meta("Luciphor_site_scores")
    );
    assert_eq!(
        merged[0].get_meta("Luciphor_global_flr"),
        l_out[0].get_meta("Luciphor_global_flr")
    );

    let flr = compute_decoy_flr(
        &[
            (LocalizationTool::Ascore, a_out.as_slice()),
            (LocalizationTool::Phosphors, p_out.as_slice()),
        ],
        Some(0.01),
        true,
    );
    let (tot_a, tgt_a, dec_a) = sites_at_flr(&flr[&LocalizationTool::Ascore].curve, 0.05);
    assert_eq!((tot_a, tgt_a, dec_a), (2, 2, 0));
}

/// Singly charged b ions of `seq_str` only, plus background noise.
fn b_ion_spectrum(seq_str: &str, charge: i32) -> Spectrum {
    let seq = PeptideSequence::parse(seq_str).unwrap();
    let ions = generate_theoretical_spectrum(
        &seq,
        &TheoSpecConfig {
            add_b_ions: true,
            add_y_ions: false,
            add_first_prefix_ion: true,
            add_losses: false,
            min_charge: 1,
            max_charge: 1,
        },
    )
    .unwrap();
    let mut spec = make_synthetic_spectrum(seq_str, charge);
    spec.peaks.retain(|p| p.intensity < 1_000.0);
    spec.peaks.extend(ions.into_iter().map(|ion| Peak {
        mz: ion.mz,
        intensity: 10_000.0,
    }));
    spec.peaks.sort_by(|a, b| a.mz.partial_cmp(&b.mz).unwrap());
    spec
}

const LABELLED_TRUE: &str = "[UNIMOD:2016]-TGIHSS[UNIMOD:21]QC[UNIMOD:4]K[UNIMOD:2016]R";
const LABELLED_WRONG: &str = "[UNIMOD:2016]-TGIHS[UNIMOD:21]SQC[UNIMOD:4]K[UNIMOD:2016]R";

#[test]
fn test_phosphors_uses_the_nterm_modification_mass() {
    let spec = b_ion_spectrum(LABELLED_TRUE, 2);
    let wrong_seq = PeptideSequence::parse(LABELLED_WRONG).unwrap();
    let res = compute_phosphors(&wrong_seq, &spec, &PhosphoRSConfig::default()).unwrap();
    assert_eq!(res.best_sequence.to_proforma_unimod(), LABELLED_TRUE);
}

#[test]
fn test_phosphors_keeps_the_terminal_modifications_it_scores_with() {
    // A terminal Phospho is no candidate site: it is scored as a terminal modification and stays
    // on the reported sequence, whose mass is that of the input.
    let input = "[UNIMOD:21]-TGIHSS[UNIMOD:21]QCKR";
    let spec = b_ion_spectrum(input, 2);
    let seq = PeptideSequence::parse(input).unwrap();
    let res = compute_phosphors(&seq, &spec, &PhosphoRSConfig::default()).unwrap();
    let mz = |s: &PeptideSequence| s.precursor_mz(2).unwrap();
    assert!(
        (mz(&res.best_sequence) - mz(&seq)).abs() < 1e-6,
        "{}",
        res.best_sequence.to_proforma_unimod()
    );
}

#[test]
fn test_ascore_uses_the_nterm_modification_mass() {
    let spec = b_ion_spectrum(LABELLED_TRUE, 2);
    let wrong_seq = PeptideSequence::parse(LABELLED_WRONG).unwrap();
    let res = AScore::new(AScoreConfig::default()).compute(&wrong_seq, &spec);
    assert!(res.scored, "{res:?}");
    assert_eq!(res.localized_sequence.to_proforma_unimod(), LABELLED_TRUE);
}
