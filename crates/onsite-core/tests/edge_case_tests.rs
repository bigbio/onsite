//! Adversarial & fuzz-style edge-case tests for `onsite-core`.
//!
//! Directly targets NaN/Inf driftsort panics, infinite loops, integer overflow / OOM aborts,
//! LucXor score-inversion & charge-0 hijacking, chemistry/notation corruption, merge collisions,
//! decoy-FLR edge cases, and multi-thread determinism.

use std::collections::BTreeMap;
use std::sync::mpsc;
use std::time::Duration;

use onsite_core::ascore::{run_ascore_batch, AScore, AScoreConfig};
use onsite_core::chemistry::{openms_to_unimod_notation, ModDb, PeptideSequence};
use onsite_core::decoy_flr::{compute_decoy_flr, format_curve_csv, LocalizationTool};
use onsite_core::lucxor::config::{FragmentMethod, LucXorConfig};
use onsite_core::lucxor::flr::FlrCalculator;
use onsite_core::lucxor::models::KdeTable;
use onsite_core::lucxor::run_lucxor_batch;
use onsite_core::lucxor::spectrum::LucXorSpectrum;
use onsite_core::merge::merge_algorithm_results;
use onsite_core::phosphors::{compute_phosphors, run_phosphors_batch, PhosphoRSConfig};
use onsite_core::psm::{parse_py_site_dict, MetaValue, PsmRecord};
use onsite_core::spectrum::{generate_theoretical_spectrum, Peak, Spectrum, TheoSpecConfig};
use onsite_core::stats::{binomial_p_ge, combinations_bounded, ln_gamma};

#[allow(clippy::too_many_arguments)]
fn make_psm(
    row: usize,
    pf: &str,
    charge: i32,
    score: f64,
    score_type: &str,
    higher_better: bool,
    pep: f64,
    spec_ref: &str,
    ref_file: &str,
) -> PsmRecord {
    let seq = PeptideSequence::parse(pf).unwrap();
    PsmRecord {
        row_index: row,
        sequence: seq.unmodified_string(),
        peptidoform: pf.to_string(),
        modifications: seq.to_idparquet_modifications(None),
        precursor_charge: charge,
        posterior_error_probability: pep,
        is_decoy: false,
        calculated_mz: seq.precursor_mz(charge.max(1)).unwrap_or(500.0),
        observed_mz: seq.precursor_mz(charge.max(1)).unwrap_or(500.0),
        reference_file_name: ref_file.to_string(),
        scan: (row + 1) as i32,
        rt: 100.0 + row as f64,
        spectrum_reference: spec_ref.to_string(),
        score,
        score_type: score_type.to_string(),
        higher_score_better: higher_better,
        hit_index: 0,
        search_rank: None,
        peptide_identification_index: row as i32,
        psm_metavalues: vec![MetaValue::string("percolator_q_value", "0.001")],
        spectrum_metavalues: Vec::new(),
        run_identifier: ref_file.to_string(),
        additional_scores: Vec::new(),
        protein_accessions: Vec::new(),
    }
}

fn make_spectrum_with_peaks(
    peaks: Vec<Peak>,
    charge: Option<i32>,
    prec_mz: Option<f64>,
) -> Spectrum {
    Spectrum {
        native_id: "scan=1".to_string(),
        scan: Some(1),
        ms_level: 2,
        rt: 100.0,
        precursor_mz: prec_mz,
        precursor_charge: charge,
        peaks,
    }
}

#[test]
fn test_nan_and_inf_peaks_do_not_panic_or_hang() {
    let seq = PeptideSequence::parse("AS[UNIMOD:21]PEPTIDESK").unwrap();
    // 30 peaks so driftsort runs full comparison checks (beyond insertion-sort threshold)
    let mut peaks: Vec<Peak> = (0..30)
        .map(|i| Peak {
            mz: 150.0 + i as f64 * 25.0,
            intensity: 100.0 + i as f64,
        })
        .collect();
    peaks.push(Peak {
        mz: f64::NAN,
        intensity: 500.0,
    });
    peaks.push(Peak {
        mz: 400.0,
        intensity: f64::NAN,
    });
    peaks.push(Peak {
        mz: f64::INFINITY,
        intensity: 1000.0,
    });
    peaks.push(Peak {
        mz: 500.0,
        intensity: f64::INFINITY,
    });
    peaks.push(Peak {
        mz: 1e18,
        intensity: 50.0,
    });
    peaks.push(Peak {
        mz: -10.0,
        intensity: 50.0,
    });

    let spec = make_spectrum_with_peaks(peaks, Some(2), Some(600.0));

    // AScore must not panic with driftsort or OOM capacity overflow
    let a_scorer = AScore::new(AScoreConfig::default());
    let a_res = a_scorer.compute(&seq, &spec);
    assert!(a_res.best_ascore.is_finite());

    // PhosphoRS must finish within 2 seconds (no infinite loop on Inf/1e18 m/z)
    let (tx, rx) = mpsc::channel();
    let seq_clone = seq.clone();
    let spec_clone = spec.clone();
    std::thread::spawn(move || {
        let res = compute_phosphors(&seq_clone, &spec_clone, &PhosphoRSConfig::default());
        let _ = tx.send(res.is_some());
    });
    let finished = rx
        .recv_timeout(Duration::from_secs(2))
        .expect("compute_phosphors hung on Inf / 1e18 m/z peaks!");
    let _ = finished;

    // LucXorSpectrum must not panic on Inf/NaN or extreme dynamic range underflow
    let lspec = LucXorSpectrum::from_spectrum(&spec);
    for &ni in &lspec.norm_intensity {
        assert!(ni.is_finite(), "non-finite norm_intensity: {ni}");
    }
}

#[test]
fn test_extreme_dynamic_range_lucxor_spectrum_no_neg_inf() {
    let spec = make_spectrum_with_peaks(
        vec![
            Peak {
                mz: 200.0,
                intensity: 1e-300,
            },
            Peak {
                mz: 300.0,
                intensity: 1e20,
            },
            Peak {
                mz: 400.0,
                intensity: 1e10,
            },
        ],
        Some(2),
        Some(500.0),
    );
    let lspec = LucXorSpectrum::from_spectrum(&spec);
    assert_eq!(lspec.len(), 3);
    for &ni in &lspec.norm_intensity {
        assert!(ni.is_finite(), "expected finite log intensity, got {ni}");
    }
}

#[test]
fn test_extreme_and_negative_charges_do_not_panic_or_oom() {
    let seq = PeptideSequence::parse("AS[UNIMOD:21]PEPTIDESK").unwrap();
    let spec_min = make_spectrum_with_peaks(
        vec![
            Peak {
                mz: 200.0,
                intensity: 100.0,
            },
            Peak {
                mz: 400.0,
                intensity: 200.0,
            },
        ],
        Some(i32::MIN),
        Some(500.0),
    );
    let _ = compute_phosphors(&seq, &spec_min, &PhosphoRSConfig::default());

    let spec_huge = make_spectrum_with_peaks(
        vec![
            Peak {
                mz: 200.0,
                intensity: 100.0,
            },
            Peak {
                mz: 400.0,
                intensity: 200.0,
            },
        ],
        Some(1_000_000),
        Some(500.0),
    );
    let _ = compute_phosphors(&seq, &spec_huge, &PhosphoRSConfig::default());

    // generate_theoretical_spectrum must not overflow or OOM on huge max_charge
    let ions = generate_theoretical_spectrum(
        &seq,
        &TheoSpecConfig {
            min_charge: 1,
            max_charge: i32::MAX,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!ions.is_empty());
}

#[test]
fn test_combinations_bounded_zero_limit_no_oom_panic() {
    let items: Vec<usize> = (0..70).collect();
    // Must return None instead of panicking with capacity overflow!
    assert!(combinations_bounded(&items, 35, 0).is_none());
}

#[test]
fn test_stats_nan_and_negative_gamma() {
    assert!(ln_gamma(-0.5).is_finite());
    assert!(binomial_p_ge(1, 5, f64::NAN).is_finite());
}

#[test]
fn test_ascore_rejects_invalid_tolerance() {
    let seq = PeptideSequence::parse("AS[UNIMOD:21]PEPTIDESK").unwrap();
    let spec = make_spectrum_with_peaks(
        vec![Peak {
            mz: 300.0,
            intensity: 100.0,
        }],
        Some(2),
        Some(500.0),
    );
    for bad_tol in [0.0, -0.05, f64::NAN, f64::INFINITY] {
        let res = AScore::new(AScoreConfig {
            fragment_mass_tolerance: bad_tol,
            ..Default::default()
        })
        .compute(&seq, &spec);
        assert!(!res.scored, "expected unscored for bad tol {bad_tol}");
    }
}

#[test]
fn test_phosphors_ppm_zero_precursor_mz_and_cterm_preservation() {
    let true_pf = "ASPEPTIDES[UNIMOD:21]K-[UNIMOD:2]";
    let wrong_pf = "AS[UNIMOD:21]PEPTIDESK-[UNIMOD:2]";
    let seq_true = PeptideSequence::parse(true_pf).unwrap();
    let seq_wrong = PeptideSequence::parse(wrong_pf).unwrap();
    let ions = generate_theoretical_spectrum(&seq_true, &TheoSpecConfig::default()).unwrap();
    let peaks: Vec<Peak> = ions
        .iter()
        .map(|i| Peak {
            mz: i.mz,
            intensity: 1000.0,
        })
        .collect();
    // precursor_mz = Some(0.0) in ppm mode should fall back to mean peak m/z, not destroy localization!
    let spec = make_spectrum_with_peaks(peaks, Some(2), Some(0.0));
    let res = compute_phosphors(
        &seq_wrong,
        &spec,
        &PhosphoRSConfig {
            fragment_tolerance: 20.0,
            fragment_method_ppm: true,
            ..Default::default()
        },
    )
    .expect("should score in ppm mode even with precursor_mz=Some(0.0)");
    assert_eq!(
        res.best_sequence
            .cterm_mods
            .first()
            .map(|m| m.canonical_name()),
        Some("Amidated")
    );
    assert!(res.best_big_p.is_finite());
}

#[test]
fn test_chemistry_unknown_unimod_and_nested_nterm_parens() {
    let db = ModDb::global();
    // Unknown UNIMOD must NOT silently parse as +2200.0 Da!
    assert!(db.diff_mono_mass("2200", None).is_none());
    assert!(db.diff_mono_mass("NaN", None).is_none());
    assert!(db.diff_mono_mass("inf", None).is_none());
    assert!(db.diff_mono_mass("+79.9663", None).is_some());

    let seq = PeptideSequence::parse("ESKS[UNIMOD:2200]K").unwrap();
    assert!(seq.precursor_mz(2).is_err());

    // N-terminal mod with nested parentheses
    assert_eq!(
        openms_to_unimod_notation("(Propionyl:13C(3))ESKS(Phospho)K"),
        "[UNIMOD:59]-ESKS[UNIMOD:21]K"
    );
    assert_eq!(
        openms_to_unimod_notation(".(Propionyl:13C(3))ESKS(Phospho)K"),
        "[UNIMOD:59]-ESKS[UNIMOD:21]K"
    );
    // Synthetic PhosphoDecoy lookup consistency via UNIMOD:99913 vs name
    assert_eq!(
        db.neutral_losses("PhosphoDecoy", Some('K')).len(),
        db.neutral_losses("UNIMOD:99913", Some('K')).len()
    );
}

#[test]
fn test_kde_table_edge_cases_and_flr_guards() {
    // ntick == 1 with NaN must not underflow panic
    if let Some(kde) = KdeTable::fit(&[1.0, 2.0], 1.0, 0.5, 1) {
        let v = kde.log_density(f64::NAN);
        assert!(!v.is_nan());
    }

    // FlrCalculator with non-finite and non-positive scores must not panic or return NaN
    let mut flr = FlrCalculator::new(-1.0);
    flr.add_psm(f64::NAN, false);
    flr.add_psm(f64::INFINITY, true);
    for _ in 0..10 {
        flr.add_psm(-0.5, false);
        flr.add_psm(-0.2, true);
    }
    flr.fit();
    let (gflr, lflr) = flr.find_closest_flr(0.0);
    assert!(gflr.is_finite() && lflr.is_finite());
}

#[test]
fn test_lucxor_qvalue_inversion_and_charge0_isolation() {
    // Build 60 high-confidence +2 PSMs with q-value = 0.001 (PEP = NaN, higher_score_better = false)
    // and 55 charge-0 PSMs. Must train on the good +2 PSMs (not reject them!) and NOT let charge=0
    // hijack the +2 model.
    let pf = "ASPEPTIDES[UNIMOD:21]K";
    let seq = PeptideSequence::parse(pf).unwrap();
    let ions = generate_theoretical_spectrum(&seq, &TheoSpecConfig::default()).unwrap();
    let base_peaks: Vec<Peak> = ions
        .iter()
        .enumerate()
        .map(|(i, ion)| Peak {
            mz: ion.mz + ((i % 3) as f64 - 1.0) * 0.002,
            intensity: 500.0 + (i as f64) * 50.0,
        })
        .collect();

    let mut psms = Vec::new();
    for i in 0..60 {
        psms.push(make_psm(
            i,
            pf,
            2,
            0.001,
            "q-value",
            false,
            f64::NAN,
            &format!("scan={}", i + 1),
            "run1.mzML",
        ));
    }
    // Add 55 charge=0 PSMs that would hijack key 0 if bug exists
    for i in 60..115 {
        psms.push(make_psm(
            i,
            pf,
            0,
            0.001,
            "q-value",
            false,
            f64::NAN,
            &format!("scan={}", i + 1),
            "run1.mzML",
        ));
    }
    let spec = make_spectrum_with_peaks(base_peaks, Some(2), seq.precursor_mz(2).ok());
    let cfg = LucXorConfig {
        fragment_method: FragmentMethod::Hcd,
        fragment_mass_tolerance: 0.05,
        min_num_psms_model: 50,
        ..Default::default()
    };
    let (out, stats) = run_lucxor_batch(&psms, |_| Some(&spec), &cfg)
        .expect("LucXor should train on q-value=0.001 PSMs without inverting threshold");
    assert_eq!(out.len(), 115);
    assert!(stats.training_psms >= 60);
    // +2 PSMs must receive positive pep scores (not zeroed by charge=0 hijack or bw=0!)
    let score0: f64 = out[0]
        .get_meta("Luciphor_pep_score")
        .unwrap()
        .parse()
        .unwrap();
    assert!(
        score0 > 0.0,
        "expected positive HCD pep score, got {score0}"
    );
}

#[test]
fn test_merge_duplicate_spectrum_ref_across_runs_and_empty_spec_ref() {
    // Two runs both have spectrum_reference = "scan=42", hit_index = 0
    let p1 = make_psm(
        0,
        "AS[UNIMOD:21]PEPTIDESK",
        2,
        0.01,
        "PEP",
        false,
        0.01,
        "scan=42",
        "run1.mzML",
    );
    let p2 = make_psm(
        1,
        "GT[UNIMOD:21]ELVPK",
        2,
        0.01,
        "PEP",
        false,
        0.01,
        "scan=42",
        "run2.mzML",
    );
    let p3 = make_psm(
        2,
        "ESKS[UNIMOD:21]SPR",
        2,
        0.01,
        "PEP",
        false,
        0.01,
        "",
        "run3.mzML",
    );

    let mut a_psms = vec![p1.clone(), p2.clone(), p3.clone()];
    let mut p_psms = vec![p1.clone(), p2.clone(), p3.clone()];
    let mut l_psms = vec![p1.clone(), p2.clone(), p3.clone()];
    for (i, r) in a_psms.iter_mut().enumerate() {
        r.score = 10.0 + i as f64;
        r.psm_metavalues
            .push(MetaValue::double("AScore_1", 20.0 + i as f64));
        r.psm_metavalues
            .push(MetaValue::string("AScore_site_scores", "{2: 20.0}"));
    }
    for r in p_psms.iter_mut() {
        r.score = 0.01;
        r.psm_metavalues
            .push(MetaValue::string("PhosphoRS_site_probs", "{2: 99.0}"));
    }
    for r in l_psms.iter_mut() {
        r.score = 5.0;
        r.psm_metavalues
            .push(MetaValue::double("Luciphor_pep_score", 50.0));
        r.psm_metavalues
            .push(MetaValue::double("Luciphor_global_flr", 0.01));
        r.psm_metavalues
            .push(MetaValue::double("Luciphor_local_flr", 0.02));
        r.psm_metavalues
            .push(MetaValue::string("Luciphor_site_scores", "{2: 5.0}"));
    }

    let (merged, stats) = merge_algorithm_results(&[p1, p2, p3], &a_psms, &p_psms, &l_psms);
    assert_eq!(
        stats.seq_mismatch, 0,
        "multi-run duplicate scan=42 must not collide!"
    );
    assert_eq!(
        stats.merged, 3,
        "empty spectrum_reference must still merge cleanly!"
    );
    for m in &merged {
        assert!(m.score.is_finite(), "merged score must be finite");
        let ls = m
            .psm_metavalues
            .iter()
            .find(|mv| mv.name == "Luciphor_site_scores")
            .unwrap();
        assert_eq!(
            ls.value_type, "string",
            "Luciphor_site_scores must be string, not double!"
        );
        let a1 = m
            .psm_metavalues
            .iter()
            .find(|mv| mv.name == "AScore_1")
            .unwrap();
        assert_eq!(
            a1.value_type, "double",
            "AScore_1 must preserve double type!"
        );
    }
}

#[test]
fn test_decoy_flr_nan_site_scores_and_parse_py_site_dict() {
    assert!(parse_py_site_dict("{3: nan}").is_none());
    assert!(parse_py_site_dict("{3: inf}").is_none());
    let parsed = parse_py_site_dict("{3: 12.5, }").expect("trailing comma should parse");
    assert_eq!(parsed.get(&3), Some(&12.5));

    // Build 25 PSMs including one corrupt NaN dict string -> must not panic in driftsort
    let mut psms = Vec::new();
    for i in 0..25 {
        let mut p = make_psm(
            i,
            "AS[UNIMOD:21]PEPTIDEAK",
            2,
            0.001,
            "PEP",
            false,
            0.001,
            &format!("scan={}", i + 1),
            "r1",
        );
        let val = if i == 5 {
            "{2: nan}".to_string()
        } else {
            format!("{{2: {}}}", 5.0 + i as f64)
        };
        p.psm_metavalues
            .push(MetaValue::string("AScore_site_scores", val));
        psms.push(p);
    }
    let res = compute_decoy_flr(
        &[(LocalizationTool::Ascore, psms.as_slice())],
        Some(0.01),
        false,
    );
    let csv = format_curve_csv(&res[&LocalizationTool::Ascore]);
    assert!(csv.starts_with("rank,score,cum_target,cum_decoy,flr_raw,qval\n"));
}

#[test]
fn test_ascore_multithread_determinism() {
    let seq = PeptideSequence::parse("ESKS[UNIMOD:21]SPRPTAEK").unwrap();
    let ions = generate_theoretical_spectrum(&seq, &TheoSpecConfig::default()).unwrap();
    let spec = make_spectrum_with_peaks(
        ions.iter()
            .map(|i| Peak {
                mz: i.mz,
                intensity: 500.0,
            })
            .collect(),
        Some(2),
        seq.precursor_mz(2).ok(),
    );
    let psms: Vec<PsmRecord> = (0..100)
        .map(|i| {
            make_psm(
                i,
                "ES[UNIMOD:21]KSSPRPTAEK",
                2,
                0.01,
                "PEP",
                false,
                0.01,
                &format!("scan={}", i + 1),
                "r1",
            )
        })
        .collect();

    let cfg = AScoreConfig::default();
    let pool1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let pool4 = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let (out1, _) = pool1.install(|| run_ascore_batch(&psms, |_| Some(&spec), &cfg));
    let (out2, _) = pool4.install(|| run_ascore_batch(&psms, |_| Some(&spec), &cfg));
    assert_eq!(out1.len(), psms.len());
    assert_eq!(out2.len(), psms.len());
    for (a, b) in out1.iter().zip(out2.iter()) {
        assert_eq!(a.peptidoform, b.peptidoform);
        assert_eq!(a.score.to_bits(), b.score.to_bits());
        assert_eq!(a.psm_metavalues, b.psm_metavalues);
    }
    let _ = BTreeMap::<usize, f64>::new();
}

#[test]
fn test_mass_delta_mod_resolution_and_scoring() {
    let pf_unimod = "[UNIMOD:1]-ESKS[UNIMOD:21]SPRPTAEK";
    let pf_delta = "[+42.010565]-ESKS[+79.966331]SPRPTAEK";
    let pf_short = "ESKS[+79.97]SPRPTAEK";

    let s_u = PeptideSequence::parse(pf_unimod).unwrap();
    let s_d = PeptideSequence::parse(pf_delta).unwrap();
    let s_s = PeptideSequence::parse(pf_short).unwrap();
    assert_eq!(s_u.to_openms_string(), s_d.to_openms_string());
    assert_eq!(s_d.count_mod("Phospho"), 1);
    assert_eq!(s_s.count_mod("Phospho"), 1);
    assert!(s_d.validate_modifications().is_ok());

    let ions = generate_theoretical_spectrum(&s_u, &TheoSpecConfig::default()).unwrap();
    let spec = make_spectrum_with_peaks(
        ions.iter()
            .map(|i| Peak {
                mz: i.mz,
                intensity: 1000.0,
            })
            .collect(),
        Some(2),
        s_u.precursor_mz(2).ok(),
    );
    let psm_delta = make_psm(
        0,
        "[+42.010565]-ES[+79.966331]KSSPRPTAEK",
        2,
        0.001,
        "PEP",
        false,
        0.001,
        "scan=1",
        "r1.mzML",
    );
    let (a_out, a_stats) = run_ascore_batch(
        std::slice::from_ref(&psm_delta),
        |_| Some(&spec),
        &AScoreConfig::default(),
    );
    assert_eq!(a_stats.phospho, 1);
    assert_eq!(a_stats.errors, 0);
    assert_eq!(a_out[0].peptidoform, pf_unimod);

    let (p_out, p_stats) =
        run_phosphors_batch(&[psm_delta], |_| Some(&spec), &PhosphoRSConfig::default());
    assert_eq!(p_stats.phospho, 1);
    assert_eq!(p_stats.errors, 0);
    assert_eq!(p_out[0].peptidoform, pf_unimod);
}

#[test]
fn test_phosphodecoy_neutral_losses_all_residues_and_charge3_ion_names() {
    let cfg = TheoSpecConfig {
        min_charge: 1,
        max_charge: 3,
        add_losses: true,
        ..Default::default()
    };
    let seq_a = PeptideSequence::parse("PEPA(PhosphoDecoy)TIDEK").unwrap();
    let seq_e = PeptideSequence::parse("PEPE(PhosphoDecoy)TIDEK").unwrap();
    let seq_k = PeptideSequence::parse("PEPK(PhosphoDecoy)TIDEK").unwrap();
    let ions_a = generate_theoretical_spectrum(&seq_a, &cfg).unwrap();
    let ions_e = generate_theoretical_spectrum(&seq_e, &cfg).unwrap();
    let ions_k = generate_theoretical_spectrum(&seq_k, &cfg).unwrap();

    let count_h3po4 = |ions: &[onsite_core::spectrum::TheoreticalIon]| {
        ions.iter().filter(|i| i.name.contains("-H3O4P1")).count()
    };
    assert!(count_h3po4(&ions_a) > 0);
    assert_eq!(count_h3po4(&ions_e), count_h3po4(&ions_a));
    assert_eq!(count_h3po4(&ions_k), count_h3po4(&ions_a));

    assert!(ions_a.iter().any(|i| i.name.ends_with("+++")));
    assert!(!ions_a.iter().any(|i| i.name.contains("+3")));
}

#[test]
fn test_unknown_modification_increments_errors() {
    let seq = PeptideSequence::parse("E[NotAMod]SKS[UNIMOD:21]SPRPTAEK").unwrap();
    assert!(seq.validate_modifications().is_err());

    let dummy_spec = make_spectrum_with_peaks(
        vec![Peak {
            mz: 200.0,
            intensity: 100.0,
        }],
        Some(2),
        Some(500.0),
    );
    let psm_bad1 = make_psm(
        0,
        "E[NotAMod]SKS[UNIMOD:21]SPRPTAEK",
        2,
        0.001,
        "PEP",
        false,
        0.001,
        "scan=1",
        "r1.mzML",
    );
    let psm_bad2 = make_psm(
        1,
        "ES[UNIMOD:999999]KS[UNIMOD:21]K",
        2,
        0.001,
        "PEP",
        false,
        0.001,
        "scan=2",
        "r1.mzML",
    );

    let (_, a_stats) = run_ascore_batch(
        &[psm_bad1.clone(), psm_bad2.clone()],
        |_| Some(&dummy_spec),
        &AScoreConfig::default(),
    );
    assert_eq!(a_stats.errors, 2);

    let (_, p_stats) = run_phosphors_batch(
        &[psm_bad1, psm_bad2],
        |_| Some(&dummy_spec),
        &PhosphoRSConfig::default(),
    );
    assert_eq!(p_stats.errors, 2);
}

#[test]
fn test_unlimited_default_permutations_and_long_lucxor_scoring() {
    assert_eq!(PhosphoRSConfig::default().max_permutations, 0);
    assert_eq!(LucXorConfig::default().max_num_perm, 0);

    // 18 Ser residues with 6 Phospho = C(18, 6) = 18,564 isoforms (> old 16,384 cap).
    let pf_many =
        "S[UNIMOD:21]S[UNIMOD:21]S[UNIMOD:21]S[UNIMOD:21]S[UNIMOD:21]S[UNIMOD:21]SSSSSSSSSSSSK";
    let seq_many = PeptideSequence::parse(pf_many).unwrap();
    let ions_many = generate_theoretical_spectrum(&seq_many, &TheoSpecConfig::default()).unwrap();
    let spec_many = make_spectrum_with_peaks(
        ions_many
            .iter()
            .take(8)
            .map(|i| Peak {
                mz: i.mz,
                intensity: 1000.0,
            })
            .collect(),
        Some(2),
        seq_many.precursor_mz(2).ok(),
    );
    let psm_many = make_psm(
        0, pf_many, 2, 0.001, "PEP", false, 0.001, "scan=1", "r1.mzML",
    );
    let (p_out, p_stats) = run_phosphors_batch(
        &[psm_many],
        |_| Some(&spec_many),
        &PhosphoRSConfig::default(),
    );
    assert_eq!(p_stats.phospho, 1);
    assert_ne!(p_out[0].get_meta("PhosphoRS_pep_score"), Some("-1.0"));

    // Peptide > 40 aa must still be scored by LucXor (matching Python).
    let long_pf = "AS[UNIMOD:21]TGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGK";
    assert!(PeptideSequence::parse(long_pf).unwrap().len() > 40);
    let short_pf = "ASPEPTIDES[UNIMOD:21]K";
    let seq_short = PeptideSequence::parse(short_pf).unwrap();
    let ions_short = generate_theoretical_spectrum(&seq_short, &TheoSpecConfig::default()).unwrap();
    let spec_short = make_spectrum_with_peaks(
        ions_short
            .iter()
            .map(|i| Peak {
                mz: i.mz,
                intensity: 1000.0,
            })
            .collect(),
        Some(2),
        seq_short.precursor_mz(2).ok(),
    );
    let mut psms: Vec<PsmRecord> = (0..12)
        .map(|i| {
            make_psm(
                i,
                short_pf,
                2,
                0.001,
                "PEP",
                false,
                0.001,
                &format!("scan={}", i + 1),
                "r1.mzML",
            )
        })
        .collect();
    psms.push(make_psm(
        12, long_pf, 2, 0.001, "PEP", false, 0.001, "scan=99", "r1.mzML",
    ));
    let lcfg = LucXorConfig {
        min_num_psms_model: 10,
        modeling_score_threshold: Some(0.5),
        max_peptide_length: 40,
        ..Default::default()
    };
    let (l_out, _) = run_lucxor_batch(&psms, |_| Some(&spec_short), &lcfg).unwrap();
    assert!(
        l_out[12].get_meta("Luciphor_pep_score").is_some(),
        "LucXor must score >40 aa peptides like Python"
    );

    // merge_algorithm_results must not leak untouched search-engine score into algorithm score metas.
    let base = make_psm(
        0,
        short_pf,
        2,
        0.005,
        "Posterior Error Probability",
        false,
        0.005,
        "scan=1",
        "r1.mzML",
    );
    let base_slice = std::slice::from_ref(&base);
    let (merged, _) = merge_algorithm_results(base_slice, base_slice, base_slice, base_slice);
    assert_eq!(
        merged[0]
            .get_meta("AScore_best_score")
            .and_then(|v| v.parse::<f64>().ok()),
        Some(-1.0)
    );
    assert_eq!(
        merged[0]
            .get_meta("PhosphoRS_score")
            .and_then(|v| v.parse::<f64>().ok()),
        Some(-1.0)
    );
    assert_eq!(
        merged[0]
            .get_meta("Luciphor_delta_score")
            .and_then(|v| v.parse::<f64>().ok()),
        Some(0.0)
    );
}

#[test]
fn test_decoy_flr_preserves_acquisition_identity_and_rejects_ambiguous_matches() {
    let make_scored = |idx: usize, run: &str, file: &str, scan: &str, decoy: bool, tool: &str| {
        let mut p = make_psm(
            idx,
            "S[UNIMOD:21]TAK",
            2,
            0.001,
            "PEP",
            decoy,
            0.001,
            scan,
            file,
        );
        p.run_identifier = run.to_string();
        p.peptide_identification_index = idx as i32;
        p.psm_metavalues
            .push(MetaValue::double("percolator_q_value", 0.001));
        p.psm_metavalues.push(MetaValue::string(tool, "{1: 25.0}"));
        p
    };

    // Blank excluded decoy or blank record at another scan must NOT cause R1/F1 and R2/F2 to match!
    let mut a_r1 = make_scored(0, "R1", "F1.mzML", "scan=1", false, "AScore_site_scores");
    a_r1.peptide_identification_index = 0;
    let a_decoy_blank = make_scored(99, "", "", "scan=99", true, "AScore_site_scores");
    let a_shared_blank = make_scored(2, "", "", "scan=2", false, "AScore_site_scores");

    let mut p_r2 = make_scored(0, "R2", "F2.mzML", "scan=1", false, "PhosphoRS_site_probs");
    p_r2.peptide_identification_index = 0;
    let p_shared_blank = make_scored(2, "", "", "scan=2", false, "PhosphoRS_site_probs");

    let res = compute_decoy_flr(
        &[
            (
                LocalizationTool::Ascore,
                &[a_r1.clone(), a_decoy_blank, a_shared_blank],
            ),
            (LocalizationTool::Phosphors, &[p_r2.clone(), p_shared_blank]),
        ],
        Some(0.01),
        false,
    );
    assert_eq!(res[&LocalizationTool::Ascore].n_in_intersection, 1);
    assert_eq!(res[&LocalizationTool::Phosphors].n_in_intersection, 1);

    // Ambiguous match: Tool A has both R1/F1 and R2/F2 on scan=1 while Tool B has blank identity -> rejected!
    let mut a_r2 = make_scored(0, "R2", "F2.mzML", "scan=1", false, "AScore_site_scores");
    a_r2.peptide_identification_index = 0;
    let mut p_blank_ambig = make_scored(0, "", "", "scan=1", false, "PhosphoRS_site_probs");
    p_blank_ambig.peptide_identification_index = 0;
    let ambig = compute_decoy_flr(
        &[
            (LocalizationTool::Ascore, &[a_r1, a_r2]),
            (LocalizationTool::Phosphors, &[p_blank_ambig]),
        ],
        Some(0.01),
        false,
    );
    assert_eq!(ambig[&LocalizationTool::Ascore].n_in_intersection, 0);
    assert_eq!(ambig[&LocalizationTool::Phosphors].n_in_intersection, 0);
}
