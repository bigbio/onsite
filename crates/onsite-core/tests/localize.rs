use onsite_core::chemistry::{PeptideSequence, PROTON_MASS, WATER_MASS};
use onsite_core::localize::{
    localize, run_localize_batch, site_candidates, LocalizeConfig, DIAGNOSTIC_SCORE,
    SITE_DELTA_SCORE,
};
use onsite_core::phosphors::{compute_phosphors, PhosphoRSConfig};
use onsite_core::psm::PsmRecord;
use onsite_core::ptm::{PtmRule, PtmTable};
use onsite_core::spectrum::{generate_theoretical_spectrum, Peak, Spectrum, TheoSpecConfig};

fn rule(unimod: u32) -> &'static PtmRule {
    PtmTable::embedded().unwrap().get(unimod).unwrap()
}

/// b/y ladder (1+ and 2+) of `truth`, plus fixed noise peaks that match no fragment.
fn ladder_spectrum(truth: &str, charge: i32, extra: &[f64]) -> Spectrum {
    let seq = PeptideSequence::parse(truth).unwrap();
    let cfg = TheoSpecConfig {
        max_charge: 2,
        ..Default::default()
    };
    let ions = generate_theoretical_spectrum(&seq, &cfg).unwrap();
    let mut peaks: Vec<Peak> = ions
        .iter()
        .enumerate()
        .map(|(i, ion)| Peak {
            mz: ion.mz,
            intensity: 100.0 + (i % 7) as f64 * 10.0,
        })
        .collect();
    for (i, &mz) in [133.3, 287.7, 411.9, 523.1, 618.6, 777.7, 901.3]
        .iter()
        .chain(extra.iter())
        .enumerate()
    {
        peaks.push(Peak {
            mz,
            intensity: 15.0 + i as f64,
        });
    }
    peaks.sort_by(|a, b| a.mz.total_cmp(&b.mz));
    Spectrum {
        native_id: "scan=1".to_string(),
        scan: Some(1),
        ms_level: 2,
        rt: 0.0,
        precursor_mz: Some(seq.precursor_mz(charge).unwrap()),
        precursor_charge: Some(charge),
        peaks,
    }
}

#[test]
fn acetyl_k_b_ion_uses_the_unimod_mass() {
    let r = rule(1);
    let seq = PeptideSequence::parse("AK[UNIMOD:1]R").unwrap();
    let ions = generate_theoretical_spectrum(&seq, &TheoSpecConfig::default()).unwrap();
    let b2 = ions.iter().find(|i| i.name == "b2+").unwrap();
    let expected = 71.0371141595 + 128.0949633828 + r.mass() + PROTON_MASS;
    assert!((b2.mz - expected).abs() < 1e-9, "{} vs {expected}", b2.mz);
    let y1 = ions.iter().find(|i| i.name == "y1+").unwrap();
    assert!((y1.mz - (156.1011113828 + WATER_MASS + PROTON_MASS)).abs() < 1e-9);
}

#[test]
fn the_true_acetyl_site_wins_on_its_own_fragment_ladder() {
    let spec = ladder_spectrum("AGK[UNIMOD:1]PEPTIDEKR", 2, &[]);
    let wrong_label = PeptideSequence::parse("AGKPEPTIDEK[UNIMOD:1]R").unwrap();
    let res = localize(&wrong_label, &spec, rule(1), &LocalizeConfig::default()).unwrap();
    assert!(res.ambiguous);
    assert_eq!(res.sites, vec![2, 10]);
    assert_eq!(res.best_sites, vec![2]);
    assert!(res.probabilities[0] > 0.9, "{:?}", res.probabilities);
    assert!((res.probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-9);

    let cands = site_candidates(&wrong_label, rule(1), &res, 1, false);
    assert_eq!(cands.len(), 2);
    assert_eq!(cands[0].position, 3);
    assert!(!cands[0].assigned, "assigned follows the input peptidoform");
    assert!(cands[1].assigned);
    assert_eq!(cands[0].alternative_group, Some(1));
    assert_eq!(cands[0].accession.as_deref(), Some("UNIMOD:1"));
    assert!(cands[0]
        .scores
        .iter()
        .any(|s| s.score_name == SITE_DELTA_SCORE));
    assert!(cands[0]
        .scores
        .iter()
        .any(|s| s.score_name == DIAGNOSTIC_SCORE));
}

#[test]
fn succinyl_and_lactyl_lysine_are_localized_from_the_ladder() {
    for unimod in [64, 2114] {
        let tag = format!("UNIMOD:{unimod}");
        let spec = ladder_spectrum(&format!("AGK[{tag}]PEPTIDEKR"), 2, &[]);
        let wrong_label = PeptideSequence::parse(&format!("AGKPEPTIDEK[{tag}]R")).unwrap();
        let res = localize(
            &wrong_label,
            &spec,
            rule(unimod),
            &LocalizeConfig::default(),
        )
        .unwrap();
        assert!(res.ambiguous, "{tag}");
        assert_eq!(res.sites, vec![2, 10], "{tag}");
        assert_eq!(res.best_sites, vec![2], "{tag}");
        assert!(res.probabilities[0] > 0.9, "{tag}: {:?}", res.probabilities);
    }
}

#[test]
fn monomethyl_on_k_or_r_is_localized_from_the_ladder() {
    let spec = ladder_spectrum("LPEK[UNIMOD:34]AGTDR", 2, &[]);
    let label = PeptideSequence::parse("LPEKAGTDR[UNIMOD:34]").unwrap();
    let res = localize(&label, &spec, rule(34), &LocalizeConfig::default()).unwrap();
    assert_eq!(res.sites, vec![3, 8]);
    assert_eq!(res.best_sites, vec![3]);
    assert!(res.probabilities[0] > 0.9, "{:?}", res.probabilities);
}

#[test]
fn a_ladder_without_site_determining_ions_splits_the_probability() {
    let seq = PeptideSequence::parse("GK[UNIMOD:121]KR").unwrap();
    let base = ladder_spectrum("GK[UNIMOD:121]KR", 2, &[]);
    let other = ladder_spectrum("GKK[UNIMOD:121]R", 2, &[]);
    let mut peaks: Vec<Peak> = base
        .peaks
        .iter()
        .filter(|p| other.peaks.iter().any(|q| (q.mz - p.mz).abs() < 1e-6))
        .copied()
        .collect();
    peaks.sort_by(|a, b| a.mz.total_cmp(&b.mz));
    let spec = Spectrum { peaks, ..base };
    let res = localize(&seq, &spec, rule(121), &LocalizeConfig::default()).unwrap();
    assert!(
        (res.probabilities[0] - 0.5).abs() < 1e-9,
        "{:?}",
        res.probabilities
    );
}

#[test]
fn a_single_candidate_is_unambiguous_with_probability_one() {
    let spec = ladder_spectrum("PEPK[UNIMOD:1]TIDER", 2, &[]);
    let seq = PeptideSequence::parse("PEPK[UNIMOD:1]TIDER").unwrap();
    let res = localize(&seq, &spec, rule(1), &LocalizeConfig::default()).unwrap();
    assert!(!res.ambiguous);
    assert_eq!(res.probabilities, vec![1.0]);
}

#[test]
fn two_events_are_ungrouped_and_sum_to_two() {
    let spec = ladder_spectrum("GK[UNIMOD:1]LK[UNIMOD:1]PEKR", 2, &[]);
    let seq = PeptideSequence::parse("GK[UNIMOD:1]LK[UNIMOD:1]PEKR").unwrap();
    let res = localize(&seq, &spec, rule(1), &LocalizeConfig::default()).unwrap();
    assert_eq!(res.num_mods, 2);
    assert!((res.probabilities.iter().sum::<f64>() - 2.0).abs() < 1e-9);
    let cands = site_candidates(&seq, rule(1), &res, 1, false);
    assert!(cands.iter().all(|c| c.alternative_group.is_none()));
    assert_eq!(cands.iter().filter(|c| c.assigned).count(), 2);
}

#[test]
fn decoy_residues_join_only_when_requested_and_never_carry_an_accession() {
    let spec = ladder_spectrum("AGK[UNIMOD:1]PEPTIDEKR", 2, &[]);
    let seq = PeptideSequence::parse("AGK[UNIMOD:1]PEPTIDEKR").unwrap();
    let cfg = LocalizeConfig {
        add_decoys: true,
        ..Default::default()
    };
    let res = localize(&seq, &spec, rule(1), &cfg).unwrap();
    assert_eq!(res.sites, vec![0, 2, 10]);
    assert_eq!(res.decoy, vec![true, false, false]);
    assert!(!res.best_is_decoy());
    let cands = site_candidates(&seq, rule(1), &res, 1, true);
    assert_eq!(cands[0].name, "AcetylDecoy");
    assert!(cands[0].accession.is_none());
    assert!(!cands[0].assigned);
    assert_eq!(site_candidates(&seq, rule(1), &res, 1, false).len(), 2);
}

#[test]
fn diagnostic_acetyl_lysine_ions_are_counted() {
    let r = rule(1);
    let spec = ladder_spectrum("AGK[UNIMOD:1]PEPTIDEKR", 2, &r.diagnostic_mz);
    let seq = PeptideSequence::parse("AGK[UNIMOD:1]PEPTIDEKR").unwrap();
    let res = localize(&seq, &spec, r, &LocalizeConfig::default()).unwrap();
    assert_eq!(res.diagnostic_ions, 2);
}

#[test]
fn phospho_rule_reproduces_phosphors_site_probabilities() {
    for (truth, label) in [
        ("PEPS[UNIMOD:21]TYLIDEKR", "PEPST[UNIMOD:21]YLIDEKR"),
        ("GS[UNIMOD:21]AMTPEYK", "GSAMT[UNIMOD:21]PEYK"),
        (
            "ELS[UNIMOD:21]GT[UNIMOD:21]SPEYR",
            "ELSGT[UNIMOD:21]S[UNIMOD:21]PEYR",
        ),
    ] {
        let spec = ladder_spectrum(truth, 3, &[]);
        let seq = PeptideSequence::parse(label).unwrap();
        let prs = compute_phosphors(&seq, &spec, &PhosphoRSConfig::default()).unwrap();
        let res = localize(&seq, &spec, rule(21), &LocalizeConfig::default()).unwrap();
        for (slot, site) in res.sites.iter().enumerate() {
            let p = prs.site_probs_0based.get(site).copied().unwrap_or(0.0) / 100.0;
            assert!(
                (p - res.probabilities[slot]).abs() < 1e-12,
                "{label} site {site}: phosphors {p} vs localize {}",
                res.probabilities[slot]
            );
        }
        let prs_best: Vec<usize> = (0..prs.best_sequence.len())
            .filter(|&i| {
                prs.best_sequence.residue_mods[i]
                    .iter()
                    .any(|m| m.is_phospho())
            })
            .collect();
        assert_eq!(res.best_sites, prs_best, "{label}");
    }
}

#[test]
fn batch_keeps_input_order_and_counts_missing_spectra() {
    let spec = ladder_spectrum("AGK[UNIMOD:1]PEPTIDEKR", 2, &[]);
    let mk = |pf: &str, scan: i32| PsmRecord {
        row_index: 0,
        sequence: String::new(),
        peptidoform: pf.to_string(),
        modifications: Vec::new(),
        precursor_charge: 2,
        posterior_error_probability: 0.0,
        is_decoy: false,
        calculated_mz: 0.0,
        observed_mz: 0.0,
        reference_file_name: String::new(),
        scan,
        rt: 0.0,
        spectrum_reference: String::new(),
        score: 0.0,
        score_type: String::new(),
        higher_score_better: true,
        hit_index: 0,
        search_rank: None,
        peptide_identification_index: 0,
        psm_metavalues: Vec::new(),
        spectrum_metavalues: Vec::new(),
        run_identifier: String::new(),
        additional_scores: Vec::new(),
        protein_accessions: Vec::new(),
    };
    let psms = vec![
        mk("AGKPEPTIDEK[UNIMOD:1]R", 1),
        mk("PEPTIDER", 1),
        mk("AGK[UNIMOD:1]PEPTIDEKR", 2),
    ];
    let rules = [rule(1), rule(21)];
    let (out, stats) = run_localize_batch(
        &psms,
        |p| (p.scan == 1).then_some(&spec),
        &rules,
        &LocalizeConfig::default(),
    );
    assert_eq!(out.len(), 3);
    assert_eq!(out[0].candidates.len(), 2);
    assert!(out[1].candidates.is_empty());
    assert!(out[2].candidates.is_empty());
    assert_eq!(stats.with_target, 2);
    assert_eq!(stats.missing_spectrum, 1);
    assert_eq!(stats.ambiguous, 1);
    assert_eq!(stats.relocated, 1);
}

#[test]
fn unlimited_isoforms_are_capped_and_counted() {
    let mut pf = String::new();
    for i in 0..32 {
        pf.push('K');
        if i % 4 == 0 {
            pf.push_str("[UNIMOD:1]");
        }
    }
    pf.push('R');
    let spec = ladder_spectrum(&pf, 3, &[]);
    let psm = PsmRecord {
        row_index: 0,
        sequence: String::new(),
        peptidoform: pf.clone(),
        modifications: Vec::new(),
        precursor_charge: 3,
        posterior_error_probability: 0.0,
        is_decoy: false,
        calculated_mz: 0.0,
        observed_mz: 0.0,
        reference_file_name: String::new(),
        scan: 1,
        rt: 0.0,
        spectrum_reference: String::new(),
        score: 0.0,
        score_type: String::new(),
        higher_score_better: true,
        hit_index: 0,
        search_rank: None,
        peptide_identification_index: 0,
        psm_metavalues: Vec::new(),
        spectrum_metavalues: Vec::new(),
        run_identifier: String::new(),
        additional_scores: Vec::new(),
        protein_accessions: Vec::new(),
    };
    let config = LocalizeConfig {
        max_permutations: 0,
        ..Default::default()
    };
    let (out, stats) = run_localize_batch(&[psm], |_| Some(&spec), &[rule(1)], &config);
    assert!(out[0].candidates.is_empty());
    assert_eq!(stats.unscored, 1);
    assert_eq!(stats.too_many_isoforms, 1);
}

const TMT_A: &str = "[UNIMOD:2016]-AGK[UNIMOD:1]PEPTIDEK[UNIMOD:2016]R";
const TMT_B: &str = "[UNIMOD:2016]-AGK[UNIMOD:2016]PEPTIDEK[UNIMOD:1]R";

#[test]
fn a_label_on_a_target_residue_makes_the_other_lysine_a_candidate() {
    let seq = PeptideSequence::parse(TMT_A).unwrap();
    for (truth, best) in [(TMT_A, 2usize), (TMT_B, 10usize)] {
        let spec = ladder_spectrum(truth, 2, &[]);
        let res = localize(&seq, &spec, rule(1), &LocalizeConfig::default()).unwrap();
        assert!(res.ambiguous, "{truth}");
        assert_eq!(res.sites, vec![2, 10], "{truth}");
        assert_eq!(res.num_mods, 1);
        assert_eq!(res.best_sites, vec![best], "{truth}");
        let p = res.probabilities[res.sites.iter().position(|&s| s == best).unwrap()];
        assert!(p > 0.9, "{truth}: {:?}", res.probabilities);
    }
}

#[test]
fn swap_candidates_keep_assigned_from_the_input_and_carry_scores() {
    let seq = PeptideSequence::parse(TMT_A).unwrap();
    let spec = ladder_spectrum(TMT_B, 2, &[]);
    let res = localize(&seq, &spec, rule(1), &LocalizeConfig::default()).unwrap();
    let cands = site_candidates(&seq, rule(1), &res, 1, false);
    assert_eq!(cands.len(), 2);
    assert_eq!(cands[0].position, 3);
    assert!(cands[0].assigned);
    assert_eq!(cands[1].position, 11);
    assert!(!cands[1].assigned, "assigned follows the input peptidoform");
    assert!(cands[1].probability.unwrap() > 0.9);
    assert!(cands[1]
        .scores
        .iter()
        .any(|s| s.score_name == SITE_DELTA_SCORE));
}

#[test]
fn glygly_on_a_labelled_lysine_swaps_like_acetyl() {
    let first = "[UNIMOD:2016]-AGK[UNIMOD:121]PEPTIDEK[UNIMOD:2016]R";
    let second = "[UNIMOD:2016]-AGK[UNIMOD:2016]PEPTIDEK[UNIMOD:121]R";
    let seq = PeptideSequence::parse(first).unwrap();
    for (truth, best) in [(first, 2usize), (second, 10usize)] {
        let spec = ladder_spectrum(truth, 2, &[]);
        let res = localize(&seq, &spec, rule(121), &LocalizeConfig::default()).unwrap();
        assert!(res.ambiguous, "{truth}");
        assert_eq!(res.sites, vec![2, 10], "{truth}");
        assert_eq!(res.best_sites, vec![best], "{truth}");
    }
}

#[test]
fn a_bare_lysine_is_not_a_candidate_in_swap_mode() {
    let pf = "AGK[UNIMOD:1]PEPKTIDEK[UNIMOD:2016]R";
    let seq = PeptideSequence::parse(pf).unwrap();
    let spec = ladder_spectrum(pf, 2, &[]);
    let res = localize(&seq, &spec, rule(1), &LocalizeConfig::default()).unwrap();
    assert_eq!(res.sites, vec![2, 11]);
}

#[test]
fn without_a_label_every_lysine_is_still_a_candidate() {
    let pf = "AGK[UNIMOD:1]PEPKTIDEKR";
    let seq = PeptideSequence::parse(pf).unwrap();
    let spec = ladder_spectrum(pf, 2, &[]);
    let res = localize(&seq, &spec, rule(1), &LocalizeConfig::default()).unwrap();
    assert_eq!(res.sites, vec![2, 6, 11]);
}

#[test]
fn labels_elsewhere_do_not_change_phospho_localization() {
    let input = "[UNIMOD:2016]-AGSPET[UNIMOD:21]LK[UNIMOD:2016]R";
    let truth = "[UNIMOD:2016]-AGS[UNIMOD:21]PETLK[UNIMOD:2016]R";
    let seq = PeptideSequence::parse(input).unwrap();
    let spec = ladder_spectrum(truth, 2, &[]);
    let res = localize(&seq, &spec, rule(21), &LocalizeConfig::default()).unwrap();
    assert_eq!(res.sites, vec![2, 5]);
    assert_eq!(res.best_sites, vec![2]);
    assert!(res.probabilities[0] > 0.9, "{:?}", res.probabilities);
}

#[test]
fn the_batch_counts_the_psms_scored_in_swap_mode() {
    let spec = ladder_spectrum(TMT_B, 2, &[]);
    let mk = |pf: &str| PsmRecord {
        row_index: 0,
        sequence: String::new(),
        peptidoform: pf.to_string(),
        modifications: Vec::new(),
        precursor_charge: 2,
        posterior_error_probability: 0.0,
        is_decoy: false,
        calculated_mz: 0.0,
        observed_mz: 0.0,
        reference_file_name: String::new(),
        scan: 1,
        rt: 0.0,
        spectrum_reference: String::new(),
        score: 0.0,
        score_type: String::new(),
        higher_score_better: true,
        hit_index: 0,
        search_rank: None,
        peptide_identification_index: 0,
        psm_metavalues: Vec::new(),
        spectrum_metavalues: Vec::new(),
        run_identifier: String::new(),
        additional_scores: Vec::new(),
        protein_accessions: Vec::new(),
    };
    let psms = vec![mk(TMT_A), mk("AGK[UNIMOD:1]PEPTIDEKR")];
    let (_, stats) = run_localize_batch(
        &psms,
        |_| Some(&spec),
        &[rule(1)],
        &LocalizeConfig::default(),
    );
    assert_eq!(stats.label_swapped, 1);
    assert_eq!(stats.ambiguous, 2);
}
