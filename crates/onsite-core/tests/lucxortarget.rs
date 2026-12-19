use std::collections::{HashMap, HashSet};

use onsite_core::chemistry::{
    residue_internal_mass, PeptideSequence, PHOSPHO_MASS, PROTON_MASS, WATER_MASS,
};
use onsite_core::localize::count_target_events;
use onsite_core::lucxor::config::LucXorConfig;
use onsite_core::lucxor::run_lucxor_target_batch;
use onsite_core::lucxor::target::{DecoyPolicy, LucXorTarget};
use onsite_core::proforma::Modification;
use onsite_core::psm::{MetaValue, PsmRecord};
use onsite_core::ptm::{PtmRule, PtmTable};
use onsite_core::spectrum::{Peak, Spectrum};

const HEADER: &str = "unimod\tresidues\tdecoy\tlabile\tlosses\tdiagnostic\n";

fn embedded_rule(unimod: u32) -> &'static PtmRule {
    PtmTable::embedded().unwrap().get(unimod).unwrap()
}

/// Singly charged b and y ions of `residues` with `mods[i]` Da added to residue `i`, with
/// varied intensities and small mass errors, plus weak unmatched peaks.
fn synthetic_spectrum(residues: &[u8], mods: &[f64], scan: i32) -> Spectrum {
    let masses: Vec<f64> = residues
        .iter()
        .zip(mods)
        .map(|(&aa, &m)| residue_internal_mass(aa).unwrap() + m)
        .collect();
    let total: f64 = masses.iter().sum();
    let jitter = |k: usize| ((k * 37 + scan as usize) % 11) as f64 * 0.004 - 0.02;
    let height = |k: usize| 2_000.0 + ((k * 7_919 + scan as usize * 13) % 8_000) as f64;
    let mut peaks = Vec::new();
    let mut prefix = 0.0;
    for (k, &m) in masses[..masses.len() - 1].iter().enumerate() {
        prefix += m;
        peaks.push(Peak {
            mz: prefix + PROTON_MASS + jitter(2 * k),
            intensity: height(2 * k),
        });
        peaks.push(Peak {
            mz: total - prefix + WATER_MASS + PROTON_MASS + jitter(2 * k + 1),
            intensity: height(2 * k + 1),
        });
    }
    for k in 0..30 {
        peaks.push(Peak {
            mz: 160.37 + 41.13 * k as f64,
            intensity: 20.0 + ((k * 31) % 200) as f64,
        });
    }
    peaks.sort_by(|a, b| a.mz.total_cmp(&b.mz));
    Spectrum {
        native_id: format!("scan={scan}"),
        scan: Some(scan),
        ms_level: 2,
        rt: 100.0,
        precursor_mz: None,
        precursor_charge: Some(2),
        peaks,
    }
}

fn psm(scan: i32, pf: &str) -> PsmRecord {
    let seq = PeptideSequence::parse(pf).unwrap();
    PsmRecord {
        row_index: scan as usize,
        sequence: seq.unmodified_string(),
        peptidoform: pf.to_string(),
        modifications: Vec::new(),
        precursor_charge: 2,
        posterior_error_probability: 0.001,
        is_decoy: false,
        calculated_mz: seq.precursor_mz(2).unwrap(),
        observed_mz: seq.precursor_mz(2).unwrap(),
        reference_file_name: "test.mzML".to_string(),
        scan,
        rt: 100.0,
        spectrum_reference: format!("scan={scan}"),
        score: 0.001,
        score_type: "Posterior Error Probability".to_string(),
        higher_score_better: false,
        hit_index: 0,
        search_rank: None,
        peptide_identification_index: scan,
        psm_metavalues: vec![MetaValue::string("percolator_q_value", "0.001")],
        spectrum_metavalues: Vec::new(),
        run_identifier: "run1".to_string(),
        additional_scores: Vec::new(),
        protein_accessions: Vec::new(),
    }
}

fn small_config() -> LucXorConfig {
    LucXorConfig {
        min_num_psms_model: 2,
        modeling_score_threshold: Some(0.0),
        ..Default::default()
    }
}

#[test]
fn decoy_column_accepts_list_and_star() {
    let text = format!("{HEADER}1\tK\tA\t\t\t\n121\tK\tAG\t\t\t\n7\tR\t*\t\t\t\n");
    let table = PtmTable::parse(&text).unwrap().leak();
    let decoy = |unimod| LucXorTarget::from_rule(table.get(unimod).unwrap(), "HCD").decoy;
    assert_eq!(decoy(1), DecoyPolicy::Residues(vec![b'A']));
    assert_eq!(decoy(121), DecoyPolicy::Residues(vec![b'A', b'G']));
    assert_eq!(decoy(7), DecoyPolicy::NonTarget);
}

#[test]
fn decoy_column_rejects_targets_unimod_sites_and_repeats() {
    for (row, needle) in [
        ("1\tK\tK\t\t\t\n", "also a target residue"),
        ("1\tK\tAS\t\t\t\n", "can be a real site"),
        ("1\tK\tAA\t\t\t\n", "listed twice"),
        ("1\tK\t\t\t\t\n", "decoy"),
        ("1\tK\tA*\t\t\t\n", "'*'"),
    ] {
        let err = PtmTable::parse(&format!("{HEADER}{row}"))
            .unwrap_err()
            .to_string();
        assert!(err.contains(needle), "{row:?}: {err}");
    }
}

#[test]
fn count_events_ignores_other_classes() {
    let seq = PeptideSequence::parse("PEPK[UNIMOD:1]TIDEK[UNIMOD:121]").unwrap();
    let acetyl = LucXorTarget::from_rule(embedded_rule(1), "HCD");
    let gg = LucXorTarget::from_rule(embedded_rule(121), "HCD");
    assert_eq!(acetyl.count_events(&seq), 1);
    assert_eq!(gg.count_events(&seq), 1);
}

#[test]
fn without_target_keeps_other_mods() {
    let seq = PeptideSequence::parse("PEPK[UNIMOD:1]TIDEK[UNIMOD:121]").unwrap();
    let acetyl = LucXorTarget::from_rule(embedded_rule(1), "HCD");
    let gg = LucXorTarget::from_rule(embedded_rule(121), "HCD");
    let base = acetyl.without_target(&seq);
    assert_eq!(acetyl.count_events(&base), 0);
    assert_eq!(gg.count_events(&base), 1);
    assert!(base.residue_mods[3].is_empty());
    assert!(base.residue_mods[8].iter().any(|m| gg.matches(m)));
}

#[test]
fn phospho_target_matches_legacy_semantics() {
    let target = LucXorTarget::phospho(&LucXorConfig::default());
    assert_eq!(target.target_residues, HashSet::from(*b"STY"));
    assert_eq!(target.decoy, DecoyPolicy::NonTarget);
    assert_eq!(target.mass, PHOSPHO_MASS);
    assert_eq!(target.name, "Phospho");
    assert_eq!(target.decoy_name, "PhosphoDecoy");
    assert_eq!(target.neutral_losses, vec![-97.97690]);
    for aa in *b"AGKM" {
        assert!(target.is_decoy_residue(aa), "{}", aa as char);
    }
    for aa in *b"STY" {
        assert!(!target.is_decoy_residue(aa), "{}", aa as char);
    }
}

#[test]
fn rule_decoys_follow_the_decoy_column_and_losses_follow_lability() {
    let acetyl = LucXorTarget::from_rule(embedded_rule(1), "HCD");
    assert!(acetyl.is_decoy_residue(b'A'));
    assert!(!acetyl.is_decoy_residue(b'G'));
    assert!(!acetyl.is_decoy_residue(b'K'));
    assert_eq!(acetyl.target_residues, HashSet::from(*b"K"));
    assert!(acetyl.neutral_losses.is_empty());

    let hexnac = embedded_rule(43);
    let labile = LucXorTarget::from_rule(hexnac, "HCD");
    let stable = LucXorTarget::from_rule(hexnac, "ETD");
    assert!(!labile.neutral_losses.is_empty());
    assert!(labile.neutral_losses.iter().all(|&l| l < 0.0));
    assert!(stable.neutral_losses.is_empty());
}

/// Peptide with two lysines (K3, K9), an alanine (A2) and a glycine (G4).
const DECOY_PEPTIDE: &[u8] = b"PEAKGTIDLKER";

/// Two spectra with the acetyl on K3, one with it on A2 and one with it on G4; every PSM
/// reports it on K3.
fn decoy_count_inputs(mass: f64) -> (Vec<PsmRecord>, HashMap<i32, Spectrum>) {
    let mut spectra = HashMap::new();
    for (scan, site) in [(1, 3usize), (2, 3), (3, 2), (4, 4)] {
        let mut mods = vec![0.0; DECOY_PEPTIDE.len()];
        mods[site] = mass;
        spectra.insert(scan, synthetic_spectrum(DECOY_PEPTIDE, &mods, scan));
    }
    let psms = (1..=4)
        .map(|scan| psm(scan, "PEAK[UNIMOD:1]GTIDLKER"))
        .collect();
    (psms, spectra)
}

#[test]
fn decoy_policy_changes_the_realised_decoy_counts() {
    let config = small_config();
    let rule = |decoy: &str| {
        let text = format!("{HEADER}1\tK\t{decoy}\t\t\t\n");
        PtmTable::parse(&text).unwrap().leak().get(1).unwrap()
    };
    let alanine = LucXorTarget::from_rule(rule("A"), "HCD");
    let star = LucXorTarget::from_rule(rule("*"), "HCD");
    assert_eq!(alanine.decoy, DecoyPolicy::Residues(vec![b'A']));
    assert_eq!(star.decoy, DecoyPolicy::NonTarget);

    let (mut psms, spectra) = decoy_count_inputs(alanine.mass);
    let ala_stats =
        run_lucxor_target_batch(&mut psms, |p| spectra.get(&p.scan), &alanine, &config).unwrap();
    let (mut psms, spectra) = decoy_count_inputs(star.mass);
    let star_stats =
        run_lucxor_target_batch(&mut psms, |p| spectra.get(&p.scan), &star, &config).unwrap();

    assert!(ala_stats.flr_decoy_count > 0, "{ala_stats:?}");
    assert!(
        star_stats.flr_decoy_count > ala_stats.flr_decoy_count,
        "{star_stats:?} vs {ala_stats:?}"
    );
    assert!(
        star_stats.decoy_permutations > ala_stats.decoy_permutations,
        "{star_stats:?} vs {ala_stats:?}"
    );
}

#[test]
fn rule_events_and_moves_stay_on_target_residues() {
    let rule = embedded_rule(1);
    let acetyl = LucXorTarget::from_rule(rule, "HCD");
    let seq = PeptideSequence::parse("PEPS[UNIMOD:1]K[UNIMOD:1]TIDEKR").unwrap();
    assert_eq!(acetyl.count_events(&seq), count_target_events(&seq, rule));
    assert_eq!(acetyl.count_events(&seq), 1);
    let base = acetyl.without_target(&seq);
    assert!(base.residue_mods[3].iter().any(|m| rule.matches(m)));
    assert!(base.residue_mods[4].is_empty());

    let residues = b"PEPSKTIDEKR";
    let mut truth = vec![0.0; residues.len()];
    truth[3] = rule.mass();
    truth[9] = rule.mass();
    let mut spectra = HashMap::new();
    spectra.insert(1, synthetic_spectrum(residues, &truth, 1));
    spectra.insert(2, synthetic_spectrum(residues, &truth, 2));
    let mut psms = vec![
        psm(1, "PEPS[UNIMOD:1]K[UNIMOD:1]TIDEKR"),
        psm(2, "PEPS[UNIMOD:1]K[UNIMOD:1]TIDEKR"),
    ];
    run_lucxor_target_batch(
        &mut psms,
        |p| spectra.get(&p.scan),
        &acetyl,
        &small_config(),
    )
    .unwrap();
    for p in &psms {
        assert_eq!(p.peptidoform, "PEPS[UNIMOD:1]KTIDEK[UNIMOD:1]R");
    }
}

#[test]
fn unresolved_other_modifications_are_counted() {
    let rule = embedded_rule(1);
    let residues = b"PEKTIDEKLSKR";
    let mut truth = vec![0.0; residues.len()];
    truth[7] = rule.mass();
    let mut spectra = HashMap::new();
    let mut psms = Vec::new();
    for scan in 1..=6 {
        spectra.insert(scan, synthetic_spectrum(residues, &truth, scan));
        psms.push(psm(scan, "PEK[UNIMOD:1]TIDEKLSKR"));
    }
    psms[0].peptidoform = "PEK[UNIMOD:1]TIDEKLS[UNIMOD:2200]KR".to_string();
    psms[1].peptidoform = "PEK[UNIMOD:1]TIDEKLS[Foobar]KR".to_string();
    psms[2].peptidoform = "PEK[UNIMOD:1]TIDEKLS[UNIMOD:2200]KR".to_string();
    psms[3].peptidoform = "PEKTIDEKLS[Foobar]KR".to_string();
    let target = LucXorTarget::from_rule(rule, "HCD");
    let stats = run_lucxor_target_batch(
        &mut psms,
        |p| spectra.get(&p.scan),
        &target,
        &small_config(),
    )
    .unwrap();
    assert_eq!(stats.unresolved_mods, 3, "{stats:?}");
    assert_eq!(stats.unresolved_mod_names.len(), 2, "{stats:?}");
}

#[test]
fn only_the_class_under_test_moves() {
    let acetyl_rule = embedded_rule(1);
    let gg_rule = embedded_rule(121);
    let residues = b"AKPEKTIDEKGR";
    let mut truth = vec![0.0; residues.len()];
    truth[4] = acetyl_rule.mass();
    truth[9] = gg_rule.mass();
    let mut spectra = HashMap::new();
    spectra.insert(1, synthetic_spectrum(residues, &truth, 1));
    spectra.insert(2, synthetic_spectrum(residues, &truth, 2));
    let mut psms = vec![
        psm(1, "AK[UNIMOD:1]PEKTIDEK[UNIMOD:121]GR"),
        psm(2, "AK[UNIMOD:1]PEKTIDEK[UNIMOD:121]GR"),
    ];
    let target = LucXorTarget::from_rule(acetyl_rule, "HCD");
    let stats = run_lucxor_target_batch(
        &mut psms,
        |p| spectra.get(&p.scan),
        &target,
        &small_config(),
    )
    .unwrap();
    assert_eq!(stats.relocated, 2, "{stats:?}");
    for p in &psms {
        assert_eq!(p.peptidoform, "AKPEK[UNIMOD:1]TIDEK[UNIMOD:121]GR");
        assert!(p.score > 0.0, "{p:?}");
    }
}

#[test]
fn phospho_scoring_uses_the_masses_of_terminal_and_other_mods() {
    // TMTpro on the N terminus and on K, Carbamidomethyl on C; the phospho is reported on the
    // wrong serine and the spectrum supports S5.
    let mass = |tag: &str, aa: char| {
        Modification::from_tag(tag, Some(aa))
            .unwrap()
            .mono_mass_for(Some(aa))
            .unwrap()
    };
    let tmtpro = mass("UNIMOD:2016", 'K');
    let residues = b"TGIHSSQCKR";
    let mut truth = vec![0.0; residues.len()];
    truth[0] = tmtpro;
    truth[5] = PHOSPHO_MASS;
    truth[7] = mass("UNIMOD:4", 'C');
    truth[8] = tmtpro;
    let mut spectra = HashMap::new();
    let mut psms = Vec::new();
    for scan in 1..=3 {
        spectra.insert(scan, synthetic_spectrum(residues, &truth, scan));
        psms.push(psm(
            scan,
            "[UNIMOD:2016]-TGIHS[UNIMOD:21]SQC[UNIMOD:4]K[UNIMOD:2016]R",
        ));
    }
    let config = small_config();
    let target = LucXorTarget::phospho(&config);
    let stats =
        run_lucxor_target_batch(&mut psms, |p| spectra.get(&p.scan), &target, &config).unwrap();
    assert_eq!(stats.relocated, 3, "{stats:?}");
    for p in &psms {
        assert!(p.peptidoform.contains("HSS[UNIMOD:21]QC"), "{p:?}");
    }
}

#[test]
fn training_failure_names_the_unknown_modifications() {
    // Of two PSMs one carries a modification of unknown mass, which leaves too few to train on.
    let residues = b"TGIHSSQCKR";
    let mut truth = vec![0.0; residues.len()];
    truth[5] = PHOSPHO_MASS;
    let mut spectra = HashMap::new();
    let mut psms = Vec::new();
    for scan in 1..=2 {
        spectra.insert(scan, synthetic_spectrum(residues, &truth, scan));
        psms.push(psm(scan, "TGIHS[UNIMOD:21]SQCKR"));
    }
    psms[1].peptidoform = "TGIHS[UNIMOD:21]SQC[Foobar]KR".to_string();
    let config = small_config();
    let target = LucXorTarget::phospho(&config);
    let err =
        run_lucxor_target_batch(&mut psms, |p| spectra.get(&p.scan), &target, &config).unwrap_err();
    assert!(err.contains("Foobar"), "{err}");
}
