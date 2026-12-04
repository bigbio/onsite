//! Comprehensive tests for the PSI ProForma 2.0-native internal representation (`Peptidoform`)
//! [cite:leduc2022_proforma].

use std::collections::{BTreeMap, HashMap};

use onsite_core::ascore::{AScore, AScoreConfig};
use onsite_core::chemistry::{
    formula_mono_mass, glycan_mono_mass, CvNamespace, GlobalModTarget, ModKind, Peptidoform,
    PHOSPHO_MASS,
};
use onsite_core::phosphors::{compute_phosphors, PhosphoRSConfig};
use onsite_core::spectrum::{generate_theoretical_spectrum, Peak, Spectrum, TheoSpecConfig};

fn synth_spectrum(pf: &Peptidoform, charge: i32) -> Spectrum {
    let ions = generate_theoretical_spectrum(
        pf,
        &TheoSpecConfig {
            add_b_ions: true,
            add_y_ions: true,
            add_first_prefix_ion: true,
            add_losses: false,
            min_charge: 1,
            max_charge: 1,
        },
    )
    .unwrap();
    Spectrum {
        native_id: "scan=1".to_string(),
        scan: Some(1),
        ms_level: 2,
        rt: 100.0,
        precursor_mz: pf.precursor_mz(charge).ok(),
        precursor_charge: Some(charge),
        peaks: ions
            .into_iter()
            .map(|i| Peak {
                mz: i.mz,
                intensity: 1000.0,
            })
            .collect(),
    }
}

#[test]
fn test_proforma_cv_namespaces_and_psi_mod_phospho_scoring() {
    let pf_unimod = Peptidoform::parse("[U:1]-ASPEPTIDES[U:21]K").unwrap();
    let pf_psimod = Peptidoform::parse("[MOD:00394]-ASPEPTIDES[MOD:00046]K").unwrap();
    assert_eq!(pf_unimod.nterm_mods[0].unimod_accession(), Some("UNIMOD:1"));
    assert_eq!(pf_psimod.nterm_mods[0].unimod_accession(), Some("UNIMOD:1"));
    assert!(pf_psimod.residue_mods[9][0].is_phospho());
    assert_eq!(pf_psimod.count_phospho(), 1);
    assert!((pf_unimod.precursor_mz(2).unwrap() - pf_psimod.precursor_mz(2).unwrap()).abs() < 1e-9);
    assert_eq!(
        pf_psimod.to_proforma(),
        "[MOD:00394]-ASPEPTIDES[MOD:00046]K"
    );
    assert_eq!(
        pf_psimod.to_proforma_unimod(),
        "[UNIMOD:1]-ASPEPTIDES[UNIMOD:21]K"
    );

    // AScore and PhosphoRS localize PSI-MOD phosphorylation identically to UNIMOD:21.
    let spec = synth_spectrum(&pf_unimod, 2);
    let wrong_psimod = Peptidoform::parse("[MOD:00394]-AS[MOD:00046]PEPTIDESK").unwrap();
    let a_res = AScore::new(AScoreConfig::default()).compute(&wrong_psimod, &spec);
    assert!(a_res.scored);
    assert_eq!(
        a_res.localized_sequence.to_proforma_unimod(),
        "[UNIMOD:1]-ASPEPTIDES[UNIMOD:21]K"
    );
    let p_res = compute_phosphors(&wrong_psimod, &spec, &PhosphoRSConfig::default()).unwrap();
    assert_eq!(
        p_res.best_sequence.to_proforma_unimod(),
        "[UNIMOD:1]-ASPEPTIDES[UNIMOD:21]K"
    );

    // Other ProForma CV namespaces (RESID, XLMOD, GNO) parse and round-trip cleanly.
    let pf_other = Peptidoform::parse("PEPS[RESID:AA0037]TK").unwrap();
    assert!(matches!(
        &pf_other.residue_mods[3][0].kind,
        ModKind::Cv {
            cv: CvNamespace::Resid,
            accession,
            ..
        } if accession == "RESID:AA0037"
    ));
    assert_eq!(pf_other.to_proforma(), "PEPS[RESID:AA0037]TK");
}

#[test]
fn test_proforma_formula_and_glycan_labile_semantics() {
    let acetyl_mass = formula_mono_mass("C2H2O").unwrap();
    assert!((acetyl_mass - 42.010565).abs() < 1e-5);
    let phospho_formula = formula_mono_mass("HO3P").unwrap();
    assert!((phospho_formula - PHOSPHO_MASS).abs() < 1e-5);
    let heavy = formula_mono_mass("[13C2]H2O").unwrap();
    assert!((heavy - (acetyl_mass + 2.0 * 1.0033548378)).abs() < 1e-5);
    let loss = formula_mono_mass("H-2O-1").unwrap();
    assert!((loss + 18.010565).abs() < 1e-5);
    let spaced = formula_mono_mass("C 2 H 2 O").unwrap();
    assert!((spaced - acetyl_mass).abs() < 1e-9);
    let with_charge = formula_mono_mass("Zn1:z+2").unwrap();
    assert!((with_charge - 63.9291422).abs() < 1e-5);

    assert!(formula_mono_mass("").is_none());
    assert!(formula_mono_mass("C0").is_none());
    assert!(formula_mono_mass("Xx2").is_none());
    assert!(Peptidoform::parse("PEP[Formula:Xx2]K").is_err());

    let gly_mass = glycan_mono_mass("HexNAc2Hex3").unwrap();
    let gly_paren = glycan_mono_mass("HexNAc(2)Hex(3)").unwrap();
    assert!((gly_mass - gly_paren).abs() < 1e-9);
    assert!((gly_mass - (2.0 * 203.079372533 + 3.0 * 162.0528234315)).abs() < 1e-5);

    // Labile glycan contributes to precursor mass but NOT to backbone b/y fragment ions.
    let bare = Peptidoform::parse("PEPTIDEK").unwrap();
    let labile = Peptidoform::parse("{Glycan:HexNAc2Hex3}PEPTIDEK").unwrap();
    assert!(labile.validate_modifications().is_ok());
    assert_eq!(labile.to_proforma(), "{Glycan:HexNAc2Hex3}PEPTIDEK");
    assert!(
        ((labile.mono_weight_full(2).unwrap() - bare.mono_weight_full(2).unwrap()) - gly_mass)
            .abs()
            < 1e-6
    );
    let ions_bare = generate_theoretical_spectrum(&bare, &TheoSpecConfig::default()).unwrap();
    let ions_labile = generate_theoretical_spectrum(&labile, &TheoSpecConfig::default()).unwrap();
    assert_eq!(ions_bare.len(), ions_labile.len());
    for (a, b) in ions_bare.iter().zip(ions_labile.iter()) {
        assert!((a.mz - b.mz).abs() < 1e-12);
    }

    // Inline formula modification shifts both precursor and fragment ions.
    let f_seq = Peptidoform::parse("[Formula:C2H2O]-PEPTIDEK").unwrap();
    let a_seq = Peptidoform::parse("[UNIMOD:1]-PEPTIDEK").unwrap();
    assert!((f_seq.precursor_mz(2).unwrap() - a_seq.precursor_mz(2).unwrap()).abs() < 1e-5);
}

#[test]
fn test_proforma_global_mods_multi_mod_sites_and_custom_deltas() {
    // Global fixed mod <[UNIMOD:4]@C> matches inline C[UNIMOD:4] in mass, fragments, OpenMS, and idParquet.
    let global_pf = Peptidoform::parse("<[UNIMOD:4]@C>AS[UNIMOD:21]CPTK").unwrap();
    let inline_pf = Peptidoform::parse("AS[UNIMOD:21]C[UNIMOD:4]PTK").unwrap();
    assert!(
        (global_pf.precursor_mz(2).unwrap() - inline_pf.precursor_mz(2).unwrap()).abs() < 1e-12
    );
    let g_ions = generate_theoretical_spectrum(&global_pf, &TheoSpecConfig::default()).unwrap();
    let i_ions = generate_theoretical_spectrum(&inline_pf, &TheoSpecConfig::default()).unwrap();
    assert_eq!(g_ions.len(), i_ions.len());
    for (a, b) in g_ions.iter().zip(i_ions.iter()) {
        assert!((a.mz - b.mz).abs() < 1e-12);
    }
    assert_eq!(global_pf.to_openms_string(), inline_pf.to_openms_string());
    assert_eq!(global_pf.to_proforma(), "<[UNIMOD:4]@C>AS[UNIMOD:21]CPTK");
    let pq_mods = global_pf.to_idparquet_modifications(None);
    assert!(pq_mods
        .iter()
        .any(|m| m.accession == "UNIMOD:4" && m.positions.iter().any(|p| p.position == "C.3")));

    // Isotope global label preserves cleanly.
    let iso_pf = Peptidoform::parse("<15N>PEPTIDEK").unwrap();
    assert_eq!(
        iso_pf.global_mods[0].target,
        GlobalModTarget::Isotope("15N".to_string())
    );
    assert_eq!(iso_pf.to_proforma(), "<15N>PEPTIDEK");

    // Multiple modifications on the same residue and terminus.
    let multi =
        Peptidoform::parse("[UNIMOD:1][+14.0157]-K[UNIMOD:34][+15.123456]S[UNIMOD:21]K-[UNIMOD:2]")
            .unwrap();
    assert!(multi.validate_modifications().is_ok());
    assert_eq!(multi.nterm_mods.len(), 2);
    assert_eq!(multi.residue_mods[0].len(), 2);
    assert_eq!(multi.cterm_mods.len(), 1);
    let bare_ksk = Peptidoform::parse("KSK").unwrap();
    let expected_shift = 42.010565 + 14.01565 + 14.01565 + 15.123456 + PHOSPHO_MASS - 0.984016;
    assert!(
        ((multi.mono_weight_full(2).unwrap() - bare_ksk.mono_weight_full(2).unwrap())
            - expected_shift)
            .abs()
            < 1e-3
    );

    // Occupied Y[+15.123456] must NOT be overwritten by PhosphoRS or AScore!
    let occ_pf = Peptidoform::parse("AS[UNIMOD:21]Y[+15.123456]AK").unwrap();
    assert!(occ_pf.validate_modifications().is_ok());
    let occ_spec = synth_spectrum(&occ_pf, 2);
    let p_res = compute_phosphors(&occ_pf, &occ_spec, &PhosphoRSConfig::default()).unwrap();
    assert_eq!(
        p_res.best_sequence.to_proforma_unimod(),
        "AS[UNIMOD:21]Y[+15.123456]AK"
    );
    let a_res = AScore::new(AScoreConfig::default()).compute(&occ_pf, &occ_spec);
    assert!(a_res.scored);
    assert_eq!(
        a_res.localized_sequence.to_proforma_unimod(),
        "AS[UNIMOD:21]Y[+15.123456]AK"
    );

    // Integer OpenMS absolute residue mass (ES[167]KST -> Phospho) vs bogus unsigned ES[999999]KST.
    let int_abs = Peptidoform::parse("ES[167]KST").unwrap();
    assert!(int_abs.residue_mods[1][0].is_phospho());
    assert_eq!(int_abs.to_proforma_unimod(), "ES[UNIMOD:21]KST");
    let bogus_unsigned = Peptidoform::parse("ES[999999]KST").unwrap();
    assert!(bogus_unsigned.validate_modifications().is_err());
}

#[test]
fn test_proforma_unlocalized_localization_groups_info_and_charge() {
    // Unlocalized multiplicity ^2? maps to Unknown.0 and rejects absurd repeat DoS.
    let unloc = Peptidoform::parse("[UNIMOD:21]^2?ESKSSPR/3").unwrap();
    assert_eq!(unloc.unlocalized_mods.len(), 2);
    assert_eq!(unloc.charge, Some(3));
    let mods = unloc.to_idparquet_modifications(None);
    assert_eq!(mods.len(), 1);
    assert_eq!(mods[0].accession, "UNIMOD:21");
    assert_eq!(mods[0].positions.len(), 2);
    assert!(mods[0].positions.iter().all(|p| p.position == "Unknown.0"));
    assert!(Peptidoform::parse("[UNIMOD:21]^999999?PEPTIDE").is_err());
    assert!(Peptidoform::parse("PEPTIDE/0").is_err());
    assert!(Peptidoform::parse("PEPTIDE/abc").is_err());

    // Localization group anchor [#g1(0.05)] adds ZERO mass and is stripped when target phospho is cleared.
    let ambig = Peptidoform::parse("AS[UNIMOD:21#g1(0.95)]T[#g1(0.05)]K[INFO:manual]/2").unwrap();
    let plain = Peptidoform::parse("AS[UNIMOD:21]TK").unwrap();
    assert!(
        (ambig.mono_weight_full(2).unwrap() - plain.mono_weight_full(2).unwrap()).abs() < 1e-12
    );
    assert_eq!(ambig.count_phospho(), 1);
    let stripped = ambig.without_target_phospho(false);
    assert!(stripped.residue_mods[1].is_empty());
    assert!(stripped.residue_mods[2].is_empty());
    assert_eq!(stripped.residue_mods[3].len(), 1);
    assert!(stripped.residue_mods[3][0].is_info_only());

    // Standard ProForma 2.0 scored output round-trips cleanly.
    let mut scores = BTreeMap::new();
    scores.insert(1usize, 0.995);
    let scored_str = plain.to_proforma_with_scores(&scores, "g");
    assert_eq!(scored_str, "AS[UNIMOD:21#g1(0.9950)]TK");
    let reparsed = Peptidoform::parse(&scored_str).unwrap();
    let loc = reparsed.residue_mods[1][0].localization.as_ref().unwrap();
    assert_eq!(loc.group, "g1");
    assert!((loc.score.unwrap() - 0.995).abs() < 1e-9);

    // ProForma ambiguous range (ST)[UNIMOD:21] parses residues + unlocalized mod cleanly.
    let range = Peptidoform::parse("A(ST)[UNIMOD:21]K").unwrap();
    assert_eq!(range.unmodified_string(), "ASTK");
    assert_eq!(range.unlocalized_mods.len(), 1);
    assert!(range.unlocalized_mods[0].is_phospho());

    let _ = HashMap::<usize, f64>::new();
}
