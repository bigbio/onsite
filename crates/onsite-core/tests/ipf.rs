//! Tests of inference of peptidoforms (`onsite_core::ipf`): placement enumeration, site ions,
//! the ion PEP model, the posterior and its parity with PyProphet, and peak-group pooling.

use std::collections::HashSet;

use onsite_core::ipf::*;

const PHOSPHO_DA: f64 = 79.966331;
const PROTON_DA: f64 = 1.0072764665789;
const WATER_DA: f64 = 18.0105646837;

fn residue_mass(r: u8) -> f64 {
    match r {
        b'A' => 71.03711,
        b'S' => 87.03203,
        b'P' => 97.05276,
        b'T' => 101.04768,
        b'E' => 129.04259,
        b'K' => 128.09496,
        b'Y' => 163.06333,
        _ => panic!("no test mass for {}", r as char),
    }
}

/// Modification 0: phospho on S, T or Y; 1: phospho with the phosphate loss; 2: phospho tied to
/// an annotated site (not movable).
fn table() -> Vec<IpfMod> {
    let phospho = IpfMod {
        mass_delta: PHOSPHO_DA,
        neutral_losses: vec![],
        fixed: false,
        movable: true,
    };
    vec![
        phospho.clone(),
        IpfMod {
            neutral_losses: vec![97.976896],
            ..phospho.clone()
        },
        IpfMod {
            movable: false,
            ..phospho
        },
    ]
}

fn masses(table: &[IpfMod]) -> IpfMasses<'_> {
    IpfMasses {
        modifications: table,
        proton_da: PROTON_DA,
        water_da: WATER_DA,
    }
}

fn pep_with(seq: &str, sites: &[usize], modification: u32) -> IpfPeptide {
    IpfPeptide {
        residues: seq
            .bytes()
            .enumerate()
            .map(|(i, r)| IpfResidue {
                residue: r,
                mass: residue_mass(r),
                modification: sites.contains(&i).then_some(modification),
            })
            .collect(),
    }
}

fn pep(seq: &str, sites: &[usize]) -> IpfPeptide {
    pep_with(seq, sites, 0)
}

/// `site_mod` of a modification that only its own residue letter `r` accepts.
fn only_on(p: &IpfPeptide, r: u8) -> impl Fn(u32, usize) -> Option<u32> + '_ {
    move |m, i| (p.residues[i].residue == r).then_some(m)
}

fn placements(p: &IpfPeptide, m: &IpfMasses<'_>) -> Placements {
    let r = p
        .residues
        .iter()
        .find_map(|a| a.modification.map(|_| a.residue))
        .unwrap_or(b'S');
    Placements::new(p, m, only_on(p, r))
}

fn tol(mz: f64) -> f64 {
    mz * 10e-6
}

#[test]
fn placements_enumerate_every_site_once() {
    let t = table();
    let m = masses(&t);
    let sites = |pl: &Placements| -> Vec<Vec<usize>> {
        let mut s: Vec<Vec<usize>> = pl.forms.iter().map(|p| modified_sites(p, &m)).collect();
        s.sort();
        s
    };
    let pl = placements(&pep("ASATSK", &[1]), &m);
    assert!(!pl.truncated);
    assert_eq!(sites(&pl), vec![vec![1], vec![4]]);
    assert_eq!(pl.forms[pl.observed as usize], pep("ASATSK", &[1]));
    assert_eq!(placements(&pep("SASAS", &[0, 2]), &m).forms.len(), 3);
    assert_eq!(placements(&pep("PEPTE", &[]), &m).forms.len(), 1);
    assert_eq!(
        placements(&pep_with("ASATSK", &[1], 2), &m).forms.len(),
        1,
        "a modification tied to an annotated site does not move"
    );
    let input = pep("SSASSASS", &[0, 4, 7]);
    let pl = placements(&input, &m);
    let mut distinct = sites(&pl);
    distinct.dedup();
    assert_eq!((pl.forms.len(), distinct.len()), (20, 20));
    assert!(pl.forms.iter().any(|p| same_form(p, &input, &m)));
}

#[test]
fn over_the_cap_keeps_a_displacement_neighbourhood_of_the_input() {
    let t = table();
    let m = masses(&t);
    let input = pep(&"S".repeat(24), &[8, 10, 12, 14]);
    let pl = placements(&input, &m);
    assert!(pl.truncated);
    assert!(pl.forms.len() <= MAX_PLACEMENTS && pl.forms.len() > 1);
    assert!(same_form(&pl.forms[pl.observed as usize], &input, &m));
    let disp = |sites: &[usize]| -> usize {
        sites
            .iter()
            .zip([8usize, 10, 12, 14])
            .map(|(s, o)| s.abs_diff(o))
            .sum()
    };
    let kept: HashSet<Vec<usize>> = pl.forms.iter().map(|p| modified_sites(p, &m)).collect();
    let bound = kept.iter().map(|s| disp(s)).max().unwrap();
    let mut within = 0;
    for a in 0..24 {
        for b in a + 1..24 {
            for c in b + 1..24 {
                for d in c + 1..24 {
                    let s = [a, b, c, d];
                    if disp(&s) <= bound {
                        within += 1;
                        assert!(kept.contains(s.as_slice()), "{s:?} missing");
                    }
                }
            }
        }
    }
    assert_eq!(within, kept.len());
    assert!(kept.iter().any(|s| s[0] < 8));
    assert!(kept.iter().any(|s| s[3] > 14));
}

#[test]
fn site_mod_extends_sites_to_declared_siblings() {
    let t = table();
    let m = masses(&t);
    let input = pep("ASATYK", &[1]);
    let sty = |_: u32, i: usize| {
        matches!(input.residues[i].residue, b'S' | b'T' | b'Y').then_some(
            if input.residues[i].residue == b'Y' {
                1
            } else {
                0
            },
        )
    };
    let pl = Placements::new(&input, &m, sty);
    let mut sites: Vec<Vec<usize>> = pl.forms.iter().map(|p| modified_sites(p, &m)).collect();
    sites.sort();
    assert_eq!(sites, vec![vec![1], vec![3], vec![4]]);
    let y = pl
        .forms
        .iter()
        .find(|p| modified_sites(p, &m) == [4])
        .unwrap();
    assert_eq!(y.residues[4].modification, Some(1));
}

#[test]
fn neutral_loss_ions_add_site_evidence() {
    let t = table();
    let m = masses(&t);
    let lossy = placements(&pep_with("ASATSK", &[1], 1), &m);
    let plain = placements(&pep("ASATSK", &[1]), &m);
    let n_plain = site_ions(&plain.forms, &m, 2, |_| 0.01).len();
    let ions = site_ions(&lossy.forms, &m, 2, |_| 0.01);
    assert!(ions.len() > n_plain, "{} <= {n_plain}", ions.len());
    assert!(!ions.iter().any(|i| i.kind == b'y' && i.number == 1));
}

#[test]
fn site_ions_drop_shared_ions() {
    let t = table();
    let m = masses(&t);
    let pl = placements(&pep("ASATSK", &[1]), &m);
    let ions = site_ions(&pl.forms, &m, 2, |_| 0.01);
    assert!(!ions.is_empty());
    assert!(ions.iter().all(|i| i.forms.len() == 1));
    assert!(!ions.iter().any(|i| i.kind == b'b' && i.number == 1));
}

#[test]
fn search_scores_set_the_placement_prior() {
    let mut e: IpfEvidence<u32> = IpfEvidence {
        forms: vec![vec![1], vec![4]],
        ..Default::default()
    };
    assert_eq!(placement_prior(&e), vec![0.5, 0.5]);
    e.form_scores = vec![10.0, 14.0];
    let p = placement_prior(&e);
    assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    let want = 1.0 / (1.0 + (-SEARCH_SCORE_WEIGHT * 4.0).exp());
    assert!((p[1] - want).abs() < 1e-12, "{p:?}");
    let model = IonPepModel::fit([&e]);
    let loc = localize(0.0, &e, &model);
    assert_eq!(loc.best, 1);
    assert!((loc.best_prob - want).abs() < 1e-9);
}

#[test]
fn localize_recovers_the_true_site_from_a_simulated_spectrum() {
    let t = table();
    let m = masses(&t);
    let truth = pep("ASATSKSAPEK", &[4]);
    let reported = pep("ASATSKSAPEK", &[1]);
    let mut peaks: Vec<(f64, f32)> = Vec::new();
    by_ions(&truth, &m, 2, |mz, _, _| peaks.push((mz, 100.0)));
    let mut x = 0.123_f64;
    for _ in 0..200 {
        x = (x * 9301.0 + 49297.0) % 233280.0;
        peaks.push((150.0 + 1200.0 * x / 233280.0, 5.0));
    }
    peaks.sort_by(|a, b| a.0.total_cmp(&b.0));
    let tiers = peak_tiers(&peaks);
    let e = psm_evidence(&peaks, &tiers, &placements(&reported, &m), &m, 2, tol).unwrap();
    assert_eq!(e.forms.len(), 3);
    assert_eq!(e.forms[e.observed as usize], vec![1]);
    let right = psm_evidence(&peaks, &tiers, &placements(&truth, &m), &m, 2, tol).unwrap();
    let mut train = vec![&right; 45];
    train.extend(std::iter::repeat_n(&e, 5));
    let model = IonPepModel::fit(train);
    assert!(model.matched[0] < 0.2, "{model:?}");
    let loc = localize(0.01, &e, &model);
    assert_eq!(e.forms[loc.best as usize], vec![4], "{loc:?}");
    assert!(loc.best_prob > 0.9, "{loc:?}");
}

#[test]
fn peak_group_evidence_prefers_the_site_ions_that_co_elute() {
    let t = table();
    let m = masses(&t);
    let truth = pep("ASATSKSAPEK", &[4]);
    let reported = pep("ASATSKSAPEK", &[1]);
    let profile = [1.0f32, 4.0, 9.0, 16.0, 9.0, 4.0, 1.0];
    let mut truth_ions: Vec<f64> = Vec::new();
    by_ions(&truth, &m, 2, |mz, _, _| truth_ions.push(mz));
    let mut reported_ions: Vec<f64> = Vec::new();
    by_ions(&reported, &m, 2, |mz, _, _| reported_ions.push(mz));
    let scans: Vec<Vec<(f64, f32)>> = profile
        .iter()
        .enumerate()
        .map(|(s, &h)| {
            let mut peaks: Vec<(f64, f32)> = truth_ions.iter().map(|&mz| (mz, 100.0 * h)).collect();
            for &mz in &reported_ions {
                if !truth_ions.iter().any(|t| (t - mz).abs() < 0.02) {
                    peaks.push((mz, if s % 2 == 0 { 300.0 } else { 0.0 }));
                }
            }
            peaks.retain(|p| p.1 > 0.0);
            peaks.sort_by(|a, b| a.0.total_cmp(&b.0));
            peaks
        })
        .collect();
    let refs: Vec<&[(f64, f32)]> = scans.iter().map(|v| &v[..]).collect();
    let pl = placements(&reported, &m);
    let e = peak_group_evidence(&refs, 3, &pl, &m, 2, tol).unwrap();
    assert!(peak_group_evidence(&refs[..2], 1, &pl, &m, 2, tol).is_none());
    let own = e.forms.iter().position(|f| f == &vec![4]).unwrap() as u32;
    let reported_form = e.observed;
    let only = |yes: u32, no: u32| -> Vec<f32> {
        e.ions
            .iter()
            .filter(|i| i.forms.contains(yes) && !i.forms.contains(no))
            .filter_map(|i| i.coelution)
            .collect()
    };
    let (true_ions, wrong_ions) = (only(own, reported_form), only(reported_form, own));
    assert!(
        !true_ions.is_empty() && true_ions.iter().all(|&c| c > 0.99),
        "{true_ions:?}"
    );
    assert!(wrong_ions.iter().all(|&c| c < 0.5), "{wrong_ions:?}");
    let train: Vec<IpfEvidence<u32>> = vec![e.clone(); 20];
    let model = IonPepModel::fit_labelled(train.iter().map(|t| (t, own)));
    let loc = localize(0.01, &e, &model);
    assert_eq!(e.forms[loc.best as usize], vec![4], "{loc:?}");
}

#[test]
fn coelution_pep_falls_as_coelution_rises() {
    let ion = |c: Option<f32>, own: bool| IonMatch {
        forms: FormSet::from_indices(2, &[if own { 0 } else { 1 }]),
        tier: None,
        coelution: c,
        height: None,
    };
    let e: IpfEvidence<u32> = IpfEvidence {
        ions: [
            (0.95, true),
            (0.9, true),
            (0.85, false),
            (0.8, true),
            (0.4, true),
            (0.3, false),
            (0.2, false),
            (0.1, false),
        ]
        .iter()
        .map(|&(c, own)| ion(Some(c), own))
        .chain([ion(None, true), ion(None, false), ion(None, false)])
        .collect(),
        forms: vec![vec![0], vec![1]],
        ..Default::default()
    };
    let model = IonPepModel::fit_labelled([(&e, 0)]);
    let at = |c: Option<f32>| model.ion_pep(&ion(c, true));
    let peps: Vec<f64> = [0.0, 0.2, 0.35, 0.5, 0.82, 0.92, 1.0]
        .iter()
        .map(|&c| at(Some(c)))
        .collect();
    assert!(peps.windows(2).all(|w| w[0] >= w[1]), "{peps:?}");
    assert!(peps[0] > 0.9 && peps[6] < 0.1, "{peps:?}");
    assert!((at(None) - model.unmatched).abs() < 1e-12);
}

#[test]
fn map_mods_renames_the_modifications_only() {
    let e: IpfEvidence<u32> = IpfEvidence {
        forms: vec![vec![1], vec![4]],
        mods: vec![vec![0], vec![1]],
        observed: 1,
        ..Default::default()
    };
    let named = e
        .clone()
        .map_mods(|k| ["Phospho", "Phospho (loss)"][k as usize]);
    assert_eq!(named.mods, vec![vec!["Phospho"], vec!["Phospho (loss)"]]);
    assert_eq!((named.forms, named.observed), (e.forms, e.observed));
}

#[test]
fn every_member_of_a_peak_group_takes_its_call_even_without_that_placement() {
    let member = |cycle: u32, score: f64, placements: Vec<(u8, f64)>| GroupMember {
        precursor: 0,
        cycle,
        score,
        placements,
    };
    let members = [
        member(10, 5.0, vec![(1, 0.9), (2, 0.1)]),
        member(11, 4.0, vec![(1, 0.8), (2, 0.2)]),
        member(13, 1.0, vec![(3, 0.6), (4, 0.4)]),
        member(40, 2.0, vec![(2, 0.9), (1, 0.1)]),
    ];
    let (calls, call_of) = pool_peak_groups(&members, 5);
    assert_eq!(calls.len(), 2);
    assert_eq!(call_of[0], call_of[2]);
    let top = &calls[call_of[2]];
    assert!(top.reported);
    assert_eq!(top.placements[top.best].0, 1);
    assert!(!calls[call_of[3]].reported);
    assert!((top.pep(0.0) - (1.0 - top.best_prob())).abs() < 1e-12);
}

#[test]
fn posterior_matches_pyprophet_arithmetic() {
    let e = [Evidence {
        pep: 0.2,
        forms: vec![0],
    }];
    let p = posterior(0.1, 2, &e, 0.0).unwrap();
    let (f0, f1, h0) = (0.45 * 0.8, 0.45 * 0.2, 0.1 * 0.2);
    let z = f0 + f1 + h0;
    assert!((p.forms[0] - f0 / z).abs() < 1e-12);
    assert!((p.forms[1] - f1 / z).abs() < 1e-12);
    assert!((p.h0 - h0 / z).abs() < 1e-12);
}

#[test]
fn no_evidence_gives_the_prior() {
    let p = posterior(0.2, 4, &[], 0.0).unwrap();
    for f in &p.forms {
        assert!((f - 0.2).abs() < 1e-12);
    }
    assert!((p.h0 - 0.2).abs() < 1e-12);
}

#[test]
fn model_fdr_matches_pyprophet() {
    let q = model_fdr(&[0.1, 0.3, 0.1, 0.5]);
    let want = [0.1, 0.5 / 3.0, 0.1, 0.25];
    for (a, b) in q.iter().zip(want) {
        assert!((a - b).abs() < 1e-12, "{q:?}");
    }
}

fn fixture() -> serde_json::Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/ipf_parity.json"
    );
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn floats(v: &serde_json::Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

/// 300 random PSMs scored by PyProphet's own `apply_bm` (log and linear space), generated by
/// `tests/fixtures/ipf_parity_fixture.py`.
#[test]
fn posterior_matches_pyprophet_apply_bm() {
    let f = fixture();
    let cases = f["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 300);
    for (k, c) in cases.iter().enumerate() {
        let n = c["n_forms"].as_u64().unwrap() as usize;
        let ev: Vec<Evidence> = c["evidence"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| Evidence {
                pep: e[0].as_f64().unwrap(),
                forms: e[1]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_u64().unwrap() as u32)
                    .collect(),
            })
            .collect();
        let p = posterior(c["psm_pep"].as_f64().unwrap(), n, &ev, 0.0).unwrap();
        let ours: Vec<f64> = p.forms.iter().copied().chain([p.h0]).collect();
        for space in ["posterior_log", "posterior_linear"] {
            let want = floats(&c[space]);
            assert_eq!(want.len(), ours.len(), "case {k}");
            for (a, b) in ours.iter().zip(&want) {
                assert!(
                    (a - b).abs() < 1e-9,
                    "case {k} {space}: ours {ours:?} pyprophet {want:?}"
                );
            }
        }
    }
}

#[test]
fn model_fdr_matches_pyprophet_compute_model_fdr() {
    let f = fixture();
    let peps = floats(&f["fdr"]["peps"]);
    let want = floats(&f["fdr"]["qvalues"]);
    let q = model_fdr(&peps);
    assert_eq!(q.len(), want.len());
    for (i, (a, b)) in q.iter().zip(&want).enumerate() {
        assert!(
            (a - b).abs() < 1e-12,
            "pep[{i}]={}: ours {a} pyprophet {b}",
            peps[i]
        );
    }
}

/// Modifications `0..n` of distinct mass, each movable without losses.
fn distinct_mods(n: usize) -> Vec<IpfMod> {
    (0..n)
        .map(|j| IpfMod {
            mass_delta: 10.0 + j as f64,
            neutral_losses: vec![],
            fixed: false,
            movable: true,
        })
        .collect()
}

fn alanines(n: usize, mods: &[(usize, u32)]) -> IpfPeptide {
    IpfPeptide {
        residues: (0..n)
            .map(|i| IpfResidue {
                residue: b'A',
                mass: residue_mass(b'A'),
                modification: mods.iter().find(|m| m.0 == i).map(|m| m.1),
            })
            .collect(),
    }
}

#[test]
fn exactly_the_cap_is_not_truncated() {
    let t = distinct_mods(11);
    let m = masses(&t);
    let mut mods = vec![(0, 0), (2, 1)];
    mods.extend((2..11).map(|j| (2 * j - 1, j as u32)));
    let input = alanines(21, &mods);
    let accepts = |j: u32, i: usize| match j {
        0 => i <= 2,
        1 => i == 2,
        _ => i == 2 * j as usize - 1 || i == 2 * j as usize,
    };
    let pl = Placements::new(&input, &m, |j, i| accepts(j, i).then_some(j));
    assert_eq!((pl.forms.len(), pl.truncated), (MAX_PLACEMENTS, false));
}

#[test]
fn identical_modifications_that_fill_their_sites_enumerate_fast() {
    let t = table();
    let m = masses(&t);
    let all: Vec<usize> = (0..40).collect();
    let input = pep(&"S".repeat(40), &all);
    let pl = placements(&input, &m);
    assert_eq!((pl.forms.len(), pl.truncated), (1, false));
}

#[test]
fn a_site_ion_holds_every_placement_within_tolerance_of_it() {
    let t: Vec<IpfMod> = [0.009, 0.018]
        .iter()
        .map(|&d| IpfMod {
            mass_delta: d,
            neutral_losses: vec![],
            fixed: false,
            movable: true,
        })
        .collect();
    let m = masses(&t);
    let form = |k: Option<u32>| IpfPeptide {
        residues: [100.0, 300.0]
            .iter()
            .enumerate()
            .map(|(i, &mass)| IpfResidue {
                residue: b'X',
                mass,
                modification: if i == 0 { k } else { None },
            })
            .collect(),
    };
    let forms = [form(None), form(Some(0)), form(Some(1))];
    let ions = site_ions(&forms, &m, 2, |_| 0.01);
    let b1 = |mz: f64| {
        let ion = ions.iter().find(|i| (i.mz - mz).abs() < 1e-9).unwrap();
        let mut f = ion.forms.clone();
        f.sort();
        f
    };
    assert_eq!(b1(100.0 + PROTON_DA), vec![0, 1]);
    assert_eq!(b1(100.018 + PROTON_DA), vec![1, 2]);
}

#[test]
fn a_zero_intensity_peak_does_not_match() {
    let t = table();
    let m = masses(&t);
    let pl = placements(&pep("ASATSK", &[1]), &m);
    let mz = site_ions(&pl.forms, &m, 2, tol)[0].mz;
    let peaks = [(mz, 0.0f32)];
    let e = psm_evidence(&peaks, &peak_tiers(&peaks), &pl, &m, 2, tol).unwrap();
    assert!(e.ions.iter().all(|i| !i.matched()));
}

#[test]
fn a_tier_is_below_tiers() {
    assert_eq!(Tier::new(TIERS - 1).map(Tier::get), Some(TIERS - 1));
    assert_eq!(Tier::new(TIERS), None);
}

#[test]
fn ion_evidence_overturns_a_prior_that_underflows() {
    let e: IpfEvidence<u32> = IpfEvidence {
        forms: vec![vec![1], vec![4]],
        form_scores: vec![0.0, -4000.0],
        ions: (0..100)
            .map(|_| IonMatch {
                forms: FormSet::from_indices(2, &[1]),
                tier: Tier::new(0),
                coelution: None,
                height: None,
            })
            .collect(),
        ..Default::default()
    };
    assert_eq!(placement_prior(&e)[1], 0.0);
    let model = IonPepModel {
        matched: [1e-6; TIERS as usize],
        unmatched: 0.5,
        coelution: vec![],
    };
    assert_eq!(localize(0.0, &e, &model).best, 1);
}

#[test]
fn no_posterior_without_likelihood() {
    let against = |f: u32| Evidence {
        pep: 0.0,
        forms: vec![f],
    };
    assert_eq!(posterior(0.0, 2, &[against(0), against(1)], 0.0), None);
    assert_eq!(posterior(0.2, 0, &[], 0.0), None);
}
