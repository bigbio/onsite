//! LucXor scoring of a PTM-table class (`lucxor::ptmbatch`) on synthetic acetyl-K spectra.

use std::collections::HashMap;

use onsite_core::chemistry::{residue_internal_mass, PeptideSequence, PROTON_MASS, WATER_MASS};
use onsite_core::localize::{
    add_lucxor_scores, run_localize_batch, LocalizeConfig, LucXorLocalization, LUCXOR_DELTA_SCORE,
    LUCXOR_GLOBAL_FLR_SCORE, LUCXOR_LOCAL_FLR_SCORE, LUCXOR_SITE_SCORE,
};
use onsite_core::lucxor::config::LucXorConfig;
use onsite_core::lucxor::ptmbatch::{run_lucxor_ptm_batch, PtmRuns};
use onsite_core::lucxor::LucXorRunStats;
use onsite_core::psm::{MetaValue, PsmRecord};
use onsite_core::ptm::{PtmRule, PtmTable};
use onsite_core::spectrum::{Peak, Spectrum};

const HEADER: &str = "unimod\tresidues\tdecoy\tlabile\tlosses\tdiagnostic\n";
/// Acetyl-K immonium ion and its ammonia-retaining form (m/z).
const ACETYL_K_DIAGNOSTIC_MZ: [f64; 2] = [126.0913, 143.1179];
const PLANTED: usize = 200;
const DEGRADED_EVERY: usize = 33;
const BODY: &[u8] = b"DEFHILNPQSTVWY";
/// N-terminal label of the labeled data, as a ProForma mass shift and in Da.
const LABEL_TAG: &str = "[+229.162932]-";
const LABEL_MASS: f64 = 229.162932;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn unit(&mut self) -> f64 {
        (self.next() % 1_000_000) as f64 / 1_000_000.0
    }
}

struct Case {
    residues: Vec<u8>,
    lysines: [usize; 3],
    alanine: usize,
    glycine: usize,
}

/// A peptide of 13 residues ending in R with three internal lysines at least two residues
/// apart, one alanine and one glycine; the other residues are drawn from [`BODY`].
fn random_case(rng: &mut Rng) -> Case {
    let n = 13usize;
    loop {
        let mut residues: Vec<u8> = (0..n).map(|_| BODY[rng.below(BODY.len())]).collect();
        residues[n - 1] = b'R';
        let mut lysines = [1 + rng.below(3), 0, 0];
        lysines[1] = lysines[0] + 2 + rng.below(3);
        lysines[2] = lysines[1] + 2 + rng.below(3);
        if lysines[2] > n - 2 {
            continue;
        }
        let free: Vec<usize> = (1..n - 1).filter(|i| !lysines.contains(i)).collect();
        let alanine = free[rng.below(free.len())];
        let rest: Vec<usize> = free.into_iter().filter(|&i| i != alanine).collect();
        let glycine = rest[rng.below(rest.len())];
        for &k in &lysines {
            residues[k] = b'K';
        }
        residues[alanine] = b'A';
        residues[glycine] = b'G';
        return Case {
            residues,
            lysines,
            alanine,
            glycine,
        };
    }
}

/// Singly charged b and y ions with `mass` on residue `site`, the acetyl-K diagnostic ions and
/// weak noise peaks. Ions `b_i`/`y_i` with `i` in `dropped` are left out.
fn spectrum(
    residues: &[u8],
    site: usize,
    mass: f64,
    dropped: std::ops::Range<usize>,
    scan: i32,
    rng: &mut Rng,
) -> Spectrum {
    spectrum_mods(residues, &[(site, mass)], 0.0, dropped, scan, rng)
}

/// [`spectrum`] with a mass shift on each `(residue, mass)` of `mods` and `nterm` Da on the
/// N terminus.
fn spectrum_mods(
    residues: &[u8],
    mods: &[(usize, f64)],
    nterm: f64,
    dropped: std::ops::Range<usize>,
    scan: i32,
    rng: &mut Rng,
) -> Spectrum {
    let masses: Vec<f64> = residues
        .iter()
        .enumerate()
        .map(|(i, &aa)| {
            let shift: f64 = mods.iter().filter(|m| m.0 == i).map(|m| m.1).sum();
            residue_internal_mass(aa).unwrap() + shift
        })
        .collect();
    let total: f64 = masses.iter().sum();
    let mut peaks = Vec::new();
    let mut prefix = 0.0;
    for (k, &m) in masses[..masses.len() - 1].iter().enumerate() {
        prefix += m;
        if dropped.contains(&(k + 1)) {
            continue;
        }
        for mz in [
            prefix + nterm + PROTON_MASS,
            total - prefix + WATER_MASS + PROTON_MASS,
        ] {
            peaks.push(Peak {
                mz: mz + (rng.unit() - 0.5) * 0.02,
                intensity: 1_000.0 + 9_000.0 * rng.unit(),
            });
        }
    }
    for mz in ACETYL_K_DIAGNOSTIC_MZ {
        peaks.push(Peak {
            mz,
            intensity: 3_000.0,
        });
    }
    for _ in 0..30 {
        peaks.push(Peak {
            mz: 150.0 + 1_200.0 * rng.unit(),
            intensity: 20.0 + 200.0 * rng.unit(),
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

fn psm(scan: i32, residues: &[u8], acetyl_at: usize) -> PsmRecord {
    psm_mods(scan, residues, &[(acetyl_at, "[UNIMOD:1]")])
}

/// A PSM whose peptidoform carries each `(residue, tag)` of `mods`.
fn psm_mods(scan: i32, residues: &[u8], mods: &[(usize, &str)]) -> PsmRecord {
    psm_labeled(scan, residues, mods, "")
}

/// [`psm_mods`] with `prefix` (an N-terminal modification) in front of the peptidoform.
fn psm_labeled(scan: i32, residues: &[u8], mods: &[(usize, &str)], prefix: &str) -> PsmRecord {
    let mut pf = String::from(prefix);
    for (i, &aa) in residues.iter().enumerate() {
        pf.push(aa as char);
        for (_, tag) in mods.iter().filter(|m| m.0 == i) {
            pf.push_str(tag);
        }
    }
    let seq = PeptideSequence::parse(&pf).unwrap();
    let mz = seq.precursor_mz(2).unwrap_or(f64::NAN);
    PsmRecord {
        row_index: scan as usize,
        sequence: seq.unmodified_string(),
        peptidoform: pf,
        modifications: Vec::new(),
        precursor_charge: 2,
        posterior_error_probability: 0.001,
        is_decoy: false,
        calculated_mz: mz,
        observed_mz: mz,
        reference_file_name: "synthetic.mzML".to_string(),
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

struct Data {
    psms: Vec<PsmRecord>,
    spectra: HashMap<i32, Spectrum>,
    /// 0-based acetyl site of the first [`PLANTED`] spectra.
    truth: Vec<usize>,
}

/// [`PLANTED`] acetyl-K PSMs whose search-engine site is the lysine after the true one, every
/// [`DEGRADED_EVERY`]-th one with the true site on the last lysine and the ions that separate
/// the lysines removed; then 20 PSMs whose spectra carry the acetyl mass on the alanine (10)
/// or the glycine (10).
fn data(mass: f64) -> Data {
    data_labeled(mass, "", 0.0)
}

/// [`data`] with the N-terminal modification `label_tag` of mass `label_mass` on every peptide.
fn data_labeled(mass: f64, label_tag: &str, label_mass: f64) -> Data {
    let mut rng = Rng(0x5eed_1234_abcd_0042);
    let mut out = Data {
        psms: Vec::new(),
        spectra: HashMap::new(),
        truth: Vec::new(),
    };
    for i in 0..PLANTED + 20 {
        let scan = i as i32 + 1;
        let case = random_case(&mut rng);
        let [k1, _, k3] = case.lysines;
        let (site, reported, dropped) = if i >= PLANTED {
            let off = if i < PLANTED + 10 {
                case.alanine
            } else {
                case.glycine
            };
            (off, k1, 0..0)
        } else if i % DEGRADED_EVERY == 0 {
            (k3, k1, k1 + 1..k3 + 1)
        } else {
            let t = rng.below(3);
            (case.lysines[t], case.lysines[(t + 1) % 3], 0..0)
        };
        if i < PLANTED {
            out.truth.push(site);
        }
        out.spectra.insert(
            scan,
            spectrum_mods(
                &case.residues,
                &[(site, mass)],
                label_mass,
                dropped,
                scan,
                &mut rng,
            ),
        );
        out.psms.push(psm_labeled(
            scan,
            &case.residues,
            &[(reported, "[UNIMOD:1]")],
            label_tag,
        ));
    }
    out
}

fn config(min_psms_model: usize) -> LucXorConfig {
    LucXorConfig {
        fragment_mass_tolerance: 0.05,
        min_num_psms_model: min_psms_model,
        ..Default::default()
    }
}

fn table_rule(decoy: &str) -> &'static PtmRule {
    let text = format!("{HEADER}1\tK\t{decoy}\t\t\tC7H11N1O1,C7H14N2O1\n");
    PtmTable::parse(&text).unwrap().leak().get(1).unwrap()
}

fn run(
    rule: &'static PtmRule,
    d: &Data,
    min: usize,
) -> (Vec<Vec<LucXorLocalization>>, LucXorRunStats) {
    run_lucxor_ptm_batch(
        &d.psms,
        |p| d.spectra.get(&p.scan),
        &[rule],
        "HCD",
        &config(min),
    )
    .unwrap()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

#[test]
fn recovers_planted_site() {
    let rule = table_rule("A");
    let d = data(rule.mass());
    let (out, stats) = run(rule, &d, 50);
    assert!(stats.skipped_classes.is_empty(), "{stats:?}");
    let mut correct = Vec::new();
    let mut wrong = Vec::new();
    for (i, &site) in d.truth.iter().enumerate() {
        let call = out[i].iter().find(|l| l.unimod == 1);
        match call {
            Some(l) if l.best_positions == vec![site + 1] => correct.push(l.delta),
            Some(l) => wrong.push(l.delta),
            None => wrong.push(f64::NEG_INFINITY),
        }
    }
    let accuracy = correct.len() as f64 / d.truth.len() as f64;
    assert!(accuracy >= 0.95, "accuracy {accuracy}, {stats:?}");
    assert!(
        !wrong.is_empty(),
        "the degraded spectra must give wrong calls"
    );
    assert!(
        median(correct.clone()) > median(wrong.clone()),
        "correct {correct:?} wrong {wrong:?}"
    );
}

#[test]
fn recovers_planted_site_with_an_n_terminal_label() {
    let rule = table_rule("A");
    let d = data_labeled(rule.mass(), LABEL_TAG, LABEL_MASS);
    let (out, stats) = run(rule, &d, 50);
    assert!(stats.skipped_classes.is_empty(), "{stats:?}");
    let correct = d
        .truth
        .iter()
        .enumerate()
        .filter(|(i, &site)| {
            out[*i]
                .iter()
                .any(|l| l.unimod == 1 && l.best_positions == vec![site + 1])
        })
        .count();
    let accuracy = correct as f64 / d.truth.len() as f64;
    assert!(accuracy >= 0.95, "accuracy {accuracy}, {stats:?}");
}

#[test]
fn too_few_psms_skips_class() {
    let rule = table_rule("A");
    let mut d = data(rule.mass());
    d.psms.truncate(10);
    let (out, stats) = run(rule, &d, 50);
    assert_eq!(stats.skipped_classes, vec![1], "{stats:?}");
    assert!(out.iter().all(Vec::is_empty));

    let (mut locs, _) = run_localize_batch(
        &d.psms,
        |p| d.spectra.get(&p.scan),
        &[rule],
        &LocalizeConfig::default(),
    );
    assert!(locs.iter().any(|l| !l.candidates.is_empty()));
    for (loc, lx) in locs.iter_mut().zip(out.iter()) {
        add_lucxor_scores(&mut loc.candidates, lx, &[rule]);
        for c in &loc.candidates {
            assert!(
                c.scores
                    .iter()
                    .all(|s| !s.score_name.starts_with("onsite_lucxor")),
                "{c:?}"
            );
        }
    }
}

#[test]
fn decoy_policy_changes_decoy_count() {
    let alanine = table_rule("A");
    let star = table_rule("*");
    let d = data(alanine.mass());
    let (ala_out, ala) = run(alanine, &d, 50);
    let (star_out, all) = run(star, &d, 50);
    assert!(
        all.decoy_permutations > ala.decoy_permutations,
        "{all:?} vs {ala:?}"
    );
    assert!(
        all.flr_decoy_count > ala.flr_decoy_count,
        "{all:?} vs {ala:?}"
    );
    for out in [&ala_out, &star_out] {
        let mut curve: Vec<(f64, f64, f64)> = out
            .iter()
            .flatten()
            .map(|l| (l.delta, l.global_flr, l.local_flr))
            .collect();
        assert!(curve.len() > PLANTED / 2);
        assert!(curve.iter().any(|c| c.1 < 1.0), "FLR was not estimated");
        curve.sort_by(|a, b| b.0.total_cmp(&a.0));
        for w in curve.windows(2) {
            assert!(
                w[1].1 >= w[0].1,
                "global FLR falls when the delta threshold is lowered: {w:?}"
            );
        }
    }
}

#[test]
fn lucxor_scores_are_attached_to_ambiguous_candidates() {
    let rule = table_rule("A");
    let d = data(rule.mass());
    let (out, _) = run(rule, &d, 50);
    let (mut locs, _) = run_localize_batch(
        &d.psms,
        |p| d.spectra.get(&p.scan),
        &[rule],
        &LocalizeConfig::default(),
    );
    let mut with_scores = 0usize;
    for (loc, lx) in locs.iter_mut().zip(out.iter()) {
        add_lucxor_scores(&mut loc.candidates, lx, &[rule]);
        for c in &loc.candidates {
            let names: Vec<&str> = c.scores.iter().map(|s| s.score_name.as_str()).collect();
            if lx.is_empty() {
                assert!(!names.iter().any(|n| n.starts_with("onsite_lucxor")));
                continue;
            }
            for name in [
                LUCXOR_DELTA_SCORE,
                LUCXOR_LOCAL_FLR_SCORE,
                LUCXOR_GLOBAL_FLR_SCORE,
                LUCXOR_SITE_SCORE,
            ] {
                assert!(names.contains(&name), "{name} missing on {c:?}");
            }
            with_scores += 1;
        }
    }
    assert!(with_scores > PLANTED);
}

#[test]
fn unambiguous_psms_stay_out_of_the_flr() {
    let rule = table_rule("A");
    let mut d = data(rule.mass());
    let ambiguous = d.psms.len();
    let single = b"PEPTLDEKLNGAR";
    let mut rng = Rng(7);
    for i in 0..30 {
        let scan = 10_000 + i;
        d.spectra
            .insert(scan, spectrum(single, 7, rule.mass(), 0..0, scan, &mut rng));
        d.psms.push(psm(scan, single, 7));
    }
    let (out, stats) = run(rule, &d, 50);
    assert!(out[ambiguous..].iter().all(Vec::is_empty));
    assert!(
        stats.flr_real_count + stats.flr_decoy_count <= ambiguous,
        "{stats:?}"
    );
}

#[test]
fn two_classes_in_one_run_keep_their_own_scores() {
    let table = PtmTable::embedded().unwrap();
    let acetyl = table.get(1).unwrap();
    let gg = table.get(121).unwrap();
    let mut rng = Rng(0x2c1a_55e5_0000_0121);
    let mut psms = Vec::new();
    let mut spectra = HashMap::new();
    let mut sites = Vec::new();
    for i in 0..84 {
        let scan = 20_000 + i;
        let case = random_case(&mut rng);
        let ks = case.lysines;
        let g = rng.below(3);
        let a = (g + 1 + rng.below(2)) % 3;
        let reported = 3 - g - a;
        let truth = [(ks[a], acetyl.mass()), (ks[g], gg.mass())];
        spectra.insert(
            scan,
            spectrum_mods(&case.residues, &truth, 0.0, 0..0, scan, &mut rng),
        );
        let mut tags = vec![(ks[reported], "[UNIMOD:1]"), (ks[g], "[UNIMOD:121]")];
        match i {
            80..=82 => tags.push((0, "[Foobar]")),
            83 => tags.push((0, "[UNIMOD:2200]")),
            _ => {}
        }
        psms.push(psm_mods(scan, &case.residues, &tags));
        sites.push((ks[a] + 1, ks[g] + 1, ks[reported] + 1));
    }
    let rules = [acetyl, gg];
    let (out, stats) =
        run_lucxor_ptm_batch(&psms, |p| spectra.get(&p.scan), &rules, "HCD", &config(20)).unwrap();
    assert!(stats.skipped_classes.is_empty(), "{stats:?}");
    assert_eq!(stats.unresolved_mods, 4, "{stats:?}");
    assert_eq!(stats.unresolved_mod_names.len(), 2, "{stats:?}");
    assert!(stats.unresolved_mod_names.contains(&"Foobar".to_string()));

    let mut acetyl_correct = 0usize;
    for (lxs, &(acetyl_site, gg_site, reported)) in out.iter().zip(sites.iter()) {
        for lx in lxs {
            let fixed = if lx.unimod == 1 { gg_site } else { reported };
            assert!(!lx.best_positions.contains(&fixed), "{lx:?}");
            assert!(!lx.site_scores.contains_key(&fixed), "{lx:?}");
            if lx.unimod == 1 && lx.best_positions == vec![acetyl_site] {
                acetyl_correct += 1;
            }
        }
    }
    let both = out[..80].iter().filter(|l| l.len() == 2).count();
    assert!(both >= 70, "{both} of 80 PSMs scored for both classes");
    assert!(
        acetyl_correct >= 70,
        "{acetyl_correct} acetyl sites recovered"
    );

    let (mut locs, _) = run_localize_batch(
        &psms,
        |p| spectra.get(&p.scan),
        &rules,
        &LocalizeConfig::default(),
    );
    for (loc, lxs) in locs.iter_mut().zip(out.iter()) {
        add_lucxor_scores(&mut loc.candidates, lxs, &rules);
        for c in &loc.candidates {
            let deltas: Vec<f64> = c
                .scores
                .iter()
                .filter(|s| s.score_name == LUCXOR_DELTA_SCORE)
                .map(|s| s.score_value)
                .collect();
            let class = rules
                .iter()
                .find(|r| c.accession.as_deref() == Some(r.accession.as_str()))
                .unwrap();
            match lxs.iter().find(|l| l.unimod == class.unimod) {
                Some(lx) => assert_eq!(deltas, vec![lx.delta], "{c:?}"),
                None => assert!(deltas.is_empty(), "{c:?}"),
            }
        }
    }
}

/// Peptides of 12 residues ending in two lysines with the acetyl on the last one. The b ion that
/// ends before the last lysine is removed from every spectrum, so only y1 tells the two
/// placements apart. Every third search-engine site is the lysine before the true one.
fn y1_data(mass: f64) -> Data {
    let mut rng = Rng(0x0071_1d00_0001);
    let n = 12usize;
    let mut out = Data {
        psms: Vec::new(),
        spectra: HashMap::new(),
        truth: Vec::new(),
    };
    for i in 0..120 {
        let scan = 30_000 + i;
        let mut residues: Vec<u8> = (0..n).map(|_| BODY[rng.below(BODY.len())]).collect();
        residues[n - 2] = b'K';
        residues[n - 1] = b'K';
        let mut s = spectrum(&residues, n - 1, mass, 0..0, scan, &mut rng);
        let b_before_last: f64 = residues[..n - 1]
            .iter()
            .map(|&aa| residue_internal_mass(aa).unwrap())
            .sum::<f64>()
            + PROTON_MASS;
        s.peaks.retain(|p| (p.mz - b_before_last).abs() > 0.1);
        out.spectra.insert(scan, s);
        let reported = if i % 3 == 0 { n - 2 } else { n - 1 };
        out.psms.push(psm(scan, &residues, reported));
        out.truth.push(n - 1);
    }
    out
}

#[test]
fn y1_places_the_modification_between_the_last_two_residues() {
    let rule = table_rule("A");
    let d = y1_data(rule.mass());
    let (out, stats) = run(rule, &d, 50);
    assert!(stats.skipped_classes.is_empty(), "{stats:?}");
    let moved: Vec<usize> = (0..d.psms.len()).filter(|i| i % 3 == 0).collect();
    let correct = moved
        .iter()
        .filter(|&&i| {
            out[i]
                .iter()
                .any(|l| l.unimod == 1 && l.best_positions == vec![d.truth[i] + 1])
        })
        .count();
    assert!(
        correct as f64 >= 0.95 * moved.len() as f64,
        "{correct} of {} PSMs placed on the last residue, {stats:?}",
        moved.len()
    );
}

fn flrs(out: &[Vec<LucXorLocalization>]) -> Vec<(Vec<usize>, f64, f64, f64)> {
    out.iter()
        .flatten()
        .map(|l| (l.best_positions.clone(), l.delta, l.global_flr, l.local_flr))
        .collect()
}

#[test]
fn a_run_without_decoys_takes_the_flr_pooled_over_runs() {
    let rule = table_rule("A");
    let full = data(rule.mass());
    let mut few = Data {
        psms: Vec::new(),
        spectra: full.spectra.clone(),
        truth: Vec::new(),
    };
    few.psms = full
        .psms
        .iter()
        .enumerate()
        .filter(|(i, _)| *i > 0 && *i < 90 && i % DEGRADED_EVERY != 0)
        .map(|(_, p)| p.clone())
        .collect();
    let (alone, alone_stats) = run(rule, &few, 20);
    assert!(alone_stats.flr_decoy_count < 2, "{alone_stats:?}");
    assert!(flrs(&alone).iter().all(|f| f.2 == 1.0 && f.3 == 1.0));
    let (full_alone, full_stats) = run(rule, &full, 20);
    assert!(full_stats.flr_decoy_count >= 2, "{full_stats:?}");

    let rules = [rule];
    let cfg = config(20);
    let mut runs = PtmRuns::new(&rules, "HCD", &cfg);
    runs.add_run(&full.psms, |p| full.spectra.get(&p.scan))
        .unwrap();
    runs.add_run(&few.psms, |p| few.spectra.get(&p.scan))
        .unwrap();
    let pooled = runs.finish();
    assert_eq!(pooled.len(), 2);
    assert_eq!(flrs(&pooled[0].0), flrs(&full_alone));
    let (few_pooled, few_stats) = &pooled[1];
    assert_eq!(few_stats.flr_decoy_count, alone_stats.flr_decoy_count);
    let before = flrs(&alone);
    let after = flrs(few_pooled);
    assert_eq!(before.len(), after.len());
    for (b, a) in before.iter().zip(after.iter()) {
        assert_eq!((&b.0, b.1), (&a.0, a.1), "the localization is unchanged");
    }
    assert!(
        after.iter().any(|f| f.2 < 1.0),
        "the pooled FLR gives the run an estimate"
    );
}

#[test]
fn one_run_through_the_pool_is_the_run_alone() {
    let rule = table_rule("A");
    let d = data(rule.mass());
    let (alone, _) = run(rule, &d, 50);
    let rules = [rule];
    let cfg = config(50);
    let mut runs = PtmRuns::new(&rules, "HCD", &cfg);
    runs.add_run(&d.psms, |p| d.spectra.get(&p.scan)).unwrap();
    let mut pooled = runs.finish();
    assert_eq!(pooled.len(), 1);
    assert_eq!(flrs(&pooled.remove(0).0), flrs(&alone));
}
