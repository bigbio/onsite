//! LucXor label-swap scoring: acetyl-K on TMTpro-labelled synthetic spectra, where the acetyl
//! replaces the label of its lysine.

use std::collections::HashMap;

use onsite_core::chemistry::{
    residue_internal_mass, ModDb, PeptideSequence, PROTON_MASS, WATER_MASS,
};
use onsite_core::lucxor::config::LucXorConfig;
use onsite_core::lucxor::ptmbatch::run_lucxor_ptm_batch;
use onsite_core::lucxor::run_lucxor_target_batch;
use onsite_core::lucxor::target::LucXorTarget;
use onsite_core::psm::{MetaValue, PsmRecord};
use onsite_core::ptm::{is_label, PtmRule, PtmTable};
use onsite_core::spectrum::{Peak, Spectrum};

const PSMS: usize = 200;
const BODY: &[u8] = b"DEFHILNPQSTVWY";
const LABEL_TAG: &str = "[UNIMOD:2016]";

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

fn rule() -> &'static PtmRule {
    PtmTable::embedded().unwrap().get(1).unwrap()
}

fn label_mass() -> f64 {
    ModDb::global()
        .diff_mono_mass("UNIMOD:2016", Some('K'))
        .unwrap()
}

struct Case {
    residues: Vec<u8>,
    lysines: [usize; 2],
}

fn random_case(rng: &mut Rng) -> Case {
    let n = 13usize;
    let mut residues: Vec<u8> = (0..n).map(|_| BODY[rng.below(BODY.len())]).collect();
    residues[n - 1] = b'R';
    let first = 1 + rng.below(4);
    let second = first + 2 + rng.below(4);
    residues[first] = b'K';
    residues[second] = b'K';
    Case {
        residues,
        lysines: [first, second],
    }
}

/// Peptidoform with acetyl at `acetyl` and, when `labelled`, the label on the N terminus and on
/// the other lysine.
fn peptidoform(case: &Case, acetyl: usize, labelled: bool) -> String {
    let mut pf = String::new();
    if labelled {
        pf.push_str(LABEL_TAG);
        pf.push('-');
    }
    for (i, &aa) in case.residues.iter().enumerate() {
        pf.push(aa as char);
        if i == acetyl {
            pf.push_str("[UNIMOD:1]");
        } else if labelled && case.lysines.contains(&i) {
            pf.push_str(LABEL_TAG);
        }
    }
    pf
}

/// Singly charged b and y ions of the isomer with acetyl at `acetyl`, plus weak noise.
fn spectrum(case: &Case, acetyl: usize, labelled: bool, scan: i32, rng: &mut Rng) -> Spectrum {
    let label = if labelled { label_mass() } else { 0.0 };
    let masses: Vec<f64> = case
        .residues
        .iter()
        .enumerate()
        .map(|(i, &aa)| {
            let shift = if i == acetyl {
                rule().mass()
            } else if case.lysines.contains(&i) {
                label
            } else {
                0.0
            };
            residue_internal_mass(aa).unwrap() + shift
        })
        .collect();
    let total: f64 = masses.iter().sum();
    let mut peaks = Vec::new();
    let mut prefix = 0.0;
    for &m in &masses[..masses.len() - 1] {
        prefix += m;
        for mz in [
            prefix + label + PROTON_MASS,
            total - prefix + WATER_MASS + PROTON_MASS,
        ] {
            peaks.push(Peak {
                mz: mz + (rng.unit() - 0.5) * 0.02,
                intensity: 1_000.0 + 9_000.0 * rng.unit(),
            });
        }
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

fn psm(scan: i32, pf: String) -> PsmRecord {
    PsmRecord {
        row_index: scan as usize,
        sequence: String::new(),
        peptidoform: pf,
        modifications: Vec::new(),
        precursor_charge: 2,
        posterior_error_probability: 0.001,
        is_decoy: false,
        calculated_mz: 0.0,
        observed_mz: 0.0,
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
    /// Peptidoform of the isomer each spectrum was built from.
    truth: Vec<String>,
    /// 0-based acetyl residue of that isomer.
    sites: Vec<usize>,
}

/// [`PSMS`] two-lysine peptides; the reported isomer is the true one for every second PSM and
/// the other one otherwise.
fn data(labelled: bool) -> Data {
    let mut rng = Rng(0x5eed_5a9b_0000_2016);
    let mut out = Data {
        psms: Vec::new(),
        spectra: HashMap::new(),
        truth: Vec::new(),
        sites: Vec::new(),
    };
    for i in 0..PSMS {
        let scan = i as i32 + 1;
        let case = random_case(&mut rng);
        let t = rng.below(2);
        let site = case.lysines[t];
        let reported = if i % 2 == 0 {
            site
        } else {
            case.lysines[1 - t]
        };
        out.spectra
            .insert(scan, spectrum(&case, site, labelled, scan, &mut rng));
        out.psms
            .push(psm(scan, peptidoform(&case, reported, labelled)));
        out.truth.push(peptidoform(&case, site, labelled));
        out.sites.push(site);
    }
    out
}

fn config() -> LucXorConfig {
    LucXorConfig {
        fragment_mass_tolerance: 0.05,
        min_num_psms_model: 50,
        ..Default::default()
    }
}

fn canonical(pf: &str) -> String {
    PeptideSequence::parse(pf)
        .unwrap()
        .to_proforma_unimod()
        .to_ascii_uppercase()
}

#[test]
fn the_label_is_recognised_by_accession() {
    let seq = PeptideSequence::parse("[UNIMOD:2016]-AK[UNIMOD:2016]K[UNIMOD:1]R").unwrap();
    assert!(seq.residue_mods[1].iter().all(is_label));
    assert!(seq.residue_mods[2].iter().all(|m| !is_label(m)));
}

#[test]
fn lucxor_localizes_acetyl_on_labelled_lysines() {
    let d = data(true);
    let (out, stats) = run_lucxor_ptm_batch(
        &d.psms,
        |p| d.spectra.get(&p.scan),
        &[rule()],
        "HCD",
        &config(),
    )
    .unwrap();
    assert!(stats.skipped_classes.is_empty(), "{stats:?}");
    assert_eq!(stats.label_swapped, PSMS, "{stats:?}");
    let correct = d
        .sites
        .iter()
        .enumerate()
        .filter(|(i, &site)| {
            out[*i]
                .iter()
                .any(|l| l.unimod == 1 && l.best_positions == vec![site + 1])
        })
        .count();
    let accuracy = correct as f64 / PSMS as f64;
    assert!(accuracy >= 0.95, "accuracy {accuracy}, {stats:?}");
    assert!(out
        .iter()
        .all(|l| l.iter().all(|x| x.site_scores.len() == 2)));
}

#[test]
fn the_localized_peptidoform_keeps_the_label_on_the_vacated_lysine() {
    let mut d = data(true);
    let target = LucXorTarget::from_rule(rule(), "HCD");
    let stats = run_lucxor_target_batch(
        &mut d.psms,
        |p| d.spectra.get(&p.scan),
        &target,
        &config(),
    )
    .unwrap();
    assert_eq!(stats.label_swapped, PSMS, "{stats:?}");
    let correct = d
        .psms
        .iter()
        .zip(d.truth.iter())
        .filter(|(p, truth)| p.peptidoform == canonical(truth))
        .count();
    let accuracy = correct as f64 / PSMS as f64;
    assert!(accuracy >= 0.95, "accuracy {accuracy}, {stats:?}");
    for p in &d.psms {
        let labels = PeptideSequence::parse(&p.peptidoform)
            .unwrap()
            .residue_mods
            .iter()
            .flatten()
            .filter(|m| is_label(m))
            .count();
        assert_eq!(labels, 1, "{}", p.peptidoform);
    }
}

#[test]
fn without_a_label_nothing_is_swapped() {
    let d = data(false);
    let (out, stats) = run_lucxor_ptm_batch(
        &d.psms,
        |p| d.spectra.get(&p.scan),
        &[rule()],
        "HCD",
        &config(),
    )
    .unwrap();
    assert_eq!(stats.label_swapped, 0, "{stats:?}");
    let correct = d
        .sites
        .iter()
        .enumerate()
        .filter(|(i, &site)| {
            out[*i]
                .iter()
                .any(|l| l.unimod == 1 && l.best_positions == vec![site + 1])
        })
        .count();
    assert!(correct as f64 / PSMS as f64 >= 0.95, "{stats:?}");
}
