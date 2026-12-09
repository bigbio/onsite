//! Fitting of the LucXor model per charge state and its pooled fallback.

use onsite_core::chemistry::{residue_internal_mass, PeptideSequence, PROTON_MASS, WATER_MASS};
use onsite_core::lucxor::config::{FragmentMethod, LucXorConfig};
use onsite_core::lucxor::models::{LucXorModel, TrainingSample};
use onsite_core::lucxor::spectrum::LucXorSpectrum;
use onsite_core::spectrum::{Peak, Spectrum};

const PEPTIDES: [&str; 5] = [
    "PEPTIDEK",
    "LGEYGFQNAR",
    "AEFVEVTK",
    "HPDYSVVLLLR",
    "YLYEIAR",
];

struct Psm {
    sequence: PeptideSequence,
    charge: i32,
    spectrum: LucXorSpectrum,
}

fn psm(i: usize, charge: i32) -> Psm {
    let text = PEPTIDES[i % PEPTIDES.len()];
    let sequence = PeptideSequence::parse(text).unwrap();
    let masses: Vec<f64> = text
        .bytes()
        .map(|aa| residue_internal_mass(aa).unwrap())
        .collect();
    let total: f64 = masses.iter().sum();
    let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ (i as u64 + 1).wrapping_mul(0x2545_f491_4f6c_dd1d);
    let mut unit = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % 1_000_000) as f64 / 1_000_000.0
    };
    let mut peaks = Vec::new();
    let mut prefix = 0.0;
    for &m in &masses[..masses.len() - 1] {
        prefix += m;
        for mz in [
            prefix + PROTON_MASS,
            total - prefix + WATER_MASS + PROTON_MASS,
        ] {
            peaks.push(Peak {
                mz: mz + (unit() - 0.5) * 0.02,
                intensity: 1_000.0 + 9_000.0 * unit(),
            });
        }
    }
    for _ in 0..40 {
        peaks.push(Peak {
            mz: 150.0 + 1_000.0 * unit(),
            intensity: 20.0 + 200.0 * unit(),
        });
    }
    peaks.sort_by(|a, b| a.mz.total_cmp(&b.mz));
    let spectrum = Spectrum {
        native_id: format!("scan={i}"),
        scan: Some(i as i32),
        ms_level: 2,
        rt: 100.0,
        precursor_mz: None,
        precursor_charge: Some(charge),
        peaks,
    };
    Psm {
        sequence,
        charge,
        spectrum: LucXorSpectrum::from_spectrum(&spectrum),
    }
}

/// `counts` PSMs for each `(charge, count)`.
fn psms(counts: &[(i32, usize)]) -> Vec<Psm> {
    let mut out = Vec::new();
    for &(charge, n) in counts {
        for _ in 0..n {
            out.push(psm(out.len(), charge));
        }
    }
    out
}

fn build(psms: &[Psm], min: usize, disable_split: bool) -> Result<LucXorModel, String> {
    let samples: Vec<TrainingSample<'_>> = psms
        .iter()
        .map(|p| TrainingSample {
            sequence: &p.sequence,
            charge: p.charge,
            spectrum: &p.spectrum,
            terminal_mods: false,
        })
        .collect();
    let config = LucXorConfig {
        fragment_method: FragmentMethod::Hcd,
        fragment_mass_tolerance: 0.05,
        min_num_psms_model: min,
        disable_split_by_charge: disable_split,
        pool_when_no_charge_model: true,
        ..Default::default()
    };
    LucXorModel::build(&samples, &config)
}

#[test]
fn charge_states_with_enough_psms_get_their_own_model() {
    let data = psms(&[(2, 30), (3, 30), (4, 30)]);
    let model = build(&data, 25, false).unwrap();
    assert!(model.global_model.is_none());
    assert_eq!(
        model.charge_models.keys().copied().collect::<Vec<_>>(),
        vec![2, 3, 4]
    );
}

#[test]
fn small_charge_states_use_the_nearest_model() {
    let data = psms(&[(2, 60), (3, 10)]);
    let model = build(&data, 50, false).unwrap();
    assert!(model.global_model.is_none());
    assert_eq!(
        model.charge_models.keys().copied().collect::<Vec<_>>(),
        vec![2]
    );
    assert!(model.get_charge_model(3).is_some());
}

#[test]
fn one_pooled_model_when_no_charge_state_has_enough_psms() {
    let data = psms(&[(2, 20), (3, 20), (4, 20)]);
    let model = build(&data, 50, false).unwrap();
    assert!(model.global_model.is_some());
    assert!(model.charge_models.is_empty());
    for charge in 2..=4 {
        assert!(model.get_charge_model(charge).is_some());
    }
}

#[test]
fn without_pooling_no_charge_model_is_an_error() {
    let data = psms(&[(2, 20), (3, 20), (4, 20)]);
    let samples: Vec<TrainingSample<'_>> = data
        .iter()
        .map(|p| TrainingSample {
            sequence: &p.sequence,
            charge: p.charge,
            spectrum: &p.spectrum,
            terminal_mods: false,
        })
        .collect();
    let config = LucXorConfig {
        fragment_method: FragmentMethod::Hcd,
        fragment_mass_tolerance: 0.05,
        min_num_psms_model: 50,
        ..Default::default()
    };
    let err = LucXorModel::build(&samples, &config).err().unwrap();
    assert!(err.contains("No charge states have sufficient"), "{err}");
}

#[test]
fn disabling_the_split_pools_every_charge_state() {
    let data = psms(&[(2, 30), (3, 30), (4, 30)]);
    let model = build(&data, 25, true).unwrap();
    assert!(model.global_model.is_some());
    assert!(model.charge_models.is_empty());
}

#[test]
fn too_few_psms_in_total_is_an_error() {
    let data = psms(&[(2, 20), (3, 20)]);
    for disable_split in [false, true] {
        let err = build(&data, 50, disable_split).err().unwrap();
        assert!(err.contains("need at least 50, actual 40"), "{err}");
    }
}

#[test]
fn charges_outside_the_modelled_range_do_not_count() {
    let data = psms(&[(1, 30), (2, 20)]);
    let err = build(&data, 25, false).err().unwrap();
    assert!(err.contains("actual 20"), "{err}");
}
