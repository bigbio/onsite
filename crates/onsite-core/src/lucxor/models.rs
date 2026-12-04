//! CID (parametric Gaussian) and HCD (non-parametric KDE) scoring models for LucXor.

use std::collections::{BTreeMap, HashMap, HashSet};

use rayon::prelude::*;

use crate::chemistry::PeptideSequence;
use crate::lucxor::config::{FragmentMethod, LucXorConfig, SimpleRng, TINY_NUM};
use crate::lucxor::spectrum::LucXorSpectrum;
use crate::spectrum::{generate_theoretical_spectrum, IonSeries, TheoSpecConfig};

const NORMAL_CONSTANT: f64 = 0.3989422804014327; // 1 / sqrt(2 * pi)
const CID_ADJUST: f64 = 16.0 / 25.0;
const HCD_NTICK: usize = 2000;

#[derive(Debug, Clone)]
pub struct ModelPeak {
    pub norm_intensity: f64,
    pub mass_diff: f64,
    pub ion_type: u8, // b'b', b'y', or b'n' (unmatched noise)
}

#[derive(Debug, Clone)]
pub struct CidChargeModel {
    pub charge_state: i32,
    pub num_psm: usize,
    pub mu_int_b: f64,
    pub mu_int_y: f64,
    pub mu_int_u: f64,
    pub var_int_b: f64,
    pub var_int_y: f64,
    pub var_int_u: f64,
    pub mu_dist_b: f64,
    pub mu_dist_y: f64,
    pub var_dist_b: f64,
    pub var_dist_y: f64,
}

impl CidChargeModel {
    pub fn fit(
        charge_state: i32,
        num_psm: usize,
        peaks: &[ModelPeak],
        rng: &mut SimpleRng,
    ) -> Self {
        let mut b_int = Vec::new();
        let mut b_dist = Vec::new();
        let mut y_int = Vec::new();
        let mut y_dist = Vec::new();
        let mut u_int_all = Vec::new();

        for p in peaks {
            if !p.norm_intensity.is_finite() {
                continue;
            }
            match p.ion_type {
                b'b' => {
                    b_int.push(p.norm_intensity);
                    if p.mass_diff.is_finite() {
                        b_dist.push(p.mass_diff);
                    }
                }
                b'y' => {
                    y_int.push(p.norm_intensity);
                    if p.mass_diff.is_finite() {
                        y_dist.push(p.mass_diff);
                    }
                }
                _ => {
                    u_int_all.push(p.norm_intensity);
                }
            }
        }

        let nb = b_int.len();
        let ny = y_int.len();
        let nu = u_int_all.len();
        let limit_n = (nb + ny + 50_000).min(nu);
        let u_int: Vec<f64> = if limit_n < nu {
            rng.sample_indices(nu, limit_n)
                .into_iter()
                .map(|i| u_int_all[i])
                .collect()
        } else {
            u_int_all
        };

        let mu_int_b = mean(&b_int);
        let mu_int_y = mean(&y_int);
        let mu_int_u = mean(&u_int);
        let mu_dist_b = mean(&b_dist);
        let mu_dist_y = mean(&y_dist);

        let var_int_b = sample_var(&b_int, mu_int_b);
        let var_int_y = sample_var(&y_int, mu_int_y);
        let var_int_u = sample_var(&u_int, mu_int_u);
        let var_dist_b = sample_var(&b_dist, mu_dist_b) * CID_ADJUST;
        let var_dist_y = sample_var(&y_dist, mu_dist_y) * CID_ADJUST;

        Self {
            charge_state,
            num_psm,
            mu_int_b,
            mu_int_y,
            mu_int_u,
            var_int_b,
            var_int_y,
            var_int_u,
            mu_dist_b,
            mu_dist_y,
            var_dist_b,
            var_dist_y,
        }
    }

    #[inline]
    pub fn log_density_int(&self, ion_type: u8, x: f64) -> f64 {
        let (mu, var) = match ion_type {
            b'b' => (self.mu_int_b, self.var_int_b),
            b'y' => (self.mu_int_y, self.var_int_y),
            b'n' => (self.mu_int_u, self.var_int_u),
            _ => return f64::NEG_INFINITY,
        };
        if var <= 0.0 {
            return f64::NEG_INFINITY;
        }
        let d = x - mu;
        -0.5 * (2.0 * std::f64::consts::PI * var).ln() - 0.5 * (d * d) / var
    }

    #[inline]
    pub fn log_density_dist(&self, x: f64) -> f64 {
        let var = self.var_dist_b;
        if var <= 0.0 {
            return f64::NEG_INFINITY;
        }
        -0.5 * (2.0 * std::f64::consts::PI * var).ln() - 0.5 * (x * x) / var
    }
}

#[derive(Debug, Clone)]
pub struct KdeTable {
    pub ticks: Vec<f64>,
    pub density: Vec<f64>,
    pub bw: f64,
}

impl KdeTable {
    pub fn fit(values: &[f64], variance: f64, bw_scale: f64, ntick: usize) -> Option<Self> {
        let finite_vals: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
        let n = finite_vals.len();
        if n == 0 || ntick == 0 {
            return None;
        }
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for &v in &finite_vals {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
        let padding = 0.1;
        min_v = if min_v < 0.0 {
            min_v + min_v * padding
        } else {
            min_v - min_v * padding
        };
        max_v = if max_v < 0.0 {
            max_v - max_v * padding
        } else {
            max_v + max_v * padding
        };
        if (max_v - min_v).abs() < 1e-12 {
            min_v -= 1e-3;
            max_v += 1e-3;
        }

        let ticks = linspace(min_v, max_v, ntick);
        let sigma = if variance.is_finite() {
            variance.max(0.0).sqrt()
        } else {
            0.0
        };
        let mut bw = (1.06 * (sigma / (n as f64).powf(0.2))) * bw_scale;
        if (bw <= 0.0 || !bw.is_finite()) && n >= 2 {
            bw = 1e-4;
        }
        if bw <= 0.0 || !bw.is_finite() {
            return Some(Self {
                ticks,
                density: vec![TINY_NUM; ntick],
                bw: 0.0,
            });
        }

        let inv_bw = 1.0 / bw;
        let norm = NORMAL_CONSTANT / ((n as f64) * bw);

        let density: Vec<f64> = ticks
            .par_iter()
            .map(|&t| {
                let mut sum = 0.0f64;
                for &v in &finite_vals {
                    let u = (t - v) * inv_bw;
                    sum += (-0.5 * u * u).exp();
                }
                (sum * norm).max(TINY_NUM)
            })
            .collect();

        Some(Self { ticks, density, bw })
    }

    #[inline]
    pub fn log_density(&self, x: f64) -> f64 {
        if self.ticks.is_empty() || !x.is_finite() {
            return f64::NEG_INFINITY;
        }
        let val = if self.ticks.len() == 1 || x <= self.ticks[0] {
            self.density[0]
        } else if x >= self.ticks[self.ticks.len() - 1] {
            self.density[self.density.len() - 1]
        } else {
            let idx = self
                .ticks
                .partition_point(|&t| t <= x)
                .saturating_sub(1)
                .min(self.ticks.len() - 2);
            let a = self.ticks[idx];
            let b = self.ticks[idx + 1];
            if b > a {
                let w = (x - a) / (b - a);
                self.density[idx] * (1.0 - w) + self.density[idx + 1] * w
            } else {
                self.density[idx]
            }
        };
        if val > 0.0 {
            val.ln()
        } else {
            f64::NEG_INFINITY
        }
    }
}

#[derive(Debug, Clone)]
pub struct HcdChargeModel {
    pub charge_state: i32,
    pub num_psm: usize,
    pub kde_b: Option<KdeTable>,
    pub kde_y: Option<KdeTable>,
    pub kde_n: Option<KdeTable>,
    pub kde_dist: Option<KdeTable>,
}

impl HcdChargeModel {
    pub fn fit(
        charge_state: i32,
        num_psm: usize,
        peaks: &[ModelPeak],
        rng: &mut SimpleRng,
    ) -> Self {
        let mut b_int = Vec::new();
        let mut y_int = Vec::new();
        let mut pos_dist = Vec::new();
        let mut n_int_all = Vec::new();

        for p in peaks {
            if !p.norm_intensity.is_finite() {
                continue;
            }
            match p.ion_type {
                b'b' => {
                    b_int.push(p.norm_intensity);
                    if p.mass_diff.is_finite() {
                        pos_dist.push(p.mass_diff);
                    }
                }
                b'y' => {
                    y_int.push(p.norm_intensity);
                    if p.mass_diff.is_finite() {
                        pos_dist.push(p.mass_diff);
                    }
                }
                _ => {
                    n_int_all.push(p.norm_intensity);
                }
            }
        }

        let n_total = n_int_all.len();
        let limit_n = (b_int.len() + y_int.len() + 50_000).min(n_total);
        let n_int: Vec<f64> = if limit_n < n_total {
            rng.sample_indices(n_total, limit_n)
                .into_iter()
                .map(|i| n_int_all[i])
                .collect()
        } else {
            n_int_all
        };

        let var_b = sample_var(&b_int, mean(&b_int));
        let var_y = sample_var(&y_int, mean(&y_int));
        let var_n = sample_var(&n_int, mean(&n_int));
        let var_d = sample_var(&pos_dist, mean(&pos_dist));

        let kde_b = KdeTable::fit(&b_int, var_b, 0.5, HCD_NTICK);
        let kde_y = KdeTable::fit(&y_int, var_y, 0.5, HCD_NTICK);
        let kde_n = KdeTable::fit(&n_int, var_n, 0.5, HCD_NTICK);
        let kde_dist = KdeTable::fit(&pos_dist, var_d, 0.1, HCD_NTICK);

        Self {
            charge_state,
            num_psm,
            kde_b,
            kde_y,
            kde_n,
            kde_dist,
        }
    }

    #[inline]
    pub fn log_density_int(&self, ion_type: u8, x: f64) -> f64 {
        let tbl = match ion_type {
            b'b' => self.kde_b.as_ref(),
            b'y' => self.kde_y.as_ref(),
            b'n' => self.kde_n.as_ref(),
            _ => None,
        };
        tbl.map_or(f64::NEG_INFINITY, |t| t.log_density(x))
    }

    #[inline]
    pub fn log_density_dist(&self, x: f64) -> f64 {
        self.kde_dist
            .as_ref()
            .map_or(f64::NEG_INFINITY, |t| t.log_density(x))
    }
}

#[derive(Debug, Clone)]
pub enum ChargeModel {
    Cid(CidChargeModel),
    Hcd(HcdChargeModel),
}

impl ChargeModel {
    #[inline]
    pub fn log_density_int(&self, ion_type: u8, x: f64) -> f64 {
        match self {
            ChargeModel::Cid(m) => m.log_density_int(ion_type, x),
            ChargeModel::Hcd(m) => m.log_density_int(ion_type, x),
        }
    }

    #[inline]
    pub fn log_density_dist(&self, x: f64) -> f64 {
        match self {
            ChargeModel::Cid(m) => m.log_density_dist(x),
            ChargeModel::Hcd(m) => m.log_density_dist(x),
        }
    }
}

#[derive(Debug, Clone)]
pub struct LucXorModel {
    pub method: FragmentMethod,
    pub global_model: Option<ChargeModel>,
    pub charge_models: BTreeMap<i32, ChargeModel>,
}

pub struct TrainingSample<'a> {
    pub sequence: &'a PeptideSequence,
    pub charge: i32,
    pub spectrum: &'a LucXorSpectrum,
}

impl LucXorModel {
    /// Train CID or HCD models per charge state (or a single global model when `disable_split_by_charge`).
    pub fn build(samples: &[TrainingSample<'_>], config: &LucXorConfig) -> Result<Self, String> {
        let max_z = config.max_charge_state.max(2);
        let valid_samples: Vec<&TrainingSample<'_>> = samples
            .iter()
            .filter(|s| s.charge >= 2 && s.charge <= max_z)
            .collect();

        if valid_samples.len() < config.min_num_psms_model {
            return Err(format!(
                "Insufficient high-scoring PSMs for model training (need at least {}, actual {})",
                config.min_num_psms_model,
                valid_samples.len()
            ));
        }

        let mut rng = SimpleRng::new(config.seed);

        if config.disable_split_by_charge {
            let per_psm_peaks: Vec<Vec<ModelPeak>> = valid_samples
                .par_iter()
                .map(|sample| collect_training_peaks(sample, config))
                .collect();
            let contributors = per_psm_peaks.iter().filter(|v| !v.is_empty()).count();
            if contributors < config.min_num_psms_model {
                return Err(format!(
                    "Insufficient usable PSMs with training peaks for model training (need at least {}, actual {})",
                    config.min_num_psms_model, contributors
                ));
            }
            let total_peaks: usize = per_psm_peaks.iter().map(|v| v.len()).sum();
            let mut all_peaks = Vec::with_capacity(total_peaks);
            for mut v in per_psm_peaks {
                all_peaks.append(&mut v);
            }
            let model = match config.fragment_method {
                FragmentMethod::Cid => {
                    ChargeModel::Cid(CidChargeModel::fit(0, contributors, &all_peaks, &mut rng))
                }
                FragmentMethod::Hcd => {
                    ChargeModel::Hcd(HcdChargeModel::fit(0, contributors, &all_peaks, &mut rng))
                }
            };
            return Ok(Self {
                method: config.fragment_method,
                global_model: Some(model),
                charge_models: BTreeMap::new(),
            });
        }

        let mut groups: BTreeMap<i32, Vec<&TrainingSample<'_>>> = BTreeMap::new();
        for s in valid_samples {
            groups.entry(s.charge).or_default().push(s);
        }
        groups.retain(|_, v| v.len() >= config.min_num_psms_model);
        if groups.is_empty() {
            return Err(format!(
                "No charge states have sufficient PSMs for modeling (minimum {} per charge required)",
                config.min_num_psms_model
            ));
        }

        let mut charge_models = BTreeMap::new();
        for (charge, group) in groups {
            let per_psm_peaks: Vec<Vec<ModelPeak>> = group
                .par_iter()
                .map(|sample| collect_training_peaks(sample, config))
                .collect();

            let contributors = per_psm_peaks.iter().filter(|v| !v.is_empty()).count();
            if contributors < config.min_num_psms_model {
                continue;
            }
            let total_peaks: usize = per_psm_peaks.iter().map(|v| v.len()).sum();
            let mut all_peaks = Vec::with_capacity(total_peaks);
            for mut v in per_psm_peaks {
                all_peaks.append(&mut v);
            }

            let model = match config.fragment_method {
                FragmentMethod::Cid => ChargeModel::Cid(CidChargeModel::fit(
                    charge,
                    contributors,
                    &all_peaks,
                    &mut rng,
                )),
                FragmentMethod::Hcd => ChargeModel::Hcd(HcdChargeModel::fit(
                    charge,
                    contributors,
                    &all_peaks,
                    &mut rng,
                )),
            };
            charge_models.insert(charge, model);
        }

        if charge_models.is_empty() {
            return Err(format!(
                "No charge states have sufficient usable PSMs with peaks for modeling (minimum {} per charge required)",
                config.min_num_psms_model
            ));
        }

        Ok(Self {
            method: config.fragment_method,
            global_model: None,
            charge_models,
        })
    }

    pub fn get_charge_model(&self, charge: i32) -> Option<&ChargeModel> {
        if let Some(ref global) = self.global_model {
            return Some(global);
        }
        if let Some(exact) = self.charge_models.get(&charge) {
            return Some(exact);
        }
        self.charge_models
            .iter()
            .min_by_key(|(&c, _)| c.abs_diff(charge))
            .map(|(_, m)| m)
    }
}

/// Match peaks for a single training PSM using OpenMS-compatible `TheoreticalSpectrumGenerator`
/// (`add_b_ions=true`, `add_y_ions=true`, `add_first_prefix_ion=true`, `add_losses=true`,
/// `z in 1..charge`, `mz > min_mz`), matching `onsite/lucxor/peptide.py::build_ion_ladders`
/// and `onsite/lucxor/models.py::_build_charge_model`.
fn collect_training_peaks(sample: &TrainingSample<'_>, config: &LucXorConfig) -> Vec<ModelPeak> {
    if sample.spectrum.is_empty() || sample.charge < 2 {
        return Vec::new();
    }

    let seq_no_term = PeptideSequence {
        residues: sample.sequence.residues.clone(),
        nterm_mod: None,
        cterm_mod: None,
        residue_mods: sample.sequence.residue_mods.clone(),
    };

    let theo_cfg = TheoSpecConfig {
        add_b_ions: true,
        add_y_ions: true,
        add_first_prefix_ion: true,
        add_losses: true,
        min_charge: 1,
        max_charge: sample
            .charge
            .saturating_sub(1)
            .clamp(1, config.max_charge_state.max(2)),
    };

    let Ok(ions) = generate_theoretical_spectrum(&seq_no_term, &theo_cfg) else {
        return Vec::new();
    };

    let mut b_map: HashMap<String, f64> = HashMap::new();
    let mut y_map: HashMap<String, f64> = HashMap::new();
    let mut b_order: Vec<String> = Vec::new();
    let mut y_order: Vec<String> = Vec::new();
    for ion in ions {
        if ion.mz <= config.min_mz {
            continue;
        }
        match ion.series {
            IonSeries::B => {
                if !b_map.contains_key(&ion.name) {
                    b_order.push(ion.name.clone());
                }
                b_map.insert(ion.name, ion.mz);
            }
            IonSeries::Y => {
                if !y_map.contains_key(&ion.name) {
                    y_order.push(ion.name.clone());
                }
                y_map.insert(ion.name, ion.mz);
            }
        }
    }

    let mut theo_mz = Vec::with_capacity(y_order.len() + b_order.len());
    let mut ion_types = Vec::with_capacity(y_order.len() + b_order.len());
    for k in y_order {
        theo_mz.push(y_map[&k]);
        ion_types.push(b'y');
    }
    for k in b_order {
        theo_mz.push(b_map[&k]);
        ion_types.push(b'b');
    }

    let matched = sample.spectrum.match_ions(
        &theo_mz,
        &ion_types,
        config.fragment_mass_tolerance,
        config.fragment_mass_unit_ppm,
    );

    let mut matched_mz_bits: HashSet<u64> = HashSet::with_capacity(matched.len());
    let mut out = Vec::with_capacity(sample.spectrum.len());
    for (orig_idx, ion_type, mass_diff) in matched {
        matched_mz_bits.insert(sample.spectrum.mz[orig_idx].to_bits());
        out.push(ModelPeak {
            norm_intensity: sample.spectrum.norm_intensity[orig_idx],
            mass_diff,
            ion_type,
        });
    }

    for i in 0..sample.spectrum.len() {
        if !matched_mz_bits.contains(&sample.spectrum.mz[i].to_bits()) {
            out.push(ModelPeak {
                norm_intensity: sample.spectrum.norm_intensity[i],
                mass_diff: 0.0,
                ion_type: b'n',
            });
        }
    }

    out
}

pub fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        0.0
    } else {
        xs.iter().sum::<f64>() / (xs.len() as f64)
    }
}

pub fn sample_var(xs: &[f64], mu: f64) -> f64 {
    if xs.len() <= 1 {
        1.0
    } else {
        let ss: f64 = xs.iter().map(|&x| (x - mu) * (x - mu)).sum();
        ss / ((xs.len() - 1) as f64)
    }
}

pub fn linspace(start: f64, end: f64, n: usize) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![start];
    }
    let step = (end - start) / ((n - 1) as f64);
    (0..n).map(|i| start + (i as f64) * step).collect()
}
