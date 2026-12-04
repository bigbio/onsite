//! CID (parametric Gaussian) and HCD (non-parametric KDE) scoring models for LucXor.

use std::collections::BTreeMap;

use rayon::prelude::*;

use crate::chemistry::PeptideSequence;
use crate::lucxor::config::{FragmentMethod, LucXorConfig, SimpleRng, TINY_NUM};
use crate::lucxor::spectrum::{LucXorSpectrum, MatchScratch};
use crate::spectrum::fill_lucxor_training_ions;

/// `1 / sqrt(2 * pi)` Gaussian normalization constant.
const NORMAL_CONSTANT: f64 = 0.3989422804014327;
const CID_ADJUST: f64 = 16.0 / 25.0;
const HCD_NTICK: usize = 2000;

#[derive(Debug, Clone)]
pub struct ModelPeak {
    pub norm_intensity: f64,
    pub mass_diff: f64,
    /// `b'b'`, `b'y'`, or `b'n'` (unmatched noise).
    pub ion_type: u8,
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
    log_norm_b: f64,
    inv_2var_b: f64,
    log_norm_y: f64,
    inv_2var_y: f64,
    log_norm_u: f64,
    inv_2var_u: f64,
    log_norm_dist: f64,
    inv_2var_dist: f64,
}

#[inline]
fn gaussian_precomp(var: f64) -> (f64, f64) {
    if var <= 0.0 {
        (f64::NEG_INFINITY, 0.0)
    } else {
        (-0.5 * (2.0 * std::f64::consts::PI * var).ln(), 0.5 / var)
    }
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

        Self::fit_from_arrays(
            charge_state,
            num_psm,
            b_int,
            b_dist,
            y_int,
            y_dist,
            u_int_all,
            rng,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn fit_from_arrays(
        charge_state: i32,
        num_psm: usize,
        b_int: Vec<f64>,
        b_dist: Vec<f64>,
        y_int: Vec<f64>,
        y_dist: Vec<f64>,
        u_int_all: Vec<f64>,
        rng: &mut SimpleRng,
    ) -> Self {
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

        let (log_norm_b, inv_2var_b) = gaussian_precomp(var_int_b);
        let (log_norm_y, inv_2var_y) = gaussian_precomp(var_int_y);
        let (log_norm_u, inv_2var_u) = gaussian_precomp(var_int_u);
        let (log_norm_dist, inv_2var_dist) = gaussian_precomp(var_dist_b);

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
            log_norm_b,
            inv_2var_b,
            log_norm_y,
            inv_2var_y,
            log_norm_u,
            inv_2var_u,
            log_norm_dist,
            inv_2var_dist,
        }
    }

    #[inline]
    pub fn log_density_int(&self, ion_type: u8, x: f64) -> f64 {
        let (mu, log_norm, inv_2var) = match ion_type {
            b'b' => (self.mu_int_b, self.log_norm_b, self.inv_2var_b),
            b'y' => (self.mu_int_y, self.log_norm_y, self.inv_2var_y),
            b'n' => (self.mu_int_u, self.log_norm_u, self.inv_2var_u),
            _ => return f64::NEG_INFINITY,
        };
        if inv_2var == 0.0 {
            return f64::NEG_INFINITY;
        }
        let d = x - mu;
        log_norm - (d * d) * inv_2var
    }

    #[inline]
    pub fn log_density_dist(&self, x: f64) -> f64 {
        if self.inv_2var_dist == 0.0 {
            return f64::NEG_INFINITY;
        }
        self.log_norm_dist - (x * x) * self.inv_2var_dist
    }
}

#[derive(Debug, Clone)]
pub struct KdeTable {
    pub ticks: Vec<f64>,
    pub density: Vec<f64>,
    pub bw: f64,
    inv_step: f64,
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
        let inv_step = if ntick > 1 && max_v > min_v {
            ((ntick - 1) as f64) / (max_v - min_v)
        } else {
            0.0
        };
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
                inv_step,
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

        Some(Self {
            ticks,
            density,
            bw,
            inv_step,
        })
    }

    #[inline]
    pub fn log_density(&self, x: f64) -> f64 {
        let len = self.ticks.len();
        if len == 0 || !x.is_finite() {
            return f64::NEG_INFINITY;
        }
        let t0 = self.ticks[0];
        let last = len - 1;
        let val = if len == 1 || x <= t0 {
            self.density[0]
        } else if x >= self.ticks[last] {
            self.density[last]
        } else {
            let idx = if self.inv_step > 0.0 {
                let mut i = (((x - t0) * self.inv_step).floor() as usize).min(last - 1);
                while i + 1 < last && self.ticks[i + 1] <= x {
                    i += 1;
                }
                while i > 0 && self.ticks[i] > x {
                    i -= 1;
                }
                i
            } else {
                self.ticks
                    .partition_point(|&t| t <= x)
                    .saturating_sub(1)
                    .min(last - 1)
            };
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

        Self::fit_from_arrays(
            charge_state,
            num_psm,
            b_int,
            y_int,
            pos_dist,
            n_int_all,
            rng,
        )
    }

    fn fit_from_arrays(
        charge_state: i32,
        num_psm: usize,
        b_int: Vec<f64>,
        y_int: Vec<f64>,
        pos_dist: Vec<f64>,
        n_int_all: Vec<f64>,
        rng: &mut SimpleRng,
    ) -> Self {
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
            let Some(model) = fit_group_model(0, &valid_samples, config, &mut rng) else {
                return Err(format!(
                    "Insufficient usable PSMs with training peaks for model training (need at least {})",
                    config.min_num_psms_model
                ));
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
            if let Some(model) = fit_group_model(charge, &group, config, &mut rng) {
                charge_models.insert(charge, model);
            }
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

struct PsmTrainingPeaks {
    b_int: Vec<f64>,
    b_dist: Vec<f64>,
    y_int: Vec<f64>,
    y_dist: Vec<f64>,
    pos_dist: Vec<f64>,
    u_int: Vec<f64>,
    has_any_peak: bool,
}

fn fit_group_model(
    charge_state: i32,
    group: &[&TrainingSample<'_>],
    config: &LucXorConfig,
    rng: &mut SimpleRng,
) -> Option<ChargeModel> {
    const TRAIN_CHUNK: usize = 512;
    let is_hcd = config.fragment_method == FragmentMethod::Hcd;
    let mut b_int = Vec::new();
    let mut b_dist = Vec::new();
    let mut y_int = Vec::new();
    let mut y_dist = Vec::new();
    let mut pos_dist = Vec::new();
    let mut u_int_all = Vec::new();
    let mut contributors = 0usize;

    for chunk in group.chunks(TRAIN_CHUNK) {
        let batch: Vec<PsmTrainingPeaks> = chunk
            .par_iter()
            .map_init(
                || (Vec::new(), Vec::new(), MatchScratch::new()),
                |(theo_mz, ion_types, scratch), sample| {
                    collect_training_peaks(sample, config, is_hcd, theo_mz, ion_types, scratch)
                },
            )
            .collect();
        for mut p in batch {
            if p.has_any_peak {
                contributors += 1;
            }
            b_int.append(&mut p.b_int);
            b_dist.append(&mut p.b_dist);
            y_int.append(&mut p.y_int);
            y_dist.append(&mut p.y_dist);
            pos_dist.append(&mut p.pos_dist);
            u_int_all.append(&mut p.u_int);
        }
    }

    if contributors < config.min_num_psms_model {
        return None;
    }

    let model = match config.fragment_method {
        FragmentMethod::Cid => ChargeModel::Cid(CidChargeModel::fit_from_arrays(
            charge_state,
            contributors,
            b_int,
            b_dist,
            y_int,
            y_dist,
            u_int_all,
            rng,
        )),
        FragmentMethod::Hcd => ChargeModel::Hcd(HcdChargeModel::fit_from_arrays(
            charge_state,
            contributors,
            b_int,
            y_int,
            pos_dist,
            u_int_all,
            rng,
        )),
    };
    Some(model)
}

/// Match peaks for a single training PSM using OpenMS-compatible theoretical b/y+loss ions
/// (`z in 1..charge`, `mz > min_mz`) with reusable thread-local scratch buffers and zero `String`s.
fn collect_training_peaks(
    sample: &TrainingSample<'_>,
    config: &LucXorConfig,
    is_hcd: bool,
    theo_mz: &mut Vec<f64>,
    ion_types: &mut Vec<u8>,
    scratch: &mut MatchScratch,
) -> PsmTrainingPeaks {
    let empty = PsmTrainingPeaks {
        b_int: Vec::new(),
        b_dist: Vec::new(),
        y_int: Vec::new(),
        y_dist: Vec::new(),
        pos_dist: Vec::new(),
        u_int: Vec::new(),
        has_any_peak: false,
    };
    if sample.spectrum.is_empty() || sample.charge < 2 {
        return empty;
    }

    let max_charge = sample
        .charge
        .saturating_sub(1)
        .clamp(1, config.max_charge_state.max(2));
    if fill_lucxor_training_ions(
        sample.sequence,
        max_charge,
        config.min_mz,
        theo_mz,
        ion_types,
    )
    .is_err()
    {
        return empty;
    }

    sample.spectrum.match_ions_with_scratch(
        theo_mz,
        ion_types,
        config.fragment_mass_tolerance,
        config.fragment_mass_unit_ppm,
        scratch,
    );
    scratch.touched.sort_unstable();

    let n_matched = scratch.touched.len();
    let n_spec = sample.spectrum.len();
    let mut b_int = Vec::with_capacity(n_matched / 2 + 1);
    let mut b_dist = Vec::with_capacity(if is_hcd { 0 } else { n_matched / 2 + 1 });
    let mut y_int = Vec::with_capacity(n_matched / 2 + 1);
    let mut y_dist = Vec::with_capacity(if is_hcd { 0 } else { n_matched / 2 + 1 });
    let mut pos_dist = Vec::with_capacity(if is_hcd { n_matched } else { 0 });
    let mut has_any_peak = false;

    for &peak_idx in &scratch.touched {
        has_any_peak = true;
        let ni = sample.spectrum.norm_intensity[peak_idx];
        if !ni.is_finite() {
            continue;
        }
        let md = scratch.best_mass_diff[peak_idx];
        match scratch.best_ion_type[peak_idx] {
            b'b' => {
                b_int.push(ni);
                if md.is_finite() {
                    if is_hcd {
                        pos_dist.push(md);
                    } else {
                        b_dist.push(md);
                    }
                }
            }
            b'y' => {
                y_int.push(ni);
                if md.is_finite() {
                    if is_hcd {
                        pos_dist.push(md);
                    } else {
                        y_dist.push(md);
                    }
                }
            }
            _ => {}
        }
    }

    let mut u_int = Vec::with_capacity(n_spec.saturating_sub(n_matched));
    let mz_sorted = &sample.spectrum.mz_sorted;
    let norm_intensity = &sample.spectrum.norm_intensity;
    let mut i = 0usize;
    while i < n_spec {
        let bits = mz_sorted[i].to_bits();
        let mut any_claimed = scratch.claimed[i];
        let mut j = i + 1;
        while j < n_spec && mz_sorted[j].to_bits() == bits {
            any_claimed |= scratch.claimed[j];
            j += 1;
        }
        if !any_claimed {
            for &ni in &norm_intensity[i..j] {
                has_any_peak = true;
                if ni.is_finite() {
                    u_int.push(ni);
                }
            }
        }
        i = j;
    }

    PsmTrainingPeaks {
        b_int,
        b_dist,
        y_int,
        y_dist,
        pos_dist,
        u_int,
        has_any_peak,
    }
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
