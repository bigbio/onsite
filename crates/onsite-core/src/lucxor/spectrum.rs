//! Normalized MS2 spectrum representation for LucXor matching and modeling.

use crate::spectrum::Spectrum;

#[derive(Debug, Clone)]
pub struct LucXorSpectrum {
    /// Positive-intensity peaks sorted by ascending m/z for O(log n) search and contiguous access.
    pub mz_sorted: Vec<f64>,
    pub raw_intensity: Vec<f64>,
    pub norm_intensity: Vec<f64>,
    pub max_i: f64,
}

/// Reusable per-PSM scratch buffers for zero-allocation `match_ions_with_scratch`.
#[derive(Debug, Default)]
pub struct MatchScratch {
    pub(crate) claimed: Vec<bool>,
    pub(crate) best_ion_type: Vec<u8>,
    pub(crate) best_mass_diff: Vec<f64>,
    pub(crate) touched: Vec<usize>,
}

impl MatchScratch {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn prepare(&mut self, n_peaks: usize) {
        for &p in &self.touched {
            self.claimed[p] = false;
        }
        self.touched.clear();
        if self.claimed.len() < n_peaks {
            self.claimed.resize(n_peaks, false);
            self.best_ion_type.resize(n_peaks, 0);
            self.best_mass_diff.resize(n_peaks, 0.0);
        }
    }
}

impl LucXorSpectrum {
    pub fn from_spectrum(spec: &Spectrum) -> Self {
        let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(spec.peaks.len());
        let mut max_i = 0.0f64;
        let mut is_sorted = true;
        let mut prev_mz = f64::NEG_INFINITY;

        for p in &spec.peaks {
            if p.mz.is_finite() && p.mz >= 0.0 && p.intensity.is_finite() && p.intensity > 0.0 {
                if p.mz < prev_mz {
                    is_sorted = false;
                }
                prev_mz = p.mz;
                pairs.push((p.mz, p.intensity));
                if p.intensity > max_i {
                    max_i = p.intensity;
                }
            }
        }

        let n = pairs.len();
        if n == 0 {
            return Self {
                mz_sorted: Vec::new(),
                raw_intensity: Vec::new(),
                norm_intensity: Vec::new(),
                max_i: 0.0,
            };
        }

        if !is_sorted {
            pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        }

        let mut raw_for_median: Vec<f64> = pairs.iter().map(|&(_, inten)| inten).collect();
        let median_raw = if n % 2 == 1 {
            *raw_for_median
                .select_nth_unstable_by(n / 2, |a, b| a.total_cmp(b))
                .1
        } else {
            let (left, mid, _) =
                raw_for_median.select_nth_unstable_by(n / 2, |a, b| a.total_cmp(b));
            let prev = left.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            0.5 * (prev + *mid)
        };
        drop(raw_for_median);

        let log_floor = 1e-300_f64.ln();
        let log_median_raw = if median_raw > 0.0 && median_raw.is_finite() {
            Some(median_raw.ln())
        } else {
            None
        };

        let mut mz_sorted = Vec::with_capacity(n);
        let mut raw_intensity = Vec::with_capacity(n);
        let mut norm_intensity = Vec::with_capacity(n);
        for (m, raw) in pairs {
            mz_sorted.push(m);
            raw_intensity.push(raw);
            let ni = if let Some(lm) = log_median_raw {
                let lr = raw.ln();
                if lr.is_finite() {
                    (lr - lm).max(log_floor)
                } else {
                    log_floor
                }
            } else {
                0.0
            };
            norm_intensity.push(ni);
        }

        Self {
            mz_sorted,
            raw_intensity,
            norm_intensity,
            max_i,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.mz_sorted.is_empty()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.mz_sorted.len()
    }

    /// Match theoretical ions `(mz, ion_type)` into reusable `scratch` with zero heap allocation.
    pub fn match_ions_with_scratch(
        &self,
        theo_mz: &[f64],
        ion_types: &[u8],
        tolerance: f64,
        is_ppm: bool,
        scratch: &mut MatchScratch,
    ) {
        let n_peaks = self.mz_sorted.len();
        let n_ions = theo_mz.len().min(ion_types.len());
        scratch.prepare(n_peaks);
        if n_peaks == 0 || n_ions == 0 {
            return;
        }

        let half_da = tolerance * 0.5;
        let ppm_scale = tolerance / 1_000_000.0;

        for (ion_idx, &tmz) in theo_mz[..n_ions].iter().enumerate() {
            let err = if is_ppm {
                tmz * ppm_scale * 0.5
            } else {
                half_da
            };
            let lo_mz = tmz - err;
            let hi_mz = tmz + err;

            let left = self.mz_sorted.partition_point(|&m| m < lo_mz);
            if left >= n_peaks || self.mz_sorted[left] > hi_mz {
                continue;
            }

            let mut best_idx = left;
            let mut best_int = self.raw_intensity[left];
            let mut idx = left + 1;
            while idx < n_peaks && self.mz_sorted[idx] <= hi_mz {
                let inten = self.raw_intensity[idx];
                if inten > best_int {
                    best_int = inten;
                    best_idx = idx;
                }
                idx += 1;
            }

            let mass_diff = self.mz_sorted[best_idx] - tmz;
            if !scratch.claimed[best_idx] {
                scratch.claimed[best_idx] = true;
                scratch.best_ion_type[best_idx] = ion_types[ion_idx];
                scratch.best_mass_diff[best_idx] = mass_diff;
                scratch.touched.push(best_idx);
            } else if mass_diff.abs() < scratch.best_mass_diff[best_idx].abs() {
                scratch.best_ion_type[best_idx] = ion_types[ion_idx];
                scratch.best_mass_diff[best_idx] = mass_diff;
            }
        }
    }

    /// Match theoretical ions `(mz, ion_type)` against this spectrum using LucXor's exact rule:
    /// half-width window `[theo - tol/2, theo + tol/2]`, pick most intense peak per ion,
    /// resolve multi-ion claims on the same peak by smallest `|obs_mz - theo_mz|`.
    /// Returns `(sorted_peak_idx, ion_type_char, mass_diff)`.
    pub fn match_ions(
        &self,
        theo_mz: &[f64],
        ion_types: &[u8],
        tolerance: f64,
        is_ppm: bool,
    ) -> Vec<(usize, u8, f64)> {
        let mut scratch = MatchScratch::new();
        self.match_ions_with_scratch(theo_mz, ion_types, tolerance, is_ppm, &mut scratch);
        scratch.touched.sort_unstable();
        scratch
            .touched
            .iter()
            .map(|&idx| (idx, scratch.best_ion_type[idx], scratch.best_mass_diff[idx]))
            .collect()
    }
}
