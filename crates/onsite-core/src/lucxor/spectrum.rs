//! Normalized MS2 spectrum representation for LucXor matching and modeling.

use crate::spectrum::Spectrum;

#[derive(Debug, Clone)]
pub struct LucXorSpectrum {
    /// Positive-intensity peaks in original order.
    pub mz: Vec<f64>,
    pub raw_intensity: Vec<f64>,
    pub rel_intensity: Vec<f64>,
    pub norm_intensity: Vec<f64>,
    pub max_i: f64,
    /// Ascending m/z array and corresponding original indices for O(log n) search.
    pub mz_sorted: Vec<f64>,
    pub sort_indices: Vec<usize>,
}

impl LucXorSpectrum {
    pub fn from_spectrum(spec: &Spectrum) -> Self {
        let mut mz = Vec::with_capacity(spec.peaks.len());
        let mut raw_intensity = Vec::with_capacity(spec.peaks.len());
        let mut max_i = 0.0f64;

        for p in &spec.peaks {
            if p.mz.is_finite() && p.mz >= 0.0 && p.intensity.is_finite() && p.intensity > 0.0 {
                mz.push(p.mz);
                raw_intensity.push(p.intensity);
                if p.intensity > max_i {
                    max_i = p.intensity;
                }
            }
        }

        let n = mz.len();
        if n == 0 {
            return Self {
                mz,
                raw_intensity,
                rel_intensity: Vec::new(),
                norm_intensity: Vec::new(),
                max_i: 0.0,
                mz_sorted: Vec::new(),
                sort_indices: Vec::new(),
            };
        }

        let rel_intensity: Vec<f64> = if max_i > 0.0 {
            raw_intensity.iter().map(|&v| (v / max_i) * 100.0).collect()
        } else {
            vec![0.0; n]
        };

        let mut sorted_raw = raw_intensity.clone();
        sorted_raw.sort_by(|a, b| a.total_cmp(b));
        let median_raw = if n % 2 == 1 {
            sorted_raw[n / 2]
        } else {
            0.5 * (sorted_raw[n / 2 - 1] + sorted_raw[n / 2])
        };

        let log_floor = 1e-300_f64.ln();
        let log_median_raw = if median_raw > 0.0 && median_raw.is_finite() {
            Some(median_raw.ln())
        } else {
            None
        };
        let norm_intensity: Vec<f64> = raw_intensity
            .iter()
            .map(|&raw| {
                if let Some(lm) = log_median_raw {
                    let lr = raw.ln();
                    if lr.is_finite() {
                        (lr - lm).max(log_floor)
                    } else {
                        log_floor
                    }
                } else {
                    0.0
                }
            })
            .collect();

        let mut sort_indices: Vec<usize> = (0..n).collect();
        sort_indices.sort_by(|&a, &b| mz[a].total_cmp(&mz[b]));
        let mz_sorted: Vec<f64> = sort_indices.iter().map(|&i| mz[i]).collect();

        Self {
            mz,
            raw_intensity,
            rel_intensity,
            norm_intensity,
            max_i,
            mz_sorted,
            sort_indices,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.mz.is_empty()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.mz.len()
    }

    /// Match theoretical ions `(mz, ion_type)` against this spectrum using LucXor's exact rule:
    /// half-width window `[theo - tol/2, theo + tol/2]`, pick most intense peak per ion,
    /// resolve multi-ion claims on the same peak by smallest `|obs_mz - theo_mz|`.
    /// Returns `(orig_peak_idx, ion_type_char, mass_diff)`.
    pub fn match_ions(
        &self,
        theo_mz: &[f64],
        ion_types: &[u8],
        tolerance: f64,
        is_ppm: bool,
    ) -> Vec<(usize, u8, f64)> {
        let n_ions = theo_mz.len().min(ion_types.len());
        if self.mz.is_empty() || n_ions == 0 {
            return Vec::new();
        }
        let mut best: std::collections::HashMap<usize, (usize, f64)> =
            std::collections::HashMap::with_capacity(n_ions.min(self.mz.len()));

        for (ion_idx, &tmz) in theo_mz[..n_ions].iter().enumerate() {
            let err = if is_ppm {
                tmz * (tolerance / 1_000_000.0) * 0.5
            } else {
                tolerance * 0.5
            };
            let lo_mz = tmz - err;
            let hi_mz = tmz + err;

            let left = self.mz_sorted.partition_point(|&m| m < lo_mz);
            let right = self.mz_sorted.partition_point(|&m| m <= hi_mz);
            if left >= right {
                continue;
            }

            let mut best_orig = self.sort_indices[left];
            let mut best_int = self.raw_intensity[best_orig];
            for &orig_idx in &self.sort_indices[left + 1..right] {
                let inten = self.raw_intensity[orig_idx];
                if inten > best_int {
                    best_int = inten;
                    best_orig = orig_idx;
                }
            }

            let mass_diff = self.mz[best_orig] - tmz;
            best.entry(best_orig)
                .and_modify(|entry| {
                    if mass_diff.abs() < entry.1.abs() {
                        *entry = (ion_idx, mass_diff);
                    }
                })
                .or_insert((ion_idx, mass_diff));
        }

        let mut out: Vec<(usize, u8, f64)> = best
            .into_iter()
            .map(|(orig_idx, (ion_idx, mass_diff))| (orig_idx, ion_types[ion_idx], mass_diff))
            .collect();
        out.sort_unstable_by_key(|&(orig_idx, _, _)| orig_idx);
        out
    }
}
